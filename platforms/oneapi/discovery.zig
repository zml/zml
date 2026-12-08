const std = @import("std");
const builtin = @import("builtin");

const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const Arch = Capabilities.Arch;

const KiB = 1024;
const log = std.log.scoped(.@"zml/platforms/oneapi");

const QueryError = error{ UnsupportedArchitecture, InvalidDeviceProperties };

fn fail(err: anytype, comptime fmt: []const u8, args: anytype) @TypeOf(err) {
    // Zig's test runner counts log.err as a failure even in expectError cases.
    if (!builtin.is_test) log.err(fmt, args);
    return err;
}

/// Query capabilities for an addressable oneAPI PJRT device from its PJRT attributes.
pub fn queryCapabilities(
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) QueryError!Capabilities {
    // Always populated by XLA's CreateOneApiDeviceDescription from zeDeviceGetProperties
    // (device_props.name); used as a fallback target name on older PJRT plugins and for logs.
    const kind = description.kind(api);
    // Only live addressable devices expose raw Level Zero ip_version via PJRT_Device_GetAttributes
    // (xla/pjrt/gpu/se_gpu_pjrt_client.cc); older PJRT plugins predate that C API entry point
    // (error.Unimplemented) and fall back to description attributes, while any other error
    // indicates a broken PJRT runtime.
    const attributes = device.attributes(api) catch |err| switch (err) {
        error.Unimplemented => {
            log.debug("PJRT plugin does not implement device attributes for '{s}', falling back to device description attributes", .{kind});
            return resolve(kind, description.attributes(api));
        },
        else => return fail(error.InvalidDeviceProperties, "Failed to query PJRT device attributes for '{s}': {t}", .{ kind, err }),
    };
    defer attributes.deinit();
    return resolve(kind, attributes.values);
}

// Each required PJRT property below is populated by XLA's CreateOneApiDeviceDescription
// (which fails on zeDeviceGetProperties / zeDeviceGetComputeProperties errors before
// queryCapabilities runs) and forwarded by StreamExecutorGpuTopologyDescription on all
// Gen12LP+ GPUs, and/or is needed for valid Xe kernel selection, SLM tiling, or grid sizing.
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/stream_executor/sycl/sycl_device_description.cc#L167-L294
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/pjrt/gpu/se_gpu_topology_description.cc#L73-L95
fn resolve(device_kind: []const u8, attributes: []const pjrt.NamedValue) QueryError!Capabilities {
    const device_name = if (device_kind.len == 0) "<unnamed>" else device_kind;
    const reported = try PjrtProperties.read(device_name, attributes);

    // 1. Identify the Xe architecture (ip_version > compute_capability > exact device_kind).
    // Must fail when unknown or contradictory: SIMD width, GRF size/modes, SLM encoding steps,
    // work-group ceiling, and DPAS/FP8/block2d support vary across Gen12LP+ silicon and cannot
    // be inferred from generic marketing strings.
    const ip_arch: ?Arch = if (reported.ipVersion) |version|
        version.arch() orelse return fail(error.UnsupportedArchitecture, "Unsupported PJRT ip_version 0x{x} for '{s}'", .{ version.raw(), device_name })
    else
        null;
    if (ip_arch) |a| if (reported.arch) |b| if (a != b) {
        return fail(error.InvalidDeviceProperties, "PJRT ip_version and compute_capability for '{s}' resolve to conflicting architectures ({t} and {t})", .{ device_name, a, b });
    };

    // Older PJRT plugins predate live ip_version and emit "unknown" compute_capability,
    // leaving only the Level Zero product name in device_kind.
    const structured_arch = ip_arch orelse reported.arch;
    const kind_arch = parseDeviceKind(device_kind);
    const arch = structured_arch orelse kind_arch orelse
        return fail(error.UnsupportedArchitecture, "Cannot identify oneAPI architecture from PJRT device kind '{s}'", .{device_name});
    if (reported.family) |family| {
        if (!family.matches(arch)) {
            return fail(error.InvalidDeviceProperties, "PJRT compute_capability family {t} conflicts with architecture {t} for '{s}'", .{ family, arch, device_name });
        }
    }
    if (structured_arch == null) {
        log.debug("PJRT attributes do not specify a unique architecture, inferring {t} from device kind '{s}'", .{ arch, device_name });
    } else if (kind_arch) |named| {
        if (named != arch) log.warn("PJRT device kind '{s}' suggests {t}, using {t} from PJRT attributes", .{ device_name, named, arch });
    }

    // 2. Validate device capacities forwarded from Level Zero by XLA.
    // Always populated by XLA on Gen12LP+ GPUs from zeDeviceGetProperties (numSlices *
    // numSubslicesPerSlice) and zeDeviceGetComputeProperties (maxSharedLocalMemory), though
    // XLA forwards both without checking positivity; critical for grid sizing and SLM tiling.
    // https://oneapi-src.github.io/level-zero-spec/level-zero/1.3.7/core/api.html
    const cores = reported.coreCount orelse
        return fail(error.InvalidDeviceProperties, "PJRT reported no valid core_count for '{s}'", .{device_name});
    const slm_bytes = reported.slmPerWorkgroup orelse
        return fail(error.InvalidDeviceProperties, "PJRT reported no valid shared_memory_per_block_optin for '{s}'", .{device_name});
    const slm = arch.floorSlmBytes(slm_bytes) orelse
        return fail(error.InvalidDeviceProperties, "PJRT shared_memory_per_block_optin of {d} bytes for '{s}' is below the smallest SLM allocation for {t}", .{ slm_bytes, device_name, arch });
    if (slm != slm_bytes) {
        log.warn("Rounding work-group SLM for '{s}' ({t}) down from {d} to {d} bytes, the largest encodable allocation within the reported limit", .{ device_name, arch, slm_bytes, slm });
    }

    // 3. Apply stepping-specific capabilities.
    // Optional refinement: NVL-P B0 (35.10.4) adds 320 and 448 GRF modes; degrades
    // conservatively to false when ip_version is unavailable.
    var has_grf_320_and_448 = false;
    if (arch == .nvl_p) {
        if (reported.ipVersion) |version| {
            has_grf_320_and_448 = version.revision >= 4;
        } else {
            log.warn("PJRT did not report ip_version for NVL-P device '{s}', disabling 320 and 448 GRF modes", .{device_name});
        }
    }

    return .{
        .arch = arch,
        .hasGrf320And448 = has_grf_320_and_448,
        .limits = .{ .xeCoreCount = cores, .slmPerWorkgroup = slm },
    };
}

// StreamExecutorGpuTopologyDescription::SetupDeviceDescription sets compute_capability,
// core_count, and shared_memory_per_block_optin on all oneAPI devices, and live addressable
// devices also carry raw Level Zero ip_version when non-zero.
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/pjrt/gpu/se_gpu_topology_description.cc#L73-L95
const PjrtProperties = struct {
    arch: ?Arch = null,
    family: ?Family = null,
    ipVersion: ?IpVersion = null,
    coreCount: ?u32 = null,
    slmPerWorkgroup: ?u32 = null,

    fn read(device_name: []const u8, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
        const Name = enum {
            compute_capability,
            ip_version,
            core_count,
            shared_memory_per_block_optin,
        };

        var reported: PjrtProperties = .{};
        for (attributes) |attr| {
            switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
                .compute_capability => {
                    // Always populated as a string by XLA's StreamExecutorGpuTopologyDescription
                    // ("unknown" on older plugins / unspecified targets); wrong type or conflicting
                    // duplicates indicate malformed PJRT metadata, while unrecognized target strings
                    // fail as UnsupportedArchitecture to avoid misclassifying Xe ISA/DPAS support.
                    const value = switch (attr.value()) {
                        .string => |s| s,
                        else => return fail(error.InvalidDeviceProperties, "PJRT compute_capability for '{s}' must be a string, got {t}", .{ device_name, attr.kind() }),
                    };
                    if (value.len == 0 or std.ascii.eqlIgnoreCase(value, "unknown")) continue;
                    if (parseArch(value)) |parsed| {
                        if (reported.arch) |existing| {
                            if (existing != parsed) {
                                return fail(error.InvalidDeviceProperties, "PJRT reported conflicting compute_capability architectures {t} and {t} for '{s}'", .{ existing, parsed, device_name });
                            }
                        } else {
                            reported.arch = parsed;
                        }
                    } else if (Family.parse(value)) |family| {
                        if (reported.family) |existing| {
                            if (existing != family) {
                                return fail(error.InvalidDeviceProperties, "PJRT reported conflicting compute_capability families {t} and {t} for '{s}'", .{ existing, family, device_name });
                            }
                        } else {
                            reported.family = family;
                        }
                    } else {
                        return fail(error.UnsupportedArchitecture, "Unsupported PJRT compute_capability '{s}' for '{s}'", .{ value, device_name });
                    }
                },
                .ip_version => {
                    // Optional int64 carrying Level Zero ze_device_ip_version_ext_t.ipVersion
                    // (u32, populated on all Gen12LP+ compute-runtime drivers); 0 is treated as
                    // unavailable, while wrong types, out-of-u32 values, or conflicting duplicates
                    // indicate malformed PJRT metadata.
                    const raw_ip = switch (attr.value()) {
                        .int64 => |raw| std.math.cast(u32, raw) orelse
                            return fail(error.InvalidDeviceProperties, "PJRT ip_version for '{s}' is outside the u32 range ({d})", .{ device_name, raw }),
                        else => return fail(error.InvalidDeviceProperties, "PJRT ip_version for '{s}' must be an int64, got {t}", .{ device_name, attr.kind() }),
                    };
                    if (raw_ip == 0) {
                        log.warn("Ignoring zero PJRT ip_version for '{s}'", .{device_name});
                        continue;
                    }
                    const version = IpVersion.decode(raw_ip);
                    if (reported.ipVersion) |existing| {
                        if (existing != version) {
                            return fail(error.InvalidDeviceProperties, "PJRT reported conflicting ip_version values 0x{x} and 0x{x} for '{s}'", .{ existing.raw(), version.raw(), device_name });
                        }
                    }
                    reported.ipVersion = version;
                },
                .core_count => reported.coreCount = readLimit(device_name, attr, reported.coreCount),
                .shared_memory_per_block_optin => reported.slmPerWorkgroup = readLimit(device_name, attr, reported.slmPerWorkgroup),
            }
        }
        return reported;
    }

    fn readLimit(device_name: []const u8, attr: pjrt.NamedValue, previous: ?u32) ?u32 {
        const value = switch (attr.value()) {
            .int64 => |raw| (if (raw > 0) std.math.cast(u32, raw) else null) orelse {
                log.warn("Ignoring invalid PJRT {s} value {d} for '{s}', expected a positive u32", .{ attr.name(), raw, device_name });
                return previous;
            },
            else => {
                log.warn("Ignoring PJRT {s} of type {t} for '{s}', expected int64", .{ attr.name(), attr.kind(), device_name });
                return previous;
            },
        };
        const other = previous orelse return value;
        const limit = @min(other, value);
        if (other != value) log.warn("PJRT reported conflicting {s} values {d} and {d} for '{s}', using {d}", .{ attr.name(), other, value, device_name, limit });
        return limit;
    }
};

/// Intel HardwareIpVersion: architecture (31:22), release (21:14), reserved (13:6), revision (5:0).
/// https://github.com/intel/compute-runtime/blob/master/third_party/aot_config_headers/platforms.h
const IpVersion = packed struct(u32) {
    revision: u6,
    reserved: u8,
    release: u8,
    architecture: u10,

    fn decode(value: u32) IpVersion {
        return @bitCast(value);
    }

    fn raw(self: IpVersion) u32 {
        return @bitCast(self);
    }

    fn arch(self: IpVersion) ?Arch {
        if (self.reserved != 0) return null;
        return switch (self.architecture) {
            12 => switch (self.release) {
                0...4, 10 => .gen12lp,
                55...57 => .dg2,
                60 => .pvc,
                61 => .pvc_vg,
                70, 71 => .mtl,
                74 => .arl_h,
                else => null,
            },
            20 => switch (self.release) {
                1, 2 => .bmg,
                4 => .lnl,
                else => null,
            },
            30 => switch (self.release) {
                0, 1 => .ptl,
                3 => .wcl,
                4 => .nvl_s,
                5 => .nvl_u,
                else => null,
            },
            35 => switch (self.release) {
                10 => .nvl_p,
                11 => .cri,
                else => null,
            },
            else => null,
        };
    }
};

const Family = enum {
    xe_hpc,
    xe3,
    // Xe3LPG covers PTL, WCL, NVL-S and NVL-U.
    xe3_lpg,
    xe3p,

    fn parse(text: []const u8) ?Family {
        if (std.ascii.eqlIgnoreCase(text, "XeHPC")) return .xe_hpc;
        if (std.ascii.eqlIgnoreCase(text, "Xe3")) return .xe3;
        if (std.ascii.eqlIgnoreCase(text, "Xe3LPG")) return .xe3_lpg;
        if (std.ascii.eqlIgnoreCase(text, "Xe3P")) return .xe3p;
        return null;
    }

    fn matches(self: Family, arch: Arch) bool {
        return switch (self) {
            .xe_hpc => arch.generation() == .xe_hpc,
            .xe3 => switch (arch.generation()) {
                .xe3_lpg, .xe3p_lpg, .xe3p_xpc => true,
                .xe_lp, .xe_hpg, .xe_hpc, .xe_lpg, .xe_lpg_plus, .xe2_hpg, .xe2_lpg => false,
            },
            .xe3_lpg => arch.generation() == .xe3_lpg,
            .xe3p => switch (arch.generation()) {
                .xe3p_lpg, .xe3p_xpc => true,
                .xe_lp, .xe_hpg, .xe_hpc, .xe_lpg, .xe_lpg_plus, .xe2_hpg, .xe2_lpg, .xe3_lpg => false,
            },
        };
    }
};

const NamedArch = struct { []const u8, Arch };

/// A bare "ARL" is ambiguous: ARL-U/S have MTL graphics, ARL-H has XMX.
/// Matching is case-insensitive and treats '-' and '_' as equivalent.
fn parseArch(text: []const u8) ?Arch {
    for (std.enums.values(Arch)) |arch| {
        if (eqlArchName(text, @tagName(arch))) return arch;
    }
    // Unambiguous XLA names and ocloc product acronyms.
    const aliases = [_]NamedArch{
        .{ "XeLP", .gen12lp },
        .{ "TGL", .gen12lp },
        .{ "TGLLP", .gen12lp },
        .{ "RKL", .gen12lp },
        .{ "ADL-S", .gen12lp },
        .{ "RPL-S", .gen12lp },
        .{ "ADL-P", .gen12lp },
        .{ "RPL-P", .gen12lp },
        .{ "ADL-N", .gen12lp },
        .{ "DG1", .gen12lp },
        .{ "XeHPG", .dg2 },
        .{ "DG2-G10", .dg2 },
        .{ "DG2-G11", .dg2 },
        .{ "DG2-G12", .dg2 },
        .{ "ACM-G10", .dg2 },
        .{ "ACM-G11", .dg2 },
        .{ "ACM-G12", .dg2 },
        .{ "ATS-M150", .dg2 },
        .{ "ATS-M75", .dg2 },
        .{ "PVC-SDV", .pvc },
        .{ "XeLPG", .mtl },
        .{ "MTL-M", .mtl },
        .{ "MTL-S", .mtl },
        .{ "MTL-P", .mtl },
        .{ "MTL-H", .mtl },
        .{ "MTL-U", .mtl },
        .{ "ARL-U", .mtl },
        .{ "ARL-S", .mtl },
        .{ "XeLPGPlus", .arl_h },
        .{ "Xe2HPG", .bmg },
        .{ "BMG-G21", .bmg },
        .{ "BMG-G31", .bmg },
        .{ "Xe2LPG", .lnl },
        .{ "LNL-M", .lnl },
        .{ "PTL-H", .ptl },
        .{ "PTL-U", .ptl },
        .{ "NVL-HX", .nvl_s },
        .{ "NVL-UL", .nvl_s },
        .{ "NVL-H", .nvl_u },
        .{ "Xe3PLPG", .nvl_p },
        .{ "Xe3PXPC", .cri },
    };
    for (aliases) |alias| {
        if (eqlArchName(text, alias[0])) return alias[1];
    }
    return null;
}

fn eqlArchName(lhs: []const u8, rhs: []const u8) bool {
    if (lhs.len != rhs.len) return false;
    for (lhs, rhs) |a, b| {
        if (normalizeArchChar(a) != normalizeArchChar(b)) return false;
    }
    return true;
}

fn normalizeArchChar(char: u8) u8 {
    return if (char == '-') '_' else std.ascii.toLower(char);
}

/// Exact product names only: Arc B370/B390 are PTL, not BMG, and generic
/// marketing strings ("Intel(R) Arc(TM) Graphics", "Intel(R) UHD Graphics")
/// span multiple generations (including Meteor Lake, which has no unique
/// marketing name) and require `ip_version` or a specific `compute_capability`.
fn parseDeviceKind(text: []const u8) ?Arch {
    const name = stripIntelBrand(text);
    if (parseArch(name)) |arch| return arch;
    const products = [_]NamedArch{
        .{ "Iris(R) Xe", .gen12lp },
        .{ "Iris Xe", .gen12lp },
        .{ "Iris(R) Xe MAX", .gen12lp },
        .{ "Iris Xe MAX", .gen12lp },
        .{ "Iris(R) Xe MAX 100", .gen12lp },
        .{ "Iris Xe MAX 100", .gen12lp },
        .{ "Server GPU SG-18M", .gen12lp },
        .{ "UHD Graphics 710", .gen12lp },
        .{ "UHD Graphics 730", .gen12lp },
        .{ "UHD Graphics 750", .gen12lp },
        .{ "UHD Graphics P750", .gen12lp },
        .{ "UHD Graphics 770", .gen12lp },
        .{ "A770M", .dg2 },
        .{ "A730M", .dg2 },
        .{ "A550M", .dg2 },
        .{ "A370M", .dg2 },
        .{ "A350M", .dg2 },
        .{ "A570M", .dg2 },
        .{ "A530M", .dg2 },
        .{ "Pro A30M", .dg2 },
        .{ "Pro A40/A50", .dg2 },
        .{ "Pro A40", .dg2 },
        .{ "Pro A50", .dg2 },
        .{ "Pro A60M", .dg2 },
        .{ "Pro A60", .dg2 },
        .{ "A380E", .dg2 },
        .{ "A310E", .dg2 },
        .{ "A370E", .dg2 },
        .{ "A350E", .dg2 },
        .{ "A750E", .dg2 },
        .{ "A580E", .dg2 },
        .{ "A770", .dg2 },
        .{ "A750", .dg2 },
        .{ "A580", .dg2 },
        .{ "A380", .dg2 },
        // Older compute-runtime versions omit the A310 LP suffix.
        // https://github.com/intel/compute-runtime/blob/23.43.27642.40/shared/source/dll/devices/devices_base.inl#L52
        .{ "A310", .dg2 },
        .{ "A310 LP", .dg2 },
        .{ "A760A", .dg2 },
        .{ "Data Center GPU Flex 170", .dg2 },
        .{ "Data Center GPU Flex 140", .dg2 },
        .{ "Data Center GPU Flex 170V", .dg2 },
        .{ "Data Center GPU Max 1550", .pvc },
        .{ "Data Center GPU Max 1350", .pvc },
        .{ "Data Center GPU Max 1100", .pvc },
        .{ "Data Center GPU Max 1450", .pvc },
        .{ "Data Center GPU Max 1100C", .pvc },
        .{ "Data Center GPU Max 1550VG", .pvc_vg },
        .{ "B580", .bmg },
        .{ "B570", .bmg },
        .{ "Pro B60", .bmg },
        .{ "Pro B50", .bmg },
        .{ "Pro B65", .bmg },
        .{ "Pro B70", .bmg },
        .{ "B390", .ptl },
        .{ "B370", .ptl },
        .{ "130V", .lnl },
        .{ "140V", .lnl },
        .{ "130T", .arl_h },
        .{ "140T", .arl_h },
        .{ "Pro 140T", .arl_h },
        .{ "Ponte Vecchio", .pvc },
        .{ "Battlemage", .bmg },
    };
    for (products) |product| {
        if (std.ascii.eqlIgnoreCase(name, product[0])) return product[1];
    }
    return null;
}

fn stripIntelBrand(text: []const u8) []const u8 {
    var name = text;
    for ([_][]const u8{ "Intel(R) ", "Intel " }) |prefix| {
        if (std.ascii.startsWithIgnoreCase(name, prefix)) {
            name = name[prefix.len..];
            break;
        }
    }
    for ([_][]const u8{ " Graphics", " GPU" }) |suffix| {
        if (std.ascii.endsWithIgnoreCase(name, suffix)) {
            name = name[0 .. name.len - suffix.len];
            break;
        }
    }
    if (std.ascii.startsWithIgnoreCase(name, "Arc(TM) ")) return name[8..];
    if (std.ascii.startsWithIgnoreCase(name, "Arc ")) return name[4..];
    return name;
}

const test_capacities = [_]pjrt.NamedValue{
    .init(.int64, "core_count", 32),
    .init(.int64, "shared_memory_per_block_optin", 128 * KiB),
};

test "oneAPI discovery reconciles capacities, SLM flooring and malformed limits" {
    const restricted = [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "PVC"),
    } ++ test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "core_count", 16),
        .init(.int64, "shared_memory_per_block_optin", 70 * KiB),
    };
    const caps = try resolve("", &restricted);
    try std.testing.expectEqual(16, caps.limits.xeCoreCount);
    try std.testing.expectEqual(64 * KiB, caps.limits.slmPerWorkgroup);

    // Reported SLM above the architectural maximum floors to maxSlmPerWorkgroup.
    const excessive = try resolve("Intel Data Center GPU Max 1100", &.{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 256 * KiB),
    });
    try std.testing.expectEqual(128 * KiB, excessive.limits.slmPerWorkgroup);

    // Invalid duplicate limits are ignored regardless of attribute ordering.
    const invalid = [_]pjrt.NamedValue{
        .init(.string, "core_count", "32"),
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", 1 << 40),
        .init(.int64, "shared_memory_per_block_optin", -1),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
    };
    try std.testing.expectEqualDeep(caps, try resolve("", &(restricted ++ invalid)));
    try std.testing.expectEqualDeep(caps, try resolve("", &(invalid ++ restricted)));

    // Missing, non-positive, or sub-1 KiB capacities fail with InvalidDeviceProperties.
    for (test_capacities) |attr| {
        try std.testing.expectError(error.InvalidDeviceProperties, resolve("Intel Arc Pro B70", &.{attr}));
    }
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("Intel Arc Pro B70", &.{
        .init(.int64, "core_count", 0),
        .init(.int64, "shared_memory_per_block_optin", 128 * KiB),
    }));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("Intel Arc Pro B70", &.{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", KiB - 1),
    }));
}

test "oneAPI discovery enforces source precedence, families and contradiction checks" {
    const kind = "Intel(R) Arc(TM) Pro B70 Graphics";

    // Precedence: ip_version > compute_capability > device_kind; extra PJRT attributes ignored.
    const coords = [_]i64{ 0, 0, 0 };
    try std.testing.expectEqual(Arch.lnl, (try resolve("Intel(R) Arc(TM) Graphics", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "unknown"),
        .init(.int64, "ip_version", 0x05010004),
        .init(.string, "device_vendor", "Intel Corporation"),
        .init(.int64list, "coords", &coords),
    }))).arch);
    try std.testing.expectEqual(Arch.ptl, (try resolve("Intel Arc B580", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x07800004),
    }))).arch);
    try std.testing.expectEqual(Arch.dg2, (try resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "DG2_G10"),
    }))).arch);

    // Zero ip_version and "unknown" compute_capability fall back to exact device_kind only.
    try std.testing.expectEqual(Arch.bmg, (try resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "unknown"),
        .init(.int64, "ip_version", 0),
    }))).arch);
    try std.testing.expectError(error.UnsupportedArchitecture, resolve("Intel(R) Arc(TM) Graphics", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0),
    })));
    try std.testing.expectError(error.UnsupportedArchitecture, resolve("Intel(R) UHD Graphics", &test_capacities));

    // Equivalent duplicate attributes (aliases, case, "unknown") are accepted.
    try std.testing.expectEqual(Arch.bmg, (try resolve("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "BMG_G31"),
        .init(.string, "compute_capability", "bmg-g31"),
        .init(.string, "compute_capability", "BMG"),
        .init(.string, "compute_capability", "unknown"),
    }))).arch);

    // Broad family names validate against specific targets but never identify a SKU alone.
    const xe3 = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3")};
    const xe3_lpg = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3LPG")};
    const xe3p = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3P")};
    const hpc = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "XeHPC")};
    const nvl_u = [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x07814004)};
    const nvl_p = [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c28004)};
    const cri = [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c2c000)};

    try std.testing.expectEqual(Arch.ptl, (try resolve("Intel(R) Arc(TM) B390 GPU", &xe3_lpg)).arch);
    try std.testing.expectEqual(Arch.pvc_vg, (try resolve("Intel Data Center GPU Max 1550VG", &hpc)).arch);
    try std.testing.expectEqual(Arch.nvl_u, (try resolve("", &(xe3 ++ nvl_u))).arch);
    try std.testing.expectEqual(Arch.cri, (try resolve("", &(xe3 ++ cri))).arch);
    try std.testing.expectEqual(Arch.nvl_p, (try resolve("", &(xe3p ++ nvl_p))).arch);
    try std.testing.expectError(error.UnsupportedArchitecture, resolve("Intel(R) Graphics", &hpc));
    try std.testing.expectError(error.UnsupportedArchitecture, resolve("Intel(R) Graphics", &xe3p));

    // Contradictory attributes fail with InvalidDeviceProperties.
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "PVC"),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "Xe3"),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("Intel Arc B580", &xe3));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("", &(xe3_lpg ++ nvl_p)));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("", &(xe3p ++ nvl_u)));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "Xe3"),
        .init(.string, "compute_capability", "Xe3LPG"),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x08c28000),
        .init(.int64, "ip_version", 0x08c28004),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "BMG"),
        .init(.string, "compute_capability", "PVC"),
    })));

    // Malformed types/ranges -> InvalidDeviceProperties; unknown silicon/reserved bits -> UnsupportedArchitecture.
    for ([_]pjrt.NamedValue{
        .init(.int64, "ip_version", -1),
        .init(.int64, "ip_version", 1 << 40),
        .init(.string, "ip_version", "invalid"),
        .init(.int64, "compute_capability", 31),
    }) |malformed| {
        try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{malformed})));
    }
    for ([_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x0500c000),
        .init(.int64, "ip_version", 0x05008040),
        .init(.string, "compute_capability", "FUTURE"),
    }) |unsupported| {
        try std.testing.expectError(error.UnsupportedArchitecture, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{unsupported})));
    }
}

test "NVL-P enables 320 and 448 GRF modes only from B0 stepping" {
    const pre_b0 = try resolve("", &(test_capacities ++ [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c28003)}));
    const b0 = try resolve("", &(test_capacities ++ [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c28004)}));
    const unknown_ip = try resolve("", &(test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3PLPG")}));
    const lnl_b0 = try resolve("", &(test_capacities ++ [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x05010004)}));

    try std.testing.expect(!pre_b0.hasGrf320And448);
    try std.testing.expect(b0.hasGrf320And448);
    try std.testing.expectEqualDeep(pre_b0, unknown_ip);
    try std.testing.expect(!lnl_b0.hasGrf320And448);
}

test "oneAPI target-name normalization and IP bitfield decoding cover all architectures" {
    // Brand stripping, older/newer driver suffixes, and B390 (PTL) vs B580 (BMG) disambiguation.
    for ([_]NamedArch{
        .{ "Intel(R) Arc(TM) B390 GPU", .ptl },
        .{ "Intel(R) Arc(TM) B580 Graphics", .bmg },
        .{ "Intel(R) Arc(TM) A310 Graphics", .dg2 },
        .{ "Intel(R) Arc(TM) A310 LP Graphics", .dg2 },
        .{ "Intel(R) UHD Graphics 770", .gen12lp },
    }) |case| try std.testing.expectEqual(case[1], parseDeviceKind(case[0]));
    for ([_][]const u8{
        "Intel(R) Arc(TM) Graphics",
        "Intel(R) UHD Graphics",
        "Intel Arc A770junk",
        "Intel Arc B580 engineering sample",
    }) |name| try std.testing.expectEqual(null, parseDeviceKind(name));

    // Case and '-'/'_' normalization plus ambiguous bare "ARL" rejection.
    try std.testing.expectEqual(Arch.bmg, parseArch("bmg-g31"));
    try std.testing.expectEqual(Arch.bmg, parseArch("BMG_G31"));
    try std.testing.expectEqual(null, parseArch("ARL"));
    try std.testing.expectEqual(Arch.mtl, parseArch("arl_s"));
    try std.testing.expectEqual(Arch.arl_h, parseArch("ARL-H"));

    // Packed bitfield decoding across every modeled Arch plus reserved/unmapped rejections.
    const cases = [_]struct { u32, Arch }{
        .{ 0x03000000, .gen12lp },
        .{ 0x030dc008, .dg2 },
        .{ 0x030f0007, .pvc },
        .{ 0x030f4007, .pvc_vg },
        .{ 0x0311c004, .mtl },
        .{ 0x03128004, .arl_h },
        .{ 0x05008000, .bmg },
        .{ 0x05010004, .lnl },
        .{ 0x07800004, .ptl },
        .{ 0x0780c001, .wcl },
        .{ 0x07810004, .nvl_s },
        .{ 0x07814004, .nvl_u },
        .{ 0x08c28004, .nvl_p },
        .{ 0x08c2c000, .cri },
    };
    var covered: std.EnumSet(Arch) = .empty;
    for (cases) |case| {
        covered.insert(case[1]);
        try std.testing.expectEqual(case[1], IpVersion.decode(case[0]).arch());
    }
    try std.testing.expectEqual(std.EnumSet(Arch).full, covered);
    try std.testing.expectEqual(null, IpVersion.decode(0x05008040).arch());
    try std.testing.expectEqual(null, IpVersion.decode(0x0500c000).arch());
    try std.testing.expectEqual(null, IpVersion.decode(0xffffffff).arch());
}

test "oneAPI IP versions match the bundled ocloc targets" {
    if (comptime !platforms_options.oneapi_enabled) return error.SkipZigTest;

    const bazel = @import("bazel");
    const bazel_builtin = @import("bazel_builtin");

    const SupportedDevices = struct {
        device_ip_versions: []const u32,
        acronym: std.json.ArrayHashMap(u32),
    };

    const runfiles = try bazel.runfiles(bazel_builtin.current_repository);
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;

    // Older libzml_oneapi archives predate the ocloc manifest (allow_empty = True).
    const path = try runfiles.rlocation("libzml_oneapi/supported_devices.json", &buf) orelse return error.SkipZigTest;
    const source = std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, std.testing.allocator, .unlimited) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer std.testing.allocator.free(source);

    const parsed = try std.json.parseFromSlice(SupportedDevices, std.testing.allocator, source, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const devices = parsed.value;

    const ocloc_capacities = [_]pjrt.NamedValue{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 64 * KiB),
    };

    var covered = std.EnumSet(Arch).empty;
    var acronyms = devices.acronym.map.iterator();
    while (acronyms.next()) |entry| {
        const name = entry.key_ptr.*;
        const arch = parseArch(name) orelse {
            std.testing.failPrint("Unmodeled ocloc product {s}\n", .{name});
            return error.TestUnexpectedResult;
        };
        try std.testing.expectEqual(arch, IpVersion.decode(entry.value_ptr.*).arch());
        covered.insert(arch);
    }
    // ocloc may name only one stepping of a release.
    for (devices.device_ip_versions) |raw_ip| {
        const discovered = try resolve("Intel(R) Graphics", &(ocloc_capacities ++ [_]pjrt.NamedValue{
            .init(.int64, "ip_version", raw_ip),
        }));
        const ip = IpVersion.decode(raw_ip);
        for (devices.acronym.map.values()) |raw_named| {
            const named = IpVersion.decode(raw_named);
            if (named.architecture == ip.architecture and named.release == ip.release) {
                try std.testing.expectEqual(named.arch(), discovered.arch);
                break;
            }
        } else {
            std.testing.failPrint("Unmodeled ocloc IP 0x{x}\n", .{raw_ip});
            return error.TestUnexpectedResult;
        }
    }
    try std.testing.expectEqual(std.EnumSet(Arch).full, covered);
}

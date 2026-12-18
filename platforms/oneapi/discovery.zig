const std = @import("std");
const builtin = @import("builtin");

const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const Arch = Capabilities.Arch;
const log = std.log.scoped(.@"zml/platforms/oneapi");
const KiB = 1024;

const QueryError = error{ UnsupportedArchitecture, InvalidDeviceProperties };

fn fail(err: anytype, comptime fmt: []const u8, args: anytype) @TypeOf(err) {
    // Zig's test runner counts log.err as a failure even in expectError cases.
    if (!builtin.is_test) log.err(fmt, args);
    return err;
}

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

pub fn queryCapabilities(
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) QueryError!Capabilities {
    // Only the live device includes the raw IP version; older PJRT plugins
    // predate PJRT_Device_GetAttributes and only expose description attributes.
    const kind = description.kind(api);
    const attributes = device.attributes(api) catch |err| switch (err) {
        error.Unimplemented => {
            log.debug("PJRT plugin does not implement device attributes for '{s}', falling back to device description attributes", .{kind});
            return fromAttributes(kind, description.attributes(api));
        },
        else => return fail(error.InvalidDeviceProperties, "Failed to query PJRT device attributes for '{s}': {t}", .{ kind, err }),
    };
    defer attributes.deinit();
    return fromAttributes(kind, attributes.values);
}

fn fromAttributes(device_kind: []const u8, attributes: []const pjrt.NamedValue) QueryError!Capabilities {
    const Name = enum {
        compute_capability,
        ip_version,
        core_count,
        shared_memory_per_block_optin,
    };

    const device_name = if (device_kind.len == 0) "<unnamed>" else device_kind;
    var cc_arch: ?Arch = null;
    var cc_family: ?Family = null;
    var ip_version: ?u32 = null;
    var core_count: ?u32 = null;
    var shared_memory: ?u32 = null;
    for (attributes) |attr| {
        switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
            .compute_capability => {
                const value = switch (attr.value()) {
                    .string => |s| s,
                    else => return fail(error.InvalidDeviceProperties, "PJRT compute_capability for '{s}' must be a string, got {t}", .{ device_name, attr.kind() }),
                };
                if (value.len == 0 or std.ascii.eqlIgnoreCase(value, "unknown")) continue;
                if (parseArch(value)) |parsed| {
                    if (cc_arch) |existing| {
                        if (existing != parsed) {
                            return fail(error.InvalidDeviceProperties, "PJRT reported conflicting compute_capability architectures {t} and {t} for '{s}'", .{ existing, parsed, device_name });
                        }
                    } else {
                        cc_arch = parsed;
                    }
                } else if (Family.parse(value)) |family| {
                    if (cc_family) |existing| {
                        if (existing != family) {
                            return fail(error.InvalidDeviceProperties, "PJRT reported conflicting compute_capability families {t} and {t} for '{s}'", .{ existing, family, device_name });
                        }
                    } else {
                        cc_family = family;
                    }
                } else {
                    return fail(error.UnsupportedArchitecture, "Unsupported PJRT compute_capability '{s}' for '{s}'", .{ value, device_name });
                }
            },
            .ip_version => {
                const value = switch (attr.value()) {
                    .int64 => |raw| std.math.cast(u32, raw) orelse
                        return fail(error.InvalidDeviceProperties, "PJRT ip_version for '{s}' is outside the u32 range ({d})", .{ device_name, raw }),
                    else => return fail(error.InvalidDeviceProperties, "PJRT ip_version for '{s}' must be an int64, got {t}", .{ device_name, attr.kind() }),
                };
                if (value == 0) {
                    log.warn("Ignoring zero PJRT ip_version for '{s}'", .{device_name});
                    continue;
                }
                if (ip_version) |existing| {
                    if (existing != value) {
                        return fail(error.InvalidDeviceProperties, "PJRT reported conflicting ip_version values 0x{x} and 0x{x} for '{s}'", .{ existing, value, device_name });
                    }
                }
                ip_version = value;
            },
            .core_count => core_count = readLimit(device_name, attr, core_count),
            .shared_memory_per_block_optin => shared_memory = readLimit(device_name, attr, shared_memory),
        }
    }

    const ip = if (ip_version) |raw| IpVersion.decode(raw) else null;
    const ip_arch: ?Arch = if (ip) |version|
        version.arch() orelse return fail(error.UnsupportedArchitecture, "Unsupported PJRT ip_version 0x{x} for '{s}'", .{ ip_version.?, device_name })
    else
        null;

    if (ip_arch) |a| if (cc_arch) |b| if (a != b) {
        return fail(error.InvalidDeviceProperties, "PJRT ip_version and compute_capability for '{s}' resolve to conflicting architectures ({t} and {t})", .{ device_name, a, b });
    };

    // Older PJRT plugins expose only the Level Zero name and an "unknown" capability.
    const structured_arch = ip_arch orelse cc_arch;
    const kind_arch = parseDeviceKind(device_kind);
    const arch = structured_arch orelse kind_arch orelse
        return fail(error.UnsupportedArchitecture, "Cannot identify oneAPI architecture from PJRT device kind '{s}'", .{device_name});
    if (cc_family) |family| {
        if (!family.matches(arch)) {
            return fail(error.InvalidDeviceProperties, "PJRT compute_capability family {t} conflicts with architecture {t} for '{s}'", .{ family, arch, device_name });
        }
    }
    if (structured_arch == null) {
        log.debug("PJRT attributes do not specify a unique architecture, inferring {t} from device kind '{s}'", .{ arch, device_name });
    } else if (kind_arch) |named| {
        if (named != arch) log.warn("PJRT device kind '{s}' suggests {t}, using {t} from PJRT attributes", .{ device_name, named, arch });
    }

    // XLA forwards slices * subslices per slice and maxSharedLocalMemory
    // from Level Zero without checking that the values are positive.
    // PJRT 40c95c53933d, xla/stream_executor/sycl/sycl_device_description.cc:167-177,267-269,291-293
    // https://oneapi-src.github.io/level-zero-spec/level-zero/1.3.7/core/api.html
    const cores = core_count orelse return fail(error.InvalidDeviceProperties, "PJRT reported no valid core_count for '{s}'", .{device_name});
    const bytes = shared_memory orelse return fail(error.InvalidDeviceProperties, "PJRT reported no valid shared_memory_per_block_optin for '{s}'", .{device_name});
    const slm = arch.floorSlmBytes(bytes) orelse
        return fail(error.InvalidDeviceProperties, "PJRT shared_memory_per_block_optin of {d} bytes for '{s}' is below the smallest SLM allocation for {t}", .{ bytes, device_name, arch });
    if (slm != bytes) {
        log.warn("Rounding work-group SLM for '{s}' ({t}) down from {d} to {d} bytes, the largest encodable allocation within the reported limit", .{ device_name, arch, bytes, slm });
    }

    // NVL-P B0 (35.10.4) adds two GRF modes.
    var has_grf_320_and_448 = false;
    if (arch == .nvl_p) {
        if (ip) |version| {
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

fn readLimit(device_name: []const u8, attr: pjrt.NamedValue, previous: ?u32) ?u32 {
    const raw = switch (attr.value()) {
        .int64 => |value| value,
        else => {
            log.warn("Ignoring PJRT {s} of type {t} for '{s}', expected int64", .{ attr.name(), attr.kind(), device_name });
            return previous;
        },
    };
    if (raw <= 0 or raw > std.math.maxInt(u32)) {
        log.warn("Ignoring invalid PJRT {s} value {d} for '{s}', expected a positive u32", .{ attr.name(), raw, device_name });
        return previous;
    }
    const value: u32 = @intCast(raw);
    const other = previous orelse return value;
    const limit = @min(other, value);
    if (other != value) log.warn("PJRT reported conflicting {s} values {d} and {d} for '{s}', using {d}", .{ attr.name(), other, value, device_name, limit });
    return limit;
}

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

/// Intel HardwareIpVersion: architecture (31:22), release (21:14), reserved (13:6), revision (5:0).
/// https://github.com/intel/compute-runtime/blob/master/third_party/aot_config_headers/platforms.h
const IpVersion = packed struct(u32) {
    revision: u6,
    reserved: u8,
    release: u8,
    architecture: u10,

    fn decode(raw: u32) IpVersion {
        return @bitCast(raw);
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

test "oneAPI capabilities keep the smallest valid PJRT capacities and floor SLM to legal steps" {
    const attributes = [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "PVC"),
    } ++ test_capacities;
    const restricted = attributes ++ [_]pjrt.NamedValue{
        .init(.int64, "core_count", 16),
        .init(.int64, "shared_memory_per_block_optin", 70 * KiB),
    };
    const caps = try fromAttributes("", &restricted);
    try std.testing.expectEqual(16, caps.limits.xeCoreCount);
    try std.testing.expectEqual(64 * KiB, caps.limits.slmPerWorkgroup);
    try std.testing.expectEqual(128 * KiB, caps.arch.slmPerXeCore());

    const excessive = try fromAttributes("Intel Data Center GPU Max 1100", &.{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 256 * KiB),
    });
    try std.testing.expectEqual(128 * KiB, excessive.limits.slmPerWorkgroup);

    // Xe3P (16 KiB, 24 KiB) gap floors to 16 KiB.
    const xe3p_gap = try fromAttributes("", &.{
        .init(.string, "compute_capability", "Xe3PLPG"),
        .init(.int64, "core_count", 16),
        .init(.int64, "shared_memory_per_block_optin", 20 * KiB),
    });
    try std.testing.expectEqual(16 * KiB, xe3p_gap.limits.slmPerWorkgroup);

    const invalid = [_]pjrt.NamedValue{
        .init(.string, "core_count", "32"),
        .init(.int64, "core_count", -1),
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", 1 << 40),
        .init(.int64, "shared_memory_per_block_optin", -1),
        .init(.int64, "shared_memory_per_block_optin", 0),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
    };
    try std.testing.expectEqualDeep(caps, try fromAttributes("", &(restricted ++ invalid)));
    try std.testing.expectEqualDeep(caps, try fromAttributes("", &(invalid ++ restricted)));
}

test "oneAPI capabilities require positive core count and a legal local memory limit" {
    for (test_capacities) |attr| {
        try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("Intel Arc Pro B70", &.{attr}));
    }
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("Intel Arc Pro B70", &.{
        .init(.int64, "core_count", 0),
        .init(.int64, "shared_memory_per_block_optin", 128 * KiB),
    }));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("Intel Arc Pro B70", &.{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 0),
    }));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("Intel Arc Pro B70", &.{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", KiB - 1),
    }));
}

test "oneAPI discovery prefers ip_version and distinguishes malformed properties" {
    const lnl = try fromAttributes("Intel(R) Arc(TM) Graphics", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "unknown"),
        .init(.int64, "ip_version", 0x05010004),
    }));
    try std.testing.expectEqual(Arch.lnl, lnl.arch);

    const ip = try fromAttributes("Intel Arc B580", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x07800004),
    }));
    try std.testing.expectEqual(Arch.ptl, ip.arch);

    const pvc = try fromAttributes("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "PVC"),
    }));
    try std.testing.expectEqual(Arch.pvc, pvc.arch);

    for ([_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x0500c000),
        .init(.string, "compute_capability", "FUTURE"),
    }) |unsupported| {
        try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel Arc B580", &(test_capacities ++ [_]pjrt.NamedValue{unsupported})));
    }
    for ([_]pjrt.NamedValue{
        .init(.int64, "ip_version", -1),
        .init(.int64, "ip_version", 1 << 40),
        .init(.string, "ip_version", "invalid"),
        .init(.int64, "compute_capability", 31),
    }) |malformed| {
        try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("Intel Arc B580", &(test_capacities ++ [_]pjrt.NamedValue{malformed})));
    }
    // Zero ip_version is treated as unavailable so discovery falls back cleanly.
    const zeroIpFallback = try fromAttributes("Intel Arc Pro B70", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0),
    }));
    try std.testing.expectEqual(Arch.bmg, zeroIpFallback.arch);
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel(R) Arc(TM) Graphics", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0),
    })));
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel(R) Arc(TM) Graphics", &test_capacities));
}

test "oneAPI recognizes older driver names without ip_version" {
    const attrs = [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "unknown"),
        .init(.int64, "core_count", 6),
        .init(.int64, "shared_memory_per_block_optin", 64 * KiB),
    };
    for ([_][]const u8{ "Intel(R) Arc(TM) A310 Graphics", "Intel(R) Arc(TM) A310 LP Graphics" }) |name| {
        const caps = try fromAttributes(name, &attrs);
        try std.testing.expectEqual(Arch.dg2, caps.arch);
        try std.testing.expectEqual(6, caps.limits.xeCoreCount);
        try std.testing.expectEqual(64 * KiB, caps.limits.slmPerWorkgroup);
    }
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel(R) UHD Graphics", &attrs));
}

test "Arc Pro B70 PJRT attributes, precedence and contradiction checks" {
    const kind = "Intel(R) Arc(TM) Pro B70 Graphics";
    for (0..2) |ordinal| {
        const coords = [_]i64{ 0, 0, @intCast(ordinal) };
        const caps = try fromAttributes(kind, &(test_capacities ++ [_]pjrt.NamedValue{
            .init(.string, "compute_capability", "unknown"),
            .init(.string, "device_vendor", "Intel Corporation"),
            .init(.string, "fabric_uuid", ""),
            .init(.int64list, "coords", &coords),
            .init(.int64, "slice_index", 0),
            .init(.int64, "partition_index", 0),
            .init(.int64, "device_memory_bytes_limit", 32530182144),
        }));
        try std.testing.expectEqual(Arch.bmg, caps.arch);
        try std.testing.expectEqual(Capabilities.Generation.xe2_hpg, caps.arch.generation());
        try std.testing.expectEqual(32, caps.limits.xeCoreCount);
        try std.testing.expectEqual(256, caps.limits.xeCoreCount * caps.arch.vectorEnginesPerXeCore());
        try std.testing.expectEqual(160 * KiB, caps.arch.slmPerXeCore());
        try std.testing.expectEqual(128 * KiB, caps.limits.slmPerWorkgroup);
    }
    const attrs = test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "BMG_G31"),
    };
    try std.testing.expectEqual(Arch.bmg, (try fromAttributes("", &attrs)).arch);
    // Equivalent duplicate attributes are accepted (including aliases and "unknown").
    try std.testing.expectEqual(Arch.bmg, (try fromAttributes("", &(attrs ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "bmg-g31"),
        .init(.string, "compute_capability", "BMG"),
        .init(.string, "compute_capability", "unknown"),
    }))).arch);
    // Structured compute_capability overrides marketing device_kind.
    try std.testing.expectEqual(Arch.dg2, (try fromAttributes(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "DG2_G10"),
    }))).arch);

    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "PVC"),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "Xe3"),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("", &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "Xe3"),
        .init(.string, "compute_capability", "Xe3LPG"),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x08c28000),
        .init(.int64, "ip_version", 0x08c28004),
    })));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "BMG"),
        .init(.string, "compute_capability", "PVC"),
    })));

    for ([_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008040),
        .init(.string, "compute_capability", "BMG_G99"),
    }) |attr| try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes(kind, &(test_capacities ++ [_]pjrt.NamedValue{attr})));
}

test "NVL-P exposes 320 and 448 GRFs only with a known B0 or later IP" {
    const capacities = [_]pjrt.NamedValue{
        .init(.int64, "core_count", 16),
        .init(.int64, "shared_memory_per_block_optin", 192 * KiB),
    };
    const a0 = try fromAttributes("", &(capacities ++ [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c28000)}));
    const b0 = try fromAttributes("", &(capacities ++ [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c28004)}));
    const b1 = try fromAttributes("", &(capacities ++ [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c28005)}));
    const unknown = try fromAttributes("", &(capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3PLPG")}));
    try std.testing.expectEqual(Capabilities.Generation.xe3p_lpg, b0.arch.generation());
    try std.testing.expectEqual(192 * KiB, b0.limits.slmPerWorkgroup);
    try std.testing.expectEqualDeep(a0, unknown);
    try std.testing.expectEqualDeep(b0, b1);
    try std.testing.expectEqual(null, a0.maxSubgroupsPerXeCore(320));
    try std.testing.expectEqual(null, a0.maxSubgroupsPerXeCore(448));
    try std.testing.expectEqual(24, b0.maxSubgroupsPerXeCore(320));
    try std.testing.expectEqual(16, b0.maxSubgroupsPerXeCore(448));
    try std.testing.expectEqual(16, a0.maxSubgroupsPerXeCore(512));
    try std.testing.expectEqual(16, b0.maxSubgroupsPerXeCore(512));
}

test "oneAPI family names match their generations and reject mismatches" {
    const xe3 = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3")};
    const xe3_lpg = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3LPG")};
    const xe3p = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "Xe3P")};
    const hpc = test_capacities ++ [_]pjrt.NamedValue{.init(.string, "compute_capability", "XeHPC")};
    try std.testing.expectEqual(Arch.ptl, (try fromAttributes("Intel(R) Arc(TM) B390 GPU", &xe3_lpg)).arch);
    try std.testing.expectEqual(Arch.pvc_vg, (try fromAttributes("Intel Data Center GPU Max 1550VG", &hpc)).arch);

    const nvl_u = [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x07814004)};
    const nvl_p = [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c28004)};
    const cri = [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x08c2c000)};
    try std.testing.expectEqual(Arch.nvl_u, (try fromAttributes("", &(xe3_lpg ++ nvl_u))).arch);
    try std.testing.expectEqual(Arch.nvl_u, (try fromAttributes("", &(xe3 ++ nvl_u))).arch);
    try std.testing.expectEqual(Arch.nvl_p, (try fromAttributes("", &(xe3 ++ nvl_p))).arch);
    try std.testing.expectEqual(Arch.cri, (try fromAttributes("", &(xe3 ++ cri))).arch);
    try std.testing.expectEqual(Arch.nvl_p, (try fromAttributes("", &(xe3p ++ nvl_p))).arch);
    try std.testing.expectEqual(Arch.cri, (try fromAttributes("Intel Arc B580", &(xe3p ++ cri))).arch);

    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("Intel Arc B580", &xe3));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("", &(xe3_lpg ++ nvl_p)));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes("", &(xe3p ++ nvl_u)));
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel(R) Graphics", &hpc));
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel(R) Graphics", &xe3p));
}

test "Intel product discovery distinguishes discrete and integrated graphics" {
    const cases = [_]NamedArch{
        .{ "Intel(R) Arc(TM) Pro A60 Graphics", .dg2 },
        .{ "Intel Arc Pro A40/A50", .dg2 },
        .{ "Intel(R) Arc(TM) B390 GPU", .ptl },
        .{ "Intel Arc B370", .ptl },
        .{ "Intel(R) Arc(TM) B580 Graphics", .bmg },
        .{ "Intel Arc Pro B70", .bmg },
        .{ "Intel Arc 140V", .lnl },
        .{ "Intel Arc 130T", .arl_h },
        .{ "Intel(R) Arc(TM) Pro 140T GPU", .arl_h },
        .{ "Intel Iris Xe Graphics", .gen12lp },
        .{ "Intel(R) Iris(R) Xe MAX Graphics", .gen12lp },
        .{ "Intel(R) UHD Graphics 770", .gen12lp },
        .{ "Intel Data Center GPU Max 1550VG", .pvc_vg },
    };
    for (cases) |case| try std.testing.expectEqual(case[1], parseDeviceKind(case[0]));
    for ([_][]const u8{ "Intel(R) Arc(TM) Graphics", "Intel(R) Graphics", "Intel Arc B999 GPU", "Intel Arc Pro A999", "Intel Arc A770junk", "Intel Arc B580 engineering sample" }) |name| {
        try std.testing.expectEqual(null, parseDeviceKind(name));
    }
    for ([_][]const u8{ "BMG_G21", "BMG-G21", "bmg_g31", "BMG-G31" }) |variant| try std.testing.expectEqual(Arch.bmg, parseArch(variant));
    for ([_][]const u8{ "DG2_G10", "DG2-G10", "dg2_g11", "DG2-G11", "DG2_G12", "DG2-G12", "acm_g10" }) |variant| try std.testing.expectEqual(Arch.dg2, parseArch(variant));
    try std.testing.expectEqual(null, parseArch("unknown"));
    try std.testing.expectEqual(null, parseArch("ARL"));
    try std.testing.expectEqual(Arch.mtl, parseArch("ARL-S"));
    try std.testing.expectEqual(Arch.mtl, parseArch("arl_s"));
    try std.testing.expectEqual(Arch.arl_h, parseArch("ARL-H"));
    try std.testing.expectEqual(Arch.arl_h, parseArch("arl_h"));
    try std.testing.expectEqual(Arch.pvc_vg, parseArch("PVC-VG"));
    try std.testing.expectEqual(Arch.pvc_vg, parseArch("pvc_vg"));
    try std.testing.expectEqual(Arch.nvl_p, parseArch("NVL-P"));
    try std.testing.expectEqual(Arch.nvl_p, parseArch("nvl_p"));
    try std.testing.expectEqual(Arch.gen12lp, parseArch("adl_s"));
    try std.testing.expectEqual(Arch.ptl, parseArch("ptl_h"));
}

test "Intel IP versions preserve architecture and release boundaries" {
    const cases = [_]struct { u32, Arch }{
        .{ 0x03000000, .gen12lp },
        .{ 0x07810004, .nvl_s },
        .{ 0x07814004, .nvl_u },
        .{ 0x08c28004, .nvl_p },
        .{ 0x08c2c000, .cri },
        .{ 0x030dc008, .dg2 },
        .{ 0x030f0007, .pvc },
        .{ 0x030f4007, .pvc_vg },
        .{ 0x05008000, .bmg },
        .{ 0x0311c004, .mtl },
        .{ 0x03128004, .arl_h },
        .{ 0x05010004, .lnl },
        .{ 0x07800004, .ptl },
        .{ 0x0780c001, .wcl },
    };
    var covered: std.EnumSet(Arch) = .empty;
    for (cases) |case| {
        covered.insert(case[1]);
        try std.testing.expectEqual(case[1], IpVersion.decode(case[0]).arch());
    }
    for (std.meta.tags(Arch)) |target| try std.testing.expect(covered.contains(target));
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
        const discovered = try fromAttributes("Intel(R) Graphics", &(test_capacities ++ [_]pjrt.NamedValue{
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

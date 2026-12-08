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
    _: std.Io,
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) QueryError!Capabilities {
    const kind = description.kind(api);
    const attributes = device.attributes(api) catch |err| {
        return fail(error.InvalidDeviceProperties, "Failed to query PJRT device attributes for '{s}': {t}", .{ kind, err });
    };
    defer attributes.deinit();
    return resolve(kind, attributes.values);
}

// Each required PJRT property below is populated by XLA's CreateOneApiDeviceDescription
// (which fails on zeDeviceGetProperties / zeDeviceGetComputeProperties errors before
// queryCapabilities runs) using the bundled libze_intel_gpu.so.1 (compute-runtime 26.40)
// and forwarded on addressable devices by StreamExecutorGpuClient.
// https://github.com/openxla/xla/blob/eba98f81411c645d3fb4f130172a4c64d9293502/xla/stream_executor/sycl/sycl_device_description.cc#L167-L294
// https://github.com/openxla/xla/blob/eba98f81411c645d3fb4f130172a4c64d9293502/xla/pjrt/gpu/se_gpu_pjrt_client.cc#L2339-L2362
fn resolve(device_kind: []const u8, attributes: []const pjrt.NamedValue) QueryError!Capabilities {
    const device_name = if (device_kind.len == 0) "<unnamed>" else device_kind;
    const reported = try PjrtProperties.read(device_name, attributes);

    // 1. Identify the Xe architecture directly from Level Zero's raw ip_version.
    // XLA's compute_capability string is a lossy projection of this exact same
    // ip_version (e.g. XeHPC merges pvc and pvc_vg; Xe3 merges ptl/wcl/nvl_s/nvl_u),
    // and device_kind marketing strings are often generic ("Intel(R) Arc(TM) Graphics").
    // Must fail when missing or unrecognized: SIMD width, GRF geometry, SLM encoding
    // steps, work-group ceiling, and XMX/DPAS/FP8/block2d support vary across silicon.
    const ip_version = reported.ip_version orelse
        return fail(error.InvalidDeviceProperties, "PJRT did not report ip_version for '{s}'", .{device_name});
    const arch = ip_version.arch() orelse
        return fail(error.UnsupportedArchitecture, "Unsupported PJRT ip_version 0x{x} for '{s}'", .{ ip_version.raw(), device_name });

    // 2. Validate device capacities forwarded from Level Zero by XLA.
    // Always populated by XLA on Gen12LP+ GPUs from zeDeviceGetProperties (numSlices *
    // numSubslicesPerSlice) and zeDeviceGetComputeProperties (maxSharedLocalMemory), though
    // XLA forwards both without checking positivity; critical for grid sizing and SLM tiling.
    // https://oneapi-src.github.io/level-zero-spec/level-zero/1.3.7/core/api.html
    const cores = reported.core_count orelse
        return fail(error.InvalidDeviceProperties, "PJRT reported no valid core_count for '{s}'", .{device_name});
    const slm_bytes = reported.max_slm_per_workgroup orelse
        return fail(error.InvalidDeviceProperties, "PJRT reported no valid shared_memory_per_block_optin for '{s}'", .{device_name});
    var caps: Capabilities = .{
        .arch = arch,
        .xe_core_count = cores,
        .max_slm_per_workgroup = slm_bytes,
    };
    const slm = caps.floorSlmBytes(slm_bytes) orelse
        return fail(error.InvalidDeviceProperties, "PJRT shared_memory_per_block_optin of {d} bytes for '{s}' is below the smallest SLM allocation for {t}", .{ slm_bytes, device_name, arch });
    if (slm != slm_bytes) {
        log.warn("Rounding work-group SLM for '{s}' ({t}) down from {d} to {d} bytes, the largest encodable allocation within the reported limit", .{ device_name, arch, slm_bytes, slm });
    }
    caps.max_slm_per_workgroup = slm;
    return caps;
}

// Bundled libzml_oneapi.so sets core_count and shared_memory_per_block_optin in
// StreamExecutorGpuTopologyDescription::SetupDeviceDescription and attaches raw
// Level Zero ip_version on addressable oneAPI devices in StreamExecutorGpuClient.
const PjrtProperties = struct {
    ip_version: ?IpVersion = null,
    core_count: ?u32 = null,
    max_slm_per_workgroup: ?u32 = null,

    fn read(device_name: []const u8, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
        const Name = enum {
            ip_version,
            core_count,
            shared_memory_per_block_optin,
        };

        var reported: PjrtProperties = .{};
        for (attributes) |attr| {
            switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
                .ip_version => {
                    // Required non-zero u32 carrying Level Zero ze_device_ip_version_ext_t.ipVersion,
                    // always populated on Gen12LP+ by bundled libze_intel_gpu.so.1; zero, wrong type,
                    // out-of-u32 range, or conflicting duplicates indicate malformed PJRT metadata.
                    const raw_ip = switch (attr.value()) {
                        .int64 => |raw| (if (raw > 0) std.math.cast(u32, raw) else null) orelse
                            return fail(error.InvalidDeviceProperties, "PJRT ip_version for '{s}' must be a positive u32, got {d}", .{ device_name, raw }),
                        else => return fail(error.InvalidDeviceProperties, "PJRT ip_version for '{s}' must be an int64, got {t}", .{ device_name, attr.kind() }),
                    };
                    const version = IpVersion.decode(raw_ip);
                    if (reported.ip_version) |existing| {
                        if (existing != version) {
                            return fail(error.InvalidDeviceProperties, "PJRT reported conflicting ip_version values 0x{x} and 0x{x} for '{s}'", .{ existing.raw(), version.raw(), device_name });
                        }
                    }
                    reported.ip_version = version;
                },
                .core_count => reported.core_count = readLimit(device_name, attr, reported.core_count),
                .shared_memory_per_block_optin => reported.max_slm_per_workgroup = readLimit(device_name, attr, reported.max_slm_per_workgroup),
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

const test_capacities = [_]pjrt.NamedValue{
    .init(.int64, "core_count", 32),
    .init(.int64, "shared_memory_per_block_optin", 128 * KiB),
};

test "oneAPI discovery reconciles capacities, SLM flooring and malformed limits" {
    const pvc_ip = [_]pjrt.NamedValue{.init(.int64, "ip_version", 0x030f0007)};
    const restricted = pvc_ip ++ test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "core_count", 16),
        .init(.int64, "shared_memory_per_block_optin", 70 * KiB),
    };
    const caps = try resolve("", &restricted);
    try std.testing.expectEqual(Arch.pvc, caps.arch);
    try std.testing.expectEqual(16, caps.xe_core_count);
    try std.testing.expectEqual(64 * KiB, caps.max_slm_per_workgroup);

    // Reported SLM above the architectural maximum floors to the largest encodable step.
    const excessive = try resolve("Intel Data Center GPU Max 1100", &(pvc_ip ++ [_]pjrt.NamedValue{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 256 * KiB),
    }));
    try std.testing.expectEqual(128 * KiB, excessive.max_slm_per_workgroup);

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

    // Missing, non-positive, out-of-u32, or sub-1 KiB capacities fail with InvalidDeviceProperties;
    // maxInt(u32) core_count is accepted.
    try std.testing.expectEqual(std.math.maxInt(u32), (try resolve("Intel Arc Pro B70", &(pvc_ip ++ [_]pjrt.NamedValue{
        .init(.int64, "core_count", std.math.maxInt(u32)),
        .init(.int64, "shared_memory_per_block_optin", 128 * KiB),
    }))).xe_core_count);
    for (test_capacities) |attr| {
        try std.testing.expectError(error.InvalidDeviceProperties, resolve("Intel Arc Pro B70", &(pvc_ip ++ [_]pjrt.NamedValue{attr})));
    }
    for ([_]pjrt.NamedValue{
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", -1),
        .init(.int64, "core_count", @as(i64, std.math.maxInt(u32)) + 1),
    }) |bad_cores| {
        try std.testing.expectError(error.InvalidDeviceProperties, resolve("Intel Arc Pro B70", &(pvc_ip ++ [_]pjrt.NamedValue{
            bad_cores,
            .init(.int64, "shared_memory_per_block_optin", 128 * KiB),
        })));
    }
    for ([_]i64{ 0, KiB - 1 }) |bad_slm| {
        try std.testing.expectError(error.InvalidDeviceProperties, resolve("Intel Arc Pro B70", &(pvc_ip ++ [_]pjrt.NamedValue{
            .init(.int64, "core_count", 32),
            .init(.int64, "shared_memory_per_block_optin", bad_slm),
        })));
    }
}

test "oneAPI discovery validates ip_version presence, conflicts, types and bitfields" {
    const kind = "Intel(R) Arc(TM) Pro B70 Graphics";
    const coords = [_]i64{ 0, 0, 0 };

    // Duplicate matching ip_version and extra PJRT attributes (including compute_capability) are accepted.
    try std.testing.expectEqual(Arch.bmg, (try resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x05008000),
        .init(.int64, "ip_version", 0x05008000),
        .init(.string, "compute_capability", "Xe2HPG"),
        .init(.string, "device_vendor", "Intel Corporation"),
        .init(.int64list, "coords", &coords),
    }))).arch);

    // Missing, zero, out-of-range, wrong-typed, or conflicting ip_version -> InvalidDeviceProperties.
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &test_capacities));
    for ([_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0),
        .init(.int64, "ip_version", -1),
        .init(.int64, "ip_version", 1 << 40),
        .init(.string, "ip_version", "invalid"),
    }) |malformed| {
        try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{malformed})));
        // Valid + malformed duplicate fails in either attribute order.
        const valid = pjrt.NamedValue.init(.int64, "ip_version", 0x05008000);
        try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{ valid, malformed })));
        try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{ malformed, valid })));
    }
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{
        .init(.int64, "ip_version", 0x08c28000),
        .init(.int64, "ip_version", 0x08c28004),
    })));

    // Unmapped silicon or non-zero reserved bits -> UnsupportedArchitecture.
    for ([_]i64{ 0x0500c000, 0x05008040, 0xffffffff }) |unsupported| {
        try std.testing.expectError(error.UnsupportedArchitecture, resolve(kind, &(test_capacities ++ [_]pjrt.NamedValue{
            .init(.int64, "ip_version", unsupported),
        })));
    }

    // Packed bitfield decoding covers every modeled Arch.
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

    const path = try runfiles.rlocation("libzml_oneapi/supported_devices.json", &buf) orelse
        return error.FileNotFound;
    const source = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, std.testing.allocator, .unlimited);
    defer std.testing.allocator.free(source);

    const parsed = try std.json.parseFromSlice(SupportedDevices, std.testing.allocator, source, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const devices = parsed.value;

    const ocloc_capacities = [_]pjrt.NamedValue{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 64 * KiB),
    };

    const testAcronymArch = struct {
        fn parse(name: []const u8) ?Arch {
            const eql = struct {
                fn run(a: []const u8, b: []const u8) bool {
                    if (a.len != b.len) return false;
                    for (a, b) |ca, cb| {
                        const na = if (ca == '-') '_' else std.ascii.toLower(ca);
                        const nb = if (cb == '-') '_' else std.ascii.toLower(cb);
                        if (na != nb) return false;
                    }
                    return true;
                }
            }.run;
            for (std.enums.values(Arch)) |arch| {
                if (eql(name, @tagName(arch))) return arch;
            }
            const aliases = [_]struct { []const u8, Arch }{
                .{ "TGL", .gen12lp },   .{ "TGLLP", .gen12lp }, .{ "RKL", .gen12lp },
                .{ "ADL-S", .gen12lp }, .{ "RPL-S", .gen12lp }, .{ "ADL-P", .gen12lp },
                .{ "RPL-P", .gen12lp }, .{ "ADL-N", .gen12lp }, .{ "DG1", .gen12lp },
                .{ "DG2-G10", .dg2 },   .{ "DG2-G11", .dg2 },   .{ "DG2-G12", .dg2 },
                .{ "ACM-G10", .dg2 },   .{ "ACM-G11", .dg2 },   .{ "ACM-G12", .dg2 },
                .{ "ATS-M150", .dg2 },  .{ "ATS-M75", .dg2 },   .{ "PVC-SDV", .pvc },
                .{ "MTL-M", .mtl },     .{ "MTL-S", .mtl },     .{ "MTL-P", .mtl },
                .{ "MTL-H", .mtl },     .{ "MTL-U", .mtl },     .{ "ARL-U", .mtl },
                .{ "ARL-S", .mtl },     .{ "BMG-G21", .bmg },   .{ "BMG-G31", .bmg },
                .{ "LNL-M", .lnl },     .{ "PTL-H", .ptl },     .{ "PTL-U", .ptl },
                .{ "NVL-HX", .nvl_s },  .{ "NVL-UL", .nvl_s },  .{ "NVL-H", .nvl_u },
            };
            for (aliases) |alias| {
                if (eql(name, alias[0])) return alias[1];
            }
            return null;
        }
    }.parse;

    var covered = std.EnumSet(Arch).empty;
    var acronyms = devices.acronym.map.iterator();
    while (acronyms.next()) |entry| {
        const name = entry.key_ptr.*;
        const arch = testAcronymArch(name) orelse {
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

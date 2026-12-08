const std = @import("std");
const builtin = @import("builtin");

const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const Arch = Capabilities.Arch;
const TargetFeatures = Capabilities.TargetFeatures;
const TargetFeatureState = Capabilities.TargetFeatureState;
const log = std.log.scoped(.@"zml/platforms/rocm");
const KiB = 1024;
const MiB = 1024 * KiB;

const QueryError = error{ Unavailable, UnsupportedArchitecture, InvalidDeviceProperties };

fn fail(err: anytype, comptime fmt: []const u8, args: anytype) @TypeOf(err) {
    // Zig's test runner counts log.err as a failure even in expectError cases.
    if (!builtin.is_test) log.err(fmt, args);
    return err;
}

fn lookupSymbol(handle: *anyopaque, comptime symbol: [:0]const u8) QueryError!@TypeOf(&@field(c, symbol)) {
    const ptr = std.c.dlsym(handle, symbol) orelse
        return fail(error.Unavailable, "Missing required symbol {s} in libamdhip64.so.7", .{symbol});
    return @ptrCast(@alignCast(ptr));
}

/// Query the addressable PJRT device without switching the HIP current device.
pub fn queryCapabilities(
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
    hip_handle: *anyopaque,
) QueryError!Capabilities {
    // StreamExecutor looks up the HIP device description with this ordinal.
    const ordinal = device.localHardwareId(api);
    const reported = try PjrtProperties.read(ordinal, description.attributes(api));

    // Use the exact bundled libamdhip64.so.7 handle cached during rocm.load()
    // and import the same hipGetDevicePropertiesR0600 ABI as XLA, even when the
    // bundled userspace runs on an older host kernel driver.
    // PJRT 40c95c53933d, xla/stream_executor/rocm/rocm_executor.cc:1007-1136
    const getProperties = try lookupSymbol(hip_handle, "hipGetDevicePropertiesR0600");
    var props: c.ZmlHipDeviceProperties = undefined;
    const status = c.zmlHipGetDeviceProperties(getProperties, ordinal, &props);
    if (status != c.hipSuccess) return fail(error.InvalidDeviceProperties, "hipGetDevicePropertiesR0600({d}) failed with HIP error {d}", .{ ordinal, status });

    // XCC count is absent from hipDeviceProp_t and queried from the bundled
    // libamdhip64.so.7 via hipDeviceGetAttribute (libhsakmt defaults NumXcc to
    // 1 on single-XCC architectures and older host kernels).
    const getAttribute = try lookupSymbol(hip_handle, "hipDeviceGetAttribute");
    var xccCount: c_int = 0;
    const xccStatus = getAttribute(&xccCount, c.hipDeviceAttributeNumberOfXccs, ordinal);
    if (xccStatus != c.hipSuccess) {
        return fail(error.InvalidDeviceProperties, "Device {d} hipDeviceGetAttribute(hipDeviceAttributeNumberOfXccs) failed with HIP error {d}", .{ ordinal, xccStatus });
    }
    return resolve(reported, props, xccCount);
}

const ParsedTarget = struct {
    arch: Arch,
    features: TargetFeatures,
};

/// Parses an AMDHSA target ID (`gfxNNN[:sramecc±][:xnack±]`), distinguishing
/// unrecognized targets/features from malformed or contradictory suffixes.
fn parseTarget(text: []const u8) error{ UnsupportedArchitecture, InvalidDeviceProperties }!ParsedTarget {
    const FeatureToken = enum { @"sramecc+", @"sramecc-", @"xnack+", @"xnack-" };
    var parts = std.mem.splitScalar(u8, text, ':');
    const arch = std.meta.stringToEnum(Arch, parts.first()) orelse return error.UnsupportedArchitecture;
    var features: TargetFeatures = .any;
    while (parts.next()) |token| {
        if (token.len == 0) return error.InvalidDeviceProperties;
        const parsed: TargetFeatures = switch (std.meta.stringToEnum(FeatureToken, token) orelse return error.UnsupportedArchitecture) {
            .@"sramecc+" => .{ .sramecc = .on, .xnack = .any },
            .@"sramecc-" => .{ .sramecc = .off, .xnack = .any },
            .@"xnack+" => .{ .sramecc = .any, .xnack = .on },
            .@"xnack-" => .{ .sramecc = .any, .xnack = .off },
        };
        features = mergeTargetFeatures(features, parsed) orelse return error.InvalidDeviceProperties;
    }
    return .{ .arch = arch, .features = features };
}

/// Reconciles AMDHSA target-ID feature polarities between PJRT and HIP:
/// concrete opposing polarities (`on` vs `off`) conflict; `any` yields to concrete.
fn mergeTargetFeatures(lhs: TargetFeatures, rhs: TargetFeatures) ?TargetFeatures {
    return .{
        .sramecc = mergeFeatureState(lhs.sramecc, rhs.sramecc) orelse return null,
        .xnack = mergeFeatureState(lhs.xnack, rhs.xnack) orelse return null,
    };
}

fn mergeFeatureState(a: TargetFeatureState, b: TargetFeatureState) ?TargetFeatureState {
    if (a == b) return a;
    if (a == .any) return b;
    if (b == .any) return a;
    return null;
}

// PJRT publishes device limits read from this HIP snapshot. Restrict the
// runtime values if the addressable PJRT device has narrower capacities.
// PJRT 40c95c53933d, xla/pjrt/gpu/se_gpu_pjrt_client.cc:1899-1908
const PjrtProperties = struct {
    ordinal: i32,
    arch: Arch,
    targetFeatures: TargetFeatures = .any,
    multiprocessorCount: ?u32 = null,
    ldsPerWorkgroupOptin: ?u32 = null,

    fn read(ordinal: i32, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
        if (ordinal < 0) return fail(error.InvalidDeviceProperties, "PJRT returned invalid HIP device ordinal {d}", .{ordinal});

        const Name = enum {
            compute_capability,
            core_count,
            shared_memory_per_block_optin,
        };
        var arch: ?Arch = null;
        var targetFeatures: TargetFeatures = .any;
        var multiprocessorCount: ?u32 = null;
        var ldsPerWorkgroupOptin: ?u32 = null;
        for (attributes) |attr| {
            switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
                .compute_capability => {
                    // Wrong-typed compute_capability is malformed PJRT metadata, not an
                    // unknown GPU architecture (matches CUDA, oneAPI, and Metal discovery).
                    const value = switch (attr.value()) {
                        .string => |s| s,
                        else => return fail(error.InvalidDeviceProperties, "Device {d} PJRT compute_capability must be a string, got {t}", .{ ordinal, attr.kind() }),
                    };
                    const parsed = parseTarget(value) catch |err|
                        return fail(err, "Device {d} has {s} PJRT compute_capability '{s}'", .{
                            ordinal,
                            if (err == error.UnsupportedArchitecture) "unsupported" else "invalid",
                            value,
                        });
                    // Reject contradictory duplicate compute_capability attributes instead
                    // of silently letting the first or last value win.
                    if (arch) |existing| {
                        if (existing != parsed.arch) {
                            return fail(error.InvalidDeviceProperties, "Device {d} PJRT reported conflicting architectures {t} and {t}", .{ ordinal, existing, parsed.arch });
                        }
                    } else {
                        arch = parsed.arch;
                    }
                    targetFeatures = mergeTargetFeatures(targetFeatures, parsed.features) orelse
                        return fail(error.InvalidDeviceProperties, "Device {d} PJRT compute_capability '{s}' conflicts with previous features (sramecc={t}, xnack={t})", .{
                            ordinal, value, targetFeatures.sramecc, targetFeatures.xnack,
                        });
                },
                .core_count => multiprocessorCount = readLimit(ordinal, attr, multiprocessorCount),
                .shared_memory_per_block_optin => ldsPerWorkgroupOptin = readLimit(ordinal, attr, ldsPerWorkgroupOptin),
            }
        }
        return .{
            .ordinal = ordinal,
            .arch = arch orelse return fail(error.UnsupportedArchitecture, "PJRT did not report compute_capability for device {d}", .{ordinal}),
            .targetFeatures = targetFeatures,
            .multiprocessorCount = multiprocessorCount,
            .ldsPerWorkgroupOptin = ldsPerWorkgroupOptin,
        };
    }

    fn readLimit(ordinal: i32, attr: pjrt.NamedValue, previous: ?u32) ?u32 {
        const value = switch (attr.value()) {
            .int64 => |v| positive(v) orelse {
                log.warn("Device {d} ignoring invalid PJRT {s} value {d}", .{ ordinal, attr.name(), v });
                return previous;
            },
            else => {
                log.warn("Device {d} ignoring PJRT {s} of type {t}, expected int64", .{ ordinal, attr.name(), attr.kind() });
                return previous;
            },
        };
        const other = previous orelse return value;
        const limit = @min(other, value);
        if (other != value) log.warn("Device {d} PJRT reported conflicting {s} values {d} and {d}, using {d}", .{ ordinal, attr.name(), other, value, limit });
        return limit;
    }
};

fn positive(value: anytype) ?u32 {
    return if (value > 0) std.math.cast(u32, value) else null;
}

fn capacity(ordinal: i32, name: []const u8, value: anytype) QueryError!u32 {
    return positive(value) orelse
        fail(error.InvalidDeviceProperties, "Device {d} HIP {s} returned {d}, expected a positive u32", .{ ordinal, name, value });
}

fn partitionLimit(ordinal: i32, name: []const u8, hip: u32, reported: ?u32) u32 {
    const pjrtLimit = reported orelse return hip;
    const limit = @min(hip, pjrtLimit);
    if (hip != pjrtLimit) log.warn("Device {d} {s} differs between HIP ({d}) and PJRT ({d}), using {d}", .{ ordinal, name, hip, pjrtLimit, limit });
    return limit;
}

fn clamp(ordinal: i32, name: []const u8, value: u32, limit: u32) u32 {
    if (value <= limit) return value;
    log.warn("Device {d} limiting {s} from {d} to {d}", .{ ordinal, name, value, limit });
    return limit;
}

fn resolveL2CacheBytes(ordinal: i32, arch: Arch, reported: c_int) QueryError!u32 {
    if (reported != 0) return capacity(ordinal, "l2CacheSize", reported);

    // Older KFD can omit L2 from the topology (Linux 5ffd56822a71).
    // Use the smaller capacity when models sharing a target differ.
    // https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
    // https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/amd/amdkfd/kfd_crat.c
    const bytes: u32 = switch (arch) {
        .gfx908, .gfx90a => 8 * MiB,
        .gfx1100, .gfx1201 => 6 * MiB,
        .gfx942, .gfx950 => 4 * MiB, // Per XCC.
        .gfx1010, .gfx1011, .gfx1030, .gfx1101 => 4 * MiB,
        .gfx1031 => 3 * MiB,
        .gfx1012, .gfx1032, .gfx1035, .gfx1102, .gfx1150, .gfx1151, .gfx1200 => 2 * MiB,
        // The Radeon 740M reports less L2 than the 780M on the same target.
        // https://github.com/ROCm/TheRock/issues/1850
        .gfx1033, .gfx1034, .gfx1103, .gfx1152, .gfx1153 => 1 * MiB,
        .gfx1036 => 256 * KiB,
        // MI455X has two coherent L2 domains. Use the local capacity.
        // https://rocm.blogs.amd.com/software-tools-optimization/hipkittens-gemm-ladder/README.html
        .gfx1250 => 96 * MiB,
    };
    log.warn("Device {d} HIP reported zero L2 cache size for {t}, assuming {Bi}", .{ ordinal, arch, bytes });
    return bytes;
}

fn resolve(reported: PjrtProperties, props: c.ZmlHipDeviceProperties, rawXccCount: c_int) QueryError!Capabilities {
    // XLA reads these launch limits from the same struct. Even HIP 6.0
    // populates them from device geometry, including the per-axis limits.
    // Reject inconsistent data before sizing grids or dividing by wave size.
    // https://github.com/ROCm/clr/blob/rocm-6.0.0/hipamd/src/hip_device.cpp#L298-L343
    const ordinal = reported.ordinal;
    const arch = reported.arch;
    const name = std.mem.sliceTo(&props.gcnArchName, 0);
    const hipTarget = parseTarget(name) catch
        return fail(error.InvalidDeviceProperties, "Device {d} HIP returned invalid gcnArchName '{s}'", .{ ordinal, name });
    if (hipTarget.arch != arch) {
        return fail(error.InvalidDeviceProperties, "Device {d} architecture differs between PJRT ({t}) and HIP ({t})", .{ ordinal, arch, hipTarget.arch });
    }
    // Cross-check AMDHSA target features (`:sramecc±`/`:xnack±`) between PJRT
    // and HIP so opposing polarities are rejected before comparing across devices.
    const targetFeatures = mergeTargetFeatures(reported.targetFeatures, hipTarget.features) orelse
        return fail(error.InvalidDeviceProperties, "Device {d} HIP target '{s}' conflicts with PJRT features (sramecc={t}, xnack={t})", .{
            ordinal, name, reported.targetFeatures.sramecc, reported.targetFeatures.xnack,
        });
    // Accept any architecturally valid wave size reported by HIP (e.g. Wave64
    // mode on dual-wave RDNA) rather than failing discovery outside the native width.
    const waveSize = try capacity(ordinal, "warpSize", props.warpSize);
    if (!arch.supportsWaveSize(waveSize)) {
        return fail(error.InvalidDeviceProperties, "Device {d} HIP reported unsupported wave size {d} for {t}", .{ ordinal, waveSize, arch });
    }
    const threadsPerWorkgroup = try capacity(ordinal, "maxThreadsPerBlock", props.maxThreadsPerBlock);
    const threadsPerMultiprocessor = try capacity(ordinal, "maxThreadsPerMultiProcessor", props.maxThreadsPerMultiProcessor);
    if (threadsPerMultiprocessor % waveSize != 0) {
        return fail(error.InvalidDeviceProperties, "Device {d} maxThreadsPerMultiProcessor ({d}) is not a multiple of wave size {d}", .{
            ordinal, threadsPerMultiprocessor, waveSize,
        });
    }

    // HIP reports resident capacities and the visible processor count in
    // the same scheduling units (CU or WGP), including global CU masks.
    const multiprocessors = try capacity(ordinal, "multiProcessorCount", props.multiProcessorCount);
    const xccCount = try capacity(ordinal, "hipDeviceAttributeNumberOfXccs", rawXccCount);
    const ldsPerMultiprocessor = try capacity(ordinal, "maxSharedMemoryPerMultiProcessor", props.maxSharedMemoryPerMultiProcessor);
    // maxResidentWorkgroupsPerMultiprocessor rounds ldsBytes up to
    // arch.ldsAllocationBytes() (which is non-power-of-two 1280 B on CDNA4).
    // Floor usable LDS per MP with integer division so any workgroup
    // <= ldsPerWorkgroupOptin fits at least 1 workgroup per MP.
    const ldsGrain = arch.ldsAllocationBytes();
    const usableLdsPerMp = (ldsPerMultiprocessor / ldsGrain) * ldsGrain;
    if (usableLdsPerMp == 0) {
        return fail(error.InvalidDeviceProperties, "Device {d} has {d} bytes of LDS per multiprocessor, below the {d}-byte allocation granularity", .{ ordinal, ldsPerMultiprocessor, ldsGrain });
    }
    const defaultLds = try capacity(ordinal, "sharedMemPerBlock", props.sharedMemPerBlock);
    // Older HIP leaves sharedMemPerBlockOptin zero; fall back to ordinary LDS
    // while keeping ldsPerWorkgroup <= ldsPerWorkgroupOptin <= usableLdsPerMp.
    // https://github.com/ROCm/clr/blob/rocm-6.0.0/hipamd/src/hip_device.cpp#L414
    const optin = if (props.sharedMemPerBlockOptin == 0) blk: {
        log.warn("Device {d} HIP sharedMemPerBlockOptin returned 0, using the ordinary LDS limit of {d} bytes", .{ ordinal, defaultLds });
        break :blk clamp(ordinal, "opt-in LDS per PJRT", defaultLds, reported.ldsPerWorkgroupOptin orelse defaultLds);
    } else partitionLimit(
        ordinal,
        "sharedMemPerBlockOptin",
        try capacity(ordinal, "sharedMemPerBlockOptin", props.sharedMemPerBlockOptin),
        reported.ldsPerWorkgroupOptin,
    );
    const ldsPerWorkgroupOptin = clamp(ordinal, "sharedMemPerBlockOptin", optin, usableLdsPerMp);
    const ldsPerWorkgroup = clamp(ordinal, "sharedMemPerBlock", defaultLds, ldsPerWorkgroupOptin);

    const dimNames = [3][]const u8{ "maxThreadsDim[0]", "maxThreadsDim[1]", "maxThreadsDim[2]" };
    const gridNames = [3][]const u8{ "maxGridSize[0]", "maxGridSize[1]", "maxGridSize[2]" };
    var workgroupDimensions: [3]u32 = undefined;
    var gridDimensions: [3]u32 = undefined;
    for (0..3) |i| {
        workgroupDimensions[i] = clamp(ordinal, dimNames[i], try capacity(ordinal, dimNames[i], props.maxThreadsDim[i]), threadsPerWorkgroup);
        gridDimensions[i] = try capacity(ordinal, gridNames[i], props.maxGridSize[i]);
    }
    var caps: Capabilities = .{
        .arch = arch,
        .targetFeatures = targetFeatures,
        .limits = .{
            .multiprocessorCount = partitionLimit(ordinal, "multiprocessor count", multiprocessors, reported.multiprocessorCount),
            .xccCount = xccCount,
            .l2CacheBytes = try resolveL2CacheBytes(ordinal, arch, props.l2CacheSize),
            .maxThreadsPerWorkgroup = threadsPerWorkgroup,
            .maxWorkgroupDimensions = workgroupDimensions,
            .maxGridDimensions = gridDimensions,
            .maxWavesPerMultiprocessor = threadsPerMultiprocessor / waveSize,
            .ldsPerWorkgroup = ldsPerWorkgroup,
            .ldsPerWorkgroupOptin = ldsPerWorkgroupOptin,
            .ldsPerMultiprocessor = ldsPerMultiprocessor,
            // HIP documents boolean feature flags as non-zero when supported (matching CUDA).
            .cooperativeLaunch = props.cooperativeLaunch != 0,
        },
    };
    const physicalMaxWaves = arch.maxWavesPerSimd() * arch.simdsPerCu() * caps.computeUnitsPerMultiprocessor();
    caps.limits.maxWavesPerMultiprocessor = clamp(ordinal, "maxWavesPerMultiprocessor", caps.limits.maxWavesPerMultiprocessor, physicalMaxWaves);
    if (@as(u64, caps.limits.maxWavesPerMultiprocessor) * waveSize < threadsPerWorkgroup) {
        return fail(error.InvalidDeviceProperties, "Device {d} has inconsistent thread limits ({d} waves of {d} per multiprocessor, {d} threads per workgroup)", .{
            ordinal, caps.limits.maxWavesPerMultiprocessor, waveSize, threadsPerWorkgroup,
        });
    }
    return caps;
}

test "ROCm architecture parsing validates target features and rejects unknown suffixes" {
    const parsed = try parseTarget("gfx942:sramecc+:xnack-");
    try std.testing.expectEqual(Arch.gfx942, parsed.arch);
    try std.testing.expectEqual(TargetFeatures{ .sramecc = .on, .xnack = .off }, parsed.features);
    for ([_][]const u8{
        "gfx942:bogus",
        "",
        "gfx999",
        "gfx942junk",
        "unknown",
    }) |text| {
        try std.testing.expectError(error.UnsupportedArchitecture, parseTarget(text));
    }
    for ([_][]const u8{
        "gfx942:xnack+:xnack-",
        "gfx942:",
    }) |text| {
        try std.testing.expectError(error.InvalidDeviceProperties, parseTarget(text));
    }

    const a: TargetFeatures = .{ .sramecc = .on, .xnack = .any };
    const b: TargetFeatures = .{ .sramecc = .any, .xnack = .off };
    try std.testing.expectEqual(TargetFeatures{ .sramecc = .on, .xnack = .off }, mergeTargetFeatures(a, b).?);
    try std.testing.expectEqual(@as(?TargetFeatures, null), mergeTargetFeatures(a, .{ .sramecc = .off, .xnack = .any }));
}

test "ROCm PJRT discovery ignores invalid capacities and rejects unknown targets" {
    const reported = try PjrtProperties.read(3, &.{
        .init(.string, "compute_capability", "gfx942:sramecc+:xnack-"),
        .init(.int64, "core_count", 32),
        .init(.int64, "core_count", 304),
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", -1),
        .init(.string, "core_count", "4"),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
    });
    try std.testing.expectEqualDeep(PjrtProperties{
        .ordinal = 3,
        .arch = .gfx942,
        .targetFeatures = .{ .sramecc = .on, .xnack = .off },
        .multiprocessorCount = 32,
    }, reported);
    try std.testing.expectEqualDeep(
        PjrtProperties{ .ordinal = 0, .arch = .gfx942, .targetFeatures = .{ .sramecc = .on, .xnack = .off } },
        try PjrtProperties.read(0, &.{
            .init(.string, "compute_capability", "gfx942:sramecc+"),
            .init(.string, "compute_capability", "gfx942:xnack-"),
        }),
    );
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(-1, &.{.init(.string, "compute_capability", "gfx942")}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx999")}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx942:bogus")}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx942:xnack+:xnack-")}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx942:")}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{.init(.int64, "compute_capability", 942)}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "gfx942"),
        .init(.string, "compute_capability", "gfx950"),
    }));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "gfx942:xnack+"),
        .init(.string, "compute_capability", "gfx942:xnack-"),
    }));
}

fn testDevice(arch: Arch, waveSize: c_int) c.ZmlHipDeviceProperties {
    var gcnArchName: [256]u8 = @splat(0);
    const name = @tagName(arch);
    @memcpy(gcnArchName[0..name.len], name);
    return .{
        .gcnArchName = gcnArchName,
        .warpSize = waveSize,
        .multiProcessorCount = 120,
        .l2CacheSize = 4 * MiB,
        .maxThreadsPerBlock = 512,
        .maxThreadsPerMultiProcessor = 2048,
        .maxThreadsDim = .{ 512, 512, 512 },
        .maxGridSize = .{ 2147483647, 65535, 65535 },
        .sharedMemPerBlock = 64 * KiB,
        .sharedMemPerBlockOptin = 64 * KiB,
        .maxSharedMemoryPerMultiProcessor = 64 * KiB,
        .cooperativeLaunch = 0,
    };
}

test "ROCm discovery reconciles HIP and PJRT capacities" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;
    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "gfx942:sramecc+:xnack-"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 32 * KiB),
    });

    var full = testDevice(.gfx942, 64);
    const suffixed = "gfx942:sramecc+:xnack-";
    @memcpy(full.gcnArchName[0..suffixed.len], suffixed);
    full.gcnArchName[suffixed.len] = 0;
    full.multiProcessorCount = 304;
    full.maxThreadsDim = .{ 1024, 512, 256 };
    full.cooperativeLaunch = 1;
    const first = try resolve(reported, full, 8);
    try std.testing.expectEqual(32, first.limits.multiprocessorCount);
    try std.testing.expectEqual(8, first.limits.xccCount);
    try std.testing.expectEqual(4 * MiB, first.limits.l2CacheBytes);
    try std.testing.expectEqual(32, first.limits.maxWavesPerMultiprocessor);
    try std.testing.expectEqual(512, first.limits.maxThreadsPerWorkgroup);
    try std.testing.expectEqual([3]u32{ 512, 512, 256 }, first.limits.maxWorkgroupDimensions);
    try std.testing.expectEqual(32 * KiB, first.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(32 * KiB, first.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(64 * KiB, first.limits.ldsPerMultiprocessor);
    try std.testing.expect(first.limits.cooperativeLaunch);

    var masked = full;
    masked.multiProcessorCount = 16;
    const second = try resolve(reported, masked, 8);
    try std.testing.expectEqual(16, second.limits.multiprocessorCount);

    // CDNA4 (gfx950) separates 64 KiB ordinary LDS from 160 KiB opt-in LDS.
    var mi350 = testDevice(.gfx950, 64);
    mi350.multiProcessorCount = 256;
    mi350.sharedMemPerBlock = 64 * KiB;
    mi350.sharedMemPerBlockOptin = 160 * KiB;
    mi350.maxSharedMemoryPerMultiProcessor = 160 * KiB;
    const cdna4 = try resolve(.{ .ordinal = 0, .arch = .gfx950 }, mi350, 8);
    try std.testing.expectEqual(64 * KiB, cdna4.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(160 * KiB, cdna4.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(160 * KiB, cdna4.limits.ldsPerMultiprocessor);
    try std.testing.expectEqual(1280, cdna4.arch.ldsAllocationBytes());
    try std.testing.expectEqual(0, cdna4.maxResidentWorkgroupsPerMultiprocessor(.{ .threadsPerWorkgroup = 256, .ldsBytes = 96 * KiB, .ldsMode = .default }));
    try std.testing.expectEqual(1, cdna4.maxResidentWorkgroupsPerMultiprocessor(.{ .threadsPerWorkgroup = 256, .ldsBytes = 96 * KiB, .ldsMode = .optIn }));

    // PJRT narrowing opt-in LDS preserves ldsPerWorkgroup <= ldsPerWorkgroupOptin <= ldsPerMultiprocessor.
    const narrowed = try resolve(.{ .ordinal = 0, .arch = .gfx950, .ldsPerWorkgroupOptin = 128 * KiB }, mi350, 8);
    try std.testing.expectEqual(64 * KiB, narrowed.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(128 * KiB, narrowed.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(160 * KiB, narrowed.limits.ldsPerMultiprocessor);

    // Unaligned LDS per MP on CDNA4 (1280 B grain: 64 KiB = 51 * 1280 + 256)
    // must floor opt-in LDS so a workgroup requesting ldsPerWorkgroupOptin still fits 1 WG/MP.
    var unaligned = mi350;
    unaligned.maxSharedMemoryPerMultiProcessor = 64 * KiB;
    unaligned.sharedMemPerBlock = 64 * KiB;
    unaligned.sharedMemPerBlockOptin = 64 * KiB;
    const floored = try resolve(.{ .ordinal = 0, .arch = .gfx950 }, unaligned, 8);
    try std.testing.expectEqual(51 * 1280, floored.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(51 * 1280, floored.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(@as(u32, 1), floored.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = floored.limits.ldsPerWorkgroupOptin,
        .ldsMode = .optIn,
    }));
}

test "ROCm uses ordinary LDS when HIP reports zero opt-in memory" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;
    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "gfx908"),
        .init(.int64, "core_count", 120),
        .init(.int64, "shared_memory_per_block_optin", 0),
    });
    var mi100 = testDevice(.gfx908, 64);
    mi100.sharedMemPerBlockOptin = 0;
    const caps = try resolve(reported, mi100, 1);
    try std.testing.expectEqual(64 * KiB, caps.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(64 * KiB, caps.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(120, caps.limits.multiprocessorCount);
    try std.testing.expectEqual(1, caps.limits.xccCount);
    try std.testing.expectEqual(4 * MiB, caps.limits.l2CacheBytes);
    try std.testing.expect(!caps.limits.cooperativeLaunch);

    const narrowed = try resolve(.{ .ordinal = 0, .arch = .gfx908, .ldsPerWorkgroupOptin = 32 * KiB }, mi100, 1);
    try std.testing.expectEqual(32 * KiB, narrowed.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(32 * KiB, narrowed.limits.ldsPerWorkgroupOptin);
}

test "ROCm estimates L2 only when HIP reports zero" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;
    var radeon = testDevice(.gfx1201, 32);
    radeon.l2CacheSize = 0;
    const estimated = try resolve(.{ .ordinal = 0, .arch = .gfx1201 }, radeon, 1);
    try std.testing.expectEqual(6 * MiB, estimated.limits.l2CacheBytes);

    radeon.l2CacheSize = 8 * MiB;
    const reported = try resolve(.{ .ordinal = 0, .arch = .gfx1201 }, radeon, 1);
    try std.testing.expectEqual(8 * MiB, reported.limits.l2CacheBytes);

    radeon.l2CacheSize = -1;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(.{ .ordinal = 0, .arch = .gfx1201 }, radeon, 1));

    var mi300 = testDevice(.gfx942, 64);
    mi300.l2CacheSize = 0;
    const perXcc = try resolve(.{ .ordinal = 0, .arch = .gfx942 }, mi300, 8);
    try std.testing.expectEqual(4 * MiB, perXcc.limits.l2CacheBytes);
}

test "ROCm rejects contradictory launch geometry, non-positive capacities and mismatched gcnArchName" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;
    const reported: PjrtProperties = .{ .ordinal = 0, .arch = .gfx908, .multiprocessorCount = 120 };
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, testDevice(.gfx908, 32), 1));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, testDevice(.gfx942, 64), 1));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, testDevice(.gfx908, 64), 0));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, testDevice(.gfx908, 64), -1));
    var emptyArch = testDevice(.gfx908, 64);
    emptyArch.gcnArchName = @splat(0);
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, emptyArch, 1));
    inline for (.{ "multiProcessorCount", "maxSharedMemoryPerMultiProcessor", "maxThreadsPerBlock", "sharedMemPerBlock" }) |field| {
        var props = testDevice(.gfx908, 64);
        @field(props, field) = 0;
        try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, props, 1));
    }
    var overflowOptin = testDevice(.gfx908, 64);
    overflowOptin.sharedMemPerBlockOptin = std.math.maxInt(usize);
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, overflowOptin, 1));

    var subGrainLds = testDevice(.gfx950, 64);
    subGrainLds.maxSharedMemoryPerMultiProcessor = 1024;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(.{ .ordinal = 0, .arch = .gfx950 }, subGrainLds, 1));
    var props = testDevice(.gfx908, 64);
    props.maxThreadsPerMultiProcessor = 256;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, props, 1));
    props = testDevice(.gfx908, 64);
    props.maxThreadsDim[2] = 0;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, props, 1));
    props = testDevice(.gfx908, 64);
    props.maxGridSize[1] = -1;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(reported, props, 1));

    // Contradictory AMDHSA target feature polarity between PJRT and HIP is rejected.
    var xnackOn = testDevice(.gfx942, 64);
    const xnack_on = "gfx942:sramecc+:xnack+";
    @memcpy(xnackOn.gcnArchName[0..xnack_on.len], xnack_on);
    xnackOn.gcnArchName[xnack_on.len] = 0;
    const xnackOff = try PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx942:sramecc+:xnack-")});
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(xnackOff, xnackOn, 8));
}

test "ROCm retains HIP scheduling units in CU and WGP modes" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;
    var wgp = testDevice(.gfx1100, 32);
    wgp.multiProcessorCount = 48;
    wgp.maxSharedMemoryPerMultiProcessor = 128 * KiB;
    const native = try resolve(.{ .ordinal = 0, .arch = .gfx1100, .multiprocessorCount = 48 }, wgp, 1);
    try std.testing.expectEqual(48, native.limits.multiprocessorCount);
    try std.testing.expectEqual(64, native.limits.maxWavesPerMultiprocessor);
    try std.testing.expectEqual(64 * KiB, native.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(64 * KiB, native.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(128 * KiB, native.limits.ldsPerMultiprocessor);

    var cu = testDevice(.gfx1100, 32);
    cu.multiProcessorCount = 96;
    cu.maxThreadsPerMultiProcessor = 1024;
    const single = try resolve(.{ .ordinal = 0, .arch = .gfx1100 }, cu, 1);
    try std.testing.expectEqual(96, single.limits.multiprocessorCount);
    try std.testing.expectEqual(32, single.limits.maxWavesPerMultiprocessor);
    try std.testing.expectEqual(64 * KiB, single.limits.ldsPerMultiprocessor);
    try std.testing.expectEqual(128 * KiB, single.arch.ldsPerLdsDomain());
    try std.testing.expect(!std.meta.eql(native, single));

    // HIP can report 2048 threads for a Wave64 CU or a Wave32 WGP; both CU modes have 32 waves.
    const singleWave64 = try resolve(.{ .ordinal = 0, .arch = .gfx1100 }, testDevice(.gfx1100, 64), 1);
    try std.testing.expectEqual(32, singleWave64.limits.maxWavesPerMultiprocessor);
    // Wave32 and Wave64 kernels see the same 32-wave CU ceiling regardless of HIP's default wave width.
    for ([_]Capabilities{ single, singleWave64 }) |caps| {
        try std.testing.expectEqual(@as(u32, 4), caps.maxResidentWorkgroupsPerMultiprocessor(.{
            .threadsPerWorkgroup = 256,
            .ldsBytes = 0,
            .ldsMode = .default,
            .waveSize = 32,
        }));
        try std.testing.expectEqual(@as(u32, 16), caps.maxResidentWorkgroupsPerMultiprocessor(.{
            .threadsPerWorkgroup = 128,
            .ldsBytes = 0,
            .ldsMode = .default,
            .waveSize = 64,
            .vgprsPerThread = 48,
        }));
    }
    // With 192 VGPRs per lane, four Wave64 waves fit per SIMD.
    for ([_]Capabilities{ native, single, singleWave64 }, [_]u32{ 4, 2, 2 }) |caps, expected| {
        try std.testing.expectEqual(expected, caps.maxResidentWorkgroupsPerMultiprocessor(.{
            .threadsPerWorkgroup = 256,
            .ldsBytes = 0,
            .ldsMode = .default,
            .waveSize = 64,
            .vgprsPerThread = 192,
        }));
    }

    // Inflated HIP maxThreadsPerMultiProcessor on a Wave32 CU clamps to 32 physical waves;
    // a workgroup exceeding the clamped capacity is rejected.
    const clampedCu = try resolve(.{ .ordinal = 0, .arch = .gfx1100 }, testDevice(.gfx1100, 32), 1);
    try std.testing.expectEqual(@as(u32, 32), clampedCu.limits.maxWavesPerMultiprocessor);
    try std.testing.expectEqual(@as(u32, 1), clampedCu.computeUnitsPerMultiprocessor());
    try std.testing.expectEqual(@as(u32, 2), native.computeUnitsPerMultiprocessor());

    var oversizedBlock = testDevice(.gfx1100, 32);
    oversizedBlock.maxThreadsPerBlock = 2048;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(.{ .ordinal = 0, .arch = .gfx1100 }, oversizedBlock, 1));
}

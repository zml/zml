const std = @import("std");
const builtin = @import("builtin");

const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const Arch = Capabilities.Arch;
const TargetFeatures = Capabilities.TargetFeatures;
const TargetFeatureState = Capabilities.TargetFeatureState;

const KiB = 1024;
const MiB = 1024 * KiB;
const log = std.log.scoped(.@"zml/platforms/rocm");

const QueryError = error{ Unavailable, UnsupportedArchitecture, InvalidDeviceProperties };

fn fail(err: anytype, comptime fmt: []const u8, args: anytype) @TypeOf(err) {
    // Zig's test runner counts log.err as a failure even in expectError cases.
    if (!builtin.is_test) log.err(fmt, args);
    return err;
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
    const hip = try HipProperties.query(hip_handle, ordinal);
    return resolve(ordinal, reported, hip);
}

// Each required field below is read by XLA's RocmExecutor::CreateDeviceDescription
// from the same hipGetDevicePropertiesR0600 snapshot (which already fails on error
// before queryCapabilities runs) and/or is needed for valid kernel selection,
// launch bounds, or occupancy on all CDNA1/RDNA1+ targets.
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/stream_executor/rocm/rocm_executor.cc#L989-L1133
// https://github.com/ROCm/clr/blob/rocm-6.0.0/hipamd/src/hip_device.cpp#L298-L343
fn resolve(ordinal: i32, reported: PjrtProperties, hip: HipProperties) QueryError!Capabilities {
    const props = hip.device;
    const arch = reported.arch;

    // Always populated by HIP on CDNA1/RDNA1+ targets and read by XLA (set_rocm_compute_capability);
    // verifies the HIP ordinal matches PJRT's arch and reconciles AMDHSA :sramecc/:xnack features.
    const name = std.mem.sliceTo(&props.gcnArchName, 0);
    const hipTarget = parseTarget(name) catch
        return fail(error.InvalidDeviceProperties, "Device {d} HIP returned invalid gcnArchName '{s}'", .{ ordinal, name });
    if (hipTarget.arch != arch) {
        return fail(error.InvalidDeviceProperties, "Device {d} architecture differs between PJRT ({t}) and HIP ({t})", .{ ordinal, arch, hipTarget.arch });
    }
    const targetFeatures = mergeTargetFeatures(reported.targetFeatures, hipTarget.features) orelse
        return fail(error.InvalidDeviceProperties, "Device {d} HIP target '{s}' conflicts with PJRT features (sramecc={t}, xnack={t})", .{
            ordinal, name, reported.targetFeatures.sramecc, reported.targetFeatures.xnack,
        });

    // Populated by HIP on all CDNA1/RDNA1+ targets (in CU or WGP scheduling units, reflecting ROC_GLOBAL_CU_MASK),
    // read by XLA and mirrored in PJRT core_count; critical for sizing grids.
    const multiprocessorCount = partitionLimit(
        ordinal,
        "multiprocessor count",
        try capacity(ordinal, "multiProcessorCount", props.multiProcessorCount),
        reported.multiprocessorCount,
    );
    // Always >= 1 in bundled libamdhip64.so.7 (libhsakmt defaults NumXcc to 1 on single-XCC
    // CDNA1/CDNA2/RDNA1-4 targets and older host KFD kernels); critical for multi-XCC swizzling on CDNA3/4.
    const xccCount = try capacity(ordinal, "hipDeviceAttributeNumberOfXccs", hip.xccCount);
    // Read by XLA; older host KFD kernels can report 0 (Linux 5ffd56822a71), which falls back
    // to a conservative per-arch estimate while negative values fail.
    const l2CacheBytes = try resolveL2CacheBytes(ordinal, arch, props.l2CacheSize);

    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical for multi-workgroup
    // LDS residency, inferring RDNA CU vs WGP scheduling mode, and validating per-workgroup limits.
    const ldsPerMultiprocessor = try capacity(ordinal, "maxSharedMemoryPerMultiProcessor", props.maxSharedMemoryPerMultiProcessor);
    // maxResidentWorkgroupsPerMultiprocessor rounds ldsBytes up to arch.ldsAllocationBytes()
    // (non-power-of-two 1280 B on CDNA4). Floor usable LDS per MP with integer division
    // so any workgroup <= ldsPerWorkgroupOptin fits at least 1 workgroup per MP.
    const ldsGrain = arch.ldsAllocationBytes();
    const usableLdsPerMp = (ldsPerMultiprocessor / ldsGrain) * ldsGrain;
    if (usableLdsPerMp == 0) {
        return fail(
            error.InvalidDeviceProperties,
            "Device {d} has {d} bytes of LDS per multiprocessor, below the {d}-byte allocation granularity",
            .{ ordinal, ldsPerMultiprocessor, ldsGrain },
        );
    }
    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to validate non-opt-in (.default) LDS.
    const defaultLds = try capacity(ordinal, "sharedMemPerBlock", props.sharedMemPerBlock);
    // Read by XLA and mirrored in PJRT; older HIP leaves sharedMemPerBlockOptin 0 (falls back to
    // ordinary LDS while keeping ldsPerWorkgroup <= ldsPerWorkgroupOptin <= usableLdsPerMp),
    // while negative or overflowing values fail. Critical to budget opt-in dynamic LDS (e.g. 160 KiB on CDNA4).
    // https://github.com/ROCm/clr/blob/rocm-6.0.0/hipamd/src/hip_device.cpp#L414
    const hipOptin = if (props.sharedMemPerBlockOptin == 0) blk: {
        log.warn("Device {d} HIP sharedMemPerBlockOptin returned 0, using the ordinary LDS limit of {d} bytes", .{ ordinal, defaultLds });
        break :blk defaultLds;
    } else try capacity(ordinal, "sharedMemPerBlockOptin", props.sharedMemPerBlockOptin);
    const ldsPerWorkgroupOptin = clamp(
        ordinal,
        "sharedMemPerBlockOptin",
        partitionLimit(ordinal, "sharedMemPerBlockOptin", hipOptin, reported.ldsPerWorkgroupOptin),
        usableLdsPerMp,
    );
    const ldsPerWorkgroup = clamp(ordinal, "sharedMemPerBlock", defaultLds, ldsPerWorkgroupOptin);

    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to convert
    // maxThreadsPerMultiProcessor into resident wave slots and validate against arch.supportsWaveSize.
    // Accept any architecturally valid wave size reported by HIP (e.g. Wave64 mode on dual-wave RDNA).
    const waveSize = try capacity(ordinal, "warpSize", props.warpSize);
    if (!arch.supportsWaveSize(waveSize)) {
        return fail(error.InvalidDeviceProperties, "Device {d} HIP reported unsupported wave size {d} for {t}", .{ ordinal, waveSize, arch });
    }
    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to validate workgroup sizes.
    const threadsPerWorkgroup = try capacity(ordinal, "maxThreadsPerBlock", props.maxThreadsPerBlock);
    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical for wave-limited occupancy.
    const threadsPerMultiprocessor = try capacity(ordinal, "maxThreadsPerMultiProcessor", props.maxThreadsPerMultiProcessor);
    if (threadsPerMultiprocessor % waveSize != 0) {
        return fail(error.InvalidDeviceProperties, "Device {d} maxThreadsPerMultiProcessor ({d}) is not a multiple of wave size {d}", .{
            ordinal, threadsPerMultiprocessor, waveSize,
        });
    }

    var caps: Capabilities = .{
        .arch = arch,
        .targetFeatures = targetFeatures,
        .limits = .{
            .multiprocessorCount = multiprocessorCount,
            .xccCount = xccCount,
            .l2CacheBytes = l2CacheBytes,
            .maxThreadsPerWorkgroup = threadsPerWorkgroup,
            // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to validate per-axis workgroup dimensions.
            .maxWorkgroupDimensions = .{
                try boundedCapacity(ordinal, "maxThreadsDim[0]", props.maxThreadsDim[0], threadsPerWorkgroup),
                try boundedCapacity(ordinal, "maxThreadsDim[1]", props.maxThreadsDim[1], threadsPerWorkgroup),
                try boundedCapacity(ordinal, "maxThreadsDim[2]", props.maxThreadsDim[2], threadsPerWorkgroup),
            },
            // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to validate and remap launch grids.
            .maxGridDimensions = .{
                try capacity(ordinal, "maxGridSize[0]", props.maxGridSize[0]),
                try capacity(ordinal, "maxGridSize[1]", props.maxGridSize[1]),
                try capacity(ordinal, "maxGridSize[2]", props.maxGridSize[2]),
            },
            .maxWavesPerMultiprocessor = threadsPerMultiprocessor / waveSize,
            .ldsPerWorkgroup = ldsPerWorkgroup,
            .ldsPerWorkgroupOptin = ldsPerWorkgroupOptin,
            .ldsPerMultiprocessor = ldsPerMultiprocessor,
            // Optional boolean flag in hipDeviceProp_tR0600 on all CDNA1/RDNA1+ drivers; degrades to false when 0.
            .cooperativeLaunch = props.cooperativeLaunch != 0,
        },
    };
    // HIP can report 2048 threads/MP on a Wave32 RDNA CU (64 waves > 32 physical wave slots).
    const physicalMaxWaves = arch.maxWavesPerSimd() * arch.simdsPerCu() * caps.computeUnitsPerMultiprocessor();
    caps.limits.maxWavesPerMultiprocessor = clamp(ordinal, "maxWavesPerMultiprocessor", caps.limits.maxWavesPerMultiprocessor, physicalMaxWaves);
    if (@as(u64, caps.limits.maxWavesPerMultiprocessor) * waveSize < threadsPerWorkgroup) {
        return fail(error.InvalidDeviceProperties, "Device {d} has inconsistent thread limits ({d} waves of {d} per multiprocessor, {d} threads per workgroup)", .{
            ordinal, caps.limits.maxWavesPerMultiprocessor, waveSize, threadsPerWorkgroup,
        });
    }
    return caps;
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

fn positive(value: anytype) ?u32 {
    return if (value > 0) std.math.cast(u32, value) else null;
}

fn capacity(ordinal: i32, name: []const u8, value: anytype) QueryError!u32 {
    return positive(value) orelse
        fail(error.InvalidDeviceProperties, "Device {d} HIP {s} returned {d}, expected a positive u32", .{ ordinal, name, value });
}

fn boundedCapacity(ordinal: i32, name: []const u8, value: anytype, limit: u32) QueryError!u32 {
    return clamp(ordinal, name, try capacity(ordinal, name, value), limit);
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

const HipProperties = struct {
    device: c.ZmlHipDeviceProperties,
    xccCount: c_int,

    fn query(hip_handle: *anyopaque, ordinal: i32) QueryError!HipProperties {
        // Use the exact bundled libamdhip64.so.7 handle cached during rocm.load()
        // and the same hipGetDevicePropertiesR0600 ABI as XLA's RocmExecutor::CreateDeviceDescription
        // (which already fails on error; ROCm 6.0+ ABI covers all CDNA1/RDNA1+ targets).
        const getProperties = try lookup(hip_handle, "hipGetDevicePropertiesR0600");
        var device: c.ZmlHipDeviceProperties = undefined;
        const status = c.zmlHipGetDeviceProperties(getProperties, ordinal, &device);
        if (status != c.hipSuccess) {
            return fail(
                error.InvalidDeviceProperties,
                "hipGetDevicePropertiesR0600({d}) failed with HIP error {d}",
                .{ ordinal, status },
            );
        }

        // Core HIP API already used by XLA (hipDeviceAttributeHostNumaId) and always present in bundled libamdhip64.so.7.
        const getAttribute = try lookup(hip_handle, "hipDeviceGetAttribute");
        // Absent from hipDeviceProp_tR0600; always supported by bundled libamdhip64.so.7
        // (libhsakmt defaults NumXcc to 1 on single-XCC CDNA1/CDNA2/RDNA1-4 GPUs and older host KFD kernels).
        // Critical for chiplet-aware swizzling on multi-XCC CDNA3/4 partitions.
        var xccCount: c_int = 0;
        const xccStatus = getAttribute(&xccCount, c.hipDeviceAttributeNumberOfXccs, ordinal);
        if (xccStatus != c.hipSuccess) {
            return fail(
                error.InvalidDeviceProperties,
                "Device {d} hipDeviceGetAttribute(hipDeviceAttributeNumberOfXccs) failed with HIP error {d}",
                .{ ordinal, xccStatus },
            );
        }
        return .{ .device = device, .xccCount = xccCount };
    }

    fn lookup(handle: *anyopaque, comptime symbol: [:0]const u8) error{Unavailable}!@TypeOf(&@field(c, symbol)) {
        const ptr = std.c.dlsym(handle, symbol) orelse
            return fail(error.Unavailable, "Missing required symbol {s} in libamdhip64.so.7", .{symbol});
        return @ptrCast(@alignCast(ptr));
    }
};

// StreamExecutorGpuTopologyDescription::SetupDeviceDescription mirrors the
// HIP values for full devices. Preserve a smaller PJRT partition if present.
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/pjrt/gpu/se_gpu_topology_description.cc#L73-L95
const PjrtProperties = struct {
    arch: Arch,
    targetFeatures: TargetFeatures = .any,
    multiprocessorCount: ?u32 = null,
    ldsPerWorkgroupOptin: ?u32 = null,

    fn read(ordinal: i32, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
        // StreamExecutor ROCm maps localHardwareId to the HIP device ordinal; required to identify the device.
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
                    // Always populated by XLA's StreamExecutorGpuTopologyDescription from prop.gcnArchName;
                    // critical to select AMDGPU targets, target features, and arch invariants.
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
        .arch = .gfx942,
        .targetFeatures = .{ .sramecc = .on, .xnack = .off },
        .multiprocessorCount = 32,
    }, reported);
    try std.testing.expectEqualDeep(
        PjrtProperties{ .arch = .gfx942, .targetFeatures = .{ .sramecc = .on, .xnack = .off } },
        try PjrtProperties.read(0, &.{
            .init(.string, "compute_capability", "gfx942:sramecc+"),
            .init(.string, "compute_capability", "gfx942:xnack-"),
        }),
    );
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(-1, &.{.init(.string, "compute_capability", "gfx942")}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx999")}));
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

fn testHip(arch: Arch, waveSize: c_int) HipProperties {
    var gcnArchName: [256]u8 = @splat(0);
    const name = @tagName(arch);
    @memcpy(gcnArchName[0..name.len], name);
    return .{
        .device = .{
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
        },
        .xccCount = 1,
    };
}

fn setArchName(hip: *HipProperties, text: []const u8) void {
    hip.device.gcnArchName = @splat(0);
    @memcpy(hip.device.gcnArchName[0..text.len], text);
}

test "ROCm discovery reconciles PJRT limits, LDS fallbacks and L2 estimation" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;

    // PJRT narrows MP count and opt-in LDS (also clamping default LDS below opt-in);
    // per-axis workgroup dim clamps to maxThreadsPerBlock; smaller HIP MP count wins over PJRT.
    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "gfx942:sramecc+:xnack-"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 32 * KiB),
    });
    var full = testHip(.gfx942, 64);
    setArchName(&full, "gfx942:sramecc+:xnack-");
    full.device.multiProcessorCount = 304;
    full.device.maxThreadsDim = .{ 1024, 512, 256 };
    full.xccCount = 8;
    const first = try resolve(0, reported, full);
    try std.testing.expectEqual(32, first.limits.multiprocessorCount);
    try std.testing.expectEqual([3]u32{ 512, 512, 256 }, first.limits.maxWorkgroupDimensions);
    try std.testing.expectEqual(32 * KiB, first.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(32 * KiB, first.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(64 * KiB, first.limits.ldsPerMultiprocessor);

    var masked = full;
    masked.device.multiProcessorCount = 16;
    try std.testing.expectEqual(16, (try resolve(0, reported, masked)).limits.multiprocessorCount);

    // CDNA4 (gfx950): PJRT narrowing opt-in LDS between default (64 KiB) and opt-in (160 KiB)
    // leaves default LDS intact; an unaligned MP pool (1280 B grain: 64 KiB = 51 * 1280 + 256)
    // floors opt-in and default LDS so a max-opt-in workgroup still fits 1 WG/MP.
    var mi350 = testHip(.gfx950, 64);
    mi350.device.sharedMemPerBlock = 64 * KiB;
    mi350.device.sharedMemPerBlockOptin = 160 * KiB;
    mi350.device.maxSharedMemoryPerMultiProcessor = 160 * KiB;
    const narrowed = try resolve(0, .{ .arch = .gfx950, .ldsPerWorkgroupOptin = 128 * KiB }, mi350);
    try std.testing.expectEqual(64 * KiB, narrowed.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(128 * KiB, narrowed.limits.ldsPerWorkgroupOptin);

    var unaligned = mi350;
    unaligned.device.maxSharedMemoryPerMultiProcessor = 64 * KiB;
    const floored = try resolve(0, .{ .arch = .gfx950 }, unaligned);
    try std.testing.expectEqual(51 * 1280, floored.limits.ldsPerWorkgroupOptin);
    try std.testing.expectEqual(51 * 1280, floored.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(@as(u32, 1), floored.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = floored.limits.ldsPerWorkgroupOptin,
        .ldsMode = .optIn,
    }));

    // Older HIP reporting sharedMemPerBlockOptin == 0 falls back to ordinary LDS while still honoring PJRT narrowing.
    var mi100 = testHip(.gfx908, 64);
    mi100.device.sharedMemPerBlockOptin = 0;
    const zeroOptin = try resolve(0, .{ .arch = .gfx908 }, mi100);
    try std.testing.expectEqual(64 * KiB, zeroOptin.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(64 * KiB, zeroOptin.limits.ldsPerWorkgroupOptin);
    const narrowedZeroOptin = try resolve(0, .{ .arch = .gfx908, .ldsPerWorkgroupOptin = 32 * KiB }, mi100);
    try std.testing.expectEqual(32 * KiB, narrowedZeroOptin.limits.ldsPerWorkgroup);
    try std.testing.expectEqual(32 * KiB, narrowedZeroOptin.limits.ldsPerWorkgroupOptin);

    // L2 cache estimates per-arch capacity only when HIP reports 0; positive values pass through and negative values fail.
    var radeon = testHip(.gfx1201, 32);
    radeon.device.l2CacheSize = 0;
    try std.testing.expectEqual(6 * MiB, (try resolve(0, .{ .arch = .gfx1201 }, radeon)).limits.l2CacheBytes);
    radeon.device.l2CacheSize = 8 * MiB;
    try std.testing.expectEqual(8 * MiB, (try resolve(0, .{ .arch = .gfx1201 }, radeon)).limits.l2CacheBytes);
    radeon.device.l2CacheSize = -1;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, .{ .arch = .gfx1201 }, radeon));
}

test "ROCm discovery normalizes CU/WGP waves and rejects inconsistent device properties" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;

    // RDNA3 (gfx1100): WGP mode (128 KiB LDS -> 2 CUs, 64 waves) vs CU mode (64 KiB -> 1 CU, 32 waves).
    var wgp = testHip(.gfx1100, 32);
    wgp.device.multiProcessorCount = 48;
    wgp.device.maxSharedMemoryPerMultiProcessor = 128 * KiB;
    const native = try resolve(0, .{ .arch = .gfx1100, .multiprocessorCount = 48 }, wgp);
    try std.testing.expectEqual(@as(u32, 2), native.computeUnitsPerMultiprocessor());
    try std.testing.expectEqual(@as(u32, 64), native.limits.maxWavesPerMultiprocessor);

    // Dual-wave RDNA accepts Wave64 HIP default; inflated Wave32 CU threads (2048 -> 64 waves) clamp to 32 physical waves.
    const cuWave64 = try resolve(0, .{ .arch = .gfx1100 }, testHip(.gfx1100, 64));
    try std.testing.expectEqual(@as(u32, 1), cuWave64.computeUnitsPerMultiprocessor());
    try std.testing.expectEqual(@as(u32, 32), cuWave64.limits.maxWavesPerMultiprocessor);

    const clampedCu = try resolve(0, .{ .arch = .gfx1100 }, testHip(.gfx1100, 32));
    try std.testing.expectEqual(@as(u32, 1), clampedCu.computeUnitsPerMultiprocessor());
    try std.testing.expectEqual(@as(u32, 32), clampedCu.limits.maxWavesPerMultiprocessor);

    // Workgroup exceeding clamped CU wave capacity (32 * 32 = 1024 < 2048) is rejected.
    var oversizedBlock = testHip(.gfx1100, 32);
    oversizedBlock.device.maxThreadsPerBlock = 2048;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, .{ .arch = .gfx1100 }, oversizedBlock));

    // Reject unsupported wave width, mismatched arch, conflicting target features, non-positive capacity,
    // usize->u32 overflow, sub-grain LDS, and maxThreadsPerMultiProcessor not divisible by warpSize.
    const mi100: PjrtProperties = .{ .arch = .gfx908, .multiprocessorCount = 120 };
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, testHip(.gfx908, 32)));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, testHip(.gfx942, 64)));

    var xnackOn = testHip(.gfx942, 64);
    setArchName(&xnackOn, "gfx942:sramecc+:xnack+");
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(
        0,
        .{ .arch = .gfx942, .targetFeatures = .{ .sramecc = .on, .xnack = .off } },
        xnackOn,
    ));

    var zeroXcc = testHip(.gfx908, 64);
    zeroXcc.xccCount = 0;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, zeroXcc));

    var overflowOptin = testHip(.gfx908, 64);
    overflowOptin.device.sharedMemPerBlockOptin = std.math.maxInt(usize);
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, overflowOptin));

    var subGrainLds = testHip(.gfx950, 64);
    subGrainLds.device.maxSharedMemoryPerMultiProcessor = 1024;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, .{ .arch = .gfx950 }, subGrainLds));

    var unalignedThreads = testHip(.gfx908, 64);
    unalignedThreads.device.maxThreadsPerMultiProcessor = 100;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, unalignedThreads));
}

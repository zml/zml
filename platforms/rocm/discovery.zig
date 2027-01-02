const std = @import("std");
const builtin = @import("builtin");

const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const Arch = Capabilities.Arch;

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
    _: std.Io,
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
    // verifies the HIP ordinal matches PJRT's arch. `:sramecc`/`:xnack` suffixes are ignored here
    // because XLA's AMDGPUTargetModuleLinker stamps them onto HSACO code objects automatically.
    const name = std.mem.sliceTo(&props.gcnArchName, 0);
    const hip_arch = parseArch(name) orelse
        return fail(error.InvalidDeviceProperties, "Device {d} HIP returned invalid gcnArchName '{s}'", .{ ordinal, name });
    if (hip_arch != arch) {
        return fail(error.InvalidDeviceProperties, "Device {d} architecture differs between PJRT ({t}) and HIP ({t})", .{ ordinal, arch, hip_arch });
    }

    // Populated by HIP on all CDNA1/RDNA1+ targets (in CU or WGP scheduling units, reflecting ROC_GLOBAL_CU_MASK),
    // read by XLA and mirrored in PJRT core_count; critical for sizing grids.
    const multiprocessor_count = partitionLimit(
        ordinal,
        "multiProcessorCount",
        try capacity(ordinal, "multiProcessorCount", props.multiProcessorCount),
        reported.multiprocessor_count,
    );
    // Always >= 1 in bundled libamdhip64.so.7 (libhsakmt defaults NumXcc to 1 on single-XCC
    // CDNA1/CDNA2/RDNA1-4 targets and older host KFD kernels); critical for multi-XCC swizzling on CDNA3/4.
    const xcc_count = try capacity(ordinal, "hipDeviceAttributeNumberOfXccs", hip.xcc_count);
    // Read by XLA; older host KFD kernels can report 0 (Linux 5ffd56822a71), which falls back
    // to a conservative per-arch estimate while negative values fail.
    const local_l2_cache_bytes = try resolveLocalL2CacheBytes(ordinal, arch, props.l2CacheSize);

    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical for multi-workgroup
    // LDS residency, inferring RDNA CU vs WGP scheduling mode, and validating per-workgroup limits.
    const lds_per_multiprocessor = try capacity(ordinal, "maxSharedMemoryPerMultiProcessor", props.maxSharedMemoryPerMultiProcessor);
    // Bundled ROCm 10.1 (`libamdhip64.so.7`) populates `sharedMemPerBlockOptin` identically to
    // `sharedMemPerBlock` (`info.localMemSizePerCU_`), read by XLA and mirrored in PJRT
    // `shared_memory_per_block_optin`. Critical to budget per-workgroup LDS (e.g. 160 KiB on CDNA4,
    // 64 KiB cap inside a 128 KiB WGP on RDNA).
    const hip_max_lds = try capacity(ordinal, "sharedMemPerBlockOptin", props.sharedMemPerBlockOptin);
    const max_lds_per_workgroup = partitionLimit(ordinal, "sharedMemPerBlockOptin", hip_max_lds, reported.max_lds_per_workgroup);

    // Populated by HIP from KFD HSA_AGENT_INFO_WAVEFRONT_SIZE and read by XLA; critical to convert
    // maxThreadsPerMultiProcessor into resident wave slots. Must match waveSize() because XLA's
    // Triton, Fly, and AMDGPU LLVM pipelines hardcode native wave width.
    const wave_size = try capacity(ordinal, "warpSize", props.warpSize);
    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to validate workgroup sizes.
    const threads_per_workgroup = try capacity(ordinal, "maxThreadsPerBlock", props.maxThreadsPerBlock);
    // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical for wave-limited occupancy.
    const threads_per_multiprocessor = try capacity(ordinal, "maxThreadsPerMultiProcessor", props.maxThreadsPerMultiProcessor);

    var caps: Capabilities = .{
        .arch = arch,
        .multiprocessor_count = multiprocessor_count,
        .xcc_count = xcc_count,
        .local_l2_cache_bytes = local_l2_cache_bytes,
        .max_threads_per_workgroup = threads_per_workgroup,
        // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to validate per-axis workgroup dimensions.
        .max_workgroup_dimensions = .{
            try capacity(ordinal, "maxThreadsDim[0]", props.maxThreadsDim[0]),
            try capacity(ordinal, "maxThreadsDim[1]", props.maxThreadsDim[1]),
            try capacity(ordinal, "maxThreadsDim[2]", props.maxThreadsDim[2]),
        },
        // Populated by HIP on all CDNA1/RDNA1+ targets and read by XLA; critical to validate and remap launch grids.
        .max_grid_dimensions = .{
            try capacity(ordinal, "maxGridSize[0]", props.maxGridSize[0]),
            try capacity(ordinal, "maxGridSize[1]", props.maxGridSize[1]),
            try capacity(ordinal, "maxGridSize[2]", props.maxGridSize[2]),
        },
        .max_waves_per_multiprocessor = 0,
        .max_lds_per_workgroup = max_lds_per_workgroup,
        .lds_per_multiprocessor = lds_per_multiprocessor,
    };

    if (wave_size != caps.waveSize()) {
        return fail(error.InvalidDeviceProperties, "Device {d} HIP reported wave size {d}, expected native {d} for {t}", .{ ordinal, wave_size, caps.waveSize(), arch });
    }
    if (threads_per_multiprocessor % wave_size != 0) {
        return fail(error.InvalidDeviceProperties, "Device {d} maxThreadsPerMultiProcessor ({d}) is not a multiple of wave size {d}", .{
            ordinal, threads_per_multiprocessor, wave_size,
        });
    }
    // maxResidentWorkgroupsPerMultiprocessor rounds lds_bytes up to ldsAllocationBytes()
    // (non-power-of-two 1280 B on CDNA4). Floor usable_lds_per_mp with integer division
    // so any workgroup <= max_lds_per_workgroup fits at least 1 workgroup per MP.
    const lds_grain = caps.ldsAllocationBytes();
    const usable_lds_per_mp = (caps.lds_per_multiprocessor / lds_grain) * lds_grain;
    if (usable_lds_per_mp == 0) {
        return fail(
            error.InvalidDeviceProperties,
            "Device {d} has {d} bytes of LDS per multiprocessor, below the {d}-byte allocation granularity",
            .{ ordinal, caps.lds_per_multiprocessor, lds_grain },
        );
    }
    // HIP can report 2048 threads/MP on a Wave32 RDNA CU (64 waves > 32 physical wave slots).
    const reported_waves = threads_per_multiprocessor / wave_size;
    const physical_max_waves = caps.maxWavesPerSimd() * caps.simdsPerCu() * caps.computeUnitsPerMultiprocessor();
    if (@as(u64, @min(reported_waves, physical_max_waves)) * wave_size < threads_per_workgroup) {
        return fail(error.InvalidDeviceProperties, "Device {d} has inconsistent thread limits ({d} waves of {d} per multiprocessor, {d} threads per workgroup)", .{
            ordinal, @min(reported_waves, physical_max_waves), wave_size, threads_per_workgroup,
        });
    }

    caps.max_workgroup_dimensions = .{
        clamp(ordinal, "maxThreadsDim[0]", caps.max_workgroup_dimensions[0], threads_per_workgroup),
        clamp(ordinal, "maxThreadsDim[1]", caps.max_workgroup_dimensions[1], threads_per_workgroup),
        clamp(ordinal, "maxThreadsDim[2]", caps.max_workgroup_dimensions[2], threads_per_workgroup),
    };
    caps.max_lds_per_workgroup = clamp(ordinal, "sharedMemPerBlockOptin", caps.max_lds_per_workgroup, usable_lds_per_mp);
    caps.max_waves_per_multiprocessor = clamp(ordinal, "max_waves_per_multiprocessor", reported_waves, physical_max_waves);
    return caps;
}

fn resolveLocalL2CacheBytes(ordinal: i32, arch: Arch, reported: c_int) QueryError!u32 {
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

fn partitionLimit(ordinal: i32, name: []const u8, hip: u32, reported: ?u32) u32 {
    const pjrt_limit = reported orelse return hip;
    const limit = @min(hip, pjrt_limit);
    if (hip != pjrt_limit) log.warn("Device {d} {s} differs between HIP ({d}) and PJRT ({d}), using {d}", .{ ordinal, name, hip, pjrt_limit, limit });
    return limit;
}

fn clamp(ordinal: i32, name: []const u8, value: u32, limit: u32) u32 {
    if (value <= limit) return value;
    log.warn("Device {d} limiting {s} from {d} to {d}", .{ ordinal, name, value, limit });
    return limit;
}

const HipProperties = struct {
    device: c.ZmlHipDeviceProperties,
    xcc_count: c_int,

    fn query(hip_handle: *anyopaque, ordinal: i32) QueryError!HipProperties {
        // Use the exact bundled libamdhip64.so.7 handle cached during rocm.load()
        // and the same hipGetDevicePropertiesR0600 ABI as XLA's RocmExecutor::CreateDeviceDescription
        // (which already fails on error; ROCm 6.0+ ABI covers all CDNA1/RDNA1+ targets).
        const get_properties = try lookup(hip_handle, "hipGetDevicePropertiesR0600");
        var device: c.ZmlHipDeviceProperties = undefined;
        const status = c.zmlHipGetDeviceProperties(get_properties, ordinal, &device);
        if (status != c.hipSuccess) {
            return fail(
                error.InvalidDeviceProperties,
                "hipGetDevicePropertiesR0600({d}) failed with HIP error {d}",
                .{ ordinal, status },
            );
        }

        // Core HIP API already used by XLA (hipDeviceAttributeHostNumaId) and always present in bundled libamdhip64.so.7.
        const get_attribute = try lookup(hip_handle, "hipDeviceGetAttribute");
        // Absent from hipDeviceProp_tR0600; always supported by bundled libamdhip64.so.7
        // (libhsakmt defaults NumXcc to 1 on single-XCC CDNA1/CDNA2/RDNA1-4 GPUs and older host KFD kernels).
        // Critical for chiplet-aware swizzling on multi-XCC CDNA3/4 partitions.
        var xcc_count: c_int = 0;
        const xcc_status = get_attribute(&xcc_count, c.hipDeviceAttributeNumberOfXccs, ordinal);
        if (xcc_status != c.hipSuccess) {
            return fail(
                error.InvalidDeviceProperties,
                "Device {d} hipDeviceGetAttribute(hipDeviceAttributeNumberOfXccs) failed with HIP error {d}",
                .{ ordinal, xcc_status },
            );
        }
        return .{ .device = device, .xcc_count = xcc_count };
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
    multiprocessor_count: ?u32 = null,
    max_lds_per_workgroup: ?u32 = null,

    fn read(ordinal: i32, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
        // StreamExecutor ROCm maps localHardwareId to the HIP device ordinal; required to identify the device.
        if (ordinal < 0) return fail(error.InvalidDeviceProperties, "PJRT returned invalid HIP device ordinal {d}", .{ordinal});

        const Name = enum {
            compute_capability,
            core_count,
            shared_memory_per_block_optin,
        };
        var arch: ?Arch = null;
        var multiprocessor_count: ?u32 = null;
        var max_lds_per_workgroup: ?u32 = null;
        for (attributes) |attr| {
            switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
                .compute_capability => {
                    // Always populated by XLA's StreamExecutorGpuTopologyDescription from prop.gcnArchName;
                    // critical to select AMDGPU targets and arch invariants.
                    // Wrong-typed compute_capability is malformed PJRT metadata, not an
                    // unknown GPU architecture.
                    const value = switch (attr.value()) {
                        .string => |s| s,
                        else => return fail(error.InvalidDeviceProperties, "Device {d} PJRT compute_capability must be a string, got {t}", .{ ordinal, attr.kind() }),
                    };
                    const parsed = parseArch(value) orelse
                        return fail(error.UnsupportedArchitecture, "Device {d} has unsupported PJRT compute_capability '{s}'", .{ ordinal, value });
                    // Reject contradictory duplicate compute_capability attributes instead
                    // of silently letting the first or last value win.
                    if (arch) |existing| {
                        if (existing != parsed) {
                            return fail(error.InvalidDeviceProperties, "Device {d} PJRT reported conflicting architectures {t} and {t}", .{ ordinal, existing, parsed });
                        }
                    } else {
                        arch = parsed;
                    }
                },
                .core_count => multiprocessor_count = readLimit(ordinal, attr, multiprocessor_count),
                .shared_memory_per_block_optin => max_lds_per_workgroup = readLimit(ordinal, attr, max_lds_per_workgroup),
            }
        }
        return .{
            .arch = arch orelse return fail(error.UnsupportedArchitecture, "PJRT did not report compute_capability for device {d}", .{ordinal}),
            .multiprocessor_count = multiprocessor_count,
            .max_lds_per_workgroup = max_lds_per_workgroup,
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

/// Parses the architecture prefix of an AMDHSA target ID (`gfxNNN[:feature...]`).
/// Rejects empty suffix segments (`gfx942:`), while ignoring `:sramecc`/`:xnack`
/// feature polarity because XLA's `AMDGPUTargetModuleLinker` handles them.
fn parseArch(text: []const u8) ?Arch {
    var parts = std.mem.splitScalar(u8, text, ':');
    const arch = std.meta.stringToEnum(Arch, parts.first()) orelse return null;
    while (parts.next()) |token| {
        if (token.len == 0) return null;
    }
    return arch;
}

test "ROCm architecture parsing extracts arch and rejects unknown or malformed target IDs" {
    try std.testing.expectEqual(@as(?Arch, .gfx942), parseArch("gfx942:sramecc+:xnack-"));
    try std.testing.expectEqual(@as(?Arch, .gfx950), parseArch("gfx950"));
    for ([_][]const u8{
        "",
        "gfx999",
        "gfx942junk",
        "unknown",
        "gfx942:",
        "gfx942::xnack-",
    }) |text| {
        try std.testing.expectEqual(@as(?Arch, null), parseArch(text));
    }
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
        .multiprocessor_count = 32,
    }, reported);
    try std.testing.expectEqualDeep(
        PjrtProperties{ .arch = .gfx942 },
        try PjrtProperties.read(0, &.{
            .init(.string, "compute_capability", "gfx942:sramecc+"),
            .init(.string, "compute_capability", "gfx942:xnack-"),
        }),
    );
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(-1, &.{.init(.string, "compute_capability", "gfx942")}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx999")}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "gfx942:")}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{.init(.int64, "compute_capability", 942)}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "gfx942"),
        .init(.string, "compute_capability", "gfx950"),
    }));
}

fn testHip(arch: Arch, wave_size: c_int) HipProperties {
    var gcn_arch_name: [256]u8 = @splat(0);
    const name = @tagName(arch);
    @memcpy(gcn_arch_name[0..name.len], name);
    return .{
        .device = .{
            .gcnArchName = gcn_arch_name,
            .warpSize = wave_size,
            .multiProcessorCount = 120,
            .l2CacheSize = 4 * MiB,
            .maxThreadsPerBlock = 512,
            .maxThreadsPerMultiProcessor = 2048,
            .maxThreadsDim = .{ 512, 512, 512 },
            .maxGridSize = .{ 2147483647, 65535, 65535 },
            .sharedMemPerBlockOptin = 64 * KiB,
            .maxSharedMemoryPerMultiProcessor = 64 * KiB,
        },
        .xcc_count = 1,
    };
}

fn setArchName(hip: *HipProperties, text: []const u8) void {
    hip.device.gcnArchName = @splat(0);
    @memcpy(hip.device.gcnArchName[0..text.len], text);
}

test "ROCm discovery reconciles PJRT limits, LDS alignment and L2 estimation" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;

    // PJRT narrows MP count and max LDS; per-axis workgroup dim clamps to
    // max_threads_per_workgroup; smaller HIP MP count wins over PJRT.
    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "gfx942:sramecc+:xnack-"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 32 * KiB),
    });
    var full = testHip(.gfx942, 64);
    setArchName(&full, "gfx942:sramecc+:xnack-");
    full.device.multiProcessorCount = 304;
    full.device.maxThreadsDim = .{ 1024, 512, 256 };
    full.xcc_count = 8;
    const first = try resolve(0, reported, full);
    try std.testing.expectEqual(32, first.multiprocessor_count);
    try std.testing.expectEqual(8, first.xcc_count);
    try std.testing.expectEqual([3]u32{ 512, 512, 256 }, first.max_workgroup_dimensions);
    try std.testing.expectEqual(32 * KiB, first.max_lds_per_workgroup);
    try std.testing.expectEqual(64 * KiB, first.lds_per_multiprocessor);

    var masked = full;
    masked.device.multiProcessorCount = 16;
    try std.testing.expectEqual(16, (try resolve(0, reported, masked)).multiprocessor_count);

    // CDNA4 (gfx950): PJRT narrowing max LDS passes through; an unaligned MP pool
    // (1280 B grain: 64 KiB = 51 * 1280 + 256) floors max_lds_per_workgroup so a
    // max-sized workgroup still fits 1 WG/MP.
    var mi350 = testHip(.gfx950, 64);
    mi350.device.sharedMemPerBlockOptin = 160 * KiB;
    mi350.device.maxSharedMemoryPerMultiProcessor = 160 * KiB;
    const narrowed = try resolve(0, .{ .arch = .gfx950, .max_lds_per_workgroup = 128 * KiB }, mi350);
    try std.testing.expectEqual(128 * KiB, narrowed.max_lds_per_workgroup);

    var unaligned = mi350;
    unaligned.device.maxSharedMemoryPerMultiProcessor = 64 * KiB;
    const floored = try resolve(0, .{ .arch = .gfx950 }, unaligned);
    try std.testing.expectEqual(51 * 1280, floored.max_lds_per_workgroup);
    try std.testing.expectEqual(@as(u32, 1), floored.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 256,
        .lds_bytes = floored.max_lds_per_workgroup,
    }));

    // L2 cache estimates per-arch capacity only when HIP reports 0; positive values pass through and negative values fail.
    var radeon = testHip(.gfx1201, 32);
    radeon.device.l2CacheSize = 0;
    try std.testing.expectEqual(6 * MiB, (try resolve(0, .{ .arch = .gfx1201 }, radeon)).local_l2_cache_bytes);
    radeon.device.l2CacheSize = 8 * MiB;
    try std.testing.expectEqual(8 * MiB, (try resolve(0, .{ .arch = .gfx1201 }, radeon)).local_l2_cache_bytes);
    radeon.device.l2CacheSize = -1;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, .{ .arch = .gfx1201 }, radeon));
}

test "ROCm discovery normalizes CU/WGP waves and rejects inconsistent device properties" {
    if (comptime !platforms_options.rocm_enabled) return error.SkipZigTest;

    // RDNA3 (gfx1100): WGP mode (128 KiB LDS -> 2 CUs, 64 waves) vs CU mode (64 KiB -> 1 CU, 32 waves).
    var wgp = testHip(.gfx1100, 32);
    wgp.device.multiProcessorCount = 48;
    wgp.device.maxSharedMemoryPerMultiProcessor = 128 * KiB;
    const native = try resolve(0, .{ .arch = .gfx1100, .multiprocessor_count = 48 }, wgp);
    try std.testing.expectEqual(@as(u32, 2), native.computeUnitsPerMultiprocessor());
    try std.testing.expectEqual(@as(u32, 64), native.max_waves_per_multiprocessor);

    // Inflated Wave32 CU threads (2048 -> 64 waves) clamp to 32 physical waves.
    const clamped_cu = try resolve(0, .{ .arch = .gfx1100 }, testHip(.gfx1100, 32));
    try std.testing.expectEqual(@as(u32, 1), clamped_cu.computeUnitsPerMultiprocessor());
    try std.testing.expectEqual(@as(u32, 32), clamped_cu.max_waves_per_multiprocessor);

    // Workgroup exceeding clamped CU wave capacity (32 * 32 = 1024 < 2048) is rejected.
    var oversized_block = testHip(.gfx1100, 32);
    oversized_block.device.maxThreadsPerBlock = 2048;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, .{ .arch = .gfx1100 }, oversized_block));

    // Reject non-native wave width (including Wave64 on RDNA), mismatched/malformed arch, non-positive capacity,
    // zero sharedMemPerBlockOptin, usize->u32 overflow, sub-grain LDS, and unaligned MP threads.
    const mi100: PjrtProperties = .{ .arch = .gfx908, .multiprocessor_count = 120 };
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, testHip(.gfx908, 32)));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, .{ .arch = .gfx1100 }, testHip(.gfx1100, 64)));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, testHip(.gfx942, 64)));
    var malformed_arch = testHip(.gfx908, 64);
    setArchName(&malformed_arch, "gfx908:");
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, malformed_arch));

    var zero_xcc = testHip(.gfx908, 64);
    zero_xcc.xcc_count = 0;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, zero_xcc));

    var zero_optin = testHip(.gfx908, 64);
    zero_optin.device.sharedMemPerBlockOptin = 0;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, zero_optin));

    var overflow_optin = testHip(.gfx908, 64);
    overflow_optin.device.sharedMemPerBlockOptin = std.math.maxInt(usize);
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, overflow_optin));

    var sub_grain_lds = testHip(.gfx950, 64);
    sub_grain_lds.device.maxSharedMemoryPerMultiProcessor = 1024;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, .{ .arch = .gfx950 }, sub_grain_lds));

    var unaligned_threads = testHip(.gfx908, 64);
    unaligned_threads.device.maxThreadsPerMultiProcessor = 100;
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(0, mi100, unaligned_threads));
}

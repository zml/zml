const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

architecture: Architecture,
properties: DeviceProperties,
/// Architectural limits restricted by device and PJRT partition properties.
limits: Limits,

pub fn init(architecture: Architecture, properties: DeviceProperties) Capabilities {
    return .{
        .architecture = architecture,
        .properties = properties,
        .limits = properties.restrict(architecture.unrestrictedLimits()),
    };
}

pub fn merge(lhs: Capabilities, rhs: Capabilities) ?Capabilities {
    if (lhs.architecture != rhs.architecture) return null;
    return .init(lhs.architecture, lhs.properties.merge(rhs.properties));
}

/// Registers are counted in 32-bit registers, memory in bytes.
pub const Limits = struct {
    warpSize: u32,
    maxThreadsPerBlock: u32,
    /// Per-axis block size limits (x, y, z), in threads.
    maxBlockDimensions: [3]u32,
    /// Per-axis grid size limits (x, y, z), in blocks.
    maxGridDimensions: [3]u32,
    /// Resident warps per SM, before kernel resource usage.
    maxWarpsPerSm: u32,
    /// Resident blocks per SM, before kernel resource usage.
    maxBlocksPerSm: u32,
    warpSchedulersPerSm: u32,
    /// Registers are allocated per sub-partition, so residency also depends on
    /// how warps are spread across them.
    smSubpartitions: u32,
    /// Register allocation granularity, per warp.
    registerAllocationPerWarp: u32,
    /// Shared memory allocation granularity, per block.
    sharedMemoryAllocationBytes: u32,
    registersPerSm: u32,
    registersPerBlock: u32,
    registersPerThread: u32,
    /// Kernel shared-memory bytes/block without explicit larger-memory opt-in.
    sharedMemoryPerBlock: u32,
    /// Shared memory per block with the CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    /// opt-in. Only dynamic shared memory can exceed sharedMemoryPerBlock.
    sharedMemoryPerBlockOptin: u32,
    /// Combined L1 and shared memory per SM.
    unifiedL1SharedBytes: u32,
    /// Shared memory sizes per SM that the L1/shared split can be configured to,
    /// in ascending order. The 328 KiB carveout on SM107 requires oversized
    /// shared memory mode in addition to selecting the carveout.
    sharedMemoryCarveouts: []const u32,
    sharedMemoryBanks: u32,
    sharedMemoryBankBytes: u32,
    /// Global memory access granularity.
    globalMemorySectorBytes: u32,

    pub fn maxThreadsPerSm(self: Limits) u32 {
        return self.warpSize * self.maxWarpsPerSm;
    }

    pub fn sharedMemoryPerSm(self: Limits) u32 {
        return self.sharedMemoryCarveouts[self.sharedMemoryCarveouts.len - 1];
    }

    /// requiredBytes must include allocation rounding and reservedSharedMemoryPerBlock
    /// for every resident block.
    pub fn sharedMemoryCarveout(self: Limits, requiredBytes: u64) ?u32 {
        for (self.sharedMemoryCarveouts) |bytes| if (bytes >= requiredBytes) return bytes;
        return null;
    }
};

/// Device properties collected in hardware_query.zig. PJRT partition limits
/// constrain multiprocessorCount, sharedMemoryPerBlockOptinLimit and globalMemoryBytes.
/// Other fields describe the whole device as reported by the CUDA driver.
/// https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html
pub const DeviceProperties = struct {
    multiprocessorCount: ?u32 = null,
    /// Device cap on Limits.sharedMemoryPerBlockOptin.
    sharedMemoryPerBlockOptinLimit: ?u32 = null,
    /// Shared memory the driver reserves per resident block, on top of the kernel's.
    reservedSharedMemoryPerBlock: ?u32 = null,
    l2CacheBytes: ?u32 = null,
    /// Maximum L2 set-aside for persisting accesses (CU_LIMIT_PERSISTING_L2_CACHE_SIZE).
    persistingL2CacheBytes: ?u32 = null,
    /// Maximum CUaccessPolicyWindow.num_bytes.
    accessPolicyWindowBytes: ?u32 = null,
    globalMemoryBytes: ?u64 = null,
    memoryBusWidthBits: ?u32 = null,
    typicalClockRateKHz: ?u32 = null,
    /// Bandwidth also depends on the memory's transfers per clock, which is not reported.
    peakMemoryClockRateKHz: ?u32 = null,
    /// Host/device copy engines, unrelated to in-kernel async copies or TMA.
    asyncEngineCount: ?u32 = null,
    concurrentKernels: ?bool = null,
    cooperativeLaunch: ?bool = null,
    clusterLaunch: ?bool = null,
    integrated: ?bool = null,
    eccEnabled: ?bool = null,

    fn merge(self: DeviceProperties, other: DeviceProperties) DeviceProperties {
        var result: DeviceProperties = .{};
        inline for (comptime std.meta.tags(std.meta.FieldEnum(DeviceProperties))) |field| {
            const name = comptime @tagName(field);
            const lhs = @field(self, name);
            const rhs = @field(other, name);
            @field(result, name) = switch (field) {
                .multiprocessorCount,
                .l2CacheBytes,
                .persistingL2CacheBytes,
                .accessPolicyWindowBytes,
                .globalMemoryBytes,
                .memoryBusWidthBits,
                .typicalClockRateKHz,
                .peakMemoryClockRateKHz,
                .asyncEngineCount,
                => if (lhs != null and rhs != null) @min(lhs.?, rhs.?) else null,
                // Unknown means unrestricted, so a known restriction is kept.
                .sharedMemoryPerBlockOptinLimit => if (lhs != null and rhs != null) @min(lhs.?, rhs.?) else lhs orelse rhs,
                .reservedSharedMemoryPerBlock => if (lhs != null and rhs != null) @max(lhs.?, rhs.?) else null,
                .concurrentKernels, .cooperativeLaunch, .clusterLaunch => if (lhs == false or rhs == false) false else if (lhs == true and rhs == true) true else null,
                // These describe configuration, not an ordered capacity.
                .integrated, .eccEnabled => if (lhs == rhs) lhs else null,
            };
        }
        return result;
    }

    fn restrict(self: DeviceProperties, architectureLimits: Limits) Limits {
        var result = architectureLimits;
        if (self.sharedMemoryPerBlockOptinLimit) |bytes| {
            result.sharedMemoryPerBlock = @min(result.sharedMemoryPerBlock, bytes);
            result.sharedMemoryPerBlockOptin = @min(result.sharedMemoryPerBlockOptin, bytes);
        }
        return result;
    }
};

pub const Generation = enum {
    turing,
    ampere,
    ada,
    hopper,
    blackwell,
    rubin,
};

/// Native hardware features. tensor* flags list the operand types tensor cores accept.
pub const Feature = enum {
    /// Asynchronous global-to-shared copies (cp.async).
    asyncCopy,
    /// Split arrive/wait barriers (mbarrier).
    splitBarrier,
    /// Warp reductions (redux.sync).
    warpReduce,
    persistingL2,
    /// Tensor Memory Accelerator.
    tma,
    /// Thread block clusters.
    clusters,
    /// Access to the shared memory of other blocks in the cluster.
    distributedSharedMemory,
    /// Cancellation of pending clusters to take over their work.
    clusterLaunchControl,
    /// DPX dynamic-programming instructions in hardware rather than emulated.
    nativeDpx,
    tensorFp16,
    tensorBf16,
    tensorTf32,
    tensorFp64,
    tensorFp8,
    tensorFp6,
    tensorFp4,
    tensorInt8,
    tensorInt4,
    /// Structured-sparse MMA.
    sparseMma,
    /// MMA with block-scaled operands.
    blockScaledMma,
    /// Hopper asynchronous warpgroup MMA (128 threads).
    wgmma,
    /// Tensor-memory MMA, except the INT8 kind.
    tcgen05,
    /// tcgen05.mma with kind::i8.
    tcgen05Int8,
};

/// Results per clock per SM; a multiply-add is one result. fp16x2, fp32 and fp64
/// cover add, multiply and multiply-add. Rates of instructions sharing an
/// execution pipe do not add up.
/// https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#throughput-of-native-arithmetic-instructions
pub const InstructionThroughput = struct {
    /// Per half2 instruction (add.f16x2). BF16 rates differ.
    fp16x2: u32,
    fp32: u32,
    fp64: u32,
    int32Add: u32,
    int32MultiplyAdd: u32,
    /// Approximate FP32 rcp, rsqrt, lg2, ex2, sin and cos.
    specialFunctions: u32,
    /// Assuming converged threads.
    warpShuffle: u32,
};

/// Features are not monotonic in the numeric value: use supports() rather than
/// comparing compute capabilities.
/// https://developer.nvidia.com/cuda/gpus
///
/// Keep in sync with the bundled ptxas. The a/f suffixes select compiler feature
/// sets and are excluded from the device list. After a CUDA build, run
///   bazel-bin/external/*libzml_cuda_linux_*/sandbox/bin/ptxas --list-arch
pub const Architecture = enum(u16) {
    /// Turing: GeForce RTX 2080.
    sm75 = 75,
    /// Ampere: A100.
    sm80 = 80,
    /// Ampere: GeForce RTX 3090.
    sm86 = 86,
    /// Ampere: Jetson AGX Orin.
    sm87 = 87,
    /// Ampere. NVIDIA's cuda::arch_traits uses SM86 limits for SM88.
    sm88 = 88,
    /// Ada Lovelace: GeForce RTX 4090.
    sm89 = 89,
    /// Hopper: H100.
    sm90 = 90,
    /// Blackwell: B200.
    sm100 = 100,
    /// Blackwell: B300.
    sm103 = 103,
    /// Rubin: VR NVL72.
    sm107 = 107,
    /// Blackwell: Jetson T5000 (Thor).
    sm110 = 110,
    /// Blackwell: GeForce RTX 5090.
    sm120 = 120,
    /// Blackwell: GB10 (DGX Spark).
    sm121 = 121,

    pub fn generation(self: Architecture) Generation {
        return switch (self) {
            .sm75 => .turing,
            .sm80, .sm86, .sm87, .sm88 => .ampere,
            .sm89 => .ada,
            .sm90 => .hopper,
            .sm100, .sm103, .sm110, .sm120, .sm121 => .blackwell,
            .sm107 => .rubin,
        };
    }

    /// Hardware support only. Some instructions require a family-specific (f)
    /// or architecture-specific (a) compiler target, e.g. wgmma requires sm_90a.
    /// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
    /// https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-module-directives-target
    pub fn supports(self: Architecture, feature: Feature) bool {
        return switch (feature) {
            .tensorFp16 => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            },
            .tensorInt8 => switch (self) {
                .sm107 => false,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tensorInt4 => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89 => true,
                .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => false,
            },
            .asyncCopy, .splitBarrier, .warpReduce, .persistingL2, .tensorBf16, .tensorTf32, .sparseMma => switch (self) {
                .sm75 => false,
                .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            },
            .tensorFp64 => switch (self) {
                .sm80, .sm90, .sm100, .sm107 => true,
                .sm75, .sm86, .sm87, .sm88, .sm89, .sm103, .sm110, .sm120, .sm121 => false,
            },
            .tensorFp8 => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88 => false,
                .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            },
            .tma, .clusters, .distributedSharedMemory => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89 => false,
                .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            },
            .nativeDpx => switch (self) {
                .sm90, .sm100, .sm103, .sm107 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm110, .sm120, .sm121 => false,
            },
            .wgmma => switch (self) {
                .sm90 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => false,
            },
            .clusterLaunchControl => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90 => false,
                .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            },
            .tensorFp6, .tensorFp4, .blockScaledMma => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90 => false,
                .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            },
            .tcgen05 => switch (self) {
                .sm100, .sm103, .sm107, .sm110 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm120, .sm121 => false,
            },
            .tcgen05Int8 => switch (self) {
                .sm100, .sm110 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm103, .sm107, .sm120, .sm121 => false,
            },
        };
    }

    /// Null when NVIDIA's table has no entry for this compute capability.
    pub fn throughput(self: Architecture) ?InstructionThroughput {
        return switch (self) {
            .sm87, .sm88, .sm107, .sm110 => null,
            .sm75 => .{ .fp16x2 = 64, .fp32 = 64, .fp64 = 2, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 16 },
            .sm80 => .{ .fp16x2 = 128, .fp32 = 64, .fp64 = 32, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
            .sm86, .sm89, .sm103, .sm120, .sm121 => .{ .fp16x2 = 64, .fp32 = 128, .fp64 = 2, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
            .sm90 => .{ .fp16x2 = 128, .fp32 = 128, .fp64 = 64, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
            .sm100 => .{ .fp16x2 = 64, .fp32 = 128, .fp64 = 64, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
        };
    }

    /// Null where NVIDIA's tuning guides do not document it.
    /// https://docs.nvidia.com/cuda/turing-tuning-guide/#instruction-scheduling
    pub fn dependentFp32FmaLatencyCycles(self: Architecture) ?u32 {
        return switch (self) {
            .sm75 => 4,
            .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => null,
        };
    }

    /// Accepts PJRT's "major.minor" (a bare major means minor 0), "smNN" and "sm_NN".
    pub fn parse(text: []const u8) ?Architecture {
        if (std.mem.startsWith(u8, text, "sm_")) {
            const value = parseDecimal(text[3..]) orelse return null;
            return std.enums.fromInt(Architecture, value);
        }
        if (std.mem.startsWith(u8, text, "sm")) return std.meta.stringToEnum(Architecture, text);
        var parts = std.mem.splitScalar(u8, text, '.');
        const major = parseDecimal(parts.first()) orelse return null;
        const minor = parseDecimal(parts.next() orelse "0") orelse return null;
        if (parts.next() != null or major > 6553 or minor > 9) return null;
        return std.enums.fromInt(Architecture, std.math.add(u16, major * 10, minor) catch return null);
    }

    // /!\ Use `limits` attributes above, not this function /!\
    /// Sources: CUDA 13.5 technical specifications, the
    /// per-architecture tuning guides for carveouts, cuda_occupancy.h for allocation
    /// granularity and the best practices guide for bank and sector geometry.
    /// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications
    /// https://docs.nvidia.com/cuda/blackwell-tuning-guide/#unified-shared-memory-l1-texture-cache
    /// https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#memory-optimizations
    fn unrestrictedLimits(self: Architecture) Limits {
        return switch (self) {
            .sm75 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = 32,
                .maxBlocksPerSm = 16,
                .warpSchedulersPerSm = 4,
                .smSubpartitions = 4,
                .registerAllocationPerWarp = 256,
                .sharedMemoryAllocationBytes = 256,
                .registersPerSm = 64 * KiB,
                .registersPerBlock = 64 * KiB,
                .registersPerThread = 255,
                .sharedMemoryPerBlock = 48 * KiB,
                .sharedMemoryPerBlockOptin = 64 * KiB,
                .unifiedL1SharedBytes = 96 * KiB,
                .sharedMemoryCarveouts = &.{ 32 * KiB, 64 * KiB },
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .globalMemorySectorBytes = 32,
            },
            .sm80 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = 64,
                .maxBlocksPerSm = 32,
                .warpSchedulersPerSm = 4,
                .smSubpartitions = 4,
                .registerAllocationPerWarp = 256,
                .sharedMemoryAllocationBytes = 128,
                .registersPerSm = 64 * KiB,
                .registersPerBlock = 64 * KiB,
                .registersPerThread = 255,
                .sharedMemoryPerBlock = 48 * KiB,
                .sharedMemoryPerBlockOptin = 163 * KiB,
                .unifiedL1SharedBytes = 192 * KiB,
                .sharedMemoryCarveouts = &.{ 0, 8 * KiB, 16 * KiB, 32 * KiB, 64 * KiB, 100 * KiB, 132 * KiB, 164 * KiB },
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .globalMemorySectorBytes = 32,
            },
            .sm87 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = 48,
                .maxBlocksPerSm = 16,
                .warpSchedulersPerSm = 4,
                .smSubpartitions = 4,
                .registerAllocationPerWarp = 256,
                .sharedMemoryAllocationBytes = 128,
                .registersPerSm = 64 * KiB,
                .registersPerBlock = 64 * KiB,
                .registersPerThread = 255,
                .sharedMemoryPerBlock = 48 * KiB,
                .sharedMemoryPerBlockOptin = 163 * KiB,
                .unifiedL1SharedBytes = 192 * KiB,
                .sharedMemoryCarveouts = &.{ 0, 8 * KiB, 16 * KiB, 32 * KiB, 64 * KiB, 100 * KiB, 132 * KiB, 164 * KiB },
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .globalMemorySectorBytes = 32,
            },
            .sm86, .sm88, .sm89, .sm120, .sm121 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = 48,
                .maxBlocksPerSm = if (self == .sm86 or self == .sm88) 16 else 24,
                .warpSchedulersPerSm = 4,
                .smSubpartitions = 4,
                .registerAllocationPerWarp = 256,
                .sharedMemoryAllocationBytes = 128,
                .registersPerSm = 64 * KiB,
                .registersPerBlock = 64 * KiB,
                .registersPerThread = 255,
                .sharedMemoryPerBlock = 48 * KiB,
                .sharedMemoryPerBlockOptin = 99 * KiB,
                .unifiedL1SharedBytes = 128 * KiB,
                .sharedMemoryCarveouts = &.{ 0, 8 * KiB, 16 * KiB, 32 * KiB, 64 * KiB, 100 * KiB },
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .globalMemorySectorBytes = 32,
            },
            .sm107 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = 32,
                .maxBlocksPerSm = 16,
                .warpSchedulersPerSm = 4,
                .smSubpartitions = 4,
                .registerAllocationPerWarp = 256,
                .sharedMemoryAllocationBytes = 128,
                .registersPerSm = 64 * KiB,
                .registersPerBlock = 64 * KiB,
                .registersPerThread = 255,
                .sharedMemoryPerBlock = 48 * KiB,
                // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES cannot enable oversized shared memory.
                .sharedMemoryPerBlockOptin = 227 * KiB,
                .unifiedL1SharedBytes = 336 * KiB,
                .sharedMemoryCarveouts = &.{ 0, 8 * KiB, 16 * KiB, 32 * KiB, 64 * KiB, 100 * KiB, 132 * KiB, 164 * KiB, 196 * KiB, 228 * KiB, 328 * KiB },
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .globalMemorySectorBytes = 32,
            },
            .sm90, .sm100, .sm103, .sm110 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = if (self == .sm110) 48 else 64,
                .maxBlocksPerSm = if (self == .sm110) 24 else 32,
                .warpSchedulersPerSm = 4,
                .smSubpartitions = 4,
                .registerAllocationPerWarp = 256,
                .sharedMemoryAllocationBytes = 128,
                .registersPerSm = 64 * KiB,
                .registersPerBlock = 64 * KiB,
                .registersPerThread = 255,
                .sharedMemoryPerBlock = 48 * KiB,
                .sharedMemoryPerBlockOptin = 227 * KiB,
                .unifiedL1SharedBytes = 256 * KiB,
                .sharedMemoryCarveouts = &.{ 0, 8 * KiB, 16 * KiB, 32 * KiB, 64 * KiB, 100 * KiB, 132 * KiB, 164 * KiB, 196 * KiB, 228 * KiB },
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .globalMemorySectorBytes = 32,
            },
        };
    }
};

fn parseDecimal(text: []const u8) ?u16 {
    if (text.len == 0) return null;
    for (text) |char| if (!std.ascii.isDigit(char)) return null;
    return std.fmt.parseInt(u16, text, 10) catch null;
}

test "device restrictions preserve architectural limits" {
    const cuda: Capabilities = .init(.sm100, .{ .sharedMemoryPerBlockOptinLimit = 64 * KiB });
    try std.testing.expectEqual(Generation.blackwell, cuda.architecture.generation());
    try std.testing.expect(cuda.architecture.unrestrictedLimits().sharedMemoryPerBlockOptin > 64 * KiB);
    try std.testing.expectEqual(64 * KiB, cuda.limits.sharedMemoryPerBlockOptin);
}

test "CUDA capability merges reject different compute capabilities" {
    const sm100: Capabilities = .init(.sm100, .{});
    const sm103: Capabilities = .init(.sm103, .{});
    try std.testing.expectEqual(null, sm100.merge(sm103));
    try std.testing.expectEqual(null, sm103.merge(sm100));
}

test "CUDA architecture parsing excludes retired targets and compiler feature suffixes" {
    try std.testing.expectEqual(Architecture.sm110, Architecture.parse("11.0"));
    for ([_][]const u8{ "7.0", "7.2", "10.1", "sm70", "sm_72", "sm_101", "sm90a", "sm_100a", "sm_100f" }) |text| {
        try std.testing.expectEqual(null, Architecture.parse(text));
    }
}

test "CUDA architecture parsing rejects missing and unrecognized architectures" {
    try std.testing.expectEqual(Capabilities.Architecture.sm100, Capabilities.Architecture.parse("10.0"));
    try std.testing.expectEqual(Capabilities.Architecture.sm100, Capabilities.Architecture.parse("10"));
    try std.testing.expectEqual(Capabilities.Architecture.sm103, Capabilities.Architecture.parse("sm_103"));
    try std.testing.expectEqual(Capabilities.Architecture.sm120, Capabilities.Architecture.parse("sm120"));
    for ([_][]const u8{ "", "unknown", "0", "sm0", "sm_0", "10.0.1", "10.10", "10.", "-1", "+10", "10_0", "6553.9", "99999", "13.0", "sm_999" }) |text| {
        try std.testing.expectEqual(null, Capabilities.Architecture.parse(text));
    }
}

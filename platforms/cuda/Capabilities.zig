const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

compute: Compute,
hardware: Hardware,

pub fn init(compute: Compute, properties: Hardware.Properties) Capabilities {
    return .{
        .compute = compute,
        .hardware = .{
            .limits = properties.restrict(compute.limits()),
            .properties = properties,
        },
    };
}

pub fn merge(lhs: Capabilities, rhs: Capabilities) ?Capabilities {
    if (lhs.compute != rhs.compute) return null;
    return .init(lhs.compute, lhs.hardware.properties.merge(rhs.hardware.properties));
}

pub const Hardware = struct {
    limits: Limits,
    properties: Properties,

    /// Architectural limits. Registers are counted in 32-bit registers, memory in bytes.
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
        /// in ascending order.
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

    /// Driver-reported device properties, see hardware_query.zig.
    /// https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html
    ///
    /// PJRT can expose a partition of the device: zml/core/platform.zig narrows
    /// multiprocessorCount, sharedMemoryPerBlockOptinLimit and globalMemoryBytes to
    /// it. The other fields still describe the whole device.
    pub const Properties = struct {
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

        fn merge(self: Properties, other: Properties) Properties {
            var result: Properties = .{};
            inline for (comptime std.meta.tags(std.meta.FieldEnum(Properties))) |field| {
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

        fn restrict(self: Properties, architectureLimits: Hardware.Limits) Hardware.Limits {
            var result = architectureLimits;
            if (self.sharedMemoryPerBlockOptinLimit) |bytes| {
                result.sharedMemoryPerBlock = @min(result.sharedMemoryPerBlock, bytes);
                result.sharedMemoryPerBlockOptin = @min(result.sharedMemoryPerBlockOptin, bytes);
            }
            return result;
        }
    };
};

pub const Architecture = enum {
    volta,
    turing,
    ampere,
    ada,
    hopper,
    blackwell,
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
    /// Blackwell tensor-memory MMA, except the INT8 kind.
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
/// https://developer.nvidia.com/cuda/gpus/legacy
pub const Compute = enum(u16) {
    /// Volta: Tesla V100.
    sm70 = 70,
    /// Volta: Jetson AGX Xavier.
    sm72 = 72,
    /// Turing: GeForce RTX 2080.
    sm75 = 75,
    /// Ampere: A100.
    sm80 = 80,
    /// Ampere: GeForce RTX 3090.
    sm86 = 86,
    /// Ampere: Jetson AGX Orin.
    sm87 = 87,
    /// Ada Lovelace: GeForce RTX 4090.
    sm89 = 89,
    /// Hopper: H100.
    sm90 = 90,
    /// Blackwell: B200.
    sm100 = 100,
    /// Blackwell: Jetson Thor (pre-CUDA 13 name for sm110).
    sm101 = 101,
    /// Blackwell: B300.
    sm103 = 103,
    /// Blackwell: Jetson T5000 (Thor).
    sm110 = 110,
    /// Blackwell: GeForce RTX 5090.
    sm120 = 120,
    /// Blackwell: GB10 (DGX Spark).
    sm121 = 121,

    pub fn architecture(self: Compute) Architecture {
        return switch (self) {
            .sm70, .sm72 => .volta,
            .sm75 => .turing,
            .sm80, .sm86, .sm87 => .ampere,
            .sm89 => .ada,
            .sm90 => .hopper,
            .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => .blackwell,
        };
    }

    /// Hardware support only: some features also need an architecture-specific
    /// target, e.g. wgmma requires sm_90a.
    /// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
    /// https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-module-directives-target
    pub fn supports(self: Compute, feature: Feature) bool {
        return switch (feature) {
            .tensorFp16 => switch (self) {
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89, .sm90, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tensorInt8 => switch (self) {
                .sm70, .sm72 => false,
                .sm75, .sm80, .sm86, .sm87, .sm89, .sm90, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tensorInt4 => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm89 => true,
                .sm70, .sm72, .sm90, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => false,
            },
            .asyncCopy, .splitBarrier, .warpReduce, .persistingL2, .tensorBf16, .tensorTf32, .sparseMma => switch (self) {
                .sm70, .sm72, .sm75 => false,
                .sm80, .sm86, .sm87, .sm89, .sm90, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tensorFp64 => switch (self) {
                .sm80, .sm90, .sm100 => true,
                .sm70, .sm72, .sm75, .sm86, .sm87, .sm89, .sm101, .sm103, .sm110, .sm120, .sm121 => false,
            },
            .tensorFp8 => switch (self) {
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87 => false,
                .sm89, .sm90, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tma, .clusters, .distributedSharedMemory => switch (self) {
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89 => false,
                .sm90, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .nativeDpx => switch (self) {
                .sm90, .sm100, .sm103 => true,
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89, .sm101, .sm110, .sm120, .sm121 => false,
            },
            .wgmma => switch (self) {
                .sm90 => true,
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => false,
            },
            .clusterLaunchControl => switch (self) {
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89, .sm90 => false,
                .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tensorFp6, .tensorFp4, .blockScaledMma => switch (self) {
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89, .sm90 => false,
                .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tcgen05 => switch (self) {
                .sm100, .sm101, .sm103, .sm110 => true,
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89, .sm90, .sm120, .sm121 => false,
            },
            .tcgen05Int8 => switch (self) {
                .sm100, .sm101, .sm110 => true,
                .sm70, .sm72, .sm75, .sm80, .sm86, .sm87, .sm89, .sm90, .sm103, .sm120, .sm121 => false,
            },
        };
    }

    /// Null when NVIDIA's table has no entry for this compute capability.
    pub fn throughput(self: Compute) ?InstructionThroughput {
        return switch (self) {
            .sm70, .sm72, .sm87, .sm101, .sm110 => null,
            .sm75 => .{ .fp16x2 = 64, .fp32 = 64, .fp64 = 2, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 16 },
            .sm80 => .{ .fp16x2 = 128, .fp32 = 64, .fp64 = 32, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
            .sm86, .sm89, .sm103, .sm120, .sm121 => .{ .fp16x2 = 64, .fp32 = 128, .fp64 = 2, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
            .sm90 => .{ .fp16x2 = 128, .fp32 = 128, .fp64 = 64, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
            .sm100 => .{ .fp16x2 = 64, .fp32 = 128, .fp64 = 64, .int32Add = 128, .int32MultiplyAdd = 64, .specialFunctions = 16, .warpShuffle = 32 },
        };
    }

    /// Null where NVIDIA's tuning guides do not document it.
    /// https://docs.nvidia.com/cuda/volta-tuning-guide/#instruction-scheduling
    /// https://docs.nvidia.com/cuda/turing-tuning-guide/#instruction-scheduling
    pub fn dependentFp32FmaLatencyCycles(self: Compute) ?u32 {
        return switch (self) {
            .sm70, .sm72, .sm75 => 4,
            .sm80, .sm86, .sm87, .sm89, .sm90, .sm100, .sm101, .sm103, .sm110, .sm120, .sm121 => null,
        };
    }

    /// Accepts PJRT's "major.minor" (a bare major means minor 0), "smNN" and "sm_NN".
    pub fn parse(text: []const u8) ?Compute {
        if (std.mem.startsWith(u8, text, "sm_")) {
            const value = parseDecimal(text[3..]) orelse return null;
            return std.enums.fromInt(Compute, value);
        }
        if (std.mem.startsWith(u8, text, "sm")) return std.meta.stringToEnum(Compute, text);
        var parts = std.mem.splitScalar(u8, text, '.');
        const major = parseDecimal(parts.first()) orelse return null;
        const minor = parseDecimal(parts.next() orelse "0") orelse return null;
        if (parts.next() != null or major > 6553 or minor > 9) return null;
        return std.enums.fromInt(Compute, std.math.add(u16, major * 10, minor) catch return null);
    }

    /// Sources: CUDA 13.4 technical specifications (Volta from CUDA 12.9.1), the
    /// per-architecture tuning guides for carveouts, cuda_occupancy.h for allocation
    /// granularity and the best practices guide for bank and sector geometry.
    /// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html#features-and-technical-specifications
    /// https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#compute-capabilities
    /// https://docs.nvidia.com/cuda/blackwell-tuning-guide/#unified-shared-memory-l1-texture-cache
    /// https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#memory-optimizations
    fn limits(self: Compute) Hardware.Limits {
        return switch (self) {
            .sm70, .sm72 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = 64,
                .maxBlocksPerSm = 32,
                .warpSchedulersPerSm = 4,
                .smSubpartitions = 4,
                .registerAllocationPerWarp = 256,
                .sharedMemoryAllocationBytes = 256,
                .registersPerSm = 64 * KiB,
                .registersPerBlock = 64 * KiB,
                .registersPerThread = 255,
                .sharedMemoryPerBlock = 48 * KiB,
                .sharedMemoryPerBlockOptin = 96 * KiB,
                .unifiedL1SharedBytes = 128 * KiB,
                .sharedMemoryCarveouts = &.{ 0, 8 * KiB, 16 * KiB, 32 * KiB, 64 * KiB, 96 * KiB },
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .globalMemorySectorBytes = 32,
            },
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
            .sm86, .sm89, .sm120, .sm121 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = 48,
                .maxBlocksPerSm = switch (self) {
                    .sm86 => 16,
                    .sm89, .sm120, .sm121 => 24,
                    .sm70, .sm72, .sm75, .sm80, .sm87, .sm90, .sm100, .sm101, .sm103, .sm110 => unreachable,
                },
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
            .sm90, .sm100, .sm101, .sm103, .sm110 => .{
                .warpSize = 32,
                .maxThreadsPerBlock = 1024,
                .maxBlockDimensions = .{ 1024, 1024, 64 },
                .maxGridDimensions = .{ 2147483647, 65535, 65535 },
                .maxWarpsPerSm = if (self == .sm101 or self == .sm110) 48 else 64,
                .maxBlocksPerSm = if (self == .sm101 or self == .sm110) 24 else 32,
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

test "CUDA capabilities describe resources available on every device" {
    const larger: Capabilities = .init(.sm90, .{
        .multiprocessorCount = 132,
        .sharedMemoryPerBlockOptinLimit = 256 * KiB,
        .reservedSharedMemoryPerBlock = KiB,
        .l2CacheBytes = 50 * 1024 * KiB,
        .globalMemoryBytes = 80 * 1024 * 1024 * KiB,
        .asyncEngineCount = 3,
        .cooperativeLaunch = true,
        .clusterLaunch = true,
        .eccEnabled = true,
    });
    const smaller: Capabilities = .init(.sm90, .{
        .multiprocessorCount = 60,
        .sharedMemoryPerBlockOptinLimit = 99 * KiB,
        .reservedSharedMemoryPerBlock = 2 * KiB,
        .l2CacheBytes = 20 * 1024 * KiB,
        .globalMemoryBytes = 20 * 1024 * 1024 * KiB,
        .asyncEngineCount = 0,
        .cooperativeLaunch = true,
        .clusterLaunch = false,
        .eccEnabled = false,
    });
    try std.testing.expectEqual(227 * KiB, larger.hardware.limits.sharedMemoryPerBlockOptin);
    const common = Capabilities.merge(larger, smaller).?;
    try std.testing.expectEqual(Compute.sm90, common.compute);
    const hardware = common.hardware;
    try std.testing.expectEqual(60, hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(99 * KiB, hardware.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqual(2 * KiB, hardware.properties.reservedSharedMemoryPerBlock);
    try std.testing.expectEqual(20 * 1024 * KiB, hardware.properties.l2CacheBytes);
    try std.testing.expectEqual(20 * 1024 * 1024 * KiB, hardware.properties.globalMemoryBytes);
    try std.testing.expectEqual(0, hardware.properties.asyncEngineCount);
    try std.testing.expectEqual(true, hardware.properties.cooperativeLaunch);
    try std.testing.expectEqual(false, hardware.properties.clusterLaunch);
    try std.testing.expectEqual(null, hardware.properties.eccEnabled);
    try std.testing.expectEqualDeep(common, Capabilities.merge(smaller, larger).?);

    const unreported: Capabilities = .init(.sm90, .{});
    try std.testing.expectEqualDeep(Compute.sm90.limits(), unreported.hardware.limits);
    const partial = Capabilities.merge(common, unreported).?;
    try std.testing.expectEqual(null, partial.hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(null, partial.hardware.properties.reservedSharedMemoryPerBlock);
    try std.testing.expectEqual(null, partial.hardware.properties.cooperativeLaunch);
    try std.testing.expectEqual(false, partial.hardware.properties.clusterLaunch);
    try std.testing.expectEqual(99 * KiB, partial.hardware.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqualDeep(partial, larger.merge(smaller.merge(unreported).?).?);
    try std.testing.expectEqualDeep(partial, unreported.merge(smaller).?.merge(larger).?);
}

test "CUDA capability merges reject different compute capabilities" {
    const sm100: Capabilities = .init(.sm100, .{});
    const sm103: Capabilities = .init(.sm103, .{});
    try std.testing.expectEqual(null, sm100.merge(sm103));
    try std.testing.expectEqual(null, sm103.merge(sm100));
}

test "CUDA architecture parsing rejects missing and unrecognized architectures" {
    try std.testing.expectEqual(Capabilities.Compute.sm100, Capabilities.Compute.parse("10.0"));
    try std.testing.expectEqual(Capabilities.Compute.sm100, Capabilities.Compute.parse("10"));
    try std.testing.expectEqual(Capabilities.Compute.sm103, Capabilities.Compute.parse("sm_103"));
    try std.testing.expectEqual(Capabilities.Compute.sm120, Capabilities.Compute.parse("sm120"));
    for ([_][]const u8{ "", "unknown", "0", "sm0", "sm_0", "10.0.1", "10.10", "10.", "-1", "+10", "10_0", "6553.9", "99999", "13.0", "sm_999", "sm_100a" }) |text| {
        try std.testing.expectEqual(null, Capabilities.Compute.parse(text));
    }
}

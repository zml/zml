const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

arch: Arch,
limits: Limits,

/// Device launch bounds only. Registers and shared memory can further constrain a kernel.
pub fn supportsLaunchDimensions(self: Capabilities, dims: struct { grid: [3]i32, block: [3]i32 }) bool {
    var threads: i64 = 1;
    for (dims.grid, dims.block, 0..) |grid, block, i| {
        if (grid <= 0 or grid > self.limits.maxGridDimensions[i] or
            block <= 0 or block > self.limits.maxBlockDimensions[i]) return false;
        threads = std.math.mul(i64, threads, block) catch return false;
        if (threads > self.limits.maxThreadsPerBlock) return false;
    }
    return true;
}

pub fn maxWarpsPerSm(self: Capabilities) u32 {
    return self.limits.maxThreadsPerSm / self.arch.warpSize();
}

pub const SharedMemoryMode = enum {
    /// Default per-block limit (`limits.sharedMemoryPerBlock`), no opt-in required.
    default,
    /// Ordinary dynamic opt-in (`CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` or
    /// `CU_SHARED_MEMORY_MODE_ALLOW_NON_PORTABLE`), bounded by `limits.sharedMemoryPerBlockOptin`.
    optIn,
    /// Oversized shared memory (`CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE` or
    /// `CU_LAUNCH_ATTRIBUTE_SHARED_MEMORY_MODE` set to `ALLOW`/`PREFER_OVERSIZED_SHARED_MEMORY`;
    /// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` cannot enable it). Restricts L1 cache
    /// (8 KiB on SM107); returns null/0 when `limits.sharedMemoryPerBlockOversized == null`.
    oversized,
};

/// Shared memory capacity per SM in `mode`, or null when `.oversized` is unsupported.
pub fn sharedMemoryPerSm(self: Capabilities, mode: SharedMemoryMode) ?u32 {
    return switch (mode) {
        .default, .optIn => self.limits.sharedMemoryPerSm,
        .oversized => blk: {
            const oversized = self.limits.sharedMemoryPerBlockOversized orelse break :blk null;
            if (oversized <= @max(self.limits.sharedMemoryPerBlock, self.limits.sharedMemoryPerBlockOptin)) break :blk null;
            // CUDA exposes no separate per-SM oversized limit; the oversized SM
            // carveout holds at least one max-sized block plus its driver reservation
            // (e.g. 327 KiB + 1 KiB = 328 KiB out of 336 KiB unified L1/shared on SM107).
            const oversizedPerSm = std.mem.alignForward(
                u64,
                @as(u64, oversized) + self.limits.reservedSharedMemoryPerBlock,
                self.arch.sharedMemoryAllocationBytes(),
            );
            const sm = std.math.cast(u32, oversizedPerSm) orelse break :blk null;
            break :blk @max(self.limits.sharedMemoryPerSm, sm);
        },
    };
}

pub const TmemMode = enum { nonExclusive, exclusive };

/// Upper bound on resident blocks per SM from threads, shared memory and
/// registers. With TMEM, count only blocks that can hold their allocation
/// simultaneously. Cluster constraints can further reduce occupancy.
pub fn maxResidentBlocksPerSm(
    self: Capabilities,
    args: struct {
        threadsPerBlock: u32,
        sharedMemoryBytes: u32,
        sharedMemoryMode: SharedMemoryMode,
        registersPerThread: ?u32 = null,
        /// Exact operands for one tcgen05.alloc per block.
        tmem: ?struct { mode: TmemMode, columns: u32 } = null,
    },
) u32 {
    if (args.threadsPerBlock == 0 or args.threadsPerBlock > self.limits.maxThreadsPerBlock) return 0;
    const perSmLimit = self.sharedMemoryPerSm(args.sharedMemoryMode) orelse return 0;
    const perBlockLimit = switch (args.sharedMemoryMode) {
        .default => self.limits.sharedMemoryPerBlock,
        .optIn => self.limits.sharedMemoryPerBlockOptin,
        .oversized => self.limits.sharedMemoryPerBlockOversized orelse return 0,
    };
    if (args.sharedMemoryBytes > perBlockLimit) return 0;

    const warpSize = self.arch.warpSize();
    const warpsPerBlock = (@as(u64, args.threadsPerBlock) + warpSize - 1) / warpSize;
    var blocks: u32 = @intCast(@min(self.limits.maxBlocksPerSm, self.maxWarpsPerSm() / warpsPerBlock));

    // cuda_occupancy.h adds the reservation before rounding each block.
    const perBlockBytes = std.mem.alignForward(
        u64,
        @as(u64, args.sharedMemoryBytes) + self.limits.reservedSharedMemoryPerBlock,
        self.arch.sharedMemoryAllocationBytes(),
    );
    if (perBlockBytes > 0) {
        blocks = @intCast(@min(@as(u64, blocks), @as(u64, perSmLimit) / perBlockBytes));
    }

    if (args.registersPerThread) |regsPerThread| {
        if (regsPerThread > self.arch.registersPerThread()) return 0;
        if (regsPerThread > 0) {
            // SM75+ allocates registers per warp in registerAllocationPerWarp()
            // chunks and partitions the SM register file equally across
            // smSubpartitions() schedulers (cuda_occupancy.h).
            const regsPerWarp = std.mem.alignForward(
                u64,
                @as(u64, regsPerThread) * warpSize,
                self.arch.registerAllocationPerWarp(),
            );
            const regsPerBlock = std.math.mul(u64, warpsPerBlock, regsPerWarp) catch return 0;
            if (regsPerBlock > self.limits.registersPerBlock) return 0;
            const subpartitions = self.arch.smSubpartitions();
            const warpsPerSubpartition = (self.limits.registersPerSm / subpartitions) / regsPerWarp;
            const maxRegWarpsPerSm = warpsPerSubpartition * subpartitions;
            blocks = @min(blocks, @as(u32, @intCast(maxRegWarpsPerSm / warpsPerBlock)));
        }
    }

    if (args.tmem) |tmem| {
        // PTX ISA 9.7.18.7.1, Table 58. Invalid nCols operands are undefined.
        const maxColumns = self.arch.tmemMaxAllocationColumns(tmem.mode);
        if (tmem.columns == 0 or tmem.columns % 32 != 0 or tmem.columns > maxColumns) return 0;
        switch (tmem.mode) {
            .nonExclusive => {
                if (!std.math.isPowerOfTwo(tmem.columns)) return 0;
                blocks = @min(blocks, maxColumns / tmem.columns);
            },
            .exclusive => blocks = @min(blocks, 1),
        }
    }
    return blocks;
}

/// Device-visible capacities before accounting for a particular kernel's
/// resource usage. Registers are counted in 32-bit registers, memory in bytes.
pub const Limits = struct {
    /// Streaming multiprocessors available for sizing the launch grid.
    smCount: u32,
    /// Device-wide L2 cache size in bytes.
    l2CacheBytes: u32,
    maxThreadsPerBlock: u32,
    /// Per-axis block size limits (x, y, z), in threads.
    maxBlockDimensions: [3]u32,
    /// Per-axis grid size limits (x, y, z), in blocks.
    maxGridDimensions: [3]u32,
    maxThreadsPerSm: u32,
    maxBlocksPerSm: u32,
    registersPerSm: u32,
    registersPerBlock: u32,
    /// Shared memory per block without opt-in.
    sharedMemoryPerBlock: u32,
    /// Combined static and dynamic shared memory per block with ordinary opt-in.
    sharedMemoryPerBlockOptin: u32,
    /// Maximum shared memory per block in oversized mode
    /// (`CU_SHARED_MEMORY_MODE_{ALLOW,PREFER}_OVERSIZED_SHARED_MEMORY`), or null
    /// when hardware/driver does not support oversized shared memory beyond
    /// `sharedMemoryPerBlockOptin`.
    sharedMemoryPerBlockOversized: ?u32,
    /// Additional shared memory the driver reserves for each resident block.
    reservedSharedMemoryPerBlock: u32,
    /// Maximum ordinary shared memory per SM, excluding oversized mode.
    sharedMemoryPerSm: u32,
    /// The cooperative grid must still fit concurrently.
    cooperativeLaunch: bool,
    /// Thread block clusters and distributed shared memory. The maximum
    /// cluster size depends on the kernel and the partition.
    clusterLaunch: bool,
    /// Access to memory through tensor map descriptors.
    tensorMapAccess: bool,
};

pub const Generation = enum {
    turing,
    ampere,
    ada,
    hopper,
    blackwell,
    rubin,
};

/// The tensor* flags describe input types with documented Tensor Core acceleration
/// (CUDA 13.5 Programming Guide, Table 36). Use the MMA flags to select instructions.
pub const Feature = enum {
    /// Asynchronous global-to-shared copies (cp.async).
    asyncCopy,
    /// Split arrive/wait barriers (mbarrier).
    splitBarrier,
    /// Warp reductions (redux.sync).
    warpReduce,
    /// Cancellation of pending clusters to take over their work.
    clusterLaunchControl,
    /// Expect ptxas to fuse DPX add-max and three-way max into VIADDMNMX and VIMNMX3.
    /// DPX intrinsics remain usable when they expand to multiple instructions.
    nativeDpx,
    tensorFp16,
    tensorBf16,
    tensorTf32,
    tensorFp64,
    tensorFp8,
    tensorFp6,
    tensorFp4,
    /// For INT8 instruction availability, see warpMmaInt8 and tcgen05Int8.
    tensorInt8,
    tensorInt4,
    /// Warp-level mma.sync with INT8 inputs and INT32 accumulation.
    warpMmaInt8,
    /// Structured-sparse MMA.
    sparseMma,
    /// MMA with block-scaled operands.
    blockScaledMma,
    /// Warp-level block-scaled MMA (mma.sync ... kind::mxf4nvf4.block_scale).
    warpBlockScaledMma,
    /// Hopper asynchronous warpgroup MMA (128 threads).
    wgmma,
    /// Tensor-memory MMA, except the INT8 kind.
    tcgen05,
    /// tcgen05.mma with kind::i8.
    tcgen05Int8,
    /// Tensor-memory load with per-lane reduction (tcgen05.ld.red).
    tcgen05LoadReduce,
    /// Programmatic dependent grid launch (griddepcontrol).
    programmaticDependentLaunch,
};

/// Features are not monotonic in the numeric value: use supports() rather than
/// comparing compute capabilities.
/// https://developer.nvidia.com/cuda/gpus
// Keep in sync with the bundled ptxas. The a/f suffixes select compiler feature
// sets and are excluded from the device list. After a CUDA build, run
//   bazel-bin/external/*libzml_cuda_linux_*/sandbox/bin/ptxas --list-arch
pub const Arch = enum(u16) {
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

    pub fn major(self: Arch) u8 {
        return @intCast(@backingInt(self) / 10);
    }

    pub fn minor(self: Arch) u8 {
        return @intCast(@backingInt(self) % 10);
    }

    pub fn generation(self: Arch) Generation {
        return switch (self) {
            .sm75 => .turing,
            .sm80, .sm86, .sm87, .sm88 => .ampere,
            .sm89 => .ada,
            .sm90 => .hopper,
            .sm100, .sm103, .sm110, .sm120, .sm121 => .blackwell,
            .sm107 => .rubin,
        };
    }

    /// Some instructions require a family-specific (f)
    /// or architecture-specific (a) compiler target, e.g. wgmma requires sm_90a.
    /// https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/compute-capabilities.html
    /// https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-module-directives-target
    pub fn supports(self: Arch, feature: Feature) bool {
        return switch (feature) {
            .tensorFp16, .warpMmaInt8 => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            },
            .tensorInt8 => switch (self) {
                // ptxas 13.5.37 emits IMMA.16832.S8.S8 on SM107, but Table 36
                // leaves INT8 acceleration unspecified for this target.
                .sm107 => false,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm110, .sm120, .sm121 => true,
            },
            .tensorInt4 => switch (self) {
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89 => true,
                .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => false,
            },
            .asyncCopy, .splitBarrier, .warpReduce, .tensorBf16, .tensorTf32, .sparseMma => switch (self) {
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
            .nativeDpx => switch (self) {
                .sm90, .sm100, .sm103 => true,
                // Table 32 groups all SM10.x together. On SM107, ptxas 13.5.37
                // emits separate add/max and max/max operations for s32 and s16x2.
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm107, .sm110, .sm120, .sm121 => false,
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
            .warpBlockScaledMma => switch (self) {
                .sm120, .sm121 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110 => false,
            },
            .tcgen05 => switch (self) {
                .sm100, .sm103, .sm107, .sm110 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm120, .sm121 => false,
            },
            .tcgen05Int8 => switch (self) {
                .sm100, .sm110 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm103, .sm107, .sm120, .sm121 => false,
            },
            .tcgen05LoadReduce => switch (self) {
                .sm103, .sm107, .sm110 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm120, .sm121 => false,
            },
            .programmaticDependentLaunch => switch (self) {
                .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
                .sm75, .sm80, .sm86, .sm87, .sm88, .sm89 => false,
            },
        };
    }

    /// Maximum tensor memory columns allocatable per CTA; 0 without TMEM.
    pub fn tmemMaxAllocationColumns(self: Arch, mode: TmemMode) u32 {
        return switch (self) {
            .sm100, .sm103, .sm110 => 512,
            .sm107 => if (mode == .exclusive) 576 else 512,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm120, .sm121 => 0,
        };
    }

    // CUDA 13.5 hardware specifications, cuda_occupancy.h and the bank/sector geometry
    // in the CUDA Best Practices Guide. These are invariant across device partitions.
    // https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
    // https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#memory-optimizations
    pub fn warpSize(_: Arch) u32 {
        return 32;
    }

    pub fn warpSchedulersPerSm(_: Arch) u32 {
        return 4;
    }

    /// Register allocation and warp residency are per SM sub-partition.
    pub fn smSubpartitions(_: Arch) u32 {
        return 4;
    }

    pub fn registerAllocationPerWarp(_: Arch) u32 {
        return 256;
    }

    pub fn registersPerThread(_: Arch) u32 {
        return 255;
    }

    /// Shared memory allocation granularity per block.
    pub fn sharedMemoryAllocationBytes(self: Arch) u32 {
        return switch (self) {
            .sm75 => 256,
            .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => 128,
        };
    }

    pub fn unifiedL1SharedBytes(self: Arch) u32 {
        return switch (self) {
            .sm75 => 96 * KiB,
            .sm80, .sm87 => 192 * KiB,
            .sm86, .sm88, .sm89, .sm120, .sm121 => 128 * KiB,
            .sm90, .sm100, .sm103, .sm110 => 256 * KiB,
            .sm107 => 336 * KiB,
        };
    }

    pub fn sharedMemoryBanks(_: Arch) u32 {
        return 32;
    }

    pub fn sharedMemoryBankBytes(_: Arch) u32 {
        return 4;
    }

    pub fn globalMemorySectorBytes(_: Arch) u32 {
        return 32;
    }
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

test "CUDA launch dimensions enforce per-axis, total thread and overflow bounds" {
    var caps: Capabilities = .{
        .arch = .sm90,
        .limits = std.mem.zeroes(Limits),
    };
    caps.limits.maxGridDimensions = .{ 2147483647, 65535, 65535 };
    caps.limits.maxBlockDimensions = .{ 1024, 1024, 64 };
    caps.limits.maxThreadsPerBlock = 1024;
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ 2147483647, 65535, 65535 }, .block = .{ 1024, 1, 1 } }));
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ 16, 16, 4 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 65536, 1 }, .block = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 65 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ 32, 32, 2 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 0, 1, 1 }, .block = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ -1, 1, 1 } }));

    // Multiplying three large block axes must not overflow i64.
    caps.limits.maxBlockDimensions = .{ std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32) };
    caps.limits.maxThreadsPerBlock = std.math.maxInt(u32);
    try std.testing.expect(!caps.supportsLaunchDimensions(.{
        .grid = .{ 1, 1, 1 },
        .block = .{ std.math.maxInt(i32), std.math.maxInt(i32), std.math.maxInt(i32) },
    }));
}

test "CUDA resident block bounds respect warps, reservations and shared memory modes" {
    var zeroed: Capabilities = .{
        .arch = .sm120,
        .limits = std.mem.zeroes(Limits),
    };
    try std.testing.expectEqual(@as(u32, 0), zeroed.maxWarpsPerSm());
    try std.testing.expectEqual(@as(u32, 0), zeroed.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 0,
        .sharedMemoryMode = .default,
    }));

    var sm120 = zeroed;
    sm120.limits.maxThreadsPerBlock = 1024;
    sm120.limits.maxThreadsPerSm = 1536;
    sm120.limits.maxBlocksPerSm = 24;
    sm120.limits.sharedMemoryPerBlock = 48 * KiB;
    sm120.limits.sharedMemoryPerBlockOptin = 99 * KiB;
    sm120.limits.reservedSharedMemoryPerBlock = KiB;
    sm120.limits.sharedMemoryPerSm = 100 * KiB;

    // 128 threads = 4 warps -> 48/4 = 12 warp-limited, 100 KiB / (8 KiB + 1 KiB) = 11 SMEM-limited.
    try std.testing.expectEqual(@as(u32, 11), sm120.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 8 * KiB,
        .sharedMemoryMode = .default,
    }));
    // Default mode rejects allocations above sharedMemoryPerBlock; optIn accepts up to opt-in limit.
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 64 * KiB,
        .sharedMemoryMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 1), sm120.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 64 * KiB,
        .sharedMemoryMode = .optIn,
    }));
    // Alignment rounding after reservation: (7 KiB + 1 KiB) fits 2 blocks in 16 KiB, 7 KiB + 1 byte does not.
    sm120.limits.sharedMemoryPerSm = 16 * KiB;
    try std.testing.expectEqual(@as(u32, 2), sm120.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 7 * KiB,
        .sharedMemoryMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 1), sm120.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 7 * KiB + 1,
        .sharedMemoryMode = .default,
    }));
    // SM75 with zero reservation and zero user shared memory is bounded by warps and maxBlocksPerSm.
    var sm75 = zeroed;
    sm75.arch = .sm75;
    sm75.limits.maxThreadsPerBlock = 1024;
    sm75.limits.maxThreadsPerSm = 1024;
    sm75.limits.maxBlocksPerSm = 16;
    sm75.limits.sharedMemoryPerBlock = 48 * KiB;
    sm75.limits.sharedMemoryPerBlockOptin = 64 * KiB;
    sm75.limits.sharedMemoryPerSm = 64 * KiB;
    try std.testing.expectEqual(@as(u32, 16), sm75.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 32,
        .sharedMemoryBytes = 0,
        .sharedMemoryMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 8), sm75.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 4 * KiB,
        .sharedMemoryMode = .default,
    }));
    // Non-multiple-of-32 threads round up to whole warps (33 threads = 2 warps -> 32/2 = 16, 65 threads = 3 warps -> 32/3 = 10).
    try std.testing.expectEqual(@as(u32, 10), sm75.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 65,
        .sharedMemoryBytes = 0,
        .sharedMemoryMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm75.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 0,
        .sharedMemoryBytes = 0,
        .sharedMemoryMode = .default,
    }));

    // Register sub-partition allocation and TMEM column occupancy on SM100.
    var sm100 = sm120;
    sm100.arch = .sm100;
    sm100.limits.maxThreadsPerSm = 2048;
    sm100.limits.maxBlocksPerSm = 32;
    sm100.limits.registersPerSm = 65536;
    sm100.limits.registersPerBlock = 65536;
    sm100.limits.sharedMemoryPerSm = 228 * KiB;
    sm100.limits.sharedMemoryPerBlockOptin = 227 * KiB;
    // 64 regs/thread -> 2048 regs/warp -> 16384/2048 = 8 warps/subpartition -> 32 warps/SM.
    // At 256 threads (8 warps/block), registers limit residency to 4 blocks/SM.
    try std.testing.expectEqual(@as(u32, 4), sm100.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 256,
        .sharedMemoryBytes = 0,
        .sharedMemoryMode = .default,
        .registersPerThread = 64,
    }));
    // Exceeding the 255 regs/thread architectural ceiling yields 0 resident blocks.
    try std.testing.expectEqual(@as(u32, 0), sm100.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 0,
        .sharedMemoryMode = .default,
        .registersPerThread = 256,
    }));
    for ([_]struct { arch: Arch, mode: TmemMode, columns: u32, blocks: u32 }{
        .{ .arch = .sm100, .mode = .nonExclusive, .columns = 0, .blocks = 0 },
        .{ .arch = .sm100, .mode = .nonExclusive, .columns = 16, .blocks = 0 },
        .{ .arch = .sm100, .mode = .nonExclusive, .columns = 32, .blocks = 16 },
        .{ .arch = .sm100, .mode = .nonExclusive, .columns = 192, .blocks = 0 },
        .{ .arch = .sm100, .mode = .nonExclusive, .columns = 256, .blocks = 2 },
        .{ .arch = .sm100, .mode = .nonExclusive, .columns = 512, .blocks = 1 },
        .{ .arch = .sm100, .mode = .exclusive, .columns = 192, .blocks = 1 },
        .{ .arch = .sm100, .mode = .exclusive, .columns = 544, .blocks = 0 },
        .{ .arch = .sm107, .mode = .nonExclusive, .columns = 576, .blocks = 0 },
        .{ .arch = .sm107, .mode = .exclusive, .columns = 192, .blocks = 1 },
        .{ .arch = .sm107, .mode = .exclusive, .columns = 575, .blocks = 0 },
        .{ .arch = .sm107, .mode = .exclusive, .columns = 576, .blocks = 1 },
        .{ .arch = .sm107, .mode = .exclusive, .columns = 608, .blocks = 0 },
        .{ .arch = .sm120, .mode = .nonExclusive, .columns = 32, .blocks = 0 },
        .{ .arch = .sm120, .mode = .exclusive, .columns = 32, .blocks = 0 },
    }) |case| {
        const caps: Capabilities = .{ .arch = case.arch, .limits = sm100.limits };
        try std.testing.expectEqual(case.blocks, caps.maxResidentBlocksPerSm(.{
            .threadsPerBlock = 128,
            .sharedMemoryBytes = 0,
            .sharedMemoryMode = .default,
            .tmem = .{ .mode = case.mode, .columns = case.columns },
        }));
    }
    // Oversized shared memory mode: unsupported on SM120, 327 KiB/block (328 KiB/SM) on SM107.
    try std.testing.expectEqual(@as(?u32, null), sm120.sharedMemoryPerSm(.oversized));
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 0,
        .sharedMemoryMode = .oversized,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 64 * KiB,
        .sharedMemoryMode = .oversized,
    }));
    // Invalid synthetic oversized limits (0, <= opt-in, or overflowing alignment) fail closed.
    for ([_]u32{ 0, 99 * KiB, std.math.maxInt(u32) }) |badOversized| {
        var invalid = sm120;
        invalid.limits.sharedMemoryPerBlockOversized = badOversized;
        try std.testing.expectEqual(@as(?u32, null), invalid.sharedMemoryPerSm(.oversized));
        try std.testing.expectEqual(@as(u32, 0), invalid.maxResidentBlocksPerSm(.{
            .threadsPerBlock = 128,
            .sharedMemoryBytes = 0,
            .sharedMemoryMode = .oversized,
        }));
    }

    var sm107 = sm100;
    sm107.arch = .sm107;
    sm107.limits.maxThreadsPerSm = 1024;
    sm107.limits.maxBlocksPerSm = 16;
    sm107.limits.sharedMemoryPerBlockOversized = 327 * KiB;
    try std.testing.expectEqual(@as(?u32, 228 * KiB), sm107.sharedMemoryPerSm(.optIn));
    try std.testing.expectEqual(@as(?u32, 328 * KiB), sm107.sharedMemoryPerSm(.oversized));
    // Exact 2-CTA boundary in 328 KiB oversized pool: 2 * (163 KiB + 1 KiB) = 328 KiB; +1 byte aligns to 164 KiB + 128 B -> 1 CTA.
    try std.testing.expectEqual(@as(u32, 1), sm107.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 163 * KiB,
        .sharedMemoryMode = .optIn,
    }));
    try std.testing.expectEqual(@as(u32, 2), sm107.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 163 * KiB,
        .sharedMemoryMode = .oversized,
    }));
    try std.testing.expectEqual(@as(u32, 1), sm107.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 163 * KiB + 1,
        .sharedMemoryMode = .oversized,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm107.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 227 * KiB + 1,
        .sharedMemoryMode = .optIn,
    }));
    try std.testing.expectEqual(@as(u32, 1), sm107.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 227 * KiB + 1,
        .sharedMemoryMode = .oversized,
    }));
    try std.testing.expectEqual(@as(u32, 1), sm107.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 327 * KiB,
        .sharedMemoryMode = .oversized,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm107.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 327 * KiB + 1,
        .sharedMemoryMode = .oversized,
    }));
    // Zero driver reservation in synthetic oversized mode aligns oversized size directly.
    var sm107NoReserved = sm107;
    sm107NoReserved.limits.reservedSharedMemoryPerBlock = 0;
    try std.testing.expectEqual(@as(?u32, 327 * KiB), sm107NoReserved.sharedMemoryPerSm(.oversized));
    try std.testing.expectEqual(@as(u32, 1), sm107NoReserved.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 327 * KiB,
        .sharedMemoryMode = .oversized,
    }));
}

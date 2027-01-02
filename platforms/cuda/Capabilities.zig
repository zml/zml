//! Hardware capabilities and launch limits for CUDA kernels running under
//! ZML's XLA plugin (`libzml_cuda.so`).
//!
//! Plugin semantics shaping this API:
//! - XLA automatically opts dynamic shared memory in up to
//!   `max_shared_memory_per_block` (oversized shared-memory mode is not wired),
//!   while static `.shared` allocations stay capped at `max_static_shared_memory_per_block`.
//! - XLA enables non-portable clusters (> 8 CTAs) on launch (CuTe), while XLA's
//!   Triton pipeline still caps `num_ctas` at 8.

const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

arch: Arch,
/// Streaming multiprocessors available for sizing the launch grid.
sm_count: u32,
/// Device-wide L2 cache size in bytes.
l2_cache_bytes: u32,
max_threads_per_block: u32,
/// Per-axis block size limits (x, y, z), in threads.
max_block_dimensions: [3]u32,
/// Per-axis grid size limits (x, y, z), in blocks.
max_grid_dimensions: [3]u32,
max_threads_per_sm: u32,
max_blocks_per_sm: u32,
/// 32-bit registers per SM.
registers_per_sm: u32,
/// 32-bit registers per block.
registers_per_block: u32,
/// Net static `.shared` memory limit per block (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK`).
/// PTX/CUDA enforces this ceiling for static allocations (e.g. CuTe `allocSmem`)
/// even when XLA opts dynamic shared memory in; larger allocations must use
/// dynamic shared memory.
max_static_shared_memory_per_block: u32,
/// Net maximum combined (static + dynamic) shared memory per block usable under
/// XLA (`CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN`), excluding
/// `reserved_shared_memory_per_block`. XLA's CUDA launcher raises
/// `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` automatically and emitters
/// reject kernels above this limit (oversized mode is not wired in XLA).
max_shared_memory_per_block: u32,
/// Additional shared memory the driver reserves for each resident block.
reserved_shared_memory_per_block: u32,
/// Gross shared memory pool per SM. Each resident block consumes
/// `alignForward(smem + reserved_shared_memory_per_block, sharedMemoryAllocationBytes())`
/// from this pool; use `maxSharedMemoryPerBlockForResidency` to size per-block
/// shared memory for a target block residency.
shared_memory_per_sm: u32,
/// Device/runtime support for cooperative grid launches (`CU_LAUNCH_ATTRIBUTE_COOPERATIVE`).
/// The cooperative grid must fit concurrently on the device; `sm_count *
/// maxResidentBlocksPerSm(...)` is only an upper bound, not a deadlock-free guarantee.
cooperative_launch: bool,
/// Thread block clusters and distributed shared memory. XLA's CUDA launcher
/// automatically enables `CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED`
/// for clusters > 8 CTAs (CuTe), while XLA's Triton compiler caps `num_ctas`
/// at 8; the maximum cluster size still depends on the kernel and partition.
cluster_launch: bool,
/// Hopper+ Tensor Memory Accelerator (TMA) support (`cuTensorMapEncodeTiled`,
/// `cp.async.bulk.tensor`).
tensor_map_access: bool,

// CUDA 13.5 hardware specifications, cuda_occupancy.h and the bank/sector geometry
// in the CUDA Best Practices Guide. These are invariant across device partitions.
// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html
// https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#memory-optimizations
pub const warp_size: u32 = 32;
pub const warp_schedulers_per_sm: u32 = 4;
/// Register allocation and warp residency are per SM sub-partition.
pub const sm_subpartitions: u32 = 4;
/// Register allocation granularity per warp, in 32-bit registers.
pub const register_allocation_per_warp: u32 = 256;
/// Maximum 32-bit registers addressable by a single thread.
pub const max_registers_per_thread: u32 = 255;
pub const shared_memory_banks: u32 = 32;
pub const shared_memory_bank_bytes: u32 = 4;
pub const global_memory_sector_bytes: u32 = 32;

/// Device launch bounds only. Registers and shared memory can further constrain a kernel.
/// Accepts `[3]i32` to match kernel `CallOpts` and reject non-positive extents cleanly.
pub fn supportsLaunchDimensions(self: Capabilities, dims: struct { grid: [3]i32, block: [3]i32 }) bool {
    var threads: i64 = 1;
    for (dims.grid, dims.block, 0..) |grid, block, i| {
        if (grid <= 0 or grid > self.max_grid_dimensions[i] or
            block <= 0 or block > self.max_block_dimensions[i]) return false;
        threads = std.math.mul(i64, threads, block) catch return false;
        if (threads > self.max_threads_per_block) return false;
    }
    return true;
}

pub fn maxWarpsPerSm(self: Capabilities) u32 {
    return self.max_threads_per_sm / warp_size;
}

/// Some instructions require a family-specific (f)
/// or architecture-specific (a) compiler target, e.g. wgmma requires sm_90a.
/// https://docs.nvidia.com/cuda/archive/13.5.0/cuda-programming-guide/05-appendices/compute-capabilities.html
/// https://docs.nvidia.com/cuda/parallel-thread-execution/#ptx-module-directives-target
pub fn supports(self: Capabilities, feature: Feature) bool {
    return switch (feature) {
        .tensor_fp16, .warp_mma_int8 => switch (self.arch) {
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
        },
        .tensor_int8 => switch (self.arch) {
            // ptxas 13.5.37 emits IMMA.16832.S8.S8 on SM107, but Table 36
            // leaves INT8 acceleration unspecified for this target.
            .sm107 => false,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm110, .sm120, .sm121 => true,
        },
        .tensor_int4 => switch (self.arch) {
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89 => true,
            .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => false,
        },
        .async_copy, .split_barrier, .warp_reduce, .tensor_bf16, .tensor_tf32, .sparse_mma => switch (self.arch) {
            .sm75 => false,
            .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
        },
        .tensor_fp64 => switch (self.arch) {
            .sm80, .sm90, .sm100, .sm107 => true,
            .sm75, .sm86, .sm87, .sm88, .sm89, .sm103, .sm110, .sm120, .sm121 => false,
        },
        .tensor_fp8 => switch (self.arch) {
            .sm75, .sm80, .sm86, .sm87, .sm88 => false,
            .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
        },
        .native_dpx => switch (self.arch) {
            .sm90, .sm100, .sm103 => true,
            // Table 32 groups all SM10.x together. On SM107, ptxas 13.5.37
            // emits separate add/max and max/max operations for s32 and s16x2.
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm107, .sm110, .sm120, .sm121 => false,
        },
        .wgmma => switch (self.arch) {
            .sm90 => true,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => false,
        },
        .cluster_launch_control => switch (self.arch) {
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90 => false,
            .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
        },
        .tensor_fp6, .tensor_fp4, .block_scaled_mma => switch (self.arch) {
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90 => false,
            .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
        },
        .warp_block_scaled_mma => switch (self.arch) {
            .sm120, .sm121 => true,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110 => false,
        },
        .tcgen05 => switch (self.arch) {
            .sm100, .sm103, .sm107, .sm110 => true,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm120, .sm121 => false,
        },
        .tcgen05_int8 => switch (self.arch) {
            .sm100, .sm110 => true,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm103, .sm107, .sm120, .sm121 => false,
        },
        .tcgen05_load_reduce => switch (self.arch) {
            .sm103, .sm107, .sm110 => true,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm120, .sm121 => false,
        },
        .programmatic_dependent_launch => switch (self.arch) {
            .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => true,
            .sm75, .sm80, .sm86, .sm87, .sm88, .sm89 => false,
        },
    };
}

/// Maximum tensor memory columns allocatable per CTA; 0 without TMEM.
pub fn tmemMaxAllocationColumns(self: Capabilities, mode: TmemMode) u32 {
    return switch (self.arch) {
        .sm100, .sm103, .sm110 => 512,
        .sm107 => if (mode == .exclusive) 576 else 512,
        .sm75, .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm120, .sm121 => 0,
    };
}

/// Shared memory allocation granularity per block, in bytes.
pub fn sharedMemoryAllocationBytes(self: Capabilities) u32 {
    return switch (self.arch) {
        .sm75 => 256,
        .sm80, .sm86, .sm87, .sm88, .sm89, .sm90, .sm100, .sm103, .sm107, .sm110, .sm120, .sm121 => 128,
    };
}

/// Total unified L1 cache + shared memory SRAM per SM before the mandatory L1
/// carveout (the remainder is exposed in `shared_memory_per_sm`). Not a
/// shared-memory budget: larger shared-memory allocations shrink remaining L1.
pub fn unifiedL1SharedBytes(self: Capabilities) u32 {
    return switch (self.arch) {
        .sm75 => 96 * KiB,
        .sm80, .sm87 => 192 * KiB,
        .sm86, .sm88, .sm89, .sm120, .sm121 => 128 * KiB,
        .sm90, .sm100, .sm103, .sm110 => 256 * KiB,
        .sm107 => 336 * KiB,
    };
}

/// Largest net shared memory per block (static + dynamic, in bytes) that still
/// allows `blocks_per_sm` resident blocks per SM, accounting for
/// `reserved_shared_memory_per_block`, `sharedMemoryAllocationBytes()`,
/// and `max_shared_memory_per_block`. Returns 0 if `blocks_per_sm` cannot fit.
pub fn maxSharedMemoryPerBlockForResidency(self: Capabilities, blocks_per_sm: u32) u32 {
    if (blocks_per_sm == 0 or blocks_per_sm > self.max_blocks_per_sm) return 0;
    const gross_per_block = std.mem.alignBackward(
        u32,
        self.shared_memory_per_sm / blocks_per_sm,
        self.sharedMemoryAllocationBytes(),
    );
    if (gross_per_block <= self.reserved_shared_memory_per_block) return 0;
    return @min(self.max_shared_memory_per_block, gross_per_block - self.reserved_shared_memory_per_block);
}

pub const TmemMode = enum { non_exclusive, exclusive };

/// Upper bound on resident blocks per SM from threads, shared memory,
/// registers, and optional TMEM.
///
/// Active L1/SMEM carveouts, spills, and clusters can reduce actual residency,
/// and ZML wrappers do not expose `cudaFuncAttributes` (inspect compiled
/// registers via `Compiler.Options.xla_dump_to`). Do not assume all
/// `sm_count * result` blocks can co-reside for persistent/cooperative grids.
pub fn maxResidentBlocksPerSm(
    self: Capabilities,
    args: struct {
        threads_per_block: u32,
        /// Dynamic shared memory per block, in bytes. Summed with
        /// `static_shared_memory_bytes` against `max_shared_memory_per_block`.
        dynamic_shared_memory_bytes: ?u32 = null,
        /// Static `.shared` allocation per block (e.g. CuTe `allocSmem`), in
        /// bytes. Bounded by `max_static_shared_memory_per_block`.
        static_shared_memory_bytes: ?u32 = null,
        registers_per_thread: ?u32 = null,
        /// Exact operands for one tcgen05.alloc per block.
        tmem: ?struct { mode: TmemMode, columns: u32 } = null,
    },
) u32 {
    if (args.threads_per_block == 0 or args.threads_per_block > self.max_threads_per_block) return 0;
    const dynamic_bytes: u64 = args.dynamic_shared_memory_bytes orelse 0;
    const static_bytes: u64 = args.static_shared_memory_bytes orelse 0;
    if (static_bytes > self.max_static_shared_memory_per_block) return 0;
    const total_shared_bytes = dynamic_bytes + static_bytes;
    if (total_shared_bytes > self.max_shared_memory_per_block) return 0;

    const warps_per_block = (@as(u64, args.threads_per_block) + warp_size - 1) / warp_size;
    var blocks: u32 = @intCast(@min(self.max_blocks_per_sm, self.maxWarpsPerSm() / warps_per_block));

    // cuda_occupancy.h adds the reservation before rounding each block.
    const per_block_bytes = std.mem.alignForward(
        u64,
        total_shared_bytes + self.reserved_shared_memory_per_block,
        self.sharedMemoryAllocationBytes(),
    );
    if (per_block_bytes > 0) {
        blocks = @intCast(@min(@as(u64, blocks), @as(u64, self.shared_memory_per_sm) / per_block_bytes));
    }

    if (args.registers_per_thread) |regs_per_thread| {
        if (regs_per_thread > max_registers_per_thread) return 0;
        if (regs_per_thread > 0) {
            // SM75+ allocates registers per warp in register_allocation_per_warp
            // chunks and partitions the SM register file equally across
            // sm_subpartitions schedulers (cuda_occupancy.h).
            const regs_per_warp = std.mem.alignForward(
                u64,
                @as(u64, regs_per_thread) * warp_size,
                register_allocation_per_warp,
            );
            const regs_per_block = std.math.mul(u64, warps_per_block, regs_per_warp) catch return 0;
            if (regs_per_block > self.registers_per_block) return 0;
            const warps_per_subpartition = (self.registers_per_sm / sm_subpartitions) / regs_per_warp;
            const max_reg_warps_per_sm = warps_per_subpartition * sm_subpartitions;
            blocks = @min(blocks, @as(u32, @intCast(max_reg_warps_per_sm / warps_per_block)));
        }
    }

    if (args.tmem) |tmem| {
        // PTX ISA 9.7.18.7.1, Table 58. Invalid nCols operands are undefined.
        const max_columns = self.tmemMaxAllocationColumns(tmem.mode);
        if (tmem.columns == 0 or tmem.columns % 32 != 0 or tmem.columns > max_columns) return 0;
        switch (tmem.mode) {
            .non_exclusive => {
                if (!std.math.isPowerOfTwo(tmem.columns)) return 0;
                blocks = @min(blocks, max_columns / tmem.columns);
            },
            .exclusive => blocks = @min(blocks, 1),
        }
    }
    return blocks;
}

pub const Generation = enum {
    turing,
    ampere,
    ada,
    hopper,
    blackwell,
    rubin,
};

/// Hardware/PTX capabilities (not backend lowering support). The `tensor_*` flags
/// describe input types with documented Tensor Core acceleration (CUDA 13.5
/// Programming Guide, Table 36); pair them with an MMA flag to select instructions.
pub const Feature = enum {
    /// Asynchronous global-to-shared copies (cp.async).
    async_copy,
    /// Split arrive/wait barriers (mbarrier).
    split_barrier,
    /// Warp reductions (redux.sync).
    warp_reduce,
    /// Cancellation of pending clusters to take over their work.
    cluster_launch_control,
    /// Expect ptxas to fuse DPX add-max and three-way max into VIADDMNMX and VIMNMX3.
    /// DPX intrinsics remain usable when they expand to multiple instructions.
    native_dpx,
    tensor_fp16,
    tensor_bf16,
    tensor_tf32,
    tensor_fp64,
    tensor_fp8,
    tensor_fp6,
    tensor_fp4,
    /// For INT8 instruction availability, see warp_mma_int8 and tcgen05_int8.
    tensor_int8,
    tensor_int4,
    /// Warp-level mma.sync with INT8 inputs and INT32 accumulation.
    warp_mma_int8,
    /// Structured-sparse MMA.
    sparse_mma,
    /// MMA with block-scaled operands.
    block_scaled_mma,
    /// Warp-level block-scaled MMA (mma.sync ... kind::mxf4nvf4.block_scale).
    warp_block_scaled_mma,
    /// Hopper asynchronous warpgroup MMA (128 threads).
    wgmma,
    /// Tensor-memory MMA, except the INT8 kind.
    tcgen05,
    /// tcgen05.mma with kind::i8.
    tcgen05_int8,
    /// Tensor-memory load with per-lane reduction (tcgen05.ld.red).
    tcgen05_load_reduce,
    /// Programmatic dependent grid launch (griddepcontrol).
    programmatic_dependent_launch,
};

/// Features are not monotonic in the numeric value: use `Capabilities.supports()`
/// rather than comparing compute capabilities.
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
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

fn testCaps(arch: Arch) Capabilities {
    return .{
        .arch = arch,
        .sm_count = 0,
        .l2_cache_bytes = 0,
        .max_threads_per_block = 0,
        .max_block_dimensions = .{ 0, 0, 0 },
        .max_grid_dimensions = .{ 0, 0, 0 },
        .max_threads_per_sm = 0,
        .max_blocks_per_sm = 0,
        .registers_per_sm = 0,
        .registers_per_block = 0,
        .max_static_shared_memory_per_block = 0,
        .max_shared_memory_per_block = 0,
        .reserved_shared_memory_per_block = 0,
        .shared_memory_per_sm = 0,
        .cooperative_launch = false,
        .cluster_launch = false,
        .tensor_map_access = false,
    };
}

test "CUDA launch dimensions enforce per-axis, total thread and overflow bounds" {
    var caps = testCaps(.sm90);
    caps.max_grid_dimensions = .{ 2147483647, 65535, 65535 };
    caps.max_block_dimensions = .{ 1024, 1024, 64 };
    caps.max_threads_per_block = 1024;
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ 2147483647, 65535, 65535 }, .block = .{ 1024, 1, 1 } }));
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ 16, 16, 4 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 65536, 1 }, .block = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ 1, 1, 65 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ 32, 32, 2 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 0, 1, 1 }, .block = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .block = .{ -1, 1, 1 } }));

    // Multiplying three large block axes must not overflow i64.
    caps.max_block_dimensions = .{ std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32) };
    caps.max_threads_per_block = std.math.maxInt(u32);
    try std.testing.expect(!caps.supportsLaunchDimensions(.{
        .grid = .{ 1, 1, 1 },
        .block = .{ std.math.maxInt(i32), std.math.maxInt(i32), std.math.maxInt(i32) },
    }));
}

test "CUDA resident block bounds respect warps, registers, TMEM and shared memory" {
    var sm120 = testCaps(.sm120);
    sm120.max_threads_per_block = 1024;
    sm120.max_threads_per_sm = 1536;
    sm120.max_blocks_per_sm = 24;
    sm120.max_static_shared_memory_per_block = 48 * KiB;
    sm120.max_shared_memory_per_block = 99 * KiB;
    sm120.reserved_shared_memory_per_block = KiB;
    sm120.shared_memory_per_sm = 100 * KiB;

    // Non-multiple-of-32 threads round up to whole warps (65 threads = 3 warps -> 48/3 = 16, not 1536/65 = 23).
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{ .threads_per_block = 0 }));
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{ .threads_per_block = 1025 }));
    try std.testing.expectEqual(@as(u32, 16), sm120.maxResidentBlocksPerSm(.{ .threads_per_block = 65 }));
    // Dynamic and static SMEM sum against max_shared_memory_per_block, while static is also capped at max_static_shared_memory_per_block.
    try std.testing.expectEqual(@as(u32, 1), sm120.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .dynamic_shared_memory_bytes = 99 * KiB,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .dynamic_shared_memory_bytes = 99 * KiB + 1,
    }));
    try std.testing.expectEqual(@as(u32, 1), sm120.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .dynamic_shared_memory_bytes = 51 * KiB,
        .static_shared_memory_bytes = 48 * KiB,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .dynamic_shared_memory_bytes = 51 * KiB + 1,
        .static_shared_memory_bytes = 48 * KiB,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm120.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .static_shared_memory_bytes = 48 * KiB + 1,
    }));
    // Alignment rounding after reservation: (7 KiB + 1 KiB) fits 2 blocks in 16 KiB, 7 KiB + 1 byte does not.
    sm120.shared_memory_per_sm = 16 * KiB;
    try std.testing.expectEqual(@as(u32, 2), sm120.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .dynamic_shared_memory_bytes = 7 * KiB,
    }));
    try std.testing.expectEqual(@as(u32, 1), sm120.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .dynamic_shared_memory_bytes = 7 * KiB + 1,
    }));
    // SM75 with 0 reservation and 0 SMEM hits per_block_bytes == 0 without dividing by zero.
    var sm75 = sm120;
    sm75.arch = .sm75;
    sm75.max_threads_per_sm = 1024;
    sm75.max_blocks_per_sm = 16;
    sm75.reserved_shared_memory_per_block = 0;
    try std.testing.expectEqual(@as(u32, 8), sm75.maxResidentBlocksPerSm(.{ .threads_per_block = 128 }));

    // Register warp alignment (256 regs/warp) and per-subpartition floor (4 subpartitions of 16384 regs).
    // At 160 threads (5 warps/block):
    // - 72 regs/thread -> 2304 regs/warp -> 7 warps/subpartition -> 28 warps/SM -> 5 blocks/SM.
    // - 73 regs/thread -> aligns to 2560 regs/warp -> 6 warps/subpartition -> 24 warps/SM -> 4 blocks/SM
    //   (without alignment or without per-subpartition floor, both yield 5 blocks/SM).
    var sm100 = sm120;
    sm100.arch = .sm100;
    sm100.max_threads_per_sm = 2048;
    sm100.max_blocks_per_sm = 32;
    sm100.registers_per_sm = 65536;
    sm100.registers_per_block = 65536;
    sm100.shared_memory_per_sm = 228 * KiB;
    sm100.max_shared_memory_per_block = 227 * KiB;
    try std.testing.expectEqual(@as(u32, 5), sm100.maxResidentBlocksPerSm(.{
        .threads_per_block = 160,
        .registers_per_thread = 72,
    }));
    try std.testing.expectEqual(@as(u32, 4), sm100.maxResidentBlocksPerSm(.{
        .threads_per_block = 160,
        .registers_per_thread = 73,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm100.maxResidentBlocksPerSm(.{
        .threads_per_block = 160,
        .registers_per_thread = 256,
    }));
    try std.testing.expectEqual(@as(u32, 0), sm100.maxResidentBlocksPerSm(.{
        .threads_per_block = 512,
        .registers_per_thread = 136,
    }));

    // maxSharedMemoryPerBlockForResidency gives the exact tight net SMEM budget for target occupancy.
    try std.testing.expectEqual(@as(u32, 0), sm100.maxSharedMemoryPerBlockForResidency(0));
    try std.testing.expectEqual(@as(u32, 0), sm100.maxSharedMemoryPerBlockForResidency(33));
    for ([_]struct { blocks: u32, expected: u32 }{
        .{ .blocks = 1, .expected = 227 * KiB },
        .{ .blocks = 2, .expected = 113 * KiB },
        .{ .blocks = 3, .expected = 75 * KiB },
        .{ .blocks = 5, .expected = 45568 },
    }) |case| {
        const budget = sm100.maxSharedMemoryPerBlockForResidency(case.blocks);
        try std.testing.expectEqual(case.expected, budget);
        try std.testing.expectEqual(case.blocks, sm100.maxResidentBlocksPerSm(.{
            .threads_per_block = 32,
            .dynamic_shared_memory_bytes = budget,
        }));
        try std.testing.expect(sm100.maxResidentBlocksPerSm(.{
            .threads_per_block = 32,
            .dynamic_shared_memory_bytes = budget + 1,
        }) < case.blocks);
    }

    // TMEM column rules: non-exclusive requires power-of-two multiples of 32 <= 512;
    // exclusive allows any multiple of 32 up to 512 (576 on SM107) and caps occupancy to 1.
    for ([_]struct { arch: Arch, mode: TmemMode, columns: u32, blocks: u32 }{
        .{ .arch = .sm100, .mode = .non_exclusive, .columns = 0, .blocks = 0 },
        .{ .arch = .sm100, .mode = .non_exclusive, .columns = 16, .blocks = 0 },
        .{ .arch = .sm100, .mode = .non_exclusive, .columns = 192, .blocks = 0 },
        .{ .arch = .sm100, .mode = .non_exclusive, .columns = 256, .blocks = 2 },
        .{ .arch = .sm100, .mode = .non_exclusive, .columns = 512, .blocks = 1 },
        .{ .arch = .sm100, .mode = .exclusive, .columns = 192, .blocks = 1 },
        .{ .arch = .sm100, .mode = .exclusive, .columns = 544, .blocks = 0 },
        .{ .arch = .sm107, .mode = .non_exclusive, .columns = 576, .blocks = 0 },
        .{ .arch = .sm107, .mode = .exclusive, .columns = 575, .blocks = 0 },
        .{ .arch = .sm107, .mode = .exclusive, .columns = 576, .blocks = 1 },
        .{ .arch = .sm107, .mode = .exclusive, .columns = 608, .blocks = 0 },
        .{ .arch = .sm120, .mode = .non_exclusive, .columns = 32, .blocks = 0 },
    }) |case| {
        var caps = sm100;
        caps.arch = case.arch;
        try std.testing.expectEqual(case.blocks, caps.maxResidentBlocksPerSm(.{
            .threads_per_block = 128,
            .tmem = .{ .mode = case.mode, .columns = case.columns },
        }));
    }
}

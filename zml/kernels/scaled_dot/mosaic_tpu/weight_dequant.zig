//! Skeleton 1 (`WeightDequantBf16`): Persistent dual-MXU BF16 accumulation across `K`
//! for block-scaled quantized weights (`fp8_block128`, `fp8_block32`, `mxfp8`, `mxfp4`, `nvfp4`),
//! optional pre-quantized block-FP8 activations (`lhs_block_k` 32 or 128), and optional
//! FP32 scalar or per-channel `post_scale` epilogue (e.g. NVFP4 `global_scale`).
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const stdx = @import("stdx");
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;
const plan = @import("plan.zig");
const quant = @import("quant/quant.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const Vmem2D = quant.Vmem2D;

pub const KernelImpl = enum {
    tpu_matmul,
    dual_mxu,
};

pub const PostScaleKind = enum {
    none,
    /// Single FP32 scalar passed via 1-element `.smem` `.scalar_prefetch` (`i32` bitcast to `f32`).
    scalar,
    /// Compact `[align8(n_pad / 128), 128] f32` per-channel multiplier in VMEM.
    per_channel,
};

pub const Cfg = struct {
    batch_size: i64 = 1,
    m: i64,
    n: i64,
    k: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    block_n: i64,
    block_k: i64,
    n_s_pad: i64,
    k_s_pad: i64,
    n_lane_mult: i64 = 2,
    lhs_dtype: mtt.DType = .bf16,
    rhs_dtype: mtt.DType = .f8e4m3fn,
    rhs_scale_dtype: mtt.DType = .i8,
    lhs_scale_dtype: mtt.DType = .f32,
    out_dtype: mtt.DType = .bf16,
    lhs_block_k: i64 = 0,
    rhs_k_major: bool = false,
    /// Logical weight element encoding (distinguishes FP4/FP8 from signed/unsigned INT4/INT8).
    weight_encoding: quant.WeightEncoding = .f8e4m3fn,
    /// True when `rhs` stores packed K-major 4-bit weights as `[B?, K/2, N] i8`.
    packed_4bit: bool = false,
    post_scale_kind: PostScaleKind = .none,
    /// When true (batched, no lhs_scale), `lhs` is 2D `[m, batch_size * k]` and `out` is 2D
    /// `[m, batch_size * n]` so `[M, B, K]` callers avoid transposing `M` and `B` around the kernel.
    batch_inner: bool = false,
    impl: KernelImpl = .dual_mxu,
    capability: Capability = .v7x,

    pub fn hasLhsScale(self: Cfg) bool {
        return self.lhs_block_k > 0;
    }

    pub fn isKMajorMx4OrNvfp4(self: Cfg) bool {
        return self.rhs_k_major and self.block_n == 1;
    }

    pub fn sublaneTile(self: Cfg, dt: mtt.DType) i64 {
        return @intCast(self.capability.sublaneTiling(mtt_kernel.toDataType(dt)));
    }

    pub fn lhsRowAlign(self: Cfg) i64 {
        return @max(
            self.sublaneTile(self.lhs_dtype),
            @max(self.sublaneTile(.bf16), if (self.hasLhsScale()) self.sublaneTile(self.lhs_scale_dtype) else @as(i64, 1)),
        );
    }

    pub fn bmVec(self: Cfg) i64 {
        return std.mem.alignForwardAnyAlign(i64, self.bm, self.lhsRowAlign());
    }

    pub fn nBatch(self: Cfg) i64 {
        return @divExact(self.m, self.bm);
    }

    pub fn nOut(self: Cfg) i64 {
        return @divExact(self.n, self.bn);
    }

    pub fn nIn(self: Cfg) i64 {
        return @divExact(self.k, self.in_block_size);
    }

    pub fn stepsK(self: Cfg) i64 {
        return @divExact(self.in_block_size, 256);
    }

    pub fn computeTileN(self: Cfg) i64 {
        return 256 * self.n_lane_mult;
    }

    pub fn stepsN(self: Cfg) i64 {
        return @divFloor(self.bn, self.computeTileN());
    }

    pub fn hasTail256(self: Cfg) bool {
        return @mod(self.bn, self.computeTileN()) != 0;
    }

    pub fn saveAcc(self: Cfg) bool {
        return self.nIn() > 1;
    }

    pub fn rhsKRows(self: Cfg) i64 {
        return if (self.packed_4bit) @divExact(self.k, 2) else self.k;
    }

    pub fn rhsInBlockRows(self: Cfg) i64 {
        return if (self.packed_4bit) @divExact(self.in_block_size, 2) else self.in_block_size;
    }

    pub fn lhsScaleK128(self: Cfg) i64 {
        std.debug.assert(self.lhs_block_k > 0);
        return std.mem.alignForwardAnyAlign(i64, @divExact(self.in_block_size, self.lhs_block_k), self.capability.numLanes());
    }

    pub fn postScaleChannelRows(self: Cfg) i64 {
        return std.mem.alignForward(i64, @divExact(self.n, 128), 8);
    }
};

fn isSupportedScaleDtype(dt: mtt.DType) bool {
    return dt == .f32 or dt == .bf16 or dt == .f8e8m0 or dt == .i8 or dt == .f8e4m3fn;
}

fn isKMajorBlock128Fast(cfg: Cfg) bool {
    return cfg.rhs_k_major and cfg.block_n == 128 and cfg.block_k == 128 and
        (cfg.nIn() == 1 or @mod(@divExact(cfg.in_block_size, 128), 8) == 0);
}

fn canPredecodeRhsScale(cfg: Cfg) bool {
    return plan.canPredecodeRhsScale(cfg.capability, cfg.block_n, cfg.n_s_pad, cfg.k_s_pad, cfg.rhs_scale_dtype, cfg.rhs_k_major);
}

fn validateConfig(cfg: Cfg) void {
    std.debug.assert(plan.supportsW8A16(cfg.capability));
    if (cfg.impl == .dual_mxu) std.debug.assert(plan.supportsDualMxu(cfg.capability, cfg.n_lane_mult));
    std.debug.assert(cfg.batch_size >= 1);
    std.debug.assert(cfg.m > 0 and cfg.n > 0 and cfg.k > 0);
    std.debug.assert(@mod(cfg.k, cfg.capability.mxuColumnSize()) == 0);
    std.debug.assert(@mod(cfg.in_block_size, cfg.capability.mxuColumnSize()) == 0);
    std.debug.assert(@mod(cfg.k, cfg.in_block_size) == 0);
    std.debug.assert(cfg.block_n == 1 or cfg.block_n == 32 or cfg.block_n == 128);
    std.debug.assert(cfg.block_k == 16 or cfg.block_k == 32 or cfg.block_k == 128);
    std.debug.assert(cfg.n_lane_mult >= 1 and cfg.n_lane_mult <= @min(@as(i64, cfg.capability.numMxus()), 2));
    std.debug.assert(@mod(cfg.bn, 256) == 0);
    if (!cfg.rhs_k_major) std.debug.assert(@mod(cfg.bn, cfg.computeTileN()) == 0);
    if (cfg.packed_4bit) std.debug.assert(cfg.rhs_k_major and cfg.block_n == 1 and cfg.rhs_dtype == .i8);
    if (cfg.batch_inner) std.debug.assert(cfg.batch_size > 1 and !cfg.hasLhsScale());
    std.debug.assert(@mod(cfg.n, cfg.bn) == 0);
    std.debug.assert(isSupportedScaleDtype(cfg.rhs_scale_dtype));
    std.debug.assert(cfg.out_dtype == .bf16 or cfg.out_dtype == .f32);
    if (cfg.hasLhsScale()) {
        std.debug.assert(cfg.lhs_dtype == .f8e4m3fn or cfg.lhs_dtype == .f8e5m2);
        std.debug.assert(isSupportedScaleDtype(cfg.lhs_scale_dtype));
        std.debug.assert(cfg.lhs_block_k == 32 or cfg.lhs_block_k == 128);
    } else {
        std.debug.assert(cfg.lhs_dtype == .bf16 or cfg.lhs_dtype == .f32 or cfg.lhs_dtype == .f8e4m3fn or cfg.lhs_dtype == .f8e5m2);
    }

    const sublanes: i64 = cfg.capability.numSublanes();
    const max_bm: i64 = if (cfg.impl == .dual_mxu) @as(i64, cfg.capability.numAccumulators().?) * sublanes else 1024;
    const rows = cfg.bmVec();
    std.debug.assert(cfg.bm >= 1 and rows >= sublanes and @mod(rows, sublanes) == 0 and rows <= max_bm);
    std.debug.assert(@mod(cfg.m, cfg.bm) == 0);
    if (cfg.bm < rows) {
        std.debug.assert(cfg.m == cfg.bm and cfg.lhs_dtype == .bf16 and !cfg.hasLhsScale());
    } else {
        std.debug.assert(@mod(cfg.bm, cfg.sublaneTile(cfg.lhs_dtype)) == 0);
        std.debug.assert(@mod(cfg.bm, cfg.sublaneTile(cfg.out_dtype)) == 0);
    }
}

fn decodeRhsScaleMemrefToF32(b: *mtt.Builder, cfg: Cfg, src_ref: mtt.Value, dst_f32_ref: mtt.Value) void {
    const load_rows = cfg.sublaneTile(cfg.rhs_scale_dtype);
    const lanes: i64 = cfg.capability.numLanes();
    const s_rows = if (cfg.rhs_k_major) cfg.k_s_pad else cfg.n_s_pad;
    const s_cols = if (cfg.rhs_k_major) cfg.n_s_pad else cfg.k_s_pad;
    var r_s: i64 = 0;
    while (r_s < s_rows) : (r_s += load_rows) {
        var c_s: i64 = 0;
        while (c_s < s_cols) : (c_s += lanes) {
            const raw = b.vectorLoadShape(src_ref, &.{ b.constIndex(r_s), b.constIndex(c_s) }, &.{ load_rows, lanes });
            const f32_v = quant.scale.decodeScaleVecToF32(b, raw, &.{ load_rows, lanes }, cfg.rhs_scale_dtype, cfg.capability);
            b.vectorStoreAt(dst_f32_ref, f32_v, &.{ b.constIndex(r_s), b.constIndex(c_s) });
        }
    }
}

// ============================================================================
// General Fp8Block Dequantizer (K-major block32 + N-major fallback)
// ============================================================================

const DequantHoist = struct {
    grp_32: ?mtt.Value = null,
    row_idx_256: ?mtt.Value = null,
    load_rows: i64,
};

fn initDequantHoist(b: *mtt.Builder, cfg: Cfg) DequantHoist {
    if (cfg.isKMajorMx4OrNvfp4() or isKMajorBlock128Fast(cfg)) {
        return .{ .load_rows = 8 };
    }
    const load_rows: i64 = if (cfg.block_n == 1) cfg.capability.mxuColumnSize() else cfg.sublaneTile(cfg.rhs_scale_dtype);
    const effective_rows: i64 = if (cfg.block_n > 1) @min(load_rows, cfg.capability.numSublanes()) else load_rows;
    const col_block = if (cfg.rhs_k_major) cfg.block_n else cfg.block_k;
    const row_block = if (cfg.rhs_k_major) cfg.block_k else cfg.block_n;
    const grp_32: ?mtt.Value = if (col_block == 32)
        b.shrsi(b.iota(&.{ effective_rows, 128 }, .i32, &.{1}), b.splat(@as(i32, 5), &.{ effective_rows, 128 }, .i32))
    else
        null;
    const row_idx_256: ?mtt.Value = switch (row_block) {
        1, 32 => null,
        128 => b.shrsi(b.iota(&.{ 256, 256 }, .i32, &.{0}), b.splat(@as(i32, 7), &.{ 256, 256 }, .i32)),
        else => unreachable,
    };
    return .{ .grp_32 = grp_32, .row_idx_256 = row_idx_256, .load_rows = load_rows };
}

fn narrowSublaneChunk8(b: *mtt.Builder, s_raw_f32: mtt.Value, load_rows: i64, row_off: mtt.Value) mtt.Value {
    const num_chunks: usize = @divExact(@as(usize, @intCast(load_rows)), 8);
    const chunk_idx = b.shrsi(row_off, b.constant(.i32, 3));
    var chosen = b.vectorExtractStridedSlice(s_raw_f32, &.{ 0, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
    for (1..num_chunks) |c| {
        const chunk_c = b.vectorExtractStridedSlice(s_raw_f32, &.{ @as(i64, @intCast(c)) * 8, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
        const is_c = b.cmpi(.eq, chunk_idx, b.constant(.i32, @as(i32, @intCast(c))));
        chosen = b.select(is_c, chunk_c, chosen);
    }
    return chosen;
}

fn broadcast8RowsBy32Bf16(b: *mtt.Builder, s_256_f32: mtt.Value) mtt.Value {
    var chunks: [8]mtt.Value = undefined;
    for (0..8) |r| {
        const row_r = b.vectorExtractStridedSlice(s_256_f32, &.{ @intCast(r), 0 }, &.{ 1, 256 }, &.{ 1, 1 });
        const row_16_bf16 = b.broadcastTo(row_r, &.{ 16, 256 }).to(.bf16);
        chunks[r] = b.concatenate(&.{ row_16_bf16, row_16_bf16 }, 0);
    }
    return b.concatenate(&chunks, 0);
}

fn dequantGeneralFp8KMajor(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs_ref: mtt.Value,
    rhs_s_ref: mtt.Value,
    n_tile_idx: mtt.Value,
    n_off_local: i64,
    k_off: i64,
    k_tile_idx: mtt.Value,
    k_step: usize,
    hoist: DequantHoist,
) mtt.Value {
    const rhs_fp8 = b.vectorLoadShape(rhs_ref, &.{ b.constIndex(k_off), b.constIndex(n_off_local) }, &.{ 256, 256 });
    const k_s_per_step: i64 = @divExact(256, cfg.block_k);
    const load_rows = hoist.load_rows;
    const c0_idx = b.constIndex(0);

    var row_off_in_vec: ?mtt.Value = null;
    const k_s_start: mtt.Value = if (cfg.nIn() == 1)
        b.constant(.i32, @as(i64, @intCast(k_step)) * k_s_per_step)
    else blk: {
        const k_s_per_in_blk: i64 = @divExact(cfg.in_block_size, cfg.block_k);
        break :blk b.addi(
            b.muli(k_tile_idx, b.constant(.i32, k_s_per_in_blk)),
            b.constant(.i32, @as(i64, @intCast(k_step)) * k_s_per_step),
        );
    };
    const row_base: mtt.Value = if (cfg.block_k == 32 and load_rows == 8)
        b.assumeMultiple(k_s_start, 8)
    else blk: {
        const load_rows_i32 = b.constant(.i32, load_rows);
        row_off_in_vec = b.remui(k_s_start, load_rows_i32);
        break :blk b.assumeMultiple(b.muli(b.divui(k_s_start, load_rows_i32), load_rows_i32), @intCast(load_rows));
    };

    const n_s_per_bn: i64 = @divExact(cfg.bn, cfg.block_n);
    const n_s_local: i64 = @divExact(n_off_local, cfg.block_n);
    var col_off_in_128: mtt.Value = undefined;
    const col_base: mtt.Value = if (cfg.nOut() == 1) blk: {
        col_off_in_128 = b.constant(.i32, @mod(n_s_local, 128));
        break :blk b.constant(.i32, @divFloor(n_s_local, 128) * 128);
    } else blk: {
        const n_s_start = b.addi(b.muli(n_tile_idx, b.constant(.i32, n_s_per_bn)), b.constant(.i32, n_s_local));
        const c128 = b.constant(.i32, 128);
        col_off_in_128 = b.remui(n_s_start, c128);
        break :blk b.assumeMultiple(b.muli(b.divui(n_s_start, c128), c128), 128);
    };

    const s_slice = b.memRefSlice(rhs_s_ref, &.{ row_base, col_base }, &.{ load_rows, 128 }, &.{});
    const s_128_raw = b.vectorLoadShape(s_slice, &.{ c0_idx, c0_idx }, &.{ load_rows, 128 });
    const s_raw_f32 = quant.scale.decodeScaleVecToF32(b, s_128_raw, &.{ load_rows, 128 }, cfg.rhs_scale_dtype, cfg.capability);
    const s_128_f32: mtt.Value = if (load_rows > 8) blk: {
        const chosen = narrowSublaneChunk8(b, s_raw_f32, load_rows, row_off_in_vec.?);
        row_off_in_vec = if (cfg.block_k == 32) null else b.andi(row_off_in_vec.?, b.constant(.i32, 7));
        break :blk chosen;
    } else s_raw_f32;

    const effective_rows: i64 = @min(load_rows, 8);
    const s_256_f32 = quant.scale.expandScaleCols128To256(b, s_128_f32, effective_rows, col_off_in_128, cfg.block_n, hoist.grp_32);

    if (row_off_in_vec == null and cfg.block_k == 32) {
        return b.mulf(b.arithExtf(rhs_fp8, .bf16), broadcast8RowsBy32Bf16(b, s_256_f32));
    }

    const base_idx = hoist.row_idx_256.?;
    const row_idx = if (row_off_in_vec) |roff| b.addi(base_idx, b.splat(roff, &.{ 256, 256 }, .i32)) else base_idx;
    const scale_256 = b.dynamicGather(s_256_f32, row_idx, &.{0});
    return b.arithTruncf(b.mulf(b.arithExtf(rhs_fp8, .f32), scale_256), .bf16);
}

fn dequantGeneralFp8NMajor(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs_ref: mtt.Value,
    rhs_s_ref: mtt.Value,
    n_tile_idx: mtt.Value,
    n_off_local: i64,
    k_off: i64,
    k_tile_idx: mtt.Value,
    k_step: usize,
    hoist: DequantHoist,
    cached_s128: ?*?mtt.Value,
) mtt.Value {
    const rhs_fp8 = b.vectorLoadShape(rhs_ref, &.{ b.constIndex(n_off_local), b.constIndex(k_off) }, &.{ 256, 256 });
    const k_s_per_step: i64 = @divExact(256, cfg.block_k);
    const load_rows = hoist.load_rows;
    const c0_idx = b.constIndex(0);

    var s_128_f32: mtt.Value = undefined;
    var col_off_in_128: mtt.Value = undefined;
    var row_off_in_vec: ?mtt.Value = null;

    if (cfg.block_n == 1) {
        const k_s_local: i64 = @as(i64, @intCast(k_step)) * k_s_per_step;
        const col_base: i64 = @divFloor(k_s_local, 128) * 128;
        if (cached_s128) |slot| {
            if (@mod(k_step, 16) == 0 or slot.* == null) {
                const s_128_raw = b.vectorLoadShape(rhs_s_ref, &.{ b.constIndex(n_off_local), b.constIndex(col_base) }, &.{ 256, 128 });
                slot.* = quant.scale.decodeScaleVecToF32(b, s_128_raw, &.{ 256, 128 }, cfg.rhs_scale_dtype, cfg.capability);
            }
            s_128_f32 = slot.*.?;
        } else {
            const s_128_raw = b.vectorLoadShape(rhs_s_ref, &.{ b.constIndex(n_off_local), b.constIndex(col_base) }, &.{ 256, 128 });
            s_128_f32 = quant.scale.decodeScaleVecToF32(b, s_128_raw, &.{ 256, 128 }, cfg.rhs_scale_dtype, cfg.capability);
        }
        col_off_in_128 = b.constant(.i32, @mod(k_s_local, 128));
    } else {
        const n_s_per_bn: i64 = @divExact(cfg.bn, cfg.block_n);
        const n_s_local: i64 = @divExact(n_off_local, cfg.block_n);
        const n_s_start = b.addi(b.muli(n_tile_idx, b.constant(.i32, n_s_per_bn)), b.constant(.i32, n_s_local));
        const row_base: mtt.Value = if (cfg.block_n == 32 and load_rows == 8)
            b.assumeMultiple(n_s_start, 8)
        else blk: {
            const load_rows_i32 = b.constant(.i32, load_rows);
            row_off_in_vec = b.remui(n_s_start, load_rows_i32);
            break :blk b.assumeMultiple(b.muli(b.divui(n_s_start, load_rows_i32), load_rows_i32), @intCast(load_rows));
        };

        const col_base: mtt.Value = if (cfg.nIn() == 1) blk: {
            const k_s_local: i64 = @as(i64, @intCast(k_step)) * k_s_per_step;
            col_off_in_128 = b.constant(.i32, @mod(k_s_local, 128));
            break :blk b.constant(.i32, @divFloor(k_s_local, 128) * 128);
        } else blk: {
            const k_s_per_in_blk: i64 = @divExact(cfg.in_block_size, cfg.block_k);
            const k_s_start = b.addi(b.muli(k_tile_idx, b.constant(.i32, k_s_per_in_blk)), b.constant(.i32, @as(i64, @intCast(k_step)) * k_s_per_step));
            const c128 = b.constant(.i32, 128);
            col_off_in_128 = b.remui(k_s_start, c128);
            break :blk b.assumeMultiple(b.muli(b.divui(k_s_start, c128), c128), 128);
        };

        const s_raw_f32 = if (cfg.block_n == 32 and load_rows == 8 and cfg.nIn() == 1 and cached_s128 != null) blk_c: {
            const slot = cached_s128.?;
            const k_steps_per_128: usize = @intCast(@divExact(128, k_s_per_step));
            if (@mod(k_step, k_steps_per_128) == 0 or slot.* == null) {
                const s_slice = b.memRefSlice(rhs_s_ref, &.{ row_base, col_base }, &.{ load_rows, 128 }, &.{});
                const s_128_raw = b.vectorLoadShape(s_slice, &.{ c0_idx, c0_idx }, &.{ load_rows, 128 });
                slot.* = quant.scale.decodeScaleVecToF32(b, s_128_raw, &.{ load_rows, 128 }, cfg.rhs_scale_dtype, cfg.capability);
            }
            break :blk_c slot.*.?;
        } else blk_nc: {
            const s_slice = b.memRefSlice(rhs_s_ref, &.{ row_base, col_base }, &.{ load_rows, 128 }, &.{});
            const s_128_raw = b.vectorLoadShape(s_slice, &.{ c0_idx, c0_idx }, &.{ load_rows, 128 });
            break :blk_nc quant.scale.decodeScaleVecToF32(b, s_128_raw, &.{ load_rows, 128 }, cfg.rhs_scale_dtype, cfg.capability);
        };
        s_128_f32 = if (load_rows > 8) blk: {
            const chosen = narrowSublaneChunk8(b, s_raw_f32, load_rows, row_off_in_vec.?);
            row_off_in_vec = if (cfg.block_n == 32) null else b.andi(row_off_in_vec.?, b.constant(.i32, 7));
            break :blk chosen;
        } else s_raw_f32;
    }

    const effective_rows: i64 = if (cfg.block_n > 1) @min(load_rows, 8) else load_rows;
    const s_256_f32 = quant.scale.expandScaleCols128To256(b, s_128_f32, effective_rows, col_off_in_128, cfg.block_k, hoist.grp_32);

    if (row_off_in_vec == null and cfg.block_n == 32) {
        return b.mulf(b.arithExtf(rhs_fp8, .bf16), broadcast8RowsBy32Bf16(b, s_256_f32));
    }

    const scale_256: mtt.Value = if (cfg.block_n == 1)
        s_256_f32
    else blk: {
        const base_idx = hoist.row_idx_256.?;
        const row_idx = if (row_off_in_vec) |roff| b.addi(base_idx, b.splat(roff, &.{ 256, 256 }, .i32)) else base_idx;
        break :blk b.dynamicGather(s_256_f32, row_idx, &.{0});
    };
    return b.arithTruncf(b.mulf(b.arithExtf(rhs_fp8, .f32), scale_256), .bf16);
}

// ============================================================================
// Unified RHS Tile Loader Adapter (dispatches into quant.loaders / general FP8)
// ============================================================================

const RhsLoader = struct {
    cfg: Cfg,
    rhs_ref: mtt.Value,
    rhs_s_ref: mtt.Value,
    mx4_scratch: ?mtt.Value,
    n_tile_idx: mtt.Value,
    k_tile_idx: mtt.Value,
    hoist: DequantHoist,
    cache_s128: bool,
    // Per-lane streaming state (reset at each N-step).
    fp8_state: [2]quant.loaders.Fp8Block128KMajor.State = .{ .{}, .{} },
    nvfp4_state: [2]quant.loaders.Nvfp4.State = .{ .{}, .{} },
    int_state: [2]quant.loaders.IntQuant.State = .{ .{}, .{} },
    gen_cache: [2]?mtt.Value = .{ null, null },

    fn init(
        b: *mtt.Builder,
        cfg: Cfg,
        rhs_ref: mtt.Value,
        rhs_s_ref: mtt.Value,
        mx4_scratch: ?mtt.Value,
        n_tile_idx: mtt.Value,
        k_tile_idx: mtt.Value,
    ) RhsLoader {
        const hoist = initDequantHoist(b, cfg);
        const cache_s128 = !cfg.rhs_k_major and (cfg.block_n == 1 or (cfg.block_n == 32 and hoist.load_rows == 8 and cfg.nIn() == 1));
        return .{
            .cfg = cfg,
            .rhs_ref = rhs_ref,
            .rhs_s_ref = rhs_s_ref,
            .mx4_scratch = mx4_scratch,
            .n_tile_idx = n_tile_idx,
            .k_tile_idx = k_tile_idx,
            .hoist = hoist,
            .cache_s128 = cache_s128,
        };
    }

    pub fn resetForNStep(self: *RhsLoader, _: usize) void {
        self.fp8_state = .{ .{}, .{} };
        self.nvfp4_state = .{ .{}, .{} };
        self.int_state = .{ .{}, .{} };
        self.gen_cache = .{ null, null };
    }

    pub fn load(self: *RhsLoader, b: *mtt.Builder, n_off_local: i64, lane: usize, k_step: usize) mtt.Value {
        const cfg = self.cfg;
        const k0: i64 = @intCast(k_step * 256);

        // 1. K-major block_n == 1 (MXFP4, NVFP4, K-major MXFP8, INT8/INT4/UINT4): shared quant.loaders.
        if (cfg.isKMajorMx4OrNvfp4()) {
            const rhs_v = Vmem2D.fromRef(self.rhs_ref);
            const scales_v = Vmem2D.fromRef(self.rhs_s_ref);
            if (cfg.weight_encoding.isInt()) {
                const iq_cfg: quant.loaders.IntQuant.Config = .{
                    .size_k = cfg.in_block_size,
                    .block_k = cfg.block_k,
                    .encoding = cfg.weight_encoding,
                    .scale_dtype = cfg.rhs_scale_dtype,
                    .capability = cfg.capability,
                };
                return quant.loaders.IntQuant.loadTile256x256(
                    b,
                    iq_cfg,
                    .{ .rhs = rhs_v, .scales = scales_v, .rhs_n0 = n_off_local },
                    &self.int_state[lane],
                    k_step,
                    k0,
                );
            }
            if (cfg.block_k == 16) {
                const nv_cfg: quant.loaders.Nvfp4.Config = .{
                    .size_k = cfg.in_block_size,
                    .scale_dtype = cfg.rhs_scale_dtype,
                    .capability = cfg.capability,
                };
                return quant.loaders.Nvfp4.loadTile256x256(
                    b,
                    nv_cfg,
                    .{ .rhs = rhs_v, .scales = scales_v, .rhs_n0 = n_off_local },
                    &self.nvfp4_state[lane],
                    k_step,
                    k0,
                );
            }
            const mx_cfg: quant.loaders.Mx4.Config = .{
                .size_k = cfg.in_block_size,
                .scale_k_rows = cfg.k_s_pad,
                .packed_fp4 = cfg.packed_4bit,
                .scale_dtype = cfg.rhs_scale_dtype,
                .capability = cfg.capability,
            };
            const k_blk = @divExact(k0, 32);
            const s_off = @mod(k_blk, 32);
            const scratch_n0: i64 = @as(i64, @intCast(lane)) * 256;
            if (s_off == 0) {
                quant.loaders.Mx4.refreshScratch256(b, mx_cfg, scales_v, self.mx4_scratch.?, k_blk, n_off_local, scratch_n0);
            }
            return quant.loaders.Mx4.loadTile256x256(
                b,
                mx_cfg,
                .{ .rhs = rhs_v, .scales = scales_v, .rhs_n0 = n_off_local, .scratch_n0 = scratch_n0 },
                self.mx4_scratch.?,
                k0,
                s_off,
            );
        }

        // 2. Fast K-major fp8_block128: shared quant.loaders.Fp8Block128KMajor.
        if (isKMajorBlock128Fast(cfg)) {
            const n_s_per_bn = @divExact(cfg.bn, 128);
            const n_s_local = @divExact(n_off_local, 128);
            const n_blk_start = if (cfg.nOut() == 1)
                b.constant(.i32, n_s_local)
            else
                b.addi(b.muli(self.n_tile_idx, b.constant(.i32, n_s_per_bn)), b.constant(.i32, n_s_local));
            const b128_cfg: quant.loaders.Fp8Block128KMajor.Config = .{
                .size_k = cfg.in_block_size,
                .scale_n_cols = cfg.n_s_pad,
                .scale_dtype = cfg.rhs_scale_dtype,
                .n_in_tiles = cfg.nIn(),
                .in_block_size = cfg.in_block_size,
                .capability = cfg.capability,
            };
            return quant.loaders.Fp8Block128KMajor.loadTile256x256(
                b,
                b128_cfg,
                .{
                    .rhs = Vmem2D.fromRef(self.rhs_ref),
                    .scales = Vmem2D.fromRef(self.rhs_s_ref),
                    .rhs_n0 = n_off_local,
                    .n_blk_start = n_blk_start,
                },
                &self.fp8_state[lane],
                if (cfg.nIn() > 1) self.k_tile_idx else null,
                k_step,
                k0,
            );
        }

        // 3. General K-major block32 or N-major FP8 fallback.
        if (cfg.rhs_k_major) {
            return dequantGeneralFp8KMajor(b, cfg, self.rhs_ref, self.rhs_s_ref, self.n_tile_idx, n_off_local, k0, self.k_tile_idx, k_step, self.hoist);
        }
        return dequantGeneralFp8NMajor(
            b,
            cfg,
            self.rhs_ref,
            self.rhs_s_ref,
            self.n_tile_idx,
            n_off_local,
            k0,
            self.k_tile_idx,
            k_step,
            self.hoist,
            if (self.cache_s128) &self.gen_cache[lane] else null,
        );
    }
};

const LhsAdapter = struct {
    spec: quant.lhs.LhsTileSpec,

    pub fn load(self: LhsAdapter, b: *mtt.Builder, k_step: usize) mtt.Value {
        return quant.lhs.loadLhsTileBf16(b, self.spec, k_step, @intCast(k_step * 256));
    }
};

const PostScaleState = struct {
    kind: PostScaleKind,
    scalar_f32: ?mtt.Value = null,
    ch_vmem: ?mtt.Value = null,
    n_tile_base: i64 = 0, // static when nOut == 1
    n_tile_idx: ?mtt.Value = null,
    bn: i64 = 0,
    cached_blk_row: i64 = -1,
    cached_vec: ?mtt.Value = null,

    fn apply(self: *PostScaleState, b: *mtt.Builder, acc: mtt.Value, n_off_local: i64, rows: i64) mtt.Value {
        return switch (self.kind) {
            .none => acc,
            .scalar => b.mulf(acc, b.splat(self.scalar_f32.?, &.{ rows, 256 }, .f32)),
            .per_channel => blk: {
                const ps = if (self.n_tile_idx == null)
                    quant.scale.loadChannelScale256(b, self.ch_vmem.?, n_off_local, rows, &self.cached_blk_row, &self.cached_vec)
                else blk_dyn: {
                    // Windowed per-channel post_scale (`ch_vmem` has `[bn / 128, 128] f32` or full `[align8(n/128), 128] f32`).
                    const row0_local = @divExact(n_off_local, 128);
                    const rows_per_bn = @divExact(self.bn, 128);
                    const row0 = b.addi(b.muli(self.n_tile_idx.?, b.constant(.i32, rows_per_bn)), b.constant(.i32, row0_local));
                    const c8 = b.constant(.i32, 8);
                    const blk_row = b.assumeMultiple(b.muli(b.divui(row0, c8), c8), 8);
                    const sub = b.remui(row0, c8);
                    const s_slice = b.memRefSlice(self.ch_vmem.?, &.{ blk_row, b.constant(.i32, 0) }, &.{ 8, 128 }, &.{});
                    const v8 = b.vectorLoadShape(s_slice, &.{ b.constIndex(0), b.constIndex(0) }, &.{ 8, 128 });
                    const rmask0 = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(sub, &.{ 8, 128 }));
                    const rmask1 = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(b.addi(sub, b.constant(.i32, 1)), &.{ 8, 128 }));
                    const lo = b.shapeCast(b.multiReduction(.add, b.select(rmask0, v8, b.zeros(&.{ 8, 128 }, .f32)), b.zeros(&.{128}, .f32), &.{0}), &.{ 1, 128 });
                    const hi = b.shapeCast(b.multiReduction(.add, b.select(rmask1, v8, b.zeros(&.{ 8, 128 }, .f32)), b.zeros(&.{128}, .f32), &.{0}), &.{ 1, 128 });
                    break :blk_dyn b.broadcastTo(b.concatenate(&.{ lo, hi }, 1), &.{ rows, 256 });
                };
                break :blk b.mulf(acc, ps);
            },
        };
    }
};

fn computeTileFullK(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_adapter: LhsAdapter,
    rhs_loader: *RhsLoader,
    n_off_local: i64,
    rows: i64,
    tile_n_mult: i64,
) mtt.Value {
    const steps_k: usize = @intCast(cfg.stepsK());
    const compute_tile_n = 256 * tile_n_mult;
    const transpose_rhs = !cfg.rhs_k_major;
    rhs_loader.resetForNStep(0);

    if (cfg.impl == .tpu_matmul) {
        const dnums = if (cfg.rhs_k_major)
            b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 0 }, &.{}, &.{})
        else
            b.dotDimensionNumbers(&.{1}, &.{1}, &.{0}, &.{0}, &.{ 0, 0, 1, 0 }, &.{}, &.{});
        var acc = b.zeros(&.{ rows, compute_tile_n }, .f32);
        for (0..steps_k) |k_step| {
            const lhs_k = lhs_adapter.load(b, k_step);
            const rhs_k: mtt.Value = if (tile_n_mult == 1)
                rhs_loader.load(b, n_off_local, 0, k_step)
            else blk: {
                const r0 = rhs_loader.load(b, n_off_local, 0, k_step);
                const r1 = rhs_loader.load(b, n_off_local + 256, 1, k_step);
                break :blk b.concatenate(&.{ r0, r1 }, if (cfg.rhs_k_major) 1 else 0);
            };
            acc = b.matmulOpts(lhs_k, rhs_k, acc, .{ .dimension_numbers = dnums });
        }
        return acc;
    }

    const out_vmem = b.memRefAlloca(&.{ rows, compute_tile_n }, .f32, .vmem);
    const PassRhs = struct {
        loader: *RhsLoader,
        n_off: i64,
        pub fn load(self: *@This(), builder: *mtt.Builder, lane: usize, k_step: usize) mtt.Value {
            return self.loader.load(builder, self.n_off + @as(i64, @intCast(lane)) * 256, lane, k_step);
        }
    };
    const StoreVmem = struct {
        dst: mtt.Value,
        pub fn apply(self: @This(), builder: *mtt.Builder, res0: mtt.Value, res1: ?mtt.Value) void {
            if (res1) |r1| {
                builder.refStore(self.dst, builder.concatenate(&.{ res0, r1 }, 1));
            } else {
                builder.refStore(self.dst, res0);
            }
        }
    };
    var pass_rhs: PassRhs = .{ .loader = rhs_loader, .n_off = n_off_local };
    quant.mxu.stagedDualMxuPass(b, steps_k, rows, tile_n_mult, transpose_rhs, lhs_adapter, &pass_rhs, StoreVmem{ .dst = out_vmem });
    return b.refLoad(out_vmem);
}

// ============================================================================
// Pipeline Kernel
// ============================================================================

const PipeCtx = struct {
    cfg: Cfg,
    acc_scratch: ?mtt.Value,
    rhs_s_f32_scratch: ?mtt.Value = null,
    mx4_s_f32_scratch: ?mtt.Value = null,
    lhs_pad_scratch: ?mtt.Value = null,
    predecoded_rhs_scale_in_prologue: bool = false,
};

const GridCoords = struct {
    batch: ?mtt.Value,
    m: mtt.Value,
    n: mtt.Value,
    k: mtt.Value,
};

fn decodeGrid(b: *mtt.Builder, cfg: Cfg, indices: []const mtt.Value) GridCoords {
    const c0 = b.constant(.i32, 0);
    var pos: usize = 0;
    const batch: ?mtt.Value = if (cfg.batch_size > 1) blk: {
        const v = indices[pos];
        pos += 1;
        break :blk v;
    } else null;
    const m: mtt.Value = if (cfg.nBatch() > 1) blk: {
        const v = indices[pos];
        pos += 1;
        break :blk v;
    } else c0;
    const n: mtt.Value = indices[pos];
    pos += 1;
    const k: mtt.Value = if (cfg.nIn() > 1) indices[pos] else c0;
    return .{ .batch = batch, .m = m, .n = n, .k = k };
}

fn makeIndex(b: *mtt.Builder, coords: []const pipeline.BlockIndex) []const pipeline.BlockIndex {
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, coords.len) catch @panic("weight_dequant index OOM");
    @memcpy(out, coords);
    return out;
}

fn lhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        if (ctx.cfg.batch_inner) {
            const k_col = b.addi(b.muli(b_idx, b.constant(.i32, ctx.cfg.nIn())), g.k);
            return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = k_col } });
        }
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.k } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.k } });
}

fn rhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (ctx.cfg.rhs_k_major) {
        if (g.batch) |b_idx| {
            return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.n } });
        }
        return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.n } });
    }
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.n }, .{ .scalar = g.k } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.n }, .{ .scalar = g.k } });
}

fn rhsScaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);
    const c0 = b.constant(.i32, 0);
    if (cfg.isKMajorMx4OrNvfp4()) {
        // K-major `[B?, k_s_pad, n]` windowed by `(k_s_win, bn)` (or `(nIn, k_s_pad, n)` when `nIn > 1`).
        if (cfg.nIn() > 1) {
            if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = c0 }, .{ .scalar = g.n } });
            return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = c0 }, .{ .scalar = g.n } });
        }
        if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = c0 }, .{ .scalar = g.n } });
        return makeIndex(b, &.{ .{ .scalar = c0 }, .{ .scalar = g.n } });
    }
    if (cfg.block_n > 1) {
        return makeIndex(b, &.{ .{ .scalar = g.batch.? }, .{ .scalar = c0 }, .{ .scalar = c0 } });
    }
    if (cfg.nIn() > 1) {
        if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.n }, .{ .scalar = c0 } });
        return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.n }, .{ .scalar = c0 } });
    }
    if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.n }, .{ .scalar = c0 } });
    return makeIndex(b, &.{ .{ .scalar = g.n }, .{ .scalar = c0 } });
}

fn lhsScaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    const c0 = b.constant(.i32, 0);
    if (ctx.cfg.nIn() > 1) {
        if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
        return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
    }
    if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = c0 } });
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = c0 } });
}

fn outIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        if (ctx.cfg.batch_inner) {
            const n_col = b.addi(b.muli(b_idx, b.constant(.i32, ctx.cfg.nOut())), g.n);
            return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = n_col } });
        }
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.n } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.n } });
}

fn pipelinePrologue(
    b: *mtt.Builder,
    trivial_refs: []const pipeline.RefWindow,
    _: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    if (ctx.predecoded_rhs_scale_in_prologue) {
        decodeRhsScaleMemrefToF32(b, cfg, trivial_refs[2].buf.?, ctx.rhs_s_f32_scratch.?);
    }
    if (ctx.lhs_pad_scratch) |pad_buf| {
        const lhs_raw = trivial_refs[0].buf.?;
        const rows = cfg.bmVec();
        const c0 = b.constIndex(0);
        const k_steps: usize = @intCast(cfg.stepsK());
        const pad_zeros = b.zeros(&.{ rows - cfg.bm, 256 }, .bf16);
        for (0..k_steps) |k_step| {
            const k_off = b.constIndex(@as(i64, @intCast(k_step)) * 256);
            const x_valid = b.vectorLoadShape(lhs_raw, &.{ c0, k_off }, &.{ cfg.bm, 256 });
            const x_padded = b.concatenate(&.{ x_valid, pad_zeros }, 0);
            b.vectorStoreAt(pad_buf, x_padded, &.{ c0, k_off });
        }
    }
}

fn pipelineBody(
    comptime has_lhs_scale: bool,
    comptime post_scale_kind: PostScaleKind,
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    smem_refs: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);

    const lhs_ref = refs[0].view(b, &.{ cfg.bm, cfg.in_block_size });
    const rhs_ref = refs[1].view(b, if (cfg.rhs_k_major) &.{ cfg.rhsInBlockRows(), cfg.bn } else &.{ cfg.bn, cfg.in_block_size });
    const rhs_s_win_shape: []const i64 = if (cfg.isKMajorMx4OrNvfp4())
        &.{ cfg.k_s_pad, cfg.bn }
    else if (cfg.rhs_k_major)
        &.{ cfg.k_s_pad, cfg.n_s_pad }
    else if (cfg.block_n > 1)
        &.{ cfg.n_s_pad, cfg.k_s_pad }
    else
        &.{ cfg.bn, cfg.k_s_pad };
    const rhs_s_ref = refs[2].view(b, rhs_s_win_shape);
    var ref_idx: usize = 3;
    const ls_win: ?mtt.Value = if (has_lhs_scale) blk: {
        const v = refs[ref_idx].view(b, &.{ cfg.bm, cfg.lhsScaleK128() });
        ref_idx += 1;
        break :blk v;
    } else null;
    const ps_ch_vmem: ?mtt.Value = if (post_scale_kind == .per_channel) blk: {
        const v = refs[ref_idx].view(b, &.{ cfg.postScaleChannelRows(), 128 });
        ref_idx += 1;
        break :blk v;
    } else null;
    const out_ref = refs[ref_idx].view(b, &.{ cfg.bm, cfg.bn });

    var ps_state: PostScaleState = .{
        .kind = post_scale_kind,
        .scalar_f32 = if (post_scale_kind == .scalar) b.arithBitcast(b.scalarLoad(smem_refs[0], &.{b.constIndex(0)}), .f32) else null,
        .ch_vmem = ps_ch_vmem,
        .n_tile_idx = if (post_scale_kind == .per_channel and cfg.nOut() > 1) g.n else null,
        .bn = cfg.bn,
    };

    const steps_n: usize = @intCast(cfg.stepsN());
    const has_tail = cfg.hasTail256();
    const total_steps: usize = steps_n + @intFromBool(has_tail);
    const compute_tile_n = cfg.computeTileN();
    const is_first_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, 0)) else undefined;
    const is_last_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, cfg.nIn() - 1)) else undefined;
    const c0 = b.constIndex(0);

    var compute_cfg = cfg;
    const eff_rhs_s_ref: mtt.Value = if (ctx.rhs_s_f32_scratch) |f32_scratch| blk: {
        if (!ctx.predecoded_rhs_scale_in_prologue) {
            const c0_i32 = b.constant(.i32, 0);
            var is_first_tile = b.andi(b.cmpi(.eq, g.m, c0_i32), b.cmpi(.eq, g.n, c0_i32));
            if (cfg.nIn() > 1) is_first_tile = b.andi(is_first_tile, b.cmpi(.eq, g.k, c0_i32));
            var if_pre = b.openIf(is_first_tile);
            {
                decodeRhsScaleMemrefToF32(b, cfg, rhs_s_ref, f32_scratch);
                if_pre.close();
            }
        }
        compute_cfg.rhs_scale_dtype = .f32;
        break :blk f32_scratch;
    } else rhs_s_ref;

    const rows = cfg.bmVec();
    const unpadded_m = cfg.bm < rows;
    const eff_lhs_ref: mtt.Value = if (ctx.lhs_pad_scratch) |pad_buf| blk: {
        compute_cfg.bm = rows;
        break :blk pad_buf;
    } else lhs_ref;

    const lhs_adapter: LhsAdapter = .{
        .spec = .{
            .lhs_ref = eff_lhs_ref,
            .lhs_s_ref = ls_win,
            .lhs_dtype = compute_cfg.lhs_dtype,
            .lhs_scale_dtype = compute_cfg.lhs_scale_dtype,
            .lhs_block_k = compute_cfg.lhs_block_k,
            .orig_bm = compute_cfg.bm,
            .rows = rows,
            .valid_k = compute_cfg.in_block_size,
            .capability = compute_cfg.capability,
        },
    };
    var rhs_loader = RhsLoader.init(b, compute_cfg, rhs_ref, eff_rhs_s_ref, ctx.mx4_s_f32_scratch, g.n, g.k);

    const max_acc_slots: i64 = if (cfg.capability.numAccumulators()) |acc| @intCast(acc) else 0;
    const acc_slots_per_step: i64 = @divExact(rows, cfg.capability.numSublanes());
    if (cfg.impl == .dual_mxu and !cfg.saveAcc() and @as(i64, @intCast(total_steps)) * acc_slots_per_step <= max_acc_slots) {
        b.traceStart(10, "w8a16_dot");
        const DirectEpilogue = struct {
            out_ref: mtt.Value,
            ps: *PostScaleState,
            orig_bm: i64,
            rows: i64,
            out_dtype: mtt.DType,
            unpadded_m: bool,

            pub fn store(self: @This(), builder: *mtt.Builder, n_off: i64, mult: i64, res0: mtt.Value, res1: ?mtt.Value) void {
                const c0_idx = builder.constIndex(0);
                const r0 = self.ps.apply(builder, res0, n_off, self.rows);
                if (self.unpadded_m) {
                    const s0 = builder.vectorExtractStridedSlice(r0, &.{ 0, 0 }, &.{ self.orig_bm, 256 }, &.{ 1, 1 });
                    builder.vectorStoreAt(self.out_ref, s0.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off) });
                    if (mult == 2) {
                        const r1 = self.ps.apply(builder, res1.?, n_off + 256, self.rows);
                        const s1 = builder.vectorExtractStridedSlice(r1, &.{ 0, 0 }, &.{ self.orig_bm, 256 }, &.{ 1, 1 });
                        builder.vectorStoreAt(self.out_ref, s1.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off + 256) });
                    }
                } else {
                    builder.vectorStoreAt(self.out_ref, r0.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off) });
                    if (mult == 2) {
                        const r1 = self.ps.apply(builder, res1.?, n_off + 256, self.rows);
                        builder.vectorStoreAt(self.out_ref, r1.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off + 256) });
                    }
                }
            }
        };
        quant.mxu.stagedDirectAllN(
            b,
            @intCast(compute_cfg.stepsK()),
            steps_n,
            has_tail,
            compute_cfg.n_lane_mult,
            rows,
            !compute_cfg.rhs_k_major,
            lhs_adapter,
            &rhs_loader,
            DirectEpilogue{
                .out_ref = out_ref,
                .ps = &ps_state,
                .orig_bm = cfg.bm,
                .rows = rows,
                .out_dtype = cfg.out_dtype,
                .unpadded_m = unpadded_m,
            },
        );
        b.traceStop();
        return;
    }

    var acc_unpadded: ?[]mtt.Value = if (unpadded_m)
        b.arena.allocator().alloc(mtt.Value, total_steps) catch @panic("weight_dequant acc_unpadded OOM")
    else
        null;

    for (0..total_steps) |j| {
        const is_tail = has_tail and j == steps_n;
        const tile_mult: i64 = if (is_tail) 1 else cfg.n_lane_mult;
        const tile_n = 256 * tile_mult;
        const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
        const n_off_idx = b.constIndex(n_off);

        b.traceStart(10, "w8a16_dot");
        const acc_j = computeTileFullK(b, compute_cfg, lhs_adapter, &rhs_loader, n_off, rows, tile_mult);
        b.traceStop();

        const applyTilePostScale = struct {
            fn call(builder: *mtt.Builder, ps: *PostScaleState, tile: mtt.Value, n_base: i64, r: i64, mult: i64) mtt.Value {
                if (ps.kind == .none) return tile;
                if (mult == 1) return ps.apply(builder, tile, n_base, r);
                const t0 = builder.vectorExtractStridedSlice(tile, &.{ 0, 0 }, &.{ r, 256 }, &.{ 1, 1 });
                const t1 = builder.vectorExtractStridedSlice(tile, &.{ 0, 256 }, &.{ r, 256 }, &.{ 1, 1 });
                return builder.concatenate(&.{ ps.apply(builder, t0, n_base, r), ps.apply(builder, t1, n_base + 256, r) }, 1);
            }
        }.call;

        if (cfg.saveAcc()) {
            var if_first = b.openIfElse(is_first_k, .{b.vectorTy(&.{ rows, tile_n }, .f32)});
            {
                if_first.yieldThen(.{acc_j});
            }
            {
                const prev = b.vectorLoadShape(ctx.acc_scratch.?, &.{ c0, n_off_idx }, &.{ rows, tile_n });
                if_first.yieldElse(.{b.addf(acc_j, prev)});
            }
            const total_j = if_first.results[0];

            if (unpadded_m) {
                var if_not_last = b.openIf(b.cmpi(.ne, g.k, b.constant(.i32, cfg.nIn() - 1)));
                {
                    b.vectorStoreAt(ctx.acc_scratch.?, total_j, &.{ c0, n_off_idx });
                    if_not_last.close();
                }
                acc_unpadded.?[j] = total_j;
            } else {
                var if_last = b.openIfElse(is_last_k, .{});
                {
                    const scaled = applyTilePostScale(b, &ps_state, total_j, n_off, rows, tile_mult);
                    b.vectorStoreAt(out_ref, scaled.to(cfg.out_dtype), &.{ c0, n_off_idx });
                    if_last.elseBranch();
                }
                {
                    b.vectorStoreAt(ctx.acc_scratch.?, total_j, &.{ c0, n_off_idx });
                    if_last.close();
                }
            }
        } else if (unpadded_m) {
            acc_unpadded.?[j] = applyTilePostScale(b, &ps_state, acc_j, n_off, rows, tile_mult);
        } else {
            const scaled = applyTilePostScale(b, &ps_state, acc_j, n_off, rows, tile_mult);
            b.vectorStoreAt(out_ref, scaled.to(cfg.out_dtype), &.{ c0, n_off_idx });
        }
    }

    if (acc_unpadded) |acc_n| {
        const emitUnpadded = struct {
            fn emit(builder: *mtt.Builder, c: Cfg, out_r: mtt.Value, ps: *PostScaleState, tiles: []const mtt.Value, apply_ps: bool, r: i64) void {
                var scaled_tiles = builder.arena.allocator().alloc(mtt.Value, tiles.len) catch @panic("weight_dequant OOM");
                const ctn = c.computeTileN();
                const sn: usize = @intCast(c.stepsN());
                const ht = c.hasTail256();
                for (tiles, 0..) |t, j| {
                    if (!apply_ps or ps.kind == .none) {
                        scaled_tiles[j] = t;
                    } else {
                        const mult: i64 = if (ht and j == sn) 1 else c.n_lane_mult;
                        const n_base: i64 = @as(i64, @intCast(j)) * ctn;
                        if (mult == 1) {
                            scaled_tiles[j] = ps.apply(builder, t, n_base, r);
                        } else {
                            const t0 = builder.vectorExtractStridedSlice(t, &.{ 0, 0 }, &.{ r, 256 }, &.{ 1, 1 });
                            const t1 = builder.vectorExtractStridedSlice(t, &.{ 0, 256 }, &.{ r, 256 }, &.{ 1, 1 });
                            scaled_tiles[j] = builder.concatenate(&.{ ps.apply(builder, t0, n_base, r), ps.apply(builder, t1, n_base + 256, r) }, 1);
                        }
                    }
                }
                const acc_full = if (scaled_tiles.len == 1) scaled_tiles[0] else builder.concatenate(scaled_tiles, 1);
                const acc_out = builder.vectorExtractStridedSlice(acc_full, &.{ 0, 0 }, &.{ c.bm, c.bn }, &.{ 1, 1 });
                builder.refStore(out_r, acc_out.to(c.out_dtype));
            }
        }.emit;
        if (cfg.saveAcc()) {
            var if_last = b.openIf(is_last_k);
            {
                emitUnpadded(b, cfg, out_ref, &ps_state, acc_n, true, rows);
                if_last.close();
            }
        } else {
            emitUnpadded(b, cfg, out_ref, &ps_state, acc_n, false, rows);
        }
    }
}

fn makeBody(comptime has_lhs_scale: bool, comptime ps_kind: PostScaleKind) pipeline.BodyFn {
    return struct {
        fn call(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, smem_refs: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
            return pipelineBody(has_lhs_scale, ps_kind, b, indices, refs, smem_refs, ctx_opaque);
        }
    }.call;
}

fn runImpl(comptime has_lhs_scale: bool, comptime ps_kind: PostScaleKind, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateConfig(cfg);
    std.debug.assert(cfg.hasLhsScale() == has_lhs_scale);
    std.debug.assert(cfg.post_scale_kind == ps_kind);

    const a_arena = b.arena.allocator();
    const has_batch = cfg.batch_size > 1;

    const lhs_shape: []const i64 = if (cfg.batch_inner)
        &.{ cfg.m, cfg.batch_size * cfg.k }
    else if (has_batch)
        &.{ cfg.batch_size, cfg.m, cfg.k }
    else
        &.{ cfg.m, cfg.k };
    const rhs_shape: []const i64 = if (cfg.rhs_k_major)
        (if (has_batch) &.{ cfg.batch_size, cfg.rhsKRows(), cfg.n } else &.{ cfg.rhsKRows(), cfg.n })
    else
        (if (has_batch) &.{ cfg.batch_size, cfg.n, cfg.k } else &.{ cfg.n, cfg.k });
    const out_shape: []const i64 = if (cfg.batch_inner)
        &.{ cfg.m, cfg.batch_size * cfg.n }
    else if (has_batch)
        &.{ cfg.batch_size, cfg.m, cfg.n }
    else
        &.{ cfg.m, cfg.n };

    const rhs_scale_shape: []const i64 = if (cfg.isKMajorMx4OrNvfp4())
        (if (cfg.nIn() > 1)
            (if (has_batch) &.{ cfg.batch_size, cfg.nIn(), cfg.k_s_pad, cfg.n } else &.{ cfg.nIn(), cfg.k_s_pad, cfg.n })
        else if (has_batch)
            &.{ cfg.batch_size, cfg.k_s_pad, cfg.n }
        else
            &.{ cfg.k_s_pad, cfg.n })
    else if (cfg.rhs_k_major)
        (if (has_batch) &.{ cfg.batch_size, cfg.k_s_pad, cfg.n_s_pad } else &.{ cfg.k_s_pad, cfg.n_s_pad })
    else if (cfg.block_n > 1)
        (if (has_batch) &.{ cfg.batch_size, cfg.n_s_pad, cfg.k_s_pad } else &.{ cfg.n_s_pad, cfg.k_s_pad })
    else if (cfg.nIn() > 1)
        (if (has_batch) &.{ cfg.batch_size, cfg.nIn(), cfg.n, cfg.k_s_pad } else &.{ cfg.nIn(), cfg.n, cfg.k_s_pad })
    else
        (if (has_batch) &.{ cfg.batch_size, cfg.n, cfg.k_s_pad } else &.{ cfg.n, cfg.k_s_pad });

    const lhs_block_dims: []const pipeline.BlockDim = if (has_batch and !cfg.batch_inner)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } };

    const rhs_block_dims: []const pipeline.BlockDim = if (cfg.rhs_k_major)
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.rhsInBlockRows() }, .{ .blocked = cfg.bn } } else &.{ .{ .blocked = cfg.rhsInBlockRows() }, .{ .blocked = cfg.bn } })
    else
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } } else &.{ .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } });

    const rhs_scale_block_dims: ?[]const pipeline.BlockDim = if (cfg.isKMajorMx4OrNvfp4())
        (if (cfg.nIn() > 1)
            (if (has_batch) &.{ .squeezed, .squeezed, .{ .blocked = cfg.k_s_pad }, .{ .blocked = cfg.bn } } else &.{ .squeezed, .{ .blocked = cfg.k_s_pad }, .{ .blocked = cfg.bn } })
        else if (has_batch)
            &.{ .squeezed, .{ .blocked = cfg.k_s_pad }, .{ .blocked = cfg.bn } }
        else
            &.{ .{ .blocked = cfg.k_s_pad }, .{ .blocked = cfg.bn } })
    else if (cfg.rhs_k_major)
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.k_s_pad }, .{ .blocked = cfg.n_s_pad } } else null)
    else if (cfg.block_n > 1)
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.n_s_pad }, .{ .blocked = cfg.k_s_pad } } else null)
    else if (cfg.nIn() > 1)
        (if (has_batch) &.{ .squeezed, .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } } else &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } })
    else
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } } else &.{ .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } });

    const out_block_dims: []const pipeline.BlockDim = if (has_batch and !cfg.batch_inner)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } };

    const lhs_scale_shape: []const i64 = if (!has_lhs_scale)
        &.{}
    else if (cfg.nIn() > 1)
        (if (has_batch) &.{ cfg.batch_size, cfg.nIn(), cfg.m, cfg.lhsScaleK128() } else &.{ cfg.nIn(), cfg.m, cfg.lhsScaleK128() })
    else
        (if (has_batch) &.{ cfg.batch_size, cfg.m, cfg.lhsScaleK128() } else &.{ cfg.m, cfg.lhsScaleK128() });

    const lhs_scale_block_dims: []const pipeline.BlockDim = if (!has_lhs_scale)
        &.{}
    else if (cfg.nIn() > 1)
        (if (has_batch) &.{ .squeezed, .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } } else &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } })
    else
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } } else &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } });

    const ps_ch_shape: []const i64 = &.{ cfg.postScaleChannelRows(), 128 };

    // Declare kernel arguments first so the Mosaic entry MLIR block exists before emitting allocas/constants.
    const DeclaredArgs = struct {
        lhs: mtt.Value,
        rhs: mtt.Value,
        rhs_scale: mtt.Value,
        lhs_scale: ?mtt.Value = null,
        post_scale: ?mtt.Value = null,
        out: mtt.Value,
    };
    const dargs: DeclaredArgs = if (has_lhs_scale) blk: {
        std.debug.assert(ps_kind == .none);
        const a = try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .lhs_scale = .{ .ref = .{ .shape = lhs_scale_shape, .dtype = cfg.lhs_scale_dtype, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        }, &.{}, .{ .dimension_semantics = &.{} });
        break :blk .{ .lhs = a.lhs, .rhs = a.rhs, .rhs_scale = a.rhs_scale, .lhs_scale = a.lhs_scale, .out = a.out };
    } else switch (ps_kind) {
        .none => blk: {
            const a = try b.declareArgsOpts(.{
                .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
                .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
                .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
                .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            }, &.{}, .{ .dimension_semantics = &.{} });
            break :blk .{ .lhs = a.lhs, .rhs = a.rhs, .rhs_scale = a.rhs_scale, .out = a.out };
        },
        .scalar => blk: {
            const a = try b.declareArgsOpts(.{
                .post_scale = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
                .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
                .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
                .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
                .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            }, &.{}, .{ .dimension_semantics = &.{}, .scalar_prefetch = 1 });
            break :blk .{ .lhs = a.lhs, .rhs = a.rhs, .rhs_scale = a.rhs_scale, .post_scale = a.post_scale, .out = a.out };
        },
        .per_channel => blk: {
            const a = try b.declareArgsOpts(.{
                .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
                .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
                .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
                .post_scale = .{ .ref = .{ .shape = ps_ch_shape, .dtype = .f32, .memory_space = .hbm } },
                .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            }, &.{}, .{ .dimension_semantics = &.{} });
            break :blk .{ .lhs = a.lhs, .rhs = a.rhs, .rhs_scale = a.rhs_scale, .post_scale = a.post_scale, .out = a.out };
        },
    };

    const acc_scratch: ?mtt.Value = if (cfg.saveAcc()) b.memRefAlloca(&.{ cfg.bmVec(), cfg.bn }, .f32, .vmem) else null;
    const rhs_s_f32_scratch: ?mtt.Value = if (canPredecodeRhsScale(cfg))
        b.memRefAlloca(if (cfg.rhs_k_major) &.{ cfg.k_s_pad, cfg.n_s_pad } else &.{ cfg.n_s_pad, cfg.k_s_pad }, .f32, .vmem)
    else
        null;
    const mx4_s_f32_scratch: ?mtt.Value = if (cfg.isKMajorMx4OrNvfp4() and cfg.block_k == 32 and !cfg.weight_encoding.isInt())
        b.memRefAlloca(&.{ 32, 256 * cfg.n_lane_mult }, .f32, .vmem)
    else
        null;
    const predecoded_rhs_scale_in_prologue = (!has_batch and rhs_s_f32_scratch != null);
    const lhs_pad_scratch: ?mtt.Value = if (!has_batch and cfg.nBatch() == 1 and cfg.nIn() == 1 and cfg.bm < cfg.bmVec())
        b.memRefAlloca(&.{ cfg.bmVec(), cfg.in_block_size }, .bf16, .vmem)
    else
        null;
    const has_prologue = predecoded_rhs_scale_in_prologue or lhs_pad_scratch != null;

    const ctx = a_arena.create(PipeCtx) catch @panic("weight_dequant PipeCtx OOM");
    ctx.* = .{
        .cfg = cfg,
        .acc_scratch = acc_scratch,
        .rhs_s_f32_scratch = rhs_s_f32_scratch,
        .mx4_s_f32_scratch = mx4_s_f32_scratch,
        .lhs_pad_scratch = lhs_pad_scratch,
        .predecoded_rhs_scale_in_prologue = predecoded_rhs_scale_in_prologue,
    };

    var grid: stdx.BoundedArray(mtt.Value, 4) = .empty;
    if (has_batch) grid.appendAssumeCapacity(b.constant(.i32, cfg.batch_size));
    if (cfg.nBatch() > 1) grid.appendAssumeCapacity(b.constant(.i32, cfg.nBatch()));
    grid.appendAssumeCapacity(b.constant(.i32, cfg.nOut()));
    if (cfg.nIn() > 1) grid.appendAssumeCapacity(b.constant(.i32, cfg.nIn()));

    const lhs_spec = pipeline.PipeSpec{
        .full_shape = lhs_shape,
        .dtype = cfg.lhs_dtype,
        .block_shape = lhs_block_dims,
        .index_map = lhsIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = if (has_batch or cfg.nBatch() > 1 or cfg.nIn() > 1) 2 else null,
    };
    const rhs_spec = pipeline.PipeSpec{
        .full_shape = rhs_shape,
        .dtype = cfg.rhs_dtype,
        .block_shape = rhs_block_dims,
        .index_map = rhsIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 3,
    };
    const rhs_scale_spec = pipeline.PipeSpec{
        .full_shape = rhs_scale_shape,
        .dtype = cfg.rhs_scale_dtype,
        .block_shape = rhs_scale_block_dims,
        .index_map = if (rhs_scale_block_dims != null) rhsScaleIndexMap else null,
        .index_map_ctx = ctx,
        .buffer_count = if (rhs_scale_block_dims != null) 2 else 1,
    };
    const out_spec = pipeline.PipeSpec{
        .full_shape = out_shape,
        .dtype = cfg.out_dtype,
        .block_shape = out_block_dims,
        .index_map = outIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 2,
    };

    const body_fn = makeBody(has_lhs_scale, ps_kind);

    if (has_lhs_scale) {
        const lhs_scale_spec = pipeline.PipeSpec{
            .full_shape = lhs_scale_shape,
            .dtype = cfg.lhs_scale_dtype,
            .block_shape = lhs_scale_block_dims,
            .index_map = lhsScaleIndexMap,
            .index_map_ctx = ctx,
            .buffer_count = if (has_batch or cfg.nBatch() > 1 or cfg.nIn() > 1) 2 else null,
        };
        try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.rhs_scale, dargs.lhs_scale.?, dargs.out }, &.{}, .{
            .body = body_fn,
            .body_ctx = ctx,
            .prologue = if (has_prologue) pipelinePrologue else null,
            .grid = grid.constSlice(),
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec, lhs_scale_spec },
            .out_specs = &.{out_spec},
        });
        return;
    }

    switch (ps_kind) {
        .none => try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.rhs_scale, dargs.out }, &.{}, .{
            .body = body_fn,
            .body_ctx = ctx,
            .prologue = if (has_prologue) pipelinePrologue else null,
            .grid = grid.constSlice(),
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec },
            .out_specs = &.{out_spec},
        }),
        .scalar => try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.rhs_scale, dargs.out }, &.{dargs.post_scale.?}, .{
            .body = body_fn,
            .body_ctx = ctx,
            .prologue = if (has_prologue) pipelinePrologue else null,
            .grid = grid.constSlice(),
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec },
            .out_specs = &.{out_spec},
        }),
        .per_channel => {
            const ps_spec = pipeline.PipeSpec{
                .full_shape = ps_ch_shape,
                .dtype = .f32,
                .block_shape = null,
                .index_map = null,
                .index_map_ctx = ctx,
                .buffer_count = 1,
            };
            try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.rhs_scale, dargs.post_scale.?, dargs.out }, &.{}, .{
                .body = body_fn,
                .body_ctx = ctx,
                .prologue = if (has_prologue) pipelinePrologue else null,
                .grid = grid.constSlice(),
                .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec, ps_spec },
                .out_specs = &.{out_spec},
            });
        },
    }
}

pub fn run(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, .none, b, cfg);
}

pub fn runPreQuant(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(true, .none, b, cfg);
}

pub fn runPostScaleScalar(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, .scalar, b, cfg);
}

pub fn runPostScaleChannel(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, .per_channel, b, cfg);
}

pub const Kernel = mtt_kernel.Kernel(Cfg, .{
    .name = "weight_dequant",
    .inputs = &.{ "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = run,
});

pub const PreQuantKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "weight_dequant_prequant",
    .inputs = &.{ "lhs", "rhs", "lhs_scale", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runPreQuant,
});

pub const PostScaleScalarKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "weight_dequant_ps_scalar",
    .inputs = &.{ "post_scale", "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runPostScaleScalar,
});

pub const PostScaleChannelKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "weight_dequant_ps_channel",
    .inputs = &.{ "lhs", "rhs", "rhs_scale", "post_scale" },
    .outputs = &.{"out"},
    .run = runPostScaleChannel,
});

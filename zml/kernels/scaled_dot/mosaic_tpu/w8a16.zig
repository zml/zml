const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;
const blockwise = @import("blockwise_fp8.zig");

pub const Cfg = struct {
    batch_size: i64 = 1,
    m: i64,
    n: i64,
    k: i64,
    bm: i64 = 0,
    bn: i64,
    in_block_size: i64,
    block_n: i64,
    block_k: i64,
    n_s_pad: i64,
    k_s_pad: i64,
    n_lane_mult: i64 = 2,
    depth: i64 = 3,
    split_rhs_dma: i64 = 1,
    lhs_dtype: mtt.DType = .bf16,
    rhs_dtype: mtt.DType = .f8e4m3fn,
    rhs_scale_dtype: mtt.DType = .i8,
    lhs_scale_dtype: mtt.DType = .f32,
    out_dtype: mtt.DType = .bf16,
    lhs_scale_mode: blockwise.LhsScaleMode = .online,
    lhs_block_k: i64 = 0,
    impl: blockwise.KernelImpl = .dual_mxu,
    vmem_limit_bytes: i64 = 48 * 1024 * 1024,

    pub fn hasLhsScale(self: Cfg) bool {
        return self.lhs_scale_mode != .online;
    }

    pub fn bmVec(self: Cfg) i64 {
        const align_rows: i64 = if (dtypeBytes(self.lhs_dtype) == 1 or (self.hasLhsScale() and dtypeBytes(self.lhs_scale_dtype) == 1)) 32 else 16;
        return blockwise.alignUp(self.m, align_rows);
    }

    pub fn perTensorLhsScaleRows(self: Cfg) i64 {
        return sublaneTile(dtypeBytes(self.lhs_scale_dtype));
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

    pub fn kBlocks256(self: Cfg) i64 {
        return @divExact(self.k, 256);
    }

    pub fn computeTileN(self: Cfg) i64 {
        return 256 * self.n_lane_mult;
    }

    pub fn stepsN(self: Cfg) i64 {
        return @divExact(self.bn, self.computeTileN());
    }

    pub fn saveAcc(self: Cfg) bool {
        return self.nIn() > 1;
    }

    pub fn lhsScaleK128(self: Cfg) i64 {
        std.debug.assert(self.lhs_block_k > 0);
        return blockwise.alignUp(@divExact(self.in_block_size, self.lhs_block_k), 128);
    }

    pub fn decodeLhsScaleK128(self: Cfg) i64 {
        std.debug.assert(self.lhs_block_k > 0);
        return blockwise.alignUp(@divExact(self.k, self.lhs_block_k), 128);
    }
};

fn dtypeBytes(dt: mtt.DType) i64 {
    return switch (dt) {
        .f8e4m3fn, .f8e5m2, .f8e8m0, .i8 => 1,
        .bf16, .f16, .i16 => 2,
        .f32, .i32 => 4,
        else => 4,
    };
}

fn sublaneTile(elem_bytes: i64) i64 {
    return 8 * @max(@as(i64, 1), @divExact(@as(i64, 4), elem_bytes));
}

fn isSupportedScaleDtype(dt: mtt.DType) bool {
    return dt == .f32 or dt == .bf16 or dt == .f8e8m0 or dt == .i8;
}

fn validateCommon(cfg: Cfg) void {
    std.debug.assert(cfg.batch_size >= 1);
    std.debug.assert(cfg.m > 0 and cfg.n > 0 and cfg.k > 0);
    std.debug.assert(@mod(cfg.k, 256) == 0);
    std.debug.assert(@mod(cfg.in_block_size, 256) == 0);
    std.debug.assert(@mod(cfg.k, cfg.in_block_size) == 0);
    std.debug.assert(cfg.block_n == 1 or cfg.block_n == 32 or cfg.block_n == 128);
    std.debug.assert(cfg.block_k == 32 or cfg.block_k == 128);
    std.debug.assert(cfg.n_lane_mult == 1 or cfg.n_lane_mult == 2);
    std.debug.assert(@mod(cfg.bn, cfg.computeTileN()) == 0);
    std.debug.assert(@mod(cfg.n, cfg.bn) == 0);
    std.debug.assert(isSupportedScaleDtype(cfg.rhs_scale_dtype));
    std.debug.assert(cfg.out_dtype == .bf16 or cfg.out_dtype == .f32);
    if (cfg.hasLhsScale()) {
        std.debug.assert(cfg.lhs_dtype == .f8e4m3fn or cfg.lhs_dtype == .f8e5m2);
        std.debug.assert(isSupportedScaleDtype(cfg.lhs_scale_dtype));
        if (cfg.lhs_scale_mode == .per_block) {
            std.debug.assert(cfg.lhs_block_k == 32 or cfg.lhs_block_k == 128 or (cfg.lhs_block_k >= 256 and @mod(cfg.lhs_block_k, 256) == 0));
            std.debug.assert(@mod(cfg.in_block_size, cfg.lhs_block_k) == 0);
        }
    } else {
        std.debug.assert(cfg.lhs_dtype == .bf16 or cfg.lhs_dtype == .f32 or cfg.lhs_dtype == .f8e4m3fn or cfg.lhs_dtype == .f8e5m2);
    }
}

pub fn validatePrefillConfig(cfg: Cfg) void {
    validateCommon(cfg);
    std.debug.assert(cfg.bm >= 8 and @mod(cfg.bm, 8) == 0 and cfg.bm <= 1024);
    std.debug.assert(@mod(cfg.m, cfg.bm) == 0);
    const lhs_rows_req = sublaneTile(dtypeBytes(cfg.lhs_dtype));
    std.debug.assert(@mod(cfg.bm, lhs_rows_req) == 0);
    const out_rows_req = sublaneTile(dtypeBytes(cfg.out_dtype));
    std.debug.assert(@mod(cfg.bm, out_rows_req) == 0);
}

pub fn validateDecodeConfig(cfg: Cfg) void {
    validateCommon(cfg);
    std.debug.assert(cfg.batch_size == 1);
    std.debug.assert(cfg.m <= 288);
    std.debug.assert(cfg.in_block_size == cfg.k);
    std.debug.assert(cfg.depth >= 2 and cfg.depth <= 3);
    std.debug.assert(cfg.split_rhs_dma == 1 or cfg.split_rhs_dma == 2);
    if (cfg.split_rhs_dma == 2) std.debug.assert(@mod(cfg.bn, 256) == 0 and cfg.bn >= 512);
}

/// Decodes a 2D VMEM vector `<rows x cols x dt>` into `<rows x cols x f32>`.
/// For `.f8e8m0` / `.i8`, uses `tpu.bitcast(.i8)` + unsigned `arith.extui(..., .i32)` + `shli 23` +
/// exact E8M0 edge selection (`0 -> 1 << 22` i.e. `2^-127`, `255 -> 0x7fc0_0000` i.e. `NaN`) -> `bitCast(.f32)`.
pub fn decodeScaleVecToF32(b: *mtt.Builder, vec: mtt.Value, shape: []const i64, dt: mtt.DType) mtt.Value {
    return switch (dt) {
        .f32 => vec,
        .bf16, .f16 => b.arithExtf(vec, .f32),
        .f8e8m0, .i8 => blk: {
            const as_i8 = if (dt == .f8e8m0) b.bitCast(vec, .i8) else vec;
            const exp_u32 = b.extui(as_i8, .i32);
            const normal_bits = b.shli(exp_u32, b.splat(@as(i32, 23), shape, .i32));
            const is_zero = b.cmpi(.eq, exp_u32, b.zeros(shape, .i32));
            const with_zero = b.select(is_zero, b.splat(@as(i32, 1 << 22), shape, .i32), normal_bits);
            const is_255 = b.cmpi(.eq, exp_u32, b.splat(@as(i32, 255), shape, .i32));
            const bits = b.select(is_255, b.splat(@as(i32, 0x7fc0_0000), shape, .i32), with_zero);
            break :blk b.bitCast(bits, .f32);
        },
        else => @panic("w8a16.decodeScaleVecToF32: unsupported scale dtype"),
    };
}

/// Extracts column `lane_i32` (`0..127`) from `<rows x 128 x f32>` and broadcasts to `<rows x cols x f32>`
/// without `xir.broadcast_in_sublanes`.
fn extractLaneAndBroadcastVal(b: *mtt.Builder, src_128: mtt.Value, lane_i32: mtt.Value, rows: i64, cols: i64) mtt.Value {
    const mask = b.cmpi(
        .eq,
        b.iota(&.{ rows, 128 }, .i32, &.{1}),
        b.splat(lane_i32, &.{ rows, 128 }, .i32),
    );
    const masked = b.select(mask, src_128, b.zeros(&.{ rows, 128 }, .f32));
    const col_1d = b.multiReduction(.add, masked, b.zeros(&.{rows}, .f32), &.{1});
    const col_2d = b.shapeCast(col_1d, &.{ rows, 1 });
    return b.broadcastTo(col_2d, &.{ rows, cols });
}

/// Expands `<rows x 128 x f32>` across 256 K-columns for `block_k == 32` or `block_k == 128`,
/// starting at `col_off_in_128` (`0..120` for `bk=32`, `0..126` for `bk=128`).
fn expandScaleCols128To256(
    b: *mtt.Builder,
    s_128: mtt.Value,
    rows: i64,
    col_off_in_128: mtt.Value,
    block_k: i64,
    hoisted_grp_32: ?mtt.Value,
) mtt.Value {
    if (block_k == 32) {
        const grp = hoisted_grp_32 orelse b.shrsi(
            b.iota(&.{ rows, 128 }, .i32, &.{1}),
            b.splat(@as(i32, 5), &.{ rows, 128 }, .i32),
        );
        const idx_lo = b.addi(grp, b.splat(col_off_in_128, &.{ rows, 128 }, .i32));
        const idx_hi = b.addi(idx_lo, b.splat(@as(i32, 4), &.{ rows, 128 }, .i32));
        const half0 = b.dynamicGather(s_128, idx_lo, &.{1});
        const half1 = b.dynamicGather(s_128, idx_hi, &.{1});
        return b.concatenate(&.{ half0, half1 }, 1);
    }
    std.debug.assert(block_k == 128);
    const half0 = b.dynamicGather(s_128, b.splat(col_off_in_128, &.{ rows, 128 }, .i32), &.{1});
    const half1 = b.dynamicGather(s_128, b.splat(b.addi(col_off_in_128, b.constant(.i32, 1)), &.{ rows, 128 }, .i32), &.{1});
    return b.concatenate(&.{ half0, half1 }, 1);
}

fn canPredecodeRhsScale(cfg: Cfg) bool {
    return cfg.block_n > 1 and cfg.rhs_scale_dtype != .f32 and (cfg.n_s_pad * cfg.k_s_pad * 4 <= 4 * 1024 * 1024);
}

fn decodeRhsScaleMemrefToF32(b: *mtt.Builder, cfg: Cfg, src_ref: mtt.Value, dst_f32_ref: mtt.Value) void {
    const scale_bytes = dtypeBytes(cfg.rhs_scale_dtype);
    const load_rows = sublaneTile(scale_bytes);
    var r_s: i64 = 0;
    while (r_s < cfg.n_s_pad) : (r_s += load_rows) {
        var c_s: i64 = 0;
        while (c_s < cfg.k_s_pad) : (c_s += 128) {
            const raw = b.vectorLoadShape(src_ref, &.{ b.constIndex(r_s), b.constIndex(c_s) }, &.{ load_rows, 128 });
            const f32_v = decodeScaleVecToF32(b, raw, &.{ load_rows, 128 }, cfg.rhs_scale_dtype);
            b.vectorStoreAt(dst_f32_ref, f32_v, &.{ b.constIndex(r_s), b.constIndex(c_s) });
        }
    }
}

const DequantHoist = struct {
    grp_32: ?mtt.Value = null,
    row_idx_256: ?mtt.Value = null,
    load_rows: i64,
};

fn initDequantHoist(b: *mtt.Builder, cfg: Cfg) DequantHoist {
    const scale_bytes = dtypeBytes(cfg.rhs_scale_dtype);
    const load_rows: i64 = if (cfg.block_n == 1) 256 else sublaneTile(scale_bytes);
    const effective_rows: i64 = if (cfg.block_n > 1) @min(load_rows, 8) else load_rows;
    const grp_32: ?mtt.Value = if (cfg.block_k == 32)
        b.shrsi(b.iota(&.{ effective_rows, 128 }, .i32, &.{1}), b.splat(@as(i32, 5), &.{ effective_rows, 128 }, .i32))
    else
        null;
    const row_idx_256: ?mtt.Value = switch (cfg.block_n) {
        1, 32 => null,
        128 => b.shrsi(b.iota(&.{ 256, 256 }, .i32, &.{0}), b.splat(@as(i32, 7), &.{ 256, 256 }, .i32)),
        else => unreachable,
    };
    return .{
        .grp_32 = grp_32,
        .row_idx_256 = row_idx_256,
        .load_rows = load_rows,
    };
}

/// Loads & dequantizes one `[256, 256]` RHS tile from `rhs_ref` + `rhs_s_ref` into `<256 x 256 x bf16>`.
fn dequantRhsTileBf16(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs_ref: mtt.Value,
    rhs_s_ref: mtt.Value,
    n_tile_idx: mtt.Value, // runtime N-tile index in `0..nOut()-1`
    n_off_local: i64, // compile-time offset inside `bn`: `0, 256, 512, ...`
    k_off: i64, // compile-time offset inside `in_block_size`: `k_step * 256`
    k_tile_idx: mtt.Value, // runtime K-tile index in `0..nIn()-1` (or constant 0 if nIn==1)
    k_step: usize, // compile-time step in `0..stepsK()-1`
    hoist: DequantHoist,
    mxfp8_cached_s128: ?*?mtt.Value,
) mtt.Value {
    _ = extractLaneAndBroadcastVal;
    const rhs_fp8 = b.vectorLoadShape(rhs_ref, &.{ b.constIndex(n_off_local), b.constIndex(k_off) }, &.{ 256, 256 });
    const k_s_per_step: i64 = @divExact(256, cfg.block_k); // 8 for bk=32, 2 for bk=128
    const load_rows = hoist.load_rows;
    const c0_idx = b.constIndex(0);

    var s_128_f32: mtt.Value = undefined;
    var col_off_in_128: mtt.Value = undefined;
    var row_off_in_vec: ?mtt.Value = null;

    if (cfg.block_n == 1) {
        // `rhs_s_ref` is `[bn, k_s_pad]` (windowed by `bn` and `in_block_size`).
        const k_s_local: i64 = @as(i64, @intCast(k_step)) * k_s_per_step;
        const col_base: i64 = @divFloor(k_s_local, 128) * 128;
        if (mxfp8_cached_s128) |slot| {
            if (@mod(k_step, 16) == 0 or slot.* == null) {
                const s_128_raw = b.vectorLoadShape(
                    rhs_s_ref,
                    &.{ b.constIndex(n_off_local), b.constIndex(col_base) },
                    &.{ 256, 128 },
                );
                slot.* = decodeScaleVecToF32(b, s_128_raw, &.{ 256, 128 }, cfg.rhs_scale_dtype);
            }
            s_128_f32 = slot.*.?;
        } else {
            const s_128_raw = b.vectorLoadShape(
                rhs_s_ref,
                &.{ b.constIndex(n_off_local), b.constIndex(col_base) },
                &.{ 256, 128 },
            );
            s_128_f32 = decodeScaleVecToF32(b, s_128_raw, &.{ 256, 128 }, cfg.rhs_scale_dtype);
        }
        col_off_in_128 = b.constant(.i32, @mod(k_s_local, 128));
    } else {
        // Compact unexpanded `[n_s_pad, k_s_pad]` scale tensor in VMEM (already `.f32` when pre-decoded).
        const n_s_per_bn: i64 = @divExact(cfg.bn, cfg.block_n);
        const n_s_local: i64 = @divExact(n_off_local, cfg.block_n);
        const n_s_start = b.addi(
            b.muli(n_tile_idx, b.constant(.i32, n_s_per_bn)),
            b.constant(.i32, n_s_local),
        );
        const row_base: mtt.Value = if (cfg.block_n == 32 and load_rows == 8) blk: {
            // `bn % 256 == 0` => `n_s_per_bn % 8 == 0` and `n_s_local % 8 == 0`, so `n_s_start % 8 == 0`.
            break :blk b.assumeMultiple(n_s_start, 8);
        } else blk: {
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
            const k_s_start = b.addi(
                b.muli(k_tile_idx, b.constant(.i32, k_s_per_in_blk)),
                b.constant(.i32, @as(i64, @intCast(k_step)) * k_s_per_step),
            );
            const c128 = b.constant(.i32, 128);
            col_off_in_128 = b.remui(k_s_start, c128);
            break :blk b.assumeMultiple(b.muli(b.divui(k_s_start, c128), c128), 128);
        };

        const s_slice = b.memRefSlice(rhs_s_ref, &.{ row_base, col_base }, &.{ load_rows, 128 }, &.{});
        const s_128_raw = b.vectorLoadShape(s_slice, &.{ c0_idx, c0_idx }, &.{ load_rows, 128 });
        const s_raw_f32 = decodeScaleVecToF32(b, s_128_raw, &.{ load_rows, 128 }, cfg.rhs_scale_dtype);
        s_128_f32 = if (load_rows > 8) blk: {
            // Narrow `<load_rows x 128 x f32>` (`16` or `32` rows) to a single `<8 x 128 x f32>` sublane chunk
            // (1 VREG along dim 0) so Tier B (`block_n=32`) and `dynamicGather` (`block_n=128`) never see >1 VREG.
            const num_chunks: usize = @divExact(@as(usize, @intCast(load_rows)), 8);
            const chunk_idx = b.shrsi(row_off_in_vec.?, b.constant(.i32, 3));
            var chosen = b.vectorExtractStridedSlice(s_raw_f32, &.{ 0, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
            for (1..num_chunks) |c| {
                const chunk_c = b.vectorExtractStridedSlice(s_raw_f32, &.{ @as(i64, @intCast(c)) * 8, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                const is_c = b.cmpi(.eq, chunk_idx, b.constant(.i32, @as(i32, @intCast(c))));
                chosen = b.select(is_c, chunk_c, chosen);
            }
            row_off_in_vec = if (cfg.block_n == 32)
                null
            else
                b.andi(row_off_in_vec.?, b.constant(.i32, 7));
            break :blk chosen;
        } else s_raw_f32;
    }

    const effective_rows: i64 = if (cfg.block_n > 1) @min(load_rows, 8) else load_rows;
    const s_256_f32 = expandScaleCols128To256(b, s_128_f32, effective_rows, col_off_in_128, cfg.block_k, hoist.grp_32);

    const scale_256: mtt.Value = if (cfg.block_n == 1)
        s_256_f32
    else if (row_off_in_vec == null and cfg.block_n == 32) blk: {
        // Tier B: 8x vectorExtractStridedSlice<1x256> + broadcastTo<32x256> + concat (zero 256x256 index VREGs).
        var chunks: [8]mtt.Value = undefined;
        for (0..8) |r| {
            const row_r = b.vectorExtractStridedSlice(s_256_f32, &.{ @intCast(r), 0 }, &.{ 1, 256 }, &.{ 1, 1 });
            chunks[r] = b.broadcastTo(row_r, &.{ 32, 256 });
        }
        break :blk b.concatenate(&chunks, 0);
    } else blk: {
        const base_idx = hoist.row_idx_256.?;
        const row_idx = if (row_off_in_vec) |roff|
            b.addi(base_idx, b.splat(roff, &.{ 256, 256 }, .i32))
        else
            base_idx;
        break :blk b.dynamicGather(s_256_f32, row_idx, &.{0});
    };

    const rhs_f32 = b.arithExtf(rhs_fp8, .f32);
    const rhs_scaled = b.mulf(rhs_f32, scale_256);
    return b.arithTruncf(rhs_scaled, .bf16);
}

/// Loads (and dequantizes if `.f32` or pre-quantized FP8) `<rows x 256 x bf16>` LHS tile for `k_step`.
fn loadLhsTileBf16(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_ref: mtt.Value,
    lhs_s_ref: ?mtt.Value,
    k_tile_idx: mtt.Value,
    k_step: usize,
    k_off: i64,
    rows: i64,
) mtt.Value {
    const c0 = b.constIndex(0);
    const x_raw = b.vectorLoadShape(lhs_ref, &.{ c0, b.constIndex(k_off) }, &.{ rows, 256 });
    if (cfg.lhs_dtype == .bf16) return x_raw;
    if (cfg.lhs_dtype == .f32) return b.arithTruncf(x_raw, .bf16);

    // Pre-quantized FP8 LHS (`f8e4m3fn` or `f8e5m2`).
    const x_f32 = b.arithExtf(x_raw, .f32);
    if (!cfg.hasLhsScale()) {
        return b.arithTruncf(x_f32, .bf16);
    }

    const ls_win = lhs_s_ref.?;
    const scale_256: mtt.Value = switch (cfg.lhs_scale_mode) {
        .online => unreachable,
        .per_tensor => blk: {
            const pt_rows = cfg.perTensorLhsScaleRows();
            const s_pt_128 = b.vectorLoadShape(ls_win, &.{ c0, c0 }, &.{ pt_rows, 128 });
            const s_pt_128_f32 = decodeScaleVecToF32(b, s_pt_128, &.{ pt_rows, 128 }, cfg.lhs_scale_dtype);
            const s_rows = if (rows == pt_rows) s_pt_128_f32 else b.repeat(s_pt_128_f32, 0, @intCast(@divExact(rows, pt_rows)));
            break :blk b.repeat(s_rows, 1, 2);
        },
        .per_row => blk: {
            const s_128 = b.vectorLoadShape(ls_win, &.{ c0, c0 }, &.{ rows, 128 });
            const s_128_f32 = decodeScaleVecToF32(b, s_128, &.{ rows, 128 }, cfg.lhs_scale_dtype);
            break :blk b.repeat(s_128_f32, 1, 2);
        },
        .per_block => blk: {
            if (cfg.lhs_block_k < 256) {
                const k_s_per_step = @divExact(256, cfg.lhs_block_k);
                const k_s_local = @as(i64, @intCast(k_step)) * k_s_per_step;
                const col_base = @divFloor(k_s_local, 128) * 128;
                const col_off = b.constant(.i32, @mod(k_s_local, 128));
                const s_128 = b.vectorLoadShape(ls_win, &.{ c0, b.constIndex(col_base) }, &.{ rows, 128 });
                const s_128_f32 = decodeScaleVecToF32(b, s_128, &.{ rows, 128 }, cfg.lhs_scale_dtype);
                break :blk expandScaleCols128To256(b, s_128_f32, rows, col_off, cfg.lhs_block_k, null);
            }
            const steps_per_ls_blk = @divExact(cfg.lhs_block_k, 256);
            const ls_idx = @divFloor(@as(i64, @intCast(k_step)), steps_per_ls_blk);
            const col_base = @divFloor(ls_idx, 128) * 128;
            const lane: i32 = @intCast(@mod(ls_idx, 128));
            const s_128 = b.vectorLoadShape(ls_win, &.{ c0, b.constIndex(col_base) }, &.{ rows, 128 });
            const s_128_f32 = decodeScaleVecToF32(b, s_128, &.{ rows, 128 }, cfg.lhs_scale_dtype);
            break :blk blockwise.extractLaneAndBroadcast(b, s_128_f32, lane, rows, 256);
        },
    };
    _ = k_tile_idx;
    return b.arithTruncf(b.mulf(x_f32, scale_256), .bf16);
}

/// Runs the full `k = 256` K-loop inside hardware FP32 MXU accumulators (`dual_mxu` or `tpu_matmul`),
/// accumulating across all `steps_k` iterations with zero intermediate drains.
fn computeTileFullK(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_ref: mtt.Value,
    lhs_s_ref: ?mtt.Value,
    rhs_ref: mtt.Value,
    rhs_s_ref: mtt.Value,
    n_tile_idx: mtt.Value,
    k_tile_idx: mtt.Value,
    n_off_local: i64,
    rows: i64,
) mtt.Value {
    const steps_k: usize = @intCast(cfg.stepsK());
    const compute_tile_n = cfg.computeTileN();
    const hoist = initDequantHoist(b, cfg);

    if (cfg.impl == .tpu_matmul) {
        const dnums = b.dotDimensionNumbers(&.{1}, &.{1}, &.{0}, &.{0}, &.{ 0, 0, 1, 0 }, &.{}, &.{});
        var acc = b.zeros(&.{ rows, compute_tile_n }, .f32);
        var mxfp8_cache0: ?mtt.Value = null;
        var mxfp8_cache1: ?mtt.Value = null;
        for (0..steps_k) |k_step| {
            const k_off: i64 = @intCast(k_step * 256);
            const lhs_k = loadLhsTileBf16(b, cfg, lhs_ref, lhs_s_ref, k_tile_idx, k_step, k_off, rows);
            const rhs_k: mtt.Value = if (cfg.n_lane_mult == 1)
                dequantRhsTileBf16(b, cfg, rhs_ref, rhs_s_ref, n_tile_idx, n_off_local, k_off, k_tile_idx, k_step, hoist, if (cfg.block_n == 1) &mxfp8_cache0 else null)
            else blk: {
                const r0 = dequantRhsTileBf16(b, cfg, rhs_ref, rhs_s_ref, n_tile_idx, n_off_local, k_off, k_tile_idx, k_step, hoist, if (cfg.block_n == 1) &mxfp8_cache0 else null);
                const r1 = dequantRhsTileBf16(b, cfg, rhs_ref, rhs_s_ref, n_tile_idx, n_off_local + 256, k_off, k_tile_idx, k_step, hoist, if (cfg.block_n == 1) &mxfp8_cache1 else null);
                break :blk b.concatenate(&.{ r0, r1 }, 0);
            };
            acc = b.matmulOpts(lhs_k, rhs_k, acc, .{ .dimension_numbers = dnums });
        }
        return acc;
    }

    // Explicit `dual_mxu` (or single-MXU 0 when `n_lane_mult == 1`):
    // `matmulPushRhs(.transpose = true)` + `matmulAccLhs` across ALL `steps_k`, single `matmulPop`.
    const out_vmem = b.memRefAlloca(&.{ rows, compute_tile_n }, .f32, .vmem);
    const region = b.openRegion();
    {
        const acc0 = b.allocAcc(.{ rows, 256 }, .f32, 0);
        const acc1 = if (cfg.n_lane_mult == 2) b.allocAcc(.{ rows, 256 }, .f32, 1) else undefined;
        var mxfp8_cache0: ?mtt.Value = null;
        var mxfp8_cache1: ?mtt.Value = null;

        const rhs0_first = dequantRhsTileBf16(b, cfg, rhs_ref, rhs_s_ref, n_tile_idx, n_off_local, 0, k_tile_idx, 0, hoist, if (cfg.block_n == 1) &mxfp8_cache0 else null);
        b.matmulPushRhs(rhs0_first, 0, .{ .staging_register = 0, .transpose = true });
        if (cfg.n_lane_mult == 2) {
            const rhs1_first = dequantRhsTileBf16(b, cfg, rhs_ref, rhs_s_ref, n_tile_idx, n_off_local + 256, 0, k_tile_idx, 0, hoist, if (cfg.block_n == 1) &mxfp8_cache1 else null);
            b.matmulPushRhs(rhs1_first, 1, .{ .staging_register = 0, .transpose = true });
        }

        for (0..steps_k) |k_step| {
            const k_off: i64 = @intCast(k_step * 256);
            const reg_cur: i32 = @intCast(k_step % 2);
            const lhs_k = loadLhsTileBf16(b, cfg, lhs_ref, lhs_s_ref, k_tile_idx, k_step, k_off, rows);

            if (k_step + 1 < steps_k) {
                const k_next_off: i64 = @intCast((k_step + 1) * 256);
                const reg_next: i32 = @intCast((k_step + 1) % 2);
                const rhs0_next = dequantRhsTileBf16(b, cfg, rhs_ref, rhs_s_ref, n_tile_idx, n_off_local, k_next_off, k_tile_idx, k_step + 1, hoist, if (cfg.block_n == 1) &mxfp8_cache0 else null);
                b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = true });
                if (cfg.n_lane_mult == 2) {
                    const rhs1_next = dequantRhsTileBf16(b, cfg, rhs_ref, rhs_s_ref, n_tile_idx, n_off_local + 256, k_next_off, k_tile_idx, k_step + 1, hoist, if (cfg.block_n == 1) &mxfp8_cache1 else null);
                    b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = true });
                }
            }

            b.matmulAccLhs(acc0, lhs_k, .{ .load_staged_rhs = reg_cur });
            if (cfg.n_lane_mult == 2) {
                b.matmulAccLhs(acc1, lhs_k, .{ .load_staged_rhs = reg_cur });
            }
        }

        const res0 = b.matmulPop(acc0);
        if (cfg.n_lane_mult == 2) {
            const res1 = b.matmulPop(acc1);
            b.refStore(out_vmem, b.concatenate(&.{ res0, res1 }, 1));
        } else {
            b.refStore(out_vmem, res0);
        }
    }
    b.closeRegion(region);
    return b.refLoad(out_vmem);
}

// ============================================================================
// Prefill / General Pipeline Kernel (`M > 288` or `batch_size > 1`)
// ============================================================================

const PipeCtx = struct {
    cfg: Cfg,
    acc_scratch: ?mtt.Value,
    rhs_s_f32_scratch: ?mtt.Value = null,
};

fn winRef(b: *mtt.Builder, rw: pipeline.RefWindow, shape: []const i64) mtt.Value {
    const buf = rw.buf.?;
    const slot = rw.slot orelse return buf;
    const a = b.arena.allocator();
    const rank = shape.len + 1;
    const base = a.alloc(mtt.Value, rank) catch @panic("w8a16 winRef OOM");
    const result_shape = a.alloc(i64, rank) catch @panic("w8a16 winRef OOM");
    base[0] = slot;
    result_shape[0] = 1;
    for (shape, 0..) |d, i| {
        base[i + 1] = b.constant(.i32, 0);
        result_shape[i + 1] = d;
    }
    const sliced = b.memRefSlice(buf, base, result_shape, &.{});
    return b.memRefSqueeze(sliced, shape);
}

const GridCoords = struct {
    batch: ?mtt.Value,
    m: mtt.Value,
    n: mtt.Value,
    k: mtt.Value,
};

fn decodeGrid(b: *mtt.Builder, cfg: Cfg, indices: []const mtt.Value) GridCoords {
    const has_batch = cfg.batch_size > 1;
    const has_k = cfg.nIn() > 1;
    if (has_batch) {
        return .{
            .batch = indices[0],
            .m = indices[1],
            .n = indices[2],
            .k = if (has_k) indices[3] else b.constant(.i32, 0),
        };
    }
    return .{
        .batch = null,
        .m = indices[0],
        .n = indices[1],
        .k = if (has_k) indices[2] else b.constant(.i32, 0),
    };
}

fn makeIndex(b: *mtt.Builder, coords: []const pipeline.BlockIndex) []const pipeline.BlockIndex {
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, coords.len) catch @panic("w8a16 index OOM");
    @memcpy(out, coords);
    return out;
}

fn lhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.k } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.k } });
}

fn rhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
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
    if (cfg.block_n > 1) {
        // Batched trivial-per-batch `[batch_size, n_s_pad, k_s_pad]`.
        return makeIndex(b, &.{ .{ .scalar = g.batch.? }, .{ .scalar = c0 }, .{ .scalar = c0 } });
    }
    if (cfg.nIn() > 1) {
        if (g.batch) |b_idx| {
            return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.n }, .{ .scalar = c0 } });
        }
        return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.n }, .{ .scalar = c0 } });
    }
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.n }, .{ .scalar = c0 } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.n }, .{ .scalar = c0 } });
}

fn lhsScaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);
    const c0 = b.constant(.i32, 0);
    switch (cfg.lhs_scale_mode) {
        .online => unreachable,
        .per_tensor => {
            if (g.batch) |b_idx| {
                return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = c0 }, .{ .scalar = c0 } });
            }
            unreachable;
        },
        .per_row => {
            if (g.batch) |b_idx| {
                return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = c0 } });
            }
            return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = c0 } });
        },
        .per_block => {
            if (g.batch) |b_idx| {
                return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
            }
            return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
        },
    }
}

fn outIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.n } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.n } });
}

fn prefillPipelineBody(
    comptime has_lhs_scale: bool,
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    _: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);

    const lhs_ref = winRef(b, refs[0], &.{ cfg.bm, cfg.in_block_size });
    const rhs_ref = winRef(b, refs[1], &.{ cfg.bn, cfg.in_block_size });
    const rhs_s_win_shape: []const i64 = if (cfg.block_n > 1)
        &.{ cfg.n_s_pad, cfg.k_s_pad }
    else
        &.{ cfg.bn, cfg.k_s_pad };
    const rhs_s_ref = winRef(b, refs[2], rhs_s_win_shape);
    const ls_win: ?mtt.Value = if (has_lhs_scale) winRef(b, refs[3], switch (cfg.lhs_scale_mode) {
        .online => unreachable,
        .per_tensor => &.{ cfg.perTensorLhsScaleRows(), 128 },
        .per_row => &.{ cfg.bm, 128 },
        .per_block => &.{ cfg.bm, cfg.lhsScaleK128() },
    }) else null;
    const out_ref = winRef(b, refs[if (has_lhs_scale) 4 else 3], &.{ cfg.bm, cfg.bn });

    const steps_n: usize = @intCast(cfg.stepsN());
    const compute_tile_n = cfg.computeTileN();
    const is_first_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, 0)) else undefined;
    const is_last_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, cfg.nIn() - 1)) else undefined;
    const c0 = b.constIndex(0);

    var compute_cfg = cfg;
    const eff_rhs_s_ref: mtt.Value = if (ctx.rhs_s_f32_scratch) |f32_scratch| blk: {
        const c0_i32 = b.constant(.i32, 0);
        var is_first_tile = b.andi(b.cmpi(.eq, g.m, c0_i32), b.cmpi(.eq, g.n, c0_i32));
        if (cfg.nIn() > 1) {
            is_first_tile = b.andi(is_first_tile, b.cmpi(.eq, g.k, c0_i32));
        }
        var if_pre = b.openIf(is_first_tile);
        {
            decodeRhsScaleMemrefToF32(b, cfg, rhs_s_ref, f32_scratch);
            if_pre.close();
        }
        compute_cfg.rhs_scale_dtype = .f32;
        break :blk f32_scratch;
    } else rhs_s_ref;

    for (0..steps_n) |j| {
        const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
        const n_off_idx = b.constIndex(n_off);

        b.traceStart(10, "w8a16_prefill_dot");
        const acc_j = computeTileFullK(b, compute_cfg, lhs_ref, ls_win, rhs_ref, eff_rhs_s_ref, g.n, g.k, n_off, cfg.bm);
        b.traceStop();

        if (cfg.saveAcc()) {
            var if_first = b.openIfElse(is_first_k, .{b.vectorTy(&.{ cfg.bm, compute_tile_n }, .f32)});
            {
                if_first.yieldThen(.{acc_j});
            }
            {
                const prev = b.vectorLoadShape(ctx.acc_scratch.?, &.{ c0, n_off_idx }, &.{ cfg.bm, compute_tile_n });
                if_first.yieldElse(.{b.addf(acc_j, prev)});
            }
            const total_j = if_first.results[0];

            var if_last = b.openIfElse(is_last_k, .{});
            {
                b.vectorStoreAt(out_ref, total_j.to(cfg.out_dtype), &.{ c0, n_off_idx });
                if_last.elseBranch();
            }
            {
                b.vectorStoreAt(ctx.acc_scratch.?, total_j, &.{ c0, n_off_idx });
                if_last.close();
            }
        } else {
            b.vectorStoreAt(out_ref, acc_j.to(cfg.out_dtype), &.{ c0, n_off_idx });
        }
    }
}

fn prefillBodyOnline(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, scratches: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
    return prefillPipelineBody(false, b, indices, refs, scratches, ctx_opaque);
}

fn prefillBodyPreQuant(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, scratches: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
    return prefillPipelineBody(true, b, indices, refs, scratches, ctx_opaque);
}

fn runPrefillImpl(comptime has_lhs_scale: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validatePrefillConfig(cfg);
    if (has_lhs_scale) {
        std.debug.assert(cfg.hasLhsScale());
    } else {
        std.debug.assert(!cfg.hasLhsScale());
    }

    const a_arena = b.arena.allocator();
    const has_batch = cfg.batch_size > 1;

    const lhs_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.m, cfg.k } else &.{ cfg.m, cfg.k };
    const rhs_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.n, cfg.k } else &.{ cfg.n, cfg.k };
    const out_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.m, cfg.n } else &.{ cfg.m, cfg.n };

    const rhs_scale_shape: []const i64 = if (cfg.block_n > 1)
        (if (has_batch) &.{ cfg.batch_size, cfg.n_s_pad, cfg.k_s_pad } else &.{ cfg.n_s_pad, cfg.k_s_pad })
    else if (cfg.nIn() > 1)
        (if (has_batch) &.{ cfg.batch_size, cfg.nIn(), cfg.n, cfg.k_s_pad } else &.{ cfg.nIn(), cfg.n, cfg.k_s_pad })
    else
        (if (has_batch) &.{ cfg.batch_size, cfg.n, cfg.k_s_pad } else &.{ cfg.n, cfg.k_s_pad });

    const lhs_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } };

    const rhs_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } }
    else
        &.{ .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } };

    const rhs_scale_block_dims: ?[]const pipeline.BlockDim = if (cfg.block_n > 1)
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.n_s_pad }, .{ .blocked = cfg.k_s_pad } } else null)
    else if (cfg.nIn() > 1)
        (if (has_batch) &.{ .squeezed, .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } } else &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } })
    else
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } } else &.{ .{ .blocked = cfg.bn }, .{ .blocked = cfg.k_s_pad } });

    const out_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } };

    const pt_rows = cfg.perTensorLhsScaleRows();
    const lhs_scale_shape: []const i64 = switch (cfg.lhs_scale_mode) {
        .online => &.{ 8, 128 },
        .per_tensor => if (has_batch) &.{ cfg.batch_size, pt_rows, 128 } else &.{ pt_rows, 128 },
        .per_row => if (has_batch) &.{ cfg.batch_size, cfg.m, 128 } else &.{ cfg.m, 128 },
        .per_block => if (has_batch) &.{ cfg.batch_size, cfg.nIn(), cfg.m, cfg.lhsScaleK128() } else &.{ cfg.nIn(), cfg.m, cfg.lhsScaleK128() },
    };

    const lhs_scale_block_dims: ?[]const pipeline.BlockDim = switch (cfg.lhs_scale_mode) {
        .online => null,
        .per_tensor => if (has_batch) &.{ .squeezed, .{ .blocked = pt_rows }, .{ .blocked = 128 } } else null,
        .per_row => if (has_batch) &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = 128 } } else &.{ .{ .blocked = cfg.bm }, .{ .blocked = 128 } },
        .per_block => if (has_batch) &.{ .squeezed, .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } } else &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } },
    };

    const args = if (has_lhs_scale)
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .lhs_scale = .{ .ref = .{ .shape = lhs_scale_shape, .dtype = cfg.lhs_scale_dtype, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        }, &.{}, .{ .dimension_semantics = &.{} })
    else
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        }, &.{}, .{ .dimension_semantics = &.{} });

    const acc_scratch: ?mtt.Value = if (cfg.saveAcc()) b.memRefAlloca(&.{ cfg.bm, cfg.bn }, .f32, .vmem) else null;
    const rhs_s_f32_scratch: ?mtt.Value = if (canPredecodeRhsScale(cfg))
        b.memRefAlloca(&.{ cfg.n_s_pad, cfg.k_s_pad }, .f32, .vmem)
    else
        null;

    const ctx = a_arena.create(PipeCtx) catch @panic("w8a16 PipeCtx OOM");
    ctx.* = .{ .cfg = cfg, .acc_scratch = acc_scratch, .rhs_s_f32_scratch = rhs_s_f32_scratch };

    var grid_buf: [4]mtt.Value = undefined;
    var grid_len: usize = 0;
    if (has_batch) {
        grid_buf[grid_len] = b.constant(.i32, cfg.batch_size);
        grid_len += 1;
    }
    grid_buf[grid_len] = b.constant(.i32, cfg.nBatch());
    grid_len += 1;
    grid_buf[grid_len] = b.constant(.i32, cfg.nOut());
    grid_len += 1;
    if (cfg.nIn() > 1) {
        grid_buf[grid_len] = b.constant(.i32, cfg.nIn());
        grid_len += 1;
    }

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

    if (has_lhs_scale) {
        const lhs_scale_spec = pipeline.PipeSpec{
            .full_shape = lhs_scale_shape,
            .dtype = cfg.lhs_scale_dtype,
            .block_shape = lhs_scale_block_dims,
            .index_map = if (lhs_scale_block_dims != null) lhsScaleIndexMap else null,
            .index_map_ctx = ctx,
            .buffer_count = if (lhs_scale_block_dims != null) 2 else 1,
        };
        try pipeline.emitPipeline(b, &.{ args.lhs, args.rhs, args.rhs_scale, args.lhs_scale, args.out }, &.{}, .{
            .body = prefillBodyPreQuant,
            .body_ctx = ctx,
            .grid = grid_buf[0..grid_len],
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec, lhs_scale_spec },
            .out_specs = &.{out_spec},
        });
    } else {
        try pipeline.emitPipeline(b, &.{ args.lhs, args.rhs, args.rhs_scale, args.out }, &.{}, .{
            .body = prefillBodyOnline,
            .body_ctx = ctx,
            .grid = grid_buf[0..grid_len],
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec },
            .out_specs = &.{out_spec},
        });
    }
}

pub fn runPrefill(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runPrefillImpl(false, b, cfg);
}

pub fn runPrefillPreQuant(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runPrefillImpl(true, b, cfg);
}

pub const PrefillKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "w8a16_prefill",
    .inputs = &.{ "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runPrefill,
});

pub const PrefillPreQuantKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "w8a16_prefill_prequant",
    .inputs = &.{ "lhs", "rhs", "lhs_scale", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runPrefillPreQuant,
});

// ============================================================================
// Decode / Small-M Kernel (`M <= 288`, `batch_size == 1`)
// ============================================================================

fn semAt(b: *mtt.Builder, sem_arr: mtt.Value, idx: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(sem_arr, &.{idx}, &.{1}, &.{});
    return b.memRefSqueeze(sl, &.{});
}

fn semAt2D(b: *mtt.Builder, sem_arr: mtt.Value, idx0: mtt.Value, idx1: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(sem_arr, &.{ idx0, idx1 }, &.{ 1, 1 }, &.{});
    return b.memRefSqueeze(sl, &.{});
}

fn sliceRhsHbm(b: *mtt.Builder, cfg: Cfg, rhs: mtt.Value, n_idx: mtt.Value, sub: i64) mtt.Value {
    const chunk_n = @divExact(cfg.bn, cfg.split_rhs_dma);
    const n_start = b.addi(
        b.muli(n_idx, b.constant(.i32, cfg.bn)),
        b.constant(.i32, sub * chunk_n),
    );
    return b.memRefSlice(rhs, &.{ n_start, b.constant(.i32, 0) }, &.{ chunk_n, cfg.k }, &.{});
}

fn sliceRhsVmem(b: *mtt.Builder, cfg: Cfg, rhs_buf: mtt.Value, slot: mtt.Value, sub: i64) mtt.Value {
    const chunk_n = @divExact(cfg.bn, cfg.split_rhs_dma);
    const sl = b.memRefSlice(
        rhs_buf,
        &.{ slot, b.constant(.i32, sub * chunk_n), b.constant(.i32, 0) },
        &.{ 1, chunk_n, cfg.k },
        &.{},
    );
    return b.memRefSqueeze(sl, &.{ chunk_n, cfg.k });
}

fn sliceRhsScaleHbmPerRow(b: *mtt.Builder, cfg: Cfg, rhs_scale: mtt.Value, n_idx: mtt.Value) mtt.Value {
    const n_start = b.muli(n_idx, b.constant(.i32, cfg.bn));
    return b.memRefSlice(rhs_scale, &.{ n_start, b.constant(.i32, 0) }, &.{ cfg.bn, cfg.k_s_pad }, &.{});
}

fn sliceRhsScaleVmemPerRow(b: *mtt.Builder, cfg: Cfg, rhs_s_buf: mtt.Value, slot: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(
        rhs_s_buf,
        &.{ slot, b.constant(.i32, 0), b.constant(.i32, 0) },
        &.{ 1, cfg.bn, cfg.k_s_pad },
        &.{},
    );
    return b.memRefSqueeze(sl, &.{ cfg.bn, cfg.k_s_pad });
}

fn sliceOutHbm(b: *mtt.Builder, cfg: Cfg, out: mtt.Value, n_idx: mtt.Value) mtt.Value {
    const n_start = b.muli(n_idx, b.constant(.i32, cfg.bn));
    return b.memRefSlice(out, &.{ b.constant(.i32, 0), n_start }, &.{ cfg.m, cfg.bn }, &.{});
}

fn sliceOutVmem(b: *mtt.Builder, cfg: Cfg, out_buf: mtt.Value, slot: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(out_buf, &.{ slot, b.constant(.i32, 0), b.constant(.i32, 0) }, &.{ 1, cfg.m, cfg.bn }, &.{});
    return b.memRefSqueeze(sl, &.{ cfg.m, cfg.bn });
}

fn enqueueRhsBundle(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs: mtt.Value,
    rhs_scale: mtt.Value,
    rhs_buf: mtt.Value,
    rhs_s_buf: mtt.Value,
    rhs_sems: mtt.Value,
    rhs_s_sems: ?mtt.Value,
    n_idx: mtt.Value,
    slot: mtt.Value,
) void {
    const split: usize = @intCast(cfg.split_rhs_dma);
    for (0..split) |sub| {
        const src = sliceRhsHbm(b, cfg, rhs, n_idx, @intCast(sub));
        const dst = sliceRhsVmem(b, cfg, rhs_buf, slot, @intCast(sub));
        const sem = semAt2D(b, rhs_sems, slot, b.constant(.i32, sub));
        b.enqueueDma(src, dst, sem, .{});
    }
    if (cfg.block_n == 1) {
        const s_src = sliceRhsScaleHbmPerRow(b, cfg, rhs_scale, n_idx);
        const s_dst = sliceRhsScaleVmemPerRow(b, cfg, rhs_s_buf, slot);
        const s_sem = semAt(b, rhs_s_sems.?, slot);
        b.enqueueDma(s_src, s_dst, s_sem, .{});
    }
}

fn waitRhsBundle(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs: mtt.Value,
    rhs_scale: mtt.Value,
    rhs_buf: mtt.Value,
    rhs_s_buf: mtt.Value,
    rhs_sems: mtt.Value,
    rhs_s_sems: ?mtt.Value,
    n_idx: mtt.Value,
    slot: mtt.Value,
) void {
    const split: usize = @intCast(cfg.split_rhs_dma);
    for (0..split) |sub| {
        const src = sliceRhsHbm(b, cfg, rhs, n_idx, @intCast(sub));
        const dst = sliceRhsVmem(b, cfg, rhs_buf, slot, @intCast(sub));
        const sem = semAt2D(b, rhs_sems, slot, b.constant(.i32, sub));
        b.waitDma2(sem, src, dst, .{});
    }
    if (cfg.block_n == 1) {
        const s_src = sliceRhsScaleHbmPerRow(b, cfg, rhs_scale, n_idx);
        const s_dst = sliceRhsScaleVmemPerRow(b, cfg, rhs_s_buf, slot);
        const s_sem = semAt(b, rhs_s_sems.?, slot);
        b.waitDma2(s_sem, s_src, s_dst, .{});
    }
}

/// Converts/dequantizes VMEM-resident `[m, k]` LHS into `[bmVec, k] .bf16` once in the decode prologue.
fn prepareDecodeLhsBf16(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_raw_buf: mtt.Value,
    lhs_s_buf: ?mtt.Value,
    lhs_bf16_buf: mtt.Value,
) void {
    const bm_vec = cfg.bmVec();
    const strip_h: i64 = if (dtypeBytes(cfg.lhs_dtype) == 1 or (cfg.hasLhsScale() and dtypeBytes(cfg.lhs_scale_dtype) == 1)) 32 else 16;
    const n_strips: usize = @intCast(@divExact(bm_vec, strip_h));
    const k_steps: usize = @intCast(cfg.kBlocks256());

    for (0..n_strips) |strip| {
        const row_start: i64 = @as(i64, @intCast(strip)) * strip_h;
        const valid_rows: i64 = @min(strip_h, cfg.m - row_start);
        if (valid_rows <= 0) {
            for (0..k_steps) |k_step| {
                const k_off: i64 = @intCast(k_step * 256);
                b.vectorStoreAt(lhs_bf16_buf, b.zeros(&.{ strip_h, 256 }, .bf16), &.{ b.constIndex(row_start), b.constIndex(k_off) });
            }
            continue;
        }
        for (0..k_steps) |k_step| {
            const k_off: i64 = @intCast(k_step * 256);
            var x_strip = b.vectorLoadShape(lhs_raw_buf, &.{ b.constIndex(row_start), b.constIndex(k_off) }, &.{ valid_rows, 256 });
            if (valid_rows < strip_h) {
                x_strip = b.concatenate(&.{ x_strip, b.zeros(&.{ strip_h - valid_rows, 256 }, cfg.lhs_dtype) }, 0);
            }
            const x_bf16: mtt.Value = if (cfg.lhs_dtype == .bf16)
                x_strip
            else if (cfg.lhs_dtype == .f32)
                b.arithTruncf(x_strip, .bf16)
            else blk: {
                const x_f32 = b.arithExtf(x_strip, .f32);
                if (!cfg.hasLhsScale()) break :blk b.arithTruncf(x_f32, .bf16);
                const ls_win = lhs_s_buf.?;
                const s_256: mtt.Value = switch (cfg.lhs_scale_mode) {
                    .online => unreachable,
                    .per_tensor => s_blk: {
                        const pt_rows = cfg.perTensorLhsScaleRows();
                        const s_pt = b.vectorLoadShape(ls_win, &.{ b.constIndex(0), b.constIndex(0) }, &.{ pt_rows, 128 });
                        const s_pt_f32 = decodeScaleVecToF32(b, s_pt, &.{ pt_rows, 128 }, cfg.lhs_scale_dtype);
                        const s_rows = if (strip_h == pt_rows) s_pt_f32 else b.repeat(s_pt_f32, 0, @intCast(@divExact(strip_h, pt_rows)));
                        break :s_blk b.repeat(s_rows, 1, 2);
                    },
                    .per_row => s_blk: {
                        const s_128_raw = b.vectorLoadShape(ls_win, &.{ b.constIndex(row_start), b.constIndex(0) }, &.{ valid_rows, 128 });
                        var s_128_f32 = decodeScaleVecToF32(b, s_128_raw, &.{ valid_rows, 128 }, cfg.lhs_scale_dtype);
                        if (valid_rows < strip_h) {
                            s_128_f32 = b.concatenate(&.{ s_128_f32, b.zeros(&.{ strip_h - valid_rows, 128 }, .f32) }, 0);
                        }
                        break :s_blk b.repeat(s_128_f32, 1, 2);
                    },
                    .per_block => s_blk: {
                        if (cfg.lhs_block_k < 256) {
                            const k_s_per_step = @divExact(256, cfg.lhs_block_k);
                            const k_s_local = @as(i64, @intCast(k_step)) * k_s_per_step;
                            const col_base = @divFloor(k_s_local, 128) * 128;
                            const col_off = b.constant(.i32, @mod(k_s_local, 128));
                            const s_128_raw = b.vectorLoadShape(ls_win, &.{ b.constIndex(row_start), b.constIndex(col_base) }, &.{ valid_rows, 128 });
                            var s_128_f32 = decodeScaleVecToF32(b, s_128_raw, &.{ valid_rows, 128 }, cfg.lhs_scale_dtype);
                            if (valid_rows < strip_h) {
                                s_128_f32 = b.concatenate(&.{ s_128_f32, b.zeros(&.{ strip_h - valid_rows, 128 }, .f32) }, 0);
                            }
                            break :s_blk expandScaleCols128To256(b, s_128_f32, strip_h, col_off, cfg.lhs_block_k, null);
                        }
                        const steps_per_ls_blk = @divExact(cfg.lhs_block_k, 256);
                        const ls_idx = @divFloor(@as(i64, @intCast(k_step)), steps_per_ls_blk);
                        const col_base = @divFloor(ls_idx, 128) * 128;
                        const lane: i32 = @intCast(@mod(ls_idx, 128));
                        const s_128_raw = b.vectorLoadShape(ls_win, &.{ b.constIndex(row_start), b.constIndex(col_base) }, &.{ valid_rows, 128 });
                        var s_128_f32 = decodeScaleVecToF32(b, s_128_raw, &.{ valid_rows, 128 }, cfg.lhs_scale_dtype);
                        if (valid_rows < strip_h) {
                            s_128_f32 = b.concatenate(&.{ s_128_f32, b.zeros(&.{ strip_h - valid_rows, 128 }, .f32) }, 0);
                        }
                        break :s_blk blockwise.extractLaneAndBroadcast(b, s_128_f32, lane, strip_h, 256);
                    },
                };
                break :blk b.arithTruncf(b.mulf(x_f32, s_256), .bf16);
            };
            b.vectorStoreAt(lhs_bf16_buf, x_bf16, &.{ b.constIndex(row_start), b.constIndex(k_off) });
        }
    }
}

fn runDecodeImpl(comptime has_lhs_scale: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateDecodeConfig(cfg);
    if (has_lhs_scale) {
        std.debug.assert(cfg.hasLhsScale());
    } else {
        std.debug.assert(!cfg.hasLhsScale());
    }

    const bm_vec = cfg.bmVec();
    const n_out = cfg.nOut();
    const depth = @min(cfg.depth, n_out);
    const compute_tile_n = cfg.computeTileN();
    const steps_n: usize = @intCast(cfg.stepsN());
    const per_row_rhs_scale = (cfg.block_n == 1);

    const rhs_scale_hbm_shape: []const i64 = if (per_row_rhs_scale)
        &.{ cfg.n, cfg.k_s_pad }
    else
        &.{ cfg.n_s_pad, cfg.k_s_pad };

    const lhs_scale_hbm_shape: []const i64 = switch (cfg.lhs_scale_mode) {
        .online => &.{ 8, 128 },
        .per_tensor => &.{ cfg.perTensorLhsScaleRows(), 128 },
        .per_row => &.{ cfg.m, 128 },
        .per_block => &.{ cfg.m, cfg.decodeLhsScaleK128() },
    };

    const args = if (has_lhs_scale)
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = &.{ cfg.m, cfg.k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = &.{ cfg.n, cfg.k }, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .lhs_scale = .{ .ref = .{ .shape = lhs_scale_hbm_shape, .dtype = cfg.lhs_scale_dtype, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = rhs_scale_hbm_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = &.{ cfg.m, cfg.n }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            .rhs_sems = .{ .sem_array = .{ .shape = &.{ cfg.depth, cfg.split_rhs_dma }, .kind = .dma } },
            .rhs_s_sems = .{ .sem_array = .{ .shape = &.{cfg.depth}, .kind = .dma } },
            .out_sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        }, &.{}, .{
            .dimension_semantics = &.{},
            .scratch_operands = 3,
        })
    else
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = &.{ cfg.m, cfg.k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = &.{ cfg.n, cfg.k }, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = rhs_scale_hbm_shape, .dtype = cfg.rhs_scale_dtype, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = &.{ cfg.m, cfg.n }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            .rhs_sems = .{ .sem_array = .{ .shape = &.{ cfg.depth, cfg.split_rhs_dma }, .kind = .dma } },
            .rhs_s_sems = .{ .sem_array = .{ .shape = &.{cfg.depth}, .kind = .dma } },
            .out_sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        }, &.{}, .{
            .dimension_semantics = &.{},
            .scratch_operands = 3,
        });

    const need_lhs_prepare = !(cfg.lhs_dtype == .bf16 and cfg.m == bm_vec);
    const lhs_bf16_buf = b.memRefAlloca(&.{ bm_vec, cfg.k }, .bf16, .vmem);
    const lhs_raw_buf: ?mtt.Value = if (need_lhs_prepare) b.memRefAlloca(&.{ cfg.m, cfg.k }, cfg.lhs_dtype, .vmem) else null;
    const lhs_s_buf: ?mtt.Value = if (has_lhs_scale) b.memRefAlloca(lhs_scale_hbm_shape, cfg.lhs_scale_dtype, .vmem) else null;

    const rhs_buf = b.memRefAlloca(&.{ cfg.depth, cfg.bn, cfg.k }, cfg.rhs_dtype, .vmem);
    const rhs_s_buf = if (per_row_rhs_scale)
        b.memRefAlloca(&.{ cfg.depth, cfg.bn, cfg.k_s_pad }, cfg.rhs_scale_dtype, .vmem)
    else
        b.memRefAlloca(&.{ cfg.n_s_pad, cfg.k_s_pad }, cfg.rhs_scale_dtype, .vmem);
    const rhs_s_f32_buf: ?mtt.Value = if (!per_row_rhs_scale and canPredecodeRhsScale(cfg))
        b.memRefAlloca(&.{ cfg.n_s_pad, cfg.k_s_pad }, .f32, .vmem)
    else
        null;
    const out_buf = b.memRefAlloca(&.{ 2, cfg.m, cfg.bn }, cfg.out_dtype, .vmem);

    const lhs_sem = b.semAlloc(.dma);
    const lhs_s_sem = if (has_lhs_scale) b.semAlloc(.dma) else undefined;
    const rhs_s_compact_sem = if (!per_row_rhs_scale) b.semAlloc(.dma) else undefined;

    const lhs_dst = lhs_raw_buf orelse lhs_bf16_buf;
    b.enqueueDma(args.lhs, lhs_dst, lhs_sem, .{});
    if (has_lhs_scale) {
        b.enqueueDma(args.lhs_scale, lhs_s_buf.?, lhs_s_sem, .{});
    }
    if (!per_row_rhs_scale) {
        b.enqueueDma(args.rhs_scale, rhs_s_buf, rhs_s_compact_sem, .{});
    }

    const rhs_s_sem_opt: ?mtt.Value = if (per_row_rhs_scale) args.rhs_s_sems else null;
    for (0..@intCast(depth)) |slot_u| {
        const slot_i32: i32 = @intCast(slot_u);
        enqueueRhsBundle(
            b,
            cfg,
            args.rhs,
            args.rhs_scale,
            rhs_buf,
            rhs_s_buf,
            args.rhs_sems,
            rhs_s_sem_opt,
            b.constant(.i32, slot_i32),
            b.constant(.i32, slot_i32),
        );
    }

    b.waitDma2(lhs_sem, args.lhs, lhs_dst, .{});
    if (has_lhs_scale) {
        b.waitDma2(lhs_s_sem, args.lhs_scale, lhs_s_buf.?, .{});
    }
    if (!per_row_rhs_scale) {
        b.waitDma2(rhs_s_compact_sem, args.rhs_scale, rhs_s_buf, .{});
        if (rhs_s_f32_buf) |f32_buf| {
            decodeRhsScaleMemrefToF32(b, cfg, rhs_s_buf, f32_buf);
        }
    }
    if (need_lhs_prepare) {
        prepareDecodeLhsBf16(b, cfg, lhs_raw_buf.?, lhs_s_buf, lhs_bf16_buf);
    }

    // Create a `.bf16`-typed view of cfg so `computeTileFullK` loads `lhs_bf16_buf` directly.
    var compute_cfg = cfg;
    compute_cfg.lhs_dtype = .bf16;
    compute_cfg.lhs_scale_mode = .online;
    if (rhs_s_f32_buf != null) {
        compute_cfg.rhs_scale_dtype = .f32;
    }
    const c0_i32 = b.constant(.i32, 0);

    var n_loop = b.openFor(0, n_out, 1, .{});
    {
        const n_id = b.indexCast(n_loop.iv, b.scalarTy(.i32));
        const depth_i32 = b.constant(.i32, cfg.depth);
        const c2 = b.constant(.i32, 2);
        const slot = b.remui(n_id, depth_i32);
        const out_slot = b.remui(n_id, c2);

        waitRhsBundle(b, cfg, args.rhs, args.rhs_scale, rhs_buf, rhs_s_buf, args.rhs_sems, rhs_s_sem_opt, n_id, slot);

        var if_wait_out = b.openIf(b.cmpi(.sge, n_id, c2));
        {
            const prev_n = b.subi(n_id, c2);
            const prev_out_src = sliceOutVmem(b, cfg, out_buf, out_slot);
            const prev_out_dst = sliceOutHbm(b, cfg, args.out, prev_n);
            const prev_out_sem = semAt(b, args.out_sems, out_slot);
            b.waitDma2(prev_out_sem, prev_out_src, prev_out_dst, .{});
            if_wait_out.close();
        }

        const rhs_full_ref = if (cfg.split_rhs_dma == 1)
            sliceRhsVmem(b, cfg, rhs_buf, slot, 0)
        else blk: {
            const sl = b.memRefSlice(rhs_buf, &.{ slot, c0_i32, c0_i32 }, &.{ 1, cfg.bn, cfg.k }, &.{});
            break :blk b.memRefSqueeze(sl, &.{ cfg.bn, cfg.k });
        };
        const rhs_s_tile_ref = if (per_row_rhs_scale)
            sliceRhsScaleVmemPerRow(b, cfg, rhs_s_buf, slot)
        else
            (rhs_s_f32_buf orelse rhs_s_buf);

        const out_vmem_sl = sliceOutVmem(b, cfg, out_buf, out_slot);
        if (bm_vec == cfg.m) {
            for (0..steps_n) |j| {
                const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
                b.traceStart(10, "w8a16_decode_dot");
                const acc_j = computeTileFullK(b, compute_cfg, lhs_bf16_buf, null, rhs_full_ref, rhs_s_tile_ref, n_id, c0_i32, n_off, bm_vec);
                b.traceStop();
                b.vectorStoreAt(out_vmem_sl, acc_j.to(cfg.out_dtype), &.{ b.constIndex(0), b.constIndex(n_off) });
            }
        } else {
            const acc_n = b.arena.allocator().alloc(mtt.Value, steps_n) catch @panic("w8a16 decode acc_n OOM");
            for (0..steps_n) |j| {
                const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
                b.traceStart(10, "w8a16_decode_dot");
                acc_n[j] = computeTileFullK(b, compute_cfg, lhs_bf16_buf, null, rhs_full_ref, rhs_s_tile_ref, n_id, c0_i32, n_off, bm_vec);
                b.traceStop();
            }

            const acc_full = if (steps_n == 1) acc_n[0] else b.concatenate(acc_n, 1);
            const acc_out = b.vectorExtractStridedSlice(acc_full, &.{ 0, 0 }, &.{ cfg.m, cfg.bn }, &.{ 1, 1 });
            b.refStore(out_vmem_sl, acc_out.to(cfg.out_dtype));
        }
        const out_hbm_sl = sliceOutHbm(b, cfg, args.out, n_id);
        const out_sem = semAt(b, args.out_sems, out_slot);
        b.enqueueDma(out_vmem_sl, out_hbm_sl, out_sem, .{});

        const next_n = b.addi(n_id, depth_i32);
        var if_prefetch = b.openIf(b.cmpi(.slt, next_n, b.constant(.i32, n_out)));
        {
            const next_slot = b.remui(next_n, depth_i32);
            enqueueRhsBundle(b, cfg, args.rhs, args.rhs_scale, rhs_buf, rhs_s_buf, args.rhs_sems, rhs_s_sem_opt, next_n, next_slot);
            if_prefetch.close();
        }

        n_loop.close();
    }

    const drain_count = @min(@as(i64, 2), n_out);
    for (0..@intCast(drain_count)) |d| {
        const tail_n = b.constant(.i32, n_out - drain_count + @as(i64, @intCast(d)));
        const tail_slot = b.remui(tail_n, b.constant(.i32, 2));
        const tail_src = sliceOutVmem(b, cfg, out_buf, tail_slot);
        const tail_dst = sliceOutHbm(b, cfg, args.out, tail_n);
        const tail_sem = semAt(b, args.out_sems, tail_slot);
        b.waitDma2(tail_sem, tail_src, tail_dst, .{});
    }
}

pub fn runDecode(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runDecodeImpl(false, b, cfg);
}

pub fn runDecodePreQuant(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runDecodeImpl(true, b, cfg);
}

pub const DecodeKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "w8a16_decode",
    .inputs = &.{ "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runDecode,
});

pub const DecodePreQuantKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "w8a16_decode_prequant",
    .inputs = &.{ "lhs", "rhs", "lhs_scale", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runDecodePreQuant,
});

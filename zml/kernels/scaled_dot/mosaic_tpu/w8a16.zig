const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const stdx = @import("stdx");
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;
const plan = @import("plan.zig");

const Capability = zml.platform.tpu.ComputeCapability;

pub const KernelImpl = enum {
    tpu_matmul,
    dual_mxu,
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
    impl: KernelImpl = .dual_mxu,
    capability: Capability = .v7x,

    pub fn hasLhsScale(self: Cfg) bool {
        return self.lhs_block_k > 0;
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
        return @divExact(self.bn, self.computeTileN());
    }

    pub fn saveAcc(self: Cfg) bool {
        return self.nIn() > 1;
    }

    pub fn lhsScaleK128(self: Cfg) i64 {
        std.debug.assert(self.lhs_block_k > 0);
        return std.mem.alignForwardAnyAlign(i64, @divExact(self.in_block_size, self.lhs_block_k), self.capability.numLanes());
    }
};

fn isSupportedScaleDtype(dt: mtt.DType) bool {
    return dt == .f32 or dt == .bf16 or dt == .f8e8m0 or dt == .i8;
}

fn validateCommon(cfg: Cfg) void {
    std.debug.assert(plan.supportsW8A16(cfg.capability));
    if (cfg.impl == .dual_mxu) std.debug.assert(plan.supportsDualMxu(cfg.capability, cfg.n_lane_mult));
    std.debug.assert(cfg.batch_size >= 1);
    std.debug.assert(cfg.m > 0 and cfg.n > 0 and cfg.k > 0);
    std.debug.assert(@mod(cfg.k, cfg.capability.mxuColumnSize()) == 0);
    std.debug.assert(@mod(cfg.in_block_size, cfg.capability.mxuColumnSize()) == 0);
    std.debug.assert(@mod(cfg.k, cfg.in_block_size) == 0);
    std.debug.assert(cfg.block_n == 1 or cfg.block_n == 32 or cfg.block_n == 128);
    std.debug.assert(cfg.block_k == 32 or cfg.block_k == 128);
    std.debug.assert(cfg.n_lane_mult >= 1 and cfg.n_lane_mult <= @min(@as(i64, cfg.capability.numMxus()), 2));
    std.debug.assert(@mod(cfg.bn, cfg.computeTileN()) == 0);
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
}

pub fn validateConfig(cfg: Cfg) void {
    validateCommon(cfg);
    const sublanes: i64 = cfg.capability.numSublanes();
    const max_bm: i64 = if (cfg.impl == .dual_mxu) @as(i64, cfg.capability.numAccumulators().?) * sublanes else 1024;
    const rows = cfg.bmVec();
    std.debug.assert(cfg.bm >= 1 and rows >= sublanes and @mod(rows, sublanes) == 0 and rows <= max_bm);
    std.debug.assert(@mod(cfg.m, cfg.bm) == 0);
    if (cfg.bm < rows) {
        std.debug.assert(cfg.batch_size == 1 and cfg.m == cfg.bm and cfg.lhs_dtype == .bf16 and !cfg.hasLhsScale());
    } else {
        std.debug.assert(@mod(cfg.bm, cfg.sublaneTile(cfg.lhs_dtype)) == 0);
        std.debug.assert(@mod(cfg.bm, cfg.sublaneTile(cfg.out_dtype)) == 0);
    }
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

/// Matches the planner's VMEM estimate, which reserves the F32 copy under the same condition.
fn canPredecodeRhsScale(cfg: Cfg) bool {
    return plan.canPredecodeRhsScale(cfg.capability, cfg.block_n, cfg.n_s_pad, cfg.k_s_pad, cfg.rhs_scale_dtype);
}

fn decodeRhsScaleMemrefToF32(b: *mtt.Builder, cfg: Cfg, src_ref: mtt.Value, dst_f32_ref: mtt.Value) void {
    const load_rows = cfg.sublaneTile(cfg.rhs_scale_dtype);
    const lanes: i64 = cfg.capability.numLanes();
    var r_s: i64 = 0;
    while (r_s < cfg.n_s_pad) : (r_s += load_rows) {
        var c_s: i64 = 0;
        while (c_s < cfg.k_s_pad) : (c_s += lanes) {
            const raw = b.vectorLoadShape(src_ref, &.{ b.constIndex(r_s), b.constIndex(c_s) }, &.{ load_rows, lanes });
            const f32_v = decodeScaleVecToF32(b, raw, &.{ load_rows, lanes }, cfg.rhs_scale_dtype);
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
    const load_rows: i64 = if (cfg.block_n == 1) cfg.capability.mxuColumnSize() else cfg.sublaneTile(cfg.rhs_scale_dtype);
    const effective_rows: i64 = if (cfg.block_n > 1) @min(load_rows, cfg.capability.numSublanes()) else load_rows;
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
            // (1 VREG along dim 0) so the `block_n == 32` row broadcast and the `block_n == 128` `dynamicGather`
            // never see more than one VREG.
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
        // Broadcast each of the 8 scale rows to its 32 weight rows, without a 256x256 index vector.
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
    k_step: usize,
    k_off: i64,
    rows: i64,
) mtt.Value {
    const c0 = b.constIndex(0);
    if (cfg.bm < rows) {
        const x_valid = b.vectorLoadShape(lhs_ref, &.{ c0, b.constIndex(k_off) }, &.{ cfg.bm, 256 });
        return b.concatenate(&.{ x_valid, b.zeros(&.{ rows - cfg.bm, 256 }, .bf16) }, 0);
    }
    const x_raw = b.vectorLoadShape(lhs_ref, &.{ c0, b.constIndex(k_off) }, &.{ rows, 256 });
    if (cfg.lhs_dtype == .bf16) return x_raw;
    if (cfg.lhs_dtype == .f32) return b.arithTruncf(x_raw, .bf16);

    // Pre-quantized FP8 LHS (`f8e4m3fn` or `f8e5m2`).
    const x_f32 = b.arithExtf(x_raw, .f32);
    if (!cfg.hasLhsScale()) {
        return b.arithTruncf(x_f32, .bf16);
    }

    const ls_win = lhs_s_ref.?;
    const k_s_per_step = @divExact(256, cfg.lhs_block_k);
    const k_s_local = @as(i64, @intCast(k_step)) * k_s_per_step;
    const col_base = @divFloor(k_s_local, 128) * 128;
    const col_off = b.constant(.i32, @mod(k_s_local, 128));
    const s_128 = b.vectorLoadShape(ls_win, &.{ c0, b.constIndex(col_base) }, &.{ rows, 128 });
    const s_128_f32 = decodeScaleVecToF32(b, s_128, &.{ rows, 128 }, cfg.lhs_scale_dtype);
    const scale_256 = expandScaleCols128To256(b, s_128_f32, rows, col_off, cfg.lhs_block_k, null);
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
            const lhs_k = loadLhsTileBf16(b, cfg, lhs_ref, lhs_s_ref, k_step, k_off, rows);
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
            const lhs_k = loadLhsTileBf16(b, cfg, lhs_ref, lhs_s_ref, k_step, k_off, rows);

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
// Pipeline Kernel
// ============================================================================

const PipeCtx = struct {
    cfg: Cfg,
    acc_scratch: ?mtt.Value,
    rhs_s_f32_scratch: ?mtt.Value = null,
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
    const g = decodeGrid(b, ctx.cfg, indices);
    const c0 = b.constant(.i32, 0);
    if (ctx.cfg.nIn() > 1) {
        if (g.batch) |b_idx| {
            return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
        }
        return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
    }
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = c0 } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = c0 } });
}

fn outIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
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
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    _: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);

    const lhs_ref = refs[0].view(b, &.{ cfg.bm, cfg.in_block_size });
    const rhs_ref = refs[1].view(b, &.{ cfg.bn, cfg.in_block_size });
    const rhs_s_win_shape: []const i64 = if (cfg.block_n > 1)
        &.{ cfg.n_s_pad, cfg.k_s_pad }
    else
        &.{ cfg.bn, cfg.k_s_pad };
    const rhs_s_ref = refs[2].view(b, rhs_s_win_shape);
    const ls_win: ?mtt.Value = if (has_lhs_scale) refs[3].view(b, &.{ cfg.bm, cfg.lhsScaleK128() }) else null;
    const out_ref = refs[if (has_lhs_scale) 4 else 3].view(b, &.{ cfg.bm, cfg.bn });

    const steps_n: usize = @intCast(cfg.stepsN());
    const compute_tile_n = cfg.computeTileN();
    const is_first_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, 0)) else undefined;
    const is_last_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, cfg.nIn() - 1)) else undefined;
    const c0 = b.constIndex(0);

    var compute_cfg = cfg;
    const eff_rhs_s_ref: mtt.Value = if (ctx.rhs_s_f32_scratch) |f32_scratch| blk: {
        if (!ctx.predecoded_rhs_scale_in_prologue) {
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
    var acc_unpadded: ?[]mtt.Value = if (unpadded_m)
        b.arena.allocator().alloc(mtt.Value, steps_n) catch @panic("w8a16 prefill acc_unpadded OOM")
    else
        null;

    for (0..steps_n) |j| {
        const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
        const n_off_idx = b.constIndex(n_off);

        b.traceStart(10, "w8a16_dot");
        const acc_j = computeTileFullK(b, compute_cfg, eff_lhs_ref, ls_win, rhs_ref, eff_rhs_s_ref, g.n, g.k, n_off, rows);
        b.traceStop();

        if (cfg.saveAcc()) {
            var if_first = b.openIfElse(is_first_k, .{b.vectorTy(&.{ rows, compute_tile_n }, .f32)});
            {
                if_first.yieldThen(.{acc_j});
            }
            {
                const prev = b.vectorLoadShape(ctx.acc_scratch.?, &.{ c0, n_off_idx }, &.{ rows, compute_tile_n });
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
                    b.vectorStoreAt(out_ref, total_j.to(cfg.out_dtype), &.{ c0, n_off_idx });
                    if_last.elseBranch();
                }
                {
                    b.vectorStoreAt(ctx.acc_scratch.?, total_j, &.{ c0, n_off_idx });
                    if_last.close();
                }
            }
        } else if (unpadded_m) {
            acc_unpadded.?[j] = acc_j;
        } else {
            b.vectorStoreAt(out_ref, acc_j.to(cfg.out_dtype), &.{ c0, n_off_idx });
        }
    }

    if (acc_unpadded) |acc_n| {
        const store_unpadded = struct {
            fn emit(builder: *mtt.Builder, c: Cfg, out_r: mtt.Value, tiles: []const mtt.Value) void {
                const acc_full = if (tiles.len == 1) tiles[0] else builder.concatenate(tiles, 1);
                const acc_out = builder.vectorExtractStridedSlice(acc_full, &.{ 0, 0 }, &.{ c.bm, c.bn }, &.{ 1, 1 });
                builder.refStore(out_r, acc_out.to(c.out_dtype));
            }
        };
        if (cfg.saveAcc()) {
            var if_last = b.openIf(is_last_k);
            {
                store_unpadded.emit(b, cfg, out_ref, acc_n);
                if_last.close();
            }
        } else {
            store_unpadded.emit(b, cfg, out_ref, acc_n);
        }
    }
}

fn bodyOnline(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, scratches: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
    return pipelineBody(false, b, indices, refs, scratches, ctx_opaque);
}

fn bodyPreQuant(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, scratches: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
    return pipelineBody(true, b, indices, refs, scratches, ctx_opaque);
}

fn runImpl(comptime has_lhs_scale: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateConfig(cfg);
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

    const acc_scratch: ?mtt.Value = if (cfg.saveAcc()) b.memRefAlloca(&.{ cfg.bmVec(), cfg.bn }, .f32, .vmem) else null;
    const rhs_s_f32_scratch: ?mtt.Value = if (canPredecodeRhsScale(cfg))
        b.memRefAlloca(&.{ cfg.n_s_pad, cfg.k_s_pad }, .f32, .vmem)
    else
        null;
    const predecoded_rhs_scale_in_prologue = (!has_batch and rhs_s_f32_scratch != null);
    const lhs_pad_scratch: ?mtt.Value = if (!has_batch and cfg.nBatch() == 1 and cfg.nIn() == 1 and cfg.bm < cfg.bmVec())
        b.memRefAlloca(&.{ cfg.bmVec(), cfg.in_block_size }, .bf16, .vmem)
    else
        null;
    const has_prologue = predecoded_rhs_scale_in_prologue or lhs_pad_scratch != null;

    const ctx = a_arena.create(PipeCtx) catch @panic("w8a16 PipeCtx OOM");
    ctx.* = .{
        .cfg = cfg,
        .acc_scratch = acc_scratch,
        .rhs_s_f32_scratch = rhs_s_f32_scratch,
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

    if (has_lhs_scale) {
        const lhs_scale_spec = pipeline.PipeSpec{
            .full_shape = lhs_scale_shape,
            .dtype = cfg.lhs_scale_dtype,
            .block_shape = lhs_scale_block_dims,
            .index_map = lhsScaleIndexMap,
            .index_map_ctx = ctx,
            .buffer_count = if (has_batch or cfg.nBatch() > 1 or cfg.nIn() > 1) 2 else null,
        };
        try pipeline.emitPipeline(b, &.{ args.lhs, args.rhs, args.rhs_scale, args.lhs_scale, args.out }, &.{}, .{
            .body = bodyPreQuant,
            .body_ctx = ctx,
            .prologue = if (has_prologue) pipelinePrologue else null,
            .grid = grid.constSlice(),
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec, lhs_scale_spec },
            .out_specs = &.{out_spec},
        });
    } else {
        try pipeline.emitPipeline(b, &.{ args.lhs, args.rhs, args.rhs_scale, args.out }, &.{}, .{
            .body = bodyOnline,
            .body_ctx = ctx,
            .prologue = if (has_prologue) pipelinePrologue else null,
            .grid = grid.constSlice(),
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec },
            .out_specs = &.{out_spec},
        });
    }
}

pub fn run(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, b, cfg);
}

pub fn runPreQuant(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(true, b, cfg);
}

pub const Kernel = mtt_kernel.Kernel(Cfg, .{
    .name = "w8a16",
    .inputs = &.{ "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = run,
});

pub const PreQuantKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "w8a16_prequant",
    .inputs = &.{ "lhs", "rhs", "lhs_scale", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runPreQuant,
});

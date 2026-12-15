//! Shared Mosaic TPU scale decoding, expansion, broadcasting, and 1D row/channel loading helpers.
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");
const vmem = @import("vmem.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const Vmem2D = vmem.Vmem2D;

/// Decodes a 2D VMEM vector `<rows x cols x dt>` into `<rows x cols x f32>`.
/// On TPU v7/v7x, uses hardware `.f8e8m0 -> .f32` conversion directly; on older targets,
/// falls back to exact integer bit construction (`0 -> 2^-127`, `255 -> NaN`).
pub fn decodeScaleVecToF32(b: *mtt.Builder, vec: mtt.Value, shape: []const i64, dt: mtt.DType, cap: Capability) mtt.Value {
    return switch (dt) {
        .f32 => vec,
        .bf16, .f16, .f8e4m3fn, .f8e5m2 => b.arithExtf(vec, .f32),
        .f8e8m0, .i8 => blk: {
            if (cap == .v7 or cap == .v7x) {
                const as_e8m0 = if (dt == .i8) b.bitCast(vec, .f8e8m0) else vec;
                break :blk as_e8m0.to(.f32);
            }
            const as_i8 = if (dt == .f8e8m0) b.bitCast(vec, .i8) else vec;
            const exp_u32 = b.extui(as_i8, .i32);
            const normal_bits = b.shli(exp_u32, b.splat(@as(i32, 23), shape, .i32));
            const is_zero = b.cmpi(.eq, exp_u32, b.zeros(shape, .i32));
            const with_zero = b.select(is_zero, b.splat(@as(i32, 1 << 22), shape, .i32), normal_bits);
            const is_255 = b.cmpi(.eq, exp_u32, b.splat(@as(i32, 255), shape, .i32));
            const bits = b.select(is_255, b.splat(@as(i32, 0x7fc0_0000), shape, .i32), with_zero);
            break :blk b.bitCast(bits, .f32);
        },
        else => @panic("quant.scale.decodeScaleVecToF32: unsupported scale dtype"),
    };
}

/// Expands `<rows x 128 x f32>` across 256 columns for `block == 32` or `block == 128`,
/// starting at `col_off_in_128` (`0..120` for `block=32`, `0..126` for `block=128`).
pub fn expandScaleCols128To256(
    b: *mtt.Builder,
    s_128: mtt.Value,
    rows: i64,
    col_off_in_128: mtt.Value,
    block: i64,
    hoisted_grp_32: ?mtt.Value,
) mtt.Value {
    if (block == 32) {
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
    std.debug.assert(block == 128);
    const half0 = b.dynamicGather(s_128, b.splat(col_off_in_128, &.{ rows, 128 }, .i32), &.{1});
    const half1 = b.dynamicGather(s_128, b.splat(b.addi(col_off_in_128, b.constant(.i32, 1)), &.{ rows, 128 }, .i32), &.{1});
    return b.concatenate(&.{ half0, half1 }, 1);
}

/// Broadcasts row `row` of `<rows x 256 x f32>` to `<128 x 256 x bf16>` via one `[16, 256]`
/// BF16 broadcast followed by three free register concats (zero dynamic gathers).
pub fn broadcastScaleRow128Bf16(b: *mtt.Builder, s_256_f32: mtt.Value, row: i64) mtt.Value {
    const row_r = b.vectorExtractStridedSlice(s_256_f32, &.{ row, 0 }, &.{ 1, 256 }, &.{ 1, 1 });
    const row_16 = b.broadcastTo(row_r, &.{ 16, 256 }).to(.bf16);
    const row_32 = b.concatenate(&.{ row_16, row_16 }, 0);
    const row_64 = b.concatenate(&.{ row_32, row_32 }, 0);
    return b.concatenate(&.{ row_64, row_64 }, 0);
}

/// Loads `[8, 256] f32` covering 8 K-blocks (1024 K elements) x 2 N-blocks (256 N cols) from
/// a K-major `[scale_k_rows, scale_n_cols]` `fp8_block128` scale buffer.
/// `n_blk_start` must be even so `(n_blk_start, n_blk_start + 1)` never crosses a 128-lane boundary.
pub fn loadFp8Block128ScaleGroup8x256(
    b: *mtt.Builder,
    scales: Vmem2D,
    scale_dt: mtt.DType,
    cap: Capability,
    scale_n_cols: i64,
    k_blk_base: mtt.Value,
    k_blk_static: ?i64,
    n_blk_start: mtt.Value,
) mtt.Value {
    const s_8x128_raw, const c0 = if (scale_n_cols == 128) blk: {
        const raw = if (k_blk_static) |ks|
            scales.load(b, ks, 0, 8, 128)
        else
            scales.sliceLoadDyn(b, b.assumeMultiple(k_blk_base, 8), b.constant(.i32, 0), 8, 128);
        break :blk .{ raw, n_blk_start };
    } else blk: {
        const c128 = b.constant(.i32, 128);
        const col_base = b.assumeMultiple(b.muli(b.divui(n_blk_start, c128), c128), 128);
        const col_off = b.remui(n_blk_start, c128);
        const row_base = b.assumeMultiple(k_blk_base, 8);
        const raw = scales.sliceLoadDyn(b, row_base, col_base, 8, 128);
        break :blk .{ raw, col_off };
    };
    const s_8x128 = decodeScaleVecToF32(b, s_8x128_raw, &.{ 8, 128 }, scale_dt, cap);
    return expandScaleCols128To256(b, s_8x128, 8, c0, 128, null);
}

/// Decodes `[s_rows, 256]` K-major E8M0 (`.i8`/`.f8e8m0`) scales from `scales` at `(k_blk, rhs_n0)`
/// into F32 scratch VMEM `[32, ...]` at `(0, dst_n0)`.
pub fn refreshE8m0Scratch256(
    b: *mtt.Builder,
    scales: Vmem2D,
    s_f32_scratch: mtt.Value,
    k_blk: i64,
    s_rows: i64,
    rhs_n0: i64,
    dst_n0: i64,
    scale_dt: mtt.DType,
    cap: Capability,
) void {
    inline for ([2]i64{ 0, 128 }) |off| {
        const s_raw = scales.load(b, k_blk, rhs_n0 + off, s_rows, 128);
        const s_f32 = decodeScaleVecToF32(b, s_raw, &.{ s_rows, 128 }, scale_dt, cap);
        b.vectorStoreAt(s_f32_scratch, s_f32, &.{ b.constIndex(0), b.constIndex(dst_n0 + off) });
    }
}

/// Loads `[tile_m, 256] f32` per-row scales starting at dynamic row `m_start` from compact VMEM
/// `[align8(ceil(M / 128)), 128] f32`. Requires `tile_m <= 128` and `128 % tile_m == 0`.
pub fn loadRowScaleTile256(
    b: *mtt.Builder,
    weights_vmem: mtt.Value,
    m_start: mtt.Value,
    tile_m: i64,
) mtt.Value {
    std.debug.assert(tile_m <= 128 and @mod(128, tile_m) == 0);
    const c8 = b.constant(.i32, 8);
    const c128 = b.constant(.i32, 128);
    const c0_idx = b.constIndex(0);
    const row_id = b.divsi(m_start, c128);
    const col_off = b.remsi(m_start, c128);
    const blk_row = b.muli(b.divsi(row_id, c8), c8);
    const sub_row = b.remsi(row_id, c8);
    const w_8 = b.vectorLoadShape(weights_vmem, &.{ b.toIndex(blk_row), c0_idx }, &.{ 8, 128 });
    const rmask = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(sub_row, &.{ 8, 128 }));
    const w_1x128 = b.shapeCast(
        b.multiReduction(.add, b.select(rmask, w_8, b.zeros(&.{ 8, 128 }, .f32)), b.zeros(&.{128}, .f32), &.{0}),
        &.{ 1, 128 },
    );
    const w_bc = b.broadcastTo(w_1x128, &.{ tile_m, 128 });
    const gather_idx = b.addi(b.iota(&.{ tile_m, 128 }, .i32, &.{0}), b.broadcastTo(col_off, &.{ tile_m, 128 }));
    const w_tile = b.dynamicGather(w_bc, gather_idx, &.{1});
    return b.concatenate(&.{ w_tile, w_tile }, 1);
}

/// Loads `[rows, 256] f32` per-channel column scales for `[n_off .. n_off + 256]` (where `n_off % 256 == 0`)
/// from a compact `[align8(N_pad / 128), 128] f32` VMEM buffer. Caches one `[8, 128] f32` VREG
/// across 4 consecutive 256-column steps (zero gathers).
pub fn loadChannelScale256(
    b: *mtt.Builder,
    ch_vmem: mtt.Value,
    n_off: i64,
    rows: i64,
    cached_blk_row: *i64,
    cached_vec: *?mtt.Value,
) mtt.Value {
    std.debug.assert(@mod(n_off, 256) == 0);
    const row0 = @divExact(n_off, 128);
    const blk_row = @divFloor(row0, 8) * 8;
    const sub = @mod(row0, 8);
    if (cached_vec.* == null or cached_blk_row.* != blk_row) {
        cached_vec.* = b.vectorLoadShape(ch_vmem, &.{ b.constIndex(blk_row), b.constIndex(0) }, &.{ 8, 128 });
        cached_blk_row.* = blk_row;
    }
    const v8 = cached_vec.*.?;
    const lo = b.vectorExtractStridedSlice(v8, &.{ sub, 0 }, &.{ 1, 128 }, &.{ 1, 1 });
    const hi = b.vectorExtractStridedSlice(v8, &.{ sub + 1, 0 }, &.{ 1, 128 }, &.{ 1, 1 });
    const row_256 = b.concatenate(&.{ lo, hi }, 1);
    return b.broadcastTo(row_256, &.{ rows, 256 });
}

//! Shared Mosaic TPU LHS activation tile loading (BF16, F32, pre-quantized block FP8, native A8W8 FP8).
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");
const scale = @import("scale.zig");

const Capability = zml.platform.tpu.ComputeCapability;

pub const LhsTileSpec = struct {
    lhs_ref: mtt.Value,
    lhs_s_ref: ?mtt.Value = null,
    lhs_dtype: mtt.DType,
    lhs_scale_dtype: mtt.DType = .f32,
    lhs_block_k: i64 = 0,
    orig_bm: i64,
    rows: i64,
    /// Total valid K in `lhs_ref` (may be `size_k % 256 == 128` for MoE tail padding).
    valid_k: i64,
    capability: Capability,
};

/// Loads `<rows x 256 x bf16>` LHS tile for `k_step` (zero-padding `orig_bm..rows` and `k_len..256`).
pub fn loadLhsTileBf16(b: *mtt.Builder, spec: LhsTileSpec, k_step: usize, k_off: i64) mtt.Value {
    const c0 = b.constIndex(0);
    const k_len = @min(@as(i64, 256), spec.valid_k - k_off);
    if (spec.orig_bm < spec.rows) {
        std.debug.assert(k_len == 256);
        const x_valid = b.vectorLoadShape(spec.lhs_ref, &.{ c0, b.constIndex(k_off) }, &.{ spec.orig_bm, 256 });
        return b.concatenate(&.{ x_valid, b.zeros(&.{ spec.rows - spec.orig_bm, 256 }, .bf16) }, 0);
    }
    const x_raw = b.vectorLoadShape(spec.lhs_ref, &.{ c0, b.constIndex(k_off) }, &.{ spec.rows, k_len });
    if (spec.lhs_dtype == .bf16) {
        if (k_len == 256) return x_raw;
        return b.concatenate(&.{ x_raw, b.zeros(&.{ spec.rows, 256 - k_len }, .bf16) }, 1);
    }
    if (spec.lhs_dtype == .f32) {
        const x_bf16 = b.arithTruncf(x_raw, .bf16);
        if (k_len == 256) return x_bf16;
        return b.concatenate(&.{ x_bf16, b.zeros(&.{ spec.rows, 256 - k_len }, .bf16) }, 1);
    }

    // Pre-quantized FP8 LHS (`f8e4m3fn` or `f8e5m2`).
    std.debug.assert(k_len == 256);
    const x_f32 = b.arithExtf(x_raw, .f32);
    if (spec.lhs_block_k == 0) {
        return b.arithTruncf(x_f32, .bf16);
    }

    const ls_win = spec.lhs_s_ref.?;
    const k_s_per_step = @divExact(256, spec.lhs_block_k);
    const k_s_local = @as(i64, @intCast(k_step)) * k_s_per_step;
    const col_base = @divFloor(k_s_local, 128) * 128;
    const col_off = b.constant(.i32, @mod(k_s_local, 128));
    const s_128 = b.vectorLoadShape(ls_win, &.{ c0, b.constIndex(col_base) }, &.{ spec.rows, 128 });
    const s_128_f32 = scale.decodeScaleVecToF32(b, s_128, &.{ spec.rows, 128 }, spec.lhs_scale_dtype, spec.capability);
    const scale_256 = scale.expandScaleCols128To256(b, s_128_f32, spec.rows, col_off, spec.lhs_block_k, null);
    return b.arithTruncf(b.mulf(x_f32, scale_256), .bf16);
}

/// Loads `<rows x 256 x f8e4m3fn>` (or `f8e5m2`) directly for native A8W8 FP8 MXU (0 VPU ops).
pub fn loadLhsTileFp8(b: *mtt.Builder, lhs_ref: mtt.Value, k_off: i64, rows: i64) mtt.Value {
    return b.vectorLoadShape(lhs_ref, &.{ b.constIndex(0), b.constIndex(k_off) }, &.{ rows, 256 });
}

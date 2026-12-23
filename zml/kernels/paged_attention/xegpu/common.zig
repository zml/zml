//! Shared helpers for Intel XeGPU (Xe2 / Battlemage, SIMD16) paged attention kernels:
//! - Subgroup reductions (`warpSum16`, `warpMax16`) and math helpers
//! - Packed-sequence lookup (`findSeqId`), page-table addressing (`computeTileRow`),
//!   relative bias (`loadRelBiasLog2`), and sink finalization (`finalizeScale`)
//! - Dynamic Xe-core count normalization (`normalizeXeCores`)
//! - Bit-exact, FTZ-safe FP8 (`f8e4m3fn`, `f8e5m2`) dequantization on load
//!   (both scalar byte and 4-dword vectorized DPAS-operand unpack)

const std = @import("std");

const zml = @import("zml/core");
const xe = zml.kernel.xegpu;

pub const Builder = xe.Builder;
pub const DType = xe.DType;
pub const Value = xe.Value;

pub const log2e: f32 = std.math.log2e;
pub const neg_large: f32 = -3.4028234e+38;
pub const sink_valid_threshold: f32 = -1.0e37;
pub const tile_k: i64 = 16;
pub const default_xe_cores: i64 = 32;

/// Returns whether `dt` is a supported 8-bit floating-point KV cache format.
pub fn isFp8(dt: DType) bool {
    return dt == .f8e4m3fn or dt == .f8e5m2;
}

/// Normalizes a device core count to Xe-cores.
/// Falls back to `default_xe_cores` (32, Arc Pro B70) when `core_count <= 0`,
/// and converts XVE-level counts (`>= 128`, e.g. 256 XVEs on B70) by dividing by 8.
pub fn normalizeXeCores(core_count: i64) i64 {
    if (core_count <= 0) return default_xe_cores;
    return if (core_count >= 128) @divTrunc(core_count, 8) else core_count;
}

pub fn warpSum16(v: Value) Value {
    var x = v;
    inline for (.{ 8, 4, 2, 1 }) |off| {
        x = x.add(x.shuffleXor(off, 16));
    }
    return x;
}

pub fn warpMax16(v: Value) Value {
    var x = v;
    inline for (.{ 8, 4, 2, 1 }) |off| {
        const other = x.shuffleXor(off, 16);
        x = x.gt(other).select(x, other);
    }
    return x;
}

pub fn fmax(a: Value, b_val: Value) Value {
    return a.gt(b_val).select(a, b_val);
}

pub fn clampI32(v: Value, lo: anytype, hi: anytype) Value {
    return v.max(lo).min(hi);
}

/// Branchless binary search over `query_start_len[0..num_seqs]` for the largest
/// sequence index `s` with `query_start_len[s] <= q_idx_i32`.
/// Assumes `0 <= q_idx_i32 < query_start_len[num_seqs]`.
pub fn findSeqId(b: *Builder, query_start_len: Value, q_idx_i32: Value, num_seqs: i64) Value {
    if (num_seqs <= 1) return b.constant(.i32, 0);
    const iters: i64 = @intCast(std.math.log2_int_ceil(u64, @intCast(num_seqs)));
    var loop = b.openFor(0, iters, 1, .{
        b.constant(.i32, 0),
        b.constant(.i32, num_seqs - 1),
    });
    {
        const lo = loop.carried[0];
        const hi = loop.carried[1];
        const mid = lo.add(hi).add(1).shrS(1);
        const start_mid = b.memrefLoad(query_start_len, .{mid});
        const go_right = start_mid.le(q_idx_i32);
        const next_lo = go_right.select(mid, lo);
        const next_hi = go_right.select(hi, mid.sub(1));
        loop.yield(.{ next_lo, next_hi });
    }
    return loop.results[0];
}

/// Resolves a 16-key tile index `tile_idx` to a flattened KV-cache row offset
/// `phys_page * page_size + in_page_tile * 16`. Requires `page_size % 16 == 0`.
pub fn computeTileRow(
    b: *Builder,
    block_table: Value,
    seq_id: Value,
    tile_idx: Value,
    page_size: i64,
) Value {
    const tiles_per_page = @divExact(page_size, tile_k);
    if (tiles_per_page == 1) {
        const phys_page = b.memrefLoad(block_table, .{ seq_id, tile_idx }).toIndex();
        return phys_page.mul(page_size);
    }
    const tpp_u: u64 = @intCast(tiles_per_page);
    if (std.math.isPowerOfTwo(tpp_u)) {
        const shift: i32 = @intCast(std.math.log2_int(u64, tpp_u));
        const mask: i32 = @intCast(tiles_per_page - 1);
        const t_i32 = tile_idx.fromIndex(.i32);
        const log_page = t_i32.shrU(b.constant(.i32, shift)).toIndex();
        const in_page_tile = t_i32.bitAnd(b.constant(.i32, mask)).toIndex();
        const phys_page = b.memrefLoad(block_table, .{ seq_id, log_page }).toIndex();
        return phys_page.mul(page_size).add(in_page_tile.mul(tile_k));
    }
    const log_page = tile_idx.divUnsigned(tiles_per_page);
    const in_page_tile = tile_idx.remUnsigned(tiles_per_page);
    const phys_page = b.memrefLoad(block_table, .{ seq_id, log_page }).toIndex();
    return phys_page.mul(page_size).add(in_page_tile.mul(tile_k));
}

pub fn loadRelBiasLog2(
    b: *Builder,
    rel_bias: Value,
    q_idx: Value,
    h_safe: Value,
    distance: Value,
    valid: Value,
    bias_extent: i64,
) Value {
    const zero = b.constant(.i32, 0);
    const extent_v = b.constant(.i32, bias_extent);
    const in_bias = valid.bitAnd(distance.ge(zero)).bitAnd(distance.lt(extent_v));
    const safe_dist = clampI32(distance, zero, b.constant(.i32, bias_extent - 1));
    const raw = b.memrefLoad(rel_bias, .{ q_idx, h_safe, safe_dist }).to(.f32);
    return in_bias.select(raw.mul(log2e), b.constant(.f32, 0.0));
}

/// Computes the final output multiplier `alpha / l_final` incorporating an
/// optional sink logit (safe for `-inf` disabled sinks and empty rows).
pub fn finalizeScale(
    b: *Builder,
    m: Value,
    l: Value,
    sinks: Value,
    q_idx: Value,
    h_safe: Value,
    has_sinks: bool,
) Value {
    const zero_f = b.constant(.f32, 0.0);
    const one_f = b.constant(.f32, 1.0);
    if (!has_sinks) {
        return l.gt(zero_f).select(one_f.div(l), zero_f);
    }
    const s = b.memrefLoad(sinks, .{ q_idx, h_safe }).mul(log2e);
    const s_valid = s.gt(b.constant(.f32, sink_valid_threshold));
    const m_final = s_valid.select(fmax(m, s), m);
    const alpha_f = m.sub(m_final).exp2();
    const s_diff = s_valid.select(s.sub(m_final), b.constant(.f32, -1000.0));
    const sink_w = s_valid.select(s_diff.exp2(), zero_f);
    const l_final = l.mul(alpha_f).add(sink_w);
    return l.gt(zero_f).bitAnd(l_final.gt(zero_f)).select(alpha_f.div(l_final), zero_f);
}

// =============================================================================
// Bit-exact, FTZ-safe FP8 (f8e4m3fn / f8e5m2) dequantization
// =============================================================================

/// Decodes a single FP8 byte (loaded as `i8` from a bitcast `u8` memref) to `f32`.
/// Pure ALU, zero subnormal intermediates (immune to fastmath FTZ), and bit-exact
/// across all 256 bit patterns for both `f8e4m3fn` and `f8e5m2`.
pub fn decodeFp8ByteToF32(b: *Builder, byte_i8: Value, kv_dtype: DType) Value {
    switch (kv_dtype) {
        .f8e5m2 => {
            // IEEE E5M2 shares sign + 5-bit exponent (bias 15) with IEEE f16:
            // shifting left by 8 bits into i16 and bitcasting is bit-exact for all 256 patterns.
            const bits_i16 = byte_i8.toUnsigned(.i16).shl(8);
            return bits_i16.bitCast(.f16).to(.f32);
        },
        .f8e4m3fn => {
            const u = byte_i8.toUnsigned(.i32);
            const sign = u.bitAnd(0x80).shl(24);
            const mag = u.bitAnd(0x7F);
            const mag_shl = mag.shl(20);
            // Normal (e >= 1, mag >= 8): bias diff is 127 - 7 = 120 -> 120 << 23 = 0x3C000000.
            const norm_bits = sign.bitOr(mag_shl.add(0x3C000000));
            // Subnormal/zero (e == 0, mag < 8): bitcast<f32>(0x3C800000 | (m << 20)) - 2^-6
            // yields exact m * 2^-9 with normal f32 operands (zero subnormals).
            const prev_fm = b.fast_math;
            b.setFastMath(false);
            const sub_biased = b.constant(.i32, 0x3C800000).bitOr(mag_shl).bitCast(.f32);
            const sub_mag = sub_biased.sub(b.constant(.f32, 0.015625));
            b.setFastMath(prev_fm);
            const sub_bits = sign.bitOr(sub_mag.bitCast(.i32));
            const is_sub = mag.lt(8);
            const is_nan = mag.eq(0x7F);
            const finite_bits = is_sub.select(sub_bits, norm_bits);
            const final_bits = is_nan.select(sign.bitOr(0x7FC00000), finite_bits);
            return final_bits.bitCast(.f32);
        },
        else => unreachable,
    }
}

/// Decodes a single FP8 byte (`i8`) to `dst_dtype` (`bf16`, `f16`, or `f32`).
pub fn decodeFp8ByteToDType(b: *Builder, byte_i8: Value, kv_dtype: DType, dst_dtype: DType) Value {
    if (kv_dtype == .f8e5m2 and dst_dtype == .f16) {
        return byte_i8.toUnsigned(.i16).shl(8).bitCast(.f16);
    }
    const f32_val = decodeFp8ByteToF32(b, byte_i8, kv_dtype);
    return if (dst_dtype == .f32) f32_val else f32_val.to(dst_dtype);
}

fn decodeF8E4M3ByteVec4ToF32Bits(b: *Builder, w4_i32: Value, comptime byte_idx: usize) Value {
    const shifted = if (byte_idx == 0) w4_i32 else w4_i32.shrU(@as(i32, byte_idx * 8));
    const u = shifted.bitAnd(0xFF);
    const sign = u.bitAnd(0x80).shl(24);
    const mag = u.bitAnd(0x7F);
    const mag_shl = mag.shl(20);
    const norm_bits = sign.bitOr(mag_shl.add(0x3C000000));
    const prev_fm = b.fast_math;
    b.setFastMath(false);
    const sub_biased = b.splat(&.{4}, .i32, 0x3C800000).bitOr(mag_shl).bitCast(.f32);
    const sub_mag = sub_biased.sub(b.splat(&.{4}, .f32, 0.015625));
    b.setFastMath(prev_fm);
    const sub_bits = sign.bitOr(sub_mag.bitCast(.i32));
    const is_sub = mag.lt(8);
    const is_nan = mag.eq(0x7F);
    const finite_bits = is_sub.select(sub_bits, norm_bits);
    return is_nan.select(sign.bitOr(0x7FC00000), finite_bits);
}

fn unpackF8E5M2DwordsToF16(b: *Builder, w4_i32: Value) Value {
    const mask_b0 = b.splat(&.{4}, .i32, 0x000000FF);
    const mask_b1 = b.splat(&.{4}, .i32, 0x0000FF00);
    const mask_b3 = b.splat(&.{4}, .i32, @as(i32, @bitCast(@as(u32, 0xFF000000))));
    const pair01 = w4_i32.bitAnd(mask_b0).shl(8).bitOr(w4_i32.bitAnd(mask_b1).shl(16));
    const pair23 = w4_i32.shrU(8).bitAnd(mask_b1).bitOr(w4_i32.bitAnd(mask_b3));
    var packed8 = b.splat(&.{8}, .i32, 0);
    inline for (0..4) |j| {
        packed8 = packed8.insert(&.{@as(i64, 2 * j)}, pair01.extract(&.{@as(i64, j)}));
        packed8 = packed8.insert(&.{@as(i64, 2 * j + 1)}, pair23.extract(&.{@as(i64, j)}));
    }
    return packed8.bitCast(.f16);
}

/// Unpacks 4 packed `i32` dwords (16 contiguous FP8 bytes in lane-local DPAS order)
/// directly into `vector<16 x dst_dtype>` (`bf16` or `f16`) for Xe2 XMX DPAS.
pub fn unpack4Fp8DwordsTo16(b: *Builder, w4_i32: Value, kv_dtype: DType, dst_dtype: DType) Value {
    std.debug.assert(dst_dtype == .bf16 or dst_dtype == .f16);
    switch (kv_dtype) {
        .f8e5m2 => {
            const f16_16 = unpackF8E5M2DwordsToF16(b, w4_i32);
            if (dst_dtype == .f16) return f16_16;
            // Every f8e5m2 value (2 mantissa bits) is exact in f32 and bf16.
            return f16_16.to(.f32).to(.bf16);
        },
        .f8e4m3fn => {
            const b0 = decodeF8E4M3ByteVec4ToF32Bits(b, w4_i32, 0);
            const b1 = decodeF8E4M3ByteVec4ToF32Bits(b, w4_i32, 1);
            const b2 = decodeF8E4M3ByteVec4ToF32Bits(b, w4_i32, 2);
            const b3 = decodeF8E4M3ByteVec4ToF32Bits(b, w4_i32, 3);
            if (dst_dtype == .bf16) {
                // Every f8e4m3fn value (3 mantissa bits) has low 16 bits == 0 in f32,
                // so taking the top 16 bits of each f32 word is bit-exact bf16.
                const hi16_mask = b.splat(&.{4}, .i32, @as(i32, @bitCast(@as(u32, 0xFFFF0000))));
                const pair01 = b0.shrU(16).bitOr(b1.bitAnd(hi16_mask));
                const pair23 = b2.shrU(16).bitOr(b3.bitAnd(hi16_mask));
                var packed8 = b.splat(&.{8}, .i32, 0);
                inline for (0..4) |j| {
                    packed8 = packed8.insert(&.{@as(i64, 2 * j)}, pair01.extract(&.{@as(i64, j)}));
                    packed8 = packed8.insert(&.{@as(i64, 2 * j + 1)}, pair23.extract(&.{@as(i64, j)}));
                }
                return packed8.bitCast(.bf16);
            }
            const f0 = b0.bitCast(.f32).to(.f16);
            const f1 = b1.bitCast(.f32).to(.f16);
            const f2 = b2.bitCast(.f32).to(.f16);
            const f3 = b3.bitCast(.f32).to(.f16);
            var out = b.splat(&.{16}, .f16, 0.0);
            inline for (0..4) |j| {
                out = out.insert(&.{@as(i64, 4 * j + 0)}, f0.extract(&.{@as(i64, j)}));
                out = out.insert(&.{@as(i64, 4 * j + 1)}, f1.extract(&.{@as(i64, j)}));
                out = out.insert(&.{@as(i64, 4 * j + 2)}, f2.extract(&.{@as(i64, j)}));
                out = out.insert(&.{@as(i64, 4 * j + 3)}, f3.extract(&.{@as(i64, j)}));
            }
            return out;
        },
        else => unreachable,
    }
}

/// Splits a `vector<8xi32>` (32 FP8 bytes from `16x8xi32` transpose load) into
/// two `vector<4xi32>` halves (16 FP8 bytes each).
pub fn split8To4(b: *Builder, w8_i32: Value) [2]Value {
    var lo = b.splat(&.{4}, .i32, 0);
    var hi = b.splat(&.{4}, .i32, 0);
    inline for (0..4) |j| {
        lo = lo.insert(&.{@as(i64, j)}, w8_i32.extract(&.{@as(i64, j)}));
        hi = hi.insert(&.{@as(i64, j)}, w8_i32.extract(&.{@as(i64, j + 4)}));
    }
    return .{ lo, hi };
}

// =============================================================================
// CPU unit tests (zero GPU)
// =============================================================================

fn refDecodeF8E4M3FN(byte: u8) f32 {
    const u: u32 = byte;
    const sign: u32 = (u & 0x80) << 24;
    const mag: u32 = u & 0x7F;
    const mag_shl: u32 = mag << 20;
    const norm_bits: u32 = sign | (mag_shl +% 0x3C000000);
    const sub_biased: f32 = @bitCast(@as(u32, 0x3C800000) | mag_shl);
    const sub_mag: f32 = sub_biased - 0.015625;
    const sub_bits: u32 = sign | @as(u32, @bitCast(sub_mag));
    const finite_bits: u32 = if (mag < 8) sub_bits else norm_bits;
    const final_bits: u32 = if (mag == 0x7F) (sign | 0x7FC00000) else finite_bits;
    return @bitCast(final_bits);
}

fn refDecodeF8E5M2(byte: u8) f32 {
    const bits_u16: u16 = @as(u16, byte) << 8;
    const h: f16 = @bitCast(bits_u16);
    return @floatCast(h);
}

test "normalizeXeCores handles fallback, Xe-core counts, and XVE counts" {
    try std.testing.expectEqual(@as(i64, 32), normalizeXeCores(0));
    try std.testing.expectEqual(@as(i64, 32), normalizeXeCores(-1));
    try std.testing.expectEqual(@as(i64, 16), normalizeXeCores(16));
    try std.testing.expectEqual(@as(i64, 20), normalizeXeCores(20));
    try std.testing.expectEqual(@as(i64, 32), normalizeXeCores(32));
    try std.testing.expectEqual(@as(i64, 64), normalizeXeCores(64));
    try std.testing.expectEqual(@as(i64, 16), normalizeXeCores(128));
    try std.testing.expectEqual(@as(i64, 32), normalizeXeCores(256));
    try std.testing.expectEqual(@as(i64, 64), normalizeXeCores(512));
}

fn specF8E4M3FN(byte: u8) ?f32 {
    const sign: f32 = if ((byte & 0x80) != 0) -1.0 else 1.0;
    const exp: i32 = @intCast((byte >> 3) & 0xF);
    const mant: u32 = byte & 0x7;
    if (exp == 15 and mant == 7) return null; // NaN
    if (exp == 0) {
        if (mant == 0) return if ((byte & 0x80) != 0) -0.0 else 0.0;
        return sign * std.math.ldexp(@as(f32, @floatFromInt(mant)), -9);
    }
    const sig: f32 = 1.0 + @as(f32, @floatFromInt(mant)) / 8.0;
    return sign * std.math.ldexp(sig, exp - 7);
}

fn specF8E5M2(byte: u8) ?f32 {
    const sign: f32 = if ((byte & 0x80) != 0) -1.0 else 1.0;
    const exp: i32 = @intCast((byte >> 2) & 0x1F);
    const mant: u32 = byte & 0x3;
    if (exp == 31) {
        if (mant != 0) return null; // NaN
        return sign * std.math.inf(f32);
    }
    if (exp == 0) {
        if (mant == 0) return if ((byte & 0x80) != 0) -0.0 else 0.0;
        return sign * std.math.ldexp(@as(f32, @floatFromInt(mant)), -16);
    }
    const sig: f32 = 1.0 + @as(f32, @floatFromInt(mant)) / 4.0;
    return sign * std.math.ldexp(sig, exp - 15);
}

test "FP8 bit-decode formulas are bit-exact for all 256 f8e4m3fn and f8e5m2 patterns" {
    for (0..256) |i| {
        const byte: u8 = @intCast(i);

        // f8e4m3fn (OCP E4M3FN spec)
        const got_e4 = refDecodeF8E4M3FN(byte);
        if (specF8E4M3FN(byte)) |want_e4| {
            try std.testing.expectEqual(@as(u32, @bitCast(want_e4)), @as(u32, @bitCast(got_e4)));
            // Also verify bf16 truncation via top 16 bits is lossless for every finite value.
            const bits_e4: u32 = @bitCast(got_e4);
            try std.testing.expectEqual(@as(u32, 0), bits_e4 & 0xFFFF);
            const bf: zml.floats.BFloat16 = @bitCast(@as(u16, @truncate(bits_e4 >> 16)));
            try std.testing.expectEqual(want_e4, bf.toF32());
        } else {
            try std.testing.expect(std.math.isNan(got_e4));
        }

        // f8e5m2 (IEEE E5M2 spec)
        const got_e5 = refDecodeF8E5M2(byte);
        if (specF8E5M2(byte)) |want_e5| {
            try std.testing.expectEqual(@as(u32, @bitCast(want_e5)), @as(u32, @bitCast(got_e5)));
        } else {
            try std.testing.expect(std.math.isNan(got_e5));
        }
    }
}

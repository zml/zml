//! Independent pure-std host FP64/FP32 oracle and bit-level IEEE/OCP codecs
//! for E2E verification of `zml.nn.scaledDot`, `zml.nn.Linear`, and `zml.quantization`.
//! Zero dependency on `zml` or `stdx` math.
const std = @import("std");

pub const fp8_e4m3_max: f64 = 448.0;
pub const fp8_e5m2_max: f64 = 57344.0;
pub const fp4_e2m1_max: f64 = 6.0;

pub const OperandDType = enum {
    f32,
    bf16,
    f8e4m3fn,
    f8e5m2,
    f4e2m1_packed,
};

pub const ScaleDType = enum {
    f32,
    bf16,
    f8e8m0,
};

pub const ScaleLayout = enum {
    /// `[B?, N_or_blocks, K_blocks]` (covers `[N, K/bk]`, `[N/bn_s, K/bk]`, `[N, 1]`, `[1, 1]`).
    nk_blocks,
    /// `[B?, K/bk, 1, N]` (kernel-native layout).
    k1n_blocks,
};

pub const ScaleSpec = struct {
    bytes: []const u8,
    dtype: ScaleDType,
    layout: ScaleLayout = .nk_blocks,
    /// Number of scale entries along the non-contracting (M or N) dimension.
    n_scales: usize,
    /// Number of scale entries along the contracting (K) dimension.
    k_scales: usize,
    /// Block size along M or N (e.g., 1 for per-channel, 128 for block128, M/N for per-tensor).
    block_n: usize,
    /// Block size along K (e.g., 32, 128, 256, 512, or K for per-channel/per-tensor).
    block_k: usize,
    /// Leading batch dimension (`1` if broadcast across batch).
    batch: usize = 1,
};

// ---------------------------------------------------------------------------
// Bit-level IEEE / OCP RNE codecs
// ---------------------------------------------------------------------------

pub fn decodeBF16(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn decodeBF16F64(bits: u16) f64 {
    return @floatCast(decodeBF16(bits));
}

pub fn encodeBF16(val: f32) u16 {
    const bits: u32 = @bitCast(val);
    const abs_bits = bits & 0x7FFF_FFFF;
    if (abs_bits > 0x7F80_0000) {
        // NaN: quiet and preserve sign.
        return @intCast((bits >> 16) | 0x0040);
    }
    if (abs_bits == 0x7F80_0000) {
        // +-Inf
        return @intCast(bits >> 16);
    }
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits + 0x7FFF + lsb;
    return @intCast(rounded >> 16);
}

pub fn decodeF8E4M3FN(bits: u8) f64 {
    const sign: u1 = @intCast(bits >> 7);
    const exp: u4 = @intCast((bits >> 3) & 0xF);
    const mant: u3 = @intCast(bits & 0x7);
    if (exp == 15 and mant == 7) return std.math.nan(f64);
    if (exp == 0) {
        if (mant == 0) return if (sign == 1) -0.0 else 0.0;
        const mag = @as(f64, @floatFromInt(mant)) * std.math.ldexp(@as(f64, 1.0), -9);
        return if (sign == 1) -mag else mag;
    }
    const mag = (1.0 + @as(f64, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f64, 1.0), @as(i32, exp) - 7);
    return if (sign == 1) -mag else mag;
}

/// Encodes `val` to OCP `F8E4M3FN` using exact IEEE RNE with `[-448, 448]` finite saturation
/// and exponent carry (`480.0` saturates to `±448.0` instead of becoming `NaN`).
pub fn encodeF8E4M3FN(val: f64) u8 {
    if (std.math.isNan(val)) return 0x7F;
    const sign_bit: u8 = if (std.math.signbit(val)) 0x80 else 0x00;
    if (std.math.isInf(val)) return sign_bit | 0x7F;

    const abs_val = @min(@abs(val), fp8_e4m3_max);
    if (abs_val == 0.0) return sign_bit;

    const fbits: u64 = @bitCast(abs_val);
    const f64_exp: i32 = @intCast((fbits >> 52) & 0x7FF);
    const f64_mant: u64 = fbits & ((@as(u64, 1) << 52) - 1);
    const e: i32 = f64_exp - 1023;

    if (e < -10) return sign_bit;
    if (e == -10) {
        // Halfway to smallest subnormal 2^-9; subnormal 0 is even so exact tie stays 0.
        return if (f64_mant > 0) (sign_bit | 0x01) else sign_bit;
    }

    const sig: u64 = (@as(u64, 1) << 52) | f64_mant;
    if (e <= -7) {
        // Subnormal range [2^-9, 2^-6): unit 2^-9.
        const shift: u6 = @intCast(43 - e);
        var q: u64 = sig >> shift;
        const rem: u64 = sig & ((@as(u64, 1) << shift) - 1);
        const half: u64 = @as(u64, 1) << (shift - 1);
        if (rem > half or (rem == half and (q & 1) == 1)) q += 1;
        // If q carries to 8, bit pattern 0x08 is E=1, M=0 (2^-6), which is exact.
        return sign_bit | @as(u8, @intCast(q));
    }

    // Normal range [2^-6, 448.0]: 3 mantissa bits.
    var q: u64 = sig >> 49;
    const rem: u64 = sig & ((@as(u64, 1) << 49) - 1);
    const half: u64 = @as(u64, 1) << 48;
    if (rem > half or (rem == half and (q & 1) == 1)) q += 1;

    var exp_field: i32 = e + 7;
    if (q >= 16) {
        q = 8;
        exp_field += 1;
    }
    const mant_field: u8 = @intCast(q & 0x7);
    if (exp_field > 15 or (exp_field == 15 and mant_field == 7)) {
        return sign_bit | 0x7E;
    }
    return sign_bit | (@as(u8, @intCast(exp_field)) << 3) | mant_field;
}

pub fn decodeF8E5M2(bits: u8) f64 {
    const sign: u1 = @intCast(bits >> 7);
    const exp: u5 = @intCast((bits >> 2) & 0x1F);
    const mant: u2 = @intCast(bits & 0x3);
    if (exp == 31) {
        if (mant != 0) return std.math.nan(f64);
        return if (sign == 1) -std.math.inf(f64) else std.math.inf(f64);
    }
    if (exp == 0) {
        if (mant == 0) return if (sign == 1) -0.0 else 0.0;
        const mag = @as(f64, @floatFromInt(mant)) * std.math.ldexp(@as(f64, 1.0), -16);
        return if (sign == 1) -mag else mag;
    }
    const mag = (1.0 + @as(f64, @floatFromInt(mant)) / 4.0) * std.math.ldexp(@as(f64, 1.0), @as(i32, exp) - 15);
    return if (sign == 1) -mag else mag;
}

pub fn encodeF8E5M2(val: f64) u8 {
    if (std.math.isNan(val)) return 0x7D;
    const sign_bit: u8 = if (std.math.signbit(val)) 0x80 else 0x00;
    if (std.math.isInf(val)) return sign_bit | 0x7C;

    const abs_val = @abs(val);
    if (abs_val == 0.0) return sign_bit;

    const fbits: u64 = @bitCast(abs_val);
    const f64_exp: i32 = @intCast((fbits >> 52) & 0x7FF);
    const f64_mant: u64 = fbits & ((@as(u64, 1) << 52) - 1);
    const e: i32 = f64_exp - 1023;

    if (e < -17) return sign_bit;
    if (e == -17) {
        return if (f64_mant > 0) (sign_bit | 0x01) else sign_bit;
    }
    if (e > 15) return sign_bit | 0x7C;

    const sig: u64 = (@as(u64, 1) << 52) | f64_mant;
    if (e <= -15) {
        const shift: u6 = @intCast(36 - e);
        var q: u64 = sig >> shift;
        const rem: u64 = sig & ((@as(u64, 1) << shift) - 1);
        const half: u64 = @as(u64, 1) << (shift - 1);
        if (rem > half or (rem == half and (q & 1) == 1)) q += 1;
        return sign_bit | @as(u8, @intCast(q));
    }

    var q: u64 = sig >> 50;
    const rem: u64 = sig & ((@as(u64, 1) << 50) - 1);
    const half: u64 = @as(u64, 1) << 49;
    if (rem > half or (rem == half and (q & 1) == 1)) q += 1;

    var exp_field: i32 = e + 15;
    if (q >= 8) {
        q = 4;
        exp_field += 1;
    }
    if (exp_field >= 31) return sign_bit | 0x7C;
    const mant_field: u8 = @intCast(q & 0x3);
    return sign_bit | (@as(u8, @intCast(exp_field)) << 2) | mant_field;
}

/// OCP MX E8M0 decode: `0x00 -> 2^-127` (matching `zml.floats.Float8E8M0.min_scale`),
/// `1..254 -> 2^(bits - 127)`, `0xFF -> NaN`.
pub fn decodeE8M0(bits: u8) f64 {
    if (bits == 0xFF) return std.math.nan(f64);
    if (bits == 0x00) return std.math.ldexp(@as(f64, 1.0), -127);
    return std.math.ldexp(@as(f64, 1.0), @as(i32, bits) - 127);
}

/// Smallest E8M0 power-of-two `2^e >= val`. Non-positive or `<= 2^-127` yields `0x00`;
/// `NaN` or `> 2^127` yields `0xFF`.
pub fn encodeCeilPow2E8M0(val: f64) u8 {
    if (std.math.isNan(val)) return 0xFF;
    if (val <= 0.0) return 0x00;
    if (std.math.isInf(val)) return 0xFF;
    const min_scale = std.math.ldexp(@as(f64, 1.0), -127);
    if (val <= min_scale) return 0x00;

    const fbits: u64 = @bitCast(val);
    const f64_exp: i32 = @intCast((fbits >> 52) & 0x7FF);
    const f64_mant: u64 = fbits & ((@as(u64, 1) << 52) - 1);
    const e: i32 = f64_exp - 1023;
    const ceil_e: i32 = e + @as(i32, @intFromBool(f64_mant != 0));
    if (ceil_e <= -127) return 0x00;
    if (ceil_e > 127) return 0xFF;
    return @intCast(ceil_e + 127);
}

pub const f4e2m1_lut = [16]f64{
    0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
};

pub fn decodeF4E2M1(nibble: u4) f64 {
    return f4e2m1_lut[nibble];
}

pub fn encodeF4E2M1(val: f64) u4 {
    const sign: u4 = if (std.math.signbit(val)) 0x8 else 0x0;
    const mag = @abs(val);
    const code: u4 = if (mag <= 0.25)
        0
    else if (mag < 0.75)
        1
    else if (mag <= 1.25)
        2
    else if (mag < 1.75)
        3
    else if (mag <= 2.5)
        4
    else if (mag < 3.5)
        5
    else if (mag <= 5.0)
        6
    else
        7;
    return sign | code;
}

/// Packs even index `lo` into bits `[3:0]` and odd index `hi` into bits `[7:4]`.
pub fn packF4E2M1Pair(lo: f64, hi: f64) u8 {
    return @as(u8, encodeF4E2M1(lo)) | (@as(u8, encodeF4E2M1(hi)) << 4);
}

pub fn unpackF4E2M1Pair(byte: u8) [2]f64 {
    return .{ decodeF4E2M1(@truncate(byte & 0xF)), decodeF4E2M1(@truncate(byte >> 4)) };
}

// ---------------------------------------------------------------------------
// Generic buffer readers / writers
// ---------------------------------------------------------------------------

pub fn decodeElementF64(bytes: []const u8, dtype: OperandDType, index: usize) f64 {
    return switch (dtype) {
        .f32 => blk: {
            const bits = std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
            const val: f32 = @bitCast(bits);
            break :blk @floatCast(val);
        },
        .bf16 => blk: {
            const bits = std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little);
            break :blk decodeBF16F64(bits);
        },
        .f8e4m3fn => decodeF8E4M3FN(bytes[index]),
        .f8e5m2 => decodeF8E5M2(bytes[index]),
        .f4e2m1_packed => blk: {
            const byte = bytes[index >> 1];
            const nibble: u4 = @intCast(if ((index & 1) == 0) (byte & 0xF) else (byte >> 4));
            break :blk decodeF4E2M1(nibble);
        },
    };
}

pub fn decodeScaleF64(bytes: []const u8, dtype: ScaleDType, index: usize) f64 {
    return switch (dtype) {
        .f32 => blk: {
            const bits = std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
            const val: f32 = @bitCast(bits);
            break :blk @floatCast(val);
        },
        .bf16 => decodeBF16F64(std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little)),
        .f8e8m0 => decodeE8M0(bytes[index]),
    };
}

pub fn encodeSliceF32(allocator: std.mem.Allocator, values: []const f64) ![]f32 {
    const out = try allocator.alloc(f32, values.len);
    for (values, out) |v, *dst| dst.* = @floatCast(v);
    return out;
}

pub fn encodeSliceBF16(allocator: std.mem.Allocator, values: []const f64) ![]u16 {
    const out = try allocator.alloc(u16, values.len);
    for (values, out) |v, *dst| dst.* = encodeBF16(@floatCast(v));
    return out;
}

pub fn encodeSliceF8E4M3FN(allocator: std.mem.Allocator, values: []const f64) ![]u8 {
    const out = try allocator.alloc(u8, values.len);
    for (values, out) |v, *dst| dst.* = encodeF8E4M3FN(v);
    return out;
}

pub fn encodeSliceF8E5M2(allocator: std.mem.Allocator, values: []const f64) ![]u8 {
    const out = try allocator.alloc(u8, values.len);
    for (values, out) |v, *dst| dst.* = encodeF8E5M2(v);
    return out;
}

pub fn encodeSliceE8M0(allocator: std.mem.Allocator, values: []const f64) ![]u8 {
    const out = try allocator.alloc(u8, values.len);
    for (values, out) |v, *dst| dst.* = encodeCeilPow2E8M0(v);
    return out;
}

pub fn encodeSlicePackedF4E2M1(allocator: std.mem.Allocator, values: []const f64) ![]u8 {
    std.debug.assert(values.len % 2 == 0);
    const out = try allocator.alloc(u8, values.len / 2);
    for (out, 0..) |*dst, i| {
        dst.* = packF4E2M1Pair(values[2 * i], values[2 * i + 1]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Scale indexing & dequantization / online FP8 quantization
// ---------------------------------------------------------------------------

pub fn scaleIndex(spec: ScaleSpec, b: usize, n: usize, k: usize) usize {
    const b_idx = if (spec.batch == 1) 0 else b;
    const ns = n / spec.block_n;
    const ks = k / spec.block_k;
    std.debug.assert(ns < spec.n_scales and ks < spec.k_scales);
    return switch (spec.layout) {
        .nk_blocks => (b_idx * spec.n_scales + ns) * spec.k_scales + ks,
        .k1n_blocks => (b_idx * spec.k_scales + ks) * spec.n_scales + ns,
    };
}

pub const DequantOpts = struct {
    /// For Mode Q Tier 3 (`bk < 256` on TPU): rounds `dequant(val * scale)` to `BF16`.
    bf16_dequant: bool = false,
};

/// Dequantizes a `[B, N_or_M, K]` operand with optional `ScaleSpec` into a flat `[]f64`.
pub fn dequantizeToF64(
    allocator: std.mem.Allocator,
    bytes: []const u8,
    dtype: OperandDType,
    scale_spec: ?ScaleSpec,
    b_dim: usize,
    rows: usize,
    cols_k: usize,
    opts: DequantOpts,
) ![]f64 {
    const out = try allocator.alloc(f64, b_dim * rows * cols_k);
    for (0..b_dim) |b| {
        for (0..rows) |r| {
            const row_base = (b * rows + r) * cols_k;
            for (0..cols_k) |k| {
                const idx = row_base + k;
                const val = decodeElementF64(bytes, dtype, idx);
                const scaled = if (scale_spec) |spec|
                    val * decodeScaleF64(spec.bytes, spec.dtype, scaleIndex(spec, b, r, k))
                else
                    val;
                out[idx] = if (opts.bf16_dequant)
                    decodeBF16F64(encodeBF16(@floatCast(scaled)))
                else
                    scaled;
            }
        }
    }
    return out;
}

pub const QuantizedFp8Block = struct {
    q_bytes: []u8,
    scales: []f64,
    dequant_f64: []f64,

    pub fn deinit(self: QuantizedFp8Block, allocator: std.mem.Allocator) void {
        allocator.free(self.q_bytes);
        allocator.free(self.scales);
        allocator.free(self.dequant_f64);
    }
};

/// Simulates dynamic per-(row, block_k) FP8 (`q_dtype`: `.f8e4m3fn` or `.f8e5m2`) quantization in `f64`:
/// `scale = (amax == 0) ? 1.0 : max(amax, floor_min) / fp8_max`
/// `q = encode(clamp(x / scale, -fp8_max, fp8_max))`
/// `dequant = decode(q) * scale`
/// Handles partial trailing `K` blocks (`k_blocks = divCeil(k, bk)`).
pub fn quantizeDynamicFp8BlockWithDType(
    allocator: std.mem.Allocator,
    lhs_f64: []const f64,
    b_dim: usize,
    m: usize,
    k: usize,
    bk: usize,
    floor_min: f64,
    q_dtype: OperandDType,
) !QuantizedFp8Block {
    std.debug.assert(q_dtype == .f8e4m3fn or q_dtype == .f8e5m2);
    const fp8_max: f64 = if (q_dtype == .f8e5m2) fp8_e5m2_max else fp8_e4m3_max;
    const k_blocks = std.math.divCeil(usize, k, bk) catch unreachable;
    const total = b_dim * m * k;
    const q_bytes = try allocator.alloc(u8, total);
    errdefer allocator.free(q_bytes);
    const scales = try allocator.alloc(f64, b_dim * m * k_blocks);
    errdefer allocator.free(scales);
    const dequant = try allocator.alloc(f64, total);
    errdefer allocator.free(dequant);

    for (0..b_dim) |b| {
        for (0..m) |r| {
            const row_base = (b * m + r) * k;
            const scale_base = (b * m + r) * k_blocks;
            for (0..k_blocks) |kb| {
                const k_start = kb * bk;
                const k_end = @min(k_start + bk, k);
                var amax: f64 = 0.0;
                for (k_start..k_end) |c| {
                    const a = @abs(lhs_f64[row_base + c]);
                    if (a > amax) amax = a;
                }
                const scale: f64 = if (amax == 0.0) 1.0 else @max(amax, floor_min) / fp8_max;
                scales[scale_base + kb] = scale;
                for (k_start..k_end) |c| {
                    const normalized = std.math.clamp(lhs_f64[row_base + c] / scale, -fp8_max, fp8_max);
                    if (q_dtype == .f8e5m2) {
                        const q = encodeF8E5M2(normalized);
                        q_bytes[row_base + c] = q;
                        dequant[row_base + c] = decodeF8E5M2(q) * scale;
                    } else {
                        const q = encodeF8E4M3FN(normalized);
                        q_bytes[row_base + c] = q;
                        dequant[row_base + c] = decodeF8E4M3FN(q) * scale;
                    }
                }
            }
        }
    }

    return .{
        .q_bytes = q_bytes,
        .scales = scales,
        .dequant_f64 = dequant,
    };
}

/// Simulates dynamic per-(row, block_k) FP8 E4M3FN quantization in `f64`:
/// `scale = (amax == 0) ? 1.0 : max(amax, floor_min) / 448.0`
/// `q = encodeF8E4M3FN(clamp(x / scale, -448, 448))`
/// `dequant = decodeF8E4M3FN(q) * scale`
/// Handles partial trailing `K` blocks (`k_blocks = divCeil(k, bk)`).
pub fn quantizeDynamicFp8Block(
    allocator: std.mem.Allocator,
    lhs_f64: []const f64,
    b_dim: usize,
    m: usize,
    k: usize,
    bk: usize,
    floor_min: f64,
) !QuantizedFp8Block {
    return quantizeDynamicFp8BlockWithDType(allocator, lhs_f64, b_dim, m, k, bk, floor_min, .f8e4m3fn);
}

// ---------------------------------------------------------------------------
// Reference FP64 Matmul (Mode Q & Mode U)
// ---------------------------------------------------------------------------

/// Exact `f64` contraction `[B, M, K] x [B_or_1, N, K]^T -> [B, M, N]`.
pub fn matMulF64(
    allocator: std.mem.Allocator,
    lhs_f64: []const f64,
    rhs_f64: []const f64,
    b_dim: usize,
    m: usize,
    n: usize,
    k: usize,
    rhs_batched: bool,
) ![]f64 {
    const out = try allocator.alloc(f64, b_dim * m * n);
    for (0..b_dim) |b| {
        const rhs_b = if (rhs_batched) b else 0;
        for (0..m) |mi| {
            const l_row = lhs_f64[(b * m + mi) * k ..][0..k];
            for (0..n) |ni| {
                const r_row = rhs_f64[(rhs_b * n + ni) * k ..][0..k];
                var acc: f64 = 0.0;
                for (l_row, r_row) |lv, rv| {
                    acc += lv * rv;
                }
                out[(b * m + mi) * n + ni] = acc;
            }
        }
    }
    return out;
}

/// Fast row-subset `f64` contraction for large Tier 4 shapes: computes only
/// `row_indices` in `[0..M)` of `[M, K] x [N, K]^T`, returning `row_indices.len * N` values.
pub fn matMulF64Rows(
    allocator: std.mem.Allocator,
    lhs_f64: []const f64,
    rhs_f64: []const f64,
    n: usize,
    k: usize,
    row_indices: []const usize,
) ![]f64 {
    const out = try allocator.alloc(f64, row_indices.len * n);
    for (row_indices, 0..) |mi, out_r| {
        const l_row = lhs_f64[mi * k ..][0..k];
        for (0..n) |ni| {
            const r_row = rhs_f64[ni * k ..][0..k];
            var acc: f64 = 0.0;
            for (l_row, r_row) |lv, rv| {
                acc += lv * rv;
            }
            out[out_r * n + ni] = acc;
        }
    }
    return out;
}

pub const OracleMode = enum {
    /// Exact quantized-contract oracle matching backend execution:
    /// - if `lhs_scale != null`: decodes pre-quantized `lhs` * `lhs_scale`.
    /// - if `lhs_scale == null` and `!tier3_bf16_dequant`: simulates online FP8 activation quantization (`bk = online_bk`).
    /// - if `tier3_bf16_dequant`: rounds `lhs` to BF16 and rounds `decode(rhs) * decode(rhs_scale)` to BF16.
    quantized_contract,
    /// Unquantized mathematical oracle: `f64(lhs) @ (decode(rhs) * decode(rhs_scale))^T`.
    unquantized_math,
};

pub const ScaledDotOracleParams = struct {
    b: usize = 1,
    m: usize,
    n: usize,
    k: usize,
    lhs_bytes: []const u8,
    lhs_dtype: OperandDType,
    lhs_scale: ?ScaleSpec = null,
    rhs_bytes: []const u8,
    rhs_dtype: OperandDType,
    rhs_scale: ?ScaleSpec = null,
    rhs_batched: bool = false,
    mode: OracleMode = .quantized_contract,
    /// Block size along K used for online FP8 quantization when `lhs_scale == null`.
    /// Pass `k` for per-token / per-channel, `b*m*k`? No, per-token uses `k`; per-tensor passes `online_per_tensor = true`.
    online_bk: usize = 256,
    online_per_tensor: bool = false,
    online_floor_min: f64 = 0.0,
    online_q_dtype: OperandDType = .f8e4m3fn,
    tier3_bf16_dequant: bool = false,
};

pub fn computeScaledDotOracle(allocator: std.mem.Allocator, p: ScaledDotOracleParams) ![]f64 {
    const rhs_b = if (p.rhs_batched) p.b else 1;
    const rhs_f64 = try dequantizeToF64(
        allocator,
        p.rhs_bytes,
        p.rhs_dtype,
        p.rhs_scale,
        rhs_b,
        p.n,
        p.k,
        .{ .bf16_dequant = p.mode == .quantized_contract and p.tier3_bf16_dequant },
    );
    defer allocator.free(rhs_f64);

    const lhs_f64 = try dequantizeToF64(
        allocator,
        p.lhs_bytes,
        p.lhs_dtype,
        p.lhs_scale,
        p.b,
        p.m,
        p.k,
        .{ .bf16_dequant = p.mode == .quantized_contract and p.tier3_bf16_dequant and p.lhs_scale == null },
    );
    defer allocator.free(lhs_f64);

    if (p.mode == .quantized_contract and p.lhs_scale == null and !p.tier3_bf16_dequant) {
        std.debug.assert(p.online_q_dtype == .f8e4m3fn or p.online_q_dtype == .f8e5m2);
        if (p.online_per_tensor) {
            const fp8_max: f64 = if (p.online_q_dtype == .f8e5m2) fp8_e5m2_max else fp8_e4m3_max;
            var amax: f64 = 0.0;
            for (lhs_f64) |v| amax = @max(amax, @abs(v));
            const scale: f64 = if (amax == 0.0) 1.0 else @max(amax, p.online_floor_min) / fp8_max;
            for (lhs_f64) |*v| {
                const normalized = std.math.clamp(v.* / scale, -fp8_max, fp8_max);
                if (p.online_q_dtype == .f8e5m2) {
                    const q = encodeF8E5M2(normalized);
                    v.* = decodeF8E5M2(q) * scale;
                } else {
                    const q = encodeF8E4M3FN(normalized);
                    v.* = decodeF8E4M3FN(q) * scale;
                }
            }
        } else {
            const q_lhs = try quantizeDynamicFp8BlockWithDType(allocator, lhs_f64, p.b, p.m, p.k, p.online_bk, p.online_floor_min, p.online_q_dtype);
            defer q_lhs.deinit(allocator);
            return matMulF64(allocator, q_lhs.dequant_f64, rhs_f64, p.b, p.m, p.n, p.k, p.rhs_batched);
        }
    }

    return matMulF64(allocator, lhs_f64, rhs_f64, p.b, p.m, p.n, p.k, p.rhs_batched);
}

// ---------------------------------------------------------------------------
// Error statistics & verification
// ---------------------------------------------------------------------------

pub const ErrorStats = struct {
    max_abs: f64,
    mean_abs: f64,
    rmse: f64,
    p99_abs: f64,
    max_rel: f64,
    close_fraction: f64,
    nan_or_inf: bool,
    total_count: usize,
    close_count: usize,
};

pub const Tolerance = struct {
    atol: f64 = 1e-2,
    rtol: f64 = 1.5e-2,
    min_close_fraction: f64 = 1.0,
    eps_rel: f64 = 1e-8,
};

pub const ActualDType = enum { f32, bf16 };

pub fn readActualAsF64(bytes: []const u8, dtype: ActualDType, index: usize) f64 {
    return switch (dtype) {
        .f32 => blk: {
            const bits = std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);
            const val: f32 = @bitCast(bits);
            break :blk @floatCast(val);
        },
        .bf16 => decodeBF16F64(std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little)),
    };
}

pub fn computeErrorStats(
    allocator: std.mem.Allocator,
    actual_bytes: []const u8,
    actual_dtype: ActualDType,
    expected: []const f64,
    tol: Tolerance,
) !ErrorStats {
    const count = expected.len;
    if (count == 0) {
        return .{
            .max_abs = 0,
            .mean_abs = 0,
            .rmse = 0,
            .p99_abs = 0,
            .max_rel = 0,
            .close_fraction = 1.0,
            .nan_or_inf = false,
            .total_count = 0,
            .close_count = 0,
        };
    }

    const abs_errs = try allocator.alloc(f64, count);
    defer allocator.free(abs_errs);

    var nan_or_inf = false;
    var max_abs: f64 = 0.0;
    var sum_abs: f64 = 0.0;
    var sum_sq: f64 = 0.0;
    var max_rel: f64 = 0.0;
    var close_count: usize = 0;

    for (expected, 0..) |exp_val, i| {
        const act_val = readActualAsF64(actual_bytes, actual_dtype, i);
        if (!std.math.isFinite(act_val) or !std.math.isFinite(exp_val)) {
            nan_or_inf = true;
            abs_errs[i] = std.math.inf(f64);
            continue;
        }
        const abs_err = @abs(act_val - exp_val);
        abs_errs[i] = abs_err;
        if (abs_err > max_abs) max_abs = abs_err;
        sum_abs += abs_err;
        sum_sq += abs_err * abs_err;

        const scale = @max(@abs(act_val), @abs(exp_val));
        const rel_err = abs_err / @max(tol.eps_rel, scale);
        if (rel_err > max_rel) max_rel = rel_err;
        if (abs_err <= tol.atol + tol.rtol * scale) {
            close_count += 1;
        }
    }

    std.sort.heap(f64, abs_errs, {}, std.sort.asc(f64));
    const p99_idx: usize = @intFromFloat(@round(@as(f64, @floatFromInt(count - 1)) * 0.99));

    return .{
        .max_abs = max_abs,
        .mean_abs = sum_abs / @as(f64, @floatFromInt(count)),
        .rmse = std.math.sqrt(sum_sq / @as(f64, @floatFromInt(count))),
        .p99_abs = abs_errs[p99_idx],
        .max_rel = max_rel,
        .close_fraction = @as(f64, @floatFromInt(close_count)) / @as(f64, @floatFromInt(count)),
        .nan_or_inf = nan_or_inf,
        .total_count = count,
        .close_count = close_count,
    };
}

pub fn expectCloseF64(
    allocator: std.mem.Allocator,
    actual_bytes: []const u8,
    actual_dtype: ActualDType,
    expected: []const f64,
    tol: Tolerance,
) !ErrorStats {
    const stats = try computeErrorStats(allocator, actual_bytes, actual_dtype, expected, tol);
    if (stats.nan_or_inf or stats.close_fraction < tol.min_close_fraction) {
        std.debug.print(
            \\oracle mismatch:
            \\  nan_or_inf:     {}
            \\  close_fraction: {d:.6} (required >= {d:.6}, {d}/{d})
            \\  max_abs:        {e:.4} (atol={e:.4})
            \\  p99_abs:        {e:.4}
            \\  rmse:           {e:.4}
            \\  max_rel:        {e:.4} (rtol={e:.4})
            \\
        , .{
            stats.nan_or_inf,
            stats.close_fraction,
            tol.min_close_fraction,
            stats.close_count,
            stats.total_count,
            stats.max_abs,
            tol.atol,
            stats.p99_abs,
            stats.rmse,
            stats.max_rel,
            tol.rtol,
        });
        return error.TestUnexpectedResult;
    }
    return stats;
}

/// Verifies selected rows `row_indices` of a `[M, N]` device output against `expected_rows`
/// produced by `matMulF64Rows`.
pub fn expectCloseF64Rows(
    allocator: std.mem.Allocator,
    actual_bytes: []const u8,
    actual_dtype: ActualDType,
    n: usize,
    row_indices: []const usize,
    expected_rows: []const f64,
    tol: Tolerance,
) !ErrorStats {
    std.debug.assert(expected_rows.len == row_indices.len * n);
    const elem_size: usize = switch (actual_dtype) {
        .f32 => 4,
        .bf16 => 2,
    };
    const gathered = try allocator.alloc(u8, row_indices.len * n * elem_size);
    defer allocator.free(gathered);
    const row_bytes = n * elem_size;
    for (row_indices, 0..) |mi, dst_r| {
        @memcpy(gathered[dst_r * row_bytes ..][0..row_bytes], actual_bytes[mi * row_bytes ..][0..row_bytes]);
    }
    return expectCloseF64(allocator, gathered, actual_dtype, expected_rows, tol);
}

// ---------------------------------------------------------------------------
// Exhaustive unit tests (`oracle_test`)
// ---------------------------------------------------------------------------

test "F8E4M3FN exhaustive 256-value decode and encode round-trip" {
    for (0..256) |raw| {
        const b: u8 = @intCast(raw);
        const val = decodeF8E4M3FN(b);
        const sign: u1 = @intCast(b >> 7);
        const exp: u4 = @intCast((b >> 3) & 0xF);
        const mant: u3 = @intCast(b & 0x7);

        if (exp == 15 and mant == 7) {
            try std.testing.expect(std.math.isNan(val));
            try std.testing.expectEqual(@as(u8, 0x7F), encodeF8E4M3FN(val) & 0x7F);
            continue;
        }
        if (exp == 0 and mant == 0) {
            try std.testing.expectEqual(@as(u64, if (sign == 1) 0x8000_0000_0000_0000 else 0), @as(u64, @bitCast(val)));
        } else if (exp == 0) {
            const expected = @as(f64, @floatFromInt(mant)) * std.math.ldexp(@as(f64, 1.0), -9);
            try std.testing.expectEqual(if (sign == 1) -expected else expected, val);
        } else {
            const expected = (1.0 + @as(f64, @floatFromInt(mant)) / 8.0) * std.math.ldexp(@as(f64, 1.0), @as(i32, exp) - 7);
            try std.testing.expectEqual(if (sign == 1) -expected else expected, val);
        }
        try std.testing.expectEqual(b, encodeF8E4M3FN(val));
    }

    // Saturation / finite clamp (480.0 must saturate to ±448.0, never NaN).
    try std.testing.expectEqual(@as(u8, 0x7E), encodeF8E4M3FN(448.0));
    try std.testing.expectEqual(@as(u8, 0x7E), encodeF8E4M3FN(464.0));
    try std.testing.expectEqual(@as(u8, 0x7E), encodeF8E4M3FN(480.0));
    try std.testing.expectEqual(@as(u8, 0x7E), encodeF8E4M3FN(1e9));
    try std.testing.expectEqual(@as(u8, 0xFE), encodeF8E4M3FN(-480.0));
    try std.testing.expectEqual(@as(u8, 0xFE), encodeF8E4M3FN(-1e9));

    // Subnormal RNE & subnormal-to-normal carry.
    try std.testing.expectEqual(@as(u8, 0x00), encodeF8E4M3FN(std.math.ldexp(@as(f64, 1.0), -10))); // tie to even 0
    try std.testing.expectEqual(@as(u8, 0x01), encodeF8E4M3FN(std.math.ldexp(@as(f64, 1.0), -10) * 1.0001));
    try std.testing.expectEqual(@as(u8, 0x02), encodeF8E4M3FN(3.0 * std.math.ldexp(@as(f64, 1.0), -10))); // 1.5 * 2^-9 -> tie to even 2
    try std.testing.expectEqual(@as(u8, 0x08), encodeF8E4M3FN(15.0 * std.math.ldexp(@as(f64, 1.0), -10))); // 7.5 * 2^-9 -> tie to even 8 (E=1,M=0)

    // Normal RNE & exponent carry: (1 + 7/8) + half-ULP = (1 + 15/16) -> 2.0 (E=8, M=0).
    try std.testing.expectEqual(@as(u8, 0x40), encodeF8E4M3FN(1.9375));
    try std.testing.expectEqual(@as(u8, 0x38), encodeF8E4M3FN(1.0 + 0.0625)); // tie to even M=0 (1.0)
    try std.testing.expectEqual(@as(u8, 0x3A), encodeF8E4M3FN(1.125 + 0.0625)); // M=1 odd -> tie rounds up to M=2
}

test "F8E5M2 exhaustive 256-value decode and encode round-trip" {
    for (0..256) |raw| {
        const b: u8 = @intCast(raw);
        const val = decodeF8E5M2(b);
        const sign: u1 = @intCast(b >> 7);
        const exp: u5 = @intCast((b >> 2) & 0x1F);
        const mant: u2 = @intCast(b & 0x3);

        if (exp == 31 and mant != 0) {
            try std.testing.expect(std.math.isNan(val));
            try std.testing.expect((encodeF8E5M2(val) & 0x7F) > 0x7C);
            continue;
        }
        if (exp == 31 and mant == 0) {
            try std.testing.expectEqual(if (sign == 1) -std.math.inf(f64) else std.math.inf(f64), val);
            try std.testing.expectEqual(b, encodeF8E5M2(val));
            continue;
        }
        if (exp == 0 and mant == 0) {
            try std.testing.expectEqual(@as(u64, if (sign == 1) 0x8000_0000_0000_0000 else 0), @as(u64, @bitCast(val)));
        } else if (exp == 0) {
            const expected = @as(f64, @floatFromInt(mant)) * std.math.ldexp(@as(f64, 1.0), -16);
            try std.testing.expectEqual(if (sign == 1) -expected else expected, val);
        } else {
            const expected = (1.0 + @as(f64, @floatFromInt(mant)) / 4.0) * std.math.ldexp(@as(f64, 1.0), @as(i32, exp) - 15);
            try std.testing.expectEqual(if (sign == 1) -expected else expected, val);
        }
        try std.testing.expectEqual(b, encodeF8E5M2(val));
    }

    // Overflow & RNE carry for E5M2.
    try std.testing.expectEqual(@as(u8, 0x7B), encodeF8E5M2(57344.0));
    try std.testing.expectEqual(@as(u8, 0x7C), encodeF8E5M2(61440.0)); // 57344 + 4096 (M=3 odd -> Inf)
    try std.testing.expectEqual(@as(u8, 0xFC), encodeF8E5M2(-1e9));
    try std.testing.expectEqual(@as(u8, 0x04), encodeF8E5M2(7.0 * std.math.ldexp(@as(f64, 1.0), -17))); // subnormal->normal carry
}

test "F8E8M0 exhaustive 256-value decode and ceilPow2 encode" {
    for (0..256) |raw| {
        const b: u8 = @intCast(raw);
        const val = decodeE8M0(b);
        if (b == 0xFF) {
            try std.testing.expect(std.math.isNan(val));
            try std.testing.expectEqual(@as(u8, 0xFF), encodeCeilPow2E8M0(val));
        } else if (b == 0x00) {
            try std.testing.expectEqual(std.math.ldexp(@as(f64, 1.0), -127), val);
            try std.testing.expectEqual(@as(u8, 0x00), encodeCeilPow2E8M0(val));
        } else {
            try std.testing.expectEqual(std.math.ldexp(@as(f64, 1.0), @as(i32, b) - 127), val);
            try std.testing.expectEqual(b, encodeCeilPow2E8M0(val));
        }
    }

    try std.testing.expectEqual(@as(u8, 0x00), encodeCeilPow2E8M0(0.0));
    try std.testing.expectEqual(@as(u8, 0x00), encodeCeilPow2E8M0(std.math.ldexp(@as(f64, 1.0), -130)));
    try std.testing.expectEqual(@as(u8, 127), encodeCeilPow2E8M0(1.0));
    try std.testing.expectEqual(@as(u8, 128), encodeCeilPow2E8M0(1.00001));
    try std.testing.expectEqual(@as(u8, 127), encodeCeilPow2E8M0(0.75));
    try std.testing.expectEqual(@as(u8, 0xFE), encodeCeilPow2E8M0(std.math.ldexp(@as(f64, 1.0), 127)));
    try std.testing.expectEqual(@as(u8, 0xFF), encodeCeilPow2E8M0(std.math.ldexp(@as(f64, 1.0), 128)));
}

test "F4E2M1 exhaustive 16-value LUT and 256 packed pairs" {
    const expected_lut = [16]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
    for (0..16) |i| {
        const nib: u4 = @intCast(i);
        const v = decodeF4E2M1(nib);
        try std.testing.expectEqual(expected_lut[i], v);
        try std.testing.expectEqual(nib, encodeF4E2M1(v));
    }
    for (0..256) |byte_idx| {
        const b: u8 = @intCast(byte_idx);
        const pair = unpackF4E2M1Pair(b);
        try std.testing.expectEqual(b, packF4E2M1Pair(pair[0], pair[1]));
    }
    // Midpoint ties-to-even checks.
    try std.testing.expectEqual(@as(u4, 0), encodeF4E2M1(0.25));
    try std.testing.expectEqual(@as(u4, 1), encodeF4E2M1(0.26));
    try std.testing.expectEqual(@as(u4, 2), encodeF4E2M1(0.75));
    try std.testing.expectEqual(@as(u4, 2), encodeF4E2M1(1.25));
    try std.testing.expectEqual(@as(u4, 4), encodeF4E2M1(1.75));
    try std.testing.expectEqual(@as(u4, 4), encodeF4E2M1(2.5));
    try std.testing.expectEqual(@as(u4, 6), encodeF4E2M1(3.5));
    try std.testing.expectEqual(@as(u4, 6), encodeF4E2M1(5.0));
    try std.testing.expectEqual(@as(u4, 7), encodeF4E2M1(5.01));
    try std.testing.expectEqual(@as(u4, 0xF), encodeF4E2M1(-100.0));
}

test "BF16 RNE edge cases" {
    try std.testing.expectEqual(@as(u16, 0x0000), encodeBF16(0.0));
    try std.testing.expectEqual(@as(u16, 0x8000), encodeBF16(-0.0));
    try std.testing.expectEqual(@as(u16, 0x7F80), encodeBF16(std.math.inf(f32)));
    try std.testing.expectEqual(@as(u16, 0xFF80), encodeBF16(-std.math.inf(f32)));

    // Tie-to-even on BF16 mantissa LSB.
    const even_tie: f32 = @bitCast(@as(u32, 0x3F80_8000)); // LSB=0, round-bit=1 -> stays 0x3F80
    const odd_tie: f32 = @bitCast(@as(u32, 0x3F81_8000)); // LSB=1, round-bit=1 -> rounds to 0x3F82
    try std.testing.expectEqual(@as(u16, 0x3F80), encodeBF16(even_tie));
    try std.testing.expectEqual(@as(u16, 0x3F82), encodeBF16(odd_tie));

    // Overflow to +Inf and NaN quieting.
    try std.testing.expectEqual(@as(u16, 0x7F80), encodeBF16(std.math.floatMax(f32)));
    const snan_low: f32 = @bitCast(@as(u32, 0x7F80_0001));
    const qnan_bf16 = encodeBF16(snan_low);
    try std.testing.expect(std.math.isNan(decodeBF16(qnan_bf16)));
}

test "matMulF64, matMulF64Rows, scale layouts, and quantizeDynamicFp8Block" {
    const allocator = std.testing.allocator;

    // 2x3x4 lhs * 1x2x4 rhs (broadcast across batch), rhs_scale in k1n_blocks [K/2, 1, N] = [2, 1, 2].
    const lhs_vals = [_]f64{
        // b=0
        1,  2, 3, 4,
        -1, 0, 2, -2,
        0,  0,  0, 0, // zero row
        // b=1
        4,  3,  2, 1,
        -2, -1, 1, 2,
        1,  1,  1, 1,
    };
    const rhs_vals = [_]f64{
        1, -1, 2, 0, // n=0
        0, 2, 1, -1, // n=1
    };
    const lhs_bf16 = try encodeSliceBF16(allocator, &lhs_vals);
    defer allocator.free(lhs_bf16);
    const rhs_fp8 = try encodeSliceF8E4M3FN(allocator, &rhs_vals);
    defer allocator.free(rhs_fp8);
    const rhs_scales_f32 = [_]f32{
        // k_blk=0: n=0 -> 2.0, n=1 -> 0.5
        2.0,  0.5,
        // k_blk=1: n=0 -> 0.25, n=1 -> 4.0
        0.25, 4.0,
    };

    const res = try computeScaledDotOracle(allocator, .{
        .b = 2,
        .m = 3,
        .n = 2,
        .k = 4,
        .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
        .lhs_dtype = .bf16,
        .rhs_bytes = rhs_fp8,
        .rhs_dtype = .f8e4m3fn,
        .rhs_scale = .{
            .bytes = std.mem.sliceAsBytes(&rhs_scales_f32),
            .dtype = .f32,
            .layout = .k1n_blocks,
            .n_scales = 2,
            .k_scales = 2,
            .block_n = 1,
            .block_k = 2,
        },
        .rhs_batched = false,
        .mode = .quantized_contract,
        .online_bk = 2,
    });
    defer allocator.free(res);

    // Zero row (b=0, m=2) must produce exact zeros with zero NaN/Inf.
    try std.testing.expectEqual(@as(f64, 0.0), res[2 * 2 + 0]);
    try std.testing.expectEqual(@as(f64, 0.0), res[2 * 2 + 1]);

    // Check b=0, m=0: lhs = [1, 2, 3, 4], rhs_deq[n=0] = [2, -2, 0.5, 0] -> 2 - 4 + 1.5 + 0 = -0.5
    // (1, 2, 3, 4) are all exact in E4M3FN when scaled by amax/448? Check within tight margin against unquantized.
    const unq = try computeScaledDotOracle(allocator, .{
        .b = 2,
        .m = 3,
        .n = 2,
        .k = 4,
        .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
        .lhs_dtype = .bf16,
        .rhs_bytes = rhs_fp8,
        .rhs_dtype = .f8e4m3fn,
        .rhs_scale = .{
            .bytes = std.mem.sliceAsBytes(&rhs_scales_f32),
            .dtype = .f32,
            .layout = .k1n_blocks,
            .n_scales = 2,
            .k_scales = 2,
            .block_n = 1,
            .block_k = 2,
        },
        .rhs_batched = false,
        .mode = .unquantized_math,
    });
    defer allocator.free(unq);
    try std.testing.expectApproxEqAbs(@as(f64, -0.5), unq[0], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0 + 12.0 - 16.0), unq[1], 1e-12); // b=0,m=0,n=1: 0 + 2 + 12 - 16 = -2.0
    try std.testing.expectApproxEqAbs(unq[0], res[0], 0.1);

    // Verify matMulF64Rows matches matMulF64 on selected rows for b=0.
    const rhs_f64 = try dequantizeToF64(allocator, rhs_fp8, .f8e4m3fn, .{
        .bytes = std.mem.sliceAsBytes(&rhs_scales_f32),
        .dtype = .f32,
        .layout = .k1n_blocks,
        .n_scales = 2,
        .k_scales = 2,
        .block_n = 1,
        .block_k = 2,
    }, 1, 2, 4, .{});
    defer allocator.free(rhs_f64);
    const full_b0 = try matMulF64(allocator, lhs_vals[0 .. 3 * 4], rhs_f64, 1, 3, 2, 4, false);
    defer allocator.free(full_b0);
    const sub_rows = try matMulF64Rows(allocator, lhs_vals[0 .. 3 * 4], rhs_f64, 2, 4, &.{ 0, 2 });
    defer allocator.free(sub_rows);
    try std.testing.expectEqualSlices(f64, full_b0[0..2], sub_rows[0..2]);
    try std.testing.expectEqualSlices(f64, full_b0[4..6], sub_rows[2..4]);

    // Verify ErrorStats & expectCloseF64 + expectCloseF64Rows.
    const full_f32 = try encodeSliceF32(allocator, full_b0);
    defer allocator.free(full_f32);
    const stats = try expectCloseF64(allocator, std.mem.sliceAsBytes(full_f32), .f32, full_b0, .{ .atol = 1e-6, .rtol = 1e-6 });
    try std.testing.expect(!stats.nan_or_inf);
    try std.testing.expectEqual(@as(f64, 1.0), stats.close_fraction);
    _ = try expectCloseF64Rows(allocator, std.mem.sliceAsBytes(full_f32), .f32, 2, &.{ 0, 2 }, sub_rows, .{ .atol = 1e-6, .rtol = 1e-6 });
}

test "oracle computeScaledDotOracle Tier 3 W8A16 (fp8_block32 ue8m0 incl. 0x00/0xff, mxfp8, fp8_block128)" {
    const allocator = std.testing.allocator;

    const m: usize = 2;
    const n: usize = 64;
    const k: usize = 64;
    const lhs_vals = try allocator.alloc(f64, m * k);
    defer allocator.free(lhs_vals);
    const rhs_vals = try allocator.alloc(f64, n * k);
    defer allocator.free(rhs_vals);
    for (lhs_vals, 0..) |*v, i| v.* = if (i % 2 == 0) 1.0 else -0.5;
    for (rhs_vals, 0..) |*v, i| v.* = if (i % 3 == 0) 1.0 else 0.5;

    const lhs_bf16 = try encodeSliceBF16(allocator, lhs_vals);
    defer allocator.free(lhs_bf16);
    const rhs_fp8 = try encodeSliceF8E4M3FN(allocator, rhs_vals);
    defer allocator.free(rhs_fp8);

    // 1. fp8_block32 [ceil(N/32), K/32] = [2, 2] ue8m0 (incl. 0x00 -> 2^-127 and 0xff -> NaN on block (0, 0))
    {
        const s_e8m0 = [_]u8{ 0xFF, 0x00, 127, 128 };
        const res = try computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
            .lhs_dtype = .bf16,
            .rhs_bytes = rhs_fp8,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = &s_e8m0, .dtype = .f8e8m0, .n_scales = 2, .k_scales = 2, .block_n = 32, .block_k = 32 },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = true,
        });
        defer allocator.free(res);

        // N in [0..32) depends on block (0, 0) -> NaN; N in [32..64) uses 1.0 and 2.0 -> finite!
        try std.testing.expect(std.math.isNan(res[0]));
        try std.testing.expect(std.math.isFinite(res[32]));

        // Check block 0x00 (2^-127) without 0xFF gives finite exact dot.
        const s_zero_only = [_]u8{ 0x00, 0x00, 127, 127 };
        const res_zero = try computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
            .lhs_dtype = .bf16,
            .rhs_bytes = rhs_fp8,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = &s_zero_only, .dtype = .f8e8m0, .n_scales = 2, .k_scales = 2, .block_n = 32, .block_k = 32 },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = true,
        });
        defer allocator.free(res_zero);
        try std.testing.expect(std.math.isFinite(res_zero[0]));
        try std.testing.expect(@abs(res_zero[0]) < 1e-30);
    }

    // 2. mxfp8 [N, K/32] f8e8m0 and fp8_block128 [1, 1] f32
    {
        const s_mx = try allocator.alloc(u8, n * 2);
        defer allocator.free(s_mx);
        @memset(s_mx, 127); // 1.0
        const res_mx = try computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
            .lhs_dtype = .bf16,
            .rhs_bytes = rhs_fp8,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_mx, .dtype = .f8e8m0, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 32 },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = true,
        });
        defer allocator.free(res_mx);

        const s_128 = [_]f32{1.0};
        const res_128 = try computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
            .lhs_dtype = .bf16,
            .rhs_bytes = rhs_fp8,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = std.mem.sliceAsBytes(&s_128), .dtype = .f32, .n_scales = 1, .k_scales = 1, .block_n = 128, .block_k = 128 },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = true,
        });
        defer allocator.free(res_128);
        try std.testing.expectEqualSlices(f64, res_mx, res_128);
    }
}

test "oracle computeScaledDotOracle online_q_dtype .f8e5m2 (per-block & per-tensor)" {
    const allocator = std.testing.allocator;

    const lhs_vals = [_]f64{
        1.0, 2.0, 3.0, 4.0,
        0.0, 0.0, 0.0, 0.0,
    };
    const rhs_vals = [_]f64{
        1.0, 0.5, -1.0, 2.0,
    };
    const lhs_bf16 = try encodeSliceBF16(allocator, &lhs_vals);
    defer allocator.free(lhs_bf16);
    const rhs_e5m2 = try encodeSliceF8E5M2(allocator, &rhs_vals);
    defer allocator.free(rhs_e5m2);
    const rs_f32 = [_]f32{ 1.0, 2.0 };

    const res_blk = try computeScaledDotOracle(allocator, .{
        .m = 2,
        .n = 1,
        .k = 4,
        .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
        .lhs_dtype = .bf16,
        .rhs_bytes = rhs_e5m2,
        .rhs_dtype = .f8e5m2,
        .rhs_scale = .{ .bytes = std.mem.sliceAsBytes(&rs_f32), .dtype = .f32, .n_scales = 1, .k_scales = 2, .block_n = 1, .block_k = 2 },
        .mode = .quantized_contract,
        .online_bk = 2,
        .online_q_dtype = .f8e5m2,
    });
    defer allocator.free(res_blk);

    const res_pt = try computeScaledDotOracle(allocator, .{
        .m = 2,
        .n = 1,
        .k = 4,
        .lhs_bytes = std.mem.sliceAsBytes(lhs_bf16),
        .lhs_dtype = .bf16,
        .rhs_bytes = rhs_e5m2,
        .rhs_dtype = .f8e5m2,
        .rhs_scale = .{ .bytes = std.mem.sliceAsBytes(&rs_f32), .dtype = .f32, .n_scales = 1, .k_scales = 2, .block_n = 1, .block_k = 2 },
        .mode = .quantized_contract,
        .online_per_tensor = true,
        .online_q_dtype = .f8e5m2,
    });
    defer allocator.free(res_pt);

    // Zero row stays 0.0; row 0 matches 1*1 + 2*0.5 + 2*(3*-1 + 4*2) = 2 + 10 = 12.0 closely.
    try std.testing.expectEqual(@as(f64, 0.0), res_blk[1]);
    try std.testing.expectEqual(@as(f64, 0.0), res_pt[1]);
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), res_blk[0], 0.5);
    try std.testing.expectApproxEqAbs(@as(f64, 12.0), res_pt[0], 0.5);

    // Also verify quantizeDynamicFp8BlockWithDType scales using fp8_e5m2_max (57344.0).
    const q = try quantizeDynamicFp8BlockWithDType(allocator, &lhs_vals, 1, 2, 4, 2, 0.0, .f8e5m2);
    defer q.deinit(allocator);
    try std.testing.expectApproxEqRel(2.0 / fp8_e5m2_max, q.scales[0], 1e-12);
    try std.testing.expectApproxEqRel(4.0 / fp8_e5m2_max, q.scales[1], 1e-12);
}

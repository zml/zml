//! Shared types, MLIR/XeGPU helpers, branch-free quantization decoders, and
//! activation math for the Intel XeGPU (Xe2 / Battlemage, SIMD16) MoE kernels.

const std = @import("std");

const api = @import("zml/kernels/moe/api");
const arith = @import("mlir/dialects/arith");
const memref = @import("mlir/dialects/memref");
const mlir = @import("mlir");
const vector = @import("mlir/dialects/vector");
const zml = @import("zml/core");

pub const xe = zml.kernel.xegpu;
pub const Builder = xe.Builder;
pub const DType = xe.DType;
pub const FinishError = xe.FinishError;
pub const Value = xe.Value;

/// Xe2 LSC 2D block-load surface height limit (24-bit).
pub const max_surface_rows: i64 = 1 << 24;

pub const QuantMode = enum {
    none,
    fp8_per_tensor,
    fp8_per_channel,
    fp8_block128,
    fp8_block32,
    mxfp8,
    mxfp4,
    nvfp4,

    pub fn isFp4(self: QuantMode) bool {
        return self == .mxfp4 or self == .nvfp4;
    }

    pub fn isFp8(self: QuantMode) bool {
        return switch (self) {
            .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => true,
            else => false,
        };
    }

    pub fn isBlockScaled(self: QuantMode) bool {
        return switch (self) {
            .fp8_block128, .fp8_block32, .mxfp8, .mxfp4, .nvfp4 => true,
            else => false,
        };
    }

    pub fn weightsPerDword(self: QuantMode) i64 {
        return switch (self) {
            .none => 2,
            .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => 4,
            .mxfp4, .nvfp4 => 8,
        };
    }
};

pub const ScaleDType = enum {
    none,
    f32,
    bf16,
    e8m0,
    e4m3,
};

pub const GlobalScaleMode = enum {
    none,
    per_expert,
    per_expert_pair,
};

pub const ActScaleMode = enum {
    none,
    per_row,
    block128,
};

pub const BiasMode = enum {
    none,
    per_expert,
    shared,
};

pub const NormMode = enum {
    none,
    rms_unscaled,
    rms_shared,
    rms_per_expert,
};

// =============================================================================
// Low-level MLIR / XeGPU helpers
// =============================================================================

pub fn constI32Bits(b: *Builder, bits: u32) Value {
    return b.constant(.i32, @as(i32, @bitCast(bits)));
}

pub fn splatI32Bits(b: *Builder, shape: []const i64, bits: u32) Value {
    return b.splat(shape, .i32, @as(i32, @bitCast(bits)));
}

pub fn elemByteSize(dt: DType) i64 {
    return @intCast(dt.bitWidth() / 8);
}

/// Extracts the aligned base pointer of `mem` as an `i64` byte address.
pub fn memrefPtrI64(b: *Builder, mem: Value) Value {
    const idx = b.emit(memref.extract_aligned_pointer_as_index(b.ctx, mem.inner, b.loc()));
    return idx.fromIndex(.i64);
}

/// Creates a 2D `!xegpu.tensor_desc` over a raw `i64` base pointer.
pub fn ptrNdDesc2D(
    b: *Builder,
    base_ptr_i64: Value,
    tile_shape: [2]i64,
    dtype: DType,
    rows: i64,
    cols: i64,
    row_stride: i64,
    array_length: i64,
) Value {
    return b.ndDescTyped(base_ptr_i64, &tile_shape, dtype, .{
        .array_length = array_length,
        .boundary_check = true,
        .shape = &.{ .{ .static = rows }, .{ .static = cols } },
        .strides = &.{ .{ .static = row_stride }, .{ .static = 1 } },
    });
}

/// Emits `vector.extract_strided_slice` on a 1D vector.
pub fn extractSlice1D(b: *Builder, src: Value, offset: i64, size: i64) Value {
    const dst_ty = mlir.Type.vector(&.{size}, src.scalarElemType());
    return b.emit(vector.extract_strided_slice(b.ctx, src.inner, .{
        .offsets = &.{offset},
        .sizes = &.{size},
        .strides = &.{1},
    }, dst_ty, b.loc()));
}

/// Emits `vector.shuffle` on two 1D vectors.
pub fn vecShuffle(b: *Builder, lhs: Value, rhs: Value, mask: []const i64) Value {
    const dst_ty = mlir.Type.vector(&.{@as(i64, @intCast(mask.len))}, lhs.scalarElemType());
    return b.emit(vector.shuffle(b.ctx, lhs.inner, rhs.inner, mask, dst_ty, b.loc()));
}

/// Emits `memref.atomic_rmw addi` on an `i32` SLM memref (returns the previous value).
pub fn atomicAddSlmI32(b: *Builder, slm: Value, idx: Value, delta: Value) Value {
    const idx_val = idx.toIndex();
    return b.emit(memref.atomic_rmw(b.ctx, .addi, delta.inner, slm.inner, &.{idx_val.inner}, b.loc()));
}

/// Vector/scalar `arith.select` with an `i1` or `vector<Nxi1>` condition.
pub fn selectVal(b: *Builder, cond: Value, t: Value, f: Value) Value {
    return b.emit(arith.select(b.ctx, cond.inner, t.inner, f.inner, b.loc()));
}

/// SIMD16 subgroup butterfly sum reduction (`f32` or `i32`).
pub fn warpSum16(v: Value) Value {
    var x = v;
    inline for (.{ 8, 4, 2, 1 }) |off| {
        x = x.add(x.shuffleXor(@as(i32, off), 16));
    }
    return x;
}

/// SIMD16 subgroup inclusive prefix sum on `i32` using `shuffleIdx` (guaranteed
/// supported by `GPUToLLVMSPV`).
pub fn warpInclusiveSum16I32(b: *Builder, v: Value, lane_i32: Value) Value {
    const zero = b.constant(.i32, 0);
    var x = v;
    inline for (.{ 1, 2, 4, 8 }) |off| {
        const off_v = b.constant(.i32, off);
        const src_lane = lane_i32.sub(off_v).max(zero);
        const peer = x.shuffleIdx(src_lane, 16);
        x = lane_i32.ge(off_v).select(x.add(peer), x);
    }
    return x;
}

/// Shifts a scalar or 1D `i32` vector left (`amount > 0`) or logical-right (`amount < 0`).
pub fn shiftI32(b: *Builder, val: Value, comptime amount: i32) Value {
    if (amount > 0) {
        return val.shl(b.constantLike(@as(i32, amount), val));
    }
    if (amount < 0) {
        return val.shrU(b.constantLike(@as(i32, -amount), val));
    }
    return val;
}

// =============================================================================
// Exact branch-free quantization decoders
// =============================================================================

/// Decodes a single unsigned E8M0 byte (stored in low 8 bits of `byte_i32`) to `f32`.
/// Handles `byte == 0` (`2^-127`, F32 subnormal `0x00400000`) exactly.
pub fn decodeE8M0U32ToF32(b: *Builder, byte_i32: Value) Value {
    const is_zero = byte_i32.eq(b.constant(.i32, 0));
    const shifted = byte_i32.shl(b.constant(.i32, 23));
    const bits = is_zero.select(constI32Bits(b, 0x00400000), shifted);
    return bits.bitCast(.f32);
}

/// Decodes a single unsigned F8E4M3FN byte (in low 8 bits of `byte_i32`) to exact `f32`.
pub fn decodeE4M3U32ToF32(b: *Builder, byte_i32: Value) Value {
    const sign = byte_i32.shl(b.constant(.i32, 24)).bitAnd(constI32Bits(b, 0x80000000));
    const mag = byte_i32.shl(b.constant(.i32, 20)).bitAnd(constI32Bits(b, 0x07F00000));
    const tiny_f32 = sign.bitOr(mag).bitCast(.f32);
    return tiny_f32.mul(b.constant(.f32, std.math.ldexp(@as(f32, 1.0), 120)));
}

/// Loads a scalar scale from `scales` and decodes it to `f32`.
pub fn loadScaleF32(b: *Builder, scales: Value, scale_dtype: ScaleDType, indices: anytype) Value {
    const raw = b.memrefLoad(scales, indices);
    return switch (scale_dtype) {
        .none => b.constant(.f32, 1.0),
        .f32 => raw,
        .bf16 => raw.to(.f32),
        .e8m0 => decodeE8M0U32ToF32(b, raw.toUnsigned(.i32)),
        .e4m3 => decodeE4M3U32ToF32(b, raw.toUnsigned(.i32)),
    };
}

/// Decodes 4 packed `f8e4m3fn` bytes in one `i32` dword into 4 exact `f32` scalars.
pub fn decode1Fp8DwordTo4F32(b: *Builder, word_i32: Value) [4]Value {
    const sign_mask = constI32Bits(b, 0x80000000);
    const mag_mask = constI32Bits(b, 0x07F00000);
    const pow2_120 = b.constant(.f32, std.math.ldexp(@as(f32, 1.0), 120));
    var out: [4]Value = undefined;
    inline for (0..4) |bi| {
        const sign = shiftI32(b, word_i32, 24 - 8 * @as(i32, bi)).bitAnd(sign_mask);
        const mag = shiftI32(b, word_i32, 20 - 8 * @as(i32, bi)).bitAnd(mag_mask);
        out[bi] = sign.bitOr(mag).bitCast(.f32).mul(pow2_120);
    }
    return out;
}

/// Decodes 8 packed `f4e2m1fn` nibbles (low nibble first) in one `i32` dword
/// into 8 exact `f32` scalars.
pub fn decode1Fp4DwordTo8F32(b: *Builder, word_i32: Value) [8]Value {
    const sign_mask = constI32Bits(b, 0x80000000);
    const mag_mask = constI32Bits(b, 0x01C00000);
    const pow2_126 = b.constant(.f32, std.math.ldexp(@as(f32, 1.0), 126));
    var out: [8]Value = undefined;
    inline for (0..8) |ni| {
        const sign = shiftI32(b, word_i32, 28 - 4 * @as(i32, ni)).bitAnd(sign_mask);
        const mag = shiftI32(b, word_i32, 22 - 4 * @as(i32, ni)).bitAnd(mag_mask);
        out[ni] = sign.bitOr(mag).bitCast(.f32).mul(pow2_126);
    }
    return out;
}

/// Decodes 2 packed 16-bit floats (`bf16` or `f16`) in one `i32` dword into 2 `f32` scalars.
pub fn decode1HalfDwordTo2F32(b: *Builder, word_i32: Value, dt: DType) [2]Value {
    if (dt == .bf16) {
        const lo = word_i32.shl(b.constant(.i32, 16)).bitCast(.f32);
        const hi = word_i32.bitAnd(constI32Bits(b, 0xFFFF0000)).bitCast(.f32);
        return .{ lo, hi };
    }
    const lo_i16 = word_i32.to(.i16);
    const hi_i16 = word_i32.shrU(b.constant(.i32, 16)).to(.i16);
    return .{ lo_i16.bitCast(.f16).to(.f32), hi_i16.bitCast(.f16).to(.f32) };
}

/// Unpacks 4 packed `i32` dwords (`vector<4xi32>`, 16 contiguous `f8e4m3fn` bytes)
/// directly into `vector<16 x dst_dtype>` (`bf16` or `f16`) in DPAS B-operand order.
/// Exact for all finite `f8e4m3fn` normals, subnormals, and signed zeros.
pub fn unpack4Fp8DwordsToVec16(b: *Builder, w4_i32: Value, dst_dtype: DType) Value {
    std.debug.assert(dst_dtype == .bf16 or dst_dtype == .f16);
    const sign_mask = splatI32Bits(b, &.{4}, 0x80000000);
    const mag_mask = splatI32Bits(b, &.{4}, 0x07F00000);
    const pow2_120 = b.splat(&.{4}, .f32, std.math.ldexp(@as(f32, 1.0), 120));

    var dec_f32: [4]Value = undefined;
    inline for (0..4) |bi| {
        const sign = shiftI32(b, w4_i32, 24 - 8 * @as(i32, bi)).bitAnd(sign_mask);
        const mag = shiftI32(b, w4_i32, 20 - 8 * @as(i32, bi)).bitAnd(mag_mask);
        dec_f32[bi] = sign.bitOr(mag).bitCast(.f32).mul(pow2_120);
    }

    if (dst_dtype == .bf16) {
        // Because `f8e4m3fn` has only 3 mantissa bits, the low 16 bits of each f32 are
        // identically zero: bit-packing the upper 16 bits is 100% bit-exact BF16!
        const hi16_mask = splatI32Bits(b, &.{4}, 0xFFFF0000);
        const shift16 = b.splat(&.{4}, .i32, 16);
        const b0 = dec_f32[0].bitCast(.i32);
        const b1 = dec_f32[1].bitCast(.i32);
        const b2 = dec_f32[2].bitCast(.i32);
        const b3 = dec_f32[3].bitCast(.i32);
        const pair01 = b0.shrU(shift16).bitOr(b1.bitAnd(hi16_mask));
        const pair23 = b2.shrU(shift16).bitOr(b3.bitAnd(hi16_mask));
        const packed8 = vecShuffle(b, pair01, pair23, &.{ 0, 4, 1, 5, 2, 6, 3, 7 });
        return packed8.bitCast(.bf16);
    }

    // F16 path: convert each 4-wide f32 vector to f16 (also 100% exact for f8e4m3fn!)
    // and interleave back to contiguous K order 0..15.
    const h0 = dec_f32[0].to(.f16);
    const h1 = dec_f32[1].to(.f16);
    const h2 = dec_f32[2].to(.f16);
    const h3 = dec_f32[3].to(.f16);
    const h01 = vecShuffle(b, h0, h1, &.{ 0, 4, 1, 5, 2, 6, 3, 7 });
    const h23 = vecShuffle(b, h2, h3, &.{ 0, 4, 1, 5, 2, 6, 3, 7 });
    return vecShuffle(b, h01, h23, &.{ 0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15 });
}

/// Unpacks 2 packed `i32` dwords (`vector<2xi32>`, 16 contiguous `f4e2m1fn` nibbles,
/// low nibble first) directly into `vector<16 x dst_dtype>` (`bf16` or `f16`) in DPAS B order.
/// Exact for all 16 `f4e2m1fn` values.
pub fn unpack2Fp4DwordsToVec16(b: *Builder, w2_i32: Value, dst_dtype: DType) Value {
    std.debug.assert(dst_dtype == .bf16 or dst_dtype == .f16);
    const sign_mask = splatI32Bits(b, &.{2}, 0x80000000);
    const mag_mask = splatI32Bits(b, &.{2}, 0x01C00000);
    const pow2_126 = b.splat(&.{2}, .f32, std.math.ldexp(@as(f32, 1.0), 126));

    var dec_f32: [8]Value = undefined;
    inline for (0..8) |ni| {
        const sign = shiftI32(b, w2_i32, 28 - 4 * @as(i32, ni)).bitAnd(sign_mask);
        const mag = shiftI32(b, w2_i32, 22 - 4 * @as(i32, ni)).bitAnd(mag_mask);
        dec_f32[ni] = sign.bitOr(mag).bitCast(.f32).mul(pow2_126);
    }

    if (dst_dtype == .bf16) {
        const hi16_mask = splatI32Bits(b, &.{2}, 0xFFFF0000);
        const shift16 = b.splat(&.{2}, .i32, 16);
        var pairs: [4]Value = undefined;
        inline for (0..4) |pi| {
            const even_lo = dec_f32[2 * pi].bitCast(.i32).shrU(shift16);
            const odd_hi = dec_f32[2 * pi + 1].bitCast(.i32).bitAnd(hi16_mask);
            pairs[pi] = even_lo.bitOr(odd_hi);
        }
        const p01 = vecShuffle(b, pairs[0], pairs[1], &.{ 0, 2, 1, 3 });
        const p23 = vecShuffle(b, pairs[2], pairs[3], &.{ 0, 2, 1, 3 });
        const packed8 = vecShuffle(b, p01, p23, &.{ 0, 1, 4, 5, 2, 3, 6, 7 });
        return packed8.bitCast(.bf16);
    }

    var h: [8]Value = undefined;
    inline for (0..8) |ni| h[ni] = dec_f32[ni].to(.f16);
    const p0 = vecShuffle(b, h[0], h[1], &.{ 0, 2, 1, 3 });
    const p1 = vecShuffle(b, h[2], h[3], &.{ 0, 2, 1, 3 });
    const p2 = vecShuffle(b, h[4], h[5], &.{ 0, 2, 1, 3 });
    const p3 = vecShuffle(b, h[6], h[7], &.{ 0, 2, 1, 3 });
    const p01 = vecShuffle(b, p0, p1, &.{ 0, 1, 4, 5, 2, 3, 6, 7 });
    const p23 = vecShuffle(b, p2, p3, &.{ 0, 1, 4, 5, 2, 3, 6, 7 });
    return vecShuffle(b, p01, p23, &.{ 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15 });
}

// =============================================================================
// Activation math (FP32, exact match to `zml/kernels/moe/api.Activation`)
// =============================================================================

pub fn siluF32(b: *Builder, x: Value) Value {
    const neg_lim = b.constant(.f32, -88.0);
    const clamped_neg = x.neg().minNum(b.constant(.f32, 88.0));
    const val = x.div(clamped_neg.exp().add(b.constant(.f32, 1.0)));
    return x.lt(neg_lim).select(b.constant(.f32, 0.0), val);
}

pub fn sigmoidF32(b: *Builder, x: Value) Value {
    const neg_lim = b.constant(.f32, -88.0);
    const clamped_neg = x.neg().minNum(b.constant(.f32, 88.0));
    const val = b.constant(.f32, 1.0).div(clamped_neg.exp().add(b.constant(.f32, 1.0)));
    return x.lt(neg_lim).select(b.constant(.f32, 0.0), val);
}

/// NaN-free tanh-approximation GELU:
/// `inner = clamp(sqrt(2/pi) * x * (1 + 0.044715 * x^2), -10, 10)`
/// `x / (1 + exp(-2 * inner))`
pub fn geluTanhF32(b: *Builder, x: Value) Value {
    const c_cubic = b.constant(.f32, 0.044715);
    const c_beta = b.constant(.f32, 0.7978845608028654);
    const inner = x.mul(x.mul(x).mul(c_cubic).add(b.constant(.f32, 1.0)))
        .mul(c_beta)
        .maxNum(b.constant(.f32, -10.0))
        .minNum(b.constant(.f32, 10.0));
    return x.div(inner.mul(b.constant(.f32, -2.0)).exp().add(b.constant(.f32, 1.0)));
}

/// Softcap `cap * tanh(clamp(x / cap, -10, 10))`.
pub fn softcapF32(b: *Builder, x: Value, cap: f32) Value {
    const cap_v = b.constant(.f32, cap);
    const y = x.div(cap_v).maxNum(b.constant(.f32, -10.0)).minNum(b.constant(.f32, 10.0));
    return y.tanh().mul(cap_v);
}

pub fn applyActivationF32(b: *Builder, act: api.Activation, gate: Value, up: Value) Value {
    const zero = b.constant(.f32, 0.0);
    return switch (act) {
        .swiglu => |p| blk: {
            std.debug.assert(p.scale == null);
            var g = gate;
            var u = up;
            if (p.limit) |lim| {
                const l = b.constant(.f32, lim);
                const nl = b.constant(.f32, -lim);
                g = g.minNum(l);
                u = u.maxNum(nl).minNum(l);
            }
            if (p.bias) |bias| {
                u = u.add(b.constant(.f32, bias));
            }
            break :blk siluF32(b, g).mul(u);
        },
        .swiglu_step => |p| blk: {
            var g = siluF32(b, gate);
            var u = up;
            if (p.limit) |lim| {
                const l = b.constant(.f32, lim);
                const nl = b.constant(.f32, -lim);
                g = g.minNum(l);
                u = u.maxNum(nl).minNum(l);
            }
            break :blk g.mul(u);
        },
        .capped_swiglu => |p| softcapF32(b, gate, p.gate_cap)
            .mul(sigmoidF32(b, gate))
            .mul(softcapF32(b, up, p.up_cap)),
        .geglu, .geglu_tanh => geluTanhF32(b, gate).mul(up),
        .silu => siluF32(b, gate),
        .gelu => geluTanhF32(b, gate),
        .relu => gate.gt(zero).select(gate, zero),
        .relu2 => |p| blk: {
            const clamped = if (p.clamp) |cap| softcapF32(b, gate, cap) else gate;
            const r = clamped.gt(zero).select(clamped, zero);
            break :blk r.mul(r);
        },
    };
}

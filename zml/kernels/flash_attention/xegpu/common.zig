const arith = @import("mlir/dialects/arith");
const math = @import("mlir/dialects/math");
const memref = @import("mlir/dialects/memref");
const zml = @import("zml/core");

pub const xe = zml.kernel.xegpu;
pub const B = xe.Builder;
pub const Value = xe.Value;

/// `log2(e)`: pre-multiply attention scale with this so `exp(x)` becomes `exp2(x * RCP_LN2)`.
pub const RCP_LN2: f32 = 1.4426950408889634;

/// Finite sentinel values for running max and masked scores:
/// - Safely within `[-2^31, 0]` so hardware `native_exp2` (`afn`) range reduction never overflows.
/// - `exp2(MASK_VAL - M_INIT) = exp2(-9e6) = 0.0` in f32, and `exp2(M_INIT - valid) = 0.0`.
/// - All-masked tile with `m == M_INIT`: `m_new = max(-1e6, -1e7) = -1e6`, `alpha = exp2(0) = 1.0`,
///   `p = exp2(-9e6) = 0.0`, so `l` and `o` stay `0.0` with zero NaNs or Infs.
pub const M_INIT: f32 = -1.0e5;
pub const MASK_VAL: f32 = -1.0e7;

/// Hardware approximate `exp2` (`fastmath<afn>` only — lowers to single-cycle Xe2 SFU `math.exp`
/// without enabling `reassoc`/`nnan`/`ninf` on surrounding arithmetic).
pub fn fastExp2(b: *B, v: Value) Value {
    const op = math.exp2(b.ctx, v.inner, b.loc());
    const attr = arith.FastMathAttr.get(b.ctx, .{ .value = .{ .afn = true } }) catch unreachable;
    op.setAttributeByName("fastmath", attr.attribute());
    return b.emit(op);
}

/// Hardware reciprocal divide (`fastmath<arcp>` only — lowers to Xe2 SFU `math.inv` + mul).
pub fn fastDiv(b: *B, lhs: Value, rhs: Value) Value {
    const l, const r = b.coerce(lhs, rhs);
    const op = arith.divf(b.ctx, l.inner, r.inner, b.loc());
    const attr = arith.FastMathAttr.get(b.ctx, .{ .value = .{ .arcp = true } }) catch unreachable;
    op.setAttributeByName("fastmath", attr.attribute());
    return b.emit(op);
}

/// Extracts the aligned base pointer of `mem` as an `i64` byte address.
pub fn memrefPtrI64(b: *B, mem: Value) Value {
    const idx = b.emit(memref.extract_aligned_pointer_as_index(b.ctx, mem.inner, b.loc()));
    return idx.fromIndex(.i64);
}

/// Byte offset from an element count for `dtype` (16-bit or 32-bit).
pub fn elemByteSize(dt: xe.DType) i64 {
    return @intCast(dt.bitWidth() / 8);
}

/// Subgroup-wide (SIMD16) butterfly max reduction on a scalar `f32`.
pub fn subgroupMaxF32(v: Value) Value {
    var acc = v;
    inline for (.{ 8, 4, 2, 1 }) |off| {
        acc = acc.max(acc.shuffleXor(off, 16));
    }
    return acc;
}

/// Subgroup-wide (SIMD16) butterfly sum reduction on a scalar `f32`.
pub fn subgroupSumF32(v: Value) Value {
    var acc = v;
    inline for (.{ 8, 4, 2, 1 }) |off| {
        acc = acc.add(acc.shuffleXor(off, 16));
    }
    return acc;
}

/// Builds a `vector<N x dt>` from `N` scalar values.
pub fn packVec(comptime N: usize, b: *B, dt: xe.DType, vals: [N]Value) Value {
    var v = b.splat(&.{@as(i64, @intCast(N))}, dt, 0);
    inline for (0..N) |r| {
        v = v.insert(&.{@as(i64, @intCast(r))}, vals[r]);
    }
    return v;
}

pub fn packVec8(b: *B, dt: xe.DType, vals: [8]Value) Value {
    return packVec(8, b, dt, vals);
}

/// Emits a 2D `TensorDesc` over a raw `i64` base pointer with static shape and strides (in elements).
pub fn ptrNdDesc2D(
    b: *B,
    base_ptr_i64: Value,
    tile_shape: [2]i64,
    dtype: xe.DType,
    rows: i64,
    cols: i64,
    row_stride: i64,
) Value {
    return b.ndDescTyped(base_ptr_i64, &tile_shape, dtype, .{
        .shape = &.{ .{ .static = rows }, .{ .static = cols } },
        .strides = &.{ .{ .static = row_stride }, .{ .static = 1 } },
    });
}

/// Vector select with an `i1` or `vector<Nxi1>` condition.
pub fn selectVal(b: *B, cond: Value, t: Value, f: Value) Value {
    return b.emit(arith.select(b.ctx, cond.inner, t.inner, f.inner, b.loc()));
}

/// Computes `row_k_limit_vec: vector<8xi32>` for query rows `q_start .. q_start + 7`:
/// - If `causal`: `min(pos + q_start + r, key_length - 1)`
/// - If `!causal`: `key_length - 1`
pub fn makeRowKLimitVec(b: *B, q_start_i32: Value, pos_i32: Value, key_length: i64, causal: bool) Value {
    const max_k = b.constant(.i32, key_length - 1);
    if (!causal) {
        return max_k.broadcast(&.{8});
    }
    var vals: [8]Value = undefined;
    const base = pos_i32.add(q_start_i32);
    inline for (0..8) |r| {
        const q_pos = if (r == 0) base else base.add(@as(i32, @intCast(r)));
        vals[r] = q_pos.min(max_k);
    }
    return packVec8(b, .i32, vals);
}

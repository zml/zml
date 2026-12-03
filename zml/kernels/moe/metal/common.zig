//! Shared types, parameter structs, quantization decoders, and fused activation
//! helpers for the pure-Zig `dsl/metal` MoE kernels.

const std = @import("std");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

pub const QuantMode = enum {
    none,
    fp8_block128,
    fp8_per_channel,
    mxfp8,
    mxfp4,
    nvfp4,
};

pub const ActKind = enum(u8) {
    none = 0,
    swiglu = 1,
    swiglu_step = 2,
    geglu_tanh = 3,
    capped_swiglu = 4,
    silu = 5,
    gelu = 6,
    relu = 7,
    relu2 = 8,

    pub fn isGated(self: ActKind) bool {
        return switch (self) {
            .swiglu, .swiglu_step, .geglu_tanh, .capped_swiglu => true,
            .none, .silu, .gelu, .relu, .relu2 => false,
        };
    }
};

pub const GateUpGScaleMode = enum(u8) {
    none = 0,
    per_expert = 1,
    per_expert_pair = 2,
};

pub const RouteWeightMode = enum(u8) {
    none = 0,
    before_down = 1,
    after_down = 2,
};

/// Compile-time activation & epilogue configuration specialized into each kernel.
pub const ActCfg = struct {
    kind: ActKind = .none,
    has_limit: bool = false,
    has_bias: bool = false,
    gu_gscale_mode: GateUpGScaleMode = .none,
    gu_gscale_reciprocal: bool = false,
    has_down_gscale: bool = false,
    dn_gscale_reciprocal: bool = false,
    rw_mode: RouteWeightMode = .none,
    round_act: bool = false,
    output_f32: bool = false,
    scale_f32: bool = false,

    pub fn hasInputTransform(self: ActCfg) bool {
        return self.kind != .none or self.gu_gscale_mode != .none or self.rw_mode == .before_down;
    }
};

/// Host-side parameter struct for `moe_activate` (must match `MoeActParamsStruct`).
pub const MoeActParams = extern struct {
    r: i32,
    i: i32,
    e: i32,
    pad0: i32 = 0,
    act_param0: f32,
    act_param1: f32,
    pad1: i32 = 0,
    pad2: i32 = 0,
};

pub const MoeActParamsStruct: metal.Struct = .{
    .name = "MoeActParams",
    .fields = &.{
        .{ .name = "r", .type = .int },
        .{ .name = "i", .type = .int },
        .{ .name = "e", .type = .int },
        .{ .name = "pad0", .type = .int },
        .{ .name = "act_param0", .type = .float },
        .{ .name = "act_param1", .type = .float },
        .{ .name = "pad1", .type = .int },
        .{ .name = "pad2", .type = .int },
    },
};

/// Host-side parameter struct for GEMV and QMM kernels (must match `MoeKernelParamsStruct`).
pub const MoeKernelParams = extern struct {
    r: i32,
    k: i32,
    n: i32,
    e: i32,
    topk: i32,
    num_tokens: i32,
    stride_x_is_token: i32,
    scatter_out_by_order: i32,
    act_param0: f32,
    act_param1: f32,
    pad0: i32 = 0,
    pad1: i32 = 0,
};

pub const MoeKernelParamsStruct: metal.Struct = .{
    .name = "MoeKernelParams",
    .fields = &.{
        .{ .name = "r", .type = .int },
        .{ .name = "k", .type = .int },
        .{ .name = "n", .type = .int },
        .{ .name = "e", .type = .int },
        .{ .name = "topk", .type = .int },
        .{ .name = "num_tokens", .type = .int },
        .{ .name = "stride_x_is_token", .type = .int },
        .{ .name = "scatter_out_by_order", .type = .int },
        .{ .name = "act_param0", .type = .float },
        .{ .name = "act_param1", .type = .float },
        .{ .name = "pad0", .type = .int },
        .{ .name = "pad1", .type = .int },
    },
};

comptime {
    if (@sizeOf(MoeActParams) != MoeActParamsStruct.size())
        @compileError("MoeActParams size mismatch with MSL struct");
    if (@sizeOf(MoeKernelParams) != MoeKernelParamsStruct.size())
        @compileError("MoeKernelParams size mismatch with MSL struct");
}

// =============================================================================
// Fast bit-shift quantization decoders (exact, branch-free)
// =============================================================================

/// 4x OCP f8e4m3fn bytes packed in a `uint` -> `float4` scaled by `2^-8`.
pub fn dec4E4m3Over256(b: *Builder, word: Value) Value {
    var pairs: [2]Value = undefined;
    inline for (0..2) |i| {
        const shifted = if (i == 0) word else word.shr(@as(u32, 8));
        const codes = shifted.bitAnd(@as(u32, 0x00FF00FF));
        const bits = codes.bitAnd(@as(u32, 0x00800080)).shl(@as(u32, 8))
            .bitOr(codes.bitAnd(@as(u32, 0x007F007F)).shl(@as(u32, 7)));
        pairs[i] = bits.asType(.half2).to(.float2);
    }
    return b.vec(.float4, .{ pairs[0].x(), pairs[1].x(), pairs[0].y(), pairs[1].y() });
}

/// 1x OCP f8e4m3fn byte (`uchar`) -> `float` scaled by `2^-8`.
pub fn dec1E4m3Over256(byte: Value) Value {
    const u = byte.to(.uint);
    const bits = u.bitAnd(@as(u32, 0x7F)).shl(@as(u32, 7))
        .bitOr(u.bitAnd(@as(u32, 0x80)).shl(@as(u32, 8)))
        .to(.ushort);
    return bits.asType(.half).to(.float);
}

/// 8x OCP f4e2m1 nibbles in 1 `uint` (low nibble first) -> two `float4`s
/// scaled by `2^-14`.
pub fn dec8E2m1Over16384(b: *Builder, word: Value) struct { Value, Value } {
    var pairs: [4]Value = undefined;
    inline for (0..4) |i| {
        const shifted = if (i == 0) word else word.shr(@as(u32, @intCast(4 * i)));
        const c = shifted.bitAnd(@as(u32, 0x000F000F));
        const bits = c.bitAnd(@as(u32, 0x00070007)).shl(@as(u32, 9))
            .bitOr(c.bitAnd(@as(u32, 0x00080008)).shl(@as(u32, 12)));
        pairs[i] = bits.asType(.half2).to(.float2);
    }
    return .{
        b.vec(.float4, .{ pairs[0].x(), pairs[1].x(), pairs[2].x(), pairs[3].x() }),
        b.vec(.float4, .{ pairs[0].y(), pairs[1].y(), pairs[2].y(), pairs[3].y() }),
    };
}

/// E4M3 scale * `2^22` (compensates `2^-8` E4M3 shift * `2^-14` E2M1 shift).
pub fn decE4m3ScaleX2p22(b: *Builder, s: Value) Value {
    return dec1E4m3Over256(s).mul(b.constant(.float, 4194304.0));
}

/// E8M0 scale = `2^(s - 127)`, scaled by `factor` (handles `s == 0` subnormal).
pub fn decE8m0Scale(b: *Builder, s: Value, factor: f32) Value {
    const u = s.to(.uint);
    const bits = b.ternary(u.eq(@as(u32, 0)), @as(u32, 0x00400000), u.shl(@as(u32, 23)));
    return bits.asType(.float).mul(b.constant(.float, factor));
}

// =============================================================================
// Fused activation helpers (matching ZML Tensor.gelu/silu/softcap exactly)
// =============================================================================

pub fn silu4(b: *Builder, x: Value) Value {
    return x.div(b.exp(x.neg()).add(1.0));
}

/// NaN-free 1-SFU tanh-approx GELU:
/// `inner = clamp(0.7978845608028654 * x * (1 + 0.044715 * x * x), -10, 10)`
/// `x / (1 + exp(-2 * inner))`
pub fn geluTanh4(b: *Builder, x: Value) Value {
    const inner = b.clamp(
        x.mul(b.fma(x.mul(x), 0.044715, 1.0)).mul(0.7978845608028654),
        -10.0,
        10.0,
    );
    return x.div(b.exp(inner.mul(-2.0)).add(1.0));
}

/// Softcap using `precise().tanh(clamp(x / cap, -10, 10)) * cap`.
pub fn softcap4(b: *Builder, x: Value, cap: Value) Value {
    return b.precise().tanh(b.clamp(x.div(cap), -10.0, 10.0)).mul(cap);
}

pub fn applyAct4(
    b: *Builder,
    cfg: ActCfg,
    g_in: Value,
    u_in: Value,
    gs_g: Value,
    gs_u: Value,
    rw_before: Value,
    p0: Value,
    p1: Value,
) Value {
    var g = if (cfg.gu_gscale_mode != .none) g_in.mul(gs_g) else g_in;
    if (cfg.kind == .none) {
        return if (cfg.rw_mode == .before_down) g.mul(rw_before) else g;
    }
    var u = if (cfg.kind.isGated() and cfg.gu_gscale_mode != .none) u_in.mul(gs_u) else u_in;

    var y = switch (cfg.kind) {
        .none => unreachable,
        .swiglu => blk: {
            if (cfg.has_limit) {
                const p0_v = p0.to(.float4);
                g = b.min(g, p0_v);
                u = b.clamp(u, p0_v.neg(), p0_v);
            }
            if (cfg.has_bias) {
                u = u.add(p1);
            }
            break :blk silu4(b, g).mul(u);
        },
        .swiglu_step => blk: {
            g = silu4(b, g);
            if (cfg.has_limit) {
                const p0_v = p0.to(.float4);
                g = b.min(g, p0_v);
                u = b.clamp(u, p0_v.neg(), p0_v);
            }
            break :blk g.mul(u);
        },
        .geglu_tanh => geluTanh4(b, g).mul(u),
        .capped_swiglu => blk: {
            const sig = b.constant(.float4, 1.0).div(b.exp(g.neg()).add(1.0));
            break :blk softcap4(b, g, p0).mul(sig).mul(softcap4(b, u, p1));
        },
        .silu => silu4(b, g),
        .gelu => geluTanh4(b, g),
        .relu => b.max(g, b.constant(.float4, 0.0)),
        .relu2 => blk: {
            const r = b.max(g, b.constant(.float4, 0.0));
            break :blk r.mul(r);
        },
    };
    if (cfg.rw_mode == .before_down) {
        y = y.mul(rw_before);
    }
    return y;
}

pub fn roundAct4(act_scalar: Scalar, cfg: ActCfg, v: Value) Value {
    if (!cfg.round_act or act_scalar == .float) return v;
    return v.to(.vec(act_scalar, 4)).to(.float4);
}

pub fn getGateUpGScales(b: *Builder, cfg: ActCfg, gu_gscale: Value, e: Value) struct { Value, Value } {
    const one = b.constant(.float, 1.0);
    return switch (cfg.gu_gscale_mode) {
        .none => .{ one, one },
        .per_expert => blk: {
            const raw = gu_gscale.load(e);
            const gs = if (cfg.gu_gscale_reciprocal) one.div(raw) else raw;
            break :blk .{ gs, gs };
        },
        .per_expert_pair => blk: {
            const base = e.to(.ulong).mul(@as(u64, 2));
            const raw_g = gu_gscale.load(base);
            const raw_u = gu_gscale.load(base.add(@as(u64, 1)));
            break :blk .{
                if (cfg.gu_gscale_reciprocal) one.div(raw_g) else raw_g,
                if (cfg.gu_gscale_reciprocal) one.div(raw_u) else raw_u,
            };
        },
    };
}

pub fn getDownGScale(b: *Builder, cfg: ActCfg, dn_gscale: Value, e: Value) Value {
    const one = b.constant(.float, 1.0);
    if (!cfg.has_down_gscale) return one;
    const raw = dn_gscale.load(e);
    return if (cfg.dn_gscale_reciprocal) one.div(raw) else raw;
}

/// Splits a 16-byte `uint4` into two `vec<act_scalar, 4>` (for 16-bit `bfloat`/`half`).
pub fn splitUint4ToHalf4Pair(b: *Builder, act_scalar: Scalar, raw: Value) struct { Value, Value } {
    std.debug.assert(act_scalar == .bfloat or act_scalar == .half);
    const vec4: Type = .vec(act_scalar, 4);
    return .{
        b.vec(.uint2, .{ raw.x(), raw.y() }).asType(vec4),
        b.vec(.uint2, .{ raw.z(), raw.w() }).asType(vec4),
    };
}

/// Loads `vec<act_scalar, 4>` from scalar `ActT` pointer `ptr` at element offset `off`
/// and widens to `float4`.
pub fn loadVec4AsFloat4(act_scalar: Scalar, ptr: Value, off: anytype) Value {
    const vec4: Type = .vec(act_scalar, 4);
    const v = ptr.add(off).to(vec4).load(0);
    return if (act_scalar == .float) v else v.to(.float4);
}

/// Stores `float4` (converting to `vec<act_scalar, 4>` if needed) to scalar `ActT`
/// pointer `ptr` at element offset `off`.
pub fn storeFloat4AsVec4(act_scalar: Scalar, ptr: Value, off: anytype, val: Value) void {
    const vec4: Type = .vec(act_scalar, 4);
    const dst = ptr.add(off).to(vec4);
    dst.store(0, if (act_scalar == .float) val else val.to(vec4));
}

pub fn loadAct4At(
    b: *Builder,
    act_scalar: Scalar,
    cfg: ActCfg,
    row_base: Value,
    k: Value,
    k_dim: Value,
    gs_g: Value,
    gs_u: Value,
    rw_before: Value,
    p0: Value,
    p1: Value,
) Value {
    const g = loadVec4AsFloat4(act_scalar, row_base, k);
    if (!cfg.hasInputTransform()) return g;
    const u = if (cfg.kind.isGated())
        loadVec4AsFloat4(act_scalar, row_base, k_dim.add(k))
    else
        b.constant(.float4, 0.0);
    return roundAct4(act_scalar, cfg, applyAct4(b, cfg, g, u, gs_g, gs_u, rw_before, p0, p1));
}

pub fn loadAct1At(
    b: *Builder,
    act_scalar: Scalar,
    cfg: ActCfg,
    row_base: Value,
    k: Value,
    k_dim: Value,
    gs_g: Value,
    gs_u: Value,
    rw_before: Value,
    p0: Value,
    p1: Value,
) Value {
    const g_raw = row_base.load(k);
    const g = if (act_scalar == .float) g_raw else g_raw.to(.float);
    if (!cfg.hasInputTransform()) return g;
    const u = if (cfg.kind.isGated()) blk: {
        const u_raw = row_base.load(k_dim.add(k));
        break :blk if (act_scalar == .float) u_raw else u_raw.to(.float);
    } else b.constant(.float, 0.0);
    const y = applyAct4(b, cfg, g.to(.float4), u.to(.float4), gs_g, gs_u, rw_before, p0, p1).x();
    return if (cfg.round_act and act_scalar != .float)
        y.to(.{ .scalar = act_scalar }).to(.float)
    else
        y;
}

/// Stores one output element `val` (float) into `out` at 64-bit element index `idx`,
/// converting to `act_scalar` unless `cfg.output_f32` is true.
pub fn storeOutElem(act_scalar: Scalar, cfg: ActCfg, out: Value, idx: Value, val: Value) void {
    if (cfg.output_f32) {
        out.store(idx, val);
    } else {
        out.store(idx, if (act_scalar == .float) val else val.to(.{ .scalar = act_scalar }));
    }
}

/// Loads one FP8 block-128 or per-channel scale (`f32` or `bf16`) as `float`.
pub fn loadF8Scale(act_cfg: ActCfg, s_base: Value, idx: Value) Value {
    return if (act_cfg.scale_f32)
        s_base.to(.float).load(idx)
    else
        s_base.to(.bfloat).load(idx).to(.float);
}

/// Bounds-checked 4-element scalar fallback for loading `src[col0..col0+4]` (and
/// `src[dim + col0..]` if gated), applying `applyAct4`, and storing into `dst[0..4]`.
/// When `zero_oob` is true, out-of-bounds lanes are explicitly zeroed in `dst`.
pub fn applyAct4Tail(
    b: *Builder,
    comptime act_scalar: Scalar,
    act_cfg: ActCfg,
    src: Value,
    dst: Value,
    col0: Value,
    dim: Value,
    gs_g: Value,
    gs_u: Value,
    rw: Value,
    p0: Value,
    p1: Value,
    comptime zero_oob: bool,
) void {
    const act_type: Type = .{ .scalar = act_scalar };
    const g_loc = b.local(.float4, b.constant(.float4, 0.0));
    const u_loc = b.local(.float4, b.constant(.float4, 0.0));
    inline for (0..4) |i| {
        const i_i32: i32 = @intCast(i);
        const idx = col0.add(i_i32);
        var in_b = b.openIf(idx.lt(dim));
        {
            const gv_raw = src.load(idx);
            g_loc.assign(g_loc.rvalue().insert(i_i32, if (act_scalar == .float) gv_raw else gv_raw.to(.float)));
            if (act_cfg.kind.isGated()) {
                const uv_raw = src.load(dim.to(.ulong).add(idx.to(.ulong)));
                u_loc.assign(u_loc.rvalue().insert(i_i32, if (act_scalar == .float) uv_raw else uv_raw.to(.float)));
            }
            in_b.close();
        }
    }
    const y = applyAct4(b, act_cfg, g_loc.rvalue(), u_loc.rvalue(), gs_g, gs_u, rw, p0, p1);
    inline for (0..4) |i| {
        const i_i32: i32 = @intCast(i);
        const yv = y.at(i_i32);
        const y_conv = if (act_scalar == .float) yv else yv.to(act_type);
        if (zero_oob) {
            dst.store(i_i32, b.ternary(col0.add(i_i32).lt(dim), y_conv, b.constant(act_type, 0.0)));
        } else {
            var in_b = b.openIf(col0.add(i_i32).lt(dim));
            {
                dst.store(i_i32, y_conv);
                in_b.close();
            }
        }
    }
}

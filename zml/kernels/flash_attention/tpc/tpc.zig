const std = @import("std");

const stdx = @import("stdx");

const mlirx = @import("../../../mlirx.zig");
const zml = @import("../../../zml.zig");

/// Gaudi TPC tiled online-softmax FlashAttention.
///
/// `causal`: query j sees keys up to `token_index + j`. Otherwise every key is
/// visible and `token_index` is ignored.
pub fn attention(
    q: zml.Tensor,
    k: zml.Tensor,
    v: zml.Tensor,
    token_index: zml.Tensor,
    causal: bool,
) zml.Tensor {
    stdx.debug.assert(
        q.shape().hasTags(.{ .q, .h, .hd }) and
            k.shape().hasTags(.{ .k, .h, .hd }) and
            v.shape().hasTags(.{ .k, .h, .hd }),
        "TPC flash attention requires q/h/hd and k/h/hd tags",
        .{},
    );
    const batched = q.shape().hasTag(.b) != null;
    const rank: usize = if (batched) 4 else 3;
    stdx.debug.assert(
        q.rank() == rank and k.rank() == rank and v.rank() == rank,
        "TPC flash attention expects rank-3 tensors or rank-4 tensors with a batch axis",
        .{},
    );
    stdx.debug.assert(
        q.dtype() == k.dtype() and q.dtype() == v.dtype(),
        "TPC flash attention requires matching Q/K/V dtypes",
        .{},
    );
    stdx.debug.assert(
        q.dtype() == .bf16 or q.dtype() == .f32,
        "TPC flash attention supports bf16 and f32",
        .{},
    );
    stdx.debug.assert(
        q.dim(.hd) > 0 and q.dim(.hd) <= 512 and q.dim(.hd) == k.dim(.hd) and k.dim(.hd) == v.dim(.hd),
        "TPC flash attention requires matching head dimensions in [1, 512]",
        .{},
    );
    stdx.debug.assert(
        k.dim(.h) > 0 and q.dim(.h) > 0 and @rem(q.dim(.h), k.dim(.h)) == 0 and k.dim(.h) == v.dim(.h),
        "TPC flash attention requires Hq divisible by Hkv and matching K/V heads",
        .{},
    );
    stdx.debug.assert(
        q.dim(.q) > 0 and (!causal or q.dim(.q) <= k.dim(.k)) and k.dim(.k) == v.dim(.k),
        "TPC flash attention requires 0 < Lq, Lq <= Lk when causal, and matching K/V lengths",
        .{},
    );
    stdx.debug.assert(
        token_index.dtype().isInteger(),
        "TPC flash attention requires integer token positions",
        .{},
    );
    if (batched) {
        stdx.debug.assert(
            k.shape().hasTag(.b) != null and v.shape().hasTag(.b) != null and
                q.dim(.b) == k.dim(.b) and q.dim(.b) == v.dim(.b),
            "TPC flash attention requires matching batch dimensions",
            .{},
        );
        stdx.debug.assert(
            token_index.rank() == 0 or
                (token_index.rank() == 1 and token_index.shape().hasTag(.b) != null and token_index.dim(.b) == q.dim(.b)),
            "TPC flash attention requires a scalar position or one position per batch element",
            .{},
        );
    } else {
        stdx.debug.assert(token_index.rank() == 0, "Unbatched TPC flash attention requires a scalar token position", .{});
    }

    const q_4d = if (batched)
        q.transpose(.{ .b, .q, .h, .hd })
    else
        q.transpose(.{ .q, .h, .hd }).insertAxes(0, .{.b});
    const k_4d = if (batched)
        k.transpose(.{ .b, .k, .h, .hd })
    else
        k.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b});
    const v_4d = if (batched)
        v.transpose(.{ .b, .k, .h, .hd })
    else
        v.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b});

    const batch = q_4d.dim(.b);
    const pos = token_index.convert(.i32).broad(zml.Shape.init(.{ .b = batch }, .i32));

    const compiler = zml.Compiler.current();
    const allocator = compiler.allocator;
    const q_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, q_4d.shape());
    const k_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, k_4d.shape());
    const v_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, v_4d.shape());
    const pos_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, pos.shape());

    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(q_4d.dim(.hd))));
    const ir = std.fmt.allocPrint(allocator,
        \\module {{ func.func @main(%q: {f}, %k: {f}, %v: {f}, %pos: {f}) -> {f} {{
        \\ %r = "gaudi.flash_attn_tpc"(%q,%k,%v,%pos) {{scale = {e} : f32, causal = {s}}} : ({f}, {f}, {f}, {f}) -> {f}
        \\ return %r : {f}
        \\}} }}
    , .{
        q_type,
        k_type,
        v_type,
        pos_type,
        q_type,
        scale,
        if (causal) "true" else "false",
        q_type,
        k_type,
        v_type,
        pos_type,
        q_type,
        q_type,
    }) catch unreachable;
    defer allocator.free(ir);

    const out_4d = zml.ops.synapseGraph(.{ q_4d, k_4d, v_4d, pos }, .{q_4d.shape()}, .{ .ir = ir })[0];
    const out = if (batched) out_4d else out_4d.squeeze(.b);
    return out.transpose(q.shape());
}

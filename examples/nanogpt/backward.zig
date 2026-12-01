const std = @import("std");
const log = std.log;

const zml = @import("zml");

const model = @import("model.zig");

pub fn Backward(comptime Layer: type) type {
    return struct { dx: zml.Tensor, grad: Layer };
}

pub fn geluDerivative(x: zml.Tensor) zml.Tensor {
    const sqrt_2_pi: f64 = @sqrt(2.0 * std.math.pi);

    // Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))  cumulative distribution fn
    const cdf = x.scale(1.0 / std.math.sqrt2).erf().addConstant(1).scale(0.5);
    // phi(x) = exp(-x^2 / 2) / sqrt(2*pi)  probability density fn
    const pdf = x.mul(x).scale(-0.5).exp().scale(1.0 / sqrt_2_pi);

    // GELU'(x) = Phi(x) + x * phi(x)
    return cdf.add(x.mul(pdf));
}

pub fn geluBackward(x: zml.Tensor, dy: zml.Tensor) zml.Tensor {
    return dy.mul(geluDerivative(x));
}
pub fn mlpBackward(mlp: model.Mlp, input: zml.Tensor, dy: zml.Tensor) Backward(model.Mlp) {
    // dx <─c_fc── dh <─gelu── dg <─c_proj── dy
    const x = if (input.shape().isFullyTagged()) input else input.withPartialTags(.{.d});
    const h = mlp.c_fc.forward(x, x.dtype());
    const g = model.geluExact(h);

    const dg = linearBackward(mlp.c_proj, g, dy);
    const dh = geluBackward(h, dg.dx);
    const dx = linearBackward(mlp.c_fc, x, dh);

    return .{ .dx = dx.dx, .grad = .{ .c_fc = dx.grad, .c_proj = dg.grad } };
}

/// Gradient of the mean cross-entropy loss with respect to the logits.
/// Differentiation formula: dL/dlogits = (softmax(logits) - onehot(targets)) / N,  N = B * T
pub fn crossEntropyBackward(logits: zml.Tensor, targets: zml.Tensor) zml.Tensor {
    const l = logits.withTags(.{ .b, .t, .voc });
    const y = targets.withTags(.{ .b, .t }).convert(.i32);

    // onehot[b, t, v] = 1 if v == y[b, t], else 0
    const voc_idx = zml.Tensor.iota(l.shape(), .voc); // {b, t, voc}, value = v
    const y_full = y.broad(voc_idx.shape()); // {b, t, voc}, value = y[b, t]
    const onehot = voc_idx.cmp(.EQ, y_full).convert(l.dtype());

    const n: f32 = @floatFromInt(y.count());
    return l.softmax(.voc).sub(onehot).scale(1.0 / n);
}

/// Manual differentiation for linear backward:
/// y = x · Wᵀ + b.   {b, t, dout}
/// dx = dy · W.      {b, t, d}
/// dW = dyᵀ· x.      {dout, d}
/// dB = ∑dy.         {dout}
pub fn linearBackward(linear: zml.nn.Linear, x: zml.Tensor, dy: zml.Tensor) Backward(zml.nn.Linear) {
    const in_ax = linear.weight.axis(linear.tag); // 0 or 1
    const out_tag = linear.weight.shape().tag(1 - in_ax);
    const b = zml.Shape.toTag(.b);
    const t = zml.Shape.toTag(.t);
    const x_ = x.withTags(.{ b, t, linear.tag });
    const dy_ = dy.withTags(.{ b, t, out_tag });

    const dx = dy_.dot(linear.weight, out_tag); // {b, t, d}
    const dw = dy_.dot(x_, .{ .b, .t }); // {dout, d}
    const db: ?zml.Tensor = if (linear.bias != null) dy_.sum(.b).sum(.t).squeeze(.b).squeeze(.t) else null;

    return .{
        .dx = dx,
        .grad = .{ .weight = dw, .bias = db, .tag = linear.tag },
    };
}

// dxhat += dy * w, dw += dy * xhat (sur {b, t})
// dxc += dxhat * rstd, drstd += dxhat * xc sur {.d}
// dvar += drstd * (-0.5) * rstd^3
// dxc += (broadcast(dvar) * 2 * xc ) / {.d}
// dx += dxc, dmu += -dxc sur {.d}
// dx += broadcast(dmu) / {.d}
pub fn layerNormBackward(ln: zml.nn.LayerNorm, x: zml.Tensor, dy: zml.Tensor) Backward(zml.nn.LayerNorm) {
    const x_ = x.withTags(.{ .b, .t, .d });
    const dy_ = dy.withTags(.{ .b, .t, .d });

    // forward
    const mu = x_.mean(.d); // {b, t, 1}
    const xc = x_.sub(mu.broad(x_.shape())); // {b, t, d}
    const variance = xc.mul(xc).mean(.d); // {b, t, 1}
    const rstd = variance.addConstant(ln.eps).rsqrt(); // {b, t, 1}
    const xhat = xc.mul(rstd.broad(x_.shape())); // {b, t, d}

    // backward, last to first
    const dw = dy_.mul(xhat).sum(.b).sum(.t).squeeze(.b).squeeze(.t); // {d}
    const dxhat = dy_.mul(ln.weight.broad(x_.shape())); // {b, t, d}
    var dxc = dxhat.mul(rstd.broad(x.shape()));
    const drstd = dxhat.mul(xc).sum(.d); // {b, t, 1}
    const dvar = drstd.mul(rstd.powByConst(3)).scale(-0.5); // {b, t, 1}
    const D: f32 = @floatFromInt(x_.dim(.d)); // D dimension requires f32
    const dxc_1 = dxhat.mul(rstd.broad(x_.shape()));
    const dxc_2 = dvar.broad(x_.shape()).mul(xc).scale(2.0 / D);
    dxc = dxc_1.add(dxc_2);
    // xc = x - mu, dmu = -Σ_d dxc
    const dmu = dxc.sum(.d).scale(-1.0); // {b, t, 1}
    const dx = dxc.add(dmu.broad(x_.shape()).scale(1.0 / D)); // {b, t, d}

    return .{ .dx = dx, .grad = .{ .weight = dw, .eps = ln.eps } };
}

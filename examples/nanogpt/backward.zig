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
    const h = mlp.c_fc.forward(model.mmIn(x), .f32);
    const g = model.geluExact(h);

    const dg = linearBackward(mlp.c_proj, g, dy);
    const dh = geluBackward(h, dg.dx);
    const dx = linearBackward(mlp.c_fc, x, dh);

    return .{ .dx = dx.dx, .grad = .{
        .c_fc = dx.grad,
        .c_proj = dg.grad,
        .gelu_tanh = mlp.gelu_tanh,
    } };
}

pub fn crossEntropyLoss(logits: zml.Tensor, targets: zml.Tensor) zml.Tensor {
    const l = logits.withTags(.{ .b, .t, .voc });
    const y = targets.withTags(.{ .b, .t }).convert(.i32);
    const voc_idx = zml.Tensor.iota(l.shape(), .voc);
    const onehot = voc_idx.cmp(.EQ, y.broad(voc_idx.shape())).convert(l.dtype());

    const logp = l.softmax(.voc).log(); // {b, t, voc}
    const picked = logp.mul(onehot).sum(.voc); // {b, t, 1}
    const n: f32 = @floatFromInt(y.count());
    return picked.sum(.b).sum(.t).scale(-1.0 / n); // {1, 1, 1}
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
    return l.softmax(.voc).sub(onehot).scale(1.0 / n); // dlogits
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

    const dx = model.mm(dy_, linear.weight, out_tag); // {b, t, d}
    const dw = model.mm(dy_, x_, .{ .b, .t }).transpose(linear.weight.shape()); // same axis order as the weight
    const db: ?zml.Tensor = if (linear.bias != null) dy_.sum(.b).sum(.t).squeeze(.b).squeeze(.t) else null;

    return .{
        .dx = dx,
        .grad = .{ .weight = dw, .bias = db, .tag = linear.tag },
    };
}

// dxhat += dy * w, dw += dy * xhat     {b, t}
// dxc += dxhat * rstd, drstd += dxhat * xc     {.d}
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
    const db: ?zml.Tensor = if (ln.bias != null) dy_.sum(.b).sum(.t).squeeze(.b).squeeze(.t) else null; // {d}

    return .{ .dx = dx, .grad = .{ .weight = dw, .bias = db, .eps = ln.eps } };
}

pub fn attnBackward(attn: model.Attn, x: zml.Tensor, gradOut: zml.Tensor) Backward(model.Attn) {
    // forward :
    // qkv  = c_attn(x)                         {b, t, dout=3x384}
    // q,k,v = chunk(qkv, .dout, 3)             {b, t, dout=384}
    // q    = split(q, .dout -> h, hd), t -> q  {b, q, h, hd}
    // k    = split(k, .dout -> h, hd), t -> k  {b, k, h, hd}
    // v    = split(v, .dout -> h, hd), t -> k  {b, k, h, hd}
    // s    = q.dot(k, .hd)                     {b, h, q, k}
    // s2   = s * 1/sqrt(hd)
    // s3   = s2 + mask
    // p    = softmax(s3, .k)                   {b, h, q, k}
    // y    = p.dot(v, .k)                      {b, h, q, hd}
    // y2   = mergeTranspose(y, h, hd -> dout)  {b, q, dout=384}
    // out  = c_proj(y2)                        {b, q, d}

    const x_ = x.withTags(.{ .b, .t, .d });
    const qkv = attn.c_attn.forward(model.mmIn(x_), .f32);
    var q, var k, var v = qkv.chunkExact(.dout, 3);
    q = q.splitAxis(.dout, .{ .h = attn.n_head, .hd = .auto }).rename(.{ .t = .q });
    k = k.splitAxis(.dout, .{ .h = attn.n_head, .hd = .auto }).rename(.{ .t = .k });
    v = v.splitAxis(.dout, .{ .h = attn.n_head, .hd = .auto }).rename(.{ .t = .k });

    if (model.flash_attention) return attnBackwardFlash(attn, x, gradOut, q, k, v);

    const hd: f32 = @floatFromInt(k.dim(.hd));
    const s = model.mm(q, k, .hd).scale(1.0 / @sqrt(hd));
    const mask = zml.nn.causalAttnMask(.{ .q = s.dim(.q), .k = s.dim(.k) }, s.dtype(), null);
    const p = s.add(mask.broad(s.shape())).softmax(.k); // {b, h, q, k}
    const y2 = model.mm(p, v, .k).transpose(.{ .b, .q, .h, .hd }).merge(.{ .dout = .{ .h, .hd } }); // {b, q, dout}

    // backward
    const proj = linearBackward(attn.c_proj, y2, gradOut); //  {b, t, dout=384}

    const dy = proj.dx
        .rename(.{ .t = .q })
        .splitAxis(.dout, .{ .h = attn.n_head, .hd = .auto }); // {b, q, h, hd}
    const dp = model.mm(dy, v, .hd); // {b, h, q, k}
    const dv = model.mm(dy, p, .q); // {b, h, hd, k}
    const dpp = dp.mul(p); // {b, h, q, k}
    const ds3 = dpp.sub(p.mul(dpp.sum(.k).broad(p.shape()))); // {b, h, q, k}
    const ds = ds3.scale(1.0 / @sqrt(hd)); // {b, h, q, k}

    // s = q.dot(k, .hd)
    const dq = model.mm(ds, k, .k); // {b, h, q, hd}
    const dk = model.mm(ds, q, .q); // {b, h, k, hd}

    const dq_ = dq.transpose(.{ .b, .q, .h, .hd }).merge(.{ .dout = .{ .h, .hd } }).rename(.{ .q = .t });
    const dk_ = dk.transpose(.{ .b, .k, .h, .hd }).merge(.{ .dout = .{ .h, .hd } }).rename(.{ .k = .t });
    const dv_ = dv.transpose(.{ .b, .k, .h, .hd }).merge(.{ .dout = .{ .h, .hd } }).rename(.{ .k = .t });

    const dqkv = zml.Tensor.concatenate(&.{ dq_, dk_, dv_ }, .dout); // {b, t, 1152}

    const fc = linearBackward(attn.c_attn, x, dqkv);

    return .{ .dx = fc.dx, .grad = .{
        .c_attn = fc.grad,
        .c_proj = proj.grad,
        .n_head = attn.n_head,
        .n_embd = attn.n_embd,
    } };
}
/// `attnBackward` with the FlashAttention-2 kernels: P and dS are recomputed per tile from the
/// forward logsumexp instead of materializing {b, h, q, k}.
fn attnBackwardFlash(attn: model.Attn, x: zml.Tensor, gradOut: zml.Tensor, q: zml.Tensor, k: zml.Tensor, v: zml.Tensor) Backward(model.Attn) {
    const fwd = model.flashForward(q, k, v); // out {b, q, h, hd}
    const y2 = fwd.out.convert(.f32).merge(.{ .dout = .{ .h, .hd } }); // {b, q, dout}

    const proj = linearBackward(attn.c_proj, y2, gradOut);
    const dy = proj.dx
        .rename(.{ .t = .q })
        .splitAxis(.dout, .{ .h = attn.n_head, .hd = .auto }); // {b, q, h, hd}
    const g = model.flashBackward(q, k, v, fwd, dy);

    const dq_ = g.dq.convert(.f32).transpose(.{ .b, .q, .h, .hd }).merge(.{ .dout = .{ .h, .hd } }).rename(.{ .q = .t });
    const dk_ = g.dk.convert(.f32).transpose(.{ .b, .k, .h, .hd }).merge(.{ .dout = .{ .h, .hd } }).rename(.{ .k = .t });
    const dv_ = g.dv.convert(.f32).transpose(.{ .b, .k, .h, .hd }).merge(.{ .dout = .{ .h, .hd } }).rename(.{ .k = .t });
    const dqkv = zml.Tensor.concatenate(&.{ dq_, dk_, dv_ }, .dout); // {b, t, 3 * d}

    const fc = linearBackward(attn.c_attn, x, dqkv);

    return .{ .dx = fc.dx, .grad = .{
        .c_attn = fc.grad,
        .c_proj = proj.grad,
        .n_head = attn.n_head,
        .n_embd = attn.n_embd,
    } };
}

pub fn blockBackward(block: model.Block, input: zml.Tensor, dout: zml.Tensor) Backward(model.Block) {
    // forward
    // a   = ln_1(x)
    // x1  = x + attn(a)        // first residual
    // b   = ln_2(x1)
    // out = x1 + mlp(b)        // second residual
    const x = input.withTags(.{ .b, .t, .d });
    const dy = dout.withTags(.{ .b, .t, .d });
    const a = block.ln_1.forward(x);
    const x1 = x.add(block.attn.forward(a));
    const b = block.ln_2.forward(x1);

    // backward
    // dx1 += dout , db += backwardMlp(dout)
    // dx1 += layerNormBackward(db)
    // dx += dx1, da = backwardAttn(dx1)
    // dx += layerNormBackward(da)
    const mlp = mlpBackward(block.mlp, b, dy);
    const ln2 = layerNormBackward(block.ln_2, x1, mlp.dx);
    const dx1 = dy.add(ln2.dx);
    const attn: Backward(model.Attn) = attnBackward(block.attn, a, dx1);
    const ln1 = layerNormBackward(block.ln_1, x, attn.dx);
    const dx = dx1.add(ln1.dx);

    return .{ .dx = dx, .grad = .{ .ln_1 = ln1.grad, .attn = attn.grad, .ln_2 = ln2.grad, .mlp = mlp.grad } };
}

pub const GptBackward = struct { loss: zml.Tensor, grad: model.Gpt };

pub fn gptBackward(gpt: model.Gpt, idx: zml.Tensor, targets: zml.Tensor) GptBackward {
    const tr = gpt.transformer;
    const n = tr.h.len;

    // forward
    // tok    = wte[idx]                    // {b, t, d}
    // pos    = wpe[0..T]                   // {t, d}
    // x0     = tok + broad(pos)            // {b, t, d}
    // x_i+1  = block_i(x_i)                // ×6
    // xf     = ln_f(x6)
    // logits = xf.dot(wte, .d)             // {b, t, voc}
    // loss   = CE(logits, y)
    const idx_ = idx.withTags(.{ .b, .t });
    const T = idx_.dim(.t);
    const pos = zml.Tensor.arange(.{ .end = T }, .i64).withTags(.{.t});

    const tok = tr.wte.forward(idx_); // {b, t, d}
    const pos_emb = tr.wpe.forward(pos); // {t, d}

    // block entries
    const xs = zml.Compiler.current().alloc(zml.Tensor, n + 1);
    xs[0] = tok.add(pos_emb.broad(tok.shape()));
    for (tr.h, 0..) |block, i| {
        xs[i + 1] = block.forward(xs[i]);
    }

    const xf = tr.ln_f.forward(xs[n]); // {b, t, d}
    const wte_w = tr.wte.weight.withTags(.{ .voc, .d });
    const logits = model.mm(xf, wte_w, .d); // {b, t, voc}

    // backward
    // dlogits = (softmax(logits) - onehot(y)) / N            {b, t, voc}, N = B*T  loss
    // dxf       = dlogits.dot(wte, .voc)                     {b, t, d} lm_heads
    // dwte_head = dlogits.dot(xf, .{b, t})                   {voc, d}
    // dx6, dln_f = layerNormBackward(ln_f, x6, dxf)   ln_f
    // dx = dx6
    // for i=5 to 0 :
    //     dx, dblock_i = blockBackward(block_i, x_i, dx)
    // dx = dx0
    // dtok = dx0                                             {b, t, d}
    // dpos = sum_b(dx0)                                      {t, d}
    // dwte_emb = onehot(idx).dot(dtok, .{b, t})              {voc, d}
    // dwpe     = onehot(pos).dot(dpos, .t)                   {block_size, d}
    // dwte = dwte_head + dwte_emb                            {voc, d}

    const dlogits = crossEntropyBackward(logits, targets); // {b, t, voc}
    const head = linearBackward(zml.nn.Linear.init(wte_w, null, .d), xf, dlogits);
    const lnf = layerNormBackward(tr.ln_f, xs[n], head.dx);

    // blocks, in reverse order
    const grads_h = zml.Compiler.current().alloc(model.Block, n);
    var dx = lnf.dx;
    var i = n;
    while (i > 0) {
        i -= 1;
        const bw = blockBackward(tr.h[i], xs[i], dx);
        grads_h[i] = bw.grad;
        dx = bw.dx;
    }
    // now dx == dx0

    // x0 = tok + broad(pos)
    const dtok = dx; // {b, t, d}
    const dpos = dx.sum(.b).squeeze(.b); // {t, d}

    // wte embedding: dwte_emb[idx[b, t]] += dtok[b, t]
    const dwte_emb = zml.Tensor.zeroes(wte_w.shape()).scatterSlices(
        .{ .voc = idx_.convert(.i32) }, // {b, t}
        dtok, // {b, t, d}
        .{ .update_fn = zml.Tensor.ScatterOpts.increment },
    ); // {voc, d}

    // wpe embedding: dwpe[pos[t]] += dpos[t]
    const dwpe = zml.Tensor.zeroes(tr.wpe.weight.shape()).scatterSlices(
        .{ .voc = pos.convert(.i32) }, // {t}
        dpos, // {t, d}
        .{ .update_fn = zml.Tensor.ScatterOpts.increment, .indices_are_sorted = true, .indices_are_unique = true },
    ); // {block_size, d}

    const dwte = head.grad.weight.add(dwte_emb); // {voc, d}

    return .{ .loss = crossEntropyLoss(logits, targets), .grad = .{
        .config = gpt.config,
        .transformer = .{
            .wte = .{ .weight = dwte },
            .wpe = .{ .weight = dwpe },
            .h = grads_h,
            .ln_f = lnf.grad,
        },
    } };
}

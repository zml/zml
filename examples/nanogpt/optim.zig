const std = @import("std");
const log = std.log;

const zml = @import("zml");

const backward = @import("backward.zig");
const common = @import("common.zig");
const inference = @import("inference.zig");
const model = @import("model.zig");

const Batch = struct { x: zml.Buffer, y: zml.Buffer };

pub fn getBatch(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    rand: std.Random,
    data: []align(1) const u16,
    b: usize,
    t: usize,
    mesh: ?*const zml.Mesh,
) !Batch {
    const x = try allocator.alloc(i64, b * t);
    defer allocator.free(x);
    const y = try allocator.alloc(i64, b * t);
    defer allocator.free(y);

    for (0..b) |i| {
        const off = rand.uintLessThan(usize, data.len - t - 1);
        for (0..t) |j| {
            x[i * t + j] = data[off + j];
            y[i * t + j] = data[off + j + 1]; // next character
        }
    }

    var shape = zml.Shape.init(.{ .b = b, .t = t }, .i64);
    if (mesh) |m| shape = shape.withPartitioning(m, .{ .b = .data }); // one batch slice per GPU
    return .{
        .x = try zml.Buffer.fromBytes(io, platform, shape, std.mem.sliceAsBytes(x)),
        .y = try zml.Buffer.fromBytes(io, platform, shape, std.mem.sliceAsBytes(y)),
    };
}

pub const TrainOut = struct { gpt: model.Gpt, opt: AdamW, loss: zml.Tensor };

pub const TrainConfig = .{
    .lr = 1e-3,
    .beta1 = 0.9,
    .beta2 = 0.99,
    .eps = 1e-8,
    .w_decay = 0.1,
};

pub fn trainStep(gpt: model.Gpt, opt: AdamW, x: zml.Tensor, y: zml.Tensor) TrainOut {
    const bw = backward.gptBackward(gpt, x, y);
    const upd = adamw(gpt, bw.grad, opt);
    return .{ .gpt = upd.gpt, .opt = upd.opt, .loss = bw.loss };
}

// SGD step
pub fn sgd(w: model.Gpt, g: model.Gpt, lr: f32) model.Gpt {
    const arena = zml.Compiler.current().arena.allocator();

    var out = w;
    out.transformer.h = arena.dupe(model.Block, w.transformer.h) catch @panic("OOM");

    const params = zml.meta.collectMutPtrs(zml.Tensor, arena, &out) catch @panic("OOM"); // model.parameters()
    const grads = zml.meta.collectValues(zml.Tensor, arena, &g) catch @panic("OOM");

    for (params, grads) |p, dp| {
        p.* = p.*.sub(dp.scale(lr)); // w = w - lr * dw
    }
    return out;
}

// Optimizer state
pub const AdamW = struct { m: model.Gpt, v: model.Gpt, t: zml.Tensor };
pub const AdamWOut = struct { gpt: model.Gpt, opt: AdamW };

pub fn copyGpt(arena: std.mem.Allocator, g: model.Gpt) model.Gpt {
    var c = g;
    c.transformer.h = arena.dupe(model.Block, g.transformer.h) catch @panic("OOM");
    return c;
}

/// State at step 0: m = v = 0, t = 0.
pub fn adamwInit(gpt: model.Gpt) AdamW {
    const arena = zml.Compiler.current().arena.allocator();
    var m = copyGpt(arena, gpt);
    var v = copyGpt(arena, gpt);
    for (zml.meta.collectMutPtrs(zml.Tensor, arena, &m) catch @panic("OOM")) |p| p.* = zml.Tensor.zeroes(p.shape());
    for (zml.meta.collectMutPtrs(zml.Tensor, arena, &v) catch @panic("OOM")) |p| p.* = zml.Tensor.zeroes(p.shape());
    return .{ .m = m, .v = v, .t = zml.Tensor.scalar(0, .f32) };
}

pub fn adamw(w: model.Gpt, g: model.Gpt, opt: AdamW) AdamWOut {
    const arena = zml.Compiler.current().arena.allocator();
    var out = copyGpt(arena, w);
    var m = copyGpt(arena, opt.m);
    var v = copyGpt(arena, opt.v);

    const params = zml.meta.collectMutPtrs(zml.Tensor, arena, &out) catch @panic("OOM");
    const grads = zml.meta.collectValues(zml.Tensor, arena, &g) catch @panic("OOM");
    const ms = zml.meta.collectMutPtrs(zml.Tensor, arena, &m) catch @panic("OOM");
    const vs = zml.meta.collectMutPtrs(zml.Tensor, arena, &v) catch @panic("OOM");

    // bias correction: m and v start at zero, so early averages are too small
    const t = opt.t.addConstant(1);
    const bc1 = zml.Tensor.scalar(TrainConfig.beta1, .f32).pow(t).scale(-1).addConstant(1); // 1 - beta1^t
    const bc2 = zml.Tensor.scalar(TrainConfig.beta2, .f32).pow(t).scale(-1).addConstant(1); // 1 - beta2^t

    for (params, grads, ms, vs) |p, dp, mp, vp| {
        mp.* = mp.*.scale(TrainConfig.beta1).add(dp.scale(1 - TrainConfig.beta1)); // m = β1·m + (1-β1)·g
        vp.* = vp.*.scale(TrainConfig.beta2).add(dp.mul(dp).scale(1 - TrainConfig.beta2));
        const m_hat = mp.*.div(bc1.broad(mp.shape()));
        const v_hat = vp.*.div(bc2.broad(vp.shape()));
        var step = m_hat.div(v_hat.sqrt().addConstant(TrainConfig.eps));
        if (p.rank() >= 2) step = step.add(p.*.scale(TrainConfig.w_decay)); // matrices only, not LayerNorm
        p.* = p.*.sub(step.scale(TrainConfig.lr));
    }
    return .{ .gpt = out, .opt = .{ .m = m, .v = v, .t = t } };
}

/// Mean cross-entropy loss on a batch, no weight update.
pub fn evalLoss(gpt: model.Gpt, x: zml.Tensor, y: zml.Tensor) zml.Tensor {
    return backward.gptBackward(gpt, x, y).loss;
}

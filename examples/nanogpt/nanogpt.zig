const std = @import("std");
const log = std.log;

const zml = @import("zml");

const backward = @import("backward.zig");
const inference = @import("inference.zig");
const model = @import("model.zig");
const train = @import("train.zig");

pub const std_options: std.Options = .{ .log_level = .info };

pub fn loadWeights(
    comptime T: type,
    layer: *const T,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: *const zml.io.TensorStore,
) !zml.Bufferized(T) {
    var buffers = try zml.mem.bufferize(allocator, T, layer);
    //errdefer zml.Buffer.deinitAll(T, &buffers);
    errdefer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(T, &buffers);

    var loader: zml.io.Loader = try .init(allocator, platform, .default);
    defer loader.deinit();

    try loader.load(io, T, layer, &buffers, store, .{});
    try loader.await(io);

    return buffers;
}

fn expectCloseRel(
    allocator: std.mem.Allocator,
    io: std.Io,
    name: []const u8,
    got: zml.Buffer,
    expected: zml.Buffer,
    opts: zml.testing.CompareOpts,
) !void {
    const a = try got.toSliceAlloc(allocator, io);
    defer a.free(allocator);
    const b = try expected.toSliceAlloc(allocator, io);
    defer b.free(allocator);

    var max_err: f32 = 0;
    var max_log: f32 = 0;
    var max_ref: f32 = 0;
    var count_close: usize = 0;
    var nan_or_inf = false;
    for (a.constItems(f32), b.constItems(f32)) |l, r| {
        if (!std.math.isFinite(l) or !std.math.isFinite(r)) {
            nan_or_inf = true;
            continue;
        }
        const err = @abs(l - r);
        max_err = @max(max_err, err);
        max_log = @max(max_ref, l);
        max_ref = @max(max_ref, r);
        const scale = @max(@abs(l), @abs(r));
        if (err <= opts.absolute_tolerance + opts.relative_tolerance * scale) count_close += 1;
    }
    // log.info("debug - ref Torch: {}, ZML: {}", .{ max_ref, max_log });
    const n: f32 = @floatFromInt(a.shape.count());
    const close_fraction = @as(f32, @floatFromInt(count_close)) / n;
    const ok = !nan_or_inf and close_fraction >= opts.minimum_close_fraction;
    if (ok) {
        log.info("{s:<40} max_err={e:<11.4}  OK", .{ name, max_err });
    } else {
        log.err("{s:<40} max_err={e:<11.4}  FAIL ({d:.1}% close)", .{ name, max_err, close_fraction * 100 });
    }
    if (!ok) return error.TestUnexpectedResult;
}

fn expectGrad(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: zml.io.TensorStore.View,
    key: []const u8,
    got: zml.Buffer,
    opts: zml.testing.CompareOpts,
) !void {
    var expected = try loadBufferFromStore(allocator, io, platform, store, key);
    defer expected.deinit();
    try expectCloseRel(allocator, io, key, got, expected, opts);
}

fn testBackward(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: zml.io.TensorStore.View,
    comptime func: anytype,
    comptime prefix: []const u8,
    layer: anytype,
    layer_weights: zml.Bufferized(@TypeOf(layer)),
    opts: zml.testing.CompareOpts,
) !void {

    // X
    const x_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".in.0").?);
    var x_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".in.0");
    defer x_buffer.deinit();

    // dY
    const dy_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".grad_out.0").?);
    var dy_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_out.0");
    defer dy_buffer.deinit();

    // PyTorch results
    var expected_dx = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_in.0");
    defer expected_dx.deinit();
    var expected_dw = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".weight.grad");
    defer expected_dw.deinit();

    const exe = try platform.compileFn(
        allocator,
        io,
        func,
        .{ layer, x_tensor, dy_tensor },
        .{ .meshes = &.{} },
    );
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ layer_weights, x_buffer, dy_buffer });

    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});
    var out = res.get(zml.Bufferized(backward.Backward(@TypeOf(layer)))); // { .dx, .grad = { .weight, ... } }
    defer out.dx.deinit();
    defer out.grad.weight.deinit();

    try expectCloseRel(allocator, io, prefix ++ " dx", out.dx, expected_dx, opts);
    try expectCloseRel(allocator, io, prefix ++ " dw", out.grad.weight, expected_dw, opts);
}

fn testMlpBackward(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: zml.io.TensorStore.View,
    layer: model.Mlp,
    layer_weights: zml.Bufferized(model.Mlp),
    opts: zml.testing.CompareOpts,
) !void {
    const prefix = "transformer.h.5.mlp";

    // X
    const x_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".in.0").?);
    var x_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".in.0");
    defer x_buffer.deinit();

    // dY
    const dy_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".grad_out.0").?);
    var dy_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_out.0");
    defer dy_buffer.deinit();

    // PyTorch results
    var expected_dx = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_in.0");
    defer expected_dx.deinit();
    var expected_dw_fc = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".c_fc.weight.grad");
    defer expected_dw_fc.deinit();
    var expected_dw_proj = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".c_proj.weight.grad");
    defer expected_dw_proj.deinit();

    const exe = try platform.compileFn(
        allocator,
        io,
        backward.mlpBackward,
        .{ layer, x_tensor, dy_tensor },
        .{ .meshes = &.{} },
    );
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ layer_weights, x_buffer, dy_buffer });

    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});
    var out = res.get(zml.Bufferized(backward.Backward(model.Mlp)));
    defer out.dx.deinit();
    defer out.grad.c_fc.weight.deinit();
    defer out.grad.c_proj.weight.deinit();

    // try zml.testing.expectClose(io, out.dx, expected_dx, opts);
    // try zml.testing.expectClose(io, out.grad.c_fc.weight, expected_dw_fc, opts);
    // try zml.testing.expectClose(io, out.grad.c_proj.weight, expected_dw_proj, opts);

    try expectCloseRel(allocator, io, prefix ++ " dx", out.dx, expected_dx, opts);
    try expectCloseRel(allocator, io, prefix ++ ".c_fc dw", out.grad.c_fc.weight, expected_dw_fc, opts);
    try expectCloseRel(allocator, io, prefix ++ ".c_proj dw", out.grad.c_proj.weight, expected_dw_proj, opts);
}

fn testAttnBackward(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: zml.io.TensorStore.View,
    layer: model.Attn,
    layer_weights: zml.Bufferized(model.Attn),
    opts: zml.testing.CompareOpts,
) !void {
    const prefix = "transformer.h.5.attn";

    const x_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".in.0").?);
    var x_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".in.0");
    defer x_buffer.deinit();

    const dy_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".grad_out.0").?);
    var dy_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_out.0");
    defer dy_buffer.deinit();

    var expected_dx = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_in.0");
    defer expected_dx.deinit();
    var expected_dw_attn = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".c_attn.weight.grad");
    defer expected_dw_attn.deinit();
    var expected_dw_proj = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".c_proj.weight.grad");
    defer expected_dw_proj.deinit();

    const exe = try platform.compileFn(
        allocator,
        io,
        backward.attnBackward,
        .{ layer, x_tensor, dy_tensor },
        .{ .meshes = &.{} },
    );
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ layer_weights, x_buffer, dy_buffer });

    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});
    var out = res.get(zml.Bufferized(backward.Backward(model.Attn)));
    defer out.dx.deinit();
    defer out.grad.c_attn.weight.deinit();
    defer out.grad.c_proj.weight.deinit();

    try expectCloseRel(allocator, io, prefix ++ " dx", out.dx, expected_dx, opts);
    try expectCloseRel(allocator, io, prefix ++ ".c_attn dw", out.grad.c_attn.weight, expected_dw_attn, opts);
    try expectCloseRel(allocator, io, prefix ++ ".c_proj dw", out.grad.c_proj.weight, expected_dw_proj, opts);
}

fn testBlockBackward(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: zml.io.TensorStore.View,
    layer: model.Block,
    layer_weights: zml.Bufferized(model.Block),
    opts: zml.testing.CompareOpts,
) !void {
    const prefix = "transformer.h.5";

    // X
    const x_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".in.0").?);
    var x_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".in.0");
    defer x_buffer.deinit();

    // dY
    const dy_tensor = zml.Tensor.fromShape(store.getShape(prefix ++ ".grad_out.0").?);
    var dy_buffer = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_out.0");
    defer dy_buffer.deinit();

    // PyTorch results
    var expected_dx = try loadBufferFromStore(allocator, io, platform, store, prefix ++ ".grad_in.0");
    defer expected_dx.deinit();

    const exe = try platform.compileFn(
        allocator,
        io,
        backward.blockBackward,
        .{ layer, x_tensor, dy_tensor },
        .{ .meshes = &.{} },
    );
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ layer_weights, x_buffer, dy_buffer });

    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});
    var out = res.get(zml.Bufferized(backward.Backward(model.Block)));
    defer out.dx.deinit();
    defer out.grad.ln_1.weight.deinit();
    defer out.grad.attn.c_attn.weight.deinit();
    defer out.grad.attn.c_proj.weight.deinit();
    defer out.grad.ln_2.weight.deinit();
    defer out.grad.mlp.c_fc.weight.deinit();
    defer out.grad.mlp.c_proj.weight.deinit();

    try expectCloseRel(allocator, io, prefix ++ " dx", out.dx, expected_dx, opts);
    try expectGrad(allocator, io, platform, store, prefix ++ ".ln_1.weight.grad", out.grad.ln_1.weight, opts);
    try expectGrad(allocator, io, platform, store, prefix ++ ".attn.c_attn.weight.grad", out.grad.attn.c_attn.weight, opts);
    try expectGrad(allocator, io, platform, store, prefix ++ ".attn.c_proj.weight.grad", out.grad.attn.c_proj.weight, opts);
    try expectGrad(allocator, io, platform, store, prefix ++ ".ln_2.weight.grad", out.grad.ln_2.weight, opts);
    try expectGrad(allocator, io, platform, store, prefix ++ ".mlp.c_fc.weight.grad", out.grad.mlp.c_fc.weight, opts);
    try expectGrad(allocator, io, platform, store, prefix ++ ".mlp.c_proj.weight.grad", out.grad.mlp.c_proj.weight, opts);
}

fn testGptBackward(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: zml.io.TensorStore.View,
    gpt: model.Gpt,
    gpt_weights: zml.Bufferized(model.Gpt),
    opts: zml.testing.CompareOpts,
) !void {
    const x_tensor = zml.Tensor.fromShape(store.getShape("x").?);
    var x_buffer = try loadBufferFromStore(allocator, io, platform, store, "x");
    defer x_buffer.deinit();
    const y_tensor = zml.Tensor.fromShape(store.getShape("y").?);
    var y_buffer = try loadBufferFromStore(allocator, io, platform, store, "y");
    defer y_buffer.deinit();

    const exe = try platform.compileFn(allocator, io, backward.gptBackward, .{ gpt, x_tensor, y_tensor }, .{ .meshes = &.{} });
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ gpt_weights, x_buffer, y_buffer });

    var res = try exe.results(allocator);
    //var out = res.get(zml.Bufferized(backward.Backward(model.Gpt))); // segfaults
    //defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(backward.Backward(model.Gpt), &out);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});

    var out: zml.Bufferized(backward.Backward(model.Gpt)) = undefined;
    out.grad = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    defer allocator.free(out.grad.transformer.h);

    res.fill(&out);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(backward.Backward(model.Gpt), &out);

    const g = out.grad.transformer;
    try expectGrad(allocator, io, platform, store, "transformer.wte.weight.grad", g.wte.weight, opts);
    try expectGrad(allocator, io, platform, store, "transformer.wpe.weight.grad", g.wpe.weight, opts);
    try expectGrad(allocator, io, platform, store, "transformer.ln_f.weight.grad", g.ln_f.weight, opts);

    var buf: [64]u8 = undefined;
    for (g.h, 0..) |blk, i| {
        const pairs = .{
            .{ "ln_1", blk.ln_1.weight },
            .{ "attn.c_attn", blk.attn.c_attn.weight },
            .{ "attn.c_proj", blk.attn.c_proj.weight },
            .{ "ln_2", blk.ln_2.weight },
            .{ "mlp.c_fc", blk.mlp.c_fc.weight },
            .{ "mlp.c_proj", blk.mlp.c_proj.weight },
        };
        inline for (pairs) |p| {
            const key = try std.fmt.bufPrint(&buf, "transformer.h.{d}." ++ p[0] ++ ".weight.grad", .{i});
            try expectGrad(allocator, io, platform, store, key, p[1], opts);
        }
    }
}

// Make sure a ZML function yields the same result as PyTorch
// Loads tensor + buffer from the PyTorch capture
// Loads the expected answer
// Compiles the ZML function for the device
// Runs it on the buffers
// Compares the result and report the difference / error
fn testLoss(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    activation_store: zml.io.TensorStore.View,
    opts: zml.testing.CompareOpts,
) !void {
    const logits_shape = activation_store.getShape("lm_head.out.0").?;
    const logits_tensor = zml.Tensor.fromShape(logits_shape);
    var logits_buffer = try loadBufferFromStore(allocator, io, platform, activation_store, "lm_head.out.0");
    defer logits_buffer.deinit();

    const targets_shape = activation_store.getShape("y").?;
    const targets_tensor = zml.Tensor.fromShape(targets_shape);
    var targets_buffer = try loadBufferFromStore(allocator, io, platform, activation_store, "y");
    defer targets_buffer.deinit();

    var expected = try loadBufferFromStore(allocator, io, platform, activation_store, "lm_head.grad_out.0");
    defer expected.deinit();

    const exe = try platform.compileFn(
        allocator,
        io,
        backward.crossEntropyBackward,
        .{ logits_tensor, targets_tensor },
        .{ .meshes = &.{} },
    );
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ logits_buffer, targets_buffer });

    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});
    var out_result = res.get(zml.Buffer);

    defer out_result.deinit();
    // try zml.testing.expectClose(io, out_result, expected, opts);
    try expectCloseRel(allocator, io, "cross-entropy", out_result, expected, opts);
}

fn testFn(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    activation_store: zml.io.TensorStore.View,
    comptime func: anytype,
    in0_key: []const u8,
    in1_key: []const u8,
    expected_key: []const u8,
    opts: zml.testing.CompareOpts,
) !void {
    const logits_shape = activation_store.getShape(in0_key).?;
    const logits_tensor = zml.Tensor.fromShape(logits_shape);
    var logits_buffer = try loadBufferFromStore(allocator, io, platform, activation_store, in0_key);
    defer logits_buffer.deinit();

    const targets_shape = activation_store.getShape(in1_key).?;
    const targets_tensor = zml.Tensor.fromShape(targets_shape);
    var targets_buffer = try loadBufferFromStore(allocator, io, platform, activation_store, in1_key);
    defer targets_buffer.deinit();

    var expected = try loadBufferFromStore(allocator, io, platform, activation_store, expected_key);
    defer expected.deinit();

    const exe = try platform.compileFn(
        allocator,
        io,
        func,
        .{ logits_tensor, targets_tensor },
        .{ .meshes = &.{} },
    );
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ logits_buffer, targets_buffer });

    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});
    var out_result = res.get(zml.Buffer);

    defer out_result.deinit();
    //try zml.testing.expectClose(io, out_result, expected, opts);
    try expectCloseRel(allocator, io, expected_key, out_result, expected, opts);
}

fn testLayer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    activation_store: zml.io.TensorStore.View,
    in_name: []const u8,
    out_name: []const u8,
    layer: anytype,
    layer_weights: zml.Bufferized(@TypeOf(layer)),
    meshes: []const *const zml.Mesh,
    opts: zml.testing.CompareOpts,
) !void {
    const in_key = try std.fmt.allocPrint(allocator, "{s}.in.0", .{in_name});
    defer allocator.free(in_key);
    const in_shape = activation_store.getShape(in_key) orelse {
        log.err("key not found: {s}", .{in_key});
        return error.NotFound;
    };
    var in_buffer = try loadBufferFromStore(allocator, io, platform, activation_store, in_key);
    defer in_buffer.deinit();
    const in_tensor = zml.Tensor.fromShape(in_shape);

    const out_key = try std.fmt.allocPrint(allocator, "{s}.out.0", .{out_name});
    defer allocator.free(out_key);
    var out_buffer_expected = try loadBufferFromStore(allocator, io, platform, activation_store, out_key);
    defer out_buffer_expected.deinit();

    // `zml.nn.Linear.forward` takes an explicit output dtype; every other layer here
    // is `fn (self, Tensor) Tensor`.
    const Layer = @TypeOf(layer);
    const Call = struct {
        fn forward(l: Layer, x: zml.Tensor) zml.Tensor {
            return if (Layer == zml.nn.Linear) l.forward(x, x.dtype()) else Layer.forward(l, x);
        }
    };
    const exe = try platform.compileFn(allocator, io, Call.forward, .{ layer, in_tensor }, .{ .meshes = meshes });
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    args.set(.{ layer_weights, in_buffer });

    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    exe.call(io, args, &res, .{});

    var out_result = res.get(zml.Buffer);
    defer out_result.deinit();
    //try zml.testing.expectClose(io, out_result, out_buffer_expected, opts);
    try expectCloseRel(allocator, io, out_key, out_result, out_buffer_expected, opts);
}

fn testForwardAll(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: zml.io.TensorStore.View,
    gpt: model.Gpt,
    gpt_weights: zml.Bufferized(model.Gpt),
    opts: zml.testing.CompareOpts,
) !void {
    var buf: [64]u8 = undefined;
    for (gpt.transformer.h, gpt_weights.transformer.h, 0..) |block, block_w, i| {
        const attn = try std.fmt.bufPrint(&buf, "transformer.h.{d}.attn", .{i});
        try testLayer(allocator, io, platform, store, attn, attn, block.attn, block_w.attn, &.{}, opts);

        const name = try std.fmt.bufPrint(&buf, "transformer.h.{d}", .{i});
        try testLayer(allocator, io, platform, store, name, name, block, block_w, &.{}, opts);
    }
}

fn testBackwardAll(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    activations_store: zml.io.TensorStore.View,
    gpt: model.Gpt,
    gpt_weights: zml.Bufferized(model.Gpt),
) !void {
    log.info("{s:_^64}", .{" cross-entropy backward "});
    try testFn(allocator, io, platform, activations_store, backward.crossEntropyBackward, "lm_head.out.0", "y", "lm_head.grad_out.0", .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    log.info("{s:_^64}", .{" linear backward "});
    try testBackward(allocator, io, platform, activations_store, backward.linearBackward, "transformer.h.5.mlp.c_proj", gpt.transformer.h[5].mlp.c_proj, gpt_weights.transformer.h[5].mlp.c_proj, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    log.info("{s:_^64}", .{" gelu backward "});
    const p = "transformer.h.5.mlp.gelu";
    try testFn(allocator, io, platform, activations_store, backward.geluBackward, p ++ ".in.0", p ++ ".grad_out.0", p ++ ".grad_in.0", .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    log.info("{s:_^64}", .{" mlp backward "});
    try testMlpBackward(allocator, io, platform, activations_store, gpt.transformer.h[5].mlp, gpt_weights.transformer.h[5].mlp, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    log.info("{s:_^64}", .{" layernorm backward "});
    try testBackward(allocator, io, platform, activations_store, backward.layerNormBackward, "transformer.h.5.ln_1", gpt.transformer.h[5].ln_1, gpt_weights.transformer.h[5].ln_1, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    log.info("{s:_^64}", .{" attention backward "});
    try testAttnBackward(allocator, io, platform, activations_store, gpt.transformer.h[5].attn, gpt_weights.transformer.h[5].attn, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    log.info("{s:_^64}", .{" block backward "});
    try testBlockBackward(allocator, io, platform, activations_store, gpt.transformer.h[5], gpt_weights.transformer.h[5], .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    log.info("{s:_^64}", .{" gpt backward "});
    try testGptBackward(allocator, io, platform, activations_store, gpt, gpt_weights, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });
}

fn loadBufferFromStore(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, store: zml.io.TensorStore.View, key: []const u8) !zml.Buffer {
    const shape = store.getShape(key) orelse {
        log.err("key not found: {s}", .{key});
        return error.NotFound;
    };

    const host_bytes = try allocator.alloc(u8, shape.byteSize());
    defer allocator.free(host_bytes);

    var io_buffer: [8 * 1024]u8 = undefined;
    var reader = try store.getReader(key, io, &io_buffer);
    defer reader.deinit();

    _ = try reader.interface.readSliceAll(host_bytes);

    return zml.Buffer.fromBytes(io, platform, shape, host_bytes);
}

pub fn trainBatch(
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    view: zml.io.TensorStore.View,
    config: model.Config,
    gpt: model.Gpt,
    gpt_weights: zml.Bufferized(model.Gpt),
    steps: usize,
) !zml.Bufferized(model.Gpt) {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, "examples/nanogpt/weights/train.bin", allocator, .limited(64 << 20));
    defer allocator.free(bytes);
    const data = std.mem.bytesAsSlice(u16, bytes);
    var prng = std.Random.DefaultPrng.init(1337);
    const rand = prng.random();

    const B = 16;
    const T: usize = @intCast(config.block_size);
    const shape = zml.Shape.init(.{ .b = B, .t = T }, .i64);

    const x_tensor = zml.Tensor.fromShape(shape);
    const y_tensor = zml.Tensor.fromShape(shape);

    // compile once

    // symbolic description of the optimizer state, for compilation
    const m_desc = try model.Gpt.init(arena, view, config);
    const v_desc = try model.Gpt.init(arena, view, config);
    const opt_desc: train.AdamW = .{ .m = m_desc, .v = v_desc, .t = zml.Tensor.fromShape(zml.Shape.init(.{}, .f32)) };

    // --- initial state, computed once on the device ---
    const init_exe = try platform.compileFn(allocator, io, train.adamwInit, .{gpt}, .{ .meshes = &.{} });
    defer init_exe.deinit();
    var init_args = try init_exe.args(allocator);
    defer init_args.deinit(allocator);
    var init_res = try init_exe.results(allocator);
    defer init_res.deinit(allocator);
    init_args.set(.{gpt_weights});
    init_exe.call(io, init_args, &init_res, .{});

    var opt0: zml.Bufferized(train.AdamW) = undefined;
    opt0.m = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    defer allocator.free(opt0.m.transformer.h);
    opt0.v = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    defer allocator.free(opt0.v.transformer.h);
    init_res.fill(&opt0);

    const exe = try platform.compileFn(allocator, io, train.trainStep, .{ gpt, opt_desc, x_tensor, y_tensor }, .{ .meshes = &.{} });
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    // output struct
    var out: zml.Bufferized(train.TrainOut) = undefined;
    out.gpt = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    // defer allocator.free(out.gpt.transformer.h);
    out.opt.m = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    defer allocator.free(out.opt.m.transformer.h);
    out.opt.v = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    defer allocator.free(out.opt.v.transformer.h);

    var weights = gpt_weights; // step 0: main's weights
    var loss_sum: f32 = 0;
    var opt = opt0;

    for (0..steps) |step| {
        var batch = try getBatch(allocator, io, platform, rand, data, B, T);
        defer batch.x.deinit();
        defer batch.y.deinit();
        args.set(.{ weights, opt, batch.x, batch.y });

        exe.call(io, args, &res, .{});

        // previous step's weights no longer needed
        if (step == 0) {
            zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(train.AdamW, &opt0); // initial state, ours
        } else {
            zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &out.gpt);
            zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(train.AdamW, &out.opt);
        }
        res.fill(&out);
        weights = out.gpt;
        opt = out.opt;

        const loss = try out.loss.getValue(f32, io);
        loss_sum += loss;
        if ((step + 1) % 100 == 0) {
            log.info("step {d:>5}  loss {d:.4}", .{ step + 1, loss_sum / 100 });
            loss_sum = 0;
        }

        out.loss.deinit();
    }

    // zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &out.gpt);
    zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(train.AdamW, &out.opt);
    return out.gpt;
}

const Batch = struct { x: zml.Buffer, y: zml.Buffer };

fn getBatch(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, rand: std.Random, data: []align(1) const u16, b: usize, t: usize) !Batch {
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
    const shape = zml.Shape.init(.{ .b = b, .t = t }, .i64);
    return .{
        .x = try zml.Buffer.fromBytes(io, platform, shape, std.mem.sliceAsBytes(x)),
        .y = try zml.Buffer.fromBytes(io, platform, shape, std.mem.sliceAsBytes(y)),
    };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);
    if (args.len != 3) {
        log.err("Usage: {s} weights.safetensors activations.safetensors", .{args[0]});
        return error.InvalidArguments;
    }
    const model_path, const activations_path = args[1..3].*;
    const repo = try std.Io.Dir.cwd().openDir(
        io,
        "examples/nanogpt/weights/",
        .{},
    );
    defer repo.close(io);
    const parsed_config = try model.parseConfig(model.Config, allocator, io, repo);
    defer parsed_config.deinit();
    const config = parsed_config.value;

    var activations_registry = try zml.safetensors.TensorRegistry.fromPath(
        allocator,
        io,
        activations_path,
    );
    defer activations_registry.deinit();

    var model_registry = try zml.safetensors.TensorRegistry.fromPath(
        allocator,
        io,
        model_path,
    );
    defer model_registry.deinit();

    var model_store: zml.io.TensorStore = .fromRegistry(
        allocator,
        &model_registry,
        &.{},
    );
    defer model_store.deinit();

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    log.info("platform: {s}", .{@tagName(platform.target)});
    defer platform.deinit(allocator, io);

    var activations_store: zml.io.TensorStore = .fromRegistry(
        allocator,
        &activations_registry,
        &.{},
    );
    defer activations_store.deinit();

    const arena = init.arena.allocator(); // USE GPA
    // const gpt = try model.Gpt.init(arena, model_store.view(), config);
    // var gpt_weights = try loadWeights(
    //     model.Gpt,
    //     &gpt,
    //     arena,
    //     io,
    //     platform,
    //     &model_store,
    // );
    // defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &gpt_weights); // MUST DIE

    // log.info("{s:_^64}", .{" forward "});
    // try testForwardAll(arena, io, platform, activations_store.view(), gpt, gpt_weights, .{ .absolute_tolerance = 1e-5, .relative_tolerance = 0 });
    // try testBackwardAll(arena, io, platform, activations_store.view(), gpt, gpt_weights);
    //
    // log.info("{s:_^64}", .{" cross-entropy-loss "});
    // try testFn(allocator, io, platform, activations_store.view(), backward.crossEntropyLoss, "lm_head.out.0", "y", "loss", .{ .absolute_tolerance = 1e-6, .relative_tolerance = 0 });

    var init_registry = try zml.safetensors.TensorRegistry.fromPath(allocator, io, "examples/nanogpt/weights/nanogpt.init.safetensors");
    defer init_registry.deinit();
    var init_store: zml.io.TensorStore = .fromRegistry(allocator, &init_registry, &.{});
    defer init_store.deinit();

    const gpt0 = try model.Gpt.init(arena, init_store.view(), config);
    const gpt0_weights = try loadWeights(model.Gpt, &gpt0, arena, io, platform, &init_store);
    //defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &gpt0_weights);

    log.info("{s:_^64}", .{" train "});

    var trained = try trainBatch(allocator, arena, io, platform, init_store.view(), config, gpt0, gpt0_weights, 5000);
    defer allocator.free(trained.transformer.h);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &trained);

    try inference.generate(arena, io, gpt0, platform, "CORIOLANUS:\nThat haz a straight stoop to his good behold! this come;\n", trained, config);
}

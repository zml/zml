const std = @import("std");
const log = std.log;

const zml = @import("zml");

const backward = @import("backward.zig");
const inference = @import("inference.zig");
const model = @import("model.zig");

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

    try zml.testing.expectClose(io, out.dx, expected_dx, opts);
    try zml.testing.expectClose(io, out.grad.weight, expected_dw, opts);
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

    try zml.testing.expectClose(io, out.dx, expected_dx, opts);
    try zml.testing.expectClose(io, out.grad.c_fc.weight, expected_dw_fc, opts);
    try zml.testing.expectClose(io, out.grad.c_proj.weight, expected_dw_proj, opts);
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
    try zml.testing.expectClose(io, out_result, expected, opts);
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
    try zml.testing.expectClose(io, out_result, expected, opts);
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
    try zml.testing.expectClose(io, out_result, out_buffer_expected, opts);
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
    defer platform.deinit(allocator, io);

    var activations_store: zml.io.TensorStore = .fromRegistry(
        allocator,
        &activations_registry,
        &.{},
    );
    defer activations_store.deinit();

    // ======== GPT ========
    std.log.info("———— GPT ————", .{});
    const arena = init.arena.allocator(); // USE GPA
    const gpt = try model.Gpt.init(arena, model_store.view(), config);
    var gpt_weights = try loadWeights(
        model.Gpt,
        &gpt,
        arena,
        io,
        platform,
        &model_store,
    );
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &gpt_weights); // MUST DIE

    //try Gpt.generate(arena, io, gpt, platform, "CORIOLANUS:\nThat haz a straight stoop to his good behold! this come;\n", gpt_weights, config);

    //try testLoss(init.arena.allocator(), io, platform, activations_store.view(), .{ .absolute_tolerance = 1e-6 });
    //std.log.info("———— linear backward ————", .{});
    //try testBackward(allocator, io, platform, activations_store.view(), gpt.transformer.h[5].mlp.c_proj, gpt_weights.transformer.h[5].mlp.c_proj, .{ .absolute_tolerance = 1e-6 });

    try testFn(allocator, io, platform, activations_store.view(), backward.crossEntropyBackward, "lm_head.out.0", "y", "lm_head.grad_out.0", .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    std.log.info("———— gelu backward ————", .{});
    const p = "transformer.h.5.mlp.gelu";
    try testFn(allocator, io, platform, activations_store.view(), backward.geluBackward, p ++ ".in.0", p ++ ".grad_out.0", p ++ ".grad_in.0", .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    std.log.info("———— mlp backward ————", .{});
    try testMlpBackward(allocator, io, platform, activations_store.view(), gpt.transformer.h[5].mlp, gpt_weights.transformer.h[5].mlp, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    std.log.info("———— linear ————", .{});
    try testBackward(allocator, io, platform, activations_store.view(), backward.linearBackward, "transformer.h.5.mlp.c_proj", gpt.transformer.h[5].mlp.c_proj, gpt_weights.transformer.h[5].mlp.c_proj, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });

    std.log.info("———— layernorm ————", .{});
    try testBackward(allocator, io, platform, activations_store.view(), backward.layerNormBackward, "transformer.h.5.ln_1", gpt.transformer.h[5].ln_1, gpt_weights.transformer.h[5].ln_1, .{ .absolute_tolerance = 1e-7, .relative_tolerance = 0 });
}

const std = @import("std");
const log = std.log;

const zml = @import("zml");

const backward = @import("backward.zig");
const common = @import("common.zig");
const model = @import("model.zig");
const optim = @import("optim.zig");

const Batch = struct { x: zml.Buffer, y: zml.Buffer };

pub const std_options: std.Options = .{ .log_level = .info };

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
    const opt_desc: optim.AdamW = .{ .m = m_desc, .v = v_desc, .t = zml.Tensor.fromShape(zml.Shape.init(.{}, .f32)) };

    // --- initial state, computed once on the device ---
    const init_exe = try platform.compileFn(allocator, io, optim.adamwInit, .{gpt}, .{ .meshes = &.{} });
    defer init_exe.deinit();
    var init_args = try init_exe.args(allocator);
    defer init_args.deinit(allocator);
    var init_res = try init_exe.results(allocator);
    defer init_res.deinit(allocator);
    init_args.set(.{gpt_weights});
    init_exe.call(io, init_args, &init_res, .{});

    var opt0: zml.Bufferized(optim.AdamW) = undefined;
    opt0.m = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    defer allocator.free(opt0.m.transformer.h);
    opt0.v = try zml.mem.bufferize(allocator, model.Gpt, &gpt);
    defer allocator.free(opt0.v.transformer.h);
    init_res.fill(&opt0);

    const exe = try platform.compileFn(allocator, io, optim.trainStep, .{ gpt, opt_desc, x_tensor, y_tensor }, .{ .meshes = &.{} });
    defer exe.deinit();

    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    // output struct
    var out: zml.Bufferized(optim.TrainOut) = undefined;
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
        var batch = try optim.getBatch(allocator, io, platform, rand, data, B, T);
        defer batch.x.deinit();
        defer batch.y.deinit();
        args.set(.{ weights, opt, batch.x, batch.y });

        exe.call(io, args, &res, .{});

        // previous step's weights no longer needed
        if (step == 0) {
            zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(optim.AdamW, &opt0); // initial state, ours
        } else {
            zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &out.gpt);
            zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(optim.AdamW, &out.opt);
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
    zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(optim.AdamW, &out.opt);
    return out.gpt;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const arena = init.arena.allocator();

    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);
    if (args.len != 4) {
        log.err("Usage: {s} config.json init.safetensors out.ckpt", .{args[0]});
        return error.InvalidArguments;
    }
    const config_path, const init_path, const out_path = args[1..4].*;

    const dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(config_path).?, .{});
    defer dir.close(io);
    const parsed_config = try model.parseConfig(model.Config, allocator, io, dir);
    defer parsed_config.deinit();
    const config = parsed_config.value;

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform: {s}", .{@tagName(platform.target)});

    var registry = try zml.safetensors.TensorRegistry.fromPath(allocator, io, init_path);
    defer registry.deinit();
    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{});
    defer store.deinit();

    const gpt = try model.Gpt.init(arena, store.view(), config);
    var weights = try common.loadWeights(model.Gpt, &gpt, arena, io, platform, &store);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &weights);

    var trained = try trainBatch(allocator, arena, io, platform, store.view(), config, gpt, weights, 5000);
    defer allocator.free(trained.transformer.h);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &trained);

    try common.saveWeights(allocator, io, out_path, &trained);
    log.info("saved {s}", .{out_path});
}

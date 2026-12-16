const std = @import("std");
const log = std.log;

const zml = @import("zml");

const backward = @import("backward.zig");
const common = @import("common.zig");
const model = @import("model.zig");
const optim = @import("optim.zig");

/// Profile steps 5-7 of the training into this directory (optional last CLI argument).
var profile_dir: ?[]const u8 = null;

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
    data: []align(1) const u16,
    steps: usize,
    batch_size: usize,
    dp: *const zml.Mesh,
) !zml.Bufferized(model.Gpt) {
    var prng = std.Random.DefaultPrng.init(1337);
    const rand = prng.random();

    const B = batch_size;
    const T: usize = @intCast(config.block_size);
    const shape = zml.Shape.init(.{ .b = B, .t = T }, .i64).withPartitioning(dp, .{ .b = .data });

    const x_tensor = zml.Tensor.fromShape(shape);
    const y_tensor = zml.Tensor.fromShape(shape);

    // compile once

    // symbolic description of the optimizer state, for compilation
    const m_desc = try model.Gpt.init(arena, view, config);
    const v_desc = try model.Gpt.init(arena, view, config);
    const opt_desc: optim.AdamW = .{ .m = m_desc, .v = v_desc, .t = zml.Tensor.fromShape(zml.Shape.init(.{}, .f32)) };

    // --- initial state, computed once on the device ---
    const init_exe = try platform.compileFn(allocator, io, optim.adamwInit, .{gpt}, .{ .meshes = &.{dp} });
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

    const exe = try platform.compileFn(allocator, io, optim.trainStep, .{ gpt, opt_desc, x_tensor, y_tensor }, .{ .meshes = &.{dp} });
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
    var opt = opt0;

    const warmup = 10;
    var t0: std.Io.Timestamp = .now(io, .awake);

    var profiler: ?zml.Platform.Profiler = if (profile_dir) |dir|
        try platform.profiler(allocator, io, .{ .session_id = "nanogpt", .repository_path = dir })
    else
        null;
    defer if (profiler) |*p| p.deinit();

    for (0..steps) |step| {
        if (step == 5) if (profiler) |*p| try p.start();
        if (step == warmup) t0 = .now(io, .awake);
        var batch = try optim.getBatch(allocator, io, platform, rand, data, B, T, dp);
        defer batch.x.deinit();
        defer batch.y.deinit();
        args.set(.{ weights, opt, batch.x, batch.y });

        exe.call(io, args, &res, .{});

        if (step == 7) if (profiler) |*p| {
            // profile steps 5-7
            if (try p.stop()) |profile| log.info("profile: {s}, {s}", .{ profile.protobuf_path, profile.perfetto_path });
        };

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

        const log_every: usize = if (steps < 100) 10 else 100;
        const sync = (step + 1) % log_every == 0 or step + 1 == warmup or step + 1 == steps;
        if (sync) {
            const loss = try out.loss.getValue(f32, io); // blocks until this step is done on device
            log.info("step {d:>5}  loss {d:.4}", .{ step + 1, loss });
        }
        out.loss.deinit();
    }

    const dt_s = @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / std.time.ns_per_s;
    const timed: f64 = @floatFromInt(steps - warmup);
    const tokens: f64 = @floatFromInt(B * T);
    log.info("time per iteration: {d:.1}ms, {d:.0} tok/s", .{ dt_s / timed * 1000, tokens * timed / dt_s });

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
    if (args.len != 8 and args.len != 9) {
        log.err("Usage: {s} config.json train.bin init.safetensors out.safetensors steps batch_size f32|bf16|bf16-flash [profile_dir]", .{args[0]});
        return error.InvalidArguments;
    }
    const config_path, const train_path, const init_path, const out_path, const steps_arg, const b_arg, const precision = args[1..8].*;
    if (args.len == 9) profile_dir = args[8];
    // bf16-flash: bf16 matmuls and the CuTe FlashAttention-2 forward/backward kernels (CUDA).
    model.flash_attention = std.mem.eql(u8, precision, "bf16-flash");
    model.matmul_dtype = if (model.flash_attention) .bf16 else std.meta.stringToEnum(zml.DataType, precision) orelse return error.InvalidArguments;
    const steps = try std.fmt.parseInt(usize, steps_arg, 10);
    const batch_size = try std.fmt.parseInt(usize, b_arg, 10);
    const config = try model.parseConfig(allocator, io, config_path);
    const data = try common.loadTokens(arena, io, train_path);

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform: {s}", .{@tagName(platform.target)});

    // Data parallel
    const dp = try platform.registerMesh("dp", .mesh(.{ .data = .low_bandwidth }));

    var registry = try zml.safetensors.TensorRegistry.fromPath(allocator, io, init_path);
    defer registry.deinit();
    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{});
    defer store.deinit();

    const gpt = try model.Gpt.init(arena, store.view(), config);
    var weights = try common.loadWeights(model.Gpt, &gpt, arena, io, platform, &store);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &weights);

    var trained = try trainBatch(
        allocator,
        arena,
        io,
        platform,
        store.view(),
        config,
        gpt,
        weights,
        data,
        steps,
        batch_size,
        dp,
    );
    defer allocator.free(trained.transformer.h);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &trained);

    try common.saveWeights(allocator, io, out_path, &gpt, &store, &trained);
    log.info("saved {s}", .{out_path});
}

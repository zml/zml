const std = @import("std");
const log = std.log;

const zml = @import("zml");

const common = @import("common.zig");
const model = @import("model.zig");
const optim = @import("optim.zig");

/// Mean loss over n random batches of data
fn estimateLoss(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    exe: anytype,
    weights: zml.Bufferized(model.Gpt),
    data: []align(1) const u16,
    n: usize,
) !f32 {
    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    var res = try exe.results(allocator);
    defer res.deinit(allocator);

    var prng = std.Random.DefaultPrng.init(42);
    var sum: f32 = 0;
    for (0..n) |_| {
        var batch = try optim.getBatch(allocator, io, platform, prng.random(), data, B, T);
        defer batch.x.deinit();
        defer batch.y.deinit();
        args.set(.{ weights, batch.x, batch.y });
        exe.call(io, args, &res, .{});
        var loss = res.get(zml.Buffer);
        defer loss.deinit();
        sum += try loss.getValue(f32, io);
    }
    return sum / @as(f32, @floatFromInt(n));
}

const B = 16;
const T = 256;

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const arena = init.arena.allocator();

    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);
    if (args.len != 5) {
        log.err("Usage: {s} config.json train.bin val.bin model.safetensors", .{args[0]});
        return error.InvalidArguments;
    }
    const config_path, const train_path, const val_path, const model_path = args[1..5].*;

    const dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(config_path).?, .{});
    defer dir.close(io);
    const parsed_config = try model.parseConfig(model.Config, allocator, io, dir);
    defer parsed_config.deinit();
    const config = parsed_config.value;

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform: {s}", .{@tagName(platform.target)});

    var registry = try zml.safetensors.TensorRegistry.fromPath(allocator, io, model_path);
    defer registry.deinit();
    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{});
    defer store.deinit();

    const gpt = try model.Gpt.init(arena, store.view(), config);
    var weights = try common.loadWeights(model.Gpt, &gpt, arena, io, platform, &store);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &weights);

    const train_bytes = try std.Io.Dir.cwd().readFileAlloc(io, train_path, allocator, .limited(64 << 20));
    defer allocator.free(train_bytes);
    const val_bytes = try std.Io.Dir.cwd().readFileAlloc(io, val_path, allocator, .limited(64 << 20));
    defer allocator.free(val_bytes);

    const shape = zml.Shape.init(.{ .b = B, .t = T }, .i64);
    const exe = try platform.compileFn(allocator, io, optim.evalLoss, .{ gpt, zml.Tensor.fromShape(shape), zml.Tensor.fromShape(shape) }, .{ .meshes = &.{} });
    defer exe.deinit();

    const n = 50;
    const train_loss = try estimateLoss(allocator, io, platform, exe, weights, std.mem.bytesAsSlice(u16, train_bytes), n);
    const val_loss = try estimateLoss(allocator, io, platform, exe, weights, std.mem.bytesAsSlice(u16, val_bytes), n);
    log.info("{s}  train loss {d:.4}  val loss {d:.4}", .{ std.fs.path.basename(model_path), train_loss, val_loss });
}

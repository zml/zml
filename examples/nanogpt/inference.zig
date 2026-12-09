const std = @import("std");
const log = std.log;

const zml = @import("zml");

const common = @import("common.zig");
const inference = @import("inference.zig");
const model = @import("model.zig");

const chars = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";

pub fn generate(
    allocator: std.mem.Allocator,
    io: std.Io,
    layer: model.Gpt,
    platform: *const zml.Platform,
    prompt: []const u8,
    layer_weights: zml.Bufferized(model.Gpt),
    config: model.Config,
) !void {
    const ctx = config.block_size;
    const max_new_tokens = 512;
    const rng = zml.Tensor.Rng.init();
    var rng_buf = try rng.initBuffer(io, platform, 1337);
    defer zml.Tensor.Rng.deinitBuffer(&rng_buf);
    // Prompt + generated tokens
    //var history: [1024]i64 = undefined;
    const history = try allocator.alloc(i64, prompt.len + max_new_tokens);
    defer allocator.free(history);
    for (prompt, 0..) |c, i| {
        history[i] = @intCast(std.mem.indexOfScalar(u8, chars, c) orelse 0);
    }
    var len: usize = prompt.len;
    std.debug.print("{s}", .{prompt});
    // Returns logits for every position
    const in_tensor = zml.Tensor.init(.{ 1, ctx }, .i64);
    const active_length = zml.Tensor.init(.{}, .u32);
    const exe = try platform.compileFn(
        allocator,
        io,
        model.Gpt.forwardAll,
        .{ layer, in_tensor, config, active_length, rng },
        .{ .meshes = &.{} },
    );
    defer exe.deinit();
    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    var res = try exe.results(allocator);
    defer res.deinit(allocator);
    const window = try allocator.alloc(i64, ctx);
    defer allocator.free(window);
    // Autoregressive inference
    while (len < prompt.len + max_new_tokens) : (len += 1) {
        // Sliding window + padding
        const start = len -| ctx;
        @memset(window, 0);
        @memcpy(window[0 .. len - start], history[start..len]);
        var in_buffer = try zml.Buffer.fromBytes(io, platform, in_tensor.shape(), std.mem.sliceAsBytes(window));
        defer in_buffer.deinit();
        var active_length_buf = try zml.Buffer.scalar(io, platform, len - start, .u32);
        defer active_length_buf.deinit();
        args.set(.{ layer_weights, in_buffer, active_length_buf, rng_buf });
        exe.call(io, args, &res, .{});
        var out = res.get(zml.Bufferized(Output));
        defer out.tokens.deinit();
        const token = try out.tokens.getValue(u32, io);
        zml.Tensor.Rng.deinitBuffer(&rng_buf);
        rng_buf = out.rng;
        history[len] = token;
        std.debug.print("{c}", .{chars[token]});
    }
    std.debug.print("\n", .{});
}

pub const Output = struct {
    tokens: zml.Tensor,
    rng: zml.Tensor.Rng,
};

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

    const config_path, const shapes_path, const ckpt_path = args[1..4].*;

    const dir = try std.Io.Dir.cwd().openDir(io, std.fs.path.dirname(config_path).?, .{});
    defer dir.close(io);
    const parsed_config = try model.parseConfig(model.Config, allocator, io, dir);
    defer parsed_config.deinit();
    const config = parsed_config.value;

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    log.info("platform: {s}", .{@tagName(platform.target)});

    var registry = try zml.safetensors.TensorRegistry.fromPath(allocator, io, shapes_path);
    defer registry.deinit();
    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{});
    defer store.deinit();

    const gpt = try model.Gpt.init(arena, store.view(), config);

    var weights = if (std.mem.endsWith(u8, ckpt_path, ".safetensors"))
        try common.loadSafetensors(allocator, arena, io, platform, ckpt_path, config)
    else
        try common.loadCheckpoint(allocator, arena, io, platform, ckpt_path, gpt);
    // defer allocator.free(weights.transformer.h);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Gpt, &weights);

    try inference.generate(arena, io, gpt, platform, "CORIOLANUS:\n", weights, config);
}

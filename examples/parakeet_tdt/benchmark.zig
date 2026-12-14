const std = @import("std");
const zml = @import("zml");
const model = @import("model.zig");

const Pipeline = struct {
    encoder: model.Encoder,
    decoder: model.Decode,

    pub fn forward(self: Pipeline, features: zml.Tensor) model.Decode.Result {
        return self.decoder.forward(self.encoder.forwardBatch(features));
    }
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len != 9 and args.len != 10) {
        std.log.err("usage: benchmark WEIGHTS CONFIG FEATURES OUTPUT BATCH AUDIO_SECONDS REPEATS WARMUPS", .{});
        return error.InvalidArguments;
    }
    const batch = try std.fmt.parseInt(i64, args[5], 10);
    const audio_seconds = try std.fmt.parseFloat(f64, args[6]);
    const repeats = try std.fmt.parseInt(usize, args[7], 10);
    const warmups = try std.fmt.parseInt(usize, args[8], 10);
    if (batch <= 0 or repeats == 0 or audio_seconds <= 0) return error.InvalidArguments;
    const config_data = try std.Io.Dir.cwd().readFileAlloc(io, args[2], allocator, .unlimited);
    const config = (try std.json.parseFromSlice(model.Config, allocator, config_data, .{})).value;
    if (config.num_decoder_layers == 0 or config.num_decoder_layers > 8 or config.max_symbols_per_step == 0 or config.num_mel_bins <= 0) return error.InvalidConfig;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, args[3], allocator, .unlimited);
    const frame_bytes: usize = @intCast(config.num_mel_bins * @sizeOf(f32) * batch);
    if (bytes.len == 0 or bytes.len % frame_bytes != 0) return error.InvalidFeatures;
    const frames: i64 = @intCast(bytes.len / frame_bytes);
    const features = zml.Tensor.init(.{ batch, frames, config.num_mel_bins }, .f32);
    const platform = try zml.Platform.auto(init.gpa, io, .{});
    defer platform.deinit(init.gpa, io);
    std.log.info("{f}", .{platform.fmtVerbose()});
    var registry = try zml.safetensors.TensorRegistry.fromPath(init.gpa, io, args[1]);
    defer registry.deinit();
    var store = zml.io.TensorStore.fromRegistry(init.gpa, &registry, &.{platform.replicated_mesh});
    defer store.deinit();
    const pipeline: Pipeline = .{
        .encoder = try model.Encoder.init(allocator, store.view(), config),
        .decoder = .{ .step = try model.Step.init(allocator, store.view(), config), .config = config },
    };
    var executable = try platform.compile(init.gpa, io, pipeline, .forward, .{features}, .{ .xla_dump_to = if (args.len == 10) args[9] else null });
    defer executable.deinit();
    var buffers = try zml.mem.bufferize(allocator, Pipeline, &pipeline);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(Pipeline, &buffers);
    var loader = try zml.io.Loader.init(allocator, platform, .default);
    defer loader.deinit();
    try loader.load(io, Pipeline, &pipeline, &buffers, &store, .{});
    try loader.await(io);
    var input = try zml.Buffer.fromBytes(io, platform, features.shape(), bytes);
    defer input.deinit();
    var exe_args = try executable.args(init.gpa);
    defer exe_args.deinit(init.gpa);
    var results = try executable.results(init.gpa);
    defer results.deinit(init.gpa);
    exe_args.set(.{ buffers, input });
    for (0..warmups + repeats) |index| {
        const start = std.Io.Clock.now(.awake, io);
        executable.call(io, exe_args, &results, .{});
        var result = results.get(zml.Bufferized(model.Decode.Result));
        defer result.tokens.deinit();
        defer result.unfinished.deinit();
        // Include transfer of all transcript token IDs, but not compilation,
        // feature extraction or model loading. No fabricated encoder-only RTFx.
        var host = try result.tokens.toSliceAlloc(init.gpa, io);
        defer host.free(init.gpa);
        var unfinished = try result.unfinished.toSliceAlloc(init.gpa, io);
        defer unfinished.free(init.gpa);
        const elapsed = @as(f64, @floatFromInt(start.durationTo(std.Io.Clock.now(.awake, io)).toNanoseconds())) / 1e9;
        for (unfinished.items(u8)) |pending| if (pending != 0) return error.DecoderDidNotAdvance;
        if (index >= warmups) std.log.info("BENCH batch={d} frames={d} run={d} seconds={d:.6} rtfx={d:.3}", .{ batch, frames, index - warmups, elapsed, audio_seconds / elapsed });
        if (index + 1 == warmups + repeats) try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = args[4], .data = host.bytes });
    }
}

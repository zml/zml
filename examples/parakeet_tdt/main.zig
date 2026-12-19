const std = @import("std");
const zml = @import("zml");
const model = @import("model.zig");

pub const std_options: std.Options = .{ .log_level = .info };

fn load(comptime T: type, value: *const T, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, store: *const zml.io.TensorStore) !zml.Bufferized(T) {
    var buffers = try zml.mem.bufferize(allocator, T, value);
    errdefer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(T, &buffers);
    var loader = try zml.io.Loader.init(allocator, platform, .default);
    defer loader.deinit();
    try loader.load(io, T, value, &buffers, store, .{});
    try loader.await(io);
    return buffers;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(allocator);
    if (args.len != 5 and args.len != 6) {
        std.log.err("usage: parakeet_tdt WEIGHTS.safetensors CONFIG.json FEATURES.f32 OUTPUT_PREFIX [encode-only]", .{});
        return error.InvalidArguments;
    }
    const config_data = try std.Io.Dir.cwd().readFileAlloc(io, args[2], allocator, .unlimited);
    const config = (try std.json.parseFromSlice(model.Config, allocator, config_data, .{})).value;
    if (config.num_decoder_layers == 0 or config.num_decoder_layers > 8 or config.max_symbols_per_step == 0 or config.durations.len == 0) return error.InvalidConfig;
    if (config.hidden_size <= 0 or config.num_attention_heads <= 0 or
        @mod(config.hidden_size, config.num_attention_heads) != 0 or @mod(config.hidden_size, 2) != 0 or
        config.decoder_hidden_size <= 0 or config.num_hidden_layers == 0 or
        config.num_mel_bins <= 0 or @mod(config.num_mel_bins, 8) != 0 or
        config.blank_token_id < 0 or @as(usize, @intCast(config.blank_token_id)) >= config.vocab_size) return error.InvalidConfig;
    for (config.durations) |duration| if (duration < 0) return error.InvalidConfig;
    const features_data = try std.Io.Dir.cwd().readFileAlloc(io, args[3], allocator, .unlimited);
    const frame_bytes: usize = @intCast(config.num_mel_bins * @sizeOf(f32));
    if (features_data.len == 0 or features_data.len % frame_bytes != 0) return error.InvalidFeatures;
    const frames: i64 = @intCast(features_data.len / frame_bytes);
    const features = zml.Tensor.init(.{ 1, frames, config.num_mel_bins }, .f32);

    const platform = try zml.Platform.auto(init.gpa, io, .{});
    defer platform.deinit(init.gpa, io);
    std.log.info("{f}", .{platform.fmtVerbose()});
    var registry = try zml.safetensors.TensorRegistry.fromPath(init.gpa, io, args[1]);
    defer registry.deinit();
    var store = zml.io.TensorStore.fromRegistry(init.gpa, &registry, &.{platform.replicated_mesh});
    defer store.deinit();
    const encoder = try model.Encoder.init(allocator, store.view(), config);
    var encoder_exe = try platform.compile(init.gpa, io, encoder, .forward, .{features}, .{});
    defer encoder_exe.deinit();
    var encoder_buffers = try load(model.Encoder, &encoder, allocator, io, platform, &store);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Encoder, &encoder_buffers);
    var input = try zml.Buffer.fromBytes(io, platform, features.shape(), features_data);
    defer input.deinit();
    var encoder_args = try encoder_exe.args(init.gpa);
    defer encoder_args.deinit(init.gpa);
    var encoder_results = try encoder_exe.results(init.gpa);
    defer encoder_results.deinit(init.gpa);
    encoder_args.set(.{ encoder_buffers, input });
    encoder_exe.call(io, encoder_args, &encoder_results, .{});
    var encoded = encoder_results.get(zml.Buffer);
    defer encoded.deinit();
    const host_encoded = try encoded.toSliceAlloc(allocator, io);
    const encoded_path = try std.fmt.allocPrint(allocator, "{s}.encoded.f32", .{args[4]});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = encoded_path, .data = host_encoded.bytes });
    if (args.len == 6) {
        if (!std.mem.eql(u8, args[5], "encode-only")) return error.InvalidArguments;
        return;
    }

    const step = try model.Step.init(allocator, store.view(), config);
    const state = zml.Tensor.init(.{ config.num_decoder_layers, config.decoder_hidden_size }, .f32);
    var step_exe = try platform.compile(init.gpa, io, step, .forward, .{
        zml.Tensor.init(encoded.shape().dims(), .f32), zml.Tensor.init(.{}, .i32),                                                        zml.Tensor.init(.{}, .i32),
        state,                                         zml.Tensor.init(.{ config.num_decoder_layers, config.decoder_hidden_size }, .f32),
    }, .{});
    defer step_exe.deinit();
    var step_buffers = try load(model.Step, &step, allocator, io, platform, &store);
    defer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(model.Step, &step_buffers);
    const zeros = try allocator.alloc(f32, config.num_decoder_layers * @as(usize, @intCast(config.decoder_hidden_size)));
    @memset(zeros, 0);
    var hidden = try zml.Buffer.fromBytes(io, platform, state.shape(), std.mem.sliceAsBytes(zeros));
    defer hidden.deinit();
    var cell = try zml.Buffer.fromBytes(io, platform, state.shape(), std.mem.sliceAsBytes(zeros));
    defer cell.deinit();
    var step_args = try step_exe.args(init.gpa);
    defer step_args.deinit(init.gpa);
    var step_results = try step_exe.results(init.gpa);
    defer step_results.deinit(init.gpa);
    var tokens: std.ArrayList(i32) = .empty;
    var frame: i32 = 0;
    var token = config.blank_token_id;
    var symbols: usize = 0;
    while (frame < encoded.shape().dim(0)) {
        var frame_buffer = try zml.Buffer.scalar(io, platform, frame, .i32);
        defer frame_buffer.deinit();
        var token_buffer = try zml.Buffer.scalar(io, platform, token, .i32);
        defer token_buffer.deinit();
        step_args.set(.{ step_buffers, encoded, frame_buffer, token_buffer, hidden, cell });
        step_exe.call(io, step_args, &step_results, .{});
        var result = step_results.get(zml.Bufferized(model.Step.Result));
        defer result.logits.deinit();
        const logits = (try result.logits.toSliceAlloc(allocator, io)).items(f32);
        const predicted: i32 = @intCast(std.mem.indexOfMax(f32, logits[0..config.vocab_size]));
        var advance = config.durations[std.mem.indexOfMax(f32, logits[config.vocab_size..])];
        if (predicted == config.blank_token_id) {
            advance = @max(advance, 1);
            result.hidden.deinit();
            result.cell.deinit();
        } else {
            try tokens.append(allocator, predicted);
            token = predicted;
            hidden.deinit();
            cell.deinit();
            hidden = result.hidden;
            cell = result.cell;
        }
        symbols = if (advance == 0) symbols + 1 else 0;
        if (symbols >= config.max_symbols_per_step) return error.DecoderDidNotAdvance;
        frame += advance;
    }
    const tokens_path = try std.fmt.allocPrint(allocator, "{s}.tokens.i32", .{args[4]});
    try std.Io.Dir.cwd().writeFile(io, .{ .sub_path = tokens_path, .data = std.mem.sliceAsBytes(tokens.items) });
}

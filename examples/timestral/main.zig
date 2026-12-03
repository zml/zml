const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const model = @import("model.zig");

const Args = struct {
    model: []const u8,
    input: []const u8,

    pub const help =
        \\Use timestral --model=<path> --input=<path>
        \\
        \\ Run Timestral forecasting.
        \\
        \\ Options:
        \\   --model=<path>    Path to the model repository
        \\   --input=<path>    Safetensors file with an `input` tensor (batch, variate, time).
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const args = stdx.flags.parse(init.minimal.args, Args);
    var model_dir = try std.Io.Dir.cwd().openDir(io, args.model, .{});
    defer model_dir.close(io);

    const platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    const config = try parseConfig(model.Config, allocator, io, model_dir);
    defer config.deinit();

    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.model);
    defer registry.deinit();

    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{platform.replicated_mesh});
    defer store.deinit();

    const forecaster: model.Model = .init(allocator, store.view(), config.value);
    defer forecaster.deinit(allocator);

    const input_shape: zml.Shape, const input_bytes: []u8 = try readInput(allocator, io, platform, args.input);
    defer allocator.free(input_bytes);

    const input: zml.Tensor = .fromShape(input_shape);

    var executable = try platform.compile(allocator, io, forecaster, .forward, .{input}, .{});
    defer executable.deinit();

    var weights = try zml.mem.bufferize(allocator, model.Model, &forecaster);
    defer model.Model.unloadBuffers(&weights, allocator);

    var loader: zml.io.Loader = try .init(allocator, platform, .default);
    defer loader.deinit();

    try loader.load(io, model.Model, &forecaster, &weights, &store, .{});
    try loader.await(io);

    var input_buffer: zml.Buffer = try .fromBytes(io, platform, input_shape, input_bytes);
    defer input_buffer.deinit();

    var exe_args = try executable.args(allocator);
    defer exe_args.deinit(allocator);

    var results = try executable.results(allocator);
    defer results.deinit(allocator);

    exe_args.set(.{ weights, input_buffer });

    executable.call(io, exe_args, &results, .{});
    var result = results.get(zml.Buffer);
    defer result.deinit();

    const result_slice = try result.toSliceAlloc(allocator, io);
    defer result_slice.free(allocator);

    std.debug.print(
        "\n\nThe result is {d}\n",
        .{result_slice},
    );
}

/// Reads the `input` tensor of a safetensors file into host memory, owned by the caller.
fn readInput(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, path: []const u8) !struct { zml.Shape, []u8 } {
    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, path);
    defer registry.deinit();

    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{platform.replicated_mesh});
    defer store.deinit();

    const key = "inputs";
    const shape = store.getShape(key) orelse return error.NotFound;

    const bytes = try allocator.alloc(u8, shape.byteSize());
    errdefer allocator.free(bytes);

    var io_buffer: [8 * 1024]u8 = undefined;
    var reader = try store.getReader(key, io, &io_buffer);
    defer reader.deinit();
    _ = try reader.interface.readSliceAll(bytes);

    return .{ shape.withTags(.{ .batch, .variate, .time }), bytes };
}

pub fn parseConfig(comptime T: type, allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !std.json.Parsed(T) {
    const file = try dir.openFile(io, "config.json", .{});
    defer file.close(io);

    var buffer: [256]u8 = undefined;
    var file_reader = file.reader(io, &buffer);
    var reader: std.json.Reader = .init(allocator, &file_reader.interface);
    defer reader.deinit();

    return try std.json.parseFromTokenSource(T, allocator, &reader, .{ .ignore_unknown_fields = true });
}

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const model = @import("model.zig");

const Args = struct {
    model: []const u8,
    input: []const u8,
    output: ?[]const u8 = null,

    pub const help =
        \\Use timestral --model=<path> --input=<path> [--output=<path>]
        \\
        \\ Run Timestral forecasting.
        \\
        \\ Options:
        \\   --model=<path>    Path to the model repository
        \\   --input=<path>    Safetensors file with an `input` tensor (batch, variate, time).
        \\   --output=<path>   Safetensors file to write the `inputs` and `outputs` tensors to.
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

    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.model);
    defer registry.deinit();

    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{platform.replicated_mesh});
    defer store.deinit();

    var forecaster: model.LoadedModel = try .init(allocator, io, model_dir, store.view());
    defer forecaster.deinit(allocator);

    var buffers = try forecaster.loadBuffers(allocator, io, platform, &store);
    defer forecaster.unloadBuffers(&buffers, allocator);

    const input_shape: zml.Shape, const input_bytes: []u8 = try readInput(allocator, io, platform, args.input);
    defer allocator.free(input_bytes);

    const input: zml.Tensor = .fromShape(input_shape);

    var executable = try platform.compile(allocator, io, forecaster.inner, .forward, .{input}, .{});
    defer executable.deinit();

    var input_buffer: zml.Buffer = try .fromBytes(io, platform, input_shape, input_bytes);
    defer input_buffer.deinit();

    var exe_args = try executable.args(allocator);
    defer exe_args.deinit(allocator);

    var results = try executable.results(allocator);
    defer results.deinit(allocator);

    exe_args.set(.{ buffers, input_buffer });

    executable.call(io, exe_args, &results, .{});
    var result = results.get(zml.Bufferized(model.PostProcessor.Output));
    defer result.quantiles.deinit();
    defer result.feedback.deinit();

    const quantiles_slice = try result.quantiles.toSliceAlloc(allocator, io);
    defer quantiles_slice.free(allocator);

    std.debug.print(
        "\n\nThe result is {d}\n",
        .{quantiles_slice},
    );

    if (args.output) |output| {
        const inputs: zml.Slice = .init(input_shape, input_bytes);
        try writeSafetensors(allocator, io, output, &.{ "inputs", "outputs" }, &.{ inputs, quantiles_slice });
    }
}

/// Writes the given slices as a safetensors file at `path`.
fn writeSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    names: []const []const u8,
    slices: []const zml.Slice,
) !void {
    std.debug.assert(names.len == slices.len);

    var header: std.Io.Writer.Allocating = .init(allocator);
    defer header.deinit();
    const hw = &header.writer;

    try hw.writeByte('{');
    var offset: usize = 0;
    for (names, slices, 0..) |name, slice, i| {
        if (i > 0) try hw.writeByte(',');
        const size = slice.shape.byteSize();
        try hw.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ name, try safetensorsDtype(slice.dtype()) });
        for (slice.shape.dims(), 0..) |d, j| {
            if (j > 0) try hw.writeByte(',');
            try hw.print("{d}", .{d});
        }
        try hw.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + size });
        offset += size;
    }
    try hw.writeByte('}');
    // The data section must start 8-byte aligned: pad the header with spaces.
    while (hw.end % 8 != 0) try hw.writeByte(' ');

    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);

    var buffer: [8 * 1024]u8 = undefined;
    var file_writer = file.writer(io, &buffer);
    const writer = &file_writer.interface;

    try writer.writeInt(u64, hw.end, .little);
    try writer.writeAll(header.written());
    for (slices) |slice| try writer.writeAll(slice.constData());
    try writer.flush();
}

fn safetensorsDtype(dtype: zml.DataType) ![]const u8 {
    return switch (dtype) {
        .f64 => "F64",
        .f32 => "F32",
        .f16 => "F16",
        .bf16 => "BF16",
        .i64 => "I64",
        .i32 => "I32",
        .i16 => "I16",
        .i8 => "I8",
        .u64 => "U64",
        .u32 => "U32",
        .u16 => "U16",
        .u8 => "U8",
        .bool => "BOOL",
        else => error.UnsupportedDataType,
    };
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

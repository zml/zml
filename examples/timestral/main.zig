const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const model = @import("./model.zig");
const session = @import("./session.zig");

const Args = struct {
    model: []const u8,
    input: []const u8,
    output: ?[]const u8 = null,
    max_context: ?u32 = null,
    ragged_batch_size: u32 = 32,
    forecast_steps: ?u32 = null,

    pub const help =
        \\Use timestral --model=<path> --input=<path> [--output=<path>] [--max-context=<n>] [--ragged-batch-size=<n>] [--forecast-steps=<n>]
        \\
        \\ Run Timestral forecasting.
        \\
        \\ Options:
        \\   --model=<path>    Path to the model repository
        \\   --input=<path>    Safetensors file with `targets` (batch, variate, time) and optional `past_covariates` (batch, covariate, time).
        \\   --output=<path>   Safetensors file to write the `inputs` and `outputs` tensors to.
        \\   --max-context=<n>        Maximum time steps per series (default: model context length).
        \\   --ragged-batch-size=<n>  Maximum number of series (rows) per call (default: 32).
        \\   --forecast-steps=<n>     Time steps to forecast (default: 4 * block_size * patch_size).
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

    var forecaster: model.LoadedForecaster = try .init(allocator, io, model_dir, store.view(), args.forecast_steps, model.hasF64(platform));
    defer forecaster.deinit(allocator);

    var buffers = try forecaster.loadBuffers(allocator, io, platform, &store);
    defer forecaster.unloadBuffers(&buffers, allocator);

    const config = forecaster.parsed_config.value;
    const max_context = args.max_context orelse config.context_length;
    if (max_context % config.patch_size != 0) return error.InvalidMaxContext;

    const ragged: model.RaggedInputs = .{
        .values = .fromShape(.init(.{ .row = args.ragged_batch_size, .time = max_context }, .f32)),
        .ragged = .{
            .roles = .fromShape(.init(.{ .row = args.ragged_batch_size }, .u8)),
            .groups = .fromShape(.init(.{ .row = args.ragged_batch_size }, .u32)),
        },
    };

    var series: session.HostTimeSeries = try .init(allocator, ragged);
    defer series.deinit(allocator);

    try readInput(allocator, io, platform, args.input, &series);

    var executable = try platform.compile(allocator, io, forecaster.inner, .forward, .{ragged}, .{});
    defer executable.deinit();

    var input_buffers = try series.toBuffers(io, platform);
    defer input_buffers.values.deinit();
    defer input_buffers.ragged.roles.deinit();
    defer input_buffers.ragged.groups.deinit();

    var exe_args = try executable.args(allocator);
    defer exe_args.deinit(allocator);

    var results = try executable.results(allocator);
    defer results.deinit(allocator);

    exe_args.set(.{ buffers, input_buffers });

    const start: std.Io.Timestamp = .now(io, .awake);
    executable.call(io, exe_args, &results, .{});
    var result = results.get(zml.Bufferized(zml.Tensor));
    defer result.deinit();

    const quantiles_slice = try result.toSliceAlloc(allocator, io);
    defer quantiles_slice.free(allocator);
    std.debug.print(
        "Inference took {f} (rows: {d}, context: {d}, horizon: {d})\n",
        .{ start.untilNow(io, .awake), args.ragged_batch_size, max_context, forecaster.inner.forecast_steps },
    );

    if (args.output) |output| {
        try writeSafetensors(allocator, io, output, &.{ "inputs", "outputs" }, &.{ series._values, quantiles_slice });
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

/// Reads the `targets` `(batch, variate, time)` and optional `past_covariates`
/// `(batch, covariate, time)` tensors of a safetensors file into `series`.
///
/// Each batch element becomes a group of target and past covariate rows.
/// Fails if the series do not fit in the remaining capacity.
fn readInput(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    path: []const u8,
    series: *session.HostTimeSeries,
) !void {
    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, path);
    defer registry.deinit();

    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{platform.replicated_mesh});
    defer store.deinit();

    const targets = try readSlice(allocator, io, &store, "targets") orelse return error.NotFound;
    defer targets.free(allocator);
    const past_covs = try readSlice(allocator, io, &store, "past_covariates");
    defer if (past_covs) |p| p.free(allocator);

    const n_batch: usize = @intCast(targets.shape.dim(.batch));
    const n_time: usize = @intCast(targets.shape.dim(.time));
    var n_rows: usize = @intCast(targets.shape.dim(.batch) * targets.shape.dim(.variate));
    if (past_covs) |p| {
        if (p.shape.dim(.batch) != targets.shape.dim(.batch) or p.shape.dim(.time) != targets.shape.dim(.time)) return error.ShapeMismatch;
        n_rows += @intCast(p.shape.dim(.batch) * p.shape.dim(.variate));
    }
    if (n_rows > series.rowsAvailables()) return error.NoCapacity;
    if (n_time > series.rowsMaxLen()) return error.SerieTooLarge;

    const target_values = targets.constItems(f32);
    const target_len = target_values.len / n_batch;
    const past_values: []const f32 = if (past_covs) |p| p.constItems(f32) else &.{};
    const past_len = past_values.len / n_batch;
    for (0..n_batch) |b| {
        try series.appendRowBatch(.{
            .target_rows = target_values[b * target_len ..][0..target_len],
            .past_cov_rows = past_values[b * past_len ..][0..past_len],
            .known_fut_cov_rows = &.{},
            .row_size = @intCast(n_time),
        });
    }
}

/// Reads the `(batch, variate, time)` tensor `key` of `store`, or null if absent.
fn readSlice(allocator: std.mem.Allocator, io: std.Io, store: *zml.io.TensorStore, key: []const u8) !?zml.Slice {
    const shape = store.getShape(key) orelse return null;
    const slice: zml.Slice = try .alloc(allocator, shape.withTags(.{ .batch, .variate, .time }));
    errdefer slice.free(allocator);

    var io_buffer: [8 * 1024]u8 = undefined;
    var reader = try store.getReader(key, io, &io_buffer);
    defer reader.deinit();
    _ = try reader.interface.readSliceAll(slice.data());
    return slice;
}

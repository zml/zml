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
    ragged_batch_size: ?u32 = null,
    forecast_steps: ?u32 = null,
    per_shot_horizon_patches: ?u32 = null,
    warmup: u32 = 0,
    repeat: u32 = 1,

    pub const help =
        \\Use timestral --model=<path> --input=<path> [options]
        \\
        \\ Run Timestral forecasting.
        \\
        \\ Options:
        \\   --model=<path>                  Path to the model repository.
        \\   --input=<path>                  Safetensors file with `targets` (batch, variate, time),
        \\                                   optional `past_covariates` (batch, covariate, time) and
        \\                                   optional `outputs` (batch, variate, time, quantile).
        \\   --output=<path>                 Safetensors file to write the `inputs` and `outputs`
        \\                                   tensors to.
        \\   --max-context=<n>               Maximum time steps per series (default: input time steps,
        \\                                   rounded up to patch_size).
        \\   --ragged-batch-size=<n>         Maximum number of series (rows) per call
        \\                                   (default: input rows).
        \\   --forecast-steps=<n>            Time steps to forecast, a multiple of
        \\                                   per_shot_horizon_patches * patch_size (default: `outputs` time steps).
        \\   --per-shot-horizon-patches=<n>  Patches predicted per forward pass, at most block_size
        \\                                   (default: block_size).
        \\   --warmup=<n>                    Untimed inference runs before the timed ones (default: 0).
        \\   --repeat=<n>                    Timed inference runs, reported as mean ± stddev
        \\                                   (default: 1).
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

    const input: Input = try .init(allocator, io, platform, args.input);
    defer input.deinit(allocator);

    const forecast_steps = args.forecast_steps orelse input.forecast_steps orelse return error.MissingForecastSteps;
    var forecaster: model.LoadedForecaster = try .init(
        allocator,
        io,
        model_dir,
        store.view(),
        forecast_steps,
        args.per_shot_horizon_patches,
        model.disableF64(platform),
    );
    defer forecaster.deinit(allocator);

    var buffers = try forecaster.loadBuffers(allocator, io, platform, &store);
    defer forecaster.unloadBuffers(&buffers, allocator);

    const config = forecaster.parsed_config.value;
    const max_context = args.max_context orelse defaultMaxContext(config, forecaster.inner.options, input.timeSteps());
    const ragged_batch_size = args.ragged_batch_size orelse input.rows();

    const ragged: model.RaggedInputs = .{
        .values = .fromShape(.init(.{ .row = ragged_batch_size, .time = max_context }, .f32)),
        .ragged = .{
            .roles = .fromShape(.init(.{ .row = ragged_batch_size }, .u8)),
            .groups = .fromShape(.init(.{ .row = ragged_batch_size }, .u32)),
        },
    };
    try model.LoadedForecaster.checkSizing(config, forecaster.inner.options, ragged);

    var series: session.HostTimeSeries = try .init(allocator, ragged);
    defer series.deinit(allocator);

    try input.fill(&series);

    if (args.repeat == 0) return error.InvalidRepeat;

    const compile_start: std.Io.Timestamp = .now(io, .awake);
    var executable = try platform.compile(allocator, io, forecaster.inner, .forward, .{ragged}, .{});
    defer executable.deinit();
    std.debug.print("Compilation took {f}\n", .{compile_start.untilNow(io, .awake)});

    var input_buffers = try series.toBuffers(io, platform);
    defer input_buffers.values.deinit();
    defer input_buffers.ragged.roles.deinit();
    defer input_buffers.ragged.groups.deinit();

    var exe_args = try executable.args(allocator);
    defer exe_args.deinit(allocator);

    var results = try executable.results(allocator);
    defer results.deinit(allocator);

    exe_args.set(.{ buffers, input_buffers });

    // Welford's online mean and variance of the timed runs, in nanoseconds.
    var mean: f64 = 0;
    var m2: f64 = 0;
    var quantiles_slice: zml.Slice = undefined;
    for (0..args.warmup + args.repeat) |i| {
        const start: std.Io.Timestamp = .now(io, .awake);
        executable.call(io, exe_args, &results, .{});
        var result = results.get(zml.Bufferized(zml.Tensor));
        defer result.deinit();
        const slice = try result.toSliceAlloc(allocator, io);
        const elapsed: f64 = @floatFromInt(start.untilNow(io, .awake).toNanoseconds());

        if (i + 1 < args.warmup + args.repeat) slice.free(allocator) else quantiles_slice = slice;
        if (i < args.warmup) continue;
        const n: f64 = @floatFromInt(i - args.warmup + 1);
        const delta = elapsed - mean;
        mean += delta / n;
        m2 += delta * (elapsed - mean);
    }
    defer quantiles_slice.free(allocator);

    const stddev = @sqrt(m2 / @as(f64, @floatFromInt(args.repeat)));
    std.debug.print(
        "Inference took {f} ± {d:.1}% over {d} runs (warmup: {d}, rows: {d}, context: {d}, horizon: {d})\n",
        .{
            std.Io.Duration.fromNanoseconds(@intFromFloat(mean)),
            100 * stddev / mean,
            args.repeat,
            args.warmup,
            ragged_batch_size,
            max_context,
            forecaster.inner.options.forecast_steps,
        },
    );

    if (args.output) |output| {
        try writeSafetensors(allocator, io, output, &.{ "inputs", "outputs" }, &.{ series._values, quantiles_slice });
    }
}

/// Context window sized so the sliding decoding never drops input steps.
///
/// Each shot drops the oldest `per_shot_horizon_patches * patch_size` steps and appends as many
/// forecast steps, so the window holds the input plus every shot's feedback but the last one.
/// It must be longer than one shot, and is capped at the trained `context_length`.
fn defaultMaxContext(config: model.Config, options: model.Forecaster.Options, time_steps: u32) u32 {
    const forecast_steps = options.forecast_steps;
    const block_steps = options.per_shot_horizon_patches * config.patch_size;
    const input = std.mem.alignForward(u32, time_steps, config.patch_size);
    const needed = @max(input + forecast_steps -| block_steps, block_steps + config.patch_size);
    return @min(needed, config.context_length);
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

/// The `targets` `(batch, variate, time)` and optional `past_covariates`
/// `(batch, covariate, time)` tensors of a safetensors input file, and the
/// time steps of its optional `outputs` `(batch, variate, time, quantile)` tensor.
///
/// Each batch element becomes a group of target and past covariate rows.
const Input = struct {
    targets: zml.Slice,
    past_covs: ?zml.Slice,
    /// Number of time steps to forecast, from `outputs` if present.
    forecast_steps: ?u32,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, path: []const u8) !Input {
        var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, path);
        defer registry.deinit();

        var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{platform.replicated_mesh});
        defer store.deinit();

        const forecast_steps: ?u32 = if (store.getShape("outputs")) |outputs|
            @intCast(outputs.withTags(.{ .batch, .variate, .time, .quantile }).dim(.time))
        else
            null;

        const targets = try readSlice(allocator, io, &store, "targets") orelse return error.NotFound;
        errdefer targets.free(allocator);
        const past_covs = try readSlice(allocator, io, &store, "past_covariates");
        errdefer if (past_covs) |p| p.free(allocator);

        if (past_covs) |p| {
            if (p.shape.dim(.batch) != targets.shape.dim(.batch) or p.shape.dim(.time) != targets.shape.dim(.time)) return error.ShapeMismatch;
        }
        return .{ .targets = targets, .past_covs = past_covs, .forecast_steps = forecast_steps };
    }

    pub fn deinit(self: Input, allocator: std.mem.Allocator) void {
        self.targets.free(allocator);
        if (self.past_covs) |p| p.free(allocator);
    }

    /// Number of rows (series) needed to hold the input.
    pub fn rows(self: Input) u32 {
        var n = self.targets.shape.dim(.batch) * self.targets.shape.dim(.variate);
        if (self.past_covs) |p| n += p.shape.dim(.batch) * p.shape.dim(.variate);
        return @intCast(n);
    }

    /// Number of time steps per row.
    pub fn timeSteps(self: Input) u32 {
        return @intCast(self.targets.shape.dim(.time));
    }

    /// Appends all the input rows to `series`.
    /// Fails if the series do not fit in the remaining capacity.
    pub fn fill(self: Input, series: *session.HostTimeSeries) !void {
        if (self.rows() > series.rowsAvailables()) return error.NoCapacity;
        if (self.timeSteps() > series.rowsMaxLen()) return error.SerieTooLarge;

        const n_batch: usize = @intCast(self.targets.shape.dim(.batch));
        const target_values = self.targets.constItems(f32);
        const target_len = target_values.len / n_batch;
        const past_values: []const f32 = if (self.past_covs) |p| p.constItems(f32) else &.{};
        const past_len = past_values.len / n_batch;
        for (0..n_batch) |b| {
            try series.appendRowBatch(.{
                .target_rows = target_values[b * target_len ..][0..target_len],
                .past_cov_rows = past_values[b * past_len ..][0..past_len],
                .known_fut_cov_rows = &.{},
                .row_size = self.timeSteps(),
            });
        }
    }
};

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

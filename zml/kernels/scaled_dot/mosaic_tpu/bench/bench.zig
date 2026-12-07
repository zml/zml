const std = @import("std");

const scaled_dot = @import("zml/kernels/scaled_dot/mosaic_tpu");
const zml = @import("zml");

const log = std.log.scoped(.scaled_dot_bench);

pub const std_options: std.Options = .{ .log_level = .info };

const Scheme = enum { fp8_block128, fp8_block32, mxfp8 };

const Args = struct {
    pub const help =
        \\Mosaic TPU W8A16 scaled_dot kernel benchmark.
        \\  --m=N                                    Batch / token rows (default: 16)
        \\  --k=N                                    Contracting dimension (default: 5120)
        \\  --n=N                                    Output dimension (default: 2048)
        \\  --scheme=fp8_block128|fp8_block32|mxfp8  Weight scale layout (default: fp8_block32)
        \\  --warmup=N                               Warmup calls (default: 10)
        \\  --iters=N                                Timed calls (default: 100)
        \\  --profile                                Save a Perfetto trace of five extra calls
        \\
    ;

    m: i64 = 16,
    k: i64 = 5120,
    n: i64 = 2048,
    scheme: Scheme = .fp8_block32,
    warmup: u32 = 10,
    iters: u32 = 100,
    profile: bool = false,
};

const Inputs = struct {
    lhs: zml.Tensor,
    rhs: zml.Tensor,
    rhs_scale: zml.Tensor,
};

const Model = struct {
    m: i64,
    n: i64,

    pub fn forward(self: Model, in: Inputs) zml.Tensor {
        return scaled_dot.call(
            in.lhs,
            in.rhs,
            null,
            in.rhs_scale,
            .init(.{ .m = self.m, .n = self.n }, .bf16),
            .{
                .lhs_batching = &.{},
                .rhs_batching = &.{},
                .lhs_contracting = &.{1},
                .rhs_contracting = &.{1},
            },
        );
    }
};

fn scaleShape(args: Args) zml.Shape {
    return switch (args.scheme) {
        .fp8_block128 => .init(.{ .n = @divCeil(args.n, 128), .k = @divCeil(args.k, 128) }, .f32),
        .fp8_block32 => .init(.{ .n = @divCeil(args.n, 32), .k = @divCeil(args.k, 32) }, .f8e8m0),
        .mxfp8 => .init(.{ .n = args.n, .k = @divCeil(args.k, 32) }, .f8e8m0),
    };
}

fn fillBuffer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    shape: zml.Shape,
    rng: std.Random,
) !zml.Buffer {
    const slice = try zml.Slice.alloc(allocator, shape);
    defer slice.free(allocator);
    switch (shape.dtype()) {
        .bf16 => for (slice.items(zml.floats.BFloat16)) |*v| {
            v.* = .fromF32(rng.floatNorm(f32) * 0.1);
        },
        .f8e4m3fn => for (slice.items(zml.floats.Float8E4M3FN)) |*v| {
            v.* = .fromF32(rng.floatNorm(f32) * 0.1);
        },
        .f32 => @memset(slice.items(f32), 1.0),
        .f8e8m0 => @memset(slice.items(u8), 0x7f),
        else => unreachable,
    }
    return zml.Buffer.fromSlice(io, platform, slice);
}

fn timeCall(runner: *zml.Exe.Runner, io: std.Io, inputs: zml.Bufferized(Inputs)) f64 {
    const start = std.Io.Clock.awake.now(io);
    var out: zml.Buffer = undefined;
    runner.run(io, .{inputs}, .{&out}, .{ .wait = true });
    const elapsed_ns = start.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds();
    out.deinit();
    return @as(f64, @floatFromInt(elapsed_ns)) / std.time.ns_per_us;
}

fn reportTimings(samples: []f64) void {
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const mid = samples.len / 2;
    const median = if (samples.len % 2 == 0) (samples[mid - 1] + samples[mid]) / 2 else samples[mid];
    const p95 = samples[(samples.len * 95 + 99) / 100 - 1];
    log.info("Host latency across {d} calls (dispatch + sync):\n  min:    {d:.3} us\n  median: {d:.3} us\n  p95:    {d:.3} us", .{
        samples.len, samples[0], median, p95,
    });
}

fn captureProfile(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    runner: *zml.Exe.Runner,
    inputs: zml.Bufferized(Inputs),
    directory: []const u8,
) !void {
    var profiler = try platform.profiler(allocator, io, .{
        .repository_path = directory,
        .session_id = "scaled_dot_bench",
        .python_tracer_level = 0,
        .advanced_configuration = &.{
            .{ .key = "tpu_trace_mode", .value = .{ .string = "TRACE_COMPUTE_AND_SYNC" } },
            .{ .key = "tpu_perf_counters", .value = .{ .boolean = false } },
        },
    });
    defer profiler.deinit();

    try profiler.start();
    for (0..5) |_| {
        var out: zml.Buffer = undefined;
        runner.run(io, .{inputs}, .{&out}, .{ .wait = true });
        out.deinit();
    }
    if (try profiler.stop()) |profile| {
        try std.Io.Dir.cwd().deleteFile(io, profile.protobuf_path);
        log.info("Perfetto trace: {s}", .{profile.perfetto_path});
    }
}

pub fn main(init: std.process.Init) !void {
    const args = zml.stdx.flags.parse(init.minimal.args, Args);
    if (args.m <= 0 or args.k <= 0 or args.n <= 0) zml.stdx.flags.fatal("--m, --k, and --n must be positive", .{});
    if (args.iters == 0) zml.stdx.flags.fatal("--iters must be positive", .{});

    const allocator = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    log.info("{s}, {d} devices | m={d} k={d} n={d} scheme={t}", .{
        platform.devices[0].kind(), platform.devices.len, args.m, args.k, args.n, args.scheme,
    });

    const tensors: Inputs = .{
        .lhs = .init(.{ .m = args.m, .k = args.k }, .bf16),
        .rhs = .init(.{ .n = args.n, .k = args.k }, .f8e4m3fn),
        .rhs_scale = .fromShape(scaleShape(args)),
    };

    const compile_start = std.Io.Clock.awake.now(io);
    const model: Model = .{ .m = args.m, .n = args.n };
    var exe = try platform.compile(allocator, io, model, .forward, .{tensors}, .{ .program_name = "scaled_dot_bench" });
    defer exe.deinit();
    log.info("Compiled in {f}", .{compile_start.untilNow(io, .awake)});

    var prng: std.Random.DefaultPrng = .init(0);
    const rng = prng.random();
    var inputs: zml.Bufferized(Inputs) = .{
        .lhs = try fillBuffer(allocator, io, platform, tensors.lhs.shape(), rng),
        .rhs = try fillBuffer(allocator, io, platform, tensors.rhs.shape(), rng),
        .rhs_scale = try fillBuffer(allocator, io, platform, tensors.rhs_scale.shape(), rng),
    };
    defer zml.Buffer.deinitAll(Inputs, &inputs);

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);

    for (0..args.warmup) |_| _ = timeCall(&runner, io, inputs);

    const samples = try allocator.alloc(f64, args.iters);
    defer allocator.free(samples);
    for (samples) |*s| s.* = timeCall(&runner, io, inputs);
    reportTimings(samples);

    if (args.profile) {
        const dir = init.environ_map.get("TEST_UNDECLARED_OUTPUTS_DIR") orelse ".";
        try captureProfile(allocator, io, platform, &runner, inputs, dir);
    }
}

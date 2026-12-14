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

    batch: i64 = 1,
    m: i64 = 16,
    k: i64 = 5120,
    n: i64 = 2048,
    scheme: Scheme = .fp8_block32,
    warmup: u32 = 10,
    iters: u32 = 100,
    profile: bool = false,
    k_major: bool = false,
    verify: bool = false,
};

const Inputs = struct {
    lhs: zml.Tensor,
    rhs: zml.Tensor,
    rhs_scale: zml.Tensor,
};

const VerifyOutputs = struct {
    actual: zml.Tensor,
    expected: zml.Tensor,
};

const Model = struct {
    batch: i64 = 1,
    m: i64,
    n: i64,
    k_major: bool = false,

    pub fn forward(self: Model, in: Inputs) zml.Tensor {
        const batched = self.batch > 1;
        return scaled_dot.call(
            in.lhs,
            in.rhs,
            null,
            in.rhs_scale,
            if (batched) .init(.{ .g = self.batch, .m = self.m, .n = self.n }, .bf16) else .init(.{ .m = self.m, .n = self.n }, .bf16),
            .{
                .lhs_batching = if (batched) &.{0} else &.{},
                .rhs_batching = if (batched) &.{0} else &.{},
                .lhs_contracting = if (batched) &.{2} else &.{1},
                .rhs_contracting = if (batched) (if (self.k_major) &.{1} else &.{2}) else (if (self.k_major) &.{0} else &.{1}),
            },
        );
    }

    pub fn forwardVerify(self: Model, in: Inputs) VerifyOutputs {
        const actual = self.forward(in);
        const raw_scales = if (in.rhs_scale.dtype() == .u8) in.rhs_scale.bitCast(.f8e8m0) else in.rhs_scale;
        const scales_f32 = raw_scales.convert(.f32);
        var expanded = scales_f32;
        const start_ax: usize = if (self.batch > 1) 1 else 0;
        for (start_ax..in.rhs.rank()) |axis| {
            const factor = @divExact(in.rhs.dim(axis), scales_f32.dim(axis));
            const sh = expanded.shape().insert(axis + 1, .{factor});
            const axes = zml.Shape.range(sh.rank(), .i64).remove(axis + 1);
            expanded = expanded.broadcast(sh, axes.dims()).reshape(expanded.shape().setDim(axis, in.rhs.dim(axis)));
        }
        const rhs_f32 = in.rhs.convert(.f32).mul(expanded);
        const expected = in.lhs.convert(.f32).dot(rhs_f32, .k).convert(.bf16);
        return .{ .actual = actual, .expected = expected };
    }
};

fn scaleShape(args: Args) zml.Shape {
    const s2 = switch (args.scheme) {
        .fp8_block128 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 128), .n = @divCeil(args.n, 128) }, .f32)
        else
            zml.Shape.init(.{ .n = @divCeil(args.n, 128), .k = @divCeil(args.k, 128) }, .f32),
        .fp8_block32 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 32), .n = @divCeil(args.n, 32) }, .u8)
        else
            zml.Shape.init(.{ .n = @divCeil(args.n, 32), .k = @divCeil(args.k, 32) }, .f8e8m0),
        .mxfp8 => zml.Shape.init(.{ .n = args.n, .k = @divCeil(args.k, 32) }, .f8e8m0),
    };
    return if (args.batch > 1) s2.insert(0, .{ .g = args.batch }) else s2;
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
        .f32 => for (slice.items(f32)) |*v| {
            v.* = @as(f32, @floatFromInt(1 + rng.intRangeAtMost(u8, 0, 6))) / 4.0;
        },
        .f8e8m0, .u8 => for (slice.items(u8)) |*v| {
            v.* = 0x7c + rng.intRangeAtMost(u8, 0, 6);
        },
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
        .lhs = if (args.batch > 1) .init(.{ .g = args.batch, .m = args.m, .k = args.k }, .bf16) else .init(.{ .m = args.m, .k = args.k }, .bf16),
        .rhs = if (args.batch > 1)
            (if (args.k_major) .init(.{ .g = args.batch, .k = args.k, .n = args.n }, .f8e4m3fn) else .init(.{ .g = args.batch, .n = args.n, .k = args.k }, .f8e4m3fn))
        else
            (if (args.k_major) .init(.{ .k = args.k, .n = args.n }, .f8e4m3fn) else .init(.{ .n = args.n, .k = args.k }, .f8e4m3fn)),
        .rhs_scale = .fromShape(scaleShape(args)),
    };

    const model: Model = .{ .batch = args.batch, .m = args.m, .n = args.n, .k_major = args.k_major };

    var prng: std.Random.DefaultPrng = .init(0);
    const rng = prng.random();
    var inputs: zml.Bufferized(Inputs) = .{
        .lhs = try fillBuffer(allocator, io, platform, tensors.lhs.shape(), rng),
        .rhs = try fillBuffer(allocator, io, platform, tensors.rhs.shape(), rng),
        .rhs_scale = try fillBuffer(allocator, io, platform, tensors.rhs_scale.shape(), rng),
    };
    defer zml.Buffer.deinitAll(Inputs, &inputs);

    if (args.verify) {
        var verify_exe = try platform.compile(allocator, io, model, .forwardVerify, .{tensors}, .{ .program_name = "scaled_dot_verify" });
        defer verify_exe.deinit();
        var verify_runner = try verify_exe.runner(allocator);
        defer verify_runner.deinit(allocator);
        var out: zml.Bufferized(VerifyOutputs) = undefined;
        verify_runner.run(io, .{inputs}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(VerifyOutputs, &out);
        var act_s = try out.actual.toSliceAlloc(allocator, io);
        defer act_s.free(allocator);
        var exp_s = try out.expected.toSliceAlloc(allocator, io);
        defer exp_s.free(allocator);
        const act = act_s.items(zml.floats.BFloat16);
        const exp = exp_s.items(zml.floats.BFloat16);
        var max_abs: f32 = 0;
        var sum_sq: f64 = 0;
        var sum_ref_sq: f64 = 0;
        var nans: usize = 0;
        for (act, exp) |a_bf, e_bf| {
            const a = a_bf.toF32();
            const e = e_bf.toF32();
            if (std.math.isNan(a) or std.math.isInf(a)) nans += 1;
            const d = @abs(a - e);
            if (d > max_abs) max_abs = d;
            sum_sq += @as(f64, d) * @as(f64, d);
            sum_ref_sq += @as(f64, e) * @as(f64, e);
        }
        const rel_l2 = @sqrt(sum_sq / @max(sum_ref_sq, 1e-12));
        log.info("VERIFY m={d} k={d} n={d} k_major={} nans={d} max_abs={d:.5} rel_l2={d:.6}", .{
            args.m, args.k, args.n, args.k_major, nans, max_abs, rel_l2,
        });
        if (nans > 0 or rel_l2 > 0.02) return error.VerificationFailed;
        return;
    }

    const compile_start = std.Io.Clock.awake.now(io);
    var exe = try platform.compile(allocator, io, model, .forward, .{tensors}, .{ .program_name = "scaled_dot_bench" });
    defer exe.deinit();
    log.info("Compiled in {f}", .{compile_start.untilNow(io, .awake)});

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

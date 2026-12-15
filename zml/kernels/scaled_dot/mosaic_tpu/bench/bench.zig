const std = @import("std");

const scaled_dot = @import("zml/kernels/scaled_dot/mosaic_tpu");
const zml = @import("zml");

const log = std.log.scoped(.scaled_dot_bench);

pub const std_options: std.Options = .{ .log_level = .info };

const Scheme = enum { fp8_block128, fp8_block32, mxfp8, mxfp4, nvfp4, fp8_per_channel, fp8_per_tensor, int8_per_channel, int4_block32, uint4_block32, int4_block128 };
const PostScaleMode = enum { none, scalar, channel };

const Args = struct {
    pub const help =
        \\Mosaic TPU quantized scaled_dot kernel benchmark.
        \\  --m=N                                    Batch / token rows (default: 16)
        \\  --k=N                                    Contracting dimension (default: 5120)
        \\  --n=N                                    Output dimension (default: 2048)
        \\  --scheme=fp8_block128|fp8_block32|mxfp8|mxfp4|nvfp4|fp8_per_channel|fp8_per_tensor
        \\  --a8w8                                   Use pre-quantized f8e4m3fn LHS (native FP8 MXU for per_channel/per_tensor)
        \\  --lhs-row-scale                          With --a8w8, use per-row [M, 1] f32 lhs_scale instead of scalar
        \\  --post-scale=none|scalar|channel         Optional FP32 epilogue post_scale
        \\  --k-major                                Pass K-major weights [K(/2), N]
        \\  --verify                                 Verify numerical accuracy against F32 reference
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
    a8w8: bool = false,
    lhs_row_scale: bool = false,
    post_scale: PostScaleMode = .none,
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
    lhs_scale: ?zml.Tensor = null,
    post_scale: ?zml.Tensor = null,
};

const VerifyOutputs = struct {
    actual: zml.Tensor,
    expected: zml.Tensor,
};

const Model = struct {
    batch: i64 = 1,
    m: i64,
    n: i64,
    k: i64,
    scheme: Scheme,
    k_major: bool = false,

    pub fn forward(self: Model, in: Inputs) zml.Tensor {
        const batched = self.batch > 1;
        const call_opts: scaled_dot.CallOpts = switch (self.scheme) {
            .int8_per_channel => .{
                .spec = .{
                    .weight_encoding = .i8,
                    .weight_packing = .unpacked,
                    .scale_dtype = .f32,
                    .granularity = .per_channel,
                    .rhs_k_major = self.k_major,
                    .scale_k_major = self.k_major,
                    .has_post_scale = in.post_scale != null,
                },
                .post_scale = in.post_scale,
            },
            .int4_block32, .uint4_block32, .int4_block128 => .{
                .spec = .{
                    .weight_encoding = if (self.scheme == .uint4_block32) .u4 else .i4,
                    .weight_packing = .packed_2x4_k,
                    .scale_dtype = .f32,
                    .granularity = .{ .block = .{ .block_k = if (self.scheme == .int4_block128) 128 else 32, .block_n = 1 } },
                    .rhs_k_major = self.k_major,
                    .scale_k_major = self.k_major,
                    .has_post_scale = in.post_scale != null,
                },
                .post_scale = in.post_scale,
            },
            else => .{
                .scheme = switch (self.scheme) {
                    .fp8_block128 => .fp8_block128,
                    .fp8_block32 => .fp8_block32,
                    .mxfp8 => .mxfp8,
                    .mxfp4 => .mxfp4,
                    .nvfp4 => .nvfp4,
                    .fp8_per_channel => .fp8_per_channel,
                    .fp8_per_tensor => .fp8_per_tensor,
                    else => unreachable,
                },
                .post_scale = in.post_scale,
            },
        };
        return scaled_dot.call(
            in.lhs,
            in.rhs,
            in.lhs_scale,
            in.rhs_scale,
            if (batched) .init(.{ .g = self.batch, .m = self.m, .n = self.n }, .bf16) else .init(.{ .m = self.m, .n = self.n }, .bf16),
            .{
                .lhs_batching = if (batched) &.{0} else &.{},
                .rhs_batching = if (batched) &.{0} else &.{},
                .lhs_contracting = if (batched) &.{2} else &.{1},
                .rhs_contracting = if (batched) (if (self.k_major) &.{1} else &.{2}) else (if (self.k_major) &.{0} else &.{1}),
            },
            call_opts,
        );
    }

    pub fn forwardVerify(self: Model, in: Inputs) VerifyOutputs {
        const actual = self.forward(in);
        const batched = self.batch > 1;
        const is_4bit = self.scheme == .mxfp4 or self.scheme == .nvfp4 or self.scheme == .int4_block32 or self.scheme == .uint4_block32 or self.scheme == .int4_block128;
        const rhs_unpacked: zml.Tensor = if (is_4bit) blk: {
            const nibble_dt: zml.DataType = switch (self.scheme) {
                .mxfp4, .nvfp4 => .f4e2m1,
                .int4_block32, .int4_block128 => .i4,
                .uint4_block32 => .u4,
                else => unreachable,
            };
            if (self.k_major) {
                const nm = if (batched) in.rhs.transpose(.{ 0, 2, 1 }) else in.rhs.transpose(.{ 1, 0 });
                const up = nm.bitCast(nibble_dt).merge(.{ .k = .{ .k, .bitcast } });
                break :blk if (batched) up.transpose(.{ 0, 2, 1 }) else up.transpose(.{ 1, 0 });
            }
            break :blk in.rhs.bitCast(nibble_dt).merge(.{ .k = .{ .k, .bitcast } });
        } else in.rhs;

        const raw_scales = if (in.rhs_scale.dtype() == .u8) in.rhs_scale.bitCast(.f8e8m0) else in.rhs_scale;
        const scales_f32 = raw_scales.convert(.f32);
        var expanded = scales_f32;
        if (scales_f32.shape().count() == 1) {
            expanded = scales_f32.asScalar().broad(rhs_unpacked.shape().withDtype(.f32));
        } else {
            const start_ax: usize = if (batched) 1 else 0;
            for (start_ax..rhs_unpacked.rank()) |axis| {
                const factor = @divExact(rhs_unpacked.dim(axis), scales_f32.dim(axis));
                const sh = expanded.shape().insert(axis + 1, .{factor});
                const axes = zml.Shape.range(sh.rank(), .i64).remove(axis + 1);
                expanded = expanded.broadcast(sh, axes.dims()).reshape(expanded.shape().setDim(axis, rhs_unpacked.dim(axis)));
            }
        }
        const rhs_f32 = rhs_unpacked.convert(.f32).mul(expanded);
        var lhs_f32 = in.lhs.convert(.f32);
        if (in.lhs_scale) |ls| {
            const ls_f32 = ls.convert(.f32);
            if (ls_f32.shape().count() == 1) {
                lhs_f32 = lhs_f32.mul(ls_f32.asScalar().broad(lhs_f32.shape()));
            } else {
                lhs_f32 = lhs_f32.mul(ls_f32.broad(lhs_f32.shape()));
            }
        }
        var expected = lhs_f32.dot(rhs_f32, .k);
        if (in.post_scale) |ps| {
            const ps_f32 = ps.convert(.f32);
            if (ps_f32.shape().count() == 1) {
                expected = expected.mul(ps_f32.asScalar().broad(expected.shape()));
            } else {
                expected = expected.mul(ps_f32.broad(expected.shape()));
            }
        }
        return .{ .actual = actual, .expected = expected.convert(.bf16) };
    }
};

fn rhsShape(args: Args) zml.Shape {
    const is_4bit = args.scheme == .mxfp4 or args.scheme == .nvfp4 or args.scheme == .int4_block32 or args.scheme == .uint4_block32 or args.scheme == .int4_block128;
    const k_dim = if (is_4bit) @divExact(args.k, 2) else args.k;
    const dt: zml.DataType = if (is_4bit) .u8 else if (args.scheme == .int8_per_channel) .i8 else .f8e4m3fn;
    const s2 = if (args.k_major)
        zml.Shape.init(.{ .k = k_dim, .n = args.n }, dt)
    else
        zml.Shape.init(.{ .n = args.n, .k = k_dim }, dt);
    return if (args.batch > 1) s2.insert(0, .{ .g = args.batch }) else s2;
}

fn scaleShape(args: Args) zml.Shape {
    if (args.scheme == .fp8_per_tensor) {
        return zml.Shape.init(.{ .n = 1, .k = 1 }, .f32);
    }
    const s2 = switch (args.scheme) {
        .fp8_block128 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 128), .n = @divCeil(args.n, 128) }, .f32)
        else
            zml.Shape.init(.{ .n = @divCeil(args.n, 128), .k = @divCeil(args.k, 128) }, .f32),
        .fp8_block32 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 32), .n = @divCeil(args.n, 32) }, .u8)
        else
            zml.Shape.init(.{ .n = @divCeil(args.n, 32), .k = @divCeil(args.k, 32) }, .f8e8m0),
        .mxfp8, .mxfp4 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 32), .n = args.n }, .f8e8m0)
        else
            zml.Shape.init(.{ .n = args.n, .k = @divCeil(args.k, 32) }, .f8e8m0),
        .nvfp4 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 16), .n = args.n }, .f8e4m3fn)
        else
            zml.Shape.init(.{ .n = args.n, .k = @divCeil(args.k, 16) }, .f8e4m3fn),
        .int4_block32, .uint4_block32 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 32), .n = args.n }, .f32)
        else
            zml.Shape.init(.{ .n = args.n, .k = @divCeil(args.k, 32) }, .f32),
        .int4_block128 => if (args.k_major)
            zml.Shape.init(.{ .k = @divCeil(args.k, 128), .n = args.n }, .f32)
        else
            zml.Shape.init(.{ .n = args.n, .k = @divCeil(args.k, 128) }, .f32),
        .fp8_per_channel, .int8_per_channel => if (args.k_major)
            zml.Shape.init(.{ .k = 1, .n = args.n }, .f32)
        else
            zml.Shape.init(.{ .n = args.n, .k = 1 }, .f32),
        .fp8_per_tensor => unreachable,
    };
    return if (args.batch > 1) s2.insert(0, .{ .g = args.batch }) else s2;
}

fn fillBuffer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    shape: zml.Shape,
    rng: std.Random,
    is_fp4_weights: bool,
    is_f8_scales: bool,
) !zml.Buffer {
    const slice = try zml.Slice.alloc(allocator, shape);
    defer slice.free(allocator);
    switch (shape.dtype()) {
        .bf16 => for (slice.items(zml.floats.BFloat16)) |*v| {
            v.* = .fromF32(rng.floatNorm(f32) * 0.1);
        },
        .f8e4m3fn => for (slice.items(zml.floats.Float8E4M3FN)) |*v| {
            const val: f32 = if (is_f8_scales)
                @as(f32, @floatFromInt(1 + rng.intRangeAtMost(u8, 0, 6))) / 4.0
            else
                rng.floatNorm(f32) * 0.5;
            v.* = .fromF32(val);
        },
        .f32 => for (slice.items(f32)) |*v| {
            v.* = @as(f32, @floatFromInt(1 + rng.intRangeAtMost(u8, 0, 6))) / 4.0;
        },
        .i8 => for (slice.items(i8)) |*v| {
            v.* = rng.intRangeAtMost(i8, -32, 32);
        },
        .f8e8m0, .u8 => for (slice.items(u8)) |*v| {
            if (is_fp4_weights) {
                // Random packed pairs of valid 4-bit E2M1 nibbles (0x0..0xf).
                v.* = rng.int(u8);
            } else {
                v.* = 0x7c + rng.intRangeAtMost(u8, 0, 6);
            }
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

    log.info("{s}, {d} devices | m={d} k={d} n={d} scheme={t} a8w8={} lhs_row={} post_scale={t} k_major={}", .{
        platform.devices[0].kind(), platform.devices.len, args.m, args.k, args.n, args.scheme, args.a8w8, args.lhs_row_scale, args.post_scale, args.k_major,
    });

    const lhs_dt: zml.DataType = if (args.a8w8) .f8e4m3fn else .bf16;
    const is_4bit = args.scheme == .mxfp4 or args.scheme == .nvfp4 or args.scheme == .int4_block32 or args.scheme == .uint4_block32 or args.scheme == .int4_block128;
    const lhs_scale_tensor: ?zml.Tensor = if (args.a8w8) blk: {
        if (args.lhs_row_scale) {
            break :blk if (args.batch > 1) .init(.{ .g = args.batch, .m = args.m, .k = 1 }, .f32) else .init(.{ .m = args.m, .k = 1 }, .f32);
        }
        break :blk .init(.{1}, .f32);
    } else null;
    const post_scale_tensor: ?zml.Tensor = switch (args.post_scale) {
        .none => null,
        .scalar => .init(.{1}, .f32),
        .channel => .init(.{ .n = args.n }, .f32),
    };
    const tensors: Inputs = .{
        .lhs = if (args.batch > 1) .init(.{ .g = args.batch, .m = args.m, .k = args.k }, lhs_dt) else .init(.{ .m = args.m, .k = args.k }, lhs_dt),
        .rhs = .fromShape(rhsShape(args)),
        .rhs_scale = .fromShape(scaleShape(args)),
        .lhs_scale = lhs_scale_tensor,
        .post_scale = post_scale_tensor,
    };

    const model: Model = .{ .batch = args.batch, .m = args.m, .n = args.n, .k = args.k, .scheme = args.scheme, .k_major = args.k_major };

    var prng: std.Random.DefaultPrng = .init(0);
    const rng = prng.random();
    var inputs: zml.Bufferized(Inputs) = .{
        .lhs = try fillBuffer(allocator, io, platform, tensors.lhs.shape(), rng, false, false),
        .rhs = try fillBuffer(allocator, io, platform, tensors.rhs.shape(), rng, is_4bit, false),
        .rhs_scale = try fillBuffer(allocator, io, platform, tensors.rhs_scale.shape(), rng, false, args.scheme == .nvfp4),
        .lhs_scale = if (tensors.lhs_scale) |ls| try fillBuffer(allocator, io, platform, ls.shape(), rng, false, false) else null,
        .post_scale = if (tensors.post_scale) |ps| try fillBuffer(allocator, io, platform, ps.shape(), rng, false, false) else null,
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

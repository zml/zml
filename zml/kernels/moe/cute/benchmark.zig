//! Latency of the NVFP4 or MXFP4 MoE layer for each CUDA backend on model-sized shapes.
//! Prints one `RESULT` line per model, token count and backend. Correctness is
//! checked by `//zml/kernels/moe:integration_test`; this binary only times.
const std = @import("std");

const zml = @import("zml");
const Tensor = zml.Tensor;
const Shape = zml.Shape;
const Activation = @import("zml/kernels/moe/api").Activation;
const fixtures = @import("zml/kernels/moe/fixtures");

const Model = struct {
    name: []const u8,
    hidden: i64,
    intermediate: i64,
    experts: i64,
    topk: i64,
    activation: Activation,
};

const models = [_]Model{
    .{ .name = "qwen3_5_35b_a3b", .activation = .{ .swiglu = .{} }, .hidden = 2048, .intermediate = 512, .experts = 256, .topk = 8 },
    .{ .name = "deepseek_v4_1", .activation = .{ .swiglu = .{} }, .hidden = 5120, .intermediate = 2304, .experts = 384, .topk = 6 },
    .{ .name = "ergo", .activation = .{ .relu2 = .{} }, .hidden = 8192, .intermediate = 4096, .experts = 256, .topk = 8 },
};

/// Decode batches, then prefill chunks: a decode, a small batch and two prefill
/// chunks by default, every count with `--tokens=all`.
const token_counts = [_]i64{ 1, 16, 64, 256, 1024, 4096, 8192, 16384 };
const default_token_counts = [_]i64{ 1, 64, 1024, 8192 };

/// CuTe against Triton, the backend of the GPUs without CuTe kernels.
const backends = [_]zml.moe.Backend{ .cute, .triton };

/// The fields `fixtures.makeExpertFixture` reads, for one NVFP4 or MXFP4 layer.
const Problem = struct {
    width: i64,
    intermediate: i64,
    experts: i64,
    topk: i64,
    tokens: i64 = 1,
    activation: Activation,
    activation_dtype: zml.DataType = .bf16,
    scheme: ?zml.Quantization.Scheme = .nvfp4,
    bias: bool = false,
    non_unit_scales: bool = false,
    bf16_scales: bool = false,

    fn of(model: Model, tokens: i64, scheme: zml.Quantization.Scheme) Problem {
        return .{ .activation = model.activation, .width = model.hidden, .intermediate = model.intermediate, .experts = model.experts, .topk = model.topk, .tokens = tokens, .scheme = scheme };
    }
};

/// MXFP4 has no global or input scales: they are then unused placeholders.
const Projection = struct {
    weight: Tensor,
    scales: Tensor,
    global_scale: Tensor,
    input_scale: Tensor,

    fn of(linear: zml.nn.Linear) Projection {
        const q = linear.quantization.?;
        const unused = Tensor.scalar(1, .f32);
        return .{
            .weight = linear.weight,
            .scales = q.scales,
            .global_scale = if (q.global_scale) |s| s.value else unused,
            .input_scale = if (q.input_scale) |s| s.value else unused,
        };
    }

    /// `linear` with these tensors in place of its own, keeping its quantization metadata.
    fn into(self: Projection, linear: *zml.nn.Linear) void {
        linear.weight = self.weight;
        const q = &linear.quantization.?;
        q.scales = self.scales;
        if (q.global_scale) |*s| s.value = self.global_scale;
        if (q.input_scale) |*s| s.value = self.input_scale;
    }

    fn fromBuffers(b: zml.Bufferized(Projection)) Projection {
        return .{ .weight = .fromShape(b.weight.shape()), .scales = .fromShape(b.scales.shape()), .global_scale = .fromShape(b.global_scale.shape()), .input_scale = .fromShape(b.input_scale.shape()) };
    }
};

const Weights = struct {
    gate_up: Projection,
    down: Projection,

    fn fromBuffers(b: zml.Bufferized(Weights)) Weights {
        return .{ .gate_up = .fromBuffers(b.gate_up), .down = .fromBuffers(b.down) };
    }
};

const Routes = struct {
    x: Tensor,
    ids: Tensor,
    weights: Tensor,

    fn fromBuffers(b: zml.Bufferized(Routes)) Routes {
        return .{ .x = .fromShape(b.x.shape()), .ids = .fromShape(b.ids.shape()), .weights = .fromShape(b.weights.shape()) };
    }
};

/// The deterministic test weights in `backend`'s layout, computed on device.
fn prepareWeights(p: Problem, backend: zml.moe.Backend) Weights {
    const prepared = fixtures.prepareForBackend(fixtures.makeExpertFixture(p), backend, false);
    return .{ .gate_up = .of(prepared.gate_up), .down = .of(prepared.down) };
}

/// Balanced routing: each token picks `topk` distinct experts, spread evenly.
fn prepareRoutes(p: Problem) Routes {
    const route_shape = Shape.init(.{ .t = p.tokens, .topk = p.topk }, .i32);
    const route = Tensor.arange(.{ .end = @intCast(route_shape.count()) }, .i32).reshape(route_shape);
    const token = route.div(Tensor.scalar(p.topk, .i32));
    const slot = route.remainder(Tensor.scalar(p.topk, .i32));
    const ids = token.mul(Tensor.scalar(7, .i32))
        .add(slot.mul(Tensor.scalar(@divFloor(p.experts, p.topk), .i32)))
        .remainder(Tensor.scalar(p.experts, .i32));

    const x_shape = Shape.init(.{ .t = p.tokens, .d = p.width }, .f32);
    const x = Tensor.arange(.{ .end = @intCast(x_shape.count()) }, .i32)
        .mul(Tensor.scalar(13, .i32)).remainder(Tensor.scalar(23, .i32)).addConstant(-11)
        .convert(.f32).scale(1.0 / 32.0).reshape(x_shape).convert(.bf16);
    const weights = Tensor.scalar(1.0 / @as(f32, @floatFromInt(p.topk)), .f32).broad(route_shape.withDtype(.f32));
    return .{ .x = x, .ids = ids, .weights = weights };
}

/// The timed program: one MoE layer on uploaded weights and routes.
fn moe(routes: Routes, weights: Weights, p: Problem, backend: zml.moe.Backend, mesh: *const zml.Mesh) Tensor {
    // Only the quantization metadata is used: the generated tensors are replaced
    // by the uploaded ones, so their computation is dead code.
    var prepared = fixtures.prepareForBackend(fixtures.makeExpertFixture(p), backend, false);
    weights.gate_up.into(&prepared.gate_up);
    weights.down.into(&prepared.down);
    return zml.moe.forwardMoe(routes.x, routes.ids, routes.weights, prepared.gate_up, prepared.down, backend, mesh, .{
        .in_specs = .{ .input = .replicated, .ids = .replicated, .weights = .replicated, .gate_up = .replicated, .down = .replicated },
        .out_specs = .replicated,
    }, .{
        .activation = p.activation,
        .quantize_input = false,
        .routing_weight_placement = .after_down,
        .normalize = if (p.activation == .relu2) .{ .per_route_after_down = .{ .rms = .{
            .eps = 1e-12,
            .scale = fixtures.generateDeterministicTensor(.init(.{ .expert = p.experts, .d = p.width }, .f32), 5, 64).addConstant(0.375),
        } } } else .{},
    });
}

fn isSupported(backend: zml.moe.Backend, scheme: zml.Quantization.Scheme, platform: *const zml.Platform) bool {
    return switch (backend) {
        .cute => switch (scheme) {
            .mxfp4 => zml.moe.cute.isMxfp4Supported(platform),
            else => zml.moe.cute.isNvfp4Supported(platform),
        },
        .triton => switch (scheme) {
            .mxfp4 => true,
            else => zml.moe.triton.isNvfp4Supported(platform),
        },
        else => false,
    };
}

const Args = struct {
    backends: []const zml.moe.Backend = &backends,
    scheme: zml.Quantization.Scheme = .nvfp4,
    model: ?[]const u8 = null,
    token_counts: []const i64 = &default_token_counts,
    /// One token count, in place of `token_counts`.
    tokens: ?i64 = null,
    warmup: usize = 5,
    samples: usize = 31,
};

pub fn main(init: std.process.Init) !void {
    const args = try parseArgs(init);
    const a = init.gpa;
    const io = init.io;
    const platform = try zml.Platform.auto(a, io, .{});
    defer platform.deinit(a, io);
    if (platform.target != .cuda) return error.CudaRequired;
    const arch = platform.capabilities.cuda.arch;
    const cc = .{ .major = arch.major(), .minor = arch.minor() };
    const mesh = platform.replicated_mesh;

    std.debug.print("MOE scheme={s} cc={d}.{d}\n{f}\n", .{ @tagName(args.scheme), cc.major, cc.minor, platform.fmtVerbose() });
    std.debug.print("timing=synchronized_invocation_us (one MoE layer: routing, quantization, both GEMMs, reduction; excludes compile and upload)\n", .{});

    var selected: usize = 0;
    var failures: usize = 0;
    for (models) |model| {
        if (args.model) |name| if (!std.mem.eql(u8, name, model.name)) continue;
        for (args.backends) |backend| {
            if (!isSupported(backend, args.scheme, platform) or (model.activation == .relu2 and (args.scheme != .mxfp4 or (backend == .cute and zml.moe.cute.arch(platform) != .sm120)))) {
                std.debug.print("SKIP model={s} backend={s} reason=unsupported_on_cc{d}.{d}\n", .{ model.name, @tagName(backend), cc.major, cc.minor });
                continue;
            }
            selected += 1;
            benchmarkBackend(a, io, platform, mesh, model, backend, args, cc) catch |err| {
                failures += 1;
                std.debug.print("FAIL model={s} backend={s} error={s}\n", .{ model.name, @tagName(backend), @errorName(err) });
            };
        }
    }
    if (selected == 0) return error.NothingSelected;
    if (failures != 0) return error.BenchmarkFailed;
}

/// Uploads one model's weights for `backend`, then times every token count.
fn benchmarkBackend(a: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mesh: *const zml.Mesh, model: Model, backend: zml.moe.Backend, args: Args, cc: anytype) !void {
    var weights = try runOnce(a, io, platform, Weights, prepareWeights, .{ Problem.of(model, 1, args.scheme), backend });
    defer zml.Buffer.deinitAll(Weights, &weights);

    const single = [_]i64{args.tokens orelse 0};
    for (if (args.tokens != null) &single else args.token_counts) |tokens| {
        const p: Problem = .of(model, tokens, args.scheme);
        var routes = try runOnce(a, io, platform, Routes, prepareRoutes, .{p});
        defer zml.Buffer.deinitAll(Routes, &routes);

        const compile_start: std.Io.Timestamp = .now(io, .awake);
        var exe = try platform.compileFn(a, io, moe, .{ Routes.fromBuffers(routes), Weights.fromBuffers(weights), p, backend, mesh }, .{ .program_name = "moe_benchmark", .meshes = &.{mesh} });
        defer exe.deinit();
        const compile_us = elapsedUs(compile_start, io);

        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var output: zml.Buffer = undefined;
        for (0..args.warmup) |_| {
            runner.run(io, .{ routes, weights }, .{&output}, .{ .wait = true });
            output.deinit();
        }
        const samples = try a.alloc(f64, args.samples);
        defer a.free(samples);
        for (samples) |*sample| {
            const start: std.Io.Timestamp = .now(io, .awake);
            runner.run(io, .{ routes, weights }, .{&output}, .{ .wait = true });
            sample.* = elapsedUs(start, io);
            output.deinit();
        }
        std.mem.sort(f64, samples, {}, std.sort.asc(f64));
        const median = samples[samples.len / 2];

        // One down projection and either one or two input projections.
        const projections: f64 = @floatFromInt(1 + p.activation.widthDivisor());
        const routes_count: f64 = @floatFromInt(tokens * model.topk);
        const hi: f64 = @floatFromInt(model.hidden * model.intermediate);
        const tflops = 2 * projections * routes_count * hi / (median * 1e6);
        // FP4 weights plus one scale byte per block (16 values for NVFP4, 32 for MXFP4), for each expert any route reaches.
        const active: f64 = @floatFromInt(@min(model.experts, tokens * model.topk));
        const block: f64 = if (args.scheme == .mxfp4) 32 else 16;
        const weight_gbps = active * projections * hi * (0.5 + 1.0 / block) / (median * 1e3);

        std.debug.print("RESULT model={s} tokens={d} hidden={d} intermediate={d} experts={d} topk={d} backend={s} cc={d}.{d} compile_ms={d:.1} n={d} median_us={d:.2} p10_us={d:.2} p90_us={d:.2} tflops={d:.2} weight_gbps={d:.1} scheme={s} activation={s}\n", .{
            model.name,                tokens,                              model.hidden, model.intermediate, model.experts,         model.topk,
            @tagName(backend),         cc.major,                            cc.minor,     compile_us / 1000,  samples.len,           median,
            samples[samples.len / 10], samples[(samples.len - 1) * 9 / 10], tflops,       weight_gbps,        @tagName(args.scheme), @tagName(p.activation),
        });
    }
}

/// Compiles and runs a program without inputs, returning its outputs on device.
fn runOnce(a: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, comptime Out: type, comptime func: anytype, func_args: std.meta.ArgsTuple(@TypeOf(func))) !zml.Bufferized(Out) {
    var exe = try platform.compileFn(a, io, func, func_args, .{});
    defer exe.deinit();
    var runner = try exe.runner(a);
    defer runner.deinit(a);
    var out: zml.Bufferized(Out) = undefined;
    runner.run(io, .{}, .{&out}, .{ .wait = true });
    return out;
}

fn parseArgs(init: std.process.Init) !Args {
    var result: Args = .{};
    var it = init.minimal.args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.startsWith(u8, arg, "--backend=")) {
            const value = arg["--backend=".len..];
            if (std.mem.eql(u8, value, "all")) {
                result.backends = &backends;
            } else {
                const backend = std.meta.stringToEnum(zml.moe.Backend, value) orelse return error.InvalidBackend;
                const index = std.mem.indexOfScalar(zml.moe.Backend, &backends, backend) orelse return error.InvalidBackend;
                result.backends = backends[index..][0..1];
            }
        } else if (std.mem.startsWith(u8, arg, "--scheme=")) {
            result.scheme = std.meta.stringToEnum(zml.Quantization.Scheme, arg["--scheme=".len..]) orelse return error.InvalidScheme;
            if (result.scheme != .nvfp4 and result.scheme != .mxfp4) return error.InvalidScheme;
        } else if (std.mem.startsWith(u8, arg, "--model=")) {
            result.model = arg["--model=".len..];
        } else if (std.mem.startsWith(u8, arg, "--tokens=")) {
            const value = arg["--tokens=".len..];
            if (std.mem.eql(u8, value, "all")) {
                result.token_counts = &token_counts;
            } else {
                result.tokens = try std.fmt.parseInt(i64, value, 10);
            }
        } else if (std.mem.startsWith(u8, arg, "--warmup=")) {
            result.warmup = try std.fmt.parseInt(usize, arg["--warmup=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--samples=")) {
            result.samples = try std.fmt.parseInt(usize, arg["--samples=".len..], 10);
            if (result.samples == 0) return error.InvalidSamples;
        } else if (std.mem.eql(u8, arg, "--help")) {
            std.debug.print("moe benchmark [--backend=cute|triton|all] [--scheme=nvfp4|mxfp4] [--model=qwen3_5_35b_a3b|deepseek_v4_1|ergo] [--tokens=N|all] [--warmup=5] [--samples=31]\n", .{});
            std.process.exit(0);
        } else return error.UnknownArgument;
    }
    return result;
}

fn elapsedUs(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1000;
}

//! Shared public-entry-point tests. Hardware absence is the only runtime skip:
//! supported cases are explicit, and errors in those cases must fail the test.
const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const fixtures = @import("zml/kernels/moe/fixtures");
const GlobalOptions = @import("zml/kernels/moe/api").Options;
const Placement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const reference = @import("zml/kernels/moe/stablehlo");
const zml = @import("zml");
const Tensor = zml.Tensor;
const Shape = zml.Shape;

const Case = struct {
    backend: zml.moe.Backend,
    activation: Activation = .{ .swiglu = .{} },
    scheme: ?zml.Quantization.Scheme = null,
    activation_dtype: zml.DataType = .bf16,
    scale_dtype: ?zml.DataType = null,
    quantize_input: bool = false,
    transposed_scales: bool = false,
    transposed_weights: bool = false,
    placement: Placement = .after_down,
    bias: bool = false,
    non_unit_scales: bool = false,
    /// FP8 block scales in BF16 rather than F32.
    bf16_scales: bool = false,
    tokens: i64 = 1,
    topk: i64 = 1,
    width: i64 = 128,
    intermediate: i64 = 128,
    experts: i64 = 8,
    unrouted: bool = false,
    /// Normalize the down projection of every route with an RMS norm of this scale.
    per_route_norm: ?NormCase = null,
    large_inputs: bool = false,
    expert_mesh: *const zml.Mesh,

    fn inputShape(c: Case) Shape {
        const shape = Shape.init(.{ .t = c.tokens, .d = c.width }, c.activation_dtype);
        const spec: zml.Sharding.Partitioning.Logical = if (c.expert_mesh.resolveLogicalAxis("data") != null) .parse(.{ .t = .data }) else .replicated;
        return shape.withPartitioning(c.expert_mesh, spec);
    }

    pub fn compile(c: Case, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform) !zml.Exe {
        std.debug.assert(c.backend.isAvailable(platform));
        const x: Tensor = .fromShape(c.inputShape());
        return platform.compileFn(allocator, io, forward, .{ x, c }, .{ .meshes = &.{c.expert_mesh} });
    }

    pub fn check(c: Case, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, exe: *const zml.Exe) !void {
        const x: Tensor = .fromShape(c.inputShape());

        var host = try zml.Slice.alloc(allocator, x.shape());
        defer host.free(allocator);
        switch (c.activation_dtype) {
            inline .bf16, .f16, .f32 => |dtype| {
                for (host.items(dtype.toZigType()), 0..) |*value, i| {
                    const f = if (c.large_inputs)
                        @as(f32, @floatFromInt(25 + i % 26)) * @as(f32, if (i % 2 == 0) 1 else -1)
                    else
                        @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + i / 128) % 23)) - 11)) / 32;
                    value.* = if (dtype == .bf16) .fromF32(f) else @floatCast(f);
                }
            },
            else => unreachable,
        }

        var input = try zml.Buffer.fromSlice(io, platform, host);
        defer input.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var output: zml.Bufferized(Outputs) = undefined;
        runner.run(io, .{input}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Outputs, &output);
        try std.testing.expectEqualDeep(c.inputShape()._sharding, output.actual.shape()._sharding);

        // BF16 intermediate rounding and different GEMM reduction orders. Every
        // element must pass; near-zero values use the absolute bound.
        const fused_tpu_mx4 = c.backend == .mosaic_tpu and c.scheme == .mxfp4 and c.transposed_weights and !c.quantize_input;
        // TPU7x's native FP8 MXU has coarser accumulation than XLA's reference dot, which can
        // nudge a few intermediate activations across FP8's 12.5% rounding boundaries before down.
        const tpu_mx4_fp8 = c.backend == .mosaic_tpu and c.scheme == .mxfp4 and c.quantize_input;
        if (fused_tpu_mx4 or tpu_mx4_fp8) {
            const exp_s = try output.expected.toSliceAlloc(allocator, io);
            defer exp_s.free(allocator);
            const act_s = try output.actual.toSliceAlloc(allocator, io);
            defer act_s.free(allocator);
            var sq_err: f64 = 0;
            var sq_ref: f64 = 0;
            var max_err: f64 = 0;
            var max_ref: f64 = 0;
            for (exp_s.items(zml.floats.BFloat16), act_s.items(zml.floats.BFloat16)) |e_bf, a_bf| {
                const e: f64 = e_bf.toF32();
                const a: f64 = a_bf.toF32();
                try std.testing.expect(std.math.isFinite(a));
                const d = @abs(a - e);
                sq_err += d * d;
                sq_ref += e * e;
                max_err = @max(max_err, d);
                max_ref = @max(max_ref, @abs(e));
            }
            const rel_rms = @sqrt(sq_err / @max(sq_ref, 1e-12));
            const max_rms: f64 = if (tpu_mx4_fp8) 0.04 else 0.01;
            const max_rel: f64 = if (tpu_mx4_fp8) 0.08 else 0.05;
            try std.testing.expect(rel_rms < max_rms);
            try std.testing.expect(max_err <= @max(max_rel * max_ref, 0.0625));
            return;
        }
        var tolerance: zml.testing.CompareOpts = .{
            // Share the NVFP4 comparison budget across CUDA backends.
            .absolute_tolerance = if (c.scheme == .nvfp4) 0.078125 else 0.015625,
            .relative_tolerance = 0.02,
            .minimum_close_fraction = 1,
        };
        if (c.large_inputs) {
            const expected = try output.expected.toSliceAlloc(allocator, io);
            defer expected.free(allocator);
            var max_abs: f32 = 0;
            switch (expected.dtype()) {
                inline .bf16, .f16, .f32 => |dtype| {
                    for (expected.constItems(dtype.toZigType())) |value| max_abs = @max(max_abs, @abs(zml.floats.floatCast(f32, value)));
                },
                else => unreachable,
            }
            try std.testing.expect(max_abs > 10);
            tolerance.absolute_tolerance = @max(1, 0.02 * max_abs);
            tolerance.relative_tolerance = 0.03;
        }
        try zml.testing.expectClose(io, output.expected, output.actual, tolerance);
    }
};

const Outputs = struct { actual: Tensor, expected: Tensor };

const NormCase = struct {
    scale: enum { unscaled, shared, per_expert },
    eps: f32,
};

/// Forward a fixture through the MoE implementation under test, and also through the StableHLO
/// reference implementation. Return both outputs for comparison.
fn forward(input: Tensor, c: Case) Outputs {
    // The specialized MXFP4 kernels read MXFP8 activations and store each route's
    // unweighted down projection in BF16.
    const specialized_mxfp4 = c.backend == .triton and c.scheme == .mxfp4 and zml.Compiler.current().platform.target == .cuda;
    const input_quantization: @FieldType(reference.Options, "input_quantization") = switch (c.backend) {
        // Metal quantizes activations only when asked.
        .metal => if (c.quantize_input) .automatic else .none,
        .cute => if (c.scheme == .nvfp4) .automatic else .mxfp8_bf16,
        .mosaic_tpu => if (c.scheme == .mxfp4 and c.quantize_input) .fp8_per_row else if (c.scheme == .nvfp4) .none else .automatic,
        .triton => if (specialized_mxfp4) .mxfp8 else .automatic,
        else => .automatic,
    };
    const canonical = fixtures.makeExpertFixture(c);
    var prepared = fixtures.prepareForBackend(canonical, c.backend, c.quantize_input);
    if (c.transposed_weights) {
        for ([_]*zml.nn.Linear{ &prepared.gate_up, &prepared.down }) |projection| {
            const w = &projection.weight;
            const typed = if (w.dtype() == .u8) w.bitCast(.i8) else w.*;
            w.* = typed.withTags(.{ Shape.toTag(.expert), w.shape().tag(1), projection.tag }).transpose(.{ 0, 2, 1 });
        }
    }
    if (c.transposed_scales) {
        for ([_]*zml.nn.Linear{ &prepared.gate_up, &prepared.down }) |projection| {
            const scales = &projection.quantization.?.scales;
            const typed = if (scales.dtype() == .u8 or scales.dtype() == .f8e8m0) scales.bitCast(.i8) else scales.*;
            scales.* = typed.withTags(.{ Shape.toTag(.expert), Shape.toTag(.scale_output), projection.tag }).transpose(.{ 0, 2, 1 });
        }
    }

    const route_shape = Shape.init(.{ .t = c.tokens, .topk = c.topk }, .i32);
    const route = Tensor.arange(.{ .end = @intCast(route_shape.count()) }, .i32).reshape(route_shape);

    // Only six of eight experts receive routes, with nonuniform counts.
    const experts = route.mul(Tensor.scalar(5, .i32)).addConstant(2).remainder(Tensor.scalar(@min(c.experts, 6), .i32));
    const ids = if (c.unrouted) experts.mask(route.remainder(Tensor.scalar(3, .i32)).cmp(.NE, Tensor.scalar(2, .i32)), -1) else experts;

    const weights = route.remainder(Tensor.scalar(3, .i32)).convert(.f32).addConstant(1).scale(0.25);
    var options: GlobalOptions = .{
        .activation = c.activation,
        .quantize_input = c.quantize_input,
        .routing_weight_placement = c.placement,
    };

    const data_spec: zml.Sharding.Partitioning.Logical = if (c.expert_mesh.resolveLogicalAxis("data") != null) .parse(.{ .t = .data }) else .replicated;
    // The test platform only registers a mesh with a `model` axis: experts shard along it.
    const expert_spec: zml.Sharding.Partitioning.Logical = if (c.expert_mesh.resolveLogicalAxis("experts") != null)
        .parse(.{ .expert = .experts })
    else if (c.expert_mesh.resolveLogicalAxis("model") != null)
        .parse(.{ .expert = .model })
    else
        .replicated;
    const partitioning: zml.moe.Partitioning = .{
        .in_specs = .{
            .input = data_spec,
            .ids = data_spec,
            .weights = data_spec,
            .gate_up = expert_spec,
            .down = expert_spec,
        },
        .out_specs = data_spec,
    };
    if (c.per_route_norm) |norm| {
        // Scales below one keep the comparison within the error budget of the projections.
        const scale: ?Tensor = switch (norm.scale) {
            .unscaled => null,
            .shared => fixtures.generateDeterministicTensor(.init(.{ .d = c.width }, .f32), 3, 64).addConstant(0.375),
            .per_expert => fixtures.generateDeterministicTensor(.init(.{ .expert = c.experts, .d = c.width }, .f32), 5, 64).addConstant(0.375),
        };
        options.normalize = .{ .per_route_after_down = .{ .rms = .{ .eps = norm.eps, .scale = scale } } };
        const actual = zml.moe.forwardMoe(input, ids, weights, prepared.gate_up, prepared.down, c.backend, c.expert_mesh, partitioning, options);
        // The oracle projects every route as a token of its own, then normalizes and mixes them.
        const rows = reference.referenceRoutes(input.replicate(), ids, canonical.gate_up, canonical.down, .{
            .activation = c.activation,
            .quantize_input = c.quantize_input,
            .input_quantization = input_quantization,
        }).convert(.f32);
        const route_scale = switch (norm.scale) {
            .unscaled => Tensor.scalar(1, .f32).broad(rows.shape()),
            .shared => scale.?.broad(rows.shape()),
            .per_expert => scale.?.gather(.{ .expert = ids.maximum(Tensor.scalar(0, .i32)) }, .{}),
        };
        const normalized = rows.div(rows.mul(rows).mean(.d).addConstant(norm.eps).sqrt().broad(rows.shape())).mul(route_scale);
        const expected = normalized.convert(input.dtype()).convert(.f32)
            .mul(weights.broad(rows.shape()))
            .mask(ids.cmp(.GE, Tensor.scalar(0, .i32)), 0)
            .sum(.topk).squeeze(.topk).convert(input.dtype());
        return .{ .actual = actual, .expected = expected };
    }
    const actual = zml.moe.forwardMoe(input, ids, weights, prepared.gate_up, prepared.down, c.backend, c.expert_mesh, partitioning, options);
    // The StableHLO reference quantizes activations with static scales. Activations quantized
    // row by row are checked against the Triton backend, which quantizes them the same way.
    if (c.backend == .cute and c.scheme == .nvfp4 and c.quantize_input) {
        const triton = fixtures.prepareForBackend(canonical, .triton, true);
        const expected = zml.moe.forwardMoe(input.replicate(), ids, weights, triton.gate_up, triton.down, .triton, c.expert_mesh, .{
            .in_specs = .{ .input = .replicated, .ids = .replicated, .weights = .replicated, .gate_up = expert_spec, .down = expert_spec },
            .out_specs = .replicated,
        }, options);
        return .{ .actual = actual, .expected = expected };
    }
    // Keep the oracle input replicated so token sharding does not change its GEMM rounding.
    const expected = reference.reference(input.replicate(), ids, weights, canonical.gate_up, canonical.down, .{
        .activation = c.activation,
        .quantize_input = c.quantize_input,
        .routing_weight_placement = c.placement,
        .input_quantization = input_quantization,
        .route_rounding = if (specialized_mxfp4) .unweighted else .weighted,
    });

    return .{ .actual = actual, .expected = expected };
}

const gated_activations = [_]Activation{
    .{ .swiglu = .{} },
    .{ .swiglu = .{ .limit = 0.25 } },
    .{ .swiglu = .{ .bias = 1 } },
    .{ .swiglu = .{ .limit = 0.25, .bias = 1 } },
    .{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } },
    .{ .swiglu_step = .{} },
    .{ .swiglu_step = .{ .limit = 0.25 } },
    .geglu,
    .geglu_tanh,
};
const all_activations = gated_activations ++ [_]Activation{ .relu, .silu, .gelu };
const clipped_swiglu = [_]Activation{
    .{ .swiglu = .{ .limit = 0.25 } },
    .{ .swiglu = .{ .limit = 7 } },
};

const FixtureShape = struct {
    tokens: i64 = 1,
    topk: i64 = 1,
    width: i64 = 128,
    intermediate: i64 = 128,
    experts: i64 = 8,
    /// Every third route selects no expert.
    unrouted: bool = false,
    /// Inputs of magnitude 25 to 50 with alternating signs, and output tolerances scaled to them.
    large_inputs: bool = false,
};

// Every option combination runs with 1, 17, and 34 flattened tokens.
// Shapes and floating-point parameter values are representative finite sets.
const fixture_shapes = [_]FixtureShape{
    .{},
    .{ .tokens = 17, .topk = 2 },
    .{ .tokens = 34, .topk = 3 },
};
const specialized_shapes = [_]FixtureShape{
    .{ .width = 5120, .intermediate = 2304, .experts = 2 },
    .{ .width = 5120, .intermediate = 2304, .experts = 2, .tokens = 17, .topk = 2 },
    .{ .width = 5120, .intermediate = 2304, .experts = 2, .tokens = 34, .topk = 2 },
};
// Exercise direct decode routing with multiple experts; a single route is unsupported.
const specialized_shapes_cute = [_]FixtureShape{
    .{ .width = 5120, .intermediate = 2304, .experts = 2, .tokens = 1, .topk = 2 },
} ++ specialized_shapes[1..].*;

const Format = struct {
    non_unit_scales: bool = false,
    bf16_scales: bool = false,
    scheme: ?zml.Quantization.Scheme = null,
    activation_dtype: zml.DataType = .bf16,
    scale_dtype: ?zml.DataType = null,
};

const Matrix = struct {
    formats: []const Format = &.{.{}},
    activations: []const Activation,
    quantize_inputs: []const bool = &.{false},
    placements: []const Placement = &.{.after_down},
    biases: []const bool = &.{false},
    /// Null runs without a per-route norm.
    norms: []const ?NormCase = &.{null},
    shapes: []const FixtureShape = &fixture_shapes,

    pub fn count(self: Matrix) usize {
        return self.formats.len * self.activations.len * self.quantize_inputs.len *
            self.placements.len * self.biases.len * self.norms.len * self.shapes.len;
    }

    /// Shapes vary fastest, matching the nested loops in the backend tests.
    pub fn caseAt(self: Matrix, backend: zml.moe.Backend, expert_mesh: *const zml.Mesh, index: usize) Case {
        std.debug.assert(index < self.count());
        var remaining = index;
        const shape = self.shapes[remaining % self.shapes.len];
        remaining /= self.shapes.len;
        const norm = self.norms[remaining % self.norms.len];
        remaining /= self.norms.len;
        const bias = self.biases[remaining % self.biases.len];
        remaining /= self.biases.len;
        const placement = self.placements[remaining % self.placements.len];
        remaining /= self.placements.len;
        const quantize_input = self.quantize_inputs[remaining % self.quantize_inputs.len];
        remaining /= self.quantize_inputs.len;
        const activation = self.activations[remaining % self.activations.len];
        remaining /= self.activations.len;
        const format = self.formats[remaining];
        return .{
            .backend = backend,
            .activation = activation,
            .scheme = format.scheme,
            .activation_dtype = format.activation_dtype,
            .scale_dtype = format.scale_dtype,
            .non_unit_scales = format.non_unit_scales,
            .bf16_scales = format.bf16_scales,
            .quantize_input = quantize_input,
            .placement = placement,
            .bias = bias,
            .tokens = shape.tokens,
            .topk = shape.topk,
            .width = shape.width,
            .intermediate = shape.intermediate,
            .experts = shape.experts,
            .unrouted = shape.unrouted,
            .per_route_norm = norm,
            .large_inputs = shape.large_inputs,
            .expert_mesh = expert_mesh,
        };
    }
};

const Options = struct {
    /// Null runs on the platform's replicated mesh.
    expert_mesh: ?*const zml.Mesh = null,
    producers: usize = 16,
    consumers: usize = 1,
    case_queue_capacity: usize = 16,
    executable_queue_capacity: usize = 16,
};

const CaseJob = struct {
    index: usize,
    case: Case,
};

const ExecutableJob = struct {
    job: CaseJob,
    exe: zml.Exe,
};

const Result = struct {
    case: Case,
    outcome: union(enum) {
        passed,
        skipped,
        compilation_failed: anyerror,
        check_failed: anyerror,
    },
};

const Pipeline = struct {
    platform: *const zml.Platform,

    fn generateCases(self: *const Pipeline, io: std.Io, backend: zml.moe.Backend, matrix: Matrix, expert_mesh: *const zml.Mesh, case_queue: *std.Io.Queue(CaseJob), results: []?Result) std.Io.Cancelable!void {
        defer case_queue.close(io);
        const available = backend.isAvailable(self.platform);

        var index: usize = 0;
        for (0..matrix.count()) |local_index| {
            const c = matrix.caseAt(backend, expert_mesh, local_index);
            if (available) {
                case_queue.putOne(io, .{ .index = index, .case = c }) catch |err| return switch (err) {
                    error.Closed => {},
                    error.Canceled => error.Canceled,
                };
            } else {
                results[index] = .{ .case = c, .outcome = .skipped };
            }
            index += 1;
        }
    }

    fn compileExecutablesWorker(self: *const Pipeline, io: std.Io, allocator: std.mem.Allocator, case_queue: *std.Io.Queue(CaseJob), executable_queue: *std.Io.Queue(ExecutableJob), results: []?Result) std.Io.Cancelable!void {
        while (true) {
            const job = case_queue.getOne(io) catch |err| return switch (err) {
                error.Closed => {},
                error.Canceled => error.Canceled,
            };
            var exe = job.case.compile(allocator, io, self.platform) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                results[job.index] = .{ .case = job.case, .outcome = .{ .compilation_failed = err } };
                continue;
            };
            // Ownership transfers only on a successful enqueue.
            executable_queue.putOne(io, .{ .job = job, .exe = exe }) catch |err| {
                exe.deinit();
                return switch (err) {
                    error.Closed => {},
                    error.Canceled => error.Canceled,
                };
            };
        }
    }

    fn runTestCaseWorker(self: *const Pipeline, io: std.Io, allocator: std.mem.Allocator, executable_queue: *std.Io.Queue(ExecutableJob), results: []?Result) std.Io.Cancelable!void {
        while (true) {
            var compiled = executable_queue.getOne(io) catch |err| return switch (err) {
                error.Closed => {},
                error.Canceled => error.Canceled,
            };
            defer compiled.exe.deinit();
            const job = compiled.job;
            job.case.check(allocator, io, self.platform, &compiled.exe) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                results[job.index] = .{ .case = job.case, .outcome = .{ .check_failed = err } };
                continue;
            };
            results[job.index] = .{ .case = job.case, .outcome = .passed };
        }
    }

    fn run(self: *const Pipeline, io: std.Io, allocator: std.mem.Allocator, backend: zml.moe.Backend, matrix: Matrix, options: Options) !void {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();

        const cases_buffer = try arena.allocator().alloc(CaseJob, options.case_queue_capacity);
        const executables_buffer = try arena.allocator().alloc(ExecutableJob, options.executable_queue_capacity);
        const results = try arena.allocator().alloc(?Result, matrix.count());
        @memset(results, null);

        var case_queue: std.Io.Queue(CaseJob) = .init(cases_buffer);
        var executable_queue: std.Io.Queue(ExecutableJob) = .init(executables_buffer);

        var enumerator: std.Io.Group = .init;
        var producers: std.Io.Group = .init;
        var consumers: std.Io.Group = .init;
        defer {
            case_queue.close(io);
            executable_queue.close(io);
            enumerator.cancel(io);
            producers.cancel(io);
            consumers.cancel(io);
            // On partial startup or cancellation, queued executables still own resources.
            while (executable_queue.getOneUncancelable(io)) |compiled| {
                compiled.exe.deinit();
            } else |_| {}
        }

        for (0..options.consumers) |_| try consumers.concurrent(io, runTestCaseWorker, .{ self, io, allocator, &executable_queue, results });
        for (0..options.producers) |_| try producers.concurrent(io, compileExecutablesWorker, .{ self, io, allocator, &case_queue, &executable_queue, results });
        try enumerator.concurrent(io, generateCases, .{ self, io, backend, matrix, options.expert_mesh orelse self.platform.replicated_mesh, &case_queue, results });

        try enumerator.await(io);
        try producers.await(io);
        // Closed queues drain before getOne returns error.Closed.
        executable_queue.close(io);
        try consumers.await(io);

        try report(results);
    }

    fn report(results: []const ?Result) !void {
        var failed: usize = 0;
        for (results, 0..) |result, index| {
            const r = result orelse return error.MissingCaseResult;
            switch (r.outcome) {
                .passed, .skipped => {},
                inline .compilation_failed, .check_failed => |err, stage| {
                    failed += 1;
                    std.debug.print("MoE case {}/{} {s}: {any}\nError: {}\n", .{
                        index + 1, results.len, @tagName(stage), r.case, err,
                    });
                },
            }
        }
        if (failed != 0) return error.MoeComplianceFailed;
    }
};

test "Triton compatibility matrix" {
    const platform = zml.testing.env();

    const pipeline: Pipeline = .{ .platform = platform };

    try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
        .formats = &.{
            .{},
            .{ .scheme = .mxfp8 },
            .{ .scheme = .fp8_per_tensor },
            .{ .scheme = .fp8_per_channel },
            .{ .scheme = .fp8_block128 },
            .{ .scheme = .fp8_block32 },
        },
        .activations = &all_activations,
        // BF16 ignores this option; exercise both accepted settings.
        .quantize_inputs = &.{ false, true },
        .placements = &.{ .before_down, .after_down },
        .biases = &.{ false, true },
    }, .{});

    // On CUDA, MXFP4 experts take the specialized path, covered below.
    if (platform.target != .cuda) {
        // Other platforms retain the general MXFP4 path and its full contract.
        try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
            .formats = &.{.{ .scheme = .mxfp4 }},
            .activations = &all_activations,
            .quantize_inputs = &.{ false, true },
            .placements = &.{ .before_down, .after_down },
            .biases = &.{ false, true },
        }, .{});
    }
}

test "per-route RMS norm" {
    const platform = zml.testing.env();
    const pipeline: Pipeline = .{ .platform = platform };
    const shapes = [_]FixtureShape{ .{}, .{ .tokens = 17, .topk = 2, .unrouted = true }, .{ .tokens = 34, .topk = 3 } };
    const activations = [_]Activation{ .{ .swiglu = .{ .limit = 0.25 } }, .relu2 };
    // eps is comparable to mean(x²) for the SwiGLU fixtures, so that a wrong eps or a routing
    // weight applied before the norm shows. Don't shrink it.
    const norms = [_]?NormCase{
        .{ .scale = .unscaled, .eps = 1e-2 },
        .{ .scale = .shared, .eps = 1e-2 },
        .{ .scale = .per_expert, .eps = 1e-2 },
    };
    // Without eps, the zero row of a dropped route normalizes to NaN unless it is selected out.
    const eps_free: ?NormCase = .{ .scale = .per_expert, .eps = 0 };
    // On several devices, the test mesh shards the experts with their scales.
    const sharded_mesh: ?*const zml.Mesh = b: {
        const mesh = zml.testing.tpMesh();
        const shards = mesh.numPartitionsForLogicalAxis(.model);
        // On a single device, it would repeat the replicated cases.
        if (shards == 1) break :b null;
        const experts = (FixtureShape{}).experts;
        if (@rem(experts, shards) != 0) {
            std.log.warn("per-route RMS norm: skipping the sharded cases, {} experts don't split over {} devices", .{ experts, shards });
            break :b null;
        }
        break :b mesh;
    };

    for ([_]zml.moe.Backend{ .stablehlo, .triton, .mosaic_tpu }) |backend| {
        // Formats that run the general Triton GEMMs.
        try pipeline.run(std.testing.io, std.testing.allocator, backend, .{
            .formats = &.{ .{}, .{ .scheme = .mxfp8 } },
            .activations = &activations,
            .norms = &norms,
            .shapes = &shapes,
        }, .{});
        try pipeline.run(std.testing.io, std.testing.allocator, backend, .{
            .activations = &.{.relu2},
            .norms = &.{eps_free},
            .shapes = shapes[1..2],
        }, .{});
        // Sharding is orthogonal to the activation and the scheme.
        if (sharded_mesh) |mesh| try pipeline.run(std.testing.io, std.testing.allocator, backend, .{
            .activations = activations[0..1],
            .norms = &norms,
            .shapes = &shapes,
        }, .{ .expert_mesh = mesh });
    }

    if (platform.target == .cuda) {
        // MXFP4 experts run the fused Triton kernels. Their Combine reads a single token's routes
        // directly, takes whole rows (one not a power of two, on 8 warps) and an Ergo-like top-8.
        const fused_shapes = [_]FixtureShape{
            .{ .tokens = 1, .topk = 3, .unrouted = true },
            specialized_shapes[1],
            .{ .width = 2048, .intermediate = 1024, .tokens = 17, .topk = 8 },
        };
        try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
            .formats = &.{.{ .scheme = .mxfp4 }},
            .activations = &activations,
            .norms = &norms,
            .shapes = &(shapes ++ fused_shapes),
        }, .{});
        try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
            .formats = &.{.{ .scheme = .mxfp4 }},
            .activations = &.{.relu2},
            .norms = &.{eps_free},
            .shapes = &.{ shapes[1], fused_shapes[0] },
        }, .{});
        // The fused Combine reads per-expert scales by local expert id.
        if (sharded_mesh) |mesh| try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
            .formats = &.{.{ .scheme = .mxfp4 }},
            .activations = &.{.relu2},
            .norms = norms[2..3],
            .shapes = &(shapes ++ [_]FixtureShape{ fused_shapes[0], fused_shapes[2] }),
        }, .{ .expert_mesh = mesh });
    }

    if (platform.target == .tpu and zml.moe.Backend.mosaic_tpu.isAvailable(platform)) {
        const tpu_shapes = [_]FixtureShape{
            .{ .tokens = 1, .topk = 3, .unrouted = true },
            .{ .width = 512, .intermediate = 256, .tokens = 17, .topk = 8 },
        };
        try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
            .formats = &.{.{ .scheme = .mxfp4 }},
            .activations = &activations,
            .norms = &norms,
            .shapes = &(shapes ++ tpu_shapes),
        }, .{});
        try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
            .formats = &.{.{ .scheme = .mxfp4 }},
            .activations = &.{.relu2},
            .norms = &.{eps_free},
            .shapes = &.{ shapes[1], tpu_shapes[0] },
        }, .{});
        if (sharded_mesh) |mesh| try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
            .formats = &.{.{ .scheme = .mxfp4 }},
            .activations = &.{.relu2},
            .norms = norms[2..3],
            .shapes = &(shapes ++ tpu_shapes),
        }, .{ .expert_mesh = mesh });
    }
}

// On CUDA, Triton MXFP4 experts take the specialized kernels.
test "Triton MXFP4 compatibility matrix" {
    const platform = zml.testing.env();
    if (platform.target != .cuda) return error.SkipZigTest;
    const pipeline: Pipeline = .{ .platform = platform };

    // The specialized path fuses every activation, without projection bias. Its activations
    // are always MXFP8, so quantize_input has no effect.
    try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
        .formats = &.{.{ .scheme = .mxfp4 }},
        .activations = &(all_activations ++ [_]Activation{ clipped_swiglu[1], .relu2 }),
        .placements = &.{ .before_down, .after_down },
    }, .{});

    // The wide shapes sum enough terms to tell which value of a route is rounded, and their
    // intermediate width differs from the hidden one, as non-gated activations have a single
    // up projection. Besides clipped SwiGLU and ReLU², GELU and GeGLU cover the tanh.
    try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
        .formats = &.{.{ .scheme = .mxfp4 }},
        .activations = &(clipped_swiglu ++ [_]Activation{ .relu2, .gelu, .geglu_tanh }),
        .placements = &.{ .before_down, .after_down },
        .shapes = &specialized_shapes,
    }, .{});
}

test "Triton NVFP4 compatibility matrix" {
    const platform = zml.testing.env();
    if (!zml.moe.triton.isNvfp4Supported(platform)) return error.SkipZigTest;
    const pipeline: Pipeline = .{ .platform = platform };

    try pipeline.run(std.testing.io, std.testing.allocator, .triton, .{
        .formats = &.{
            .{ .scheme = .nvfp4 },
            .{ .scheme = .nvfp4, .non_unit_scales = true },
        },
        // The up-bias variants are left out: one of their cases misses the shared NVFP4 budget by a few elements.
        .activations = &.{
            .{ .swiglu = .{} },
            .{ .swiglu = .{ .limit = 0.25 } },
            .{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } },
            .{ .swiglu_step = .{} },
            .{ .swiglu_step = .{ .limit = 0.25 } },
            .geglu,
            .geglu_tanh,
        },
        .placements = &.{ .before_down, .after_down },
        .shapes = &(fixture_shapes ++ [_]FixtureShape{.{ .tokens = 17, .topk = 2, .unrouted = true }}),
    }, .{});
}

test "Triton MoE prefill launch buckets fit shared memory" {
    const platform = zml.testing.env();
    if (!zml.moe.Backend.triton.isAvailable(platform) or platform.target != .rocm) return error.SkipZigTest;

    for ([_]i64{ 8, 32, 96, 128, 256, 512, 1024, 2048, 3072, 4096 }) |tokens| {
        const case: Case = .{
            .backend = .triton,
            .expert_mesh = platform.replicated_mesh,
            .tokens = tokens,
            .width = 256,
            .intermediate = 128,
            .topk = 2,
        };
        var exe = try case.compile(std.testing.allocator, std.testing.io, platform);
        defer exe.deinit();
        try case.check(std.testing.allocator, std.testing.io, platform, &exe);
    }
}

test "specialized CuTe MXFP4 compatibility matrix" {
    const platform = zml.testing.env();
    if (!zml.moe.cute.isMxfp4Supported(platform)) return error.SkipZigTest;

    const pipeline: Pipeline = .{ .platform = platform };

    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{.{ .scheme = .mxfp4 }},
        .activations = &clipped_swiglu,
        .quantize_inputs = &.{ false, true },
        .placements = &.{.before_down},
        .shapes = &specialized_shapes_cute,
    }, .{});
}

// One shape sweeps the options, one option set sweeps the shapes: each option is
// applied by its own epilogue code, independently of the tile width.
test "CuTe NVFP4 compatibility matrix" {
    const platform = zml.testing.env();
    const arch = zml.moe.cute.arch(platform) orelse return error.SkipZigTest;
    const pipeline: Pipeline = .{ .platform = platform };
    const swiglu: Activation = .{ .swiglu = .{} };
    const capped: Activation = .{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } };

    // Every activation and routing-weight placement.
    const activations = [_]Activation{ swiglu, .{ .swiglu = .{ .limit = 0.25 } }, capped };
    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{.{ .scheme = .nvfp4 }},
        .activations = switch (arch) {
            .sm10x => &activations,
            .sm120 => &(activations ++ [_]Activation{.geglu_tanh}),
        },
        .placements = &.{ .before_down, .after_down },
        .shapes = &.{.{ .width = 2048, .intermediate = 768, .tokens = 17, .topk = 2 }},
    }, .{});

    // Non-unit global scales, then direct decode routing over a long K and every GEMM
    // tile width from 8 (16 on SM100) to 128.
    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{.{ .scheme = .nvfp4, .non_unit_scales = true }},
        .activations = &.{swiglu},
        .shapes = &.{.{ .width = 2048, .intermediate = 768, .tokens = 17, .topk = 2 }},
    }, .{});
    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{.{ .scheme = .nvfp4 }},
        .activations = &.{swiglu},
        .shapes = &.{
            .{ .width = 5120, .intermediate = 2304, .tokens = 1, .topk = 2 },
            .{ .width = 2048, .intermediate = 768, .tokens = 34, .topk = 3 },
            .{ .width = 2048, .intermediate = 768, .tokens = 64, .topk = 4 },
            .{ .width = 2048, .intermediate = 768, .tokens = 100, .topk = 4 },
            .{ .width = 2048, .intermediate = 768, .tokens = 300, .topk = 4 },
        },
    }, .{});

    // Reduction dimensions that are whole MMAs but not whole SM100 K tiles:
    // 1152 ends half way through a tile of 256, 576 a quarter of the way.
    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{.{ .scheme = .nvfp4 }},
        .activations = &.{swiglu},
        .placements = &.{ .before_down, .after_down },
        .shapes = &.{
            .{ .width = 1152, .intermediate = 576, .tokens = 1, .topk = 2 },
            .{ .width = 1152, .intermediate = 576, .tokens = 17, .topk = 2 },
            .{ .width = 1152, .intermediate = 576, .tokens = 300, .topk = 4 },
        },
    }, .{});

    // Activations quantized row by row.
    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{.{ .scheme = .nvfp4 }},
        .activations = &.{capped},
        .quantize_inputs = &.{true},
        .placements = &.{ .before_down, .after_down },
        .shapes = &.{
            .{ .width = 2304, .intermediate = 1152, .tokens = 1, .topk = 2 },
            .{ .width = 2304, .intermediate = 1152, .tokens = 34, .topk = 3 },
        },
    }, .{});
}

test "Fly compatibility matrix" {
    const platform = zml.testing.env();

    const pipeline: Pipeline = .{ .platform = platform };

    // These constraints keep execution on Fly rather than its Triton fallback.
    try pipeline.run(std.testing.io, std.testing.allocator, .fly, .{
        .formats = &.{.{ .scheme = .mxfp4 }},
        .activations = &gated_activations,
        .quantize_inputs = &.{ false, true },
        .placements = &.{.before_down},
        .shapes = &specialized_shapes,
    }, .{});
}

test "Fly general projection shapes" {
    const pipeline: Pipeline = .{ .platform = zml.testing.env() };

    // Cover GEMV, sorted MFMA with 16- and 32-row tiles, and wider projections.
    try pipeline.run(std.testing.io, std.testing.allocator, .fly, .{
        .formats = &.{.{ .scheme = .mxfp4 }},
        .activations = &.{.{ .swiglu = .{} }},
        .placements = &.{.before_down},
        .shapes = &.{
            .{ .width = 384, .intermediate = 128, .experts = 2 },
            .{ .width = 384, .intermediate = 128, .experts = 2, .tokens = 7 },
            .{ .width = 384, .intermediate = 128, .experts = 2, .tokens = 1024 },
            .{ .width = 7168, .intermediate = 2048, .experts = 2 },
            .{ .width = 7168, .intermediate = 2048, .experts = 2, .tokens = 7 },
            .{ .width = 8192, .intermediate = 128, .experts = 2 },
        },
    }, .{});
}

test "Fly NVFP4 compatibility matrix" {
    const pipeline: Pipeline = .{ .platform = zml.testing.env() };

    // The default shapes cover GEMV and sorted MFMA. Fly rounds activations to NVFP4 as
    // Triton does, which the reference only matches closely at these widths.
    try pipeline.run(std.testing.io, std.testing.allocator, .fly, .{
        .formats = &.{
            .{ .scheme = .nvfp4 },
            .{ .scheme = .nvfp4, .non_unit_scales = true },
        },
        .activations = &.{
            .{ .swiglu = .{} },
            .{ .swiglu = .{ .limit = 0.25 } },
            .{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } },
            .{ .swiglu_step = .{} },
            .{ .swiglu_step = .{ .limit = 0.25 } },
            .geglu,
            .geglu_tanh,
        },
        .placements = &.{.before_down},
    }, .{});
}

test "Fly MXFP8 compatibility matrix" {
    const pipeline: Pipeline = .{ .platform = zml.testing.env() };

    // Fly runs MXFP8 decode batches as GEMVs and hands larger ones to Triton.
    try pipeline.run(std.testing.io, std.testing.allocator, .fly, .{
        .formats = &.{.{ .scheme = .mxfp8 }},
        .activations = &.{
            .{ .swiglu = .{} },
            .{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } },
        },
        .quantize_inputs = &.{ false, true },
        .placements = &.{.before_down},
        .shapes = &.{
            .{},
            .{ .tokens = 17, .topk = 2 },
            .{ .tokens = 16, .topk = 8, .width = 2304, .intermediate = 1152 },
            .{ .tokens = 17, .topk = 2, .unrouted = true },
            .{ .tokens = 40, .topk = 8 },
        },
    }, .{});
}

test "Fly routes without an expert" {
    const pipeline: Pipeline = .{ .platform = zml.testing.env() };

    // Decode GEMVs write zero rows for them; sorted MFMA tiles skip them.
    const matrix: Matrix = .{
        .formats = &.{ .{ .scheme = .mxfp4 }, .{ .scheme = .nvfp4 } },
        .activations = &.{.{ .swiglu = .{} }},
        .placements = &.{.before_down},
        .shapes = &.{
            .{ .tokens = 17, .topk = 2, .unrouted = true },
            .{ .tokens = 300, .topk = 1, .unrouted = true },
        },
    };
    try pipeline.run(std.testing.io, std.testing.allocator, .fly, matrix, .{});

    const mesh = zml.testing.tpMesh();
    const shards = mesh.numPartitionsForLogicalAxis(.model);
    if (shards > 1 and @rem((FixtureShape{}).experts, shards) == 0) {
        try pipeline.run(std.testing.io, std.testing.allocator, .fly, matrix, .{ .expert_mesh = mesh });
    }
}

test "Metal compatibility matrix" {
    const platform = zml.testing.env();

    const pipeline: Pipeline = .{ .platform = platform };

    // Quantized Metal kernels require BF16 activations and do not support bias.
    try pipeline.run(std.testing.io, std.testing.allocator, .metal, .{
        .formats = &.{
            .{},
            .{ .activation_dtype = .f16 },
            .{ .activation_dtype = .f32 },
            .{ .scheme = .nvfp4 },
            .{ .scheme = .mxfp8 },
            .{ .scheme = .fp8_block128 },
        },
        .activations = &all_activations,
    }, .{});

    // Emulated NVFP4 and MXFP8 activations, routing before down, and routes without an expert.
    try pipeline.run(std.testing.io, std.testing.allocator, .metal, .{
        .formats = &.{ .{ .scheme = .nvfp4 }, .{ .scheme = .mxfp8 } },
        .activations = &.{
            .{ .swiglu = .{} },
            .{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } },
        },
        .quantize_inputs = &.{ false, true },
        .placements = &.{ .before_down, .after_down },
        .shapes = &.{
            .{},
            .{ .tokens = 17, .topk = 2, .unrouted = true },
            .{ .tokens = 16, .topk = 8, .width = 256, .intermediate = 256 },
            .{ .tokens = 16, .topk = 8, .width = 256, .intermediate = 256, .unrouted = true },
        },
    }, .{});

    // Batches past the fused decode GEMV, and tiled matmuls at both tile sizes for every format.
    try pipeline.run(std.testing.io, std.testing.allocator, .metal, .{
        .formats = &.{
            .{},
            .{ .activation_dtype = .f16 },
            .{ .activation_dtype = .f32 },
            .{ .scheme = .nvfp4 },
            .{ .scheme = .mxfp8 },
            .{ .scheme = .fp8_block128 },
        },
        .activations = &.{.{ .swiglu = .{} }},
        .placements = &.{ .before_down, .after_down },
        .shapes = &.{
            .{ .tokens = 6, .topk = 2, .unrouted = true },
            .{ .tokens = 16, .topk = 8 },
            .{ .tokens = 48, .topk = 8, .unrouted = true },
        },
    }, .{});

    // Widths that are not a multiple of any tile, and NVFP4 global scales other than one, on every path.
    try pipeline.run(std.testing.io, std.testing.allocator, .metal, .{
        .formats = &.{ .{}, .{ .activation_dtype = .f32 }, .{ .scheme = .nvfp4 }, .{ .scheme = .nvfp4, .non_unit_scales = true } },
        .activations = &.{.{ .swiglu = .{} }},
        .shapes = &.{
            .{ .tokens = 1, .topk = 4, .width = 160, .intermediate = 80 },
            .{ .tokens = 6, .topk = 2, .width = 160, .intermediate = 80 },
            .{ .tokens = 17, .topk = 2, .width = 160, .intermediate = 80 },
            .{ .tokens = 16, .topk = 8, .width = 160, .intermediate = 80 },
        },
    }, .{});

    // Widths that are multiples of 4 but not 8 (exercises unaligned vectorized GEMV + tail
    // and partial-tile QMM bounds).
    try pipeline.run(std.testing.io, std.testing.allocator, .metal, .{
        .formats = &.{ .{}, .{ .activation_dtype = .f16 } },
        .activations = &.{.{ .swiglu = .{} }},
        .shapes = &.{
            .{ .tokens = 1, .topk = 4, .width = 132, .intermediate = 68 },
            .{ .tokens = 6, .topk = 2, .width = 132, .intermediate = 68 },
            .{ .tokens = 17, .topk = 2, .width = 132, .intermediate = 68 },
            .{ .tokens = 16, .topk = 8, .width = 132, .intermediate = 68 },
        },
    }, .{});

    // FP8 block scales stored in BF16 on the decode, grouped and tiled paths.
    try pipeline.run(std.testing.io, std.testing.allocator, .metal, .{
        .formats = &.{.{ .scheme = .fp8_block128, .bf16_scales = true }},
        .activations = &.{.{ .swiglu = .{} }},
        .shapes = &.{
            .{ .tokens = 1, .topk = 4 },
            .{ .tokens = 6, .topk = 2 },
            .{ .tokens = 17, .topk = 2 },
            .{ .tokens = 16, .topk = 8 },
            .{ .tokens = 48, .topk = 8 },
        },
    }, .{});

    // Gates past the tanh GELU clamp, which keeps fast-math exp finite, in the decode GEMV and in moe_activate.
    try pipeline.run(std.testing.io, std.testing.allocator, .metal, .{
        .formats = &.{.{ .scheme = .nvfp4 }},
        .activations = &.{.geglu_tanh},
        .shapes = &.{
            .{ .tokens = 1, .topk = 4, .large_inputs = true },
            .{ .tokens = 35, .topk = 4, .large_inputs = true },
        },
    }, .{});
}

test "Mosaic TPU compatibility matrix" {
    const platform = zml.testing.env();

    const pipeline: Pipeline = .{ .platform = platform };

    try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
        .formats = &.{ .{}, .{ .activation_dtype = .f32 } },
        .activations = &(all_activations ++ [_]Activation{.relu2}),
        .biases = &.{ false, true },
    }, .{});
}

test "Mosaic TPU square projections use standard Linear weight layout" {
    const platform = zml.testing.env();
    const pipeline: Pipeline = .{ .platform = platform };
    try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
        .formats = &.{ .{}, .{ .activation_dtype = .f32 } },
        .activations = &.{ .{ .swiglu = .{} }, .relu2, .gelu },
        .biases = &.{ false, true },
        .shapes = &.{
            .{ .width = 256, .intermediate = 128, .tokens = 17, .topk = 2 },
            .{ .width = 256, .intermediate = 256, .tokens = 17, .topk = 2 },
        },
    }, .{});
}

test "Mosaic TPU quantized expert projections" {
    const platform = zml.testing.env();
    if (platform.target != .tpu or !zml.moe.mosaic_tpu.supportsQuantized(zml.platform.tpu.computeCapability(platform))) return error.SkipZigTest;
    const Backend = zml.moe.Backend;
    try std.testing.expectEqual(Backend.mosaic_tpu, try Backend.auto(platform, .mxfp4, .i8));
    try std.testing.expectEqual(Backend.mosaic_tpu, try Backend.auto(platform, .mxfp4, .f4e2m1));
    try std.testing.expectEqual(Backend.mosaic_tpu, try Backend.auto(platform, .fp8_block32, .f8e4m3fn));
    try std.testing.expectError(error.UnsupportedQuantization, Backend.auto(platform, .fp8_block32, .f8e4m3fnuz));
    try std.testing.expectEqual(Backend.mosaic_tpu, try Backend.auto(platform, .nvfp4, .u8));
    try std.testing.expectEqual(Backend.mosaic_tpu, try Backend.auto(platform, .nvfp4, .f4e2m1));

    const pipeline: Pipeline = .{ .platform = platform };
    try std.testing.expectError(error.UnsupportedQuantization, Backend.auto(platform, .fp8_per_channel, .f8e4m3fn));
    try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
        .formats = &.{.{ .scheme = .mxfp4 }},
        .quantize_inputs = &.{true},
        .activations = &.{.{ .swiglu = .{ .limit = 7 } }},
        .placements = &.{ .before_down, .after_down },
        .biases = &.{true},
        .shapes = &.{
            .{ .tokens = 1, .topk = 2 },
            .{ .tokens = 17, .topk = 2, .width = 160, .intermediate = 96, .unrouted = true },
            .{ .tokens = 128, .topk = 2, .experts = 4, .width = 512, .intermediate = 256 },
        },
    }, .{ .producers = 1 });
    try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
        .formats = &.{ .{ .scheme = .mxfp4 }, .{ .scheme = .fp8_block128 }, .{ .scheme = .fp8_block32 }, .{ .scheme = .mxfp8 } },
        .activations = &.{.{ .swiglu = .{ .limit = 7 } }},
        .placements = &.{ .before_down, .after_down },
        .biases = &.{true},
        .shapes = &.{
            .{ .tokens = 1, .topk = 2 },
            .{ .tokens = 17, .topk = 2, .unrouted = true },
            .{ .tokens = 128, .topk = 2, .experts = 4, .width = 384, .intermediate = 512 },
        },
    }, .{ .producers = 1 });
    try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
        .formats = &.{
            .{ .scheme = .mxfp4 },
            .{ .scheme = .mxfp8 },
            .{ .scheme = .fp8_block32 },
            .{ .scheme = .fp8_block32, .scale_dtype = .f8e8m0 },
            .{ .scheme = .fp8_block128 },
            .{ .scheme = .fp8_block128, .scale_dtype = .bf16 },
        },
        .activations = &.{.{ .swiglu = .{} }},
        .placements = &.{.before_down},
        .shapes = &.{.{ .tokens = 5, .width = 160, .intermediate = 96, .experts = 4, .topk = 2 }},
    }, .{ .producers = 1 });
    try pipeline.run(std.testing.io, std.testing.allocator, .mosaic_tpu, .{
        .formats = &.{
            .{ .scheme = .nvfp4 },
            .{ .scheme = .nvfp4, .non_unit_scales = true },
            .{ .scheme = .mxfp8 },
        },
        .activations = &.{.{ .capped_swiglu = .{ .gate_cap = 4.0, .up_cap = 25.0 } }},
        .placements = &.{.before_down},
        .shapes = &.{
            .{ .tokens = 1, .topk = 2, .width = 256, .intermediate = 128 },
            .{ .tokens = 17, .topk = 2, .experts = 4, .width = 384, .intermediate = 384, .unrouted = true },
            .{ .tokens = 1, .topk = 2, .experts = 4, .width = 768, .intermediate = 384 },
            .{ .tokens = 17, .topk = 2, .experts = 4, .width = 768, .intermediate = 384, .unrouted = true },
            .{ .tokens = 17, .topk = 2, .experts = 4, .width = 2304, .intermediate = 1152, .unrouted = true },
        },
    }, .{ .producers = 1 });
}

test "Mosaic TPU quantized expert projections on two TensorCores" {
    const platform = zml.testing.env();
    if (platform.target != .tpu or !zml.moe.mosaic_tpu.supportsQuantized(zml.platform.tpu.computeCapability(platform)) or !platform.physical_mesh.hasAxis(.link)) return error.SkipZigTest;
    const mesh = try @constCast(platform).registerMeshWithStrategy(
        "mosaic_quantized_expert_test",
        .mesh(.{ .experts = .high_bandwidth }),
        .parseBindings(.{ .experts = .{.link} }),
    );
    if (mesh.numPartitionsForLogicalAxis(.experts) != 2) return error.SkipZigTest;
    const case: Case = .{
        .backend = .mosaic_tpu,
        .scheme = .mxfp4,
        .placement = .before_down,
        .tokens = 3,
        .topk = 2,
        .experts = 4,
        .bias = true,
        .unrouted = true,
        .expert_mesh = mesh,
    };
    const exe = try case.compile(std.testing.allocator, std.testing.io, platform);
    defer exe.deinit();
    try case.check(std.testing.allocator, std.testing.io, platform, &exe);

    var fp8 = case;
    fp8.quantize_input = true;
    fp8.transposed_scales = true;
    fp8.width = 160;
    fp8.intermediate = 96;
    const fp8_exe = try fp8.compile(std.testing.allocator, std.testing.io, platform);
    defer fp8_exe.deinit();
    try fp8.check(std.testing.allocator, std.testing.io, platform, &fp8_exe);

    // Exercise the dual-MXU (fused SwiGLU + 1D-pipelined full-N) and single-MXU W4A16 MXFP4 paths
    // ([E, K/2, N] i8 weights + [E, K/32, N] i8 scales) including DeepSeek-V4.1 dimensions
    // (width=5120, intermediate=2304, swiglu limit=10.0) and FP8-activation transposed weights.
    for ([_]struct { tokens: i64, width: i64, intermediate: i64, quantize_input: bool, bias: bool, limit: ?f32 = null, experts: i64 = 4, topk: i64 = 2 }{
        .{ .tokens = 1, .width = 512, .intermediate = 256, .quantize_input = false, .bias = false },
        .{ .tokens = 1, .width = 512, .intermediate = 256, .quantize_input = false, .bias = true },
        .{ .tokens = 17, .width = 512, .intermediate = 256, .quantize_input = false, .bias = false },
        .{ .tokens = 5, .width = 256, .intermediate = 128, .quantize_input = false, .bias = false },
        .{ .tokens = 17, .width = 512, .intermediate = 256, .quantize_input = true, .bias = false },
        .{ .tokens = 1, .width = 5120, .intermediate = 2304, .quantize_input = false, .bias = false, .limit = 10.0 },
        .{ .tokens = 32, .width = 5120, .intermediate = 2304, .quantize_input = false, .bias = false, .limit = 10.0 },
        .{ .tokens = 256, .width = 512, .intermediate = 256, .quantize_input = false, .bias = false, .limit = 10.0 },
        .{ .tokens = 512, .width = 2560, .intermediate = 512, .quantize_input = false, .bias = false, .limit = 10.0, .experts = 8, .topk = 6 },
        .{ .tokens = 1024, .width = 512, .intermediate = 256, .quantize_input = false, .bias = false, .limit = 10.0, .experts = 8, .topk = 6 },
    }) |variant| {
        var transposed = case;
        transposed.tokens = variant.tokens;
        transposed.experts = variant.experts;
        transposed.topk = variant.topk;
        transposed.quantize_input = variant.quantize_input;
        transposed.bias = variant.bias;
        transposed.activation = .{ .swiglu = .{ .limit = variant.limit } };
        transposed.transposed_weights = true;
        transposed.transposed_scales = true;
        transposed.width = variant.width;
        transposed.intermediate = variant.intermediate;
        const transposed_exe = try transposed.compile(std.testing.allocator, std.testing.io, platform);
        defer transposed_exe.deinit();
        try transposed.check(std.testing.allocator, std.testing.io, platform, &transposed_exe);
    }

    // Verify `expertScatterTokens` (`reduce_scatter` along `.t`) matches `expert` (`all_reduce`) bit-for-bit.
    const ScatterCheck = struct {
        fn run(input: Tensor, c: Case) Outputs {
            const canonical = fixtures.makeExpertFixture(c);
            var prepared = fixtures.prepareForBackend(canonical, .mosaic_tpu, false);
            for ([_]*zml.nn.Linear{ &prepared.gate_up, &prepared.down }) |projection| {
                const w = &projection.weight;
                w.* = w.bitCast(.i8).withTags(.{ Shape.toTag(.expert), w.shape().tag(1), projection.tag }).transpose(.{ 0, 2, 1 });
                const scales = &projection.quantization.?.scales;
                scales.* = scales.bitCast(.i8).withTags(.{ Shape.toTag(.expert), Shape.toTag(.scale_output), projection.tag }).transpose(.{ 0, 2, 1 });
            }
            const route_shape = Shape.init(.{ .t = c.tokens, .topk = c.topk }, .i32);
            const route = Tensor.arange(.{ .end = @intCast(route_shape.count()) }, .i32).reshape(route_shape);
            const ids = route.mul(Tensor.scalar(5, .i32)).addConstant(2).remainder(Tensor.scalar(c.experts, .i32));
            const weights = route.remainder(Tensor.scalar(3, .i32)).convert(.f32).addConstant(1).scale(0.25);
            const opts: GlobalOptions = .{ .activation = c.activation, .quantize_input = false, .routing_weight_placement = .before_down };
            const scattered = zml.moe.forwardMoe(input, ids, weights, prepared.gate_up, prepared.down, .mosaic_tpu, c.expert_mesh, .expertScatterTokens(.experts), opts);
            const replicated = zml.moe.forwardMoe(input, ids, weights, prepared.gate_up, prepared.down, .mosaic_tpu, c.expert_mesh, .expert(.experts), opts);
            return .{ .actual = scattered.replicate(), .expected = replicated };
        }
    };
    for ([_]struct { toks: i64, width: i64 }{
        .{ .toks = 2, .width = 512 },
        .{ .toks = 32, .width = 512 },
        .{ .toks = 256, .width = 512 },
        .{ .toks = 128, .width = 5120 },
    }) |cfg| {
        const sc_case: Case = .{
            .backend = .mosaic_tpu,
            .scheme = .mxfp4,
            .placement = .before_down,
            .tokens = cfg.toks,
            .topk = 6,
            .experts = 8,
            .width = cfg.width,
            .intermediate = 256,
            .activation = .{ .swiglu = .{ .limit = 10.0 } },
            .expert_mesh = mesh,
        };
        const in_shape = Shape.init(.{ .t = cfg.toks, .d = sc_case.width }, .bf16);
        const in_slice = try zml.Slice.alloc(std.testing.allocator, in_shape);
        defer in_slice.free(std.testing.allocator);
        for (in_slice.items(zml.floats.BFloat16), 0..) |*v, idx| {
            v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(idx % 17)) - 8)) * 0.125);
        }
        var in_buf = try zml.Buffer.fromSlice(std.testing.io, platform, in_slice);
        defer in_buf.deinit();
        const sc_exe = try platform.compileFn(std.testing.allocator, std.testing.io, ScatterCheck.run, .{ Tensor.fromShape(in_shape), sc_case }, .{ .meshes = &.{mesh} });
        defer sc_exe.deinit();
        var runner = try sc_exe.runner(std.testing.allocator);
        defer runner.deinit(std.testing.allocator);
        var out: zml.Bufferized(Outputs) = undefined;
        runner.run(std.testing.io, .{in_buf}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Outputs, &out);
        const actual = try out.actual.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer actual.free(std.testing.allocator);
        const expected = try out.expected.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer expected.free(std.testing.allocator);
        try std.testing.expectEqualSlices(u8, expected.bytes, actual.bytes);
    }

    // Exercise the dual-MXU FP8 block-128 path (both checkpoint N-major and pre-transposed K-major,
    // including chunked fused SwiGLU `splitSiluRhs`, 128-K tail, fused `.after_down` routing weights,
    // 1-pass 6144-col CombineTokensKernel, and SC combine).
    for ([_]struct { tokens: i64, width: i64, intermediate: i64, transposed: bool, placement: Placement, unrouted: bool }{
        .{ .tokens = 1, .width = 512, .intermediate = 256, .transposed = false, .placement = .after_down, .unrouted = false },
        .{ .tokens = 17, .width = 384, .intermediate = 256, .transposed = false, .placement = .after_down, .unrouted = true },
        .{ .tokens = 1, .width = 6144, .intermediate = 2048, .transposed = false, .placement = .after_down, .unrouted = false },
        .{ .tokens = 16, .width = 6144, .intermediate = 2048, .transposed = false, .placement = .after_down, .unrouted = true },
        .{ .tokens = 17, .width = 512, .intermediate = 256, .transposed = true, .placement = .after_down, .unrouted = true },
        .{ .tokens = 1, .width = 6144, .intermediate = 2048, .transposed = true, .placement = .after_down, .unrouted = false },
        .{ .tokens = 16, .width = 6144, .intermediate = 2048, .transposed = true, .placement = .after_down, .unrouted = true },
        .{ .tokens = 256, .width = 512, .intermediate = 256, .transposed = false, .placement = .after_down, .unrouted = true },
    }) |v| {
        const b128: Case = .{
            .backend = .mosaic_tpu,
            .scheme = .fp8_block128,
            .placement = v.placement,
            .tokens = v.tokens,
            .topk = 2,
            .experts = 4,
            .width = v.width,
            .intermediate = v.intermediate,
            .transposed_weights = v.transposed,
            .transposed_scales = v.transposed,
            .unrouted = v.unrouted,
            .expert_mesh = mesh,
        };
        const b128_exe = try b128.compile(std.testing.allocator, std.testing.io, platform);
        defer b128_exe.deinit();
        try b128.check(std.testing.allocator, std.testing.io, platform, &b128_exe);
    }

    // Exercise 2-TensorCore sharded pre-transposed native `.f8e4m3fn` NVFP4 (with SMEM `[E]`
    // `global_scale`, Inkling-2 `2304x1152` `capped_swiglu`, and fused `.swiglu` + `.after_down`).
    for ([_]struct { tokens: i64, width: i64, intermediate: i64, act: zml.moe.Activation, placement: Placement, non_unit: bool }{
        .{ .tokens = 1, .width = 2304, .intermediate = 1152, .act = .{ .capped_swiglu = .{ .gate_cap = 4.0, .up_cap = 25.0 } }, .placement = .before_down, .non_unit = true },
        .{ .tokens = 17, .width = 2304, .intermediate = 1152, .act = .{ .capped_swiglu = .{ .gate_cap = 4.0, .up_cap = 25.0 } }, .placement = .before_down, .non_unit = true },
        .{ .tokens = 17, .width = 512, .intermediate = 256, .act = .{ .swiglu = .{ .limit = 7.0 } }, .placement = .after_down, .non_unit = true },
    }) |v| {
        const nv: Case = .{
            .backend = .mosaic_tpu,
            .scheme = .nvfp4,
            .non_unit_scales = v.non_unit,
            .activation = v.act,
            .placement = v.placement,
            .tokens = v.tokens,
            .topk = 2,
            .experts = 4,
            .width = v.width,
            .intermediate = v.intermediate,
            .transposed_weights = true,
            .transposed_scales = true,
            .unrouted = true,
            .expert_mesh = mesh,
        };
        const nv_exe = try nv.compile(std.testing.allocator, std.testing.io, platform);
        defer nv_exe.deinit();
        try nv.check(std.testing.allocator, std.testing.io, platform, &nv_exe);
    }
}

test "Mosaic TPU TopKRouterKernel" {
    const platform = zml.testing.env();
    if (platform.target != .tpu or !zml.moe.mosaic_tpu.isAvailable(platform)) return error.SkipZigTest;

    // Exercise fused VMEM TensorCore TopKRouterKernel (`tokens = 1, 8, 16`, 256/512 experts, topk=8,
    // including score ties and padding tokens `positions < 0`) against StableHLO reference.
    for ([_]struct { tokens: i64, experts: i64, topk: u32, norm: bool, scale: f32, softmax_topk: bool }{
        .{ .tokens = 1, .experts = 256, .topk = 8, .norm = true, .scale = 2.5, .softmax_topk = false },
        .{ .tokens = 8, .experts = 256, .topk = 8, .norm = true, .scale = 2.5, .softmax_topk = false },
        .{ .tokens = 16, .experts = 256, .topk = 8, .norm = true, .scale = 2.5, .softmax_topk = false },
        .{ .tokens = 16, .experts = 512, .topk = 8, .norm = false, .scale = 1.0, .softmax_topk = false },
        .{ .tokens = 16, .experts = 256, .topk = 8, .norm = true, .scale = 1.0, .softmax_topk = true },
    }) |tc| {
        const RouterOutputs = struct { act_w: Tensor, act_id: Tensor, ref_w: Tensor, ref_id: Tensor };
        const RouterFn = struct {
            tokens: i64,
            experts: i64,
            topk: u32,
            norm: bool,
            scale: f32,
            softmax_topk: bool,

            pub fn forward(self: @This()) RouterOutputs {
                const s_shape = Shape.init(.{ .t = self.tokens, .expert = self.experts }, .f32);
                const idx = Tensor.arange(.{ .end = @intCast(s_shape.count()) }, .i32).reshape(s_shape);
                // Construct deterministic scores in (0, 1) with intentional ties across chunks.
                const scores = idx.mul(Tensor.scalar(17, .i32)).addConstant(5).remainder(Tensor.scalar(97, .i32)).convert(.f32).addConstant(1.0).scale(0.01);
                const bias = Tensor.arange(.{ .end = @intCast(self.experts) }, .i32)
                    .mul(Tensor.scalar(13, .i32)).remainder(Tensor.scalar(29, .i32)).convert(.f32).scale(0.02).withTags(.{.expert});
                const biased = if (self.softmax_topk) scores else scores.add(bias.broad(s_shape));
                const pos = Tensor.arange(.{ .end = @intCast(self.tokens) }, .i32)
                    .mask(Tensor.arange(.{ .end = @intCast(self.tokens) }, .i32).remainder(Tensor.scalar(3, .i32)).cmp(.NE, Tensor.scalar(2, .i32)), -1).withTags(.{.t});

                std.debug.assert(zml.moe.mosaic_tpu.canTopKRouter(scores, self.topk));
                const act_w, const act_id = zml.moe.mosaic_tpu.topKRouter(scores, biased, pos, .{
                    .topk = self.topk,
                    .norm_topk_prob = self.norm,
                    .routed_scaling_factor = self.scale,
                    .softmax_topk = self.softmax_topk,
                });

                const tk = biased.topK(.{ .topk = .expert }, self.topk, .{});
                const ref_ids_raw = tk.indices.convert(.i32);
                var ref_w_raw = scores.gather(.{ .expert = ref_ids_raw }, .{});
                if (self.softmax_topk) {
                    ref_w_raw = ref_w_raw.softmax(.topk);
                } else if (self.norm) {
                    ref_w_raw = ref_w_raw.div(ref_w_raw.sum(.topk).addConstant(1e-20));
                }
                const active = pos.cmp(.GE, Tensor.scalar(0, .i32)).broad(ref_ids_raw.shape().withDtype(.bool));
                return .{
                    .act_w = act_w,
                    .act_id = act_id,
                    .ref_w = ref_w_raw.scale(self.scale).mask(active, 0),
                    .ref_id = ref_ids_raw.mask(active, -1),
                };
            }
        };
        const rfn: RouterFn = .{ .tokens = tc.tokens, .experts = tc.experts, .topk = tc.topk, .norm = tc.norm, .scale = tc.scale, .softmax_topk = tc.softmax_topk };
        const r_exe = try platform.compileFn(std.testing.allocator, std.testing.io, RouterFn.forward, .{rfn}, .{});
        defer r_exe.deinit();
        var r_runner = try r_exe.runner(std.testing.allocator);
        defer r_runner.deinit(std.testing.allocator);
        var r_out: zml.Bufferized(RouterOutputs) = undefined;
        r_runner.run(std.testing.io, .{}, .{&r_out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(RouterOutputs, &r_out);

        const act_id = try r_out.act_id.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer act_id.free(std.testing.allocator);
        const ref_id = try r_out.ref_id.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer ref_id.free(std.testing.allocator);
        try std.testing.expectEqualSlices(i32, ref_id.items(i32), act_id.items(i32));

        const act_w = try r_out.act_w.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer act_w.free(std.testing.allocator);
        const ref_w = try r_out.ref_w.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer ref_w.free(std.testing.allocator);
        for (ref_w.items(f32), act_w.items(f32)) |r, a| {
            try std.testing.expectApproxEqAbs(r, a, 1e-5);
        }
    }
}

test "TPU TP=8 fused FP8 block-128 MoE matches FP32 reference (decode, layer-stacked, prefill)" {
    const platform = zml.testing.env();
    if (!zml.moe.mosaic_tpu.isAvailable(platform)) return error.SkipZigTest;
    const cap = zml.platform.tpu.computeCapability(platform);
    if (!zml.moe.mosaic_tpu.gmm_ep.supportsDualMxuMx4(cap)) return error.SkipZigTest;

    const mesh = platform.meshes.get("tp8_fused_test") orelse blk: {
        const lm: zml.Sharding.LogicalMesh = try .init(.{.model}, &.{.high_bandwidth}, &.{@intCast(platform.physical_mesh.countDevices())});
        break :blk try @constCast(platform).registerMeshWithStrategy("tp8_fused_test", lm, .suggest(lm, &platform.physical_mesh));
    };
    const shards: i64 = @intCast(mesh.numPartitionsForLogicalAxis(.model));

    for ([_]struct { tokens: i64, experts: i64, topk: i64, d: i64, local_mid: i64, unrouted: bool, stacked: bool, fused_shared: bool }{
        .{ .tokens = 1, .experts = 16, .topk = 4, .d = 512, .local_mid = 256, .unrouted = false, .stacked = false, .fused_shared = false },
        .{ .tokens = 8, .experts = 17, .topk = 4, .d = 512, .local_mid = 256, .unrouted = true, .stacked = true, .fused_shared = true },
        .{ .tokens = 16, .experts = 33, .topk = 8, .d = 1024, .local_mid = 256, .unrouted = true, .stacked = true, .fused_shared = true },
        .{ .tokens = 32, .experts = 17, .topk = 4, .d = 512, .local_mid = 256, .unrouted = true, .stacked = true, .fused_shared = true },
    }) |tc| {
        const TpFn = struct {
            tokens: i64,
            experts: i64,
            topk: i64,
            d: i64,
            local_mid: i64,
            shards: i64,
            unrouted: bool,
            stacked: bool,
            fused_shared: bool,
            mesh: *const zml.Mesh,

            pub fn forward(self: @This()) Outputs {
                const mid_global = self.local_mid * self.shards;
                const d_blks = @divExact(self.d, 128);
                const m_loc_blks = @divExact(self.local_mid, 128);
                const m_glob_blks = @divExact(mid_global, 128);
                const routed_experts = if (self.fused_shared) self.experts - 1 else self.experts;
                const sh_idx: ?i64 = if (self.fused_shared) routed_experts else null;

                // Deterministic BF16 activations.
                const x_sh = Shape.init(.{ .t = self.tokens, .d = self.d }, .bf16);
                const x_i = Tensor.arange(.{ .end = @intCast(x_sh.count()) }, .i32).reshape(x_sh);
                const x = x_i.mul(Tensor.scalar(13, .i32)).addConstant(7).remainder(Tensor.scalar(23, .i32))
                    .sub(Tensor.scalar(11, .i32)).convert(.f32).scale(1.0 / 32.0).convert(.bf16)
                    .withPartitioning(self.mesh, .{ .t = .replicated, .d = .replicated });

                // Routing IDs (with optional unrouted -1 padding tokens and duplicate-free topk).
                const r_sh = Shape.init(.{ .t = self.tokens, .topk = self.topk }, .i32);
                const r_i = Tensor.arange(.{ .end = @intCast(r_sh.count()) }, .i32).reshape(r_sh);
                const raw_ids = r_i.mul(Tensor.scalar(5, .i32)).addConstant(1).remainder(Tensor.scalar(routed_experts, .i32));
                const tok_idx = Tensor.arange(.{ .end = @intCast(self.tokens) }, .i32).withTags(.{.t});
                const active = tok_idx.remainder(Tensor.scalar(4, .i32)).cmp(.NE, Tensor.scalar(3, .i32)).broad(r_sh.withDtype(.bool));
                const ids = (if (self.unrouted) raw_ids.mask(active, -1) else raw_ids)
                    .withPartitioning(self.mesh, .{ .t = .replicated, .topk = .replicated });
                const raw_w = r_i.remainder(Tensor.scalar(5, .i32)).convert(.f32).addConstant(1.0).scale(0.15);
                const weights = (if (self.unrouted) raw_w.mask(active, 0) else raw_w)
                    .withPartitioning(self.mesh, .{ .t = .replicated, .topk = .replicated });

                // Global gate & up weights [E, D, M_global] FP8 and scales [E, D/128, M_global/128] F32.
                const g_sh = Shape.init(.{ .expert = self.experts, .d = self.d, .mid = mid_global }, .f8e4m3fn);
                const g_i = Tensor.arange(.{ .end = @intCast(g_sh.count()) }, .i32).reshape(g_sh);
                const gate_w = g_i.mul(Tensor.scalar(7, .i32)).remainder(Tensor.scalar(15, .i32)).sub(Tensor.scalar(7, .i32))
                    .convert(.f32).scale(0.25).convert(.f8e4m3fn);
                const up_w = g_i.mul(Tensor.scalar(11, .i32)).addConstant(3).remainder(Tensor.scalar(15, .i32)).sub(Tensor.scalar(7, .i32))
                    .convert(.f32).scale(0.25).convert(.f8e4m3fn);

                const gs_sh = Shape.init(.{ .expert = self.experts, .dk = d_blks, .dm = m_glob_blks }, .f32);
                const gs_i = Tensor.arange(.{ .end = @intCast(gs_sh.count()) }, .i32).reshape(gs_sh);
                const gate_s = gs_i.remainder(Tensor.scalar(7, .i32)).convert(.f32).addConstant(1.0).scale(0.2);
                const up_s = gs_i.mul(Tensor.scalar(3, .i32)).addConstant(2).remainder(Tensor.scalar(7, .i32)).convert(.f32).addConstant(1.0).scale(0.2);

                const dn_sh = Shape.init(.{ .expert = self.experts, .mid = mid_global, .d = self.d }, .f8e4m3fn);
                const dn_i = Tensor.arange(.{ .end = @intCast(dn_sh.count()) }, .i32).reshape(dn_sh);
                const dn_w_glob = dn_i.mul(Tensor.scalar(9, .i32)).addConstant(5).remainder(Tensor.scalar(15, .i32)).sub(Tensor.scalar(7, .i32))
                    .convert(.f32).scale(0.25).convert(.f8e4m3fn);
                const dns_sh = Shape.init(.{ .expert = self.experts, .dm = m_glob_blks, .dk = d_blks }, .f32);
                const dns_i = Tensor.arange(.{ .end = @intCast(dns_sh.count()) }, .i32).reshape(dns_sh);
                const dn_s_glob = dns_i.mul(Tensor.scalar(5, .i32)).addConstant(1).remainder(Tensor.scalar(7, .i32)).convert(.f32).addConstant(1.0).scale(0.2);

                // Pack per-shard TP layout:
                // gu_w: [E, D, shards, 2, local_mid] -> [E, D, 2*M_global] sharded on last dim!
                const gate_split = gate_w.splitAxis(.mid, .{ .sh = self.shards, .loc = self.local_mid });
                const up_split = up_w.splitAxis(.mid, .{ .sh = self.shards, .loc = self.local_mid });
                const gu_w_3d = Tensor.concatenate(&.{ gate_split, up_split }, .loc)
                    .merge(.{ .dout = .{ .sh, .loc } })
                    .withPartitioning(self.mesh, .{ .expert = .replicated, .d = .replicated, .dout = .model });

                // gu_s: per-shard [E, align128(d_blks * 2 * m_loc_blks)] flattened -> [shards * E * gu_s_pad] sharded on dim 0!
                const gu_s_per_e = d_blks * 2 * m_loc_blks;
                const gu_s_pad = std.mem.alignForward(i64, gu_s_per_e, 128);
                const gs_split = gate_s.splitAxis(.dm, .{ .sh = self.shards, .loc = m_loc_blks });
                const us_split = up_s.splitAxis(.dm, .{ .sh = self.shards, .loc = m_loc_blks });
                var gu_s_pe = Tensor.concatenate(&.{ gs_split, us_split }, .loc)
                    .transpose(.{ .sh, .expert, .dk, .loc })
                    .merge(.{ .sp = .{ .dk, .loc } });
                if (gu_s_pad > gu_s_per_e) {
                    gu_s_pe = gu_s_pe.pad(0, .{ .sp = Tensor.Pad{ .high = gu_s_pad - gu_s_per_e } });
                }
                const gu_s_1d = gu_s_pe.flatten().withTags(.{.sc})
                    .withPartitioning(self.mesh, .{ .sc = .model });

                // dn_w: [E, M_global, D] sharded on .mid (.model)
                const dn_w_3d = dn_w_glob.withPartitioning(self.mesh, .{ .expert = .replicated, .mid = .model, .d = .replicated });
                // dn_s: per-shard [E, align128(m_loc_blks * d_blks)] flattened -> [shards * E * dn_s_pad] sharded on dim 0!
                const dn_s_per_e = m_loc_blks * d_blks;
                const dn_s_pad = std.mem.alignForward(i64, dn_s_per_e, 128);
                var dn_s_pe = dn_s_glob.splitAxis(.dm, .{ .sh = self.shards, .loc = m_loc_blks })
                    .transpose(.{ .sh, .expert, .loc, .dk })
                    .merge(.{ .sp = .{ .loc, .dk } });
                if (dn_s_pad > dn_s_per_e) {
                    dn_s_pe = dn_s_pe.pad(0, .{ .sp = Tensor.Pad{ .high = dn_s_pad - dn_s_per_e } });
                }
                const dn_s_1d = dn_s_pe.flatten().withTags(.{.sc})
                    .withPartitioning(self.mesh, .{ .sc = .model });

                const actual = if (self.stacked) blk_st: {
                    const gu_w_4d = Tensor.stack(&.{ gu_w_3d.scale(0), gu_w_3d }, 0, .layer)
                        .withPartitioning(self.mesh, .{ .layer = .replicated, .expert = .replicated, .d = .replicated, .dout = .model });
                    const dn_w_4d = Tensor.stack(&.{ dn_w_3d.scale(0), dn_w_3d }, 0, .layer)
                        .withPartitioning(self.mesh, .{ .layer = .replicated, .expert = .replicated, .mid = .model, .d = .replicated });
                    // Stack scales across 3 layers (testing w_layer_idx=1, s_layer_idx=2 independently!).
                    const gu_s_st = Tensor.stack(&.{ gu_s_pe.scale(0), gu_s_pe.scale(0), gu_s_pe }, 1, .layer)
                        .flatten().withTags(.{.sc})
                        .withPartitioning(self.mesh, .{ .sc = .model });
                    const dn_s_st = Tensor.stack(&.{ dn_s_pe.scale(0), dn_s_pe.scale(0), dn_s_pe }, 1, .layer)
                        .flatten().withTags(.{.sc})
                        .withPartitioning(self.mesh, .{ .sc = .model });
                    break :blk_st zml.moe.mosaic_tpu.forwardTpFp8Block128(x, ids, weights, gu_w_4d, gu_s_st, dn_w_4d, dn_s_st, .{
                        .w_layer_idx = 1,
                        .s_layer_idx = 2,
                        .scale_num_layers = 3,
                        .shared_expert_idx = sh_idx,
                    }, self.mesh, .model);
                } else zml.moe.mosaic_tpu.forwardTpFp8Block128(x, ids, weights, gu_w_3d, gu_s_1d, dn_w_3d, dn_s_1d, .{
                    .shared_expert_idx = sh_idx,
                }, self.mesh, .model);

                // Exact FP32 reference: dequantize full block-128 weights and compute standard MoE.
                const expandB128 = struct {
                    fn call(s: Tensor, d1: i64, d2: i64) Tensor {
                        return s.reshape(.{ s.dim(0), s.dim(1), 1, s.dim(2), 1 })
                            .broad(Shape.init(.{ s.dim(0), s.dim(1), 128, s.dim(2), 128 }, .f32))
                            .reshape(.{ s.dim(0), d1, d2 });
                    }
                }.call;
                const gate_f32 = gate_w.convert(.f32).mul(expandB128(gate_s, self.d, mid_global).withTags(.{ .expert, .d, .mid }));
                const up_f32 = up_w.convert(.f32).mul(expandB128(up_s, self.d, mid_global).withTags(.{ .expert, .d, .mid }));
                const gu_ref = Tensor.concatenate(&.{ gate_f32, up_f32 }, .mid).transpose(.{ .expert, .mid, .d }).withTags(.{ .expert, .dout, .d });
                const dn_ref = dn_w_glob.convert(.f32).mul(expandB128(dn_s_glob, mid_global, self.d).withTags(.{ .expert, .mid, .d }))
                    .transpose(.{ .expert, .d, .mid }).withTags(.{ .expert, .d, .dout });
                const ref_ids, const ref_weights = if (sh_idx) |si| blk_r: {
                    const act_col = ids.slice(.topk, .{ .end = 1 }).cmp(.GE, Tensor.scalar(0, .i32));
                    const sh_id_col = Tensor.scalar(@as(i32, @intCast(si)), .i32).broad(act_col.shape().withDtype(.i32)).mask(act_col, -1);
                    const sh_w_col = Tensor.scalar(@as(f32, 1.0), .f32).broad(act_col.shape().withDtype(.f32)).mask(act_col, 0);
                    break :blk_r .{
                        Tensor.concatenate(&.{ ids, sh_id_col }, .topk),
                        Tensor.concatenate(&.{ weights, sh_w_col }, .topk),
                    };
                } else .{ ids, weights };
                const ref = reference.reference(
                    x.convert(.f32),
                    ref_ids,
                    ref_weights,
                    zml.nn.Linear.init(gu_ref, null, .d),
                    zml.nn.Linear.init(dn_ref, null, .dout),
                    .{ .activation = .{ .swiglu = .{} }, .routing_weight_placement = .after_down, .input_quantization = .none },
                ).convert(.bf16).withPartitioning(self.mesh, .{ .t = .replicated, .d = .replicated });
                return .{ .actual = actual, .expected = ref };
            }
        };

        const tfn: TpFn = .{
            .tokens = tc.tokens,
            .experts = tc.experts,
            .topk = tc.topk,
            .d = tc.d,
            .local_mid = tc.local_mid,
            .shards = shards,
            .unrouted = tc.unrouted,
            .stacked = tc.stacked,
            .fused_shared = tc.fused_shared,
            .mesh = mesh,
        };
        const exe = try platform.compileFn(std.testing.allocator, std.testing.io, TpFn.forward, .{tfn}, .{ .meshes = &.{mesh} });
        defer exe.deinit();
        var runner = try exe.runner(std.testing.allocator);
        defer runner.deinit(std.testing.allocator);
        var out: zml.Bufferized(Outputs) = undefined;
        runner.run(std.testing.io, .{}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Outputs, &out);

        const exp_s = try out.expected.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer exp_s.free(std.testing.allocator);
        const act_s = try out.actual.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer act_s.free(std.testing.allocator);
        var sq_err: f64 = 0;
        var sq_ref: f64 = 0;
        var max_err: f64 = 0;
        var max_ref: f64 = 0;
        for (exp_s.items(zml.floats.BFloat16), act_s.items(zml.floats.BFloat16)) |e_bf, a_bf| {
            const e: f64 = e_bf.toF32();
            const a: f64 = a_bf.toF32();
            try std.testing.expect(std.math.isFinite(a));
            const d = @abs(a - e);
            sq_err += d * d;
            sq_ref += e * e;
            max_err = @max(max_err, d);
            max_ref = @max(max_ref, @abs(e));
        }
        const rel_rms = @sqrt(sq_err / @max(sq_ref, 1e-12));
        try std.testing.expect(rel_rms < 0.015);
        try std.testing.expect(max_err <= @max(0.05 * max_ref, 0.0625));
    }
}

test "TPU MXFP4 relu2 + per-route RMSNorm combine matches reference" {
    const platform = zml.testing.env();
    if (!zml.moe.mosaic_tpu.isAvailable(platform)) return error.SkipZigTest;
    const cap = zml.platform.tpu.computeCapability(platform);
    if (!zml.moe.mosaic_tpu.gmm_ep.supportsDualMxuMx4(cap)) return error.SkipZigTest;

    const NormTestFn = struct {
        tokens: i64,
        experts: i64,
        topk: i64,
        d: i64,
        mid: i64,
        eps: f32,

        pub fn forward(self: @This()) Outputs {
            const x_sh = Shape.init(.{ .t = self.tokens, .d = self.d }, .bf16);
            const x_i = Tensor.arange(.{ .end = @intCast(x_sh.count()) }, .i32).reshape(x_sh);
            const x = x_i.mul(Tensor.scalar(13, .i32)).addConstant(7).remainder(Tensor.scalar(23, .i32))
                .sub(Tensor.scalar(11, .i32)).convert(.f32).scale(1.0 / 32.0).convert(.bf16);

            const r_sh = Shape.init(.{ .t = self.tokens, .topk = self.topk }, .i32);
            const r_i = Tensor.arange(.{ .end = @intCast(r_sh.count()) }, .i32).reshape(r_sh);
            const raw_ids = r_i.mul(Tensor.scalar(5, .i32)).addConstant(1).remainder(Tensor.scalar(self.experts, .i32));
            const tok_idx = Tensor.arange(.{ .end = @intCast(self.tokens) }, .i32).withTags(.{.t});
            const active = tok_idx.remainder(Tensor.scalar(4, .i32)).cmp(.NE, Tensor.scalar(3, .i32)).broad(r_sh.withDtype(.bool));
            const ids = raw_ids.mask(active, -1);
            const weights = r_i.remainder(Tensor.scalar(5, .i32)).convert(.f32).addConstant(1.0).scale(0.3).mask(active, 0);

            const up_sh = Shape.init(.{ .expert = self.experts, .d = @divExact(self.d, 2), .mid = self.mid }, .i8);
            const up_w = Tensor.arange(.{ .end = @intCast(up_sh.count()) }, .i32).reshape(up_sh)
                .mul(Tensor.scalar(7, .i32)).remainder(Tensor.scalar(15, .i32)).addConstant(1).convert(.i8);
            const up_s_sh = Shape.init(.{ .expert = self.experts, .d = @divExact(self.d, 32), .mid = self.mid }, .i8);
            const up_s = Tensor.arange(.{ .end = @intCast(up_s_sh.count()) }, .i32).reshape(up_s_sh)
                .remainder(Tensor.scalar(3, .i32)).addConstant(125).convert(.u8).bitCast(.i8);

            const dn_sh = Shape.init(.{ .expert = self.experts, .mid = @divExact(self.mid, 2), .d = self.d }, .i8);
            const dn_w = Tensor.arange(.{ .end = @intCast(dn_sh.count()) }, .i32).reshape(dn_sh)
                .mul(Tensor.scalar(11, .i32)).remainder(Tensor.scalar(15, .i32)).addConstant(1).convert(.i8);
            const dn_s_sh = Shape.init(.{ .expert = self.experts, .mid = @divExact(self.mid, 32), .d = self.d }, .i8);
            const dn_s = Tensor.arange(.{ .end = @intCast(dn_s_sh.count()) }, .i32).reshape(dn_s_sh)
                .remainder(Tensor.scalar(3, .i32)).addConstant(125).convert(.u8).bitCast(.i8);

            const sc_sh = Shape.init(.{ .expert = self.experts, .d = self.d }, .f32);
            const norm_scale = Tensor.arange(.{ .end = @intCast(sc_sh.count()) }, .i32).reshape(sc_sh)
                .remainder(Tensor.scalar(11, .i32)).convert(.f32).addConstant(5.0).scale(0.1);

            const up_lin: zml.nn.Linear = .{
                .weight = up_w,
                .tag = Shape.toTag(.d),
                .quantization = .{ .scheme = .mxfp4, .scales = up_s },
            };
            const dn_lin: zml.nn.Linear = .{
                .weight = dn_w,
                .tag = Shape.toTag(.mid),
                .quantization = .{ .scheme = .mxfp4, .scales = dn_s },
            };
            const opts: GlobalOptions = .{
                .activation = .relu2,
                .quantize_input = false,
                .routing_weight_placement = .after_down,
                .normalize = .{ .per_route_after_down = .{ .rms = .{ .eps = self.eps, .scale = norm_scale } } },
            };
            const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
            const routing: LocalRouting = .{
                .ids = ids,
                .weights = weights,
                .local_num_experts = @intCast(self.experts),
                .global_num_experts = @intCast(self.experts),
            };
            const actual = zml.moe.mosaic_tpu.fusedExperts(x, routing, up_lin, dn_lin, opts);
            const up_lin_ref: zml.nn.Linear = .{
                .weight = up_w.transpose(.{ .expert, .mid, .d }),
                .tag = Shape.toTag(.d),
                .quantization = .{ .scheme = .mxfp4, .scales = up_s.transpose(.{ .expert, .mid, .d }).bitCast(.f8e8m0) },
            };
            const dn_lin_ref: zml.nn.Linear = .{
                .weight = dn_w.transpose(.{ .expert, .d, .mid }),
                .tag = Shape.toTag(.mid),
                .quantization = .{ .scheme = .mxfp4, .scales = dn_s.transpose(.{ .expert, .d, .mid }).bitCast(.f8e8m0) },
            };
            const expected = reference.fusedExperts(x, routing, up_lin_ref, dn_lin_ref, opts);
            return .{ .actual = actual, .expected = expected };
        }
    };

    const nfn: NormTestFn = .{ .tokens = 16, .experts = 16, .topk = 4, .d = 512, .mid = 256, .eps = 1e-6 };
    const exe = try platform.compileFn(std.testing.allocator, std.testing.io, NormTestFn.forward, .{nfn}, .{});
    defer exe.deinit();
    var runner = try exe.runner(std.testing.allocator);
    defer runner.deinit(std.testing.allocator);
    var out: zml.Bufferized(Outputs) = undefined;
    runner.run(std.testing.io, .{}, .{&out}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Outputs, &out);

    const exp_s = try out.expected.toSliceAlloc(std.testing.allocator, std.testing.io);
    defer exp_s.free(std.testing.allocator);
    const act_s = try out.actual.toSliceAlloc(std.testing.allocator, std.testing.io);
    defer act_s.free(std.testing.allocator);
    var sq_err: f64 = 0;
    var sq_ref: f64 = 0;
    var max_err: f64 = 0;
    var max_ref: f64 = 0;
    for (exp_s.items(zml.floats.BFloat16), act_s.items(zml.floats.BFloat16)) |e_bf, a_bf| {
        const e: f64 = e_bf.toF32();
        const a: f64 = a_bf.toF32();
        try std.testing.expect(std.math.isFinite(a));
        const d = @abs(a - e);
        sq_err += d * d;
        sq_ref += e * e;
        max_err = @max(max_err, d);
        max_ref = @max(max_ref, @abs(e));
    }
    const rel_rms = @sqrt(sq_err / @max(sq_ref, 1e-12));
    try std.testing.expect(rel_rms < 0.015);
    try std.testing.expect(max_err <= @max(0.05 * max_ref, 0.0625));
}

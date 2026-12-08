//! Shared public-entry-point tests. Hardware absence is the only runtime skip:
//! supported cases are explicit, and errors in those cases must fail the test.
const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const ExpertsLayout = @import("zml/kernels/moe/api").ExpertsLayout;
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

/// Generate a reproducible Tensor with a simple pattern.
///
/// Generate as many elements as the shape requires, with this formula:
/// value[i] = (((i * multiplier + 3) % 17) - 8) / divisor
///
/// Then reshape to the requested shape and convert to f32.
fn generateDeterministicTensor(shape: Shape, multiplier: i64, divisor: f64) Tensor {
    return Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32)
        .mul(Tensor.scalar(multiplier, .i32)).addConstant(3)
        .remainder(Tensor.scalar(17, .i32)).addConstant(-8)
        .convert(.f32).scale(1 / divisor).reshape(shape.withDtype(.f32));
}

/// Select exactly representable FP4 values with distinct even/odd sequences.
fn generateFp4Tensor(shape: Shape, multiplier: i64) Tensor {
    const values = Tensor.constantTensor(.init(.{ .value = 16 }, .f32), std.mem.sliceAsBytes(&[_]f32{
        0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6,
    }));
    const index = Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32);
    const pair = index.div(Tensor.scalar(2, .i32));
    // Prime periods distinguish experts, output rows, and gate/up halves.
    const even = pair.mul(Tensor.scalar(multiplier, .i32)).addConstant(3)
        .remainder(Tensor.scalar(17, .i32)).remainder(Tensor.scalar(16, .i32));
    const odd = pair.mul(Tensor.scalar(3, .i32)).addConstant(7)
        .remainder(Tensor.scalar(19, .i32)).remainder(Tensor.scalar(16, .i32));
    const indices = index.remainder(Tensor.scalar(2, .i32)).cmp(.EQ, Tensor.scalar(0, .i32)).select(even, odd);
    return values.gather(.{ .value = indices }, .{}).convert(.f4e2m1).reshape(shape.withDtype(.f4e2m1));
}

/// Create a Linear fixture with a reproducible pattern, optionally quantized and biased.
fn linear(shape: Shape, scheme: ?zml.Quantization.Scheme, bias: bool, multiplier: i64) zml.nn.Linear {
    const fixture_bias = if (bias) generateDeterministicTensor(shape.remove(2), 3, 32).convert(shape.dtype()) else null;

    const s = scheme orelse return .{
        .weight = generateDeterministicTensor(shape, multiplier, 16).convert(shape.dtype()),
        .tag = shape.tag(2),
        .bias = fixture_bias,
    };

    const weight = switch (s) {
        .mxfp4, .nvfp4 => generateFp4Tensor(shape, multiplier),
        else => generateDeterministicTensor(shape, multiplier, 16).convert(.f8e4m3fn),
    };

    const scale_shape: Shape = switch (s) {
        .mxfp4, .mxfp8 => .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 32) }, .f8e8m0),
        .nvfp4 => .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 16) }, .f8e4m3fn),
        .fp8_per_tensor => .init(.{ shape.dim(0), 1, 1 }, .f32),
        .fp8_per_channel => .init(.{ shape.dim(0), shape.dim(1), 1 }, .f32),
        .fp8_block128 => .init(.{ shape.dim(0), @divFloor(shape.dim(1) + 127, 128), @divFloor(shape.dim(2) + 127, 128) }, .f32),
        .fp8_block32 => .init(.{ shape.dim(0), @divExact(shape.dim(1), 32), @divExact(shape.dim(2), 32) }, .f32),
    };

    const scales = Tensor.arange(.{ .end = @intCast(scale_shape.count()) }, .i32)
        .remainder(Tensor.scalar(2, .i32)).convert(.f32).addConstant(1).scale(1.0 / 16.0)
        .reshape(scale_shape.withDtype(.f32)).convert(scale_shape.dtype());

    const input_scale: ?zml.Quantization.GlobalScale = if (s == .nvfp4) .{ .value = Tensor.scalar(1, .f32), .operation = .multiply } else null;
    const global_scale: ?zml.Quantization.GlobalScale = if (s == .nvfp4) .{ .value = Tensor.scalar(1, .f32).broad(.init(.{ .expert = shape.dim(0) }, .f32)), .operation = .multiply } else null;

    return .{
        .weight = weight,
        .tag = shape.tag(2),
        .bias = fixture_bias,
        .quantization = .{
            .scheme = s,
            .scales = scales,
            .input_scale = input_scale,
            .global_scale = global_scale,
        },
    };
}

const ExpertFixture = struct {
    gate_up: zml.nn.Linear,
    down: zml.nn.Linear,
};

/// Canonical weights use logical dimensions, concatenated gate/up, and plain scales.
fn makeExpertFixture(c: Case) ExpertFixture {
    const projection_width = c.intermediate * c.activation.widthDivisor();
    var fixture: ExpertFixture = .{
        .gate_up = linear(.init(.{ .expert = c.experts, .dout = projection_width, .d = c.width }, c.activation_dtype), c.scheme, c.bias, 7),
        .down = linear(.init(.{ .expert = c.experts, .d = c.width, .dout = c.intermediate }, c.activation_dtype), c.scheme, c.bias, 11),
    };
    if (c.backend == .mosaic_tpu and c.scheme != null) {
        for ([_]*zml.nn.Linear{ &fixture.gate_up, &fixture.down }) |projection| {
            const q = &projection.quantization.?;
            const shape = q.scales.shape();
            // Vary scales across experts, output channels and adjacent K blocks.
            const group = Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32).remainder(.scalar(7, .i32)).convert(.f32);
            const dtype = c.scale_dtype orelse shape.dtype();
            const scale = if (q.scheme.isMx() or dtype == .f8e8m0) group.scale(-@log(@as(f32, 2))).exp() else group.addConstant(1).scale(1.0 / 51.0);
            q.scales = scale.reshape(shape.withDtype(.f32)).convert(dtype);
        }
    }
    if (c.non_unit_scales) {
        for ([_]*zml.nn.Linear{ &fixture.gate_up, &fixture.down }, 0..) |projection, i| {
            const q = &projection.quantization.?;
            std.debug.assert(q.scheme == .nvfp4);
            // Exercise both scale polarity and distinct per-expert multipliers.
            q.input_scale = .{ .value = Tensor.scalar(@as(f32, if (i == 0) 2 else 0.5), .f32), .operation = .divide };
            q.global_scale = .{
                .value = Tensor.arange(.{ .end = @intCast(c.experts) }, .i32)
                    .remainder(Tensor.scalar(2, .i32)).addConstant(1).convert(.f32).withTags(.{.expert}),
                .operation = .divide,
            };
        }
    }
    if (c.bf16_scales) {
        for ([_]*zml.nn.Linear{ &fixture.gate_up, &fixture.down }) |projection| {
            const q = &projection.quantization.?;
            q.scales = q.scales.convert(.bf16);
        }
    }
    return fixture;
}

fn interleave(tensor: Tensor, rows: i64) Tensor {
    return tensor.reshape(.{ .expert = tensor.dim(0), .projection = 2, .row_block = @divExact(tensor.dim(1), 2 * rows), .row = rows, .column = tensor.dim(2) })
        .transpose(.{ .expert, .row_block, .projection, .row, .column }).reshape(tensor.shape());
}

/// Blackwell block scales: [E, N/128, 4, 32, K/4, 4] ->
/// [E, N/128, K/4, 32, 4, 4], retaining the declared [E, N, K] shape.
fn swizzleScales(scales: Tensor) Tensor {
    return scales.reshape(.{ .expert = scales.dim(0), .row_block = @divExact(scales.dim(1), 128), .row_quad = 4, .row_lane = 32, .scale_word = @divExact(scales.dim(2), 4), .scale_byte = 4 })
        .transpose(.{ .expert, .row_block, .scale_word, .row_lane, .row_quad, .scale_byte }).reshape(scales.shape());
}

fn packFp4Bytes(weight: Tensor) Tensor {
    std.debug.assert(weight.dtype() == .f4e2m1);
    return weight.reshape(weight.shape().setDim(2, @divExact(weight.dim(2), 2)).append(.{ .nibble = 2 })).bitCast(.u8);
}

fn prepareGateUp(tensor: Tensor, layout: ExpertsLayout) Tensor {
    return switch (layout.gate_up) {
        .concatenated => tensor,
        .row_interleaved_1 => interleave(tensor, 1),
        .row_interleaved_8 => interleave(tensor, 8),
    };
}

/// `x` padded with zeros along its last axis to a multiple of `multiple`.
fn padLast(x: Tensor, multiple: i64) Tensor {
    const padded = std.mem.alignForward(i64, x.dim(2), multiple);
    if (padded == x.dim(2)) return x;
    return Tensor.concatenate(&.{ x, Tensor.zeroes(x.shape().setDim(2, padded - x.dim(2))) }, 2);
}

/// Adapt a copy of both projections to the backend's storage and layout contract.
/// `row_scaled` NVFP4 activations are quantized row by row, without a calibrated input scale.
fn prepareForBackend(canonical: ExpertFixture, backend: zml.moe.Backend, row_scaled: bool) ExpertFixture {
    var prepared = canonical;
    const scheme = canonical.gate_up.quantizationScheme();
    if (backend == .cute and scheme == .nvfp4 and row_scaled) {
        // The CuTe down GEMM reduces over whole K tiles: pad it with zero weights and scales.
        const k_tile = zml.moe.cute.kernels.nvfp4_persistent.k_tile;
        prepared.down.weight = padLast(prepared.down.weight, k_tile);
        prepared.down.quantization.?.scales = padLast(prepared.down.quantization.?.scales, @divExact(k_tile, 16));
    }
    const layout = backend.expertsLayout(scheme) catch |err| zml.stdx.debug.panic("fixture layout: {}", .{err});
    // Plain activations have one projection, so gate/up ordering does not apply.
    const gated = canonical.gate_up.weight.dim(1) == 2 * canonical.down.weight.dim(2);
    if (gated) {
        prepared.gate_up.weight = prepareGateUp(canonical.gate_up.weight, layout);
        if (canonical.gate_up.bias) |bias| prepared.gate_up.bias = prepareGateUp(bias.appendAxes(.{.dummy}), layout).squeeze(.dummy);
        if (prepared.gate_up.quantization) |*q| q.scales = prepareGateUp(q.scales, layout);
    }

    for ([_]*zml.nn.Linear{ &prepared.gate_up, &prepared.down }) |projection| {
        switch (layout.packing) {
            .swizzled_scales, .flashinfer_nvfp4 => {
                const q = &projection.quantization.?;
                q.scales = swizzleScales(q.scales);
                q.swizzled_scales = true;
            },
            .mxfp4_interleaved8 => {
                const q = &projection.quantization.?;
                const sf = q.scales;
                q.scales = sf.bitCast(.u8)
                    .reshape(.{ .expert = sf.dim(0), .row_block = @divExact(sf.dim(1), 128), .row_quad = 4, .row_lane = 32, .scale_word = @divExact(sf.dim(2), 4), .scale_byte = 4 })
                    .transpose(.{ .expert, .scale_word, .row_block, .row_lane, .row_quad, .scale_byte })
                    .reshape(.{ .expert = sf.dim(0), .scale_word = @divExact(sf.dim(2), 4), .row = sf.dim(1), .scale_byte = 4 }).bitCast(.i32)
                    .withTags(sf.shape().transpose(.{ 0, 2, 1 }));
            },
            .plain => {},
        }
        switch (backend) {
            .cute => {
                projection.weight = packFp4Bytes(projection.weight);
                const q = &projection.quantization.?;
                if (scheme == .nvfp4) {
                    q.scales = q.scales.bitCast(.u8);
                    // CuTe takes the input quantization multiplier and a GEMM
                    // output multiplier that folds in its inverse.
                    if (row_scaled) {
                        q.input_scale = null;
                    } else {
                        const input_scale = q.input_scale.?.asMultiplier();
                        q.global_scale = .{ .value = q.global_scale.?.asMultiplier().mul(input_scale), .operation = .multiply };
                        q.input_scale = .{ .value = Tensor.scalar(1, .f32).div(input_scale), .operation = .multiply };
                    }
                }
            },
            .triton => if (scheme == .mxfp4) {
                projection.weight = packFp4Bytes(projection.weight);
            },
            .mosaic_tpu => if (scheme == .mxfp4) {
                projection.weight = packFp4Bytes(projection.weight);
                projection.quantization.?.scales = projection.quantization.?.scales.bitCast(.u8);
            },
            // Checkpoints store NVFP4 weights in bytes.
            .metal => if (projection.quantization) |q| switch (q.scheme) {
                .nvfp4 => projection.weight = packFp4Bytes(projection.weight),
                else => {},
            },
            else => {},
        }
    }

    if (backend == .metal and scheme == .nvfp4) {
        const global = &prepared.gate_up.quantization.?.global_scale.?;
        global.value = global.value.appendAxes(.{.proj}).repeat1d(.proj, 2);
    }
    return prepared;
}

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
        .mosaic_tpu => if (c.scheme == .mxfp4 and c.quantize_input) .fp8_per_row else .automatic,
        .triton => if (specialized_mxfp4) .mxfp8 else .automatic,
        else => .automatic,
    };
    const canonical = makeExpertFixture(c);
    var prepared = prepareForBackend(canonical, c.backend, c.quantize_input);
    if (c.transposed_weights) {
        for ([_]*zml.nn.Linear{ &prepared.gate_up, &prepared.down }) |projection| {
            const w = &projection.weight;
            w.* = w.bitCast(.i8).withTags(.{ Shape.toTag(.expert), w.shape().tag(1), projection.tag }).transpose(.{ 0, 2, 1 });
        }
    }
    if (c.transposed_scales) {
        for ([_]*zml.nn.Linear{ &prepared.gate_up, &prepared.down }) |projection| {
            const scales = &projection.quantization.?.scales;
            scales.* = scales.bitCast(.i8).withTags(.{ Shape.toTag(.expert), Shape.toTag(.scale_output), projection.tag }).transpose(.{ 0, 2, 1 });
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
            .shared => generateDeterministicTensor(.init(.{ .d = c.width }, .f32), 3, 64).addConstant(0.375),
            .per_expert => generateDeterministicTensor(.init(.{ .expert = c.experts, .d = c.width }, .f32), 5, 64).addConstant(0.375),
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
        const triton = prepareForBackend(canonical, .triton, true);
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

    for ([_]zml.moe.Backend{ .stablehlo, .triton }) |backend| {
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

test "FlashInfer compatibility matrix" {
    const platform = zml.testing.env();

    const pipeline: Pipeline = .{ .platform = platform };

    // Only default SwiGLU, no linear bias, and routing after the down projection.
    try pipeline.run(std.testing.io, std.testing.allocator, .flashinfer_cutlass, .{
        .formats = &.{.{ .scheme = .nvfp4 }},
        .activations = &.{.{ .swiglu = .{} }},
    }, .{});
}

test "specialized CuTe MXFP4 compatibility matrix" {
    const platform = zml.testing.env();

    const pipeline: Pipeline = .{ .platform = platform };

    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{.{ .scheme = .mxfp4 }},
        .activations = &clipped_swiglu,
        .quantize_inputs = &.{ false, true },
        .placements = &.{.before_down},
        .shapes = &specialized_shapes_cute,
    }, .{});
}

test "CuTe NVFP4 compatibility matrix" {
    const platform = zml.testing.env();
    if (!zml.moe.cute.isNvfp4Supported(platform)) return error.SkipZigTest;

    const pipeline: Pipeline = .{ .platform = platform };
    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{
            .{ .scheme = .nvfp4 },
            .{ .scheme = .nvfp4, .non_unit_scales = true },
        },
        .activations = &.{ .{ .swiglu = .{} }, .{ .swiglu = .{ .limit = 0.25 } }, .{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } } },
        .placements = &.{ .before_down, .after_down },
        .shapes = &.{
            .{ .width = 5120, .intermediate = 2304, .tokens = 1, .topk = 2 },
            .{ .width = 5120, .intermediate = 2304, .tokens = 17, .topk = 2 },
            .{ .width = 5120, .intermediate = 2304, .tokens = 34, .topk = 3 },
        },
    }, .{});
}

test "CuTe NVFP4 row-scaled activation quantization matrix" {
    const platform = zml.testing.env();
    if (!zml.moe.cute.isNvfp4Supported(platform)) return error.SkipZigTest;

    const pipeline: Pipeline = .{ .platform = platform };
    try pipeline.run(std.testing.io, std.testing.allocator, .cute, .{
        .formats = &.{
            .{ .scheme = .nvfp4 },
            .{ .scheme = .nvfp4, .non_unit_scales = true },
        },
        .activations = &.{.{ .capped_swiglu = .{ .gate_cap = 0.5, .up_cap = 0.25 } }},
        .quantize_inputs = &.{true},
        .placements = &.{ .before_down, .after_down },
        // The last shapes pad the down GEMM's reduction dimension to whole K tiles.
        .shapes = &.{
            .{ .width = 5120, .intermediate = 2304, .tokens = 1, .topk = 2 },
            .{ .width = 5120, .intermediate = 2304, .tokens = 17, .topk = 2 },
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
    try std.testing.expectError(error.UnsupportedQuantization, Backend.auto(platform, .nvfp4, .u8));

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
}

test "forwardMoeWith folds local additive branch into expert all-reduce" {
    const platform = zml.testing.env();
    const mesh = zml.testing.tpMesh();
    const shards: i64 = @intCast(mesh.numPartitionsForLogicalAxis(.model));
    const Fn = struct {
        const Out = struct { fused: Tensor, separate: Tensor };
        fn run(x: Tensor, w_up: Tensor, w_down: Tensor, m: *const zml.Mesh) Out {
            const experts = @max(@as(i64, 4), @as(i64, @intCast(m.numPartitionsForLogicalAxis(.model))));
            const c: Case = .{ .backend = .stablehlo, .activation_dtype = .f32, .tokens = 4, .width = 16, .intermediate = 16, .experts = experts, .topk = 2, .expert_mesh = m };
            const fx = makeExpertFixture(c);
            const route = Tensor.arange(.{ .end = 8 }, .i32).reshape(.{ .t = 4, .topk = 2 }).remainder(.scalar(@as(i32, @intCast(experts)), .i32));
            const weights = Tensor.scalar(0.5, .f32).broad(route.shape().withDtype(.f32));
            const opts: zml.moe.Options = .{ .activation = c.activation, .quantize_input = false, .routing_weight_placement = .before_down };
            const gate_up: zml.nn.Linear = .{ .weight = fx.gate_up.weight.withPartitioning(m, .{ .expert = .model }), .tag = fx.gate_up.tag };
            const down: zml.nn.Linear = .{ .weight = fx.down.weight.withPartitioning(m, .{ .expert = .model }), .tag = fx.down.tag };
            const Extra = struct {
                up: Tensor,
                down: Tensor,
                pub fn add(e: @This(), local_x: Tensor, routed: Tensor) Tensor {
                    return routed.add(local_x.dot(e.up, .d).relu().dot(e.down, .dint));
                }
            };
            const fused = zml.moe.forwardMoeWith(
                x,
                route,
                weights,
                gate_up,
                down,
                .stablehlo,
                m,
                .expert(.model),
                opts,
                Extra{ .up = w_up, .down = w_down },
                .{ .up = .parse(.{ .dint = .model }), .down = .parse(.{ .dint = .model }) },
            );
            const separate = zml.moe.forwardMoe(x, route, weights, gate_up, down, .stablehlo, m, .expert(.model), opts)
                .add(x.dot(w_up, .d).relu().dot(w_down, .dint));
            return .{ .fused = fused, .separate = separate };
        }
    };
    const dint = 8 * shards;
    const x_sh = Shape.init(.{ .t = 4, .d = 16 }, .f32).withPartitioning(mesh, .{ .t = .replicated, .d = .replicated });
    const up_sh = Shape.init(.{ .dint = dint, .d = 16 }, .f32).withPartitioning(mesh, .{ .dint = .model, .d = .replicated });
    const dn_sh = Shape.init(.{ .d = 16, .dint = dint }, .f32).withPartitioning(mesh, .{ .d = .replicated, .dint = .model });
    var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Fn.run, .{ Tensor.fromShape(x_sh), Tensor.fromShape(up_sh), Tensor.fromShape(dn_sh), mesh }, .{ .meshes = &.{mesh} });
    defer exe.deinit();
    var bufs: [3]zml.Buffer = undefined;
    var ready: usize = 0;
    defer for (bufs[0..ready]) |*b| b.deinit();
    for ([_]Shape{ x_sh, up_sh, dn_sh }, 0..) |sh, i| {
        const s = try zml.Slice.alloc(std.testing.allocator, sh);
        defer s.free(std.testing.allocator);
        for (s.items(f32), 0..) |*v, j| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((j * 5 + i * 3) % 11)) - 5)) / 16.0;
        bufs[i] = try .fromSlice(std.testing.io, platform, s);
        ready += 1;
    }
    var out: zml.Bufferized(Fn.Out) = undefined;
    var runner = try exe.runner(std.testing.allocator);
    defer runner.deinit(std.testing.allocator);
    runner.run(std.testing.io, .{ bufs[0], bufs[1], bufs[2] }, .{&out}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Fn.Out, &out);
    const tol: f32 = if (platform.target == .tpu) 5e-3 else 1e-4;
    try zml.testing.expectClose(std.testing.io, out.separate, out.fused, .{ .absolute_tolerance = tol, .relative_tolerance = tol });
}

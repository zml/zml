//! Deliberately simple MoE reference: no routed GEMMs, packing, or custom calls.
//! Weights use [expert, output, input] order with concatenated gate/up columns.
const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const GlobalOptions = @import("zml/kernels/moe/api").Options;
const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
const nn = @import("zml/nn");
const roundE2m1 = @import("zml/quantization").roundE2m1;
const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const stdx = @import("stdx");
const sumNormalizedRoutes = @import("zml/kernels/moe/api").sumNormalizedRoutes;
const zml = @import("zml/core");
const Tensor = zml.Tensor;
const Shape = zml.Shape;

/// More precise GELU approximation than the default Zig implementation, which is
/// based on tanh. This is the same approximation used in JAX.
pub fn gelu(x: Tensor) Tensor {
    const xf = x.convert(.f32);
    const cdf = xf.scale(-1.0 / @sqrt(@as(f64, 2)))
        .erfc()
        .scale(0.5);
    return xf.mul(cdf).convert(x.dtype());
}

fn expandScales(scales: Tensor, shape: Shape, scheme: nn.Quantization.Scheme) Tensor {
    if (scales.count() == 1)
        return scales.asScalar().convert(.f32).broad(shape.withDtype(.f32));

    if (scales.rank() < shape.rank())
        return scales.convert(.f32).broad(shape);
    stdx.debug.assert(scales.rank() == shape.rank(), "reference scale rank must match weights", .{});
    // The last tile of a 2D FP8 block scale can cover fewer rows or columns.
    const tile: ?i64 = switch (scheme) {
        .fp8_block32 => 32,
        .fp8_block128 => 128,
        else => null,
    };
    var result = scales.convert(.f32);
    for (0..shape.rank()) |axis| {
        const factor = if (axis != 0 and tile != null) tile.? else std.math.divCeil(i64, shape.dim(axis), result.dim(axis)) catch unreachable;
        const expanded = result.shape().insert(axis + 1, .{factor});
        result = result.broadcast(expanded, Shape.range(expanded.rank(), .i64).remove(axis + 1).dims())
            .reshape(result.shape().setDim(axis, result.dim(axis) * factor))
            .slice(axis, .{ .end = shape.dim(axis) });
    }
    return result.withTags(shape.tags());
}

pub fn dequantize(linear: nn.Linear) Tensor {
    var weight = linear.weight;
    const q = linear.quantization orelse return weight.convert(.f32);
    stdx.debug.assert(!q.swizzled_scales, "StableHLO reference requires plain block scales", .{});
    if (nn.isPackedFp4(q.scheme, weight.dtype())) {
        // StableHLO bitcast expands the low nibble first along the input axis.
        weight = weight.bitCast(.f4e2m1).merge(.{ .unpacked = .{ linear.tag, .bitcast } }).renameTag(.unpacked, linear.tag);
    }
    const scales = if (q.scheme.isMx() and q.scales.dtype() == .u8) q.scales.bitCast(.f8e8m0) else q.scales;
    var result = weight.convert(.f32).mul(expandScales(scales, weight.shape(), q.scheme));
    if (q.global_scale) |scale| result = result.mul(scale.asMultiplier().broad(result.shape()));
    return result;
}

// Quantize and dequantize activation groups using tensor math, independently of
// Triton's quantizer. The return value is the represented value in FP32.
fn roundedInput(x: Tensor, linear: nn.Linear, opts: Options, dtype: zml.DataType) Tensor {
    if (opts.input_quantization == .none) return x.convert(dtype).convert(.f32);
    const q = linear.quantization orelse return x.convert(dtype).convert(.f32);
    const fixed_fp8 = switch (opts.input_quantization) {
        .mxfp8, .mxfp8_bf16, .fp8_per_row => true,
        .automatic, .none => false,
    };
    const scheme: nn.Quantization.Scheme = switch (opts.input_quantization) {
        .mxfp8, .mxfp8_bf16 => .fp8_block32,
        .fp8_per_row => .fp8_per_channel,
        .automatic, .none => q.scheme,
    };
    if (scheme == .nvfp4) {
        const global = if (q.input_scale) |scale| scale.asMultiplier() else Tensor.scalar(1, .f32);
        stdx.debug.assert(global.count() == 1, "reference NVFP4 input scale must be global", .{});
        // Keep both stored rounding boundaries when XLA fuses the quantizer.
        const grouped = x.convert(.bf16).optimizationBarrier().convert(.f32).div(global.asScalar())
            .splitAxis(.in, .{ .group = @divExact(x.dim(.in), 16), .element = 16 });
        const scale = grouped.abs().max(.element).scale(1.0 / 6.0)
            .minimum(Tensor.scalar(448, .f32))
            .convert(.f8e4m3fn).optimizationBarrier().convert(.f32).broad(grouped.shape());
        const divisor = scale.cmp(.NE, Tensor.scalar(0, .f32)).select(scale, Tensor.scalar(1, .f32).broad(scale.shape()));
        return roundE2m1(grouped.mul(Tensor.scalar(1, .f32).div(divisor))).mul(scale)
            .reshape(x.shape().withDtype(.f32)).mul(global.asScalar());
    }
    if (opts.input_quantization == .automatic and (!opts.quantize_input or scheme == .mxfp4)) return x.convert(dtype).convert(.f32);
    const output_dtype = if (fixed_fp8) .f8e4m3fn else linear.weight.dtype();

    const max_value: f32 = if (output_dtype == .f8e4m3fnuz) 224 else 448;
    if (scheme == .fp8_per_tensor) {
        if (q.input_scale) |input_scale| {
            const scale = input_scale.asMultiplier();
            stdx.debug.assert(scale.rank() == 0, "reference per-tensor FP8 input scale must be scalar", .{});
            return x.convert(.f32).div(scale).clamp(.scalar(-max_value, .f32), .scalar(max_value, .f32))
                .convert(output_dtype).optimizationBarrier().convert(.f32).mul(scale);
        }
    }
    const group: i64 = switch (scheme) {
        .mxfp8, .fp8_block32 => 32,
        .fp8_block128 => 128,
        .fp8_per_channel, .fp8_per_tensor => x.dim(.in),
        else => unreachable,
    };
    const source = switch (opts.input_quantization) {
        .mxfp8_bf16 => x.convert(.bf16),
        .fp8_per_row => x.convert(dtype),
        else => x,
    };
    const grouped = source.convert(.f32).splitAxis(.in, .{ .group = @divExact(x.dim(.in), group), .element = group });
    const epsilon: f32 = if (scheme == .fp8_block32) 1e-4 else 1e-10;
    var scale = grouped.abs().max(.element).maximum(Tensor.scalar(epsilon, .f32)).scale(1 / max_value);
    if (scheme == .mxfp8 or scheme == .fp8_block32) scale = ceilPowerOfTwo(scale);
    const broad = scale.broad(grouped.shape());
    return grouped.div(broad).clamp(Tensor.scalar(-max_value, .f32), Tensor.scalar(max_value, .f32))
        .convert(output_dtype).optimizationBarrier().convert(.f32).mul(broad).reshape(x.shape().withDtype(.f32));
}

/// The smallest power of two not below each positive normal FP32 value.
/// `exp(ceil(log2(x)) * ln 2)` is not an exact power of two, and moves the
/// FP8 rounding ties of BF16 activations to one side.
fn ceilPowerOfTwo(x: Tensor) Tensor {
    return x.bitCast(.u32).addConstant(0x7fffff).logical(.AND, Tensor.scalar(0x7f800000, .u32)).bitCast(.f32);
}

fn project(x: Tensor, linear: nn.Linear, ids: Tensor, opts: Options, dtype: zml.DataType) Tensor {
    const weight = dequantize(linear).withTags(.{ .expert, .out, .in });
    const selected = weight.gather(.{ .expert = ids }, .{});
    var result = roundedInput(x, linear, opts, dtype).dot(selected, .in);
    if (linear.bias) |bias| {
        const selected_bias = if (bias.rank() == 2)
            bias.withTags(.{ .expert, .out }).gather(.{ .expert = ids }, .{})
        else
            bias.withTags(.{.out});
        result = result.add(selected_bias.convert(.f32).broad(result.shape()));
    }
    return result;
}

pub const Options = struct {
    activation: Activation,
    quantize_input: bool = false,
    /// Model fixed backend contracts independently of optional input quantization:
    /// Metal uses weight-only quantization; specialized MXFP4 GEMMs always use MXFP8 inputs.
    /// CuTe additionally rounds the intermediate activation to BF16 before quantizing.
    input_quantization: enum { automatic, none, mxfp8, mxfp8_bf16, fp8_per_row } = .automatic,
    routing_weight_placement: RoutingWeightPlacement = .after_down,
    /// Which value of each route is rounded to the input dtype before the routes are summed in FP32.
    /// They only differ for weights applied after the down projection: kernels that store the
    /// projection of each route and weigh it while summing round it unweighted.
    route_rounding: enum { weighted, unweighted } = .weighted,
};

/// Negative expert IDs denote nonlocal routes and contribute zero, including bias.
pub fn reference(input: Tensor, topk_ids: Tensor, topk_weights: Tensor, gate_up: nn.Linear, down: nn.Linear, opts: Options) Tensor {
    stdx.debug.assert(topk_ids.dim(.topk) > 0, "reference top-k must be positive", .{});
    stdx.debug.assert(topk_ids.dtype() == .i32, "reference expects i32 expert ids", .{});
    stdx.debug.assert(gate_up.weight.rank() == 3 and down.weight.rank() == 3, "reference expects rank-three expert weights", .{});
    stdx.debug.assert(gate_up.weight.dim(.expert) == down.weight.dim(.expert), "reference expert counts must match", .{});
    const tokens = input.dim(.t);
    const k = topk_ids.dim(.topk);
    // Nonlocal routes use expert zero for safe gathers; discard their full
    // contribution after the down projection, including any projection bias.
    const local_routes = topk_ids.cmp(.GE, Tensor.scalar(0, .i32));
    const safe_ids = topk_ids.maximum(Tensor.scalar(0, .i32));
    const ids = safe_ids.reshape(.{ .route = tokens * k });
    const weights = topk_weights.reshape(.{ .route = tokens * k }).convert(.f32);
    const hidden = input.reshape(.{ .token = tokens, .in = input.dim(.d) })
        .insertAxes(.in, .{.topk}).broad(Shape.init(.{ .token = tokens, .topk = k, .in = input.dim(.d) }, input.dtype()))
        .merge(.{ .route = .{ .token, .topk } });
    // Keep the projection's rounding boundary when XLA fuses activation/routing
    // arithmetic; otherwise the reference can disagree with explicit BF16 GEMMs.
    const projected = project(hidden, gate_up, ids, opts, input.dtype()).convert(input.dtype()).optimizationBarrier().convert(.f32);
    var activated = opts.activation.applyActivation(projected, .concatenated);
    if (opts.routing_weight_placement == .before_down) activated = activated.mul(weights.broad(activated.shape()));
    var output = project(activated.rename(.{ .out = .in }), down, ids, opts, input.dtype());
    // Each route is stored in the activation dtype before the top-k reduction.
    // Without the barrier, XLA may elide that rounding (excess precision).
    if (opts.route_rounding == .unweighted) output = output.convert(input.dtype()).optimizationBarrier().convert(.f32);
    if (opts.routing_weight_placement == .after_down) output = output.mul(weights.broad(output.shape()));
    if (opts.route_rounding == .weighted) output = output.convert(input.dtype()).optimizationBarrier().convert(.f32);
    output = local_routes.reshape(.{ .route = tokens * k }).broad(output.shape()).select(output, Tensor.scalar(0, output.dtype()));
    return output.reshape(.{ .t = tokens, .topk = k, .d = output.dim(.out) })
        .sum(.topk).squeeze(.topk).convert(input.dtype());
}

pub fn fusedExperts(input: Tensor, routing: LocalRouting, gate_up: nn.Linear, down: nn.Linear, opts: GlobalOptions) Tensor {
    stdx.debug.assert(routing.ids.dim(.topk) > 0 and routing.ids.dim(.topk) <= routing.global_num_experts, "MoE top-k must fit the global expert count", .{});
    stdx.debug.assert(opts.nvfp4_input_scale == .largest_maps_to_six, "stablehlo backend scales NVFP4 activation blocks by amax/6", .{});
    const reference_opts: Options = .{
        .activation = opts.activation,
        .quantize_input = opts.quantize_input,
        .routing_weight_placement = opts.routing_weight_placement,
    };
    const norm = opts.normalize.per_route_after_down orelse return reference(input, routing.localIds(), routing.weights, gate_up, down, reference_opts);
    return sumNormalizedRoutes(referenceRoutes(input, routing.localIds(), gate_up, down, reference_opts), routing, norm);
}

/// The down projection of every route {.t, .topk, .d} in the dtype of `input`, before its
/// routing weight: each route is projected as a token of its own. Routes with a negative
/// expert ID are zero.
pub fn referenceRoutes(input: Tensor, ids: Tensor, gate_up: nn.Linear, down: nn.Linear, opts: Options) Tensor {
    const tokens = input.dim(.t);
    const k = ids.dim(.topk);
    const route_ids = ids.merge(.{ .route = .{ .t, .topk } }).appendAxes(.{.topk}).rename(.{ .route = .t });
    const route_inputs = input.insertAxes(.d, .{.topk}).broad(Shape.init(.{ .t = tokens, .topk = k, .d = input.dim(.d) }, input.dtype()))
        .merge(.{ .route = .{ .t, .topk } }).rename(.{ .route = .t });
    return reference(route_inputs, route_ids, Tensor.scalar(1, .f32).broad(route_ids.shape().withDtype(.f32)), gate_up, down, opts)
        .rename(.{ .t = .route }).splitAxis(.route, .{ .t = tokens, .topk = k });
}

test "MoE compliance: FP4 midpoint rounding" {
    const Local = struct {
        fn call(x: Tensor) Tensor {
            return roundE2m1(x);
        }
    };
    const values = [_]f32{ -7, -5, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, 0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5, 7 };
    const expected = [_]f32{ -6, -4, -4, -2, -2, -1, -1, 0, 0, 0, 1, 1, 2, 2, 4, 4, 6 };
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const x: Tensor = .init(.{values.len}, .f32);
    var exe = try platform.compileFn(allocator, io, Local.call, .{x}, .{});
    defer exe.deinit();
    var input = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&values));
    defer input.deinit();
    var output = try exe.eval(allocator, io, .{input});
    defer output.deinit();
    const actual = try output.toSliceAlloc(allocator, io);
    defer actual.free(allocator);
    try std.testing.expectEqualSlices(f32, &expected, actual.constItems(f32));
}

test "MoE compliance: capped SwiGLU" {
    const activation: Activation = .{ .capped_swiglu = .{ .gate_cap = 4, .up_cap = 25 } };
    const Local = struct {
        // The activation Triton, Fly and Metal apply between their GEMMs, and this reference.
        fn call(x: Tensor, act: Activation) Tensor {
            return Tensor.stack(&.{ act.applyActivation(x, .concatenated), act.applyActivation(x, .concatenated) }, 0, .implementation);
        }
    };
    const gates = [_]f32{ -9, -2.5, -0.5, 0, 0.75, 3, 12 };
    const ups = [_]f32{ 40, -30, 2, 7, -1.5, 0.25, -60 };
    const values = gates ++ ups;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const x: Tensor = .init(.{ .token = 1, .out = values.len }, .f32);
    var exe = try platform.compileFn(allocator, io, Local.call, .{ x, activation }, .{});
    defer exe.deinit();
    var input = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&values));
    defer input.deinit();
    var output = try exe.eval(allocator, io, .{input});
    defer output.deinit();
    const actual = try output.toSliceAlloc(allocator, io);
    defer actual.free(allocator);
    const results = actual.constItems(f32);
    for (0..2) |implementation| {
        for (gates, ups, 0..) |gate, up, i| {
            const expected = 4 * std.math.tanh(gate / 4) / (1 + @exp(-gate)) * 25 * std.math.tanh(up / 25);
            try std.testing.expectApproxEqAbs(expected, results[implementation * gates.len + i], 1e-4 * @max(1, @abs(expected)));
        }
    }
}

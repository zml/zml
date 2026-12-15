//! Deterministic MoE expert fixtures shared by the integration tests and the
//! benchmark: canonical weights, and their adaptation to each backend's layout.
const std = @import("std");

const zml = @import("zml");
const Tensor = zml.Tensor;
const Shape = zml.Shape;
const ExpertsLayout = @import("zml/kernels/moe/api").ExpertsLayout;

/// Generate a reproducible Tensor with a simple pattern.
///
/// Generate as many elements as the shape requires, with this formula:
/// value[i] = (((i * multiplier + 3) % 17) - 8) / divisor
///
/// Then reshape to the requested shape and convert to f32.
pub fn generateDeterministicTensor(shape: Shape, multiplier: i64, divisor: f64) Tensor {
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

pub const ExpertFixture = struct {
    gate_up: zml.nn.Linear,
    down: zml.nn.Linear,
};

/// Canonical weights use logical dimensions, concatenated gate/up, and plain scales.
pub fn makeExpertFixture(c: anytype) ExpertFixture {
    const projection_width = c.intermediate * c.activation.widthDivisor();
    var fixture: ExpertFixture = .{
        .gate_up = linear(.init(.{ .expert = c.experts, .dout = projection_width, .d = c.width }, c.activation_dtype), c.scheme, c.bias, 7),
        .down = linear(.init(.{ .expert = c.experts, .d = c.width, .dout = c.intermediate }, c.activation_dtype), c.scheme, c.bias, 11),
    };
    if (@hasField(@TypeOf(c), "backend") and c.backend == .mosaic_tpu and c.scheme != null) {
        for ([_]*zml.nn.Linear{ &fixture.gate_up, &fixture.down }) |projection| {
            const q = &projection.quantization.?;
            const shape = q.scales.shape();
            // Vary scales across experts, output channels and adjacent K blocks.
            const group = Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32).remainder(.scalar(7, .i32)).convert(.f32);
            const dtype = if (@hasField(@TypeOf(c), "scale_dtype")) (c.scale_dtype orelse shape.dtype()) else shape.dtype();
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

/// Adapt a copy of both projections to the backend's storage and layout contract.
/// `row_scaled` NVFP4 activations are quantized row by row, without a calibrated input scale.
pub fn prepareForBackend(canonical: ExpertFixture, backend: zml.moe.Backend, row_scaled: bool) ExpertFixture {
    var prepared = canonical;
    const scheme = canonical.gate_up.quantizationScheme();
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
            .swizzled_scales => {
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
            .mosaic_tpu => if (scheme) |s| switch (s) {
                .mxfp4 => {
                    projection.weight = packFp4Bytes(projection.weight);
                    projection.quantization.?.scales = projection.quantization.?.scales.bitCast(.u8);
                },
                .nvfp4 => projection.weight = packFp4Bytes(projection.weight),
                else => {},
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

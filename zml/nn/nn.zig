//! Common layer definition and functions for Neural Networks (NN)
const std = @import("std");

const constants = @import("zml/constants");
const meta = @import("zml/meta");
const mlir = @import("mlir");
const stablehlo = @import("mlir/dialects/stablehlo");
const stdx = @import("stdx");

const zml = @import("zml/core");
const quantization = @import("zml/quantization");
const scaled_dot_kernel = @import("zml/kernels/scaled_dot");

const DataType = zml.DataType;
const mlirx = zml.mlir;
const ops = zml.ops;
pub const Quantization = quantization.Quantization;
const Shape = zml.Shape;
const Slice = zml.Slice;
const Tensor = zml.Tensor;

const log = std.log.scoped(.@"zml/nn");

pub const Linear = struct {
    weight: Tensor,
    bias: ?Tensor = null,
    tag: Shape.Tag,
    quantization: ?Quantization = null,

    pub fn init(weight: Tensor, bias: ?Tensor, tag: anytype) Linear {
        return .{
            .weight = weight,
            .bias = bias,
            .tag = zml.Shape.toTag(tag),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Linear)) void {
        zml.Buffer.deinitAll(Linear, self);
    }

    pub fn quantizationScheme(self: Linear) ?Quantization.Scheme {
        return if (self.quantization) |q| q.scheme else null;
    }

    pub fn quantizationScales(self: Linear) ?Tensor {
        return if (self.quantization) |q| q.scales else null;
    }

    pub fn forward(self: Linear, x: Tensor, out_dtype: DataType) Tensor {
        if (self.quantization) |q| {
            if (quantization.quantizeInput(q, x, self.tag, zml.Compiler.current().platform)) |input| {
                return self.forwardQuantized(input, out_dtype);
            }
            var x_bf16 = x.convert(.bf16);
            if (x.dtype() != .bf16 and x._shape._sharding.mesh != null) {
                x_bf16._shape._sharding = x._shape._sharding;
            }
            return self.forwardScaled(x_bf16, null, null, out_dtype);
        }
        const y = x.dot(self.weight.convert(x.dtype()), self.tag).convert(out_dtype);
        return if (self.bias) |bias| y.add(bias.convert(y.dtype()).broad(y.shape())) else y;
    }

    /// Apply this layer to reusable quantized activation values and scales.
    /// Convert to output_dtype before adding bias.
    pub fn forwardQuantized(self: Linear, input: quantization.QuantizedInput, output_dtype: DataType) Tensor {
        stdx.debug.assert(self.quantization != null, "forwardQuantized requires quantized weights", .{});
        return self.forwardScaled(input.values, input.scales, input.global_scale, output_dtype);
    }

    fn forwardScaled(self: Linear, lhs: Tensor, lhs_scale: ?Tensor, input_global_scale: ?Tensor, output_dtype: DataType) Tensor {
        const q = self.quantization.?;
        const weight_global_scale: ?Tensor = if (q.global_scale) |s| s.asMultiplier() else null;
        const weight = if (isPackedFp4(q.scheme, self.weight.dtype())) unpackFp4(self.weight, self.tag, self.tag) else self.weight;
        var scales = if ((q.scheme.isMx() or q.scheme == .fp8_block32) and q.scales.dtype() == .u8) q.scales.bitCast(.f8e8m0) else q.scales;
        if ((q.scheme.isMx() or q.scheme == .fp8_block32) and q.scales.dtype() == .u8 and q.scales._shape._sharding.mesh != null) {
            scales._shape._sharding = q.scales._shape._sharding;
        }
        const acc = scaledDot(lhs, weight, lhs_scale, scales, output_dtype, self.tag, .{ .rhs_scale_swizzled = q.swizzled_scales });
        const y = applyGlobalScale(acc, input_global_scale, weight_global_scale).convert(output_dtype);
        return if (self.bias) |bias| y.add(bias.convert(y.dtype()).broad(y.shape())) else y;
    }
};

pub fn isPackedFp4(scheme: ?Quantization.Scheme, weight_dtype: DataType) bool {
    return (scheme == .nvfp4 or scheme == .mxfp4) and (weight_dtype == .u8 or weight_dtype == .i8);
}

/// Unpacks two f4e2m1 values per byte along `packed_tag` and names the expanded
/// axis `k_tag`. Group-size agnostic: NVFP4 (16) and MXFP4 (32) share this packing.
pub fn unpackFp4(w: Tensor, packed_tag: anytype, contracting_tag: anytype) Tensor {
    stdx.debug.assert(w.dtype() == .u8 or w.dtype() == .i8, "unpackFp4 expects packed 8-bit weights, got {}", .{w.dtype()});
    const source_tag = Shape.toTag(packed_tag);
    const result_tag = Shape.toTag(contracting_tag);
    return w.bitCast(.f4e2m1) // bitcast inserts a tag (it respects shlo), but maybe we should simplify it
        .merge(.{ .kb = .{ source_tag, .bitcast } })
        .renameTag(.kb, result_tag);
}

test "unpackFp4 expands the requested axis" {
    const platform = zml.testing.env();
    const packed_weight: Tensor = .init(.{ .out = 2, .stored = 4 }, .u8);
    const Local = struct {
        fn call(w: Tensor) Tensor {
            return unpackFp4(w, .stored, .contracted);
        }
    };

    var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Local.call, .{packed_weight}, .{});
    defer exe.deinit();

    try zml.testing.expectEqualShapes(.init(.{ .out = 2, .contracted = 8 }, .f4e2m1), exe.output_shapes[0]);
}

/// Scaled matrix multiply (`xla.scaled_dot`): `acc = (lhs * lhs_scale) @ (rhs * rhs_scale)`.
///
/// - **NVFP4**: values `.f4e2m1`, scales `.f8e4m3fn`, block 16 (weight-only bf16 lhs ok)
/// - **MXFP4**: values `.f4e2m1`, scales `.f8e8m0fnu`, block 32
/// - **MXFP8**: values `.f8e4m3fn` / `.f8e5m2`, scales `.f8e8m0fnu`, block 32
/// - **Block FP8**: E4M3FN / E4M3FNUZ / E8M0 values, BF16 or F32 128x128 scales
/// - TODO: INT4/8 and FP8 per tensor
///
/// Backends:
/// XLA selects specialized GPU kernels (TileIR, Triton, or block-128 W8A8),
/// with dequant + Dot as the fallback.
///
/// Axes follow `Tensor.dot`; XLA currently accepts one contracting axis and at
/// most one batch axis. Scales preserve operand axis order, and each scale
/// dimension must divide its corresponding value dimension.
///
/// CPU has no specialized path.
///
/// `out_dtype` is the element type of the returned tensor; only BF16 and F32 stay on
/// the fused path. It buys no accuracy: the kernels accumulate in F32 either way.
pub fn scaledDot(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    out_dtype: DataType,
    args: anytype,
    opts: ScaledDotOpts,
) Tensor {
    // A narrow output would be an unscaled cast of the F32 accumulator
    stdx.debug.assert(
        out_dtype.isFloat() and out_dtype.bitSizeOf() >= 16,
        "scaledDot output dtype must be a 16-bit-or-wider float, got {s}",
        .{@tagName(out_dtype)},
    );
    const dot_axes = lhs.dotAxes(rhs, args);

    const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);

    var res_shape: Shape = .scalar(out_dtype);
    var lhs_batching_axes: Axes = .empty;
    var rhs_batching_axes: Axes = .empty;
    for (dot_axes.batching.constSlice()) |b_axes| {
        const l, const r = b_axes;
        stdx.debug.assert(lhs._shape.dim(l) == rhs._shape.dim(r), "scaledDot expects batching dimensions to be equal, got {} and {} in {f} and {f}", .{ l, r, lhs, rhs });
        var t = lhs._shape.tag(l);
        if (t == Shape.TagUnknown) t = rhs._shape.tag(r);
        res_shape = res_shape.appendDim(lhs._shape.dim(l), t);
        lhs_batching_axes.appendAssumeCapacity(lhs._shape.axis(l));
        rhs_batching_axes.appendAssumeCapacity(rhs._shape.axis(r));
    }

    var lhs_contracting_axes: Axes = .empty;
    var rhs_contracting_axes: Axes = .empty;
    for (dot_axes.contracting.constSlice()) |c_axes| {
        const l, const r = c_axes;
        stdx.debug.assert(lhs._shape.dim(l) == rhs._shape.dim(r), "scaledDot expects contracting dimensions to be equal, got {} and {} in {f} and {f}", .{ l, r, lhs, rhs });
        lhs_contracting_axes.appendAssumeCapacity(lhs._shape.axis(l));
        rhs_contracting_axes.appendAssumeCapacity(rhs._shape.axis(r));
    }

    for (0..lhs.rank()) |l| {
        if (std.mem.indexOfScalar(i64, lhs_contracting_axes.constSlice(), @intCast(l))) |_| {
            continue;
        }
        if (std.mem.indexOfScalar(i64, lhs_batching_axes.constSlice(), @intCast(l))) |_| {
            continue;
        }
        res_shape = res_shape.appendDim(lhs._shape.dim(l), lhs._shape.tag(l));
    }
    for (0..rhs.rank()) |r| {
        if (std.mem.indexOfScalar(i64, rhs_contracting_axes.constSlice(), @intCast(r))) |_| {
            continue;
        }
        if (std.mem.indexOfScalar(i64, rhs_batching_axes.constSlice(), @intCast(r))) |_| {
            continue;
        }
        res_shape = res_shape.appendDim(rhs._shape.dim(r), rhs._shape.tag(r));
    }

    if (zml.Compiler.current().platform.target == .tpu) {
        return scaledDotTpu(
            lhs,
            rhs,
            lhs_scale,
            rhs_scale,
            out_dtype,
            res_shape,
            lhs_batching_axes.constSlice(),
            rhs_batching_axes.constSlice(),
            lhs_contracting_axes.constSlice(),
            rhs_contracting_axes.constSlice(),
            opts,
        );
    }

    const lhs_scale_operand = lhs_scale orelse blk: {
        break :blk Tensor.constantTensor(onesGrid(lhs.shape(), .bf16), DataType.bf16.one().asBytes());
    };

    const rhs_scale_operand = if (rhs_scale.rank() != rhs.rank() and rhs_scale.shape().count() == 1)
        rhs_scale.reshape(onesGrid(rhs.shape(), rhs_scale.dtype()))
    else
        rhs_scale;

    const mlir_ctx = zml.Compiler.current().mlir_ctx;
    const dnums = mlir.Attribute.array(mlir_ctx, &.{
        .array(mlir_ctx, &.{
            .intArray(mlir_ctx, i64, lhs_contracting_axes.constSlice()),
            .intArray(mlir_ctx, i64, rhs_contracting_axes.constSlice()),
        }),
        .array(mlir_ctx, &.{
            .intArray(mlir_ctx, i64, lhs_batching_axes.constSlice()),
            .intArray(mlir_ctx, i64, rhs_batching_axes.constSlice()),
        }),
    });
    const attributes = [_]mlir.NamedAttribute{
        .named(mlir_ctx, "dimension_numbers", dnums),
        .named(mlir_ctx, "rhs_scale_swizzled", .boolean(mlir_ctx, true)),
    };
    if (opts.rhs_scale_swizzled) {
        stdx.debug.assert(rhs.rank() == 2 and rhs_scale.rank() == 2 and rhs_contracting_axes.get(0) == 1, "scaledDot: a swizzled rhs scale needs a [n, k] rhs, got {f}", .{rhs});
    }
    return ops.composite("xla.scaled_dot", &.{ lhs, rhs, lhs_scale_operand, rhs_scale_operand }, &.{res_shape}, scaledDotReference, res_shape, .{
        .composite_attributes = if (opts.rhs_scale_swizzled) &attributes else attributes[0..1],
    })[0];
}

pub const ScaledDotOpts = struct {
    /// The rhs scale's `[n, k / block]` grid is stored in the 128x4 blocked layout of Blackwell's block-scaled mma,
    /// each device's slice on its own.
    // TODO: fine for now, but we should find a better way to express how a scale is laid out.
    rhs_scale_swizzled: bool = false,
};

test "block128 scaled dot layouts" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    // FIXME: Add rocm when we have a PJRT plugin with native fp8 dot support (by the end of Sept 2026)
    if (platform.target != .cuda and platform.target != .furiosa and platform.target != .tpu) return error.SkipZigTest;
    const dtype: DataType = if (platform.target == .rocm and zml.platform.rocm.computeCapability(platform) == .gfx942) .f8e4m3fnuz else .f8e4m3fn;
    const Local = struct {
        const Outputs = struct { actual: Tensor, expected: Tensor, linear: Tensor, linear_expected: Tensor };

        fn dequantize(values: Tensor, scales: Tensor) Tensor {
            var expanded = scales.convert(.bf16);
            for (0..values.rank()) |axis| {
                const factor = @divExact(values.dim(axis), scales.dim(axis));
                const shape = expanded.shape().insert(axis + 1, .{factor});
                const axes = Shape.range(shape.rank(), .i64).remove(axis + 1);
                expanded = expanded.broadcast(shape, axes.dims()).reshape(expanded.shape().setDim(axis, values.dim(axis)));
            }
            return values.convert(.bf16).mul(expanded);
        }

        fn forward(x: Tensor, w: Tensor, scales: Tensor, fp8: DataType, prequantized: bool) Outputs {
            const weight = w.convert(fp8);
            const input = quantization.quantizeBlockFp8(x, .k, 128, fp8, .f32);
            const linear: Linear = .{ .weight = weight, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .fp8_block128, .scales = scales } };
            const linear_lhs = if (quantization.quantizeInput(linear.quantization.?, x, Shape.toTag(.k), zml.Compiler.current().platform)) |qi|
                dequantize(qi.values, qi.scales)
            else
                x;
            return .{
                .linear = linear.forward(x, .bf16),
                .linear_expected = linear_lhs.dot(dequantize(weight, scales), .k),
                .actual = if (prequantized)
                    scaledDot(input.values, weight, input.scales.convert(scales.dtype()), scales, .bf16, .k, .{})
                else
                    scaledDot(x, weight, null, scales, .bf16, .k, .{}),
                .expected = (if (prequantized) dequantize(input.values, input.scales.convert(scales.dtype())) else x)
                    .dot(dequantize(weight, scales), .k),
            };
        }
    };
    inline for (.{
        .{ .{ .m = 16, .k = 256 }, .{ .n = 256, .k = 256 } },
        .{ .{ .b = 2, .m = 16, .k = 256 }, .{ .b = 2, .n = 256, .k = 256 } },
        .{ .{ .k = 256, .b = 2, .m = 3 }, .{ .n = 256, .k = 256, .b = 2 } },
        .{ .{ .b = 2, .k = 256, .s = 2, .m = 3 }, .{ .n = 128, .b = 2, .k = 256 } },
        .{ .{ .b = 2, .m = 3, .k = 256 }, .{ .k = 256, .n = 128 } },
        .{ .{ .k = 128 }, .{ .n = 128, .k = 128 } },
        .{ .{ .m = 3, .k = 256 }, .{ .p = 2, .k = 256, .n = 128 } },
        .{ .{ .m = 3, .k = 128 }, .{ .n = 64, .k = 128 } },
    }) |layout| {
        inline for (.{ DataType.f32, DataType.bf16 }) |scale_dtype| {
            inline for (.{ false, true }) |prequantized| {
                const x: Tensor = .init(layout[0], .bf16);
                const w: Tensor = .init(layout[1], .bf16);
                const scales: Tensor = .init(w.shape().setDim(.n, std.math.divCeil(i64, w.dim(.n), 128) catch unreachable).setDim(.k, @divExact(w.dim(.k), 128)).withDtype(scale_dtype), scale_dtype);
                var exe = try platform.compileFn(allocator, io, Local.forward, .{ x, w, scales, dtype, prequantized }, .{});
                defer exe.deinit();
                try zml.testing.expectEqualShapes(exe.output_shapes[1], exe.output_shapes[0]);
                var buffers: [3]zml.Buffer = undefined;
                var initialized: usize = 0;
                defer for (buffers[0..initialized]) |*buffer| buffer.deinit();
                for ([_]Shape{ x.shape(), w.shape(), scales.shape() }, 0..) |shape, i| {
                    const slice = try Slice.alloc(allocator, shape);
                    defer slice.free(allocator);
                    for (0..shape.count()) |j| {
                        const value: f32 = if (i == 2) @as(f32, @floatFromInt(1 + (j * 3 + j / 4) % 7)) / 16 else @as(f32, @floatFromInt(@as(i32, @intCast((j * 7 + j / 256) % 13)) - 6)) / 4;
                        if (shape.dtype() == .f32) {
                            slice.items(f32)[j] = value;
                        } else {
                            slice.items(zml.floats.BFloat16)[j] = .fromF32(value);
                        }
                    }
                    buffers[i] = try zml.Buffer.fromSlice(io, platform, slice);
                    initialized += 1;
                }
                var output: zml.Bufferized(Local.Outputs) = undefined;
                var runner = try exe.runner(allocator);
                defer runner.deinit(allocator);
                runner.run(io, .{ buffers[0], buffers[1], buffers[2] }, .{&output}, .{ .wait = true });
                defer zml.Buffer.deinitAll(Local.Outputs, &output);
                var expected = try output.expected.toSliceAlloc(allocator, io);
                defer expected.free(allocator);
                try zml.testing.expectClose(io, expected, output.actual, .{ .absolute_tolerance = 0.125, .relative_tolerance = 0.02 });
                var linear_expected = try output.linear_expected.toSliceAlloc(allocator, io);
                defer linear_expected.free(allocator);
                try zml.testing.expectClose(io, linear_expected, output.linear, .{ .absolute_tolerance = 0.125, .relative_tolerance = 0.02 });
            }
        }
    }
}

fn fillRandomBf16TestSlice(allocator: std.mem.Allocator, shape: Shape, seed: u64, scale: f32) !Slice {
    const sl = try Slice.alloc(allocator, shape);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (0..@intCast(shape.count())) |i| {
        const v = (rand.float(f32) * 2.0 - 1.0) * scale;
        sl.items(zml.floats.BFloat16)[i] = .fromF32(v);
    }
    return sl;
}

fn fillRandomF8TestSlice(allocator: std.mem.Allocator, shape: Shape, seed: u64, scale: f32) !Slice {
    const sl = try Slice.alloc(allocator, shape);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (0..@intCast(shape.count())) |i| {
        const v = (rand.float(f32) * 2.0 - 1.0) * scale;
        sl.items(zml.floats.Float8E4M3FN)[i] = .fromF32(v);
    }
    return sl;
}

fn fillRandomF32ScaleSlice(allocator: std.mem.Allocator, shape: Shape, seed: u64, lo: f32, hi: f32) !Slice {
    const sl = try Slice.alloc(allocator, shape);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const span = hi - lo;
    for (0..@intCast(shape.count())) |i| {
        const v = lo + rand.float(f32) * span;
        switch (shape.dtype()) {
            .f32 => sl.items(f32)[i] = v,
            .bf16 => sl.items(zml.floats.BFloat16)[i] = .fromF32(v),
            else => unreachable,
        }
    }
    return sl;
}

test "TPU scaledDot Tier 1 per-channel, per-tensor, Linear, and arbitrary axis layouts" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. 2D per-channel & per-tensor (pre-quantized + online BF16, bias + global_scale)
    {
        const m: i64 = 16;
        const n: i64 = 128;
        const k: i64 = 256;

        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = k }, .bf16), 1101, 0.5);
        defer x_sl.free(allocator);
        const w_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = n, .k = k }, .f8e4m3fn), 1102, 2.0);
        defer w_sl.free(allocator);
        const s_ch_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = n, .k = 1 }, .f32), 1103, 0.1, 0.5);
        defer s_ch_sl.free(allocator);
        const s_ten_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = 1, .k = 1 }, .f32), 1104, 0.2, 0.4);
        defer s_ten_sl.free(allocator);
        const b_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .n = n }, .bf16), 1105, 0.25);
        defer b_sl.free(allocator);

        var x_b = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer x_b.deinit();
        var w_b = try zml.Buffer.fromSlice(io, platform, w_sl);
        defer w_b.deinit();
        var sch_b = try zml.Buffer.fromSlice(io, platform, s_ch_sl);
        defer sch_b.deinit();
        var sten_b = try zml.Buffer.fromSlice(io, platform, s_ten_sl);
        defer sten_b.deinit();
        var bias_b = try zml.Buffer.fromSlice(io, platform, b_sl);
        defer bias_b.deinit();

        const Local = struct {
            const Outputs = struct {
                online_ch: Tensor,
                ref_ch: Tensor,
                preq_ch: Tensor,
                ref_preq: Tensor,
                online_ten: Tensor,
                ref_ten: Tensor,
                lin_ch: Tensor,
                ref_lin: Tensor,
            };
            fn forward(x: Tensor, w: Tensor, s_ch: Tensor, s_ten: Tensor, bias: Tensor) Outputs {
                const qi = quantization.quantizePerTokenFp8(x, .k, .f8e4m3fn, .f32);
                const x_q_deq = qi.values.convert(.f32).mul(qi.scales.broad(x.shape().withDtype(.f32)));
                const w_ch_deq = w.convert(.f32).mul(s_ch.broad(w.shape().withDtype(.f32)));
                const w_ten_deq = w.convert(.f32).mul(s_ten.broad(w.shape().withDtype(.f32)));
                const gs = Tensor.scalar(0.5, .f32);
                const lin: Linear = .{
                    .weight = w,
                    .bias = bias,
                    .tag = Shape.toTag(.k),
                    .quantization = .{
                        .scheme = .fp8_per_channel,
                        .scales = s_ch,
                        .global_scale = .{ .value = gs, .operation = .multiply },
                    },
                };
                return .{
                    .online_ch = scaledDot(x, w, null, s_ch, .bf16, .k, .{}),
                    .ref_ch = x_q_deq.dot(w_ch_deq, .k).convert(.bf16),
                    .preq_ch = scaledDot(qi.values, w, qi.scales, s_ch, .f32, .k, .{}),
                    .ref_preq = x_q_deq.dot(w_ch_deq, .k),
                    .online_ten = scaledDot(x, w, null, s_ten, .bf16, .k, .{}),
                    .ref_ten = x_q_deq.dot(w_ten_deq, .k).convert(.bf16),
                    .lin_ch = lin.forward(x, .bf16),
                    .ref_lin = x_q_deq.dot(w_ch_deq, .k).mul(gs.broad(.init(.{ .m = m, .n = n }, .f32))).convert(.bf16).add(bias.broad(.init(.{ .m = m, .n = n }, .bf16))),
                };
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_sl.shape),
            Tensor.fromShape(s_ch_sl.shape),
            Tensor.fromShape(s_ten_sl.shape),
            Tensor.fromShape(b_sl.shape),
        }, .{});
        defer exe.deinit();

        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x_b, w_b, sch_b, sten_b, bias_b }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        var r1 = try out.ref_ch.toSliceAlloc(allocator, io);
        defer r1.free(allocator);
        try zml.testing.expectClose(io, r1, out.online_ch, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
        var r2 = try out.ref_preq.toSliceAlloc(allocator, io);
        defer r2.free(allocator);
        try zml.testing.expectClose(io, r2, out.preq_ch, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
        var r3 = try out.ref_ten.toSliceAlloc(allocator, io);
        defer r3.free(allocator);
        try zml.testing.expectClose(io, r3, out.online_ten, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
        var r4 = try out.ref_lin.toSliceAlloc(allocator, io);
        defer r4.free(allocator);
        try zml.testing.expectClose(io, r4, out.lin_ch, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
    }

    // 2. Arbitrary axis order (3D batched permuted + 1D vector)
    {
        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .b = 2, .m = 16, .k = 256 }, .bf16), 1110, 0.5);
        defer x_sl.free(allocator);
        const w_sl = try fillRandomF8TestSlice(allocator, .init(.{ .b = 2, .n = 128, .k = 256 }, .f8e4m3fn), 1111, 2.0);
        defer w_sl.free(allocator);
        const s_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .b = 2, .n = 128, .k = 1 }, .f32), 1112, 0.1, 0.5);
        defer s_sl.free(allocator);
        const x1_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .k = 256 }, .bf16), 1113, 0.5);
        defer x1_sl.free(allocator);

        var x_b = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer x_b.deinit();
        var w_b = try zml.Buffer.fromSlice(io, platform, w_sl);
        defer w_b.deinit();
        var s_b = try zml.Buffer.fromSlice(io, platform, s_sl);
        defer s_b.deinit();
        var x1_b = try zml.Buffer.fromSlice(io, platform, x1_sl);
        defer x1_b.deinit();

        const Local = struct {
            const Outputs = struct { actual3d: Tensor, ref3d: Tensor, actual1d: Tensor, ref1d: Tensor };
            fn forward(x: Tensor, w: Tensor, s: Tensor, x1: Tensor) Outputs {
                const xp = x.transpose(.{ .b, .k, .m });
                const wp = w.transpose(.{ .n, .b, .k });
                const sp = s.transpose(.{ .n, .b, .k });
                const qi3 = quantization.quantizePerTokenFp8(xp, .k, .f8e4m3fn, .f32);
                const x3_deq = qi3.values.convert(.f32).mul(qi3.scales.broad(xp.shape().withDtype(.f32)));
                const w3_deq = wp.convert(.f32).mul(sp.broad(wp.shape().withDtype(.f32)));
                const qi1 = quantization.quantizePerTokenFp8(x1, .k, .f8e4m3fn, .f32);
                const x1_deq = qi1.values.convert(.f32).mul(qi1.scales.broad(x1.shape().withDtype(.f32)));
                const w0 = w.slice(.b, .{ .end = 1 }).squeeze(.b);
                const s0 = s.slice(.b, .{ .end = 1 }).squeeze(.b);
                const w0_deq = w0.convert(.f32).mul(s0.broad(w0.shape().withDtype(.f32)));
                return .{
                    .actual3d = scaledDot(xp, wp, null, sp, .bf16, .k, .{}),
                    .ref3d = x3_deq.dot(w3_deq, .k).convert(.bf16),
                    .actual1d = scaledDot(x1, w0, null, s0, .bf16, .k, .{}),
                    .ref1d = x1_deq.dot(w0_deq, .k).convert(.bf16),
                };
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_sl.shape),
            Tensor.fromShape(s_sl.shape),
            Tensor.fromShape(x1_sl.shape),
        }, .{});
        defer exe.deinit();

        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x_b, w_b, s_b, x1_b }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        var r3 = try out.ref3d.toSliceAlloc(allocator, io);
        defer r3.free(allocator);
        try zml.testing.expectClose(io, r3, out.actual3d, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
        var r1 = try out.ref1d.toSliceAlloc(allocator, io);
        defer r1.free(allocator);
        try zml.testing.expectClose(io, r1, out.actual1d, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
    }
}

test "TPU scaledDot Tier 2 blockwise 256/512, Linear, non-aligned K/N, and 3D/multi-free" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. bk=256, bk=512 (Linear.forward + pre-quantized), non-aligned K=384/768, partial N=300
    {
        const m: i64 = 16;
        const x512_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = 512 }, .bf16), 1201, 0.5);
        defer x512_sl.free(allocator);
        const w256_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 128, .k = 512 }, .f8e4m3fn), 1202, 2.0);
        defer w256_sl.free(allocator);
        const s256_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = 128, .k = 2 }, .f32), 1203, 0.1, 0.5);
        defer s256_sl.free(allocator);

        const x384_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = 384 }, .bf16), 1204, 0.5);
        defer x384_sl.free(allocator);
        const w384_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 300, .k = 384 }, .f8e4m3fn), 1205, 2.0);
        defer w384_sl.free(allocator);
        const s384_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = 2, .k = 2 }, .f32), 1206, 0.1, 0.5);
        defer s384_sl.free(allocator);

        const x768_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = 768 }, .bf16), 1207, 0.5);
        defer x768_sl.free(allocator);
        const w768_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 128, .k = 768 }, .f8e4m3fn), 1208, 2.0);
        defer w768_sl.free(allocator);
        const s768_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = 128, .k = 2 }, .f32), 1209, 0.1, 0.5);
        defer s768_sl.free(allocator);

        var x512_b = try zml.Buffer.fromSlice(io, platform, x512_sl);
        defer x512_b.deinit();
        var w256_b = try zml.Buffer.fromSlice(io, platform, w256_sl);
        defer w256_b.deinit();
        var s256_b = try zml.Buffer.fromSlice(io, platform, s256_sl);
        defer s256_b.deinit();
        var x384_b = try zml.Buffer.fromSlice(io, platform, x384_sl);
        defer x384_b.deinit();
        var w384_b = try zml.Buffer.fromSlice(io, platform, w384_sl);
        defer w384_b.deinit();
        var s384_b = try zml.Buffer.fromSlice(io, platform, s384_sl);
        defer s384_b.deinit();
        var x768_b = try zml.Buffer.fromSlice(io, platform, x768_sl);
        defer x768_b.deinit();
        var w768_b = try zml.Buffer.fromSlice(io, platform, w768_sl);
        defer w768_b.deinit();
        var s768_b = try zml.Buffer.fromSlice(io, platform, s768_sl);
        defer s768_b.deinit();

        const Local = struct {
            const Outputs = struct {
                lin256: Tensor,
                ref256: Tensor,
                preq256: Tensor,
                ref_preq: Tensor,
                partial_nk: Tensor,
                ref_partial: Tensor,
                non_aligned_512: Tensor,
                ref_512: Tensor,
            };
            fn forward(x512: Tensor, w256: Tensor, s256: Tensor, x384: Tensor, w384: Tensor, s384: Tensor, x768: Tensor, w768: Tensor, s768: Tensor) Outputs {
                const lin: Linear = .{ .weight = w256, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .fp8_block256, .scales = s256 } };
                const qi512 = quantization.quantizeBlockFp8(x512, .k, 256, .f8e4m3fn, .f32);
                const qi384 = quantization.quantizeBlockFp8(x384.pad(0, .{ .k = Tensor.Pad{ .high = 128 } }), .k, 256, .f8e4m3fn, .f32);
                const qi768 = quantization.quantizeBlockFp8(x768.pad(0, .{ .k = Tensor.Pad{ .high = 256 } }), .k, 512, .f8e4m3fn, .f32);
                return .{
                    .lin256 = lin.forward(x512, .bf16),
                    .ref256 = dequantizeToBf16Tpu(qi512.values, qi512.scales).convert(.f32).dot(dequantizeToBf16Tpu(w256, s256).convert(.f32), .k).convert(.bf16),
                    .preq256 = scaledDot(qi512.values, w256, qi512.scales, s256, .f32, .k, .{}),
                    .ref_preq = dequantizeToBf16Tpu(qi512.values, qi512.scales).convert(.f32).dot(dequantizeToBf16Tpu(w256, s256).convert(.f32), .k),
                    .partial_nk = scaledDot(x384, w384, null, s384, .bf16, .k, .{}),
                    .ref_partial = dequantizeToBf16Tpu(qi384.values, qi384.scales).slice(.k, .{ .end = 384 }).convert(.f32).dot(dequantizeToBf16Tpu(w384, s384).convert(.f32), .k).convert(.bf16),
                    .non_aligned_512 = scaledDot(x768, w768, null, s768, .bf16, .k, .{}),
                    .ref_512 = dequantizeToBf16Tpu(qi768.values, qi768.scales).slice(.k, .{ .end = 768 }).convert(.f32).dot(dequantizeToBf16Tpu(w768, s768).convert(.f32), .k).convert(.bf16),
                };
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x512_sl.shape),
            Tensor.fromShape(w256_sl.shape),
            Tensor.fromShape(s256_sl.shape),
            Tensor.fromShape(x384_sl.shape),
            Tensor.fromShape(w384_sl.shape),
            Tensor.fromShape(s384_sl.shape),
            Tensor.fromShape(x768_sl.shape),
            Tensor.fromShape(w768_sl.shape),
            Tensor.fromShape(s768_sl.shape),
        }, .{});
        defer exe.deinit();

        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x512_b, w256_b, s256_b, x384_b, w384_b, s384_b, x768_b, w768_b, s768_b }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        var r0 = try out.ref256.toSliceAlloc(allocator, io);
        defer r0.free(allocator);
        try zml.testing.expectClose(io, r0, out.lin256, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.04 });
        var r1 = try out.ref_preq.toSliceAlloc(allocator, io);
        defer r1.free(allocator);
        try zml.testing.expectClose(io, r1, out.preq256, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.04 });
        var r2 = try out.ref_partial.toSliceAlloc(allocator, io);
        defer r2.free(allocator);
        try zml.testing.expectClose(io, r2, out.partial_nk, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.04 });
        var r3 = try out.ref_512.toSliceAlloc(allocator, io);
        defer r3.free(allocator);
        try zml.testing.expectClose(io, r3, out.non_aligned_512, .{ .absolute_tolerance = 0.35, .relative_tolerance = 0.05 });
    }

    // 2. 3D batched & multi-noncontracting axes
    {
        // Give s_sl 2 K-blocks along K=512 so it genuinely dispatches to Tier 2 (block_k = 256).
        const x512_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .b = 2, .m = 4, .s = 4, .k = 512 }, .bf16), 1213, 0.5);
        defer x512_sl.free(allocator);
        const w512_sl = try fillRandomF8TestSlice(allocator, .init(.{ .b = 2, .n = 128, .k = 512 }, .f8e4m3fn), 1214, 2.0);
        defer w512_sl.free(allocator);
        const s512_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .b = 2, .n = 128, .k = 2 }, .f32), 1215, 0.1, 0.5);
        defer s512_sl.free(allocator);

        var xb = try zml.Buffer.fromSlice(io, platform, x512_sl);
        defer xb.deinit();
        var wb = try zml.Buffer.fromSlice(io, platform, w512_sl);
        defer wb.deinit();
        var sb = try zml.Buffer.fromSlice(io, platform, s512_sl);
        defer sb.deinit();

        const Local = struct {
            const Outputs = struct { actual: Tensor, ref: Tensor };
            fn forward(x: Tensor, w: Tensor, s: Tensor) Outputs {
                const xp = x.transpose(.{ .b, .k, .m, .s });
                const wp = w.transpose(.{ .n, .b, .k });
                const sp = s.transpose(.{ .n, .b, .k });
                const qi = quantization.quantizeBlockFp8(xp, .k, 256, .f8e4m3fn, .f32);
                const x_deq = dequantizeToBf16Tpu(qi.values, qi.scales);
                const w_deq = dequantizeToBf16Tpu(wp, sp);
                return .{
                    .actual = scaledDot(xp, wp, null, sp, .bf16, .k, .{}),
                    .ref = x_deq.convert(.f32).dot(w_deq.convert(.f32), .k).convert(.bf16),
                };
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x512_sl.shape),
            Tensor.fromShape(w512_sl.shape),
            Tensor.fromShape(s512_sl.shape),
        }, .{});
        defer exe.deinit();

        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ xb, wb, sb }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        var r = try out.ref.toSliceAlloc(allocator, io);
        defer r.free(allocator);
        try zml.testing.expectClose(io, r, out.actual, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.04 });
    }
}

test "TPU scaledDot Tier 3 sub-256 fallback (block128 partial, block32 E8M0, mxfp8, mxfp4, nvfp4)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. fp8_block128 partial [2, 2] on N=192, K=192 + fp8_block32 with E8M0 boundary exponents (0x00, 0xfe)
    {
        const x192_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = 8, .k = 192 }, .bf16), 1301, 0.5);
        defer x192_sl.free(allocator);
        const w192_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 192, .k = 192 }, .f8e4m3fn), 1302, 2.0);
        defer w192_sl.free(allocator);
        const s192_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = 2, .k = 2 }, .f32), 1303, 0.1, 0.5);
        defer s192_sl.free(allocator);

        const x32_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = 4, .k = 64 }, .bf16), 1304, 1.0);
        defer x32_sl.free(allocator);
        const w32_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 64, .k = 64 }, .f8e4m3fn), 1305, 1.0);
        defer w32_sl.free(allocator);
        const s32_sl = try Slice.alloc(allocator, .init(.{ .n = 2, .k = 2 }, .f8e8m0));
        defer s32_sl.free(allocator);
        // Include boundary exponents 0x00 (2^-127) and 0xfe (2^127) alongside 0x7e (0.5).
        s32_sl.items(zml.floats.Float8E8M0)[0] = .{ .exponent = 0x00 };
        s32_sl.items(zml.floats.Float8E8M0)[1] = .{ .exponent = 0x7e };
        s32_sl.items(zml.floats.Float8E8M0)[2] = .{ .exponent = 0xfe };
        s32_sl.items(zml.floats.Float8E8M0)[3] = .{ .exponent = 0x7f };
        // Scale down x32 row/cols in block where s=0xfe so product stays finite in f32/bf16.
        for (0..4) |mi| {
            for (0..32) |ki| {
                x32_sl.items(zml.floats.BFloat16)[mi * 64 + ki] = .fromF32(0x1p-120);
            }
        }

        var x192_b = try zml.Buffer.fromSlice(io, platform, x192_sl);
        defer x192_b.deinit();
        var w192_b = try zml.Buffer.fromSlice(io, platform, w192_sl);
        defer w192_b.deinit();
        var s192_b = try zml.Buffer.fromSlice(io, platform, s192_sl);
        defer s192_b.deinit();
        var x32_b = try zml.Buffer.fromSlice(io, platform, x32_sl);
        defer x32_b.deinit();
        var w32_b = try zml.Buffer.fromSlice(io, platform, w32_sl);
        defer w32_b.deinit();
        var s32_b = try zml.Buffer.fromSlice(io, platform, s32_sl);
        defer s32_b.deinit();

        const Local = struct {
            const Outputs = struct { out192: Tensor, ref192: Tensor, out32: Tensor, ref32: Tensor };
            fn forward(x192: Tensor, w192: Tensor, s192: Tensor, x32: Tensor, w32: Tensor, s32: Tensor) Outputs {
                return .{
                    .out192 = scaledDot(x192, w192, null, s192, .bf16, .k, .{}),
                    .ref192 = x192.convert(.f32).dot(dequantizeToBf16Tpu(w192, s192).convert(.f32), .k).convert(.bf16),
                    .out32 = scaledDot(x32, w32, null, s32, .f32, .k, .{}),
                    .ref32 = x32.convert(.f32).dot(dequantizeToBf16Tpu(w32, s32).convert(.f32), .k),
                };
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x192_sl.shape),
            Tensor.fromShape(w192_sl.shape),
            Tensor.fromShape(s192_sl.shape),
            Tensor.fromShape(x32_sl.shape),
            Tensor.fromShape(w32_sl.shape),
            Tensor.fromShape(s32_sl.shape),
        }, .{});
        defer exe.deinit();

        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x192_b, w192_b, s192_b, x32_b, w32_b, s32_b }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        var r192 = try out.ref192.toSliceAlloc(allocator, io);
        defer r192.free(allocator);
        try zml.testing.expectClose(io, r192, out.out192, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
        var r32 = try out.ref32.toSliceAlloc(allocator, io);
        defer r32.free(allocator);
        try zml.testing.expectClose(io, r32, out.out32, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
    }

    // 2. Linear.forward with mxfp8, packed .u8 mxfp4, and packed .u8 nvfp4
    {
        const m: i64 = 4;
        const n: i64 = 32;
        const k: i64 = 64;
        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = k }, .bf16), 1310, 0.5);
        defer x_sl.free(allocator);
        const w_mx8_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = n, .k = k }, .f8e4m3fn), 1311, 1.5);
        defer w_mx8_sl.free(allocator);
        const s_mx_sl = try Slice.alloc(allocator, .init(.{ .n = n, .k = k / 32 }, .u8));
        defer s_mx_sl.free(allocator);
        for (0..@intCast(s_mx_sl.shape.count())) |i| s_mx_sl.items(u8)[i] = @intCast(125 + (i % 4));

        const w_pk_sl = try Slice.alloc(allocator, .init(.{ .n = n, .k = k / 2 }, .u8));
        defer w_pk_sl.free(allocator);
        for (0..@intCast(w_pk_sl.shape.count())) |i| {
            const lo: u8 = @intCast((i * 3) % 16);
            const hi: u8 = @intCast((i * 5 + 1) % 16);
            w_pk_sl.items(u8)[i] = (hi << 4) | lo;
        }
        const s_nv_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = n, .k = k / 16 }, .f8e4m3fn), 1312, 1.0);
        defer s_nv_sl.free(allocator);

        var x_b = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer x_b.deinit();
        var wm8_b = try zml.Buffer.fromSlice(io, platform, w_mx8_sl);
        defer wm8_b.deinit();
        var smx_b = try zml.Buffer.fromSlice(io, platform, s_mx_sl);
        defer smx_b.deinit();
        var wpk_b = try zml.Buffer.fromSlice(io, platform, w_pk_sl);
        defer wpk_b.deinit();
        var snv_b = try zml.Buffer.fromSlice(io, platform, s_nv_sl);
        defer snv_b.deinit();

        const Local = struct {
            const Outputs = struct { mxfp8: Tensor, ref_mxfp8: Tensor, mxfp4: Tensor, ref_mxfp4: Tensor, nvfp4: Tensor, ref_nvfp4: Tensor };
            fn forward(x: Tensor, wm8: Tensor, smx: Tensor, wpk: Tensor, snv: Tensor) Outputs {
                const l_mx8: Linear = .{ .weight = wm8, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .mxfp8, .scales = smx } };
                const l_mx4: Linear = .{ .weight = wpk, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .mxfp4, .scales = smx } };
                const gs = Tensor.scalar(0.5, .f32);
                const l_nv4: Linear = .{ .weight = wpk, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .nvfp4, .scales = snv, .global_scale = .{ .value = gs, .operation = .multiply } } };
                const w4 = unpackFp4(wpk, .k, .k);
                return .{
                    .mxfp8 = l_mx8.forward(x, .bf16),
                    .ref_mxfp8 = x.convert(.f32).dot(dequantizeToBf16Tpu(wm8, smx).convert(.f32), .k).convert(.bf16),
                    .mxfp4 = l_mx4.forward(x, .bf16),
                    .ref_mxfp4 = x.convert(.f32).dot(dequantizeToBf16Tpu(w4, smx).convert(.f32), .k).convert(.bf16),
                    .nvfp4 = l_nv4.forward(x, .bf16),
                    .ref_nvfp4 = x.convert(.f32).dot(dequantizeToBf16Tpu(w4, snv).convert(.f32), .k).mul(gs.broad(.init(.{ .m = m, .n = n }, .f32))).convert(.bf16),
                };
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_mx8_sl.shape),
            Tensor.fromShape(s_mx_sl.shape),
            Tensor.fromShape(w_pk_sl.shape),
            Tensor.fromShape(s_nv_sl.shape),
        }, .{});
        defer exe.deinit();

        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x_b, wm8_b, smx_b, wpk_b, snv_b }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        var rm8 = try out.ref_mxfp8.toSliceAlloc(allocator, io);
        defer rm8.free(allocator);
        try zml.testing.expectClose(io, rm8, out.mxfp8, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
        var rm4 = try out.ref_mxfp4.toSliceAlloc(allocator, io);
        defer rm4.free(allocator);
        try zml.testing.expectClose(io, rm4, out.mxfp4, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
        var rn4 = try out.ref_nvfp4.toSliceAlloc(allocator, io);
        defer rn4.free(allocator);
        try zml.testing.expectClose(io, rn4, out.nvfp4, .{ .absolute_tolerance = 0.06, .relative_tolerance = 0.02 });
    }
}

test "TPU scaledDot 4-device Shardy manualComputation TP and 2D DPxTP" {
    const platform = zml.testing.env();
    if (platform.target != .tpu or platform.devices.len < 4) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. 4-device 1D TP: col-parallel Tier 2 (bk=256) -> row-parallel Tier 1 (fp8_per_channel + allReduce)
    {
        const logical = try zml.Sharding.LogicalMesh.init(.{.model}, &.{.high_bandwidth}, &.{4});
        const mesh_val: zml.Sharding.Mesh = try .init("nn_tp4", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));
        const mesh = &mesh_val;
        const m: i64 = 16;
        const k: i64 = 512;
        const h: i64 = 1024;
        const n: i64 = 256;

        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = k }, .bf16), 1401, 0.5);
        defer x_sl.free(allocator);
        const w1_sl = try fillRandomF8TestSlice(allocator, .init(.{ .h = h, .k = k }, .f8e4m3fn), 1402, 1.5);
        defer w1_sl.free(allocator);
        const s1_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .h = h, .k = @divExact(k, 256) }, .f32), 1403, 0.1, 0.4);
        defer s1_sl.free(allocator);
        const w2_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = n, .h = h }, .f8e4m3fn), 1404, 1.5);
        defer w2_sl.free(allocator);
        const s2_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = n, .h = 1 }, .f32), 1405, 0.1, 0.4);
        defer s2_sl.free(allocator);

        const RefFn = struct {
            fn call(x: Tensor, w1: Tensor, s1: Tensor, w2: Tensor, s2: Tensor) Tensor {
                const hid = scaledDot(x, w1, null, s1, .bf16, .k, .{});
                return scaledDot(hid, w2, null, s2, .bf16, .h, .{});
            }
        };
        const ShardedFn = struct {
            const In = struct { x: Tensor, w1: Tensor, s1: Tensor, w2: Tensor, s2: Tensor, mesh: *const zml.Mesh };
            fn body(in: In, _: Shape) Tensor {
                const hid = scaledDot(in.x, in.w1, null, in.s1, .bf16, .k, .{});
                const part = scaledDot(hid, in.w2, null, in.s2, .f32, .h, .{});
                return zml.ops.allReduceOnAxis(part, Tensor.add, in.mesh, .model).convert(.bf16);
            }
            fn call(x: Tensor, w1: Tensor, s1: Tensor, w2: Tensor, s2: Tensor, m_ptr: *const zml.Mesh) Tensor {
                const out_sh = Shape.init(.{ .m = x.dim(.m), .n = w2.dim(.n) }, .bf16);
                return zml.ops.manualComputation(body, .{ .x = x, .w1 = w1, .s1 = s1, .w2 = w2, .s2 = s2, .mesh = m_ptr }, out_sh, m_ptr, .{
                    .in_specs = .{
                        .x = .replicated,
                        .w1 = .parse(.{ .h = .model }),
                        .s1 = .parse(.{ .h = .model }),
                        .w2 = .parse(.{ .h = .model }),
                        .s2 = .replicated,
                    },
                    .out_specs = .replicated,
                });
            }
        };

        var ref_exe = try platform.compileFn(allocator, io, RefFn.call, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w1_sl.shape),
            Tensor.fromShape(s1_sl.shape),
            Tensor.fromShape(w2_sl.shape),
            Tensor.fromShape(s2_sl.shape),
        }, .{});
        defer ref_exe.deinit();

        var sh_exe = try platform.compileFn(allocator, io, ShardedFn.call, .{
            Tensor.fromShape(x_sl.shape).withPartitioning(mesh, .{}),
            Tensor.fromShape(w1_sl.shape).withPartitioning(mesh, .{ .h = .model }),
            Tensor.fromShape(s1_sl.shape).withPartitioning(mesh, .{ .h = .model }),
            Tensor.fromShape(w2_sl.shape).withPartitioning(mesh, .{ .h = .model }),
            Tensor.fromShape(s2_sl.shape).withPartitioning(mesh, .{}),
            mesh,
        }, .{ .meshes = &.{ platform.replicated_mesh, mesh } });
        defer sh_exe.deinit();

        var xb = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer xb.deinit();
        var w1b = try zml.Buffer.fromSlice(io, platform, w1_sl);
        defer w1b.deinit();
        var s1b = try zml.Buffer.fromSlice(io, platform, s1_sl);
        defer s1b.deinit();
        var w2b = try zml.Buffer.fromSlice(io, platform, w2_sl);
        defer w2b.deinit();
        var s2b = try zml.Buffer.fromSlice(io, platform, s2_sl);
        defer s2b.deinit();

        var ref_out = try ref_exe.eval(allocator, io, .{ xb, w1b, s1b, w2b, s2b });
        defer ref_out.deinit();
        var ref_sl = try ref_out.toSliceAlloc(allocator, io);
        defer ref_sl.free(allocator);

        var x_sh_b = try zml.Buffer.from(io, platform, x_sl.shape.withPartitioning(mesh, .{}), x_sl.constData(), .{});
        defer x_sh_b.deinit();
        var w1_sh_b = try zml.Buffer.from(io, platform, w1_sl.shape.withPartitioning(mesh, .{ .h = .model }), w1_sl.constData(), .{});
        defer w1_sh_b.deinit();
        var s1_sh_b = try zml.Buffer.from(io, platform, s1_sl.shape.withPartitioning(mesh, .{ .h = .model }), s1_sl.constData(), .{});
        defer s1_sh_b.deinit();
        var w2_sh_b = try zml.Buffer.from(io, platform, w2_sl.shape.withPartitioning(mesh, .{ .h = .model }), w2_sl.constData(), .{});
        defer w2_sh_b.deinit();
        var s2_sh_b = try zml.Buffer.from(io, platform, s2_sl.shape.withPartitioning(mesh, .{}), s2_sl.constData(), .{});
        defer s2_sh_b.deinit();

        var sh_out = try sh_exe.eval(allocator, io, .{ x_sh_b, w1_sh_b, s1_sh_b, w2_sh_b, s2_sh_b });
        defer sh_out.deinit();
        try zml.testing.expectClose(io, ref_sl, sh_out, .{ .absolute_tolerance = 2.0, .relative_tolerance = 0.1, .minimum_close_fraction = 0.99 });
    }

    // 2. 4-device 2D DP x TP (`2x2` LogicalMesh `{ .data = 2, .model = 2 }`)
    {
        const logical = try zml.Sharding.LogicalMesh.init(.{ .data, .model }, &.{ .low_bandwidth, .high_bandwidth }, &.{ 2, 2 });
        const mesh: zml.Sharding.Mesh = try .init("nn_dp_tp", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

        const m: i64 = 16;
        const n: i64 = 512;
        const k: i64 = 512;

        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = k }, .bf16), 1411, 0.5);
        defer x_sl.free(allocator);
        const w_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = n, .k = k }, .f8e4m3fn), 1412, 1.5);
        defer w_sl.free(allocator);
        const s_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = n, .k = @divExact(k, 256) }, .f32), 1413, 0.1, 0.4);
        defer s_sl.free(allocator);

        const RefFn = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return scaledDot(x, w, null, s, .bf16, .k, .{});
            }
        };
        const ShardedFn = struct {
            const In = struct { x: Tensor, w: Tensor, s: Tensor };
            fn body(in: In, _: Shape) Tensor {
                return scaledDot(in.x, in.w, null, in.s, .bf16, .k, .{});
            }
            fn call(x: Tensor, w: Tensor, s: Tensor, m_ptr: *const zml.Sharding.Mesh) Tensor {
                const out_sh = Shape.init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .bf16);
                return zml.ops.manualComputation(body, .{ .x = x, .w = w, .s = s }, out_sh, m_ptr, .{
                    .in_specs = .{ .x = .parse(.{ .m = .data }), .w = .parse(.{ .n = .model }), .s = .parse(.{ .n = .model }) },
                    .out_specs = .parse(.{ .m = .data, .n = .model }),
                });
            }
        };

        var ref_exe = try platform.compileFn(allocator, io, RefFn.call, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_sl.shape),
            Tensor.fromShape(s_sl.shape),
        }, .{});
        defer ref_exe.deinit();

        var sh_exe = try platform.compileFn(allocator, io, ShardedFn.call, .{
            Tensor.fromShape(x_sl.shape).withPartitioning(&mesh, .{ .m = .data }),
            Tensor.fromShape(w_sl.shape).withPartitioning(&mesh, .{ .n = .model }),
            Tensor.fromShape(s_sl.shape).withPartitioning(&mesh, .{ .n = .model }),
            &mesh,
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
        defer sh_exe.deinit();

        var xb = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer xb.deinit();
        var wb = try zml.Buffer.fromSlice(io, platform, w_sl);
        defer wb.deinit();
        var sb = try zml.Buffer.fromSlice(io, platform, s_sl);
        defer sb.deinit();

        var ref_out = try ref_exe.eval(allocator, io, .{ xb, wb, sb });
        defer ref_out.deinit();
        var ref_sl = try ref_out.toSliceAlloc(allocator, io);
        defer ref_sl.free(allocator);

        var x_sh_b = try zml.Buffer.from(io, platform, x_sl.shape.withPartitioning(&mesh, .{ .m = .data }), x_sl.constData(), .{});
        defer x_sh_b.deinit();
        var w_sh_b = try zml.Buffer.from(io, platform, w_sl.shape.withPartitioning(&mesh, .{ .n = .model }), w_sl.constData(), .{});
        defer w_sh_b.deinit();
        var s_sh_b = try zml.Buffer.from(io, platform, s_sl.shape.withPartitioning(&mesh, .{ .n = .model }), s_sl.constData(), .{});
        defer s_sh_b.deinit();

        var sh_out = try sh_exe.eval(allocator, io, .{ x_sh_b, w_sh_b, s_sh_b });
        defer sh_out.deinit();
        try zml.testing.expectClose(io, ref_sl, sh_out, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.04 });
    }

    // 3. 4-device Tier 3 W8A16 (`fp8_block32`, `.f8e8m0`) auto-sharded 2D DPxTP and row-parallel K-sharded all-reduce
    {
        const logical = try zml.Sharding.LogicalMesh.init(.{ .data, .model }, &.{ .low_bandwidth, .high_bandwidth }, &.{ 2, 2 });
        const mesh: zml.Sharding.Mesh = try .init("nn_w8a16_4dev", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

        const m: i64 = 16;
        const n: i64 = 256;
        const k: i64 = 256;
        const sn: i64 = @divExact(n, 32);
        const sk: i64 = @divExact(k, 32);

        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = k }, .bf16), 1421, 0.5);
        defer x_sl.free(allocator);
        const w_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = n, .k = k }, .f8e4m3fn), 1422, 1.5);
        defer w_sl.free(allocator);
        const s_sl = try Slice.alloc(allocator, .init(.{ .n = sn, .k = sk }, .f8e8m0));
        defer s_sl.free(allocator);
        for (0..@intCast(s_sl.shape.count())) |i| {
            s_sl.items(zml.floats.Float8E8M0)[i] = .{ .exponent = @intCast(125 + (i % 4)) };
        }

        const RefFn = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return scaledDot(x, w, null, s, .bf16, .k, .{});
            }
        };
        var ref_exe = try platform.compileFn(allocator, io, RefFn.call, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_sl.shape),
            Tensor.fromShape(s_sl.shape),
        }, .{});
        defer ref_exe.deinit();

        var dp_tp_exe = try platform.compileFn(allocator, io, RefFn.call, .{
            Tensor.fromShape(x_sl.shape).withPartitioning(&mesh, .{ .m = .data }),
            Tensor.fromShape(w_sl.shape).withPartitioning(&mesh, .{ .n = .model }),
            Tensor.fromShape(s_sl.shape).withPartitioning(&mesh, .{ .n = .model }),
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
        defer dp_tp_exe.deinit();

        var tp_k_exe = try platform.compileFn(allocator, io, RefFn.call, .{
            Tensor.fromShape(x_sl.shape).withPartitioning(&mesh, .{ .m = .data, .k = .model }),
            Tensor.fromShape(w_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(s_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
        defer tp_k_exe.deinit();

        var xb = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer xb.deinit();
        var wb = try zml.Buffer.fromSlice(io, platform, w_sl);
        defer wb.deinit();
        var sb = try zml.Buffer.fromSlice(io, platform, s_sl);
        defer sb.deinit();

        var ref_out = try ref_exe.eval(allocator, io, .{ xb, wb, sb });
        defer ref_out.deinit();
        var ref_sl = try ref_out.toSliceAlloc(allocator, io);
        defer ref_sl.free(allocator);

        var x_dp = try zml.Buffer.from(io, platform, x_sl.shape.withPartitioning(&mesh, .{ .m = .data }), x_sl.constData(), .{});
        defer x_dp.deinit();
        var w_tp = try zml.Buffer.from(io, platform, w_sl.shape.withPartitioning(&mesh, .{ .n = .model }), w_sl.constData(), .{});
        defer w_tp.deinit();
        var s_tp = try zml.Buffer.from(io, platform, s_sl.shape.withPartitioning(&mesh, .{ .n = .model }), s_sl.constData(), .{});
        defer s_tp.deinit();
        var dp_tp_out = try dp_tp_exe.eval(allocator, io, .{ x_dp, w_tp, s_tp });
        defer dp_tp_out.deinit();
        try zml.testing.expectClose(io, ref_sl, dp_tp_out, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03 });

        var x_dk = try zml.Buffer.from(io, platform, x_sl.shape.withPartitioning(&mesh, .{ .m = .data, .k = .model }), x_sl.constData(), .{});
        defer x_dk.deinit();
        var w_k = try zml.Buffer.from(io, platform, w_sl.shape.withPartitioning(&mesh, .{ .k = .model }), w_sl.constData(), .{});
        defer w_k.deinit();
        var s_k = try zml.Buffer.from(io, platform, s_sl.shape.withPartitioning(&mesh, .{ .k = .model }), s_sl.constData(), .{});
        defer s_k.deinit();
        var tp_k_out = try tp_k_exe.eval(allocator, io, .{ x_dk, w_k, s_k });
        defer tp_k_out.deinit();
        try zml.testing.expectClose(io, ref_sl, tp_k_out, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03 });
    }
}

test "TPU scaledDot Tier 5 4-device Shardy W8A16 Linear, 2D DPxTP, scale-group guard, and depth>0" {
    const platform = zml.testing.env();
    if (platform.target != .tpu or platform.devices.len < 4) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. 4-device 1D TP K-sharded Linear.forward (bias + global_scale, .bf16 & .f32) across fp8_block32, mxfp8, fp8_block128
    {
        const logical = try zml.Sharding.LogicalMesh.init(.{.model}, &.{.high_bandwidth}, &.{4});
        const mesh: zml.Sharding.Mesh = try .init("nn_w8a16_t5_tp4", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

        const m: i64 = 8;
        const n: i64 = 256;
        const k: i64 = 512;

        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = m, .k = k }, .bf16), 1601, 0.5);
        defer x_sl.free(allocator);
        const w_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = n, .k = k }, .f8e4m3fn), 1602, 1.5);
        defer w_sl.free(allocator);
        const s32_sl = try Slice.alloc(allocator, .init(.{ .n = @divExact(n, 32), .k = @divExact(k, 32) }, .f8e8m0));
        defer s32_sl.free(allocator);
        for (0..@intCast(s32_sl.shape.count())) |i| s32_sl.items(zml.floats.Float8E8M0)[i] = .{ .exponent = @intCast(125 + (i % 4)) };
        const smx_sl = try Slice.alloc(allocator, .init(.{ .n = n, .k = @divExact(k, 32) }, .f8e8m0));
        defer smx_sl.free(allocator);
        for (0..@intCast(smx_sl.shape.count())) |i| smx_sl.items(zml.floats.Float8E8M0)[i] = .{ .exponent = @intCast(125 + (i % 4)) };
        const s128_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = @divExact(n, 128), .k = @divExact(k, 128) }, .f32), 1603, 0.25, 1.5);
        defer s128_sl.free(allocator);
        const bias_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .n = n }, .bf16), 1604, 0.5);
        defer bias_sl.free(allocator);
        const gs_sl = try Slice.alloc(allocator, .init(.{1}, .f32));
        defer gs_sl.free(allocator);
        gs_sl.items(f32)[0] = 0.5;

        const Fn = struct {
            const Outputs = struct {
                b32_bf16: Tensor,
                b32_f32: Tensor,
                mx_bf16: Tensor,
                mx_f32: Tensor,
                b128_bf16: Tensor,
                b128_f32: Tensor,
            };
            fn call(x: Tensor, w: Tensor, s32: Tensor, smx: Tensor, s128: Tensor, bias: Tensor, gs: Tensor) Outputs {
                const l32: Linear = .{
                    .weight = w,
                    .bias = bias,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = .fp8_block32, .scales = s32, .global_scale = .{ .value = gs, .operation = .multiply } },
                };
                const lmx: Linear = .{
                    .weight = w,
                    .bias = bias,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = .mxfp8, .scales = smx, .global_scale = .{ .value = gs, .operation = .multiply } },
                };
                const l128: Linear = .{
                    .weight = w,
                    .bias = bias,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = .fp8_block128, .scales = s128, .global_scale = .{ .value = gs, .operation = .multiply } },
                };
                return .{
                    .b32_bf16 = l32.forward(x, .bf16),
                    .b32_f32 = l32.forward(x, .f32),
                    .mx_bf16 = lmx.forward(x, .bf16),
                    .mx_f32 = lmx.forward(x, .f32),
                    .b128_bf16 = l128.forward(x, .bf16),
                    .b128_f32 = l128.forward(x, .f32),
                };
            }
        };

        var ref_exe = try platform.compileFn(allocator, io, Fn.call, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_sl.shape),
            Tensor.fromShape(s32_sl.shape),
            Tensor.fromShape(smx_sl.shape),
            Tensor.fromShape(s128_sl.shape),
            Tensor.fromShape(bias_sl.shape),
            Tensor.fromShape(gs_sl.shape),
        }, .{});
        defer ref_exe.deinit();

        var sh_exe = try platform.compileFn(allocator, io, Fn.call, .{
            Tensor.fromShape(x_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(w_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(s32_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(smx_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(s128_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(bias_sl.shape).withPartitioning(&mesh, .{}),
            Tensor.fromShape(gs_sl.shape).withPartitioning(&mesh, .{}),
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
        defer sh_exe.deinit();

        var xb = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer xb.deinit();
        var wb = try zml.Buffer.fromSlice(io, platform, w_sl);
        defer wb.deinit();
        var s32b = try zml.Buffer.fromSlice(io, platform, s32_sl);
        defer s32b.deinit();
        var smxb = try zml.Buffer.fromSlice(io, platform, smx_sl);
        defer smxb.deinit();
        var s128b = try zml.Buffer.fromSlice(io, platform, s128_sl);
        defer s128b.deinit();
        var bb = try zml.Buffer.fromSlice(io, platform, bias_sl);
        defer bb.deinit();
        var gsb = try zml.Buffer.fromSlice(io, platform, gs_sl);
        defer gsb.deinit();

        var ref_out: zml.Bufferized(Fn.Outputs) = undefined;
        var ref_runner = try ref_exe.runner(allocator);
        defer ref_runner.deinit(allocator);
        ref_runner.run(io, .{ xb, wb, s32b, smxb, s128b, bb, gsb }, .{&ref_out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Fn.Outputs, &ref_out);

        var x_sh = try zml.Buffer.from(io, platform, x_sl.shape.withPartitioning(&mesh, .{ .k = .model }), x_sl.constData(), .{});
        defer x_sh.deinit();
        var w_sh = try zml.Buffer.from(io, platform, w_sl.shape.withPartitioning(&mesh, .{ .k = .model }), w_sl.constData(), .{});
        defer w_sh.deinit();
        var s32_sh = try zml.Buffer.from(io, platform, s32_sl.shape.withPartitioning(&mesh, .{ .k = .model }), s32_sl.constData(), .{});
        defer s32_sh.deinit();
        var smx_sh = try zml.Buffer.from(io, platform, smx_sl.shape.withPartitioning(&mesh, .{ .k = .model }), smx_sl.constData(), .{});
        defer smx_sh.deinit();
        var s128_sh = try zml.Buffer.from(io, platform, s128_sl.shape.withPartitioning(&mesh, .{ .k = .model }), s128_sl.constData(), .{});
        defer s128_sh.deinit();
        var b_sh = try zml.Buffer.from(io, platform, bias_sl.shape.withPartitioning(&mesh, .{}), bias_sl.constData(), .{});
        defer b_sh.deinit();
        var gs_sh = try zml.Buffer.from(io, platform, gs_sl.shape.withPartitioning(&mesh, .{}), gs_sl.constData(), .{});
        defer gs_sh.deinit();

        var sh_out: zml.Bufferized(Fn.Outputs) = undefined;
        var sh_runner = try sh_exe.runner(allocator);
        defer sh_runner.deinit(allocator);
        sh_runner.run(io, .{ x_sh, w_sh, s32_sh, smx_sh, s128_sh, b_sh, gs_sh }, .{&sh_out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Fn.Outputs, &sh_out);

        inline for (.{ "b32_bf16", "b32_f32", "mx_bf16", "mx_f32", "b128_bf16", "b128_f32" }) |fname| {
            var r_sl = try @field(ref_out, fname).toSliceAlloc(allocator, io);
            defer r_sl.free(allocator);
            try zml.testing.expectClose(io, r_sl, @field(sh_out, fname), .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03 });
        }
    }

    // 2. 2x2 DPxTP: (N=.data, K=.model), pre-quantized (M=.data, K=.model), unaligned N=192 P_n=2 guard, and depth>0 passthrough
    {
        const logical = try zml.Sharding.LogicalMesh.init(.{ .data, .model }, &.{ .low_bandwidth, .high_bandwidth }, &.{ 2, 2 });
        const mesh: zml.Sharding.Mesh = try .init("nn_w8a16_t5_2x2", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

        const x_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = 16, .k = 256 }, .bf16), 1611, 0.5);
        defer x_sl.free(allocator);
        const w_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 256, .k = 256 }, .f8e4m3fn), 1612, 1.5);
        defer w_sl.free(allocator);
        const s_sl = try Slice.alloc(allocator, .init(.{ .n = 8, .k = 8 }, .f8e8m0));
        defer s_sl.free(allocator);
        for (0..@intCast(s_sl.shape.count())) |i| s_sl.items(zml.floats.Float8E8M0)[i] = .{ .exponent = @intCast(125 + (i % 4)) };

        const xpq_sl = try fillRandomF8TestSlice(allocator, .init(.{ .m = 16, .k = 256 }, .f8e4m3fn), 1613, 1.0);
        defer xpq_sl.free(allocator);
        const lspq_sl = try Slice.alloc(allocator, .init(.{ .m = 16, .k = 8 }, .f8e8m0));
        defer lspq_sl.free(allocator);
        for (0..@intCast(lspq_sl.shape.count())) |i| lspq_sl.items(zml.floats.Float8E8M0)[i] = .{ .exponent = @intCast(125 + (i % 3)) };

        const xua_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = 16, .k = 128 }, .bf16), 1614, 0.5);
        defer xua_sl.free(allocator);
        const wua_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 192, .k = 128 }, .f8e4m3fn), 1615, 1.5);
        defer wua_sl.free(allocator);
        const sua_sl = try fillRandomF32ScaleSlice(allocator, .init(.{ .n = 2, .k = 1 }, .f32), 1616, 0.25, 1.5);
        defer sua_sl.free(allocator);

        const bias_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .n = 256 }, .bf16), 1617, 0.5);
        defer bias_sl.free(allocator);
        const gs_sl = try Slice.alloc(allocator, .init(.{1}, .f32));
        defer gs_sl.free(allocator);
        gs_sl.items(f32)[0] = 0.5;

        const RefFn = struct {
            const Outputs = struct {
                nk: Tensor,
                pq_mk: Tensor,
                unaligned_n: Tensor,
                depth_lin: Tensor,
            };
            fn call(x: Tensor, w: Tensor, s: Tensor, xpq: Tensor, lspq: Tensor, xua: Tensor, wua: Tensor, sua: Tensor, bias: Tensor, gs: Tensor) Outputs {
                const lin: Linear = .{
                    .weight = w,
                    .bias = bias,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = .fp8_block32, .scales = s, .global_scale = .{ .value = gs, .operation = .multiply } },
                };
                return .{
                    .nk = scaledDot(x, w, null, s, .bf16, .k, .{}),
                    .pq_mk = scaledDot(xpq, w, lspq, s, .f32, .k, .{}),
                    .unaligned_n = scaledDot(xua, wua, null, sua, .bf16, .k, .{}),
                    .depth_lin = lin.forward(x, .bf16),
                };
            }
        };

        const ShardedFn = struct {
            const Outputs = RefFn.Outputs;
            const ManualIn = struct { x: Tensor, w: Tensor, s: Tensor, bias: Tensor, gs: Tensor, mesh: *const zml.Sharding.Mesh };
            fn manualBody(in: ManualIn, _: Shape) Tensor {
                const lin: Linear = .{
                    .weight = in.w,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = .fp8_block32, .scales = in.s },
                };
                const part = lin.forward(in.x, .f32);
                const reduced = zml.ops.allReduceOnAxis(part, Tensor.add, in.mesh, .model);
                return reduced
                    .mul(in.gs.asScalar().broad(reduced.shape()))
                    .add(in.bias.convert(.f32).broad(reduced.shape()))
                    .convert(.bf16);
            }
            fn call(x: Tensor, x_nk: Tensor, w: Tensor, s: Tensor, wn: Tensor, sn: Tensor, xpq: Tensor, lspq: Tensor, xua: Tensor, wua: Tensor, sua: Tensor, bias: Tensor, gs: Tensor, m_ptr: *const zml.Sharding.Mesh) Outputs {
                const depth_out = zml.ops.manualComputation(
                    manualBody,
                    .{ .x = x, .w = w, .s = s, .bias = bias, .gs = gs, .mesh = m_ptr },
                    Shape.init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .bf16),
                    m_ptr,
                    .{
                        .in_specs = .{
                            .x = .parse(.{ .m = .data, .k = .model }),
                            .w = .parse(.{ .k = .model }),
                            .s = .parse(.{ .k = .model }),
                            .bias = .replicated,
                            .gs = .replicated,
                        },
                        .out_specs = .parse(.{ .m = .data }),
                    },
                );
                return .{
                    .nk = scaledDot(x_nk, wn, null, sn, .bf16, .k, .{}),
                    .pq_mk = scaledDot(xpq, w, lspq, s, .f32, .k, .{}),
                    .unaligned_n = scaledDot(xua, wua, null, sua, .bf16, .k, .{}),
                    .depth_lin = depth_out,
                };
            }
        };

        var ref_exe = try platform.compileFn(allocator, io, RefFn.call, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_sl.shape),
            Tensor.fromShape(s_sl.shape),
            Tensor.fromShape(xpq_sl.shape),
            Tensor.fromShape(lspq_sl.shape),
            Tensor.fromShape(xua_sl.shape),
            Tensor.fromShape(wua_sl.shape),
            Tensor.fromShape(sua_sl.shape),
            Tensor.fromShape(bias_sl.shape),
            Tensor.fromShape(gs_sl.shape),
        }, .{});
        defer ref_exe.deinit();

        var sh_exe = try platform.compileFn(allocator, io, ShardedFn.call, .{
            Tensor.fromShape(x_sl.shape).withPartitioning(&mesh, .{ .m = .data, .k = .model }),
            Tensor.fromShape(x_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(w_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(s_sl.shape).withPartitioning(&mesh, .{ .k = .model }),
            Tensor.fromShape(w_sl.shape).withPartitioning(&mesh, .{ .n = .data, .k = .model }),
            Tensor.fromShape(s_sl.shape).withPartitioning(&mesh, .{ .n = .data, .k = .model }),
            Tensor.fromShape(xpq_sl.shape).withPartitioning(&mesh, .{ .m = .data, .k = .model }),
            Tensor.fromShape(lspq_sl.shape).withPartitioning(&mesh, .{ .m = .data, .k = .model }),
            Tensor.fromShape(xua_sl.shape).withPartitioning(&mesh, .{ .m = .data }),
            Tensor.fromShape(wua_sl.shape).withPartitioning(&mesh, .{ .n = .model }),
            Tensor.fromShape(sua_sl.shape).withPartitioning(&mesh, .{ .n = .model }),
            Tensor.fromShape(bias_sl.shape).withPartitioning(&mesh, .{}),
            Tensor.fromShape(gs_sl.shape).withPartitioning(&mesh, .{}),
            &mesh,
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
        defer sh_exe.deinit();

        var xb = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer xb.deinit();
        var wb = try zml.Buffer.fromSlice(io, platform, w_sl);
        defer wb.deinit();
        var sb = try zml.Buffer.fromSlice(io, platform, s_sl);
        defer sb.deinit();
        var xpqb = try zml.Buffer.fromSlice(io, platform, xpq_sl);
        defer xpqb.deinit();
        var lspqb = try zml.Buffer.fromSlice(io, platform, lspq_sl);
        defer lspqb.deinit();
        var xuab = try zml.Buffer.fromSlice(io, platform, xua_sl);
        defer xuab.deinit();
        var wuab = try zml.Buffer.fromSlice(io, platform, wua_sl);
        defer wuab.deinit();
        var suab = try zml.Buffer.fromSlice(io, platform, sua_sl);
        defer suab.deinit();
        var bb = try zml.Buffer.fromSlice(io, platform, bias_sl);
        defer bb.deinit();
        var gsb = try zml.Buffer.fromSlice(io, platform, gs_sl);
        defer gsb.deinit();

        var ref_out: zml.Bufferized(RefFn.Outputs) = undefined;
        var ref_runner = try ref_exe.runner(allocator);
        defer ref_runner.deinit(allocator);
        ref_runner.run(io, .{ xb, wb, sb, xpqb, lspqb, xuab, wuab, suab, bb, gsb }, .{&ref_out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(RefFn.Outputs, &ref_out);

        var x_sh = try zml.Buffer.from(io, platform, x_sl.shape.withPartitioning(&mesh, .{ .m = .data, .k = .model }), x_sl.constData(), .{});
        defer x_sh.deinit();
        var x_nk_sh = try zml.Buffer.from(io, platform, x_sl.shape.withPartitioning(&mesh, .{ .k = .model }), x_sl.constData(), .{});
        defer x_nk_sh.deinit();
        var w_sh = try zml.Buffer.from(io, platform, w_sl.shape.withPartitioning(&mesh, .{ .k = .model }), w_sl.constData(), .{});
        defer w_sh.deinit();
        var s_sh = try zml.Buffer.from(io, platform, s_sl.shape.withPartitioning(&mesh, .{ .k = .model }), s_sl.constData(), .{});
        defer s_sh.deinit();
        var wn_sh = try zml.Buffer.from(io, platform, w_sl.shape.withPartitioning(&mesh, .{ .n = .data, .k = .model }), w_sl.constData(), .{});
        defer wn_sh.deinit();
        var sn_sh = try zml.Buffer.from(io, platform, s_sl.shape.withPartitioning(&mesh, .{ .n = .data, .k = .model }), s_sl.constData(), .{});
        defer sn_sh.deinit();
        var xpq_sh = try zml.Buffer.from(io, platform, xpq_sl.shape.withPartitioning(&mesh, .{ .m = .data, .k = .model }), xpq_sl.constData(), .{});
        defer xpq_sh.deinit();
        var lspq_sh = try zml.Buffer.from(io, platform, lspq_sl.shape.withPartitioning(&mesh, .{ .m = .data, .k = .model }), lspq_sl.constData(), .{});
        defer lspq_sh.deinit();
        var xua_sh = try zml.Buffer.from(io, platform, xua_sl.shape.withPartitioning(&mesh, .{ .m = .data }), xua_sl.constData(), .{});
        defer xua_sh.deinit();
        var wua_sh = try zml.Buffer.from(io, platform, wua_sl.shape.withPartitioning(&mesh, .{ .n = .model }), wua_sl.constData(), .{});
        defer wua_sh.deinit();
        var sua_sh = try zml.Buffer.from(io, platform, sua_sl.shape.withPartitioning(&mesh, .{ .n = .model }), sua_sl.constData(), .{});
        defer sua_sh.deinit();
        var b_sh = try zml.Buffer.from(io, platform, bias_sl.shape.withPartitioning(&mesh, .{}), bias_sl.constData(), .{});
        defer b_sh.deinit();
        var gs_sh = try zml.Buffer.from(io, platform, gs_sl.shape.withPartitioning(&mesh, .{}), gs_sl.constData(), .{});
        defer gs_sh.deinit();

        var sh_out: zml.Bufferized(ShardedFn.Outputs) = undefined;
        var sh_runner = try sh_exe.runner(allocator);
        defer sh_runner.deinit(allocator);
        sh_runner.run(io, .{ x_sh, x_nk_sh, w_sh, s_sh, wn_sh, sn_sh, xpq_sh, lspq_sh, xua_sh, wua_sh, sua_sh, b_sh, gs_sh }, .{&sh_out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(ShardedFn.Outputs, &sh_out);

        inline for (.{ "nk", "pq_mk", "unaligned_n", "depth_lin" }) |fname| {
            var r_sl = try @field(ref_out, fname).toSliceAlloc(allocator, io);
            defer r_sl.free(allocator);
            try zml.testing.expectClose(io, r_sl, @field(sh_out, fname), .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03 });
        }
    }
}

fn emitTpuScaledDotMlir(
    allocator: std.mem.Allocator,
    io: std.Io,
    base_platform: *const zml.Platform,
    lhs_shape: Shape,
    rhs_shape: Shape,
    rhs_scale_shape: Shape,
    out_dtype: DataType,
    contract_tag: anytype,
) ![]u8 {
    const func_dialect = @import("mlir/dialects/func");
    var tpu_platform = base_platform.*;
    tpu_platform.target = .tpu;

    var compiler: zml.Compiler = .init(allocator, io, &tpu_platform, .{});
    defer compiler.deinit();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = compiler.pushBlock(block);

    _ = block.addArgument(mlirx.Type.rankedTensor(compiler.mlir_ctx, lhs_shape), compiler.unknown_location);
    const lhs_t = Tensor.fromShape(lhs_shape);
    scope.registerTensorAsBlockArgument(lhs_t.id, 0);

    _ = block.addArgument(mlirx.Type.rankedTensor(compiler.mlir_ctx, rhs_shape), compiler.unknown_location);
    const rhs_t = Tensor.fromShape(rhs_shape);
    scope.registerTensorAsBlockArgument(rhs_t.id, 1);

    _ = block.addArgument(mlirx.Type.rankedTensor(compiler.mlir_ctx, rhs_scale_shape), compiler.unknown_location);
    const rs_t = Tensor.fromShape(rhs_scale_shape);
    scope.registerTensorAsBlockArgument(rs_t.id, 2);

    compiler.activate();
    const out_t = scaledDot(lhs_t, rhs_t, null, rs_t, out_dtype, contract_tag, .{});
    _ = func_dialect.returns(compiler.mlir_ctx, &.{out_t.value()}, compiler.unknown_location).appendTo(block);
    compiler.deactivate();

    scope.pop();

    _ = func_dialect.func(compiler.mlir_ctx, .{
        .name = "main",
        .block = block,
        .location = compiler.unknown_location,
        .verify = false,
    }).appendTo(compiler.module.body());

    try compiler.mlir_pass_manager.runOnOp(compiler.module.operation());

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try aw.writer.print("{f}", .{compiler.module.operation().fmt(.{ .debug_info = false })});
    return aw.toOwnedSlice();
}

test "TPU scaledDot MLIR Tier 1/2/3 dispatch, N-block expansion, and u8/f8e8m0 E8M0" {
    const platform = zml.testing.env();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Tier 1 per-channel -> native FP8 dot_general, no xla.scaled_dot
    {
        const mlir_str = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 16, .k = 256 }, .bf16),
            .init(.{ .n = 128, .k = 256 }, .f8e4m3fn),
            .init(.{ .n = 128, .k = 1 }, .f32),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.dot_general") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "xla.scaled_dot") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "scaled_dot_unmatched") == null);
    }

    // 2. Tier 2 N=384, K=1024, [2, 2] -> bn_s=256 (NOT 192)
    {
        const mlir_str = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 16, .k = 1024 }, .bf16),
            .init(.{ .n = 384, .k = 1024 }, .f8e4m3fn),
            .init(.{ .n = 2, .k = 2 }, .f32),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x256x2xf32>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x192x2xf32>") == null);
    }

    // 3. Tier 2 N=300, K=1024, [2, 2] -> bn_s=256 (NOT 150)
    {
        const mlir_str = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 16, .k = 1024 }, .bf16),
            .init(.{ .n = 300, .k = 1024 }, .f8e4m3fn),
            .init(.{ .n = 2, .k = 2 }, .f32),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x256x2xf32>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x150x2xf32>") == null);
    }

    // 4. Tier 2 N=640, K=512, [2, 2] -> bn_s=512 (NOT 320)
    {
        const mlir_str = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 16, .k = 512 }, .bf16),
            .init(.{ .n = 640, .k = 512 }, .f8e4m3fn),
            .init(.{ .n = 2, .k = 2 }, .f32),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x512x2xf32>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x320x2xf32>") == null);
    }

    // 5. Tier 2 multi-free [n0=2, n1=384], K=1024, [2, 2, 2] -> bn_s=256 (NOT 192)
    {
        const mlir_str = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 16, .k = 1024 }, .bf16),
            .init(.{ .n0 = 2, .n1 = 384, .k = 1024 }, .f8e4m3fn),
            .init(.{ .n0 = 2, .n1 = 2, .k = 2 }, .f32),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x2x256x2xf32>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x2x192x2xf32>") == null);
    }

    // 6. Tier 2 .u8 and .f8e8m0 E8M0 scale decode -> bit-assembly, no ui8->f32 convert
    inline for (.{ DataType.u8, DataType.f8e8m0 }) |scale_dt| {
        const mlir_str = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 16, .k = 512 }, .bf16),
            .init(.{ .n = 128, .k = 512 }, .f8e4m3fn),
            .init(.{ .n = 128, .k = 2 }, scale_dt),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.shift_left") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "2143289344") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "xui8>) -> tensor<128x2xf32>") == null);
    }

    // 7. Tier 3A fp8_block128 -> Mosaic W8A16 tpu_custom_call, no stablehlo.dot_general, no xla.scaled_dot
    {
        const mlir_str = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 16, .k = 256 }, .bf16),
            .init(.{ .n = 128, .k = 256 }, .f8e4m3fn),
            .init(.{ .n = 1, .k = 2 }, .f32),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.dot_general") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "xla.scaled_dot") == null);
    }

    // 8. Tier 3A fp8_block32 (.u8, .f8e8m0, .bf16, .f32), mxfp8, and per-row/K<256 fp8_block128 -> W8A16 tpu_custom_call
    {
        inline for (.{ DataType.u8, DataType.f8e8m0, DataType.bf16, DataType.f32 }) |s_dt| {
            const mlir_b32 = try emitTpuScaledDotMlir(
                allocator,
                io,
                platform,
                .init(.{ .m = 8, .k = 512 }, .bf16),
                .init(.{ .n = 512, .k = 512 }, .f8e4m3fn),
                .init(.{ .n = 16, .k = 16 }, s_dt),
                .bf16,
                .k,
            );
            defer allocator.free(mlir_b32);
            try std.testing.expect(std.mem.indexOf(u8, mlir_b32, "tpu_custom_call") != null);
            try std.testing.expect(std.mem.indexOf(u8, mlir_b32, "stablehlo.dot_general") == null);
            try std.testing.expect(std.mem.indexOf(u8, mlir_b32, "tensor<512x512xbf16>") == null);
        }

        const mlir_mx = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 512, .k = 256 }, .bf16),
            .init(.{ .n = 512, .k = 256 }, .f8e4m3fn),
            .init(.{ .n = 512, .k = 8 }, .f8e8m0),
            .f32,
            .k,
        );
        defer allocator.free(mlir_mx);
        try std.testing.expect(std.mem.indexOf(u8, mlir_mx, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_mx, "stablehlo.dot_general") == null);

        const mlir_k128 = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 3, .k = 128 }, .bf16),
            .init(.{ .n = 64, .k = 128 }, .f8e4m3fn),
            .init(.{ .n = 1, .k = 1 }, .f32),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_k128);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k128, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k128, "stablehlo.dot_general") == null);
    }

    // 9. Tier 3B fallback: mxfp4 (.f4e2m1) and nvfp4 (.f4e2m1) still lower to stablehlo.dot_general
    {
        const mlir_mx4 = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 8, .k = 128 }, .bf16),
            .init(.{ .n = 64, .k = 128 }, .f4e2m1),
            .init(.{ .n = 64, .k = 4 }, .f8e8m0),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_mx4);
        try std.testing.expect(std.mem.indexOf(u8, mlir_mx4, "stablehlo.dot_general") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_mx4, "tpu_custom_call") == null);

        const mlir_nv4 = try emitTpuScaledDotMlir(
            allocator,
            io,
            platform,
            .init(.{ .m = 8, .k = 128 }, .bf16),
            .init(.{ .n = 64, .k = 128 }, .f4e2m1),
            .init(.{ .n = 64, .k = 8 }, .f8e4m3fn),
            .bf16,
            .k,
        );
        defer allocator.free(mlir_nv4);
        try std.testing.expect(std.mem.indexOf(u8, mlir_nv4, "stablehlo.dot_general") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_nv4, "tpu_custom_call") == null);
    }
}

fn countSubstrings(haystack: []const u8, needle: []const u8) usize {
    var count: usize = 0;
    var idx: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, idx, needle)) |pos| {
        count += 1;
        idx = pos + needle.len;
    }
    return count;
}

fn emitTpuShardedScaledDotMlir(
    allocator: std.mem.Allocator,
    io: std.Io,
    cpu_platform: *const zml.Platform,
    mesh: *const zml.Sharding.Mesh,
    lhs_shape: Shape,
    rhs_shape: Shape,
    rhs_scale_shape: Shape,
    wrap_outer_manual: bool,
) ![]u8 {
    const func_dialect = @import("mlir/dialects/func");
    const shardy_dialect = @import("mlir/dialects/shardy");
    var tpu_platform = cpu_platform.*;
    tpu_platform.target = .tpu;

    var compiler: zml.Compiler = .init(allocator, io, &tpu_platform, .{
        .meshes = &.{ cpu_platform.replicated_mesh, mesh },
        .partitioner = .shardy,
    });
    defer compiler.deinit();

    for (compiler.meshes) |shd| {
        _ = shardy_dialect.mesh(compiler.mlir_ctx, shd.name, shd.sdyMeshAttr(compiler.mlir_ctx), compiler.unknown_location).appendTo(compiler.module.body());
    }

    const block = mlir.Block.init(&.{}, &.{});
    const scope = compiler.pushBlock(block);

    _ = block.addArgument(mlirx.Type.rankedTensor(compiler.mlir_ctx, lhs_shape), compiler.unknown_location);
    const lhs_t = Tensor.fromShape(lhs_shape);
    scope.registerTensorAsBlockArgument(lhs_t.id, 0);

    _ = block.addArgument(mlirx.Type.rankedTensor(compiler.mlir_ctx, rhs_shape), compiler.unknown_location);
    const rhs_t = Tensor.fromShape(rhs_shape);
    scope.registerTensorAsBlockArgument(rhs_t.id, 1);

    _ = block.addArgument(mlirx.Type.rankedTensor(compiler.mlir_ctx, rhs_scale_shape), compiler.unknown_location);
    const rs_t = Tensor.fromShape(rhs_scale_shape);
    scope.registerTensorAsBlockArgument(rs_t.id, 2);

    compiler.activate();
    const out_t = if (wrap_outer_manual) blk: {
        const Local = struct {
            fn body(in: struct { x: Tensor, w: Tensor, rs: Tensor }, _: Shape) Tensor {
                return scaledDot(in.x, in.w, null, in.rs, .bf16, .k, .{});
            }
        };
        break :blk zml.ops.manualComputation(
            Local.body,
            .{ .x = lhs_t, .w = rhs_t, .rs = rs_t },
            Shape.init(.{ .m = lhs_shape.dim(0), .n = rhs_shape.dim(0) }, .bf16),
            mesh,
            .{
                .in_specs = .{
                    .x = .parse(.{ .m = .data }),
                    .w = .parse(.{ .n = .model }),
                    .rs = .parse(.{ .n = .model }),
                },
                .out_specs = .parse(.{ .m = .data, .n = .model }),
            },
        );
    } else scaledDot(lhs_t, rhs_t, null, rs_t, .bf16, .k, .{});

    _ = func_dialect.returns(compiler.mlir_ctx, &.{out_t.value()}, compiler.unknown_location).appendTo(block);
    compiler.deactivate();

    scope.pop();

    _ = func_dialect.func(compiler.mlir_ctx, .{
        .name = "main",
        .block = block,
        .location = compiler.unknown_location,
        .verify = false,
    }).appendTo(compiler.module.body());

    try compiler.mlir_pass_manager.runOnOp(compiler.module.operation());

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try aw.writer.print("{f}", .{compiler.module.operation().fmt(.{ .debug_info = false })});
    return aw.toOwnedSlice();
}

test "TPU Tier 3 W8A16 Shardy auto-manualComputation, K all-reduce, unaligned safety, and depth>0 passthrough" {
    if (comptime !zml.Target.cpu.isEnabled()) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const cpu_platform = try zml.Platform.init(allocator, io, .cpu, .{
        .cpu = .{ .device_count = 4 },
        .physical_mesh = .auto,
    });
    defer cpu_platform.deinit(allocator, io);
    const logical = try zml.Sharding.LogicalMesh.init(.{ .data, .model }, &.{ .low_bandwidth, .high_bandwidth }, &.{ 2, 2 });
    const mesh = try cpu_platform.registerMesh("dp2_tp2", logical);

    // 1. 2D DPxTP (M=.data, N=.model) aligned to fp8_block32 -> 1 sdy.manual_computation + tpu_custom_call, no all_reduce
    {
        const mlir_str = try emitTpuShardedScaledDotMlir(
            allocator,
            io,
            cpu_platform,
            mesh,
            Shape.init(.{ .m = 16, .k = 256 }, .bf16).withPartitioning(mesh, .{ .m = .data }),
            Shape.init(.{ .n = 256, .k = 256 }, .f8e4m3fn).withPartitioning(mesh, .{ .n = .model }),
            Shape.init(.{ .n = 8, .k = 8 }, .u8).withPartitioning(mesh, .{ .n = .model }),
            false,
        );
        defer allocator.free(mlir_str);
        try std.testing.expectEqual(@as(usize, 1), countSubstrings(mlir_str, "sdy.manual_computation"));
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.all_reduce") == null);
    }

    // 2. Row-parallel K sharded (.model) on fp8_block32 -> 1 sdy.manual_computation + tpu_custom_call + stablehlo.all_reduce
    {
        const mlir_str = try emitTpuShardedScaledDotMlir(
            allocator,
            io,
            cpu_platform,
            mesh,
            Shape.init(.{ .m = 16, .k = 256 }, .bf16).withPartitioning(mesh, .{ .m = .data, .k = .model }),
            Shape.init(.{ .n = 128, .k = 256 }, .f8e4m3fn).withPartitioning(mesh, .{ .k = .model }),
            Shape.init(.{ .n = 4, .k = 8 }, .f8e8m0).withPartitioning(mesh, .{ .k = .model }),
            false,
        );
        defer allocator.free(mlir_str);
        try std.testing.expectEqual(@as(usize, 1), countSubstrings(mlir_str, "sdy.manual_computation"));
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.all_reduce") != null);
    }

    // 3. Unaligned N on fp8_block128 (N=256, P_n=2 -> local_n=128 aligned; but N=192, rs_n=2 -> unaligned!):
    //    Replicates unaligned N (or falls back cleanly to Tier 3B stablehlo.dot_general without splitting scale blocks).
    {
        const mlir_unaligned = try emitTpuShardedScaledDotMlir(
            allocator,
            io,
            cpu_platform,
            mesh,
            Shape.init(.{ .m = 16, .k = 128 }, .bf16),
            Shape.init(.{ .n = 192, .k = 128 }, .f8e4m3fn).withPartitioning(mesh, .{ .n = .model }),
            Shape.init(.{ .n = 2, .k = 1 }, .f32).withPartitioning(mesh, .{ .n = .model }),
            false,
        );
        defer allocator.free(mlir_unaligned);
        try std.testing.expect(std.mem.indexOf(u8, mlir_unaligned, "stablehlo.dot_general") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_unaligned, "sdy.manual_computation") == null);
    }

    // 4. manual_computation_depth > 0 passthrough -> strictly 1 outer sdy.manual_computation (no nested manual_computation)
    {
        const mlir_nested = try emitTpuShardedScaledDotMlir(
            allocator,
            io,
            cpu_platform,
            mesh,
            Shape.init(.{ .m = 16, .k = 256 }, .bf16).withPartitioning(mesh, .{ .m = .data }),
            Shape.init(.{ .n = 256, .k = 256 }, .f8e4m3fn).withPartitioning(mesh, .{ .n = .model }),
            Shape.init(.{ .n = 8, .k = 8 }, .f8e8m0).withPartitioning(mesh, .{ .n = .model }),
            true,
        );
        defer allocator.free(mlir_nested);
        try std.testing.expectEqual(@as(usize, 1), countSubstrings(mlir_nested, "sdy.manual_computation"));
        try std.testing.expect(std.mem.indexOf(u8, mlir_nested, "tpu_custom_call") != null);
    }
}

test "TPU scaledDot Tier 2 2D N-block scales (N=384, 300, 640) and u8 E8M0 scales" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const x1024_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = 16, .k = 1024 }, .bf16), 1501, 0.5);
    defer x1024_sl.free(allocator);
    const w384_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 384, .k = 1024 }, .f8e4m3fn), 1502, 1.5);
    defer w384_sl.free(allocator);
    const w300_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 300, .k = 1024 }, .f8e4m3fn), 1503, 1.5);
    defer w300_sl.free(allocator);
    const s22_sl = try Slice.alloc(allocator, .init(.{ .n = 2, .k = 2 }, .f32));
    defer s22_sl.free(allocator);
    s22_sl.items(f32)[0] = 0.25;
    s22_sl.items(f32)[1] = 0.5;
    s22_sl.items(f32)[2] = 2.5;
    s22_sl.items(f32)[3] = 3.0;

    const x512_sl = try fillRandomBf16TestSlice(allocator, .init(.{ .m = 16, .k = 512 }, .bf16), 1504, 0.5);
    defer x512_sl.free(allocator);
    const w640_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 640, .k = 512 }, .f8e4m3fn), 1505, 1.5);
    defer w640_sl.free(allocator);
    const w128_sl = try fillRandomF8TestSlice(allocator, .init(.{ .n = 128, .k = 512 }, .f8e4m3fn), 1506, 1.5);
    defer w128_sl.free(allocator);
    const su8_sl = try Slice.alloc(allocator, .init(.{ .n = 128, .k = 2 }, .u8));
    defer su8_sl.free(allocator);
    const u8_exps = [_]u8{ 127, 128, 0, 126 };
    for (0..@intCast(su8_sl.shape.count())) |i| su8_sl.items(u8)[i] = u8_exps[i % u8_exps.len];

    var x1024_b = try zml.Buffer.fromSlice(io, platform, x1024_sl);
    defer x1024_b.deinit();
    var w384_b = try zml.Buffer.fromSlice(io, platform, w384_sl);
    defer w384_b.deinit();
    var w300_b = try zml.Buffer.fromSlice(io, platform, w300_sl);
    defer w300_b.deinit();
    var s22_b = try zml.Buffer.fromSlice(io, platform, s22_sl);
    defer s22_b.deinit();
    var x512_b = try zml.Buffer.fromSlice(io, platform, x512_sl);
    defer x512_b.deinit();
    var w640_b = try zml.Buffer.fromSlice(io, platform, w640_sl);
    defer w640_b.deinit();
    var w128_b = try zml.Buffer.fromSlice(io, platform, w128_sl);
    defer w128_b.deinit();
    var su8_b = try zml.Buffer.fromSlice(io, platform, su8_sl);
    defer su8_b.deinit();

    const Local = struct {
        const Outputs = struct {
            out384: Tensor,
            ref384: Tensor,
            out300: Tensor,
            ref300: Tensor,
            out640: Tensor,
            ref640: Tensor,
            outu8: Tensor,
            refu8: Tensor,
        };
        fn forward(x1024: Tensor, w384: Tensor, w300: Tensor, s22: Tensor, x512: Tensor, w640: Tensor, w128: Tensor, su8: Tensor) Outputs {
            const q1024 = quantization.quantizeBlockFp8(x1024, .k, 512, .f8e4m3fn, .f32);
            const x1024_deq = dequantizeToBf16Tpu(q1024.values, q1024.scales).convert(.f32);
            const q512 = quantization.quantizeBlockFp8(x512, .k, 256, .f8e4m3fn, .f32);
            const x512_deq = dequantizeToBf16Tpu(q512.values, q512.scales).convert(.f32);
            return .{
                .out384 = scaledDot(x1024, w384, null, s22, .f32, .k, .{}),
                .ref384 = x1024_deq.dot(dequantizeToBf16Tpu(w384, s22).convert(.f32), .k),
                .out300 = scaledDot(x1024, w300, null, s22, .f32, .k, .{}),
                .ref300 = x1024_deq.dot(dequantizeToBf16Tpu(w300, s22).convert(.f32), .k),
                .out640 = scaledDot(x512, w640, null, s22, .f32, .k, .{}),
                .ref640 = x512_deq.dot(dequantizeToBf16Tpu(w640, s22).convert(.f32), .k),
                .outu8 = scaledDot(x512, w128, null, su8, .f32, .k, .{}),
                .refu8 = x512_deq.dot(dequantizeToBf16Tpu(w128, su8).convert(.f32), .k),
            };
        }
    };

    var exe = try platform.compileFn(allocator, io, Local.forward, .{
        Tensor.fromShape(x1024_sl.shape),
        Tensor.fromShape(w384_sl.shape),
        Tensor.fromShape(w300_sl.shape),
        Tensor.fromShape(s22_sl.shape),
        Tensor.fromShape(x512_sl.shape),
        Tensor.fromShape(w640_sl.shape),
        Tensor.fromShape(w128_sl.shape),
        Tensor.fromShape(su8_sl.shape),
    }, .{});
    defer exe.deinit();

    var out: zml.Bufferized(Local.Outputs) = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{ x1024_b, w384_b, w300_b, s22_b, x512_b, w640_b, w128_b, su8_b }, .{&out}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Local.Outputs, &out);

    inline for (.{
        .{ "ref384", "out384" },
        .{ "ref300", "out300" },
        .{ "ref640", "out640" },
        .{ "refu8", "outu8" },
    }) |pair| {
        var r = try @field(out, pair[0]).toSliceAlloc(allocator, io);
        defer r.free(allocator);
        try zml.testing.expectClose(io, r, @field(out, pair[1]), .{ .absolute_tolerance = 0.5, .relative_tolerance = 0.04 });
    }
}

fn stripTagsTpu(t: Tensor) Tensor {
    var res = t;
    res._shape._tags.clear();
    res._shape._tags.resize(t.rank()) catch unreachable;
    @memset(res._shape._tags.slice(), Shape.TagUnknown);
    return res;
}

fn decodeScaleToF32Tpu(scale: Tensor) Tensor {
    if (scale.dtype() == .f32) return scale;
    if (scale.dtype() == .f8e8m0 or scale.dtype() == .u8) {
        return quantization.decodeE8m0ToF32(scale);
    }
    return scale.convert(.f32);
}

fn inferBlockSizeTpuWithHint(dim: i64, scale_dim: i64, block_k_hint: ?i64) i64 {
    stdx.debug.assert(dim > 0 and scale_dim > 0, "inferBlockSizeTpu expects positive dims, got dim={}, scale_dim={}", .{ dim, scale_dim });
    if (scale_dim == dim) return 1;
    if (scale_dim == 1) return dim;
    if (block_k_hint) |bk| {
        if (bk > 0 and (std.math.divCeil(i64, dim, bk) catch 0) == scale_dim) return bk;
    }
    const min_b = std.math.divCeil(i64, dim, scale_dim) catch unreachable;
    const max_b = @divFloor(dim - 1, scale_dim - 1);
    stdx.debug.assert(min_b <= max_b, "incompatible scale_dim={} for dim={}", .{ scale_dim, dim });
    var b: i64 = 2;
    const limit = @max(dim, 512);
    while (b <= limit) {
        if ((std.math.divCeil(i64, dim, b) catch 0) == scale_dim) return b;
        if (b > @divFloor(std.math.maxInt(i64), 2)) break;
        b *= 2;
    }
    const first_256 = (std.math.divCeil(i64, @max(@as(i64, 256), min_b), 256) catch unreachable) * 256;
    if (first_256 <= max_b) return first_256;
    if (@mod(dim, scale_dim) == 0) return @divExact(dim, scale_dim);
    return min_b;
}

fn inferBlockSizeTpu(dim: i64, scale_dim: i64) i64 {
    return inferBlockSizeTpuWithHint(dim, scale_dim, null);
}

fn inferTier2BlockK(k: i64, scale_k: i64) ?i64 {
    if (scale_k <= 1 or k <= 0) return null;
    const min_b = std.math.divCeil(i64, k, scale_k) catch return null;
    const max_b = @divFloor(k - 1, scale_k - 1);
    if (min_b > max_b) return null;
    var b: i64 = 256;
    while (b <= max_b) {
        if (b >= min_b) return b;
        if (b > @divFloor(std.math.maxInt(i64), 2)) break;
        b *= 2;
    }
    const first_256 = std.math.divCeil(i64, @max(@as(i64, 256), min_b), 256) catch return null;
    const cand = first_256 * 256;
    if (cand <= max_b) return cand;
    return null;
}

fn dequantizeToBf16Tpu(values: Tensor, scales: ?Tensor) Tensor {
    if (scales == null) {
        if (values.dtype() == .bf16) return values;
        if (values.dtype() == .f8e8m0) {
            return quantization.decodeE8m0ToF32(values).convert(.bf16);
        }
        return values.convert(.bf16);
    }
    const s_raw = scales.?;
    const val_f32: Tensor = if (values.dtype() == .f8e8m0)
        quantization.decodeE8m0ToF32(values)
    else
        values.convert(.f32);
    const val_f32_shape = val_f32.shape();
    const s_f32: Tensor = if (s_raw.rank() != values.rank() and s_raw.shape().count() == 1)
        decodeScaleToF32Tpu(s_raw).asScalar().broad(val_f32_shape)
    else blk: {
        stdx.debug.assert(s_raw.rank() == values.rank(), "scaledDot TPU Tier 3 expects scale rank {} == operand rank {}, got {f} and {f}", .{ s_raw.rank(), values.rank(), s_raw, values });
        var exp = stripTagsTpu(decodeScaleToF32Tpu(s_raw));
        for (0..values.rank()) |ax| {
            const v_dim = values.dim(ax);
            const s_dim = exp.dim(ax);
            if (s_dim != 1 and s_dim != v_dim) {
                const blk_sz = inferBlockSizeTpu(v_dim, s_dim);
                exp = exp.stutter1d(@intCast(ax), @intCast(blk_sz));
                if (exp.dim(ax) != v_dim) {
                    exp = exp.slice(@as(i8, @intCast(ax)), .{ .start = 0, .end = v_dim });
                }
            }
        }
        break :blk exp.broadcast(val_f32_shape, constants.AXES_IOTA[0..values.rank()]);
    };
    return val_f32.mul(s_f32).convert(.bf16);
}

fn runTier2Blockwise(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale_norm: ?Tensor,
    rhs_scale_norm: Tensor,
    out_dtype: DataType,
    res_shape: Shape,
    block_k: i64,
    k_dim: i64,
    k_lhs_ax: i64,
    k_rhs_ax: i64,
    lhs_batching_axes: []const i64,
    rhs_batching_axes: []const i64,
    lhs_free_axes: []const i64,
    rhs_free_axes: []const i64,
) Tensor {
    const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);
    const b_rank = lhs_batching_axes.len;
    var b_prod: i64 = 1;
    for (lhs_batching_axes) |l| b_prod *= lhs.dim(l);
    var m_prod: i64 = 1;
    for (lhs_free_axes) |l| m_prod *= lhs.dim(l);
    var n_prod: i64 = 1;
    for (rhs_free_axes) |r| n_prod *= rhs.dim(r);

    var lhs_perm: Axes = .empty;
    for (lhs_batching_axes) |l| lhs_perm.appendAssumeCapacity(l);
    for (lhs_free_axes) |l| lhs_perm.appendAssumeCapacity(l);
    lhs_perm.appendAssumeCapacity(k_lhs_ax);

    var rhs_perm: Axes = .empty;
    for (rhs_batching_axes) |r| rhs_perm.appendAssumeCapacity(r);
    for (rhs_free_axes) |r| rhs_perm.appendAssumeCapacity(r);
    rhs_perm.appendAssumeCapacity(k_rhs_ax);

    const lhs_t = stripTagsTpu(lhs).transpose(lhs_perm.constSlice());
    const rhs_t = stripTagsTpu(rhs).transpose(rhs_perm.constSlice());
    const lhs_norm = if (b_rank > 0) lhs_t.reshape(.{ b_prod, m_prod, k_dim }) else lhs_t.reshape(.{ m_prod, k_dim });
    const rhs_norm = if (b_rank > 0) rhs_t.reshape(.{ b_prod, n_prod, k_dim }) else rhs_t.reshape(.{ n_prod, k_dim });

    // Normalize rhs_scale to [B?, N_s, K_b].
    const rhs_scale_k = rhs_scale_norm.dim(k_rhs_ax);
    var rs_t = stripTagsTpu(rhs_scale_norm).transpose(rhs_perm.constSlice());
    for (0..b_rank) |i| {
        const b_target = rhs.dim(rhs_batching_axes[i]);
        if (rs_t.dim(i) == 1 and b_target > 1) {
            rs_t = rs_t.repeat1d(@as(i8, @intCast(i)), @intCast(b_target));
        }
    }
    const n_s: i64 = if (rhs_free_axes.len == 0) blk: {
        rs_t = rs_t.insertAxes(@as(i8, @intCast(b_rank)), .{._0});
        break :blk 1;
    } else if (rhs_free_axes.len == 1) blk: {
        const r_dim = rhs.dim(rhs_free_axes[0]);
        const rs_dim = rs_t.dim(b_rank);
        const inferred_bn = inferBlockSizeTpuWithHint(r_dim, rs_dim, block_k);
        const native_n_s = (rs_dim == r_dim) or (rs_dim == 1) or
            (inferred_bn == block_k) or
            std.math.isPowerOfTwo(@as(u64, @intCast(inferred_bn))) or
            (@mod(inferred_bn, 256) == 0) or
            (@mod(r_dim, rs_dim) == 0);
        if (!native_n_s) {
            rs_t = rs_t.stutter1d(@intCast(b_rank), @intCast(inferred_bn));
            if (rs_t.dim(b_rank) != r_dim) {
                rs_t = rs_t.slice(@as(i8, @intCast(b_rank)), .{ .start = 0, .end = r_dim });
            }
            break :blk r_dim;
        }
        break :blk rs_dim;
    } else blk: {
        for (rhs_free_axes, 0..) |r_ax, i| {
            const ax_idx = b_rank + i;
            const r_dim = rhs.dim(r_ax);
            const rs_dim = rs_t.dim(ax_idx);
            if (rs_dim == 1 and r_dim > 1) {
                rs_t = rs_t.repeat1d(@as(i8, @intCast(ax_idx)), @intCast(r_dim));
            } else if (rs_dim != r_dim) {
                const blk_n = inferBlockSizeTpuWithHint(r_dim, rs_dim, block_k);
                rs_t = rs_t.stutter1d(@intCast(ax_idx), @intCast(blk_n));
                if (rs_t.dim(ax_idx) != r_dim) {
                    rs_t = rs_t.slice(@as(i8, @intCast(ax_idx)), .{ .start = 0, .end = r_dim });
                }
            }
        }
        break :blk n_prod;
    };
    const rs_norm = if (b_rank > 0) rs_t.reshape(.{ b_prod, n_s, rhs_scale_k }) else rs_t.reshape(.{ n_s, rhs_scale_k });

    // Normalize optional lhs_scale.
    const ls_norm: ?Tensor = if (lhs_scale_norm == null)
        null
    else if (lhs.dtype() == .bf16 or lhs.dtype() == .f32)
        lhs_scale_norm
    else blk: {
        var ls_t = stripTagsTpu(lhs_scale_norm.?).transpose(lhs_perm.constSlice());
        for (0..b_rank) |i| {
            const b_target = lhs.dim(lhs_batching_axes[i]);
            if (ls_t.dim(i) == 1 and b_target > 1) {
                ls_t = ls_t.repeat1d(@as(i8, @intCast(i)), @intCast(b_target));
            }
        }
        var ls_m_prod: i64 = 1;
        for (0..lhs_free_axes.len) |i| {
            ls_m_prod *= ls_t.dim(b_rank + i);
        }
        if (ls_m_prod != 1 and ls_m_prod != m_prod) {
            for (lhs_free_axes, 0..) |l_ax, i| {
                const ax_idx = b_rank + i;
                const l_dim = lhs.dim(l_ax);
                const ls_dim = ls_t.dim(ax_idx);
                if (ls_dim == 1 and l_dim > 1) {
                    ls_t = ls_t.repeat1d(@as(i8, @intCast(ax_idx)), @intCast(l_dim));
                } else if (ls_dim != l_dim) {
                    const blk_m = inferBlockSizeTpuWithHint(l_dim, ls_dim, block_k);
                    ls_t = ls_t.stutter1d(@intCast(ax_idx), @intCast(blk_m));
                    if (ls_t.dim(ax_idx) != l_dim) {
                        ls_t = ls_t.slice(@as(i8, @intCast(ax_idx)), .{ .start = 0, .end = l_dim });
                    }
                }
            }
            ls_m_prod = m_prod;
        }
        const ls_k = ls_t.dim(ls_t.rank() - 1);
        break :blk if (b_rank > 0) ls_t.reshape(.{ b_prod, ls_m_prod, ls_k }) else ls_t.reshape(.{ ls_m_prod, ls_k });
    };

    const kernel_out_dt: DataType = if (out_dtype == .bf16 or out_dtype == .f32) out_dtype else .f32;
    const raw_out = scaled_dot_kernel.blockwiseScaledDot(lhs_norm, rhs_norm, ls_norm, rs_norm, .{
        .block_k = block_k,
        .out_dtype = kernel_out_dt,
        .rhs_scale_layout = .nk_blocks,
    });
    const shaped = raw_out.reshape(res_shape.withDtype(kernel_out_dt));
    return if (kernel_out_dt == out_dtype) shaped else shaped.convert(out_dtype);
}

const W8A16PlanMeta = struct {
    block_n: i64,
    block_k: i64,
    lhs_block_k: ?i64,
    dequant_lhs_only: bool,
    expand_rhs_n_scale: bool,
    k_lhs_ax: i64,
    k_rhs_ax: i64,
    lhs_batching_axes: [constants.MAX_RANK]i64,
    rhs_batching_axes: [constants.MAX_RANK]i64,
    b_rank: usize,
    lhs_free_axes: [constants.MAX_RANK]i64,
    lhs_free_len: usize,
    rhs_free_axes: [constants.MAX_RANK]i64,
    rhs_free_len: usize,
};

fn classifyTier3W8A16(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale_norm: ?Tensor,
    rhs_scale_norm: Tensor,
    k_dim: i64,
    k_lhs_ax: i64,
    k_rhs_ax: i64,
    lhs_batching_axes: []const i64,
    rhs_batching_axes: []const i64,
    lhs_free_axes: []const i64,
    rhs_free_axes: []const i64,
) ?W8A16PlanMeta {
    if (k_dim <= 0) return null;
    if (rhs.dtype() != .f8e4m3fn and rhs.dtype() != .f8e5m2) return null;
    const rs_dt = rhs_scale_norm.dtype();
    if (rs_dt != .f8e8m0 and rs_dt != .u8 and rs_dt != .bf16 and rs_dt != .f32) return null;

    const lhs_dt = lhs.dtype();
    const lhs_unquant = (lhs_dt == .bf16 or lhs_dt == .f32);
    const lhs_fp8 = (lhs_dt == .f8e4m3fn or lhs_dt == .f8e5m2);
    if (!lhs_unquant and !lhs_fp8) return null;
    if (lhs_unquant and lhs_scale_norm != null and lhs_scale_norm.?.count() != 1) return null;

    const rhs_scale_k = rhs_scale_norm.dim(k_rhs_ax);
    const divCeil = struct {
        fn call(a: i64, b: i64) i64 {
            return std.math.divCeil(i64, a, b) catch unreachable;
        }
    }.call;

    var block_n: i64 = 0;
    var block_k: i64 = 0;
    var expand_rhs_n_scale = false;

    if (rhs_free_axes.len == 0) {
        if (rhs_scale_k == divCeil(k_dim, 32)) {
            block_n = 1;
            block_k = 32;
        } else if (rhs_scale_k == divCeil(k_dim, 128)) {
            block_n = 1;
            block_k = 128;
        } else return null;
    } else if (rhs_free_axes.len == 1) {
        const n_dim = rhs.dim(rhs_free_axes[0]);
        const rs_n = rhs_scale_norm.dim(rhs_free_axes[0]);
        if (rhs_scale_k == divCeil(k_dim, 32) and (rs_n == n_dim or rs_n == divCeil(n_dim, 32) or rs_n == 1)) {
            block_k = 32;
            if (rs_n == n_dim) {
                block_n = 1;
            } else if (rs_n == divCeil(n_dim, 32)) {
                block_n = 32;
            } else {
                block_n = 1;
                expand_rhs_n_scale = true;
            }
        } else if (rhs_scale_k == divCeil(k_dim, 128) and (rs_n == n_dim or rs_n == divCeil(n_dim, 128) or rs_n == 1)) {
            block_k = 128;
            if (rs_n == n_dim) {
                block_n = 1;
            } else if (rs_n == divCeil(n_dim, 128)) {
                block_n = 128;
            } else {
                block_n = 1;
                expand_rhs_n_scale = true;
            }
        } else return null;
    } else {
        // Multi-free axes on rhs: support when outer free axes have `rs_dim == r_dim` or `1`
        // and the innermost free axis matches `block_n = 1` or aligned `block_n = block_k`.
        const bk_cand: i64 = if (rhs_scale_k == divCeil(k_dim, 32))
            32
        else if (rhs_scale_k == divCeil(k_dim, 128))
            128
        else
            return null;
        for (rhs_free_axes[0 .. rhs_free_axes.len - 1]) |r_ax| {
            const r_dim = rhs.dim(r_ax);
            const rs_dim = rhs_scale_norm.dim(r_ax);
            if (rs_dim != r_dim and rs_dim != 1) return null;
        }
        const last_ax = rhs_free_axes[rhs_free_axes.len - 1];
        const last_dim = rhs.dim(last_ax);
        const last_rs = rhs_scale_norm.dim(last_ax);
        if (last_rs == last_dim) {
            block_n = 1;
            block_k = bk_cand;
            expand_rhs_n_scale = true;
        } else if (last_rs == divCeil(last_dim, bk_cand) and @mod(last_dim, bk_cand) == 0) {
            block_n = bk_cand;
            block_k = bk_cand;
            expand_rhs_n_scale = true;
        } else if (last_rs == 1) {
            block_n = 1;
            block_k = bk_cand;
            expand_rhs_n_scale = true;
        } else return null;
    }

    var lhs_block_k: ?i64 = null;
    var dequant_lhs_only = false;
    if (lhs_fp8) {
        if (lhs_scale_norm) |ls| {
            const ls_dt = ls.dtype();
            if (ls_dt != .f8e8m0 and ls_dt != .u8 and ls_dt != .bf16 and ls_dt != .f32) return null;
            if (ls.count() > 1) {
                const ls_k = ls.dim(k_lhs_ax);
                var m_prod: i64 = 1;
                var ls_m_prod: i64 = 1;
                for (lhs_free_axes) |l_ax| {
                    m_prod *= lhs.dim(l_ax);
                    ls_m_prod *= ls.dim(l_ax);
                }
                const ls_m_ok = (lhs_free_axes.len <= 1) or (ls_m_prod == 1 or ls_m_prod == m_prod);
                if (!ls_m_ok) {
                    dequant_lhs_only = true;
                } else if (ls_k > 1) {
                    if (ls_k == divCeil(k_dim, 32)) {
                        lhs_block_k = 32;
                    } else if (ls_k == divCeil(k_dim, 128)) {
                        lhs_block_k = 128;
                    } else if (inferTier2BlockK(k_dim, ls_k)) |bk| {
                        lhs_block_k = bk;
                    } else {
                        dequant_lhs_only = true;
                    }
                }
            }
        }
    }

    var plan_meta: W8A16PlanMeta = .{
        .block_n = block_n,
        .block_k = block_k,
        .lhs_block_k = lhs_block_k,
        .dequant_lhs_only = dequant_lhs_only,
        .expand_rhs_n_scale = expand_rhs_n_scale,
        .k_lhs_ax = k_lhs_ax,
        .k_rhs_ax = k_rhs_ax,
        .lhs_batching_axes = undefined,
        .rhs_batching_axes = undefined,
        .b_rank = lhs_batching_axes.len,
        .lhs_free_axes = undefined,
        .lhs_free_len = lhs_free_axes.len,
        .rhs_free_axes = undefined,
        .rhs_free_len = rhs_free_axes.len,
    };
    @memcpy(plan_meta.lhs_batching_axes[0..lhs_batching_axes.len], lhs_batching_axes);
    @memcpy(plan_meta.rhs_batching_axes[0..rhs_batching_axes.len], rhs_batching_axes);
    @memcpy(plan_meta.lhs_free_axes[0..lhs_free_axes.len], lhs_free_axes);
    @memcpy(plan_meta.rhs_free_axes[0..rhs_free_axes.len], rhs_free_axes);
    return plan_meta;
}

fn runTier3W8A16Normalized(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale_norm: ?Tensor,
    rhs_scale_norm: Tensor,
    out_dtype: DataType,
    res_shape: Shape,
    plan_meta: W8A16PlanMeta,
) Tensor {
    const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);
    const b_rank = plan_meta.b_rank;
    const lhs_batching_axes = plan_meta.lhs_batching_axes[0..b_rank];
    const rhs_batching_axes = plan_meta.rhs_batching_axes[0..b_rank];
    const lhs_free_axes = plan_meta.lhs_free_axes[0..plan_meta.lhs_free_len];
    const rhs_free_axes = plan_meta.rhs_free_axes[0..plan_meta.rhs_free_len];
    const k_dim = rhs.dim(plan_meta.k_rhs_ax);

    var b_prod: i64 = 1;
    for (lhs_batching_axes) |l| b_prod *= lhs.dim(l);
    var m_prod: i64 = 1;
    for (lhs_free_axes) |l| m_prod *= lhs.dim(l);
    var n_prod: i64 = 1;
    for (rhs_free_axes) |r| n_prod *= rhs.dim(r);

    var lhs_perm: Axes = .empty;
    for (lhs_batching_axes) |l| lhs_perm.appendAssumeCapacity(l);
    for (lhs_free_axes) |l| lhs_perm.appendAssumeCapacity(l);
    lhs_perm.appendAssumeCapacity(plan_meta.k_lhs_ax);

    var rhs_perm: Axes = .empty;
    for (rhs_batching_axes) |r| rhs_perm.appendAssumeCapacity(r);
    for (rhs_free_axes) |r| rhs_perm.appendAssumeCapacity(r);
    rhs_perm.appendAssumeCapacity(plan_meta.k_rhs_ax);

    const lhs_src: Tensor = if (plan_meta.dequant_lhs_only) dequantizeToBf16Tpu(lhs, lhs_scale_norm) else lhs;
    const lhs_t = stripTagsTpu(lhs_src).transpose(lhs_perm.constSlice());
    const rhs_t = stripTagsTpu(rhs).transpose(rhs_perm.constSlice());
    const lhs_norm = if (b_rank > 0) lhs_t.reshape(.{ b_prod, m_prod, k_dim }) else lhs_t.reshape(.{ m_prod, k_dim });
    const rhs_norm = if (b_rank > 0) rhs_t.reshape(.{ b_prod, n_prod, k_dim }) else rhs_t.reshape(.{ n_prod, k_dim });

    // Normalize compact rhs_scale to [B?, N_s, K_s] without [N, K] expansion.
    const rhs_scale_k = rhs_scale_norm.dim(plan_meta.k_rhs_ax);
    var rs_t = stripTagsTpu(rhs_scale_norm).transpose(rhs_perm.constSlice());
    for (0..b_rank) |i| {
        const b_target = rhs.dim(rhs_batching_axes[i]);
        if (rs_t.dim(i) == 1 and b_target > 1) {
            rs_t = rs_t.repeat1d(@as(i8, @intCast(i)), @intCast(b_target));
        }
    }
    var n_s: i64 = undefined;
    if (rhs_free_axes.len == 0) {
        rs_t = rs_t.insertAxes(@as(i8, @intCast(b_rank)), .{._0});
        n_s = 1;
    } else if (!plan_meta.expand_rhs_n_scale and rhs_free_axes.len == 1) {
        n_s = rs_t.dim(b_rank);
    } else if (rhs_free_axes.len == 1) {
        const r_dim = rhs.dim(rhs_free_axes[0]);
        if (rs_t.dim(b_rank) == 1 and r_dim > 1) {
            rs_t = rs_t.repeat1d(@as(i8, @intCast(b_rank)), @intCast(r_dim));
        }
        n_s = r_dim;
    } else {
        var n_s_acc: i64 = 1;
        for (rhs_free_axes, 0..) |r_ax, i| {
            const ax_idx = b_rank + i;
            const r_dim = rhs.dim(r_ax);
            const rs_dim = rs_t.dim(ax_idx);
            if (i + 1 < rhs_free_axes.len and rs_dim == 1 and r_dim > 1) {
                rs_t = rs_t.repeat1d(@as(i8, @intCast(ax_idx)), @intCast(r_dim));
                n_s_acc *= r_dim;
            } else if (i + 1 == rhs_free_axes.len and rs_dim == 1 and r_dim > 1 and plan_meta.block_n == 1) {
                rs_t = rs_t.repeat1d(@as(i8, @intCast(ax_idx)), @intCast(r_dim));
                n_s_acc *= r_dim;
            } else {
                n_s_acc *= rs_dim;
            }
        }
        n_s = n_s_acc;
    }
    const rs_norm = if (b_rank > 0) rs_t.reshape(.{ b_prod, n_s, rhs_scale_k }) else rs_t.reshape(.{ n_s, rhs_scale_k });

    const ls_norm: ?Tensor = if (plan_meta.dequant_lhs_only or lhs_scale_norm == null)
        null
    else if (lhs_src.dtype() == .bf16 or lhs_src.dtype() == .f32)
        lhs_scale_norm
    else if (lhs_scale_norm.?.count() == 1)
        lhs_scale_norm
    else blk: {
        var ls_t = stripTagsTpu(lhs_scale_norm.?).transpose(lhs_perm.constSlice());
        for (0..b_rank) |i| {
            const b_target = lhs.dim(lhs_batching_axes[i]);
            if (ls_t.dim(i) == 1 and b_target > 1) {
                ls_t = ls_t.repeat1d(@as(i8, @intCast(i)), @intCast(b_target));
            }
        }
        var ls_m_prod: i64 = 1;
        for (0..lhs_free_axes.len) |i| ls_m_prod *= ls_t.dim(b_rank + i);
        const ls_k = ls_t.dim(ls_t.rank() - 1);
        break :blk if (b_rank > 0) ls_t.reshape(.{ b_prod, ls_m_prod, ls_k }) else ls_t.reshape(.{ ls_m_prod, ls_k });
    };

    const kernel_out_dt: DataType = if (out_dtype == .bf16 or out_dtype == .f32) out_dtype else .f32;
    const raw_out = scaled_dot_kernel.w8a16ScaledDot(lhs_norm, rhs_norm, ls_norm, rs_norm, .{
        .block_n = plan_meta.block_n,
        .block_k = plan_meta.block_k,
        .out_dtype = kernel_out_dt,
        .lhs_block_k = plan_meta.lhs_block_k,
    });
    const shaped = raw_out.reshape(res_shape.withDtype(kernel_out_dt));
    return if (kernel_out_dt == out_dtype) shaped else shaped.convert(out_dtype);
}

const pos_dim_tags = [constants.MAX_RANK]Shape.Tag{ "_0", "_1", "_2", "_3", "_4", "_5", "_6", "_7" };

fn addLogicalAxis(
    spec: *zml.Sharding.Partitioning.Logical,
    dim_idx: usize,
    mesh: *const zml.Sharding.Mesh,
    mesh_ax: ?u3,
) void {
    const ax = mesh_ax orelse return;
    if (spec.* == .replicated) {
        spec.* = .{ .mapping = .{ .src = .empty, .tgt = .empty } };
    }
    spec.mapping.src.appendAssumeCapacity(pos_dim_tags[dim_idx]);
    spec.mapping.tgt.appendAssumeCapacity(mesh.logical.axes.get(ax));
}

fn findActiveMesh(tensors: []const ?Tensor) ?*const zml.Sharding.Mesh {
    var active: ?*const zml.Sharding.Mesh = null;
    for (tensors) |maybe_t| {
        const t = maybe_t orelse continue;
        const m = t._shape._sharding.mesh orelse continue;
        var has_axis = false;
        for (0..t.rank()) |ax| {
            if (t._shape.partition(ax).meshAxis() != null) {
                has_axis = true;
                break;
            }
        }
        if (!has_axis) continue;
        if (active) |prev| {
            if (prev != m) return null;
        } else {
            active = m;
        }
    }
    return active;
}

fn mergeAxisSharding(a: ?u3, b: ?u3) struct { ax: ?u3, ok: bool } {
    if (a == null) return .{ .ax = b, .ok = true };
    if (b == null) return .{ .ax = a, .ok = true };
    if (a.? == b.?) return .{ .ax = a, .ok = true };
    return .{ .ax = null, .ok = false };
}

fn tryTier3W8A16(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale_norm: ?Tensor,
    rhs_scale_norm: Tensor,
    out_dtype: DataType,
    res_shape: Shape,
    k_dim: i64,
    k_lhs_ax: i64,
    k_rhs_ax: i64,
    lhs_batching_axes: []const i64,
    rhs_batching_axes: []const i64,
    lhs_free_axes: []const i64,
    rhs_free_axes: []const i64,
) ?Tensor {
    const plan_meta = classifyTier3W8A16(
        lhs,
        rhs,
        lhs_scale_norm,
        rhs_scale_norm,
        k_dim,
        k_lhs_ax,
        k_rhs_ax,
        lhs_batching_axes,
        rhs_batching_axes,
        lhs_free_axes,
        rhs_free_axes,
    ) orelse return null;

    // 1. Inside an active `manualComputation` -> passthrough directly (zero nested `sdy.manual_computation`).
    if (zml.Compiler.current().manual_computation_depth > 0) {
        return runTier3W8A16Normalized(lhs, rhs, lhs_scale_norm, rhs_scale_norm, out_dtype, res_shape, plan_meta);
    }

    // 2. Outside `manualComputation`: inspect sharding metadata across operands.
    const maybe_mesh = findActiveMesh(&.{ lhs, rhs, lhs_scale_norm, rhs_scale_norm });
    if (maybe_mesh == null or maybe_mesh.?.numDevices() <= 1) {
        // Check if conflicting meshes exist -> fallback to Tier 3B if multiple distinct meshes had sharded axes.
        var distinct_mesh: ?*const zml.Sharding.Mesh = null;
        for ([_]?Tensor{ lhs, rhs, lhs_scale_norm, rhs_scale_norm }) |mt| {
            const t = mt orelse continue;
            const m = t._shape._sharding.mesh orelse continue;
            for (0..t.rank()) |ax| {
                if (t._shape.partition(ax).meshAxis() != null) {
                    if (distinct_mesh != null and distinct_mesh.? != m) return null;
                    distinct_mesh = m;
                }
            }
        }
        return runTier3W8A16Normalized(lhs, rhs, lhs_scale_norm, rhs_scale_norm, out_dtype, res_shape, plan_meta);
    }
    const mesh = maybe_mesh.?;

    // Extract per-role mesh axes from operands, propagating paired shardings lost by `Tensor._result`.
    var b_axes_mesh: [constants.MAX_RANK]?u3 = @splat(null);
    for (0..lhs_batching_axes.len) |i| {
        const l_ax = lhs._shape._sharding.get(@intCast(lhs_batching_axes[i])).meshAxis();
        const r_ax = rhs._shape._sharding.get(@intCast(rhs_batching_axes[i])).meshAxis();
        const ls_ax = if (lhs_scale_norm) |ls| ls._shape._sharding.get(@intCast(lhs_batching_axes[i])).meshAxis() else null;
        const rs_ax = rhs_scale_norm._shape._sharding.get(@intCast(rhs_batching_axes[i])).meshAxis();
        const m0 = mergeAxisSharding(l_ax, r_ax);
        const m1 = mergeAxisSharding(m0.ax, ls_ax);
        const m2 = mergeAxisSharding(m1.ax, rs_ax);
        if (!m0.ok or !m1.ok or !m2.ok) return null;
        b_axes_mesh[i] = m2.ax;
    }

    var m_axes_mesh: [constants.MAX_RANK]?u3 = @splat(null);
    for (lhs_free_axes, 0..) |l_ax, i| {
        const a0 = lhs._shape._sharding.get(@intCast(l_ax)).meshAxis();
        const a1 = if (lhs_scale_norm) |ls| ls._shape._sharding.get(@intCast(l_ax)).meshAxis() else null;
        const mg = mergeAxisSharding(a0, a1);
        if (!mg.ok) return null;
        m_axes_mesh[i] = mg.ax;
    }

    var n_axes_mesh: [constants.MAX_RANK]?u3 = @splat(null);
    for (rhs_free_axes, 0..) |r_ax, i| {
        const a0 = rhs._shape._sharding.get(@intCast(r_ax)).meshAxis();
        const a1 = rhs_scale_norm._shape._sharding.get(@intCast(r_ax)).meshAxis();
        const mg = mergeAxisSharding(a0, a1);
        if (!mg.ok) return null;
        n_axes_mesh[i] = mg.ax;
    }

    var k_mesh_ax: ?u3 = blk: {
        const a0 = lhs._shape._sharding.get(@intCast(k_lhs_ax)).meshAxis();
        const a1 = rhs._shape._sharding.get(@intCast(k_rhs_ax)).meshAxis();
        const a2 = if (lhs_scale_norm) |ls| ls._shape._sharding.get(@intCast(k_lhs_ax)).meshAxis() else null;
        const a3 = rhs_scale_norm._shape._sharding.get(@intCast(k_rhs_ax)).meshAxis();
        const m0 = mergeAxisSharding(a0, a1);
        const m1 = mergeAxisSharding(m0.ax, a2);
        const m2 = mergeAxisSharding(m1.ax, a3);
        if (!m0.ok or !m1.ok or !m2.ok) return null;
        break :blk m2.ax;
    };

    // Enforce scale-group boundary alignment; unaligned axes are replicated in specs (or fall back if none aligned).
    for (0..lhs_batching_axes.len) |i| {
        if (b_axes_mesh[i]) |ax| {
            const p_size: i64 = @intCast(mesh.grid.axis_sizes[ax]);
            if (p_size <= 1) {
                b_axes_mesh[i] = null;
            } else if (@mod(lhs.dim(lhs_batching_axes[i]), p_size) != 0) {
                b_axes_mesh[i] = null;
            } else if (rhs.dim(rhs_batching_axes[i]) != 1 and @mod(rhs.dim(rhs_batching_axes[i]), p_size) != 0) {
                b_axes_mesh[i] = null;
            }
        }
    }

    for (lhs_free_axes, 0..) |l_ax, i| {
        if (m_axes_mesh[i]) |ax| {
            const p_size: i64 = @intCast(mesh.grid.axis_sizes[ax]);
            if (p_size <= 1 or @mod(lhs.dim(l_ax), p_size) != 0) {
                m_axes_mesh[i] = null;
            } else if (lhs_scale_norm) |ls| {
                const ls_d = ls.dim(l_ax);
                if (ls_d > 1 and @mod(ls_d, p_size) != 0) {
                    m_axes_mesh[i] = null;
                }
            }
        }
    }

    for (rhs_free_axes, 0..) |r_ax, i| {
        if (n_axes_mesh[i]) |ax| {
            const p_size: i64 = @intCast(mesh.grid.axis_sizes[ax]);
            const r_dim = rhs.dim(r_ax);
            const rs_dim = rhs_scale_norm.dim(r_ax);
            if (p_size <= 1 or @mod(r_dim, p_size) != 0) {
                n_axes_mesh[i] = null;
                continue;
            }
            const local_n = @divExact(r_dim, p_size);
            const is_innermost = (i + 1 == rhs_free_axes.len);
            const bn_req: i64 = if (is_innermost) plan_meta.block_n else 1;
            const n_aligned = if (rs_dim == 1)
                (std.math.divCeil(i64, local_n, bn_req) catch 0) == 1 or plan_meta.expand_rhs_n_scale
            else
                (@mod(rs_dim, p_size) == 0 and @mod(local_n, bn_req) == 0);
            if (!n_aligned) n_axes_mesh[i] = null;
        }
    }

    if (k_mesh_ax) |ax| {
        const p_size: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        const rs_k = rhs_scale_norm.dim(k_rhs_ax);
        var k_aligned = (p_size > 1) and (@mod(k_dim, p_size * plan_meta.block_k) == 0) and (@mod(rs_k, p_size) == 0);
        if (k_aligned and lhs_scale_norm != null) {
            const ls = lhs_scale_norm.?;
            const ls_k = ls.dim(k_lhs_ax);
            if (ls_k > 1) {
                const ls_bk = plan_meta.lhs_block_k orelse 0;
                if (ls_bk <= 0 or @mod(k_dim, p_size * ls_bk) != 0 or @mod(ls_k, p_size) != 0) {
                    k_aligned = false;
                }
            }
        }
        if (!k_aligned) k_mesh_ax = null;
    }

    // Ensure unique mesh axes across output dims (B, M, N) and no conflict with K.
    var used_mask: u16 = 0;
    for (0..lhs_batching_axes.len) |i| {
        if (b_axes_mesh[i]) |ax| {
            const bit = @as(u16, 1) << ax;
            if ((used_mask & bit) != 0) {
                b_axes_mesh[i] = null;
            } else {
                used_mask |= bit;
            }
        }
    }
    for (0..lhs_free_axes.len) |i| {
        if (m_axes_mesh[i]) |ax| {
            const bit = @as(u16, 1) << ax;
            if ((used_mask & bit) != 0) {
                m_axes_mesh[i] = null;
            } else {
                used_mask |= bit;
            }
        }
    }
    for (0..rhs_free_axes.len) |i| {
        if (n_axes_mesh[i]) |ax| {
            const bit = @as(u16, 1) << ax;
            if ((used_mask & bit) != 0) {
                n_axes_mesh[i] = null;
            } else {
                used_mask |= bit;
            }
        }
    }
    if (k_mesh_ax) |ax| {
        const bit = @as(u16, 1) << ax;
        // K cannot share a mesh axis with M (on lhs) or N (on rhs) or B (on lhs/rhs).
        for (0..lhs_batching_axes.len) |i| {
            if (b_axes_mesh[i] == ax) {
                k_mesh_ax = null;
                break;
            }
        }
        if (k_mesh_ax != null) {
            for (0..lhs_free_axes.len) |i| {
                if (m_axes_mesh[i] == ax) {
                    k_mesh_ax = null;
                    break;
                }
            }
        }
        if (k_mesh_ax != null) {
            for (0..rhs_free_axes.len) |i| {
                if (n_axes_mesh[i] == ax) {
                    k_mesh_ax = null;
                    break;
                }
            }
        }
        _ = bit;
    }

    var any_aligned = (k_mesh_ax != null);
    for (0..lhs_batching_axes.len) |i| {
        if (b_axes_mesh[i] != null) any_aligned = true;
    }
    for (0..lhs_free_axes.len) |i| {
        if (m_axes_mesh[i] != null) any_aligned = true;
    }
    for (0..rhs_free_axes.len) |i| {
        if (n_axes_mesh[i] != null) any_aligned = true;
    }
    if (!any_aligned) return null; // All sharded dims were unaligned -> clean Tier 3B StableHLO fallback.

    var lhs_spec: zml.Sharding.Partitioning.Logical = .replicated;
    var rhs_spec: zml.Sharding.Partitioning.Logical = .replicated;
    var rs_spec: zml.Sharding.Partitioning.Logical = .replicated;
    var ls_spec: zml.Sharding.Partitioning.Logical = .replicated;
    var out_spec: zml.Sharding.Partitioning.Logical = .replicated;

    for (0..lhs_batching_axes.len) |i| {
        if (b_axes_mesh[i]) |ax| {
            addLogicalAxis(&lhs_spec, @intCast(lhs_batching_axes[i]), mesh, ax);
            if (rhs.dim(rhs_batching_axes[i]) > 1) {
                addLogicalAxis(&rhs_spec, @intCast(rhs_batching_axes[i]), mesh, ax);
            }
            if (rhs_scale_norm.dim(rhs_batching_axes[i]) > 1) {
                addLogicalAxis(&rs_spec, @intCast(rhs_batching_axes[i]), mesh, ax);
            }
            if (lhs_scale_norm) |ls| {
                if (ls.dim(lhs_batching_axes[i]) > 1) {
                    addLogicalAxis(&ls_spec, @intCast(lhs_batching_axes[i]), mesh, ax);
                }
            }
            addLogicalAxis(&out_spec, i, mesh, ax);
        }
    }
    for (lhs_free_axes, 0..) |l_ax, i| {
        if (m_axes_mesh[i]) |ax| {
            addLogicalAxis(&lhs_spec, @intCast(l_ax), mesh, ax);
            if (lhs_scale_norm) |ls| {
                if (ls.dim(l_ax) > 1) {
                    addLogicalAxis(&ls_spec, @intCast(l_ax), mesh, ax);
                }
            }
            addLogicalAxis(&out_spec, lhs_batching_axes.len + i, mesh, ax);
        }
    }
    for (rhs_free_axes, 0..) |r_ax, i| {
        if (n_axes_mesh[i]) |ax| {
            addLogicalAxis(&rhs_spec, @intCast(r_ax), mesh, ax);
            if (rhs_scale_norm.dim(r_ax) > 1) {
                addLogicalAxis(&rs_spec, @intCast(r_ax), mesh, ax);
            }
            addLogicalAxis(&out_spec, lhs_batching_axes.len + lhs_free_axes.len + i, mesh, ax);
        }
    }
    if (k_mesh_ax) |ax| {
        addLogicalAxis(&lhs_spec, @intCast(k_lhs_ax), mesh, ax);
        addLogicalAxis(&rhs_spec, @intCast(k_rhs_ax), mesh, ax);
        addLogicalAxis(&rs_spec, @intCast(k_rhs_ax), mesh, ax);
        if (lhs_scale_norm) |ls| {
            if (ls.dim(k_lhs_ax) > 1) {
                addLogicalAxis(&ls_spec, @intCast(k_lhs_ax), mesh, ax);
            }
        }
    }

    const ShardedMeta = struct {
        plan_meta: W8A16PlanMeta,
        mesh: *const zml.Sharding.Mesh,
        k_mesh_ax: ?u3,
        out_dtype: DataType,
    };
    const ShardedInputs = struct {
        lhs: Tensor,
        rhs: Tensor,
        lhs_scale: ?Tensor,
        rhs_scale: Tensor,
        ctx: ShardedMeta,
    };
    const Body = struct {
        fn run(in: ShardedInputs, local_out_shape: Shape) Tensor {
            const k_sharded = (in.ctx.k_mesh_ax != null);
            const local_dt: DataType = if (k_sharded) .f32 else in.ctx.out_dtype;
            var local_out = runTier3W8A16Normalized(
                in.lhs,
                in.rhs,
                in.lhs_scale,
                in.rhs_scale,
                local_dt,
                local_out_shape.withDtype(local_dt),
                in.ctx.plan_meta,
            );
            if (k_sharded) {
                local_out = zml.ops.allReduceOnAxis(
                    local_out,
                    Tensor.add,
                    in.ctx.mesh,
                    in.ctx.mesh.logical.axes.get(in.ctx.k_mesh_ax.?),
                );
            }
            return if (local_out.dtype() == in.ctx.out_dtype) local_out else local_out.convert(in.ctx.out_dtype);
        }
    };

    return zml.ops.manualComputation(
        Body.run,
        .{
            .lhs = lhs,
            .rhs = rhs,
            .lhs_scale = lhs_scale_norm,
            .rhs_scale = rhs_scale_norm,
            .ctx = .{
                .plan_meta = plan_meta,
                .mesh = mesh,
                .k_mesh_ax = k_mesh_ax,
                .out_dtype = out_dtype,
            },
        },
        res_shape.withDtype(out_dtype),
        mesh,
        .{
            .in_specs = .{
                .lhs = lhs_spec,
                .rhs = rhs_spec,
                .lhs_scale = if (lhs_scale_norm != null) ls_spec else null,
                .rhs_scale = rs_spec,
            },
            .out_specs = out_spec,
        },
    );
}

fn scaledDotTpu(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    out_dtype: DataType,
    res_shape: Shape,
    lhs_batching_axes: []const i64,
    rhs_batching_axes: []const i64,
    lhs_contracting_axes: []const i64,
    rhs_contracting_axes: []const i64,
    opts: ScaledDotOpts,
) Tensor {
    stdx.debug.assert(!opts.rhs_scale_swizzled, "scaledDot on TPU does not support swizzled rhs_scale", .{});

    const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);
    var lhs_free_axes: Axes = .empty;
    for (0..lhs.rank()) |l| {
        const li: i64 = @intCast(l);
        if (std.mem.indexOfScalar(i64, lhs_contracting_axes, li) != null) continue;
        if (std.mem.indexOfScalar(i64, lhs_batching_axes, li) != null) continue;
        lhs_free_axes.appendAssumeCapacity(li);
    }
    var rhs_free_axes: Axes = .empty;
    for (0..rhs.rank()) |r| {
        const ri: i64 = @intCast(r);
        if (std.mem.indexOfScalar(i64, rhs_contracting_axes, ri) != null) continue;
        if (std.mem.indexOfScalar(i64, rhs_batching_axes, ri) != null) continue;
        rhs_free_axes.appendAssumeCapacity(ri);
    }

    const rhs_scale_norm: Tensor = if (rhs_scale.rank() != rhs.rank() and rhs_scale.shape().count() == 1)
        rhs_scale.reshape(onesGrid(rhs.shape(), rhs_scale.dtype()))
    else
        rhs_scale;
    const lhs_scale_norm: ?Tensor = if (lhs_scale) |ls|
        (if (ls.rank() != lhs.rank() and ls.shape().count() == 1)
            ls.reshape(onesGrid(lhs.shape(), ls.dtype()))
        else
            ls)
    else
        null;

    const single_contract = (lhs_contracting_axes.len == 1 and rhs_contracting_axes.len == 1);
    const scale_ranks_ok = (rhs_scale_norm.rank() == rhs.rank()) and
        (lhs_scale_norm == null or lhs_scale_norm.?.rank() == lhs.rank());

    if (single_contract and scale_ranks_ok) {
        const k_lhs_ax = lhs_contracting_axes[0];
        const k_rhs_ax = rhs_contracting_axes[0];
        const k_dim = rhs.dim(k_rhs_ax);
        const rhs_scale_k = rhs_scale_norm.dim(k_rhs_ax);
        const rhs_is_fp8 = (rhs.dtype() == .f8e4m3fn or rhs.dtype() == .f8e5m2);

        // Tier 1: Per-channel / per-tensor FP8 -> native symmetric FP8 dot_general -> .f32 + outer-product scale multiply.
        if (rhs_scale_k == 1 and rhs_is_fp8) {
            var rs_per_ch_ok = true;
            for (rhs_batching_axes) |r| {
                const sd = rhs_scale_norm.dim(r);
                if (sd != rhs.dim(r) and sd != 1) {
                    rs_per_ch_ok = false;
                    break;
                }
            }
            if (rs_per_ch_ok) {
                for (rhs_free_axes.constSlice()) |r| {
                    const sd = rhs_scale_norm.dim(r);
                    if (sd != rhs.dim(r) and sd != 1) {
                        rs_per_ch_ok = false;
                        break;
                    }
                }
            }

            var ls_per_ch_ok = true;
            if (lhs_scale_norm) |ls| {
                if (ls.dim(k_lhs_ax) != 1) {
                    ls_per_ch_ok = false;
                } else {
                    for (lhs_batching_axes) |l| {
                        const sd = ls.dim(l);
                        if (sd != lhs.dim(l) and sd != 1) {
                            ls_per_ch_ok = false;
                            break;
                        }
                    }
                    if (ls_per_ch_ok) {
                        for (lhs_free_axes.constSlice()) |l| {
                            const sd = ls.dim(l);
                            if (sd != lhs.dim(l) and sd != 1) {
                                ls_per_ch_ok = false;
                                break;
                            }
                        }
                    }
                }
            }

            const lhs_online_ok = (lhs.dtype() == .bf16 or lhs.dtype() == .f32) and
                lhs_scale_norm == null and
                k_dim >= 256 and
                rhs.dtype() == .f8e4m3fn;
            const lhs_prequant_ok = (lhs.dtype() == rhs.dtype()) and
                (lhs.dtype() == .f8e4m3fn or lhs.dtype() == .f8e5m2);

            if (rs_per_ch_ok and ls_per_ch_ok and (lhs_online_ok or lhs_prequant_ok)) {
                const lhs_q: Tensor, const ls_f32_opt: ?Tensor = if (lhs.dtype() == .bf16 or lhs.dtype() == .f32) blk: {
                    const qi = quantization.quantizePerTokenFp8(lhs, @as(i8, @intCast(k_lhs_ax)), .f8e4m3fn, .f32);
                    break :blk .{ qi.values, qi.scales };
                } else .{
                    lhs,
                    if (lhs_scale_norm) |ls| decodeScaleToF32Tpu(ls) else null,
                };

                var res = lhs_q.dotGeneralWithDType(
                    rhs,
                    lhs_contracting_axes,
                    rhs_contracting_axes,
                    lhs_batching_axes,
                    rhs_batching_axes,
                    .f32,
                );
                const acc_f32_shape = res.shape();

                if (ls_f32_opt) |ls_f32| {
                    var ls_perm: Axes = .empty;
                    for (lhs_batching_axes) |l| ls_perm.appendAssumeCapacity(l);
                    for (lhs_free_axes.constSlice()) |l| ls_perm.appendAssumeCapacity(l);
                    ls_perm.appendAssumeCapacity(k_lhs_ax);

                    const ls_sq = stripTagsTpu(ls_f32)
                        .transpose(ls_perm.constSlice())
                        .squeeze(@as(i8, @intCast(lhs.rank() - 1)));
                    const ls_bc = ls_sq.broadcast(acc_f32_shape, constants.AXES_IOTA[0..ls_sq.rank()]);
                    res = res.mul(ls_bc);
                }

                const rs_f32 = decodeScaleToF32Tpu(rhs_scale_norm);
                var rs_perm: Axes = .empty;
                for (rhs_batching_axes) |r| rs_perm.appendAssumeCapacity(r);
                for (rhs_free_axes.constSlice()) |r| rs_perm.appendAssumeCapacity(r);
                rs_perm.appendAssumeCapacity(k_rhs_ax);

                const rs_sq = stripTagsTpu(rs_f32)
                    .transpose(rs_perm.constSlice())
                    .squeeze(@as(i8, @intCast(rhs.rank() - 1)));
                var rs_target_axes: Axes = .empty;
                for (0..rhs_batching_axes.len) |i| rs_target_axes.appendAssumeCapacity(@intCast(i));
                const rhs_free_start = lhs_batching_axes.len + lhs_free_axes.len;
                for (0..rhs_free_axes.len) |i| rs_target_axes.appendAssumeCapacity(@intCast(rhs_free_start + i));
                const rs_bc = rs_sq.broadcast(acc_f32_shape, rs_target_axes.constSlice());
                res = res.mul(rs_bc);

                return res.convert(out_dtype);
            }
        }

        // Tier 2: Block-scaled FP8 with `block_k >= 256` and `block_k % 256 == 0` -> Mosaic TPU blockwise kernel.
        if (rhs_scale_k > 1 and rhs_is_fp8) {
            if (inferTier2BlockK(k_dim, rhs_scale_k)) |block_k| {
                const lhs_online_ok = (lhs.dtype() == .bf16 or lhs.dtype() == .f32) and
                    (lhs_scale_norm == null or lhs_scale_norm.?.count() == 1);
                const lhs_prequant_ok = (lhs.dtype() == .f8e4m3fn or lhs.dtype() == .f8e5m2) and
                    (lhs_scale_norm == null or lhs_scale_norm.?.dim(k_lhs_ax) == 1 or lhs_scale_norm.?.dim(k_lhs_ax) == rhs_scale_k);

                if (lhs_online_ok or lhs_prequant_ok) {
                    return runTier2Blockwise(
                        lhs,
                        rhs,
                        lhs_scale_norm,
                        rhs_scale_norm,
                        out_dtype,
                        res_shape,
                        block_k,
                        k_dim,
                        k_lhs_ax,
                        k_rhs_ax,
                        lhs_batching_axes,
                        rhs_batching_axes,
                        lhs_free_axes.constSlice(),
                        rhs_free_axes.constSlice(),
                    );
                }
            }
        }

        // Tier 3A: Sub-256 block-scaled FP8 (`fp8_block32`, `mxfp8`, `fp8_block128`) -> Mosaic in-VMEM W8A16 kernel.
        if (tryTier3W8A16(
            lhs,
            rhs,
            lhs_scale_norm,
            rhs_scale_norm,
            out_dtype,
            res_shape,
            k_dim,
            k_lhs_ax,
            k_rhs_ax,
            lhs_batching_axes,
            rhs_batching_axes,
            lhs_free_axes.constSlice(),
            rhs_free_axes.constSlice(),
        )) |w8a16_out| {
            return w8a16_out;
        }
    }

    // Tier 3B: StableHLO BF16 dequant fallback (`mxfp4`, `nvfp4`, `.f8e8m0` weights, unaligned layouts/sharding).
    const lhs_bf16 = dequantizeToBf16Tpu(lhs, lhs_scale);
    const rhs_bf16 = dequantizeToBf16Tpu(rhs, rhs_scale);
    return lhs_bf16.dotGeneralWithDType(
        rhs_bf16,
        lhs_contracting_axes,
        rhs_contracting_axes,
        lhs_batching_axes,
        rhs_batching_axes,
        .f32,
    ).convert(out_dtype);
}

/// `shape` with every dimension collapsed to 1
fn onesGrid(shape: Shape, dt: DataType) Shape {
    var res = shape.withDtype(dt);
    for (0..res.rank()) |i| {
        res = res.setDim(i, 1);
    }

    return res;
}

fn scaledDotReference(in: []const Tensor, out_shape: Shape) Tensor {
    // Keep the unmatched-composite marker in the graph for backend lowering.
    const ctx = zml.Compiler.current();
    const op = stablehlo.custom_call(
        ctx.mlir_ctx,
        &.{ in[0].value(), in[1].value(), in[2].value(), in[3].value() },
        &.{mlirx.Type.rankedTensor(ctx.mlir_ctx, out_shape)},
        .{
            .call_target_name = "zml$scaled_dot_unmatched",
            .has_side_effect = false,
            .backend_config = .{ .typed_ffi = .dict(ctx.mlir_ctx, &.{}) },
        },
        ctx.location,
    ).appendTo(ctx.currentScope().block);
    if (ctx.manual_computation_depth > 0 and ctx.partitioner == .gspmd) {
        op.setAttributeByName("mhlo.sharding", .string(ctx.mlir_ctx, "{manual}"));
    }
    return Tensor._result(out_shape, op.result(0));
}

fn applyGlobalScale(acc: Tensor, igs: ?Tensor, wgs: ?Tensor) Tensor {
    if (igs == null and wgs == null) {
        return acc;
    }

    var res = acc.convert(.f32);
    if (wgs) |w| {
        res = res.mul(w.convert(.f32).broad(res.shape()));
    }

    if (igs) |i| {
        res = res.mul(i.convert(.f32).broad(res.shape()));
    }

    return res.convert(acc.dtype());
}

pub const TokenEmbedding = struct {
    weight: Tensor,

    pub fn forward(self: TokenEmbedding, idx: Tensor) Tensor {
        stdx.debug.assert(idx.dtype().isInteger(), "TokenEmbedding expects an integer input, received: {f}", .{idx});
        stdx.debug.assert(self.weight.rank() == 2, "TokenEmbedding expects it's weight Tensor to be a 2D matrix, got {f}", .{self.weight});
        return self.weight.withTags(.{ .voc, .d }).gather(.{ .voc = idx }, .{});
    }
};

pub const Activation = union(enum) {
    sigmoid,
    tanh,
    relu,
    leakyReLU: f32,
    elu: f32,
    silu,
    gelu,
    quick_gelu,

    pub fn forward(self: Activation, x: Tensor) Tensor {
        return switch (self) {
            .sigmoid => x.sigmoid(),
            .tanh => x.tanh(),
            .relu => x.relu(),
            .silu => x.silu(),
            .gelu => x.gelu(),
            .elu => |alpha| elu(x, alpha),
            .quick_gelu => x.quickGelu(),
            .leakyReLU => |slope| x.leakyReLU(slope),
        };
    }
};

pub fn elu(x: Tensor, alpha: f32) Tensor {
    return x.cmp(.GE, Tensor.scalar(0, x.dtype())).select(
        x,
        x.exp().addConstant(-1).scale(alpha),
    );
}

/// Layer Normalization
pub const LayerNorm = struct {
    weight: Tensor,
    bias: ?Tensor = null,
    eps: f32 = 1e-5,

    pub fn forward(self: LayerNorm, x: Tensor) Tensor {
        const normed = normalizeVariance(x, self.eps);
        const ax = x.axis(-1);
        var out = normed.mul(self.weight.broadcast(x.shape(), &.{ax}));
        if (self.bias) |bias| out = out.add(bias.broadcast(x.shape(), &.{ax}));

        return out;
    }
};

pub fn rmsNorm(x_: Tensor, axis: anytype, eps: f32) Tensor {
    const ax = x_.axis(axis);
    // upcast to improve precision
    var x = x_.convert(.f32);
    const variance = x.powByConst(2).mean(ax);
    const rsqrt = Tensor.rsqrt(variance.addConstant(eps));
    return x.mul(rsqrt.broad(x.shape())).convert(x_.dtype());
}

/// Center and scale by the variance.
/// normalize(x, eps) = (x - mean(x)) / sqrt(var(x) + eps)
/// Work on the last axis.
pub fn normalizeVariance(x: Tensor, eps: f32) Tensor {
    const N: f32 = @floatFromInt(x.dim(-1));

    // Upcast to improve precision
    const xf32 = x.convert(.f32);
    const mean = xf32.sum(-1).scale(1.0 / N);
    const mean_dev = xf32.sub(mean);
    const variance = mean_dev.mul(mean_dev).sum(-1).divByConst(N);
    const rsqrt = Tensor.rsqrt(variance.addConstant(eps));

    return mean_dev.mul(rsqrt).convert(x.dtype());
}

// ref: https://pytorch.org/docs/stable/generated/torch.nn.functional.normalize.html
// Implementation equivalent to `nn.functional.normalize(tensor, dim=-1)` call
pub fn normalizeL2(input: Tensor, eps: f32) Tensor {
    const inv_norm = input.powByConst(2).sum(-1).addConstant(eps).rsqrt();
    return input.mul(inv_norm);
}

test normalizeL2 {
    const platform = zml.testing.env();

    const input: zml.Tensor = .init(.{ 2, 2 }, .f32);

    var exe = try platform.compileFn(std.testing.allocator, std.testing.io, normalizeL2, .{ input, 1e-12 }, .{});
    defer exe.deinit();

    var input_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input.shape(), std.mem.sliceAsBytes(&[_]f32{ -0.9686, -1.0058, -1.7808, 0.6698 }));
    defer input_buffer.deinit();

    var res = try exe.eval(std.testing.allocator, std.testing.io, .{input_buffer});
    defer res.deinit();

    const expectation: Slice = .init(input.shape(), std.mem.sliceAsBytes(&[_]f32{ -0.6937, -0.7203, -0.9360, 0.3520 }));
    try zml.testing.expectClose(std.testing.io, expectation, res, .{});
}

pub const RopeOpts = struct {
    layout: Layout = .real_im_pass,
    scaling: Scaling = .{ .default = .{} },

    /// There are 3 layouts corresponding to how to split `x` in real/imag/passthrough parts.
    /// The hard part is that HF models don't specify the layout they use.
    /// But HF models don't use the `interleaved` format,
    /// and most models don't have a Rope passthrough, so real_im_pass and real_pass_im_pass are the same.
    ///
    /// * real_im_pass: [x_re0, x_re1, ..., x_im0, x_im1, ..., p_re0, p_re1, ..., p_im0, p_im1, ...]
    /// * real_pass_im_pass: [x_re0, x_re1, ..., p_re0, p_re1, ..., x_im0, x_im1, ..., p_im0, p_im1, ...]
    /// * interleaved: : [x_re0, x_im0, x_re1, x_im1, ..., p_re0, p_im0, p_re1, p_im1, ...]
    pub const Layout = enum { real_im_pass, real_pass_im_pass, interleaved };

    /// There are several ways to init the scaling aka "inv_freq"
    pub const Scaling = union(enum) {
        default: Default,
        llama3: Llama3,
        yarn: Yarn,
        linear: Scaling.Linear,
        proportional: Scaling.Proportional,

        pub const Default = struct {
            rope_theta: f32 = 10000,
        };

        pub const Llama3 = struct {
            factor: f32,
            high_freq_factor: f32,
            low_freq_factor: f32,
            original_max_position_embeddings: u32,
            truncate: bool = true,
            rope_theta: f32 = 10000,
        };

        pub const Yarn = struct {
            beta_fast: f32 = 32.0,
            beta_slow: f32 = 1.0,
            factor: ?f32 = null,
            mscale: ?f32 = null,
            mscale_all_dim: ?f32 = null,
            truncate: bool = true,
            original_max_position_embeddings: u32,
            rope_theta: f32 = 10000,
            llama_4_scaling_beta: ?f32 = null,
            attention_factor: ?f32 = null,
            partial_rotary_factor: f32 = 1.0,
        };

        pub const Linear = struct {
            factor: f32,
            rope_theta: f32 = 10000,
        };

        pub const Proportional = struct {
            partial_rotary_factor: f32 = 1.0,
            rope_theta: f32 = 10000,
        };

        /// Read a Rope scaling config from HF config.json format.
        pub fn jsonParse(allocator: std.mem.Allocator, source: anytype, options: std.json.ParseOptions) !Scaling {
            return jsonParseFromValue(
                allocator,
                try std.json.innerParse(std.json.Value, allocator, source, options),
                options,
            );
        }

        pub fn jsonParseFromValue(allocator: std.mem.Allocator, source: std.json.Value, options: std.json.ParseOptions) std.json.ParseFromValueError!Scaling {
            _ = allocator;
            _ = options;
            if (source == .null) return .{ .default = .{} };

            if (source != .object) return error.InvalidEnumTag;

            const obj = source.object;
            const impl = obj.get("rope_type") orelse return error.MissingField;
            if (impl != .string) return error.InvalidEnumTag;
            if (std.mem.eql(u8, impl.string, "llama3")) {
                // Note: leaky is fine here cause Llama3 struct don't need to allocate memory.
                return .{ .llama3 = try std.json.parseFromValueLeaky(Llama3, stdx.noalloc, source, .{ .ignore_unknown_fields = true }) };
            } else if (std.mem.eql(u8, impl.string, "default")) {
                return .{ .default = try std.json.parseFromValueLeaky(Default, stdx.noalloc, source, .{ .ignore_unknown_fields = true }) };
            } else if (std.mem.eql(u8, impl.string, "yarn")) {
                return .{ .yarn = try std.json.parseFromValueLeaky(Yarn, stdx.noalloc, source, .{ .ignore_unknown_fields = true }) };
            } else if (std.mem.eql(u8, impl.string, "linear")) {
                return .{ .linear = try std.json.parseFromValueLeaky(Scaling.Linear, stdx.noalloc, source, .{ .ignore_unknown_fields = true }) };
            } else if (std.mem.eql(u8, impl.string, "proportional")) {
                return .{ .proportional = try std.json.parseFromValueLeaky(Scaling.Proportional, stdx.noalloc, source, .{ .ignore_unknown_fields = true }) };
            } else {
                log.warn("Unsupported Rope implementation: {s}, will use the default one which will produce altered results", .{impl.string});
                return .{ .default = .{} };
            }
        }

        fn getMScale(factor: f32, mscale: f32) f32 {
            if (mscale < 1.0) {
                return 1.0;
            }
            return 0.1 * mscale * @log(factor) + 1.0;
        }

        pub fn attentionScaling(scaling: Scaling) f32 {
            return switch (scaling) {
                .yarn => |yarn| yarn_scaling: {
                    const attention_factor = if (yarn.attention_factor) |af| af else b: {
                        break :b if (yarn.mscale != null and yarn.mscale_all_dim != null)
                            getMScale(yarn.factor.?, yarn.mscale.?) / getMScale(yarn.factor.?, yarn.mscale_all_dim.?)
                        else
                            getMScale(yarn.factor.?, 1.0);
                    };
                    break :yarn_scaling attention_factor;
                },
                else => 1.0,
            };
        }

        pub fn setRopeTheta(self: *Scaling, rope_theta: f32) void {
            // NOTE(Corendos): We can use a "inline else" because `rope_theta` is mandatory in each variant.
            return switch (self.*) {
                inline else => |*s| s.rope_theta = rope_theta,
            };
        }

        pub fn getRopeTheta(self: *const Scaling) f32 {
            // NOTE(Corendos): We can use a "inline else" because `rope_theta` is mandatory in each variant.
            return switch (self.*) {
                inline else => |s| s.rope_theta,
            };
        }

        pub fn partialRotaryDim(self: *const Scaling, head_dim: i64) u32 {
            return switch (self.*) {
                inline .yarn, .proportional => |s| @intFromFloat(@floor(
                    @as(f32, @floatFromInt(head_dim)) * std.math.clamp(s.partial_rotary_factor, 0.0, 1.0),
                )),
                .default, .llama3, .linear => @intCast(head_dim),
            };
        }
    };
};

/// Rotary position embedding modify queries and keys tensor before compute Q * K in self attention.
/// This biases a token to look at token near him.
/// The nice thing with rope is that you can cache the modified queries and keys directly.
/// See: https://paperswithcode.com/method/rope
///
/// Expected shapes of tensor:
/// - x: .{ .s, .hd } where .s is the sequence length and .hd the head dimension
/// - pos_idx: optional tensor which indicates which positions are needed.
///   When not set `rope` return all positions from 0 to x.dim(.s) which is the max seq len.
pub fn rope(x: Tensor, pos_idx: ?Tensor, opts: RopeOpts) Tensor {
    const head_dim = x.dim(.hd);
    stdx.debug.assert(@mod(head_dim, 2) == 0, "rope expects a even head dim (.hd), got {f}", .{x});

    const idx = if (pos_idx) |idx| blk: {
        stdx.debug.assert(x.shape().hasTags(.{.hd}), "rope expects x argument to have .hd axes got: rope(x={f}, idx={f})", .{ x, idx });
        break :blk idx;
    } else blk: {
        stdx.debug.assert(x.shape().hasTags(.{ .s, .hd }), "rope expects x argument to have both .s and .hd axes got: rope(x={f})", .{x});
        break :blk Tensor.arange(.{ .end = x.dim(.s) }, .f32).withTags(.{.s});
    };

    const rotary_dim: u32 = opts.scaling.partialRotaryDim(head_dim);
    stdx.debug.assert(rotary_dim > 0 and @mod(rotary_dim, 2) == 0, "partial rope expects a even head dim (.hd), got {d}", .{rotary_dim});

    const x_real, const x_imag, const x_pass = splitRealImgPass(x, opts.layout, rotary_dim);
    const inv_freq = invFreq(head_dim, opts).withTags(.{.hd});

    // compute sin and cos in f32 before downcasting to x type.
    const inv_freq_pos = zml.Tensor.outer(idx.convert(.f32), inv_freq);
    const scaling = opts.scaling.attentionScaling();
    const cos = inv_freq_pos.cos().scale(scaling).convert(x.dtype()).broad(x_real.shape());
    const sin = inv_freq_pos.sin().scale(scaling).convert(x.dtype()).broad(x_real.shape());

    // apply rotation
    const y_real = x_real.mul(cos).sub(x_imag.mul(sin));
    const y_imag = x_real.mul(sin).add(x_imag.mul(cos));

    return mergeRealImgPass(y_real, y_imag, x_pass, opts.layout);
}

pub fn splitRealImg(x: Tensor, layout: RopeOpts.Layout) [2]Tensor {
    const n = x.dim(-1);

    return switch (layout) {
        .real_im_pass, .real_pass_im_pass => .{
            x.slice(-1, .{ .end = @divExact(n, 2) }),
            x.slice(-1, .{ .start = @divExact(n, 2), .end = n }),
        },
        .interleaved => .{
            x.slice(-1, .{ .start = 0, .step = 2 }),
            x.slice(-1, .{ .start = 1, .step = 2 }),
        },
    };
}

const Pass = union(RopeOpts.Layout) {
    real_im_pass: Tensor,
    real_pass_im_pass: [2]Tensor,
    interleaved: Tensor,
};

pub fn splitRealImgPass(x: Tensor, layout: RopeOpts.Layout, rotary_dim: u32) struct { Tensor, Tensor, ?Pass } {
    const ax = x.axis(.hd);
    const hd = x.dim(ax);
    if (rotary_dim == hd) {
        const real, const img = splitRealImg(x, layout);
        return .{ real, img, null };
    }

    const half = @divExact(x.dim(ax), 2);
    const half_rotary = @divExact(rotary_dim, 2);
    return switch (layout) {
        .real_im_pass => .{
            x.slice(ax, .{ .end = half_rotary }),
            x.slice(ax, .{ .start = half_rotary, .end = rotary_dim }),
            .{ .real_im_pass = x.slice(ax, .{ .start = rotary_dim }) },
        },
        .real_pass_im_pass => .{
            x.slice(ax, .{ .end = half_rotary }),
            x.slice(ax, .{ .start = half, .end = half + half_rotary }),
            .{ .real_pass_im_pass = .{
                x.slice(ax, .{ .start = half_rotary, .end = half }),
                x.slice(ax, .{ .start = half + half_rotary }),
            } },
        },
        .interleaved => .{
            x.slice(ax, .{ .start = 0, .end = rotary_dim, .step = 2 }),
            x.slice(ax, .{ .start = 1, .end = rotary_dim, .step = 2 }),
            .{ .interleaved = x.slice(ax, .{ .start = rotary_dim }) },
        },
    };
}

pub fn mergeRealImg(x_real: Tensor, x_imag: Tensor, layout: RopeOpts.Layout) Tensor {
    return switch (layout) {
        .real_im_pass, .real_pass_im_pass => .concatenate(&.{ x_real, x_imag }, -1),
        .interleaved => Tensor.stack(&.{ x_real, x_imag }, .last, .interleaved_real_img)
            .merge(.{ .hd = .{ .hd, .interleaved_real_img } }),
    };
}

pub fn mergeRealImgPass(x_real: Tensor, x_imag: Tensor, x_pass: ?Pass, layout: RopeOpts.Layout) Tensor {
    if (x_pass == null) return mergeRealImg(x_real, x_imag, layout);

    return switch (x_pass.?) {
        .real_im_pass => |pass| .concatenate(&.{ x_real, x_imag, pass }, .hd),
        .real_pass_im_pass => |pass| .concatenate(&.{ x_real, pass[0], x_imag, pass[1] }, .hd),
        .interleaved => |pass| .concatenate(
            &.{
                Tensor.stack(&.{ x_real, x_imag }, .last, .interleaved_real_img)
                    .merge(.{ .hd = .{ .hd, .interleaved_real_img } }),
                pass,
            },
            .hd,
        ),
    };
}

/// {exp( - n * ln(10_000) / N ) | n in [0..N] }
pub fn invFreq(N: i64, opts: RopeOpts) Tensor {
    const allocator = zml.Compiler.current().allocator;
    const N_half: u32 = @intCast(@divExact(N, 2));
    const num_freqs: u32 = opts.scaling.partialRotaryDim(N_half);

    const inv_freq = allocator.alloc(f32, num_freqs) catch @panic("OOM");
    defer allocator.free(inv_freq);

    _invFreq(opts, inv_freq, N_half);
    return .constantTensor(.init(.{num_freqs}, .f32), @ptrCast(inv_freq));
}

fn _invFreq(opts: RopeOpts, inv_freq: []f32, half_head_dim: u32) void {
    const N: u32 = @intCast(inv_freq.len);
    // Default frequencies
    for (0.., inv_freq) |n, *f| {
        f.* = @exp(-@log(opts.scaling.getRopeTheta()) * stdx.math.divFloat(f32, n, N));
    }

    switch (opts.scaling) {
        .default => {},
        .proportional => {
            // proportional uses the original number of dimensions,
            // instead of the actual number of rotated dims.
            for (0.., inv_freq[0..]) |n, *f| {
                f.* = @exp(-@log(opts.scaling.getRopeTheta()) * stdx.math.divFloat(f32, n, half_head_dim));
            }
        },
        .linear => |l| {
            for (inv_freq) |*f| f.* /= l.factor;
        },
        .llama3 => |s| {
            // https://arxiv.org/pdf/2309.16039
            // After Llama2 they observed that the rope frequencies where too sharp and hurting long distance attention.
            // In Llama3 they used a higher base freq and also downscaled low frequencies.
            std.debug.assert(s.low_freq_factor < s.high_freq_factor);
            const M: f64 = @floatFromInt(s.original_max_position_embeddings);
            const f_high = s.high_freq_factor * (2 * std.math.pi) / M;
            const f_low = s.low_freq_factor * (2 * std.math.pi) / M;
            const downscaling = 1.0 / s.factor;

            for (0..N, inv_freq) |n, f| {
                if (f > f_high) {
                    // High freq match default implem
                } else if (f < f_low) {
                    // Downscaling for low freq
                    inv_freq[n] *= downscaling;
                } else {
                    // Linear interpolation for middle freq
                    const lerp: f64 = (inv_freq[n] - f_low) / (f_high - f_low);
                    inv_freq[n] *= @floatCast(lerp + (1 - lerp) * downscaling);
                }
            }
        },
        .yarn => |s| {
            const N_f: f64 = @floatFromInt(N);
            const M: f64 = @floatFromInt(s.original_max_position_embeddings);
            const f_high = s.beta_fast * (2 * std.math.pi) / M;
            const f_low = s.beta_slow * (2 * std.math.pi) / M;
            const downscaling = 1.0 / s.factor.?;

            // This isn't a typo: low n have a high frequency, high n have a low frequency.
            var n_low: f64 = -@log(f_high) / @log(opts.scaling.getRopeTheta()) * N_f;
            var n_high: f64 = -@log(f_low) / @log(opts.scaling.getRopeTheta()) * N_f;
            if (s.truncate) {
                n_high = std.math.ceil(n_high);
                n_low = std.math.floor(n_low);
            }
            std.debug.assert(n_high > n_low);
            for (0..N, inv_freq) |n, f| {
                if (f > f_high) {
                    // High freq match default implem
                } else if (f < f_low) {
                    // Downscaling for low freq
                    inv_freq[n] *= downscaling;
                } else {
                    // Yarn use lerp too but not in the frequency space, in the time space.
                    const lerp: f64 = (n_high - @as(f64, @floatFromInt(n))) / (n_high - n_low);
                    inv_freq[n] *= @floatCast(lerp + (1 - lerp) * downscaling);
                }
            }
        },
    }
}

test "invFreq Llama3" {
    // Llama 3.2-1B config
    const llama_conf: RopeOpts = .{
        .scaling = .{ .llama3 = .{
            .factor = 32,
            .high_freq_factor = 4,
            .low_freq_factor = 1,
            .original_max_position_embeddings = 8192,
            .rope_theta = 500_000,
        } },
    };
    const llama_freq = [_]f32{ 1.000000000000e+00, 6.636012792587e-01, 4.403666257858e-01, 2.922278344631e-01, 1.939227581024e-01, 1.286873817444e-01, 8.539710193872e-02, 5.666961893439e-02, 3.760603070259e-02, 2.495540864766e-02, 1.656044088304e-02, 1.098952908069e-02, 7.292665075511e-03, 4.839421249926e-03, 3.211446106434e-03, 1.290548010729e-03, 4.295567050576e-04, 9.708286233945e-05, 1.946163865796e-05, 1.291476746701e-05, 8.570255886298e-06, 5.687232260243e-06, 3.774054448513e-06, 2.504467147446e-06, 1.661967417022e-06, 1.102883629756e-06, 7.318749339902e-07, 4.856731266045e-07, 3.222932889457e-07, 2.138742303259e-07, 1.419272024350e-07, 9.418306490261e-08 };

    var inv_freq: @TypeOf(llama_freq) = undefined;
    _invFreq(llama_conf, &inv_freq, 32);
    for (llama_freq, inv_freq, 0..) |expected, actual, i| {
        errdefer log.err("Mismatch at position {d}.\nExpected: {any}\nActual:   {any}", .{ i, llama_freq, inv_freq });
        try std.testing.expectApproxEqRel(expected, actual, 1e-5);
    }
}

test "invFreq Yarn" {
    const yarn_conf: RopeOpts = .{
        .scaling = .{ .yarn = .{
            .factor = 32.0,
            .beta_fast = 32.0,
            .beta_slow = 1.0,
            .original_max_position_embeddings = 4096,
            .truncate = true,
            .rope_theta = 150_000,
        } },
    };
    const yarn_freq = [_]f32{ 1.000000000000e+00, 6.890442967415e-01, 4.747820496559e-01, 3.271458745003e-01, 2.254180014133e-01, 1.553229838610e-01, 1.070244237781e-01, 7.374456524849e-02, 5.081327259541e-02, 3.162075206637e-02, 1.945096626878e-02, 1.179219130427e-02, 7.015713956207e-03, 4.069554619491e-03, 2.277272054926e-03, 1.206130953506e-03, 5.809474969283e-04, 2.279478358105e-04, 3.830881178146e-05, 2.639646845637e-05, 1.818833698053e-05, 1.253256959899e-05, 8.635495760245e-06, 5.950239483354e-06, 4.099978468730e-06, 2.825066758305e-06, 1.946596285052e-06, 1.341290953860e-06, 9.242089618056e-07, 6.368209142238e-07, 4.387978549403e-07, 3.023511396805e-07 };

    var inv_freq: @TypeOf(yarn_freq) = undefined;
    _invFreq(yarn_conf, &inv_freq, 32);
    for (yarn_freq, inv_freq, 0..) |expected, actual, i| {
        errdefer log.err("Mismatch at position {d}.\nExpected: {d}\nActual:   {d}", .{ i, stdx.fmt.slice(&yarn_freq), stdx.fmt.slice(&inv_freq) });
        try std.testing.expectApproxEqRel(expected, actual, 1e-5);
    }
    try std.testing.expectApproxEqRel(1.3465735902799727, yarn_conf.scaling.attentionScaling(), 1e-5);
}

test "RopeOpts.Scaling parses proportional" {
    const json =
        \\{
        \\  "rope_type": "proportional",
        \\  "partial_rotary_factor": 0.25,
        \\  "rope_theta": 1000000
        \\}
    ;
    var value = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer value.deinit();

    const scaling = try RopeOpts.Scaling.jsonParseFromValue(std.testing.allocator, value.value, .{});
    switch (scaling) {
        .proportional => |p| {
            try std.testing.expectApproxEqRel(0.25, p.partial_rotary_factor, 1e-6);
            try std.testing.expectApproxEqRel(1_000_000, p.rope_theta, 1e-6);
        },
        else => try std.testing.expect(false),
    }
}

test "RopeOpts.Scaling parses yarn partial rotary factor" {
    const json =
        \\{
        \\  "rope_type": "yarn",
        \\  "factor": 32.0,
        \\  "original_max_position_embeddings": 4096,
        \\  "partial_rotary_factor": 0.5
        \\}
    ;
    var value = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer value.deinit();

    const scaling = try RopeOpts.Scaling.jsonParseFromValue(std.testing.allocator, value.value, .{});
    switch (scaling) {
        .yarn => |y| {
            try std.testing.expectApproxEqRel(0.5, y.partial_rotary_factor, 1e-6);
        },
        else => try std.testing.expect(false),
    }
}

test "RopeOpts.Scaling parses default rope type" {
    const json =
        \\{
        \\  "rope_type": "default",
        \\  "rope_theta": 10000
        \\}
    ;
    var value = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, json, .{});
    defer value.deinit();

    const scaling = try RopeOpts.Scaling.jsonParseFromValue(std.testing.allocator, value.value, .{});
    switch (scaling) {
        .default => |d| {
            try std.testing.expectApproxEqRel(10_000, d.rope_theta, 1e-6);
        },
        else => try std.testing.expect(false),
    }
}

test "real/img" {
    const platform = zml.testing.env();

    const Fns = struct {
        fn testSplitMergeIsId(layout: RopeOpts.Layout) Tensor {
            const x = Tensor.arange(.{ .end = 20 }, .f32).reshape(.{ .n = 5, .hd = 4 });
            const real, const imag = splitRealImg(x, layout);
            const y = mergeRealImg(real, imag, layout);
            const real2, const imag2 = splitRealImg(y, layout);
            return real.cmp(.EQ, real2).flatten().convert(.i32).sum(-1).add(
                imag.cmp(.EQ, imag2).flatten().convert(.i32).sum(-1),
            );
        }

        fn testSplitSeqVoid(_: void) Tensor {
            const x = Tensor.arange(.{ .end = 20 }, .f32).reshape(.{ .n = 5, .hd = 4 });
            const real, const imag = splitRealImg(x, .real_im_pass);
            const x_real = Tensor.concatenate(&.{
                Tensor.arange(.{ .start = 0, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
                Tensor.arange(.{ .start = 1, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
            }, 1);
            const x_imag = Tensor.concatenate(&.{
                Tensor.arange(.{ .start = 2, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
                Tensor.arange(.{ .start = 3, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
            }, 1);

            return real.cmp(.EQ, x_real).flatten().convert(.i32).sum(-1).add(
                imag.cmp(.EQ, x_imag).flatten().convert(.i32).sum(-1),
            );
        }

        fn testSplitSeq() Tensor {
            const x = Tensor.arange(.{ .end = 20 }, .f32).reshape(.{ 5, 4 });
            const real, const imag = splitRealImg(x, .real_im_pass);
            const x_real = Tensor.concatenate(&.{
                Tensor.arange(.{ .start = 0, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
                Tensor.arange(.{ .start = 1, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
            }, 1);
            const x_imag = Tensor.concatenate(&.{
                Tensor.arange(.{ .start = 2, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
                Tensor.arange(.{ .start = 3, .end = 20, .step = 4 }, .f32).reshape(.{ 5, 1 }),
            }, 1);

            return real.cmp(.EQ, x_real).flatten().convert(.i32).sum(-1).add(
                imag.cmp(.EQ, x_imag).flatten().convert(.i32).sum(-1),
            );
        }

        fn testSplitInterleaved() Tensor {
            const x = Tensor.arange(.{ .end = 20 }, .f32).reshape(.{ 5, 4 });
            const real, const imag = splitRealImg(x, .interleaved);
            const x_real = Tensor.arange(.{ .start = 0, .end = 20, .step = 2 }, .f32).reshape(.{ 5, 2 });
            const x_imag = Tensor.arange(.{ .start = 1, .end = 20, .step = 2 }, .f32).reshape(.{ 5, 2 });

            return real.cmp(.EQ, x_real).flatten().convert(.i32).sum(-1).add(
                imag.cmp(.EQ, x_imag).flatten().convert(.i32).sum(-1),
            );
        }
    };
    {
        var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Fns.testSplitMergeIsId, .{.interleaved}, .{});
        defer exe.deinit();

        var d_interleaved = try exe.eval(std.testing.allocator, std.testing.io, {});
        defer d_interleaved.deinit();
        try std.testing.expectEqual(20, try d_interleaved.getValue(i32, std.testing.io));
    }
    {
        var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Fns.testSplitMergeIsId, .{.real_im_pass}, .{});
        defer exe.deinit();

        var d_sequential = try exe.eval(std.testing.allocator, std.testing.io, {});
        defer d_sequential.deinit();
        try std.testing.expectEqual(20, try d_sequential.getValue(i32, std.testing.io));
    }

    // test the function that accepts 1 void argument
    {
        var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Fns.testSplitSeqVoid, .{{}}, .{});
        defer exe.deinit();

        var d_split_seq_void = try exe.eval(std.testing.allocator, std.testing.io, {});
        defer d_split_seq_void.deinit();
        try std.testing.expectEqual(20, try d_split_seq_void.getValue(i32, std.testing.io));
    }

    // test the function that takes NO arguments
    {
        var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Fns.testSplitSeq, .{}, .{});
        defer exe.deinit();

        var d_split_seq = try exe.eval(std.testing.allocator, std.testing.io, {});
        defer d_split_seq.deinit();
        try std.testing.expectEqual(20, try d_split_seq.getValue(i32, std.testing.io));
    }

    {
        var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Fns.testSplitInterleaved, .{}, .{});
        defer exe.deinit();

        var d_split_seq = try exe.eval(std.testing.allocator, std.testing.io, {});
        defer d_split_seq.deinit();
        try std.testing.expectEqual(20, try d_split_seq.getValue(i32, std.testing.io));
    }
}

test rope {
    const platform = zml.testing.env();

    const Local = struct {
        fn _fwd(x: Tensor, opts: RopeOpts) Tensor {
            var input = x;
            {
                // Convert input to the requested format
                const real, const imag = splitRealImg(input, .real_im_pass);
                input = mergeRealImg(real, imag, opts.layout);
            }
            var res = rope(input, null, opts).squeeze(0);

            {
                // Convert back to sequential
                const real, const imag = splitRealImg(res, opts.layout);
                res = mergeRealImg(real, imag, .real_im_pass);
            }
            return res;
        }
    };

    // x is made such as the interleaved and sequential reps are the same.
    // So the two implementations should give the same results.
    const x: zml.Tensor = .init(.{ .b = 1, .s = 5, .hd = 4 }, .f32);
    var exe_interleaved = try platform.compileFn(std.testing.allocator, std.testing.io, Local._fwd, .{ x, RopeOpts{ .layout = .interleaved } }, .{});
    defer exe_interleaved.deinit();

    var exe_sequential = try platform.compileFn(std.testing.allocator, std.testing.io, Local._fwd, .{ x, RopeOpts{ .layout = .real_im_pass } }, .{});
    defer exe_sequential.deinit();

    const x_values: [5][4]f32 = @splat(.{ 1.0, 0.1, -1.0, -0.5 });
    var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&x_values));
    defer x_buffer.deinit();

    var res1 = try exe_interleaved.eval(std.testing.allocator, std.testing.io, .{x_buffer});
    defer res1.deinit();
    var res2 = try exe_sequential.eval(std.testing.allocator, std.testing.io, .{x_buffer});
    defer res2.deinit();

    try zml.testing.expectClose(std.testing.io, res1, res2, .{});
}

test "rope: Proportional" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const platform = zml.testing.env();

    const x: zml.Tensor = .init(.{ .s = 5, .hd = 16 }, .f32);
    var exe = try platform.compileFn(
        allocator,
        io,
        rope,
        .{
            x,
            null,
            .{
                .layout = .real_pass_im_pass,
                .scaling = .{ .proportional = .{ .partial_rotary_factor = 0.25 } },
            },
        },
        .{},
    );
    defer exe.deinit();

    const x_h: [5][16]f32 = @splat([_]f32{ 0.754, -0.146, 0.00443, -0.958, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 });
    var x_buffer: zml.Buffer = try .fromBytes(io, platform, x.shape(), @ptrCast(&x_h));
    defer x_buffer.deinit();

    const expected_h: [5][16]f32 = .{
        .{ 0.754, -0.146, 0.00443, -0.958, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ 0.667, -0.449, 0.00443, -0.958, -0.533, 0.834, 0.555, 0.853, 0.468, 0.904, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ -0.0328, -0.708, 0.00443, -0.958, -0.533, 0.834, 0.555, 0.853, 0.814, 0.719, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ -0.703, -0.897, 0.00443, -0.958, -0.533, 0.834, 0.555, 0.853, 0.412, 0.464, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ -0.727, -0.997, 0.00443, -0.958, -0.533, 0.834, 0.555, 0.853, -0.369, 0.162, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
    };
    const expected: zml.Slice = .init(x.shape(), std.mem.sliceAsBytes(&expected_h));

    var res = try exe.eval(allocator, io, .{ x_buffer, null });
    defer res.deinit();
    const res_h = try res.toSliceAlloc(allocator, io);
    defer res_h.free(allocator);

    errdefer std.log.warn("{d:20}", .{res_h});
    try zml.testing.expectClose(io, expected, res, .{});
}

test "rope: Yarn with partial_rotary_factor" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const platform = zml.testing.env();

    const x: zml.Tensor = .init(.{ .s = 5, .hd = 16 }, .f32);
    var exe = try platform.compileFn(
        allocator,
        io,
        rope,
        .{
            x,
            null,
            RopeOpts{
                .layout = .real_im_pass,
                .scaling = .{ .yarn = .{
                    .factor = 32.0,
                    .beta_fast = 32.0,
                    .beta_slow = 1.0,
                    .original_max_position_embeddings = 4096,
                    .truncate = true,
                    .rope_theta = 150_000,
                    .partial_rotary_factor = 0.25,
                } },
            },
        },
        .{},
    );
    defer exe.deinit();

    const x_h: [5][16]f32 = @splat([_]f32{ 0.754, -0.146, 0.00443, -0.958, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 });
    var x_buffer: zml.Buffer = try .fromBytes(io, platform, x.shape(), @ptrCast(&x_h));
    defer x_buffer.deinit();

    const expected_h: [5][16]f32 = .{
        .{ 1.02, -0.197, 0.00597, -1.29, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ 0.544, -0.195, 0.858, -1.29, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ -0.428, -0.193, 0.921, -1.29, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ -1.01, -0.191, 0.137, -1.29, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
        .{ -0.659, -0.19, -0.772, -1.29, -0.533, 0.834, 0.555, 0.853, -0.309, 0.999, 0.983, -0.693, 0.979, 0.997, -0.359, 0.888 },
    };
    const expected: zml.Slice = .init(x.shape(), std.mem.sliceAsBytes(&expected_h));

    var res = try exe.eval(allocator, io, .{ x_buffer, null });
    defer res.deinit();
    const res_h = try res.toSliceAlloc(allocator, io);
    defer res_h.free(allocator);

    errdefer std.log.warn("{d:20}", .{res_h});
    try zml.testing.expectClose(io, expected, res, .{});
}

pub const UpsampleMode = enum {
    nearest,
    // TODO: Linear,
    // TODO: Bilinear,
    // TODO: Bicubic,
    // TODO: Trilinear,
};

/// Upsample
pub fn upsample(
    input: Tensor,
    opts: struct { mode: UpsampleMode, scale_factor: []const f64 },
) Tensor {
    // TODO(james): make `nearest` compatible with resizeBilinear and resizeBicubic, and wrap them here.
    // resize* have API which are more explicit, this assume you want to scale the N-2 last axes.
    stdx.debug.assert(3 <= input.rank() and input.rank() <= 5, "upsample is only implemented for (3,4,5)-D tensors, received {f}", .{input});
    stdx.debug.assert(opts.scale_factor.len == 1 or opts.scale_factor.len == input.rank() - 2, "scale factors", .{});
    return switch (opts.mode) {
        .nearest => {
            var scale_factors: [3]f64 = undefined;
            switch (opts.scale_factor.len) {
                1 => {
                    for (0..input.rank() - 2) |i| scale_factors[i] = opts.scale_factor[0];
                },
                else => @memcpy(scale_factors[0..opts.scale_factor.len], opts.scale_factor),
            }
            return nearest(input, scale_factors[0 .. input.rank() - 2]);
        },
    };
}

pub fn nearest(input: Tensor, scale_factor: []const f64) Tensor {
    var out_shape = input.shape();
    for (scale_factor, 0..) |sf, i| {
        out_shape._dims.set(i + 2, @intFromFloat(@floor(@as(f64, @floatFromInt(out_shape.dim(i + 2))) * sf)));
    }
    // TODO(james): remove this implicit two batching dims
    var sd: [3]u3 = undefined;
    var len_sd: usize = 0;
    for (2..input.rank()) |i| {
        if (input.dim(i) != out_shape.dim(i)) {
            sd[len_sd] = @intCast(i);
            len_sd += 1;
        }
    }
    const spatial_axes = sd[0..len_sd];
    var res = input;
    for (spatial_axes) |ax| {
        const n = out_shape.dim(ax);
        const ratio = stdx.math.divFloat(f32, input.dim(ax), n);
        const offsets = Tensor.arange(.{ .end = n }, .f32).addConstant(0.5).scale(ratio).floor().convert(.i32);
        res = ops.gather(res, &.{ax}, &.{offsets}, .{ .indices_are_sorted = true });
    }
    return res;
}

test nearest {
    const platform = zml.testing.env();

    // 3D Tensor (basic)
    {
        const input_3d_basic: zml.Tensor = .init(.{ 1, 1, 2 }, .i32);
        var exe = try platform.compileFn(
            std.testing.allocator,
            std.testing.io,
            upsample,
            .{ input_3d_basic, .{ .scale_factor = &.{3}, .mode = .nearest } },
            .{},
        );
        defer exe.deinit();

        var input_3d_basic_buffer: zml.Buffer = try .fromBytes(
            std.testing.io,
            platform,
            input_3d_basic.shape(),
            std.mem.sliceAsBytes(&[1][1][2]i32{.{.{ 1, 2 }}}),
        );
        defer input_3d_basic_buffer.deinit();

        var result = try exe.eval(std.testing.allocator, std.testing.io, .{input_3d_basic_buffer});
        defer result.deinit();

        try std.testing.expectEqualSlices(i64, &.{ 1, 1, 6 }, result.shape().dims());
        const expected: Slice = .init(Shape.init(.{ 1, 1, 6 }, .i32), std.mem.sliceAsBytes(&[1][1][6]i32{.{.{ 1, 1, 1, 2, 2, 2 }}}));
        try zml.testing.expectClose(std.testing.io, expected, result, .{});
    }

    // 3D Tensor (advanced)
    {
        const input_3d_advanced: zml.Tensor = .init(.{ 2, 3, 4 }, .i32);
        var exe = try platform.compileFn(
            std.testing.allocator,
            std.testing.io,
            upsample,
            .{ input_3d_advanced, .{ .scale_factor = &.{2}, .mode = .nearest } },
            .{},
        );
        defer exe.deinit();

        var input_3d_advanced_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input_3d_advanced.shape(), std.mem.sliceAsBytes(&[2][3][4]i32{
            .{ .{ 1, 2, 3, 4 }, .{ 5, 6, 7, 8 }, .{ 9, 10, 11, 12 } },
            .{ .{ 13, 14, 15, 16 }, .{ 17, 18, 19, 20 }, .{ 21, 22, 23, 24 } },
        }));
        defer input_3d_advanced_buffer.deinit();

        var result = try exe.eval(std.testing.allocator, std.testing.io, .{input_3d_advanced_buffer});
        defer result.deinit();

        try std.testing.expectEqualSlices(i64, &.{ 2, 3, 8 }, result.shape().dims());
        const expected: Slice = .init(Shape.init(.{ 2, 3, 8 }, .i32), std.mem.sliceAsBytes(&[2][3][8]i32{
            .{
                .{ 1, 1, 2, 2, 3, 3, 4, 4 },
                .{ 5, 5, 6, 6, 7, 7, 8, 8 },
                .{ 9, 9, 10, 10, 11, 11, 12, 12 },
            },
            .{
                .{ 13, 13, 14, 14, 15, 15, 16, 16 },
                .{ 17, 17, 18, 18, 19, 19, 20, 20 },
                .{ 21, 21, 22, 22, 23, 23, 24, 24 },
            },
        }));
        try zml.testing.expectClose(std.testing.io, expected, result, .{});
    }

    // 4D Tensor (basic)
    {
        const input_4d_basic: zml.Tensor = .init(.{ 1, 1, 2, 2 }, .i32);
        var exe = try platform.compileFn(
            std.testing.allocator,
            std.testing.io,
            upsample,
            .{ input_4d_basic, .{ .scale_factor = &.{ 3, 3 }, .mode = .nearest } },
            .{},
        );
        defer exe.deinit();

        var input_4d_basic_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input_4d_basic.shape(), std.mem.sliceAsBytes(&[_]i32{ 1, 2, 3, 4 }));
        defer input_4d_basic_buffer.deinit();

        var result = try exe.eval(std.testing.allocator, std.testing.io, .{input_4d_basic_buffer});
        defer result.deinit();

        try std.testing.expectEqualSlices(i64, &.{ 1, 1, 6, 6 }, result.shape().dims());
        const expected: Slice = .init(Shape.init(.{ 1, 1, 6, 6 }, .i32), std.mem.sliceAsBytes(&[1][1][6][6]i32{.{.{
            .{ 1, 1, 1, 2, 2, 2 },
            .{ 1, 1, 1, 2, 2, 2 },
            .{ 1, 1, 1, 2, 2, 2 },
            .{ 3, 3, 3, 4, 4, 4 },
            .{ 3, 3, 3, 4, 4, 4 },
            .{ 3, 3, 3, 4, 4, 4 },
        }}}));
        try zml.testing.expectClose(std.testing.io, expected, result, .{});
    }
    // 4D Tensor (advanced)
    {
        const input_4d_advanced: zml.Tensor = .init(.{ 2, 2, 2, 2 }, .i32);
        var exe = try platform.compileFn(
            std.testing.allocator,
            std.testing.io,
            upsample,
            .{ input_4d_advanced, .{ .scale_factor = &.{ 2, 2 }, .mode = .nearest } },
            .{},
        );
        defer exe.deinit();

        var input_4d_advanced_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input_4d_advanced.shape(), std.mem.sliceAsBytes(&[2][2][2][2]i32{ .{
            .{ .{ 1, 2 }, .{ 3, 4 } },
            .{ .{ 5, 6 }, .{ 7, 8 } },
        }, .{
            .{ .{ 9, 10 }, .{ 11, 12 } },
            .{ .{ 13, 14 }, .{ 15, 16 } },
        } }));
        defer input_4d_advanced_buffer.deinit();

        var result = try exe.eval(std.testing.allocator, std.testing.io, .{input_4d_advanced_buffer});
        defer result.deinit();

        try std.testing.expectEqualSlices(i64, &.{ 2, 2, 4, 4 }, result.shape().dims());
        const expected: Slice = .init(Shape.init(.{ 2, 2, 4, 4 }, .i32), std.mem.sliceAsBytes(&[2][2][4][4]i32{
            .{
                .{
                    .{ 1, 1, 2, 2 },
                    .{ 1, 1, 2, 2 },
                    .{ 3, 3, 4, 4 },
                    .{ 3, 3, 4, 4 },
                },
                .{
                    .{ 5, 5, 6, 6 },
                    .{ 5, 5, 6, 6 },
                    .{ 7, 7, 8, 8 },
                    .{ 7, 7, 8, 8 },
                },
            },
            .{
                .{
                    .{ 9, 9, 10, 10 },
                    .{ 9, 9, 10, 10 },
                    .{ 11, 11, 12, 12 },
                    .{ 11, 11, 12, 12 },
                },
                .{
                    .{ 13, 13, 14, 14 },
                    .{ 13, 13, 14, 14 },
                    .{ 15, 15, 16, 16 },
                    .{ 15, 15, 16, 16 },
                },
            },
        }));
        try zml.testing.expectClose(std.testing.io, expected, result, .{});
    }
    // 5D Tensor (basic)
    {
        const input_5d: zml.Tensor = .init(.{ 1, 1, 1, 2, 2 }, .i32);
        var exe = try platform.compileFn(
            std.testing.allocator,
            std.testing.io,
            upsample,
            .{ input_5d, .{ .scale_factor = &.{2}, .mode = .nearest } },
            .{},
        );
        defer exe.deinit();

        var input_5d_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input_5d.shape(), std.mem.sliceAsBytes(&[_]i32{ 1, 2, 3, 4 }));
        defer input_5d_buffer.deinit();

        var result = try exe.eval(std.testing.allocator, std.testing.io, .{input_5d_buffer});
        defer result.deinit();

        try std.testing.expectEqualSlices(i64, &.{ 1, 1, 2, 4, 4 }, result.shape().dims());
        const expected: Slice = .init(Shape.init(.{ 1, 1, 2, 4, 4 }, .i32), std.mem.sliceAsBytes(&[1][1][2][4][4]i32{
            .{
                .{
                    .{
                        .{ 1, 1, 2, 2 },
                        .{ 1, 1, 2, 2 },
                        .{ 3, 3, 4, 4 },
                        .{ 3, 3, 4, 4 },
                    },
                    .{
                        .{ 1, 1, 2, 2 },
                        .{ 1, 1, 2, 2 },
                        .{ 3, 3, 4, 4 },
                        .{ 3, 3, 4, 4 },
                    },
                },
            },
        }));
        try zml.testing.expectClose(std.testing.io, expected, result, .{});
    }
}

pub const ResizeOpts = struct {
    /// scalar tensor containing the original dimension of the image.
    /// It can be different from the image shape,
    /// if the image has been padded.
    /// This allows to compile one module that handle different input image sizes.
    original_len: ?Tensor = null,

    /// Internal precision to do the interpolation.
    /// Result will always use the same dtype than the original.
    /// If not set, will use the image dtype, unless it's an integer type, in which case f32 will be used.
    precision: ?zml.DataType = null,
};

pub fn resizeBilinear(image: Tensor, resized_axes: anytype, opt: ResizeOpts) Tensor {
    const new_size, const tags_ = Shape.parseStruct(u63, resized_axes);
    var out = image;
    for (new_size.constSlice(), tags_.constSlice()) |d, t| {
        const ax = image.shape().axis(t);
        const child_opt: ResizeOpts = .{
            .original_len = if (opt.original_len) |o| o.slice(0, .single(ax)) else null,
        };
        out = resizeLinear1d(out, ax, d, child_opt);
    }
    return out;
}

test resizeBilinear {
    const platform = zml.testing.env();

    // Only test shapes
    var comp = zml.Compiler.init(std.testing.allocator, std.testing.io, platform, .{});
    defer comp.deinit();
    comp.activate();
    defer comp.deactivate();

    const block = @import("mlir").Block.init(&.{}, &.{});
    const scope = comp.pushBlock(block);
    defer scope.pop();

    inline for (.{
        .{ .{ .a = 10, .b = 10 }, .{ .a = 20 }, .{ .a = 20, .b = 10 } },
        .{ .{ .a = 10, .b = 10 }, .{ .b = 5 }, .{ .a = 10, .b = 5 } },
        .{ .{ .a = 10, .b = 10 }, .{ .a = 20, .b = 5 }, .{ .a = 20, .b = 5 } },
    }) |testcase| {
        const x_shape, const resizing, const res_shape = testcase;
        const x = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(x_shape, .f16));
        const y = resizeBilinear(x, resizing, .{});
        try zml.testing.expectEqualShapes(Shape.init(res_shape, .f16), y.shape());
        try std.testing.expect(y.value().owner().verify());
    }
}

pub fn resizeLinear1d(image: Tensor, axis: i8, new_len: u63, opt: ResizeOpts) Tensor {
    const ax = image.axis(axis);
    const res_shape = image.shape().set(ax, new_len);

    const dtype = opt.precision orelse if (image.dtype().class() == .integer) .f32 else image.dtype();
    const og_len = opt.original_len orelse Tensor.scalar(image.dim(ax), dtype);
    const ratio = og_len.convert(dtype).scale(stdx.math.divFloat(f32, 1, new_len));
    const scaled = Tensor.arange(.{ .end = new_len }, dtype).mul(ratio);
    const left = scaled.floor();
    const right = left.addConstant(1);

    // TODO: check that two gather isn't too bad perf wise.
    // Normally we should use gatherSlices to collect the values 2 by 2,
    // but gatherSlices messes up with the order of axes.
    const left_val = ops.gather(image, &.{ax}, &.{left.convert(.i32)}, .{ .indices_are_sorted = true }).convert(dtype);
    const right_val = ops.gather(image, &.{ax}, &.{right.convert(.i32)}, .{ .indices_are_sorted = true }).convert(dtype);

    const left_weight = right.sub(scaled).broadcast(res_shape, &.{ax});
    const right_weight = scaled.sub(left).broadcast(res_shape, &.{ax});

    const res = left_val.mul(left_weight).add(right_val.mul(right_weight));
    return res.convert(image.dtype()).withTags(image.shape().tags());
}

/// Bicubic interpolation of the given image.
/// Warning as of May 2024 the cpu backend don't optimize this very well
/// and is not able to merge the weighting with the gather,
/// leading to 20x slow down compared to STB implementation.
pub fn resizeBicubic(image: Tensor, resized_axes: anytype, opt: ResizeOpts) Tensor {
    const new_size, const tags_ = Shape.parseStruct(u63, resized_axes);
    var out = image;
    for (new_size.constSlice(), tags_.constSlice()) |d, t| {
        const ax = image.shape().axis(t);
        const child_opt: ResizeOpts = .{
            .original_len = if (opt.original_len) |o| o.slice(0, .single(ax)) else null,
        };
        out = resizeCubic1d(out, ax, d, child_opt);
    }
    return out;
}

test resizeBicubic {
    const platform = zml.testing.env();

    // Only test shapes
    var comp = zml.Compiler.init(std.testing.allocator, std.testing.io, platform, .{});
    defer comp.deinit();
    comp.activate();
    defer comp.deactivate();

    const block = @import("mlir").Block.init(&.{}, &.{});
    const scope = comp.pushBlock(block);
    defer scope.pop();

    inline for (.{
        .{ .{ .a = 10, .b = 10 }, .{ .a = 20 }, .{ .a = 20, .b = 10 } },
        .{ .{ .a = 10, .b = 10 }, .{ .b = 5 }, .{ .a = 10, .b = 5 } },
        .{ .{ .a = 10, .b = 10 }, .{ .a = 20, .b = 5 }, .{ .a = 20, .b = 5 } },
    }) |testcase| {
        const x_shape, const resizing, const res_shape = testcase;
        const x = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(x_shape, .f16));
        const y = resizeBicubic(x, resizing, .{});
        try zml.testing.expectEqualShapes(Shape.init(res_shape, .f16), y.shape());
        try std.testing.expect(y.value().owner().verify());
    }
}

pub fn resizeCubic1d(image: Tensor, axis: i8, new_len: u63, opt: ResizeOpts) Tensor {
    // Extract neighboring pixels from the image.
    const dtype = opt.precision orelse if (image.dtype().class() == .integer) .f32 else image.dtype();
    const og_len = opt.original_len orelse Tensor.scalar(image.dim(axis), dtype);

    const ratio = og_len.convert(dtype).scale(stdx.math.divFloat(f32, 1, new_len));
    const scaled = Tensor.arange(.{ .end = new_len }, dtype).mul(ratio);
    const t = scaled.sub(scaled.floor());
    const pos = Tensor.stack(&.{
        Tensor.constant(dtype.one()).broad(t.shape()),
        t,
        t.mul(t),
        t.powByConst(3),
    }, .last, ._interpolated);

    std.debug.assert(pos.dim(0) == new_len);
    std.debug.assert(pos.dim(1) == 4);

    const neighbors = scaled.floor().addConstant(-1).convert(.i32).maximum(Tensor.scalar(0, .i32));

    const values = image.renameAxis(axis, ._neighbors).gatherSlices(
        Shape.init(.{ ._neighbors = 4 }, image.dtype()),
        neighbors.appendAxes(.{.coord}),
        .{ .indices_are_sorted = true },
    ).convert(dtype);

    const weights_: [4][4]f32 = .{
        .{ 0, 1, 0, 0 },
        .{ -0.5, 0, 0.5, 0 },
        .{ 1, -2.5, 2, -0.5 },
        .{ -0.5, 1.5, -1.5, 0.5 },
    };
    const weights = zml.Tensor.constantTensor(Shape.init(.{ 4, 4 }, .f32), std.mem.sliceAsBytes(&weights_)).convert(dtype).withTags(.{ ._interpolated, ._neighbors });

    // actually do the interpolation.
    // Note: ideally this matmul should be inlined with the gather, but that's currently not the case.
    // TODO: not being able to use dot here is a bit annoying.
    var res = values.dotGeneral(weights, &.{.{ values.axis(._neighbors), weights.axis(._neighbors) }}, &.{});
    res = pos.dotGeneral(res, &.{.{ pos.axis(._interpolated), res.axis(._interpolated) }}, &.{.{ 0, 0 }});

    // the current axis is outputted in first position because it's a batching dim, put it back in place.
    if (axis != 0) {
        res = res.swapAxes(0, axis);
    }

    // verify the shape
    const res_shape = image.shape().set(axis, new_len);
    // log.debug("resizeCubic1d: ({}, {}, {}, {}) -> {}", .{ image, axis, new_len, opt, res });
    std.debug.assert(std.mem.eql(i64, res_shape.dims(), res.dims()));
    return res.convert(image.dtype()).withTags(image.shape());
}

/// Return causal attention masks for the given shape.
/// The last dimensions are
pub fn causalAttnMask(
    attn_shape_: anytype,
    dtype: DataType,
    attn_window_len: ?u32,
) Tensor {
    const attn_shape = Shape.init(attn_shape_, dtype);
    stdx.debug.assert(attn_shape.rank() == 2, "causalAttnMask({f}) shape need to be exactly 2 axes", .{attn_shape});
    const qlen = attn_shape.dim(-2);
    const q_idx = Tensor.iota(attn_shape, -2);
    const klen = attn_shape.dim(-1);
    const k_idx = Tensor.iota(attn_shape, -1);

    // all elements > main diagonal must be 0
    // (q_idx - window_len < k_idx <= q_idx)
    var mask = k_idx.cmp(.LE, q_idx);
    if (attn_window_len) |window_len| {
        if (qlen >= window_len or klen >= window_len) {
            const window_mask = q_idx.cmp(.LT, k_idx.addConstant(window_len));
            mask = mask.logical(.AND, window_mask);
        }
    }

    if (dtype.isFloat()) {
        mask = Tensor.select(mask, .scalar(0, dtype), .scalar(-std.math.inf(f32), dtype));
    } else {
        mask = mask.convert(dtype);
    }

    return mask;
}

pub const SdpaOpts = struct {
    attn_mask: ?Tensor = null,
    scale: ?Tensor = null,
    softmax_bias: ?Tensor = null,
};

/// Scaled dot product attention.
///
/// **Shapes**:
///   - q, result: .{ .h, .q, .hd }
///   - k, v:      .{ .h, .k, .hd }
///
/// Where:
///   - .h is the number of head
///   - .q is the number of queries
///   - .k is the number of keys
///   - .hd is the head dimension
///
/// .h is allowed to differ from queries and keys as long as the key heads
/// can be repeated to match query heads.
pub fn sdpa(q_: Tensor, k_: Tensor, v_: Tensor, opts: SdpaOpts) Tensor {
    var q, var k, var v = .{ q_, k_, v_ };

    const err_template = "sdpa(q: {f}, k: {f}, v: {f}, attn: {?f}) is invalid ! ";
    const err_args = .{ q, k, v, opts.attn_mask };
    stdx.debug.assert(q.shape().hasTags(.{ .h, .q, .hd }), err_template ++ "q is missing tags {{.h, .q, .hd}}", err_args);
    stdx.debug.assert(k.shape().hasTags(.{ .h, .k, .hd }), err_template ++ "k is missing tags {{.h, .k, .hd}}", err_args);
    stdx.debug.assert(v.shape().hasTags(.{ .h, .k, .hd }), err_template ++ "v is missing tags {{.h, .k, .hd}}", err_args);

    // Handle different numbers of head by splitting q heads.
    // This is a bit error prone in the sense that it depends of the layout of q heads.
    // This is the Llama convention though.
    q = q.splitAxis(.h, .{ .h = k.dim(.h), .hq = .auto });
    const attn_mask = if (opts.attn_mask) |m| m else null;

    const dims = collectDims(.{ .h, .q, .k, .hd }, &.{ q, k, v, attn_mask }, .strict) catch {
        stdx.debug.panic(err_template ++ "Inputs have incompatible shapes.", err_args);
    };
    const sqrtHeadDim: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(dims.hd)));
    const head_scaling = if (opts.scale) |s| s else Tensor.scalar(sqrtHeadDim, k.dtype());
    k = k.mul(head_scaling.convert(k.dtype()));

    var attn_weights = q.dot(k, .hd);
    if (attn_mask) |mask| attn_weights = attn_weights.add(mask.broad(attn_weights.shape()));
    attn_weights = attn_weights.convert(.f32);
    attn_weights = if (opts.softmax_bias) |softmax_bias| attn: {
        // The split is needed because we also split q ourselves.
        // TODO: consider letting the user do that.
        const bias = softmax_bias.splitAxis(.h, .{ .h = k.dim(.h), .hq = .auto });
        break :attn attn_weights.convert(.f32).softmaxBiased(.k, bias).convert(q.dtype());
    } else attn_weights.convert(.f32).softmax(.k).convert(q.dtype());

    var attn = attn_weights.dot(v, .k);
    return attn.transpose(q.shape()).merge(.{ .h = .{ .h, .hq } });
}

pub const GatedDeltaNet = struct {
    /// Query tensor .{ .s, .h, .k }.
    queries: Tensor,
    /// Key tensor .{ .s, .h, .k }.
    keys: Tensor,
    /// Value tensor .{ .s, .h, .v }.
    values: Tensor,
    /// Forget gate .{ .s, .h }.
    alphas: Tensor,
    /// Delta gate .{ .s, .h }.
    betas: Tensor,
    /// Number of sequence positions to process, clamped to the input length.
    active_length: Tensor,

    pub const State = struct {
        /// Per-head recurrent state with shape .{ .h, .v, .k }.
        s: Tensor,
        /// Sequence of outputs with shape .{ .s, .h, .v }.
        outputs: Tensor,

        /// Current step, scalar
        step: Tensor,
    };

    pub const Input = struct {
        s: Tensor,
    };

    pub const Output = struct {
        /// Per-head recurrent state with shape .{ .h, .v, .k }.
        state: Input,
        /// Sequence of outputs with shape .{ .s, .h, .v }.
        outputs: Tensor,
    };

    pub fn cond(gdn: GatedDeltaNet, state: State) Tensor {
        const active_length = gdn.active_length
            .convert(.i32)
            .maximum(.scalar(0, .i32))
            .minimum(.scalar(gdn.queries.dim(.s), .i32));
        return state.step.cmp(.LT, active_length);
    }

    /// Single-step recurrent update for Gated Delta Net.
    pub fn body(gdn: GatedDeltaNet, state: State) State {
        // q, k: .{ .h, .k }
        const q = sliceStep(gdn.queries, state.step);
        const k = sliceStep(gdn.keys, state.step);
        //  v: .{ .h, .v }
        const v = sliceStep(gdn.values, state.step);
        // alpha, beta: .{ .h }
        const alpha = sliceStep(gdn.alphas, state.step);
        const beta = sliceStep(gdn.betas, state.step);

        const hvk = state.s.shape();
        const hv = hvk.drop(.k);

        const v_hat = state.s.dot(k, .k).mul(alpha.broad(hv));
        const delta = v.sub(v_hat).mul(beta.broad(hv));
        const delta_k = delta.broad(hvk).mul(k.broad(hvk));
        const s_new = state.s.mul(alpha.broad(hvk)).add(delta_k);
        const y = s_new.dot(q, .k);

        return .{
            .s = s_new,
            .outputs = state.outputs.dynamicUpdateSlice(.{ .s = state.step }, y),
            .step = state.step.addConstant(1),
        };
    }

    fn sliceStep(input: Tensor, step_: Tensor) Tensor {
        return input.slice(.s, .dynSingle(step_));
    }

    fn validateInitialState(gdn: GatedDeltaNet, state: State) void {
        const err_template = "GatedDeltaNet.step(state: {f}, q: {f}, k: {f}, v: {f}, alpha: {f}, beta: {f}) is invalid ! ";
        const err_args = .{ state.s, gdn.queries, gdn.keys, gdn.values, gdn.alphas, gdn.betas };

        stdx.debug.assert(state.s.shape().hasTags(.{ .h, .v, .k }), err_template ++ "state.s is missing tags {{.h, .v, .k}}", err_args);
        stdx.debug.assert(gdn.queries.shape().hasTags(.{ .s, .h, .k }), err_template ++ "q is missing tags {{.h, .k}}", err_args);
        stdx.debug.assert(gdn.keys.shape().hasTags(.{ .s, .h, .k }), err_template ++ "k is missing tags {{.h, .k}}", err_args);
        stdx.debug.assert(gdn.values.shape().hasTags(.{ .s, .h, .v }), err_template ++ "v is missing tags {{.h, .v}}", err_args);
        stdx.debug.assert(gdn.alphas.shape().hasTags(.{ .s, .h }), err_template ++ "alphas is missing tag {{.h}}", err_args);
        stdx.debug.assert(gdn.betas.shape().hasTags(.{ .s, .h }), err_template ++ "betas is missing tag {{.h}}", err_args);
        stdx.debug.assert(gdn.active_length.rank() == 0 and gdn.active_length.dtype().isInteger(), err_template ++ "active_length must be an integer scalar", err_args);

        _ = collectDims(.{.h}, &.{ state.s, gdn.queries, gdn.keys, gdn.values, gdn.alphas, gdn.betas }, .strict) catch {
            stdx.debug.panic(err_template ++ "head dimensions are inconsistent.", err_args);
        };
        _ = collectDims(.{.k}, &.{ state.s, gdn.queries, gdn.keys }, .strict) catch {
            stdx.debug.panic(err_template ++ "key dimensions are inconsistent.", err_args);
        };
        _ = collectDims(.{.v}, &.{ state.s, gdn.values }, .strict) catch {
            stdx.debug.panic(err_template ++ "value dimensions are inconsistent.", err_args);
        };
    }

    /// Processes a sequence with Gated Delta Net recurrence using `stablehlo.while`.
    ///
    /// Shapes:
    /// - `queries`, `keys`: .{ .s, .h, .k }
    /// - `values`, `outputs`: .{ .s, .h, .v }
    /// - `alphas`, `betas`: .{ .s, .h }
    /// - `initial_state.s`: .{ .h, .v, .k }
    /// - `active_length`: integer scalar
    pub fn forward(
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        alphas: Tensor,
        betas: Tensor,
        initial_state: Input,
        active_length: Tensor,
    ) Output {
        const gdn: GatedDeltaNet = .{
            .queries = queries,
            .keys = keys,
            .values = values,
            .alphas = alphas,
            .betas = betas,
            .active_length = active_length,
        };
        const state: GatedDeltaNet.State = .{
            .step = .scalar(0, .i32),
            .s = initial_state.s,
            .outputs = .zeroes(values.shape()),
        };
        validateInitialState(gdn, state);

        const final_state = if (queries.dim(.s) == 1) blk: {
            // avoids a `stablehlo.while`, which costs a host sync per call on GPU.
            const next = gdn.body(state);
            const run = gdn.cond(state);
            break :blk GatedDeltaNet.State{
                .s = run.broad(state.s.shape()).select(next.s, state.s),
                .outputs = run.broad(state.outputs.shape()).select(next.outputs, state.outputs),
                .step = run.select(next.step, state.step),
            };
        } else ops.@"while"(GatedDeltaNet, gdn, state);

        return .{
            .outputs = final_state.outputs,
            .state = .{ .s = final_state.s },
        };
    }
};

test "gated delta net" {
    const platform = zml.testing.env();

    const queries: zml.Tensor = .init(.{ .s = 2, .h = 2, .k = 2 }, .f32);
    const keys: zml.Tensor = .init(.{ .s = 2, .h = 2, .k = 2 }, .f32);
    const values: zml.Tensor = .init(.{ .s = 2, .h = 2, .v = 2 }, .f32);
    const alphas: zml.Tensor = .init(.{ .s = 2, .h = 2 }, .f32);
    const betas: zml.Tensor = .init(.{ .s = 2, .h = 2 }, .f32);
    const initial_s: zml.Tensor = .init(.{ .h = 2, .v = 2, .k = 2 }, .f32);
    const active_length: zml.Tensor = .init(.{}, .u32);

    var exe = try platform.compileFn(
        std.testing.allocator,
        std.testing.io,
        GatedDeltaNet.forward,
        .{ queries, keys, values, alphas, betas, .{ .s = initial_s }, active_length },
        .{},
    );
    defer exe.deinit();

    var queries_buffer: zml.Buffer = try .fromBytes(
        std.testing.io,
        platform,
        queries.shape(),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ 1.0, 0.0 }, .{ 0.0, 1.0 } },
            .{ .{ 1.0, 1.0 }, .{ 1.0, -1.0 } },
        }),
    );
    defer queries_buffer.deinit();
    var keys_buffer: zml.Buffer = try .fromBytes(
        std.testing.io,
        platform,
        keys.shape(),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ 1.0, 2.0 }, .{ 0.0, 1.0 } },
            .{ .{ 2.0, 1.0 }, .{ 1.0, 0.0 } },
        }),
    );
    defer keys_buffer.deinit();
    var values_buffer: zml.Buffer = try .fromBytes(
        std.testing.io,
        platform,
        values.shape(),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ 3.0, 1.0 }, .{ 2.0, 4.0 } },
            .{ .{ 1.0, 5.0 }, .{ 3.0, 0.0 } },
        }),
    );
    defer values_buffer.deinit();
    var alphas_buffer: zml.Buffer = try .fromBytes(
        std.testing.io,
        platform,
        alphas.shape(),
        std.mem.sliceAsBytes(&[2][2]f32{
            .{ 0.5, 0.25 },
            .{ 0.8, 0.6 },
        }),
    );
    defer alphas_buffer.deinit();
    var betas_buffer: zml.Buffer = try .fromBytes(
        std.testing.io,
        platform,
        betas.shape(),
        std.mem.sliceAsBytes(&[2][2]f32{
            .{ 1.0, 0.5 },
            .{ 0.75, 1.0 },
        }),
    );
    defer betas_buffer.deinit();
    var initial_s_buffer: zml.Buffer = try .fromBytes(
        std.testing.io,
        platform,
        initial_s.shape(),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ 1.0, 0.0 }, .{ 0.0, 1.0 } },
            .{ .{ 2.0, 1.0 }, .{ 1.0, 0.0 } },
        }),
    );
    defer initial_s_buffer.deinit();
    var oversized_length_buffer = try zml.Buffer.scalar(std.testing.io, platform, @as(u32, 3), .u32);
    defer oversized_length_buffer.deinit();

    var result: zml.Bufferized(GatedDeltaNet.Output) = undefined;
    var runner = try exe.runner(std.testing.allocator);
    defer runner.deinit(std.testing.allocator);
    runner.run(
        std.testing.io,
        .{ queries_buffer, keys_buffer, values_buffer, alphas_buffer, betas_buffer, .{ .s = initial_s_buffer }, oversized_length_buffer },
        .{&result},
        .{ .wait = true },
    );
    defer result.outputs.deinit();
    defer result.state.s.deinit();

    const expected_outputs: zml.Slice = .init(
        zml.Shape.init(.{ 2, 2, 2 }, .f32),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ 3.0, 0.0 }, .{ 1.125, 2.0 } },
            .{ .{ -11.15, 10.75 }, .{ 2.325, -1.2 } },
        }),
    );
    const expected_final_s: zml.Slice = .init(
        zml.Shape.init(.{ 2, 2, 2 }, .f32),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ -9.3, -1.85 }, .{ 6.9, 3.85 } },
            .{ .{ 3.0, 0.675 }, .{ 0.0, 1.2 } },
        }),
    );

    try zml.testing.expectClose(std.testing.io, expected_outputs, result.outputs, .{
        .absolute_tolerance = 1e-4,
        .relative_tolerance = 1e-4,
    });
    try zml.testing.expectClose(std.testing.io, expected_final_s, result.state.s, .{
        .absolute_tolerance = 1e-4,
        .relative_tolerance = 1e-4,
    });

    var prefix_length_buffer = try zml.Buffer.scalar(std.testing.io, platform, @as(u32, 1), .u32);
    defer prefix_length_buffer.deinit();
    var prefix_result: zml.Bufferized(GatedDeltaNet.Output) = undefined;
    runner.run(
        std.testing.io,
        .{ queries_buffer, keys_buffer, values_buffer, alphas_buffer, betas_buffer, .{ .s = initial_s_buffer }, prefix_length_buffer },
        .{&prefix_result},
        .{ .wait = true },
    );
    defer prefix_result.outputs.deinit();
    defer prefix_result.state.s.deinit();

    const expected_prefix_outputs: zml.Slice = .init(
        zml.Shape.init(.{ 2, 2, 2 }, .f32),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ 3.0, 0.0 }, .{ 1.125, 2.0 } },
            .{ .{ 0.0, 0.0 }, .{ 0.0, 0.0 } },
        }),
    );
    const expected_prefix_final_s: zml.Slice = .init(
        zml.Shape.init(.{ 2, 2, 2 }, .f32),
        std.mem.sliceAsBytes(&[2][2][2]f32{
            .{ .{ 3.0, 5.0 }, .{ 0.0, 0.5 } },
            .{ .{ 0.5, 1.125 }, .{ 0.25, 2.0 } },
        }),
    );
    try zml.testing.expectClose(std.testing.io, expected_prefix_outputs, prefix_result.outputs, .{
        .absolute_tolerance = 1e-4,
        .relative_tolerance = 1e-4,
    });
    try zml.testing.expectClose(std.testing.io, expected_prefix_final_s, prefix_result.state.s, .{
        .absolute_tolerance = 1e-4,
        .relative_tolerance = 1e-4,
    });
}

/// Options controlling generation. The default values correspond to greedy decoding.
pub const SamplingStrategy = struct {
    topk: u32 = 1,
    temperature: f32 = 1.0,
};

/// Given the output of the last layer of a LM with a `.voc` axis,
/// Compute indices for the next tokens, following the given sampling strategy.
/// Returns an integer tensor with a shape similar to the input, but without the .voc axis.
pub fn sampleTokens(activations: Tensor, opts: SamplingStrategy, rng: Tensor.Rng) struct { Tensor, Tensor.Rng } {
    if (opts.topk <= 1) {
        const next_tokens = activations.argMax(.voc).indices.squeeze(.voc);
        return .{ next_tokens, rng };
    }

    const topk = activations.topK(.{ .topk = .voc }, opts.topk, .{});
    // After the topk, we don't have .voc values, anymore, only .topk.
    var x = topk.values;
    if (opts.temperature != 1.0) {
        x = x.scale(1 / opts.temperature);
    }

    // Gumbel reparametrization trick:
    // Adding gumbel noise and taking the argmax is equivalent
    // to sampling from the categorical distribution produced by the softmax.
    // https://en.wikipedia.org/wiki/Gumbel_distribution#Gumbel_reparametrization_tricks
    const next_rng, const gumbel_noise = rng.gumbel(x.shape());
    x = x.add(gumbel_noise);
    const topk_idx = x.argMax(.topk).indices;

    // topk_idx is indices into topk.values ! so in the range [0, topk]
    // Convert for the original indices from the full [0, voc] range.
    const next_tokens = topk.indices.gather(.{ .topk = topk_idx.squeeze(.topk) }, .{});
    // log.debug("sampleTokens({}) -> {} -> {} -> {}", .{ activations, topk.indices, topk_idx, next_tokens });
    return .{ next_tokens, next_rng };
}

test sampleTokens {
    const platform = zml.testing.env();

    const rng: zml.Tensor.Rng = .init();
    const activations: zml.Tensor = .init(.{ .voc = 4 }, .f32);

    var exe = try platform.compileFn(std.testing.allocator, std.testing.io, sampleTokens, .{ activations, .{ .topk = 4, .temperature = 2.0 }, rng }, .{});
    defer exe.deinit();

    var rng_buffer = try rng.initBuffer(std.testing.io, platform, 0xdeadbeef);
    defer rng_buffer._state.deinit();

    const inf = std.math.inf(f32);

    inline for (.{
        .{ [_]f32{ inf, 3.0, 2.0, 1.0 }, 0 },
        .{ [_]f32{ -inf, 3.0, -inf, -inf }, 1 },
        .{ [_]f32{ 3.0, 2, inf, inf }, 2 },
    }) |logits_expected| {
        const logits, const expected: i32 = logits_expected;

        var activations_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, activations.shape(), std.mem.sliceAsBytes(&logits));
        defer activations_buffer.deinit();

        var sampled: zml.Buffer = undefined;
        var runner = try exe.runner(std.testing.allocator);
        defer runner.deinit(std.testing.allocator);
        runner.run(std.testing.io, .{ activations_buffer, rng_buffer }, .{ &sampled, &rng_buffer }, .{ .wait = true });
        defer sampled.deinit();

        try zml.testing.expectEqual(expected, try sampled.getValue(i32, std.testing.io));
    }
}

pub const DynamicSamplingStrategy = struct {
    max_top_k: u32,
    top_k: Tensor,
    temperature: Tensor,
    top_p: Tensor,
    min_p: Tensor,

    pub const Opts = struct {
        top_k: u32,
        temperature: f32 = 1.0,
        top_p: f32 = 1.0,
        min_p: f32 = 0.0,
    };

    pub fn init(dtype: DataType, max_top_k: u32) DynamicSamplingStrategy {
        const scalar_float_shape = Shape.init(.{}, dtype);
        const scalar_i32_shape = Shape.init(.{}, .i32);
        return .{
            .max_top_k = max_top_k,
            .top_k = .fromShape(scalar_i32_shape),
            .temperature = .fromShape(scalar_float_shape),
            .top_p = .fromShape(scalar_float_shape),
            .min_p = .fromShape(scalar_float_shape),
        };
    }

    pub fn makeBuffers(
        io: std.Io,
        platform: *const zml.Platform,
        dtype: zml.DataType,
        opts: Opts,
    ) !zml.Bufferized(DynamicSamplingStrategy) {
        return .{
            .top_k = try zml.Buffer.scalar(io, platform, opts.top_k, .i32),
            .temperature = try zml.Buffer.scalar(io, platform, opts.temperature, dtype),
            .top_p = try zml.Buffer.scalar(io, platform, opts.top_p, dtype),
            .min_p = try zml.Buffer.scalar(io, platform, opts.min_p, dtype),
        };
    }

    pub fn deinitBuffers(self: *zml.Bufferized(DynamicSamplingStrategy)) void {
        self.top_k.deinit();
        self.temperature.deinit();
        self.top_p.deinit();
        self.min_p.deinit();
    }
};

/// Given the output of the last layer of a LM with a `.voc` axis,
/// Compute indices for the next tokens, following the given sampling strategy.
/// The dynamic sampling strategy is more expressive but top_p requires computing the softmax.
///
/// Options are:
///
/// * top_k: only sample among the k top scoring tokens,
/// * max_top_k: limit a compilation time what is the max possible runtime value for top_k, saving memory and compute by not having to fully sort the tokens.
/// * top_p: only sample among top scoring tokens whose probabilities sum up to top_p
/// * min_p: drop tokens whose probabilities are lower than a ratio of the most likely token
pub fn sampleTokensDynamic(logits: Tensor, opts: DynamicSamplingStrategy, rng: Tensor.Rng) struct { Tensor, Tensor.Rng } {
    var x, const topk_indices = fixupLogits(logits, opts);

    // the rest is similar to sampleTokens
    const next_rng, const gumbel_noise = rng.gumbel(x.shape());
    x = x.add(gumbel_noise);

    const topk_idx = x.argMax(.topk).indices;
    const next_tokens = topk_indices.gather(.{ .voc = topk_idx.squeeze(.topk) }, .{});
    return .{ next_tokens, next_rng };
}

fn fixupLogits(logits: Tensor, opts: DynamicSamplingStrategy) [2]Tensor {
    const min_inf = Tensor.constant(logits.dtype().minValue());

    // First reduce the vocab size to a reasonable sub set of candidate.
    const full_topk = if (opts.max_top_k > 0)
        logits.topK(.{ .voc = .voc }, opts.max_top_k, .{ .descending = true })
    else
        logits.sort(.voc, .{ .descending = true });

    // After the topk, we don't have .voc indices, anymore, only topk.
    var x = full_topk.values.rename(.{ .voc = .topk });
    // mask values above the dynamic top_k
    const top_k = opts.top_k.broad(x.shape());
    x = Tensor.iota(x.shape(), .topk).cmp(.GE, top_k).select(min_inf, x);
    const temperature = opts.temperature.convert(x.dtype()).broad(x.shape());
    x = x.div(temperature);

    // if there are high values in x, softmax can overflow and will create nans in full probs
    // this propagate to probs_sum and probs_max.
    const probs = x.softmax(.topk);
    const probs_sum = probs.cumulativeSum(.topk);
    const probs_max = probs.slice(.topk, .{ .start = 0, .end = 1 });

    const top_p = opts.top_p.convert(x.dtype()).broad(x.shape());
    const min_p = opts.min_p.convert(x.dtype()).broad(probs_max.shape()).mul(probs_max).broad(x.shape());

    // * if first candidate has very high prob, then probs_sum is always greater than top_p and candidate is full false
    // * if first candidate score is even bigger, the probs become Nan because of the softmax,
    // then cmp is is full false, and candidate is full false too.
    const candidate = probs_sum.cmp(.LE, top_p).logical(.AND, probs.cmp(.GE, min_p));
    // * so we explicitly always accept first candidate.
    const first_token = Tensor.iota(x.shape(), .topk).cmp(.EQ, Tensor.scalar(0, .i32));
    x = candidate.logical(.OR, first_token).select(x, min_inf);

    return .{ x, full_topk.indices };
}

test sampleTokensDynamic {
    const platform = zml.testing.env();

    const ___ = -std.math.inf(f32);
    const logits_data = [_]f32{ @log(2.0), @log(1.0), @log(4.0), @log(3.0) };
    const top_k_indices = [_]i32{ 2, 3, 0, 1 };

    const logits: zml.Tensor = .init(.{ .voc = logits_data.len }, .f32);
    const dynamic_sampling_strategy = DynamicSamplingStrategy.init(.f32, 0);

    var exe = try platform.compileFn(std.testing.allocator, std.testing.io, fixupLogits, .{ logits, dynamic_sampling_strategy }, .{});
    defer exe.deinit();

    var logits_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, logits.shape(), std.mem.sliceAsBytes(&logits_data));
    defer logits_buffer.deinit();

    const Args = struct { DynamicSamplingStrategy.Opts, [4]f32 };
    inline for ([_]Args{
        // top_k == logits.len -> just sort the input
        .{ .{ .top_k = 4 }, [_]f32{ @log(4.0), @log(3.0), @log(2.0), @log(1.0) } },
        .{ .{ .top_k = 2 }, [_]f32{ @log(4.0), @log(3.0), ___, ___ } },
        .{ .{ .top_k = 2, .temperature = 0.1 }, [_]f32{ @log(4.0) / 0.1, @log(3.0) / 0.1, ___, ___ } },
        // top_k == logits.len and small top_p  -> make sure at least one is returned
        .{ .{ .top_k = 4, .top_p = 0.1 }, [_]f32{ @log(4.0), ___, ___, ___ } },
        .{ .{ .top_k = 4, .top_p = 0.701 }, [_]f32{ @log(4.0), @log(3.0), ___, ___ } },
        .{ .{ .top_k = 4, .top_p = 0.901 }, [_]f32{ @log(4.0), @log(3.0), @log(2.0), ___ } },
        // Here top_p is computed on the top 3 items, so 0.701 isn't enougth anymore to allow @log(3.0)
        .{ .{ .top_k = 3, .top_p = 0.701 }, [_]f32{ @log(4.0), ___, ___, ___ } },
        // Here top_p allows the first 3 results, but min_p only accepts the first two.
        .{ .{ .top_k = 4, .top_p = 0.901, .min_p = 0.6 }, [_]f32{ @log(4.0), @log(3.0), ___, ___ } },
    }) |args_expected| {
        const args, const expected = args_expected;
        var dynamic_sampling_strategy_buffers = try DynamicSamplingStrategy.makeBuffers(std.testing.io, platform, .f32, args);
        defer DynamicSamplingStrategy.deinitBuffers(&dynamic_sampling_strategy_buffers);
        var new_logits: zml.Buffer = undefined;
        var indices: zml.Buffer = undefined;
        var runner = try exe.runner(std.testing.allocator);
        defer runner.deinit(std.testing.allocator);
        runner.run(std.testing.io, .{ logits_buffer, dynamic_sampling_strategy_buffers }, .{ &new_logits, &indices }, .{ .wait = true });
        defer new_logits.deinit();
        defer indices.deinit();
        try std.testing.expectEqual(top_k_indices, try indices.getValue(@TypeOf(top_k_indices), std.testing.io));
        try zml.testing.expectEqual(expected, try new_logits.getValue(@TypeOf(expected), std.testing.io));
    }

    {
        // Similar but use bf16, and uses infinity to trigger nans after the softmax.
        const bf16 = zml.floats.BFloat16;

        const logits_bf16: zml.Tensor = .init(.{ .voc = logits_data.len }, .bf16);
        const dynamic_sampling_strategy_bf16 = DynamicSamplingStrategy.init(.bf16, 0);
        var exe_bf16 = try platform.compileFn(std.testing.allocator, std.testing.io, fixupLogits, .{ logits_bf16, dynamic_sampling_strategy_bf16 }, .{});
        defer exe_bf16.deinit();

        const boost = bf16.inf;
        const nerf = bf16.minus_inf;

        var logits_bf16_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, logits_bf16.shape(), std.mem.sliceAsBytes(&[4]bf16{ boost, boost, bf16.fromF32(2), nerf }));
        defer logits_bf16_buffer.deinit();
        var dynamic_sampling_strategy_bf16_buffers = try DynamicSamplingStrategy.makeBuffers(std.testing.io, platform, .bf16, .{ .top_k = 4, .top_p = 0.9, .min_p = 0.1 });
        defer DynamicSamplingStrategy.deinitBuffers(&dynamic_sampling_strategy_bf16_buffers);

        var new_logits: zml.Buffer = undefined;
        var indices: zml.Buffer = undefined;
        var runner = try exe_bf16.runner(std.testing.allocator);
        defer runner.deinit(std.testing.allocator);
        runner.run(std.testing.io, .{ logits_bf16_buffer, dynamic_sampling_strategy_bf16_buffers }, .{ &new_logits, &indices }, .{ .wait = true });
        defer new_logits.deinit();
        defer indices.deinit();

        try std.testing.expectEqual([_]i32{ 0, 1, 2, 3 }, try indices.getValue([4]i32, std.testing.io));
        try zml.testing.expectEqual([_]bf16{ boost, nerf, nerf, nerf }, try new_logits.getValue([4]bf16, std.testing.io));
    }
}

const ShapeError = error{ DimMismatch, NotFound };
const NOT_SET: i64 = -2;
const DIM_MISMATCH: i64 = -1;

/// Collect the given dimensions inside a struct containing tagged tensors.
pub fn collectDims(
    comptime dims: anytype,
    v: anytype,
    comptime mode: enum { strict, allow_extra_dims, ignore_errors },
) ShapeError!ShapeStruct(dims) {
    const LocalContext = struct {
        res: ShapeStruct(dims),
        mode: @TypeOf(mode),
    };

    var context = LocalContext{
        .res = undefined,
        .mode = mode,
    };
    @memset(std.mem.bytesAsSlice(i64, std.mem.asBytes(&context.res)), NOT_SET);

    meta.visit((struct {
        fn cb(ctx: *LocalContext, shape: *const Shape) void {
            inline for (dims) |a| {
                if (shape.hasTag(a)) |axis| {
                    const dim = shape.dim(axis);

                    const expected_dim = &@field(ctx.res, @tagName(a));
                    if (expected_dim.* == NOT_SET) {
                        expected_dim.* = dim;
                    } else if (expected_dim.* == DIM_MISMATCH) {
                        // this axis has already been reported as invalid.
                    } else if (dim != expected_dim.*) {
                        if (mode != .ignore_errors) {
                            log.warn("Dim mismatch ! Axis {0s}={1d} but received a new tensor where {0s}={2d}", .{ @tagName(a), expected_dim.*, dim });
                        }
                        expected_dim.* = DIM_MISMATCH;
                    }
                }
            }
        }
    }).cb, &context, v);

    if (context.mode != .ignore_errors) {
        inline for (shapeToDims(context.res), dims) |dim, dim_tag| {
            if (dim == NOT_SET) {
                log.warn("Axis not found: {s}", .{@tagName(dim_tag)});
                return error.NotFound;
            }
            if (dim == DIM_MISMATCH) return error.DimMismatch;
        }
    }
    return context.res;
}

fn shapeToDims(shape: anytype) [std.meta.fieldNames(@TypeOf(shape)).len]i64 {
    const field_names = comptime std.meta.fieldNames(@TypeOf(shape));
    var result: [field_names.len]i64 = undefined;
    inline for (field_names, 0..) |field_name, i| {
        result[i] = @field(shape, field_name);
    }
    return result;
}

test collectDims {
    const Model = struct {
        x: Shape,
        y: Shape,
        bias: Shape,
    };

    {
        var model: Model = .{
            .x = Shape.init(.{ 2, 5 }, .f32).withTags(.{ .b, .d }),
            .y = Shape.init(.{ 2, 5 }, .f32).withTags(.{ .b, .d }),
            .bias = Shape.init(.{5}, .f32).withTags(.{.d}),
        };
        try zml.testing.expectEqual(collectDims(.{ .b, .d }, &model, .strict), .{ .b = 2, .d = 5 });
    }
    {
        var model: Model = .{
            .x = Shape.init(.{ 2, 5 }, .f32).withTags(.{ .b, .d }),
            .y = Shape.init(.{ 3, 5 }, .f32).withTags(.{ .b, .d }),
            .bias = Shape.init(.{5}, .f32).withTags(.{.d}),
        };
        try std.testing.expectEqual(
            collectDims(.{ .b, .d }, &model, .strict),
            error.DimMismatch,
        );
        try zml.testing.expectEqual(collectDims(.{ .b, .d }, &model, .ignore_errors), .{ .b = DIM_MISMATCH, .d = 5 });
    }
    {
        var model: Model = .{
            .x = Shape.init(.{ 2, 5 }, .f32).withTags(.{ .b, .d }),
            .y = Shape.init(.{ 2, 5 }, .f32).withTags(.{ .b, .d }),
            .bias = Shape.init(.{5}, .f32).withTags(.{.d}),
        };
        try std.testing.expectEqual(collectDims(.{ .b, .d, .c }, &model, .strict), error.NotFound);
        try zml.testing.expectEqual(collectDims(.{ .b, .d, .c }, &model, .ignore_errors), .{ .b = 2, .d = 5, .c = NOT_SET });
    }
    {
        var model: Model = .{
            .x = Shape.init(.{ 2, 5 }, .f32).withTags(.{ .b, .d }),
            .y = Shape.init(.{ 2, 5 }, .f32).withTags(.{ .b, .d }),
            .bias = Shape.init(.{7}, .f32).withTags(.{.d}),
        };
        try std.testing.expectEqual(collectDims(.{ .b, .d }, &model, .strict), error.DimMismatch);
        try zml.testing.expectEqual(collectDims(.{ .b, .d }, &model, .ignore_errors), .{ .b = 2, .d = DIM_MISMATCH });
    }
}

fn ShapeStruct(comptime dims: anytype) type {
    const rank = dims.len;
    @setEvalBranchQuota(rank + 5);
    var struct_field_names: [rank][]const u8 = undefined;
    var struct_field_types: [rank]type = undefined;
    var struct_field_attrs: [rank]std.builtin.Type.Struct.FieldAttributes = undefined;
    const default: i64 = NOT_SET;
    for (&struct_field_names, &struct_field_types, &struct_field_attrs, dims) |*field_name, *field_type, *field_attr, axis| {
        field_name.* = @tagName(axis);
        field_type.* = i64;
        field_attr.* = .{
            .@"align" = @alignOf(i64),
            .default_value_ptr = &default,
        };
    }

    return @Struct(.@"extern", null, &struct_field_names, &struct_field_types, &struct_field_attrs);
}

/// Smooth approximation of ReLU function: log(1 + exp(x))
/// For numerical stability, falls back to the linear function when `x > opts.threshold`.
pub fn softplus(
    x: Tensor,
    opts: struct { threshold: f32 = 20.0 },
) zml.Tensor {
    // Compute log1p(z) as z * log(u) / (u - 1), where u = 1 + z.
    // Using log(1 + exp(x)) directly loses precision for x < ~-16.6, causing strongly negative logits to produce zero scores.
    const z = x.exp();
    const u = z.addConstant(1);
    const log1p = u.cmp(.EQ, .scalar(1, x.dtype())).select(z, z.mul(u.log()).div(u.subConstant(1)));
    return x.cmp(.GT, .scalar(opts.threshold, x.dtype())).select(x, log1p);
}

test "softplus" {
    const inputs = [_]f32{ -20.0, -1.0, 0.0, 1.0, 2.0, 2.1, 3.0 };
    const expected = [_]f32{ 2.0611537e-9, 0.3132617, 0.6931472, 1.3132616, 2.126928, 2.1, 3.0 };

    const platform = zml.testing.env();
    const input: Tensor = .init(.{ .x = inputs.len }, .f32);
    const Local = struct {
        fn call(x: Tensor, dtype: DataType) Tensor {
            return softplus(x.convert(dtype), .{ .threshold = 2.0 }).convert(x.dtype());
        }
    };

    var input_buffer: zml.Buffer = try .fromBytes(
        std.testing.io,
        platform,
        input.shape(),
        std.mem.sliceAsBytes(&inputs),
    );
    defer input_buffer.deinit();

    for ([_]DataType{ .f32, .bf16 }) |dtype| {
        var exe = try platform.compileFn(std.testing.allocator, std.testing.io, Local.call, .{ input, dtype }, .{});
        defer exe.deinit();

        var result = try exe.eval(std.testing.allocator, std.testing.io, .{input_buffer});
        defer result.deinit();

        try zml.testing.expectClose(
            std.testing.io,
            Slice.init(input.shape(), std.mem.sliceAsBytes(&expected)),
            result,
            .{},
        );
    }
}

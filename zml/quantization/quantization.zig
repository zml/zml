//! Quantization metadata and scheme classification.
const std = @import("std");

const stdx = @import("stdx");
const zml = @import("zml/core");
const DataType = zml.DataType;
const platform_mod = zml.platform;
const Platform = platform_mod.Platform;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

pub const nvfp4_block_size = 16;
pub const mx_block_size = 32;

pub const Quantization = struct {
    scheme: Scheme, // decided when the checkpoint is read
    scales: Tensor,
    global_scale: ?GlobalScale = null,
    input_scale: ?GlobalScale = null,
    /// HACK: `scales` is stored in the 128x4 blocked layout of Blackwell's block-scaled mma.
    // Something cleaner will need to be done to differentiate different kinds of swizzling
    swizzled_scales: bool = false,

    /// A per-tensor scale and the polarity its producer wrote it in
    pub const GlobalScale = struct {
        value: Tensor,
        operation: Operation,

        pub const Operation = enum { multiply, divide };

        pub fn asMultiplier(self: GlobalScale) Tensor {
            const s = self.value.convert(.f32);
            const flat = if (s.shape().count() == 1) s.asScalar() else s; // essentially normalization

            return switch (self.operation) {
                .multiply => flat,
                .divide => Tensor.scalar(1.0, .f32).broad(flat.shape()).div(flat),
            };
        }
    };

    pub const Scheme = enum {
        /// f4e2m1 values (`u8`-packed or native), f8e4m3fn scale per 16 contracted values.
        /// Emitted by llm-compressor and by NVIDIA's ModelOpt.
        nvfp4,
        /// f8e4m3fn values, one e8m0 (power-of-two) scale per 32 contracted values
        mxfp8,
        /// f4e2m1 values (`u8`-packed or native), e8m0 scale per 32 contracted values.
        // GPT-OSS like
        mxfp4,
        /// f8e4m3fn values, one bf16 or f32 scale per output channel, constant along the contraction.
        /// Emitted by llm-compressor, including for the layers an NVFP4 recipe leaves in FP8.
        fp8_per_channel,
        /// f8e4m3fn, f8e4m3fnuz, or f8e8m0 values, one bf16 or f32 scale per 128x128 tile.
        /// The DeepSeek-style FP8 that model vendors publish themselves, under `weight_scale_inv`.
        fp8_block128,
        /// E4M3FN or E4M3FNUZ weights with E8M0, BF16 or F32 scales per 32x32 tile.
        fp8_block32,
        /// f8e4m3fn values, one scale for the whole tensor. Spelled `[1, 1]` rather than as a
        /// scalar: XLA's composite rewriter requires the scale to have the operand's rank.
        fp8_per_tensor,

        pub fn accepts(self: Scheme, weight: Shape, scale: Shape) bool {
            if (weight.rank() != 2) return false;

            const n = weight.dim(0);
            const k = if (isPackedFp4(self, weight.dtype())) 2 * weight.dim(1) else weight.dim(1);

            return switch (self) {
                .nvfp4 => (weight.dtype() == .u8 or weight.dtype() == .f4e2m1) and
                    scale.dtype() == .f8e4m3fn and scale.rank() == 2 and
                    scale.dim(0) == n and scale.dim(1) * nvfp4_block_size == k,
                .mxfp8 => weight.dtype() == .f8e4m3fn and isMxScale(scale) and
                    scale.dim(0) == n and scale.dim(1) * mx_block_size == k,
                .mxfp4 => (weight.dtype() == .u8 or weight.dtype() == .i8 or weight.dtype() == .f4e2m1) and
                    isMxScale(scale) and
                    scale.dim(0) == n and scale.dim(1) * mx_block_size == k,
                .fp8_per_tensor => weight.dtype() == .f8e4m3fn and scale.count() == 1,
                .fp8_per_channel => weight.dtype() == .f8e4m3fn and
                    (scale.dtype() == .bf16 or scale.dtype() == .f32) and
                    scale.count() > 1 and scale.rank() == 2 and
                    scale.dim(0) == n and scale.dim(1) == 1,
                .fp8_block32 => (weight.dtype() == .f8e4m3fn or weight.dtype() == .f8e4m3fnuz) and
                    (scale.dtype() == .f8e8m0 or ((scale.dtype() == .bf16 or scale.dtype() == .f32) and scale.count() > 1)) and
                    scale.rank() == 2 and scale.dim(0) * 32 == n and scale.dim(1) * 32 == k,
                .fp8_block128 => (weight.dtype() == .f8e4m3fn or weight.dtype() == .f8e4m3fnuz or weight.dtype() == .f8e8m0) and
                    (scale.dtype() == .bf16 or scale.dtype() == .f32) and
                    scale.count() > 1 and scale.rank() == 2 and
                    scale.dim(0) == (std.math.divCeil(i64, n, 128) catch unreachable) and
                    scale.dim(1) == (std.math.divCeil(i64, k, 128) catch unreachable),
            };
        }

        pub fn classify(weight: Shape, scale: Shape) ?Scheme {
            for (std.enums.values(Scheme)) |scheme| {
                if (scheme.accepts(weight, scale)) return scheme;
            }

            return null;
        }

        pub fn isMx(self: Scheme) bool {
            return self == .mxfp8 or self == .mxfp4;
        }
    };
};

pub const QuantizedInput = struct {
    values: Tensor,
    scales: Tensor,
    global_scale: ?Tensor,

    pub fn reuseBuffer(self: QuantizedInput, other: QuantizedInput) QuantizedInput {
        return .{
            .values = self.values.reuseBuffer(other.values),
            .scales = self.scales.reuseBuffer(other.scales),
            .global_scale = if (self.global_scale != null and other.global_scale != null) self.global_scale.?.reuseBuffer(other.global_scale.?) else self.global_scale,
        };
    }

    pub fn withPartitioning(self: QuantizedInput, mesh_: anytype, partitioning: anytype) QuantizedInput {
        return .{
            .values = self.values.withPartitioning(mesh_, partitioning),
            .scales = self.scales.withPartitioning(mesh_, partitioning),
            .global_scale = if (self.global_scale) |scale|
                if (scale.shape().count() == 1)
                    scale
                else
                    scale.withPartitioning(mesh_, partitioning)
            else
                null,
        };
    }

    pub fn replicate(self: QuantizedInput) QuantizedInput {
        return .{
            .values = self.values.replicate(),
            .scales = self.scales.replicate(),
            .global_scale = if (self.global_scale) |scale|
                if (scale.shape().count() == 1)
                    scale
                else
                    scale.replicate()
            else
                null,
        };
    }
};

pub fn quantizeInput(quantization: Quantization, input: Tensor, axis: Shape.Tag, platform: *const Platform) ?QuantizedInput {
    const global_scale: ?Tensor = if (quantization.input_scale) |scale| scale.asMultiplier() else null;

    return switch (quantization.scheme) {
        .nvfp4 => if (supportsNvfp4InputQuantization(platform)) quantizeNvfp4(input.convert(.bf16), global_scale, axis, .amax) else null,
        .fp8_block32, .fp8_block128 => blk: {
            const dtype: DataType = switch (platform.target) {
                .cuda => .f8e4m3fn,
                // RNGD contracts matching FP8 pairs in 128-wide K blocks.
                .furiosa => if (quantization.scheme == .fp8_block128) .f8e4m3fn else return null,
                .rocm => if (platform_mod.rocm.computeCapability(platform)) |capability| switch (capability.architecture()) {
                    .cdna4, .rdna4 => .f8e4m3fn,
                    .cdna3 => .f8e4m3fnuz,
                    .cdna1, .cdna2, .rdna2, .rdna3, .rdna3_5 => return null,
                } else return null,
                else => return null,
            };

            break :blk switch (quantization.scheme) {
                .fp8_block32 => quantizeBlockFp8(input, axis, 32, dtype, .f8e8m0, .ceil_pow2),
                .fp8_block128 => quantizeBlockFp8(input.convert(.bf16), axis, 128, dtype, .f32, .amax),
                else => unreachable,
            };
        },
        .mxfp8, .mxfp4, .fp8_per_channel, .fp8_per_tensor => null,
    };
}

pub fn quantizeMxfp4(x: Tensor, axis: anytype, scaling: Quantizer.Scaling) QuantizedInput {
    stdx.debug.assert(@mod(x.dim(axis), mx_block_size) == 0, "MXFP4 activation width must be divisible by {}, got {f}", .{ mx_block_size, x.shape() });

    const grouped = x.convert(.f32).splitAxis(axis, .{ .mx_ks = -1, .mx_block = mx_block_size });
    const raw_scale = grouped.abs().max(.mx_block).maximum(.scalar(6 * 0x1p-126, .f32)).scale(1.0 / 6.0);
    const scales = switch (scaling) {
        .ceil_pow2 => ceilPowerOfTwo(raw_scale),
        .floor_pow2 => floorPowerOfTwo(raw_scale),
        else => stdx.debug.panic("MXFP4 requires power-of-two scaling (.ceil_pow2 or .floor_pow2), got .{s}", .{@tagName(scaling)}),
    };

    return .{
        .values = grouped.div(scales.broad(grouped.shape()))
            .clamp(.scalar(-6, .f32), .scalar(6, .f32))
            .convert(.f4e2m1)
            .reshape(x.shape().withDtype(.f4e2m1)),
        .scales = scales.reshape(x.shape().setDim(axis, @divExact(x.dim(axis), mx_block_size)).withDtype(.f32)).convert(.f8e8m0),
        .global_scale = null,
    };
}

pub fn quantizeMxfp8(x: Tensor, axis: anytype, scaling: Quantizer.Scaling) QuantizedInput {
    const platform = zml.Compiler.current().platform;

    const dtype: ?DataType = switch (platform.target) {
        .cuda, .cpu, .tpu => .f8e4m3fn,
        .rocm => if (platform_mod.rocm.computeCapability(platform)) |capability| switch (capability.architecture()) {
            .cdna4, .rdna4 => .f8e4m3fn,
            .cdna3 => .f8e4m3fnuz,
            .cdna1, .cdna2, .rdna2, .rdna3, .rdna3_5 => null,
        } else null,
        else => null,
    };

    if (dtype == null) std.debug.panic("MXFP8 is not supported on {}", .{platform.target});
    return quantizeBlockFp8(x, axis, mx_block_size, dtype.?, .f8e8m0, scaling);
}

/// The smallest power of two at least `raw_scale`, for positive normal values.
pub fn ceilPowerOfTwo(raw_scale: Tensor) Tensor {
    const bits = raw_scale.bitCast(.u32);
    return bits.addConstant(0x7fffff).logical(.AND, .scalar(0xff800000, .u32)).bitCast(.f32);
}

/// The largest power of two at most `raw_scale`, for positive normal values.
pub fn floorPowerOfTwo(raw_scale: Tensor) Tensor {
    return raw_scale.bitCast(.u32).logical(.AND, .scalar(0xff800000, .u32)).bitCast(.f32);
}

/// E2M1 round-to-nearest, ties-to-even, in FP32 and independent of native FP4 lowering.
/// Even encoding indices win midpoint ties; magnitudes above 5 round to 6.
pub fn roundE2m1(x: Tensor) Tensor {
    const magnitude = x.abs();
    var rounded = Tensor.scalar(6, .f32).broad(x.shape());
    const thresholds = [_]f32{ 5, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25 };
    const values = [_]f32{ 4, 3, 2, 1.5, 1, 0.5, 0 };
    inline for (thresholds, values, 0..) |threshold, value, i| {
        rounded = magnitude.cmp(if (i % 2 == 0) .LE else .LT, Tensor.scalar(threshold, .f32))
            .select(Tensor.scalar(value, .f32).broad(x.shape()), rounded);
    }
    return x.cmp(.LT, Tensor.scalar(0, .f32)).select(rounded.negate(), rounded);
}

/// E4M3 round-to-nearest, ties-to-even, in FP32, for positive values in E4M3's normal range
/// [2^-6, 448]: keeps three mantissa bits.
pub fn roundE4m3Normal(x: Tensor) Tensor {
    const bits = x.bitCast(.u32);
    const odd = bits.shiftRightLogical(.scalar(20, .u32)).logical(.AND, .scalar(1, .u32));
    return bits.add(odd).addConstant(0x7ffff).logical(.AND, .scalar(0xfff00000, .u32)).bitCast(.f32);
}

/// A power of two per row that keeps the NVFP4 block scales of `rows / scale` in E4M3's normal range.
/// Dynamic activation quantization uses it in place of a calibrated input scale.
pub fn nvfp4RowScale(rows: Tensor, axis: anytype) Tensor {
    return ceilPowerOfTwo(rows.abs().max(axis).scale(1.0 / 1536.0).maximum(.scalar(std.math.floatMin(f32), .f32)));
}

/// Quantize activation blocks, preserving the input's axes.
pub fn quantizeBlockFp8(x: Tensor, axis: anytype, block_size: i64, dtype: DataType, scale_dtype: DataType, scaling: Quantizer.Scaling) QuantizedInput {
    stdx.debug.assert(block_size > 0, "block FP8 size must be positive, got {}", .{block_size});
    stdx.debug.assert(@mod(x.dim(axis), block_size) == 0, "block FP8 activation width must be divisible by {}, got {f}", .{ block_size, x.shape() });
    // Match the routed-MoE quantizer's FNUZ range.
    const fp8_max: f32 = switch (dtype) {
        .f8e4m3fn => 448.0,
        .f8e4m3fnuz => 224.0,
        else => stdx.debug.panic("expected E4M3 FP8 dtype, got {s}", .{@tagName(dtype)}),
    };
    const epsilon: f32 = switch (scale_dtype) {
        .f32 => 1e-10,
        .f8e8m0 => blk: {
            stdx.debug.assert(scaling == .ceil_pow2 or scaling == .floor_pow2, "E8M0 scale requires power-of-two scaling, got .{s}", .{@tagName(scaling)});
            break :blk 1e-4;
        },
        else => stdx.debug.panic("expected F32 or E8M0 scale dtype, got {s}", .{@tagName(scale_dtype)}),
    };
    const grouped = x.convert(.f32).splitAxis(axis, .{ .fp8_ks = -1, .fp8_block = block_size });
    // Put scale arithmetic before the reduction so it can fuse into the producer.
    const raw_scale = grouped.abs()
        .maximum(.scalar(epsilon, .f32))
        .scale(1.0 / fp8_max)
        .max(.fp8_block);
    const scales = switch (scaling) {
        .amax => raw_scale,
        .ceil_pow2 => ceilPowerOfTwo(raw_scale),
        .floor_pow2 => floorPowerOfTwo(raw_scale),
        else => stdx.debug.panic("quantizeBlockFp8 does not support .{s} scaling", .{@tagName(scaling)}),
    };
    const values = grouped.div(scales.broad(grouped.shape()))
        .clamp(.scalar(-fp8_max, .f32), .scalar(fp8_max, .f32))
        .convert(dtype)
        .reshape(x.shape().withDtype(dtype));
    return .{
        .values = values,
        .scales = scales.reshape(x.shape().setDim(axis, @divExact(x.dim(axis), block_size)).withDtype(.f32)).convert(scale_dtype),
        .global_scale = null,
    };
}

/// Quantize an entire tensor to FP8 with a single scalar scale, preserving the input's axes.
pub fn quantizePerTensorFp8(x: Tensor, dtype: DataType, scaling: Quantizer.Scaling, input_scale: ?Tensor) QuantizedInput {
    if (scaling == .static) {
        const scale = input_scale orelse @panic("static per-tensor FP8 quantize requires input_scale");
        stdx.debug.assert(scale.rank() == 0, "per-tensor FP8 input scale must be scalar", .{});
        const fp8_max: f32 = switch (dtype) {
            .f8e4m3fn => 448.0,
            .f8e4m3fnuz => 224.0,
            else => stdx.debug.panic("expected E4M3 FP8 dtype, got {s}", .{@tagName(dtype)}),
        };
        const values = x.convert(.f32).div(scale).clamp(.scalar(-fp8_max, .f32), .scalar(fp8_max, .f32)).convert(dtype);
        return .{ .values = values, .scales = scale, .global_scale = null };
    }
    const flat_x = x.flatten();
    const flat = quantizeBlockFp8(flat_x, 0, flat_x.dim(0), dtype, .f32, scaling);
    return .{
        .values = flat.values.reshape(x.shape().withDtype(dtype)),
        .scales = flat.scales.asScalar(),
        .global_scale = null,
    };
}

/// Describes the quantization configuration. The target : Scheme, the Scaling for the scales (how they are computed/retrieved)
pub const Quantizer = struct {
    /// Target format
    scheme: Quantization.Scheme,
    /// Primary scale derivation
    scale: Scaling,
    /// Second scale, optional. Defaults to null.
    outer_scale: ?Scaling = null,

    /// How a quantization scale is obtained.
    pub const Scaling = enum {
        /// Pre-calibrated scale provided by the checkpoint.
        static,
        /// Standard absmax / dtype_max mapping (FP8 f32/bf16 scales, NVFP4 E4M3 amax/6).
        amax,
        /// Smallest power of two at least the raw scale (RCEIL: MXFP8, MXFP4, FP8 block32, NVFP4 row scale).
        ceil_pow2,
        /// Largest power of two at most the raw scale (OCP MX spec FLOOR).
        floor_pow2,
        /// Whichever of amax/6 and amax/4 reconstructs each 16-value E2M1 block with lower
        /// absolute error; ties keep amax/6 (Four-Over-Six).
        four_over_six,

        pub fn isDynamic(self: Scaling) bool {
            return self != .static;
        }
    };

    /// Verify format invariants for Quantizer fields.
    /// Implementation and backend restrictions are checked where executed.
    pub fn validate(self: Quantizer) void {
        switch (self.scheme) {
            .nvfp4 => {
                const outer = self.outer_scale orelse stdx.debug.panic("NVFP4 quantizer requires an outer_scale", .{});
                stdx.debug.assert(outer != .four_over_six, "NVFP4 outer_scale does not support .four_over_six", .{});
                stdx.debug.assert(self.scale != .static, "NVFP4 block scale cannot be .static", .{});
            },
            .mxfp8, .mxfp4 => {
                stdx.debug.assert(self.outer_scale == null, "{s} quantizer does not take an outer_scale", .{@tagName(self.scheme)});
                stdx.debug.assert(self.scale == .ceil_pow2 or self.scale == .floor_pow2, "{s} E8M0 scale must be power-of-two (.ceil_pow2 or .floor_pow2), got .{s}", .{ @tagName(self.scheme), @tagName(self.scale) });
            },
            .fp8_per_tensor => {
                stdx.debug.assert(self.outer_scale == null, "fp8_per_tensor quantizer does not take an outer_scale", .{});
                stdx.debug.assert(self.scale != .four_over_six, "fp8_per_tensor does not support .four_over_six", .{});
            },
            .fp8_per_channel, .fp8_block128, .fp8_block32 => {
                stdx.debug.assert(self.outer_scale == null, "{s} quantizer does not take an outer_scale", .{@tagName(self.scheme)});
                stdx.debug.assert(self.scale != .static and self.scale != .four_over_six, "{s} scale does not support .{s}", .{ @tagName(self.scheme), @tagName(self.scale) });
            },
        }
    }

    pub fn eql(a: Quantizer, b: Quantizer) bool {
        return std.meta.eql(a, b);
    }

    /// StableHLO quantizations.
    /// Pass `input_scale` when `scale == .static` or `outer_scale == .static`.
    pub fn quantize(self: Quantizer, x: Tensor, axis: anytype, input_scale: ?Quantization.GlobalScale) QuantizedInput {
        self.validate();
        return switch (self.scheme) {
            .nvfp4 => blk: {
                break :blk switch (self.outer_scale.?) {
                    .static => quantizeNvfp4(x, if (input_scale) |s| s.asMultiplier() else null, axis, self.scale),
                    .ceil_pow2 => quantizeNvfp4Rows(x, axis, self.scale),
                    else => stdx.debug.panic("NVFP4 quantize does not support .{s} outer scaling", .{@tagName(self.outer_scale.?)}),
                };
            },
            .mxfp4 => quantizeMxfp4(x, axis, self.scale),
            .mxfp8 => quantizeMxfp8(x, axis, self.scale),
            .fp8_block32 => blk: {
                // TODO: select f8e4m3fn vs CDNA3 f8e4m3fnuz from platform.
                const scale_dtype: DataType = if (self.scale == .amax) .f32 else .f8e8m0;
                break :blk quantizeBlockFp8(x, axis, 32, .f8e4m3fn, scale_dtype, self.scale);
            },
            .fp8_block128 => blk: {
                // TODO: select f8e4m3fn vs CDNA3 f8e4m3fnuz from platform.
                break :blk quantizeBlockFp8(x, axis, 128, .f8e4m3fn, .f32, self.scale);
            },
            .fp8_per_channel => blk: {
                // TODO: select f8e4m3fn vs CDNA3 f8e4m3fnuz from platform.
                break :blk quantizeBlockFp8(x, axis, x.dim(axis), .f8e4m3fn, .f32, self.scale);
            },
            .fp8_per_tensor => blk: {
                // TODO: select f8e4m3fn vs CDNA3 f8e4m3fnuz from platform.
                break :blk quantizePerTensorFp8(x, .f8e4m3fn, self.scale, if (input_scale) |s| s.asMultiplier() else null);
            },
        };
    }
};

pub fn quantizeNvfp4(x: Tensor, input_global_scale: ?Tensor, axis: anytype, scaling: Quantizer.Scaling) QuantizedInput {
    stdx.debug.assert(scaling == .amax or scaling == .four_over_six, "quantizeNvfp4 only supports .amax or .four_over_six, got .{s}", .{@tagName(scaling)});
    const grouped = nvfp4Blocks(x, input_global_scale, axis);
    const six = nvfp4Candidate(grouped, 6);
    const values, const scales = switch (scaling) {
        .amax => .{ six.values, six.scales },
        .four_over_six => blk: {
            const four = nvfp4Candidate(grouped, 4);
            const use_four = nvfp4Error(four, grouped).cmp(.LT, nvfp4Error(six, grouped));
            break :blk .{
                use_four.broad(grouped.shape().withDtype(.bool)).select(four.values, six.values),
                use_four.select(four.scales, six.scales),
            };
        },
        else => unreachable,
    };
    return .{
        .values = values.reshape(x.shape().withDtype(.f4e2m1)),
        .scales = scales.squeeze(.blk),
        .global_scale = input_global_scale,
    };
}

/// NVFP4 quantization of activation rows over their `nvfp4RowScale`, which becomes
/// the result's global scale, with the reduced axis kept as size 1.
pub fn quantizeNvfp4Rows(rows: Tensor, axis: anytype, scaling: Quantizer.Scaling) QuantizedInput {
    return quantizeNvfp4(rows, nvfp4RowScale(rows, axis), axis, scaling);
}

/// The FP32 values an NVFP4 input along `axis` represents.
pub fn dequantizeNvfp4(input: QuantizedInput, axis: anytype) Tensor {
    const blocks = input.values.convert(.f32).splitAxis(axis, .{ .sc = -1, .blk = nvfp4_block_size });
    const values = blocks.mul(input.scales.convert(.f32).broad(blocks.shape())).reshape(input.values.shape().withDtype(.f32));
    const global = input.global_scale orelse return values;
    return values.mul(global.convert(.f32).broad(values.shape()));
}

fn nvfp4Blocks(x: Tensor, input_global_scale: ?Tensor, axis: anytype) Tensor {
    stdx.debug.assert(x.shape().hasTag(axis) != null, "quantizeNvfp4 expects x to have {any} tag, got {f}", .{ axis, x.shape() });
    stdx.debug.assert(@rem(x.dim(axis), nvfp4_block_size) == 0, "quantizeNvfp4 expects {any} to be a multiple of {}, got {f}", .{ axis, nvfp4_block_size, x.shape() });

    const scaled = if (input_global_scale) |igs|
        x.div(igs.convert(x.dtype()).broad(x.shape()))
    else
        x;
    return scaled.splitAxis(axis, .{ .sc = -1, .blk = nvfp4_block_size });
}

const Nvfp4Candidate = struct { values: Tensor, scales: Tensor, divisor: Tensor };

/// The quantized blocks whose largest magnitude maps to `value_max`.
fn nvfp4Candidate(grouped: Tensor, value_max: f32) Nvfp4Candidate {
    const scale_min_normal = 0x1p-6;
    const scale_max = DataType.f8e4m3fn.maxValue().as(f32);
    const dt = grouped.dtype();

    const amax = grouped.abs()
        .scale(1.0 / value_max)
        .clamp(.scalar(scale_min_normal, dt), .scalar(scale_max, dt))
        .max(.blk);

    // With excess precision allowed (XLA's default), XLA may drop the f32 -> f8 -> f32 round trip
    // below and divide by the unrounded scale, so the stored values would not match the stored
    // scales. The barrier keeps the E4M3 rounding; it also ends the fusion here.
    const scales = amax.convert(.f8e4m3fn).optimizationBarrier();

    const divisor = scales.convert(dt)
        .maximum(.scalar(scale_min_normal, dt))
        .broad(grouped.shape());

    return .{ .values = grouped.div(divisor).convert(.f4e2m1), .scales = scales, .divisor = divisor };
}

/// Each block's absolute reconstruction error.
fn nvfp4Error(candidate: Nvfp4Candidate, grouped: Tensor) Tensor {
    // As for the scales, the barrier keeps XLA from dropping the FP4 round trip.
    return candidate.values.optimizationBarrier().convert(grouped.dtype())
        .mul(candidate.divisor).sub(grouped).abs().sum(.blk);
}

fn supportsNvfp4InputQuantization(platform: *const Platform) bool {
    return if (platform_mod.cuda.computeCapability(platform)) |cc| cc.atLeast(.{ .major = 10, .minor = 0 }) else false;
}

fn isPackedFp4(scheme: ?Quantization.Scheme, weight_dtype: DataType) bool {
    return (scheme == .nvfp4 or scheme == .mxfp4) and (weight_dtype == .u8 or weight_dtype == .i8);
}

fn isMxScale(scale: Shape) bool {
    return scale.rank() == 2 and (scale.dtype() == .f8e8m0 or scale.dtype() == .u8);
}

// Note: this test will evolve as we support more (INT4/8 and FP8 block-128 as a
// scaled-dot are still open; see the scaledDot doc comment).
test "Quantization.Scheme.classify" {
    const expect = std.testing.expectEqual;

    // unsloth/Qwen3.6-27B-NVFP4: compressed-tensors, carrying both of its schemes under
    // `weight_scale` -- NVFP4 on the MLPs of layers 0-55, FP8 per-channel everywhere else.
    const nvfp4_packed: Shape = .init(.{ .dout = 17408, .d = 2560 }, .u8);
    try expect(@as(?Quantization.Scheme, .nvfp4), Quantization.Scheme.classify(nvfp4_packed, .init(.{ .dout = 17408, .sc = 320 }, .f8e4m3fn)));
    try expect(@as(?Quantization.Scheme, .fp8_per_channel), Quantization.Scheme.classify(
        .init(.{ .dout = 17408, .d = 5120 }, .f8e4m3fn),
        .init(.{ .dout = 17408, .sc = 1 }, .bf16),
    ));

    // nvidia/Gemma-4-31B-IT-NVFP4: ModelOpt, packed values under the plain `weight` name.
    try expect(@as(?Quantization.Scheme, .nvfp4), Quantization.Scheme.classify(
        .init(.{ .dout = 21504, .d = 2688 }, .u8),
        .init(.{ .dout = 21504, .sc = 336 }, .f8e4m3fn),
    ));

    // Native (unpacked) f4e2m1, with K no longer doubled.
    try expect(@as(?Quantization.Scheme, .nvfp4), Quantization.Scheme.classify(
        .init(.{ .dout = 17408, .d = 5120 }, .f4e2m1),
        .init(.{ .dout = 17408, .sc = 320 }, .f8e4m3fn),
    ));

    // Qwen/Qwen3.6-27B-FP8: block 128, spelled `weight_scale_inv`.
    try expect(@as(?Quantization.Scheme, .fp8_block128), Quantization.Scheme.classify(
        .init(.{ .dout = 17408, .d = 5120 }, .f8e4m3fn),
        .init(.{ .dout = 136, .sc = 40 }, .bf16),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_block128), Quantization.Scheme.classify(
        .init(.{ .dout = 5120, .d = 6144 }, .f8e4m3fn),
        .init(.{ .dout = 40, .sc = 48 }, .bf16),
    ));

    inline for (.{ .f8e4m3fn, .f8e4m3fnuz }) |dtype| {
        try expect(@as(?Quantization.Scheme, .fp8_block32), Quantization.Scheme.classify(
            .init(.{ .dout = 1280, .d = 5120 }, dtype),
            .init(.{ .dout = 40, .sc = 160 }, .f8e8m0),
        ));
    }

    // GLM uses f32 scales and permits a partial final 128-row tile.
    try expect(@as(?Quantization.Scheme, .fp8_block128), Quantization.Scheme.classify(
        .init(.{ .dout = 2048, .d = 6144 }, .f8e4m3fn),
        .init(.{ .dout = 16, .sc = 48 }, .f32),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_block128), Quantization.Scheme.classify(
        .init(.{ .dout = 576, .d = 6144 }, .f8e4m3fn),
        .init(.{ .dout = 5, .sc = 48 }, .f32),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_block128), Quantization.Scheme.classify(
        .init(.{ .dout = 576, .d = 6144 }, .f8e8m0),
        .init(.{ .dout = 5, .sc = 48 }, .f32),
    ));

    // Mistral's per-tensor FP8: one scale for the whole tensor, rank 0 or [1].
    try expect(@as(?Quantization.Scheme, .fp8_per_tensor), Quantization.Scheme.classify(.init(.{ .dout = 4096, .d = 4096 }, .f8e4m3fn), .init(.{}, .f32)));
    try expect(@as(?Quantization.Scheme, .fp8_per_tensor), Quantization.Scheme.classify(.init(.{ .dout = 4096, .d = 4096 }, .f8e4m3fn), .init(.{ .g = 1 }, .f32)));

    // RadixArk/Muse-Glimmer-NVFP4: ModelOpt's MIXED_PRECISION recipe, whose MXFP8 half
    // lands on down_proj and lm_head. safetensors has no e8m0 dtype, so the scale arrives
    // as u8 under `weight_scale_inv` -- the shape below is verbatim from the checkpoint.
    try expect(@as(?Quantization.Scheme, .mxfp8), Quantization.Scheme.classify(
        .init(.{ .dout = 6656, .d = 19968 }, .f8e4m3fn),
        .init(.{ .dout = 6656, .sc = 624 }, .u8),
    ));
    try expect(@as(?Quantization.Scheme, .mxfp8), Quantization.Scheme.classify(
        .init(.{ .dout = 202048, .d = 6656 }, .f8e4m3fn),
        .init(.{ .dout = 202048, .sc = 208 }, .u8),
    ));
    // The same tensor from a store that types the scale natively.
    try expect(@as(?Quantization.Scheme, .mxfp8), Quantization.Scheme.classify(
        .init(.{ .dout = 6656, .d = 19968 }, .f8e4m3fn),
        .init(.{ .dout = 6656, .sc = 624 }, .f8e8m0),
    ));
    // MXFP8 rejects any group but 32: 19968 / 16 = 1248, / 64 = 312.
    try expect(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(
        .init(.{ .dout = 6656, .d = 19968 }, .f8e4m3fn),
        .init(.{ .dout = 6656, .sc = 1248 }, .u8),
    ));
    try expect(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(
        .init(.{ .dout = 6656, .d = 19968 }, .f8e4m3fn),
        .init(.{ .dout = 6656, .sc = 312 }, .u8),
    ));

    // MXFP4: the same u8 packing as NVFP4 (two nibbles per byte, K halved on disk), with
    // an e8m0 scale per 32 -- so K = 2 * 2560 = 5120 and 5120 / 32 = 160.
    try expect(@as(?Quantization.Scheme, .mxfp4), Quantization.Scheme.classify(nvfp4_packed, .init(.{ .dout = 17408, .sc = 160 }, .u8)));
    try expect(@as(?Quantization.Scheme, .mxfp4), Quantization.Scheme.classify(nvfp4_packed, .init(.{ .dout = 17408, .sc = 160 }, .f8e8m0)));
    // DeepSeek V4 stores the same packed FP4 bits in signed bytes.
    try expect(@as(?Quantization.Scheme, .mxfp4), Quantization.Scheme.classify(
        .init(.{ .dout = 2048, .d = 2048 }, .i8),
        .init(.{ .dout = 2048, .sc = 128 }, .f8e8m0),
    ));
    // Native (unpacked) f4e2m1, K no longer halved.
    try expect(@as(?Quantization.Scheme, .mxfp4), Quantization.Scheme.classify(
        .init(.{ .dout = 17408, .d = 5120 }, .f4e2m1),
        .init(.{ .dout = 17408, .sc = 160 }, .f8e8m0),
    ));
    // An e8m0 scale never turns a non-fp4/fp8 weight into MX.
    try expect(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(
        .init(.{ .dout = 17408, .d = 5120 }, .bf16),
        .init(.{ .dout = 17408, .sc = 160 }, .f8e8m0),
    ));

    // Rejected: everything no backend here can express.
    const fp8: Shape = .init(.{ .dout = 10240, .d = 5120 }, .f8e4m3fn);
    // Group 32 with an e4m3 scale: neither NVFP4 (wrong group) nor MX (wrong scale type).
    try expect(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(nvfp4_packed, .init(.{ .dout = 17408, .sc = 160 }, .f8e4m3fn)));
    // Group 16 with an e8m0 scale: the mirror image, and equally unclaimed.
    try expect(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(nvfp4_packed, .init(.{ .dout = 17408, .sc = 320 }, .f8e8m0)));
    // Per-channel in f32: what fusing per-tensor projections produces. The Metal
    // per-channel kernels have f32 entries, so this is a real scheme, not a decline.
    try expect(@as(?Quantization.Scheme, .fp8_per_channel), Quantization.Scheme.classify(fp8, .init(.{ .dout = 10240, .sc = 1 }, .f32)));
    // A block grid that is neither per-channel nor 128x128.
    try expect(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(fp8, .init(.{ .dout = 160, .sc = 80 }, .bf16)));
    // Stacked MoE weights are rank 3 and go through the MoE path, not this one.
    try expect(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(
        .init(.{ .expert = 128, .dout = 1408, .d = 1408 }, .u8),
        .init(.{ .expert = 128, .dout = 1408, .sc = 176 }, .f8e4m3fn),
    ));

    // `fp8_per_tensor` never checks the scale dtype, so a [1, 1] u8 scale on a [1, 32]
    // weight satisfies it as well as `mxfp8`. Declaration order is what decides, and
    // `mxfp8` is declared first
    try expect(@as(?Quantization.Scheme, .mxfp8), Quantization.Scheme.classify(
        .init(.{ .dout = 1, .d = 32 }, .f8e4m3fn),
        .init(.{ .dout = 1, .sc = 1 }, .u8),
    ));

    // A one-tile block grid is indistinguishable from a per-tensor scale by shape alone; the
    // `count() > 1` guard on the grids is what makes per-tensor win.
    try expect(@as(?Quantization.Scheme, .fp8_per_tensor), Quantization.Scheme.classify(
        .init(.{ .dout = 128, .d = 128 }, .f8e4m3fn),
        .init(.{ .dout = 1, .sc = 1 }, .bf16),
    ));
}

test "block FP8 quantization preserves axes and reconstructs constant blocks in FN and FNUZ" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    inline for (.{ DataType.f8e4m3fn, DataType.f8e4m3fnuz }) |dtype| {
        const Local = struct {
            const Outputs = struct { values: Tensor, scales: Tensor };
            fn forward(x: Tensor) Outputs {
                const input = quantizeBlockFp8(x, .k, 128, dtype, .f32, .amax);
                return .{ .values = input.values.convert(.f32), .scales = input.scales };
            }
        };
        const x: Tensor = .init(.{ .b = 2, .k = 256, .s = 3 }, .bf16);
        var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(x.shape().withDtype(.f32), exe.output_shapes[0]);
        try zml.testing.expectEqualShapes(x.shape().setDim(.k, 2).withDtype(.f32), exe.output_shapes[1]);
        var host: [2 * 256 * 3]zml.floats.BFloat16 = undefined;
        for (&host, 0..) |*value, i| {
            const magnitude: f32 = if ((i / 3) % 256 < 128) 1.0 else 2.0;
            value.* = .fromF32(switch (i % 3) {
                0 => 0.0,
                1 => magnitude,
                else => -magnitude,
            });
        }
        var buffer = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&host));
        defer buffer.deinit();
        var output: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{buffer}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &output);
        var values = try output.values.toSliceAlloc(allocator, io);
        defer values.free(allocator);
        var scales = try output.scales.toSliceAlloc(allocator, io);
        defer scales.free(allocator);
        for (scales.constItems(f32)) |scale| try std.testing.expect(std.math.isFinite(scale) and scale > 0);
        for (values.constItems(f32), 0..) |value, i| {
            const scale_index = (i / (256 * 3)) * 6 + ((i / 3) % 256) / 128 * 3 + i % 3;
            try std.testing.expectApproxEqAbs(host[i].toF32(), value * scales.constItems(f32)[scale_index], 1e-6);
        }
    }
}

test "NVFP4 four-or-six keeps the block scale with the lower error" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const Local = struct {
        const Outputs = struct { six: Tensor, best: Tensor, scales: Tensor };

        fn reconstruct(q: QuantizedInput) Tensor {
            const blocks = q.values.optimizationBarrier().convert(.f32).splitAxis(.k, .{ .sc = -1, .blk = nvfp4_block_size });
            const scales = q.scales.optimizationBarrier().convert(.f32).appendAxes(.{.blk});
            return blocks.mul(scales.broad(blocks.shape())).merge(.{ .k = .{ .sc, .blk } });
        }

        fn forward(x: Tensor) Outputs {
            const best = quantizeNvfp4(x, null, .k, .four_over_six);
            return .{ .six = reconstruct(quantizeNvfp4(x, null, .k, .amax)), .best = reconstruct(best), .scales = best.scales.convert(.f32) };
        }
    };
    const x: Tensor = .init(.{ .k = 2 * nvfp4_block_size }, .f32);
    var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
    defer exe.deinit();
    // The first block peaks at 4 and is exact with amax/4; the second peaks at 6 and is exact with amax/6.
    const pattern = [2][8]f32{ .{ 4, 3, 2, 1.5, 1, 0.5, 0, -4 }, .{ 6, 3, 1.5, 0.5, 1, -6, 2, 0 } };
    var host: [2 * nvfp4_block_size]f32 = undefined;
    for (&host, 0..) |*value, i| value.* = pattern[i / nvfp4_block_size][i % 8];
    var buffer = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&host));
    defer buffer.deinit();
    var output: zml.Bufferized(Local.Outputs) = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{buffer}, .{&output}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Local.Outputs, &output);
    var six = try output.six.toSliceAlloc(allocator, io);
    defer six.free(allocator);
    var best = try output.best.toSliceAlloc(allocator, io);
    defer best.free(allocator);
    var scales = try output.scales.toSliceAlloc(allocator, io);
    defer scales.free(allocator);
    try std.testing.expectEqualSlices(f32, &.{ 1, 1 }, scales.constItems(f32));
    try std.testing.expectEqualSlices(f32, &host, best.constItems(f32));
    var six_error: f32 = 0;
    for (host[0..nvfp4_block_size], six.constItems(f32)[0..nvfp4_block_size]) |expected, actual| six_error += @abs(expected - actual);
    try std.testing.expect(six_error > 0);
    try std.testing.expectEqualSlices(f32, host[nvfp4_block_size..], six.constItems(f32)[nvfp4_block_size..]);
}

test "E4M3 tensor-math rounding matches the FP8 conversion on normal values" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const Local = struct {
        fn forward(x: Tensor) Tensor {
            return Tensor.stack(&.{ x.convert(.f8e4m3fn).optimizationBarrier().convert(.f32), roundE4m3Normal(x) }, 0, .method);
        }
    };
    // Every E4M3 normal value, the midpoints to its neighbors and one ulp around each midpoint.
    var host: [4 * 8 * 16]f32 = undefined;
    for (&host, 0..) |*value, i| {
        const mantissa: f32 = @floatFromInt(8 + i / 4 % 8);
        const code: f32 = std.math.ldexp(mantissa, @as(i32, @intCast(i / 32)) - 9);
        const midpoint: u32 = @bitCast(code + std.math.ldexp(@as(f32, 0.5), @as(i32, @intCast(i / 32)) - 9));
        value.* = @min(448, switch (i % 4) {
            0 => code,
            1 => @as(f32, @bitCast(midpoint - 1)),
            2 => @as(f32, @bitCast(midpoint)),
            else => @as(f32, @bitCast(midpoint + 1)),
        });
    }
    const x: Tensor = .init(.{ .i = host.len }, .f32);
    var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
    defer exe.deinit();
    var buffer = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&host));
    defer buffer.deinit();
    var output: zml.Buffer = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{buffer}, .{&output}, .{ .wait = true });
    defer output.deinit();
    var result = try output.toSliceAlloc(allocator, io);
    defer result.free(allocator);
    const values = result.constItems(f32);
    try std.testing.expectEqualSlices(f32, values[0..host.len], values[host.len..]);
}

test "block FP8 E8M0 scales preserve power-of-two boundaries and nonminor axes" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    inline for (.{ DataType.f8e4m3fn, DataType.f8e4m3fnuz }) |dtype| {
        const Local = struct {
            const Outputs = struct { values: Tensor, scales: Tensor };
            fn forward(x: Tensor) Outputs {
                const input = quantizeBlockFp8(x, .k, 32, dtype, .f8e8m0, .ceil_pow2);
                return .{ .values = input.values.convert(.f32), .scales = input.scales.convert(.f32) };
            }
        };
        const x: Tensor = .init(.{ .b = 2, .k = 256, .s = 3 }, .f32);
        var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(x.shape().withDtype(.f32), exe.output_shapes[0]);
        try zml.testing.expectEqualShapes(x.shape().setDim(.k, 8).withDtype(.f32), exe.output_shapes[1]);
        const fp8_max: f32 = if (dtype == .f8e4m3fn) 448.0 else 224.0;
        var host: [2 * 256 * 3]f32 = undefined;
        var maxima: [2 * 8 * 3]f32 = @splat(0);
        for (&host, 0..) |*value, i| {
            const block = (i / 3) % 256 / 32;
            const scale_index = (i / (256 * 3)) * 24 + block * 3 + i % 3;
            const boundary = fp8_max * std.math.pow(f32, 2, @as(f32, @floatFromInt(block)) - 4);
            const bits: u32 = @bitCast(boundary);
            const magnitude: f32 = switch (i % 3) {
                0 => @bitCast(bits - 1),
                1 => boundary,
                else => @bitCast(bits + 1),
            };
            value.* = if (block == 0) 0 else if (block == 1) 1e-30 else magnitude * (if (i % 2 == 0) @as(f32, 1) else -1);
            maxima[scale_index] = @max(maxima[scale_index], @abs(value.*));
        }
        var expected_scales: [2 * 8 * 3]f32 = undefined;
        for (&expected_scales, maxima) |*scale, maximum| {
            const raw = @max(maximum, 1e-4) * (1.0 / fp8_max);
            const bits: u32 = @bitCast(raw);
            const exponent = (bits >> 23) + @intFromBool(bits & 0x7fffff != 0);
            scale.* = @bitCast(exponent << 23);
        }
        var buffer = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&host));
        defer buffer.deinit();
        var output: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{buffer}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &output);
        var values = try output.values.toSliceAlloc(allocator, io);
        defer values.free(allocator);
        var scales = try output.scales.toSliceAlloc(allocator, io);
        defer scales.free(allocator);
        try std.testing.expectEqualSlices(f32, &expected_scales, scales.constItems(f32));
        for (values.constItems(f32), 0..) |value, i| {
            const scale_index = (i / (256 * 3)) * 24 + ((i / 3) % 256) / 32 * 3 + i % 3;
            const normalized = std.math.clamp(host[i] / expected_scales[scale_index], -fp8_max, fp8_max);
            const expected = if (dtype == .f8e4m3fn) zml.floats.Float8E4M3FN.fromF32(normalized).toF32() else zml.floats.Float8E4M3FNUZ.fromF32(normalized).toF32();
            try std.testing.expectEqual(expected, value);
        }
    }
}

test "Quantizer validation and equality" {
    const nvfp4_static: Quantizer = .{ .scheme = .nvfp4, .scale = .amax, .outer_scale = .static };
    const nvfp4_dynamic: Quantizer = .{ .scheme = .nvfp4, .scale = .amax, .outer_scale = .ceil_pow2 };
    const nvfp4_46: Quantizer = .{ .scheme = .nvfp4, .scale = .four_over_six, .outer_scale = .ceil_pow2 };

    inline for (.{
        Quantizer{ .scheme = .mxfp8, .scale = .ceil_pow2 },
        Quantizer{ .scheme = .mxfp8, .scale = .floor_pow2 },
        Quantizer{ .scheme = .mxfp4, .scale = .ceil_pow2 },
        Quantizer{ .scheme = .mxfp4, .scale = .floor_pow2 },
        Quantizer{ .scheme = .fp8_block128, .scale = .amax },
        Quantizer{ .scheme = .fp8_block128, .scale = .ceil_pow2 },
        Quantizer{ .scheme = .fp8_block32, .scale = .amax },
        Quantizer{ .scheme = .fp8_block32, .scale = .ceil_pow2 },
        Quantizer{ .scheme = .fp8_per_channel, .scale = .amax },
        Quantizer{ .scheme = .fp8_per_tensor, .scale = .amax },
        Quantizer{ .scheme = .fp8_per_tensor, .scale = .ceil_pow2 },
        Quantizer{ .scheme = .fp8_per_tensor, .scale = .static },
        nvfp4_static,
        nvfp4_dynamic,
        nvfp4_46,
    }) |q| {
        q.validate();
        try std.testing.expect(q.eql(q));
    }
    try std.testing.expect(!nvfp4_static.eql(nvfp4_dynamic));
    try std.testing.expect(!nvfp4_dynamic.eql(nvfp4_46));
}

test "Quantizer.quantize lowers supported configs" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const Local = struct {
        const Outputs = struct { values: Tensor, scales: Tensor };
        fn call(x: Tensor, q: Quantizer) Outputs {
            const input_scale: ?Quantization.GlobalScale = if (q.scale == .static or q.outer_scale == .static)
                .{ .value = Tensor.scalar(1.0, .f32), .operation = .multiply }
            else
                null;
            const res = q.quantize(x, .in, input_scale);
            return .{ .values = res.values.convert(.f32), .scales = res.scales.convert(.f32) };
        }
    };
    const x: Tensor = .init(.{ .r = 2, .in = 128 }, .f32);
    const configs = [_]Quantizer{
        .{ .scheme = .nvfp4, .scale = .amax, .outer_scale = .static },
        .{ .scheme = .nvfp4, .scale = .amax, .outer_scale = .ceil_pow2 },
        .{ .scheme = .nvfp4, .scale = .four_over_six, .outer_scale = .ceil_pow2 },
        .{ .scheme = .mxfp4, .scale = .ceil_pow2 },
        .{ .scheme = .mxfp4, .scale = .floor_pow2 },
        .{ .scheme = .mxfp8, .scale = .ceil_pow2 },
        .{ .scheme = .mxfp8, .scale = .floor_pow2 },
        .{ .scheme = .fp8_block32, .scale = .amax },
        .{ .scheme = .fp8_block32, .scale = .ceil_pow2 },
        .{ .scheme = .fp8_block32, .scale = .floor_pow2 },
        .{ .scheme = .fp8_block128, .scale = .amax },
        .{ .scheme = .fp8_block128, .scale = .ceil_pow2 },
        .{ .scheme = .fp8_block128, .scale = .floor_pow2 },
        .{ .scheme = .fp8_per_channel, .scale = .amax },
        .{ .scheme = .fp8_per_channel, .scale = .ceil_pow2 },
        .{ .scheme = .fp8_per_tensor, .scale = .amax },
        .{ .scheme = .fp8_per_tensor, .scale = .ceil_pow2 },
        .{ .scheme = .fp8_per_tensor, .scale = .floor_pow2 },
        .{ .scheme = .fp8_per_tensor, .scale = .static },
    };
    for (configs) |cfg| {
        var exe = try platform.compileFn(allocator, io, Local.call, .{ x, cfg }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(x.shape(), exe.output_shapes[0]);
        if (cfg.scheme == .fp8_per_tensor) {
            try zml.testing.expectEqualShapes(Shape.init(.{}, .f32), exe.output_shapes[1]);
        }
    }
}

test "floorPowerOfTwo rounds positive normal values down to power-of-two boundaries" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const Local = struct {
        fn call(x: Tensor) Tensor {
            return floorPowerOfTwo(x);
        }
    };
    const one_bits: u32 = @bitCast(@as(f32, 1.0));
    const host = [_]f32{
        @bitCast(one_bits - 1), // just below 1.0 -> 0.5
        1.0,
        @bitCast(one_bits + 1), // just above 1.0 -> 1.0
        1.9999999,
        2.0,
        3.5,
        0.125,
        0.24,
    };
    const expected = [_]f32{ 0.5, 1.0, 1.0, 1.0, 2.0, 2.0, 0.125, 0.125 };
    const x: Tensor = .init(.{ .n = host.len }, .f32);
    var exe = try platform.compileFn(allocator, io, Local.call, .{x}, .{});
    defer exe.deinit();
    var buffer = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&host));
    defer buffer.deinit();
    var output: zml.Buffer = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{buffer}, .{&output}, .{ .wait = true });
    defer output.deinit();
    var result = try output.toSliceAlloc(allocator, io);
    defer result.free(allocator);
    try std.testing.expectEqualSlices(f32, &expected, result.constItems(f32));
}

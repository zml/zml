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

/// Numeric quantization descriptor.
pub const Format = struct {
    value_dtype: DataType,
    scale_dtype: DataType,
    global_scale_dtype: ?DataType = null,
    granularity: Granularity,

    pub const Granularity = union(enum) {
        /// 1D group along the quantized axis.
        per_group: i64,
        /// 2D weight block.
        per_block: [2]i64,
        /// One scale per slice along the quantized axis.
        per_channel,
        /// One scalar scale for the entire tensor.
        per_tensor,
    };

    // Quantization schemes.
    pub const nvfp4: Format = .{ .value_dtype = .f4e2m1, .scale_dtype = .f8e4m3fn, .global_scale_dtype = .f32, .granularity = .{ .per_group = nvfp4_block_size } };
    pub const mxfp4: Format = .{ .value_dtype = .f4e2m1, .scale_dtype = .f8e8m0, .granularity = .{ .per_group = mx_block_size } };
    pub const mxfp8: Format = .{ .value_dtype = .f8e4m3fn, .scale_dtype = .f8e8m0, .granularity = .{ .per_group = mx_block_size } };
    pub const fp8_block32: Format = .{ .value_dtype = .f8e4m3fn, .scale_dtype = .f32, .granularity = .{ .per_block = .{ 32, 32 } } };
    pub const fp8_block128: Format = .{ .value_dtype = .f8e4m3fn, .scale_dtype = .f32, .granularity = .{ .per_block = .{ 128, 128 } } };
    pub const fp8_per_channel: Format = .{ .value_dtype = .f8e4m3fn, .scale_dtype = .f32, .granularity = .per_channel };
    pub const fp8_per_tensor: Format = .{ .value_dtype = .f8e4m3fn, .scale_dtype = .f32, .granularity = .per_tensor };

    pub fn eql(self: Format, other: Format) bool {
        return std.meta.eql(self, other);
    }

    pub fn isMx(self: Format) bool {
        return self.scale_dtype == .f8e8m0 and std.meta.eql(self.granularity, .{ .per_group = mx_block_size });
    }

    pub fn valueMax(self: Format) f32 {
        return switch (self.value_dtype) {
            .f4e2m1, .f8e4m3fn => self.value_dtype.maxValue().as(f32),
            // ROCm FNUZ kernels cap at 224 (448 / 2) rather than Float8E4M3FNUZ.max (240).
            .f8e4m3fnuz => 224.0,
            else => stdx.debug.panic("unsupported quantized value dtype {s}", .{@tagName(self.value_dtype)}),
        };
    }

    pub fn scaleMin(self: Format) f32 {
        return switch (self.scale_dtype) {
            // E4M3FN normal minimum (2^-6); keeps scales out of subnormals.
            .f8e4m3fn => 0x1p-6,
            .f8e8m0 => DataType.f8e8m0.minValue().as(f32),
            .f32 => std.math.floatMin(f32),
            else => stdx.debug.panic("unsupported quantized scale dtype {s}", .{@tagName(self.scale_dtype)}),
        };
    }

    pub fn scaleMax(self: Format) f32 {
        return switch (self.scale_dtype) {
            .f8e4m3fn => zml.floats.Float8E4M3FN.max.toF32(),
            .f8e8m0 => zml.floats.Float8E8M0.max.toF32(),
            .f32 => zml.floats.Float32.max.toF32(),
            else => stdx.debug.panic("unsupported quantized scale dtype {s}", .{@tagName(self.scale_dtype)}),
        };
    }
};

/// Quantized values, scales, numeric `Format`, and optional multiplicative global scale.
pub const QuantizedTensor = struct {
    values: Tensor,
    scales: Tensor,
    /// Optional multiplicative global scale
    global_scale: ?Tensor = null,
    format: Format,
    /// HACK: `scales` is stored in the 128x4 blocked layout of Blackwell's block-scaled mma.
    swizzled_scales: bool = false,

    /// Reconstruct FP32 values by bitCasting to the Format expected type and apply scales
    pub fn dequantize(self: QuantizedTensor, axis: anytype) Tensor {
        // Check if unpacking is needed
        const values = if (self.values.dtype().bitSizeOf() > self.format.value_dtype.bitSizeOf()) blk: {
            const axis_tag = Shape.toTag(axis);
            break :blk self.values.bitCast(self.format.value_dtype)
                .merge(.{ .unpacked = .{ axis_tag, .bitcast } })
                .renameTag(.unpacked, axis_tag);
        } else self.values;
        const scales = (if (self.scales.dtype() == .u8) self.scales.bitCast(self.format.scale_dtype) else self.scales).convert(.f32);
        const x = values.convert(.f32);
        const result = if (self.format.granularity == .per_tensor)
            x.mul(broadcastScale(scales, x.shape()))
        else blk: {
            const grouped, _ = Quantizer.groupAxis(x, axis, self.format);
            const grouped_scales = scales.reshape(grouped.shape().setDim(.elem, 1));
            break :blk Quantizer.ungroupAxis(grouped.mul(grouped_scales.broad(grouped.shape())), x.shape(), self.format);
        };
        const global_scale = self.global_scale orelse return result;
        return result.mul(broadcastScale(global_scale, result.shape()));
    }

    pub fn reuseBuffer(self: QuantizedTensor, other: QuantizedTensor) QuantizedTensor {
        return .{
            .values = self.values.reuseBuffer(other.values),
            .scales = self.scales.reuseBuffer(other.scales),
            .global_scale = if (self.global_scale != null and other.global_scale != null)
                self.global_scale.?.reuseBuffer(other.global_scale.?)
            else
                self.global_scale,
            .format = self.format,
            .swizzled_scales = self.swizzled_scales,
        };
    }

    pub fn withPartitioning(self: QuantizedTensor, mesh: anytype, partitioning: anytype) QuantizedTensor {
        return .{
            .values = self.values.withPartitioning(mesh, partitioning),
            .scales = self.scales.withPartitioning(mesh, partitioning),
            .global_scale = if (self.global_scale) |global_scale|
                if (global_scale.shape().count() == 1)
                    global_scale
                else
                    global_scale.withPartitioning(mesh, partitioning)
            else
                null,
            .format = self.format,
            .swizzled_scales = self.swizzled_scales,
        };
    }

    pub fn replicate(self: QuantizedTensor) QuantizedTensor {
        return .{
            .values = self.values.replicate(),
            .scales = self.scales.replicate(),
            .global_scale = if (self.global_scale) |global_scale|
                if (global_scale.shape().count() == 1)
                    global_scale
                else
                    global_scale.replicate()
            else
                null,
            .format = self.format,
            .swizzled_scales = self.swizzled_scales,
        };
    }
};

/// The largest power of two at most `raw_scale`, for positive normal values.
pub fn floorPowerOfTwo(raw_scale: Tensor) Tensor {
    return raw_scale.bitCast(.u32).logical(.AND, .scalar(0xff800000, .u32)).bitCast(.f32);
}

fn floorPow2Scalar(value: f32) f32 {
    return @bitCast(@as(u32, @bitCast(value)) & 0xff800000);
}

fn broadcastScale(scale: Tensor, target_shape: Shape) Tensor {
    const scale_f32 = scale.convert(.f32);
    return (if (scale_f32.count() == 1) scale_f32.asScalar() else scale_f32).broad(target_shape);
}

/// Action of a quantization recipe: target `Format` plus `Scaler`.
pub const Quantizer = struct {
    format: Format,
    scale: Scaler,
    global_scale: ?Scaler = null,

    /// How a quantization scale is derived and rounded.
    pub const Scaler = struct {
        method: Method,
        rounder: Rounder = .none,

        pub const Method = union(enum) {
            /// Pre-calibrated scale tensor.
            calibrated: Tensor,
            /// Dynamic scale from the maximum absolute value (`amax / value_max`).
            amax,
            /// Per-group search between `amax / 6` and `amax / 4` picking the lower L1 error.
            four_over_six,
        };

        pub const Rounder = enum {
            none,
            /// Smallest power of two at least the raw scale (OCP MX spec RCEIL).
            ceil_pow2,
            /// Largest power of two at most the raw scale (OCP MX spec FLOOR).
            floor_pow2,

            pub fn round(self: Rounder, raw_scale: Tensor) Tensor {
                return switch (self) {
                    .none => raw_scale,
                    .ceil_pow2 => ceilPowerOfTwo(raw_scale),
                    .floor_pow2 => floorPowerOfTwo(raw_scale),
                };
            }
        };

        pub fn eql(self: Scaler, other: Scaler) bool {
            if (std.meta.activeTag(self.method) != std.meta.activeTag(other.method) or self.rounder != other.rounder) return false;
            return switch (self.method) {
                .calibrated => |tensor| tensor.id == other.method.calibrated.id,
                .amax, .four_over_six => true,
            };
        }
    };

    pub fn validate(self: Quantizer) void {
        if (self.global_scale) |global| {
            stdx.debug.assert(global.method != .four_over_six, "global_scale does not support .four_over_six", .{});
        }
        if (self.scale.method == .four_over_six) {
            stdx.debug.assert(self.format.value_dtype == .f4e2m1, ".four_over_six requires .f4e2m1 values, got {s}", .{@tagName(self.format.value_dtype)});
        }
        if (self.format.scale_dtype == .f8e8m0 and self.scale.method != .calibrated) {
            stdx.debug.assert(self.scale.rounder != .none, "E8M0 scales require .ceil_pow2 or .floor_pow2 rounding", .{});
        }
    }

    pub fn eql(self: Quantizer, other: Quantizer) bool {
        const global_eql = if (self.global_scale) |self_global|
            (if (other.global_scale) |other_global| self_global.eql(other_global) else false)
        else
            other.global_scale == null;
        return self.format.eql(other.format) and self.scale.eql(other.scale) and global_eql;
    }

    /// Quantize `x` along `axis` according to this configuration.
    pub fn quantize(self: Quantizer, x: Tensor, axis: anytype) QuantizedTensor {
        self.validate();
        const scaled_x, const global_scale = self.applyGlobalScale(x.convert(.f32), axis);
        const grouped, const scale_shape = groupAxis(scaled_x, axis, self.format);

        const values, const scales = switch (self.scale.method) {
            .calibrated => |calibrated_scale| blk: {
                const rounded = if (self.scale.rounder != .none) self.scale.rounder.round(calibrated_scale.convert(.f32)) else calibrated_scale;
                const scale = rounded.convert(self.format.scale_dtype);
                break :blk .{ quantizeValues(grouped, scale, self.format), scale };
            },
            .amax => blk: {
                const scale = deriveScale(grouped, .elem, self.format, self.format.valueMax(), self.scale.rounder);
                break :blk .{ quantizeValues(grouped, scale, self.format), scale };
            },
            .four_over_six => blk: {
                const six = self.fourOverSixCandidate(grouped, 6.0);
                const four = self.fourOverSixCandidate(grouped, 4.0);
                const use_four = four.err.cmp(.LT, six.err);
                break :blk .{
                    use_four.broad(grouped.shape().withDtype(.bool)).select(four.values, six.values),
                    use_four.select(four.scales, six.scales),
                };
            },
        };

        return .{
            .values = ungroupAxis(values, x.shape().withDtype(self.format.value_dtype), self.format),
            .scales = if (self.scale.method == .calibrated) scales else scales.reshape(scale_shape),
            .global_scale = global_scale,
            .format = self.format,
        };
    }

    /// Quantize `x` along `axis` and immediately reconstruct it in FP32, keeping the rounding boundaries.
    pub fn quantizeDequantize(self: Quantizer, x: Tensor, axis: anytype) Tensor {
        var quantized = self.quantize(x, axis);
        quantized.values = quantized.values.optimizationBarrier();
        quantized.scales = quantized.scales.optimizationBarrier();
        return quantized.dequantize(axis);
    }

    fn applyGlobalScale(self: Quantizer, x_f32: Tensor, axis: anytype) struct { Tensor, ?Tensor } {
        const global_scaler = self.global_scale orelse return .{ x_f32, null };
        var global_format = self.format;
        global_format.scale_dtype = self.format.global_scale_dtype orelse .f32;
        const global_scale: Tensor = switch (global_scaler.method) {
            .calibrated => |calibrated_scale| (if (global_scaler.rounder != .none) global_scaler.rounder.round(calibrated_scale.convert(.f32)) else calibrated_scale).convert(global_format.scale_dtype),
            .amax => blk: {
                // Narrow-range block scales (E4M3FN) need the global scale to keep block scales within [2^-6, 256].
                const inner_scale_target: f32 = if (self.format.scale_dtype == .f8e4m3fn) floorPow2Scalar(self.format.scaleMax()) else 1.0;
                break :blk deriveScale(x_f32, axis, global_format, inner_scale_target * self.format.valueMax(), global_scaler.rounder);
            },
            .four_over_six => stdx.debug.panic("global_scale does not support .four_over_six", .{}),
        };
        return .{ x_f32.div(broadcastScale(global_scale, x_f32.shape())), global_scale };
    }

    fn groupAxis(x: Tensor, axis: anytype, format: Format) struct { Tensor, Shape } {
        return switch (format.granularity) {
            .per_group => |group_size| blk: {
                stdx.debug.assert(@mod(x.dim(axis), group_size) == 0, "width must be divisible by {}, got {f}", .{ group_size, x.shape() });
                break :blk .{
                    x.splitAxis(axis, .{ .group = -1, .elem = group_size }),
                    x.shape().setDim(axis, @divExact(x.dim(axis), group_size)).withDtype(format.scale_dtype),
                };
            },
            .per_channel => .{
                x.splitAxis(axis, .{ .group = 1, .elem = x.dim(axis) }),
                x.shape().setDim(axis, 1).withDtype(format.scale_dtype),
            },
            .per_tensor => .{
                x.reshape(.{ .group = 1, .elem = x.count() }),
                Shape.init(.{}, format.scale_dtype),
            },
            .per_block => |block| blk: {
                stdx.debug.assert(x.rank() >= 2, "per_block requires rank >= 2, got {f}", .{x.shape()});
                const row_axis: usize = x.rank() - 2;
                const col_axis: usize = x.rank() - 1;
                stdx.debug.assert(@mod(x.dim(row_axis), block[0]) == 0 and @mod(x.dim(col_axis), block[1]) == 0, "per_block shape {f} must be divisible by {}x{}", .{ x.shape(), block[0], block[1] });
                const grouped = x.splitAxis(row_axis, .{ .row_group = -1, .row_elem = block[0] })
                    .splitAxis(col_axis + 1, .{ .col_group = -1, .col_elem = block[1] })
                    .swapAxes(.row_elem, .col_group)
                    .merge(.{ .elem = .{ .row_elem, .col_elem } });
                const scale_shape = x.shape()
                    .setDim(row_axis, @divExact(x.dim(row_axis), block[0]))
                    .setDim(col_axis, @divExact(x.dim(col_axis), block[1]))
                    .withDtype(format.scale_dtype);
                break :blk .{ grouped, scale_shape };
            },
        };
    }

    fn ungroupAxis(values: Tensor, target_shape: Shape, format: Format) Tensor {
        return switch (format.granularity) {
            .per_block => |block| values.splitAxis(.elem, .{ .row_elem = block[0], .col_elem = block[1] })
                .swapAxes(.col_group, .row_elem)
                .reshape(target_shape),
            .per_group, .per_channel, .per_tensor => values.reshape(target_shape),
        };
    }

    fn deriveScale(x: Tensor, axis: anytype, format: Format, target_max: f32, rounder: Scaler.Rounder) Tensor {
        const max_scale = format.scaleMax();
        const cap: f32 = if (rounder == .none) max_scale else floorPow2Scalar(max_scale);
        const raw = x.abs().scale(1.0 / target_max).clamp(.scalar(format.scaleMin(), .f32), .scalar(cap, .f32));
        return rounder.round(raw.max(axis)).convert(format.scale_dtype);
    }

    fn quantizeValues(grouped: Tensor, scales: Tensor, format: Format) Tensor {
        const value_max = format.valueMax();
        return grouped.div(broadcastScale(scales, grouped.shape()))
            .clamp(.scalar(-value_max, .f32), .scalar(value_max, .f32))
            .convert(format.value_dtype);
    }

    fn fourOverSixCandidate(self: Quantizer, grouped: Tensor, target_max: f32) struct { values: Tensor, scales: Tensor, err: Tensor } {
        const scales = deriveScale(grouped, .elem, self.format, target_max, self.scale.rounder);
        const values = quantizeValues(grouped, scales, self.format);
        const err = values.convert(.f32).mul(broadcastScale(scales, grouped.shape())).sub(grouped).abs().sum(.elem);
        return .{ .values = values, .scales = scales, .err = err };
    }
};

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
        .nvfp4 => if (supportsNvfp4InputQuantization(platform)) quantizeNvfp4(input.convert(.bf16), global_scale, axis, .largest_maps_to_six) else null,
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
                .fp8_block32 => quantizeBlockFp8(input, axis, 32, dtype, .f8e8m0),
                .fp8_block128 => quantizeBlockFp8(input.convert(.bf16), axis, 128, dtype, .f32),
                else => unreachable,
            };
        },
        .mxfp8, .mxfp4, .fp8_per_channel, .fp8_per_tensor => null,
    };
}

pub fn quantizeMxfp4(x: Tensor, axis: anytype) QuantizedInput {
    stdx.debug.assert(@mod(x.dim(axis), mx_block_size) == 0, "MXFP4 activation width must be divisible by {}, got {f}", .{ mx_block_size, x.shape() });

    const grouped = x.convert(.f32).splitAxis(axis, .{ .mx_ks = -1, .mx_block = mx_block_size });
    const raw_scale = grouped.abs().max(.mx_block).maximum(.scalar(6 * 0x1p-126, .f32)).scale(1.0 / 6.0);
    const scales = ceilPowerOfTwo(raw_scale);

    return .{
        .values = grouped.div(scales.broad(grouped.shape()))
            .clamp(.scalar(-6, .f32), .scalar(6, .f32))
            .convert(.f4e2m1)
            .reshape(x.shape().withDtype(.f4e2m1)),
        .scales = scales.reshape(x.shape().setDim(axis, @divExact(x.dim(axis), mx_block_size)).withDtype(.f32)).convert(.f8e8m0),
        .global_scale = null,
    };
}

pub fn quantizeMxfp8(x: Tensor, axis: anytype) QuantizedInput {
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
    return quantizeBlockFp8(x, axis, mx_block_size, dtype.?, .f8e8m0);
}

/// The smallest power of two at least `raw_scale`, for positive normal values.
pub fn ceilPowerOfTwo(raw_scale: Tensor) Tensor {
    const bits = raw_scale.bitCast(.u32);
    return bits.addConstant(0x7fffff).logical(.AND, .scalar(0xff800000, .u32)).bitCast(.f32);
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
/// E8M0 scales round upward to a power of two to avoid overflowing FP8 values.
pub fn quantizeBlockFp8(x: Tensor, axis: anytype, block_size: i64, dtype: DataType, scale_dtype: DataType) QuantizedInput {
    stdx.debug.assert(block_size > 0, "block FP8 size must be positive, got {}", .{block_size});
    stdx.debug.assert(@mod(x.dim(axis), block_size) == 0, "block FP8 activation width must be divisible by {}, got {f}", .{ block_size, x.shape() });
    // Match the routed-MoE quantizer's FNUZ range.
    const fp8_max: f32 = switch (dtype) {
        .f8e4m3fn => 448.0,
        .f8e4m3fnuz => 224.0,
        else => stdx.debug.panic("expected E4M3 FP8 dtype, got {s}", .{@tagName(dtype)}),
    };
    const grouped = x.convert(.f32).splitAxis(axis, .{ .fp8_ks = -1, .fp8_block = block_size });
    const scales = switch (scale_dtype) {
        // Put scale arithmetic before the reduction so it can fuse into the producer.
        .f32 => grouped.abs()
            .maximum(.scalar(1e-10, .f32))
            .scale(1.0 / fp8_max)
            .max(.fp8_block),
        .f8e8m0 => blk: {
            const raw_scale = grouped.abs().maximum(.scalar(1e-4, .f32)).scale(1.0 / fp8_max).max(.fp8_block);
            break :blk ceilPowerOfTwo(raw_scale);
        },
        else => stdx.debug.panic("expected F32 or E8M0 scale dtype, got {s}", .{@tagName(scale_dtype)}),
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

/// How NVFP4 quantization picks the E4M3 scale of each 16-value block.
pub const Nvfp4QuantizationStrategy = enum {
    /// The block's largest magnitude maps to 6, the largest E2M1 value.
    largest_maps_to_six,
    /// Whichever of amax/6 and amax/4 reconstructs the block with the lower absolute error.
    /// amax/4 gives up the largest value for finer steps; ties keep amax/6.
    best_of_four_or_six,
};

pub fn quantizeNvfp4(x: Tensor, input_global_scale: ?Tensor, axis: anytype, strategy: Nvfp4QuantizationStrategy) QuantizedInput {
    const grouped = nvfp4Blocks(x, input_global_scale, axis);
    const six = nvfp4Candidate(grouped, 6);
    const values, const scales = switch (strategy) {
        .largest_maps_to_six => .{ six.values, six.scales },
        .best_of_four_or_six => blk: {
            const four = nvfp4Candidate(grouped, 4);
            const use_four = nvfp4Error(four, grouped).cmp(.LT, nvfp4Error(six, grouped));
            break :blk .{
                use_four.broad(grouped.shape().withDtype(.bool)).select(four.values, six.values),
                use_four.select(four.scales, six.scales),
            };
        },
    };
    return .{
        .values = values.reshape(x.shape().withDtype(.f4e2m1)),
        .scales = scales.squeeze(.blk),
        .global_scale = input_global_scale,
    };
}

/// NVFP4 quantization of activation rows over their `nvfp4RowScale`, which becomes
/// the result's global scale, with the reduced axis kept as size 1.
pub fn quantizeNvfp4Rows(rows: Tensor, axis: anytype, strategy: Nvfp4QuantizationStrategy) QuantizedInput {
    return quantizeNvfp4(rows, nvfp4RowScale(rows, axis), axis, strategy);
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
                const input = quantizeBlockFp8(x, .k, 128, dtype, .f32);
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
            const best = quantizeNvfp4(x, null, .k, .best_of_four_or_six);
            return .{ .six = reconstruct(quantizeNvfp4(x, null, .k, .largest_maps_to_six)), .best = reconstruct(best), .scales = best.scales.convert(.f32) };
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
                const input = quantizeBlockFp8(x, .k, 32, dtype, .f8e8m0);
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

test "Format presets and helpers" {
    try std.testing.expect(Format.mxfp4.isMx());
    try std.testing.expect(Format.mxfp8.isMx());
    try std.testing.expect(!Format.nvfp4.isMx());
    try std.testing.expect(!Format.fp8_block32.isMx());

    try std.testing.expectEqual(@as(f32, 6.0), Format.nvfp4.valueMax());
    try std.testing.expectEqual(@as(f32, 448.0), Format.mxfp8.valueMax());
    const fnuz_format: Format = .{ .value_dtype = .f8e4m3fnuz, .scale_dtype = .f32, .granularity = .{ .per_block = .{ 128, 128 } } };
    try std.testing.expectEqual(@as(f32, 224.0), fnuz_format.valueMax());

    try std.testing.expectEqual(@as(f32, 0x1p-6), Format.nvfp4.scaleMin());
    try std.testing.expectEqual(@as(f32, 448.0), Format.nvfp4.scaleMax());
    try std.testing.expect(Format.nvfp4.eql(Format.nvfp4));
    try std.testing.expect(!Format.nvfp4.eql(Format.mxfp4));
}

test "QuantizedTensor.dequantize unpacks FP4 and applies global scale" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();

    const Local = struct {
        fn forward(packed_values: Tensor, scales: Tensor, global_scale: Tensor) Tensor {
            const tensor: QuantizedTensor = .{
                .values = packed_values,
                .scales = scales,
                .global_scale = global_scale,
                .format = Format.nvfp4,
            };
            return tensor.dequantize(.in);
        }
    };

    // Low nibble 0x2 = +1.0, high nibble 0x4 = +2.0 in E2M1.
    const packed_values: Tensor = .init(.{ .out = 1, .in = 8 }, .u8);
    const scales: Tensor = .init(.{ .out = 1, .in = 1 }, .f8e4m3fn);
    const global_scale: Tensor = .init(.{1}, .f32);

    var exe = try platform.compileFn(allocator, io, Local.forward, .{ packed_values, scales, global_scale }, .{});
    defer exe.deinit();

    const host_values: [8]u8 = @splat(0x42);
    const host_scales = [_]u8{0x40}; // 2.0 in f8e4m3fn
    const host_global = [_]f32{0.5};

    var values_buf = try zml.Buffer.fromBytes(io, platform, packed_values.shape(), &host_values);
    defer values_buf.deinit();
    var scales_buf = try zml.Buffer.fromBytes(io, platform, scales.shape(), &host_scales);
    defer scales_buf.deinit();
    var global_buf = try zml.Buffer.fromBytes(io, platform, global_scale.shape(), std.mem.asBytes(&host_global));
    defer global_buf.deinit();

    var output: zml.Buffer = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{ values_buf, scales_buf, global_buf }, .{&output}, .{ .wait = true });
    defer output.deinit();

    var result = try output.toSliceAlloc(allocator, io);
    defer result.free(allocator);
    // (1.0, 2.0) * 2.0 * 0.5 = (1.0, 2.0) repeated 8 times.
    var expected: [16]f32 = undefined;
    for (&expected, 0..) |*value, i| value.* = if (i % 2 == 0) 1.0 else 2.0;
    try std.testing.expectEqualSlices(f32, &expected, result.constItems(f32));
}

test "Quantizer validation and equality" {
    const calibrated_scale: Tensor = .init(.{}, .f32);
    const nvfp4_calibrated: Quantizer = .{ .format = Format.nvfp4, .scale = .{ .method = .amax }, .global_scale = .{ .method = .{ .calibrated = calibrated_scale } } };
    const nvfp4_dynamic: Quantizer = .{ .format = Format.nvfp4, .scale = .{ .method = .amax }, .global_scale = .{ .method = .amax, .rounder = .ceil_pow2 } };
    const nvfp4_four_over_six: Quantizer = .{ .format = Format.nvfp4, .scale = .{ .method = .four_over_six }, .global_scale = .{ .method = .amax, .rounder = .ceil_pow2 } };
    const fp8_group128: Format = .{ .value_dtype = .f8e4m3fn, .scale_dtype = .f32, .granularity = .{ .per_group = 128 } };

    inline for (.{
        Quantizer{ .format = Format.mxfp8, .scale = .{ .method = .amax, .rounder = .ceil_pow2 } },
        Quantizer{ .format = Format.mxfp8, .scale = .{ .method = .amax, .rounder = .floor_pow2 } },
        Quantizer{ .format = Format.mxfp4, .scale = .{ .method = .amax, .rounder = .ceil_pow2 } },
        Quantizer{ .format = Format.mxfp4, .scale = .{ .method = .four_over_six, .rounder = .ceil_pow2 } },
        Quantizer{ .format = fp8_group128, .scale = .{ .method = .amax } },
        Quantizer{ .format = Format.fp8_per_channel, .scale = .{ .method = .amax } },
        Quantizer{ .format = Format.fp8_per_tensor, .scale = .{ .method = .{ .calibrated = calibrated_scale } } },
        nvfp4_calibrated,
        nvfp4_dynamic,
        nvfp4_four_over_six,
    }) |quantizer| {
        quantizer.validate();
        try std.testing.expect(quantizer.eql(quantizer));
    }
    try std.testing.expect(!nvfp4_calibrated.eql(nvfp4_dynamic));
    try std.testing.expect(!nvfp4_dynamic.eql(nvfp4_four_over_six));
}

test "Quantizer.quantize supports 2D per_block granularity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();

    const Local = struct {
        const Outputs = struct { reconstructed: Tensor, scales: Tensor };

        fn forward(x: Tensor) Outputs {
            const quantizer: Quantizer = .{
                .format = .{ .value_dtype = .f8e4m3fn, .scale_dtype = .f32, .granularity = .{ .per_block = .{ 2, 2 } } },
                .scale = .{ .method = .amax },
            };
            const quantized = quantizer.quantize(x, .in);
            return .{ .reconstructed = quantized.dequantize(.in), .scales = quantized.scales };
        }
    };

    // 4x4 matrix with four distinct 2x2 tiles (values 1, 2, 4, 8).
    const x: Tensor = .init(.{ .out = 4, .in = 4 }, .f32);
    const host = [16]f32{
        1, 1, 2, 2,
        1, 1, 2, 2,
        4, 4, 8, 8,
        4, 4, 8, 8,
    };

    var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
    defer exe.deinit();
    try zml.testing.expectEqualShapes(.init(.{ .out = 2, .in = 2 }, .f32), exe.output_shapes[1]);

    var buffer = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&host));
    defer buffer.deinit();
    var output: zml.Bufferized(Local.Outputs) = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{buffer}, .{&output}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Local.Outputs, &output);

    try zml.testing.expectClose(io, buffer, output.reconstructed, .{ .absolute_tolerance = 1e-5, .relative_tolerance = 1e-5, .minimum_close_fraction = 1 });
}

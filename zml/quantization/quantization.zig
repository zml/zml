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
        /// f8e4m3fn values, one bf16 or f32 scale per 256 contracted values
        /// (`[N, ceil(K/256)]` per-output-channel or `[ceil(N/256), ceil(K/256)]` 2D tile).
        fp8_block256,
        /// f8e4m3fn values, one bf16 or f32 scale per 512 contracted values
        /// (`[N, ceil(K/512)]` per-output-channel or `[ceil(N/512), ceil(K/512)]` 2D tile).
        fp8_block512,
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
                    (scale.dtype() == .f8e8m0 or scale.dtype() == .u8 or ((scale.dtype() == .bf16 or scale.dtype() == .f32) and scale.count() > 1)) and
                    scale.rank() == 2 and
                    scale.dim(0) == (std.math.divCeil(i64, n, 32) catch unreachable) and
                    scale.dim(1) == (std.math.divCeil(i64, k, 32) catch unreachable),
                .fp8_block128 => (weight.dtype() == .f8e4m3fn or weight.dtype() == .f8e4m3fnuz or weight.dtype() == .f8e8m0) and
                    (scale.dtype() == .bf16 or scale.dtype() == .f32) and
                    scale.count() > 1 and scale.rank() == 2 and
                    scale.dim(0) == (std.math.divCeil(i64, n, 128) catch unreachable) and
                    scale.dim(1) == (std.math.divCeil(i64, k, 128) catch unreachable),
                .fp8_block256 => weight.dtype() == .f8e4m3fn and
                    (scale.dtype() == .bf16 or scale.dtype() == .f32) and
                    scale.count() > 1 and scale.rank() == 2 and
                    (scale.dim(0) == n or scale.dim(0) == (std.math.divCeil(i64, n, 256) catch unreachable)) and
                    scale.dim(1) == (std.math.divCeil(i64, k, 256) catch unreachable),
                .fp8_block512 => weight.dtype() == .f8e4m3fn and
                    (scale.dtype() == .bf16 or scale.dtype() == .f32) and
                    scale.count() > 1 and scale.rank() == 2 and
                    (scale.dim(0) == n or scale.dim(0) == (std.math.divCeil(i64, n, 512) catch unreachable)) and
                    scale.dim(1) == (std.math.divCeil(i64, k, 512) catch unreachable),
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

        pub fn blockSize(self: Scheme) ?i64 {
            return switch (self) {
                .nvfp4 => nvfp4_block_size,
                .mxfp8, .mxfp4, .fp8_block32 => 32,
                .fp8_block128 => 128,
                .fp8_block256 => 256,
                .fp8_block512 => 512,
                .fp8_per_channel, .fp8_per_tensor => null,
            };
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
};

pub fn quantizeInput(quantization: Quantization, input: Tensor, axis: Shape.Tag, platform: *const Platform) ?QuantizedInput {
    const global_scale: ?Tensor = if (quantization.input_scale) |scale| scale.asMultiplier() else null;

    return switch (quantization.scheme) {
        .nvfp4 => if (supportsNvfp4InputQuantization(platform)) quantizeNvfp4(input.convert(.bf16), global_scale, axis, .largest_maps_to_six) else null,
        .fp8_per_channel, .fp8_per_tensor => if (platform.target == .tpu)
            quantizePerTokenFp8(input, axis, .f8e4m3fn, .f32)
        else
            null,
        // On `.tpu`, `Linear.forward` passes BF16 `input` (`lhs_scale = null`) directly to Tier 2's
        // fused online-quant Mosaic kernel, avoiding an extra HBM round-trip and supporting `K % bk != 0`.
        // Pre-quantized callers can invoke `quantizeBlockFp8(x, axis, 256|512, .f8e4m3fn, .f32)` explicitly.
        .fp8_block256, .fp8_block512 => null,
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
        .mxfp8, .mxfp4 => null,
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
/// F32 scales guard against zero, subnormal, and non-finite blocks without emitting NaNs.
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
    const scales: Tensor, const scaled: Tensor = switch (scale_dtype) {
        .f32 => blk: {
            const raw_scale = grouped.abs().max(.fp8_block).scale(1.0 / fp8_max);
            const usable = raw_scale.isFinite().logical(.AND, raw_scale.cmp(.GT, .scalar(0.0, .f32)));
            const safe_scales = usable.select(
                raw_scale.maximum(.scalar(1e-30, .f32)),
                Tensor.scalar(1.0, .f32).broad(raw_scale.shape()),
            );
            const scale_inv = usable.select(
                Tensor.scalar(1.0, .f32).broad(raw_scale.shape()).div(safe_scales),
                Tensor.scalar(0.0, .f32).broad(raw_scale.shape()),
            );
            const element_ok = usable.broad(grouped.shape()).logical(.AND, grouped.isFinite());
            const scaled_vals = element_ok.select(
                grouped.mul(scale_inv.broad(grouped.shape())),
                Tensor.scalar(0.0, .f32).broad(grouped.shape()),
            );
            break :blk .{ safe_scales, scaled_vals };
        },
        .f8e8m0 => blk: {
            const raw_scale = grouped.abs().maximum(.scalar(1e-4, .f32)).scale(1.0 / fp8_max).max(.fp8_block);
            const pow2_scales = ceilPowerOfTwo(raw_scale);
            break :blk .{ pow2_scales, grouped.div(pow2_scales.broad(grouped.shape())) };
        },
        else => stdx.debug.panic("expected F32 or E8M0 scale dtype, got {s}", .{@tagName(scale_dtype)}),
    };
    const values = scaled
        .clamp(.scalar(-fp8_max, .f32), .scalar(fp8_max, .f32))
        .convert(dtype)
        .reshape(x.shape().withDtype(dtype));
    return .{
        .values = values,
        .scales = scales.reshape(x.shape().setDim(axis, @divExact(x.dim(axis), block_size)).withDtype(.f32)).convert(scale_dtype),
        .global_scale = null,
    };
}

/// Dynamic per-token FP8 quantization along `axis` for arbitrary `K > 0`.
pub fn quantizePerTokenFp8(x: Tensor, axis: anytype, dtype: DataType, scale_dtype: DataType) QuantizedInput {
    stdx.debug.assert(x.dim(axis) > 0, "per-token FP8 quantization expects positive axis size, got {f}", .{x.shape()});
    return quantizeBlockFp8(x, axis, x.dim(axis), dtype, scale_dtype);
}

/// Decodes `.f8e8m0` or raw `.u8` E8M0 exponent bytes into `.f32` via IEEE-754 bit assembly.
/// Avoids `ldexp` overflow at `u8 >= 254` on TPU (`0 -> 2^-127`, `1..254 -> 2^(exp-127)`, `255 -> NaN`).
pub fn decodeE8m0ToF32(scale: Tensor) Tensor {
    stdx.debug.assert(scale.dtype() == .f8e8m0 or scale.dtype() == .u8, "decodeE8m0ToF32 expects .f8e8m0 or .u8, got {}", .{scale.dtype()});
    const exp_u32 = scale.bitCast(.u8).convert(.u32);
    const normal_bits = exp_u32.shiftLeft(.scalar(23, .u32));
    const with_zero = exp_u32.cmp(.EQ, .scalar(0, .u32)).select(.scalar(1 << 22, .u32), normal_bits);
    const bits = exp_u32.cmp(.EQ, .scalar(255, .u32)).select(.scalar(0x7fc0_0000, .u32), with_zero);
    return bits.bitCast(.f32);
}

/// Converts weight block scales from `[..., N_or_ceil_N, K/bk]` to Mosaic TPU's `[..., K/bk, 1, N]` layout.
/// When `block_n > 1`, tiles along the N axis are repeat-interleaved by `block_n` and sliced to `n`
/// (handling partial tail tiles cleanly, e.g., `N=576, block_n=128 -> s_n=5`).
pub fn toMosaicBlockScales(scale: Tensor, n: i64, block_n: i64) Tensor {
    stdx.debug.assert(scale.rank() >= 2, "toMosaicBlockScales expects rank >= 2, got {f}", .{scale.shape()});
    stdx.debug.assert(n > 0 and block_n > 0, "toMosaicBlockScales expects positive n and block_n, got n={}, block_n={}", .{ n, block_n });

    const n_axis: i8 = @intCast(scale.rank() - 2);
    const k_axis: i8 = @intCast(scale.rank() - 1);
    const expected_sn = std.math.divCeil(i64, n, block_n) catch unreachable;
    stdx.debug.assert(scale.dim(n_axis) == expected_sn, "toMosaicBlockScales expected scale dim({}) == {} for n={}, block_n={}, got {f}", .{ n_axis, expected_sn, n, block_n, scale.shape() });

    var s = scale.convert(.f32).swapAxes(n_axis, k_axis);
    if (block_n > 1) {
        s = s.stutter1d(k_axis, @intCast(block_n));
        if (s.dim(k_axis) != n) {
            s = s.slice(k_axis, .{ .start = 0, .end = n });
        }
    }
    return s.insertAxes(-1, .{.tile_m});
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
        inline for (.{ .f8e8m0, .u8 }) |sdt| {
            try expect(@as(?Quantization.Scheme, .fp8_block32), Quantization.Scheme.classify(
                .init(.{ .dout = 1280, .d = 5120 }, dtype),
                .init(.{ .dout = 40, .sc = 160 }, sdt),
            ));
        }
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

test "Quantization.Scheme.classify fp8_block256 and fp8_block512 and blockSize" {
    const expect = std.testing.expectEqual;

    // Per-output-channel block scales [N, K/bk] in bf16 and f32
    try expect(@as(?Quantization.Scheme, .fp8_block256), Quantization.Scheme.classify(
        .init(.{ .dout = 7168, .d = 2048 }, .f8e4m3fn),
        .init(.{ .dout = 7168, .sc = 8 }, .bf16),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_block256), Quantization.Scheme.classify(
        .init(.{ .dout = 7168, .d = 2048 }, .f8e4m3fn),
        .init(.{ .dout = 7168, .sc = 8 }, .f32),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_block512), Quantization.Scheme.classify(
        .init(.{ .dout = 7168, .d = 2048 }, .f8e4m3fn),
        .init(.{ .dout = 7168, .sc = 4 }, .bf16),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_block512), Quantization.Scheme.classify(
        .init(.{ .dout = 7168, .d = 2048 }, .f8e4m3fn),
        .init(.{ .dout = 7168, .sc = 4 }, .f32),
    ));

    // 2D block scales [divCeil(N, bk), divCeil(K, bk)] including partial tiles
    try expect(@as(?Quantization.Scheme, .fp8_block256), Quantization.Scheme.classify(
        .init(.{ .dout = 576, .d = 512 }, .f8e4m3fn),
        .init(.{ .dout = 3, .sc = 2 }, .f32),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_block512), Quantization.Scheme.classify(
        .init(.{ .dout = 2112, .d = 1024 }, .f8e4m3fn),
        .init(.{ .dout = 5, .sc = 2 }, .f32),
    ));

    // Collision-free boundary preservation: [N, 1] -> fp8_per_channel, [1, 1] -> fp8_per_tensor
    try expect(@as(?Quantization.Scheme, .fp8_per_channel), Quantization.Scheme.classify(
        .init(.{ .dout = 7168, .d = 256 }, .f8e4m3fn),
        .init(.{ .dout = 7168, .sc = 1 }, .f32),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_per_channel), Quantization.Scheme.classify(
        .init(.{ .dout = 7168, .d = 512 }, .f8e4m3fn),
        .init(.{ .dout = 7168, .sc = 1 }, .bf16),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_per_tensor), Quantization.Scheme.classify(
        .init(.{ .dout = 256, .d = 256 }, .f8e4m3fn),
        .init(.{ .dout = 1, .sc = 1 }, .f32),
    ));
    try expect(@as(?Quantization.Scheme, .fp8_per_tensor), Quantization.Scheme.classify(
        .init(.{ .dout = 512, .d = 512 }, .f8e4m3fn),
        .init(.{ .dout = 1, .sc = 1 }, .bf16),
    ));

    // blockSize() checks
    try expect(@as(?i64, 16), Quantization.Scheme.nvfp4.blockSize());
    try expect(@as(?i64, 32), Quantization.Scheme.mxfp8.blockSize());
    try expect(@as(?i64, 32), Quantization.Scheme.mxfp4.blockSize());
    try expect(@as(?i64, 32), Quantization.Scheme.fp8_block32.blockSize());
    try expect(@as(?i64, 128), Quantization.Scheme.fp8_block128.blockSize());
    try expect(@as(?i64, 256), Quantization.Scheme.fp8_block256.blockSize());
    try expect(@as(?i64, 512), Quantization.Scheme.fp8_block512.blockSize());
    try expect(@as(?i64, null), Quantization.Scheme.fp8_per_channel.blockSize());
    try expect(@as(?i64, null), Quantization.Scheme.fp8_per_tensor.blockSize());
}

test "quantizeBlockFp8 and quantizePerTokenFp8 handle zeros, subnormals, non-finite, and arbitrary K" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();

    // 1. Zero, subnormal, and non-finite safety in quantizeBlockFp8 (.f32 scales)
    {
        const rows = 4;
        const cols = 256;
        const Local = struct {
            const Outputs = struct { values: Tensor, scales: Tensor };
            fn forward(x: Tensor) Outputs {
                const q = quantizeBlockFp8(x, .k, 256, .f8e4m3fn, .f32);
                return .{ .values = q.values.convert(.f32), .scales = q.scales };
            }
        };
        const x: Tensor = .init(.{ .m = rows, .k = cols }, .f32);
        var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
        defer exe.deinit();

        var host: [rows * cols]f32 = undefined;
        for (0..cols) |c| {
            // Row 0: normal values
            host[0 * cols + c] = @as(f32, @floatFromInt(@as(i32, @intCast(c % 17)) - 8)) * 25.0;
            // Row 1: all zeros
            host[1 * cols + c] = 0.0;
            // Row 2: tiny subnormals (should not produce Inf/NaN)
            host[2 * cols + c] = if (c % 2 == 0) 1e-35 else -1e-35;
            // Row 3: non-finite values (+Inf, -Inf, NaN) mixed with finite
            host[3 * cols + c] = switch (c % 4) {
                0 => std.math.inf(f32),
                1 => -std.math.inf(f32),
                2 => std.math.nan(f32),
                else => 42.0,
            };
        }

        var buf = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(&host));
        defer buf.deinit();
        var output: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{buf}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &output);

        var values = try output.values.toSliceAlloc(allocator, io);
        defer values.free(allocator);
        var scales = try output.scales.toSliceAlloc(allocator, io);
        defer scales.free(allocator);

        const vals = values.constItems(f32);
        const sc = scales.constItems(f32);
        for (sc) |s| try std.testing.expect(std.math.isFinite(s) and s > 0);
        for (vals) |v| try std.testing.expect(std.math.isFinite(v));

        // Row 0: accurately quantized
        for (0..cols) |c| {
            const deq = vals[0 * cols + c] * sc[0];
            try std.testing.expectApproxEqAbs(host[0 * cols + c], deq, @max(0.5, @abs(host[0 * cols + c]) * 0.1));
        }
        // Row 1 (all zeros) and Row 3 (non-finite): safely zeroed, scale = 1.0
        try std.testing.expectEqual(@as(f32, 1.0), sc[1]);
        try std.testing.expectEqual(@as(f32, 1.0), sc[3]);
        for (0..cols) |c| {
            try std.testing.expectEqual(@as(f32, 0.0), vals[1 * cols + c]);
            try std.testing.expectEqual(@as(f32, 0.0), vals[3 * cols + c]);
        }
    }

    // 2. quantizePerTokenFp8 with arbitrary K = 192 (non-power-of-two, non-multiple of 256)
    {
        const rows = 3;
        const cols = 192;
        const Local = struct {
            const Outputs = struct { values: Tensor, scales: Tensor };
            fn forward(x: Tensor) Outputs {
                const q = quantizePerTokenFp8(x, .k, .f8e4m3fn, .f32);
                return .{ .values = q.values.convert(.f32), .scales = q.scales };
            }
        };
        const x: Tensor = .init(.{ .m = rows, .k = cols }, .bf16);
        var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .m = rows, .k = 1 }, .f32), exe.output_shapes[1]);

        var host: [rows * cols]zml.floats.BFloat16 = undefined;
        for (0..rows) |r| {
            for (0..cols) |c| {
                const v = @as(f32, @floatFromInt(@as(i32, @intCast((r * 7 + c) % 31)) - 15)) * (@as(f32, @floatFromInt(r + 1)) * 0.75);
                host[r * cols + c] = .fromF32(v);
            }
        }
        var buf = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(&host));
        defer buf.deinit();
        var output: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{buf}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &output);

        var values = try output.values.toSliceAlloc(allocator, io);
        defer values.free(allocator);
        var scales = try output.scales.toSliceAlloc(allocator, io);
        defer scales.free(allocator);

        for (0..rows) |r| {
            const s = scales.constItems(f32)[r];
            try std.testing.expect(std.math.isFinite(s) and s > 0);
            for (0..cols) |c| {
                const expected = host[r * cols + c].toF32();
                const actual = values.constItems(f32)[r * cols + c] * s;
                try std.testing.expectApproxEqAbs(expected, actual, @max(0.05, @abs(expected) * 0.08));
            }
        }
    }
}

test "quantizeInput TPU dispatch returns per-token FP8 for Tier 1 and null for Tier 2/3" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();

    var tpu_platform = platform.*;
    tpu_platform.target = .tpu;

    // Schemes that should return null on TPU (Tier 2 fused online quant & Tier 3 BF16 dequant)
    const LocalNull = struct {
        fn checkNull(x: Tensor, w_dummy_scales: Tensor) Tensor {
            var tpu_p = zml.Compiler.current().platform.*;
            tpu_p.target = .tpu;
            const null_schemes = [_]Quantization.Scheme{
                .fp8_block256,
                .fp8_block512,
                .fp8_block128,
                .fp8_block32,
                .mxfp8,
                .mxfp4,
                .nvfp4,
            };
            for (null_schemes) |s| {
                const q: Quantization = .{ .scheme = s, .scales = w_dummy_scales };
                stdx.debug.assert(quantizeInput(q, x, Shape.toTag(.k), &tpu_p) == null, "expected null quantizeInput on TPU for {s}", .{@tagName(s)});
            }
            return x;
        }
    };
    const x_t: Tensor = .init(.{ .m = 4, .k = 512 }, .bf16);
    const s_dummy: Tensor = .init(.{ .n = 4, .k = 1 }, .f32);
    var exe_null = try platform.compileFn(allocator, io, LocalNull.checkNull, .{ x_t, s_dummy }, .{});
    defer exe_null.deinit();

    // Tier 1 schemes (.fp8_per_channel, .fp8_per_tensor) should quantize dynamically per-token on TPU
    inline for (.{ Quantization.Scheme.fp8_per_channel, Quantization.Scheme.fp8_per_tensor }) |scheme| {
        const LocalT1 = struct {
            const Outputs = struct { values: Tensor, scales: Tensor };
            fn forward(x: Tensor, w_scales: Tensor) Outputs {
                var tpu_p = zml.Compiler.current().platform.*;
                tpu_p.target = .tpu;
                const q: Quantization = .{ .scheme = scheme, .scales = w_scales };
                const res = quantizeInput(q, x, Shape.toTag(.k), &tpu_p) orelse @panic("expected non-null quantizeInput on TPU");
                stdx.debug.assert(res.values.dtype() == .f8e4m3fn, "expected f8e4m3fn values", .{});
                stdx.debug.assert(res.scales.dtype() == .f32, "expected f32 scales", .{});
                stdx.debug.assert(res.global_scale == null, "expected null global_scale", .{});
                return .{ .values = res.values.convert(.f32), .scales = res.scales };
            }
        };
        const x_in: Tensor = .init(.{ .m = 3, .k = 192 }, .bf16);
        const w_s: Tensor = if (scheme == .fp8_per_channel) .init(.{ .n = 4, .k = 1 }, .f32) else .init(.{ .n = 1, .k = 1 }, .f32);
        var exe = try platform.compileFn(allocator, io, LocalT1.forward, .{ x_in, w_s }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .m = 3, .k = 192 }, .f32), exe.output_shapes[0]);
        try zml.testing.expectEqualShapes(.init(.{ .m = 3, .k = 1 }, .f32), exe.output_shapes[1]);
    }
}

test "decodeE8m0ToF32 handles boundary exponents 0, 1, 127, 253, 254, 255" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();

    const raw_bytes = [_]u8{ 0, 1, 127, 253, 254, 255 };
    const Local = struct {
        fn decodeU8(x: Tensor) Tensor {
            return decodeE8m0ToF32(x);
        }
        fn decodeE8m0(x: Tensor) Tensor {
            return decodeE8m0ToF32(x);
        }
    };

    const u8_t: Tensor = .init(.{raw_bytes.len}, .u8);
    var exe_u8 = try platform.compileFn(allocator, io, Local.decodeU8, .{u8_t}, .{});
    defer exe_u8.deinit();
    var u8_buf = try zml.Buffer.fromBytes(io, platform, u8_t.shape(), &raw_bytes);
    defer u8_buf.deinit();
    var out_u8 = try exe_u8.eval(allocator, io, .{u8_buf});
    defer out_u8.deinit();
    var res_u8 = try out_u8.toSliceAlloc(allocator, io);
    defer res_u8.free(allocator);

    const e8m0_t: Tensor = .init(.{raw_bytes.len}, .f8e8m0);
    var exe_e8m0 = try platform.compileFn(allocator, io, Local.decodeE8m0, .{e8m0_t}, .{});
    defer exe_e8m0.deinit();
    var e8m0_buf = try zml.Buffer.fromBytes(io, platform, e8m0_t.shape(), &raw_bytes);
    defer e8m0_buf.deinit();
    var out_e8m0 = try exe_e8m0.eval(allocator, io, .{e8m0_buf});
    defer out_e8m0.deinit();
    var res_e8m0 = try out_e8m0.toSliceAlloc(allocator, io);
    defer res_e8m0.free(allocator);

    for ([_][]const f32{ res_u8.constItems(f32), res_e8m0.constItems(f32) }) |got| {
        try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, 1 << 22))), got[0]); // 2^-127
        try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, 1 << 23))), got[1]); // 2^-126
        try std.testing.expectEqual(@as(f32, 1.0), got[2]); // 2^0
        try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, 253 << 23))), got[3]); // 2^126
        try std.testing.expect(std.math.isFinite(got[4]));
        try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, 254 << 23))), got[4]); // 2^127 (no ldexp Inf!)
        try std.testing.expect(std.math.isNan(got[5])); // 255 -> NaN
    }
}

test "toMosaicBlockScales converts 2D, 3D, and partial block_n tiles" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();

    // 1. 2D [N, K/bk] (block_n = 1) and batched 3D [B, N, K/bk]
    // Keep n == sk == 8 and b == 2 <= 8 so dims are non-decreasing for canonical TPU host readback.
    {
        const n = 8;
        const sk = 8;
        const b = 2;
        const Local = struct {
            const Outputs = struct { mosaic2d: Tensor, mosaic3d: Tensor };
            fn forward(s2d: Tensor, s3d: Tensor) Outputs {
                return .{
                    .mosaic2d = toMosaicBlockScales(s2d, n, 1),
                    .mosaic3d = toMosaicBlockScales(s3d, n, 1),
                };
            }
        };
        const s2d_t: Tensor = .init(.{ .dout = n, .sc = sk }, .f32);
        const s3d_t: Tensor = .init(.{ .b = b, .dout = n, .sc = sk }, .f32);
        var exe = try platform.compileFn(allocator, io, Local.forward, .{ s2d_t, s3d_t }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .sc = sk, .tile_m = 1, .dout = n }, .f32), exe.output_shapes[0]);
        try zml.testing.expectEqualShapes(.init(.{ .b = b, .sc = sk, .tile_m = 1, .dout = n }, .f32), exe.output_shapes[1]);

        var h2d: [n * sk]f32 = undefined;
        for (&h2d, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        var h3d: [b * n * sk]f32 = undefined;
        for (&h3d, 0..) |*v, i| v.* = @floatFromInt(i + 100);

        var b2d = try zml.Buffer.fromBytes(io, platform, s2d_t.shape(), std.mem.sliceAsBytes(&h2d));
        defer b2d.deinit();
        var b3d = try zml.Buffer.fromBytes(io, platform, s3d_t.shape(), std.mem.sliceAsBytes(&h3d));
        defer b3d.deinit();
        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ b2d, b3d }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        var m2d_res = try out.mosaic2d.toSliceAlloc(allocator, io);
        defer m2d_res.free(allocator);
        for (0..sk) |ki| {
            for (0..n) |ni| {
                try std.testing.expectEqual(h2d[ni * sk + ki], m2d_res.constItems(f32)[ki * n + ni]);
            }
        }
        var m3d_res = try out.mosaic3d.toSliceAlloc(allocator, io);
        defer m3d_res.free(allocator);
        for (0..b) |bi| {
            for (0..sk) |ki| {
                for (0..n) |ni| {
                    try std.testing.expectEqual(h3d[(bi * n + ni) * sk + ki], m3d_res.constItems(f32)[(bi * sk + ki) * n + ni]);
                }
            }
        }
    }

    // 2. Tiled block_n = 128 with partial tail N = 576, K = 1024 (s_n = 5, s_k = 8 -> [8, 1, 576])
    {
        const n = 576;
        const block_n = 128;
        const sn = 5;
        const sk = 8;
        const Local = struct {
            fn forward(s: Tensor) Tensor {
                return toMosaicBlockScales(s, n, block_n);
            }
        };
        const s_t: Tensor = .init(.{ .dout = sn, .sc = sk }, .bf16);
        var exe = try platform.compileFn(allocator, io, Local.forward, .{s_t}, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .sc = sk, .tile_m = 1, .dout = n }, .f32), exe.output_shapes[0]);

        var s_host: [sn * sk]zml.floats.BFloat16 = undefined;
        for (&s_host, 0..) |*v, i| v.* = .fromF32(@floatFromInt(i + 1));
        var s_buf = try zml.Buffer.fromBytes(io, platform, s_t.shape(), std.mem.sliceAsBytes(&s_host));
        defer s_buf.deinit();
        var out = try exe.eval(allocator, io, .{s_buf});
        defer out.deinit();
        var res = try out.toSliceAlloc(allocator, io);
        defer res.free(allocator);

        for (0..sk) |ki| {
            for (0..n) |ni| {
                const expected = s_host[(ni / block_n) * sk + ki].toF32();
                try std.testing.expectEqual(expected, res.constItems(f32)[ki * n + ni]);
            }
        }
    }
}

//! Local E2E test fixtures (migrated out of `zml/quantization/quantization.zig` per M3 F4).
const std = @import("std");

const stdx = @import("stdx");
const zml = @import("zml");

const DataType = zml.DataType;
const Quantization = zml.Quantization;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

pub const RequantizedWeight = struct {
    weight: Tensor,
    scale: Tensor,
    scheme: Quantization.Scheme,
};

pub const RequantizeTarget = union(enum) {
    fp8_per_channel,
    fp8_block256,
    fp8_block512,
};

fn isPackedFp4(scheme: ?Quantization.Scheme, weight_dtype: DataType) bool {
    return (scheme == .nvfp4 or scheme == .mxfp4) and (weight_dtype == .u8 or weight_dtype == .i8);
}

fn expandBlockScales(scale_f32: Tensor, target_shape: Shape, block_n: i64, block_k: i64) Tensor {
    stdx.debug.assert(target_shape.rank() == 2, "expandBlockScales expects rank-2 target shape, got {f}", .{target_shape});
    stdx.debug.assert(block_n > 0 and block_k > 0, "expandBlockScales expects positive block sizes, got {}, {}", .{ block_n, block_k });

    if (scale_f32.count() == 1) {
        return scale_f32.convert(.f32).asScalar().broad(target_shape.withDtype(.f32));
    }

    const n = target_shape.dim(0);
    const k = target_shape.dim(1);
    const expected_sn = std.math.divCeil(i64, n, block_n) catch unreachable;
    const expected_sk = std.math.divCeil(i64, k, block_k) catch unreachable;
    stdx.debug.assert(scale_f32.rank() == 2 and scale_f32.dim(0) == expected_sn and scale_f32.dim(1) == expected_sk, "expandBlockScales expected [{}, {}] scale for target {f}, got {f}", .{ expected_sn, expected_sk, target_shape, scale_f32.shape() });

    var expanded = scale_f32.convert(.f32);
    if (block_n > 1) {
        expanded = expanded.stutter1d(0, @intCast(block_n));
        if (expanded.dim(0) != n) {
            expanded = expanded.slice(0, .{ .start = 0, .end = n });
        }
    }
    if (block_k > 1) {
        expanded = expanded.stutter1d(1, @intCast(block_k));
        if (expanded.dim(1) != k) {
            expanded = expanded.slice(1, .{ .start = 0, .end = k });
        }
    }
    return expanded.withTags(target_shape.tags());
}

/// Dequantizes `weight` + `scale` (using `src_scheme`, e.g. `fp8_block128`, `fp8_block32`, `mxfp4`, or `null`/`bf16`)
/// in `.f32` and requantizes into `target` (falling back to `.fp8_per_channel` if `K < target bk`
/// or `K % target bk != 0` when `allow_per_channel_fallback` is true).
pub fn requantizeWeight(
    weight: Tensor,
    scale: ?Tensor,
    src_scheme: ?Quantization.Scheme,
    target: RequantizeTarget,
    allow_per_channel_fallback: bool,
) RequantizedWeight {
    stdx.debug.assert(weight.rank() == 2, "requantizeWeight expects rank-2 weight [N, K], got {f}", .{weight.shape()});

    const unpacked_weight: Tensor = if (isPackedFp4(src_scheme, weight.dtype())) blk: {
        const w_f4 = weight.bitCast(.f4e2m1);
        const w_shape = weight.shape().setDim(1, 2 * weight.dim(1)).withDtype(.f4e2m1);
        break :blk w_f4.reshape(w_shape);
    } else weight;

    const n = unpacked_weight.dim(0);
    const k = unpacked_weight.dim(1);
    const w_f32_shape = unpacked_weight.shape().withDtype(.f32);

    const w_f32: Tensor = if (src_scheme) |scheme| blk: {
        const s = scale orelse stdx.debug.panic("requantizeWeight expects non-null scale for scheme {s}", .{@tagName(scheme)});
        stdx.debug.assert(scheme.accepts(weight.shape(), s.shape()), "requantizeWeight scale {f} incompatible with weight {f} for scheme {s}", .{ s.shape(), weight.shape(), @tagName(scheme) });
        const w_base: Tensor = switch (scheme) {
            .fp8_block128 => if (unpacked_weight.dtype() == .f8e8m0) zml.quantization.decodeE8m0ToF32(unpacked_weight) else unpacked_weight.convert(.f32),
            else => unpacked_weight.convert(.f32),
        };
        const scale_expanded: Tensor = switch (scheme) {
            .fp8_per_tensor => s.convert(.f32).asScalar().broad(w_f32_shape),
            .fp8_per_channel => expandBlockScales(s.convert(.f32), w_f32_shape, 1, k),
            .fp8_block128 => expandBlockScales(s.convert(.f32), w_f32_shape, 128, 128),
            .fp8_block32 => expandBlockScales(
                if (s.dtype() == .f8e8m0 or s.dtype() == .u8) zml.quantization.decodeE8m0ToF32(s) else s.convert(.f32),
                w_f32_shape,
                32,
                32,
            ),
            .fp8_block256 => expandBlockScales(
                s.convert(.f32),
                w_f32_shape,
                if (s.dim(0) == n) 1 else 256,
                256,
            ),
            .fp8_block512 => expandBlockScales(
                s.convert(.f32),
                w_f32_shape,
                if (s.dim(0) == n) 1 else 512,
                512,
            ),
            .mxfp8, .mxfp4 => expandBlockScales(zml.quantization.decodeE8m0ToF32(s), w_f32_shape, 1, zml.quantization.mx_block_size),
            .nvfp4 => expandBlockScales(s.convert(.f32), w_f32_shape, 1, zml.quantization.nvfp4_block_size),
        };
        break :blk w_base.mul(scale_expanded);
    } else blk: {
        stdx.debug.assert(scale == null, "requantizeWeight expects null scale when src_scheme is null", .{});
        break :blk unpacked_weight.convert(.f32);
    };

    const effective_bk: i64, const out_scheme: Quantization.Scheme = switch (target) {
        .fp8_per_channel => .{ k, .fp8_per_channel },
        .fp8_block256 => if (k >= 256 and @mod(k, 256) == 0)
            .{ 256, .fp8_block256 }
        else if (allow_per_channel_fallback)
            .{ k, .fp8_per_channel }
        else
            stdx.debug.panic("requantizeWeight target fp8_block256 requires K divisible by 256, got K={}", .{k}),
        .fp8_block512 => if (k >= 512 and @mod(k, 512) == 0)
            .{ 512, .fp8_block512 }
        else if (allow_per_channel_fallback)
            .{ k, .fp8_per_channel }
        else
            stdx.debug.panic("requantizeWeight target fp8_block512 requires K divisible by 512, got K={}", .{k}),
    };

    const q = zml.quantization.quantizeBlockFp8(w_f32, 1, effective_bk, .f8e4m3fn, .f32);
    return .{
        .weight = q.values,
        .scale = q.scales,
        .scheme = out_scheme,
    };
}

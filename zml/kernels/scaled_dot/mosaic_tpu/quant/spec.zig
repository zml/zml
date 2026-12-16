//! Explicit TPU quantization specification replacing shape-ratio guessing.
const std = @import("std");

const stdx = @import("stdx");
const zml = @import("zml/core");
const quantization = @import("zml/quantization");

const DataType = zml.DataType;
const Quantization = quantization.Quantization;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

/// Logical element encoding of a quantized weight operand (independent of container packing).
pub const WeightEncoding = enum {
    f8e4m3fn,
    f8e5m2,
    f4e2m1,
    i8,
    i4,
    u4,

    pub fn bitWidth(self: WeightEncoding) u8 {
        return switch (self) {
            .f4e2m1, .i4, .u4 => 4,
            .f8e4m3fn, .f8e5m2, .i8 => 8,
        };
    }

    pub fn isFp4(self: WeightEncoding) bool {
        return self == .f4e2m1;
    }

    pub fn isFp8(self: WeightEncoding) bool {
        return self == .f8e4m3fn or self == .f8e5m2;
    }

    pub fn isInt(self: WeightEncoding) bool {
        return self == .i8 or self == .i4 or self == .u4;
    }
};

/// How sub-byte weights are stored in HBM along the contracting axis K.
pub const WeightPacking = enum {
    /// One logical element per tensor element (e.g. f8e4m3fn, i8, or native f4e2m1).
    unpacked,
    /// Two 4-bit elements packed per 8-bit element (u8/i8) along K; `rhs.dim(k) == K / 2`.
    /// Low nibble = even K index, high nibble = odd K index.
    packed_2x4_k,

    pub fn kFactor(self: WeightPacking) i64 {
        return switch (self) {
            .unpacked => 1,
            .packed_2x4_k => 2,
        };
    }
};

/// Logical scale coverage along `(K, N)`.
pub const ScaleGranularity = union(enum) {
    /// One scale per `(block_k, block_n)` block (e.g. (16, 1), (32, 1), (32, 32), (128, 128)).
    block: struct { block_k: i64, block_n: i64 },
    /// One scale per output channel N, constant across all K.
    per_channel,
    /// Single scalar scale for the entire weight tensor.
    per_tensor,

    pub fn isBlock(self: ScaleGranularity) bool {
        return self == .block;
    }

    pub fn blockK(self: ScaleGranularity, k_dim: i64) i64 {
        return switch (self) {
            .block => |b| b.block_k,
            .per_channel, .per_tensor => k_dim,
        };
    }

    pub fn blockN(self: ScaleGranularity, n_dim: i64) i64 {
        return switch (self) {
            .block => |b| b.block_n,
            .per_channel => 1,
            .per_tensor => n_dim,
        };
    }
};

/// Physical layout of `rhs_scale` in HBM (inferred internally on TPU; leaves
/// `Quantization.swizzled_scales: bool` completely untouched).
pub const ScaleLayout = enum {
    /// Logical unpadded grid matching operand axis order.
    plain,
    /// Pre-padded at load time for TPU sublane/lane alignment; logical block counts come from
    /// `ScaleGranularity` and weight dims, while `scale.dim(...)` holds the padded HBM extent.
    tpu_padded,
};

/// Activation quantization metadata for `lhs` / `lhs_scale`.
pub const ActivationSpec = union(enum) {
    /// Unquantized BF16 / F32 / F16 activations (`lhs_scale == null`).
    unquantized,
    /// Pre-quantized FP8 activations with one scale per `block_k` along K per row.
    block_k: struct {
        block_k: i64,
        scale_dtype: DataType,
    },
    /// Pre-quantized FP8 activations with one scale per row (`[B?, ..., 1]`).
    per_row: struct {
        scale_dtype: DataType,
    },
    /// Pre-quantized FP8 activations with a single scalar scale (`[]` or `[1]`).
    per_tensor: struct {
        scale_dtype: DataType,
    },

    pub fn isUnquantized(self: ActivationSpec) bool {
        return self == .unquantized;
    }

    pub fn blockK(self: ActivationSpec) ?i64 {
        return switch (self) {
            .block_k => |b| b.block_k,
            else => null,
        };
    }
};

/// Complete, unambiguous TPU quantization contract derived from `Quantization.Scheme`.
/// Eliminates all shape-ratio guessing in `scaled_dot/mosaic_tpu` and `moe/mosaic_tpu`.
pub const QuantSpec = struct {
    weight_encoding: WeightEncoding,
    weight_packing: WeightPacking = .unpacked,
    /// Semantic scale dtype (raw `.u8`/`.i8` MX/block32 scales normalize to `.f8e8m0`).
    scale_dtype: DataType,
    granularity: ScaleGranularity,
    scale_layout: ScaleLayout = .plain,
    /// True when `rhs` stores contracting axis K before output axis N (`[B?, K(/2), N]`).
    rhs_k_major: bool = false,
    /// True when `rhs_scale` stores K-block axis before N-block axis.
    scale_k_major: bool = false,
    /// Activation quantization metadata.
    activation: ActivationSpec = .unquantized,
    /// Whether an external scalar or per-channel (`[N]`) FP32 `post_scale` is fused in epilogue.
    has_post_scale: bool = false,

    pub fn logicalK(self: QuantSpec, rhs_k_dim: i64) i64 {
        return rhs_k_dim * self.weight_packing.kFactor();
    }

    pub fn semanticScaleDtype(scheme: Quantization.Scheme, raw_dt: DataType) DataType {
        if ((scheme.isMx() or scheme == .fp8_block32 or scheme == .fp8_block128) and (raw_dt == .u8 or raw_dt == .i8)) {
            return .f8e8m0;
        }
        return raw_dt;
    }

    /// Derives and validates a `QuantSpec` from an explicit `Quantization.Scheme` and concrete
    /// operand shapes/axes. Infers `.tpu_padded` when load-time scale padding is present.
    pub fn fromShapes(
        scheme: Quantization.Scheme,
        lhs_shape: Shape,
        rhs_shape: Shape,
        lhs_scale_shape: ?Shape,
        rhs_scale_shape: Shape,
        lhs_b: ?i64,
        rhs_b: ?i64,
        lhs_free: []const i64,
        lhs_k: i64,
        rhs_k: i64,
        rhs_n: i64,
        has_post_scale: bool,
    ) QuantSpec {
        const rhs_dt = rhs_shape.dtype();
        const is_packed_fp4 = (scheme == .nvfp4 or scheme == .mxfp4) and (rhs_dt == .u8 or rhs_dt == .i8);
        const weight_packing: WeightPacking = if (is_packed_fp4) .packed_2x4_k else .unpacked;
        const weight_encoding: WeightEncoding = switch (scheme) {
            .nvfp4, .mxfp4 => blk: {
                stdx.debug.assert(is_packed_fp4 or rhs_dt == .f4e2m1, "scaled_dot: scheme {t} requires packed u8/i8 or f4e2m1 rhs, got {f}", .{ scheme, rhs_shape });
                break :blk .f4e2m1;
            },
            .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block32, .fp8_block128 => switch (rhs_dt) {
                .f8e4m3fn => .f8e4m3fn,
                .f8e5m2 => .f8e5m2,
                else => stdx.debug.panic("scaled_dot: scheme {t} requires f8e4m3fn/f8e5m2 rhs, got {f}", .{ scheme, rhs_shape }),
            },
        };

        const granularity: ScaleGranularity = switch (scheme) {
            .nvfp4 => .{ .block = .{ .block_k = 16, .block_n = 1 } },
            .mxfp4, .mxfp8 => .{ .block = .{ .block_k = 32, .block_n = 1 } },
            .fp8_block32 => .{ .block = .{ .block_k = 32, .block_n = 32 } },
            .fp8_block128 => .{ .block = .{ .block_k = 128, .block_n = 128 } },
            .fp8_per_channel => .per_channel,
            .fp8_per_tensor => .per_tensor,
        };

        const k_dim = rhs_shape.dim(rhs_k) * weight_packing.kFactor();
        const n_dim = rhs_shape.dim(rhs_n);
        stdx.debug.assert(k_dim > 0 and n_dim > 0, "scaled_dot: expected positive N and K dims, got N={}, K={}", .{ n_dim, k_dim });
        stdx.debug.assert(lhs_shape.dim(lhs_k) == k_dim, "scaled_dot: lhs K={} != logical rhs K={}", .{ lhs_shape.dim(lhs_k), k_dim });

        const raw_rs_dt = rhs_scale_shape.dtype();
        const scale_dt = semanticScaleDtype(scheme, raw_rs_dt);
        validateScaleDtype(scheme, scale_dt);

        const rhs_k_major = rhs_k < rhs_n;
        var scale_layout: ScaleLayout = .plain;

        switch (granularity) {
            .block => |blk| {
                stdx.debug.assert(rhs_scale_shape.rank() == rhs_shape.rank(), "scaled_dot: block scheme {t} expects rhs_scale rank {} == rhs rank {}, got {f}", .{ scheme, rhs_scale_shape.rank(), rhs_shape.rank(), rhs_scale_shape });
                if (rhs_b) |rb| {
                    stdx.debug.assert(rhs_scale_shape.dim(rb) == rhs_shape.dim(rb) or rhs_scale_shape.dim(rb) == 1, "scaled_dot: rhs_scale batch dim {} does not match rhs batch dim {}", .{ rhs_scale_shape.dim(rb), rhs_shape.dim(rb) });
                }
                const rs_k = rhs_scale_shape.dim(rhs_k);
                const rs_n = rhs_scale_shape.dim(rhs_n);
                const exp_k = @divCeil(k_dim, blk.block_k);
                const exp_n = @divCeil(n_dim, blk.block_n);
                const k_padded = checkScaleAxis(rs_k, exp_k, axisShardCount(rhs_scale_shape, rhs_k), rhs_k_major, raw_rs_dt, true);
                const n_padded = checkScaleAxis(rs_n, exp_n, axisShardCount(rhs_scale_shape, rhs_n), rhs_k_major, raw_rs_dt, false);
                if (k_padded or n_padded) scale_layout = .tpu_padded;
            },
            .per_channel => {
                if (rhs_scale_shape.rank() == rhs_shape.rank()) {
                    if (rhs_b) |rb| {
                        stdx.debug.assert(rhs_scale_shape.dim(rb) == rhs_shape.dim(rb) or rhs_scale_shape.dim(rb) == 1, "scaled_dot: per_channel rhs_scale batch mismatch", .{});
                    }
                    stdx.debug.assert(rhs_scale_shape.dim(rhs_k) == 1, "scaled_dot: per_channel rhs_scale K dim must be 1, got {f}", .{rhs_scale_shape});
                    stdx.debug.assert(rhs_scale_shape.dim(rhs_n) == n_dim, "scaled_dot: per_channel rhs_scale N dim {} != N={}", .{ rhs_scale_shape.dim(rhs_n), n_dim });
                } else {
                    stdx.debug.assert(rhs_scale_shape.rank() == 1 and rhs_scale_shape.dim(0) == n_dim, "scaled_dot: per_channel rhs_scale must be [N] or rank-matched, got {f} for N={}", .{ rhs_scale_shape, n_dim });
                }
            },
            .per_tensor => {
                stdx.debug.assert(rhs_scale_shape.count() == 1, "scaled_dot: per_tensor rhs_scale must have 1 element, got {f}", .{rhs_scale_shape});
            },
        }

        const activation = deriveActivationSpec(granularity, lhs_shape, lhs_scale_shape, lhs_b, lhs_free, lhs_k, k_dim);

        return .{
            .weight_encoding = weight_encoding,
            .weight_packing = weight_packing,
            .scale_dtype = scale_dt,
            .granularity = granularity,
            .scale_layout = scale_layout,
            .rhs_k_major = rhs_k_major,
            .scale_k_major = rhs_k_major,
            .activation = activation,
            .has_post_scale = has_post_scale,
        };
    }

    pub fn fromTensors(
        scheme: Quantization.Scheme,
        lhs: Tensor,
        rhs: Tensor,
        lhs_scale: ?Tensor,
        rhs_scale: Tensor,
        lhs_b: ?i64,
        rhs_b: ?i64,
        lhs_free: []const i64,
        lhs_k: i64,
        rhs_k: i64,
        rhs_n: i64,
        has_post_scale: bool,
    ) QuantSpec {
        return fromShapes(
            scheme,
            lhs.shape(),
            rhs.shape(),
            if (lhs_scale) |ls| ls.shape() else null,
            rhs_scale.shape(),
            lhs_b,
            rhs_b,
            lhs_free,
            lhs_k,
            rhs_k,
            rhs_n,
            has_post_scale,
        );
    }
};

fn validateScaleDtype(scheme: Quantization.Scheme, scale_dt: DataType) void {
    const ok = switch (scheme) {
        .nvfp4 => scale_dt == .f8e4m3fn or scale_dt == .f32 or scale_dt == .bf16,
        .mxfp4, .mxfp8 => scale_dt == .f8e8m0,
        .fp8_block32, .fp8_block128 => scale_dt == .f8e8m0 or scale_dt == .bf16 or scale_dt == .f32,
        .fp8_per_channel, .fp8_per_tensor => scale_dt == .bf16 or scale_dt == .f32,
    };
    stdx.debug.assert(ok, "scaled_dot: unsupported scale dtype {t} for scheme {t}", .{ scale_dt, scheme });
}

fn axisShardCount(shape: Shape, ax: i64) i64 {
    const mesh = shape._sharding.mesh orelse return 1;
    const ma = shape.partition(@as(usize, @intCast(ax))).meshAxis() orelse return 1;
    return @intCast(mesh.grid.axis_sizes[ma]);
}

fn checkScaleAxis(actual: i64, expected: i64, shard_count: i64, k_major: bool, raw_dt: DataType, is_k_axis: bool) bool {
    if (actual == expected) return false;
    if (k_major) {
        const align_step: i64 = if (is_k_axis) switch (raw_dt) {
            .u8, .i8, .f8e8m0, .f8e4m3fn, .f8e5m2 => 32,
            .bf16, .f16 => 16,
            .f32 => 8,
            else => 1,
        } else 128;
        if (align_step > 1 and actual == std.mem.alignForwardAnyAlign(i64, expected, align_step)) {
            return true;
        }
        if (align_step > 1 and shard_count > 1 and @mod(expected, shard_count) == 0) {
            const local_expected = @divExact(expected, shard_count);
            if (actual == shard_count * std.mem.alignForwardAnyAlign(i64, local_expected, align_step)) {
                return true;
            }
        }
    }
    stdx.debug.panic(
        "scaled_dot: unexpected scale {s} dim {} (expected {} for {s} {t} scale)",
        .{ if (is_k_axis) "K" else "N", actual, expected, if (k_major) "K-major" else "N-major", raw_dt },
    );
}

fn deriveActivationSpec(
    granularity: ScaleGranularity,
    lhs_shape: Shape,
    lhs_scale_shape: ?Shape,
    lhs_b: ?i64,
    lhs_free: []const i64,
    lhs_k: i64,
    k_dim: i64,
) ActivationSpec {
    const lhs_dt = lhs_shape.dtype();
    const lhs_unquant = lhs_dt == .bf16 or lhs_dt == .f32 or lhs_dt == .f16;
    const lhs_fp8 = lhs_dt == .f8e4m3fn or lhs_dt == .f8e5m2;
    stdx.debug.assert(lhs_unquant or lhs_fp8, "scaled_dot: unsupported TPU lhs dtype {f}", .{lhs_shape});

    const ls = lhs_scale_shape orelse {
        if (lhs_unquant) return .unquantized;
        // FP8 lhs without explicit scale = unit per-tensor scale.
        return .{ .per_tensor = .{ .scale_dtype = .f32 } };
    };

    stdx.debug.assert(!lhs_unquant, "scaled_dot: TPU does not support lhs_scale with unquantized lhs {f}", .{lhs_shape});
    const ls_dt = ls.dtype();
    stdx.debug.assert(ls_dt == .f8e8m0 or ls_dt == .u8 or ls_dt == .bf16 or ls_dt == .f32, "scaled_dot: unsupported TPU lhs_scale dtype {f}", .{ls});
    const semantic_ls_dt: DataType = if (ls_dt == .u8) .f8e8m0 else ls_dt;

    const rank_matched = ls.rank() == lhs_shape.rank();
    const free_matched = rank_matched and blk: {
        if (lhs_b) |lb| {
            if (ls.dim(lb) != lhs_shape.dim(lb) and ls.dim(lb) != 1) break :blk false;
        }
        for (lhs_free) |l_ax| {
            if (ls.dim(l_ax) != lhs_shape.dim(l_ax)) break :blk false;
        }
        break :blk true;
    };

    if (granularity == .block and free_matched) {
        const blk = granularity.block;
        const ls_k = ls.dim(lhs_k);
        if ((blk.block_k == 32 or blk.block_k == 128) and ls_k == @divCeil(k_dim, blk.block_k)) {
            return .{ .block_k = .{ .block_k = blk.block_k, .scale_dtype = semantic_ls_dt } };
        }
        if (ls_k == @divCeil(k_dim, 32)) {
            return .{ .block_k = .{ .block_k = 32, .scale_dtype = semantic_ls_dt } };
        }
        if (ls_k == @divCeil(k_dim, 128)) {
            return .{ .block_k = .{ .block_k = 128, .scale_dtype = semantic_ls_dt } };
        }
        if (ls_k == 1) {
            return .{ .per_row = .{ .scale_dtype = semantic_ls_dt } };
        }
        stdx.debug.panic("scaled_dot: unsupported lhs_scale K dim {} for K={}", .{ ls_k, k_dim });
    }

    if (ls.count() == 1 and (!free_matched or lhs_free.len == 0 or (lhs_free.len == 1 and lhs_shape.dim(lhs_free[0]) == 1 and ls.dim(lhs_k) == 1))) {
        return .{ .per_tensor = .{ .scale_dtype = semantic_ls_dt } };
    }

    stdx.debug.assert(free_matched, "scaled_dot: lhs_scale {f} must match lhs {f} free/batch dims", .{ ls, lhs_shape });
    const ls_k = ls.dim(lhs_k);
    if (ls_k == 1) {
        return .{ .per_row = .{ .scale_dtype = semantic_ls_dt } };
    }
    if (ls_k == @divCeil(k_dim, 32)) {
        return .{ .block_k = .{ .block_k = 32, .scale_dtype = semantic_ls_dt } };
    }
    if (ls_k == @divCeil(k_dim, 128)) {
        return .{ .block_k = .{ .block_k = 128, .scale_dtype = semantic_ls_dt } };
    }
    stdx.debug.panic("scaled_dot: unsupported lhs_scale K dim {} for K={}", .{ ls_k, k_dim });
}

test "QuantSpec.fromShapes resolves padded collision shapes unambiguously" {
    // Collision 1: N = 128, fp8_block128 K-major with N-scales pre-padded 1 -> 128 (rs_n == N!).
    // Old shape guessing misclassified this as block_n = 1; QuantSpec knows block_n = 128.
    const lhs = Shape.init(.{ 16, 6144 }, .bf16);
    const rhs = Shape.init(.{ 6144, 128 }, .f8e4m3fn);
    const rs = Shape.init(.{ 48, 128 }, .f32);
    const sp = QuantSpec.fromShapes(.fp8_block128, lhs, rhs, null, rs, null, null, &.{0}, 1, 0, 1, false);
    try std.testing.expectEqual(WeightEncoding.f8e4m3fn, sp.weight_encoding);
    try std.testing.expectEqual(ScaleLayout.tpu_padded, sp.scale_layout);
    try std.testing.expectEqual(ScaleGranularity{ .block = .{ .block_k = 128, .block_n = 128 } }, sp.granularity);
    try std.testing.expect(sp.rhs_k_major);

    // Collision 2: K = 1024, fp8_block128 K-major with K-scales pre-padded 8 -> 8, vs fp8_block32 K = 512
    // where align32(512/128) = 32 == 512/16 (NVFP4 collision!).
    const lhs2 = Shape.init(.{ 16, 512 }, .bf16);
    const rhs2 = Shape.init(.{ 512, 256 }, .f8e4m3fn);
    const rs2 = Shape.init(.{ 32, 128 }, .u8);
    const sp2 = QuantSpec.fromShapes(.fp8_block32, lhs2, rhs2, null, rs2, null, null, &.{0}, 1, 0, 1, false);
    try std.testing.expectEqual(DataType.f8e8m0, sp2.scale_dtype);
    try std.testing.expectEqual(ScaleLayout.tpu_padded, sp2.scale_layout);
    try std.testing.expectEqual(ScaleGranularity{ .block = .{ .block_k = 32, .block_n = 32 } }, sp2.granularity);
}

test "QuantSpec.fromShapes supports packed FP4, per_channel, per_tensor, and FP8 activations" {
    // Packed NVFP4 K-major with native f8e4m3fn scales + post_scale.
    const lhs_nv = Shape.init(.{ 16, 2048 }, .bf16);
    const rhs_nv = Shape.init(.{ 1024, 4096 }, .i8);
    const rs_nv = Shape.init(.{ 128, 4096 }, .f8e4m3fn);
    const sp_nv = QuantSpec.fromShapes(.nvfp4, lhs_nv, rhs_nv, null, rs_nv, null, null, &.{0}, 1, 0, 1, true);
    try std.testing.expectEqual(WeightEncoding.f4e2m1, sp_nv.weight_encoding);
    try std.testing.expectEqual(WeightPacking.packed_2x4_k, sp_nv.weight_packing);
    try std.testing.expectEqual(@as(i64, 2048), sp_nv.logicalK(rhs_nv.dim(0)));
    try std.testing.expectEqual(DataType.f8e4m3fn, sp_nv.scale_dtype);
    try std.testing.expect(sp_nv.has_post_scale);

    // Per-channel FP8 A8W8 with per-row FP8 lhs_scale.
    const lhs_fp8 = Shape.init(.{ 64, 4096 }, .f8e4m3fn);
    const ls_row = Shape.init(.{ 64, 1 }, .f32);
    const rhs_pc = Shape.init(.{ 4096, 2048 }, .f8e4m3fn);
    const rs_pc = Shape.init(.{ 1, 2048 }, .f32);
    const sp_pc = QuantSpec.fromShapes(.fp8_per_channel, lhs_fp8, rhs_pc, ls_row, rs_pc, null, null, &.{0}, 1, 0, 1, false);
    try std.testing.expectEqual(ScaleGranularity.per_channel, sp_pc.granularity);
    try std.testing.expectEqual(ActivationSpec{ .per_row = .{ .scale_dtype = .f32 } }, sp_pc.activation);

    // Per-tensor FP8 A8W8 with scalar lhs_scale and [1, 1] rhs_scale.
    const ls_scalar = Shape.scalar(.f32);
    const rs_pt = Shape.init(.{ 1, 1 }, .f32);
    const sp_pt = QuantSpec.fromShapes(.fp8_per_tensor, lhs_fp8, rhs_pc, ls_scalar, rs_pt, null, null, &.{0}, 1, 0, 1, false);
    try std.testing.expectEqual(ScaleGranularity.per_tensor, sp_pt.granularity);
    // Short K = 128 pre-quantized fp8_block128 (ls_k == 1, including 1D lhs [128] with ls [1]).
    const lhs_1d = Shape.init(.{128}, .f8e4m3fn);
    const ls_1d = Shape.init(.{1}, .f32);
    const rhs_128 = Shape.init(.{ 128, 128 }, .f8e4m3fn);
    const rs_128 = Shape.init(.{ 1, 1 }, .f32);
    const sp_128 = QuantSpec.fromShapes(.fp8_block128, lhs_1d, rhs_128, ls_1d, rs_128, null, null, &.{}, 0, 1, 0, false);
    try std.testing.expectEqual(ActivationSpec{ .block_k = .{ .block_k = 128, .scale_dtype = .f32 } }, sp_128.activation);
}

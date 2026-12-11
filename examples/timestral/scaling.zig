const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const debug = @import("./debug.zig");
const assertTags = debug.assertTags;
const Tensor = zml.Tensor;

pub const CausalStatsOptions = struct {
    minimum_scale: f32,
    stabilize_with_global: bool,
    scale_factor_exponent: f32 = 10.0,
};

pub const LocationScales = struct {
    locations: Tensor,
    scales: Tensor,

    pub fn convert(self: LocationScales, to: zml.DataType) LocationScales {
        return .{
            .locations = self.locations.convert(to),
            .scales = self.scales.convert(to),
        };
    }
};

/// Causal running mean and std along the last axis (Welford form, in float64).
///
/// Returns means and scales Tensors, both shaped like `data`; position `t` uses
/// the observed values at positions `0..t` only.
/// Unobserved positions get zero weight.
/// The variance uses Bessel's correction and the standard deviation is clamped
/// to `minimum_scale` after the square root.
pub fn computeCausalStatistics(
    data: Tensor,
    mask: Tensor,
    opts: CausalStatsOptions,
    axis: anytype,
    dtype: zml.DataType,
) LocationScales {
    const one: Tensor = .scalar(1.0, dtype);
    const w = mask.convert(dtype);
    const x = data.convert(dtype);
    const weighted: Tensor = .mul(w, x);
    const cum_w = w.cumulativeSum(axis);
    const cum_x = weighted.cumulativeSum(axis);
    const denominator = cum_w.clampMin(one);
    const means: Tensor = .div(cum_x, denominator);
    const shifted = means.pad(0, .{ .time = Tensor.Pad{ .low = 1, .high = -1 } });
    const increment: Tensor = .mul(.mul(.sub(x, shifted), .sub(x, means)), w);
    const m2 = increment.cumulativeSum(axis);
    const variance: Tensor = .div(m2, Tensor.sub(denominator, one).clampMin(one));
    const scales = variance.sqrt().clampMin(.scalar(opts.minimum_scale, dtype));

    if (opts.stabilize_with_global) {
        stdx.debug.assert(false, "stabilize_with_global is not implemented", .{});
    }

    return .{
        .locations = means.convert(data.dtype()),
        .scales = scales.convert(data.dtype()),
    };
}

/// In the given dimension, repeat the last value over the whole axis.
pub fn broadcastLast(x: Tensor, axis: anytype) Tensor {
    const n = x.dim(axis);
    const last = x.slice(axis, .{ .start = n - 1 });
    return last.broad(x.shape());
}

/// Element-wise inverse hyperbolic sine (StableHLO has no asinh op).
///
/// Uses asinh(x) = sign(x) * log1p(|x| + x² / (1 + sqrt(1 + x²))), which avoids the
/// cancellation of log(x + sqrt(x² + 1)) for negative x and stays accurate near 0.
/// For |x| > 1/sqrt(eps), x² would overflow, so use asinh(x) ≈ sign(x) * (log|x| + ln 2).
pub fn asinh(x: Tensor) Tensor {
    const dtype = x.dtype();
    const a = x.abs();
    const a2: Tensor = .mul(a, a);
    const small = Tensor.add(a, .div(a2, a2.addConstant(1).sqrt().addConstant(1))).log1p();
    const large = a.log().addConstant(std.math.ln2);
    const threshold: f64 = 1.0 / @sqrt(@as(f64, std.math.floatEps(f32)));
    const is_large = a.cmp(.GT, .scalar(threshold, dtype));
    return .mul(x.sign(), is_large.select(large, small));
}

/// Element-wise hyperbolic sine (StableHLO has no sinh op).
///
/// Uses sinh(x) = (expm1(x) - expm1(-x)) / 2: the two terms have opposite signs, so
/// unlike (exp(x) - exp(-x)) / 2 there is no cancellation near 0.
/// Overflows to ±inf for |x| > ln(max float), slightly earlier than the true sinh.
pub fn sinh(x: Tensor) Tensor {
    return Tensor.sub(x.exponentialMinusOne(), x.negate().exponentialMinusOne()).scale(0.5);
}

/// Scaling function we precomputed scales and locations.
///
/// Computes `asinh((data - loc) / scale)` on observed positions, unobserved positions become 0.
pub fn scaleByAffineAsinh(
    data: Tensor,
    mask: Tensor,
    stats: LocationScales,
    use_asinh: bool,
) Tensor {
    const dtype = data.dtype();
    const eps: zml.DataType.Value = switch (dtype) {
        .f32 => .init(.f32, std.math.floatEps(f32)),
        .f64 => .init(.f64, std.math.floatEps(f64)),
        else => stdx.debug.panic("scaleByAffineAsinh only supports f32 and f64, got {}", .{dtype}),
    };

    var scaled: Tensor = .div(.sub(data, stats.locations), stats.scales.clampMin(.constant(eps)));
    scaled = mask.select(scaled, .scalar(0, dtype));
    if (use_asinh) {
        // Unobserved positions are already 0 and asinh(0) = 0, so no extra masking is needed.
        scaled = asinh(scaled);
    }
    return scaled;
}

/// Inverse of the `asinh` scaling with `sinh(x) * scale + loc`.
pub fn invertAffineAsinh(x: Tensor, stats: LocationScales, use_asinh: bool) Tensor {
    const y = if (use_asinh) sinh(x) else x;
    return .add(.mul(y, stats.scales), stats.locations);
}

/// Map +/-inf (a sinh overflow) to the nearest finite value along the last axis.
///
/// A position whose whole last axis is non-finitegf becomes 0. NaN is left untouched so
/// that real instability still surfaces downstream.
pub fn clampNonFiniteAlongAxis(vals: Tensor, axis: anytype) Tensor {
    const dtype = vals.dtype();
    const shape = vals.shape();
    const pos_inf: Tensor = .constant(dtype.maxValue());
    const neg_inf: Tensor = .constant(dtype.minValue());
    const zero: Tensor = .constant(dtype.zero());

    const is_pos_inf: Tensor = .cmp(vals, .EQ, pos_inf);
    const is_neg_inf: Tensor = .cmp(vals, .EQ, neg_inf);
    const is_finite = vals.isFinite();

    const max = is_finite.select(vals, neg_inf).max(axis).broad(shape);
    const min = is_finite.select(vals, pos_inf).min(axis).broad(shape);

    const clamped = is_pos_inf.select(max, is_neg_inf.select(min, vals));

    return clamped.isFinite().select(clamped, zero);
}

/// Per-patch `(loc, scale)` of a decoded block in the advancing refine frame, in float64.
///
/// Horizon patch `j` is normalized with the statistics of the observed context plus the
/// block's medians of patches `0..j-1`, each median denormalized in its own frame before
/// it is folded in. With perfect medians this is causal per-patch normalization of the true
/// series. The statistics are float64 Welford states, accumulated exactly as in training.
/// The reduced `.patch_time` axis is kept with dim 1 internally, so `x[:, None]` is plain broadcasting.
///
/// Args:
///     context: block context, `.time` a multiple of the patch size.
///     observation_mask: observed positions of `context`.
///     sinh_median: the block's median in the last context patch's
///         frame with the asinh undone, `(median - loc) / scale`.
///     minimum_scale: Scale floor.
pub fn advancingBlockFrames(
    context: Tensor,
    observation_mask: Tensor,
    sinh_median: Tensor,
    minimum_scale: f32,
    dtype: zml.DataType,
) LocationScales {
    assertTags(context, .{ .row, .time });
    assertTags(observation_mask, .{ .row, .time });
    assertTags(sinh_median, .{ .row, .token, .patch_time });

    const zero: Tensor = .scalar(0, dtype);
    const one: Tensor = .scalar(1, dtype);

    // r, n_pred, ps = sinh_median.shape
    const n_pred = sinh_median.dim(.token);
    const ps = sinh_median.dim(.patch_time);

    // blank = sinh_median.new_zeros(r, n_pred, ps)
    const blank: Tensor = .zeroes(sinh_median.shape().withDtype(dtype));

    const ctx = context.convert(dtype).splitAxis(.time, .{ .token = .auto, .patch_time = ps });
    const mask = observation_mask.convert(dtype).splitAxis(.time, .{ .token = .auto, .patch_time = ps });
    stdx.debug.assert(
        ctx.shape().setDim(.token, n_pred).eqlWithTags(blank.shape()),
        "context split in patches {f} does not match sinh_median {f}",
        .{ ctx.shape(), sinh_median.shape() },
    );

    var state = contextWelford(ctx, mask, n_pred, .linear);

    // medians are clamped relative to the context mean, so a large level survives
    const offset = state.mean;
    const clip: f64 = @sqrt(@as(f64, std.math.floatMax(f32))) / 1e3;
    const median = sinh_median.convert(dtype);
    // Patch size is always 32 in practice, otherwise increase or allocate dynamically.
    const max_patch_size = 32;
    stdx.debug.assert(n_pred <= max_patch_size, "Violated developer assumption", .{});
    var locs: stdx.BoundedArray(Tensor, max_patch_size) = .empty;
    var scales: stdx.BoundedArray(Tensor, max_patch_size) = .empty;

    var h: i64 = 0;
    while (h < n_pred) : (h += 1) {
        const variance = Tensor.div(state.m2, Tensor.sub(state.w, one).clampMin(one)).clampMin(zero);
        const scale = variance.sqrt().clampMin(.scalar(minimum_scale, dtype));
        locs.appendAssumeCapacity(state.mean);
        scales.appendAssumeCapacity(scale);
        const median_h = median.slice(.token, .{ .start = h, .end = h + 1 });
        const shifted: Tensor = .sub(.add(.mul(median_h, scale), state.mean), offset);
        const clipped = shifted.clamp(.scalar(-clip, dtype), .scalar(clip, dtype));
        const folded: Tensor = .add(clipped, offset);
        const b_mean = folded.mean(.patch_time);
        const b_centered: Tensor = .sub(folded, b_mean);
        const b_m2 = Tensor.mul(b_centered, b_centered).sum(.patch_time);
        state = welfordCombine(state, .{
            .w = Tensor.scalar(ps, dtype).broad(state.w.shape()),
            .mean = b_mean,
            .m2 = b_m2,
        });
    }
    const result: LocationScales = .{
        .locations = Tensor.concatenate(locs.slice(), .token).squeeze(.patch_time),
        .scales = Tensor.concatenate(scales.slice(), .token).squeeze(.patch_time),
    };
    assertTags(result.locations, .{ .row, .token });
    assertTags(result.scales, .{ .row, .token });
    return result;
}

const WelfordImpl = enum {
    scan,
    tree,
    linear,
};

/// Canonical state for Welford
const WelfordState = struct {
    w: Tensor,
    mean: Tensor,
    m2: Tensor,
};

/// Welford state of the whole time series in the past context.
///
/// The state is then used over the horizon in `advancingBlockFrames` to rescale the block forecast.
/// The implementation exist, given that only the Welford state of the last patch of the context
/// is used:
///   - scan: a translation of the original author code. It does compute the state for all patches
///     before throwing most of it away. Most likely this was intended for training and reused as
///     such for inference (training code is not public).
///   - tree: the same computation but only for the last time step. Should be bit-identical to the
///     scan implementation.
///   - linear: A stable linear computation of mean and related Welford statistics that should be
///     more GPU friendly. Works in practice iven that anyways we have a lot of other difference
///     (different compute kernels, different hardware).
fn contextWelford(ctx: Tensor, mask: Tensor, horizon_patches: i64, impl: WelfordImpl) WelfordState {
    assertTags(ctx, .{ .row, .token, .patch_time });
    assertTags(mask, .{ .row, .token, .patch_time });

    return switch (impl) {
        // Only the scan's state at the last context patch is used: reduce it as a tree.
        // The horizon patches are not computed, they only set the scan length.
        .tree => reduceWelford(patchWelfordStates(ctx, mask), .token, ctx.dim(.token) + horizon_patches),
        // Plain reductions over the whole context: not bit-exact with the training merge order.
        .linear => fullWelford(ctx, mask),
        .scan => blk: {
            // Per-patch moments of the context, scanned together with the zero-weight horizon patches.
            const blank: Tensor = .zeroes(ctx.shape().setDim(.token, horizon_patches));
            const values: Tensor = .concatenate(&.{ ctx, blank }, .token);
            const weights: Tensor = .concatenate(&.{ mask, blank }, .token);
            const scanned = cumulativeWelford(patchWelfordStates(values, weights), .token);
            const last_start = values.dim(.token) - horizon_patches - 1;
            const last: Tensor.Slice = .{ .start = last_start, .end = last_start + 1 };
            break :blk .{
                .w = scanned.w.slice(.token, last),
                .mean = scanned.mean.slice(.token, last),
                .m2 = scanned.m2.slice(.token, last),
            };
        },
    };
}

/// Merge two Welford states element-wise; `(0, 0, 0)` is the identity.
fn welfordCombine(s1: WelfordState, s2: WelfordState) WelfordState {
    const dtype = s1.w.dtype();
    const tiny: f64 = switch (dtype) {
        .f32 => std.math.floatMin(f32),
        .f64 => std.math.floatMin(f64),
        else => stdx.debug.panic("welfordCombine only supports f32 and f64, got {}", .{dtype}),
    };
    const zero: Tensor = .scalar(0, dtype);

    const w: Tensor = .add(s1.w, s2.w);
    const w_safe = w.clampMin(.scalar(tiny, dtype));
    const delta: Tensor = .sub(s2.mean, s1.mean);
    const mean: Tensor = .add(s1.mean, .div(.mul(delta, s2.w), w_safe));
    const correction: Tensor = .div(.mul(.mul(.mul(delta, delta), s1.w), s2.w), w_safe);
    const m2: Tensor = .add(.add(s1.m2, s2.m2), correction);
    const is_zero: Tensor = .cmp(w, .EQ, zero);
    return .{
        .w = w,
        .mean = is_zero.select(zero, mean),
        .m2 = is_zero.select(zero, m2),
    };
}

/// Inclusive prefix scan of Welford states (Hillis-Steele, `log2(N)` merges).
fn cumulativeWelford(state: WelfordState, axis: anytype) WelfordState {
    const ax = state.w.axis(axis);
    const n = state.w.dim(axis);

    var right = state;
    var d: i64 = 1;
    // Unrolling the full compute graph
    while (d < n) : (d *= 2) {
        var paddings: [zml.constants.MAX_RANK]zml.Tensor.Pad = @splat(.{});
        paddings[ax] = .{ .low = d };
        const pad = paddings[0..state.w.rank()];

        const left: WelfordState = .{
            .w = right.w.slice(ax, .{ .end = n - d }).pad(0, pad),
            .mean = right.mean.slice(ax, .{ .end = n - d }).pad(0, pad),
            .m2 = right.m2.slice(ax, .{ .end = n - d }).pad(0, pad),
        };
        right = welfordCombine(left, right);
    }
    return right;
}

/// Last element of the inclusive Hillis-Steele scan over `scan_len` states, computed as a
/// pairwise tree. It is bit-exact with `cumulativeWelford(state)[last]` when the scan has
/// length `scan_len`: the states are left-padded with zeros up to `2^⌈log2 scan_len⌉`.
/// The reduced axis is kept with dim 1.
fn reduceWelford(state: WelfordState, axis: anytype, scan_len: i64) WelfordState {
    const ax = state.w.axis(axis);
    const levels: u6 = @intCast(std.math.log2_int_ceil(u64, @intCast(scan_len)));

    var paddings: [zml.constants.MAX_RANK]zml.Tensor.Pad = @splat(.{});
    paddings[ax] = .{ .low = (@as(i64, 1) << levels) - state.w.dim(ax) };
    const pad = paddings[0..state.w.rank()];

    var s: WelfordState = .{
        .w = state.w.pad(0, pad),
        .mean = state.mean.pad(0, pad),
        .m2 = state.m2.pad(0, pad),
    };
    const even: Tensor.Slice = .{ .start = 0, .step = 2 };
    const odd: Tensor.Slice = .{ .start = 1, .step = 2 };
    for (0..levels) |_| {
        s = welfordCombine(
            .{ .w = s.w.slice(ax, even), .mean = s.mean.slice(ax, even), .m2 = s.m2.slice(ax, even) },
            .{ .w = s.w.slice(ax, odd), .mean = s.mean.slice(ax, odd), .m2 = s.m2.slice(ax, odd) },
        );
    }
    return s;
}

/// Per-patch Welford states (two-pass within each patch), reduced along `.patch_time` kept with dim 1.
fn patchWelfordStates(values: Tensor, weights: Tensor) WelfordState {
    const dtype = values.dtype();
    const zero: Tensor = .scalar(0, dtype);
    const one: Tensor = .scalar(1, dtype);
    const cnt = weights.sum(.patch_time);
    const mean: Tensor = .div(Tensor.mul(values, weights).sum(.patch_time), cnt.clampMin(one));
    const centered: Tensor = .sub(values, mean);
    const m2 = Tensor.mul(weights, .mul(centered, centered)).sum(.patch_time);
    const is_zero: Tensor = .cmp(cnt, .EQ, zero);
    return .{
        .w = cnt,
        .mean = is_zero.select(zero, mean),
        .m2 = is_zero.select(zero, m2),
    };
}

/// Welford state of all values, as plain two-pass reductions over `.token` and `.patch_time`.
/// Both axes are kept with dim 1. Same statistics as merging the per-patch states, up to rounding.
fn fullWelford(values: Tensor, weights: Tensor) WelfordState {
    const dtype = values.dtype();
    const zero: Tensor = .scalar(0, dtype);
    const one: Tensor = .scalar(1, dtype);
    const cnt = weights.sum(.token).sum(.patch_time);
    const mean: Tensor = .div(Tensor.mul(values, weights).sum(.token).sum(.patch_time), cnt.clampMin(one));
    const centered: Tensor = .sub(values, mean);
    const m2 = Tensor.mul(weights, .mul(centered, centered)).sum(.token).sum(.patch_time);
    const is_zero: Tensor = .cmp(cnt, .EQ, zero);
    return .{
        .w = cnt,
        .mean = is_zero.select(zero, mean),
        .m2 = is_zero.select(zero, m2),
    };
}

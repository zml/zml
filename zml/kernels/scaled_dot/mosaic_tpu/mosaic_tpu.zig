//! Mosaic TPU W8A16 lowering for `zml/kernels/scaled_dot`.
//!
//! Handles block-32 and block-128 FP8 weights (`fp8_block32`, `mxfp8`, `fp8_block128`)
//! with unquantized BF16/F32/F16 activations or pre-quantized FP8 activations (`block_k` 32 or 128).
//! Sharded operands are wrapped in `zml.ops.manualComputation` on the dimensions whose shards
//! keep whole scale blocks (reducing across `K` in F32 when the contracting axis is sharded).
const std = @import("std");

const constants = @import("zml/constants");
const stdx = @import("stdx");
const zml = @import("zml/core");

pub const plan = @import("plan.zig");
pub const w8a16 = @import("w8a16.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const DataType = zml.DataType;
const Logical = zml.Sharding.Partitioning.Logical;
const Mesh = zml.Mesh;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);

/// Axes of a `zml.nn.scaledDot`, as `dot_general` dimension numbers.
pub const DotAxes = struct {
    lhs_batching: []const i64,
    rhs_batching: []const i64,
    lhs_contracting: []const i64,
    rhs_contracting: []const i64,
};

/// Lowers `zml.nn.scaledDot` on TPU via Mosaic TPU W8A16.
/// Panics if the target TPU, operand dtypes, scale layout, or sharding is unsupported.
pub fn call(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    result: Shape,
    axes: DotAxes,
) Tensor {
    const cap = currentCapability();
    stdx.debug.assert(plan.supportsW8A16(cap), "scaled_dot: TPU capability {t} is not supported by Mosaic W8A16", .{cap});
    const layout = Layout.init(lhs, rhs, axes);
    const scales = classify(lhs, rhs, lhs_scale, rhs_scale, layout);

    // Inside a `manualComputation` the operands are already local.
    if (zml.Compiler.current().manual_computation_depth > 0) {
        return runLocal(cap, lhs, rhs, lhs_scale, rhs_scale, result, layout, scales);
    }

    const maybe_mesh = findActiveMesh(&.{ lhs, rhs, lhs_scale, rhs_scale });
    const mesh = maybe_mesh orelse return runLocal(cap, lhs, rhs, lhs_scale, rhs_scale, result, layout, scales);
    if (mesh.numDevices() <= 1) return runLocal(cap, lhs, rhs, lhs_scale, rhs_scale, result, layout, scales);

    return runSharded(cap, mesh, lhs, rhs, lhs_scale, rhs_scale, result, layout, scales);
}

fn currentCapability() Capability {
    const platform = zml.Compiler.current().platform;
    return if (platform.target == .tpu) zml.platform.tpu.computeCapability(platform) else .v7x;
}

/// Canonical axis roles for a W8A16 dot: at most one batch axis, one contracting axis,
/// one RHS free axis (`N`), and zero or more LHS free axes (flattened into `M`).
const Layout = struct {
    lhs_b: ?i64,
    rhs_b: ?i64,
    lhs_free: Axes,
    rhs_n: i64,
    lhs_k: i64,
    rhs_k: i64,

    fn init(lhs: Tensor, rhs: Tensor, axes: DotAxes) Layout {
        stdx.debug.assert(axes.lhs_contracting.len == 1 and axes.rhs_contracting.len == 1, "scaled_dot: TPU W8A16 requires 1 contracting axis, got {} and {}", .{ axes.lhs_contracting.len, axes.rhs_contracting.len });
        stdx.debug.assert(axes.lhs_batching.len <= 1 and axes.rhs_batching.len == axes.lhs_batching.len, "scaled_dot: TPU W8A16 supports at most 1 batch axis, got {} and {}", .{ axes.lhs_batching.len, axes.rhs_batching.len });

        const lhs_b: ?i64 = if (axes.lhs_batching.len == 1) axes.lhs_batching[0] else null;
        const rhs_b: ?i64 = if (axes.rhs_batching.len == 1) axes.rhs_batching[0] else null;
        const lhs_k = axes.lhs_contracting[0];
        const rhs_k = axes.rhs_contracting[0];

        var rhs_n: ?i64 = null;
        for (0..rhs.rank()) |ax| {
            const i: i64 = @intCast(ax);
            if (i == rhs_k or (rhs_b != null and i == rhs_b.?)) continue;
            stdx.debug.assert(rhs_n == null, "scaled_dot: TPU W8A16 requires exactly 1 RHS free axis, got rhs {f}", .{rhs});
            rhs_n = i;
        }
        const rn = rhs_n orelse stdx.debug.panic("scaled_dot: TPU W8A16 requires 1 RHS free axis, got rhs {f}", .{rhs});

        var lhs_free: Axes = .empty;
        for (0..lhs.rank()) |ax| {
            const i: i64 = @intCast(ax);
            if (i == lhs_k or (lhs_b != null and i == lhs_b.?)) continue;
            lhs_free.appendAssumeCapacity(i);
        }

        return .{
            .lhs_b = lhs_b,
            .rhs_b = rhs_b,
            .lhs_free = lhs_free,
            .rhs_n = rn,
            .lhs_k = lhs_k,
            .rhs_k = rhs_k,
        };
    }

    fn lhsPerm(self: Layout) Axes {
        var res: Axes = .empty;
        if (self.lhs_b) |b| res.appendAssumeCapacity(b);
        res.appendSliceAssumeCapacity(self.lhs_free.constSlice());
        res.appendAssumeCapacity(self.lhs_k);
        return res;
    }

    fn rhsPerm(self: Layout, k_major: bool) Axes {
        var res: Axes = .empty;
        if (self.rhs_b) |b| res.appendAssumeCapacity(b);
        if (k_major) {
            res.appendAssumeCapacity(self.rhs_k);
            res.appendAssumeCapacity(self.rhs_n);
        } else {
            res.appendAssumeCapacity(self.rhs_n);
            res.appendAssumeCapacity(self.rhs_k);
        }
        return res;
    }
};

const Scales = struct {
    block_n: i64,
    block_k: i64,
    lhs_block_k: ?i64,
    lhs_unquant: bool,
};

fn isSupportedScaleDtype(dt: DataType) bool {
    return dt == .f8e8m0 or dt == .u8 or dt == .bf16 or dt == .f32;
}

fn matchBlockK(k_dim: i64, scale_k: i64, rhs_k_major: bool, scale_dt: DataType) i64 {
    if (scale_k == @divCeil(k_dim, 32)) return 32;
    if (scale_k == @divCeil(k_dim, 128)) return 128;
    if (rhs_k_major and (scale_dt == .u8 or scale_dt == .f8e8m0 or scale_dt == .f32)) {
        const k_align: i64 = if (scale_dt == .f32) 8 else 32;
        if (scale_k == std.mem.alignForward(i64, @divCeil(k_dim, 32), k_align)) return 32;
        if (scale_k == std.mem.alignForward(i64, @divCeil(k_dim, 128), k_align)) return 128;
    }
    stdx.debug.panic("scaled_dot: TPU W8A16 requires block_k of 32 or 128, got k={} with scale_k={}", .{ k_dim, scale_k });
}

/// Validates and classifies block-32 / block-128 FP8 weights with BF16/F32/F16 or FP8 activations.
fn classify(lhs: Tensor, rhs: Tensor, lhs_scale: ?Tensor, rhs_scale: Tensor, layout: Layout) Scales {
    const k_dim = rhs.dim(layout.rhs_k);
    const n_dim = rhs.dim(layout.rhs_n);
    stdx.debug.assert(k_dim > 0 and n_dim > 0, "scaled_dot: expected positive N and K dims, got N={}, K={}", .{ n_dim, k_dim });
    stdx.debug.assert(rhs.dtype() == .f8e4m3fn or rhs.dtype() == .f8e5m2, "scaled_dot: TPU W8A16 requires FP8 rhs, got {f}", .{rhs});
    stdx.debug.assert(rhs_scale.rank() == rhs.rank() and isSupportedScaleDtype(rhs_scale.dtype()), "scaled_dot: unsupported TPU W8A16 rhs_scale {f} for rhs {f}", .{ rhs_scale, rhs });
    if (layout.rhs_b) |rb| {
        stdx.debug.assert(rhs_scale.dim(rb) == rhs.dim(rb) or rhs_scale.dim(rb) == 1, "scaled_dot: rhs_scale batch dim {} does not match rhs batch dim {}", .{ rhs_scale.dim(rb), rhs.dim(rb) });
    }

    const k_major = layout.rhs_k < layout.rhs_n;
    const block_k = matchBlockK(k_dim, rhs_scale.dim(layout.rhs_k), k_major, rhs_scale.dtype());
    const rs_n = rhs_scale.dim(layout.rhs_n);
    const expected_n_s = @divCeil(n_dim, block_k);
    const padded_n_s = std.mem.alignForward(i64, expected_n_s, 128);
    const block_n: i64 = if (rs_n == n_dim)
        1
    else if (rs_n == expected_n_s or (k_major and (rhs_scale.dtype() == .u8 or rhs_scale.dtype() == .f8e8m0 or rhs_scale.dtype() == .f32) and rs_n == padded_n_s))
        block_k
    else
        stdx.debug.panic("scaled_dot: unsupported TPU W8A16 rhs_scale N dim {} for N={} (block_k={})", .{ rs_n, n_dim, block_k });

    const lhs_dt = lhs.dtype();
    const lhs_unquant = lhs_dt == .bf16 or lhs_dt == .f32 or lhs_dt == .f16;
    const lhs_fp8 = lhs_dt == .f8e4m3fn or lhs_dt == .f8e5m2;
    stdx.debug.assert(lhs_unquant or lhs_fp8, "scaled_dot: unsupported TPU W8A16 lhs dtype {f}", .{lhs});

    var lhs_block_k: ?i64 = null;
    if (lhs_scale) |ls| {
        stdx.debug.assert(!lhs_unquant, "scaled_dot: TPU W8A16 does not support lhs_scale with unquantized lhs {f}", .{lhs});
        stdx.debug.assert(ls.rank() == lhs.rank() and isSupportedScaleDtype(ls.dtype()), "scaled_dot: unsupported TPU W8A16 lhs_scale {f} for lhs {f}", .{ ls, lhs });
        if (layout.lhs_b) |lb| {
            stdx.debug.assert(ls.dim(lb) == lhs.dim(lb) or ls.dim(lb) == 1, "scaled_dot: lhs_scale batch dim {} does not match lhs batch dim {}", .{ ls.dim(lb), lhs.dim(lb) });
        }
        for (layout.lhs_free.constSlice()) |l_ax| {
            stdx.debug.assert(ls.dim(l_ax) == lhs.dim(l_ax), "scaled_dot: TPU W8A16 requires per-row lhs_scale, got {f} for lhs {f}", .{ ls, lhs });
        }
        lhs_block_k = matchBlockK(k_dim, ls.dim(layout.lhs_k), false, ls.dtype());
    }

    return .{
        .block_n = block_n,
        .block_k = block_k,
        .lhs_block_k = lhs_block_k,
        .lhs_unquant = lhs_unquant,
    };
}

/// Wraps `runLocal` in `zml.ops.manualComputation`, preserving every sharded dim that keeps
/// whole scale blocks and all-reducing in F32 when `K` is sharded.
fn runSharded(
    cap: Capability,
    mesh: *const Mesh,
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    result: Shape,
    layout: Layout,
    scales: Scales,
) Tensor {
    const lhs_free = layout.lhs_free.constSlice();
    const k_dim = rhs.dim(layout.rhs_k);
    const n_dim = rhs.dim(layout.rhs_n);

    var b_ax: ?u3 = if (layout.lhs_b) |lb| blk: {
        const rb = layout.rhs_b.?;
        const ax = mergeMeshAxes(&.{ meshAxis(lhs, lb), meshAxis(rhs, rb), meshAxis(lhs_scale, lb), meshAxis(rhs_scale, rb) }) orelse break :blk null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p <= 1 or @mod(lhs.dim(lb), p) != 0) break :blk null;
        if (rhs.dim(rb) != 1 and @mod(rhs.dim(rb), p) != 0) break :blk null;
        if (rhs_scale.dim(rb) != 1 and @mod(rhs_scale.dim(rb), p) != 0) break :blk null;
        if (lhs_scale) |ls| {
            if (ls.dim(lb) != 1 and @mod(ls.dim(lb), p) != 0) break :blk null;
        }
        break :blk ax;
    } else null;

    var m_axes: [constants.MAX_RANK]?u3 = @splat(null);
    for (lhs_free, 0..) |l_ax, i| {
        const ax = mergeMeshAxes(&.{ meshAxis(lhs, l_ax), meshAxis(lhs_scale, l_ax) }) orelse continue;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p > 1 and @mod(lhs.dim(l_ax), p) == 0) m_axes[i] = ax;
    }

    var n_ax: ?u3 = blk: {
        const ax = mergeMeshAxes(&.{ meshAxis(rhs, layout.rhs_n), meshAxis(rhs_scale, layout.rhs_n) }) orelse break :blk null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        const rs_n = rhs_scale.dim(layout.rhs_n);
        if (p <= 1 or @mod(n_dim, p) != 0 or @mod(rs_n, p) != 0 or @mod(@divExact(n_dim, p), scales.block_n) != 0) {
            break :blk null;
        }
        break :blk ax;
    };

    var k_ax: ?u3 = blk: {
        const ax = mergeMeshAxes(&.{
            meshAxis(lhs, layout.lhs_k),
            meshAxis(rhs, layout.rhs_k),
            meshAxis(lhs_scale, layout.lhs_k),
            meshAxis(rhs_scale, layout.rhs_k),
        }) orelse break :blk null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p <= 1 or @mod(k_dim, p * scales.block_k) != 0 or @mod(rhs_scale.dim(layout.rhs_k), p) != 0) {
            break :blk null;
        }
        if (scales.lhs_block_k) |lbk| {
            if (@mod(k_dim, p * lbk) != 0 or @mod(lhs_scale.?.dim(layout.lhs_k), p) != 0) break :blk null;
        }
        break :blk ax;
    };

    // Each mesh axis shards at most one output dim (in B, M, N order), or K if unused by outputs.
    var used_mask: u16 = 0;
    claimMeshAxis(&b_ax, &used_mask);
    for (m_axes[0..lhs_free.len]) |*ax| claimMeshAxis(ax, &used_mask);
    claimMeshAxis(&n_ax, &used_mask);
    claimMeshAxis(&k_ax, &used_mask);
    stdx.debug.assert(used_mask != 0, "scaled_dot: TPU W8A16 cannot preserve block-aligned sharding for lhs {f}, rhs {f}, rhs_scale {f}", .{ lhs, rhs, rhs_scale });

    var lhs_spec: Logical = .replicated;
    var rhs_spec: Logical = .replicated;
    var rs_spec: Logical = .replicated;
    var ls_spec: Logical = .replicated;
    var out_spec: Logical = .replicated;

    const batch_rank: usize = @intFromBool(layout.lhs_b != null);
    if (b_ax) |ax| {
        const lb = layout.lhs_b.?;
        const rb = layout.rhs_b.?;
        addLogicalAxis(&lhs_spec, @intCast(lb), mesh, ax);
        if (rhs.dim(rb) > 1) addLogicalAxis(&rhs_spec, @intCast(rb), mesh, ax);
        if (rhs_scale.dim(rb) > 1) addLogicalAxis(&rs_spec, @intCast(rb), mesh, ax);
        if (lhs_scale) |ls| {
            if (ls.dim(lb) > 1) addLogicalAxis(&ls_spec, @intCast(lb), mesh, ax);
        }
        addLogicalAxis(&out_spec, 0, mesh, ax);
    }
    for (lhs_free, 0..) |l_ax, i| {
        const ax = m_axes[i] orelse continue;
        addLogicalAxis(&lhs_spec, @intCast(l_ax), mesh, ax);
        if (lhs_scale != null) addLogicalAxis(&ls_spec, @intCast(l_ax), mesh, ax);
        addLogicalAxis(&out_spec, batch_rank + i, mesh, ax);
    }
    if (n_ax) |ax| {
        addLogicalAxis(&rhs_spec, @intCast(layout.rhs_n), mesh, ax);
        addLogicalAxis(&rs_spec, @intCast(layout.rhs_n), mesh, ax);
        addLogicalAxis(&out_spec, batch_rank + lhs_free.len, mesh, ax);
    }
    if (k_ax) |ax| {
        addLogicalAxis(&lhs_spec, @intCast(layout.lhs_k), mesh, ax);
        addLogicalAxis(&rhs_spec, @intCast(layout.rhs_k), mesh, ax);
        addLogicalAxis(&rs_spec, @intCast(layout.rhs_k), mesh, ax);
        if (lhs_scale != null) addLogicalAxis(&ls_spec, @intCast(layout.lhs_k), mesh, ax);
    }

    const Sharded = struct {
        lhs: Tensor,
        rhs: Tensor,
        lhs_scale: ?Tensor,
        rhs_scale: Tensor,
        ctx: struct {
            cap: Capability,
            layout: Layout,
            scales: Scales,
            mesh: *const Mesh,
            k_ax: ?u3,
        },

        fn run(in: @This(), local_result: Shape) Tensor {
            const ctx = in.ctx;
            // Reduce in the output dtype so XLA's AllReduceReassociate can merge sibling all-reduces.
            var local = runLocal(ctx.cap, in.lhs, in.rhs, in.lhs_scale, in.rhs_scale, local_result, ctx.layout, ctx.scales);
            if (ctx.k_ax) |ax| {
                local = zml.ops.allReduceOnAxis(local, Tensor.add, ctx.mesh, ctx.mesh.logical.axes.get(ax));
            }
            return if (local.dtype() == local_result.dtype()) local else local.convert(local_result.dtype());
        }
    };

    return zml.ops.manualComputation(
        Sharded.run,
        .{
            .lhs = lhs,
            .rhs = rhs,
            .lhs_scale = lhs_scale,
            .rhs_scale = rhs_scale,
            .ctx = .{ .cap = cap, .layout = layout, .scales = scales, .mesh = mesh, .k_ax = k_ax },
        },
        result,
        mesh,
        .{
            .in_specs = .{
                .lhs = lhs_spec,
                .rhs = rhs_spec,
                .lhs_scale = if (lhs_scale != null) ls_spec else null,
                .rhs_scale = rs_spec,
            },
            .out_specs = out_spec,
        },
    );
}

/// Runs W8A16 on local (whole or per-shard) operands.
fn runLocal(
    cap: Capability,
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    result: Shape,
    layout: Layout,
    scales: Scales,
) Tensor {
    // Cast unquantized F32/F16 activations to BF16 locally so XLA fuses the cast and halves HBM traffic.
    const lhs_src = if (scales.lhs_unquant and lhs.dtype() != .bf16) lhs.convert(.bf16) else lhs;

    const batch_size: i64 = if (layout.lhs_b) |lb| lhs_src.dim(lb) else 1;
    const batched = batch_size > 1;
    const batch_opt: ?i64 = if (batched) batch_size else null;

    var m_eff: i64 = 1;
    for (layout.lhs_free.constSlice()) |ax| m_eff *= lhs_src.dim(ax);
    const k_orig = rhs.dim(layout.rhs_k);
    const n_orig = rhs.dim(layout.rhs_n);

    const rhs_k_major = scales.block_n > 1 and layout.rhs_k < layout.rhs_n;
    const lhs_block_k = scales.lhs_block_k orelse 0;
    const lhs_free_contiguous = blk: {
        if (!batched or lhs_block_k > 0) break :blk false;
        const lb = layout.lhs_b.?;
        if (lb != @as(i64, @intCast(layout.lhs_free.len)) or layout.lhs_k != lb + 1) break :blk false;
        for (layout.lhs_free.constSlice(), 0..) |ax, i| {
            if (ax != @as(i64, @intCast(i))) break :blk false;
        }
        break :blk true;
    };

    const rhs_perm = layout.rhsPerm(rhs_k_major);
    const rhs_work = if (rhs_k_major)
        toRows(stripTags(rhs).transpose(rhs_perm.constSlice()), batch_opt, k_orig, n_orig)
    else
        toRows(stripTags(rhs).transpose(rhs_perm.constSlice()), batch_opt, n_orig, k_orig);

    const rs_t = transposeScale(rhs_scale, rhs, rhs_perm.constSlice(), layout.rhs_b);
    const rs_norm = if (rhs_k_major)
        toRows(rs_t, batch_opt, rhs_scale.dim(layout.rhs_k), rhs_scale.dim(layout.rhs_n))
    else
        toRows(rs_t, batch_opt, rhs_scale.dim(layout.rhs_n), rhs_scale.dim(layout.rhs_k));

    const ls_norm: ?Tensor = if (lhs_block_k > 0) blk: {
        const ls = lhs_scale.?;
        const lhs_perm = layout.lhsPerm();
        const ls_t = transposeScale(ls, lhs_src, lhs_perm.constSlice(), layout.lhs_b);
        const ls_raw = toRows(ls_t, batch_opt, m_eff, ls.dim(layout.lhs_k));
        break :blk if (ls_raw.dtype() == .f8e8m0) ls_raw.bitCast(.u8) else ls_raw;
    } else null;

    const out_dtype: DataType = if (result.dtype() == .bf16 or result.dtype() == .f32) result.dtype() else .f32;
    const rs_mtt_dt = zml.kernel.mosaic_tpu.from(if (rs_norm.dtype() == .f8e8m0) DataType.u8 else rs_norm.dtype());
    const ls_mtt_dt = if (ls_norm) |lsn| zml.kernel.mosaic_tpu.from(lsn.dtype()) else zml.kernel.mosaic_tpu.from(DataType.f32);

    const p = plan.selectPlan(
        cap,
        batch_size,
        m_eff,
        n_orig,
        k_orig,
        scales.block_n,
        scales.block_k,
        zml.kernel.mosaic_tpu.from(lhs_src.dtype()),
        rs_mtt_dt,
        ls_mtt_dt,
        zml.kernel.mosaic_tpu.from(out_dtype),
        lhs_block_k,
        rhs_k_major,
    );

    const batch_inner = lhs_free_contiguous and p.k_pad == k_orig and p.n_pad == n_orig;
    const m_ax: usize = if (batched and !batch_inner) 1 else 0;
    const lhs_k_ax: usize = if (batched and !batch_inner) 2 else 1;
    const rhs_n_ax: usize = if (rhs_k_major) (if (batched) 2 else 1) else (if (batched) 1 else 0);
    const rhs_k_ax: usize = if (rhs_k_major) (if (batched) 1 else 0) else (if (batched) 2 else 1);

    const lhs_padded = if (batch_inner)
        padHigh(stripTags(lhs_src).reshape(.{ m_eff, batch_size * k_orig }), 0, p.m_pad - m_eff)
    else blk: {
        const lhs_perm = layout.lhsPerm();
        const lhs_work = toRows(stripTags(lhs_src).transpose(lhs_perm.constSlice()), batch_opt, m_eff, k_orig);
        break :blk padHigh(padHigh(lhs_work, m_ax, p.m_pad - m_eff), lhs_k_ax, p.k_pad - k_orig);
    };
    const rhs_padded = padHigh(padHigh(rhs_work, rhs_n_ax, p.n_pad - n_orig), rhs_k_ax, p.k_pad - k_orig);
    const rhs_scale_prepared = prepareRhsScale(rs_norm, batched, batch_size, p, scales.block_n, scales.block_k, rhs_k_major);

    const out_shape = if (batch_inner)
        Shape.init(.{ p.m_pad, batch_size * p.n_pad }, out_dtype)
    else if (batched)
        Shape.init(.{ batch_size, p.m_pad, p.n_pad }, out_dtype)
    else
        Shape.init(.{ p.m_pad, p.n_pad }, out_dtype);

    const cfg: w8a16.Cfg = .{
        .batch_size = batch_size,
        .m = p.m_pad,
        .n = p.n_pad,
        .k = p.k_pad,
        .bm = p.bm,
        .bn = p.bn,
        .in_block_size = p.in_block_size,
        .block_n = scales.block_n,
        .block_k = scales.block_k,
        .n_s_pad = p.n_s_pad,
        .k_s_pad = p.k_s_pad,
        .n_lane_mult = p.n_lane_mult,
        .lhs_dtype = zml.kernel.mosaic_tpu.from(lhs_padded.dtype()),
        .rhs_dtype = zml.kernel.mosaic_tpu.from(rhs_padded.dtype()),
        .rhs_scale_dtype = zml.kernel.mosaic_tpu.from(rhs_scale_prepared.dtype()),
        .lhs_scale_dtype = ls_mtt_dt,
        .out_dtype = zml.kernel.mosaic_tpu.from(out_dtype),
        .lhs_block_k = lhs_block_k,
        .rhs_k_major = rhs_k_major,
        .batch_inner = batch_inner,
        .impl = p.impl,
        .capability = cap,
    };

    const out_padded: Tensor = if (ls_norm) |lsn| blk: {
        const ls_prepared = prepareLhsScale(cap, lsn, batched, batch_size, p.m_pad, m_eff, cfg.nIn(), cfg.in_block_size, p.k_pad, lhs_block_k);
        break :blk w8a16.PreQuantKernel.call(
            .{ .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = ls_prepared, .rhs_scale = rhs_scale_prepared },
            .{ .out = out_shape },
            .{ .cfg = cfg, .extras = .{
                .vmem_limit_bytes = p.vmem_limit_bytes,
                .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm },
                .output_memory_spaces = &.{.hbm},
            } },
        ).out;
    } else w8a16.Kernel.call(
        .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_prepared },
        .{ .out = out_shape },
        .{ .cfg = cfg, .extras = .{
            .vmem_limit_bytes = p.vmem_limit_bytes,
            .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
            .output_memory_spaces = &.{.hbm},
        } },
    ).out;

    if (batch_inner) {
        var out_2d = out_padded;
        if (p.m_pad > m_eff) out_2d = out_2d.slice(0, .{ .end = m_eff });
        // Restore `[B, M, N]` logical order; callers that transpose back to `[M, B, N]` cancel this to zero-copy.
        const out_3d = out_2d.reshape(.{ m_eff, batch_size, n_orig }).transpose(.{ 1, 0, 2 });
        const shaped = out_3d.reshape(result.withDtype(out_3d.dtype()));
        return if (out_3d.dtype() == result.dtype()) shaped else shaped.convert(result.dtype());
    }

    var out_sliced = out_padded;
    if (p.m_pad > m_eff) out_sliced = out_sliced.slice(m_ax, .{ .end = m_eff });
    if (p.n_pad > n_orig) out_sliced = out_sliced.slice(if (batched) @as(usize, 2) else 1, .{ .end = n_orig });
    const shaped = out_sliced.reshape(result.withDtype(out_sliced.dtype()));
    return if (out_sliced.dtype() == result.dtype()) shaped else shaped.convert(result.dtype());
}

// ==================== Scale Preparation ====================

fn prepareRhsScale(
    rs: Tensor,
    has_batch: bool,
    batch_size: i64,
    p: plan.Plan,
    block_n: i64,
    block_k: i64,
    rhs_k_major: bool,
) Tensor {
    // Convert .f8e8m0 -> .u8 so zero-padding is byte 0x00 (2^-127) and Mosaic receives compact 1B i8 scales.
    const rs_raw = if (rs.dtype() == .f8e8m0) rs.bitCast(.u8) else rs;
    if (rhs_k_major) {
        const k_ax: usize = if (has_batch) 1 else 0;
        const n_ax: usize = if (has_batch) 2 else 1;
        stdx.debug.assert(p.k_s_pad >= rs_raw.dim(k_ax) and p.n_s_pad >= rs_raw.dim(n_ax), "prepareRhsScale: scale pad ({d}, {d}) smaller than rhs_scale ({d}, {d})", .{ p.k_s_pad, p.n_s_pad, rs_raw.dim(k_ax), rs_raw.dim(n_ax) });
        return padHigh(padHigh(rs_raw, k_ax, p.k_s_pad - rs_raw.dim(k_ax)), n_ax, p.n_s_pad - rs_raw.dim(n_ax));
    }
    const n_ax: usize = if (has_batch) 1 else 0;
    const k_ax: usize = if (has_batch) 2 else 1;
    if (block_n > 1) {
        stdx.debug.assert(p.n_s_pad >= rs_raw.dim(n_ax) and p.k_s_pad >= rs_raw.dim(k_ax), "prepareRhsScale: scale pad ({d}, {d}) smaller than rhs_scale ({d}, {d})", .{ p.n_s_pad, p.k_s_pad, rs_raw.dim(n_ax), rs_raw.dim(k_ax) });
        return padHigh(padHigh(rs_raw, n_ax, p.n_s_pad - rs_raw.dim(n_ax)), k_ax, p.k_s_pad - rs_raw.dim(k_ax));
    }

    // `block_n == 1` (`mxfp8` or per-row `fp8_block128`): compact `[B?, N, K_s]` padded to `n_pad` and `k_s_pad`.
    if (p.in_block_size == p.k_pad) {
        return padHigh(padHigh(rs_raw, n_ax, p.n_pad - rs_raw.dim(n_ax)), k_ax, p.k_s_pad - rs_raw.dim(k_ax));
    }

    // `n_in > 1`: `[B?, N, K_s]` -> `[B?, n_in, n_pad, k_s_pad]`.
    const k_blocks_pad = @divExact(p.k_pad, block_k);
    const n_in = @divExact(p.k_pad, p.in_block_size);
    const steps_k_s = @divExact(p.in_block_size, block_k);
    const padded = padHigh(padHigh(rs_raw, n_ax, p.n_pad - rs_raw.dim(n_ax)), k_ax, k_blocks_pad - rs_raw.dim(k_ax));
    if (has_batch) {
        const reshaped = padded.reshape(.{ batch_size, p.n_pad, n_in, steps_k_s }).transpose(.{ 0, 2, 1, 3 });
        return padHigh(reshaped, 3, p.k_s_pad - steps_k_s);
    }
    const reshaped = padded.reshape(.{ p.n_pad, n_in, steps_k_s }).transpose(.{ 1, 0, 2 });
    return padHigh(reshaped, 2, p.k_s_pad - steps_k_s);
}

fn prepareLhsScale(
    cap: Capability,
    ls: Tensor,
    has_batch: bool,
    batch_size: i64,
    m_pad: i64,
    m_eff: i64,
    n_in: i64,
    in_block_size: i64,
    k_pad: i64,
    lhs_block_k: i64,
) Tensor {
    const steps_k_ls = @divExact(in_block_size, lhs_block_k);
    const k_lanes = std.mem.alignForwardAnyAlign(i64, steps_k_ls, cap.numLanes());
    const m_ax: usize = if (has_batch) 1 else 0;
    const k_ax: usize = if (has_batch) 2 else 1;
    if (n_in == 1) {
        return padHigh(padHigh(ls, m_ax, m_pad - m_eff), k_ax, k_lanes - ls.dim(k_ax));
    }
    const k_blocks_pad = @divExact(k_pad, lhs_block_k);
    const padded = padHigh(padHigh(ls, m_ax, m_pad - m_eff), k_ax, k_blocks_pad - ls.dim(k_ax));
    if (has_batch) {
        const reshaped = padded.reshape(.{ batch_size, m_pad, n_in, steps_k_ls }).transpose(.{ 0, 2, 1, 3 });
        return padHigh(reshaped, 3, k_lanes - steps_k_ls);
    }
    const reshaped = padded.reshape(.{ m_pad, n_in, steps_k_ls }).transpose(.{ 1, 0, 2 });
    return padHigh(reshaped, 2, k_lanes - steps_k_ls);
}

// ==================== Tensor & Sharding Helpers ====================

const positional_tags = [constants.MAX_RANK]Shape.Tag{ "_0", "_1", "_2", "_3", "_4", "_5", "_6", "_7" };

fn addLogicalAxis(spec: *Logical, dim: usize, mesh: *const Mesh, mesh_ax: u3) void {
    if (spec.* == .replicated) {
        spec.* = .{ .mapping = .{ .src = .empty, .tgt = .empty } };
    }
    spec.mapping.src.appendAssumeCapacity(positional_tags[dim]);
    spec.mapping.tgt.appendAssumeCapacity(mesh.logical.axes.get(mesh_ax));
}

fn findActiveMesh(tensors: []const ?Tensor) ?*const Mesh {
    var active: ?*const Mesh = null;
    for (tensors) |maybe_t| {
        const t = maybe_t orelse continue;
        const mesh = t.shape()._sharding.mesh orelse continue;
        const sharded = for (0..t.rank()) |ax| {
            if (t.shape().partition(ax).meshAxis()) |mesh_ax| {
                if (mesh.grid.axis_sizes[mesh_ax] > 1) break true;
            }
        } else false;
        if (!sharded) continue;
        if (active) |prev| {
            stdx.debug.assert(prev == mesh, "scaled_dot: operands are sharded across different meshes", .{});
        } else {
            active = mesh;
        }
    }
    return active;
}

fn meshAxis(t: ?Tensor, ax: i64) ?u3 {
    const tensor = t orelse return null;
    return tensor.shape().partition(ax).meshAxis();
}

fn mergeMeshAxes(axes: []const ?u3) ?u3 {
    var res: ?u3 = null;
    for (axes) |maybe_ax| {
        const ax = maybe_ax orelse continue;
        if (res) |prev| {
            stdx.debug.assert(prev == ax, "scaled_dot: operands disagree on mesh axis sharding ({} vs {})", .{ prev, ax });
        } else {
            res = ax;
        }
    }
    return res;
}

fn claimMeshAxis(maybe_ax: *?u3, used_mask: *u16) void {
    const ax = maybe_ax.* orelse return;
    const bit = @as(u16, 1) << ax;
    if ((used_mask.* & bit) != 0) {
        maybe_ax.* = null;
    } else {
        used_mask.* |= bit;
    }
}

fn toRows(t: Tensor, batch: ?i64, rows: i64, cols: i64) Tensor {
    return if (batch) |b| t.reshape(.{ b, rows, cols }) else t.reshape(.{ rows, cols });
}

fn transposeScale(scale: Tensor, operand: Tensor, perm: []const i64, batch_ax: ?i64) Tensor {
    var res = stripTags(scale).transpose(perm);
    if (batch_ax) |ax| {
        const batch = operand.dim(ax);
        if (res.dim(0) == 1 and batch > 1) res = res.repeat1d(0, @intCast(batch));
    }
    return res;
}

/// Zero-pads an untagged tensor by `pad_high` at the end of `axis_idx`.
fn padHigh(t: Tensor, axis_idx: usize, pad_high: i64) Tensor {
    if (pad_high <= 0) return t;
    const pad_spec: Tensor.Pad = .{ .high = pad_high };
    return switch (axis_idx) {
        0 => t.pad(0, .{ ._0 = pad_spec }),
        1 => t.pad(0, .{ ._1 = pad_spec }),
        2 => t.pad(0, .{ ._2 = pad_spec }),
        3 => t.pad(0, .{ ._3 = pad_spec }),
        else => stdx.debug.panic("scaled_dot.mosaic_tpu.padHigh: unsupported axis {}", .{axis_idx}),
    };
}

fn stripTags(t: Tensor) Tensor {
    var res = t;
    res._shape._tags.clear();
    res._shape._tags.resize(t.rank()) catch unreachable;
    @memset(res._shape._tags.slice(), Shape.TagUnknown);
    return res;
}

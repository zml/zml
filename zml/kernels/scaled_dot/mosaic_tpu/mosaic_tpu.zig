//! Mosaic TPU quantized GEMM lowering for `zml/kernels/scaled_dot`.
//!
//! Dispatches from explicit `QuantSpec` (derived from `Quantization.Scheme`) to two skeletons:
//! - Skeleton 1 (`weight_dequant`): persistent dual-MXU BF16 accumulation for block-scaled weights
//!   (`fp8_block128`, `fp8_block32`, `mxfp8`, `mxfp4`, `nvfp4`) + optional FP32 `post_scale` epilogue.
//! - Skeleton 2 (`post_scaled`): zero-scale K-loop + FP32 post-MXU scaling for `fp8_per_channel`
//!   and `fp8_per_tensor`, strictly input-driven (A16W8 for BF16/F32/F16 `lhs`, native A8W8 FP8 MXU
//!   for pre-quantized `.f8e4m3fn` `lhs` on TPU7x+).
const std = @import("std");

const constants = @import("zml/constants");
const quantization = @import("zml/quantization");
const stdx = @import("stdx");
const zml = @import("zml/core");

pub const plan = @import("plan.zig");
pub const post_scaled = @import("post_scaled.zig");
pub const quant = @import("quant/quant.zig");
pub const rmsnorm = @import("rmsnorm.zig");
pub const weight_dequant = @import("weight_dequant.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const DataType = zml.DataType;
const Logical = zml.Sharding.Partitioning.Logical;
const Mesh = zml.Mesh;
const Quantization = quantization.Quantization;
const QuantSpec = quant.QuantSpec;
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

/// Options passed into TPU `scaled_dot.call`.
pub const CallOpts = struct {
    scheme: ?Quantization.Scheme = null,
    spec: ?QuantSpec = null,
    post_scale: ?Tensor = null,
};

/// Lowers `zml.nn.scaledDot` on TPU via Mosaic TPU.
/// Panics if the target TPU, operand dtypes, scale layout, or sharding is unsupported.
pub fn call(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    result: Shape,
    axes: DotAxes,
    opts: CallOpts,
) Tensor {
    const cap = currentCapability();
    stdx.debug.assert(plan.supportsW8A16(cap), "scaled_dot: TPU capability {t} is not supported by Mosaic TPU", .{cap});
    const layout = Layout.init(lhs, rhs, axes);
    const spec = opts.spec orelse QuantSpec.fromTensors(
        opts.scheme orelse stdx.debug.panic("scaled_dot: TPU requires explicit `opts.scheme` or `opts.spec`", .{}),
        lhs,
        rhs,
        lhs_scale,
        rhs_scale,
        layout.lhs_b,
        layout.rhs_b,
        layout.lhs_free.constSlice(),
        layout.lhs_k,
        layout.rhs_k,
        layout.rhs_n,
        opts.post_scale != null,
    );

    // Inside a `manualComputation` the operands are already local.
    if (zml.Compiler.current().manual_computation_depth > 0) {
        return runLocal(cap, lhs, rhs, lhs_scale, rhs_scale, opts.post_scale, result, layout, spec);
    }

    const maybe_mesh = findActiveMesh(&.{ lhs, rhs, lhs_scale, rhs_scale, opts.post_scale });
    const mesh = maybe_mesh orelse return runLocal(cap, lhs, rhs, lhs_scale, rhs_scale, opts.post_scale, result, layout, spec);
    if (mesh.numDevices() <= 1) return runLocal(cap, lhs, rhs, lhs_scale, rhs_scale, opts.post_scale, result, layout, spec);

    return runSharded(cap, mesh, lhs, rhs, lhs_scale, rhs_scale, opts.post_scale, result, layout, spec);
}

/// Zero-copy layer-indexed TPU `scaled_dot` for per-layer stacked `[L, K, N]` weights and
/// `[L, K_s, N_s]` scales. Uses `weight_dequant.LayerKernel` when pre-padded K-major FP8
/// shapes match directly, falling back to slicing axis 0 with preserved sharding otherwise.
pub fn callLayer(
    lhs: Tensor,
    rhs_stacked: Tensor,
    rhs_scale_stacked: Tensor,
    layer_idx: i64,
    result: Shape,
    axes: DotAxes,
    opts: CallOpts,
) Tensor {
    const cap = currentCapability();
    stdx.debug.assert(plan.supportsW8A16(cap), "scaled_dot: TPU capability {t} is not supported by Mosaic TPU", .{cap});
    stdx.debug.assert(rhs_stacked.rank() == 3 and rhs_scale_stacked.rank() == 3, "scaled_dot.callLayer expects rank-3 stacked rhs/scale", .{});
    const rhs_2d_shape = rhs_stacked.shape().remove(0);
    const rs_2d_shape = rhs_scale_stacked.shape().remove(0);
    const rhs_dummy = Tensor.fromShape(rhs_2d_shape);
    const layout = Layout.init(lhs, rhs_dummy, axes);
    const spec = opts.spec orelse QuantSpec.fromShapes(
        opts.scheme orelse stdx.debug.panic("scaled_dot: TPU requires explicit `opts.scheme` or `opts.spec`", .{}),
        lhs.shape(),
        rhs_2d_shape,
        null,
        rs_2d_shape,
        layout.lhs_b,
        layout.rhs_b,
        layout.lhs_free.constSlice(),
        layout.lhs_k,
        layout.rhs_k,
        layout.rhs_n,
        opts.post_scale != null,
    );

    const eligible = layout.lhs_b == null and
        opts.post_scale == null and
        spec.granularity == .block and
        spec.rhs_k_major and
        spec.weight_encoding.isFp8() and
        spec.activation.isUnquantized() and
        layout.rhs_k == 0 and layout.rhs_n == 1;

    if (!eligible) {
        return callLayerFallback(lhs, rhs_stacked, rhs_scale_stacked, layer_idx, result, axes, opts);
    }

    const maybe_mesh = findActiveMesh(&.{ lhs, rhs_stacked, rhs_scale_stacked });
    if (zml.Compiler.current().manual_computation_depth > 0 or maybe_mesh == null or maybe_mesh.?.numDevices() <= 1) {
        return runLocalLayer(cap, lhs, rhs_stacked, rhs_scale_stacked, layer_idx, result, layout, spec, axes, opts);
    }

    const mesh = maybe_mesh.?;
    return runShardedLayer(cap, mesh, lhs, rhs_stacked, rhs_scale_stacked, layer_idx, result, layout, spec, axes, opts);
}

fn sliceAxis0PreserveSharding(t: Tensor, idx: i64) Tensor {
    const sliced = t.slice(0, .single(idx));
    if (t.shape()._sharding.mesh) |mesh| {
        return sliced.withPartitioning(mesh, t.shape().remove(0)._sharding.partition);
    }
    return sliced;
}

fn callLayerFallback(
    lhs: Tensor,
    rhs_stacked: Tensor,
    rhs_scale_stacked: Tensor,
    layer_idx: i64,
    result: Shape,
    axes: DotAxes,
    opts: CallOpts,
) Tensor {
    return call(
        lhs,
        sliceAxis0PreserveSharding(rhs_stacked, layer_idx),
        null,
        sliceAxis0PreserveSharding(rhs_scale_stacked, layer_idx),
        result,
        axes,
        opts,
    );
}

fn runShardedLayer(
    cap: Capability,
    mesh: *const Mesh,
    lhs: Tensor,
    rhs_stacked: Tensor,
    rhs_scale_stacked: Tensor,
    layer_idx: i64,
    result: Shape,
    layout: Layout,
    spec: QuantSpec,
    axes: DotAxes,
    opts: CallOpts,
) Tensor {
    const lhs_free = layout.lhs_free.constSlice();
    const rhs_k_3d: i64 = 1 + layout.rhs_k;
    const rhs_n_3d: i64 = 1 + layout.rhs_n;
    const k_dim = rhs_stacked.dim(rhs_k_3d);
    const n_dim = rhs_stacked.dim(rhs_n_3d);
    const blk = spec.granularity.block;

    var m_axes: [constants.MAX_RANK]?u3 = @splat(null);
    for (lhs_free, 0..) |l_ax, i| {
        const ax = meshAxis(lhs, l_ax) orelse continue;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p > 1 and @mod(lhs.dim(l_ax), p) == 0) m_axes[i] = ax;
    }

    var n_ax: ?u3 = blk_n: {
        const ax = mergeMeshAxes(&.{ meshAxis(rhs_stacked, rhs_n_3d), meshAxis(rhs_scale_stacked, rhs_n_3d) }) orelse break :blk_n null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p <= 1 or @mod(n_dim, p) != 0) break :blk_n null;
        if (@mod(rhs_scale_stacked.dim(rhs_n_3d), p) != 0 or @mod(@divExact(n_dim, p), blk.block_n) != 0) break :blk_n null;
        break :blk_n ax;
    };

    var k_ax: ?u3 = blk_k: {
        const ax = mergeMeshAxes(&.{ meshAxis(lhs, layout.lhs_k), meshAxis(rhs_stacked, rhs_k_3d), meshAxis(rhs_scale_stacked, rhs_k_3d) }) orelse break :blk_k null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p <= 1 or @mod(k_dim, p * blk.block_k) != 0 or @mod(rhs_scale_stacked.dim(rhs_k_3d), p) != 0) break :blk_k null;
        break :blk_k ax;
    };

    var used_mask: u16 = 0;
    for (m_axes[0..lhs_free.len]) |*ax| claimMeshAxis(ax, &used_mask);
    claimMeshAxis(&n_ax, &used_mask);
    claimMeshAxis(&k_ax, &used_mask);
    if (used_mask == 0) {
        return callLayerFallback(lhs, rhs_stacked, rhs_scale_stacked, layer_idx, result, axes, opts);
    }

    var lhs_spec: Logical = .replicated;
    var rhs_spec: Logical = .replicated;
    var rs_spec: Logical = .replicated;
    var out_spec: Logical = .replicated;

    for (lhs_free, 0..) |l_ax, i| {
        const ax = m_axes[i] orelse continue;
        addLogicalAxis(&lhs_spec, @intCast(l_ax), mesh, ax);
        addLogicalAxis(&out_spec, i, mesh, ax);
    }
    if (n_ax) |ax| {
        addLogicalAxis(&rhs_spec, @intCast(rhs_n_3d), mesh, ax);
        addLogicalAxis(&rs_spec, @intCast(rhs_n_3d), mesh, ax);
        addLogicalAxis(&out_spec, lhs_free.len, mesh, ax);
    }
    if (k_ax) |ax| {
        addLogicalAxis(&lhs_spec, @intCast(layout.lhs_k), mesh, ax);
        addLogicalAxis(&rhs_spec, @intCast(rhs_k_3d), mesh, ax);
        addLogicalAxis(&rs_spec, @intCast(rhs_k_3d), mesh, ax);
    }

    const Sharded = struct {
        lhs: Tensor,
        rhs: Tensor,
        rhs_scale: Tensor,
        ctx: struct {
            cap: Capability,
            layer_idx: i64,
            layout: Layout,
            spec: QuantSpec,
            axes: DotAxes,
            scheme: ?Quantization.Scheme,
            mesh: *const Mesh,
            k_ax: ?u3,
        },

        fn run(in: @This(), local_result: Shape) Tensor {
            const ctx = in.ctx;
            var local = runLocalLayer(ctx.cap, in.lhs, in.rhs, in.rhs_scale, ctx.layer_idx, local_result, ctx.layout, ctx.spec, ctx.axes, .{ .scheme = ctx.scheme });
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
            .rhs = rhs_stacked,
            .rhs_scale = rhs_scale_stacked,
            .ctx = .{ .cap = cap, .layer_idx = layer_idx, .layout = layout, .spec = spec, .axes = axes, .scheme = opts.scheme, .mesh = mesh, .k_ax = k_ax },
        },
        result,
        mesh,
        .{
            .in_specs = .{
                .lhs = lhs_spec,
                .rhs = rhs_spec,
                .rhs_scale = rs_spec,
            },
            .out_specs = out_spec,
        },
    );
}

fn runLocalLayer(
    cap: Capability,
    lhs: Tensor,
    rhs_stacked: Tensor,
    rhs_scale_stacked: Tensor,
    layer_idx: i64,
    result: Shape,
    layout: Layout,
    spec: QuantSpec,
    axes: DotAxes,
    opts: CallOpts,
) Tensor {
    const blk = spec.granularity.block;
    const lhs_src = if (lhs.dtype() != .bf16) lhs.convert(.bf16) else lhs;
    var m_eff: i64 = 1;
    for (layout.lhs_free.constSlice()) |ax| m_eff *= lhs_src.dim(ax);
    const num_layers = rhs_stacked.dim(0);
    const k_orig = rhs_stacked.dim(1);
    const n_orig = rhs_stacked.dim(2);

    const rs_raw = if (rhs_scale_stacked.dtype() == .f8e8m0) rhs_scale_stacked.bitCast(.u8) else rhs_scale_stacked;
    const out_dtype: DataType = if (result.dtype() == .bf16 or result.dtype() == .f32) result.dtype() else .f32;
    const rs_mtt_dt = zml.kernel.mosaic_tpu.from(rs_raw.dtype());
    const p = plan.selectPlan(
        cap,
        1,
        m_eff,
        n_orig,
        k_orig,
        blk.block_n,
        blk.block_k,
        zml.kernel.mosaic_tpu.from(lhs_src.dtype()),
        rs_mtt_dt,
        zml.kernel.mosaic_tpu.from(DataType.f32),
        zml.kernel.mosaic_tpu.from(out_dtype),
        0,
        true,
        false,
    );

    if (p.k_pad != k_orig or p.n_pad != n_orig or rs_raw.dim(1) != p.k_s_pad or rs_raw.dim(2) != p.n_s_pad) {
        return callLayerFallback(lhs, rhs_stacked, rhs_scale_stacked, layer_idx, result, axes, opts);
    }

    const lhs_perm = layout.lhsPerm();
    const lhs_work = toRows(stripTags(lhs_src).transpose(lhs_perm.constSlice()), null, m_eff, k_orig);
    const lhs_padded = padHigh(lhs_work, 0, p.m_pad - m_eff);
    const out_shape = Shape.init(.{ p.m_pad, p.n_pad }, out_dtype);
    const cfg: weight_dequant.Cfg = .{
        .batch_size = 1,
        .rhs_layers = num_layers,
        .m = p.m_pad,
        .n = p.n_pad,
        .k = p.k_pad,
        .bm = p.bm,
        .bn = p.bn,
        .in_block_size = p.in_block_size,
        .block_n = blk.block_n,
        .block_k = blk.block_k,
        .n_s_pad = p.n_s_pad,
        .k_s_pad = p.k_s_pad,
        .n_lane_mult = p.n_lane_mult,
        .lhs_dtype = zml.kernel.mosaic_tpu.from(lhs_padded.dtype()),
        .rhs_dtype = zml.kernel.mosaic_tpu.from(rhs_stacked.dtype()),
        .rhs_scale_dtype = rs_mtt_dt,
        .lhs_scale_dtype = zml.kernel.mosaic_tpu.from(DataType.f32),
        .out_dtype = zml.kernel.mosaic_tpu.from(out_dtype),
        .lhs_block_k = 0,
        .rhs_k_major = true,
        .weight_encoding = spec.weight_encoding,
        .packed_4bit = false,
        .post_scale_kind = .none,
        .batch_inner = false,
        .impl = p.impl,
        .capability = cap,
    };

    const is_linear_k = weight_dequant.canUseLinearKStream(false, .none, cfg);
    const vmem_io = is_linear_k and weight_dequant.linearKUsesVmemIo(cfg);
    const li_smem = Tensor.scalar(@as(i32, @intCast(layer_idx)), .i32).reshape(.{1});
    const out_padded = weight_dequant.LayerKernel.call(
        .{ .layer_idx = li_smem, .lhs = lhs_padded, .rhs = stripTags(rhs_stacked), .rhs_scale = stripTags(rs_raw) },
        .{ .out = out_shape },
        .{ .cfg = cfg, .extras = .{
            .vmem_limit_bytes = p.vmem_limit_bytes,
            .input_memory_spaces = if (vmem_io)
                &.{ null, null, .hbm, .hbm }
            else
                &.{ null, .hbm, .hbm, .hbm },
            .output_memory_spaces = if (vmem_io) &.{} else &.{.hbm},
        } },
    ).out;

    return finishOutput(out_padded, result, false, false, 1, 0, p.m_pad, m_eff, p.n_pad, n_orig);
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

/// Wraps `runLocal` in `zml.ops.manualComputation`, preserving every sharded dim that keeps
/// whole scale blocks and all-reducing across `K` when the contracting axis is sharded.
fn runSharded(
    cap: Capability,
    mesh: *const Mesh,
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    post_scale: ?Tensor,
    result: Shape,
    layout: Layout,
    spec: QuantSpec,
) Tensor {
    const lhs_free = layout.lhs_free.constSlice();
    const k_dim = spec.logicalK(rhs.dim(layout.rhs_k));
    const n_dim = rhs.dim(layout.rhs_n);
    const block_k = spec.granularity.blockK(k_dim);
    const block_n = spec.granularity.blockN(n_dim);
    const rs_rank_matched = rhs_scale.rank() == rhs.rank();

    var b_ax: ?u3 = if (layout.lhs_b) |lb| blk: {
        const rb = layout.rhs_b.?;
        const ax = mergeMeshAxes(&.{
            meshAxis(lhs, lb),
            meshAxis(rhs, rb),
            if (lhs_scale != null and lhs_scale.?.rank() == lhs.rank()) meshAxis(lhs_scale, lb) else null,
            if (rs_rank_matched) meshAxis(rhs_scale, rb) else null,
        }) orelse break :blk null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p <= 1 or @mod(lhs.dim(lb), p) != 0) break :blk null;
        if (rhs.dim(rb) != 1 and @mod(rhs.dim(rb), p) != 0) break :blk null;
        if (rs_rank_matched and rhs_scale.dim(rb) != 1 and @mod(rhs_scale.dim(rb), p) != 0) break :blk null;
        if (lhs_scale) |ls| {
            if (ls.rank() == lhs.rank() and ls.dim(lb) != 1 and @mod(ls.dim(lb), p) != 0) break :blk null;
        }
        break :blk ax;
    } else null;

    var m_axes: [constants.MAX_RANK]?u3 = @splat(null);
    for (lhs_free, 0..) |l_ax, i| {
        const ls_ax = if (lhs_scale != null and lhs_scale.?.rank() == lhs.rank()) meshAxis(lhs_scale, l_ax) else null;
        const ax = mergeMeshAxes(&.{ meshAxis(lhs, l_ax), ls_ax }) orelse continue;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p > 1 and @mod(lhs.dim(l_ax), p) == 0) m_axes[i] = ax;
    }

    var n_ax: ?u3 = blk: {
        const rs_n_mesh = if (spec.granularity == .per_tensor)
            null
        else if (rs_rank_matched)
            meshAxis(rhs_scale, layout.rhs_n)
        else
            meshAxis(rhs_scale, 0);
        const ps_n_mesh = if (post_scale) |ps| (if (ps.rank() == 1 and ps.dim(0) == n_dim) meshAxis(ps, 0) else null) else null;
        const ax = mergeMeshAxes(&.{ meshAxis(rhs, layout.rhs_n), rs_n_mesh, ps_n_mesh }) orelse break :blk null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p <= 1 or @mod(n_dim, p) != 0) break :blk null;
        if (spec.granularity != .per_tensor) {
            const rs_n = if (rs_rank_matched) rhs_scale.dim(layout.rhs_n) else rhs_scale.dim(0);
            if (@mod(rs_n, p) != 0 or @mod(@divExact(n_dim, p), block_n) != 0) break :blk null;
        }
        break :blk ax;
    };

    var k_ax: ?u3 = blk: {
        const rs_k_mesh = if (spec.granularity.isBlock()) meshAxis(rhs_scale, layout.rhs_k) else null;
        const ls_k_mesh = if (spec.activation.blockK() != null) meshAxis(lhs_scale, layout.lhs_k) else null;
        const ax = mergeMeshAxes(&.{
            meshAxis(lhs, layout.lhs_k),
            meshAxis(rhs, layout.rhs_k),
            ls_k_mesh,
            rs_k_mesh,
        }) orelse break :blk null;
        const p: i64 = @intCast(mesh.grid.axis_sizes[ax]);
        if (p <= 1 or @mod(rhs.dim(layout.rhs_k), p) != 0) break :blk null;
        if (spec.granularity.isBlock()) {
            if (@mod(k_dim, p * block_k) != 0 or @mod(rhs_scale.dim(layout.rhs_k), p) != 0) break :blk null;
        }
        if (spec.activation.blockK()) |lbk| {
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
    stdx.debug.assert(used_mask != 0, "scaled_dot: TPU cannot preserve block-aligned sharding for lhs {f}, rhs {f}, rhs_scale {f}", .{ lhs, rhs, rhs_scale });

    var lhs_spec: Logical = .replicated;
    var rhs_spec: Logical = .replicated;
    var rs_spec: Logical = .replicated;
    var ls_spec: Logical = .replicated;
    var ps_spec: Logical = .replicated;
    var out_spec: Logical = .replicated;

    const batch_rank: usize = @intFromBool(layout.lhs_b != null);
    if (b_ax) |ax| {
        const lb = layout.lhs_b.?;
        const rb = layout.rhs_b.?;
        addLogicalAxis(&lhs_spec, @intCast(lb), mesh, ax);
        if (rhs.dim(rb) > 1) addLogicalAxis(&rhs_spec, @intCast(rb), mesh, ax);
        if (rs_rank_matched and rhs_scale.dim(rb) > 1) addLogicalAxis(&rs_spec, @intCast(rb), mesh, ax);
        if (lhs_scale) |ls| {
            if (ls.rank() == lhs.rank() and ls.dim(lb) > 1) addLogicalAxis(&ls_spec, @intCast(lb), mesh, ax);
        }
        addLogicalAxis(&out_spec, 0, mesh, ax);
    }
    for (lhs_free, 0..) |l_ax, i| {
        const ax = m_axes[i] orelse continue;
        addLogicalAxis(&lhs_spec, @intCast(l_ax), mesh, ax);
        if (lhs_scale) |ls| {
            if (ls.rank() == lhs.rank()) addLogicalAxis(&ls_spec, @intCast(l_ax), mesh, ax);
        }
        addLogicalAxis(&out_spec, batch_rank + i, mesh, ax);
    }
    if (n_ax) |ax| {
        addLogicalAxis(&rhs_spec, @intCast(layout.rhs_n), mesh, ax);
        if (spec.granularity != .per_tensor) {
            addLogicalAxis(&rs_spec, if (rs_rank_matched) @intCast(layout.rhs_n) else 0, mesh, ax);
        }
        if (post_scale) |ps| {
            if (ps.rank() == 1 and ps.dim(0) == n_dim) addLogicalAxis(&ps_spec, 0, mesh, ax);
        }
        addLogicalAxis(&out_spec, batch_rank + lhs_free.len, mesh, ax);
    }
    if (k_ax) |ax| {
        addLogicalAxis(&lhs_spec, @intCast(layout.lhs_k), mesh, ax);
        addLogicalAxis(&rhs_spec, @intCast(layout.rhs_k), mesh, ax);
        if (spec.granularity.isBlock()) addLogicalAxis(&rs_spec, @intCast(layout.rhs_k), mesh, ax);
        if (spec.activation.blockK() != null) addLogicalAxis(&ls_spec, @intCast(layout.lhs_k), mesh, ax);
    }

    const Sharded = struct {
        lhs: Tensor,
        rhs: Tensor,
        lhs_scale: ?Tensor,
        rhs_scale: Tensor,
        post_scale: ?Tensor,
        ctx: struct {
            cap: Capability,
            layout: Layout,
            spec: QuantSpec,
            mesh: *const Mesh,
            k_ax: ?u3,
        },

        fn run(in: @This(), local_result: Shape) Tensor {
            const ctx = in.ctx;
            // Reduce in the output dtype so XLA's AllReduceReassociate can merge sibling all-reduces.
            var local = runLocal(ctx.cap, in.lhs, in.rhs, in.lhs_scale, in.rhs_scale, in.post_scale, local_result, ctx.layout, ctx.spec);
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
            .post_scale = post_scale,
            .ctx = .{ .cap = cap, .layout = layout, .spec = spec, .mesh = mesh, .k_ax = k_ax },
        },
        result,
        mesh,
        .{
            .in_specs = .{
                .lhs = lhs_spec,
                .rhs = rhs_spec,
                .lhs_scale = if (lhs_scale != null) ls_spec else null,
                .rhs_scale = rs_spec,
                .post_scale = if (post_scale != null) ps_spec else null,
            },
            .out_specs = out_spec,
        },
    );
}

/// Runs Mosaic TPU quantized GEMM on local (whole or per-shard) operands.
fn runLocal(
    cap: Capability,
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    post_scale: ?Tensor,
    result: Shape,
    layout: Layout,
    spec: QuantSpec,
) Tensor {
    return switch (spec.granularity) {
        .per_channel, .per_tensor => runLocalPostScaled(cap, lhs, rhs, lhs_scale, rhs_scale, post_scale, result, layout, spec),
        .block => |blk| runLocalWeightDequant(cap, lhs, rhs, lhs_scale, rhs_scale, post_scale, result, layout, spec, blk.block_k, blk.block_n),
    };
}

/// Skeleton 1 (`WeightDequantBf16`): block-scaled FP8 (`fp8_block128`, `fp8_block32`, `mxfp8`)
/// and 4-bit (`mxfp4`, `nvfp4`) with optional fused FP32 scalar / per-channel `post_scale`.
fn runLocalWeightDequant(
    cap: Capability,
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    post_scale: ?Tensor,
    result: Shape,
    layout: Layout,
    spec: QuantSpec,
    block_k: i64,
    block_n: i64,
) Tensor {
    const is_fp4 = spec.weight_encoding.isFp4();
    const is_int = spec.weight_encoding.isInt();
    const is_4bit = spec.weight_encoding.bitWidth() == 4;
    stdx.debug.assert(spec.weight_encoding.isFp8() or is_fp4 or is_int, "scaled_dot: unsupported TPU weight encoding {t}", .{spec.weight_encoding});
    const lhs_unquant = spec.activation.isUnquantized();
    // Cast unquantized F32/F16 activations to BF16 locally so XLA fuses the cast and halves HBM traffic.
    const lhs_src = if (lhs_unquant and lhs.dtype() != .bf16) lhs.convert(.bf16) else lhs;

    const batch_size: i64 = if (layout.lhs_b) |lb| lhs_src.dim(lb) else 1;
    const batched = batch_size > 1;
    const batch_opt: ?i64 = if (batched) batch_size else null;

    var m_eff: i64 = 1;
    for (layout.lhs_free.constSlice()) |ax| m_eff *= lhs_src.dim(ax);
    const k_orig = spec.logicalK(rhs.dim(layout.rhs_k));
    const n_orig = rhs.dim(layout.rhs_n);

    // K-major is mandatory for 4-bit (`Mx4`/`Nvfp4`/`IntQuant`) and block-scaled INT8, and preserved
    // for K-major block_n>1 and K-major MXFP8 (`block_k=32, block_n=1, E8M0`).
    const rhs_k_major = is_4bit or is_int or
        (block_n > 1 and spec.rhs_k_major) or
        (block_n == 1 and block_k == 32 and spec.scale_dtype == .f8e8m0 and spec.rhs_k_major);
    const packed_4bit = is_4bit;
    if (is_int) stdx.debug.assert(block_n == 1 and (block_k == 32 or block_k == 128), "scaled_dot: TPU block INT4/INT8 requires block_n=1 and block_k in {{32, 128}}", .{});

    const lhs_block_k = spec.activation.blockK() orelse 0;
    const lhs_scalar_scale: ?Tensor = switch (spec.activation) {
        .per_tensor => if (lhs_scale) |ls| ls.convert(.f32).asScalar() else null,
        .per_row => stdx.debug.panic("scaled_dot: TPU block-quantized weights do not support per-row lhs_scale", .{}),
        .unquantized, .block_k => null,
    };
    const eff_post_scale = combinePostScale(post_scale, lhs_scalar_scale);

    const lhs_free_contiguous = blk_c: {
        if (!batched or lhs_block_k > 0) break :blk_c false;
        const lb = layout.lhs_b.?;
        if (lb != @as(i64, @intCast(layout.lhs_free.len)) or layout.lhs_k != lb + 1) break :blk_c false;
        for (layout.lhs_free.constSlice(), 0..) |ax, i| {
            if (ax != @as(i64, @intCast(i))) break :blk_c false;
        }
        break :blk_c true;
    };

    const rhs_perm = layout.rhsPerm(rhs_k_major);
    const rhs_work: Tensor = if (packed_4bit) blk_4b: {
        stdx.debug.assert(@mod(k_orig, 2) == 0, "scaled_dot: 4-bit weights require even K, got {}", .{k_orig});
        if (spec.weight_packing == .packed_2x4_k) {
            const k_bytes = @divExact(k_orig, 2);
            const raw = toRows(stripTags(rhs).transpose(rhs_perm.constSlice()), batch_opt, k_bytes, n_orig);
            break :blk_4b if (raw.dtype() == .i8) raw else raw.bitCast(.i8);
        }
        // Unpacked 4-bit (`.f4e2m1`/`.i4`/`.u4`): move K to the minor axis, pack 2 nibbles/byte into `.i8`, transpose K-major.
        const n_major = toRows(stripTags(rhs).transpose(layout.rhsPerm(false).constSlice()), batch_opt, n_orig, k_orig);
        const k_bytes = @divExact(k_orig, 2);
        if (batched) {
            break :blk_4b n_major.reshape(.{ batch_size, n_orig, k_bytes, 2 }).bitCast(.i8).transpose(.{ 0, 2, 1 });
        }
        break :blk_4b n_major.reshape(.{ n_orig, k_bytes, 2 }).bitCast(.i8).transpose(.{ 1, 0 });
    } else if (rhs_k_major)
        toRows(stripTags(rhs).transpose(rhs_perm.constSlice()), batch_opt, k_orig, n_orig)
    else
        toRows(stripTags(rhs).transpose(rhs_perm.constSlice()), batch_opt, n_orig, k_orig);

    const rs_t = transposeScale(rhs_scale, rhs, rhs_perm.constSlice(), layout.rhs_b);
    const rs_norm = if (rhs_k_major)
        toRows(rs_t, batch_opt, rhs_scale.dim(layout.rhs_k), rhs_scale.dim(layout.rhs_n))
    else
        toRows(rs_t, batch_opt, rhs_scale.dim(layout.rhs_n), rhs_scale.dim(layout.rhs_k));

    const ls_norm: ?Tensor = if (lhs_block_k > 0) blk_ls: {
        const ls = lhs_scale.?;
        const lhs_perm = layout.lhsPerm();
        const ls_t = transposeScale(ls, lhs_src, lhs_perm.constSlice(), layout.lhs_b);
        const ls_raw = toRows(ls_t, batch_opt, m_eff, ls.dim(layout.lhs_k));
        break :blk_ls if (ls_raw.dtype() == .f8e8m0) ls_raw.bitCast(.u8) else ls_raw;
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
        block_n,
        block_k,
        zml.kernel.mosaic_tpu.from(lhs_src.dtype()),
        rs_mtt_dt,
        ls_mtt_dt,
        zml.kernel.mosaic_tpu.from(out_dtype),
        lhs_block_k,
        rhs_k_major,
        packed_4bit,
    );

    const batch_inner = lhs_free_contiguous and p.k_pad == k_orig and p.n_pad == n_orig;
    const m_ax: usize = if (batched and !batch_inner) 1 else 0;
    const lhs_k_ax: usize = if (batched and !batch_inner) 2 else 1;
    const rhs_n_ax: usize = if (rhs_k_major) (if (batched) 2 else 1) else (if (batched) 1 else 0);
    const rhs_k_ax: usize = if (rhs_k_major) (if (batched) 1 else 0) else (if (batched) 2 else 1);

    const lhs_padded = if (batch_inner)
        padHigh(stripTags(lhs_src).reshape(.{ m_eff, batch_size * k_orig }), 0, p.m_pad - m_eff)
    else blk_l: {
        const lhs_perm = layout.lhsPerm();
        const lhs_work = toRows(stripTags(lhs_src).transpose(lhs_perm.constSlice()), batch_opt, m_eff, k_orig);
        break :blk_l padHigh(padHigh(lhs_work, m_ax, p.m_pad - m_eff), lhs_k_ax, p.k_pad - k_orig);
    };
    const rhs_k_orig = if (packed_4bit) @divExact(k_orig, 2) else k_orig;
    const rhs_k_pad = if (packed_4bit) @divExact(p.k_pad, 2) else p.k_pad;
    const rhs_padded = padHigh(padHigh(rhs_work, rhs_n_ax, p.n_pad - n_orig), rhs_k_ax, rhs_k_pad - rhs_k_orig);
    const rhs_scale_prepared = prepareRhsScale(rs_norm, batched, batch_size, p, block_n, block_k, rhs_k_major);

    const out_shape = if (batch_inner)
        Shape.init(.{ p.m_pad, batch_size * p.n_pad }, out_dtype)
    else if (batched)
        Shape.init(.{ batch_size, p.m_pad, p.n_pad }, out_dtype)
    else
        Shape.init(.{ p.m_pad, p.n_pad }, out_dtype);

    const ps_kind: weight_dequant.PostScaleKind = if (ls_norm != null or eff_post_scale == null)
        .none
    else if (eff_post_scale.?.shape().count() == 1)
        .scalar
    else
        .per_channel;

    const cfg: weight_dequant.Cfg = .{
        .batch_size = batch_size,
        .m = p.m_pad,
        .n = p.n_pad,
        .k = p.k_pad,
        .bm = p.bm,
        .bn = p.bn,
        .in_block_size = p.in_block_size,
        .block_n = block_n,
        .block_k = block_k,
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
        .weight_encoding = spec.weight_encoding,
        .packed_4bit = packed_4bit,
        .post_scale_kind = ps_kind,
        .batch_inner = batch_inner,
        .impl = p.impl,
        .capability = cap,
    };

    const out_padded: Tensor = if (ls_norm) |lsn| blk_out: {
        const ls_prepared = prepareLhsScale(cap, lsn, batched, batch_size, p.m_pad, m_eff, cfg.nIn(), cfg.in_block_size, p.k_pad, lhs_block_k);
        break :blk_out weight_dequant.PreQuantKernel.call(
            .{ .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = ls_prepared, .rhs_scale = rhs_scale_prepared },
            .{ .out = out_shape },
            .{ .cfg = cfg, .extras = .{
                .vmem_limit_bytes = p.vmem_limit_bytes,
                .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm },
                .output_memory_spaces = &.{.hbm},
            } },
        ).out;
    } else switch (ps_kind) {
        .none => blk_none: {
            const is_linear_k = weight_dequant.canUseLinearKStream(false, .none, cfg);
            const vmem_io = is_linear_k and weight_dequant.linearKUsesVmemIo(cfg);
            break :blk_none weight_dequant.Kernel.call(
                .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_prepared },
                .{ .out = out_shape },
                .{ .cfg = cfg, .extras = .{
                    .vmem_limit_bytes = p.vmem_limit_bytes,
                    .input_memory_spaces = if (vmem_io)
                        &.{ null, .hbm, null }
                    else if (is_linear_k)
                        &.{ .hbm, .hbm, null }
                    else
                        &.{ .hbm, .hbm, .hbm },
                    .output_memory_spaces = if (vmem_io) &.{} else &.{.hbm},
                } },
            ).out;
        },
        .scalar => blk_ps: {
            const ps_smem = eff_post_scale.?.convert(.f32).reshape(.{1}).bitCast(.i32);
            break :blk_ps weight_dequant.PostScaleScalarKernel.call(
                .{ .post_scale = ps_smem, .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_prepared },
                .{ .out = out_shape },
                .{ .cfg = cfg, .extras = .{
                    .vmem_limit_bytes = p.vmem_limit_bytes,
                    .input_memory_spaces = &.{ null, .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{.hbm},
                } },
            ).out;
        },
        .per_channel => blk_ps: {
            const ps_ch = prepareCompactChannelScale(eff_post_scale.?, null, n_orig, p.n_pad);
            break :blk_ps weight_dequant.PostScaleChannelKernel.call(
                .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_prepared, .post_scale = ps_ch },
                .{ .out = out_shape },
                .{ .cfg = cfg, .extras = .{
                    .vmem_limit_bytes = p.vmem_limit_bytes,
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{.hbm},
                } },
            ).out;
        },
    };

    var final_out = finishOutput(out_padded, result, batch_inner, batched, batch_size, m_ax, p.m_pad, m_eff, p.n_pad, n_orig);
    // Rare path: both block-quantized `lhs_scale` AND external `post_scale` present simultaneously.
    if (ls_norm != null) {
        if (eff_post_scale) |ps| {
            final_out = final_out.convert(.f32).mul(ps.convert(.f32).broad(final_out.shape().withDtype(.f32))).convert(result.dtype());
        }
    }
    return final_out;
}

/// Skeleton 2 (`PostScaledMxu`): `fp8_per_channel` and `fp8_per_tensor` (and INT8 in PR 4).
/// Strictly input-driven (zero weight or activation requantization):
/// - BF16 / F32 / F16 `lhs` -> `.bf16_cast_rhs` (A16W8).
/// - `.f8e4m3fn` `lhs` + `.f8e4m3fn` `rhs` on TPU7x+ -> `.native_fp8` (A8W8 native FP8 MXU).
fn runLocalPostScaled(
    cap: Capability,
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    post_scale: ?Tensor,
    result: Shape,
    layout: Layout,
    spec: QuantSpec,
) Tensor {
    stdx.debug.assert(spec.weight_encoding.isFp8() or spec.weight_encoding == .i8, "scaled_dot: PostScaledMxu supports FP8 and INT8 weights, got {t}", .{spec.weight_encoding});
    stdx.debug.assert(spec.activation != .block_k, "scaled_dot: PostScaledMxu does not support block-K lhs_scale", .{});

    const native_fp8 = lhs.dtype() == .f8e4m3fn and rhs.dtype() == .f8e4m3fn and cap.supportsMatmul(.f8e4m3fn, .f8e4m3fn);
    const mxu_mode: post_scaled.MxuMode = if (native_fp8) .native_fp8 else .bf16_cast_rhs;
    const lhs_unquant = spec.activation.isUnquantized();
    const lhs_src = if (lhs_unquant and lhs.dtype() != .bf16) lhs.convert(.bf16) else lhs;

    const batch_size: i64 = if (layout.lhs_b) |lb| lhs_src.dim(lb) else 1;
    const batched = batch_size > 1;
    const batch_opt: ?i64 = if (batched) batch_size else null;

    var m_eff: i64 = 1;
    for (layout.lhs_free.constSlice()) |ax| m_eff *= lhs_src.dim(ax);
    const k_orig = rhs.dim(layout.rhs_k);
    const n_orig = rhs.dim(layout.rhs_n);

    const rhs_k_major = spec.rhs_k_major;
    const has_lhs_row_scale = spec.activation == .per_row;
    const lhs_scalar: ?Tensor = switch (spec.activation) {
        .per_tensor => if (lhs_scale) |ls| decodeToF32(ls).asScalar() else null,
        else => null,
    };

    const ps_is_channel = if (post_scale) |ps| ps.shape().count() > 1 else false;
    const ps_scalar: ?Tensor = if (post_scale != null and !ps_is_channel) post_scale.?.convert(.f32).asScalar() else null;
    const rhs_scale_kind: post_scaled.RhsScaleKind = if (spec.granularity == .per_channel or ps_is_channel) .per_channel else .scalar;

    const out_dtype: DataType = if (result.dtype() == .bf16 or result.dtype() == .f32) result.dtype() else .f32;
    const p = plan.selectPostScaledPlan(
        cap,
        batch_size,
        m_eff,
        n_orig,
        k_orig,
        zml.kernel.mosaic_tpu.from(lhs_src.dtype()),
        zml.kernel.mosaic_tpu.from(rhs.dtype()),
        zml.kernel.mosaic_tpu.from(out_dtype),
        rhs_k_major,
        native_fp8,
        rhs_scale_kind == .per_channel,
        has_lhs_row_scale,
    );

    const lhs_free_contiguous = blk_c: {
        if (!batched or has_lhs_row_scale) break :blk_c false;
        const lb = layout.lhs_b.?;
        if (lb != @as(i64, @intCast(layout.lhs_free.len)) or layout.lhs_k != lb + 1) break :blk_c false;
        for (layout.lhs_free.constSlice(), 0..) |ax, i| {
            if (ax != @as(i64, @intCast(i))) break :blk_c false;
        }
        break :blk_c true;
    };
    const batch_inner = lhs_free_contiguous and p.k_pad == k_orig and p.n_pad == n_orig;
    const m_ax: usize = if (batched and !batch_inner) 1 else 0;
    const lhs_k_ax: usize = if (batched and !batch_inner) 2 else 1;
    const rhs_n_ax: usize = if (rhs_k_major) (if (batched) 2 else 1) else (if (batched) 1 else 0);
    const rhs_k_ax: usize = if (rhs_k_major) (if (batched) 1 else 0) else (if (batched) 2 else 1);

    const lhs_padded = if (batch_inner)
        padHigh(stripTags(lhs_src).reshape(.{ m_eff, batch_size * k_orig }), 0, p.m_pad - m_eff)
    else blk_l: {
        const lhs_perm = layout.lhsPerm();
        const lhs_work = toRows(stripTags(lhs_src).transpose(lhs_perm.constSlice()), batch_opt, m_eff, k_orig);
        break :blk_l padHigh(padHigh(lhs_work, m_ax, p.m_pad - m_eff), lhs_k_ax, p.k_pad - k_orig);
    };

    const rhs_perm = layout.rhsPerm(rhs_k_major);
    const rhs_work = if (rhs_k_major)
        toRows(stripTags(rhs).transpose(rhs_perm.constSlice()), batch_opt, k_orig, n_orig)
    else
        toRows(stripTags(rhs).transpose(rhs_perm.constSlice()), batch_opt, n_orig, k_orig);
    const rhs_padded = padHigh(padHigh(rhs_work, rhs_n_ax, p.n_pad - n_orig), rhs_k_ax, p.k_pad - k_orig);

    // Fold all scalar factors (per_tensor rhs_scale, per_tensor lhs_scale, scalar post_scale).
    var folded_scalar: ?Tensor = null;
    if (spec.granularity == .per_tensor) {
        folded_scalar = rhs_scale.convert(.f32).asScalar();
    }
    if (lhs_scalar) |ls| {
        folded_scalar = if (folded_scalar) |fs| fs.mul(ls) else ls;
    }
    if (ps_scalar) |ps| {
        folded_scalar = if (folded_scalar) |fs| fs.mul(ps) else ps;
    }

    const lhs_row_prepared: ?Tensor = if (has_lhs_row_scale) blk_lr: {
        const ls_t = transposeScale(lhs_scale.?, lhs_src, layout.lhsPerm().constSlice(), layout.lhs_b);
        const ls_f32 = decodeToF32(toRows(ls_t, batch_opt, m_eff, 1));
        const ls_pad = padHigh(ls_f32, if (batched) 1 else 0, p.m_pad - m_eff);
        const target_shape = if (batched) Shape.init(.{ batch_size, p.m_pad, 128 }, .f32) else Shape.init(.{ p.m_pad, 128 }, .f32);
        break :blk_lr ls_pad.broad(target_shape);
    } else null;

    const out_shape = if (batch_inner)
        Shape.init(.{ p.m_pad, batch_size * p.n_pad }, out_dtype)
    else if (batched)
        Shape.init(.{ batch_size, p.m_pad, p.n_pad }, out_dtype)
    else
        Shape.init(.{ p.m_pad, p.n_pad }, out_dtype);

    const cfg: post_scaled.Cfg = .{
        .batch_size = batch_size,
        .m = p.m_pad,
        .n = p.n_pad,
        .k = p.k_pad,
        .bm = p.bm,
        .bn = p.bn,
        .in_block_size = p.in_block_size,
        .n_lane_mult = p.n_lane_mult,
        .lhs_dtype = zml.kernel.mosaic_tpu.from(lhs_padded.dtype()),
        .rhs_dtype = zml.kernel.mosaic_tpu.from(rhs_padded.dtype()),
        .out_dtype = zml.kernel.mosaic_tpu.from(out_dtype),
        .rhs_k_major = rhs_k_major,
        .mxu_mode = mxu_mode,
        .rhs_scale_kind = rhs_scale_kind,
        .has_lhs_row_scale = has_lhs_row_scale,
        .batch_inner = batch_inner,
        .impl = p.impl,
        .capability = cap,
    };

    const out_padded: Tensor = switch (rhs_scale_kind) {
        .scalar => blk_s: {
            const sc_f32 = folded_scalar orelse Tensor.scalar(1.0, .f32);
            const sc_smem = sc_f32.reshape(.{1}).bitCast(.i32);
            if (lhs_row_prepared) |lr| {
                break :blk_s post_scaled.ScalarLhsRowKernel.call(
                    .{ .scalar_scale = sc_smem, .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = lr },
                    .{ .out = out_shape },
                    .{ .cfg = cfg, .extras = .{
                        .vmem_limit_bytes = p.vmem_limit_bytes,
                        .input_memory_spaces = &.{ null, .hbm, .hbm, .hbm },
                        .output_memory_spaces = &.{.hbm},
                    } },
                ).out;
            }
            break :blk_s post_scaled.ScalarKernel.call(
                .{ .scalar_scale = sc_smem, .lhs = lhs_padded, .rhs = rhs_padded },
                .{ .out = out_shape },
                .{ .cfg = cfg, .extras = .{
                    .vmem_limit_bytes = p.vmem_limit_bytes,
                    .input_memory_spaces = &.{ null, .hbm, .hbm },
                    .output_memory_spaces = &.{.hbm},
                } },
            ).out;
        },
        .per_channel => blk_c: {
            var ch_vec: Tensor = if (spec.granularity == .per_channel) blk_rs: {
                if (rhs_scale.rank() == rhs.rank()) {
                    const rs_t = transposeScale(rhs_scale, rhs, rhs_perm.constSlice(), layout.rhs_b);
                    break :blk_rs if (batched)
                        rs_t.reshape(.{ batch_size, n_orig }).convert(.f32)
                    else
                        rs_t.reshape(.{n_orig}).convert(.f32);
                }
                const rs_1d = stripTags(rhs_scale).reshape(.{n_orig}).convert(.f32);
                break :blk_rs if (batched) rs_1d.broad(Shape.init(.{ batch_size, n_orig }, .f32)) else rs_1d;
            } else blk_ps: {
                const ps_1d = stripTags(post_scale.?).reshape(.{n_orig}).convert(.f32);
                break :blk_ps if (batched) ps_1d.broad(Shape.init(.{ batch_size, n_orig }, .f32)) else ps_1d;
            };
            if (spec.granularity == .per_channel and ps_is_channel) {
                const ps_1d = stripTags(post_scale.?).reshape(.{n_orig}).convert(.f32);
                ch_vec = ch_vec.mul(ps_1d.broad(ch_vec.shape()));
            }
            if (folded_scalar) |fs| {
                ch_vec = ch_vec.mul(fs.broad(ch_vec.shape()));
            }
            const ch_prepared = prepareCompactChannelScale(ch_vec, batch_opt, n_orig, p.n_pad);
            if (lhs_row_prepared) |lr| {
                break :blk_c post_scaled.ChannelLhsRowKernel.call(
                    .{ .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = lr, .rhs_scale = ch_prepared },
                    .{ .out = out_shape },
                    .{ .cfg = cfg, .extras = .{
                        .vmem_limit_bytes = p.vmem_limit_bytes,
                        .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm },
                        .output_memory_spaces = &.{.hbm},
                    } },
                ).out;
            }
            break :blk_c post_scaled.ChannelKernel.call(
                .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = ch_prepared },
                .{ .out = out_shape },
                .{ .cfg = cfg, .extras = .{
                    .vmem_limit_bytes = p.vmem_limit_bytes,
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{.hbm},
                } },
            ).out;
        },
    };

    return finishOutput(out_padded, result, batch_inner, batched, batch_size, m_ax, p.m_pad, m_eff, p.n_pad, n_orig);
}

fn finishOutput(
    out_padded: Tensor,
    result: Shape,
    batch_inner: bool,
    batched: bool,
    batch_size: i64,
    m_ax: usize,
    m_pad: i64,
    m_eff: i64,
    n_pad: i64,
    n_orig: i64,
) Tensor {
    if (batch_inner) {
        var out_2d = out_padded;
        if (m_pad > m_eff) out_2d = out_2d.slice(0, .{ .end = m_eff });
        // Restore `[B, M, N]` logical order; callers that transpose back to `[M, B, N]` cancel this to zero-copy.
        const out_3d = out_2d.reshape(.{ m_eff, batch_size, n_orig }).transpose(.{ 1, 0, 2 });
        const shaped = out_3d.reshape(result.withDtype(out_3d.dtype()));
        return if (out_3d.dtype() == result.dtype()) shaped else shaped.convert(result.dtype());
    }

    var out_sliced = out_padded;
    if (m_pad > m_eff) out_sliced = out_sliced.slice(m_ax, .{ .end = m_eff });
    if (n_pad > n_orig) out_sliced = out_sliced.slice(if (batched) @as(usize, 2) else 1, .{ .end = n_orig });
    const shaped = out_sliced.reshape(result.withDtype(out_sliced.dtype()));
    return if (out_sliced.dtype() == result.dtype()) shaped else shaped.convert(result.dtype());
}

// ==================== Scale Preparation ====================

fn decodeToF32(t: Tensor) Tensor {
    return if (t.dtype() == .u8) t.bitCast(.f8e8m0).convert(.f32) else t.convert(.f32);
}

fn combinePostScale(post_scale: ?Tensor, extra_scalar: ?Tensor) ?Tensor {
    const ps = post_scale orelse return extra_scalar;
    const ex = extra_scalar orelse return ps;
    return ps.convert(.f32).mul(ex.convert(.f32).asScalar().broad(ps.shape().withDtype(.f32)));
}

/// Packs `[B?, n_orig]` per-channel F32 scales into compact `[B?, align8(n_pad / 128), 128] f32`.
fn prepareCompactChannelScale(vec: Tensor, batch_opt: ?i64, n_orig: i64, n_pad: i64) Tensor {
    const n_rows = @divExact(n_pad, 128);
    const n_rows_pad = std.mem.alignForward(i64, n_rows, 8);
    if (batch_opt) |b| {
        const base = stripTags(vec).reshape(.{ b, n_orig }).convert(.f32);
        const padded = padHigh(base, 1, n_pad - n_orig).reshape(.{ b, n_rows, 128 });
        return padHigh(padded, 1, n_rows_pad - n_rows);
    }
    const base = stripTags(vec).reshape(.{n_orig}).convert(.f32);
    const padded = padHigh(base, 0, n_pad - n_orig).reshape(.{ n_rows, 128 });
    return padHigh(padded, 0, n_rows_pad - n_rows);
}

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
    // Keep `.f8e4m3fn` (NVFP4) native (zero upcast to F32).
    const rs_raw = if (rs.dtype() == .f8e8m0) rs.bitCast(.u8) else rs;
    if (rhs_k_major) {
        const k_ax: usize = if (has_batch) 1 else 0;
        const n_ax: usize = if (has_batch) 2 else 1;
        if (block_n > 1) {
            stdx.debug.assert(p.k_s_pad >= rs_raw.dim(k_ax) and p.n_s_pad >= rs_raw.dim(n_ax), "prepareRhsScale: scale pad ({d}, {d}) smaller than rhs_scale ({d}, {d})", .{ p.k_s_pad, p.n_s_pad, rs_raw.dim(k_ax), rs_raw.dim(n_ax) });
            return padHigh(padHigh(rs_raw, k_ax, p.k_s_pad - rs_raw.dim(k_ax)), n_ax, p.n_s_pad - rs_raw.dim(n_ax));
        }
        // K-major `block_n == 1` (`mxfp4`, `nvfp4`, K-major `mxfp8`): `[B?, k_s_pad, n_pad]`
        // (or `[B?, n_in, k_s_pad, n_pad]` when K is tiled across `n_in > 1`).
        if (p.in_block_size == p.k_pad) {
            stdx.debug.assert(p.k_s_pad >= rs_raw.dim(k_ax) and p.n_pad >= rs_raw.dim(n_ax), "prepareRhsScale: K-major block_n=1 scale pad ({d}, {d}) smaller than rhs_scale ({d}, {d})", .{ p.k_s_pad, p.n_pad, rs_raw.dim(k_ax), rs_raw.dim(n_ax) });
            return padHigh(padHigh(rs_raw, k_ax, p.k_s_pad - rs_raw.dim(k_ax)), n_ax, p.n_pad - rs_raw.dim(n_ax));
        }
        const k_blocks_pad = @divExact(p.k_pad, block_k);
        const n_in = @divExact(p.k_pad, p.in_block_size);
        const steps_k_s = @divExact(p.in_block_size, block_k);
        const k_fit = if (rs_raw.dim(k_ax) > k_blocks_pad)
            rs_raw.slice(k_ax, .{ .end = k_blocks_pad })
        else
            padHigh(rs_raw, k_ax, k_blocks_pad - rs_raw.dim(k_ax));
        const padded = padHigh(k_fit, n_ax, p.n_pad - rs_raw.dim(n_ax));
        if (has_batch) {
            return padHigh(padded.reshape(.{ batch_size, n_in, steps_k_s, p.n_pad }), 2, p.k_s_pad - steps_k_s);
        }
        return padHigh(padded.reshape(.{ n_in, steps_k_s, p.n_pad }), 1, p.k_s_pad - steps_k_s);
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

test {
    _ = quant;
    _ = rmsnorm;
}

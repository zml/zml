const zml = @import("zml/core");
const mosaic = @import("zml/kernels/scaled_dot/mosaic_tpu");
const quantization = @import("zml/quantization");

const Tensor = zml.Tensor;
const Shape = zml.Shape;
const Mesh = zml.Mesh;
const Logical = zml.Sharding.Partitioning.Logical;

pub const isAvailable = mosaic.isAvailable;

pub const Opts = struct {
    /// Checkpoint scheme used to select optional TPU7x activation quantization.
    rhs_scheme: ?quantization.Quantization.Scheme = null,
    /// The rhs scale's `[n, k / block]` grid is stored in the 128x4 blocked layout of Blackwell's block-scaled mma,
    /// each device's slice on its own.
    // TODO: fine for now, but we should find a better way to express how a scale is laid out.
    rhs_scale_swizzled: bool = false,
};

pub fn tryCall(lhs: Tensor, rhs: Tensor, lhs_scale: ?Tensor, rhs_scale: Tensor, result: Shape, axes: Tensor.DotAxes, opts: Opts) ?Tensor {
    if (opts.rhs_scale_swizzled or axes.contracting.len != 1 or axes.batching.len != 0) return null;
    const lhs_axis, const rhs_axis = axes.contracting.get(0);
    if (lhs_axis != 1 or rhs_axis != 1 or !supports(lhs, rhs, lhs_scale, rhs_scale, result.dtype())) return null;

    const tpu = zml.Compiler.current().platform.state.tpu;
    const precision = if (opts.rhs_scheme == .fp8_block32 and lhs_scale == null) tpu.dense_precision else .bf16;
    return call(lhs, rhs, lhs_scale, rhs_scale, result, precision, tpu.dense_n_tile);
}

/// The TPU kernel consumes [M,K] activations and [N,K] checkpoint-order weights.
fn supports(lhs: Tensor, rhs: Tensor, lhs_scale: ?Tensor, rhs_scale: Tensor, out_dtype: zml.DataType) bool {
    if (out_dtype != .f32 and out_dtype != .bf16) return false;
    if (!isAvailable(zml.Compiler.current().platform)) return false;
    if (lhs.rank() != 2 or rhs.rank() != 2 or rhs_scale.rank() != 2) return false;
    const k = lhs.dim(1);
    if (k == 0 or lhs.dim(0) == 0 or rhs.dim(0) == 0 or rhs.dim(1) != k or @mod(k, 32) != 0) return false;
    if (rhs.dtype() != .f8e4m3fn or rhs_scale.dtype() != .f8e8m0 or rhs_scale.dim(1) != @divExact(k, 32)) return false;
    if (rhs_scale.dim(0) != rhs.dim(0) and rhs_scale.dim(0) != @divCeil(rhs.dim(0), 32)) return false;
    if (lhs_scale) |scale| {
        return lhs.dtype() == .f8e4m3fn and scale.dtype() == .f8e8m0 and scale.rank() == 2 and
            scale.dim(0) == lhs.dim(0) and scale.dim(1) == @divExact(k, 32);
    }
    return lhs.dtype() == .bf16;
}

const Call = struct {
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    mesh: *const Mesh,
    k_axis: ?Shape.Tag,
    precision: zml.platform.TpuDensePrecision,
    n_tile: mosaic.NTile,

    fn localDot(self: Call, dtype: zml.DataType) Tensor {
        return switch (self.precision) {
            .bf16 => mosaic.localTiled(self.lhs, self.rhs, self.lhs_scale, self.rhs_scale, dtype, self.n_tile),
            .fp8 => blk: {
                // The manual partitioning keeps every K shard on a 32-channel boundary.
                const input = quantization.quantizeBlockFp8(self.lhs, 1, 32, .f8e4m3fn, .f8e8m0);
                break :blk mosaic.localTiled(input.values, self.rhs, input.scales, self.rhs_scale, dtype, self.n_tile);
            },
            .fp8_wide => mosaic.localRebasedFp8(self.lhs, self.rhs, self.rhs_scale, dtype, self.n_tile),
        };
    }

    fn run(self: Call, shape: Shape) Tensor {
        const partial = self.localDot(.f32);
        const sum = if (self.k_axis) |axis| zml.ops.allReduceOnAxis(partial, Tensor.add, self.mesh, axis) else partial;
        return sum.convert(shape.dtype()).withTags(shape.tags());
    }
};

/// A K shard must start on a scale group boundary. Replicate the dimension
/// when the weight's groups cannot be split evenly across the requested axis.
fn shardAxis(shape: Shape, index: usize, group_count: i64, mesh: *const Mesh) ?Shape.Tag {
    if (shape._sharding.mesh != mesh) return null;
    const axis = shape.partition(index).meshAxis() orelse return null;
    const partitions: i64 = @intCast(mesh.grid.axis_sizes[axis]);
    if (partitions == 1 or @mod(shape.dim(index), partitions) != 0 or @mod(group_count, partitions) != 0) return null;
    return mesh.logical.axes.get(axis);
}

fn partition(first: ?Shape.Tag, second: ?Shape.Tag) Logical {
    var src: Shape.TagsArray = .empty;
    var tgt: Shape.TagsArray = .empty;
    for ([_]?Shape.Tag{ first, second }, [_]Shape.Tag{ Shape.toTag(._0), Shape.toTag(._1) }) |maybe_axis, dim| {
        if (maybe_axis) |axis| {
            src.appendAssumeCapacity(dim);
            tgt.appendAssumeCapacity(axis);
        }
    }
    return .{ .mapping = .{ .src = src, .tgt = tgt } };
}

fn call(lhs: Tensor, rhs: Tensor, lhs_scale: ?Tensor, rhs_scale: Tensor, result: Shape, precision: zml.platform.TpuDensePrecision, n_tile: mosaic.NTile) Tensor {
    const compiler = zml.Compiler.current();
    var inputs: Call = .{
        .lhs = lhs,
        .rhs = rhs,
        .lhs_scale = lhs_scale,
        .rhs_scale = rhs_scale,
        .mesh = compiler.platform.replicated_mesh,
        .k_axis = null,
        .precision = precision,
        .n_tile = n_tile,
    };
    if (compiler.manual_computation_depth > 0) {
        return inputs.localDot(result.dtype()).withTags(result.tags());
    }

    const mesh = if (!rhs.shape().isFullyReplicated() and rhs.shape()._sharding.mesh != null)
        rhs.shape()._sharding.mesh.?
    else
        lhs.shape()._sharding.mesh orelse rhs.shape()._sharding.mesh orelse compiler.platform.replicated_mesh;
    // A partial last N group may be split only when each shard still starts at
    // a 32-row boundary. Per-row scales have no such restriction.
    const n_axis = if (rhs_scale.dim(0) == rhs.dim(0) or @mod(rhs.dim(0), 32) == 0)
        shardAxis(rhs.shape(), 0, rhs_scale.dim(0), mesh)
    else
        null;
    const lhs_k = shardAxis(lhs.shape(), 1, rhs_scale.dim(1), mesh);
    const k_axis = shardAxis(rhs.shape(), 1, rhs_scale.dim(1), mesh) orelse if (lhs_k != n_axis) lhs_k else null;
    const lhs_m = shardAxis(lhs.shape(), 0, lhs.dim(0), mesh);
    const m_axis = if (lhs_m != k_axis and lhs_m != n_axis) lhs_m else null;
    const m_k = partition(m_axis, k_axis);
    const n_k = partition(n_axis, k_axis);
    inputs.mesh = mesh;
    inputs.k_axis = k_axis;
    return zml.ops.manualComputation(Call.run, inputs, result, mesh, .{
        .in_specs = .{ .lhs = m_k, .rhs = n_k, .lhs_scale = if (lhs_scale != null) m_k else null, .rhs_scale = n_k },
        .out_specs = partition(m_axis, n_axis),
    });
}

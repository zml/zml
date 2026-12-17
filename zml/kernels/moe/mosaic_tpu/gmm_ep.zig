const std = @import("std");

const stdx = @import("stdx");
const zml = @import("zml/core");
const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const mtt_kernel = zml.kernel.mosaic_tpu;
const quant = @import("zml/kernels/scaled_dot/mosaic_tpu").quant;
const Capability = zml.platform.tpu.ComputeCapability;
const Vmem2D = quant.Vmem2D;

fn floorModI32(b: *mtt.Builder, x: mtt.Value, y: mtt.Value) mtt.Value {
    const c0 = b.constant(.i32, 0);
    const r = b.remsi(x, y);
    const r_nz = b.cmpi(.ne, r, c0);
    const r_neg = b.cmpi(.slt, r, c0);
    return b.select(b.andi(r_neg, r_nz), b.addi(r, y), r);
}

fn floorDivPosI32(b: *mtt.Builder, x: mtt.Value, y: mtt.Value) mtt.Value {
    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const q = b.divsi(x, y);
    const sign = b.subi(
        b.extui(b.cmpi(.sgt, x, c0), .i32),
        b.extui(b.cmpi(.slt, x, c0), .i32),
    );
    const sign_not_pos = b.cmpi(.ne, sign, c1);
    const rem_nz = b.cmpi(.ne, b.remsi(x, y), c0);
    return b.select(b.andi(sign_not_pos, rem_nz), b.subi(q, c1), q);
}

fn ceilDivPosI32(b: *mtt.Builder, x: mtt.Value, y: mtt.Value) mtt.Value {
    return b.divsi(b.addi(x, b.subi(y, b.constant(.i32, 1))), y);
}

pub const Cfg = struct {
    pub const FuseAct = enum {
        none,
        silu,
        relu2,
    };

    size_m: i64,
    size_k: i64,
    size_n: i64,
    size_group: i64,
    /// Total groups in `rhs` when indexing a sub-slice of stacked layers via `group_offset[1]` (0 => `size_group`).
    rhs_num_groups: i64 = 0,
    size_lhs_group: i64,
    tile_m: i64,
    tile_k: i64,
    tile_n: i64,
    block_k: i64 = 0,
    block_n: i64 = 1,
    /// Padded K-block rows of `scales` when `transposed_scales` pads `.block_k` for sublane alignment (0 => `size_k / block_k`).
    scale_k_rows: i64 = 0,
    /// Padded N-block cols of `scales` for `fp8_block128` lane alignment (0 => `ceil(size_n / block_n)`).
    scale_n_cols: i64 = 0,
    scale_dtype: mtt.DType = .f32,
    packed_fp4: bool = false,
    transposed_weights: bool = false,
    transposed_scales: bool = false,
    lhs_dtype: mtt.DType = .bf16,
    rhs_dtype: mtt.DType = .bf16,
    out_dtype: mtt.DType = .bf16,
    acc_dtype: mtt.DType = .f32,
    size_lhs_sublane: i64 = 8,
    fuse_act: FuseAct = .none,
    has_route_weights: bool = false,
    has_global_scale: bool = false,
    weight_rows: i64 = 0,
    swiglu_limit: ?f32 = null,
    swiglu_bias: ?f32 = null,
    capability: Capability = .v7x,

    pub fn lanes(self: Cfg) i64 {
        return self.capability.numLanes();
    }

    pub fn sublanes(self: Cfg) i64 {
        return self.capability.numSublanes();
    }

    pub fn outSizeN(self: Cfg) i64 {
        return switch (self.fuse_act) {
            .none, .relu2 => self.size_n,
            .silu => @divExact(self.size_n, 2),
        };
    }

    pub fn alignedN(self: Cfg) i64 {
        const lane_width = self.lanes();
        return switch (self.fuse_act) {
            .none, .relu2 => @divCeil(self.outSizeN(), lane_width) * lane_width,
            .silu => self.outSizeN(),
        };
    }

    pub fn rhsTileN(self: Cfg) i64 {
        return switch (self.fuse_act) {
            .none, .relu2 => self.tile_n,
            .silu => self.tile_n * 2,
        };
    }

    pub fn rhsGroups(self: Cfg) i64 {
        return if (self.rhs_num_groups != 0) self.rhs_num_groups else self.size_group;
    }

    pub fn maxNumGm(self: Cfg) i64 {
        return self.size_group + @divCeil(self.size_m, self.tile_m) - 1;
    }

    /// Block-scaled weights run `ScaledKernel`, whose grid is `{gm, n, k}` instead of `{n, gm, k}`.
    fn scaled(self: Cfg) bool {
        return self.block_k != 0;
    }

    pub fn scaleKRows(self: Cfg) i64 {
        return if (self.scale_k_rows != 0) self.scale_k_rows else @divExact(self.size_k, self.block_k);
    }

    pub fn scaleNCols(self: Cfg) i64 {
        return if (self.scale_n_cols != 0) self.scale_n_cols else @divCeil(self.size_n, self.block_n);
    }

    /// True when fused SwiGLU tiles `mid` (`tile_n < outSizeN()`) via two pipelined `rhs` windows (gate + up).
    pub fn splitSiluRhs(self: Cfg) bool {
        return self.fuse_act == .silu and self.tile_n < self.outSizeN();
    }
};

fn validateConfig(cfg: Cfg) void {
    std.debug.assert(cfg.size_group <= cfg.size_lhs_group);
    std.debug.assert(cfg.rhs_num_groups == 0 or cfg.rhs_num_groups >= cfg.size_group);
    std.debug.assert(cfg.size_m > 0);
    std.debug.assert(cfg.size_k > 0);
    std.debug.assert(cfg.size_n > 0);
    std.debug.assert(cfg.tile_m > 0);
    std.debug.assert(cfg.tile_k > 0);
    std.debug.assert(cfg.tile_n > 0);
    std.debug.assert(cfg.size_lhs_sublane > 0);
    std.debug.assert(@mod(cfg.size_m, cfg.size_lhs_sublane) == 0);
    std.debug.assert(@divCeil(cfg.size_k, cfg.tile_k) == 1);
    std.debug.assert(@mod(cfg.tile_k, cfg.lanes()) == 0);
    std.debug.assert(@mod(cfg.rhsTileN(), cfg.lanes()) == 0);
    if (cfg.fuse_act != .none) {
        std.debug.assert(@mod(cfg.size_n, 2) == 0);
        std.debug.assert(@mod(cfg.alignedN(), cfg.tile_n) == 0);
        if (cfg.splitSiluRhs()) std.debug.assert(isFp8Block128(cfg));
    } else {
        std.debug.assert(@mod(cfg.alignedN(), cfg.tile_n) == 0);
    }
    std.debug.assert(cfg.acc_dtype == .f32);
}

const Meta = struct {
    group_id: mtt.Value,
    m_offset: mtt.Value,
};

const PipeCtx = struct {
    cfg: Cfg,
    meta: Meta,
    num_gm: mtt.Value,
    group_offset: mtt.Value,
    global_scale: ?mtt.Value = null,
};

fn metaLoad(b: *mtt.Builder, ref: mtt.Value, idx: mtt.Value) mtt.Value {
    return b.scalarLoad(ref, &.{b.toIndex(idx)});
}

fn gridGmId(cfg: Cfg, indices: []const mtt.Value) mtt.Value {
    return indices[if (cfg.scaled()) 0 else 1];
}

fn gridNId(cfg: Cfg, indices: []const mtt.Value) mtt.Value {
    return indices[if (cfg.scaled()) 1 else 0];
}

fn lhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const gm_id = gridGmId(cfg, indices);
    const k_id = indices[2];

    const m_start = metaLoad(b, ctx.meta.m_offset, gm_id);
    const m_end = metaLoad(b, ctx.meta.m_offset, b.addi(gm_id, b.constant(.i32, 1)));
    const sublane = b.constant(.i32, cfg.size_lhs_sublane);
    const row_start = floorDivPosI32(b, m_start, sublane);
    const row_end = ceilDivPosI32(b, m_end, sublane);
    const row_size = b.subi(row_end, row_start);

    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 3) catch @panic("gmm_ep lhsIndexMap OOM");
    out[0] = .{ .slice = .{ .start = row_start, .size = row_size } };
    out[1] = .{ .scalar = b.constant(.i32, 0) };
    out[2] = .{ .scalar = k_id };
    return out;
}

fn expertIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx: *PipeCtx, checkpoint_order: bool) []pipeline.BlockIndex {
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 3) catch @panic("gmm_ep expertIndexMap OOM");
    const gm_id = gridGmId(ctx.cfg, indices);
    const n_id = gridNId(ctx.cfg, indices);
    const k_id = indices[2];
    out[0] = .{ .scalar = metaLoad(b, ctx.meta.group_id, gm_id) };
    out[1] = .{ .scalar = if (checkpoint_order) n_id else k_id };
    out[2] = .{ .scalar = if (checkpoint_order) k_id else n_id };
    return out;
}

fn rhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const out = expertIndexMap(b, indices, ctx, !ctx.cfg.transposed_weights);
    if (ctx.cfg.rhs_num_groups != 0) {
        const rhs_off = b.scalarLoad(ctx.group_offset, &.{b.constIndex(1)});
        out[0] = .{ .scalar = b.addi(out[0].scalar, rhs_off) };
    }
    return out;
}

fn rhsUpIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 3) catch @panic("gmm_ep rhsUpIndexMap OOM");
    const gm_id = gridGmId(ctx.cfg, indices);
    const n_id = gridNId(ctx.cfg, indices);
    const k_id = indices[2];
    const num_n = @divExact(ctx.cfg.outSizeN(), ctx.cfg.tile_n);
    const up_n_id = b.addi(n_id, b.constant(.i32, num_n));
    const gid = metaLoad(b, ctx.meta.group_id, gm_id);
    out[0] = .{ .scalar = if (ctx.cfg.rhs_num_groups != 0)
        b.addi(gid, b.scalarLoad(ctx.group_offset, &.{b.constIndex(1)}))
    else
        gid };
    out[1] = .{ .scalar = if (ctx.cfg.transposed_weights) k_id else up_n_id };
    out[2] = .{ .scalar = if (ctx.cfg.transposed_weights) up_n_id else k_id };
    return out;
}

fn scaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    return expertIndexMap(b, indices, ctx, !ctx.cfg.transposed_scales);
}

/// DMAs an expert's full `[scale_k_rows, scale_n_cols]` block-128 scale matrix once per `gm_id`,
/// skipping redundant scale DMAs across `n_id` tiles.
fn scaleFullExpertIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 3) catch @panic("gmm_ep scaleFullExpertIndexMap OOM");
    const gm_id = gridGmId(ctx.cfg, indices);
    out[0] = .{ .scalar = metaLoad(b, ctx.meta.group_id, gm_id) };
    out[1] = .{ .scalar = b.constant(.i32, 0) };
    out[2] = .{ .scalar = b.constant(.i32, 0) };
    return out;
}

fn outIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const gm_id = gridGmId(cfg, indices);
    const n_id = gridNId(cfg, indices);

    const m_start = metaLoad(b, ctx.meta.m_offset, gm_id);
    const m_end = metaLoad(b, ctx.meta.m_offset, b.addi(gm_id, b.constant(.i32, 1)));
    const sublane = b.constant(.i32, cfg.size_lhs_sublane);
    const row_start = floorDivPosI32(b, m_start, sublane);
    const capped_row_end = floorDivPosI32(b, m_end, sublane);
    const last_row_end = ceilDivPosI32(b, m_end, sublane);
    const row_end = b.select(
        b.cmpi(.eq, gm_id, b.subi(ctx.num_gm, b.constant(.i32, 1))),
        last_row_end,
        capped_row_end,
    );
    const row_size = b.subi(row_end, row_start);

    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 3) catch @panic("gmm_ep outIndexMap OOM");
    out[0] = .{ .slice = .{ .start = row_start, .size = row_size } };
    out[1] = .{ .scalar = b.constant(.i32, 0) };
    out[2] = .{ .scalar = n_id };
    return out;
}

fn indices1DTo3D(b: *mtt.Builder, cfg: Cfg, indices: []const mtt.Value) []const mtt.Value {
    const out = b.arena.allocator().alloc(mtt.Value, 3) catch @panic("gmm_ep indices1DTo3D OOM");
    if (cfg.scaled()) {
        out[0] = indices[0];
        out[1] = b.constant(.i32, 0);
    } else {
        out[0] = b.constant(.i32, 0);
        out[1] = indices[0];
    }
    out[2] = b.constant(.i32, 0);
    return out;
}

/// Adapts a 3D-grid index map to the 1D `{gm}` grid.
fn indexMap1D(comptime map: pipeline.IndexMapFn) pipeline.IndexMapFn {
    return struct {
        fn map1D(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
            const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
            return map(b, indices1DTo3D(b, ctx.cfg, indices), ctx_opaque);
        }
    }.map1D;
}

fn fillMetadata(b: *mtt.Builder, cfg: Cfg, a: anytype) mtt.Value {
    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const group_offset = b.scalarLoad(a.group_offset, &.{b.constIndex(0)});
    const max_num_group = b.addi(group_offset, b.constant(.i32, cfg.size_group));
    b.scalarStore(a.metadata_m_offset, c0, &.{b.constIndex(0)});

    var outer = b.openFor(c0, max_num_group, c1, .{ c0, c0 });
    {
        b.traceStart(10, "outer_group_loop");
        const lhs_group_id = outer.iv;
        const num_gm = outer.carried[0];
        const start_m_offset = outer.carried[1];
        const group_id = b.subi(lhs_group_id, group_offset);
        const group_size = b.scalarLoad(a.group_sizes, &.{b.toIndex(lhs_group_id)});
        const end_m_offset = b.addi(start_m_offset, group_size);
        const sublane = b.constant(.i32, cfg.size_lhs_sublane);
        const local_offset = floorModI32(b, start_m_offset, sublane);
        const aligned_group_size = b.addi(group_size, local_offset);
        const tile_m = b.constant(.i32, cfg.tile_m);
        var curr_num_gm = b.divsi(b.addi(aligned_group_size, b.subi(tile_m, c1)), tile_m);
        const should_process = b.andi(b.cmpi(.sgt, group_size, c0), b.cmpi(.sge, group_id, c0));
        curr_num_gm = b.select(should_process, curr_num_gm, c0);
        const next_num_gm = b.addi(num_gm, curr_num_gm);

        var inner = b.openFor(num_gm, next_num_gm, c1, .{start_m_offset});
        {
            b.traceStart(10, "inner_tm_loop");
            const tm_id = inner.iv;
            const curr_m_offset = inner.carried[0];
            const local = floorModI32(b, curr_m_offset, sublane);
            const tm_room = b.subi(tile_m, local);
            const remaining = b.subi(end_m_offset, curr_m_offset);
            const tm_size = b.minsi(tm_room, remaining);
            const next_m_offset = b.addi(curr_m_offset, tm_size);
            b.scalarStore(a.metadata_group_id, group_id, &.{b.toIndex(tm_id)});
            b.scalarStore(a.metadata_m_offset, curr_m_offset, &.{b.toIndex(tm_id)});
            b.scalarStore(a.metadata_m_offset, next_m_offset, &.{b.toIndex(b.addi(tm_id, c1))});
            b.traceStop();
            inner.yield(.{next_m_offset});
        }

        b.traceStop();
        outer.yield(.{ next_num_gm, end_m_offset });
    }
    return outer.results[0];
}

/// Returns `acc + lhs @ rhs` for row-major `[m, k] @ [k, n]` operands.
fn matmulNN(b: *mtt.Builder, lhs: mtt.Value, rhs: mtt.Value, acc: mtt.Value) mtt.Value {
    return b.matmulOpts(lhs, rhs, acc, .{ .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}) });
}

/// Returns `acc + lhs @ rhs^T` for `[m, k] @ [n, k]^T` operands.
fn matmulNT(b: *mtt.Builder, lhs: mtt.Value, rhs: mtt.Value, acc: mtt.Value) mtt.Value {
    return b.matmulOpts(lhs, rhs, acc, .{ .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{1}, &.{0}, &.{0}, &.{ 0, 0, 1, 0 }, &.{}, &.{}) });
}

/// Returns `acc + lhs^T @ rhs` for `[k, m]^T @ [k, n]` operands.
fn matmulTN(b: *mtt.Builder, lhs: mtt.Value, rhs: mtt.Value, acc: mtt.Value) mtt.Value {
    return b.matmulOpts(lhs, rhs, acc, .{ .dimension_numbers = b.dotDimensionNumbers(&.{0}, &.{0}, &.{1}, &.{1}, &.{ 0, 1, 1, 1 }, &.{}, &.{}) });
}

/// Concatenates column parts along the lanes, at most 16 operands per concatenate.
fn concatColumns(b: *mtt.Builder, parts: []const mtt.Value) mtt.Value {
    if (parts.len == 1) return parts[0];
    const max_concat_inputs = 16;
    if (parts.len <= max_concat_inputs) return b.concatenate(parts, 1);

    const group_parts = b.arena.allocator().alloc(mtt.Value, @divCeil(parts.len, max_concat_inputs)) catch @panic("gmm_ep matmul group parts OOM");
    for (group_parts, 0..) |*group_part, group| {
        const group_slice = parts[group * max_concat_inputs .. @min((group + 1) * max_concat_inputs, parts.len)];
        group_part.* = if (group_slice.len == 1) group_slice[0] else b.concatenate(group_slice, 1);
    }
    return b.concatenate(group_parts, 1);
}

fn matmulByMxuColumns(b: *mtt.Builder, cfg: Cfg, lhs: mtt.Value, rhs: mtt.Value, cols: i64) mtt.Value {
    const mxu_cols = cfg.capability.mxuColumnSize();
    const chunk_cols = if (@mod(cols, mxu_cols) == 0) mxu_cols else cfg.lanes();
    if (!cfg.transposed_weights) {
        if (cols <= chunk_cols) return matmulNT(b, lhs, rhs, b.zeros(&.{ cfg.tile_m, cols }, cfg.acc_dtype));

        std.debug.assert(@mod(cols, chunk_cols) == 0);
        const chunks = @divExact(cols, chunk_cols);
        const parts = b.arena.allocator().alloc(mtt.Value, @intCast(chunks)) catch @panic("gmm_ep matmul parts OOM");
        var rev: i64 = 0;
        while (rev < chunks) : (rev += 1) {
            const chunk = chunks - 1 - rev;
            const rhs_chunk = b.vectorExtractStridedSlice(rhs, &.{ chunk * chunk_cols, 0 }, &.{ chunk_cols, cfg.tile_k }, &.{ 1, 1 });
            parts[@intCast(chunk)] = matmulNT(b, lhs, rhs_chunk, b.zeros(&.{ cfg.tile_m, chunk_cols }, cfg.acc_dtype));
        }
        return concatColumns(b, parts);
    }
    if (cols <= chunk_cols) return matmulNN(b, lhs, rhs, b.zeros(&.{ cfg.tile_m, cols }, cfg.acc_dtype));

    std.debug.assert(@mod(cols, chunk_cols) == 0);
    const chunks = @divExact(cols, chunk_cols);
    const parts = b.arena.allocator().alloc(mtt.Value, @intCast(chunks)) catch @panic("gmm_ep matmul parts OOM");
    var rev: i64 = 0;
    while (rev < chunks) : (rev += 1) {
        const chunk = chunks - 1 - rev;
        const rhs_chunk = b.vectorExtractStridedSlice(rhs, &.{ 0, chunk * chunk_cols }, &.{ cfg.tile_k, chunk_cols }, &.{ 1, 1 });
        parts[@intCast(chunk)] = matmulNN(b, lhs, rhs_chunk, b.zeros(&.{ cfg.tile_m, chunk_cols }, cfg.acc_dtype));
    }
    return concatColumns(b, parts);
}

fn silu(b: *mtt.Builder, x: mtt.Value, shape: []const i64) mtt.Value {
    const one = b.splat(@as(f32, 1.0), shape, .f32);
    const denom = b.addf(one, b.exp(b.negf(x)));
    return b.divf(x, denom);
}

/// Loads the `[rows, cols]` block at `(row, col)` of the current window slot.
fn loadBlock(b: *mtt.Builder, ref: pipeline.RefWindow, row: i64, col: i64, rows: i64, cols: i64) mtt.Value {
    return b.shapeCast(
        b.vectorLoadShape(ref.buf.?, &.{ b.toIndex(ref.slot.?), b.constIndex(row), b.constIndex(col) }, &.{ 1, rows, cols }),
        &.{ rows, cols },
    );
}

/// Whether the TPU supports the dual-MXU 256-column W4A16 MXFP4 path with explicit MXU accumulators.
pub fn supportsDualMxuMx4(cap: Capability) bool {
    return cap.numLanes() == 128 and
        cap.numSublanes() == 8 and
        cap.mxuColumnSize() == 256 and
        cap.numMxus() >= 2 and
        cap.numAccumulators() != null and
        cap.sublaneTiling(.bf16) == 16 and
        cap.supportsMatmul(.bf16, .bf16);
}

/// Whether `cfg` uses 128x128 block-scaled FP8 weights with F32 scales.
pub fn isFp8Block128(cfg: Cfg) bool {
    return !cfg.packed_fp4 and
        cfg.rhs_dtype == .f8e4m3fn and
        cfg.block_k == 128 and
        cfg.block_n == 128 and
        cfg.scale_dtype == .f32;
}

/// Whether the scaled kernel runs the dual-MXU W4A16/W8A16 path (`scaledMatmulMx4Bf16Store`).
/// Supports MXFP4 / MXFP8 (`block_k=32`, E8M0 `.i8` scales, `size_k % 128 == 0`, 32-aligned `scaleKRows`),
/// NVFP4 (`block_k=16`, `.f32` scales, `size_k % 128 == 0`), and FP8 128x128 (`block_k=128, block_n=128`,
/// `.f32` scales, 8-aligned `scaleKRows`, 128-aligned `scaleNCols`, 256-aligned `outSizeN()`). Ignores `tile_n`.
pub fn canUseFastMx4Bf16(cfg: Cfg) bool {
    const supported_rhs = cfg.packed_fp4 or cfg.rhs_dtype == .f8e4m3fn;
    const fp8_b128_ok = isFp8Block128(cfg) and
        cfg.transposed_weights == cfg.transposed_scales and
        @mod(cfg.size_k, 128) == 0 and
        @mod(cfg.outSizeN(), 256) == 0 and
        @mod(cfg.tile_m, 16) == 0 and
        if (cfg.transposed_scales)
            (@mod(cfg.scaleKRows(), 8) == 0 and @mod(cfg.scaleNCols(), 128) == 0)
        else
            (@mod(cfg.scaleNCols(), 8) == 0 and @mod(cfg.scaleKRows(), 128) == 0);
    const supported_scales = (cfg.transposed_weights and cfg.transposed_scales and
        ((cfg.scale_dtype == .i8 and cfg.block_k == 32 and cfg.block_n == 1 and @mod(cfg.size_k, 128) == 0 and @mod(cfg.scaleKRows(), 32) == 0) or
            (cfg.scale_dtype == .f8e4m3fn and cfg.block_k == 16 and cfg.block_n == 1 and @mod(cfg.size_k, 128) == 0 and @mod(cfg.scaleKRows(), 32) == 0) or
            (cfg.scale_dtype == .f32 and cfg.block_k == 16 and cfg.block_n == 1 and @mod(cfg.size_k, 128) == 0))) or
        fp8_b128_ok;
    return supportsDualMxuMx4(cfg.capability) and
        supported_rhs and
        supported_scales and
        cfg.lhs_dtype == .bf16 and
        cfg.size_k >= 256;
}

/// Zero-transpose MXFP4 / MXFP8 / NVFP4 / FP8-block128 W4A16/W8A16 matmul that stores straight
/// into `out_ref_2d`, with optional fused SwiGLU + clamp/bias + routing weights (`.before_down` in
/// `.silu` or `.after_down` in `.none`). Delegates tile dequantization and dual-MXU staging to
/// `scaled_dot/mosaic_tpu/quant`.
fn scaledMatmulMx4Bf16Store(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_ref_2d: mtt.Value,
    rhs_ref: pipeline.RefWindow,
    rhs_up_ref: ?pipeline.RefWindow,
    scales_ref: pipeline.RefWindow,
    route_weights_vmem: ?mtt.Value,
    global_scale_f32: ?mtt.Value,
    m_start: mtt.Value,
    n_id: mtt.Value,
    out_ref_2d: mtt.Value,
) void {
    const n = cfg.tile_n;
    const is_i8_scales = cfg.scale_dtype == .i8;
    const is_fp8_b128 = isFp8Block128(cfg);
    const split_silu = cfg.splitSiluRhs();
    const steps_k: usize = @intCast(@divCeil(cfg.size_k, 256));

    const lhs_spec: quant.lhs.LhsTileSpec = .{
        .lhs_ref = lhs_ref_2d,
        .lhs_dtype = cfg.lhs_dtype,
        .orig_bm = cfg.tile_m,
        .rows = cfg.tile_m,
        .valid_k = cfg.size_k,
        .capability = cfg.capability,
    };
    const LhsLoader = struct {
        spec: quant.lhs.LhsTileSpec,
        pub fn load(self: @This(), builder: *mtt.Builder, k_step: usize) mtt.Value {
            return quant.lhs.loadLhsTileBf16(builder, self.spec, k_step, @intCast(k_step * 256));
        }
    };
    const lhs_loader: LhsLoader = .{ .spec = lhs_spec };

    const max_acc_m: i64 = @as(i64, cfg.capability.numAccumulators().?) * cfg.sublanes();
    const use_staged_mxu = switch (cfg.fuse_act) {
        .silu => true,
        .none, .relu2 => @mod(n, 256) == 0 and @mod(cfg.tile_m, 16) == 0 and cfg.tile_m <= max_acc_m,
    };
    if (use_staged_mxu) {
        if (cfg.fuse_act == .silu) stdx.debug.assert(@mod(n, 256) == 0 and @mod(cfg.tile_m, 16) == 0 and cfg.tile_m <= max_acc_m, "Fused SwiGLU needs tile_n % 256 == 0 and tile_m % 16 == 0 within accumulator capacity {}, got {} and {}", .{ max_acc_m, n, cfg.tile_m });
        const num_dual: i64 = if (cfg.fuse_act == .silu) @divExact(n, 256) else @divFloor(n, 512);
        const has_n_tail = (cfg.fuse_act == .none or cfg.fuse_act == .relu2) and @mod(n, 512) == 256;
        const s_f32_scratch: ?mtt.Value = if (is_i8_scales) b.memRefAlloca(&.{ 32, 512 }, .f32, .vmem) else null;
        const tile_shape: []const i64 = &.{ cfg.tile_m, 256 };
        const n_blk_tile_base: mtt.Value = if (!is_fp8_b128)
            undefined
        else if (@divCeil(cfg.alignedN(), cfg.tile_n) == 1)
            b.constant(.i32, 0)
        else
            b.muli(n_id, b.constant(.i32, @divExact(cfg.tile_n, 128)));

        const PassRhsLoader = struct {
            cfg: Cfg,
            rhs_v: [2]Vmem2D,
            scales_v: Vmem2D,
            rhs_n: [2]i64,
            n_blk: [2]mtt.Value,
            s_f32_scratch: ?mtt.Value,
            fp8_state: [2]quant.loaders.Fp8Block128KMajor.State = .{ .{}, .{} },
            fp8_n_state: [2]quant.loaders.Fp8Block128NMajor.State = .{ .{}, .{} },
            nvfp4_state: [2]quant.loaders.Nvfp4.State = .{ .{}, .{} },

            pub fn load(self: *@This(), builder: *mtt.Builder, lane: usize, k_step: usize) mtt.Value {
                const c = self.cfg;
                const k0: i64 = @intCast(k_step * 256);
                if (isFp8Block128(c)) {
                    if (c.transposed_weights) {
                        const b128_cfg: quant.loaders.Fp8Block128KMajor.Config = .{
                            .size_k = c.size_k,
                            .scale_n_cols = c.scaleNCols(),
                            .scale_dtype = c.scale_dtype,
                            .capability = c.capability,
                        };
                        return quant.loaders.Fp8Block128KMajor.loadTile256x256(
                            builder,
                            b128_cfg,
                            .{ .rhs = self.rhs_v[lane], .scales = self.scales_v, .rhs_n0 = self.rhs_n[lane], .n_blk_start = self.n_blk[lane] },
                            &self.fp8_state[lane],
                            null,
                            k_step,
                            k0,
                        );
                    }
                    const b128_n_cfg: quant.loaders.Fp8Block128NMajor.Config = .{
                        .size_k = c.size_k,
                        .scale_dtype = c.scale_dtype,
                        .capability = c.capability,
                    };
                    return quant.loaders.Fp8Block128NMajor.loadTile256x256(
                        builder,
                        b128_n_cfg,
                        .{ .rhs = self.rhs_v[lane], .scales = self.scales_v, .rhs_n0 = self.rhs_n[lane], .n_blk_start = self.n_blk[lane] },
                        &self.fp8_n_state[lane],
                        k_step,
                        k0,
                    );
                }
                if (c.block_k == 16) {
                    const nv_cfg: quant.loaders.Nvfp4.Config = .{
                        .size_k = c.size_k,
                        .scale_dtype = c.scale_dtype,
                        .capability = c.capability,
                    };
                    return quant.loaders.Nvfp4.loadTile256x256(
                        builder,
                        nv_cfg,
                        .{ .rhs = self.rhs_v[lane], .scales = self.scales_v, .rhs_n0 = self.rhs_n[lane] },
                        &self.nvfp4_state[lane],
                        k_step,
                        k0,
                    );
                }
                const mx_cfg: quant.loaders.Mx4.Config = .{
                    .size_k = c.size_k,
                    .scale_k_rows = c.scaleKRows(),
                    .packed_fp4 = c.packed_fp4,
                    .scale_dtype = c.scale_dtype,
                    .capability = c.capability,
                };
                const k_blk = @divExact(k0, 32);
                const s_off = @mod(k_blk, 32);
                const scratch_n0: i64 = @as(i64, @intCast(lane)) * 256;
                if (s_off == 0) {
                    quant.loaders.Mx4.refreshScratch256(builder, mx_cfg, self.scales_v, self.s_f32_scratch.?, k_blk, self.rhs_n[lane], scratch_n0);
                }
                return quant.loaders.Mx4.loadTile256x256(
                    builder,
                    mx_cfg,
                    .{ .rhs = self.rhs_v[lane], .scales = self.scales_v, .rhs_n0 = self.rhs_n[lane], .scratch_n0 = scratch_n0 },
                    self.s_f32_scratch.?,
                    k0,
                    s_off,
                );
            }
        };

        const PassEpilogue = struct {
            cfg: Cfg,
            tile_shape: []const i64,
            route_weights_vmem: ?mtt.Value,
            global_scale_f32: ?mtt.Value,
            m_start: mtt.Value,
            out_ref_2d: mtt.Value,
            n0: i64,
            n1: i64,

            pub fn apply(self: @This(), builder: *mtt.Builder, res0: mtt.Value, res1_opt: ?mtt.Value) void {
                const c = self.cfg;
                const gs_vec: ?mtt.Value = if (self.global_scale_f32) |gs| builder.splat(gs, self.tile_shape, .f32) else null;
                if (res1_opt) |res1| {
                    switch (c.fuse_act) {
                        .silu => {
                            var gate = if (gs_vec) |g| builder.mulf(res0, g) else res0;
                            var up = if (gs_vec) |g| builder.mulf(res1, g) else res1;
                            if (c.swiglu_limit) |lim| {
                                const hi = builder.splat(lim, self.tile_shape, .f32);
                                const lo = builder.splat(-lim, self.tile_shape, .f32);
                                gate = builder.minimumf(gate, hi);
                                up = builder.maximumf(builder.minimumf(up, hi), lo);
                            }
                            if (c.swiglu_bias) |bias| {
                                up = builder.addf(up, builder.splat(bias, self.tile_shape, .f32));
                            }
                            var act = builder.mulf(silu(builder, gate, self.tile_shape), up);
                            if (self.route_weights_vmem) |rw_vmem| {
                                act = builder.mulf(act, quant.scale.loadRowScaleTile256(builder, rw_vmem, self.m_start, c.tile_m));
                            }
                            const out_tile = if (c.out_dtype == .f32) act else act.to(c.out_dtype);
                            builder.vectorStoreAt(self.out_ref_2d, out_tile, &.{ builder.constIndex(0), builder.constIndex(self.n0) });
                        },
                        .none, .relu2 => {
                            var r0 = if (gs_vec) |g| builder.mulf(res0, g) else res0;
                            var r1 = if (gs_vec) |g| builder.mulf(res1, g) else res1;
                            if (c.fuse_act == .relu2) {
                                const zero_v = builder.zeros(self.tile_shape, .f32);
                                const p0 = builder.maximumf(r0, zero_v);
                                const p1 = builder.maximumf(r1, zero_v);
                                r0 = builder.mulf(p0, p0);
                                r1 = builder.mulf(p1, p1);
                            }
                            if (self.route_weights_vmem) |rw_vmem| {
                                const rw = quant.scale.loadRowScaleTile256(builder, rw_vmem, self.m_start, c.tile_m);
                                r0 = builder.mulf(r0, rw);
                                r1 = builder.mulf(r1, rw);
                            }
                            const out0 = if (c.out_dtype == .f32) r0 else r0.to(c.out_dtype);
                            const out1 = if (c.out_dtype == .f32) r1 else r1.to(c.out_dtype);
                            builder.vectorStoreAt(self.out_ref_2d, out0, &.{ builder.constIndex(0), builder.constIndex(self.n0) });
                            builder.vectorStoreAt(self.out_ref_2d, out1, &.{ builder.constIndex(0), builder.constIndex(self.n1) });
                        },
                    }
                } else {
                    var r0 = if (gs_vec) |g| builder.mulf(res0, g) else res0;
                    if (c.fuse_act == .relu2) {
                        const zero_v = builder.zeros(self.tile_shape, .f32);
                        const p0 = builder.maximumf(r0, zero_v);
                        r0 = builder.mulf(p0, p0);
                    }
                    if (self.route_weights_vmem) |rw_vmem| {
                        r0 = builder.mulf(r0, quant.scale.loadRowScaleTile256(builder, rw_vmem, self.m_start, c.tile_m));
                    }
                    const out0 = if (c.out_dtype == .f32) r0 else r0.to(c.out_dtype);
                    builder.vectorStoreAt(self.out_ref_2d, out0, &.{ builder.constIndex(0), builder.constIndex(self.n0) });
                }
            }
        };

        const transpose_rhs = !cfg.transposed_weights;
        if (cfg.fuse_act != .silu and (num_dual + @intFromBool(has_n_tail)) > 1) {
            // Fuse all N-steps (+ optional 256-col tail) into ONE `tpu.region`, pipelining
            // `k_step = 0` of step `j + 1` across the final `matmulAccLhs` of step `j` (huge
            // win for `down_proj` when `steps_k == 1` or small, where separate regions drain
            // the MXU pipeline on every 512-col strip).
            const CachedLhsLoader = struct {
                inner: @TypeOf(lhs_loader),
                lhs_single: ?mtt.Value,
                pub fn load(self: @This(), builder: *mtt.Builder, k_step: usize) mtt.Value {
                    if (self.lhs_single) |v| return v;
                    return self.inner.load(builder, k_step);
                }
            };
            const cached_lhs: CachedLhsLoader = .{
                .inner = lhs_loader,
                .lhs_single = if (steps_k == 1) lhs_loader.load(b, 0) else null,
            };
            const DirectRhsLoader = struct {
                cfg: Cfg,
                rhs_v: Vmem2D,
                scales_v: Vmem2D,
                n_blk_tile_base: mtt.Value,
                s_f32_scratch: ?mtt.Value,
                fp8_state: [2]quant.loaders.Fp8Block128KMajor.State = .{ .{}, .{} },
                fp8_n_state: [2]quant.loaders.Fp8Block128NMajor.State = .{ .{}, .{} },
                nvfp4_state: [2]quant.loaders.Nvfp4.State = .{ .{}, .{} },

                pub fn resetForNStep(self: *@This(), _: usize) void {
                    self.fp8_state = .{ .{}, .{} };
                    self.fp8_n_state = .{ .{}, .{} };
                    self.nvfp4_state = .{ .{}, .{} };
                }

                pub fn load(self: *@This(), builder: *mtt.Builder, n_off: i64, lane: usize, k_step: usize) mtt.Value {
                    const c = self.cfg;
                    const k0: i64 = @intCast(k_step * 256);
                    if (isFp8Block128(c)) {
                        const n_blk = builder.addi(self.n_blk_tile_base, builder.constant(.i32, @divExact(n_off, 128)));
                        if (c.transposed_weights) {
                            const b128_cfg: quant.loaders.Fp8Block128KMajor.Config = .{
                                .size_k = c.size_k,
                                .scale_n_cols = c.scaleNCols(),
                                .scale_dtype = c.scale_dtype,
                                .capability = c.capability,
                            };
                            return quant.loaders.Fp8Block128KMajor.loadTile256x256(
                                builder,
                                b128_cfg,
                                .{ .rhs = self.rhs_v, .scales = self.scales_v, .rhs_n0 = n_off, .n_blk_start = n_blk },
                                &self.fp8_state[lane],
                                null,
                                k_step,
                                k0,
                            );
                        }
                        const b128_n_cfg: quant.loaders.Fp8Block128NMajor.Config = .{
                            .size_k = c.size_k,
                            .scale_dtype = c.scale_dtype,
                            .capability = c.capability,
                        };
                        return quant.loaders.Fp8Block128NMajor.loadTile256x256(
                            builder,
                            b128_n_cfg,
                            .{ .rhs = self.rhs_v, .scales = self.scales_v, .rhs_n0 = n_off, .n_blk_start = n_blk },
                            &self.fp8_n_state[lane],
                            k_step,
                            k0,
                        );
                    }
                    if (c.block_k == 16) {
                        const nv_cfg: quant.loaders.Nvfp4.Config = .{
                            .size_k = c.size_k,
                            .scale_dtype = c.scale_dtype,
                            .capability = c.capability,
                        };
                        return quant.loaders.Nvfp4.loadTile256x256(
                            builder,
                            nv_cfg,
                            .{ .rhs = self.rhs_v, .scales = self.scales_v, .rhs_n0 = n_off },
                            &self.nvfp4_state[lane],
                            k_step,
                            k0,
                        );
                    }
                    const mx_cfg: quant.loaders.Mx4.Config = .{
                        .size_k = c.size_k,
                        .scale_k_rows = c.scaleKRows(),
                        .packed_fp4 = c.packed_fp4,
                        .scale_dtype = c.scale_dtype,
                        .capability = c.capability,
                    };
                    const k_blk = @divExact(k0, 32);
                    const s_off = @mod(k_blk, 32);
                    const scratch_n0: i64 = @as(i64, @intCast(lane)) * 256;
                    if (s_off == 0) {
                        quant.loaders.Mx4.refreshScratch256(builder, mx_cfg, self.scales_v, self.s_f32_scratch.?, k_blk, n_off, scratch_n0);
                    }
                    return quant.loaders.Mx4.loadTile256x256(
                        builder,
                        mx_cfg,
                        .{ .rhs = self.rhs_v, .scales = self.scales_v, .rhs_n0 = n_off, .scratch_n0 = scratch_n0 },
                        self.s_f32_scratch.?,
                        k0,
                        s_off,
                    );
                }
            };
            const DirectEpilogue = struct {
                cfg: Cfg,
                tile_shape: []const i64,
                route_weights_vmem: ?mtt.Value,
                global_scale_f32: ?mtt.Value,
                m_start: mtt.Value,
                out_ref_2d: mtt.Value,
                pub fn store(self: @This(), builder: *mtt.Builder, n_off: i64, mult: i64, res0: mtt.Value, res1_opt: ?mtt.Value) void {
                    const ep: PassEpilogue = .{
                        .cfg = self.cfg,
                        .tile_shape = self.tile_shape,
                        .route_weights_vmem = self.route_weights_vmem,
                        .global_scale_f32 = self.global_scale_f32,
                        .m_start = self.m_start,
                        .out_ref_2d = self.out_ref_2d,
                        .n0 = n_off,
                        .n1 = if (mult == 2) n_off + 256 else 0,
                    };
                    ep.apply(builder, res0, if (mult == 2) res1_opt else null);
                }
            };
            var direct_rhs: DirectRhsLoader = .{
                .cfg = cfg,
                .rhs_v = Vmem2D.fromWindow(rhs_ref),
                .scales_v = Vmem2D.fromWindow(scales_ref),
                .n_blk_tile_base = n_blk_tile_base,
                .s_f32_scratch = s_f32_scratch,
            };
            quant.mxu.stagedDirectAllN(
                b,
                steps_k,
                @intCast(num_dual),
                has_n_tail,
                2,
                cfg.tile_m,
                transpose_rhs,
                cached_lhs,
                &direct_rhs,
                DirectEpilogue{
                    .cfg = cfg,
                    .tile_shape = tile_shape,
                    .route_weights_vmem = route_weights_vmem,
                    .global_scale_f32 = global_scale_f32,
                    .m_start = m_start,
                    .out_ref_2d = out_ref_2d,
                },
            );
            return;
        }
        var pass: i64 = 0;
        while (pass < num_dual) : (pass += 1) {
            const n0 = pass * (if (cfg.fuse_act == .silu) @as(i64, 256) else @as(i64, 512));
            const rhs1_ref = if (split_silu) rhs_up_ref.? else rhs_ref;
            const n1 = if (cfg.fuse_act == .silu) (if (split_silu) n0 else n + n0) else n0 + 256;
            const n0_blk: mtt.Value = if (is_fp8_b128) b.addi(n_blk_tile_base, b.constant(.i32, @divExact(n0, 128))) else undefined;
            const n1_blk: mtt.Value = if (is_fp8_b128) b.addi(n_blk_tile_base, b.constant(.i32, @divExact(if (cfg.fuse_act == .silu) cfg.outSizeN() + n0 else n1, 128))) else undefined;
            var rhs_loader: PassRhsLoader = .{
                .cfg = cfg,
                .rhs_v = .{ Vmem2D.fromWindow(rhs_ref), Vmem2D.fromWindow(rhs1_ref) },
                .scales_v = Vmem2D.fromWindow(scales_ref),
                .rhs_n = .{ n0, n1 },
                .n_blk = .{ n0_blk, n1_blk },
                .s_f32_scratch = s_f32_scratch,
            };
            quant.mxu.stagedDualMxuPass(b, steps_k, cfg.tile_m, 2, transpose_rhs, lhs_loader, &rhs_loader, PassEpilogue{
                .cfg = cfg,
                .tile_shape = tile_shape,
                .route_weights_vmem = route_weights_vmem,
                .global_scale_f32 = global_scale_f32,
                .m_start = m_start,
                .out_ref_2d = out_ref_2d,
                .n0 = n0,
                .n1 = n1,
            });
        }

        if (has_n_tail) {
            const n0 = num_dual * 512;
            const n0_blk: mtt.Value = if (is_fp8_b128) b.addi(n_blk_tile_base, b.constant(.i32, @divExact(n0, 128))) else undefined;
            var rhs_loader: PassRhsLoader = .{
                .cfg = cfg,
                .rhs_v = .{ Vmem2D.fromWindow(rhs_ref), undefined },
                .scales_v = Vmem2D.fromWindow(scales_ref),
                .rhs_n = .{ n0, 0 },
                .n_blk = .{ n0_blk, undefined },
                .s_f32_scratch = s_f32_scratch,
            };
            quant.mxu.stagedDualMxuPass(b, steps_k, cfg.tile_m, 1, transpose_rhs, lhs_loader, &rhs_loader, PassEpilogue{
                .cfg = cfg,
                .tile_shape = tile_shape,
                .route_weights_vmem = route_weights_vmem,
                .global_scale_f32 = global_scale_f32,
                .m_start = m_start,
                .out_ref_2d = out_ref_2d,
                .n0 = n0,
                .n1 = 0,
            });
        }
        return;
    }

    const s_f32_scratch: ?mtt.Value = if (is_i8_scales) b.memRefAlloca(&.{ 32, 128 }, .f32, .vmem) else null;
    const rhs_v = Vmem2D.fromWindow(rhs_ref);
    const scales_v = Vmem2D.fromWindow(scales_ref);
    const mx_cfg: quant.loaders.Mx4.Config = .{
        .size_k = cfg.size_k,
        .scale_k_rows = cfg.scaleKRows(),
        .packed_fp4 = cfg.packed_fp4,
        .scale_dtype = cfg.scale_dtype,
        .capability = cfg.capability,
    };
    const nv_cfg: quant.loaders.Nvfp4.Config = .{
        .size_k = cfg.size_k,
        .scale_dtype = cfg.scale_dtype,
        .capability = cfg.capability,
    };
    var n0: i64 = 0;
    while (n0 < n) : (n0 += 128) {
        var acc0 = b.zeros(&.{ cfg.tile_m, 128 }, .f32);
        var nv_cached: ?mtt.Value = null;
        for (0..steps_k) |k_step| {
            const k0: i64 = @intCast(k_step * 256);
            const lhs_k = lhs_loader.load(b, k_step);
            const rhs0: mtt.Value = if (cfg.block_k == 16)
                quant.loaders.Nvfp4.loadTile256x128(b, nv_cfg, rhs_v, scales_v, k_step, k0, n0, &nv_cached)
            else blk: {
                const k_blk = @divExact(k0, 32);
                const s_off = @mod(k_blk, 32);
                if (s_off == 0) {
                    const s_rows = @min(@as(i64, 32), cfg.scaleKRows() - k_blk);
                    const s_raw = scales_v.load(b, k_blk, n0, s_rows, 128);
                    b.vectorStoreAt(s_f32_scratch.?, quant.scale.decodeScaleVecToF32(b, s_raw, &.{ s_rows, 128 }, cfg.scale_dtype, cfg.capability), &.{ b.constIndex(0), b.constIndex(0) });
                }
                break :blk quant.loaders.Mx4.loadTile256x128(b, mx_cfg, rhs_v, s_f32_scratch.?, k0, n0, 0, s_off);
            };
            acc0 = matmulNN(b, lhs_k, rhs0, acc0);
        }
        if (global_scale_f32) |gs| {
            acc0 = b.mulf(acc0, b.splat(gs, &.{ cfg.tile_m, 128 }, .f32));
        }
        const out0 = if (cfg.out_dtype == .f32) acc0 else acc0.to(cfg.out_dtype);
        b.vectorStoreAt(out_ref_2d, out0, &.{ b.constIndex(0), b.constIndex(n0) });
    }
}

/// Dequantizes only the current MXU tile; expert weights stay quantized in HBM.
fn scaledMatmul(b: *mtt.Builder, cfg: Cfg, lhs: mtt.Value, rhs_ref: pipeline.RefWindow, scales_ref: pipeline.RefWindow, global_scale_f32: ?mtt.Value) mtt.Value {
    stdx.debug.assert(cfg.fuse_act == .none, "Only the dual-MXU MXFP4 path fuses an activation, got {}", .{cfg.fuse_act});
    const n = cfg.tile_n;
    var acc = b.zeros(&.{ cfg.tile_m, n }, .f32);
    const scale_rows = @divExact(n, cfg.block_n);
    const scale_cols = @divExact(cfg.size_k, cfg.block_k);
    const load_k_rows = if (cfg.transposed_scales) cfg.scaleKRows() else scale_cols;
    const raw_scales = if (cfg.transposed_scales)
        loadBlock(b, scales_ref, 0, 0, load_k_rows, scale_rows)
    else
        loadBlock(b, scales_ref, 0, 0, scale_rows, scale_cols);
    const compact_fp8 = cfg.packed_fp4 and cfg.lhs_dtype == .f8e4m3fn;
    if (compact_fp8) {
        stdx.debug.assert(cfg.capability.supportsMatmul(.f8e4m3fn, .f8e4m3fn), "FP8 MoE activation matmul requires native f8e4m3fn support, got {}", .{cfg.capability});
    }
    const native_mx4 = cfg.packed_fp4 and cfg.scale_dtype == .i8 and (cfg.lhs_dtype == .bf16 or compact_fp8);
    const work_dtype: mtt.DType = if (native_mx4) .bf16 else .f32;
    var channel_scale: ?mtt.Value = null;
    const scales_kn = if (compact_fp8) blk: {
        std.debug.assert(cfg.scale_dtype == .i8 and cfg.block_n == 1);
        // E2M1 magnitudes top out at 6. With the row maximum rebased to 2^6,
        // lifted weights fit E4M3 (peak 384), exactly if exponent span <= 14.
        const unsigned = b.extui(raw_scales, .i32);
        var exponents = if (cfg.transposed_scales) unsigned else b.transpose(unsigned, &.{ 1, 0 });
        if (cfg.transposed_scales and load_k_rows > scale_cols) {
            exponents = b.vectorExtractStridedSlice(exponents, &.{ 0, 0 }, &.{ scale_cols, n }, &.{ 1, 1 });
        }
        const shape = &.{ scale_cols, n };
        const max_e = b.multiReduction(.maxsi, exponents, b.zeros(&.{n}, .i32), &.{0});
        const common = b.maxsi(b.subi(max_e, b.splat(6, &.{n}, .i32)), b.splat(1, &.{n}, .i32));
        // E8M0 reserves 0xff for NaN. Any such K block makes its channel undefined.
        const finite_scale = b.bitCast(b.shli(common, b.splat(23, &.{n}, .i32)), .f32);
        channel_scale = b.select(b.cmpi(.eq, max_e, b.splat(255, &.{n}, .i32)), b.splat(std.math.nan(f32), &.{n}, .f32), finite_scale);
        const scaled = b.subi(b.addi(exponents, b.splat(127, shape, .i32)), b.broadcastTo(common, shape));
        const bits = b.shli(b.maxsi(scaled, b.zeros(shape, .i32)), b.splat(23, shape, .i32));
        break :blk b.bitCast(bits, .f32).to(.bf16);
    } else blk: {
        const decoded = if (cfg.scale_dtype == .i8) b.bitCast(raw_scales, .f8e8m0).to(work_dtype) else raw_scales.to(work_dtype);
        break :blk if (cfg.transposed_scales) decoded else b.transpose(decoded, &.{ 1, 0 });
    };
    const k_step: i64 = cfg.capability.mxuColumnSize();
    var k0: i64 = 0;
    while (k0 < cfg.size_k) : (k0 += k_step) {
        const k = @min(k_step, cfg.size_k - k0);
        const blocks = @divExact(k, cfg.block_k);
        const weights = if (cfg.packed_fp4) blk: {
            const bytes = @divExact(k, 2);
            const packed_bytes = if (cfg.transposed_weights)
                loadBlock(b, rhs_ref, @divExact(k0, 2), 0, bytes, n)
            else
                b.transpose(loadBlock(b, rhs_ref, 0, @divExact(k0, 2), n, bytes), &.{ 1, 0 });
            const fp4 = b.bitCastShape(packed_bytes, &.{ k, n }, .f4e2m1);
            break :blk fp4.to(.bf16).to(work_dtype);
        } else if (cfg.transposed_weights)
            loadBlock(b, rhs_ref, k0, 0, k, n).to(.f32)
        else
            b.transpose(loadBlock(b, rhs_ref, 0, k0, n, k).to(.f32), &.{ 1, 0 });
        const scales = b.vectorExtractStridedSlice(scales_kn, &.{ @divExact(k0, cfg.block_k), 0 }, &.{ blocks, scale_rows }, &.{ 1, 1 });
        const broadcast = b.broadcastTo(b.shapeCast(scales, &.{ blocks, 1, scale_rows, 1 }), &.{ blocks, cfg.block_k, scale_rows, cfg.block_n });
        const rhs = b.mulf(weights, b.shapeCast(broadcast, &.{ k, n })).to(cfg.lhs_dtype);
        const x = b.vectorExtractStridedSlice(lhs, &.{ 0, k0 }, &.{ cfg.tile_m, k }, &.{ 1, 1 });
        acc = matmulNN(b, x, rhs, acc);
    }
    var res = if (channel_scale) |scale| b.mulf(acc, b.broadcastTo(scale, &.{ cfg.tile_m, n })) else acc;
    if (global_scale_f32) |gs| {
        res = b.mulf(res, b.splat(gs, &.{ cfg.tile_m, n }, .f32));
    }
    return res;
}

fn innerBody(
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    scratches: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const gm_id = gridGmId(cfg, indices);

    const lhs_shape = &.{ @divCeil(cfg.tile_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.tile_k };
    const out_shape = &.{ @divCeil(cfg.tile_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.tile_n };
    const rhs_tile_n = cfg.rhsTileN();

    b.traceStart(10, "matmul_first_last");
    const lhs_ref = refs[0].view(b, lhs_shape);
    const lhs_ref_2d = b.memRefReshape(lhs_ref, &.{ cfg.tile_m, cfg.tile_k });
    if (cfg.scaled()) {
        const split_silu = cfg.splitSiluRhs();
        const rhs_up_ref: ?pipeline.RefWindow = if (split_silu) refs[2] else null;
        const scales_idx: usize = if (split_silu) 3 else 2;
        const rw_idx: usize = scales_idx + 1;
        const out_idx: usize = if (cfg.has_route_weights) rw_idx + 1 else rw_idx;
        const out_ref = refs[out_idx].view(b, out_shape);
        const global_scale_f32: ?mtt.Value = if (ctx.global_scale) |gs_ref|
            b.arithBitcast(b.scalarLoad(gs_ref, &.{b.toIndex(metaLoad(b, ctx.meta.group_id, gm_id))}), .f32)
        else
            null;
        if (canUseFastMx4Bf16(cfg)) {
            const out_ref_2d = b.memRefReshape(out_ref, &.{ cfg.tile_m, cfg.tile_n });
            const route_w_vmem: ?mtt.Value = if (cfg.has_route_weights) refs[rw_idx].buf.? else null;
            const m_start = if (cfg.has_route_weights) metaLoad(b, ctx.meta.m_offset, gm_id) else b.constant(.i32, 0);
            const n_id = gridNId(cfg, indices);
            scaledMatmulMx4Bf16Store(b, cfg, lhs_ref_2d, refs[1], rhs_up_ref, refs[scales_idx], route_w_vmem, global_scale_f32, m_start, n_id, out_ref_2d);
        } else {
            std.debug.assert(!cfg.has_route_weights);
            const acc = scaledMatmul(b, cfg, b.refLoad(lhs_ref_2d), refs[1], refs[scales_idx], global_scale_f32);
            // The caller aligns every expert's rows to a complete M tile.
            b.refStore(out_ref, b.shapeCast(acc.to(cfg.out_dtype), out_shape));
        }
        b.traceStop();
        return;
    }
    var lhs = b.refLoad(lhs_ref_2d);
    var rhs = if (cfg.transposed_weights)
        loadBlock(b, refs[1], 0, 0, cfg.tile_k, rhs_tile_n)
    else
        loadBlock(b, refs[1], 0, 0, rhs_tile_n, cfg.tile_k);
    const valid_k = @mod(cfg.size_k, cfg.tile_k);
    if (valid_k != 0) {
        const lhs_2d_shape: []const i64 = &.{ cfg.tile_m, cfg.tile_k };
        const lhs_k_iota = b.iota(lhs_2d_shape, .i32, &.{1});
        lhs = b.select(b.cmpi(.slt, lhs_k_iota, b.splat(@as(i32, @intCast(valid_k)), lhs_2d_shape, .i32)), lhs, b.zeros(lhs_2d_shape, cfg.lhs_dtype));
        const rhs_2d_shape: []const i64 = if (cfg.transposed_weights) &.{ cfg.tile_k, rhs_tile_n } else &.{ rhs_tile_n, cfg.tile_k };
        const k_dim: i32 = if (cfg.transposed_weights) 0 else 1;
        const k_iota = b.iota(rhs_2d_shape, .i32, &.{k_dim});
        const valid = b.splat(@as(i32, @intCast(valid_k)), rhs_2d_shape, .i32);
        rhs = b.select(b.cmpi(.slt, k_iota, valid), rhs, b.zeros(rhs_2d_shape, cfg.rhs_dtype));
    }
    var acc = matmulByMxuColumns(b, cfg, lhs, rhs, rhs_tile_n);

    const m_start = metaLoad(b, ctx.meta.m_offset, gm_id);
    const m_end = metaLoad(b, ctx.meta.m_offset, b.addi(gm_id, b.constant(.i32, 1)));
    const sublane = b.constant(.i32, cfg.size_lhs_sublane);
    const m_offset = b.subi(m_start, floorModI32(b, m_start, sublane));
    const m_start_local = b.subi(m_start, m_offset);
    const m_end_local = b.subi(m_end, m_offset);
    const row_iota = b.iota(&.{ cfg.tile_m, cfg.tile_n }, .i32, &.{0});
    const row_mask = b.andi(
        b.cmpi(.sle, b.broadcastTo(m_start_local, &.{ cfg.tile_m, cfg.tile_n }), row_iota),
        b.cmpi(.slt, row_iota, b.broadcastTo(m_end_local, &.{ cfg.tile_m, cfg.tile_n })),
    );
    acc = b.select(row_mask, acc, b.zeros(&.{ cfg.tile_m, cfg.tile_n }, cfg.acc_dtype));

    const out_slot_i32 = refs[2].slot.?;
    const out_slot = b.toIndex(out_slot_i32);
    b.vectorStoreAt(
        refs[2].buf.?,
        b.shapeCast(b.shapeCast(acc, out_shape).to(cfg.out_dtype), &.{ 1, @divCeil(cfg.tile_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.tile_n }),
        &.{ out_slot, b.constIndex(0), b.constIndex(0), b.constIndex(0) },
    );

    const out_ref = refs[2].view(b, out_shape);
    if (cfg.tile_m == cfg.size_lhs_sublane) {
        const out_value = b.shapeCast(b.refLoad(out_ref), &.{ cfg.tile_m, cfg.tile_n });
        const partial_zero = b.zeros(&.{ cfg.tile_m, cfg.tile_n }, cfg.out_dtype);
        const partial_prev = b.select(
            b.cmpi(.eq, gm_id, b.constant(.i32, 0)),
            partial_zero,
            b.refLoad(scratches[0]),
        );
        const out_accum = b.addf(out_value, partial_prev);
        const out_ref_for_store = refs[2].view(b, out_shape);
        b.refStore(out_ref_for_store, b.shapeCast(out_accum, out_shape));
    } else {
        const first_row = b.shapeCast(
            b.vectorLoadShape(out_ref, &.{ b.constIndex(0), b.constIndex(0), b.constIndex(0) }, &.{ 1, cfg.size_lhs_sublane, cfg.tile_n }),
            &.{ cfg.size_lhs_sublane, cfg.tile_n },
        );
        const partial_zero = b.zeros(&.{ cfg.size_lhs_sublane, cfg.tile_n }, cfg.out_dtype);
        const partial_prev = b.select(
            b.cmpi(.eq, gm_id, b.constant(.i32, 0)),
            partial_zero,
            b.refLoad(scratches[0]),
        );
        const out_accum = b.addf(first_row, partial_prev);
        const out_ref_for_store = refs[2].view(b, out_shape);
        b.vectorStoreAt(
            out_ref_for_store,
            b.shapeCast(out_accum, &.{ 1, cfg.size_lhs_sublane, cfg.tile_n }),
            &.{ b.constIndex(0), b.constIndex(0), b.constIndex(0) },
        );
    }

    const max_partial_row = b.constant(.i32, @divCeil(cfg.tile_m, cfg.size_lhs_sublane) - 1);
    const last_row = b.minsi(floorDivPosI32(b, m_end_local, sublane), max_partial_row);
    const m_end_mod = floorModI32(b, m_end_local, sublane);
    const partial_complete = b.cmpi(.eq, m_end_mod, b.constant(.i32, 0));
    const out_ref_for_partial = refs[2].view(b, out_shape);
    const partial_shape = if (cfg.tile_m == cfg.size_lhs_sublane)
        &.{ cfg.tile_m, cfg.tile_n }
    else
        &.{ cfg.size_lhs_sublane, cfg.tile_n };
    const partial_zero = b.zeros(partial_shape, cfg.out_dtype);
    const partial_row = b.shapeCast(
        b.vectorLoadShape(out_ref_for_partial, &.{ b.toIndex(last_row), b.constIndex(0), b.constIndex(0) }, &.{ 1, cfg.size_lhs_sublane, cfg.tile_n }),
        partial_shape,
    );
    b.refStore(scratches[0], b.select(partial_complete, partial_zero, partial_row));
    b.traceStop();
}

fn innerBody1D(
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    scratches: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    try innerBody(b, indices1DTo3D(b, ctx.cfg, indices), refs, scratches, ctx_opaque);
}

fn runImpl(b: *mtt.Builder, cfg: Cfg, comptime scaled: bool, comptime weighted: bool, comptime has_global_scale: bool) mtt.FinishError!void {
    const storage_factor: i64 = if (cfg.packed_fp4) 2 else 1;
    validateConfig(cfg);
    std.debug.assert(cfg.scaled() == scaled);
    std.debug.assert(cfg.has_route_weights == weighted);
    std.debug.assert(cfg.has_global_scale == has_global_scale);
    if (has_global_scale) std.debug.assert(scaled);
    if (weighted) std.debug.assert(scaled and cfg.weight_rows > 0 and @mod(cfg.weight_rows, 8) == 0);

    const rhs_shape: []const i64 = if (cfg.transposed_weights)
        &.{ cfg.rhsGroups(), @divExact(cfg.size_k, storage_factor), cfg.size_n }
    else
        &.{ cfg.rhsGroups(), cfg.size_n, @divExact(cfg.size_k, storage_factor) };
    const group_offset_len: i64 = if (cfg.rhs_num_groups != 0) 2 else 1;
    const scale_shape: []const i64 = if (!scaled) &.{} else if (cfg.transposed_scales)
        &.{ cfg.size_group, cfg.scaleKRows(), cfg.scaleNCols() }
    else
        &.{ cfg.size_group, cfg.scaleNCols(), cfg.scaleKRows() };
    const a = if (weighted and has_global_scale) try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{group_offset_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .global_scale = .{ .ref = .{ .shape = &.{cfg.size_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
        .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
        .scales = .{ .ref = .{ .shape = scale_shape, .dtype = cfg.scale_dtype, .memory_space = .hbm } },
        .route_weights = .{ .ref = .{ .shape = &.{ cfg.weight_rows, 128 }, .dtype = .f32, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.alignedN() }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        .metadata_group_id = .{ .ref = .{ .shape = &.{cfg.maxNumGm()}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .metadata_m_offset = .{ .ref = .{ .shape = &.{cfg.maxNumGm() + 1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 3,
        .scratch_operands = 2,
    }) else if (weighted) try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{group_offset_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
        .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
        .scales = .{ .ref = .{ .shape = scale_shape, .dtype = cfg.scale_dtype, .memory_space = .hbm } },
        .route_weights = .{ .ref = .{ .shape = &.{ cfg.weight_rows, 128 }, .dtype = .f32, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.alignedN() }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        .metadata_group_id = .{ .ref = .{ .shape = &.{cfg.maxNumGm()}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .metadata_m_offset = .{ .ref = .{ .shape = &.{cfg.maxNumGm() + 1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 2,
        .scratch_operands = 2,
    }) else if (scaled and has_global_scale) try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{group_offset_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .global_scale = .{ .ref = .{ .shape = &.{cfg.size_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
        .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
        .scales = .{ .ref = .{ .shape = scale_shape, .dtype = cfg.scale_dtype, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.alignedN() }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        .metadata_group_id = .{ .ref = .{ .shape = &.{cfg.maxNumGm()}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .metadata_m_offset = .{ .ref = .{ .shape = &.{cfg.maxNumGm() + 1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 3,
        .scratch_operands = 2,
    }) else if (scaled) try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{group_offset_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
        .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
        .scales = .{ .ref = .{ .shape = scale_shape, .dtype = cfg.scale_dtype, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.alignedN() }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        .metadata_group_id = .{ .ref = .{ .shape = &.{cfg.maxNumGm()}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .metadata_m_offset = .{ .ref = .{ .shape = &.{cfg.maxNumGm() + 1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 2,
        .scratch_operands = 2,
    }) else try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{group_offset_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
        .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.alignedN() }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        .partial_out = .{ .ref = .{ .shape = &.{ cfg.size_lhs_sublane, cfg.tile_n }, .dtype = cfg.out_dtype, .role = .scratch } },
        .acc = .{ .ref = .{ .shape = &.{ cfg.tile_m, cfg.tile_n }, .dtype = cfg.acc_dtype, .role = .scratch } },
        .metadata_group_id = .{ .ref = .{ .shape = &.{cfg.maxNumGm()}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .metadata_m_offset = .{ .ref = .{ .shape = &.{cfg.maxNumGm() + 1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 2,
        .scratch_operands = 4,
    });

    const num_k = b.constant(.i32, @divCeil(cfg.size_k, cfg.tile_k));
    const num_n = b.constant(.i32, @divCeil(cfg.alignedN(), cfg.tile_n));
    const num_gm = fillMetadata(b, cfg, a);

    const ctx = b.arena.allocator().create(PipeCtx) catch @panic("gmm_ep PipeCtx OOM");
    ctx.* = .{
        .cfg = cfg,
        .meta = .{ .group_id = a.metadata_group_id, .m_offset = a.metadata_m_offset },
        .num_gm = num_gm,
        .group_offset = a.group_offset,
        .global_scale = if (has_global_scale) a.global_scale else null,
    };

    const rhs_elem_bytes: i64 = switch (cfg.rhs_dtype) {
        .i8, .f8e4m3fn => 1,
        .bf16, .f16 => 2,
        else => 4,
    };
    const scale_elem_bytes: i64 = switch (cfg.scale_dtype) {
        .i8, .f8e4m3fn => 1,
        .bf16, .f16 => 2,
        else => 4,
    };
    const fast_fp8_b128 = canUseFastMx4Bf16(cfg) and isFp8Block128(cfg);
    const split_silu = cfg.splitSiluRhs();
    const rhs_tile_bytes = @divExact(cfg.size_k, storage_factor) * cfg.rhsTileN() * rhs_elem_bytes;
    const scale_tile_bytes: i64 = if (!scaled)
        0
    else if (fast_fp8_b128)
        cfg.scaleKRows() * cfg.scaleNCols() * scale_elem_bytes
    else
        cfg.scaleKRows() * @divExact(cfg.rhsTileN(), cfg.block_n) * scale_elem_bytes;
    const weight_vmem_cap: i64 = @divFloor(@as(i64, @intCast(cfg.capability.vmemCapacityBytes())) * 9, 16);
    const weight_buf_count: usize = if (scaled and 3 * (rhs_tile_bytes + scale_tile_bytes) > weight_vmem_cap) 2 else 3;

    const use_1d_pipeline = @divCeil(cfg.alignedN(), cfg.tile_n) == 1 and @divCeil(cfg.size_k, cfg.tile_k) == 1 and cfg.size_m > cfg.tile_m;
    const lhs_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.size_k },
        .dtype = cfg.lhs_dtype,
        .source_reshape_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.size_k },
        .block_shape = &.{ .{ .bounded_slice = @divCeil(cfg.tile_m, cfg.size_lhs_sublane) }, .{ .blocked = cfg.size_lhs_sublane }, .{ .blocked = cfg.tile_k } },
        .index_map = if (use_1d_pipeline) indexMap1D(lhsIndexMap) else lhsIndexMap,
        .index_map_ctx = ctx,
        .bounded_slice_tiling = 1,
    };
    const rhs_window_n = if (split_silu) cfg.tile_n else cfg.rhsTileN();
    const rhs_spec: pipeline.PipeSpec = .{
        .full_shape = rhs_shape,
        .dtype = cfg.rhs_dtype,
        .block_shape = if (!scaled)
            if (cfg.transposed_weights)
                &.{ .squeezed, .{ .blocked = cfg.tile_k }, .{ .blocked = rhs_window_n } }
            else
                &.{ .squeezed, .{ .blocked = rhs_window_n }, .{ .blocked = cfg.tile_k } }
        else if (cfg.transposed_weights)
            &.{ .squeezed, .{ .blocked = @divExact(cfg.size_k, storage_factor) }, .{ .blocked = rhs_window_n } }
        else
            &.{ .squeezed, .{ .blocked = rhs_window_n }, .{ .blocked = @divExact(cfg.size_k, storage_factor) } },
        .index_map = if (use_1d_pipeline) indexMap1D(rhsIndexMap) else rhsIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = weight_buf_count,
    };
    const rhs_up_spec: pipeline.PipeSpec = .{
        .full_shape = rhs_shape,
        .dtype = cfg.rhs_dtype,
        .block_shape = if (cfg.transposed_weights)
            &.{ .squeezed, .{ .blocked = @divExact(cfg.size_k, storage_factor) }, .{ .blocked = cfg.tile_n } }
        else
            &.{ .squeezed, .{ .blocked = cfg.tile_n }, .{ .blocked = @divExact(cfg.size_k, storage_factor) } },
        .index_map = rhsUpIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = weight_buf_count,
    };
    const out_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.alignedN() },
        .dtype = cfg.out_dtype,
        .source_reshape_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.alignedN() },
        .block_shape = &.{ .{ .bounded_slice = @divCeil(cfg.tile_m, cfg.size_lhs_sublane) }, .{ .blocked = cfg.size_lhs_sublane }, .{ .blocked = cfg.tile_n } },
        .index_map = if (use_1d_pipeline) indexMap1D(outIndexMap) else outIndexMap,
        .index_map_ctx = ctx,
        .bounded_slice_tiling = 1,
    };
    if (scaled) {
        const scale_spec: pipeline.PipeSpec = if (fast_fp8_b128) .{
            .full_shape = scale_shape,
            .dtype = cfg.scale_dtype,
            .block_shape = if (cfg.transposed_scales)
                &.{ .squeezed, .{ .blocked = cfg.scaleKRows() }, .{ .blocked = cfg.scaleNCols() } }
            else
                &.{ .squeezed, .{ .blocked = cfg.scaleNCols() }, .{ .blocked = cfg.scaleKRows() } },
            .index_map = if (use_1d_pipeline) indexMap1D(scaleFullExpertIndexMap) else scaleFullExpertIndexMap,
            .index_map_ctx = ctx,
            .buffer_count = weight_buf_count,
        } else .{
            .full_shape = scale_shape,
            .dtype = cfg.scale_dtype,
            .block_shape = if (cfg.transposed_scales)
                &.{ .squeezed, .{ .blocked = cfg.scaleKRows() }, .{ .blocked = @divExact(cfg.rhsTileN(), cfg.block_n) } }
            else
                &.{ .squeezed, .{ .blocked = @divExact(cfg.rhsTileN(), cfg.block_n) }, .{ .blocked = cfg.scaleKRows() } },
            .index_map = if (use_1d_pipeline) indexMap1D(scaleIndexMap) else scaleIndexMap,
            .index_map_ctx = ctx,
            .buffer_count = weight_buf_count,
        };
        if (weighted) {
            const rw_spec: pipeline.PipeSpec = .{
                .full_shape = &.{ cfg.weight_rows, 128 },
                .dtype = .f32,
                .block_shape = null,
                .index_map = null,
            };
            if (split_silu) {
                return pipeline.emitPipeline(b, &.{ a.lhs, a.rhs, a.rhs, a.scales, a.route_weights, a.out }, &.{ a.metadata_group_id, a.metadata_m_offset }, .{
                    .body = innerBody,
                    .body_ctx = ctx,
                    .grid = &.{ num_gm, num_n, num_k },
                    .in_specs = &.{ lhs_spec, rhs_spec, rhs_up_spec, scale_spec, rw_spec },
                    .out_specs = &.{out_spec},
                });
            }
            return pipeline.emitPipeline(b, &.{ a.lhs, a.rhs, a.scales, a.route_weights, a.out }, &.{ a.metadata_group_id, a.metadata_m_offset }, .{
                .body = if (use_1d_pipeline) innerBody1D else innerBody,
                .body_ctx = ctx,
                .grid = if (use_1d_pipeline) &.{num_gm} else &.{ num_gm, num_n, num_k },
                .in_specs = &.{ lhs_spec, rhs_spec, scale_spec, rw_spec },
                .out_specs = &.{out_spec},
            });
        }
        if (split_silu) {
            return pipeline.emitPipeline(b, &.{ a.lhs, a.rhs, a.rhs, a.scales, a.out }, &.{ a.metadata_group_id, a.metadata_m_offset }, .{
                .body = innerBody,
                .body_ctx = ctx,
                .grid = &.{ num_gm, num_n, num_k },
                .in_specs = &.{ lhs_spec, rhs_spec, rhs_up_spec, scale_spec },
                .out_specs = &.{out_spec},
            });
        }
        return pipeline.emitPipeline(b, &.{ a.lhs, a.rhs, a.scales, a.out }, &.{ a.metadata_group_id, a.metadata_m_offset }, .{
            .body = if (use_1d_pipeline) innerBody1D else innerBody,
            .body_ctx = ctx,
            .grid = if (use_1d_pipeline) &.{num_gm} else &.{ num_gm, num_n, num_k },
            .in_specs = &.{ lhs_spec, rhs_spec, scale_spec },
            .out_specs = &.{out_spec},
        });
    }
    try pipeline.emitPipeline(b, &.{ a.lhs, a.rhs, a.out }, &.{ a.partial_out, a.acc, a.metadata_group_id, a.metadata_m_offset }, .{
        .body = if (use_1d_pipeline) innerBody1D else innerBody,
        .body_ctx = ctx,
        .grid = if (use_1d_pipeline) &.{num_gm} else &.{ num_n, num_gm, num_k },
        .in_specs = &.{ lhs_spec, rhs_spec },
        .out_specs = &.{out_spec},
    });
}

pub fn run(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    // Only the scaled MXFP4 kernel fuses SwiGLU.
    std.debug.assert(cfg.fuse_act == .none);
    return runImpl(b, cfg, false, false, false);
}

fn runScaled(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true, false, false);
}

fn runScaledWeighted(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true, true, false);
}

fn runScaledGlobal(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true, false, true);
}

fn runScaledWeightedGlobal(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true, true, true);
}

pub const ScaledKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "scaled_gmm_ep",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "group_offset", "lhs", "rhs", "scales" },
    .outputs = &.{"out"},
    .run = runScaled,
});

pub const ScaledWeightedKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "scaled_gmm_ep_weighted",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "group_offset", "lhs", "rhs", "scales", "route_weights" },
    .outputs = &.{"out"},
    .run = runScaledWeighted,
});

pub const ScaledGlobalKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "scaled_gmm_ep_global",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "group_offset", "global_scale", "lhs", "rhs", "scales" },
    .outputs = &.{"out"},
    .run = runScaledGlobal,
});

pub const ScaledWeightedGlobalKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "scaled_gmm_ep_weighted_global",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "group_offset", "global_scale", "lhs", "rhs", "scales", "route_weights" },
    .outputs = &.{"out"},
    .run = runScaledWeightedGlobal,
});

pub const TpuKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "gmm_ep_kernel",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "group_offset", "lhs", "rhs" },
    .outputs = &.{"out"},
    .run = run,
});

pub const CombineTokensCfg = struct {
    size_m: i64,
    size_n: i64,
    size_group: i64,
    tokens_pad: i64,
    tok_rows: i64,
    tile_n: i64,
    capability: Capability = .v7x,
};

pub fn supportsCombineTokens(cap: Capability) bool {
    return cap.numLanes() == 128 and
        cap.numSublanes() == 8 and
        cap.mxuColumnSize() == 256 and
        cap.sublaneTiling(.bf16) == 16 and
        cap.supportsMatmul(.bf16, .bf16) and
        cap.vmemCapacityBytes() >= 32 * 1024 * 1024;
}

const CombinePipeCtx = struct {
    cfg: CombineTokensCfg,
    total_rows: mtt.Value,
    num_chunks: mtt.Value,
};

fn combineSrcIndexMap(b: *mtt.Builder, indices: []const mtt.Value, _: ?*anyopaque) []const pipeline.BlockIndex {
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 3) catch @panic("combineSrcIndexMap OOM");
    out[0] = .{ .scalar = indices[1] }; // c_id (chunk of 128 rows)
    out[1] = .{ .scalar = b.constant(.i32, 0) };
    out[2] = .{ .scalar = indices[0] }; // n_id
    return out;
}

fn combineOutIndexMap(b: *mtt.Builder, indices: []const mtt.Value, _: ?*anyopaque) []const pipeline.BlockIndex {
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 2) catch @panic("combineOutIndexMap OOM");
    out[0] = .{ .scalar = b.constant(.i32, 0) };
    out[1] = .{ .scalar = indices[0] }; // n_id
    return out;
}

fn combineInnerBody(
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    scratches: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *CombinePipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const c_id = indices[1];
    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c8 = b.constant(.i32, 8);
    const c128 = b.constant(.i32, 128);
    const c0_idx = b.constIndex(0);

    const is_first = b.cmpi(.eq, c_id, c0);
    const is_last = b.cmpi(.eq, c_id, b.subi(ctx.num_chunks, c1));
    const rem = b.subi(ctx.total_rows, b.muli(c_id, c128));

    // Extract row `c_id` (128 token IDs) from trivial VMEM ref `tok_vmem[tok_rows, 128]`
    // via a sublane-aligned (multiple-of-8) 8x128 load + masked vertical reduction.
    const tok_vmem = refs[0].buf.?;
    const blk_row = b.muli(b.divsi(c_id, c8), c8);
    const sub_row = b.remsi(c_id, c8);
    const tok_8 = b.vectorLoadShape(tok_vmem, &.{ b.toIndex(blk_row), c0_idx }, &.{ 8, 128 });
    const rmask = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(sub_row, &.{ 8, 128 }));
    const tok_1x128 = b.shapeCast(
        b.multiReduction(.add, b.select(rmask, tok_8, b.zeros(&.{ 8, 128 }, .i32)), b.zeros(&.{128}, .i32), &.{0}),
        &.{ 1, 128 },
    );

    const src_ref = refs[1].view(b, &.{ 128, cfg.tile_n });
    const out_ref = refs[2].view(b, &.{ cfg.tokens_pad, cfg.tile_n });
    const acc_ref = scratches[0];
    const sel_ref = scratches[1];

    const m_step: i64 = if (@mod(cfg.tokens_pad, 64) == 0) 64 else if (@mod(cfg.tokens_pad, 32) == 0) 32 else 16;
    std.debug.assert(@mod(cfg.tokens_pad, m_step) == 0);
    const n_step: i64 = 256;
    const src_valid = b.cmpi(.slt, b.iota(&.{ 128, n_step }, .i32, &.{0}), b.broadcastTo(rem, &.{ 128, n_step }));
    const src_zeros = b.zeros(&.{ 128, n_step }, .bf16);
    const sel_ones = b.splat(@as(f32, 1.0), &.{ m_step, 128 }, .bf16);
    const sel_zeros = b.zeros(&.{ m_step, 128 }, .bf16);
    const acc_zeros = b.zeros(&.{ m_step, n_step }, .f32);
    const tok_bc = b.broadcastTo(tok_1x128, &.{ m_step, 128 });

    // Build the `[tokens_pad, 128]` one-hot selection once per chunk; every column strip reuses it.
    {
        var m0: i64 = 0;
        while (m0 < cfg.tokens_pad) : (m0 += m_step) {
            const row_ids = if (m0 == 0)
                b.iota(&.{ m_step, 128 }, .i32, &.{0})
            else
                b.addi(b.iota(&.{ m_step, 128 }, .i32, &.{0}), b.splat(@as(i32, @intCast(m0)), &.{ m_step, 128 }, .i32));
            const sel = b.select(b.cmpi(.eq, row_ids, tok_bc), sel_ones, sel_zeros);
            b.vectorStoreAt(sel_ref, sel, &.{ b.constIndex(m0), c0_idx });
        }
    }

    var col: i64 = 0;
    while (col < cfg.tile_n) : (col += n_step) {
        const src_sub_raw = b.vectorLoadShape(src_ref, &.{ c0_idx, b.constIndex(col) }, &.{ 128, n_step });
        const src_sub = b.select(src_valid, src_sub_raw, src_zeros);
        var m0: i64 = 0;
        while (m0 < cfg.tokens_pad) : (m0 += m_step) {
            const sel = b.vectorLoadShape(sel_ref, &.{ b.constIndex(m0), c0_idx }, &.{ m_step, 128 });
            const acc_prev = b.select(
                is_first,
                acc_zeros,
                b.vectorLoadShape(acc_ref, &.{ b.constIndex(m0), b.constIndex(col) }, &.{ m_step, n_step }),
            );
            const acc_new = matmulNN(b, sel, src_sub, acc_prev);
            b.vectorStoreAt(acc_ref, acc_new, &.{ b.constIndex(m0), b.constIndex(col) });
        }
    }

    // Hoist the final BF16 store outside the inner matmul loop to avoid per-tile control barriers.
    var if_last = b.openIf(is_last);
    {
        var out_col: i64 = 0;
        while (out_col < cfg.tile_n) : (out_col += n_step) {
            var m0: i64 = 0;
            while (m0 < cfg.tokens_pad) : (m0 += m_step) {
                const acc_val = b.vectorLoadShape(acc_ref, &.{ b.constIndex(m0), b.constIndex(out_col) }, &.{ m_step, n_step });
                b.vectorStoreAt(out_ref, acc_val.to(.bf16), &.{ b.constIndex(m0), b.constIndex(out_col) });
            }
        }
    }
    if_last.close();
}

fn runCombineTokens(b: *mtt.Builder, cfg: CombineTokensCfg) mtt.FinishError!void {
    stdx.debug.assert(supportsCombineTokens(cfg.capability), "CombineTokensKernel requires 8x128/256-col BF16 TPU geometry, got {}", .{cfg.capability});
    const lanes: i64 = cfg.capability.numLanes();
    const sublanes: i64 = cfg.capability.numSublanes();
    const mxu_cols: i64 = cfg.capability.mxuColumnSize();
    const bf16_tile: i64 = cfg.capability.sublaneTiling(.bf16);
    std.debug.assert(@mod(cfg.size_m, lanes) == 0);
    std.debug.assert(@mod(cfg.size_n, cfg.tile_n) == 0);
    std.debug.assert(@mod(cfg.tile_n, mxu_cols) == 0);
    std.debug.assert(@mod(cfg.tokens_pad, bf16_tile) == 0);
    std.debug.assert(@mod(cfg.tok_rows, sublanes) == 0);
    std.debug.assert(cfg.tok_rows >= @divExact(cfg.size_m, lanes));

    const a = try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .padded_token_ids = .{ .ref = .{ .shape = &.{ cfg.tok_rows, 128 }, .dtype = .i32, .memory_space = .hbm } },
        .src = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_n }, .dtype = .bf16, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.size_n }, .dtype = .bf16, .memory_space = .hbm, .role = .output } },
        .acc = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.tile_n }, .dtype = .f32, .role = .scratch } },
        .sel = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, 128 }, .dtype = .bf16, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 1,
        .scratch_operands = 2,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c128 = b.constant(.i32, 128);
    var sum_loop = b.openFor(c0, b.constant(.i32, cfg.size_group), c1, .{c0});
    {
        const g_sz = b.scalarLoad(a.group_sizes, &.{b.toIndex(sum_loop.iv)});
        sum_loop.yield(.{b.addi(sum_loop.carried[0], g_sz)});
    }
    const total_rows = sum_loop.results[0];
    const num_chunks = b.maxsi(c1, ceilDivPosI32(b, total_rows, c128));
    const num_n = b.constant(.i32, @divExact(cfg.size_n, cfg.tile_n));

    const ctx = b.arena.allocator().create(CombinePipeCtx) catch @panic("CombinePipeCtx OOM");
    ctx.* = .{
        .cfg = cfg,
        .total_rows = total_rows,
        .num_chunks = num_chunks,
    };

    const tok_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ cfg.tok_rows, 128 },
        .dtype = .i32,
        .block_shape = null,
        .index_map = null,
    };
    const src_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ @divExact(cfg.size_m, 128), 128, cfg.size_n },
        .dtype = .bf16,
        .source_reshape_shape = &.{ @divExact(cfg.size_m, 128), 128, cfg.size_n },
        .block_shape = &.{ .squeezed, .{ .blocked = 128 }, .{ .blocked = cfg.tile_n } },
        .index_map = combineSrcIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 3,
    };
    const out_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ cfg.tokens_pad, cfg.size_n },
        .dtype = .bf16,
        .block_shape = &.{ .{ .blocked = cfg.tokens_pad }, .{ .blocked = cfg.tile_n } },
        .index_map = combineOutIndexMap,
        .index_map_ctx = ctx,
    };

    try pipeline.emitPipeline(b, &.{ a.padded_token_ids, a.src, a.out }, &.{ a.acc, a.sel }, .{
        .body = combineInnerBody,
        .body_ctx = ctx,
        .grid = &.{ num_n, num_chunks },
        .in_specs = &.{ tok_spec, src_spec },
        .out_specs = &.{out_spec},
    });
}

pub const CombineTokensKernel = mtt_kernel.Kernel(CombineTokensCfg, .{
    .name = "moe_combine_tokens",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "padded_token_ids", "src" },
    .outputs = &.{"out"},
    .run = runCombineTokens,
});

pub const GatherTokensCfg = struct {
    size_m: i64,
    size_n: i64,
    size_group: i64,
    tokens: i64,
    tokens_pad: i64,
    tok_rows: i64,
    tile_n: i64,
    capability: Capability = .v7x,
};

const GatherPipeCtx = struct {
    cfg: GatherTokensCfg,
    total_rows: mtt.Value,
    num_chunks: mtt.Value,
};

fn gatherInnerBody(
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    scratches: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *GatherPipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const c_id = indices[1];
    const c8 = b.constant(.i32, 8);
    const c128 = b.constant(.i32, 128);
    const c0_idx = b.constIndex(0);

    const rem = b.subi(ctx.total_rows, b.muli(c_id, c128));

    // Extract row `c_id` (128 token IDs) from trivial VMEM ref `tok_vmem[tok_rows, 128]`.
    const tok_vmem = refs[0].buf.?;
    const blk_row = b.muli(b.divsi(c_id, c8), c8);
    const sub_row = b.remsi(c_id, c8);
    const tok_8 = b.vectorLoadShape(tok_vmem, &.{ b.toIndex(blk_row), c0_idx }, &.{ 8, 128 });
    const rmask = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(sub_row, &.{ 8, 128 }));
    const tok_1x128 = b.shapeCast(
        b.multiReduction(.add, b.select(rmask, tok_8, b.zeros(&.{ 8, 128 }, .i32)), b.zeros(&.{128}, .i32), &.{0}),
        &.{ 1, 128 },
    );

    const src_ref = refs[1].view(b, &.{ cfg.tokens_pad, cfg.tile_n });
    const out_ref = refs[2].view(b, &.{ 128, cfg.tile_n });
    const sel_ref = scratches[0];

    const m_step: i64 = if (@mod(cfg.tokens_pad, 128) == 0)
        128
    else if (@mod(cfg.tokens_pad, 64) == 0)
        64
    else if (@mod(cfg.tokens_pad, 32) == 0)
        32
    else
        16;
    std.debug.assert(@mod(cfg.tokens_pad, m_step) == 0);
    const n_step: i64 = 256;
    const sel_ones = b.splat(@as(f32, 1.0), &.{ m_step, 128 }, .bf16);
    const sel_zeros = b.zeros(&.{ m_step, 128 }, .bf16);
    const acc_zeros = b.zeros(&.{ 128, n_step }, .f32);
    const tok_bc = b.broadcastTo(tok_1x128, &.{ m_step, 128 });
    const tokens_v = b.splat(@as(i32, @intCast(cfg.tokens)), &.{ m_step, 128 }, .i32);
    const rem_valid = b.cmpi(.slt, b.iota(&.{ m_step, 128 }, .i32, &.{1}), b.broadcastTo(rem, &.{ m_step, 128 }));

    // Build `[tokens_pad, 128]` one-hot selection once per 128-row output chunk;
    // every 256-column strip reuses it via `matmulTN` on the dual MXU.
    {
        var m0: i64 = 0;
        while (m0 < cfg.tokens_pad) : (m0 += m_step) {
            const row_ids = if (m0 == 0)
                b.iota(&.{ m_step, 128 }, .i32, &.{0})
            else
                b.addi(b.iota(&.{ m_step, 128 }, .i32, &.{0}), b.splat(@as(i32, @intCast(m0)), &.{ m_step, 128 }, .i32));
            const match = b.andi(b.cmpi(.eq, row_ids, tok_bc), b.andi(b.cmpi(.slt, row_ids, tokens_v), rem_valid));
            const sel = b.select(match, sel_ones, sel_zeros);
            b.vectorStoreAt(sel_ref, sel, &.{ b.constIndex(m0), c0_idx });
        }
    }

    var col: i64 = 0;
    while (col < cfg.tile_n) : (col += n_step) {
        var acc = acc_zeros;
        var m0: i64 = 0;
        while (m0 < cfg.tokens_pad) : (m0 += m_step) {
            const sel = b.vectorLoadShape(sel_ref, &.{ b.constIndex(m0), c0_idx }, &.{ m_step, 128 });
            const src_sub = b.vectorLoadShape(src_ref, &.{ b.constIndex(m0), b.constIndex(col) }, &.{ m_step, n_step });
            acc = matmulTN(b, sel, src_sub, acc);
        }
        b.vectorStoreAt(out_ref, acc.to(.bf16), &.{ c0_idx, b.constIndex(col) });
    }
}

fn runGatherTokens(b: *mtt.Builder, cfg: GatherTokensCfg) mtt.FinishError!void {
    stdx.debug.assert(supportsCombineTokens(cfg.capability), "GatherTokensTcKernel requires 8x128/256-col BF16 TPU geometry, got {}", .{cfg.capability});
    const lanes: i64 = cfg.capability.numLanes();
    const sublanes: i64 = cfg.capability.numSublanes();
    const mxu_cols: i64 = cfg.capability.mxuColumnSize();
    const bf16_tile: i64 = cfg.capability.sublaneTiling(.bf16);
    std.debug.assert(@mod(cfg.size_m, lanes) == 0);
    std.debug.assert(@mod(cfg.size_n, cfg.tile_n) == 0);
    std.debug.assert(@mod(cfg.tile_n, mxu_cols) == 0);
    std.debug.assert(cfg.tokens >= 1 and cfg.tokens <= cfg.tokens_pad);
    std.debug.assert(@mod(cfg.tokens_pad, bf16_tile) == 0);
    std.debug.assert(@mod(cfg.tok_rows, sublanes) == 0);
    std.debug.assert(cfg.tok_rows >= @divExact(cfg.size_m, lanes));

    const a = try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .padded_token_ids = .{ .ref = .{ .shape = &.{ cfg.tok_rows, 128 }, .dtype = .i32, .memory_space = .hbm } },
        .src = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.size_n }, .dtype = .bf16, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_n }, .dtype = .bf16, .memory_space = .hbm, .role = .output } },
        .sel = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, 128 }, .dtype = .bf16, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 1,
        .scratch_operands = 1,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c128 = b.constant(.i32, 128);
    var sum_loop = b.openFor(c0, b.constant(.i32, cfg.size_group), c1, .{c0});
    {
        const g_sz = b.scalarLoad(a.group_sizes, &.{b.toIndex(sum_loop.iv)});
        sum_loop.yield(.{b.addi(sum_loop.carried[0], g_sz)});
    }
    const total_rows = sum_loop.results[0];
    const num_chunks = b.maxsi(c1, ceilDivPosI32(b, total_rows, c128));
    const num_n = b.constant(.i32, @divExact(cfg.size_n, cfg.tile_n));

    const ctx = b.arena.allocator().create(GatherPipeCtx) catch @panic("GatherPipeCtx OOM");
    ctx.* = .{
        .cfg = cfg,
        .total_rows = total_rows,
        .num_chunks = num_chunks,
    };

    const tok_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ cfg.tok_rows, 128 },
        .dtype = .i32,
        .block_shape = null,
        .index_map = null,
    };
    const src_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ cfg.tokens_pad, cfg.size_n },
        .dtype = .bf16,
        .block_shape = &.{ .{ .blocked = cfg.tokens_pad }, .{ .blocked = cfg.tile_n } },
        .index_map = combineOutIndexMap,
        .index_map_ctx = ctx,
    };
    const out_spec: pipeline.PipeSpec = .{
        .full_shape = &.{ @divExact(cfg.size_m, 128), 128, cfg.size_n },
        .dtype = .bf16,
        .source_reshape_shape = &.{ @divExact(cfg.size_m, 128), 128, cfg.size_n },
        .block_shape = &.{ .squeezed, .{ .blocked = 128 }, .{ .blocked = cfg.tile_n } },
        .index_map = combineSrcIndexMap,
        .index_map_ctx = ctx,
    };

    try pipeline.emitPipeline(b, &.{ a.padded_token_ids, a.src, a.out }, &.{a.sel}, .{
        .body = gatherInnerBody,
        .body_ctx = ctx,
        .grid = &.{ num_n, num_chunks },
        .in_specs = &.{ tok_spec, src_spec },
        .out_specs = &.{out_spec},
    });
}

pub const GatherTokensTcKernel = mtt_kernel.Kernel(GatherTokensCfg, .{
    .name = "moe_gather_tokens_tc",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "padded_token_ids", "src" },
    .outputs = &.{"out"},
    .run = runGatherTokens,
});

pub const CombineTokensRmsNormCfg = struct {
    size_m: i64,
    size_n: i64,
    size_group: i64,
    scale_rows: i64,
    tokens: i64,
    tokens_pad: i64,
    eps_bits: u32,
    has_scale: bool,
    scale_per_expert: bool,
    capability: Capability = .v7x,
};

/// Fused per-route RMSNorm + optional per-expert scale + BF16 round + F32 routing weight +
/// token reduction directly over active `gmm_ep` aligned rows in HBM.
/// Replaces `gatherRowsSc` + XLA `rmsNorm` + `gather(scale)` + `argsort` + `gather` + `sumRoutes`
/// while matching `api.sumNormalizedRoutes` precision bit-for-bit.
fn runCombineTokensRmsNorm(b: *mtt.Builder, cfg: CombineTokensRmsNormCfg) mtt.FinishError!void {
    const lanes: i64 = cfg.capability.numLanes();
    const sublanes: i64 = cfg.capability.numSublanes();
    const bf16_tile: i64 = cfg.capability.sublaneTiling(.bf16);
    std.debug.assert(lanes == 128 and sublanes == 8 and bf16_tile == 16);
    std.debug.assert(@mod(cfg.size_m, 16) == 0 and cfg.size_m >= 16);
    std.debug.assert(@mod(cfg.size_n, lanes) == 0 and cfg.size_n >= lanes);
    std.debug.assert(cfg.tokens >= 1 and cfg.tokens <= cfg.tokens_pad and @mod(cfg.tokens_pad, 16) == 0 and cfg.tokens_pad >= 16);
    std.debug.assert(@mod(cfg.scale_rows, sublanes) == 0 and cfg.scale_rows >= sublanes);

    const max_blks: i64 = @divExact(cfg.size_m, 16);
    const a = try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .padded_token_ids = .{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .aligned_weights = .{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .src = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_n }, .dtype = .bf16, .memory_space = .hbm } },
        .scale = .{ .ref = .{ .shape = &.{ cfg.scale_rows, cfg.size_n }, .dtype = .f32, .memory_space = .vmem } },
        .out = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.size_n }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
        .acc = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.size_n }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .src_buf = .{ .ref = .{ .shape = &.{ 2, 16, cfg.size_n }, .dtype = .bf16, .memory_space = .vmem, .role = .scratch } },
        .norm_buf = .{ .ref = .{ .shape = &.{ 16, cfg.size_n }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .blk_row_smem = .{ .ref = .{ .shape = &.{max_blks}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .blk_exp_smem = .{ .ref = .{ .shape = &.{max_blks}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .blk_cnt_smem = .{ .ref = .{ .shape = &.{max_blks}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .n_blks_smem = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .dma_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .tc,
        .dimension_semantics = &.{},
        .scalar_prefetch = 3,
        .scratch_operands = 8,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c8 = b.constant(.i32, 8);
    const c16 = b.constant(.i32, 16);
    const tokens_c = b.constant(.i32, cfg.tokens);
    const c0_idx = b.constIndex(0);
    const strip: i64 = if (@mod(cfg.size_n, 256) == 0) 256 else 128;
    const num_strips: usize = @intCast(@divExact(cfg.size_n, strip));
    const t_tiles: usize = @intCast(@divExact(cfg.tokens_pad, 16));

    const eps: f32 = @bitCast(cfg.eps_bits);
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(cfg.size_n));
    const inv_d_vec = b.splat(inv_d, &.{ 16, strip }, .f32);
    const eps_vec = b.splat(eps, &.{ 16, strip }, .f32);
    const zero_16_s = b.zeros(&.{ 16, strip }, .f32);
    const zero_16 = b.zeros(&.{16}, .f32);
    const zero_8_i32 = b.zeros(&.{ 8, strip }, .i32);
    const iota_8_r0 = b.iota(&.{ 8, strip }, .i32, &.{0});

    // Step 1: Compact all active 16-row blocks into SMEM for double-buffered async DMA.
    b.scalarStore(a.n_blks_smem, c0, &.{c0_idx});
    var e_lp = b.openFor(c0, b.constant(.i32, cfg.size_group), c1, .{c0});
    {
        const e = e_lp.iv;
        const row_base = e_lp.carried[0];
        const gs_e = b.scalarLoad(a.group_sizes, &.{b.toIndex(e)});

        var if_e = b.openIf(b.cmpi(.sgt, gs_e, c0));
        {
            var r_lp = b.openFor(c0, gs_e, c16, .{});
            {
                const row_start = b.addi(row_base, r_lp.iv);
                var cnt_lp = b.openFor(c0, c16, c1, .{c0});
                {
                    const t_id = b.scalarLoad(a.padded_token_ids, &.{b.toIndex(b.addi(row_start, cnt_lp.iv))});
                    const t_valid = b.andi(b.cmpi(.sge, t_id, c0), b.cmpi(.slt, t_id, tokens_c));
                    cnt_lp.yield(.{b.addi(cnt_lp.carried[0], b.extui(t_valid, .i32))});
                }
                const active_cnt = cnt_lp.results[0];
                var if_act = b.openIf(b.cmpi(.sgt, active_cnt, c0));
                {
                    const cur_n = b.scalarLoad(a.n_blks_smem, &.{c0_idx});
                    const n_idx = b.toIndex(cur_n);
                    b.scalarStore(a.blk_row_smem, row_start, &.{n_idx});
                    b.scalarStore(a.blk_exp_smem, e, &.{n_idx});
                    b.scalarStore(a.blk_cnt_smem, active_cnt, &.{n_idx});
                    b.scalarStore(a.n_blks_smem, b.addi(cur_n, c1), &.{c0_idx});
                }
                if_act.close();
                r_lp.close();
            }
        }
        if_e.close();
        e_lp.yield(.{b.addi(row_base, gs_e)});
    }
    const n_blks = b.scalarLoad(a.n_blks_smem, &.{c0_idx});

    // Overlap block 0 prefetch with zeroing the FP32 token accumulator in VMEM!
    var if_pref0 = b.openIf(b.cmpi(.sgt, n_blks, c0));
    {
        const row0 = b.assumeMultiple(b.scalarLoad(a.blk_row_smem, &.{c0_idx}), 16);
        const src0 = b.memRefSlice(a.src, &.{ row0, c0 }, &.{ 16, cfg.size_n }, &.{});
        const dst0 = b.memRefSqueeze(b.memRefSlice(a.src_buf, &.{ c0, c0, c0 }, &.{ 1, 16, cfg.size_n }, &.{}), &.{ 16, cfg.size_n });
        b.enqueueDma(src0, dst0, b.semAt(a.dma_sem, &.{c0}), .{});
    }
    if_pref0.close();

    // Zero the FP32 token accumulator in VMEM (hidden behind block 0 DMA).
    for (0..t_tiles) |tt| {
        const t0_idx = b.constIndex(@as(i64, @intCast(tt)) * 16);
        for (0..num_strips) |ci| {
            b.vectorStoreAt(a.acc, zero_16_s, &.{ t0_idx, b.constIndex(@as(i64, @intCast(ci)) * strip) });
        }
    }

    // Step 2: Double-buffered async DMA + compute over active blocks only.
    var bi_lp = b.openFor(c0, n_blks, c1, .{});
    {
        const bi = bi_lp.iv;
        const cur = b.andi(bi, c1);
        const nxt = b.subi(c1, cur);
        const row_start = b.assumeMultiple(b.scalarLoad(a.blk_row_smem, &.{b.toIndex(bi)}), 16);
        const e = b.scalarLoad(a.blk_exp_smem, &.{b.toIndex(bi)});
        const active_cnt = b.scalarLoad(a.blk_cnt_smem, &.{b.toIndex(bi)});

        // Issue next block's async DMA BEFORE waiting on current block.
        const next_bi = b.addi(bi, c1);
        var if_pref = b.openIf(b.cmpi(.slt, next_bi, n_blks));
        {
            const next_row = b.assumeMultiple(b.scalarLoad(a.blk_row_smem, &.{b.toIndex(next_bi)}), 16);
            const next_src = b.memRefSlice(a.src, &.{ next_row, c0 }, &.{ 16, cfg.size_n }, &.{});
            const next_dst = b.memRefSqueeze(b.memRefSlice(a.src_buf, &.{ nxt, c0, c0 }, &.{ 1, 16, cfg.size_n }, &.{}), &.{ 16, cfg.size_n });
            b.enqueueDma(next_src, next_dst, b.semAt(a.dma_sem, &.{nxt}), .{});
        }
        if_pref.close();

        const cur_src = b.memRefSlice(a.src, &.{ row_start, c0 }, &.{ 16, cfg.size_n }, &.{});
        const cur_buf = b.memRefSqueeze(b.memRefSlice(a.src_buf, &.{ cur, c0, c0 }, &.{ 1, 16, cfg.size_n }, &.{}), &.{ 16, cfg.size_n });
        b.waitDma2(b.semAt(a.dma_sem, &.{cur}), cur_src, cur_buf, .{});

        const e_eff = if (cfg.scale_per_expert) e else c0;
        const e_blk = b.assumeMultiple(b.muli(b.divsi(e_eff, c8), c8), 8);
        const e_blk_idx = b.toIndex(e_blk);
        const e_sub_v = b.splat(b.remsi(e_eff, c8), &.{ 8, strip }, .i32);

        // Pass 1: vectorized sum-of-squares across all `size_n` columns for all 16 rows.
        var sum_sq = zero_16_s;
        for (0..num_strips) |ci| {
            const c_idx = b.constIndex(@as(i64, @intCast(ci)) * strip);
            const xf = b.vectorLoadShape(cur_buf, &.{ c0_idx, c_idx }, &.{ 16, strip }).to(.f32);
            sum_sq = b.addf(sum_sq, b.mulf(xf, xf));
        }
        const sum_1d = b.multiReduction(.add, sum_sq, zero_16, &.{1});
        const sum_s = b.broadcastTo(b.shapeCast(sum_1d, &.{ 16, 1 }), &.{ 16, strip });
        const inv_rms = b.rsqrt(b.addf(b.mulf(sum_s, inv_d_vec), eps_vec));

        // Fast path for `active_cnt == 1` (the common decode case): fuse norm, scale, BF16 round,
        // routing weight, and token accumulate in ONE pass with zero `norm_buf` traffic.
        var if_one = b.openIfElse(b.cmpi(.eq, active_cnt, c1), .{});
        {
            {
                const row0_idx = b.toIndex(row_start);
                const tok_id = b.scalarLoad(a.padded_token_ids, &.{row0_idx});
                const w_i32 = b.scalarLoad(a.aligned_weights, &.{row0_idx});
                const w_vec = b.bitCast(b.splat(w_i32, &.{ 8, strip }, .i32), .f32);

                const tok_blk = b.assumeMultiple(b.muli(b.divsi(tok_id, c8), c8), 8);
                const tok_blk_idx = b.toIndex(tok_blk);
                const tok_mask = b.cmpi(.eq, iota_8_r0, b.splat(b.remsi(tok_id, c8), &.{ 8, strip }, .i32));

                const inv_lo = b.vectorExtractStridedSlice(inv_rms, &.{ 0, 0 }, &.{ 8, strip }, &.{ 1, 1 });
                const inv_row0 = b.dynamicGather(inv_lo, zero_8_i32, &.{0});

                for (0..num_strips) |ci| {
                    const c_idx = b.constIndex(@as(i64, @intCast(ci)) * strip);
                    const xf16 = b.vectorLoadShape(cur_buf, &.{ c0_idx, c_idx }, &.{ 16, strip }).to(.f32);
                    const xf_lo = b.vectorExtractStridedSlice(xf16, &.{ 0, 0 }, &.{ 8, strip }, &.{ 1, 1 });
                    const x_row0 = b.dynamicGather(xf_lo, zero_8_i32, &.{0});
                    var y = b.mulf(x_row0, inv_row0);
                    if (cfg.has_scale) {
                        const g8 = b.vectorLoadShape(a.scale, &.{ e_blk_idx, c_idx }, &.{ 8, strip });
                        y = b.mulf(y, b.dynamicGather(g8, e_sub_v, &.{0}));
                    }
                    const weighted = b.mulf(y.to(.bf16).to(.f32), w_vec);
                    const acc_8 = b.vectorLoadShape(a.acc, &.{ tok_blk_idx, c_idx }, &.{ 8, strip });
                    b.vectorStoreAt(a.acc, b.select(tok_mask, b.addf(acc_8, weighted), acc_8), &.{ tok_blk_idx, c_idx });
                }
            }

            if_one.elseBranch();
            {
                // Multi-route block (`active_cnt > 1`): normalize all 16 rows once, then scatter-add.
                for (0..num_strips) |ci| {
                    const c_idx = b.constIndex(@as(i64, @intCast(ci)) * strip);
                    const xf = b.vectorLoadShape(cur_buf, &.{ c0_idx, c_idx }, &.{ 16, strip }).to(.f32);
                    var y = b.mulf(xf, inv_rms);
                    if (cfg.has_scale) {
                        const g8 = b.vectorLoadShape(a.scale, &.{ e_blk_idx, c_idx }, &.{ 8, strip });
                        const g_row8 = b.dynamicGather(g8, e_sub_v, &.{0});
                        y = b.mulf(y, b.concatenate(&.{ g_row8, g_row8 }, 0));
                    }
                    b.vectorStoreAt(a.norm_buf, y.to(.bf16).to(.f32), &.{ c0_idx, c_idx });
                }

                var k_lp = b.openFor(c0, active_cnt, c1, .{});
                {
                    const r = k_lp.iv;
                    const row_idx = b.toIndex(b.addi(row_start, r));
                    const tok_id = b.scalarLoad(a.padded_token_ids, &.{row_idx});
                    const w_i32 = b.scalarLoad(a.aligned_weights, &.{row_idx});
                    const w_vec = b.bitCast(b.splat(w_i32, &.{ 8, strip }, .i32), .f32);

                    const r_blk = b.assumeMultiple(b.muli(b.divsi(r, c8), c8), 8);
                    const r_blk_idx = b.toIndex(r_blk);
                    const r_sub_v = b.splat(b.remsi(r, c8), &.{ 8, strip }, .i32);

                    const tok_blk = b.assumeMultiple(b.muli(b.divsi(tok_id, c8), c8), 8);
                    const tok_blk_idx = b.toIndex(tok_blk);
                    const tok_mask = b.cmpi(.eq, iota_8_r0, b.splat(b.remsi(tok_id, c8), &.{ 8, strip }, .i32));

                    for (0..num_strips) |ci| {
                        const c_idx = b.constIndex(@as(i64, @intCast(ci)) * strip);
                        const y_8 = b.vectorLoadShape(a.norm_buf, &.{ r_blk_idx, c_idx }, &.{ 8, strip });
                        const y_row8 = b.dynamicGather(y_8, r_sub_v, &.{0});
                        const acc_8 = b.vectorLoadShape(a.acc, &.{ tok_blk_idx, c_idx }, &.{ 8, strip });
                        b.vectorStoreAt(a.acc, b.select(tok_mask, b.addf(acc_8, b.mulf(y_row8, w_vec)), acc_8), &.{ tok_blk_idx, c_idx });
                    }
                    k_lp.close();
                }
            }
            if_one.close();
        }
        bi_lp.close();
    }

    // Write final BF16 combined outputs.
    for (0..t_tiles) |tt| {
        const t0_idx = b.constIndex(@as(i64, @intCast(tt)) * 16);
        for (0..num_strips) |ci| {
            const c_idx = b.constIndex(@as(i64, @intCast(ci)) * strip);
            const acc_val = b.vectorLoadShape(a.acc, &.{ t0_idx, c_idx }, &.{ 16, strip });
            b.vectorStoreAt(a.out, acc_val.to(.bf16), &.{ t0_idx, c_idx });
        }
    }
}

pub const CombineTokensRmsNormKernel = mtt_kernel.Kernel(CombineTokensRmsNormCfg, .{
    .name = "moe_combine_tokens_rmsnorm",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "padded_token_ids", "aligned_weights", "src", "scale" },
    .outputs = &.{"out"},
    .run = runCombineTokensRmsNorm,
});

pub const AlignedPositionsCfg = struct {
    routes_rows: i64,
    table_chunks: i64,
    num_groups: i64,
    capability: Capability = .v7x,
};

/// Computes `positions[i] = i + group_offset[expert_ids[i]]`, or -1 for invalid routes, with
/// cross-lane `dynamicGather` lookups into lane-wide chunks of the offset table.
fn runAlignedPositions(b: *mtt.Builder, cfg: AlignedPositionsCfg) mtt.FinishError!void {
    const lanes: i64 = cfg.capability.numLanes();
    const sublanes: i64 = cfg.capability.numSublanes();
    std.debug.assert(@mod(cfg.routes_rows, sublanes) == 0);
    std.debug.assert(cfg.table_chunks >= 1 and cfg.num_groups >= 1);

    const a = try b.declareArgsOpts(.{
        .group_offset = .{ .ref = .{ .shape = &.{ cfg.table_chunks * sublanes, lanes }, .dtype = .i32, .memory_space = .vmem } },
        .expert_ids = .{ .ref = .{ .shape = &.{ cfg.routes_rows, lanes }, .dtype = .i32, .memory_space = .vmem } },
        .positions = .{ .ref = .{ .shape = &.{ cfg.routes_rows, lanes }, .dtype = .i32, .memory_space = .vmem, .role = .output } },
    }, &.{}, .{
        .core_type = .tc,
        .dimension_semantics = &.{},
    });

    const z_idx = b.constIndex(0);
    const tile_shape: []const i64 = &.{ sublanes, lanes };
    const zero_v = b.zeros(tile_shape, .i32);
    const neg1_v = b.splat(@as(i32, -1), tile_shape, .i32);
    const max_lane_v = b.splat(@as(i32, @intCast(lanes - 1)), tile_shape, .i32);
    const lanes_v = b.splat(@as(i32, @intCast(lanes)), tile_shape, .i32);
    const num_groups_v = b.splat(@as(i32, @intCast(cfg.num_groups)), tile_shape, .i32);
    const base_logical = b.addi(
        b.muli(b.iota(tile_shape, .i32, &.{0}), lanes_v),
        b.iota(tile_shape, .i32, &.{1}),
    );

    const alloc = b.arena.allocator();
    const tables = alloc.alloc(mtt.Value, @intCast(cfg.table_chunks)) catch @panic("runAlignedPositions OOM");
    for (tables, 0..) |*t, c| {
        t.* = b.vectorLoadShape(a.group_offset, &.{ b.constIndex(@as(i64, @intCast(c)) * sublanes), z_idx }, tile_shape);
    }

    var r: i64 = 0;
    while (r < cfg.routes_rows) : (r += sublanes) {
        const ids = b.vectorLoadShape(a.expert_ids, &.{ b.constIndex(r), z_idx }, tile_shape);
        const valid = b.andi(b.cmpi(.sge, ids, zero_v), b.cmpi(.slt, ids, num_groups_v));
        var offset: mtt.Value = undefined;
        for (tables, 0..) |tbl, c| {
            const local_id = if (c == 0)
                ids
            else
                b.subi(ids, b.splat(@as(i32, @intCast(@as(i64, @intCast(c)) * lanes)), tile_shape, .i32));
            const clipped = b.minsi(b.maxsi(local_id, zero_v), max_lane_v);
            const gathered = b.dynamicGather(tbl, clipped, &.{1});
            if (c == 0) {
                offset = gathered;
            } else {
                const in_c = b.andi(b.cmpi(.sge, local_id, zero_v), b.cmpi(.slt, local_id, lanes_v));
                offset = b.select(in_c, gathered, offset);
            }
        }
        const logical = if (r == 0)
            base_logical
        else
            b.addi(base_logical, b.splat(@as(i32, @intCast(r * lanes)), tile_shape, .i32));
        const pos = b.select(valid, b.addi(logical, offset), neg1_v);
        b.vectorStoreAt(a.positions, pos, &.{ b.constIndex(r), z_idx });
    }
}

pub const AlignedPositionsKernel = mtt_kernel.Kernel(AlignedPositionsCfg, .{
    .name = "moe_aligned_positions",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_offset", "expert_ids" },
    .outputs = &.{"positions"},
    .run = runAlignedPositions,
});

pub fn supportsSparseCoreActiveRows(cap: Capability) bool {
    return cap == .v7 or cap == .v7x;
}

pub const ActiveRowsScCfg = struct {
    tokens: i64,
    size_m: i64,
    hidden_dim: i64,
    size_group: i64,
    group_pad: i64,
    num_cores: i64 = 2,
    num_subcores: i64 = 16,
    lanes: i64 = 16,
};

fn scSumGroupSizes(b: *mtt.Builder, cfg: ActiveRowsScCfg, group_sizes_hbm: mtt.Value, gs_buf: mtt.Value, sem: mtt.Value) mtt.Value {
    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    b.enqueueDma(group_sizes_hbm, gs_buf, sem, .{});
    b.waitDma2(sem, group_sizes_hbm, gs_buf, .{});
    var sum_loop = b.openFor(c0, b.constant(.i32, cfg.size_group), c1, .{c0});
    {
        const g = b.scalarLoad(gs_buf, &.{b.toIndex(sum_loop.iv)});
        sum_loop.yield(.{b.addi(sum_loop.carried[0], g)});
    }
    return sum_loop.results[0];
}

fn scColWidth(hidden_dim: i64) i64 {
    if (@mod(hidden_dim, 640) == 0) return 640;
    if (@mod(hidden_dim, 512) == 0) return 512;
    if (@mod(hidden_dim, 256) == 0) return 256;
    return 128;
}

/// SparseCore indirect-DMA gather of ONLY active rows `[0..sum(group_sizes))` from `src: bf16 [tokens, hidden_dim]`
/// into `out: bf16 [size_m, hidden_dim]`, skipping unused capacity tail rows (`total_rows..size_m`) and masking
/// out-of-range sentinel entries (`>= tokens` or `< 0`) to zero.
fn runGatherActiveRowsSc(b: *mtt.Builder, cfg: ActiveRowsScCfg) mtt.FinishError!void {
    std.debug.assert(@mod(cfg.tokens, 2) == 0 and cfg.tokens >= 2);
    std.debug.assert(@mod(cfg.size_m, 16) == 0 and cfg.size_m >= 16);
    std.debug.assert(@mod(cfg.hidden_dim, 128) == 0 and cfg.hidden_dim >= 128);
    std.debug.assert(cfg.group_pad >= cfg.size_group and @mod(cfg.group_pad, 16) == 0);
    const col_width = scColWidth(cfg.hidden_dim);
    const num_col_blks = @divExact(cfg.hidden_dim, col_width);

    const Spec = mtt.ArgSpec.Kind;
    const a = try b.declareArgsOpts(.{
        .core_idx = Spec{ .scalar = .i32 },
        .subcore_idx = Spec{ .scalar = .i32 },
        .group_sizes = Spec{ .ref = .{ .shape = &.{cfg.group_pad}, .dtype = .i32, .memory_space = .hbm } },
        .padded_token_ids = Spec{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .i32, .memory_space = .hbm } },
        .src = Spec{ .ref = .{ .shape = &.{ cfg.tokens, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .hbm } },
        .out = Spec{ .ref = .{ .shape = &.{ cfg.size_m, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .hbm, .role = .output } },
        .gs_buf = Spec{ .ref = .{ .shape = &.{cfg.group_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .ids_buf = Spec{ .ref = .{ .shape = &.{cfg.lanes}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .in_buf = Spec{ .ref = .{ .shape = &.{ 2, cfg.lanes, col_width }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .out_buf = Spec{ .ref = .{ .shape = &.{ 2, 8, col_width }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .dma_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
        .rd_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .wr_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
        .dimension_semantics = &.{ .core_parallel, .subcore_parallel },
        .iteration_bounds = &.{ cfg.num_cores, cfg.num_subcores },
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .sc_transform_indices = true,
        .scratch_operands = 7,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c2 = b.constant(.i32, 2);
    const c4 = b.constant(.i32, 4);
    const c8 = b.constant(.i32, 8);
    const c16 = b.constant(.i32, 16);
    const col_w_c = b.constant(.i32, col_width);
    const tokens_c = b.constant(.i32, cfg.tokens);
    const num_col_blks_c = b.constant(.i32, num_col_blks);
    const units = cfg.num_cores * cfg.num_subcores;
    const units_c = b.constant(.i32, units);

    const dma_sem = b.semAt(a.dma_sem, &.{c0});
    const total_rows = scSumGroupSizes(b, cfg, a.group_sizes, a.gs_buf, dma_sem);
    const num_blocks = b.divsi(b.addi(total_rows, b.constant(.i32, 15)), c16);

    const src_i32 = b.memRefBitcastShape(a.src, &.{ @divExact(cfg.tokens, 2), cfg.hidden_dim }, .i32);
    const out_i32 = b.memRefBitcastShape(a.out, &.{ @divExact(cfg.size_m, 2), cfg.hidden_dim }, .i32);

    const zero_v = b.zeros(&.{cfg.lanes}, .i32);
    const c1_v = b.ones(&.{cfg.lanes}, .i32);
    const c16_v = b.splat(@as(i32, 16), &.{cfg.lanes}, .i32);
    const tokens_v = b.splat(@as(i32, @intCast(cfg.tokens)), &.{cfg.lanes}, .i32);
    const mask_ffff_s = b.constant(.i32, 0xFFFF);

    const unit = b.addi(b.muli(a.subcore_idx, b.constant(.i32, cfg.num_cores)), a.core_idx);
    // When fewer than `units` row blocks are active (decode bs=16..64), split columns across
    // subcores so all 32 subcores stay busy while preserving double-buffered pipelining.
    const stripes = if (num_col_blks >= 4 and @mod(num_col_blks, 4) == 0) blk: {
        const use4 = b.cmpi(.sle, num_blocks, b.constant(.i32, @divExact(units, 4)));
        const use2 = b.cmpi(.sle, num_blocks, b.constant(.i32, @divExact(units, 2)));
        break :blk b.select(use4, c4, b.select(use2, c2, c1));
    } else if (num_col_blks >= 2 and @mod(num_col_blks, 2) == 0) blk: {
        const use2 = b.cmpi(.sle, num_blocks, b.constant(.i32, @divExact(units, 2)));
        break :blk b.select(use2, c2, c1);
    } else c1;
    const row_workers = b.divsi(units_c, stripes);
    const col_stripe = b.divsi(unit, row_workers);
    const row_worker = b.remsi(unit, row_workers);
    const stripe_cols = b.divsi(num_col_blks_c, stripes);
    const col_start = b.muli(col_stripe, stripe_cols);
    const col_end = b.addi(col_start, stripe_cols);
    const full_groups_end = if (units == 32) b.andi(num_blocks, b.constant(.i32, -32)) else c0;
    const is_full_workers = if (units == 32) b.cmpi(.eq, row_workers, units_c) else undefined;

    var blk_loop = b.openFor(row_worker, num_blocks, row_workers, .{});
    {
        const raw_blk = blk_loop.iv;
        // Rotate subcore assignment per 32-block group when all 32 workers run row-parallel
        // so expert-start blocks (stride 2 at tile_m=32 or stride 4 at tile_m=64) spread
        // evenly across all 32 subcores instead of colliding onto unit % 4 == 0.
        const blk_idx = if (units == 32) blk_swz: {
            const use_swz = b.andi(is_full_workers, b.cmpi(.slt, raw_blk, full_groups_end));
            const group_base = b.andi(raw_blk, b.constant(.i32, -32));
            const group_idx = b.shrui(raw_blk, b.constant(.i32, 5));
            const swizzled = b.addi(group_base, b.andi(b.addi(row_worker, b.muli(group_idx, b.constant(.i32, 3))), b.constant(.i32, 31)));
            break :blk_swz b.select(use_swz, swizzled, raw_blk);
        } else raw_blk;
        const row_base = b.muli(blk_idx, c16);
        const out_row_base = b.muli(blk_idx, c8);
        const ids_hbm = b.memRefSlice(a.padded_token_ids, &.{row_base}, &.{cfg.lanes}, &.{});
        b.enqueueDma(ids_hbm, a.ids_buf, dma_sem, .{});
        b.waitDma2(dma_sem, ids_hbm, a.ids_buf, .{});

        const ids_16 = b.tpuVectorLoadShape(a.ids_buf, &.{b.constIndex(0)}, &.{cfg.lanes}, .{});
        const is_valid = b.andi(b.cmpi(.sge, ids_16, zero_v), b.cmpi(.slt, ids_16, tokens_v));
        const word_offs = b.select(is_valid, b.shrui(ids_16, c1_v), zero_v);

        // Keep shift/mask as scalars to avoid holding 32 live vector registers across col_loop,
        // and track per-row validity so all-padding blocks/rows skip HBM reads and VMEM loads.
        var shifts_s: [16]mtt.Value = undefined;
        var valid_s: [16]mtt.Value = undefined;
        var any_valid = c0;
        inline for (0..16) |k| {
            const id_k = b.scalarLoad(a.ids_buf, &.{b.constIndex(@as(i64, @intCast(k)))});
            const v_k = b.andi(b.cmpi(.sge, id_k, c0), b.cmpi(.slt, id_k, tokens_c));
            valid_s[k] = v_k;
            any_valid = b.ori(any_valid, b.select(v_k, c1, c0));
            shifts_s[k] = b.shli(b.andi(id_k, c1), c4);
        }

        var if_any_valid = b.openIfElse(b.cmpi(.ne, any_valid, c0), .{});
        {
            // Prefetch first column block of this stripe into slot 0.
            const col_off0 = b.muli(col_start, col_w_c);
            const src0 = b.memRefSlice(src_i32, &.{ c0, col_off0 }, &.{ @divExact(cfg.tokens, 2), col_width }, &.{});
            const in0 = b.memRefAt(a.in_buf, &.{ c0, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
            b.enqueueIndirectDma(src0, in0, word_offs, b.semAt(a.rd_sem, &.{c0}), .{});

            var col_loop = b.openFor(c0, stripe_cols, c1, .{});
            {
                const local_blk = col_loop.iv;
                const col_blk = b.addi(col_start, local_blk);
                const slot = b.andi(local_blk, c1);
                const next_slot = b.subi(c1, slot);
                const col_off = b.muli(col_blk, col_w_c);

                // Wait on current column block's indirect read.
                const cur_src = b.memRefSlice(src_i32, &.{ c0, col_off }, &.{ @divExact(cfg.tokens, 2), col_width }, &.{});
                const cur_in = b.memRefAt(a.in_buf, &.{ slot, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                b.waitIndirectDma(b.semAt(a.rd_sem, &.{slot}), cur_src, cur_in);

                // Wait on previous write using `slot` (2 iterations ago) before overwriting `out_buf[slot]`.
                var if_wait_wr = b.openIf(b.cmpi(.sge, local_blk, c2));
                {
                    const prev_col_off = b.muli(b.subi(col_blk, c2), col_w_c);
                    const prev_out_src = b.memRefAt(a.out_buf, &.{ slot, c0, c0 }, &.{ 8, col_width }, &.{});
                    const prev_out_dst = b.memRefSlice(out_i32, &.{ out_row_base, prev_col_off }, &.{ 8, col_width }, &.{});
                    b.waitDma2(b.semAt(a.wr_sem, &.{slot}), prev_out_src, prev_out_dst, .{});
                    if_wait_wr.close();
                }

                // Prefetch next column block into `next_slot`.
                const next_blk = b.addi(col_blk, c1);
                var if_pf = b.openIf(b.cmpi(.slt, next_blk, col_end));
                {
                    const next_col_off = b.muli(next_blk, col_w_c);
                    const next_src = b.memRefSlice(src_i32, &.{ c0, next_col_off }, &.{ @divExact(cfg.tokens, 2), col_width }, &.{});
                    const next_in = b.memRefAt(a.in_buf, &.{ next_slot, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                    b.enqueueIndirectDma(next_src, next_in, word_offs, b.semAt(a.rd_sem, &.{next_slot}), .{});
                    if_pf.close();
                }

                // Pack 16 gathered bf16 rows (even -> low 16 bits, odd -> high 16 bits) into [8, col_width] i32,
                // skipping VMEM reads on padding rows.
                const cur_out = b.memRefAt(a.out_buf, &.{ slot, c0, c0 }, &.{ 8, col_width }, &.{});
                const mask_ffff_v = b.splat(mask_ffff_s, &.{cfg.lanes}, .i32);
                inline for (0..8) |p| {
                    const src_even = b.memRefAt(cur_in, &.{ b.constant(.i32, @as(i64, @intCast(2 * p))), c0 }, &.{col_width}, &.{});
                    const src_odd = b.memRefAt(cur_in, &.{ b.constant(.i32, @as(i64, @intCast(2 * p + 1))), c0 }, &.{col_width}, &.{});
                    const dst_row = b.memRefAt(cur_out, &.{ b.constant(.i32, @as(i64, @intCast(p))), c0 }, &.{col_width}, &.{});
                    const ve = valid_s[2 * p];
                    const vo = valid_s[2 * p + 1];
                    const both_v = b.andi(ve, vo);
                    var if_both = b.openIfElse(both_v, .{});
                    {
                        {
                            const se = b.splat(shifts_s[2 * p], &.{cfg.lanes}, .i32);
                            const so = b.splat(shifts_s[2 * p + 1], &.{cfg.lanes}, .i32);
                            var vc_loop = b.openFor(c0, col_w_c, b.constant(.i32, 64), .{});
                            {
                                inline for (0..4) |u| {
                                    const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                    const ue = b.andi(b.shrui(b.tpuVectorLoadShape(src_even, &.{vc_idx}, &.{cfg.lanes}, .{}), se), mask_ffff_v);
                                    const uo = b.shrui(b.tpuVectorLoadShape(src_odd, &.{vc_idx}, &.{cfg.lanes}, .{}), so);
                                    b.vectorStoreAt(dst_row, b.ori(ue, b.shli(uo, c16_v)), &.{vc_idx});
                                }
                                vc_loop.close();
                            }
                        }
                        if_both.elseBranch();
                        var if_e = b.openIfElse(ve, .{});
                        {
                            {
                                const se = b.splat(shifts_s[2 * p], &.{cfg.lanes}, .i32);
                                var vc_loop = b.openFor(c0, col_w_c, b.constant(.i32, 64), .{});
                                {
                                    inline for (0..4) |u| {
                                        const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                        const ue = b.andi(b.shrui(b.tpuVectorLoadShape(src_even, &.{vc_idx}, &.{cfg.lanes}, .{}), se), mask_ffff_v);
                                        b.vectorStoreAt(dst_row, ue, &.{vc_idx});
                                    }
                                    vc_loop.close();
                                }
                            }
                            if_e.elseBranch();
                            var if_o = b.openIfElse(vo, .{});
                            {
                                {
                                    const so = b.splat(shifts_s[2 * p + 1], &.{cfg.lanes}, .i32);
                                    var vc_loop = b.openFor(c0, col_w_c, b.constant(.i32, 64), .{});
                                    {
                                        inline for (0..4) |u| {
                                            const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                            const uo = b.shrui(b.tpuVectorLoadShape(src_odd, &.{vc_idx}, &.{cfg.lanes}, .{}), so);
                                            b.vectorStoreAt(dst_row, b.shli(uo, c16_v), &.{vc_idx});
                                        }
                                        vc_loop.close();
                                    }
                                }
                                if_o.elseBranch();
                                var vc_loop = b.openFor(c0, col_w_c, b.constant(.i32, 64), .{});
                                {
                                    inline for (0..4) |u| {
                                        const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                        b.vectorStoreAt(dst_row, zero_v, &.{vc_idx});
                                    }
                                    vc_loop.close();
                                }
                                if_o.close();
                            }
                            if_e.close();
                        }
                        if_both.close();
                    }
                }

                const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, col_off }, &.{ 8, col_width }, &.{});
                b.enqueueDma(cur_out, out_dst, b.semAt(a.wr_sem, &.{slot}), .{});
                col_loop.close();
            }

            // Drain the final up to 2 in-flight writes for this stripe.
            var if_drain2 = b.openIf(b.cmpi(.sge, stripe_cols, c2));
            {
                const s_prev = b.andi(b.subi(stripe_cols, c2), c1);
                b.waitDma2(
                    b.semAt(a.wr_sem, &.{s_prev}),
                    b.memRefAt(a.out_buf, &.{ s_prev, c0, c0 }, &.{ 8, col_width }, &.{}),
                    b.memRefSlice(out_i32, &.{ out_row_base, b.muli(b.subi(col_end, c2), col_w_c) }, &.{ 8, col_width }, &.{}),
                    .{},
                );
                if_drain2.close();
            }
            const s_last = b.andi(b.subi(stripe_cols, c1), c1);
            b.waitDma2(
                b.semAt(a.wr_sem, &.{s_last}),
                b.memRefAt(a.out_buf, &.{ s_last, c0, c0 }, &.{ 8, col_width }, &.{}),
                b.memRefSlice(out_i32, &.{ out_row_base, b.muli(b.subi(col_end, c1), col_w_c) }, &.{ 8, col_width }, &.{}),
                .{},
            );
            if_any_valid.elseBranch();
            {
                // All 16 rows in this block are tile padding: skip indirect reads and write zeros directly.
                const z_out = b.memRefAt(a.out_buf, &.{ c0, c0, c0 }, &.{ 8, col_width }, &.{});
                inline for (0..8) |p| {
                    const dst_row = b.memRefAt(z_out, &.{ b.constant(.i32, @as(i64, @intCast(p))), c0 }, &.{col_width}, &.{});
                    var zc = b.openFor(c0, col_w_c, b.constant(.i32, 64), .{});
                    {
                        inline for (0..4) |u| {
                            const vc_idx = b.toIndex(if (u == 0) zc.iv else b.addi(zc.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                            b.vectorStoreAt(dst_row, zero_v, &.{vc_idx});
                        }
                        zc.close();
                    }
                }
                const z_sem = b.semAt(a.wr_sem, &.{c0});
                var z_enq = b.openFor(col_start, col_end, c1, .{});
                {
                    const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, b.muli(z_enq.iv, col_w_c) }, &.{ 8, col_width }, &.{});
                    b.enqueueDma(z_out, out_dst, z_sem, .{});
                    z_enq.close();
                }
                var z_wait = b.openFor(col_start, col_end, c1, .{});
                {
                    const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, b.muli(z_wait.iv, col_w_c) }, &.{ 8, col_width }, &.{});
                    b.waitDma2(z_sem, z_out, out_dst, .{});
                    z_wait.close();
                }
                if_any_valid.close();
            }
        }
        blk_loop.close();
    }
}

pub const GatherActiveRowsScKernel = mtt_kernel.Kernel(ActiveRowsScCfg, .{
    .name = "moe_gather_active_rows_sc",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "padded_token_ids", "src" },
    .outputs = &.{"out"},
    .run = runGatherActiveRowsSc,
});

pub const RouteAndGatherTcCfg = struct {
    tokens: i64,
    tokens_pad: i64,
    topk: i64,
    routes: i64,
    size_m: i64,
    tok_rows: i64,
    hidden_dim: i64,
    size_group: i64,
    group_rows: i64,
    tile_m: i64,
    capability: Capability = .v7x,
};

/// Fused TensorCore small-batch MoE routing + active-row BF16 gather:
/// Runs counting-sort + tile alignment in TC SMEM (~0.5 us), emits `(padded_group_sizes,
/// padded_token_ids, aligned_weights)` directly in 2D `[rows, 128]` VMEM layout, and gathers
/// only active `[0..total_rows)` BF16 rows via sublane `dynamicGather` into VMEM (zero SC sync,
/// zero HBM->VMEM relayout copy).
fn runRouteAndGatherTc(b: *mtt.Builder, cfg: RouteAndGatherTcCfg) mtt.FinishError!void {
    const lanes: i64 = cfg.capability.numLanes();
    const sublanes: i64 = cfg.capability.numSublanes();
    const bf16_tile: i64 = cfg.capability.sublaneTiling(.bf16);
    std.debug.assert(lanes == 128 and sublanes == 8 and bf16_tile == 16);
    std.debug.assert(cfg.tokens >= 2 and cfg.tokens_pad >= cfg.tokens and @mod(cfg.tokens_pad, 16) == 0);
    std.debug.assert(cfg.tokens_pad <= 128);
    std.debug.assert(cfg.topk >= 1 and cfg.routes == cfg.tokens * cfg.topk);
    std.debug.assert(@mod(cfg.tile_m, 16) == 0 and cfg.tile_m >= 16);
    std.debug.assert(@mod(cfg.size_m, 128) == 0 and cfg.size_m >= 128);
    std.debug.assert(@mod(cfg.tok_rows, sublanes) == 0 and cfg.tok_rows * lanes >= cfg.size_m);
    std.debug.assert(@mod(cfg.group_rows, sublanes) == 0 and cfg.group_rows * lanes >= cfg.size_group);
    std.debug.assert(@mod(cfg.hidden_dim, 128) == 0 and cfg.hidden_dim >= 128);

    const max_blks = @divExact(cfg.size_m, 16);
    const a = try b.declareArgsOpts(.{
        .local_ids = .{ .ref = .{ .shape = &.{cfg.routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .flat_weights = .{ .ref = .{ .shape = &.{cfg.routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .src = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
        .padded_group_sizes = .{ .ref = .{ .shape = &.{ cfg.group_rows, lanes }, .dtype = .i32, .memory_space = .vmem, .role = .output } },
        .padded_token_ids = .{ .ref = .{ .shape = &.{ cfg.tok_rows, lanes }, .dtype = .i32, .memory_space = .vmem, .role = .output } },
        .aligned_weights = .{ .ref = .{ .shape = &.{ cfg.tok_rows, lanes }, .dtype = .i32, .memory_space = .vmem, .role = .output } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
        .gs_smem = .{ .ref = .{ .shape = &.{cfg.size_group}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .cursors_smem = .{ .ref = .{ .shape = &.{cfg.size_group}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .ptids_smem = .{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .aw_smem = .{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .blk_cnt_smem = .{ .ref = .{ .shape = &.{max_blks}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .idx_buf = .{ .ref = .{ .shape = &.{ cfg.size_m, lanes }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
    }, &.{}, .{
        .core_type = .tc,
        .dimension_semantics = &.{},
        .scalar_prefetch = 2,
        .scratch_operands = 6,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c4 = b.constant(.i32, 4);
    const c8 = b.constant(.i32, 8);
    const c16 = b.constant(.i32, 16);
    const c128 = b.constant(.i32, 128);
    const z_idx = b.constIndex(0);
    const routes_c = b.constant(.i32, cfg.routes);
    const size_group_c = b.constant(.i32, cfg.size_group);
    const tile_m_c = b.constant(.i32, cfg.tile_m);
    const tile_m_m1_c = b.constant(.i32, cfg.tile_m - 1);
    const tile_m_pow2 = (cfg.tile_m & (cfg.tile_m - 1)) == 0;
    const neg_tile_m_c = b.constant(.i32, -cfg.tile_m);
    const tokens_c = b.constant(.i32, cfg.tokens);
    const topk_pow2 = (cfg.topk & (cfg.topk - 1)) == 0;
    const topk_shift_c = b.constant(.i32, if (topk_pow2) @ctz(@as(u64, @intCast(cfg.topk))) else 0);
    const topk_c = b.constant(.i32, cfg.topk);

    const tile_8x128: []const i64 = &.{ sublanes, lanes };
    const zero_i32_v = b.zeros(tile_8x128, .i32);
    const zero_f32_v = b.zeros(tile_8x128, .f32);
    const tokens_i32_v = b.splat(@as(i32, @intCast(cfg.tokens)), tile_8x128, .i32);
    const row_iota = b.iota(tile_8x128, .i32, &.{0});
    const lane_iota = b.iota(tile_8x128, .i32, &.{1});
    const flat_iota = b.addi(b.shli(row_iota, b.splat(@as(i32, 7), tile_8x128, .i32)), lane_iota);
    const c7_v = b.splat(@as(i32, 7), tile_8x128, .i32);
    const c8_v = b.splat(@as(i32, 8), tile_8x128, .i32);

    const single_g_vec = cfg.group_rows == sublanes;
    const single_t_vec = cfg.tok_rows == sublanes;

    // 1. Zero counts[0..size_group).
    var z_gs = b.openFor(c0, size_group_c, c1, .{});
    {
        b.scalarStore(a.gs_smem, c0, &.{b.toIndex(z_gs.iv)});
        z_gs.close();
    }

    // 2. Histogram local routes into gs_smem[e].
    var hist_loop = b.openFor(c0, routes_c, c1, .{});
    {
        const e = b.scalarLoad(a.local_ids, &.{b.toIndex(hist_loop.iv)});
        const is_local = b.andi(b.cmpi(.sge, e, c0), b.cmpi(.slt, e, size_group_c));
        var if_loc = b.openIf(is_local);
        {
            const e_idx = b.toIndex(e);
            const cur = b.scalarLoad(a.gs_smem, &.{e_idx});
            b.scalarStore(a.gs_smem, b.addi(cur, c1), &.{e_idx});
            if_loc.close();
        }
        hist_loop.close();
    }

    // 3. Align counts to tile_m, compute per-expert cursors, per-16-row valid counts, max_cnt,
    // and (when group_rows == 8) pack padded_group_sizes directly for active experts only.
    var total_rows: mtt.Value = undefined;
    var max_cnt: mtt.Value = undefined;
    if (single_g_vec) {
        var psum_loop = b.openFor(c0, size_group_c, c1, .{ c0, c0, zero_i32_v });
        {
            const e = psum_loop.iv;
            const e_idx = b.toIndex(e);
            const cur_total = psum_loop.carried[0];
            const cur_max = psum_loop.carried[1];
            const cur_g = psum_loop.carried[2];
            const cnt = b.scalarLoad(a.gs_smem, &.{e_idx});
            const padded = if (tile_m_pow2)
                b.andi(b.addi(cnt, tile_m_m1_c), neg_tile_m_c)
            else
                b.muli(b.divsi(b.addi(cnt, tile_m_m1_c), tile_m_c), tile_m_c);
            b.scalarStore(a.gs_smem, padded, &.{e_idx});
            b.scalarStore(a.cursors_smem, cur_total, &.{e_idx});
            var if_nz = b.openIfElse(b.cmpi(.sgt, cnt, c0), .{zero_i32_v});
            {
                const blk_start = b.shrui(cur_total, c4);
                const e_blks = b.shrui(padded, c4);
                var blk_j = b.openFor(c0, e_blks, c1, .{});
                {
                    const rem = b.subi(cnt, b.shli(blk_j.iv, c4));
                    const bv = b.minsi(c16, b.maxsi(c0, rem));
                    b.scalarStore(a.blk_cnt_smem, bv, &.{b.toIndex(b.addi(blk_start, blk_j.iv))});
                    blk_j.close();
                }
                const gm = b.cmpi(.eq, flat_iota, b.splat(e, tile_8x128, .i32));
                if_nz.yieldThen(.{b.select(gm, b.splat(padded, tile_8x128, .i32), cur_g)});
            }
            {
                if_nz.yieldElse(.{cur_g});
            }
            psum_loop.yield(.{ b.addi(cur_total, padded), b.maxsi(cur_max, cnt), if_nz.results[0] });
        }
        total_rows = psum_loop.results[0];
        max_cnt = psum_loop.results[1];
        b.vectorStoreAt(a.padded_group_sizes, psum_loop.results[2], &.{ z_idx, z_idx });
    } else {
        var psum_loop = b.openFor(c0, size_group_c, c1, .{ c0, c0 });
        {
            const e_idx = b.toIndex(psum_loop.iv);
            const cur_total = psum_loop.carried[0];
            const cur_max = psum_loop.carried[1];
            const cnt = b.scalarLoad(a.gs_smem, &.{e_idx});
            const padded = if (tile_m_pow2)
                b.andi(b.addi(cnt, tile_m_m1_c), neg_tile_m_c)
            else
                b.muli(b.divsi(b.addi(cnt, tile_m_m1_c), tile_m_c), tile_m_c);
            b.scalarStore(a.gs_smem, padded, &.{e_idx});
            b.scalarStore(a.cursors_smem, cur_total, &.{e_idx});
            var if_nz = b.openIf(b.cmpi(.sgt, cnt, c0));
            {
                const blk_start = b.shrui(cur_total, c4);
                const e_blks = b.shrui(padded, c4);
                var blk_j = b.openFor(c0, e_blks, c1, .{});
                {
                    const rem = b.subi(cnt, b.shli(blk_j.iv, c4));
                    const bv = b.minsi(c16, b.maxsi(c0, rem));
                    b.scalarStore(a.blk_cnt_smem, bv, &.{b.toIndex(b.addi(blk_start, blk_j.iv))});
                    blk_j.close();
                }
                if_nz.close();
            }
            psum_loop.yield(.{ b.addi(cur_total, padded), b.maxsi(cur_max, cnt) });
        }
        total_rows = psum_loop.results[0];
        max_cnt = psum_loop.results[1];
    }

    // 4 & 5. Counting-sort local routes directly into aligned SMEM slots and (when tok_rows == 8)
    // directly into the single [8, 128] padded_token_ids / aligned_weights vector registers.
    if (single_t_vec) {
        var scatter_loop = b.openFor(c0, routes_c, c1, .{ tokens_i32_v, zero_i32_v });
        {
            const r = scatter_loop.iv;
            const r_idx = b.toIndex(r);
            const cur_t = scatter_loop.carried[0];
            const cur_w = scatter_loop.carried[1];
            const e = b.scalarLoad(a.local_ids, &.{r_idx});
            const is_local = b.andi(b.cmpi(.sge, e, c0), b.cmpi(.slt, e, size_group_c));
            var if_loc = b.openIfElse(is_local, .{ zero_i32_v, zero_i32_v });
            {
                const e_idx = b.toIndex(e);
                const pos = b.scalarLoad(a.cursors_smem, &.{e_idx});
                b.scalarStore(a.cursors_smem, b.addi(pos, c1), &.{e_idx});
                const tok = if (topk_pow2) b.shrui(r, topk_shift_c) else b.divsi(r, topk_c);
                const w_i32 = b.scalarLoad(a.flat_weights, &.{r_idx});
                b.scalarStore(a.ptids_smem, tok, &.{b.toIndex(pos)});
                const pm = b.cmpi(.eq, flat_iota, b.splat(pos, tile_8x128, .i32));
                if_loc.yieldThen(.{
                    b.select(pm, b.splat(tok, tile_8x128, .i32), cur_t),
                    b.select(pm, b.splat(w_i32, tile_8x128, .i32), cur_w),
                });
            }
            {
                if_loc.yieldElse(.{ cur_t, cur_w });
            }
            scatter_loop.yield(.{ if_loc.results[0], if_loc.results[1] });
        }
        b.vectorStoreAt(a.padded_token_ids, scatter_loop.results[0], &.{ z_idx, z_idx });
        b.vectorStoreAt(a.aligned_weights, scatter_loop.results[1], &.{ z_idx, z_idx });
    } else {
        var init_loop = b.openFor(c0, total_rows, c1, .{});
        {
            const idx = b.toIndex(init_loop.iv);
            b.scalarStore(a.ptids_smem, tokens_c, &.{idx});
            b.scalarStore(a.aw_smem, c0, &.{idx});
            init_loop.close();
        }
        var scatter_loop = b.openFor(c0, routes_c, c1, .{});
        {
            const r = scatter_loop.iv;
            const r_idx = b.toIndex(r);
            const e = b.scalarLoad(a.local_ids, &.{r_idx});
            const is_local = b.andi(b.cmpi(.sge, e, c0), b.cmpi(.slt, e, size_group_c));
            var if_loc = b.openIf(is_local);
            {
                const e_idx = b.toIndex(e);
                const pos = b.scalarLoad(a.cursors_smem, &.{e_idx});
                b.scalarStore(a.cursors_smem, b.addi(pos, c1), &.{e_idx});
                const tok = if (topk_pow2) b.shrui(r, topk_shift_c) else b.divsi(r, topk_c);
                const w_i32 = b.scalarLoad(a.flat_weights, &.{r_idx});
                const p_idx = b.toIndex(pos);
                b.scalarStore(a.ptids_smem, tok, &.{p_idx});
                b.scalarStore(a.aw_smem, w_i32, &.{p_idx});
                if_loc.close();
            }
            scatter_loop.close();
        }
    }

    // 6 & 7 fallback when group_rows > 8 or tok_rows > 8.
    if (!single_g_vec or !single_t_vec) {
        const row_eq = blk: {
            var masks: [8]mtt.Value = undefined;
            inline for (0..8) |r| {
                masks[r] = b.cmpi(.eq, row_iota, b.splat(@as(i32, @intCast(r)), tile_8x128, .i32));
            }
            break :blk masks;
        };
        if (!single_g_vec) {
            var g_blk: i64 = 0;
            while (g_blk < cfg.group_rows) : (g_blk += sublanes) {
                var g_vec = zero_i32_v;
                inline for (0..8) |sr| {
                    const flat_base = (g_blk + @as(i64, @intCast(sr))) * lanes;
                    if (flat_base < cfg.size_group) {
                        const n_valid = @min(lanes, cfg.size_group - flat_base);
                        const flat_base_c = b.constant(.i32, flat_base);
                        var lane_loop = b.openFor(c0, b.constant(.i32, n_valid), c1, .{g_vec});
                        {
                            const v = b.scalarLoad(a.gs_smem, &.{b.toIndex(b.addi(flat_base_c, lane_loop.iv))});
                            const m = b.andi(row_eq[sr], b.cmpi(.eq, lane_iota, b.splat(lane_loop.iv, tile_8x128, .i32)));
                            lane_loop.yield(.{b.select(m, b.splat(v, tile_8x128, .i32), lane_loop.carried[0])});
                        }
                        g_vec = lane_loop.results[0];
                    }
                }
                b.vectorStoreAt(a.padded_group_sizes, g_vec, &.{ b.constIndex(g_blk), z_idx });
            }
        }
        if (!single_t_vec) {
            var t_blk = b.openFor(c0, b.constant(.i32, cfg.tok_rows), c8, .{});
            {
                const blk_base = b.muli(t_blk.iv, c128);
                var if_active_blk = b.openIfElse(b.cmpi(.slt, blk_base, total_rows), .{});
                {
                    var t_vec = tokens_i32_v;
                    var w_vec = zero_i32_v;
                    inline for (0..8) |sr| {
                        const sr_base = if (sr == 0) blk_base else b.addi(blk_base, b.constant(.i32, @as(i64, @intCast(sr)) * lanes));
                        const rem = b.subi(total_rows, sr_base);
                        const n_valid = b.minsi(c128, b.maxsi(c0, rem));
                        var lane_loop = b.openFor(c0, n_valid, c1, .{ t_vec, w_vec });
                        {
                            const idx = b.toIndex(b.addi(sr_base, lane_loop.iv));
                            const tv = b.scalarLoad(a.ptids_smem, &.{idx});
                            const wv = b.scalarLoad(a.aw_smem, &.{idx});
                            const m = b.andi(row_eq[sr], b.cmpi(.eq, lane_iota, b.splat(lane_loop.iv, tile_8x128, .i32)));
                            lane_loop.yield(.{
                                b.select(m, b.splat(tv, tile_8x128, .i32), lane_loop.carried[0]),
                                b.select(m, b.splat(wv, tile_8x128, .i32), lane_loop.carried[1]),
                            });
                        }
                        t_vec = lane_loop.results[0];
                        w_vec = lane_loop.results[1];
                    }
                    const t_blk_idx = b.toIndex(t_blk.iv);
                    b.vectorStoreAt(a.padded_token_ids, t_vec, &.{ t_blk_idx, z_idx });
                    b.vectorStoreAt(a.aligned_weights, w_vec, &.{ t_blk_idx, z_idx });
                    if_active_blk.elseBranch();
                    const t_blk_else_idx = b.toIndex(t_blk.iv);
                    b.vectorStoreAt(a.padded_token_ids, tokens_i32_v, &.{ t_blk_else_idx, z_idx });
                    b.vectorStoreAt(a.aligned_weights, zero_i32_v, &.{ t_blk_else_idx, z_idx });
                    if_active_blk.close();
                }
                t_blk.close();
            }
        }
    }

    // 8a. Precompute per-16-row gather index vectors into VMEM `idx_buf [size_m, 128]` iterating
    // only over active slots (0..blk_valid) so the gather loop below can put `col_loop` outer and
    // load + convert `src` only ONCE per column block instead of once per active output block.
    const any_hi = b.cmpi(.sgt, max_cnt, c8);
    var idx_fill = b.openFor(c0, total_rows, c16, .{});
    {
        const row_base = idx_fill.iv;
        const row_idx = b.toIndex(row_base);
        const b_idx = b.toIndex(b.shrui(row_base, c4));
        const blk_valid = b.scalarLoad(a.blk_cnt_smem, &.{b_idx});
        const n_lo = b.minsi(c8, blk_valid);
        var lo_lp = b.openFor(c0, n_lo, c1, .{tokens_i32_v});
        {
            const r = lo_lp.iv;
            const id = b.scalarLoad(a.ptids_smem, &.{b.toIndex(b.addi(row_base, r))});
            const m = b.cmpi(.eq, row_iota, b.splat(r, tile_8x128, .i32));
            lo_lp.yield(.{b.select(m, b.splat(id, tile_8x128, .i32), lo_lp.carried[0])});
        }
        b.vectorStoreAt(a.idx_buf, lo_lp.results[0], &.{ row_idx, z_idx });
        var if_fill_hi = b.openIf(any_hi);
        {
            const n_hi = b.maxsi(c0, b.subi(blk_valid, c8));
            const row_hi = b.addi(row_base, c8);
            var hi_lp = b.openFor(c0, n_hi, c1, .{tokens_i32_v});
            {
                const r = hi_lp.iv;
                const id = b.scalarLoad(a.ptids_smem, &.{b.toIndex(b.addi(row_hi, r))});
                const m = b.cmpi(.eq, row_iota, b.splat(r, tile_8x128, .i32));
                hi_lp.yield(.{b.select(m, b.splat(id, tile_8x128, .i32), hi_lp.carried[0])});
            }
            b.vectorStoreAt(a.idx_buf, hi_lp.results[0], &.{ b.toIndex(row_hi), z_idx });
            if_fill_hi.close();
        }
        idx_fill.close();
    }

    // 8b. Gather active [0..total_rows) BF16 rows with `col_loop` outer (`src` loaded & converted
    // once per 128-col strip) and a branch-free `lo_only` fast path when every expert has <= 8 routes.
    const num_src_chunks: usize = @intCast(@divExact(cfg.tokens_pad, 16));
    const hidden_dim_c = b.constant(.i32, cfg.hidden_dim);
    const emitGatherHalf = struct {
        fn call(
            bb: *mtt.Builder,
            idx_v: mtt.Value,
            s_lo_arr: []const mtt.Value,
            s_hi_arr: []const mtt.Value,
            tok_v: mtt.Value,
            z_f32: mtt.Value,
            c7v: mtt.Value,
            c8v: mtt.Value,
            tokens_n: i64,
            n_chunks: usize,
            sh: []const i64,
        ) mtt.Value {
            const val = bb.cmpi(.slt, idx_v, tok_v);
            const mod = bb.andi(idx_v, c7v);
            if (n_chunks == 1) {
                if (tokens_n <= 8) {
                    return bb.select(val, bb.dynamicGather(s_lo_arr[0], mod, &.{0}), z_f32);
                }
                const g0 = bb.dynamicGather(s_lo_arr[0], mod, &.{0});
                const g1 = bb.dynamicGather(s_hi_arr[0], mod, &.{0});
                const use_hi = bb.cmpi(.sge, idx_v, c8v);
                return bb.select(val, bb.select(use_hi, g1, g0), z_f32);
            }
            var out_v = z_f32;
            for (0..n_chunks) |ch| {
                const g0 = bb.dynamicGather(s_lo_arr[ch], mod, &.{0});
                const g1 = bb.dynamicGather(s_hi_arr[ch], mod, &.{0});
                const ch0_v = bb.splat(@as(i32, @intCast(ch * 16)), sh, .i32);
                const ch8_v = bb.splat(@as(i32, @intCast(ch * 16 + 8)), sh, .i32);
                const ch16_v = bb.splat(@as(i32, @intCast((ch + 1) * 16)), sh, .i32);
                const in0 = bb.andi(val, bb.andi(bb.cmpi(.sge, idx_v, ch0_v), bb.cmpi(.slt, idx_v, ch8_v)));
                const in1 = bb.andi(val, bb.andi(bb.cmpi(.sge, idx_v, ch8_v), bb.cmpi(.slt, idx_v, ch16_v)));
                out_v = bb.select(in0, g0, bb.select(in1, g1, out_v));
            }
            return out_v;
        }
    }.call;

    const emitColGather = struct {
        fn call(
            bb: *mtt.Builder,
            args_: anytype,
            c_cfg: RouteAndGatherTcCfg,
            total_rows_v: mtt.Value,
            hidden_c: mtt.Value,
            tok_v: mtt.Value,
            z_f32: mtt.Value,
            c7v: mtt.Value,
            c8v: mtt.Value,
            sh: []const i64,
            n_chunks: usize,
            comptime with_hi: bool,
        ) void {
            const c0_ = bb.constant(.i32, 0);
            const c16_ = bb.constant(.i32, 16);
            const c128_ = bb.constant(.i32, 128);
            const zi = bb.constIndex(0);

            // Fast 4x column-unrolled path for small decode batches (tokens_pad == 16, hidden_dim % 512 == 0):
            // loads `idx_buf` and computes `(val, mod, use_hi)` once per 512 columns (4x fewer index loads/masks, 4x XLU ILP).
            if (n_chunks == 1 and @mod(c_cfg.hidden_dim, 512) == 0) {
                const c512_ = bb.constant(.i32, 512);
                const has_src_hi = c_cfg.tokens > 8;
                var col_loop = bb.openFor(c0_, hidden_c, c512_, .{});
                {
                    var s_lo_u: [4]mtt.Value = undefined;
                    var s_hi_u: [4]mtt.Value = undefined;
                    inline for (0..4) |u| {
                        const c_off = if (u == 0) col_loop.iv else bb.addi(col_loop.iv, bb.constant(.i32, @as(i64, @intCast(u * 128))));
                        const src16 = bb.vectorLoadShape(args_.src, &.{ zi, bb.toIndex(c_off) }, &.{ 16, 128 }).to(.f32);
                        s_lo_u[u] = bb.vectorExtractStridedSlice(src16, &.{ 0, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                        if (has_src_hi) {
                            s_hi_u[u] = bb.vectorExtractStridedSlice(src16, &.{ 8, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                        }
                    }
                    var row_loop = bb.openFor(c0_, total_rows_v, c16_, .{});
                    {
                        const row_idx = bb.toIndex(row_loop.iv);
                        if (with_hi) {
                            const idx16 = bb.vectorLoadShape(args_.idx_buf, &.{ row_idx, zi }, &.{ 16, 128 });
                            const idx_lo = bb.vectorExtractStridedSlice(idx16, &.{ 0, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                            const idx_hi = bb.vectorExtractStridedSlice(idx16, &.{ 8, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                            const val_lo = bb.cmpi(.slt, idx_lo, tok_v);
                            const mod_lo = bb.andi(idx_lo, c7v);
                            const use_hi_lo = if (has_src_hi) bb.cmpi(.sge, idx_lo, c8v) else undefined;
                            const val_hi = bb.cmpi(.slt, idx_hi, tok_v);
                            const mod_hi = bb.andi(idx_hi, c7v);
                            const use_hi_hi = if (has_src_hi) bb.cmpi(.sge, idx_hi, c8v) else undefined;
                            inline for (0..4) |u| {
                                const c_off = if (u == 0) col_loop.iv else bb.addi(col_loop.iv, bb.constant(.i32, @as(i64, @intCast(u * 128))));
                                const out_lo = if (!has_src_hi)
                                    bb.select(val_lo, bb.dynamicGather(s_lo_u[u], mod_lo, &.{0}), z_f32)
                                else
                                    bb.select(val_lo, bb.select(use_hi_lo, bb.dynamicGather(s_hi_u[u], mod_lo, &.{0}), bb.dynamicGather(s_lo_u[u], mod_lo, &.{0})), z_f32);
                                const out_hi = if (!has_src_hi)
                                    bb.select(val_hi, bb.dynamicGather(s_lo_u[u], mod_hi, &.{0}), z_f32)
                                else
                                    bb.select(val_hi, bb.select(use_hi_hi, bb.dynamicGather(s_hi_u[u], mod_hi, &.{0}), bb.dynamicGather(s_lo_u[u], mod_hi, &.{0})), z_f32);
                                bb.vectorStoreAt(args_.out, bb.concatenate(&.{ out_lo, out_hi }, 0).to(.bf16), &.{ row_idx, bb.toIndex(c_off) });
                            }
                        } else {
                            const idx_lo = bb.vectorLoadShape(args_.idx_buf, &.{ row_idx, zi }, &.{ 8, 128 });
                            const val_lo = bb.cmpi(.slt, idx_lo, tok_v);
                            const mod_lo = bb.andi(idx_lo, c7v);
                            const use_hi_lo = if (has_src_hi) bb.cmpi(.sge, idx_lo, c8v) else undefined;
                            inline for (0..4) |u| {
                                const c_off = if (u == 0) col_loop.iv else bb.addi(col_loop.iv, bb.constant(.i32, @as(i64, @intCast(u * 128))));
                                const out_lo = if (!has_src_hi)
                                    bb.select(val_lo, bb.dynamicGather(s_lo_u[u], mod_lo, &.{0}), z_f32)
                                else
                                    bb.select(val_lo, bb.select(use_hi_lo, bb.dynamicGather(s_hi_u[u], mod_lo, &.{0}), bb.dynamicGather(s_lo_u[u], mod_lo, &.{0})), z_f32);
                                bb.vectorStoreAt(args_.out, bb.concatenate(&.{ out_lo, z_f32 }, 0).to(.bf16), &.{ row_idx, bb.toIndex(c_off) });
                            }
                        }
                        row_loop.close();
                    }
                    col_loop.close();
                }
                return;
            }

            var col_loop = bb.openFor(c0_, hidden_c, c128_, .{});
            {
                const col_idx = bb.toIndex(col_loop.iv);
                var s_lo_arr: [8]mtt.Value = undefined;
                var s_hi_arr: [8]mtt.Value = undefined;
                for (0..n_chunks) |ch| {
                    const src16 = bb.vectorLoadShape(args_.src, &.{ bb.constIndex(@as(i64, @intCast(ch)) * 16), col_idx }, &.{ 16, 128 }).to(.f32);
                    s_lo_arr[ch] = bb.vectorExtractStridedSlice(src16, &.{ 0, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                    if (n_chunks > 1 or c_cfg.tokens > 8) {
                        s_hi_arr[ch] = bb.vectorExtractStridedSlice(src16, &.{ 8, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                    }
                }
                var row_loop = bb.openFor(c0_, total_rows_v, c16_, .{});
                {
                    const row_idx = bb.toIndex(row_loop.iv);
                    const out_lo, const out_hi = if (with_hi) blk_h: {
                        const idx16 = bb.vectorLoadShape(args_.idx_buf, &.{ row_idx, zi }, &.{ 16, 128 });
                        const idx_lo = bb.vectorExtractStridedSlice(idx16, &.{ 0, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                        const idx_hi = bb.vectorExtractStridedSlice(idx16, &.{ 8, 0 }, &.{ 8, 128 }, &.{ 1, 1 });
                        break :blk_h .{
                            emitGatherHalf(bb, idx_lo, s_lo_arr[0..n_chunks], s_hi_arr[0..n_chunks], tok_v, z_f32, c7v, c8v, c_cfg.tokens, n_chunks, sh),
                            emitGatherHalf(bb, idx_hi, s_lo_arr[0..n_chunks], s_hi_arr[0..n_chunks], tok_v, z_f32, c7v, c8v, c_cfg.tokens, n_chunks, sh),
                        };
                    } else blk_l: {
                        const idx_lo = bb.vectorLoadShape(args_.idx_buf, &.{ row_idx, zi }, &.{ 8, 128 });
                        break :blk_l .{
                            emitGatherHalf(bb, idx_lo, s_lo_arr[0..n_chunks], s_hi_arr[0..n_chunks], tok_v, z_f32, c7v, c8v, c_cfg.tokens, n_chunks, sh),
                            z_f32,
                        };
                    };
                    const out16 = bb.concatenate(&.{ out_lo, out_hi }, 0).to(.bf16);
                    bb.vectorStoreAt(args_.out, out16, &.{ row_idx, col_idx });
                    row_loop.close();
                }
                col_loop.close();
            }
        }
    }.call;

    var if_any_hi = b.openIfElse(any_hi, .{});
    {
        emitColGather(b, a, cfg, total_rows, hidden_dim_c, tokens_i32_v, zero_f32_v, c7_v, c8_v, tile_8x128, num_src_chunks, true);
        if_any_hi.elseBranch();
        emitColGather(b, a, cfg, total_rows, hidden_dim_c, tokens_i32_v, zero_f32_v, c7_v, c8_v, tile_8x128, num_src_chunks, false);
        if_any_hi.close();
    }
}

pub const RouteAndGatherTcKernel = mtt_kernel.Kernel(RouteAndGatherTcCfg, .{
    .name = "moe_route_and_gather_tc",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "local_ids", "flat_weights", "src" },
    .outputs = &.{ "padded_group_sizes", "padded_token_ids", "aligned_weights", "out" },
    .run = runRouteAndGatherTc,
});

pub const CombineActiveRowsScCfg = struct {
    tokens_pad: i64,
    size_m: i64,
    hidden_dim: i64,
    topk_stride: i64 = 8,
    num_cores: i64 = 2,
    num_subcores: i64 = 16,
    lanes: i64 = 16,
};

const CombineSideConsts = struct {
    c0: mtt.Value,
    c1: mtt.Value,
    c2: mtt.Value,
    c4: mtt.Value,
    c15: mtt.Value,
    c64: mtt.Value,
    col_w_c: mtt.Value,
    c16_v: mtt.Value,
    mask_ffff_v: mtt.Value,
    rn_bias_v: mtt.Value,
    hi16_mask_v: mtt.Value,
};

fn emitCombineSide(
    comptime is_odd: bool,
    comptime merge_dst: bool,
    b: *mtt.Builder,
    cfg: CombineActiveRowsScCfg,
    in_buf: mtt.Value,
    tok_routes: mtt.Value,
    v_shifts: mtt.Value,
    idx0: mtt.Value,
    dst_row: mtt.Value,
    t_base: mtt.Value,
    t_cnt: mtt.Value,
    col_width: i64,
    consts: CombineSideConsts,
) void {
    const is_one = b.cmpi(.eq, t_cnt, consts.c1);
    var if_one = b.openIfElse(is_one, .{});
    {
        {
            const k0 = b.scalarLoad(tok_routes, &.{b.toIndex(t_base)});
            const sh0 = b.splat(b.scalarLoad(v_shifts, &.{b.toIndex(k0)}), &.{cfg.lanes}, .i32);
            const in0 = b.memRefAt(in_buf, &.{ b.addi(idx0, b.shrui(k0, consts.c4)), b.andi(k0, consts.c15), consts.c0 }, &.{col_width}, &.{});
            var vc = b.openFor(consts.c0, consts.col_w_c, consts.c64, .{});
            {
                inline for (0..4) |u| {
                    const vc_idx = b.toIndex(if (u == 0) vc.iv else b.addi(vc.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                    const raw = b.shrui(b.tpuVectorLoadShape(in0, &.{vc_idx}, &.{cfg.lanes}, .{}), sh0);
                    const packed_v = if (is_odd) b.shli(raw, consts.c16_v) else b.andi(raw, consts.mask_ffff_v);
                    const out_v = if (merge_dst)
                        b.ori(b.tpuVectorLoadShape(dst_row, &.{vc_idx}, &.{cfg.lanes}, .{}), packed_v)
                    else
                        packed_v;
                    b.vectorStoreAt(dst_row, out_v, &.{vc_idx});
                }
                vc.close();
            }
        }
        if_one.elseBranch();
        const is_two = b.cmpi(.eq, t_cnt, consts.c2);
        var if_two = b.openIfElse(is_two, .{});
        {
            {
                const k0 = b.scalarLoad(tok_routes, &.{b.toIndex(t_base)});
                const k1 = b.scalarLoad(tok_routes, &.{b.toIndex(b.addi(t_base, consts.c1))});
                const sh0 = b.splat(b.scalarLoad(v_shifts, &.{b.toIndex(k0)}), &.{cfg.lanes}, .i32);
                const sh1 = b.splat(b.scalarLoad(v_shifts, &.{b.toIndex(k1)}), &.{cfg.lanes}, .i32);
                const in0 = b.memRefAt(in_buf, &.{ b.addi(idx0, b.shrui(k0, consts.c4)), b.andi(k0, consts.c15), consts.c0 }, &.{col_width}, &.{});
                const in1 = b.memRefAt(in_buf, &.{ b.addi(idx0, b.shrui(k1, consts.c4)), b.andi(k1, consts.c15), consts.c0 }, &.{col_width}, &.{});
                var vc = b.openFor(consts.c0, consts.col_w_c, consts.c64, .{});
                {
                    inline for (0..4) |u| {
                        const vc_idx = b.toIndex(if (u == 0) vc.iv else b.addi(vc.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                        const w0 = b.tpuVectorLoadShape(in0, &.{vc_idx}, &.{cfg.lanes}, .{});
                        const w1 = b.tpuVectorLoadShape(in1, &.{vc_idx}, &.{cfg.lanes}, .{});
                        const f0 = b.bitCast(b.shli(b.shrui(w0, sh0), consts.c16_v), .f32);
                        const f1 = b.bitCast(b.shli(b.shrui(w1, sh1), consts.c16_v), .f32);
                        const sum_i = b.bitCast(b.addf(f0, f1), .i32);
                        const rounded = if (is_odd)
                            b.andi(b.addi(sum_i, consts.rn_bias_v), consts.hi16_mask_v)
                        else
                            b.shrui(b.addi(sum_i, consts.rn_bias_v), consts.c16_v);
                        const out_v = if (merge_dst)
                            b.ori(b.tpuVectorLoadShape(dst_row, &.{vc_idx}, &.{cfg.lanes}, .{}), rounded)
                        else
                            rounded;
                        b.vectorStoreAt(dst_row, out_v, &.{vc_idx});
                    }
                    vc.close();
                }
            }
            if_two.elseBranch();
            {
                const k0 = b.scalarLoad(tok_routes, &.{b.toIndex(t_base)});
                const sh0 = b.splat(b.scalarLoad(v_shifts, &.{b.toIndex(k0)}), &.{cfg.lanes}, .i32);
                const in0 = b.memRefAt(in_buf, &.{ b.addi(idx0, b.shrui(k0, consts.c4)), b.andi(k0, consts.c15), consts.c0 }, &.{col_width}, &.{});
                var vc = b.openFor(consts.c0, consts.col_w_c, consts.c64, .{});
                {
                    var vc_idxs: [4]mtt.Value = undefined;
                    var init_f: [4]mtt.Value = undefined;
                    inline for (0..4) |u| {
                        vc_idxs[u] = b.toIndex(if (u == 0) vc.iv else b.addi(vc.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                        const w0 = b.tpuVectorLoadShape(in0, &.{vc_idxs[u]}, &.{cfg.lanes}, .{});
                        init_f[u] = b.bitCast(b.shli(b.shrui(w0, sh0), consts.c16_v), .f32);
                    }
                    var j_loop = b.openFor(consts.c1, t_cnt, consts.c1, .{ init_f[0], init_f[1], init_f[2], init_f[3] });
                    {
                        const kj = b.scalarLoad(tok_routes, &.{b.toIndex(b.addi(t_base, j_loop.iv))});
                        const shj = b.splat(b.scalarLoad(v_shifts, &.{b.toIndex(kj)}), &.{cfg.lanes}, .i32);
                        const inj = b.memRefAt(in_buf, &.{ b.addi(idx0, b.shrui(kj, consts.c4)), b.andi(kj, consts.c15), consts.c0 }, &.{col_width}, &.{});
                        var next_f: [4]mtt.Value = undefined;
                        inline for (0..4) |u| {
                            const wj = b.tpuVectorLoadShape(inj, &.{vc_idxs[u]}, &.{cfg.lanes}, .{});
                            const fj = b.bitCast(b.shli(b.shrui(wj, shj), consts.c16_v), .f32);
                            next_f[u] = b.addf(j_loop.carried[u], fj);
                        }
                        j_loop.yield(.{ next_f[0], next_f[1], next_f[2], next_f[3] });
                    }
                    inline for (0..4) |u| {
                        const sum_i = b.bitCast(j_loop.results[u], .i32);
                        const rounded = if (is_odd)
                            b.andi(b.addi(sum_i, consts.rn_bias_v), consts.hi16_mask_v)
                        else
                            b.shrui(b.addi(sum_i, consts.rn_bias_v), consts.c16_v);
                        const out_v = if (merge_dst)
                            b.ori(b.tpuVectorLoadShape(dst_row, &.{vc_idxs[u]}, &.{cfg.lanes}, .{}), rounded)
                        else
                            rounded;
                        b.vectorStoreAt(dst_row, out_v, &.{vc_idxs[u]});
                    }
                    vc.close();
                }
            }
            if_two.close();
        }
        if_one.close();
    }
}

/// SparseCore gather-and-accumulate combine kernel: for each 16-token block (8 i32 rows = 2 HBM tiles),
/// compacts only valid local routes (`route_pos >= 0`, mean 12 of 16 indirect DMA lanes under EP=8 -> 75% util),
/// double-buffers up to 32 active routes (`chunks <= 2`, covering ~99.9% of blocks even on hot EP shards)
/// across column blocks with register-only accumulation (zero `acc_buf` VMEM spills), and skips FP32
/// conversion/accumulation/rounding for 0-route and 1-route tokens (~83% under EP=8!).
fn runCombineActiveRowsSc(b: *mtt.Builder, cfg: CombineActiveRowsScCfg) mtt.FinishError!void {
    @setEvalBranchQuota(20000);
    const tokens_blk: i64 = 16;
    const out_rows_blk: i64 = 8;
    const tokens_blk_u: usize = @intCast(tokens_blk);
    const out_rows_blk_u: usize = @intCast(out_rows_blk);
    std.debug.assert(cfg.tokens_pad >= tokens_blk and @mod(cfg.tokens_pad, tokens_blk) == 0);
    std.debug.assert(@mod(cfg.size_m, 16) == 0 and cfg.size_m >= 16);
    std.debug.assert(@mod(cfg.hidden_dim, 128) == 0 and cfg.hidden_dim >= 128);
    std.debug.assert(cfg.topk_stride >= 1 and @mod(cfg.topk_stride, 8) == 0);
    const col_width = scColWidth(cfg.hidden_dim);
    const num_col_blks = @divExact(cfg.hidden_dim, col_width);
    const max_routes_per_blk = tokens_blk * cfg.topk_stride;

    const Spec = mtt.ArgSpec.Kind;
    const a = try b.declareArgsOpts(.{
        .core_idx = Spec{ .scalar = .i32 },
        .subcore_idx = Spec{ .scalar = .i32 },
        .route_pos = Spec{ .ref = .{ .shape = &.{cfg.tokens_pad * cfg.topk_stride}, .dtype = .i32, .memory_space = .hbm } },
        .src = Spec{ .ref = .{ .shape = &.{ cfg.size_m, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .hbm } },
        .out = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .hbm, .role = .output } },
        .pos_buf = Spec{ .ref = .{ .shape = &.{max_routes_per_blk}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .v_toks = Spec{ .ref = .{ .shape = &.{max_routes_per_blk}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .v_words = Spec{ .ref = .{ .shape = &.{max_routes_per_blk}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .v_shifts = Spec{ .ref = .{ .shape = &.{max_routes_per_blk}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .tok_cnt = Spec{ .ref = .{ .shape = &.{tokens_blk}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .tok_routes = Spec{ .ref = .{ .shape = &.{max_routes_per_blk}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .v_words_vmem = Spec{ .ref = .{ .shape = &.{max_routes_per_blk}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .in_buf = Spec{ .ref = .{ .shape = &.{ 4, cfg.lanes, col_width }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .acc_buf = Spec{ .ref = .{ .shape = &.{ tokens_blk, col_width }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .out_buf = Spec{ .ref = .{ .shape = &.{ 2, out_rows_blk, col_width }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .dma_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
        .rd_sem = .{ .sem_array = .{ .shape = &.{4}, .kind = .dma } },
        .wr_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
        .dimension_semantics = &.{ .core_parallel, .subcore_parallel },
        .iteration_bounds = &.{ cfg.num_cores, cfg.num_subcores },
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .sc_transform_indices = true,
        .scratch_operands = 13,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c2 = b.constant(.i32, 2);
    const c3 = b.constant(.i32, 3);
    const c4 = b.constant(.i32, 4);
    const c8 = b.constant(.i32, 8);
    const c15 = b.constant(.i32, 15);
    const c16 = b.constant(.i32, 16);
    const c64 = b.constant(.i32, 64);
    const col_w_c = b.constant(.i32, col_width);
    const neg1 = b.constant(.i32, -1);
    const topk_stride_c = b.constant(.i32, cfg.topk_stride);
    const max_routes_c = b.constant(.i32, max_routes_per_blk);
    const num_col_blks_c = b.constant(.i32, num_col_blks);
    const num_blocks = @divExact(cfg.tokens_pad, tokens_blk);
    const units = cfg.num_cores * cfg.num_subcores;

    const src_i32 = b.memRefBitcastShape(a.src, &.{ @divExact(cfg.size_m, 2), cfg.hidden_dim }, .i32);
    const out_i32 = b.memRefBitcastShape(a.out, &.{ @divExact(cfg.tokens_pad, 2), cfg.hidden_dim }, .i32);

    const zero_i32_v = b.zeros(&.{cfg.lanes}, .i32);
    const lane_iota = b.iota(&.{cfg.lanes}, .i32, &.{0});
    const zero_f32_v = b.zeros(&.{cfg.lanes}, .f32);
    const c16_v = b.splat(@as(i32, 16), &.{cfg.lanes}, .i32);
    const mask_ffff_v = b.splat(@as(i32, 0xFFFF), &.{cfg.lanes}, .i32);
    const rn_bias_v = b.splat(@as(i32, 0x8000), &.{cfg.lanes}, .i32);
    const hi16_mask_v = b.splat(@as(i32, @bitCast(@as(u32, 0xFFFF0000))), &.{cfg.lanes}, .i32);

    const dma_sem = b.semAt(a.dma_sem, &.{c0});
    // Interleave consecutive blocks across SparseCore 0 and 1 so contiguous active runs
    // (e.g. a single prefilling DP shard's 16 blocks) split 50/50 across both SparseCores.
    const unit = b.addi(b.muli(a.subcore_idx, b.constant(.i32, cfg.num_cores)), a.core_idx);
    const full_groups_end = @divFloor(num_blocks, units) * units;

    var blk_loop = b.openFor(unit, b.constant(.i32, num_blocks), b.constant(.i32, units), .{});
    {
        const raw_blk = blk_loop.iv;
        // Rotate subcore assignment per 32-block group so power-of-2 DP shard starts
        // (stride 16/24/32 blocks) spread across distinct subcores instead of colliding on unit 0/16.
        const blk_idx = if (units == 32 and full_groups_end >= 64) blk_swz: {
            const group_base = b.andi(raw_blk, b.constant(.i32, -32));
            const group_idx = b.shrui(raw_blk, b.constant(.i32, 5));
            const swizzled = b.addi(group_base, b.andi(b.addi(unit, b.muli(group_idx, c3)), b.constant(.i32, 31)));
            break :blk_swz if (full_groups_end == num_blocks)
                swizzled
            else
                b.select(b.cmpi(.slt, raw_blk, b.constant(.i32, full_groups_end)), swizzled, raw_blk);
        } else raw_blk;
        const out_row_base = b.muli(blk_idx, c8);
        const pos_base = b.muli(blk_idx, max_routes_c);
        const pos_hbm = b.memRefSlice(a.route_pos, &.{pos_base}, &.{max_routes_per_blk}, &.{});
        b.enqueueDma(pos_hbm, a.pos_buf, dma_sem, .{});
        inline for (0..tokens_blk_u) |r| {
            b.scalarStore(a.tok_cnt, c0, &.{b.constIndex(@as(i64, @intCast(r)))});
        }
        b.waitDma2(dma_sem, pos_hbm, a.pos_buf, .{});

        // Fast vectorized pre-check: on DP-sharded prefill or sparse EP shards, most 16-token
        // blocks have zero local routes (all entries == -1). Check all `max_routes_per_blk`
        // entries in 16-lane vector loads before running the scalar compaction loop.
        var any_v = b.splat(neg1, &.{cfg.lanes}, .i32);
        var scan_loop = b.openFor(c0, max_routes_c, c16, .{any_v});
        {
            const pv = b.tpuVectorLoadShape(a.pos_buf, &.{b.toIndex(scan_loop.iv)}, &.{cfg.lanes}, .{});
            scan_loop.yield(.{b.maxsi(scan_loop.carried[0], pv)});
        }
        any_v = scan_loop.results[0];
        inline for (.{ 8, 4, 2, 1 }) |d| {
            const partner = b.dynamicGather(any_v, b.xori(lane_iota, b.splat(@as(i32, d), &.{cfg.lanes}, .i32)), &.{0});
            any_v = b.maxsi(any_v, partner);
        }
        const blk_has_any = b.cmpi(.sge, b.vectorExtract(any_v, &.{0}), c0);

        // Compact valid local routes (>= 0) for this 16-token block into [0..count)
        // and record per-token route indices for the direct 0/1-route and register-sum paths.
        var if_scan = b.openIfElse(blk_has_any, .{.i32});
        {
            var compact_loop = b.openFor(c0, max_routes_c, c1, .{c0});
            {
                const idx = compact_loop.iv;
                const cnt = compact_loop.carried[0];
                const pos = b.scalarLoad(a.pos_buf, &.{b.toIndex(idx)});
                const is_valid = b.cmpi(.sge, pos, c0);
                var if_val = b.openIf(is_valid);
                {
                    const tok = if (cfg.topk_stride == 8) b.shrui(idx, c3) else b.divsi(idx, topk_stride_c);
                    const tc = b.scalarLoad(a.tok_cnt, &.{b.toIndex(tok)});
                    const tr_idx = if (cfg.topk_stride == 8) b.addi(b.shli(tok, c3), tc) else b.addi(b.muli(tok, topk_stride_c), tc);
                    b.scalarStore(a.tok_routes, cnt, &.{b.toIndex(tr_idx)});
                    b.scalarStore(a.tok_cnt, b.addi(tc, c1), &.{b.toIndex(tok)});
                    b.scalarStore(a.v_toks, tok, &.{b.toIndex(cnt)});
                    b.scalarStore(a.v_words, b.shrui(pos, c1), &.{b.toIndex(cnt)});
                    b.scalarStore(a.v_shifts, b.shli(b.andi(pos, c1), c4), &.{b.toIndex(cnt)});
                    if_val.close();
                }
                compact_loop.yield(.{b.select(is_valid, b.addi(cnt, c1), cnt)});
            }
            if_scan.yieldThen(.{compact_loop.results[0]});
        }
        {
            if_scan.yieldElse(.{c0});
        }
        const count = if_scan.results[0];
        const chunks = b.divsi(b.addi(count, c15), c16);
        const padded_count = b.muli(chunks, c16);

        // Pad tail entries [count..padded_count) with valid word offset 0 and tok = -1.
        var pad_loop = b.openFor(count, padded_count, c1, .{});
        {
            b.scalarStore(a.v_toks, neg1, &.{b.toIndex(pad_loop.iv)});
            b.scalarStore(a.v_words, c0, &.{b.toIndex(pad_loop.iv)});
            b.scalarStore(a.v_shifts, c0, &.{b.toIndex(pad_loop.iv)});
            pad_loop.close();
        }

        // Pack compacted SMEM word offsets into VMEM vectors once per 16-token block.
        var pack_w_loop = b.openFor(c0, chunks, c1, .{});
        {
            const base_w = b.muli(pack_w_loop.iv, c16);
            var w_vec = zero_i32_v;
            inline for (0..16) |lane| {
                const w_s = b.scalarLoad(a.v_words, &.{b.toIndex(b.addi(base_w, b.constant(.i32, @as(i64, @intCast(lane)))))});
                const is_lane = b.cmpi(.eq, lane_iota, b.splat(@as(i32, @intCast(lane)), &.{cfg.lanes}, .i32));
                w_vec = b.select(is_lane, b.splat(w_s, &.{cfg.lanes}, .i32), w_vec);
            }
            b.vectorStoreAt(a.v_words_vmem, w_vec, &.{b.toIndex(base_w)});
            pack_w_loop.close();
        }

        var if_has = b.openIfElse(b.cmpi(.sgt, count, c0), .{});
        {
            const half_size_m = @divExact(cfg.size_m, 2);
            const fast_path = b.cmpi(.sle, chunks, c2);
            const has_second = b.cmpi(.eq, chunks, c2);
            const words0 = b.tpuVectorLoadShape(a.v_words_vmem, &.{b.constIndex(0)}, &.{cfg.lanes}, .{});
            const words1 = b.tpuVectorLoadShape(a.v_words_vmem, &.{b.constIndex(16)}, &.{cfg.lanes}, .{});

            // Double-buffered path for <= 32 routes (chunks == 1 or 2, ~99.9% of blocks even on hot EP shards),
            // bypassing FP32 conversion for 0/1-route tokens and accumulating >=2-route tokens in registers.
            var if_fast = b.openIfElse(fast_path, .{});
            {
                const src_col0 = b.memRefSlice(src_i32, &.{ c0, c0 }, &.{ half_size_m, col_width }, &.{});
                const in0_0 = b.memRefAt(a.in_buf, &.{ c0, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                b.enqueueIndirectDma(src_col0, in0_0, words0, b.semAt(a.rd_sem, &.{c0}), .{});
                var if_pf0_2 = b.openIf(has_second);
                {
                    const in0_1 = b.memRefAt(a.in_buf, &.{ c1, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                    b.enqueueIndirectDma(src_col0, in0_1, words1, b.semAt(a.rd_sem, &.{c1}), .{});
                    if_pf0_2.close();
                }

                var col_loop = b.openFor(c0, num_col_blks_c, c1, .{});
                {
                    const col_blk = col_loop.iv;
                    const slot = b.andi(col_blk, c1);
                    const next_slot = b.xori(slot, c1);
                    const idx0 = b.shli(slot, c1);
                    const idx1 = b.ori(idx0, c1);
                    const next_idx0 = b.shli(next_slot, c1);
                    const next_idx1 = b.ori(next_idx0, c1);
                    const col_off = b.muli(col_blk, col_w_c);

                    var if_pref = b.openIf(b.cmpi(.slt, b.addi(col_blk, c1), num_col_blks_c));
                    {
                        const next_src = b.memRefSlice(src_i32, &.{ c0, b.addi(col_off, col_w_c) }, &.{ half_size_m, col_width }, &.{});
                        const next_in0 = b.memRefAt(a.in_buf, &.{ next_idx0, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                        b.enqueueIndirectDma(next_src, next_in0, words0, b.semAt(a.rd_sem, &.{next_idx0}), .{});
                        var if_pref_2 = b.openIf(has_second);
                        {
                            const next_in1 = b.memRefAt(a.in_buf, &.{ next_idx1, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                            b.enqueueIndirectDma(next_src, next_in1, words1, b.semAt(a.rd_sem, &.{next_idx1}), .{});
                            if_pref_2.close();
                        }
                        if_pref.close();
                    }

                    var if_wait_wr = b.openIf(b.cmpi(.sge, col_blk, c2));
                    {
                        const prev_col_off = b.muli(b.subi(col_blk, c2), col_w_c);
                        b.waitDma2(
                            b.semAt(a.wr_sem, &.{slot}),
                            b.memRefAt(a.out_buf, &.{ slot, c0, c0 }, &.{ out_rows_blk, col_width }, &.{}),
                            b.memRefSlice(out_i32, &.{ out_row_base, prev_col_off }, &.{ out_rows_blk, col_width }, &.{}),
                            .{},
                        );
                        if_wait_wr.close();
                    }

                    const cur_src = b.memRefSlice(src_i32, &.{ c0, col_off }, &.{ half_size_m, col_width }, &.{});
                    const cur_in0 = b.memRefAt(a.in_buf, &.{ idx0, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                    b.waitIndirectDma(b.semAt(a.rd_sem, &.{idx0}), cur_src, cur_in0);
                    var if_wait_2 = b.openIf(has_second);
                    {
                        const cur_in1 = b.memRefAt(a.in_buf, &.{ idx1, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                        b.waitIndirectDma(b.semAt(a.rd_sem, &.{idx1}), cur_src, cur_in1);
                        if_wait_2.close();
                    }

                    const cur_out = b.memRefAt(a.out_buf, &.{ slot, c0, c0 }, &.{ out_rows_blk, col_width }, &.{});

                    var p_loop = b.openFor(c0, c8, c1, .{});
                    {
                        const p = p_loop.iv;
                        const te = b.shli(p, c1);
                        const to = b.ori(te, c1);
                        const cnt_e = b.scalarLoad(a.tok_cnt, &.{b.toIndex(te)});
                        const cnt_o = b.scalarLoad(a.tok_cnt, &.{b.toIndex(to)});
                        const dst_row = b.memRefAt(cur_out, &.{ p, c0 }, &.{col_width}, &.{});

                        const both_zero = b.cmpi(.eq, b.ori(cnt_e, cnt_o), c0);
                        var if_bz = b.openIfElse(both_zero, .{});
                        {
                            var zc = b.openFor(c0, col_w_c, c64, .{});
                            {
                                inline for (0..4) |u| {
                                    const vc_idx = b.toIndex(if (u == 0) zc.iv else b.addi(zc.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                    b.vectorStoreAt(dst_row, zero_i32_v, &.{vc_idx});
                                }
                                zc.close();
                            }
                            if_bz.elseBranch();
                            const direct = b.andi(b.cmpi(.sle, cnt_e, c1), b.cmpi(.sle, cnt_o, c1));
                            const te_base = if (cfg.topk_stride == 8) b.shli(te, c3) else b.muli(te, topk_stride_c);
                            const to_base = if (cfg.topk_stride == 8) b.shli(to, c3) else b.muli(to, topk_stride_c);
                            var if_dir = b.openIfElse(direct, .{});
                            {
                                const has_e = b.cmpi(.eq, cnt_e, c1);
                                const has_o = b.cmpi(.eq, cnt_o, c1);
                                var if_both_1 = b.openIfElse(b.andi(has_e, has_o), .{});
                                {
                                    {
                                        const ke = b.scalarLoad(a.tok_routes, &.{b.toIndex(te_base)});
                                        const ko = b.scalarLoad(a.tok_routes, &.{b.toIndex(to_base)});
                                        const she_v = b.splat(b.scalarLoad(a.v_shifts, &.{b.toIndex(ke)}), &.{cfg.lanes}, .i32);
                                        const sho_v = b.splat(b.scalarLoad(a.v_shifts, &.{b.toIndex(ko)}), &.{cfg.lanes}, .i32);
                                        const in_e = b.memRefAt(a.in_buf, &.{ b.addi(idx0, b.shrui(ke, c4)), b.andi(ke, c15), c0 }, &.{col_width}, &.{});
                                        const in_o = b.memRefAt(a.in_buf, &.{ b.addi(idx0, b.shrui(ko, c4)), b.andi(ko, c15), c0 }, &.{col_width}, &.{});
                                        var vc_loop = b.openFor(c0, col_w_c, c64, .{});
                                        {
                                            inline for (0..4) |u| {
                                                const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                                const ue = b.andi(b.shrui(b.tpuVectorLoadShape(in_e, &.{vc_idx}, &.{cfg.lanes}, .{}), she_v), mask_ffff_v);
                                                const uo = b.shrui(b.tpuVectorLoadShape(in_o, &.{vc_idx}, &.{cfg.lanes}, .{}), sho_v);
                                                b.vectorStoreAt(dst_row, b.ori(ue, b.shli(uo, c16_v)), &.{vc_idx});
                                            }
                                            vc_loop.close();
                                        }
                                    }
                                    if_both_1.elseBranch();
                                    var if_only_e = b.openIfElse(has_e, .{});
                                    {
                                        {
                                            const ke = b.scalarLoad(a.tok_routes, &.{b.toIndex(te_base)});
                                            const she_v = b.splat(b.scalarLoad(a.v_shifts, &.{b.toIndex(ke)}), &.{cfg.lanes}, .i32);
                                            const in_e = b.memRefAt(a.in_buf, &.{ b.addi(idx0, b.shrui(ke, c4)), b.andi(ke, c15), c0 }, &.{col_width}, &.{});
                                            var vc_loop = b.openFor(c0, col_w_c, c64, .{});
                                            {
                                                inline for (0..4) |u| {
                                                    const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                                    const ue = b.andi(b.shrui(b.tpuVectorLoadShape(in_e, &.{vc_idx}, &.{cfg.lanes}, .{}), she_v), mask_ffff_v);
                                                    b.vectorStoreAt(dst_row, ue, &.{vc_idx});
                                                }
                                                vc_loop.close();
                                            }
                                        }
                                        if_only_e.elseBranch();
                                        {
                                            const ko = b.scalarLoad(a.tok_routes, &.{b.toIndex(to_base)});
                                            const sho_v = b.splat(b.scalarLoad(a.v_shifts, &.{b.toIndex(ko)}), &.{cfg.lanes}, .i32);
                                            const in_o = b.memRefAt(a.in_buf, &.{ b.addi(idx0, b.shrui(ko, c4)), b.andi(ko, c15), c0 }, &.{col_width}, &.{});
                                            var vc_loop = b.openFor(c0, col_w_c, c64, .{});
                                            {
                                                inline for (0..4) |u| {
                                                    const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                                    const uo = b.shrui(b.tpuVectorLoadShape(in_o, &.{vc_idx}, &.{cfg.lanes}, .{}), sho_v);
                                                    b.vectorStoreAt(dst_row, b.shli(uo, c16_v), &.{vc_idx});
                                                }
                                                vc_loop.close();
                                            }
                                        }
                                        if_only_e.close();
                                    }
                                    if_both_1.close();
                                }
                                if_dir.elseBranch();
                                // At least one token in this pair has >= 2 routes: accumulate in registers (zero acc_buf spills).
                                const side_consts: CombineSideConsts = .{
                                    .c0 = c0,
                                    .c1 = c1,
                                    .c2 = c2,
                                    .c4 = c4,
                                    .c15 = c15,
                                    .c64 = c64,
                                    .col_w_c = col_w_c,
                                    .c16_v = c16_v,
                                    .mask_ffff_v = mask_ffff_v,
                                    .rn_bias_v = rn_bias_v,
                                    .hi16_mask_v = hi16_mask_v,
                                };
                                var if_has_e = b.openIfElse(b.cmpi(.sgt, cnt_e, c0), .{});
                                {
                                    emitCombineSide(false, false, b, cfg, a.in_buf, a.tok_routes, a.v_shifts, idx0, dst_row, te_base, cnt_e, col_width, side_consts);
                                    var if_has_o = b.openIf(b.cmpi(.sgt, cnt_o, c0));
                                    {
                                        emitCombineSide(true, true, b, cfg, a.in_buf, a.tok_routes, a.v_shifts, idx0, dst_row, to_base, cnt_o, col_width, side_consts);
                                        if_has_o.close();
                                    }
                                    if_has_e.elseBranch();
                                    emitCombineSide(true, false, b, cfg, a.in_buf, a.tok_routes, a.v_shifts, idx0, dst_row, to_base, cnt_o, col_width, side_consts);
                                    if_has_e.close();
                                }
                                if_dir.close();
                            }
                            if_bz.close();
                        }
                        p_loop.close();
                    }
                    const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, col_off }, &.{ out_rows_blk, col_width }, &.{});
                    b.enqueueDma(cur_out, out_dst, b.semAt(a.wr_sem, &.{slot}), .{});
                    col_loop.close();
                }
                if_fast.elseBranch();
                {
                    var mcol_loop = b.openFor(c0, num_col_blks_c, c1, .{});
                    {
                        const col_blk = mcol_loop.iv;
                        const slot = b.andi(col_blk, c1);
                        const col_off = b.muli(col_blk, col_w_c);
                        const src_col = b.memRefSlice(src_i32, &.{ c0, col_off }, &.{ half_size_m, col_width }, &.{});

                        const min0 = b.memRefAt(a.in_buf, &.{ c0, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                        b.enqueueIndirectDma(src_col, min0, words0, b.semAt(a.rd_sem, &.{c0}), .{});

                        var if_wait_wr = b.openIf(b.cmpi(.sge, col_blk, c2));
                        {
                            const prev_col_off = b.muli(b.subi(col_blk, c2), col_w_c);
                            b.waitDma2(
                                b.semAt(a.wr_sem, &.{slot}),
                                b.memRefAt(a.out_buf, &.{ slot, c0, c0 }, &.{ out_rows_blk, col_width }, &.{}),
                                b.memRefSlice(out_i32, &.{ out_row_base, prev_col_off }, &.{ out_rows_blk, col_width }, &.{}),
                                .{},
                            );
                            if_wait_wr.close();
                        }

                        inline for (0..tokens_blk_u) |r| {
                            const acc_r = b.memRefAt(a.acc_buf, &.{ b.constant(.i32, @as(i64, @intCast(r))), c0 }, &.{col_width}, &.{});
                            var zc = b.openFor(c0, col_w_c, c64, .{});
                            {
                                inline for (0..4) |u| {
                                    const vc_idx = b.toIndex(if (u == 0) zc.iv else b.addi(zc.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                    b.vectorStoreAt(acc_r, zero_f32_v, &.{vc_idx});
                                }
                                zc.close();
                            }
                        }

                        var ch_loop = b.openFor(c0, chunks, c1, .{});
                        {
                            const ch = ch_loop.iv;
                            const ch_slot = b.andi(ch, c1);
                            const ch_next = b.xori(ch_slot, c1);
                            const ch_base = b.muli(ch, c16);

                            var if_next_ch = b.openIf(b.cmpi(.slt, b.addi(ch, c1), chunks));
                            {
                                const next_base = b.addi(ch_base, c16);
                                const next_words = b.tpuVectorLoadShape(a.v_words_vmem, &.{b.toIndex(next_base)}, &.{cfg.lanes}, .{});
                                const next_in = b.memRefAt(a.in_buf, &.{ ch_next, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                                b.enqueueIndirectDma(src_col, next_in, next_words, b.semAt(a.rd_sem, &.{ch_next}), .{});
                                if_next_ch.close();
                            }

                            const cur_in = b.memRefAt(a.in_buf, &.{ ch_slot, c0, c0 }, &.{ cfg.lanes, col_width }, &.{});
                            b.waitIndirectDma(b.semAt(a.rd_sem, &.{ch_slot}), src_col, cur_in);

                            const rem = b.subi(count, ch_base);
                            const k_lim = b.select(b.cmpi(.slt, rem, c16), rem, c16);
                            var k_loop = b.openFor(c0, k_lim, c1, .{});
                            {
                                const k = k_loop.iv;
                                const entry_idx = b.addi(ch_base, k);
                                const tok = b.scalarLoad(a.v_toks, &.{b.toIndex(entry_idx)});
                                const shift_v = b.splat(b.scalarLoad(a.v_shifts, &.{b.toIndex(entry_idx)}), &.{cfg.lanes}, .i32);
                                const in_r = b.memRefAt(cur_in, &.{ k, c0 }, &.{col_width}, &.{});
                                const acc_r = b.memRefAt(a.acc_buf, &.{ tok, c0 }, &.{col_width}, &.{});
                                var vc_loop = b.openFor(c0, col_w_c, c64, .{});
                                {
                                    inline for (0..4) |u| {
                                        const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                        const w = b.tpuVectorLoadShape(in_r, &.{vc_idx}, &.{cfg.lanes}, .{});
                                        const val_f32 = b.bitCast(b.shli(b.shrui(w, shift_v), c16_v), .f32);
                                        const prev = b.tpuVectorLoadShape(acc_r, &.{vc_idx}, &.{cfg.lanes}, .{});
                                        b.vectorStoreAt(acc_r, b.addf(prev, val_f32), &.{vc_idx});
                                    }
                                    vc_loop.close();
                                }
                                k_loop.close();
                            }
                            ch_loop.close();
                        }

                        const cur_out = b.memRefAt(a.out_buf, &.{ slot, c0, c0 }, &.{ out_rows_blk, col_width }, &.{});
                        inline for (0..out_rows_blk_u) |p| {
                            const acc_even = b.memRefAt(a.acc_buf, &.{ b.constant(.i32, @as(i64, @intCast(2 * p))), c0 }, &.{col_width}, &.{});
                            const acc_odd = b.memRefAt(a.acc_buf, &.{ b.constant(.i32, @as(i64, @intCast(2 * p + 1))), c0 }, &.{col_width}, &.{});
                            const dst_row = b.memRefAt(cur_out, &.{ b.constant(.i32, @as(i64, @intCast(p))), c0 }, &.{col_width}, &.{});
                            var vc_loop = b.openFor(c0, col_w_c, c64, .{});
                            {
                                inline for (0..4) |u| {
                                    const vc_idx = b.toIndex(if (u == 0) vc_loop.iv else b.addi(vc_loop.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                                    const ue = b.bitCast(b.tpuVectorLoadShape(acc_even, &.{vc_idx}, &.{cfg.lanes}, .{}), .i32);
                                    const uo = b.bitCast(b.tpuVectorLoadShape(acc_odd, &.{vc_idx}, &.{cfg.lanes}, .{}), .i32);
                                    const be = b.shrui(b.addi(ue, rn_bias_v), c16_v);
                                    const bo = b.andi(b.addi(uo, rn_bias_v), hi16_mask_v);
                                    b.vectorStoreAt(dst_row, b.ori(be, bo), &.{vc_idx});
                                }
                                vc_loop.close();
                            }
                        }
                        const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, col_off }, &.{ out_rows_blk, col_width }, &.{});
                        b.enqueueDma(cur_out, out_dst, b.semAt(a.wr_sem, &.{slot}), .{});
                        mcol_loop.close();
                    }
                    if_fast.close();
                }
            }
            if (num_col_blks >= 2) {
                const s_prev = b.andi(b.constant(.i32, num_col_blks - 2), c1);
                b.waitDma2(
                    b.semAt(a.wr_sem, &.{s_prev}),
                    b.memRefAt(a.out_buf, &.{ s_prev, c0, c0 }, &.{ out_rows_blk, col_width }, &.{}),
                    b.memRefSlice(out_i32, &.{ out_row_base, b.constant(.i32, (num_col_blks - 2) * col_width) }, &.{ out_rows_blk, col_width }, &.{}),
                    .{},
                );
            }
            const s_last = b.andi(b.constant(.i32, num_col_blks - 1), c1);
            b.waitDma2(
                b.semAt(a.wr_sem, &.{s_last}),
                b.memRefAt(a.out_buf, &.{ s_last, c0, c0 }, &.{ out_rows_blk, col_width }, &.{}),
                b.memRefSlice(out_i32, &.{ out_row_base, b.constant(.i32, (num_col_blks - 1) * col_width) }, &.{ out_rows_blk, col_width }, &.{}),
                .{},
            );
            if_has.elseBranch();
            {
                const z_out = b.memRefAt(a.out_buf, &.{ c0, c0, c0 }, &.{ out_rows_blk, col_width }, &.{});
                inline for (0..out_rows_blk_u) |p| {
                    const dst_row = b.memRefAt(z_out, &.{ b.constant(.i32, @as(i64, @intCast(p))), c0 }, &.{col_width}, &.{});
                    var zc = b.openFor(c0, col_w_c, c64, .{});
                    {
                        inline for (0..4) |u| {
                            const vc_idx = b.toIndex(if (u == 0) zc.iv else b.addi(zc.iv, b.constant(.i32, @as(i64, @intCast(u * 16)))));
                            b.vectorStoreAt(dst_row, zero_i32_v, &.{vc_idx});
                        }
                        zc.close();
                    }
                }
                const z_sem = b.semAt(a.wr_sem, &.{c0});
                var z_enq = b.openFor(c0, num_col_blks_c, c1, .{});
                {
                    const col_off = b.muli(z_enq.iv, col_w_c);
                    const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, col_off }, &.{ out_rows_blk, col_width }, &.{});
                    b.enqueueDma(z_out, out_dst, z_sem, .{});
                    z_enq.close();
                }
                var z_wait = b.openFor(c0, num_col_blks_c, c1, .{});
                {
                    const col_off = b.muli(z_wait.iv, col_w_c);
                    const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, col_off }, &.{ out_rows_blk, col_width }, &.{});
                    b.waitDma2(z_sem, z_out, out_dst, .{});
                    z_wait.close();
                }
                if_has.close();
            }
        }
        blk_loop.close();
    }
}

pub const CombineActiveRowsScKernel = mtt_kernel.Kernel(CombineActiveRowsScCfg, .{
    .name = "moe_combine_active_rows_sc",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "route_pos", "src" },
    .outputs = &.{"out"},
    .run = runCombineActiveRowsSc,
});

pub const ScatterRouteMetaScCfg = struct {
    tokens: i64,
    routes_pad: i64,
    size_m: i64,
    size_group: i64,
    group_pad: i64,
    route_pos_len: i64,
    topk_stride: i64,
    emit_route_pos: bool,
    num_cores: i64 = 2,
    num_subcores: i64 = 16,
    lanes: i64 = 16,
};

/// Fused 1-pass SparseCore scatter for MoE routing metadata over ONLY the active `[0..sum(raw_group_sizes))`
/// local routes (~1/EP of all routes), populating `padded_token_ids`, `aligned_weights`, and optionally
/// `route_pos` in `[token, topk]` layout, replacing three full-size XLA `scatterSlices` ops.
fn runScatterRouteMetaSc(b: *mtt.Builder, cfg: ScatterRouteMetaScCfg) mtt.FinishError!void {
    const tile: i64 = 64;
    std.debug.assert(cfg.lanes == 16);
    std.debug.assert(cfg.tokens >= 2);
    std.debug.assert(@mod(cfg.routes_pad, tile) == 0 and cfg.routes_pad >= tile);
    std.debug.assert(@mod(cfg.size_m, 16) == 0 and cfg.size_m >= 16);
    std.debug.assert(cfg.group_pad >= cfg.size_group and @mod(cfg.group_pad, 16) == 0);
    std.debug.assert(cfg.route_pos_len >= 16 and @mod(cfg.route_pos_len, 16) == 0);

    const Spec = mtt.ArgSpec.Kind;
    const a = try b.declareArgsOpts(.{
        .core_idx = Spec{ .scalar = .i32 },
        .subcore_idx = Spec{ .scalar = .i32 },
        .raw_group_sizes = Spec{ .ref = .{ .shape = &.{cfg.group_pad}, .dtype = .i32, .memory_space = .hbm } },
        .positions = Spec{ .ref = .{ .shape = &.{cfg.routes_pad}, .dtype = .i32, .memory_space = .hbm } },
        .sorted_route = Spec{ .ref = .{ .shape = &.{cfg.routes_pad}, .dtype = .i32, .memory_space = .hbm } },
        .router_weights = Spec{ .ref = .{ .shape = &.{cfg.routes_pad}, .dtype = .f32, .memory_space = .hbm } },
        .padded_token_ids_in = Spec{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .i32, .memory_space = .hbm } },
        .aligned_weights_in = Spec{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .f32, .memory_space = .hbm } },
        .route_pos_in = Spec{ .ref = .{ .shape = &.{cfg.route_pos_len}, .dtype = .i32, .memory_space = .hbm } },
        .padded_token_ids = Spec{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .aligned_weights = Spec{ .ref = .{ .shape = &.{cfg.size_m}, .dtype = .f32, .memory_space = .hbm, .role = .output } },
        .route_pos = Spec{ .ref = .{ .shape = &.{cfg.route_pos_len}, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .gs_buf = Spec{ .ref = .{ .shape = &.{cfg.group_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .pos_buf = Spec{ .ref = .{ .shape = &.{tile}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .rt_buf = Spec{ .ref = .{ .shape = &.{tile}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .w_buf = Spec{ .ref = .{ .shape = &.{tile}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .tok_buf = Spec{ .ref = .{ .shape = &.{tile}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
        .dimension_semantics = &.{ .core_parallel, .subcore_parallel },
        .iteration_bounds = &.{ cfg.num_cores, cfg.num_subcores },
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .sc_transform_indices = true,
        .scratch_operands = 6,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const neg1 = b.constant(.i32, -1);
    const units = cfg.num_cores * cfg.num_subcores;
    const sem = b.semAt(a.sem, &.{c0});

    // Sum raw_group_sizes -> exact count of active local routes at the front of sorted arrays.
    b.enqueueDma(a.raw_group_sizes, a.gs_buf, sem, .{});
    b.waitDma2(sem, a.raw_group_sizes, a.gs_buf, .{});
    var sum_loop = b.openFor(c0, b.constant(.i32, cfg.size_group), c1, .{c0});
    {
        const g = b.scalarLoad(a.gs_buf, &.{b.toIndex(sum_loop.iv)});
        sum_loop.yield(.{b.addi(sum_loop.carried[0], g)});
    }
    const local_count = sum_loop.results[0];
    const num_tiles = b.divsi(b.addi(local_count, b.constant(.i32, tile - 1)), b.constant(.i32, tile));

    const rw_src_i32 = b.memRefBitcastShape(a.router_weights, &.{cfg.routes_pad}, .i32);
    const aw_dst_i32 = b.memRefBitcastShape(a.aligned_weights, &.{cfg.size_m}, .i32);

    const c0_v = b.zeros(&.{cfg.lanes}, .i32);
    const neg1_v = b.splat(@as(i32, -1), &.{cfg.lanes}, .i32);
    const lane_iota = b.iota(&.{cfg.lanes}, .i32, &.{0});
    const local_count_v = b.splat(local_count, &.{cfg.lanes}, .i32);
    const tokens_pow2 = (cfg.tokens & (cfg.tokens - 1)) == 0;
    const tokens_mask_v = b.splat(@as(i32, @intCast(cfg.tokens - 1)), &.{cfg.lanes}, .i32);
    const tokens_shift_v = b.splat(@as(i32, @intCast(if (tokens_pow2) @ctz(@as(u64, @intCast(cfg.tokens))) else 0)), &.{cfg.lanes}, .i32);
    const tokens_v = b.splat(@as(i32, @intCast(cfg.tokens)), &.{cfg.lanes}, .i32);
    const topk_stride_v = b.splat(@as(i32, @intCast(cfg.topk_stride)), &.{cfg.lanes}, .i32);

    const unit = b.addi(b.muli(a.core_idx, b.constant(.i32, cfg.num_subcores)), a.subcore_idx);
    var tile_loop = b.openFor(unit, num_tiles, b.constant(.i32, units), .{});
    {
        const base = b.muli(tile_loop.iv, b.constant(.i32, tile));
        const pos_hbm = b.memRefSlice(a.positions, &.{base}, &.{tile}, &.{});
        const rt_hbm = b.memRefSlice(a.sorted_route, &.{base}, &.{tile}, &.{});
        const w_hbm = b.memRefSlice(rw_src_i32, &.{base}, &.{tile}, &.{});
        b.enqueueDma(pos_hbm, a.pos_buf, sem, .{});
        b.enqueueDma(rt_hbm, a.rt_buf, sem, .{});
        b.enqueueDma(w_hbm, a.w_buf, sem, .{});
        b.waitDma2(sem, pos_hbm, a.pos_buf, .{});
        b.waitDma2(sem, rt_hbm, a.rt_buf, .{});
        b.waitDma2(sem, w_hbm, a.w_buf, .{});

        const chunks: usize = 4;
        inline for (0..chunks) |v| {
            const off_i64: i64 = @intCast(v * 16);
            const off_c = b.constant(.i32, off_i64);
            const off_idx = b.constIndex(off_i64);
            const idx_v = b.addi(b.splat(if (off_i64 == 0) base else b.addi(base, off_c), &.{cfg.lanes}, .i32), lane_iota);
            const in_bounds = b.cmpi(.slt, idx_v, local_count_v);
            const raw_pos = b.tpuVectorLoadShape(a.pos_buf, &.{off_idx}, &.{cfg.lanes}, .{});
            const pos_v = b.select(in_bounds, raw_pos, neg1_v);
            const valid_pos = b.cmpi(.sge, pos_v, c0_v);
            const rt_v = b.tpuVectorLoadShape(a.rt_buf, &.{off_idx}, &.{cfg.lanes}, .{});
            const tok_v = if (tokens_pow2) b.andi(rt_v, tokens_mask_v) else b.remsi(rt_v, tokens_v);
            b.vectorStoreAt(a.tok_buf, tok_v, &.{off_idx});

            const tok_chunk = b.memRefSlice(a.tok_buf, &.{off_c}, &.{cfg.lanes}, &.{});
            const w_chunk = b.memRefSlice(a.w_buf, &.{off_c}, &.{cfg.lanes}, &.{});
            b.enqueueIndirectDma(tok_chunk, a.padded_token_ids, pos_v, sem, .{ .offset_filter = neg1 });
            b.enqueueIndirectDma(w_chunk, aw_dst_i32, pos_v, sem, .{ .offset_filter = neg1 });

            if (cfg.emit_route_pos) {
                const k_v = if (tokens_pow2) b.shrui(rt_v, tokens_shift_v) else b.divsi(rt_v, tokens_v);
                const rp_idx = b.select(valid_pos, b.addi(b.muli(tok_v, topk_stride_v), k_v), neg1_v);
                const pos_chunk = b.memRefSlice(a.pos_buf, &.{off_c}, &.{cfg.lanes}, &.{});
                b.enqueueIndirectDma(pos_chunk, a.route_pos, rp_idx, sem, .{ .offset_filter = neg1 });
            }
        }
        inline for (0..chunks) |v| {
            const off_c = b.constant(.i32, @as(i64, @intCast(v * 16)));
            b.waitIndirectDma(sem, b.memRefSlice(a.tok_buf, &.{off_c}, &.{cfg.lanes}, &.{}), a.padded_token_ids);
            b.waitIndirectDma(sem, b.memRefSlice(a.w_buf, &.{off_c}, &.{cfg.lanes}, &.{}), aw_dst_i32);
            if (cfg.emit_route_pos) {
                b.waitIndirectDma(sem, b.memRefSlice(a.pos_buf, &.{off_c}, &.{cfg.lanes}, &.{}), a.route_pos);
            }
        }
        tile_loop.close();
    }
}

pub const ScatterRouteMetaScKernel = mtt_kernel.Kernel(ScatterRouteMetaScCfg, .{
    .name = "moe_scatter_route_meta_sc",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "raw_group_sizes", "positions", "sorted_route", "router_weights", "padded_token_ids_in", "aligned_weights_in", "route_pos_in" },
    .outputs = &.{ "padded_token_ids", "aligned_weights", "route_pos" },
    .run = runScatterRouteMetaSc,
});

pub const TopKRouterCfg = struct {
    tokens_pad: i64,
    num_experts: i64,
    topk: i64,
    norm_topk_prob: bool,
    routed_scaling_factor_bits: u32,
    softmax_topk: bool = false,
    capability: Capability = .v7x,
};

/// Fused VMEM-resident TensorCore top-K router for sigmoid/biased MoE routing:
/// replaces XLA `sort_prefixfusion` + SparseCore `gather_fusion` + normalize/scale/mask
/// with `topk` vectorized `[8, 128]` argmax-and-gather passes (combining chunks before a
/// single `maximumf` reduction) and SMEM scalar-prefetched `positions`.
fn runTopKRouter(b: *mtt.Builder, cfg: TopKRouterCfg) mtt.FinishError!void {
    const lanes: i64 = cfg.capability.numLanes();
    const sublanes: i64 = cfg.capability.numSublanes();
    std.debug.assert(lanes == 128 and sublanes == 8);
    std.debug.assert(@mod(cfg.tokens_pad, sublanes) == 0 and cfg.tokens_pad >= sublanes);
    std.debug.assert(@mod(cfg.num_experts, lanes) == 0 and cfg.num_experts >= lanes and cfg.num_experts <= 512);
    std.debug.assert(cfg.topk >= 1 and cfg.topk <= 16);

    const a = try b.declareArgsOpts(.{
        .positions = .{ .ref = .{ .shape = &.{cfg.tokens_pad}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .scores = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.num_experts }, .dtype = .f32, .memory_space = .vmem } },
        .biased = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.num_experts }, .dtype = .f32, .memory_space = .vmem } },
        .weights = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, lanes }, .dtype = .f32, .memory_space = .vmem, .role = .output } },
        .ids = .{ .ref = .{ .shape = &.{ cfg.tokens_pad, lanes }, .dtype = .i32, .memory_space = .vmem, .role = .output } },
    }, &.{}, .{
        .core_type = .tc,
        .dimension_semantics = &.{},
        .scalar_prefetch = 1,
    });

    const n_chunks: usize = @intCast(@divExact(cfg.num_experts, lanes));
    const topk_u: usize = @intCast(cfg.topk);
    const tile_8x128: []const i64 = &.{ sublanes, lanes };
    const zero_f32 = b.zeros(tile_8x128, .f32);
    const zero_i32 = b.zeros(tile_8x128, .i32);
    const neg1_i32 = b.splat(@as(i32, -1), tile_8x128, .i32);
    const neg_inf_v = b.splat(-std.math.inf(f32), tile_8x128, .f32);
    const neg_inf_8 = b.splat(-std.math.inf(f32), &.{sublanes}, .f32);
    const zero_8 = b.zeros(&.{sublanes}, .f32);
    const big_f32: f32 = 1e9;
    const big_v = b.splat(big_f32, tile_8x128, .f32);
    const big_8 = b.splat(big_f32, &.{sublanes}, .f32);
    const scale_f32: f32 = @bitCast(cfg.routed_scaling_factor_bits);
    const scale_f_v = b.splat(scale_f32, tile_8x128, .f32);
    const eps_v = b.splat(@as(f32, 1e-20), tile_8x128, .f32);

    const row_iota = b.iota(tile_8x128, .i32, &.{0});
    const lane_iota0 = b.iota(tile_8x128, .i32, &.{1});
    var lane_i32: [4]mtt.Value = undefined;
    var lane_f32: [4]mtt.Value = undefined;
    for (0..n_chunks) |c| {
        lane_i32[c] = if (c == 0)
            lane_iota0
        else
            b.addi(lane_iota0, b.splat(@as(i32, @intCast(c * 128)), tile_8x128, .i32));
        lane_f32[c] = b.arithSitofp(lane_i32[c], .f32);
    }

    const c0 = b.constant(.i32, 0);
    const c8 = b.constant(.i32, sublanes);
    const z_idx = b.constIndex(0);
    var row_lp = b.openFor(c0, b.constant(.i32, cfg.tokens_pad), c8, .{});
    {
        const r_base = row_lp.iv;
        const r_idx = b.toIndex(r_base);
        var s_chunks: [4]mtt.Value = undefined;
        var b_chunks: [4]mtt.Value = undefined;
        for (0..n_chunks) |c| {
            const col_idx = b.constIndex(@as(i64, @intCast(c * 128)));
            s_chunks[c] = b.vectorLoadShape(a.scores, &.{ r_idx, col_idx }, tile_8x128);
            b_chunks[c] = b.vectorLoadShape(a.biased, &.{ r_idx, col_idx }, tile_8x128);
        }

        var out_ids_v = zero_i32;
        var out_w_v = zero_f32;
        var sum_w_v = zero_f32;

        for (0..topk_u) |k| {
            // Combine chunks in VPU before one single cross-lane maximumf reduction.
            var b_max = b_chunks[0];
            for (1..n_chunks) |c| b_max = b.maximumf(b_max, b_chunks[c]);
            const m_v = b.broadcastTo(b.shapeCast(b.multiReduction(.maximumf, b_max, neg_inf_8, &.{1}), &.{ sublanes, 1 }), tile_8x128);

            // Deterministic tie-break: smallest expert index matching `m_v` (exact in f32 for E <= 512).
            var cand_min = b.select(b.cmpf(.oeq, b_chunks[0], m_v), lane_f32[0], big_v);
            for (1..n_chunks) |c| {
                cand_min = b.minimumf(cand_min, b.select(b.cmpf(.oeq, b_chunks[c], m_v), lane_f32[c], big_v));
            }
            const win_f32_v = b.broadcastTo(b.shapeCast(b.multiReduction(.minimumf, cand_min, big_8, &.{1}), &.{ sublanes, 1 }), tile_8x128);
            const win_v = b.arithFptosi(win_f32_v, .i32);

            // Mask winner to -inf and gather its raw score in the same pass.
            var score_hit = zero_f32;
            for (0..n_chunks) |c| {
                const hit = b.cmpi(.eq, lane_i32[c], win_v);
                b_chunks[c] = b.select(hit, neg_inf_v, b_chunks[c]);
                score_hit = b.addf(score_hit, b.select(hit, s_chunks[c], zero_f32));
            }
            const win_score_v = b.broadcastTo(b.shapeCast(b.multiReduction(.add, score_hit, zero_8, &.{1}), &.{ sublanes, 1 }), tile_8x128);
            sum_w_v = b.addf(sum_w_v, win_score_v);

            const k_mask = b.cmpi(.eq, lane_iota0, b.splat(@as(i32, @intCast(k)), tile_8x128, .i32));
            out_ids_v = b.select(k_mask, win_v, out_ids_v);
            out_w_v = b.select(k_mask, win_score_v, out_w_v);
        }

        const scaled_w = if (cfg.softmax_topk) blk: {
            const k_valid = b.cmpi(.slt, lane_iota0, b.splat(@as(i32, @intCast(cfg.topk)), tile_8x128, .i32));
            const masked_w = b.select(k_valid, out_w_v, neg_inf_v);
            const max_w_v = b.broadcastTo(b.shapeCast(b.multiReduction(.maximumf, masked_w, neg_inf_8, &.{1}), &.{ sublanes, 1 }), tile_8x128);
            const exp_in = b.select(k_valid, b.subf(out_w_v, max_w_v), zero_f32);
            const exp_w = b.select(k_valid, b.exp(exp_in), zero_f32);
            const sum_exp_v = b.broadcastTo(b.shapeCast(b.multiReduction(.add, exp_w, zero_8, &.{1}), &.{ sublanes, 1 }), tile_8x128);
            break :blk b.mulf(exp_w, b.divf(scale_f_v, sum_exp_v));
        } else blk: {
            const scale_v = if (cfg.norm_topk_prob)
                b.divf(scale_f_v, b.addf(sum_w_v, eps_v))
            else
                scale_f_v;
            break :blk b.mulf(out_w_v, scale_v);
        };

        // Fast check in SMEM: when all 8 rows have `position >= 0` (full batch), skip masking.
        var p_s: [8]mtt.Value = undefined;
        var min_p: mtt.Value = undefined;
        inline for (0..8) |dr| {
            const r_dr = if (dr == 0) r_base else b.addi(r_base, b.constant(.i32, @as(i64, @intCast(dr))));
            p_s[dr] = b.scalarLoad(a.positions, &.{b.toIndex(r_dr)});
            min_p = if (dr == 0) p_s[dr] else b.minsi(min_p, p_s[dr]);
        }
        var if_all_act = b.openIfElse(b.cmpi(.sge, min_p, c0), .{});
        {
            b.vectorStoreAt(a.weights, scaled_w, &.{ r_idx, z_idx });
            b.vectorStoreAt(a.ids, out_ids_v, &.{ r_idx, z_idx });
            if_all_act.elseBranch();
            {
                var pos_v = zero_i32;
                inline for (0..8) |dr| {
                    const rm = b.cmpi(.eq, row_iota, b.splat(@as(i32, @intCast(dr)), tile_8x128, .i32));
                    pos_v = b.select(rm, b.splat(p_s[dr], tile_8x128, .i32), pos_v);
                }
                const is_act = b.cmpi(.sge, pos_v, zero_i32);
                b.vectorStoreAt(a.weights, b.select(is_act, scaled_w, zero_f32), &.{ r_idx, z_idx });
                b.vectorStoreAt(a.ids, b.select(is_act, out_ids_v, neg1_i32), &.{ r_idx, z_idx });
            }
            if_all_act.close();
        }
        row_lp.close();
    }
}

pub const TopKRouterKernel = mtt_kernel.Kernel(TopKRouterCfg, .{
    .name = "moe_topk_router_tc",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "positions", "scores", "biased" },
    .outputs = &.{ "weights", "ids" },
    .run = runTopKRouter,
});

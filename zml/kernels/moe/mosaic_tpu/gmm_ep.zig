const std = @import("std");

const stdx = @import("stdx");
const zml = @import("zml/core");
const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const mtt_kernel = zml.kernel.mosaic_tpu;
const Capability = zml.platform.tpu.ComputeCapability;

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
    };

    size_m: i64,
    size_k: i64,
    size_n: i64,
    size_group: i64,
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
            .none => self.size_n,
            .silu => @divExact(self.size_n, 2),
        };
    }

    pub fn alignedN(self: Cfg) i64 {
        const lane_width = self.lanes();
        return switch (self.fuse_act) {
            .none => @divCeil(self.outSizeN(), lane_width) * lane_width,
            .silu => self.outSizeN(),
        };
    }

    pub fn rhsTileN(self: Cfg) i64 {
        return switch (self.fuse_act) {
            .none => self.tile_n,
            .silu => self.tile_n * 2,
        };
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

fn expertIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx: *PipeCtx, checkpoint_order: bool) []const pipeline.BlockIndex {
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
    return expertIndexMap(b, indices, ctx, !ctx.cfg.transposed_weights);
}

fn rhsUpIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, 3) catch @panic("gmm_ep rhsUpIndexMap OOM");
    const gm_id = gridGmId(ctx.cfg, indices);
    const n_id = gridNId(ctx.cfg, indices);
    const k_id = indices[2];
    const num_n = @divExact(ctx.cfg.outSizeN(), ctx.cfg.tile_n);
    out[0] = .{ .scalar = metaLoad(b, ctx.meta.group_id, gm_id) };
    out[1] = .{ .scalar = k_id };
    out[2] = .{ .scalar = b.addi(n_id, b.constant(.i32, num_n)) };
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
    const supported_scales = (cfg.scale_dtype == .i8 and cfg.block_k == 32 and cfg.block_n == 1 and @mod(cfg.size_k, 128) == 0 and @mod(cfg.scaleKRows(), 32) == 0) or
        (cfg.scale_dtype == .f32 and cfg.block_k == 16 and cfg.block_n == 1 and @mod(cfg.size_k, 128) == 0) or
        (isFp8Block128(cfg) and @mod(cfg.size_k, 128) == 0 and @mod(cfg.outSizeN(), 256) == 0 and @mod(cfg.tile_m, 16) == 0 and @mod(cfg.scaleKRows(), 8) == 0 and @mod(cfg.scaleNCols(), 128) == 0);
    return supportsDualMxuMx4(cfg.capability) and
        supported_rhs and
        cfg.transposed_weights and
        cfg.transposed_scales and
        supported_scales and
        cfg.lhs_dtype == .bf16 and
        cfg.size_k >= 256;
}

fn dequantMx4Tile256x128Padded(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs_ref: pipeline.RefWindow,
    scales_ref: pipeline.RefWindow,
    s_f32_scratch: ?mtt.Value,
    k0: i64,
    rhs_n0: i64,
    scratch_n0: i64,
    s_off: i64,
) mtt.Value {
    const k_len = @min(@as(i64, 256), cfg.size_k - k0);
    var w_bf16 = if (cfg.packed_fp4) blk: {
        const w_i8 = loadBlock(b, rhs_ref, @divExact(k0, 2), rhs_n0, @divExact(k_len, 2), 128);
        break :blk b.bitCastShape(w_i8, &.{ k_len, 128 }, .f4e2m1).to(.bf16);
    } else blk: {
        const w_f8 = loadBlock(b, rhs_ref, k0, rhs_n0, k_len, 128);
        break :blk w_f8.to(.bf16);
    };
    // With block_k=32 and a 128-K tail, k_len/block_k=4 is below the 8-sublane f32 vector load minimum.
    // Zero-pad weights to 256 rows first and multiply against 8 scale rows (padded E8M0 zeros decode to finite 2^-127).
    const scale_k: i64 = if (cfg.block_k == 32 and k_len < 256) 256 else k_len;
    if (scale_k > k_len) {
        w_bf16 = b.concatenate(&.{ w_bf16, b.zeros(&.{ scale_k - k_len, 128 }, .bf16) }, 0);
    }
    const k_blocks = @divExact(scale_k, cfg.block_k);
    const s_f32 = if (s_f32_scratch) |scratch|
        b.vectorLoadShape(scratch, &.{ b.constIndex(s_off), b.constIndex(scratch_n0) }, &.{ k_blocks, 128 })
    else
        loadBlock(b, scales_ref, @divExact(k0, cfg.block_k), rhs_n0, k_blocks, 128);
    const s_bf16 = b.shapeCast(b.broadcastTo(b.shapeCast(s_f32, &.{ k_blocks, 1, 128 }), &.{ k_blocks, cfg.block_k, 128 }), &.{ scale_k, 128 }).to(.bf16);
    const prod = b.mulf(w_bf16, s_bf16);
    if (scale_k == 256) return prod;
    return b.concatenate(&.{ prod, b.zeros(&.{ 256 - scale_k, 128 }, .bf16) }, 0);
}

fn dequantMx4Tile256x256Padded(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs_ref: pipeline.RefWindow,
    scales_ref: pipeline.RefWindow,
    s_f32_scratch: ?mtt.Value,
    k0: i64,
    rhs_n0: i64,
    scratch_n0: i64,
    s_off: i64,
) mtt.Value {
    const left = dequantMx4Tile256x128Padded(b, cfg, rhs_ref, scales_ref, s_f32_scratch, k0, rhs_n0, scratch_n0, s_off);
    const right = dequantMx4Tile256x128Padded(b, cfg, rhs_ref, scales_ref, s_f32_scratch, k0, rhs_n0 + 128, scratch_n0 + 128, s_off);
    return b.concatenate(&.{ left, right }, 1);
}

/// Loads `[8, 256] f32` covering 8 K-blocks (1024 K elements) x 2 N-blocks (256 N cols) from
/// `[scale_k_rows, scale_n_cols] f32` for `fp8_block128`. `n_blk_start` must be even so `(n_blk_start, n_blk_start + 1)`
/// never crosses a 128-lane chunk boundary.
fn loadFp8Block128ScaleGroup8x256(
    b: *mtt.Builder,
    cfg: Cfg,
    scales_ref: pipeline.RefWindow,
    k_blk_base: i64,
    n_blk_start: mtt.Value,
) mtt.Value {
    const s_8x128, const c0 = if (cfg.scaleNCols() == 128)
        .{ loadBlock(b, scales_ref, k_blk_base, 0, 8, 128), n_blk_start }
    else blk: {
        const c128 = b.constant(.i32, 128);
        const col_base = b.assumeMultiple(b.muli(b.divui(n_blk_start, c128), c128), 128);
        const col_off = b.remui(n_blk_start, c128);
        const s_slice = b.memRefSlice(
            scales_ref.buf.?,
            &.{ scales_ref.slot.?, b.constant(.i32, k_blk_base), col_base },
            &.{ 1, 8, 128 },
            &.{},
        );
        const raw = b.shapeCast(
            b.vectorLoadShape(s_slice, &.{ b.constIndex(0), b.constIndex(0), b.constIndex(0) }, &.{ 1, 8, 128 }),
            &.{ 8, 128 },
        );
        break :blk .{ raw, col_off };
    };
    const c1 = b.addi(c0, b.constant(.i32, 1));
    const v0 = b.dynamicGather(s_8x128, b.splat(c0, &.{ 8, 128 }, .i32), &.{1});
    const v1 = b.dynamicGather(s_8x128, b.splat(c1, &.{ 8, 128 }, .i32), &.{1});
    return b.concatenate(&.{ v0, v1 }, 1);
}

fn broadcastScaleRow128Bf16(b: *mtt.Builder, s_8x256_f32: mtt.Value, row: i64) mtt.Value {
    const r1 = b.vectorExtractStridedSlice(s_8x256_f32, &.{ row, 0 }, &.{ 1, 256 }, &.{ 1, 1 });
    const r16 = b.broadcastTo(r1, &.{ 16, 256 }).to(.bf16);
    const r32 = b.concatenate(&.{ r16, r16 }, 0);
    const r64 = b.concatenate(&.{ r32, r32 }, 0);
    return b.concatenate(&.{ r64, r64 }, 0);
}

fn dequantFp8Block128Tile256x256Padded(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs_ref: pipeline.RefWindow,
    s_8x256_f32: mtt.Value,
    k0: i64,
    rhs_n0: i64,
) mtt.Value {
    const k_len = @min(@as(i64, 256), cfg.size_k - k0);
    const r0 = @mod(@divExact(k0, 128), 8);
    const w_bf16 = loadBlock(b, rhs_ref, k0, rhs_n0, k_len, 256).to(.bf16);
    const row0_128 = broadcastScaleRow128Bf16(b, s_8x256_f32, r0);
    if (k_len == 128) {
        const prod = b.mulf(w_bf16, row0_128);
        return b.concatenate(&.{ prod, b.zeros(&.{ 128, 256 }, .bf16) }, 0);
    }
    const row1_128 = broadcastScaleRow128Bf16(b, s_8x256_f32, r0 + 1);
    return b.mulf(w_bf16, b.concatenate(&.{ row0_128, row1_128 }, 0));
}

fn loadLhsTile256Padded(b: *mtt.Builder, cfg: Cfg, lhs_ref_2d: mtt.Value, k0: i64) mtt.Value {
    const k_len = @min(@as(i64, 256), cfg.size_k - k0);
    const tile = b.vectorLoadShape(lhs_ref_2d, &.{ b.constIndex(0), b.constIndex(k0) }, &.{ cfg.tile_m, k_len });
    if (k_len == 256) return tile;
    return b.concatenate(&.{ tile, b.zeros(&.{ cfg.tile_m, 256 - k_len }, .bf16) }, 1);
}

fn refreshScaleScratchF32256(
    b: *mtt.Builder,
    scales_ref: pipeline.RefWindow,
    s_f32_scratch: mtt.Value,
    k_blk: i64,
    s_rows: i64,
    rhs_n0: i64,
    dst_n0: i64,
) void {
    inline for ([2]i64{ 0, 128 }) |off| {
        const s_i8 = loadBlock(b, scales_ref, k_blk, rhs_n0 + off, s_rows, 128);
        const s_f32 = b.bitCast(s_i8, .f8e8m0).to(.f32);
        b.vectorStoreAt(s_f32_scratch, s_f32, &.{ b.constIndex(0), b.constIndex(dst_n0 + off) });
    }
}

fn refreshScaleScratchF32Pair(
    b: *mtt.Builder,
    scales_ref: pipeline.RefWindow,
    s_f32_scratch: mtt.Value,
    k_blk: i64,
    s_rows: i64,
    rhs_n0: i64,
    rhs_n1: i64,
) void {
    refreshScaleScratchF32256(b, scales_ref, s_f32_scratch, k_blk, s_rows, rhs_n0, 0);
    refreshScaleScratchF32256(b, scales_ref, s_f32_scratch, k_blk, s_rows, rhs_n1, 256);
}

/// Loads `[tile_m, 256] f32` per-row routing weights starting at `m_start` from VMEM `[weight_rows, 128] f32`.
/// Requires `tile_m <= 128` and `m_start` aligned to `tile_m` where `tile_m` divides `128`.
fn loadRouteWeightsTile256(
    b: *mtt.Builder,
    cfg: Cfg,
    weights_vmem: mtt.Value,
    m_start: mtt.Value,
) mtt.Value {
    std.debug.assert(cfg.tile_m <= 128 and @mod(128, cfg.tile_m) == 0);
    const c8 = b.constant(.i32, 8);
    const c128 = b.constant(.i32, 128);
    const c0_idx = b.constIndex(0);
    const row_id = b.divsi(m_start, c128);
    const col_off = b.remsi(m_start, c128);
    const blk_row = b.muli(b.divsi(row_id, c8), c8);
    const sub_row = b.remsi(row_id, c8);
    const w_8 = b.vectorLoadShape(weights_vmem, &.{ b.toIndex(blk_row), c0_idx }, &.{ 8, 128 });
    const rmask = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(sub_row, &.{ 8, 128 }));
    const w_1x128 = b.shapeCast(
        b.multiReduction(.add, b.select(rmask, w_8, b.zeros(&.{ 8, 128 }, .f32)), b.zeros(&.{128}, .f32), &.{0}),
        &.{ 1, 128 },
    );
    const w_bc = b.broadcastTo(w_1x128, &.{ cfg.tile_m, 128 });
    const gather_idx = b.addi(b.iota(&.{ cfg.tile_m, 128 }, .i32, &.{0}), b.broadcastTo(col_off, &.{ cfg.tile_m, 128 }));
    const w_tile = b.dynamicGather(w_bc, gather_idx, &.{1});
    return b.concatenate(&.{ w_tile, w_tile }, 1);
}

/// Zero-transpose MXFP4 / MXFP8 / NVFP4 / FP8-block128 W4A16/W8A16 matmul that stores straight
/// into `out_ref_2d`, with optional fused SwiGLU + clamp/bias + routing weights (`.before_down` in
/// `.silu` or `.after_down` in `.none`). Pairs of 256-column blocks run on both MXUs (`matmulPushRhs`
/// + `matmulAccLhs` + one `matmulPop`) with double-buffered staging registers, keeping the
/// accumulators in the MXUs across all K; other widths go 128 columns at a time.
fn scaledMatmulMx4Bf16Store(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_ref_2d: mtt.Value,
    rhs_ref: pipeline.RefWindow,
    rhs_up_ref: ?pipeline.RefWindow,
    scales_ref: pipeline.RefWindow,
    route_weights_vmem: ?mtt.Value,
    m_start: mtt.Value,
    n_id: mtt.Value,
    out_ref_2d: mtt.Value,
) void {
    const n = cfg.tile_n;
    const is_i8_scales = cfg.scale_dtype == .i8;
    const is_fp8_b128 = isFp8Block128(cfg);
    const split_silu = cfg.splitSiluRhs();
    const scale_cols = cfg.scaleKRows();
    const steps_k: usize = @intCast(@divCeil(cfg.size_k, 256));

    // Each dual-MXU pass fills two [tile_m, 256] accumulators: the gate and up halves for fused
    // SwiGLU, otherwise two adjacent column blocks (plus a single-MXU 256-col tail if n % 512 == 256).
    const max_acc_m: i64 = @as(i64, cfg.capability.numAccumulators().?) * cfg.sublanes();
    const use_staged_mxu = switch (cfg.fuse_act) {
        .silu => true,
        .none => @mod(n, 256) == 0 and @mod(cfg.tile_m, 16) == 0 and cfg.tile_m <= max_acc_m,
    };
    if (use_staged_mxu) {
        if (cfg.fuse_act == .silu) stdx.debug.assert(@mod(n, 256) == 0 and @mod(cfg.tile_m, 16) == 0 and cfg.tile_m <= max_acc_m, "Fused SwiGLU needs tile_n % 256 == 0 and tile_m % 16 == 0 within accumulator capacity {}, got {} and {}", .{ max_acc_m, n, cfg.tile_m });
        const num_dual: i64 = if (cfg.fuse_act == .silu) @divExact(n, 256) else @divFloor(n, 512);
        const has_n_tail = cfg.fuse_act == .none and @mod(n, 512) == 256;
        const s_f32_scratch: ?mtt.Value = if (is_i8_scales) b.memRefAlloca(&.{ 32, 512 }, .f32, .vmem) else null;
        const tile_shape: []const i64 = &.{ cfg.tile_m, 256 };
        const n_blk_tile_base: mtt.Value = if (!is_fp8_b128)
            undefined
        else if (@divCeil(cfg.alignedN(), cfg.tile_n) == 1)
            b.constant(.i32, 0)
        else
            b.muli(n_id, b.constant(.i32, @divExact(cfg.tile_n, 128)));

        var pass: i64 = 0;
        while (pass < num_dual) : (pass += 1) {
            const n0 = pass * (if (cfg.fuse_act == .silu) @as(i64, 256) else @as(i64, 512));
            const rhs1_ref = if (split_silu) rhs_up_ref.? else rhs_ref;
            const n1 = if (cfg.fuse_act == .silu) (if (split_silu) n0 else n + n0) else n0 + 256;
            const n0_blk: mtt.Value = if (is_fp8_b128) b.addi(n_blk_tile_base, b.constant(.i32, @divExact(n0, 128))) else undefined;
            const n1_blk: mtt.Value = if (is_fp8_b128) b.addi(n_blk_tile_base, b.constant(.i32, @divExact(if (cfg.fuse_act == .silu) cfg.outSizeN() + n0 else n1, 128))) else undefined;
            const region = b.openRegion();
            {
                const acc0 = b.allocAcc(.{ cfg.tile_m, 256 }, .f32, 0);
                const acc1 = b.allocAcc(.{ cfg.tile_m, 256 }, .f32, 1);

                var fp8_s0: mtt.Value = undefined;
                var fp8_s1: mtt.Value = undefined;
                if (is_fp8_b128) {
                    fp8_s0 = loadFp8Block128ScaleGroup8x256(b, cfg, scales_ref, 0, n0_blk);
                    fp8_s1 = loadFp8Block128ScaleGroup8x256(b, cfg, scales_ref, 0, n1_blk);
                } else if (s_f32_scratch) |scratch| {
                    refreshScaleScratchF32Pair(b, scales_ref, scratch, 0, @min(@as(i64, 32), scale_cols), n0, n1);
                }
                const rhs0_first = if (is_fp8_b128)
                    dequantFp8Block128Tile256x256Padded(b, cfg, rhs_ref, fp8_s0, 0, n0)
                else
                    dequantMx4Tile256x256Padded(b, cfg, rhs_ref, scales_ref, s_f32_scratch, 0, n0, 0, 0);
                b.matmulPushRhs(rhs0_first, 0, .{ .staging_register = 0, .transpose = false });
                const rhs1_first = if (is_fp8_b128)
                    dequantFp8Block128Tile256x256Padded(b, cfg, rhs1_ref, fp8_s1, 0, n1)
                else
                    dequantMx4Tile256x256Padded(b, cfg, rhs1_ref, scales_ref, s_f32_scratch, 0, n1, 256, 0);
                b.matmulPushRhs(rhs1_first, 1, .{ .staging_register = 0, .transpose = false });

                for (0..steps_k) |k_step| {
                    const k0: i64 = @intCast(k_step * 256);
                    const reg_cur: i32 = @intCast(k_step % 2);
                    const lhs_k = loadLhsTile256Padded(b, cfg, lhs_ref_2d, k0);

                    if (k_step + 1 < steps_k) {
                        const k_next: i64 = @intCast((k_step + 1) * 256);
                        const k_blk_next = @divExact(k_next, cfg.block_k);
                        const reg_next: i32 = @intCast((k_step + 1) % 2);
                        if (is_fp8_b128) {
                            if (@mod(k_blk_next, 8) == 0) {
                                fp8_s0 = loadFp8Block128ScaleGroup8x256(b, cfg, scales_ref, k_blk_next, n0_blk);
                                fp8_s1 = loadFp8Block128ScaleGroup8x256(b, cfg, scales_ref, k_blk_next, n1_blk);
                            }
                            const rhs0_next = dequantFp8Block128Tile256x256Padded(b, cfg, rhs_ref, fp8_s0, k_next, n0);
                            b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = false });
                            const rhs1_next = dequantFp8Block128Tile256x256Padded(b, cfg, rhs1_ref, fp8_s1, k_next, n1);
                            b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = false });
                        } else {
                            const s_off_next = @mod(k_blk_next, 32);
                            if (s_f32_scratch) |scratch| {
                                if (s_off_next == 0) {
                                    refreshScaleScratchF32Pair(b, scales_ref, scratch, k_blk_next, @min(@as(i64, 32), scale_cols - k_blk_next), n0, n1);
                                }
                            }
                            const rhs0_next = dequantMx4Tile256x256Padded(b, cfg, rhs_ref, scales_ref, s_f32_scratch, k_next, n0, 0, s_off_next);
                            b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = false });
                            const rhs1_next = dequantMx4Tile256x256Padded(b, cfg, rhs1_ref, scales_ref, s_f32_scratch, k_next, n1, 256, s_off_next);
                            b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = false });
                        }
                    }

                    b.matmulAccLhs(acc0, lhs_k, .{ .load_staged_rhs = reg_cur });
                    b.matmulAccLhs(acc1, lhs_k, .{ .load_staged_rhs = reg_cur });
                }

                const res0 = b.matmulPop(acc0);
                const res1 = b.matmulPop(acc1);
                switch (cfg.fuse_act) {
                    .silu => {
                        var gate = res0;
                        var up = res1;
                        if (cfg.swiglu_limit) |lim| {
                            const hi = b.splat(lim, tile_shape, .f32);
                            const lo = b.splat(-lim, tile_shape, .f32);
                            gate = b.minimumf(gate, hi);
                            up = b.maximumf(b.minimumf(up, hi), lo);
                        }
                        if (cfg.swiglu_bias) |bias| {
                            up = b.addf(up, b.splat(bias, tile_shape, .f32));
                        }
                        var act = b.mulf(silu(b, gate, tile_shape), up);
                        if (route_weights_vmem) |rw_vmem| {
                            act = b.mulf(act, loadRouteWeightsTile256(b, cfg, rw_vmem, m_start));
                        }
                        const out_tile = if (cfg.out_dtype == .f32) act else act.to(cfg.out_dtype);
                        b.vectorStoreAt(out_ref_2d, out_tile, &.{ b.constIndex(0), b.constIndex(n0) });
                    },
                    .none => {
                        var r0 = res0;
                        var r1 = res1;
                        if (route_weights_vmem) |rw_vmem| {
                            const rw = loadRouteWeightsTile256(b, cfg, rw_vmem, m_start);
                            r0 = b.mulf(r0, rw);
                            r1 = b.mulf(r1, rw);
                        }
                        const out0 = if (cfg.out_dtype == .f32) r0 else r0.to(cfg.out_dtype);
                        const out1 = if (cfg.out_dtype == .f32) r1 else r1.to(cfg.out_dtype);
                        b.vectorStoreAt(out_ref_2d, out0, &.{ b.constIndex(0), b.constIndex(n0) });
                        b.vectorStoreAt(out_ref_2d, out1, &.{ b.constIndex(0), b.constIndex(n1) });
                    },
                }
            }
            b.closeRegion(region);
        }

        if (has_n_tail) {
            const n0 = num_dual * 512;
            const n0_blk: mtt.Value = if (is_fp8_b128) b.addi(n_blk_tile_base, b.constant(.i32, @divExact(n0, 128))) else undefined;
            const region = b.openRegion();
            {
                const acc0 = b.allocAcc(.{ cfg.tile_m, 256 }, .f32, 0);
                var fp8_s0: mtt.Value = undefined;
                if (is_fp8_b128) {
                    fp8_s0 = loadFp8Block128ScaleGroup8x256(b, cfg, scales_ref, 0, n0_blk);
                } else if (s_f32_scratch) |scratch| {
                    refreshScaleScratchF32256(b, scales_ref, scratch, 0, @min(@as(i64, 32), scale_cols), n0, 0);
                }
                const rhs0_first = if (is_fp8_b128)
                    dequantFp8Block128Tile256x256Padded(b, cfg, rhs_ref, fp8_s0, 0, n0)
                else
                    dequantMx4Tile256x256Padded(b, cfg, rhs_ref, scales_ref, s_f32_scratch, 0, n0, 0, 0);
                b.matmulPushRhs(rhs0_first, 0, .{ .staging_register = 0, .transpose = false });

                for (0..steps_k) |k_step| {
                    const k0: i64 = @intCast(k_step * 256);
                    const reg_cur: i32 = @intCast(k_step % 2);
                    const lhs_k = loadLhsTile256Padded(b, cfg, lhs_ref_2d, k0);

                    if (k_step + 1 < steps_k) {
                        const k_next: i64 = @intCast((k_step + 1) * 256);
                        const k_blk_next = @divExact(k_next, cfg.block_k);
                        const reg_next: i32 = @intCast((k_step + 1) % 2);
                        if (is_fp8_b128) {
                            if (@mod(k_blk_next, 8) == 0) {
                                fp8_s0 = loadFp8Block128ScaleGroup8x256(b, cfg, scales_ref, k_blk_next, n0_blk);
                            }
                            const rhs0_next = dequantFp8Block128Tile256x256Padded(b, cfg, rhs_ref, fp8_s0, k_next, n0);
                            b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = false });
                        } else {
                            const s_off_next = @mod(k_blk_next, 32);
                            if (s_f32_scratch) |scratch| {
                                if (s_off_next == 0) {
                                    refreshScaleScratchF32256(b, scales_ref, scratch, k_blk_next, @min(@as(i64, 32), scale_cols - k_blk_next), n0, 0);
                                }
                            }
                            const rhs0_next = dequantMx4Tile256x256Padded(b, cfg, rhs_ref, scales_ref, s_f32_scratch, k_next, n0, 0, s_off_next);
                            b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = false });
                        }
                    }

                    b.matmulAccLhs(acc0, lhs_k, .{ .load_staged_rhs = reg_cur });
                }

                var r0 = b.matmulPop(acc0);
                if (route_weights_vmem) |rw_vmem| {
                    r0 = b.mulf(r0, loadRouteWeightsTile256(b, cfg, rw_vmem, m_start));
                }
                const out0 = if (cfg.out_dtype == .f32) r0 else r0.to(cfg.out_dtype);
                b.vectorStoreAt(out_ref_2d, out0, &.{ b.constIndex(0), b.constIndex(n0) });
            }
            b.closeRegion(region);
        }
        return;
    }

    const s_f32_scratch: ?mtt.Value = if (is_i8_scales) b.memRefAlloca(&.{ 32, 128 }, .f32, .vmem) else null;
    var n0: i64 = 0;
    while (n0 < n) : (n0 += 128) {
        var acc0 = b.zeros(&.{ cfg.tile_m, 128 }, .f32);
        for (0..steps_k) |k_step| {
            const k0: i64 = @intCast(k_step * 256);
            const k_blk = @divExact(k0, cfg.block_k);
            const s_off = @mod(k_blk, 32);
            if (s_f32_scratch) |scratch| {
                if (s_off == 0) {
                    const s_rows = @min(@as(i64, 32), scale_cols - k_blk);
                    const s_i8 = loadBlock(b, scales_ref, k_blk, n0, s_rows, 128);
                    b.vectorStoreAt(scratch, b.bitCast(s_i8, .f8e8m0).to(.f32), &.{ b.constIndex(0), b.constIndex(0) });
                }
            }
            const lhs_k = loadLhsTile256Padded(b, cfg, lhs_ref_2d, k0);
            const rhs0 = dequantMx4Tile256x128Padded(b, cfg, rhs_ref, scales_ref, s_f32_scratch, k0, n0, 0, s_off);
            acc0 = matmulNN(b, lhs_k, rhs0, acc0);
        }
        const out0 = if (cfg.out_dtype == .f32) acc0 else acc0.to(cfg.out_dtype);
        b.vectorStoreAt(out_ref_2d, out0, &.{ b.constIndex(0), b.constIndex(n0) });
    }
}

/// Dequantizes only the current MXU tile; expert weights stay quantized in HBM.
fn scaledMatmul(b: *mtt.Builder, cfg: Cfg, lhs: mtt.Value, rhs_ref: pipeline.RefWindow, scales_ref: pipeline.RefWindow) mtt.Value {
    stdx.debug.assert(cfg.fuse_act == .none, "Only the dual-MXU MXFP4 path fuses an activation, got {}", .{cfg.fuse_act});
    const n = cfg.tile_n;
    var acc = b.zeros(&.{ cfg.tile_m, n }, .f32);
    const scale_rows = @divExact(n, cfg.block_n);
    const scale_cols = @divExact(cfg.size_k, cfg.block_k);
    const raw_scales = if (cfg.transposed_scales)
        loadBlock(b, scales_ref, 0, 0, scale_cols, scale_rows)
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
        const exponents = if (cfg.transposed_scales) unsigned else b.transpose(unsigned, &.{ 1, 0 });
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
    return if (channel_scale) |scale| b.mulf(acc, b.broadcastTo(scale, &.{ cfg.tile_m, n })) else acc;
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
        if (canUseFastMx4Bf16(cfg)) {
            const out_ref_2d = b.memRefReshape(out_ref, &.{ cfg.tile_m, cfg.tile_n });
            const route_w_vmem: ?mtt.Value = if (cfg.has_route_weights) refs[rw_idx].buf.? else null;
            const m_start = if (cfg.has_route_weights) metaLoad(b, ctx.meta.m_offset, gm_id) else b.constant(.i32, 0);
            const n_id = gridNId(cfg, indices);
            scaledMatmulMx4Bf16Store(b, cfg, lhs_ref_2d, refs[1], rhs_up_ref, refs[scales_idx], route_w_vmem, m_start, n_id, out_ref_2d);
        } else {
            std.debug.assert(!cfg.has_route_weights);
            const acc = scaledMatmul(b, cfg, b.refLoad(lhs_ref_2d), refs[1], refs[scales_idx]);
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

fn runImpl(b: *mtt.Builder, cfg: Cfg, comptime scaled: bool, comptime weighted: bool) mtt.FinishError!void {
    const storage_factor: i64 = if (cfg.packed_fp4) 2 else 1;
    validateConfig(cfg);
    std.debug.assert(cfg.scaled() == scaled);
    std.debug.assert(cfg.has_route_weights == weighted);
    if (weighted) std.debug.assert(scaled and cfg.weight_rows > 0 and @mod(cfg.weight_rows, 8) == 0);

    const rhs_shape: []const i64 = if (cfg.transposed_weights)
        &.{ cfg.size_group, @divExact(cfg.size_k, storage_factor), cfg.size_n }
    else
        &.{ cfg.size_group, cfg.size_n, @divExact(cfg.size_k, storage_factor) };
    const scale_shape: []const i64 = if (!scaled) &.{} else if (cfg.transposed_scales)
        &.{ cfg.size_group, cfg.scaleKRows(), cfg.scaleNCols() }
    else
        &.{ cfg.size_group, cfg.scaleNCols(), cfg.scaleKRows() };
    const a = if (weighted) try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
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
    }) else if (scaled) try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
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
        .group_offset = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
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
        .block_shape = &.{ .squeezed, .{ .blocked = @divExact(cfg.size_k, storage_factor) }, .{ .blocked = cfg.tile_n } },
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
            .block_shape = &.{ .squeezed, .{ .blocked = cfg.scaleKRows() }, .{ .blocked = cfg.scaleNCols() } },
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
    return runImpl(b, cfg, false, false);
}

fn runScaled(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true, false);
}

fn runScaledWeighted(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true, true);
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

    const unit = b.addi(b.muli(a.core_idx, b.constant(.i32, cfg.num_subcores)), a.subcore_idx);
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

    var blk_loop = b.openFor(row_worker, num_blocks, row_workers, .{});
    {
        const blk_idx = blk_loop.iv;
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
                var z_loop = b.openFor(col_start, col_end, c1, .{});
                {
                    const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, b.muli(z_loop.iv, col_w_c) }, &.{ 8, col_width }, &.{});
                    b.enqueueDma(z_out, out_dst, z_sem, .{});
                    b.waitDma2(z_sem, z_out, out_dst, .{});
                    z_loop.close();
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
    const unit = b.addi(b.muli(a.core_idx, b.constant(.i32, cfg.num_subcores)), a.subcore_idx);

    var blk_loop = b.openFor(unit, b.constant(.i32, num_blocks), b.constant(.i32, units), .{});
    {
        const blk_idx = blk_loop.iv;
        const out_row_base = b.muli(blk_idx, c8);
        const pos_base = b.muli(blk_idx, max_routes_c);
        const pos_hbm = b.memRefSlice(a.route_pos, &.{pos_base}, &.{max_routes_per_blk}, &.{});
        b.enqueueDma(pos_hbm, a.pos_buf, dma_sem, .{});
        inline for (0..tokens_blk_u) |r| {
            b.scalarStore(a.tok_cnt, c0, &.{b.constIndex(@as(i64, @intCast(r)))});
        }
        b.waitDma2(dma_sem, pos_hbm, a.pos_buf, .{});

        // Compact valid local routes (>= 0) for this 16-token block into [0..count)
        // and record per-token route indices for the direct 0/1-route and register-sum paths.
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
        const count = compact_loop.results[0];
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
                var z_loop = b.openFor(c0, num_col_blks_c, c1, .{});
                {
                    const col_off = b.muli(z_loop.iv, col_w_c);
                    const out_dst = b.memRefSlice(out_i32, &.{ out_row_base, col_off }, &.{ out_rows_blk, col_width }, &.{});
                    b.enqueueDma(z_out, out_dst, z_sem, .{});
                    b.waitDma2(z_sem, z_out, out_dst, .{});
                    z_loop.close();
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

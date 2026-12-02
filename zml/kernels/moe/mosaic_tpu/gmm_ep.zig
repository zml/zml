const std = @import("std");

const zml = @import("zml/core");
const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const mtt_kernel = zml.kernel.mosaic_tpu;

fn cdiv(x: i64, y: i64) i64 {
    return @divFloor(x + y - 1, y);
}

fn alignTo(x: i64, y: i64) i64 {
    return cdiv(x, y) * y;
}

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
        gelu,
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

    pub fn outSizeN(self: Cfg) i64 {
        return switch (self.fuse_act) {
            .none => self.size_n,
            .silu, .gelu => @divExact(self.size_n, 2),
        };
    }

    pub fn alignedN(self: Cfg) i64 {
        return switch (self.fuse_act) {
            .none => alignTo(self.outSizeN(), 128),
            .silu, .gelu => self.outSizeN(),
        };
    }

    pub fn rhsTileN(self: Cfg) i64 {
        return switch (self.fuse_act) {
            .none => self.tile_n,
            .silu, .gelu => self.tile_n * 2,
        };
    }

    pub fn maxNumGm(self: Cfg) i64 {
        return self.size_group + cdiv(self.size_m, self.tile_m) - 1;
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
    std.debug.assert(cdiv(cfg.size_k, cfg.tile_k) == 1);
    std.debug.assert(@mod(cfg.tile_k, 128) == 0);
    std.debug.assert(@mod(cfg.rhsTileN(), 128) == 0);
    if (cfg.fuse_act != .none) {
        std.debug.assert(@mod(cfg.size_n, 2) == 0);
        std.debug.assert(cdiv(cfg.alignedN(), cfg.tile_n) == 1);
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

fn winRef(b: *mtt.Builder, rw: pipeline.RefWindow, shape: []const i64) mtt.Value {
    const buf = rw.buf.?;
    const slot = rw.slot orelse return buf;
    const a = b.arena.allocator();
    const rank = shape.len + 1;
    const base = a.alloc(mtt.Value, rank) catch @panic("gmm_ep winRef OOM");
    const result_shape = a.alloc(i64, rank) catch @panic("gmm_ep winRef OOM");
    base[0] = slot;
    result_shape[0] = 1;
    for (shape, 0..) |d, i| {
        base[i + 1] = b.constant(.i32, 0);
        result_shape[i + 1] = d;
    }
    const sliced = b.memRefSlice(buf, base, result_shape, &.{});
    return b.memRefSqueeze(sliced, shape);
}

fn metaLoad(b: *mtt.Builder, ref: mtt.Value, idx: mtt.Value) mtt.Value {
    return b.scalarLoad(ref, &.{b.toIndex(idx)});
}

fn gridGmId(cfg: Cfg, indices: []const mtt.Value) mtt.Value {
    return indices[if (cfg.block_k != 0) 0 else 1];
}

fn gridNId(cfg: Cfg, indices: []const mtt.Value) mtt.Value {
    return indices[if (cfg.block_k != 0) 1 else 0];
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
    return expertIndexMap(b, indices, ctx, ctx.cfg.block_k != 0 and !ctx.cfg.transposed_weights);
}

fn scaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    return expertIndexMap(b, indices, ctx, !ctx.cfg.transposed_scales);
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
    if (cfg.block_k != 0) {
        out[0] = indices[0];
        out[1] = b.constant(.i32, 0);
    } else {
        out[0] = b.constant(.i32, 0);
        out[1] = indices[0];
    }
    out[2] = b.constant(.i32, 0);
    return out;
}

fn lhsIndexMap1D(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    return lhsIndexMap(b, indices1DTo3D(b, ctx.cfg, indices), ctx_opaque);
}

fn rhsIndexMap1D(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    return rhsIndexMap(b, indices1DTo3D(b, ctx.cfg, indices), ctx_opaque);
}

fn scaleIndexMap1D(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    return scaleIndexMap(b, indices1DTo3D(b, ctx.cfg, indices), ctx_opaque);
}

fn outIndexMap1D(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    return outIndexMap(b, indices1DTo3D(b, ctx.cfg, indices), ctx_opaque);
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

fn matmulByMxuColumns(b: *mtt.Builder, cfg: Cfg, lhs: mtt.Value, rhs: mtt.Value, cols: i64) mtt.Value {
    if (cfg.tile_k > cfg.size_k) {
        std.debug.assert(cdiv(cfg.size_k, cfg.tile_k) == 1);
        std.debug.assert(@mod(cols, 128) == 0);

        const chunks = @divExact(cols, 128);
        const parts = b.arena.allocator().alloc(mtt.Value, @intCast(chunks)) catch @panic("gmm_ep matmul parts OOM");
        const tail_k = cfg.tile_k - cfg.size_k;
        const lhs_valid = b.vectorExtractStridedSlice(lhs, &.{ 0, 0 }, &.{ cfg.tile_m, cfg.size_k }, &.{ 1, 1 });
        const lhs_tail = b.vectorExtractStridedSlice(lhs, &.{ 0, cfg.size_k }, &.{ cfg.tile_m, tail_k }, &.{ 1, 1 });

        var rev: i64 = 0;
        while (rev < chunks) : (rev += 1) {
            const chunk = chunks - 1 - rev;
            const start_n = chunk * 128;
            const rhs_valid = b.vectorExtractStridedSlice(rhs, &.{ 0, start_n }, &.{ cfg.size_k, 128 }, &.{ 1, 1 });
            const rhs_tail = b.vectorExtractStridedSlice(rhs, &.{ cfg.size_k, start_n }, &.{ tail_k, 128 }, &.{ 1, 1 });
            const zero = b.zeros(&.{ cfg.tile_m, 128 }, cfg.acc_dtype);
            const tail_acc = b.matmulOpts(lhs_tail, rhs_tail, zero, .{
                .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}),
            });
            parts[@intCast(chunk)] = b.matmulOpts(lhs_valid, rhs_valid, tail_acc, .{
                .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}),
            });
        }

        if (chunks == 1) return parts[0];

        const max_concat_inputs = 16;
        if (chunks <= max_concat_inputs) return b.concatenate(parts, 1);

        const groups = cdiv(chunks, max_concat_inputs);
        const group_parts = b.arena.allocator().alloc(mtt.Value, @intCast(groups)) catch @panic("gmm_ep matmul group parts OOM");
        var group: i64 = 0;
        while (group < groups) : (group += 1) {
            const start = group * max_concat_inputs;
            const end = @min(start + max_concat_inputs, chunks);
            const start_usize: usize = @intCast(start);
            const end_usize: usize = @intCast(end);
            const group_slice = parts[start_usize..end_usize];
            group_parts[@intCast(group)] = if (group_slice.len == 1) group_slice[0] else b.concatenate(group_slice, 1);
        }
        return b.concatenate(group_parts, 1);
    }

    if (cols <= 128) {
        return b.matmulOpts(lhs, rhs, b.zeros(&.{ cfg.tile_m, cols }, cfg.acc_dtype), .{
            .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}),
        });
    }

    std.debug.assert(@mod(cols, 128) == 0);
    const chunks = @divExact(cols, 128);
    const parts = b.arena.allocator().alloc(mtt.Value, @intCast(chunks)) catch @panic("gmm_ep matmul parts OOM");
    var rev: i64 = 0;
    while (rev < chunks) : (rev += 1) {
        const chunk = chunks - 1 - rev;
        const start_n = chunk * 128;
        const rhs_chunk = b.vectorExtractStridedSlice(rhs, &.{ 0, start_n }, &.{ cfg.tile_k, 128 }, &.{ 1, 1 });
        const zero = b.zeros(&.{ cfg.tile_m, 128 }, cfg.acc_dtype);
        parts[@intCast(chunk)] = b.matmulOpts(lhs, rhs_chunk, zero, .{
            .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}),
        });
    }

    if (chunks == 1) return parts[0];

    const max_concat_inputs = 16;
    if (chunks <= max_concat_inputs) return b.concatenate(parts, 1);

    const groups = cdiv(chunks, max_concat_inputs);
    const group_parts = b.arena.allocator().alloc(mtt.Value, @intCast(groups)) catch @panic("gmm_ep matmul group parts OOM");
    var group: i64 = 0;
    while (group < groups) : (group += 1) {
        const start = group * max_concat_inputs;
        const end = @min(start + max_concat_inputs, chunks);
        const start_usize: usize = @intCast(start);
        const end_usize: usize = @intCast(end);
        const group_slice = parts[start_usize..end_usize];
        group_parts[@intCast(group)] = if (group_slice.len == 1) group_slice[0] else b.concatenate(group_slice, 1);
    }
    return b.concatenate(group_parts, 1);
}

fn geluApprox(b: *mtt.Builder, x: mtt.Value, shape: []const i64) mtt.Value {
    const x2 = b.mulf(x, x);
    const x3 = b.mulf(x2, x);
    const cubic = b.mulf(x3, b.splat(@as(f32, 0.044715), shape, cfgAccDtype()));
    const inner = b.mulf(b.addf(x, cubic), b.splat(@as(f32, 0.7978845608028654), shape, cfgAccDtype()));
    return b.mulf(
        b.mulf(x, b.splat(@as(f32, 0.5), shape, cfgAccDtype())),
        b.addf(b.tanh(inner), b.splat(@as(f32, 1.0), shape, cfgAccDtype())),
    );
}

fn cfgAccDtype() mtt.DType {
    return .f32;
}

fn silu(b: *mtt.Builder, x: mtt.Value, shape: []const i64) mtt.Value {
    const one = b.splat(@as(f32, 1.0), shape, cfgAccDtype());
    const denom = b.addf(one, b.exp(b.negf(x)));
    return b.divf(x, denom);
}

fn applyFuseAct(b: *mtt.Builder, cfg: Cfg, acc: mtt.Value) mtt.Value {
    return switch (cfg.fuse_act) {
        .none => acc,
        .silu, .gelu => {
            const shape = &.{ cfg.tile_m, cfg.tile_n };
            const gate = b.vectorExtractStridedSlice(acc, &.{ 0, 0 }, shape, &.{ 1, 1 });
            const up = b.vectorExtractStridedSlice(acc, &.{ 0, cfg.outSizeN() }, shape, &.{ 1, 1 });
            const activated = switch (cfg.fuse_act) {
                .silu => silu(b, gate, shape),
                .gelu => geluApprox(b, gate, shape),
                .none => unreachable,
            };
            return b.mulf(activated, up);
        },
    };
}

fn loadColumns(b: *mtt.Builder, ref: pipeline.RefWindow, start: i64, rows: i64, cols: i64) mtt.Value {
    return b.shapeCast(b.vectorLoadShape(ref.buf.?, &.{ b.toIndex(ref.slot.?), b.constIndex(0), b.constIndex(start) }, &.{ 1, rows, cols }), &.{ rows, cols });
}

/// The operands are E4M3FN and the accumulator stays FP32 until the channel epilogue.
fn channelMatmul(b: *mtt.Builder, cfg: Cfg, lhs: mtt.Value, rhs_ref: pipeline.RefWindow, scales_ref: pipeline.RefWindow) mtt.Value {
    const n = cfg.tile_n;
    var acc = b.zeros(&.{ cfg.tile_m, n }, .f32);
    var k0: i64 = 0;
    while (k0 < cfg.size_k) : (k0 += 256) {
        const k = @min(256, cfg.size_k - k0);
        const rhs = b.transpose(loadColumns(b, rhs_ref, k0, n, k), &.{ 1, 0 });
        const x = b.vectorExtractStridedSlice(lhs, &.{ 0, k0 }, &.{ cfg.tile_m, k }, &.{ 1, 1 });
        acc = b.matmulOpts(x, rhs, acc, .{ .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}) });
    }
    const scales = b.transpose(loadColumns(b, scales_ref, 0, n, 1), &.{ 1, 0 });
    return b.mulf(acc, b.broadcastTo(scales, &.{ cfg.tile_m, n }));
}

fn canUseFastMx4Bf16(cfg: Cfg) bool {
    return cfg.packed_fp4 and
        cfg.transposed_weights and
        cfg.transposed_scales and
        cfg.scale_dtype == .i8 and
        cfg.lhs_dtype == .bf16 and
        cfg.block_k == 32 and
        cfg.block_n == 1 and
        @mod(cfg.size_k, 256) == 0 and
        @mod(cfg.tile_n, 128) == 0;
}

fn loadTransposedBlock(b: *mtt.Builder, ref: pipeline.RefWindow, row_start: i64, col_start: i64, rows: i64, cols: i64) mtt.Value {
    return b.shapeCast(
        b.vectorLoadShape(
            ref.buf.?,
            &.{ b.toIndex(ref.slot.?), b.constIndex(row_start), b.constIndex(col_start) },
            &.{ 1, rows, cols },
        ),
        &.{ rows, cols },
    );
}

fn dequantMx4Tile256x128(
    b: *mtt.Builder,
    rhs_ref: pipeline.RefWindow,
    s_f32_scratch: mtt.Value,
    k0: i64,
    n0: i64,
    s_off: i64,
) mtt.Value {
    const w_i8 = loadTransposedBlock(b, rhs_ref, @divExact(k0, 2), n0, 128, 128);
    const w_bf16 = b.bitCastShape(w_i8, &.{ 256, 128 }, .f4e2m1).to(.bf16);
    // Load 8 F32 scale rows (1 VREG, 1 row per 32-bit sublane — no bf16 sublane unpack),
    // broadcast 16x and pack to 8 BF16 VREGs, then repeat 2x via register reuse to 32 rows/block.
    const s_8_f32 = b.vectorLoadShape(s_f32_scratch, &.{ b.constIndex(s_off), b.constIndex(n0) }, &.{ 8, 128 });
    const s_8x16_bf16 = b.broadcastTo(b.shapeCast(s_8_f32, &.{ 8, 1, 128 }), &.{ 8, 16, 128 }).to(.bf16);
    const s_256 = b.shapeCast(b.broadcastTo(b.shapeCast(s_8x16_bf16, &.{ 8, 1, 16, 128 }), &.{ 8, 2, 16, 128 }), &.{ 256, 128 });
    return b.mulf(w_bf16, s_256);
}

fn dequantMx4Tile256x256(
    b: *mtt.Builder,
    rhs_ref: pipeline.RefWindow,
    s_f32_scratch: mtt.Value,
    k0: i64,
    n0: i64,
    s_off: i64,
) mtt.Value {
    const left = dequantMx4Tile256x128(b, rhs_ref, s_f32_scratch, k0, n0, s_off);
    const right = dequantMx4Tile256x128(b, rhs_ref, s_f32_scratch, k0, n0 + 128, s_off);
    return b.concatenate(&.{ left, right }, 1);
}

fn refreshScaleScratchF32(
    b: *mtt.Builder,
    scales_ref: pipeline.RefWindow,
    s_f32_scratch: mtt.Value,
    k_blk: i64,
    s_rows: i64,
    tile_n: i64,
) void {
    var col: i64 = 0;
    while (col < tile_n) : (col += 128) {
        const s_i8 = loadTransposedBlock(b, scales_ref, k_blk, col, s_rows, 128);
        const s_f32 = b.bitCast(s_i8, .f8e8m0).to(.f32);
        b.vectorStoreAt(s_f32_scratch, s_f32, &.{ b.constIndex(0), b.constIndex(col) });
    }
}

/// Zero-transpose, zero-spill MXFP4 W4A16 matmul for `[tile_m, K] bf16 @ ([K/2, tile_n] i8, [K/32, tile_n] i8)`.
/// Uses explicit dual-MXU (`matmulPushRhs` + `matmulAccLhs` + single `matmulPop`) with double-buffered
/// MXU staging registers when `tile_n % 512 == 0`, keeping accumulators hardware-resident across all K.
fn scaledMatmulMx4Bf16(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_ref_2d: mtt.Value,
    rhs_ref: pipeline.RefWindow,
    scales_ref: pipeline.RefWindow,
) mtt.Value {
    const n = cfg.tile_n;
    const scale_cols = @divExact(cfg.size_k, 32);
    const s_f32_scratch = b.memRefAlloca(&.{ 32, n }, .f32, .vmem);

    if (@mod(n, 512) == 0 and @mod(cfg.tile_m, 16) == 0) {
        const num_pairs = @divExact(n, 512);
        const steps_k: usize = @intCast(@divExact(cfg.size_k, 256));
        const out_vmem = b.memRefAlloca(&.{ cfg.tile_m, n }, .f32, .vmem);

        var pair: i64 = 0;
        while (pair < num_pairs) : (pair += 1) {
            const n0 = pair * 512;
            const region = b.openRegion();
            {
                const acc0 = b.allocAcc(.{ cfg.tile_m, 256 }, .f32, 0);
                const acc1 = b.allocAcc(.{ cfg.tile_m, 256 }, .f32, 1);

                refreshScaleScratchF32(b, scales_ref, s_f32_scratch, 0, @min(@as(i64, 32), scale_cols), n);
                const rhs0_first = dequantMx4Tile256x256(b, rhs_ref, s_f32_scratch, 0, n0, 0);
                b.matmulPushRhs(rhs0_first, 0, .{ .staging_register = 0, .transpose = false });
                const rhs1_first = dequantMx4Tile256x256(b, rhs_ref, s_f32_scratch, 0, n0 + 256, 0);
                b.matmulPushRhs(rhs1_first, 1, .{ .staging_register = 0, .transpose = false });

                for (0..steps_k) |k_step| {
                    const k0: i64 = @intCast(k_step * 256);
                    const reg_cur: i32 = @intCast(k_step % 2);
                    const lhs_k = b.vectorLoadShape(lhs_ref_2d, &.{ b.constIndex(0), b.constIndex(k0) }, &.{ cfg.tile_m, 256 });

                    if (k_step + 1 < steps_k) {
                        const k_next: i64 = @intCast((k_step + 1) * 256);
                        const k_blk_next = @divExact(k_next, 32);
                        const s_off_next = @mod(k_blk_next, 32);
                        if (s_off_next == 0) {
                            refreshScaleScratchF32(b, scales_ref, s_f32_scratch, k_blk_next, @min(@as(i64, 32), scale_cols - k_blk_next), n);
                        }
                        const reg_next: i32 = @intCast((k_step + 1) % 2);
                        const rhs0_next = dequantMx4Tile256x256(b, rhs_ref, s_f32_scratch, k_next, n0, s_off_next);
                        b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = false });
                        const rhs1_next = dequantMx4Tile256x256(b, rhs_ref, s_f32_scratch, k_next, n0 + 256, s_off_next);
                        b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = false });
                    }

                    b.matmulAccLhs(acc0, lhs_k, .{ .load_staged_rhs = reg_cur });
                    b.matmulAccLhs(acc1, lhs_k, .{ .load_staged_rhs = reg_cur });
                }

                const res0 = b.matmulPop(acc0);
                const res1 = b.matmulPop(acc1);
                b.vectorStoreAt(out_vmem, res0, &.{ b.constIndex(0), b.constIndex(n0) });
                b.vectorStoreAt(out_vmem, res1, &.{ b.constIndex(0), b.constIndex(n0 + 256) });
            }
            b.closeRegion(region);
        }
        return b.refLoad(out_vmem);
    }

    const num_col_128 = @divExact(n, 128);
    const acc_parts = b.arena.allocator().alloc(mtt.Value, @intCast(num_col_128)) catch @panic("gmm_ep mx4 parts OOM");
    const dnums = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{});
    var n0: i64 = 0;
    var out_idx: usize = 0;
    while (n0 < n) : (n0 += 128) {
        var acc0 = b.zeros(&.{ cfg.tile_m, 128 }, .f32);
        var k0: i64 = 0;
        while (k0 < cfg.size_k) : (k0 += 256) {
            const k_blk = @divExact(k0, 32);
            const s_off = @mod(k_blk, 32);
            if (s_off == 0) {
                const s_rows = @min(@as(i64, 32), scale_cols - k_blk);
                const s_i8 = loadTransposedBlock(b, scales_ref, k_blk, n0, s_rows, 128);
                b.vectorStoreAt(s_f32_scratch, b.bitCast(s_i8, .f8e8m0).to(.f32), &.{ b.constIndex(0), b.constIndex(n0) });
            }
            const lhs_k = b.vectorLoadShape(lhs_ref_2d, &.{ b.constIndex(0), b.constIndex(k0) }, &.{ cfg.tile_m, 256 });
            const rhs0 = dequantMx4Tile256x128(b, rhs_ref, s_f32_scratch, k0, n0, s_off);
            acc0 = b.matmulOpts(lhs_k, rhs0, acc0, .{ .dimension_numbers = dnums });
        }
        acc_parts[out_idx] = acc0;
        out_idx += 1;
    }
    return if (acc_parts.len == 1) acc_parts[0] else b.concatenate(acc_parts, 1);
}

/// Decode only the current MXU tile. All expert weights remain quantized in HBM.
fn scaledMatmul(b: *mtt.Builder, cfg: Cfg, lhs: mtt.Value, rhs_ref: pipeline.RefWindow, scales_ref: pipeline.RefWindow) mtt.Value {
    if (cfg.lhs_dtype == .f8e4m3fn and !cfg.packed_fp4) return channelMatmul(b, cfg, lhs, rhs_ref, scales_ref);
    const n = cfg.tile_n;
    var acc = b.zeros(&.{ cfg.tile_m, n }, .f32);
    const scale_rows = @divExact(n, cfg.block_n);
    const scale_cols = @divExact(cfg.size_k, cfg.block_k);
    const raw_scales = if (cfg.transposed_scales)
        loadColumns(b, scales_ref, 0, scale_cols, scale_rows)
    else
        loadColumns(b, scales_ref, 0, scale_rows, scale_cols);
    const compact_fp8 = cfg.packed_fp4 and cfg.lhs_dtype == .f8e4m3fn;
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
    var k0: i64 = 0;
    while (k0 < cfg.size_k) : (k0 += 256) {
        const k = @min(256, cfg.size_k - k0);
        const blocks = @divExact(k, cfg.block_k);
        const weights = if (cfg.packed_fp4) blk: {
            const bytes = @divExact(k, 2);
            const packed_bytes = if (cfg.transposed_weights)
                loadTransposedBlock(b, rhs_ref, @divExact(k0, 2), 0, bytes, n)
            else
                b.transpose(loadColumns(b, rhs_ref, @divExact(k0, 2), n, bytes), &.{ 1, 0 });
            const fp4 = b.bitCastShape(packed_bytes, &.{ k, n }, .f4e2m1);
            break :blk fp4.to(.bf16).to(work_dtype);
        } else b.transpose(loadColumns(b, rhs_ref, k0, n, k).to(.f32), &.{ 1, 0 });
        const scales = b.vectorExtractStridedSlice(scales_kn, &.{ @divExact(k0, cfg.block_k), 0 }, &.{ blocks, scale_rows }, &.{ 1, 1 });
        const broadcast = b.broadcastTo(b.shapeCast(scales, &.{ blocks, 1, scale_rows, 1 }), &.{ blocks, cfg.block_k, scale_rows, cfg.block_n });
        const rhs = b.mulf(weights, b.shapeCast(broadcast, &.{ k, n })).to(cfg.lhs_dtype);
        const x = b.vectorExtractStridedSlice(lhs, &.{ 0, k0 }, &.{ cfg.tile_m, k }, &.{ 1, 1 });
        acc = b.matmulOpts(x, rhs, acc, .{ .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}) });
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

    const lhs_shape = &.{ cdiv(cfg.tile_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.tile_k };
    const out_shape = &.{ cdiv(cfg.tile_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.tile_n };
    const rhs_tile_n = cfg.rhsTileN();

    b.traceStart(10, "matmul_first_last");
    const lhs_ref = winRef(b, refs[0], lhs_shape);
    const lhs_ref_2d = b.memRefReshape(lhs_ref, &.{ cfg.tile_m, cfg.tile_k });
    if (cfg.block_k != 0) {
        const acc = if (canUseFastMx4Bf16(cfg))
            scaledMatmulMx4Bf16(b, cfg, lhs_ref_2d, refs[1], refs[2])
        else
            scaledMatmul(b, cfg, b.refLoad(lhs_ref_2d), refs[1], refs[2]);
        // The caller aligns every expert's rows to a complete M tile.
        b.refStore(winRef(b, refs[3], out_shape), b.shapeCast(acc.to(cfg.out_dtype), out_shape));
        b.traceStop();
        return;
    }
    const lhs = b.refLoad(lhs_ref_2d);
    const rhs_slot = b.toIndex(refs[1].slot.?);
    var rhs = b.shapeCast(
        b.vectorLoadShape(refs[1].buf.?, &.{ rhs_slot, b.constIndex(0), b.constIndex(0) }, &.{ 1, cfg.tile_k, rhs_tile_n }),
        &.{ cfg.tile_k, rhs_tile_n },
    );
    const valid_k = @mod(cfg.size_k, cfg.tile_k);
    if (valid_k != 0) {
        const k_iota = b.iota(&.{ cfg.tile_k, rhs_tile_n }, .i32, &.{0});
        const valid = b.splat(@as(i32, @intCast(valid_k)), &.{ cfg.tile_k, rhs_tile_n }, .i32);
        rhs = b.select(b.cmpi(.slt, k_iota, valid), rhs, b.zeros(&.{ cfg.tile_k, rhs_tile_n }, cfg.rhs_dtype));
    }
    var acc = matmulByMxuColumns(b, cfg, lhs, rhs, rhs_tile_n);
    acc = applyFuseAct(b, cfg, acc);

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
        b.shapeCast(b.shapeCast(acc, out_shape).to(cfg.out_dtype), &.{ 1, cdiv(cfg.tile_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.tile_n }),
        &.{ out_slot, b.constIndex(0), b.constIndex(0), b.constIndex(0) },
    );

    const out_ref = winRef(b, refs[2], out_shape);
    if (cfg.tile_m == cfg.size_lhs_sublane) {
        const out_value = b.shapeCast(b.refLoad(out_ref), &.{ cfg.tile_m, cfg.tile_n });
        const partial_zero = b.zeros(&.{ cfg.tile_m, cfg.tile_n }, cfg.out_dtype);
        const partial_prev = b.select(
            b.cmpi(.eq, gm_id, b.constant(.i32, 0)),
            partial_zero,
            b.refLoad(scratches[0]),
        );
        const out_accum = b.addf(out_value, partial_prev);
        const out_ref_for_store = winRef(b, refs[2], out_shape);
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
        const out_ref_for_store = winRef(b, refs[2], out_shape);
        b.vectorStoreAt(
            out_ref_for_store,
            b.shapeCast(out_accum, &.{ 1, cfg.size_lhs_sublane, cfg.tile_n }),
            &.{ b.constIndex(0), b.constIndex(0), b.constIndex(0) },
        );
    }

    const last_row = floorDivPosI32(b, m_end_local, sublane);
    const m_end_mod = floorModI32(b, m_end_local, sublane);
    const partial_complete = b.cmpi(.eq, m_end_mod, b.constant(.i32, 0));
    const out_ref_for_partial = winRef(b, refs[2], out_shape);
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

fn runImpl(b: *mtt.Builder, cfg: Cfg, comptime scaled: bool) mtt.FinishError!void {
    const storage_factor: i64 = if (cfg.packed_fp4) 2 else 1;
    validateConfig(cfg);

    const rhs_shape: []const i64 = if (!scaled)
        &.{ cfg.size_group, cfg.size_k, cfg.size_n }
    else if (cfg.transposed_weights)
        &.{ cfg.size_group, @divExact(cfg.size_k, storage_factor), cfg.size_n }
    else
        &.{ cfg.size_group, cfg.size_n, @divExact(cfg.size_k, storage_factor) };
    const scale_shape: []const i64 = if (!scaled) &.{} else if (cfg.transposed_scales)
        &.{ cfg.size_group, @divExact(cfg.size_k, cfg.block_k), cdiv(cfg.size_n, cfg.block_n) }
    else
        &.{ cfg.size_group, cdiv(cfg.size_n, cfg.block_n), @divExact(cfg.size_k, cfg.block_k) };
    const a = if (scaled) try b.declareArgsOpts(.{
        .group_sizes = .{ .ref = .{ .shape = &.{cfg.size_lhs_group}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .group_offset = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.size_k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
        .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
        .scales = .{ .ref = .{ .shape = scale_shape, .dtype = cfg.scale_dtype, .memory_space = .hbm } },
        .out = .{ .ref = .{ .shape = &.{ cfg.size_m, cfg.alignedN() }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        .partial_out = .{ .ref = .{ .shape = &.{ cfg.size_lhs_sublane, cfg.tile_n }, .dtype = cfg.out_dtype, .role = .scratch } },
        .acc = .{ .ref = .{ .shape = &.{ cfg.tile_m, cfg.tile_n }, .dtype = cfg.acc_dtype, .role = .scratch } },
        .metadata_group_id = .{ .ref = .{ .shape = &.{cfg.maxNumGm()}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .metadata_m_offset = .{ .ref = .{ .shape = &.{cfg.maxNumGm() + 1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{},
        .scalar_prefetch = 2,
        .scratch_operands = 4,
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

    const num_k = b.constant(.i32, cdiv(cfg.size_k, cfg.tile_k));
    const num_n = b.constant(.i32, cdiv(cfg.alignedN(), cfg.tile_n));
    const num_gm = fillMetadata(b, cfg, a);

    const ctx = b.arena.allocator().create(PipeCtx) catch @panic("gmm_ep PipeCtx OOM");
    ctx.* = .{
        .cfg = cfg,
        .meta = .{ .group_id = a.metadata_group_id, .m_offset = a.metadata_m_offset },
        .num_gm = num_gm,
    };

    const lhs_spec = pipeline.PipeSpec{
        .full_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.size_k },
        .dtype = cfg.lhs_dtype,
        .source_reshape_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.size_k },
        .block_shape = &.{ .{ .bounded_slice = cdiv(cfg.tile_m, cfg.size_lhs_sublane) }, .{ .blocked = cfg.size_lhs_sublane }, .{ .blocked = cfg.tile_k } },
        .index_map = if (cdiv(cfg.alignedN(), cfg.tile_n) == 1 and cdiv(cfg.size_k, cfg.tile_k) == 1 and cfg.size_m > cfg.tile_m) lhsIndexMap1D else lhsIndexMap,
        .index_map_ctx = ctx,
        .bounded_slice_tiling = 1,
    };
    const rhs_spec = pipeline.PipeSpec{
        .full_shape = rhs_shape,
        .dtype = cfg.rhs_dtype,
        .block_shape = if (!scaled)
            &.{ .squeezed, .{ .blocked = cfg.tile_k }, .{ .blocked = cfg.rhsTileN() } }
        else if (cfg.transposed_weights)
            &.{ .squeezed, .{ .blocked = @divExact(cfg.size_k, storage_factor) }, .{ .blocked = cfg.tile_n } }
        else
            &.{ .squeezed, .{ .blocked = cfg.tile_n }, .{ .blocked = @divExact(cfg.size_k, storage_factor) } },
        .index_map = if (cdiv(cfg.alignedN(), cfg.tile_n) == 1 and cdiv(cfg.size_k, cfg.tile_k) == 1 and cfg.size_m > cfg.tile_m) rhsIndexMap1D else rhsIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 3,
    };
    const out_spec = pipeline.PipeSpec{
        .full_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.alignedN() },
        .dtype = cfg.out_dtype,
        .source_reshape_shape = &.{ @divExact(cfg.size_m, cfg.size_lhs_sublane), cfg.size_lhs_sublane, cfg.alignedN() },
        .block_shape = &.{ .{ .bounded_slice = cdiv(cfg.tile_m, cfg.size_lhs_sublane) }, .{ .blocked = cfg.size_lhs_sublane }, .{ .blocked = cfg.tile_n } },
        .index_map = if (cdiv(cfg.alignedN(), cfg.tile_n) == 1 and cdiv(cfg.size_k, cfg.tile_k) == 1 and cfg.size_m > cfg.tile_m) outIndexMap1D else outIndexMap,
        .index_map_ctx = ctx,
        .bounded_slice_tiling = 1,
    };
    const use_1d_pipeline = cdiv(cfg.alignedN(), cfg.tile_n) == 1 and cdiv(cfg.size_k, cfg.tile_k) == 1 and cfg.size_m > cfg.tile_m;
    if (scaled) {
        const scale_spec: pipeline.PipeSpec = .{
            .full_shape = scale_shape,
            .dtype = cfg.scale_dtype,
            .block_shape = if (cfg.transposed_scales)
                &.{ .squeezed, .{ .blocked = @divExact(cfg.size_k, cfg.block_k) }, .{ .blocked = @divExact(cfg.tile_n, cfg.block_n) } }
            else
                &.{ .squeezed, .{ .blocked = @divExact(cfg.tile_n, cfg.block_n) }, .{ .blocked = @divExact(cfg.size_k, cfg.block_k) } },
            .index_map = if (use_1d_pipeline) scaleIndexMap1D else scaleIndexMap,
            .index_map_ctx = ctx,
            .buffer_count = 3,
        };
        return pipeline.emitPipeline(b, &.{ a.lhs, a.rhs, a.scales, a.out }, &.{ a.partial_out, a.acc, a.metadata_group_id, a.metadata_m_offset }, .{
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
    return runImpl(b, cfg, false);
}

fn runScaled(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true);
}

pub const ScaledKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "scaled_gmm_ep",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "group_offset", "lhs", "rhs", "scales" },
    .outputs = &.{"out"},
    .run = runScaled,
});

pub const TpuKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "gmm_ep_kernel",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "group_sizes", "group_offset", "lhs", "rhs" },
    .outputs = &.{"out"},
    .run = run,
});

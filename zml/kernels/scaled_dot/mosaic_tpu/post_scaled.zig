//! Skeleton 2 (`PostScaledMxu`): Persistent dual-MXU accumulation with ZERO scale multiplies
//! inside the K-loop, applying scalar (`per_tensor`), column (`per_channel`), and/or row
//! (`lhs_scale`) multipliers once in FP32 right after `matmulPop`.
//!
//! Strictly input-driven (zero weight or activation requantization):
//! - BF16 / F32 / F16 `lhs` → `.bf16_cast_rhs` (A16W8, casts RHS FP8/INT8 to BF16).
//! - Pre-quantized FP8 `lhs` → `.native_fp8` (A8W8, native `f8e4m3fn x f8e4m3fn` on TPU7x+,
//!   falling back to `.bf16_cast_rhs` on older TPUs without native FP8 MXU).
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const stdx = @import("stdx");
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;
const plan = @import("plan.zig");
const quant = @import("quant/quant.zig");
const weight_dequant = @import("weight_dequant.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const KernelImpl = weight_dequant.KernelImpl;
const Vmem2D = quant.Vmem2D;

pub const MxuMode = enum {
    /// A16W8: BF16 MXU with cast-only RHS (`f8e4m3fn`/`f8e5m2`/`i8` -> `.bf16`).
    bf16_cast_rhs,
    /// A8W8: Native TPU7x+ `f8e4m3fn x f8e4m3fn` MXU (0 VPU ops on LHS and RHS!).
    native_fp8,
};

pub const RhsScaleKind = enum {
    /// Single FP32 scalar (folded `rhs_scale * lhs_scalar * post_scale`) via `.smem` `.scalar_prefetch`.
    scalar,
    /// Compact `[align8(n_pad / 128), 128] f32` per-channel column scale (windowed when `bn >= 1024`).
    per_channel,
};

pub const Cfg = struct {
    batch_size: i64 = 1,
    m: i64,
    n: i64,
    k: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    n_lane_mult: i64 = 2,
    lhs_dtype: mtt.DType = .bf16,
    rhs_dtype: mtt.DType = .f8e4m3fn,
    out_dtype: mtt.DType = .bf16,
    rhs_k_major: bool = false,
    mxu_mode: MxuMode = .bf16_cast_rhs,
    rhs_scale_kind: RhsScaleKind = .per_channel,
    has_lhs_row_scale: bool = false,
    batch_inner: bool = false,
    impl: KernelImpl = .dual_mxu,
    capability: Capability = .v7x,

    pub fn sublaneTile(self: Cfg, dt: mtt.DType) i64 {
        return @intCast(self.capability.sublaneTiling(mtt_kernel.toDataType(dt)));
    }

    pub fn mxuDtype(self: Cfg) mtt.DType {
        return switch (self.mxu_mode) {
            .bf16_cast_rhs => .bf16,
            .native_fp8 => self.rhs_dtype,
        };
    }

    pub fn lhsRowAlign(self: Cfg) i64 {
        return @max(
            self.sublaneTile(self.lhs_dtype),
            @max(self.sublaneTile(self.mxuDtype()), self.sublaneTile(self.out_dtype)),
        );
    }

    pub fn bmVec(self: Cfg) i64 {
        return std.mem.alignForwardAnyAlign(i64, self.bm, self.lhsRowAlign());
    }

    pub fn nBatch(self: Cfg) i64 {
        return @divExact(self.m, self.bm);
    }

    pub fn nOut(self: Cfg) i64 {
        return @divExact(self.n, self.bn);
    }

    pub fn nIn(self: Cfg) i64 {
        return @divExact(self.k, self.in_block_size);
    }

    pub fn stepsK(self: Cfg) i64 {
        return @divExact(self.in_block_size, 256);
    }

    pub fn computeTileN(self: Cfg) i64 {
        return 256 * self.n_lane_mult;
    }

    pub fn stepsN(self: Cfg) i64 {
        return @divFloor(self.bn, self.computeTileN());
    }

    pub fn hasTail256(self: Cfg) bool {
        return @mod(self.bn, self.computeTileN()) != 0;
    }

    pub fn saveAcc(self: Cfg) bool {
        return self.nIn() > 1;
    }

    /// Number of `[..., 128] f32` rows storing compact per-channel scales.
    pub fn channelScaleRows(self: Cfg) i64 {
        return std.mem.alignForward(i64, @divExact(self.n, 128), 8);
    }

    /// When `bn >= 1024`, `bn / 128 >= 8` is sublane-aligned so per-channel scales stream windowed by `n_tile`.
    pub fn channelScaleWindowed(self: Cfg) bool {
        return self.rhs_scale_kind == .per_channel and self.bn >= 1024 and @mod(@divExact(self.bn, 128), 8) == 0;
    }

    pub fn channelScaleWinRows(self: Cfg) i64 {
        return if (self.channelScaleWindowed()) @divExact(self.bn, 128) else self.channelScaleRows();
    }
};

fn validateConfig(cfg: Cfg) void {
    std.debug.assert(plan.supportsW8A16(cfg.capability));
    if (cfg.impl == .dual_mxu) std.debug.assert(plan.supportsDualMxu(cfg.capability, cfg.n_lane_mult));
    std.debug.assert(cfg.batch_size >= 1);
    std.debug.assert(cfg.m > 0 and cfg.n > 0 and cfg.k > 0);
    std.debug.assert(@mod(cfg.k, 256) == 0 and @mod(cfg.in_block_size, 256) == 0 and @mod(cfg.k, cfg.in_block_size) == 0);
    std.debug.assert(@mod(cfg.bn, 256) == 0 and @mod(cfg.n, cfg.bn) == 0);
    std.debug.assert(cfg.n_lane_mult >= 1 and cfg.n_lane_mult <= @min(@as(i64, cfg.capability.numMxus()), 2));
    if (!cfg.rhs_k_major) std.debug.assert(@mod(cfg.bn, cfg.computeTileN()) == 0);
    if (cfg.mxu_mode == .native_fp8) {
        std.debug.assert(cfg.lhs_dtype == .f8e4m3fn and cfg.rhs_dtype == .f8e4m3fn);
        std.debug.assert(cfg.capability.supportsMatmul(.f8e4m3fn, .f8e4m3fn));
    }
    if (cfg.batch_inner) std.debug.assert(cfg.batch_size > 1 and !cfg.has_lhs_row_scale);
    std.debug.assert(cfg.out_dtype == .bf16 or cfg.out_dtype == .f32);
    const sublanes: i64 = cfg.capability.numSublanes();
    const max_bm: i64 = if (cfg.impl == .dual_mxu) @as(i64, cfg.capability.numAccumulators().?) * sublanes else 1024;
    const rows = cfg.bmVec();
    std.debug.assert(cfg.bm >= 1 and rows >= sublanes and @mod(rows, sublanes) == 0 and rows <= max_bm);
    std.debug.assert(@mod(cfg.m, cfg.bm) == 0);
    if (cfg.bm < rows) {
        std.debug.assert(cfg.m == cfg.bm and cfg.lhs_dtype == .bf16 and cfg.mxu_mode == .bf16_cast_rhs and !cfg.has_lhs_row_scale);
    } else {
        std.debug.assert(@mod(cfg.bm, cfg.sublaneTile(cfg.lhs_dtype)) == 0);
        std.debug.assert(@mod(cfg.bm, cfg.sublaneTile(cfg.out_dtype)) == 0);
    }
}

// ============================================================================
// Comptime LHS / RHS Adapters & Post-MXU Epilogue
// ============================================================================

const LhsAdapter = struct {
    cfg: Cfg,
    lhs_ref: mtt.Value,
    rows: i64,

    pub fn load(self: LhsAdapter, b: *mtt.Builder, k_step: usize) mtt.Value {
        const k_off: i64 = @intCast(k_step * 256);
        if (self.cfg.mxu_mode == .native_fp8) {
            return quant.lhs.loadLhsTileFp8(b, self.lhs_ref, k_off, self.rows);
        }
        return quant.lhs.loadLhsTileBf16(b, .{
            .lhs_ref = self.lhs_ref,
            .lhs_dtype = self.cfg.lhs_dtype,
            .orig_bm = self.cfg.bm,
            .rows = self.rows,
            .valid_k = self.cfg.in_block_size,
            .capability = self.cfg.capability,
        }, k_step, k_off);
    }
};

const RhsAdapter = struct {
    cfg: Cfg,
    rhs_v: Vmem2D,

    pub fn resetForNStep(_: *RhsAdapter, _: usize) void {}

    pub fn load(self: *RhsAdapter, b: *mtt.Builder, n_off_local: i64, _: usize, k_step: usize) mtt.Value {
        return quant.loaders.CastOnly.loadTile256x256(
            b,
            self.rhs_v,
            @intCast(k_step * 256),
            n_off_local,
            self.cfg.rhs_k_major,
            self.cfg.rhs_dtype,
            self.cfg.mxuDtype(),
        );
    }
};

const EpilogueScaler = struct {
    cfg: Cfg,
    scalar_f32: ?mtt.Value = null,
    ch_vmem: ?mtt.Value = null,
    lhs_row_256: ?mtt.Value = null,
    n_tile_idx: mtt.Value,
    cached_blk_row: i64 = -1,
    cached_vec: ?mtt.Value = null,

    fn apply(self: *EpilogueScaler, b: *mtt.Builder, acc: mtt.Value, n_off_local: i64, rows: i64) mtt.Value {
        var res = acc;
        if (self.lhs_row_256) |lr| {
            res = b.mulf(res, lr);
        }
        switch (self.cfg.rhs_scale_kind) {
            .scalar => {
                res = b.mulf(res, b.splat(self.scalar_f32.?, &.{ rows, 256 }, .f32));
            },
            .per_channel => {
                const ch_v = self.ch_vmem.?;
                const col_s: mtt.Value = if (self.cfg.channelScaleWindowed() or self.cfg.nOut() == 1)
                    quant.scale.loadChannelScale256(b, ch_v, n_off_local, rows, &self.cached_blk_row, &self.cached_vec)
                else blk: {
                    const row0_local = @divExact(n_off_local, 128);
                    const rows_per_bn = @divExact(self.cfg.bn, 128);
                    const row0 = b.addi(b.muli(self.n_tile_idx, b.constant(.i32, rows_per_bn)), b.constant(.i32, row0_local));
                    const c8 = b.constant(.i32, 8);
                    const blk_row = b.assumeMultiple(b.muli(b.divui(row0, c8), c8), 8);
                    const sub = b.remui(row0, c8);
                    const s_slice = b.memRefSlice(ch_v, &.{ blk_row, b.constant(.i32, 0) }, &.{ 8, 128 }, &.{});
                    const v8 = b.vectorLoadShape(s_slice, &.{ b.constIndex(0), b.constIndex(0) }, &.{ 8, 128 });
                    const rmask0 = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(sub, &.{ 8, 128 }));
                    const rmask1 = b.cmpi(.eq, b.iota(&.{ 8, 128 }, .i32, &.{0}), b.broadcastTo(b.addi(sub, b.constant(.i32, 1)), &.{ 8, 128 }));
                    const lo = b.shapeCast(b.multiReduction(.add, b.select(rmask0, v8, b.zeros(&.{ 8, 128 }, .f32)), b.zeros(&.{128}, .f32), &.{0}), &.{ 1, 128 });
                    const hi = b.shapeCast(b.multiReduction(.add, b.select(rmask1, v8, b.zeros(&.{ 8, 128 }, .f32)), b.zeros(&.{128}, .f32), &.{0}), &.{ 1, 128 });
                    break :blk b.broadcastTo(b.concatenate(&.{ lo, hi }, 1), &.{ rows, 256 });
                };
                res = b.mulf(res, col_s);
            },
        }
        return res;
    }

    fn applyTile(self: *EpilogueScaler, b: *mtt.Builder, tile: mtt.Value, n_off_local: i64, rows: i64, mult: i64) mtt.Value {
        if (mult == 1) return self.apply(b, tile, n_off_local, rows);
        const t0 = b.vectorExtractStridedSlice(tile, &.{ 0, 0 }, &.{ rows, 256 }, &.{ 1, 1 });
        const t1 = b.vectorExtractStridedSlice(tile, &.{ 0, 256 }, &.{ rows, 256 }, &.{ 1, 1 });
        return b.concatenate(&.{ self.apply(b, t0, n_off_local, rows), self.apply(b, t1, n_off_local + 256, rows) }, 1);
    }
};

fn computeTileFullK(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_adapter: LhsAdapter,
    rhs_adapter: *RhsAdapter,
    n_off_local: i64,
    rows: i64,
    tile_n_mult: i64,
) mtt.Value {
    const steps_k: usize = @intCast(cfg.stepsK());
    const compute_tile_n = 256 * tile_n_mult;
    const transpose_rhs = !cfg.rhs_k_major;

    if (cfg.impl == .tpu_matmul) {
        const dnums = if (cfg.rhs_k_major)
            b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 0 }, &.{}, &.{})
        else
            b.dotDimensionNumbers(&.{1}, &.{1}, &.{0}, &.{0}, &.{ 0, 0, 1, 0 }, &.{}, &.{});
        var acc = b.zeros(&.{ rows, compute_tile_n }, .f32);
        for (0..steps_k) |k_step| {
            const lhs_k = lhs_adapter.load(b, k_step);
            const rhs_k: mtt.Value = if (tile_n_mult == 1)
                rhs_adapter.load(b, n_off_local, 0, k_step)
            else blk: {
                const r0 = rhs_adapter.load(b, n_off_local, 0, k_step);
                const r1 = rhs_adapter.load(b, n_off_local + 256, 1, k_step);
                break :blk b.concatenate(&.{ r0, r1 }, if (cfg.rhs_k_major) 1 else 0);
            };
            acc = b.matmulOpts(lhs_k, rhs_k, acc, .{ .dimension_numbers = dnums });
        }
        return acc;
    }

    const out_vmem = b.memRefAlloca(&.{ rows, compute_tile_n }, .f32, .vmem);
    const PassRhs = struct {
        adapter: *RhsAdapter,
        n_off: i64,
        pub fn load(self: *@This(), builder: *mtt.Builder, lane: usize, k_step: usize) mtt.Value {
            return self.adapter.load(builder, self.n_off + @as(i64, @intCast(lane)) * 256, lane, k_step);
        }
    };
    const StoreVmem = struct {
        dst: mtt.Value,
        pub fn apply(self: @This(), builder: *mtt.Builder, res0: mtt.Value, res1: ?mtt.Value) void {
            if (res1) |r1| {
                builder.refStore(self.dst, builder.concatenate(&.{ res0, r1 }, 1));
            } else {
                builder.refStore(self.dst, res0);
            }
        }
    };
    var pass_rhs: PassRhs = .{ .adapter = rhs_adapter, .n_off = n_off_local };
    quant.mxu.stagedDualMxuPass(b, steps_k, rows, tile_n_mult, transpose_rhs, lhs_adapter, &pass_rhs, StoreVmem{ .dst = out_vmem });
    return b.refLoad(out_vmem);
}

// ============================================================================
// Pipeline Kernel
// ============================================================================

const PipeCtx = struct {
    cfg: Cfg,
    acc_scratch: ?mtt.Value,
    lhs_pad_scratch: ?mtt.Value = null,
};

const GridCoords = struct {
    batch: ?mtt.Value,
    m: mtt.Value,
    n: mtt.Value,
    k: mtt.Value,
};

fn decodeGrid(b: *mtt.Builder, cfg: Cfg, indices: []const mtt.Value) GridCoords {
    const c0 = b.constant(.i32, 0);
    var pos: usize = 0;
    const batch: ?mtt.Value = if (cfg.batch_size > 1) blk: {
        const v = indices[pos];
        pos += 1;
        break :blk v;
    } else null;
    const m: mtt.Value = if (cfg.nBatch() > 1) blk: {
        const v = indices[pos];
        pos += 1;
        break :blk v;
    } else c0;
    const n: mtt.Value = indices[pos];
    pos += 1;
    const k: mtt.Value = if (cfg.nIn() > 1) indices[pos] else c0;
    return .{ .batch = batch, .m = m, .n = n, .k = k };
}

fn makeIndex(b: *mtt.Builder, coords: []const pipeline.BlockIndex) []const pipeline.BlockIndex {
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, coords.len) catch @panic("post_scaled index OOM");
    @memcpy(out, coords);
    return out;
}

fn lhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        if (ctx.cfg.batch_inner) {
            const k_col = b.addi(b.muli(b_idx, b.constant(.i32, ctx.cfg.nIn())), g.k);
            return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = k_col } });
        }
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.k } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.k } });
}

fn rhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (ctx.cfg.rhs_k_major) {
        if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.n } });
        return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.n } });
    }
    if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.n }, .{ .scalar = g.k } });
    return makeIndex(b, &.{ .{ .scalar = g.n }, .{ .scalar = g.k } });
}

fn rhsChannelScaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    const c0 = b.constant(.i32, 0);
    const n_idx = if (ctx.cfg.channelScaleWindowed()) g.n else c0;
    if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = n_idx }, .{ .scalar = c0 } });
    return makeIndex(b, &.{ .{ .scalar = n_idx }, .{ .scalar = c0 } });
}

fn lhsRowScaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    const c0 = b.constant(.i32, 0);
    if (g.batch) |b_idx| return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = c0 } });
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = c0 } });
}

fn outIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        if (ctx.cfg.batch_inner) {
            const n_col = b.addi(b.muli(b_idx, b.constant(.i32, ctx.cfg.nOut())), g.n);
            return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = n_col } });
        }
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.n } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.n } });
}

fn pipelinePrologue(
    b: *mtt.Builder,
    trivial_refs: []const pipeline.RefWindow,
    _: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    if (ctx.lhs_pad_scratch) |pad_buf| {
        const lhs_raw = trivial_refs[0].buf.?;
        const rows = cfg.bmVec();
        const c0 = b.constIndex(0);
        const k_steps: usize = @intCast(cfg.stepsK());
        const pad_zeros = b.zeros(&.{ rows - cfg.bm, 256 }, .bf16);
        for (0..k_steps) |k_step| {
            const k_off = b.constIndex(@as(i64, @intCast(k_step)) * 256);
            const x_valid = b.vectorLoadShape(lhs_raw, &.{ c0, k_off }, &.{ cfg.bm, 256 });
            const x_padded = b.concatenate(&.{ x_valid, pad_zeros }, 0);
            b.vectorStoreAt(pad_buf, x_padded, &.{ c0, k_off });
        }
    }
}

fn pipelineBody(
    comptime rhs_scale_kind: RhsScaleKind,
    comptime has_lhs_row_scale: bool,
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    smem_refs: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);
    const c0 = b.constIndex(0);

    const lhs_ref = refs[0].view(b, &.{ cfg.bm, cfg.in_block_size });
    const rhs_ref = refs[1].view(b, if (cfg.rhs_k_major) &.{ cfg.in_block_size, cfg.bn } else &.{ cfg.bn, cfg.in_block_size });
    var ref_idx: usize = 2;
    const ch_vmem: ?mtt.Value = if (rhs_scale_kind == .per_channel) blk: {
        const v = refs[ref_idx].view(b, &.{ cfg.channelScaleWinRows(), 128 });
        ref_idx += 1;
        break :blk v;
    } else null;
    const lhs_row_ref: ?mtt.Value = if (has_lhs_row_scale) blk: {
        const v = refs[ref_idx].view(b, &.{ cfg.bm, 128 });
        ref_idx += 1;
        break :blk v;
    } else null;
    const out_ref = refs[ref_idx].view(b, &.{ cfg.bm, cfg.bn });

    const rows = cfg.bmVec();
    const unpadded_m = cfg.bm < rows;
    var compute_cfg = cfg;
    const eff_lhs_ref: mtt.Value = if (ctx.lhs_pad_scratch) |pad_buf| blk: {
        compute_cfg.bm = rows;
        break :blk pad_buf;
    } else lhs_ref;

    const lhs_row_256: ?mtt.Value = if (lhs_row_ref) |lr_ref| blk: {
        const lr_128 = b.vectorLoadShape(lr_ref, &.{ c0, c0 }, &.{ rows, 128 });
        break :blk b.concatenate(&.{ lr_128, lr_128 }, 1);
    } else null;

    var scaler: EpilogueScaler = .{
        .cfg = cfg,
        .scalar_f32 = if (rhs_scale_kind == .scalar) b.arithBitcast(b.scalarLoad(smem_refs[0], &.{c0}), .f32) else null,
        .ch_vmem = ch_vmem,
        .lhs_row_256 = lhs_row_256,
        .n_tile_idx = g.n,
    };

    const lhs_adapter: LhsAdapter = .{ .cfg = compute_cfg, .lhs_ref = eff_lhs_ref, .rows = rows };
    var rhs_adapter: RhsAdapter = .{ .cfg = compute_cfg, .rhs_v = Vmem2D.fromRef(rhs_ref) };

    const steps_n: usize = @intCast(cfg.stepsN());
    const has_tail = cfg.hasTail256();
    const total_steps: usize = steps_n + @intFromBool(has_tail);
    const compute_tile_n = cfg.computeTileN();
    const is_first_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, 0)) else undefined;
    const is_last_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, cfg.nIn() - 1)) else undefined;

    const max_acc_slots: i64 = if (cfg.capability.numAccumulators()) |acc| @intCast(acc) else 0;
    const acc_slots_per_step: i64 = @divExact(rows, cfg.capability.numSublanes());
    if (cfg.impl == .dual_mxu and !cfg.saveAcc() and @as(i64, @intCast(total_steps)) * acc_slots_per_step <= max_acc_slots) {
        b.traceStart(10, "post_scaled_dot");
        const DirectEpilogue = struct {
            out_ref: mtt.Value,
            scaler: *EpilogueScaler,
            orig_bm: i64,
            rows: i64,
            out_dtype: mtt.DType,
            unpadded_m: bool,

            pub fn store(self: @This(), builder: *mtt.Builder, n_off: i64, mult: i64, res0: mtt.Value, res1: ?mtt.Value) void {
                const c0_idx = builder.constIndex(0);
                const r0 = self.scaler.apply(builder, res0, n_off, self.rows);
                if (self.unpadded_m) {
                    const s0 = builder.vectorExtractStridedSlice(r0, &.{ 0, 0 }, &.{ self.orig_bm, 256 }, &.{ 1, 1 });
                    builder.vectorStoreAt(self.out_ref, s0.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off) });
                    if (mult == 2) {
                        const r1 = self.scaler.apply(builder, res1.?, n_off + 256, self.rows);
                        const s1 = builder.vectorExtractStridedSlice(r1, &.{ 0, 0 }, &.{ self.orig_bm, 256 }, &.{ 1, 1 });
                        builder.vectorStoreAt(self.out_ref, s1.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off + 256) });
                    }
                } else {
                    builder.vectorStoreAt(self.out_ref, r0.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off) });
                    if (mult == 2) {
                        const r1 = self.scaler.apply(builder, res1.?, n_off + 256, self.rows);
                        builder.vectorStoreAt(self.out_ref, r1.to(self.out_dtype), &.{ c0_idx, builder.constIndex(n_off + 256) });
                    }
                }
            }
        };
        quant.mxu.stagedDirectAllN(
            b,
            @intCast(compute_cfg.stepsK()),
            steps_n,
            has_tail,
            compute_cfg.n_lane_mult,
            rows,
            !compute_cfg.rhs_k_major,
            lhs_adapter,
            &rhs_adapter,
            DirectEpilogue{
                .out_ref = out_ref,
                .scaler = &scaler,
                .orig_bm = cfg.bm,
                .rows = rows,
                .out_dtype = cfg.out_dtype,
                .unpadded_m = unpadded_m,
            },
        );
        b.traceStop();
        return;
    }

    var acc_unpadded: ?[]mtt.Value = if (unpadded_m)
        b.arena.allocator().alloc(mtt.Value, total_steps) catch @panic("post_scaled acc_unpadded OOM")
    else
        null;

    for (0..total_steps) |j| {
        const is_tail = has_tail and j == steps_n;
        const tile_mult: i64 = if (is_tail) 1 else cfg.n_lane_mult;
        const tile_n = 256 * tile_mult;
        const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
        const n_off_idx = b.constIndex(n_off);

        b.traceStart(10, "post_scaled_dot");
        const acc_j = computeTileFullK(b, compute_cfg, lhs_adapter, &rhs_adapter, n_off, rows, tile_mult);
        b.traceStop();

        if (cfg.saveAcc()) {
            var if_first = b.openIfElse(is_first_k, .{b.vectorTy(&.{ rows, tile_n }, .f32)});
            {
                if_first.yieldThen(.{acc_j});
            }
            {
                const prev = b.vectorLoadShape(ctx.acc_scratch.?, &.{ c0, n_off_idx }, &.{ rows, tile_n });
                if_first.yieldElse(.{b.addf(acc_j, prev)});
            }
            const total_j = if_first.results[0];

            if (unpadded_m) {
                var if_not_last = b.openIf(b.cmpi(.ne, g.k, b.constant(.i32, cfg.nIn() - 1)));
                {
                    b.vectorStoreAt(ctx.acc_scratch.?, total_j, &.{ c0, n_off_idx });
                    if_not_last.close();
                }
                acc_unpadded.?[j] = total_j;
            } else {
                var if_last = b.openIfElse(is_last_k, .{});
                {
                    const scaled = scaler.applyTile(b, total_j, n_off, rows, tile_mult);
                    b.vectorStoreAt(out_ref, scaled.to(cfg.out_dtype), &.{ c0, n_off_idx });
                    if_last.elseBranch();
                }
                {
                    b.vectorStoreAt(ctx.acc_scratch.?, total_j, &.{ c0, n_off_idx });
                    if_last.close();
                }
            }
        } else if (unpadded_m) {
            acc_unpadded.?[j] = scaler.applyTile(b, acc_j, n_off, rows, tile_mult);
        } else {
            const scaled = scaler.applyTile(b, acc_j, n_off, rows, tile_mult);
            b.vectorStoreAt(out_ref, scaled.to(cfg.out_dtype), &.{ c0, n_off_idx });
        }
    }

    if (acc_unpadded) |acc_n| {
        const emitUnpadded = struct {
            fn emit(builder: *mtt.Builder, c: Cfg, out_r: mtt.Value, sc: *EpilogueScaler, tiles: []const mtt.Value, apply_sc: bool, r: i64) void {
                var scaled_tiles = builder.arena.allocator().alloc(mtt.Value, tiles.len) catch @panic("post_scaled OOM");
                const ctn = c.computeTileN();
                const sn: usize = @intCast(c.stepsN());
                const ht = c.hasTail256();
                for (tiles, 0..) |t, j| {
                    const mult: i64 = if (ht and j == sn) 1 else c.n_lane_mult;
                    const n_base: i64 = @as(i64, @intCast(j)) * ctn;
                    scaled_tiles[j] = if (apply_sc) sc.applyTile(builder, t, n_base, r, mult) else t;
                }
                const acc_full = if (scaled_tiles.len == 1) scaled_tiles[0] else builder.concatenate(scaled_tiles, 1);
                const acc_out = builder.vectorExtractStridedSlice(acc_full, &.{ 0, 0 }, &.{ c.bm, c.bn }, &.{ 1, 1 });
                builder.refStore(out_r, acc_out.to(c.out_dtype));
            }
        }.emit;
        if (cfg.saveAcc()) {
            var if_last = b.openIf(is_last_k);
            {
                emitUnpadded(b, cfg, out_ref, &scaler, acc_n, true, rows);
                if_last.close();
            }
        } else {
            emitUnpadded(b, cfg, out_ref, &scaler, acc_n, false, rows);
        }
    }
}

fn makeBody(comptime rhs_scale_kind: RhsScaleKind, comptime has_lhs_row_scale: bool) pipeline.BodyFn {
    return struct {
        fn call(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, smem_refs: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
            return pipelineBody(rhs_scale_kind, has_lhs_row_scale, b, indices, refs, smem_refs, ctx_opaque);
        }
    }.call;
}

fn runImpl(comptime rhs_scale_kind: RhsScaleKind, comptime has_lhs_row_scale: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateConfig(cfg);
    std.debug.assert(cfg.rhs_scale_kind == rhs_scale_kind);
    std.debug.assert(cfg.has_lhs_row_scale == has_lhs_row_scale);

    const a_arena = b.arena.allocator();
    const has_batch = cfg.batch_size > 1;

    const lhs_shape: []const i64 = if (cfg.batch_inner)
        &.{ cfg.m, cfg.batch_size * cfg.k }
    else if (has_batch)
        &.{ cfg.batch_size, cfg.m, cfg.k }
    else
        &.{ cfg.m, cfg.k };
    const rhs_shape: []const i64 = if (cfg.rhs_k_major)
        (if (has_batch) &.{ cfg.batch_size, cfg.k, cfg.n } else &.{ cfg.k, cfg.n })
    else
        (if (has_batch) &.{ cfg.batch_size, cfg.n, cfg.k } else &.{ cfg.n, cfg.k });
    const out_shape: []const i64 = if (cfg.batch_inner)
        &.{ cfg.m, cfg.batch_size * cfg.n }
    else if (has_batch)
        &.{ cfg.batch_size, cfg.m, cfg.n }
    else
        &.{ cfg.m, cfg.n };

    const ch_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.channelScaleRows(), 128 } else &.{ cfg.channelScaleRows(), 128 };
    const ch_block_dims: ?[]const pipeline.BlockDim = if (cfg.channelScaleWindowed())
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.channelScaleWinRows() }, .{ .blocked = 128 } } else &.{ .{ .blocked = cfg.channelScaleWinRows() }, .{ .blocked = 128 } })
    else if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.channelScaleRows() }, .{ .blocked = 128 } }
    else
        null;

    const lr_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.m, 128 } else &.{ cfg.m, 128 };
    const lr_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = 128 } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = 128 } };

    const lhs_block_dims: []const pipeline.BlockDim = if (has_batch and !cfg.batch_inner)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } };
    const rhs_block_dims: []const pipeline.BlockDim = if (cfg.rhs_k_major)
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.in_block_size }, .{ .blocked = cfg.bn } } else &.{ .{ .blocked = cfg.in_block_size }, .{ .blocked = cfg.bn } })
    else
        (if (has_batch) &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } } else &.{ .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } });
    const out_block_dims: []const pipeline.BlockDim = if (has_batch and !cfg.batch_inner)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } };

    const DeclaredArgs = struct {
        scalar_scale: ?mtt.Value = null,
        lhs: mtt.Value,
        rhs: mtt.Value,
        lhs_scale: ?mtt.Value = null,
        rhs_scale: ?mtt.Value = null,
        out: mtt.Value,
    };
    const dargs: DeclaredArgs = switch (rhs_scale_kind) {
        .scalar => if (has_lhs_row_scale) blk: {
            const a = try b.declareArgsOpts(.{
                .scalar_scale = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
                .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
                .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
                .lhs_scale = .{ .ref = .{ .shape = lr_shape, .dtype = .f32, .memory_space = .hbm } },
                .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            }, &.{}, .{ .dimension_semantics = &.{}, .scalar_prefetch = 1 });
            break :blk .{ .scalar_scale = a.scalar_scale, .lhs = a.lhs, .rhs = a.rhs, .lhs_scale = a.lhs_scale, .out = a.out };
        } else blk: {
            const a = try b.declareArgsOpts(.{
                .scalar_scale = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
                .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
                .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
                .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            }, &.{}, .{ .dimension_semantics = &.{}, .scalar_prefetch = 1 });
            break :blk .{ .scalar_scale = a.scalar_scale, .lhs = a.lhs, .rhs = a.rhs, .out = a.out };
        },
        .per_channel => if (has_lhs_row_scale) blk: {
            const a = try b.declareArgsOpts(.{
                .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
                .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
                .lhs_scale = .{ .ref = .{ .shape = lr_shape, .dtype = .f32, .memory_space = .hbm } },
                .rhs_scale = .{ .ref = .{ .shape = ch_shape, .dtype = .f32, .memory_space = .hbm } },
                .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            }, &.{}, .{ .dimension_semantics = &.{} });
            break :blk .{ .lhs = a.lhs, .rhs = a.rhs, .lhs_scale = a.lhs_scale, .rhs_scale = a.rhs_scale, .out = a.out };
        } else blk: {
            const a = try b.declareArgsOpts(.{
                .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
                .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
                .rhs_scale = .{ .ref = .{ .shape = ch_shape, .dtype = .f32, .memory_space = .hbm } },
                .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            }, &.{}, .{ .dimension_semantics = &.{} });
            break :blk .{ .lhs = a.lhs, .rhs = a.rhs, .rhs_scale = a.rhs_scale, .out = a.out };
        },
    };

    const acc_scratch: ?mtt.Value = if (cfg.saveAcc()) b.memRefAlloca(&.{ cfg.bmVec(), cfg.bn }, .f32, .vmem) else null;
    const lhs_pad_scratch: ?mtt.Value = if (!has_batch and cfg.nBatch() == 1 and cfg.nIn() == 1 and cfg.bm < cfg.bmVec())
        b.memRefAlloca(&.{ cfg.bmVec(), cfg.in_block_size }, .bf16, .vmem)
    else
        null;

    const ctx = a_arena.create(PipeCtx) catch @panic("post_scaled PipeCtx OOM");
    ctx.* = .{ .cfg = cfg, .acc_scratch = acc_scratch, .lhs_pad_scratch = lhs_pad_scratch };

    var grid: stdx.BoundedArray(mtt.Value, 4) = .empty;
    if (has_batch) grid.appendAssumeCapacity(b.constant(.i32, cfg.batch_size));
    if (cfg.nBatch() > 1) grid.appendAssumeCapacity(b.constant(.i32, cfg.nBatch()));
    grid.appendAssumeCapacity(b.constant(.i32, cfg.nOut()));
    if (cfg.nIn() > 1) grid.appendAssumeCapacity(b.constant(.i32, cfg.nIn()));

    const lhs_spec = pipeline.PipeSpec{
        .full_shape = lhs_shape,
        .dtype = cfg.lhs_dtype,
        .block_shape = lhs_block_dims,
        .index_map = lhsIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = if (has_batch or cfg.nBatch() > 1 or cfg.nIn() > 1) 2 else null,
    };
    const rhs_spec = pipeline.PipeSpec{
        .full_shape = rhs_shape,
        .dtype = cfg.rhs_dtype,
        .block_shape = rhs_block_dims,
        .index_map = rhsIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 3,
    };
    const out_spec = pipeline.PipeSpec{
        .full_shape = out_shape,
        .dtype = cfg.out_dtype,
        .block_shape = out_block_dims,
        .index_map = outIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 2,
    };
    const ch_spec = pipeline.PipeSpec{
        .full_shape = ch_shape,
        .dtype = .f32,
        .block_shape = ch_block_dims,
        .index_map = if (ch_block_dims != null) rhsChannelScaleIndexMap else null,
        .index_map_ctx = ctx,
        .buffer_count = if (ch_block_dims != null) 2 else 1,
    };
    const lr_spec = pipeline.PipeSpec{
        .full_shape = lr_shape,
        .dtype = .f32,
        .block_shape = lr_block_dims,
        .index_map = lhsRowScaleIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = if (has_batch or cfg.nBatch() > 1) 2 else null,
    };

    const body_fn = makeBody(rhs_scale_kind, has_lhs_row_scale);
    const prologue_fn: ?pipeline.PrologueFn = if (lhs_pad_scratch != null) pipelinePrologue else null;

    switch (rhs_scale_kind) {
        .scalar => if (has_lhs_row_scale) {
            try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.lhs_scale.?, dargs.out }, &.{dargs.scalar_scale.?}, .{
                .body = body_fn,
                .body_ctx = ctx,
                .prologue = prologue_fn,
                .grid = grid.constSlice(),
                .in_specs = &.{ lhs_spec, rhs_spec, lr_spec },
                .out_specs = &.{out_spec},
            });
        } else {
            try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.out }, &.{dargs.scalar_scale.?}, .{
                .body = body_fn,
                .body_ctx = ctx,
                .prologue = prologue_fn,
                .grid = grid.constSlice(),
                .in_specs = &.{ lhs_spec, rhs_spec },
                .out_specs = &.{out_spec},
            });
        },
        .per_channel => if (has_lhs_row_scale) {
            try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.rhs_scale.?, dargs.lhs_scale.?, dargs.out }, &.{}, .{
                .body = body_fn,
                .body_ctx = ctx,
                .prologue = prologue_fn,
                .grid = grid.constSlice(),
                .in_specs = &.{ lhs_spec, rhs_spec, ch_spec, lr_spec },
                .out_specs = &.{out_spec},
            });
        } else {
            try pipeline.emitPipeline(b, &.{ dargs.lhs, dargs.rhs, dargs.rhs_scale.?, dargs.out }, &.{}, .{
                .body = body_fn,
                .body_ctx = ctx,
                .prologue = prologue_fn,
                .grid = grid.constSlice(),
                .in_specs = &.{ lhs_spec, rhs_spec, ch_spec },
                .out_specs = &.{out_spec},
            });
        },
    }
}

pub fn runScalar(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(.scalar, false, b, cfg);
}

pub fn runScalarLhsRow(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(.scalar, true, b, cfg);
}

pub fn runChannel(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(.per_channel, false, b, cfg);
}

pub fn runChannelLhsRow(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(.per_channel, true, b, cfg);
}

pub const ScalarKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "post_scaled_scalar",
    .inputs = &.{ "scalar_scale", "lhs", "rhs" },
    .outputs = &.{"out"},
    .run = runScalar,
});

pub const ScalarLhsRowKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "post_scaled_scalar_lhs_row",
    .inputs = &.{ "scalar_scale", "lhs", "rhs", "lhs_scale" },
    .outputs = &.{"out"},
    .run = runScalarLhsRow,
});

pub const ChannelKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "post_scaled_channel",
    .inputs = &.{ "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runChannel,
});

pub const ChannelLhsRowKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "post_scaled_channel_lhs_row",
    .inputs = &.{ "lhs", "rhs", "lhs_scale", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runChannelLhsRow,
});

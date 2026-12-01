const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const pipeline = mtt.pipeline;
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;

pub const LhsScaleMode = enum {
    online,
    per_block,
    per_row,
    per_tensor,
};

pub const KernelImpl = enum {
    tpu_matmul,
    dual_mxu,
};

pub fn alignUp(x: i64, alignment: i64) i64 {
    return @divFloor(x + alignment - 1, alignment) * alignment;
}

pub const Cfg = struct {
    batch_size: i64 = 1,
    m: i64,
    n: i64,
    k: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    bk: i64,
    n_lane_mult: i64 = 2,
    lhs_dtype: mtt.DType = .bf16,
    rhs_dtype: mtt.DType = .f8e4m3fn,
    out_dtype: mtt.DType = .bf16,
    lhs_scale_mode: LhsScaleMode = .online,
    impl: KernelImpl = .tpu_matmul,
    vmem_limit_bytes: i64 = 48 * 1024 * 1024,

    pub fn onlineQuant(self: Cfg) bool {
        return self.lhs_scale_mode == .online;
    }

    pub fn qDType(self: Cfg) mtt.DType {
        if (self.onlineQuant()) {
            return if (self.rhs_dtype == .f8e5m2) .f8e5m2 else .f8e4m3fn;
        }
        return self.lhs_dtype;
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
        return @divExact(self.in_block_size, self.bk);
    }

    pub fn kBlocks(self: Cfg) i64 {
        return @divExact(self.k, self.bk);
    }

    pub fn computeTileN(self: Cfg) i64 {
        return 256 * self.n_lane_mult;
    }

    pub fn stepsN(self: Cfg) i64 {
        return @divExact(self.bn, self.computeTileN());
    }

    pub fn lhsScaleK128(self: Cfg) i64 {
        return alignUp(self.stepsK(), 128);
    }

    pub fn saveXQ(self: Cfg) bool {
        return self.onlineQuant() and self.nIn() == 1 and self.nOut() > 1;
    }

    pub fn saveAcc(self: Cfg) bool {
        return self.nIn() > 1;
    }

    pub fn cacheLocalLhsQ(self: Cfg) bool {
        return self.onlineQuant() and (self.saveXQ() or self.stepsN() > 1);
    }
};

pub fn validateConfig(cfg: Cfg) void {
    std.debug.assert(cfg.batch_size >= 1);
    std.debug.assert(cfg.m > 0 and @mod(cfg.m, cfg.bm) == 0);
    std.debug.assert(cfg.n > 0 and @mod(cfg.n, cfg.bn) == 0);
    std.debug.assert(cfg.k > 0 and @mod(cfg.k, cfg.in_block_size) == 0);
    std.debug.assert(cfg.bm >= 8 and @mod(cfg.bm, 8) == 0);
    std.debug.assert(cfg.bk >= 256 and @mod(cfg.bk, 256) == 0);
    std.debug.assert(@mod(cfg.in_block_size, cfg.bk) == 0);
    std.debug.assert(cfg.n_lane_mult == 1 or cfg.n_lane_mult == 2);
    std.debug.assert(@mod(cfg.bn, cfg.computeTileN()) == 0);
    std.debug.assert(cfg.out_dtype == .bf16 or cfg.out_dtype == .f32);
    if (cfg.impl == .dual_mxu) {
        std.debug.assert(cfg.n_lane_mult == 2);
        std.debug.assert(cfg.bm <= 1024);
    }
}

/// Fused in-VMEM activation quantization: `[rows, cols]` (`f32` or `bf16`) ->
/// `q: [rows, cols] f8e4m3fn|f8e5m2` and `scale: [rows, 1] f32`.
/// Guards against zero rows, subnormals (`1/s = inf`), `+inf`, and `NaN` so `0 * inf = NaN` never occurs.
pub fn quantizeBlockF8(
    b: *mtt.Builder,
    x_tile: mtt.Value,
    rows: i64,
    cols: i64,
    q_dtype: mtt.DType,
) struct { q: mtt.Value, scale: mtt.Value } {
    const x_f32 = if (x_tile.elemType().eql(b.scalarTy(.f32))) x_tile else x_tile.to(.f32);
    const fp8_max_val: f32 = if (q_dtype == .f8e5m2) 57344.0 else 448.0;

    // NaN-propagating per-row absmax.
    const abs_x = b.absf(x_f32);
    const abs_max_1d = b.multiReduction(.maximumf, abs_x, b.zeros(&.{rows}, .f32), &.{1});
    const abs_max = b.shapeCast(abs_max_1d, &.{ rows, 1 });

    // scale = abs_max * (1 / fp8_max).
    // cmpf(.olt, s, +inf) is false for both +inf and NaN; > 1e-30 guards zero & subnormal 1/s=inf.
    const raw_scale = b.mulf(abs_max, b.splat(@as(f32, 1.0 / fp8_max_val), &.{ rows, 1 }, .f32));
    const usable = b.andi(
        b.cmpf(.ogt, raw_scale, b.splat(@as(f32, 1e-30), &.{ rows, 1 }, .f32)),
        b.cmpf(.olt, raw_scale, b.splat(std.math.inf(f32), &.{ rows, 1 }, .f32)),
    );
    const scale = b.select(usable, raw_scale, b.zeros(&.{ rows, 1 }, .f32));
    const safe_denom = b.select(usable, raw_scale, b.ones(&.{ rows, 1 }, .f32));
    const sinv = b.select(usable, b.divf(b.ones(&.{ rows, 1 }, .f32), safe_denom), b.zeros(&.{ rows, 1 }, .f32));

    // Broadcast via f32 (guaranteed rank-2 TPU vector broadcast), then mask & scale.
    const usable_f32 = b.select(usable, b.ones(&.{ rows, 1 }, .f32), b.zeros(&.{ rows, 1 }, .f32));
    const usable_bc = b.cmpf(
        .ogt,
        b.broadcastTo(usable_f32, &.{ rows, cols }),
        b.zeros(&.{ rows, cols }, .f32),
    );
    const sinv_bc = b.broadcastTo(sinv, &.{ rows, cols });
    const scaled = b.select(usable_bc, b.mulf(x_f32, sinv_bc), b.zeros(&.{ rows, cols }, .f32));
    const clamped = b.minimumf(
        b.maximumf(scaled, b.splat(-fp8_max_val, &.{ rows, cols }, .f32)),
        b.splat(fp8_max_val, &.{ rows, cols }, .f32),
    );
    return .{
        .q = clamped.to(q_dtype),
        .scale = scale,
    };
}

/// Broadcasts `<rows x 1 x f32>` to `<rows x cols x f32>` (when `cols == 128 * k`, uses `broadcastTo`).
pub fn broadcastColScale(b: *mtt.Builder, col_scale: mtt.Value, rows: i64, cols: i64) mtt.Value {
    return b.broadcastTo(col_scale, &.{ rows, cols });
}

/// Broadcasts `<1 x cols x f32>` to `<rows x cols x f32>`.
pub fn broadcastRowScale(b: *mtt.Builder, row_scale: mtt.Value, rows: i64, cols: i64) mtt.Value {
    return b.broadcastTo(row_scale, &.{ rows, cols });
}

/// Computes `[rows, compute_tile_n]` in `f32` from `lhs_q [rows, bk]` and `rhs_q [compute_tile_n, bk]`
/// using either `tpu.matmul` or explicit dual-MXU `allocAcc`/`matmulPushRhs`/`matmulAccLhs`/`matmulPop`.
pub fn matmulTileF32(
    b: *mtt.Builder,
    impl: KernelImpl,
    lhs_q: mtt.Value,
    rhs_q: mtt.Value,
    rows: i64,
    bk: i64,
    compute_tile_n: i64,
) mtt.Value {
    switch (impl) {
        .tpu_matmul => {
            return b.matmulOpts(lhs_q, rhs_q, b.zeros(&.{ rows, compute_tile_n }, .f32), .{
                .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{1}, &.{0}, &.{0}, &.{ 0, 0, 1, 0 }, &.{}, &.{}),
            });
        },
        .dual_mxu => {
            std.debug.assert(compute_tile_n == 512);
            std.debug.assert(@mod(rows, 8) == 0 and rows <= 1024);
            std.debug.assert(@mod(bk, 256) == 0);
            const sub_k: usize = @intCast(@divExact(bk, 256));
            const out_vmem = b.memRefAlloca(&.{ rows, 512 }, .f32, .vmem);
            const region = b.openRegion();
            {
                const acc0 = b.allocAcc(.{ rows, 256 }, .f32, 0);
                const acc1 = b.allocAcc(.{ rows, 256 }, .f32, 1);

                const rhs0_first = b.vectorExtractStridedSlice(rhs_q, &.{ 0, 0 }, &.{ 256, 256 }, &.{ 1, 1 });
                const rhs1_first = b.vectorExtractStridedSlice(rhs_q, &.{ 256, 0 }, &.{ 256, 256 }, &.{ 1, 1 });
                b.matmulPushRhs(rhs0_first, 0, .{ .staging_register = 0, .transpose = true });
                b.matmulPushRhs(rhs1_first, 1, .{ .staging_register = 0, .transpose = true });

                for (0..sub_k) |k_sub| {
                    const reg_cur: i32 = @intCast(k_sub % 2);
                    if (k_sub + 1 < sub_k) {
                        const k_next_off: i64 = @intCast((k_sub + 1) * 256);
                        const reg_next: i32 = @intCast((k_sub + 1) % 2);
                        const rhs0_next = b.vectorExtractStridedSlice(rhs_q, &.{ 0, k_next_off }, &.{ 256, 256 }, &.{ 1, 1 });
                        const rhs1_next = b.vectorExtractStridedSlice(rhs_q, &.{ 256, k_next_off }, &.{ 256, 256 }, &.{ 1, 1 });
                        b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = true });
                        b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = true });
                    }
                    const k_off: i64 = @intCast(k_sub * 256);
                    const lhs_k = b.vectorExtractStridedSlice(lhs_q, &.{ 0, k_off }, &.{ rows, 256 }, &.{ 1, 1 });
                    b.matmulAccLhs(acc0, lhs_k, .{ .load_staged_rhs = reg_cur });
                    b.matmulAccLhs(acc1, lhs_k, .{ .load_staged_rhs = reg_cur });
                }

                const res0 = b.matmulPop(acc0);
                const res1 = b.matmulPop(acc1);
                b.refStore(out_vmem, b.concatenate(&.{ res0, res1 }, 1));
            }
            b.closeRegion(region);
            return b.refLoad(out_vmem);
        },
    }
}

const PipeCtx = struct {
    cfg: Cfg,
    acc_scratch: ?mtt.Value,
    lhs_q_scratch: ?mtt.Value,
    lhs_scale_scratch: ?mtt.Value,
};

fn winRef(b: *mtt.Builder, rw: pipeline.RefWindow, shape: []const i64) mtt.Value {
    const buf = rw.buf.?;
    const slot = rw.slot orelse return buf;
    const a = b.arena.allocator();
    const rank = shape.len + 1;
    const base = a.alloc(mtt.Value, rank) catch @panic("blockwise_fp8 winRef OOM");
    const result_shape = a.alloc(i64, rank) catch @panic("blockwise_fp8 winRef OOM");
    base[0] = slot;
    result_shape[0] = 1;
    for (shape, 0..) |d, i| {
        base[i + 1] = b.constant(.i32, 0);
        result_shape[i + 1] = d;
    }
    const sliced = b.memRefSlice(buf, base, result_shape, &.{});
    return b.memRefSqueeze(sliced, shape);
}

const GridCoords = struct {
    batch: ?mtt.Value,
    m: mtt.Value,
    n: mtt.Value,
    k: mtt.Value,
};

fn decodeGrid(b: *mtt.Builder, cfg: Cfg, indices: []const mtt.Value) GridCoords {
    const has_batch = cfg.batch_size > 1;
    const has_k = cfg.nIn() > 1;
    if (has_batch) {
        return .{
            .batch = indices[0],
            .m = indices[1],
            .n = indices[2],
            .k = if (has_k) indices[3] else b.constant(.i32, 0),
        };
    }
    return .{
        .batch = null,
        .m = indices[0],
        .n = indices[1],
        .k = if (has_k) indices[2] else b.constant(.i32, 0),
    };
}

fn makeIndex(b: *mtt.Builder, coords: []const pipeline.BlockIndex) []const pipeline.BlockIndex {
    const out = b.arena.allocator().alloc(pipeline.BlockIndex, coords.len) catch @panic("blockwise_fp8 index OOM");
    @memcpy(out, coords);
    return out;
}

fn lhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.k } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.k } });
}

fn rhsIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.n }, .{ .scalar = g.k } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.n }, .{ .scalar = g.k } });
}

fn rhsScaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    const c0 = b.constant(.i32, 0);
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = c0 }, .{ .scalar = g.n } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = c0 }, .{ .scalar = g.n } });
}

fn lhsScaleIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);
    const c0 = b.constant(.i32, 0);
    switch (cfg.lhs_scale_mode) {
        .online => unreachable,
        .per_tensor => {
            if (g.batch) |b_idx| {
                return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = c0 }, .{ .scalar = c0 } });
            }
            unreachable; // trivial when batch == 1
        },
        .per_row => {
            if (g.batch) |b_idx| {
                return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = c0 } });
            }
            return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = c0 } });
        },
        .per_block => {
            if (g.batch) |b_idx| {
                return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
            }
            return makeIndex(b, &.{ .{ .scalar = g.k }, .{ .scalar = g.m }, .{ .scalar = c0 } });
        },
    }
}

fn outIndexMap(b: *mtt.Builder, indices: []const mtt.Value, ctx_opaque: ?*anyopaque) []const pipeline.BlockIndex {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const g = decodeGrid(b, ctx.cfg, indices);
    if (g.batch) |b_idx| {
        return makeIndex(b, &.{ .{ .scalar = b_idx }, .{ .scalar = g.m }, .{ .scalar = g.n } });
    }
    return makeIndex(b, &.{ .{ .scalar = g.m }, .{ .scalar = g.n } });
}

fn quantizeLhsToScratch(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_ref: mtt.Value,
    lhs_q_scratch: mtt.Value,
    lhs_scale_scratch: mtt.Value,
) void {
    const steps_k: usize = @intCast(cfg.stepsK());
    const q_dtype = cfg.qDType();

    for (0..steps_k) |i| {
        const k_off: i64 = @as(i64, @intCast(i)) * cfg.bk;
        const x_sub = b.vectorLoadShape(lhs_ref, &.{ b.constIndex(0), b.constIndex(k_off) }, &.{ cfg.bm, cfg.bk });
        const quant = quantizeBlockF8(b, x_sub, cfg.bm, cfg.bk, q_dtype);
        b.vectorStoreAt(lhs_q_scratch, quant.q, &.{ b.constIndex(0), b.constIndex(k_off) });

        const s_128 = b.broadcastTo(quant.scale, &.{ cfg.bm, 128 });
        const s_3d = b.shapeCast(s_128, &.{ 1, cfg.bm, 128 });
        b.vectorStoreAt(lhs_scale_scratch, s_3d, &.{ b.constIndex(@intCast(i)), b.constIndex(0), b.constIndex(0) });
    }
}

/// Extracts column `lane` (`0..127`) from `<rows x 128 x f32>` and broadcasts to `<rows x cols x f32>`
/// without `xir.broadcast_in_sublanes` (which is unsupported in TPU7x infer-vector-layout).
pub fn extractLaneAndBroadcast(b: *mtt.Builder, src_128: mtt.Value, lane: i32, rows: i64, cols: i64) mtt.Value {
    const mask = b.cmpi(
        .eq,
        b.iota(&.{ rows, 128 }, .i32, &.{1}),
        b.splat(lane, &.{ rows, 128 }, .i32),
    );
    const masked = b.select(mask, src_128, b.zeros(&.{ rows, 128 }, .f32));
    const col_1d = b.multiReduction(.add, masked, b.zeros(&.{rows}, .f32), &.{1});
    const col_2d = b.shapeCast(col_1d, &.{ rows, 1 });
    return b.broadcastTo(col_2d, &.{ rows, cols });
}

fn loadCachedLhsScale(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_scale_scratch: mtt.Value,
    step_k: usize,
    compute_tile_n: i64,
) mtt.Value {
    const n_128: i32 = @intCast(@divExact(compute_tile_n, 128));
    const s_3d = b.vectorLoadShape(lhs_scale_scratch, &.{ b.constIndex(@intCast(step_k)), b.constIndex(0), b.constIndex(0) }, &.{ 1, cfg.bm, 128 });
    const s_128 = b.shapeCast(s_3d, &.{ cfg.bm, 128 });
    return b.repeat(s_128, 1, n_128);
}

fn loadPrequantLhsScale(
    b: *mtt.Builder,
    cfg: Cfg,
    ls_win: mtt.Value,
    step_k: usize,
    compute_tile_n: i64,
) mtt.Value {
    const n_128: i32 = @intCast(@divExact(compute_tile_n, 128));
    switch (cfg.lhs_scale_mode) {
        .online => unreachable,
        .per_tensor => {
            const s_8_128 = b.vectorLoadShape(ls_win, &.{ b.constIndex(0), b.constIndex(0) }, &.{ 8, 128 });
            const s_rows = if (cfg.bm == 8) s_8_128 else b.repeat(s_8_128, 0, @intCast(@divExact(cfg.bm, 8)));
            return b.repeat(s_rows, 1, n_128);
        },
        .per_row => {
            const s_128 = b.refLoad(ls_win);
            return b.repeat(s_128, 1, n_128);
        },
        .per_block => {
            const tile_off: i64 = @as(i64, @intCast(@divFloor(step_k, 128) * 128));
            const lane: i32 = @intCast(@mod(step_k, 128));
            const s_128 = b.vectorLoadShape(ls_win, &.{ b.constIndex(0), b.constIndex(tile_off) }, &.{ cfg.bm, 128 });
            return extractLaneAndBroadcast(b, s_128, lane, cfg.bm, compute_tile_n);
        },
    }
}

fn pipelineBody(
    comptime has_lhs_scale: bool,
    b: *mtt.Builder,
    indices: []const mtt.Value,
    refs: []const pipeline.RefWindow,
    _: []const mtt.Value,
    ctx_opaque: ?*anyopaque,
) mtt.FinishError!void {
    const ctx: *PipeCtx = @ptrCast(@alignCast(ctx_opaque.?));
    const cfg = ctx.cfg;
    const g = decodeGrid(b, cfg, indices);

    const lhs_ref = winRef(b, refs[0], &.{ cfg.bm, cfg.in_block_size });
    const rhs_ref = winRef(b, refs[1], &.{ cfg.bn, cfg.in_block_size });
    const rhs_scale_ref = winRef(b, refs[2], &.{ cfg.stepsK(), 1, cfg.bn });
    const ls_win: ?mtt.Value = if (has_lhs_scale) winRef(b, refs[3], switch (cfg.lhs_scale_mode) {
        .online => unreachable,
        .per_tensor => &.{ 8, 128 },
        .per_row => &.{ cfg.bm, 128 },
        .per_block => &.{ cfg.bm, cfg.lhsScaleK128() },
    }) else null;
    const out_ref = winRef(b, refs[if (has_lhs_scale) 4 else 3], &.{ cfg.bm, cfg.bn });

    const steps_k: usize = @intCast(cfg.stepsK());
    const steps_n: usize = @intCast(cfg.stepsN());
    const compute_tile_n = cfg.computeTileN();
    const q_dtype = cfg.qDType();

    // Cache quantized LHS + scales across N tiles when online quantizing with reuse.
    if (cfg.saveXQ()) {
        var if_n0 = b.openIf(b.cmpi(.eq, g.n, b.constant(.i32, 0)));
        {
            quantizeLhsToScratch(b, cfg, lhs_ref, ctx.lhs_q_scratch.?, ctx.lhs_scale_scratch.?);
            if_n0.close();
        }
    } else if (cfg.cacheLocalLhsQ()) {
        quantizeLhsToScratch(b, cfg, lhs_ref, ctx.lhs_q_scratch.?, ctx.lhs_scale_scratch.?);
    }

    // Outer-N loop wraps inner-K loop so VPU scaling and VST overlap with MXU execution across N chunks
    // without keeping all `steps_n` accumulators live in VREGs simultaneously.
    const is_first_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, 0)) else undefined;
    const is_last_k = if (cfg.saveAcc()) b.cmpi(.eq, g.k, b.constant(.i32, cfg.nIn() - 1)) else undefined;
    const c0 = b.constIndex(0);

    for (0..steps_n) |j| {
        const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
        const n_off_idx = b.constIndex(n_off);
        var acc_j: mtt.Value = undefined;
        for (0..steps_k) |i| {
            const k_off: i64 = @as(i64, @intCast(i)) * cfg.bk;

            var lhs_q: mtt.Value = undefined;
            var lhs_s_bc: mtt.Value = undefined;
            if (cfg.onlineQuant()) {
                if (cfg.cacheLocalLhsQ()) {
                    lhs_q = b.vectorLoadShape(ctx.lhs_q_scratch.?, &.{ c0, b.constIndex(k_off) }, &.{ cfg.bm, cfg.bk });
                    lhs_s_bc = loadCachedLhsScale(b, cfg, ctx.lhs_scale_scratch.?, i, compute_tile_n);
                } else {
                    const x_sub = b.vectorLoadShape(lhs_ref, &.{ c0, b.constIndex(k_off) }, &.{ cfg.bm, cfg.bk });
                    const quant = quantizeBlockF8(b, x_sub, cfg.bm, cfg.bk, q_dtype);
                    lhs_q = quant.q;
                    lhs_s_bc = broadcastColScale(b, quant.scale, cfg.bm, compute_tile_n);
                }
            } else {
                lhs_q = b.vectorLoadShape(lhs_ref, &.{ c0, b.constIndex(k_off) }, &.{ cfg.bm, cfg.bk });
                lhs_s_bc = loadPrequantLhsScale(b, cfg, ls_win.?, i, compute_tile_n);
            }

            const rhs_q = b.vectorLoadShape(rhs_ref, &.{ n_off_idx, b.constIndex(k_off) }, &.{ compute_tile_n, cfg.bk });
            const rhs_s_3d = b.vectorLoadShape(rhs_scale_ref, &.{ b.constIndex(@intCast(i)), c0, n_off_idx }, &.{ 1, 1, compute_tile_n });
            const rhs_s_2d = b.shapeCast(rhs_s_3d, &.{ 1, compute_tile_n });
            const rhs_s_bc = broadcastRowScale(b, rhs_s_2d, cfg.bm, compute_tile_n);

            b.traceStart(10, "fp8_block_dot");
            const dot_f32 = matmulTileF32(b, cfg.impl, lhs_q, rhs_q, cfg.bm, cfg.bk, compute_tile_n);
            b.traceStop();

            const scaled = b.mulf(b.mulf(dot_f32, lhs_s_bc), rhs_s_bc);
            acc_j = if (i == 0) scaled else b.addf(acc_j, scaled);
        }

        if (cfg.saveAcc()) {
            var if_first = b.openIfElse(is_first_k, .{b.vectorTy(&.{ cfg.bm, compute_tile_n }, .f32)});
            {
                if_first.yieldThen(.{acc_j});
            }
            {
                const prev = b.vectorLoadShape(ctx.acc_scratch.?, &.{ c0, n_off_idx }, &.{ cfg.bm, compute_tile_n });
                if_first.yieldElse(.{b.addf(acc_j, prev)});
            }
            const total_j = if_first.results[0];

            var if_last = b.openIfElse(is_last_k, .{});
            {
                b.vectorStoreAt(out_ref, total_j.to(cfg.out_dtype), &.{ c0, n_off_idx });
                if_last.elseBranch();
            }
            {
                b.vectorStoreAt(ctx.acc_scratch.?, total_j, &.{ c0, n_off_idx });
                if_last.close();
            }
        } else {
            b.vectorStoreAt(out_ref, acc_j.to(cfg.out_dtype), &.{ c0, n_off_idx });
        }
    }
}

fn bodyOnline(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, scratches: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
    return pipelineBody(false, b, indices, refs, scratches, ctx_opaque);
}

fn bodyPreQuant(b: *mtt.Builder, indices: []const mtt.Value, refs: []const pipeline.RefWindow, scratches: []const mtt.Value, ctx_opaque: ?*anyopaque) mtt.FinishError!void {
    return pipelineBody(true, b, indices, refs, scratches, ctx_opaque);
}

fn runImpl(comptime has_lhs_scale: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateConfig(cfg);
    if (has_lhs_scale) {
        std.debug.assert(cfg.lhs_scale_mode != .online);
    } else {
        std.debug.assert(cfg.lhs_scale_mode == .online);
    }

    const a_arena = b.arena.allocator();
    const has_batch = cfg.batch_size > 1;

    const lhs_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.m, cfg.k } else &.{ cfg.m, cfg.k };
    const rhs_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.n, cfg.k } else &.{ cfg.n, cfg.k };
    const rhs_scale_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.kBlocks(), 1, cfg.n } else &.{ cfg.kBlocks(), 1, cfg.n };
    const out_shape: []const i64 = if (has_batch) &.{ cfg.batch_size, cfg.m, cfg.n } else &.{ cfg.m, cfg.n };

    const lhs_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.in_block_size } };

    const rhs_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } }
    else
        &.{ .{ .blocked = cfg.bn }, .{ .blocked = cfg.in_block_size } };

    const rhs_scale_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.stepsK() }, .{ .blocked = 1 }, .{ .blocked = cfg.bn } }
    else
        &.{ .{ .blocked = cfg.stepsK() }, .{ .blocked = 1 }, .{ .blocked = cfg.bn } };

    const out_block_dims: []const pipeline.BlockDim = if (has_batch)
        &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } }
    else
        &.{ .{ .blocked = cfg.bm }, .{ .blocked = cfg.bn } };

    const lhs_scale_shape: []const i64 = switch (cfg.lhs_scale_mode) {
        .online => &.{ 8, 128 },
        .per_tensor => if (has_batch) &.{ cfg.batch_size, 8, 128 } else &.{ 8, 128 },
        .per_row => if (has_batch) &.{ cfg.batch_size, cfg.m, 128 } else &.{ cfg.m, 128 },
        .per_block => if (has_batch) &.{ cfg.batch_size, cfg.nIn(), cfg.m, cfg.lhsScaleK128() } else &.{ cfg.nIn(), cfg.m, cfg.lhsScaleK128() },
    };

    const lhs_scale_block_dims: ?[]const pipeline.BlockDim = switch (cfg.lhs_scale_mode) {
        .online => null,
        .per_tensor => if (has_batch) &.{ .squeezed, .{ .blocked = 8 }, .{ .blocked = 128 } } else null,
        .per_row => if (has_batch) &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = 128 } } else &.{ .{ .blocked = cfg.bm }, .{ .blocked = 128 } },
        .per_block => if (has_batch) &.{ .squeezed, .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } } else &.{ .squeezed, .{ .blocked = cfg.bm }, .{ .blocked = cfg.lhsScaleK128() } },
    };

    const args = if (has_lhs_scale)
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .lhs_scale = .{ .ref = .{ .shape = lhs_scale_shape, .dtype = .f32, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = .f32, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        }, &.{}, .{
            .dimension_semantics = &.{},
        })
    else
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = lhs_shape, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = rhs_shape, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = rhs_scale_shape, .dtype = .f32, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = out_shape, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
        }, &.{}, .{
            .dimension_semantics = &.{},
        });

    const acc_scratch: ?mtt.Value = if (cfg.saveAcc()) b.memRefAlloca(&.{ cfg.bm, cfg.bn }, .f32, .vmem) else null;
    const lhs_q_scratch: ?mtt.Value = if (cfg.cacheLocalLhsQ()) b.memRefAlloca(&.{ cfg.bm, cfg.in_block_size }, cfg.qDType(), .vmem) else null;
    const lhs_scale_scratch: ?mtt.Value = if (cfg.cacheLocalLhsQ()) b.memRefAlloca(&.{ cfg.stepsK(), cfg.bm, 128 }, .f32, .vmem) else null;

    const ctx = a_arena.create(PipeCtx) catch @panic("blockwise_fp8 PipeCtx OOM");
    ctx.* = .{
        .cfg = cfg,
        .acc_scratch = acc_scratch,
        .lhs_q_scratch = lhs_q_scratch,
        .lhs_scale_scratch = lhs_scale_scratch,
    };

    var grid_buf: stdx_grid = .{};
    if (has_batch) grid_buf.append(b.constant(.i32, cfg.batch_size));
    grid_buf.append(b.constant(.i32, cfg.nBatch()));
    grid_buf.append(b.constant(.i32, cfg.nOut()));
    if (cfg.nIn() > 1) grid_buf.append(b.constant(.i32, cfg.nIn()));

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
    const rhs_scale_spec = pipeline.PipeSpec{
        .full_shape = rhs_scale_shape,
        .dtype = .f32,
        .block_shape = rhs_scale_block_dims,
        .index_map = rhsScaleIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 2,
    };
    const out_spec = pipeline.PipeSpec{
        .full_shape = out_shape,
        .dtype = cfg.out_dtype,
        .block_shape = out_block_dims,
        .index_map = outIndexMap,
        .index_map_ctx = ctx,
        .buffer_count = 2,
    };

    if (has_lhs_scale) {
        const lhs_scale_spec = pipeline.PipeSpec{
            .full_shape = lhs_scale_shape,
            .dtype = .f32,
            .block_shape = lhs_scale_block_dims,
            .index_map = if (lhs_scale_block_dims != null) lhsScaleIndexMap else null,
            .index_map_ctx = ctx,
            .buffer_count = if (lhs_scale_block_dims != null) 2 else 1,
        };
        try pipeline.emitPipeline(b, &.{ args.lhs, args.rhs, args.rhs_scale, args.lhs_scale, args.out }, &.{}, .{
            .body = bodyPreQuant,
            .body_ctx = ctx,
            .grid = grid_buf.slice(),
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec, lhs_scale_spec },
            .out_specs = &.{out_spec},
        });
    } else {
        try pipeline.emitPipeline(b, &.{ args.lhs, args.rhs, args.rhs_scale, args.out }, &.{}, .{
            .body = bodyOnline,
            .body_ctx = ctx,
            .grid = grid_buf.slice(),
            .in_specs = &.{ lhs_spec, rhs_spec, rhs_scale_spec },
            .out_specs = &.{out_spec},
        });
    }
}

const stdx_grid = struct {
    items: [4]mtt.Value = undefined,
    len: usize = 0,
    fn append(self: *stdx_grid, v: mtt.Value) void {
        self.items[self.len] = v;
        self.len += 1;
    }
    fn slice(self: *const stdx_grid) []const mtt.Value {
        return self.items[0..self.len];
    }
};

pub fn runOnline(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, b, cfg);
}

pub fn runPreQuant(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(true, b, cfg);
}

pub const OnlineKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "blockwise_fp8_online",
    .inputs = &.{ "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runOnline,
});

pub const PreQuantKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "blockwise_fp8_prequant",
    .inputs = &.{ "lhs", "rhs", "lhs_scale", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runPreQuant,
});

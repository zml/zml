const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;
const blockwise = @import("blockwise_fp8.zig");

pub const Cfg = struct {
    m: i64,
    n: i64,
    k: i64,
    bn: i64,
    bk: i64,
    n_lane_mult: i64 = 2,
    depth: i64 = 3,
    split_rhs_dma: i64 = 1,
    lhs_dtype: mtt.DType = .bf16,
    rhs_dtype: mtt.DType = .f8e4m3fn,
    out_dtype: mtt.DType = .bf16,
    lhs_scale_mode: blockwise.LhsScaleMode = .online,
    impl: blockwise.KernelImpl = .tpu_matmul,
    vmem_limit_bytes: i64 = 56 * 1024 * 1024,

    pub fn onlineQuant(self: Cfg) bool {
        return self.lhs_scale_mode == .online;
    }

    pub fn qDType(self: Cfg) mtt.DType {
        if (self.onlineQuant()) {
            return if (self.rhs_dtype == .f8e5m2) .f8e5m2 else .f8e4m3fn;
        }
        return self.lhs_dtype;
    }

    pub fn bmVec(self: Cfg) i64 {
        return blockwise.alignUp(self.m, 32);
    }

    pub fn kBlocks(self: Cfg) i64 {
        return @divExact(self.k, self.bk);
    }

    pub fn kScale128(self: Cfg) i64 {
        return blockwise.alignUp(self.kBlocks(), 128);
    }

    pub fn nOut(self: Cfg) i64 {
        return @divExact(self.n, self.bn);
    }

    pub fn computeTileN(self: Cfg) i64 {
        return 256 * self.n_lane_mult;
    }

    pub fn stepsN(self: Cfg) i64 {
        return @divExact(self.bn, self.computeTileN());
    }
};

pub fn validateConfig(cfg: Cfg) void {
    std.debug.assert(cfg.m > 0 and cfg.m <= 288);
    std.debug.assert(cfg.n > 0 and @mod(cfg.n, cfg.bn) == 0);
    std.debug.assert(cfg.k > 0 and @mod(cfg.k, cfg.bk) == 0);
    std.debug.assert(cfg.bk >= 256 and @mod(cfg.bk, 256) == 0);
    std.debug.assert(cfg.n_lane_mult == 1 or cfg.n_lane_mult == 2);
    std.debug.assert(@mod(cfg.bn, cfg.computeTileN()) == 0);
    std.debug.assert(cfg.depth >= 2 and cfg.depth <= 3);
    std.debug.assert(cfg.split_rhs_dma == 1 or cfg.split_rhs_dma == 2);
    if (cfg.split_rhs_dma == 2) std.debug.assert(@mod(cfg.bn, 256) == 0 and cfg.bn >= 512);
    std.debug.assert(cfg.out_dtype == .bf16 or cfg.out_dtype == .f32);
    if (cfg.impl == .dual_mxu) {
        std.debug.assert(cfg.n_lane_mult == 2);
    }
}

fn semAt(b: *mtt.Builder, sem_arr: mtt.Value, idx: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(sem_arr, &.{idx}, &.{1}, &.{});
    return b.memRefSqueeze(sl, &.{});
}

fn semAt2D(b: *mtt.Builder, sem_arr: mtt.Value, idx0: mtt.Value, idx1: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(sem_arr, &.{ idx0, idx1 }, &.{ 1, 1 }, &.{});
    return b.memRefSqueeze(sl, &.{});
}

fn sliceRhsHbm(b: *mtt.Builder, cfg: Cfg, rhs: mtt.Value, n_idx: mtt.Value, sub: i64) mtt.Value {
    const chunk_n = @divExact(cfg.bn, cfg.split_rhs_dma);
    const n_start = b.addi(
        b.muli(n_idx, b.constant(.i32, cfg.bn)),
        b.constant(.i32, sub * chunk_n),
    );
    return b.memRefSlice(rhs, &.{ n_start, b.constant(.i32, 0) }, &.{ chunk_n, cfg.k }, &.{});
}

fn sliceRhsVmem(b: *mtt.Builder, cfg: Cfg, rhs_buf: mtt.Value, slot: mtt.Value, sub: i64) mtt.Value {
    const chunk_n = @divExact(cfg.bn, cfg.split_rhs_dma);
    const sl = b.memRefSlice(
        rhs_buf,
        &.{ slot, b.constant(.i32, sub * chunk_n), b.constant(.i32, 0) },
        &.{ 1, chunk_n, cfg.k },
        &.{},
    );
    return b.memRefSqueeze(sl, &.{ chunk_n, cfg.k });
}

fn sliceRhsScaleHbm(b: *mtt.Builder, cfg: Cfg, rhs_scale: mtt.Value, n_idx: mtt.Value) mtt.Value {
    const n_start = b.muli(n_idx, b.constant(.i32, cfg.bn));
    return b.memRefSlice(rhs_scale, &.{ b.constant(.i32, 0), b.constant(.i32, 0), n_start }, &.{ cfg.kBlocks(), 1, cfg.bn }, &.{});
}

fn sliceRhsScaleVmem(b: *mtt.Builder, cfg: Cfg, rhs_s_buf: mtt.Value, slot: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(
        rhs_s_buf,
        &.{ slot, b.constant(.i32, 0), b.constant(.i32, 0), b.constant(.i32, 0) },
        &.{ 1, cfg.kBlocks(), 1, cfg.bn },
        &.{},
    );
    return b.memRefSqueeze(sl, &.{ cfg.kBlocks(), 1, cfg.bn });
}

fn sliceOutHbm(b: *mtt.Builder, cfg: Cfg, out: mtt.Value, n_idx: mtt.Value) mtt.Value {
    const n_start = b.muli(n_idx, b.constant(.i32, cfg.bn));
    return b.memRefSlice(out, &.{ b.constant(.i32, 0), n_start }, &.{ cfg.m, cfg.bn }, &.{});
}

fn sliceOutVmem(b: *mtt.Builder, cfg: Cfg, out_buf: mtt.Value, slot: mtt.Value) mtt.Value {
    const sl = b.memRefSlice(out_buf, &.{ slot, b.constant(.i32, 0), b.constant(.i32, 0) }, &.{ 1, cfg.m, cfg.bn }, &.{});
    return b.memRefSqueeze(sl, &.{ cfg.m, cfg.bn });
}

fn enqueueRhsBundle(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs: mtt.Value,
    rhs_scale: mtt.Value,
    rhs_buf: mtt.Value,
    rhs_s_buf: mtt.Value,
    rhs_sems: mtt.Value,
    rhs_s_sems: mtt.Value,
    n_idx: mtt.Value,
    slot: mtt.Value,
) void {
    const split: usize = @intCast(cfg.split_rhs_dma);
    for (0..split) |sub| {
        const src = sliceRhsHbm(b, cfg, rhs, n_idx, @intCast(sub));
        const dst = sliceRhsVmem(b, cfg, rhs_buf, slot, @intCast(sub));
        const sem = semAt2D(b, rhs_sems, slot, b.constant(.i32, @as(i32, @intCast(sub))));
        b.enqueueDma(src, dst, sem, .{});
    }
    const s_src = sliceRhsScaleHbm(b, cfg, rhs_scale, n_idx);
    const s_dst = sliceRhsScaleVmem(b, cfg, rhs_s_buf, slot);
    const s_sem = semAt(b, rhs_s_sems, slot);
    b.enqueueDma(s_src, s_dst, s_sem, .{});
}

fn waitRhsBundle(
    b: *mtt.Builder,
    cfg: Cfg,
    rhs: mtt.Value,
    rhs_scale: mtt.Value,
    rhs_buf: mtt.Value,
    rhs_s_buf: mtt.Value,
    rhs_sems: mtt.Value,
    rhs_s_sems: mtt.Value,
    n_idx: mtt.Value,
    slot: mtt.Value,
) void {
    const split: usize = @intCast(cfg.split_rhs_dma);
    for (0..split) |sub| {
        const src = sliceRhsHbm(b, cfg, rhs, n_idx, @intCast(sub));
        const dst = sliceRhsVmem(b, cfg, rhs_buf, slot, @intCast(sub));
        const sem = semAt2D(b, rhs_sems, slot, b.constant(.i32, @as(i32, @intCast(sub))));
        b.waitDma2(sem, src, dst, .{});
    }
    const s_src = sliceRhsScaleHbm(b, cfg, rhs_scale, n_idx);
    const s_dst = sliceRhsScaleVmem(b, cfg, rhs_s_buf, slot);
    const s_sem = semAt(b, rhs_s_sems, slot);
    b.waitDma2(s_sem, s_src, s_dst, .{});
}

fn quantizeLhsStrips(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_raw_buf: mtt.Value,
    lhs_q_buf: mtt.Value,
    lhs_s_buf: mtt.Value,
) void {
    const bm_vec = cfg.bmVec();
    const n_strips: usize = @intCast(@divExact(bm_vec, 32));
    const k_blocks: usize = @intCast(cfg.kBlocks());
    const q_dtype = cfg.qDType();

    for (0..n_strips) |strip| {
        const row_start: i64 = @as(i64, @intCast(strip)) * 32;
        const valid_rows: i64 = @min(32, cfg.m - row_start);
        var tile_s: mtt.Value = b.zeros(&.{ 32, 128 }, .f32);
        const col_iota = if (k_blocks > 1) b.iota(&.{ 32, 128 }, .i32, &.{1}) else undefined;

        for (0..k_blocks) |k_idx| {
            const k_off: i64 = @as(i64, @intCast(k_idx)) * cfg.bk;
            var x_strip = b.vectorLoadShape(
                lhs_raw_buf,
                &.{ b.constIndex(row_start), b.constIndex(k_off) },
                &.{ valid_rows, cfg.bk },
            );
            if (valid_rows < 32) {
                x_strip = b.concatenate(&.{ x_strip, b.zeros(&.{ 32 - valid_rows, cfg.bk }, cfg.lhs_dtype) }, 0);
            }
            const quant = blockwise.quantizeBlockF8(b, x_strip, 32, cfg.bk, q_dtype);
            b.vectorStoreAt(lhs_q_buf, quant.q, &.{ b.constIndex(row_start), b.constIndex(k_off) });

            const s_128 = b.broadcastTo(quant.scale, &.{ 32, 128 });
            if (k_blocks == 1) {
                b.vectorStoreAt(lhs_s_buf, s_128, &.{ b.constIndex(row_start), b.constIndex(0) });
            } else {
                const lane: i32 = @intCast(@mod(k_idx, 128));
                const lane_mask = b.cmpi(.eq, col_iota, b.splat(lane, &.{ 32, 128 }, .i32));
                tile_s = b.select(lane_mask, s_128, tile_s);
                if (@mod(k_idx, 128) == 127 or k_idx + 1 == k_blocks) {
                    const tile_off: i64 = @as(i64, @intCast(@divFloor(k_idx, 128) * 128));
                    b.vectorStoreAt(lhs_s_buf, tile_s, &.{ b.constIndex(row_start), b.constIndex(tile_off) });
                    tile_s = b.zeros(&.{ 32, 128 }, .f32);
                }
            }
        }
    }
}

fn loadDecodeLhsScale(
    b: *mtt.Builder,
    cfg: Cfg,
    lhs_s_buf: mtt.Value,
    k_idx: usize,
    compute_tile_n: i64,
) mtt.Value {
    const bm_vec = cfg.bmVec();
    const n_128: i32 = @intCast(@divExact(compute_tile_n, 128));
    switch (cfg.lhs_scale_mode) {
        .online, .per_block => {
            const tile_off: i64 = @as(i64, @intCast(@divFloor(k_idx, 128) * 128));
            const lane: i32 = @intCast(@mod(k_idx, 128));
            const s_128 = b.vectorLoadShape(lhs_s_buf, &.{ b.constIndex(0), b.constIndex(tile_off) }, &.{ bm_vec, 128 });
            if (cfg.onlineQuant() and cfg.kBlocks() == 1) {
                return b.repeat(s_128, 1, n_128);
            }
            return blockwise.extractLaneAndBroadcast(b, s_128, lane, bm_vec, compute_tile_n);
        },
        .per_row => {
            const s_128 = b.vectorLoadShape(lhs_s_buf, &.{ b.constIndex(0), b.constIndex(0) }, &.{ bm_vec, 128 });
            return b.repeat(s_128, 1, n_128);
        },
        .per_tensor => {
            const s_8_128 = b.vectorLoadShape(lhs_s_buf, &.{ b.constIndex(0), b.constIndex(0) }, &.{ 8, 128 });
            const s_rows = b.repeat(s_8_128, 0, @intCast(@divExact(bm_vec, 8)));
            return b.repeat(s_rows, 1, n_128);
        },
    }
}

fn runImpl(comptime has_lhs_scale: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateConfig(cfg);
    if (has_lhs_scale) {
        std.debug.assert(cfg.lhs_scale_mode != .online);
    } else {
        std.debug.assert(cfg.lhs_scale_mode == .online);
    }

    const bm_vec = cfg.bmVec();
    const k_blocks: usize = @intCast(cfg.kBlocks());
    const n_out = cfg.nOut();
    const depth = @min(cfg.depth, n_out);
    const compute_tile_n = cfg.computeTileN();
    const steps_n: usize = @intCast(cfg.stepsN());
    const q_dtype = cfg.qDType();

    const lhs_scale_hbm_shape: []const i64 = switch (cfg.lhs_scale_mode) {
        .online => &.{ 8, 128 },
        .per_tensor => &.{ 8, 128 },
        .per_row => &.{ cfg.m, 128 },
        .per_block => &.{ cfg.m, cfg.kScale128() },
    };

    const args = if (has_lhs_scale)
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = &.{ cfg.m, cfg.k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = &.{ cfg.n, cfg.k }, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .lhs_scale = .{ .ref = .{ .shape = lhs_scale_hbm_shape, .dtype = .f32, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = &.{ cfg.kBlocks(), 1, cfg.n }, .dtype = .f32, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = &.{ cfg.m, cfg.n }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            .rhs_sems = .{ .sem_array = .{ .shape = &.{ cfg.depth, cfg.split_rhs_dma }, .kind = .dma } },
            .rhs_s_sems = .{ .sem_array = .{ .shape = &.{cfg.depth}, .kind = .dma } },
            .out_sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        }, &.{}, .{
            .dimension_semantics = &.{},
            .scratch_operands = 3,
        })
    else
        try b.declareArgsOpts(.{
            .lhs = .{ .ref = .{ .shape = &.{ cfg.m, cfg.k }, .dtype = cfg.lhs_dtype, .memory_space = .hbm } },
            .rhs = .{ .ref = .{ .shape = &.{ cfg.n, cfg.k }, .dtype = cfg.rhs_dtype, .memory_space = .hbm } },
            .rhs_scale = .{ .ref = .{ .shape = &.{ cfg.kBlocks(), 1, cfg.n }, .dtype = .f32, .memory_space = .hbm } },
            .out = .{ .ref = .{ .shape = &.{ cfg.m, cfg.n }, .dtype = cfg.out_dtype, .memory_space = .hbm, .role = .output } },
            .rhs_sems = .{ .sem_array = .{ .shape = &.{ cfg.depth, cfg.split_rhs_dma }, .kind = .dma } },
            .rhs_s_sems = .{ .sem_array = .{ .shape = &.{cfg.depth}, .kind = .dma } },
            .out_sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        }, &.{}, .{
            .dimension_semantics = &.{},
            .scratch_operands = 3,
        });

    const lhs_raw_buf: ?mtt.Value = if (cfg.onlineQuant()) b.memRefAlloca(&.{ cfg.m, cfg.k }, cfg.lhs_dtype, .vmem) else null;
    const lhs_q_buf = b.memRefAlloca(&.{ bm_vec, cfg.k }, q_dtype, .vmem);
    const lhs_s_buf_shape: []const i64 = switch (cfg.lhs_scale_mode) {
        .online, .per_block => &.{ bm_vec, cfg.kScale128() },
        .per_row => &.{ bm_vec, 128 },
        .per_tensor => &.{ 8, 128 },
    };
    const lhs_s_buf = b.memRefAlloca(lhs_s_buf_shape, .f32, .vmem);
    const rhs_buf = b.memRefAlloca(&.{ cfg.depth, cfg.bn, cfg.k }, cfg.rhs_dtype, .vmem);
    const rhs_s_buf = b.memRefAlloca(&.{ cfg.depth, cfg.kBlocks(), 1, cfg.bn }, .f32, .vmem);
    const out_buf = b.memRefAlloca(&.{ 2, cfg.m, cfg.bn }, cfg.out_dtype, .vmem);

    const lhs_sem = b.semAlloc(.dma);
    const lhs_s_sem = if (has_lhs_scale) b.semAlloc(.dma) else undefined;

    // Pre-zero the last 32-row strip `[bm_vec - 32 .. bm_vec)` of `lhs_q_buf` and `lhs_s_buf` with
    // `(32, 128)`-aligned VMEM vector stores before DMA fills rows `[0 .. cfg.m)`, so padded rows
    // never contain VMEM garbage or `NaN` scales.
    if (has_lhs_scale and cfg.m < bm_vec) {
        const last_strip: i64 = bm_vec - 32;
        for (0..k_blocks) |k_idx| {
            const k_off: i64 = @as(i64, @intCast(k_idx)) * cfg.bk;
            b.vectorStoreAt(lhs_q_buf, b.zeros(&.{ 32, cfg.bk }, q_dtype), &.{ b.constIndex(last_strip), b.constIndex(k_off) });
        }
        switch (cfg.lhs_scale_mode) {
            .online => unreachable,
            .per_tensor => {},
            .per_row => {
                b.vectorStoreAt(lhs_s_buf, b.zeros(&.{ 32, 128 }, .f32), &.{ b.constIndex(last_strip), b.constIndex(0) });
            },
            .per_block => {
                var tile_off: i64 = 0;
                const k_s128 = cfg.kScale128();
                while (tile_off < k_s128) : (tile_off += 128) {
                    b.vectorStoreAt(lhs_s_buf, b.zeros(&.{ 32, 128 }, .f32), &.{ b.constIndex(last_strip), b.constIndex(tile_off) });
                }
            },
        }
    }

    // Overlap prologue: kick off LHS DMA (plus lhs_scale if pre-quantized) AND initial RHS weight DMAs.
    const lhs_dst = if (cfg.onlineQuant())
        lhs_raw_buf.?
    else if (cfg.m == bm_vec)
        lhs_q_buf
    else
        b.memRefSlice(lhs_q_buf, &.{ b.constant(.i32, 0), b.constant(.i32, 0) }, &.{ cfg.m, cfg.k }, &.{});

    b.enqueueDma(args.lhs, lhs_dst, lhs_sem, .{});

    var lhs_s_dst: mtt.Value = undefined;
    if (has_lhs_scale) {
        lhs_s_dst = switch (cfg.lhs_scale_mode) {
            .online => unreachable,
            .per_tensor => lhs_s_buf,
            .per_row => if (cfg.m == bm_vec) lhs_s_buf else b.memRefSlice(lhs_s_buf, &.{ b.constant(.i32, 0), b.constant(.i32, 0) }, &.{ cfg.m, 128 }, &.{}),
            .per_block => if (cfg.m == bm_vec) lhs_s_buf else b.memRefSlice(lhs_s_buf, &.{ b.constant(.i32, 0), b.constant(.i32, 0) }, &.{ cfg.m, cfg.kScale128() }, &.{}),
        };
        b.enqueueDma(args.lhs_scale, lhs_s_dst, lhs_s_sem, .{});
    }

    // Start initial `depth` RHS weight + scale DMAs while LHS transfers / quantizes.
    for (0..@intCast(depth)) |slot_u| {
        const slot_i32: i32 = @intCast(slot_u);
        enqueueRhsBundle(
            b,
            cfg,
            args.rhs,
            args.rhs_scale,
            rhs_buf,
            rhs_s_buf,
            args.rhs_sems,
            args.rhs_s_sems,
            b.constant(.i32, slot_i32),
            b.constant(.i32, slot_i32),
        );
    }

    // Wait LHS DMA and run online quantization if needed.
    b.waitDma2(lhs_sem, args.lhs, lhs_dst, .{});
    if (has_lhs_scale) {
        b.waitDma2(lhs_s_sem, args.lhs_scale, lhs_s_dst, .{});
    }
    if (cfg.onlineQuant()) {
        quantizeLhsStrips(b, cfg, lhs_raw_buf.?, lhs_q_buf, lhs_s_buf);
    }

    // Main N-tile loop with `depth` RHS prefetching and double-buffered async output DMA.
    var n_loop = b.openFor(0, n_out, 1, .{});
    {
        const n_id = b.indexCast(n_loop.iv, b.scalarTy(.i32));
        const depth_i32 = b.constant(.i32, cfg.depth);
        const c2 = b.constant(.i32, 2);
        const slot = b.remui(n_id, depth_i32);
        const out_slot = b.remui(n_id, c2);

        waitRhsBundle(b, cfg, args.rhs, args.rhs_scale, rhs_buf, rhs_s_buf, args.rhs_sems, args.rhs_s_sems, n_id, slot);

        // Wait on previous out DMA in this double-buffer slot before overwriting `out_buf[out_slot]`.
        var if_wait_out = b.openIf(b.cmpi(.sge, n_id, c2));
        {
            const prev_n = b.subi(n_id, c2);
            const prev_out_src = sliceOutVmem(b, cfg, out_buf, out_slot);
            const prev_out_dst = sliceOutHbm(b, cfg, args.out, prev_n);
            const prev_out_sem = semAt(b, args.out_sems, out_slot);
            b.waitDma2(prev_out_sem, prev_out_src, prev_out_dst, .{});
            if_wait_out.close();
        }

        const rhs_tile_ref = sliceRhsVmem(b, cfg, rhs_buf, slot, 0);
        const rhs_full_ref = if (cfg.split_rhs_dma == 1)
            rhs_tile_ref
        else blk: {
            const sl = b.memRefSlice(rhs_buf, &.{ slot, b.constant(.i32, 0), b.constant(.i32, 0) }, &.{ 1, cfg.bn, cfg.k }, &.{});
            break :blk b.memRefSqueeze(sl, &.{ cfg.bn, cfg.k });
        };
        const rhs_s_tile_ref = sliceRhsScaleVmem(b, cfg, rhs_s_buf, slot);

        const acc_n = b.arena.allocator().alloc(mtt.Value, steps_n) catch @panic("decode_fp8 acc_n OOM");
        for (0..steps_n) |j| {
            const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
            var acc_j: mtt.Value = undefined;
            for (0..k_blocks) |k_idx| {
                const k_off: i64 = @as(i64, @intCast(k_idx)) * cfg.bk;
                const lhs_q = b.vectorLoadShape(lhs_q_buf, &.{ b.constIndex(0), b.constIndex(k_off) }, &.{ bm_vec, cfg.bk });
                const lhs_s_bc = loadDecodeLhsScale(b, cfg, lhs_s_buf, k_idx, compute_tile_n);

                const rhs_q = b.vectorLoadShape(rhs_full_ref, &.{ b.constIndex(n_off), b.constIndex(k_off) }, &.{ compute_tile_n, cfg.bk });
                const rhs_s_3d = b.vectorLoadShape(rhs_s_tile_ref, &.{ b.constIndex(@intCast(k_idx)), b.constIndex(0), b.constIndex(n_off) }, &.{ 1, 1, compute_tile_n });
                const rhs_s_bc = blockwise.broadcastRowScale(b, b.shapeCast(rhs_s_3d, &.{ 1, compute_tile_n }), bm_vec, compute_tile_n);

                b.traceStart(10, "fp8_decode_dot");
                const dot_f32 = blockwise.matmulTileF32(b, cfg.impl, lhs_q, rhs_q, bm_vec, cfg.bk, compute_tile_n);
                b.traceStop();

                const scaled = b.mulf(b.mulf(dot_f32, lhs_s_bc), rhs_s_bc);
                acc_j = if (k_idx == 0) scaled else b.addf(acc_j, scaled);
            }
            acc_n[j] = acc_j;
        }

        const acc_full = if (steps_n == 1) acc_n[0] else b.concatenate(acc_n, 1);
        const acc_out = if (bm_vec == cfg.m)
            acc_full
        else
            b.vectorExtractStridedSlice(acc_full, &.{ 0, 0 }, &.{ cfg.m, cfg.bn }, &.{ 1, 1 });

        const out_vmem_sl = sliceOutVmem(b, cfg, out_buf, out_slot);
        b.refStore(out_vmem_sl, acc_out.to(cfg.out_dtype));
        const out_hbm_sl = sliceOutHbm(b, cfg, args.out, n_id);
        const out_sem = semAt(b, args.out_sems, out_slot);
        b.enqueueDma(out_vmem_sl, out_hbm_sl, out_sem, .{});

        // Issue prefetch for `n_id + depth` into `slot` only AFTER compute finished reading `rhs_buf[slot]`.
        const next_n = b.addi(n_id, depth_i32);
        var if_prefetch = b.openIf(b.cmpi(.slt, next_n, b.constant(.i32, n_out)));
        {
            const next_slot = b.remui(next_n, depth_i32);
            enqueueRhsBundle(b, cfg, args.rhs, args.rhs_scale, rhs_buf, rhs_s_buf, args.rhs_sems, args.rhs_s_sems, next_n, next_slot);
            if_prefetch.close();
        }

        n_loop.close();
    }

    // Drain final `min(2, n_out)` output DMAs.
    const drain_count = @min(@as(i64, 2), n_out);
    for (0..@intCast(drain_count)) |d| {
        const tail_n = b.constant(.i32, n_out - drain_count + @as(i64, @intCast(d)));
        const tail_slot = b.remui(tail_n, b.constant(.i32, 2));
        const tail_src = sliceOutVmem(b, cfg, out_buf, tail_slot);
        const tail_dst = sliceOutHbm(b, cfg, args.out, tail_n);
        const tail_sem = semAt(b, args.out_sems, tail_slot);
        b.waitDma2(tail_sem, tail_src, tail_dst, .{});
    }
}

pub fn runOnline(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, b, cfg);
}

pub fn runPreQuant(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(true, b, cfg);
}

pub const OnlineKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "decode_fp8_online",
    .inputs = &.{ "lhs", "rhs", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runOnline,
});

pub const PreQuantKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "decode_fp8_prequant",
    .inputs = &.{ "lhs", "rhs", "lhs_scale", "rhs_scale" },
    .outputs = &.{"out"},
    .run = runPreQuant,
});

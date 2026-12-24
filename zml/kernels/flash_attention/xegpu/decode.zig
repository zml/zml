const std = @import("std");

const zml = @import("zml/core");
const common = @import("common.zig");
const xe = common.xe;
const B = common.B;
const Value = common.Value;

pub const DecodeConfig = struct {
    batch: i64,
    key_length: i64,
    query_heads: i64,
    kv_heads: i64,
    head_dim: i64,
    dtype: xe.DType,
    causal: bool,
    /// True when `positions` is a rank-0 scalar memref (avoids broadcast kernel launch).
    pos_is_scalar: bool = false,
    /// Grid-level Split-K partitions (1 = single-pass fused output, >1 = emit partials + merge).
    splits: i64,
    /// Subgroups per workgroup splitting K tiles cooperatively inside the workgroup.
    sg_k: i64 = 1,
    /// Keys processed per K-loop step (16 or 32).
    bn: i64 = 32,
    /// DPAS M tile size for packed GQA query heads (4 when G <= 4, 8 otherwise).
    m_rows: i64 = 8,
};

pub const DecodeFused = xe.Kernel(DecodeConfig, .{
    .name = "flash_attention_xegpu_decode_fused",
    .inputs = &.{ "q", "k", "v", "positions" },
    .outputs = &.{"out"},
    .run = runDecodeFused,
});

pub const DecodeSplit = xe.Kernel(DecodeConfig, .{
    .name = "flash_attention_xegpu_decode_split",
    .inputs = &.{ "q", "k", "v", "positions" },
    .outputs = &.{ "partials_o", "partials_m", "partials_l" },
    .run = runDecodeSplit,
});

pub const MergeConfig = struct {
    batch: i64,
    query_heads: i64,
    head_dim: i64,
    splits: i64,
    dtype: xe.DType,
};

pub const DecodeMerge = xe.Kernel(MergeConfig, .{
    .name = "flash_attention_xegpu_decode_merge",
    .inputs = &.{ "partials_o", "partials_m", "partials_l" },
    .outputs = &.{"out"},
    .run = runDecodeMerge,
});

fn runDecodeFused(b: *B, cfg: DecodeConfig) xe.FinishError!void {
    const a = DecodeFused.args(b);
    return dispatchDecode(b, cfg, true, a.q, a.k, a.v, a.positions, a.out, null, null);
}

fn runDecodeSplit(b: *B, cfg: DecodeConfig) xe.FinishError!void {
    const a = DecodeSplit.args(b);
    return dispatchDecode(b, cfg, false, a.q, a.k, a.v, a.positions, a.partials_o, a.partials_m, a.partials_l);
}

fn dispatchDecode(
    b: *B,
    cfg: DecodeConfig,
    comptime fused: bool,
    q_arg: Value,
    k_arg: Value,
    v_arg: Value,
    pos_arg: Value,
    out_or_po: Value,
    pm_opt: ?Value,
    pl_opt: ?Value,
) xe.FinishError!void {
    const d_tiles: i64 = @divExact(cfg.head_dim, 16);
    const bn_tiles: i64 = @divExact(cfg.bn, 16);

    inline for (.{ 4, 8 }) |mr| {
        if (cfg.m_rows == mr) {
            inline for (.{ 1, 2, 4, 8 }) |sgk| {
                if (cfg.sg_k == sgk) {
                    inline for (.{ 1, 2 }) |bnt| {
                        if (bn_tiles == bnt) {
                            inline for (.{ 2, 4, 6, 8, 10, 12, 16 }) |dt| {
                                if (d_tiles == dt) {
                                    return runDecodeImpl(b, cfg, fused, mr, sgk, bnt, dt, q_arg, k_arg, v_arg, pos_arg, out_or_po, pm_opt, pl_opt);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std.debug.panic("flash_attention_xegpu_decode: unsupported config m_rows={d} sg_k={d} bn={d} head_dim={d}", .{ cfg.m_rows, cfg.sg_k, cfg.bn, cfg.head_dim });
}

fn runDecodeImpl(
    b: *B,
    cfg: DecodeConfig,
    comptime fused: bool,
    comptime M_ROWS: usize,
    comptime SG_K: usize,
    comptime BN_TILES: usize,
    comptime D_TILES: usize,
    q_arg: Value,
    k_arg: Value,
    v_arg: Value,
    pos_arg: Value,
    out_or_po: Value,
    pm_opt: ?Value,
    pl_opt: ?Value,
) xe.FinishError!void {
    const M_I64: i64 = @intCast(M_ROWS);
    const BN: i64 = BN_TILES * 16;
    const G: i64 = @divExact(cfg.query_heads, cfg.kv_heads);
    const g_tiles: i64 = @divTrunc(G + M_I64 - 1, M_I64);
    const g_tile_rows: i64 = @min(G, M_I64);
    const exact_full_m = (g_tiles == 1 and G == M_I64);
    const elem_bytes: i64 = common.elemByteSize(cfg.dtype);
    const head_bytes: i64 = cfg.head_dim * elem_bytes;
    const kv_seq_stride: i64 = cfg.kv_heads * cfg.head_dim;
    const kv_seq_stride_u32: i64 = @divExact(kv_seq_stride, 2);
    const d_u32: i64 = @divExact(cfg.head_dim, 2);

    const kv_g_idx = b.blockId(.x);
    const batch_idx = b.blockId(.y);
    const split_idx = b.blockId(.z);
    const sg = b.subgroupId();
    const lane = b.laneId();
    const lane_i32 = lane.fromIndex(.i32);

    const kv_h = if (g_tiles == 1) kv_g_idx else kv_g_idx.div(g_tiles);
    const g_block = if (g_tiles == 1) b.index(0) else kv_g_idx.rem(g_tiles);
    const hq_base = kv_h.mul(G).add(g_block.mul(M_I64));
    const g_rem_idx = if (g_tiles == 1) b.index(g_tile_rows) else b.index(G).sub(g_block.mul(M_I64)).min(M_I64);

    const pos_i32 = if (cfg.pos_is_scalar)
        b.memrefLoad(pos_arg, .{})
    else
        b.memrefLoad(pos_arg, .{batch_idx});
    const k_total_idx = if (cfg.causal) pos_i32.toIndex().add(1).min(cfg.key_length) else b.index(cfg.key_length);
    const k_total_i32 = k_total_idx.fromIndex(.i32);

    const total_tiles = k_total_idx.add(BN - 1).div(BN);
    const tiles_per_split = if (fused) total_tiles else total_tiles.add(cfg.splits - 1).div(cfg.splits);
    const split_tile_start = if (fused) b.index(0) else split_idx.mul(tiles_per_split);
    const split_tile_end = if (fused) total_tiles else split_tile_start.add(tiles_per_split).min(total_tiles);

    const batch_i64 = batch_idx.fromIndex(.i64);
    const hq_base_i64 = hq_base.fromIndex(.i64);
    const kv_h_i64 = kv_h.fromIndex(.i64);

    const q_base_off = batch_i64.mul(cfg.query_heads * head_bytes).add(hq_base_i64.mul(head_bytes));
    const kv_base_off = batch_i64.mul(cfg.key_length * kv_seq_stride * elem_bytes).add(kv_h_i64.mul(head_bytes));

    const q_ptr = common.memrefPtrI64(b, q_arg).add(q_base_off);
    const k_ptr = common.memrefPtrI64(b, k_arg).add(kv_base_off);
    const v_ptr = common.memrefPtrI64(b, v_arg).add(kv_base_off);

    const td_q = b.ndDescTyped(q_ptr, &.{ M_I64, 16 }, cfg.dtype, .{
        .shape = &.{ .{ .dynamic = g_rem_idx.inner }, .{ .static = cfg.head_dim } },
        .strides = &.{ .{ .static = cfg.head_dim }, .{ .static = 1 } },
    });
    const td_k_u32 = common.ptrNdDesc2D(b, k_ptr, .{ 16, 8 }, .i32, cfg.key_length, d_u32, kv_seq_stride_u32);
    const td_v = common.ptrNdDesc2D(b, v_ptr, .{ 16, 16 }, cfg.dtype, cfg.key_length, cfg.head_dim, kv_seq_stride);

    var q_regs: [D_TILES]Value = undefined;
    inline for (0..D_TILES) |dt| {
        q_regs[dt] = td_q.load(.{ @as(i64, 0), @as(i64, @intCast(dt * 16)) }, .{
            .l1_hint = .cached,
            .l2_hint = .cached,
        });
    }

    const scale_log2e: f32 = @floatCast((1.0 / @sqrt(@as(f64, @floatFromInt(cfg.head_dim)))) * @as(f64, common.RCP_LN2));
    const scale_scalar = b.constant(.f32, scale_log2e);
    const scale_vec = b.splat(&.{M_I64}, .f32, scale_log2e);
    const mask_val_vec = b.splat(&.{M_I64}, .f32, common.MASK_VAL);

    // State carries per-lane partial `l_lane` (deferred row-sum: ZERO shuffles for `l` inside K loop!).
    const N_STATE = 2 + D_TILES;
    var init_state: [N_STATE]Value = undefined;
    init_state[0] = b.splat(&.{M_I64}, .f32, common.M_INIT);
    init_state[1] = b.splat(&.{M_I64}, .f32, 0.0);
    inline for (0..D_TILES) |dt| init_state[2 + dt] = b.splat(&.{M_I64}, .f32, 0.0);

    const full_tiles_end = k_total_idx.div(BN);
    // Partition [split_tile_start, split_tile_end) contiguously across SG_K subgroups
    // for sequential DRAM bursts and hardware stream-prefetcher friendliness.
    const sg_tile_start = if (SG_K == 1) split_tile_start else blk: {
        const split_tiles = split_tile_end.sub(split_tile_start);
        const tiles_per_sg = split_tiles.add(@as(i64, @intCast(SG_K)) - 1).div(@as(i64, @intCast(SG_K)));
        break :blk split_tile_start.add(sg.mul(tiles_per_sg));
    };
    const sg_tile_end = if (SG_K == 1) split_tile_end else blk: {
        const split_tiles = split_tile_end.sub(split_tile_start);
        const tiles_per_sg = split_tiles.add(@as(i64, @intCast(SG_K)) - 1).div(@as(i64, @intCast(SG_K)));
        break :blk sg_tile_start.add(tiles_per_sg).min(split_tile_end);
    };
    const sg_full_end = sg_tile_end.min(full_tiles_end);

    var loop1 = b.openFor(sg_tile_start, sg_full_end, 1, init_state);
    {
        const k_off = loop1.iv.mul(BN);
        const next_state = emitDecodeStep(
            b,
            cfg,
            M_ROWS,
            BN_TILES,
            D_TILES,
            false,
            k_off,
            lane_i32,
            k_total_i32,
            td_k_u32,
            td_v,
            q_regs,
            scale_scalar,
            scale_vec,
            mask_val_vec,
            loop1.carried,
        );
        loop1.yield(next_state);
    }

    const tail_start = sg_tile_start.max(sg_full_end);

    var loop2 = b.openFor(tail_start, sg_tile_end, 1, loop1.results);
    {
        const k_off = loop2.iv.mul(BN);
        const next_state = emitDecodeStep(
            b,
            cfg,
            M_ROWS,
            BN_TILES,
            D_TILES,
            true,
            k_off,
            lane_i32,
            k_total_i32,
            td_k_u32,
            td_v,
            q_regs,
            scale_scalar,
            scale_vec,
            mask_val_vec,
            loop2.carried,
        );
        loop2.yield(next_state);
    }

    // Single deferred row-sum reduction of `l_lane` across the 16 lanes!
    const sg_state = loop2.results;
    const sg_m_vec = sg_state[0];
    const sg_l_lane = sg_state[1];
    var sg_l_scalars: [M_ROWS]Value = undefined;
    inline for (0..M_ROWS) |r| {
        sg_l_scalars[r] = common.subgroupSumF32(sg_l_lane.extract(&.{@as(i64, @intCast(r))}));
    }
    const sg_l_vec = common.packVec(M_ROWS, b, .f32, sg_l_scalars);

    if (SG_K == 1) {
        emitDecodeWriteDirect(b, cfg, fused, exact_full_m, M_ROWS, D_TILES, batch_idx, hq_base, g_rem_idx, split_idx, lane, out_or_po, pm_opt, pl_opt, sg_m_vec, sg_l_vec, sg_state[2..]);
        return;
    }

    // WG-internal SLM reduction across SG_K subgroups.
    const slm_m = b.allocSlm(.f32, &.{ @intCast(SG_K), M_I64 });
    const slm_l = b.allocSlm(.f32, &.{ @intCast(SG_K), M_I64 });
    const slm_o = b.allocSlm(.f32, &.{ @intCast(SG_K), M_I64, cfg.head_dim });

    var lane0 = b.openIf(lane.eq(0));
    {
        inline for (0..M_ROWS) |r| {
            b.memrefStore(sg_m_vec.extract(&.{@as(i64, @intCast(r))}), slm_m, .{ sg, @as(i64, @intCast(r)) });
            b.memrefStore(sg_l_vec.extract(&.{@as(i64, @intCast(r))}), slm_l, .{ sg, @as(i64, @intCast(r)) });
        }
    }
    lane0.close();

    inline for (0..D_TILES) |dt| {
        const d_idx = lane.add(@as(i64, @intCast(dt * 16)));
        const o_vec = sg_state[2 + dt];
        inline for (0..M_ROWS) |r| {
            b.memrefStore(o_vec.extract(&.{@as(i64, @intCast(r))}), slm_o, .{ sg, @as(i64, @intCast(r)), d_idx });
        }
    }

    b.fence(.slm, .workgroup);
    b.barrier();

    var wg_m: [M_ROWS]Value = undefined;
    var wg_l: [M_ROWS]Value = undefined;
    var wg_w: [SG_K][M_ROWS]Value = undefined;

    inline for (0..M_ROWS) |r| {
        var m_max = b.memrefLoad(slm_m, .{ @as(i64, 0), @as(i64, @intCast(r)) });
        inline for (1..SG_K) |s| {
            m_max = m_max.max(b.memrefLoad(slm_m, .{ @as(i64, @intCast(s)), @as(i64, @intCast(r)) }));
        }
        wg_m[r] = m_max;

        var l_sum = b.constant(.f32, 0.0);
        inline for (0..SG_K) |s| {
            const ms = b.memrefLoad(slm_m, .{ @as(i64, @intCast(s)), @as(i64, @intCast(r)) });
            const ls = b.memrefLoad(slm_l, .{ @as(i64, @intCast(s)), @as(i64, @intCast(r)) });
            const w = common.fastExp2(b, ms.sub(m_max));
            wg_w[s][r] = w;
            l_sum = l_sum.add(w.mul(ls));
        }
        wg_l[r] = l_sum;
    }

    if (!fused) {
        var is_writer = b.openIf(sg.eq(0).bitAnd(lane.eq(0)));
        {
            inline for (0..M_ROWS) |r| {
                if (exact_full_m) {
                    const hq = hq_base.add(@as(i64, @intCast(r)));
                    b.memrefStore(wg_m[r], pm_opt.?, .{ batch_idx, hq, split_idx });
                    b.memrefStore(wg_l[r], pl_opt.?, .{ batch_idx, hq, split_idx });
                } else {
                    var r_ok = b.openIf(b.index(@intCast(r)).lt(g_rem_idx));
                    {
                        const hq = hq_base.add(@as(i64, @intCast(r)));
                        b.memrefStore(wg_m[r], pm_opt.?, .{ batch_idx, hq, split_idx });
                        b.memrefStore(wg_l[r], pl_opt.?, .{ batch_idx, hq, split_idx });
                    }
                    r_ok.close();
                }
            }
        }
        is_writer.close();
    }

    const d_chunks_per_sg: usize = (D_TILES + SG_K - 1) / SG_K;
    inline for (0..d_chunks_per_sg) |c| {
        const dt_idx = sg.add(@as(i64, @intCast(c * SG_K)));
        var dt_ok = b.openIf(dt_idx.lt(@as(i64, @intCast(D_TILES))));
        {
            const d_idx = dt_idx.mul(16).add(lane);
            inline for (0..M_ROWS) |r| {
                const emit_store = struct {
                    fn run(
                        b_: *B,
                        cfg_: DecodeConfig,
                        wg_w_: [SG_K][M_ROWS]Value,
                        wg_l_: [M_ROWS]Value,
                        slm_o_: Value,
                        out_or_po_: Value,
                        batch_idx_: Value,
                        hq_base_: Value,
                        split_idx_: Value,
                        d_idx_: Value,
                    ) void {
                        var o_acc = wg_w_[0][r].mul(b_.memrefLoad(slm_o_, .{ @as(i64, 0), @as(i64, @intCast(r)), d_idx_ }));
                        inline for (1..SG_K) |s| {
                            o_acc = o_acc.add(wg_w_[s][r].mul(b_.memrefLoad(slm_o_, .{ @as(i64, @intCast(s)), @as(i64, @intCast(r)), d_idx_ })));
                        }
                        const hq = hq_base_.add(@as(i64, @intCast(r)));
                        if (fused) {
                            const out_val = common.fastDiv(b_, o_acc, wg_l_[r]).to(cfg_.dtype);
                            b_.memrefStore(out_val, out_or_po_, .{ batch_idx_, @as(i64, 0), hq, d_idx_ });
                        } else {
                            b_.memrefStore(o_acc, out_or_po_, .{ batch_idx_, hq, split_idx_, d_idx_ });
                        }
                    }
                }.run;
                if (exact_full_m) {
                    emit_store(b, cfg, wg_w, wg_l, slm_o, out_or_po, batch_idx, hq_base, split_idx, d_idx);
                } else {
                    var r_ok = b.openIf(b.index(@intCast(r)).lt(g_rem_idx));
                    emit_store(b, cfg, wg_w, wg_l, slm_o, out_or_po, batch_idx, hq_base, split_idx, d_idx);
                    r_ok.close();
                }
            }
        }
        dt_ok.close();
    }
}

fn emitDecodeWriteDirect(
    b: *B,
    cfg: DecodeConfig,
    comptime fused: bool,
    exact_full_m: bool,
    comptime M_ROWS: usize,
    comptime D_TILES: usize,
    batch_idx: Value,
    hq_base: Value,
    g_rem_idx: Value,
    split_idx: Value,
    lane: Value,
    out_or_po: Value,
    pm_opt: ?Value,
    pl_opt: ?Value,
    m_vec: Value,
    l_vec: Value,
    o_vecs: []const Value,
) void {
    const M_I64: i64 = @intCast(M_ROWS);
    if (!fused) {
        var l0 = b.openIf(lane.eq(0));
        {
            inline for (0..M_ROWS) |r| {
                if (exact_full_m) {
                    const hq = hq_base.add(@as(i64, @intCast(r)));
                    b.memrefStore(m_vec.extract(&.{@as(i64, @intCast(r))}), pm_opt.?, .{ batch_idx, hq, split_idx });
                    b.memrefStore(l_vec.extract(&.{@as(i64, @intCast(r))}), pl_opt.?, .{ batch_idx, hq, split_idx });
                } else {
                    var r_ok = b.openIf(b.index(@intCast(r)).lt(g_rem_idx));
                    {
                        const hq = hq_base.add(@as(i64, @intCast(r)));
                        b.memrefStore(m_vec.extract(&.{@as(i64, @intCast(r))}), pm_opt.?, .{ batch_idx, hq, split_idx });
                        b.memrefStore(l_vec.extract(&.{@as(i64, @intCast(r))}), pl_opt.?, .{ batch_idx, hq, split_idx });
                    }
                    r_ok.close();
                }
            }
        }
        l0.close();
    }
    const one_vec = b.splat(&.{M_I64}, .f32, 1.0);
    const inv_l = if (fused) common.fastDiv(b, one_vec, l_vec) else undefined;
    inline for (0..D_TILES) |dt| {
        const d_idx = lane.add(@as(i64, @intCast(dt * 16)));
        const o_v = if (fused) o_vecs[dt].mul(inv_l).to(cfg.dtype) else o_vecs[dt];
        inline for (0..M_ROWS) |r| {
            if (exact_full_m) {
                const hq = hq_base.add(@as(i64, @intCast(r)));
                if (fused) {
                    b.memrefStore(o_v.extract(&.{@as(i64, @intCast(r))}), out_or_po, .{ batch_idx, @as(i64, 0), hq, d_idx });
                } else {
                    b.memrefStore(o_v.extract(&.{@as(i64, @intCast(r))}), out_or_po, .{ batch_idx, hq, split_idx, d_idx });
                }
            } else {
                var r_ok = b.openIf(b.index(@intCast(r)).lt(g_rem_idx));
                {
                    const hq = hq_base.add(@as(i64, @intCast(r)));
                    if (fused) {
                        b.memrefStore(o_v.extract(&.{@as(i64, @intCast(r))}), out_or_po, .{ batch_idx, @as(i64, 0), hq, d_idx });
                    } else {
                        b.memrefStore(o_v.extract(&.{@as(i64, @intCast(r))}), out_or_po, .{ batch_idx, hq, split_idx, d_idx });
                    }
                }
                r_ok.close();
            }
        }
    }
}

fn emitDecodeStep(
    b: *B,
    cfg: DecodeConfig,
    comptime M_ROWS: usize,
    comptime BN_TILES: usize,
    comptime D_TILES: usize,
    comptime apply_mask: bool,
    k_off: Value,
    lane_i32: Value,
    k_total_i32: Value,
    td_k_u32: Value,
    td_v: Value,
    q_regs: [D_TILES]Value,
    scale_scalar: Value,
    scale_vec: Value,
    mask_val_vec: Value,
    state: [2 + D_TILES]Value,
) [2 + D_TILES]Value {
    const M_I64: i64 = @intCast(M_ROWS);
    var s_tiles: [BN_TILES]Value = undefined;
    const zero_s = b.splat(&.{M_I64}, .f32, 0.0);
    inline for (0..BN_TILES) |nt| s_tiles[nt] = zero_s;

    inline for (0..D_TILES) |dt| {
        var k_cur: [BN_TILES]Value = undefined;
        inline for (0..BN_TILES) |nt| {
            const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
            k_cur[nt] = td_k_u32.load(.{ ko, @as(i64, @intCast(dt * 8)) }, .{
                .transpose = &.{ 1, 0 },
                .l1_hint = .cached,
                .l2_hint = .cached,
            }).bitCast(cfg.dtype);
        }
        inline for (0..BN_TILES) |nt| {
            s_tiles[nt] = b.dpas(q_regs[dt], k_cur[nt], s_tiles[nt], .{});
        }
    }

    if (apply_mask) {
        const k_off_i32 = k_off.fromIndex(.i32);
        inline for (0..BN_TILES) |nt| {
            const k_idx = k_off_i32.add(lane_i32).add(@as(i32, @intCast(nt * 16)));
            const keep = k_idx.lt(k_total_i32);
            s_tiles[nt] = common.selectVal(b, keep, s_tiles[nt], mask_val_vec);
        }
    }

    const m_prev = state[0];
    const l_prev = state[1];

    var s_max_vec = s_tiles[0];
    inline for (1..BN_TILES) |nt| s_max_vec = s_max_vec.max(s_tiles[nt]);

    var m_new_scalars: [M_ROWS]Value = undefined;
    inline for (0..M_ROWS) |r| {
        const rmax = common.subgroupMaxF32(s_max_vec.extract(&.{@as(i64, @intCast(r))})).mul(scale_scalar);
        m_new_scalars[r] = m_prev.extract(&.{@as(i64, @intCast(r))}).max(rmax);
    }
    const m_new = common.packVec(M_ROWS, b, .f32, m_new_scalars);
    const alpha = common.fastExp2(b, m_prev.sub(m_new));
    const neg_m_new = m_new.neg();

    var p_tiles: [BN_TILES]Value = undefined;
    var p_sum_vec = b.splat(&.{M_I64}, .f32, 0.0);
    inline for (0..BN_TILES) |nt| {
        const p_f32 = common.fastExp2(b, s_tiles[nt].fma(scale_vec, neg_m_new));
        p_sum_vec = if (nt == 0) p_f32 else p_sum_vec.add(p_f32);
        p_tiles[nt] = p_f32.to(cfg.dtype);
    }

    // Deferred row-sum: NO shuffleXor inside the K loop!
    const l_new = l_prev.fma(alpha, p_sum_vec);

    var next_state: [2 + D_TILES]Value = undefined;
    next_state[0] = m_new;
    next_state[1] = l_new;

    const D_PAIRS: usize = D_TILES / 2;
    inline for (0..D_PAIRS) |dp| {
        const dt0: usize = dp * 2;
        const dt1: usize = dp * 2 + 1;
        next_state[2 + dt0] = state[2 + dt0].mul(alpha);
        next_state[2 + dt1] = state[2 + dt1].mul(alpha);
        inline for (0..BN_TILES) |nt| {
            const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
            const v0 = td_v.load(.{ ko, @as(i64, @intCast(dt0 * 16)) }, .{ .packed_ = true, .l1_hint = .cached, .l2_hint = .cached });
            const v1 = td_v.load(.{ ko, @as(i64, @intCast(dt1 * 16)) }, .{ .packed_ = true, .l1_hint = .cached, .l2_hint = .cached });
            next_state[2 + dt0] = b.dpas(p_tiles[nt], v0, next_state[2 + dt0], .{});
            next_state[2 + dt1] = b.dpas(p_tiles[nt], v1, next_state[2 + dt1], .{});
        }
    }

    return next_state;
}

fn runDecodeMerge(b: *B, cfg: MergeConfig) xe.FinishError!void {
    const a = DecodeMerge.args(b);

    const hq = b.blockId(.x);
    const batch_idx = b.blockId(.y);
    const d_idx = b.threadId(.x);

    var max_loop = b.openFor(0, cfg.splits, 1, .{b.constant(.f32, common.M_INIT)});
    {
        const ms = b.memrefLoad(a.partials_m, .{ batch_idx, hq, max_loop.iv });
        max_loop.yield(.{max_loop.carried[0].max(ms)});
    }
    const m_global = max_loop.results[0];

    var sum_loop = b.openFor(0, cfg.splits, 1, .{ b.constant(.f32, 0.0), b.constant(.f32, 0.0) });
    {
        const s = sum_loop.iv;
        const ms = b.memrefLoad(a.partials_m, .{ batch_idx, hq, s });
        const ls = b.memrefLoad(a.partials_l, .{ batch_idx, hq, s });
        const os = b.memrefLoad(a.partials_o, .{ batch_idx, hq, s, d_idx });
        const w = common.fastExp2(b, ms.sub(m_global));
        sum_loop.yield(.{
            sum_loop.carried[0].add(w.mul(ls)),
            sum_loop.carried[1].add(w.mul(os)),
        });
    }

    const out_val = common.fastDiv(b, sum_loop.results[1], sum_loop.results[0]).to(cfg.dtype);
    b.memrefStore(out_val, a.out, .{ batch_idx, @as(i64, 0), hq, d_idx });
}

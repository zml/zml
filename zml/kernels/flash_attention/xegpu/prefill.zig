const std = @import("std");

const zml = @import("zml/core");
const common = @import("common.zig");
const xe = common.xe;
const B = common.B;
const Value = common.Value;

pub const PrefillConfig = struct {
    batch: i64,
    query_length: i64,
    key_length: i64,
    query_heads: i64,
    kv_heads: i64,
    head_dim: i64,
    dtype: xe.DType,
    causal: bool,
    /// True when `positions` is a rank-0 scalar memref (avoids broadcast kernel launch).
    pos_is_scalar: bool = false,
    /// Query rows owned by one subgroup (8 or 16).
    bm_sg: i64 = 8,
    /// Subgroups per workgroup along query sequence.
    sg_m: i64 = 4,
    /// Subgroups per workgroup along GQA query heads sharing the same KV head (divides G = Hq / Hkv).
    sg_g: i64 = 4,
    /// Keys processed per K-loop step (16, 32, or 64).
    bn: i64 = 32,
    /// Keep Q fragments pinned in registers across the K loop.
    pin_q: bool = true,
    /// Cooperative 1-stage overlapped L1 prefetch of K and V (guarded by k_limit).
    prefetch: bool = true,
};

pub const Prefill = xe.Kernel(PrefillConfig, .{
    .name = "flash_attention_xegpu_prefill",
    .inputs = &.{ "q", "k", "v", "positions" },
    .outputs = &.{"out"},
    .run = runPrefill,
});

fn runPrefill(b: *B, cfg: PrefillConfig) xe.FinishError!void {
    const d_tiles: i64 = @divExact(cfg.head_dim, 16);
    const m_tiles: i64 = @divExact(cfg.bm_sg, 8);
    const bn_tiles: i64 = @divExact(cfg.bn, 16);

    inline for (.{ 1, 2 }) |mt| {
        if (m_tiles == mt) {
            inline for (.{ 1, 2, 4 }) |bnt| {
                if (bn_tiles == bnt) {
                    inline for (.{ 2, 4, 6, 8, 10, 12, 16 }) |dt| {
                        if (d_tiles == dt) {
                            return runPrefillImpl(b, cfg, mt, bnt, dt);
                        }
                    }
                }
            }
        }
    }
    std.debug.panic("flash_attention_xegpu_prefill: unsupported tile config bm_sg={d} bn={d} head_dim={d}", .{ cfg.bm_sg, cfg.bn, cfg.head_dim });
}

fn runPrefillImpl(
    b: *B,
    cfg: PrefillConfig,
    comptime M_TILES: usize,
    comptime BN_TILES: usize,
    comptime D_TILES: usize,
) xe.FinishError!void {
    const a = Prefill.args(b);

    const BM_SG: i64 = M_TILES * 8;
    const BN: i64 = BN_TILES * 16;
    const BM_WG: i64 = cfg.sg_m * BM_SG;
    const G: i64 = @divExact(cfg.query_heads, cfg.kv_heads);
    const g_groups: i64 = @divExact(G, cfg.sg_g);
    const total_sgs: i64 = cfg.sg_m * cfg.sg_g;
    const q_blocks: i64 = @divTrunc(cfg.query_length + BM_WG - 1, BM_WG);
    const elem_bytes: i64 = common.elemByteSize(cfg.dtype);
    const head_bytes: i64 = cfg.head_dim * elem_bytes;
    const q_seq_stride: i64 = cfg.query_heads * cfg.head_dim;
    const kv_seq_stride: i64 = cfg.kv_heads * cfg.head_dim;
    const kv_seq_stride_u32: i64 = @divExact(kv_seq_stride, 2);
    const d_u32: i64 = @divExact(cfg.head_dim, 2);

    // Reverse Q-block scheduling for causal attention so the heaviest blocks launch first.
    const raw_q_block = b.blockId(.x);
    const q_block = if (cfg.causal and q_blocks > 1)
        b.index(q_blocks - 1).sub(raw_q_block)
    else
        raw_q_block;

    const kv_g_block = b.blockId(.y);
    const batch_idx = b.blockId(.z);
    const sg = b.subgroupId();
    const lane = b.laneId();
    const lane_i32 = lane.fromIndex(.i32);

    const kv_h = if (g_groups == 1) kv_g_block else kv_g_block.div(g_groups);
    const g_outer = if (g_groups == 1) b.index(0) else kv_g_block.rem(g_groups);

    const sg_g_id = if (cfg.sg_g == 1) b.index(0) else sg.rem(cfg.sg_g);
    const sg_m_id = if (cfg.sg_g == 1) sg else sg.div(cfg.sg_g);

    const hq = kv_h.mul(G).add(g_outer.mul(cfg.sg_g)).add(sg_g_id);
    const q_start = q_block.mul(BM_WG).add(sg_m_id.mul(BM_SG));

    var in_bounds = b.openIf(q_start.lt(cfg.query_length));
    {
        const pos_i32 = if (cfg.pos_is_scalar)
            b.memrefLoad(a.positions, .{})
        else
            b.memrefLoad(a.positions, .{batch_idx});
        const pos_idx = pos_i32.toIndex();

        const lk_idx = b.index(cfg.key_length);
        const k_limit = if (cfg.causal) blk: {
            const q_last = q_start.add(BM_SG - 1).min(cfg.query_length - 1);
            break :blk pos_idx.add(q_last).add(1).min(lk_idx);
        } else lk_idx;

        const k_full_limit = if (cfg.causal)
            pos_idx.add(q_start).add(1).min(lk_idx)
        else
            lk_idx;
        const k_full_tiles_end = k_full_limit.div(BN).mul(BN);

        const batch_i64 = batch_idx.fromIndex(.i64);
        const hq_i64 = hq.fromIndex(.i64);
        const kv_h_i64 = kv_h.fromIndex(.i64);

        const q_base_off = batch_i64.mul(cfg.query_length * q_seq_stride * elem_bytes).add(hq_i64.mul(head_bytes));
        const kv_base_off = batch_i64.mul(cfg.key_length * kv_seq_stride * elem_bytes).add(kv_h_i64.mul(head_bytes));

        const q_ptr = common.memrefPtrI64(b, a.q).add(q_base_off);
        const o_ptr = common.memrefPtrI64(b, a.out).add(q_base_off);
        const k_ptr = common.memrefPtrI64(b, a.k).add(kv_base_off);
        const v_ptr = common.memrefPtrI64(b, a.v).add(kv_base_off);

        const td_q = common.ptrNdDesc2D(b, q_ptr, .{ 8, 16 }, cfg.dtype, cfg.query_length, cfg.head_dim, q_seq_stride);
        const td_o = common.ptrNdDesc2D(b, o_ptr, .{ 8, 16 }, cfg.dtype, cfg.query_length, cfg.head_dim, q_seq_stride);
        const td_k_u32 = common.ptrNdDesc2D(b, k_ptr, .{ 16, 8 }, .i32, cfg.key_length, d_u32, kv_seq_stride_u32);
        const td_v = common.ptrNdDesc2D(b, v_ptr, .{ 16, 16 }, cfg.dtype, cfg.key_length, cfg.head_dim, kv_seq_stride);

        var q_regs: [M_TILES][D_TILES]Value = undefined;
        inline for (0..M_TILES) |mt| {
            const q_row = if (mt == 0) q_start else q_start.add(@as(i64, @intCast(mt * 8)));
            inline for (0..D_TILES) |dt| {
                if (cfg.pin_q) {
                    q_regs[mt][dt] = td_q.load(.{ q_row, @as(i64, @intCast(dt * 16)) }, .{
                        .l1_hint = .cached,
                        .l2_hint = .cached,
                    });
                } else {
                    td_q.prefetch(.{ q_row, @as(i64, @intCast(dt * 16)) }, .{
                        .l1_hint = .cached,
                        .l2_hint = .cached,
                    });
                }
            }
        }

        const scale_log2e: f32 = @floatCast((1.0 / @sqrt(@as(f64, @floatFromInt(cfg.head_dim)))) * @as(f64, common.RCP_LN2));
        const scale_scalar = b.constant(.f32, scale_log2e);
        const scale_vec = b.splat(&.{8}, .f32, scale_log2e);
        const mask_val_vec = b.splat(&.{8}, .f32, common.MASK_VAL);

        var row_k_limits: [M_TILES]Value = undefined;
        inline for (0..M_TILES) |mt| {
            const q_row_i32 = q_start.add(@as(i64, @intCast(mt * 8))).fromIndex(.i32);
            row_k_limits[mt] = common.makeRowKLimitVec(b, q_row_i32, pos_i32, cfg.key_length, cfg.causal);
        }

        // Initial cooperative prefetch of K[0] into shared L1.
        if (cfg.prefetch) {
            emitPrefetchK(b, td_k_u32, b.index(0), sg, total_sgs, BN_TILES, D_TILES);
        }

        // State carries per-lane partial `l_lane` (deferred row-sum: ZERO shuffles for `l` inside the K loop!).
        const N_STATE = M_TILES * (2 + D_TILES);
        var init_state: [N_STATE]Value = undefined;
        const m_init = b.splat(&.{8}, .f32, common.M_INIT);
        const l_init = b.splat(&.{8}, .f32, 0.0);
        const o_init = b.splat(&.{8}, .f32, 0.0);
        inline for (0..M_TILES) |mt| {
            init_state[mt] = m_init;
            init_state[M_TILES + mt] = l_init;
            inline for (0..D_TILES) |dt| {
                init_state[2 * M_TILES + mt * D_TILES + dt] = o_init;
            }
        }

        // Loop 1: Interior full tiles (ZERO masking!).
        var loop1 = b.openFor(0, k_full_tiles_end, BN, init_state);
        {
            const next_state = emitPrefillStep(
                b,
                cfg,
                M_TILES,
                BN_TILES,
                D_TILES,
                false,
                loop1.iv,
                k_limit,
                q_start,
                sg,
                total_sgs,
                lane_i32,
                td_q,
                td_k_u32,
                td_v,
                q_regs,
                scale_scalar,
                scale_vec,
                mask_val_vec,
                row_k_limits,
                loop1.carried,
            );
            loop1.yield(next_state);
        }

        // Loop 2: Boundary / tail tiles (causal + key_length mask).
        var loop2 = b.openFor(k_full_tiles_end, k_limit, BN, loop1.results);
        {
            const next_state = emitPrefillStep(
                b,
                cfg,
                M_TILES,
                BN_TILES,
                D_TILES,
                true,
                loop2.iv,
                k_limit,
                q_start,
                sg,
                total_sgs,
                lane_i32,
                td_q,
                td_k_u32,
                td_v,
                q_regs,
                scale_scalar,
                scale_vec,
                mask_val_vec,
                row_k_limits,
                loop2.carried,
            );
            loop2.yield(next_state);
        }

        // Deferred single row-sum reduction of `l_lane` across the 16 lanes, then normalize & 2D store!
        const final_state = loop2.results;
        const one_vec = b.splat(&.{8}, .f32, 1.0);
        inline for (0..M_TILES) |mt| {
            const l_lane = final_state[M_TILES + mt];
            var l_total_scalars: [8]Value = undefined;
            inline for (0..8) |r| {
                l_total_scalars[r] = common.subgroupSumF32(l_lane.extract(&.{@as(i64, @intCast(r))}));
            }
            const l_vec = common.packVec8(b, .f32, l_total_scalars);
            const inv_l = common.fastDiv(b, one_vec, l_vec);
            const q_row = if (mt == 0) q_start else q_start.add(@as(i64, @intCast(mt * 8)));
            inline for (0..D_TILES) |dt| {
                const o_val = final_state[2 * M_TILES + mt * D_TILES + dt].mul(inv_l).to(cfg.dtype);
                td_o.store(o_val, .{ q_row, @as(i64, @intCast(dt * 16)) }, .{
                    .l1_hint = .write_back,
                    .l2_hint = .write_back,
                });
            }
        }
    }
    in_bounds.close();
}

fn emitPrefetchK(
    b: *B,
    td_k_u32: Value,
    k_off: Value,
    sg: Value,
    total_sgs: i64,
    comptime BN_TILES: usize,
    comptime D_TILES: usize,
) void {
    const total_chunks: usize = BN_TILES * D_TILES;
    if (total_sgs <= 1) {
        inline for (0..BN_TILES) |nt| {
            const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
            inline for (0..D_TILES) |dt| {
                td_k_u32.prefetch(.{ ko, @as(i64, @intCast(dt * 8)) }, .{ .l1_hint = .cached, .l2_hint = .cached });
            }
        }
        return;
    }

    const sg_u: usize = @intCast(total_sgs);
    const chunks_per_sg: usize = (total_chunks + sg_u - 1) / sg_u;
    for (0..chunks_per_sg) |c| {
        const chunk_idx = sg.add(@as(i64, @intCast(c * sg_u)));
        var pf_if = b.openIf(chunk_idx.lt(@as(i64, @intCast(total_chunks))));
        {
            const nt = chunk_idx.div(@as(i64, @intCast(D_TILES)));
            const dt = chunk_idx.rem(@as(i64, @intCast(D_TILES)));
            const ko = k_off.add(nt.mul(16));
            td_k_u32.prefetch(.{ ko, dt.mul(8) }, .{ .l1_hint = .cached, .l2_hint = .cached });
        }
        pf_if.close();
    }
}

fn emitPrefetchV(
    b: *B,
    td_v: Value,
    k_off: Value,
    sg: Value,
    total_sgs: i64,
    comptime BN_TILES: usize,
    comptime D_TILES: usize,
) void {
    const total_chunks: usize = BN_TILES * D_TILES;
    if (total_sgs <= 1) {
        inline for (0..BN_TILES) |nt| {
            const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
            inline for (0..D_TILES) |dt| {
                td_v.prefetch(.{ ko, @as(i64, @intCast(dt * 16)) }, .{ .l1_hint = .cached, .l2_hint = .cached });
            }
        }
        return;
    }

    const sg_u: usize = @intCast(total_sgs);
    const chunks_per_sg: usize = (total_chunks + sg_u - 1) / sg_u;
    for (0..chunks_per_sg) |c| {
        const chunk_idx = sg.add(@as(i64, @intCast(c * sg_u)));
        var pf_if = b.openIf(chunk_idx.lt(@as(i64, @intCast(total_chunks))));
        {
            const nt = chunk_idx.div(@as(i64, @intCast(D_TILES)));
            const dt = chunk_idx.rem(@as(i64, @intCast(D_TILES)));
            const ko = k_off.add(nt.mul(16));
            td_v.prefetch(.{ ko, dt.mul(16) }, .{ .l1_hint = .cached, .l2_hint = .cached });
        }
        pf_if.close();
    }
}

fn emitPrefillStep(
    b: *B,
    cfg: PrefillConfig,
    comptime M_TILES: usize,
    comptime BN_TILES: usize,
    comptime D_TILES: usize,
    comptime apply_mask: bool,
    k_off: Value,
    k_limit: Value,
    q_start: Value,
    sg: Value,
    total_sgs: i64,
    lane_i32: Value,
    td_q: Value,
    td_k_u32: Value,
    td_v: Value,
    q_regs: [M_TILES][D_TILES]Value,
    scale_scalar: Value,
    scale_vec: Value,
    mask_val_vec: Value,
    row_k_limits: [M_TILES]Value,
    state: [M_TILES * (2 + D_TILES)]Value,
) [M_TILES * (2 + D_TILES)]Value {
    const BN: i64 = BN_TILES * 16;

    // 0. Overlap V[k_off] prefetch into shared L1 with GEMM 1!
    if (cfg.prefetch) {
        emitPrefetchV(b, td_v, k_off, sg, total_sgs, BN_TILES, D_TILES);
    }

    // 1. GEMM 1: S = Q @ K^T (issue all BN_TILES K loads back-to-back per D tile before DPAS!).
    var s_tiles: [M_TILES][BN_TILES]Value = undefined;
    const zero_s = b.splat(&.{8}, .f32, 0.0);
    inline for (0..M_TILES) |mt| {
        inline for (0..BN_TILES) |nt| {
            s_tiles[mt][nt] = zero_s;
        }
    }

    inline for (0..D_TILES) |dt| {
        var q_cur: [M_TILES]Value = undefined;
        inline for (0..M_TILES) |mt| {
            if (cfg.pin_q) {
                q_cur[mt] = q_regs[mt][dt];
            } else {
                const q_row = if (mt == 0) q_start else q_start.add(@as(i64, @intCast(mt * 8)));
                q_cur[mt] = td_q.load(.{ q_row, @as(i64, @intCast(dt * 16)) }, .{
                    .l1_hint = .cached,
                    .l2_hint = .cached,
                });
            }
        }
        // Load K in pairs of at most 2 tiles to hide L1 latency without exceeding GRF budget at BN=64.
        const NT_CHUNK: usize = @min(BN_TILES, 2);
        const NT_GROUPS: usize = BN_TILES / NT_CHUNK;
        inline for (0..NT_GROUPS) |ng| {
            var k_cur: [NT_CHUNK]Value = undefined;
            inline for (0..NT_CHUNK) |c| {
                const nt = ng * NT_CHUNK + c;
                const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
                k_cur[c] = td_k_u32.load(.{ ko, @as(i64, @intCast(dt * 8)) }, .{
                    .transpose = &.{ 1, 0 },
                    .l1_hint = .cached,
                    .l2_hint = .cached,
                }).bitCast(cfg.dtype);
            }
            inline for (0..NT_CHUNK) |c| {
                const nt = ng * NT_CHUNK + c;
                inline for (0..M_TILES) |mt| {
                    s_tiles[mt][nt] = b.dpas(q_cur[mt], k_cur[c], s_tiles[mt][nt], .{});
                }
            }
        }
    }

    // 2. Apply causal / tail mask (boundary loop only) and online softmax with deferred row-sum!
    if (apply_mask) {
        const k_off_i32 = k_off.fromIndex(.i32);
        inline for (0..BN_TILES) |nt| {
            const k_idx_vec = k_off_i32.add(lane_i32).add(@as(i32, @intCast(nt * 16))).broadcast(&.{8});
            inline for (0..M_TILES) |mt| {
                const keep = k_idx_vec.le(row_k_limits[mt]);
                s_tiles[mt][nt] = common.selectVal(b, keep, s_tiles[mt][nt], mask_val_vec);
            }
        }
    }

    var next_state = state;
    var p_tiles: [M_TILES][BN_TILES]Value = undefined;
    var alphas: [M_TILES]Value = undefined;

    inline for (0..M_TILES) |mt| {
        const m_prev = state[mt];
        const l_prev = state[M_TILES + mt];

        var s_max_vec = s_tiles[mt][0];
        inline for (1..BN_TILES) |nt| {
            s_max_vec = s_max_vec.max(s_tiles[mt][nt]);
        }

        var m_new_scalars: [8]Value = undefined;
        inline for (0..8) |r| {
            const rmax = common.subgroupMaxF32(s_max_vec.extract(&.{@as(i64, @intCast(r))})).mul(scale_scalar);
            m_new_scalars[r] = m_prev.extract(&.{@as(i64, @intCast(r))}).max(rmax);
        }
        const m_new = common.packVec8(b, .f32, m_new_scalars);
        const alpha = common.fastExp2(b, m_prev.sub(m_new));
        alphas[mt] = alpha;

        const neg_m_new = m_new.neg();
        var p_sum_vec = b.splat(&.{8}, .f32, 0.0);
        inline for (0..BN_TILES) |nt| {
            const p_f32 = common.fastExp2(b, s_tiles[mt][nt].fma(scale_vec, neg_m_new));
            p_sum_vec = if (nt == 0) p_f32 else p_sum_vec.add(p_f32);
            p_tiles[mt][nt] = p_f32.to(cfg.dtype);
        }

        // Deferred row-sum: NO shuffleXor needed here! Just 1 FMA per lane!
        const l_new = l_prev.fma(alpha, p_sum_vec);
        next_state[mt] = m_new;
        next_state[M_TILES + mt] = l_new;
    }

    // 3. Overlap K[k_off + BN] prefetch into shared L1 with GEMM 2 (guarded by k_limit)!
    if (cfg.prefetch) {
        const next_k = k_off.add(BN);
        var pf_k_if = b.openIf(next_k.lt(k_limit));
        {
            emitPrefetchK(b, td_k_u32, next_k, sg, total_sgs, BN_TILES, D_TILES);
        }
        pf_k_if.close();
    }

    // 4. GEMM 2: O = O * alpha + P @ V with V sub-tiling (32-wide D pairs + fused O rescale!).
    const D_PAIRS: usize = D_TILES / 2;
    inline for (0..D_PAIRS) |dp| {
        const dt0: usize = dp * 2;
        const dt1: usize = dp * 2 + 1;

        inline for (0..M_TILES) |mt| {
            next_state[2 * M_TILES + mt * D_TILES + dt0] = state[2 * M_TILES + mt * D_TILES + dt0].mul(alphas[mt]);
            next_state[2 * M_TILES + mt * D_TILES + dt1] = state[2 * M_TILES + mt * D_TILES + dt1].mul(alphas[mt]);
        }

        inline for (0..BN_TILES) |nt| {
            const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
            const v0 = td_v.load(.{ ko, @as(i64, @intCast(dt0 * 16)) }, .{
                .packed_ = true,
                .l1_hint = .cached,
                .l2_hint = .cached,
            });
            const v1 = td_v.load(.{ ko, @as(i64, @intCast(dt1 * 16)) }, .{
                .packed_ = true,
                .l1_hint = .cached,
                .l2_hint = .cached,
            });
            inline for (0..M_TILES) |mt| {
                const idx0 = 2 * M_TILES + mt * D_TILES + dt0;
                const idx1 = 2 * M_TILES + mt * D_TILES + dt1;
                next_state[idx0] = b.dpas(p_tiles[mt][nt], v0, next_state[idx0], .{});
                next_state[idx1] = b.dpas(p_tiles[mt][nt], v1, next_state[idx1], .{});
            }
        }
    }

    return next_state;
}

// =============================================================================
// Split-D Prefill for wide head dimensions (head_dim = 256 -> SG_D=2, 512 -> SG_D=4)
// Pinned Q (D_SUB <= 128), BN = 64, double-buffered SLM (1 barrier per 64 keys!),
// deferred row-sum reduction, and 1-stage overlapped K/V L1 prefetch!
// =============================================================================

pub const PrefillSplitDConfig = struct {
    batch: i64,
    query_length: i64,
    key_length: i64,
    query_heads: i64,
    kv_heads: i64,
    head_dim: i64,
    dtype: xe.DType,
    causal: bool,
    pos_is_scalar: bool = false,
    sg_d: i64 = 2,
    sg_m: i64 = 2,
    sg_g: i64 = 4,
    bn: i64 = 64,
    pin_q: bool = false,
    prefetch: bool = true,
};

pub const PrefillSplitD = xe.Kernel(PrefillSplitDConfig, .{
    .name = "flash_attention_xegpu_prefill_splitd",
    .inputs = &.{ "q", "k", "v", "positions" },
    .outputs = &.{"out"},
    .run = runPrefillSplitD,
});

fn runPrefillSplitD(b: *B, cfg: PrefillSplitDConfig) xe.FinishError!void {
    const d_sub: i64 = @divExact(cfg.head_dim, cfg.sg_d);
    const d_tiles_sub: i64 = @divExact(d_sub, 16);
    const bn_tiles: i64 = @divExact(cfg.bn, 16);
    const mg_groups: i64 = cfg.sg_m * cfg.sg_g;

    inline for (.{ 2, 4 }) |sgd| {
        if (cfg.sg_d == sgd) {
            inline for (.{ 1, 2, 4, 8, 16 }) |mgg| {
                if (mg_groups == mgg) {
                    inline for (.{ 1, 2, 4 }) |bnt| {
                        if (bn_tiles == bnt) {
                            inline for (.{ 4, 6, 8 }) |dt| {
                                if (d_tiles_sub == dt) {
                                    return runPrefillSplitDImpl(b, cfg, sgd, mgg, bnt, dt);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    std.debug.panic("flash_attention_xegpu_prefill_splitd: unsupported config sg_d={d} sg_m={d} sg_g={d} bn={d} head_dim={d}", .{ cfg.sg_d, cfg.sg_m, cfg.sg_g, cfg.bn, cfg.head_dim });
}

fn runPrefillSplitDImpl(
    b: *B,
    cfg: PrefillSplitDConfig,
    comptime SG_D: usize,
    comptime MG_GROUPS: usize,
    comptime BN_TILES: usize,
    comptime D_TILES_SUB: usize,
) xe.FinishError!void {
    const a = PrefillSplitD.args(b);

    const BM_SG: i64 = 8;
    const BM_WG: i64 = cfg.sg_m * BM_SG;
    const BN: i64 = BN_TILES * 16;
    const D_SUB: i64 = D_TILES_SUB * 16;
    const G: i64 = @divExact(cfg.query_heads, cfg.kv_heads);
    const g_groups: i64 = @divExact(G, cfg.sg_g);
    const total_sgs: i64 = @intCast(MG_GROUPS * SG_D);
    const q_blocks: i64 = @divTrunc(cfg.query_length + BM_WG - 1, BM_WG);
    const elem_bytes: i64 = common.elemByteSize(cfg.dtype);
    const head_bytes: i64 = cfg.head_dim * elem_bytes;
    const q_seq_stride: i64 = cfg.query_heads * cfg.head_dim;
    const kv_seq_stride: i64 = cfg.kv_heads * cfg.head_dim;
    const kv_seq_stride_u32: i64 = @divExact(kv_seq_stride, 2);
    const d_u32: i64 = @divExact(cfg.head_dim, 2);

    const raw_q_block = b.blockId(.x);
    const q_block = if (cfg.causal and q_blocks > 1)
        b.index(q_blocks - 1).sub(raw_q_block)
    else
        raw_q_block;
    const kv_g_block = b.blockId(.y);
    const batch_idx = b.blockId(.z);
    const sg = b.subgroupId();
    const lane = b.laneId();
    const lane_i32 = lane.fromIndex(.i32);

    const kv_h = if (g_groups == 1) kv_g_block else kv_g_block.div(g_groups);
    const g_outer = if (g_groups == 1) b.index(0) else kv_g_block.rem(g_groups);

    const sg_d = sg.rem(@as(i64, @intCast(SG_D)));
    const mg_id = sg.div(@as(i64, @intCast(SG_D)));
    const sg_g_id = if (cfg.sg_g == 1) b.index(0) else mg_id.rem(cfg.sg_g);
    const sg_m_id = if (cfg.sg_g == 1) mg_id else mg_id.div(cfg.sg_g);

    const hq = kv_h.mul(G).add(g_outer.mul(cfg.sg_g)).add(sg_g_id);
    const q_wg_start = q_block.mul(BM_WG);
    const q_start = q_wg_start.add(sg_m_id.mul(BM_SG));
    const d_col_start = sg_d.mul(D_SUB);
    const d_u32_start = sg_d.mul(@divExact(D_SUB, 2));

    // Double-buffer SLM [2, MG_GROUPS, SG_D, BN_TILES, 8, 16] when it fits in <= 64 KiB (1 barrier/step),
    // otherwise single-buffer [1, ...] with 2 barriers/step.
    const slm_double_buf: bool = (2 * MG_GROUPS * SG_D * BN_TILES * 512) <= (64 * 1024);
    const slm_bufs: i64 = if (slm_double_buf) 2 else 1;
    const slm_s = b.allocSlm(.f32, &.{ slm_bufs, @intCast(MG_GROUPS), @intCast(SG_D), @intCast(BN_TILES), 8, 16 });

    const pos_i32 = if (cfg.pos_is_scalar)
        b.memrefLoad(a.positions, .{})
    else
        b.memrefLoad(a.positions, .{batch_idx});
    const pos_idx = pos_i32.toIndex();

    const lk_idx = b.index(cfg.key_length);
    const k_limit = if (cfg.causal) blk: {
        const q_wg_last = q_wg_start.add(BM_WG - 1).min(cfg.query_length - 1);
        break :blk pos_idx.add(q_wg_last).add(1).min(lk_idx);
    } else lk_idx;

    const k_full_limit = if (cfg.causal)
        pos_idx.add(q_wg_start).add(1).min(lk_idx)
    else
        lk_idx;
    const k_full_tiles_end = k_full_limit.div(BN).mul(BN);

    const batch_i64 = batch_idx.fromIndex(.i64);
    const hq_i64 = hq.fromIndex(.i64);
    const kv_h_i64 = kv_h.fromIndex(.i64);

    const q_base_off = batch_i64.mul(cfg.query_length * q_seq_stride * elem_bytes).add(hq_i64.mul(head_bytes));
    const kv_base_off = batch_i64.mul(cfg.key_length * kv_seq_stride * elem_bytes).add(kv_h_i64.mul(head_bytes));

    const q_ptr = common.memrefPtrI64(b, a.q).add(q_base_off);
    const o_ptr = common.memrefPtrI64(b, a.out).add(q_base_off);
    const k_ptr = common.memrefPtrI64(b, a.k).add(kv_base_off);
    const v_ptr = common.memrefPtrI64(b, a.v).add(kv_base_off);

    const td_q = common.ptrNdDesc2D(b, q_ptr, .{ 8, 16 }, cfg.dtype, cfg.query_length, cfg.head_dim, q_seq_stride);
    const td_o = common.ptrNdDesc2D(b, o_ptr, .{ 8, 16 }, cfg.dtype, cfg.query_length, cfg.head_dim, q_seq_stride);
    const td_k_u32 = common.ptrNdDesc2D(b, k_ptr, .{ 16, 8 }, .i32, cfg.key_length, d_u32, kv_seq_stride_u32);
    const td_v = common.ptrNdDesc2D(b, v_ptr, .{ 16, 16 }, cfg.dtype, cfg.key_length, cfg.head_dim, kv_seq_stride);

    // Optionally pin this subgroup's D_SUB (<= 128) slice of Q in registers, or prefetch Q into L1.
    var q_regs: [D_TILES_SUB]Value = undefined;
    inline for (0..D_TILES_SUB) |dt| {
        const d_col = if (dt == 0) d_col_start else d_col_start.add(@as(i64, @intCast(dt * 16)));
        if (cfg.pin_q) {
            q_regs[dt] = td_q.load(.{ q_start, d_col }, .{ .l1_hint = .cached, .l2_hint = .cached });
        } else {
            td_q.prefetch(.{ q_start, d_col }, .{ .l1_hint = .cached, .l2_hint = .cached });
        }
    }
    if (cfg.prefetch) {
        emitPrefetchK(b, td_k_u32, b.index(0), sg, total_sgs, BN_TILES, SG_D * D_TILES_SUB);
    }

    const scale_log2e: f32 = @floatCast((1.0 / @sqrt(@as(f64, @floatFromInt(cfg.head_dim)))) * @as(f64, common.RCP_LN2));
    const scale_scalar = b.constant(.f32, scale_log2e);
    const scale_vec = b.splat(&.{8}, .f32, scale_log2e);
    const mask_val_vec = b.splat(&.{8}, .f32, common.MASK_VAL);
    const row_k_limit = common.makeRowKLimitVec(b, q_start.fromIndex(.i32), pos_i32, cfg.key_length, cfg.causal);

    const N_STATE = 2 + D_TILES_SUB;
    var init_state: [N_STATE]Value = undefined;
    init_state[0] = b.splat(&.{8}, .f32, common.M_INIT);
    init_state[1] = b.splat(&.{8}, .f32, 0.0);
    inline for (0..D_TILES_SUB) |dt| init_state[2 + dt] = b.splat(&.{8}, .f32, 0.0);

    var loop1 = b.openFor(0, k_full_tiles_end, BN, init_state);
    {
        const buf_idx = if (slm_double_buf) loop1.iv.div(BN).rem(2) else b.index(0);
        const next_state = emitSplitDStep(
            b,
            cfg,
            SG_D,
            BN_TILES,
            D_TILES_SUB,
            false,
            slm_double_buf,
            loop1.iv,
            buf_idx,
            k_limit,
            q_start,
            sg,
            total_sgs,
            mg_id,
            sg_d,
            lane,
            lane_i32,
            d_col_start,
            d_u32_start,
            td_q,
            td_k_u32,
            td_v,
            slm_s,
            q_regs,
            scale_scalar,
            scale_vec,
            mask_val_vec,
            row_k_limit,
            loop1.carried,
        );
        loop1.yield(next_state);
    }

    var loop2 = b.openFor(k_full_tiles_end, k_limit, BN, loop1.results);
    {
        const buf_idx = if (slm_double_buf) loop2.iv.div(BN).rem(2) else b.index(0);
        const next_state = emitSplitDStep(
            b,
            cfg,
            SG_D,
            BN_TILES,
            D_TILES_SUB,
            true,
            slm_double_buf,
            loop2.iv,
            buf_idx,
            k_limit,
            q_start,
            sg,
            total_sgs,
            mg_id,
            sg_d,
            lane,
            lane_i32,
            d_col_start,
            d_u32_start,
            td_q,
            td_k_u32,
            td_v,
            slm_s,
            q_regs,
            scale_scalar,
            scale_vec,
            mask_val_vec,
            row_k_limit,
            loop2.carried,
        );
        loop2.yield(next_state);
    }

    var store_ok = b.openIf(q_start.lt(cfg.query_length));
    {
        const final_state = loop2.results;
        const l_lane = final_state[1];
        var l_total_scalars: [8]Value = undefined;
        inline for (0..8) |r| {
            l_total_scalars[r] = common.subgroupSumF32(l_lane.extract(&.{@as(i64, @intCast(r))}));
        }
        const inv_l = common.fastDiv(b, b.splat(&.{8}, .f32, 1.0), common.packVec8(b, .f32, l_total_scalars));
        inline for (0..D_TILES_SUB) |dt| {
            const d_col = if (dt == 0) d_col_start else d_col_start.add(@as(i64, @intCast(dt * 16)));
            const o_val = final_state[2 + dt].mul(inv_l).to(cfg.dtype);
            td_o.store(o_val, .{ q_start, d_col }, .{ .l1_hint = .write_back, .l2_hint = .write_back });
        }
    }
    store_ok.close();
}

fn emitSplitDStep(
    b: *B,
    cfg: PrefillSplitDConfig,
    comptime SG_D: usize,
    comptime BN_TILES: usize,
    comptime D_TILES_SUB: usize,
    comptime apply_mask: bool,
    comptime slm_double_buf: bool,
    k_off: Value,
    buf_idx: Value,
    k_limit: Value,
    q_start: Value,
    sg: Value,
    total_sgs: i64,
    mg_id: Value,
    sg_d: Value,
    lane: Value,
    lane_i32: Value,
    d_col_start: Value,
    d_u32_start: Value,
    td_q: Value,
    td_k_u32: Value,
    td_v: Value,
    slm_s: Value,
    q_regs: [D_TILES_SUB]Value,
    scale_scalar: Value,
    scale_vec: Value,
    mask_val_vec: Value,
    row_k_limit: Value,
    state: [2 + D_TILES_SUB]Value,
) [2 + D_TILES_SUB]Value {
    const BN: i64 = BN_TILES * 16;

    if (cfg.prefetch) {
        emitPrefetchV(b, td_v, k_off, sg, total_sgs, BN_TILES, SG_D * D_TILES_SUB);
    }

    var s_part: [BN_TILES]Value = undefined;
    const zero_s = b.splat(&.{8}, .f32, 0.0);
    inline for (0..BN_TILES) |nt| s_part[nt] = zero_s;

    const NT_CHUNK: usize = @min(BN_TILES, 2);
    const NT_GROUPS: usize = BN_TILES / NT_CHUNK;
    inline for (0..D_TILES_SUB) |dt| {
        const d_col = if (dt == 0) d_col_start else d_col_start.add(@as(i64, @intCast(dt * 16)));
        const d2_col = if (dt == 0) d_u32_start else d_u32_start.add(@as(i64, @intCast(dt * 8)));
        const q_cur = if (cfg.pin_q)
            q_regs[dt]
        else
            td_q.load(.{ q_start, d_col }, .{ .l1_hint = .cached, .l2_hint = .cached });

        inline for (0..NT_GROUPS) |ng| {
            var k_cur: [NT_CHUNK]Value = undefined;
            inline for (0..NT_CHUNK) |c| {
                const nt = ng * NT_CHUNK + c;
                const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
                k_cur[c] = td_k_u32.load(.{ ko, d2_col }, .{
                    .transpose = &.{ 1, 0 },
                    .l1_hint = .cached,
                    .l2_hint = .cached,
                }).bitCast(cfg.dtype);
            }
            inline for (0..NT_CHUNK) |c| {
                const nt = ng * NT_CHUNK + c;
                s_part[nt] = b.dpas(q_cur, k_cur[c], s_part[nt], .{});
            }
        }
    }

    inline for (0..BN_TILES) |nt| {
        inline for (0..8) |r| {
            b.memrefStore(s_part[nt].extract(&.{@as(i64, @intCast(r))}), slm_s, .{ buf_idx, mg_id, sg_d, @as(i64, @intCast(nt)), @as(i64, @intCast(r)), lane });
        }
    }
    b.fence(.slm, .workgroup);
    b.barrier();

    var s_tiles: [BN_TILES]Value = undefined;
    const k_off_i32 = if (apply_mask) k_off.fromIndex(.i32) else undefined;
    inline for (0..BN_TILES) |nt| {
        var r_vals: [8]Value = undefined;
        inline for (0..8) |r| {
            var acc = b.memrefLoad(slm_s, .{ buf_idx, mg_id, @as(i64, 0), @as(i64, @intCast(nt)), @as(i64, @intCast(r)), lane });
            inline for (1..SG_D) |s| {
                acc = acc.add(b.memrefLoad(slm_s, .{ buf_idx, mg_id, @as(i64, @intCast(s)), @as(i64, @intCast(nt)), @as(i64, @intCast(r)), lane }));
            }
            r_vals[r] = acc;
        }
        var s = common.packVec8(b, .f32, r_vals);
        if (apply_mask) {
            const k_idx_vec = k_off_i32.add(lane_i32).add(@as(i32, @intCast(nt * 16))).broadcast(&.{8});
            s = common.selectVal(b, k_idx_vec.le(row_k_limit), s, mask_val_vec);
        }
        s_tiles[nt] = s;
    }
    if (!slm_double_buf) {
        b.barrier();
    }

    const m_prev = state[0];
    const l_prev = state[1];
    var s_max_vec = s_tiles[0];
    inline for (1..BN_TILES) |nt| s_max_vec = s_max_vec.max(s_tiles[nt]);

    var m_new_scalars: [8]Value = undefined;
    inline for (0..8) |r| {
        const rmax = common.subgroupMaxF32(s_max_vec.extract(&.{@as(i64, @intCast(r))})).mul(scale_scalar);
        m_new_scalars[r] = m_prev.extract(&.{@as(i64, @intCast(r))}).max(rmax);
    }
    const m_new = common.packVec8(b, .f32, m_new_scalars);
    const alpha = common.fastExp2(b, m_prev.sub(m_new));
    const neg_m_new = m_new.neg();

    var p_tiles: [BN_TILES]Value = undefined;
    var p_sum_vec = b.splat(&.{8}, .f32, 0.0);
    inline for (0..BN_TILES) |nt| {
        const p_f32 = common.fastExp2(b, s_tiles[nt].fma(scale_vec, neg_m_new));
        p_sum_vec = if (nt == 0) p_f32 else p_sum_vec.add(p_f32);
        p_tiles[nt] = p_f32.to(cfg.dtype);
    }

    // Deferred row-sum: 1 FMA instead of 32 shuffles!
    const l_new = l_prev.fma(alpha, p_sum_vec);

    if (cfg.prefetch) {
        const next_k = k_off.add(BN);
        var pf_k_if = b.openIf(next_k.lt(k_limit));
        {
            emitPrefetchK(b, td_k_u32, next_k, sg, total_sgs, BN_TILES, SG_D * D_TILES_SUB);
        }
        pf_k_if.close();
    }

    var next_state: [2 + D_TILES_SUB]Value = undefined;
    next_state[0] = m_new;
    next_state[1] = l_new;

    const D_PAIRS: usize = D_TILES_SUB / 2;
    inline for (0..D_PAIRS) |dp| {
        const dt0: usize = dp * 2;
        const dt1: usize = dp * 2 + 1;
        const d_col0 = if (dt0 == 0) d_col_start else d_col_start.add(@as(i64, @intCast(dt0 * 16)));
        const d_col1 = d_col_start.add(@as(i64, @intCast(dt1 * 16)));

        next_state[2 + dt0] = state[2 + dt0].mul(alpha);
        next_state[2 + dt1] = state[2 + dt1].mul(alpha);

        inline for (0..BN_TILES) |nt| {
            const ko = if (nt == 0) k_off else k_off.add(@as(i64, @intCast(nt * 16)));
            const v0 = td_v.load(.{ ko, d_col0 }, .{ .packed_ = true, .l1_hint = .cached, .l2_hint = .cached });
            const v1 = td_v.load(.{ ko, d_col1 }, .{ .packed_ = true, .l1_hint = .cached, .l2_hint = .cached });
            next_state[2 + dt0] = b.dpas(p_tiles[nt], v0, next_state[2 + dt0], .{});
            next_state[2 + dt1] = b.dpas(p_tiles[nt], v1, next_state[2 + dt1], .{});
        }
    }

    return next_state;
}

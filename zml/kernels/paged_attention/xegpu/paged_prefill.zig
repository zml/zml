//! High-throughput Intel Xe2 (Battlemage, SIMD16) multi-query tiled paged prefill kernel.
//!
//! Hardware optimizations for Intel Arc Pro B70 (32 Xe2 cores / 256 XVEs):
//! - **Multi-query GQA tiling (`BM = n_m_sgs * 8` rows per WG)**: packs
//!   `(BQ query tokens x group GQA heads)` per workgroup so 8–16 subgroups on
//!   the same Xe2 core share K and V tiles in the 256 KiB L1 cache.
//! - **Zero-SLM 2D block transpose load for K^T & VNNI-packed load for V**:
//!   uses `xegpu.load_nd` (`16x8xi32`, `transpose = [1, 0]`) + `bitCast` for K^T
//!   and `xegpu.load_nd` (`16x16`, `packed = true`) for V -> zero SLM staging
//!   and zero barriers for `head_dim <= 256`.
//! - **3-stage loop splitting with `BN = 32` paired interior fast path**:
//!   1. Skips strictly future causal tiles (`k_pos >= max_q_pos + 1`).
//!   2. Runs a zero-masking `BN = 32` (paired 16-key tile) fast loop on all
//!      fully-valid interior tiles while staying within a 128-GRF-friendly live
//!      register budget for `head_dim <= 128` (halving `O *= alpha` rescalings,
//!      `warpMax16`/`warpSum16` shuffles, and `block_table` lookups when
//!      `page_size >= 32`).
//!   3. Applies exact per-(row, lane) causal / sliding-window / bounds masks only
//!      on the few boundary / diagonal tiles.
//! - **Reverse Q-block dispatch**: schedules the longest causal Q-blocks first so
//!   shorter Q-blocks fill the wave tail (eliminating causal load imbalance).
//! - **D-split multi-subgroup cooperation** (`head_dim >= 384`): splits `head_dim`
//!   across `head_dim / 128` subgroups per workgroup to stay within GRF limits.

const std = @import("std");

const mlir = @import("mlir");
const zml = @import("zml/core");
const xe = zml.kernel.xegpu;

const common = @import("common.zig");

const Builder = xe.Builder;
const DType = xe.DType;
const FinishError = xe.FinishError;
const Value = xe.Value;

const log2e = common.log2e;
const neg_large = common.neg_large;
const tile_k = common.tile_k;
const dpas_m: i64 = 8;
/// Xe2 LSC 2D block-load surface height is 24-bit.
const max_surface_rows: i64 = 1 << 24;

pub const PrefillConfig = struct {
    dtype: DType,
    kv_dtype: DType,
    total_q_tokens: i64,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    page_size: i64,
    num_seqs: i64,
    max_blocks: i64,
    causal: bool,
    sliding_window: i64,
    scale: f32,
    has_sinks: bool,
    bias_extent: i64,
    n_m_sgs: i64 = 8,
    n_d_sgs: i64 = 1,
    grid_q_blocks: i64 = 1,
};

pub const PrefillPlan = struct {
    n_m_sgs: i64,
    n_d_sgs: i64,
    block_q: i64,
    grid_q_blocks: i64,
};

pub fn dSubgroups(head_dim: i64) i64 {
    // Up to head_dim = 256 fits in 256-GRF mode with zero SLM barriers (n_d_sgs = 1).
    // Wider heads (384, 512, ...) split D across head_dim / 128 subgroups.
    if (head_dim <= 256) return 1;
    return @divExact(head_dim, 128);
}

pub fn isEligible(
    dtype: DType,
    kv_dtype: DType,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    page_size: i64,
    kv_rows: i64,
) bool {
    if (dtype != .bf16 and dtype != .f16) return false;
    if (kv_dtype != dtype and !common.isFp8(kv_dtype)) return false;
    if (page_size < 16 or @rem(page_size, 16) != 0) return false;
    if (head_dim < 16 or @rem(head_dim, 16) != 0) return false;
    if (kv_rows <= 0 or kv_rows >= max_surface_rows) return false;
    const kv_elem_bytes: i64 = if (common.isFp8(kv_dtype)) 1 else 2;
    const row_bytes = num_kv_heads * head_dim * kv_elem_bytes;
    if (row_bytes < 64 or @rem(row_bytes, 16) != 0) return false;
    const group = @divExact(num_heads, num_kv_heads);
    if (head_dim <= 128) return group <= 128;
    if (head_dim == 256) return group <= 64;
    if (@rem(head_dim, 128) != 0 or head_dim > 1024) return false;
    return group <= 32;
}

pub fn choosePlan(
    total_q_tokens: i64,
    num_seqs: i64,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    max_seqlen_q: i64,
) PrefillPlan {
    const group = @divExact(num_heads, num_kv_heads);
    const n_d_sgs = dSubgroups(head_dim);

    const n_m_sgs: i64 = if (n_d_sgs == 1) blk: {
        // Use 16 M-subgroups/WG (BM = 128) on large hd <= 128 prefills (>= 2048 tokens)
        // to halve L2/HBM K/V traffic while maintaining >= 256 WGs; use 8 M-subgroups/WG
        // (BM = 64) on shorter prefills and hd = 256 for finer causal diagonal granularity.
        if (head_dim <= 128 and total_q_tokens >= 2048 and max_seqlen_q >= 256) {
            break :blk 16;
        }
        break :blk 8;
    } else blk: {
        break :blk 4; // head_dim >= 384: 4 x 4 = 16 SGs, BM = 32
    };

    const bm = n_m_sgs * dpas_m;
    const block_q = @max(1, @divTrunc(bm, group));
    const grid_q_blocks = @divTrunc(total_q_tokens, block_q) + num_seqs + 1;
    return .{
        .n_m_sgs = n_m_sgs,
        .n_d_sgs = n_d_sgs,
        .block_q = block_q,
        .grid_q_blocks = grid_q_blocks,
    };
}

fn findSeqIdForBlock(b: *Builder, query_start_len: Value, q_block_id_i32: Value, num_seqs: i64, block_q: i64) Value {
    if (num_seqs <= 1) return b.constant(.i32, 0);
    const iters: i64 = @intCast(std.math.log2_int_ceil(u64, @intCast(num_seqs)));
    const bq_v = b.constant(.i32, block_q);
    var loop = b.openFor(0, iters, 1, .{
        b.constant(.i32, 0),
        b.constant(.i32, num_seqs - 1),
    });
    {
        const lo = loop.carried[0];
        const hi = loop.carried[1];
        const mid = lo.add(hi).add(1).shrS(1);
        const start_mid = b.memrefLoad(query_start_len, .{mid}).div(bq_v).add(mid);
        const go_right = start_mid.le(q_block_id_i32);
        const next_lo = go_right.select(mid, lo);
        const next_hi = go_right.select(hi, mid.sub(1));
        loop.yield(.{ next_lo, next_hi });
    }
    return loop.results[0];
}

fn loadVTile(b: *Builder, v_src: Value, lane: Value, row: Value, col: Value, cfg: PrefillConfig) Value {
    if (common.isFp8(cfg.kv_dtype)) {
        // Xe2 IGC lacks the 8-bit 16x16 VNNI-packed 2D block load intrinsic
        // (`__internal_intel_sub_group_2d_block_read_transform_8b_16r16x1c_cache_controls`).
        // Load 16 FP8 rows per lane coalesced along D (`col + lane`), pack 4 bytes/dword,
        // and unpack directly to `vector<16 x dtype>` in DPAS B order.
        const col_l = col.add(lane);
        const sh8 = b.constant(.i32, 8);
        const sh16 = b.constant(.i32, 16);
        const sh24 = b.constant(.i32, 24);
        var w4 = b.splat(&.{4}, .i32, 0);
        inline for (0..4) |w| {
            const b0 = b.memrefLoad(v_src, .{ row.add(@as(i64, w * 4 + 0)), col_l }).toUnsigned(.i32);
            const b1 = b.memrefLoad(v_src, .{ row.add(@as(i64, w * 4 + 1)), col_l }).toUnsigned(.i32);
            const b2 = b.memrefLoad(v_src, .{ row.add(@as(i64, w * 4 + 2)), col_l }).toUnsigned(.i32);
            const b3 = b.memrefLoad(v_src, .{ row.add(@as(i64, w * 4 + 3)), col_l }).toUnsigned(.i32);
            const word = b0.bitOr(b1.shl(sh8)).bitOr(b2.shl(sh16)).bitOr(b3.shl(sh24));
            w4 = w4.insert(&.{@as(i64, w)}, word);
        }
        return common.unpack4Fp8DwordsTo16(b, w4, cfg.kv_dtype, cfg.dtype);
    }
    return v_src.load(.{ row, col }, .{
        .packed_ = true,
        .l1_hint = .cached,
        .l2_hint = .cached,
    });
}

fn accumQkTile(
    comptime d_blocks: usize,
    b: *Builder,
    cfg: PrefillConfig,
    q_frags: [d_blocks]Value,
    k_src: Value,
    lane: Value,
    row: Value,
    col_k_base: Value,
) Value {
    var s_acc = b.splat(&.{dpas_m}, .f32, 0.0);
    if (common.isFp8(cfg.kv_dtype)) {
        if (d_blocks % 2 == 0) {
            comptime var db: usize = 0;
            inline while (db < d_blocks) : (db += 2) {
                const k_w8 = k_src.load(.{ row, col_k_base.add(@as(i64, db * 4)) }, .{
                    .transpose = &.{ 1, 0 },
                    .l1_hint = .cached,
                    .l2_hint = .cached,
                });
                const halves = common.split8To4(b, k_w8);
                s_acc = b.dpas(q_frags[db], common.unpack4Fp8DwordsTo16(b, halves[0], cfg.kv_dtype, cfg.dtype), s_acc, .{});
                s_acc = b.dpas(q_frags[db + 1], common.unpack4Fp8DwordsTo16(b, halves[1], cfg.kv_dtype, cfg.dtype), s_acc, .{});
            }
        } else {
            // Xe2 IGC lacks the 16x4xi32 transpose 2D block load intrinsic.
            // Lane `l` owns key `row + l` and loads 4 packed FP8 dwords along D.
            const k_row = row.add(lane);
            inline for (0..d_blocks) |db| {
                var k_w4 = b.splat(&.{4}, .i32, 0);
                inline for (0..4) |w| {
                    const dw = b.memrefLoad(k_src, .{ k_row, col_k_base.add(@as(i64, db * 4 + w)) });
                    k_w4 = k_w4.insert(&.{@as(i64, w)}, dw);
                }
                s_acc = b.dpas(q_frags[db], common.unpack4Fp8DwordsTo16(b, k_w4, cfg.kv_dtype, cfg.dtype), s_acc, .{});
            }
        }
    } else {
        inline for (0..d_blocks) |db| {
            const k_vec = k_src.load(.{ row, col_k_base.add(@as(i64, db * 8)) }, .{
                .transpose = &.{ 1, 0 },
                .l1_hint = .cached,
                .l2_hint = .cached,
            });
            s_acc = b.dpas(q_frags[db], k_vec.bitCast(cfg.dtype), s_acc, .{});
        }
    }
    return s_acc;
}

const RowMeta = struct {
    q_idx_safe: [dpas_m]Value,
    h_safe: [dpas_m]Value,
    row_valid: [dpas_m]Value,
    q_pos: [dpas_m]Value,
    kv_lo: [dpas_m]Value,
    kv_hi: [dpas_m]Value,
};

fn processMaskedTile(
    comptime d_blocks: usize,
    b: *Builder,
    cfg: PrefillConfig,
    seq_id: Value,
    lane: Value,
    lane_i32: Value,
    m_sg: Value,
    d_sg: Value,
    rows: RowMeta,
    wg_kv_lo: Value,
    wg_kv_hi: Value,
    q_frags: [d_blocks]Value,
    td_k: Value,
    td_v: Value,
    col_k_base: Value,
    col_v_base: Value,
    block_table: Value,
    rel_bias: Value,
    slm_s: Value,
    t_idx: Value,
    state: [2 + d_blocks]Value,
) [2 + d_blocks]Value {
    const zero_f = b.constant(.f32, 0.0);
    const zero_dt = b.constant(cfg.dtype, 0.0);
    const neg_large_v = b.constant(.f32, neg_large);
    const scale_log2e_v = b.splat(&.{dpas_m}, .f32, cfg.scale * log2e);

    const row = common.computeTileRow(b, block_table, seq_id, t_idx, cfg.page_size);

    var s_acc = accumQkTile(d_blocks, b, cfg, q_frags, td_k, lane, row, col_k_base);

    if (cfg.n_d_sgs > 1) {
        inline for (0..dpas_m) |r| {
            b.memrefStore(s_acc.extract(&.{@as(i64, r)}), slm_s, .{ m_sg, d_sg, @as(i64, r), lane });
        }
        b.fence(.slm, .workgroup);
        b.barrier();
        var s_sum = b.splat(&.{dpas_m}, .f32, 0.0);
        inline for (0..dpas_m) |r| {
            var acc_r = b.memrefLoad(slm_s, .{ m_sg, @as(i64, 0), @as(i64, r), lane });
            var sg_i: i64 = 1;
            while (sg_i < cfg.n_d_sgs) : (sg_i += 1) {
                acc_r = acc_r.add(b.memrefLoad(slm_s, .{ m_sg, sg_i, @as(i64, r), lane }));
            }
            s_sum = s_sum.insert(&.{@as(i64, r)}, acc_r);
        }
        s_acc = s_sum;
        b.barrier();
    }

    const s_scaled = s_acc.mul(scale_log2e_v);
    const tile_k_start = t_idx.fromIndex(.i32).mul(b.constant(.i32, tile_k));
    const k_pos_lane = tile_k_start.add(lane_i32);

    const m_old_vec = state[0];
    const l_old_vec = state[1];
    var m_next_vec = b.splat(&.{dpas_m}, .f32, neg_large);
    var l_next_vec = b.splat(&.{dpas_m}, .f32, 0.0);
    var alpha_vec = b.splat(&.{dpas_m}, .f32, 0.0);
    var p_frag = b.splat(&.{dpas_m}, cfg.dtype, 0.0);

    inline for (0..dpas_m) |r| {
        const lane_valid = rows.row_valid[r]
            .bitAnd(k_pos_lane.ge(rows.kv_lo[r]))
            .bitAnd(k_pos_lane.lt(rows.kv_hi[r]));
        var score = s_scaled.extract(&.{@as(i64, r)});
        if (cfg.bias_extent > 0) {
            const dist = rows.q_pos[r].sub(k_pos_lane);
            score = score.add(common.loadRelBiasLog2(b, rel_bias, rows.q_idx_safe[r], rows.h_safe[r], dist, lane_valid, cfg.bias_extent));
        }
        const masked_score = lane_valid.select(score, neg_large_v);
        const m_tile = common.warpMax16(masked_score);
        const m_old = m_old_vec.extract(&.{@as(i64, r)});
        const l_old = l_old_vec.extract(&.{@as(i64, r)});
        const is_first = l_old.eq(zero_f);
        const m_new = is_first.select(m_tile, common.fmax(m_old, m_tile));
        const m_diff = is_first.select(zero_f, m_old.sub(m_new));
        const alpha = is_first.select(zero_f, m_diff.exp2());

        const s_diff = lane_valid.select(score.sub(m_new), b.constant(.f32, -1000.0));
        const p_f32 = lane_valid.select(s_diff.exp2(), zero_f);
        const l_tile = common.warpSum16(p_f32);
        const l_new = l_old.mul(alpha).add(l_tile);

        m_next_vec = m_next_vec.insert(&.{@as(i64, r)}, m_new);
        l_next_vec = l_next_vec.insert(&.{@as(i64, r)}, l_new);
        alpha_vec = alpha_vec.insert(&.{@as(i64, r)}, alpha);
        p_frag = p_frag.insert(&.{@as(i64, r)}, p_f32.to(cfg.dtype));
    }

    const wg_full_v = tile_k_start.ge(wg_kv_lo).bitAnd(tile_k_start.add(b.constant(.i32, tile_k)).le(wg_kv_hi));
    var o_types: [d_blocks]*const mlir.Type = undefined;
    inline for (0..d_blocks) |db| o_types[db] = b.vectorTy(&.{dpas_m}, .f32);

    var pv_if = b.openIfElse(wg_full_v, o_types);
    {
        var full_o: [d_blocks]Value = undefined;
        inline for (0..d_blocks) |db| {
            const o_scaled = state[2 + db].mul(alpha_vec);
            const v_frag = loadVTile(b, td_v, lane, row, col_v_base.add(@as(i64, db * 16)), cfg);
            full_o[db] = b.dpas(p_frag, v_frag, o_scaled, .{});
        }
        pv_if.yieldThen(full_o);
    }
    {
        var part_o: [d_blocks]Value = undefined;
        inline for (0..d_blocks) |db| {
            const o_scaled = state[2 + db].mul(alpha_vec);
            const v_raw = loadVTile(b, td_v, lane, row, col_v_base.add(@as(i64, db * 16)), cfg);
            var v_masked = v_raw;
            inline for (0..tile_k) |kk| {
                const kp = tile_k_start.add(b.constant(.i32, @as(i32, @intCast(kk))));
                const kv_ok = kp.ge(wg_kv_lo).bitAnd(kp.lt(wg_kv_hi));
                const elem = v_raw.extract(&.{@as(i64, @intCast(kk))});
                v_masked = v_masked.insert(&.{@as(i64, @intCast(kk))}, kv_ok.select(elem, zero_dt));
            }
            part_o[db] = b.dpas(p_frag, v_masked, o_scaled, .{});
        }
        pv_if.yieldElse(part_o);
    }

    var next_state: [2 + d_blocks]Value = undefined;
    next_state[0] = m_next_vec;
    next_state[1] = l_next_vec;
    inline for (0..d_blocks) |db| next_state[2 + db] = pv_if.results[db];
    return next_state;
}

/// Processes a PAIR of fully valid interior 16-key tiles (BN = 32 keys total)
/// with minimal live register footprint (fits in 128-GRF mode for `head_dim <= 128`
/// for maximum Xe2 thread occupancy!).
fn processInteriorPair(
    comptime d_blocks: usize,
    b: *Builder,
    cfg: PrefillConfig,
    seq_id: Value,
    lane: Value,
    lane_i32: Value,
    m_sg: Value,
    d_sg: Value,
    rows: RowMeta,
    q_frags: [d_blocks]Value,
    td_k: Value,
    td_v: Value,
    col_k_base: Value,
    col_v_base: Value,
    block_table: Value,
    rel_bias: Value,
    slm_s: Value,
    t_idx: Value,
    state: [2 + d_blocks]Value,
) [2 + d_blocks]Value {
    const zero_f = b.constant(.f32, 0.0);
    const scale_log2e_v = b.splat(&.{dpas_m}, .f32, cfg.scale * log2e);

    const tiles_per_page = @divExact(cfg.page_size, tile_k);
    const row0 = common.computeTileRow(b, block_table, seq_id, t_idx, cfg.page_size);
    const row1 = if (tiles_per_page >= 2 and @rem(tiles_per_page, 2) == 0)
        row0.add(tile_k)
    else
        common.computeTileRow(b, block_table, seq_id, t_idx.add(1), cfg.page_size);

    var s0_acc = accumQkTile(d_blocks, b, cfg, q_frags, td_k, lane, row0, col_k_base);
    var s1_acc = accumQkTile(d_blocks, b, cfg, q_frags, td_k, lane, row1, col_k_base);

    if (cfg.n_d_sgs > 1) {
        inline for (0..dpas_m) |r| {
            b.memrefStore(s0_acc.extract(&.{@as(i64, r)}), slm_s, .{ m_sg, d_sg, @as(i64, r), lane });
            b.memrefStore(s1_acc.extract(&.{@as(i64, r)}), slm_s, .{ m_sg, d_sg, @as(i64, dpas_m + r), lane });
        }
        b.fence(.slm, .workgroup);
        b.barrier();
        var s0_sum = b.splat(&.{dpas_m}, .f32, 0.0);
        var s1_sum = b.splat(&.{dpas_m}, .f32, 0.0);
        inline for (0..dpas_m) |r| {
            var a0 = b.memrefLoad(slm_s, .{ m_sg, @as(i64, 0), @as(i64, r), lane });
            var a1 = b.memrefLoad(slm_s, .{ m_sg, @as(i64, 0), @as(i64, dpas_m + r), lane });
            var sg_i: i64 = 1;
            while (sg_i < cfg.n_d_sgs) : (sg_i += 1) {
                a0 = a0.add(b.memrefLoad(slm_s, .{ m_sg, sg_i, @as(i64, r), lane }));
                a1 = a1.add(b.memrefLoad(slm_s, .{ m_sg, sg_i, @as(i64, dpas_m + r), lane }));
            }
            s0_sum = s0_sum.insert(&.{@as(i64, r)}, a0);
            s1_sum = s1_sum.insert(&.{@as(i64, r)}, a1);
        }
        s0_acc = s0_sum;
        s1_acc = s1_sum;
        b.barrier();
    }

    const s0_scaled = s0_acc.mul(scale_log2e_v);
    const s1_scaled = s1_acc.mul(scale_log2e_v);
    const k0_pos = if (cfg.bias_extent > 0) t_idx.fromIndex(.i32).mul(b.constant(.i32, tile_k)).add(lane_i32) else undefined;
    const k1_pos = if (cfg.bias_extent > 0) k0_pos.add(b.constant(.i32, tile_k)) else undefined;

    const m_old_vec = state[0];
    const l_old_vec = state[1];
    var m_next_vec = b.splat(&.{dpas_m}, .f32, neg_large);
    var l_next_vec = b.splat(&.{dpas_m}, .f32, 0.0);
    var alpha_vec = b.splat(&.{dpas_m}, .f32, 0.0);
    var p0_frag = b.splat(&.{dpas_m}, cfg.dtype, 0.0);
    var p1_frag = b.splat(&.{dpas_m}, cfg.dtype, 0.0);

    inline for (0..dpas_m) |r| {
        var sc0 = s0_scaled.extract(&.{@as(i64, r)});
        var sc1 = s1_scaled.extract(&.{@as(i64, r)});
        if (cfg.bias_extent > 0) {
            sc0 = sc0.add(common.loadRelBiasLog2(b, rel_bias, rows.q_idx_safe[r], rows.h_safe[r], rows.q_pos[r].sub(k0_pos), rows.row_valid[r], cfg.bias_extent));
            sc1 = sc1.add(common.loadRelBiasLog2(b, rel_bias, rows.q_idx_safe[r], rows.h_safe[r], rows.q_pos[r].sub(k1_pos), rows.row_valid[r], cfg.bias_extent));
        }
        const m_pair = common.warpMax16(common.fmax(sc0, sc1));
        const m_old = m_old_vec.extract(&.{@as(i64, r)});
        const l_old = l_old_vec.extract(&.{@as(i64, r)});
        const is_first = l_old.eq(zero_f);
        const m_new = is_first.select(m_pair, common.fmax(m_old, m_pair));
        const m_diff = is_first.select(zero_f, m_old.sub(m_new));
        const alpha = is_first.select(zero_f, m_diff.exp2());

        const p0_f32 = sc0.sub(m_new).exp2();
        const p1_f32 = sc1.sub(m_new).exp2();
        const l_pair = common.warpSum16(p0_f32.add(p1_f32));
        const l_new = l_old.mul(alpha).add(l_pair);

        m_next_vec = m_next_vec.insert(&.{@as(i64, r)}, m_new);
        l_next_vec = l_next_vec.insert(&.{@as(i64, r)}, l_new);
        alpha_vec = alpha_vec.insert(&.{@as(i64, r)}, alpha);
        p0_frag = p0_frag.insert(&.{@as(i64, r)}, p0_f32.to(cfg.dtype));
        p1_frag = p1_frag.insert(&.{@as(i64, r)}, p1_f32.to(cfg.dtype));
    }

    var next_state: [2 + d_blocks]Value = undefined;
    next_state[0] = m_next_vec;
    next_state[1] = l_next_vec;
    inline for (0..d_blocks) |db| {
        const col_v = col_v_base.add(@as(i64, db * 16));
        const o_scaled = state[2 + db].mul(alpha_vec);
        const v0_frag = loadVTile(b, td_v, lane, row0, col_v, cfg);
        const v1_frag = loadVTile(b, td_v, lane, row1, col_v, cfg);
        const o_mid = b.dpas(p0_frag, v0_frag, o_scaled, .{});
        next_state[2 + db] = b.dpas(p1_frag, v1_frag, o_mid, .{});
    }
    return next_state;
}

pub const PagedPrefillDpas = struct {
    pub const Kernel = xe.Kernel(PrefillConfig, .{
        .name = "xegpu_paged_prefill_dpas",
        .inputs = &.{ "q", "k_i32", "v_2d", "block_table", "seq_lens", "query_start_len", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: PrefillConfig) FinishError!void {
        const d_blocks_per_sg = @divExact(@divExact(cfg.head_dim, cfg.n_d_sgs), 16);
        switch (d_blocks_per_sg) {
            1 => try runImpl(1, b, cfg),
            2 => try runImpl(2, b, cfg),
            3 => try runImpl(3, b, cfg),
            4 => try runImpl(4, b, cfg),
            5 => try runImpl(5, b, cfg),
            6 => try runImpl(6, b, cfg),
            7 => try runImpl(7, b, cfg),
            8 => try runImpl(8, b, cfg),
            16 => try runImpl(16, b, cfg),
            else => unreachable,
        }
    }

    fn runImpl(comptime d_blocks: usize, b: *Builder, cfg: PrefillConfig) FinishError!void {
        const group = @divExact(cfg.num_heads, cfg.num_kv_heads);
        const bm = cfg.n_m_sgs * dpas_m;
        const block_q = @max(1, @divTrunc(bm, group));
        const active_m_in_wg = block_q * group;
        const n_d_sgs = cfg.n_d_sgs;
        const d_per_sg: i64 = @intCast(d_blocks * 16);
        const fp8_kv = common.isFp8(cfg.kv_dtype);
        const d_per_sg_i32: i64 = if (fp8_kv) @intCast(d_blocks * 4) else @intCast(d_blocks * 8);

        const a = Kernel.args(b);

        const hkv = b.blockId(.x);
        const raw_q_blk = b.blockId(.y);
        const q_block_id = b.index(cfg.grid_q_blocks - 1).sub(raw_q_blk);
        const q_block_id_i32 = q_block_id.fromIndex(.i32);

        const tid = b.threadId(.x);
        const lane = tid.remUnsigned(16);
        const lane_i32 = lane.fromIndex(.i32);
        const sg = tid.divUnsigned(16);
        const d_sg = if (n_d_sgs > 1) sg.remUnsigned(n_d_sgs) else b.index(0);
        const m_sg = if (n_d_sgs > 1) sg.divUnsigned(n_d_sgs) else sg;
        const d_sg_base = if (n_d_sgs > 1) d_sg.mul(d_per_sg) else b.index(0);
        const m_base_i32 = m_sg.fromIndex(.i32).mul(b.constant(.i32, dpas_m));

        const slm_s = if (n_d_sgs > 1)
            b.allocSlm(.f32, &.{ cfg.n_m_sgs, n_d_sgs, 2 * dpas_m, tile_k })
        else
            undefined;

        const zero_i32 = b.constant(.i32, 0);
        const zero_dt = b.constant(cfg.dtype, 0.0);
        const total_active = b.memrefLoad(a.query_start_len, .{cfg.num_seqs});
        const bq_v = b.constant(.i32, block_q);
        const end_active_blocks = total_active.div(bq_v).add(b.constant(.i32, cfg.num_seqs));
        const is_active_blk = q_block_id_i32.lt(end_active_blocks);

        var active_blk_if = b.openIfElse(is_active_blk, .{});
        {
            const seq_id = findSeqIdForBlock(b, a.query_start_len, q_block_id_i32, cfg.num_seqs, block_q);
            const q_start = b.memrefLoad(a.query_start_len, .{seq_id});
            const q_end = b.memrefLoad(a.query_start_len, .{seq_id.add(1)});
            const q_len = q_end.sub(q_start);
            const seq_block_start = q_start.div(bq_v).add(seq_id);
            const q_local_start = q_block_id_i32.sub(seq_block_start).mul(bq_v);

            const wg_has_q = q_local_start.lt(q_len);
            var has_q_if = b.openIf(wg_has_q);
            {
                const q_local_end = q_local_start.add(bq_v).min(q_len);
                const seq_len = b.memrefLoad(a.seq_lens, .{seq_id});
                const ctx_len = seq_len.sub(q_len);

                const group_i32 = b.constant(.i32, group);
                const active_m_v = b.constant(.i32, active_m_in_wg);
                const hkv_head_base = hkv.fromIndex(.i32).mul(group_i32);
                const max_q_idx = b.constant(.i32, cfg.total_q_tokens - 1);
                const max_h_idx = b.constant(.i32, cfg.num_heads - 1);

                var rows: RowMeta = undefined;
                var sg_any_valid = b.constant(.i1, false);
                inline for (0..dpas_m) |r| {
                    const m_local = m_base_i32.add(b.constant(.i32, @as(i32, @intCast(r))));
                    const q_tok_off = m_local.div(group_i32);
                    const hg_r = m_local.rem(group_i32);
                    const q_local_r = q_local_start.add(q_tok_off);
                    const row_valid = m_local.lt(active_m_v).bitAnd(q_local_r.lt(q_len));
                    const q_idx_r = q_start.add(q_local_r);
                    const q_pos_r = ctx_len.add(q_local_r);
                    const kv_hi_r = (if (cfg.causal) seq_len.min(q_pos_r.add(1)) else seq_len).max(zero_i32);
                    const kv_lo_r = if (cfg.sliding_window >= 0)
                        q_pos_r.add(1).sub(b.constant(.i32, cfg.sliding_window)).max(zero_i32)
                    else
                        zero_i32;

                    rows.q_idx_safe[r] = common.clampI32(q_idx_r, zero_i32, max_q_idx).toIndex();
                    rows.h_safe[r] = common.clampI32(hkv_head_base.add(hg_r), zero_i32, max_h_idx).toIndex();
                    rows.row_valid[r] = row_valid;
                    rows.q_pos[r] = q_pos_r;
                    rows.kv_lo[r] = kv_lo_r;
                    rows.kv_hi[r] = kv_hi_r;
                    sg_any_valid = sg_any_valid.bitOr(row_valid);
                }

                const min_q_pos = ctx_len.add(q_local_start);
                const max_q_pos = ctx_len.add(q_local_end.sub(1));
                const wg_kv_hi = (if (cfg.causal) seq_len.min(max_q_pos.add(1)) else seq_len).max(zero_i32);
                const wg_kv_lo = if (cfg.sliding_window >= 0)
                    min_q_pos.add(1).sub(b.constant(.i32, cfg.sliding_window)).max(zero_i32)
                else
                    zero_i32;
                const wg_has_keys = seq_len.gt(zero_i32).bitAnd(wg_kv_lo.lt(wg_kv_hi));

                const run_compute = if (n_d_sgs == 1) wg_has_keys.bitAnd(sg_any_valid) else wg_has_keys;

                var compute_if = b.openIfElse(run_compute, .{});
                {
                    var q_frags: [d_blocks]Value = undefined;
                    inline for (0..d_blocks) |db| {
                        var qf = b.splat(&.{dpas_m}, cfg.dtype, 0.0);
                        const d_idx = d_sg_base.add(lane).add(@as(i64, db * 16));
                        inline for (0..dpas_m) |r| {
                            const loaded = b.memrefLoad(a.q, .{ rows.q_idx_safe[r], rows.h_safe[r], d_idx });
                            qf = qf.insert(&.{@as(i64, r)}, rows.row_valid[r].select(loaded, zero_dt));
                        }
                        q_frags[db] = qf;
                    }

                    const td_k = if (fp8_kv and d_blocks % 2 != 0)
                        a.k_i32
                    else
                        a.k_i32.ndDesc(&.{ tile_k, 8 }, .{});
                    const td_v = if (fp8_kv)
                        a.v_2d
                    else
                        a.v_2d.ndDesc(&.{ tile_k, 16 }, .{});
                    const k_head_words = if (fp8_kv) @divExact(cfg.head_dim, 4) else @divExact(cfg.head_dim, 2);
                    const col_k_base = hkv.mul(k_head_words).add(if (n_d_sgs > 1) d_sg.mul(d_per_sg_i32) else b.index(0));
                    const col_v_base = hkv.mul(cfg.head_dim).add(d_sg_base);

                    const N_STATE = 2 + d_blocks;
                    var init_state: [N_STATE]Value = undefined;
                    init_state[0] = b.splat(&.{dpas_m}, .f32, neg_large);
                    init_state[1] = b.splat(&.{dpas_m}, .f32, 0.0);
                    inline for (0..d_blocks) |db| {
                        init_state[2 + db] = b.splat(&.{dpas_m}, .f32, 0.0);
                    }

                    const first_tile = wg_kv_lo.div(b.constant(.i32, tile_k));
                    const last_tile_excl = wg_kv_hi.add(b.constant(.i32, tile_k - 1)).div(b.constant(.i32, tile_k));

                    const max_kv_lo_in_wg = if (cfg.sliding_window >= 0)
                        max_q_pos.add(1).sub(b.constant(.i32, cfg.sliding_window)).max(zero_i32)
                    else
                        zero_i32;
                    const min_kv_hi_in_wg = (if (cfg.causal) seq_len.min(min_q_pos.add(1)) else seq_len).max(zero_i32);

                    const full_lo_raw = max_kv_lo_in_wg.add(b.constant(.i32, tile_k - 1)).div(b.constant(.i32, tile_k));
                    const full_hi_raw = min_kv_hi_in_wg.div(b.constant(.i32, tile_k));
                    const int_lo_clamped = full_lo_raw.max(first_tile).min(last_tile_excl);
                    const tiles_per_page = @divExact(cfg.page_size, tile_k);
                    const int_lo = if (tiles_per_page >= 2 and @rem(tiles_per_page, 2) == 0)
                        int_lo_clamped.add(int_lo_clamped.bitAnd(b.constant(.i32, 1))).min(last_tile_excl)
                    else
                        int_lo_clamped;
                    const int_hi = full_hi_raw.min(last_tile_excl).max(int_lo);
                    const int_count = int_hi.sub(int_lo);
                    const pair_end = int_lo.add(int_count.bitAnd(b.constant(.i32, ~@as(i32, 1))));

                    b.setFastMath(true);

                    // Stage 1: Leading masked tiles [first_tile, int_lo).
                    var lead_loop = b.openFor(first_tile.toIndex(), int_lo.toIndex(), b.index(1), init_state);
                    {
                        const next_s = processMaskedTile(
                            d_blocks,
                            b,
                            cfg,
                            seq_id,
                            lane,
                            lane_i32,
                            m_sg,
                            d_sg,
                            rows,
                            wg_kv_lo,
                            wg_kv_hi,
                            q_frags,
                            td_k,
                            td_v,
                            col_k_base,
                            col_v_base,
                            a.block_table,
                            a.rel_bias,
                            slm_s,
                            lead_loop.iv,
                            lead_loop.carried,
                        );
                        lead_loop.yield(next_s);
                    }

                    // Stage 2: Hot BN = 32 pair-tile interior loop (ZERO masking!).
                    var pair_loop = b.openFor(int_lo.toIndex(), pair_end.toIndex(), b.index(2), lead_loop.results);
                    {
                        const next_s = processInteriorPair(
                            d_blocks,
                            b,
                            cfg,
                            seq_id,
                            lane,
                            lane_i32,
                            m_sg,
                            d_sg,
                            rows,
                            q_frags,
                            td_k,
                            td_v,
                            col_k_base,
                            col_v_base,
                            a.block_table,
                            a.rel_bias,
                            slm_s,
                            pair_loop.iv,
                            pair_loop.carried,
                        );
                        pair_loop.yield(next_s);
                    }

                    // Stage 3: Diagonal & trailing masked tiles [pair_end, last_tile_excl).
                    var tail_loop = b.openFor(pair_end.toIndex(), last_tile_excl.toIndex(), b.index(1), pair_loop.results);
                    {
                        const next_s = processMaskedTile(
                            d_blocks,
                            b,
                            cfg,
                            seq_id,
                            lane,
                            lane_i32,
                            m_sg,
                            d_sg,
                            rows,
                            wg_kv_lo,
                            wg_kv_hi,
                            q_frags,
                            td_k,
                            td_v,
                            col_k_base,
                            col_v_base,
                            a.block_table,
                            a.rel_bias,
                            slm_s,
                            tail_loop.iv,
                            tail_loop.carried,
                        );
                        tail_loop.yield(next_s);
                    }

                    b.setFastMath(false);

                    // Finalize with optional sink and store output for valid rows.
                    const m_final_vec = tail_loop.results[0];
                    const l_final_vec = tail_loop.results[1];
                    inline for (0..dpas_m) |r| {
                        var row_if = b.openIf(rows.row_valid[r]);
                        {
                            const m_r = m_final_vec.extract(&.{@as(i64, r)});
                            const l_r = l_final_vec.extract(&.{@as(i64, r)});
                            const out_scale = common.finalizeScale(b, m_r, l_r, a.sinks, rows.q_idx_safe[r], rows.h_safe[r], cfg.has_sinks);
                            inline for (0..d_blocks) |db| {
                                const o_r = tail_loop.results[2 + db].extract(&.{@as(i64, r)});
                                b.memrefStore(
                                    o_r.mul(out_scale).to(cfg.dtype),
                                    a.out,
                                    .{ rows.q_idx_safe[r], rows.h_safe[r], d_sg_base.add(lane).add(@as(i64, db * 16)) },
                                );
                            }
                            row_if.close();
                        }
                    }

                    compute_if.elseBranch();
                }
                {
                    inline for (0..dpas_m) |r| {
                        var row_if = b.openIf(rows.row_valid[r]);
                        {
                            inline for (0..d_blocks) |db| {
                                b.memrefStore(
                                    zero_dt,
                                    a.out,
                                    .{ rows.q_idx_safe[r], rows.h_safe[r], d_sg_base.add(lane).add(@as(i64, db * 16)) },
                                );
                            }
                            row_if.close();
                        }
                    }
                    compute_if.close();
                }

                has_q_if.close();
            }

            active_blk_if.elseBranch();
        }
        {
            const pad_start = total_active.add(q_block_id_i32.sub(end_active_blocks).mul(bq_v));
            const group_i32 = b.constant(.i32, group);
            const active_m_v = b.constant(.i32, active_m_in_wg);
            const total_q_v = b.constant(.i32, cfg.total_q_tokens);
            const hkv_head_base = hkv.fromIndex(.i32).mul(group_i32);

            inline for (0..dpas_m) |r| {
                const m_local = m_base_i32.add(b.constant(.i32, @as(i32, @intCast(r))));
                const q_tok_off = m_local.div(group_i32);
                const hg_r = m_local.rem(group_i32);
                const q_idx_r = pad_start.add(q_tok_off);
                const is_pad_row = m_local.lt(active_m_v).bitAnd(q_idx_r.lt(total_q_v));
                var pad_if = b.openIf(is_pad_row);
                {
                    const q_i = q_idx_r.toIndex();
                    const h_i = hkv_head_base.add(hg_r).toIndex();
                    inline for (0..d_blocks) |db| {
                        b.memrefStore(zero_dt, a.out, .{ q_i, h_i, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                    }
                    pad_if.close();
                }
            }
            active_blk_if.close();
        }
    }
};

// =============================================================================
// CPU / MLIR verification tests (zero GPU)
// =============================================================================

fn verifyMlirIr(ir: [:0]const u8) !void {
    const ctx = try xe.newContext();
    defer ctx.deinit();
    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

test "PagedPrefillDpas emits verified MLIR for FP8 KV caches" {
    const allocator = std.testing.allocator;
    inline for (.{ .{ zml.DataType.bf16, DType.f8e4m3fn, 128 }, .{ zml.DataType.f16, DType.f8e5m2, 256 }, .{ zml.DataType.bf16, DType.f8e4m3fn, 48 } }) |tc| {
        const q_zml_dt = tc[0];
        const kv_xe_dt = tc[1];
        const hd: i64 = tc[2];
        const plan = choosePlan(128, 2, 16, 2, hd, 64);
        const cfg: PrefillConfig = .{
            .dtype = xe.from(q_zml_dt),
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 128,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = hd,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 16,
            .causal = true,
            .sliding_window = -1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
            .has_sinks = true,
            .bias_extent = 0,
            .n_m_sgs = plan.n_m_sgs,
            .n_d_sgs = plan.n_d_sgs,
            .grid_q_blocks = plan.grid_q_blocks,
        };
        const kv_cols = 2 * hd;
        const shapes = [_]zml.Shape{
            .init(.{ 128, 16, hd }, q_zml_dt),
            .init(.{ 512, @divExact(kv_cols, 4) }, .i32),
            .init(.{ 512, kv_cols }, .u8),
            .init(.{ 2, 16 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 128, 16 }, .f32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 128, 16, hd }, q_zml_dt),
        };
        const ir = try PagedPrefillDpas.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x16xi8>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x4xi32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "packed") == null);
        try verifyMlirIr(ir);
    }
}

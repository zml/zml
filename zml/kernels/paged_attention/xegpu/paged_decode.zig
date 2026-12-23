//! High-throughput Intel Xe2 (Battlemage, SIMD16) Split-K paged decode kernels.
//!
//! Hardware optimizations for Intel Arc Pro B70 (32 Xe2 cores / 256 XVEs):
//! - **Zero-SLM 2D block transpose load for K^T**: views `k_cache` (`bf16`/`f16`)
//!   zero-copy as 2D `i32` (`[num_pages * page_size, hkv * head_dim / 2]`) and
//!   issues `xegpu.load_nd` (`16x8xi32`, `transpose = [1, 0]`) + `vector.bitcast`
//!   directly into Xe2 XMX DPAS B register layout.
//! - **2D block VNNI-packed load for V**: views `v_cache` as 2D `bf16`/`f16`
//!   (`[num_pages * page_size, hkv * head_dim]`) and issues `xegpu.load_nd`
//!   (`16x16`, `packed = true`) directly into DPAS B layout.
//! - **Two-level Split-K (WG-internal SLM reduce + Grid-level 3D Split-K)**:
//!   packs `n_k_sgs` KV-split subgroups per workgroup so each Xe2 core hits full
//!   occupancy (avoiding the 1-SG/WG workgroup-slot bottleneck) and reduces local
//!   splits in SLM before writing global memory. For medium/large batches
//!   (`grid_splits == 1`), decode completes in a single kernel with zero `segm_o`
//!   global traffic.
//! - **32-key unrolled interior fast path (`BN = 32`)**: processes pairs of full
//!   16-key tiles per online-softmax update (halving `O` rescaling and `warpSum16`
//!   overhead, eliminating per-lane masking on interior tiles, and reusing one
//!   `block_table` lookup across both halves whenever `page_size >= 32`).
//! - **`hkv`-fastest grid order**: schedules all KV heads of the same sequence
//!   and split concurrently so interleaved `[page, k_chunk, hkv, hd]` cache lines
//!   hit L2 and DRAM row buffers together.
//! - **D-split multi-subgroup cooperation**: for wide heads (`head_dim = 256, 512`),
//!   splits `head_dim` across `head_dim / 128` subgroups per workgroup so each
//!   subgroup holds <= 128 dims of Q and O (<= 96 GRFs, zero register spills).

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
pub const rows_per_tile: i64 = 8;
/// Xe2 LSC 2D block-load surface height is 24-bit.
const max_surface_rows: i64 = 1 << 24;

pub const DecodeConfig = struct {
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
    /// Number of grid-level Split-K workgroups per `(token, head_tile)`.
    grid_splits: i64 = 1,
    /// Number of KV-split subgroups per workgroup (reduces in SLM).
    n_k_sgs: i64 = 1,
    /// Number of D-split subgroups per workgroup (`head_dim / 128` when `head_dim > 128`).
    n_d_sgs: i64 = 1,
    prefetch: bool = false,
};

pub const ReduceConfig = struct {
    dtype: DType,
    total_q_tokens: i64,
    num_heads: i64,
    head_dim: i64,
    num_splits: i64,
    n_d_sgs: i64,
    has_sinks: bool,
    num_seqs: i64,
};

pub const SplitPlan = struct {
    grid_splits: i64,
    n_k_sgs: i64,
    n_d_sgs: i64,
};

pub fn isEligible(dtype: DType, kv_dtype: DType, num_kv_heads: i64, head_dim: i64, page_size: i64, kv_rows: i64) bool {
    if (dtype != .bf16 and dtype != .f16) return false;
    if (kv_dtype != dtype and !common.isFp8(kv_dtype)) return false;
    if (page_size < 16 or @rem(page_size, 16) != 0) return false;
    if (head_dim < 16 or @rem(head_dim, 16) != 0) return false;
    if (kv_rows <= 0 or kv_rows >= max_surface_rows) return false;
    const kv_elem_bytes: i64 = if (common.isFp8(kv_dtype)) 1 else 2;
    const row_bytes = num_kv_heads * head_dim * kv_elem_bytes;
    if (row_bytes < 64 or @rem(row_bytes, 16) != 0) return false;
    if (head_dim <= 128) return true;
    return @rem(head_dim, 128) == 0 and head_dim <= 1024;
}

pub fn dSubgroups(head_dim: i64) i64 {
    if (head_dim <= 128) return 1;
    return @divExact(head_dim, 128);
}

/// Chooses `(grid_splits, n_k_sgs, n_d_sgs)` to saturate the device's Xe2 cores
/// (`core_count`, falling back to 32 Xe cores if <= 0) while minimizing global
/// Split-K reduction overhead.
pub fn chooseSplitPlan(
    total_q_tokens: i64,
    num_kv_heads: i64,
    group: i64,
    head_dim: i64,
    max_blocks: i64,
    page_size: i64,
    core_count: i64,
) SplitPlan {
    const xe_cores = common.normalizeXeCores(core_count);
    const hg_tiles = @divTrunc(group + rows_per_tile - 1, rows_per_tile);
    const n_d_sgs = dSubgroups(head_dim);
    const max_tiles = max_blocks * @divExact(page_size, tile_k);
    const base_wgs = total_q_tokens * num_kv_heads * hg_tiles;
    const target_wgs_base = xe_cores * 4;
    const target_sgs = xe_cores * 32;

    // For wide heads (hd=256, 512), n_d_sgs is already 2 or 4 subgroups/WG.
    // Use grid-level Split-K (no WG-internal K-split needed to keep barrier logic minimal).
    if (n_d_sgs > 1) {
        if (max_tiles <= 4) return .{ .grid_splits = 1, .n_k_sgs = 1, .n_d_sgs = n_d_sgs };
        const base_sgs = base_wgs * n_d_sgs;
        if (base_sgs >= target_sgs) return .{ .grid_splits = 1, .n_k_sgs = 1, .n_d_sgs = n_d_sgs };
        const desired = @divTrunc(target_sgs + base_sgs - 1, base_sgs);
        const max_useful = @max(1, @divTrunc(max_tiles, 2));
        const cap: i64 = @min(128, @max(32, xe_cores * 2));
        const s = @min(@min(desired, max_useful), cap);
        var p: i64 = 1;
        while (p < s and p * 2 <= cap and p * 2 <= max_tiles) p *= 2;
        return .{ .grid_splits = p, .n_k_sgs = 1, .n_d_sgs = n_d_sgs };
    }

    // For hd <= 128 (n_d_sgs == 1), pack multiple KV-split subgroups into each WG
    // so every WG has 4-8 subgroups (optimal Xe2 occupancy) and reduces in SLM.
    if (max_tiles <= 4) return .{ .grid_splits = 1, .n_k_sgs = 1, .n_d_sgs = 1 };

    // For short sequences (<= 32 tiles = 512 tokens) with enough base WGs, a single kernel
    // with 8 WG-internal KV subgroups avoids the 2nd reduce kernel launch overhead.
    const min_short_wgs = @max(4, @divTrunc(xe_cores, 4));
    if (max_tiles <= 32 and base_wgs >= min_short_wgs) {
        const k_sgs: i64 = if (max_tiles >= 16) 8 else 4;
        return .{ .grid_splits = 1, .n_k_sgs = k_sgs, .n_d_sgs = 1 };
    }

    // Aim for >= 4 WGs/Xe-core and >= 32 SGs/Xe-core across all active Xe cores.
    const n_k_sgs: i64 = if (max_tiles >= 16)
        (if (base_wgs >= target_wgs_base) @as(i64, 8) else @as(i64, 4))
    else
        @as(i64, 2);

    const target_wgs: i64 = @max(target_wgs_base, @divTrunc(target_sgs + n_k_sgs - 1, n_k_sgs));
    if (base_wgs >= target_wgs) {
        return .{ .grid_splits = 1, .n_k_sgs = n_k_sgs, .n_d_sgs = 1 };
    }
    const desired_grid = @divTrunc(target_wgs + base_wgs - 1, base_wgs);
    const max_useful_grid = @max(1, @divTrunc(max_tiles, n_k_sgs * 2));
    const max_cap: i64 = @min(64, @max(16, xe_cores));
    const cap_grid: i64 = if (base_wgs <= 4) max_cap else @divTrunc(max_cap, 2);
    const gs = @min(@min(desired_grid, max_useful_grid), cap_grid);
    var p: i64 = 1;
    while (p < gs and p * 2 <= cap_grid and p * 2 * n_k_sgs <= max_tiles) p *= 2;
    return .{ .grid_splits = p, .n_k_sgs = n_k_sgs, .n_d_sgs = 1 };
}

const KvSpan = struct {
    seq_id: Value,
    q_pos: Value,
    kv_lo: Value,
    kv_hi: Value,
    has_keys: Value,
};

fn computeKvSpan(
    b: *Builder,
    query_start_len: Value,
    seq_lens: Value,
    q_idx_i32: Value,
    cfg: DecodeConfig,
) KvSpan {
    const seq_id = common.findSeqId(b, query_start_len, q_idx_i32, cfg.num_seqs);
    const q_start = b.memrefLoad(query_start_len, .{seq_id});
    const q_end = b.memrefLoad(query_start_len, .{seq_id.add(1)});
    const q_len = q_end.sub(q_start);
    const seq_len = b.memrefLoad(seq_lens, .{seq_id});
    const q_pos = seq_len.sub(q_len).add(q_idx_i32.sub(q_start));

    const zero = b.constant(.i32, 0);
    const kv_hi_raw = if (cfg.causal) seq_len.min(q_pos.add(1)) else seq_len;
    const kv_hi = kv_hi_raw.max(zero);
    const kv_lo = if (cfg.sliding_window >= 0)
        q_pos.add(1).sub(b.constant(.i32, cfg.sliding_window)).max(zero)
    else
        zero;
    const has_keys = seq_len.gt(zero).bitAnd(kv_lo.lt(kv_hi));

    return .{
        .seq_id = seq_id,
        .q_pos = q_pos,
        .kv_lo = kv_lo,
        .kv_hi = kv_hi,
        .has_keys = has_keys,
    };
}

fn loadVTile(b: *Builder, v_src: Value, lane: Value, row: Value, col: Value, cfg: DecodeConfig) Value {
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
    cfg: DecodeConfig,
    q_frags: [d_blocks]Value,
    k_src: Value,
    lane: Value,
    row: Value,
    col_k_base: Value,
) Value {
    var s_acc = b.splat(&.{rows_per_tile}, .f32, 0.0);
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
            const k_i32_vec = k_src.load(.{ row, col_k_base.add(@as(i64, db * 8)) }, .{
                .transpose = &.{ 1, 0 },
                .l1_hint = .cached,
                .l2_hint = .cached,
            });
            s_acc = b.dpas(q_frags[db], k_i32_vec.bitCast(cfg.dtype), s_acc, .{});
        }
    }
    return s_acc;
}

/// Processes one general (possibly partial boundary) 16-key tile and returns updated state.
fn processSingleTile(
    comptime d_blocks: usize,
    b: *Builder,
    cfg: DecodeConfig,
    active_rows: usize,
    group: i64,
    q_idx: Value,
    hkv: Value,
    hg_base: Value,
    max_head_idx: Value,
    lane: Value,
    lane_i32: Value,
    d_sg: Value,
    span: KvSpan,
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
    const scale_log2e_v = b.splat(&.{rows_per_tile}, .f32, cfg.scale * log2e);

    const row = common.computeTileRow(b, block_table, span.seq_id, t_idx, cfg.page_size);

    var s_acc = accumQkTile(d_blocks, b, cfg, q_frags, td_k, lane, row, col_k_base);

    if (cfg.n_d_sgs > 1) {
        for (0..active_rows) |r| {
            b.memrefStore(s_acc.extract(&.{@as(i64, @intCast(r))}), slm_s, .{ d_sg, @as(i64, @intCast(r)), lane });
        }
        b.fence(.slm, .workgroup);
        b.barrier();
        var s_sum = b.splat(&.{rows_per_tile}, .f32, 0.0);
        for (0..active_rows) |r| {
            var acc_r = b.memrefLoad(slm_s, .{ @as(i64, 0), @as(i64, @intCast(r)), lane });
            var sg_i: i64 = 1;
            while (sg_i < cfg.n_d_sgs) : (sg_i += 1) {
                acc_r = acc_r.add(b.memrefLoad(slm_s, .{ sg_i, @as(i64, @intCast(r)), lane }));
            }
            s_sum = s_sum.insert(&.{@as(i64, @intCast(r))}, acc_r);
        }
        s_acc = s_sum;
        b.barrier();
    }

    const s_scaled = s_acc.mul(scale_log2e_v);
    const tile_k_start = t_idx.fromIndex(.i32).mul(b.constant(.i32, tile_k));
    const k_pos_lane = tile_k_start.add(lane_i32);
    const lane_valid = k_pos_lane.ge(span.kv_lo).bitAnd(k_pos_lane.lt(span.kv_hi));

    const m_old_vec = state[0];
    const l_old_vec = state[1];
    var m_next_vec = b.splat(&.{rows_per_tile}, .f32, neg_large);
    var l_next_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
    var alpha_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
    var p_frag = b.splat(&.{rows_per_tile}, cfg.dtype, 0.0);

    for (0..active_rows) |r| {
        var score = s_scaled.extract(&.{@as(i64, @intCast(r))});
        if (cfg.bias_extent > 0) {
            const hg = hg_base.add(@as(i64, @intCast(r)));
            const h_safe = hkv.mul(group).add(hg).min(max_head_idx);
            const dist = span.q_pos.sub(k_pos_lane);
            score = score.add(common.loadRelBiasLog2(b, rel_bias, q_idx, h_safe, dist, lane_valid, cfg.bias_extent));
        }
        const masked_score = lane_valid.select(score, neg_large_v);
        const m_tile = common.warpMax16(masked_score);
        const m_old = m_old_vec.extract(&.{@as(i64, @intCast(r))});
        const l_old = l_old_vec.extract(&.{@as(i64, @intCast(r))});
        const is_first = l_old.eq(zero_f);
        const m_new = is_first.select(m_tile, common.fmax(m_old, m_tile));
        const m_diff = is_first.select(zero_f, m_old.sub(m_new));
        const alpha = is_first.select(zero_f, m_diff.exp2());

        const s_diff = lane_valid.select(score.sub(m_new), b.constant(.f32, -1000.0));
        const p_f32 = lane_valid.select(s_diff.exp2(), zero_f);
        const l_tile = common.warpSum16(p_f32);
        const l_new = l_old.mul(alpha).add(l_tile);

        m_next_vec = m_next_vec.insert(&.{@as(i64, @intCast(r))}, m_new);
        l_next_vec = l_next_vec.insert(&.{@as(i64, @intCast(r))}, l_new);
        alpha_vec = alpha_vec.insert(&.{@as(i64, @intCast(r))}, alpha);
        p_frag = p_frag.insert(&.{@as(i64, @intCast(r))}, p_f32.to(cfg.dtype));
    }

    var next_state: [2 + d_blocks]Value = undefined;
    next_state[0] = m_next_vec;
    next_state[1] = l_next_vec;
    inline for (0..d_blocks) |db| {
        const o_scaled = state[2 + db].mul(alpha_vec);
        const v_raw = loadVTile(b, td_v, lane, row, col_v_base.add(@as(i64, db * 16)), cfg);
        var v_masked = v_raw;
        inline for (0..tile_k) |kk| {
            const kp = tile_k_start.add(b.constant(.i32, @as(i32, @intCast(kk))));
            const kv_ok = kp.ge(span.kv_lo).bitAnd(kp.lt(span.kv_hi));
            const elem = v_raw.extract(&.{@as(i64, @intCast(kk))});
            v_masked = v_masked.insert(&.{@as(i64, @intCast(kk))}, kv_ok.select(elem, zero_dt));
        }
        next_state[2 + db] = b.dpas(p_frag, v_masked, o_scaled, .{});
    }
    return next_state;
}

/// Processes a PAIR of fully valid interior 16-key tiles (`t_idx` and `t_idx + 1`,
/// 32 keys total) with ZERO masking and a single online-softmax rescaling of O!
fn processInteriorPair(
    comptime d_blocks: usize,
    b: *Builder,
    cfg: DecodeConfig,
    active_rows: usize,
    group: i64,
    q_idx: Value,
    hkv: Value,
    hg_base: Value,
    max_head_idx: Value,
    lane: Value,
    lane_i32: Value,
    d_sg: Value,
    span: KvSpan,
    q_frags: [d_blocks]Value,
    td_k: Value,
    td_v: Value,
    col_k_base: Value,
    col_v_base: Value,
    block_table: Value,
    rel_bias: Value,
    slm_s: Value,
    t_idx: Value,
    t_step: i64,
    state: [2 + d_blocks]Value,
) [2 + d_blocks]Value {
    const zero_f = b.constant(.f32, 0.0);
    const scale_log2e_v = b.splat(&.{rows_per_tile}, .f32, cfg.scale * log2e);

    const tiles_per_page = @divExact(cfg.page_size, tile_k);
    const row0 = common.computeTileRow(b, block_table, span.seq_id, t_idx, cfg.page_size);
    // When t_step == 1 and tiles_per_page is even (>= 2), caller aligns int_start to even so
    // t_idx and t_idx + 1 are guaranteed to lie in the same physical page.
    const row1 = if (t_step == 1 and tiles_per_page >= 2 and @rem(tiles_per_page, 2) == 0)
        row0.add(tile_k)
    else
        common.computeTileRow(b, block_table, span.seq_id, t_idx.add(t_step), cfg.page_size);

    // 1. Compute S0 = Q @ K0^T and S1 = Q @ K1^T.
    var s0_acc = accumQkTile(d_blocks, b, cfg, q_frags, td_k, lane, row0, col_k_base);
    var s1_acc = accumQkTile(d_blocks, b, cfg, q_frags, td_k, lane, row1, col_k_base);

    if (cfg.n_d_sgs > 1) {
        for (0..active_rows) |r| {
            b.memrefStore(s0_acc.extract(&.{@as(i64, @intCast(r))}), slm_s, .{ d_sg, @as(i64, @intCast(r)), lane });
            b.memrefStore(s1_acc.extract(&.{@as(i64, @intCast(r))}), slm_s, .{ d_sg, @as(i64, @intCast(active_rows + r)), lane });
        }
        b.fence(.slm, .workgroup);
        b.barrier();
        var s0_sum = b.splat(&.{rows_per_tile}, .f32, 0.0);
        var s1_sum = b.splat(&.{rows_per_tile}, .f32, 0.0);
        for (0..active_rows) |r| {
            var a0 = b.memrefLoad(slm_s, .{ @as(i64, 0), @as(i64, @intCast(r)), lane });
            var a1 = b.memrefLoad(slm_s, .{ @as(i64, 0), @as(i64, @intCast(active_rows + r)), lane });
            var sg_i: i64 = 1;
            while (sg_i < cfg.n_d_sgs) : (sg_i += 1) {
                a0 = a0.add(b.memrefLoad(slm_s, .{ sg_i, @as(i64, @intCast(r)), lane }));
                a1 = a1.add(b.memrefLoad(slm_s, .{ sg_i, @as(i64, @intCast(active_rows + r)), lane }));
            }
            s0_sum = s0_sum.insert(&.{@as(i64, @intCast(r))}, a0);
            s1_sum = s1_sum.insert(&.{@as(i64, @intCast(r))}, a1);
        }
        s0_acc = s0_sum;
        s1_acc = s1_sum;
        b.barrier();
    }

    // 2. Joint 32-key online softmax (ONE rescaling of O and ONE warpSum16 per 32 keys!).
    const s0_scaled = s0_acc.mul(scale_log2e_v);
    const s1_scaled = s1_acc.mul(scale_log2e_v);
    const k0_pos = if (cfg.bias_extent > 0) t_idx.fromIndex(.i32).mul(b.constant(.i32, tile_k)).add(lane_i32) else undefined;
    const k1_pos = if (cfg.bias_extent > 0) k0_pos.add(b.constant(.i32, t_step * tile_k)) else undefined;

    const m_old_vec = state[0];
    const l_old_vec = state[1];
    var m_next_vec = b.splat(&.{rows_per_tile}, .f32, neg_large);
    var l_next_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
    var alpha_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
    var p0_frag = b.splat(&.{rows_per_tile}, cfg.dtype, 0.0);
    var p1_frag = b.splat(&.{rows_per_tile}, cfg.dtype, 0.0);

    for (0..active_rows) |r| {
        var sc0 = s0_scaled.extract(&.{@as(i64, @intCast(r))});
        var sc1 = s1_scaled.extract(&.{@as(i64, @intCast(r))});
        if (cfg.bias_extent > 0) {
            const hg = hg_base.add(@as(i64, @intCast(r)));
            const h_safe = hkv.mul(group).add(hg).min(max_head_idx);
            const true_v = b.constant(.i1, true);
            sc0 = sc0.add(common.loadRelBiasLog2(b, rel_bias, q_idx, h_safe, span.q_pos.sub(k0_pos), true_v, cfg.bias_extent));
            sc1 = sc1.add(common.loadRelBiasLog2(b, rel_bias, q_idx, h_safe, span.q_pos.sub(k1_pos), true_v, cfg.bias_extent));
        }
        const m_pair = common.warpMax16(common.fmax(sc0, sc1));
        const m_old = m_old_vec.extract(&.{@as(i64, @intCast(r))});
        const l_old = l_old_vec.extract(&.{@as(i64, @intCast(r))});
        const is_first = l_old.eq(zero_f);
        const m_new = is_first.select(m_pair, common.fmax(m_old, m_pair));
        const m_diff = is_first.select(zero_f, m_old.sub(m_new));
        const alpha = is_first.select(zero_f, m_diff.exp2());

        const p0_f32 = sc0.sub(m_new).exp2();
        const p1_f32 = sc1.sub(m_new).exp2();
        const l_pair = common.warpSum16(p0_f32.add(p1_f32));
        const l_new = l_old.mul(alpha).add(l_pair);

        m_next_vec = m_next_vec.insert(&.{@as(i64, @intCast(r))}, m_new);
        l_next_vec = l_next_vec.insert(&.{@as(i64, @intCast(r))}, l_new);
        alpha_vec = alpha_vec.insert(&.{@as(i64, @intCast(r))}, alpha);
        p0_frag = p0_frag.insert(&.{@as(i64, @intCast(r))}, p0_f32.to(cfg.dtype));
        p1_frag = p1_frag.insert(&.{@as(i64, @intCast(r))}, p1_f32.to(cfg.dtype));
    }

    // 3. Accumulate O = O * alpha + P0 @ V0 + P1 @ V1 (ZERO masking!).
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

// =============================================================================
// PagedDecodeDirect: single-kernel decode (grid_splits == 1, optional WG SLM reduce)
// =============================================================================

pub const PagedDecodeDirect = struct {
    pub const Kernel = xe.Kernel(DecodeConfig, .{
        .name = "xegpu_paged_decode_direct",
        .inputs = &.{ "q", "k_i32", "v_2d", "block_table", "seq_lens", "query_start_len", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: DecodeConfig) FinishError!void {
        std.debug.assert(cfg.grid_splits == 1);
        const d_blocks_per_sg = @divExact(@divExact(cfg.head_dim, cfg.n_d_sgs), 16);
        switch (d_blocks_per_sg) {
            1 => try runDecodeImpl(1, false, b, cfg),
            2 => try runDecodeImpl(2, false, b, cfg),
            3 => try runDecodeImpl(3, false, b, cfg),
            4 => try runDecodeImpl(4, false, b, cfg),
            5 => try runDecodeImpl(5, false, b, cfg),
            6 => try runDecodeImpl(6, false, b, cfg),
            7 => try runDecodeImpl(7, false, b, cfg),
            8 => try runDecodeImpl(8, false, b, cfg),
            else => unreachable,
        }
    }
};

// =============================================================================
// PagedDecodeSplitK: 3D Split-K decode (grid_splits > 1, optional WG SLM reduce)
// =============================================================================

pub const PagedDecodeSplitK = struct {
    pub const Kernel = xe.Kernel(DecodeConfig, .{
        .name = "xegpu_paged_decode_splitk",
        .inputs = &.{ "q", "k_i32", "v_2d", "block_table", "seq_lens", "query_start_len", "rel_bias" },
        .outputs = &.{ "segm_o", "segm_m", "segm_l" },
        .run = run,
    });

    fn run(b: *Builder, cfg: DecodeConfig) FinishError!void {
        std.debug.assert(cfg.grid_splits > 1);
        const d_blocks_per_sg = @divExact(@divExact(cfg.head_dim, cfg.n_d_sgs), 16);
        switch (d_blocks_per_sg) {
            1 => try runDecodeImpl(1, true, b, cfg),
            2 => try runDecodeImpl(2, true, b, cfg),
            3 => try runDecodeImpl(3, true, b, cfg),
            4 => try runDecodeImpl(4, true, b, cfg),
            5 => try runDecodeImpl(5, true, b, cfg),
            6 => try runDecodeImpl(6, true, b, cfg),
            7 => try runDecodeImpl(7, true, b, cfg),
            8 => try runDecodeImpl(8, true, b, cfg),
            else => unreachable,
        }
    }
};

fn runDecodeImpl(
    comptime d_blocks: usize,
    comptime is_split_k: bool,
    b: *Builder,
    cfg: DecodeConfig,
) FinishError!void {
    const group = @divExact(cfg.num_heads, cfg.num_kv_heads);
    const hg_tiles = @divTrunc(group + rows_per_tile - 1, rows_per_tile);
    const active_rows: usize = @intCast(@min(rows_per_tile, group));
    const n_d_sgs = cfg.n_d_sgs;
    const n_k_sgs = cfg.n_k_sgs;
    std.debug.assert(n_d_sgs == 1 or n_k_sgs == 1);

    const d_per_sg: i64 = @intCast(d_blocks * 16);
    const fp8_kv = common.isFp8(cfg.kv_dtype);
    const d_per_sg_i32: i64 = if (fp8_kv) @intCast(d_blocks * 4) else @intCast(d_blocks * 8);

    const a = if (is_split_k) PagedDecodeSplitK.Kernel.args(b) else PagedDecodeDirect.Kernel.args(b);

    // hkv-fastest grid order: blockId(.x) = h_blk, blockId(.y) = q_idx, blockId(.z) = grid_split_idx!
    const h_blk = b.blockId(.x);
    const q_idx = b.blockId(.y);
    const grid_split_idx = if (is_split_k) b.blockId(.z) else b.index(0);

    const tid = b.threadId(.x);
    const multi_sg = (n_d_sgs > 1) or (n_k_sgs > 1);
    const lane = if (multi_sg) tid.remUnsigned(16) else tid;
    const lane_i32 = lane.fromIndex(.i32);
    const sg = if (multi_sg) tid.divUnsigned(16) else b.index(0);
    const d_sg = if (n_d_sgs > 1) sg else b.index(0);
    const k_sg = if (n_k_sgs > 1) sg else b.index(0);
    const d_sg_base = if (n_d_sgs > 1) d_sg.mul(d_per_sg) else b.index(0);

    const hkv = if (hg_tiles > 1) h_blk.divUnsigned(hg_tiles) else h_blk;
    const hg_base = if (hg_tiles > 1) h_blk.remUnsigned(hg_tiles).mul(rows_per_tile) else b.index(0);
    const group_idx = b.index(group);
    const max_head_idx = b.index(cfg.num_heads - 1);

    const q_idx_i32 = q_idx.fromIndex(.i32);
    const total_active = b.memrefLoad(a.query_start_len, .{cfg.num_seqs});
    const is_active = q_idx_i32.lt(total_active);

    // Static SLM allocations:
    // - When n_d_sgs > 1: partial scores for 2 tiles (pair) across d_sgs: [n_d_sgs, 2 * active_rows, 16]
    // - When n_k_sgs > 1: WG-internal Split-K reduction across k_sgs: slm_o, slm_m, slm_l
    const slm_s = if (n_d_sgs > 1)
        b.allocSlm(.f32, &.{ n_d_sgs, @as(i64, @intCast(2 * active_rows)), tile_k })
    else
        undefined;
    const slm_o = if (n_k_sgs > 1)
        b.allocSlm(.f32, &.{ n_k_sgs, @as(i64, @intCast(active_rows)), d_per_sg })
    else
        undefined;
    const slm_m = if (n_k_sgs > 1)
        b.allocSlm(.f32, &.{ n_k_sgs, @as(i64, @intCast(active_rows)) })
    else
        undefined;
    const slm_l = if (n_k_sgs > 1)
        b.allocSlm(.f32, &.{ n_k_sgs, @as(i64, @intCast(active_rows)) })
    else
        undefined;

    const zero_f = b.constant(.f32, 0.0);
    const neg_large_v = b.constant(.f32, neg_large);
    const zero_dt = b.constant(cfg.dtype, 0.0);

    var active_if = b.openIfElse(is_active, .{});
    {
        const span = computeKvSpan(b, a.query_start_len, a.seq_lens, q_idx_i32, cfg);
        const first_tile = span.kv_lo.div(b.constant(.i32, tile_k));
        const last_tile_excl = span.kv_hi.add(b.constant(.i32, tile_k - 1)).div(b.constant(.i32, tile_k));

        // Compute this workgroup's tile range [wg_tile_lo, wg_tile_hi) across grid_splits,
        // then stride k_sg = 0..n_k_sgs-1 across tiles in lockstep (coalesced block_table +
        // page-cooperative DRAM bursts for page_size >= 32!).
        const wg_tile_lo, const wg_tile_hi = if (cfg.grid_splits > 1) blk: {
            const total_tiles = last_tile_excl.sub(first_tile);
            const gs_v = b.constant(.i32, cfg.grid_splits);
            const tiles_per_wg = total_tiles.add(gs_v.sub(1)).div(gs_v);
            const lo = first_tile.add(grid_split_idx.fromIndex(.i32).mul(tiles_per_wg));
            const hi = lo.add(tiles_per_wg).min(last_tile_excl);
            break :blk .{ lo, hi };
        } else .{ first_tile, last_tile_excl };

        const my_start = if (n_k_sgs > 1) wg_tile_lo.add(k_sg.fromIndex(.i32)) else wg_tile_lo;
        const has_work = span.has_keys.bitAnd(my_start.lt(wg_tile_hi));

        const N_STATE = 2 + d_blocks;
        var state_types: [N_STATE]*const mlir.Type = undefined;
        inline for (0..N_STATE) |i| state_types[i] = b.vectorTy(&.{rows_per_tile}, .f32);

        var work_if = b.openIfElse(has_work, state_types);
        {
            // Load Q[active_rows, d_per_sg] into d_blocks x vector<8 x dtype>.
            var q_frags: [d_blocks]Value = undefined;
            inline for (0..d_blocks) |db| {
                var qf = b.splat(&.{rows_per_tile}, cfg.dtype, 0.0);
                const d_idx = d_sg_base.add(lane).add(@as(i64, db * 16));
                for (0..active_rows) |r| {
                    const hg = hg_base.add(@as(i64, @intCast(r)));
                    if (hg_tiles > 1) {
                        const row_valid = hg.lt(group_idx);
                        const h_safe = hkv.mul(group).add(hg).min(max_head_idx);
                        const loaded = b.memrefLoad(a.q, .{ q_idx, h_safe, d_idx });
                        qf = qf.insert(&.{@as(i64, @intCast(r))}, row_valid.select(loaded, zero_dt));
                    } else {
                        const h = hkv.mul(group).add(hg);
                        const loaded = b.memrefLoad(a.q, .{ q_idx, h, d_idx });
                        qf = qf.insert(&.{@as(i64, @intCast(r))}, loaded);
                    }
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

            var init_state: [N_STATE]Value = undefined;
            init_state[0] = b.splat(&.{rows_per_tile}, .f32, neg_large);
            init_state[1] = b.splat(&.{rows_per_tile}, .f32, 0.0);
            inline for (0..d_blocks) |db| {
                init_state[2 + db] = b.splat(&.{rows_per_tile}, .f32, 0.0);
            }

            b.setFastMath(true);

            // Split strided sequence {my_start, my_start + step, ...} < wg_tile_hi into:
            //   1. Leading partial tile (if my_start < full_lo_all, or parity alignment for step==1)
            //   2. Interior full tile pairs (t, t + step) in steps of 2 * step (BN = 32, ZERO masking!)
            //   3. Trailing odd interior / partial tile(s)
            const step_i32 = b.constant(.i32, n_k_sgs);
            const full_lo_all = span.kv_lo.add(b.constant(.i32, tile_k - 1)).div(b.constant(.i32, tile_k));
            const full_hi_all = span.kv_hi.div(b.constant(.i32, tile_k));
            const tiles_per_page = @divExact(cfg.page_size, tile_k);

            const int_start_raw = my_start.lt(full_lo_all).select(my_start.add(step_i32), my_start);
            // When n_k_sgs == 1 and tiles_per_page is even (>= 2), align int_start to even
            // so (t, t+1) always share the same physical page.
            const int_start = if (n_k_sgs == 1 and tiles_per_page >= 2 and @rem(tiles_per_page, 2) == 0)
                int_start_raw.add(int_start_raw.bitAnd(b.constant(.i32, 1))).min(wg_tile_hi)
            else
                int_start_raw.min(wg_tile_hi);

            const int_hi_bound = wg_tile_hi.min(full_hi_all).max(int_start);
            const int_span = int_hi_bound.sub(int_start);
            const num_int = int_span.add(step_i32.sub(b.constant(.i32, 1))).div(step_i32);
            const num_pairs = num_int.shrS(b.constant(.i32, 1));
            const pair_end = int_start.add(num_pairs.mul(b.constant(.i32, 2 * n_k_sgs)));

            // 1. Leading partial / alignment tile(s) [my_start, int_start) step n_k_sgs
            var lead_loop = b.openFor(my_start.toIndex(), int_start.toIndex(), b.index(n_k_sgs), init_state);
            {
                const next_s = processSingleTile(
                    d_blocks,
                    b,
                    cfg,
                    active_rows,
                    group,
                    q_idx,
                    hkv,
                    hg_base,
                    max_head_idx,
                    lane,
                    lane_i32,
                    d_sg,
                    span,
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

            // 2. Hot interior loop: pairs (t, t + n_k_sgs) of full 16-key tiles (ZERO masking!)
            var pair_loop = b.openFor(int_start.toIndex(), pair_end.toIndex(), b.index(2 * n_k_sgs), lead_loop.results);
            {
                const next_s = processInteriorPair(
                    d_blocks,
                    b,
                    cfg,
                    active_rows,
                    group,
                    q_idx,
                    hkv,
                    hg_base,
                    max_head_idx,
                    lane,
                    lane_i32,
                    d_sg,
                    span,
                    q_frags,
                    td_k,
                    td_v,
                    col_k_base,
                    col_v_base,
                    a.block_table,
                    a.rel_bias,
                    slm_s,
                    pair_loop.iv,
                    n_k_sgs,
                    pair_loop.carried,
                );
                pair_loop.yield(next_s);
            }

            // 3. Trailing odd interior / partial tile(s) [pair_end, wg_tile_hi) step n_k_sgs
            var tail_loop = b.openFor(pair_end.toIndex(), wg_tile_hi.toIndex(), b.index(n_k_sgs), pair_loop.results);
            {
                const next_s = processSingleTile(
                    d_blocks,
                    b,
                    cfg,
                    active_rows,
                    group,
                    q_idx,
                    hkv,
                    hg_base,
                    max_head_idx,
                    lane,
                    lane_i32,
                    d_sg,
                    span,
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
            work_if.yieldThen(tail_loop.results);
        }
        {
            var empty_state: [N_STATE]Value = undefined;
            empty_state[0] = b.splat(&.{rows_per_tile}, .f32, neg_large);
            empty_state[1] = b.splat(&.{rows_per_tile}, .f32, 0.0);
            inline for (0..d_blocks) |db| {
                empty_state[2 + db] = b.splat(&.{rows_per_tile}, .f32, 0.0);
            }
            work_if.yieldElse(empty_state);
        }

        const sg_m_vec = work_if.results[0];
        const sg_l_vec = work_if.results[1];

        if (n_k_sgs > 1) {
            // WG-internal SLM reduction across k_sg = 0..n_k_sgs-1!
            for (0..active_rows) |r| {
                inline for (0..d_blocks) |db| {
                    const o_r = work_if.results[2 + db].extract(&.{@as(i64, @intCast(r))});
                    b.memrefStore(o_r, slm_o, .{ k_sg, @as(i64, @intCast(r)), lane.add(@as(i64, db * 16)) });
                }
            }
            var lane0_if = b.openIf(lane.eq(b.index(0)));
            {
                for (0..active_rows) |r| {
                    b.memrefStore(sg_m_vec.extract(&.{@as(i64, @intCast(r))}), slm_m, .{ k_sg, @as(i64, @intCast(r)) });
                    b.memrefStore(sg_l_vec.extract(&.{@as(i64, @intCast(r))}), slm_l, .{ k_sg, @as(i64, @intCast(r)) });
                }
                lane0_if.close();
            }
            b.fence(.slm, .workgroup);
            b.barrier();

            // Distribute active_rows across subgroups in parallel!
            // Subgroup `k_sg` reduces rows `r = k_sg, k_sg + n_k_sgs, ...` (at most 1-2 rows per SG!).
            var r_off: usize = 0;
            while (r_off < active_rows) : (r_off += @intCast(n_k_sgs)) {
                const r_idx = k_sg.add(@as(i64, @intCast(r_off)));
                var r_if = b.openIf(r_idx.lt(b.index(@intCast(active_rows))));
                {
                    const hg = hg_base.add(r_idx);
                    var hg_ok_if = b.openIf(hg.lt(group_idx));
                    {
                        const h = hkv.mul(group).add(hg);
                        // Pass 1: find max m across k_sgs for row r_idx.
                        var m_max = neg_large_v;
                        var any_nz = b.constant(.i1, false);
                        var ks: i64 = 0;
                        while (ks < n_k_sgs) : (ks += 1) {
                            const l_k = b.memrefLoad(slm_l, .{ ks, r_idx });
                            const m_k = b.memrefLoad(slm_m, .{ ks, r_idx });
                            const valid_k = l_k.gt(zero_f);
                            m_max = valid_k.select(common.fmax(m_max, m_k), m_max);
                            any_nz = any_nz.bitOr(valid_k);
                        }

                        // Pass 2: weighted sum across k_sgs.
                        var l_acc = zero_f;
                        var o_acc: [d_blocks]Value = undefined;
                        inline for (0..d_blocks) |db| o_acc[db] = zero_f;
                        ks = 0;
                        while (ks < n_k_sgs) : (ks += 1) {
                            const l_k = b.memrefLoad(slm_l, .{ ks, r_idx });
                            const m_k = b.memrefLoad(slm_m, .{ ks, r_idx });
                            const valid_k = l_k.gt(zero_f);
                            const diff_k = valid_k.select(m_k.sub(m_max), b.constant(.f32, -1000.0));
                            const w_k = valid_k.select(diff_k.exp2(), zero_f);
                            l_acc = l_acc.add(l_k.mul(w_k));
                            inline for (0..d_blocks) |db| {
                                const o_k = b.memrefLoad(slm_o, .{ ks, r_idx, lane.add(@as(i64, db * 16)) });
                                o_acc[db] = o_acc[db].add(o_k.mul(w_k));
                            }
                        }

                        if (is_split_k) {
                            inline for (0..d_blocks) |db| {
                                b.memrefStore(o_acc[db], a.segm_o, .{ q_idx, h, grid_split_idx, lane.add(@as(i64, db * 16)) });
                            }
                            var l0 = b.openIf(lane.eq(b.index(0)));
                            {
                                b.memrefStore(any_nz.select(m_max, neg_large_v), a.segm_m, .{ q_idx, h, grid_split_idx });
                                b.memrefStore(l_acc, a.segm_l, .{ q_idx, h, grid_split_idx });
                                l0.close();
                            }
                        } else {
                            const out_scale = common.finalizeScale(b, m_max, l_acc, a.sinks, q_idx, h, cfg.has_sinks);
                            inline for (0..d_blocks) |db| {
                                b.memrefStore(o_acc[db].mul(out_scale).to(cfg.dtype), a.out, .{ q_idx, h, lane.add(@as(i64, db * 16)) });
                            }
                        }
                        hg_ok_if.close();
                    }
                    r_if.close();
                }
            }
        } else if (is_split_k) {
            // Direct write from each d_sg to segm_o, and d_sg==0 && lane==0 to segm_m/l.
            for (0..active_rows) |r| {
                const hg = hg_base.add(@as(i64, @intCast(r)));
                if (hg_tiles > 1) {
                    var row_if = b.openIf(hg.lt(group_idx));
                    {
                        const h = hkv.mul(group).add(hg);
                        inline for (0..d_blocks) |db| {
                            const o_r = work_if.results[2 + db].extract(&.{@as(i64, @intCast(r))});
                            b.memrefStore(o_r, a.segm_o, .{ q_idx, h, grid_split_idx, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                        }
                        row_if.close();
                    }
                } else {
                    const h = hkv.mul(group).add(hg);
                    inline for (0..d_blocks) |db| {
                        const o_r = work_if.results[2 + db].extract(&.{@as(i64, @intCast(r))});
                        b.memrefStore(o_r, a.segm_o, .{ q_idx, h, grid_split_idx, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                    }
                }
            }
            const is_writer = if (n_d_sgs > 1)
                d_sg.eq(b.index(0)).bitAnd(lane.eq(b.index(0)))
            else
                lane.eq(b.index(0));
            var w_if = b.openIf(is_writer);
            {
                for (0..active_rows) |r| {
                    const hg = hg_base.add(@as(i64, @intCast(r)));
                    const m_r = sg_m_vec.extract(&.{@as(i64, @intCast(r))});
                    const l_r = sg_l_vec.extract(&.{@as(i64, @intCast(r))});
                    if (hg_tiles > 1) {
                        var row_if = b.openIf(hg.lt(group_idx));
                        {
                            const h = hkv.mul(group).add(hg);
                            b.memrefStore(m_r, a.segm_m, .{ q_idx, h, grid_split_idx });
                            b.memrefStore(l_r, a.segm_l, .{ q_idx, h, grid_split_idx });
                            row_if.close();
                        }
                    } else {
                        const h = hkv.mul(group).add(hg);
                        b.memrefStore(m_r, a.segm_m, .{ q_idx, h, grid_split_idx });
                        b.memrefStore(l_r, a.segm_l, .{ q_idx, h, grid_split_idx });
                    }
                }
                w_if.close();
            }
        } else {
            // Single-pass direct output (grid_splits == 1, n_k_sgs == 1).
            for (0..active_rows) |r| {
                const hg = hg_base.add(@as(i64, @intCast(r)));
                const m_r = sg_m_vec.extract(&.{@as(i64, @intCast(r))});
                const l_r = sg_l_vec.extract(&.{@as(i64, @intCast(r))});
                if (hg_tiles > 1) {
                    var row_if = b.openIf(hg.lt(group_idx));
                    {
                        const h = hkv.mul(group).add(hg);
                        const out_scale = common.finalizeScale(b, m_r, l_r, a.sinks, q_idx, h, cfg.has_sinks);
                        inline for (0..d_blocks) |db| {
                            const o_r = work_if.results[2 + db].extract(&.{@as(i64, @intCast(r))});
                            b.memrefStore(o_r.mul(out_scale).to(cfg.dtype), a.out, .{ q_idx, h, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                        }
                        row_if.close();
                    }
                } else {
                    const h = hkv.mul(group).add(hg);
                    const out_scale = common.finalizeScale(b, m_r, l_r, a.sinks, q_idx, h, cfg.has_sinks);
                    inline for (0..d_blocks) |db| {
                        const o_r = work_if.results[2 + db].extract(&.{@as(i64, @intCast(r))});
                        b.memrefStore(o_r.mul(out_scale).to(cfg.dtype), a.out, .{ q_idx, h, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                    }
                }
            }
        }

        active_if.elseBranch();
    }
    {
        // Inactive padding query token: write zeros (or empty segment markers).
        if (is_split_k) {
            const is_writer = if (multi_sg)
                sg.eq(b.index(0)).bitAnd(lane.eq(b.index(0)))
            else
                lane.eq(b.index(0));
            var w_if = b.openIf(is_writer);
            {
                for (0..active_rows) |r| {
                    const hg = hg_base.add(@as(i64, @intCast(r)));
                    if (hg_tiles > 1) {
                        var row_if = b.openIf(hg.lt(group_idx));
                        {
                            const h = hkv.mul(group).add(hg);
                            b.memrefStore(neg_large_v, a.segm_m, .{ q_idx, h, grid_split_idx });
                            b.memrefStore(zero_f, a.segm_l, .{ q_idx, h, grid_split_idx });
                            row_if.close();
                        }
                    } else {
                        const h = hkv.mul(group).add(hg);
                        b.memrefStore(neg_large_v, a.segm_m, .{ q_idx, h, grid_split_idx });
                        b.memrefStore(zero_f, a.segm_l, .{ q_idx, h, grid_split_idx });
                    }
                }
                w_if.close();
            }
        } else {
            const is_writer_k = if (n_k_sgs > 1) k_sg.eq(b.index(0)) else b.constant(.i1, true);
            var wk_if = b.openIf(is_writer_k);
            {
                for (0..active_rows) |r| {
                    const hg = hg_base.add(@as(i64, @intCast(r)));
                    if (hg_tiles > 1) {
                        var row_if = b.openIf(hg.lt(group_idx));
                        {
                            const h = hkv.mul(group).add(hg);
                            inline for (0..d_blocks) |db| {
                                b.memrefStore(zero_dt, a.out, .{ q_idx, h, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                            }
                            row_if.close();
                        }
                    } else {
                        const h = hkv.mul(group).add(hg);
                        inline for (0..d_blocks) |db| {
                            b.memrefStore(zero_dt, a.out, .{ q_idx, h, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                        }
                    }
                }
                wk_if.close();
            }
        }
        active_if.close();
    }
}

// =============================================================================
// PagedDecodeReduce: fast SIMD16 segment reduction with optional sink fusion
// =============================================================================

pub const PagedDecodeReduce = struct {
    pub const Kernel = xe.Kernel(ReduceConfig, .{
        .name = "xegpu_paged_decode_reduce",
        .inputs = &.{ "segm_o", "segm_m", "segm_l", "sinks", "query_start_len" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: ReduceConfig) FinishError!void {
        const d_blocks_per_sg = @divExact(@divExact(cfg.head_dim, cfg.n_d_sgs), 16);
        switch (d_blocks_per_sg) {
            1 => try runReduceImpl(1, b, cfg),
            2 => try runReduceImpl(2, b, cfg),
            3 => try runReduceImpl(3, b, cfg),
            4 => try runReduceImpl(4, b, cfg),
            5 => try runReduceImpl(5, b, cfg),
            6 => try runReduceImpl(6, b, cfg),
            7 => try runReduceImpl(7, b, cfg),
            8 => try runReduceImpl(8, b, cfg),
            else => unreachable,
        }
    }

    fn runReduceImpl(comptime d_blocks: usize, b: *Builder, cfg: ReduceConfig) FinishError!void {
        const a = Kernel.args(b);
        const h = b.blockId(.x);
        const q_idx = b.blockId(.y);
        const d_sg = if (cfg.n_d_sgs > 1) b.blockId(.z) else b.index(0);
        const lane = b.threadId(.x);
        const lane_i32 = lane.fromIndex(.i32);
        const d_sg_base = if (cfg.n_d_sgs > 1) d_sg.mul(@as(i64, d_blocks * 16)) else b.index(0);

        const q_idx_i32 = q_idx.fromIndex(.i32);
        const total_active = b.memrefLoad(a.query_start_len, .{cfg.num_seqs});
        const is_active = q_idx_i32.lt(total_active);

        const zero_f = b.constant(.f32, 0.0);
        const one_f = b.constant(.f32, 1.0);
        const zero_dt = b.constant(cfg.dtype, 0.0);
        const neg_large_v = b.constant(.f32, neg_large);

        var active_if = b.openIfElse(is_active, .{});
        {
            const num_chunks: i64 = @divTrunc(cfg.num_splits + 15, 16);
            const ns_i32 = b.constant(.i32, cfg.num_splits);
            const max_s_i32 = b.constant(.i32, cfg.num_splits - 1);

            var m_global = neg_large_v;
            var any_valid = b.constant(.i1, false);
            var c_idx: i64 = 0;
            while (c_idx < num_chunks) : (c_idx += 1) {
                const s_i32 = lane_i32.add(b.constant(.i32, c_idx * 16));
                const in_bounds = s_i32.lt(ns_i32);
                const s_safe = s_i32.min(max_s_i32).toIndex();
                const l_s = b.memrefLoad(a.segm_l, .{ q_idx, h, s_safe });
                const m_s = b.memrefLoad(a.segm_m, .{ q_idx, h, s_safe });
                const valid_s = in_bounds.bitAnd(l_s.gt(zero_f));
                const m_chunk = common.warpMax16(valid_s.select(m_s, neg_large_v));
                const any_chunk = common.warpMax16(valid_s.select(one_f, zero_f)).gt(zero_f);
                m_global = any_chunk.select(common.fmax(m_global, m_chunk), m_global);
                any_valid = any_valid.bitOr(any_chunk);
            }

            var has_any_if = b.openIfElse(any_valid, .{});
            {
                var m_final = m_global;
                var l_init = zero_f;
                if (cfg.has_sinks) {
                    const s = b.memrefLoad(a.sinks, .{ q_idx, h }).mul(log2e);
                    const s_valid = s.gt(b.constant(.f32, common.sink_valid_threshold));
                    m_final = s_valid.select(common.fmax(m_global, s), m_global);
                    const s_diff = s_valid.select(s.sub(m_final), b.constant(.f32, -1000.0));
                    l_init = s_valid.select(s_diff.exp2(), zero_f);
                }

                const N_STATE = 1 + d_blocks;
                var init_state: [N_STATE]Value = undefined;
                init_state[0] = l_init;
                inline for (0..d_blocks) |db| init_state[1 + db] = zero_f;

                var state_types: [N_STATE]*const mlir.Type = undefined;
                inline for (0..N_STATE) |i| state_types[i] = b.scalarTy(.f32);

                var s_loop = b.openFor(b.index(0), b.index(cfg.num_splits), b.index(1), init_state);
                {
                    const s = s_loop.iv;
                    const l_s = b.memrefLoad(a.segm_l, .{ q_idx, h, s });
                    var nonempty_if = b.openIfElse(l_s.gt(zero_f), state_types);
                    {
                        const m_s = b.memrefLoad(a.segm_m, .{ q_idx, h, s });
                        const w = m_s.sub(m_final).exp2();
                        var next_vals: [N_STATE]Value = undefined;
                        next_vals[0] = s_loop.carried[0].add(l_s.mul(w));
                        inline for (0..d_blocks) |db| {
                            const o_s = b.memrefLoad(a.segm_o, .{ q_idx, h, s, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                            next_vals[1 + db] = s_loop.carried[1 + db].add(o_s.mul(w));
                        }
                        nonempty_if.yieldThen(next_vals);
                    }
                    {
                        nonempty_if.yieldElse(s_loop.carried);
                    }
                    s_loop.yield(nonempty_if.results);
                }

                const l_total = s_loop.results[0];
                const inv_l = l_total.gt(zero_f).select(one_f.div(l_total), zero_f);
                inline for (0..d_blocks) |db| {
                    const out_v = s_loop.results[1 + db].mul(inv_l).to(cfg.dtype);
                    b.memrefStore(out_v, a.out, .{ q_idx, h, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                }

                has_any_if.elseBranch();
            }
            {
                inline for (0..d_blocks) |db| {
                    b.memrefStore(zero_dt, a.out, .{ q_idx, h, d_sg_base.add(lane).add(@as(i64, db * 16)) });
                }
                has_any_if.close();
            }

            active_if.elseBranch();
        }
        {
            inline for (0..d_blocks) |db| {
                b.memrefStore(zero_dt, a.out, .{ q_idx, h, d_sg_base.add(lane).add(@as(i64, db * 16)) });
            }
            active_if.close();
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

test "chooseSplitPlan scales dynamically across 16, 20, 32, and 64 Xe cores" {
    // Small-batch long decode (B=1, hkv=2, group=8, hd=128, 8192 tokens = 512 tiles).
    const p16 = chooseSplitPlan(1, 2, 8, 128, 512, 16, 16);
    const p20 = chooseSplitPlan(1, 2, 8, 128, 512, 16, 20);
    const p32 = chooseSplitPlan(1, 2, 8, 128, 512, 16, 32);
    const p64 = chooseSplitPlan(1, 2, 8, 128, 512, 16, 64);
    const p0 = chooseSplitPlan(1, 2, 8, 128, 512, 16, 0);
    const p256_xve = chooseSplitPlan(1, 2, 8, 128, 512, 16, 256);

    try std.testing.expectEqual(@as(i64, 16), p16.grid_splits);
    try std.testing.expectEqual(@as(i64, 16), p20.grid_splits);
    try std.testing.expectEqual(@as(i64, 32), p32.grid_splits);
    try std.testing.expectEqual(@as(i64, 64), p64.grid_splits);
    try std.testing.expectEqual(p32, p0);
    try std.testing.expectEqual(p32, p256_xve);

    // Medium batch (base_wgs = 16, 512 tiles): splits scale smoothly with core count.
    const m16 = chooseSplitPlan(8, 2, 8, 128, 512, 16, 16);
    const m32 = chooseSplitPlan(8, 2, 8, 128, 512, 16, 32);
    const m64 = chooseSplitPlan(8, 2, 8, 128, 512, 16, 64);
    try std.testing.expect(m16.grid_splits <= m32.grid_splits and m32.grid_splits <= m64.grid_splits);
    try std.testing.expect(m64.grid_splits > m16.grid_splits);

    // Wide head (hd=256, n_d_sgs=2): splits scale across 16, 20, 32, 64 cores.
    const w16 = chooseSplitPlan(1, 2, 8, 256, 256, 16, 16);
    const w20 = chooseSplitPlan(1, 2, 8, 256, 256, 16, 20);
    const w32 = chooseSplitPlan(1, 2, 8, 256, 256, 16, 32);
    const w64 = chooseSplitPlan(1, 2, 8, 256, 256, 16, 64);
    try std.testing.expectEqual(@as(i64, 2), w32.n_d_sgs);
    try std.testing.expect(w16.grid_splits <= w20.grid_splits and w20.grid_splits <= w32.grid_splits and w32.grid_splits <= w64.grid_splits);
    try std.testing.expect(w64.grid_splits > w16.grid_splits);
}

test "PagedDecodeDirect and PagedDecodeSplitK emit verified MLIR for FP8 KV caches" {
    const allocator = std.testing.allocator;

    // 1. Even d_blocks (hd=128) with f8e4m3fn + bf16 and f8e5m2 + f16.
    inline for (.{ .{ zml.DataType.bf16, DType.f8e4m3fn }, .{ zml.DataType.f16, DType.f8e5m2 } }) |pair| {
        const q_zml_dt = pair[0];
        const kv_xe_dt = pair[1];
        const cfg: DecodeConfig = .{
            .dtype = xe.from(q_zml_dt),
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 4,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 16,
            .num_seqs = 4,
            .max_blocks = 32,
            .causal = true,
            .sliding_window = -1,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .has_sinks = true,
            .bias_extent = 0,
            .grid_splits = 1,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 4, 16, 128 }, q_zml_dt),
            .init(.{ 1024, 64 }, .i32),
            .init(.{ 1024, 256 }, .u8),
            .init(.{ 4, 32 }, .i32),
            .init(.{4}, .i32),
            .init(.{5}, .i32),
            .init(.{ 4, 16 }, .f32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 4, 16, 128 }, q_zml_dt),
        };
        const ir = try PagedDecodeDirect.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x16xi8>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "packed") == null);
        try verifyMlirIr(ir);
    }

    // 2. Odd d_blocks (hd=48, 3 d_blocks -> coalesced memref loads) + Split-K with f8e4m3fn KV.
    {
        const cfg: DecodeConfig = .{
            .dtype = .bf16,
            .kv_dtype = .f8e4m3fn,
            .total_q_tokens = 2,
            .num_heads = 8,
            .num_kv_heads = 2,
            .head_dim = 48,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 64,
            .causal = true,
            .sliding_window = -1,
            .scale = 1.0 / @sqrt(@as(f32, 48.0)),
            .has_sinks = false,
            .bias_extent = 0,
            .grid_splits = 8,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 2, 8, 48 }, .bf16),
            .init(.{ 1024, 24 }, .i32),
            .init(.{ 1024, 96 }, .u8),
            .init(.{ 2, 64 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 2, 8, 8, 48 }, .f32),
            .init(.{ 2, 8, 8 }, .f32),
            .init(.{ 2, 8, 8 }, .f32),
        };
        const ir = try PagedDecodeSplitK.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x4xi32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x16xi8>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "packed") == null);
        try verifyMlirIr(ir);
    }
}

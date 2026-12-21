//! Intel XeGPU (Xe2 / Battlemage, SIMD16) paged attention kernels.
//!
//! Two complementary kernels share the same packed-sequence metadata, page-table
//! addressing, standard mask (causal / non-causal / sliding window), sink, and
//! relative-bias semantics:
//!
//! - `PagedAttnDpas`: Uses Intel Xe2 XMX systolic `xegpu.dpas` (`8x16 x 16x16 -> 8x16`)
//!   for both `Q @ K^T` and `P @ V` on `bf16` / `f16` GQA workloads (`group >= 4`,
//!   `head_dim <= 128`, `head_dim % 16 == 0`), packing up to 8 query heads of the
//!   same KV head per SIMD16 subgroup and staging K tiles in bank-conflict-free SLM.
//!   Because `Q @ K^T` yields `S[8, 16]` with lane `l` owning key `l`, softmax runs
//!   directly in registers via SIMD16 `gpu.shuffle` and feeds `P[8, 16]` straight
//!   into the second `xegpu.dpas` with zero SLM transpose.
//!
//! - `PagedAttnSg16`: General SIMD16 subgroup kernel supporting `bf16`, `f16`, and
//!   `f32` across all `head_dim` multiples of 16, all `group >= 1`, and all
//!   `page_size >= 1`. Keeps Q and O register-resident (`head_dim / 16` elements per
//!   lane, coalesced across lanes), tiles keys in blocks of 16 for SIMD16-parallel
//!   online softmax (`exp2`), and groups GQA heads into the same workgroup for L1
//!   KV cache sharing.

const std = @import("std");

const mlir = @import("mlir");
const zml = @import("zml/core");
const xe = zml.kernel.xegpu;

const Builder = xe.Builder;
const DType = xe.DType;
const FinishError = xe.FinishError;
const Value = xe.Value;

const log2e: f32 = std.math.log2e;
const neg_large: f32 = -3.4028234e+38;
const sink_valid_threshold: f32 = -1.0e37;
const tile_k: i64 = 16;

pub const Config = struct {
    dtype: DType,
    total_q_tokens: i64,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    page_size: i64,
    num_seqs: i64,
    max_blocks: i64,
    causal: bool,
    /// Negative disables sliding window.
    sliding_window: i64,
    scale: f32,
    has_sinks: bool,
    /// 0 disables relative position bias.
    bias_extent: i64,
    /// Subgroups per workgroup (used by `PagedAttnSg16`, divides `group`).
    heads_per_wg: i64 = 1,
};

fn warpSum16(v: Value) Value {
    var x = v;
    inline for (.{ 8, 4, 2, 1 }) |off| {
        x = x.add(x.shuffleXor(off, 16));
    }
    return x;
}

fn warpMax16(v: Value) Value {
    var x = v;
    inline for (.{ 8, 4, 2, 1 }) |off| {
        const other = x.shuffleXor(off, 16);
        x = x.gt(other).select(x, other);
    }
    return x;
}

fn fmax(a: Value, b_val: Value) Value {
    return a.gt(b_val).select(a, b_val);
}

fn clampI32(v: Value, lo: anytype, hi: anytype) Value {
    return v.max(lo).min(hi);
}

/// Branchless binary search over `query_start_len[0..num_seqs]` for the largest
/// sequence index `s` with `query_start_len[s] <= q_idx`.
/// Assumes `0 <= q_idx < query_start_len[num_seqs]`.
fn findSeqId(b: *Builder, query_start_len: Value, q_idx_i32: Value, num_seqs: i64) Value {
    if (num_seqs <= 1) return b.constant(.i32, 0);
    const iters: i64 = @intCast(std.math.log2_int_ceil(u64, @intCast(num_seqs)));
    var loop = b.openFor(0, iters, 1, .{
        b.constant(.i32, 0),
        b.constant(.i32, num_seqs - 1),
    });
    {
        const lo = loop.carried[0];
        const hi = loop.carried[1];
        const mid = lo.add(hi).add(1).shrS(1);
        const start_mid = b.memrefLoad(query_start_len, .{mid});
        const go_right = start_mid.le(q_idx_i32);
        const next_lo = go_right.select(mid, lo);
        const next_hi = go_right.select(hi, mid.sub(1));
        loop.yield(.{ next_lo, next_hi });
    }
    return loop.results[0];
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
    cfg: Config,
) KvSpan {
    const seq_id = findSeqId(b, query_start_len, q_idx_i32, cfg.num_seqs);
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

/// Computes the final output multiplier `alpha / l_final` incorporating an
/// optional sink logit (safe for `-inf` disabled sinks and empty rows).
fn finalizeScale(
    b: *Builder,
    m: Value,
    l: Value,
    sinks: Value,
    q_idx: Value,
    h_safe: Value,
    has_sinks: bool,
) Value {
    const zero_f = b.constant(.f32, 0.0);
    const one_f = b.constant(.f32, 1.0);
    if (!has_sinks) {
        return l.gt(zero_f).select(one_f.div(l), zero_f);
    }
    const s = b.memrefLoad(sinks, .{ q_idx, h_safe }).mul(log2e);
    const s_valid = s.gt(b.constant(.f32, sink_valid_threshold));
    const m_final = s_valid.select(fmax(m, s), m);
    const alpha_f = m.sub(m_final).exp2();
    const s_diff = s_valid.select(s.sub(m_final), b.constant(.f32, -1000.0));
    const sink_w = s_valid.select(s_diff.exp2(), zero_f);
    const l_final = l.mul(alpha_f).add(sink_w);
    return l.gt(zero_f).bitAnd(l_final.gt(zero_f)).select(alpha_f.div(l_final), zero_f);
}

fn loadRelBiasLog2(
    b: *Builder,
    rel_bias: Value,
    q_idx: Value,
    h_safe: Value,
    distance: Value,
    valid: Value,
    bias_extent: i64,
) Value {
    const zero = b.constant(.i32, 0);
    const extent_v = b.constant(.i32, bias_extent);
    const in_bias = valid.bitAnd(distance.ge(zero)).bitAnd(distance.lt(extent_v));
    const safe_dist = clampI32(distance, zero, b.constant(.i32, bias_extent - 1));
    const raw = b.memrefLoad(rel_bias, .{ q_idx, h_safe, safe_dist }).to(.f32);
    return in_bias.select(raw.mul(log2e), b.constant(.f32, 0.0));
}

// =============================================================================
// PagedAttnSg16: general SIMD16 subgroup kernel (bf16, f16, f32)
// =============================================================================

pub const PagedAttnSg16 = struct {
    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_paged_attn_sg16",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_table", "seq_lens", "query_start_len", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .run = run,
    });

    pub fn headsPerWg(group: i64) i64 {
        if (group >= 8 and @rem(group, 8) == 0) return 8;
        if (group >= 4 and @rem(group, 4) == 0) return 4;
        if (group >= 2 and @rem(group, 2) == 0) return 2;
        return 1;
    }

    fn run(b: *Builder, cfg: Config) FinishError!void {
        std.debug.assert(@rem(cfg.head_dim, 16) == 0 and cfg.head_dim >= 16);
        std.debug.assert(cfg.page_size >= 1);
        const group = @divExact(cfg.num_heads, cfg.num_kv_heads);
        std.debug.assert(cfg.heads_per_wg >= 1 and @rem(group, cfg.heads_per_wg) == 0);
        const hg_blks = @divExact(group, cfg.heads_per_wg);
        const d_per_lane: usize = @intCast(@divExact(cfg.head_dim, 16));

        const a = Kernel.args(b);
        const q_idx = b.blockId(.x);
        const h_blk = b.blockId(.y);
        const tid = b.threadId(.x);
        const lane = tid.remUnsigned(16);
        const lane_i32 = lane.fromIndex(.i32);
        const sg = tid.divUnsigned(16);

        const hkv = h_blk.divUnsigned(hg_blks);
        const hg = h_blk.remUnsigned(hg_blks).mul(cfg.heads_per_wg).add(sg);
        const h = hkv.mul(group).add(hg);

        const q_idx_i32 = q_idx.fromIndex(.i32);
        const total_active = b.memrefLoad(a.query_start_len, .{cfg.num_seqs});
        const is_active = q_idx_i32.lt(total_active);

        const zero_out = b.constant(cfg.dtype, 0.0);

        var active_if = b.openIfElse(is_active, .{});
        {
            const span = computeKvSpan(b, a.query_start_len, a.seq_lens, q_idx_i32, cfg);

            var has_keys_if = b.openIfElse(span.has_keys, .{});
            {
                // Load Q once into registers, pre-scaled by `scale * log2e`.
                const scale_log2e = b.constant(.f32, cfg.scale * log2e);
                var q_regs = b.arena.allocator().alloc(Value, d_per_lane) catch return error.OutOfMemory;
                for (0..d_per_lane) |i| {
                    const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                    q_regs[i] = b.memrefLoad(a.q, .{ q_idx, h, d_idx }).to(.f32).mul(scale_log2e);
                }

                const page_size_v = b.constant(.i32, cfg.page_size);
                const first_page = span.kv_lo.div(page_size_v);
                const last_page_excl = span.kv_hi.sub(1).div(page_size_v).add(1);

                const zero_f = b.constant(.f32, 0.0);
                const neg_large_v = b.constant(.f32, neg_large);
                const init_acc = b.splat(&.{@as(i64, @intCast(d_per_lane))}, .f32, 0.0);

                var page_loop = b.openFor(
                    first_page.toIndex(),
                    last_page_excl.toIndex(),
                    b.index(1),
                    .{ neg_large_v, zero_f, init_acc },
                );
                {
                    const page_idx_i32 = page_loop.iv.fromIndex(.i32);
                    const phys_page = b.memrefLoad(a.block_table, .{ span.seq_id, page_loop.iv });
                    const page_base = page_idx_i32.mul(page_size_v);
                    const p_start = span.kv_lo.sub(page_base).max(b.constant(.i32, 0));
                    const p_end = span.kv_hi.sub(page_base).min(page_size_v);

                    var tile_loop = b.openFor(
                        p_start.toIndex(),
                        p_end.toIndex(),
                        b.index(tile_k),
                        .{ page_loop.carried[0], page_loop.carried[1], page_loop.carried[2] },
                    );
                    {
                        const t_off_i32 = tile_loop.iv.fromIndex(.i32);
                        const tile_len_i32 = p_end.sub(t_off_i32).min(b.constant(.i32, tile_k));
                        const tile_len_idx = tile_len_i32.toIndex();

                        // 1. Compute Q @ K^T for up to 16 keys; lane k stores score_k.
                        var k_loop = b.openFor(b.index(0), tile_len_idx, b.index(1), .{neg_large_v});
                        {
                            const k_off = tile_loop.iv.add(k_loop.iv);
                            var partial = zero_f;
                            for (0..d_per_lane) |i| {
                                const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                                const k_val = b.memrefLoad(a.k_cache, .{ phys_page, k_off, hkv, d_idx }).to(.f32);
                                partial = partial.add(q_regs[i].mul(k_val));
                            }
                            var score = warpSum16(partial);
                            if (cfg.bias_extent > 0) {
                                const dist = span.q_pos.sub(page_base.add(k_off.fromIndex(.i32)));
                                score = score.add(loadRelBiasLog2(
                                    b,
                                    a.rel_bias,
                                    q_idx,
                                    h,
                                    dist,
                                    b.constant(.i1, true),
                                    cfg.bias_extent,
                                ));
                            }
                            const k_i32 = k_loop.iv.fromIndex(.i32);
                            const next_my_score = lane_i32.eq(k_i32).select(score, k_loop.carried[0]);
                            k_loop.yield(.{next_my_score});
                        }
                        const my_score = k_loop.results[0];

                        // 2. SIMD16-parallel online softmax across all 16 lanes.
                        const m_old = tile_loop.carried[0];
                        const l_old = tile_loop.carried[1];
                        const acc_old = tile_loop.carried[2];

                        const m_tile = warpMax16(my_score);
                        const is_first = l_old.eq(zero_f);
                        const m_new = is_first.select(m_tile, fmax(m_old, m_tile));
                        const m_diff = is_first.select(zero_f, m_old.sub(m_new));
                        const alpha = is_first.select(zero_f, m_diff.exp2());

                        const lane_valid = lane_i32.lt(tile_len_i32);
                        const s_diff = lane_valid.select(my_score.sub(m_new), b.constant(.f32, -1000.0));
                        const p_lane = lane_valid.select(s_diff.exp2(), zero_f);
                        const l_tile = warpSum16(p_lane);
                        const l_new = l_old.mul(alpha).add(l_tile);

                        const acc_scaled = acc_old.mul(alpha);

                        // 3. Accumulate P @ V for the tile.
                        var v_loop = b.openFor(b.index(0), tile_len_idx, b.index(1), .{acc_scaled});
                        {
                            const k_i32 = v_loop.iv.fromIndex(.i32);
                            const p_k = p_lane.shuffleIdx(k_i32, 16);
                            const k_off = tile_loop.iv.add(v_loop.iv);
                            var acc_cur = v_loop.carried[0];
                            for (0..d_per_lane) |i| {
                                const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                                const v_val = b.memrefLoad(a.v_cache, .{ phys_page, k_off, hkv, d_idx }).to(.f32);
                                const prev = acc_cur.extract(&.{@as(i64, @intCast(i))});
                                acc_cur = acc_cur.insert(&.{@as(i64, @intCast(i))}, prev.add(p_k.mul(v_val)));
                            }
                            v_loop.yield(.{acc_cur});
                        }

                        tile_loop.yield(.{ m_new, l_new, v_loop.results[0] });
                    }
                    page_loop.yield(.{ tile_loop.results[0], tile_loop.results[1], tile_loop.results[2] });
                }

                // 4. Finalize with optional sink and store output.
                const m_final = page_loop.results[0];
                const l_final = page_loop.results[1];
                const acc_final = page_loop.results[2];
                const out_scale = finalizeScale(b, m_final, l_final, a.sinks, q_idx, h, cfg.has_sinks);
                for (0..d_per_lane) |i| {
                    const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                    const out_val = acc_final.extract(&.{@as(i64, @intCast(i))}).mul(out_scale).to(cfg.dtype);
                    b.memrefStore(out_val, a.out, .{ q_idx, h, d_idx });
                }

                has_keys_if.elseBranch();
            }
            {
                for (0..d_per_lane) |i| {
                    const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                    b.memrefStore(zero_out, a.out, .{ q_idx, h, d_idx });
                }
                has_keys_if.close();
            }

            active_if.elseBranch();
        }
        {
            for (0..d_per_lane) |i| {
                const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                b.memrefStore(zero_out, a.out, .{ q_idx, h, d_idx });
            }
            active_if.close();
        }
    }
};

// =============================================================================
// PagedAttnDpas: Xe2 XMX DPAS kernel (bf16 / f16, GQA group >= 4, hd <= 128)
// =============================================================================

pub const PagedAttnDpas = struct {
    pub const rows_per_tile: i64 = 8;

    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_paged_attn_dpas",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_table", "seq_lens", "query_start_len", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .run = run,
    });

    pub fn isEligible(dtype: DType, head_dim: i64, group: i64) bool {
        const dpas_dt = dtype == .bf16 or dtype == .f16;
        return dpas_dt and head_dim >= 16 and head_dim <= 128 and @rem(head_dim, 16) == 0 and group >= 4;
    }

    fn run(b: *Builder, cfg: Config) FinishError!void {
        std.debug.assert(isEligible(cfg.dtype, cfg.head_dim, @divExact(cfg.num_heads, cfg.num_kv_heads)));
        switch (@divExact(cfg.head_dim, 16)) {
            1 => try runImpl(1, b, cfg),
            2 => try runImpl(2, b, cfg),
            3 => try runImpl(3, b, cfg),
            4 => try runImpl(4, b, cfg),
            5 => try runImpl(5, b, cfg),
            6 => try runImpl(6, b, cfg),
            7 => try runImpl(7, b, cfg),
            8 => try runImpl(8, b, cfg),
            else => unreachable,
        }
    }

    fn storeZeroRows(
        comptime d_blocks: usize,
        b: *Builder,
        out: Value,
        q_idx: Value,
        hkv: Value,
        hg_base: Value,
        lane: Value,
        group: i64,
        dtype: DType,
    ) void {
        const zero_out = b.constant(dtype, 0.0);
        const group_idx = b.index(group);
        inline for (0..rows_per_tile) |r| {
            const hg = hg_base.add(@as(i64, r));
            var row_if = b.openIf(hg.lt(group_idx));
            {
                const h = hkv.mul(group).add(hg);
                inline for (0..d_blocks) |db| {
                    b.memrefStore(zero_out, out, .{ q_idx, h, lane.add(@as(i64, db * 16)) });
                }
                row_if.close();
            }
        }
    }

    fn runImpl(comptime d_blocks: usize, b: *Builder, cfg: Config) FinishError!void {
        const group = @divExact(cfg.num_heads, cfg.num_kv_heads);
        const hg_tiles = @divTrunc(group + rows_per_tile - 1, rows_per_tile);
        const a = Kernel.args(b);

        const q_idx = b.blockId(.x);
        const h_blk = b.blockId(.y);
        const lane = b.threadId(.x);
        const lane_i32 = lane.fromIndex(.i32);

        const hkv = h_blk.divUnsigned(hg_tiles);
        const hg_base = h_blk.remUnsigned(hg_tiles).mul(rows_per_tile);

        const q_idx_i32 = q_idx.fromIndex(.i32);
        const total_active = b.memrefLoad(a.query_start_len, .{cfg.num_seqs});
        const is_active = q_idx_i32.lt(total_active);

        // Bank-conflict-free static SLM for staging a 16-key K tile:
        // row stride = (head_dim + 2) * 2B = (head_dim / 2 + 1) * 4B (odd 32-bit stride).
        const slm_k = b.allocSlm(cfg.dtype, &.{ tile_k, cfg.head_dim + 2 });

        var active_if = b.openIfElse(is_active, .{});
        {
            const span = computeKvSpan(b, a.query_start_len, a.seq_lens, q_idx_i32, cfg);

            var has_keys_if = b.openIfElse(span.has_keys, .{});
            {
                // Load Q[8, D] into d_blocks x vector<8 x dtype> (lane l owns column d_blk*16 + l).
                const zero_dt = b.constant(cfg.dtype, 0.0);
                const group_idx = b.index(group);
                const max_head_idx = b.index(cfg.num_heads - 1);

                var q_frags: [d_blocks]Value = undefined;
                inline for (0..d_blocks) |db| {
                    var qf = b.splat(&.{rows_per_tile}, cfg.dtype, 0.0);
                    inline for (0..rows_per_tile) |r| {
                        const hg = hg_base.add(@as(i64, r));
                        const row_valid = hg.lt(group_idx);
                        const h_safe = hkv.mul(group).add(hg).min(max_head_idx);
                        const loaded = b.memrefLoad(a.q, .{ q_idx, h_safe, lane.add(@as(i64, db * 16)) });
                        qf = qf.insert(&.{@as(i64, r)}, row_valid.select(loaded, zero_dt));
                    }
                    q_frags[db] = qf;
                }

                const page_size_v = b.constant(.i32, cfg.page_size);
                const first_page = span.kv_lo.div(page_size_v);
                const last_page_excl = span.kv_hi.sub(1).div(page_size_v).add(1);

                const zero_f = b.constant(.f32, 0.0);
                const neg_large_v = b.constant(.f32, neg_large);
                const scale_log2e_v = b.splat(&.{rows_per_tile}, .f32, cfg.scale * log2e);

                // Loop state: [m_vec, l_vec, o_frag_0, ..., o_frag_{d_blocks-1}]
                const N_STATE = 2 + d_blocks;
                var init_state: [N_STATE]Value = undefined;
                init_state[0] = b.splat(&.{rows_per_tile}, .f32, neg_large);
                init_state[1] = b.splat(&.{rows_per_tile}, .f32, 0.0);
                inline for (0..d_blocks) |db| {
                    init_state[2 + db] = b.splat(&.{rows_per_tile}, .f32, 0.0);
                }

                var page_loop = b.openFor(
                    first_page.toIndex(),
                    last_page_excl.toIndex(),
                    b.index(1),
                    init_state,
                );
                {
                    const page_idx_i32 = page_loop.iv.fromIndex(.i32);
                    const phys_page = b.memrefLoad(a.block_table, .{ span.seq_id, page_loop.iv });
                    const page_base = page_idx_i32.mul(page_size_v);
                    const p_start = span.kv_lo.sub(page_base).max(b.constant(.i32, 0));
                    const p_end = span.kv_hi.sub(page_base).min(page_size_v);

                    var tile_loop = b.openFor(
                        p_start.toIndex(),
                        p_end.toIndex(),
                        b.index(tile_k),
                        page_loop.carried,
                    );
                    {
                        const t_off_i32 = tile_loop.iv.fromIndex(.i32);
                        const tile_len_i32 = p_end.sub(t_off_i32).min(b.constant(.i32, tile_k));
                        const tile_len_idx = tile_len_i32.toIndex();

                        // 1. Coalesced load of K[0..tile_len, 0..D] into SLM.
                        var load_k = b.openFor(b.index(0), tile_len_idx, b.index(1), .{});
                        {
                            const k_off = tile_loop.iv.add(load_k.iv);
                            inline for (0..d_blocks) |db| {
                                const d_idx = lane.add(@as(i64, db * 16));
                                const k_val = b.memrefLoad(a.k_cache, .{ phys_page, k_off, hkv, d_idx });
                                b.memrefStore(k_val, slm_k, .{ load_k.iv, d_idx });
                            }
                            load_k.close();
                        }
                        b.fence(.slm, .workgroup);
                        b.barrier();

                        // 2. Matmul 1: S[8, 16] = Q[8, D] @ K[16, D]^T via Xe2 XMX DPAS.
                        //    Lane l reads K[l, db*16 + 0..15] from SLM -> exact B layout for K^T!
                        const safe_k_lane = lane_i32.min(tile_len_i32.sub(1)).toIndex();
                        var s_acc = b.splat(&.{rows_per_tile}, .f32, 0.0);
                        inline for (0..d_blocks) |db| {
                            var k_frag = b.splat(&.{tile_k}, cfg.dtype, 0.0);
                            inline for (0..tile_k) |kk| {
                                const elem = b.memrefLoad(slm_k, .{ safe_k_lane, @as(i64, db * 16 + kk) });
                                k_frag = k_frag.insert(&.{@as(i64, kk)}, elem);
                            }
                            s_acc = b.dpas(q_frags[db], k_frag, s_acc, .{});
                        }
                        // Ensure all lanes finish SLM reads before next tile overwrites slm_k.
                        b.barrier();

                        // 3. Online softmax across all 16 lanes for each of the 8 query head rows.
                        const s_scaled = s_acc.mul(scale_log2e_v);
                        const lane_valid = lane_i32.lt(tile_len_i32);
                        const m_old_vec = tile_loop.carried[0];
                        const l_old_vec = tile_loop.carried[1];

                        var m_next_vec = b.splat(&.{rows_per_tile}, .f32, neg_large);
                        var l_next_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
                        var alpha_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
                        var p_frag = b.splat(&.{rows_per_tile}, cfg.dtype, 0.0);

                        inline for (0..rows_per_tile) |r| {
                            var score = s_scaled.extract(&.{@as(i64, r)});
                            if (cfg.bias_extent > 0) {
                                const hg = hg_base.add(@as(i64, r));
                                const h_safe = hkv.mul(group).add(hg).min(max_head_idx);
                                const dist = span.q_pos.sub(page_base.add(t_off_i32).add(lane_i32));
                                score = score.add(loadRelBiasLog2(
                                    b,
                                    a.rel_bias,
                                    q_idx,
                                    h_safe,
                                    dist,
                                    lane_valid,
                                    cfg.bias_extent,
                                ));
                            }
                            const masked_score = lane_valid.select(score, neg_large_v);
                            const m_tile = warpMax16(masked_score);
                            const m_old = m_old_vec.extract(&.{@as(i64, r)});
                            const l_old = l_old_vec.extract(&.{@as(i64, r)});
                            const is_first = l_old.eq(zero_f);
                            const m_new = is_first.select(m_tile, fmax(m_old, m_tile));
                            const m_diff = is_first.select(zero_f, m_old.sub(m_new));
                            const alpha = is_first.select(zero_f, m_diff.exp2());

                            const s_diff = lane_valid.select(score.sub(m_new), b.constant(.f32, -1000.0));
                            const p_f32 = lane_valid.select(s_diff.exp2(), zero_f);
                            const l_tile = warpSum16(p_f32);
                            const l_new = l_old.mul(alpha).add(l_tile);

                            m_next_vec = m_next_vec.insert(&.{@as(i64, r)}, m_new);
                            l_next_vec = l_next_vec.insert(&.{@as(i64, r)}, l_new);
                            alpha_vec = alpha_vec.insert(&.{@as(i64, r)}, alpha);
                            p_frag = p_frag.insert(&.{@as(i64, r)}, p_f32.to(cfg.dtype));
                        }

                        // 4. Rescale O and accumulate P[8, 16] @ V[16, D] via Xe2 XMX DPAS.
                        //    P_frag is ALREADY in exact DPAS A layout (lane l owns P[0..7, l])!
                        //    V_frag loads coalesced across lanes (lane l owns V[0..15, db*16 + l])!
                        var next_state: [N_STATE]Value = undefined;
                        next_state[0] = m_next_vec;
                        next_state[1] = l_next_vec;
                        const last_valid_off = p_end.sub(1);
                        inline for (0..d_blocks) |db| {
                            const o_scaled = tile_loop.carried[2 + db].mul(alpha_vec);
                            const d_idx = lane.add(@as(i64, db * 16));
                            var v_frag = b.splat(&.{tile_k}, cfg.dtype, 0.0);
                            inline for (0..tile_k) |kk| {
                                const k_valid = b.constant(.i32, kk).lt(tile_len_i32);
                                const safe_off = t_off_i32.add(@as(i32, kk)).min(last_valid_off);
                                const v_elem = b.memrefLoad(a.v_cache, .{ phys_page, safe_off, hkv, d_idx });
                                v_frag = v_frag.insert(&.{@as(i64, kk)}, k_valid.select(v_elem, zero_dt));
                            }
                            next_state[2 + db] = b.dpas(p_frag, v_frag, o_scaled, .{});
                        }

                        tile_loop.yield(next_state);
                    }
                    page_loop.yield(tile_loop.results);
                }

                // 5. Finalize each valid query head row with optional sink and store.
                const m_final_vec = page_loop.results[0];
                const l_final_vec = page_loop.results[1];
                inline for (0..rows_per_tile) |r| {
                    const hg = hg_base.add(@as(i64, r));
                    var row_if = b.openIf(hg.lt(group_idx));
                    {
                        const h = hkv.mul(group).add(hg);
                        const m_r = m_final_vec.extract(&.{@as(i64, r)});
                        const l_r = l_final_vec.extract(&.{@as(i64, r)});
                        const out_scale = finalizeScale(b, m_r, l_r, a.sinks, q_idx, h, cfg.has_sinks);
                        inline for (0..d_blocks) |db| {
                            const o_r = page_loop.results[2 + db].extract(&.{@as(i64, r)});
                            b.memrefStore(o_r.mul(out_scale).to(cfg.dtype), a.out, .{ q_idx, h, lane.add(@as(i64, db * 16)) });
                        }
                        row_if.close();
                    }
                }

                has_keys_if.elseBranch();
            }
            {
                storeZeroRows(d_blocks, b, a.out, q_idx, hkv, hg_base, lane, group, cfg.dtype);
                has_keys_if.close();
            }

            active_if.elseBranch();
        }
        {
            storeZeroRows(d_blocks, b, a.out, q_idx, hkv, hg_base, lane, group, cfg.dtype);
            active_if.close();
        }
    }
};

// =============================================================================
// Local IR emission & MLIR verification tests (run without GPU)
// =============================================================================

fn shapesForConfig(cfg: Config) [9]zml.Shape {
    const dt: zml.DataType = switch (cfg.dtype) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        else => unreachable,
    };
    const num_pages: i64 = 16;
    return .{
        .init(.{ cfg.total_q_tokens, cfg.num_heads, cfg.head_dim }, dt),
        .init(.{ num_pages, cfg.page_size, cfg.num_kv_heads, cfg.head_dim }, dt),
        .init(.{ num_pages, cfg.page_size, cfg.num_kv_heads, cfg.head_dim }, dt),
        .init(.{ cfg.num_seqs, cfg.max_blocks }, .i32),
        .init(.{cfg.num_seqs}, .i32),
        .init(.{cfg.num_seqs + 1}, .i32),
        if (cfg.has_sinks) .init(.{ cfg.total_q_tokens, cfg.num_heads }, .f32) else .init(.{ 1, 1 }, .f32),
        if (cfg.bias_extent > 0) .init(.{ cfg.total_q_tokens, cfg.num_heads, cfg.bias_extent }, .f32) else .init(.{ 1, 1, 1 }, .f32),
        .init(.{ cfg.total_q_tokens, cfg.num_heads, cfg.head_dim }, dt),
    };
}

test "PagedAttnSg16 emits valid MLIR across dtypes, head dims, and options" {
    const ctx = try xe.newContext();
    defer ctx.deinit();

    const configs = [_]Config{
        .{
            .dtype = .bf16,
            .total_q_tokens = 38,
            .num_heads = 8,
            .num_kv_heads = 2,
            .head_dim = 32,
            .page_size = 16,
            .num_seqs = 8,
            .max_blocks = 16,
            .causal = true,
            .sliding_window = -1,
            .scale = 0.17677669,
            .has_sinks = false,
            .bias_extent = 0,
            .heads_per_wg = 4,
        },
        .{
            .dtype = .f16,
            .total_q_tokens = 16,
            .num_heads = 4,
            .num_kv_heads = 2,
            .head_dim = 64,
            .page_size = 32,
            .num_seqs = 4,
            .max_blocks = 8,
            .causal = false,
            .sliding_window = 32,
            .scale = 0.125,
            .has_sinks = true,
            .bias_extent = 64,
            .heads_per_wg = 2,
        },
        .{
            .dtype = .f32,
            .total_q_tokens = 4,
            .num_heads = 2,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 64,
            .num_seqs = 1,
            .max_blocks = 4,
            .causal = true,
            .sliding_window = 16,
            .scale = 0.08838835,
            .has_sinks = true,
            .bias_extent = 32,
            .heads_per_wg = 1,
        },
    };

    for (configs) |cfg| {
        const shapes = shapesForConfig(cfg);
        const ir = try PagedAttnSg16.Kernel.emit(std.testing.allocator, cfg, &shapes);
        defer std.testing.allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.func @xegpu_paged_attn_sg16") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.shuffle") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "math.exp2") != null);

        const parsed = try mlir.Module.parse(ctx, ir);
        defer parsed.deinit();
        try std.testing.expect(parsed.operation().verify());
    }
}

test "PagedAttnDpas emits valid MLIR across bf16/f16, head dims, and options" {
    const ctx = try xe.newContext();
    defer ctx.deinit();

    const configs = [_]Config{
        .{
            .dtype = .bf16,
            .total_q_tokens = 38,
            .num_heads = 8,
            .num_kv_heads = 2,
            .head_dim = 32,
            .page_size = 16,
            .num_seqs = 8,
            .max_blocks = 16,
            .causal = true,
            .sliding_window = -1,
            .scale = 0.17677669,
            .has_sinks = false,
            .bias_extent = 0,
        },
        .{
            .dtype = .f16,
            .total_q_tokens = 16,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 32,
            .num_seqs = 4,
            .max_blocks = 8,
            .causal = false,
            .sliding_window = 24,
            .scale = 0.08838835,
            .has_sinks = true,
            .bias_extent = 64,
        },
    };

    for (configs) |cfg| {
        const shapes = shapesForConfig(cfg);
        const ir = try PagedAttnDpas.Kernel.emit(std.testing.allocator, cfg, &shapes);
        defer std.testing.allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.func @xegpu_paged_attn_dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.fence") != null);

        const parsed = try mlir.Module.parse(ctx, ir);
        defer parsed.deinit();
        try std.testing.expect(parsed.operation().verify());
    }
}

//! Intel XeGPU (Xe2 / Battlemage, SIMD16) sparse paged attention kernels (`.mask = .indices`).
//!
//! Supports arbitrary per-query sparse index lists `indices[total_q_tokens, topk]`
//! referencing logical key positions in a paged KV cache (native `bf16`/`f16`/`f32`
//! or FP8 `f8e4m3fn`/`f8e5m2` dequantized on load):
//!
//! - `PagedSparseDpasDirect` / `PagedSparseDpasSplitK` (+ `paged_decode.PagedDecodeReduce`):
//!   Uses Xe2 XMX `xegpu.dpas` (`8x16 x 16x16 -> 8x16`) across up to 8 GQA query heads
//!   sharing a KV head, with bank-conflict-free SLM staging for coalesced K gathers,
//!   zero-SLM coalesced V gathers, early empty-tile skipping, two-level Split-K
//!   (intra-WG SLM reduction + grid-level 3D Split-K scaled to device Xe-core count),
//!   and D-split multi-subgroup cooperation for wide heads (`head_dim = 256..1024`).
//! - `PagedSparseSg16`:
//!   General SIMD16 subgroup fallback supporting `f32` queries and any `head_dim`
//!   multiple of 16 across all `group >= 1`, `page_size >= 1`, and `topk >= 1`.

const std = @import("std");

const mlir = @import("mlir");
const zml = @import("zml/core");
const xe = zml.kernel.xegpu;

const common = @import("common.zig");
const paged_decode = @import("paged_decode.zig");

const Builder = xe.Builder;
const DType = xe.DType;
const FinishError = xe.FinishError;
const Value = xe.Value;

const log2e = common.log2e;
const neg_large = common.neg_large;
const tile_k = common.tile_k;
pub const rows_per_tile: i64 = 8;
/// Xe2 per-workgroup SLM limit (64 KB).
const max_slm_bytes: i64 = 65536;

/// Total static SLM bytes allocated by `runSparseDpasImpl` for a given plan.
pub fn slmBytes(n_k_sgs: i64, n_d_sgs: i64, active_rows: i64, head_dim: i64) i64 {
    const n_sgs = if (n_k_sgs > 1) n_k_sgs else n_d_sgs;
    const d_per_sg = @divExact(head_dim, n_d_sgs);
    var total: i64 = n_sgs * tile_k * (d_per_sg + 2) * 2;
    if (n_d_sgs > 1) {
        total += n_d_sgs * active_rows * tile_k * 4;
    }
    if (n_k_sgs > 1) {
        total += n_k_sgs * active_rows * d_per_sg * 4;
        total += n_k_sgs * active_rows * 4 * 2;
    }
    return total;
}

pub const SparseConfig = struct {
    dtype: DType,
    kv_dtype: DType,
    total_q_tokens: i64,
    num_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    page_size: i64,
    num_seqs: i64,
    max_blocks: i64,
    topk: i64,
    scale: f32,
    has_sinks: bool,
    bias_extent: i64,
    /// Number of grid-level Split-K workgroups per `(token, head_tile)`.
    grid_splits: i64 = 1,
    /// Number of KV-split subgroups per workgroup (reduces in SLM).
    n_k_sgs: i64 = 1,
    /// Number of D-split subgroups per workgroup (`head_dim / 128` when `head_dim > 128`).
    n_d_sgs: i64 = 1,
    /// Subgroups per workgroup for `PagedSparseSg16` (divides `group`).
    heads_per_wg: i64 = 1,
};

pub const SparsePlan = struct {
    grid_splits: i64,
    n_k_sgs: i64,
    n_d_sgs: i64,
};

pub fn isDpasEligible(dtype: DType, head_dim: i64) bool {
    if (dtype != .bf16 and dtype != .f16) return false;
    if (head_dim < 16 or @rem(head_dim, 16) != 0) return false;
    if (head_dim <= 128) return true;
    return @rem(head_dim, 128) == 0 and head_dim <= 1024;
}

pub fn dSubgroups(head_dim: i64) i64 {
    if (head_dim <= 128) return 1;
    return @divExact(head_dim, 128);
}

/// Chooses `(grid_splits, n_k_sgs, n_d_sgs)` for sparse indexed attention scaled
/// dynamically to the device's Xe-core count.
pub fn chooseSparsePlan(
    total_q_tokens: i64,
    num_kv_heads: i64,
    group: i64,
    head_dim: i64,
    topk: i64,
    is_prefill: bool,
    core_count: i64,
) SparsePlan {
    const xe_cores = common.normalizeXeCores(core_count);
    const hg_tiles = @divTrunc(group + rows_per_tile - 1, rows_per_tile);
    const n_d_sgs = dSubgroups(head_dim);
    const total_tiles = @divTrunc(topk + tile_k - 1, tile_k);
    const base_wgs = total_q_tokens * num_kv_heads * hg_tiles;
    const target_wgs_base = xe_cores * 4;
    const target_sgs = xe_cores * 32;

    if (n_d_sgs > 1) {
        if (total_tiles <= 2) return .{ .grid_splits = 1, .n_k_sgs = 1, .n_d_sgs = n_d_sgs };
        const base_sgs = base_wgs * n_d_sgs;
        if (base_sgs >= target_sgs) return .{ .grid_splits = 1, .n_k_sgs = 1, .n_d_sgs = n_d_sgs };
        const desired = @divTrunc(target_sgs + base_sgs - 1, base_sgs);
        const max_useful = @max(1, @divTrunc(total_tiles, 2));
        const cap: i64 = if (is_prefill) @min(16, xe_cores) else @min(128, @max(32, xe_cores * 2));
        const s = @min(@min(desired, max_useful), cap);
        var p: i64 = 1;
        while (p < s and p * 2 <= cap and p * 2 <= total_tiles) p *= 2;
        return .{ .grid_splits = p, .n_k_sgs = 1, .n_d_sgs = n_d_sgs };
    }

    if (total_tiles <= 2) return .{ .grid_splits = 1, .n_k_sgs = 1, .n_d_sgs = 1 };
    const active_rows = @min(rows_per_tile, group);
    var max_k_sgs: i64 = 8;
    while (max_k_sgs > 1 and slmBytes(max_k_sgs, 1, active_rows, head_dim) > max_slm_bytes) {
        max_k_sgs = @divExact(max_k_sgs, 2);
    }
    if (total_tiles <= 4) return .{ .grid_splits = 1, .n_k_sgs = @min(2, max_k_sgs), .n_d_sgs = 1 };

    const min_short_wgs = @max(4, @divTrunc(xe_cores, 4));
    if (!is_prefill and total_tiles <= 32 and base_wgs >= min_short_wgs) {
        const k_sgs: i64 = @min(max_k_sgs, if (total_tiles >= 16) @as(i64, 8) else @as(i64, 4));
        return .{ .grid_splits = 1, .n_k_sgs = k_sgs, .n_d_sgs = 1 };
    }

    const n_k_sgs: i64 = @min(max_k_sgs, if (is_prefill)
        (if (total_tiles >= 16) @as(i64, 4) else @as(i64, 2))
    else if (total_tiles >= 16)
        (if (base_wgs >= target_wgs_base) @as(i64, 8) else @as(i64, 4))
    else
        @as(i64, 2));

    const target_wgs: i64 = @max(target_wgs_base, @divTrunc(target_sgs + n_k_sgs - 1, n_k_sgs));
    if (base_wgs >= target_wgs) {
        return .{ .grid_splits = 1, .n_k_sgs = n_k_sgs, .n_d_sgs = 1 };
    }

    const desired_grid = @divTrunc(target_wgs + base_wgs - 1, base_wgs);
    const max_useful_grid = @max(1, @divTrunc(total_tiles, n_k_sgs * 2));
    const max_cap: i64 = @min(64, @max(16, xe_cores));
    const cap_grid: i64 = if (is_prefill)
        @min(8, max_cap)
    else if (base_wgs <= 4)
        max_cap
    else
        @divTrunc(max_cap, 2);
    const gs = @min(@min(desired_grid, max_useful_grid), cap_grid);
    var p: i64 = 1;
    while (p < gs and p * 2 <= cap_grid and p * 2 * n_k_sgs <= total_tiles) p *= 2;
    return .{ .grid_splits = p, .n_k_sgs = n_k_sgs, .n_d_sgs = 1 };
}

fn resolveLogicalKey(
    b: *Builder,
    block_table: Value,
    seq_id: Value,
    raw_kpos: Value,
    lane_valid: Value,
    page_size: i64,
    max_blocks: i64,
) struct { Value, Value } {
    const zero_i32 = b.constant(.i32, 0);
    const safe_kpos = lane_valid.select(raw_kpos, zero_i32);
    const ps_u: u64 = @intCast(page_size);

    const log_page, const in_page = if (page_size == 1)
        .{ safe_kpos, zero_i32 }
    else if (std.math.isPowerOfTwo(ps_u)) blk: {
        const shift: i32 = @intCast(std.math.log2_int(u64, ps_u));
        const mask: i32 = @intCast(page_size - 1);
        break :blk .{ safe_kpos.shrU(b.constant(.i32, shift)), safe_kpos.bitAnd(b.constant(.i32, mask)) };
    } else blk: {
        const ps_v = b.constant(.i32, page_size);
        break :blk .{ safe_kpos.divUnsigned(ps_v), safe_kpos.remUnsigned(ps_v) };
    };

    const safe_log_page = common.clampI32(log_page, zero_i32, b.constant(.i32, max_blocks - 1));
    const phys_page_raw = b.memrefLoad(block_table, .{ seq_id, safe_log_page });
    const safe_pp = lane_valid.select(phys_page_raw, zero_i32);
    const safe_ip = lane_valid.select(in_page, zero_i32);
    return .{ safe_pp, safe_ip };
}

// =============================================================================
// PagedSparseDpasDirect / PagedSparseDpasSplitK (Xe2 XMX DPAS, bf16/f16)
// =============================================================================

pub const PagedSparseDpasDirect = struct {
    pub const Kernel = xe.Kernel(SparseConfig, .{
        .name = "xegpu_paged_sparse_dpas_direct",
        .inputs = &.{ "q", "k_cache", "v_cache", "indices", "block_table", "seq_lens", "query_start_len", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: SparseConfig) FinishError!void {
        std.debug.assert(cfg.grid_splits == 1);
        const d_blocks_per_sg = @divExact(@divExact(cfg.head_dim, cfg.n_d_sgs), 16);
        switch (d_blocks_per_sg) {
            1 => try runSparseDpasImpl(1, false, b, cfg),
            2 => try runSparseDpasImpl(2, false, b, cfg),
            3 => try runSparseDpasImpl(3, false, b, cfg),
            4 => try runSparseDpasImpl(4, false, b, cfg),
            5 => try runSparseDpasImpl(5, false, b, cfg),
            6 => try runSparseDpasImpl(6, false, b, cfg),
            7 => try runSparseDpasImpl(7, false, b, cfg),
            8 => try runSparseDpasImpl(8, false, b, cfg),
            else => unreachable,
        }
    }
};

pub const PagedSparseDpasSplitK = struct {
    pub const Kernel = xe.Kernel(SparseConfig, .{
        .name = "xegpu_paged_sparse_dpas_splitk",
        .inputs = &.{ "q", "k_cache", "v_cache", "indices", "block_table", "seq_lens", "query_start_len", "rel_bias" },
        .outputs = &.{ "segm_o", "segm_m", "segm_l" },
        .run = run,
    });

    fn run(b: *Builder, cfg: SparseConfig) FinishError!void {
        std.debug.assert(cfg.grid_splits > 1);
        const d_blocks_per_sg = @divExact(@divExact(cfg.head_dim, cfg.n_d_sgs), 16);
        switch (d_blocks_per_sg) {
            1 => try runSparseDpasImpl(1, true, b, cfg),
            2 => try runSparseDpasImpl(2, true, b, cfg),
            3 => try runSparseDpasImpl(3, true, b, cfg),
            4 => try runSparseDpasImpl(4, true, b, cfg),
            5 => try runSparseDpasImpl(5, true, b, cfg),
            6 => try runSparseDpasImpl(6, true, b, cfg),
            7 => try runSparseDpasImpl(7, true, b, cfg),
            8 => try runSparseDpasImpl(8, true, b, cfg),
            else => unreachable,
        }
    }
};

fn runSparseDpasImpl(
    comptime d_blocks: usize,
    comptime is_split_k: bool,
    b: *Builder,
    cfg: SparseConfig,
) FinishError!void {
    const group = @divExact(cfg.num_heads, cfg.num_kv_heads);
    const hg_tiles = @divTrunc(group + rows_per_tile - 1, rows_per_tile);
    const active_rows: usize = @intCast(@min(rows_per_tile, group));
    const n_d_sgs = cfg.n_d_sgs;
    const n_k_sgs = cfg.n_k_sgs;
    std.debug.assert(n_d_sgs == 1 or n_k_sgs == 1);
    std.debug.assert(slmBytes(n_k_sgs, n_d_sgs, @intCast(active_rows), cfg.head_dim) <= max_slm_bytes);

    const n_sgs = if (n_k_sgs > 1) n_k_sgs else n_d_sgs;
    const d_per_sg: i64 = @intCast(d_blocks * 16);

    const a = if (is_split_k) PagedSparseDpasSplitK.Kernel.args(b) else PagedSparseDpasDirect.Kernel.args(b);

    // hkv-fastest grid order: blockId(.x) = h_blk, blockId(.y) = q_idx, blockId(.z) = grid_split_idx.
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

    // Bank-conflict-free static SLM for staging 16-key K tiles per subgroup.
    const slm_k = b.allocSlm(cfg.dtype, &.{ n_sgs, tile_k, d_per_sg + 2 });
    const slm_s = if (n_d_sgs > 1)
        b.allocSlm(.f32, &.{ n_d_sgs, @as(i64, @intCast(active_rows)), tile_k })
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

    const zero_i32 = b.constant(.i32, 0);
    const neg_one_i32 = b.constant(.i32, -1);
    const zero_f = b.constant(.f32, 0.0);
    const one_f = b.constant(.f32, 1.0);
    const neg_large_v = b.constant(.f32, neg_large);
    const zero_dt = b.constant(cfg.dtype, 0.0);
    const scale_log2e_v = b.splat(&.{rows_per_tile}, .f32, cfg.scale * log2e);

    var active_if = b.openIfElse(is_active, .{});
    {
        const seq_id = common.findSeqId(b, a.query_start_len, q_idx_i32, cfg.num_seqs);
        const seq_len = b.memrefLoad(a.seq_lens, .{seq_id});
        const q_pos = if (cfg.bias_extent > 0) blk: {
            const q_start = b.memrefLoad(a.query_start_len, .{seq_id});
            const q_end = b.memrefLoad(a.query_start_len, .{seq_id.add(1)});
            break :blk seq_len.sub(q_end.sub(q_start)).add(q_idx_i32.sub(q_start));
        } else zero_i32;

        const total_tiles_const: i64 = @divTrunc(cfg.topk + tile_k - 1, tile_k);
        const total_tiles_v = b.constant(.i32, total_tiles_const);
        const wg_tile_lo, const wg_tile_hi = if (cfg.grid_splits > 1) blk: {
            const tiles_per_wg: i64 = @divTrunc(total_tiles_const + cfg.grid_splits - 1, cfg.grid_splits);
            const lo = grid_split_idx.fromIndex(.i32).mul(b.constant(.i32, tiles_per_wg));
            const hi = lo.add(b.constant(.i32, tiles_per_wg)).min(total_tiles_v);
            break :blk .{ lo, hi };
        } else .{ zero_i32, total_tiles_v };

        // Workgroup-uniform guard so all subgroups enter and hit barriers in lockstep.
        const wg_has_work = seq_len.gt(zero_i32).bitAnd(wg_tile_lo.lt(wg_tile_hi));

        const N_STATE = 2 + d_blocks;
        var state_types: [N_STATE]*const mlir.Type = undefined;
        inline for (0..N_STATE) |i| state_types[i] = b.vectorTy(&.{rows_per_tile}, .f32);

        var work_if = b.openIfElse(wg_has_work, state_types);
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

            var init_state: [N_STATE]Value = undefined;
            init_state[0] = b.splat(&.{rows_per_tile}, .f32, neg_large);
            init_state[1] = b.splat(&.{rows_per_tile}, .f32, 0.0);
            inline for (0..d_blocks) |db| {
                init_state[2 + db] = b.splat(&.{rows_per_tile}, .f32, 0.0);
            }

            const wg_tile_count = wg_tile_hi.sub(wg_tile_lo);
            const max_iters = if (n_k_sgs > 1)
                wg_tile_count.add(b.constant(.i32, n_k_sgs - 1)).div(b.constant(.i32, n_k_sgs))
            else
                wg_tile_count;

            const topk_i32 = b.constant(.i32, cfg.topk);
            const max_topk_i32 = b.constant(.i32, cfg.topk - 1);
            const k_sg_i32 = k_sg.fromIndex(.i32);

            b.setFastMath(true);

            var tile_loop = b.openFor(b.index(0), max_iters.toIndex(), b.index(1), init_state);
            {
                const iter_i32 = tile_loop.iv.fromIndex(.i32);
                const t_idx = if (n_k_sgs > 1)
                    wg_tile_lo.add(iter_i32.mul(b.constant(.i32, n_k_sgs))).add(k_sg_i32)
                else
                    wg_tile_lo.add(iter_i32);
                const t_in_bounds = t_idx.lt(wg_tile_hi);
                const slot_i32 = t_idx.mul(b.constant(.i32, tile_k)).add(lane_i32);
                const in_topk = t_in_bounds.bitAnd(slot_i32.lt(topk_i32));
                const safe_slot = common.clampI32(slot_i32, zero_i32, max_topk_i32);
                const loaded_idx = b.memrefLoad(a.indices, .{ q_idx, safe_slot });
                const raw_kpos = in_topk.select(loaded_idx, neg_one_i32);
                const lane_valid = in_topk.bitAnd(raw_kpos.ge(zero_i32)).bitAnd(raw_kpos.lt(seq_len));
                const lane_valid_i32 = lane_valid.toUnsigned(.i32);
                const tile_nonempty = common.warpMax16(lane_valid.select(one_f, zero_f)).gt(zero_f);

                // 1. Resolve physical addresses and gather K[0..15, d_per_sg] into bank-conflict-free SLM.
                var addr_if = b.openIfElse(tile_nonempty, .{ b.scalarTy(.i32), b.scalarTy(.i32) });
                {
                    const safe_pp, const safe_ip = resolveLogicalKey(
                        b,
                        a.block_table,
                        seq_id,
                        raw_kpos,
                        lane_valid,
                        cfg.page_size,
                        cfg.max_blocks,
                    );
                    var load_k = b.openFor(b.index(0), b.index(tile_k), b.index(1), .{});
                    {
                        const kk_i32 = load_k.iv.fromIndex(.i32);
                        const val_k = lane_valid_i32.shuffleIdx(kk_i32, 16).ne(zero_i32);
                        var vk_if = b.openIfElse(val_k, .{});
                        {
                            const pp_k = safe_pp.shuffleIdx(kk_i32, 16);
                            const ip_k = safe_ip.shuffleIdx(kk_i32, 16);
                            inline for (0..d_blocks) |db| {
                                const d_local = lane.add(@as(i64, db * 16));
                                const raw_k = b.memrefLoad(a.k_cache, .{ pp_k, ip_k, hkv, d_sg_base.add(d_local) });
                                const k_dt = if (common.isFp8(cfg.kv_dtype))
                                    common.decodeFp8ByteToDType(b, raw_k, cfg.kv_dtype, cfg.dtype)
                                else
                                    raw_k;
                                b.memrefStore(k_dt, slm_k, .{ sg, load_k.iv, d_local });
                            }
                            vk_if.elseBranch();
                        }
                        {
                            inline for (0..d_blocks) |db| {
                                b.memrefStore(zero_dt, slm_k, .{ sg, load_k.iv, lane.add(@as(i64, db * 16)) });
                            }
                            vk_if.close();
                        }
                        load_k.close();
                    }
                    addr_if.yieldThen(.{ safe_pp, safe_ip });
                }
                {
                    addr_if.yieldElse(.{ zero_i32, zero_i32 });
                }
                const safe_pp = addr_if.results[0];
                const safe_ip = addr_if.results[1];

                // Workgroup-uniform SLM fence + barrier before reading slm_k.
                b.fence(.slm, .workgroup);
                b.barrier();

                // 2. Matmul 1 (DPAS Q@K^T), SIMD16 online softmax, and Matmul 2 (DPAS P@V).
                var comp_if = b.openIfElse(tile_nonempty, state_types);
                {
                    var s_acc = b.splat(&.{rows_per_tile}, .f32, 0.0);
                    inline for (0..d_blocks) |db| {
                        var k_frag = b.splat(&.{tile_k}, cfg.dtype, 0.0);
                        inline for (0..tile_k) |kk| {
                            const elem = b.memrefLoad(slm_k, .{ sg, lane, @as(i64, db * 16 + kk) });
                            k_frag = k_frag.insert(&.{@as(i64, kk)}, elem);
                        }
                        s_acc = b.dpas(q_frags[db], k_frag, s_acc, .{});
                    }

                    if (n_d_sgs > 1) {
                        // n_k_sgs == 1 here, so tile_nonempty is workgroup-uniform across all d_sgs.
                        for (0..active_rows) |r| {
                            b.memrefStore(s_acc.extract(&.{@as(i64, @intCast(r))}), slm_s, .{ d_sg, @as(i64, @intCast(r)), lane });
                        }
                        b.fence(.slm, .workgroup);
                        b.barrier();
                        var s_sum = b.splat(&.{rows_per_tile}, .f32, 0.0);
                        for (0..active_rows) |r| {
                            var acc_r = b.memrefLoad(slm_s, .{ @as(i64, 0), @as(i64, @intCast(r)), lane });
                            var sg_i: i64 = 1;
                            while (sg_i < n_d_sgs) : (sg_i += 1) {
                                acc_r = acc_r.add(b.memrefLoad(slm_s, .{ sg_i, @as(i64, @intCast(r)), lane }));
                            }
                            s_sum = s_sum.insert(&.{@as(i64, @intCast(r))}, acc_r);
                        }
                        s_acc = s_sum;
                        b.barrier();
                    }

                    const s_scaled = s_acc.mul(scale_log2e_v);
                    const m_old_vec = tile_loop.carried[0];
                    const l_old_vec = tile_loop.carried[1];

                    var m_next_vec = b.splat(&.{rows_per_tile}, .f32, neg_large);
                    var l_next_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
                    var alpha_vec = b.splat(&.{rows_per_tile}, .f32, 0.0);
                    var p_frag = b.splat(&.{rows_per_tile}, cfg.dtype, 0.0);

                    for (0..active_rows) |r| {
                        var score = s_scaled.extract(&.{@as(i64, @intCast(r))});
                        if (cfg.bias_extent > 0) {
                            const hg = hg_base.add(@as(i64, @intCast(r)));
                            const h_safe = hkv.mul(group).add(hg).min(max_head_idx);
                            const dist = q_pos.sub(raw_kpos);
                            score = score.add(common.loadRelBiasLog2(b, a.rel_bias, q_idx, h_safe, dist, lane_valid, cfg.bias_extent));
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

                    // Broadcast each slot's resolved (phys_page, in_page, valid) once across d_blocks.
                    var pp_arr: [tile_k]Value = undefined;
                    var ip_arr: [tile_k]Value = undefined;
                    var val_arr: [tile_k]Value = undefined;
                    inline for (0..tile_k) |kk| {
                        pp_arr[kk] = safe_pp.shuffleIdx(@as(i32, kk), 16);
                        ip_arr[kk] = safe_ip.shuffleIdx(@as(i32, kk), 16);
                        val_arr[kk] = lane_valid_i32.shuffleIdx(@as(i32, kk), 16).ne(zero_i32);
                    }

                    var next_state: [N_STATE]Value = undefined;
                    next_state[0] = m_next_vec;
                    next_state[1] = l_next_vec;
                    inline for (0..d_blocks) |db| {
                        const o_scaled = tile_loop.carried[2 + db].mul(alpha_vec);
                        const d_global = d_sg_base.add(lane).add(@as(i64, db * 16));
                        var v_frag = b.splat(&.{tile_k}, cfg.dtype, 0.0);
                        inline for (0..tile_k) |kk| {
                            const raw_v = b.memrefLoad(a.v_cache, .{ pp_arr[kk], ip_arr[kk], hkv, d_global });
                            const v_dt = if (common.isFp8(cfg.kv_dtype))
                                common.decodeFp8ByteToDType(b, raw_v, cfg.kv_dtype, cfg.dtype)
                            else
                                raw_v;
                            v_frag = v_frag.insert(&.{@as(i64, kk)}, val_arr[kk].select(v_dt, zero_dt));
                        }
                        next_state[2 + db] = b.dpas(p_frag, v_frag, o_scaled, .{});
                    }
                    comp_if.yieldThen(next_state);
                }
                {
                    comp_if.yieldElse(tile_loop.carried);
                }

                // Workgroup-uniform barrier before next tile overwrites slm_k.
                b.barrier();

                tile_loop.yield(comp_if.results);
            }

            b.setFastMath(false);
            work_if.yieldThen(tile_loop.results);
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
            // WG-internal SLM reduction across k_sg = 0..n_k_sgs-1.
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

            var r_off: usize = 0;
            while (r_off < active_rows) : (r_off += @intCast(n_k_sgs)) {
                const r_idx = k_sg.add(@as(i64, @intCast(r_off)));
                var r_if = b.openIf(r_idx.lt(b.index(@intCast(active_rows))));
                {
                    const hg = hg_base.add(r_idx);
                    var hg_ok_if = b.openIf(hg.lt(group_idx));
                    {
                        const h = hkv.mul(group).add(hg);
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
// PagedSparseSg16: general SIMD16 fallback (bf16, f16, f32; any head_dim % 16 == 0)
// =============================================================================

pub const PagedSparseSg16 = struct {
    pub const Kernel = xe.Kernel(SparseConfig, .{
        .name = "xegpu_paged_sparse_sg16",
        .inputs = &.{ "q", "k_cache", "v_cache", "indices", "block_table", "seq_lens", "query_start_len", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .run = run,
    });

    pub fn headsPerWg(group: i64) i64 {
        if (group >= 8 and @rem(group, 8) == 0) return 8;
        if (group >= 4 and @rem(group, 4) == 0) return 4;
        if (group >= 2 and @rem(group, 2) == 0) return 2;
        return 1;
    }

    fn run(b: *Builder, cfg: SparseConfig) FinishError!void {
        std.debug.assert(@rem(cfg.head_dim, 16) == 0 and cfg.head_dim >= 16);
        std.debug.assert(cfg.page_size >= 1 and cfg.topk >= 1);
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

        const zero_i32 = b.constant(.i32, 0);
        const neg_one_i32 = b.constant(.i32, -1);
        const zero_f = b.constant(.f32, 0.0);
        const one_f = b.constant(.f32, 1.0);
        const neg_large_v = b.constant(.f32, neg_large);
        const zero_out = b.constant(cfg.dtype, 0.0);

        var active_if = b.openIfElse(is_active, .{});
        {
            const seq_id = common.findSeqId(b, a.query_start_len, q_idx_i32, cfg.num_seqs);
            const seq_len = b.memrefLoad(a.seq_lens, .{seq_id});
            const has_seq_keys = seq_len.gt(zero_i32);

            var has_keys_if = b.openIfElse(has_seq_keys, .{});
            {
                const q_pos = if (cfg.bias_extent > 0) blk: {
                    const q_start = b.memrefLoad(a.query_start_len, .{seq_id});
                    const q_end = b.memrefLoad(a.query_start_len, .{seq_id.add(1)});
                    break :blk seq_len.sub(q_end.sub(q_start)).add(q_idx_i32.sub(q_start));
                } else zero_i32;

                const scale_log2e = b.constant(.f32, cfg.scale * log2e);
                var q_regs = b.arena.allocator().alloc(Value, d_per_lane) catch return error.OutOfMemory;
                for (0..d_per_lane) |i| {
                    const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                    q_regs[i] = b.memrefLoad(a.q, .{ q_idx, h, d_idx }).to(.f32).mul(scale_log2e);
                }

                const init_acc = b.splat(&.{@as(i64, @intCast(d_per_lane))}, .f32, 0.0);
                const acc_ty = b.vectorTy(&.{@as(i64, @intCast(d_per_lane))}, .f32);
                const topk_i32 = b.constant(.i32, cfg.topk);
                const max_topk_i32 = b.constant(.i32, cfg.topk - 1);
                const total_tiles: i64 = @divTrunc(cfg.topk + tile_k - 1, tile_k);

                var tile_loop = b.openFor(
                    b.index(0),
                    b.index(total_tiles),
                    b.index(1),
                    .{ neg_large_v, zero_f, init_acc },
                );
                {
                    const slot_i32 = tile_loop.iv.fromIndex(.i32).mul(b.constant(.i32, tile_k)).add(lane_i32);
                    const in_topk = slot_i32.lt(topk_i32);
                    const safe_slot = common.clampI32(slot_i32, zero_i32, max_topk_i32);
                    const loaded_idx = b.memrefLoad(a.indices, .{ q_idx, safe_slot });
                    const raw_kpos = in_topk.select(loaded_idx, neg_one_i32);
                    const lane_valid = in_topk.bitAnd(raw_kpos.ge(zero_i32)).bitAnd(raw_kpos.lt(seq_len));
                    const lane_valid_i32 = lane_valid.toUnsigned(.i32);
                    const tile_nonempty = common.warpMax16(lane_valid.select(one_f, zero_f)).gt(zero_f);

                    var nonempty_if = b.openIfElse(tile_nonempty, .{ b.scalarTy(.f32), b.scalarTy(.f32), acc_ty });
                    {
                        const safe_pp, const safe_ip = resolveLogicalKey(
                            b,
                            a.block_table,
                            seq_id,
                            raw_kpos,
                            lane_valid,
                            cfg.page_size,
                            cfg.max_blocks,
                        );

                        // 1. Compute Q @ K^T for all valid keys in the 16-slot tile; lane k stores score_k.
                        var k_loop = b.openFor(b.index(0), b.index(tile_k), b.index(1), .{neg_large_v});
                        {
                            const k_i32 = k_loop.iv.fromIndex(.i32);
                            const val_k = lane_valid_i32.shuffleIdx(k_i32, 16).ne(zero_i32);
                            var vk_if = b.openIfElse(val_k, .{b.scalarTy(.f32)});
                            {
                                const pp_k = safe_pp.shuffleIdx(k_i32, 16);
                                const ip_k = safe_ip.shuffleIdx(k_i32, 16);
                                var partial = zero_f;
                                for (0..d_per_lane) |i| {
                                    const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                                    const raw_k = b.memrefLoad(a.k_cache, .{ pp_k, ip_k, hkv, d_idx });
                                    const k_val = if (common.isFp8(cfg.kv_dtype))
                                        common.decodeFp8ByteToF32(b, raw_k, cfg.kv_dtype)
                                    else
                                        raw_k.to(.f32);
                                    partial = partial.add(q_regs[i].mul(k_val));
                                }
                                var score = common.warpSum16(partial);
                                if (cfg.bias_extent > 0) {
                                    const kpos_k = raw_kpos.shuffleIdx(k_i32, 16);
                                    const dist = q_pos.sub(kpos_k);
                                    score = score.add(common.loadRelBiasLog2(
                                        b,
                                        a.rel_bias,
                                        q_idx,
                                        h,
                                        dist,
                                        b.constant(.i1, true),
                                        cfg.bias_extent,
                                    ));
                                }
                                vk_if.yieldThen(.{lane_i32.eq(k_i32).select(score, k_loop.carried[0])});
                            }
                            {
                                vk_if.yieldElse(.{k_loop.carried[0]});
                            }
                            k_loop.yield(.{vk_if.results[0]});
                        }
                        const my_score = k_loop.results[0];

                        // 2. SIMD16-parallel online softmax across all 16 lanes.
                        const m_old = tile_loop.carried[0];
                        const l_old = tile_loop.carried[1];
                        const acc_old = tile_loop.carried[2];

                        const m_tile = common.warpMax16(lane_valid.select(my_score, neg_large_v));
                        const is_first = l_old.eq(zero_f);
                        const m_new = is_first.select(m_tile, common.fmax(m_old, m_tile));
                        const m_diff = is_first.select(zero_f, m_old.sub(m_new));
                        const alpha = is_first.select(zero_f, m_diff.exp2());

                        const s_diff = lane_valid.select(my_score.sub(m_new), b.constant(.f32, -1000.0));
                        const p_lane = lane_valid.select(s_diff.exp2(), zero_f);
                        const l_tile = common.warpSum16(p_lane);
                        const l_new = l_old.mul(alpha).add(l_tile);

                        const acc_scaled = acc_old.mul(alpha);

                        // 3. Accumulate P @ V for valid keys in the tile.
                        var v_loop = b.openFor(b.index(0), b.index(tile_k), b.index(1), .{acc_scaled});
                        {
                            const k_i32 = v_loop.iv.fromIndex(.i32);
                            const val_k = lane_valid_i32.shuffleIdx(k_i32, 16).ne(zero_i32);
                            var vv_if = b.openIfElse(val_k, .{acc_ty});
                            {
                                const p_k = p_lane.shuffleIdx(k_i32, 16);
                                const pp_k = safe_pp.shuffleIdx(k_i32, 16);
                                const ip_k = safe_ip.shuffleIdx(k_i32, 16);
                                var acc_cur = v_loop.carried[0];
                                for (0..d_per_lane) |i| {
                                    const d_idx = lane.add(@as(i64, @intCast(i * 16)));
                                    const raw_v = b.memrefLoad(a.v_cache, .{ pp_k, ip_k, hkv, d_idx });
                                    const v_val = if (common.isFp8(cfg.kv_dtype))
                                        common.decodeFp8ByteToF32(b, raw_v, cfg.kv_dtype)
                                    else
                                        raw_v.to(.f32);
                                    const prev = acc_cur.extract(&.{@as(i64, @intCast(i))});
                                    acc_cur = acc_cur.insert(&.{@as(i64, @intCast(i))}, prev.add(p_k.mul(v_val)));
                                }
                                vv_if.yieldThen(.{acc_cur});
                            }
                            {
                                vv_if.yieldElse(.{v_loop.carried[0]});
                            }
                            v_loop.yield(.{vv_if.results[0]});
                        }

                        nonempty_if.yieldThen(.{ m_new, l_new, v_loop.results[0] });
                    }
                    {
                        nonempty_if.yieldElse(.{ tile_loop.carried[0], tile_loop.carried[1], tile_loop.carried[2] });
                    }
                    tile_loop.yield(.{ nonempty_if.results[0], nonempty_if.results[1], nonempty_if.results[2] });
                }

                // 4. Finalize with optional sink and store output.
                const m_final = tile_loop.results[0];
                const l_final = tile_loop.results[1];
                const acc_final = tile_loop.results[2];
                const out_scale = common.finalizeScale(b, m_final, l_final, a.sinks, q_idx, h, cfg.has_sinks);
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
// CPU / MLIR verification tests (zero GPU)
// =============================================================================

fn verifyMlirIr(ir: [:0]const u8) !void {
    const ctx = try xe.newContext();
    defer ctx.deinit();
    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

test "chooseSparsePlan scales dynamically across 16, 20, 32, and 64 Xe cores" {
    // Qwen4-like decode: B=1, hkv=2, group=8, hd=128, topk=2048.
    const p16 = chooseSparsePlan(1, 2, 8, 128, 2048, false, 16);
    const p20 = chooseSparsePlan(1, 2, 8, 128, 2048, false, 20);
    const p32 = chooseSparsePlan(1, 2, 8, 128, 2048, false, 32);
    const p64 = chooseSparsePlan(1, 2, 8, 128, 2048, false, 64);
    const p0 = chooseSparsePlan(1, 2, 8, 128, 2048, false, 0);
    const p256_xve = chooseSparsePlan(1, 2, 8, 128, 2048, false, 256);

    try std.testing.expect(p16.grid_splits >= 1 and p16.n_k_sgs >= 2);
    try std.testing.expect(p20.grid_splits >= p16.grid_splits);
    try std.testing.expect(p32.grid_splits >= p20.grid_splits);
    try std.testing.expect(p64.grid_splits >= p32.grid_splits);
    try std.testing.expectEqual(p32, p0);
    try std.testing.expectEqual(p32, p256_xve);

    // Wide head (hd=256) Qwen4 decode uses n_d_sgs=2 and grid Split-K.
    const pw32 = chooseSparsePlan(1, 2, 8, 256, 2048, false, 32);
    const pw64 = chooseSparsePlan(1, 2, 8, 256, 2048, false, 64);
    try std.testing.expectEqual(@as(i64, 2), pw32.n_d_sgs);
    try std.testing.expectEqual(@as(i64, 1), pw32.n_k_sgs);
    try std.testing.expect(pw32.grid_splits > 1);
    try std.testing.expect(pw64.grid_splits >= pw32.grid_splits);

    // Large prefill stays single-kernel (grid_splits == 1).
    const pp = chooseSparsePlan(512, 2, 8, 128, 2048, true, 32);
    try std.testing.expectEqual(@as(i64, 1), pp.grid_splits);
    try std.testing.expectEqual(@as(i64, 4), pp.n_k_sgs);

    // Tiny topk avoids split overhead.
    const ptiny = chooseSparsePlan(1, 1, 1, 64, 8, false, 32);
    try std.testing.expectEqual(@as(i64, 1), ptiny.grid_splits);
    try std.testing.expectEqual(@as(i64, 1), ptiny.n_k_sgs);

    // SLM budget never exceeds 64 KB across large-batch decode / wide-head / prefill shapes.
    for ([_]i64{ 16, 48, 64, 112, 128, 256, 512, 1024 }) |hd| {
        for ([_]i64{ 1, 4, 8, 16 }) |grp| {
            for ([_]i64{ 8, 32, 256, 2048 }) |tk| {
                for ([_]bool{ false, true }) |prefill| {
                    for ([_]i64{ 16, 32, 64 }) |cores| {
                        const plan = chooseSparsePlan(64, 2, grp, hd, tk, prefill, cores);
                        const active_rows = @min(rows_per_tile, grp);
                        try std.testing.expect(slmBytes(plan.n_k_sgs, plan.n_d_sgs, active_rows, hd) <= max_slm_bytes);
                    }
                }
            }
        }
    }
}

test "PagedSparseDpasDirect emits verified MLIR for Qwen4 QSA prefill and FP8 KV" {
    const allocator = std.testing.allocator;

    // 1. Qwen4 QSA prefill: bf16, hd=128, group=8, topk=2048, sinks + rel_bias + padded indices.
    {
        const cfg: SparseConfig = .{
            .dtype = .bf16,
            .kv_dtype = .bf16,
            .total_q_tokens = 256,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 16,
            .num_seqs = 4,
            .max_blocks = 256,
            .topk = 2048,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .has_sinks = true,
            .bias_extent = 32,
            .grid_splits = 1,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 256, 16, 128 }, .bf16),
            .init(.{ 128, 16, 2, 128 }, .bf16),
            .init(.{ 128, 16, 2, 128 }, .bf16),
            .init(.{ 256, 2048 }, .i32),
            .init(.{ 4, 256 }, .i32),
            .init(.{4}, .i32),
            .init(.{5}, .i32),
            .init(.{ 256, 16 }, .f32),
            .init(.{ 256, 16, 32 }, .f32),
            .init(.{ 256, 16, 128 }, .bf16),
        };
        const ir = try PagedSparseDpasDirect.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try verifyMlirIr(ir);
    }

    // 2. FP8 KV caches (f8e4m3fn + f8e5m2) with bf16 and f16 queries, non-pow2 page_size=12, odd topk=65.
    inline for (.{ .{ zml.DataType.bf16, DType.f8e4m3fn }, .{ zml.DataType.f16, DType.f8e5m2 } }) |pair| {
        const q_zml_dt = pair[0];
        const kv_xe_dt = pair[1];
        const cfg: SparseConfig = .{
            .dtype = xe.from(q_zml_dt),
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 8,
            .num_heads = 19,
            .num_kv_heads = 1,
            .head_dim = 128,
            .page_size = 12,
            .num_seqs = 3,
            .max_blocks = 32,
            .topk = 65,
            .scale = 0.08838835,
            .has_sinks = true,
            .bias_extent = 0,
            .grid_splits = 1,
            .n_k_sgs = 2,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 8, 19, 128 }, q_zml_dt),
            .init(.{ 64, 12, 1, 128 }, .u8),
            .init(.{ 64, 12, 1, 128 }, .u8),
            .init(.{ 8, 65 }, .i32),
            .init(.{ 3, 32 }, .i32),
            .init(.{3}, .i32),
            .init(.{4}, .i32),
            .init(.{ 8, 19 }, .f32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 8, 19, 128 }, q_zml_dt),
        };
        const ir = try PagedSparseDpasDirect.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try verifyMlirIr(ir);
    }
}

test "PagedSparseDpasSplitK + PagedDecodeReduce emits verified MLIR for Qwen4/Mistral5 decode" {
    const allocator = std.testing.allocator;

    // 1. Qwen4 decode Split-K with WG-internal n_k_sgs=4, grid_splits=16, hd=128, f8e4m3fn KV.
    {
        const cfg: SparseConfig = .{
            .dtype = .bf16,
            .kv_dtype = .f8e4m3fn,
            .total_q_tokens = 2,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 256,
            .topk = 2048,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .has_sinks = false,
            .bias_extent = 0,
            .grid_splits = 16,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const split_shapes = [_]zml.Shape{
            .init(.{ 2, 16, 128 }, .bf16),
            .init(.{ 128, 16, 2, 128 }, .u8),
            .init(.{ 128, 16, 2, 128 }, .u8),
            .init(.{ 2, 2048 }, .i32),
            .init(.{ 2, 256 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 2, 16, 16, 128 }, .f32),
            .init(.{ 2, 16, 16 }, .f32),
            .init(.{ 2, 16, 16 }, .f32),
        };
        const split_ir = try PagedSparseDpasSplitK.Kernel.emit(allocator, cfg, &split_shapes);
        defer allocator.free(split_ir);
        try std.testing.expect(std.mem.indexOf(u8, split_ir, "xegpu.dpas") != null);
        try verifyMlirIr(split_ir);
    }

    // 2. Wide-head Mistral5 / Qwen4 MQA decode: hd=512 (n_d_sgs=4), group=16, topk=2048, grid_splits=32.
    {
        const cfg: SparseConfig = .{
            .dtype = .bf16,
            .kv_dtype = .f8e4m3fn,
            .total_q_tokens = 1,
            .num_heads = 16,
            .num_kv_heads = 1,
            .head_dim = 512,
            .page_size = 32,
            .num_seqs = 1,
            .max_blocks = 256,
            .topk = 2048,
            .scale = 1.0 / @sqrt(@as(f32, 512.0)),
            .has_sinks = true,
            .bias_extent = 0,
            .grid_splits = 32,
            .n_k_sgs = 1,
            .n_d_sgs = 4,
        };
        const split_shapes = [_]zml.Shape{
            .init(.{ 1, 16, 512 }, .bf16),
            .init(.{ 128, 32, 1, 512 }, .u8),
            .init(.{ 128, 32, 1, 512 }, .u8),
            .init(.{ 1, 2048 }, .i32),
            .init(.{ 1, 256 }, .i32),
            .init(.{1}, .i32),
            .init(.{2}, .i32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 1, 16, 32, 512 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
        };
        const split_ir = try PagedSparseDpasSplitK.Kernel.emit(allocator, cfg, &split_shapes);
        defer allocator.free(split_ir);
        try verifyMlirIr(split_ir);

        const reduce_shapes = [_]zml.Shape{
            .init(.{ 1, 16, 32, 512 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
            .init(.{ 1, 16 }, .f32),
            .init(.{2}, .i32),
            .init(.{ 1, 16, 512 }, .bf16),
        };
        const reduce_ir = try paged_decode.PagedDecodeReduce.Kernel.emit(allocator, .{
            .dtype = .bf16,
            .total_q_tokens = 1,
            .num_heads = 16,
            .head_dim = 512,
            .num_splits = 32,
            .n_d_sgs = 4,
            .has_sinks = true,
            .num_seqs = 1,
        }, &reduce_shapes);
        defer allocator.free(reduce_ir);
        try verifyMlirIr(reduce_ir);
    }
}

test "PagedSparseSg16 emits verified MLIR for f32 queries and FP8 KV caches" {
    const allocator = std.testing.allocator;
    inline for (.{ .{ zml.DataType.f32, DType.f32, zml.DataType.f32 }, .{ zml.DataType.f32, DType.f8e4m3fn, zml.DataType.u8 }, .{ zml.DataType.bf16, DType.f8e5m2, zml.DataType.u8 } }) |tc| {
        const cfg: SparseConfig = .{
            .dtype = xe.from(tc[0]),
            .kv_dtype = tc[1],
            .total_q_tokens = 6,
            .num_heads = 8,
            .num_kv_heads = 2,
            .head_dim = 160,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 16,
            .topk = 33,
            .scale = 0.079,
            .has_sinks = true,
            .bias_extent = 16,
            .heads_per_wg = PagedSparseSg16.headsPerWg(4),
        };
        const shapes = [_]zml.Shape{
            .init(.{ 6, 8, 160 }, tc[0]),
            .init(.{ 32, 16, 2, 160 }, tc[2]),
            .init(.{ 32, 16, 2, 160 }, tc[2]),
            .init(.{ 6, 33 }, .i32),
            .init(.{ 2, 16 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 6, 8 }, .f32),
            .init(.{ 6, 8, 16 }, .f32),
            .init(.{ 6, 8, 160 }, tc[0]),
        };
        const ir = try PagedSparseSg16.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try verifyMlirIr(ir);
    }
}

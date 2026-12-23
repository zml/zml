//! XeGPU MoE routing, gather, activation, and top-k reduction kernels:
//! - `ArgsortTiles`: single-WG (256-thread / 16-SG) SLM counting sort & expert-aligned
//!   M-tile table builder supporting arbitrary `num_experts` (chunked SLM windows up to
//!   2048 experts/pass) and `-1` unrouted slots.
//! - `GatherActivations`: coalesced gather `input[T, D]` -> `a_perm[R_active, D]`.
//! - `Activate`: concatenated gate/up or ungated activation (all 9 `ActivationKind`s,
//!   including `relu2.clamp`, `capped_swiglu`, `swiglu` limit/bias, `swiglu_step`) +
//!   optional `.before_down` routing-weight scaling.
//! - `ReduceTopK`: weighted reduction across `top_k` with `-1` unrouted slot skipping
//!   and optional fused `per_route_after_down` RMSNorm (`unscaled`, `shared`, `per_expert`,
//!   NaN-safe even at `eps = 0`).

const std = @import("std");

const api = @import("zml/kernels/moe/api");
const common = @import("common.zig");
const xe = common.xe;
const Builder = common.Builder;
const DType = common.DType;
const FinishError = common.FinishError;
const NormMode = common.NormMode;
const Value = common.Value;

// =============================================================================
// ArgsortTiles: GPU counting sort + expert-aligned M-tile table builder
// =============================================================================

pub const ArgsortTiles = struct {
    pub const wg_threads: i64 = 256;
    pub const num_sgs: i64 = 16;
    pub const max_slm_experts: i64 = 2048;

    pub const Config = struct {
        num_routes: i64,
        num_experts: i64,
        tile_m: i64,
        max_tiles: i64,
    };

    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_moe_argsort_tiles",
        .inputs = &.{ "local_ids", "routing_weights" },
        .outputs = &.{ "order", "perm_pos", "w_perm", "tile_table", "meta" },
        .run = run,
    });

    pub fn maxTiles(num_routes: i64, num_experts: i64, tile_m: i64) i64 {
        return @max(1, @min(num_routes, num_experts + @divTrunc(num_routes + tile_m - 1, tile_m)));
    }

    fn run(b: *Builder, cfg: Config) FinishError!void {
        std.debug.assert(cfg.num_routes > 0 and cfg.num_experts > 0);
        std.debug.assert(cfg.tile_m > 0 and cfg.max_tiles > 0);

        const a = Kernel.args(b);
        const tid = b.threadId(.x);
        const tid_i32 = tid.fromIndex(.i32);
        const sg = tid.divUnsigned(16);
        const lane = tid.remUnsigned(16);
        const lane_i32 = lane.fromIndex(.i32);

        const slm_cap: i64 = @min(cfg.num_experts, max_slm_experts);
        const slm_cnt = b.allocSlm(.i32, &.{slm_cap});
        const slm_off = b.allocSlm(.i32, &.{slm_cap});
        const slm_sg_row = b.allocSlm(.i32, &.{num_sgs});
        const slm_sg_tile = b.allocSlm(.i32, &.{num_sgs});
        const slm_totals = b.allocSlm(.i32, &.{2});

        const zero_i32 = b.constant(.i32, 0);
        const one_i32 = b.constant(.i32, 1);
        const neg1_i32 = b.constant(.i32, -1);
        const tile_m_i32 = b.constant(.i32, cfg.tile_m);
        const tile_m_m1 = b.constant(.i32, cfg.tile_m - 1);
        const max_tiles_i32 = b.constant(.i32, cfg.max_tiles);

        // Initialize perm_pos[r] = -1 so unrouted/nonlocal slots stay marked -1.
        var init_perm = b.openFor(tid, b.index(cfg.num_routes), b.index(wg_threads), .{});
        {
            b.memrefStore(neg1_i32, a.perm_pos, .{init_perm.iv});
            init_perm.close();
        }
        b.barrier();

        // Process experts in windows of `slm_cap` (1 iteration for E <= 2048).
        var chunk_loop = b.openFor(
            b.index(0),
            b.index(cfg.num_experts),
            b.index(slm_cap),
            .{ zero_i32, zero_i32 },
        );
        {
            const e_base_idx = chunk_loop.iv;
            const e_base_i32 = e_base_idx.fromIndex(.i32);
            const rem_experts = b.index(cfg.num_experts).sub(e_base_idx);
            const chunk_e_idx = rem_experts.min(b.index(slm_cap));
            const chunk_e_i32 = chunk_e_idx.fromIndex(.i32);

            // 1. Clear SLM counts for this expert window.
            var clear_loop = b.openFor(tid, chunk_e_idx, b.index(wg_threads), .{});
            {
                b.memrefStore(zero_i32, slm_cnt, .{clear_loop.iv});
                clear_loop.close();
            }
            b.fence(.slm, .workgroup);
            b.barrier();

            // 2. Histogram routes belonging to [e_base, e_base + chunk_e).
            var hist_loop = b.openFor(tid, b.index(cfg.num_routes), b.index(wg_threads), .{});
            {
                const e = b.memrefLoad(a.local_ids, .{hist_loop.iv});
                const local_e = e.sub(e_base_i32);
                const in_chunk = local_e.ge(zero_i32).bitAnd(local_e.lt(chunk_e_i32));
                var if_in = b.openIf(in_chunk);
                {
                    const slot = common.atomicAddSlmI32(b, slm_cnt, local_e.toIndex(), one_i32);
                    b.memrefStore(slot, a.perm_pos, .{hist_loop.iv});
                    if_in.close();
                }
                hist_loop.close();
            }
            b.fence(.slm, .workgroup);
            b.barrier();

            // 3. 256-wide parallel prefix scan over experts in this chunk to compute
            //    per-expert row offsets and populate `tile_table`.
            var scan_loop = b.openFor(
                b.index(0),
                chunk_e_idx,
                b.index(wg_threads),
                .{ chunk_loop.carried[0], chunk_loop.carried[1] },
            );
            {
                const running_rows = scan_loop.carried[0];
                const running_tiles = scan_loop.carried[1];

                const sub_e_idx = scan_loop.iv.add(tid);
                const valid_e = sub_e_idx.lt(chunk_e_idx);
                const safe_e_idx = sub_e_idx.min(chunk_e_idx.sub(b.index(1)));

                const raw_c = b.memrefLoad(slm_cnt, .{safe_e_idx});
                const c = valid_e.select(raw_c, zero_i32);
                const has_c = c.gt(zero_i32);
                const t = has_c.select(c.add(tile_m_m1).div(tile_m_i32), zero_i32);

                const c_incl = common.warpInclusiveSum16I32(b, c, lane_i32);
                const t_incl = common.warpInclusiveSum16I32(b, t, lane_i32);
                const c_excl = c_incl.sub(c);
                const t_excl = t_incl.sub(t);

                var is_last_lane = b.openIf(lane_i32.eq(b.constant(.i32, 15)));
                {
                    b.memrefStore(c_incl, slm_sg_row, .{sg});
                    b.memrefStore(t_incl, slm_sg_tile, .{sg});
                    is_last_lane.close();
                }
                b.fence(.slm, .workgroup);
                b.barrier();

                // Subgroup 0 scans all 16 subgroup totals.
                var is_sg0 = b.openIf(sg.eq(b.index(0)));
                {
                    const sg_r = b.memrefLoad(slm_sg_row, .{lane});
                    const sg_t = b.memrefLoad(slm_sg_tile, .{lane});
                    const sg_r_incl = common.warpInclusiveSum16I32(b, sg_r, lane_i32);
                    const sg_t_incl = common.warpInclusiveSum16I32(b, sg_t, lane_i32);
                    b.memrefStore(sg_r_incl.sub(sg_r), slm_sg_row, .{lane});
                    b.memrefStore(sg_t_incl.sub(sg_t), slm_sg_tile, .{lane});
                    var is_lane15 = b.openIf(lane_i32.eq(b.constant(.i32, 15)));
                    {
                        b.memrefStore(sg_r_incl, slm_totals, .{b.index(0)});
                        b.memrefStore(sg_t_incl, slm_totals, .{b.index(1)});
                        is_lane15.close();
                    }
                    is_sg0.close();
                }
                b.fence(.slm, .workgroup);
                b.barrier();

                const sg_row_off = b.memrefLoad(slm_sg_row, .{sg});
                const sg_tile_off = b.memrefLoad(slm_sg_tile, .{sg});
                const chunk_rows = b.memrefLoad(slm_totals, .{b.index(0)});
                const chunk_tiles = b.memrefLoad(slm_totals, .{b.index(1)});

                var if_valid_e = b.openIf(valid_e);
                {
                    const row_base_e = running_rows.add(sg_row_off).add(c_excl);
                    const tile_base_e = running_tiles.add(sg_tile_off).add(t_excl);
                    b.memrefStore(row_base_e, slm_off, .{sub_e_idx});

                    const global_e = e_base_i32.add(sub_e_idx.fromIndex(.i32));
                    var tile_emit = b.openFor(b.index(0), t.toIndex(), b.index(1), .{});
                    {
                        const ti_i32 = tile_emit.iv.fromIndex(.i32);
                        const tbl_idx = tile_base_e.add(ti_i32);
                        var in_tbl = b.openIf(tbl_idx.lt(max_tiles_i32));
                        {
                            const t_off = ti_i32.mul(tile_m_i32);
                            const rows_in_tile = c.sub(t_off).min(tile_m_i32);
                            const tbl_idx_u = tbl_idx.toIndex();
                            b.memrefStore(global_e, a.tile_table, .{ tbl_idx_u, b.index(0) });
                            b.memrefStore(row_base_e.add(t_off), a.tile_table, .{ tbl_idx_u, b.index(1) });
                            b.memrefStore(rows_in_tile, a.tile_table, .{ tbl_idx_u, b.index(2) });
                            b.memrefStore(zero_i32, a.tile_table, .{ tbl_idx_u, b.index(3) });
                            in_tbl.close();
                        }
                        tile_emit.close();
                    }
                    if_valid_e.close();
                }

                b.barrier();
                scan_loop.yield(.{ running_rows.add(chunk_rows), running_tiles.add(chunk_tiles) });
            }

            // 4. Finalize permuted positions, inverse order, and permuted weights for this chunk.
            var scat_loop = b.openFor(tid, b.index(cfg.num_routes), b.index(wg_threads), .{});
            {
                const r_idx = scat_loop.iv;
                const e = b.memrefLoad(a.local_ids, .{r_idx});
                const local_e = e.sub(e_base_i32);
                const in_chunk = local_e.ge(zero_i32).bitAnd(local_e.lt(chunk_e_i32));
                var if_in = b.openIf(in_chunk);
                {
                    const local_rank = b.memrefLoad(a.perm_pos, .{r_idx});
                    const base_off = b.memrefLoad(slm_off, .{local_e.toIndex()});
                    const p = base_off.add(local_rank);
                    const p_idx = p.toIndex();
                    b.memrefStore(p, a.perm_pos, .{r_idx});
                    b.memrefStore(r_idx.fromIndex(.i32), a.order, .{p_idx});
                    const rw = b.memrefLoad(a.routing_weights, .{r_idx});
                    b.memrefStore(rw, a.w_perm, .{p_idx});
                    if_in.close();
                }
                scat_loop.close();
            }
            b.barrier();

            chunk_loop.yield(.{ scan_loop.results[0], scan_loop.results[1] });
        }

        const total_rows = chunk_loop.results[0];
        const total_tiles = chunk_loop.results[1];

        var is_t0 = b.openIf(tid_i32.eq(zero_i32));
        {
            b.memrefStore(total_tiles, a.meta, .{b.index(0)});
            b.memrefStore(total_rows, a.meta, .{b.index(1)});
            is_t0.close();
        }

        // Pad unused trailing tile slots with expert_id = -1.
        const pad_start = total_tiles.toIndex().add(tid);
        var pad_loop = b.openFor(pad_start, b.index(cfg.max_tiles), b.index(wg_threads), .{});
        {
            b.memrefStore(neg1_i32, a.tile_table, .{ pad_loop.iv, b.index(0) });
            b.memrefStore(zero_i32, a.tile_table, .{ pad_loop.iv, b.index(1) });
            b.memrefStore(zero_i32, a.tile_table, .{ pad_loop.iv, b.index(2) });
            b.memrefStore(zero_i32, a.tile_table, .{ pad_loop.iv, b.index(3) });
            pad_loop.close();
        }
    }
};

// =============================================================================
// GatherActivations: input[T, D] -> a_perm[R_active, D] in sorted order
// =============================================================================

pub const GatherActivations = struct {
    pub const wg_threads: i64 = 128;

    pub const Config = struct {
        num_routes: i64,
        topk: i64,
        hidden_size: i64,
        dtype: DType,
    };

    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_moe_gather",
        .inputs = &.{ "input", "order", "meta" },
        .outputs = &.{"a_perm"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Config) FinishError!void {
        const a = Kernel.args(b);
        const p = b.blockId(.x);
        const tid = b.threadId(.x);

        const total_active = b.memrefLoad(a.meta, .{b.index(1)}).toIndex();
        var active = b.openIf(p.lt(total_active));
        {
            const r = b.memrefLoad(a.order, .{p});
            const tok = r.div(b.constant(.i32, cfg.topk)).toIndex();
            var d_loop = b.openFor(tid, b.index(cfg.hidden_size), b.index(wg_threads), .{});
            {
                const val = b.memrefLoad(a.input, .{ tok, d_loop.iv });
                b.memrefStore(val, a.a_perm, .{ p, d_loop.iv });
                d_loop.close();
            }
            active.close();
        }
    }
};

// =============================================================================
// Activate: gate/up activation + optional `.before_down` routing-weight scaling
// =============================================================================

pub const Activate = struct {
    pub const wg_threads: i64 = 128;

    pub const Config = struct {
        num_routes: i64,
        num_experts: i64,
        intermediate: i64,
        dtype: DType,
        /// Optional output dtype (defaults to `dtype` when null; `.f32` avoids
        /// pre-quantization BF16/F16 rounding when `down` quantizes FP8 inputs).
        out_dtype: ?DType = null,
        activation: api.Activation,
        weight_before_down: bool,
        is_sorted: bool,
    };

    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_moe_activate",
        .inputs = &.{ "gu_out", "weights", "guard_meta" },
        .outputs = &.{"act_out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Config) FinishError!void {
        const a = Kernel.args(b);
        const out_dtype = cfg.out_dtype orelse cfg.dtype;
        const row = b.blockId(.y);
        const col = b.blockId(.x).mul(wg_threads).add(b.threadId(.x));

        const in_col = col.lt(b.index(cfg.intermediate));
        const in_row = if (cfg.is_sorted) blk: {
            const total_active = b.memrefLoad(a.guard_meta, .{b.index(1)}).toIndex();
            break :blk row.lt(total_active);
        } else blk: {
            const e = b.memrefLoad(a.guard_meta, .{row});
            break :blk e.ge(b.constant(.i32, 0)).bitAnd(e.lt(b.constant(.i32, cfg.num_experts)));
        };

        var col_if = b.openIf(in_col);
        {
            var active = b.openIfElse(in_row, .{});
            {
                const g = b.memrefLoad(a.gu_out, .{ row, col }).to(.f32);
                const u = if (cfg.activation.widthDivisor() == 2)
                    b.memrefLoad(a.gu_out, .{ row, col.add(b.index(cfg.intermediate)) }).to(.f32)
                else
                    b.constant(.f32, 0.0);

                var y = common.applyActivationF32(b, cfg.activation, g, u);
                if (cfg.weight_before_down) {
                    const rw = b.memrefLoad(a.weights, .{row});
                    y = y.mul(rw);
                }
                b.memrefStore(y.to(out_dtype), a.act_out, .{ row, col });
                active.elseBranch();
            }
            {
                b.memrefStore(b.constant(out_dtype, 0.0), a.act_out, .{ row, col });
                active.close();
            }
            col_if.close();
        }
    }
};

// =============================================================================
// ReduceTopK: weighted reduction across top_k + optional fused per-route RMSNorm
// =============================================================================

pub const ReduceTopK = struct {
    pub const plain_wg_threads: i64 = 128;
    pub const norm_wg_threads: i64 = 256;
    pub const norm_num_sgs: i64 = 16;

    pub const Config = struct {
        num_tokens: i64,
        topk: i64,
        num_experts: i64,
        hidden_size: i64,
        dtype: DType,
        weight_after_down: bool,
        is_sorted: bool,
        norm_mode: NormMode = .none,
        norm_eps: f32 = 0.0,
    };

    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_moe_reduce_topk",
        .inputs = &.{ "down_out", "local_ids", "perm_pos", "routing_weights", "norm_scale" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Config) FinishError!void {
        if (cfg.norm_mode == .none) {
            try runPlain(b, cfg);
        } else {
            try runNormalized(b, cfg);
        }
    }

    fn runPlain(b: *Builder, cfg: Config) FinishError!void {
        const a = Kernel.args(b);
        const tok = b.blockId(.y);
        const col = b.blockId(.x).mul(plain_wg_threads).add(b.threadId(.x));

        var in_bounds = b.openIf(tok.lt(b.index(cfg.num_tokens)).bitAnd(col.lt(b.index(cfg.hidden_size))));
        {
            const zero_i32 = b.constant(.i32, 0);
            const num_e_i32 = b.constant(.i32, cfg.num_experts);
            const base_r = tok.mul(cfg.topk);

            var k_loop = b.openFor(b.index(0), b.index(cfg.topk), b.index(1), .{b.constant(.f32, 0.0)});
            {
                const r = base_r.add(k_loop.iv);
                const e = b.memrefLoad(a.local_ids, .{r});
                const is_valid = e.ge(zero_i32).bitAnd(e.lt(num_e_i32));

                var if_valid = b.openIfElse(is_valid, .{b.scalarTy(.f32)});
                {
                    const src_row = if (cfg.is_sorted)
                        b.memrefLoad(a.perm_pos, .{r}).toIndex()
                    else
                        r;
                    var v = b.memrefLoad(a.down_out, .{ src_row, col }).to(.f32);
                    if (cfg.weight_after_down) {
                        const rw = b.memrefLoad(a.routing_weights, .{r});
                        v = v.mul(rw).to(cfg.dtype).to(.f32);
                    }
                    if_valid.yieldThen(.{k_loop.carried[0].add(v)});
                }
                {
                    if_valid.yieldElse(.{k_loop.carried[0]});
                }
                k_loop.yield(.{if_valid.results[0]});
            }

            b.memrefStore(k_loop.results[0].to(cfg.dtype), a.out, .{ tok, col });
            in_bounds.close();
        }
    }

    fn runNormalized(b: *Builder, cfg: Config) FinishError!void {
        const a = Kernel.args(b);
        const tok = b.blockId(.x);
        const tid = b.threadId(.x);
        const sg = tid.divUnsigned(16);
        const lane = tid.remUnsigned(16);
        const lane_i32 = lane.fromIndex(.i32);

        const slm_sg_sq = b.allocSlm(.f32, &.{norm_num_sgs});
        const slm_inv_rms = b.allocSlm(.f32, &.{cfg.topk});

        const zero_i32 = b.constant(.i32, 0);
        const zero_f32 = b.constant(.f32, 0.0);
        const num_e_i32 = b.constant(.i32, cfg.num_experts);
        const inv_d = b.constant(.f32, 1.0 / @as(f32, @floatFromInt(cfg.hidden_size)));
        const eps_v = b.constant(.f32, cfg.norm_eps);
        const base_r = tok.mul(cfg.topk);

        // Pass 1: Compute per-route inverse RMS for every active route of token `tok`.
        // Dropped routes (e < 0 or e >= E) are skipped BEFORE rsqrt so eps = 0 never produces NaN.
        var k_rms = b.openFor(b.index(0), b.index(cfg.topk), b.index(1), .{});
        {
            const r = base_r.add(k_rms.iv);
            const e = b.memrefLoad(a.local_ids, .{r});
            const is_valid = e.ge(zero_i32).bitAnd(e.lt(num_e_i32));

            var if_valid = b.openIfElse(is_valid, .{});
            {
                const src_row = if (cfg.is_sorted)
                    b.memrefLoad(a.perm_pos, .{r}).toIndex()
                else
                    r;

                var sq_loop = b.openFor(tid, b.index(cfg.hidden_size), b.index(norm_wg_threads), .{zero_f32});
                {
                    const x = b.memrefLoad(a.down_out, .{ src_row, sq_loop.iv }).to(.f32);
                    sq_loop.yield(.{sq_loop.carried[0].add(x.mul(x))});
                }

                const sg_sum = common.warpSum16(sq_loop.results[0]);
                var is_lane0 = b.openIf(lane_i32.eq(zero_i32));
                {
                    b.memrefStore(sg_sum, slm_sg_sq, .{sg});
                    is_lane0.close();
                }
                b.fence(.slm, .workgroup);
                b.barrier();

                var is_sg0 = b.openIf(sg.eq(b.index(0)));
                {
                    const part = b.memrefLoad(slm_sg_sq, .{lane});
                    const total_sq = common.warpSum16(part);
                    var is_t0 = b.openIf(lane_i32.eq(zero_i32));
                    {
                        const inv_rms = total_sq.mul(inv_d).add(eps_v).rsqrt();
                        b.memrefStore(inv_rms, slm_inv_rms, .{k_rms.iv});
                        is_t0.close();
                    }
                    is_sg0.close();
                }
                if_valid.elseBranch();
            }
            {
                var is_t0 = b.openIf(tid.eq(b.index(0)));
                {
                    b.memrefStore(zero_f32, slm_inv_rms, .{k_rms.iv});
                    is_t0.close();
                }
                if_valid.close();
            }
            b.fence(.slm, .workgroup);
            b.barrier();
            k_rms.close();
        }

        // Pass 2: Normalize, round to input dtype, weight, and sum over top_k in FP32.
        var d_loop = b.openFor(tid, b.index(cfg.hidden_size), b.index(norm_wg_threads), .{});
        {
            const col = d_loop.iv;
            var k_sum = b.openFor(b.index(0), b.index(cfg.topk), b.index(1), .{zero_f32});
            {
                const r = base_r.add(k_sum.iv);
                const e = b.memrefLoad(a.local_ids, .{r});
                const is_valid = e.ge(zero_i32).bitAnd(e.lt(num_e_i32));

                var if_valid = b.openIfElse(is_valid, .{b.scalarTy(.f32)});
                {
                    const src_row = if (cfg.is_sorted)
                        b.memrefLoad(a.perm_pos, .{r}).toIndex()
                    else
                        r;
                    const x = b.memrefLoad(a.down_out, .{ src_row, col }).to(.f32);
                    const inv_rms = b.memrefLoad(slm_inv_rms, .{k_sum.iv});
                    var y = x.mul(inv_rms);
                    switch (cfg.norm_mode) {
                        .rms_shared => y = y.mul(b.memrefLoad(a.norm_scale, .{ b.index(0), col })),
                        .rms_per_expert => y = y.mul(b.memrefLoad(a.norm_scale, .{ e.toIndex(), col })),
                        .rms_unscaled, .none => {},
                    }
                    // Match `api.sumNormalizedRoutes`: round normalized route to input dtype,
                    // then apply routing weight in FP32 and accumulate.
                    const rw = b.memrefLoad(a.routing_weights, .{r});
                    const contrib = y.to(cfg.dtype).to(.f32).mul(rw);
                    if_valid.yieldThen(.{k_sum.carried[0].add(contrib)});
                }
                {
                    if_valid.yieldElse(.{k_sum.carried[0]});
                }
                k_sum.yield(.{if_valid.results[0]});
            }
            b.memrefStore(k_sum.results[0].to(cfg.dtype), a.out, .{ tok, col });
            d_loop.close();
        }
    }
};

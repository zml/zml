//! Fused TP=8 FP8 block-128 MoE decode kernel (`FusedMoeTp8Kernel`) for TPU7x+.
//!
//! Eliminates EP=8 expert straggler imbalance (up to +47% per-layer max/avg waste),
//! `RouteAndGatherTcKernel`, and `CombineTokensKernel` for decode batches (`tokens <= 16`):
//! - Each TP shard holds all `E` experts sharded along the intermediate (`mid`) dimension:
//!   `gu_w: f8e4m3fn[L?, E, D, 2*M_loc]` (`gate` in `0..M_loc`, `up` in `M_loc..2*M_loc`),
//!   `dn_w: f8e4m3fn[L?, E, M_loc, D]`, with compact 1D SMEM F32 block-128 scales.
//! - SMEM compact-lists the `n_active <= min(E, tokens * topk)` active experts and builds
//!   each active expert's 16-element routing weight vector.
//! - 3-stage async DMA ring streams `[D, 2*M_loc]` + `[M_loc, D]` contiguous per-expert
//!   slabs into VMEM (`14.3 MiB` total for GLM-5.3), running persistent dual-MXU `gate_up`
//!   -> in-register SwiGLU -> `down` -> FP32 weighted accumulation directly into `out_acc`.
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const stdx = @import("stdx");
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;
const quant = @import("zml/kernels/scaled_dot/mosaic_tpu").quant;
const Capability = zml.platform.tpu.ComputeCapability;

pub const Cfg = struct {
    num_experts: i64,
    hidden_dim: i64,
    local_mid: i64,
    tokens: i64,
    tokens_pad: i64 = 16,
    topk: i64,
    /// When > 0, `gu_w` and `dn_w` have a leading `[num_layers, ...]` HBM axis indexed
    /// zero-copy via a 1-element `.smem` `layer_idx` scalar prefetch.
    num_layers: i64 = 0,
    capability: Capability = .v7x,

    pub fn routes(self: Cfg) i64 {
        return self.tokens * self.topk;
    }

    pub fn maxActive(self: Cfg) i64 {
        return @min(self.num_experts, self.routes());
    }

    pub fn guScaleLen(self: Cfg) i64 {
        return self.num_experts * @divExact(self.hidden_dim, 128) * @divExact(2 * self.local_mid, 128);
    }

    pub fn dnScaleLen(self: Cfg) i64 {
        return self.num_experts * @divExact(self.local_mid, 128) * @divExact(self.hidden_dim, 128);
    }
};

fn validateConfig(cfg: Cfg) void {
    std.debug.assert(cfg.num_experts > 0);
    std.debug.assert(cfg.hidden_dim >= 512 and @mod(cfg.hidden_dim, 512) == 0);
    std.debug.assert(cfg.local_mid >= 256 and @mod(cfg.local_mid, 256) == 0);
    std.debug.assert(cfg.tokens >= 1 and cfg.tokens <= cfg.tokens_pad);
    std.debug.assert(cfg.tokens_pad == 16);
    std.debug.assert(cfg.topk >= 1);
    std.debug.assert(cfg.capability.numLanes() == 128 and cfg.capability.numSublanes() == 8 and cfg.capability.mxuColumnSize() == 256);
}

fn silu(b: *mtt.Builder, x: mtt.Value, shape: []const i64) mtt.Value {
    const one = b.splat(@as(f32, 1.0), shape, .f32);
    return b.divf(x, b.addf(one, b.exp(b.negf(x))));
}

fn splat128x256Bf16(b: *mtt.Builder, s_left: mtt.Value, s_right: mtt.Value) mtt.Value {
    const lo16 = b.splat(s_left, &.{ 16, 128 }, .f32).to(.bf16);
    const hi16 = b.splat(s_right, &.{ 16, 128 }, .f32).to(.bf16);
    const row16 = b.concatenate(&.{ lo16, hi16 }, 1);
    const row32 = b.concatenate(&.{ row16, row16 }, 0);
    const row64 = b.concatenate(&.{ row32, row32 }, 0);
    return b.concatenate(&.{ row64, row64 }, 0);
}

fn loadSmemF32(b: *mtt.Builder, ref: mtt.Value, idx: mtt.Value) mtt.Value {
    return b.arithBitcast(b.scalarLoad(ref, &.{b.toIndex(idx)}), .f32);
}

/// Dequantizes one `[256, 256]` FP8 block-128 tile from `w_vmem` using 4 F32 scalars from SMEM.
fn dequant256x256Smem(
    b: *mtt.Builder,
    w_vmem: mtt.Value,
    s_smem: mtt.Value,
    e_base: mtt.Value,
    s_n_stride: i64,
    k0: i64,
    n0: i64,
) mtt.Value {
    const kb0 = @divExact(k0, 128);
    const nb0 = @divExact(n0, 128);
    const off00 = kb0 * s_n_stride + nb0;
    const off01 = off00 + 1;
    const off10 = (kb0 + 1) * s_n_stride + nb0;
    const off11 = off10 + 1;

    const s00 = loadSmemF32(b, s_smem, b.addi(e_base, b.constant(.i32, off00)));
    const s01 = loadSmemF32(b, s_smem, b.addi(e_base, b.constant(.i32, off01)));
    const s10 = loadSmemF32(b, s_smem, b.addi(e_base, b.constant(.i32, off10)));
    const s11 = loadSmemF32(b, s_smem, b.addi(e_base, b.constant(.i32, off11)));

    const top = splat128x256Bf16(b, s00, s01);
    const bot = splat128x256Bf16(b, s10, s11);
    const s_256 = b.concatenate(&.{ top, bot }, 0);
    const w_bf16 = b.vectorLoadShape(w_vmem, &.{ b.constIndex(k0), b.constIndex(n0) }, &.{ 256, 256 }).to(.bf16);
    return b.mulf(w_bf16, s_256);
}

fn sliceExpertHbm(b: *mtt.Builder, w_hbm: mtt.Value, li_opt: ?mtt.Value, e_id: mtt.Value, rows: i64, cols: i64) mtt.Value {
    const c0 = b.constant(.i32, 0);
    if (li_opt) |li| {
        return b.memRefAt(w_hbm, &.{ li, e_id, c0, c0 }, &.{ rows, cols }, &.{});
    }
    return b.memRefAt(w_hbm, &.{ e_id, c0, c0 }, &.{ rows, cols }, &.{});
}

fn runImpl(comptime has_layer_idx: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateConfig(cfg);
    if (has_layer_idx) std.debug.assert(cfg.num_layers > 0) else std.debug.assert(cfg.num_layers == 0);

    const num_stages: i64 = 3;
    const routes = cfg.routes();
    const max_active = cfg.maxActive();
    const gu_s_len = cfg.guScaleLen();
    const dn_s_len = cfg.dnScaleLen();
    const gu_w_shape: []const i64 = if (has_layer_idx)
        &.{ cfg.num_layers, cfg.num_experts, cfg.hidden_dim, 2 * cfg.local_mid }
    else
        &.{ cfg.num_experts, cfg.hidden_dim, 2 * cfg.local_mid };
    const dn_w_shape: []const i64 = if (has_layer_idx)
        &.{ cfg.num_layers, cfg.num_experts, cfg.local_mid, cfg.hidden_dim }
    else
        &.{ cfg.num_experts, cfg.local_mid, cfg.hidden_dim };

    const Spec = mtt.ArgSpec.Kind;
    const Args = struct {
        layer_idx: ?mtt.Value = null,
        flat_ids: mtt.Value,
        flat_weights: mtt.Value,
        gu_s: mtt.Value,
        dn_s: mtt.Value,
        x: mtt.Value,
        gu_w: mtt.Value,
        dn_w: mtt.Value,
        out: mtt.Value,
        gu_ring: mtt.Value,
        dn_ring: mtt.Value,
        out_acc: mtt.Value,
        h_buf: mtt.Value,
        expert_slot: mtt.Value,
        active_experts: mtt.Value,
        active_weights: mtt.Value,
        gu_sems: mtt.Value,
        dn_sems: mtt.Value,
    };

    const a: Args = if (has_layer_idx) blk: {
        const d = try b.declareArgsOpts(.{
            .layer_idx = Spec{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .flat_ids = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .flat_weights = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .gu_s = Spec{ .ref = .{ .shape = &.{gu_s_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .dn_s = Spec{ .ref = .{ .shape = &.{dn_s_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .x = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
            .gu_w = Spec{ .ref = .{ .shape = gu_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .dn_w = Spec{ .ref = .{ .shape = dn_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .out = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
            .gu_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.hidden_dim, 2 * cfg.local_mid }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .dn_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.local_mid, cfg.hidden_dim }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .out_acc = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
            .h_buf = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.local_mid }, .dtype = .bf16, .memory_space = .vmem, .role = .scratch } },
            .expert_slot = Spec{ .ref = .{ .shape = &.{cfg.num_experts}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_experts = Spec{ .ref = .{ .shape = &.{max_active}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_weights = Spec{ .ref = .{ .shape = &.{ max_active, cfg.tokens_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .gu_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .dn_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
        }, &.{}, .{
            .core_type = .tc,
            .dimension_semantics = &.{},
            .scalar_prefetch = 5,
            .scratch_operands = 9,
        });
        break :blk .{
            .layer_idx = d.layer_idx,
            .flat_ids = d.flat_ids,
            .flat_weights = d.flat_weights,
            .gu_s = d.gu_s,
            .dn_s = d.dn_s,
            .x = d.x,
            .gu_w = d.gu_w,
            .dn_w = d.dn_w,
            .out = d.out,
            .gu_ring = d.gu_ring,
            .dn_ring = d.dn_ring,
            .out_acc = d.out_acc,
            .h_buf = d.h_buf,
            .expert_slot = d.expert_slot,
            .active_experts = d.active_experts,
            .active_weights = d.active_weights,
            .gu_sems = d.gu_sems,
            .dn_sems = d.dn_sems,
        };
    } else blk: {
        const d = try b.declareArgsOpts(.{
            .flat_ids = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .flat_weights = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .gu_s = Spec{ .ref = .{ .shape = &.{gu_s_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .dn_s = Spec{ .ref = .{ .shape = &.{dn_s_len}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .x = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
            .gu_w = Spec{ .ref = .{ .shape = gu_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .dn_w = Spec{ .ref = .{ .shape = dn_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .out = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
            .gu_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.hidden_dim, 2 * cfg.local_mid }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .dn_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.local_mid, cfg.hidden_dim }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .out_acc = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
            .h_buf = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.local_mid }, .dtype = .bf16, .memory_space = .vmem, .role = .scratch } },
            .expert_slot = Spec{ .ref = .{ .shape = &.{cfg.num_experts}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_experts = Spec{ .ref = .{ .shape = &.{max_active}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_weights = Spec{ .ref = .{ .shape = &.{ max_active, cfg.tokens_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .gu_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .dn_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
        }, &.{}, .{
            .core_type = .tc,
            .dimension_semantics = &.{},
            .scalar_prefetch = 4,
            .scratch_operands = 9,
        });
        break :blk .{
            .flat_ids = d.flat_ids,
            .flat_weights = d.flat_weights,
            .gu_s = d.gu_s,
            .dn_s = d.dn_s,
            .x = d.x,
            .gu_w = d.gu_w,
            .dn_w = d.dn_w,
            .out = d.out,
            .gu_ring = d.gu_ring,
            .dn_ring = d.dn_ring,
            .out_acc = d.out_acc,
            .h_buf = d.h_buf,
            .expert_slot = d.expert_slot,
            .active_experts = d.active_experts,
            .active_weights = d.active_weights,
            .gu_sems = d.gu_sems,
            .dn_sems = d.dn_sems,
        };
    };

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c2 = b.constant(.i32, 2);
    const c3 = b.constant(.i32, 3);
    const neg1 = b.constant(.i32, -1);
    const c0_idx = b.constIndex(0);
    const c_experts = b.constant(.i32, cfg.num_experts);
    const c_tokens = b.constant(.i32, cfg.tokens);
    const c_topk = b.constant(.i32, cfg.topk);
    const li_opt: ?mtt.Value = if (a.layer_idx) |lref| b.scalarLoad(lref, &.{c0_idx}) else null;

    // 1. Build compact active expert list + per-expert 16-token routing weights in SMEM.
    var init_slot = b.openFor(c0, c_experts, c1, .{});
    {
        b.scalarStore(a.expert_slot, neg1, &.{b.toIndex(init_slot.iv)});
        init_slot.close();
    }

    var t_loop = b.openFor(c0, c_tokens, c1, .{c0});
    {
        const t = t_loop.iv;
        const t_base = b.muli(t, c_topk);
        var k_loop = b.openFor(c0, c_topk, c1, .{t_loop.carried[0]});
        {
            const n_act = k_loop.carried[0];
            const r = b.addi(t_base, k_loop.iv);
            const r_idx = b.toIndex(r);
            const e = b.scalarLoad(a.flat_ids, &.{r_idx});
            const valid = b.andi(b.cmpi(.sge, e, c0), b.cmpi(.slt, e, c_experts));
            var if_valid = b.openIfElse(valid, .{.i32});
            {
                const e_idx = b.toIndex(e);
                const slot0 = b.scalarLoad(a.expert_slot, &.{e_idx});
                var if_new = b.openIfElse(b.cmpi(.slt, slot0, c0), .{ .i32, .i32 });
                {
                    b.scalarStore(a.expert_slot, n_act, &.{e_idx});
                    b.scalarStore(a.active_experts, e, &.{b.toIndex(n_act)});
                    const n_act_idx = b.toIndex(n_act);
                    var z_lp = b.openFor(c0, c_tokens, c1, .{});
                    {
                        b.scalarStore(a.active_weights, c0, &.{ n_act_idx, b.toIndex(z_lp.iv) });
                        z_lp.close();
                    }
                    if_new.yieldThen(.{ n_act, b.addi(n_act, c1) });
                    if_new.yieldElse(.{ slot0, n_act });
                }
                const slot = if_new.results[0];
                const next_n = if_new.results[1];
                const slot_idx = b.toIndex(slot);
                const t_idx = b.toIndex(t);
                const prev_w = b.arithBitcast(b.scalarLoad(a.active_weights, &.{ slot_idx, t_idx }), .f32);
                const add_w = b.arithBitcast(b.scalarLoad(a.flat_weights, &.{r_idx}), .f32);
                b.scalarStore(a.active_weights, b.arithBitcast(b.addf(prev_w, add_w), .i32), &.{ slot_idx, t_idx });
                if_valid.yieldThen(.{next_n});
                if_valid.yieldElse(.{n_act});
            }
            k_loop.yield(.{if_valid.results[0]});
        }
        t_loop.yield(.{k_loop.results[0]});
    }
    const n_active = t_loop.results[0];

    // 2. Enqueue initial 2-deep prefetch (s = 0 and s = 1) BEFORE zeroing out_acc so
    //    HBM DMAs overlap with out_acc zeroing.
    const gu_shape: []const i64 = &.{ cfg.hidden_dim, 2 * cfg.local_mid };
    const dn_shape: []const i64 = &.{ cfg.local_mid, cfg.hidden_dim };
    inline for (0..2) |p| {
        const p_val = b.constant(.i32, @as(i64, @intCast(p)));
        var if_p = b.openIf(b.cmpi(.slt, p_val, n_active));
        {
            const e_p = b.scalarLoad(a.active_experts, &.{b.constIndex(@intCast(p))});
            const gu_src = sliceExpertHbm(b, a.gu_w, li_opt, e_p, cfg.hidden_dim, 2 * cfg.local_mid);
            const gu_dst = b.memRefSlot(a.gu_ring, p_val, gu_shape);
            b.enqueueDma(gu_src, gu_dst, b.semAt(a.gu_sems, &.{p_val}), .{});

            const dn_src = sliceExpertHbm(b, a.dn_w, li_opt, e_p, cfg.local_mid, cfg.hidden_dim);
            const dn_dst = b.memRefSlot(a.dn_ring, p_val, dn_shape);
            b.enqueueDma(dn_src, dn_dst, b.semAt(a.dn_sems, &.{p_val}), .{});
            if_p.close();
        }
    }

    // Zero out_acc [16, D] f32 while initial expert DMAs are in flight.
    const d_tiles_256: usize = @intCast(@divExact(cfg.hidden_dim, 256));
    const zero_16x256 = b.zeros(&.{ cfg.tokens_pad, 256 }, .f32);
    for (0..d_tiles_256) |dt| {
        b.vectorStoreAt(a.out_acc, zero_16x256, &.{ c0_idx, b.constIndex(@as(i64, @intCast(dt)) * 256) });
    }

    const steps_k_gu: usize = @intCast(@divExact(cfg.hidden_dim, 256));
    const steps_mid: usize = @intCast(@divExact(cfg.local_mid, 256));
    const steps_n_dn: usize = @intCast(@divExact(cfg.hidden_dim, 512));
    const gu_s_n_stride = @divExact(2 * cfg.local_mid, 128);
    const gu_s_per_e = @divExact(cfg.hidden_dim, 128) * gu_s_n_stride;
    const dn_s_n_stride = @divExact(cfg.hidden_dim, 128);
    const dn_s_per_e = @divExact(cfg.local_mid, 128) * dn_s_n_stride;

    const tile_8x128: []const i64 = &.{ 8, 128 };
    const row_iota8 = b.iota(tile_8x128, .i32, &.{0});
    const zero_8x128 = b.zeros(tile_8x128, .f32);

    // 3. Main active-expert 3-stage pipelined loop.
    var s_loop = b.openFor(c0, n_active, c1, .{});
    {
        const s = s_loop.iv;
        const cur_st = b.remsi(s, c3);
        const cur_e = b.scalarLoad(a.active_experts, &.{b.toIndex(s)});

        // Issue prefetch for s + 2 into the free 3rd ring slot ((s + 2) % 3 != s % 3).
        const pf = b.addi(s, c2);
        var if_pf = b.openIf(b.cmpi(.slt, pf, n_active));
        {
            const pf_st = b.remsi(pf, c3);
            const e_pf = b.scalarLoad(a.active_experts, &.{b.toIndex(pf)});
            const gu_src_pf = sliceExpertHbm(b, a.gu_w, li_opt, e_pf, cfg.hidden_dim, 2 * cfg.local_mid);
            const gu_dst_pf = b.memRefSlot(a.gu_ring, pf_st, gu_shape);
            b.enqueueDma(gu_src_pf, gu_dst_pf, b.semAt(a.gu_sems, &.{pf_st}), .{});

            const dn_src_pf = sliceExpertHbm(b, a.dn_w, li_opt, e_pf, cfg.local_mid, cfg.hidden_dim);
            const dn_dst_pf = b.memRefSlot(a.dn_ring, pf_st, dn_shape);
            b.enqueueDma(dn_src_pf, dn_dst_pf, b.semAt(a.dn_sems, &.{pf_st}), .{});
            if_pf.close();
        }

        // Build per-expert routing weight vector [16, 256] f32 from SMEM active_weights[s, 0..tokens)
        // BEFORE waiting on gu_sems so this scalar+VPU work overlaps with HBM DMA.
        const s_idx = b.toIndex(s);
        var w_lo = zero_8x128;
        var w_hi = zero_8x128;
        const lo_n: usize = @intCast(@min(cfg.tokens, 8));
        for (0..lo_n) |dr| {
            const w0 = b.arithBitcast(b.scalarLoad(a.active_weights, &.{ s_idx, b.constIndex(@intCast(dr)) }), .f32);
            const mask = b.cmpi(.eq, row_iota8, b.splat(@as(i32, @intCast(dr)), tile_8x128, .i32));
            w_lo = b.select(mask, b.splat(w0, tile_8x128, .f32), w_lo);
        }
        if (cfg.tokens > 8) {
            const hi_n: usize = @intCast(cfg.tokens - 8);
            for (0..hi_n) |dr| {
                const w1 = b.arithBitcast(b.scalarLoad(a.active_weights, &.{ s_idx, b.constIndex(@intCast(dr + 8)) }), .f32);
                const mask = b.cmpi(.eq, row_iota8, b.splat(@as(i32, @intCast(dr)), tile_8x128, .i32));
                w_hi = b.select(mask, b.splat(w1, tile_8x128, .f32), w_hi);
            }
        }
        const w_16x128 = b.concatenate(&.{ w_lo, w_hi }, 0);
        const w_16x256 = b.concatenate(&.{ w_16x128, w_16x128 }, 1);

        // Wait on current expert's gate_up weights.
        const gu_src_cur = sliceExpertHbm(b, a.gu_w, li_opt, cur_e, cfg.hidden_dim, 2 * cfg.local_mid);
        const gu_vmem = b.memRefSlot(a.gu_ring, cur_st, gu_shape);
        b.waitDma2(b.semAt(a.gu_sems, &.{cur_st}), gu_src_cur, gu_vmem, .{});

        // gate_up [16, D] @ [D, 2*M_loc] -> fused SwiGLU * w_t -> h_bf16 [16, M_loc].
        // Folding per-token routing weight `w_t` into `h_bf16` once (by linearity of `h @ W_down`)
        // avoids 24x `mulf(16x256)` in the down-projection epilogue and frees 4 VREGs in `down`.
        const gu_e_base = b.muli(cur_e, b.constant(.i32, gu_s_per_e));
        const XLoader = struct {
            x_vmem: mtt.Value,
            rows: i64,
            pub fn load(self: @This(), builder: *mtt.Builder, k_step: usize) mtt.Value {
                return builder.vectorLoadShape(self.x_vmem, &.{ builder.constIndex(0), builder.constIndex(@as(i64, @intCast(k_step)) * 256) }, &.{ self.rows, 256 });
            }
        };
        const x_loader: XLoader = .{ .x_vmem = a.x, .rows = cfg.tokens_pad };

        for (0..steps_mid) |ms| {
            const gate_n0: i64 = @as(i64, @intCast(ms)) * 256;
            const up_n0: i64 = cfg.local_mid + gate_n0;
            const GuRhsLoader = struct {
                w_vmem: mtt.Value,
                s_smem: mtt.Value,
                e_base: mtt.Value,
                s_n_stride: i64,
                n0s: [2]i64,
                pub fn load(self: @This(), builder: *mtt.Builder, lane: usize, k_step: usize) mtt.Value {
                    return dequant256x256Smem(builder, self.w_vmem, self.s_smem, self.e_base, self.s_n_stride, @as(i64, @intCast(k_step)) * 256, self.n0s[lane]);
                }
            };
            const gu_rhs: GuRhsLoader = .{
                .w_vmem = gu_vmem,
                .s_smem = a.gu_s,
                .e_base = gu_e_base,
                .s_n_stride = gu_s_n_stride,
                .n0s = .{ gate_n0, up_n0 },
            };
            const SwigluEpilogue = struct {
                rows: i64,
                h_buf_ref: mtt.Value,
                w_vec: mtt.Value,
                n0: i64,
                pub fn apply(self: @This(), builder: *mtt.Builder, res0: mtt.Value, res1_opt: ?mtt.Value) void {
                    const shape_256: []const i64 = &.{ self.rows, 256 };
                    const act = builder.mulf(builder.mulf(silu(builder, res0, shape_256), res1_opt.?), self.w_vec).to(.bf16);
                    builder.vectorStoreAt(self.h_buf_ref, act, &.{ builder.constIndex(0), builder.constIndex(self.n0) });
                }
            };
            quant.mxu.stagedDualMxuPass(b, steps_k_gu, cfg.tokens_pad, 2, false, x_loader, gu_rhs, SwigluEpilogue{
                .rows = cfg.tokens_pad,
                .h_buf_ref = a.h_buf,
                .w_vec = w_16x256,
                .n0 = gate_n0,
            });
        }

        // Wait on current expert's down weights.
        const dn_src_cur = sliceExpertHbm(b, a.dn_w, li_opt, cur_e, cfg.local_mid, cfg.hidden_dim);
        const dn_vmem = b.memRefSlot(a.dn_ring, cur_st, dn_shape);
        b.waitDma2(b.semAt(a.dn_sems, &.{cur_st}), dn_src_cur, dn_vmem, .{});

        // down [16, M_loc] @ [M_loc, D] -> accumulate directly into out_acc [16, D] f32.
        const dn_e_base = b.muli(cur_e, b.constant(.i32, dn_s_per_e));
        const HLoader = struct {
            h_buf_ref: mtt.Value,
            h_single: ?mtt.Value,
            rows: i64,
            pub fn load(self: @This(), builder: *mtt.Builder, k_step: usize) mtt.Value {
                if (self.h_single) |hv| return hv;
                return builder.vectorLoadShape(self.h_buf_ref, &.{ builder.constIndex(0), builder.constIndex(@as(i64, @intCast(k_step)) * 256) }, &.{ self.rows, 256 });
            }
        };
        const h_single: ?mtt.Value = if (steps_mid == 1)
            b.vectorLoadShape(a.h_buf, &.{ c0_idx, c0_idx }, &.{ cfg.tokens_pad, 256 })
        else
            null;
        const DnRhsLoader = struct {
            w_vmem: mtt.Value,
            s_smem: mtt.Value,
            e_base: mtt.Value,
            s_n_stride: i64,
            pub fn resetForNStep(_: @This(), _: usize) void {}
            pub fn load(self: @This(), builder: *mtt.Builder, n_off: i64, _: usize, k_step: usize) mtt.Value {
                return dequant256x256Smem(builder, self.w_vmem, self.s_smem, self.e_base, self.s_n_stride, @as(i64, @intCast(k_step)) * 256, n_off);
            }
        };
        const AccEpilogue = struct {
            out_acc_ref: mtt.Value,
            rows: i64,
            pub fn store(self: @This(), builder: *mtt.Builder, n_off: i64, mult: i64, res0: mtt.Value, res1_opt: ?mtt.Value) void {
                const z0 = builder.constIndex(0);
                const c_n0 = builder.constIndex(n_off);
                const prev0 = builder.vectorLoadShape(self.out_acc_ref, &.{ z0, c_n0 }, &.{ self.rows, 256 });
                builder.vectorStoreAt(self.out_acc_ref, builder.addf(prev0, res0), &.{ z0, c_n0 });
                if (mult == 2) {
                    const c_n1 = builder.constIndex(n_off + 256);
                    const prev1 = builder.vectorLoadShape(self.out_acc_ref, &.{ z0, c_n1 }, &.{ self.rows, 256 });
                    builder.vectorStoreAt(self.out_acc_ref, builder.addf(prev1, res1_opt.?), &.{ z0, c_n1 });
                }
            }
        };
        quant.mxu.stagedDirectAllN(
            b,
            steps_mid,
            steps_n_dn,
            false,
            2,
            cfg.tokens_pad,
            false,
            HLoader{ .h_buf_ref = a.h_buf, .h_single = h_single, .rows = cfg.tokens_pad },
            DnRhsLoader{ .w_vmem = dn_vmem, .s_smem = a.dn_s, .e_base = dn_e_base, .s_n_stride = dn_s_n_stride },
            AccEpilogue{ .out_acc_ref = a.out_acc, .rows = cfg.tokens_pad },
        );

        s_loop.close();
    }

    // 4. Cast out_acc [16, D] f32 -> out [16, D] bf16.
    for (0..d_tiles_256) |dt| {
        const col_idx = b.constIndex(@as(i64, @intCast(dt)) * 256);
        const acc_v = b.vectorLoadShape(a.out_acc, &.{ c0_idx, col_idx }, &.{ cfg.tokens_pad, 256 });
        b.vectorStoreAt(a.out, acc_v.to(.bf16), &.{ c0_idx, col_idx });
    }
}

pub fn run(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, b, cfg);
}

pub fn runLayer(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(true, b, cfg);
}

pub const Kernel = mtt_kernel.Kernel(Cfg, .{
    .name = "moe_tp_fused_fp8_b128",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "flat_ids", "flat_weights", "gu_s", "dn_s", "x", "gu_w", "dn_w" },
    .outputs = &.{"out"},
    .run = run,
});

pub const LayerKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "moe_tp_fused_fp8_b128_layer",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "layer_idx", "flat_ids", "flat_weights", "gu_s", "dn_s", "x", "gu_w", "dn_w" },
    .outputs = &.{"out"},
    .run = runLayer,
});

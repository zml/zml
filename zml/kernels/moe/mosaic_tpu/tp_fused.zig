//! Fused TP=8 FP8 block-128 MoE decode kernel (`FusedMoeTp8Kernel`) for TPU7x+.
//!
//! Eliminates EP=8 expert straggler imbalance (up to +47% per-layer max/avg waste),
//! `RouteAndGatherTcKernel`, and `CombineTokensKernel` for decode batches (`tokens <= 16`):
//! - Each TP shard holds all `E` experts sharded along the intermediate (`mid`) dimension:
//!   `gu_w: f8e4m3fn[L_w?, E, D, 2*M_loc]` (`gate` in `0..M_loc`, `up` in `M_loc..2*M_loc`),
//!   `dn_w: f8e4m3fn[L_w?, E, M_loc, D]`, with 128-padded per-expert 1D HBM F32 scales
//!   (`gu_s: i32[L_s? * E * gu_s_pad]`, `dn_s: i32[L_s? * E * dn_s_pad]`) streamed
//!   asynchronously into 3-stage SMEM rings only for active experts.
//! - When `shared_expert_idx >= 0`, immediately enqueues the always-active shared expert
//!   into ring slot 0 at cycle 0 so routing compaction and `out_acc` zeroing overlap behind
//!   its HBM DMA.
//! - 3-stage async DMA ring streams `[D, 2*M_loc]` + `[M_loc, D]` contiguous per-expert
//!   slabs into VMEM, running persistent dual-MXU `gate_up` -> in-register SwiGLU ->
//!   `down` -> FP32 weighted accumulation directly into `out_acc`.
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
    /// zero-copy via `layer_idx[0]`.
    num_layers: i64 = 0,
    /// When > 0, `gu_s` and `dn_s` hold `[scale_num_layers * num_experts * s_pad]` in HBM
    /// indexed zero-copy via `layer_idx[1]`.
    scale_num_layers: i64 = 0,
    /// Optional always-active shared expert index (`0 <= idx < num_experts`) applied with
    /// routing weight `1.0` to all `0..tokens` rows and prefetched at cycle 0.
    shared_expert_idx: i64 = -1,
    capability: Capability = .v7x,

    pub fn routes(self: Cfg) i64 {
        return self.tokens * self.topk;
    }

    pub fn maxActive(self: Cfg) i64 {
        const extra: i64 = if (self.shared_expert_idx >= 0) 1 else 0;
        return @min(self.num_experts, self.routes() + extra);
    }

    pub fn guScalePerExpert(self: Cfg) i64 {
        return @divExact(self.hidden_dim, 128) * @divExact(2 * self.local_mid, 128);
    }

    pub fn dnScalePerExpert(self: Cfg) i64 {
        return @divExact(self.local_mid, 128) * @divExact(self.hidden_dim, 128);
    }

    pub fn guScalePad(self: Cfg) i64 {
        return std.mem.alignForward(i64, self.guScalePerExpert(), 128);
    }

    pub fn dnScalePad(self: Cfg) i64 {
        return std.mem.alignForward(i64, self.dnScalePerExpert(), 128);
    }

    pub fn guScaleTotalLen(self: Cfg) i64 {
        const layers: i64 = if (self.scale_num_layers > 0) self.scale_num_layers else 1;
        return layers * self.num_experts * self.guScalePad();
    }

    pub fn dnScaleTotalLen(self: Cfg) i64 {
        const layers: i64 = if (self.scale_num_layers > 0) self.scale_num_layers else 1;
        return layers * self.num_experts * self.dnScalePad();
    }
};

fn validateConfig(cfg: Cfg) void {
    std.debug.assert(cfg.num_experts > 0);
    std.debug.assert(cfg.hidden_dim >= 512 and @mod(cfg.hidden_dim, 512) == 0);
    std.debug.assert(cfg.local_mid >= 256 and @mod(cfg.local_mid, 256) == 0);
    std.debug.assert(cfg.tokens >= 1 and cfg.tokens <= cfg.tokens_pad);
    std.debug.assert(cfg.tokens_pad == 8 or cfg.tokens_pad == 16);
    std.debug.assert(cfg.topk >= 1);
    std.debug.assert(cfg.shared_expert_idx == -1 or (cfg.shared_expert_idx >= 0 and cfg.shared_expert_idx < cfg.num_experts));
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

fn loadSmemRingF32(b: *mtt.Builder, ring: mtt.Value, slot_idx: mtt.Value, off: i64) mtt.Value {
    return b.arithBitcast(b.scalarLoad(ring, &.{ slot_idx, b.constIndex(off) }), .f32);
}

/// Dequantizes one `[256, 256]` FP8 block-128 tile from `w_vmem` using 4 F32 scalars from SMEM ring.
fn dequant256x256Smem(
    b: *mtt.Builder,
    w_vmem: mtt.Value,
    s_ring: mtt.Value,
    slot_idx: mtt.Value,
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

    const s00 = loadSmemRingF32(b, s_ring, slot_idx, off00);
    const s01 = loadSmemRingF32(b, s_ring, slot_idx, off01);
    const s10 = loadSmemRingF32(b, s_ring, slot_idx, off10);
    const s11 = loadSmemRingF32(b, s_ring, slot_idx, off11);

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

fn sliceScaleHbm(b: *mtt.Builder, s_hbm: mtt.Value, s_layer_base: ?mtt.Value, e_id: mtt.Value, s_pad: i64) mtt.Value {
    const e_off = b.muli(e_id, b.constant(.i32, s_pad));
    const off = if (s_layer_base) |base| b.addi(base, e_off) else e_off;
    return b.memRefAt(s_hbm, &.{off}, &.{s_pad}, &.{});
}

fn runImpl(comptime has_layer_idx: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateConfig(cfg);
    if (has_layer_idx) {
        std.debug.assert(cfg.num_layers > 0 or cfg.scale_num_layers > 0);
    } else {
        std.debug.assert(cfg.num_layers == 0 and cfg.scale_num_layers == 0);
    }

    const num_stages: i64 = 3;
    const routes = cfg.routes();
    const max_active = cfg.maxActive();
    const gu_s_pad = cfg.guScalePad();
    const dn_s_pad = cfg.dnScalePad();
    const gu_s_total = cfg.guScaleTotalLen();
    const dn_s_total = cfg.dnScaleTotalLen();
    const gu_w_shape: []const i64 = if (cfg.num_layers > 0)
        &.{ cfg.num_layers, cfg.num_experts, cfg.hidden_dim, 2 * cfg.local_mid }
    else
        &.{ cfg.num_experts, cfg.hidden_dim, 2 * cfg.local_mid };
    const dn_w_shape: []const i64 = if (cfg.num_layers > 0)
        &.{ cfg.num_layers, cfg.num_experts, cfg.local_mid, cfg.hidden_dim }
    else
        &.{ cfg.num_experts, cfg.local_mid, cfg.hidden_dim };

    const Spec = mtt.ArgSpec.Kind;
    const Args = struct {
        layer_idx: ?mtt.Value = null,
        flat_ids: mtt.Value,
        flat_weights: mtt.Value,
        x: mtt.Value,
        gu_w: mtt.Value,
        gu_s: mtt.Value,
        dn_w: mtt.Value,
        dn_s: mtt.Value,
        out: mtt.Value,
        gu_ring: mtt.Value,
        dn_ring: mtt.Value,
        out_acc: mtt.Value,
        h_buf: mtt.Value,
        gu_s_ring: mtt.Value,
        dn_s_ring: mtt.Value,
        expert_slot: mtt.Value,
        active_experts: mtt.Value,
        active_weights: mtt.Value,
        gu_sems: mtt.Value,
        dn_sems: mtt.Value,
        gu_s_sems: mtt.Value,
        dn_s_sems: mtt.Value,
    };

    const a: Args = if (has_layer_idx) blk: {
        const d = try b.declareArgsOpts(.{
            .layer_idx = Spec{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .flat_ids = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .flat_weights = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .x = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
            .gu_w = Spec{ .ref = .{ .shape = gu_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .gu_s = Spec{ .ref = .{ .shape = &.{gu_s_total}, .dtype = .i32, .memory_space = .hbm } },
            .dn_w = Spec{ .ref = .{ .shape = dn_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .dn_s = Spec{ .ref = .{ .shape = &.{dn_s_total}, .dtype = .i32, .memory_space = .hbm } },
            .out = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
            .gu_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.hidden_dim, 2 * cfg.local_mid }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .dn_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.local_mid, cfg.hidden_dim }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .out_acc = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
            .h_buf = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.local_mid }, .dtype = .bf16, .memory_space = .vmem, .role = .scratch } },
            .gu_s_ring = Spec{ .ref = .{ .shape = &.{ num_stages, gu_s_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .dn_s_ring = Spec{ .ref = .{ .shape = &.{ num_stages, dn_s_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .expert_slot = Spec{ .ref = .{ .shape = &.{cfg.num_experts}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_experts = Spec{ .ref = .{ .shape = &.{max_active}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_weights = Spec{ .ref = .{ .shape = &.{ max_active, cfg.tokens_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .gu_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .dn_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .gu_s_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .dn_s_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
        }, &.{}, .{
            .core_type = .tc,
            .dimension_semantics = &.{},
            .scalar_prefetch = 3,
            .scratch_operands = 13,
        });
        break :blk .{
            .layer_idx = d.layer_idx,
            .flat_ids = d.flat_ids,
            .flat_weights = d.flat_weights,
            .x = d.x,
            .gu_w = d.gu_w,
            .gu_s = d.gu_s,
            .dn_w = d.dn_w,
            .dn_s = d.dn_s,
            .out = d.out,
            .gu_ring = d.gu_ring,
            .dn_ring = d.dn_ring,
            .out_acc = d.out_acc,
            .h_buf = d.h_buf,
            .gu_s_ring = d.gu_s_ring,
            .dn_s_ring = d.dn_s_ring,
            .expert_slot = d.expert_slot,
            .active_experts = d.active_experts,
            .active_weights = d.active_weights,
            .gu_sems = d.gu_sems,
            .dn_sems = d.dn_sems,
            .gu_s_sems = d.gu_s_sems,
            .dn_s_sems = d.dn_s_sems,
        };
    } else blk: {
        const d = try b.declareArgsOpts(.{
            .flat_ids = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .flat_weights = Spec{ .ref = .{ .shape = &.{routes}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .x = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
            .gu_w = Spec{ .ref = .{ .shape = gu_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .gu_s = Spec{ .ref = .{ .shape = &.{gu_s_total}, .dtype = .i32, .memory_space = .hbm } },
            .dn_w = Spec{ .ref = .{ .shape = dn_w_shape, .dtype = .f8e4m3fn, .memory_space = .hbm } },
            .dn_s = Spec{ .ref = .{ .shape = &.{dn_s_total}, .dtype = .i32, .memory_space = .hbm } },
            .out = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
            .gu_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.hidden_dim, 2 * cfg.local_mid }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .dn_ring = Spec{ .ref = .{ .shape = &.{ num_stages, cfg.local_mid, cfg.hidden_dim }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .scratch } },
            .out_acc = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.hidden_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
            .h_buf = Spec{ .ref = .{ .shape = &.{ cfg.tokens_pad, cfg.local_mid }, .dtype = .bf16, .memory_space = .vmem, .role = .scratch } },
            .gu_s_ring = Spec{ .ref = .{ .shape = &.{ num_stages, gu_s_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .dn_s_ring = Spec{ .ref = .{ .shape = &.{ num_stages, dn_s_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .expert_slot = Spec{ .ref = .{ .shape = &.{cfg.num_experts}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_experts = Spec{ .ref = .{ .shape = &.{max_active}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .active_weights = Spec{ .ref = .{ .shape = &.{ max_active, cfg.tokens_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
            .gu_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .dn_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .gu_s_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
            .dn_s_sems = .{ .sem_array = .{ .shape = &.{num_stages}, .kind = .dma } },
        }, &.{}, .{
            .core_type = .tc,
            .dimension_semantics = &.{},
            .scalar_prefetch = 2,
            .scratch_operands = 13,
        });
        break :blk .{
            .flat_ids = d.flat_ids,
            .flat_weights = d.flat_weights,
            .x = d.x,
            .gu_w = d.gu_w,
            .gu_s = d.gu_s,
            .dn_w = d.dn_w,
            .dn_s = d.dn_s,
            .out = d.out,
            .gu_ring = d.gu_ring,
            .dn_ring = d.dn_ring,
            .out_acc = d.out_acc,
            .h_buf = d.h_buf,
            .gu_s_ring = d.gu_s_ring,
            .dn_s_ring = d.dn_s_ring,
            .expert_slot = d.expert_slot,
            .active_experts = d.active_experts,
            .active_weights = d.active_weights,
            .gu_sems = d.gu_sems,
            .dn_sems = d.dn_sems,
            .gu_s_sems = d.gu_s_sems,
            .dn_s_sems = d.dn_s_sems,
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
    const w_li_opt: ?mtt.Value = if (cfg.num_layers > 0) b.scalarLoad(a.layer_idx.?, &.{c0_idx}) else null;
    const gu_s_base: ?mtt.Value = if (cfg.scale_num_layers > 0)
        b.muli(b.scalarLoad(a.layer_idx.?, &.{b.constIndex(1)}), b.constant(.i32, cfg.num_experts * gu_s_pad))
    else
        null;
    const dn_s_base: ?mtt.Value = if (cfg.scale_num_layers > 0)
        b.muli(b.scalarLoad(a.layer_idx.?, &.{b.constIndex(1)}), b.constant(.i32, cfg.num_experts * dn_s_pad))
    else
        null;

    const gu_shape: []const i64 = &.{ cfg.hidden_dim, 2 * cfg.local_mid };
    const dn_shape: []const i64 = &.{ cfg.local_mid, cfg.hidden_dim };

    const enqueueExpert = struct {
        fn call(
            bb: *mtt.Builder,
            c_cfg: Cfg,
            args_: Args,
            w_li: ?mtt.Value,
            gu_base: ?mtt.Value,
            dn_base: ?mtt.Value,
            e_id: mtt.Value,
            slot: mtt.Value,
        ) void {
            const z0 = bb.constant(.i32, 0);
            const gu_sh: []const i64 = &.{ c_cfg.hidden_dim, 2 * c_cfg.local_mid };
            const dn_sh: []const i64 = &.{ c_cfg.local_mid, c_cfg.hidden_dim };
            const gu_sp = c_cfg.guScalePad();
            const dn_sp = c_cfg.dnScalePad();

            const gu_src = sliceExpertHbm(bb, args_.gu_w, w_li, e_id, c_cfg.hidden_dim, 2 * c_cfg.local_mid);
            const gu_dst = bb.memRefSlot(args_.gu_ring, slot, gu_sh);
            bb.enqueueDma(gu_src, gu_dst, bb.semAt(args_.gu_sems, &.{slot}), .{});

            const gu_s_src = sliceScaleHbm(bb, args_.gu_s, gu_base, e_id, gu_sp);
            const gu_s_dst = bb.memRefAt(args_.gu_s_ring, &.{ slot, z0 }, &.{gu_sp}, &.{});
            bb.enqueueDma(gu_s_src, gu_s_dst, bb.semAt(args_.gu_s_sems, &.{slot}), .{});

            const dn_src = sliceExpertHbm(bb, args_.dn_w, w_li, e_id, c_cfg.local_mid, c_cfg.hidden_dim);
            const dn_dst = bb.memRefSlot(args_.dn_ring, slot, dn_sh);
            bb.enqueueDma(dn_src, dn_dst, bb.semAt(args_.dn_sems, &.{slot}), .{});

            const dn_s_src = sliceScaleHbm(bb, args_.dn_s, dn_base, e_id, dn_sp);
            const dn_s_dst = bb.memRefAt(args_.dn_s_ring, &.{ slot, z0 }, &.{dn_sp}, &.{});
            bb.enqueueDma(dn_s_src, dn_s_dst, bb.semAt(args_.dn_s_sems, &.{slot}), .{});
        }
    }.call;

    // 0. If a shared expert is fused, kick off its HBM DMA into slot 0 at cycle 0 so
    //    routing compaction and `out_acc` zeroing execute completely behind the DMA.
    const has_shared = cfg.shared_expert_idx >= 0;
    if (has_shared) {
        enqueueExpert(b, cfg, a, w_li_opt, gu_s_base, dn_s_base, b.constant(.i32, cfg.shared_expert_idx), c0);
    }

    // 1. Build compact active expert list + per-expert routing weights in SMEM.
    var init_slot = b.openFor(c0, c_experts, c1, .{});
    {
        b.scalarStore(a.expert_slot, neg1, &.{b.toIndex(init_slot.iv)});
        init_slot.close();
    }

    const init_n_active: mtt.Value = if (has_shared) blk_sh: {
        const sh_e = b.constant(.i32, cfg.shared_expert_idx);
        const one_bits = b.constant(.i32, @as(i64, @as(i32, @bitCast(@as(f32, 1.0)))));
        b.scalarStore(a.expert_slot, c0, &.{b.toIndex(sh_e)});
        b.scalarStore(a.active_experts, sh_e, &.{c0_idx});
        var sh_w = b.openFor(c0, c_tokens, c1, .{});
        {
            const first_id = b.scalarLoad(a.flat_ids, &.{b.toIndex(b.muli(sh_w.iv, c_topk))});
            const tok_w = b.select(b.cmpi(.sge, first_id, c0), one_bits, c0);
            b.scalarStore(a.active_weights, tok_w, &.{ c0_idx, b.toIndex(sh_w.iv) });
            sh_w.close();
        }
        break :blk_sh c1;
    } else c0;

    var t_loop = b.openFor(c0, c_tokens, c1, .{init_n_active});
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

    // 2. Enqueue remaining initial 2-deep prefetch BEFORE zeroing out_acc.
    for (0..2) |p| {
        if (has_shared and p == 0) continue;
        const p_val = b.constant(.i32, @as(i64, @intCast(p)));
        var if_p = b.openIf(b.cmpi(.slt, p_val, n_active));
        {
            const e_p = b.scalarLoad(a.active_experts, &.{b.constIndex(@intCast(p))});
            enqueueExpert(b, cfg, a, w_li_opt, gu_s_base, dn_s_base, e_p, p_val);
            if_p.close();
        }
    }

    // Zero out_acc [tokens_pad, D] f32 while initial expert DMAs are in flight.
    const d_tiles_256: usize = @intCast(@divExact(cfg.hidden_dim, 256));
    const zero_pad256 = b.zeros(&.{ cfg.tokens_pad, 256 }, .f32);
    for (0..d_tiles_256) |dt| {
        b.vectorStoreAt(a.out_acc, zero_pad256, &.{ c0_idx, b.constIndex(@as(i64, @intCast(dt)) * 256) });
    }

    const steps_k_gu: usize = @intCast(@divExact(cfg.hidden_dim, 256));
    const steps_mid: usize = @intCast(@divExact(cfg.local_mid, 256));
    const steps_n_dn: usize = @intCast(@divExact(cfg.hidden_dim, 512));
    const gu_s_n_stride = @divExact(2 * cfg.local_mid, 128);
    const dn_s_n_stride = @divExact(cfg.hidden_dim, 128);

    const tile_8x128: []const i64 = &.{ 8, 128 };
    const row_iota8 = b.iota(tile_8x128, .i32, &.{0});
    const zero_8x128 = b.zeros(tile_8x128, .f32);

    // 3. Main active-expert 3-stage pipelined loop.
    var s_loop = b.openFor(c0, n_active, c1, .{});
    {
        const s = s_loop.iv;
        const cur_st = b.remsi(s, c3);
        const cur_st_idx = b.toIndex(cur_st);
        const cur_e = b.scalarLoad(a.active_experts, &.{b.toIndex(s)});

        // Issue prefetch for s + 2 into the free 3rd ring slot ((s + 2) % 3 != s % 3).
        const pf = b.addi(s, c2);
        var if_pf = b.openIf(b.cmpi(.slt, pf, n_active));
        {
            const pf_st = b.remsi(pf, c3);
            const e_pf = b.scalarLoad(a.active_experts, &.{b.toIndex(pf)});
            enqueueExpert(b, cfg, a, w_li_opt, gu_s_base, dn_s_base, e_pf, pf_st);
            if_pf.close();
        }

        // Build per-expert routing weight vector [tokens_pad, 256] f32 from SMEM active_weights[s, 0..tokens)
        // BEFORE waiting on gu_sems so this scalar+VPU work overlaps with HBM DMA.
        const s_idx = b.toIndex(s);
        var w_lo = zero_8x128;
        const lo_n: usize = @intCast(@min(cfg.tokens, 8));
        for (0..lo_n) |dr| {
            const w0 = b.arithBitcast(b.scalarLoad(a.active_weights, &.{ s_idx, b.constIndex(@intCast(dr)) }), .f32);
            const mask = b.cmpi(.eq, row_iota8, b.splat(@as(i32, @intCast(dr)), tile_8x128, .i32));
            w_lo = b.select(mask, b.splat(w0, tile_8x128, .f32), w_lo);
        }
        const w_rows_128 = if (cfg.tokens_pad == 8) w_lo else blk_w16: {
            var w_hi = zero_8x128;
            if (cfg.tokens > 8) {
                const hi_n: usize = @intCast(cfg.tokens - 8);
                for (0..hi_n) |dr| {
                    const w1 = b.arithBitcast(b.scalarLoad(a.active_weights, &.{ s_idx, b.constIndex(@intCast(dr + 8)) }), .f32);
                    const mask = b.cmpi(.eq, row_iota8, b.splat(@as(i32, @intCast(dr)), tile_8x128, .i32));
                    w_hi = b.select(mask, b.splat(w1, tile_8x128, .f32), w_hi);
                }
            }
            break :blk_w16 b.concatenate(&.{ w_lo, w_hi }, 0);
        };
        const w_pad_256 = b.concatenate(&.{ w_rows_128, w_rows_128 }, 1);

        // Wait on current expert's gate_up weights and scales.
        const gu_src_cur = sliceExpertHbm(b, a.gu_w, w_li_opt, cur_e, cfg.hidden_dim, 2 * cfg.local_mid);
        const gu_vmem = b.memRefSlot(a.gu_ring, cur_st, gu_shape);
        b.waitDma2(b.semAt(a.gu_sems, &.{cur_st}), gu_src_cur, gu_vmem, .{});
        const gu_s_src_cur = sliceScaleHbm(b, a.gu_s, gu_s_base, cur_e, gu_s_pad);
        const gu_s_dst_cur = b.memRefAt(a.gu_s_ring, &.{ cur_st, c0 }, &.{gu_s_pad}, &.{});
        b.waitDma2(b.semAt(a.gu_s_sems, &.{cur_st}), gu_s_src_cur, gu_s_dst_cur, .{});

        // gate_up [tokens_pad, D] @ [D, 2*M_loc] -> fused SwiGLU * w_t -> h_bf16 [tokens_pad, M_loc].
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
                s_ring: mtt.Value,
                slot_idx: mtt.Value,
                s_n_stride: i64,
                n0s: [2]i64,
                pub fn load(self: @This(), builder: *mtt.Builder, lane: usize, k_step: usize) mtt.Value {
                    return dequant256x256Smem(builder, self.w_vmem, self.s_ring, self.slot_idx, self.s_n_stride, @as(i64, @intCast(k_step)) * 256, self.n0s[lane]);
                }
            };
            const gu_rhs: GuRhsLoader = .{
                .w_vmem = gu_vmem,
                .s_ring = a.gu_s_ring,
                .slot_idx = cur_st_idx,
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
                .w_vec = w_pad_256,
                .n0 = gate_n0,
            });
        }

        // Wait on current expert's down weights and scales.
        const dn_src_cur = sliceExpertHbm(b, a.dn_w, w_li_opt, cur_e, cfg.local_mid, cfg.hidden_dim);
        const dn_vmem = b.memRefSlot(a.dn_ring, cur_st, dn_shape);
        b.waitDma2(b.semAt(a.dn_sems, &.{cur_st}), dn_src_cur, dn_vmem, .{});
        const dn_s_src_cur = sliceScaleHbm(b, a.dn_s, dn_s_base, cur_e, dn_s_pad);
        const dn_s_dst_cur = b.memRefAt(a.dn_s_ring, &.{ cur_st, c0 }, &.{dn_s_pad}, &.{});
        b.waitDma2(b.semAt(a.dn_s_sems, &.{cur_st}), dn_s_src_cur, dn_s_dst_cur, .{});

        // down [tokens_pad, M_loc] @ [M_loc, D] -> accumulate directly into out_acc [tokens_pad, D] f32.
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
            s_ring: mtt.Value,
            slot_idx: mtt.Value,
            s_n_stride: i64,
            pub fn resetForNStep(_: @This(), _: usize) void {}
            pub fn load(self: @This(), builder: *mtt.Builder, n_off: i64, _: usize, k_step: usize) mtt.Value {
                return dequant256x256Smem(builder, self.w_vmem, self.s_ring, self.slot_idx, self.s_n_stride, @as(i64, @intCast(k_step)) * 256, n_off);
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
            DnRhsLoader{ .w_vmem = dn_vmem, .s_ring = a.dn_s_ring, .slot_idx = cur_st_idx, .s_n_stride = dn_s_n_stride },
            AccEpilogue{ .out_acc_ref = a.out_acc, .rows = cfg.tokens_pad },
        );

        s_loop.close();
    }

    // 4. Cast out_acc [tokens_pad, D] f32 -> out [tokens_pad, D] bf16.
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
    .inputs = &.{ "flat_ids", "flat_weights", "x", "gu_w", "gu_s", "dn_w", "dn_s" },
    .outputs = &.{"out"},
    .run = run,
});

pub const LayerKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "moe_tp_fused_fp8_b128_layer",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "layer_idx", "flat_ids", "flat_weights", "x", "gu_w", "gu_s", "dn_w", "dn_s" },
    .outputs = &.{"out"},
    .run = runLayer,
});

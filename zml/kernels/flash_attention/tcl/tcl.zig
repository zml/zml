//! Furiosa RNGD native TCL FlashAttention kernels (`OneShot` and chunked/tiled `Flash`).
//!
//! Operates directly on dense contiguous `[B, Q, H, Hd]` / `[B, K, Hkv, Hd]` tensors via
//! `b.indexRead` with zero page tables, zero block-table metadata, and zero gathers:
//! - `OneShot` (`Lk <= 1024`, small score footprint): straight-line `b.fuse()` kernel so decode
//!   and short-prefill attention fold directly into surrounding QKV/O-projection fusions.
//! - `Flash` (long KV or large batched prefill): chunked-KV online softmax (`b.openFor`) with
//!   optional outer Q-tiling (`Bq = 64`) and causal early-exit trip count `ceil((max(pos) + Lq) / Ck)`.
const std = @import("std");

const builder = @import("dsl/tcl/builder");
const stdx = @import("stdx");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;

const score_min: f32 = -std.math.floatMax(f32);
const oneshot_max_keys: i64 = 1024;
const oneshot_max_qk_pairs: i64 = 256 * 1024;
const oneshot_max_score_elems: i64 = 4 * 1024 * 1024;
const flash_q_block: i64 = 64;

pub const Plan = struct {
    oneshot: bool,
    bq: i64,
    nq: i64,
    q_pad: i64,
    ck: i64,
    nc: i64,
    k_pad: i64,
};

pub fn choosePlan(batch: i64, lq: i64, lk: i64, hq: i64) Plan {
    if (lk <= oneshot_max_keys and
        batch * lq * lk <= oneshot_max_qk_pairs and
        batch * hq * lq * lk <= oneshot_max_score_elems)
    {
        const k_pad = std.mem.alignForward(i64, @max(lk, 16), 16);
        return .{
            .oneshot = true,
            .bq = lq,
            .nq = 1,
            .q_pad = lq,
            .ck = k_pad,
            .nc = 1,
            .k_pad = k_pad,
        };
    }

    const bq: i64 = if (lq <= flash_q_block) lq else flash_q_block;
    const q_pad = std.mem.alignForward(i64, lq, bq);
    const nq = @divExact(q_pad, bq);

    const max_ck: i64 = if (batch * bq <= 32) 1024 else 512;
    const ck: i64 = if (lk <= 256)
        128
    else if (lk <= 512)
        256
    else
        max_ck;
    const k_pad = std.mem.alignForward(i64, lk, ck);
    const nc = @divExact(k_pad, ck);

    return .{
        .oneshot = false,
        .bq = bq,
        .nq = nq,
        .q_pad = q_pad,
        .ck = ck,
        .nc = nc,
        .k_pad = k_pad,
    };
}

/// `causal`: query `i` sees keys `j <= token_index + i`. Otherwise every key, and `token_index` is ignored.
pub fn attention(q: Tensor, k: Tensor, v: Tensor, token_index: Tensor, causal: bool) Tensor {
    stdx.debug.assert(q.shape().hasTags(.{ .q, .h, .hd }) and k.shape().hasTags(.{ .k, .h, .hd }) and v.shape().hasTags(.{ .k, .h, .hd }), "TCL flash attention requires q/h/hd and k/h/hd tags", .{});
    const batched = q.shape().hasTag(.b) != null;
    const rank: usize = if (batched) 4 else 3;
    stdx.debug.assert(q.rank() == rank and k.rank() == rank and v.rank() == rank, "TCL flash attention expects rank-3 or rank-4 tensors with a batch axis", .{});
    stdx.debug.assert(q.dtype() == k.dtype() and q.dtype() == v.dtype(), "TCL flash attention requires matching Q/K/V dtypes", .{});
    stdx.debug.assert(q.dtype() == .bf16 or q.dtype() == .f16 or q.dtype() == .f32, "TCL flash attention supports bf16, f16, and f32", .{});
    stdx.debug.assert(q.dim(.hd) > 0 and q.dim(.hd) <= 512 and q.dim(.hd) == k.dim(.hd) and k.dim(.hd) == v.dim(.hd), "TCL flash attention requires matching head dimensions in [1, 512]", .{});
    stdx.debug.assert(k.dim(.h) > 0 and q.dim(.h) > 0 and @rem(q.dim(.h), k.dim(.h)) == 0 and k.dim(.h) == v.dim(.h), "TCL flash attention requires Hq divisible by Hkv and matching K/V heads", .{});
    stdx.debug.assert(q.dim(.q) > 0 and (!causal or q.dim(.q) <= k.dim(.k)) and k.dim(.k) == v.dim(.k), "TCL flash attention requires 0 < Lq, Lq <= Lk when causal, and matching K/V lengths", .{});
    stdx.debug.assert(token_index.dtype().isInteger(), "TCL flash attention requires integer token positions", .{});
    if (batched) {
        stdx.debug.assert(k.shape().hasTag(.b) != null and v.shape().hasTag(.b) != null and q.dim(.b) == k.dim(.b) and q.dim(.b) == v.dim(.b), "TCL flash attention requires matching batch dimensions", .{});
        stdx.debug.assert(token_index.rank() == 0 or (token_index.rank() == 1 and token_index.shape().hasTag(.b) != null and token_index.dim(.b) == q.dim(.b)), "TCL flash attention requires a scalar position or one position per batch element", .{});
    } else {
        stdx.debug.assert(token_index.rank() == 0, "Unbatched TCL flash attention requires a scalar token position", .{});
    }

    const batch: i64 = if (batched) q.dim(.b) else 1;
    const lq = q.dim(.q);
    const lk = k.dim(.k);
    const hq = q.dim(.h);
    const hkv = k.dim(.h);
    const g = @divExact(hq, hkv);
    const hd = q.dim(.hd);
    const d_pad = std.mem.alignForward(i64, @max(hd, 16), 16);
    const plan = choosePlan(batch, lq, lk, hq);

    var q_in = (if (batched)
        q.transpose(.{ .b, .q, .h, .hd })
    else
        q.transpose(.{ .q, .h, .hd }).insertAxes(0, .{.b}))
        .splitAxis(.h, .{ .hkv = hkv, .g = g })
        .convert(.bf16);
    var k_in = (if (batched)
        k.transpose(.{ .b, .k, .h, .hd })
    else
        k.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b}))
        .rename(.{ .h = .hkv })
        .convert(.bf16);
    var v_in = (if (batched)
        v.transpose(.{ .b, .k, .h, .hd })
    else
        v.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b}))
        .rename(.{ .h = .hkv })
        .convert(.bf16);

    const extra_q = plan.q_pad - lq;
    const extra_k = plan.k_pad - lk;
    const extra_d = d_pad - hd;
    if (extra_q > 0 or extra_d > 0) {
        q_in = q_in.pad(0, .{
            .q = Tensor.Pad{ .high = extra_q },
            .hd = Tensor.Pad{ .high = extra_d },
        });
    }
    if (extra_k > 0 or extra_d > 0) {
        k_in = k_in.pad(0, .{
            .k = Tensor.Pad{ .high = extra_k },
            .hd = Tensor.Pad{ .high = extra_d },
        });
        v_in = v_in.pad(0, .{
            .k = Tensor.Pad{ .high = extra_k },
            .hd = Tensor.Pad{ .high = extra_d },
        });
    }

    const positions = token_index.convert(.i32).broad(zml.Shape.init(.{ .b = batch }, .i32));
    const scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(hd))));

    var out = if (plan.oneshot) blk: {
        const cfg: OneShotCfg = .{
            .b = batch,
            .q = lq,
            .k = plan.k_pad,
            .raw_k = lk,
            .hkv = hkv,
            .g = g,
            .d = d_pad,
            .scale = scale,
            .causal = causal,
        };
        break :blk OneShot.call(.{
            .q = q_in,
            .k = k_in,
            .v = v_in,
            .positions = positions,
        }, .{ .out = q_in.shape() }, .{ .cfg = cfg }).out;
    } else blk: {
        const cfg: FlashCfg = .{
            .b = batch,
            .q = plan.q_pad,
            .raw_q = lq,
            .bq = plan.bq,
            .nq = plan.nq,
            .k = plan.k_pad,
            .raw_k = lk,
            .ck = plan.ck,
            .nc = plan.nc,
            .hkv = hkv,
            .g = g,
            .d = d_pad,
            .scale = scale,
            .causal = causal,
        };
        break :blk Flash.call(.{
            .q = q_in,
            .k = k_in,
            .v = v_in,
            .positions = positions,
        }, .{ .out = q_in.shape() }, .{ .cfg = cfg }).out;
    };

    if (extra_q > 0) out = out.slice(.q, .{ .end = lq });
    if (extra_d > 0) out = out.slice(.hd, .{ .end = hd });
    out = out.merge(.{ .h = .{ .hkv, .g } }).convert(q.dtype());
    if (!batched) out = out.squeeze(.b);
    return out.transpose(q.shape());
}

const OneShotCfg = struct {
    b: i64,
    q: i64,
    k: i64,
    raw_k: i64,
    hkv: i64,
    g: i64,
    d: i64,
    scale: f32,
    causal: bool,
};

const FlashCfg = struct {
    b: i64,
    q: i64,
    raw_q: i64,
    bq: i64,
    nq: i64,
    k: i64,
    raw_k: i64,
    ck: i64,
    nc: i64,
    hkv: i64,
    g: i64,
    d: i64,
    scale: f32,
    causal: bool,
};

fn configureDense(b: *tcl.Builder, is_decode: bool, q_elems: i64, head_elems: i64) void {
    const shapes: i64 = if (head_elems >= 1024) 16 else 8;
    if (is_decode and q_elems >= 256) b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
        .dma_preference = 0.5,
        .control_tu_clock_stall_cycles = 0,
    }) else b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tactic_hint = .{ .DefaultWithMaxNumUniqueShapes = shapes },
        .dma_preference = 0.5,
        .control_tu_clock_stall_cycles = 0,
    });
}

fn expDifference(b: *tcl.Builder, x: builder.Tensor, maximum: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    const m = op.fetch(maximum, .{});
    return op.commit(op.fetch(x, .{}).subf(m).exp(), .{});
}

fn maskedExp(b: *tcl.Builder, masked: builder.Tensor, maximum: builder.Tensor, mask: ?builder.Tensor) tcl.FinishError!builder.Tensor {
    const m = mask orelse {
        const op = b.tensorOperation(.{});
        const s = op.fetch(masked, .{});
        const max_v = op.fetch(maximum, .{});
        return op.commit(s.subf(max_v).exp(), .{});
    };
    var op = b.tensorOperation(.{});
    const mask_f = try op.commit(op.fetch(m, .{}).toFloat(), .{});
    op = b.tensorOperation(.{});
    const s = op.fetch(masked, .{});
    const max_v = op.fetch(maximum, .{});
    const mf = op.fetch(mask_f, .{});
    return op.commit(s.subf(max_v).exp().mulf(mf), .{});
}

fn safeDenominator(b: *tcl.Builder, sum: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{});
    const sv = op.fetch(sum, .{});
    return op.commit(op.where(sv, .gt, 0.0, sv, 1.0), .{});
}

fn denseMask(
    b: *tcl.Builder,
    causal: bool,
    k_pad: i64,
    raw_k: i64,
    q_pos: ?builder.Tensor,
    k_pos: builder.Tensor,
    B: tcl.Axis,
    Q: tcl.Axis,
    K: tcl.Axis,
) tcl.FinishError!?builder.Tensor {
    const has_k_pad = k_pad > raw_k;
    if (!causal) {
        if (!has_k_pad) return null;
        const op = b.tensorOperation(.{ .tactic = .elementwise });
        return try op.commit(op.fetch(k_pos, .{}).muli(-1).addi(@as(i32, @intCast(raw_k))).binary(.maxi, 0).binary(.mini, 1), .{});
    }

    const axes: []const tcl.Axis = &.{ B, Q, K };
    var op = b.tensorOperation(.{});
    const k_b = try op.commit(op.fetch(k_pos, .{ .broadcast_to = axes }), .{});
    op = b.tensorOperation(.{});
    const q_b = try op.commit(op.fetch(q_pos.?, .{ .broadcast_to = axes }), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    var mask = try op.commit(op.fetch(q_b, .{}).subi(op.fetch(k_b, .{})).addi(1).binary(.maxi, 0).binary(.mini, 1), .{});
    if (has_k_pad) {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        mask = try op.commit(op.fetch(k_b, .{}).muli(-1).addi(@as(i32, @intCast(raw_k))).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    }
    return mask;
}

pub const OneShot = tcl.Kernel(OneShotCfg, .{
    .name = "dense_flash_attention_oneshot",
    .inputs = &.{ "q", "k", "v", "positions" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: OneShotCfg) tcl.FinishError!void {
            b.fuse();
            configureDense(b, cfg.q == 1, cfg.b * cfg.hkv * cfg.g * cfg.d, cfg.hkv * cfg.g * cfg.d);
            const B = b.axis("B", cfg.b);
            const Q = b.axis("Q", cfg.q);
            const K = b.axis("K", cfg.k);
            const Hkv = b.axis("Hkv", cfg.hkv);
            const G = b.axis("G", cfg.g);
            const D = b.axis("D", cfg.d);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ B, Q, Hkv, G, D } },
                .k = .{ .dtype = .bf16, .axes = &.{ B, K, Hkv, D } },
                .v = .{ .dtype = .bf16, .axes = &.{ B, K, Hkv, D } },
                .positions = .{ .dtype = .i32, .axes = &.{B} },
            });

            const q_pos: ?builder.Tensor = if (cfg.causal) blk: {
                if (cfg.q == 1) break :blk try b.reshape(t.positions, &.{ B, Q }, .{});
                const q_idx = try b.arange(cfg.q, .i32, &.{Q}, .{});
                const op_qp = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                break :blk try op_qp.commit(op_qp.fetch(t.positions, .{}).addi(op_qp.fetch(q_idx, .{})), .{ .axes = &.{ B, Q } });
            } else null;
            const k_pos = try b.arange(cfg.k, .i32, &.{K}, .{});
            const mask = try denseMask(b, cfg.causal, cfg.k, cfg.raw_k, q_pos, k_pos, B, Q, K);

            var op = b.tensorOperation(.{});
            var scores_val = op.contract(t.q, t.k, &.{ Hkv, G, B, Q, K });
            if (cfg.scale != 1.0) scores_val = scores_val.mulf(cfg.scale);
            const scores = try op.commit(scores_val, .{});

            const masked: builder.Tensor = if (mask) |m| blk: {
                op = b.tensorOperation(.{});
                const sv = op.fetch(scores, .{});
                break :blk try op.commit(op.where(op.fetch(m, .{}), .ne, 0, sv, score_min), .{});
            } else scores;

            op = b.tensorOperation(.{});
            const maximum = try op.commit(op.fetch(masked, .{}).reduce(&.{K}, .maxf), .{});
            const e = try maskedExp(b, masked, maximum, mask);
            op = b.tensorOperation(.{});
            const sum = try op.commit(op.fetch(e, .{}).reduce(&.{K}, .addf), .{});
            const denominator = try safeDenominator(b, sum);
            op = b.tensorOperation(.{});
            const p = try op.commit(op.fetch(e, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
            op = b.tensorOperation(.{});
            const out = try op.commit(op.contract(t.v, p, &.{ B, Q, Hkv, G, D }), .{ .dtype = .bf16 });
            b.ret(&.{out});
        }
    }.run,
});

fn flashKvLoop(
    b: *tcl.Builder,
    cfg: FlashCfg,
    q_tile: builder.Tensor,
    q_pos: ?builder.Tensor,
    k_chunks: builder.Tensor,
    v_chunks: builder.Tensor,
    trips_dyn: ?builder.Tensor,
    B: tcl.Axis,
    Bq: tcl.Axis,
    NC: tcl.Axis,
    Ck: tcl.Axis,
    Hkv: tcl.Axis,
    G: tcl.Axis,
    D: tcl.Axis,
) tcl.FinishError!builder.Tensor {
    const stats: []const tcl.Axis = &.{ Hkv, G, B, Bq };
    const out_axes: []const tcl.Axis = &.{ B, Bq, Hkv, G, D };
    const inits = .{
        try b.full(0, .f32, stats),
        try b.full(0, .f32, out_axes),
        try b.full(score_min, .f32, stats),
    };
    const results: [3]builder.Tensor = if (trips_dyn) |limit| blk: {
        var kloop = b.openFor(limit, inits);
        try flashKvBody(b, cfg, &kloop, q_tile, q_pos, k_chunks, v_chunks, B, Bq, Ck, Hkv, G, D);
        break :blk kloop.results;
    } else blk: {
        var kloop = b.openFor(NC, inits);
        try flashKvBody(b, cfg, &kloop, q_tile, q_pos, k_chunks, v_chunks, B, Bq, Ck, Hkv, G, D);
        break :blk kloop.results;
    };

    const denominator = try safeDenominator(b, results[0]);
    const op = b.tensorOperation(.{});
    return op.commit(op.fetch(results[1], .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
}

fn flashKvBody(
    b: *tcl.Builder,
    cfg: FlashCfg,
    kloop: anytype,
    q_tile: builder.Tensor,
    q_pos: ?builder.Tensor,
    k_chunks: builder.Tensor,
    v_chunks: builder.Tensor,
    B: tcl.Axis,
    Bq: tcl.Axis,
    Ck: tcl.Axis,
    Hkv: tcl.Axis,
    G: tcl.Axis,
    D: tcl.Axis,
) tcl.FinishError!void {
    const sum_acc, const qkv_acc, const max_acc = kloop.carried;
    const out_axes: []const tcl.Axis = &.{ B, Bq, Hkv, G, D };
    const k_chunk = try b.indexRead(k_chunks, kloop.iv);
    const v_chunk = try b.indexRead(v_chunks, kloop.iv);

    const k_pos: ?builder.Tensor = if (cfg.causal or cfg.k > cfg.raw_k) blk: {
        const k_off = try b.symExpr(.mul, kloop.iv, cfg.ck);
        const local_k = try b.arange(cfg.ck, .i32, &.{Ck}, .{});
        const op_kp = b.tensorOperation(.{});
        break :blk try op_kp.commit(op_kp.fetch(local_k, .{}).addi(op_kp.fetch(k_off, .{})), .{});
    } else null;

    const mask: ?builder.Tensor = if (k_pos) |kp|
        try denseMask(b, cfg.causal, cfg.k, cfg.raw_k, q_pos, kp, B, Bq, Ck)
    else
        null;

    var op = b.tensorOperation(.{});
    var scores_val = op.contract(q_tile, k_chunk, &.{ Hkv, G, B, Bq, Ck });
    if (cfg.scale != 1.0) scores_val = scores_val.mulf(cfg.scale);
    const scores = try op.commit(scores_val, .{});

    const masked: builder.Tensor = if (mask) |m| blk: {
        op = b.tensorOperation(.{});
        const sv = op.fetch(scores, .{});
        break :blk try op.commit(op.where(op.fetch(m, .{}), .ne, 0, sv, score_min), .{});
    } else scores;

    op = b.tensorOperation(.{});
    const max_cur = try op.commit(op.fetch(masked, .{}).reduce(&.{Ck}, .maxf), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const max_new = try op.commit(op.fetch(max_cur, .{}).maxf(op.fetch(max_acc, .{})), .{});
    const rescale = try expDifference(b, max_acc, max_new);
    const e = try maskedExp(b, masked, max_new, mask);
    op = b.tensorOperation(.{});
    const sum_cur = try op.commit(op.fetch(e, .{}).reduce(&.{Ck}, .addf), .{});
    op = b.tensorOperation(.{});
    const sum_new = try op.commit(op.fetch(sum_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(sum_cur, .{})), .{});
    op = b.tensorOperation(.{});
    const p = try op.commit(op.fetch(e, .{}).mulf(1.0), .{ .dtype = .bf16 });
    op = b.tensorOperation(.{});
    const qkv_cur = try op.commit(op.contract(v_chunk, p, out_axes), .{});
    op = b.tensorOperation(.{});
    const qkv_new = try op.commit(op.fetch(qkv_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(qkv_cur, .{})), .{});
    try kloop.yield(.{ sum_new, qkv_new, max_new });
}

pub const Flash = tcl.Kernel(FlashCfg, .{
    .name = "dense_flash_attention",
    .inputs = &.{ "q", "k", "v", "positions" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: FlashCfg) tcl.FinishError!void {
            configureDense(b, cfg.q == 1, cfg.b * cfg.hkv * cfg.g * cfg.d, cfg.hkv * cfg.g * cfg.d);
            const B = b.axis("B", cfg.b);
            const Q = b.axis("Q", cfg.q);
            const Bq = if (cfg.nq == 1) Q else b.axis("Bq", cfg.bq);
            const K = b.axis("K", cfg.k);
            const NC = b.axis("NC", cfg.nc);
            const Ck = b.axis("Ck", cfg.ck);
            const Hkv = b.axis("Hkv", cfg.hkv);
            const G = b.axis("G", cfg.g);
            const D = b.axis("D", cfg.d);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ B, Q, Hkv, G, D } },
                .k = .{ .dtype = .bf16, .axes = &.{ B, K, Hkv, D } },
                .v = .{ .dtype = .bf16, .axes = &.{ B, K, Hkv, D } },
                .positions = .{ .dtype = .i32, .axes = &.{B} },
            });

            const k_chunks: builder.Tensor = if (cfg.b == 1)
                try b.reshape(t.k, &.{ NC, B, Ck, Hkv, D }, .{})
            else blk: {
                const k_by_b = try b.reshape(t.k, &.{ B, NC, Ck, Hkv, D }, .{});
                const op_k = b.tensorOperation(.{});
                break :blk try op_k.commit(op_k.fetch(k_by_b, .{}), .{ .axes = &.{ NC, B, Ck, Hkv, D } });
            };
            const v_chunks: builder.Tensor = if (cfg.b == 1)
                try b.reshape(t.v, &.{ NC, B, Ck, Hkv, D }, .{})
            else blk: {
                const v_by_b = try b.reshape(t.v, &.{ B, NC, Ck, Hkv, D }, .{});
                const op_v = b.tensorOperation(.{});
                break :blk try op_v.commit(op_v.fetch(v_by_b, .{}), .{ .axes = &.{ NC, B, Ck, Hkv, D } });
            };

            const trips_dyn: ?builder.Tensor = if (cfg.causal) blk: {
                const op_lim = b.tensorOperation(.{ .tactic = .elementwise });
                const last_pos = try op_lim.commit(
                    op_lim.fetch(t.positions, .{})
                        .addi(@as(i32, @intCast(cfg.raw_q)))
                        .binary(.mini, @as(i32, @intCast(cfg.raw_k)))
                        .binary(.maxi, 1),
                    .{},
                );
                const max_keys = try b.reduceMaxI32(last_pos);
                break :blk try b.symExpr(.div, try b.symExpr(.add, max_keys, cfg.ck - 1), cfg.ck);
            } else null;

            if (cfg.nq == 1) {
                const q_pos: ?builder.Tensor = if (cfg.causal) blk: {
                    if (cfg.bq == 1) break :blk try b.reshape(t.positions, &.{ B, Bq }, .{});
                    const q_idx = try b.arange(cfg.bq, .i32, &.{Bq}, .{});
                    const op_qp = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                    break :blk try op_qp.commit(op_qp.fetch(t.positions, .{}).addi(op_qp.fetch(q_idx, .{})), .{ .axes = &.{ B, Bq } });
                } else null;
                const out = try flashKvLoop(b, cfg, t.q, q_pos, k_chunks, v_chunks, trips_dyn, B, Bq, NC, Ck, Hkv, G, D);
                return b.ret(&.{out});
            }

            const NQ = b.axis("NQ", cfg.nq);
            const q_tiles: builder.Tensor = if (cfg.b == 1)
                try b.reshape(t.q, &.{ NQ, B, Bq, Hkv, G, D }, .{})
            else blk: {
                const q_by_b = try b.reshape(t.q, &.{ B, NQ, Bq, Hkv, G, D }, .{});
                const op_q = b.tensorOperation(.{});
                break :blk try op_q.commit(op_q.fetch(q_by_b, .{}), .{ .axes = &.{ NQ, B, Bq, Hkv, G, D } });
            };

            var qloop = b.openFor(NQ, .{try b.full(0, .bf16, &.{ NQ, B, Bq, Hkv, G, D })});
            {
                const q_tile = try b.indexRead(q_tiles, qloop.iv);
                const q_pos: ?builder.Tensor = if (cfg.causal) blk: {
                    const q_off = try b.symExpr(.mul, qloop.iv, cfg.bq);
                    const local_q = try b.arange(cfg.bq, .i32, &.{Bq}, .{});
                    const op_qa = b.tensorOperation(.{});
                    const q_abs = try op_qa.commit(op_qa.fetch(local_q, .{}).addi(op_qa.fetch(q_off, .{})), .{});
                    const op_qp = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                    break :blk try op_qp.commit(op_qp.fetch(t.positions, .{}).addi(op_qp.fetch(q_abs, .{})), .{ .axes = &.{ B, Bq } });
                } else null;
                const out_tile = try flashKvLoop(b, cfg, q_tile, q_pos, k_chunks, v_chunks, trips_dyn, B, Bq, NC, Ck, Hkv, G, D);
                try qloop.yield(.{try b.indexWrite(qloop.carried[0], qloop.iv, out_tile)});
            }

            if (cfg.b == 1) {
                return b.ret(&.{try b.reshape(qloop.results[0], &.{ B, Q, Hkv, G, D }, .{})});
            }
            const op_out = b.tensorOperation(.{});
            const out_by_b = try op_out.commit(op_out.fetch(qloop.results[0], .{}), .{ .axes = &.{ B, NQ, Bq, Hkv, G, D } });
            b.ret(&.{try b.reshape(out_by_b, &.{ B, Q, Hkv, G, D }, .{})});
        }
    }.run,
});

test "flash attention tcl plan selection and IR emission" {
    // Decode small KV -> OneShot (fusible)
    const p1 = choosePlan(1, 1, 64, 64);
    try std.testing.expect(p1.oneshot);
    try std.testing.expectEqual(@as(i64, 64), p1.k_pad);

    // Long decode KV (k=4096) -> Flash single-loop chunked KV
    const p2 = choosePlan(1, 1, 4096, 32);
    try std.testing.expect(!p2.oneshot);
    try std.testing.expectEqual(@as(i64, 1), p2.nq);
    try std.testing.expectEqual(@as(i64, 1024), p2.ck);
    try std.testing.expectEqual(@as(i64, 4), p2.nc);

    // Batched prefill (b=2, q=200, k=1000) -> 2D-tiled Flash
    const p3 = choosePlan(2, 200, 1000, 4);
    try std.testing.expect(!p3.oneshot);
    try std.testing.expectEqual(@as(i64, 64), p3.bq);
    try std.testing.expectEqual(@as(i64, 4), p3.nq);
    try std.testing.expectEqual(@as(i64, 512), p3.ck);
    try std.testing.expectEqual(@as(i64, 2), p3.nc);

    // Non-multiple OneShot (q=300, k=300) pads K to 304
    const p4 = choosePlan(1, 300, 300, 8);
    try std.testing.expect(p4.oneshot);
    try std.testing.expectEqual(@as(i64, 304), p4.k_pad);

    // Verify MLIR emission for OneShot (causal + non-causal) and Flash (1D + 2D tiled).
    const ir_oneshot = try OneShot.emit(std.testing.allocator, .{
        .b = 1,
        .q = 1,
        .k = 64,
        .raw_k = 64,
        .hkv = 8,
        .g = 8,
        .d = 64,
        .scale = 0.125,
        .causal = true,
    });
    defer std.testing.allocator.free(ir_oneshot);
    try std.testing.expect(std.mem.indexOf(u8, ir_oneshot, "tcl.fusible") != null);

    const ir_flash_1d = try Flash.emit(std.testing.allocator, .{
        .b = 1,
        .q = 1,
        .raw_q = 1,
        .bq = 1,
        .nq = 1,
        .k = 4096,
        .raw_k = 4096,
        .ck = 1024,
        .nc = 4,
        .hkv = 8,
        .g = 4,
        .d = 128,
        .scale = 0.08838835,
        .causal = true,
    });
    defer std.testing.allocator.free(ir_flash_1d);
    try std.testing.expect(std.mem.indexOf(u8, ir_flash_1d, "tcl.graph.for") != null);

    const ir_flash_2d = try Flash.emit(std.testing.allocator, .{
        .b = 2,
        .q = 256,
        .raw_q = 200,
        .bq = 64,
        .nq = 4,
        .k = 1024,
        .raw_k = 1000,
        .ck = 512,
        .nc = 2,
        .hkv = 4,
        .g = 1,
        .d = 64,
        .scale = 0.125,
        .causal = false,
    });
    defer std.testing.allocator.free(ir_flash_2d);
    try std.testing.expect(std.mem.indexOf(u8, ir_flash_2d, "tcl.graph.for") != null);
}

const std = @import("std");

const nn = @import("zml/nn");
const zml = @import("zml/core");

const common = @import("common.zig");
const decode = @import("decode.zig");
const prefill = @import("prefill.zig");

test {
    _ = common;
    _ = decode;
    _ = prefill;
}

const xe = zml.kernel.xegpu;

pub fn isAvailable(platform: *const zml.Platform) bool {
    return platform.target == .oneapi;
}

fn supportedHeadDim(head_dim: i64) bool {
    return switch (head_dim) {
        32, 64, 96, 128, 160, 192, 256, 384, 512 => true,
        else => false,
    };
}

const DecodePlan = struct {
    splits: i64,
    sg_k: i64,
    bn: i64,
    m_rows: i64,
};

fn planDecode(batch: i64, key_length: i64, query_heads: i64, kv_heads: i64, head_dim: i64, core_count: i64) DecodePlan {
    const group = @divExact(query_heads, kv_heads);
    const m_rows: i64 = if (group <= 4) 4 else 8;
    const g_tiles = @divTrunc(group + m_rows - 1, m_rows);
    const base_wgs = batch * kv_heads * g_tiles;

    // Normalize core_count: oneAPI PJRT reports Xe-core count (32 on Arc Pro B70) or XVE count (256).
    // Each Xe2-core has 8 XVEs; targeting 16 active subgroups per Xe2-core saturates HBM bandwidth.
    const xe_cores: i64 = if (core_count >= 128) @divTrunc(core_count, 8) else @max(1, core_count);
    const target_sgs: i64 = xe_cores * 16;
    const bn: i64 = if (head_dim >= 256) 16 else 32;

    if (key_length <= 256) {
        const sg_k: i64 = if (key_length >= 128) 2 else 1;
        return .{ .splits = 1, .sg_k = sg_k, .bn = bn, .m_rows = m_rows };
    }

    // Large batch/head grid: 1 SG/WG fused avoids SLM and barrier overhead.
    if (base_wgs >= xe_cores * 4) {
        return .{ .splits = 1, .sg_k = 1, .bn = bn, .m_rows = m_rows };
    }
    if (base_wgs >= xe_cores) {
        const sg_k: i64 = if (head_dim <= 128 and key_length <= 2048 and m_rows <= 4) 8 else 4;
        return .{ .splits = 1, .sg_k = sg_k, .bn = bn, .m_rows = m_rows };
    }

    // Small batch: combine WG-internal sg_k with grid-level Split-K.
    const sg_k: i64 = if (key_length >= 1024) 2 else 1;
    const min_keys_per_split: i64 = sg_k * bn * 2;
    const want_splits = @divTrunc(target_sgs + base_wgs * sg_k - 1, base_wgs * sg_k);
    const max_splits = @max(1, @divTrunc(key_length, min_keys_per_split));
    const splits = @min(32, @min(want_splits, max_splits));
    if (splits <= 1) {
        return .{ .splits = 1, .sg_k = if (key_length >= 512) 4 else sg_k, .bn = bn, .m_rows = m_rows };
    }
    return .{ .splits = splits, .sg_k = sg_k, .bn = bn, .m_rows = m_rows };
}

/// `causal`: query j sees the keys up to token_index + j. Otherwise every key, and token_index is ignored.
pub fn attention(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, token_index: zml.Tensor, causal: bool) zml.Tensor {
    const dtype = q.dtype();
    const head_dim = q.dim(.hd);

    if (!((dtype == .bf16 or dtype == .f16) and k.dtype() == dtype and v.dtype() == dtype and supportedHeadDim(head_dim))) {
        const seq_len = k.dim(.k);
        const mask: ?zml.Tensor = if (causal)
            nn.causalAttnMask(.{ .q = seq_len, .k = seq_len }, dtype, null)
                .gatherSlices(zml.Shape.init(.{ .q = q.dim(.q) }, dtype), token_index.appendAxes(.{.coord}), .{})
        else
            null;
        return nn.sdpa(q, k, v, .{ .attn_mask = mask });
    }

    const batched = q.shape().hasTag(.b) != null;
    const qb = if (batched) q.transpose(.{ .b, .q, .h, .hd }) else q.transpose(.{ .q, .h, .hd }).insertAxes(0, .{.b});
    const kb = if (batched) k.transpose(.{ .b, .k, .h, .hd }) else k.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b});
    const vb = if (batched) v.transpose(.{ .b, .k, .h, .hd }) else v.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b});

    const q_len = qb.dim(.q);
    // Avoid launching a separate GPU convert/broadcast kernel when token_index is already i32/u32!
    // (XeGPU lowers both .i32 and .u32 memrefs to 32-bit `i32` with identical bit representation.)
    const pos_is_scalar = token_index.rank() == 0;
    const positions = if (token_index.dtype() == .i32 or token_index.dtype() == .u32)
        token_index
    else
        token_index.convert(.i32);
    const xe_dt = xe.from(dtype);

    const out = if (q_len == 1 and head_dim <= 256)
        callDecode(qb, kb, vb, positions, pos_is_scalar, xe_dt, causal)
    else if (head_dim >= 256)
        callPrefillSplitD(qb, kb, vb, positions, pos_is_scalar, xe_dt, causal)
    else
        callPrefill(qb, kb, vb, positions, pos_is_scalar, xe_dt, causal);

    return (if (batched) out else out.squeeze(.b)).transpose(q.shape());
}

fn pickSgG(group: i64, max_sg_g: i64) i64 {
    var sg_g: i64 = @min(group, max_sg_g);
    while (sg_g > 1 and @rem(group, sg_g) != 0) : (sg_g -= 1) {}
    return sg_g;
}

fn callPrefill(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, positions: zml.Tensor, pos_is_scalar: bool, dtype: xe.DType, causal: bool) zml.Tensor {
    const batch = q.dim(.b);
    const q_len = q.dim(.q);
    const k_len = k.dim(.k);
    const q_heads = q.dim(.h);
    const kv_heads = k.dim(.h);
    const head_dim = q.dim(.hd);
    const group = @divExact(q_heads, kv_heads);

    // Use bn=64 for head_dim <= 64 (fits in 128 GRFs) and bn=32 for wider heads to avoid register spills.
    const bm_sg: i64 = 8;
    const bn: i64 = if (head_dim <= 64 and k_len >= 64) 64 else 32;
    const target_sgs: i64 = 16;
    const sg_g = pickSgG(group, @min(4, target_sgs));
    const max_sg_m: i64 = @max(1, @divTrunc(target_sgs, sg_g));
    const q_sg_tiles = @divTrunc(q_len + bm_sg - 1, bm_sg);
    const sg_m: i64 = @max(1, @min(max_sg_m, q_sg_tiles));
    const bm_wg = sg_m * bm_sg;
    const q_blocks = @divTrunc(q_len + bm_wg - 1, bm_wg);
    const g_groups = @divExact(group, sg_g);

    const cfg: prefill.PrefillConfig = .{
        .batch = batch,
        .query_length = q_len,
        .key_length = k_len,
        .query_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .dtype = dtype,
        .causal = causal,
        .pos_is_scalar = pos_is_scalar,
        .bm_sg = bm_sg,
        .sg_m = sg_m,
        .sg_g = sg_g,
        .bn = bn,
        .pin_q = true,
        .prefetch = true,
    };

    return prefill.Prefill.call(
        .{ .q = q, .k = k, .v = v, .positions = positions },
        .{ .out = q.shape() },
        .{
            .cfg = cfg,
            .grid = .{ @intCast(q_blocks), @intCast(kv_heads * g_groups), @intCast(batch) },
            .block = .{ @intCast(sg_m * sg_g * 16), 1, 1 },
        },
    ).out;
}

fn callPrefillSplitD(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, positions: zml.Tensor, pos_is_scalar: bool, dtype: xe.DType, causal: bool) zml.Tensor {
    const batch = q.dim(.b);
    const q_len = q.dim(.q);
    const k_len = k.dim(.k);
    const q_heads = q.dim(.h);
    const kv_heads = k.dim(.h);
    const head_dim = q.dim(.hd);
    const group = @divExact(q_heads, kv_heads);

    const sg_d: i64 = if (head_dim == 256) 2 else 4;
    const max_mg: i64 = if (sg_d == 2) 16 else 4;
    var sg_g = pickSgG(group, @min(4, max_mg));
    if (sg_g == 3) sg_g = 1;
    const max_sg_m = @divTrunc(max_mg, sg_g);
    const q_tiles = @divTrunc(q_len + 7, 8);
    var sg_m: i64 = 1;
    while (sg_m * 2 <= max_sg_m and sg_m * 2 <= q_tiles) : (sg_m *= 2) {}
    const mg_groups = sg_m * sg_g;
    std.debug.assert(mg_groups == 1 or mg_groups == 2 or mg_groups == 4 or mg_groups == 8 or mg_groups == 16);

    const bn: i64 = if (k_len >= 64) 64 else 32;
    const bm_wg = sg_m * 8;
    const q_blocks = @divTrunc(q_len + bm_wg - 1, bm_wg);
    const g_groups = @divExact(group, sg_g);

    const cfg: prefill.PrefillSplitDConfig = .{
        .batch = batch,
        .query_length = q_len,
        .key_length = k_len,
        .query_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .dtype = dtype,
        .causal = causal,
        .pos_is_scalar = pos_is_scalar,
        .sg_d = sg_d,
        .sg_m = sg_m,
        .sg_g = sg_g,
        .bn = bn,
        .pin_q = false,
        .prefetch = true,
    };

    return prefill.PrefillSplitD.call(
        .{ .q = q, .k = k, .v = v, .positions = positions },
        .{ .out = q.shape() },
        .{
            .cfg = cfg,
            .grid = .{ @intCast(q_blocks), @intCast(kv_heads * g_groups), @intCast(batch) },
            .block = .{ @intCast(mg_groups * sg_d * 16), 1, 1 },
        },
    ).out;
}

fn callDecode(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, positions: zml.Tensor, pos_is_scalar: bool, dtype: xe.DType, causal: bool) zml.Tensor {
    const batch = q.dim(.b);
    const k_len = k.dim(.k);
    const q_heads = q.dim(.h);
    const kv_heads = k.dim(.h);
    const head_dim = q.dim(.hd);

    const core_count: i64 = @intCast(zml.Compiler.current().platform.coreCountPerDevice() orelse 32);
    const plan = planDecode(batch, k_len, q_heads, kv_heads, head_dim, core_count);
    const group = @divExact(q_heads, kv_heads);
    const g_tiles = @divTrunc(group + plan.m_rows - 1, plan.m_rows);

    const cfg: decode.DecodeConfig = .{
        .batch = batch,
        .key_length = k_len,
        .query_heads = q_heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .dtype = dtype,
        .causal = causal,
        .pos_is_scalar = pos_is_scalar,
        .splits = plan.splits,
        .sg_k = plan.sg_k,
        .bn = plan.bn,
        .m_rows = plan.m_rows,
    };

    if (plan.splits == 1) {
        return decode.DecodeFused.call(
            .{ .q = q, .k = k, .v = v, .positions = positions },
            .{ .out = q.shape() },
            .{
                .cfg = cfg,
                .grid = .{ @intCast(kv_heads * g_tiles), @intCast(batch), 1 },
                .block = .{ @intCast(plan.sg_k * 16), 1, 1 },
            },
        ).out;
    }

    const partials = decode.DecodeSplit.call(
        .{ .q = q, .k = k, .v = v, .positions = positions },
        .{
            .partials_o = zml.Shape.init(.{ batch, q_heads, plan.splits, head_dim }, .f32),
            .partials_m = zml.Shape.init(.{ batch, q_heads, plan.splits }, .f32),
            .partials_l = zml.Shape.init(.{ batch, q_heads, plan.splits }, .f32),
        },
        .{
            .cfg = cfg,
            .grid = .{ @intCast(kv_heads * g_tiles), @intCast(batch), @intCast(plan.splits) },
            .block = .{ @intCast(plan.sg_k * 16), 1, 1 },
        },
    );

    return decode.DecodeMerge.call(
        .{
            .partials_o = partials.partials_o,
            .partials_m = partials.partials_m,
            .partials_l = partials.partials_l,
        },
        .{ .out = q.shape() },
        .{
            .cfg = .{
                .batch = batch,
                .query_heads = q_heads,
                .head_dim = head_dim,
                .splits = plan.splits,
                .dtype = dtype,
            },
            .grid = .{ @intCast(q_heads), @intCast(batch), 1 },
            .block = .{ @intCast(head_dim), 1, 1 },
        },
    ).out;
}

test "planDecode scales splits with batch and key length" {
    const p1 = planDecode(1, 4096, 32, 8, 128, 32);
    try std.testing.expect(p1.splits == 32 and p1.sg_k == 2 and p1.m_rows == 4);

    const p1_xve = planDecode(1, 4096, 32, 8, 128, 256);
    try std.testing.expectEqual(p1, p1_xve);

    const p_short = planDecode(1, 64, 32, 8, 128, 32);
    try std.testing.expectEqual(@as(i64, 1), p_short.splits);

    const p_big_batch = planDecode(16, 4096, 32, 8, 128, 32);
    try std.testing.expectEqual(@as(i64, 1), p_big_batch.splits);
}

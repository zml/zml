//! The attention body of fa_tiled and paged_attention_tiled over 8x8
//! simdgroup matrices (Apple M1-M4 Steel), FlashAttention-2 style: a
//! threadgroup takes `bq` queries of one head, a simdgroup 8 of them.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;

const attention = @import("metal.zig");

const Builder = metal.Builder;
const Scalar = metal.Scalar;
const SteelCoord = metal.SteelCoord;
const SteelTile = metal.SteelTile;
const Type = metal.Type;
const Value = metal.Value;

/// A masked score: below any real one yet finite, since fast math assumes
/// no infinities. Halved so subtracting a running maximum cannot overflow.
const masked_score = -std.math.floatMax(f32) / 2.0;
const log2e: f32 = std.math.log2e;
const simd_width = 32;

pub const Tile = struct { bq: i32, tile_kv: i32, threads: i32 };

/// The tiles of a head size, null when unsupported.
pub fn tileConfig(head_size: i64) ?Tile {
    return switch (head_size) {
        32, 64, 96, 128 => .{ .bq = 32, .tile_kv = 32, .threads = 128 },
        256 => .{ .bq = 32, .tile_kv = 24, .threads = 128 },
        512 => .{ .bq = 16, .tile_kv = 8, .threads = 64 },
        else => null,
    };
}

pub fn threadgroupMemory(dtype: Type, head_size: i32) u64 {
    const tile = tileConfig(head_size).?;
    const elem_bytes: i32 = @intCast(dtype.size());
    const ld = head_size + @divExact(16, elem_bytes);
    // Q and O (bq rows) alias K + V (2 * tile_kv rows).
    return @intCast(@max(tile.bq, 2 * tile.tile_kv) * ld * elem_bytes);
}

pub const Threads = struct {
    /// The thread index in the threadgroup.
    tid: Value,
    sg: Value,
    lane: Value,
};

/// One query head over a block of queries, located by the kernel.
pub const Block = struct {
    q: Value,
    out: Value,
    q_stride: Value,
    /// Queries of the block to attend.
    valid_q: Value,
    /// With it, the rows from `valid_q` up to this are written as zeros.
    zero_rows_to: ?Value = null,
    /// Keys of the sequence.
    seq_len: Value,
    /// The position of the sequence's first query.
    context_len: Value,
    /// The block's first query within the sequence.
    q_pos_start: Value,
    scale: Value,
    causal: bool,
    /// Masks keys `sliding_window` or more positions before the query.
    sliding_window: ?Value = null,
    /// `[tokens, heads]` FP32 sink logits.
    sinks: ?Value = null,
    /// `[tokens, heads, bias_extent]` BF16 logit biases by distance from the query.
    rel_bias: ?Value = null,
    bias_extent: i32 = 0,
    /// Where sinks and relative biases are, with either.
    token_heads: ?attention.TokenHeads = null,
};

/// Attends `blk`. K and V rows are at `k` and `v` plus `rows.offset(position)`.
pub fn attend(
    b: *Builder,
    comptime scalar: Scalar,
    comptime HEAD_SIZE: i32,
    th: Threads,
    shared_mem: Value,
    blk: Block,
    k: Value,
    v: Value,
    rows: anytype,
) void {
    const T: Type = .{ .scalar = scalar };
    const tile = comptime tileConfig(HEAD_SIZE).?;
    const BQ: i32 = tile.bq;
    const TILE_KV: i32 = tile.tile_kv;
    const NUM_THREADS: i32 = tile.threads;
    const NUM_SG: i32 = @divExact(NUM_THREADS, simd_width);
    const TD: usize = @intCast(@divExact(HEAD_SIZE, 8));
    const TK: usize = @intCast(@divExact(TILE_KV, 8));
    comptime std.debug.assert(@divExact(BQ, NUM_SG) == 8);
    const unroll: metal.LoopOpts = .{ .unroll = .enable };
    const VEC_IO: i32 = 8;
    const HEAD_VEC: i32 = @divExact(HEAD_SIZE, VEC_IO);
    const valid_q = blk.valid_q;
    const q_stride = blk.q_stride;
    const seq_len = blk.seq_len;

    const LD: i32 = HEAD_SIZE + VEC_IO;
    const LD_VEC: i32 = @divExact(LD, VEC_IO);
    const Q_smem = shared_mem.to(T);
    const K_smem = Q_smem;
    const V_smem = K_smem.add(TILE_KV * LD);

    const scale_log2 = blk.scale.mul(log2e);

    const Q_smem_v = Q_smem.to(.uint4);
    var load_q = b.openFor(th.tid, BQ * HEAD_VEC, NUM_THREADS);
    {
        const i = load_q.iv;
        const r = i.div(HEAD_VEC);
        const dv = i.rem(HEAD_VEC);
        var value = b.openIfElse(r.lt(valid_q), .{.uint4});
        {
            value.yieldThen(.{blk.q.add(r.to(.long).mul(q_stride).add(dv.mul(VEC_IO))).to(.uint4).load(0)});
        }
        {
            value.yieldElse(.{b.constant(.uint4, 0)});
        }
        Q_smem_v.store(r.mul(LD_VEC).add(dv), value.results[0]);
        load_q.close();
    }
    b.threadgroupBarrier(.mem_threadgroup);

    const q_tile = SteelTile(scalar, 1, TD).initUndefined(b);
    q_tile.load(b, Q_smem.add(th.sg.mul(8).mul(LD)), LD, .{});
    b.threadgroupBarrier(.mem_threadgroup);

    const coord = SteelCoord.compute(b, th.lane);

    // This lane's query row, clamped to a valid query.
    const row_head = if (blk.token_heads) |at|
        at.first.add(b.min(th.sg.mul(8).add(coord.row).to(.int), valid_q.sub(1))).to(.long).mul(at.num_heads).add(at.head)
    else
        null;
    const max_score = if (blk.sinks) |sinks| b.local(.float, sinks.load(row_head.?).mul(log2e)) else b.local(.float, masked_score);
    const sum_score = b.local(.float, @as(f32, if (blk.sinks != null) 1.0 else 0.0));

    const o_tile = SteelTile(.float, 1, TD).initZero(b);
    const s_tile = SteelTile(.float, 1, TK).initUndefined(b);

    const min_q_pos = blk.context_len.add(blk.q_pos_start);
    const max_q_pos = blk.context_len.add(blk.q_pos_start).add(valid_q).sub(1);
    const num_kv_tiles = seq_len.add(TILE_KV - 1).div(TILE_KV);
    const kb_start = if (blk.sliding_window) |window|
        b.max(0, min_q_pos.add(1).sub(window)).div(TILE_KV)
    else
        b.constant(.int, 0);
    const kb_end = if (blk.causal)
        b.ternary(max_q_pos.lt(0), 0, b.min(num_kv_tiles, max_q_pos.add(TILE_KV).div(TILE_KV)))
    else
        num_kv_tiles;

    const T2: Type = .vec(scalar, 2);
    const VEC_BYTES: i32 = if (HEAD_SIZE >= 256) 16 else 8;
    const VEC: i32 = @divExact(VEC_BYTES, 2);
    const LoadUnit: Type = if (VEC_BYTES == 16) .uint4 else .uint2;
    comptime std.debug.assert(@rem(LD, VEC) == 0);

    var tiles = b.openFor(kb_start, kb_end, 1);
    {
        const tile_start = tiles.iv.mul(TILE_KV);

        var kv_rows = b.openForOpts(0, @divExact(TILE_KV, NUM_SG), 1, unroll);
        {
            const t = th.sg.mul(@divExact(TILE_KV, NUM_SG)).add(kv_rows.iv).to(.int);
            const kv_pos = tile_start.add(t);
            var present = b.openIfElse(kv_pos.lt(seq_len), .{});
            {
                const off = rows.offset(kv_pos);
                const k_ptr = k.add(off);
                const v_ptr = v.add(off);
                var loop = b.openForOpts(th.lane.mul(VEC).to(.int), HEAD_SIZE, simd_width * VEC, unroll);
                {
                    const d = loop.iv;
                    K_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, k_ptr.add(d).to(LoadUnit).load(0));
                    V_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, v_ptr.add(d).to(LoadUnit).load(0));
                    loop.close();
                }
                present.elseBranch();
            }
            {
                const zero = b.constant(LoadUnit, 0);
                var loop = b.openForOpts(th.lane.mul(VEC).to(.int), HEAD_SIZE, simd_width * VEC, unroll);
                {
                    const d = loop.iv;
                    K_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, zero);
                    V_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, zero);
                    loop.close();
                }
                present.close();
            }
            kv_rows.close();
        }
        b.threadgroupBarrier(.mem_threadgroup);

        s_tile.clear();
        inline for (0..TD) |d| {
            const q_frag = b.matrix(scalar, q_tile.getFrag(0, d));
            inline for (0..TK) |kk| {
                const k_frag = b.simdgroupLoad(K_smem.add(@as(i32, @intCast(kk * 8 * LD + d * 8))), LD, .{ .transpose = true });
                const s_frag = b.matrix(.float, s_tile.getFrag(0, kk));
                s_tile.setFrag(0, kk, b.simdgroupMultiplyAccumulate(q_frag, k_frag, s_frag).threadElements());
            }
        }

        const q_abs_pos = blk.context_len.add(blk.q_pos_start).add(th.sg.mul(8)).add(coord.row).to(.int);
        const row_masked = th.sg.mul(8).add(coord.row).ge(valid_q);
        var tile_no_mask = if (blk.rel_bias != null)
            b.constant(.bool, false)
        else
            tile_start.add(TILE_KV).le(seq_len);
        if (blk.rel_bias == null) {
            if (blk.causal) tile_no_mask = tile_no_mask.bitAnd(tile_start.add(TILE_KV - 1).le(min_q_pos));
            if (blk.sliding_window) |window| tile_no_mask = tile_no_mask.bitAnd(tile_start.ge(max_q_pos.add(1).sub(window)));
        }

        var masking = b.openIfElse(tile_no_mask.bitAnd(row_masked.eq(false)), .{});
        {
            s_tile.scale(b, scale_log2);
            masking.elseBranch();
        }
        {
            inline for (0..TK) |kk| {
                const sv = s_tile.getFrag(0, kk);
                var elems: [2]Value = undefined;
                inline for (0..2) |jj| {
                    var s = sv.at(@as(i32, @intCast(jj))).mul(scale_log2);
                    const kv_pos = tile_start.add(@as(i32, @intCast(kk * 8 + jj))).add(coord.col);
                    if (blk.rel_bias) |bias| s = s.add(attention.relativeBias(b, bias, row_head.?, q_abs_pos.sub(kv_pos), blk.bias_extent).mul(log2e));
                    var masked = row_masked.bitOr(kv_pos.ge(seq_len));
                    if (blk.causal) masked = masked.bitOr(kv_pos.gt(q_abs_pos));
                    if (blk.sliding_window) |window| masked = masked.bitOr(kv_pos.lt(q_abs_pos.add(1).sub(window)));
                    elems[jj] = b.ternary(masked, masked_score, s);
                }
                s_tile.setFrag(0, kk, b.vec(.float2, .{ elems[0], elems[1] }));
            }
            masking.close();
        }

        var local_max = b.constant(.float, masked_score);
        inline for (0..TK) |kk| {
            const sv = s_tile.getFrag(0, kk);
            local_max = b.max(local_max, b.max(sv.x(), sv.y()));
        }
        const row_max = SteelCoord.rowReduceMax(b, local_max);

        const prev_max = max_score.rvalue();
        const grown_max = b.max(prev_max, row_max);
        const grew = grown_max.gt(prev_max);
        const was_empty = if (blk.sinks != null) b.constant(.bool, false) else prev_max.le(masked_score);
        const factor = b.ternary(grew, b.ternary(was_empty, 0.0, b.fast().exp2(prev_max.sub(grown_max))), 1.0);
        const new_max = b.ternary(grew.eq(false).bitAnd(was_empty), 0.0, grown_max);
        max_score.assign(grown_max);

        var local_sum = b.constant(.float, 0.0);
        inline for (0..TK) |kk| {
            const sv = s_tile.getFrag(0, kk);
            const p0 = b.ternary(sv.x().le(masked_score), 0.0, b.fast().exp2(sv.x().sub(new_max)));
            const p1 = b.ternary(sv.y().le(masked_score), 0.0, b.fast().exp2(sv.y().sub(new_max)));
            s_tile.setFrag(0, kk, b.vec(.float2, .{ p0, p1 }));
            local_sum = local_sum.add(p0).add(p1);
        }
        sum_score.assign(sum_score.mul(factor).add(SteelCoord.rowReduceSum(b, local_sum)));
        o_tile.scale(b, factor);

        inline for (0..TK) |kk| {
            const p_frag = b.matrix(scalar, s_tile.getFrag(0, kk).to(T2));
            inline for (0..TD) |d| {
                const v_frag = b.simdgroupLoad(V_smem.add(@as(i32, @intCast(kk * 8 * LD + d * 8))), LD, .{});
                const o_frag = b.matrix(.float, o_tile.getFrag(0, d));
                o_tile.setFrag(0, d, b.simdgroupMultiplyAccumulate(p_frag, v_frag, o_frag).threadElements());
            }
        }

        b.threadgroupBarrier(.mem_threadgroup);
        tiles.close();
    }

    const inv_sum = b.ternary(sum_score.gt(0.0), b.lift(1.0).div(sum_score), 0.0);
    o_tile.scale(b, inv_sum);

    const O_smem = shared_mem.to(T);
    o_tile.store(b, O_smem.add(th.sg.mul(8).mul(LD)), LD);
    b.threadgroupBarrier(.mem_threadgroup);

    const O_smem_v = O_smem.to(.uint4);
    var write_out = b.openFor(th.tid, (blk.zero_rows_to orelse valid_q).mul(HEAD_VEC), NUM_THREADS);
    {
        const i = write_out.iv;
        const r = i.div(HEAD_VEC);
        const dv = i.rem(HEAD_VEC);
        const o = O_smem_v.load(r.mul(LD_VEC).add(dv));
        const value = if (blk.zero_rows_to != null) b.ternary(r.lt(valid_q), o, b.constant(.uint4, 0)) else o;
        blk.out.add(r.to(.long).mul(q_stride).add(dv.mul(VEC_IO))).to(.uint4).store(0, value);
        write_out.close();
    }
}

//! The attention body of fa_nax and pa_nax over `NaxTile` 16x32x16 MMA
//! (Apple M5 and later): Q in registers, K/V tiles staged in threadgroup
//! memory, an online softmax per KV tile.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;

const attention = @import("metal.zig");

const Builder = metal.Builder;
const NaxCoord = metal.NaxCoord;
const NaxTile = metal.NaxTile;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const masked_score: f32 = -1.7e38;
const log2e: f32 = std.math.log2e;
const kU: i32 = 16;

pub const Spec = struct {
    bq: i32,
    bk: i32,
    bd: i32,
    wn: i32 = 1,
    d_chunks: i32 = 1,
    side_by_side_kv: bool = false,

    fn wm(s: Spec) i32 {
        return @divExact(s.bq, kU);
    }
    pub fn tgpSize(s: Spec) i32 {
        return s.wm() * s.wn * 32;
    }
    fn dHalf(s: Spec) i32 {
        return @divExact(s.bd, s.wn);
    }
    fn dChunk(s: Spec) i32 {
        return @divExact(s.dHalf(), s.d_chunks);
    }
    fn tk(s: Spec) usize {
        return @intCast(@divExact(s.bk, kU));
    }
    fn tdHalf(s: Spec) usize {
        return @intCast(@divExact(s.dHalf(), kU));
    }
    fn tdChunk(s: Spec) usize {
        return @intCast(@divExact(s.dChunk(), kU));
    }
    fn ldHalf(s: Spec) i32 {
        return s.dChunk() + 8;
    }
    fn ld(s: Spec) i32 {
        return if (s.d_chunks > 1) s.wn * s.ldHalf() else s.bd + 8;
    }
    fn kvSmemBytes(s: Spec, elem_bytes: u64) u64 {
        return @as(u64, if (s.side_by_side_kv) 2 else 1) * @as(u64, @intCast(s.bk * s.ld())) * elem_bytes;
    }
    pub fn smemBytes(s: Spec, elem_bytes: u64) u64 {
        const s_bytes: u64 = if (s.wn > 1) @as(u64, @intCast(s.wm() * s.wn * kU * s.bk)) * @sizeOf(f32) else 0;
        return s.kvSmemBytes(elem_bytes) + s_bytes;
    }
};

/// The tiles of a head dimension and query tile `bq` (always 32 from head
/// dimension 256), null when unsupported.
pub fn specFor(head_dim: i64, bq: i32) ?Spec {
    return switch (head_dim) {
        32 => .{ .bq = bq, .bk = 64, .bd = 32, .side_by_side_kv = true },
        64 => .{ .bq = bq, .bk = 64, .bd = 64, .side_by_side_kv = true },
        96 => .{ .bq = bq, .bk = 32, .bd = 96, .side_by_side_kv = true },
        128 => .{ .bq = bq, .bk = 64, .bd = 128 },
        256 => .{ .bq = 32, .bk = 32, .bd = 256, .wn = 2 },
        512 => .{ .bq = 32, .bk = 32, .bd = 512, .wn = 2, .d_chunks = 2 },
        else => null,
    };
}

/// A threadgroup has `wm` simdgroup rows of 16 queries, each split in `wn`
/// head-dimension halves.
pub const Threads = struct {
    lane: Value,
    tid: Value,
    sg_m: Value,
    sg_d: Value,

    pub fn init(b: *Builder, comptime spec: Spec, sg: Value, lane: Value) Threads {
        return .{
            .lane = lane,
            .tid = sg.mul(32).add(lane).to(.int),
            .sg_m = if (comptime spec.wn == 2) sg.shr(1).to(.int) else sg.to(.int),
            .sg_d = if (comptime spec.wn == 2) sg.bitAnd(1).to(.int) else b.constant(.int, 0),
        };
    }
};

/// One query head over a block of queries, located by the kernel.
pub const Block = struct {
    q: Value,
    out: Value,
    q_stride: Value,
    /// Queries of the block to attend; the others are not written.
    valid_q: Value,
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
    rel_bias: ?RelBias = null,
    /// Where sinks and relative biases are, with either.
    token_heads: ?TokenHeads = null,
};

/// `[tokens, heads, extent]` BF16 logit biases by distance from the query.
pub const RelBias = struct {
    values: Value,
    extent: Value,
};

/// Rows of per-token and head inputs: `token * num_heads + head`.
pub const TokenHeads = struct {
    /// The token of the block's first query.
    first: Value,
    num_heads: Value,
    head: Value,
};

/// Attends `blk`, staging K/V rows from `k_rows` and `v_rows`, which give
/// `rowPtr(position, d)`, the address of element `d` of a row.
pub fn attend(
    b: *Builder,
    comptime scalar: Scalar,
    comptime spec: Spec,
    th: Threads,
    shared_mem: Value,
    blk: Block,
    k_rows: anytype,
    v_rows: anytype,
) void {
    const T: Type = .{ .scalar = scalar };
    const BK = spec.bk;
    const TK = comptime spec.tk();
    const TD_HALF = comptime spec.tdHalf();
    const TD_CHUNK = comptime spec.tdChunk();
    const LD = comptime spec.ld();
    const tid = th.tid;
    const sg_m = th.sg_m;
    const sg_d = th.sg_d;
    const valid_q = blk.valid_q;
    const q_stride = blk.q_stride;
    const seq_len = blk.seq_len;

    const tm = sg_m.mul(kU);
    const sg_valid_q = b.clamp(valid_q.sub(tm), 0, kU);
    const d_off: ?Value = if (comptime spec.wn == 2) sg_d.mul(comptime spec.dHalf()) else null;
    const sg_row_off = if (d_off) |off| tm.to(.long).mul(q_stride).add(off) else tm.to(.long).mul(q_stride);
    const q_sg = blk.q.add(sg_row_off);
    const out_sg = blk.out.add(sg_row_off);

    const coord = NaxCoord.compute(b, th.lane);
    const scale_log2 = blk.scale.mul(log2e);

    const q_reg = if (comptime spec.d_chunks == 1) blk: {
        const reg = NaxTile(scalar, 1, TD_HALF).initUndefined(b);
        var full_q = b.openIfElse(sg_valid_q.eq(kU), .{});
        {
            reg.load(b, q_sg, q_stride, coord, .{ .vec4 = true });
            full_q.elseBranch();
        }
        {
            var part_q = b.openIfElse(sg_valid_q.gt(0), .{});
            {
                reg.loadRows(b, q_sg, q_stride, sg_valid_q, coord);
                part_q.elseBranch();
            }
            {
                reg.clear();
                part_q.close();
            }
            full_q.close();
        }
        break :blk reg;
    } else NaxTile(scalar, 1, 1).initUndefined(b);

    const o_tile = NaxTile(.float, 1, TD_HALF).initZero(b);
    var max_score = [2]Value{ b.local(.float, masked_score), b.local(.float, masked_score) };
    var sum_score = [2]Value{ b.local(.float, 0.0), b.local(.float, 0.0) };
    // The (token, head) row of this lane's two queries, clamped to a valid query.
    const row_head: ?[2]Value = if (blk.sinks != null or blk.rel_bias != null) rows: {
        const at = blk.token_heads.?;
        const heads = [2]Value{ b.local(.ulong, b.constant(.ulong, 0)), b.local(.ulong, b.constant(.ulong, 0)) };
        const num_heads_u = at.num_heads.to(.ulong);
        const head_u = at.head.to(.ulong);
        var active_rh = b.openIf(sg_valid_q.gt(0));
        {
            inline for (0..2) |ii| {
                const local_q = b.min(tm.add(coord.row).add(@as(i32, @intCast(ii * 8))), valid_q.sub(1));
                const rh = at.first.add(local_q).to(.ulong).mul(num_heads_u).add(head_u);
                heads[ii].assign(rh);
                if (blk.sinks) |sinks| {
                    max_score[ii].assign(sinks.load(rh).mul(log2e));
                    sum_score[ii].assign(1.0);
                }
            }
            active_rh.close();
        }
        break :rows heads;
    } else null;

    const min_q_pos = blk.context_len.add(blk.q_pos_start);
    const max_q_pos = blk.context_len.add(blk.q_pos_start).add(valid_q).sub(1);
    const num_kv_tiles = seq_len.add(BK - 1).div(BK);

    const kb_start = if (blk.sliding_window) |window|
        b.max(0, min_q_pos.add(1).sub(window)).div(BK)
    else
        b.constant(.int, 0);
    const kb_end = if (blk.causal)
        b.ternary(max_q_pos.lt(0), 0, b.min(num_kv_tiles, max_q_pos.add(BK).div(BK)))
    else
        num_kv_tiles;

    const kv_smem = shared_mem.to(T);
    const k_smem = kv_smem;
    const v_smem = if (comptime spec.side_by_side_kv) kv_smem.add(BK * LD) else kv_smem;
    const kv_half_off: ?Value = if (comptime spec.wn == 1)
        null
    else if (comptime spec.d_chunks == 1)
        d_off.?
    else
        sg_d.mul(comptime spec.ldHalf());
    const k_half = if (kv_half_off) |off| k_smem.add(off) else k_smem;
    const v_half = if (kv_half_off) |off| v_smem.add(off) else v_smem;

    const s_smem_pair = if (comptime spec.wn == 2) blk: {
        const kv_bytes: i32 = @intCast(spec.kvSmemBytes(@intCast(T.size())));
        const s_smem = shared_mem.add(kv_bytes).to(.float);
        break :blk .{
            .my = s_smem.add(sg_m.mul(2).add(sg_d).mul(kU * BK)),
            .peer = s_smem.add(sg_m.mul(2).add(sg_d.bitXor(1)).mul(kU * BK)),
        };
    } else null;

    const s_tile = NaxTile(.float, 1, TK).initUndefined(b);
    const peer_s = if (comptime spec.wn == 2) NaxTile(.float, 1, TK).initUndefined(b) else {};
    const p_tile = NaxTile(scalar, 1, TK).initUndefined(b);
    const k_tile = NaxTile(scalar, 2, 1).initUndefined(b);
    const v_tile = NaxTile(scalar, 1, 2).initUndefined(b);

    const scores: Scores = .{
        .seq_len = seq_len,
        .min_q_pos = min_q_pos,
        .max_q_pos = max_q_pos,
        .base_row = min_q_pos.add(tm),
        .coord = coord,
        .scale_log2 = scale_log2,
        .max_score = &max_score,
        .sum_score = &sum_score,
        .row_head = row_head,
    };

    var tiles = b.openFor(kb_start, kb_end, 1);
    {
        const tile_start = tiles.iv.mul(BK);

        // 1. Q @ K^T (single-pass for d_chunks == 1, streamed across chunks for hd == 512).
        inline for (0..@as(usize, @intCast(spec.d_chunks))) |dc| {
            const d_chunk: i32 = @intCast(dc);
            loadKvTile(b, spec, d_chunk, k_smem, k_rows, tile_start, seq_len, tid);
            if (comptime spec.side_by_side_kv) {
                loadKvTile(b, spec, 0, v_smem, v_rows, tile_start, seq_len, tid);
            }
            b.threadgroupBarrier(.mem_threadgroup);

            var active_qk = b.openIf(sg_valid_q.gt(0));
            {
                if (dc == 0) s_tile.clear();
                inline for (0..TD_CHUNK) |id| {
                    const q_frag = if (comptime spec.d_chunks == 1) q_reg.getFrag(0, id) else blk: {
                        const q_ptr = q_sg.add(@as(i32, @intCast(d_chunk * spec.dChunk() + @as(i32, @intCast(id)) * kU)));
                        var full_q = b.openIfElse(sg_valid_q.eq(kU), .{});
                        {
                            q_reg.load(b, q_ptr, q_stride, coord, .{ .vec4 = true });
                            full_q.elseBranch();
                        }
                        {
                            q_reg.loadRows(b, q_ptr, q_stride, sg_valid_q, coord);
                            full_q.close();
                        }
                        break :blk q_reg.getFrag(0, 0);
                    };
                    inline for (0..TK / 2) |ik2| {
                        const ik = ik2 * 2;
                        k_tile.load(b, k_half.add(@as(i32, @intCast(ik * 16 * LD + id * 16))), LD, coord, .{ .vec4 = true });
                        const c0, const c1 = b.naxMultiplyAccumulate16x32x16(
                            q_frag,
                            k_tile.getFrag(0, 0),
                            k_tile.getFrag(1, 0),
                            s_tile.getFrag(0, ik),
                            s_tile.getFrag(0, ik + 1),
                            .{ .transpose_b = true },
                        );
                        s_tile.setFrag(0, ik, c0);
                        s_tile.setFrag(0, ik + 1, c1);
                    }
                }

                if (comptime spec.wn == 1) {
                    softmaxAndUpdate(b, scalar, spec, blk, scores, s_tile, p_tile, o_tile, tile_start);
                } else if (dc == spec.d_chunks - 1) {
                    s_tile.store(b, s_smem_pair.my, BK, coord, .{ .vec4 = true });
                }
                active_qk.close();
            }

            if (comptime spec.d_chunks > 1 or spec.wn == 2) {
                b.threadgroupBarrier(.mem_threadgroup);
            }
        }

        // 2. D-split score exchange across (sg_m, 0) <-> (sg_m, 1) + online softmax.
        if (comptime spec.wn == 2) {
            if (comptime spec.d_chunks == 1) {
                loadKvTile(b, spec, 0, v_smem, v_rows, tile_start, seq_len, tid);
            }
            var active_sm = b.openIf(sg_valid_q.gt(0));
            {
                peer_s.load(b, s_smem_pair.peer, BK, coord, .{ .vec4 = true });
                inline for (0..TK) |ik| {
                    inline for (0..2) |ii| {
                        s_tile.setRow(0, ik, ii, s_tile.getRow(0, ik, ii).add(peer_s.getRow(0, ik, ii)));
                    }
                }
                softmaxAndUpdate(b, scalar, spec, blk, scores, s_tile, p_tile, o_tile, tile_start);
                active_sm.close();
            }
            if (comptime spec.d_chunks == 1) {
                b.threadgroupBarrier(.mem_threadgroup);
            }
        }

        // 3. P @ V accumulation.
        inline for (0..@as(usize, @intCast(spec.d_chunks))) |dc| {
            if (comptime spec.d_chunks > 1) {
                loadKvTile(b, spec, @intCast(dc), v_smem, v_rows, tile_start, seq_len, tid);
                b.threadgroupBarrier(.mem_threadgroup);
            } else if (comptime spec.wn == 1 and !spec.side_by_side_kv) {
                b.threadgroupBarrier(.mem_threadgroup);
                loadKvTile(b, spec, 0, v_smem, v_rows, tile_start, seq_len, tid);
                b.threadgroupBarrier(.mem_threadgroup);
            }

            var active_pv = b.openIf(sg_valid_q.gt(0));
            {
                const id_base = dc * TD_CHUNK;
                inline for (0..TK) |ik| {
                    const p_frag = p_tile.getFrag(0, ik);
                    inline for (0..TD_CHUNK / 2) |id2| {
                        const id = id2 * 2;
                        v_tile.load(b, v_half.add(@as(i32, @intCast(ik * 16 * LD + id * 16))), LD, coord, .{ .vec4 = true });
                        const c0, const c1 = b.naxMultiplyAccumulate16x32x16(
                            p_frag,
                            v_tile.getFrag(0, 0),
                            v_tile.getFrag(0, 1),
                            o_tile.getFrag(0, id_base + id),
                            o_tile.getFrag(0, id_base + id + 1),
                            .{},
                        );
                        o_tile.setFrag(0, id_base + id, c0);
                        o_tile.setFrag(0, id_base + id + 1, c1);
                    }
                }
                active_pv.close();
            }

            b.threadgroupBarrier(.mem_threadgroup);
        }

        tiles.close();
    }

    // Normalize and store O.
    var has_q = b.openIf(sg_valid_q.gt(0));
    {
        var rcp: [2]Value = undefined;
        inline for (0..2) |r| {
            const ss = sum_score[r].rvalue();
            rcp[r] = b.ternary(ss.gt(0.0), b.lift(1.0).div(ss), 0.0);
        }
        o_tile.scaleRows(b, &rcp);
        var full_o = b.openIfElse(sg_valid_q.eq(kU), .{});
        {
            o_tile.store(b, out_sg, q_stride, coord, .{ .vec4 = true });
            full_o.elseBranch();
        }
        {
            o_tile.storeRows(b, out_sg, q_stride, sg_valid_q, coord);
            full_o.close();
        }
        has_q.close();
    }
}

/// The loop-invariant state of the per-tile softmax update of a simdgroup's
/// 16 queries; this lane holds rows `coord.row` and `coord.row + 8`.
const Scores = struct {
    seq_len: Value,
    min_q_pos: Value,
    max_q_pos: Value,
    /// The position of the simdgroup's first query.
    base_row: Value,
    coord: NaxCoord,
    scale_log2: Value,
    max_score: *[2]Value,
    sum_score: *[2]Value,
    row_head: ?[2]Value,
};

/// Scales and masks the scores of the KV tile at `tile_start` in `s_tile`,
/// updates the running maxima and sums, writes the probabilities to `p_tile`
/// and rescales `o_tile`.
fn softmaxAndUpdate(
    b: *Builder,
    comptime scalar: Scalar,
    comptime spec: Spec,
    blk: Block,
    sc: Scores,
    s_tile: NaxTile(.float, 1, spec.tk()),
    p_tile: NaxTile(scalar, 1, spec.tk()),
    o_tile: NaxTile(.float, 1, spec.tdHalf()),
    tile_start: Value,
) void {
    const BK = spec.bk;
    const TK = comptime spec.tk();
    const coord = sc.coord;

    var tile_no_mask = if (blk.rel_bias != null)
        b.constant(.bool, false)
    else
        tile_start.add(BK).le(sc.seq_len);
    if (blk.rel_bias == null) {
        if (blk.causal) tile_no_mask = tile_no_mask.bitAnd(tile_start.add(BK - 1).le(sc.min_q_pos));
        if (blk.sliding_window) |window| tile_no_mask = tile_no_mask.bitAnd(tile_start.ge(sc.max_q_pos.add(1).sub(window)));
    }

    var fast_mask = b.openIfElse(tile_no_mask, .{});
    {
        s_tile.scale(b, sc.scale_log2);
        fast_mask.elseBranch();
    }
    {
        const masked_v = b.constant(.float, masked_score);
        inline for (0..TK) |ik| {
            inline for (0..2) |ii| {
                const q_abs = sc.base_row.add(coord.row).add(@as(i32, @intCast(ii * 8)));
                const row_v = s_tile.getRow(0, ik, ii);
                var elems: [4]Value = undefined;
                inline for (0..4) |jj| {
                    const kv_pos = tile_start.add(@as(i32, @intCast(ik * 16 + jj))).add(coord.col);
                    var s = row_v.at(@as(i32, @intCast(jj))).mul(sc.scale_log2);
                    if (blk.rel_bias) |bias| {
                        s = s.add(attention.loadRelBias(b, bias.values, sc.row_head.?[ii].rvalue(), q_abs.sub(kv_pos), bias.extent).mul(log2e));
                    }
                    var masked = kv_pos.ge(sc.seq_len);
                    if (blk.causal) masked = masked.bitOr(kv_pos.gt(q_abs));
                    if (blk.sliding_window) |window| masked = masked.bitOr(kv_pos.lt(q_abs.add(1).sub(window)));
                    elems[jj] = b.ternary(masked, masked_v, s);
                }
                s_tile.setRow(0, ik, ii, b.vec(.float4, .{ elems[0], elems[1], elems[2], elems[3] }));
            }
        }
        fast_mask.close();
    }

    var tile_max = [2]Value{ b.local(.float, masked_score), b.local(.float, masked_score) };
    s_tile.rowReduceMax(b, &tile_max);

    var factor: [2]Value = undefined;
    var eff_max: [2]Value = undefined;
    inline for (0..2) |r| {
        const prev_max = sc.max_score[r].rvalue();
        const grown_max = b.max(prev_max, tile_max[r].rvalue());
        const grew = grown_max.gt(prev_max);
        const was_empty = if (blk.sinks != null) b.constant(.bool, false) else prev_max.le(masked_score);
        factor[r] = b.ternary(grew, b.ternary(was_empty, 0.0, b.fast().exp2(prev_max.sub(grown_max))), 1.0);
        eff_max[r] = b.ternary(grew.eq(false).bitAnd(was_empty), 0.0, grown_max);
        sc.max_score[r].assign(grown_max);
    }

    const zero4 = b.constant(.float4, 0.0);
    const mask4 = b.constant(.float4, masked_score);
    const p_vec4: Type = .vec(scalar, 4);
    inline for (0..TK) |ik| {
        inline for (0..2) |ii| {
            const s_v = s_tile.getRow(0, ik, ii);
            const em_v = b.convert(eff_max[ii], .float4);
            const prob_v = b.ternary(s_v.le(mask4), zero4, b.fast().exp2(s_v.sub(em_v)));
            s_tile.setRow(0, ik, ii, prob_v);
            p_tile.setRow(0, ik, ii, prob_v.to(p_vec4));
        }
    }

    inline for (0..2) |r| {
        sc.sum_score[r].assign(sc.sum_score[r].mul(factor[r]));
    }
    s_tile.rowReduceSum(b, sc.sum_score);
    o_tile.scaleRows(b, &factor);
}

/// Stages K/V rows [tile_start, tile_start + bk), or head-dimension chunk
/// `d_chunk` of them, in `smem`, with zeros past `seq_len`.
fn loadKvTile(
    b: *Builder,
    comptime spec: Spec,
    comptime d_chunk: i32,
    smem: Value,
    rows: anytype,
    tile_start: Value,
    seq_len: Value,
    tid: Value,
) void {
    const LD = comptime spec.ld();
    const TGP_SIZE = comptime spec.tgpSize();
    const ROW_VECS = comptime if (spec.d_chunks == 1) @divExact(spec.bd, 8) else spec.wn * @divExact(spec.dChunk(), 8);
    const TOTAL_VECS = comptime spec.bk * ROW_VECS;

    var loop = b.openFor(tid, TOTAL_VECS, TGP_SIZE);
    {
        const idx = loop.iv;
        const r = idx.div(ROW_VECS);
        const v = idx.rem(ROW_VECS);
        const kv_pos = tile_start.add(r);
        const src_d, const dst_off = if (comptime spec.d_chunks == 1)
            .{ v.mul(8), r.mul(LD).add(v.mul(8)) }
        else blk: {
            const HALF_VEC = comptime @divExact(spec.dChunk(), 8);
            const half_id = v.shr(@as(i32, @intCast(@ctz(@as(u32, @intCast(HALF_VEC))))));
            const dv = v.bitAnd(HALF_VEC - 1);
            break :blk .{
                half_id.mul(comptime spec.dHalf()).add(d_chunk * comptime spec.dChunk()).add(dv.mul(8)),
                r.mul(LD).add(half_id.mul(comptime spec.ldHalf())).add(dv.mul(8)),
            };
        };
        var val = b.openIfElse(kv_pos.lt(seq_len), .{.uint4});
        {
            val.yieldThen(.{rows.rowPtr(kv_pos, src_d).to(.uint4).load(0)});
        }
        {
            val.yieldElse(.{b.constant(.uint4, 0)});
        }
        smem.add(dst_off).to(.uint4).store(0, val.results[0]);
        loop.close();
    }
}

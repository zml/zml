//! The attention body of fa_nax and pa_nax over `nax.Tile` 16x32x16 MMA
//! (Apple M5 and later): Q in registers, K/V tiles staged in threadgroup
//! memory, an online softmax per KV tile.

const metal = @import("zml/core").kernel.metal;

const attention = @import("metal.zig");

const Builder = metal.Builder;
const nax = metal.nax;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const masked_score = attention.masked_score;
const log2e = attention.log2e;
const kU: i32 = 16;

pub const Spec = struct {
    bq: i32,
    bk: i32,
    bd: i32,
    wn: i32 = 1,
    d_chunks: i32 = 1,
    side_by_side_kv: bool = false,
    direct_kv: bool = false,

    fn wm(s: Spec) i32 {
        return @divExact(s.bq, kU);
    }
    pub fn tgpSize(s: Spec) i32 {
        return s.wm() * s.wn * 32;
    }
    fn dSlice(s: Spec) i32 {
        return @divExact(s.bd, s.wn);
    }
    fn dChunk(s: Spec) i32 {
        return @divExact(s.dSlice(), s.d_chunks);
    }
    fn tk(s: Spec) usize {
        return @intCast(@divExact(s.bk, kU));
    }
    fn tdSlice(s: Spec) usize {
        return @intCast(@divExact(s.dSlice(), kU));
    }
    fn tdChunk(s: Spec) usize {
        return @intCast(@divExact(s.dChunk(), kU));
    }
    fn ldSlice(s: Spec) i32 {
        return s.dChunk() + 8;
    }
    fn ld(s: Spec) i32 {
        return if (s.d_chunks > 1) s.wn * s.ldSlice() else s.bd + 8;
    }
    fn kvSmemBytes(s: Spec, elem_bytes: u64) u64 {
        return @as(u64, if (s.side_by_side_kv) 2 else 1) * @as(u64, @intCast(s.bk * s.ld())) * elem_bytes;
    }
    pub fn smemBytes(s: Spec, elem_bytes: u64) u64 {
        // Direct K/V (`wn == 1`, `hd <= 128`) reads straight from device memory (L1-cached
        // across adjacent query-head threadgroups), using 0 B of threadgroup memory.
        // Larger `hd` (`wn > 1`) stages K/V tiles and aliases D-split score exchange at offset 0.
        if (s.direct_kv) {
            if (s.wn == 1) return 0;
            return @as(u64, @intCast(s.wm() * s.wn * kU * s.bk)) * @sizeOf(f32);
        }
        const kv_bytes = s.kvSmemBytes(elem_bytes);
        if (s.wn == 1) return kv_bytes;
        const s_bytes: u64 = @as(u64, @intCast(s.wm() * s.wn * kU * s.bk)) * @sizeOf(f32);
        return @max(kv_bytes, s_bytes);
    }
};

/// The tiles of a head dimension and query tile `bq` (`512` always uses `bq = 32`
/// with `wn = 4` = 256 threads so Q stays in registers), null when unsupported.
pub fn specFor(head_dim: i64, bq: i32) ?Spec {
    return switch (head_dim) {
        32 => .{ .bq = bq, .bk = 64, .bd = 32, .direct_kv = true },
        64 => .{ .bq = bq, .bk = 64, .bd = 64, .direct_kv = true },
        96 => .{ .bq = bq, .bk = 32, .bd = 96, .direct_kv = true },
        128 => .{ .bq = bq, .bk = 32, .bd = 128, .direct_kv = true },
        256 => .{ .bq = bq, .bk = 32, .bd = 256, .wn = 2 },
        512 => .{ .bq = 32, .bk = 32, .bd = 512, .wn = 4, .d_chunks = 2 },
        else => null,
    };
}

/// A threadgroup has `wm` simdgroup rows of 16 queries, each split across `wn`
/// head-dimension slices.
pub const Threads = struct {
    lane: Value,
    tid: Value,
    sg_m: Value,
    sg_d: Value,

    pub fn init(b: *Builder, comptime spec: Spec, sg: Value, lane: Value) Threads {
        const wn_shift: i32 = comptime @intCast(@ctz(@as(u32, @intCast(spec.wn))));
        return .{
            .lane = lane,
            .tid = sg.mul(32).add(lane).to(.int),
            .sg_m = if (comptime spec.wn > 1) sg.shr(wn_shift).to(.int) else sg.to(.int),
            .sg_d = if (comptime spec.wn > 1) sg.bitAnd(spec.wn - 1).to(.int) else b.constant(.int, 0),
        };
    }
};

/// Attends `blk`, reading K/V fragments straight from `k_rows` and `v_rows`
/// (each provides `rowPtr(position, d)` and optionally `tilePtrs(b, TK, tile_start, last_kv, coord, d_col)`).
pub fn attend(
    b: *Builder,
    comptime scalar: Scalar,
    comptime spec: Spec,
    th: Threads,
    shared_mem: ?Value,
    blk: attention.Block,
    k_rows: anytype,
    v_rows: anytype,
) void {
    const T: Type = .{ .scalar = scalar };
    const T4: Type = comptime .vec(scalar, 4);
    comptime {
        if (spec.smemBytes(scalar.size()) > 32 * 1024)
            @compileError("attention/metal/nax: spec exceeds 32 KiB Apple GPU threadgroup memory limit");
        if (spec.d_chunks > 1 and spec.wn == 1)
            @compileError("attention/metal/nax: d_chunks > 1 requires wn > 1");
    }
    const BK = spec.bk;
    const TK = comptime spec.tk();
    const TD_SLICE = comptime spec.tdSlice();
    const TD_CHUNK = comptime spec.tdChunk();
    const LD = comptime spec.ld();
    const tid = th.tid;
    const no_barriers = spec.direct_kv and spec.wn == 1;
    const sg_m = th.sg_m;
    const sg_d = th.sg_d;
    const valid_q = blk.valid_q;
    const q_stride = blk.q_stride;
    const seq_len = blk.seq_len;

    const tm = sg_m.mul(kU);
    const sg_valid_q = b.clamp(valid_q.sub(tm), 0, kU);
    const d_off: ?Value = if (comptime spec.wn > 1) sg_d.mul(comptime spec.dSlice()) else null;
    const sg_row_off = if (d_off) |off| tm.to(.long).mul(q_stride).add(off) else tm.to(.long).mul(q_stride);
    const q_sg = blk.q.add(sg_row_off);
    const out_sg = blk.out.add(sg_row_off);

    const coord = nax.Coord.compute(b, th.lane);
    const scale_log2 = blk.scale.mul(log2e);
    const d_col = if (d_off) |off| off.add(coord.col) else coord.col;

    const bounds: attention.Bounds = .of(blk);
    const kb_start, const kb_end = bounds.tiles(b, BK);
    const base_row = bounds.min_q_pos.add(tm);
    const last_kv = seq_len.sub(1);

    // When `wn == 1`, there are no cross-simdgroup barriers, so idle simdgroups
    // skip the whole body while still returning to caller epilogues (e.g. fa_nax zeroRows).
    var sg_has_q = if (comptime no_barriers) b.openIf(sg_valid_q.gt(0)) else {};

    const q_reg = nax.Tile(scalar, 1, TD_SLICE).initUndefined(b);
    var full_q = b.openIfElse(sg_valid_q.eq(kU), .{});
    {
        q_reg.load(b, q_sg, q_stride, coord, null);
        full_q.elseBranch();
    }
    {
        if (comptime no_barriers) {
            q_reg.load(b, q_sg, q_stride, coord, .{ .rows = sg_valid_q });
        } else {
            var part_q = b.openIfElse(sg_valid_q.gt(0), .{});
            {
                q_reg.load(b, q_sg, q_stride, coord, .{ .rows = sg_valid_q });
                part_q.elseBranch();
            }
            {
                q_reg.clear();
                part_q.close();
            }
        }
        full_q.close();
    }

    const o_tile = nax.Tile(.float, 1, TD_SLICE).initZero(b);
    var max_score = [2]Value{ b.local(.float, masked_score), b.local(.float, masked_score) };
    var sum_score = [2]Value{ b.local(.float, 0.0), b.local(.float, 0.0) };
    // The (token, head) row of this lane's two queries, clamped to a valid query.
    const row_head: ?[2]Value = if (blk.sinks != null or blk.rel_bias != null) rows: {
        const at = blk.token_heads.?;
        const heads = [2]Value{ b.local(.ulong, b.constant(.ulong, 0)), b.local(.ulong, b.constant(.ulong, 0)) };
        const num_heads_u = at.num_heads.to(.ulong);
        const head_u = at.head.to(.ulong);
        var active_rh = if (comptime !no_barriers) b.openIf(sg_valid_q.gt(0)) else {};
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
            if (comptime !no_barriers) active_rh.close();
        }
        break :rows heads;
    } else null;

    const kv_smem: ?Value = if (comptime !spec.direct_kv) shared_mem.?.to(T) else null;
    const k_smem: ?Value = kv_smem;
    const v_smem: ?Value = if (comptime !spec.direct_kv) (if (comptime spec.side_by_side_kv) kv_smem.?.add(BK * LD) else kv_smem.?) else null;
    const kv_slice_off: ?Value = if (comptime spec.direct_kv or spec.wn == 1)
        null
    else if (comptime spec.d_chunks == 1)
        d_off.?
    else
        sg_d.mul(comptime spec.ldSlice());
    const k_slice: ?Value = if (comptime !spec.direct_kv) (if (kv_slice_off) |off| k_smem.?.add(off) else k_smem.?) else null;
    const v_slice: ?Value = if (comptime !spec.direct_kv) (if (kv_slice_off) |off| v_smem.?.add(off) else v_smem.?) else null;

    const s_smem_base: ?Value = if (comptime spec.wn > 1) shared_mem.?.to(.float).add(sg_m.mul(spec.wn * kU * BK)) else null;
    const s_tile = nax.Tile(.float, 1, TK).initUndefined(b);
    const peer_s = if (comptime spec.wn > 1) nax.Tile(.float, 1, TK).initUndefined(b) else {};
    const p_tile = nax.Tile(scalar, 1, TK).initUndefined(b);
    const k_tile = if (comptime !spec.direct_kv) nax.Tile(scalar, 2, 1).initUndefined(b) else {};
    const v_tile = if (comptime !spec.direct_kv) nax.Tile(scalar, 1, 2).initUndefined(b) else {};

    const scores: Scores = .{
        .bounds = bounds,
        .base_row = base_row,
        .coord = coord,
        .scale_log2 = scale_log2,
        .max_score = &max_score,
        .sum_score = &sum_score,
        .row_head = row_head,
    };

    const sg_max_q = base_row.add(sg_valid_q).sub(1);
    const loop_end = if (comptime no_barriers) blk_end: {
        if (!blk.causal) break :blk_end kb_end;
        const end_pos = b.min(seq_len, sg_max_q.add(1));
        break :blk_end b.min(kb_end, b.max(kb_start, end_pos.add(BK - 1).div(BK)));
    } else kb_end;

    var tiles = b.openFor(kb_start, loop_end, 1);
    {
        const tile_start = tiles.iv.mul(BK);

        if (comptime no_barriers) {
            // Rows past `seq_len` clamp to `last_kv`; their scores are masked and P is 0.
            const k_ptrs = tileRowPtrs(b, TK, k_rows, tile_start, last_kv, coord, d_col);
            const v_ptrs = tileRowPtrs(b, TK, v_rows, tile_start, last_kv, coord, d_col);
            accumQK(b, T4, TK, TD_SLICE, q_reg, k_ptrs, s_tile);
            softmaxAndUpdate(b, scalar, spec, blk, scores, s_tile, p_tile, o_tile, tile_start);
            accumPV(b, T4, TK, TD_SLICE, p_tile, v_ptrs, o_tile);
        } else {
            const sg_active = if (blk.causal)
                sg_valid_q.gt(0).bitAnd(tile_start.le(sg_max_q))
            else
                sg_valid_q.gt(0);

            // 1. Q @ K^T (staged in threadgroup memory, streaming in d_chunks when hd == 512).
            inline for (0..@as(usize, @intCast(spec.d_chunks))) |dc| {
                const d_chunk: i32 = @intCast(dc);
                loadKvTile(b, spec, d_chunk, k_smem.?, k_rows, tile_start, seq_len, tid);
                if (comptime spec.side_by_side_kv) {
                    loadKvTile(b, spec, 0, v_smem.?, v_rows, tile_start, seq_len, tid);
                }
                b.threadgroupBarrier(.mem_threadgroup);

                var active_qk = b.openIf(sg_active);
                {
                    if (dc == 0) s_tile.clear();
                    const q_base_id = dc * TD_CHUNK;
                    inline for (0..TD_CHUNK) |id| {
                        const q_frag = q_reg.getFrag(0, q_base_id + id);
                        inline for (0..TK / 2) |ik2| {
                            const ik = ik2 * 2;
                            k_tile.load(b, k_slice.?.add(@as(i32, @intCast(ik * 16 * LD + id * 16))), LD, coord, null);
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
                    }
                    active_qk.close();
                }

                if (comptime spec.d_chunks > 1 or spec.wn > 1) {
                    b.threadgroupBarrier(.mem_threadgroup);
                }
            }

            // 2. D-split score exchange across `wn` slices (aliased at shared_mem offset 0) + online softmax.
            if (comptime spec.wn > 1) {
                const s_row = s_smem_base.?;
                var store_s = b.openIf(sg_active);
                {
                    s_tile.store(b, s_row.add(sg_d.mul(kU * BK)), BK, coord, null);
                    store_s.close();
                }
                b.threadgroupBarrier(.mem_threadgroup);

                var active_sm = b.openIf(sg_active);
                {
                    inline for (1..@as(usize, @intCast(spec.wn))) |step| {
                        const peer_d = sg_d.add(@as(i32, @intCast(step))).bitAnd(spec.wn - 1);
                        peer_s.load(b, s_row.add(peer_d.mul(kU * BK)), BK, coord, null);
                        inline for (0..TK) |ik| {
                            inline for (0..2) |ii| {
                                s_tile.setRow(0, ik, ii, s_tile.getRow(0, ik, ii).add(peer_s.getRow(0, ik, ii)));
                            }
                        }
                    }
                    softmaxAndUpdate(b, scalar, spec, blk, scores, s_tile, p_tile, o_tile, tile_start);
                    active_sm.close();
                }
                b.threadgroupBarrier(.mem_threadgroup);
            }

            // 3. P @ V accumulation.
            inline for (0..@as(usize, @intCast(spec.d_chunks))) |dc| {
                if (comptime spec.wn > 1) {
                    loadKvTile(b, spec, @intCast(dc), v_smem.?, v_rows, tile_start, seq_len, tid);
                    b.threadgroupBarrier(.mem_threadgroup);
                } else if (comptime !spec.side_by_side_kv) {
                    b.threadgroupBarrier(.mem_threadgroup);
                    loadKvTile(b, spec, 0, v_smem.?, v_rows, tile_start, seq_len, tid);
                    b.threadgroupBarrier(.mem_threadgroup);
                }

                var active_pv = b.openIf(sg_active);
                {
                    const id_base = dc * TD_CHUNK;
                    inline for (0..TK) |ik| {
                        const p_frag = p_tile.getFrag(0, ik);
                        inline for (0..TD_CHUNK / 2) |id2| {
                            const id = id2 * 2;
                            v_tile.load(b, v_slice.?.add(@as(i32, @intCast(ik * 16 * LD + id * 16))), LD, coord, null);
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
        }

        tiles.close();
    }

    // Normalize and store O.
    var has_q = if (comptime !no_barriers) b.openIf(sg_valid_q.gt(0)) else {};
    {
        var rcp: [2]Value = undefined;
        inline for (0..2) |r| {
            const ss = sum_score[r].rvalue();
            rcp[r] = b.ternary(ss.gt(0.0), b.lift(1.0).div(ss), 0.0);
        }
        o_tile.scaleRows(b, &rcp);
        var full_o = b.openIfElse(sg_valid_q.eq(kU), .{});
        {
            o_tile.store(b, out_sg, q_stride, coord, null);
            full_o.elseBranch();
        }
        {
            o_tile.store(b, out_sg, q_stride, coord, .{ .rows = sg_valid_q });
            full_o.close();
        }
        if (comptime !no_barriers) has_q.close();
    }
    if (comptime no_barriers) sg_has_q.close();
}

fn tileRowPtrs(
    b: *Builder,
    comptime TK: usize,
    rows: anytype,
    tile_start: Value,
    last_kv: Value,
    coord: nax.Coord,
    d_col: Value,
) [TK][2]Value {
    if (comptime @hasDecl(@TypeOf(rows), "tilePtrs")) {
        return rows.tilePtrs(b, TK, tile_start, last_kv, coord, d_col);
    }
    var ptrs: [TK][2]Value = undefined;
    inline for (0..TK) |ik| {
        inline for (0..2) |r| {
            const row_off: i32 = @intCast(ik * 16 + r * 8);
            const kv_pos = b.min(tile_start.add(coord.row).add(row_off), last_kv);
            ptrs[ik][r] = rows.rowPtr(kv_pos, d_col);
        }
    }
    return ptrs;
}

fn accumQK(
    b: *Builder,
    comptime T4: Type,
    comptime TK: usize,
    comptime TD_SLICE: usize,
    q_reg: anytype,
    k_ptrs: [TK][2]Value,
    s_tile: anytype,
) void {
    s_tile.clear();
    inline for (0..TD_SLICE) |id| {
        const q_frag = q_reg.getFrag(0, id);
        const d_off: i32 = @intCast(id * 16);
        inline for (0..TK / 2) |ik2| {
            const ik = ik2 * 2;
            const k0 = [2]Value{
                (if (d_off == 0) k_ptrs[ik][0] else k_ptrs[ik][0].add(d_off)).to(T4).load(0),
                (if (d_off == 0) k_ptrs[ik][1] else k_ptrs[ik][1].add(d_off)).to(T4).load(0),
            };
            const k1 = [2]Value{
                (if (d_off == 0) k_ptrs[ik + 1][0] else k_ptrs[ik + 1][0].add(d_off)).to(T4).load(0),
                (if (d_off == 0) k_ptrs[ik + 1][1] else k_ptrs[ik + 1][1].add(d_off)).to(T4).load(0),
            };
            const c0, const c1 = b.naxMultiplyAccumulate16x32x16(
                q_frag,
                k0,
                k1,
                s_tile.getFrag(0, ik),
                s_tile.getFrag(0, ik + 1),
                .{ .transpose_b = true },
            );
            s_tile.setFrag(0, ik, c0);
            s_tile.setFrag(0, ik + 1, c1);
        }
    }
}

fn accumPV(
    b: *Builder,
    comptime T4: Type,
    comptime TK: usize,
    comptime TD_SLICE: usize,
    p_tile: anytype,
    v_ptrs: [TK][2]Value,
    o_tile: anytype,
) void {
    inline for (0..TK) |ik| {
        const p_frag = p_tile.getFrag(0, ik);
        inline for (0..TD_SLICE / 2) |id2| {
            const id = id2 * 2;
            const d0: i32 = @intCast(id * 16);
            const d1: i32 = @intCast((id + 1) * 16);
            const v0 = [2]Value{
                (if (d0 == 0) v_ptrs[ik][0] else v_ptrs[ik][0].add(d0)).to(T4).load(0),
                (if (d0 == 0) v_ptrs[ik][1] else v_ptrs[ik][1].add(d0)).to(T4).load(0),
            };
            const v1 = [2]Value{
                v_ptrs[ik][0].add(d1).to(T4).load(0),
                v_ptrs[ik][1].add(d1).to(T4).load(0),
            };
            const c0, const c1 = b.naxMultiplyAccumulate16x32x16(
                p_frag,
                v0,
                v1,
                o_tile.getFrag(0, id),
                o_tile.getFrag(0, id + 1),
                .{},
            );
            o_tile.setFrag(0, id, c0);
            o_tile.setFrag(0, id + 1, c1);
        }
    }
}

/// The loop-invariant state of the per-tile softmax update of a simdgroup's
/// 16 queries; this lane holds rows `coord.row` and `coord.row + 8`.
const Scores = struct {
    bounds: attention.Bounds,
    /// The position of the simdgroup's first query.
    base_row: Value,
    coord: nax.Coord,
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
    blk: attention.Block,
    sc: Scores,
    s_tile: nax.Tile(.float, 1, spec.tk()),
    p_tile: nax.Tile(scalar, 1, spec.tk()),
    o_tile: nax.Tile(.float, 1, spec.tdSlice()),
    tile_start: Value,
) void {
    const BK = spec.bk;
    const TK = comptime spec.tk();
    const coord = sc.coord;

    const tile_no_mask = if (blk.rel_bias != null) b.constant(.bool, false) else sc.bounds.tileUnmasked(tile_start, BK);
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
                    if (blk.rel_bias) |bias| s = s.add(attention.relativeBias(b, bias, sc.row_head.?[ii].rvalue(), q_abs.sub(kv_pos), blk.bias_extent).mul(log2e));
                    elems[jj] = b.ternary(sc.bounds.masked(kv_pos, q_abs), masked_v, s);
                }
                s_tile.setRow(0, ik, ii, b.vec(.float4, .{ elems[0], elems[1], elems[2], elems[3] }));
            }
        }
        fast_mask.close();
    }

    const tile_max = s_tile.rowReduce(b, .max, @splat(b.constant(.float, masked_score)));
    var factor: [2]Value = undefined;
    var eff_max: [2]Value = undefined;
    inline for (0..2) |r| {
        factor[r], eff_max[r] = attention.onlineMax(b, sc.max_score[r], tile_max[r], blk.sinks != null);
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

    const sum = s_tile.rowReduce(b, .sum, .{ sc.sum_score[0].mul(factor[0]), sc.sum_score[1].mul(factor[1]) });
    inline for (0..2) |r| sc.sum_score[r].assign(sum[r]);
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
            const SLICE_VEC = comptime @divExact(spec.dChunk(), 8);
            const slice_id = v.shr(@as(i32, @intCast(@ctz(@as(u32, @intCast(SLICE_VEC))))));
            const dv = v.bitAnd(SLICE_VEC - 1);
            break :blk .{
                slice_id.mul(comptime spec.dSlice()).add(d_chunk * comptime spec.dChunk()).add(dv.mul(8)),
                r.mul(LD).add(slice_id.mul(comptime spec.ldSlice())).add(dv.mul(8)),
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

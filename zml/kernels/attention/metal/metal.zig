//! The bodies the Metal flash and paged attention kernels share. Each kernel
//! locates its query block and K/V rows; the body attends.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;

const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

pub const nax = @import("nax.zig");
pub const steel = @import("steel.zig");

/// A masked score: below any real one yet finite, since fast math assumes
/// no infinities. Halved so subtracting a running maximum cannot overflow.
pub const masked_score = -std.math.floatMax(f32) / 2.0;
pub const log2e: f32 = std.math.log2e;
pub const simd_width = 32;

/// Rows of per-token and head inputs: `token * num_heads + head`.
pub const TokenHeads = struct {
    /// The token of the block's first query.
    first: Value,
    num_heads: Value,
    head: Value,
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
    /// `[tokens, heads, bias_extent]` BF16 logit biases by distance from the query.
    rel_bias: ?Value = null,
    bias_extent: i32 = 0,
    /// Where sinks and relative biases are, with either.
    token_heads: ?TokenHeads = null,
};

/// The keys a block of queries at positions [min_q_pos, max_q_pos] attends:
/// those before `seq_len`, causal and within the sliding window when set.
pub const Bounds = struct {
    seq_len: Value,
    min_q_pos: Value,
    max_q_pos: Value,
    causal: bool,
    sliding_window: ?Value,

    pub fn of(blk: Block) Bounds {
        return .{
            .seq_len = blk.seq_len,
            .min_q_pos = blk.context_len.add(blk.q_pos_start),
            .max_q_pos = blk.context_len.add(blk.q_pos_start).add(blk.valid_q).sub(1),
            .causal = blk.causal,
            .sliding_window = blk.sliding_window,
        };
    }

    /// The first and past-the-last tiles of `bk` keys to attend.
    pub fn tiles(self: Bounds, b: *Builder, comptime bk: i32) [2]Value {
        const num_kv_tiles = self.seq_len.add(bk - 1).div(bk);
        const start = if (self.sliding_window) |window|
            b.max(0, self.min_q_pos.add(1).sub(window)).div(bk)
        else
            b.constant(.int, 0);
        const end = if (self.causal)
            b.ternary(self.max_q_pos.lt(0), 0, b.min(num_kv_tiles, self.max_q_pos.add(bk).div(bk)))
        else
            num_kv_tiles;
        return .{ start, end };
    }

    /// Whether every query of the block attends every key of the tile of
    /// `bk` keys at `tile_start`.
    pub fn tileUnmasked(self: Bounds, tile_start: Value, comptime bk: i32) Value {
        var unmasked = tile_start.add(bk).le(self.seq_len);
        if (self.causal) unmasked = unmasked.bitAnd(tile_start.add(bk - 1).le(self.min_q_pos));
        if (self.sliding_window) |window| unmasked = unmasked.bitAnd(tile_start.ge(self.max_q_pos.add(1).sub(window)));
        return unmasked;
    }

    /// Whether the query at `q_pos` does not attend the key at `kv_pos`.
    pub fn masked(self: Bounds, kv_pos: Value, q_pos: Value) Value {
        var m = kv_pos.ge(self.seq_len);
        if (self.causal) m = m.bitOr(kv_pos.gt(q_pos));
        if (self.sliding_window) |window| m = m.bitOr(kv_pos.lt(q_pos.add(1).sub(window)));
        return m;
    }
};

/// Raises the running maximum `max_score`, a local, to `tile_max`. Returns the
/// factor rescaling the running sum and output, and the maximum to subtract
/// from the tile's scores. The effective maximum is 0 until an unmasked
/// score or an active sink contributes to the row.
pub fn onlineMax(b: *Builder, max_score: Value, tile_max: Value) struct { Value, Value } {
    const prev_max = max_score.rvalue();
    const grown_max = b.max(prev_max, tile_max.rvalue());
    const grew = grown_max.gt(prev_max);
    const was_empty = prev_max.le(masked_score);
    const factor = b.ternary(grew, b.ternary(was_empty, 0.0, b.fast().exp2(prev_max.sub(grown_max))), 1.0);
    const max = b.ternary(grew.eq(false).bitAnd(was_empty), 0.0, grown_max);
    max_score.assign(grown_max);
    return .{ factor, max };
}

/// Zeros `rows` rows of `head_dim` elements, `stride` elements apart, from
/// `base`, with the `threads` threads of the threadgroup.
pub fn zeroRows(b: *Builder, base: Value, rows: Value, stride: Value, comptime head_dim: i32, tid: Value, comptime threads: i32) void {
    const HEAD_VEC = @divExact(head_dim, 8);
    const zero = b.constant(.uint4, 0);
    var loop = b.openFor(tid, rows.mul(HEAD_VEC), threads);
    {
        const r = loop.iv.div(HEAD_VEC);
        const dv = loop.iv.rem(HEAD_VEC);
        base.add(r.to(.long).mul(stride).add(dv.mul(8))).to(.uint4).store(0, zero);
        loop.close();
    }
}

const Logit = struct {
    active: Value,
    log2: Value,
};

// Classify non-finite logits using integer bits before doing any arithmetic.
fn finiteLogit(b: *Builder, bits: Value) Logit {
    const exp_mask = b.constant(.uint, 0x7F800000);
    const active = bits.bitAnd(exp_mask).ne(exp_mask);
    const safe = b.ternary(active, bits, b.constant(.uint, 0)).asType(.float);
    const limit = std.math.floatMax(f32) / 4.0;
    return .{ .active = active, .log2 = b.clamp(safe, -limit, limit).mul(log2e) };
}

pub fn loadSinkLog2(b: *Builder, sinks: Value, row: Value) Logit {
    return finiteLogit(b, sinks.to(.uint).load(row));
}

/// A non-finite sink is absent, not an extra term in the softmax.
pub fn sinkState(b: *Builder, sinks: ?Value, row: ?Value) struct { max: Value, sum: Value } {
    if (sinks) |s| {
        const sink = loadSinkLog2(b, s, row.?);
        return .{
            .max = b.ternary(sink.active, sink.log2, b.constant(.float, masked_score)),
            .sum = b.ternary(sink.active, b.constant(.float, 1.0), b.constant(.float, 0.0)),
        };
    }
    return .{ .max = b.constant(.float, masked_score), .sum = b.constant(.float, 0.0) };
}

/// Adds the bias for distances in range. Non-finite biases mask the score.
pub fn addRelativeBias(b: *Builder, score: Value, rel_bias: Value, row: Value, distance: Value, extent: i32) Value {
    const bias = rel_bias.load(row.mul(extent).add(b.clamp(distance, 0, extent - 1))).to(.float);
    const in_range = distance.ge(0).bitAnd(distance.lt(extent));
    const logit = finiteLogit(b, b.ternary(in_range, bias.asType(.uint), b.constant(.uint, 0)));
    return b.ternary(logit.active, score.add(logit.log2), b.constant(.float, masked_score));
}

/// Lane layout for vectorized Q/K/V row access: uses single 128-bit `uint4`
/// transactions for pairs of `vec<scalar, 4>` when `use_vec128` holds
/// (`R == 1` and even `NI`), or `vec<scalar, 4>` otherwise.
pub fn VecRow(comptime scalar: Scalar) type {
    const T4: Type = .vec(scalar, 4);
    const full: metal.LoopOpts = .{ .unroll = .full };
    return struct {
        const Self = @This();
        nl: i32,
        ni: i32,
        use_vec128: bool,
        lane: Value,

        fn forEachRow(self: Self, b: *Builder, row_ptr: Value, ctx: anytype, comptime f: anytype) void {
            if (self.use_vec128) {
                const p = row_ptr.to(.uint4).add(self.lane);
                var pi: i32 = 0;
                while (pi < @divExact(self.ni, 2)) : (pi += 1) {
                    const v4 = p.load(pi * self.nl);
                    f(b, ctx, b.constant(.short, pi * 2), v4.halfAsType(0, T4).to(.float4));
                    f(b, ctx, b.constant(.short, pi * 2 + 1), v4.halfAsType(1, T4).to(.float4));
                }
            } else {
                const p = row_ptr.to(T4).add(self.lane);
                var loop = b.openForOpts(b.constant(.short, 0), self.ni, 1, full);
                {
                    f(b, ctx, loop.iv, p.load(loop.iv.to(.int).mul(self.nl)).to(.float4));
                    loop.close();
                }
            }
        }

        fn forEachSlot(self: Self, b: *Builder, ctx: anytype, comptime f: anytype) void {
            if (self.use_vec128) {
                var pi: i32 = 0;
                while (pi < @divExact(self.ni, 2)) : (pi += 1) {
                    const base = self.lane.to(.int).add(pi * self.nl).mul(2);
                    f(b, ctx, b.constant(.short, pi * 2), base);
                    f(b, ctx, b.constant(.short, pi * 2 + 1), base.add(1));
                }
            } else {
                var loop = b.openForOpts(b.constant(.short, 0), self.ni, 1, full);
                {
                    f(b, ctx, loop.iv, self.lane.to(.int).add(loop.iv.to(.int).mul(self.nl)));
                    loop.close();
                }
            }
        }

        pub fn loadToFloat4(self: Self, b: *Builder, row_ptr: Value, dst: Value) void {
            self.forEachRow(b, row_ptr, dst, struct {
                fn op(_: *Builder, d: Value, slot: Value, val: Value) void {
                    d.store(slot, val);
                }
            }.op);
        }

        pub fn dotWithFloat4(self: Self, b: *Builder, row_ptr: Value, qr: Value) Value {
            const d = b.local(.float, 0.0);
            self.forEachRow(b, row_ptr, .{ .d = d, .qr = qr }, struct {
                fn op(builder: *Builder, c: anytype, slot: Value, val: Value) void {
                    c.d.assign(c.d.add(builder.dot(val, c.qr.load(slot))));
                }
            }.op);
            return d.rvalue();
        }

        pub fn accumWeightedRow(self: Self, b: *Builder, row_ptr: Value, o: Value, w: Value) void {
            self.forEachRow(b, row_ptr, .{ .o = o, .w = w }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, val: Value) void {
                    c.o.store(slot, c.o.load(slot).add(val.mul(c.w)));
                }
            }.op);
        }

        pub fn storeOutput(self: Self, b: *Builder, dst_ptr: Value, o: Value, scale: Value) void {
            self.forEachSlot(b, .{ .dst = dst_ptr, .o = o, .s = scale }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                    c.dst.store(col, c.o.load(slot).mul(c.s).to(T4));
                }
            }.op);
        }

        pub fn storeStrided(self: Self, b: *Builder, dst_f4: Value, o: Value, stride: anytype, offset: Value) void {
            self.forEachSlot(b, .{ .dst = dst_f4, .o = o, .stride = stride, .off = offset }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                    const idx = if (@TypeOf(c.stride) == Value) col.to(.ulong).mul(c.stride).add(c.off) else col.mul(c.stride).add(c.off);
                    c.dst.store(idx, c.o.load(slot));
                }
            }.op);
        }
    };
}

/// The split decode of one bf16 query row by one simdgroup: it attends the
/// chunks of 32 keys `kv_lo / 32 + split`, `+ live`, ... below `kv_len` and
/// stores the normalized row, or with several splits its partial output and
/// (sum, max) for `MergeSplits`.
pub const VecDecode = struct {
    head_dim: i32,
    splits: i32,
    lane: Value,
    split: Value,
    live: Value,
    /// The query row, of `rows`.
    row: Value,
    rows: Value,
    q: Value,
    k: Value,
    v: Value,
    dst: Value,
    /// The kernel arguments, with the logit `scale`.
    args: Value,
    kv_len: Value,
    kv_lo: ?Value = null,
    /// FP32 sink logits by row; with splits, `MergeSplits` adds them.
    sinks: ?Value = null,
    /// BF16 `[rows, bias_extent]` biases of the keys by distance from the
    /// query, which is at `kv_len - 1`.
    rel_bias: ?Value = null,
    bias_extent: i32 = 0,

    /// `keys.chunk(b, ic, kv_len)` runs before the chunk of keys at `ic`, and
    /// `keys.row(b, chunk, base, p, row)` points at key `p`, the chunk's
    /// `row`th, of the K or V `base`.
    pub fn run(d: VecDecode, b: *Builder, keys: anytype) void {
        const D = d.head_dim;
        const D4 = @divExact(D, 4);
        // A K/V row spans NL lanes of NI float4s; a simdgroup reads R rows per step.
        const NL = @min(D4, simd_width);
        const R = @divExact(simd_width, NL);
        const NI = @divExact(D4, NL);
        const C = simd_width;
        const NWG = d.splits;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const vec: VecRow(.bfloat) = .{
            .nl = NL,
            .ni = NI,
            .use_vec128 = R == 1 and @rem(NI, 2) == 0,
            .lane = if (R == 1) d.lane else d.lane.rem(NL),
        };
        const sub = d.lane.div(NL).to(.int);
        const o = b.array(.float4, @intCast(NI));
        var zero_o = b.openForOpts(b.constant(.short, 0), NI, 1, full);
        {
            o.store(zero_o.iv, b.constant(.float4, 0));
            zero_o.close();
        }

        const scale_log2 = d.args.field("scale").mul(log2e);
        // A sink is one more logit with a zero value.
        const sinks = if (NWG == 1) d.sinks else null;
        const sink = sinkState(b, sinks, d.row);
        const S = b.local(.float, sink.sum);
        const M = b.local(.float, sink.max);

        const qr = b.array(.float4, @intCast(NI));
        vec.loadToFloat4(b, d.q.add(d.row.mul(D).mul(2)), qr);

        const ic0 = b.local(.int, if (d.kv_lo) |lo| lo.div(C).add(d.split) else d.split);
        var blocks = b.openLoop(.{});
        {
            const ic = ic0.mul(C);
            var past = b.openIf(ic.ge(d.kv_len));
            {
                blocks.breakLoop();
                past.close();
            }
            const chunk = keys.chunk(b, ic, d.kv_len);

            const s = b.local(.float, 0.0);
            var qk = b.openForOpts(b.constant(.short, 0), @divExact(C, R), 1, full);
            {
                const cc = qk.iv;
                const row = if (R == 1) cc.to(.int) else cc.to(.int).mul(R).add(sub);
                const p = b.min(ic.add(row), d.kv_len.sub(1));
                const dot = vec.dotWithFloat4(b, keys.row(b, chunk, d.k, p, row), qr);
                if (R == 1) {
                    s.assign(b.ternary(d.lane.to(.short).eq(cc), b.simdSum(dot), s.rvalue()));
                } else {
                    var x = dot;
                    var mask: i32 = 1;
                    while (mask < NL) : (mask *= 2) x = x.add(b.simdShuffleXor(x, b.constant(.ushort, mask)));
                    const t = b.simdShuffle(x, d.lane.rem(R).mul(NL));
                    s.assign(b.ternary(d.lane.div(R).to(.short).eq(cc), t, s.rvalue()));
                }
                qk.close();
            }

            const pos = ic.add(d.lane.to(.int));
            var in_kv = pos.lt(d.kv_len);
            if (d.kv_lo) |lo| in_kv = in_kv.bitAnd(pos.ge(lo));
            var logit = s.mul(scale_log2);
            if (d.rel_bias) |bias| logit = addRelativeBias(b, logit, bias, d.row, d.kv_len.sub(1).sub(pos), d.bias_extent);
            const score = b.ternary(in_kv, logit, b.constant(.float, masked_score));

            const m = M.rvalue();
            M.assign(b.simdMax(b.max(m, score)));
            const ms = b.ternary(m.le(masked_score), 0.0, b.fast().exp2(m.sub(M)));
            const vs = b.ternary(score.le(masked_score), 0.0, b.fast().exp2(score.sub(M)));
            S.assign(S.mul(ms).add(b.simdSum(vs)));

            var rescale = b.openForOpts(b.constant(.short, 0), NI, 1, full);
            {
                o.store(rescale.iv, o.load(rescale.iv).mul(ms));
                rescale.close();
            }

            var pv = b.openForOpts(b.constant(.short, 0), @divExact(C, R), 1, full);
            {
                const cc = pv.iv;
                const row = if (R == 1) cc.to(.int) else cc.to(.int).mul(R).add(sub);
                const p = b.min(ic.add(row), d.kv_len.sub(1));
                const w = b.vec(.float4, .{if (R == 1) b.simdBroadcast(vs, cc.to(.ushort)) else b.simdShuffle(vs, row)});
                vec.accumWeightedRow(b, keys.row(b, chunk, d.v, p, row), o, w);
                pv.close();
            }

            blocks.next();
            ic0.assign(ic0.add(d.live));
            blocks.close();
        }

        var mask: i32 = NL;
        while (mask < simd_width) : (mask *= 2) {
            var sum = b.openForOpts(b.constant(.short, 0), NI, 1, full);
            {
                o.store(sum.iv, o.load(sum.iv).add(b.simdShuffleXor(o.load(sum.iv), b.constant(.ushort, mask))));
                sum.close();
            }
        }

        var first_row = if (R > 1) b.openIf(sub.eq(0)) else null;
        if (NWG == 1) {
            const inv_sum = b.ternary(S.eq(0.0), 0.0, b.lift(1.0).div(S));
            vec.storeOutput(b, d.dst.to(.bfloat4).add(d.row.mul(D4)), o, inv_sum);
        } else {
            // [rows][D4][splits] float4 partials, then [rows][splits] (S, M).
            vec.storeStrided(b, d.dst.to(.float4).add(d.row.mul(D4).mul(NWG)), o, NWG, d.split);
            var lane0 = b.openIf(d.lane.eq(0));
            {
                const dst1 = d.dst.to(.float).add(d.rows.mul(D).mul(NWG)).add(d.row.mul(2 * NWG));
                dst1.store(b.lift(2).mul(d.split), S);
                dst1.store(b.lift(2).mul(d.split).add(1), M);
                lane0.close();
            }
        }
        if (first_row) |*scope| scope.close();
    }
};

/// Merges the `VecDecode` partials of `row` of `rows` in `htmp`, of which the
/// first `live` are set, into its float4 `i`, stored to `dst[i]` from lane 0.
pub const MergeSplits = struct {
    htmp: Value,
    rows: Value,
    row: Value,
    i: Value,
    lane: Value,
    live: Value,
    splits: i32,
    head_dim: i32,
    dst: Value,
    /// FP32 sink logits by row.
    sinks: ?Value = null,

    pub fn run(m: MergeSplits, b: *Builder) void {
        const NWG = m.splits;
        if (NWG > 4 * simd_width) std.debug.panic("split reduce: {d} splits, at most {d}", .{ NWG, 4 * simd_width });
        const NP = @divFloor(NWG + simd_width - 1, simd_width);
        const DV = m.head_dim;
        const DV4 = @divExact(DV, 4);
        const full: metal.LoopOpts = .{ .unroll = .full };

        const ss = m.htmp.to(.float).add(m.rows.to(.ulong).mul(DV).mul(NWG)).add(m.row.mul(2 * NWG));
        const Mj = b.array(.float, @intCast(NP));
        const Sj = b.array(.float, @intCast(NP));
        const mx = b.local(.float, masked_score);
        var load = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = load.iv;
            const idx = m.lane.to(.int).add(j.to(.int).mul(simd_width));
            var ok = b.openIfElse(idx.lt(m.live), .{});
            {
                const mj = ss.load(idx.mul(2).add(1));
                Mj.store(j, mj);
                Sj.store(j, ss.load(idx.mul(2)));
                mx.assign(b.max(mx.rvalue(), mj));
                ok.elseBranch();
            }
            {
                Mj.store(j, b.constant(.float, masked_score));
                Sj.store(j, b.constant(.float, 0));
                ok.close();
            }
            load.close();
        }
        const sink = if (m.sinks != null) sinkState(b, m.sinks, m.row) else null;
        const max = if (sink) |x| b.max(b.simdMax(mx.rvalue()), x.max) else b.simdMax(mx.rvalue());
        const sum = b.local(.float, 0.0);
        var weigh = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = weigh.iv;
            Mj.store(j, b.fast().exp2(Mj.load(j).sub(max)));
            sum.assign(sum.add(Sj.load(j).mul(Mj.load(j))));
            weigh.close();
        }
        const S = if (sink) |x| b.simdSum(sum.rvalue()).add(x.sum.mul(b.fast().exp2(x.max.sub(max)))) else b.simdSum(sum.rvalue());
        const inv_sum = b.ternary(S.eq(0.0), 0.0, b.lift(1.0).div(S));

        const htmp4 = m.htmp.to(.float4).add(m.row.mul(DV4).mul(NWG));
        const acc = b.local(.float4, b.constant(.float4, 0));
        var parts = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = parts.iv;
            const idx = m.lane.to(.int).add(j.to(.int).mul(simd_width));
            var ok = b.openIf(idx.lt(m.live));
            {
                acc.assign(acc.add(htmp4.load(m.i.mul(NWG).add(idx)).mul(Mj.load(j))));
                ok.close();
            }
            parts.close();
        }
        const v = b.simdSum(acc.rvalue());
        var lane0 = b.openIf(m.lane.eq(0));
        {
            m.dst.store(m.i, v.mul(inv_sum).to(m.dst.pointer().pointee));
            lane0.close();
        }
    }
};

pub const VecLaunch = struct {
    /// Query heads per threadgroup.
    heads: i32,
    splits: i32,
    splits_per_threadgroup: i32,
};

/// The split decode launch of `rows` query rows over `span` keys, with up to
/// four of the `group` query heads of a KV head per threadgroup. At most 256
/// threads, which every Apple GPU pipeline accepts. Splits past a row's
/// length exit early, so `splits` follows the core and row counts.
pub fn vecLaunch(rows: i32, group: i32, span: i32, cores: i32) VecLaunch {
    var heads: i32 = @min(group, 4);
    while (@rem(group, heads) != 0) heads -= 1;
    const want: i32 = if (rows <= 2 * cores) 128 else 64;
    const chunks = @divFloor(span + 31, 32);
    var splits: i32 = 1;
    while (splits * 2 <= @min(want, chunks)) splits *= 2;
    return .{ .heads = heads, .splits = splits, .splits_per_threadgroup = @min(splits, @divFloor(8, heads)) };
}

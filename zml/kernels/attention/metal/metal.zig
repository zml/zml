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
pub const max_half = 65504.0;
pub const simd_width = 32;

/// Rows of per-token and head inputs: `token * num_heads + head`.
pub const TokenHeads = struct {
    /// The token of the block's first query.
    first: Value,
    num_heads: Value,
    head: Value,
};

/// The keys a block of queries at positions [min_q_pos, max_q_pos] attends:
/// those before `seq_len`, causal and within the sliding window when set.
pub const Bounds = struct {
    seq_len: Value,
    min_q_pos: Value,
    max_q_pos: Value,
    causal: bool,
    sliding_window: ?Value,

    /// The bounds of a `nax.Block` or `steel.Block`.
    pub fn of(blk: anytype) Bounds {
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
/// from the tile's scores: both 0 while every score so far is masked, unless
/// a sink started the maximum.
pub fn onlineMax(b: *Builder, max_score: Value, tile_max: Value, sinked: bool) struct { Value, Value } {
    const prev_max = max_score.rvalue();
    const grown_max = b.max(prev_max, tile_max.rvalue());
    const grew = grown_max.gt(prev_max);
    const was_empty = if (sinked) b.constant(.bool, false) else prev_max.le(masked_score);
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

/// Bounds-checked BF16 relative position bias lookup (0 when out of range).
pub fn loadRelBias(b: *Builder, rel_bias: Value, row_head: Value, distance: Value, extent: Value) Value {
    var in_range = b.openIfElse(distance.ge(0).bitAnd(distance.lt(extent)), .{.float});
    {
        in_range.yieldThen(.{rel_bias.load(row_head.mul(extent.to(.ulong)).add(distance.to(.ulong))).to(.float)});
    }
    {
        in_range.yieldElse(.{b.constant(.float, 0.0)});
    }
    return in_range.results[0];
}

/// The bias `rel_bias[row, distance]` of the key `distance` positions before the
/// query, for distances below `extent`; 0 otherwise.
pub fn relativeBias(b: *Builder, rel_bias: Value, row: Value, distance: Value, extent: i32) Value {
    const bias = rel_bias.load(row.mul(extent).add(b.clamp(distance, 0, extent - 1))).to(.float);
    return b.ternary(distance.ge(0).bitAnd(distance.lt(extent)), bias, b.constant(.float, 0));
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
                    f(b, ctx, b.constant(.short, pi * 2), b.vec(.uint2, .{ v4.x(), v4.y() }).asType(T4).to(.float4));
                    f(b, ctx, b.constant(.short, pi * 2 + 1), b.vec(.uint2, .{ v4.z(), v4.w() }).asType(T4).to(.float4));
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

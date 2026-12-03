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

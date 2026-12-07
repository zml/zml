//! The lane layout NAX and Steel fragments share: lane `l` of a simdgroup
//! holds row `(l >> 2 & 4) | (l >> 1 & 3)` of each 8-row block, and the 4
//! lanes holding a row differ in lane bits 0 and 3.

const std = @import("std");

const builder = @import("builder.zig");
const Builder = builder.Builder;
const Value = builder.Value;

/// Per-lane base coordinates in a fragment whose lanes hold `elem_cols`
/// contiguous columns, and the reductions over the lanes of a row.
pub fn Coord(comptime elem_cols: comptime_int) type {
    comptime {
        if (elem_cols <= 0 or !std.math.isPowerOfTwo(elem_cols))
            @compileError("dsl/metal/fragment: Coord elem_cols must be a positive power of two");
    }
    return struct {
        /// Row in `[0..7]`.
        row: Value,
        /// Base column, a multiple of `elem_cols`.
        col: Value,

        /// The coordinates of `lane` (`thread_index_in_simdgroup`).
        pub fn compute(b: *Builder, lane: Value) @This() {
            const l = b.convert(lane, .uint);
            const qid = l.shr(2);
            return .{
                .row = qid.bitAnd(4).bitOr(l.shr(1).bitAnd(3)).to(.int),
                .col = qid.bitAnd(2).bitOr(l.bitAnd(1)).shl(std.math.log2(elem_cols)).to(.int),
            };
        }

        /// `x` reduced over the 4 lanes holding the same row.
        pub fn rowReduce(b: *Builder, comptime op: Reduction, x: Value) Value {
            var r = x.rvalue();
            inline for (.{ 1, 8 }) |mask| r = op.apply(b, r, b.simdShuffleXor(r, b.constant(.ushort, mask)));
            return r;
        }
    };
}

pub const Reduction = enum {
    max,
    sum,

    pub fn apply(op: Reduction, b: *Builder, x: Value, y: Value) Value {
        return switch (op) {
            .max => b.max(x, y),
            .sum => x.add(y),
        };
    }
};

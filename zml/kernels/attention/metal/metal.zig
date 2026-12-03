//! The bodies the Metal flash and paged attention kernels share. Each kernel
//! locates its query block and K/V rows; the body attends.

const metal = @import("zml/core").kernel.metal;

const Builder = metal.Builder;
const Value = metal.Value;

pub const nax = @import("nax.zig");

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

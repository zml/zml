//! Hardware capabilities and launch limits for Metal compute kernels running
//! under ZML's XLA plugin (`libzml_metal.dylib`).
//!
//! Plugin semantics shaping this API:
//! - Dynamic threadgroup memory requests are rounded up to 16 bytes by XLA;
//!   `max_threadgroup_memory_bytes` is already floored to that granularity.
//! - Dispatch grids are encoded as `.i32` attributes in `ops.metal`, capping
//!   each grid axis at `maxInt(i32)`.

const std = @import("std");

const Capabilities = @This();

/// Owned copy of `MTLArchitecture.name` (e.g. `"applegpu_g16s"`).
arch: Arch,
/// Effective GPU core count for sizing dispatch grids.
gpu_core_count: u32,
/// Maximum bytes of threadgroup memory, shared by static and dynamic allocations.
max_threadgroup_memory_bytes: u32,
/// Whether Apple Neural Accelerator (NAX) matrix operations are available.
has_nax: bool,

// Apple Silicon GPU architectural constants invariant across Apple7–10.
// https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
pub const simd_width: u32 = 32;

/// Dynamic threadgroup memory allocations are rounded up to 16 bytes.
pub const threadgroup_memory_allocation_bytes: u32 = 16;

/// Maximum threads per threadgroup across Apple Silicon compute pipelines
/// (individual pipelines with high register pressure can be lower).
pub const max_threads_per_threadgroup: u32 = 1024;

/// Metal compute argument table holds 31 buffer slots (`[[buffer(0..30)]]`),
/// shared across tensor buffers and `setBytes` constants.
pub const max_buffer_arguments: u32 = 31;

/// Metal `setBytes` inline constant buffer ceiling (4 KiB).
pub const max_inline_constant_bytes: u32 = 4096;

/// Owned inline storage for Metal's `MTLArchitecture.name` string.
/// Keeping the raw name avoids blocking bring-up on new Apple Silicon SKUs
/// while avoiding speculative prefix-to-family mapping (e.g. `g15p` is Apple8
/// A16 whereas `g15g/s/c/d` is Apple9 M3).
pub const Arch = struct {
    pub const max_name_len: usize = 64;

    buf: [max_name_len]u8,
    len: u8,

    pub fn fromName(text: []const u8) ?Arch {
        if (text.len == 0 or text.len > max_name_len) return null;
        var out: Arch = .{
            .buf = @splat(0),
            .len = @intCast(text.len),
        };
        @memcpy(out.buf[0..text.len], text);
        return out;
    }

    /// Borrow a slice into `self.buf`. Caller must hold `self` by address
    /// (do not call on a temporary by-value copy).
    pub fn slice(self: *const Arch) []const u8 {
        return self.buf[0..self.len];
    }

    /// Case-insensitive comparison for Metal architecture names.
    pub fn eql(self: Arch, other: Arch) bool {
        return std.ascii.eqlIgnoreCase(self.buf[0..self.len], other.buf[0..other.len]);
    }

    pub fn format(self: Arch, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.writeAll(self.buf[0..self.len]);
    }
};

/// Metal compute dispatch launch bounds. Accepts `[3]u32` to match
/// `kernel.metal.Kernel.CallOpts`, and bounds each grid axis to `maxInt(i32)`
/// to match `ops.metal` `.i32` attribute encoding.
pub fn supportsLaunchDimensions(_: Capabilities, dims: struct { grid: [3]u32, threadgroup: [3]u32 }) bool {
    const max_axis: u32 = std.math.maxInt(i32);
    var threads: u64 = 1;
    for (dims.grid, dims.threadgroup) |grid, threadgroup| {
        if (grid == 0 or grid > max_axis or threadgroup == 0 or threadgroup > max_threads_per_threadgroup) return false;
        threads = std.math.mul(u64, threads, threadgroup) catch return false;
        if (threads > max_threads_per_threadgroup) return false;
    }
    return true;
}

/// Compares `arch` case-insensitively (ignoring trailing bytes past `arch.len`)
/// and all remaining capability fields by value. Callers holding
/// `metal.Capabilities` directly should use `.eql()` rather than `std.meta.eql`.
pub fn eql(self: Capabilities, other: Capabilities) bool {
    if (!self.arch.eql(other.arch)) return false;
    inline for (@typeInfo(Capabilities).@"struct".field_names) |name| {
        if (comptime std.mem.eql(u8, name, "arch")) continue;
        if (!std.meta.eql(@field(self, name), @field(other, name))) return false;
    }
    return true;
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

test "Metal Capabilities own arch name, compare case-insensitively and enforce launch dimensions" {
    const g16s = Arch.fromName("applegpu_g16s").?;
    const g16s_upper = Arch.fromName("APPLEGPU_G16S").?;
    try std.testing.expectEqualStrings("applegpu_g16s", g16s.slice());
    try std.testing.expect(g16s.eql(g16s_upper));
    try std.testing.expect(!g16s.eql(Arch.fromName("applegpu_g17s").?));
    try std.testing.expectEqual(@as(?Arch, null), Arch.fromName(""));
    var too_long: [Arch.max_name_len + 1]u8 = undefined;
    @memset(&too_long, 'a');
    try std.testing.expectEqual(@as(?Arch, null), Arch.fromName(&too_long));

    const caps: Capabilities = .{
        .arch = g16s,
        .gpu_core_count = 40,
        .max_threadgroup_memory_bytes = 32 * 1024,
        .has_nax = false,
    };
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .threadgroup = .{ 32, 32, 1 } }));
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ std.math.maxInt(i32), 1, 1 }, .threadgroup = .{ 1024, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 0, 1, 1 }, .threadgroup = .{ 32, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .threadgroup = .{ 0, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .threadgroup = .{ 32, 33, 1 } }));
    // Values > maxInt(i32) would wrap negative when ops.metal encodes .i32 attributes.
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ @as(u32, std.math.maxInt(i32)) + 1, 1, 1 }, .threadgroup = .{ 32, 1, 1 } }));

    var upper = caps;
    upper.arch = g16s_upper;
    upper.arch.buf[upper.arch.len] = 'z';
    try std.testing.expect(caps.eql(upper));
    upper.gpu_core_count = 32;
    try std.testing.expect(!caps.eql(upper));
}

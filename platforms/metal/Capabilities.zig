const std = @import("std");

const Capabilities = @This();

/// Owned copy of `MTLArchitecture.name` (e.g. `"applegpu_g16s"`).
arch: Arch,
limits: Limits,

/// Owned inline storage for Metal's `MTLArchitecture.name` string.
/// Keeping the raw name avoids blocking bring-up on new Apple Silicon SKUs
/// while avoiding speculative prefix-to-family mapping (e.g. `g15p` is Apple8
/// A16 whereas `g15g/s/c/d` is Apple9 M3).
pub const Arch = struct {
    pub const max_name_len = 64;

    buf: [max_name_len]u8 = @splat(0),
    len: u8 = 0,

    pub fn fromName(text: []const u8) ?Arch {
        if (text.len == 0 or text.len > max_name_len) return null;
        var out: Arch = .{};
        @memcpy(out.buf[0..text.len], text);
        out.len = @intCast(text.len);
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

    // Apple Silicon GPU architectural constants invariant across Apple7–10.
    // https://developer.apple.com/metal/Metal-Feature-Set-Tables.pdf
    pub fn simdWidth(_: Arch) u32 {
        return 32;
    }

    /// Dynamic threadgroup memory allocations are rounded up to 16 bytes.
    pub fn threadgroupMemoryAllocationBytes(_: Arch) u32 {
        return 16;
    }

    /// Maximum threads per threadgroup across Apple Silicon compute pipelines
    /// (individual pipelines with high register pressure can be lower).
    pub fn maxThreadsPerThreadgroup(_: Arch) u32 {
        return 1024;
    }

    /// Metal compute argument table holds 31 buffer slots (`[[buffer(0..30)]]`),
    /// shared across tensor buffers and `setBytes` constants.
    pub fn maxBufferArguments(_: Arch) u32 {
        return 31;
    }

    /// Metal `setBytes` inline constant buffer ceiling (4 KiB).
    pub fn maxInlineConstantBytes(_: Arch) u32 {
        return 4096;
    }
};

pub const Limits = struct {
    /// Effective GPU core count for sizing dispatch grids.
    gpuCoreCount: u32,
    /// Maximum bytes of threadgroup memory, shared by static and dynamic allocations.
    maxThreadgroupMemoryBytes: u32,
    /// Whether Apple Neural Accelerator (NAX) matrix operations are available.
    hasNax: bool,
};

/// Metal compute dispatch launch bounds; grid axes are bounded by `maxInt(i32)`.
pub fn supportsLaunchDimensions(self: Capabilities, dims: struct { grid: [3]u32, threadgroup: [3]u32 }) bool {
    const max_axis: u32 = std.math.maxInt(i32);
    const max_threads = self.arch.maxThreadsPerThreadgroup();
    var threads: u64 = 1;
    for (dims.grid, dims.threadgroup) |grid, threadgroup| {
        if (grid == 0 or grid > max_axis or threadgroup == 0 or threadgroup > max_threads) return false;
        threads = std.math.mul(u64, threads, threadgroup) catch return false;
        if (threads > max_threads) return false;
    }
    return true;
}

pub fn eql(self: Capabilities, other: Capabilities) bool {
    return self.arch.eql(other.arch) and std.meta.eql(self.limits, other.limits);
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

test "Metal arch owns name, compares case-insensitively and enforces launch dimensions" {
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
        .limits = .{ .gpuCoreCount = 40, .maxThreadgroupMemoryBytes = 32 * 1024, .hasNax = false },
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
    upper.limits.gpuCoreCount = 32;
    try std.testing.expect(!caps.eql(upper));
}

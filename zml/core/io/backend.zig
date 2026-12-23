//! The seam between the loader's front end and its backends: the byte
//! runs of a load's parts (`Lattice`).
const std = @import("std");

const constants = @import("zml/constants");

const safetensors = @import("../safetensors.zig");

/// The bytes of `source` that `lattice` moves: its source offsets relative
/// to the tensor's data, its destination offsets into the destination's
/// logical bytes, the row-major bytes of its packed shape before the
/// sharding splits them.
pub const LoadPart = struct {
    source: *const safetensors.Tensor,
    lattice: Lattice,

    /// The whole of `source`, at the start of the destination.
    pub fn whole(source: *const safetensors.Tensor) LoadPart {
        return .{ .source = source, .lattice = .{ .width = source.byteSize() } };
    }
};

/// The most dimensions a part repeats over: `Source` gives each axis at
/// most two.
pub const max_part_dims = 2 * constants.MAX_RANK;

/// A part's byte moves: the run of `width` bytes at `src_offset` and
/// `dst_offset`, and, for a strided part, one more for every index of
/// `dims` (outermost first), each offset moved by the index times its
/// strides. A zero source stride repeats the same bytes. Runs are numbered
/// row-major over `dims`.
pub const Lattice = struct {
    src_offset: u64 = 0,
    dst_offset: u64 = 0,
    width: u64,
    /// Empty for one contiguous run.
    dims: []const Dim = &.{},

    /// A step of the runs: `count` of them, each moving the source and
    /// destination offsets by their strides.
    pub const Dim = struct {
        count: u64,
        src_stride: u64,
        dst_stride: u64,
    };

    pub const Run = struct { src: u64, dst: u64 };

    pub fn runs(self: Lattice) u64 {
        var n: u64 = 1;
        for (self.dims) |d| n *= d.count;
        return n;
    }

    pub fn at(self: Lattice, index: u64) Run {
        var rest = index;
        var run: Run = .{ .src = self.src_offset, .dst = self.dst_offset };
        var d = self.dims.len;
        while (d > 0) {
            d -= 1;
            const i = rest % self.dims[d].count;
            rest /= self.dims[d].count;
            run.src += i * self.dims[d].src_stride;
            run.dst += i * self.dims[d].dst_stride;
        }
        return run;
    }

    /// The source and destination bytes the runs span from their first
    /// offsets, null when a count is zero or the bounds overflow.
    pub fn spans(self: Lattice) ?struct { src: u64, dst: u64 } {
        var src = self.width;
        var dst = self.width;
        for (self.dims) |d| {
            if (d.count == 0) return null;
            src = std.math.add(u64, std.math.mul(u64, d.count - 1, d.src_stride) catch return null, src) catch return null;
            dst = std.math.add(u64, std.math.mul(u64, d.count - 1, d.dst_stride) catch return null, dst) catch return null;
        }
        return .{ .src = src, .dst = dst };
    }

    /// Whether each dimension steps past everything inside it on the
    /// destination side: runs land in index order without overlapping.
    /// Needs `spans` not null.
    fn dstOrdered(self: Lattice) bool {
        var extent = self.width;
        var d = self.dims.len;
        while (d > 0) {
            d -= 1;
            if (self.dims[d].count < 2) continue;
            if (self.dims[d].dst_stride < extent) return false;
            extent += (self.dims[d].count - 1) * self.dims[d].dst_stride;
        }
        return true;
    }

    /// Runs `first` to `end` (exclusive), in index order, without a
    /// division per run.
    pub const Cursor = struct {
        lattice: Lattice,
        index: u64,
        end: u64,
        counters: [max_part_dims]u64,
        run: Run,

        pub fn init(lattice: Lattice, range: struct { first: u64, end: u64 }) Cursor {
            std.debug.assert(lattice.dims.len <= max_part_dims);
            var cursor: Cursor = .{
                .lattice = lattice,
                .index = range.first,
                .end = range.end,
                .counters = undefined,
                .run = lattice.at(range.first),
            };
            var rest = range.first;
            var d = lattice.dims.len;
            while (d > 0) {
                d -= 1;
                cursor.counters[d] = rest % lattice.dims[d].count;
                rest /= lattice.dims[d].count;
            }
            return cursor;
        }

        pub fn next(self: *Cursor) ?Run {
            if (self.index >= self.end) return null;
            const current = self.run;
            self.index += 1;
            if (self.index < self.end) {
                const dims = self.lattice.dims;
                var d = dims.len;
                while (d > 0) {
                    d -= 1;
                    self.counters[d] += 1;
                    self.run.src +%= dims[d].src_stride;
                    self.run.dst +%= dims[d].dst_stride;
                    if (self.counters[d] < dims[d].count) break;
                    self.counters[d] = 0;
                    self.run.src -%= dims[d].count * dims[d].src_stride;
                    self.run.dst -%= dims[d].count * dims[d].dst_stride;
                }
            }
            return current;
        }
    };

    /// Copies runs `first` to `end` (exclusive): the `width` bytes at
    /// `source_base + run.src` to `target_base + run.dst`, both bases being the
    /// addresses the offsets count from (wrapping).
    pub fn copyRuns(self: Lattice, args: struct {
        first: u64,
        end: u64,
        source_base: usize,
        target_base: usize,
    }) void {
        // The copies below take the target first, as `@memcpy` does.
        const first, const end = .{ args.first, args.end };
        const dst, const src = .{ args.target_base, args.source_base };
        if (first >= end) return;
        const width: usize = @intCast(self.width);
        var cursor: Cursor = .init(self, .{ .first = first, .end = end });
        while (cursor.next()) |run| {
            @memcpy(@as([*]u8, @ptrFromInt(dst +% run.dst))[0..width], @as([*]const u8, @ptrFromInt(src +% run.src))[0..width]);
        }
    }
};

/// A random lattice whose runs land in order (`Lattice.dstOrdered`), its
/// source strides anything, zero (a broadcast) included.
fn randomLattice(random: std.Random, dims: []Lattice.Dim) Lattice {
    const width = random.intRangeAtMost(u64, 1, 17);
    var extent = width;
    var d = dims.len;
    while (d > 0) {
        d -= 1;
        dims[d] = .{
            .count = random.intRangeAtMost(u64, 1, 5),
            .src_stride = random.intRangeAtMost(u64, 0, 40),
            .dst_stride = extent + random.intRangeAtMost(u64, 0, 3) * random.intRangeAtMost(u64, 0, 4),
        };
        extent = dims[d].dst_stride * (dims[d].count - 1) + extent;
    }
    return .{ .src_offset = random.intRangeAtMost(u64, 0, 9), .dst_offset = random.intRangeAtMost(u64, 0, 9), .width = width, .dims = dims };
}

test "the cursor walks a range's runs where at places them, and copyRuns copies them" {
    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const random = prng.random();
    var source: [4096]u8 = undefined;
    for (&source, 0..) |*byte, i| byte.* = @truncate(i * 7 + 1);
    var expected: [4096]u8 = undefined;
    var actual: [4096]u8 = undefined;
    var dims_buffer: [5]Lattice.Dim = undefined;
    for (0..2000) |_| {
        const lattice = randomLattice(random, dims_buffer[0..random.intRangeAtMost(usize, 0, dims_buffer.len)]);
        const spans = lattice.spans().?;
        if (lattice.src_offset + spans.src > source.len or lattice.dst_offset + spans.dst > expected.len) continue;
        try std.testing.expect(lattice.dstOrdered());
        const runs = lattice.runs();
        const first = random.uintAtMost(u64, runs);
        const end = random.intRangeAtMost(u64, first, runs);
        @memset(&expected, 0);
        @memset(&actual, 0);
        var cursor: Lattice.Cursor = .init(lattice, .{ .first = first, .end = end });
        for (first..end) |index| {
            const run = lattice.at(index);
            try std.testing.expectEqual(run, cursor.next().?);
            const width: usize = @intCast(lattice.width);
            @memcpy(expected[@intCast(run.dst)..][0..width], source[@intCast(run.src)..][0..width]);
        }
        try std.testing.expectEqual(null, cursor.next());
        lattice.copyRuns(.{
            .first = first,
            .end = end,
            .source_base = @intFromPtr(&source),
            .target_base = @intFromPtr(&actual),
        });
        try std.testing.expectEqualSlices(u8, &expected, &actual);
    }
}

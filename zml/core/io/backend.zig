//! The seam between the front end (loader.zig) and its backends: the
//! `LoadSpec` contract they trust, its parts' byte runs (`Lattice`), the
//! source request size (`requestSize`), shared source-file handle caching
//! (`LazyOnce`, `SourceSlots`), which backend a platform takes
//! (`loadsDirect`), and which memory kinds a backend delivers into
//! (`Backend.supportsMemory`).
const std = @import("std");

const VFS = @import("vfs");
const constants = @import("zml/constants");

const Buffer = @import("../buffer.zig").Buffer;
const Platform = @import("../platform.zig").Platform;
const safetensors = @import("../safetensors.zig");
const Shape = @import("../shape.zig").Shape;
const buffered_loader = @import("buffered_loader.zig");
const direct_loader = @import("direct_loader.zig");
const dma_calibration = @import("dma_calibration.zig");
const Memory = @import("TensorStore.zig").Memory;

/// The largest source request, and so the largest DMA block: a request is
/// a whole number of blocks, at least one.
pub const max_read_request_size: usize = 32 * 1024 * 1024;

/// The source request for DMA blocks of `block_size`: the read chunk
/// rounded up to whole blocks, one block at least. Null unless the block is
/// a nonzero multiple of `alignment` (`readAlignment`: reads land in
/// blocks), and the request is at most `max_read_request_size` and, with an
/// alignment, longer than two units, so a read widened by a unit at each
/// end fits. `zml.io.Loader.init` refuses options for which a block
/// calibration may select has none.
pub fn requestSize(args: struct { read_chunk_size: usize, block_size: usize, alignment: usize }) ?usize {
    if (args.block_size == 0 or args.block_size % @max(args.alignment, 1) != 0) return null;
    // Bounded before the rounding, which then cannot overflow.
    const least = @max(args.read_chunk_size, args.block_size);
    if (least > max_read_request_size) return null;
    const request = std.mem.alignForwardAnyAlign(usize, least, args.block_size);
    if (request > max_read_request_size) return null;
    if (args.alignment != 0 and request <= 2 * args.alignment) return null;
    return request;
}

/// What the direct backend widens the reads of a file read directly to:
/// the VFS's alignment when `io` is a VFS and `direct_io` is not `off`, else
/// 0, every read exact. The VFS decides per local file whether it is read
/// directly (`VFS.useDirectIo`).
pub fn readAlignment(io: std.Io, direct_io: VFS.DirectIo) usize {
    if (direct_io == .off or VFS.fromIo(io) == null) return 0;
    return VFS.direct_io_alignment;
}

/// `zml.io.Loader.Options` as `zml.io.Loader.init` checked them, the
/// checkpoint resolved to its VFS backend's read hints and the read width to
/// its default. See `zml.io.Loader.Options` for each field.
pub const Options = struct {
    read_parallelism: usize,
    read_hints: VFS.ReadHints,
    dma_block_size: ?usize = null,
    direct_io: VFS.DirectIo,
    /// The loader's checkpoint (loader.zig, `Loader.Options.checkpoint`)
    /// when it is local and the VFS may read it direct (`readAlignment` is
    /// not 0), else null; owned by the loader's set-up task. The direct
    /// backend predicts from it how the checkpoint's files read, places its
    /// arenas for that, and reads each of those files as predicted
    /// (`direct_loader.Loader.create`); it keeps nothing of the path.
    checkpoint: ?[]const u8 = null,

    /// The blocks calibration may select: `dma_block_size`, else
    /// `dma_calibration.default_block_sizes`.
    pub fn dmaBlockSizes(self: *const Options) []const usize {
        return if (self.dma_block_size) |*block_size| block_size[0..1] else &dma_calibration.default_block_sizes;
    }
};

/// One destination, its caller-owned output and the source ranges that fill
/// it, as the front end checked them (`checkParts`, `Backend.stridedRead`):
/// backends trust them.
/// Everything a spec names (its parts, their dimensions, the sources, the
/// output) stays alive until its await; backends borrow it.
pub const LoadSpec = struct {
    /// The destination's global shape, which the output buffer keeps. Its
    /// sharding places the bytes on the devices; a shape without a mesh is
    /// replicated over every device (`Platform.placedShape`).
    shape: Shape,
    /// Where the bytes go, from the source's `TensorStore` binding. The
    /// front end only submits kinds `Backend.supportsMemory` accepts, and a
    /// host kind only with contiguous parts (`Lattice.dims` empty).
    memory: Memory,
    /// Written whole once the destination's buffers exist, and not touched
    /// before: a failure leaves it as it was or holding those buffers.
    output: *Buffer,
    /// What fills the destination's logical bytes, in ascending, disjoint
    /// destination order; every byte no part covers is zero.
    parts: []const LoadPart,
};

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
        return ordered(self.dims, self.width, .dst, false);
    }

    /// Whether the source runs come in index order without overlapping,
    /// gaps allowed: the runs of an index range lie between the first's
    /// start and the last's end. Needs `spans` not null.
    pub fn srcOrdered(self: Lattice) bool {
        return ordered(self.dims, self.width, .src, false);
    }

    /// Whether the source runs are back to back in index order: an index
    /// range reads one contiguous source range, each byte once. Needs
    /// `spans` not null.
    pub fn srcTiled(self: Lattice) bool {
        return ordered(self.dims, self.width, .src, true);
    }

    /// Whether each dimension steps past everything inside it on `side`,
    /// exactly with `exact`. The extents it sums are bounded by `spans`.
    fn ordered(dims: []const Dim, width: u64, comptime side: enum { src, dst }, exact: bool) bool {
        var extent = width;
        var d = dims.len;
        while (d > 0) {
            d -= 1;
            if (dims[d].count < 2) continue;
            const stride = if (side == .src) dims[d].src_stride else dims[d].dst_stride;
            if (if (exact) stride != extent else stride < extent) return false;
            extent += (dims[d].count - 1) * stride;
        }
        return true;
    }

    /// The first run, in index order, that ends after destination offset
    /// `offset`; `runs()` when none does. Needs a lattice `checkParts`
    /// accepted (`dstOrdered`).
    pub fn firstEndingAfter(self: Lattice, offset: u64) u64 {
        var low: u64 = 0;
        var high = self.runs();
        while (low < high) {
            const middle = low + (high - low) / 2;
            if (self.at(middle).dst + self.width > offset) high = middle else low = middle + 1;
        }
        return low;
    }

    /// The first run that starts at destination offset `offset` or later;
    /// `runs()` when none does. Needs a lattice `checkParts` accepted
    /// (`dstOrdered`).
    pub fn firstStartingFrom(self: Lattice, offset: u64) u64 {
        var low: u64 = 0;
        var high = self.runs();
        while (low < high) {
            const middle = low + (high - low) / 2;
            if (self.at(middle).dst >= offset) high = middle else low = middle + 1;
        }
        return low;
    }

    /// The destination bytes covered by runs `[args.first, args.end)` clipped
    /// to `[args.clip_start, args.clip_end)`. Callers that already bisected
    /// `first`/`end` use this directly to avoid repeating both binary searches.
    pub fn coveredInWindow(self: Lattice, args: struct {
        first: u64,
        end: u64,
        clip_start: u64,
        clip_end: u64,
    }) u64 {
        if (args.first >= args.end) return 0;
        var covered = (args.end - args.first) * self.width;
        const head = self.at(args.first).dst;
        if (head < args.clip_start) covered -= args.clip_start - head;
        const tail = self.at(args.end - 1).dst + self.width;
        if (tail > args.clip_end) covered -= tail - args.clip_end;
        return covered;
    }

    /// The destination bytes of the runs inside `[range.start, range.end)`.
    fn coveredIn(self: Lattice, range: struct { start: u64, end: u64 }) u64 {
        return self.coveredInWindow(.{
            .first = self.firstEndingAfter(range.start),
            .end = self.firstStartingFrom(range.end),
            .clip_start = range.start,
            .clip_end = range.end,
        });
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
    /// addresses the offsets count from (wrapping). Whole rows of the two
    /// innermost dimensions go through nested loops, and a run of 1, 2, 4,
    /// 8 or 16 bytes is one load and one store: a swizzle's 4-byte runs
    /// cost a few cycles each instead of a cursor step and a `memcpy`.
    pub fn copyRuns(self: Lattice, args: struct {
        first: u64,
        end: u64,
        source_base: usize,
        target_base: usize,
    }) void {
        // The copies below take the target first, as `@memcpy` does.
        const range: CopyRange = .{
            .first = args.first,
            .end = args.end,
            .dst = args.target_base,
            .src = args.source_base,
        };
        switch (self.width) {
            inline 1, 2, 4, 8, 16 => |width| self.copyRunsOf(width, range),
            else => self.copyRunsOf(0, range),
        }
    }

    const CopyRange = struct { first: u64, end: u64, dst: usize, src: usize };
    const CopySpan = struct { len: u64, dst: usize, src: usize };

    /// `copyRuns` for runs of `width` bytes, or of `self.width` when zero.
    fn copyRunsOf(self: Lattice, comptime width: usize, args: CopyRange) void {
        if (args.first >= args.end) return;
        const inner = self.dims[self.dims.len - @min(self.dims.len, 2) ..];
        var row: u64 = 1;
        for (inner) |d| row *= d.count;
        const rows_start = std.math.divCeil(u64, args.first, row) catch
            @panic("Lattice.copyRuns expects dimensions of nonzero counts, as checkParts ensures");
        const rows_end = args.end / row;
        if (rows_start >= rows_end) return self.copyEach(width, args);
        self.copyEach(width, .{ .first = args.first, .end = rows_start * row, .dst = args.dst, .src = args.src });
        const outer: Lattice = .{ .src_offset = self.src_offset, .dst_offset = self.dst_offset, .width = self.width, .dims = self.dims[0 .. self.dims.len - inner.len] };
        var rows: Cursor = .init(outer, .{ .first = rows_start, .end = rows_end });
        while (rows.next()) |start| {
            const row_dst = args.dst +% start.dst;
            const row_src = args.src +% start.src;
            switch (inner.len) {
                0 => copyRun(width, .{ .len = self.width, .dst = row_dst, .src = row_src }),
                1 => copyLine(width, inner[0], .{ .len = self.width, .dst = row_dst, .src = row_src }),
                else => {
                    var line_dst = row_dst;
                    var line_src = row_src;
                    for (0..inner[0].count) |_| {
                        copyLine(width, inner[1], .{ .len = self.width, .dst = line_dst, .src = line_src });
                        line_dst +%= inner[0].dst_stride;
                        line_src +%= inner[0].src_stride;
                    }
                },
            }
        }
        self.copyEach(width, .{ .first = rows_end * row, .end = args.end, .dst = args.dst, .src = args.src });
    }

    fn copyEach(self: Lattice, comptime width: usize, args: CopyRange) void {
        if (args.first >= args.end) return;
        var cursor: Cursor = .init(self, .{ .first = args.first, .end = args.end });
        while (cursor.next()) |run| copyRun(width, .{ .len = self.width, .dst = args.dst +% run.dst, .src = args.src +% run.src });
    }

    inline fn copyLine(comptime width: usize, d: Dim, args: CopySpan) void {
        var to = args.dst;
        var from = args.src;
        for (0..d.count) |_| {
            copyRun(width, .{ .len = args.len, .dst = to, .src = from });
            to +%= d.dst_stride;
            from +%= d.src_stride;
        }
    }

    inline fn copyRun(comptime width: usize, args: CopySpan) void {
        if (width == 0) {
            const n: usize = @intCast(args.len);
            @memcpy(@as([*]u8, @ptrFromInt(args.dst))[0..n], @as([*]const u8, @ptrFromInt(args.src))[0..n]);
        } else {
            const Word = @Int(.unsigned, 8 * width);
            @as(*align(1) Word, @ptrFromInt(args.dst)).* = @as(*align(1) const Word, @ptrFromInt(args.src)).*;
        }
    }
};

/// Whether `parts` keep the `LoadSpec` contract for a destination of
/// `destination_bytes`: there is at least one, each is non-empty and inside
/// its source and the destination, and they come in ascending destination
/// order, each starting at or after the previous contiguous part's end or
/// strided part's start. Each part's bytes end in their file at least
/// `VFS.direct_io_alignment` below `maxInt(u64)`, so a read of them widened
/// to the alignment does not overflow. Strided parts must land in index
/// order (`Lattice.dstOrdered`); interleaving ones are only checked against
/// each other by the bytes they cover together, since only `Source` makes
/// them, disjoint by construction.
pub fn checkParts(parts: []const LoadPart, destination_bytes: u64) bool {
    if (parts.len == 0) return false;
    var floor: u64 = 0;
    var covered: u64 = 0;
    for (parts) |part| {
        const lattice = part.lattice;
        if (lattice.width == 0 or lattice.dims.len > max_part_dims) return false;
        const spans = lattice.spans() orelse return false;
        if (!lattice.dstOrdered()) return false;
        const source_end = std.math.add(u64, lattice.src_offset, spans.src) catch return false;
        const file_end = std.math.add(u64, part.source.offset, source_end) catch return false;
        const end = std.math.add(u64, lattice.dst_offset, spans.dst) catch return false;
        if (source_end > part.source.byteSize() or file_end > std.math.maxInt(u64) - VFS.direct_io_alignment) return false;
        if (end > destination_bytes or lattice.dst_offset < floor) return false;
        floor = if (lattice.dims.len == 0) end else lattice.dst_offset;
        covered +|= lattice.runs() * lattice.width;
    }
    return covered <= destination_bytes;
}

/// Whether `platform` loads through the direct backend. Transfer-manager
/// support and host pinning are independent. CPU implements byte-range
/// transfers from ordinary pages but not DmaMap, so it shares coalescing
/// and bounded blocks without DMA support. The whole-tensor buffered path
/// has neither: on one B70, interleaved HF Qwen3.5-4B loads took 10.9 to
/// 16.3 s direct against about 48 s buffered. Furiosa stages in its
/// plugin's `.host_pinned` buffers (SDK dma-buf memory, which the SDK
/// transfers without pinning pages per request). TPU, neuron and metal
/// stay buffered until their transfer path is checked on hardware.
pub fn loadsDirect(platform: *const Platform) bool {
    return switch (platform.target) {
        .cuda, .rocm, .oneapi, .cpu, .furiosa => true,
        .tpu, .neuron, .metal => false,
    };
}

/// Bytes per device, by `platform.devices` index: `Platform.init` refuses
/// more devices than it holds.
pub const DeviceBytes = [Platform.MAX_NUM_DEVICES]u64;

/// The transfer implementation selected for the platform (`loadsDirect`).
pub const Backend = union(enum) {
    direct: *direct_loader.Loader,
    buffered: *buffered_loader.Loader,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform_: *const Platform,
        opts: Options,
    ) !Backend {
        return if (loadsDirect(platform_))
            .{ .direct = try direct_loader.Loader.create(allocator, io, platform_, opts) }
        else
            .{ .buffered = try buffered_loader.Loader.create(allocator, io, platform_, opts) };
    }

    /// Publishes `specs`, and completes one item of `progress` per spec.
    /// Fails with what the backend detected in the files, host memory and
    /// PJRT, logged there (a plain allocation failure is `OutOfMemory`,
    /// unlogged).
    pub fn submit(self: Backend, specs: []const LoadSpec, progress: std.Progress.Node) !Submission {
        return switch (self) {
            inline else => |loader, tag| @unionInit(Submission, @tagName(tag), try loader.submit(specs, progress)),
        };
    }

    fn platform(self: Backend) *const Platform {
        return switch (self) {
            inline else => |loader| loader.platform,
        };
    }

    /// `read`, the source bytes every job of `part` reads whole, widened to
    /// its file's alignment (0 when its jobs read only their own range:
    /// source runs back to back, a contiguous part included), and `limit`,
    /// the most one read takes: the front end refuses a part whose `read`
    /// passes `limit`. Needs `checkParts`. The direct backend's limit is its
    /// smallest read, whichever block calibration picks: the checkpoint's
    /// read chunk (8 MiB locally) rounded up to whole blocks of the smallest
    /// it may pick, 8 MiB or a pinned `dma_block_size`
    /// (`direct_loader.Loader.stridedRead`); the buffered backend reads any
    /// part.
    pub fn stridedRead(self: Backend, part: LoadPart) StridedRead {
        return switch (self) {
            .direct => |loader| loader.stridedRead(part),
            .buffered => .{ .read = 0, .limit = std.math.maxInt(u64) },
        };
    }

    pub const StridedRead = struct { read: u64, limit: u64 };

    /// Whether this backend can deliver into `kind`. The buffered backend
    /// takes only `.default`; the direct one also takes `.host_pinned` when
    /// every device has a pinned host memory space (CPU's plugin resolves
    /// every kind to its one memory space), and `.host_mapped` when
    /// `Platform.supportsHostMapped()` holds.
    pub fn supportsMemory(self: Backend, kind: Memory) bool {
        return switch (kind) {
            .default => true,
            .host_pinned => switch (self) {
                .direct => |loader| for (loader.platform.devices) |*device| {
                    if (device.memory(.host_pinned) == null) break false;
                } else true,
                .buffered => false,
            },
            .host_mapped => self.platform().supportsHostMapped() and switch (self) {
                .direct => true,
                .buffered => false,
            },
        };
    }

    /// Device bytes of the sealed submissions not allocated yet, per
    /// `platform.devices` index; null when this backend does not count its
    /// allocations (the buffered one).
    pub fn unallocatedBytes(self: Backend) ?DeviceBytes {
        return switch (self) {
            .direct => |loader| loader.unallocatedBytes(),
            .buffered => null,
        };
    }

    /// Waits for and retires `submission`, which this backend published.
    /// Its batch is dangling afterwards.
    pub fn await(self: Backend, submission: Submission) !void {
        return switch (self) {
            inline else => |loader, tag| loader.awaitBatch(@field(submission, @tagName(tag))),
        };
    }

    /// Fails the backend unless it already failed: queued work is dropped,
    /// work in flight drains, and every later await returns the first error.
    pub fn abort(self: Backend) void {
        switch (self) {
            inline else => |loader| loader.abort(),
        }
    }

    pub fn destroy(self: Backend) void {
        switch (self) {
            inline else => |loader| loader.destroy(),
        }
    }
};

/// A published batch of the backend that published it.
pub const Submission = union(enum) {
    direct: *direct_loader.Batch,
    buffered: *buffered_loader.Batch,
};

/// A value initialized at most once by whichever task touches it first,
/// with the initializer that task passes. Concurrent callers wait on the
/// event; a failed initialization keeps its error code and re-materializes
/// the same error for every later caller.
pub fn LazyOnce(comptime T: type) type {
    return struct {
        const Self = @This();
        const Status = enum(u8) {
            uninitialized,
            initializing,
            ready,
            failed,
        };

        value: T = undefined,
        status: std.atomic.Value(Status) = .init(.uninitialized),
        error_code: std.atomic.Value(@Int(.unsigned, @bitSizeOf(anyerror))) = .init(0),
        initialized: std.Io.Event = .unset,

        /// The error set of `initFn`, which returns `T`.
        fn InitError(comptime initFn: anytype) type {
            return @typeInfo(@typeInfo(@TypeOf(initFn)).@"fn".return_type.?).error_union.error_set;
        }

        pub fn ensure(self: *Self, io: std.Io, comptime initFn: anytype, args: std.meta.ArgsTuple(@TypeOf(initFn))) InitError(initFn)!*T {
            while (true) switch (self.status.load(.acquire)) {
                .uninitialized => {
                    if (self.status.cmpxchgStrong(.uninitialized, .initializing, .acq_rel, .acquire) != null) continue;
                    self.value = @call(.auto, initFn, args) catch |err| {
                        self.error_code.store(@intFromError(err), .release);
                        self.status.store(.failed, .release);
                        self.initialized.set(io);
                        return err;
                    };
                    self.status.store(.ready, .release);
                    self.initialized.set(io);
                    return &self.value;
                },
                .initializing => self.initialized.waitUncancelable(io),
                .ready => return &self.value,
                .failed => return @errorCast(@errorFromInt(self.error_code.load(.acquire))),
            };
        }

        /// The value when initialization has completed successfully.
        pub fn readyValue(self: *Self) ?*T {
            return if (self.status.load(.acquire) == .ready) &self.value else null;
        }
    };
}

/// One cached source file opened at most once via `LazyOnce`, closed when
/// `SourceSlots.deinit` destroys the table.
pub const SourceSlot = struct {
    uri: []const u8,
    file: LazyOnce(std.Io.File) = .{},
    /// The file's read alignment once the direct planner decided it
    /// (`Planner.Reads`): 0 when it is read exact.
    alignment: ?usize = null,

    pub fn ensure(self: *SourceSlot, io: std.Io) std.Io.File.OpenError!std.Io.File {
        const file = try self.file.ensure(io, std.Io.Dir.openFile, .{ .cwd(), io, self.uri, .{ .mode = .read_only } });
        return file.*;
    }

    pub fn deinit(self: *SourceSlot, io: std.Io) void {
        if (self.file.readyValue()) |file| file.close(io);
    }
};

/// Thread-safe cache of open source handles keyed by `file_uri`.
///
/// The mutex guards ONLY map lookup and insertion, and is released before
/// `SourceSlot.ensure` opens the file: concurrent tasks targeting different
/// URIs open in parallel without blocking each other, while concurrent tasks
/// targeting the same URI coalesce behind a single `LazyOnce` open.
pub const SourceSlots = struct {
    mutex: std.Io.Mutex = .init,
    slots: std.StringHashMapUnmanaged(*SourceSlot) = .empty,

    pub fn getOrCreate(self: *SourceSlots, allocator: std.mem.Allocator, io: std.Io, uri: []const u8) std.mem.Allocator.Error!*SourceSlot {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.slots.get(uri)) |slot| return slot;
        const owned = try allocator.dupe(u8, uri);
        errdefer allocator.free(owned);
        const slot = try allocator.create(SourceSlot);
        errdefer allocator.destroy(slot);
        slot.* = .{ .uri = owned };
        try self.slots.putNoClobber(allocator, owned, slot);
        return slot;
    }

    pub fn open(self: *SourceSlots, allocator: std.mem.Allocator, io: std.Io, uri: []const u8) (std.mem.Allocator.Error || std.Io.File.OpenError)!std.Io.File {
        const slot = try self.getOrCreate(allocator, io, uri);
        return slot.ensure(io);
    }

    pub fn deinit(self: *SourceSlots, allocator: std.mem.Allocator, io: std.Io) void {
        var it = self.slots.valueIterator();
        while (it.next()) |slot| {
            slot.*.deinit(io);
            allocator.free(slot.*.uri);
            allocator.destroy(slot.*);
        }
        self.slots.deinit(allocator);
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
        var lattice = randomLattice(random, dims_buffer[0..random.intRangeAtMost(usize, 0, dims_buffer.len)]);
        // The widths `copyRuns` moves as one word, and others; a wider run
        // may overlap its neighbours, which no part does.
        if (random.boolean()) lattice.width = ([_]u64{ 1, 2, 4, 8, 16 })[random.uintLessThan(usize, 5)];
        const spans = lattice.spans().?;
        if (lattice.src_offset + spans.src > source.len or lattice.dst_offset + spans.dst > expected.len or !lattice.dstOrdered()) continue;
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

test "Lattice binary search and coveredIn match a run-by-run oracle" {
    var prng: std.Random.DefaultPrng = .init(0x7a11_ce);
    const random = prng.random();
    var dims_buffer: [4]Lattice.Dim = undefined;
    for (0..300) |_| {
        const lattice = randomLattice(random, dims_buffer[0..random.intRangeAtMost(usize, 0, dims_buffer.len)]);
        const spans = lattice.spans().?;
        const dst_limit = lattice.dst_offset + spans.dst + 5;
        const start = random.uintAtMost(u64, dst_limit);
        const end = random.intRangeAtMost(u64, start, dst_limit);

        const runs = lattice.runs();
        var oracle_first: u64 = runs;
        var oracle_end: u64 = runs;
        var oracle_covered: u64 = 0;
        for (0..runs) |i| {
            const run = lattice.at(i);
            const run_start = run.dst;
            const run_end = run.dst + lattice.width;
            if (oracle_first == runs and run_end > start) oracle_first = i;
            if (oracle_end == runs and run_start >= end) oracle_end = i;
            const lo = @max(run_start, start);
            const hi = @min(run_end, end);
            if (hi > lo) oracle_covered += hi - lo;
        }
        try std.testing.expectEqual(oracle_first, lattice.firstEndingAfter(start));
        try std.testing.expectEqual(oracle_end, lattice.firstStartingFrom(end));
        try std.testing.expectEqual(oracle_covered, lattice.coveredIn(.{ .start = start, .end = end }));
    }
}

test "checkParts refuses parts outside their source or destination, out of order or overlapping" {
    // A source of 16 bytes into a destination of 32.
    const source: safetensors.Tensor = .{ .file_uri = "memory", .name = "s", .shape = .init(.{16}, .u8), .offset = 0 };
    // Sixteen bytes ending at the largest file offset a read widened to the
    // alignment can reach, and one byte later.
    const last: safetensors.Tensor = .{ .file_uri = "memory", .name = "s", .shape = .init(.{16}, .u8), .offset = std.math.maxInt(u64) - VFS.direct_io_alignment - 16 };
    const past_last: safetensors.Tensor = .{ .file_uri = "memory", .name = "s", .shape = .init(.{16}, .u8), .offset = last.offset + 1 };
    // Runs of 4 bytes, every other 4 bytes of the destination.
    const every_other: []const Lattice.Dim = &.{.{ .count = 4, .src_stride = 4, .dst_stride = 8 }};
    const refused = [_][]const LoadPart{
        &.{},
        &.{.{ .source = &source, .lattice = .{ .width = 0 } }},
        // Past the source, past the destination, an overflow, and past the
        // largest file offset.
        &.{.{ .source = &source, .lattice = .{ .src_offset = 8, .width = 9 } }},
        &.{.{ .source = &source, .lattice = .{ .dst_offset = 24, .width = 9 } }},
        &.{.{ .source = &source, .lattice = .{ .src_offset = std.math.maxInt(u64), .width = 1 } }},
        &.{.whole(&past_last)},
        // Overlapping, and descending.
        &.{ .{ .source = &source, .lattice = .{ .width = 8 } }, .{ .source = &source, .lattice = .{ .dst_offset = 4, .width = 8 } } },
        &.{ .{ .source = &source, .lattice = .{ .dst_offset = 8, .width = 4 } }, .{ .source = &source, .lattice = .{ .width = 4 } } },
        // Strided: runs that overlap on the destination, a dimension of no
        // step, strides whose span overflows, past the source, past the
        // destination, and descending.
        &.{.{ .source = &source, .lattice = .{ .width = 4, .dims = &.{.{ .count = 2, .src_stride = 4, .dst_stride = 2 }} } }},
        &.{.{ .source = &source, .lattice = .{ .width = 4, .dims = &.{.{ .count = 0, .src_stride = 4, .dst_stride = 8 }} } }},
        &.{.{ .source = &source, .lattice = .{ .width = 4, .dims = &.{.{ .count = 1 << 40, .src_stride = 0, .dst_stride = 1 << 40 }} } }},
        &.{.{ .source = &source, .lattice = .{ .src_offset = 4, .width = 4, .dims = every_other } }},
        &.{.{ .source = &source, .lattice = .{ .dst_offset = 8, .width = 4, .dims = every_other } }},
        &.{ .{ .source = &source, .lattice = .{ .dst_offset = 4, .width = 4, .dims = every_other } }, .{ .source = &source, .lattice = .{ .width = 4, .dims = every_other } } },
        // Interleaving strided parts that cover more than the destination,
        // and contiguous parts overlapping beside a strided one.
        &.{ .{ .source = &source, .lattice = .{ .width = 4, .dims = every_other } }, .{ .source = &source, .lattice = .{ .width = 4, .dims = every_other } }, .{ .source = &source, .lattice = .{ .dst_offset = 4, .width = 4, .dims = every_other } } },
        &.{ .{ .source = &source, .lattice = .{ .width = 8 } }, .{ .source = &source, .lattice = .{ .dst_offset = 4, .width = 8 } }, .{ .source = &source, .lattice = .{ .dst_offset = 16, .width = 4, .dims = &.{.{ .count = 2, .src_stride = 4, .dst_stride = 8 }} } } },
    };
    for (refused) |parts| try std.testing.expect(!checkParts(parts, 32));
    const accepted = [_][]const LoadPart{
        // Back to back.
        &.{ .{ .source = &source, .lattice = .{ .width = 16 } }, .{ .source = &source, .lattice = .{ .dst_offset = 16, .width = 16 } } },
        // Two strided parts interleaving their runs.
        &.{ .{ .source = &source, .lattice = .{ .width = 4, .dims = every_other } }, .{ .source = &source, .lattice = .{ .dst_offset = 4, .width = 4, .dims = every_other } } },
        // A contiguous part, then a strided one.
        &.{ .{ .source = &source, .lattice = .{ .width = 8 } }, .{ .source = &source, .lattice = .{ .dst_offset = 8, .width = 4, .dims = &.{.{ .count = 2, .src_stride = 4, .dst_stride = 8 }} } } },
        // A broadcast: one source run repeated over the destination.
        &.{.{ .source = &source, .lattice = .{ .width = 8, .dims = &.{.{ .count = 4, .src_stride = 0, .dst_stride = 8 }} } }},
        // Ending at the largest file offset.
        &.{.whole(&last)},
    };
    for (accepted) |parts| try std.testing.expect(checkParts(parts, 32));
}

test "SourceSlots opens each URI once across concurrent callers and caches failures" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const created = try tmp.dir.createFile(io, "shard.bin", .{ .read = true });
    defer created.close(io);
    try created.writePositionalAll(io, "abcdefgh", 0);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = path_buf[0..try created.realPath(io, &path_buf)];

    var slots: SourceSlots = .{};
    defer slots.deinit(allocator, io);

    const f1 = try slots.open(allocator, io, path);
    const f2 = try slots.open(allocator, io, path);
    try std.testing.expectEqual(f1.handle, f2.handle);
    try std.testing.expectEqual(@as(usize, 1), slots.slots.count());

    var missing_buf: [std.fs.max_path_bytes]u8 = undefined;
    const missing = try std.fmt.bufPrint(&missing_buf, "{s}.missing", .{path});
    try std.testing.expectError(error.FileNotFound, slots.open(allocator, io, missing));
    try std.testing.expectError(error.FileNotFound, slots.open(allocator, io, missing));
}

test "requestSize rounds the read chunk up to whole blocks of whole alignment units" {
    const mib: usize = 1 << 20;
    // One block at least, the chunk rounded up to whole blocks, and a
    // rounded request past the largest refused.
    try std.testing.expectEqual(16 * mib, requestSize(.{ .read_chunk_size = 8 * mib, .block_size = 16 * mib, .alignment = 4096 }));
    try std.testing.expectEqual(9 * mib, requestSize(.{ .read_chunk_size = 8 * mib, .block_size = 3 * mib, .alignment = 4096 }));
    try std.testing.expectEqual(null, requestSize(.{ .read_chunk_size = 32 * mib, .block_size = 24 * mib, .alignment = 0 }));
    // Without an alignment any nonzero block; with one, only its multiples.
    try std.testing.expectEqual(8 * mib + 2048, requestSize(.{ .read_chunk_size = 8 * mib, .block_size = 8 * mib + 2048, .alignment = 0 }));
    try std.testing.expectEqual(null, requestSize(.{ .read_chunk_size = 8 * mib, .block_size = 8 * mib + 2048, .alignment = 4096 }));
    try std.testing.expectEqual(null, requestSize(.{ .read_chunk_size = 8 * mib, .block_size = 0, .alignment = 0 }));
    // A request of two alignment units cannot hold a read widened at both
    // ends.
    try std.testing.expectEqual(null, requestSize(.{ .read_chunk_size = 4096, .block_size = 8192, .alignment = 4096 }));
    try std.testing.expectEqual(3 * 4096, requestSize(.{ .read_chunk_size = 4096, .block_size = 3 * 4096, .alignment = 4096 }));
}

test "the options pin a DMA block or leave calibration its candidates, and only a VFS widens reads" {
    const pinned: Options = .{ .read_parallelism = 1, .read_hints = .local, .dma_block_size = 4 << 20, .direct_io = .auto };
    try std.testing.expectEqualSlices(usize, &.{4 << 20}, pinned.dmaBlockSizes());
    const calibrated: Options = .{ .read_parallelism = 1, .read_hints = .local, .direct_io = .auto };
    try std.testing.expectEqualSlices(usize, &dma_calibration.default_block_sizes, calibrated.dmaBlockSizes());

    var filesystem = try VFS.init(std.testing.allocator, std.testing.io);
    defer filesystem.deinit();
    try std.testing.expectEqual(VFS.direct_io_alignment, readAlignment(filesystem.io(), .auto));
    try std.testing.expectEqual(0, readAlignment(filesystem.io(), .off));
    try std.testing.expectEqual(0, readAlignment(std.testing.io, .on));
}

test "LazyOnce preserves its finite error across repeated callers" {
    const Context = struct {
        fn init(calls: *usize) error{FileNotFound}!u32 {
            calls.* += 1;
            return error.FileNotFound;
        }
    };
    var once: LazyOnce(u32) = .{};
    var calls: usize = 0;
    try std.testing.expectError(error.FileNotFound, once.ensure(std.testing.io, Context.init, .{&calls}));
    try std.testing.expectError(error.FileNotFound, once.ensure(std.testing.io, Context.init, .{&calls}));
    try std.testing.expectEqual(@as(usize, 1), calls);
}

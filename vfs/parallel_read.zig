const std = @import("std");

const stdx = @import("stdx");

pub const InitOpts = struct {
    chunk_size: usize,
    num_workers: usize,
    queue_capacity: usize,
    max_retries: usize,
    retry_initial_delay: std.Io.Duration,
    retry_max_delay: std.Io.Duration,
};

pub const Status = union(enum) {
    success,
    retry_after: ?std.Io.Duration,

    pub fn retry() Status {
        return .{ .retry_after = null };
    }
};

pub const BatchState = struct {
    pending: std.atomic.Value(u32),
    err: std.atomic.Value(u16) = .init(0),

    pub fn failed(batch: *BatchState) bool {
        return batch.err.load(.acquire) != 0;
    }

    pub fn fail(batch: *BatchState, err: anyerror) void {
        _ = batch.err.cmpxchgStrong(0, @intFromError(err), .release, .monotonic);
    }

    pub fn anyError(batch: *BatchState) ?anyerror {
        const err = batch.err.load(.acquire);
        return if (err == 0) null else @errorFromInt(err);
    }

    pub fn completeOne(batch: *BatchState, io: std.Io) void {
        const previous = batch.pending.fetchSub(1, .release);
        std.debug.assert(previous > 0);
        if (previous == 1) io.futexWake(u32, &batch.pending.raw, 1);
    }

    pub fn waitUncancelable(batch: *BatchState, io: std.Io) void {
        while (true) {
            const pending = batch.pending.load(.acquire);
            if (pending == 0) return;
            io.futexWaitUncancelable(u32, &batch.pending.raw, pending);
        }
    }
};

pub fn Pool(comptime Job: type) type {
    return struct {
        const Self = @This();

        group: std.Io.Group = .init,
        job_queue: std.Io.Queue(Job),
        queue_buf: []Job,
        client: *std.http.Client,
        chunk_size: usize,
        max_retries: usize,
        retry_initial_delay: std.Io.Duration,
        retry_max_delay: std.Io.Duration,

        pub fn init(self: *Self, allocator: std.mem.Allocator, io: std.Io, client: *std.http.Client, opts: InitOpts) !void {
            stdx.debug.assert(opts.num_workers > 0, "Pool must have at least one worker", .{});
            stdx.debug.assert(opts.chunk_size > 0, "Pool must have a positive download chunk size", .{});
            stdx.debug.assert(opts.queue_capacity > 0, "Pool must have a positive queue capacity", .{});
            stdx.debug.assert(opts.retry_initial_delay.nanoseconds >= 0, "Pool retry initial delay must not be negative", .{});
            stdx.debug.assert(opts.retry_max_delay.nanoseconds >= 0, "Pool retry max delay must not be negative", .{});
            stdx.debug.assert(opts.retry_max_delay.nanoseconds >= opts.retry_initial_delay.nanoseconds, "Pool retry max delay must be at least the initial delay", .{});

            const queue_buf = try allocator.alloc(Job, opts.queue_capacity);
            errdefer allocator.free(queue_buf);

            self.* = .{
                .client = client,
                .chunk_size = opts.chunk_size,
                .max_retries = opts.max_retries,
                .retry_initial_delay = opts.retry_initial_delay,
                .retry_max_delay = opts.retry_max_delay,
                .job_queue = .init(queue_buf),
                .queue_buf = queue_buf,
            };
            errdefer {
                self.job_queue.close(io);
                self.group.cancel(io);
            }

            for (0..opts.num_workers) |_| {
                try self.group.concurrent(io, worker, .{ self, io });
            }
        }

        pub fn deinit(self: *Self, allocator: std.mem.Allocator, io: std.Io) void {
            self.job_queue.close(io);
            self.group.cancel(io);

            allocator.free(self.queue_buf);
        }

        pub fn runBatch(self: *Self, io: std.Io, state: *BatchState, jobs: []const Job) !void {
            std.debug.assert(state.pending.load(.monotonic) == jobs.len);

            var enqueued: usize = 0;
            var enqueue_err: ?anyerror = null;
            while (enqueued < jobs.len) {
                const n = self.job_queue.put(io, jobs[enqueued..], jobs.len - enqueued) catch |err| {
                    enqueue_err = err;
                    break;
                };
                enqueued += n;
            }

            if (enqueue_err) |err| {
                state.fail(err);
                const unenqueued: u32 = @intCast(jobs.len - enqueued);
                if (unenqueued > 0) {
                    const prev = state.pending.fetchSub(unenqueued, .acq_rel);
                    std.debug.assert(prev >= unenqueued);
                }
            }

            state.waitUncancelable(io);

            if (enqueue_err) |err| return err;
            if (state.anyError()) |err| return err;
        }

        fn worker(pool: *Self, io: std.Io) std.Io.Cancelable!void {
            var seed: u64 = undefined;
            io.random(@ptrCast(&seed));
            var prng: std.Random.DefaultPrng = .init(seed);

            while (true) {
                const job = pool.job_queue.getOneUncancelable(io) catch break;

                var attempt: usize = 0;
                while (true) {
                    if (job.batch.state.failed()) break;
                    io.checkCancel() catch |err| {
                        job.batch.state.fail(err);
                        break;
                    };
                    const status = job.perform(pool.client) catch |err| {
                        job.batch.state.fail(err);
                        break;
                    };

                    switch (status) {
                        .success => break,
                        .retry_after => |duration| {
                            if (attempt >= pool.max_retries) {
                                job.batch.state.fail(error.RetriesExhausted);
                                break;
                            }

                            io.sleep(duration orelse pool.backoffDuration(prng.random(), attempt), .awake) catch |err| {
                                job.batch.state.fail(err);
                                break;
                            };

                            attempt += 1;
                        },
                    }
                }

                job.batch.state.completeOne(io);
            }
        }

        fn backoffDuration(pool: *const Self, rand: std.Random, attempt: usize) std.Io.Duration {
            // FullJitter algorithm
            const max_delay_ns: i96 = @min(
                pool.retry_max_delay.toNanoseconds(),
                pool.retry_initial_delay.toNanoseconds() *| (@as(i96, 1) << @as(u7, @intCast(@min(attempt, std.math.maxInt(u7))))),
            );
            const delay_ns = rand.intRangeAtMost(i96, 0, max_delay_ns);
            return .fromNanoseconds(delay_ns);
        }
    };
}

pub const ContentRange = struct {
    start: u64,
    end: u64,
    total: u64,
};

/// Content-Range syntax:
/// - <unit> <range>/<size>
/// - <unit> <range>/*
/// - <unit> */<size>
///
/// A range has the format <range-start>-<range-end>.
pub fn parseContentRange(value: []const u8) ?ContentRange {
    const unit, const rest = std.mem.cutScalar(u8, value, ' ') orelse return null;
    if (!std.ascii.eqlIgnoreCase(unit, "bytes")) return null;
    const range, const total_str = std.mem.cutScalar(u8, rest, '/') orelse return null;
    const start_str, const end_str = std.mem.cutScalar(u8, range, '-') orelse return null;

    const start = std.fmt.parseInt(u64, start_str, 10) catch return null;
    const end = std.fmt.parseInt(u64, end_str, 10) catch return null;
    const total = std.fmt.parseInt(u64, total_str, 10) catch return null;
    if (start > end or end >= total) return null;

    return .{ .start = start, .end = end, .total = total };
}

pub fn contentRangeFromHead(head: *const std.http.Client.Response.Head) error{InvalidContentRange}!?ContentRange {
    var it = head.iterateHeaders();
    while (it.next()) |header| {
        if (std.ascii.eqlIgnoreCase(header.name, "Content-Range")) {
            return parseContentRange(header.value) orelse error.InvalidContentRange;
        }
    }
    return null;
}

pub fn readSize(file_size: u64, offset: u64, data: []const []u8) usize {
    if (offset >= file_size) return 0;

    var requested: usize = 0;
    for (data) |buf| requested += buf.len;
    return @intCast(@min(file_size - offset, requested));
}

pub fn readChunk(
    reader: *std.Io.Reader,
    content_range: ?ContentRange,
    file_offset: u64,
    data: []const []u8,
    chunk_offset: usize,
    chunk_len: usize,
) !void {
    if (content_range) |cr| {
        if (cr.start > file_offset) return error.InvalidContentRange;
        if (cr.start < file_offset) {
            try reader.discardAll(file_offset - cr.start);
        }
    }

    var remaining = chunk_len;
    var skip = chunk_offset;

    for (data) |buf| {
        if (skip >= buf.len) {
            skip -= buf.len;
            continue;
        }

        const destination = buf[skip..][0..@min(remaining, buf.len - skip)];
        try reader.readSliceAll(destination);
        remaining -= destination.len;
        if (remaining == 0) break;
        skip = 0;
    }
}

test parseContentRange {
    try std.testing.expectEqual(
        ContentRange{ .start = 0, .end = 9, .total = 100 },
        parseContentRange("bytes 0-9/100").?,
    );
    try std.testing.expectEqual(@as(?ContentRange, null), parseContentRange("bytes */100"));
    try std.testing.expectEqual(@as(?ContentRange, null), parseContentRange("x-bytes 0/100"));
    try std.testing.expectEqual(@as(?ContentRange, null), parseContentRange("bytes -/100"));
    try std.testing.expectEqual(@as(?ContentRange, null), parseContentRange("bytes 10-0/100"));
    try std.testing.expectEqual(@as(?ContentRange, null), parseContentRange("bytes 0-100/100"));
    try std.testing.expectEqual(@as(?ContentRange, null), parseContentRange(""));
    try std.testing.expectEqual(@as(?ContentRange, null), parseContentRange("bytes0-15/60"));
}

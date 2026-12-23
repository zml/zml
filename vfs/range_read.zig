//! The Range specifics of a governed request: the `Range` header, the
//! `Content-Range` validation, file-size verification, and the scatter into
//! the caller's buffers. Everything else (the hold, the retries, the
//! classification) is in `request.zig`.

const std = @import("std");

const request = @import("request.zig");

const ContentRange = struct {
    start: u64,
    end: u64,
    total: u64,
};

/// The backend's part of one GET: the URI, the authorization value and up to
/// `max_extra_headers` headers. The loop appends `Range`. Every slice must
/// stay valid until the attempt completes, so hooks write into storage that
/// outlives the call (the backend's per-read context).
pub const PreparedRequest = struct {
    uri: std.Uri,
    authorization: std.http.Client.Request.Headers.Value = .default,
    extra_headers: []const std.http.Header = &.{},
};

const max_extra_headers = 4;

/// One range read: what identifies it, whether it follows a redirect, and
/// the bytes it asks for.
pub const RangeSpec = struct {
    request: request.RequestSpec,
    /// The object stores and a resolved download URL never redirect a
    /// read; a plain HTTP server may.
    redirects: request.Redirects,
    /// Filled in order, up to the end of the object.
    data: []const []u8,
    offset: u64,
    /// The object's size, which bounds the request and is verified against
    /// the server's `Content-Range` total (206) or `Content-Length` (200).
    file_size: u64,
};

/// The `prepare` of a request that is the same on every attempt: a plain
/// GET of `uri`.
pub fn static(uri: *const std.Uri, _: request.Attempt, _: std.http.Header) anyerror!PreparedRequest {
    return .{ .uri = uri.* };
}

/// One `GET` with `Range: bytes=offset-(offset+size-1)` per attempt through
/// the governed loop, where `size` is what `spec.data` holds of the
/// `spec.file_size` bytes past `spec.offset`; nothing is sent when it is 0.
/// `prepare` is called once per attempt: S3's SigV4 signature covers the
/// `Range` header and a timestamp, a bearer token may have expired during a
/// hold, and a signed download URL may need re-resolving after a 403.
/// The caller holds its read slot through every retry, hold and sleep;
/// backend-local parallel readers would multiply the caller's width and
/// defeat its memory bounds.
pub fn performRangeRead(
    governor: *request.Governor,
    spec: RangeSpec,
    context: anytype,
    comptime prepare: fn (@TypeOf(context), request.Attempt, std.http.Header) anyerror!PreparedRequest,
) !usize {
    const size = readSize(spec);
    if (size == 0) return 0;

    const RangeRead = struct {
        context: @TypeOf(context),
        redirects: request.Redirects,
        range: std.http.Header,
        data: []const []u8,
        offset: u64,
        file_size: u64,
        size: usize,
        current: request.Attempt = undefined,

        fn attempt(self: *@This(), current: request.Attempt) anyerror!request.Outcome(void) {
            self.current = current;
            const prepared = try prepare(self.context, current, self.range);
            if (prepared.extra_headers.len > max_extra_headers) @panic("performRangeRead: prepare returned more than max_extra_headers headers");
            var headers: [max_extra_headers + 1]std.http.Header = undefined;
            @memcpy(headers[0..prepared.extra_headers.len], prepared.extra_headers);
            headers[prepared.extra_headers.len] = self.range;
            return request.exchange(void, current, prepared.uri, .{
                .authorization = prepared.authorization,
                .extra_headers = headers[0 .. prepared.extra_headers.len + 1],
                .redirects = self.redirects,
            }, self, consume);
        }

        fn consume(self: *@This(), res: *std.http.Client.Response) anyerror!void {
            // The head bytes are released when the body reader is taken.
            const content_range = try contentRange(res.head);
            const content_length = res.head.content_length;
            var discarded: u64 = 0;
            // Also when the body ends early: the retry drops the same prefix again.
            defer self.current.governor.recordDiscard(self.current.spec.target, discarded);
            return readResponse(res.reader(&.{}), .{
                .status = res.head.status,
                .content_range = content_range,
                .content_length = content_length,
                .file_size = self.file_size,
                .offset = self.offset,
                .data = self.data,
                .read_size = self.size,
                .progress = self.current.progress,
                .discarded = &discarded,
            });
        }
    };

    var range_buffer: [64]u8 = undefined;
    var state: RangeRead = .{
        .context = context,
        .redirects = spec.redirects,
        .range = .{
            .name = "Range",
            .value = std.fmt.bufPrint(
                &range_buffer,
                "bytes={d}-{d}",
                .{ spec.offset, spec.offset + @as(u64, @intCast(size - 1)) },
            ) catch unreachable,
        },
        .data = spec.data,
        .offset = spec.offset,
        .file_size = spec.file_size,
        .size = size,
    };
    try request.perform(void, governor, spec.request, &state, RangeRead.attempt);
    governor.stats.recordSuccess(size);
    return size;
}

/// Parses `Content-Range` if present. Returns `error.InvalidContentRange`
/// when a `Content-Range` header is present but malformed (even on `200 OK`).
fn contentRange(head: std.http.Client.Response.Head) error{InvalidContentRange}!?ContentRange {
    var it = head.iterateHeaders();
    while (it.next()) |header| {
        if (std.ascii.eqlIgnoreCase(header.name, "Content-Range")) {
            return parseContentRange(header.value) orelse return error.InvalidContentRange;
        }
    }
    return null;
}

fn parseContentRange(value: []const u8) ?ContentRange {
    const prefix = "bytes ";
    if (value.len < prefix.len or !std.ascii.eqlIgnoreCase(value[0..prefix.len], prefix)) return null;
    const range_and_total = value[prefix.len..];
    const dash = std.mem.indexOfScalar(u8, range_and_total, '-') orelse return null;
    const slash = dash + 1 + (std.mem.indexOfScalar(u8, range_and_total[dash + 1 ..], '/') orelse return null);
    if (dash == 0 or slash == dash + 1 or slash + 1 == range_and_total.len) return null;
    if (std.mem.indexOfScalar(u8, range_and_total[slash + 1 ..], '/') != null) return null;

    const result: ContentRange = .{
        .start = std.fmt.parseInt(u64, range_and_total[0..dash], 10) catch return null,
        .end = std.fmt.parseInt(u64, range_and_total[dash + 1 .. slash], 10) catch return null,
        .total = std.fmt.parseInt(u64, range_and_total[slash + 1 ..], 10) catch return null,
    };
    if (result.end < result.start or result.end >= result.total) return null;
    return result;
}

fn readSize(spec: RangeSpec) usize {
    if (spec.offset >= spec.file_size) return 0;

    var requested: usize = 0;
    for (spec.data) |buf| requested +|= buf.len;
    return @intCast(@min(spec.file_size - spec.offset, requested));
}

/// Validates the response against the requested range and known file size,
/// discards the prefix of a `200` that ignored `Range`, then scatters
/// `read_size` bytes, counting what it receives in `progress` and what it
/// discards in `discarded`.
fn readResponse(reader: *std.Io.Reader, args: struct {
    status: std.http.Status,
    content_range: ?ContentRange,
    content_length: ?u64,
    file_size: u64,
    offset: u64,
    data: []const []u8,
    read_size: usize,
    progress: *std.atomic.Value(u64),
    discarded: *u64,
}) !void {
    std.debug.assert(args.read_size != 0);

    const response_start = switch (args.status) {
        .partial_content => blk: {
            const cr = args.content_range orelse return error.InvalidContentRange;
            if (cr.total != args.file_size) return error.FileSizeChanged;
            const requested_end = std.math.add(u64, args.offset, args.read_size - 1) catch return error.InvalidContentRange;
            if (cr.start > args.offset or cr.end < requested_end) return error.InvalidContentRange;
            break :blk cr.start;
        },
        .ok => blk: {
            if (args.content_length) |len| {
                if (len != args.file_size) return error.FileSizeChanged;
            }
            break :blk 0;
        },
        else => return error.UnexpectedStatus,
    };

    var skip = args.offset - response_start;
    while (skip != 0) {
        const len = @min(skip, progress_slice);
        try reader.discardAll(len);
        _ = args.progress.fetchAdd(len, .monotonic);
        args.discarded.* += len;
        skip -= len;
    }
    try readScatter(reader, args.data, args.read_size, args.progress);
}

/// Bytes read between two progress counts.
const progress_slice = 1 << 20;

fn readScatter(reader: *std.Io.Reader, data: []const []u8, len: usize, progress: *std.atomic.Value(u64)) !void {
    var remaining = len;
    for (data) |buf| {
        var destination = buf[0..@min(remaining, buf.len)];
        remaining -= destination.len;
        while (destination.len != 0) {
            const slice = destination[0..@min(destination.len, progress_slice)];
            try reader.readSliceAll(slice);
            _ = progress.fetchAdd(slice.len, .monotonic);
            destination = destination[slice.len..];
        }
    }
    if (remaining != 0) return error.UnexpectedEndOfOutput;
}

test "Content-Range parsing is strict" {
    try std.testing.expectEqual(
        ContentRange{ .start = 2, .end = 9, .total = 10 },
        parseContentRange("bytes 2-9/10").?,
    );
    try std.testing.expectEqual(
        ContentRange{ .start = 2, .end = 9, .total = 10 },
        parseContentRange("ByTeS 2-9/10").?,
    );
    try std.testing.expect(parseContentRange("items 2-9/10") == null);
    try std.testing.expect(parseContentRange("bytes 2-9/*") == null);
    try std.testing.expect(parseContentRange("bytes 9-2/10") == null);
    try std.testing.expect(parseContentRange("bytes 2-10/10") == null);
    try std.testing.expect(parseContentRange("bytes 2-9/10 trailing") == null);
}

test "malformed Content-Range on 200 OK is rejected" {
    const Head = std.http.Client.Response.Head;
    const bad = try Head.parse("HTTP/1.1 200 OK\r\nContent-Range: bytes invalid\r\n\r\n");
    try std.testing.expectError(error.InvalidContentRange, contentRange(bad));
    const absent = try Head.parse("HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n");
    try std.testing.expectEqual(@as(?ContentRange, null), try contentRange(absent));
}

test "range responses fill scatter buffers" {
    var reader: std.Io.Reader = .fixed("23456789");
    var first: [2]u8 = undefined;
    var second: [3]u8 = undefined;
    var progress: std.atomic.Value(u64) = .init(0);
    var discarded: u64 = 0;
    try readResponse(&reader, .{
        .status = .partial_content,
        .content_range = .{ .start = 2, .end = 9, .total = 10 },
        .content_length = 8,
        .file_size = 10,
        .offset = 3,
        .data = &.{ &first, &second },
        .read_size = 5,
        .progress = &progress,
        .discarded = &discarded,
    });
    try std.testing.expectEqualStrings("34", &first);
    try std.testing.expectEqualStrings("567", &second);
    // The byte before the offset, discarded, counts as received.
    try std.testing.expectEqual(@as(u64, 6), progress.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 1), discarded);
}

test "200 responses that ignore Range are positioned and scattered" {
    var reader: std.Io.Reader = .fixed("0123456789");
    var first: [1]u8 = undefined;
    var second: [4]u8 = undefined;
    var progress: std.atomic.Value(u64) = .init(0);
    var discarded: u64 = 0;
    try readResponse(&reader, .{
        .status = .ok,
        .content_range = null,
        .content_length = 10,
        .file_size = 10,
        .offset = 3,
        .data = &.{ &first, &second },
        .read_size = 5,
        .progress = &progress,
        .discarded = &discarded,
    });
    try std.testing.expectEqualStrings("3", &first);
    try std.testing.expectEqualStrings("4567", &second);
    try std.testing.expectEqual(@as(u64, 8), progress.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 3), discarded);

    // Chunked 200 responses with no Content-Length are still accepted.
    reader = .fixed("0123456789");
    discarded = 0;
    try readResponse(&reader, .{
        .status = .ok,
        .content_range = null,
        .content_length = null,
        .file_size = 10,
        .offset = 3,
        .data = &.{ &first, &second },
        .read_size = 5,
        .progress = &progress,
        .discarded = &discarded,
    });
    try std.testing.expectEqualStrings("3", &first);
    try std.testing.expectEqualStrings("4567", &second);
}

test "partial responses require a covering Content-Range and matching file_size" {
    var reader: std.Io.Reader = .fixed("3456");
    var output: [4]u8 = undefined;
    var progress: std.atomic.Value(u64) = .init(0);
    var discarded: u64 = 0;
    try std.testing.expectError(error.InvalidContentRange, readResponse(&reader, .{
        .status = .partial_content,
        .content_range = null,
        .content_length = 4,
        .file_size = 10,
        .offset = 3,
        .data = &.{&output},
        .read_size = 4,
        .progress = &progress,
        .discarded = &discarded,
    }));

    reader = .fixed("3456");
    try std.testing.expectError(error.FileSizeChanged, readResponse(&reader, .{
        .status = .partial_content,
        .content_range = .{ .start = 3, .end = 6, .total = 12 },
        .content_length = 4,
        .file_size = 10,
        .offset = 3,
        .data = &.{&output},
        .read_size = 4,
        .progress = &progress,
        .discarded = &discarded,
    }));

    reader = .fixed("0123456789ab");
    try std.testing.expectError(error.FileSizeChanged, readResponse(&reader, .{
        .status = .ok,
        .content_range = null,
        .content_length = 12,
        .file_size = 10,
        .offset = 3,
        .data = &.{&output},
        .read_size = 4,
        .progress = &progress,
        .discarded = &discarded,
    }));

    reader = .fixed("4567");
    try std.testing.expectError(
        error.InvalidContentRange,
        readResponse(&reader, .{
            .status = .partial_content,
            .content_range = .{ .start = 4, .end = 7, .total = 10 },
            .content_length = 4,
            .file_size = 10,
            .offset = 3,
            .data = &.{&output},
            .read_size = 4,
            .progress = &progress,
            .discarded = &discarded,
        }),
    );

    reader = .fixed("345");
    try std.testing.expectError(
        error.InvalidContentRange,
        readResponse(&reader, .{
            .status = .partial_content,
            .content_range = .{ .start = 3, .end = 5, .total = 10 },
            .content_length = 3,
            .file_size = 10,
            .offset = 3,
            .data = &.{&output},
            .read_size = 4,
            .progress = &progress,
            .discarded = &discarded,
        }),
    );
}

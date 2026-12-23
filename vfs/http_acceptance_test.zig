const std = @import("std");

const MockServer = @import("mock_server.zig").MockServer;
const range_read = @import("range_read.zig");
const vfs_request = @import("request.zig");

/// A retry configuration whose sleeps and holds last at most a millisecond,
/// for the tests that count attempts rather than time; a hold may not be
/// zero (`Governor.init`).
fn instantRetries(max_retries: usize) vfs_request.Retry {
    return .{
        .max_retries = max_retries,
        .initial_delay = .fromMilliseconds(1),
        .max_delay = .fromMilliseconds(1),
        .max_hold = .fromMilliseconds(1),
        .throttle_budget = .fromSeconds(300),
    };
}

test "the shared range loop prepares the request once per attempt" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const request_size = 3 * 1024;

    var object: [request_size]u8 = undefined;
    for (&object, 0..) |*byte, index| byte.* = @truncate(index *% 7);
    var output: [request_size]u8 = undefined;

    var server = try MockServer.init(io, &object, .{ .fail_first_gets = 2 });
    defer server.deinit(io);
    try server.start(io);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    // An S3-style request: as a SigV4 signature must be, it is prepared
    // again by the hook for every attempt.
    const Signed = struct {
        uri: std.Uri,
        prepared: usize = 0,

        fn prepare(self: *@This(), _: vfs_request.Attempt, range: std.http.Header) anyerror!range_read.PreparedRequest {
            try std.testing.expectEqualStrings("Range", range.name);
            self.prepared += 1;
            return .{ .uri = self.uri };
        }
    };
    var url_buffer: [160]u8 = undefined;
    const url = try std.fmt.bufPrint(&url_buffer, "http://127.0.0.1:{d}/object", .{server.port()});
    var signed: Signed = .{ .uri = try .parse(url) };
    const buffers = [_][]u8{ output[0..1024], output[1024..] };
    const spec: range_read.RangeSpec = .{
        .request = .{ .target = url, .key = vfs_request.authorityOf(signed.uri) },
        .redirects = .forbid,
        .data = &buffers,
        .offset = 0,
        .file_size = object.len,
    };

    // No retry budget: one attempt, one hook call, the failure is counted.
    var no_retry: vfs_request.Governor = .init(io, &client, .{ .name = "test", .rate_limits_with_503 = true, .retry = instantRetries(0) });
    try std.testing.expectError(
        error.RetriesExhausted,
        range_read.performRangeRead(&no_retry, spec, &signed, Signed.prepare),
    );
    try std.testing.expectEqual(@as(usize, 1), signed.prepared);
    try std.testing.expectEqual(@as(u64, 1), no_retry.stats.server_failures.load(.acquire));

    signed.prepared = 0;
    var one_retry: vfs_request.Governor = .init(io, &client, .{ .name = "test", .rate_limits_with_503 = true, .retry = instantRetries(1) });
    try std.testing.expectEqual(
        object.len,
        try range_read.performRangeRead(&one_retry, spec, &signed, Signed.prepare),
    );
    try std.testing.expectEqual(@as(usize, 2), signed.prepared);
    try std.testing.expectEqualSlices(u8, &object, &output);

    try server.stop(io);

    // One GET per hook call.
    try std.testing.expectEqual(@as(usize, 3), server.get_requests.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), server.peak_gets.load(.acquire));
    const stats = &one_retry.stats;
    try std.testing.expectEqual(@as(u64, 2), stats.physical_requests.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), stats.retries.load(.acquire));
    try std.testing.expectEqual(@as(u64, 1), stats.server_failures.load(.acquire));
    try std.testing.expectEqual(@as(u64, request_size), stats.physical_bytes.load(.acquire));
}

test "a server that never lets up fails the request with RateLimited" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const read_size = 256;

    var object: [read_size]u8 = undefined;
    @memset(&object, 0x33);
    var output: [read_size]u8 = undefined;

    var server = try MockServer.init(io, &object, .{
        .throttle = .{ .always = true, .retry_after_s = 0 },
    });
    defer server.deinit(io);
    try server.start(io);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var url_buffer: [160]u8 = undefined;
    const url = try std.fmt.bufPrint(&url_buffer, "http://127.0.0.1:{d}/object", .{server.port()});
    const uri: std.Uri = try .parse(url);
    const buffers = [_][]u8{&output};

    var governor: vfs_request.Governor = .init(io, &client, .{ .name = "test", .rate_limits_with_503 = true, .retry = .{
        .max_retries = 5,
        .initial_delay = .fromMilliseconds(20),
        .max_delay = .fromMilliseconds(20),
        .max_hold = .fromMilliseconds(50),
        .throttle_budget = .fromMilliseconds(300),
    } });
    const started: std.Io.Timestamp = .now(io, .awake);
    // The read never runs: the backend is rate limited past its budget.
    // `fileReadPositional` maps this to `Unexpected` with its own log line.
    try std.testing.expectError(error.RateLimited, range_read.performRangeRead(&governor, .{
        .request = .{ .target = url },
        .redirects = .forbid,
        .data = &buffers,
        .offset = 0,
        .file_size = object.len,
    }, &uri, range_read.static));
    const elapsed = started.durationTo(.now(io, .awake)).nanoseconds;
    try std.testing.expect(elapsed >= 300 * std.time.ns_per_ms);
    try std.testing.expect(elapsed < 5 * std.time.ns_per_s);
    try std.testing.expect(governor.stats.holds.load(.acquire) > 1);

    try server.stop(io);
}

test "range_read rejects 206 and 200 responses whose object size changed" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const object = "0123456789abcdef0123";
    var output: [8]u8 = undefined;
    const buffers = [_][]u8{&output};

    for ([_]bool{ false, true }) |ignore_range| {
        var server = try MockServer.init(io, object, .{ .ignore_range = ignore_range });
        defer server.deinit(io);
        try server.start(io);

        var client: std.http.Client = .{ .allocator = allocator, .io = io };
        defer client.deinit();

        var url_buffer: [160]u8 = undefined;
        const url = try std.fmt.bufPrint(&url_buffer, "http://127.0.0.1:{d}/object", .{server.port()});
        const uri: std.Uri = try .parse(url);

        var governor: vfs_request.Governor = .init(io, &client, .{ .name = "test", .rate_limits_with_503 = false, .retry = instantRetries(2) });
        // Client believes file_size is 16, server now has 20 bytes.
        try std.testing.expectError(error.FileSizeChanged, range_read.performRangeRead(&governor, .{
            .request = .{ .target = url, .key = vfs_request.authorityOf(uri) },
            .redirects = .forbid,
            .data = &buffers,
            .offset = 4,
            .file_size = 16,
        }, &uri, range_read.static));
        // Non-retryable: fails on the first attempt without burning retries.
        try std.testing.expectEqual(@as(u64, 0), governor.stats.retries.load(.acquire));

        try server.stop(io);
    }
}

test "range_read rejects 200 OK with malformed Content-Range" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const object = "0123456789abcdef";
    var output: [8]u8 = undefined;
    const buffers = [_][]u8{&output};

    var server = try MockServer.init(io, object, .{
        .ignore_range = true,
        .content_range_override = "bytes garbage",
    });
    defer server.deinit(io);
    try server.start(io);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();

    var url_buffer: [160]u8 = undefined;
    const url = try std.fmt.bufPrint(&url_buffer, "http://127.0.0.1:{d}/object", .{server.port()});
    const uri: std.Uri = try .parse(url);

    var governor: vfs_request.Governor = .init(io, &client, .{ .name = "test", .rate_limits_with_503 = false, .retry = instantRetries(2) });
    try std.testing.expectError(error.InvalidContentRange, range_read.performRangeRead(&governor, .{
        .request = .{ .target = url, .key = vfs_request.authorityOf(uri) },
        .redirects = .forbid,
        .data = &buffers,
        .offset = 4,
        .file_size = object.len,
    }, &uri, range_read.static));

    try server.stop(io);
}

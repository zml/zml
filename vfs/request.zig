//! One governed HTTP request loop for every backend: send, classify, and
//! retry a retryable failure after a per-request full-jitter backoff, or
//! after the delay the server names. A backend's open, stat and read
//! failures map to one error contract (`OpenError`,
//! `Governor.readFailure`), each failure logged once.

const std = @import("std");

const log = @import("base.zig").scopedLog(.@"zml/vfs/request");

/// The retry knobs of one remote backend: its `Options.retry`.
pub const Retry = struct {
    /// Retries per request.
    max_retries: usize = 5,
    initial_delay: std.Io.Duration = .fromMilliseconds(500),
    /// Longest backoff before a request's next attempt, a server-named delay
    /// included.
    max_delay: std.Io.Duration = .fromSeconds(30),
    /// An exchange that receives nothing for this long is canceled and
    /// retried as a timeout: a peer that stops sending without closing the
    /// connection would otherwise hold its reader, and the load waiting for
    /// it, forever. Body readers count what they receive
    /// (`Attempt.progress`); an exchange that counts nothing (a HEAD, a token
    /// exchange) must finish within it. Except when the io has no unit of
    /// concurrency to spare for the watch: the exchange then runs without
    /// it, counted (`Stats.unwatched_exchanges`) and warned once.
    stall_timeout: std.Io.Duration = .fromSeconds(60),
};

/// One per backend instance: what each of its requests needs and its read
/// statistics.
pub const Governor = struct {
    pub const Stats = struct {
        physical_requests: std.atomic.Value(u64) = .init(0),
        physical_bytes: std.atomic.Value(u64) = .init(0),
        /// Bytes received ahead of a requested range and dropped
        /// (`Governor.recordDiscard`).
        discarded_bytes: std.atomic.Value(u64) = .init(0),
        retries: std.atomic.Value(u64) = .init(0),
        transient_retries: std.atomic.Value(u64) = .init(0),
        timeouts: std.atomic.Value(u64) = .init(0),
        /// Exchanges that ran without `Retry.stall_timeout`: the io had no
        /// unit of concurrency to run them on while `watched` watches.
        unwatched_exchanges: std.atomic.Value(u64) = .init(0),
        server_failures: std.atomic.Value(u64) = .init(0),
        throttles: std.atomic.Value(u64) = .init(0),
        retry_delay_ns: std.atomic.Value(u64) = .init(0),

        fn recordAttempt(self: *Stats) void {
            _ = self.physical_requests.fetchAdd(1, .monotonic);
        }

        pub fn recordSuccess(self: *Stats, request_size: usize) void {
            _ = self.physical_bytes.fetchAdd(@intCast(request_size), .monotonic);
        }

        fn recordFailure(self: *Stats, failure: ReadFailure) void {
            switch (failure) {
                .transient => _ = self.transient_retries.fetchAdd(1, .monotonic),
                .timeout => _ = self.timeouts.fetchAdd(1, .monotonic),
                .server_failure => _ = self.server_failures.fetchAdd(1, .monotonic),
                .throttle => _ = self.throttles.fetchAdd(1, .monotonic),
            }
        }

        fn recordRetry(self: *Stats) void {
            _ = self.retries.fetchAdd(1, .monotonic);
        }

        fn recordRetryDelay(self: *Stats, delay: std.Io.Duration) void {
            const delay_ns: u64 = @intCast(@max(delay.nanoseconds, 0));
            _ = self.retry_delay_ns.fetchAdd(delay_ns, .monotonic);
        }
    };

    io: std.Io,
    client: *std.http.Client,
    /// The backend's name, for log lines.
    name: []const u8,
    /// Whether a 503 is rate limiting, like a 429 (AWS `SlowDown`, GCS);
    /// otherwise it is a server failure.
    rate_limits_with_503: bool,
    retry: Retry,
    stats: Stats = .{},

    pub fn init(io: std.Io, client: *std.http.Client, args: struct {
        name: []const u8,
        rate_limits_with_503: bool,
        retry: Retry,
    }) Governor {
        const retry = args.retry;
        if (retry.initial_delay.nanoseconds < 0) std.debug.panic(
            "Governor.init: retry.initial_delay must be non-negative, not {d} ns",
            .{retry.initial_delay.nanoseconds},
        );
        if (retry.max_delay.nanoseconds < retry.initial_delay.nanoseconds) std.debug.panic(
            "Governor.init: retry.max_delay ({d} ns) is shorter than retry.initial_delay ({d} ns)",
            .{ retry.max_delay.nanoseconds, retry.initial_delay.nanoseconds },
        );
        // A zero interval between checks would cancel every exchange as a stall (`watched`).
        if (@divTrunc(retry.stall_timeout.nanoseconds, stall_checks) <= 0) std.debug.panic(
            "Governor.init: retry.stall_timeout of {d} ns leaves no time between its {d} checks",
            .{ retry.stall_timeout.nanoseconds, stall_checks },
        );
        return .{ .io = io, .client = client, .name = args.name, .rate_limits_with_503 = args.rate_limits_with_503, .retry = retry };
    }

    /// Logs the read totals at debug, once, from the backend's `deinit`;
    /// nothing when the backend sent no request. Retries and failures are
    /// logged at warn as they happen.
    pub fn logTotals(self: *const Governor) void {
        const stats = &self.stats;
        const requests = stats.physical_requests.load(.acquire);
        if (requests == 0) return;
        // Under the VFS's scope, `zml/vfs`.
        std.log.scoped(.@"zml/vfs").debug("{s} read totals: requests={d}, bytes={Bi:.2}, " ++
            "discarded_bytes={Bi:.2}, retries={d}, transient_retries={d}, timeouts={d}, " ++
            "unwatched_exchanges={d}, server_failures={d}, throttles={d}, retry_delay_ms={d:.3}", .{
            self.name,
            requests,
            stats.physical_bytes.load(.acquire),
            stats.discarded_bytes.load(.acquire),
            stats.retries.load(.acquire),
            stats.transient_retries.load(.acquire),
            stats.timeouts.load(.acquire),
            stats.unwatched_exchanges.load(.acquire),
            stats.server_failures.load(.acquire),
            stats.throttles.load(.acquire),
            @as(f64, @floatFromInt(stats.retry_delay_ns.load(.acquire))) / std.time.ns_per_ms,
        });
    }

    /// A failed open, stat or access of `path` as `OpenError` reports it.
    pub fn openFailure(self: *const Governor, path: []const u8, err: anyerror) OpenError {
        return switch (err) {
            error.FileNotFound => error.FileNotFound,
            error.PermissionDenied => error.PermissionDenied,
            error.Canceled => error.Canceled,
            // Logged by `exchange`.
            error.RequestFailed => error.Unexpected,
            error.OutOfMemory => error.SystemResources,
            else => {
                log.err("{s}: looking up {s} failed: {t}", .{ self.name, path, err });
                return error.Unexpected;
            },
        };
    }

    /// A failed read of `target` at `offset` as a backend's read reports it:
    /// a canceled task stays `Canceled`, since every wait in the governed
    /// loop is a cancellation point; any other failure is logged once at
    /// err, by `exchange` or here, and is `Unexpected`.
    pub fn readFailure(self: *const Governor, target: []const u8, offset: u64, err: anyerror) error{ Canceled, Unexpected } {
        return switch (err) {
            error.Canceled => error.Canceled,
            // Logged by `exchange`.
            error.RequestFailed => error.Unexpected,
            else => {
                log.err("{s}: reading {s} at {d} failed: {t}", .{ self.name, target, offset, err });
                return error.Unexpected;
            },
        };
    }

    /// Counts `bytes` that the server of `target` sent ahead of a requested
    /// range and a read dropped, and warns the first time: a server that
    /// ignores `Range` sends each read the object from its start, a
    /// quadratic total over a file read in order.
    pub fn recordDiscard(self: *Governor, target: []const u8, bytes: u64) void {
        if (bytes == 0) return;
        if (self.stats.discarded_bytes.fetchAdd(bytes, .monotonic) != 0) return;
        log.warn("{s}: {s} sent {d} bytes ahead of the requested range, dropped; a server " ++
            "that ignores Range costs every read its offset", .{ self.name, target, bytes });
    }
};

/// One attempt as a backend's request hook sees it.
pub const Attempt = struct {
    /// The backend and the request as `perform` was given them, which
    /// `exchange` sends and logs with.
    governor: *Governor,
    spec: RequestSpec,
    /// The status the previous attempt returned, for a hook that reacts to
    /// one (an expired signed URL answering 403).
    previous_status: ?std.http.Status = null,
    /// Bytes received so far, for a hook whose body is long: `exchange`
    /// cancels an exchange this counter does not move for
    /// `Retry.stall_timeout`.
    progress: *std.atomic.Value(u64),
};

/// How often a watched exchange's progress is checked, per stall timeout.
const stall_checks = 12;

/// Identity of one request, for the logs and for the classification.
pub const RequestSpec = struct {
    /// Object identity for log lines.
    target: []const u8,
    /// Statuses this request retries although they are not retryable in
    /// general, because its hook can do something about them: a signed
    /// download URL that expired answers 401 or 403, and the hook
    /// re-resolves it. Each is charged to the retry budget; the hook
    /// decides when to give up.
    retry_statuses: []const std.http.Status = &.{},
};

pub const ReadFailure = enum {
    transient,
    timeout,
    server_failure,
    throttle,
};

pub const Failure = struct {
    failure: ReadFailure,
    /// The delay the server named, if any.
    delay: ?std.Io.Duration = null,
    status: ?std.http.Status = null,
};

/// What one attempt produced: a value, or a reason to try again.
pub fn Outcome(comptime T: type) type {
    return union(enum) {
        done: T,
        retry: Failure,
    };
}

/// The one request loop. `attemptFn` performs a single HTTP exchange (see
/// `exchange`); this drives the classification and the retry budget around
/// it. Every retryable failure, a throttle and a stall
/// (`Retry.stall_timeout`) included, sleeps the per-request backoff, or the
/// delay the server named up to `max_delay`, and charges one of
/// `max_retries`. A cancel of the caller propagates.
pub fn perform(
    comptime T: type,
    governor: *Governor,
    spec: RequestSpec,
    context: anytype,
    comptime attemptFn: fn (@TypeOf(context), Attempt) anyerror!Outcome(T),
) anyerror!T {
    var charged: usize = 0;
    var previous_status: ?std.http.Status = null;
    while (true) {
        governor.stats.recordAttempt();
        var progress: std.atomic.Value(u64) = .init(0);
        switch (try attemptFn(context, .{ .governor = governor, .spec = spec, .previous_status = previous_status, .progress = &progress })) {
            .done => |value| return value,
            .retry => |failure| {
                governor.stats.recordFailure(failure.failure);
                previous_status = failure.status;
                if (charged >= governor.retry.max_retries) return error.RetriesExhausted;
                charged += 1;
                governor.stats.recordRetry();
                const retry = governor.retry;
                const delay = if (failure.delay) |named|
                    clampDelay(named, .{ .low = .fromNanoseconds(0), .high = retry.max_delay })
                else
                    fullJitterDelay(governor.io, .{ .initial = retry.initial_delay, .maximum = retry.max_delay, .attempt = charged });
                governor.stats.recordRetryDelay(delay);
                try governor.io.sleep(delay, .awake);
            },
        }
    }
}

/// Runs one exchange on its own unit of concurrency while this task watches
/// the attempt's progress, and cancels it after `Retry.stall_timeout` without
/// progress. The exchange returns a canceled read as `Canceled`, unlogged,
/// so the outcome of a stalled exchange is decided here, as a timeout.
/// Without a unit of concurrency the exchange runs unwatched.
fn watched(
    comptime T: type,
    context: anytype,
    comptime exchangeFn: fn (@TypeOf(context), Attempt) anyerror!Outcome(T),
    attempt: Attempt,
) anyerror!Outcome(T) {
    const Run = struct {
        result: anyerror!Outcome(T) = error.Canceled,
        done: std.Io.Event = .unset,

        fn run(self: *@This(), io: std.Io, context_: @TypeOf(context), attempt_: Attempt) void {
            self.result = exchangeFn(context_, attempt_);
            self.done.set(io);
        }
    };
    const governor = attempt.governor;
    var run: Run = .{};
    var future = governor.io.concurrent(Run.run, .{ &run, governor.io, context, attempt }) catch |err| switch (err) {
        error.ConcurrencyUnavailable => {
            if (governor.stats.unwatched_exchanges.fetchAdd(1, .monotonic) == 0) {
                log.warn("{s}: no unit of concurrency to watch {s}; exchanges run without " ++
                    "the stall timeout", .{ governor.name, attempt.spec.target });
            }
            return exchangeFn(context, attempt);
        },
    };
    const stall_timeout = governor.retry.stall_timeout;
    const check: std.Io.Timeout = .{ .duration = .{
        .raw = .fromNanoseconds(@divTrunc(stall_timeout.nanoseconds, stall_checks)),
        .clock = .awake,
    } };
    var seen = attempt.progress.load(.monotonic);
    var quiet: usize = 0;
    while (quiet < stall_checks) {
        run.done.waitTimeout(governor.io, check) catch |err| switch (err) {
            error.Timeout => {
                const now = attempt.progress.load(.monotonic);
                quiet = if (now == seen) quiet + 1 else 0;
                seen = now;
                continue;
            },
            error.Canceled => {
                future.cancel(governor.io);
                // An exchange already past its last cancelation point
                // finished: its value is the caller's, and the cancel
                // reaches the caller at its next cancelation point.
                if (run.result) |outcome| switch (outcome) {
                    .done => {
                        governor.io.recancel();
                        return outcome;
                    },
                    .retry => {},
                } else |_| {}
                return error.Canceled;
            },
        };
        future.await(governor.io);
        return run.result;
    }
    future.cancel(governor.io);
    // It may have finished while being canceled.
    if (run.result) |outcome| switch (outcome) {
        .done => return outcome,
        .retry => {},
    } else |_| {}
    log.warn("{s}: {s} received nothing for {d:.1}s; retrying", .{ governor.name, attempt.spec.target, @as(f64, @floatFromInt(stall_timeout.nanoseconds)) / std.time.ns_per_s });
    return .{ .retry = .{ .failure = .timeout } };
}

fn clampDelay(value: std.Io.Duration, bounds: struct { low: std.Io.Duration, high: std.Io.Duration }) std.Io.Duration {
    return .fromNanoseconds(std.math.clamp(value.nanoseconds, bounds.low.nanoseconds, bounds.high.nanoseconds));
}

/// Maximum redirect hops for `Redirects.follow` and `HeadChain`.
pub const max_redirects = 10;

/// Stack buffer for `std.http.Client` automatic redirect chasing
/// (`Redirects.follow`). Kept bounded (32 KiB) so coroutine stacks do not
/// scale linearly with `max_redirects`; `HeadChain` rotates three 8 KiB
/// buffers independently.
const follow_redirect_buffer_size = 32 * 1024;

/// What happens to a redirect: the client chases it (`max_redirects` hops),
/// `consume` receives it because `HeadChain` or the caller walks the chain
/// itself, or it fails the request.
pub const Redirects = enum {
    follow,
    surface,
    forbid,

    fn behavior(self: Redirects) std.http.Client.Request.RedirectBehavior {
        return switch (self) {
            .follow => .init(max_redirects),
            .surface => .unhandled,
            .forbid => .not_allowed,
        };
    }
};

pub const ExchangeOptions = struct {
    method: std.http.Method = .GET,
    authorization: std.http.Client.Request.Headers.Value = .default,
    content_type: std.http.Client.Request.Headers.Value = .default,
    extra_headers: []const std.http.Header = &.{},
    /// Sent as the whole request body; the method must allow one. The
    /// writer uses it as its own buffer, so it must be mutable.
    payload: ?[]u8 = null,
    /// An open, stat or access: an absent or denied object fails the
    /// request with its `OpenError` before `consume`, unlogged.
    open: bool = false,
    redirects: Redirects = .forbid,
    /// A refusal that fails the request is logged with up to 1 KiB of its
    /// body, where an OAuth endpoint says why, instead of with its head.
    log_refusal_body: bool = false,
};

/// One HTTP exchange of `attempt`'s request: send, receive the head,
/// classify it, and hand a 2xx (or a redirect `Redirects.surface` hands
/// back) to `consume` while the request is alive. Retryable connection,
/// send and receive failures and every classified status become `.retry`;
/// an unclassified status or any other connect or head failure fails with
/// `error.RequestFailed`, logged at err, except that an open request
/// (`ExchangeOptions.open`) fails an absent or denied object with
/// `FileNotFound` or `PermissionDenied` first, unlogged. The exchange alone
/// is watched (`Retry.stall_timeout`); a governed request its hook runs
/// first (a re-resolve, a token refresh) is watched by its own exchange.
///
/// Panics if `.redirects == .follow` is combined with `.authorization == .override`:
/// `std.http.Client.Request.redirect` does not strip `headers.authorization` on
/// cross-host redirects. Authenticated requests must use `.surface` (and walk
/// redirects with per-hop authorization) or `.forbid`.
pub fn exchange(
    comptime T: type,
    attempt: Attempt,
    uri: std.Uri,
    options: ExchangeOptions,
    context: anytype,
    comptime consume: fn (@TypeOf(context), *std.http.Client.Response) anyerror!T,
) anyerror!Outcome(T) {
    assertSafeRedirectAuth(options);
    const Exchange = struct {
        uri: std.Uri,
        options: ExchangeOptions,
        context: @TypeOf(context),

        fn run(self: @This(), current: Attempt) anyerror!Outcome(T) {
            return roundTrip(T, current, self.uri, self.options, self.context, consume);
        }
    };
    return watched(T, Exchange{ .uri = uri, .options = options, .context = context }, Exchange.run, attempt);
}

fn assertSafeRedirectAuth(options: ExchangeOptions) void {
    if (options.redirects == .follow and options.authorization == .override) {
        @panic("request.exchange: Redirects.follow cannot be combined with explicit Authorization (std.http.Client does not strip Authorization on cross-host redirects); use Redirects.surface or Redirects.forbid");
    }
}

fn roundTrip(
    comptime T: type,
    attempt: Attempt,
    uri: std.Uri,
    options: ExchangeOptions,
    context: anytype,
    comptime consume: fn (@TypeOf(context), *std.http.Client.Response) anyerror!T,
) anyerror!Outcome(T) {
    assertSafeRedirectAuth(options);
    const spec = attempt.spec;
    var redirect_buffer: [follow_redirect_buffer_size]u8 = undefined;
    var req = attempt.governor.client.request(options.method, uri, .{
        .redirect_behavior = options.redirects.behavior(),
        .headers = .{
            // Range offsets and Content-Length count the stored bytes.
            .accept_encoding = .{ .override = "identity" },
            .authorization = options.authorization,
            .content_type = options.content_type,
        },
        .extra_headers = options.extra_headers,
    }) catch |err| switch (err) {
        error.Timeout => return retryable(T, attempt, "connect", err, .timeout),
        error.ConnectionRefused,
        error.ConnectionResetByPeer,
        error.HostUnreachable,
        error.NetworkUnreachable,
        error.NetworkDown,
        error.NameServerFailure,
        => return retryable(T, attempt, "connect", err, .transient),
        // A stalled exchange that `watched` canceled, or the caller's cancel.
        error.Canceled => return err,
        error.OutOfMemory => return err,
        else => return fatal(attempt, "connect", err),
    };
    defer req.deinit();

    // A request that was not sent whole leaves its connection unusable;
    // `deinit` would otherwise pool it, its reader still `ready`.
    if (options.payload) |payload| {
        req.sendBodyComplete(payload) catch |err| switch (err) {
            error.WriteFailed => {
                req.connection.?.closing = true;
                if (canceled(&req)) return error.Canceled;
                return retryable(T, attempt, "send body", err, .transient);
            },
        };
    } else {
        req.sendBodiless() catch |err| switch (err) {
            error.WriteFailed => {
                req.connection.?.closing = true;
                if (canceled(&req)) return error.Canceled;
                return retryable(T, attempt, "send headers", err, .transient);
            },
        };
    }

    var res = req.receiveHead(if (options.redirects == .follow) &redirect_buffer else &.{}) catch |err| {
        // A failed read already closed it; a redirect re-sends on a new
        // connection that a failure leaves unusable too (or null).
        if (req.connection) |connection| connection.closing = true;
        if (canceled(&req)) return error.Canceled;
        switch (err) {
            error.Timeout => return retryable(T, attempt, "receive headers", err, .timeout),
            error.HttpConnectionClosing,
            error.HttpRequestTruncated,
            error.ReadFailed,
            error.WriteFailed,
            error.ConnectionRefused,
            error.ConnectionResetByPeer,
            error.HostUnreachable,
            error.NetworkUnreachable,
            error.NetworkDown,
            error.NameServerFailure,
            => return retryable(T, attempt, "receive headers", err, .transient),
            // A stalled exchange that `watched` canceled, or the caller's cancel.
            error.Canceled => return err,
            error.OutOfMemory => return err,
            else => return fatal(attempt, "receive headers", err),
        }
    };

    if (options.open) {
        if (openStatus(res.head.status)) |err| return err;
    }
    const class = res.head.status.class();
    if (class != .success and !(class == .redirect and options.redirects == .surface)) {
        for (spec.retry_statuses) |status| {
            if (status != res.head.status) continue;
            log.warn("{s}: {s} answered {d}; retrying with a fresh request", .{
                attempt.governor.name,
                spec.target,
                @backingInt(res.head.status),
            });
            return .{ .retry = .{ .failure = .transient, .status = res.head.status } };
        }
        const failure = classifyStatus(res.head.status, .{ .rate_limits_with_503 = attempt.governor.rate_limits_with_503 }) orelse {
            if (!options.log_refusal_body) {
                log.err("{s}: {s} failed: {s}", .{ attempt.governor.name, spec.target, res.head.bytes });
                return error.RequestFailed;
            }
            // Reading the body invalidates the head's strings.
            const status = res.head.status;
            var body_buffer: [1024]u8 = undefined;
            var body: std.Io.Writer = .fixed(&body_buffer);
            // A longer body is cut, one that fails is logged as it arrived.
            _ = res.reader(&.{}).streamRemaining(&body) catch {
                if (canceled(&req)) return error.Canceled;
            };
            // One line: an OAuth endpoint spreads its JSON over several.
            std.mem.replaceScalar(u8, body.buffered(), '\n', ' ');
            log.err("{s}: {s} answered {d}: {s}", .{ attempt.governor.name, spec.target, @backingInt(status), body.buffered() });
            return error.RequestFailed;
        };
        log.warn("{s}: {s} failed: {s}", .{ attempt.governor.name, spec.target, res.head.bytes });
        return .{ .retry = .{
            .failure = failure,
            .delay = serverRetryDelay(res.head),
            .status = res.head.status,
        } };
    }

    return .{ .done = consume(context, &res) catch |err| switch (err) {
        error.EndOfStream, error.ReadFailed => {
            if (canceled(&req)) return error.Canceled;
            return retryable(T, attempt, "read body", err, .transient);
        },
        else => return err,
    } };
}

/// Whether the exchange's read or write failed because it was canceled:
/// std's stream keeps the cancel and reports a failed read or write.
fn canceled(req: *const std.http.Client.Request) bool {
    const connection = req.connection orelse return false;
    if (connection.stream_reader.err) |err| return err == error.Canceled;
    if (connection.stream_writer.err) |err| return err == error.Canceled;
    return false;
}

fn retryable(
    comptime T: type,
    attempt: Attempt,
    stage: []const u8,
    err: anyerror,
    failure: ReadFailure,
) Outcome(T) {
    log.warn("{s}: {s} for {s} failed: {}", .{ attempt.governor.name, stage, attempt.spec.target, err });
    return .{ .retry = .{ .failure = failure } };
}

fn fatal(attempt: Attempt, stage: []const u8, err: anyerror) error{RequestFailed} {
    log.err("{s}: {s} for {s} failed: {}", .{ attempt.governor.name, stage, attempt.spec.target, err });
    return error.RequestFailed;
}

/// The URLs of a HEAD redirect chain walked by hand: std hands a HEAD its
/// redirect unfollowed. Three buffers in rotation: the current URL, the
/// `Location` it answered (copied out of a head that dies with the
/// response) with the path merged against it, and the resolved next URL.
pub const HeadChain = struct {
    urls: [3][8 * 1024]u8 = undefined,

    pub const End = struct {
        /// `walk.start_url` itself, or a URL in the chain's buffers.
        url: []const u8,
        /// Its `Content-Length`, when it sent one.
        size: ?u64,
    };

    /// Follows `walk.start_url` through at most `walk.max_hops` redirects,
    /// absolute or relative, to the URL that answers a 2xx. Each hop is one
    /// governed HEAD, retried as a GET would be. `authorize` names the
    /// credentials each URL is sent. An absent or denied object fails the walk
    /// (`ExchangeOptions.open`).
    pub fn resolve(
        self: *HeadChain,
        governor: *Governor,
        walk: struct {
            /// Object identity for log lines (`RequestSpec.target`).
            target: []const u8,
            start_url: []const u8,
            max_hops: usize,
        },
        context: anytype,
        comptime authorize: fn (@TypeOf(context), url: []const u8) std.http.Client.Request.Headers.Value,
    ) !End {
        const Hop = struct {
            context: @TypeOf(context),
            url: []const u8,
            uri: std.Uri,
            /// Where a redirect's `Location` is copied.
            location: []u8,

            const Result = union(enum) { end: ?u64, redirect: usize };

            fn attempt(hop: *@This(), current: Attempt) anyerror!Outcome(Result) {
                return exchange(Result, current, hop.uri, .{
                    .method = .HEAD,
                    .authorization = authorize(hop.context, hop.url),
                    .open = true,
                    .redirects = .surface,
                }, hop, consume);
            }

            fn consume(hop: *@This(), res: *std.http.Client.Response) anyerror!Result {
                if (res.head.status.class() == .success) return .{ .end = res.head.content_length };
                const location = res.head.location orelse return error.HttpRedirectLocationMissing;
                if (location.len > hop.location.len) return error.HttpRedirectLocationOversize;
                @memcpy(hop.location[0..location.len], location);
                return .{ .redirect = location.len };
            }
        };

        var url = walk.start_url;
        // `walk.start_url` is in none of the buffers.
        var current: usize = self.urls.len - 1;
        var hops: usize = 0;
        while (true) {
            const uri: std.Uri = try .parse(url);
            const scratch = (current + 1) % self.urls.len;
            var hop: Hop = .{ .context = context, .url = url, .uri = uri, .location = &self.urls[scratch] };
            const location_len = switch (try perform(Hop.Result, governor, .{ .target = walk.target }, &hop, Hop.attempt)) {
                .end => |size| return .{ .url = url, .size = size },
                .redirect => |len| len,
            };

            if (hops == walk.max_hops) return error.TooManyHttpRedirects;
            hops += 1;
            const output = (current + 2) % self.urls.len;
            var aux: []u8 = &self.urls[scratch];
            const resolved = uri.resolveInPlace(location_len, &aux) catch |err| switch (err) {
                error.NoSpaceLeft => return error.HttpRedirectLocationOversize,
                else => return error.HttpRedirectLocationInvalid,
            };
            url = std.fmt.bufPrint(&self.urls[output], "{f}", .{resolved}) catch return error.HttpRedirectLocationOversize;
            current = output;
        }
    }
};

/// Retry classification of a non-2xx status; null when the status is not
/// retried. A 503 is what `Governor.rate_limits_with_503` says it is.
fn classifyStatus(status: std.http.Status, backend: struct { rate_limits_with_503: bool }) ?ReadFailure {
    return switch (status) {
        .request_timeout => .timeout,
        .too_many_requests => .throttle,
        .service_unavailable => if (backend.rate_limits_with_503) .throttle else .server_failure,
        else => if (status.class() == .server_error) .server_failure else null,
    };
}

/// What an open, stat or access of a remote path fails with (vfs.zig's
/// header); `openStatus` maps the statuses, and anything else is logged
/// once, by `exchange` or `Governor.openFailure`.
pub const OpenError = error{ FileNotFound, PermissionDenied, Canceled, SystemResources, Unexpected };

/// The error a status means for the path an open request
/// (`ExchangeOptions.open`) asked about; null when the status is not one.
fn openStatus(status: std.http.Status) ?error{ FileNotFound, PermissionDenied } {
    return switch (status) {
        .not_found, .gone => error.FileNotFound,
        .unauthorized, .forbidden => error.PermissionDenied,
        else => null,
    };
}

/// The retry delay the server names, if any: `Retry-After` delta-seconds
/// (the HTTP-date form is not parsed and falls back to the jittered delay)
/// or the `t=` reset of the `RateLimit` header Hugging Face sends.
fn serverRetryDelay(head: std.http.Client.Response.Head) ?std.Io.Duration {
    var it = head.iterateHeaders();
    while (it.next()) |header| {
        if (std.ascii.eqlIgnoreCase(header.name, "Retry-After")) {
            return delaySeconds(header.value) orelse continue;
        }
        if (std.ascii.eqlIgnoreCase(header.name, "RateLimit")) {
            var parts = std.mem.splitScalar(u8, header.value, ';');
            while (parts.next()) |part| {
                const trimmed = std.mem.trim(u8, part, " \t");
                if (std.mem.startsWith(u8, trimmed, "t=")) return delaySeconds(trimmed[2..]) orelse continue;
            }
        }
    }
    return null;
}

fn delaySeconds(value: []const u8) ?std.Io.Duration {
    const seconds = std.fmt.parseInt(u32, std.mem.trim(u8, value, " \t"), 10) catch return null;
    return .fromSeconds(seconds);
}

fn fullJitterDelay(
    io: std.Io,
    args: struct {
        initial: std.Io.Duration,
        maximum: std.Io.Duration,
        attempt: usize,
    },
) std.Io.Duration {
    // 2^64 ns, about 585 years, exceeds any maximum: saturated there, the
    // shift stays inside the i96 for any attempt.
    const exponent: u7 = @intCast(@min(args.attempt, 64));
    const max_delay_ns: i96 = @min(
        args.maximum.toNanoseconds(),
        args.initial.toNanoseconds() *| (@as(i96, 1) << exponent),
    );
    if (max_delay_ns <= 0) return .fromNanoseconds(0);

    var seed: u64 = undefined;
    io.random(@ptrCast(&seed));
    var prng: std.Random.DefaultPrng = .init(seed);
    return .fromNanoseconds(prng.random().intRangeAtMost(i96, 0, max_delay_ns));
}

const test_spec: RequestSpec = .{ .target = "object" };

fn testGovernor(args: struct { initial_ms: i64, max_delay_ms: i64 }) Governor {
    // No attempt in these tests reaches the network: no client.
    return .init(std.testing.io, undefined, .{ .name = "test", .rate_limits_with_503 = true, .retry = .{
        .max_retries = 3,
        .initial_delay = .fromMilliseconds(args.initial_ms),
        .max_delay = .fromMilliseconds(args.max_delay_ms),
    } });
}

/// Polls `predicate(context)` up to `timeout_ms` before failing the test.
fn expectParked(
    io: std.Io,
    context: anytype,
    comptime predicate: fn (@TypeOf(context)) bool,
    timeout_ms: i64,
) !void {
    const deadline = std.Io.Timestamp.now(io, .awake).addDuration(.fromMilliseconds(timeout_ms));
    while (!predicate(context)) {
        if (std.Io.Timestamp.now(io, .awake).nanoseconds >= deadline.nanoseconds) {
            return error.TestUnexpectedResult;
        }
        try io.sleep(.fromMilliseconds(1), .awake);
    }
}

test "a timeout and a server failure each charge one retry" {
    var governor = testGovernor(.{ .initial_ms = 0, .max_delay_ms = 0 });

    const Attempts = struct {
        seen: usize = 0,
        fn run(self: *@This(), _: Attempt) anyerror!Outcome(usize) {
            self.seen += 1;
            return switch (self.seen) {
                1 => .{ .retry = .{ .failure = .timeout } },
                2 => .{ .retry = .{ .failure = .server_failure } },
                else => .{ .done = self.seen },
            };
        }
    };
    var attempts: Attempts = .{};
    try std.testing.expectEqual(@as(usize, 3), try perform(usize, &governor, test_spec, &attempts, Attempts.run));
    try std.testing.expectEqual(@as(u64, 2), governor.stats.retries.load(.acquire));
    try std.testing.expectEqual(@as(u64, 3), governor.stats.physical_requests.load(.acquire));
}

test "the retry budget bounds retryable failures" {
    var governor = testGovernor(.{ .initial_ms = 0, .max_delay_ms = 0 });

    const Attempts = struct {
        seen: usize = 0,
        fn run(self: *@This(), _: Attempt) anyerror!Outcome(usize) {
            self.seen += 1;
            return .{ .retry = .{ .failure = .transient } };
        }
    };
    var attempts: Attempts = .{};
    try std.testing.expectError(error.RetriesExhausted, perform(usize, &governor, test_spec, &attempts, Attempts.run));
    // The first attempt plus `max_retries` of them.
    try std.testing.expectEqual(@as(usize, 4), attempts.seen);
}

test "retry status classification is typed and 503 depends on the backend" {
    try std.testing.expectEqual(ReadFailure.timeout, classifyStatus(.request_timeout, .{ .rate_limits_with_503 = false }).?);
    try std.testing.expectEqual(ReadFailure.throttle, classifyStatus(.too_many_requests, .{ .rate_limits_with_503 = false }).?);
    try std.testing.expectEqual(ReadFailure.server_failure, classifyStatus(.bad_gateway, .{ .rate_limits_with_503 = true }).?);
    try std.testing.expectEqual(ReadFailure.server_failure, classifyStatus(.service_unavailable, .{ .rate_limits_with_503 = false }).?);
    try std.testing.expectEqual(ReadFailure.throttle, classifyStatus(.service_unavailable, .{ .rate_limits_with_503 = true }).?);
    try std.testing.expect(classifyStatus(.not_found, .{ .rate_limits_with_503 = true }) == null);
}

test "absent and denied statuses map to one error each" {
    try std.testing.expect(openStatus(.not_found).? == error.FileNotFound);
    try std.testing.expect(openStatus(.gone).? == error.FileNotFound);
    try std.testing.expect(openStatus(.unauthorized).? == error.PermissionDenied);
    try std.testing.expect(openStatus(.forbidden).? == error.PermissionDenied);
    for ([_]std.http.Status{ .ok, .partial_content, .bad_request, .too_many_requests, .internal_server_error, .service_unavailable }) |status| {
        try std.testing.expect(openStatus(status) == null);
    }

    const governor = testGovernor(.{ .initial_ms = 10, .max_delay_ms = 10 });
    try std.testing.expect(governor.openFailure("object", error.FileNotFound) == error.FileNotFound);
    try std.testing.expect(governor.openFailure("object", error.PermissionDenied) == error.PermissionDenied);
    try std.testing.expect(governor.openFailure("object", error.Canceled) == error.Canceled);
    try std.testing.expect(governor.openFailure("object", error.OutOfMemory) == error.SystemResources);
    try std.testing.expect(governor.openFailure("object", error.RequestFailed) == error.Unexpected);
    try std.testing.expect(governor.openFailure("object", error.InvalidContentRange) == error.Unexpected);
}

test "a failed read is Canceled or Unexpected" {
    const governor = testGovernor(.{ .initial_ms = 10, .max_delay_ms = 10 });
    try std.testing.expect(governor.readFailure("object", 0, error.Canceled) == error.Canceled);
    try std.testing.expect(governor.readFailure("object", 0, error.RequestFailed) == error.Unexpected);
    try std.testing.expect(governor.readFailure("object", 0, error.InvalidContentRange) == error.Unexpected);
}

test "server retry delay comes from Retry-After seconds or a RateLimit reset" {
    const Head = std.http.Client.Response.Head;
    const retry_after = try Head.parse("HTTP/1.1 503 Service Unavailable\r\nretry-after: 3\r\n\r\n");
    try std.testing.expectEqual(std.Io.Duration.fromSeconds(3), serverRetryDelay(retry_after).?);

    const rate_limit = try Head.parse("HTTP/1.1 429 Too Many Requests\r\nRateLimit: \"default\"; r=0; t=7\r\n\r\n");
    try std.testing.expectEqual(std.Io.Duration.fromSeconds(7), serverRetryDelay(rate_limit).?);

    const http_date = try Head.parse("HTTP/1.1 503 Service Unavailable\r\nRetry-After: Wed, 21 Oct 2015 07:28:00 GMT\r\n\r\n");
    try std.testing.expect(serverRetryDelay(http_date) == null);
    const none = try Head.parse("HTTP/1.1 500 Internal Server Error\r\n\r\n");
    try std.testing.expect(serverRetryDelay(none) == null);
}

test "a server-named retry delay sleeps at most max_delay" {
    var governor = testGovernor(.{ .initial_ms = 1, .max_delay_ms = 20 });
    const Failing = struct {
        seen: usize = 0,
        fn attempt(self: *@This(), _: Attempt) anyerror!Outcome(usize) {
            self.seen += 1;
            // A failing server that asks for an hour.
            if (self.seen == 1) return .{ .retry = .{ .failure = .server_failure, .delay = .fromSeconds(3600) } };
            return .{ .done = self.seen };
        }
    };
    var failing: Failing = .{};
    try std.testing.expectEqual(@as(usize, 2), try perform(usize, &governor, test_spec, &failing, Failing.attempt));
    try std.testing.expectEqual(@as(u64, 20 * std.time.ns_per_ms), governor.stats.retry_delay_ns.load(.acquire));
}

test "an attempt that receives nothing is canceled and retried as a timeout" {
    var governor: Governor = .init(std.testing.io, undefined, .{ .name = "test", .rate_limits_with_503 = true, .retry = .{
        .max_retries = 3,
        .initial_delay = .fromMilliseconds(1),
        .max_delay = .fromMilliseconds(1),
        .stall_timeout = .fromMilliseconds(120),
    } });
    const Hang = struct {
        seen: usize = 0,
        progressed: u64 = 0,
        // Watched as `exchange` watches its round trip.
        fn attempt(self: *@This(), current: Attempt) anyerror!Outcome(usize) {
            return watched(usize, self, receive, current);
        }

        fn receive(self: *@This(), current: Attempt) anyerror!Outcome(usize) {
            self.seen += 1;
            // The first exchange hangs, the second one keeps receiving and
            // takes longer than the stall timeout overall.
            if (self.seen == 1) {
                try std.testing.io.sleep(.fromSeconds(60), .awake);
                return error.TestUnexpectedResult;
            }
            for (0..6) |_| {
                try std.testing.io.sleep(.fromMilliseconds(40), .awake);
                _ = current.progress.fetchAdd(1, .monotonic);
                self.progressed += 1;
            }
            return .{ .done = self.seen };
        }
    };
    var hang: Hang = .{};
    try std.testing.expectEqual(@as(usize, 2), try perform(usize, &governor, test_spec, &hang, Hang.attempt));
    try std.testing.expectEqual(@as(u64, 6), hang.progressed);
    try std.testing.expectEqual(@as(u64, 1), governor.stats.timeouts.load(.acquire));
}

test "an attempt waiting on a request of its own is not a stall" {
    var governor: Governor = .init(std.testing.io, undefined, .{ .name = "test", .rate_limits_with_503 = true, .retry = .{
        .max_retries = 3,
        .initial_delay = .fromMilliseconds(1),
        .max_delay = .fromMilliseconds(1),
        .stall_timeout = .fromMilliseconds(120),
    } });
    const Nested = struct {
        fn attempt(self: *@This(), current: Attempt) anyerror!Outcome(usize) {
            _ = try perform(usize, current.governor, test_spec, self, wait);
            return .{ .done = 1 };
        }

        // A re-resolve or token refresh waiting out a hold, outside any
        // exchange, for longer than the stall timeout.
        fn wait(_: *@This(), _: Attempt) anyerror!Outcome(usize) {
            try std.testing.io.sleep(.fromMilliseconds(300), .awake);
            return .{ .done = 0 };
        }
    };
    var nested: Nested = .{};
    try std.testing.expectEqual(@as(usize, 1), try perform(usize, &governor, test_spec, &nested, Nested.attempt));
    try std.testing.expectEqual(@as(u64, 0), governor.stats.timeouts.load(.acquire));
    try std.testing.expectEqual(@as(u64, 2), governor.stats.physical_requests.load(.acquire));
}

test "HeadChain follows up to max_redirects hops with rotating buffers" {
    const MockServer = @import("mock_server.zig").MockServer;
    const io = std.testing.io;

    var server = try MockServer.init(io, "payload", .{
        .redirects = &.{
            .{ .path = "/h0", .location = "/h1" },
            .{ .path = "/h1", .location = "/h2" },
            .{ .path = "/h2", .location = "/h3" },
            .{ .path = "/h3", .location = "/h4" },
            .{ .path = "/h4", .location = "/object" },
        },
    });
    defer server.deinit(io);
    try server.start(io);

    var client: std.http.Client = .{ .allocator = std.testing.allocator, .io = io };
    defer client.deinit();
    var governor: Governor = .init(io, &client, .{ .name = "test", .rate_limits_with_503 = false, .retry = .{} });

    var start_buffer: [64]u8 = undefined;
    const start_url = try std.fmt.bufPrint(&start_buffer, "http://127.0.0.1:{d}/h0", .{server.port()});
    const noAuth = struct {
        fn f(_: void, _: []const u8) std.http.Client.Request.Headers.Value {
            return .default;
        }
    }.f;

    var chain: HeadChain = .{};
    const end = try chain.resolve(&governor, .{ .target = "h0", .start_url = start_url, .max_hops = max_redirects }, {}, noAuth);
    try std.testing.expectEqual(@as(?u64, "payload".len), end.size);
    try std.testing.expect(std.mem.endsWith(u8, end.url, "/object"));
    try server.stop(io);
}

test "an exchange canceled while it waits for the head returns Canceled, not a retry" {
    const MockServer = @import("mock_server.zig").MockServer;
    const io = std.testing.io;

    // The GET waits unanswered for a second one that never comes.
    var server = try MockServer.init(io, "object", .{ .barrier_gets = 2 });
    defer server.deinit(io);
    try server.start(io);

    var client: std.http.Client = .{ .allocator = std.testing.allocator, .io = io };
    defer client.deinit();
    var governor: Governor = .init(io, &client, .{ .name = "test", .rate_limits_with_503 = true, .retry = .{} });
    var url_buffer: [64]u8 = undefined;
    const uri: std.Uri = try .parse(try std.fmt.bufPrint(&url_buffer, "http://127.0.0.1:{d}/object", .{server.port()}));

    const Exchange = struct {
        // Unwatched, so that the cancel lands in the read rather than in `watched`.
        fn run(governor_: *Governor, uri_: std.Uri, result: *anyerror!Outcome(void)) void {
            var progress: std.atomic.Value(u64) = .init(0);
            result.* = roundTrip(void, .{ .governor = governor_, .spec = test_spec, .progress = &progress }, uri_, .{
                .extra_headers = &.{.{ .name = "Range", .value = "bytes=0-5" }},
            }, {}, consume);
        }

        fn consume(_: void, _: *std.http.Client.Response) anyerror!void {}
    };
    var result: anyerror!Outcome(void) = .{ .done = {} };
    var group: std.Io.Group = .init;
    try group.concurrent(io, Exchange.run, .{ &governor, uri, &result });
    try expectParked(io, &server, struct {
        fn parked(s: *const MockServer) bool {
            return s.active_gets.load(.acquire) == 1;
        }
    }.parked, 5000);
    group.cancel(io);
    try std.testing.expectError(error.Canceled, result);

    try server.stop(io);
}

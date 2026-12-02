//! TEMP benchmark: latency of `zml.Distributed.put` against its own server,
//! the way llmd's master publishes each step (28-byte value, keys `llmd/step/{i % 64}`).
//!
//!   bazel run //examples/kv_bench -- --iters=1000 --interval-us=50000 --address=10.0.0.1:18476
//!
//! `--poll` instead behaves like an llmd follower waiting for a step that never comes: it joins
//! as process 1 of 2 and `get`s a missing key forever, retrying every 500 us.

const std = @import("std");

const zml = @import("zml");

const log = std.log.scoped(.kv_bench);

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var address: std.Io.net.IpAddress = try .parseLiteral("127.0.0.1:18476");
    var iters: usize = 1000;
    var interval_us: u32 = 0;
    var poll = false;
    var client = false;
    var serve = false;
    var it = init.minimal.args.iterate();
    _ = it.skip();
    while (it.next()) |arg| {
        if (std.mem.startsWith(u8, arg, "--address=")) {
            address = try .parseLiteral(arg["--address=".len..]);
        } else if (std.mem.startsWith(u8, arg, "--iters=")) {
            iters = try std.fmt.parseInt(usize, arg["--iters=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--interval-us=")) {
            interval_us = try std.fmt.parseInt(u32, arg["--interval-us=".len..], 10);
        } else if (std.mem.eql(u8, arg, "--poll")) {
            poll = true;
        } else if (std.mem.eql(u8, arg, "--client")) {
            // Process 1: times puts then gets against the server at --address (another host).
            client = true;
        } else if (std.mem.eql(u8, arg, "--serve")) {
            // Process 0: only hosts the server at --address.
            serve = true;
        } else {
            log.err("unknown argument {s}", .{arg});
            return error.UnknownArgument;
        }
    }

    const remote = poll or client;
    // `Distributed` always brings up this process's GPU platform with the job.
    const distributed: *zml.Distributed = try .init(allocator, io, .cuda, .{
        .coordinator_address = address,
        .process_index = if (remote) 1 else 0,
        .process_count = if (remote or serve) 2 else 1,
        .retry_delay = .fromMicroseconds(if (std.c.getenv("POLL_US")) |v| std.fmt.parseInt(u32, std.mem.span(v), 10) catch 500 else 500),
    }, .{});
    defer distributed.deinit();

    if (serve) {
        log.info("serving on {f}", .{address});
        while (true) try io.sleep(.fromSeconds(3600), .awake);
    }

    if (poll) {
        while (true) {
            const value = distributed.get(allocator, "kv_bench/never", .fromSeconds(3600)) catch |err| switch (err) {
                error.DeadlineExceeded => continue,
                else => return err,
            };
            allocator.free(value);
        }
    }

    const value: [28]u8 = @splat(0);
    const samples = try allocator.alloc(u64, iters);
    defer allocator.free(samples);
    var key_buffer: [32]u8 = undefined;
    for (samples, 0..) |*sample, i| {
        const key = try std.fmt.bufPrint(&key_buffer, "llmd/step/{d}", .{i % 64});
        const start: std.Io.Timestamp = .now(io, .awake);
        try distributed.put(key, &value);
        sample.* = @intCast(start.untilNow(io, .awake).nanoseconds);
        if (interval_us > 0) try io.sleep(.fromMicroseconds(interval_us), .awake);
    }

    report("put", samples, interval_us);

    // Gets of the keys just written, so every get finds its value.
    for (samples, 0..) |*sample, i| {
        const key = try std.fmt.bufPrint(&key_buffer, "llmd/step/{d}", .{i % 64});
        const start: std.Io.Timestamp = .now(io, .awake);
        const got = try distributed.get(allocator, key, .fromSeconds(10));
        sample.* = @intCast(start.untilNow(io, .awake).nanoseconds);
        allocator.free(got);
        if (interval_us > 0) try io.sleep(.fromMicroseconds(interval_us), .awake);
    }
    report("get", samples, interval_us);
}

fn report(name: []const u8, samples: []u64, interval_us: u32) void {
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    const pct = struct {
        fn at(s: []const u64, p: f64) f64 {
            const index = @min(s.len - 1, @as(usize, @intFromFloat(p * @as(f64, @floatFromInt(s.len)))));
            return @as(f64, @floatFromInt(s[index])) / 1000.0;
        }
    }.at;
    log.info("{s} us: p10 {d:.1}  p50 {d:.1}  p90 {d:.1}  p99 {d:.1}  max {d:.1}  (n={d}, interval {d} us)", .{
        name, pct(samples, 0.10), pct(samples, 0.50), pct(samples, 0.90), pct(samples, 0.99), pct(samples, 1.0), samples.len, interval_us,
    });
}

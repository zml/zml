//! Control plane of a multi-process job, on XLA's gRPC distributed runtime:
//! the coordination service behind `jax.distributed`.

const std = @import("std");

const c = @import("c");
const pjrt = @import("pjrt");

const log = std.log.scoped(.@"zml/distributed");

pub const Error = pjrt.KeyValueStoreError || error{InconsistentValue};

/// Configuration of one process in a job with a fixed number of processes.
///
/// Every process in one job uses the same coordinator and process count.
/// Process 0 hosts the coordination service, so every job starts with an
/// empty key-value store.
pub const Config = struct {
    coordinator_address: std.Io.net.IpAddress,
    process_index: usize,
    process_count: usize,
    bind_address: ?std.Io.net.IpAddress = null,
    /// How long every process waits for the others to connect.
    startup_timeout: std.Io.Duration = .fromSeconds(120),
    operation_timeout: std.Io.Duration = .fromSeconds(30),
    shutdown_timeout: std.Io.Duration = .fromSeconds(30),
    /// How long the service waits for a silent process before failing the job.
    heartbeat_timeout: std.Io.Duration = .fromSeconds(100),

    fn validate(config: Config) error{InvalidConfiguration}!void {
        if (config.process_count == 0 or
            config.process_count > std.math.maxInt(i32) or
            config.process_index >= config.process_count or
            config.startup_timeout.nanoseconds <= 0 or
            config.operation_timeout.nanoseconds <= 0 or
            config.shutdown_timeout.nanoseconds <= 0 or
            config.heartbeat_timeout.nanoseconds <= 0)
        {
            return error.InvalidConfiguration;
        }
        if (config.bind_address) |address| {
            if (config.process_index != 0 or
                address.getPort() != config.coordinator_address.getPort())
            {
                return error.InvalidConfiguration;
            }
        }
    }
};

/// Process 0 hosts the service; every process owns a connected client.
///
/// gRPC runs on its own threads, so process 0 keeps serving while its caller
/// blocks, e.g. in PJRT. Every call is thread-safe. The service is not
/// recoverable: if a process stops heartbeating, XLA terminates the others.
pub const Coordinator = struct {
    allocator: std.mem.Allocator,
    config: Config,
    service: ?*c.zml_coordination_service,
    client: *c.zml_coordination_client,
    rendezvous_generation: std.atomic.Value(u64) = .init(0),

    /// Starts the service on process 0, then blocks until every process has
    /// connected or `config.startup_timeout` expires.
    pub fn init(allocator: std.mem.Allocator, config: Config) !Coordinator {
        try config.validate();

        var address_buf: [64]u8 = undefined;
        var service: ?*c.zml_coordination_service = null;
        if (config.process_index == 0) {
            const bind: std.Io.net.IpAddress = config.bind_address orelse
                switch (config.coordinator_address) {
                    .ip4 => |address| .{ .ip4 = .unspecified(address.port) },
                    .ip6 => |address| .{ .ip6 = .unspecified(address.port) },
                };
            const options: c.zml_coordination_service_options = .{
                .num_nodes = @intCast(config.process_count),
                .heartbeat_timeout_ms = config.heartbeat_timeout.toMilliseconds(),
                .cluster_register_timeout_ms = config.startup_timeout.toMilliseconds(),
                .shutdown_timeout_ms = config.shutdown_timeout.toMilliseconds(),
            };
            var err: c.zig_slice = undefined;
            try check(c.zml_coordination_service_start(try formatAddress(&address_buf, bind), &options, &service, &err), err);
        }
        errdefer if (service) |s| c.zml_coordination_service_destroy(s);

        const options: c.zml_coordination_client_options = .{
            .node_id = @intCast(config.process_index),
            .rpc_timeout_ms = config.operation_timeout.toMilliseconds(),
            .init_timeout_ms = config.startup_timeout.toMilliseconds(),
            .shutdown_timeout_ms = config.shutdown_timeout.toMilliseconds(),
            .heartbeat_timeout_ms = config.heartbeat_timeout.toMilliseconds(),
        };
        var client: ?*c.zml_coordination_client = null;
        var err: c.zig_slice = undefined;
        try check(c.zml_coordination_client_connect(try formatAddress(&address_buf, config.coordinator_address), &options, &client, &err), err);

        return .{
            .allocator = allocator,
            .config = config,
            .service = service,
            .client = client.?,
        };
    }

    /// Blocks until every process has called `deinit` or
    /// `config.shutdown_timeout` expires, then stops the service on process 0.
    pub fn deinit(self: *Coordinator) void {
        var err: c.zig_slice = undefined;
        check(c.zml_coordination_client_shutdown(self.client, &err), err) catch |e| {
            log.err("Coordination client shutdown failed on process {}: {}", .{ self.config.process_index, e });
        };
        c.zml_coordination_client_destroy(self.client);
        if (self.service) |service| c.zml_coordination_service_destroy(service);
    }

    /// Callbacks for a multi-process PJRT client; `self` must outlive it.
    pub fn keyValueStore(self: *Coordinator) pjrt.KeyValueStore {
        return .{ .user_arg = self, .get = kvGet, .try_get = kvTryGet, .put = kvPut };
    }

    /// Publishes `value` under `key`, replacing any earlier value.
    pub fn put(self: *Coordinator, key: []const u8, value: []const u8) pjrt.KeyValueStoreError!void {
        var err: c.zig_slice = undefined;
        try check(c.zml_coordination_client_set(self.client, slice(key), slice(value), &err), err);
        log.info("process {d} put {s} ({d} B): {f}", .{ self.config.process_index, key, value.len, Preview{ .bytes = value } });
    }

    /// Waits up to `timeout` for `key` and returns its value, owned by the caller.
    pub fn get(self: *Coordinator, allocator: std.mem.Allocator, key: []const u8, timeout: std.Io.Duration) pjrt.KeyValueStoreError![]u8 {
        return self.getMs(allocator, key, timeout.toMilliseconds());
    }

    /// Returns null at once when `key` is missing.
    fn tryGet(self: *Coordinator, allocator: std.mem.Allocator, key: []const u8) pjrt.KeyValueStoreError!?[]u8 {
        var value: c.zig_slice = undefined;
        var err: c.zig_slice = undefined;
        check(c.zml_coordination_client_try_get(self.client, slice(key), &value, &err), err) catch |e| switch (e) {
            error.NotFound => return null,
            else => return e,
        };
        const result = try take(allocator, value);
        log.info("process {d} got {s} ({d} B): {f}", .{ self.config.process_index, key, result.len, Preview{ .bytes = result } });
        return result;
    }

    /// Blocks until every process reaches `name`. The underlying barrier ids are
    /// one-shot; a generation counter makes names reusable, provided every
    /// process runs `barrier` and `consensus` in the same order.
    pub fn barrier(self: *Coordinator, name: []const u8, timeout: std.Io.Duration) Error!void {
        const id = try self.rendezvousName("barrier", name);
        defer self.allocator.free(id);
        var err: c.zig_slice = undefined;
        return check(c.zml_coordination_client_wait_at_barrier(self.client, slice(id), timeout.toMilliseconds(), &err), err);
    }

    /// Requires every process to publish the same value.
    pub fn consensus(self: *Coordinator, name: []const u8, value: []const u8, timeout: std.Io.Duration) Error!void {
        const prefix = try self.rendezvousName("consensus", name);
        defer self.allocator.free(prefix);

        const own_key = try processKey(self.allocator, prefix, self.config.process_index);
        defer self.allocator.free(own_key);
        try self.put(own_key, value);

        var inconsistent = false;
        for (0..self.config.process_count) |process_index| {
            const key = try processKey(self.allocator, prefix, process_index);
            defer self.allocator.free(key);
            const other = try self.get(self.allocator, key, timeout);
            defer self.allocator.free(other);
            inconsistent = inconsistent or !std.mem.eql(u8, value, other);
        }
        if (inconsistent) return error.InconsistentValue;
    }

    fn rendezvousName(self: *Coordinator, kind: []const u8, name: []const u8) Error![]u8 {
        const generation = self.rendezvous_generation.fetchAdd(1, .seq_cst);
        return std.fmt.allocPrint(self.allocator, "zml/{s}/{d}/{s}", .{ kind, generation, name }) catch error.OutOfMemory;
    }

    fn getMs(self: *Coordinator, allocator: std.mem.Allocator, key: []const u8, timeout_ms: i64) pjrt.KeyValueStoreError![]u8 {
        var value: c.zig_slice = undefined;
        var err: c.zig_slice = undefined;
        try check(c.zml_coordination_client_get(self.client, slice(key), timeout_ms, &value, &err), err);
        const result = try take(allocator, value);
        log.info("process {d} got {s} ({d} B): {f}", .{ self.config.process_index, key, result.len, Preview{ .bytes = result } });
        return result;
    }

    fn kvGet(user_arg: *anyopaque, allocator: std.mem.Allocator, key: []const u8, timeout_ms: c_int) pjrt.KeyValueStoreError![]u8 {
        const self: *Coordinator = @ptrCast(@alignCast(user_arg));
        return self.getMs(allocator, key, timeout_ms);
    }

    fn kvTryGet(user_arg: *anyopaque, allocator: std.mem.Allocator, key: []const u8) pjrt.KeyValueStoreError!?[]u8 {
        const self: *Coordinator = @ptrCast(@alignCast(user_arg));
        return self.tryGet(allocator, key);
    }

    fn kvPut(user_arg: *anyopaque, key: []const u8, value: []const u8) pjrt.KeyValueStoreError!void {
        const self: *Coordinator = @ptrCast(@alignCast(user_arg));
        return self.put(key, value);
    }
};

/// Maps an `absl::StatusCode` returned by the shim, and frees its message.
fn check(code: c_int, err: c.zig_slice) pjrt.KeyValueStoreError!void {
    if (code == 0) return;
    defer c.zml_coordination_free(err);
    const result: pjrt.KeyValueStoreError = switch (code) {
        4 => error.DeadlineExceeded,
        5 => error.NotFound,
        8 => error.OutOfMemory,
        14 => error.Unavailable,
        else => error.Internal,
    };
    // PJRT polls missing keys with try_get.
    if (result != error.NotFound) {
        const message: []const u8 = if (err.ptr) |ptr| @as([*]const u8, @ptrCast(ptr))[0..err.len] else "";
        log.err("Coordination service error {}: {s}", .{ code, message });
    }
    return result;
}

/// Store values are mostly serialized protos: printable ASCII is kept, other
/// bytes are escaped, and long values are truncated.
const Preview = struct {
    bytes: []const u8,
    const max_len = 512;

    pub fn format(self: Preview, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        const shown = self.bytes[0..@min(self.bytes.len, max_len)];
        for (shown) |b| switch (b) {
            '\\' => try writer.writeAll("\\\\"),
            ' '...'[', ']'...'~' => try writer.writeByte(b),
            else => try writer.print("\\x{x:0>2}", .{b}),
        };
        if (self.bytes.len > max_len) try writer.print("... ({d} more B)", .{self.bytes.len - max_len});
    }
};

/// Moves a malloc'd shim value into `allocator`.
fn take(allocator: std.mem.Allocator, value: c.zig_slice) pjrt.KeyValueStoreError![]u8 {
    defer c.zml_coordination_free(value);
    const bytes: [*]const u8 = @ptrCast(value.ptr.?);
    return allocator.dupe(u8, bytes[0..value.len]) catch error.OutOfMemory;
}

fn slice(bytes: []const u8) c.zig_slice {
    return .{ .ptr = @ptrCast(@constCast(bytes.ptr)), .len = bytes.len };
}

fn formatAddress(buf: []u8, address: std.Io.net.IpAddress) error{NoSpaceLeft}!c.zig_slice {
    return slice(try std.fmt.bufPrint(buf, "{f}", .{address}));
}

fn processKey(allocator: std.mem.Allocator, prefix: []const u8, process_index: usize) Error![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/{d}", .{ prefix, process_index }) catch error.OutOfMemory;
}

const TestProcess = struct {
    config: Config,
    result: anyerror!void = {},

    fn run(self: *TestProcess) void {
        self.result = self.runInner();
    }

    fn runInner(self: *TestProcess) !void {
        const allocator = std.heap.c_allocator;
        var coordinator: Coordinator = try .init(allocator, self.config);
        defer coordinator.deinit();
        const index = self.config.process_index;
        const timeout = self.config.operation_timeout;

        try std.testing.expectEqual(null, try coordinator.tryGet(allocator, "missing"));

        var own_buf: [16]u8 = undefined;
        try coordinator.put(try std.fmt.bufPrint(&own_buf, "key/{d}", .{index}), "");
        try coordinator.put("shared", "first");
        try coordinator.barrier("published", timeout);

        for (0..self.config.process_count) |other| {
            var key_buf: [16]u8 = undefined;
            const value = try coordinator.get(allocator, try std.fmt.bufPrint(&key_buf, "key/{d}", .{other}), timeout);
            defer allocator.free(value);
            try std.testing.expectEqualStrings("", value);
        }

        // Same name twice: generations keep the barriers apart.
        try coordinator.barrier("read", timeout);
        if (index == 0) try coordinator.put("shared", "second");
        try coordinator.barrier("read", timeout);
        const shared = (try coordinator.tryGet(allocator, "shared")).?;
        defer allocator.free(shared);
        try std.testing.expectEqualStrings("second", shared);

        try coordinator.consensus("same", "value", timeout);
        try std.testing.expectError(error.InconsistentValue, coordinator.consensus("different", if (index == 0) "a" else "b", timeout));
    }
};

test Coordinator {
    // Spread concurrent test runs over ports.
    const port: u16 = @intCast(20000 + @mod(std.c.getpid(), 20000));
    var processes: [3]TestProcess = undefined;
    for (&processes, 0..) |*process, index| process.* = .{ .config = .{
        .coordinator_address = .{ .ip4 = .loopback(port) },
        .process_index = index,
        .process_count = processes.len,
        .startup_timeout = .fromSeconds(30),
        .operation_timeout = .fromSeconds(30),
        .shutdown_timeout = .fromSeconds(30),
    } };

    var threads: [processes.len]std.Thread = undefined;
    for (&threads, &processes) |*thread, *process| thread.* = try .spawn(.{}, TestProcess.run, .{process});
    for (threads) |thread| thread.join();
    for (processes) |process| try process.result;
}

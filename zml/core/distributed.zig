const std = @import("std");

const pjrt = @import("pjrt");
const stdx = @import("stdx");

const kv_store = @import("distributed/kv_store.zig");
const platform_ = @import("platform.zig");
const Platform = platform_.Platform;
const Target = platform_.Target;

const log = std.log.scoped(.@"zml/distributed");

/// Multi-process job: owns the key-value control plane and every platform
/// created through it.
///
/// Process 0 owns the server; every process owns an immutable client.
/// `Distributed` is heap-allocated so platforms can borrow it and PJRT
/// key-value callbacks can point into it.
///
/// The client and the server run on their own threads, not on the caller's
/// `Io`: PJRT calls that wait on the store (client creation, compilation, the
/// first execution's NCCL setup) block their calling thread, and process 0
/// must keep serving the other processes, and its own PJRT clients, meanwhile.
pub const Distributed = struct {
    allocator: std.mem.Allocator,
    /// Caller's `Io`, used to create platforms.
    io: std.Io,
    config: Config,
    threaded: std.Io.Threaded,
    client: kv_store.Client,
    key_value_store: pjrt.KeyValueStore,
    server: ?kv_store.Server,
    rendezvous_generation: std.atomic.Value(u64) = .init(0),
    platforms: std.enums.EnumArray(Target, ?*Platform) = .initFill(null),
    /// Targets in creation order; platforms are destroyed in reverse.
    creation_order: stdx.BoundedArray(Target, std.enums.values(Target).len) = .empty,
    /// One view per target, so PJRT clients sharing the store never collide.
    /// Each must outlive its PJRT client.
    key_value_views: std.enums.EnumArray(Target, KeyValueView) = .initUndefined(),

    pub const Error = kv_store.Error || error{InconsistentValue};

    /// Fixed-size distributed process configuration.
    ///
    /// Every process in one job uses the same coordinator and process count.
    /// Process 0 hosts the key-value store, so every job starts with an empty one.
    pub const Config = struct {
        coordinator_address: std.Io.net.IpAddress,
        process_index: usize,
        process_count: usize,
        bind_address: ?std.Io.net.IpAddress = null,
        startup_timeout: std.Io.Duration = .fromSeconds(120),
        operation_timeout: std.Io.Duration = .fromSeconds(30),
        shutdown_timeout: std.Io.Duration = .fromSeconds(30),
        retry_delay: std.Io.Duration = .fromMilliseconds(50),
        max_key_bytes: usize = 64 * 1024,
        max_value_bytes: usize = 16 * 1024 * 1024,
        max_connections: usize = 64,
    };

    pub fn init(allocator: std.mem.Allocator, io: std.Io, config: Config) Error!*Distributed {
        try validateConfig(config);

        const self = allocator.create(Distributed) catch return error.OutOfMemory;
        errdefer allocator.destroy(self);

        const options: kv_store.Options = .{
            .startup_timeout = config.startup_timeout,
            .operation_timeout = config.operation_timeout,
            .retry_delay = config.retry_delay,
            .max_key_bytes = config.max_key_bytes,
            .max_value_bytes = config.max_value_bytes,
            .max_connections = config.max_connections,
        };
        self.* = .{
            .allocator = allocator,
            .io = io,
            .config = config,
            // Unlimited async: each server connection gets its own thread
            // instead of running inline on the accept thread.
            .threaded = .init(allocator, .{ .async_limit = .unlimited }),
            .client = undefined,
            .key_value_store = undefined,
            .server = null,
        };
        errdefer self.threaded.deinit();
        const kv_io = self.threaded.io();
        self.client = .init(kv_io, config.coordinator_address, options);
        self.key_value_store = self.client.keyValueStore();

        if (config.process_index == 0) {
            const address: std.Io.net.IpAddress = config.bind_address orelse
                switch (config.coordinator_address) {
                    .ip4 => |address| .{ .ip4 = .unspecified(address.port) },
                    .ip6 => |address| .{ .ip6 = .unspecified(address.port) },
                };

            self.server = try .init(allocator, kv_io, address, options);
            errdefer if (self.server) |*server| server.deinit();
            try self.server.?.start();
        }
        return self;
    }

    /// Destroys every platform in reverse creation order, then stops the
    /// key-value client and the server. Process 0's server outlives all of its
    /// platforms, so followers can finish their ordered shutdown against it.
    pub fn deinit(self: *Distributed) void {
        while (self.creation_order.pop()) |target| {
            const platform_ptr = self.platforms.get(target).?;
            self.platforms.set(target, null);
            platform_.destroy(platform_ptr);
        }
        if (self.server) |*server| server.deinit();
        self.threaded.deinit();
        self.allocator.destroy(self);
    }

    /// Creates this process's platform for `target`, at most once per target.
    /// Every process must request the same targets in the same order.
    /// The platform is owned by `self` and destroyed by `deinit`.
    pub fn platform(self: *Distributed, target: Target, options: platform_.CreateOptions) !*Platform {
        switch (target) {
            .cuda, .rocm => {},
            // TODO: allow .cpu as a process-local platform.
            else => return error.UnsupportedDistributedTarget,
        }
        if (self.platforms.get(target) != null) return error.PlatformAlreadyCreated;

        const view = self.key_value_views.getPtr(target);
        view.* = .{ .prefix = @tagName(target), .inner = &self.key_value_store };
        view.store = view.keyValueStore();
        const created = try platform_.create(self.allocator, self.io, target, options, self, &view.store);
        self.platforms.set(target, created);
        self.creation_order.appendAssumeCapacity(target);
        return created;
    }

    pub fn processIndex(self: *const Distributed) usize {
        return self.config.process_index;
    }

    pub fn processCount(self: *const Distributed) usize {
        return self.config.process_count;
    }

    /// Publishes `value` under `key` for every process, replacing any earlier
    /// value. Keys share the store with the job's own `rendezvous/` and
    /// `shutdown/` keys, and with PJRT clients' `<target>/` keys.
    pub fn put(self: *Distributed, key: []const u8, value: []const u8) Error!void {
        return self.client.put(key, value);
    }

    /// Waits up to `timeout` for `key` to be published and returns its value,
    /// owned by the caller.
    pub fn get(self: *Distributed, allocator: std.mem.Allocator, key: []const u8, timeout: std.Io.Duration) Error![]u8 {
        return self.client.get(allocator, key, timeout);
    }

    /// Synchronizes every process at a reusable, generation-safe name.
    pub fn barrier(self: *Distributed, name: []const u8) Error!void {
        return self.rendezvousUntil(name, null, self.deadline(self.config.operation_timeout));
    }

    /// Requires every process to publish the same value.
    pub fn consensus(self: *Distributed, name: []const u8, value: []const u8) Error!void {
        return self.rendezvousUntil(name, value, self.deadline(self.config.operation_timeout));
    }

    /// Destroys follower PJRT clients before process 0 destroys its client.
    ///
    /// The key-value client remains alive after follower destruction, so
    /// followers can acknowledge completion while process 0 still services
    /// PJRT coordination requests.
    pub fn destroyPjrtClient(self: *Distributed, target: Target, api: *const pjrt.Api, pjrt_client: *pjrt.Client) Error!void {
        const deadline_ = self.deadline(self.config.shutdown_timeout);
        self.rendezvousUntil("shutdown-ready", null, deadline_) catch |err| {
            pjrt_client.deinit(api);
            return err;
        };

        const prefix = std.fmt.allocPrint(self.allocator, "shutdown/{s}/client-destroyed", .{@tagName(target)}) catch {
            pjrt_client.deinit(api);
            return error.OutOfMemory;
        };
        defer self.allocator.free(prefix);
        if (self.config.process_index != 0) {
            pjrt_client.deinit(api);
            const key = try processKey(self.allocator, prefix, self.config.process_index);
            defer self.allocator.free(key);
            return self.client.putUntil(key, "", deadline_);
        }
        defer pjrt_client.deinit(api);
        for (1..self.config.process_count) |process_index| {
            const key = try processKey(self.allocator, prefix, process_index);
            defer self.allocator.free(key);
            const value = try self.client.getUntil(self.allocator, key, deadline_);
            self.allocator.free(value);
        }
    }

    fn deadline(self: *const Distributed, timeout: std.Io.Duration) std.Io.Timestamp {
        return std.Io.Clock.awake.now(self.client.io).addDuration(timeout);
    }

    fn rendezvousUntil(self: *Distributed, name: []const u8, expected: ?[]const u8, deadline_: std.Io.Timestamp) Error!void {
        if (name.len == 0) return error.InvalidRequest;
        if (self.server) |*server| try server.check();
        const generation = self.rendezvous_generation.fetchAdd(1, .seq_cst);
        const prefix = std.fmt.allocPrint(
            self.allocator,
            "rendezvous/{d}/{d}/{s}",
            .{ generation, name.len, name },
        ) catch return error.OutOfMemory;
        defer self.allocator.free(prefix);

        const own_key = try processKey(self.allocator, prefix, self.config.process_index);
        defer self.allocator.free(own_key);
        try self.client.putUntil(own_key, expected orelse "", deadline_);

        for (0..self.config.process_count) |process_index| {
            const key = try processKey(self.allocator, prefix, process_index);
            defer self.allocator.free(key);
            const value = try self.client.getUntil(self.allocator, key, deadline_);
            const matches = expected == null or std.mem.eql(u8, expected.?, value);
            self.allocator.free(value);
            if (!matches) return error.InconsistentValue;
        }
    }
};

/// Forwards to `inner` with every key prefixed by `<prefix>/`.
const KeyValueView = struct {
    prefix: []const u8,
    inner: *const pjrt.KeyValueStore,
    store: pjrt.KeyValueStore = undefined,

    fn keyValueStore(self: *KeyValueView) pjrt.KeyValueStore {
        return .{ .user_arg = self, .get = get, .try_get = tryGet, .put = put };
    }

    fn fullKey(self: *const KeyValueView, allocator: std.mem.Allocator, key: []const u8) pjrt.KeyValueStoreError![]u8 {
        return std.mem.concat(allocator, u8, &.{ self.prefix, "/", key }) catch error.OutOfMemory;
    }

    fn get(user_arg: *anyopaque, allocator: std.mem.Allocator, key: []const u8, timeout_ms: c_int) pjrt.KeyValueStoreError![]u8 {
        const self: *const KeyValueView = @ptrCast(@alignCast(user_arg));
        const full_key = try self.fullKey(allocator, key);
        defer allocator.free(full_key);
        return self.inner.get(self.inner.user_arg, allocator, full_key, timeout_ms);
    }

    fn tryGet(user_arg: *anyopaque, allocator: std.mem.Allocator, key: []const u8) pjrt.KeyValueStoreError!?[]u8 {
        const self: *const KeyValueView = @ptrCast(@alignCast(user_arg));
        const full_key = try self.fullKey(allocator, key);
        defer allocator.free(full_key);
        return self.inner.try_get(self.inner.user_arg, allocator, full_key);
    }

    fn put(user_arg: *anyopaque, key: []const u8, value: []const u8) pjrt.KeyValueStoreError!void {
        const self: *const KeyValueView = @ptrCast(@alignCast(user_arg));
        const full_key = try self.fullKey(std.heap.c_allocator, key);
        defer std.heap.c_allocator.free(full_key);
        return self.inner.put(self.inner.user_arg, full_key, value);
    }
};

fn validateConfig(config: Distributed.Config) Distributed.Error!void {
    if (config.process_count == 0 or
        config.process_index >= config.process_count or
        config.max_key_bytes == 0 or
        config.max_key_bytes > std.math.maxInt(u32) or
        config.max_value_bytes == 0 or
        config.max_value_bytes > std.math.maxInt(u32) or
        config.max_connections == 0 or
        config.startup_timeout.nanoseconds <= 0 or
        config.operation_timeout.nanoseconds <= 0 or
        config.shutdown_timeout.nanoseconds <= 0 or
        config.retry_delay.nanoseconds <= 0)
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

fn processKey(allocator: std.mem.Allocator, prefix: []const u8, process_index: usize) Distributed.Error![]u8 {
    return std.fmt.allocPrint(allocator, "{s}/{d}", .{ prefix, process_index }) catch error.OutOfMemory;
}

test "KeyValueView prefixes keys" {
    const Fake = struct {
        last_key: [64]u8 = undefined,
        last_len: usize = 0,

        fn record(user_arg: *anyopaque, key: []const u8) void {
            const self: *@This() = @ptrCast(@alignCast(user_arg));
            @memcpy(self.last_key[0..key.len], key);
            self.last_len = key.len;
        }
        fn get(user_arg: *anyopaque, allocator: std.mem.Allocator, key: []const u8, _: c_int) pjrt.KeyValueStoreError![]u8 {
            record(user_arg, key);
            return allocator.dupe(u8, "v") catch error.OutOfMemory;
        }
        fn tryGet(user_arg: *anyopaque, _: std.mem.Allocator, key: []const u8) pjrt.KeyValueStoreError!?[]u8 {
            record(user_arg, key);
            return null;
        }
        fn put(user_arg: *anyopaque, key: []const u8, _: []const u8) pjrt.KeyValueStoreError!void {
            record(user_arg, key);
        }
    };
    var fake: Fake = .{};
    const inner: pjrt.KeyValueStore = .{ .user_arg = &fake, .get = Fake.get, .try_get = Fake.tryGet, .put = Fake.put };
    var view: KeyValueView = .{ .prefix = "cuda", .inner = &inner };
    view.store = view.keyValueStore();
    const store = &view.store;

    try store.put(store.user_arg, "k", "");
    try std.testing.expectEqualStrings("cuda/k", fake.last_key[0..fake.last_len]);
    try std.testing.expectEqual(null, try store.try_get(store.user_arg, std.testing.allocator, "t"));
    try std.testing.expectEqualStrings("cuda/t", fake.last_key[0..fake.last_len]);
    const value = try store.get(store.user_arg, std.testing.allocator, "g", 0);
    defer std.testing.allocator.free(value);
    try std.testing.expectEqualStrings("cuda/g", fake.last_key[0..fake.last_len]);
}

test Distributed {
    std.testing.refAllDecls(Distributed);
}

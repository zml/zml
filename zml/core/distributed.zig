const std = @import("std");

const pjrt = @import("pjrt");

const kv_store = @import("distributed/kv_store.zig");
const platform_ = @import("platform.zig");
const Platform = platform_.Platform;
const Target = platform_.Target;

const log = std.log.scoped(.@"zml/distributed");

/// Multi-process job: owns the key-value control plane and this process's
/// platform.
///
/// Process 0 owns the server; every process owns an immutable client.
/// `Distributed` is heap-allocated so its platform can borrow it and PJRT
/// key-value callbacks can point into it.
///
/// The client and the server run on their own threads, not on the caller's
/// `Io`: PJRT calls that wait on the store (client creation, compilation, the
/// first execution's NCCL setup) block their calling thread, and process 0
/// must keep serving the other processes, and its own PJRT clients, meanwhile.
pub const Distributed = struct {
    allocator: std.mem.Allocator,
    /// Caller's `Io`, the one the platform was created with.
    io: std.Io,
    config: Config,
    threaded: std.Io.Threaded,
    client: kv_store.Client,
    key_value_store: pjrt.KeyValueStore,
    server: ?kv_store.Server,
    rendezvous_generation: std.atomic.Value(u64) = .init(0),
    /// Owned: destroyed by `deinit` before the key-value store.
    platform: *Platform,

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

    /// Joins the job, then creates this process's `target` platform on it.
    /// CUDA and ROCm only: XLA's GPU PJRT client runs collectives across
    /// processes through NCCL/RCCL.
    pub fn init(allocator: std.mem.Allocator, io: std.Io, target: Target, config: Config, options: platform_.CreateOptions) !*Distributed {
        switch (target) {
            .cuda, .rocm => {},
            else => return error.UnsupportedDistributedTarget,
        }
        try validateConfig(config);

        const self = allocator.create(Distributed) catch return error.OutOfMemory;
        errdefer allocator.destroy(self);

        const kv_options: kv_store.Options = .{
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
            .platform = undefined,
        };
        errdefer self.threaded.deinit();
        const kv_io = self.threaded.io();
        self.client = .init(kv_io, config.coordinator_address, kv_options);
        self.key_value_store = self.client.keyValueStore();

        if (config.process_index == 0) {
            const address: std.Io.net.IpAddress = config.bind_address orelse
                switch (config.coordinator_address) {
                    .ip4 => |address| .{ .ip4 = .unspecified(address.port) },
                    .ip6 => |address| .{ .ip6 = .unspecified(address.port) },
                };

            self.server = try .init(allocator, kv_io, address, kv_options);
        }
        errdefer if (self.server) |*server| server.deinit();
        if (self.server) |*server| try server.start();

        self.platform = try Platform.initDistributed(allocator, io, target, options, self);
        return self;
    }

    /// Destroys the platform in the job-wide shutdown order, then stops the
    /// key-value client and the server.
    pub fn deinit(self: *Distributed) void {
        self.deinitPlatform() catch |err| {
            log.err("Distributed platform shutdown failed on process {}: {}", .{ self.config.process_index, err });
        };
        if (self.server) |*server| server.deinit();
        self.threaded.deinit();
        self.allocator.destroy(self);
    }

    pub fn processIndex(self: *const Distributed) usize {
        return self.config.process_index;
    }

    pub fn processCount(self: *const Distributed) usize {
        return self.config.process_count;
    }

    /// Publishes `value` under `key` for every process, replacing any earlier
    /// value. Keys share the store with the job's own `rendezvous/` and
    /// `shutdown/` keys, and with the PJRT client's keys.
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

    /// Frees follower platforms before process 0 frees its own: process 0's
    /// PJRT client serves the others' coordination until they are gone.
    /// The key-value client outlives the platform, so followers can still
    /// acknowledge. The platform is freed exactly once, even on error.
    fn deinitPlatform(self: *Distributed) Error!void {
        const deadline_ = self.deadline(self.config.shutdown_timeout);
        self.rendezvousUntil("shutdown-ready", null, deadline_) catch |err| {
            self.platform.deinit(self.allocator, self.io);
            return err;
        };

        const prefix = "shutdown/client-destroyed";
        if (self.config.process_index != 0) {
            self.platform.deinit(self.allocator, self.io);
            const key = try processKey(self.allocator, prefix, self.config.process_index);
            defer self.allocator.free(key);
            return self.client.putUntil(key, "", deadline_);
        }
        defer self.platform.deinit(self.allocator, self.io);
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

test Distributed {
    std.testing.refAllDecls(Distributed);
}

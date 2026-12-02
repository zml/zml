const std = @import("std");

const pjrt = @import("pjrt");

const coordination = @import("distributed/coordination.zig");
const platform_ = @import("platform.zig");
const Platform = platform_.Platform;
const Target = platform_.Target;

/// Multi-process job: owns the control plane and this process's platform.
///
/// The control plane is XLA's gRPC coordination service, the one behind
/// `jax.distributed`: process 0 hosts it, and every process connects to it.
/// `Distributed` is heap-allocated so its platform can borrow it and PJRT
/// key-value callbacks can point into it.
pub const Distributed = struct {
    allocator: std.mem.Allocator,
    /// Caller's `Io`, the one the platform was created with.
    io: std.Io,
    coordinator: coordination.Coordinator,
    key_value_store: pjrt.KeyValueStore,
    /// Owned: destroyed by `deinit` before the coordinator.
    platform: *Platform,

    pub const Error = coordination.Error;
    pub const Config = coordination.Config;

    /// Joins the job, then creates this process's `target` platform on it.
    /// CUDA, ROCm and TPU only: XLA's GPU PJRT client runs collectives across
    /// processes through NCCL/RCCL; libtpu joins slices over DCN when the
    /// `MEGASCALE_*` environment variables are set.
    pub fn init(allocator: std.mem.Allocator, io: std.Io, target: Target, config: Config, options: platform_.CreateOptions) !*Distributed {
        switch (target) {
            .cuda, .rocm, .tpu => {},
            else => return error.UnsupportedDistributedTarget,
        }

        const self = allocator.create(Distributed) catch return error.OutOfMemory;
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .io = io,
            .coordinator = try .init(allocator, config),
            .key_value_store = undefined,
            .platform = undefined,
        };
        errdefer self.coordinator.deinit();
        self.key_value_store = self.coordinator.keyValueStore();

        self.platform = try Platform.initDistributed(allocator, io, target, options, self);
        return self;
    }

    /// Destroys the platform, then leaves the job: the coordinator's
    /// shutdown waits for every process, so process 0 keeps serving until
    /// the others are done. Platforms can be destroyed in any order.
    pub fn deinit(self: *Distributed) void {
        self.platform.deinit(self.allocator, self.io);
        self.coordinator.deinit();
        self.allocator.destroy(self);
    }

    pub fn processIndex(self: *const Distributed) usize {
        return self.coordinator.config.process_index;
    }

    pub fn processCount(self: *const Distributed) usize {
        return self.coordinator.config.process_count;
    }

    /// Publishes `value` under `key` for every process, replacing any earlier
    /// value. Keys share the store with the job's own `zml/` keys, and with
    /// the PJRT client's keys.
    pub fn put(self: *Distributed, key: []const u8, value: []const u8) Error!void {
        return self.coordinator.put(key, value);
    }

    /// Waits up to `timeout` for `key` to be published and returns its value,
    /// owned by the caller.
    pub fn get(self: *Distributed, allocator: std.mem.Allocator, key: []const u8, timeout: std.Io.Duration) Error![]u8 {
        return self.coordinator.get(allocator, key, timeout);
    }

    /// Synchronizes every process at a reusable, generation-safe name.
    pub fn barrier(self: *Distributed, name: []const u8) Error!void {
        return self.coordinator.barrier(name, self.coordinator.config.operation_timeout);
    }

    /// Requires every process to publish the same value.
    pub fn consensus(self: *Distributed, name: []const u8, value: []const u8) Error!void {
        return self.coordinator.consensus(name, value, self.coordinator.config.operation_timeout);
    }
};

test Distributed {
    std.testing.refAllDecls(Distributed);
    _ = coordination;
}

const std = @import("std");

const pjrt = @import("pjrt");
const zml = @import("zml/core");

const coordination = @import("coordination.zig");

/// Multi-process job: owns the control plane. Pass `platformOptions()` as
/// `CreateOptions.distributed` to create this process's platform on the job.
///
/// The control plane is XLA's gRPC coordination service, the one behind
/// `jax.distributed`: process 0 hosts it, and every process connects to it.
/// `Distributed` is heap-allocated so platforms can borrow it and PJRT
/// key-value callbacks can point into it.
pub const Distributed = struct {
    allocator: std.mem.Allocator,
    coordinator: coordination.Coordinator,
    key_value_store: pjrt.KeyValueStore,

    pub const Error = coordination.Error;
    pub const Config = coordination.Config;

    pub fn init(allocator: std.mem.Allocator, config: Config) !*Distributed {
        const self = allocator.create(Distributed) catch return error.OutOfMemory;
        errdefer allocator.destroy(self);
        self.* = .{
            .allocator = allocator,
            .coordinator = try .init(config),
            .key_value_store = undefined,
        };
        errdefer self.coordinator.deinit();
        self.key_value_store = self.coordinator.keyValueStore();
        return self;
    }

    /// Leaves the job: the coordinator's shutdown waits for every process, so
    /// process 0 keeps serving until the others are done. Platforms created
    /// on the job must be destroyed first.
    pub fn deinit(self: *Distributed) void {
        self.coordinator.deinit();
        self.allocator.destroy(self);
    }

    /// What a platform needs to join this job. The platform borrows the
    /// key-value store, so `self` must outlive it.
    pub fn platformOptions(self: *const Distributed) zml.platform.CreateOptions.Distributed {
        return .{
            .process_index = @intCast(self.processIndex()),
            .process_count = @intCast(self.processCount()),
            .key_value_store = &self.key_value_store,
        };
    }

    pub fn processIndex(self: *const Distributed) usize {
        return self.coordinator.config.process_index;
    }

    pub fn processCount(self: *const Distributed) usize {
        return self.coordinator.config.process_count;
    }

    /// Publishes `value` under `key` for every process. As in XLA, a key is set
    /// once: setting it again fails with `error.AlreadyExists`. Keys share the
    /// store with zml's `zml/` keys and with PJRT clients' keys, which start
    /// with their target's name and `:`.
    pub fn put(self: *Distributed, key: []const u8, value: []const u8) Error!void {
        return self.coordinator.put(key, value);
    }

    /// Waits up to `timeout` for `key` to be published and returns its value,
    /// owned by the caller.
    pub fn get(self: *Distributed, allocator: std.mem.Allocator, key: []const u8, timeout: std.Io.Duration) Error![]u8 {
        return self.coordinator.get(allocator, key, timeout);
    }

    /// Synchronizes every process at `name`, waiting up to `timeout` for the
    /// others. A name can be used again once its previous barrier has passed.
    pub fn barrier(self: *Distributed, name: []const u8, timeout: std.Io.Duration) Error!void {
        return self.coordinator.barrier(name, timeout);
    }
};

test Distributed {
    std.testing.refAllDecls(Distributed);
    _ = coordination;
}

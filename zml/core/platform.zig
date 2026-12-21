const std = @import("std");
const builtin = @import("builtin");

const c = @import("c");
const constants = @import("zml/constants");
const pjrt = @import("pjrt");
const profiler_ = @import("zml/profiling").profiler;
const stdx = @import("stdx");
pub const Target = @import("platforms").Platform;

const Exe = @import("exe.zig").Exe;
const pjrtx = @import("pjrtx.zig");
const Sharding = @import("Sharding.zig");
const zml = @import("core.zig");

const log = std.log.scoped(.zml);

var api_map: std.enums.EnumArray(Target, ?*const pjrt.Api) = .initFill(null);

fn disableXlaLogs() void {
    // https://deepreg.readthedocs.io/en/latest/docs/logging.html#tensorflow-logging
    const TF_CPP_LOG_LEVEL = struct {
        const DEBUG = "0";
        const INFO = "1";
        const WARNING = "2";
        const ERROR = "3";
    };
    _ = c.setenv(
        "TF_CPP_MIN_LOG_LEVEL",
        std.c.getenv("TF_CPP_MIN_LOG_LEVEL") orelse TF_CPP_LOG_LEVEL.ERROR,
        1,
    );
}

fn bumpXlaHostMemoryLimit() void {
    _ = c.setenv(
        "XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB",
        std.c.getenv("XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB") orelse "192",
        1,
    );
}

fn validateDeviceCount(target: Target, num_devices: usize) !void {
    if (num_devices == 0) {
        log.err("The selected platform requires at least 1 device, got {}", .{num_devices});
        return error.MissingDevices;
    }
    switch (target) {
        .cpu, .cuda, .rocm, .tpu, .neuron, .metal, .oneapi, .furiosa => {
            if (!std.math.isPowerOfTwo(num_devices)) {
                log.err("Platform {} requires a power-of-two device count, got {}", .{ target, num_devices });
                return error.InvalidDeviceCount;
            }
        },
    }
}

fn loadOrGetApi(allocator: std.mem.Allocator, io: std.Io, target: Target) !*const pjrt.Api {
    return switch (target) {
        inline else => |tgt| api_map.get(tgt) orelse b: {
            disableXlaLogs();
            bumpXlaHostMemoryLimit();
            const api = try tgt.load(allocator, io);
            api_map.set(tgt, api);
            break :b api;
        },
    };
}

pub const Memory = struct {
    pub const Kind = enum {
        default,
        host_unpinned,
        host_pinned,
        device,
    };

    pjrt_memory: *const pjrt.Memory,
    platform: *const Platform,
    addressable_by_devices: []*const LocalDevice,

    fn init(allocator: std.mem.Allocator, pjrt_memory: *const pjrt.Memory, platform: *Platform) !Memory {
        const pjrt_addressable_by_devices = pjrt_memory.addressableByDevices(platform.pjrt_api);
        const addressable_by_devices = try allocator.alloc(*const LocalDevice, pjrt_addressable_by_devices.len);

        return .{
            .pjrt_memory = pjrt_memory,
            .platform = platform,
            .addressable_by_devices = addressable_by_devices,
        };
    }

    pub fn kind(self: Memory) []const u8 {
        return self.pjrt_memory.kind_(self.platform.pjrt_api);
    }

    pub fn isOfKind(self: Memory, kind_: Kind) bool {
        switch (self.platform.target) {
            .cuda, .rocm, .oneapi, .tpu, .furiosa => {
                const pjrt_kind = self.pjrt_memory.kind(self.platform.pjrt_api) orelse return false;
                const zml_kind: Memory.Kind = switch (pjrt_kind) {
                    .device => .device,
                    .host_pinned => .host_pinned,
                    .host_unpinned => .host_unpinned,
                };
                return zml_kind == kind_;
            },
            .cpu, .neuron, .metal => return true,
        }
    }

    fn deinit(self: *Memory, allocator: std.mem.Allocator) void {
        allocator.free(self.addressable_devices);
    }

    fn populateAddressableByDevices(self: *Memory) void {
        const pjrt_addressable_by_devices = self.pjrt_memory.addressableByDevices(self.platform.pjrt_api);
        for (pjrt_addressable_by_devices, self.addressable_by_devices) |pjrt_device, *addressable_by_device| {
            const local_index = self.platform.localIndexFromPjrtDevice(pjrt_device).?;
            addressable_by_device.* = &self.platform.local_devices[local_index];
        }
    }
};

/// Where a device sits in the hardware, read from its PJRT attributes. The
/// physical mesh builders read it instead of PJRT.
const DeviceTopology = union(Target) {
    cpu: void,
    cuda: struct { partition_index: ?u64, coords: [Sharding.MAX_MESH_RANK]u8 },
    rocm: struct { partition_index: ?u64, coords: [Sharding.MAX_MESH_RANK]u8 },
    tpu: struct { slice_index: ?u64, coords: [3]u8, core_on_chip: ?u8 },
    neuron: struct { nc_id: usize },
    oneapi: void,
    metal: void,
    furiosa: void,
};

/// A device of the job, local or remote. `Platform.global_devices` holds them in
/// canonical `physical_mesh` order.
pub const GlobalDevice = struct {
    platform: *const Platform,
    pjrt_device: *const pjrt.Device,
    pjrt_desc: *const pjrt.DeviceDescription,
    topology: DeviceTopology,
    /// Its index in `Platform.global_devices`: the device's canonical position.
    index: u16,
    /// Its index in `Platform.local_devices`, null for a remote device.
    local_index: ?u16,

    fn readTopology(self: GlobalDevice) !DeviceTopology {
        return switch (self.platform.target) {
            .cpu => .cpu,
            .oneapi => .oneapi,
            .metal => .metal,
            .furiosa => .furiosa,
            inline .cuda, .rocm => |target| @unionInit(DeviceTopology, @tagName(target), .{
                // XLA derives it from `fabric_uuid` (one NVLink fabric) or `boot_id` (one host).
                .partition_index = if (self.attribute("partition_index")) |value| switch (value) {
                    .int64 => |index| @intCast(index),
                    else => return error.InvalidDeviceTopology,
                } else null,
                .coords = try self.coordsAttribute(Sharding.MAX_MESH_RANK),
            }),
            .tpu => .{ .tpu = .{
                .slice_index = if (self.attribute("slice_index")) |value| switch (value) {
                    .int64 => |index| @intCast(index),
                    else => return error.InvalidDeviceTopology,
                } else null,
                .coords = try self.coordsAttribute(3),
                .core_on_chip = if (self.attribute("core_on_chip")) |value| switch (value) {
                    .int64 => |index| @intCast(index),
                    else => return error.InvalidDeviceTopology,
                } else null,
            } },
            .neuron => .{ .neuron = .{ .nc_id = self.pjrt_device.localHardwareId(self.platform.pjrt_api) } },
        };
    }

    fn coordsAttribute(self: GlobalDevice, comptime rank: usize) ![rank]u8 {
        const value = self.attribute("coords") orelse return error.MissingDeviceCoords;
        if (value != .int64list) return error.InvalidDeviceCoords;
        const values = value.int64list;
        if (values.len == 0 or values.len > rank) return error.InvalidDeviceCoords;
        var coords: [rank]u8 = @splat(0);
        for (coords[0..values.len], values) |*coord, v| {
            coord.* = @intCast(v);
        }
        return coords;
    }

    pub fn id(self: GlobalDevice) u32 {
        return @intCast(self.pjrt_desc.id(self.platform.pjrt_api));
    }

    pub fn processIndex(self: GlobalDevice) u32 {
        return @intCast(self.pjrt_desc.processIndex(self.platform.pjrt_api));
    }

    pub fn kind(self: GlobalDevice) []const u8 {
        return self.pjrt_desc.kind(self.platform.pjrt_api);
    }

    pub fn attribute(self: GlobalDevice, name: []const u8) ?pjrt.NamedValue.Value {
        return self.pjrt_desc.attribute(self.platform.pjrt_api, name);
    }

    pub fn debugString(self: GlobalDevice) []const u8 {
        return self.pjrt_desc.debugString(self.platform.pjrt_api);
    }

    pub fn toString(self: GlobalDevice) []const u8 {
        return self.pjrt_desc.toString(self.platform.pjrt_api);
    }

    pub fn format(self: GlobalDevice, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("{s} ({s})", .{ self.kind(), self.debugString() });
    }
};

/// A device owned by this process (PJRT: addressable), in `Platform.local_devices`.
pub const LocalDevice = struct {
    /// Points into `Platform.global_devices`.
    global: *const GlobalDevice,
    addressable_memories: []*const Memory,
    memory_by_kind: std.EnumArray(Memory.Kind, ?*const Memory),

    fn init(allocator: std.mem.Allocator, global: *const GlobalDevice) !LocalDevice {
        const platform = global.platform;
        const pjrt_addressable_memories = global.pjrt_device.addressableMemories(platform.pjrt_api);
        const addressable_memories = try allocator.alloc(*const Memory, pjrt_addressable_memories.len);
        for (pjrt_addressable_memories, addressable_memories) |pjrt_memory, *addressable_memory| {
            addressable_memory.* = platform.memoryFromPjrt(pjrt_memory);
        }

        // Cache memory lookups since they are expensive
        const default_memory: *const Memory = resolveDefaultMemory(global.pjrt_device, platform, addressable_memories);
        const memory_by_kind: std.EnumArray(Memory.Kind, ?*const Memory) = .init(.{
            .default = default_memory,
            .device = resolveMemory(addressable_memories, .device),
            .host_pinned = resolveMemory(addressable_memories, .host_pinned),
            .host_unpinned = resolveMemory(addressable_memories, .host_unpinned),
        });

        return .{
            .global = global,
            .addressable_memories = addressable_memories,
            .memory_by_kind = memory_by_kind,
        };
    }

    fn resolveDefaultMemory(pjrt_device_: *const pjrt.Device, platform: *const Platform, addressable_memories: []*const Memory) *const Memory {
        const pjrt_memory = pjrt_device_.defaultMemory(platform.pjrt_api);
        for (addressable_memories) |mem| {
            if (mem.pjrt_memory == pjrt_memory) return mem;
        }
        return platform.memoryFromPjrt(pjrt_memory);
    }

    fn resolveMemory(addressable_memories: []*const Memory, memory_kind: Memory.Kind) ?*const Memory {
        std.debug.assert(memory_kind != .default);

        for (addressable_memories) |mem| {
            if (mem.isOfKind(memory_kind)) {
                return mem;
            }
        }
        return null;
    }

    pub fn id(self: LocalDevice) u32 {
        return self.global.id();
    }

    pub fn localHardwareId(self: LocalDevice) i32 {
        return @intCast(self.global.pjrt_device.localHardwareId(self.global.platform.pjrt_api));
    }

    pub fn memoryStats(self: LocalDevice) pjrt.Device.MemoryStats {
        return self.global.pjrt_device.memoryStats(self.global.platform.pjrt_api) catch .zeroes;
    }

    /// NUMA node closest to the device, when the plugin reports one.
    pub fn numaNode(self: LocalDevice) ?u32 {
        const attributes = self.global.pjrt_device.attributes(self.global.platform.pjrt_api) catch return null;
        defer attributes.deinit();

        const value = attributes.get("numa_node") orelse return null;

        return switch (value) {
            .int64 => |node| std.math.cast(u32, node),
            else => null,
        };
    }

    pub fn format(self: LocalDevice, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try self.global.format(writer);
    }

    pub fn memory(self: *const LocalDevice, memory_kind: Memory.Kind) ?*const Memory {
        return self.memory_by_kind.values[@backingInt(memory_kind)];
    }
};

fn platformDeviceSortId(target: Target, device: GlobalDevice) usize {
    return switch (target) {
        .neuron => @intCast(device.pjrt_device.localHardwareId(device.platform.pjrt_api)),
        .cuda, .rocm, .tpu, .cpu, .oneapi, .metal, .furiosa => device.id(),
    };
}

/// Asserts in debug that ids are contiguous: each process owns a contiguous id range.
fn sortDevicesById(target: Target, devices: []GlobalDevice) void {
    const Context = struct {
        target: Target,

        fn lessThan(ctx: @This(), lhs: GlobalDevice, rhs: GlobalDevice) bool {
            return platformDeviceSortId(ctx.target, lhs) < platformDeviceSortId(ctx.target, rhs);
        }
    };

    std.mem.sort(GlobalDevice, devices, Context{ .target = target }, Context.lessThan);

    if (builtin.mode == .debug and devices.len > 0) {
        const first = platformDeviceSortId(target, devices[0]);
        for (devices, first..) |device, expected_id| {
            std.debug.assert(platformDeviceSortId(target, device) == expected_id);
        }
    }
}

// State union tagged on target platform to handle related resources
pub const State = union(Target) {
    cpu: void,
    cuda: void,
    rocm: void,
    tpu: void,
    neuron: void,
    oneapi: void,
    metal: void,
    furiosa: void,

    pub fn init(target: Target) State {
        return switch (target) {
            .cpu => .{ .cpu = {} },
            .cuda => .{ .cuda = {} },
            .rocm => .{ .rocm = {} },
            .tpu => .{ .tpu = {} },
            .neuron => .{ .neuron = {} },
            .oneapi => .{ .oneapi = {} },
            .metal => .{ .metal = {} },
            .furiosa => .{ .furiosa = {} },
        };
    }

    pub fn deinit(self: *State) void {
        _ = self;
    }
};

pub const Platform = struct {
    arena: std.heap.ArenaAllocator,
    target: Target,
    pjrt_api: *const pjrt.Api,
    pjrt_client: *pjrt.Client,
    /// Multi-process platforms: the job's key-value store as PJRT sees it, its
    /// keys behind `<target>:`. The client points to it.
    pjrt_key_value_store: ?pjrt.KeyValueStore = null,
    /// A platform with `process_count > 1` was created with `CreateOptions.distributed`.
    process_index: u32 = 0,
    process_count: u32 = 1,
    state: State,
    /// Every device of the job, local or remote, in canonical `physical_mesh` order:
    /// the canonical position of a device is its index here.
    ///
    /// Terms used across zml for multi-process jobs:
    /// - local device: owned by this process (PJRT: addressable).
    /// - remote device: owned by another process.
    /// - ordinal: a local GPU number (PJRT `local_hardware_id`), only meaningful on its host.
    /// - partition: devices sharing a fast interconnect; `.network` joins partitions.
    global_devices: []const GlobalDevice,
    /// This process's devices, in canonical order. Buffers hold one shard per local
    /// device: shard `i` lives on `local_devices[i]`.
    local_devices: []const LocalDevice,
    memories: []const Memory,
    physical_mesh: zml.Sharding.PhysicalMesh,
    meshes: std.StringArrayHashMapUnmanaged(*const zml.Mesh),
    replicated_mesh: *const zml.Mesh,
    io_impl: IoImpl,

    /// Devices of this process: bounds the shards a `Buffer` holds.
    pub const MAX_NUM_LOCAL_DEVICES: u16 = if (Target.tpu.isEnabled()) 64 else 32;
    /// Devices of the job, across processes: bounds meshes and collective groups.
    pub const MAX_NUM_GLOBAL_DEVICES: u16 = 64;

    pub const IoImpl = enum {
        threaded,
        zio,
    };

    pub fn init(allocator: std.mem.Allocator, io: std.Io, target: Target, options: CreateOptions) !*Platform {
        const distributed = options.distributed;
        if (distributed != null) {
            switch (target) {
                .cuda, .rocm, .tpu => {},
                // CPU: XLA's CPU runtime only runs across processes through its C++
                // client with Gloo collectives, on Linux (JAX's path); the PJRT plugin
                // ignores the key-value store and exposes no cross-process collectives.
                // Metal: the plugin is single-process.
                .cpu, .metal => return error.UnsupportedDistributedTarget,
                // Never run across processes: lift once validated on the hardware.
                .neuron, .oneapi, .furiosa => return error.UntestedDistributedTarget,
            }
        }

        const api = try loadOrGetApi(allocator, io, target);

        // Note: Platform is a self-owning struct. It contains the arena that created it in the first place
        // But it does mean we have to be careful to pass the arena state that contains the node
        const platform: *Platform = platform: {
            var initial_arena = std.heap.ArenaAllocator.init(allocator);
            errdefer initial_arena.deinit();

            var initial_allocator = initial_arena.allocator();
            // Pre-heat the arena, to avoid fragmentation.
            initial_allocator.free(try initial_allocator.alloc(u8, 8 * 1024));

            const platform = try initial_allocator.create(Platform);
            platform.* = .{
                .arena = initial_arena,
                .target = target,
                .pjrt_api = api,
                .process_index = if (distributed) |d| d.process_index else 0,
                .process_count = if (distributed) |d| d.process_count else 1,
                .state = State.init(target),
                .meshes = .empty,
                .replicated_mesh = undefined,
                // set below
                .pjrt_client = undefined,
                .global_devices = undefined,
                .local_devices = undefined,
                .memories = undefined,
                .physical_mesh = undefined,
                .io_impl = options.io_impl,
            };
            break :platform platform;
        };

        const arena = platform.arena.allocator();
        errdefer platform.arena.deinit();

        // As jaxlib does, PJRT's keys start with the target's name: they can't
        // collide with the job's other keys, or with another plugin's.
        if (distributed) |d| {
            platform.pjrt_key_value_store = d.key_value_store.*;
            platform.pjrt_key_value_store.?.key_prefix = switch (target) {
                inline else => |t| @tagName(t) ++ ":",
            };
        }
        var named_values_buf: [16]pjrt.NamedValue = undefined;
        const named_values = options.toNamedValues(target, &named_values_buf);
        const pjrt_client = try pjrt.Client.init(api, named_values, if (platform.pjrt_key_value_store) |*store| store else null);
        errdefer pjrt_client.deinit(api);
        platform.pjrt_client = pjrt_client;

        const pjrt_global_devices = pjrt_client.devices(api);
        const pjrt_devices = pjrt_client.addressableDevices(api);
        try validateDeviceCount(target, pjrt_global_devices.len);
        if (pjrt_devices.len == 0) return error.MissingDevices;
        // Every device is used: buffers hold a shard per local device, meshes
        // and collectives span the global ones, in fixed-size arrays.
        if (pjrt_devices.len > MAX_NUM_LOCAL_DEVICES or pjrt_global_devices.len > MAX_NUM_GLOBAL_DEVICES) {
            log.err("Platform {} has {} devices on this process and {} in all, but ZML supports at most {} and {}", .{ target, pjrt_devices.len, pjrt_global_devices.len, MAX_NUM_LOCAL_DEVICES, MAX_NUM_GLOBAL_DEVICES });
            return error.TooManyDevices;
        }

        try platform.meshes.ensureTotalCapacity(arena, 8);

        // TODO: part of the complication here is that we layout the data in spaghetti mode,
        // where devices and memories point to each other and also point to the platform.
        const pjrt_memories = pjrt_client.addressableMemories(api);
        const memories = try arena.alloc(Memory, pjrt_memories.len);
        for (pjrt_memories, memories) |pjrt_memory, *platform_memory| {
            platform_memory.* = try .init(arena, pjrt_memory, platform);
        }
        platform.memories = memories;

        try platform.initDevices(allocator, options.physical_mesh);

        // `Memory.addressable_by_devices` points into `platform.local_devices`.
        for (memories) |*platform_memory| {
            platform_memory.populateAddressableByDevices();
        }

        platform.replicated_mesh = try platform.registerMesh("replicated", .mesh(.{ .all = .high_bandwidth }));

        platform.registerFfi(
            .{
                .name = "zml$print",
                .handler = printCallback,
                .traits = .{ .command_buffer_compatible = false },
            },
        ) catch |err| {
            log.warn("Failed to register FFI custom call \"zml$print\", error: {}", .{err});
        };

        return platform;
    }

    /// Sets `physical_mesh`, `global_devices` and `local_devices`. The mesh builders
    /// order the devices, so their `index` and `local_index` are only set here.
    fn initDevices(platform: *Platform, allocator: std.mem.Allocator, physical_mesh: CreateOptions.PhysicalMesh) !void {
        const arena = platform.arena.allocator();
        const api = platform.pjrt_api;
        const pjrt_devices = platform.pjrt_client.addressableDevices(api);

        // The mesh spans every device in the job, sorted by id; this process holds a subset.
        const pjrt_global_devices = try allocator.dupe(*const pjrt.Device, platform.pjrt_client.devices(api));
        defer allocator.free(pjrt_global_devices);
        std.mem.sort(*const pjrt.Device, pjrt_global_devices, api, struct {
            fn lessThan(api_: *const pjrt.Api, lhs: *const pjrt.Device, rhs: *const pjrt.Device) bool {
                return lhs.getDescription(api_).id(api_) < rhs.getDescription(api_).id(api_);
            }
        }.lessThan);
        for (pjrt_global_devices[1..], pjrt_global_devices[0 .. pjrt_global_devices.len - 1]) |current, previous| {
            if (current.getDescription(api).id(api) == previous.getDescription(api).id(api)) return error.InvalidDeviceTopology;
        }
        for (pjrt_devices) |pjrt_device| {
            if (pjrt_device.getDescription(api).processIndex(api) != platform.process_index) return error.InvalidDeviceTopology;
        }

        const unordered_devices = try allocator.alloc(GlobalDevice, pjrt_global_devices.len);
        defer allocator.free(unordered_devices);
        for (pjrt_global_devices, unordered_devices) |pjrt_device, *device| {
            device.* = .{
                .platform = platform,
                .pjrt_device = pjrt_device,
                .pjrt_desc = pjrt_device.getDescription(api),
                .topology = undefined,
                .index = undefined,
                .local_index = undefined,
            };
            device.topology = try device.readTopology();
        }

        platform.physical_mesh = try switch (physical_mesh) {
            .auto => Sharding.PhysicalMesh.auto(arena, platform.target, unordered_devices),
            .custom => |builder| custom: {
                sortDevicesById(platform.target, unordered_devices);
                break :custom builder(arena, platform.target, unordered_devices);
            },
        };

        // `global_devices` follows the canonical order of the mesh, which must hold exactly these devices.
        if (platform.physical_mesh.countDevices() != unordered_devices.len) return error.InvalidDeviceTopology;
        const global_devices = try arena.alloc(GlobalDevice, unordered_devices.len);
        const placed = try allocator.alloc(bool, unordered_devices.len);
        defer allocator.free(placed);
        @memset(placed, false);
        for (unordered_devices) |device| {
            const position = platform.physical_mesh.canonicalPosition(device.id()) orelse return error.InvalidDeviceTopology;
            if (placed[position]) return error.InvalidDeviceTopology;
            placed[position] = true;
            global_devices[position] = device;
            global_devices[position].index = @intCast(position);
        }

        const local_devices = try arena.alloc(LocalDevice, pjrt_devices.len);
        var count: u16 = 0;
        for (global_devices) |*global| {
            global.local_index = null;
            if (std.mem.indexOfScalar(*const pjrt.Device, pjrt_devices, global.pjrt_device) == null) continue;
            local_devices[count] = try .init(arena, global);
            global.local_index = count;
            count += 1;
        }
        if (count != pjrt_devices.len) return error.InvalidDeviceTopology;

        platform.global_devices = global_devices;
        platform.local_devices = local_devices;
    }

    /// The first target, in this order, that creates a platform. Targets absent
    /// from this host, and those that can't run across processes when
    /// `options.distributed` is set, are skipped quietly; any other failure is
    /// logged, since it is the reason a multi-process job doesn't start.
    pub fn auto(allocator: std.mem.Allocator, io: std.Io, options: CreateOptions) !*Platform {
        const ordered_targets: []const Target = &.{
            .tpu,
            .neuron,
            .rocm,
            .cuda,
            .oneapi,
            .metal,
            .furiosa,
            .cpu,
        };
        return for (ordered_targets) |target| {
            break init(allocator, io, target, options) catch |err| {
                switch (err) {
                    error.Unavailable, error.UnsupportedDistributedTarget, error.UntestedDistributedTarget => {},
                    else => log.warn("Failed to create the {t} platform: {}", .{ target, err }),
                }
                continue;
            };
        } else error.Unavailable;
    }

    pub fn isDistributed(self: *const Platform) bool {
        return self.process_count > 1;
    }

    pub fn processIndex(self: *const Platform) usize {
        return self.process_index;
    }

    fn processCount(self: *const Platform) usize {
        return self.process_count;
    }

    pub fn formatWithAttributes(self: *const Platform, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        const tee = "├─ ";
        const line = "│  ";
        const langle = "└─ ";

        try writer.print("platform: {s}\n", .{@tagName(self.target)});
        try writer.print("version: {f}\n", .{self.pjrt_api.version()});
        try writer.print("process: {d}/{d}\n", .{ self.processIndex(), self.processCount() });

        try writer.print("extensions:\n", .{});
        {
            var it = self.pjrt_api.extensions();
            while (it.next()) |ext| {
                try writer.print("{s}{s}\n", .{ if (it.current != null) tee else langle, @tagName(ext) });
            }
        }

        try writer.print("plugin attributes:\n", .{});
        {
            const attributes = self.pjrt_api.pluginAttributes();
            if (attributes.len == 0) {
                try writer.print("{s}(none)\n", .{langle});
            } else {
                for (attributes, 0..) |attr, i| {
                    const is_last_attr = i == attributes.len - 1;
                    try writer.print("{s}{s}", .{ if (is_last_attr) langle else tee, attr.name() });
                    switch (attr.value()) {
                        .string => |v| try writer.print(": \"{s}\"", .{v}),
                        .int64 => |v| try writer.print(": {d}", .{v}),
                        .int64list => |v| {
                            for (v, 0..) |item, j| {
                                if (j == 0) {
                                    try writer.print(": {d}", .{item});
                                } else {
                                    try writer.print(".{d}", .{item});
                                }
                            }
                        },
                        .float => |v| try writer.print(": {d}", .{v}),
                        .bool => |v| try writer.print(": {}", .{v}),
                    }
                    try writer.writeAll("\n");
                }
            }
        }

        if (self.isDistributed()) {
            try writer.print("global devices:\n", .{});
            for (self.global_devices, 0..) |device, i| {
                try writer.print("{s}canonical_position={d} id={d} process={d} {s}\n", .{
                    if (i == self.global_devices.len - 1) langle else tee,
                    i,
                    device.id(),
                    device.processIndex(),
                    device.kind(),
                });
            }
        }

        try writer.print("devices:\n", .{});
        for (self.local_devices, 0..) |device, i| {
            const is_last_device = i == self.local_devices.len - 1;
            const child_indent = if (is_last_device) "   " else line;

            try writer.print("{s}{f}\n", .{ if (is_last_device) langle else tee, device });

            {
                const device_attrs = device.global.pjrt_desc.attributes(self.pjrt_api);
                if (device_attrs.len > 0) {
                    var last_name: ?[]const u8 = null;
                    var remaining: usize = device_attrs.len;

                    while (remaining > 0) : (remaining -= 1) {
                        var next_index: ?usize = null;
                        for (device_attrs, 0..) |attr, j| {
                            const name = attr.name();
                            if (last_name) |last| {
                                if (std.mem.order(u8, name, last) != .gt) continue;
                            }
                            if (next_index) |ni| {
                                if (std.mem.order(u8, name, device_attrs[ni].name()) == .lt) {
                                    next_index = j;
                                }
                            } else {
                                next_index = j;
                            }
                        }

                        if (next_index == null) break;
                        const attr = device_attrs[next_index.?];

                        try writer.print("{s}{s}{s}", .{ child_indent, tee, attr.name() });
                        switch (attr.value()) {
                            .string => |v| try writer.print(": \"{s}\"", .{v}),
                            .int64 => |v| try writer.print(": {d}", .{v}),
                            .int64list => |v| try writer.print(": {any}", .{v}),
                            .float => |v| try writer.print(": {d}", .{v}),
                            .bool => |v| try writer.print(": {}", .{v}),
                        }
                        try writer.writeAll("\n");

                        last_name = attr.name();
                    }
                }
            }

            try writer.print("{s}{s}memories:\n", .{ child_indent, langle });
            {
                const memory_indent = "   ";
                if (device.addressable_memories.len == 0) {
                    try writer.print("{s}{s}{s}(none)\n", .{ child_indent, memory_indent, langle });
                } else {
                    for (device.addressable_memories, 0..) |mem, j| {
                        const is_last_mem = j == device.addressable_memories.len - 1;
                        try writer.print("{s}{s}{s}memory: {s}\n", .{
                            child_indent,
                            memory_indent,
                            if (is_last_mem) langle else tee,
                            mem.pjrt_memory.debugString(self.pjrt_api),
                        });
                    }
                }
            }
        }
    }

    pub fn fmtVerbose(self: *const Platform) std.fmt.Alt(*const Platform, formatWithAttributes) {
        return .{ .data = self };
    }

    /// A distributed platform must be destroyed before its job's key-value store,
    /// e.g. before `zml.Distributed.deinit`.
    pub fn deinit(self: *Platform, allocator: std.mem.Allocator, io: std.Io) void {
        _ = io;
        _ = allocator;
        if (comptime Target.cuda.isEnabled()) {
            self.state.deinit();
        }
        self.physical_mesh.deinit(self.arena.allocator());
        self.pjrt_client.deinit(self.pjrt_api);
        self.arena.deinit();
    }

    pub fn compile(
        self: *const Platform,
        allocator: std.mem.Allocator,
        io: std.Io,
        model_: anytype,
        comptime func: std.meta.DeclEnum(@TypeOf(model_)),
        args: stdx.meta.Tail(
            std.meta.ArgsTuple(@TypeOf(@field(@TypeOf(model_), @tagName(func)))),
        ),
        opts: zml.Compiler.Options,
    ) !Exe {
        return self.compileFn(
            allocator,
            io,
            @field(@TypeOf(model_), @tagName(func)),
            .{model_} ++ args,
            opts,
        );
    }

    pub fn compileModel(
        self: *const Platform,
        allocator: std.mem.Allocator,
        io: std.Io,
        comptime func: anytype,
        model: stdx.meta.Head(std.meta.ArgsTuple(@TypeOf(func))),
        args: stdx.meta.Tail(std.meta.ArgsTuple(@TypeOf(func))),
        opts: zml.Compiler.Options,
    ) !Exe {
        return self.compileFn(allocator, io, func, .{model} ++ args, opts);
    }

    pub fn compileFn(
        self: *const Platform,
        allocator: std.mem.Allocator,
        io: std.Io,
        comptime func: anytype,
        args: std.meta.ArgsTuple(@TypeOf(func)),
        opts: zml.Compiler.Options,
    ) !Exe {
        return zml.Compiler.compile(allocator, io, self, func, args, opts);
    }

    pub fn format(self: *const Platform, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("{s} {{ ", .{@tagName(self.target)});
        for (self.local_devices, 0..) |device, i| {
            try writer.print("{s}(\"{s}\")", .{ device.global.toString(), device.global.kind() });
            if (i < self.local_devices.len - 1) try writer.writeAll(", ");
        }
        try writer.writeAll(" }");
    }

    pub fn memoryKind(self: *const Platform, kind: Memory.Kind) []const u8 {
        for (self.memories) |mem| {
            if (mem.isOfKind(kind)) {
                return mem.kind();
            }
        }
        unreachable;
    }

    pub const FfiRegistration = struct {
        name: []const u8,
        handler: *const pjrt.ffi.Handler,
        traits: pjrt.ffi.HandlerTraits = .{ .command_buffer_compatible = false },
        platform_name: ?[]const u8 = null,
    };

    pub fn registerFfi(self: *const zml.Platform, registration: FfiRegistration) !void {
        const platform_name = registration.platform_name orelse self.pjrt_client.platformName(self.pjrt_api);
        if (self.pjrt_api.ffi()) |ffi| {
            try ffi.register(self.pjrt_api, registration.name, platform_name, registration.handler, registration.traits);
        } else {
            log.warn("PJRT FFI extension not available for {s}", .{@tagName(self.target)});
        }
    }

    pub const Profiler = profiler_.Profiler;
    pub const ProfilerOptions = profiler_.ProfilerOptions;

    pub fn profiler(self: *const Platform, allocator: std.mem.Allocator, io: std.Io, options: ProfilerOptions) !Profiler {
        return try profiler_.profiler(self.pjrt_api, allocator, io, options);
    }

    /// Create a Mesh based on the given logical mesh and the default strategy.
    /// Memory is owned by the platform, making it safe to copy around.
    pub fn registerMesh(platform: *Platform, name: []const u8, logical: Sharding.LogicalMesh) error{OutOfMemory}!*const Sharding.Mesh {
        return platform.registerMeshWithStrategy(
            name,
            logical,
            .suggest(logical, &platform.physical_mesh),
        ) catch |err| switch (err) {
            error.ExistingMesh => std.debug.panic("Another mesh already exists with this name: {s}", .{name}),
            error.InvalidPhysicalMesh, error.InvalidStrategy, error.InvalidPhysicalAxis, error.OverlappingLogicalAxes => {
                std.debug.panic("ZML failed to create a valid mesh for logical mesh: {f}\nand physical_mesh: {f}\nPlease report this bug.", .{ logical, platform.physical_mesh });
            },
            error.InvalidPartialBinding, error.InvalidLogicalDimension, error.IncompatibleLogicalDimension => {
                std.debug.panic("ZML cannot satisfy the dimensions of logical mesh {f} on physical mesh {f}", .{ logical, platform.physical_mesh });
            },
            error.OutOfMemory => |e| return e,
        };
    }

    /// Create a Mesh based on the given logical mesh and a strategy.
    /// Memory is owned by the platform, making it safe to copy around.
    pub fn registerMeshWithStrategy(platform: *Platform, name: []const u8, logical: Sharding.LogicalMesh, strategy: Sharding.Strategy) !*const Sharding.Mesh {
        const arena = platform.arena.allocator();
        const entry = try platform.meshes.getOrPut(arena, name);
        if (entry.found_existing) return error.ExistingMesh;

        errdefer _ = platform.meshes.pop();

        const owned_name = try arena.dupe(u8, name);
        const owned_mesh = try arena.create(Sharding.Mesh);
        owned_mesh.* = try .init(owned_name, &platform.physical_mesh, logical, strategy);
        entry.key_ptr.* = owned_name;
        entry.value_ptr.* = owned_mesh;

        return owned_mesh;
    }

    test "registerMeshWithStrategy doesn't override an existing mesh" {
        var platform: Platform = undefined;
        platform.arena = .init(std.testing.allocator);
        defer platform.arena.deinit();
        platform.meshes = .empty;
        platform.physical_mesh = try .fromTree(platform.arena.allocator(), .cpu, .axis(.link_x, .{ .mesh = .torus }, &.{
            .{ .leaf = .{ .id = 0, .process_index = 0, .coords = @splat(0xff) } },
            .{ .leaf = .{ .id = 1, .process_index = 0, .coords = @splat(0xff) } },
        }));

        const logical: Sharding.LogicalMesh = .mesh(.{ .batch = .high_bandwidth });
        const strategy: Sharding.Strategy = .parseBindings(.{ .batch = .link_x });
        const existing = try platform.registerMeshWithStrategy("existing", logical, strategy);

        try std.testing.expectEqual(existing, platform.meshes.get("existing").?);
        try std.testing.expectError(error.ExistingMesh, platform.registerMeshWithStrategy("existing", logical, strategy));
    }

    test "registerMeshWithStrategy doesn't leak dangling entries when Mesh.init fails" {
        var platform: Platform = undefined;
        platform.arena = .init(std.testing.allocator);
        defer platform.arena.deinit();
        platform.meshes = .empty;
        platform.physical_mesh = try .fromTree(platform.arena.allocator(), .cpu, .axis(.link_x, .{ .mesh = .torus }, &.{
            .{ .leaf = .{ .id = 0, .process_index = 0, .coords = @splat(0xff) } },
            .{ .leaf = .{ .id = 1, .process_index = 0, .coords = @splat(0xff) } },
        }));

        const logical: Sharding.LogicalMesh = .mesh(.{ .batch = .high_bandwidth });
        const invalid: Sharding.Strategy = .parseBindings(.{ .batch = .link_y });

        try std.testing.expectError(error.InvalidPhysicalAxis, platform.registerMeshWithStrategy("retry", logical, invalid));
        try std.testing.expectEqual(@as(usize, 0), platform.meshes.count());
    }

    fn memoryFromPjrt(self: *const Platform, pjrt_memory: *const pjrt.Memory) *const Memory {
        for (self.memories) |*mem| {
            if (mem.pjrt_memory == pjrt_memory) return mem;
        }
        unreachable;
    }

    /// The index in `local_devices` of `pjrt_device`, null when it is remote.
    pub fn localIndexFromPjrtDevice(self: *const Platform, pjrt_device: *const pjrt.Device) ?u16 {
        for (self.local_devices, 0..) |device, local_index| {
            if (device.global.pjrt_device == pjrt_device) return @intCast(local_index);
        }
        return null;
    }

    pub inline fn defaultMemoryLayout(platform: *const Platform, dims: []const i64, dtype: zml.DataType) pjrt.MemoryLayout {
        // inline cause `default` is a huge ass struct allocated on the stack,
        // and toMemoryLayout returns slices into it.
        // There is probably a better way of doing this,
        // The queried layout can include backend-specific tiling.
        return switch (platform.target) {
            .tpu, .furiosa => {
                if (comptime !Target.tpu.isEnabled() and !Target.furiosa.isEnabled()) unreachable;
                const element_type = pjrtx.bufferTypeFromDtype(dtype);
                const default = platform.pjrt_client.defaultMemoryLayout(platform.pjrt_api, element_type, dims) catch @panic("Failed to get default memory layout");
                return default.toMemoryLayout();
            },
            // These platforms use the same default layout as PJRT.
            .cuda, .rocm, .neuron, .oneapi, .cpu, .metal => .tiled(.{
                .minor_to_major = constants.minorToMajor(@intCast(dims.len)),
                .tile_dims = &.{},
                .tile_dims_sizes = &.{},
            }),
        };
    }

    /// Number of execution cores (such as GPU streaming multiprocessors or TPU tensor cores) available on a specific hardware device
    pub fn coreCountPerDevice(platform: *const zml.Platform) ?u32 {
        const attribute = platform.local_devices[0].global.attribute("core_count") orelse return null;
        return if (attribute.int64 > 0) std.math.cast(u32, attribute.int64) else null;
    }
};

pub const CreateOptions = struct {
    /// A multi-process job, e.g. `zml.Distributed.platformOptions()` over XLA's
    /// coordination service. PJRT exchanges topology through the key-value store.
    pub const Distributed = struct {
        process_index: u32,
        process_count: u32,
        /// Shared by every process of the job; must outlive the platform.
        key_value_store: *const pjrt.KeyValueStore,
    };

    pub const CreatePhysicalMeshFn = *const fn (
        allocator: std.mem.Allocator,
        target: Target,
        devices: []const GlobalDevice,
    ) anyerror!zml.Sharding.PhysicalMesh;

    pub const PhysicalMesh = union(enum) {
        auto,
        custom: CreatePhysicalMeshFn,
    };

    physical_mesh: PhysicalMesh = .auto,
    /// Joins this multi-process job: the platform spans every process's devices.
    /// CUDA, ROCm and TPU only: XLA's GPU PJRT client runs collectives across
    /// processes through NCCL/RCCL; libtpu joins slices over DCN when the
    /// `MEGASCALE_*` environment variables are set.
    distributed: ?Distributed = null,
    cpu: Cpu = .{ .device_count = 4 },

    // bump memory fraction from XLA defaults of 75% to 90%.
    // Even on a 8GB GPU it should leave enough space for the platform driver/runtime.
    // https://github.com/openxla/xla/blob/3e87afa11a865cf91137522492918ad18bfe5b7c/xla/pjrt/plugin/xla_gpu/xla_gpu_allocator_config.h#L25-L60
    rocm: XlaGpu = .{ .allocator = .{ .vmm = .{ .memory_fraction = 0.90 } } },
    cuda: XlaGpu = .{ .allocator = .{ .vmm = .{ .memory_fraction = 0.90 } } },
    tpu: struct {} = .{},
    neuron: struct {} = .{},
    furiosa: Furiosa = .{},
    oneapi: XlaGpu = .{ .allocator = .{ .bfc = .{ .preallocate = true, .memory_fraction = 0.90 } } },
    metal: XlaGpu = .{ .allocator = .{ .bfc = .{ .preallocate = false, .memory_fraction = 0.90 } } },
    io_impl: Platform.IoImpl = .threaded,

    pub const Furiosa = struct {
        pe_count: u8 = 8,

        fn writeNamedValues(self: Furiosa, values: *std.ArrayList(pjrt.NamedValue)) void {
            values.appendAssumeCapacity(.init(.int64, "pe_count", self.pe_count));
        }
    };

    pub const Cpu = struct {
        device_count: u32,

        fn writeNamedValues(self: Cpu, values: *std.ArrayList(pjrt.NamedValue)) void {
            values.appendAssumeCapacity(.init(.int64, "cpu_device_count", self.device_count));
        }
    };

    pub const XlaGpu = struct {
        allocator: Allocator = .{ .bfc = .{} },
        /// The PJRT C API still exposes this under legacy
        /// `use_tfrt_gpu_client` name.
        gpu_async_dispatch: bool = false,
        /// On Metal, keep device allocations wired while idle using a periodic GCD timer.
        keep_resident: bool = true,
        // TODO support all of https://github.com/openxla/xla/blob/3d31c48c719d331d432132b3e0c2c5ce52650675/xla/pjrt/c/pjrt_c_api_gpu_internal.cc#L76-L86
        // enable_mock_nccl
        // mock_gpu_topology

        pub const Allocator = union(enum) {
            /// "Best-Fit with Coalescing" algorithm
            bfc: Options,
            /// use cudaMallocAsync
            async: Options,
            /// use virtual memory allocator
            vmm: VmmOptions,
            /// use BFC for default memory and VMM for collective memory and
            /// command buffer remapping
            composite_bfc_vmm: CompositeOptions,
            /// use CUDA async for default memory and VMM for collective memory
            /// and command buffer remapping
            composite_cuda_async_vmm: CompositeOptions,
            /// use raw cuMalloc
            platform,

            pub const Options = struct {
                preallocate: bool = true,
                memory_fraction: f32 = 0.90,
                collective_memory_size_mb: i64 = 0,
            };

            pub const VmmOptions = struct {
                memory_fraction: f32 = 0.90,
            };

            pub const CompositeOptions = struct {
                memory_fraction: f32 = 0.90,
            };
        };

        fn writeNamedValues(self: XlaGpu, target: Target, values: *std.ArrayList(pjrt.NamedValue)) void {
            switch (self.allocator) {
                .platform => {
                    values.appendAssumeCapacity(.init(.string, "allocator", "platform"));
                },
                .bfc, .async => |opt| {
                    values.appendAssumeCapacity(.init(.string, "allocator", switch (self.allocator) {
                        .bfc => "bfc",
                        .async => "cuda_async",
                        .platform, .vmm, .composite_bfc_vmm, .composite_cuda_async_vmm => unreachable,
                    }));
                    values.appendAssumeCapacity(.init(.bool, "preallocate", opt.preallocate));
                    if (opt.memory_fraction > 0) {
                        values.appendAssumeCapacity(.init(.float, "memory_fraction", opt.memory_fraction));
                    }
                    if (opt.collective_memory_size_mb > 0) {
                        values.appendAssumeCapacity(.init(.int64, "collective_memory_size", opt.collective_memory_size_mb * 1024 * 1024));
                    }
                },
                .vmm => |opt| {
                    values.appendAssumeCapacity(.init(.string, "allocator", "vmm"));
                    if (opt.memory_fraction > 0) {
                        values.appendAssumeCapacity(.init(.float, "memory_fraction", opt.memory_fraction));
                    }
                },
                .composite_bfc_vmm, .composite_cuda_async_vmm => |opt| {
                    values.appendAssumeCapacity(.init(.string, "allocator", switch (self.allocator) {
                        .composite_bfc_vmm => "composite_bfc_vmm",
                        .composite_cuda_async_vmm => "composite_cuda_async_vmm",
                        .bfc, .async, .platform, .vmm => unreachable,
                    }));
                    values.appendAssumeCapacity(.init(.bool, "preallocate", false));
                    if (opt.memory_fraction > 0) {
                        values.appendAssumeCapacity(.init(.float, "memory_fraction", opt.memory_fraction));
                    }
                },
            }
            switch (target) {
                .cuda => values.appendAssumeCapacity(.init(.bool, "use_tfrt_gpu_client", self.gpu_async_dispatch)),
                .metal => values.appendAssumeCapacity(.init(.bool, "metal_keep_resident", self.keep_resident)),
                else => {},
            }
        }
    };

    /// `distributed` sets `node_id` and `num_nodes`, read by XLA's GPU PJRT
    /// client (CUDA and ROCm).
    fn toNamedValues(self: CreateOptions, target: Target, out: []pjrt.NamedValue) []pjrt.NamedValue {
        var values = std.ArrayList(pjrt.NamedValue).fromOwnedSlice(out);
        values.shrinkRetainingCapacity(0);
        switch (target) {
            .cpu => self.cpu.writeNamedValues(&values),
            .furiosa => self.furiosa.writeNamedValues(&values),
            .cuda => self.cuda.writeNamedValues(target, &values),
            .rocm => self.rocm.writeNamedValues(target, &values),
            .oneapi => self.oneapi.writeNamedValues(target, &values),
            .metal => self.metal.writeNamedValues(target, &values),
            inline else => |t| {
                stdx.debug.assertComptime(@hasField(CreateOptions, @tagName(t)), "zml.platform.CreateOptions doesn't list target {s}", .{@tagName(t)});
                const options = @field(self, @tagName(t));
                stdx.debug.assertComptime(@sizeOf(@TypeOf(options)) == 0, "zml.platform.CreateOptions.{s} is discarded", .{@tagName(t)});
            },
        }
        if (self.distributed) |d| switch (target) {
            .cuda, .rocm => values.appendSliceAssumeCapacity(&.{
                .init(.int64, "node_id", d.process_index),
                .init(.int64, "num_nodes", d.process_count),
            }),
            .cpu, .tpu, .neuron, .oneapi, .metal, .furiosa => {},
        };
        return values.items;
    }
};

// TODO(Corendos): Consider moving that in its own file if its size increase too much.
pub const cuda = struct {
    pub const ComputeCapability = struct {
        major: u8,
        minor: u8,

        pub fn parse(text: []const u8) ?ComputeCapability {
            var parts = std.mem.splitScalar(u8, text, '.');
            return .{
                .major = std.fmt.parseInt(u8, parts.first(), 10) catch return null,
                .minor = std.fmt.parseInt(u8, parts.next() orelse "0", 10) catch return null,
            };
        }

        pub fn eql(self: ComputeCapability, other: ComputeCapability) bool {
            return self.major == other.major and self.minor == other.minor;
        }

        pub fn atLeast(self: ComputeCapability, other: ComputeCapability) bool {
            return self.major > other.major or (self.major == other.major and self.minor >= other.minor);
        }

        pub fn sm(self: ComputeCapability) u16 {
            return @as(u16, self.major) * 10 + self.minor;
        }
    };

    pub fn computeCapability(platform: *const zml.Platform) ?ComputeCapability {
        if (platform.target != .cuda) return null;
        const devices = platform.pjrt_client.devices(platform.pjrt_api);
        if (devices.len == 0) return null;

        const attributes = devices[0].getDescription(platform.pjrt_api).attributes(platform.pjrt_api);
        return for (attributes) |attr| {
            if (std.mem.eql(u8, attr.name(), "compute_capability")) {
                break ComputeCapability.parse(attr.value().string);
            }
        } else null;
    }
};

pub const rocm = struct {
    pub const ComputeCapability = enum {
        /// CDNA1: MI100.
        gfx908,
        /// CDNA2: MI200 series.
        gfx90a,
        /// CDNA3: MI300 series.
        gfx942,
        /// CDNA4: MI350 series.
        gfx950,
        /// RDNA2: RX 6000 series.
        gfx1030,
        /// RDNA3 (Navi 31): RX 7900 series.
        gfx1100,
        /// RDNA3 (Navi 32): RX 7800 and RX 7700 series.
        gfx1101,
        /// RDNA3 (Navi 33): RX 7600 series.
        gfx1102,
        /// RDNA3 APU: Phoenix.
        gfx1103,
        /// RDNA3.5: newer Ryzen AI APUs.
        gfx1150,
        /// RDNA4 (Navi 44): RX 9060 family.
        gfx1200,
        /// RDNA4 (Navi 48): RX 9070 family.
        gfx1201,

        pub const Architecture = enum {
            cdna1,
            cdna2,
            cdna3,
            cdna4,
            rdna2,
            rdna3,
            rdna3_5,
            rdna4,
        };

        pub fn architecture(self: ComputeCapability) Architecture {
            return switch (self) {
                .gfx908 => .cdna1,
                .gfx90a => .cdna2,
                .gfx942 => .cdna3,
                .gfx950 => .cdna4,
                .gfx1030 => .rdna2,
                .gfx1100, .gfx1101, .gfx1102, .gfx1103 => .rdna3,
                .gfx1150 => .rdna3_5,
                .gfx1200, .gfx1201 => .rdna4,
            };
        }
    };

    /// Assumes homogeneous devices.
    pub fn computeCapability(platform: *const zml.Platform) ?ComputeCapability {
        stdx.debug.assert(platform.target == .rocm, "computeCapability expects .rocm platform, got {}", .{platform.target});
        const device = platform.pjrt_client.devices(platform.pjrt_api)[0];
        const description = device.getDescription(platform.pjrt_api);

        const attributes = description.attributes(platform.pjrt_api);
        return for (attributes) |attr| {
            if (std.mem.eql(u8, attr.name(), "compute_capability")) {
                break std.meta.stringToEnum(ComputeCapability, std.mem.sliceTo(attr.value().string, ':'));
            }
        } else null;
    }
};

pub const metal = struct {
    pub fn computeCapability(platform: *const zml.Platform) ?[]const u8 {
        if (platform.target != .metal or platform.local_devices.len == 0) return null;
        const attribute = platform.local_devices[0].global.attribute("compute_capability") orelse return null;
        return attribute.string;
    }

    /// True when the Metal device supports NAX matrix ops on this host OS and
    /// `XLA_METAL_DISABLE_NAX` is not set (reported by the Metal PJRT plugin).
    pub fn hasNax(platform: *const zml.Platform) bool {
        if (platform.target != .metal or platform.local_devices.len == 0) return false;
        const attribute = platform.local_devices[0].global.attribute("has_nax") orelse return false;
        return attribute.int64 != 0;
    }
};

pub const tpu = struct {
    /// Hardware properties for each TPU generation and variant.
    /// Capacities, compute resources, and peak rates are per TensorCore, including
    /// in MegaCore mode. tensorCoresPerChip gives the physical count per chip.
    ///
    /// Capacities and peak rates are nominal hardware specifications. Query PJRT
    /// for allocatable HBM after runtime reservations. Optional properties are
    /// unknown when null; they do not indicate whether an operation is supported.
    /// Reference:
    /// https://github.com/jax-ml/jax/blob/09f032dfcbdbe59e36bd4bbc02040545cb9c7d1e/jax/_src/tpu_info.py
    pub const ComputeCapability = enum {
        v2,
        v3,
        v4i,
        v4,
        v5e,
        v5p,
        v6e,
        v7,
        v7x,
        v8i,
        v8t,

        /// Parses a PJRT device kind, accepting both current and legacy names.
        pub fn parse(kind: []const u8) ?ComputeCapability {
            return std.StaticStringMap(ComputeCapability).initComptime(.{
                .{ "TPU v2", .v2 },
                .{ "TPU v3", .v3 },
                .{ "TPU v4 lite", .v4i },
                .{ "TPU v4", .v4 },
                .{ "TPU v5 lite", .v5e },
                .{ "TPU v5e", .v5e },
                .{ "TPU v5", .v5p },
                .{ "TPU v5p", .v5p },
                .{ "TPU v6 lite", .v6e },
                .{ "TPU v6e", .v6e },
                .{ "TPU7", .v7 },
                .{ "TPU7x", .v7x },
                .{ "TPU8i", .v8i },
                .{ "TPU8t", .v8t },
            }).get(kind);
        }

        /// Hardware generation shared by variants such as v5e and v5p.
        pub fn generation(self: ComputeCapability) u8 {
            return switch (self) {
                .v2 => 2,
                .v3 => 3,
                .v4i, .v4 => 4,
                .v5e, .v5p => 5,
                .v6e => 6,
                .v7, .v7x => 7,
                .v8i, .v8t => 8,
            };
        }

        /// Physical TensorCore count, independent of how PJRT exposes the chip's devices.
        pub fn tensorCoresPerChip(self: ComputeCapability) u8 {
            return switch (self) {
                .v2, .v3, .v4, .v5p, .v7, .v7x, .v8i => 2,
                .v4i, .v5e, .v6e, .v8t => 1,
            };
        }

        /// Number of 32-bit elements along each row of a vector register.
        pub fn numLanes(self: ComputeCapability) u16 {
            return switch (self) {
                .v2, .v3, .v4i, .v4, .v5e, .v5p, .v6e, .v7, .v7x, .v8i, .v8t => 128,
            };
        }

        /// Number of rows in a vector register; numLanes gives the row width.
        pub fn numSublanes(self: ComputeCapability) u16 {
            return switch (self) {
                .v2, .v3, .v4i, .v4, .v5e, .v5p, .v6e, .v7, .v7x, .v8i => 8,
                .v8t => 16,
            };
        }

        /// Number of columns in each matrix multiply unit's systolic array.
        pub fn mxuColumnSize(self: ComputeCapability) u16 {
            return switch (self) {
                .v2, .v3, .v4i, .v4, .v5e, .v5p => 128,
                .v6e, .v7, .v7x, .v8i, .v8t => 256,
            };
        }

        /// Number of matrix multiply units per TensorCore.
        pub fn numMxus(self: ComputeCapability) u8 {
            return switch (self) {
                .v2 => 1,
                .v3, .v6e, .v7, .v7x, .v8i, .v8t => 2,
                .v4i, .v4, .v5e, .v5p => 4,
            };
        }

        /// Number of 32-bit accumulator buffers per MXU. Each buffer holds
        /// numSublanes rows by mxuColumnSize columns.
        pub fn numAccumulators(self: ComputeCapability) ?u16 {
            return switch (self) {
                .v2, .v3, .v4i, .v4, .v5e, .v5p, .v6e => null,
                .v7, .v7x => 128,
                .v8i, .v8t => 256,
            };
        }

        /// Vector memory capacity in bytes, local to each TensorCore.
        /// Kernel buffers and register spills share this capacity; it cannot be
        /// pooled across cores, including in MegaCore mode.
        pub fn vmemCapacityBytes(self: ComputeCapability) u64 {
            const mib: u64 = 1024 * 1024;
            return switch (self) {
                .v2, .v3, .v4i, .v4 => 16 * mib,
                .v5p, .v7, .v7x => 64 * mib,
                .v5e, .v6e, .v8t => 128 * mib,
                .v8i => 192 * mib,
            };
        }

        /// Scalar memory capacity in bytes, used for control flow and dynamic indices.
        pub fn smemCapacityBytes(self: ComputeCapability) u64 {
            return switch (self) {
                .v2, .v3 => 16 * 1024,
                .v4i, .v4, .v5e, .v5p, .v6e, .v7, .v7x, .v8i, .v8t => 1024 * 1024,
            };
        }

        /// Nominal HBM bytes per TensorCore, before runtime reservations.
        pub fn nominalHbmCapacityBytes(self: ComputeCapability) u64 {
            const perChip: u64 = switch (self) {
                .v2 => 16_000_000_000,
                .v3, .v4, .v6e => 34_400_000_000,
                .v4i => 8_590_000_000,
                .v5e => 17_200_000_000,
                .v5p => 103_000_000_000,
                .v7, .v7x => 206_000_000_000,
                .v8i => 309_000_000_000,
                .v8t => 231_000_000_000,
            };
            return @divExact(perChip, self.tensorCoresPerChip());
        }

        /// CMEM capacity in bytes per TensorCore.
        pub fn cmemCapacityBytes(self: ComputeCapability) ?u64 {
            const perChip: u64 = switch (self) {
                .v4i, .v4 => 134_000_000,
                .v2, .v3, .v5e, .v5p, .v6e, .v7, .v7x, .v8i, .v8t => return null,
            };
            return @divExact(perChip, self.tensorCoresPerChip());
        }

        /// Theoretical HBM bandwidth in bytes/second per TensorCore.
        pub fn peakHbmBandwidthBytesPerSecond(self: ComputeCapability) u64 {
            const perChip: u64 = switch (self) {
                .v2 => 716_000_000_000,
                .v3 => 825_000_000_000,
                .v4i => 614_000_000_000,
                .v4 => 1_230_000_000_000,
                .v5e => 820_000_000_000,
                .v5p => 2_460_000_000_000,
                .v6e => 1_640_000_000_000,
                .v7, .v7x => 7_400_000_000_000,
                .v8i => 8_600_000_000_000,
                .v8t => 6_400_000_000_000,
            };
            return @divExact(perChip, self.tensorCoresPerChip());
        }

        /// Peak BF16 operations/second per TensorCore; a multiply-add counts as two operations.
        pub fn peakBf16OpsPerSecond(self: ComputeCapability) u64 {
            const perChip: u64 = switch (self) {
                .v2 => 46_000_000_000_000,
                .v3 => 140_000_000_000_000,
                .v4i => 137_000_000_000_000,
                .v4 => 275_000_000_000_000,
                .v5e => 197_000_000_000_000,
                .v5p => 459_000_000_000_000,
                .v6e => 920_000_000_000_000,
                .v7, .v7x => 2_310_000_000_000_000,
                .v8i => 1_101_000_000_000_000,
                .v8t => 996_100_000_000_000,
            };
            return @divExact(perChip, self.tensorCoresPerChip());
        }

        /// Peak FP8 operations/second per TensorCore; a multiply-add counts as two operations.
        /// Use supportsMatmul to check native operand types independently of peak rates.
        pub fn peakFp8OpsPerSecond(self: ComputeCapability) ?u64 {
            const perChip: u64 = switch (self) {
                .v2, .v3, .v4i, .v4, .v5e, .v5p => return null,
                .v6e => 920_000_000_000_000,
                .v7, .v7x => 4_600_000_000_000_000,
                .v8i => 8_808_000_000_000_000,
                .v8t => 5_976_900_000_000_000,
            };
            return @divExact(perChip, self.tensorCoresPerChip());
        }

        /// Peak INT8 operations/second per TensorCore; a multiply-add counts as two operations.
        pub fn peakInt8OpsPerSecond(self: ComputeCapability) ?u64 {
            const perChip: u64 = switch (self) {
                .v2, .v3, .v4i, .v4, .v7, .v7x, .v8i => return null,
                .v5e => 394_000_000_000_000,
                .v5p => 918_000_000_000_000,
                .v6e => 1_840_000_000_000_000,
                .v8t => 996_100_000_000_000,
            };
            return @divExact(perChip, self.tensorCoresPerChip());
        }

        /// Peak INT4 operations/second per TensorCore; a multiply-add counts as two operations.
        pub fn peakInt4OpsPerSecond(self: ComputeCapability) ?u64 {
            const perChip: u64 = switch (self) {
                .v2, .v3, .v4i, .v4, .v7, .v7x, .v8i => return null,
                .v5e => 788_000_000_000_000,
                .v5p => 1_840_000_000_000_000,
                .v6e => 3_680_000_000_000_000,
                .v8t => 11_953_800_000_000_000,
            };
            return @divExact(perChip, self.tensorCoresPerChip());
        }

        /// Default number of rows in a vector-memory tile for the element type.
        /// Narrow elements can pack multiple values into each 32-bit register slot.
        /// XLA flags can override this layout heuristic; it is not an SMEM constraint.
        pub fn sublaneTiling(self: ComputeCapability, dtype: zml.DataType) u16 {
            const bits = dtype.bitSizeOf();
            stdx.debug.assert(bits <= 32, "TPU sublane tiling requires at most 32-bit elements, got {}", .{dtype});
            return switch (self) {
                .v2, .v3, .v4i, .v4, .v5e, .v5p, .v6e => switch (bits) {
                    16, 32 => self.numSublanes(),
                    else => self.numSublanes() * @divExact(32, bits),
                },
                .v7, .v7x, .v8i, .v8t => self.numSublanes() * @divExact(32, bits),
            };
        }

        /// Whether the MXU accepts this pair of operand types without inserting casts.
        pub fn supportsMatmul(self: ComputeCapability, lhs: zml.DataType, rhs: zml.DataType) bool {
            return switch (self) {
                .v2, .v3 => lhs == .f32 and rhs == .f32,
                .v4i, .v4 => switch (lhs) {
                    .f32, .bf16 => switch (rhs) {
                        .f32, .bf16, .i8 => true,
                        else => false,
                    },
                    else => false,
                },
                .v5e, .v5p, .v6e => switch (lhs) {
                    .f32, .bf16, .f8e5m2, .f8e4m3b11fnuz => switch (rhs) {
                        .f32, .bf16, .f8e5m2, .f8e4m3b11fnuz => true,
                        else => false,
                    },
                    .i8, .u8 => switch (rhs) {
                        .i8, .u8 => true,
                        else => false,
                    },
                    .i4, .u4 => switch (rhs) {
                        .i4, .u4 => true,
                        else => false,
                    },
                    else => false,
                },
                .v7, .v7x => switch (lhs) {
                    .f32, .bf16 => switch (rhs) {
                        .f32, .bf16, .f8e5m2, .f8e4m3fn => true,
                        else => false,
                    },
                    .f8e5m2, .f8e4m3fn => switch (rhs) {
                        .f8e5m2, .f8e4m3fn => true,
                        else => false,
                    },
                    else => false,
                },
                .v8i => switch (lhs) {
                    .f32, .bf16 => switch (rhs) {
                        .f32, .bf16, .f8e5m2, .f8e4m3fn, .i4, .u4 => true,
                        else => false,
                    },
                    .f8e5m2, .f8e4m3fn => switch (rhs) {
                        .f8e5m2, .f8e4m3fn, .i4, .u4 => true,
                        else => false,
                    },
                    else => false,
                },
                .v8t => switch (lhs) {
                    .f32, .bf16, .f8e5m2, .f8e4m3fn => switch (rhs) {
                        .f32, .bf16, .f8e5m2, .f8e4m3fn, .i4 => true,
                        else => false,
                    },
                    else => false,
                },
            };
        }
    };

    pub fn computeCapability(platform: *const zml.Platform) ComputeCapability {
        stdx.debug.assert(platform.target == .tpu, "computeCapability expects .tpu platform, got {}", .{platform.target});
        const device = platform.pjrt_client.devices(platform.pjrt_api)[0];

        return ComputeCapability.parse(device.getDescription(platform.pjrt_api).kind(platform.pjrt_api)).?;
    }
};

fn dataTypeFromFfiDataType(ffi_dt: pjrt.ffi.DataType) zml.DataType {
    return switch (ffi_dt) {
        .bool => .bool,
        .i8 => .i8,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .u8 => .u8,
        .u16 => .u16,
        .u32 => .u32,
        .u64 => .u64,
        .f16 => .f16,
        .f32 => .f32,
        .f64 => .f64,
        .bf16 => .bf16,
        .c64 => .c64,
        .c128 => .c128,
        .f8e5m2 => .f8e5m2,
        .f8e4m3fn => .f8e4m3fn,
        .f8e4m3b11fnuz => .f8e4m3b11fnuz,
        .f8e5m2fnuz => .f8e5m2fnuz,
        .f8e4m3fnuz => .f8e4m3fnuz,
        else => unreachable,
    };
}

fn shapeFromFfiBuffer(buffer: *const pjrt.ffi.Buffer) zml.Shape {
    return .init(buffer.dims(), dataTypeFromFfiDataType(buffer.dtype));
}

fn getScalarAttributeAs(comptime T: type, call_frame: *pjrt.ffi.CallFrame, attribute_name: []const u8) ?T {
    const attribute = call_frame.attrs.getByName(.scalar, attribute_name) orelse return null;
    return attribute.get(T);
}

fn printCallback(call_frame: *pjrt.ffi.CallFrame) callconv(.c) ?*pjrt.ffi.Error {
    return printCallbackInner(call_frame) catch |e| b: {
        log.err("Error in print callback: {}", .{e});
        break :b pjrt.ffi.Error.create(call_frame.api, .unknown, "Unknown");
    };
}

fn printCallbackInner(call_frame: *pjrt.ffi.CallFrame) !?*pjrt.ffi.Error {
    if (call_frame.registeringHook()) return null;

    const buffers = call_frame.args.buffers();
    if (buffers.len <= 0) return null;

    const pjrt_api: *pjrt.Api = @ptrFromInt(getScalarAttributeAs(u64, call_frame, "pjrt_api").?);
    const pjrt_client: *pjrt.Client = @ptrFromInt(getScalarAttributeAs(u64, call_frame, "pjrt_client").?);

    const device_ordinal: usize = @intCast(try call_frame.ctx.getDeviceOrdinal(call_frame.api));

    const buffer = buffers[0];
    const shape = shapeFromFfiBuffer(buffer);

    // NOTE(Corentin): This is a hack. We take the first non device memory, hoping that it's host visible,
    // and copy the buffer there to read it on the CPU and print it.
    // The FFI device ordinal is the local hardware id (e.g. CUDA device number),
    // not a position in the device list.
    const device = for (pjrt_client.addressableDevices(pjrt_api)) |candidate| {
        if (candidate.localHardwareId(pjrt_api) == device_ordinal) break candidate;
    } else return error.DeviceNotFound;
    const addressable_memories = device.addressableMemories(pjrt_api);
    const first_non_device_memory = for (addressable_memories) |memory| {
        if (!std.mem.eql(u8, memory.kind_(pjrt_api), "device")) break memory;
    } else return error.MemoryNotFound;

    const pjrt_buffer = try pjrt_client.createViewOfDeviceBuffer(pjrt_api, .{
        .device_buffer_ptr = buffer.data,
        .dims = shape.dims(),
        .element_type = pjrtx.bufferTypeFromDtype(shape.dtype()),
        .device = device,
        .layout = .tiled(.{
            .minor_to_major = constants.minorToMajor(shape.rank()),
            .tile_dims = &.{},
            .tile_dims_sizes = &.{},
        }),
    });
    defer pjrt_buffer.deinit(pjrt_api);

    const host_pjrt_buffer = try pjrt_buffer.copyToMemory(pjrt_api, first_non_device_memory);
    defer host_pjrt_buffer.deinit(pjrt_api);

    const event = host_pjrt_buffer.readyEvent(pjrt_api);
    defer event.deinit(pjrt_api);
    try event.awaitRaw(pjrt_api);

    const host_visible_data: [*]u8 = @ptrCast(@alignCast(try host_pjrt_buffer.opaqueDeviceMemoryDataPointer(pjrt_api)));

    const slice: zml.Slice = .init(shape, host_visible_data[0..shape.byteSize()]);
    const name = call_frame.attrs.getByName(.string, "name").?.slice();

    std.debug.print("{s} [device={d}]: {d}\n", .{ name, device_ordinal, slice });

    return null;
}

test "platform defaultMemoryLayout is boring" {
    const platform = zml.testing.env();

    const shapes = [_][]const i64{
        &.{4096},
        &.{ 4096, 4096 },
        &.{ 4096, 4096, 4096 },
    };
    for (shapes) |dims| {
        // Checks that the PJRT client always return the same thing than `platform.defaultMemoryLayout`
        // This allows to bypass the PJRT calls and the string of pjrt_client.defaultMemoryLayout.
        const default_layout = try platform.pjrt_client.defaultMemoryLayout(platform.pjrt_api, pjrtx.bufferTypeFromDtype(.f32), dims);
        const mem_layout = default_layout.toMemoryLayout();

        if (platform.target == .furiosa) {
            try std.testing.expectEqualDeep(mem_layout.view(), platform.defaultMemoryLayout(dims, .f32).view());
            continue;
        }

        // Note: I'm not just calling platform.defaultMemoryLayout because I'm investigating
        // wether TPU requires its special branch.
        try std.testing.expectEqualDeep(mem_layout.view(), pjrt.MemoryLayout.View{
            .tiled = .{
                .minor_to_major = constants.minorToMajor(@intCast(dims.len)),
                .tile_dims = &.{},
                .tile_dims_sizes = &.{},
            },
        });
    }
}

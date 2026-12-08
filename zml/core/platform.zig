const std = @import("std");
const builtin = @import("builtin");

const c = @import("c");
pub const Capabilities = @import("platforms").Capabilities;
const constants = @import("zml/constants");
const cuda = @import("platforms/cuda");
const pjrt = @import("pjrt");
const profiler_ = @import("zml/profiling").profiler;
const rocm = @import("platforms/rocm");
const stdx = @import("stdx");
pub const Target = @import("platforms").Platform;

const Exe = @import("exe.zig").Exe;
const flashinfer_cutlass_contract = @import("flashinfer_cutlass/contract.zig");
const flashinfer_cutlass_runtime = @import("flashinfer_cutlass/runtime.zig");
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
    addressable_by_devices: []*const Device,

    fn init(allocator: std.mem.Allocator, pjrt_memory: *const pjrt.Memory, platform: *Platform) !Memory {
        const pjrt_addressable_by_devices = pjrt_memory.addressableByDevices(platform.pjrt_api);
        const addressable_by_devices = try allocator.alloc(*const Device, pjrt_addressable_by_devices.len);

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
                const zml_kind: Memory.Kind = switch (self.kind().len) {
                    "device".len => .device,
                    "pinned_host".len => .host_pinned,
                    "unpinned_host".len => .host_unpinned,
                    else => std.debug.panic("unknown memory {s}", .{self.kind()}),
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
            addressable_by_device.* = self.platform.deviceFromPjrt(pjrt_device);
        }
    }
};

pub const Device = struct {
    platform: *const Platform,
    pjrt_device: *const pjrt.Device,
    pjrt_desc: *const pjrt.DeviceDescription,
    capabilities: Capabilities,
    addressable_memories: []*const Memory,
    memory_by_kind: std.EnumArray(Memory.Kind, ?*const Memory),

    fn init(allocator: std.mem.Allocator, pjrt_device_: *const pjrt.Device, platform: *const Platform) !Device {
        const description = pjrt_device_.getDescription(platform.pjrt_api);
        const capabilities = queryDeviceCapabilities(
            platform.target,
            description.kind(platform.pjrt_api),
            description.attributes(platform.pjrt_api),
            @intCast(pjrt_device_.localHardwareId(platform.pjrt_api)),
        ) catch |err| {
            log.err("Could not detect the compute capability of {s} device {d} ({s})", .{
                @tagName(platform.target),
                description.id(platform.pjrt_api),
                description.kind(platform.pjrt_api),
            });
            return err;
        };

        const pjrt_addressable_memories = pjrt_device_.addressableMemories(platform.pjrt_api);
        const addressable_memories = try allocator.alloc(*const Memory, pjrt_addressable_memories.len);
        errdefer allocator.free(addressable_memories);
        for (pjrt_addressable_memories, addressable_memories) |pjrt_memory, *addressable_memory| {
            addressable_memory.* = platform.memoryFromPjrt(pjrt_memory);
        }

        // Cache memory lookups since they are expensive
        const default_memory: *const Memory = resolveDefaultMemory(pjrt_device_, platform, addressable_memories);
        const memory_by_kind: std.EnumArray(Memory.Kind, ?*const Memory) = .init(.{
            .default = default_memory,
            .device = resolveMemory(addressable_memories, .device),
            .host_pinned = resolveMemory(addressable_memories, .host_pinned),
            .host_unpinned = resolveMemory(addressable_memories, .host_unpinned),
        });

        return .{
            .platform = platform,
            .pjrt_device = pjrt_device_,
            .pjrt_desc = description,
            .capabilities = capabilities,
            .addressable_memories = addressable_memories,
            .memory_by_kind = memory_by_kind,
        };
    }

    fn deinit(self: *Device, allocator: std.mem.Allocator) void {
        allocator.free(self.addressable_memories);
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

    pub fn id(self: Device) u32 {
        return @intCast(self.pjrt_desc.id(self.platform.pjrt_api));
    }

    pub fn processIndex(self: Device) i32 {
        return self.pjrt_desc.processIndex(self.platform.pjrt_api);
    }

    pub fn localHardwareId(self: Device) i32 {
        return @intCast(self.pjrt_device.localHardwareId(self.platform.pjrt_api));
    }

    pub fn kind(self: Device) []const u8 {
        return self.pjrt_desc.kind(self.platform.pjrt_api);
    }

    pub fn debugString(self: Device) []const u8 {
        return self.pjrt_desc.debugString(self.platform.pjrt_api);
    }

    pub fn toString(self: Device) []const u8 {
        return self.pjrt_desc.toString(self.platform.pjrt_api);
    }

    pub fn memoryStats(self: Device) pjrt.Device.MemoryStats {
        return self.pjrt_device.memoryStats(self.platform.pjrt_api) catch .zeroes;
    }

    /// NUMA node closest to the device, when the plugin reports one.
    pub fn numaNode(self: Device) ?u32 {
        const attributes = self.pjrt_device.attributes(self.platform.pjrt_api) catch return null;
        defer attributes.deinit();

        const value = attributes.get("numa_node") orelse return null;

        return switch (value) {
            .int64 => |node| std.math.cast(u32, node),
            else => null,
        };
    }

    pub fn format(self: Device, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        try writer.print("{s} ({s})", .{
            self.pjrt_desc.kind(self.platform.pjrt_api),
            self.pjrt_desc.debugString(self.platform.pjrt_api),
        });
    }

    pub fn memory(self: *const Device, memory_kind: Memory.Kind) ?*const Memory {
        return self.memory_by_kind.values[@backingInt(memory_kind)];
    }
};

fn mergeDevicesCapabilities(devices: []const Device) !Capabilities {
    if (devices.len == 0) return error.MissingDevices;
    var common = devices[0].capabilities;
    for (devices[1..]) |device| {
        common = try common.merge(device.capabilities);
    }
    return common;
}

fn queryDeviceCapabilities(
    target: Target,
    device_kind: []const u8,
    attributes: []const pjrt.NamedValue,
    local_hardware_id: i32,
) error{UnsupportedArchitecture}!Capabilities {
    var capability_text: ?[]const u8 = null;
    var vendor_id: ?u32 = null;
    var device_id: ?u32 = null;
    var ip_version: ?u32 = null;
    for (attributes) |attr| {
        if (std.mem.eql(u8, attr.name(), "compute_capability")) {
            capability_text = switch (attr.value()) {
                .string => |value| value,
                else => null,
            };
        } else if (std.mem.eql(u8, attr.name(), "vendor_id")) {
            vendor_id = hardwareIdAttribute(attr);
        } else if (std.mem.eql(u8, attr.name(), "pci_device_id")) {
            device_id = hardwareIdAttribute(attr);
        } else if (std.mem.eql(u8, attr.name(), "ip_version")) {
            ip_version = hardwareIdAttribute(attr);
        }
    }
    return switch (target) {
        .cuda => .{ .cuda = .init(
            Capabilities.Cuda.Compute.parse(capability_text orelse return error.UnsupportedArchitecture) orelse return error.UnsupportedArchitecture,
            cudaHardwareProperties(attributes, local_hardware_id),
        ) },
        .rocm => .{ .rocm = .init(
            Capabilities.Rocm.Compute.parse(capability_text orelse return error.UnsupportedArchitecture) orelse return error.UnsupportedArchitecture,
            rocmHardwareProperties(attributes, local_hardware_id),
        ) },
        .oneapi => blk: {
            if (vendor_id) |vendor| if (vendor != 0x8086) return error.UnsupportedArchitecture;
            const compute = compute: {
                // A reported but unrecognized numeric identifier must not fall back to branding.
                if (ip_version) |ip| break :compute Capabilities.OneApi.Compute.fromIpVersion(ip) orelse return error.UnsupportedArchitecture;
                if (device_id) |id| break :compute Capabilities.OneApi.Compute.fromDeviceId(id) orelse return error.UnsupportedArchitecture;
                if (capability_text) |value| {
                    if (Capabilities.OneApi.Compute.parse(value)) |cc| break :compute cc;
                    if (!std.ascii.eqlIgnoreCase(value, "unknown") and value.len != 0) return error.UnsupportedArchitecture;
                }
                break :compute Capabilities.OneApi.Compute.parseDeviceKind(device_kind) orelse return error.UnsupportedArchitecture;
            };
            break :blk .{ .oneapi = .init(compute, oneapiHardwareProperties(attributes)) };
        },
        inline else => |backend| @unionInit(Capabilities, @tagName(backend), {}),
    };
}

fn hardwareIdAttribute(attr: pjrt.NamedValue) ?u32 {
    return switch (attr.value()) {
        .int64 => |value| std.math.cast(u32, value),
        else => null,
    };
}

fn cudaHardwareProperties(attributes: []const pjrt.NamedValue, local_hardware_id: i32) Capabilities.Cuda.Hardware.Properties {
    return restrictCudaHardwareProperties(attributes, cuda.queryHardwareProperties(local_hardware_id) catch .{});
}

fn restrictCudaHardwareProperties(attributes: []const pjrt.NamedValue, reported: Capabilities.Cuda.Hardware.Properties) Capabilities.Cuda.Hardware.Properties {
    var device = reported;
    for (attributes) |attribute| {
        const value = switch (attribute.value()) {
            .int64 => |value| std.math.cast(u64, value) orelse continue,
            else => continue,
        };
        if (value == 0) continue;
        // PJRT can expose a smaller resource partition than the driver device.
        // Keep that restriction even when the driver reports additional limits.
        if (std.mem.eql(u8, attribute.name(), "core_count")) {
            const count = std.math.cast(u32, value) orelse continue;
            device.multiprocessorCount = @min(device.multiprocessorCount orelse count, count);
        } else if (std.mem.eql(u8, attribute.name(), "shared_memory_per_block_optin")) {
            const bytes = std.math.cast(u32, value) orelse continue;
            device.sharedMemoryPerBlockOptinLimit = @min(device.sharedMemoryPerBlockOptinLimit orelse bytes, bytes);
        } else if (std.mem.eql(u8, attribute.name(), "device_memory_bytes_limit")) {
            device.globalMemoryBytes = @min(device.globalMemoryBytes orelse value, value);
        }
    }
    return device;
}

fn rocmHardwareProperties(attributes: []const pjrt.NamedValue, local_hardware_id: i32) Capabilities.Rocm.Hardware.Properties {
    return restrictRocmHardwareProperties(attributes, rocm.queryHardwareProperties(local_hardware_id) catch .{});
}

fn restrictRocmHardwareProperties(attributes: []const pjrt.NamedValue, reported: Capabilities.Rocm.Hardware.Properties) Capabilities.Rocm.Hardware.Properties {
    var properties = reported;
    for (attributes) |attribute| {
        const value = switch (attribute.value()) {
            .int64 => |value| std.math.cast(u64, value) orelse continue,
            else => continue,
        };
        // PJRT uses zero for unavailable device-description properties.
        if (value == 0) continue;
        if (std.mem.eql(u8, attribute.name(), "core_count")) {
            const count = std.math.cast(u32, value) orelse continue;
            properties.multiprocessorCount = @min(properties.multiprocessorCount orelse count, count);
        } else if (std.mem.eql(u8, attribute.name(), "shared_memory_per_block_optin")) {
            const bytes = std.math.cast(u32, value) orelse continue;
            properties.sharedMemoryPerBlockLimit = @min(properties.sharedMemoryPerBlockLimit orelse bytes, bytes);
        } else if (std.mem.eql(u8, attribute.name(), "device_memory_bytes_limit")) {
            properties.globalMemoryBytes = @min(properties.globalMemoryBytes orelse value, value);
        }
    }
    return properties;
}

fn oneapiHardwareProperties(attributes: []const pjrt.NamedValue) Capabilities.OneApi.Hardware.Properties {
    var properties: Capabilities.OneApi.Hardware.Properties = .{};
    for (attributes) |attribute| {
        const value = switch (attribute.value()) {
            .int64 => |value| std.math.cast(u64, value) orelse continue,
            else => continue,
        };
        // PJRT uses zero for unavailable device-description properties.
        if (value == 0) continue;
        if (std.mem.eql(u8, attribute.name(), "core_count")) {
            const count = std.math.cast(u32, value) orelse continue;
            properties.coreCount = @min(properties.coreCount orelse count, count);
        } else if (std.mem.eql(u8, attribute.name(), "shared_memory_per_block_optin")) {
            const bytes = std.math.cast(u32, value) orelse continue;
            properties.sharedMemoryPerWorkgroupLimit = @min(properties.sharedMemoryPerWorkgroupLimit orelse bytes, bytes);
        } else if (std.mem.eql(u8, attribute.name(), "device_memory_bytes_limit")) {
            properties.globalMemoryBytes = @min(properties.globalMemoryBytes orelse value, value);
        }
    }
    return properties;
}

fn platformDeviceSortId(target: Target, device: Device) usize {
    return switch (target) {
        .neuron => @intCast(device.localHardwareId()),
        .cuda, .rocm, .tpu, .cpu, .oneapi, .metal, .furiosa => device.id(),
    };
}

fn sortDevicesById(target: Target, devices: []Device) void {
    const Context = struct {
        target: Target,

        fn lessThan(ctx: @This(), lhs: Device, rhs: Device) bool {
            return platformDeviceSortId(ctx.target, lhs) < platformDeviceSortId(ctx.target, rhs);
        }
    };

    std.mem.sort(Device, devices, Context{ .target = target }, Context.lessThan);

    if (builtin.mode == .debug) {
        for (devices, 0..) |device, expected_id| {
            std.debug.assert(platformDeviceSortId(target, device) == expected_id);
        }
    }
}

// State union tagged on target platform to handle related resources
pub const State = union(Target) {
    cpu: void,
    cuda: CudaState,
    rocm: void,
    tpu: void,
    neuron: void,
    oneapi: void,
    metal: void,
    furiosa: void,

    pub const CudaState = struct {
        flashinfer_cutlass_moe_runners: ?*flashinfer_cutlass_runtime.Runners = null,

        fn deinit(self: *CudaState) void {
            if (self.flashinfer_cutlass_moe_runners) |runners| {
                runners.deinit();
                self.flashinfer_cutlass_moe_runners = null;
            }
        }
    };

    pub fn init(target: Target) State {
        return switch (target) {
            .cpu => .{ .cpu = {} },
            .cuda => .{ .cuda = .{} },
            .rocm => .{ .rocm = {} },
            .tpu => .{ .tpu = {} },
            .neuron => .{ .neuron = {} },
            .oneapi => .{ .oneapi = {} },
            .metal => .{ .metal = {} },
            .furiosa => .{ .furiosa = {} },
        };
    }

    pub fn deinit(self: *State) void {
        switch (self.*) {
            .cuda => |*cuda_state| cuda_state.deinit(),
            else => {},
        }
    }
};

pub const Platform = struct {
    arena: std.heap.ArenaAllocator,
    target: Target,
    pjrt_api: *const pjrt.Api,
    pjrt_client: *pjrt.Client,
    state: State,
    devices: []const Device,
    /// Common compute capability and conservative hardware properties across all devices.
    capabilities: Capabilities,
    memories: []const Memory,
    physical_mesh: zml.Sharding.PhysicalMesh,
    meshes: std.StringArrayHashMapUnmanaged(*const zml.Mesh),
    replicated_mesh: *const zml.Mesh,
    io_impl: IoImpl,

    pub const MAX_NUM_DEVICES: u16 = if (Target.tpu.isEnabled()) 64 else 32;

    pub const IoImpl = enum {
        threaded,
        zio,
    };

    pub fn init(allocator: std.mem.Allocator, io: std.Io, target: Target, options: CreateOptions) !*Platform {
        const api = try loadOrGetApi(allocator, io, target);

        var named_values_buf: [16]pjrt.NamedValue = undefined;
        const pjrt_client = try pjrt.Client.init(api, options.toNamedValues(target, &named_values_buf));
        errdefer pjrt_client.deinit(api);
        const pjrt_devices = pjrt_client.addressableDevices(api);
        try validateDeviceCount(target, pjrt_devices.len);
        if (pjrt_devices.len > MAX_NUM_DEVICES) {
            log.warn("platform {} got {} devices, but ZML only support up to {} devices. Some devices won't be used.", .{ target, pjrt_devices.len, MAX_NUM_DEVICES });
        }

        const pjrt_memories = pjrt_client.addressableMemories(api);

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
                .pjrt_client = pjrt_client,
                .state = State.init(target),
                .meshes = .empty,
                .replicated_mesh = undefined,
                // set below
                .devices = undefined,
                .capabilities = undefined,
                .memories = undefined,
                .physical_mesh = undefined,
                .io_impl = options.io_impl,
            };
            break :platform platform;
        };

        const arena = platform.arena.allocator();
        errdefer platform.arena.deinit();
        try platform.meshes.ensureTotalCapacity(arena, 8);

        {
            const devices = try arena.alloc(Device, pjrt_devices.len);
            platform.devices = devices;
            const memories = try arena.alloc(Memory, pjrt_memories.len);
            platform.memories = memories;

            // TODO: part of the complication here is that we layout the data in spaghetti mode,
            // where devices and memories point to each other and also point to the platform.
            for (pjrt_memories, memories) |pjrt_memory, *platform_memory| {
                platform_memory.* = try .init(arena, pjrt_memory, platform);
            }
            for (pjrt_devices, devices) |pjrt_device, *platform_device| {
                platform_device.* = try .init(arena, pjrt_device, platform);
            }
            platform.capabilities = mergeDevicesCapabilities(devices) catch |err| {
                log.err("Devices on the {s} platform must share the same compute capability", .{@tagName(target)});
                return err;
            };
            sortDevicesById(target, devices);
            for (memories) |*platform_memory| {
                platform_memory.populateAddressableByDevices();
            }

            platform.physical_mesh = try switch (options.physical_mesh) {
                .auto => zml.Sharding.PhysicalMesh.auto(arena, target, devices),
                .custom => |builder| builder(arena, target, devices),
            };
            platform.replicated_mesh = try platform.registerMesh("replicated", .mesh(.{ .all = .high_bandwidth }));
        }

        switch (target) {
            .cuda => {
                initFlashinferCutlass(platform, io) catch |err| {
                    log.warn("Failed to initialize Flashinfer CUTLASS MoE: {}", .{err});
                };
            },
            else => {},
        }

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
            break init(allocator, io, target, options) catch continue;
        } else error.Unavailable;
    }

    pub fn formatWithAttributes(self: *const Platform, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        const tee = "├─ ";
        const line = "│  ";
        const langle = "└─ ";

        try writer.print("platform: {s}\n", .{@tagName(self.target)});
        try writer.print("version: {f}\n", .{self.pjrt_api.version()});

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

        try writer.print("devices:\n", .{});
        for (self.devices, 0..) |device, i| {
            const is_last_device = i == self.devices.len - 1;
            const child_indent = if (is_last_device) "   " else line;

            try writer.print("{s}{f}\n", .{ if (is_last_device) langle else tee, device });

            {
                const device_attrs = device.pjrt_desc.attributes(self.pjrt_api);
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
        for (self.devices(), 0..) |device, i| {
            try writer.print("{s}(\"{s}\")", .{ device.toString(), device.kind() });
            if (i < self.devices.len - 1) try writer.writeAll(", ");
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
        if (entry.found_existing) {
            std.debug.panic("Another mesh already exists with this name: {s}", .{name});
        }

        const owned_name = try arena.dupe(u8, name);
        const owned_mesh = try arena.create(Sharding.Mesh);
        owned_mesh.* = try .init(owned_name, &platform.physical_mesh, logical, strategy);
        entry.key_ptr.* = owned_name;
        entry.value_ptr.* = owned_mesh;

        return owned_mesh;
    }

    fn memoryFromPjrt(self: *const Platform, pjrt_memory: *const pjrt.Memory) *const Memory {
        for (self.memories) |*mem| {
            if (mem.pjrt_memory == pjrt_memory) return mem;
        }
        unreachable;
    }

    fn deviceFromPjrt(self: *const Platform, pjrt_device: *const pjrt.Device) *const Device {
        for (self.devices) |*device| {
            if (device.pjrt_device == pjrt_device) return device;
        }
        unreachable;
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
        const attribute = platform.devices[0].pjrt_desc.attribute(platform.pjrt_api, "core_count") orelse return null;
        return if (attribute.int64 > 0) std.math.cast(u32, attribute.int64) else null;
    }
};

pub const CreateOptions = struct {
    pub const CreatePhysicalMeshFn = *const fn (
        allocator: std.mem.Allocator,
        target: Target,
        devices: []const Device,
    ) anyerror!zml.Sharding.PhysicalMesh;

    pub const PhysicalMesh = union(enum) {
        auto,
        custom: CreatePhysicalMeshFn,
    };

    physical_mesh: PhysicalMesh = .auto,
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
        // visible_devices: []const i64 = &.{},
        // node_id
        // num_nodes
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

    pub fn toNamedValues(self: CreateOptions, target: Target, out: []pjrt.NamedValue) []pjrt.NamedValue {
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
        return values.items;
    }
};

fn initFlashinferCutlass(platform: *Platform, io: std.Io) !void {
    if (comptime !Target.cuda.isEnabled()) return error.UnsupportedPlatform;
    const compute = platform.capabilities.cuda.compute;

    const allocator = platform.arena.allocator();
    const runners = try allocator.create(flashinfer_cutlass_runtime.Runners);
    errdefer allocator.destroy(runners);

    try flashinfer_cutlass_runtime.load(allocator, io, @backingInt(compute));

    runners.* = .{};
    errdefer runners.deinit();

    try platform.registerFfi(.{
        .name = flashinfer_cutlass_contract.name,
        .handler = flashinfer_cutlass_runtime.handler,
        .traits = .{ .command_buffer_compatible = true },
        .platform_name = if (flashinfer_cutlass_contract.compute_on_host) "Host" else null,
    });

    platform.state.cuda.flashinfer_cutlass_moe_runners = runners;
}

pub const metal = struct {
    pub fn computeCapability(platform: *const zml.Platform) ?[]const u8 {
        if (platform.target != .metal or platform.devices.len == 0) return null;
        const attribute = platform.devices[0].pjrt_desc.attribute(platform.pjrt_api, "compute_capability") orelse return null;
        return attribute.string;
    }

    /// True when the Metal device supports NAX matrix ops on this host OS and
    /// `XLA_METAL_DISABLE_NAX` is not set (reported by the Metal PJRT plugin).
    pub fn hasNax(platform: *const zml.Platform) bool {
        if (platform.target != .metal or platform.devices.len == 0) return false;
        const attribute = platform.devices[0].pjrt_desc.attribute(platform.pjrt_api, "has_nax") orelse return false;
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
    const device = pjrt_client.devices(pjrt_api)[device_ordinal];
    const addressable_memories = device.addressableMemories(pjrt_api);
    const first_non_device_memory = for (addressable_memories) |memory| {
        if (!std.mem.eql(u8, memory.kind_(pjrt_api), "device")) break memory;
    } else return error.MemoryNotFound;

    var pjrt_buffer = try pjrt_client.createViewOfDeviceBuffer(pjrt_api, .{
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

    pjrt_buffer = try pjrt_buffer.copyToMemory(pjrt_api, first_non_device_memory);

    const event = pjrt_buffer.readyEvent(pjrt_api);
    defer event.deinit(pjrt_api);
    try event.awaitRaw(pjrt_api);

    const host_visible_data: [*]u8 = @ptrCast(@alignCast(try pjrt_buffer.opaqueDeviceMemoryDataPointer(pjrt_api)));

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

test "CUDA hardware properties preserve missing values and PJRT resource partitions" {
    const reported = cudaHardwareProperties(&.{
        .init(.int64, "core_count", 14),
        .init(.int64, "shared_memory_per_block_optin", 227 * 1024),
        .init(.int64, "device_memory_bytes_limit", 10 * 1024 * 1024 * 1024),
    }, -1);
    try std.testing.expectEqual(14, reported.multiprocessorCount);
    try std.testing.expectEqual(227 * 1024, reported.sharedMemoryPerBlockOptinLimit);
    try std.testing.expectEqual(null, reported.l2CacheBytes);
    try std.testing.expectEqual(null, reported.clusterLaunch);

    const measured = restrictCudaHardwareProperties(&.{
        .init(.int64, "core_count", 14),
        .init(.int64, "shared_memory_per_block_optin", 64 * 1024),
        .init(.int64, "device_memory_bytes_limit", 10 * 1024 * 1024 * 1024),
    }, .{
        .multiprocessorCount = 132,
        .sharedMemoryPerBlockOptinLimit = 227 * 1024,
        .globalMemoryBytes = 80 * 1024 * 1024 * 1024,
        .persistingL2CacheBytes = 0,
    });
    try std.testing.expectEqual(14, measured.multiprocessorCount);
    try std.testing.expectEqual(64 * 1024, measured.sharedMemoryPerBlockOptinLimit);
    try std.testing.expectEqual(10 * 1024 * 1024 * 1024, measured.globalMemoryBytes);
    try std.testing.expectEqual(0, measured.persistingL2CacheBytes);

    const missing = cudaHardwareProperties(&.{
        .init(.string, "core_count", "132"),
        .init(.int64, "core_count", -1),
        .init(.int64, "core_count", 0),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
        .init(.int64, "device_memory_bytes_limit", -1),
    }, -1);
    try std.testing.expectEqualDeep(Capabilities.Cuda.Hardware.Properties{}, missing);
}

test "ROCm device discovery retains partition capacities and rejects invalid properties" {
    const reported = try queryDeviceCapabilities(.rocm, "", &.{
        .init(.string, "compute_capability", "gfx950:sramecc+:xnack-"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 64 * 1024),
        .init(.int64, "device_memory_bytes_limit", 36 * 1024 * 1024 * 1024),
    }, -1);
    const caps = reported.rocm;
    try std.testing.expectEqual(Capabilities.Rocm.Compute.gfx950, caps.compute);
    try std.testing.expectEqual(32, caps.hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(36 * 1024 * 1024 * 1024, caps.hardware.properties.globalMemoryBytes);
    try std.testing.expectEqual(64 * 1024, caps.hardware.limits.sharedMemoryPerBlock);
    try std.testing.expectEqual(null, caps.hardware.properties.xccCount);
    try std.testing.expectEqual(null, caps.hardware.properties.l2CacheBytes);

    const measured = restrictRocmHardwareProperties(&.{
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 64 * 1024),
        .init(.int64, "device_memory_bytes_limit", 36 * 1024 * 1024 * 1024),
    }, .{
        .multiprocessorCount = 256,
        .sharedMemoryPerBlockLimit = 160 * 1024,
        .globalMemoryBytes = 288 * 1024 * 1024 * 1024,
        .l2CacheBytes = 32 * 1024 * 1024,
        .asyncEngineCount = 0,
    });
    try std.testing.expectEqual(32, measured.multiprocessorCount);
    try std.testing.expectEqual(64 * 1024, measured.sharedMemoryPerBlockLimit);
    try std.testing.expectEqual(36 * 1024 * 1024 * 1024, measured.globalMemoryBytes);
    try std.testing.expectEqual(32 * 1024 * 1024, measured.l2CacheBytes);
    try std.testing.expectEqual(0, measured.asyncEngineCount);

    const missing = rocmHardwareProperties(&.{
        .init(.string, "core_count", "32"),
        .init(.int64, "core_count", -1),
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", 1 << 40),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
        .init(.int64, "shared_memory_per_block_optin", 0),
        .init(.int64, "device_memory_bytes_limit", -1),
    }, -1);
    try std.testing.expectEqualDeep(Capabilities.Rocm.Hardware.Properties{}, missing);
    for ([_][]const u8{ "", "unknown", "gfx999" }) |target| {
        try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.rocm, "", &.{
            .init(.string, "compute_capability", target),
            .init(.int64, "core_count", 32),
        }, -1));
    }
}

test "device capability discovery handles unavailable queries and unexpected PJRT attributes" {
    // An invalid ordinal exercises driver failure without querying a real device.
    try std.testing.expectEqualDeep(@as(Capabilities, .{ .cuda = .init(.sm103, .{}) }), try queryDeviceCapabilities(.cuda, "", &.{
        .init(.int64, "unrelated", 7),
        .init(.string, "compute_capability", "10.3"),
    }, -1));
    try std.testing.expectEqualDeep(@as(Capabilities, .{ .rocm = .init(.gfx950, .{}) }), try queryDeviceCapabilities(.rocm, "", &.{
        .init(.string, "compute_capability", "gfx950:sramecc+:xnack-"),
    }, -1));
    const reported = try queryDeviceCapabilities(.cuda, "", &.{
        .init(.string, "compute_capability", "9.0"),
        .init(.int64, "core_count", 14),
        .init(.int64, "shared_memory_per_block_optin", 99 * 1024),
    }, -1);
    try std.testing.expectEqual(Capabilities.Cuda.Compute.sm90, reported.cuda.compute);
    try std.testing.expectEqual(14, reported.cuda.hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(99 * 1024, reported.cuda.hardware.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqual(null, reported.cuda.hardware.properties.l2CacheBytes);
    try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.cuda, "", &.{}, -1));
    try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.cuda, "", &.{.init(.int64, "compute_capability", 100)}, -1));
    try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.cuda, "", &.{.init(.string, "compute_capability", "99.0")}, -1));
    inline for (.{ Target.cpu, Target.tpu, Target.neuron, Target.metal, Target.furiosa }) |target| {
        try std.testing.expectEqual(target, std.meta.activeTag(try queryDeviceCapabilities(target, "", &.{}, -1)));
    }
}

test "platform capabilities require homogeneous compute capabilities" {
    const first: Device = .{
        .platform = undefined,
        .pjrt_device = undefined,
        .pjrt_desc = undefined,
        .capabilities = .{ .cuda = .init(.sm90, .{ .multiprocessorCount = 132 }) },
        .addressable_memories = &.{},
        .memory_by_kind = .initFill(null),
    };
    var second = first;
    second.capabilities.cuda = .init(.sm90, .{ .multiprocessorCount = 60, .sharedMemoryPerBlockOptinLimit = 99 * 1024 });
    const common = try mergeDevicesCapabilities(&.{ first, second });
    try std.testing.expectEqual(Capabilities.Cuda.Compute.sm90, common.cuda.compute);
    try std.testing.expectEqual(60, common.cuda.hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(99 * 1024, common.cuda.hardware.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectError(error.MissingDevices, mergeDevicesCapabilities(&.{}));

    second.capabilities.cuda = .init(.sm90, .{});
    const partial = try mergeDevicesCapabilities(&.{ first, second });
    try std.testing.expectEqual(null, partial.cuda.hardware.properties.multiprocessorCount);
    const defaults: Capabilities.Cuda = .init(.sm90, .{});
    try std.testing.expectEqualDeep(defaults.hardware.limits, partial.cuda.hardware.limits);
    var sm100 = first;
    sm100.capabilities.cuda = .init(.sm100, .{});
    var sm103 = first;
    sm103.capabilities.cuda = .init(.sm103, .{});
    try std.testing.expectError(error.HeterogeneousDevices, mergeDevicesCapabilities(&.{ sm100, sm103, sm100 }));
}

test "oneAPI capabilities use the visible PJRT resources" {
    const attributes: []const pjrt.NamedValue = comptime &.{
        .init(.string, "compute_capability", "PVC"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 64 * 1024),
        .init(.int64, "device_memory_bytes_limit", 16 * 1024 * 1024 * 1024),
    };
    const reported = try queryDeviceCapabilities(.oneapi, "", attributes, -1);
    const caps = reported.oneapi;
    try std.testing.expectEqual(32, caps.hardware.properties.coreCount);
    try std.testing.expectEqual(16 * 1024 * 1024 * 1024, caps.hardware.properties.globalMemoryBytes);
    try std.testing.expectEqual(64 * 1024, caps.hardware.limits.sharedMemoryPerWorkgroup);
    try std.testing.expectEqual(128 * 1024, caps.hardware.limits.sharedMemoryPerCore);
    // Invalid values do not become device facts or erase an earlier report.
    const invalid: []const pjrt.NamedValue = comptime &.{
        .init(.string, "core_count", "32"),
        .init(.int64, "core_count", -1),
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", 1 << 40),
        .init(.int64, "shared_memory_per_block_optin", -1),
        .init(.int64, "shared_memory_per_block_optin", 0),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
        .init(.int64, "device_memory_bytes_limit", -1),
        .init(.int64, "device_memory_bytes_limit", 0),
    };
    try std.testing.expectEqualDeep(Capabilities.OneApi.Hardware.Properties{}, oneapiHardwareProperties(invalid));
    try std.testing.expectEqualDeep(caps.hardware.properties, oneapiHardwareProperties(attributes ++ invalid));
    const larger: []const pjrt.NamedValue = comptime &.{
        .init(.int64, "core_count", 64),
        .init(.int64, "shared_memory_per_block_optin", 128 * 1024),
        .init(.int64, "device_memory_bytes_limit", 32 * 1024 * 1024 * 1024),
    };
    try std.testing.expectEqualDeep(caps.hardware.properties, oneapiHardwareProperties(attributes ++ larger));
}

test "oneAPI capability discovery prefers hardware identifiers" {
    try std.testing.expectEqualDeep(@as(Capabilities, .{ .oneapi = .init(.lnl, .{}) }), try queryDeviceCapabilities(.oneapi, "Intel(R) Arc(TM) Graphics", &.{
        .init(.string, "compute_capability", "unknown"),
        .init(.int64, "vendor_id", 0x8086),
        .init(.int64, "pci_device_id", 0x64a0),
    }, -1));
    try std.testing.expectEqualDeep(@as(Capabilities, .{ .oneapi = .init(.ptl, .{}) }), try queryDeviceCapabilities(.oneapi, "Intel Arc B580", &.{
        .init(.int64, "ip_version", 0x07800004),
    }, -1));
    try std.testing.expectEqualDeep(@as(Capabilities, .{ .oneapi = .init(.pvc, .{}) }), try queryDeviceCapabilities(.oneapi, "", &.{
        .init(.string, "compute_capability", "PVC"),
    }, -1));
    try std.testing.expectEqualDeep(@as(Capabilities, .{ .oneapi = .init(.bmg, .{}) }), try queryDeviceCapabilities(.oneapi, "Intel(R) Arc(TM) B580 Graphics", &.{
        .init(.string, "compute_capability", "unknown"),
    }, -1));
    try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.oneapi, "Intel Arc B580", &.{
        .init(.int64, "ip_version", 0x0500c000),
    }, -1));
    try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.oneapi, "Intel Arc B580", &.{
        .init(.int64, "vendor_id", 0x1002),
    }, -1));
    try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.oneapi, "Intel Arc B580", &.{
        .init(.string, "compute_capability", "FUTURE"),
    }, -1));
    try std.testing.expectError(error.UnsupportedArchitecture, queryDeviceCapabilities(.oneapi, "Intel(R) Arc(TM) Graphics", &.{}, -1));
}

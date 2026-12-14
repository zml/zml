const std = @import("std");
const builtin = @import("builtin");

const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const DeviceProperties = Capabilities.DeviceProperties;

/// Use the API returned by load() with a CUDA device and its cached description.
/// PJRT supplies the compute capability and partition limits even without driver data.
pub fn queryCapabilities(
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) error{UnsupportedArchitecture}!Capabilities {
    const attributes = description.attributes(api);

    const architecture = for (attributes) |attr| {
        if (!std.mem.eql(u8, attr.name(), "compute_capability")) continue;
        switch (attr.value()) {
            .string => |value| break Capabilities.Architecture.parse(value) orelse return error.UnsupportedArchitecture,
            else => return error.UnsupportedArchitecture,
        }
    } else return error.UnsupportedArchitecture;

    const reported: DeviceProperties = queryDeviceProperties(api, device) catch .{};
    return .init(architecture, restrictToPjrt(attributes, reported));
}

fn restrictToPjrt(attributes: []const pjrt.NamedValue, reported: DeviceProperties) DeviceProperties {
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

/// Querying a device neither creates a context nor changes the current device.
fn queryDeviceProperties(api: *const pjrt.Api, pjrt_device: *const pjrt.Device) !DeviceProperties {
    if (comptime !platforms_options.cuda_enabled or builtin.os.tag != .linux) return error.Unavailable;

    // Both PJRT and the CUDA driver number devices relative to CUDA_VISIBLE_DEVICES.
    const ordinal = pjrt_device.localHardwareId(api);
    if (ordinal < 0) return error.InvalidDevice;

    // The correct libcuda.so.1 was loaded by `fn load()` that returns the pjrt.Api.
    var driver = try std.DynLib.open("libcuda.so.1");
    defer driver.close();
    const cuInit = driver.lookup(@TypeOf(&c.cuInit), "cuInit") orelse return error.Unavailable;
    const cuDeviceGet = driver.lookup(@TypeOf(&c.cuDeviceGet), "cuDeviceGet") orelse return error.Unavailable;
    const cuDeviceGetAttribute = driver.lookup(@TypeOf(&c.cuDeviceGetAttribute), "cuDeviceGetAttribute") orelse return error.Unavailable;
    const cuDeviceTotalMem_v2 = driver.lookup(@TypeOf(&c.cuDeviceTotalMem_v2), "cuDeviceTotalMem_v2") orelse return error.Unavailable;

    if (cuInit(0) != c.CUDA_SUCCESS) return error.Unavailable;
    var device: c.CUdevice = undefined;
    if (cuDeviceGet(&device, ordinal) != c.CUDA_SUCCESS) return error.InvalidDevice;
    const attrs: DeviceQuery = .{ .device = device, .getAttribute = cuDeviceGetAttribute };
    var memoryBytes: usize = 0;
    const hasMemory = cuDeviceTotalMem_v2(&memoryBytes, device) == c.CUDA_SUCCESS;
    return .{
        .multiprocessorCount = attrs.uint(c.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT),
        .sharedMemoryPerBlockOptinLimit = attrs.uint(c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN),
        .reservedSharedMemoryPerBlock = attrs.uint(c.CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK),
        .l2CacheBytes = attrs.uint(c.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE),
        .persistingL2CacheBytes = attrs.uint(c.CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE),
        .accessPolicyWindowBytes = attrs.uint(c.CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE),
        .globalMemoryBytes = if (hasMemory) memoryBytes else null,
        .memoryBusWidthBits = attrs.uint(c.CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH),
        .typicalClockRateKHz = attrs.uint(c.CU_DEVICE_ATTRIBUTE_CLOCK_RATE),
        .peakMemoryClockRateKHz = attrs.uint(c.CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE),
        .asyncEngineCount = attrs.uint(c.CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT),
        .concurrentKernels = attrs.boolean(c.CU_DEVICE_ATTRIBUTE_CONCURRENT_KERNELS),
        .cooperativeLaunch = attrs.boolean(c.CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH),
        .clusterLaunch = attrs.boolean(c.CU_DEVICE_ATTRIBUTE_CLUSTER_LAUNCH),
        .integrated = attrs.boolean(c.CU_DEVICE_ATTRIBUTE_INTEGRATED),
        .eccEnabled = attrs.boolean(c.CU_DEVICE_ATTRIBUTE_ECC_ENABLED),
    };
}

const DeviceQuery = struct {
    device: c.CUdevice,
    getAttribute: @TypeOf(&c.cuDeviceGetAttribute),

    fn uint(self: DeviceQuery, attribute: c.CUdevice_attribute) ?u32 {
        var value: c_int = 0;
        // Older drivers may not know newer attributes. Preserve that distinction
        // from a successful query returning zero (e.g. no persisting L2 in MIG).
        if (self.getAttribute(&value, attribute, self.device) != c.CUDA_SUCCESS) return null;
        return std.math.cast(u32, value);
    }

    fn boolean(self: DeviceQuery, attribute: c.CUdevice_attribute) ?bool {
        return (self.uint(attribute) orelse return null) != 0;
    }
};

test "CUDA hardware properties preserve missing values and PJRT resource partitions" {
    const reported = restrictToPjrt(&.{
        .init(.int64, "core_count", 14),
        .init(.int64, "shared_memory_per_block_optin", 227 * 1024),
        .init(.int64, "device_memory_bytes_limit", 10 * 1024 * 1024 * 1024),
    }, .{});
    try std.testing.expectEqual(14, reported.multiprocessorCount);
    try std.testing.expectEqual(227 * 1024, reported.sharedMemoryPerBlockOptinLimit);
    try std.testing.expectEqual(10 * 1024 * 1024 * 1024, reported.globalMemoryBytes);
    try std.testing.expectEqual(null, reported.l2CacheBytes);
    try std.testing.expectEqual(null, reported.clusterLaunch);

    const measured = restrictToPjrt(&.{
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

    const larger = restrictToPjrt(&.{
        .init(.int64, "core_count", 132),
        .init(.int64, "shared_memory_per_block_optin", 227 * 1024),
        .init(.int64, "device_memory_bytes_limit", 80 * 1024 * 1024 * 1024),
    }, measured);
    try std.testing.expectEqualDeep(measured, larger);

    const missing = restrictToPjrt(&.{
        .init(.string, "core_count", "132"),
        .init(.int64, "core_count", -1),
        .init(.int64, "core_count", 0),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
        .init(.int64, "device_memory_bytes_limit", -1),
    }, .{});
    try std.testing.expectEqualDeep(DeviceProperties{}, missing);
}

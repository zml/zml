const std = @import("std");
const builtin = @import("builtin");

const bazel = @import("bazel");
const bazel_builtin = @import("bazel_builtin");
const stdx = @import("stdx");
const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const DeviceProperties = Capabilities.DeviceProperties;
const log = std.log.scoped(.@"zml/platforms/rocm");

pub fn queryCapabilities(
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) error{UnsupportedArchitecture}!Capabilities {
    const attributes = description.attributes(api);
    const architecture = try architectureFromAttributes(attributes);
    const ordinal = device.localHardwareId(api);
    const reported = queryDeviceProperties(ordinal) catch |err| blk: {
        log.warn("HIP device {d} capability query failed: {s}; using PJRT properties", .{ ordinal, @errorName(err) });
        break :blk DeviceProperties{};
    };
    return .init(architecture, restrictToPjrt(attributes, reported));
}

fn architectureFromAttributes(attributes: []const pjrt.NamedValue) error{UnsupportedArchitecture}!Capabilities.Architecture {
    for (attributes) |attr| {
        if (!std.mem.eql(u8, attr.name(), "compute_capability")) continue;
        switch (attr.value()) {
            .string => |value| return Capabilities.Architecture.parse(value) orelse error.UnsupportedArchitecture,
            else => return error.UnsupportedArchitecture,
        }
    }
    return error.UnsupportedArchitecture;
}

fn restrictToPjrt(attributes: []const pjrt.NamedValue, reported: DeviceProperties) DeviceProperties {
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

/// Open the same bundled HIP runtime as PJRT without changing the current device.
fn queryDeviceProperties(ordinal: i32) !DeviceProperties {
    if (comptime !platforms_options.rocm_enabled or builtin.os.tag != .linux) return error.Unavailable;
    if (ordinal < 0) return error.InvalidDevice;

    const r = try bazel.runfiles(bazel_builtin.current_repository);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox_path = try r.rlocation("libzml_rocm/sandbox", &path_buf) orelse return error.FileNotFound;
    var lib_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const lib_path = try stdx.Io.Dir.path.bufJoinZ(&lib_path_buf, &.{ sandbox_path, "lib", "libamdhip64.so.7" });
    var driver = try std.DynLib.open(lib_path);
    defer driver.close();

    const hipInit = driver.lookup(@TypeOf(&c.hipInit), "hipInit") orelse return error.MissingHipSymbol;
    const hipDeviceGet = driver.lookup(@TypeOf(&c.hipDeviceGet), "hipDeviceGet") orelse return error.MissingHipSymbol;
    const hipDeviceGetAttribute = driver.lookup(@TypeOf(&c.hipDeviceGetAttribute), "hipDeviceGetAttribute") orelse return error.MissingHipSymbol;
    const hipDeviceTotalMem = driver.lookup(@TypeOf(&c.hipDeviceTotalMem), "hipDeviceTotalMem") orelse return error.MissingHipSymbol;

    if (hipInit(0) != c.hipSuccess) return error.HipInitializationFailed;
    var device: c.hipDevice_t = undefined;
    if (hipDeviceGet(&device, ordinal) != c.hipSuccess) return error.InvalidDevice;
    const query: DeviceQuery = .{ .device = device, .getAttribute = hipDeviceGetAttribute };
    var memoryBytes: usize = 0;
    const hasMemory = hipDeviceTotalMem(&memoryBytes, device) == c.hipSuccess;
    return query.properties(if (hasMemory) memoryBytes else null);
}

const DeviceQuery = struct {
    device: c.hipDevice_t,
    getAttribute: @TypeOf(&c.hipDeviceGetAttribute),

    fn properties(self: DeviceQuery, memoryBytes: ?usize) DeviceProperties {
        // CLR reports its async queue limit as AsyncEngineCount and initializes
        // EccEnabled to false independently of the hardware's ECC configuration.
        return .{
            .multiprocessorCount = self.uint(c.hipDeviceAttributeMultiprocessorCount),
            .maxThreadsPerBlockLimit = self.uint(c.hipDeviceAttributeMaxThreadsPerBlock),
            .sharedMemoryPerBlockLimit = self.uint(c.hipDeviceAttributeMaxSharedMemoryPerBlock),
            .l2CacheBytes = if (self.uint(c.hipDeviceAttributeL2CacheSize)) |bytes| @as(u64, bytes) else null,
            .globalMemoryBytes = memoryBytes,
            .memoryBusWidthBits = self.uint(c.hipDeviceAttributeMemoryBusWidth),
            .clockRateKHz = self.uint(c.hipDeviceAttributeClockRate),
            .memoryClockRateKHz = self.uint(c.hipDeviceAttributeMemoryClockRate),
            .concurrentKernels = self.boolean(c.hipDeviceAttributeConcurrentKernels),
            .cooperativeLaunch = self.boolean(c.hipDeviceAttributeCooperativeLaunch),
            .integrated = self.boolean(c.hipDeviceAttributeIntegrated),
            .xccCount = self.uint(c.hipDeviceAttributeNumberOfXccs),
        };
    }

    fn uint(self: DeviceQuery, attribute: c.hipDeviceAttribute_t) ?u32 {
        var value: c_int = 0;
        // Unsupported attributes remain unknown; a successful zero is a fact.
        if (self.getAttribute(&value, attribute, self.device) != c.hipSuccess) return null;
        return std.math.cast(u32, value);
    }

    fn boolean(self: DeviceQuery, attribute: c.hipDeviceAttribute_t) ?bool {
        return (self.uint(attribute) orelse return null) != 0;
    }
};

test "ROCm device discovery retains partition capacities and rejects invalid properties" {
    const partition: []const pjrt.NamedValue = &.{
        .init(.string, "compute_capability", "gfx950:sramecc+:xnack-"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 64 * 1024),
        .init(.int64, "device_memory_bytes_limit", 36 * 1024 * 1024 * 1024),
    };
    const caps: Capabilities = .init(try architectureFromAttributes(partition), restrictToPjrt(partition, .{}));
    try std.testing.expectEqual(Capabilities.Architecture.gfx950, caps.architecture);
    try std.testing.expectEqual(32, caps.properties.multiprocessorCount);
    try std.testing.expectEqual(36 * 1024 * 1024 * 1024, caps.properties.globalMemoryBytes);
    try std.testing.expectEqual(64 * 1024, caps.limits.sharedMemoryPerBlock);
    try std.testing.expectEqual(null, caps.properties.xccCount);
    try std.testing.expectEqual(null, caps.properties.l2CacheBytes);

    const measured = restrictToPjrt(partition, .{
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

    const missing = restrictToPjrt(&.{
        .init(.string, "core_count", "32"),
        .init(.int64, "core_count", -1),
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", 1 << 40),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
        .init(.int64, "shared_memory_per_block_optin", 0),
        .init(.int64, "device_memory_bytes_limit", -1),
    }, .{});
    try std.testing.expectEqualDeep(DeviceProperties{}, missing);
    for ([_][]const u8{ "", "unknown", "gfx999" }) |target| {
        try std.testing.expectError(error.UnsupportedArchitecture, architectureFromAttributes(&.{
            .init(.string, "compute_capability", target),
            .init(.int64, "core_count", 32),
        }));
    }
}

test "ROCm discovery leaves HIP placeholders unknown and preserves measured limits" {
    if (comptime !platforms_options.rocm_enabled or builtin.os.tag != .linux) return error.SkipZigTest;
    const Fake = struct {
        fn getAttribute(value: [*c]c_int, attribute: c.hipDeviceAttribute_t, device: c.hipDevice_t) callconv(.c) c.hipError_t {
            std.debug.assert(device == 3);
            value.* = switch (attribute) {
                c.hipDeviceAttributeMultiprocessorCount => 4,
                c.hipDeviceAttributeMaxThreadsPerBlock => 512,
                c.hipDeviceAttributeMaxSharedMemoryPerBlock => 32 * 1024,
                c.hipDeviceAttributeAsyncEngineCount => 8,
                c.hipDeviceAttributeL2CacheSize, c.hipDeviceAttributeEccEnabled, c.hipDeviceAttributeIntegrated => 0,
                c.hipDeviceAttributeMemoryClockRate => -1,
                else => return c.hipErrorInvalidValue,
            };
            return c.hipSuccess;
        }
    };
    const query: DeviceQuery = .{ .device = 3, .getAttribute = Fake.getAttribute };
    const properties = restrictToPjrt(&.{
        .init(.int64, "core_count", 304),
        .init(.int64, "shared_memory_per_block_optin", 64 * 1024),
    }, query.properties(null));
    try std.testing.expectEqual(4, properties.multiprocessorCount);
    try std.testing.expectEqual(0, properties.l2CacheBytes);
    try std.testing.expectEqual(false, properties.integrated);
    try std.testing.expectEqual(null, properties.globalMemoryBytes);
    try std.testing.expectEqual(null, properties.memoryClockRateKHz);
    try std.testing.expectEqual(null, properties.cooperativeLaunch);
    try std.testing.expectEqual(null, properties.asyncEngineCount);
    try std.testing.expectEqual(null, properties.eccEnabled);
    const caps: Capabilities = .init(.gfx942, properties);
    try std.testing.expectEqual(512, caps.limits.maxThreadsPerBlock);
    try std.testing.expectEqual(32 * 1024, caps.limits.sharedMemoryPerBlock);
    try std.testing.expectEqual(64 * 1024, caps.limits.sharedMemoryPerLdsDomain);
}

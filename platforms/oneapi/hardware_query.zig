const std = @import("std");

const pjrt = @import("pjrt");

const Capabilities = @import("Capabilities.zig");
const Architecture = Capabilities.Architecture;
const DeviceProperties = Capabilities.DeviceProperties;

pub fn queryCapabilities(api: *const pjrt.Api, description: *const pjrt.DeviceDescription) error{UnsupportedArchitecture}!Capabilities {
    return fromAttributes(description.kind(api), description.attributes(api));
}

fn fromAttributes(device_kind: []const u8, attributes: []const pjrt.NamedValue) error{UnsupportedArchitecture}!Capabilities {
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
            vendor_id = try hardwareIdAttribute(attr);
        } else if (std.mem.eql(u8, attr.name(), "pci_device_id")) {
            device_id = try hardwareIdAttribute(attr);
        } else if (std.mem.eql(u8, attr.name(), "ip_version")) {
            ip_version = try hardwareIdAttribute(attr);
        }
    }
    if (vendor_id) |vendor| if (vendor != 0x8086) return error.UnsupportedArchitecture;
    const architecture = arch: {
        // A reported but unrecognized numeric identifier must not fall back to branding.
        if (ip_version) |ip| break :arch Architecture.fromIpVersion(ip) orelse return error.UnsupportedArchitecture;
        if (device_id) |id| break :arch Architecture.fromDeviceId(id) orelse return error.UnsupportedArchitecture;
        if (capability_text) |value| {
            if (Architecture.parse(value)) |cc| break :arch cc;
            if (!std.ascii.eqlIgnoreCase(value, "unknown") and value.len != 0) return error.UnsupportedArchitecture;
        }
        break :arch Architecture.parseDeviceKind(device_kind) orelse return error.UnsupportedArchitecture;
    };
    return .init(architecture, deviceProperties(attributes));
}

fn hardwareIdAttribute(attr: pjrt.NamedValue) error{UnsupportedArchitecture}!u32 {
    return switch (attr.value()) {
        .int64 => |value| std.math.cast(u32, value) orelse error.UnsupportedArchitecture,
        else => error.UnsupportedArchitecture,
    };
}

fn deviceProperties(attributes: []const pjrt.NamedValue) DeviceProperties {
    var properties: DeviceProperties = .{};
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

test "oneAPI capabilities use the visible PJRT resources" {
    const attributes: []const pjrt.NamedValue = comptime &.{
        .init(.string, "compute_capability", "PVC"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 64 * 1024),
        .init(.int64, "device_memory_bytes_limit", 16 * 1024 * 1024 * 1024),
    };
    const caps = try fromAttributes("", attributes);
    try std.testing.expectEqual(32, caps.properties.coreCount);
    try std.testing.expectEqual(16 * 1024 * 1024 * 1024, caps.properties.globalMemoryBytes);
    try std.testing.expectEqual(64 * 1024, caps.limits.sharedMemoryPerWorkgroup);
    try std.testing.expectEqual(128 * 1024, caps.limits.sharedMemoryPerCore);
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
    try std.testing.expectEqualDeep(DeviceProperties{}, deviceProperties(invalid));
    try std.testing.expectEqualDeep(caps.properties, deviceProperties(attributes ++ invalid));
    const larger: []const pjrt.NamedValue = comptime &.{
        .init(.int64, "core_count", 64),
        .init(.int64, "shared_memory_per_block_optin", 128 * 1024),
        .init(.int64, "device_memory_bytes_limit", 32 * 1024 * 1024 * 1024),
    };
    try std.testing.expectEqualDeep(caps.properties, deviceProperties(attributes ++ larger));
}

test "oneAPI capability discovery prefers hardware identifiers" {
    try std.testing.expectEqualDeep(Capabilities.init(.lnl, .{}), try fromAttributes("Intel(R) Arc(TM) Graphics", &.{
        .init(.string, "compute_capability", "unknown"),
        .init(.int64, "vendor_id", 0x8086),
        .init(.int64, "pci_device_id", 0x64a0),
    }));
    try std.testing.expectEqualDeep(Capabilities.init(.ptl, .{}), try fromAttributes("Intel Arc B580", &.{
        .init(.int64, "ip_version", 0x07800004),
    }));
    try std.testing.expectEqualDeep(Capabilities.init(.pvc, .{}), try fromAttributes("", &.{
        .init(.string, "compute_capability", "PVC"),
    }));
    try std.testing.expectEqualDeep(Capabilities.init(.bmg, .{}), try fromAttributes("Intel(R) Arc(TM) B580 Graphics", &.{
        .init(.string, "compute_capability", "unknown"),
    }));
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel Arc B580", &.{
        .init(.int64, "ip_version", 0x0500c000),
    }));
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel Arc B580", &.{
        .init(.int64, "vendor_id", 0x1002),
    }));
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel Arc B580", &.{
        .init(.string, "compute_capability", "FUTURE"),
    }));
    for ([_]pjrt.NamedValue{
        .init(.int64, "vendor_id", -1),
        .init(.int64, "ip_version", 1 << 40),
        .init(.string, "pci_device_id", "invalid"),
    }) |invalid| {
        try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel Arc B580", &.{invalid}));
    }
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes("Intel(R) Arc(TM) Graphics", &.{}));
}

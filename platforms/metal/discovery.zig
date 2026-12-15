const std = @import("std");

const pjrt = @import("pjrt");

const Capabilities = @import("Capabilities.zig");
const Arch = Capabilities.Arch;

const QueryError = error{ UnsupportedArchitecture, InvalidDeviceProperties };

pub fn queryCapabilities(
    api: *const pjrt.Api,
    _: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) QueryError!Capabilities {
    return fromAttributes(description.attributes(api));
}

// MetalExecutor supplies positive launch limits even when native discovery
// fails (one core and 32 KiB). The client forwards these values per device.
// PJRT 40c95c53933d, xla/stream_executor/metal/metal_executor.cc:544-585
// xla/pjrt/metal/metal_pjrt_client.cc:70-102,143-179,357-383
fn fromAttributes(attributes: []const pjrt.NamedValue) QueryError!Capabilities {
    const Name = enum { compute_capability, core_count, shared_memory_per_block_optin, has_nax };
    var arch: ?Arch = null;
    var cores: ?u32 = null;
    var shared: ?u32 = null;
    var has_nax: ?bool = null;
    for (attributes) |attr| {
        switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
            .compute_capability => {
                // Wrong-typed compute_capability is malformed PJRT metadata, not an
                // unknown GPU architecture (matches oneAPI discovery.zig).
                const name = switch (attr.value()) {
                    .string => |value| value,
                    else => return error.InvalidDeviceProperties,
                };
                const parsed = parseArch(name) orelse return error.UnsupportedArchitecture;
                // Reject contradictory duplicate compute_capability attributes instead
                // of silently letting the last value win (matches oneAPI).
                if (arch) |existing| {
                    if (!existing.eql(parsed)) return error.InvalidDeviceProperties;
                } else {
                    arch = parsed;
                }
            },
            .core_count => cores = minimumPositive(u32, cores, attr),
            .shared_memory_per_block_optin => shared = minimumPositive(u32, shared, attr),
            .has_nax => {
                // Intersect duplicate has_nax attributes conservatively (failing closed
                // on false or non-int64 values) rather than letting a later `1` override `0`.
                const enabled = switch (attr.value()) {
                    .int64 => |flag| flag == 1,
                    else => false,
                };
                has_nax = (has_nax orelse true) and enabled;
            },
        }
    }
    const architecture = arch orelse return error.UnsupportedArchitecture;
    // ValidateLaunch rounds each dynamic request up to 16 bytes. Expose the
    // largest request it will accept (xla/stream_executor/metal/metal_runtime.cc).
    const usable = std.mem.alignBackward(u32, shared orelse return error.InvalidDeviceProperties, architecture.threadgroupMemoryAllocationBytes());
    if (usable == 0) return error.InvalidDeviceProperties;
    return .{
        .arch = architecture,
        .limits = .{
            .gpuCoreCount = cores orelse return error.InvalidDeviceProperties,
            .maxThreadgroupMemoryBytes = usable,
            .hasNax = has_nax orelse false,
        },
    };
}

fn parseArch(name: []const u8) ?Arch {
    if (std.ascii.eqlIgnoreCase(name, "unknown")) return null;
    return Arch.fromName(name);
}

fn minimumPositive(comptime T: type, current: ?T, attr: pjrt.NamedValue) ?T {
    const value = attr.value();
    if (value != .int64 or value.int64 <= 0) return current;
    const count = std.math.cast(T, value.int64) orelse return current;
    return @min(current orelse count, count);
}

test "Metal resolves PJRT launch limits" {
    const caps = try fromAttributes(&.{
        .init(.string, "compute_capability", "applegpu_g16s"),
        .init(.int64, "core_count", 40),
        .init(.int64, "shared_memory_per_block_optin", 32768),
        .init(.int64, "has_nax", 0),
        .init(.int64, "device_memory_bytes_limit", 55662788608),
        .init(.int64, "partition_index", 0),
    });
    try std.testing.expectEqualStrings("applegpu_g16s", caps.arch.slice());
    try std.testing.expectEqual(40, caps.limits.gpuCoreCount);
    try std.testing.expectEqual(32768, caps.limits.maxThreadgroupMemoryBytes);
    try std.testing.expect(!caps.limits.hasNax);
}

test "Metal validates required launch limits and fails closed on unknown or conflicting NAX" {
    const arch: pjrt.NamedValue = .init(.string, "compute_capability", "applegpu_g17s");
    const count: pjrt.NamedValue = .init(.int64, "core_count", 1);
    const shared: pjrt.NamedValue = .init(.int64, "shared_memory_per_block_optin", 32768);
    const caps = try fromAttributes(&.{ arch, count, shared });
    try std.testing.expectEqual(1, caps.limits.gpuCoreCount);
    try std.testing.expect(!caps.limits.hasNax);
    try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes(&.{ count, shared }));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{ .init(.int64, "compute_capability", 16), count, shared }));
    for ([_][]const u8{ "", "unknown", "UNKNOWN" }) |name| {
        try std.testing.expectError(error.UnsupportedArchitecture, fromAttributes(&.{ .init(.string, "compute_capability", name), count, shared }));
    }
    // Contradictory duplicate compute_capability is rejected; case-insensitive duplicates pass.
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{
        arch,
        .init(.string, "compute_capability", "applegpu_g16s"),
        count,
        shared,
    }));
    const dup_same = try fromAttributes(&.{ arch, .init(.string, "compute_capability", "APPLEGPU_G17S"), count, shared });
    try std.testing.expect(dup_same.arch.eql(caps.arch));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{ arch, shared }));
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{ arch, count }));
    for ([_]i64{ -1, 0, 1 << 40 }) |value| {
        try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{ arch, .init(.int64, "core_count", value), shared }));
        try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{ arch, count, .init(.int64, "shared_memory_per_block_optin", value) }));
    }
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{ arch, .init(.string, "core_count", "32"), shared }));
    for ([_]pjrt.NamedValue{ .init(.int64, "has_nax", 2), .init(.string, "has_nax", "true") }) |flag| {
        try std.testing.expectEqualDeep(caps, try fromAttributes(&.{ arch, count, shared, flag }));
    }
    // Duplicate has_nax intersects conservatively regardless of attribute order.
    const nax_01 = try fromAttributes(&.{ arch, count, shared, .init(.int64, "has_nax", 0), .init(.int64, "has_nax", 1) });
    const nax_10 = try fromAttributes(&.{ arch, count, shared, .init(.int64, "has_nax", 1), .init(.int64, "has_nax", 0) });
    try std.testing.expect(!nax_01.limits.hasNax);
    try std.testing.expect(!nax_10.limits.hasNax);
}

test "Metal exposes the largest aligned request within the reported limits" {
    const arch: pjrt.NamedValue = .init(.string, "compute_capability", "applegpu_g16s");
    const count: pjrt.NamedValue = .init(.int64, "core_count", 32);
    const caps = try fromAttributes(&.{
        arch,                                                  count,
        .init(.int64, "core_count", 40),                       .init(.int64, "shared_memory_per_block_optin", 32767),
        .init(.int64, "shared_memory_per_block_optin", 32768), .init(.int64, "device_memory_bytes_limit", 0),
    });
    try std.testing.expectEqual(32, caps.limits.gpuCoreCount);
    try std.testing.expectEqual(32752, caps.limits.maxThreadgroupMemoryBytes);
    try std.testing.expectError(error.InvalidDeviceProperties, fromAttributes(&.{ arch, count, .init(.int64, "shared_memory_per_block_optin", 15) }));
}

test "Metal compares resolved capabilities case-insensitively" {
    const attrs = [_]pjrt.NamedValue{
        .init(.string, "compute_capability", "applegpu_g17s"),
        .init(.int64, "core_count", 32),
        .init(.int64, "shared_memory_per_block_optin", 32768),
        .init(.int64, "has_nax", 1),
    };
    const full = try fromAttributes(&attrs);
    try std.testing.expect(full.limits.hasNax);
    try std.testing.expect(full.eql(full));

    var upper = full;
    upper.arch = Arch.fromName("APPLEGPU_G17S").?;
    try std.testing.expect(full.eql(upper));

    const restricted = try fromAttributes(&.{
        attrs[0],
        .init(.int64, "core_count", 16),
        .init(.int64, "shared_memory_per_block_optin", 16384),
        .init(.int64, "has_nax", 0),
    });
    try std.testing.expect(!full.eql(restricted));

    var other = full;
    other.arch = Arch.fromName("applegpu_g17p").?;
    try std.testing.expect(!full.eql(other));
}

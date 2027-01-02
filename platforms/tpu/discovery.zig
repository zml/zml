const std = @import("std");

const pjrt = @import("pjrt");

const Capabilities = @import("Capabilities.zig");

const QueryError = error{UnsupportedArchitecture};

pub fn queryCapabilities(
    _: std.Io,
    api: *const pjrt.Api,
    _: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) QueryError!Capabilities {
    return fromDevice(description.kind(api));
}

fn fromDevice(kind: []const u8) QueryError!Capabilities {
    const arch = parseArch(kind) orelse return error.UnsupportedArchitecture;
    return .{ .arch = arch };
}

/// Parses a PJRT device kind (accepting current and legacy libtpu spellings)
/// as well as short canonical `Arch` names.
fn parseArch(kind: []const u8) ?Capabilities.Arch {
    return std.StaticStringMap(Capabilities.Arch).initComptime(.{
        .{ "TPU v2", .v2 },
        .{ "v2", .v2 },
        .{ "TPU v3", .v3 },
        .{ "v3", .v3 },
        .{ "TPU v4 lite", .v4i },
        .{ "TPU v4i", .v4i },
        .{ "v4i", .v4i },
        .{ "TPU v4", .v4 },
        .{ "v4", .v4 },
        .{ "TPU v5 lite", .v5e },
        .{ "TPU v5e", .v5e },
        .{ "v5e", .v5e },
        .{ "TPU v5", .v5p },
        .{ "TPU v5p", .v5p },
        .{ "v5p", .v5p },
        .{ "TPU v6 lite", .v6e },
        .{ "TPU v6e", .v6e },
        .{ "v6e", .v6e },
        .{ "TPU7", .v7 },
        .{ "v7", .v7 },
        .{ "TPU7x", .v7x },
        .{ "v7x", .v7x },
        .{ "TPU8i", .v8i },
        .{ "v8i", .v8i },
        .{ "TPU8t", .v8t },
        .{ "v8t", .v8t },
    }).get(kind);
}

test "TPU discovery accepts legacy PJRT names and rejects unknown kinds" {
    const Arch = Capabilities.Arch;
    try std.testing.expectEqual(Arch.v4i, (try fromDevice("TPU v4 lite")).arch);
    try std.testing.expectEqual(Arch.v4i, (try fromDevice("TPU v4i")).arch);
    try std.testing.expectEqual(Arch.v7x, (try fromDevice("v7x")).arch);
    try std.testing.expectEqualDeep(try fromDevice("TPU v5e"), try fromDevice("TPU v5 lite"));
    try std.testing.expectEqualDeep(try fromDevice("TPU v5p"), try fromDevice("TPU v5"));
    try std.testing.expectEqualDeep(try fromDevice("TPU v6e"), try fromDevice("TPU v6 lite"));
    try std.testing.expectEqualDeep(Capabilities{ .arch = .v7x }, try fromDevice("TPU7x"));
    try std.testing.expectEqualDeep(Capabilities{ .arch = .v8t }, try fromDevice("TPU8t"));
    for ([_][]const u8{ "", "TPU", "TPU7xy", "TPU8", "TPU9" }) |kind| {
        try std.testing.expectError(error.UnsupportedArchitecture, fromDevice(kind));
    }
}

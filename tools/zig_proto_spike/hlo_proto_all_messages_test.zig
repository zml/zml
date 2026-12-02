const std = @import("std");
const analyze = @import("analyze");

test "every message of xla_service_hlo_proto compiles" {
    const message_count = comptime analyze.analyzeAllMessages(@import("xla_service_hlo_proto"));
    std.debug.print("xla_service_hlo_proto: {d} messages\n", .{message_count});
    try std.testing.expect(message_count > 0);
}

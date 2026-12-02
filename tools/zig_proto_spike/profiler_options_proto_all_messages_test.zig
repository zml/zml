const std = @import("std");
const analyze = @import("analyze");

test "every message of tsl_profiler_protobuf_profiler_options_proto compiles" {
    const message_count = comptime analyze.analyzeAllMessages(@import("tsl_profiler_protobuf_profiler_options_proto"));
    std.debug.print("tsl_profiler_protobuf_profiler_options_proto: {d} messages\n", .{message_count});
    try std.testing.expect(message_count > 0);
}

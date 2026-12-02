const std = @import("std");

/// Analyzes and emits encode, decode and deinit of every message reachable
/// from the public declarations of `namespace`, so that a type the generator
/// got wrong fails the build even when no test uses it directly.
pub fn analyzeAllMessages(comptime namespace: type) usize {
    @setEvalBranchQuota(1_000_000);
    var message_count: usize = 0;
    inline for (@typeInfo(namespace).@"struct".decl_names) |declaration_name| {
        const value = @field(namespace, declaration_name);
        if (@TypeOf(value) == type and @typeInfo(value) == .@"struct") {
            if (@hasDecl(value, "encode")) {
                std.mem.doNotOptimizeAway(&value.encode);
                std.mem.doNotOptimizeAway(&value.decode);
                std.mem.doNotOptimizeAway(&value.deinit);
                message_count += 1;
            }
            message_count += analyzeAllMessages(value);
        }
    }
    return message_count;
}

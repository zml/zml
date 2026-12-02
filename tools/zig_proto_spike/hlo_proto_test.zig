const std = @import("std");

const hlo = @import("xla_service_hlo_proto");

// Decoding and encoding analyze every message reachable from HloProto,
// including the ones declared in other .proto files.
test "HloProto round-trips through modules of other proto files" {
    const allocator = std.testing.allocator;

    var module: hlo.HloModuleProto = .{ .name = "spike" };
    module.host_program_shape = .{ .result = .{ .element_type = .F32 } };
    const proto: hlo.HloProto = .{ .hlo_module = module };

    var encoded: std.Io.Writer.Allocating = .init(allocator);
    defer encoded.deinit();
    try proto.encode(&encoded.writer, allocator);

    var reader: std.Io.Reader = .fixed(encoded.written());
    var decoded: hlo.HloProto = try .decode(&reader, allocator);
    defer decoded.deinit(allocator);

    try std.testing.expectEqualStrings("spike", decoded.hlo_module.?.name);
    try std.testing.expectEqual(.F32, decoded.hlo_module.?.host_program_shape.?.result.?.element_type);
}

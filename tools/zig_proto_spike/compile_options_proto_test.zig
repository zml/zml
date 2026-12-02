const std = @import("std");

const compile_options = @import("xla_pjrt_proto_compile_options_proto");
const hlo = @import("xla_service_hlo_proto");

// Both modules reach xla/xla_data.proto: with one module per proto file the
// ShapeProto they see must be the same type.
test "shared proto dependencies are one Zig type" {
    const allocator = std.testing.allocator;

    const shape_from_hlo = @FieldType(@typeInfo(@FieldType(hlo.HloModuleProto, "host_program_shape")).optional.child, "result");
    const shape_from_compile_options = @FieldType(compile_options.ExecutableBuildOptionsProto, "result_layout");
    try std.testing.expect(shape_from_hlo == shape_from_compile_options);

    const proto: compile_options.CompileOptionsProto = .{};
    var encoded: std.Io.Writer.Allocating = .init(allocator);
    defer encoded.deinit();
    try proto.encode(&encoded.writer, allocator);

    var reader: std.Io.Reader = .fixed(encoded.written());
    var decoded: compile_options.CompileOptionsProto = try .decode(&reader, allocator);
    defer decoded.deinit(allocator);
}

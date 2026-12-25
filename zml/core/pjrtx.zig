const std = @import("std");

const meta = @import("zml/meta");
const mlir = @import("mlir");
const pjrt = @import("pjrt");
const stablehlo = @import("mlir/dialects/stablehlo");

pub const DataType = @import("dtype.zig").DataType;
const Shape = @import("shape.zig").Shape;
const Tensor = @import("tensor.zig").Tensor;

const log = std.log.scoped(.@"zml/pjrtx");

pub const Client = opaque {
    pub const CompileError = std.mem.Allocator.Error || error{InvalidMlirBytecodeVersion} || pjrt.ApiError;

    pub fn compile(client: *const pjrt.Client, api: *const pjrt.Api, allocator: std.mem.Allocator, io: std.Io, module: *const mlir.Module, compile_options_pb: []const u8) CompileError!*pjrt.LoadedExecutable {
        var version_buf: [64]u8 = undefined;
        const stablehlo_version = blk: {
            if (api.stablehloCurrentVersion()) |requested_version| {
                const requested_str = std.fmt.bufPrint(&version_buf, "{f}", .{requested_version}) catch unreachable;
                break :blk stablehlo.smallerVersion(requested_str, stablehlo.currentVersion());
            }
            break :blk stablehlo.minimumVersion();
        };

        const cloned_op = module.operation().clone();
        var cloned_module = mlir.Module.fromOperation(cloned_op) orelse @panic("Cannot compile the model: the cloned MLIR operation is not a module");
        defer cloned_module.deinit();

        var serialized_buffer: std.Io.Writer.Allocating = try .initCapacity(allocator, 4096);
        defer serialized_buffer.deinit();

        stablehlo.serializePortableArtifact2(cloned_module, stablehlo_version, &serialized_buffer.writer) catch |err| {
            log.err("failed to serialize to portable artifact: {}", .{err});
            return switch (err) {
                std.Io.Writer.Error.WriteFailed => error.OutOfMemory,
                else => |e| e,
            };
        };

        return @ptrCast(try client.compile(api, io, .{
            .bytecode = serialized_buffer.written(),
            .bytecode_format = .mlir,
            .compile_options_pb = compile_options_pb,
        }));
    }
};

pub fn TensorToCustomCallBuffer(T: type) type {
    return meta.MapRestrict(Tensor, CustomCallBuffer).map(T);
}

pub fn ShapeToCustomCallBuffer(T: type) type {
    return meta.MapRestrict(Shape, CustomCallBuffer).map(T);
}

pub const CustomCallBuffer = struct {
    shape: Shape,
    ptr: *anyopaque,

    pub fn format(
        self: @This(),
        writer: *std.Io.Writer,
    ) std.Io.Writer.Error!void {
        try writer.print("{f}@{*}", .{ self.shape, self.ptr });
    }

    pub fn fromPjrt(buffer: *const pjrt.ffi.Buffer) @This() {
        const dt = switch (buffer.dtype) {
            .invalid => @panic("Found an invalid pjrt buffer"),
            .token => @panic("Found an token pjrt buffer"),
            inline else => |tag| @field(DataType, @tagName(tag)),
        };
        return .{
            .ptr = buffer.data,
            .shape = .init(buffer.dims(), dt),
        };
    }

    // XLA:
    //   Align to 64-bytes, to mimic tsl::Allocator::kAllocatorAlignment.
    //
    //   Preferred XLA:CPU alignment for buffers. XLA:CPU itself aligns intermediate
    //   buffers to this boundary (slices inside the preallocated temp buffer).
    // https://github.com/openxla/xla/blob/fa2b7cfd909e8ffd343da1b7c5c341ace5e53aaa/xla/backends/cpu/alignment.h#L4
    pub const ALIGN = 64;

    // Assumes as host-side buffer
    pub fn asHostSlice(self: CustomCallBuffer) []align(ALIGN) u8 {
        const bytes: [*]align(ALIGN) u8 = @ptrCast(@alignCast(self.ptr));
        return bytes[0..self.shape.byteSize()];
    }

    // Assumes as host-side buffer
    pub fn asHostConstSlice(self: CustomCallBuffer) []align(ALIGN) const u8 {
        const bytes: [*]align(ALIGN) const u8 = @ptrCast(@alignCast(self.ptr));
        return bytes[0..self.shape.byteSize()];
    }

    // Assumes as host-side buffer
    pub fn asHostScalar(self: CustomCallBuffer, T: type) T {
        std.debug.assert(self.shape.byteSize() == @sizeOf(T));
        return std.mem.bytesAsValue(T, self.asHostConstSlice()[0..@sizeOf(T)]).*;
    }
};

pub fn bufferTypeFromDtype(dt: DataType) pjrt.BufferType {
    return switch (dt) {
        inline else => |tag| @field(pjrt.BufferType, @tagName(tag)),
    };
}

pub fn dtypeFromBufferType(pjrt_type: pjrt.BufferType) DataType {
    return switch (pjrt_type) {
        .invalid => @panic("Found an invalid pjrt buffer"),
        inline else => |tag| @field(DataType, @tagName(tag)),
    };
}

/// Sign-extends unpacked signed sub-byte integers (`i2`, `i4`) in place after a
/// PJRT `ToHostBuffer` transfer.
///
/// XLA unpacks sub-byte device buffers via `xla::UnpackIntN`, which always
/// zero-fills the high-order bits of each output byte regardless of signedness:
/// - https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/util.h#L896-L904
/// - https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/pjrt/common_pjrt_client.cc#L1626-L1655
///
/// Unsigned sub-byte types (`u2`, `u4`, `f4e2m1`) already match Zig's
/// zero-extended in-memory representation, whereas Zig stores signed sub-byte
/// integers (`i2`, `i4`) sign-extended in their backing byte (and compares all
/// 8 bits in `std.mem.eql`).
///
/// Example for `i4(-3)`:
/// - Logical `i4`:          `1101`
/// - XLA after unpacking:   `00001101` (`0x0D`)
/// - Zig `i4` in memory:    `11111101` (`0xFD`)
pub fn signExtendSubByteInts(dtype: DataType, bytes: []u8) void {
    switch (dtype) {
        inline else => |dt| if (comptime dt.isSubByte() and dt.isSignedInt()) {
            const Bits = @Int(.unsigned, dt.bitSizeOf());
            const Signed = dt.toZigType();
            for (bytes) |*b| {
                const bits: Bits = @truncate(b.*);
                b.* = @bitCast(@as(i8, @as(Signed, @bitCast(bits))));
            }
        },
    }
}

test signExtendSubByteInts {
    // All 16 zero-extended i4 values from XLA UnpackIntN -> Zig sign-extended i4.
    var i4_bytes: [16]u8 = undefined;
    for (&i4_bytes, 0..) |*b, i| b.* = @intCast(i);
    signExtendSubByteInts(.i4, &i4_bytes);
    const expected_i4 = [_]i4{ 0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1 };
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected_i4), &i4_bytes);
    try std.testing.expectEqualSlices(i4, &expected_i4, std.mem.bytesAsSlice(i4, &i4_bytes));

    // All 4 zero-extended i2 values -> Zig sign-extended i2.
    var i2_bytes = [_]u8{ 0x00, 0x01, 0x02, 0x03 };
    signExtendSubByteInts(.i2, &i2_bytes);
    const expected_i2 = [_]i2{ 0, 1, -2, -1 };
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected_i2), &i2_bytes);
    try std.testing.expectEqualSlices(i2, &expected_i2, std.mem.bytesAsSlice(i2, &i2_bytes));

    // Unsigned sub-byte and >= 8-bit dtypes are untouched.
    for ([_]DataType{ .u4, .u2, .f4e2m1, .i8 }) |dt| {
        var bytes = [_]u8{ 0x00, 0x03, 0x08, 0x0F };
        signExtendSubByteInts(dt, &bytes);
        try std.testing.expectEqualSlices(u8, &.{ 0x00, 0x03, 0x08, 0x0F }, &bytes);
    }
}

test bufferTypeFromDtype {
    inline for (@typeInfo(DataType).@"enum".field_values) |field_value| {
        const dt: DataType = @fromBackingInt(@intCast(field_value));
        try std.testing.expectEqual(dt, dtypeFromBufferType(bufferTypeFromDtype(dt)));
    }

    inline for (@typeInfo(pjrt.BufferType).@"enum".field_values) |field_value| {
        const dt: pjrt.BufferType = @fromBackingInt(@intCast(field_value));
        if (dt == .invalid) continue;
        try std.testing.expectEqual(dt, bufferTypeFromDtype(dtypeFromBufferType(dt)));
    }
}

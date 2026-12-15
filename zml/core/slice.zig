const std = @import("std");
const builtin = @import("builtin");

const constants = @import("zml/constants");
const stdx = @import("stdx");

const DataType = @import("dtype.zig").DataType;
const floats = @import("floats.zig");
const Shape = @import("shape.zig").Shape;

pub fn isBytes(comptime T: type) bool {
    const type_info = @typeInfo(T);
    if (type_info != .pointer) return false;
    if (type_info.pointer.child == u8) return true;
    const child_type_info = @typeInfo(type_info.pointer.child);
    if (child_type_info != .array) return false;
    if (child_type_info.array.child != u8) return false;
    return true;
}

pub const Slice = struct {
    bytes: []const u8,
    mutable: bool,
    shape: Shape,
    offset_bytes: usize = 0,
    byte_strides: stdx.BoundedArray(i64, constants.MAX_RANK),

    pub fn init(shape: Shape, bytes: anytype) Slice {
        stdx.debug.assertComptime(isBytes(@TypeOf(bytes)), "Expected \"bytes\" to be a []u8 or []const u8, got {s}", .{@typeName(@TypeOf(bytes))});
        stdx.debug.assert(bytes.len == shape.hostByteSize(), "Expected \"bytes\" to have the same length as shape.hostByteSize() ({}), got {}", .{ shape.hostByteSize(), bytes.len });
        const type_info = @typeInfo(@TypeOf(bytes));
        return .{
            .bytes = bytes,
            .mutable = !type_info.pointer.attrs.@"const",
            .shape = shape,
            .offset_bytes = 0,
            .byte_strides = shape.computeByteStrides(),
        };
    }

    pub fn initConst(shape: Shape, bytes: []const u8) Slice {
        stdx.debug.assert(bytes.len == shape.hostByteSize(), "Expected \"bytes\" to have the same length as shape.hostByteSize() ({}), got {}", .{ shape.hostByteSize(), bytes.len });
        return .{
            .bytes = bytes,
            .mutable = false,
            .shape = shape,
            .offset_bytes = 0,
            .byte_strides = shape.computeByteStrides(),
        };
    }

    pub fn alloc(allocator: std.mem.Allocator, shape_: Shape) !Slice {
        const size = shape_.hostByteSize();
        const bytes: []u8 = switch (shape_.dtype().alignOf()) {
            1 => try allocator.alignedAlloc(u8, .@"1", size),
            2 => try allocator.alignedAlloc(u8, .@"2", size),
            4 => try allocator.alignedAlloc(u8, .@"4", size),
            8 => try allocator.alignedAlloc(u8, .@"8", size),
            16 => try allocator.alignedAlloc(u8, .@"16", size),
            32 => try allocator.alignedAlloc(u8, .@"32", size),
            64 => try allocator.alignedAlloc(u8, .@"64", size),
            else => |v| stdx.debug.panic("Unsupported alignment: {}", .{v}),
        };

        return .{
            .bytes = bytes,
            .mutable = true,
            .shape = shape_,
            .offset_bytes = 0,
            .byte_strides = shape_.computeByteStrides(),
        };
    }

    pub fn free(slice: Slice, allocator: std.mem.Allocator) void {
        const d = slice.bytes;
        // TODO: It would be better to store the aligment, this can be error prone in the presence of type casting
        switch (slice.shape.dtype().alignOf()) {
            1 => allocator.free(@as([]align(1) const u8, @alignCast(d))),
            2 => allocator.free(@as([]align(2) const u8, @alignCast(d))),
            4 => allocator.free(@as([]align(4) const u8, @alignCast(d))),
            8 => allocator.free(@as([]align(8) const u8, @alignCast(d))),
            16 => allocator.free(@as([]align(16) const u8, @alignCast(d))),
            32 => allocator.free(@as([]align(32) const u8, @alignCast(d))),
            64 => allocator.free(@as([]align(64) const u8, @alignCast(d))),
            else => |v| stdx.debug.panic("Unsupported alignment: {}", .{v}),
        }
    }

    pub fn dtype(slice: Slice) DataType {
        return slice.shape.dtype();
    }

    pub fn isContiguous(slice: Slice) bool {
        const expected = slice.shape.computeByteStrides();
        return std.mem.eql(i64, expected.constSlice(), slice.byte_strides.constSlice());
    }

    /// Returns the actual element-wise strides for this specific slice.
    /// This respects transpositions and non-contiguous views.
    pub fn elementStrides(self: Slice) stdx.BoundedArray(i64, constants.MAX_RANK) {
        const element_size: i64 = self.dtype().sizeOf();
        var res = self.byte_strides;
        for (res.slice()) |*stride| {
            stride.* = @divExact(stride.*, element_size);
        }
        return res;
    }

    pub fn subSlice(slice: Slice, axis: anytype, start: i64, size: i64) Slice {
        const axis_index = slice.shape.axis(axis);
        const dim = slice.shape.dim(axis_index);

        stdx.debug.assert(start >= 0 and size >= 0 and start + size <= dim, "subSlice out of bounds: axis {d} start {d} size {d} dim {d}", .{ axis_index, start, size, dim });

        const stride_bytes = slice.byte_strides.get(axis_index);
        const new_offset = @as(i64, @intCast(slice.offset_bytes)) + start * stride_bytes;
        stdx.debug.assert(new_offset >= 0, "subSlice produced negative offset: {d}", .{new_offset});

        var res = slice;
        res.offset_bytes = @intCast(new_offset);
        res.shape = slice.shape.set(axis, size);
        return res;
    }

    pub fn squeeze(slice: Slice, axis_: anytype) Slice {
        const axis = slice.shape.axis(axis_);
        var res = slice;
        res.shape = slice.shape.drop(axis);
        _ = res.byte_strides.orderedRemove(@intCast(axis));
        return res;
    }

    pub fn data(slice: Slice) []u8 {
        std.debug.assert(slice.mutable);
        return @constCast(slice.constData());
    }

    pub fn constData(slice: Slice) []const u8 {
        if (builtin.mode == .debug) std.debug.assert(slice.isContiguous());
        return slice.bytes[slice.offset_bytes..][0..slice.shape.hostByteSize()];
    }

    fn readValue(slice: Slice, comptime T: type, offset_bytes: usize) T {
        return @as(*const T, @ptrCast(@alignCast(slice.bytes[offset_bytes..].ptr))).*;
    }

    pub fn items(slice: Slice, comptime T: type) []T {
        return @ptrCast(@alignCast(slice.data()));
    }

    pub fn constItems(slice: Slice, comptime T: type) []const T {
        return @ptrCast(@alignCast(slice.constData()));
    }

    /// Borrows contiguous runs of logical values.
    pub fn contiguousItemsIterator(slice: *const Slice, comptime T: type) ContiguousItemsIterator(T) {
        std.debug.assert(slice.dtype() == DataType.fromZigType(T));
        return .init(slice);
    }

    fn ContiguousItemsIterator(comptime T: type) type {
        return struct {
            slice: *const Slice,
            contiguous_axis_start: u4,
            contiguous_item_count: usize,
            outer_index: usize,
            outer_count: usize,
            outer_coords: [constants.MAX_RANK]usize,
            next_offset_bytes: usize,

            const Iterator = @This();

            fn init(slice: *const Slice) Iterator {
                const rank = slice.shape.rank();
                const total_count = slice.shape.count();
                var contiguous_axis_start: u4 = rank;
                var contiguous_item_count: usize = 1;
                var expected_stride: i64 = @sizeOf(T);

                var axis = rank;
                while (axis > 0) {
                    axis -= 1;
                    const dim = slice.shape.dim(axis);
                    const stride = slice.byte_strides.get(axis);
                    if (dim != 1 and stride != expected_stride) break;
                    contiguous_axis_start = axis;
                    contiguous_item_count *= @intCast(dim);
                    expected_stride *= dim;
                }

                if (total_count == 0) {
                    contiguous_item_count = 0;
                }

                return .{
                    .slice = slice,
                    .contiguous_axis_start = contiguous_axis_start,
                    .contiguous_item_count = contiguous_item_count,
                    .outer_index = 0,
                    .outer_count = if (contiguous_item_count == 0) 0 else total_count / contiguous_item_count,
                    .outer_coords = @splat(0),
                    .next_offset_bytes = slice.offset_bytes,
                };
            }

            pub fn next(self: *Iterator) ?[]const T {
                if (self.outer_index >= self.outer_count) return null;

                const start = self.next_offset_bytes;
                self.outer_index += 1;
                if (self.outer_index < self.outer_count) {
                    self.advanceOuterCoords();
                }

                const byte_len = self.contiguous_item_count * @sizeOf(T);
                return @ptrCast(@alignCast(self.slice.bytes[start..][0..byte_len]));
            }

            fn advanceOuterCoords(self: *Iterator) void {
                var axis = self.contiguous_axis_start;
                var offset: i64 = @intCast(self.next_offset_bytes);
                while (axis > 0) {
                    axis -= 1;
                    self.outer_coords[axis] += 1;
                    offset += self.slice.byte_strides.get(axis);
                    const dim: usize = @intCast(self.slice.shape.dim(axis));
                    if (self.outer_coords[axis] < dim) {
                        self.next_offset_bytes = @intCast(offset);
                        return;
                    }
                    self.outer_coords[axis] = 0;
                    offset -= @as(i64, @intCast(dim)) * self.slice.byte_strides.get(axis);
                }
            }
        };
    }

    pub fn format(
        slice: @This(),
        writer: *std.Io.Writer,
    ) std.Io.Writer.Error!void {
        return writer.print("Slice({f})@0x{x} [mut={}, offset_bytes={d}, byte_strides={any}]", .{ slice.shape, @intFromPtr(slice.bytes.ptr), slice.mutable, slice.offset_bytes, slice.byte_strides.constSlice() });
    }

    pub fn formatNumber(slice: Slice, writer: *std.Io.Writer, n: std.fmt.Number) std.Io.Writer.Error!void {
        return slice.prettyPrintIndented(writer, 4, 0, n);
    }

    pub fn prettyPrint(slice: Slice, writer: *std.Io.Writer, options: std.fmt.Number) !void {
        return slice.prettyPrintIndented(writer, 4, 0, options);
    }

    fn prettyPrintIndented(slice: Slice, writer: *std.Io.Writer, num_rows: u8, indent_level: u8, options: std.fmt.Number) !void {
        if (slice.shape.rank() == 0) {
            return slice.formatValue(writer, slice.offset_bytes, options);
        }

        if (slice.shape.rank() == 1) {
            try writer.splatByteAll(' ', indent_level);
            const n: usize = @intCast(slice.shape.dim(0));
            const num_cols = options.width orelse 12;
            var value_options = options;
            value_options.width = null;
            try writer.writeByte('{');
            for (0..n) |i| {
                if (n > num_cols and i >= num_cols / 2 and i < n - num_cols / 2) {
                    if (i == num_cols / 2) try writer.writeAll(" ..., ");
                    continue;
                }
                const offset: usize = @intCast(@as(i64, @intCast(slice.offset_bytes)) + @as(i64, @intCast(i)) * slice.byte_strides.get(0));
                try slice.formatValue(writer, offset, value_options);
                if (i < n - 1) try writer.writeByte(',');
            }
            try writer.writeByte('}');
            return;
        }
        // TODO: consider removing the \n if dim is 1 for this axis.
        try writer.splatByteAll(' ', indent_level);
        _ = try writer.write("{\n");

        const n: u64 = @intCast(slice.shape.dim(0));
        if (n >= num_rows) {
            // Write first rows
            for (0..@min(num_rows, n)) |d| {
                const sub_slice = slice.subSlice(0, @intCast(d), 1).squeeze(0);
                try sub_slice.prettyPrintIndented(writer, num_rows, indent_level + 2, options);
                try writer.writeAll(",\n");
            }

            // Skip middle rows
            if (n > 2 * num_rows) {
                try writer.splatByteAll(' ', indent_level + 2);
                _ = try writer.write("...\n");
            }
            // Write last rows
            for (@max(n - num_rows, num_rows)..n) |d| {
                const sub_slice = slice.subSlice(0, @intCast(d), 1).squeeze(0);
                try sub_slice.prettyPrintIndented(writer, num_rows, indent_level + 2, options);
                try writer.writeAll(",\n");
            }
        } else {
            for (0..n) |d| {
                const sub_slice = slice.subSlice(0, @intCast(d), 1).squeeze(0);
                try sub_slice.prettyPrintIndented(writer, num_rows, indent_level + 2, options);
                try writer.writeAll(",\n");
            }
        }

        try writer.splatByteAll(' ', indent_level);
        _ = try writer.write("}");
    }

    fn formatValue(slice: Slice, writer: *std.Io.Writer, offset_bytes: usize, options: std.fmt.Number) std.Io.Writer.Error!void {
        switch (slice.dtype()) {
            inline else => |dt| {
                const value = slice.readValue(dt.toZigType(), offset_bytes);
                return switch (comptime dt.class()) {
                    .float => stdx.fmt.formatFloat(value, options, writer),
                    .integer => stdx.fmt.formatInt(value, options, writer),
                    .bool => stdx.fmt.formatBool(value, options, writer),
                    .complex => stdx.fmt.formatComplex(value, options, writer),
                };
            },
        }
    }

    pub fn copy(destination: Slice, source: []const u8) void {
        const total_bytes = destination.shape.hostByteSize();
        stdx.debug.assert(source.len >= total_bytes, "Source buffer size ({}) smaller than destination shape ({})", .{ source.len, total_bytes });
        destination.copySlice(.initConst(destination.shape, source[0..total_bytes]));
    }

    /// Expands packed bytes stored in `slice.data()[0..slice.shape.byteSize()]`
    /// in place into unpacked host elements (`slice.data()[0..slice.shape.hostByteSize()]`).
    /// No-op for byte addressable dtypes.
    pub fn unpackInPlace(slice: Slice) void {
        const count = slice.shape.count();
        if (count == 0) return;

        switch (slice.dtype()) {
            inline else => |dt| if (comptime dt.isSubByte()) {
                const bit_size = comptime dt.bitSizeOf();
                const elems_per_byte = comptime @divExact(8, bit_size);
                const Bits = @Int(.unsigned, bit_size);

                const raw = slice.data();
                const items_ = slice.items(dt.toZigType());

                // Walk descending: `i / elems_per_byte <= i` for all `i`, so unread
                // packed source bytes are never overwritten before being decoded.
                var i = count;
                while (i > 0) {
                    i -= 1;
                    const byte = raw[i / elems_per_byte];
                    const shift: u3 = @intCast((i % elems_per_byte) * bit_size);
                    items_[i] = @bitCast(@as(Bits, @truncate(byte >> shift)));
                }
            },
        }
    }

    fn copySlice(destination: Slice, source: Slice) void {
        std.debug.assert(destination.mutable);

        if (destination.shape.count() == 0) return;

        if (destination.isContiguous() and source.isContiguous()) {
            @memcpy(destination.data(), source.constData());
            return;
        }

        const outer_len: usize = @intCast(destination.shape.dim(0));
        for (0..outer_len) |i| {
            destination.subSlice(0, @intCast(i), 1).squeeze(0).copySlice(source.subSlice(0, @intCast(i), 1).squeeze(0));
        }
    }
};

test "slice expectClose compares dense and strided slices" {
    const testing = @import("testing.zig");

    const dense_data: [2][2]f32 = .{
        .{ 1, 2 },
        .{ 5, 6 },
    };
    const strided_data: [2][4]f32 = .{
        .{ 1, 2, 99, 98 },
        .{ 5, 6, 97, 96 },
    };

    const dense = Slice.init(.init(.{ 2, 2 }, .f32), std.mem.asBytes(&dense_data));
    const storage = Slice.init(.init(.{ 2, 4 }, .f32), std.mem.asBytes(&strided_data));
    const strided = storage.subSlice(1, 0, 2);

    try std.testing.expect(!strided.isContiguous());
    try testing.expectClose(std.testing.io, dense, strided, .exact_match);
    try testing.expectClose(std.testing.io, strided, dense, .exact_match);
}

test "slice expectClose applies close fraction across strided slices" {
    const testing = @import("testing.zig");

    const dense_data: [2][2]f32 = .{
        .{ 1, 2 },
        .{ 5, 6 },
    };
    const strided_data: [2][4]f32 = .{
        .{ 1, 3, 99, 98 },
        .{ 5, 6, 97, 96 },
    };

    const dense = Slice.init(.init(.{ 2, 2 }, .f32), std.mem.asBytes(&dense_data));
    const storage = Slice.init(.init(.{ 2, 4 }, .f32), std.mem.asBytes(&strided_data));
    const strided = storage.subSlice(1, 0, 2);
    const opts: testing.CompareOpts = .{
        .absolute_tolerance = 0,
        .relative_tolerance = 0,
        .minimum_close_fraction = 0.75,
    };

    try std.testing.expect(!strided.isContiguous());
    try testing.expectClose(std.testing.io, dense, strided, opts);
    try testing.expectClose(std.testing.io, strided, dense, opts);
}

test "slice pretty print rank 3" {
    const data: [4][4][4]i32 = .{
        .{
            .{ 0, 1, 2, 3 },
            .{ 4, 5, 6, 7 },
            .{ 8, 9, 10, 11 },
            .{ 12, 13, 14, 15 },
        },
        .{
            .{ 16, 17, 18, 19 },
            .{ 20, 21, 22, 23 },
            .{ 24, 25, 26, 27 },
            .{ 28, 29, 30, 31 },
        },
        .{
            .{ 32, 33, 34, 35 },
            .{ 36, 37, 38, 39 },
            .{ 40, 41, 42, 43 },
            .{ 44, 45, 46, 47 },
        },
        .{
            .{ 48, 49, 50, 51 },
            .{ 52, 53, 54, 55 },
            .{ 56, 57, 58, 59 },
            .{ 60, 61, 62, 63 },
        },
    };
    const slice = Slice.init(.init(.{ 4, 4, 4 }, .i32), std.mem.asBytes(&data));
    const expected =
        \\{
        \\  {
        \\    {0,1,2,3},
        \\    {4,5,6,7},
        \\    {8,9,10,11},
        \\    {12,13,14,15},
        \\  },
        \\  {
        \\    {16,17,18,19},
        \\    {20,21,22,23},
        \\    {24,25,26,27},
        \\    {28,29,30,31},
        \\  },
        \\  {
        \\    {32,33,34,35},
        \\    {36,37,38,39},
        \\    {40,41,42,43},
        \\    {44,45,46,47},
        \\  },
        \\  {
        \\    {48,49,50,51},
        \\    {52,53,54,55},
        \\    {56,57,58,59},
        \\    {60,61,62,63},
        \\  },
        \\}
    ;

    try std.testing.expectFmt(expected, "{d}", .{slice});
}

test "slice pretty print rank 2" {
    const data: [4]i32 = .{ 0, 1, 2, 3 };
    const slice = Slice.init(.init(.{ 1, 4 }, .i32), std.mem.asBytes(&data));
    const expected =
        \\{
        \\  {0,1,2,3},
        \\}
    ;
    try std.testing.expectFmt(expected, "{d}", .{slice});
}

test "slice pretty print rank 1" {
    const data: [4]i32 = .{ 0, 1, 2, 3 };
    const slice = Slice.init(.init(.{4}, .i32), std.mem.asBytes(&data));
    const expected = "{0,1,2,3}";
    try std.testing.expectFmt(expected, "{d}", .{slice});
}

test "slice pretty print rank 0" {
    const data: [1]i32 = .{0};
    const slice = Slice.init(.init(.{}, .i32), std.mem.asBytes(&data));
    const expected = "0";
    try std.testing.expectFmt(expected, "{d}", .{slice});
}

test "slice pretty print bool" {
    const data: [2]bool = .{ true, false };
    const slice = Slice.init(.init(.{2}, .bool), std.mem.asBytes(&data));
    const expected = "{1,0}";
    try std.testing.expectEqualSlices(bool, &data, slice.constItems(bool));
    try std.testing.expectFmt(expected, "{d}", .{slice});
}

test "slice pretty print ellipsis" {
    const data: [9][1]i32 = .{ .{0}, .{1}, .{2}, .{3}, .{4}, .{5}, .{6}, .{7}, .{8} };
    const slice = Slice.init(.init(.{ 9, 1 }, .i32), std.mem.asBytes(&data));
    const expected =
        \\{
        \\  {0},
        \\  {1},
        \\  {2},
        \\  {3},
        \\  ...
        \\  {5},
        \\  {6},
        \\  {7},
        \\  {8},
        \\}
    ;
    try std.testing.expectFmt(expected, "{d}", .{slice});
}

test "slice pretty print f4" {
    const x_f4 = [_]floats.Float4E2M1{
        .fromF32(0), .fromF32(0.5), .fromF32(1), .fromF32(1.5),
        .fromF32(2), .fromF32(3),   .fromF32(4), .fromF32(6),
    };
    const slice = Slice.initConst(.init(.{8}, .f4e2m1), std.mem.sliceAsBytes(&x_f4));
    try std.testing.expectFmt("{0,0.5,1,1.5,2,3,4,6}", "{d}", .{slice});

    const cube = Slice.initConst(.init(.{ 2, 1, 4 }, .f4e2m1), std.mem.sliceAsBytes(&x_f4));
    try std.testing.expectFmt(
        \\{
        \\  {
        \\    {0,0.5,1,1.5},
        \\  },
        \\  {
        \\    {2,3,4,6},
        \\  },
        \\}
    , "{d}", .{cube});
}

test "Slice.unpackInPlace expands packed sub-byte storage" {
    // Odd-count 4-bit signed (3 elements = 2 packed bytes).
    var i4_buf: [3]u8 = .{ 0xF1, 0x08, 0xAA }; // nibbles: 1, -1 (0xF), -8 (0x8)
    const i4_slice: Slice = .init(.init(.{3}, .i4), &i4_buf);
    i4_slice.unpackInPlace();
    try std.testing.expectEqualSlices(i4, &.{ 1, -1, -8 }, i4_slice.constItems(i4));

    // Odd-count 2-bit signed (5 elements = 2 packed bytes).
    // Byte 0: 0b10_01_00_11 -> -1 (0b11), 0 (0b00), 1 (0b01), -2 (0b10); Byte 1: 0b00_00_00_01 -> 1.
    var i2_buf: [5]u8 = .{ 0b10_01_00_11, 0b00_00_00_01, 0xAA, 0xAA, 0xAA };
    const i2_slice: Slice = .init(.init(.{5}, .i2), &i2_buf);
    i2_slice.unpackInPlace();
    try std.testing.expectEqualSlices(i2, &.{ -1, 0, 1, -2, 1 }, i2_slice.constItems(i2));

    // 4-bit float (f4e2m1).
    const lo: u4 = @bitCast(floats.Float4E2M1.fromF32(1.5));
    const hi: u4 = @bitCast(floats.Float4E2M1.fromF32(-2.0));
    var f4_buf: [2]u8 = .{ @as(u8, lo) | (@as(u8, hi) << 4), 0xAA };
    const f4_slice: Slice = .init(.init(.{2}, .f4e2m1), &f4_buf);
    f4_slice.unpackInPlace();
    try std.testing.expectEqual(@as(f32, 1.5), f4_slice.constItems(floats.Float4E2M1)[0].toF32());
    try std.testing.expectEqual(@as(f32, -2.0), f4_slice.constItems(floats.Float4E2M1)[1].toF32());

    // Empty and byte-addressable slices are no-ops.
    var empty_buf: [0]u8 = .{};
    Slice.init(.init(.{0}, .u4), &empty_buf).unpackInPlace();

    var f32_vals = [_]f32{ 1.25, -3.5 };
    const f32_slice: Slice = .init(.init(.{2}, .f32), std.mem.sliceAsBytes(&f32_vals));
    f32_slice.unpackInPlace();
    try std.testing.expectEqualSlices(f32, &.{ 1.25, -3.5 }, &f32_vals);
}

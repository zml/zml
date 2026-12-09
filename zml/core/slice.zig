const std = @import("std");
const builtin = @import("builtin");

const constants = @import("zml/constants");
const stdx = @import("stdx");

const DataType = @import("dtype.zig").DataType;
const floats = @import("floats.zig");
const Shape = @import("shape.zig").Shape;
const HostLayout = @import("shape.zig").HostLayout;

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
    /// Logical tensor dimensions and dtype, including sub-byte element types.
    shape: Shape,
    offset_bits: usize = 0,
    layout: HostLayout,

    pub fn init(shape: Shape, bytes: anytype) Slice {
        stdx.debug.assertComptime(isBytes(@TypeOf(bytes)), "Expected \"bytes\" to be a []u8 or []const u8, got {s}", .{@typeName(@TypeOf(bytes))});
        stdx.debug.assert(bytes.len == shape.byteSize(), "Expected \"bytes\" to have the same length as shape.byteSize() ({}), got {}", .{ shape.byteSize(), bytes.len });
        const type_info = @typeInfo(@TypeOf(bytes));
        return .{
            .bytes = bytes,
            .mutable = !type_info.pointer.attrs.@"const",
            .shape = shape,
            .offset_bits = 0,
            .layout = shape.hostLayout(),
        };
    }

    pub fn initConst(shape: Shape, bytes: []const u8) Slice {
        stdx.debug.assert(bytes.len == shape.byteSize(), "Expected \"bytes\" to have the same length as shape.byteSize() ({}), got {}", .{ shape.byteSize(), bytes.len });
        return .{
            .bytes = bytes,
            .mutable = false,
            .shape = shape,
            .offset_bits = 0,
            .layout = shape.hostLayout(),
        };
    }

    pub fn alloc(allocator: std.mem.Allocator, shape_: Shape) !Slice {
        const size = shape_.byteSize();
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
            .offset_bits = 0,
            .layout = shape_.hostLayout(),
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
        const expected = slice.shape.hostLayout().bit_strides;
        for (expected.slice(), slice.layout.bit_strides.constSlice()) |exp, actual| {
            if (exp != actual) return false;
        }
        return true;
    }

    /// Returns the actual element-wise strides for this specific slice.
    /// This respects transpositions and non-contiguous views.
    pub fn elementStrides(self: Slice) stdx.BoundedArray(i64, constants.MAX_RANK) {
        const element_size: i64 = self.dtype().bitSizeOf();
        var res = self.layout.bit_strides;
        for (res.slice()) |*stride| {
            stride.* = @divExact(stride.*, element_size);
        }
        return res;
    }

    pub fn subSlice(slice: Slice, axis: anytype, start: i64, size: i64) Slice {
        const axis_index = slice.shape.axis(axis);
        const dim = slice.shape.dim(axis_index);

        stdx.debug.assert(start >= 0 and size >= 0 and start + size <= dim, "subSlice out of bounds: axis {d} start {d} size {d} dim {d}", .{ axis_index, start, size, dim });

        const stride_bits = slice.layout.bit_strides.get(axis_index);
        const new_offset = @as(i64, @intCast(slice.offset_bits)) + start * stride_bits;
        stdx.debug.assert(new_offset >= 0, "subSlice produced negative offset: {d}", .{new_offset});

        var res = slice;
        res.offset_bits = @intCast(new_offset);
        res.shape = slice.shape.set(axis, size);
        return res;
    }

    pub fn squeeze(slice: Slice, axis_: anytype) Slice {
        const axis = slice.shape.axis(axis_);
        var res = slice;
        res.shape = slice.shape.drop(axis);
        _ = res.layout.bit_strides.orderedRemove(@intCast(axis));
        return res;
    }

    /// Borrows complete bytes from a contiguous view. Both ends must be byte-aligned.
    pub fn data(slice: Slice) []u8 {
        std.debug.assert(slice.mutable);
        return @constCast(slice.constData());
    }

    /// Borrows complete bytes from a contiguous view. Use logical slicing and
    /// iteration for views starting or ending inside a byte.
    pub fn constData(slice: Slice) []const u8 {
        std.debug.assert(slice.isContiguous());
        const start = HostLayout.bitsToBytes(@intCast(slice.offset_bits)) catch
            stdx.debug.panic("Slice starts inside a byte: {f}", .{slice});
        const len = HostLayout.bitsToBytes(@intCast(slice.shape.count() * slice.dtype().bitSizeOf())) catch
            stdx.debug.panic("Slice ends inside a byte: {f}", .{slice});
        return slice.bytes[@intCast(start)..@intCast(start + len)];
    }

    fn readValue(slice: Slice, comptime T: type, offset_bits: usize) T {
        const bit_size = comptime DataType.fromZigType(T).bitSizeOf();
        if (comptime bit_size < 8) {
            const Bits = @Int(.unsigned, bit_size);
            const shift: u3 = @intCast(offset_bits % 8);
            std.debug.assert(@as(u16, shift) + bit_size <= 8);
            const bits: Bits = @truncate(slice.bytes[offset_bits / 8] >> shift);
            return @bitCast(bits);
        }
        const offset = HostLayout.bitsToBytes(@intCast(offset_bits)) catch unreachable;
        return @as(*const T, @ptrCast(@alignCast(slice.bytes[@intCast(offset)..].ptr))).*;
    }

    pub fn items(slice: Slice, comptime T: type) []T {
        stdx.debug.assertComptime(T == bool or @bitSizeOf(T) >= 8, "zml.Slice stores packed sub-bytes type so you need to pass a packed struct here like stdx.Packed({0}). Got: {0}", .{T});
        return @ptrCast(@alignCast(slice.data()));
    }

    pub fn constItems(slice: Slice, comptime T: type) []const T {
        stdx.debug.assertComptime(T == bool or @bitSizeOf(T) >= 8, "zml.Slice stores packed sub-bytes type so you need to pass a packed struct here like zml.Float4E2M1.Packed. Got: {}", .{T});
        return @ptrCast(@alignCast(slice.constData()));
    }

    /// Borrows contiguous runs of logical values. Sub-byte values are decoded
    /// into a one-item iterator buffer, valid until the next call to next().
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
            next_offset_bits: usize,
            decoded: [1]T = undefined,

            const Iterator = @This();

            fn init(slice: *const Slice) Iterator {
                const rank = slice.shape.rank();
                const total_count = slice.shape.count();
                var contiguous_axis_start: u4 = rank;
                var contiguous_item_count: usize = 1;
                var expected_stride: i64 = DataType.fromZigType(T).bitSizeOf();

                var axis = rank;
                while (axis > 0) {
                    axis -= 1;
                    const dim = slice.shape.dim(axis);
                    const stride = slice.layout.bit_strides.get(axis);
                    if (dim != 1 and stride != expected_stride) break;
                    contiguous_axis_start = axis;
                    contiguous_item_count *= @intCast(dim);
                    expected_stride *= dim;
                }

                if (comptime DataType.fromZigType(T).bitSizeOf() < 8) {
                    contiguous_axis_start = rank;
                    contiguous_item_count = 1;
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
                    .next_offset_bits = slice.offset_bits,
                };
            }

            pub fn next(self: *Iterator) ?[]const T {
                if (self.outer_index >= self.outer_count) return null;

                const start = self.next_offset_bits;
                self.outer_index += 1;
                if (self.outer_index < self.outer_count) {
                    self.advanceOuterCoords();
                }

                if (comptime DataType.fromZigType(T).bitSizeOf() < 8) {
                    self.decoded[0] = self.slice.readValue(T, start);
                    return &self.decoded;
                }
                const byte_start: usize = @intCast(HostLayout.bitsToBytes(@intCast(start)) catch unreachable);
                const byte_len = self.contiguous_item_count * @sizeOf(T);
                return @ptrCast(@alignCast(self.slice.bytes[byte_start..][0..byte_len]));
            }

            fn advanceOuterCoords(self: *Iterator) void {
                var axis = self.contiguous_axis_start;
                var offset: i64 = @intCast(self.next_offset_bits);
                while (axis > 0) {
                    axis -= 1;
                    self.outer_coords[axis] += 1;
                    offset += self.slice.layout.bit_strides.get(axis);
                    const dim: usize = @intCast(self.slice.shape.dim(axis));
                    if (self.outer_coords[axis] < dim) {
                        self.next_offset_bits = @intCast(offset);
                        return;
                    }
                    self.outer_coords[axis] = 0;
                    offset -= @as(i64, @intCast(dim)) * self.slice.layout.bit_strides.get(axis);
                }
            }
        };
    }

    pub fn format(
        slice: @This(),
        writer: *std.Io.Writer,
    ) std.Io.Writer.Error!void {
        return writer.print("Slice({f})@0x{x} [mut={}, offset_bits={d}, bit_strides={any}]", .{ slice.shape, @intFromPtr(slice.bytes.ptr), slice.mutable, slice.offset_bits, slice.layout.bit_strides.constSlice() });
    }

    pub fn formatNumber(slice: Slice, writer: *std.Io.Writer, n: std.fmt.Number) std.Io.Writer.Error!void {
        return slice.prettyPrintIndented(writer, 4, 0, n);
    }

    pub fn prettyPrint(slice: Slice, writer: *std.Io.Writer, options: std.fmt.Number) !void {
        return slice.prettyPrintIndented(writer, 4, 0, options);
    }

    fn prettyPrintIndented(slice: Slice, writer: *std.Io.Writer, num_rows: u8, indent_level: u8, options: std.fmt.Number) !void {
        if (slice.shape.rank() == 0) {
            return slice.formatValue(writer, slice.offset_bits, options);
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
                const offset: usize = @intCast(@as(i64, @intCast(slice.offset_bits)) + @as(i64, @intCast(i)) * slice.layout.bit_strides.get(0));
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

    fn formatValue(slice: Slice, writer: *std.Io.Writer, offset_bits: usize, options: std.fmt.Number) std.Io.Writer.Error!void {
        switch (slice.dtype()) {
            inline else => |dt| {
                const value = slice.readValue(dt.toZigType(), offset_bits);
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
        const total_bytes = destination.shape.byteSize();
        stdx.debug.assert(source.len >= total_bytes, "Source buffer size ({}) smaller than destination shape ({})", .{ source.len, total_bytes });
        destination.copySlice(.initConst(destination.shape, source[0..total_bytes]));
    }

    fn copySlice(destination: Slice, source: Slice) void {
        std.debug.assert(destination.mutable);
        const count = destination.shape.count();
        if (count == 0) return;
        const bit_size = destination.dtype().bitSizeOf();
        const whole_bytes = count * bit_size % 8 == 0;
        if (whole_bytes and destination.offset_bits % 8 == 0 and source.offset_bits % 8 == 0 and destination.isContiguous() and source.isContiguous()) {
            @memcpy(destination.data(), source.constData());
            return;
        }

        if (destination.shape.rank() == 0) {
            // Preserve neighboring values when this scalar occupies only part of a byte.
            std.debug.assert(bit_size < 8);
            const mask: u8 = @as(u8, 0xff) >> @intCast(8 - bit_size);
            const source_shift: u3 = @intCast(source.offset_bits % 8);
            const destination_shift: u3 = @intCast(destination.offset_bits % 8);
            const value = (source.bytes[source.offset_bits / 8] >> source_shift) & mask;
            const byte = &@constCast(destination.bytes)[destination.offset_bits / 8];
            byte.* = (byte.* & ~(mask << destination_shift)) | (value << destination_shift);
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
    const x_f4_packed = [_]floats.Float4E2M1.Packed{ .fromF32(0, 0.5), .fromF32(1, 1.5), .fromF32(2, 3), .fromF32(4, 6) };
    const slice = Slice.initConst(.init(.{8}, .f4e2m1), @ptrCast(&x_f4_packed));

    const expected = "{0,0.5,1,1.5,2,3,4,6}";

    try std.testing.expectFmt(expected, "{d}", .{slice});
}

test "sub-byte slices preserve logical rows and values inside a byte" {
    const data = [_]u8{ 0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe };
    const matrix = Slice.initConst(.init(.{ 2, 8 }, .u4), &data);
    const row = matrix.subSlice(0, 1, 1).squeeze(0);
    try std.testing.expectEqual(.u4, row.dtype());
    try std.testing.expectEqual(32, row.offset_bits);
    try std.testing.expectEqualSlices(u8, data[4..], row.constData());
    try std.testing.expectFmt("{8,9,10,11,12,13,14,15}", "{d}", .{row});
    const columns = matrix.subSlice(1, 1, 3);
    try std.testing.expectEqualSlices(i64, &.{ 8, 1 }, columns.elementStrides().constSlice());
    try std.testing.expectFmt(
        \\{
        \\  {1,2,3},
        \\  {9,10,11},
        \\}
    , "{d}", .{columns});
    const dense = Slice.initConst(.init(.{ 2, 3 }, .u4), &.{ 0x21, 0x93, 0xba });
    try @import("testing.zig").expectClose(std.testing.io, dense, columns, .exact_match);

    const two_bit = Slice.initConst(.init(.{8}, .u2), &.{ 0xe4, 0x1b });
    try std.testing.expectFmt("{1,2,3,3,2}", "{d}", .{two_bit.subSlice(0, 1, 5)});
    const scalar = matrix.subSlice(0, 1, 1).squeeze(0).subSlice(0, 1, 1).squeeze(0);
    try std.testing.expectFmt("9", "{d}", .{scalar});
}

test "sub-byte copies preserve neighboring bits and strided rows" {
    var data = [_]u8{ 0xaa, 0xaa, 0xaa, 0xaa };
    const vector = Slice.init(.init(.{8}, .u4), &data);
    vector.subSlice(0, 1, 4).copy(&.{ 0x21, 0x43 });
    try std.testing.expectEqualSlices(u8, &.{ 0x1a, 0x32, 0xa4, 0xaa }, &data);

    var two_bit = [_]u8{ 0xe4, 0xe4, 0xe4, 0xe4 };
    const matrix = Slice.init(.init(.{ 2, 8 }, .u2), &two_bit);
    matrix.subSlice(1, 1, 3).copy(&.{ 0x1b, 0x09 });
    try std.testing.expectEqualSlices(u8, &.{ 0x6c, 0xe4, 0x90, 0xe4 }, &two_bit);
}

test "sub-byte formatting and iteration decode logical float values" {
    const data = [_]floats.Float4E2M1.Packed{ .fromF32(0, 0.5), .fromF32(1, 1.5), .fromF32(2, 3), .fromF32(4, 6) };
    const matrix = Slice.initConst(.init(.{ 2, 4 }, .f4e2m1), std.mem.asBytes(&data));
    const cube = Slice.initConst(.init(.{ 2, 1, 4 }, .f4e2m1), std.mem.asBytes(&data));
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
    const columns = matrix.subSlice(1, 1, 2);
    var iterator = columns.contiguousItemsIterator(floats.Float4E2M1);
    for ([_]f32{ 0.5, 1, 3, 4 }) |expected| {
        const chunk = iterator.next().?;
        try std.testing.expectEqual(1, chunk.len);
        try std.testing.expectEqual(expected, chunk[0].toF32());
    }
    try std.testing.expect(iterator.next() == null);
}

test "sub-byte layouts handle empty and reversed logical views" {
    const empty = Slice.initConst(.init(.{0}, .u2), &.{});
    var empty_iterator = empty.contiguousItemsIterator(u2);
    try std.testing.expect(empty_iterator.next() == null);
    try std.testing.expectFmt("{}", "{d}", .{empty});
    const data = [_]u8{ 0x10, 0x32 };
    var reversed = Slice.initConst(.init(.{ .rows = 2, .cols = 2 }, .u4), &data);
    reversed.offset_bits = 4;
    reversed.layout.bit_strides.buffer[1] = -4;
    var iterator = reversed.contiguousItemsIterator(u4);
    for ([_]u4{ 1, 0, 3, 2 }) |expected| try std.testing.expectEqual(expected, iterator.next().?[0]);
    try std.testing.expect(iterator.next() == null);
    try std.testing.expectFmt("{3,2}", "{d}", .{reversed.subSlice(.rows, 1, 1).squeeze(0)});
}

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
    elem_strides: stdx.BoundedArray(i64, constants.MAX_RANK),

    pub fn init(shape: Shape, bytes: anytype) Slice {
        stdx.debug.assertComptime(isBytes(@TypeOf(bytes)), "Expected \"bytes\" to be a []u8 or []const u8, got {s}", .{@typeName(@TypeOf(bytes))});
        stdx.debug.assert(bytes.len == shape.byteSize(), "Expected \"bytes\" to have the same length as shape.byteSize() ({}), got {}", .{ shape.byteSize(), bytes.len });
        const type_info = @typeInfo(@TypeOf(bytes));
        return .{
            .bytes = bytes,
            .mutable = !type_info.pointer.attrs.@"const",
            .shape = shape,
            .offset_bytes = 0,
            .elem_strides = shape.computeElementStrides(),
        };
    }

    pub fn initConst(shape: Shape, bytes: []const u8) Slice {
        stdx.debug.assert(bytes.len == shape.byteSize(), "Expected \"bytes\" to have the same length as shape.byteSize() ({}), got {}", .{ shape.byteSize(), bytes.len });
        return .{
            .bytes = bytes,
            .mutable = false,
            .shape = shape,
            .offset_bytes = 0,
            .elem_strides = shape.computeElementStrides(),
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
            .offset_bytes = 0,
            .elem_strides = shape_.computeElementStrides(),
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
        const expected = slice.shape.computeElementStrides();
        for (expected.slice(), slice.elem_strides.slice()) |exp, actual| {
            if (exp != actual) {
                std.log.warn("expected strides {any} for slice {f}", .{ expected.slice(), slice });
                return false;
            }
        }
        return true;
    }

    /// Returns the actual element-wise strides for this specific slice.
    /// This respects transpositions and non-contiguous views.
    pub fn elementStrides(self: Slice) stdx.BoundedArray(i64, constants.MAX_RANK) {
        const element_size = @as(i64, @intCast(self.dtype().sizeOf()));
        var res = self.elem_strides;
        for (res.slice()) |*stride| {
            // We divide the actual byte strides by the size of the data type
            stride.* = @divExact(stride.*, element_size);
        }
        return res;
    }

    pub fn subSlice(slice: Slice, axis: anytype, start: i64, size: i64) Slice {
        const dim = slice.shape.dim(axis);

        stdx.debug.assert(start >= 0 and size >= 0 and start + size <= dim, "subSlice out of bounds: axis {d} start {d} size {d} dim {d}", .{ axis, start, size, dim });

        const stride_elem = slice.elem_strides.get(axis);
        const jump_bytes = @divExact(start * stride_elem * slice.shape._dtype.bitSizeOf(), 8);
        const new_offset = @as(i64, @intCast(slice.offset_bytes)) + jump_bytes;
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
        _ = res.elem_strides.orderedRemove(@intCast(axis));
        return res;
    }

    pub fn data(slice: Slice) []u8 {
        std.debug.assert(slice.mutable);
        if (builtin.mode == .debug) std.debug.assert(slice.isContiguous());
        const end = slice.offset_bytes + slice.shape.byteSize();
        return @constCast(slice.bytes[slice.offset_bytes..end]);
    }

    pub fn constData(slice: Slice) []const u8 {
        if (builtin.mode == .debug) {
            if (!slice.isContiguous()) {
                std.log.err("Can't {f}.constData() because not-contiguous", .{slice});
            }
            std.debug.assert(slice.isContiguous());
        }
        const end = slice.offset_bytes + slice.shape.byteSize();
        return slice.bytes[slice.offset_bytes..end];
    }

    pub fn items(slice: Slice, comptime T: type) []T {
        stdx.debug.assertComptime(T == bool or @bitSizeOf(T) >= 8, "zml.Slice stores packed sub-bytes type so you need to pass a packed struct here like stdx.Packed({0}). Got: {0}", .{T});
        return @ptrCast(@alignCast(slice.data()));
    }

    pub fn constItems(slice: Slice, comptime T: type) []const T {
        stdx.debug.assertComptime(T == bool or @bitSizeOf(T) >= 8, "zml.Slice stores packed sub-bytes type so you need to pass a packed struct here like zml.Float4E2M1.Packed. Got: {}", .{T});
        return @ptrCast(@alignCast(slice.constData()));
    }

    /// Returns contiguous runs in storage type T (e.g. Float4E2M1.Packed).
    /// Each run must start on a storage item boundary. The last item may be partially filled.
    pub fn contiguousItemsIterator(slice: *const Slice, comptime T: type) ContiguousItemsIterator(T) {
        std.debug.assert(switch (slice.dtype()) {
            inline else => |dt| T == dt.toPackedZigType(),
        });
        return .init(slice);
    }

    fn ContiguousItemsIterator(comptime T: type) type {
        return struct {
            slice: *const Slice,
            contiguous_axis_start: u4,
            items_per_run: usize,
            elems_per_item: usize,
            remaining_runs: usize,
            outer_coords: [constants.MAX_RANK]i64,
            next_offset_elems: i64,

            const Iterator = @This();

            fn init(slice: *const Slice) Iterator {
                const rank = slice.shape.rank();
                const total_count = slice.shape.count();
                var contiguous_axis_start: u4 = rank;
                var contiguous_elem_count: i64 = 1;

                var axis = rank;
                while (axis > 0) {
                    axis -= 1;
                    const dim = slice.shape.dim(axis);
                    const stride = slice.elem_strides.get(axis);
                    if (dim != 1 and stride != contiguous_elem_count) break;
                    contiguous_axis_start = axis;
                    contiguous_elem_count *= dim;
                }

                const elems_per_item = @divExact(@sizeOf(T) * 8, slice.dtype().bitSizeOf());
                const run_len: usize = @intCast(contiguous_elem_count);
                return .{
                    .slice = slice,
                    .contiguous_axis_start = contiguous_axis_start,
                    .items_per_run = std.math.divCeil(usize, run_len, elems_per_item) catch unreachable,
                    .elems_per_item = elems_per_item,
                    .remaining_runs = if (total_count == 0) 0 else @divExact(total_count, run_len),
                    .outer_coords = @splat(0),
                    .next_offset_elems = @intCast(@divExact(slice.offset_bytes, @sizeOf(T)) * elems_per_item),
                };
            }

            pub fn next(self: *Iterator) ?[]const T {
                if (self.remaining_runs == 0) return null;

                const start = @divExact(@as(usize, @intCast(self.next_offset_elems)), self.elems_per_item);
                self.remaining_runs -= 1;
                if (self.remaining_runs != 0) self.advanceOuterCoords();

                const storage: []const T = @ptrCast(@alignCast(self.slice.bytes));
                return storage[start..][0..self.items_per_run];
            }

            fn advanceOuterCoords(self: *Iterator) void {
                var axis = self.contiguous_axis_start;
                while (axis > 0) {
                    axis -= 1;

                    self.outer_coords[axis] += 1;
                    const stride = self.slice.elem_strides.get(axis);
                    self.next_offset_elems += stride;

                    const dim = self.slice.shape.dim(axis);
                    if (self.outer_coords[axis] < dim) return;

                    self.outer_coords[axis] = 0;
                    self.next_offset_elems -= dim * stride;
                }
            }

            pub fn stream(self: *Iterator, writer: *std.Io.Writer) std.Io.Writer.Error!void {
                while (self.next()) |contiguous| {
                    try writer.writeAll(@ptrCast(contiguous));
                }
            }
        };
    }

    pub fn format(
        slice: @This(),
        writer: *std.Io.Writer,
    ) std.Io.Writer.Error!void {
        return writer.print("Slice({f})@0x{x} [mut={}, off={d}, strides={any}]", .{ slice.shape, @intFromPtr(slice.bytes.ptr), slice.mutable, slice.offset_bytes, slice.elem_strides.slice() });
    }

    pub fn formatNumber(slice: Slice, writer: *std.Io.Writer, n: std.fmt.Number) std.Io.Writer.Error!void {
        return slice.prettyPrintIndented(writer, 4, 0, n);
    }

    pub fn prettyPrint(slice: Slice, writer: *std.Io.Writer, options: std.fmt.Number) !void {
        return slice.prettyPrintIndented(writer, 4, 0, options);
    }

    fn prettyPrintIndented(slice: Slice, writer: *std.Io.Writer, num_rows: u8, indent_level: u8, options: std.fmt.Number) !void {
        if (slice.shape.rank() == 0) {
            // Special case input tensor is a scalar
            return switch (slice.dtype()) {
                inline else => |dt| {
                    const single_ptr: *const dt.toZigType() = @ptrCast(@alignCast(slice.bytes.ptr));
                    const val = single_ptr.*;
                    return switch (comptime dt.class()) {
                        // Since we have custom floats, we need to explicitly convert to float32 ourselves.
                        .float => stdx.fmt.formatFloat(floats.floatCast(f32, val), options, writer),
                        .integer => stdx.fmt.formatInt(val, options, writer),
                        .bool => stdx.fmt.formatBool(val, options, writer),
                        .complex => stdx.fmt.formatComplex(val, options, writer),
                    };
                },
            };
        }

        if (slice.shape.rank() == 1) {
            // Print a contiguous slice of items from the buffer in one line.
            // The number of items printed is controlled by the user through format syntax.
            try writer.splatByteAll(' ', indent_level);
            switch (slice.dtype()) {
                inline else => |dt| {
                    const T = dt.toPackedZigType();
                    const n = slice.shape.dim(0);
                    const elem_per_bytes: comptime_int = @max(1, 8 / comptime dt.bitSizeOf());
                    const stride = slice.elem_strides.get(0);

                    // Fetch n next elements, accounting for strides and packing
                    const needed_len: usize = @as(usize, if (n == 0) 0 else @intCast(@abs((n - 1) * stride) + 1)) / elem_per_bytes;

                    // The formatter consumes this physical tail using `stride`, so this
                    // rank-1 path can read raw items without requiring contiguity.
                    const raw_values: []const T = @ptrCast(@alignCast(slice.bytes[slice.offset_bytes..]));
                    const values = raw_values[0..needed_len];

                    if (comptime dt.bitSizeOf() < 8) {
                        return try stdx.fmt.formatSliceAny(values, options, stride, writer);
                    }

                    switch (comptime dt.class()) {
                        .float => try stdx.fmt.formatFloatSlice(values, options, stride, writer),
                        .integer => try stdx.fmt.formatIntSlice(values, options, stride, writer),
                        .complex => try stdx.fmt.formatComplexSlice(values, options, stride, writer),
                        .bool => try stdx.fmt.formatBoolSlice(values, options, stride, writer),
                    }
                },
            }
            return;
        }
        // TODO: consider removing the \n if dim is 1 for this axis.
        try writer.splatByteAll(' ', indent_level);
        _ = try writer.write("{\n");

        const n: u64 = @intCast(slice.shape.dim(0));
        const elem_stride: usize = @intCast(slice.shape.computeElementStrides().get(0));
        const byte_stride: usize = @divExact(elem_stride * slice.shape._dtype.bitSizeOf(), 8);
        const bytes = slice.constData();
        if (n >= num_rows) {
            // Write first rows
            for (0..@min(num_rows, n)) |d| {
                const sub_slice: Slice = .initConst(slice.shape.drop(0), bytes[d * byte_stride ..][0..byte_stride]);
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
                const sub_slice: Slice = .initConst(slice.shape.drop(0), bytes[d * byte_stride ..][0..byte_stride]);
                try sub_slice.prettyPrintIndented(writer, num_rows, indent_level + 2, options);
                try writer.writeAll(",\n");
            }
        } else {
            for (0..n) |d| {
                const sub_slice: Slice = .initConst(slice.shape.drop(0), bytes[d * byte_stride ..][0..byte_stride]);
                try sub_slice.prettyPrintIndented(writer, num_rows, indent_level + 2, options);
                try writer.writeAll(",\n");
            }
        }

        try writer.splatByteAll(' ', indent_level);
        _ = try writer.write("}");
    }

    pub fn copy(destination: Slice, source: []const u8) void {
        const total_bytes = destination.shape.byteSize();
        stdx.debug.assert(source.len >= total_bytes, "Source buffer size ({}) smaller than destination shape ({})", .{ source.len, total_bytes });

        if (total_bytes == 0) return;

        if (destination.isContiguous()) {
            @memcpy(destination.data()[0..total_bytes], source[0..total_bytes]);
            return;
        }

        const rank = destination.shape.rank();
        stdx.debug.assert(rank > 0, "Non-contiguous slice with rank 0 is unexpected", .{});

        const outer_len: usize = @intCast(destination.shape.dim(0));
        stdx.debug.assert(outer_len > 0, "Invalid dimension size: {d}", .{outer_len});

        stdx.debug.assert(total_bytes % outer_len == 0, "Non-even split for contiguous source", .{});
        const outer_span_bytes = total_bytes / outer_len;

        for (0..outer_len) |i| {
            const destination_outer = destination.subSlice(0, @intCast(i), 1).squeeze(0);
            const source_outer_start = i * outer_span_bytes;
            const source_outer_end = source_outer_start + outer_span_bytes;
            destination_outer.copy(source[source_outer_start..source_outer_end]);
        }
    }
};

test "contiguousItemsIterator(f32)" {
    const data = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    const storage = Slice.initConst(.init(.{ 2, 2, 4 }, .f32), @ptrCast(&data));

    var dense = storage.contiguousItemsIterator(f32);
    try std.testing.expectEqualSlices(f32, &data, dense.next().?);
    try std.testing.expect(dense.next() == null);

    const view = storage.subSlice(2, 1, 2);
    var rows = view.contiguousItemsIterator(f32);
    for (0..4) |i| {
        try std.testing.expectEqualSlices(f32, data[4 * i + 1 ..][0..2], rows.next().?);
    }
    try std.testing.expect(rows.next() == null);

    const empty = storage.subSlice(2, 0, 0);
    var empty_iter = empty.contiguousItemsIterator(f32);
    try std.testing.expect(empty_iter.next() == null);
}

test "contiguousItemsIterator(f4e2m1)" {
    const f4x2 = floats.Float4E2M1.Packed;
    const data = [_]f4x2{ .fromF32(0, 0.5), .fromF32(1, 1.5), .fromF32(2, 3), .fromF32(4, 6) };
    const storage = Slice.initConst(.init(.{ 2, 4 }, .f4e2m1), @ptrCast(&data));
    const view = storage.subSlice(1, 2, 2);
    var rows = view.contiguousItemsIterator(f4x2);
    try std.testing.expectEqualSlices(f4x2, data[1..2], rows.next().?);
    try std.testing.expectEqualSlices(f4x2, data[3..4], rows.next().?);
    try std.testing.expect(rows.next() == null);

    var dense = storage.contiguousItemsIterator(f4x2);
    try std.testing.expectEqualSlices(f4x2, &data, dense.next().?);
    try std.testing.expect(dense.next() == null);
}

test "contiguousItemsIterator f4e2m1 includes the last partially filled pair" {
    const f4x2 = floats.Float4E2M1.Packed;
    const data = [_]f4x2{ .fromF32(1, 2), .fromF32(3, 0) };
    const storage = Slice.initConst(.init(.{3}, .f4e2m1), @ptrCast(&data));
    var iter = storage.contiguousItemsIterator(f4x2);
    try std.testing.expectEqualSlices(f4x2, &data, iter.next().?);
    try std.testing.expect(iter.next() == null);
}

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

const std = @import("std");
const testing = std.testing;
const builtin = @import("builtin");

const constants = @import("zml/constants");
const stdx = @import("stdx");

const DataType = @import("dtype.zig").DataType;
const Sharding = @import("Sharding.zig");

const log = std.log.scoped(.shape);

test {
    std.testing.refAllDecls(Shape);
}

/// Represent the shape of a tensor.
/// Contains also the sharding information,
/// so it describes exactly how the corresponding tensor/buffer will be layed out
/// across all devices of the current Platform.
///
/// By default all created Shape are replicated, meaning the corresponding tensor / buffer will be copied on each device.
/// `.withPartitioning` allows to specify how it should be split.
pub const Shape = struct {
    _dtype: DataType,
    _dims: DimsArray,
    _tags: TagsArray,
    _sharding: Sharding,

    pub const Tag = [*:0]const u8;
    pub const TagUnknown = "_".ptr;
    const TagLast = "last".ptr;
    const TagReplicated = "replicated".ptr;
    const TagOpen = "open".ptr;

    pub const MAX_RANK: u8 = constants.MAX_RANK;
    pub const DimsArray = stdx.BoundedArray(i64, constants.MAX_RANK);
    pub const TagsArray = stdx.BoundedArray(Tag, constants.MAX_RANK);
    pub const AxesArray = stdx.BoundedArray(u3, constants.MAX_RANK);

    pub fn parseDimensions(v: anytype) struct { DimsArray, TagsArray } {
        const T = @TypeOf(v);

        if (T == Shape) {
            return .{ v._dims, v._tags };
        }

        if (comptime stdx.meta.isSliceOfAny(T, stdx.meta.isInteger)) {
            var dims_: DimsArray = .empty;
            var tags_: TagsArray = .empty;
            for (v) |d| {
                dims_.appendAssumeCapacity(@intCast(d));
                tags_.appendAssumeCapacity(TagUnknown);
            }
            return .{ dims_, tags_ };
        }

        if (comptime stdx.meta.isStruct(T)) {
            var dims_: DimsArray = .empty;
            var tags_: TagsArray = .empty;
            inline for (comptime std.meta.fieldNames(T), comptime std.meta.fieldTypes(T)) |field_name, Field| {
                const fv = @field(v, field_name);
                if (comptime stdx.meta.isInteger(Field)) {
                    dims_.appendAssumeCapacity(@intCast(fv));
                } else if (@TypeOf(fv) == @EnumLiteral() and comptime isAutoDim(fv)) {
                    dims_.appendAssumeCapacity(-1);
                } else {
                    stdx.debug.compileError("Field {s} should be an integer or an auto dimension, got {}", .{ field_name, Field });
                }
                if (comptime stdx.meta.isTuple(T)) {
                    tags_.appendAssumeCapacity(TagUnknown);
                } else {
                    tags_.appendAssumeCapacity(toTag(field_name));
                }
            }

            return .{ dims_, tags_ };
        }

        stdx.debug.compileError("expected a dimension tuple eg '.{{ .a = 10, .b = 20}}' or '.{{ 10, 20 }}', got {}", .{T});
    }

    test parseDimensions {
        const ref = Shape.init(.{ .a = 0, .b = 1 }, .f32);
        const dims_, const tags_ = parseDimensions(.{ .a = 0, .b = 1 });

        try testing.expectEqualSlices(i64, ref.dims(), dims_.constSlice());
        try testing.expectEqualSlices(Tag, ref.tags(), tags_.constSlice());
    }

    pub fn parseAxes(self: Shape, v: anytype) struct { AxesArray, TagsArray } {
        const T = @TypeOf(v);

        if (T == Shape) {
            return self.parseAxes(self.tags());
        }

        var axes_: AxesArray = .empty;
        var tags_: TagsArray = .empty;

        if (comptime stdx.meta.isSliceOfAny(T, isAxisConvertible)) {
            for (v) |d| {
                axes_.appendAssumeCapacity(self.axis(d));
                tags_.appendAssumeCapacity(self.tag(d));
            }
            return .{ axes_, tags_ };
        }

        if (comptime stdx.meta.isTupleOfAny(T, isAxisConvertible)) {
            inline for (comptime std.meta.fieldNames(T)) |field_name| {
                axes_.appendAssumeCapacity(self.axis(@field(v, field_name)));
                tags_.appendAssumeCapacity(self.tag(@field(v, field_name)));
            }
            return .{ axes_, tags_ };
        }

        stdx.debug.compileError("Wrong type, got {}. Expected .{{.a, .b}}", .{T});
    }

    pub fn parseTags(v: anytype) []const Shape.Tag {
        const T = @TypeOf(v);
        if (T == []const Shape.Tag) return v;
        comptime validateTags(T);
        return comptime frozen: {
            var tagz: [v.len]Shape.Tag = undefined;
            for (v, 0..) |field, i| tagz[i] = @tagName(field).ptr;
            // Force the creation of a comptime constant, so that we can return a pointer to it.
            const frozen_tags = tagz;
            break :frozen &frozen_tags;
        };
    }

    fn validateTags(T: type) void {
        const message = "Expected an enum-literal tuple such as .{ .b, .d }, got " ++ @typeName(T);
        switch (@typeInfo(T)) {
            .@"struct" => |info| {
                if (!info.is_tuple) @compileError(message);
                for (info.field_types) |Field| {
                    if (Field != @EnumLiteral()) @compileError(message);
                }
                if (info.field_types.len > Shape.MAX_RANK) @compileError("Too many shape tags (maximum 8)");
            },
            else => @compileError(message),
        }
    }

    /// Create a shape from a struct literal, eg:
    /// Shape.init(.{ .h = 1024, .w = 512, .c = 3 });
    /// Shape.init(.{ 1024, 512, 3 });
    ///
    /// The created shape is replicated.
    pub fn init(dimz: anytype, dt: DataType) Shape {
        const _dims, const _tags = parseDimensions(dimz);
        return .{
            ._dtype = dt,
            ._dims = _dims,
            ._tags = _tags,
            ._sharding = .replicated,
        };
    }

    pub fn scalar(dt: DataType) Shape {
        return .{
            ._dtype = dt,
            ._dims = .empty,
            ._tags = .{ .len = 0, .buffer = @splat(TagUnknown) },
            ._sharding = .replicated,
        };
    }

    /// Creates a Shape with dims set to `.{0, 1, 2, ..., rank-1}`.
    pub fn range(rank_: usize, dt: DataType) Shape {
        stdx.debug.assert(rank_ <= MAX_RANK, "zml.Shape.range expects a maximum rank of {d}, got {}", .{ MAX_RANK, rank_ });
        var res: Shape = .{
            ._dtype = dt,
            ._dims = .empty,
            ._tags = .{ .buffer = @splat(TagUnknown), .len = rank_ },
            ._sharding = .replicated,
        };
        for (0..rank_) |i| {
            res._dims.appendAssumeCapacity(@intCast(i));
        }
        return res;
    }

    pub fn dtype(self: Shape) DataType {
        return self._dtype;
    }

    pub fn rank(self: Shape) u4 {
        self.ensureAttributesAreSync();
        return @intCast(self._dims.len);
    }

    pub fn dim(self: Shape, ax: anytype) i64 {
        self.ensureAttributesAreSync();
        return self._dims.get(self.axis(ax));
    }

    pub fn dims(self: *const Shape) []const i64 {
        self.ensureAttributesAreSync();
        return self._dims.constSlice();
    }

    fn isAxisConvertible(comptime T: type) bool {
        return stdx.meta.isInteger(T) or isTagConvertible(T);
    }

    fn isTagConvertible(comptime T: type) bool {
        return switch (T) {
            @EnumLiteral(), [:0]const u8, Tag => true,
            else => false,
        };
    }

    pub fn toTag(v: anytype) Tag {
        const T = @TypeOf(v);
        return switch (T) {
            @EnumLiteral() => @tagName(v).ptr,
            [:0]const u8 => v.ptr,
            Tag => v,
            else => stdx.debug.compileError("Shape tag should be an @EnumLiteral(), a Shape.Tag or a field name, got {}", .{T}),
        };
    }

    fn ensureAttributesAreSync(self: Shape) void {
        if (builtin.mode == .debug) {
            stdx.debug.assert(self._dims.len == self._tags.len, "Tags, dims and partitioning have diverged! dims={d} tags={d}", .{ self._dims.len, self._tags.len });
        }
    }

    pub fn tag(self: Shape, ax: anytype) Tag {
        self.ensureAttributesAreSync();
        return self._tags.get(self.axis(ax));
    }

    /// Returns a printable name for a given axis.
    /// Either the tag itself, or a digit if it's not tagged.
    pub fn debugTag(self: Shape, ax: usize) []const u8 {
        const t = self.tag(ax);
        if (t != TagUnknown) return std.mem.span(t);

        return "01234567"[ax .. ax + 1];
    }

    pub fn setTag(self: Shape, ax: anytype, tag_: anytype) Shape {
        var res = self;
        res._tags.set(self.axis(ax), toTag(tag_));
        return res;
    }

    pub fn tags(self: *const Shape) []const Tag {
        self.ensureAttributesAreSync();
        return self._tags.constSlice();
    }

    pub fn hasTag(self: Shape, tag_: anytype) ?u3 {
        return axisFromTagMaybe(self.tags(), toTag(tag_));
    }

    pub fn hasTags(self: Shape, tagz: anytype) bool {
        const T = @TypeOf(tagz);

        if (comptime stdx.meta.isSliceOf(T, Tag) or stdx.meta.isSliceOf(T, @EnumLiteral())) {
            for (tagz) |t| {
                if (self.hasTag(t) == null) {
                    return false;
                }
            }
            return true;
        }

        if (comptime stdx.meta.isTupleOf(T, Tag) or stdx.meta.isTupleOf(T, @EnumLiteral())) {
            inline for (tagz) |t| {
                if (self.hasTag(t) == null) {
                    return false;
                }
            }
            return true;
        }

        stdx.debug.compileError("Expected tuple of tags, got {any}", .{T});
    }

    pub fn isFullyTagged(self: Shape) bool {
        for (self._tags.constSlice()) |t| {
            if (t == TagUnknown) return false;
        }
        return true;
    }

    pub fn axis(self: Shape, axis_: anytype) u3 {
        self.ensureAttributesAreSync();

        const T = @TypeOf(axis_);
        // Special handling of unsigned int, to remove runtime computations and favor inlining
        return switch (@typeInfo(T)) {
            .int => |info| if (info.signedness == .signed)
                self.axisFromInt(axis_)
            else
                @intCast(axis_),
            .comptime_int => if (axis_ < 0)
                self.axisFromInt(axis_)
            else
                axis_,
            else => if (comptime isTagConvertible(T))
                self.axisFromTag(toTag(axis_))
            else
                stdx.debug.compileError("Wrong axis type, expected .literal, or an integer, got: {any}", .{T}),
        };
    }

    pub fn axes(self: Shape, axes_: anytype) AxesArray {
        self.ensureAttributesAreSync();

        const T = @TypeOf(axes_);

        if (T == Shape) {
            return self.axes(axes_.tags());
        }

        var res: AxesArray = .empty;

        if (comptime stdx.meta.isSliceOfAny(T, stdx.meta.isInteger) or stdx.meta.isSliceOf(T, Tag)) {
            for (axes_) |ax| {
                res.appendAssumeCapacity(self.axis(ax));
            }
            return res;
        }

        if (comptime stdx.meta.isStruct(T)) {
            inline for (comptime std.meta.fieldNames(T)) |field_name| {
                res.appendAssumeCapacity(self.axis(@field(axes_, field_name)));
            }
            return res;
        }

        stdx.debug.compileError("axes expects an int-tuple or a tuple of enum literal, got {}", .{T});
    }

    pub fn axisFromInt(self: Shape, a: isize) u3 {
        const rk: i8 = self.rank();
        if (a < -rk or a > rk) {
            stdx.debug.panic("Tensor {f} doesn't have dimension: {d}", .{ self, a });
        }
        return if (a < 0)
            @intCast(a + rk)
        else
            @intCast(a);
    }

    pub fn axisFromTagMaybe(tagz: []const Tag, t: Tag) ?u3 {
        if (t == TagUnknown) return null;

        if (axisFromLiteralInt(t)) |ax| return ax;

        if (@inComptime()) {
            // At comptime two duplicated strings may have two different representations
            const t_bytes: []const u8 = std.mem.span(t);
            for (tagz, 0..) |self_tag, ax| {
                if (std.mem.eql(u8, t_bytes, std.mem.span(self_tag))) {
                    return @truncate(ax);
                }
            }
            return null;
        }

        // But at runtime the comptime strings have been deduplicated and ptr match is enough.
        if (std.mem.indexOfScalar(Tag, tagz, t)) |ax| {
            return @truncate(ax);
        }
        return null;
    }

    /// Handle .{ ._0 = x } syntax.
    fn axisFromLiteralInt(t: Tag) ?u3 {
        // match .{ '_', '0-9', null }
        if (t[0] == '_' and t[1] >= '0' and t[1] < '8' and t[2] == 0) {
            return @intCast(t[1] - '0');
        }
        return null;
    }

    fn axisFromTag(self: Shape, d: Tag) u3 {
        stdx.debug.assert(d != TagUnknown, "The unknown tag .{s} can't be used to fetch axis in {f}", .{ d, self });
        return axisFromTagMaybe(self.tags(), d) orelse {
            stdx.debug.panic("Tensor {f} doesn't have dimension with tag: {s}", .{ self, d });
        };
    }

    test axis {
        try testing.expectEqual(1, Shape.init(.{ 5, 2 }, .f32).axis(1));
        try testing.expectEqual(1, Shape.init(.{ 5, 2 }, .f32).axis(-1));
        try testing.expectEqual(1, Shape.init(.{ .a = 5, .b = 2 }, .f32).axis(.b));
    }

    /// The number of element inside a Tensor described by this shape.
    pub fn count(self: Shape) usize {
        var res: i64 = 1;
        for (self.dims()) |d| {
            stdx.debug.assert(d >= 0, "Can't count elements in shape with negative dimension: {f}", .{&self});
            res *= d;
        }
        return @intCast(res);
    }

    /// Total size in bytes needed to represent this shape on host
    pub fn byteSize(self: Shape) usize {
        return std.math.divCeil(usize, self.count() * self.dtype().bitSizeOf(), 8) catch unreachable;
    }

    /// Compares the two shapes described, ignoring tagging.
    pub fn eql(self: Shape, other: Shape) bool {
        return std.mem.eql(i64, self.dims(), other.dims()) and self.dtype() == other.dtype();
    }

    /// Compares the two shapes described, ignoring tagging and dtype.
    pub fn eqlDims(self: Shape, other: Shape) bool {
        return std.mem.eql(i64, self.dims(), other.dims());
    }

    /// Compares the two shapes described including tags.
    pub fn eqlWithTags(self: Shape, other: Shape) bool {
        return self.eql(other) and std.mem.eql(Tag, self.tags(), other.tags()) and self.dtype() == other.dtype();
    }

    /// Compares dimensions, dtype, tags, mesh, and per-axis partition specs.
    pub fn eqlWithTagsAndPartitioning(self: Shape, other: Shape) bool {
        if (!self.eqlWithTags(other) or self._sharding.mesh != other._sharding.mesh) return false;
        if (self.rank() == 0) return self._sharding.isFullyReplicated() == other._sharding.isFullyReplicated();
        for (0..self.rank()) |ax| {
            if (self.partition(ax) != other.partition(ax)) return false;
        }
        return true;
    }

    test eqlWithTagsAndPartitioning {
        const other_mesh: Sharding.Mesh = .initTest(.other, .{ .batch, .feature });
        const shape = Shape.init(.{ .out = 8, .in = 16 }, .f32)
            .withPartitioning(&test_mesh, .{ .out = .feature, .in = .replicated });
        const Spec = Sharding.Partitioning.Logical.Spec;
        // Only the first spec is `shape`'s.
        const specs: []const Spec = &.{ .init(.feature), .init(.batch), .replicated, .open };
        for (specs, 0..) |spec, i| {
            const other = shape.withPartitioning(&test_mesh, .{ .out = spec, .in = .replicated });
            try testing.expect(shape.eqlWithTags(other));
            try testing.expectEqual(i == 0, shape.eqlWithTagsAndPartitioning(other));
        }
        try testing.expect(!shape.eqlWithTagsAndPartitioning(shape.withPartitioning(&other_mesh, .{ .out = .feature, .in = .replicated })));
        try testing.expect(!shape.eqlWithTagsAndPartitioning(shape.withDtype(.bf16)));
        try testing.expect(!shape.eqlWithTagsAndPartitioning(shape.setDim(.out, 9)));
        try testing.expect(!shape.eqlWithTagsAndPartitioning(shape.rename(.{ .out = .features })));
        try testing.expect(!shape.eqlWithTagsAndPartitioning(Shape.init(.{ .out = 8 }, .f32)));
        try testing.expect(!shape.withDefaultPartitioning().eqlWithTagsAndPartitioning(Shape.init(.{ .out = 8, .in = 16 }, .f32)));
        const repl_scalar = Shape.init(.{}, .f32);
        var open_scalar = Shape.init(.{}, .f32);
        open_scalar._sharding = .open;
        try testing.expect(repl_scalar.eqlWithTagsAndPartitioning(repl_scalar));
        try testing.expect(open_scalar.eqlWithTagsAndPartitioning(open_scalar));
        try testing.expect(!repl_scalar.eqlWithTagsAndPartitioning(open_scalar));
        try testing.expect(!open_scalar.eqlWithTagsAndPartitioning(repl_scalar));
    }

    /// Format the shape.
    /// "Shape({.a=10, .b=20}, dtype=.f32)"
    pub fn format(self: Shape, writer: *std.Io.Writer) !void {
        _ = try writer.writeByte('{');

        var need_comma = false;
        for (self.dims(), 0..) |d, i| {
            if (need_comma) try writer.writeByte(',');
            const t = self.tag(i);
            if (t != TagUnknown) {
                try writer.print("{s}={d}", .{ t, d });
            } else {
                try writer.print("{d}", .{d});
            }

            const partitioning = self._sharding.get(i);
            switch (partitioning) {
                .replicated => {},
                .open => try writer.writeAll("/?"),
                // this state is invalid, but don't panic cause we may be called from a panic
                .out_of_bound => try writer.writeAll("/!"),
                else => {
                    const mesh_ax = partitioning.meshAxis().?;
                    try writer.print("/{s}", .{self._sharding.mesh.?.logical.axes.get(mesh_ax)});
                },
            }

            need_comma = true;
        }
        if (need_comma) try writer.writeByte(',');
        _ = try writer.write(@tagName(self.dtype()));
        _ = try writer.writeByte('}');
        if (self._sharding.mesh) |m| {
            try writer.writeByte('@');
            try writer.writeAll(m.name);
        }
    }

    /// Broadcasts a Tensor to the given shape, extending dimensions if needed.
    pub fn canBroadcastTo(self: Shape, other: Shape) bool {
        // Already the right shape
        if (std.mem.eql(i64, self.dims(), other.dims())) return true;

        // Non ambiguous broadcasting
        // TODO: broad is error prone because of this:
        // it will happily broadcast .{ .a = 10, .b = 1 } to .{ .b = 10, .a = 5 }
        if (self.rank() == 0 or self.rank() == other.rank()) {
            for (0..self.rank()) |i| {
                if (self.dim(i) != 1 and self.dim(i) != other.dim(i)) return false;
            }
            return true;
        }

        for (self.dims(), self.tags()) |d, t| {
            // TODO this is also wrong when the axes are in different order in the two shapes.
            const other_ax = other.hasTag(t) orelse return false;
            if (d != 1 and d != other.dim(other_ax)) return false;
        }
        return true;
    }

    /// Reshape a given shape but keep the same total number of elements.
    /// Partitioning information is generally NOT preserved,
    /// unless input was fully replicated.
    pub fn reshape(self: Shape, new_shape_: anytype) Shape {
        const _dims, const _tags = parseDimensions(new_shape_);
        var new_shape: Shape = .{
            ._dtype = self._dtype,
            ._dims = _dims,
            ._tags = _tags,
            ._sharding = .{ .mesh = self._sharding.mesh, .partition = if (self.isFullyReplicated()) .replicated(_dims.len) else .open(_dims.len) },
        };
        new_shape.inferMissingAxis(self.count()) catch |err| {
            std.debug.panic("Can't reshape {any} to {any}: {t}", .{ self.dims(), new_shape.dims(), err });
        };
        return new_shape;
    }

    fn inferMissingAxis(self: *Shape, n_: usize) error{ UnexpectedRemainder, TooBig }!void {
        stdx.debug.assert(std.mem.count(i64, self.dims(), &.{-1}) < 2, "Cannot infer multiple dimensions when reshaping to: {f}", .{self.*});

        const inferred_ax = std.mem.indexOfScalar(i64, self.dims(), -1) orelse return;
        // We can't use `self.count()` yet cause we have negative dims.
        var tmp_count: i64 = 1;
        for (self.dims()) |d| {
            if (d > 0) {
                tmp_count *= d;
            }
        }
        const n: i64 = @intCast(n_);
        if (tmp_count > n) return error.TooBig;
        // Abort, `reshape` will panic with more context.
        if (@mod(n, tmp_count) != 0) return error.UnexpectedRemainder;

        self._dims.set(inferred_ax, @divExact(n, tmp_count));
    }

    test reshape {
        const x = Shape.init(.{ 2, 5, 3 }, .f32);
        {
            const res = x.reshape(.{ .auto, 3 });
            try testing.expectEqualSlices(i64, &.{ 10, 3 }, res.dims());
        }
        {
            const res = x.reshape(.{ 10, -1 });
            try testing.expectEqualSlices(i64, &.{ 10, 3 }, res.dims());
        }
        {
            const res = x.reshape(.{-1});
            try testing.expectEqualSlices(i64, &.{30}, res.dims());
        }
        {
            var y: Shape = .init(.{ 2, 5, -1 }, .f32);
            try testing.expectError(error.UnexpectedRemainder, inferMissingAxis(&y, 15));
            try testing.expectError(error.TooBig, inferMissingAxis(&y, 8));
        }
    }

    pub fn setDim(self: Shape, ax: anytype, d: i64) Shape {
        var res = self;
        res._dims.set(self.axis(ax), d);
        return res;
    }

    pub const set = setDim;

    fn isAutoDim(v: anytype) bool {
        return toTag(v) == toTag(.auto);
    }

    fn isDynDim(v: anytype) bool {
        return toTag(v) == toTag(.dyn);
    }

    /// Inserts one ore more axes with the given dimensions, before the given axis.
    /// Negative axis is interpreted wrt the current shape.
    /// `.last` axis can be used to insert at the end (ie to append).
    /// ```
    /// .{10, 11, 12}.insert(1, 2) -> .{10, 2, 11, 12}
    /// .{10, 11, 12}.insert(-1, 2) -> .{10, 11, 2, 12}
    /// .{10, 11, 12}.insert(.last, 2) -> .{10, 11, 12, 2}
    /// ```
    pub fn insert(self: Shape, axis_: anytype, dimz: anytype) Shape {
        const dims_, const tags_ = parseDimensions(dimz);
        const ax = if (@TypeOf(axis_) == @EnumLiteral() and axis_ == .last)
            self.rank()
        else
            self.axis(axis_);

        var res = self;
        res._dims.insertSlice(ax, dims_.constSlice()) catch unreachable;
        res._tags.insertSlice(ax, tags_.constSlice()) catch unreachable;

        for (0..dims_.len) |_| {
            res._sharding = res._sharding.insert(ax, .replicated);
        }

        return res;
    }

    test insert {
        try testing.expectEqualSlices(i64, &.{ 10, 1, 11, 12 }, Shape.init(.{ 10, 11, 12 }, .f32).insert(1, .{1}).dims());
        try testing.expectEqualSlices(i64, &.{ 10, 11, 12, 1, 13 }, Shape.init(.{ 10, 11, 12, 13 }, .f32).insert(-1, .{1}).dims());
        try testing.expectEqualSlices(i64, &.{ 10, 11, 12, 13, 1 }, Shape.init(.{ 10, 11, 12, 13 }, .f32).insert(.last, .{1}).dims());
    }

    pub fn insertTag(self: Shape, axis_: anytype, d: i64, tag_: anytype) Shape {
        stdx.debug.assert(self.rank() < constants.MAX_RANK, "Can't insert new axis in {f}, it's already at max rank.", .{self});

        const ax = if (@TypeOf(axis_) == @EnumLiteral() and axis_ == .last)
            self.rank()
        else
            self.axis(axis_);

        var res = self;
        res._dims.insert(ax, d) catch unreachable;
        res._tags.insert(ax, toTag(tag_)) catch unreachable;
        res._sharding = res._sharding.insert(ax, .replicated);

        return res;
    }

    pub fn append(self: Shape, v: anytype) Shape {
        var res = self;
        const dims_, const tags_ = parseDimensions(v);
        res._dims.appendSliceAssumeCapacity(dims_.constSlice());
        res._tags.appendSliceAssumeCapacity(tags_.constSlice());
        for (self.rank()..res.rank()) |ax| res._sharding = res._sharding.set(ax, .replicated);
        return res;
    }

    test append {
        try testing.expectEqualSlices(
            i64,
            &.{ 10, 11, 12, 1 },
            Shape.init(.{ 10, 11, 12 }, .f32).append(.{1}).dims(),
        );

        try testing.expect(
            Shape.init(.{ .a = 10, .b = 11, .c = 12 }, .f32).eqlWithTags(
                Shape.init(.{ .a = 10, .b = 11 }, .f32).append(.{ .c = 12 }),
            ),
        );
    }

    pub fn appendDim(self: Shape, d: i64, tag_: ?Tag) Shape {
        var res = self;
        res._dims.appendAssumeCapacity(d);
        res._tags.appendAssumeCapacity(if (tag_) |t| t else TagUnknown);
        res._sharding = res._sharding.set(self.rank(), .replicated);
        return res;
    }

    pub fn remove(self: Shape, axis_: anytype) Shape {
        var res = self;
        const a = self.axis(axis_);
        _ = res._dims.orderedRemove(a);
        _ = res._tags.orderedRemove(a);
        res._sharding = res._sharding.orderedRemove(a);
        return res;
    }

    pub const drop = remove;

    test remove {
        try testing.expectEqualSlices(i64, &.{ 10, 12 }, Shape.init(.{ 10, 11, 12 }, .f32).remove(1).dims());
        try testing.expectEqualSlices(i64, &.{ 10, 11, 12 }, Shape.init(.{ 10, 11, 12, 13 }, .f32).remove(-1).dims());
    }

    pub fn removeMany(self: Shape, axes_: anytype) Shape {
        var to_remove = self.axes(axes_);
        if (to_remove.len == 0) return self;
        std.mem.sort(u3, to_remove.slice(), {}, std.sort.asc(u3));

        var sh: Shape = self;
        sh._sharding.partition = .out_of_bound;
        const rk = self.rank();
        var res_ax: u32 = 0;
        for (0..rk) |ax| {
            if (std.mem.indexOfScalar(u3, to_remove.constSlice(), @intCast(ax))) |_| {
                continue;
            }

            sh._dims.buffer[res_ax] = self._dims.buffer[ax];
            sh._tags.buffer[res_ax] = self._tags.buffer[ax];
            sh._sharding = sh._sharding.set(res_ax, self._sharding.get(ax));
            res_ax += 1;
        }
        sh._dims.len = rk - to_remove.len;
        sh._tags.len = rk - to_remove.len;
        return sh;
    }

    test removeMany {
        try testing.expectEqualSlices(
            i64,
            &.{12},
            Shape.init(.{ 10, 11, 12 }, .f32).removeMany(.{ 0, 1 }).dims(),
        );
        try testing.expectEqualSlices(
            i64,
            &.{ 10, 11 },
            Shape.init(.{ 10, 11, 12, 13 }, .f32).removeMany(.{ -1, -2 }).dims(),
        );
    }

    pub fn transpose(self: Shape, permutations: anytype) Shape {
        std.debug.assert(self.rank() == permutations.len);
        const permutations_ = self.axes(permutations);
        var res = self;
        const original_dims = self._dims;
        const original_tags = self._tags;
        const original_parts = self._sharding;

        for (permutations_.constSlice(), 0..) |permutation, i| {
            res._dims.set(i, original_dims.get(permutation));
            res._tags.set(i, original_tags.get(permutation));
            res._sharding = res._sharding.set(i, original_parts.get(permutation));
        }

        return res;
    }

    test transpose {
        try testing.expect(
            Shape.init(.{ 12, 11, 10 }, .f32).eql(
                Shape.init(.{ 10, 11, 12 }, .f32).transpose(.{ 2, 1, 0 }),
            ),
        );

        try testing.expect(
            Shape.init(.{ .a = 10, .c = 12, .b = 11, .d = 13 }, .f32).eqlWithTags(
                Shape.init(.{ .a = 10, .b = 11, .c = 12, .d = 13 }, .f32).transpose(.{ 0, 2, 1, 3 }),
            ),
        );

        const shape = Shape.init(.{ .a = 10, .c = 12, .b = 11 }, .f32).withPartitioning(&test_mesh, .{ .a = .batch, .c = .colors, .b = .open }).transpose(.{ 0, 2, 1 });
        try testing.expect(shape.eqlWithTags(Shape.init(.{ .a = 10, .b = 11, .c = 12 }, .f32)));
        try testing.expectEqualDeep(Sharding.Partitioning.init(&.{ .mesh_axis_0, .open, .mesh_axis_2 }), shape._sharding.partition);
    }

    /// Tag each ax of this shape with tags from a tuple.
    pub fn withTags(self: Shape, tagz: anytype) Shape {
        const T = @TypeOf(tagz);

        if (T == Shape) {
            return self.withTags(tagz.tags());
        }

        var res = self;

        if (comptime stdx.meta.isSliceOf(T, Tag) or stdx.meta.isSliceOf(T, @EnumLiteral())) {
            stdx.debug.assert(tagz.len == self.rank(), "Not enough tags for shape {f}, got {any}", .{ self, tagz });
            for (tagz, 0..) |tag_, i| {
                res._tags.set(i, toTag(tag_));
            }
            return res;
        }

        if (comptime stdx.meta.isTupleOf(T, Tag) or stdx.meta.isTupleOf(T, @EnumLiteral())) {
            stdx.debug.assert(tagz.len == self.rank(), "Not enough tags for shape {f}, got {}", .{ self, tagz });
            inline for (tagz, 0..) |tag_, i| {
                res._tags.set(i, toTag(tag_));
            }
            return res;
        }

        stdx.debug.compileError("Expected a tuple of enum literals eg: .{{ .a, .b, .c }} got: {any}", .{@TypeOf(tagz)});
    }

    test withTags {
        {
            const tagged = Shape.init(.{ 0, 1 }, .f32).withTags(.{ .a, .b });
            try testing.expectEqual(0, tagged.axis(.a));
            try testing.expectEqual(1, tagged.axis(.b));
        }
        {
            const tagged = Shape.init(.{ 0, 1, 2 }, .f32).withTags(.{ ._, .a, .b });
            try testing.expectEqual(1, tagged.axis(.a));
            try testing.expectEqual(2, tagged.axis(.b));
        }
        {
            const tagged = Shape.init(.{ 0, 1, 2, 3 }, .f32).withTags(.{ ._, ._, .a, .b });
            try testing.expectEqual(2, tagged.axis(.a));
            try testing.expectEqual(3, tagged.axis(.b));
        }
    }

    /// Tag the last axes of this shape with tags from a tuple.
    pub fn withPartialTags(self: Shape, tagz: anytype) Shape {
        const T = @TypeOf(tagz);

        if (T == Shape) {
            return self.withPartialTags(tagz.tags());
        }

        var res = self;

        if (comptime stdx.meta.isSliceOf(T, Tag) or stdx.meta.isSliceOf(T, @EnumLiteral())) {
            stdx.debug.assert(tagz.len <= self.rank(), "Too many tags for shape {f}, got {any}", .{ self, tagz });
            for (tagz, self.rank() - tagz.len..) |tag_, i| {
                res._tags.set(i, toTag(tag_));
            }
            return res;
        }

        if (comptime stdx.meta.isTupleOf(T, Tag) or stdx.meta.isTupleOf(T, @EnumLiteral())) {
            stdx.debug.assert(tagz.len <= self.rank(), "Too many tags for shape {f}, got {}", .{ self, tagz });
            inline for (tagz, self.rank() - tagz.len..) |tag_, i| {
                res._tags.set(i, toTag(tag_));
            }
            return res;
        }

        stdx.debug.compileError("Expected a tuple of enum literals eg: .{ .a, .b, .c } got: {any}", .{@TypeOf(tagz)});
    }

    test withPartialTags {
        {
            const tagged = Shape.init(.{ 0, 1 }, .f32).withPartialTags(.{ .a, .b });
            try testing.expectEqual(0, tagged.axis(.a));
            try testing.expectEqual(1, tagged.axis(.b));
        }
        {
            const tagged = Shape.init(.{ 0, 1, 2 }, .f32).withPartialTags(.{ .a, .b });
            try testing.expectEqual(1, tagged.axis(.a));
            try testing.expectEqual(2, tagged.axis(.b));
        }
        {
            const tagged = Shape.init(.{ 0, 1, 2, 3, 4 }, .f32).withPartialTags(.{ .a, .b });
            try testing.expectEqual(3, tagged.axis(.a));
            try testing.expectEqual(4, tagged.axis(.b));
        }
        {
            const tagged = Shape.init(.{ 0, 1, 2, 3, 4, 5, 6 }, .f32).withPartialTags(.{ .a, .b, .c });
            try testing.expectEqual(4, tagged.axis(.a));
            try testing.expectEqual(5, tagged.axis(.b));
            try testing.expectEqual(6, tagged.axis(.c));
        }
    }

    pub fn assertTags(self: Shape, tagz: anytype) void {
        const T = @TypeOf(tagz);
        if (T == Shape) {
            return self.assertTags(tagz.tags());
        } else if (T != []const Shape.Tag) {
            return self.assertTags(comptime parseTags(tagz));
        }

        stdx.debug.assert(tagz.len == self.rank(), "Not enough tags for shape {f}, got {}", .{ self, stdx.fmt.stringsZ(tagz) });
        stdx.debug.assert(std.mem.eql(Shape.Tag, tagz, self.tags()), "Expected tags {f}, got {f}", .{ stdx.fmt.stringsZ(tagz), self });
    }

    pub fn withDtype(self: Shape, dt: DataType) Shape {
        var res = self;
        res._dtype = dt;
        return res;
    }

    // These tests only resolve logical names; placement does not use this fixture.
    const test_mesh: Sharding.Mesh = .{
        .name = "test_mesh",
        .physical = undefined,
        .logical = .mesh(.{ .batch = .balanced, .feature = .balanced, .colors = .balanced }),
        .bindings = .init(&.{
            .init(&.{.link_x}),
            .init(&.{.link_y}),
            .init(&.{.link_z}),
        }),
        .grid = undefined,
    };

    /// Returns shape metadata with the requested sharding on `mesh`.
    /// Omitted dimensions in a mapping are replicated, including during compilation.
    /// Use `Tensor.withPartitioning` to emit a constraint on a graph value.
    pub fn withPartitioning(self: Shape, mesh: *const Sharding.Mesh, partitioning: anytype) Shape {
        if (@TypeOf(partitioning) != Sharding.Partitioning) {
            return self.withPartitioning(mesh, Sharding.Partitioning.Logical.init(partitioning).resolve(self.tags(), mesh, .replicated));
        }
        var res = self;
        res._sharding = .{ .mesh = mesh, .partition = partitioning };
        for (0..self.rank()) |ax| {
            if (res._sharding.get(ax) == .out_of_bound) res._sharding = res._sharding.set(ax, .replicated);
        }
        for (self.rank()..MAX_RANK) |ax| res._sharding.partition = res._sharding.partition.set(ax, .out_of_bound);

        stdx.debug.assert(res._sharding.partition.hasUniqueAxes(), "{f}.withPartitioning({s}, ...) expects mesh axes to be used a most once, got {any}", .{ self, mesh.name, partitioning.toArray()[0..self.rank()] });

        return res;
    }

    test withPartitioning {
        var shape = Shape.init(.{ .a = 10, .b = 20, .c = 30 }, .f32).withPartitioning(&test_mesh, .{ .c = .feature, .a = .batch });
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .sharded(0), .replicated, .sharded(1) }, shape._sharding.toArray()[0..shape.rank()]);

        shape = shape.withDefaultPartitioning();
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .replicated, .replicated, .replicated }, shape._sharding.toArray()[0..shape.rank()]);

        shape = shape.withPartitioning(&test_mesh, .{ .a = .batch, .b = .open, .c = .feature });
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .sharded(0), .open, .sharded(1) }, shape._sharding.toArray()[0..shape.rank()]);
    }

    /// This shape partitioned as `layout` is, on `layout`'s mesh. When
    /// `layout` has no mesh, applies `.replicated` if `layout._sharding` is
    /// fully replicated (e.g. `Shape.init(...)`), and leaves `self` unchanged
    /// only for an open meshless layout (`Sharding.open`).
    /// `layout` has this shape's rank, its axes in the same order.
    pub fn withPartitioningOf(self: Shape, layout: Shape) Shape {
        stdx.debug.assert(self.rank() == layout.rank(), "{f}.withPartitioningOf({f}) expects a layout of the same rank", .{ self, layout });
        if (layout._sharding.mesh) |mesh| {
            return self.withPartitioning(mesh, layout._sharding.partition);
        }
        if (layout._sharding.isFullyReplicated()) {
            var res = self;
            res._sharding = .replicated;
            return res;
        }
        return self;
    }

    test withPartitioningOf {
        const layout = Shape.init(.{ .out = 8, .in = 16 }, .f32).withPartitioning(&test_mesh, .{ .out = .feature });
        const placed = Shape.init(.{ .a = 8, .b = 16 }, .bf16).withPartitioningOf(layout);
        try testing.expectEqual(&test_mesh, placed._sharding.mesh);
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .sharded(1), .replicated }, placed._sharding.toArray()[0..placed.rank()]);
        try testing.expectEqual(DataType.bf16, placed.dtype());

        // An open meshless layout leaves the shape unchanged.
        var open_layout = Shape.init(.{ 8, 16 }, .f32);
        open_layout._sharding = .open;
        try testing.expect(placed.withPartitioningOf(open_layout).eqlWithTagsAndPartitioning(placed));

        // A replicated meshless layout (such as `Shape.init(...)`) applies `.replicated`.
        const replicated = placed.withPartitioningOf(Shape.init(.{ 8, 16 }, .f32));
        try testing.expectEqual(null, replicated._sharding.mesh);
        try testing.expect(replicated._sharding.isFullyReplicated());
        try testing.expectEqual(DataType.bf16, replicated.dtype());
    }

    pub fn mapPartitioningAxes(self: Shape, mesh: *const Sharding.Mesh, mapping: anytype) Shape {
        const T = @TypeOf(mapping);
        stdx.debug.assertComptime(stdx.meta.isStruct(T), "Mapping must be a struct, e.g., .{ .old_axis = .new_axis }", .{});
        var res = self;
        for (0..self.rank()) |ax| {
            const mesh_axis = self.partition(ax).meshAxis() orelse continue;
            inline for (comptime std.meta.fieldNames(T)) |field_name| {
                const old_axis = mesh.resolveLogicalAxis(toTag(field_name)) orelse
                    stdx.debug.panic("Mesh '{s}' has no logical axis '{s}'", .{ mesh.name, field_name });
                if (mesh_axis == old_axis) {
                    const new_tag = toTag(@field(mapping, field_name));
                    const new_axis = mesh.resolveLogicalAxis(new_tag) orelse
                        stdx.debug.panic("Mesh '{s}' has no logical axis '{s}'", .{ mesh.name, new_tag });
                    res._sharding = res._sharding.set(ax, .sharded(@intCast(new_axis)));
                    break;
                }
            }
        }
        return res;
    }

    test mapPartitioningAxes {
        const shape = Shape.init(.{ .batch = 64, .seq = 128, .features = 512 }, .f32)
            .withPartitioning(&test_mesh, .{ .batch = .batch, .seq = .replicated, .features = .feature });
        const mapped = shape.mapPartitioningAxes(&test_mesh, .{ .batch = .feature, .feature = .batch });
        try testing.expectEqual(Sharding.PartitionSpec.sharded(1), mapped.partition(.batch));
        try testing.expectEqual(Sharding.PartitionSpec.sharded(0), mapped.partition(.features));
        try testing.expectEqual(Sharding.PartitionSpec.replicated, mapped.partition(.seq));
        const partial = shape.mapPartitioningAxes(&test_mesh, .{ .batch = .colors });
        try testing.expectEqual(Sharding.PartitionSpec.sharded(2), partial.partition(.batch));
        try testing.expectEqual(shape.partition(.features), partial.partition(.features));
    }

    pub fn withDefaultPartitioning(self: Shape) Shape {
        var res = self;
        res._sharding.partition = .replicated(self.rank());
        return res;
    }

    test withDefaultPartitioning {
        var shape = Shape.init(.{ 10, 20, 30 }, .f32);
        try testing.expectEqual(3, shape.rank());
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .replicated, .replicated, .replicated }, shape._sharding.toArray()[0..shape.rank()]);

        shape = shape.withPartitioning(&test_mesh, .{ ._1 = .batch });
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .replicated, .sharded(0), .replicated }, shape._sharding.toArray()[0..shape.rank()]);

        shape = shape.withDefaultPartitioning();
        try testing.expectEqual(3, shape.rank());
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .replicated, .replicated, .replicated }, shape._sharding.toArray()[0..shape.rank()]);
    }

    pub fn withReplicatedPartitioning(self: Shape) Shape {
        var res = self;
        res._sharding.partition = .replicated(self._dims.len);
        return res;
    }

    test withReplicatedPartitioning {
        var shape = Shape.init(.{ 10, 20, 30 }, .f32);
        try testing.expectEqual(3, shape.rank());
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .replicated, .replicated, .replicated }, shape._sharding.toArray()[0..shape.rank()]);

        shape = shape.withPartitioning(&test_mesh, .{ ._1 = .batch });
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .replicated, .sharded(0), .replicated }, shape._sharding.toArray()[0..shape.rank()]);

        shape = shape.withReplicatedPartitioning();
        try testing.expectEqual(3, shape.rank());
        try testing.expectEqualSlices(Sharding.PartitionSpec, &.{ .replicated, .replicated, .replicated }, shape._sharding.toArray()[0..shape.rank()]);
    }

    pub fn hasAtLeastOnePartitionedAxis(self: Shape) bool {
        for (0..self.rank()) |ax| {
            const spec = self._sharding.get(ax);
            if (spec.isSharded()) return true;
        }
        return false;
    }

    test hasAtLeastOnePartitionedAxis {
        var shape = Shape.init(.{ .a = 10, .b = 20 }, .f32).withPartitioning(&test_mesh, .{ .a = .batch, .b = .replicated });
        try testing.expect(shape.hasAtLeastOnePartitionedAxis());

        shape = shape.withPartitioning(&test_mesh, .{ .a = .replicated, .b = .replicated });
        try testing.expect(!shape.hasAtLeastOnePartitionedAxis());

        shape = shape.withDefaultPartitioning();
        try testing.expect(!shape.hasAtLeastOnePartitionedAxis());
    }

    pub fn isFullyPartitioned(self: Shape) bool {
        for (0..self.rank()) |ax| {
            const spec = self._sharding.get(ax);
            if (!spec.isSharded()) return false;
        }
        return true;
    }

    test isFullyPartitioned {
        var shape = Shape.init(.{ .a = 10, .b = 20 }, .f32).withPartitioning(&test_mesh, .{ .a = .batch, .b = .feature });
        try testing.expect(shape.isFullyPartitioned());

        shape = shape.withPartitioning(&test_mesh, .{ .a = .batch, .b = .replicated });
        try testing.expect(!shape.isFullyPartitioned());

        shape = shape.withDefaultPartitioning();
        try testing.expect(!shape.isFullyPartitioned());
    }

    pub fn isFullyReplicated(self: Shape) bool {
        return self._sharding.isFullyReplicated();
    }

    test isFullyReplicated {
        var shape = Shape.init(.{ .a = 10, .b = 20 }, .f32).withPartitioning(&test_mesh, .{ .a = .replicated, .b = .replicated });
        try testing.expect(shape.isFullyReplicated());

        shape = shape.withPartitioning(&test_mesh, .{ .a = .batch, .b = .replicated });
        try testing.expect(!shape.isFullyReplicated());
    }

    pub fn partition(self: Shape, ax: anytype) Sharding.PartitionSpec {
        return self._sharding.get(self.axis(ax));
    }

    test partition {
        const shape = Shape.init(.{ .a = 10, .b = 20, .c = 30 }, .f32).withPartitioning(&test_mesh, .{ .a = .batch, .b = .open, .c = .feature });
        try testing.expectEqual(Sharding.PartitionSpec.sharded(0), shape.partition(.a));
        try testing.expectEqual(.open, shape.partition(.b));
        try testing.expectEqual(Sharding.PartitionSpec.sharded(1), shape.partition(.c));
    }

    pub fn containsPartitionSpec(self: Shape, part: Sharding.PartitionSpec) bool {
        for (0..self.rank()) |ax| {
            const dim_part = self._sharding.get(ax);
            if (dim_part == part) return true;
        }
        return false;
    }

    test containsPartitionSpec {
        var shape = Shape.init(.{ .a = 10, .b = 20, .c = 30, .d = 40 }, .f32).withPartitioning(&test_mesh, .{ .a = .batch, .b = .open, .c = .feature });
        try testing.expect(shape.containsPartitionSpec(.sharded(0)));
        try testing.expect(shape.containsPartitionSpec(.open));
        try testing.expect(shape.containsPartitionSpec(.replicated));
        try testing.expect(!shape.containsPartitionSpec(.out_of_bound));

        shape = shape.withDefaultPartitioning();
        try testing.expect(!shape.containsPartitionSpec(.sharded(0)));
        try testing.expect(!shape.containsPartitionSpec(.out_of_bound));
        try testing.expect(shape.containsPartitionSpec(.replicated));
        try testing.expect(!shape.containsPartitionSpec(.open));
    }

    /// Renames some of the tags in this shape.
    /// Shape.init(.{ .a = 10, .b = 20 }).rename(.{ .b = .batch }); // .{ .a = 10, .batch = 20 };
    pub fn rename(self: Shape, renames: anytype) Shape {
        const T = @TypeOf(renames);
        stdx.debug.assertComptime(stdx.meta.isStructOfAny(T, isAxisConvertible), "Must pass a struct of enum literals. Passed: {any}", .{T});
        var res = self;
        inline for (comptime std.meta.fieldNames(T)) |field_name| {
            const new_field = @field(renames, field_name);
            stdx.debug.assert(self.hasTag(new_field) == null, "{f}.rename({any}) failed because of duplicated axis {any}", .{ self, renames, new_field });
            res._tags.set(self.axis(field_name), toTag(new_field));
        }
        return res;
    }

    test rename {
        {
            const tagged = Shape.init(.{ .a = 0, .b = 1 }, .f32).rename(.{ .a = .x, .b = .y });
            try testing.expectEqual(0, tagged.dim(.x));
            try testing.expectEqual(1, tagged.dim(.y));
        }
        {
            const tagged = Shape.init(.{ .a = 0, .b = 1, .c = 2 }, .f32).rename(.{ .a = .x, .c = .z });
            try testing.expectEqual(0, tagged.dim(.x));
            try testing.expectEqual(1, tagged.dim(.b));
            try testing.expectEqual(2, tagged.dim(.z));
        }
    }

    /// Computes the strides of the shape in units of elements.
    /// For a shape {d0, d1, d2}, the strides would be {d1*d2, d2, 1}.
    pub fn computeElementStrides(self: Shape) stdx.BoundedArray(i64, constants.MAX_RANK) {
        return self.computeStrides(1);
    }

    test computeElementStrides {
        {
            const s = Shape.init(.{ 4, 1024 }, .bf16);
            const strides = s.computeElementStrides();
            try std.testing.expectEqualSlices(i64, &.{ 1024, 1 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{ 2, 3, 4 }, .f32);
            const strides = s.computeElementStrides();
            try std.testing.expectEqualSlices(i64, &.{ 12, 4, 1 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{ 5, 6 }, .i16);
            const strides = s.computeElementStrides();
            try std.testing.expectEqualSlices(i64, &.{ 6, 1 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{10}, .u8);
            const strides = s.computeElementStrides();
            try std.testing.expectEqualSlices(i64, &.{1}, strides.constSlice());
        }

        {
            const s = Shape.scalar(.f64);
            const strides = s.computeElementStrides();
            try std.testing.expectEqualSlices(i64, &.{}, strides.constSlice());
        }

        {
            const s = Shape.init(.{ 4, 1, 5 }, .i32);
            const strides = s.computeElementStrides();
            try std.testing.expectEqualSlices(i64, &.{ 5, 5, 1 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{ .n = 8, .c = 3, .h = 224, .w = 224 }, .f32);
            const strides = s.computeElementStrides();
            try std.testing.expectEqualSlices(i64, &.{ 3 * 224 * 224, 224 * 224, 224, 1 }, strides.constSlice());
        }
    }

    /// Computes the strides of the shape in units of bytes.
    /// For a shape {d0, d1, d2} of type T, the strides would be
    /// {(d1*d2)*sizeof(T), d2*sizeof(T), 1*sizeof(T)}.
    pub fn computeByteStrides(self: Shape) stdx.BoundedArray(i64, constants.MAX_RANK) {
        return self.computeStrides(self.dtype().sizeOf());
    }

    test computeByteStrides {
        {
            const s = Shape.init(.{ 2, 3, 4 }, .f16); // 2 bytes
            const strides = s.computeByteStrides();
            try std.testing.expectEqualSlices(i64, &.{ 12 * 2, 4 * 2, 1 * 2 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{ 4, 1024 }, .bf16); // 2 bytes
            const strides = s.computeByteStrides();
            try std.testing.expectEqualSlices(i64, &.{ 1024 * 2, 1 * 2 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{ 5, 6 }, .c64); // 8 bytes (f32 + f32)
            const strides = s.computeByteStrides();
            try std.testing.expectEqual(@sizeOf(std.math.Complex(f32)), 8);
            try std.testing.expectEqualSlices(i64, &.{ 6 * 8, 1 * 8 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{ 128, 512 }, .i8); // 1 byte
            const strides = s.computeByteStrides();
            try std.testing.expectEqualSlices(i64, &.{ 512, 1 }, strides.constSlice());
        }

        {
            const s = Shape.init(.{ 1, 4096 }, .u32); // 4 bytes
            const strides = s.computeByteStrides();
            try std.testing.expectEqualSlices(i64, &.{ 4096 * 4, 1 * 4 }, strides.constSlice());
        }

        {
            const s = Shape.scalar(.f64); // 8 bytes
            const strides = s.computeByteStrides();
            try std.testing.expectEqualSlices(i64, &.{}, strides.constSlice());
        }
    }

    test "byte strides handle zero dimensions and maximum rank" {
        const empty = Shape.init(.{ 2, 0, 5 }, .f32).computeByteStrides();
        try std.testing.expectEqualSlices(i64, &.{ 0, 20, 4 }, empty.constSlice());
        const full_rank = Shape.init(.{ 2, 3, 5, 7, 11, 13, 17, 19 }, .u8).computeByteStrides();
        try std.testing.expectEqualSlices(i64, &.{ 4849845, 1616615, 323323, 46189, 4199, 323, 19, 1 }, full_rank.constSlice());
        const large = Shape.init(.{std.math.maxInt(i64)}, .f64).computeByteStrides();
        try std.testing.expectEqualSlices(i64, &.{8}, large.constSlice());
    }

    fn computeStrides(self: Shape, element_size: i64) stdx.BoundedArray(i64, constants.MAX_RANK) {
        @setRuntimeSafety(false);
        const rk = self.rank();
        var strides: stdx.BoundedArray(i64, constants.MAX_RANK) = .{ .buffer = undefined, .len = rk };
        var stride = element_size;
        var ax: usize = rk;
        while (ax > 0) {
            ax -= 1;
            strides.buffer[ax] = stride;
            // Axis 0 is not part of any stride; avoid computing the total size.
            if (ax > 0) stride *= self._dims.buffer[ax];
        }

        return strides;
    }

    /// Returns the permutation needed to transpose this shape
    /// so that the given axes are contiguous.
    pub fn contiguousPerm(self: Shape, axes_: anytype) AxesArray {
        const axes__, _ = self.parseAxes(axes_);
        var perms: AxesArray = .empty;
        for (0..self.rank()) |i| {
            if (std.mem.indexOfScalar(u3, axes__.constSlice(), @intCast(i))) |_| {
                continue;
            }
            perms.appendAssumeCapacity(@intCast(i));
        }
        perms.appendSliceAssumeCapacity(axes__.constSlice());
        return perms;
    }

    test contiguousPerm {
        const abc = Shape.init(.{ .a = 10, .b = 11, .c = 12 }, .f32);
        try testing.expect(
            Shape.init(.{ .b = 11, .c = 12, .a = 10 }, .f32).eqlWithTags(
                abc.transpose(abc.contiguousPerm(.{.a}).constSlice()),
            ),
        );
        try testing.expect(
            Shape.init(.{ .c = 12, .b = 11, .a = 10 }, .f32).eqlWithTags(
                abc.transpose(abc.contiguousPerm(.{ .b, .a }).constSlice()),
            ),
        );
        const abcd = Shape.init(.{ .a = 10, .b = 11, .c = 12, .d = 13 }, .f32);
        try testing.expect(
            Shape.init(.{ .a = 10, .c = 12, .b = 11, .d = 13 }, .f32).eqlWithTags(
                abcd.transpose(abcd.contiguousPerm(.{ .b, .d }).constSlice()),
            ),
        );

        const abcde = Shape.init(.{ .a = 10, .b = 11, .c = 12, .d = 13, .e = 14 }, .f32);
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 11, .d = 13, .c = 12, .e = 14 }, .f32).eqlWithTags(
                abcde.transpose(abcde.contiguousPerm(.{ .b, .d, .c, .e }).constSlice()),
            ),
        );
    }

    /// Splits the given axis in several axes.
    /// eg: `Shape.init(.{ .a = 10, .b = 3 }).split(.a, .{.a1 = 5, .a2 = 2}); -> .{.a1 = 5, .a2 = 2, .b = 3}`
    /// The number of elements in the split shape must match the number of element
    /// in the target axis.
    pub fn splitAxis(self: Shape, axis_: anytype, split_shape_: anytype) Shape {
        const ax = self.axis(axis_);
        const dims_, const tags_ = parseDimensions(split_shape_);
        var new_shape = self;
        new_shape._dims.replaceRange(ax, 1, dims_.constSlice()) catch unreachable;
        new_shape._tags.replaceRange(ax, 1, tags_.constSlice()) catch unreachable;
        new_shape._sharding = new_shape._sharding.orderedRemove(ax);

        for (0..dims_.len) |_| {
            new_shape._sharding = new_shape._sharding.insert(ax, .replicated);
        }

        new_shape.inferMissingAxis(self.count()) catch |err| {
            std.debug.panic("Can't split {any} along axis {d} into {any}: {t}", .{ self.dims(), ax, new_shape.dims(), err });
        };

        return new_shape;
    }

    test splitAxis {
        try expectEqualShapes(
            .init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32),
            .splitAxis(.init(.{ .a = 10, .b = 3 }, .f32), .a, .{ .a1 = 5, .a2 = 2 }),
        );
        try expectEqualShapes(
            .init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32),
            .splitAxis(.init(.{ .a = 10, .b = 3 }, .f32), .a, .{ .a1 = .auto, .a2 = 2 }),
        );
    }

    pub fn splitAxes(self: Shape, axes_: anytype) Shape {
        const T = @TypeOf(axes_);
        stdx.debug.assertComptime(stdx.meta.isStruct(T), "Must pass struct of enum literals like .{ .a = .{ .a1, .a2 } }. Passed: {any}", .{T});

        var res = self;
        inline for (comptime std.meta.fieldNames(T)) |field_name| {
            res = res.splitAxis(field_name, @field(axes_, field_name));
        }
        return res;
    }

    test splitAxes {
        try testing.expect(
            Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).eql(
                Shape.init(.{ .a = 10, .b = 3 }, .f32).splitAxes(.{ .a = .{ .a1 = 5, .a2 = .auto } }),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).eql(
                Shape.init(.{ .a = 10, .b = 3 }, .f32).splitAxes(.{ .a = .{ .a1 = 5, .a2 = .auto } }),
            ),
        );
    }

    /// Merge the given axes into one axis.
    /// eg: `Shape.init(.{.a1 = 5, .a2 = 2, .b = 3}).merge(.{ .a = .{ .a1, .a2 }); -> .{ .a = 10, .b = 3 }`
    pub fn mergeAxis(self: Shape, axis_: anytype, axes_: anytype) Shape {
        const axes_to_merge = self.axes(axes_);
        stdx.debug.assert(axes_to_merge.len > 1, "Must merge at least two axes, got {any}", .{axes_});

        // Merging partitioned axes is complex. If ANY axis being merged is partitioned,
        // the resulting mesh is ambiguous. A propagation pass must resolve this.
        // Marking it 'open' is the correct signal. If all are replicated/unknown, the
        // result is also replicated/unknown.
        // rule: .replicated wins over .out_of_bound. .open wins over everything.

        const first_axis_to_merge = axes_to_merge.get(0);
        const num_axes_to_merge = axes_to_merge.len;

        var merged_dim: i64 = 1;
        var merged_spec: Sharding.PartitionSpec = .out_of_bound;
        for (axes_to_merge.constSlice()) |ax| {
            merged_dim *= self.dim(ax);
            const spec = self.partition(ax);
            if (spec.isSharded() or spec == .open) {
                merged_spec = .open;
            } else if (spec == .replicated and merged_spec != .open) {
                merged_spec = .replicated;
            }
        }

        var new_shape = self;
        for (1..num_axes_to_merge) |_| {
            new_shape._sharding = new_shape._sharding.orderedRemove(first_axis_to_merge);
        }
        new_shape._sharding = new_shape._sharding.set(first_axis_to_merge, merged_spec);
        new_shape._dims.replaceRange(first_axis_to_merge, num_axes_to_merge, &.{merged_dim}) catch @panic("mergeAxis failed on dims");
        new_shape._tags.replaceRange(first_axis_to_merge, num_axes_to_merge, &.{toTag(axis_)}) catch @panic("mergeAxis failed on tags");

        return new_shape;
    }

    test mergeAxis {
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3, .c = 4 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3, .c = 4 }, .f32).mergeAxis(.a, .{ .a1, .a2 }),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a = 5, .c = 6 }, .f32).eqlWithTags(
                Shape.init(.{ .a = 5, .b1 = 2, .b2 = 3 }, .f32).mergeAxis(.c, .{ .b1, .b2 }),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).mergeAxis(.a, .{ toTag(.a1), toTag(.a2) }),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).mergeAxis(toTag(.a), @as([]const Tag, &.{ toTag(.a1), toTag(.a2) })),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).mergeAxis(.a, @as([]const usize, &.{ 0, 1 })),
            ),
        );
    }

    test "mergeAxis partitioning" {
        // Merging a partitioned axis with a replicated one -> open
        const shape1 = Shape.init(.{ .a = 5, .b = 2, .c = 3 }, .f32)
            .withPartitioning(&test_mesh, .{ .a = .replicated, .b = .batch, .c = .replicated });
        const merged1 = shape1.mergeAxis(.ab, .{ .a, .b });
        try testing.expect(merged1.partition(.ab) == .open);
        try testing.expect(merged1.dim(.ab) == 10);
        try testing.expect(merged1.rank() == 2);

        // Merging two replicated axes -> replicated
        const shape2 = Shape.init(.{ .a = 5, .b = 2, .c = 3 }, .f32)
            .withPartitioning(&test_mesh, .{ .a = .replicated, .b = .replicated, .c = .feature });
        const merged2 = shape2.mergeAxis(.ab, .{ .a, .b });
        try testing.expect(merged2.partition(.ab) == .replicated);
        try testing.expect(merged2.partition(.c) == Sharding.PartitionSpec.sharded(1));

        // Merging two unknown axes -> unknown
        const shape3 = Shape.init(.{ .a = 5, .b = 2, .c = 3 }, .f32).withDefaultPartitioning();
        const merged3 = shape3.mergeAxis(.ab, .{ .a, .b });
        try testing.expect(merged3.partition(.ab) == .replicated);
    }

    pub fn mergeAxes(self: Shape, axes_: anytype) Shape {
        const T = @TypeOf(axes_);
        stdx.debug.assertComptime(stdx.meta.isStruct(T), "Must pass struct of enum literals like .{ .a = .{ .a1, .a2 } }. Passed: {any}", .{T});

        var res = self;
        inline for (comptime std.meta.fieldNames(T), comptime std.meta.fieldTypes(T)) |field_name, Field| {
            stdx.debug.assertComptime(stdx.meta.isTupleOfAny(Field, isAxisConvertible) or stdx.meta.isSliceOfAny(Field, isAxisConvertible), "Must pass struct of axes. Passed: {any}", .{Field});
            res = res.mergeAxis(field_name, @field(axes_, field_name));
        }
        return res;
    }

    test mergeAxes {
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).mergeAxes(.{ .a = .{ .a1, .a2 } }),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).mergeAxes(.{ .a = .{ toTag(.a1), toTag(.a2) } }),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).mergeAxes(.{ .a = .{ 0, 1 } }),
            ),
        );
        try testing.expect(
            Shape.init(.{ .a = 10, .b = 3 }, .f32).eqlWithTags(
                Shape.init(.{ .a1 = 5, .a2 = 2, .b = 3 }, .f32).mergeAxes(.{ .a = @as([]const usize, &.{ 0, 1 }) }),
            ),
        );
    }

    fn intersectTags(a: []const Tag, b: []const Tag) TagsArray {
        var res: TagsArray = .empty;
        for (a) |tag_| {
            if (std.mem.indexOfScalar(Tag, b, tag_)) {
                res.appendAssumeCapacity(tag_);
            }
        }
        return res;
    }

    pub fn parseStruct(T: type, v: anytype) struct { stdx.BoundedArray(T, constants.MAX_RANK), TagsArray } {
        const V = @TypeOf(v);

        var vals_: stdx.BoundedArray(T, constants.MAX_RANK) = .empty;
        var tags_: TagsArray = .empty;

        if (comptime stdx.meta.isSliceOf(V, T)) {
            for (v) |d| {
                vals_.appendAssumeCapacity(d);
            }
            return .{ vals_, tags_ };
        }

        if (comptime stdx.meta.isStruct(V)) {
            const field_names = comptime std.meta.fieldNames(V);
            stdx.debug.assertComptime(field_names.len <= constants.MAX_RANK, "Too many fields in struct {} ({d}). Max supported is {d}.", .{ V, field_names.len, constants.MAX_RANK });
            inline for (field_names) |field_name| {
                const fv = @field(v, field_name);
                vals_.appendAssumeCapacity(fv);

                if (!comptime stdx.meta.isTuple(V)) {
                    tags_.appendAssumeCapacity(toTag(field_name));
                }
            }
            return .{ vals_, tags_ };
        }

        stdx.debug.compileError("parseStruct expects struct or tuple, got {}", .{V});
    }

    test parseStruct {
        const vals_, const tags_ = parseStruct(f32, .{ .a = 0.1, .b = 1.2 });

        try testing.expectEqualSlices(f32, &.{ 0.1, 1.2 }, vals_.constSlice());
        try testing.expectEqualSlices(Tag, &.{ "a".ptr, "b".ptr }, tags_.constSlice());
    }

    /// Parses a struct literal into a list of options for each axes.
    pub fn parseAxesOptions(self: Shape, T: type, options: anytype, default: T) stdx.BoundedArray(T, constants.MAX_RANK) {
        const V = @TypeOf(options);

        var res: stdx.BoundedArray(T, constants.MAX_RANK) = .empty;
        if (comptime stdx.meta.isSliceOf(V, T)) {
            stdx.debug.assert(options.len == self.rank(), "expects exactly {} options in slice, for {} got {}", .{ self.rank(), self, options.len });
            for (options) |d| {
                res.appendAssumeCapacity(d);
            }
            return res;
        }

        if (comptime stdx.meta.isStruct(V)) {
            for (0..self.rank()) |_| res.appendAssumeCapacity(default);
            const field_names = comptime std.meta.fieldNames(V);
            stdx.debug.assertComptime(field_names.len <= constants.MAX_RANK, "expects up to {} options struct literal, got {}", .{ V, constants.MAX_RANK, field_names.len });
            inline for (field_names) |field_name| {
                const a = self.axis(field_name);
                res.buffer[a] = @field(options, field_name);
            }
            return res;
        }

        stdx.debug.compileError("parseStruct expects struct or tuple, got {}", .{V});
    }

    test parseAxesOptions {
        const shape = Shape.init(.{ .a = 10, .b = 20, .c = 30 }, .u8);
        const scaling = shape.parseAxesOptions(f32, .{ .b = 1.2, .a = 0.1 }, 1.0);

        try testing.expectEqualSlices(f32, &.{ 0.1, 1.2, 1.0 }, scaling.constSlice());
    }

    test "comptimeShape" {
        comptime {
            const s = Shape.init(.{ .a = 5, .b = 6, .c = 7 }, .f32);
            try testing.expectEqual(3, s.rank());
            try testing.expectEqual(4 * 5 * 6 * 7, s.byteSize());
            try testing.expectEqual(1, s.axis(.b));
        }

        // comptime only the shape
        {
            const s = comptime Shape.init(.{ .a = 5, .b = 6, .c = 7 }, .f32);
            try testing.expectEqual(3, s.rank());
            try testing.expectEqual(4 * 5 * 6 * 7, s.byteSize());
            try testing.expectEqual(1, s.axis(.b));
        }
    }

    pub fn outer(self: Shape, other: Shape) Shape {
        var res_shape = self;
        var batching_axes: u8 = 0;
        for (0..other.rank()) |ax| {
            if (other.tag(ax) != Shape.TagUnknown) {
                if (self.hasTag(other.tag(ax))) |batching_ax| {
                    stdx.debug.assert(batching_ax == batching_axes and batching_ax == ax, "outer expects batching dims to be the first dims in both tensors, got outer({f}, {f})", .{ self, other });
                    batching_axes += 1;
                    continue;
                }
            }

            res_shape = res_shape.appendDim(other.dim(ax), other.tag(ax));
        }
        return res_shape;
    }

    test "outer" {
        const TestCase = struct {
            left: Shape,
            right: Shape,
            expected: Shape,
        };

        inline for (&[_]TestCase{
            .{
                .left = .init(.{ .b = 2, .s = 4 }, .u8),
                .right = .init(.{ .b = 2, .hd = 15 }, .u8),
                .expected = .init(.{ .b = 2, .s = 4, .hd = 15 }, .u8),
            },
            .{
                .left = .init(.{ .b = 2, .d = 5, .s = 4 }, .u8),
                .right = .init(.{ .b = 2, .d = 5, .hd = 15 }, .u8),
                .expected = .init(.{ .b = 2, .d = 5, .s = 4, .hd = 15 }, .u8),
            },
            .{
                .left = .init(.{ .d = 5 }, .u8),
                .right = .init(.{ .hd = 15 }, .u8),
                .expected = .init(.{ .d = 5, .hd = 15 }, .u8),
            },
        }) |t| {
            try expectEqualShapes(t.expected, t.left.outer(t.right));
        }
    }

    pub fn iterator(self: Shape) MultiDimIterator {
        return .{
            .shape = self,
            .current_coords = @splat(0),
            .flat_index = 0,
        };
    }

    /// Generate the packed shape visible to PJRT
    pub fn packedShape(sh: Shape) Shape {
        const bit_size = sh.dtype().bitSizeOf();
        if (bit_size >= 8) return sh;

        const items_per_byte = @divExact(8, bit_size);
        var res: Shape = sh.setDim(-1, @divExact(sh.dim(-1), items_per_byte));
        res._dtype = .u8;
        return res;
    }

    test packedShape {
        const x: Shape = .init(.{ 4, 8 }, .u2);
        try expectEqualShapes(.init(.{ 4, 2 }, .u8), x.packedShape());
    }

    test "shape transformations preserve partition specs and clear unused slots" {
        var shape = Shape.init(.{ 2, 3, 4 }, .f32);
        shape._sharding = .{ .mesh = &test_mesh, .partition = Sharding.Partitioning.out_of_bound.set(0, .mesh_axis_0).set(1, .open).set(2, .mesh_axis_1) };
        for ([_]Shape{
            shape.insert(1, .{5}),
            shape.append(.{5}),
            shape.remove(1),
            shape.removeMany(.{ 0, 1 }),
            shape.transpose(.{ 2, 0, 1 }),
            shape.reshape(.{24}),
            shape.splitAxis(1, .{ 1, 3 }),
            shape.mergeAxis(.merged, .{ 0, 1 }),
            shape.withDefaultPartitioning(),
        }) |transformed| {
            try testing.expectEqual(&test_mesh, transformed._sharding.mesh);
        }
        const parts = shape._sharding.partition;
        try testing.expectEqual(parts.insert(1, .replicated), shape.insert(1, .{5})._sharding.partition);
        try testing.expectEqual(parts.insert(1, .replicated), shape.insertTag(1, 5, .new)._sharding.partition);
        try testing.expectEqual(parts.set(3, .replicated), shape.append(.{5})._sharding.partition);
        try testing.expectEqual(parts.set(3, .replicated), shape.appendDim(5, null)._sharding.partition);
        try testing.expectEqual(parts.orderedRemove(1), shape.remove(1)._sharding.partition);
        const removed = shape.removeMany(.{ 0, 1 });
        try testing.expectEqual(Sharding.Partitioning.out_of_bound.set(0, .mesh_axis_1), removed._sharding.partition);
        try testing.expectEqual(Sharding.PartitionSpec.replicated, removed.append(.{5}).partition(1));
        try testing.expectEqual(Sharding.Partitioning.out_of_bound.set(0, .mesh_axis_1).set(1, .mesh_axis_0).set(2, .open), shape.transpose(.{ 2, 0, 1 })._sharding.partition);
        try testing.expectEqual(Sharding.Partitioning.out_of_bound.set(0, .mesh_axis_0).set(1, .replicated).set(2, .replicated).set(3, .mesh_axis_1), shape.splitAxis(1, .{ 1, 3 })._sharding.partition);
        try testing.expectEqual(Sharding.Partitioning.replicated(3), shape.withDefaultPartitioning()._sharding.partition);
        try testing.expectEqual(Sharding.Partitioning.replicated(3), shape.withReplicatedPartitioning()._sharding.partition);
    }
};

/// Iterates over all coordinates of a shape, yielding the multi-dimensional
/// coordinates and the corresponding flat index for each element.
pub const MultiDimIterator = struct {
    shape: Shape,
    current_coords: [Shape.MAX_RANK]i64,
    flat_index: usize,

    pub const Item = struct {
        coords: [Shape.MAX_RANK]i64,
        rank: u4,
        flat_index: usize,
    };

    pub fn next(self: *MultiDimIterator) ?Item {
        if (self.flat_index >= self.shape.count()) {
            return null;
        }

        const rank = self.shape.rank();
        const item = Item{
            .coords = self.current_coords,
            .rank = rank,
            .flat_index = self.flat_index,
        };

        self.flat_index += 1;

        var i: usize = rank;
        while (i > 0) {
            i -= 1;
            self.current_coords[i] += 1;
            if (self.current_coords[i] < self.shape.dim(i)) {
                return item;
            }
            self.current_coords[i] = 0;
        }

        return item;
    }
};

test "MultiDimIterator / Scalar" {
    const shape = Shape.scalar(.f32);
    var iter = shape.iterator();
    const item = iter.next().?;

    try std.testing.expectEqual(0, item.rank);
    try std.testing.expectEqual(0, item.flat_index);
    try std.testing.expect(iter.next() == null);
}

test "MultiDimIterator / Empty" {
    const shape = Shape.init(.{ .x = 5, .y = 0, .z = 2 }, .f32);
    var iter = shape.iterator();

    try std.testing.expect(iter.next() == null);
}

test "MultiDimIterator / 1D shape" {
    const shape = Shape.init(.{5}, .f32);
    var iter = shape.iterator();
    var count: i64 = 0;

    while (iter.next()) |item| : (count += 1) {
        try std.testing.expectEqual(count, item.coords[0]);
    }
    try std.testing.expectEqual(5, count);
}

test "MultiDimIterator / 2D shape" {
    const shape = Shape.init(.{ .rows = 2, .cols = 3 }, .f32);
    var iter = shape.iterator();
    var items: std.ArrayList(MultiDimIterator.Item) = .empty;
    defer items.deinit(std.testing.allocator);

    while (iter.next()) |item| {
        try items.append(std.testing.allocator, item);
    }

    try std.testing.expectEqual(6, items.items.len);
    try std.testing.expectEqualSlices(i64, &.{ 0, 0 }, items.items[0].coords[0..2]);
    try std.testing.expectEqualSlices(i64, &.{ 0, 1 }, items.items[1].coords[0..2]);
    try std.testing.expectEqualSlices(i64, &.{ 0, 2 }, items.items[2].coords[0..2]);
    try std.testing.expectEqualSlices(i64, &.{ 1, 0 }, items.items[3].coords[0..2]);
    try std.testing.expectEqualSlices(i64, &.{ 1, 1 }, items.items[4].coords[0..2]);
    try std.testing.expectEqualSlices(i64, &.{ 1, 2 }, items.items[5].coords[0..2]);
    try std.testing.expectEqual(5, items.items[5].flat_index);
}

test "MultiDimIterator / 3D shape" {
    const shape = Shape.init(.{ .d = 2, .h = 2, .w = 2 }, .f32);
    var iter = shape.iterator();
    const expected_coords = [_][3]i64{
        .{ 0, 0, 0 },
        .{ 0, 0, 1 },
        .{ 0, 1, 0 },
        .{ 0, 1, 1 },
        .{ 1, 0, 0 },
        .{ 1, 0, 1 },
        .{ 1, 1, 0 },
        .{ 1, 1, 1 },
    };
    var count: usize = 0;

    while (iter.next()) |item| : (count += 1) {
        try std.testing.expectEqual(count, item.flat_index);
        try std.testing.expectEqualSlices(i64, &expected_coords[count], item.coords[0..3]);
    }

    try std.testing.expectEqual(8, count);
}

test "MultiDimIterator / Shape with dimension of size 1" {
    const shape = Shape.init(.{ .a = 2, .b = 1, .c = 3 }, .f32);
    var iter = shape.iterator();
    var count: usize = 0;

    while (iter.next()) |item| : (count += 1) {
        try std.testing.expectEqual(0, item.coords[1]);
    }
    try std.testing.expectEqual(6, count);
}

fn expectEqualShapes(expected: Shape, actual: Shape) error{TestExpectedEqual}!void {
    if (expected.eqlWithTags(actual)) return;

    std.debug.print("Expected {f}, got {f}", .{ expected, actual });
    return error.TestExpectedEqual;
}

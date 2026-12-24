const std = @import("std");

const arith = @import("mlir/dialects/arith");
const c = @import("c");
const mlir = @import("mlir");
const stdx = @import("stdx");

pub fn registerDialect(registry: *mlir.DialectRegistry) void {
    registry.registerDialect("xegpu");
}

/// Sentinel matching `mlir::ShapedType::kDynamic` (`INT64_MIN`) used in
/// `const_offsets`, `const_shape`, and `const_strides` arrays.
pub const kDynamic: i64 = std.math.minInt(i64);

/// One entry in a dynamic index list (offsets, shape, or strides).
pub const IndexArg = union(enum) {
    static: i64,
    dynamic: *const mlir.Value,
};

// =============================================================================
// Enums
// =============================================================================

/// Address space of the memory a `TensorDesc` or `fence` refers to.
pub const MemorySpace = enum(u32) {
    global = 0,
    slm = 3,
};

/// Cache policy hint for `prefetch`, `load`, and `store` operations.
pub const CachePolicy = enum(u32) {
    cached = 0,
    uncached = 1,
    streaming = 2,
    read_invalidate = 3,
    write_back = 4,
    write_through = 5,
};

/// Scope of `xegpu.fence`.
pub const FenceScope = enum(u32) {
    workgroup = 0,
    gpu = 1,
};

/// Direction of `xegpu.lane_shuffle`.
pub const LaneShuffleMode = enum(u32) {
    pack = 0,
    unpack = 1,
};

// =============================================================================
// Attributes
// =============================================================================

/// `#xegpu.memory_space`: Describe the location of data described by a
/// `TensorDesc`: Global device memory (`Global`) or Shared local memory (`SLM`).
pub const MemorySpaceAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPUMemorySpace;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "memory_space";

    pub const InitArgs = struct {
        value: MemorySpace,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUMemorySpaceAttrGet(ctx.ptr(), @backingInt(args.value));
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn value(self: *const Self) MemorySpace {
        return @fromBackingInt(@intCast(c.mlirXeGPUMemorySpaceAttrGetValue(self.ptr())));
    }
};

/// `#xegpu.cache_hint`: Describe the cache settings for prefetch/load/store operators
pub const CachePolicyAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPUCachePolicy;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "cache_hint";

    pub const InitArgs = struct {
        value: CachePolicy,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUCachePolicyAttrGet(ctx.ptr(), @backingInt(args.value));
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn value(self: *const Self) CachePolicy {
        return @fromBackingInt(@intCast(c.mlirXeGPUCachePolicyAttrGetValue(self.ptr())));
    }
};

/// `#xegpu.fence_scope`: Describes the scope of fence.
pub const FenceScopeAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPUFenceScope;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "fence_scope";

    pub const InitArgs = struct {
        value: FenceScope,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUFenceScopeAttrGet(ctx.ptr(), @backingInt(args.value));
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn value(self: *const Self) FenceScope {
        return @fromBackingInt(@intCast(c.mlirXeGPUFenceScopeAttrGetValue(self.ptr())));
    }
};

/// `#xegpu.lane_shuffle_mode`: Describes the direction of a lane shuffle.
pub const LaneShuffleModeAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPULaneShuffleMode;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "lane_shuffle_mode";

    pub const InitArgs = struct {
        value: LaneShuffleMode,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPULaneShuffleModeAttrGet(ctx.ptr(), @backingInt(args.value));
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn value(self: *const Self) LaneShuffleMode {
        return @fromBackingInt(@intCast(c.mlirXeGPULaneShuffleModeAttrGetValue(self.ptr())));
    }
};

/// `#xegpu.block_tdesc_attr`: a composite attribute for `TensorDescType`
pub const BlockTensorDescAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPUBlockTensorDesc;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "block_tdesc_attr";

    pub const InitArgs = struct {
        memory_space: MemorySpace = .global,
        array_length: i64 = 1,
        boundary_check: bool = true,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUBlockTensorDescAttrGet(
            ctx.ptr(),
            @backingInt(args.memory_space),
            args.array_length,
            args.boundary_check,
        );
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn memorySpace(self: *const Self) MemorySpace {
        return @fromBackingInt(@intCast(c.mlirXeGPUBlockTensorDescAttrGetMemorySpace(self.ptr())));
    }

    pub fn arrayLength(self: *const Self) i64 {
        return c.mlirXeGPUBlockTensorDescAttrGetArrayLength(self.ptr());
    }

    pub fn boundaryCheck(self: *const Self) bool {
        return c.mlirXeGPUBlockTensorDescAttrGetBoundaryCheck(self.ptr());
    }
};

/// Returns true if `attr` implements `xegpu::DistributeLayoutAttr`
/// (`LayoutAttr` or `SliceAttr`).
pub fn isDistributeLayoutAttr(attr: *const mlir.Attribute) bool {
    return c.mlirAttributeIsAXeGPUDistributeLayout(attr.ptr());
}

/// `#xegpu.layout`: Describes the data distribution to subgroups and work-items
/// for a tensor specified by the tensor descriptor.
pub const LayoutAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPULayout;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "layout";

    pub const InitArgs = struct {
        sg_layout: []const i32 = &.{},
        sg_data: []const i32 = &.{},
        inst_data: []const i32 = &.{},
        lane_layout: []const i32 = &.{},
        lane_data: []const i32 = &.{},
        order: []const i32 = &.{},
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPULayoutAttrGet(
            ctx.ptr(),
            if (args.sg_layout.len > 0) args.sg_layout.ptr else null,
            @intCast(args.sg_layout.len),
            if (args.sg_data.len > 0) args.sg_data.ptr else null,
            @intCast(args.sg_data.len),
            if (args.inst_data.len > 0) args.inst_data.ptr else null,
            @intCast(args.inst_data.len),
            if (args.lane_layout.len > 0) args.lane_layout.ptr else null,
            @intCast(args.lane_layout.len),
            if (args.lane_data.len > 0) args.lane_data.ptr else null,
            @intCast(args.lane_data.len),
            if (args.order.len > 0) args.order.ptr else null,
            @intCast(args.order.len),
        );
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn numSgLayout(self: *const Self) usize {
        return @intCast(c.mlirXeGPULayoutAttrGetNumSgLayout(self.ptr()));
    }

    pub fn sgLayout(self: *const Self, pos: usize) i32 {
        return c.mlirXeGPULayoutAttrGetSgLayout(self.ptr(), @intCast(pos));
    }

    pub fn numSgData(self: *const Self) usize {
        return @intCast(c.mlirXeGPULayoutAttrGetNumSgData(self.ptr()));
    }

    pub fn sgData(self: *const Self, pos: usize) i32 {
        return c.mlirXeGPULayoutAttrGetSgData(self.ptr(), @intCast(pos));
    }

    pub fn numInstData(self: *const Self) usize {
        return @intCast(c.mlirXeGPULayoutAttrGetNumInstData(self.ptr()));
    }

    pub fn instData(self: *const Self, pos: usize) i32 {
        return c.mlirXeGPULayoutAttrGetInstData(self.ptr(), @intCast(pos));
    }

    pub fn numLaneLayout(self: *const Self) usize {
        return @intCast(c.mlirXeGPULayoutAttrGetNumLaneLayout(self.ptr()));
    }

    pub fn laneLayout(self: *const Self, pos: usize) i32 {
        return c.mlirXeGPULayoutAttrGetLaneLayout(self.ptr(), @intCast(pos));
    }

    pub fn numLaneData(self: *const Self) usize {
        return @intCast(c.mlirXeGPULayoutAttrGetNumLaneData(self.ptr()));
    }

    pub fn laneData(self: *const Self, pos: usize) i32 {
        return c.mlirXeGPULayoutAttrGetLaneData(self.ptr(), @intCast(pos));
    }

    pub fn numOrder(self: *const Self) usize {
        return @intCast(c.mlirXeGPULayoutAttrGetNumOrder(self.ptr()));
    }

    pub fn order(self: *const Self, pos: usize) i32 {
        return c.mlirXeGPULayoutAttrGetOrder(self.ptr(), @intCast(pos));
    }
};

/// `#xegpu.slice`: Describes the data distribution and sharing among subgroups
/// or work-items.
pub const SliceAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPUSlice;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "slice";

    pub const InitArgs = struct {
        parent: *const mlir.Attribute,
        dims: []const i64,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUSliceAttrGet(
            ctx.ptr(),
            args.parent.ptr(),
            if (args.dims.len > 0) args.dims.ptr else null,
            @intCast(args.dims.len),
        );
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn parent(self: *const Self) *const mlir.Attribute {
        return @ptrCast(c.mlirXeGPUSliceAttrGetParent(self.ptr()).ptr.?);
    }

    pub fn numDims(self: *const Self) usize {
        return @intCast(c.mlirXeGPUSliceAttrGetNumDims(self.ptr()));
    }

    pub fn dim(self: *const Self, pos: usize) i64 {
        return c.mlirXeGPUSliceAttrGetDims(self.ptr(), @intCast(pos));
    }
};

/// `#xegpu.range`: Specifies a half-open range
pub const RangeAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPURange;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "range";

    pub const InitArgs = struct {
        start: i64,
        end: i64,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPURangeAttrGet(ctx.ptr(), args.start, args.end);
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn start(self: *const Self) i64 {
        return c.mlirXeGPURangeAttrGetStart(self.ptr());
    }

    pub fn end(self: *const Self) i64 {
        return c.mlirXeGPURangeAttrGetEnd(self.ptr());
    }
};

/// `#xegpu.mem_layout`: Specifies memory layouts with named attributes.
pub const MemLayoutAttr = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirAttribute);
    pub const isAFn = c.mlirAttributeIsAXeGPUMemLayout;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirAttributeEqual);
    pub const format = M.format(c.mlirAttributePrint);
    pub const isA = M.isA;
    pub const mnemonic = "mem_layout";

    pub const InitArgs = struct {
        attrs: *const mlir.Attribute,
    };

    pub const StrideBlockArgs = struct {
        stride: []const i64 = &.{},
        block: []const i64 = &.{},
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUMemLayoutAttrGet(ctx.ptr(), args.attrs.ptr());
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn getStrideBlock(ctx: *mlir.Context, args: StrideBlockArgs) mlir.Error!*const Self {
        var entries: stdx.BoundedArray(mlir.NamedAttribute, 2) = .empty;
        var stride_attrs: stdx.BoundedArray(*const mlir.Attribute, 16) = .empty;
        var block_attrs: stdx.BoundedArray(*const mlir.Attribute, 16) = .empty;
        if (args.stride.len > 0) {
            for (args.stride) |s| stride_attrs.appendAssumeCapacity(.int(ctx, .i64, s));
            entries.appendAssumeCapacity(.named(ctx, "stride", .array(ctx, stride_attrs.constSlice())));
        }
        if (args.block.len > 0) {
            for (args.block) |b| block_attrs.appendAssumeCapacity(.int(ctx, .i64, b));
            entries.appendAssumeCapacity(.named(ctx, "block", .array(ctx, block_attrs.constSlice())));
        }
        return get(ctx, .{ .attrs = .dict(ctx, entries.constSlice()) });
    }

    pub fn attribute(self: *const Self) *const mlir.Attribute {
        return @ptrCast(self);
    }

    pub fn attrs(self: *const Self) *const mlir.Attribute {
        return @ptrCast(c.mlirXeGPUMemLayoutAttrGetAttrs(self.ptr()).ptr.?);
    }
};

// =============================================================================
// Types
// =============================================================================

/// `!xegpu.tensor_desc`: TensorDesc describing regions of interested data.
pub const TensorDescType = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirType);
    pub const isAFn = c.mlirTypeIsAXeGPUTensorDesc;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirTypeEqual);
    pub const format = M.format(c.mlirTypePrint);
    pub const isA = M.isA;
    pub const mnemonic = "tensor_desc";

    pub const InitArgs = struct {
        shape: []const i64,
        elementType: *const mlir.Type,
        encoding: ?*const mlir.Attribute = null,
        layout: ?*const mlir.Attribute = null,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUTensorDescTypeGet(
            ctx.ptr(),
            if (args.shape.len > 0) args.shape.ptr else null,
            @intCast(args.shape.len),
            args.elementType.ptr(),
            if (args.encoding) |e| e.ptr() else .{ .ptr = null },
            if (args.layout) |l| l.ptr() else .{ .ptr = null },
        );
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn type_(self: *const Self) *const mlir.Type {
        return @ptrCast(self);
    }

    pub fn rank(self: *const Self) usize {
        return @intCast(c.mlirXeGPUTensorDescTypeGetRank(self.ptr()));
    }

    pub fn dimension(self: *const Self, pos: usize) i64 {
        return c.mlirXeGPUTensorDescTypeGetDimSize(self.ptr(), @intCast(pos));
    }

    pub fn elementType(self: *const Self) *const mlir.Type {
        return @ptrCast(c.mlirXeGPUTensorDescTypeGetElementType(self.ptr()).ptr.?);
    }

    pub fn encoding(self: *const Self) ?*const mlir.Attribute {
        const attr = c.mlirXeGPUTensorDescTypeGetEncoding(self.ptr());
        return @ptrCast(attr.ptr orelse return null);
    }

    pub fn layout(self: *const Self) ?*const mlir.Attribute {
        const attr = c.mlirXeGPUTensorDescTypeGetLayout(self.ptr());
        return @ptrCast(attr.ptr orelse return null);
    }
};

/// `!xegpu.nbarrier`: a custom XeGPU type representing a barrier.
pub const NbarrierType = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirType);
    pub const isAFn = c.mlirTypeIsAXeGPUNbarrier;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirTypeEqual);
    pub const format = M.format(c.mlirTypePrint);
    pub const isA = M.isA;
    pub const mnemonic = "nbarrier";

    pub const InitArgs = struct {};

    pub fn get(ctx: *mlir.Context, _: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUNbarrierTypeGet(ctx.ptr());
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn type_(self: *const Self) *const mlir.Type {
        return @ptrCast(self);
    }
};

/// `!xegpu.mem_desc`: MemDesc describing the data in SLM
pub const MemDescType = opaque {
    const Self = @This();
    const M = mlir.Methods(Self, c.MlirType);
    pub const isAFn = c.mlirTypeIsAXeGPUMemDesc;
    pub const ptr = M.ptr;
    pub const eql = M.eql(c.mlirTypeEqual);
    pub const format = M.format(c.mlirTypePrint);
    pub const isA = M.isA;
    pub const mnemonic = "mem_desc";

    pub const InitArgs = struct {
        shape: []const i64,
        elementType: *const mlir.Type,
        mem_layout: ?*const MemLayoutAttr = null,
    };

    pub fn get(ctx: *mlir.Context, args: InitArgs) mlir.Error!*const Self {
        const result = c.mlirXeGPUMemDescTypeGet(
            ctx.ptr(),
            if (args.shape.len > 0) args.shape.ptr else null,
            @intCast(args.shape.len),
            args.elementType.ptr(),
            if (args.mem_layout) |l| l.ptr() else .{ .ptr = null },
        );
        return @ptrCast(result.ptr orelse return error.InvalidMlir);
    }

    pub fn type_(self: *const Self) *const mlir.Type {
        return @ptrCast(self);
    }

    pub fn rank(self: *const Self) usize {
        return @intCast(c.mlirXeGPUMemDescTypeGetRank(self.ptr()));
    }

    pub fn dimension(self: *const Self, pos: usize) i64 {
        return c.mlirXeGPUMemDescTypeGetDimSize(self.ptr(), @intCast(pos));
    }

    pub fn elementType(self: *const Self) *const mlir.Type {
        return @ptrCast(c.mlirXeGPUMemDescTypeGetElementType(self.ptr()).ptr.?);
    }

    pub fn memLayout(self: *const Self) ?*const MemLayoutAttr {
        const attr = c.mlirXeGPUMemDescTypeGetMemLayout(self.ptr());
        return @ptrCast(attr.ptr orelse return null);
    }
};

// =============================================================================
// Free attribute and type helpers
// =============================================================================

pub fn memorySpaceAttr(ctx: *mlir.Context, value: MemorySpace) *const mlir.Attribute {
    return (MemorySpaceAttr.get(ctx, .{ .value = value }) catch unreachable).attribute();
}

pub fn cachePolicyAttr(ctx: *mlir.Context, value: CachePolicy) *const mlir.Attribute {
    return (CachePolicyAttr.get(ctx, .{ .value = value }) catch unreachable).attribute();
}

pub fn fenceScopeAttr(ctx: *mlir.Context, value: FenceScope) *const mlir.Attribute {
    return (FenceScopeAttr.get(ctx, .{ .value = value }) catch unreachable).attribute();
}

pub fn laneShuffleModeAttr(ctx: *mlir.Context, value: LaneShuffleMode) *const mlir.Attribute {
    return (LaneShuffleModeAttr.get(ctx, .{ .value = value }) catch unreachable).attribute();
}

pub fn blockTensorDescAttr(ctx: *mlir.Context, args: BlockTensorDescAttr.InitArgs) mlir.Error!*const mlir.Attribute {
    return (try BlockTensorDescAttr.get(ctx, args)).attribute();
}

pub fn layoutAttr(ctx: *mlir.Context, args: LayoutAttr.InitArgs) mlir.Error!*const mlir.Attribute {
    return (try LayoutAttr.get(ctx, args)).attribute();
}

pub fn sliceAttr(ctx: *mlir.Context, parent: *const mlir.Attribute, dims: []const i64) mlir.Error!*const mlir.Attribute {
    return (try SliceAttr.get(ctx, .{ .parent = parent, .dims = dims })).attribute();
}

pub fn rangeAttr(ctx: *mlir.Context, start: i64, end: i64) mlir.Error!*const mlir.Attribute {
    return (try RangeAttr.get(ctx, .{ .start = start, .end = end })).attribute();
}

pub fn memLayoutAttr(ctx: *mlir.Context, args: MemLayoutAttr.StrideBlockArgs) mlir.Error!*const mlir.Attribute {
    return (try MemLayoutAttr.getStrideBlock(ctx, args)).attribute();
}

pub fn tensorDescType(ctx: *mlir.Context, args: TensorDescType.InitArgs) mlir.Error!*const mlir.Type {
    return (try TensorDescType.get(ctx, args)).type_();
}

pub fn nbarrierType(ctx: *mlir.Context) *const mlir.Type {
    return (NbarrierType.get(ctx, .{}) catch unreachable).type_();
}

pub fn memDescType(ctx: *mlir.Context, args: MemDescType.InitArgs) mlir.Error!*const mlir.Type {
    return (try MemDescType.get(ctx, args)).type_();
}

// =============================================================================
// Internal helpers
// =============================================================================

const PackedIndexList = struct {
    dynamic: stdx.BoundedArray(*const mlir.Value, 16) = .empty,
    statics: stdx.BoundedArray(i64, 16) = .empty,
};

fn packIndexList(items: []const IndexArg) PackedIndexList {
    var out: PackedIndexList = .{};
    for (items) |item| {
        switch (item) {
            .static => |s| out.statics.appendAssumeCapacity(s),
            .dynamic => |v| {
                out.statics.appendAssumeCapacity(kDynamic);
                out.dynamic.appendAssumeCapacity(v);
            },
        }
    }
    return out;
}

fn appendCacheHints(
    ctx: *mlir.Context,
    attrs: anytype,
    l1_hint: ?CachePolicy,
    l2_hint: ?CachePolicy,
    l3_hint: ?CachePolicy,
) void {
    if (l1_hint) |h| attrs.appendAssumeCapacity(.named(ctx, "l1_hint", cachePolicyAttr(ctx, h)));
    if (l2_hint) |h| attrs.appendAssumeCapacity(.named(ctx, "l2_hint", cachePolicyAttr(ctx, h)));
    if (l3_hint) |h| attrs.appendAssumeCapacity(.named(ctx, "l3_hint", cachePolicyAttr(ctx, h)));
}

// =============================================================================
// Operations (all 21 operations of upstream XeGPU, sorted by mnemonic)
// =============================================================================

/// `xegpu.alloc_nbarrier`. It allocates a set of named barriers.
pub fn alloc_nbarrier(
    ctx: *mlir.Context,
    nbarrier_num: i64,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.alloc_nbarrier", .{
        .attributes = &.{
            .named(ctx, "nbarrier_num", .int(ctx, .i64, nbarrier_num)),
        },
        .location = location,
    });
}

pub const AtomicRmwOpts = struct {
    layout: ?*const mlir.Attribute = null,
};

/// `xegpu.atomic_rmw`. Atomic read-modify-write operation on the TensorDesc.
pub fn atomic_rmw(
    ctx: *mlir.Context,
    tensorDesc: *const mlir.Value,
    mask: *const mlir.Value,
    value: *const mlir.Value,
    result_type: *const mlir.Type,
    kind: arith.AtomicRMWKind,
    opts: AtomicRmwOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 2) = .empty;
    attrs.appendAssumeCapacity(.named(ctx, "kind", .int(ctx, .i64, @backingInt(kind))));
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));
    return mlir.Operation.make(ctx, "xegpu.atomic_rmw", .{
        .operands = .{ .flat = &.{ tensorDesc, mask, value } },
        .results = .{ .flat = &.{result_type} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const ConvertLayoutOpts = struct {
    input_layout: ?*const mlir.Attribute = null,
};

/// `xegpu.convert_layout`. Convert the layout of the input operand
pub fn convert_layout(
    ctx: *mlir.Context,
    source: *const mlir.Value,
    target_layout: *const mlir.Attribute,
    opts: ConvertLayoutOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 2) = .empty;
    if (opts.input_layout) |l| attrs.appendAssumeCapacity(.named(ctx, "input_layout", l));
    attrs.appendAssumeCapacity(.named(ctx, "target_layout", target_layout));
    return mlir.Operation.make(ctx, "xegpu.convert_layout", .{
        .operands = .{ .flat = &.{source} },
        .results = .{ .flat = &.{source.type_()} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

/// `xegpu.create_mem_desc`. Create a memory descriptor.
pub fn create_mem_desc(
    ctx: *mlir.Context,
    source: *const mlir.Value,
    mem_desc_type: *const mlir.Type,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.create_mem_desc", .{
        .operands = .{ .flat = &.{source} },
        .results = .{ .flat = &.{mem_desc_type} },
        .location = location,
    });
}

pub const CreateNdTdescOpts = struct {
    shape: []const IndexArg = &.{},
    strides: []const IndexArg = &.{},
};

/// `xegpu.create_nd_tdesc`. Create nd-tensor descriptor operation
pub fn create_nd_tdesc(
    ctx: *mlir.Context,
    source: *const mlir.Value,
    TensorDesc_type: *const mlir.Type,
    opts: CreateNdTdescOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    const shape = packIndexList(opts.shape);
    const strides = packIndexList(opts.strides);
    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 2) = .empty;
    if (opts.shape.len > 0) {
        attrs.appendAssumeCapacity(.named(ctx, "const_shape", .denseArray(ctx, .i64, shape.statics.constSlice())));
    }
    if (opts.strides.len > 0) {
        attrs.appendAssumeCapacity(.named(ctx, "const_strides", .denseArray(ctx, .i64, strides.statics.constSlice())));
    }
    return mlir.Operation.make(ctx, "xegpu.create_nd_tdesc", .{
        .operands = .{ .variadic = &.{
            &.{source},
            shape.dynamic.constSlice(),
            strides.dynamic.constSlice(),
        } },
        .results = .{ .flat = &.{TensorDesc_type} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const DpasOpts = struct {
    acc: ?*const mlir.Value = null,
    layout_a: ?*const mlir.Attribute = null,
    layout_b: ?*const mlir.Attribute = null,
    layout_cd: ?*const mlir.Attribute = null,
};

/// `xegpu.dpas`. It performs mma computation
pub fn dpas(
    ctx: *mlir.Context,
    lhs: *const mlir.Value,
    rhs: *const mlir.Value,
    result_type: *const mlir.Type,
    opts: DpasOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    var operands: stdx.BoundedArray(*const mlir.Value, 3) = .empty;
    operands.appendSliceAssumeCapacity(&.{ lhs, rhs });
    if (opts.acc) |a| operands.appendAssumeCapacity(a);

    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 3) = .empty;
    if (opts.layout_a) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_a", l));
    if (opts.layout_b) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_b", l));
    if (opts.layout_cd) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_cd", l));

    return mlir.Operation.make(ctx, "xegpu.dpas", .{
        .operands = .{ .flat = operands.constSlice() },
        .results = .{ .flat = &.{result_type} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const DpasMxOpts = struct {
    acc: ?*const mlir.Value = null,
    scale_a: ?*const mlir.Value = null,
    scale_b: ?*const mlir.Value = null,
    layout_a: ?*const mlir.Attribute = null,
    layout_b: ?*const mlir.Attribute = null,
    layout_cd: ?*const mlir.Attribute = null,
    layout_a_scale: ?*const mlir.Attribute = null,
    layout_b_scale: ?*const mlir.Attribute = null,
};

/// `xegpu.dpas_mx`. It performs scaled mma computation
pub fn dpas_mx(
    ctx: *mlir.Context,
    a: *const mlir.Value,
    b: *const mlir.Value,
    result_type: *const mlir.Type,
    opts: DpasMxOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    const acc_arr: [1]*const mlir.Value = if (opts.acc) |v| .{v} else undefined;
    const scale_a_arr: [1]*const mlir.Value = if (opts.scale_a) |v| .{v} else undefined;
    const scale_b_arr: [1]*const mlir.Value = if (opts.scale_b) |v| .{v} else undefined;

    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 5) = .empty;
    if (opts.layout_a) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_a", l));
    if (opts.layout_b) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_b", l));
    if (opts.layout_cd) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_cd", l));
    if (opts.layout_a_scale) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_a_scale", l));
    if (opts.layout_b_scale) |l| attrs.appendAssumeCapacity(.named(ctx, "layout_b_scale", l));

    return mlir.Operation.make(ctx, "xegpu.dpas_mx", .{
        .operands = .{ .variadic = &.{
            &.{a},
            &.{b},
            if (opts.acc != null) &acc_arr else &.{},
            if (opts.scale_a != null) &scale_a_arr else &.{},
            if (opts.scale_b != null) &scale_b_arr else &.{},
        } },
        .results = .{ .flat = &.{result_type} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

/// `xegpu.fence`. It synchronizes memory accesses.
pub fn fence(
    ctx: *mlir.Context,
    memory_kind: MemorySpace,
    fence_scope: FenceScope,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.fence", .{
        .attributes = &.{
            .named(ctx, "memory_kind", memorySpaceAttr(ctx, memory_kind)),
            .named(ctx, "fence_scope", fenceScopeAttr(ctx, fence_scope)),
        },
        .location = location,
    });
}

/// `xegpu.init_nbarrier`. It assigns a named barrier to the current thread.
pub fn init_nbarrier(
    ctx: *mlir.Context,
    nbarrier_id: *const mlir.Value,
    participant_thread_num: *const mlir.Value,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.init_nbarrier", .{
        .operands = .{ .flat = &.{ nbarrier_id, participant_thread_num } },
        .results = .{ .flat = &.{nbarrierType(ctx)} },
        .location = location,
    });
}

/// `xegpu.lane_shuffle`. Re-distributes a subgroup's fragments across its lanes.
pub fn lane_shuffle(
    ctx: *mlir.Context,
    source: *const mlir.Value,
    mode: LaneShuffleMode,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.lane_shuffle", .{
        .operands = .{ .flat = &.{source} },
        .results = .{ .flat = &.{source.type_()} },
        .attributes = &.{
            .named(ctx, "mode", laneShuffleModeAttr(ctx, mode)),
        },
        .location = location,
    });
}

pub const LoadOpts = struct {
    l1_hint: ?CachePolicy = null,
    l2_hint: ?CachePolicy = null,
    l3_hint: ?CachePolicy = null,
    layout: ?*const mlir.Attribute = null,
    contiguity: ?i64 = null,
};

/// `xegpu.load`. load a set of scattered data points from memory.
pub fn load(
    ctx: *mlir.Context,
    source: *const mlir.Value,
    offsets: *const mlir.Value,
    mask: *const mlir.Value,
    value_type: *const mlir.Type,
    opts: LoadOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 5) = .empty;
    appendCacheHints(ctx, &attrs, opts.l1_hint, opts.l2_hint, opts.l3_hint);
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));
    if (opts.contiguity) |n| attrs.appendAssumeCapacity(.named(ctx, "contiguity", .int(ctx, .i64, n)));
    return mlir.Operation.make(ctx, "xegpu.load", .{
        .operands = .{ .flat = &.{ source, offsets, mask } },
        .results = .{ .flat = &.{value_type} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const LoadMatrixOpts = struct {
    subgroup_block_io: bool = false,
    layout: ?*const mlir.Attribute = null,
};

/// `xegpu.load_matrix`. Loads a matrix block from SLM via a `MemDesc`.
pub fn load_matrix(
    ctx: *mlir.Context,
    mem_desc: *const mlir.Value,
    offsets: []const IndexArg,
    res_type: *const mlir.Type,
    opts: LoadMatrixOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    const packed_offsets = packIndexList(offsets);
    var operands: stdx.BoundedArray(*const mlir.Value, 17) = .empty;
    operands.appendAssumeCapacity(mem_desc);
    operands.appendSliceAssumeCapacity(packed_offsets.dynamic.constSlice());

    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 3) = .empty;
    attrs.appendAssumeCapacity(.named(ctx, "const_offsets", .denseArray(ctx, .i64, packed_offsets.statics.constSlice())));
    if (opts.subgroup_block_io) attrs.appendAssumeCapacity(.named(ctx, "subgroup_block_io", .unit(ctx)));
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));

    return mlir.Operation.make(ctx, "xegpu.load_matrix", .{
        .operands = .{ .flat = operands.constSlice() },
        .results = .{ .flat = &.{res_type} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const LoadNdOpts = struct {
    packed_: bool = false,
    transpose: []const i64 = &.{},
    l1_hint: ?CachePolicy = null,
    l2_hint: ?CachePolicy = null,
    l3_hint: ?CachePolicy = null,
    layout: ?*const mlir.Attribute = null,
};

/// `xegpu.load_nd`. loads a n-D block from memory (represented by TensorDesc)
/// to registers (represented by vector)
pub fn load_nd(
    ctx: *mlir.Context,
    TensorDesc: *const mlir.Value,
    offsets: []const IndexArg,
    value_type: *const mlir.Type,
    opts: LoadNdOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    const packed_offsets = packIndexList(offsets);
    var operands: stdx.BoundedArray(*const mlir.Value, 17) = .empty;
    operands.appendAssumeCapacity(TensorDesc);
    operands.appendSliceAssumeCapacity(packed_offsets.dynamic.constSlice());

    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 7) = .empty;
    attrs.appendAssumeCapacity(.named(ctx, "const_offsets", .denseArray(ctx, .i64, packed_offsets.statics.constSlice())));
    if (opts.packed_) attrs.appendAssumeCapacity(.named(ctx, "packed", .unit(ctx)));
    if (opts.transpose.len > 0) attrs.appendAssumeCapacity(.named(ctx, "transpose", .denseArray(ctx, .i64, opts.transpose)));
    appendCacheHints(ctx, &attrs, opts.l1_hint, opts.l2_hint, opts.l3_hint);
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));

    return mlir.Operation.make(ctx, "xegpu.load_nd", .{
        .operands = .{ .flat = operands.constSlice() },
        .results = .{ .flat = &.{value_type} },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

/// `xegpu.nbarrier_arrive`. It signals the arrival at the named barrier.
pub fn nbarrier_arrive(
    ctx: *mlir.Context,
    nbarrier: *const mlir.Value,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.nbarrier_arrive", .{
        .operands = .{ .flat = &.{nbarrier} },
        .location = location,
    });
}

/// `xegpu.nbarrier_wait`. It waits for a named barrier.
pub fn nbarrier_wait(
    ctx: *mlir.Context,
    nbarrier: *const mlir.Value,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.nbarrier_wait", .{
        .operands = .{ .flat = &.{nbarrier} },
        .location = location,
    });
}

pub const PrefetchOpts = struct {
    l1_hint: ?CachePolicy = null,
    l2_hint: ?CachePolicy = null,
    l3_hint: ?CachePolicy = null,
    offset_align_byte: ?i64 = null,
    layout: ?*const mlir.Attribute = null,
};

/// `xegpu.prefetch`. prefetches a set of scattered data points to cache
pub fn prefetch(
    ctx: *mlir.Context,
    source: *const mlir.Value,
    offsets: *const mlir.Value,
    opts: PrefetchOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 5) = .empty;
    appendCacheHints(ctx, &attrs, opts.l1_hint, opts.l2_hint, opts.l3_hint);
    if (opts.offset_align_byte) |a| attrs.appendAssumeCapacity(.named(ctx, "offset_align_byte", .int(ctx, .i64, a)));
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));
    return mlir.Operation.make(ctx, "xegpu.prefetch", .{
        .operands = .{ .flat = &.{ source, offsets } },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const PrefetchNdOpts = struct {
    l1_hint: ?CachePolicy = null,
    l2_hint: ?CachePolicy = null,
    l3_hint: ?CachePolicy = null,
    layout: ?*const mlir.Attribute = null,
};

/// `xegpu.prefetch_nd`. prefetches a n-D block to cache
pub fn prefetch_nd(
    ctx: *mlir.Context,
    TensorDesc: *const mlir.Value,
    offsets: []const IndexArg,
    opts: PrefetchNdOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    const packed_offsets = packIndexList(offsets);
    var operands: stdx.BoundedArray(*const mlir.Value, 17) = .empty;
    operands.appendAssumeCapacity(TensorDesc);
    operands.appendSliceAssumeCapacity(packed_offsets.dynamic.constSlice());

    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 5) = .empty;
    attrs.appendAssumeCapacity(.named(ctx, "const_offsets", .denseArray(ctx, .i64, packed_offsets.statics.constSlice())));
    appendCacheHints(ctx, &attrs, opts.l1_hint, opts.l2_hint, opts.l3_hint);
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));

    return mlir.Operation.make(ctx, "xegpu.prefetch_nd", .{
        .operands = .{ .flat = operands.constSlice() },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const StoreOpts = struct {
    l1_hint: ?CachePolicy = null,
    l2_hint: ?CachePolicy = null,
    l3_hint: ?CachePolicy = null,
    layout: ?*const mlir.Attribute = null,
    contiguity: ?i64 = null,
};

/// `xegpu.store`. store data to scattered memory locations.
pub fn store(
    ctx: *mlir.Context,
    value: *const mlir.Value,
    dest: *const mlir.Value,
    offsets: *const mlir.Value,
    mask: *const mlir.Value,
    opts: StoreOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 5) = .empty;
    appendCacheHints(ctx, &attrs, opts.l1_hint, opts.l2_hint, opts.l3_hint);
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));
    if (opts.contiguity) |n| attrs.appendAssumeCapacity(.named(ctx, "contiguity", .int(ctx, .i64, n)));
    return mlir.Operation.make(ctx, "xegpu.store", .{
        .operands = .{ .flat = &.{ value, dest, offsets, mask } },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const StoreMatrixOpts = struct {
    subgroup_block_io: bool = false,
    layout: ?*const mlir.Attribute = null,
};

/// `xegpu.store_matrix`. Stores a matrix block into SLM via a `MemDesc`.
pub fn store_matrix(
    ctx: *mlir.Context,
    data: *const mlir.Value,
    mem_desc: *const mlir.Value,
    offsets: []const IndexArg,
    opts: StoreMatrixOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    const packed_offsets = packIndexList(offsets);
    var operands: stdx.BoundedArray(*const mlir.Value, 18) = .empty;
    operands.appendSliceAssumeCapacity(&.{ data, mem_desc });
    operands.appendSliceAssumeCapacity(packed_offsets.dynamic.constSlice());

    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 3) = .empty;
    attrs.appendAssumeCapacity(.named(ctx, "const_offsets", .denseArray(ctx, .i64, packed_offsets.statics.constSlice())));
    if (opts.subgroup_block_io) attrs.appendAssumeCapacity(.named(ctx, "subgroup_block_io", .unit(ctx)));
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));

    return mlir.Operation.make(ctx, "xegpu.store_matrix", .{
        .operands = .{ .flat = operands.constSlice() },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

pub const StoreNdOpts = struct {
    l1_hint: ?CachePolicy = null,
    l2_hint: ?CachePolicy = null,
    l3_hint: ?CachePolicy = null,
    layout: ?*const mlir.Attribute = null,
};

/// `xegpu.store_nd`. stores a n-D block register region back to memory
pub fn store_nd(
    ctx: *mlir.Context,
    value: *const mlir.Value,
    TensorDesc: *const mlir.Value,
    offsets: []const IndexArg,
    opts: StoreNdOpts,
    location: *const mlir.Location,
) *mlir.Operation {
    const packed_offsets = packIndexList(offsets);
    var operands: stdx.BoundedArray(*const mlir.Value, 18) = .empty;
    operands.appendSliceAssumeCapacity(&.{ value, TensorDesc });
    operands.appendSliceAssumeCapacity(packed_offsets.dynamic.constSlice());

    var attrs: stdx.BoundedArray(mlir.NamedAttribute, 5) = .empty;
    attrs.appendAssumeCapacity(.named(ctx, "const_offsets", .denseArray(ctx, .i64, packed_offsets.statics.constSlice())));
    appendCacheHints(ctx, &attrs, opts.l1_hint, opts.l2_hint, opts.l3_hint);
    if (opts.layout) |l| attrs.appendAssumeCapacity(.named(ctx, "layout", l));

    return mlir.Operation.make(ctx, "xegpu.store_nd", .{
        .operands = .{ .flat = operands.constSlice() },
        .attributes = attrs.constSlice(),
        .location = location,
    });
}

/// `xegpu.truncf`. It performs floating point truncation from higher precision
/// to lower precision.
pub fn truncf(
    ctx: *mlir.Context,
    source: *const mlir.Value,
    result_type: *const mlir.Type,
    location: *const mlir.Location,
) *mlir.Operation {
    return mlir.Operation.make(ctx, "xegpu.truncf", .{
        .operands = .{ .flat = &.{source} },
        .results = .{ .flat = &.{result_type} },
        .location = location,
    });
}

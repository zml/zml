const std = @import("std");

const arith = @import("mlir/dialects/arith");
const c = @import("c");
const gpu = @import("mlir/dialects/gpu");
const memref = @import("mlir/dialects/memref");
const mlir = @import("mlir");
const xegpu = @import("mlir/dialects/xegpu");

const operation_names: []const []const u8 = &.{
    "xegpu.alloc_nbarrier",
    "xegpu.atomic_rmw",
    "xegpu.convert_layout",
    "xegpu.create_mem_desc",
    "xegpu.create_nd_tdesc",
    "xegpu.dpas",
    "xegpu.dpas_mx",
    "xegpu.fence",
    "xegpu.init_nbarrier",
    "xegpu.lane_shuffle",
    "xegpu.load",
    "xegpu.load_matrix",
    "xegpu.load_nd",
    "xegpu.nbarrier_arrive",
    "xegpu.nbarrier_wait",
    "xegpu.prefetch",
    "xegpu.prefetch_nd",
    "xegpu.store",
    "xegpu.store_matrix",
    "xegpu.store_nd",
    "xegpu.truncf",
};

fn testContext() !*mlir.Context {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    arith.registerDialect(registry);
    gpu.registerDialect(registry);
    memref.registerDialect(registry);
    xegpu.registerDialect(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();
    return ctx;
}

fn expectPrints(expected: []const u8, value: anytype) !void {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.print("{f}", .{value});
    try std.testing.expectEqualStrings(expected, w.buffered());
}

fn roundTripAttr(ctx: *mlir.Context, attr: *const mlir.Attribute) !void {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.print("{f}", .{attr});
    const parsed = try mlir.Attribute.parse(ctx, w.buffered());
    try std.testing.expect(attr.eql(parsed));
}

fn roundTripType(ctx: *mlir.Context, ty: *const mlir.Type) !void {
    var buf: [512]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.print("{f}", .{ty});
    const parsed = try mlir.Type.parse(ctx, w.buffered());
    try std.testing.expect(ty.eql(parsed));
}

test {
    @setEvalBranchQuota(100_000);
    std.testing.refAllDecls(xegpu);
    inline for (comptime std.meta.declarations(xegpu)) |decl| {
        const T = @field(xegpu, decl);
        if (@TypeOf(T) == type and @typeInfo(T) == .@"opaque") std.testing.refAllDecls(T);
    }
}

test "every bound operation is registered" {
    const ctx = try testContext();
    defer ctx.deinit();
    for (operation_names) |name| try std.testing.expect(ctx.isRegisteredOperation(name));
    try std.testing.expectEqual(@as(usize, @intCast(c.mlirXeGPUGetOperationCount(ctx.ptr()))), operation_names.len);
    try std.testing.expect(!ctx.allowUnregisteredDialects());
}

test "xegpu enum attributes round-trip through the C API" {
    const ctx = try testContext();
    defer ctx.deinit();

    inline for (@typeInfo(xegpu.MemorySpace).@"enum".field_names) |name| {
        const value: xegpu.MemorySpace = @field(xegpu.MemorySpace, name);
        const attr = try xegpu.MemorySpaceAttr.get(ctx, .{ .value = value });
        try std.testing.expectEqual(value, attr.value());
        try std.testing.expect(attr.attribute().isA(xegpu.MemorySpaceAttr) != null);
        try roundTripAttr(ctx, attr.attribute());
    }
    inline for (@typeInfo(xegpu.CachePolicy).@"enum".field_names) |name| {
        const value: xegpu.CachePolicy = @field(xegpu.CachePolicy, name);
        const attr = try xegpu.CachePolicyAttr.get(ctx, .{ .value = value });
        try std.testing.expectEqual(value, attr.value());
        try std.testing.expect(attr.attribute().isA(xegpu.CachePolicyAttr) != null);
        try roundTripAttr(ctx, attr.attribute());
    }
    inline for (@typeInfo(xegpu.FenceScope).@"enum".field_names) |name| {
        const value: xegpu.FenceScope = @field(xegpu.FenceScope, name);
        const attr = try xegpu.FenceScopeAttr.get(ctx, .{ .value = value });
        try std.testing.expectEqual(value, attr.value());
        try std.testing.expect(attr.attribute().isA(xegpu.FenceScopeAttr) != null);
        try roundTripAttr(ctx, attr.attribute());
    }
    inline for (@typeInfo(xegpu.LaneShuffleMode).@"enum".field_names) |name| {
        const value: xegpu.LaneShuffleMode = @field(xegpu.LaneShuffleMode, name);
        const attr = try xegpu.LaneShuffleModeAttr.get(ctx, .{ .value = value });
        try std.testing.expectEqual(value, attr.value());
        try std.testing.expect(attr.attribute().isA(xegpu.LaneShuffleModeAttr) != null);
        try roundTripAttr(ctx, attr.attribute());
    }
}

test "xegpu composite attributes and types round-trip" {
    const ctx = try testContext();
    defer ctx.deinit();

    const block_attr = try xegpu.BlockTensorDescAttr.get(ctx, .{
        .memory_space = .global,
        .array_length = 2,
        .boundary_check = false,
    });
    try std.testing.expectEqual(xegpu.MemorySpace.global, block_attr.memorySpace());
    try std.testing.expectEqual(@as(i64, 2), block_attr.arrayLength());
    try std.testing.expectEqual(false, block_attr.boundaryCheck());
    try roundTripAttr(ctx, block_attr.attribute());

    const layout = try xegpu.LayoutAttr.get(ctx, .{
        .sg_layout = &.{ 4, 8 },
        .sg_data = &.{ 16, 16 },
        .inst_data = &.{ 8, 16 },
        .lane_layout = &.{ 1, 16 },
        .lane_data = &.{ 1, 1 },
        .order = &.{ 1, 0 },
    });
    try std.testing.expect(xegpu.isDistributeLayoutAttr(layout.attribute()));
    try std.testing.expectEqual(@as(usize, 2), layout.numSgLayout());
    try std.testing.expectEqual(@as(i32, 4), layout.sgLayout(0));
    try std.testing.expectEqual(@as(i32, 16), layout.sgData(1));
    try std.testing.expectEqual(@as(i32, 8), layout.instData(0));
    try std.testing.expectEqual(@as(i32, 16), layout.laneLayout(1));
    try std.testing.expectEqual(@as(i32, 1), layout.laneData(0));
    try std.testing.expectEqual(@as(i32, 0), layout.order(1));
    try roundTripAttr(ctx, layout.attribute());

    const sliced = try xegpu.SliceAttr.get(ctx, .{
        .parent = layout.attribute(),
        .dims = &.{0},
    });
    try std.testing.expect(xegpu.isDistributeLayoutAttr(sliced.attribute()));
    try std.testing.expect(sliced.parent().eql(layout.attribute()));
    try std.testing.expectEqual(@as(usize, 1), sliced.numDims());
    try std.testing.expectEqual(@as(i64, 0), sliced.dim(0));
    try roundTripAttr(ctx, sliced.attribute());

    const range = try xegpu.RangeAttr.get(ctx, .{ .start = 2, .end = 4 });
    try std.testing.expectEqual(@as(i64, 2), range.start());
    try std.testing.expectEqual(@as(i64, 4), range.end());
    try expectPrints("#xegpu.range<[2 : i64, 4 : i64]>", range);
    try roundTripAttr(ctx, range.attribute());

    const mem_layout = try xegpu.MemLayoutAttr.getStrideBlock(ctx, .{
        .stride = &.{ 1, 32 },
        .block = &.{ 16, 16 },
    });
    try std.testing.expect(mem_layout.attribute().isA(xegpu.MemLayoutAttr) != null);
    try roundTripAttr(ctx, mem_layout.attribute());

    const tdesc = try xegpu.TensorDescType.get(ctx, .{
        .shape = &.{ 64, 128 },
        .elementType = .float(ctx, .f16),
        .encoding = block_attr.attribute(),
        .layout = layout.attribute(),
    });
    try std.testing.expectEqual(@as(usize, 2), tdesc.rank());
    try std.testing.expectEqual(@as(i64, 64), tdesc.dimension(0));
    try std.testing.expectEqual(@as(i64, 128), tdesc.dimension(1));
    try std.testing.expect(tdesc.elementType().eql(.float(ctx, .f16)));
    try std.testing.expect(tdesc.encoding().?.eql(block_attr.attribute()));
    try std.testing.expect(tdesc.layout().?.eql(layout.attribute()));
    try roundTripType(ctx, tdesc.type_());

    const nbar = try xegpu.NbarrierType.get(ctx, .{});
    try expectPrints("!xegpu.nbarrier", nbar);
    try roundTripType(ctx, nbar.type_());

    const mdesc = try xegpu.MemDescType.get(ctx, .{
        .shape = &.{ 32, 64 },
        .elementType = .float(ctx, .f16),
        .mem_layout = mem_layout,
    });
    try std.testing.expectEqual(@as(usize, 2), mdesc.rank());
    try std.testing.expectEqual(@as(i64, 32), mdesc.dimension(0));
    try std.testing.expectEqual(@as(i64, 64), mdesc.dimension(1));
    try std.testing.expect(mdesc.elementType().eql(.float(ctx, .f16)));
    try std.testing.expect(mdesc.memLayout().?.attribute().eql(mem_layout.attribute()));
    try roundTripType(ctx, mdesc.type_());
}

test "xegpu C API rejects invalid inputs" {
    const ctx = try testContext();
    defer ctx.deinit();
    const other = try testContext();
    defer other.deinit();

    const f16_ty: *const mlir.Type = .float(ctx, .f16);
    const other_f16_ty: *const mlir.Type = .float(other, .f16);
    const bogus_attr: *const mlir.Attribute = .int(ctx, .i64, 1);

    // Null context and invalid enum values.
    try std.testing.expect(c.mlirXeGPUNbarrierTypeGet(.{ .ptr = null }).ptr == null);
    try std.testing.expect(c.mlirXeGPUMemorySpaceAttrGet(.{ .ptr = null }, 0).ptr == null);
    try std.testing.expect(c.mlirXeGPUMemorySpaceAttrGet(ctx.ptr(), 99).ptr == null);
    try std.testing.expect(c.mlirXeGPUCachePolicyAttrGet(ctx.ptr(), 99).ptr == null);
    try std.testing.expect(c.mlirXeGPUFenceScopeAttrGet(ctx.ptr(), 99).ptr == null);
    try std.testing.expect(c.mlirXeGPULaneShuffleModeAttrGet(ctx.ptr(), 99).ptr == null);

    // BlockTensorDescAttr
    try std.testing.expectError(error.InvalidMlir, xegpu.BlockTensorDescAttr.get(ctx, .{ .array_length = 0 }));
    try std.testing.expectError(error.InvalidMlir, xegpu.BlockTensorDescAttr.get(ctx, .{ .array_length = -1 }));

    // LayoutAttr
    try std.testing.expectError(error.InvalidMlir, xegpu.LayoutAttr.get(ctx, .{ .sg_layout = &.{ 4, 8 } }));
    try std.testing.expectError(error.InvalidMlir, xegpu.LayoutAttr.get(ctx, .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{1} }));
    try std.testing.expectError(error.InvalidMlir, xegpu.LayoutAttr.get(ctx, .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 }, .order = &.{0} }));

    // SliceAttr
    const valid_layout = try xegpu.LayoutAttr.get(ctx, .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 } });
    const other_layout = try xegpu.LayoutAttr.get(other, .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 } });
    try std.testing.expectError(error.InvalidMlir, xegpu.SliceAttr.get(ctx, .{ .parent = bogus_attr, .dims = &.{0} }));
    try std.testing.expectError(error.InvalidMlir, xegpu.SliceAttr.get(ctx, .{ .parent = other_layout.attribute(), .dims = &.{0} }));
    try std.testing.expectError(error.InvalidMlir, xegpu.SliceAttr.get(ctx, .{ .parent = valid_layout.attribute(), .dims = &.{-1} }));
    try std.testing.expectError(error.InvalidMlir, xegpu.SliceAttr.get(ctx, .{ .parent = valid_layout.attribute(), .dims = &.{ 0, 0 } }));

    // RangeAttr
    try std.testing.expectError(error.InvalidMlir, xegpu.RangeAttr.get(ctx, .{ .start = 4, .end = 4 }));
    try std.testing.expectError(error.InvalidMlir, xegpu.RangeAttr.get(ctx, .{ .start = 5, .end = 2 }));

    // MemLayoutAttr
    try std.testing.expectError(error.InvalidMlir, xegpu.MemLayoutAttr.get(ctx, .{ .attrs = bogus_attr }));
    try std.testing.expectError(error.InvalidMlir, xegpu.MemLayoutAttr.get(ctx, .{ .attrs = .dict(other, &.{}) }));

    // TensorDescType
    const slm_enc = try xegpu.BlockTensorDescAttr.get(ctx, .{ .memory_space = .slm });
    const other_enc = try xegpu.BlockTensorDescAttr.get(other, .{});
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{}, .elementType = f16_ty }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ xegpu.kDynamic, 16 }, .elementType = f16_ty }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = .index(ctx) }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = other_f16_ty }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty, .encoding = bogus_attr }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty, .encoding = other_enc.attribute() }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty, .encoding = slm_enc.attribute() }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty, .layout = bogus_attr }));
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty, .layout = other_layout.attribute() }));
    const layout_1d = try xegpu.LayoutAttr.get(ctx, .{ .lane_layout = &.{16}, .lane_data = &.{1} });
    try std.testing.expectError(error.InvalidMlir, xegpu.TensorDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty, .layout = layout_1d.attribute() }));

    // MemDescType
    const other_mem_layout = try xegpu.MemLayoutAttr.getStrideBlock(other, .{ .stride = &.{ 1, 32 } });
    try std.testing.expectError(error.InvalidMlir, xegpu.MemDescType.get(ctx, .{ .shape = &.{}, .elementType = f16_ty }));
    try std.testing.expectError(error.InvalidMlir, xegpu.MemDescType.get(ctx, .{ .shape = &.{ -1, 16 }, .elementType = f16_ty }));
    try std.testing.expectError(error.InvalidMlir, xegpu.MemDescType.get(ctx, .{ .shape = &.{ xegpu.kDynamic, 16 }, .elementType = f16_ty }));
    try std.testing.expectError(error.InvalidMlir, xegpu.MemDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = .index(ctx) }));
    try std.testing.expectError(error.InvalidMlir, xegpu.MemDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = other_f16_ty }));
    try std.testing.expectError(error.InvalidMlir, xegpu.MemDescType.get(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty, .mem_layout = other_mem_layout }));
}

test "xegpu operations build and verify" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc: *const mlir.Location = .unknown(ctx);

    const f16_ty: *const mlir.Type = .float(ctx, .f16);
    const f32_ty: *const mlir.Type = .float(ctx, .f32);
    const i8_ty: *const mlir.Type = .int(ctx, .i8);
    const mem_a_ty = mlir.Type.memRef(f16_ty, &.{ 64, 64 }, null, null);
    const mem_c_ty = mlir.Type.memRef(f32_ty, &.{ 64, 64 }, null, null);
    const slm_ty = mlir.Type.memRef(i8_ty, &.{4096}, null, .int(ctx, .i64, 3));

    const block = mlir.Block.init(&.{ mem_a_ty, mem_a_ty, mem_c_ty, slm_ty }, &.{ loc, loc, loc, loc });

    const td_a_ty = try xegpu.tensorDescType(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f16_ty });
    const td_b_ty = try xegpu.tensorDescType(ctx, .{ .shape = &.{ 16, 16 }, .elementType = f16_ty });
    const td_c_ty = try xegpu.tensorDescType(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f32_ty });

    const td_a = xegpu.create_nd_tdesc(ctx, block.argument(0), td_a_ty, .{}, loc).appendTo(block).result(0);
    const td_b = xegpu.create_nd_tdesc(ctx, block.argument(1), td_b_ty, .{}, loc).appendTo(block).result(0);
    const td_c = xegpu.create_nd_tdesc(ctx, block.argument(2), td_c_ty, .{}, loc).appendTo(block).result(0);

    _ = xegpu.prefetch_nd(ctx, td_a, &.{ .{ .static = 0 }, .{ .static = 0 } }, .{ .l1_hint = .cached }, loc).appendTo(block);

    const va_ty = mlir.Type.vector(&.{8}, f16_ty);
    const vb_ty = mlir.Type.vector(&.{16}, f16_ty);
    const vc_ty = mlir.Type.vector(&.{8}, f32_ty);

    const va = xegpu.load_nd(ctx, td_a, &.{ .{ .static = 0 }, .{ .static = 0 } }, va_ty, .{}, loc).appendTo(block).result(0);
    const vb = xegpu.load_nd(ctx, td_b, &.{ .{ .static = 0 }, .{ .static = 0 } }, vb_ty, .{ .packed_ = true }, loc).appendTo(block).result(0);
    const vc0 = xegpu.load_nd(ctx, td_c, &.{ .{ .static = 0 }, .{ .static = 0 } }, vc_ty, .{}, loc).appendTo(block).result(0);
    const vd = xegpu.dpas(ctx, va, vb, vc_ty, .{ .acc = vc0 }, loc).appendTo(block).result(0);
    _ = xegpu.store_nd(ctx, vd, td_c, &.{ .{ .static = 0 }, .{ .static = 0 } }, .{ .l1_hint = .write_back }, loc).appendTo(block);

    _ = xegpu.fence(ctx, .slm, .workgroup, loc).appendTo(block);
    _ = xegpu.alloc_nbarrier(ctx, 1, loc).appendTo(block);
    const c0_i8 = arith.constant_int(ctx, 0, i8_ty, loc).appendTo(block).result(0);
    const c1_i8 = arith.constant_int(ctx, 1, i8_ty, loc).appendTo(block).result(0);
    const nbar = xegpu.init_nbarrier(ctx, c0_i8, c1_i8, loc).appendTo(block).result(0);
    _ = xegpu.nbarrier_arrive(ctx, nbar, loc).appendTo(block);
    _ = xegpu.nbarrier_wait(ctx, nbar, loc).appendTo(block);

    const mdesc_ty = try xegpu.memDescType(ctx, .{ .shape = &.{ 32, 32 }, .elementType = f32_ty });
    const mdesc = xegpu.create_mem_desc(ctx, block.argument(3), mdesc_ty, loc).appendTo(block).result(0);
    const mval = xegpu.load_matrix(ctx, mdesc, &.{ .{ .static = 0 }, .{ .static = 0 } }, f32_ty, .{}, loc).appendTo(block).result(0);
    _ = xegpu.store_matrix(ctx, mval, mdesc, &.{ .{ .static = 0 }, .{ .static = 0 } }, .{}, loc).appendTo(block);

    _ = xegpu.lane_shuffle(ctx, va, .pack, loc).appendTo(block);
    _ = gpu.return_(ctx, &.{}, loc).appendTo(block);

    try expectKernelVerifies(ctx, block, &.{ mem_a_ty, mem_a_ty, mem_c_ty, slm_ty });
}

test "xegpu scattered, layout and microscaling operations build and verify" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc: *const mlir.Location = .unknown(ctx);

    const i1_ty: *const mlir.Type = .int(ctx, .i1);
    const index_ty: *const mlir.Type = .index(ctx);
    const f16_ty: *const mlir.Type = .float(ctx, .f16);
    const f32_ty: *const mlir.Type = .float(ctx, .f32);
    const f8_ty: *const mlir.Type = .float(ctx, .f8e5m2);
    const scale_ty: *const mlir.Type = .float(ctx, .f8e8m0fnu);
    const args = [_]*const mlir.Type{
        mlir.Type.memRef(f16_ty, &.{256}, null, null),
        mlir.Type.vector(&.{8}, index_ty),
        mlir.Type.vector(&.{8}, i1_ty),
        mlir.Type.vector(&.{8}, f16_ty),
        mlir.Type.vector(&.{ 32, 64 }, f16_ty),
        mlir.Type.vector(&.{ 8, 16 }, i1_ty),
        mlir.Type.vector(&.{ 8, 16 }, f32_ty),
        .int(ctx, .i64),
        index_ty,
        index_ty,
        mlir.Type.vector(&.{16}, f16_ty),
        mlir.Type.vector(&.{ 8, 32 }, f8_ty),
        mlir.Type.vector(&.{ 32, 16 }, f8_ty),
        scale_ty,
    };
    var locs: [args.len]*const mlir.Location = @splat(loc);
    const block = mlir.Block.init(&args, &locs);
    const mem = block.argument(0);
    const offsets = block.argument(1);
    const mask = block.argument(2);
    const ptr = block.argument(7);
    const h = block.argument(8);
    const w = block.argument(9);

    const v8_ty = mlir.Type.vector(&.{8}, f16_ty);
    const v = xegpu.load(ctx, mem, offsets, mask, v8_ty, .{ .l1_hint = .cached, .contiguity = 4 }, loc).appendTo(block).result(0);
    _ = xegpu.store(ctx, v, mem, offsets, mask, .{ .l1_hint = .write_back }, loc).appendTo(block);
    _ = xegpu.prefetch(ctx, mem, offsets, .{ .l2_hint = .uncached }, loc).appendTo(block);

    const td_ty = try xegpu.tensorDescType(ctx, .{ .shape = &.{ 8, 16 }, .elementType = f32_ty });
    const td = xegpu.create_nd_tdesc(ctx, ptr, td_ty, .{
        .shape = &.{ .{ .dynamic = h }, .{ .dynamic = w } },
        .strides = &.{ .{ .dynamic = w }, .{ .static = 1 } },
    }, loc).appendTo(block).result(0);
    const tile_ty = mlir.Type.vector(&.{ 8, 16 }, f32_ty);
    _ = xegpu.load_nd(ctx, td, &.{ .{ .dynamic = h }, .{ .static = 0 } }, tile_ty, .{}, loc).appendTo(block);
    _ = xegpu.atomic_rmw(ctx, td, block.argument(5), block.argument(6), tile_ty, .addf, .{}, loc).appendTo(block);

    const input_layout = try xegpu.layoutAttr(ctx, .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 2, 1 } });
    const target_layout = try xegpu.layoutAttr(ctx, .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 } });
    _ = xegpu.convert_layout(ctx, block.argument(4), target_layout, .{ .input_layout = input_layout }, loc).appendTo(block);

    _ = xegpu.truncf(ctx, block.argument(10), mlir.Type.vector(&.{16}, f8_ty), loc).appendTo(block);
    _ = xegpu.dpas_mx(ctx, block.argument(11), block.argument(12), mlir.Type.vector(&.{ 8, 16 }, .float(ctx, .bf16)), .{
        .scale_a = block.argument(13),
        .scale_b = block.argument(13),
    }, loc).appendTo(block);
    _ = gpu.return_(ctx, &.{}, loc).appendTo(block);

    try expectKernelVerifies(ctx, block, &args);
}

fn expectKernelVerifies(ctx: *mlir.Context, block: *mlir.Block, args: []const *const mlir.Type) !void {
    const loc: *const mlir.Location = .unknown(ctx);
    const mod_body = mlir.Block.init(&.{}, &.{});
    _ = gpu.func(ctx, .{
        .name = "k",
        .args = args,
        .block = block,
        .location = loc,
    }).appendTo(mod_body);

    const top_module = mlir.Module.init(loc);
    defer top_module.deinit();
    _ = gpu.module(ctx, "kernels", mod_body, loc).appendTo(top_module.body());
    try std.testing.expect(top_module.operation().verify());
}

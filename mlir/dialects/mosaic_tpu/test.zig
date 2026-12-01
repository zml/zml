const std = @import("std");

const mlir = @import("mlir");
const mosaic_tpu = @import("mlir/dialects/mosaic_tpu");

const operation_names: []const []const u8 = &.{
    "tpu.all_reduce",
    "tpu.annotate",
    "tpu.assume_layout",
    "tpu.assume_multiple",
    "tpu.barrier",
    "tpu.bitcast",
    "tpu.bitcast_vreg",
    "tpu.broadcast_in_sublanes",
    "tpu.concatenate",
    "tpu.core_id",
    "tpu.create_mask",
    "tpu.delay",
    "tpu.device_id",
    "tpu.dynamic_gather",
    "tpu.dynamic_rotate",
    "tpu.enqueue_dma",
    "tpu.enqueue_indirect_dma",
    "tpu.erase_memref_layout",
    "tpu.extf",
    "tpu.fptosi",
    "tpu.fptoui",
    "tpu.iota",
    "tpu.load",
    "tpu.mask_cast",
    "tpu.matmul",
    "tpu.matmul_acc_lhs",
    "tpu.matmul_lhs_fifo",
    "tpu.matmul_pop",
    "tpu.matmul_pop_fifo",
    "tpu.matmul_push_rhs",
    "tpu.memref_bitcast",
    "tpu.memref_reshape",
    "tpu.memref_slice",
    "tpu.memref_squeeze",
    "tpu.pack_elementwise",
    "tpu.reciprocal",
    "tpu.reduce_index",
    "tpu.region",
    "tpu.reinterpret_cast",
    "tpu.reshape",
    "tpu.scan",
    "tpu.scan_count",
    "tpu.sem_alloc",
    "tpu.sem_barrier",
    "tpu.sem_read",
    "tpu.sem_signal",
    "tpu.sem_wait",
    "tpu.sitofp",
    "tpu.sort",
    "tpu.store",
    "tpu.strided_load",
    "tpu.strided_store",
    "tpu.subcore_id",
    "tpu.trace",
    "tpu.trace_start",
    "tpu.trace_stop",
    "tpu.transpose",
    "tpu.truncf",
    "tpu.uitofp",
    "tpu.unpack_elementwise",
    "tpu.vector_compress_store",
    "tpu.vector_expand_load",
    "tpu.vector_load",
    "tpu.vector_load_idx",
    "tpu.vector_store",
    "tpu.vector_store_idx",
    "tpu.wait_dma2",
    "tpu.wait_indirect_dma",
    "tpu.yield",
};

fn testContext() !*mlir.Context {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    mosaic_tpu.registerDialect(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();
    return ctx;
}

fn expectSegments(op: *const mlir.Operation, expected: []const i32) !void {
    const segments = op.attributeByName("operandSegmentSizes").?.isA(mlir.DenseArrayAttribute(.i32)).?;
    try std.testing.expectEqual(expected.len, segments.numElements());
    for (expected, 0..) |size, i| try std.testing.expectEqual(size, segments.element(i));
}

fn expectPrints(expected: []const u8, value: anytype) !void {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try w.print("{f}", .{value});
    try std.testing.expectEqualStrings(expected, w.buffered());
}

fn expectEnumAttr(comptime Attr: type, ctx: *mlir.Context) !void {
    const Enum = @FieldType(Attr.InitArgs, "value");
    inline for (@typeInfo(Enum).@"enum".field_names) |name| {
        const value: Enum = @field(Enum, name);
        const attr = try Attr.get(ctx, .{ .value = value });
        try std.testing.expectEqual(value, attr.value());
        try std.testing.expect(attr.attribute().isA(Attr) != null);
        try std.testing.expect(value.attribute(ctx).eql(attr.attribute()));
        try expectPrints("#tpu." ++ Attr.mnemonic ++ "<" ++ name ++ ">", attr);
    }
}

test {
    @setEvalBranchQuota(100_000);
    std.testing.refAllDecls(mosaic_tpu);
    inline for (comptime std.meta.declarations(mosaic_tpu)) |decl| {
        const T = @field(mosaic_tpu, decl);
        if (@TypeOf(T) == type and @typeInfo(T) == .@"opaque") std.testing.refAllDecls(T);
    }
}

test "DMA and semaphore wrappers satisfy current operand groups" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc = mlir.Location.unknown(ctx);
    const args = mlir.Block.init(&.{}, &.{});
    defer args.deinit();
    const source = args.addArgument(try mlir.Type.parse(ctx, "memref<8x128xbf16, #tpu.memory_space<hbm>>"), loc);
    const target = args.addArgument(try mlir.Type.parse(ctx, "memref<8x128xbf16, #tpu.memory_space<vmem>>"), loc);
    const dma_sem = args.addArgument(try mlir.Type.parse(ctx, "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>"), loc);
    const sem = args.addArgument(try mlir.Type.parse(ctx, "memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>"), loc);
    const amount = args.addArgument(.int(ctx, .i32), loc);

    const dma = mosaic_tpu.enqueue_dma(ctx, source, target, dma_sem, .{}, loc);
    defer dma.deinit();
    try expectSegments(dma, &.{ 1, 0, 1, 1, 0, 0, 0 });
    try std.testing.expect(dma.verify());
    const signal = mosaic_tpu.sem_signal(ctx, sem, amount, .{}, loc);
    defer signal.deinit();
    try expectSegments(signal, &.{ 1, 1, 0, 0, 0 });
    try std.testing.expect(signal.verify());

    const sc_sem = args.addArgument(try mlir.Type.parse(ctx, "memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem, sc_vector_subcore>>"), loc);
    const sc_dma_sem = args.addArgument(try mlir.Type.parse(ctx, "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem, sc_vector_subcore>>"), loc);
    const core = args.addArgument(.int(ctx, .i32), loc);
    const subcore = args.addArgument(.int(ctx, .i32), loc);
    const remote_signal = mosaic_tpu.sem_signal(ctx, sc_sem, amount, .{ .core_id = core, .subcore_id = subcore }, loc);
    defer remote_signal.deinit();
    try expectSegments(remote_signal, &.{ 1, 1, 0, 1, 1 });
    try std.testing.expect(remote_signal.operand(3).eql(subcore));
    const remote_dma = mosaic_tpu.enqueue_dma(ctx, source, target, sc_dma_sem, .{
        .source_semaphore = dma_sem,
        .core_id = core,
        .subcore_id = subcore,
    }, loc);
    defer remote_dma.deinit();
    try expectSegments(remote_dma, &.{ 1, 1, 1, 1, 0, 1, 1 });
    try std.testing.expect(remote_dma.operand(5).eql(subcore));
}

test "matmul and reinterpret cast satisfy current required properties" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc = mlir.Location.unknown(ctx);
    const args = mlir.Block.init(&.{}, &.{});
    defer args.deinit();
    const vector_type = mlir.Type.vector(&.{ 8, 8 }, .float(ctx, .f32));
    const lhs = args.addArgument(vector_type, loc);
    const rhs = args.addArgument(vector_type, loc);
    const acc = args.addArgument(vector_type, loc);
    const product = mosaic_tpu.matmul(ctx, lhs, rhs, acc, vector_type, .{}, loc);
    defer product.deinit();
    try std.testing.expect(product.verify());
    try std.testing.expect(!product.attributeByName("transpose_lhs_hint").?.isA(mlir.BoolAttribute).?.value());

    const ref_type = try mlir.Type.parse(ctx, "memref<8x8xf32, #tpu.memory_space<vmem>>");
    const ref = args.addArgument(ref_type, loc);
    const cast = mosaic_tpu.reinterpret_cast(ctx, ref, ref_type, loc);
    defer cast.deinit();
    try expectSegments(cast, &.{ 1, 0, 0, 0 });
    try std.testing.expect(cast.verify());
}

test "explicit MXU matmul and FIFO operations verify" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc = mlir.Location.unknown(ctx);
    const args = mlir.Block.init(&.{}, &.{});
    defer args.deinit();

    const rhs = args.addArgument(mlir.Type.vector(&.{ 256, 256 }, .float(ctx, .bf16)), loc);
    const lhs = args.addArgument(mlir.Type.vector(&.{ 16, 256 }, .float(ctx, .bf16)), loc);
    const out_ty = mlir.Type.vector(&.{ 16, 256 }, .float(ctx, .f32));

    const push = mosaic_tpu.matmul_push_rhs(ctx, rhs, 1, .{ .staging_register = 1, .transpose = true }, loc);
    defer push.deinit();
    try std.testing.expect(push.verify());
    try std.testing.expectEqual(@as(i32, 1), push.attributeByName("mxu_index").?.isA(mlir.IntegerAttribute).?.value(i32));
    try std.testing.expectEqual(@as(i32, 1), push.attributeByName("staging_register").?.isA(mlir.IntegerAttribute).?.value(i32));
    try std.testing.expect(push.attributeByName("transpose").?.isA(mlir.BoolAttribute).?.value());

    const acc_staged = mosaic_tpu.matmul_acc_lhs(ctx, 4, lhs, 1, .{ .load_staged_rhs = 1 }, loc);
    defer acc_staged.deinit();
    try std.testing.expect(acc_staged.verify());
    try std.testing.expectEqual(@as(i32, 4), acc_staged.attributeByName("acc").?.isA(mlir.IntegerAttribute).?.value(i32));
    try std.testing.expectEqual(@as(i32, 1), acc_staged.attributeByName("load_staged_rhs").?.isA(mlir.IntegerAttribute).?.value(i32));

    const acc_reuse = mosaic_tpu.matmul_acc_lhs(ctx, 4, lhs, 1, .{}, loc);
    defer acc_reuse.deinit();
    try std.testing.expect(acc_reuse.verify());
    try std.testing.expectEqual(@as(?*const mlir.Attribute, null), acc_reuse.attributeByName("load_staged_rhs"));

    const pop = mosaic_tpu.matmul_pop(ctx, 4, 1, out_ty, loc);
    defer pop.deinit();
    try std.testing.expect(pop.verify());

    const lhs_fifo = mosaic_tpu.matmul_lhs_fifo(ctx, lhs, 0, .{ .load_staged_rhs = 0 }, loc);
    defer lhs_fifo.deinit();
    try std.testing.expect(lhs_fifo.verify());

    const pop_fifo = mosaic_tpu.matmul_pop_fifo(ctx, 0, out_ty, loc);
    defer pop_fifo.deinit();
    try std.testing.expect(pop_fifo.verify());
}

test "pack_elementwise and unpack_elementwise verify" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc = mlir.Location.unknown(ctx);
    const args = mlir.Block.init(&.{}, &.{});
    defer args.deinit();

    // f32 <-> bf16
    const f32_vec_ty = mlir.Type.vector(&.{ 8, 128 }, .float(ctx, .f32));
    const i32_vec_ty = mlir.Type.vector(&.{ 8, 128 }, .int(ctx, .i32));
    const a = args.addArgument(f32_vec_ty, loc);
    const b = args.addArgument(f32_vec_ty, loc);

    const pack_bf16 = mosaic_tpu.pack_elementwise(ctx, &.{ a, b }, .float(ctx, .bf16), i32_vec_ty, loc);
    defer pack_bf16.deinit();
    try std.testing.expect(pack_bf16.verify());

    const unpack_bf16 = mosaic_tpu.unpack_elementwise(ctx, pack_bf16.result(0), .float(ctx, .bf16), 1, f32_vec_ty, loc);
    defer unpack_bf16.deinit();
    try std.testing.expect(unpack_bf16.verify());

    // i8 <-> i4
    const i8_vec_ty = mlir.Type.vector(&.{ 8, 128 }, .int(ctx, .i8));
    const lo = args.addArgument(i8_vec_ty, loc);
    const hi = args.addArgument(i8_vec_ty, loc);

    const pack_i4 = mosaic_tpu.pack_elementwise(ctx, &.{ lo, hi }, .int(ctx, .i4), i8_vec_ty, loc);
    defer pack_i4.deinit();
    try std.testing.expect(pack_i4.verify());

    const unpack_i4 = mosaic_tpu.unpack_elementwise(ctx, pack_i4.result(0), .int(ctx, .i4), 0, i8_vec_ty, loc);
    defer unpack_i4.deinit();
    try std.testing.expect(unpack_i4.verify());
}

test "indirect DMA wrappers build expected operands and attributes" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc = mlir.Location.unknown(ctx);
    const args = mlir.Block.init(&.{}, &.{});
    defer args.deinit();

    const hbm = args.addArgument(try mlir.Type.parse(ctx, "memref<64x128xf32, #tpu.memory_space<hbm>>"), loc);
    const vmem = args.addArgument(try mlir.Type.parse(ctx, "memref<8x128xf32, #tpu.memory_space<vmem>>"), loc);
    const offsets = args.addArgument(try mlir.Type.parse(ctx, "memref<8xi32, #tpu.memory_space<vmem>>"), loc);
    const dma_sem = args.addArgument(try mlir.Type.parse(ctx, "memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>"), loc);
    const filter = args.addArgument(.int(ctx, .i32), loc);

    const gather = mosaic_tpu.enqueue_indirect_dma(ctx, hbm, vmem, offsets, dma_sem, .{}, loc);
    defer gather.deinit();
    try std.testing.expectEqual(@as(usize, 4), gather.numOperands());
    try std.testing.expect(!gather.attributeByName("add").?.isA(mlir.BoolAttribute).?.value());

    const scatter = mosaic_tpu.enqueue_indirect_dma(ctx, vmem, hbm, offsets, dma_sem, .{ .offset_filter = filter, .add = true }, loc);
    defer scatter.deinit();
    try std.testing.expectEqual(@as(usize, 5), scatter.numOperands());
    try std.testing.expect(scatter.operand(4).eql(filter));
    try std.testing.expect(scatter.attributeByName("add").?.isA(mlir.BoolAttribute).?.value());

    const wait = mosaic_tpu.wait_indirect_dma(ctx, dma_sem, hbm, vmem, loc);
    defer wait.deinit();
    try std.testing.expectEqual(@as(usize, 3), wait.numOperands());
}

test "SparseCore gather/scatter, compress/expand, scan_count, dynamic_gather, and annotate verify" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc = mlir.Location.unknown(ctx);
    const args = mlir.Block.init(&.{}, &.{});
    defer args.deinit();

    const vmem = args.addArgument(try mlir.Type.parse(ctx, "memref<256xi32, #tpu.memory_space<vmem>>"), loc);
    const idx_vec = args.addArgument(mlir.Type.vector(&.{16}, .int(ctx, .i32)), loc);
    const val_vec = args.addArgument(mlir.Type.vector(&.{16}, .int(ctx, .i32)), loc);
    const mask_vec = args.addArgument(mlir.Type.vector(&.{16}, .int(ctx, .i1)), loc);
    const scalar_idx = args.addArgument(.index(ctx), loc);

    // vector_load_idx / vector_store_idx
    const load_idx = mosaic_tpu.vector_load_idx(ctx, vmem, &.{idx_vec}, val_vec.type_(), .{ .mask = mask_vec }, loc);
    defer load_idx.deinit();
    try expectSegments(load_idx, &.{ 1, 1, 1 });
    try std.testing.expect(load_idx.verify());

    const store_idx = mosaic_tpu.vector_store_idx(ctx, val_vec, vmem, &.{idx_vec}, .{ .mask = mask_vec, .add = true }, loc);
    defer store_idx.deinit();
    try expectSegments(store_idx, &.{ 1, 1, 1, 1 });
    try std.testing.expect(store_idx.attributeByName("add").?.isA(mlir.BoolAttribute).?.value());
    try std.testing.expect(store_idx.verify());

    // vector_compress_store / vector_expand_load
    const compress = mosaic_tpu.vector_compress_store(ctx, val_vec, vmem, &.{scalar_idx}, mask_vec, .{ .compress_dim = 0, .add = false }, loc);
    defer compress.deinit();
    try std.testing.expect(compress.verify());

    const expand = mosaic_tpu.vector_expand_load(ctx, vmem, &.{scalar_idx}, mask_vec, 0, val_vec.type_(), loc);
    defer expand.deinit();
    try std.testing.expect(expand.verify());

    // scan_count
    const sc = mosaic_tpu.scan_count(ctx, mask_vec, val_vec, mask_vec.type_(), val_vec.type_(), loc);
    defer sc.deinit();
    try std.testing.expectEqual(@as(usize, 2), sc.numResults());
    try std.testing.expect(sc.verify());

    // dynamic_gather (e.g. take_along_axis along dim 1)
    const src_2d = args.addArgument(mlir.Type.vector(&.{ 8, 128 }, .float(ctx, .f32)), loc);
    const idx_2d = args.addArgument(mlir.Type.vector(&.{ 8, 128 }, .int(ctx, .i32)), loc);
    const dg = mosaic_tpu.dynamic_gather(ctx, src_2d, idx_2d, &.{1}, src_2d.type_(), loc);
    defer dg.deinit();
    try std.testing.expect(dg.verify());

    // annotate
    const ann = mosaic_tpu.annotate(ctx, vmem, .{ .no_store = true, .no_bank_conflict = true }, loc);
    defer ann.deinit();
    try std.testing.expect(ann.verify());
    try std.testing.expect(ann.attributeByName("no_store").?.isA(mlir.BoolAttribute).?.value());
    try std.testing.expect(ann.attributeByName("no_bank_conflict").?.isA(mlir.BoolAttribute).?.value());

    // core_id / subcore_id (built detached, verified in context in dsl/mosaic_tpu/builder.zig)
    const cid = mosaic_tpu.core_id(ctx, loc);
    defer cid.deinit();
    try std.testing.expect(cid.result(0).type_().eql(.int(ctx, .i32)));

    const scid = mosaic_tpu.subcore_id(ctx, loc);
    defer scid.deinit();
    try std.testing.expect(scid.result(0).type_().eql(.int(ctx, .i32)));
}

test "legacy reduction extrema and scan axis preserve their semantics" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc = mlir.Location.unknown(ctx);
    const args = mlir.Block.init(&.{}, &.{});
    defer args.deinit();
    const float_type = mlir.Type.vector(&.{ 2, 8 }, .float(ctx, .f32));
    const int_type = mlir.Type.vector(&.{ 2, 8 }, .int(ctx, .i32));
    const floats = args.addArgument(float_type, loc);
    const integers = args.addArgument(int_type, loc);
    const mask = args.addArgument(mlir.Type.vector(&.{8}, .int(ctx, .i1)), loc);
    const float_min = mosaic_tpu.all_reduce(ctx, floats, 1, .min, float_type, loc);
    defer float_min.deinit();
    const int_max = mosaic_tpu.all_reduce(ctx, integers, 1, .max, int_type, loc);
    defer int_max.deinit();
    try std.testing.expect(float_min.attributeByName("kind").?.eql(try mlir.Attribute.parse(ctx, "#tpu.reduction_kind<minf>")));
    try std.testing.expect(int_max.attributeByName("kind").?.eql(try mlir.Attribute.parse(ctx, "#tpu.reduction_kind<maxsi>")));

    const int_scan = mosaic_tpu.scan(ctx, integers, .max, int_type, .{ .mask = mask }, loc);
    defer int_scan.deinit();
    try std.testing.expect(int_scan.verify());
    try std.testing.expect(int_scan.attributeByName("kind").?.eql(try mlir.Attribute.parse(ctx, "#tpu.reduction_kind<maxui>")));
    try std.testing.expectEqual(@as(i64, 1), int_scan.attributeByName("dimension").?.isA(mlir.IntegerAttribute).?.value(i64));
    const float_scan = mosaic_tpu.scan(ctx, floats, .min, float_type, .{}, loc);
    defer float_scan.deinit();
    try std.testing.expect(float_scan.attributeByName("kind").?.eql(try mlir.Attribute.parse(ctx, "#tpu.reduction_kind<minf>")));
}

test "tpu types are built through the C API" {
    const ctx = try mlir.Context.init(.{});
    defer ctx.deinit();

    const semaphore = try mosaic_tpu.SemaphoreType.get(ctx, .{});
    try std.testing.expect(mosaic_tpu.semaphoreType(ctx).isA(mosaic_tpu.SemaphoreType) != null);
    try std.testing.expect(mosaic_tpu.semaphoreType(ctx).isA(mosaic_tpu.DMASemaphoreType) == null);
    try expectPrints("!tpu.semaphore", semaphore);

    const dma_semaphore = try mosaic_tpu.DMASemaphoreType.get(ctx, .{});
    try std.testing.expect(mosaic_tpu.dmaSemaphoreType(ctx).isA(mosaic_tpu.DMASemaphoreType) != null);
    try expectPrints("!tpu.dma_semaphore", dma_semaphore);
}

test "tpu enum attributes are built through the C API" {
    const ctx = try mlir.Context.init(.{});
    defer ctx.deinit();

    try expectEnumAttr(mosaic_tpu.ReductionKindAttr, ctx);
    try expectEnumAttr(mosaic_tpu.ContractPrecisionAttr, ctx);
    try expectEnumAttr(mosaic_tpu.RoundingModeAttr, ctx);
    try expectEnumAttr(mosaic_tpu.CoreTypeAttr, ctx);
    try expectEnumAttr(mosaic_tpu.DimensionSemanticsAttr, ctx);
    try expectEnumAttr(mosaic_tpu.PipelineModeAttr, ctx);
    try expectEnumAttr(mosaic_tpu.RevisitModeAttr, ctx);
    try expectEnumAttr(mosaic_tpu.MemorySpaceAttr, ctx);

    const smem_tc = try mosaic_tpu.MemorySpaceAttr.get(ctx, .{ .value = .smem, .coreType = .sc_scalar_subcore });
    try std.testing.expectEqual(mosaic_tpu.MemorySpace.smem, smem_tc.value());
    try std.testing.expectEqual(mosaic_tpu.CoreType.sc_scalar_subcore, smem_tc.coreType().?);
    try expectPrints("#tpu.memory_space<smem, sc_scalar_subcore>", smem_tc);
    try std.testing.expectEqual(null, (try mosaic_tpu.MemorySpaceAttr.get(ctx, .{ .value = .hbm })).coreType());
    // The dialect verifier's pairing rules: no core type on hbm, no scalar subcore on vmem.
    try std.testing.expectError(error.InvalidMlir, mosaic_tpu.MemorySpaceAttr.get(ctx, .{ .value = .hbm, .coreType = .tc }));
    try std.testing.expectError(error.InvalidMlir, mosaic_tpu.MemorySpaceAttr.get(ctx, .{ .value = .vmem, .coreType = .sc_scalar_subcore }));
}

test "tpu array attributes are built through the C API" {
    const ctx = try mlir.Context.init(.{});
    defer ctx.deinit();

    const window = try mosaic_tpu.ElementWindowAttr.get(ctx, .{ .padLow = &.{ 0, 2 }, .padHigh = &.{ 1, 3 } });
    try std.testing.expectEqual(2, window.numPadLow());
    try std.testing.expectEqual(2, window.padLow(1));
    try std.testing.expectEqual(2, window.numPadHigh());
    try std.testing.expectEqual(3, window.padHigh(1));
    try expectPrints("#tpu.element_window<[0, 2], [1, 3]>", window);
    try std.testing.expect(mosaic_tpu.elementWindowAttr(ctx, &.{ 0, 2 }, &.{ 1, 3 }).eql(window.attribute()));

    const dims = mosaic_tpu.dotDimensionNumbersAttr(ctx, &.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{});
    try expectPrints("#tpu.dot_dimension_numbers<[1], [0], [0], [1], [0, 0, 1, 1], [], []>", dims);

    const batched = try mosaic_tpu.DotDimensionNumbersAttr.get(ctx, .{
        .lhsContractingDims = &.{2},
        .rhsContractingDims = &.{1},
        .lhsNonContractingDims = &.{1},
        .outputDimOrder = &.{ 0, 0, 0, 1 },
        .lhsBatchDims = &.{0},
        .rhsBatchDims = &.{0},
    });
    try std.testing.expectEqual(0, batched.numRhsNonContractingDims());
    try std.testing.expectEqual(4, batched.numOutputDimOrder());
    try std.testing.expectEqual(1, batched.outputDimOrder(3));
    try std.testing.expectEqual(0, batched.rhsBatchDims(0));
    try expectPrints("#tpu.dot_dimension_numbers<[2], [1], [1], [], [0, 0, 0, 1], [0], [0]>", batched);
}

test "kernel attributes carry their tpu names" {
    const ctx = try mlir.Context.init(.{});
    defer ctx.deinit();

    const core_type = mosaic_tpu.coreTypeNamedAttr(ctx, .sc_vector_subcore);
    try std.testing.expectEqualStrings("tpu.core_type", core_type.name().str());
    try std.testing.expect(core_type.attribute().eql(mosaic_tpu.CoreType.sc_vector_subcore.attribute(ctx)));
    const semantics = mosaic_tpu.dimensionSemanticsNamedAttr(ctx, .arbitrary);
    try std.testing.expectEqualStrings("tpu.dimension_semantics", semantics.name().str());
    try std.testing.expect(semantics.attribute().eql(mosaic_tpu.DimensionSemantics.arbitrary.attribute(ctx)));
}

test "every bound operation is registered" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    mosaic_tpu.registerDialect(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();
    for (operation_names) |name| try std.testing.expect(ctx.isRegisteredOperation(name));
    try std.testing.expect(!ctx.allowUnregisteredDialects());
}

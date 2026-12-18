const std = @import("std");

const mlir = @import("mlir");
const stablehlo = @import("mlir/dialects/stablehlo");

const operation_names: []const []const u8 = &.{
    "stablehlo.abs",
    "stablehlo.add",
    "stablehlo.after_all",
    "stablehlo.all_reduce",
    "stablehlo.and",
    "stablehlo.atan2",
    "stablehlo.bitcast_convert",
    "stablehlo.broadcast_in_dim",
    "stablehlo.cbrt",
    "stablehlo.ceil",
    "stablehlo.cholesky",
    "stablehlo.clamp",
    "stablehlo.compare",
    "stablehlo.complex",
    "stablehlo.composite",
    "stablehlo.concatenate",
    "stablehlo.constant",
    "stablehlo.convert",
    "stablehlo.convolution",
    "stablehlo.cosine",
    "stablehlo.count_leading_zeros",
    "stablehlo.custom_call",
    "stablehlo.divide",
    "stablehlo.dot_general",
    "stablehlo.dynamic_slice",
    "stablehlo.dynamic_update_slice",
    "stablehlo.exponential",
    "stablehlo.exponential_minus_one",
    "stablehlo.fft",
    "stablehlo.floor",
    "stablehlo.gather",
    "stablehlo.get_tuple_element",
    "stablehlo.if",
    "stablehlo.imag",
    "stablehlo.iota",
    "stablehlo.is_finite",
    "stablehlo.log",
    "stablehlo.log_plus_one",
    "stablehlo.logistic",
    "stablehlo.maximum",
    "stablehlo.minimum",
    "stablehlo.multiply",
    "stablehlo.negate",
    "stablehlo.not",
    "stablehlo.optimization_barrier",
    "stablehlo.or",
    "stablehlo.pad",
    "stablehlo.partition_id",
    "stablehlo.popcnt",
    "stablehlo.power",
    "stablehlo.real",
    "stablehlo.recv",
    "stablehlo.reduce",
    "stablehlo.reduce_precision",
    "stablehlo.reduce_window",
    "stablehlo.remainder",
    "stablehlo.reshape",
    "stablehlo.return",
    "stablehlo.reverse",
    "stablehlo.rng",
    "stablehlo.rng_bit_generator",
    "stablehlo.round_nearest_afz",
    "stablehlo.round_nearest_even",
    "stablehlo.rsqrt",
    "stablehlo.scatter",
    "stablehlo.select",
    "stablehlo.send",
    "stablehlo.shift_left",
    "stablehlo.shift_right_arithmetic",
    "stablehlo.shift_right_logical",
    "stablehlo.sign",
    "stablehlo.sine",
    "stablehlo.slice",
    "stablehlo.sort",
    "stablehlo.sqrt",
    "stablehlo.subtract",
    "stablehlo.tanh",
    "stablehlo.transpose",
    "stablehlo.triangular_solve",
    "stablehlo.tuple",
    "stablehlo.while",
    "stablehlo.xor",
};

test {
    @setEvalBranchQuota(100_000);
    std.testing.refAllDecls(stablehlo);
    inline for (comptime std.meta.declarations(stablehlo)) |decl| {
        const T = @field(stablehlo, decl);
        if (@TypeOf(T) == type and @typeInfo(T) == .@"opaque") std.testing.refAllDecls(T);
    }
}

fn testContext() !*mlir.Context {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    stablehlo.registerDialect(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();
    return ctx;
}

test "every bound operation is registered" {
    const ctx = try testContext();
    defer ctx.deinit();
    for (operation_names) |name| try std.testing.expect(ctx.isRegisteredOperation(name));
    try std.testing.expect(!ctx.allowUnregisteredDialects());
}

test "DotAlgorithmAttr round-trips and exposes all fields" {
    const ctx = try testContext();
    defer ctx.deinit();

    const tf32 = mlir.Type.float(ctx, .tf32);
    const f32_t = mlir.Type.float(ctx, .f32);
    const f8e4m3fn = mlir.Type.float(ctx, .f8e4m3fn);
    const f8e5m2 = mlir.Type.float(ctx, .f8e5m2);

    const cases = [_]struct {
        args: stablehlo.DotAlgorithmAttr.InitArgs,
        ir: []const u8,
    }{
        .{
            .args = .{
                .lhs_precision_type = tf32,
                .rhs_precision_type = tf32,
                .accumulation_type = f32_t,
                .lhs_component_count = 1,
                .rhs_component_count = 1,
                .num_primitive_operations = 3,
                .allow_imprecise_accumulation = false,
            },
            .ir =
            \\#stablehlo.dot_algorithm<lhs_precision_type = tf32, rhs_precision_type = tf32,
            \\  accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1,
            \\  num_primitive_operations = 3, allow_imprecise_accumulation = false>
            ,
        },
        .{
            .args = .{
                .lhs_precision_type = f8e4m3fn,
                .rhs_precision_type = f8e5m2,
                .accumulation_type = f32_t,
                .lhs_component_count = 1,
                .rhs_component_count = 1,
                .num_primitive_operations = 1,
                .allow_imprecise_accumulation = true,
            },
            .ir =
            \\#stablehlo.dot_algorithm<lhs_precision_type = f8E4M3FN, rhs_precision_type = f8E5M2,
            \\  accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1,
            \\  num_primitive_operations = 1, allow_imprecise_accumulation = true>
            ,
        },
    };
    for (cases) |case| {
        const attr = stablehlo.DotAlgorithmAttr.get(ctx, case.args);
        const expected = try mlir.Attribute.parse(ctx, case.ir);
        try std.testing.expect(attr.attribute().eql(expected));
        try std.testing.expect(stablehlo.dotAlgorithmAttr(ctx, case.args).eql(expected));
        const printed = try std.fmt.allocPrint(std.testing.allocator, "{f}", .{attr});
        defer std.testing.allocator.free(printed);
        try std.testing.expect(attr.attribute().eql(try mlir.Attribute.parse(ctx, printed)));

        const round_tripped = expected.isA(stablehlo.DotAlgorithmAttr).?;
        try std.testing.expect(attr.eql(round_tripped));
        try std.testing.expect(round_tripped.lhsPrecisionType().eql(case.args.lhs_precision_type));
        try std.testing.expect(round_tripped.rhsPrecisionType().eql(case.args.rhs_precision_type));
        try std.testing.expect(round_tripped.accumulationType().eql(case.args.accumulation_type));
        try std.testing.expectEqual(case.args.lhs_component_count, round_tripped.lhsComponentCount());
        try std.testing.expectEqual(case.args.rhs_component_count, round_tripped.rhsComponentCount());
        try std.testing.expectEqual(case.args.num_primitive_operations, round_tripped.numPrimitiveOperations());
        try std.testing.expectEqual(case.args.allow_imprecise_accumulation, round_tripped.allowImpreciseAccumulation());
    }
}

test "dot_general matches StableHLO attributes" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc: *const mlir.Location = .unknown(ctx);
    const bf16 = mlir.Type.float(ctx, .bf16);
    const f32_t = mlir.Type.float(ctx, .f32);
    const block = mlir.Block.init(&.{ .rankedTensor(&.{ 2, 3 }, bf16), .rankedTensor(&.{ 3, 4 }, bf16) }, &.{ loc, loc });
    defer block.deinit();

    const result_type = mlir.Type.rankedTensor(&.{ 2, 4 }, bf16);
    const dims: stablehlo.DotDimensionNumbersAttr.InitArgs = .{
        .lhs_batching_dimensions = &.{},
        .rhs_batching_dimensions = &.{},
        .lhs_contracting_dimensions = &.{1},
        .rhs_contracting_dimensions = &.{0},
    };
    const algorithm: stablehlo.DotAlgorithmAttr.InitArgs = .{
        .lhs_precision_type = bf16,
        .rhs_precision_type = bf16,
        .accumulation_type = f32_t,
        .lhs_component_count = 1,
        .rhs_component_count = 1,
        .num_primitive_operations = 1,
        .allow_imprecise_accumulation = false,
    };
    const expected_algorithm = try mlir.Attribute.parse(ctx,
        \\#stablehlo.dot_algorithm<lhs_precision_type = bf16, rhs_precision_type = bf16,
        \\  accumulation_type = f32, lhs_component_count = 1, rhs_component_count = 1,
        \\  num_primitive_operations = 1, allow_imprecise_accumulation = false>
    );
    const cases = [_]stablehlo.DotGeneralOpts{
        .{},
        .{ .precision_config = .{ .HIGH, .HIGHEST } },
        .{ .algorithm = algorithm },
        .{ .precision_config = .{ .DEFAULT, .DEFAULT }, .algorithm = algorithm },
    };
    for (cases) |opts| {
        const dot = stablehlo.dot_general(ctx, block.argument(0), block.argument(1), result_type, dims, opts, loc).appendTo(block);
        try std.testing.expect(dot.verify());
        try std.testing.expect(dot.result(0).type_().eql(result_type));
        if (opts.precision_config) |precision_config| {
            const expected_precision = mlir.Attribute.array(ctx, &.{
                stablehlo.precisionAttr(ctx, precision_config[0]),
                stablehlo.precisionAttr(ctx, precision_config[1]),
            });
            try std.testing.expect(dot.attributeByName("precision_config").?.eql(expected_precision));
        } else {
            try std.testing.expect(dot.attributeByName("precision_config") == null);
        }
        if (opts.algorithm != null) {
            try std.testing.expect(dot.attributeByName("algorithm").?.eql(expected_algorithm));
        } else {
            try std.testing.expect(dot.attributeByName("algorithm") == null);
        }
    }
}

test "after_all, send, and recv build verified host transfer operations" {
    const ctx = try testContext();
    defer ctx.deinit();
    const loc: *const mlir.Location = .unknown(ctx);
    const u32_t = mlir.Type.int(ctx, .u32);
    const f32_t = mlir.Type.float(ctx, .f32);
    const in_t = mlir.Type.rankedTensor(&.{ 4, 8 }, u32_t);
    const out_t = mlir.Type.rankedTensor(&.{ 4, 16 }, f32_t);
    const token_t = stablehlo.tokenType(ctx);

    const block = mlir.Block.init(&.{in_t}, &.{loc});
    defer block.deinit();

    const t0 = stablehlo.afterAll(ctx, &.{}, loc).appendTo(block);
    try std.testing.expect(t0.verify());
    try std.testing.expect(t0.result(0).type_().eql(token_t));

    const send_op = stablehlo.send(
        ctx,
        &.{block.argument(0)},
        t0.result(0),
        stablehlo.channelHandleAttr(ctx, 1, .device_to_host),
        true,
        loc,
    ).appendTo(block);
    try std.testing.expect(send_op.verify());
    try std.testing.expect(send_op.result(0).type_().eql(token_t));

    const t1 = stablehlo.afterAll(ctx, &.{}, loc).appendTo(block);
    const recv_op = stablehlo.recv(
        ctx,
        t1.result(0),
        &.{out_t},
        stablehlo.channelHandleAttr(ctx, 2, .host_to_device),
        true,
        loc,
    ).appendTo(block);
    try std.testing.expect(recv_op.verify());
    try std.testing.expect(recv_op.result(0).type_().eql(out_t));
    try std.testing.expect(recv_op.result(1).type_().eql(token_t));

    const joined = stablehlo.afterAll(ctx, &.{ send_op.result(0), recv_op.result(1) }, loc).appendTo(block);
    try std.testing.expect(joined.verify());
    try std.testing.expect(joined.result(0).type_().eql(token_t));
}

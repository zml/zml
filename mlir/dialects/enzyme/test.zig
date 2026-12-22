const std = @import("std");

const enzyme = @import("mlir/dialects/enzyme");
const func = @import("mlir/dialects/func");
const mlir = @import("mlir");
const shardy = @import("mlir/dialects/shardy");
const stablehlo = @import("mlir/dialects/stablehlo");

test {
    std.testing.refAllDecls(enzyme);
}

fn initContext() !*mlir.Context {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();

    func.registerDialect(registry);
    stablehlo.registerDialect(registry);
    shardy.registerDialect(registry);
    enzyme.registerDialect(registry);
    enzyme.registerStablehloExtensions(registry);
    mlir.registerPasses("Transforms");
    enzyme.registerPasses();

    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();
    return ctx;
}

fn runAndVerify(ctx: *mlir.Context, source: []const u8, check_vhlo: bool) ![]u8 {
    const module = try mlir.Module.parse(ctx, source);
    defer module.deinit();

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    const opm = pm.asOpPassManager();
    try opm.addPipeline("canonicalize");
    try enzyme.addStablehloGradientPipeline(opm);
    try opm.addPipeline("canonicalize");
    try opm.addPipeline("cse");
    try pm.runOnOp(module.operation());

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    errdefer out.deinit();
    try out.writer.print("{f}", .{module.operation()});
    const ir = out.written();

    for ([_][]const u8{ "enzyme.", "arith.", "chlo.", "complex." }) |forbidden| {
        try std.testing.expect(std.mem.find(u8, ir, forbidden) == null);
    }

    if (check_vhlo) {
        const cloned = mlir.Module.fromOperation(module.operation().clone()).?;
        defer cloned.deinit();
        var bytecode: std.Io.Writer.Allocating = .init(std.testing.allocator);
        defer bytecode.deinit();
        try stablehlo.serializePortableArtifact2(cloned, stablehlo.currentVersion(), &bytecode.writer);
        try std.testing.expect(bytecode.written().len > 0);
    }

    return out.toOwnedSlice();
}

test "reverse-mode AD (multiply and linear layer)" {
    const ctx = try initContext();
    defer ctx.deinit();

    const ir1 = try runAndVerify(ctx,
        \\func.func @sq(%x: tensor<4xf32>) -> tensor<4xf32> {
        \\  %m = stablehlo.multiply %x, %x : tensor<4xf32>
        \\  return %m : tensor<4xf32>
        \\}
        \\func.func @dsq(%x: tensor<4xf32>, %dr: tensor<4xf32>) -> tensor<4xf32> {
        \\  %g = enzyme.autodiff @sq(%x, %dr) <{ activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>] }> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
        \\  return %g : tensor<4xf32>
        \\}
    , true);
    defer std.testing.allocator.free(ir1);
    try std.testing.expect(std.mem.find(u8, ir1, "stablehlo.add") != null);

    const ir2 = try runAndVerify(ctx,
        \\func.func @linear(%x: tensor<4x8xf32>, %w: tensor<8x16xf32>, %b: tensor<16xf32>) -> tensor<4x16xf32> {
        \\  %mm = stablehlo.dot_general %x, %w, contracting_dims = [1] x [0] : (tensor<4x8xf32>, tensor<8x16xf32>) -> tensor<4x16xf32>
        \\  %bb = stablehlo.broadcast_in_dim %b, dims = [1] : (tensor<16xf32>) -> tensor<4x16xf32>
        \\  %y = stablehlo.add %mm, %bb : tensor<4x16xf32>
        \\  return %y : tensor<4x16xf32>
        \\}
        \\func.func @linear_vjp(%x: tensor<4x8xf32>, %w: tensor<8x16xf32>, %b: tensor<16xf32>, %dy: tensor<4x16xf32>) -> (tensor<4x8xf32>, tensor<8x16xf32>, tensor<16xf32>) {
        \\  %dx, %dw, %db = enzyme.autodiff @linear(%x, %w, %b, %dy) <{ activity = [#enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>, #enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>] }> : (tensor<4x8xf32>, tensor<8x16xf32>, tensor<16xf32>, tensor<4x16xf32>) -> (tensor<4x8xf32>, tensor<8x16xf32>, tensor<16xf32>)
        \\  return %dx, %dw, %db : tensor<4x8xf32>, tensor<8x16xf32>, tensor<16xf32>
        \\}
    , true);
    defer std.testing.allocator.free(ir2);
    try std.testing.expect(std.mem.find(u8, ir2, "stablehlo.reduce") != null);
}

test "forward-mode, complex, and while-loop AD" {
    const ctx = try initContext();
    defer ctx.deinit();

    const fwd = try runAndVerify(ctx,
        \\func.func @sq(%x: tensor<4xf32>) -> tensor<4xf32> {
        \\  %m = stablehlo.multiply %x, %x : tensor<4xf32>
        \\  return %m : tensor<4xf32>
        \\}
        \\func.func @jvp(%x: tensor<4xf32>, %dx: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
        \\  %y, %dy = enzyme.fwddiff @sq(%x, %dx) <{ activity = [#enzyme.activity<enzyme_dup>], ret_activity = [#enzyme.activity<enzyme_dup>] }> : (tensor<4xf32>, tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>)
        \\  return %y, %dy : tensor<4xf32>, tensor<4xf32>
        \\}
    , true);
    defer std.testing.allocator.free(fwd);

    const cpx = try runAndVerify(ctx,
        \\func.func @cmul(%x: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
        \\  %m = stablehlo.multiply %x, %x : tensor<4xcomplex<f32>>
        \\  return %m : tensor<4xcomplex<f32>>
        \\}
        \\func.func @dcmul(%x: tensor<4xcomplex<f32>>, %dr: tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>> {
        \\  %g = enzyme.autodiff @cmul(%x, %dr) <{ activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>] }> : (tensor<4xcomplex<f32>>, tensor<4xcomplex<f32>>) -> tensor<4xcomplex<f32>>
        \\  return %g : tensor<4xcomplex<f32>>
        \\}
    , true);
    defer std.testing.allocator.free(cpx);
    try std.testing.expect(std.mem.find(u8, cpx, "stablehlo.complex") != null);

    const loop = try runAndVerify(ctx,
        \\func.func @loop_pow(%x: tensor<4xf32>) -> tensor<4xf32> {
        \\  %c0 = stablehlo.constant dense<0> : tensor<i64>
        \\  %c1 = stablehlo.constant dense<1> : tensor<i64>
        \\  %c4 = stablehlo.constant dense<4> : tensor<i64>
        \\  %res:2 = stablehlo.while(%iter = %c0, %acc = %x) : tensor<i64>, tensor<4xf32>
        \\    cond { %cmp = stablehlo.compare LT, %iter, %c4 : (tensor<i64>, tensor<i64>) -> tensor<i1>
        \\           stablehlo.return %cmp : tensor<i1> }
        \\    do { %na = stablehlo.multiply %acc, %x : tensor<4xf32>
        \\         %ni = stablehlo.add %iter, %c1 : tensor<i64>
        \\         stablehlo.return %ni, %na : tensor<i64>, tensor<4xf32> }
        \\  return %res#1 : tensor<4xf32>
        \\}
        \\func.func @dloop_pow(%x: tensor<4xf32>, %dr: tensor<4xf32>) -> tensor<4xf32> {
        \\  %g = enzyme.autodiff @loop_pow(%x, %dr) <{ activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>] }> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
        \\  return %g : tensor<4xf32>
        \\}
    , true);
    defer std.testing.allocator.free(loop);
    try std.testing.expect(std.mem.find(u8, loop, "stablehlo.while") != null);
}

test "shardy, batch, and vector-mode AD" {
    const ctx = try initContext();
    defer ctx.deinit();

    const sdy = try runAndVerify(ctx,
        \\sdy.mesh @mesh = <["x"=2]>
        \\func.func @sharded_sq(%x: tensor<4xf32>) -> tensor<4xf32> {
        \\  %s = sdy.sharding_constraint %x <@mesh, [{"x"}]> : tensor<4xf32>
        \\  %m = stablehlo.multiply %s, %s : tensor<4xf32>
        \\  return %m : tensor<4xf32>
        \\}
        \\func.func @dsharded_sq(%x: tensor<4xf32>, %dr: tensor<4xf32>) -> tensor<4xf32> {
        \\  %g = enzyme.autodiff @sharded_sq(%x, %dr) <{ activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>] }> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
        \\  return %g : tensor<4xf32>
        \\}
    , false);
    defer std.testing.allocator.free(sdy);
    try std.testing.expect(std.mem.find(u8, sdy, "sdy.sharding_constraint") != null);

    const batched = try runAndVerify(ctx,
        \\func.func @scale(%x: tensor<4xf32>) -> tensor<4xf32> {
        \\  %c = stablehlo.constant dense<2.0> : tensor<4xf32>
        \\  %y = stablehlo.multiply %x, %c : tensor<4xf32>
        \\  return %y : tensor<4xf32>
        \\}
        \\func.func @batched_scale(%x: tensor<3x4xf32>) -> tensor<3x4xf32> {
        \\  %y = enzyme.batch @scale(%x) <{batch_shape = array<i64: 3>}> : (tensor<3x4xf32>) -> tensor<3x4xf32>
        \\  return %y : tensor<3x4xf32>
        \\}
    , true);
    defer std.testing.allocator.free(batched);

    const vec = try runAndVerify(ctx,
        \\func.func @sq(%x: tensor<4xf32>) -> tensor<4xf32> {
        \\  %m = stablehlo.multiply %x, %x : tensor<4xf32>
        \\  return %m : tensor<4xf32>
        \\}
        \\func.func @vdsq(%x: tensor<4xf32>, %dr: tensor<2x4xf32>) -> tensor<2x4xf32> {
        \\  %g = enzyme.autodiff @sq(%x, %dr) <{ activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>], width = 2 : i64 }> : (tensor<4xf32>, tensor<2x4xf32>) -> tensor<2x4xf32>
        \\  return %g : tensor<2x4xf32>
        \\}
    , true);
    defer std.testing.allocator.free(vec);
    try std.testing.expect(std.mem.find(u8, vec, "stablehlo.broadcast_in_dim") != null);
}

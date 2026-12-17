const std = @import("std");

const arith = @import("mlir/dialects/arith");
const enzyme = @import("mlir/dialects/enzyme");
const func = @import("mlir/dialects/func");
const mlir = @import("mlir");
const stablehlo = @import("mlir/dialects/stablehlo");

test {
    std.testing.refAllDecls(enzyme);
}

fn addGradientPipeline(opm: *mlir.OpPassManager) !void {
    try opm.addPipeline("enzyme,canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math,canonicalize");
    opm.addPass(enzyme.createArithRaisingPass());
    try opm.addPipeline("canonicalize,cse");
}

test "enzyme dialect is registered" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    enzyme.registerDialect(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();
    try std.testing.expect(ctx.isRegisteredOperation("enzyme.autodiff"));
}

test "enzyme differentiates x * x" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    arith.registerDialect(registry);
    func.registerDialect(registry);
    enzyme.registerDialect(registry);
    enzyme.registerDialectExtensions(registry);
    mlir.registerPasses("Transforms");
    enzyme.registerPasses();
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();

    const module = try mlir.Module.parse(ctx,
        \\func.func @sq(%x: f64) -> f64 {
        \\  %m = arith.mulf %x, %x : f64
        \\  return %m : f64
        \\}
        \\func.func @dsq(%x: f64, %dr: f64) -> f64 {
        \\  %g = enzyme.autodiff @sq(%x, %dr) <{ activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>] }> : (f64, f64) -> f64
        \\  return %g : f64
        \\}
    );
    defer module.deinit();

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    try pm.asOpPassManager().addPipeline("enzyme,canonicalize,remove-unnecessary-enzyme-ops,enzyme-simplify-math,canonicalize");
    try pm.runOnOp(module.operation());

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try out.writer.print("{f}", .{module.operation()});
    try std.testing.expect(std.mem.find(u8, out.written(), "enzyme.") == null);
}

test "enzyme differentiates stablehlo x * x" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    func.registerDialect(registry);
    stablehlo.registerDialect(registry);
    enzyme.registerDialect(registry);
    enzyme.registerDialectExtensions(registry);
    enzyme.registerStablehloExtensions(registry);
    mlir.registerPasses("Transforms");
    enzyme.registerPasses();
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();

    const module = try mlir.Module.parse(ctx,
        \\func.func @sq(%x: tensor<4xf32>) -> tensor<4xf32> {
        \\  %m = stablehlo.multiply %x, %x : tensor<4xf32>
        \\  return %m : tensor<4xf32>
        \\}
        \\func.func @dsq(%x: tensor<4xf32>, %dr: tensor<4xf32>) -> tensor<4xf32> {
        \\  %g = enzyme.autodiff @sq(%x, %dr) <{ activity = [#enzyme.activity<enzyme_active>], ret_activity = [#enzyme.activity<enzyme_activenoneed>] }> : (tensor<4xf32>, tensor<4xf32>) -> tensor<4xf32>
        \\  return %g : tensor<4xf32>
        \\}
    );
    defer module.deinit();

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    try addGradientPipeline(pm.asOpPassManager());
    try pm.runOnOp(module.operation());

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try out.writer.print("{f}", .{module.operation()});
    try std.testing.expect(std.mem.find(u8, out.written(), "enzyme.") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "arith.") == null);
}

test "enzyme differentiates a stablehlo linear layer" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    func.registerDialect(registry);
    stablehlo.registerDialect(registry);
    enzyme.registerDialect(registry);
    enzyme.registerDialectExtensions(registry);
    enzyme.registerStablehloExtensions(registry);
    mlir.registerPasses("Transforms");
    enzyme.registerPasses();
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();

    // y = x @ w + b
    const module = try mlir.Module.parse(ctx,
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
    );
    defer module.deinit();

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    try addGradientPipeline(pm.asOpPassManager());
    try pm.runOnOp(module.operation());

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try out.writer.print("{f}", .{module.operation()});
    try std.testing.expect(std.mem.find(u8, out.written(), "enzyme.") == null);
    try std.testing.expect(std.mem.find(u8, out.written(), "arith.") == null);
}

test "arith raising rewrites tensor arith into stablehlo" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    arith.registerDialect(registry);
    func.registerDialect(registry);
    stablehlo.registerDialect(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();

    const module = try mlir.Module.parse(ctx,
        \\func.func @f(%x: tensor<4xf32>, %s: f32) -> (tensor<4xf32>, f32) {
        \\  %zero = arith.constant dense<0.0> : tensor<4xf32>
        \\  %y = arith.addf %x, %zero fastmath<fast> : tensor<4xf32>
        \\  %s2 = arith.addf %s, %s : f32
        \\  return %y, %s2 : tensor<4xf32>, f32
        \\}
    );
    defer module.deinit();

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    pm.asOpPassManager().addPass(enzyme.createArithRaisingPass());
    try pm.runOnOp(module.operation());

    var out: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer out.deinit();
    try out.writer.print("{f}", .{module.operation()});
    const ir = out.written();
    // Check arith ops on tensors were converted to StableHLO.
    try std.testing.expect(std.mem.find(u8, ir, "stablehlo.constant dense<0.000000e+00> : tensor<4xf32>") != null);
    try std.testing.expect(std.mem.find(u8, ir, "stablehlo.add") != null);
    try std.testing.expect(std.mem.find(u8, ir, "arith.constant") == null);
    // ZML never emits bare scalars: check the pass leaves them untouched.
    try std.testing.expect(std.mem.find(u8, ir, "arith.addf %arg1, %arg1 : f32") != null);
}

const std = @import("std");

const arith = @import("mlir/dialects/arith");
const enzyme = @import("mlir/dialects/enzyme");
const func = @import("mlir/dialects/func");
const mlir = @import("mlir");

test {
    std.testing.refAllDecls(enzyme);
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
    std.debug.print("{s}\n", .{out.written()});
    try std.testing.expect(std.mem.find(u8, out.written(), "enzyme.") == null);
}

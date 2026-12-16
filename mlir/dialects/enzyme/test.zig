const std = @import("std");

const enzyme = @import("mlir/dialects/enzyme");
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

//! Bindings for the Enzyme MLIR dialect (automatic differentiation)
//!
//! - C API: https://github.com/EnzymeAD/Enzyme/blob/main/enzyme/Enzyme/MLIR/Integrations/c/EnzymeMLIR.h
const c = @import("c");
const mlir = @import("mlir");

pub fn registerDialect(registry: *mlir.DialectRegistry) void {
    registry.registerDialect("enzyme");
}

pub fn registerDialectExtensions(registry: *mlir.DialectRegistry) void {
    c.enzymeRegisterDialectExtensions(registry.ptr());
}

pub fn registerStablehloExtensions(registry: *mlir.DialectRegistry) void {
    c.mlirEnzymeRegisterStablehloExtensions(registry.ptr());
}

pub fn registerPasses() void {
    c.mlirRegisterEnzymePasses();
}

pub fn createArithRaisingPass() *mlir.Pass {
    return @ptrCast(c.mlirEnzymeCreateArithRaisingPass().ptr);
}

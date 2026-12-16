//! Bindings for the Enzyme MLIR dialect (automatic differentiation)
//!
//! - C API: https://github.com/EnzymeAD/Enzyme/blob/main/enzyme/Enzyme/MLIR/Integrations/c/EnzymeMLIR.h
const c = @import("c");
const mlir = @import("mlir");

pub fn registerDialect(registry: *mlir.DialectRegistry) void {
    registry.registerDialect("enzyme");
}

/// Registers Enzyme's derivative rules for the core MLIR dialects (arith, func, scf, ...).
pub fn registerDialectExtensions(registry: *mlir.DialectRegistry) void {
    c.enzymeRegisterDialectExtensions(registry.ptr());
}

/// Registers Enzyme's passes by name ("enzyme", "remove-unnecessary-enzyme-ops", ...).
pub fn registerPasses() void {
    c.mlirRegisterEnzymePasses();
}

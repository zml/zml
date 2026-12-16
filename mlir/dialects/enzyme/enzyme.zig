//! Bindings for the Enzyme MLIR dialect (automatic differentiation)
//!
//! - C API: https://github.com/EnzymeAD/Enzyme/blob/main/enzyme/Enzyme/MLIR/Integrations/c/EnzymeMLIR.h
const mlir = @import("mlir");

pub fn registerDialect(registry: *mlir.DialectRegistry) void {
    registry.registerDialect("enzyme");
}

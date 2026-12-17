//===- capi.h - C API for Enzyme's StableHLO derivatives ----------*- C -*-===//

#ifndef MLIR_DIALECTS_ENZYME_CAPI_H
#define MLIR_DIALECTS_ENZYME_CAPI_H

#include "mlir-c/IR.h"
#include "mlir-c/Pass.h"

#ifdef __cplusplus
extern "C" {
#endif

/// Registers the enzymexla dialect and Enzyme-JaX's derivative rules for the
/// stablehlo and chlo dialects.
MLIR_CAPI_EXPORTED void
mlirEnzymeRegisterStablehloExtensions(MlirDialectRegistry registry);

/// Creates a pass that rewrites the arith, math and complex ops left by Enzyme
/// into stablehlo and chlo.
MLIR_CAPI_EXPORTED MlirPass mlirEnzymeCreateArithRaisingPass(void);

#ifdef __cplusplus
}
#endif

#endif // MLIR_DIALECTS_ENZYME_CAPI_H

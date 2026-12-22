//===- capi.h - C API for the enzyme dialect ----------------------*- C -*-===//

#ifndef MLIR_DIALECTS_ENZYME_CAPI_H
#define MLIR_DIALECTS_ENZYME_CAPI_H

#include "mlir-c/IR.h"
#include "mlir-c/Pass.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(Enzyme, enzyme);

MLIR_CAPI_EXPORTED void
mlirEnzymeRegisterStablehloExtensions(MlirDialectRegistry registry);

MLIR_CAPI_EXPORTED void mlirRegisterEnzymePasses(void);

MLIR_CAPI_EXPORTED MlirPass mlirEnzymeCreateDifferentiatePass(
    MlirStringRef postpasses, bool verifyPostPasses);

// #enzyme.activity<...>
MLIR_CAPI_EXPORTED bool mlirAttributeIsAEnzymeActivity(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute mlirEnzymeActivityAttrGet(MlirContext context,
                                                           uint32_t value);
MLIR_CAPI_EXPORTED uint32_t mlirEnzymeActivityAttrGetValue(MlirAttribute attr);

#ifdef __cplusplus
}
#endif

#endif // MLIR_DIALECTS_ENZYME_CAPI_H

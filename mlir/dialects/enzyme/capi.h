#ifndef MLIR_DIALECTS_ENZYME_CAPI_H
#define MLIR_DIALECTS_ENZYME_CAPI_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_CAPI_EXPORTED void
mlirEnzymeRegisterStablehloExtensions(MlirDialectRegistry registry);

MLIR_CAPI_EXPORTED void mlirEnzymeRegisterStablehloPasses(void);

#ifdef __cplusplus
}
#endif

#endif // MLIR_DIALECTS_ENZYME_CAPI_H

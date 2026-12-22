#include "capi.h"

#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(EnzymeXLA, enzymexla,
                                      mlir::enzymexla::EnzymeXLADialect)

void mlirEnzymeRegisterStablehloExtensions(MlirDialectRegistry registry) {
  auto *reg = unwrap(registry);
  mlir::enzyme::registerCoreDialectAutodiffInterfaces(*reg);
  mlir::enzyme::registerStableHLODialectAutoDiffInterface(*reg);
  mlir::enzyme::registerCHLODialectAutoDiffInterface(*reg);
  mlir::enzyme::registerSdyDialectAutoDiffInterface(*reg);
}

void mlirRegisterEnzymeXLAPasses(void) {
  mlir::enzyme::registerArithRaisingPass();
  mlir::enzyme::registerEnzymeBatchToStableHLOPass();
  mlir::enzyme::registerLowerEnzymeJacobianStableHLOPass();
}

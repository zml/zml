//===- capi.cc - C API for Enzyme's StableHLO derivatives -----------------===//

#include "capi.h"

#include "arith_raising.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Pass.h"
#include "mlir/IR/DialectRegistry.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"

void mlirEnzymeRegisterStablehloExtensions(MlirDialectRegistry registry) {
  mlir::DialectRegistry *reg = unwrap(registry);
  reg->insert<mlir::enzymexla::EnzymeXLADialect>();
  mlir::enzyme::registerStableHLODialectAutoDiffInterface(*reg);
  mlir::enzyme::registerCHLODialectAutoDiffInterface(*reg);
}

MlirPass mlirEnzymeCreateArithRaisingPass(void) {
  return wrap(mlir::zml::createArithRaisingPass().release());
}

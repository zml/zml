#include "capi.h"

#include <mutex>

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Enzyme/MLIR/Passes/Passes.h"
#include "mlir/CAPI/IR.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "src/enzyme_ad/jax/Dialect/Dialect.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/transforms/Passes.h"
#include "stablehlo/transforms/optimization/Passes.h"

void mlirEnzymeRegisterStablehloExtensions(MlirDialectRegistry registry) {
  auto *reg = unwrap(registry);
  reg->insert<mlir::arith::ArithDialect, mlir::complex::ComplexDialect,
              mlir::chlo::ChloDialect, mlir::enzymexla::EnzymeXLADialect,
              mlir::sdy::SdyDialect>();
  mlir::enzyme::registerCoreDialectAutodiffInterfaces(*reg);
  mlir::enzyme::registerStableHLODialectAutoDiffInterface(*reg);
  mlir::enzyme::registerCHLODialectAutoDiffInterface(*reg);
  mlir::enzyme::registerSdyDialectAutoDiffInterface(*reg);
}

void mlirEnzymeRegisterStablehloPasses(void) {
  static std::once_flag once;
  std::call_once(once, [] {
    mlir::enzyme::registerEnzymePasses();
    mlir::enzyme::registerArithRaisingPass();
    mlir::enzyme::registerEnzymeBatchToStableHLOPass();
    mlir::enzyme::registerLowerEnzymeJacobianStableHLOPass();
    mlir::stablehlo::registerChloLegalizeToStablehloPass();
    mlir::stablehlo::registerStablehloAggressiveSimplificationPass();
  });
}

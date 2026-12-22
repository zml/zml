//===- capi.cc - C API for the enzyme dialect -----------------------------===//

#include "capi.h"

#include "Enzyme/MLIR/Dialect/Dialect.h"
#include "Enzyme/MLIR/Dialect/Ops.h"
#include "Enzyme/MLIR/Implementations/CoreDialectsAutoDiffImplementations.h"
#include "Enzyme/MLIR/Passes/Passes.h"
#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Pass.h"
#include "mlir/CAPI/Registration.h"
#include "src/enzyme_ad/jax/Implementations/XLADerivatives.h"
#include "src/enzyme_ad/jax/Passes/Passes.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(Enzyme, enzyme,
                                      mlir::enzyme::EnzymeDialect)

void mlirEnzymeRegisterStablehloExtensions(MlirDialectRegistry registry) {
  auto *reg = unwrap(registry);
  mlir::enzyme::registerArithDialectAutoDiffInterface(*reg);
  mlir::enzyme::registerBuiltinDialectAutoDiffInterface(*reg);
  mlir::enzyme::registerComplexDialectAutoDiffInterface(*reg);
  mlir::enzyme::registerEnzymeDialectAutoDiffInterface(*reg);
  mlir::enzyme::registerFuncDialectAutoDiffInterface(*reg);
  mlir::enzyme::registerStableHLODialectAutoDiffInterface(*reg);
  mlir::enzyme::registerCHLODialectAutoDiffInterface(*reg);
  mlir::enzyme::registerSdyDialectAutoDiffInterface(*reg);
}

void mlirRegisterEnzymePasses(void) {
  mlir::enzyme::registerBatchPass();
  mlir::enzyme::registerDifferentiatePass();
  mlir::enzyme::registerMathematicSimplificationPass();
  mlir::enzyme::registerRemoveUnusedEnzymeOpsPass();
  mlir::enzyme::registerArithRaisingPass();
  mlir::enzyme::registerEnzymeBatchToStableHLOPass();
}

MlirPass mlirEnzymeCreateDifferentiatePass(MlirStringRef postpasses,
                                           bool verifyPostPasses) {
  mlir::enzyme::DifferentiatePassOptions opts;
  opts.postpasses = std::string(postpasses.data, postpasses.length);
  opts.verifyPostPasses = verifyPostPasses;
  return wrap(mlir::enzyme::createDifferentiatePass(opts).release());
}

bool mlirAttributeIsAEnzymeActivity(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::enzyme::ActivityAttr>(unwrap(attr));
}

MlirAttribute mlirEnzymeActivityAttrGet(MlirContext context, uint32_t value) {
  mlir::MLIRContext *ctx = unwrap(context);
  std::optional<mlir::enzyme::Activity> activity =
      mlir::enzyme::symbolizeActivity(value);
  if (!ctx || !activity)
    return {nullptr};
  ctx->getOrLoadDialect<mlir::enzyme::EnzymeDialect>();
  return wrap(mlir::enzyme::ActivityAttr::get(ctx, *activity));
}

uint32_t mlirEnzymeActivityAttrGetValue(MlirAttribute attr) {
  return static_cast<uint32_t>(
      llvm::cast<mlir::enzyme::ActivityAttr>(unwrap(attr)).getValue());
}

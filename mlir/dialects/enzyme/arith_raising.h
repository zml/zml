//===- arith_raising.h - Raise arith/math/complex to StableHLO --*- C++ -*-===//

#ifndef MLIR_DIALECTS_ENZYME_ARITH_RAISING_H
#define MLIR_DIALECTS_ENZYME_ARITH_RAISING_H

#include <memory>

#include "mlir/Pass/Pass.h"

namespace mlir::zml {

/// Rewrites arith, math and complex ops into stablehlo and chlo.
std::unique_ptr<Pass> createArithRaisingPass();

} // namespace mlir::zml

#endif // MLIR_DIALECTS_ENZYME_ARITH_RAISING_H

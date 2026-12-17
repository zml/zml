//===- arith_raising.cc - Raise arith/math/complex to StableHLO -----------===//
//
// Adapted from Enzyme-JaX src/enzyme_ad/jax/Passes/ArithRaising.cpp at
// 88371e97733f6b9fd060339bda925d80a092acfe (Apache-2.0 with LLVM-exception).
//
// Enzyme's builtin tensor type interface emits arith ops, which XLA rejects.
// This pass rewrites arith/math/complex ops into stablehlo and chlo.
//
// Differences from upstream: always raises to stablehlo (mhlo mode is
// removed), no enzymexla patterns, and no tablegen pass definition.
//
//===----------------------------------------------------------------------===//

#include "arith_raising.h"

#include "Enzyme/MLIR/Dialect/Ops.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/WalkPatternRewriteDriver.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"

using namespace mlir;

namespace {

// isnan %a -> %a != %a
//
// Emitted inline instead of creating a math::IsNaNOp for RaiseIsNaN to pick up:
// the pass is a single walk, so ops created by a pattern are never revisited.
static Value emitIsNaN(OpBuilder &builder, Location loc, Value val) {
  return stablehlo::CompareOp::create(builder, loc, val, val,
                                      stablehlo::ComparisonDirection::NE,
                                      stablehlo::ComparisonType::FLOAT);
}

static bool isUnsignedPredicate(arith::CmpIPredicate pred) {
  switch (pred) {
  case arith::CmpIPredicate::ult:
  case arith::CmpIPredicate::ule:
  case arith::CmpIPredicate::ugt:
  case arith::CmpIPredicate::uge:
    return true;
  default:
    return false;
  }
}

// Size in bits of a tensor element; complex types count both parts.
static int64_t elementBitWidth(Type type) {
  if (auto complex = dyn_cast<ComplexType>(type))
    return 2 * complex.getElementType().getIntOrFloatBitWidth();
  return type.getIntOrFloatBitWidth();
}

template <typename SrcOp, typename DstOp>
struct RaiseBinary : public OpRewritePattern<SrcOp> {
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op->getResult(0).getType()))
      return failure();

    rewriter.replaceOpWithNewOp<DstOp>(op, op->getOperand(0),
                                       op->getOperand(1));
    return success();
  }
};

template <typename SrcOp, typename DstOp>
struct RaiseUnary : public OpRewritePattern<SrcOp> {
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getType()))
      return failure();

    rewriter.replaceOpWithNewOp<DstOp>(op, op->getOperand(0));
    return success();
  }
};

// Cast-like arith ops whose raised form is just a stablehlo.convert to the
// result type.
template <typename SrcOp>
struct RaiseToConvert : public OpRewritePattern<SrcOp> {
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!ty)
      return failure();

    // stablehlo.convert reads i1 as boolean (true -> 1), but a sign
    // extension of i1 means true -> -1: negate the boolean's conversion.
    if (std::is_same_v<SrcOp, arith::ExtSIOp> &&
        cast<RankedTensorType>(op.getIn().getType())
            .getElementType()
            .isInteger(1)) {
      Value conv =
          stablehlo::ConvertOp::create(rewriter, op.getLoc(), ty, op.getIn());
      rewriter.replaceOpWithNewOp<stablehlo::NegOp>(op, conv);
      return success();
    }

    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, ty, op.getIn());
    return success();
  }
};

struct RaiseExtUI : public OpRewritePattern<arith::ExtUIOp> {
  using OpRewritePattern<arith::ExtUIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ExtUIOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType)
      return failure();

    auto inputType = cast<RankedTensorType>(op.getIn().getType());
    auto elementType = cast<IntegerType>(inputType.getElementType());
    if (elementType.getWidth() == 1) {
      // StableHLO treats i1 as a boolean and converts true to 1.
      rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                        op.getIn());
      return success();
    }

    auto unsignedElementType = IntegerType::get(
        rewriter.getContext(), elementType.getWidth(), IntegerType::Unsigned);
    auto unsignedType = RankedTensorType::get(
        inputType.getShape(), unsignedElementType, inputType.getEncoding());
    Value unsignedInput = stablehlo::BitcastConvertOp::create(
        rewriter, op.getLoc(), unsignedType, op.getIn());
    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                      unsignedInput);
    return success();
  }
};

struct RaiseBitcast : public OpRewritePattern<arith::BitcastOp> {
  using OpRewritePattern<arith::BitcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::BitcastOp op,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getResult().getType());
    if (!ty)
      return failure();

    int64_t outSize = elementBitWidth(ty.getElementType());
    int64_t inSize = elementBitWidth(
        cast<RankedTensorType>(op.getOperand().getType()).getElementType());

    Value res;
    if (outSize == inSize) {
      res = stablehlo::BitcastConvertOp::create(rewriter, op.getLoc(), ty,
                                                op.getIn());
    } else if (outSize < inSize) {
      SmallVector<int64_t> dims2 = llvm::to_vector(ty.getShape());
      auto oidx = dims2.size();
      dims2.push_back(inSize / outSize);
      if (oidx != 0 && dims2[oidx - 1] != ShapedType::kDynamic) {
        dims2[oidx - 1] /= inSize / outSize;
      }
      res = stablehlo::BitcastConvertOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(dims2, ty.getElementType()), op.getIn());
      if (llvm::is_contained(dims2, ShapedType::kDynamic)) {
        SmallVector<Value> vals;
        for (size_t i = 0; i < ty.getShape().size(); i++) {
          auto val = stablehlo::GetDimensionSizeOp::create(
              rewriter, op.getLoc(), op.getIn(), i);
          Value vval = val;
          if (i == ty.getShape().size() - 1) {
            auto sizeType = cast<RankedTensorType>(val.getType());
            auto cst = stablehlo::ConstantOp::create(
                rewriter, op.getLoc(), sizeType,
                SplatElementsAttr::get(
                    sizeType, IntegerAttr::get(sizeType.getElementType(),
                                               inSize / outSize)));
            vval = stablehlo::MulOp::create(rewriter, op.getLoc(), vval, cst);
          }
          vval = stablehlo::ReshapeOp::create(
              rewriter, op.getLoc(),
              RankedTensorType::get({1}, val.getType().getElementType()), vval);
          vals.push_back(vval);
        }

        auto idxs =
            stablehlo::ConcatenateOp::create(rewriter, op.getLoc(), vals, 0);
        res = stablehlo::DynamicReshapeOp::create(rewriter, op.getLoc(), ty,
                                                  res, idxs);
      } else {
        res = stablehlo::ReshapeOp::create(rewriter, op.getLoc(), ty, res);
      }
    } else {
      SmallVector<int64_t> dims2 = llvm::to_vector(ty.getShape());
      auto oidx = dims2.size();
      dims2.push_back(outSize / inSize);
      if (oidx != 0 && dims2[oidx - 1] != ShapedType::kDynamic) {
        dims2[oidx - 1] /= outSize / inSize;
      }
      res = stablehlo::ReshapeOp::create(
          rewriter, op.getLoc(),
          RankedTensorType::get(
              dims2, cast<RankedTensorType>(op.getOperand().getType())
                         .getElementType()),
          op.getIn());
      res = stablehlo::BitcastConvertOp::create(rewriter, op.getLoc(), ty, res);
    }
    rewriter.replaceOp(op, res);
    return success();
  }
};

struct RaiseSinCos : public OpRewritePattern<math::SincosOp> {
  using OpRewritePattern<math::SincosOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::SincosOp op,
                                PatternRewriter &rewriter) const override {
    Value x = op.getOperand();
    if (!isa<RankedTensorType>(x.getType()))
      return failure();

    auto loc = op.getLoc();
    auto sin = stablehlo::SineOp::create(rewriter, loc, x);
    auto cos = stablehlo::CosineOp::create(rewriter, loc, x);
    rewriter.replaceOp(op, {sin, cos});
    return success();
  }
};

struct RaiseFma : public OpRewritePattern<math::FmaOp> {
  using OpRewritePattern<math::FmaOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::FmaOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getResult().getType()))
      return failure();

    rewriter.replaceOpWithNewOp<stablehlo::FmaOp>(
        op, op.getOperand(0), op.getOperand(1), op.getOperand(2));
    return success();
  }
};

struct RaiseCopySign : public OpRewritePattern<math::CopySignOp> {
  using OpRewritePattern<math::CopySignOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::CopySignOp copySignOp,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(copySignOp.getResult().getType());
    if (!ty)
      return failure();

    // copysign returns the magnitude of the first operand with the sign of the
    // second one.
    auto loc = copySignOp.getLoc();
    Value val = copySignOp.getLhs();
    Value sign = copySignOp.getRhs();
    Attribute constAttr = FloatAttr::get(ty.getElementType(), 0);
    Value zero = stablehlo::ConstantOp::create(
        rewriter, loc, ty, SplatElementsAttr::get(ty, constAttr));
    Value signPositive = stablehlo::CompareOp::create(
        rewriter, loc, sign, zero, stablehlo::ComparisonDirection::GE);
    Value valPositive = stablehlo::CompareOp::create(
        rewriter, loc, val, zero, stablehlo::ComparisonDirection::GE);
    Value notSameSign =
        stablehlo::XorOp::create(rewriter, loc, signPositive, valPositive);
    Value negVal = stablehlo::NegOp::create(rewriter, loc, val);

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(copySignOp, notSameSign,
                                                     negVal, val);
    return success();
  }
};

struct RaiseTruncOp : public OpRewritePattern<math::TruncOp> {
  using OpRewritePattern<math::TruncOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::TruncOp truncOp,
                                PatternRewriter &rewriter) const override {
    // trunc(x) rounds towards zero: select(x >= 0, floor(x), ceil(x)).
    auto ty = dyn_cast<RankedTensorType>(truncOp.getResult().getType());
    if (!ty)
      return failure();

    auto loc = truncOp.getLoc();
    Value val = truncOp.getOperand();
    Attribute constAttr = FloatAttr::get(ty.getElementType(), 0);
    Value zero = stablehlo::ConstantOp::create(
        rewriter, loc, ty, SplatElementsAttr::get(ty, constAttr));
    Value isNonNegative = stablehlo::CompareOp::create(
        rewriter, loc, val, zero, stablehlo::ComparisonDirection::GE);
    Value flr = stablehlo::FloorOp::create(rewriter, loc, val);
    Value cl = stablehlo::CeilOp::create(rewriter, loc, val);

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(truncOp, isNonNegative,
                                                     flr, cl);
    return success();
  }
};

// stablehlo has no base-10 logarithm: log10(x) -> log(x) * (1 / ln(10)).
struct RaiseLog10 : public OpRewritePattern<math::Log10Op> {
  using OpRewritePattern<math::Log10Op>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::Log10Op log10Op,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(log10Op.getResult().getType());
    if (!ty || !isa<FloatType>(ty.getElementType()))
      return failure();

    auto loc = log10Op.getLoc();
    Attribute constAttr =
        FloatAttr::get(ty.getElementType(), 0.43429448190325182765);
    Value scale = stablehlo::ConstantOp::create(
        rewriter, loc, ty, SplatElementsAttr::get(ty, constAttr));
    Value log = stablehlo::LogOp::create(rewriter, loc, log10Op.getOperand());

    rewriter.replaceOpWithNewOp<stablehlo::MulOp>(log10Op, log, scale);
    return success();
  }
};

// maxnumf/minnumf %a, %b -> select(isnan(%a), %b, max/min(%a, %b))
template <typename SrcOp, typename DstOp>
struct RaiseNumF : public OpRewritePattern<SrcOp> {
  using OpRewritePattern<SrcOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(SrcOp op,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getResult().getType()))
      return failure();

    Value isLhsNaN = emitIsNaN(rewriter, op.getLoc(), op.getLhs());
    Value res = DstOp::create(rewriter, op.getLoc(), op.getLhs(), op.getRhs());
    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(op, isLhsNaN, op.getRhs(),
                                                     res);
    return success();
  }
};

struct RaiseIsNaN : public OpRewritePattern<math::IsNaNOp> {
  using OpRewritePattern<math::IsNaNOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(math::IsNaNOp nanOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(nanOp.getResult().getType()))
      return failure();

    rewriter.replaceOp(nanOp,
                       emitIsNaN(rewriter, nanOp.getLoc(), nanOp.getOperand()));
    return success();
  }
};

struct RaiseConstant : public OpRewritePattern<arith::ConstantOp> {
  using OpRewritePattern<arith::ConstantOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::ConstantOp constOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(constOp.getType()))
      return failure();

    auto valueAttr = dyn_cast<ElementsAttr>(constOp.getValueAttr());
    if (!valueAttr)
      return failure();

    rewriter.replaceOpWithNewOp<stablehlo::ConstantOp>(constOp, valueAttr);
    return success();
  }
};

struct RaiseFPToSI : public OpRewritePattern<arith::FPToSIOp> {
  using OpRewritePattern<arith::FPToSIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::FPToSIOp op,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getType());
    if (!ty)
      return failure();

    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, op.getIn(),
                                                      ty.getElementType());
    return success();
  }
};

static bool isSupportedStablehloFloatType(Type type) {
  return isa<Float4E2M1FNType, Float6E2M3FNType, Float6E3M2FNType,
             Float8E3M4Type, Float8E4M3Type, Float8E4M3FNType,
             Float8E4M3FNUZType, Float8E4M3B11FNUZType, Float8E5M2Type,
             Float8E5M2FNUZType, Float8E5M3FNUType, Float8E8M0FNUType,
             Float16Type, BFloat16Type, Float32Type, Float64Type>(type);
}

struct RaiseFPToUI : public OpRewritePattern<arith::FPToUIOp> {
  using OpRewritePattern<arith::FPToUIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::FPToUIOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    auto inputType = dyn_cast<RankedTensorType>(op.getIn().getType());
    if (!resultType || !inputType ||
        !isSupportedStablehloFloatType(inputType.getElementType()))
      return failure();
    auto elementType = cast<IntegerType>(resultType.getElementType());
    unsigned width = elementType.getWidth();
    if (!llvm::is_contained({1u, 2u, 4u, 8u, 16u, 32u, 64u}, width))
      return failure();

    // stablehlo.convert to i1 tests whether the float is non-zero (0.5 -> 1),
    // whereas arith.fptoui truncates toward zero first (0.5 -> 0).
    if (width == 1) {
      auto ui8Type = RankedTensorType::get(
          resultType.getShape(),
          IntegerType::get(rewriter.getContext(), 8, IntegerType::Unsigned),
          resultType.getEncoding());
      Value truncated = stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                                     ui8Type, op.getIn());
      rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                        truncated);
      return success();
    }

    auto unsignedElementType =
        IntegerType::get(rewriter.getContext(), width, IntegerType::Unsigned);
    auto unsignedType = RankedTensorType::get(
        resultType.getShape(), unsignedElementType, resultType.getEncoding());
    Value unsignedResult = stablehlo::ConvertOp::create(
        rewriter, op.getLoc(), unsignedType, op.getIn());
    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                      unsignedResult);
    return success();
  }
};

struct RaiseSIToFP : public OpRewritePattern<arith::SIToFPOp> {
  using OpRewritePattern<arith::SIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto ty = dyn_cast<RankedTensorType>(op.getType());
    if (!ty)
      return failure();

    Value newOp = stablehlo::ConvertOp::create(rewriter, op.getLoc(),
                                               op.getIn(), ty.getElementType());
    // A signed i1 true is -1, but stablehlo.convert reads it as 1.
    if (cast<RankedTensorType>(op.getIn().getType())
            .getElementType()
            .isInteger(1))
      newOp = stablehlo::NegOp::create(rewriter, op.getLoc(), newOp);
    rewriter.replaceOp(op, newOp);
    return success();
  }
};

struct RaiseUIToFP : public OpRewritePattern<arith::UIToFPOp> {
  using OpRewritePattern<arith::UIToFPOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::UIToFPOp op,
                                PatternRewriter &rewriter) const override {
    auto resultType = dyn_cast<RankedTensorType>(op.getType());
    if (!resultType)
      return failure();
    auto inputType = cast<RankedTensorType>(op.getIn().getType());
    auto elementType = cast<IntegerType>(inputType.getElementType());

    // stablehlo.convert reads a signless integer as signed. That is the
    // unsigned conversion for i1 (StableHLO treats it as a boolean, true -> 1)
    // and for an operand the nneg flag promises has its sign bit clear.
    if (elementType.getWidth() == 1 || op.getNonNeg()) {
      rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                        op.getIn());
      return success();
    }

    // Otherwise reinterpret the bits as unsigned first, as RaiseExtUI does.
    auto unsignedElementType = IntegerType::get(
        rewriter.getContext(), elementType.getWidth(), IntegerType::Unsigned);
    auto unsignedType = RankedTensorType::get(
        inputType.getShape(), unsignedElementType, inputType.getEncoding());
    Value unsignedInput = stablehlo::BitcastConvertOp::create(
        rewriter, op.getLoc(), unsignedType, op.getIn());
    rewriter.replaceOpWithNewOp<stablehlo::ConvertOp>(op, resultType,
                                                      unsignedInput);
    return success();
  }
};

// enzyme.broadcast comes from batched differentiation; the batch dimension is
// prepended.
struct RaiseBroadcast : public OpRewritePattern<enzyme::BroadcastOp> {
  using OpRewritePattern<enzyme::BroadcastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(enzyme::BroadcastOp broadcastOp,
                                PatternRewriter &rewriter) const override {
    auto shape = cast<TensorType>(broadcastOp.getInput().getType()).getShape();
    SmallVector<int64_t> broadcastDims;
    broadcastDims.reserve(shape.size());
    for (size_t i = 0; i < shape.size(); i++)
      broadcastDims.push_back(i + 1);
    rewriter.replaceOpWithNewOp<stablehlo::BroadcastInDimOp>(
        broadcastOp, broadcastOp.getType(), broadcastOp.getInput(),
        rewriter.getDenseI64ArrayAttr(broadcastDims));
    return success();
  }
};

struct RaiseSelect : public OpRewritePattern<arith::SelectOp> {
  using OpRewritePattern<arith::SelectOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::SelectOp selectOp,
                                PatternRewriter &rewriter) const override {
    if (llvm::any_of(selectOp->getOperandTypes(),
                     [](Type ty) { return !isa<RankedTensorType>(ty); }))
      return failure();

    rewriter.replaceOpWithNewOp<stablehlo::SelectOp>(
        selectOp, selectOp.getType(), selectOp.getCondition(),
        selectOp.getTrueValue(), selectOp.getFalseValue());
    return success();
  }
};

struct RaiseCmpI : public OpRewritePattern<arith::CmpIOp> {
  using OpRewritePattern<arith::CmpIOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpIOp cmpOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<TensorType>(cmpOp.getType()))
      return failure();

    auto operandType =
        dyn_cast<RankedTensorType>(cmpOp.getOperand(0).getType());
    if (!operandType)
      return failure();

    auto predicate = cmpOp.getPredicate();
    // Booleans (i1) and unsigned integers lower to PRED/unsigned HLO types,
    // which require an UNSIGNED comparison type regardless of the predicate.
    auto elemType = operandType.getElementType();
    bool unsignedPredicate = isUnsignedPredicate(predicate);
    stablehlo::ComparisonType compType =
        (unsignedPredicate || elemType.isUnsignedInteger() ||
         elemType.isInteger(1))
            ? stablehlo::ComparisonType::UNSIGNED
            : stablehlo::ComparisonType::SIGNED;

    stablehlo::ComparisonDirection direction;
    switch (predicate) {
    case arith::CmpIPredicate::eq:
      direction = stablehlo::ComparisonDirection::EQ;
      break;
    case arith::CmpIPredicate::sgt:
    case arith::CmpIPredicate::ugt:
      direction = stablehlo::ComparisonDirection::GT;
      break;
    case arith::CmpIPredicate::sge:
    case arith::CmpIPredicate::uge:
      direction = stablehlo::ComparisonDirection::GE;
      break;
    case arith::CmpIPredicate::slt:
    case arith::CmpIPredicate::ult:
      direction = stablehlo::ComparisonDirection::LT;
      break;
    case arith::CmpIPredicate::sle:
    case arith::CmpIPredicate::ule:
      direction = stablehlo::ComparisonDirection::LE;
      break;
    case arith::CmpIPredicate::ne:
      direction = stablehlo::ComparisonDirection::NE;
      break;
    default:
      return failure();
    }

    Value lhs = cmpOp.getOperand(0);
    Value rhs = cmpOp.getOperand(1);
    if (unsignedPredicate &&
        (elemType.isSignlessInteger() || elemType.isSignedInteger())) {
      auto unsignedElemType = IntegerType::get(rewriter.getContext(),
                                               elemType.getIntOrFloatBitWidth(),
                                               IntegerType::Unsigned);
      auto unsignedType =
          RankedTensorType::get(operandType.getShape(), unsignedElemType);
      lhs = stablehlo::ConvertOp::create(rewriter, cmpOp.getLoc(), unsignedType,
                                         lhs);
      rhs = stablehlo::ConvertOp::create(rewriter, cmpOp.getLoc(), unsignedType,
                                         rhs);
    }
    rewriter.replaceOpWithNewOp<stablehlo::CompareOp>(cmpOp, lhs, rhs,
                                                      direction, compType);
    return success();
  }
};

struct RaiseCmpF : public OpRewritePattern<arith::CmpFOp> {
  using OpRewritePattern<arith::CmpFOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(arith::CmpFOp cmpOp,
                                PatternRewriter &rewriter) const override {
    if (!isa<TensorType>(cmpOp.getType()))
      return failure();

    stablehlo::ComparisonDirection direction;
    switch (cmpOp.getPredicate()) {
    case arith::CmpFPredicate::UEQ:
    case arith::CmpFPredicate::OEQ:
      direction = stablehlo::ComparisonDirection::EQ;
      break;
    case arith::CmpFPredicate::UGT:
    case arith::CmpFPredicate::OGT:
      direction = stablehlo::ComparisonDirection::GT;
      break;
    case arith::CmpFPredicate::UGE:
    case arith::CmpFPredicate::OGE:
      direction = stablehlo::ComparisonDirection::GE;
      break;
    case arith::CmpFPredicate::ULT:
    case arith::CmpFPredicate::OLT:
      direction = stablehlo::ComparisonDirection::LT;
      break;
    case arith::CmpFPredicate::ULE:
    case arith::CmpFPredicate::OLE:
      direction = stablehlo::ComparisonDirection::LE;
      break;
    case arith::CmpFPredicate::UNE:
    case arith::CmpFPredicate::ONE:
      direction = stablehlo::ComparisonDirection::NE;
      break;
    case arith::CmpFPredicate::UNO: {
      Value isNaNLHS = emitIsNaN(rewriter, cmpOp.getLoc(), cmpOp.getLhs());
      if (cmpOp.getLhs() == cmpOp.getRhs()) {
        rewriter.replaceOp(cmpOp, isNaNLHS);
      } else {
        Value isNaNRHS = emitIsNaN(rewriter, cmpOp.getLoc(), cmpOp.getRhs());
        rewriter.replaceOpWithNewOp<stablehlo::OrOp>(cmpOp, isNaNLHS,
                                                     isNaNRHS);
      }
      return success();
    }
    default:
      return failure();
    }
    rewriter.replaceOpWithNewOp<stablehlo::CompareOp>(
        cmpOp, cmpOp.getLhs(), cmpOp.getRhs(), direction,
        stablehlo::ComparisonType::FLOAT);
    return success();
  }
};

struct ArithRaisingPass
    : public PassWrapper<ArithRaisingPass, OperationPass<>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ArithRaisingPass)

  StringRef getArgument() const final { return "zml-arith-raise"; }
  StringRef getDescription() const final {
    return "Raise ranked-tensor arith, math and complex ops to StableHLO";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<chlo::ChloDialect, stablehlo::StablehloDialect>();
  }

  void runOnOperation() override {
    MLIRContext *context = &getContext();
    RewritePatternSet patterns(context);

    // clang-format off
    patterns.add<
        RaiseBinary<arith::AddFOp,     stablehlo::AddOp>,
        RaiseBinary<arith::AddIOp,     stablehlo::AddOp>,
        RaiseBinary<arith::SubFOp,     stablehlo::SubtractOp>,
        RaiseBinary<arith::SubIOp,     stablehlo::SubtractOp>,
        RaiseBinary<arith::MulFOp,     stablehlo::MulOp>,
        RaiseBinary<arith::MulIOp,     stablehlo::MulOp>,
        RaiseBinary<arith::DivFOp,     stablehlo::DivOp>,
        RaiseBinary<arith::DivSIOp,    stablehlo::DivOp>,
        RaiseBinary<arith::DivUIOp,    stablehlo::DivOp>,
        RaiseBinary<arith::MaximumFOp, stablehlo::MaxOp>,
        RaiseBinary<arith::MaxSIOp,    stablehlo::MaxOp>,
        RaiseBinary<arith::MaxUIOp,    stablehlo::MaxOp>,
        RaiseBinary<arith::MinimumFOp, stablehlo::MinOp>,
        RaiseBinary<arith::MinSIOp,    stablehlo::MinOp>,
        RaiseBinary<arith::MinUIOp,    stablehlo::MinOp>,
        RaiseBinary<complex::AddOp,    stablehlo::AddOp>,
        RaiseBinary<arith::AndIOp,     stablehlo::AndOp>,
        RaiseBinary<arith::OrIOp,      stablehlo::OrOp>,
        RaiseBinary<arith::XOrIOp,     stablehlo::XorOp>,
        RaiseBinary<math::PowFOp,      stablehlo::PowOp>,
        RaiseBinary<arith::RemFOp,     stablehlo::RemOp>,
        RaiseBinary<arith::RemSIOp,    stablehlo::RemOp>,
        RaiseBinary<arith::RemUIOp,    stablehlo::RemOp>,
        RaiseBinary<arith::ShLIOp,     stablehlo::ShiftLeftOp>,
        RaiseBinary<arith::ShRSIOp,    stablehlo::ShiftRightArithmeticOp>,
        RaiseBinary<arith::ShRUIOp,    stablehlo::ShiftRightLogicalOp>,
        RaiseBinary<math::Atan2Op,     stablehlo::Atan2Op>,

        RaiseUnary<math::AcosOp,       chlo::AcosOp>,
        RaiseUnary<math::AcoshOp,      chlo::AcoshOp>,
        RaiseUnary<math::AsinOp,       chlo::AsinOp>,
        RaiseUnary<math::AsinhOp,      chlo::AsinhOp>,
        RaiseUnary<math::AtanOp,       chlo::AtanOp>,
        RaiseUnary<math::AtanhOp,      chlo::AtanhOp>,
        RaiseUnary<math::SinOp,        stablehlo::SineOp>,
        RaiseUnary<math::SinhOp,       chlo::SinhOp>,
        RaiseUnary<math::CosOp,        stablehlo::CosineOp>,
        RaiseUnary<math::CoshOp,       chlo::CoshOp>,
        RaiseUnary<math::LogOp,        stablehlo::LogOp>,
        RaiseUnary<math::Log1pOp,      stablehlo::Log1pOp>,
        RaiseUnary<math::ExpOp,        stablehlo::ExpOp>,
        RaiseUnary<math::ExpM1Op,      stablehlo::Expm1Op>,
        RaiseUnary<math::Log2Op,       stablehlo::Log2Op>,
        RaiseUnary<math::Exp2Op,       stablehlo::Exp2Op>,
        RaiseUnary<math::TanOp,        stablehlo::TanOp>,
        RaiseUnary<math::TanhOp,       stablehlo::TanhOp>,
        RaiseUnary<math::SqrtOp,       stablehlo::SqrtOp>,
        RaiseUnary<math::RsqrtOp,      stablehlo::RsqrtOp>,
        RaiseUnary<math::CbrtOp,       stablehlo::CbrtOp>,
        RaiseUnary<math::CountLeadingZerosOp, stablehlo::ClzOp>,
        RaiseUnary<math::CtPopOp,      stablehlo::PopulationCountOp>,
        RaiseUnary<math::AbsFOp,       stablehlo::AbsOp>,
        RaiseUnary<math::AbsIOp,       stablehlo::AbsOp>,
        RaiseUnary<math::IsFiniteOp,   stablehlo::IsFiniteOp>,
        RaiseUnary<math::IsInfOp,      chlo::IsInfOp>,
        RaiseUnary<math::CeilOp,       stablehlo::CeilOp>,
        RaiseUnary<math::FloorOp,      stablehlo::FloorOp>,
        RaiseUnary<math::RoundEvenOp,  stablehlo::RoundNearestEvenOp>,
        RaiseUnary<math::RoundOp,      stablehlo::RoundOp>,
        RaiseUnary<math::ErfOp,        chlo::ErfOp>,
        RaiseUnary<math::ErfcOp,       chlo::ErfcOp>,
        RaiseUnary<arith::NegFOp,      stablehlo::NegOp>,
        RaiseUnary<complex::ConjOp,    chlo::ConjOp>,

        RaiseNumF<arith::MaxNumFOp, stablehlo::MaxOp>,
        RaiseNumF<arith::MinNumFOp, stablehlo::MinOp>,
        RaiseToConvert<arith::ConvertFOp>,
        RaiseToConvert<arith::TruncFOp>,
        RaiseToConvert<arith::ExtFOp>,
        RaiseToConvert<arith::ExtSIOp>,
        RaiseToConvert<arith::TruncIOp>,
        RaiseBitcast, RaiseBroadcast, RaiseCmpF, RaiseCmpI, RaiseConstant,
        RaiseCopySign, RaiseExtUI, RaiseFma, RaiseFPToSI, RaiseFPToUI,
        RaiseIsNaN, RaiseLog10, RaiseSelect, RaiseSIToFP, RaiseSinCos,
        RaiseTruncOp, RaiseUIToFP>(context);
    // clang-format on

    walkAndApplyPatterns(getOperation(), std::move(patterns));
  }
};

} // namespace

std::unique_ptr<Pass> mlir::zml::createArithRaisingPass() {
  return std::make_unique<ArithRaisingPass>();
}

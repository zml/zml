//===- capi.cc - C API for the xegpu dialect ------------------------------===//

#include "capi.h"

#include "mlir/CAPI/IR.h"
#include "mlir/CAPI/Registration.h"
#include "mlir/Dialect/XeGPU/IR/XeGPU.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"

MLIR_DEFINE_CAPI_DIALECT_REGISTRATION(XeGPU, xegpu, mlir::xegpu::XeGPUDialect)

static mlir::MLIRContext *loadXeGPU(MlirContext context) {
  mlir::MLIRContext *ctx = unwrap(context);
  if (ctx)
    ctx->getOrLoadDialect<mlir::xegpu::XeGPUDialect>();
  return ctx;
}

static mlir::DenseI32ArrayAttr
optI32Array(mlir::MLIRContext *ctx, const int32_t *values, intptr_t count) {
  if (!values || count <= 0)
    return nullptr;
  return mlir::DenseI32ArrayAttr::get(ctx, llvm::ArrayRef(values, count));
}

// Introspection

intptr_t mlirXeGPUGetOperationCount(MlirContext context) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  if (!ctx)
    return 0;
  intptr_t count = 0;
  for (auto op : ctx->getRegisteredOperations())
    if (op.getDialectNamespace() == "xegpu")
      ++count;
  return count;
}

// Enum attributes

bool mlirAttributeIsAXeGPUMemorySpace(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::MemorySpaceAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPUMemorySpaceAttrGet(MlirContext context, uint32_t value) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  std::optional<mlir::xegpu::MemorySpace> sym =
      mlir::xegpu::symbolizeMemorySpace(value);
  if (!ctx || !sym)
    return {nullptr};
  return wrap(mlir::xegpu::MemorySpaceAttr::get(ctx, *sym));
}

uint32_t mlirXeGPUMemorySpaceAttrGetValue(MlirAttribute attr) {
  return static_cast<uint32_t>(
      llvm::cast<mlir::xegpu::MemorySpaceAttr>(unwrap(attr)).getValue());
}

bool mlirAttributeIsAXeGPUCachePolicy(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::CachePolicyAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPUCachePolicyAttrGet(MlirContext context, uint32_t value) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  std::optional<mlir::xegpu::CachePolicy> sym =
      mlir::xegpu::symbolizeCachePolicy(value);
  if (!ctx || !sym)
    return {nullptr};
  return wrap(mlir::xegpu::CachePolicyAttr::get(ctx, *sym));
}

uint32_t mlirXeGPUCachePolicyAttrGetValue(MlirAttribute attr) {
  return static_cast<uint32_t>(
      llvm::cast<mlir::xegpu::CachePolicyAttr>(unwrap(attr)).getValue());
}

bool mlirAttributeIsAXeGPUFenceScope(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::FenceScopeAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPUFenceScopeAttrGet(MlirContext context, uint32_t value) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  std::optional<mlir::xegpu::FenceScope> sym =
      mlir::xegpu::symbolizeFenceScope(value);
  if (!ctx || !sym)
    return {nullptr};
  return wrap(mlir::xegpu::FenceScopeAttr::get(ctx, *sym));
}

uint32_t mlirXeGPUFenceScopeAttrGetValue(MlirAttribute attr) {
  return static_cast<uint32_t>(
      llvm::cast<mlir::xegpu::FenceScopeAttr>(unwrap(attr)).getValue());
}

bool mlirAttributeIsAXeGPULaneShuffleMode(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::LaneShuffleModeAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPULaneShuffleModeAttrGet(MlirContext context,
                                              uint32_t value) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  std::optional<mlir::xegpu::LaneShuffleMode> sym =
      mlir::xegpu::symbolizeLaneShuffleMode(value);
  if (!ctx || !sym)
    return {nullptr};
  return wrap(mlir::xegpu::LaneShuffleModeAttr::get(ctx, *sym));
}

uint32_t mlirXeGPULaneShuffleModeAttrGetValue(MlirAttribute attr) {
  return static_cast<uint32_t>(
      llvm::cast<mlir::xegpu::LaneShuffleModeAttr>(unwrap(attr)).getValue());
}

// Composite attributes

bool mlirAttributeIsAXeGPUBlockTensorDesc(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::BlockTensorDescAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPUBlockTensorDescAttrGet(MlirContext context,
                                              uint32_t memorySpace,
                                              int64_t arrayLength,
                                              bool boundaryCheck) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  std::optional<mlir::xegpu::MemorySpace> sym =
      mlir::xegpu::symbolizeMemorySpace(memorySpace);
  if (!ctx || !sym || arrayLength <= 0)
    return {nullptr};
  auto memSpaceAttr = mlir::xegpu::MemorySpaceAttr::get(ctx, *sym);
  auto arrayLenAttr =
      mlir::IntegerAttr::get(mlir::IntegerType::get(ctx, 64), arrayLength);
  auto boundaryAttr = mlir::BoolAttr::get(ctx, boundaryCheck);
  return wrap(mlir::xegpu::BlockTensorDescAttr::get(
      ctx, memSpaceAttr, arrayLenAttr, boundaryAttr));
}

uint32_t mlirXeGPUBlockTensorDescAttrGetMemorySpace(MlirAttribute attr) {
  return static_cast<uint32_t>(
      llvm::cast<mlir::xegpu::BlockTensorDescAttr>(unwrap(attr))
          .getMemorySpace()
          .getValue());
}

int64_t mlirXeGPUBlockTensorDescAttrGetArrayLength(MlirAttribute attr) {
  return llvm::cast<mlir::xegpu::BlockTensorDescAttr>(unwrap(attr))
      .getArrayLength()
      .getInt();
}

bool mlirXeGPUBlockTensorDescAttrGetBoundaryCheck(MlirAttribute attr) {
  return llvm::cast<mlir::xegpu::BlockTensorDescAttr>(unwrap(attr))
      .getBoundaryCheck()
      .getValue();
}

bool mlirAttributeIsAXeGPUDistributeLayout(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::DistributeLayoutAttr>(unwrap(attr));
}

bool mlirAttributeIsAXeGPULayout(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::LayoutAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPULayoutAttrGet(
    MlirContext context, const int32_t *sgLayout, intptr_t numSgLayout,
    const int32_t *sgData, intptr_t numSgData, const int32_t *instData,
    intptr_t numInstData, const int32_t *laneLayout, intptr_t numLaneLayout,
    const int32_t *laneData, intptr_t numLaneData, const int32_t *order,
    intptr_t numOrder) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  if (!ctx)
    return {nullptr};
  if (numSgLayout < 0 || numSgData < 0 || numInstData < 0 ||
      numLaneLayout < 0 || numLaneData < 0 || numOrder < 0)
    return {nullptr};
  if ((numSgLayout > 0 && !sgLayout) || (numSgData > 0 && !sgData) ||
      (numInstData > 0 && !instData) || (numLaneLayout > 0 && !laneLayout) ||
      (numLaneData > 0 && !laneData) || (numOrder > 0 && !order))
    return {nullptr};
  auto emitErr = [&] { return mlir::emitError(mlir::UnknownLoc::get(ctx)); };
  return wrap(mlir::xegpu::LayoutAttr::getChecked(
      emitErr, ctx, optI32Array(ctx, sgLayout, numSgLayout),
      optI32Array(ctx, sgData, numSgData),
      optI32Array(ctx, instData, numInstData),
      optI32Array(ctx, laneLayout, numLaneLayout),
      optI32Array(ctx, laneData, numLaneData),
      optI32Array(ctx, order, numOrder)));
}

intptr_t mlirXeGPULayoutAttrGetNumSgLayout(MlirAttribute attr) {
  auto a = llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getSgLayout();
  return a ? static_cast<intptr_t>(a.size()) : 0;
}

int32_t mlirXeGPULayoutAttrGetSgLayout(MlirAttribute attr, intptr_t pos) {
  return llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getSgLayout()[pos];
}

intptr_t mlirXeGPULayoutAttrGetNumSgData(MlirAttribute attr) {
  auto a = llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getSgData();
  return a ? static_cast<intptr_t>(a.size()) : 0;
}

int32_t mlirXeGPULayoutAttrGetSgData(MlirAttribute attr, intptr_t pos) {
  return llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getSgData()[pos];
}

intptr_t mlirXeGPULayoutAttrGetNumInstData(MlirAttribute attr) {
  auto a = llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getInstData();
  return a ? static_cast<intptr_t>(a.size()) : 0;
}

int32_t mlirXeGPULayoutAttrGetInstData(MlirAttribute attr, intptr_t pos) {
  return llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getInstData()[pos];
}

intptr_t mlirXeGPULayoutAttrGetNumLaneLayout(MlirAttribute attr) {
  auto a = llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getLaneLayout();
  return a ? static_cast<intptr_t>(a.size()) : 0;
}

int32_t mlirXeGPULayoutAttrGetLaneLayout(MlirAttribute attr, intptr_t pos) {
  return llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getLaneLayout()[pos];
}

intptr_t mlirXeGPULayoutAttrGetNumLaneData(MlirAttribute attr) {
  auto a = llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getLaneData();
  return a ? static_cast<intptr_t>(a.size()) : 0;
}

int32_t mlirXeGPULayoutAttrGetLaneData(MlirAttribute attr, intptr_t pos) {
  return llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getLaneData()[pos];
}

intptr_t mlirXeGPULayoutAttrGetNumOrder(MlirAttribute attr) {
  auto a = llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getOrder();
  return a ? static_cast<intptr_t>(a.size()) : 0;
}

int32_t mlirXeGPULayoutAttrGetOrder(MlirAttribute attr, intptr_t pos) {
  return llvm::cast<mlir::xegpu::LayoutAttr>(unwrap(attr)).getOrder()[pos];
}

bool mlirAttributeIsAXeGPUSlice(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::SliceAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPUSliceAttrGet(MlirContext context, MlirAttribute parent,
                                    const int64_t *dims, intptr_t numDims) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  if (!ctx || numDims < 0 || (numDims > 0 && !dims))
    return {nullptr};
  auto parentAttr =
      llvm::dyn_cast_if_present<mlir::xegpu::DistributeLayoutAttr>(
          unwrap(parent));
  if (!parentAttr || parentAttr.getContext() != ctx)
    return {nullptr};
  auto dimsAttr =
      mlir::DenseI64ArrayAttr::get(ctx, llvm::ArrayRef(dims, numDims));
  auto emitErr = [&] { return mlir::emitError(mlir::UnknownLoc::get(ctx)); };
  return wrap(
      mlir::xegpu::SliceAttr::getChecked(emitErr, ctx, parentAttr, dimsAttr));
}

MlirAttribute mlirXeGPUSliceAttrGetParent(MlirAttribute attr) {
  return wrap(llvm::cast<mlir::xegpu::SliceAttr>(unwrap(attr)).getParent());
}

intptr_t mlirXeGPUSliceAttrGetNumDims(MlirAttribute attr) {
  return static_cast<intptr_t>(
      llvm::cast<mlir::xegpu::SliceAttr>(unwrap(attr)).getDims().size());
}

int64_t mlirXeGPUSliceAttrGetDims(MlirAttribute attr, intptr_t pos) {
  return llvm::cast<mlir::xegpu::SliceAttr>(unwrap(attr)).getDims()[pos];
}

bool mlirAttributeIsAXeGPURange(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::RangeAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPURangeAttrGet(MlirContext context, int64_t start,
                                    int64_t end) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  if (!ctx)
    return {nullptr};
  mlir::Type i64Ty = mlir::IntegerType::get(ctx, 64);
  auto startAttr = mlir::IntegerAttr::get(i64Ty, start);
  auto endAttr = mlir::IntegerAttr::get(i64Ty, end);
  auto emitErr = [&] { return mlir::emitError(mlir::UnknownLoc::get(ctx)); };
  return wrap(
      mlir::xegpu::RangeAttr::getChecked(emitErr, ctx, startAttr, endAttr));
}

int64_t mlirXeGPURangeAttrGetStart(MlirAttribute attr) {
  return llvm::cast<mlir::xegpu::RangeAttr>(unwrap(attr)).getStart().getInt();
}

int64_t mlirXeGPURangeAttrGetEnd(MlirAttribute attr) {
  return llvm::cast<mlir::xegpu::RangeAttr>(unwrap(attr)).getEnd().getInt();
}

bool mlirAttributeIsAXeGPUMemLayout(MlirAttribute attr) {
  return llvm::isa_and_nonnull<mlir::xegpu::MemLayoutAttr>(unwrap(attr));
}

MlirAttribute mlirXeGPUMemLayoutAttrGet(MlirContext context,
                                        MlirAttribute attrs) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  if (!ctx)
    return {nullptr};
  auto dict = llvm::dyn_cast_if_present<mlir::DictionaryAttr>(unwrap(attrs));
  if (!dict || dict.getContext() != ctx)
    return {nullptr};
  return wrap(mlir::xegpu::MemLayoutAttr::get(ctx, dict));
}

MlirAttribute mlirXeGPUMemLayoutAttrGetAttrs(MlirAttribute attr) {
  return wrap(llvm::cast<mlir::xegpu::MemLayoutAttr>(unwrap(attr)).getAttrs());
}

// Types

bool mlirTypeIsAXeGPUTensorDesc(MlirType type) {
  return llvm::isa_and_nonnull<mlir::xegpu::TensorDescType>(unwrap(type));
}

MlirType mlirXeGPUTensorDescTypeGet(MlirContext context, const int64_t *shape,
                                    intptr_t rank, MlirType elementType,
                                    MlirAttribute encoding,
                                    MlirAttribute layout) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  mlir::Type elem = unwrap(elementType);
  if (!ctx || !elem || elem.getContext() != ctx || rank <= 0 || !shape)
    return {nullptr};
  mlir::Attribute encAttr = unwrap(encoding);
  if (encAttr) {
    if (!llvm::isa<mlir::xegpu::BlockTensorDescAttr>(encAttr) ||
        encAttr.getContext() != ctx)
      return {nullptr};
  } else {
    encAttr = mlir::xegpu::BlockTensorDescAttr::get(ctx);
  }
  mlir::Attribute layoutAttr = unwrap(layout);
  if (layoutAttr &&
      (!llvm::isa<mlir::xegpu::DistributeLayoutAttr>(layoutAttr) ||
       layoutAttr.getContext() != ctx))
    return {nullptr};
  auto emitErr = [&] { return mlir::emitError(mlir::UnknownLoc::get(ctx)); };
  return wrap(mlir::xegpu::TensorDescType::getChecked(
      emitErr, ctx, llvm::ArrayRef(shape, rank), elem, encAttr, layoutAttr));
}

intptr_t mlirXeGPUTensorDescTypeGetRank(MlirType type) {
  return static_cast<intptr_t>(
      llvm::cast<mlir::xegpu::TensorDescType>(unwrap(type)).getRank());
}

int64_t mlirXeGPUTensorDescTypeGetDimSize(MlirType type, intptr_t pos) {
  return llvm::cast<mlir::xegpu::TensorDescType>(unwrap(type)).getDimSize(pos);
}

MlirType mlirXeGPUTensorDescTypeGetElementType(MlirType type) {
  return wrap(
      llvm::cast<mlir::xegpu::TensorDescType>(unwrap(type)).getElementType());
}

MlirAttribute mlirXeGPUTensorDescTypeGetEncoding(MlirType type) {
  return wrap(
      llvm::cast<mlir::xegpu::TensorDescType>(unwrap(type)).getEncoding());
}

MlirAttribute mlirXeGPUTensorDescTypeGetLayout(MlirType type) {
  return wrap(
      llvm::cast<mlir::xegpu::TensorDescType>(unwrap(type)).getLayout());
}

bool mlirTypeIsAXeGPUNbarrier(MlirType type) {
  return llvm::isa_and_nonnull<mlir::xegpu::NbarrierType>(unwrap(type));
}

MlirType mlirXeGPUNbarrierTypeGet(MlirContext context) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  if (!ctx)
    return {nullptr};
  return wrap(mlir::xegpu::NbarrierType::get(ctx));
}

bool mlirTypeIsAXeGPUMemDesc(MlirType type) {
  return llvm::isa_and_nonnull<mlir::xegpu::MemDescType>(unwrap(type));
}

MlirType mlirXeGPUMemDescTypeGet(MlirContext context, const int64_t *shape,
                                 intptr_t rank, MlirType elementType,
                                 MlirAttribute memLayout) {
  mlir::MLIRContext *ctx = loadXeGPU(context);
  mlir::Type elem = unwrap(elementType);
  if (!ctx || !elem || elem.getContext() != ctx || !elem.isIntOrFloat() ||
      rank <= 0 || !shape)
    return {nullptr};
  llvm::ArrayRef<int64_t> shapeRef(shape, rank);
  for (int64_t dim : shapeRef)
    if (dim < 0)
      return {nullptr};
  mlir::xegpu::MemLayoutAttr layoutAttr;
  if (mlir::Attribute raw = unwrap(memLayout)) {
    layoutAttr = llvm::dyn_cast<mlir::xegpu::MemLayoutAttr>(raw);
    if (!layoutAttr || layoutAttr.getContext() != ctx)
      return {nullptr};
  }
  return wrap(mlir::xegpu::MemDescType::get(ctx, shapeRef, elem, layoutAttr));
}

intptr_t mlirXeGPUMemDescTypeGetRank(MlirType type) {
  return static_cast<intptr_t>(
      llvm::cast<mlir::xegpu::MemDescType>(unwrap(type)).getRank());
}

int64_t mlirXeGPUMemDescTypeGetDimSize(MlirType type, intptr_t pos) {
  return llvm::cast<mlir::xegpu::MemDescType>(unwrap(type)).getDimSize(pos);
}

MlirType mlirXeGPUMemDescTypeGetElementType(MlirType type) {
  return wrap(
      llvm::cast<mlir::xegpu::MemDescType>(unwrap(type)).getElementType());
}

MlirAttribute mlirXeGPUMemDescTypeGetMemLayout(MlirType type) {
  return wrap(
      llvm::cast<mlir::xegpu::MemDescType>(unwrap(type)).getMemLayout());
}

//===- capi.h - C API for the xegpu dialect -----------------------*- C -*-===//
//
// C entry points for upstream MLIR's `xegpu` dialect: its registration
// (declared by upstream's `mlir-c/Dialect/XeGPU.h`, but the Bazel overlay has
// no `CAPIXeGPU` target that defines it), introspection, and the attributes and
// types kernels build.

#ifndef MLIR_DIALECTS_XEGPU_CAPI_H
#define MLIR_DIALECTS_XEGPU_CAPI_H

#include "mlir-c/IR.h"

#ifdef __cplusplus
extern "C" {
#endif

MLIR_DECLARE_CAPI_DIALECT_REGISTRATION(XeGPU, xegpu);

// Introspection

MLIR_CAPI_EXPORTED intptr_t mlirXeGPUGetOperationCount(MlirContext context);

// Enum attributes

MLIR_CAPI_EXPORTED bool mlirAttributeIsAXeGPUMemorySpace(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUMemorySpaceAttrGet(MlirContext context, uint32_t value);
MLIR_CAPI_EXPORTED uint32_t
mlirXeGPUMemorySpaceAttrGetValue(MlirAttribute attr);

MLIR_CAPI_EXPORTED bool mlirAttributeIsAXeGPUCachePolicy(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUCachePolicyAttrGet(MlirContext context, uint32_t value);
MLIR_CAPI_EXPORTED uint32_t
mlirXeGPUCachePolicyAttrGetValue(MlirAttribute attr);

MLIR_CAPI_EXPORTED bool mlirAttributeIsAXeGPUFenceScope(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute mlirXeGPUFenceScopeAttrGet(MlirContext context,
                                                            uint32_t value);
MLIR_CAPI_EXPORTED uint32_t mlirXeGPUFenceScopeAttrGetValue(MlirAttribute attr);

MLIR_CAPI_EXPORTED bool
mlirAttributeIsAXeGPULaneShuffleMode(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPULaneShuffleModeAttrGet(MlirContext context, uint32_t value);
MLIR_CAPI_EXPORTED uint32_t
mlirXeGPULaneShuffleModeAttrGetValue(MlirAttribute attr);

// Composite attributes

MLIR_CAPI_EXPORTED bool
mlirAttributeIsAXeGPUBlockTensorDesc(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUBlockTensorDescAttrGet(MlirContext context, uint32_t memorySpace,
                                int64_t arrayLength, bool boundaryCheck);
MLIR_CAPI_EXPORTED uint32_t
mlirXeGPUBlockTensorDescAttrGetMemorySpace(MlirAttribute attr);
MLIR_CAPI_EXPORTED int64_t
mlirXeGPUBlockTensorDescAttrGetArrayLength(MlirAttribute attr);
MLIR_CAPI_EXPORTED bool
mlirXeGPUBlockTensorDescAttrGetBoundaryCheck(MlirAttribute attr);

MLIR_CAPI_EXPORTED bool
mlirAttributeIsAXeGPUDistributeLayout(MlirAttribute attr);

MLIR_CAPI_EXPORTED bool mlirAttributeIsAXeGPULayout(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute mlirXeGPULayoutAttrGet(
    MlirContext context, const int32_t *sgLayout, intptr_t numSgLayout,
    const int32_t *sgData, intptr_t numSgData, const int32_t *instData,
    intptr_t numInstData, const int32_t *laneLayout, intptr_t numLaneLayout,
    const int32_t *laneData, intptr_t numLaneData, const int32_t *order,
    intptr_t numOrder);
MLIR_CAPI_EXPORTED intptr_t
mlirXeGPULayoutAttrGetNumSgLayout(MlirAttribute attr);
MLIR_CAPI_EXPORTED int32_t mlirXeGPULayoutAttrGetSgLayout(MlirAttribute attr,
                                                          intptr_t pos);
MLIR_CAPI_EXPORTED intptr_t mlirXeGPULayoutAttrGetNumSgData(MlirAttribute attr);
MLIR_CAPI_EXPORTED int32_t mlirXeGPULayoutAttrGetSgData(MlirAttribute attr,
                                                        intptr_t pos);
MLIR_CAPI_EXPORTED intptr_t
mlirXeGPULayoutAttrGetNumInstData(MlirAttribute attr);
MLIR_CAPI_EXPORTED int32_t mlirXeGPULayoutAttrGetInstData(MlirAttribute attr,
                                                          intptr_t pos);
MLIR_CAPI_EXPORTED intptr_t
mlirXeGPULayoutAttrGetNumLaneLayout(MlirAttribute attr);
MLIR_CAPI_EXPORTED int32_t mlirXeGPULayoutAttrGetLaneLayout(MlirAttribute attr,
                                                            intptr_t pos);
MLIR_CAPI_EXPORTED intptr_t
mlirXeGPULayoutAttrGetNumLaneData(MlirAttribute attr);
MLIR_CAPI_EXPORTED int32_t mlirXeGPULayoutAttrGetLaneData(MlirAttribute attr,
                                                          intptr_t pos);
MLIR_CAPI_EXPORTED intptr_t mlirXeGPULayoutAttrGetNumOrder(MlirAttribute attr);
MLIR_CAPI_EXPORTED int32_t mlirXeGPULayoutAttrGetOrder(MlirAttribute attr,
                                                       intptr_t pos);

MLIR_CAPI_EXPORTED bool mlirAttributeIsAXeGPUSlice(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute mlirXeGPUSliceAttrGet(MlirContext context,
                                                       MlirAttribute parent,
                                                       const int64_t *dims,
                                                       intptr_t numDims);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUSliceAttrGetParent(MlirAttribute attr);
MLIR_CAPI_EXPORTED intptr_t mlirXeGPUSliceAttrGetNumDims(MlirAttribute attr);
MLIR_CAPI_EXPORTED int64_t mlirXeGPUSliceAttrGetDims(MlirAttribute attr,
                                                     intptr_t pos);

MLIR_CAPI_EXPORTED bool mlirAttributeIsAXeGPURange(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute mlirXeGPURangeAttrGet(MlirContext context,
                                                       int64_t start,
                                                       int64_t end);
MLIR_CAPI_EXPORTED int64_t mlirXeGPURangeAttrGetStart(MlirAttribute attr);
MLIR_CAPI_EXPORTED int64_t mlirXeGPURangeAttrGetEnd(MlirAttribute attr);

MLIR_CAPI_EXPORTED bool mlirAttributeIsAXeGPUMemLayout(MlirAttribute attr);
MLIR_CAPI_EXPORTED MlirAttribute mlirXeGPUMemLayoutAttrGet(MlirContext context,
                                                           MlirAttribute attrs);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUMemLayoutAttrGetAttrs(MlirAttribute attr);

// Types

MLIR_CAPI_EXPORTED bool mlirTypeIsAXeGPUTensorDesc(MlirType type);
MLIR_CAPI_EXPORTED MlirType mlirXeGPUTensorDescTypeGet(
    MlirContext context, const int64_t *shape, intptr_t rank,
    MlirType elementType, MlirAttribute encoding, MlirAttribute layout);
MLIR_CAPI_EXPORTED intptr_t mlirXeGPUTensorDescTypeGetRank(MlirType type);
MLIR_CAPI_EXPORTED int64_t mlirXeGPUTensorDescTypeGetDimSize(MlirType type,
                                                             intptr_t pos);
MLIR_CAPI_EXPORTED MlirType
mlirXeGPUTensorDescTypeGetElementType(MlirType type);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUTensorDescTypeGetEncoding(MlirType type);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUTensorDescTypeGetLayout(MlirType type);

MLIR_CAPI_EXPORTED bool mlirTypeIsAXeGPUNbarrier(MlirType type);
MLIR_CAPI_EXPORTED MlirType mlirXeGPUNbarrierTypeGet(MlirContext context);

MLIR_CAPI_EXPORTED bool mlirTypeIsAXeGPUMemDesc(MlirType type);
MLIR_CAPI_EXPORTED MlirType mlirXeGPUMemDescTypeGet(MlirContext context,
                                                    const int64_t *shape,
                                                    intptr_t rank,
                                                    MlirType elementType,
                                                    MlirAttribute memLayout);
MLIR_CAPI_EXPORTED intptr_t mlirXeGPUMemDescTypeGetRank(MlirType type);
MLIR_CAPI_EXPORTED int64_t mlirXeGPUMemDescTypeGetDimSize(MlirType type,
                                                          intptr_t pos);
MLIR_CAPI_EXPORTED MlirType mlirXeGPUMemDescTypeGetElementType(MlirType type);
MLIR_CAPI_EXPORTED MlirAttribute
mlirXeGPUMemDescTypeGetMemLayout(MlirType type);

#ifdef __cplusplus
}
#endif

#endif // MLIR_DIALECTS_XEGPU_CAPI_H

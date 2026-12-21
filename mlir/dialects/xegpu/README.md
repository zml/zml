# XeGPU MLIR dialect

Zig bindings and C API for upstream MLIR's `xegpu` dialect
(`@llvm-project//mlir:XeGPUDialect`), following `mlir/dialects/README.md`.

## Surface

- **Enums & enum attributes**: `MemorySpace` (`MemorySpaceAttr`),
  `CachePolicy` (`CachePolicyAttr`), `FenceScope` (`FenceScopeAttr`),
  `LaneShuffleMode` (`LaneShuffleModeAttr`).
- **Composite attributes**: `BlockTensorDescAttr`, `LayoutAttr`, `SliceAttr`,
  `RangeAttr`, `MemLayoutAttr`, and `isDistributeLayoutAttr`.
- **Types**: `TensorDescType`, `NbarrierType`, `MemDescType`.
- **Operations**: all 21 operations of the pinned upstream `xegpu` dialect,
  verified against `mlirXeGPUGetOperationCount` in `test.zig`.

## Updating on LLVM bumps

Compare the operations, attributes, and types in
`mlir/include/mlir/Dialect/XeGPU/IR/XeGPU{Ops,Attrs,Types}.td` of the pinned
`@llvm-project` against `xegpu.zig`, `capi.h`, and `capi.cc`, then run
`bazel test //mlir/dialects/xegpu:test` and the conformance checks in
`mlir/dialects/README.md`.

//! TPU lowering for `zml.nn.scaledDot`.
//!
//! Lowers block-32 and block-128 FP8 weights (`fp8_block32`, `mxfp8`, `fp8_block128`)
//! through the Mosaic TPU W8A16 kernel; unsupported schemes, layouts, or TPU generations fail loudly.
const mosaic_tpu = @import("zml/kernels/scaled_dot/mosaic_tpu");

/// Axes of a `zml.nn.scaledDot`, as `dot_general` dimension numbers.
pub const DotAxes = mosaic_tpu.DotAxes;

/// Options for TPU `scaled_dot.call`.
pub const CallOpts = mosaic_tpu.CallOpts;

/// Lowers `zml.nn.scaledDot` on TPU via Mosaic TPU.
pub const call = mosaic_tpu.call;

/// Zero-copy layer-indexed TPU `scaled_dot` over stacked `[L, K, N]` weights.
pub const callLayer = mosaic_tpu.callLayer;

/// Zero-copy layer-indexed TPU RMSNorm and fused Residual-Add + RMSNorm.
pub const rmsnorm = mosaic_tpu.rmsnorm;

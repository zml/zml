//! Shared Mosaic TPU quantization specs, tile loaders, and dual-MXU staging primitives.
//! Hosted inside `//zml/kernels/scaled_dot/mosaic_tpu` and consumed by both `scaled_dot` and `moe/mosaic_tpu`.
pub const lhs = @import("lhs.zig");
pub const loaders = @import("loaders.zig");
pub const mxu = @import("mxu.zig");
pub const scale = @import("scale.zig");
pub const spec = @import("spec.zig");
pub const vmem = @import("vmem.zig");

pub const ActivationSpec = spec.ActivationSpec;
pub const QuantSpec = spec.QuantSpec;
pub const ScaleGranularity = spec.ScaleGranularity;
pub const ScaleLayout = spec.ScaleLayout;
pub const Vmem2D = vmem.Vmem2D;
pub const WeightEncoding = spec.WeightEncoding;
pub const WeightPacking = spec.WeightPacking;

test {
    _ = spec;
    _ = vmem;
    _ = scale;
    _ = lhs;
    _ = loaders;
    _ = mxu;
}

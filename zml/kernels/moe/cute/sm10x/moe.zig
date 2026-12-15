//! SM100 CuTe MoE: the tensor-memory GEMMs of NVFP4 x NVFP4, which run the
//! shared pipeline of `common/moe.zig`, and the MXFP8 x MXFP4 pipeline (the Zig
//! port of the CuTe DSL `NativeMoE`): routing, routed input quantization,
//! persistent up GEMM with a fused SwiGLU + quantization epilogue, persistent
//! down GEMM storing rows in route order, and the top-k reduction. MXFP4
//! applies routing weights before the down projection, with the reference
//! model's BF16 rounding.
const std = @import("std");

const Options = @import("zml/kernels/moe/api").Options;
const stdx = @import("stdx");
const zml = @import("zml/core");

const common = @import("../common/moe.zig");
const isDirect = common.isDirect;
const persistentCtas = common.persistentCtas;
const reduce = common.reduce;
const route = common.route;
pub const mxfp4 = @import("mxfp4.zig");
pub const mxfp4_persistent = @import("persistent_mxfp4.zig");
pub const nvfp4_persistent = @import("persistent_nvfp4.zig");

pub fn validateOptions(opts: Options) void {
    switch (opts.activation) {
        .swiglu => |swiglu| {
            stdx.debug.assert(swiglu.bias == null, "cute backend requires swiglu bias to be null", .{});
            stdx.debug.assert(swiglu.scale == null, "cute backend requires swiglu scale to be null", .{});
            stdx.debug.assert(opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{});
        },
        // NVFP4 only. Activations take calibrated scales (amax/6 blocks) or are quantized row by row.
        .capped_swiglu => stdx.debug.assert(opts.quantize_input or opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{}),
        else => stdx.debug.panic("cute backend only accepts swiglu and capped swiglu activations, got {}", .{opts.activation}),
    }
}

pub const Mxfp4Inputs = struct {
    /// `[tokens, hidden]` BF16.
    x: zml.Tensor,
    /// `[tokens, topk]` FP32.
    routing_weights: zml.Tensor,
    /// `[experts, 2 * intermediate, hidden / 2]` packed FP4, gate/up rows interleaved by 8.
    w1: zml.Tensor,
    /// `[experts, hidden / 128, 2 * intermediate]` i32 words of four E8M0 scales,
    /// in MN-major 128x4 atoms, with rows interleaved like `w1`.
    s1: zml.Tensor,
    /// `[experts, hidden, intermediate / 2]` packed FP4.
    w2: zml.Tensor,
    /// `[experts, intermediate / 128, hidden]` i32 words in MN-major 128x4 atoms.
    s2: zml.Tensor,
    /// `[tokens, topk]` local expert ids.
    ids: zml.Tensor,
};

/// The boundary quantizer handles four 128-column tiles per CTA. The GEMMs
/// support 128-column tiles and a fixed set of reduction tile counts.
pub fn validateMxfp4Shapes(hidden: i64, intermediate: i64) void {
    stdx.debug.assert(hidden > 0 and @rem(hidden, 4 * 128) == 0, "cute backend requires hidden dimension to be a positive multiple of 512, got {}", .{hidden});
    stdx.debug.assert(intermediate > 0 and @rem(intermediate, 128) == 0, "cute backend requires intermediate dimension to be a positive multiple of 128, got {}", .{intermediate});
    stdx.debug.assert(supportedReductionTiles(@divTrunc(hidden, 128)), "cute backend does not support hidden reduction tile count {}, got hidden dimension {}", .{ @divTrunc(hidden, 128), hidden });
    stdx.debug.assert(supportedReductionTiles(@divTrunc(intermediate, 128)), "cute backend does not support intermediate reduction tile count {}, got intermediate dimension {}", .{ @divTrunc(intermediate, 128), intermediate });
}

fn supportedReductionTiles(tiles: i64) bool {
    return switch (tiles) {
        16, 18, 32, 40 => true,
        else => false,
    };
}

/// GEMM tile N, which is also the routed expert-group size. Wider tiles
/// reuse each weight tile across more routes but pad more rows per expert,
/// so they only pay off once experts receive tens of routes.
fn tileN(tokens: i64, experts: i64, topk: i64) i64 {
    // Direct routing keeps one row per group: the narrowest MMA wastes the
    // least of each B tile and leaves room for a 12-stage A/B ring.
    if (isDirect(tokens)) return 8;
    if (tokens < 512) return 16;
    // Prefill: each group re-reads the whole expert weight matrix, so widen
    // the tile once experts hold enough routes to fill it. Half the routes
    // are remote under expert parallelism, hence the conservative estimate.
    // The thresholds are measured on the DeepSeek V4.1 expert geometry.
    const routes_per_expert = @divTrunc(tokens * topk, 2 * experts);
    if (routes_per_expert >= 128) return 128;
    if (routes_per_expert >= 32) return 64;
    return 32;
}

/// `[tokens, hidden]` BF16 output of the MXFP4 MoE layer. `tile_n` is the
/// GEMM tile N, for tuning; null selects it from the batch size.
pub fn forwardMxfp4(tokens: i64, hidden: i64, intermediate: i64, experts: i64, topk: i64, swiglu_limit: ?f32, a: Mxfp4Inputs, tile_n: ?i64) zml.Tensor {
    const n = tile_n orelse tileN(tokens, experts, topk);
    const direct = isDirect(tokens);
    const routing = route(tokens, experts, topk, n, direct, a.ids);
    const routes = tokens * topk;

    const up_cfg: mxfp4_persistent.Config = .{
        .experts = experts,
        .m = 2 * intermediate,
        .n = n,
        .k = hidden,
        .groups = routing.groups,
        .persistent_ctas = @intCast(persistentCtas()),
        .epilogue = .swiglu_mxfp8,
        .routes = routes,
        .direct = direct,
        .swiglu_limit = swiglu_limit,
    };
    var down_cfg = up_cfg;
    down_cfg.m = hidden;
    down_cfg.k = intermediate;
    down_cfg.epilogue = .route_rows;

    const q1 = mxfp4.groupedQuantize(a.x, routing.route_map orelse routing.schedule, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .group_size = up_cfg.groupRows(),
        .capacity = routing.groups,
        .direct = direct,
    });
    const q2 = mxfp4_persistent.upQuantized(up_cfg, .{
        .weight = a.w1,
        .schedule = routing.schedule,
        .input_quant = q1.q,
        .weight_scale = a.s1,
        .input_scale = q1.s,
    }, routing.route_inverse, a.routing_weights.reshape(.{routes}));
    const down = mxfp4_persistent.downRows(down_cfg, .{
        .weight = a.w2,
        .schedule = routing.schedule,
        .input_quant = q2.q,
        .weight_scale = a.s2,
        .input_scale = q2.s,
    }, routing.route_inverse);
    return reduce.topk(down, routing.route_map orelse routing.schedule, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .columns_per_cta = reduce.columnsPerCta(tokens, hidden),
    });
}

test {
    _ = mxfp4;
    _ = mxfp4_persistent;
    _ = nvfp4_persistent;
}

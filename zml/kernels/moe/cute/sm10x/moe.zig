//! SM100 CuTe MoE: the tensor-memory GEMMs of NVFP4 x NVFP4, which run the
//! shared pipeline of `common/moe.zig`, and the MXFP8 x MXFP4 pipeline (the Zig
//! port of the CuTe DSL `NativeMoE`): routing, routed input quantization,
//! persistent up GEMM with a fused SwiGLU + quantization epilogue, persistent
//! down GEMM storing rows in route order, and the top-k reduction. MXFP4
//! applies routing weights before the down projection, with the reference
//! model's BF16 rounding.
const std = @import("std");

const Options = @import("zml/kernels/moe/api").Options;
const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const stdx = @import("stdx");
const zml = @import("zml/core");

const common = @import("../common/moe.zig");
const isDirect = common.isDirect;
const persistentCtas = common.persistentCtas;
const reduce = common.reduce;
const route = common.route;
const mxfp8 = common.mxfp8;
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

pub const Mxfp4Inputs = common.Mxfp4Inputs;

/// Returns whether `hidden` and `intermediate` satisfy the SM10x MXFP4/MXFP8
/// boundary quantizer (512-aligned hidden) and 128-aligned GEMM K/M tiles.
pub fn supportsMxShapes(hidden: i64, intermediate: i64) bool {
    return hidden > 0 and @rem(hidden, 4 * 128) == 0 and
        intermediate > 0 and @rem(intermediate, 128) == 0;
}

/// The boundary quantizer handles four 128-column tiles per CTA; the persistent
/// GEMMs step 128-element K tiles and 128-row M tiles.
pub fn validateMxShapes(hidden: i64, intermediate: i64) void {
    stdx.debug.assert(hidden > 0 and @rem(hidden, 4 * 128) == 0, "cute backend requires hidden dimension to be a positive multiple of 512, got {}", .{hidden});
    stdx.debug.assert(intermediate > 0 and @rem(intermediate, 128) == 0, "cute backend requires intermediate dimension to be a positive multiple of 128, got {}", .{intermediate});
}

pub const validateMxfp4Shapes = validateMxShapes;

/// GEMM tile N, which is also the routed expert-group size. Wider tiles
/// reuse each weight tile across more routes but pad more rows per expert,
/// so they only pay off once experts receive tens of routes.
fn tileN(tokens: i64, global_experts: i64, topk: i64) i64 {
    // Direct routing keeps one row per group: the narrowest MMA wastes the
    // least of each B tile and leaves room for a 12-stage A/B ring.
    if (isDirect(tokens)) return 8;
    if (tokens < 512) return 16;
    // Prefill: each group re-reads the whole expert weight matrix, so widen
    // the tile once experts hold enough routes to fill it. Use global expert
    // count so expected routes per expert stays invariant across EP degrees.
    const routes_per_expert = @divTrunc(tokens * topk, global_experts);
    if (routes_per_expert >= 128) return 128;
    if (routes_per_expert >= 32) return 64;
    return 32;
}

/// `[tokens, hidden]` BF16 output of the MXFP4 MoE layer. `tile_n` is the
/// GEMM tile N, for tuning; null selects it from the batch size.
pub fn forwardMxfp4(tokens: i64, hidden: i64, intermediate: i64, experts: i64, topk: i64, swiglu_limit: ?f32, a: Mxfp4Inputs, tile_n: ?i64) zml.Tensor {
    return forwardMx(.{
        .tokens = tokens,
        .hidden = hidden,
        .intermediate = intermediate,
        .experts = experts,
        .global_experts = 2 * experts,
        .topk = topk,
        .swiglu_limit = swiglu_limit,
        .weight_format = .mxfp4,
        .routing_weight_placement = .before_down,
        .inputs = a,
        .tile_n = tile_n,
    });
}

/// `[tokens, hidden]` BF16 output of the MXFP8 MoE layer (`f8e4m3fn` weights with
/// MN-major `128x4` E8M0 scales and 8-interleaved gate/up rows). Supports both
/// `.before_down` and `.after_down` routing weight placement.
pub fn forwardMxfp8(in: struct {
    tokens: i64,
    hidden: i64,
    intermediate: i64,
    experts: i64,
    global_experts: i64,
    topk: i64,
    swiglu_limit: ?f32,
    routing_weight_placement: RoutingWeightPlacement,
    inputs: Mxfp4Inputs,
    tile_n: ?i64 = null,
}) zml.Tensor {
    return forwardMx(.{
        .tokens = in.tokens,
        .hidden = in.hidden,
        .intermediate = in.intermediate,
        .experts = in.experts,
        .global_experts = in.global_experts,
        .topk = in.topk,
        .swiglu_limit = in.swiglu_limit,
        .weight_format = .mxfp8,
        .routing_weight_placement = in.routing_weight_placement,
        .inputs = in.inputs,
        .tile_n = in.tile_n,
    });
}

fn forwardMx(in: struct {
    tokens: i64,
    hidden: i64,
    intermediate: i64,
    experts: i64,
    global_experts: i64,
    topk: i64,
    swiglu_limit: ?f32,
    weight_format: mxfp4_persistent.WeightFormat,
    routing_weight_placement: RoutingWeightPlacement,
    inputs: Mxfp4Inputs,
    tile_n: ?i64,
}) zml.Tensor {
    validateMxShapes(in.hidden, in.intermediate);
    const a = in.inputs;
    const n = in.tile_n orelse tileN(in.tokens, in.global_experts, in.topk);
    const direct = isDirect(in.tokens);
    const routing = route(in.tokens, in.experts, in.topk, n, direct, a.ids);
    const routes = in.tokens * in.topk;
    const flat_weights = a.routing_weights.reshape(.{routes});

    const up_cfg: mxfp4_persistent.Config = .{
        .experts = in.experts,
        .m = 2 * in.intermediate,
        .n = n,
        .k = in.hidden,
        .groups = routing.groups,
        .persistent_ctas = @intCast(persistentCtas()),
        .epilogue = .swiglu_mxfp8,
        .routes = routes,
        .direct = direct,
        .swiglu_limit = in.swiglu_limit,
        .weight_format = in.weight_format,
        .scale_rows = in.routing_weight_placement == .before_down,
    };
    var down_cfg = up_cfg;
    down_cfg.m = in.hidden;
    down_cfg.k = in.intermediate;
    down_cfg.epilogue = .route_rows;
    down_cfg.scale_rows = false;
    down_cfg.swiglu_limit = null;

    const q1 = mxfp8.groupedQuantize(a.x, routing.route_map orelse routing.schedule, .{
        .tokens = in.tokens,
        .hidden = in.hidden,
        .topk = in.topk,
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
    }, routing.route_inverse, flat_weights);
    const down = mxfp4_persistent.downRows(down_cfg, .{
        .weight = a.w2,
        .schedule = routing.schedule,
        .input_quant = q2.q,
        .weight_scale = a.s2,
        .input_scale = q2.s,
    }, routing.route_inverse);
    const reduce_cfg: reduce.Config = .{
        .tokens = in.tokens,
        .hidden = in.hidden,
        .topk = in.topk,
        .columns_per_cta = reduce.columnsPerCta(in.tokens, in.hidden),
    };
    const route_map = routing.route_map orelse routing.schedule;
    return switch (in.routing_weight_placement) {
        .before_down => reduce.topk(down, route_map, reduce_cfg),
        .after_down => reduce.topkWeighted(down, route_map, flat_weights, reduce_cfg),
    };
}

test {
    _ = mxfp4_persistent;
    _ = nvfp4_persistent;
}

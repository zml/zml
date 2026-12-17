//! SM120 CuTe MoE with the warp-MMA GEMMs: NVFP4 x NVFP4 runs the shared
//! pipeline of `common/moe.zig` with `persistent_nvfp4.zig`; MXFP4 weights
//! run the same stages with `persistent_mxfp4.zig`: routing, routed MXFP8
//! input quantization, persistent up GEMM with a fused activation + MXFP8
//! epilogue, persistent down GEMM storing rows in
//! route order, and the top-k reduction.
const std = @import("std");

const api = @import("zml/kernels/moe/api");
const ApiOptions = api.Options;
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

pub fn validateOptions(opts: ApiOptions) void {
    switch (opts.activation) {
        .relu2 => |params| if (params.clamp) |cap| stdx.debug.assert(std.math.isFinite(cap) and cap > 0, "cute SM120 relu2 clamp must be finite and positive, got {}", .{cap}),
        .swiglu => |swiglu| {
            stdx.debug.assert(swiglu.bias == null, "cute backend requires swiglu bias to be null", .{});
            stdx.debug.assert(swiglu.scale == null, "cute backend requires swiglu scale to be null", .{});
            stdx.debug.assert(opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{});
        },
        .capped_swiglu => stdx.debug.assert(opts.quantize_input or opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{}),
        .geglu_tanh => stdx.debug.assert(!opts.quantize_input and opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{}),
        else => stdx.debug.panic("cute SM120 backend only accepts relu2, swiglu, capped swiglu and geglu_tanh activations, got {}", .{opts.activation}),
    }
}

/// The MXFP8 input quantizer covers 512 columns per CTA; the GEMMs take whole
/// 128-row tiles and 128-value scale atoms along K.
pub fn validateMxfp4Shapes(hidden: i64, intermediate: i64) void {
    stdx.debug.assert(hidden > 0 and @rem(hidden, 4 * 128) == 0, "cute SM120 MXFP4 backend requires hidden dimension to be a positive multiple of 512, got {}", .{hidden});
    stdx.debug.assert(intermediate > 0 and @rem(intermediate, mxfp4_persistent.k_alignment) == 0, "cute SM120 MXFP4 backend requires intermediate dimension to be a positive multiple of {}, got {}", .{ mxfp4_persistent.k_alignment, intermediate });
}

pub const Mxfp4Options = struct {
    normalize: ?struct { norm: api.Norm, routing: api.LocalRouting } = null,
    activation: api.Activation,
    routing_weight_placement: api.RoutingWeightPlacement,
    /// GEMM tile N; null selects it from the batch size.
    tile_n: ?i64 = null,
};

/// `[tokens, hidden]` BF16 output of the MXFP4 MoE layer. Activations are
/// quantized to MXFP8 (E8M0 scale per 32 values) before each GEMM.
pub fn forwardMxfp4(tokens: i64, hidden: i64, intermediate: i64, experts: i64, topk: i64, a: common.Mxfp4Inputs, opts: Mxfp4Options) zml.Tensor {
    validateMxfp4Shapes(hidden, intermediate);
    const Gemm = mxfp4_persistent;
    const n = opts.tile_n orelse Gemm.tileN(tokens, experts, topk);
    const direct = isDirect(tokens);
    const routes = tokens * topk;
    const flat_ids = a.ids.convert(.i32).reshape(.{routes});
    const routing = route(tokens, experts, topk, n, direct, a.ids);
    const route_map = routing.route_map orelse flat_ids;
    const weights = a.routing_weights.convert(.f32).reshape(.{routes});

    const up_cfg: Gemm.Config = .{
        .experts = experts,
        // Depends if the activation is gated or not (i.e, gate and up (widthDivisor() output 2) or only up (widthDivisor() output 1))
        .m = opts.activation.widthDivisor() * intermediate,
        .n = n,
        .k = hidden,
        .groups = routing.groups,
        .persistent_ctas = @intCast(persistentCtas()),
        .routes = routes,
        .direct = direct,
        .activation = opts.activation,
        .scale_rows = opts.routing_weight_placement == .before_down,
    };
    var down_cfg = up_cfg;
    down_cfg.m = hidden;
    down_cfg.k = intermediate;
    down_cfg.activation = null;
    down_cfg.scale_rows = opts.normalize == null and opts.routing_weight_placement == .after_down;
    Gemm.validate(up_cfg, .{ .projection = "up", .m = "up projection width", .k = "hidden" });
    Gemm.validate(down_cfg, .{ .projection = "down", .m = "hidden", .k = "intermediate" });

    const q1 = mxfp8.groupedQuantize(a.x, route_map, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .group_size = up_cfg.groupRows(),
        .capacity = routing.groups,
        .direct = direct,
        .word_order = .sm120_mma,
    });
    const q2 = Gemm.upQuantized(up_cfg, .{
        .weight = a.w1,
        .schedule = routing.schedule,
        .input_quant = q1.q,
        .weight_scale = a.s1,
        .input_scale = q1.s,
    }, routing.route_inverse, weights);
    const down = Gemm.downRows(down_cfg, .{
        .weight = a.w2,
        .schedule = routing.schedule,
        .input_quant = q2.q,
        .weight_scale = a.s2,
        .input_scale = q2.s,
    }, routing.route_inverse, weights);
    if (opts.normalize) |normalization| {
        const rows = down.reshape(.{ .t = tokens, .topk = topk, .d = hidden });
        return api.sumNormalizedRoutes(rows, normalization.routing, normalization.norm);
    }
    return reduce.topk(down, route_map, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .columns_per_cta = reduce.columnsPerCta(tokens, hidden),
    });
}

test {
    _ = mxfp4_persistent;
    _ = nvfp4_persistent;
}

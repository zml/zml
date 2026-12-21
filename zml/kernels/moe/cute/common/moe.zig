//! The NVFP4 MoE pipeline shared by every architecture: routing, routed input
//! quantization, the up GEMM with its fused activation and quantization
//! epilogue, the down GEMM storing rows in route order, and the top-k
//! reduction. Only the two persistent GEMMs depend on the architecture: see
//! `forwardNvfp4` for what their module provides.
const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const Quantizer = @import("zml/quantization").Quantizer;
const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const stdx = @import("stdx");
const triton_kernels = @import("zml/kernels/moe/triton").kernels;
const zml = @import("zml/core");

pub const mxfp8 = @import("mxfp8.zig");
pub const nvfp4 = @import("nvfp4.zig");
pub const reduce = @import("reduce.zig");

/// Route each token/top-k pair to its own one-row group instead of grouping
/// routes by expert. A token's top-k experts are distinct, so for a single
/// token grouping cannot share any weight tile and only adds the routing
/// kernels. Python `grouped=False`.
pub fn isDirect(tokens: i64) bool {
    return tokens == 1;
}

/// One persistent CTA per SM: each CTA takes the shared memory of a whole SM,
/// so launching more CTAs than SMs (e.g. 160 on a 152-SM GB300) runs the
/// surplus as a second wave and nearly doubles the GEMM time.
pub fn persistentCtas() u32 {
    const platform = zml.Compiler.current().platform;
    return platform.coreCountPerDevice() orelse 148;
}

// TODO(Corentin): settle on groups/capacity.

/// Upper bound on the number of `group`-row expert groups for all routes.
fn computeCapacity(tokens: i64, topk: i64, experts: i64, group: i64) i64 {
    return @divTrunc(tokens * topk + group - 1, group) + experts - 1;
}

/// Where each route lives in the grouped GEMM operands.
pub const Routing = struct {
    /// Expert groups, i.e. the GEMMs' L extent.
    groups: i64,
    /// Route -> physical routed row. Null for direct routing, where route
    /// `r` is row `r`.
    route_map: ?zml.Tensor,
    /// Physical routed row -> route. Direct routing does not read it.
    route_inverse: zml.Tensor,
    /// `[group experts | group sizes | active group count]` for grouped
    /// routing, `[route experts]` for direct routing.
    schedule: zml.Tensor,
};

const atomic_route_threshold = 6 * 2048;

pub fn route(tokens: i64, experts: i64, topk: i64, n: i64, direct: bool, ids: zml.Tensor) Routing {
    const routes = tokens * topk;
    const flat_ids = ids.convert(.i32).reshape(.{routes});
    if (direct) return .{ .groups = routes, .route_map = null, .route_inverse = flat_ids, .schedule = flat_ids };
    const capacity = computeCapacity(tokens, topk, experts, n);

    std.debug.assert(capacity > 0);
    // `route` rescans every route once per expert: cheapest for decode, but
    // quadratic. Past a few thousand tokens, count with atomics instead,
    // which hands out the rows of an expert in no particular order.
    const r: struct { counts: zml.Tensor, pos: zml.Tensor } = if (routes >= atomic_route_threshold) blk: {
        const counted = triton_kernels.RouteAtomic.Kernel.call(
            .{ .ids = ids, .zeros = zml.Tensor.zeroes(.init(.{experts}, .i32)) },
            .{ .counts = .init(.{experts}, .i32), .pos = .init(.{routes}, .i32) },
            .{
                .cfg = .{
                    .tokens = tokens,
                    .topk = topk,
                    .expert_offset = 0,
                    .experts = experts,
                },
                .grid = .{ @intCast(@divTrunc(routes + triton_kernels.RouteAtomic.route_block - 1, triton_kernels.RouteAtomic.route_block)), 1, 1 },
                .num_warps = 4,
                .num_stages = 1,
                .output_operand_aliases = .{ .counts = .zeros },
            },
        );
        break :blk .{ .counts = counted.counts, .pos = counted.pos };
    } else blk: {
        const scanned = triton_kernels.Route.Kernel.call(
            .{ .ids = ids },
            .{ .counts = .init(.{experts}, .i32), .pos = .init(.{routes}, .i32) },
            .{
                .cfg = .{ .tokens = tokens, .topk = topk, .expert_offset = 0 },
                .grid = .{ @intCast(experts), 1, 1 },
                .num_warps = 4,
                .num_stages = 1,
            },
        );
        break :blk .{ .counts = scanned.counts, .pos = scanned.pos };
    };

    const s = triton_kernels.Schedule.Kernel.call(
        .{ .ids = ids, .counts = r.counts, .pos = r.pos },
        .{
            .map = .init(.{capacity * n}, .i32),
            .perm = .init(.{tokens * topk}, .i32),
            .sched = .init(.{2 * capacity + 1}, .i32),
        },
        .{
            .cfg = .{
                .tokens = tokens,
                .topk = topk,
                .expert_offset = 0,
                .experts = experts,
                .capacity = capacity,
                .group = n,
            },
            .grid = .{ @intCast(@divTrunc(tokens * topk + 127, 128)), 1, 1 },
            .num_warps = 4,
            .num_stages = 1,
        },
    );

    return .{ .groups = capacity, .route_map = s.perm, .route_inverse = s.map, .schedule = s.sched };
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
    /// `[tokens, topk]` local expert ids, -1 for routes of other ranks.
    ids: zml.Tensor,
};

pub const Nvfp4Inputs = struct {
    /// `[tokens, hidden]` BF16.
    x: zml.Tensor,
    /// `[tokens, topk]` FP32.
    routing_weights: zml.Tensor,
    /// `[tokens, topk]` local expert ids, -1 for routes of other ranks.
    ids: zml.Tensor,
    /// `[experts, 2 * intermediate, hidden / 2]` packed FP4, gate/up rows interleaved.
    w1: zml.Tensor,
    /// `w1` E4M3 scales `[experts, 2 * intermediate, hidden / 16]` in the 128x4 layout.
    s1: zml.Tensor,
    /// `[experts, hidden, intermediate / 2]` packed FP4.
    w2: zml.Tensor,
    /// `w2` E4M3 scales `[experts, hidden, intermediate / 16]` in the 128x4 layout.
    s2: zml.Tensor,
    /// `[experts]` FP32 dequantization scale of each GEMM output, which folds
    /// in the inverse of the GEMM input's global scale.
    alpha1: zml.Tensor,
    alpha2: zml.Tensor,
    /// `[experts]` FP32 global scale each GEMM's input is multiplied by
    /// before NVFP4 quantization. Not read when activations are row-scaled.
    act1: zml.Tensor,
    act2: zml.Tensor,
};

pub const Nvfp4Options = struct {
    /// The gated activation between the projections; each GEMM's `validateOptions`
    /// lists the ones it runs.
    activation: Activation,
    routing_weight_placement: RoutingWeightPlacement,
    /// GEMM tile N; null selects it from the batch size.
    tile_n: ?i64 = null,
    /// Quantize activations row by row; null quantizes them with the calibrated
    /// `act1` and `act2`.
    row_scaled: ?Nvfp4RowScaled = null,
};

/// NVFP4 activations without calibrated scales: each row takes a dynamic power-of-two
/// scale, computed from its largest value, and each of its blocks the E4M3 scale
/// `scaling` picks. See `nvfp4.quantizeRows`.
pub const Nvfp4RowScaled = struct {
    scaling: Quantizer.Scaling,
};

/// `[tokens, hidden]` BF16 output of the NVFP4 MoE layer, with the persistent
/// GEMMs of `Gemm`, which provides:
/// - `Config`, the GEMM configuration, with `groupRows()`;
/// - `Inputs`, and the two GEMMs: `upQuantized`, which fuses the activation and
///   the NVFP4 quantization of its output, and `downRows`, which stores BF16 rows;
/// - `tileN`, the GEMM tile N of a batch, and `validate`, which checks the M
///   and K of a GEMM.
pub fn forwardNvfp4(comptime Gemm: type, tokens: i64, hidden: i64, intermediate: i64, experts: i64, topk: i64, a: Nvfp4Inputs, opts: Nvfp4Options) zml.Tensor {
    // The up GEMM's M, 2 * intermediate, takes whole 128-row tiles, so
    // intermediate is a whole number of MMAs along the down GEMM's K: weights
    // are never padded along K.
    stdx.debug.assert(@rem(intermediate, @divExact(Gemm.m_alignment, 2)) == 0, "cute NVFP4 backend expects intermediate to be a multiple of {}, got {}", .{ @divExact(Gemm.m_alignment, 2), intermediate });
    comptime std.debug.assert(@rem(@divExact(Gemm.m_alignment, 2), Gemm.k_alignment) == 0);
    stdx.debug.assert(a.w2.dim(2) * 2 == intermediate, "cute NVFP4 backend expects the down projection to reduce over the {} intermediate values, got {}", .{ intermediate, a.w2.dim(2) * 2 });
    if (opts.row_scaled) |row_scaled| return forwardNvfp4RowScaled(Gemm, tokens, hidden, intermediate, experts, topk, a, opts, row_scaled);
    const n = opts.tile_n orelse Gemm.tileN(tokens, experts, topk);
    const direct = isDirect(tokens);
    const routes = tokens * topk;
    const flat_ids = a.ids.convert(.i32).reshape(.{routes});
    const routing = route(tokens, experts, topk, n, direct, a.ids);
    const route_map = routing.route_map orelse flat_ids;
    const weights = a.routing_weights.convert(.f32).reshape(.{routes});

    const up_cfg: Gemm.Config = .{
        .experts = experts,
        .m = 2 * intermediate,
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
    down_cfg.scale_rows = opts.routing_weight_placement == .after_down;
    Gemm.validate(up_cfg, .{ .projection = "up", .m = "2 * intermediate", .k = "hidden" });
    Gemm.validate(down_cfg, .{ .projection = "down", .m = "hidden", .k = "intermediate" });

    const q1 = nvfp4.groupedQuantize(a.x, route_map, flat_ids, a.act1, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .experts = experts,
        .group_size = up_cfg.groupRows(),
        .capacity = routing.groups,
        .direct = direct,
    });
    const q2 = Gemm.upQuantized(up_cfg, .{
        .weight = a.w1,
        .schedule = routing.schedule,
        .input_quant = q1.q,
        .weight_scale = a.s1.bitCast(.u8),
        .input_scale = q1.s,
        .alpha = a.alpha1,
    }, routing.route_inverse, weights, a.act2);
    const down = Gemm.downRows(down_cfg, .{
        .weight = a.w2,
        .schedule = routing.schedule,
        .input_quant = q2.q,
        .weight_scale = a.s2.bitCast(.u8),
        .input_scale = q2.s,
        .alpha = a.alpha2,
    }, routing.route_inverse, weights);
    return reduce.topk(down, route_map, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .columns_per_cta = reduce.columnsPerCta(tokens, hidden),
    });
}

/// `forwardNvfp4` with activations quantized row by row. The gate/up GEMM stores BF16
/// rows in route order; one kernel activates, weights and quantizes them for the down
/// GEMM, whose output takes the row scales through its routing-weight operand.
fn forwardNvfp4RowScaled(comptime Gemm: type, tokens: i64, hidden: i64, intermediate: i64, experts: i64, topk: i64, a: Nvfp4Inputs, opts: Nvfp4Options, row_scaled: Nvfp4RowScaled) zml.Tensor {
    stdx.debug.assert(opts.activation == .capped_swiglu, "row-scaled NVFP4 activations take a capped SwiGLU, got {}", .{opts.activation});
    stdx.debug.assert(row_scaled.scaling.eql(.{ .strategy = .amax }) or row_scaled.scaling.eql(.{ .strategy = .four_over_six }), "CuTe NVFP4 row quantization only supports unrounded .amax or .four_over_six, got .{s}", .{@tagName(row_scaled.scaling.strategy)});
    const four_over_six = row_scaled.scaling.strategy == .four_over_six;
    const caps = opts.activation.capped_swiglu;
    const n = opts.tile_n orelse Gemm.tileN(tokens, experts, topk);
    const direct = isDirect(tokens);
    const routes = tokens * topk;
    const flat_ids = a.ids.convert(.i32).reshape(.{routes});
    const routing = route(tokens, experts, topk, n, direct, a.ids);
    const route_map = routing.route_map orelse flat_ids;
    const weights = a.routing_weights.convert(.f32).reshape(.{routes});
    const before_down = opts.routing_weight_placement == .before_down;

    const up_cfg: Gemm.Config = .{
        .experts = experts,
        .m = 2 * intermediate,
        .n = n,
        .k = hidden,
        .groups = routing.groups,
        .persistent_ctas = @intCast(persistentCtas()),
        .routes = routes,
        .direct = direct,
        // Neither GEMM fuses the activation: `quantizeRows` applies it between them.
        .activation = null,
        .scale_rows = false,
    };
    var down_cfg = up_cfg;
    down_cfg.m = hidden;
    down_cfg.k = intermediate;
    // The row scales, times the routing weights when they come after the down GEMM.
    down_cfg.scale_rows = true;
    Gemm.validate(up_cfg, .{ .projection = "up", .m = "2 * intermediate", .k = "hidden" });
    Gemm.validate(down_cfg, .{ .projection = "down", .m = "hidden", .k = "intermediate" });

    const q1 = nvfp4.quantizeRows(a.x, route_map, flat_ids, null, null, .{
        .rows = tokens,
        .width = hidden,
        .topk = topk,
        .group_size = up_cfg.groupRows(),
        .capacity = routing.groups,
        .direct = direct,
        .four_over_six = four_over_six,
    });
    const up = Gemm.downRows(up_cfg, .{
        .weight = a.w1,
        .schedule = routing.schedule,
        .input_quant = q1.q,
        .weight_scale = a.s1.bitCast(.u8),
        .input_scale = q1.s,
        .alpha = a.alpha1,
    }, routing.route_inverse, weights);
    // Each route's row takes the scale of its token's input row before the activation.
    const q2 = nvfp4.quantizeRows(up, route_map, flat_ids, q1.row_scale, if (before_down) weights else null, .{
        .rows = routes,
        .width = intermediate,
        .topk = 1,
        .group_size = down_cfg.groupRows(),
        .capacity = routing.groups,
        .direct = direct,
        .four_over_six = four_over_six,
        .activation = .{ .gate_cap = caps.gate_cap, .up_cap = caps.up_cap },
        .pre_scale_rows = topk,
        .weights = before_down,
    });
    const down = Gemm.downRows(down_cfg, .{
        .weight = a.w2,
        .schedule = routing.schedule,
        .input_quant = q2.q,
        .weight_scale = a.s2.bitCast(.u8),
        .input_scale = q2.s,
        .alpha = a.alpha2,
    }, routing.route_inverse, if (before_down) q2.row_scale else q2.row_scale.mul(weights));
    return reduce.topk(down, route_map, .{
        .tokens = tokens,
        .hidden = hidden,
        .topk = topk,
        .columns_per_cta = reduce.columnsPerCta(tokens, hidden),
    });
}

test {
    _ = mxfp8;
    _ = nvfp4;
    _ = reduce;
}

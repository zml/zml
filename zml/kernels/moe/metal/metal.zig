//! Metal MoE backend implemented 100% in pure Zig via `dsl/metal` (`zml.kernel.metal`).
//!
//! Covers BF16/F16/F32, FP8 (block-128 & per-channel), MXFP8, MXFP4, and NVFP4 across
//! three hardware-tuned regimes with seamless dual-tier Apple M5+ NAX / M1-M4 Steel dispatch:
//!   - Regime 1 (BS=1 / Small-R decode): zero sort, zero gather/permute, fused activation +
//!     routing weights + top-k reduction (2 dispatches/layer total!).
//!   - Regime 2 (BS=4..32 batched decode & sparse avg_r < 4): single 1-TG `moe_argsort_tiles`
//!     per layer + zero-spill `kROWS=2, SG=4` expert-grouped GEMV + fused activation + direct
//!     unpermute scatter.
//!   - Regime 3 (Prefill / large R): single 1-TG `moe_argsort_tiles` per layer +
//!     expert-aligned NAX (M5+) / Steel (M1-M4) QMM via `metal.callDual` with zero-copy `Xs`
//!     gather, fused activation, and zero-copy `Ys` unpermute scatter.

const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const GlobalOptions = @import("zml/kernels/moe/api").Options;
const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
const nn = @import("zml/nn");
const quantization = @import("zml/quantization");
const Quantization = quantization.Quantization;
const stdx = @import("stdx");
const zml = @import("zml/core");
const metal = zml.kernel.metal;
const Tensor = zml.Tensor;

const common = @import("common.zig");
const gemv = @import("gemv.zig");
const qmm = @import("qmm.zig");
const routing_k = @import("routing.zig");

const ActCfg = common.ActCfg;
const ActKind = common.ActKind;
const GateUpGScaleMode = common.GateUpGScaleMode;
const MoeActParams = common.MoeActParams;
const MoeKernelParams = common.MoeKernelParams;
const QuantMode = common.QuantMode;
const RouteWeightMode = common.RouteWeightMode;

test {
    _ = routing_k;
    _ = gemv;
    _ = qmm;
}

const ActSpec = struct {
    kind: ActKind,
    has_limit: bool = false,
    has_bias: bool = false,
    param0: f32 = 0,
    param1: f32 = 0,

    pub fn isGated(self: ActSpec) bool {
        return self.kind.isGated();
    }
};

fn activationSpec(act: Activation) ActSpec {
    return switch (act) {
        .swiglu => |p| blk: {
            stdx.debug.assert(p.scale == null, "metal moe backend doesn't support swiglu scale", .{});
            break :blk .{
                .kind = .swiglu,
                .has_limit = p.limit != null,
                .has_bias = p.bias != null,
                .param0 = p.limit orelse 0,
                .param1 = p.bias orelse 0,
            };
        },
        .swiglu_step => |p| .{
            .kind = .swiglu_step,
            .has_limit = p.limit != null,
            .param0 = p.limit orelse 0,
        },
        .geglu, .geglu_tanh => .{ .kind = .geglu_tanh },
        .capped_swiglu => |p| .{
            .kind = .capped_swiglu,
            .param0 = p.gate_cap,
            .param1 = p.up_cap,
        },
        .silu => .{ .kind = .silu },
        .gelu => .{ .kind = .gelu },
        .relu => .{ .kind = .relu },
        .relu2 => .{ .kind = .relu2 },
    };
}

fn quantMode(scheme: ?Quantization.Scheme) QuantMode {
    const s = scheme orelse return .none;
    return switch (s) {
        .nvfp4 => .nvfp4,
        .mxfp8 => .mxfp8,
        .mxfp4 => .mxfp4,
        .fp8_block128 => .fp8_block128,
        .fp8_per_channel => .fp8_per_channel,
        .fp8_per_tensor, .fp8_block32 => stdx.debug.panic("metal backend does not support {s} experts", .{@tagName(s)}),
    };
}

fn actScalar(dt: zml.DataType) metal.Scalar {
    return switch (dt) {
        .bf16 => .bfloat,
        .f16 => .half,
        .f32 => .float,
        else => stdx.debug.panic("metal moe unsupported act dtype {}", .{dt}),
    };
}

fn unsortedSimdgroups(mode: QuantMode, act_dtype: zml.DataType) u32 {
    return switch (mode) {
        .none => if (act_dtype == .f32) 4 else 8,
        .fp8_block128, .fp8_per_channel, .mxfp8 => 8,
        .mxfp4, .nvfp4 => 4,
    };
}

fn ceilDivU32(num: i64, den: i64) u32 {
    return @intCast(@divTrunc(num + den - 1, den));
}

/// Ensures FP4 weights are packed bytes `[E, N, K/2]` u8 and FP8 weights are u8,
/// avoiding unnecessary unpack/repack when checkpoints are already packed u8.
fn prepareWeightBytes(linear: nn.Linear, mode: QuantMode) Tensor {
    const w = linear.weight;
    return switch (mode) {
        .none => w,
        .fp8_block128, .fp8_per_channel, .mxfp8 => blk: {
            stdx.debug.assert(w.dtype() == .f8e4m3fn, "metal moe fp8 expected f8e4m3fn weight, got {}", .{w.dtype()});
            break :blk w.bitCast(.u8);
        },
        .nvfp4, .mxfp4 => if (w.dtype() == .u8)
            w
        else blk: {
            stdx.debug.assert(w.dtype() == .f4e2m1, "metal moe fp4 expected u8 or f4e2m1 weight, got {}", .{w.dtype()});
            break :blk w.reshape(.{ w.dim(0), w.dim(1), @divExact(w.dim(2), 2), 2 }).bitCast(.u8);
        },
    };
}

const PreparedScale = struct {
    tensor: ?Tensor,
    is_f32: bool,
};

fn prepareScale(linear: nn.Linear, mode: QuantMode, k: i64) PreparedScale {
    const q = linear.quantization orelse return .{ .tensor = null, .is_f32 = false };
    const s = q.scales;
    return switch (mode) {
        .none => .{ .tensor = null, .is_f32 = false },
        .nvfp4, .mxfp8, .mxfp4 => blk: {
            const group: i64 = if (mode == .nvfp4) 16 else 32;
            stdx.debug.assert(s.dim(2) * group == k, "metal moe expected one {s} scale per {} of {} columns, got {f}", .{ @tagName(mode), group, k, s.shape() });
            break :blk .{ .tensor = s.bitCast(.u8), .is_f32 = false };
        },
        .fp8_block128, .fp8_per_channel => switch (s.dtype()) {
            .bf16 => .{ .tensor = s, .is_f32 = false },
            .f32 => .{ .tensor = s, .is_f32 = true },
            else => .{ .tensor = s.convert(.f32), .is_f32 = true },
        },
    };
}

const PreparedGlobalScale = struct {
    tensor: ?Tensor,
    mode: GateUpGScaleMode,
    reciprocal: bool = false,
};

fn prepareGlobalScale(linear: nn.Linear, num_experts: i64) PreparedGlobalScale {
    const q = linear.quantization orelse return .{ .tensor = null, .mode = .none };
    const gs = q.global_scale orelse return .{ .tensor = null, .mode = .none };
    const s = gs.value.convert(.f32);
    const flat = if (s.shape().count() == 1) s.asScalar() else s;
    const reciprocal = gs.operation == .divide;
    if (flat.rank() == 0) {
        return .{ .tensor = flat.broad(zml.Shape.init(.{num_experts}, .f32)), .mode = .per_expert, .reciprocal = reciprocal };
    }
    if (flat.rank() == 1) {
        stdx.debug.assert(flat.dim(0) == num_experts, "metal moe global_scale expected length {}, got {f}", .{ num_experts, flat.shape() });
        return .{ .tensor = flat, .mode = .per_expert, .reciprocal = reciprocal };
    }
    stdx.debug.assert(flat.rank() == 2 and flat.dim(0) == num_experts and flat.dim(1) == 2, "metal moe expected global_scale [E] or [E, 2], got {f}", .{flat.shape()});
    return .{ .tensor = flat, .mode = .per_expert_pair, .reciprocal = reciprocal };
}

fn applyGlobalScaleHlo(output: Tensor, gs: PreparedGlobalScale, expert_ids: Tensor) Tensor {
    const scale = gs.tensor orelse return output.convert(.f32);
    const safe_ids = expert_ids.maximum(.scalar(0, .i32));
    const tagged_scale = if (gs.mode == .per_expert_pair) scale.withTags(.{ .expert, .proj }) else scale.withTags(.{.expert});
    var selected = tagged_scale.gather(.{ .expert = safe_ids }, .{});
    if (gs.mode == .per_expert_pair) {
        const mid = @divExact(output.dim(.out), 2);
        selected = selected.appendAxes(.{.mid})
            .broad(zml.Shape.init(.{ .r = output.dim(.r), .proj = 2, .mid = mid }, .f32))
            .merge(.{ .out = .{ .proj, .mid } });
    }
    const mult = if (gs.reciprocal) Tensor.scalar(1.0, .f32).broad(selected.shape()).div(selected) else selected;
    return output.convert(.f32).mul(mult.broad(output.shape().withDtype(.f32)));
}

/// The activations Triton multiplies, in BF16, which holds them exactly.
fn emulateInput(x: Tensor, axis: anytype, mode: QuantMode, linear: nn.Linear, opts: GlobalOptions) Tensor {
    const rows = (if (x.dtype() == .bf16) x else x.convert(.bf16).optimizationBarrier()).convert(.f32);
    const values = switch (mode) {
        .nvfp4 => emulateNvfp4(rows, axis, if (linear.quantization) |q| q.input_scale else null, opts.nvfp4_input_scale),
        .mxfp8 => emulateMxfp8(rows, axis),
        else => unreachable,
    };
    return values.convert(.bf16);
}

fn emulateNvfp4(rows: Tensor, axis: anytype, input_scale: ?Quantization.GlobalScale, strategy: quantization.Nvfp4QuantizationStrategy) Tensor {
    if (strategy == .largest_maps_to_six) {
        if (input_scale) |gs| {
            const global = gs.asMultiplier().asScalar();
            const blocks = rows.div(global).splitAxis(axis, .{ .sc = -1, .blk = quantization.nvfp4_block_size });
            const scale = blocks.abs().max(.blk).scale(1.0 / 6.0)
                .minimum(.scalar(448, .f32))
                .convert(.f8e4m3fn).optimizationBarrier().convert(.f32).broad(blocks.shape());
            const divisor = scale.cmp(.NE, .scalar(0, .f32)).select(scale, Tensor.scalar(1, .f32).broad(scale.shape()));
            return quantization.roundE2m1(blocks.div(divisor)).mul(scale).reshape(rows.shape()).mul(global);
        }
    }
    const row_scale = quantization.nvfp4RowScale(rows, axis).broad(rows.shape());
    const blocks = rows.div(row_scale).splitAxis(axis, .{ .sc = -1, .blk = quantization.nvfp4_block_size });
    const six = nvfp4Candidate(blocks, 6);
    const values = switch (strategy) {
        .largest_maps_to_six => six.values,
        .best_of_four_or_six => blk: {
            const four = nvfp4Candidate(blocks, 4);
            break :blk four.err.cmp(.LT, six.err).broad(blocks.shape().withDtype(.bool)).select(four.values, six.values);
        },
    };
    return values.reshape(rows.shape()).mul(row_scale);
}

fn nvfp4Candidate(blocks: Tensor, value_max: f32) struct { values: Tensor, err: Tensor } {
    const amax = blocks.abs().max(.blk).scale(1.0 / value_max);
    const scale = quantization.roundE4m3Normal(amax.clamp(.scalar(0x1p-6, .f32), .scalar(448, .f32))).broad(blocks.shape());
    const values = quantization.roundE2m1(blocks.div(scale)).mul(scale);
    return .{ .values = values, .err = values.sub(blocks).abs().sum(.blk) };
}

fn emulateMxfp8(rows: Tensor, axis: anytype) Tensor {
    const blocks = rows.splitAxis(axis, .{ .sc = -1, .blk = quantization.mx_block_size });
    const scale = quantization.ceilPowerOfTwo(blocks.abs().max(.blk).maximum(.scalar(1e-10, .f32)).scale(1.0 / 448.0)).broad(blocks.shape());
    const values = blocks.div(scale).clamp(.scalar(-448, .f32), .scalar(448, .f32)).convert(.f8e4m3fn).optimizationBarrier().convert(.f32);
    return values.mul(scale).reshape(rows.shape());
}

fn makeActCfg(
    act: ActSpec,
    gu_gscale: PreparedGlobalScale,
    dn_gscale: PreparedGlobalScale,
    rw_mode: RouteWeightMode,
    round_act: bool,
    output_f32: bool,
    scale_f32: bool,
) ActCfg {
    return .{
        .kind = act.kind,
        .has_limit = act.has_limit,
        .has_bias = act.has_bias,
        .gu_gscale_mode = gu_gscale.mode,
        .gu_gscale_reciprocal = gu_gscale.reciprocal,
        .has_down_gscale = dn_gscale.mode != .none,
        .dn_gscale_reciprocal = dn_gscale.reciprocal,
        .rw_mode = rw_mode,
        .round_act = round_act,
        .output_f32 = output_f32,
        .scale_f32 = scale_f32,
    };
}

/// Shared launch bundle for GEMV and QMM projection dispatches.
const ProjSpec = struct {
    x: Tensor,
    w: Tensor,
    scale: PreparedScale,
    route_weights: Tensor,
    gu_gscale: PreparedGlobalScale,
    dn_gscale: PreparedGlobalScale,
    out_shape: zml.Shape,
    mode: QuantMode,
    act_dtype: zml.DataType,
    act: ActSpec,
    rw_mode: RouteWeightMode,
    round_act: bool,
    output_f32: bool,
    params: MoeKernelParams,

    fn scaleTensor(self: ProjSpec) Tensor {
        return self.scale.tensor orelse self.x;
    }

    fn guGScaleTensor(self: ProjSpec) Tensor {
        return self.gu_gscale.tensor orelse self.route_weights;
    }

    fn dnGScaleTensor(self: ProjSpec) Tensor {
        return self.dn_gscale.tensor orelse self.route_weights;
    }

    fn actCfg(self: ProjSpec) ActCfg {
        return makeActCfg(
            self.act,
            self.gu_gscale,
            self.dn_gscale,
            self.rw_mode,
            self.round_act,
            self.output_f32,
            self.scale.is_f32,
        );
    }
};

const ArgsortTilesResult = struct {
    order: Tensor,
    tile_table: Tensor,
    max_tiles: u32,
};

fn runArgsortTiles(
    routes: Tensor,
    num_routes: i64,
    num_experts: i64,
    bm_steel: i32,
    bm_nax: ?i32,
) ArgsortTilesResult {
    const min_bm: i64 = if (bm_nax) |bn| @min(bm_steel, bn) else bm_steel;
    const max_tiles_i64: i64 = if (min_bm <= 0)
        @min(num_experts, num_routes)
    else
        @min(num_routes, num_experts + @divTrunc(num_routes + min_bm - 1, min_bm));
    const max_tiles: u32 = @intCast(@max(max_tiles_i64, 1));

    const order_shape = zml.Shape.init(.{ .r = num_routes }, .i32);
    const table_shape = zml.Shape.init(.{ .tile = max_tiles, .field = 4 }, .i32);

    const makeOpts = struct {
        fn build(nr: i64, ne: i64, bm: i32, mt: u32) routing_k.ArgsortTiles.Kernel.CallOpts {
            return .{
                .cfg = .{},
                .grid = .{ 1, 1, 1 },
                .threadgroup = .{ 256, 1, 1 },
                .threadgroup_memory = routing_k.ArgsortTiles.threadgroup_memory,
                .constants = .{ .dims = .of([4]i32{ @intCast(nr), @intCast(ne), bm, @intCast(mt) }) },
            };
        }
    }.build;

    const steel_opts = makeOpts(num_routes, num_experts, bm_steel, max_tiles);
    const out = if (bm_nax) |bn|
        if (bn == bm_steel)
            routing_k.ArgsortTiles.Kernel.call(.{ .expert_ids = routes }, .{ .order = order_shape, .tile_table = table_shape }, steel_opts)
        else
            metal.callDual(
                routing_k.ArgsortTiles.Kernel,
                routing_k.ArgsortTiles.Kernel,
                .{ .expert_ids = routes },
                .{ .order = order_shape, .tile_table = table_shape },
                steel_opts,
                makeOpts(num_routes, num_experts, bn, max_tiles),
            )
    else
        routing_k.ArgsortTiles.Kernel.call(.{ .expert_ids = routes }, .{ .order = order_shape, .tile_table = table_shape }, steel_opts);

    return .{ .order = out.order, .tile_table = out.tile_table, .max_tiles = max_tiles };
}

const ArgsortPackedResult = struct {
    order: Tensor,
    sorted_experts: Tensor,
    num_tiles: u32,
};

fn runArgsortPacked(routes: Tensor, num_routes: i64, num_experts: i64) ArgsortPackedResult {
    const r_shape = zml.Shape.init(.{ .r = num_routes }, .i32);
    const out = routing_k.ArgsortPacked.Kernel.call(
        .{ .expert_ids = routes },
        .{ .order = r_shape, .sorted_experts = r_shape },
        .{
            .cfg = .{},
            .grid = .{ 1, 1, 1 },
            .threadgroup = .{ 256, 1, 1 },
            .threadgroup_memory = routing_k.ArgsortPacked.threadgroup_memory,
            .constants = .{ .dims = .of([4]i32{ @intCast(num_routes), @intCast(num_experts), 0, 0 }) },
        },
    );
    const num_tiles: u32 = @intCast(@max(@divTrunc(num_routes + 15, 16), 1));
    return .{ .order = out.order, .sorted_experts = out.sorted_experts, .num_tiles = num_tiles };
}

fn runReduceTopK(
    down_out_f32: Tensor,
    routes: Tensor,
    num_tokens: i64,
    topk: i64,
    d: i64,
    num_experts: i64,
    out_dtype: zml.DataType,
) Tensor {
    const vec_cols = ceilDivU32(d, 4);
    const tg_x: u32 = @min(vec_cols, 128);
    const out_shape = zml.Shape.init(.{ .t = num_tokens, .d = d }, out_dtype);
    return routing_k.ReduceTopK.Kernel.call(
        .{ .down_out = down_out_f32, .expert_ids = routes },
        .{ .out = out_shape },
        .{
            .cfg = .{ .out_scalar = actScalar(out_dtype) },
            .grid = .{ ceilDivU32(vec_cols, tg_x), @intCast(num_tokens), 1 },
            .threadgroup = .{ tg_x, 1, 1 },
            .constants = .{ .dims = .of([4]i32{ @intCast(num_tokens), @intCast(topk), @intCast(d), @intCast(num_experts) }) },
        },
    ).out;
}

fn runActivate(
    gu_out: Tensor,
    routes: Tensor,
    order: Tensor,
    route_weights: Tensor,
    gu_gscale: PreparedGlobalScale,
    num_routes: i64,
    intermediate: i64,
    num_experts: i64,
    act_dtype: zml.DataType,
    act: ActSpec,
    rw_mode: RouteWeightMode,
    use_order: bool,
) Tensor {
    const vec_cols = ceilDivU32(intermediate, 4);
    const tg_x: u32 = @min(vec_cols, 128);
    const out_shape = zml.Shape.init(.{ .r = num_routes, .out = intermediate }, act_dtype);
    return routing_k.Activate.Kernel.call(
        .{
            .gu_out = gu_out,
            .expert_ids = routes,
            .order = order,
            .route_weights = route_weights,
            .gu_gscale = gu_gscale.tensor orelse route_weights,
        },
        .{ .out = out_shape },
        .{
            .cfg = .{
                .act_scalar = actScalar(act_dtype),
                .act = makeActCfg(act, gu_gscale, .{ .tensor = null, .mode = .none }, rw_mode, false, false, false),
                .use_order = use_order,
            },
            .grid = .{ ceilDivU32(vec_cols, tg_x), @intCast(num_routes), 1 },
            .threadgroup = .{ tg_x, 1, 1 },
            .constants = .{
                .p = .of(MoeActParams{
                    .r = @intCast(num_routes),
                    .i = @intCast(intermediate),
                    .e = @intCast(num_experts),
                    .act_param0 = act.param0,
                    .act_param1 = act.param1,
                }),
            },
        },
    ).out;
}

fn launchUnsortedGemv(expert_ids: Tensor, spec: ProjSpec, comptime fused_down_reduce: bool) Tensor {
    const K = if (fused_down_reduce) gemv.DownReduceGemv.Kernel else gemv.UnsortedGemv.Kernel;
    const sg: u32 = if (fused_down_reduce) 2 else unsortedSimdgroups(spec.mode, spec.act_dtype);
    const grid_y: u32 = if (fused_down_reduce) @intCast(spec.params.num_tokens) else @intCast(spec.params.r);
    return K.call(
        .{
            .x = spec.x,
            .w = spec.w,
            .scale = spec.scaleTensor(),
            .expert_ids = expert_ids,
            .route_weights = spec.route_weights,
            .gu_gscale = spec.guGScaleTensor(),
            .dn_gscale = spec.dnGScaleTensor(),
        },
        .{ .out = spec.out_shape },
        .{
            .cfg = .{ .mode = spec.mode, .act_scalar = actScalar(spec.act_dtype), .act = spec.actCfg(), .sg = sg },
            .grid = .{ ceilDivU32(spec.params.n, @as(i64, sg) * 4), grid_y, 1 },
            .threadgroup = .{ sg * 32, 1, 1 },
            .constants = .{ .p = .of(spec.params) },
        },
    ).out;
}

fn launchGroupedGemv(plan: ArgsortTilesResult, spec: ProjSpec) Tensor {
    const sg: u32 = 4;
    return gemv.GroupedGemv.Kernel.call(
        .{
            .x = spec.x,
            .w = spec.w,
            .scale = spec.scaleTensor(),
            .order = plan.order,
            .tile_table = plan.tile_table,
            .route_weights = spec.route_weights,
            .gu_gscale = spec.guGScaleTensor(),
            .dn_gscale = spec.dnGScaleTensor(),
        },
        .{ .out = spec.out_shape },
        .{
            .cfg = .{
                .mode = spec.mode,
                .act_scalar = actScalar(spec.act_dtype),
                .act = spec.actCfg(),
                .sg = sg,
            },
            .grid = .{ ceilDivU32(spec.params.n, @as(i64, sg) * 4), plan.max_tiles, 1 },
            .threadgroup = .{ sg * 32, 1, 1 },
            .constants = .{ .p = metal.Constant.of(spec.params) },
        },
    ).out;
}

fn makeQmmOpts(comptime tier: qmm.Tier, comptime packed_mode: bool, bm: u32, grid_y: u32, spec: ProjSpec) qmm.Qmm(tier, packed_mode).Kernel.CallOpts {
    const act_sc = actScalar(spec.act_dtype);
    return .{
        .cfg = if (packed_mode)
            .{ .mode = spec.mode, .act_scalar = act_sc, .act = spec.actCfg() }
        else
            .{ .mode = spec.mode, .act_scalar = act_sc, .act = spec.actCfg(), .bm = bm },
        .grid = .{ ceilDivU32(spec.params.n, qmm.bnForBm(tier, bm)), grid_y, 1 },
        .threadgroup = .{ qmm.tgpForBm(tier, bm), 1, 1 },
        .threadgroup_memory = qmm.threadgroupMemory(tier, bm, act_sc, packed_mode),
        .constants = .{ .p = metal.Constant.of(spec.params) },
    };
}

fn launchDualTierQmm(comptime packed_mode: bool, plan: anytype, bm_steel: u32, bm_nax: ?u32, spec: ProjSpec) Tensor {
    const SteelK = qmm.Qmm(.steel, packed_mode).Kernel;
    const NaxK = qmm.Qmm(.nax, packed_mode).Kernel;
    const grid_y = if (packed_mode) plan.num_tiles else plan.max_tiles;
    const inputs: SteelK.Inputs = if (packed_mode) .{
        .x = spec.x,
        .w = spec.w,
        .scale = spec.scaleTensor(),
        .order = plan.order,
        .sorted_experts = plan.sorted_experts,
        .route_weights = spec.route_weights,
        .gu_gscale = spec.guGScaleTensor(),
        .dn_gscale = spec.dnGScaleTensor(),
    } else .{
        .x = spec.x,
        .w = spec.w,
        .scale = spec.scaleTensor(),
        .order = plan.order,
        .tile_table = plan.tile_table,
        .route_weights = spec.route_weights,
        .gu_gscale = spec.guGScaleTensor(),
        .dn_gscale = spec.dnGScaleTensor(),
    };
    const steel_opts = makeQmmOpts(.steel, packed_mode, bm_steel, grid_y, spec);
    if (bm_nax) |bm_n| {
        const nax_opts = makeQmmOpts(.nax, packed_mode, bm_n, grid_y, spec);
        return metal.callDual(SteelK, NaxK, inputs, .{ .out = spec.out_shape }, steel_opts, nax_opts).out;
    }
    return SteelK.call(inputs, .{ .out = spec.out_shape }, steel_opts).out;
}

const SortedPlan = union(enum) {
    packed_bm16: struct { plan: ArgsortPackedResult, use_nax: bool },
    grouped_gemv: ArgsortTilesResult,
    dual_tier_qmm: struct { plan: ArgsortTilesResult, bm_steel: i32, bm_nax: ?i32 },

    fn order(self: SortedPlan) Tensor {
        return switch (self) {
            .packed_bm16 => |p| p.plan.order,
            .grouped_gemv => |p| p.order,
            .dual_tier_qmm => |p| p.plan.order,
        };
    }

    fn launch(self: SortedPlan, spec: ProjSpec) Tensor {
        return switch (self) {
            .packed_bm16 => |p| launchDualTierQmm(true, p.plan, 16, if (p.use_nax) 16 else null, spec),
            .grouped_gemv => |p| launchGroupedGemv(p, spec),
            .dual_tier_qmm => |p| launchDualTierQmm(false, p.plan, @intCast(p.bm_steel), if (p.bm_nax) |b| @intCast(b) else null, spec),
        };
    }
};

pub fn fusedExperts(
    hidden_states: zml.Tensor,
    routing: LocalRouting,
    gate_up_: nn.Linear,
    down_: nn.Linear,
    opts: GlobalOptions,
) zml.Tensor {
    return fusedExpertsImpl(hidden_states, routing, gate_up_, down_, opts, false);
}

/// Multi-expert packed BM=16 segment QMM entry point (both NAX and Steel).
/// Kept exposed for direct verification & benchmarking alongside the empirically
/// optimal default routing in `fusedExperts`.
pub fn fusedExpertsPacked(
    hidden_states: zml.Tensor,
    routing: LocalRouting,
    gate_up_: nn.Linear,
    down_: nn.Linear,
    opts: GlobalOptions,
) zml.Tensor {
    return fusedExpertsImpl(hidden_states, routing, gate_up_, down_, opts, true);
}

fn fusedExpertsImpl(
    hidden_states: zml.Tensor,
    routing: LocalRouting,
    gate_up_: nn.Linear,
    down_: nn.Linear,
    opts: GlobalOptions,
    force_packed_bm16: bool,
) zml.Tensor {
    stdx.debug.assert(gate_up_.bias == null, "metal backend doesn't support gate_up bias", .{});
    stdx.debug.assert(down_.bias == null, "metal backend doesn't support down bias", .{});
    stdx.debug.assert(opts.normalize.per_route_after_down == null, "metal backend does not support normalize.per_route_after_down", .{});

    const mode = quantMode(gate_up_.quantizationScheme());
    const down_mode = quantMode(down_.quantizationScheme());
    stdx.debug.assert(mode == down_mode, "metal backend expected gate_up and down quantization to match, got {} and {}", .{ mode, down_mode });

    const d = hidden_states.dim(.d);
    const num_tokens = hidden_states.dim(.t);
    const topk = routing.ids.dim(.topk);
    const num_routes = num_tokens * topk;
    const gate_up_n = gate_up_.weight.dim(1);
    const act = activationSpec(opts.activation);
    const intermediate = if (act.isGated()) @divExact(gate_up_n, 2) else gate_up_n;
    const out_d = down_.weight.dim(1);

    const num_experts = gate_up_.weight.dim(0);
    const gate_up_w = prepareWeightBytes(gate_up_, mode);
    const down_w = prepareWeightBytes(down_, mode);
    const gate_up_scale = prepareScale(gate_up_, mode, d);
    const down_scale = prepareScale(down_, mode, intermediate);
    const gate_up_gscale = prepareGlobalScale(gate_up_, num_experts);
    const down_gscale = prepareGlobalScale(down_, num_experts);
    stdx.debug.assert(down_gscale.mode != .per_expert_pair, "metal moe expected a scalar or [E] down global_scale", .{});

    switch (mode) {
        .none => {
            stdx.debug.assert(gate_up_scale.tensor == null and down_scale.tensor == null, "metal backend expected scales to be null for unquantized weights", .{});
            stdx.debug.assert(gate_up_gscale.mode == .none and down_gscale.mode == .none, "metal backend expected global scales to be null for unquantized weights", .{});
            const is_valid = switch (hidden_states.dtype()) {
                .bf16, .f16, .f32 => true,
                else => false,
            };
            stdx.debug.assert(is_valid, "metal backend expected hidden_states dtype bf16/f16/f32, got {}", .{hidden_states.dtype()});
        },
        .fp8_block128, .fp8_per_channel, .mxfp8, .mxfp4, .nvfp4 => {
            stdx.debug.assert(gate_up_scale.tensor != null and down_scale.tensor != null, "metal backend expected quantized weight scales to be non-null", .{});
            stdx.debug.assert(hidden_states.dtype() == .bf16, "metal backend expected bf16 hidden_states for quantized experts, got {}", .{hidden_states.dtype()});
        },
    }

    const is_topk_weights_valid_dtype = switch (routing.weights.dtype()) {
        .bf16, .f16, .f32 => true,
        else => false,
    };
    stdx.debug.assert(is_topk_weights_valid_dtype, "metal backend expected topk_weights dtype bf16/f16/f32, got {}", .{routing.weights.dtype()});
    stdx.debug.assert(routing.ids.dtype() == .i32, "metal backend expected topk_ids dtype i32, got {}", .{routing.ids.dtype()});

    const act_dtype: zml.DataType = switch (mode) {
        .none => hidden_states.dtype(),
        else => .bf16,
    };
    const quantize_input = opts.quantize_input and switch (mode) {
        .nvfp4, .mxfp8 => true,
        else => false,
    };

    const routes = routing.ids.reshape(.{ .token = num_tokens, .topk = topk }).withTags(.{ .token, .topk })
        .merge(.{ .r = .{ .token, .topk } }).convert(.i32);
    const route_weights = routing.weights.reshape(.{ .token = num_tokens, .topk = topk }).withTags(.{ .token, .topk })
        .merge(.{ .r = .{ .token, .topk } }).convert(.f32);

    const hidden = hidden_states.reshape(.{ .token = num_tokens, .d = d }).withTags(.{ .token, .d });
    const tokens = if (quantize_input) emulateInput(hidden, .d, mode, gate_up_, opts) else hidden.convert(act_dtype);

    const rw_mode: RouteWeightMode = switch (opts.routing_weight_placement) {
        .before_down => .before_down,
        .after_down => .after_down,
    };
    const none_act: ActSpec = .{ .kind = .none };
    const no_gscale: PreparedGlobalScale = .{ .tensor = null, .mode = .none };

    const gu_shape = zml.Shape.init(.{ .r = num_routes, .out = gate_up_n }, act_dtype);
    const down_f32_shape = zml.Shape.init(.{ .r = num_routes, .d = out_d }, .f32);
    const gu_spec: ProjSpec = .{
        .x = tokens,
        .w = gate_up_w,
        .scale = gate_up_scale,
        .route_weights = route_weights,
        .gu_gscale = no_gscale,
        .dn_gscale = no_gscale,
        .out_shape = gu_shape,
        .mode = mode,
        .act_dtype = act_dtype,
        .act = none_act,
        .rw_mode = .none,
        .round_act = false,
        .output_f32 = false,
        .params = .{
            .r = @intCast(num_routes),
            .k = @intCast(d),
            .n = @intCast(gate_up_n),
            .e = @intCast(num_experts),
            .topk = @intCast(topk),
            .num_tokens = @intCast(num_tokens),
            .stride_x_is_token = 1,
            .scatter_out_by_order = 0,
            .act_param0 = 0,
            .act_param1 = 0,
        },
    };

    // =========================================================================
    // Regime 1: BS=1 / Small-R (R<=16) / E>512 Unsorted Decode (ZERO sort!)
    // =========================================================================
    const use_packed = force_packed_bm16 and num_experts <= 512;
    if (!use_packed and (num_tokens == 1 or num_routes <= 16 or num_experts > 512)) {
        const gu_out = launchUnsortedGemv(routes, gu_spec, false);

        const use_fused_down_reduce = (num_tokens <= 2 and topk <= 16);
        const pre_activate = !use_fused_down_reduce and (num_routes >= 32);

        const down_input = if (quantize_input) blk: {
            var activated = opts.activation.applyActivation(applyGlobalScaleHlo(gu_out, gate_up_gscale, routes), .concatenated);
            if (opts.routing_weight_placement == .before_down) {
                activated = activated.mul(route_weights.broad(activated.shape()));
            }
            break :blk emulateInput(activated, .out, mode, down_, opts);
        } else if (pre_activate)
            runActivate(gu_out, routes, routes, route_weights, gate_up_gscale, num_routes, intermediate, num_experts, act_dtype, act, rw_mode, false)
        else
            gu_out;

        const down_pre_done = quantize_input or pre_activate;
        const down_act = if (down_pre_done) none_act else act;
        const down_spec: ProjSpec = .{
            .x = down_input,
            .w = down_w,
            .scale = down_scale,
            .route_weights = route_weights,
            .gu_gscale = if (down_pre_done) no_gscale else gate_up_gscale,
            .dn_gscale = down_gscale,
            .out_shape = if (use_fused_down_reduce) zml.Shape.init(.{ .t = num_tokens, .d = out_d }, act_dtype) else down_f32_shape,
            .mode = mode,
            .act_dtype = act_dtype,
            .act = down_act,
            .rw_mode = if (down_pre_done and opts.routing_weight_placement == .before_down) .none else rw_mode,
            .round_act = true,
            .output_f32 = !use_fused_down_reduce,
            .params = .{
                .r = @intCast(num_routes),
                .k = @intCast(intermediate),
                .n = @intCast(out_d),
                .e = @intCast(num_experts),
                .topk = @intCast(topk),
                .num_tokens = @intCast(num_tokens),
                .stride_x_is_token = 0,
                .scatter_out_by_order = 0,
                .act_param0 = down_act.param0,
                .act_param1 = down_act.param1,
            },
        };

        // Fuse topk reduction directly into down_proj for BS=1..2 decode -> 2 dispatches/layer!
        if (use_fused_down_reduce) {
            return launchUnsortedGemv(routes, down_spec, true);
        }
        const down_f32 = launchUnsortedGemv(routes, down_spec, false);
        return runReduceTopK(down_f32, routes, num_tokens, topk, out_d, num_experts, act_dtype);
    }

    // =========================================================================
    // Sorted Regimes (E <= 512):
    //   - Optional Multi-Expert Packed BM=16 Segment QMM (NAX + Steel)
    //   - Regime 2 (BS=4..32 Batched Decode & Sparse avg_r < 4): Grouped GEMV
    //   - Regime 3 (Prefill R >= 128 & avg_r >= 4): Dual-Tier NAX/Steel QMM
    // =========================================================================
    const sorted_plan: SortedPlan = if (use_packed) .{
        .packed_bm16 = .{
            .plan = runArgsortPacked(routes, num_routes, num_experts),
            .use_nax = (act_dtype != .f32),
        },
    } else blk: {
        const avg_r = @divTrunc(num_routes, num_experts);
        if (!(num_routes >= 128 and avg_r >= 4)) {
            break :blk .{ .grouped_gemv = runArgsortTiles(routes, num_routes, num_experts, 0, null) };
        }
        // Steel uses bm16 (BM=16, BN=32) up to avg_r < 24; NAX uses high-occupancy
        // bm32 (BN=64, iters=1, <14KB shmem) down to avg_r >= 4 and bm64 for avg_r >= 40.
        const bm_steel: i32 = if (avg_r >= 24) 32 else 16;
        const bm_nax: ?i32 = if (act_dtype == .f32) null else if (avg_r >= 40) 64 else 32;
        break :blk .{ .dual_tier_qmm = .{
            .plan = runArgsortTiles(routes, num_routes, num_experts, bm_steel, bm_nax),
            .bm_steel = bm_steel,
            .bm_nax = bm_nax,
        } };
    };

    const gu_out = sorted_plan.launch(gu_spec);
    const order = sorted_plan.order();

    const down_input = if (quantize_input) blk: {
        const sorted_ids = routes.gather(.{ .r = order.withTags(.{.sorted}) }, .{}).rename(.{ .sorted = .r });
        const sorted_rw = route_weights.gather(.{ .r = order.withTags(.{.sorted}) }, .{}).rename(.{ .sorted = .r });
        var activated = opts.activation.applyActivation(applyGlobalScaleHlo(gu_out, gate_up_gscale, sorted_ids), .concatenated);
        if (opts.routing_weight_placement == .before_down) {
            activated = activated.mul(sorted_rw.broad(activated.shape()));
        }
        break :blk emulateInput(activated, .out, mode, down_, opts);
    } else runActivate(gu_out, routes, order, route_weights, gate_up_gscale, num_routes, intermediate, num_experts, act_dtype, act, rw_mode, true);

    const down_f32 = sorted_plan.launch(.{
        .x = down_input,
        .w = down_w,
        .scale = down_scale,
        .route_weights = route_weights,
        .gu_gscale = no_gscale,
        .dn_gscale = down_gscale,
        .out_shape = down_f32_shape,
        .mode = mode,
        .act_dtype = act_dtype,
        .act = none_act,
        .rw_mode = if (opts.routing_weight_placement == .before_down) .none else rw_mode,
        .round_act = true,
        .output_f32 = true,
        .params = .{
            .r = @intCast(num_routes),
            .k = @intCast(intermediate),
            .n = @intCast(out_d),
            .e = @intCast(num_experts),
            .topk = @intCast(topk),
            .num_tokens = @intCast(num_tokens),
            .stride_x_is_token = 0,
            .scatter_out_by_order = 1,
            .act_param0 = 0,
            .act_param1 = 0,
        },
    });
    return runReduceTopK(down_f32, routes, num_tokens, topk, out_d, num_experts, act_dtype);
}

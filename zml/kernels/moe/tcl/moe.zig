//! TCL kernel schedules for Furiosa RNGD fused experts.
const std = @import("std");

const builder = @import("dsl/tcl/builder");

const zml = @import("zml/core");
const tcl = zml.kernel.tcl;
const api = @import("zml/kernels/moe/api");
const ActivationKind = api.ActivationKind;
const RoutingWeightPlacement = api.RoutingWeightPlacement;

pub const Format = enum {
    bf16,
    fp8_block128,
    fp8_block32,
    mxfp8,
    nvfp4,

    pub fn isQuantized(self: Format) bool {
        return self != .bf16;
    }

    pub fn isFp8(self: Format) bool {
        return self == .fp8_block128 or self == .fp8_block32;
    }

    pub fn usesFp8Act(self: Format) bool {
        return self == .fp8_block128 or self == .fp8_block32 or self == .mxfp8;
    }

    pub fn is1dKScale(self: Format) bool {
        return self == .mxfp8 or self == .nvfp4;
    }

    pub fn hasGlobalScale(self: Format) bool {
        return self == .nvfp4;
    }

    pub fn blockSize(self: Format) i64 {
        return switch (self) {
            .bf16 => unreachable,
            .fp8_block128 => 128,
            .fp8_block32, .mxfp8 => 32,
            .nvfp4 => 16,
        };
    }

    pub fn weightDType(self: Format) tcl.DType {
        return switch (self) {
            .bf16 => .bf16,
            .fp8_block128, .fp8_block32, .mxfp8 => .f8_e4,
            .nvfp4 => .f4_e2,
        };
    }
};

/// Dispatch in `tcl.zig` uses the first matching schedule.
///
/// - `.per_route` for quantized formats up to 4 tokens (activation-stationary straight-line,
///   no loop) and for BF16 when `num_tokens * top_k <= local_num_experts`.
///   Gather weights for each route to avoid the overhead of grouping routes.
/// - `.blockwise` otherwise (including quantized `T >= 5`, using `BB = 8` for `T = 5..128`
///   and stepping up to `BB = 64` for large skewed prefill). Hoists FP8 input quantization
///   before scatter, packs routed tokens into expert-major blocks, optionally fuses the dense
///   shared expert, and gathers results back by route.
/// - `.small_batch` (legacy explicit schedule): run each selected expert on the whole batch.
pub const Schedule = enum { per_route, blockwise, small_batch };

pub const GateUpLayout = enum {
    /// Concatenated 3D `[E, 2 * I, D]` (`gate` then `up`).
    concat_3d,
    /// Pre-stacked 4D `[E, 2, I, D]` (Expert-TP; avoids any HLO 4D->3D reshape).
    concat_4d,
    /// Separate 3D `gate [E, I, D]` and `up [E, I, D]`.
    split,
};

pub const DownLayout = enum {
    /// Standard checkpoint layout `[E, D, I]` (rows of `I` elements).
    di,
    /// Transposed layout `[E, I, D]` (rows of `D` elements for 256B-aligned HBM3 bursts when `I_local` is narrow/unaligned).
    id,
};

pub const AuxBranch = enum {
    none,
    /// Fuses a dense BF16 shared expert + sigmoid gate, returning `routed + shared * gate` (`[T, D]`).
    shared_bf16,
    /// Fuses a dense BF16 shared expert without a scalar sigmoid gate, returning `routed + shared` (`[T, D]`).
    shared_bf16_ungated,
    /// Fuses a dense FP8 block-128 shared expert + sigmoid gate, returning `routed + shared * gate` (`[T, D]`).
    shared_fp8,
    /// Fuses a dense FP8 block-32 shared expert + sigmoid gate, returning `routed + shared * gate` (`[T, D]`).
    shared_fp8_block32,
    /// Fuses a parallel BF16 dense MLP down projection (`mlp_act [T, IM] @ mlp_down [D, IM]`),
    /// returning `[2, T, D]` (`[mlp_partial, moe_partial]`) for one consumer-fused AllReduce.
    parallel_down_bf16,
};

pub const Cfg = struct {
    num_tokens: i64,
    top_k: i64,
    local_num_experts: i64,
    hidden_size: i64,
    expert_intermediate_size: i64,
    weight_scale_dtype: tcl.DType = .bf16,
    activation: ActivationKind = .swiglu,
    swiglu_limit: ?f32 = null,
    gate_cap: ?f32 = null,
    up_cap: ?f32 = null,
    routing_weight_placement: RoutingWeightPlacement = .after_down,
    shared_intermediate_size: ?i64 = null,
    shared_scale_dtype: tcl.DType = .bf16,
    parallel_down_intermediate_size: ?i64 = null,
    /// True when `local_num_experts == global_num_experts` (no EP nonlocal `-1 -> 0`
    /// ID remapping, so each token's `top_k` expert IDs are distinct in `0..E-1`).
    all_experts_local: bool = false,
};

const base_inputs: []const [:0]const u8 = &.{ "x", "ids", "w", "gate_up", "down" };
const split_base_inputs: []const [:0]const u8 = &.{ "x", "ids", "w", "gate", "up", "down" };
const scale_inputs: []const [:0]const u8 = &.{ "gate_up_scale", "down_scale" };
const split_scale_inputs: []const [:0]const u8 = &.{ "gate_scale", "up_scale", "down_scale" };
const global_scale_inputs: []const [:0]const u8 = &.{ "gate_up_global_scale", "down_global_scale" };
const split_global_scale_inputs: []const [:0]const u8 = &.{ "gate_global_scale", "up_global_scale", "down_global_scale" };
const shared_base_inputs: []const [:0]const u8 = &.{ "shared_gate_up", "shared_down", "shared_gate_w" };
const shared_ungated_inputs: []const [:0]const u8 = &.{ "shared_gate_up", "shared_down" };
const shared_scale_inputs: []const [:0]const u8 = &.{ "shared_gate_up_scale", "shared_down_scale" };
const parallel_down_inputs: []const [:0]const u8 = &.{ "mlp_act", "mlp_down" };

pub fn Kernel(comptime format: Format, comptime schedule: Schedule) type {
    return KernelWithOpts(format, schedule, .concat_3d, .none);
}

fn auxSharedFormat(comptime aux: AuxBranch) ?Format {
    return switch (aux) {
        .shared_bf16, .shared_bf16_ungated => .bf16,
        .shared_fp8 => .fp8_block128,
        .shared_fp8_block32 => .fp8_block32,
        .none, .parallel_down_bf16 => null,
    };
}

fn auxSharedGated(comptime aux: AuxBranch) bool {
    return switch (aux) {
        .shared_bf16, .shared_fp8, .shared_fp8_block32 => true,
        .none, .shared_bf16_ungated, .parallel_down_bf16 => false,
    };
}

fn inputNames(
    comptime format: Format,
    comptime gate_up_layout: GateUpLayout,
    comptime aux: AuxBranch,
) []const [:0]const u8 {
    const routed_base: []const [:0]const u8 = if (gate_up_layout == .split) split_base_inputs else base_inputs;
    const routed_scales: []const [:0]const u8 = if (comptime format.isQuantized()) (if (gate_up_layout == .split) split_scale_inputs else scale_inputs) else &.{};
    const routed_global_scales: []const [:0]const u8 = if (comptime format.hasGlobalScale()) (if (gate_up_layout == .split) split_global_scale_inputs else global_scale_inputs) else &.{};
    const aux_in: []const [:0]const u8 = switch (aux) {
        .none => &.{},
        .shared_bf16 => shared_base_inputs,
        .shared_bf16_ungated => shared_ungated_inputs,
        .shared_fp8, .shared_fp8_block32 => shared_base_inputs ++ shared_scale_inputs,
        .parallel_down_bf16 => parallel_down_inputs,
    };
    return routed_base ++ routed_scales ++ routed_global_scales ++ aux_in;
}

pub fn KernelWithOpts(
    comptime format: Format,
    comptime schedule: Schedule,
    comptime gate_up_layout: GateUpLayout,
    comptime aux: AuxBranch,
) type {
    return KernelFull(format, schedule, gate_up_layout, .di, aux);
}

pub fn KernelFull(
    comptime format: Format,
    comptime schedule: Schedule,
    comptime gate_up_layout: GateUpLayout,
    comptime down_layout: DownLayout,
    comptime aux: AuxBranch,
) type {
    if (schedule == .small_batch and !format.isQuantized()) {
        @compileError("TCL MoE small-batch schedule requires quantized experts");
    }
    if (aux == .parallel_down_bf16 and schedule != .per_route) {
        @compileError("TCL MoE parallel dense down requires the per-route schedule");
    }
    if (aux != .none and format.is1dKScale()) {
        @compileError("TCL MoE fused auxiliary branch does not support MXFP8/NVFP4");
    }
    if (down_layout == .id and format == .nvfp4) {
        @compileError("TCL MoE NVFP4 requires standard [E, D, I] down layout");
    }
    if (format.isFp8()) {
        if (auxSharedFormat(aux)) |sf| {
            if (sf.isFp8() and sf != format) {
                @compileError("TCL MoE fused FP8 shared expert must match routed FP8 block size");
            }
        }
    }
    const layout_suffix = switch (gate_up_layout) {
        .concat_3d => "",
        .concat_4d => "_4d",
        .split => "_split",
    };
    const down_suffix = switch (down_layout) {
        .di => "",
        .id => "_dn_id",
    };
    const aux_suffix = switch (aux) {
        .none => "",
        .shared_bf16 => "_shared_bf16",
        .shared_bf16_ungated => "_shared_bf16_ungated",
        .shared_fp8 => "_shared_fp8",
        .shared_fp8_block32 => "_shared_fp8_b32",
        .parallel_down_bf16 => "_parallel_down",
    };

    return tcl.Kernel(Cfg, .{
        .name = "moe_" ++ @tagName(schedule) ++ switch (format) {
            .bf16 => "",
            .fp8_block128 => "_fp8",
            .fp8_block32 => "_fp8_b32",
            .mxfp8 => "_mxfp8",
            .nvfp4 => "_nvfp4",
        } ++ layout_suffix ++ down_suffix ++ aux_suffix,
        .inputs = inputNames(format, gate_up_layout, aux),
        .outputs = &.{"y"},
        .run = struct {
            fn run(b: *tcl.Builder, cfg: Cfg) tcl.FinishError!void {
                if (schedule == .per_route) b.fuse();
                configure(b, schedule, cfg.num_tokens >= 64);
                const a: Axes = .init(b, cfg);
                const in = try args(b, a, cfg, format, gate_up_layout, down_layout, aux);
                switch (schedule) {
                    .per_route => try perRoute(b, a, in, cfg, format, gate_up_layout, down_layout, aux),
                    .blockwise => try blockwise(b, a, in, cfg, format, gate_up_layout, down_layout, aux),
                    .small_batch => try smallBatch(b, a, in, cfg, format, gate_up_layout, down_layout, aux),
                }
            }
        }.run,
    });
}

const Axes = struct {
    T: tcl.Axis,
    K: tcl.Axis,
    E: tcl.Axis,
    D: tcl.Axis,
    I: tcl.Axis,
    I2: tcl.Axis,
    S2: tcl.Axis,
    S1: tcl.Axis,

    fn init(b: *tcl.Builder, cfg: Cfg) Axes {
        return .{
            .T = b.axis("T", cfg.num_tokens),
            .K = b.axis("K", cfg.top_k),
            .E = b.axis("E", cfg.local_num_experts),
            .D = b.axis("D", cfg.hidden_size),
            .I = b.axis("I", cfg.expert_intermediate_size),
            .I2 = b.axis("I2", 2 * cfg.expert_intermediate_size),
            .S2 = b.axis("S2", 2),
            .S1 = b.axis("S1", 1),
        };
    }
};

fn args(
    b: *tcl.Builder,
    a: Axes,
    cfg: Cfg,
    comptime format: Format,
    comptime gate_up_layout: GateUpLayout,
    comptime down_layout: DownLayout,
    comptime aux: AuxBranch,
) tcl.FinishError!Args {
    const is_quantized = comptime format.isQuantized();
    const is_fp8 = comptime format.isFp8();
    const is_1d_k = comptime format.is1dKScale();
    const has_gs = comptime format.hasGlobalScale();
    const shared_format = comptime auxSharedFormat(aux);
    const shared_is_fp8 = comptime (shared_format != null and shared_format.?.isFp8());
    const block: i64 = comptime if (is_quantized) format.blockSize() else 128;
    const sblock: i64 = comptime if (shared_is_fp8) shared_format.?.blockSize() else 128;
    const dg_block: i64 = comptime if (is_quantized) block else sblock;
    const weight_dtype: tcl.DType = comptime format.weightDType();
    const IG: tcl.Axis = if (is_quantized) b.axis("IG", @divExact(cfg.expert_intermediate_size, block)) else undefined;
    const DG: tcl.Axis = if (is_quantized or shared_is_fp8) b.axis("DG", @divExact(cfg.hidden_size, dg_block)) else undefined;

    const IS: tcl.Axis = if (shared_format != null) b.axis("IS", cfg.shared_intermediate_size.?) else undefined;
    const IS2: tcl.Axis = if (shared_format != null) b.axis("IS2", 2 * cfg.shared_intermediate_size.?) else undefined;
    const ISG: tcl.Axis = if (shared_is_fp8) b.axis("ISG", @divExact(cfg.shared_intermediate_size.?, sblock)) else undefined;
    const IS2G: tcl.Axis = if (shared_is_fp8) b.axis("IS2G", 2 * @divExact(cfg.shared_intermediate_size.?, sblock)) else undefined;
    const shared_w_dtype: tcl.DType = if (shared_is_fp8) .f8_e4 else .bf16;

    const IM: tcl.Axis = if (aux == .parallel_down_bf16) b.axis("IM", cfg.parallel_down_intermediate_size.?) else undefined;

    const x_s = .{ .dtype = .bf16, .axes = &.{ a.T, a.D } };
    const ids_s = .{ .dtype = .i32, .axes = &.{ a.T, a.K } };
    const w_s = .{ .dtype = .f32, .axes = &.{ a.T, a.K } };
    const gs_s = .{ .dtype = .f32, .axes = &.{a.E} };
    const dn_s = if (down_layout == .id)
        .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } }
    else
        .{ .dtype = weight_dtype, .axes = &.{ a.E, a.D, a.I } };
    const dn_scale_s = if (is_1d_k)
        (if (down_layout == .id)
            .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, a.D } }
        else
            .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, a.D, IG } })
    else if (down_layout == .id)
        .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } }
    else
        .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, DG, IG } };
    const gu_s = if (gate_up_layout == .concat_4d)
        .{ .dtype = weight_dtype, .axes = &.{ a.E, a.S2, a.I, a.D } }
    else
        .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I2, a.D } };
    const gu_scale_s = if (is_1d_k)
        (if (gate_up_layout == .concat_4d)
            .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, a.S2, a.I, DG } }
        else
            .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, a.I2, DG } })
    else if (gate_up_layout == .concat_4d)
        .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, a.S2, IG, DG } }
    else
        .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, if (is_fp8) b.axis("I2G", 2 * @divExact(cfg.expert_intermediate_size, block)) else @as(tcl.Axis, undefined), DG } };
    const split_scale_s = if (is_1d_k)
        .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, a.I, DG } }
    else
        .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } };

    if (aux == .none) {
        if (gate_up_layout != .split) {
            if (format == .bf16) {
                const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate_up = gu_s, .down = dn_s });
                return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down };
            }
            if (has_gs) {
                const t = try b.declareArgs(.{
                    .x = x_s,
                    .ids = ids_s,
                    .w = w_s,
                    .gate_up = gu_s,
                    .down = dn_s,
                    .gate_up_scale = gu_scale_s,
                    .down_scale = dn_scale_s,
                    .gate_up_global_scale = gs_s,
                    .down_global_scale = gs_s,
                });
                return .{
                    .x = t.x,
                    .ids = t.ids,
                    .w = t.w,
                    .gate_up = t.gate_up,
                    .down = t.down,
                    .gate_up_scale = t.gate_up_scale,
                    .down_scale = t.down_scale,
                    .gate_up_global_scale = t.gate_up_global_scale,
                    .down_global_scale = t.down_global_scale,
                };
            }
            const t = try b.declareArgs(.{
                .x = x_s,
                .ids = ids_s,
                .w = w_s,
                .gate_up = gu_s,
                .down = dn_s,
                .gate_up_scale = gu_scale_s,
                .down_scale = dn_scale_s,
            });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .gate_up_scale = t.gate_up_scale, .down_scale = t.down_scale };
        }
        const g_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
        const u_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
        if (format == .bf16) {
            const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate = g_s, .up = u_s, .down = dn_s });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down };
        }
        if (has_gs) {
            const t = try b.declareArgs(.{
                .x = x_s,
                .ids = ids_s,
                .w = w_s,
                .gate = g_s,
                .up = u_s,
                .down = dn_s,
                .gate_scale = split_scale_s,
                .up_scale = split_scale_s,
                .down_scale = dn_scale_s,
                .gate_global_scale = gs_s,
                .up_global_scale = gs_s,
                .down_global_scale = gs_s,
            });
            return .{
                .x = t.x,
                .ids = t.ids,
                .w = t.w,
                .gate = t.gate,
                .up = t.up,
                .down = t.down,
                .gate_scale = t.gate_scale,
                .up_scale = t.up_scale,
                .down_scale = t.down_scale,
                .gate_global_scale = t.gate_global_scale,
                .up_global_scale = t.up_global_scale,
                .down_global_scale = t.down_global_scale,
            };
        }
        const t = try b.declareArgs(.{
            .x = x_s,
            .ids = ids_s,
            .w = w_s,
            .gate = g_s,
            .up = u_s,
            .down = dn_s,
            .gate_scale = split_scale_s,
            .up_scale = split_scale_s,
            .down_scale = dn_scale_s,
        });
        return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .gate_scale = t.gate_scale, .up_scale = t.up_scale, .down_scale = t.down_scale };
    }

    if (aux == .parallel_down_bf16) {
        const mlp_act_s = .{ .dtype = .bf16, .axes = &.{ a.T, IM } };
        const mlp_down_s = .{ .dtype = .bf16, .axes = &.{ a.D, IM } };
        if (gate_up_layout != .split) {
            if (format == .bf16) {
                const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate_up = gu_s, .down = dn_s, .mlp_act = mlp_act_s, .mlp_down = mlp_down_s });
                return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .mlp_act = t.mlp_act, .mlp_down = t.mlp_down };
            }
            const t = try b.declareArgs(.{
                .x = x_s,
                .ids = ids_s,
                .w = w_s,
                .gate_up = gu_s,
                .down = dn_s,
                .gate_up_scale = gu_scale_s,
                .down_scale = dn_scale_s,
                .mlp_act = mlp_act_s,
                .mlp_down = mlp_down_s,
            });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .gate_up_scale = t.gate_up_scale, .down_scale = t.down_scale, .mlp_act = t.mlp_act, .mlp_down = t.mlp_down };
        }
        const g_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
        const u_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
        if (format == .bf16) {
            const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate = g_s, .up = u_s, .down = dn_s, .mlp_act = mlp_act_s, .mlp_down = mlp_down_s });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .mlp_act = t.mlp_act, .mlp_down = t.mlp_down };
        }
        const t = try b.declareArgs(.{
            .x = x_s,
            .ids = ids_s,
            .w = w_s,
            .gate = g_s,
            .up = u_s,
            .down = dn_s,
            .gate_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
            .up_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
            .down_scale = dn_scale_s,
            .mlp_act = mlp_act_s,
            .mlp_down = mlp_down_s,
        });
        return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .gate_scale = t.gate_scale, .up_scale = t.up_scale, .down_scale = t.down_scale, .mlp_act = t.mlp_act, .mlp_down = t.mlp_down };
    }

    const sgu_s = .{ .dtype = shared_w_dtype, .axes = &.{ IS2, a.D } };
    const sdn_s = .{ .dtype = shared_w_dtype, .axes = &.{ a.D, IS } };
    const sgw_s = .{ .dtype = .bf16, .axes = &.{ a.S1, a.D } };

    if (aux == .shared_bf16_ungated) {
        if (gate_up_layout != .split) {
            if (!is_fp8) {
                const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate_up = gu_s, .down = dn_s, .shared_gate_up = sgu_s, .shared_down = sdn_s });
                return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down };
            }
            const t = try b.declareArgs(.{
                .x = x_s,
                .ids = ids_s,
                .w = w_s,
                .gate_up = gu_s,
                .down = dn_s,
                .gate_up_scale = gu_scale_s,
                .down_scale = dn_scale_s,
                .shared_gate_up = sgu_s,
                .shared_down = sdn_s,
            });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .gate_up_scale = t.gate_up_scale, .down_scale = t.down_scale, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down };
        }
        const g_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
        const u_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
        if (!is_fp8) {
            const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate = g_s, .up = u_s, .down = dn_s, .shared_gate_up = sgu_s, .shared_down = sdn_s });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down };
        }
        const t = try b.declareArgs(.{
            .x = x_s,
            .ids = ids_s,
            .w = w_s,
            .gate = g_s,
            .up = u_s,
            .down = dn_s,
            .gate_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
            .up_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
            .down_scale = dn_scale_s,
            .shared_gate_up = sgu_s,
            .shared_down = sdn_s,
        });
        return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .gate_scale = t.gate_scale, .up_scale = t.up_scale, .down_scale = t.down_scale, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down };
    }

    if (gate_up_layout != .split) {
        if (!is_fp8 and !shared_is_fp8) {
            const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate_up = gu_s, .down = dn_s, .shared_gate_up = sgu_s, .shared_down = sdn_s, .shared_gate_w = sgw_s });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down, .shared_gate_w = t.shared_gate_w };
        }
        if (!is_fp8 and shared_is_fp8) {
            const t = try b.declareArgs(.{
                .x = x_s,
                .ids = ids_s,
                .w = w_s,
                .gate_up = gu_s,
                .down = dn_s,
                .shared_gate_up = sgu_s,
                .shared_down = sdn_s,
                .shared_gate_w = sgw_s,
                .shared_gate_up_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ IS2G, DG } },
                .shared_down_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ DG, ISG } },
            });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down, .shared_gate_w = t.shared_gate_w, .shared_gate_up_scale = t.shared_gate_up_scale, .shared_down_scale = t.shared_down_scale };
        }
        if (is_fp8 and !shared_is_fp8) {
            const t = try b.declareArgs(.{
                .x = x_s,
                .ids = ids_s,
                .w = w_s,
                .gate_up = gu_s,
                .down = dn_s,
                .gate_up_scale = gu_scale_s,
                .down_scale = dn_scale_s,
                .shared_gate_up = sgu_s,
                .shared_down = sdn_s,
                .shared_gate_w = sgw_s,
            });
            return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .gate_up_scale = t.gate_up_scale, .down_scale = t.down_scale, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down, .shared_gate_w = t.shared_gate_w };
        }
        const t = try b.declareArgs(.{
            .x = x_s,
            .ids = ids_s,
            .w = w_s,
            .gate_up = gu_s,
            .down = dn_s,
            .gate_up_scale = gu_scale_s,
            .down_scale = dn_scale_s,
            .shared_gate_up = sgu_s,
            .shared_down = sdn_s,
            .shared_gate_w = sgw_s,
            .shared_gate_up_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ IS2G, DG } },
            .shared_down_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ DG, ISG } },
        });
        return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate_up = t.gate_up, .down = t.down, .gate_up_scale = t.gate_up_scale, .down_scale = t.down_scale, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down, .shared_gate_w = t.shared_gate_w, .shared_gate_up_scale = t.shared_gate_up_scale, .shared_down_scale = t.shared_down_scale };
    }

    const g_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
    const u_s = .{ .dtype = weight_dtype, .axes = &.{ a.E, a.I, a.D } };
    if (!is_fp8 and !shared_is_fp8) {
        const t = try b.declareArgs(.{ .x = x_s, .ids = ids_s, .w = w_s, .gate = g_s, .up = u_s, .down = dn_s, .shared_gate_up = sgu_s, .shared_down = sdn_s, .shared_gate_w = sgw_s });
        return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down, .shared_gate_w = t.shared_gate_w };
    }
    if (!is_fp8 and shared_is_fp8) {
        const t = try b.declareArgs(.{
            .x = x_s,
            .ids = ids_s,
            .w = w_s,
            .gate = g_s,
            .up = u_s,
            .down = dn_s,
            .shared_gate_up = sgu_s,
            .shared_down = sdn_s,
            .shared_gate_w = sgw_s,
            .shared_gate_up_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ IS2G, DG } },
            .shared_down_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ DG, ISG } },
        });
        return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down, .shared_gate_w = t.shared_gate_w, .shared_gate_up_scale = t.shared_gate_up_scale, .shared_down_scale = t.shared_down_scale };
    }
    if (is_fp8 and !shared_is_fp8) {
        const t = try b.declareArgs(.{
            .x = x_s,
            .ids = ids_s,
            .w = w_s,
            .gate = g_s,
            .up = u_s,
            .down = dn_s,
            .gate_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
            .up_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
            .down_scale = dn_scale_s,
            .shared_gate_up = sgu_s,
            .shared_down = sdn_s,
            .shared_gate_w = sgw_s,
        });
        return .{ .x = t.x, .ids = t.ids, .w = t.w, .gate = t.gate, .up = t.up, .down = t.down, .gate_scale = t.gate_scale, .up_scale = t.up_scale, .down_scale = t.down_scale, .shared_gate_up = t.shared_gate_up, .shared_down = t.shared_down, .shared_gate_w = t.shared_gate_w };
    }
    const t = try b.declareArgs(.{
        .x = x_s,
        .ids = ids_s,
        .w = w_s,
        .gate = g_s,
        .up = u_s,
        .down = dn_s,
        .gate_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
        .up_scale = .{ .dtype = cfg.weight_scale_dtype, .axes = &.{ a.E, IG, DG } },
        .down_scale = dn_scale_s,
        .shared_gate_up = sgu_s,
        .shared_down = sdn_s,
        .shared_gate_w = sgw_s,
        .shared_gate_up_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ IS2G, DG } },
        .shared_down_scale = .{ .dtype = cfg.shared_scale_dtype, .axes = &.{ DG, ISG } },
    });
    return .{
        .x = t.x,
        .ids = t.ids,
        .w = t.w,
        .gate = t.gate,
        .up = t.up,
        .down = t.down,
        .gate_scale = t.gate_scale,
        .up_scale = t.up_scale,
        .down_scale = t.down_scale,
        .shared_gate_up = t.shared_gate_up,
        .shared_down = t.shared_down,
        .shared_gate_w = t.shared_gate_w,
        .shared_gate_up_scale = t.shared_gate_up_scale,
        .shared_down_scale = t.shared_down_scale,
    };
}

const Args = struct {
    x: builder.Tensor,
    ids: builder.Tensor,
    w: builder.Tensor,
    gate_up: ?builder.Tensor = null,
    gate: ?builder.Tensor = null,
    up: ?builder.Tensor = null,
    down: builder.Tensor,
    gate_up_scale: ?builder.Tensor = null,
    gate_scale: ?builder.Tensor = null,
    up_scale: ?builder.Tensor = null,
    down_scale: ?builder.Tensor = null,
    gate_up_global_scale: ?builder.Tensor = null,
    gate_global_scale: ?builder.Tensor = null,
    up_global_scale: ?builder.Tensor = null,
    down_global_scale: ?builder.Tensor = null,
    shared_gate_up: ?builder.Tensor = null,
    shared_down: ?builder.Tensor = null,
    shared_gate_w: ?builder.Tensor = null,
    shared_gate_up_scale: ?builder.Tensor = null,
    shared_down_scale: ?builder.Tensor = null,
    mlp_act: ?builder.Tensor = null,
    mlp_down: ?builder.Tensor = null,
};

const GatheredScales = struct {
    gate_up: ?builder.Tensor = null,
    gate: ?builder.Tensor = null,
    up: ?builder.Tensor = null,
    down: ?builder.Tensor = null,
};

const SelectedGlobalScales = struct {
    gate_up: ?builder.Tensor = null,
    gate: ?builder.Tensor = null,
    up: ?builder.Tensor = null,
    down: ?builder.Tensor = null,
};

const ActivationParams = struct {
    kind: ActivationKind = .swiglu,
    swiglu_limit: ?f32 = null,
    gate_cap: ?f32 = null,
    up_cap: ?f32 = null,

    fn fromCfg(cfg: Cfg) ActivationParams {
        return .{
            .kind = cfg.activation,
            .swiglu_limit = cfg.swiglu_limit,
            .gate_cap = cfg.gate_cap,
            .up_cap = cfg.up_cap,
        };
    }
};

/// 256-entry packed BF16 pair LUT for `paired_nibble` OCP FP4 E2M1FN decode (`lo | (hi << 16)`).
/// Must be created at `loop_depth == 0` (outside `b.openFor`).
fn fp4PairedBf16Lut(b: *tcl.Builder) tcl.FinishError!builder.Tensor {
    const fp4_bf16 = [16]u16{
        0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0, // +0, +0.5, +1, +1.5, +2, +3, +4, +6
        0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0, // -0, -0.5, -1, -1.5, -2, -3, -4, -6
    };
    var vals: [256]f64 = undefined;
    for (0..256) |byte| {
        const lo: u32 = fp4_bf16[byte & 0xf];
        const hi: u32 = fp4_bf16[(byte >> 4) & 0xf];
        const packed_i32: i32 = @bitCast(lo | (hi << 16));
        vals[byte] = @floatFromInt(packed_i32);
    }
    const T256 = b.axis("FP4LUT", 256);
    return b.vector(&vals, .i32, &.{T256}, .{});
}

/// 256-entry BF16 LUT for exact OCP MX E8M0FNU decode (`0x00 -> 2^-127`, `1..254 -> 2^(e-127)`, `0xFF -> qNaN`).
/// Encoded via `i16` raw bit patterns + 0-cycle `transmute` to avoid MLIR float NaN attr formatting.
/// Must be created at `loop_depth == 0` (outside `b.openFor`).
fn e8m0Bf16Lut(b: *tcl.Builder) tcl.FinishError!builder.Tensor {
    var vals: [256]f64 = undefined;
    for (0..256) |e| {
        const bits: u16 = switch (e) {
            0 => 0x0040,
            255 => 0x7FC0,
            else => @as(u16, @intCast(e)) << 7,
        };
        vals[e] = @floatFromInt(@as(i16, @bitCast(bits)));
    }
    const T256 = b.axis("E8M0LUT", 256);
    const raw = try b.vector(&vals, .i16, &.{T256}, .{});
    return b.transmute(raw, .bf16, &.{T256}, .{});
}

fn decodeE8m0(b: *tcl.Builder, scale: builder.Tensor, lut: builder.Tensor, outer_name: []const u8) tcl.FinishError!builder.Tensor {
    if (scale.dtype != .f8_e8m0) return scale;
    var total: i64 = 1;
    for (scale.axes) |ax| total *= ax.size;
    // Reshape to `[total / 32, 32]` (1 full 64B BF16 packet = 2 BF16 flits = 1 U8 flit)
    // around `table_lookup` so unaligned inner K-block dims (`I/32 ∈ {36, 18, 9, 4, 2}`)
    // never produce a sub-flit `tail_shape` in Stage 5 `table_look_up`.
    const flat_axes: [2]tcl.Axis = .{ b.axis(outer_name, @divExact(total, 32)), b.axis("E8M0F32", 32) };
    const flat = try b.reshape(scale, &flat_axes, .{});
    const op = b.tensorOperation(.{ .tactic = .tensor_operation });
    const decoded = try op.commit(op.fetch(flat, .{ .table_lookup = lut }), .{ .dtype = .bf16 });
    return b.reshape(decoded, scale.axes, .{});
}

fn selectOneGlobalScale(
    b: *tcl.Builder,
    dist: builder.Tensor,
    gs: builder.Tensor,
    broadcast_axes: []const tcl.Axis,
    e_axis: tcl.Axis,
) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{});
    return op.commit(
        op.where(op.fetch(dist, .{}), .eq, 0, op.fetch(gs, .{ .broadcast_to = broadcast_axes }), 0.0).reduce(&.{e_axis}, .addf),
        .{ .dtype = .f32 },
    );
}

fn selectGlobalScalesFromDist(
    b: *tcl.Builder,
    in: Args,
    dist: builder.Tensor,
    broadcast_axes: []const tcl.Axis,
    e_axis: tcl.Axis,
    comptime format: Format,
    comptime gate_up_layout: GateUpLayout,
) tcl.FinishError!SelectedGlobalScales {
    if (comptime !format.hasGlobalScale()) return .{};
    const dn = try selectOneGlobalScale(b, dist, in.down_global_scale.?, broadcast_axes, e_axis);
    if (gate_up_layout == .split) {
        return .{
            .gate = try selectOneGlobalScale(b, dist, in.gate_global_scale.?, broadcast_axes, e_axis),
            .up = try selectOneGlobalScale(b, dist, in.up_global_scale.?, broadcast_axes, e_axis),
            .down = dn,
        };
    }
    return .{
        .gate_up = try selectOneGlobalScale(b, dist, in.gate_up_global_scale.?, broadcast_axes, e_axis),
        .down = dn,
    };
}

fn gatherScales(
    b: *tcl.Builder,
    a: Axes,
    in: Args,
    ids: builder.Tensor,
    batch: []const tcl.Axis,
    e8m0_lut: ?builder.Tensor,
    comptime format: Format,
    comptime gate_up_layout: GateUpLayout,
    comptime down_layout: DownLayout,
) tcl.FinishError!GatheredScales {
    if (format == .bf16) return .{};
    const is_1d_k = comptime format.is1dKScale();
    const block = comptime format.blockSize();
    const IG = b.axis("IG", @divExact(a.I.size, block));
    const DG = b.axis("DG", @divExact(a.D.size, block));
    var dn_axes: [8]tcl.Axis = undefined;
    @memcpy(dn_axes[0..batch.len], batch);
    const dn_tail: [2]tcl.Axis = if (is_1d_k)
        (if (down_layout == .id) .{ IG, a.D } else .{ a.D, IG })
    else if (down_layout == .id)
        .{ IG, DG }
    else
        .{ DG, IG };
    @memcpy(dn_axes[batch.len..][0..2], &dn_tail);
    const dn_raw = try b.gather(in.down_scale.?, ids, a.E, dn_axes[0 .. batch.len + 2], .{});
    const dn = if (format == .mxfp8) try decodeE8m0(b, dn_raw, e8m0_lut.?, "E8M0DN") else dn_raw;
    if (gate_up_layout == .split) {
        var gu_axes: [8]tcl.Axis = undefined;
        @memcpy(gu_axes[0..batch.len], batch);
        const split_tail: [2]tcl.Axis = if (is_1d_k) .{ a.I, DG } else .{ IG, DG };
        @memcpy(gu_axes[batch.len..][0..2], &split_tail);
        const g_raw = try b.gather(in.gate_scale.?, ids, a.E, gu_axes[0 .. batch.len + 2], .{});
        const u_raw = try b.gather(in.up_scale.?, ids, a.E, gu_axes[0 .. batch.len + 2], .{});
        return .{
            .gate = if (format == .mxfp8) try decodeE8m0(b, g_raw, e8m0_lut.?, "E8M0G") else g_raw,
            .up = if (format == .mxfp8) try decodeE8m0(b, u_raw, e8m0_lut.?, "E8M0U") else u_raw,
            .down = dn,
        };
    }
    const gate_up = if (gate_up_layout == .concat_4d)
        in.gate_up_scale.?
    else
        try b.reshape(in.gate_up_scale.?, &.{ a.E, a.S2, if (is_1d_k) a.I else IG, DG }, .{});
    var gu_axes: [8]tcl.Axis = undefined;
    @memcpy(gu_axes[0..batch.len], batch);
    const gu_tail: [3]tcl.Axis = if (is_1d_k) .{ a.S2, a.I, DG } else .{ a.S2, IG, DG };
    @memcpy(gu_axes[batch.len..][0..3], &gu_tail);
    const gu_raw = try b.gather(gate_up, ids, a.E, gu_axes[0 .. batch.len + 3], .{});
    return .{
        .gate_up = if (format == .mxfp8) try decodeE8m0(b, gu_raw, e8m0_lut.?, "E8M0GU") else gu_raw,
        .down = dn,
    };
}

fn blockedAxes(axes: []const tcl.Axis, axis: tcl.Axis, group: tcl.Axis, lane: tcl.Axis, storage: *[16]tcl.Axis) []const tcl.Axis {
    var n: usize = 0;
    for (axes) |a| {
        if (std.mem.eql(u8, a.name, axis.name)) {
            storage[n] = group;
            n += 1;
            storage[n] = lane;
        } else storage[n] = a;
        n += 1;
    }
    return storage[0..n];
}

const QuantizedFp8 = struct {
    q: builder.Tensor,
    scale: builder.Tensor,
    group: tcl.Axis,
    lane: tcl.Axis,
};

fn blockGroupName(axis: tcl.Axis) []const u8 {
    if (std.mem.eql(u8, axis.name, "D")) return "DG";
    if (std.mem.eql(u8, axis.name, "IS")) return "ISG";
    return "IG";
}

fn blockLaneName(axis: tcl.Axis) []const u8 {
    if (std.mem.eql(u8, axis.name, "D")) return "DB";
    if (std.mem.eql(u8, axis.name, "IS")) return "ISB";
    return "IB";
}

/// Quantizes `x` along `block_size`-element blocks of `contracting` to E4M3FN with F32 block scales.
fn quantizeFp8(b: *tcl.Builder, x: builder.Tensor, contracting: tcl.Axis, comptime block_size: i64) tcl.FinishError!QuantizedFp8 {
    const CG = b.axis(blockGroupName(contracting), @divExact(contracting.size, block_size));
    const CL = b.axis(blockLaneName(contracting), block_size);
    var x_axes: [16]tcl.Axis = undefined;
    const xb = try b.reshape(x, blockedAxes(x.axes, contracting, CG, CL, &x_axes), .{});
    // Match PR #157 / vLLM reference (`max(amax * (1/448), 1e-10 / 448)`) instead of
    // additive `+ 1e-12` so tiny non-zero scales stay unbiased while zero blocks stay finite.
    const floor: f64 = 1e-10 / 448.0;
    var op = b.tensorOperation(.{});
    const qscale = try op.commit(op.fetch(xb, .{}).unary(.absf).reduce(&.{CL}, .maxf).mulf(1.0 / 448.0).maxf(floor), .{ .dtype = .f32 });
    op = b.tensorOperation(.{});
    // Read `qscale` first so the builder selects `EinsumByVe` (broadcast-first
    // secondary stream read), dividing `xb / qscale` directly in one VE op
    // instead of a separate reciprocal + multiply.
    const qs = op.fetch(qscale, .{});
    const quantized = try op.commit(op.fetch(xb, .{}).divf(qs), .{ .dtype = .f8_e4 });
    return .{ .q = quantized, .scale = qscale, .group = CG, .lane = CL };
}

fn projectPreQuantized(
    b: *tcl.Builder,
    xq: QuantizedFp8,
    weight: builder.Tensor,
    scale: builder.Tensor,
    contracting: tcl.Axis,
    output: tcl.Axis,
    to: []const tcl.Axis,
    dtype: ?tcl.DType,
    comptime block_size: i64,
) tcl.FinishError!builder.Tensor {
    const OG = b.axis(blockGroupName(output), @divExact(output.size, block_size));
    const OL = b.axis(blockLaneName(output), block_size);
    var w_axes: [16]tcl.Axis = undefined;
    var w2_axes: [16]tcl.Axis = undefined;
    var out_axes: [16]tcl.Axis = undefined;
    var partial_axes: [16]tcl.Axis = undefined;
    const wb = try b.reshape(weight, blockedAxes(blockedAxes(weight.axes, output, OG, OL, &w_axes), contracting, xq.group, xq.lane, &w2_axes), .{});
    const out = blockedAxes(to, output, OG, OL, &out_axes);
    @memcpy(partial_axes[0..out.len], out);
    partial_axes[out.len] = xq.group;

    const op = b.tensorOperation(.{});
    const scaled = op.contract(xq.q, wb, partial_axes[0 .. out.len + 1]).mulf(op.fetch(xq.scale, .{})).mulf(op.fetch(scale, .{})).reduce(&.{xq.group}, .addf);
    return b.reshape(try op.commit(scaled, .{ .dtype = dtype, .axes = out }), to, .{});
}

/// 1D K-block FP8 projection (MXFP8: `[..., output, K/32]` scales already decoded to BF16/F32).
fn projectPreQuantized1dK(
    b: *tcl.Builder,
    xq: QuantizedFp8,
    weight: builder.Tensor,
    scale: builder.Tensor,
    contracting: tcl.Axis,
    to: []const tcl.Axis,
    dtype: ?tcl.DType,
) tcl.FinishError!builder.Tensor {
    var w_axes: [16]tcl.Axis = undefined;
    var partial_axes: [16]tcl.Axis = undefined;
    const wb = try b.reshape(weight, blockedAxes(weight.axes, contracting, xq.group, xq.lane, &w_axes), .{});
    @memcpy(partial_axes[0..to.len], to);
    partial_axes[to.len] = xq.group;

    const op = b.tensorOperation(.{});
    const scaled = op.contract(xq.q, wb, partial_axes[0 .. to.len + 1]).mulf(op.fetch(xq.scale, .{})).mulf(op.fetch(scale, .{})).reduce(&.{xq.group}, .addf);
    return op.commit(scaled, .{ .dtype = dtype, .axes = to });
}

/// W4A16 NVFP4 projection: 4-bit weights stay packed on DPE `reads[0]` via `paired_nibble` BF16 LUT,
/// activations ride TRF `reads[1]` in BF16, `f8_e4` block-16 scales read directly into VRF (zero pre-cast),
/// and per-expert `f32` global scale multiplies BEFORE `.reduce(&.{CG}, .addf)` (single-pass VE safe).
fn projectNvfp4(
    b: *tcl.Builder,
    x: builder.Tensor,
    weight: builder.Tensor,
    scale: builder.Tensor,
    global_scale: ?builder.Tensor,
    fp4_lut: builder.Tensor,
    contracting: tcl.Axis,
    to: []const tcl.Axis,
    dtype: ?tcl.DType,
) tcl.FinishError!builder.Tensor {
    const CG = b.axis(blockGroupName(contracting), @divExact(contracting.size, 16));
    const CL = b.axis(blockLaneName(contracting), 16);
    var x_axes: [16]tcl.Axis = undefined;
    var w_axes: [16]tcl.Axis = undefined;
    var partial_axes: [16]tcl.Axis = undefined;
    const xb = try b.reshape(x, blockedAxes(x.axes, contracting, CG, CL, &x_axes), .{});
    const wb = try b.reshape(weight, blockedAxes(weight.axes, contracting, CG, CL, &w_axes), .{});
    @memcpy(partial_axes[0..to.len], to);
    partial_axes[to.len] = CG;

    const op = b.tensorOperation(.{});
    const w_dec = op.fetch(wb, .{ .table_lookup = fp4_lut, .paired_nibble = true, .table_value_type = .bf16 });
    const x_val = op.fetch(xb, .{});
    var scaled = op.contract(w_dec, x_val, partial_axes[0 .. to.len + 1]).mulf(op.fetch(scale, .{}));
    if (global_scale) |gs| scaled = scaled.mulf(op.fetch(gs, .{}));
    return op.commit(scaled.reduce(&.{CG}, .addf), .{ .dtype = dtype, .axes = to });
}

/// Unified expert projection supporting BF16, 2D block FP8, 1D block-32 MXFP8, and 1D block-16 NVFP4.
fn projectExpert(
    b: *tcl.Builder,
    x: builder.Tensor,
    xq_opt: ?QuantizedFp8,
    weight: builder.Tensor,
    scale: ?builder.Tensor,
    global_scale: ?builder.Tensor,
    fp4_lut: ?builder.Tensor,
    contracting: tcl.Axis,
    output: tcl.Axis,
    to: []const tcl.Axis,
    dtype: ?tcl.DType,
    comptime format: Format,
) tcl.FinishError!builder.Tensor {
    return switch (format) {
        .bf16 => blk: {
            const op = b.tensorOperation(.{});
            break :blk op.commit(op.contract(x, weight, to), .{ .dtype = dtype });
        },
        .fp8_block128, .fp8_block32 => blk: {
            const block = comptime format.blockSize();
            const xq = xq_opt orelse try quantizeFp8(b, x, contracting, block);
            break :blk projectPreQuantized(b, xq, weight, scale.?, contracting, output, to, dtype, block);
        },
        .mxfp8 => blk: {
            const xq = xq_opt orelse try quantizeFp8(b, x, contracting, 32);
            break :blk projectPreQuantized1dK(b, xq, weight, scale.?, contracting, to, dtype);
        },
        .nvfp4 => projectNvfp4(b, x, weight, scale.?, global_scale, fp4_lut.?, contracting, to, dtype),
    };
}

/// Block scales multiply each K-block partial before K-block reduction.
/// Only the requested experts are gathered; their bank remains FP8 in HBM.
fn project(b: *tcl.Builder, x: builder.Tensor, weight: builder.Tensor, scale: ?builder.Tensor, contracting: tcl.Axis, output: tcl.Axis, to: []const tcl.Axis, dtype: ?tcl.DType, comptime format: Format) tcl.FinishError!builder.Tensor {
    return projectExpert(b, x, null, weight, scale, null, null, contracting, output, to, dtype, format);
}

/// `silu(gate) * up`, `gelu_tanh(gate) * up`, or `softcap(gate) * sigmoid(gate) * softcap(up)`
/// of `h = [batch..., S2, width]` (gate first), times `weights` (`[batch...]`) unless null.
fn gated(
    b: *tcl.Builder,
    s2: tcl.Axis,
    s1: tcl.Axis,
    width: tcl.Axis,
    h: builder.Tensor,
    batch: []const tcl.Axis,
    weights: ?builder.Tensor,
    act: ActivationParams,
) tcl.FinishError!builder.Tensor {
    var sliced: [4]tcl.Axis = undefined;
    var flat: [3]tcl.Axis = undefined;
    @memcpy(sliced[0..batch.len], batch);
    @memcpy(flat[0..batch.len], batch);
    sliced[batch.len] = s1;
    sliced[batch.len + 1] = width;
    flat[batch.len] = width;
    const s = sliced[0 .. batch.len + 2];
    const f = flat[0 .. batch.len + 1];
    if (act.kind == .capped_swiglu) {
        const gc = act.gate_cap.?;
        const uc = act.up_cap.?;
        if (gc == uc) {
            // Equal caps: softcap whole `[batch..., S2, I]` in 1 kernel, then combine in 1 mainstream-valid VE kernel.
            const cap: f64 = gc;
            const cap_op = b.tensorOperation(.{ .tactic = .elementwise });
            const h_cap = try cap_op.commit(cap_op.fetch(h, .{}).mulf(1.0 / cap).tanh().mulf(cap), .{ .dtype = .f32 });
            const gate_raw = try b.reshape(try b.slice(h, s2, 0, s, .{}), f, .{});
            const gate_cap = try b.reshape(try b.slice(h_cap, s2, 0, s, .{}), f, .{});
            const up_cap = try b.reshape(try b.slice(h_cap, s2, 1, s, .{}), f, .{});
            const op = b.tensorOperation(.{ .tactic = .elementwise });
            var v = op.fetch(gate_raw, .{}).sigmoid().mulf(op.fetch(gate_cap, .{})).mulf(op.fetch(up_cap, .{}));
            if (weights) |w| v = v.mulf(op.fetch(w, .{}));
            return op.commit(v, .{ .dtype = .bf16 });
        }
    }
    const gate = try b.reshape(try b.slice(h, s2, 0, s, .{}), f, .{});
    const up = try b.reshape(try b.slice(h, s2, 1, s, .{}), f, .{});
    return gatedPair(b, gate, up, weights, act);
}

/// `silu(gate) * up`, `gelu_tanh(gate) * up`, or `softcap(gate) * sigmoid(gate) * softcap(up)`
/// of pre-separated `gate` and `up` tensors (`[batch..., I]`), times `weights` (`[batch...]`) unless null.
fn gatedPair(
    b: *tcl.Builder,
    gate: builder.Tensor,
    up_in: builder.Tensor,
    weights: ?builder.Tensor,
    act: ActivationParams,
) tcl.FinishError!builder.Tensor {
    if (act.kind == .capped_swiglu) {
        const gc: f64 = act.gate_cap.?;
        const uc: f64 = act.up_cap.?;
        // Split tanh softcaps from sigmoid so every VE op consumes the mainstream register (`checkMainstream`).
        const g_op = b.tensorOperation(.{ .tactic = .elementwise });
        const g_cap = try g_op.commit(g_op.fetch(gate, .{}).mulf(1.0 / gc).tanh().mulf(gc), .{ .dtype = .f32 });
        const u_op = b.tensorOperation(.{ .tactic = .elementwise });
        const u_cap = try u_op.commit(u_op.fetch(up_in, .{}).mulf(1.0 / uc).tanh().mulf(uc), .{ .dtype = .f32 });
        const op = b.tensorOperation(.{ .tactic = .elementwise });
        var v = op.fetch(gate, .{}).sigmoid().mulf(op.fetch(g_cap, .{})).mulf(op.fetch(u_cap, .{}));
        if (weights) |w| v = v.mulf(op.fetch(w, .{}));
        return op.commit(v, .{ .dtype = .bf16 });
    }

    const up = if (act.kind == .swiglu and act.swiglu_limit != null) blk: {
        const limit: f64 = act.swiglu_limit.?;
        const clamp_op = b.tensorOperation(.{ .tactic = .elementwise });
        break :blk try clamp_op.commit(clamp_op.fetch(up_in, .{}).maxf(-limit).minf(limit), .{ .dtype = .f32 });
    } else up_in;

    // The builder can infer the TCL `Interleaving` tactic for two inputs with
    // matching axes, such as `gate` and `up`. That tactic allows exactly one
    // binary instruction, so force `.elementwise` for this activation chain.
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    var g = op.fetch(gate, .{});
    if (act.kind == .swiglu) {
        if (act.swiglu_limit) |limit| g = g.minf(@as(f64, limit));
    }
    const activated = switch (act.kind) {
        .swiglu => g.sigmoid().mulf(g),
        .geglu_tanh => geluTanh(g),
        else => std.debug.panic("TCL MoE does not support activation {s}", .{@tagName(act.kind)}),
    };
    var v = activated.mulf(op.fetch(up, .{}));
    if (weights) |w| v = v.mulf(op.fetch(w, .{}));
    return op.commit(v, .{ .dtype = .bf16 });
}

fn geluTanh(g: builder.Value) builder.Value {
    const cube = g.mulf(g).mulf(g);
    const inner = g.addf(cube.mulf(0.044715)).mulf(@sqrt(2.0 / std.math.pi));
    return inner.tanh().addf(1.0).mulf(g).mulf(0.5);
}

/// Compiler configuration for MoE kernels: IO-bound tactics for per-route
/// schedules, compute-bound tactics for blockwise and small-batch schedules
/// (with `"GatherLocal"` per-PE dynamic live counts on prefill `T >= 64` blockwise).
fn configure(b: *tcl.Builder, comptime schedule: Schedule, use_gather_local: bool) void {
    const emit = struct {
        fn run(bb: *tcl.Builder, comptime sparse_mode: []const u8) void {
            const config = comptime blk: {
                const common = .{
                    .enable_einsum_fusion = true,
                    .padding_policy = .{ .Small = 1.1 },
                    .reshape_einsum_mode = .{ .Reshape = .{ .permute = true } },
                    .tensor_unit_bridge_threshold_in_page = 12,
                    .scheduler_beam_search = true,
                    .propagate_sparse_axis_from_op = sparse_mode,
                };
                const tactics = switch (schedule) {
                    .blockwise, .small_batch => .{
                        .tactic_hint = .{ .ForLlmModelComputeBound = 200 },
                        .dma_preference = 1.2,
                    },
                    .per_route => .{
                        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
                        .dma_preference = 0.5,
                        .num_transaction_simulation_per_pe = 1024,
                        .tensor_size_in_page_after_split = 3,
                        .control_tu_clock_stall_cycles = 0,
                    },
                };
                const common_info = @typeInfo(@TypeOf(common)).@"struct";
                const tactics_info = @typeInfo(@TypeOf(tactics)).@"struct";
                const Config = @Struct(
                    .auto,
                    null,
                    common_info.field_names ++ tactics_info.field_names,
                    common_info.field_types ++ tactics_info.field_types,
                    common_info.field_attrs ++ tactics_info.field_attrs,
                );
                var merged: Config = undefined;
                for (common_info.field_names) |field| @field(merged, field) = @field(common, field);
                for (tactics_info.field_names) |field| @field(merged, field) = @field(tactics, field);
                break :blk merged;
            };
            bb.compilerConfig(config);
        }
    }.run;
    if (schedule == .blockwise and use_gather_local) {
        emit(b, "GatherLocal");
    } else {
        emit(b, "None");
    }
}

/// Gather the selected experts for every token.
/// Optionally fuses the dense shared expert and its scalar sigmoid gate in the
/// same kernel, sharing input FP8 quantization and summing local partials before
/// one collective AllReduce.
fn perRoute(
    b: *tcl.Builder,
    a: Axes,
    in: Args,
    cfg: Cfg,
    comptime format: Format,
    comptime gate_up_layout: GateUpLayout,
    comptime down_layout: DownLayout,
    comptime aux: AuxBranch,
) tcl.FinishError!void {
    const is_quantized = comptime format.isQuantized();
    const uses_fp8_act = comptime format.usesFp8Act();
    const shared_format = comptime auxSharedFormat(aux);
    const act_params = ActivationParams.fromCfg(cfg);
    const fp4_lut: ?builder.Tensor = if (format == .nvfp4) try fp4PairedBf16Lut(b) else null;
    const e8m0_lut: ?builder.Tensor = if (format == .mxfp8) try e8m0Bf16Lut(b) else null;

    const gs: SelectedGlobalScales = if (comptime format.hasGlobalScale()) blk: {
        const experts = try b.arange(cfg.local_num_experts, .i32, &.{a.E}, .{});
        const dist_op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
        const dist = try dist_op.commit(dist_op.fetch(in.ids, .{}).subi(dist_op.fetch(experts, .{})), .{});
        break :blk try selectGlobalScalesFromDist(b, in, dist, &.{ a.T, a.K, a.E }, a.E, format, gate_up_layout);
    } else .{};

    const dn = try b.gather(in.down, in.ids, a.E, if (down_layout == .id) &.{ a.T, a.K, a.I, a.D } else &.{ a.T, a.K, a.D, a.I }, .{});
    const scales = try gatherScales(b, a, in, in.ids, &.{ a.T, a.K }, e8m0_lut, format, gate_up_layout, down_layout);
    const xq_opt: ?QuantizedFp8 = if (uses_fp8_act) try quantizeFp8(b, in.x, a.D, comptime format.blockSize()) else null;

    const weight_in_act = (format == .bf16) or (cfg.routing_weight_placement == .before_down);
    const gu_dtype: ?tcl.DType = if (is_quantized) .bf16 else null;
    const act = if (gate_up_layout == .split) blk: {
        const g_w = try b.gather(in.gate.?, in.ids, a.E, &.{ a.T, a.K, a.I, a.D }, .{});
        const u_w = try b.gather(in.up.?, in.ids, a.E, &.{ a.T, a.K, a.I, a.D }, .{});
        const h_g = try projectExpert(b, in.x, xq_opt, g_w, scales.gate, gs.gate, fp4_lut, a.D, a.I, &.{ a.T, a.K, a.I }, gu_dtype, format);
        const h_u = try projectExpert(b, in.x, xq_opt, u_w, scales.up, gs.up, fp4_lut, a.D, a.I, &.{ a.T, a.K, a.I }, gu_dtype, format);
        break :blk try gatedPair(b, h_g, h_u, if (weight_in_act) in.w else null, act_params);
    } else blk: {
        const gate_up = if (gate_up_layout == .concat_4d)
            in.gate_up.?
        else
            try b.reshape(in.gate_up.?, &.{ a.E, a.S2, a.I, a.D }, .{});
        const gu = try b.gather(gate_up, in.ids, a.E, &.{ a.T, a.K, a.S2, a.I, a.D }, .{});
        const h = try projectExpert(b, in.x, xq_opt, gu, scales.gate_up, gs.gate_up, fp4_lut, a.D, a.I, &.{ a.T, a.K, a.S2, a.I }, gu_dtype, format);
        break :blk try gated(b, a.S2, a.S1, a.I, h, &.{ a.T, a.K }, if (weight_in_act) in.w else null, act_params);
    };

    const routed_out_dtype: tcl.DType = if (shared_format != null) .f32 else .bf16;
    const routed_y = if (is_quantized) blk: {
        const y = try projectExpert(b, act, null, dn, scales.down, gs.down, fp4_lut, a.I, a.D, &.{ a.T, a.K, a.D }, .f32, format);
        const op = b.tensorOperation(.{});
        const reduced = if (cfg.routing_weight_placement == .before_down)
            op.fetch(y, .{}).reduce(&.{a.K}, .addf)
        else
            op.fetch(y, .{}).mulf(op.fetch(in.w, .{})).reduce(&.{a.K}, .addf);
        break :blk try op.commit(reduced, .{ .dtype = routed_out_dtype });
    } else blk: {
        // The BF16 recipe weights activations and contracts experts together.
        const op = b.tensorOperation(.{});
        break :blk try op.commit(op.contract(act, dn, &.{ a.T, a.D }), .{ .dtype = routed_out_dtype });
    };

    if (aux == .parallel_down_bf16) {
        const IM = b.axis("IM", cfg.parallel_down_intermediate_size.?);
        const mlp_y = try project(b, in.mlp_act.?, in.mlp_down.?, null, IM, a.D, &.{ a.T, a.D }, .bf16, .bf16);
        const mlp_y3 = try b.reshape(mlp_y, &.{ a.S1, a.T, a.D }, .{});
        const moe_y3 = try b.reshape(routed_y, &.{ a.S1, a.T, a.D }, .{});
        const stacked = try b.concat(&.{ mlp_y3, moe_y3 }, &.{ a.S2, a.T, a.D }, .{});
        b.ret(&.{stacked});
        return;
    }

    if (shared_format != null) {
        try emitSharedAndCombine(b, a, in, cfg, routed_y, xq_opt, format, aux);
    } else {
        b.ret(&.{routed_y});
    }
}

/// Evaluates the fused dense shared expert (reusing hoisted FP8 input quantization when block sizes
/// match) and returns `routed_y + shared_y` in BF16. For gated FP8 shared experts, folds
/// `sigmoid(x @ shared_gate_w^T)` onto the per-block FP8 `shared_down` activation scales
/// (`[T, ISG]` instead of `[T, D]`, matching PR #157 `shared.rs:357-425`).
fn emitSharedAndCombine(
    b: *tcl.Builder,
    a: Axes,
    in: Args,
    cfg: Cfg,
    routed_y: builder.Tensor,
    xq_opt: ?QuantizedFp8,
    comptime format: Format,
    comptime aux: AuxBranch,
) tcl.FinishError!void {
    const sf = comptime auxSharedFormat(aux).?;
    const sf_is_fp8 = comptime sf.isFp8();
    const IS = b.axis("IS", cfg.shared_intermediate_size.?);
    const sgu = try b.reshape(in.shared_gate_up.?, &.{ a.S2, IS, a.D }, .{});
    const sgu_scale: ?builder.Tensor = if (sf_is_fp8) blk: {
        const sblock = comptime sf.blockSize();
        const ISG = b.axis("ISG", @divExact(cfg.shared_intermediate_size.?, sblock));
        const DG = b.axis("DG", @divExact(cfg.hidden_size, sblock));
        break :blk try b.reshape(in.shared_gate_up_scale.?, &.{ a.S2, ISG, DG }, .{});
    } else null;
    const sh = if (comptime (sf == format and sf_is_fp8 and format.isFp8()))
        try projectPreQuantized(b, xq_opt.?, sgu, sgu_scale.?, a.D, IS, &.{ a.T, a.S2, IS }, .bf16, comptime sf.blockSize())
    else
        try project(b, in.x, sgu, sgu_scale, a.D, IS, &.{ a.T, a.S2, IS }, if (sf_is_fp8) .bf16 else null, sf);
    const sact = try gated(b, a.S2, a.S1, IS, sh, &.{a.T}, null, .{});

    if (comptime (sf_is_fp8 and auxSharedGated(aux))) {
        const sblock = comptime sf.blockSize();
        var sg_op = b.tensorOperation(.{});
        const sg_raw = try sg_op.commit(sg_op.contract(in.x, in.shared_gate_w.?, &.{ a.T, a.S1 }).sigmoid(), .{ .dtype = .f32 });
        const sg = try b.reshape(sg_raw, &.{a.T}, .{});

        const sact_q = try quantizeFp8(b, sact, IS, sblock);
        var fold_op = b.tensorOperation(.{ .tactic = .elementwise });
        const gated_scale = try fold_op.commit(
            fold_op.fetch(sact_q.scale, .{}).mulf(fold_op.fetch(sg, .{})),
            .{ .dtype = .f32 },
        );
        const gated_sact_q: QuantizedFp8 = .{
            .q = sact_q.q,
            .scale = gated_scale,
            .group = sact_q.group,
            .lane = sact_q.lane,
        };
        const shared_y = try projectPreQuantized(b, gated_sact_q, in.shared_down.?, in.shared_down_scale.?, IS, a.D, &.{ a.T, a.D }, .f32, sblock);

        var op = b.tensorOperation(.{});
        const combined = op.fetch(shared_y, .{}).addf(op.fetch(routed_y, .{}));
        b.ret(&.{try op.commit(combined, .{ .dtype = .bf16 })});
    } else {
        const shared_y = try project(b, sact, in.shared_down.?, in.shared_down_scale, IS, a.D, &.{ a.T, a.D }, .f32, sf);
        if (comptime auxSharedGated(aux)) {
            var op = b.tensorOperation(.{});
            const sg_raw = try op.commit(op.contract(in.x, in.shared_gate_w.?, &.{ a.T, a.S1 }).sigmoid(), .{ .dtype = .f32 });
            const sg = try b.reshape(sg_raw, &.{a.T}, .{});

            // Keep `shared_y` as the first read so VE mainstream consumes `%0` first.
            op = b.tensorOperation(.{});
            const combined = op.fetch(shared_y, .{}).mulf(op.fetch(sg, .{})).addf(op.fetch(routed_y, .{}));
            b.ret(&.{try op.commit(combined, .{ .dtype = .bf16 })});
        } else {
            var op = b.tensorOperation(.{});
            const combined = op.fetch(shared_y, .{}).addf(op.fetch(routed_y, .{}));
            b.ret(&.{try op.commit(combined, .{ .dtype = .bf16 })});
        }
    }
}

/// Rows per expert block: floors at `BB = 8` (100% RNGD 8-lane DPE occupancy, matching PR #157
/// `B = 8` at `B = 16`), sizes to `1.5x` mean routes/expert to absorb skewed routing without
/// splitting hot experts across extra weight reloads (`BB = 64` for Qwen3.5-MoE `T = 1024`),
/// and caps at `64` to bound HBM scratchpad / chunk SRAM footprint.
fn blockRows(cfg: Cfg) i64 {
    const per_expert = std.math.divCeil(i64, cfg.num_tokens * cfg.top_k, cfg.local_num_experts) catch unreachable;
    const target = @max(per_expert + @divFloor(per_expert, 2), 8);
    const pow2: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(target)) catch unreachable);
    return @min(pow2, 64);
}

const blocks_per_chunk = 32;

/// Group routes into expert-major blocks, then run both projections in a
/// device loop over chunks of blocks. For FP8/MXFP8, hoists input quantization
/// before scatter (`[T, D]` once instead of `K` times inside the loop, halving
/// scattered HBM bandwidth) and optionally fuses the dense shared expert.
fn blockwise(
    b: *tcl.Builder,
    a: Axes,
    in: Args,
    cfg: Cfg,
    comptime format: Format,
    comptime gate_up_layout: GateUpLayout,
    comptime down_layout: DownLayout,
    comptime aux: AuxBranch,
) tcl.FinishError!void {
    const bb = blockRows(cfg);
    const routes = cfg.num_tokens * cfg.top_k;
    // Exact upper bound on non-empty expert blocks: at most `routes` when `routes <= E`,
    // otherwise `E + floor((routes - E) / bb)`.
    const max_total_blocks = if (routes <= cfg.local_num_experts)
        routes
    else
        cfg.local_num_experts + @divFloor(routes - cfg.local_num_experts, bb);
    const max_bpc: i64 = if (max_total_blocks <= 128) 16 else blocks_per_chunk;
    const bpc: i64 = @min(max_bpc, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(@max(max_total_blocks, 8))) catch unreachable)));
    const chunks = std.math.divCeil(i64, max_total_blocks, bpc) catch unreachable;
    const BB = b.axis("BB", bb);
    const BGi = b.axis("BGi", bpc);
    const Go = b.axis("Go", chunks);
    const BG = b.axis("BG", chunks * bpc);
    const GB = b.axis("GB", chunks * bpc * bb);
    const T, const K, const E, const D, const I = .{ a.T, a.K, a.E, a.D, a.I };

    // Routing: route (t, k) goes to row `slot` of block `start[e] + rank`.
    const experts = try b.arange(cfg.local_num_experts, .i32, &.{E}, .{});
    var op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const dist = try op.commit(op.fetch(in.ids, .{}).subi(op.fetch(experts, .{})), .{});
    const log2_bb: i64 = std.math.log2_int(u64, @intCast(bb));
    const block_end, const slot = if (cfg.num_tokens >= 64 and cfg.all_experts_local) blk: {
        // Distinct per-token local IDs collapse K immediately so cumsum runs on
        // 8x-smaller [T, E] instead of [T, K, E], then batched gather pulls [T, K].
        op = b.tensorOperation(.{});
        const tok_hit = try op.commit(op.where(op.fetch(dist, .{}), .eq, 0, 1, 0).reduce(&.{K}, .addi), .{ .dtype = .i32 });
        op = b.tensorOperation(.{});
        const tok_rank = try op.commit(op.fetch(tok_hit, .{}).cumsum(&.{T}), .{});
        op = b.tensorOperation(.{});
        const blocks = try op.commit(op.fetch(tok_hit, .{}).reduce(&.{T}, .addi).addi(bb - 1).binary(.shr_arith, log2_bb), .{});
        op = b.tensorOperation(.{});
        const b_end = try op.commit(op.fetch(blocks, .{}).cumsum(&.{E}), .{});
        op = b.tensorOperation(.{});
        const start_rows = try op.commit(op.fetch(b_end, .{}).subi(op.fetch(blocks, .{})).muli(bb), .{});
        op = b.tensorOperation(.{});
        const tok_slot = try op.commit(op.fetch(tok_rank, .{}).addi(op.fetch(start_rows, .{})).subi(1), .{ .dtype = .i32 });
        const gathered_slot = try b.gather(tok_slot, in.ids, E, &.{ T, K }, .{ .batch_axis = T });
        break :blk .{ b_end, gathered_slot };
    } else blk: {
        op = b.tensorOperation(.{});
        const onehot = try op.commit(op.where(dist, .eq, 0, 1, 0), .{});
        op = b.tensorOperation(.{});
        const rank = try op.commit(op.fetch(onehot, .{}).cumsum(&.{ T, K }), .{});
        op = b.tensorOperation(.{});
        const blocks = try op.commit(op.fetch(onehot, .{}).reduce(&.{ T, K }, .addi).addi(bb - 1).binary(.shr_arith, log2_bb), .{});
        op = b.tensorOperation(.{});
        const b_end = try op.commit(op.fetch(blocks, .{}).cumsum(&.{E}), .{});
        op = b.tensorOperation(.{});
        const start_rows = try op.commit(op.fetch(b_end, .{}).subi(op.fetch(blocks, .{})).muli(bb), .{});
        op = b.tensorOperation(.{});
        const s = try op.commit(op.fetch(rank, .{}).addi(op.fetch(start_rows, .{})).muli(op.fetch(onehot, .{})).reduce(&.{E}, .addi).subi(1), .{});
        break :blk .{ b_end, s };
    };
    // The expert of block g: how many experts end at or before g.
    const block_ids = try b.arange(chunks * bpc, .i32, &.{BG}, .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const ends = try op.commit(op.fetch(block_end, .{}).subi(op.fetch(block_ids, .{})), .{});
    op = b.tensorOperation(.{});
    const ended = try op.commit(op.where(ends, .le, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    // Padding blocks past the last expert reuse the last one.
    const block_expert = try op.commit(op.fetch(ended, .{}).reduce(&.{E}, .addi).binary(.mini, cfg.local_num_experts - 1), .{});
    const total_blocks = try b.reduceMaxI32(block_end);
    const used = try b.symExpr(.div, try b.symExpr(.add, total_blocks, bpc - 1), bpc);

    // Per-PE dynamic live gather counts (`[Go, Pe=8]` with `Slot = bpc / 8 >= 2`) on prefill
    // (`T >= 64`) so tail chunks skip dead expert weight HBM loads under `"GatherLocal"` without
    // adding SPM staging overhead on decode (`T <= 32`) or propagating sparsity downstream.
    const use_pe_live = cfg.num_tokens >= 64 and bpc >= 16 and @rem(bpc, 8) == 0;
    const pe_count: i64 = 8;
    const slot_size: i64 = if (use_pe_live) @divExact(bpc, pe_count) else 1;
    const Pe: ?tcl.Axis = if (use_pe_live) b.axis("Pe", pe_count) else null;
    const Slot: ?tcl.Axis = if (use_pe_live) b.axis("Slot", slot_size) else null;
    const chunk_live: ?builder.Tensor = if (use_pe_live) blk: {
        const pe_starts = try b.reshape(
            try b.arange(chunks * bpc, .i32, &.{b.axis("GoPe", chunks * pe_count)}, .{ .step = slot_size }),
            &.{ Go, Pe.? },
            .{},
        );
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const rem = try op.commit(op.fetch(pe_starts, .{}).muli(-1).addi(op.fetch(total_blocks, .{})), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        break :blk try op.commit(op.fetch(rem, .{}).binary(.maxi, 0).binary(.mini, @as(i32, @intCast(slot_size))), .{});
    } else null;

    const is_quantized = comptime format.isQuantized();
    const uses_fp8_act = comptime format.usesFp8Act();
    const shared_format = comptime auxSharedFormat(aux);

    // Hoist FP8 activation quantization BEFORE scatter so `[T, D]` is quantized once
    // (shared with the fused FP8 shared expert when present) and scattered rows move `f8_e4`
    // (`1 B/elem`) + `f32` block scales instead of `2 B/elem` BF16.
    const xq_hoisted: ?QuantizedFp8 = if (uses_fp8_act) try quantizeFp8(b, in.x, D, comptime format.blockSize()) else null;
    const rows_bf16: ?builder.Tensor = if (!uses_fp8_act)
        try b.reshape(try b.scatter(in.x, slot, GB, &.{ GB, D }, .{}), &.{ Go, BGi, BB, D }, .{})
    else
        null;
    const rows_q: ?builder.Tensor = if (uses_fp8_act) blk: {
        const xq_flat = try b.reshape(xq_hoisted.?.q, &.{ T, D }, .{});
        break :blk try b.reshape(try b.scatter(xq_flat, slot, GB, &.{ GB, D }, .{}), &.{ Go, BGi, BB, D }, .{});
    } else null;
    const rows_s: ?builder.Tensor = if (uses_fp8_act)
        try b.reshape(try b.scatter(xq_hoisted.?.scale, slot, GB, &.{ GB, xq_hoisted.?.group }, .{}), &.{ Go, BGi, BB, xq_hoisted.?.group }, .{})
    else
        null;

    const row_weights: ?builder.Tensor = if (cfg.routing_weight_placement == .before_down)
        try b.reshape(try b.scatter(in.w, slot, GB, &.{GB}, .{}), &.{ Go, BGi, BB }, .{})
    else
        null;
    const chunk_experts = if (use_pe_live)
        try b.reshape(block_expert, &.{ Go, Pe.?, Slot.? }, .{})
    else
        try b.reshape(block_expert, &.{ Go, BGi }, .{});
    const gate_up: builder.Tensor = if (gate_up_layout == .concat_4d)
        in.gate_up.?
    else if (gate_up_layout == .concat_3d)
        try b.reshape(in.gate_up.?, &.{ E, a.S2, I, D }, .{})
    else
        undefined;

    const act_params = ActivationParams.fromCfg(cfg);
    // LUT constants and per-block global scales must be hoisted at `loop_depth == 0`.
    const fp4_lut: ?builder.Tensor = if (format == .nvfp4) try fp4PairedBf16Lut(b) else null;
    const e8m0_lut: ?builder.Tensor = if (format == .mxfp8) try e8m0Bf16Lut(b) else null;
    const chunk_gs_tables: SelectedGlobalScales = if (comptime format.hasGlobalScale()) blk: {
        const b_dist_op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
        const b_dist = try b_dist_op.commit(b_dist_op.fetch(block_expert, .{}).subi(b_dist_op.fetch(experts, .{})), .{});
        const sel = try selectGlobalScalesFromDist(b, in, b_dist, &.{ BG, E }, E, format, gate_up_layout);
        break :blk .{
            .gate_up = if (sel.gate_up) |t| try b.reshape(t, &.{ Go, BGi }, .{}) else null,
            .gate = if (sel.gate) |t| try b.reshape(t, &.{ Go, BGi }, .{}) else null,
            .up = if (sel.up) |t| try b.reshape(t, &.{ Go, BGi }, .{}) else null,
            .down = if (sel.down) |t| try b.reshape(t, &.{ Go, BGi }, .{}) else null,
        };
    } else .{};

    const gu_dtype: ?tcl.DType = if (is_quantized) .bf16 else null;
    // Store routed block outputs in BF16 (2x less HBM scratchpad write + per_route gather
    // bandwidth than F32, matching PR #157 `blocks.rs`/`waves.rs`); final K-reduction
    // accumulates in F32 below.
    var loop = b.openFor(used, .{try b.scratchpad(.bf16, &.{ Go, BGi, BB, D })});
    {
        const chunk_bf16: builder.Tensor = if (!uses_fp8_act) try b.indexRead(rows_bf16.?, loop.iv) else undefined;
        const chunk_xq: ?QuantizedFp8 = if (uses_fp8_act) blk: {
            const xq_h = xq_hoisted.?;
            const cq_flat = try b.indexRead(rows_q.?, loop.iv);
            const cq = try b.reshape(cq_flat, &.{ BGi, BB, xq_h.group, xq_h.lane }, .{});
            const cs = try b.indexRead(rows_s.?, loop.iv);
            break :blk .{ .q = cq, .scale = cs, .group = xq_h.group, .lane = xq_h.lane };
        } else null;
        const chunk_w: ?builder.Tensor = if (row_weights) |rw| try b.indexRead(rw, loop.iv) else null;
        const ids_raw = try b.indexRead(chunk_experts, loop.iv);
        const ids = if (use_pe_live) try b.reshape(ids_raw, &.{BGi}, .{}) else ids_raw;
        const live_pe: ?builder.Tensor = if (chunk_live) |cl| try b.indexRead(cl, loop.iv) else null;
        const dn = if (use_pe_live)
            try b.reshape(
                try b.gather(in.down, ids_raw, E, if (down_layout == .id) &.{ Pe.?, Slot.?, I, D } else &.{ Pe.?, Slot.?, D, I }, .{ .valid_length = live_pe }),
                if (down_layout == .id) &.{ BGi, I, D } else &.{ BGi, D, I },
                .{},
            )
        else
            try b.gather(in.down, ids, E, if (down_layout == .id) &.{ BGi, I, D } else &.{ BGi, D, I }, .{});
        const scales = try gatherScales(b, a, in, ids, &.{BGi}, e8m0_lut, format, gate_up_layout, down_layout);
        const chunk_gs: SelectedGlobalScales = if (comptime format.hasGlobalScale()) .{
            .gate_up = if (chunk_gs_tables.gate_up) |t| try b.indexRead(t, loop.iv) else null,
            .gate = if (chunk_gs_tables.gate) |t| try b.indexRead(t, loop.iv) else null,
            .up = if (chunk_gs_tables.up) |t| try b.indexRead(t, loop.iv) else null,
            .down = if (chunk_gs_tables.down) |t| try b.indexRead(t, loop.iv) else null,
        } else .{};
        const act = if (gate_up_layout == .split) blk: {
            const g_w = if (use_pe_live)
                try b.reshape(try b.gather(in.gate.?, ids_raw, E, &.{ Pe.?, Slot.?, I, D }, .{ .valid_length = live_pe }), &.{ BGi, I, D }, .{})
            else
                try b.gather(in.gate.?, ids, E, &.{ BGi, I, D }, .{});
            const u_w = if (use_pe_live)
                try b.reshape(try b.gather(in.up.?, ids_raw, E, &.{ Pe.?, Slot.?, I, D }, .{ .valid_length = live_pe }), &.{ BGi, I, D }, .{})
            else
                try b.gather(in.up.?, ids, E, &.{ BGi, I, D }, .{});
            const h_g = try projectExpert(b, chunk_bf16, chunk_xq, g_w, scales.gate, chunk_gs.gate, fp4_lut, D, I, &.{ BGi, BB, I }, gu_dtype, format);
            const h_u = try projectExpert(b, chunk_bf16, chunk_xq, u_w, scales.up, chunk_gs.up, fp4_lut, D, I, &.{ BGi, BB, I }, gu_dtype, format);
            break :blk try gatedPair(b, h_g, h_u, chunk_w, act_params);
        } else blk: {
            const gu = if (use_pe_live)
                try b.reshape(try b.gather(gate_up, ids_raw, E, &.{ Pe.?, Slot.?, a.S2, I, D }, .{ .valid_length = live_pe }), &.{ BGi, a.S2, I, D }, .{})
            else
                try b.gather(gate_up, ids, E, &.{ BGi, a.S2, I, D }, .{});
            const h = try projectExpert(b, chunk_bf16, chunk_xq, gu, scales.gate_up, chunk_gs.gate_up, fp4_lut, D, I, &.{ BGi, BB, a.S2, I }, gu_dtype, format);
            break :blk try gated(b, a.S2, a.S1, I, h, &.{ BGi, BB }, chunk_w, act_params);
        };
        const y = try projectExpert(b, act, null, dn, scales.down, chunk_gs.down, fp4_lut, I, D, &.{ BGi, BB, D }, .bf16, format);
        try loop.yield(.{try b.indexWrite(loop.carried[0], loop.iv, y)});
    }
    const out = loop.results[0];

    const per_route = try b.gather(try b.reshape(out, &.{ GB, D }, .{}), slot, GB, &.{ T, K, D }, .{});
    const routed_out_dtype: tcl.DType = if (shared_format != null) .f32 else .bf16;
    op = b.tensorOperation(.{});
    const combined = if (cfg.routing_weight_placement == .before_down)
        op.fetch(per_route, .{ .typecast_to = .f32 }).reduce(&.{K}, .addf)
    else
        op.fetch(per_route, .{ .typecast_to = .f32 }).mulf(op.fetch(in.w, .{})).reduce(&.{K}, .addf);
    const routed_y = try op.commit(combined, .{ .dtype = routed_out_dtype });

    if (shared_format != null) {
        try emitSharedAndCombine(b, a, in, cfg, routed_y, xq_hoisted, format, aux);
    } else {
        b.ret(&.{routed_y});
    }
}

/// Number of experts processed per device-loop iteration: `C = 16` for `T >= 16`
/// (2 experts per PE on 8-PE RNGD, minimizing loop trips) and `C = 8` for `T < 16`,
/// keeping at least 2 loop steps (`Go >= 2`) whenever `min(E, T * K) >= 8`.
fn expertsPerChunk(cfg: Cfg) i64 {
    const max_used = @min(cfg.local_num_experts, cfg.num_tokens * cfg.top_k);
    const preferred: i64 = if (cfg.num_tokens >= 16) 16 else 8;
    if (preferred * 2 <= max_used) return preferred;
    if (max_used >= 16) return 8;
    return 4;
}

/// Process the quantized experts selected by the batch in groups sized by `expertsPerChunk`.
/// Load each selected expert once and run it for every token. Hoists FP8 activation quantization
/// (for FP8/MXFP8), LUT constants, and per-expert global scales outside the device loop, and
/// optionally fuses the dense shared expert reusing the hoisted FP8 input quantization.
fn smallBatch(
    b: *tcl.Builder,
    a: Axes,
    in: Args,
    cfg: Cfg,
    comptime format: Format,
    comptime gate_up_layout: GateUpLayout,
    comptime down_layout: DownLayout,
    comptime aux: AuxBranch,
) tcl.FinishError!void {
    const uses_fp8_act = comptime format.usesFp8Act();
    const shared_format = comptime auxSharedFormat(aux);
    const block = comptime format.blockSize();
    const act_params = ActivationParams.fromCfg(cfg);
    const chunk = expertsPerChunk(cfg);
    const steps = std.math.divCeil(i64, @min(cfg.local_num_experts, cfg.num_tokens * cfg.top_k), chunk) catch unreachable;
    const C = b.axis("C", chunk);
    const Go = b.axis("Go", steps);
    const J = b.axis("J", steps * chunk);
    const T, const K, const E, const D, const I = .{ a.T, a.K, a.E, a.D, a.I };

    // Each token's routing weight per expert, and the used experts.
    const experts = try b.arange(cfg.local_num_experts, .i32, &.{E}, .{});
    var op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const dist = try op.commit(op.fetch(in.ids, .{}).subi(op.fetch(experts, .{})), .{});
    op = b.tensorOperation(.{});
    const gate = try op.commit(op.where(op.fetch(dist, .{}), .eq, 0, op.fetch(in.w, .{ .broadcast_to = &.{ T, K, E } }), 0.0).reduce(&.{K}, .addf), .{});
    op = b.tensorOperation(.{});
    const onehot = try op.commit(op.where(dist, .eq, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const counts = try op.commit(op.fetch(onehot, .{}).reduce(&.{ T, K }, .addi), .{});
    op = b.tensorOperation(.{});
    const used = try op.commit(op.where(counts, .gt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const position = try op.commit(op.fetch(used, .{}).cumsum(&.{E}), .{});
    // A used expert's rank among them, -1 for the others.
    op = b.tensorOperation(.{});
    const rank = try op.commit(op.fetch(position, .{}).muli(op.fetch(used, .{})).subi(1), .{});
    const total_used = try b.reduceMaxI32(position);
    const trips = try b.symExpr(.div, try b.symExpr(.add, total_used, chunk - 1), chunk);

    // Slot j holds the used expert of rank j and its tokens' weights;
    // slots past the last hold expert 0 with no weight.
    const ranks = try b.arange(steps * chunk, .i32, &.{J}, .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const offset = try op.commit(op.fetch(rank, .{}).subi(op.fetch(ranks, .{})), .{});
    op = b.tensorOperation(.{});
    const slot_experts = try op.commit(op.where(op.fetch(offset, .{}), .eq, 0, op.fetch(experts, .{ .broadcast_to = &.{ E, J } }), 0).reduce(&.{E}, .addi), .{ .dtype = .i32 });
    // A reduction's condition is read plainly, so broadcast it first.
    op = b.tensorOperation(.{});
    const token_offset = try op.commit(op.fetch(offset, .{ .broadcast_to = &.{ T, E, J } }), .{});
    op = b.tensorOperation(.{});
    const slot_gate = try op.commit(op.where(op.fetch(token_offset, .{}), .eq, 0, op.fetch(gate, .{ .broadcast_to = &.{ T, E, J } }), 0.0).reduce(&.{E}, .addf), .{ .dtype = .f32, .axes = &.{ J, T } });

    const step_experts = try b.reshape(slot_experts, &.{ Go, C }, .{});
    const step_gate = try b.reshape(slot_gate, &.{ Go, C, T }, .{});
    const gate_up: builder.Tensor = if (gate_up_layout == .concat_4d)
        in.gate_up.?
    else if (gate_up_layout == .concat_3d)
        try b.reshape(in.gate_up.?, &.{ E, a.S2, I, D }, .{})
    else
        undefined;

    // Hoist LUTs, global scale tables, and (for FP8/MXFP8) activation quantization outside the device loop.
    const fp4_lut: ?builder.Tensor = if (format == .nvfp4) try fp4PairedBf16Lut(b) else null;
    const e8m0_lut: ?builder.Tensor = if (format == .mxfp8) try e8m0Bf16Lut(b) else null;
    const step_gs_tables: SelectedGlobalScales = if (comptime format.hasGlobalScale()) blk: {
        const sel = try selectGlobalScalesFromDist(b, in, offset, &.{ E, J }, E, format, gate_up_layout);
        break :blk .{
            .gate_up = if (sel.gate_up) |t| try b.reshape(t, &.{ Go, C }, .{}) else null,
            .gate = if (sel.gate) |t| try b.reshape(t, &.{ Go, C }, .{}) else null,
            .up = if (sel.up) |t| try b.reshape(t, &.{ Go, C }, .{}) else null,
            .down = if (sel.down) |t| try b.reshape(t, &.{ Go, C }, .{}) else null,
        };
    } else .{};
    const xq_opt: ?QuantizedFp8 = if (uses_fp8_act) try quantizeFp8(b, in.x, D, block) else null;

    var loop = b.openFor(trips, .{try b.full(0, .f32, &.{ T, D })});
    {
        const ids = try b.indexRead(step_experts, loop.iv);
        const weights = try b.indexRead(step_gate, loop.iv);
        const dn = try b.gather(in.down, ids, E, if (down_layout == .id) &.{ C, I, D } else &.{ C, D, I }, .{});
        const scales = try gatherScales(b, a, in, ids, &.{C}, e8m0_lut, format, gate_up_layout, down_layout);
        const step_gs: SelectedGlobalScales = if (comptime format.hasGlobalScale()) .{
            .gate_up = if (step_gs_tables.gate_up) |t| try b.indexRead(t, loop.iv) else null,
            .gate = if (step_gs_tables.gate) |t| try b.indexRead(t, loop.iv) else null,
            .up = if (step_gs_tables.up) |t| try b.indexRead(t, loop.iv) else null,
            .down = if (step_gs_tables.down) |t| try b.indexRead(t, loop.iv) else null,
        } else .{};
        const weight_in_act = cfg.routing_weight_placement == .before_down;
        const act = if (gate_up_layout == .split) blk: {
            const g_w = try b.gather(in.gate.?, ids, E, &.{ C, I, D }, .{});
            const u_w = try b.gather(in.up.?, ids, E, &.{ C, I, D }, .{});
            const h_g = try projectExpert(b, in.x, xq_opt, g_w, scales.gate, step_gs.gate, fp4_lut, D, I, &.{ C, T, I }, .bf16, format);
            const h_u = try projectExpert(b, in.x, xq_opt, u_w, scales.up, step_gs.up, fp4_lut, D, I, &.{ C, T, I }, .bf16, format);
            break :blk try gatedPair(b, h_g, h_u, if (weight_in_act) weights else null, act_params);
        } else blk: {
            const gu = try b.gather(gate_up, ids, E, &.{ C, a.S2, I, D }, .{});
            const h = try projectExpert(b, in.x, xq_opt, gu, scales.gate_up, step_gs.gate_up, fp4_lut, D, I, &.{ C, T, a.S2, I }, .bf16, format);
            break :blk try gated(b, a.S2, a.S1, I, h, &.{ C, T }, if (weight_in_act) weights else null, act_params);
        };
        const per_expert = try projectExpert(b, act, null, dn, scales.down, step_gs.down, fp4_lut, I, D, &.{ C, T, D }, .f32, format);
        op = b.tensorOperation(.{});
        const y = if (weight_in_act)
            try op.commit(op.fetch(per_expert, .{}).reduce(&.{C}, .addf), .{ .dtype = .f32 })
        else
            try op.commit(op.fetch(per_expert, .{}).mulf(op.fetch(weights, .{})).reduce(&.{C}, .addf), .{ .dtype = .f32 });
        op = b.tensorOperation(.{});
        const acc_next = try op.commit(op.fetch(loop.carried[0], .{}).addf(op.fetch(y, .{})), .{ .dtype = .f32 });
        try loop.yield(.{acc_next});
    }
    if (shared_format != null) {
        try emitSharedAndCombine(b, a, in, cfg, loop.results[0], xq_opt, format, aux);
    } else {
        op = b.tensorOperation(.{});
        b.ret(&.{try op.commit(op.fetch(loop.results[0], .{}), .{ .dtype = .bf16 })});
    }
}

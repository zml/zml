//! Furiosa RNGD fused experts in TCL, after Furiosa's production kernels.
const std = @import("std");

const stdx = @import("stdx");

const nn = @import("zml/nn");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;
const kernels = @import("moe.zig");
const api = @import("zml/kernels/moe/api");

/// Maximum token count for the FP8 activation-stationary straight-line per-route schedule
/// (matches Furiosa's `_ACTIVATION_STATIONARY_MAX_T = 4`, avoiding loop overhead during decode).
pub const fp8_per_route_max_tokens = 4;

/// Maximum token count for the quantized small-batch schedule (when `T * K <= local_num_experts`),
/// loading each active expert once per chunk (`C = 8..16`) across all `T` tokens.
pub const fp8_small_batch_max_tokens = 32;

/// Maximum token count for fusing a BF16 auxiliary branch (parallel dense down, or
/// `.per_route` shared expert when `T * K <= local_num_experts`) into `.per_route`.
pub const bf16_per_route_aux_max_tokens = 16;

/// Local shard of a dense shared expert and its optional scalar sigmoid gate, fused into
/// `.per_route`, `.small_batch`, or `.blockwise` when `canFuseSharedExpertFor` (or
/// `canFuseSharedExpert`) holds.
/// `gate_up.weight` must be local `[2 * I_shared, D]` (gate rows followed by up rows),
/// `down.weight` must be local `[D, I_shared]`, and when present `gate.weight` must be `[1, D]` BF16.
/// When `gate` is `null`, the shared expert must be BF16 (dispatched as `.shared_bf16_ungated`).
pub const SharedExpert = struct {
    gate_up: nn.Linear,
    down: nn.Linear,
    gate: ?nn.Linear = null,
};

pub fn canFuseSharedExpert(num_tokens: i64, shared: SharedExpert) bool {
    if (num_tokens <= 0) return false;
    const scheme = shared.gate_up.quantizationScheme();
    if (scheme != shared.down.quantizationScheme()) return false;
    if (shared.gate_up.bias != null or shared.down.bias != null) return false;
    const inter = shared.down.weight.dim(1);
    const hidden = shared.down.weight.dim(0);
    if (shared.gate) |g| {
        if (g.bias != null or g.quantization != null or g.weight.dtype() != .bf16) return false;
        if (g.weight.dim(0) != 1 or g.weight.dim(1) != hidden) return false;
    } else if (scheme != null) {
        return false;
    }
    if (scheme) |s| {
        const block: i64 = switch (s) {
            .fp8_block128 => 128,
            .fp8_block32 => 32,
            else => return false,
        };
        const gq = shared.gate_up.quantization orelse return false;
        const dq = shared.down.quantization orelse return false;
        if (shared.gate_up.weight.dtype() != .f8e4m3fn or shared.down.weight.dtype() != .f8e4m3fn) return false;
        if (gq.swizzled_scales or dq.swizzled_scales or gq.global_scale != null or dq.global_scale != null or gq.input_scale != null or dq.input_scale != null) return false;
        const gdt = gq.scales.dtype();
        const ddt = dq.scales.dtype();
        if ((gdt != .bf16 and gdt != .f32 and gdt != .f8e8m0) or gdt != ddt) return false;
        if (@mod(inter, block) != 0 or @mod(hidden, block) != 0) return false;
        if (shared.gate_up.weight.dim(0) != 2 * inter or shared.gate_up.weight.dim(1) != hidden) return false;
        return gq.scales.dim(0) * block == 2 * inter and gq.scales.dim(1) * block == hidden and
            dq.scales.dim(0) * block == hidden and dq.scales.dim(1) * block == inter;
    }
    return shared.gate_up.weight.dtype() == .bf16 and shared.down.weight.dtype() == .bf16 and
        shared.gate_up.weight.dim(0) == 2 * inter and shared.gate_up.weight.dim(1) == hidden;
}

/// Like `canFuseSharedExpert`, also inspecting the routed experts' quantization scheme:
/// quantized routed experts fuse across `.per_route` (`T <= 4`), `.small_batch`
/// (`5 <= T <= 32` when `T * K <= local_num_experts`), and `.blockwise`
/// for `.fp8_block128`/`.fp8_block32`, reject MXFP8/NVFP4, and require matching block size
/// when `shared` is also FP8.
pub fn canFuseSharedExpertFor(num_tokens: i64, routed_scheme: ?nn.Quantization.Scheme, shared: SharedExpert) bool {
    if (routed_scheme) |rs| {
        switch (rs) {
            .fp8_block128, .fp8_block32 => {},
            else => return false,
        }
        if (shared.gate_up.quantizationScheme()) |ss| {
            if (ss != rs) return false;
        }
    }
    return canFuseSharedExpert(num_tokens, shared);
}

/// Whether a parallel BF16 dense MLP down projection (`mlp_act [T, IM] @ mlp_down [D, IM]`)
/// can be fused into `.per_route`, returning stacked `[2, T, D]` (`[mlp_partial, moe_partial]`).
pub fn canFuseParallelDown(num_tokens: i64, hidden_size: i64, mlp_act: Tensor, mlp_down: nn.Linear) bool {
    if (num_tokens > bf16_per_route_aux_max_tokens) return false;
    if (mlp_down.bias != null or mlp_down.quantization != null) return false;
    if (mlp_act.dtype() != .bf16 or mlp_down.weight.dtype() != .bf16) return false;
    return mlp_act.rank() == 2 and mlp_down.weight.rank() == 2 and
        mlp_act.dim(0) == num_tokens and
        mlp_down.weight.dim(0) == hidden_size and
        mlp_act.dim(1) == mlp_down.weight.dim(1);
}

/// `input` is `{.t, .d}`, routing IDs and weights are `{.t, .topk}`, `gate_up`
/// is `{.expert, .dout = 2 * inter (gate then up), .d}` or 4D `{.expert, .proj = 2, .dout = inter, .d}`,
/// and `down` is `{.expert, .d, .dout = inter}` (or transposed `{.expert, .dout = inter, .d}`).
/// Experts are BF16, block-128/block-32 FP8, block-32 MXFP8, or block-16 NVFP4. Supports SwiGLU
/// (including `limit`), GEGLU with tanh GELU, capped SwiGLU, and `.after_down` / `.before_down` routing weights.
pub fn fusedExperts(input: Tensor, routing: api.LocalRouting, gate_up_linear: nn.Linear, down_linear: nn.Linear, opts: api.Options) Tensor {
    const topk_ids = routing.localIds();
    const act = validateCommon(input, topk_ids, down_linear, opts);
    stdx.debug.assert(gate_up_linear.bias == null, "TCL MoE takes experts without bias", .{});
    const gate_up = unpackExpertWeight(gate_up_linear, .d);
    const down = unpackExpertWeight(down_linear, .dout);
    const format = expertFormat(gate_up_linear, gate_up, down_linear, down);

    const is_4d = gate_up.rank() == 4;
    const down_id = isDownTransposed(down);
    const cfg: kernels.Cfg = .{
        .num_tokens = input.dim(.t),
        .top_k = topk_ids.dim(.topk),
        .local_num_experts = gate_up.dim(.expert),
        .hidden_size = input.dim(.d),
        .expert_intermediate_size = down.dim(.dout),
        .weight_scale_dtype = switch (format) {
            .bf16 => .bf16,
            .fp8_block128, .fp8_block32, .mxfp8 => |s| tcl.from(s.gate_up.dtype()),
            .nvfp4 => |s| tcl.from(s.gate_up.dtype()),
        },
        .activation = std.meta.activeTag(opts.activation),
        .swiglu_limit = act.swiglu_limit,
        .gate_cap = act.gate_cap,
        .up_cap = act.up_cap,
        .routing_weight_placement = opts.routing_weight_placement,
        .all_experts_local = routing.local_num_experts == routing.global_num_experts,
    };
    if (is_4d) {
        stdx.debug.assert(gate_up.dim(.proj) == 2 and gate_up.dim(.dout) == cfg.expert_intermediate_size and down.dim(.d) == cfg.hidden_size and gate_up.dim(.d) == cfg.hidden_size, "TCL MoE: mismatched 4D expert shapes", .{});
    } else {
        stdx.debug.assert(gate_up.dim(.dout) == 2 * cfg.expert_intermediate_size and down.dim(.d) == cfg.hidden_size and gate_up.dim(.d) == cfg.hidden_size, "TCL MoE: mismatched expert shapes", .{});
    }

    const weights = routing.weights.convert(.f32);
    return switch (format) {
        .bf16 => if (is_4d)
            selectScheduleAndRun(.bf16, .concat_4d, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down })
        else
            selectScheduleAndRun(.bf16, .concat_3d, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down }),
        inline .fp8_block128, .fp8_block32, .mxfp8 => |s, tag| if (is_4d)
            selectScheduleAndRun(tag, .concat_4d, down_id, cfg, .{
                .x = input,
                .ids = topk_ids,
                .w = weights,
                .gate_up = gate_up,
                .down = down,
                .gate_up_scale = s.gate_up,
                .down_scale = s.down,
            })
        else
            selectScheduleAndRun(tag, .concat_3d, down_id, cfg, .{
                .x = input,
                .ids = topk_ids,
                .w = weights,
                .gate_up = gate_up,
                .down = down,
                .gate_up_scale = s.gate_up,
                .down_scale = s.down,
            }),
        .nvfp4 => |s| if (is_4d)
            selectScheduleAndRun(.nvfp4, .concat_4d, down_id, cfg, .{
                .x = input,
                .ids = topk_ids,
                .w = weights,
                .gate_up = gate_up,
                .down = down,
                .gate_up_scale = s.gate_up,
                .down_scale = s.down,
                .gate_up_global_scale = s.gate_up_global,
                .down_global_scale = s.down_global,
            })
        else
            selectScheduleAndRun(.nvfp4, .concat_3d, down_id, cfg, .{
                .x = input,
                .ids = topk_ids,
                .w = weights,
                .gate_up = gate_up,
                .down = down,
                .gate_up_scale = s.gate_up,
                .down_scale = s.down,
                .gate_up_global_scale = s.gate_up_global,
                .down_global_scale = s.down_global,
            }),
    };
}

/// Separate `gate` (`{.expert, .dout = inter, .d}`) and `up` (`{.expert, .dout = inter, .d}`)
/// variant used by Expert-TP for per-expert quantized checkpoints (e.g. Qwen3.6 FP8).
pub fn fusedExpertsSplit(
    input: Tensor,
    routing: api.LocalRouting,
    gate_linear: nn.Linear,
    up_linear: nn.Linear,
    down_linear: nn.Linear,
    opts: api.Options,
) Tensor {
    const topk_ids = routing.localIds();
    const act = validateCommon(input, topk_ids, down_linear, opts);
    stdx.debug.assert(gate_linear.bias == null and up_linear.bias == null, "TCL MoE takes experts without bias", .{});
    const gate = unpackExpertWeight(gate_linear, .d);
    const up = unpackExpertWeight(up_linear, .d);
    const down = unpackExpertWeight(down_linear, .dout);
    const format = expertSplitFormat(gate_linear, gate, up_linear, up, down_linear, down);

    const down_id = isDownTransposed(down);
    const cfg: kernels.Cfg = .{
        .num_tokens = input.dim(.t),
        .top_k = topk_ids.dim(.topk),
        .local_num_experts = gate.dim(.expert),
        .hidden_size = input.dim(.d),
        .expert_intermediate_size = down.dim(.dout),
        .weight_scale_dtype = switch (format) {
            .bf16 => .bf16,
            .fp8_block128, .fp8_block32, .mxfp8 => |s| tcl.from(s.gate.dtype()),
            .nvfp4 => |s| tcl.from(s.gate.dtype()),
        },
        .activation = std.meta.activeTag(opts.activation),
        .swiglu_limit = act.swiglu_limit,
        .gate_cap = act.gate_cap,
        .up_cap = act.up_cap,
        .routing_weight_placement = opts.routing_weight_placement,
        .all_experts_local = routing.local_num_experts == routing.global_num_experts,
    };
    stdx.debug.assert(gate.dim(.dout) == cfg.expert_intermediate_size and up.dim(.dout) == cfg.expert_intermediate_size and
        down.dim(.d) == cfg.hidden_size and gate.dim(.d) == cfg.hidden_size and up.dim(.d) == cfg.hidden_size and
        up.dim(.expert) == cfg.local_num_experts, "TCL MoE: mismatched split expert shapes", .{});

    const weights = routing.weights.convert(.f32);
    return switch (format) {
        .bf16 => selectScheduleAndRun(.bf16, .split, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down }),
        inline .fp8_block128, .fp8_block32, .mxfp8 => |s, tag| selectScheduleAndRun(tag, .split, down_id, cfg, .{
            .x = input,
            .ids = topk_ids,
            .w = weights,
            .gate = gate,
            .up = up,
            .down = down,
            .gate_scale = s.gate,
            .up_scale = s.up,
            .down_scale = s.down,
        }),
        .nvfp4 => |s| selectScheduleAndRun(.nvfp4, .split, down_id, cfg, .{
            .x = input,
            .ids = topk_ids,
            .w = weights,
            .gate = gate,
            .up = up,
            .down = down,
            .gate_scale = s.gate,
            .up_scale = s.up,
            .down_scale = s.down,
            .gate_global_scale = s.gate_global,
            .up_global_scale = s.up_global,
            .down_global_scale = s.down_global,
        }),
    };
}

/// Fuses routed experts (`.per_route`, `.small_batch`, or `.blockwise`) with a dense shared expert
/// (gated or ungated) in a single TCL kernel. Callers must verify `canFuseSharedExpertFor`.
pub fn fusedExpertsWithShared(
    input: Tensor,
    routing: api.LocalRouting,
    gate_or_gate_up: nn.Linear,
    up_linear: ?nn.Linear,
    down_linear: nn.Linear,
    shared: SharedExpert,
    opts: api.Options,
) Tensor {
    const topk_ids = routing.localIds();
    const act = validateCommon(input, topk_ids, down_linear, opts);
    stdx.debug.assert(canFuseSharedExpertFor(input.dim(.t), gate_or_gate_up.quantizationScheme(), shared), "TCL MoE fused shared expert preconditions not met", .{});
    stdx.debug.assert(gate_or_gate_up.bias == null and (up_linear == null or up_linear.?.bias == null), "TCL MoE takes experts without bias", .{});

    const shared_inter = shared.down.weight.dim(1);
    const shared_format = sharedFormat(shared);
    const sgu = shared.gate_up.weight.reshape(.{ 2 * shared_inter, input.dim(.d) });
    const sdn = shared.down.weight.reshape(.{ input.dim(.d), shared_inter });
    const sgw: ?Tensor = if (shared.gate) |g| g.weight.reshape(.{ 1, input.dim(.d) }) else null;
    const weights = routing.weights.convert(.f32);

    if (up_linear) |up_lin| {
        const gate = unpackExpertWeight(gate_or_gate_up, .d);
        const up = unpackExpertWeight(up_lin, .d);
        const down = unpackExpertWeight(down_linear, .dout);
        const format = expertSplitFormat(gate_or_gate_up, gate, up_lin, up, down_linear, down);
        const down_id = isDownTransposed(down);
        const cfg: kernels.Cfg = .{
            .num_tokens = input.dim(.t),
            .top_k = topk_ids.dim(.topk),
            .local_num_experts = gate.dim(.expert),
            .hidden_size = input.dim(.d),
            .expert_intermediate_size = down.dim(.dout),
            .weight_scale_dtype = switch (format) {
                .bf16 => .bf16,
                .fp8_block128, .fp8_block32, .mxfp8 => |s| tcl.from(s.gate.dtype()),
                .nvfp4 => |s| tcl.from(s.gate.dtype()),
            },
            .activation = std.meta.activeTag(opts.activation),
            .swiglu_limit = act.swiglu_limit,
            .gate_cap = act.gate_cap,
            .up_cap = act.up_cap,
            .routing_weight_placement = opts.routing_weight_placement,
            .shared_intermediate_size = shared_inter,
            .shared_scale_dtype = switch (shared_format) {
                .bf16 => .bf16,
                .fp8_block128, .fp8_block32 => |ss| tcl.from(ss.gate_up.dtype()),
            },
            .all_experts_local = routing.local_num_experts == routing.global_num_experts,
        };
        return switch (format) {
            .bf16 => switch (shared_format) {
                .bf16 => if (sgw) |gate_w|
                    runShared(.bf16, .split, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })
                else
                    runShared(.bf16, .split, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .shared_gate_up = sgu, .shared_down = sdn }),
                .fp8_block128 => |ss| runShared(.bf16, .split, down_id, .shared_fp8, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
                .fp8_block32 => |ss| runShared(.bf16, .split, down_id, .shared_fp8_block32, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
            },
            .fp8_block128 => |s| switch (shared_format) {
                .bf16 => if (sgw) |gate_w|
                    runShared(.fp8_block128, .split, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .gate_scale = s.gate, .up_scale = s.up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })
                else
                    runShared(.fp8_block128, .split, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .gate_scale = s.gate, .up_scale = s.up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn }),
                .fp8_block128 => |ss| runShared(.fp8_block128, .split, down_id, .shared_fp8, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .gate_scale = s.gate, .up_scale = s.up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
                .fp8_block32 => stdx.debug.panic("TCL MoE fused shared expert block size must match routed experts", .{}),
            },
            .fp8_block32 => |s| switch (shared_format) {
                .bf16 => if (sgw) |gate_w|
                    runShared(.fp8_block32, .split, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .gate_scale = s.gate, .up_scale = s.up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })
                else
                    runShared(.fp8_block32, .split, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .gate_scale = s.gate, .up_scale = s.up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn }),
                .fp8_block32 => |ss| runShared(.fp8_block32, .split, down_id, .shared_fp8_block32, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .gate_scale = s.gate, .up_scale = s.up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
                .fp8_block128 => stdx.debug.panic("TCL MoE fused shared expert block size must match routed experts", .{}),
            },
            .mxfp8, .nvfp4 => stdx.debug.panic("TCL MoE fused shared expert does not support MXFP8/NVFP4 routed experts", .{}),
        };
    }

    const gate_up = unpackExpertWeight(gate_or_gate_up, .d);
    const down = unpackExpertWeight(down_linear, .dout);
    const format = expertFormat(gate_or_gate_up, gate_up, down_linear, down);
    const is_4d = gate_up.rank() == 4;
    const down_id = isDownTransposed(down);
    const cfg: kernels.Cfg = .{
        .num_tokens = input.dim(.t),
        .top_k = topk_ids.dim(.topk),
        .local_num_experts = gate_up.dim(.expert),
        .hidden_size = input.dim(.d),
        .expert_intermediate_size = down.dim(.dout),
        .weight_scale_dtype = switch (format) {
            .bf16 => .bf16,
            .fp8_block128, .fp8_block32, .mxfp8 => |s| tcl.from(s.gate_up.dtype()),
            .nvfp4 => |s| tcl.from(s.gate_up.dtype()),
        },
        .activation = std.meta.activeTag(opts.activation),
        .swiglu_limit = act.swiglu_limit,
        .gate_cap = act.gate_cap,
        .up_cap = act.up_cap,
        .routing_weight_placement = opts.routing_weight_placement,
        .shared_intermediate_size = shared_inter,
        .shared_scale_dtype = switch (shared_format) {
            .bf16 => .bf16,
            .fp8_block128, .fp8_block32 => |ss| tcl.from(ss.gate_up.dtype()),
        },
        .all_experts_local = routing.local_num_experts == routing.global_num_experts,
    };
    if (is_4d) {
        stdx.debug.assert(gate_up.dim(.proj) == 2 and gate_up.dim(.dout) == cfg.expert_intermediate_size and down.dim(.d) == cfg.hidden_size and gate_up.dim(.d) == cfg.hidden_size, "TCL MoE: mismatched 4D expert shapes", .{});
    } else {
        stdx.debug.assert(gate_up.dim(.dout) == 2 * cfg.expert_intermediate_size and down.dim(.d) == cfg.hidden_size and gate_up.dim(.d) == cfg.hidden_size, "TCL MoE: mismatched expert shapes", .{});
    }
    return switch (format) {
        .bf16 => switch (shared_format) {
            .bf16 => if (sgw) |gate_w| (if (is_4d)
                runShared(.bf16, .concat_4d, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })
            else
                runShared(.bf16, .concat_3d, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })) else (if (is_4d)
                runShared(.bf16, .concat_4d, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn })
            else
                runShared(.bf16, .concat_3d, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn })),
            .fp8_block128 => |ss| if (is_4d)
                runShared(.bf16, .concat_4d, down_id, .shared_fp8, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down })
            else
                runShared(.bf16, .concat_3d, down_id, .shared_fp8, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
            .fp8_block32 => |ss| if (is_4d)
                runShared(.bf16, .concat_4d, down_id, .shared_fp8_block32, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down })
            else
                runShared(.bf16, .concat_3d, down_id, .shared_fp8_block32, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
        },
        .fp8_block128 => |s| switch (shared_format) {
            .bf16 => if (sgw) |gate_w| (if (is_4d)
                runShared(.fp8_block128, .concat_4d, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })
            else
                runShared(.fp8_block128, .concat_3d, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })) else (if (is_4d)
                runShared(.fp8_block128, .concat_4d, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn })
            else
                runShared(.fp8_block128, .concat_3d, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn })),
            .fp8_block128 => |ss| if (is_4d)
                runShared(.fp8_block128, .concat_4d, down_id, .shared_fp8, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down })
            else
                runShared(.fp8_block128, .concat_3d, down_id, .shared_fp8, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
            .fp8_block32 => stdx.debug.panic("TCL MoE fused shared expert block size must match routed experts", .{}),
        },
        .fp8_block32 => |s| switch (shared_format) {
            .bf16 => if (sgw) |gate_w| (if (is_4d)
                runShared(.fp8_block32, .concat_4d, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })
            else
                runShared(.fp8_block32, .concat_3d, down_id, .shared_bf16, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = gate_w })) else (if (is_4d)
                runShared(.fp8_block32, .concat_4d, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn })
            else
                runShared(.fp8_block32, .concat_3d, down_id, .shared_bf16_ungated, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn })),
            .fp8_block32 => |ss| if (is_4d)
                runShared(.fp8_block32, .concat_4d, down_id, .shared_fp8_block32, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down })
            else
                runShared(.fp8_block32, .concat_3d, down_id, .shared_fp8_block32, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .shared_gate_up = sgu, .shared_down = sdn, .shared_gate_w = sgw.?, .shared_gate_up_scale = ss.gate_up, .shared_down_scale = ss.down }),
            .fp8_block128 => stdx.debug.panic("TCL MoE fused shared expert block size must match routed experts", .{}),
        },
        .mxfp8, .nvfp4 => stdx.debug.panic("TCL MoE fused shared expert does not support MXFP8/NVFP4 routed experts", .{}),
    };
}

/// Fuses routed experts (`.per_route`) with a parallel BF16 dense MLP down projection
/// (`mlp_act @ mlp_down^T`), returning stacked `{.branch = 2, .t, .d}` (`[mlp_partial, moe_partial]`).
/// Callers must verify `canFuseParallelDown`.
pub fn fusedExpertsWithParallelDown(
    input: Tensor,
    routing: api.LocalRouting,
    gate_or_gate_up: nn.Linear,
    up_linear: ?nn.Linear,
    down_linear: nn.Linear,
    mlp_act: Tensor,
    mlp_down: nn.Linear,
    opts: api.Options,
) Tensor {
    const topk_ids = routing.localIds();
    const act = validateCommon(input, topk_ids, down_linear, opts);
    stdx.debug.assert(canFuseParallelDown(input.dim(.t), input.dim(.d), mlp_act, mlp_down), "TCL MoE fused parallel down preconditions not met", .{});
    stdx.debug.assert(gate_or_gate_up.bias == null and (up_linear == null or up_linear.?.bias == null), "TCL MoE takes experts without bias", .{});

    const mlp_inter = mlp_down.weight.dim(1);
    const weights = routing.weights.convert(.f32);

    if (up_linear) |up_lin| {
        const gate = unpackExpertWeight(gate_or_gate_up, .d);
        const up = unpackExpertWeight(up_lin, .d);
        const down = unpackExpertWeight(down_linear, .dout);
        const format = expertSplitFormat(gate_or_gate_up, gate, up_lin, up, down_linear, down);
        const down_id = isDownTransposed(down);
        const cfg: kernels.Cfg = .{
            .num_tokens = input.dim(.t),
            .top_k = topk_ids.dim(.topk),
            .local_num_experts = gate.dim(.expert),
            .hidden_size = input.dim(.d),
            .expert_intermediate_size = down.dim(.dout),
            .weight_scale_dtype = switch (format) {
                .bf16 => .bf16,
                .fp8_block128, .fp8_block32, .mxfp8 => |s| tcl.from(s.gate.dtype()),
                .nvfp4 => |s| tcl.from(s.gate.dtype()),
            },
            .activation = std.meta.activeTag(opts.activation),
            .swiglu_limit = act.swiglu_limit,
            .gate_cap = act.gate_cap,
            .up_cap = act.up_cap,
            .routing_weight_placement = opts.routing_weight_placement,
            .parallel_down_intermediate_size = mlp_inter,
        };
        return switch (format) {
            .bf16 => runParallelDown(.bf16, .split, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .mlp_act = mlp_act, .mlp_down = mlp_down.weight }),
            inline .fp8_block128, .fp8_block32 => |s, tag| runParallelDown(tag, .split, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate = gate, .up = up, .down = down, .gate_scale = s.gate, .up_scale = s.up, .down_scale = s.down, .mlp_act = mlp_act, .mlp_down = mlp_down.weight }),
            .mxfp8, .nvfp4 => stdx.debug.panic("TCL MoE fused parallel down does not support MXFP8/NVFP4 routed experts", .{}),
        };
    }

    const gate_up = unpackExpertWeight(gate_or_gate_up, .d);
    const down = unpackExpertWeight(down_linear, .dout);
    const format = expertFormat(gate_or_gate_up, gate_up, down_linear, down);
    const is_4d = gate_up.rank() == 4;
    const down_id = isDownTransposed(down);
    const cfg: kernels.Cfg = .{
        .num_tokens = input.dim(.t),
        .top_k = topk_ids.dim(.topk),
        .local_num_experts = gate_up.dim(.expert),
        .hidden_size = input.dim(.d),
        .expert_intermediate_size = down.dim(.dout),
        .weight_scale_dtype = switch (format) {
            .bf16 => .bf16,
            .fp8_block128, .fp8_block32, .mxfp8 => |s| tcl.from(s.gate_up.dtype()),
            .nvfp4 => |s| tcl.from(s.gate_up.dtype()),
        },
        .activation = std.meta.activeTag(opts.activation),
        .swiglu_limit = act.swiglu_limit,
        .gate_cap = act.gate_cap,
        .up_cap = act.up_cap,
        .routing_weight_placement = opts.routing_weight_placement,
        .parallel_down_intermediate_size = mlp_inter,
    };
    return switch (format) {
        .bf16 => if (is_4d)
            runParallelDown(.bf16, .concat_4d, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .mlp_act = mlp_act, .mlp_down = mlp_down.weight })
        else
            runParallelDown(.bf16, .concat_3d, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .mlp_act = mlp_act, .mlp_down = mlp_down.weight }),
        inline .fp8_block128, .fp8_block32 => |s, tag| if (is_4d)
            runParallelDown(tag, .concat_4d, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .mlp_act = mlp_act, .mlp_down = mlp_down.weight })
        else
            runParallelDown(tag, .concat_3d, down_id, cfg, .{ .x = input, .ids = topk_ids, .w = weights, .gate_up = gate_up, .down = down, .gate_up_scale = s.gate_up, .down_scale = s.down, .mlp_act = mlp_act, .mlp_down = mlp_down.weight }),
        .mxfp8, .nvfp4 => stdx.debug.panic("TCL MoE fused parallel down does not support MXFP8/NVFP4 routed experts", .{}),
    };
}

const ActivationCfg = struct {
    swiglu_limit: ?f32 = null,
    gate_cap: ?f32 = null,
    up_cap: ?f32 = null,
};

fn validateCommon(input: Tensor, topk_ids: Tensor, down_linear: nn.Linear, opts: api.Options) ActivationCfg {
    stdx.debug.assert(!opts.quantize_input, "TCL MoE requires quantize_input=false", .{});
    stdx.debug.assert(down_linear.bias == null, "TCL MoE takes experts without bias", .{});
    stdx.debug.assert(opts.normalize.per_route_after_down == null, "tcl backend does not support normalize.per_route_after_down", .{});
    stdx.debug.assert(input.dtype() == .bf16 and topk_ids.dtype() == .i32, "TCL MoE takes BF16 activations and i32 ids", .{});
    return switch (opts.activation) {
        .swiglu => |p| blk: {
            stdx.debug.assert(p.scale == null and p.bias == null, "TCL MoE SwiGLU supports optional limit only (no scale/bias)", .{});
            break :blk .{ .swiglu_limit = p.limit };
        },
        .geglu_tanh => .{},
        .capped_swiglu => |p| blk: {
            stdx.debug.assert(p.gate_cap > 0 and p.up_cap > 0, "TCL MoE capped SwiGLU requires positive gate_cap and up_cap", .{});
            break :blk .{ .gate_cap = p.gate_cap, .up_cap = p.up_cap };
        },
        else => stdx.debug.panic("TCL MoE supports SwiGLU, GEGLU-tanh, or capped SwiGLU, got {s}", .{@tagName(opts.activation)}),
    };
}

fn unpackExpertWeight(linear: nn.Linear, comptime contracting: @EnumLiteral()) Tensor {
    if (nn.isPackedFp4(linear.quantizationScheme(), linear.weight.dtype())) {
        return nn.unpackFp4(linear.weight, contracting, contracting);
    }
    return linear.weight;
}

const Scales = struct { gate_up: Tensor, down: Tensor };
const SplitScales = struct { gate: Tensor, up: Tensor, down: Tensor };
const Nvfp4Scales = struct { gate_up: Tensor, down: Tensor, gate_up_global: Tensor, down_global: Tensor };
const Nvfp4SplitScales = struct { gate: Tensor, up: Tensor, down: Tensor, gate_global: Tensor, up_global: Tensor, down_global: Tensor };

const SharedFormat = union(enum) {
    bf16: void,
    fp8_block128: Scales,
    fp8_block32: Scales,
};

const Format = union(kernels.Format) {
    bf16: void,
    fp8_block128: Scales,
    fp8_block32: Scales,
    mxfp8: Scales,
    nvfp4: Nvfp4Scales,
};

const SplitFormat = union(kernels.Format) {
    bf16: void,
    fp8_block128: SplitScales,
    fp8_block32: SplitScales,
    mxfp8: SplitScales,
    nvfp4: Nvfp4SplitScales,
};

fn expertFormat(gate_up: nn.Linear, gate_up_w: Tensor, down: nn.Linear, down_w: Tensor) Format {
    const scheme = gate_up.quantizationScheme();
    stdx.debug.assert(scheme == down.quantizationScheme(), "TCL MoE projections must have matching quantization schemes", .{});
    return switch (scheme orelse {
        stdx.debug.assert(gate_up_w.dtype() == .bf16 and down_w.dtype() == .bf16, "TCL MoE unquantized expert weights must be BF16", .{});
        return .bf16;
    }) {
        .fp8_block128 => blk: {
            const scales: Scales = .{ .gate_up = fp8Scales(gate_up, 128), .down = fp8Scales(down, 128) };
            stdx.debug.assert(scales.gate_up.dtype() == scales.down.dtype(), "TCL MoE projection scales must have matching types", .{});
            break :blk .{ .fp8_block128 = scales };
        },
        .fp8_block32 => blk: {
            const scales: Scales = .{ .gate_up = fp8Scales(gate_up, 32), .down = fp8Scales(down, 32) };
            stdx.debug.assert(scales.gate_up.dtype() == scales.down.dtype(), "TCL MoE projection scales must have matching types", .{});
            break :blk .{ .fp8_block32 = scales };
        },
        .mxfp8 => blk: {
            const scales: Scales = .{ .gate_up = mxfp8Scales(gate_up, .d, .dout), .down = mxfp8Scales(down, .dout, .d) };
            stdx.debug.assert(scales.gate_up.dtype() == scales.down.dtype(), "TCL MoE MXFP8 scales must have matching types", .{});
            break :blk .{ .mxfp8 = scales };
        },
        .nvfp4 => blk: {
            const gu = nvfp4Scales(gate_up, gate_up_w, .d, .dout);
            const dn = nvfp4Scales(down, down_w, .dout, .d);
            stdx.debug.assert(gu.scales.dtype() == dn.scales.dtype(), "TCL MoE NVFP4 scales must have matching types", .{});
            break :blk .{ .nvfp4 = .{ .gate_up = gu.scales, .down = dn.scales, .gate_up_global = gu.global, .down_global = dn.global } };
        },
        else => |unsupported| stdx.debug.panic("TCL MoE does not support quantization scheme {s}", .{@tagName(unsupported)}),
    };
}

fn expertSplitFormat(gate: nn.Linear, gate_w: Tensor, up: nn.Linear, up_w: Tensor, down: nn.Linear, down_w: Tensor) SplitFormat {
    const scheme = gate.quantizationScheme();
    stdx.debug.assert(scheme == up.quantizationScheme() and scheme == down.quantizationScheme(), "TCL MoE projections must have matching quantization schemes", .{});
    return switch (scheme orelse {
        stdx.debug.assert(gate_w.dtype() == .bf16 and up_w.dtype() == .bf16 and down_w.dtype() == .bf16, "TCL MoE unquantized expert weights must be BF16", .{});
        return .bf16;
    }) {
        .fp8_block128 => blk: {
            const scales: SplitScales = .{ .gate = fp8Scales(gate, 128), .up = fp8Scales(up, 128), .down = fp8Scales(down, 128) };
            stdx.debug.assert(scales.gate.dtype() == scales.up.dtype() and scales.gate.dtype() == scales.down.dtype(), "TCL MoE projection scales must have matching types", .{});
            break :blk .{ .fp8_block128 = scales };
        },
        .fp8_block32 => blk: {
            const scales: SplitScales = .{ .gate = fp8Scales(gate, 32), .up = fp8Scales(up, 32), .down = fp8Scales(down, 32) };
            stdx.debug.assert(scales.gate.dtype() == scales.up.dtype() and scales.gate.dtype() == scales.down.dtype(), "TCL MoE projection scales must have matching types", .{});
            break :blk .{ .fp8_block32 = scales };
        },
        .mxfp8 => blk: {
            const scales: SplitScales = .{ .gate = mxfp8Scales(gate, .d, .dout), .up = mxfp8Scales(up, .d, .dout), .down = mxfp8Scales(down, .dout, .d) };
            stdx.debug.assert(scales.gate.dtype() == scales.up.dtype() and scales.gate.dtype() == scales.down.dtype(), "TCL MoE MXFP8 scales must have matching types", .{});
            break :blk .{ .mxfp8 = scales };
        },
        .nvfp4 => blk: {
            const g = nvfp4Scales(gate, gate_w, .d, .dout);
            const u = nvfp4Scales(up, up_w, .d, .dout);
            const dn = nvfp4Scales(down, down_w, .dout, .d);
            stdx.debug.assert(g.scales.dtype() == u.scales.dtype() and g.scales.dtype() == dn.scales.dtype(), "TCL MoE NVFP4 scales must have matching types", .{});
            break :blk .{ .nvfp4 = .{ .gate = g.scales, .up = u.scales, .down = dn.scales, .gate_global = g.global, .up_global = u.global, .down_global = dn.global } };
        },
        else => |unsupported| stdx.debug.panic("TCL MoE does not support quantization scheme {s}", .{@tagName(unsupported)}),
    };
}

fn sharedFormat(shared: SharedExpert) SharedFormat {
    const scheme = shared.gate_up.quantizationScheme() orelse return .bf16;
    const raw_gq = shared.gate_up.quantization.?.scales;
    const raw_dq = shared.down.quantization.?.scales;
    const gq = if (raw_gq.dtype() == .f8e8m0) raw_gq.convert(.f32) else raw_gq;
    const dq = if (raw_dq.dtype() == .f8e8m0) raw_dq.convert(.f32) else raw_dq;
    const scales: Scales = .{
        .gate_up = gq.reshape(.{ gq.dim(0), gq.dim(1) }),
        .down = dq.reshape(.{ dq.dim(0), dq.dim(1) }),
    };
    return switch (scheme) {
        .fp8_block128 => .{ .fp8_block128 = scales },
        .fp8_block32 => .{ .fp8_block32 = scales },
        else => stdx.debug.panic("TCL MoE shared expert supports BF16, block-128 FP8, or block-32 FP8", .{}),
    };
}

fn fp8Scales(linear: nn.Linear, comptime block_size: i64) Tensor {
    const q = linear.quantization.?;
    stdx.debug.assert(linear.weight.dtype() == .f8e4m3fn and !q.swizzled_scales and q.global_scale == null and q.input_scale == null, "TCL MoE takes plain E4M3FN block FP8 weights", .{});
    const sdt = q.scales.dtype();
    stdx.debug.assert(sdt == .bf16 or sdt == .f32 or sdt == .f8e8m0, "TCL MoE FP8 scales must be BF16, F32, or E8M0", .{});
    const w = linear.weight;
    const scale = if (sdt == .f8e8m0) q.scales.convert(.f32) else q.scales;
    stdx.debug.assert(scale.rank() == w.rank() and @mod(w.dim(.d), block_size) == 0 and @mod(w.dim(.dout), block_size) == 0 and scale.dim(.expert) == w.dim(.expert) and scale.dim(.d) * block_size == w.dim(.d) and scale.dim(.dout) * block_size == w.dim(.dout), "TCL MoE FP8 scales must cover {}x{} weight blocks", .{ block_size, block_size });
    if (w.rank() == 4) {
        stdx.debug.assert(scale.dim(.proj) == w.dim(.proj), "TCL MoE 4D FP8 scales must match .proj dimension", .{});
    }
    return scale;
}

fn mxfp8Scales(linear: nn.Linear, comptime contracting: @EnumLiteral(), comptime out_tag: @EnumLiteral()) Tensor {
    const q = linear.quantization.?;
    stdx.debug.assert(linear.weight.dtype() == .f8e4m3fn and !q.swizzled_scales and q.global_scale == null and q.input_scale == null, "TCL MoE takes plain E4M3FN MXFP8 weights", .{});
    const sdt = q.scales.dtype();
    stdx.debug.assert(sdt == .f8e8m0 or sdt == .u8 or sdt == .bf16 or sdt == .f32, "TCL MoE MXFP8 scales must be E8M0/U8, BF16, or F32", .{});
    const w = linear.weight;
    const scale = if (sdt == .u8) q.scales.bitCast(.f8e8m0) else q.scales;
    stdx.debug.assert(scale.rank() == w.rank() and @mod(w.dim(contracting), 32) == 0 and scale.dim(.expert) == w.dim(.expert) and scale.dim(out_tag) == w.dim(out_tag) and scale.dim(contracting) * 32 == w.dim(contracting), "TCL MoE MXFP8 scales must cover 1x32 weight blocks along {s}", .{@tagName(contracting)});
    if (w.rank() == 4) {
        stdx.debug.assert(scale.dim(.proj) == w.dim(.proj), "TCL MoE 4D MXFP8 scales must match .proj dimension", .{});
    }
    return scale;
}

fn nvfp4Scales(linear: nn.Linear, unpacked_w: Tensor, comptime contracting: @EnumLiteral(), comptime out_tag: @EnumLiteral()) struct { scales: Tensor, global: Tensor } {
    const q = linear.quantization.?;
    stdx.debug.assert(unpacked_w.dtype() == .f4e2m1 and !q.swizzled_scales and q.input_scale == null, "TCL MoE takes plain F4E2M1FN (or packed U8) NVFP4 weights", .{});
    const sdt = q.scales.dtype();
    stdx.debug.assert(sdt == .f8e4m3fn or sdt == .bf16 or sdt == .f32, "TCL MoE NVFP4 scales must be F8E4M3FN, BF16, or F32", .{});
    const scale = q.scales;
    stdx.debug.assert(scale.rank() == unpacked_w.rank() and @mod(unpacked_w.dim(contracting), 16) == 0 and scale.dim(.expert) == unpacked_w.dim(.expert) and scale.dim(out_tag) == unpacked_w.dim(out_tag) and scale.dim(contracting) * 16 == unpacked_w.dim(contracting), "TCL MoE NVFP4 scales must cover 1x16 weight blocks along {s}", .{@tagName(contracting)});
    if (unpacked_w.rank() == 4) {
        stdx.debug.assert(scale.dim(.proj) == unpacked_w.dim(.proj), "TCL MoE 4D NVFP4 scales must match .proj dimension", .{});
    }
    const num_experts = unpacked_w.dim(.expert);
    const target_shape = zml.Shape.init(.{num_experts}, .f32);
    const global: Tensor = if (q.global_scale) |gs_val| blk: {
        const mult = gs_val.asMultiplier().convert(.f32);
        if (mult.rank() == 0) {
            break :blk mult.broad(target_shape);
        }
        if (mult.count() == 1) {
            break :blk mult.reshape(.{}).broad(target_shape);
        }
        stdx.debug.assert(mult.rank() == 1 and mult.dim(0) == num_experts, "TCL MoE NVFP4 global_scale must be scalar or [E], got {f}", .{mult.shape()});
        break :blk mult.reshape(.{num_experts});
    } else Tensor.scalar(1.0, .f32).broad(target_shape);
    return .{ .scales = scale, .global = global };
}

fn isDownTransposed(down: Tensor) bool {
    const is_id = down.shape().hasTag(.dout) == 1 and down.shape().hasTag(.d) == 2;
    const is_di = down.shape().hasTag(.d) == 1 and down.shape().hasTag(.dout) == 2;
    stdx.debug.assert(down.rank() == 3 and down.shape().hasTag(.expert) == 0 and (is_id or is_di), "TCL MoE expects down weight {{.expert, .d, .dout}} or {{.expert, .dout, .d}}, got {f}", .{down.shape()});
    return is_id;
}

fn selectScheduleAndRun(
    comptime format: kernels.Format,
    comptime gate_up_layout: kernels.GateUpLayout,
    down_id: bool,
    cfg: kernels.Cfg,
    inputs: kernels.KernelWithOpts(format, .per_route, gate_up_layout, .none).Inputs,
) Tensor {
    if (comptime format.isQuantized()) {
        if (cfg.num_tokens <= fp8_per_route_max_tokens) {
            return run(format, .per_route, gate_up_layout, down_id, cfg, inputs);
        }
        if (cfg.num_tokens <= fp8_small_batch_max_tokens and cfg.num_tokens * cfg.top_k <= cfg.local_num_experts) {
            return run(format, .small_batch, gate_up_layout, down_id, cfg, inputs);
        }
        // For T > 32 or T * K > local_num_experts, blockwise packs routes into BB = 8..64
        // expert blocks with pre-scatter FP8 quantization.
        return run(format, .blockwise, gate_up_layout, down_id, cfg, inputs);
    }
    if (cfg.num_tokens * cfg.top_k <= cfg.local_num_experts) {
        return run(format, .per_route, gate_up_layout, down_id, cfg, inputs);
    }
    return run(format, .blockwise, gate_up_layout, down_id, cfg, inputs);
}

fn run(
    comptime format: kernels.Format,
    comptime schedule: kernels.Schedule,
    comptime gate_up_layout: kernels.GateUpLayout,
    down_id: bool,
    cfg: kernels.Cfg,
    inputs: kernels.KernelWithOpts(format, .per_route, gate_up_layout, .none).Inputs,
) Tensor {
    const prepared = if (schedule == .small_batch)
        prepareFp8SmallBatch(cfg, inputs)
    else
        prepareRoutedInputs(cfg, inputs);

    const shape = prepared.x.shape();
    const y = if (comptime format == .nvfp4) blk: {
        stdx.debug.assert(!down_id, "TCL MoE NVFP4 requires standard {{.expert, .d, .dout}} down layout", .{});
        break :blk kernels.KernelFull(format, schedule, gate_up_layout, .di, .none).call(prepared, .{ .y = shape }, .{ .cfg = cfg }).y;
    } else if (down_id)
        kernels.KernelFull(format, schedule, gate_up_layout, .id, .none).call(prepared, .{ .y = shape }, .{ .cfg = cfg }).y
    else
        kernels.KernelFull(format, schedule, gate_up_layout, .di, .none).call(prepared, .{ .y = shape }, .{ .cfg = cfg }).y;
    return y.reshape(inputs.x.shape());
}

fn runShared(
    comptime format: kernels.Format,
    comptime gate_up_layout: kernels.GateUpLayout,
    down_id: bool,
    comptime aux: kernels.AuxBranch,
    cfg: kernels.Cfg,
    inputs: kernels.KernelWithOpts(format, .per_route, gate_up_layout, aux).Inputs,
) Tensor {
    if (comptime format.isQuantized()) {
        if (cfg.num_tokens <= fp8_per_route_max_tokens) {
            return callShared(format, .per_route, gate_up_layout, down_id, aux, cfg, inputs);
        }
        if (cfg.num_tokens <= fp8_small_batch_max_tokens and cfg.num_tokens * cfg.top_k <= cfg.local_num_experts) {
            return callShared(format, .small_batch, gate_up_layout, down_id, aux, cfg, inputs);
        }
        return callShared(format, .blockwise, gate_up_layout, down_id, aux, cfg, inputs);
    }
    if (cfg.num_tokens <= bf16_per_route_aux_max_tokens and cfg.num_tokens * cfg.top_k <= cfg.local_num_experts) {
        return callShared(format, .per_route, gate_up_layout, down_id, aux, cfg, inputs);
    }
    return callShared(format, .blockwise, gate_up_layout, down_id, aux, cfg, inputs);
}

fn callShared(
    comptime format: kernels.Format,
    comptime schedule: kernels.Schedule,
    comptime gate_up_layout: kernels.GateUpLayout,
    down_id: bool,
    comptime aux: kernels.AuxBranch,
    cfg: kernels.Cfg,
    inputs: kernels.KernelWithOpts(format, .per_route, gate_up_layout, aux).Inputs,
) Tensor {
    const prepared = if (schedule == .small_batch)
        prepareFp8SmallBatch(cfg, inputs)
    else
        prepareRoutedInputs(cfg, inputs);
    const shape = prepared.x.shape();
    const y = if (down_id)
        kernels.KernelFull(format, schedule, gate_up_layout, .id, aux).call(prepared, .{ .y = shape }, .{ .cfg = cfg }).y
    else
        kernels.KernelFull(format, schedule, gate_up_layout, .di, aux).call(prepared, .{ .y = shape }, .{ .cfg = cfg }).y;
    return y.reshape(inputs.x.shape());
}

fn runParallelDown(
    comptime format: kernels.Format,
    comptime gate_up_layout: kernels.GateUpLayout,
    down_id: bool,
    cfg: kernels.Cfg,
    inputs: kernels.KernelWithOpts(format, .per_route, gate_up_layout, .parallel_down_bf16).Inputs,
) Tensor {
    const prepared = prepareRoutedInputs(cfg, inputs);
    const out_shape = zml.Shape.init(.{ .branch = 2, .t = cfg.num_tokens, .d = cfg.hidden_size }, .bf16);
    return if (down_id)
        kernels.KernelFull(format, .per_route, gate_up_layout, .id, .parallel_down_bf16).call(prepared, .{ .y = out_shape }, .{ .cfg = cfg }).y
    else
        kernels.KernelFull(format, .per_route, gate_up_layout, .di, .parallel_down_bf16).call(prepared, .{ .y = out_shape }, .{ .cfg = cfg }).y;
}

fn prepareRoutedInputs(cfg: kernels.Cfg, inputs: anytype) @TypeOf(inputs) {
    var prepared = inputs;
    prepared.x = inputs.x.reshape(.{ cfg.num_tokens, cfg.hidden_size });
    const ids = inputs.ids.reshape(.{ cfg.num_tokens, cfg.top_k });
    const w = inputs.w.reshape(.{ cfg.num_tokens, cfg.top_k });
    // These kernels gather every route, and blockwise also scatters each route
    // into an expert slot. Give nonlocal/unrouted routes a valid slot and zero weight.
    const valid = ids.cmp(.GE, Tensor.scalar(0, .i32)).logical(.AND, ids.cmp(.LT, Tensor.scalar(cfg.local_num_experts, .i32)));
    prepared.ids = valid.select(ids, Tensor.scalar(0, .i32));
    prepared.w = valid.select(w, Tensor.scalar(0, .f32));
    return prepared;
}

fn prepareFp8SmallBatch(cfg: kernels.Cfg, inputs: anytype) @TypeOf(inputs) {
    // Non-power-of-two token counts compile natively in FuriosaCompiler; no padding needed.
    // Unrouted/nonlocal IDs (-1) never match `experts = 0..E-1` in `fp8SmallBatch`.
    var prepared = inputs;
    prepared.x = inputs.x.reshape(.{ cfg.num_tokens, cfg.hidden_size });
    prepared.ids = inputs.ids.reshape(.{ cfg.num_tokens, cfg.top_k });
    prepared.w = inputs.w.reshape(.{ cfg.num_tokens, cfg.top_k });
    return prepared;
}

test "tcl fused experts run on furiosa" {
    try testFusedExperts(.{ .swiglu = .{} });
    try testFusedExperts(.geglu_tanh);
}

test "tcl fused experts 4d gate_up with parallel dense down runs on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;

    const t = 1;
    const k = 2;
    const e = 8;
    const d = 256;
    const i = 64;
    const im = 128;
    const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
    const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
    const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
    const gu: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d }, .bf16);
    const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i }, .bf16);
    const mlp_act: Tensor = .init(.{ .b = t, .d = im }, .bf16);
    const mlp_dn: Tensor = .init(.{ .dout = d, .d = im }, .bf16);

    const Mod = struct {
        pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, dn_: Tensor, mlp_act_: Tensor, mlp_dn_: Tensor) Tensor {
            const routing: api.LocalRouting = .{
                .ids = ids_,
                .weights = w_,
                .global_num_experts = @intCast(gu_.dim(.expert)),
                .local_num_experts = @intCast(gu_.dim(.expert)),
            };
            return fusedExpertsWithParallelDown(x_, routing, .init(gu_, null, .d), null, .init(dn_, null, .dout), mlp_act_, .init(mlp_dn_, null, .d), .{
                .activation = .geglu_tanh,
                .quantize_input = false,
                .routing_weight_placement = .after_down,
            });
        }
    };
    var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, dn, mlp_act, mlp_dn }, .{});
    defer exe.deinit();

    var prng: std.Random.DefaultPrng = .init(42);
    const r = prng.random();
    const hx = try allocator.alloc(bf16, t * d);
    defer allocator.free(hx);
    const hgu = try allocator.alloc(bf16, e * 2 * i * d);
    defer allocator.free(hgu);
    const hdn = try allocator.alloc(bf16, e * d * i);
    defer allocator.free(hdn);
    const hma = try allocator.alloc(bf16, t * im);
    defer allocator.free(hma);
    const hmd = try allocator.alloc(bf16, d * im);
    defer allocator.free(hmd);
    for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
    for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) / 16);
    for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) / 8);
    for (hma) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
    for (hmd) |*v| v.* = .fromF32(r.floatNorm(f32) / 8);
    const hids = [_]i32{ 1, 5 };
    const hw = [_]f32{ 0.7, 0.3 };

    var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
    defer bx.deinit();
    var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(&hids));
    defer bids.deinit();
    var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(&hw));
    defer bw.deinit();
    var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
    defer bgu.deinit();
    var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
    defer bdn.deinit();
    var bma: zml.Buffer = try .fromBytes(io, platform, mlp_act.shape(), std.mem.sliceAsBytes(hma));
    defer bma.deinit();
    var bmd: zml.Buffer = try .fromBytes(io, platform, mlp_dn.shape(), std.mem.sliceAsBytes(hmd));
    defer bmd.deinit();

    var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bdn, bma, bmd });
    defer result.deinit();
    var host = try result.toSliceAlloc(allocator, io);
    defer host.free(allocator);
    const out = host.items(bf16);

    // Branch 0: mlp_act @ mlp_dn^T
    for (0..d) |m| {
        var want: f32 = 0;
        for (0..im) |n| want += hma[n].toF32() * hmd[m * im + n].toF32();
        try std.testing.expectApproxEqAbs(want, out[m].toF32(), 2e-2 + 2e-2 * @abs(want));
    }
    // Branch 1: routed MoE GEGLU-tanh
    var moe_want: [d]f32 = @splat(0);
    for (0..k) |j| {
        const ex: usize = @intCast(hids[j]);
        var act: [i]f32 = undefined;
        for (0..i) |n| {
            var g: f32 = 0;
            var u: f32 = 0;
            for (0..d) |m| {
                const xv = hx[m].toF32();
                g += xv * hgu[(ex * 2 * i + n) * d + m].toF32();
                u += xv * hgu[(ex * 2 * i + i + n) * d + m].toF32();
            }
            const gate = 0.5 * g * (1 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (g + 0.044715 * g * g * g)));
            act[n] = gate * u;
        }
        for (0..d) |m| {
            var y: f32 = 0;
            for (0..i) |n| y += act[n] * hdn[(ex * d + m) * i + n].toF32();
            moe_want[m] += hw[j] * y;
        }
    }
    for (moe_want, out[d .. 2 * d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 2e-2 + 2e-2 * @abs(want));
}

fn testFusedExperts(activation: api.Activation) !void {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;

    // With two routes per token and eight experts, four tokens use per-route
    // dispatch and sixteen use blockwise dispatch.
    for ([_]i64{ 4, 16 }) |t| {
        const k = 2;
        const e = 8;
        const d = 256;
        const i = 64;
        const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
        const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
        const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
        const gu: Tensor = .init(.{ .expert = e, .dout = 2 * i, .d = d }, .bf16);
        const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i }, .bf16);
        const Mod = struct {
            pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, dn_: Tensor, act: api.Activation) Tensor {
                const routing: api.LocalRouting = .{
                    .ids = ids_,
                    .weights = w_,
                    .global_num_experts = @intCast(gu_.dim(.expert)),
                    .local_num_experts = @intCast(gu_.dim(.expert)),
                };
                return fusedExperts(x_, routing, .init(gu_, null, .dout), .init(dn_, null, .dout), .{
                    .activation = act,
                    .quantize_input = false,
                    .routing_weight_placement = .after_down,
                });
            }
        };
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, dn, activation }, .{});
        defer exe.deinit();

        var prng: std.Random.DefaultPrng = .init(@intCast(t));
        const r = prng.random();
        const hx = try allocator.alloc(bf16, @intCast(t * d));
        defer allocator.free(hx);
        const hgu = try allocator.alloc(bf16, e * 2 * i * d);
        defer allocator.free(hgu);
        const hdn = try allocator.alloc(bf16, e * d * i);
        defer allocator.free(hdn);
        for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) / 16);
        for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) / 8);
        const hids = try allocator.alloc(i32, @intCast(t * k));
        defer allocator.free(hids);
        const hw = try allocator.alloc(f32, @intCast(t * k));
        defer allocator.free(hw);
        for (0..@intCast(t)) |tok| for (0..k) |j| {
            hids[tok * k + j] = @intCast((tok * 3 + j * 5) % e);
            hw[tok * k + j] = if (j == 0) 0.7 else 0.3;
        };

        var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
        defer bx.deinit();
        var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(hids));
        defer bids.deinit();
        var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(hw));
        defer bw.deinit();
        var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
        defer bgu.deinit();
        var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
        defer bdn.deinit();
        var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bdn });
        defer result.deinit();
        var host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const out = host.items(bf16);

        for (0..@intCast(t)) |tok| {
            var expected: [d]f32 = @splat(0);
            for (0..k) |j| {
                const ex: usize = @intCast(hids[tok * k + j]);
                var act: [i]f32 = undefined;
                for (0..i) |n| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..d) |m| {
                        const xv = hx[tok * d + m].toF32();
                        g += xv * hgu[(ex * 2 * i + n) * d + m].toF32();
                        u += xv * hgu[(ex * 2 * i + i + n) * d + m].toF32();
                    }
                    const gate = switch (activation) {
                        .swiglu => g / (1 + @exp(-g)),
                        .geglu_tanh => 0.5 * g * (1 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (g + 0.044715 * g * g * g))),
                        else => unreachable,
                    };
                    act[n] = gate * u;
                }
                for (0..d) |m| {
                    var y: f32 = 0;
                    for (0..i) |n| y += act[n] * hdn[(ex * d + m) * i + n].toF32();
                    expected[m] += hw[tok * k + j] * y;
                }
            }
            for (expected, out[tok * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 2e-2 + 2e-2 * @abs(want));
        }
    }
}

test "tcl moe aux fusion decouples bf16 cap from fp8 cap and emits fp8_block32" {
    const mlp_down: nn.Linear = .init(.init(.{ .dout = 256, .d = 128 }, .bf16), null, .d);
    try std.testing.expect(canFuseParallelDown(8, 256, .init(.{ .b = 8, .d = 128 }, .bf16), mlp_down));
    try std.testing.expect(canFuseParallelDown(16, 256, .init(.{ .b = 16, .d = 128 }, .bf16), mlp_down));
    try std.testing.expect(!canFuseParallelDown(17, 256, .init(.{ .b = 17, .d = 128 }, .bf16), mlp_down));

    const shared_bf16: SharedExpert = .{
        .gate_up = .init(.init(.{ .dout = 256, .d = 256 }, .bf16), null, .d),
        .down = .init(.init(.{ .dout = 256, .d = 128 }, .bf16), null, .d),
        .gate = .init(.init(.{ .dout = 1, .d = 256 }, .bf16), null, .d),
    };
    try std.testing.expect(canFuseSharedExpert(8, shared_bf16));
    try std.testing.expect(canFuseSharedExpert(16, shared_bf16));
    try std.testing.expect(canFuseSharedExpert(1024, shared_bf16));
    try std.testing.expect(!canFuseSharedExpert(0, shared_bf16));

    const shared_fp8_b32: SharedExpert = .{
        .gate_up = .{
            .weight = .init(.{ .dout = 256, .d = 256 }, .f8e4m3fn),
            .tag = zml.Shape.toTag(.d),
            .quantization = .{ .scheme = .fp8_block32, .scales = .init(.{ .dout = 8, .sc = 8 }, .f32) },
        },
        .down = .{
            .weight = .init(.{ .dout = 256, .d = 128 }, .f8e4m3fn),
            .tag = zml.Shape.toTag(.d),
            .quantization = .{ .scheme = .fp8_block32, .scales = .init(.{ .dout = 8, .sc = 4 }, .f32) },
        },
        .gate = .init(.init(.{ .dout = 1, .d = 256 }, .bf16), null, .d),
    };
    try std.testing.expect(canFuseSharedExpert(4, shared_fp8_b32));
    try std.testing.expect(canFuseSharedExpert(16, shared_fp8_b32));
    try std.testing.expect(canFuseSharedExpert(1024, shared_fp8_b32));

    // Routed-scheme guard: FP8 routed fuses across per_route (T<=4) and blockwise (T>4),
    // rejects MXFP8/NVFP4 and mismatched FP8 block sizes.
    try std.testing.expect(canFuseSharedExpertFor(16, null, shared_bf16));
    try std.testing.expect(canFuseSharedExpertFor(4, .fp8_block128, shared_bf16));
    try std.testing.expect(canFuseSharedExpertFor(16, .fp8_block128, shared_bf16));
    try std.testing.expect(canFuseSharedExpertFor(1024, .fp8_block128, shared_bf16));
    try std.testing.expect(!canFuseSharedExpertFor(1, .mxfp8, shared_bf16));
    try std.testing.expect(!canFuseSharedExpertFor(1, .nvfp4, shared_bf16));
    try std.testing.expect(canFuseSharedExpertFor(4, .fp8_block32, shared_fp8_b32));
    try std.testing.expect(canFuseSharedExpertFor(16, .fp8_block32, shared_fp8_b32));
    try std.testing.expect(!canFuseSharedExpertFor(4, .fp8_block128, shared_fp8_b32));

    // Ungated BF16 shared expert (Laguna-XS-2.1) fuses across both per_route and blockwise.
    const shared_bf16_ungated: SharedExpert = .{
        .gate_up = shared_bf16.gate_up,
        .down = shared_bf16.down,
    };
    try std.testing.expect(canFuseSharedExpert(16, shared_bf16_ungated));
    try std.testing.expect(canFuseSharedExpert(128, shared_bf16_ungated));
    try std.testing.expect(canFuseSharedExpertFor(16, null, shared_bf16_ungated));
    try std.testing.expect(canFuseSharedExpertFor(4, .fp8_block128, shared_bf16_ungated));
    try std.testing.expect(canFuseSharedExpertFor(16, .fp8_block128, shared_bf16_ungated));
    const shared_fp8_ungated: SharedExpert = .{
        .gate_up = shared_fp8_b32.gate_up,
        .down = shared_fp8_b32.down,
    };
    try std.testing.expect(!canFuseSharedExpert(1, shared_fp8_ungated));

    const ungated_split_ir = try kernels.KernelFull(.bf16, .per_route, .split, .di, .shared_bf16_ungated).emit(std.testing.allocator, .{
        .num_tokens = 1,
        .top_k = 8,
        .local_num_experts = 64,
        .hidden_size = 256,
        .expert_intermediate_size = 128,
        .shared_intermediate_size = 128,
    });
    defer std.testing.allocator.free(ungated_split_ir);
    try std.testing.expect(std.mem.indexOf(u8, ungated_split_ir, "moe_per_route_split_shared_bf16_ungated") != null);
    try std.testing.expect(std.mem.indexOf(u8, ungated_split_ir, "tcl.fusible") != null);
    try std.testing.expect(std.mem.indexOf(u8, ungated_split_ir, "#tcl.symbol<\"IS2\">, #tcl.symbol<\"D\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ungated_split_ir, "#tcl.symbol<\"S1\">, #tcl.symbol<\"D\">") == null);

    const ungated_fp8_4d_ir = try kernels.KernelFull(.fp8_block128, .per_route, .concat_4d, .di, .shared_bf16_ungated).emit(std.testing.allocator, .{
        .num_tokens = 4,
        .top_k = 2,
        .local_num_experts = 8,
        .hidden_size = 256,
        .expert_intermediate_size = 128,
        .shared_intermediate_size = 128,
        .weight_scale_dtype = .f32,
    });
    defer std.testing.allocator.free(ungated_fp8_4d_ir);
    try std.testing.expect(std.mem.indexOf(u8, ungated_fp8_4d_ir, "moe_per_route_fp8_4d_shared_bf16_ungated") != null);
    try std.testing.expect(std.mem.indexOf(u8, ungated_fp8_4d_ir, "tcl.fusible") != null);
    try std.testing.expect(std.mem.indexOf(u8, ungated_fp8_4d_ir, "#tcl.symbol<\"IS2\">, #tcl.symbol<\"D\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ungated_fp8_4d_ir, "#tcl.symbol<\"S1\">, #tcl.symbol<\"D\">") == null);

    const b32_ir = try kernels.KernelWithOpts(.fp8_block32, .per_route, .concat_3d, .none).emit(std.testing.allocator, .{
        .num_tokens = 2,
        .top_k = 2,
        .local_num_experts = 8,
        .hidden_size = 256,
        .expert_intermediate_size = 128,
        .weight_scale_dtype = .f32,
    });
    defer std.testing.allocator.free(b32_ir);
    try std.testing.expect(std.mem.indexOf(u8, b32_ir, "moe_per_route_fp8_b32") != null);
    try std.testing.expect(std.mem.indexOf(u8, b32_ir, "!tcl.logical<f8E4M3FN") != null);
    try std.testing.expect(std.mem.indexOf(u8, b32_ir, "tcl.fusible") != null);
    try std.testing.expect(std.mem.indexOf(u8, b32_ir, "control_tu_clock_stall_cycles = 0") != null);

    const sb_ir = try kernels.KernelFull(.fp8_block128, .small_batch, .concat_3d, .di, .none).emit(std.testing.allocator, .{
        .num_tokens = 8,
        .top_k = 2,
        .local_num_experts = 8,
        .hidden_size = 256,
        .expert_intermediate_size = 128,
        .weight_scale_dtype = .bf16,
    });
    defer std.testing.allocator.free(sb_ir);
    try std.testing.expect(std.mem.indexOf(u8, sb_ir, "control_tu_clock_stall_cycles") == null);
    try std.testing.expect(std.mem.indexOf(u8, sb_ir, "ForLlmModelComputeBound = 200") != null);
    try std.testing.expect(std.mem.indexOf(u8, sb_ir, "dma_preference = 1.2") != null);
    try std.testing.expect(std.mem.indexOf(u8, sb_ir, "Go = 2 : i64") != null);

    const bw_ir = try kernels.KernelFull(.bf16, .blockwise, .concat_3d, .di, .none).emit(std.testing.allocator, .{
        .num_tokens = 16,
        .top_k = 2,
        .local_num_experts = 8,
        .hidden_size = 256,
        .expert_intermediate_size = 128,
    });
    defer std.testing.allocator.free(bw_ir);
    try std.testing.expect(std.mem.indexOf(u8, bw_ir, "control_tu_clock_stall_cycles") == null);

    const dn_id_ir = try kernels.KernelFull(.bf16, .per_route, .concat_4d, .id, .parallel_down_bf16).emit(std.testing.allocator, .{
        .num_tokens = 1,
        .top_k = 2,
        .local_num_experts = 8,
        .hidden_size = 256,
        .expert_intermediate_size = 64,
        .parallel_down_intermediate_size = 128,
    });
    defer std.testing.allocator.free(dn_id_ir);
    try std.testing.expect(std.mem.indexOf(u8, dn_id_ir, "moe_per_route_4d_dn_id_parallel_down") != null);
    try std.testing.expect(std.mem.indexOf(u8, dn_id_ir, "control_tu_clock_stall_cycles = 0") != null);
    try std.testing.expect(std.mem.indexOf(u8, dn_id_ir, "#tcl.symbol<\"E\">, #tcl.symbol<\"I\">, #tcl.symbol<\"D\">") != null);
}

test "tcl moe fp8 uses direct xb/qscale w8a8 and fuses silu*up" {
    const expectSingleFusedSilu = struct {
        fn check(ir: []const u8) !void {
            const sig = std.mem.indexOf(u8, ir, "#tcl.ve_opcode<\"sigmoid\">") orelse return error.TestUnexpectedResult;
            const after_sig = ir[sig..];
            const write_idx = std.mem.indexOf(u8, after_sig, "\"tcl.write\"") orelse return error.TestUnexpectedResult;
            const body = after_sig[0..write_idx];
            // Single fused `Elementwise` kernel computes `sigmoid(gate) * gate * up` before writing BF16 once
            // (two `mulf` instructions after `sigmoid`, no intermediate `tcl.write` BF16 flush).
            const first_mul = std.mem.indexOf(u8, body, "#tcl.ve_opcode<\"mulf\">") orelse return error.TestUnexpectedResult;
            try std.testing.expect(std.mem.indexOf(u8, body[first_mul + 1 ..], "#tcl.ve_opcode<\"mulf\">") != null);
        }
    }.check;

    const expectDirectQuantizeEinsumByVe = struct {
        fn check(ir: []const u8) !void {
            var pos: usize = 0;
            var found = false;
            while (std.mem.indexOfPos(u8, ir, pos, "#tcl.tactic<\"EinsumByVe\">")) |tactic_pos| {
                const write_pos = std.mem.indexOfPos(u8, ir, tactic_pos, "\"tcl.write\"") orelse break;
                const close_line_start = (std.mem.indexOfScalarPos(u8, ir, write_pos, '\n') orelse break) + 1;
                const close_line_end = std.mem.indexOfScalarPos(u8, ir, close_line_start, '\n') orelse ir.len;
                const close_line = ir[close_line_start..close_line_end];
                if (std.mem.indexOf(u8, close_line, "-> !tcl.logical<f8E4M3FN") != null) {
                    const body = ir[tactic_pos..write_pos];
                    // Direct `xb / qscale` in one VE op (no separate `1.0 / qscale` + `mulf`).
                    try std.testing.expect(std.mem.indexOf(u8, body, "#tcl.ve_opcode<\"divf\">") != null);
                    try std.testing.expect(std.mem.indexOf(u8, body, "#tcl.ve_opcode<\"mulf\">") == null);
                    found = true;
                }
                pos = write_pos + 1;
            }
            try std.testing.expect(found);
        }
    }.check;

    const countOccurrences = struct {
        fn count(haystack: []const u8, needle: []const u8) usize {
            var n: usize = 0;
            var pos: usize = 0;
            while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
                n += 1;
                pos = idx + needle.len;
            }
            return n;
        }
    }.count;

    inline for (.{
        .{ kernels.Format.fp8_block128, kernels.Schedule.per_route, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 1) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.per_route, kernels.GateUpLayout.concat_4d, kernels.AuxBranch.none, @as(i64, 1) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.per_route, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 4) },
        .{ kernels.Format.fp8_block32, kernels.Schedule.per_route, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 2) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.small_batch, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 8) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.small_batch, kernels.GateUpLayout.concat_4d, kernels.AuxBranch.none, @as(i64, 8) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.small_batch, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 32) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.blockwise, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 128) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.blockwise, kernels.GateUpLayout.concat_4d, kernels.AuxBranch.none, @as(i64, 128) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.per_route, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.shared_fp8, @as(i64, 4) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.per_route, kernels.GateUpLayout.concat_4d, kernels.AuxBranch.shared_fp8, @as(i64, 1) },
        .{ kernels.Format.fp8_block128, kernels.Schedule.small_batch, kernels.GateUpLayout.concat_4d, kernels.AuxBranch.shared_fp8, @as(i64, 16) },
        .{ kernels.Format.mxfp8, kernels.Schedule.per_route, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 1) },
        .{ kernels.Format.mxfp8, kernels.Schedule.per_route, kernels.GateUpLayout.concat_4d, kernels.AuxBranch.none, @as(i64, 1) },
        .{ kernels.Format.mxfp8, kernels.Schedule.small_batch, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 8) },
        .{ kernels.Format.mxfp8, kernels.Schedule.blockwise, kernels.GateUpLayout.concat_3d, kernels.AuxBranch.none, @as(i64, 128) },
    }) |case| {
        const format, const sched, const layout, const aux, const t = case;
        const ir = try kernels.KernelFull(format, sched, layout, .di, aux).emit(std.testing.allocator, .{
            .num_tokens = t,
            .top_k = 2,
            .local_num_experts = 8,
            .hidden_size = 256,
            .expert_intermediate_size = 128,
            .weight_scale_dtype = if (format == .mxfp8) .f8_e8m0 else .bf16,
            .shared_intermediate_size = if (aux == .shared_fp8) 128 else null,
            .shared_scale_dtype = .bf16,
        });
        defer std.testing.allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "#tcl.reduce_mode<\"Maxf\">") != null);
        // W8A8 DPE contracts matching `f8E4M3FN × f8E4M3FN` (no unimplemented `f8 × bf16` conv=13).
        const dpe_pos = std.mem.indexOf(u8, ir, "\"tcl.dpe\"") orelse return error.TestUnexpectedResult;
        const dpe_line_end = std.mem.indexOfScalarPos(u8, ir, dpe_pos, '\n') orelse ir.len;
        const dpe_line = ir[dpe_pos..dpe_line_end];
        const first_fp8 = std.mem.indexOf(u8, dpe_line, "!tcl.logical<f8E4M3FN") orelse return error.TestUnexpectedResult;
        try std.testing.expect(std.mem.indexOf(u8, dpe_line[first_fp8 + 1 ..], "!tcl.logical<f8E4M3FN") != null);
        try std.testing.expect(std.mem.indexOf(u8, dpe_line, "!tcl.logical<bf16") == null);
        try expectDirectQuantizeEinsumByVe(ir);
        try expectSingleFusedSilu(ir);
    }

    // 4D `.concat_4d` + `.shared_fp8` fuses `gate_proj` + `up_proj` into 4 gathers and 5 DPEs
    // (vs 6 gathers and 6 DPEs for `.split` + `.shared_fp8`).
    const shared_cfg: kernels.Cfg = .{
        .num_tokens = 1,
        .top_k = 8,
        .local_num_experts = 256,
        .hidden_size = 2048,
        .expert_intermediate_size = 128,
        .weight_scale_dtype = .bf16,
        .shared_intermediate_size = 128,
        .shared_scale_dtype = .bf16,
    };
    const ir_4d = try kernels.KernelFull(.fp8_block128, .per_route, .concat_4d, .di, .shared_fp8).emit(std.testing.allocator, shared_cfg);
    defer std.testing.allocator.free(ir_4d);
    const ir_split = try kernels.KernelFull(.fp8_block128, .per_route, .split, .di, .shared_fp8).emit(std.testing.allocator, shared_cfg);
    defer std.testing.allocator.free(ir_split);
    try std.testing.expectEqual(@as(usize, 4), countOccurrences(ir_4d, "\"tcl.graph.gather\""));
    try std.testing.expectEqual(@as(usize, 6), countOccurrences(ir_split, "\"tcl.graph.gather\""));
    try std.testing.expectEqual(@as(usize, 5), countOccurrences(ir_4d, "\"tcl.dpe\""));
    try std.testing.expectEqual(@as(usize, 6), countOccurrences(ir_split, "\"tcl.dpe\""));

    // Blockwise FP8 hoists input quantization before scatter (f8E4M3FN + f32 scatters, no DB Maxf inside
    // `tcl.graph.for`), uses `BB = 8` at `B = 16` / `BB = 64` at `B = 1024`, and fuses `.shared_fp8`.
    const bw_b16_ir = try kernels.KernelFull(.fp8_block128, .blockwise, .concat_4d, .di, .shared_fp8).emit(std.testing.allocator, .{
        .num_tokens = 16,
        .top_k = 8,
        .local_num_experts = 256,
        .hidden_size = 2048,
        .expert_intermediate_size = 256,
        .weight_scale_dtype = .bf16,
        .shared_intermediate_size = 256,
        .shared_scale_dtype = .bf16,
    });
    defer std.testing.allocator.free(bw_b16_ir);
    try std.testing.expect(std.mem.indexOf(u8, bw_b16_ir, "moe_blockwise_fp8_4d_shared_fp8") != null);
    try std.testing.expect(std.mem.indexOf(u8, bw_b16_ir, "BB = 8 : i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, bw_b16_ir, "BGi = 16 : i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, bw_b16_ir, "BG = 128 : i64") != null);
    const for_pos = std.mem.indexOf(u8, bw_b16_ir, "\"tcl.graph.for\"") orelse return error.TestUnexpectedResult;
    const before_for = bw_b16_ir[0..for_pos];
    try std.testing.expect(std.mem.indexOf(u8, before_for, "#tcl.reduce_mode<\"Maxf\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, before_for, "-> !tcl.logical<f8E4M3FN, [#tcl.symbol<\"GB\">, #tcl.symbol<\"D\">]>") != null);
    try std.testing.expect(std.mem.indexOf(u8, before_for, "-> !tcl.logical<f32, [#tcl.symbol<\"GB\">, #tcl.symbol<\"DG\">]>") != null);
    const loop_end_pos = std.mem.indexOfPos(u8, bw_b16_ir, for_pos, "\"tcl.graph.yield\"") orelse return error.TestUnexpectedResult;
    const loop_body = bw_b16_ir[for_pos..loop_end_pos];
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(loop_body, "#tcl.reduce_mode<\"Maxf\">"));
    try std.testing.expect(std.mem.indexOf(u8, loop_body, "axes = [#tcl.symbol<\"DB\">]") == null);
    const after_for = bw_b16_ir[loop_end_pos..];
    try std.testing.expect(std.mem.indexOf(u8, after_for, "#tcl.ve_opcode<\"sigmoid\">") != null);
    try std.testing.expectEqual(@as(usize, 5), countOccurrences(bw_b16_ir, "\"tcl.dpe\""));

    // Fused `.small_batch` at T = 16 uses C = 16, Go = 8, ComputeBound + dma_preference = 1.2,
    // hoists FP8 input quantization once for both routed and shared experts, and fuses `.shared_fp8`.
    const sb_b16_ir = try kernels.KernelFull(.fp8_block128, .small_batch, .concat_4d, .di, .shared_fp8).emit(std.testing.allocator, .{
        .num_tokens = 16,
        .top_k = 8,
        .local_num_experts = 256,
        .hidden_size = 2048,
        .expert_intermediate_size = 256,
        .weight_scale_dtype = .bf16,
        .shared_intermediate_size = 256,
        .shared_scale_dtype = .bf16,
        .all_experts_local = true,
    });
    defer std.testing.allocator.free(sb_b16_ir);
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir, "moe_small_batch_fp8_4d_shared_fp8") != null);
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir, "C = 16 : i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir, "Go = 8 : i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir, "ForLlmModelComputeBound = 200") != null);
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir, "dma_preference = 1.2") != null);
    const sb_for_pos = std.mem.indexOf(u8, sb_b16_ir, "\"tcl.graph.for\"") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir[0..sb_for_pos], "#tcl.reduce_mode<\"Maxf\">") != null);
    const sb_loop_end = std.mem.indexOfPos(u8, sb_b16_ir, sb_for_pos, "\"tcl.graph.yield\"") orelse return error.TestUnexpectedResult;
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir[sb_for_pos..sb_loop_end], "axes = [#tcl.symbol<\"DB\">]") == null);
    try std.testing.expect(std.mem.indexOf(u8, sb_b16_ir[sb_loop_end..], "#tcl.ve_opcode<\"sigmoid\">") != null);
    try std.testing.expectEqual(@as(usize, 5), countOccurrences(sb_b16_ir, "\"tcl.dpe\""));

    // Blockwise at T = 1024 collapses K immediately into [T, E] cumsum + batched gather when
    // all experts are local, and falls back to [T, K, E] cumsum under EP sharding.
    const bw_b1024_ir = try kernels.KernelFull(.fp8_block128, .blockwise, .concat_4d, .di, .shared_fp8).emit(std.testing.allocator, .{
        .num_tokens = 1024,
        .top_k = 8,
        .local_num_experts = 256,
        .hidden_size = 2048,
        .expert_intermediate_size = 256,
        .weight_scale_dtype = .bf16,
        .shared_intermediate_size = 256,
        .shared_scale_dtype = .bf16,
        .all_experts_local = true,
    });
    defer std.testing.allocator.free(bw_b1024_ir);
    try std.testing.expect(std.mem.indexOf(u8, bw_b1024_ir, "BB = 64 : i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, bw_b1024_ir, "BG = 384 : i64") != null);
    try std.testing.expect(std.mem.indexOf(u8, bw_b1024_ir, "batch_axis = #tcl.symbol<\"T\">") != null);

    const bw_b1024_ep_ir = try kernels.KernelFull(.fp8_block128, .blockwise, .concat_4d, .di, .shared_fp8).emit(std.testing.allocator, .{
        .num_tokens = 1024,
        .top_k = 8,
        .local_num_experts = 256,
        .hidden_size = 2048,
        .expert_intermediate_size = 256,
        .weight_scale_dtype = .bf16,
        .shared_intermediate_size = 256,
        .shared_scale_dtype = .bf16,
        .all_experts_local = false,
    });
    defer std.testing.allocator.free(bw_b1024_ep_ir);
    try std.testing.expect(std.mem.indexOf(u8, bw_b1024_ep_ir, "batch_axis = #tcl.symbol<\"T\">") == null);
}

test "tcl fused experts transposed down [E, I, D] with parallel dense down runs on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;

    for ([_]i64{ 1, 8 }) |t| {
        const k = 2;
        const e = 16;
        const d = 256;
        const i = 64;
        const im = 128;
        const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
        const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
        const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
        const gu: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d }, .bf16);
        const dn: Tensor = .init(.{ .expert = e, .dout = i, .d = d }, .bf16);
        const mlp_act: Tensor = .init(.{ .b = t, .d = im }, .bf16);
        const mlp_dn: Tensor = .init(.{ .dout = d, .d = im }, .bf16);

        const Mod = struct {
            pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, dn_: Tensor, mlp_act_: Tensor, mlp_dn_: Tensor) Tensor {
                const routing: api.LocalRouting = .{
                    .ids = ids_,
                    .weights = w_,
                    .global_num_experts = @intCast(gu_.dim(.expert)),
                    .local_num_experts = @intCast(gu_.dim(.expert)),
                };
                return fusedExpertsWithParallelDown(x_, routing, .init(gu_, null, .d), null, .init(dn_, null, .dout), mlp_act_, .init(mlp_dn_, null, .d), .{
                    .activation = .geglu_tanh,
                    .quantize_input = false,
                    .routing_weight_placement = .after_down,
                });
            }
        };
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, dn, mlp_act, mlp_dn }, .{});
        defer exe.deinit();

        var prng: std.Random.DefaultPrng = .init(@intCast(700 + t));
        const r = prng.random();
        const hx = try allocator.alloc(bf16, @intCast(t * d));
        defer allocator.free(hx);
        const hgu = try allocator.alloc(bf16, e * 2 * i * d);
        defer allocator.free(hgu);
        const hdn = try allocator.alloc(bf16, e * i * d);
        defer allocator.free(hdn);
        const hma = try allocator.alloc(bf16, @intCast(t * im));
        defer allocator.free(hma);
        const hmd = try allocator.alloc(bf16, d * im);
        defer allocator.free(hmd);
        for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) / 16);
        for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) / 8);
        for (hma) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hmd) |*v| v.* = .fromF32(r.floatNorm(f32) / 8);
        const hids = try allocator.alloc(i32, @intCast(t * k));
        defer allocator.free(hids);
        const hw = try allocator.alloc(f32, @intCast(t * k));
        defer allocator.free(hw);
        for (0..@intCast(t)) |tok| for (0..k) |j| {
            hids[tok * k + j] = @intCast((tok * 3 + j * 5) % e);
            hw[tok * k + j] = if (j == 0) 0.65 else 0.35;
        };

        var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
        defer bx.deinit();
        var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(hids));
        defer bids.deinit();
        var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(hw));
        defer bw.deinit();
        var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
        defer bgu.deinit();
        var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
        defer bdn.deinit();
        var bma: zml.Buffer = try .fromBytes(io, platform, mlp_act.shape(), std.mem.sliceAsBytes(hma));
        defer bma.deinit();
        var bmd: zml.Buffer = try .fromBytes(io, platform, mlp_dn.shape(), std.mem.sliceAsBytes(hmd));
        defer bmd.deinit();

        var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bdn, bma, bmd });
        defer result.deinit();
        var host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const out = host.items(bf16);

        for (0..@intCast(t)) |tok| {
            for (0..d) |m| {
                var want: f32 = 0;
                for (0..im) |n| want += hma[tok * im + n].toF32() * hmd[m * im + n].toF32();
                try std.testing.expectApproxEqAbs(want, out[tok * d + m].toF32(), 2e-2 + 2e-2 * @abs(want));
            }
            var moe_want: [d]f32 = @splat(0);
            for (0..k) |j| {
                const ex: usize = @intCast(hids[tok * k + j]);
                var act: [i]f32 = undefined;
                for (0..i) |n| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..d) |m| {
                        const xv = hx[tok * d + m].toF32();
                        g += xv * hgu[(ex * 2 * i + n) * d + m].toF32();
                        u += xv * hgu[(ex * 2 * i + i + n) * d + m].toF32();
                    }
                    const gate = 0.5 * g * (1 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (g + 0.044715 * g * g * g)));
                    act[n] = gate * u;
                }
                for (0..d) |m| {
                    var y: f32 = 0;
                    for (0..i) |n| y += act[n] * hdn[(ex * i + n) * d + m].toF32();
                    moe_want[m] += hw[tok * k + j] * y;
                }
            }
            for (moe_want, out[(@as(usize, @intCast(t)) + tok) * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 2e-2 + 2e-2 * @abs(want));
        }
    }
}

test "tcl fused experts 4d gate_up with parallel dense down runs at B=8 on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;

    const t = 8;
    const k = 2;
    const e = 16;
    const d = 256;
    const i = 64;
    const im = 128;
    const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
    const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
    const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
    const gu: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d }, .bf16);
    const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i }, .bf16);
    const mlp_act: Tensor = .init(.{ .b = t, .d = im }, .bf16);
    const mlp_dn: Tensor = .init(.{ .dout = d, .d = im }, .bf16);

    const Mod = struct {
        pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, dn_: Tensor, mlp_act_: Tensor, mlp_dn_: Tensor) Tensor {
            const routing: api.LocalRouting = .{
                .ids = ids_,
                .weights = w_,
                .global_num_experts = @intCast(gu_.dim(.expert)),
                .local_num_experts = @intCast(gu_.dim(.expert)),
            };
            return fusedExpertsWithParallelDown(x_, routing, .init(gu_, null, .d), null, .init(dn_, null, .dout), mlp_act_, .init(mlp_dn_, null, .d), .{
                .activation = .geglu_tanh,
                .quantize_input = false,
                .routing_weight_placement = .after_down,
            });
        }
    };
    var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, dn, mlp_act, mlp_dn }, .{});
    defer exe.deinit();

    var prng: std.Random.DefaultPrng = .init(99);
    const r = prng.random();
    const hx = try allocator.alloc(bf16, t * d);
    defer allocator.free(hx);
    const hgu = try allocator.alloc(bf16, e * 2 * i * d);
    defer allocator.free(hgu);
    const hdn = try allocator.alloc(bf16, e * d * i);
    defer allocator.free(hdn);
    const hma = try allocator.alloc(bf16, t * im);
    defer allocator.free(hma);
    const hmd = try allocator.alloc(bf16, d * im);
    defer allocator.free(hmd);
    for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
    for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) / 16);
    for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) / 8);
    for (hma) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
    for (hmd) |*v| v.* = .fromF32(r.floatNorm(f32) / 8);
    var hids: [t * k]i32 = undefined;
    var hw: [t * k]f32 = undefined;
    for (0..t) |tok| for (0..k) |j| {
        hids[tok * k + j] = @intCast((tok * 3 + j * 5) % e);
        hw[tok * k + j] = if (j == 0) 0.65 else 0.35;
    };

    var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
    defer bx.deinit();
    var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(&hids));
    defer bids.deinit();
    var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(&hw));
    defer bw.deinit();
    var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
    defer bgu.deinit();
    var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
    defer bdn.deinit();
    var bma: zml.Buffer = try .fromBytes(io, platform, mlp_act.shape(), std.mem.sliceAsBytes(hma));
    defer bma.deinit();
    var bmd: zml.Buffer = try .fromBytes(io, platform, mlp_dn.shape(), std.mem.sliceAsBytes(hmd));
    defer bmd.deinit();

    var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bdn, bma, bmd });
    defer result.deinit();
    var host = try result.toSliceAlloc(allocator, io);
    defer host.free(allocator);
    const out = host.items(bf16);

    for (0..t) |tok| {
        for (0..d) |m| {
            var want: f32 = 0;
            for (0..im) |n| want += hma[tok * im + n].toF32() * hmd[m * im + n].toF32();
            try std.testing.expectApproxEqAbs(want, out[tok * d + m].toF32(), 2e-2 + 2e-2 * @abs(want));
        }
        var moe_want: [d]f32 = @splat(0);
        for (0..k) |j| {
            const ex: usize = @intCast(hids[tok * k + j]);
            var act: [i]f32 = undefined;
            for (0..i) |n| {
                var g: f32 = 0;
                var u: f32 = 0;
                for (0..d) |m| {
                    const xv = hx[tok * d + m].toF32();
                    g += xv * hgu[(ex * 2 * i + n) * d + m].toF32();
                    u += xv * hgu[(ex * 2 * i + i + n) * d + m].toF32();
                }
                const gate = 0.5 * g * (1 + std.math.tanh(@sqrt(2.0 / std.math.pi) * (g + 0.044715 * g * g * g)));
                act[n] = gate * u;
            }
            for (0..d) |m| {
                var y: f32 = 0;
                for (0..i) |n| y += act[n] * hdn[(ex * d + m) * i + n].toF32();
                moe_want[m] += hw[tok * k + j] * y;
            }
        }
        for (moe_want, out[(t + tok) * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 2e-2 + 2e-2 * @abs(want));
    }
}

test "tcl fused experts fp8_block32 runs on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const fp8 = zml.floats.Float8E4M3FN;

    for ([_]i64{ 2, 8 }) |t| {
        const k = 2;
        const e = 8;
        const d = 128;
        const i = 64;
        const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
        const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
        const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
        const gu: Tensor = .init(.{ .expert = e, .dout = 2 * i, .d = d }, .f8e4m3fn);
        const gu_s: Tensor = .init(.{ .expert = e, .dout = 2 * i / 32, .d = d / 32 }, .f32);
        const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i }, .f8e4m3fn);
        const dn_s: Tensor = .init(.{ .expert = e, .d = d / 32, .dout = i / 32 }, .f32);
        const Mod = struct {
            pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, gu_s_: Tensor, dn_: Tensor, dn_s_: Tensor) Tensor {
                const routing: api.LocalRouting = .{
                    .ids = ids_,
                    .weights = w_,
                    .global_num_experts = @intCast(gu_.dim(.expert)),
                    .local_num_experts = @intCast(gu_.dim(.expert)),
                };
                const gate_up_lin: nn.Linear = .{
                    .weight = gu_,
                    .tag = zml.Shape.toTag(.d),
                    .quantization = .{ .scheme = .fp8_block32, .scales = gu_s_ },
                };
                const down_lin: nn.Linear = .{
                    .weight = dn_,
                    .tag = zml.Shape.toTag(.dout),
                    .quantization = .{ .scheme = .fp8_block32, .scales = dn_s_ },
                };
                return fusedExperts(x_, routing, gate_up_lin, down_lin, .{
                    .activation = .{ .swiglu = .{} },
                    .quantize_input = false,
                    .routing_weight_placement = .after_down,
                });
            }
        };
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, gu_s, dn, dn_s }, .{});
        defer exe.deinit();

        var prng: std.Random.DefaultPrng = .init(@intCast(t + 100));
        const r = prng.random();
        const hx = try allocator.alloc(bf16, @intCast(t * d));
        defer allocator.free(hx);
        const hgu = try allocator.alloc(fp8, e * 2 * i * d);
        defer allocator.free(hgu);
        const hgus = try allocator.alloc(f32, e * (2 * i / 32) * (d / 32));
        defer allocator.free(hgus);
        const hdn = try allocator.alloc(fp8, e * d * i);
        defer allocator.free(hdn);
        const hdns = try allocator.alloc(f32, e * (d / 32) * (i / 32));
        defer allocator.free(hdns);
        for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgus) |*v| v.* = 0.0625 + 0.0625 * r.float(f32);
        for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hdns) |*v| v.* = 0.125 + 0.125 * r.float(f32);
        const hids = try allocator.alloc(i32, @intCast(t * k));
        defer allocator.free(hids);
        const hw = try allocator.alloc(f32, @intCast(t * k));
        defer allocator.free(hw);
        for (0..@intCast(t)) |tok| for (0..k) |j| {
            hids[tok * k + j] = @intCast((tok * 3 + j * 5) % e);
            hw[tok * k + j] = if (j == 0) 0.7 else 0.3;
        };

        var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
        defer bx.deinit();
        var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(hids));
        defer bids.deinit();
        var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(hw));
        defer bw.deinit();
        var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
        defer bgu.deinit();
        var bgus: zml.Buffer = try .fromBytes(io, platform, gu_s.shape(), std.mem.sliceAsBytes(hgus));
        defer bgus.deinit();
        var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
        defer bdn.deinit();
        var bdns: zml.Buffer = try .fromBytes(io, platform, dn_s.shape(), std.mem.sliceAsBytes(hdns));
        defer bdns.deinit();
        var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bgus, bdn, bdns });
        defer result.deinit();
        var host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const out = host.items(bf16);

        for (0..@intCast(t)) |tok| {
            var expected: [d]f32 = @splat(0);
            for (0..k) |j| {
                const ex: usize = @intCast(hids[tok * k + j]);
                var act: [i]f32 = undefined;
                for (0..i) |n| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..d) |m| {
                        const xv = hx[tok * d + m].toF32();
                        const gs = hgus[(ex * (2 * i / 32) + n / 32) * (d / 32) + m / 32];
                        const us = hgus[(ex * (2 * i / 32) + (i + n) / 32) * (d / 32) + m / 32];
                        g += xv * hgu[(ex * 2 * i + n) * d + m].toF32() * gs;
                        u += xv * hgu[(ex * 2 * i + i + n) * d + m].toF32() * us;
                    }
                    act[n] = (g / (1 + @exp(-g))) * u;
                }
                for (0..d) |m| {
                    var y: f32 = 0;
                    for (0..i) |n| {
                        const ds = hdns[(ex * (d / 32) + m / 32) * (i / 32) + n / 32];
                        y += act[n] * hdn[(ex * d + m) * i + n].toF32() * ds;
                    }
                    expected[m] += hw[tok * k + j] * y;
                }
            }
            for (expected, out[tok * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 8e-2 + 8e-2 * @abs(want));
        }
    }
}

test "tcl moe emits nvfp4 and mxfp8 capped_swiglu across all three schedules" {
    inline for (.{ kernels.Schedule.per_route, kernels.Schedule.small_batch, kernels.Schedule.blockwise }, .{ @as(i64, 1), @as(i64, 8), @as(i64, 128) }) |sched, t| {
        const nv_ir = try kernels.KernelFull(.nvfp4, sched, .concat_4d, .di, .none).emit(std.testing.allocator, .{
            .num_tokens = t,
            .top_k = 4,
            .local_num_experts = 16,
            .hidden_size = 256,
            .expert_intermediate_size = 128,
            .weight_scale_dtype = .f8_e4,
            .activation = .capped_swiglu,
            .gate_cap = 8.0,
            .up_cap = 8.0,
            .routing_weight_placement = .before_down,
        });
        defer std.testing.allocator.free(nv_ir);
        try std.testing.expect(std.mem.indexOf(u8, nv_ir, "moe_" ++ @tagName(sched) ++ "_nvfp4_4d") != null);
        try std.testing.expect(std.mem.indexOf(u8, nv_ir, "!tcl.logical<f4E2M1FN") != null);
        try std.testing.expect(std.mem.indexOf(u8, nv_ir, "paired_nibble = true") != null);
        try std.testing.expect(std.mem.indexOf(u8, nv_ir, "!tcl.logical<f8E4M3FN") != null);
        try std.testing.expect(std.mem.indexOf(u8, nv_ir, "\"tanh\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, nv_ir, "\"sigmoid\"") != null);
        if (sched == .per_route) {
            try std.testing.expect(std.mem.indexOf(u8, nv_ir, "tcl.fusible") != null);
        }

        const mx_ir = try kernels.KernelFull(.mxfp8, sched, .concat_4d, .di, .none).emit(std.testing.allocator, .{
            .num_tokens = t,
            .top_k = 4,
            .local_num_experts = 16,
            .hidden_size = 256,
            .expert_intermediate_size = 128,
            .weight_scale_dtype = .f8_e8m0,
            .activation = .capped_swiglu,
            .gate_cap = 7.0,
            .up_cap = 11.0,
            .routing_weight_placement = .before_down,
        });
        defer std.testing.allocator.free(mx_ir);
        try std.testing.expect(std.mem.indexOf(u8, mx_ir, "moe_" ++ @tagName(sched) ++ "_mxfp8_4d") != null);
        try std.testing.expect(std.mem.indexOf(u8, mx_ir, "!tcl.logical<f8E8M0FNU") != null);
        try std.testing.expect(std.mem.indexOf(u8, mx_ir, "table_lookup") != null);
        try std.testing.expect(std.mem.indexOf(u8, mx_ir, "E8M0LUT") != null);
        try std.testing.expect(std.mem.indexOf(u8, mx_ir, "\"tanh\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, mx_ir, "\"sigmoid\"") != null);
    }
}

test "tcl fused experts nvfp4 capped_swiglu before_down runs on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const fp8 = zml.floats.Float8E4M3FN;
    const fp4_lut = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

    inline for (.{ @as(i64, 1), @as(i64, 8), @as(i64, 68) }, .{ @as(f32, 8.0), @as(f32, 7.0), @as(f32, 8.0) }, .{ @as(f32, 8.0), @as(f32, 11.0), @as(f32, 8.0) }) |t, gc, uc| {
        const k = 2;
        const e = 8;
        const d = 128;
        const i = 64;
        const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
        const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
        const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
        const gu: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d / 2 }, .u8);
        const gu_s: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d / 16 }, .f8e4m3fn);
        const gu_gs: Tensor = .init(.{ .expert = e }, .f32);
        const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i / 2 }, .u8);
        const dn_s: Tensor = .init(.{ .expert = e, .d = d, .dout = i / 16 }, .f8e4m3fn);
        const dn_gs: Tensor = .init(.{ .expert = e }, .f32);
        const Mod = struct {
            pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, gu_s_: Tensor, gu_gs_: Tensor, dn_: Tensor, dn_s_: Tensor, dn_gs_: Tensor) Tensor {
                const routing: api.LocalRouting = .{
                    .ids = ids_,
                    .weights = w_,
                    .global_num_experts = @intCast(gu_.dim(.expert)),
                    .local_num_experts = @intCast(gu_.dim(.expert)),
                };
                const gate_up_lin: nn.Linear = .{
                    .weight = gu_,
                    .tag = zml.Shape.toTag(.d),
                    .quantization = .{
                        .scheme = .nvfp4,
                        .scales = gu_s_,
                        .global_scale = .{ .value = gu_gs_, .operation = .multiply },
                    },
                };
                const down_lin: nn.Linear = .{
                    .weight = dn_,
                    .tag = zml.Shape.toTag(.dout),
                    .quantization = .{
                        .scheme = .nvfp4,
                        .scales = dn_s_,
                        .global_scale = .{ .value = dn_gs_, .operation = .multiply },
                    },
                };
                return fusedExperts(x_, routing, gate_up_lin, down_lin, .{
                    .activation = .{ .capped_swiglu = .{ .gate_cap = gc, .up_cap = uc } },
                    .quantize_input = false,
                    .routing_weight_placement = .before_down,
                });
            }
        };
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, gu_s, gu_gs, dn, dn_s, dn_gs }, .{});
        defer exe.deinit();

        var prng: std.Random.DefaultPrng = .init(@intCast(t + 300));
        const r = prng.random();
        const hx = try allocator.alloc(bf16, @intCast(t * d));
        defer allocator.free(hx);
        const hgu = try allocator.alloc(u8, e * 2 * i * (d / 2));
        defer allocator.free(hgu);
        const hgus = try allocator.alloc(fp8, e * 2 * i * (d / 16));
        defer allocator.free(hgus);
        const hgugs = try allocator.alloc(f32, e);
        defer allocator.free(hgugs);
        const hdn = try allocator.alloc(u8, e * d * (i / 2));
        defer allocator.free(hdn);
        const hdns = try allocator.alloc(fp8, e * d * (i / 16));
        defer allocator.free(hdns);
        const hdngs = try allocator.alloc(f32, e);
        defer allocator.free(hdngs);
        for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgu) |*v| v.* = r.int(u8);
        for (hgus) |*v| v.* = .fromF32(0.125 + 0.25 * r.float(f32));
        for (hgugs) |*v| v.* = 0.08 + 0.04 * r.float(f32);
        for (hdn) |*v| v.* = r.int(u8);
        for (hdns) |*v| v.* = .fromF32(0.125 + 0.25 * r.float(f32));
        for (hdngs) |*v| v.* = 0.08 + 0.04 * r.float(f32);
        const hids = try allocator.alloc(i32, @intCast(t * k));
        defer allocator.free(hids);
        const hw = try allocator.alloc(f32, @intCast(t * k));
        defer allocator.free(hw);
        for (0..@intCast(t)) |tok| for (0..k) |j| {
            hids[tok * k + j] = @intCast((tok * 3 + j * 5) % e);
            hw[tok * k + j] = if (j == 0) 0.65 else 0.35;
        };

        var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
        defer bx.deinit();
        var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(hids));
        defer bids.deinit();
        var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(hw));
        defer bw.deinit();
        var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
        defer bgu.deinit();
        var bgus: zml.Buffer = try .fromBytes(io, platform, gu_s.shape(), std.mem.sliceAsBytes(hgus));
        defer bgus.deinit();
        var bgugs: zml.Buffer = try .fromBytes(io, platform, gu_gs.shape(), std.mem.sliceAsBytes(hgugs));
        defer bgugs.deinit();
        var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
        defer bdn.deinit();
        var bdns: zml.Buffer = try .fromBytes(io, platform, dn_s.shape(), std.mem.sliceAsBytes(hdns));
        defer bdns.deinit();
        var bdngs: zml.Buffer = try .fromBytes(io, platform, dn_gs.shape(), std.mem.sliceAsBytes(hdngs));
        defer bdngs.deinit();
        var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bgus, bgugs, bdn, bdns, bdngs });
        defer result.deinit();
        var host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const out = host.items(bf16);

        for (0..@intCast(t)) |tok| {
            var expected: [d]f32 = @splat(0);
            for (0..k) |j| {
                const ex: usize = @intCast(hids[tok * k + j]);
                var act: [i]f32 = undefined;
                for (0..i) |n| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..d) |m| {
                        const xv = hx[tok * d + m].toF32();
                        const g_byte = hgu[((ex * 2 + 0) * i + n) * (d / 2) + (m / 2)];
                        const u_byte = hgu[((ex * 2 + 1) * i + n) * (d / 2) + (m / 2)];
                        const g_nib: usize = if ((m & 1) == 0) g_byte & 0xf else (g_byte >> 4) & 0xf;
                        const u_nib: usize = if ((m & 1) == 0) u_byte & 0xf else (u_byte >> 4) & 0xf;
                        const gs = hgus[((ex * 2 + 0) * i + n) * (d / 16) + (m / 16)].toF32();
                        const us = hgus[((ex * 2 + 1) * i + n) * (d / 16) + (m / 16)].toF32();
                        g += xv * fp4_lut[g_nib] * gs;
                        u += xv * fp4_lut[u_nib] * us;
                    }
                    g = bf16.fromF32(g * hgugs[ex]).toF32();
                    u = bf16.fromF32(u * hgugs[ex]).toF32();
                    const g_cap = gc * std.math.tanh(g / gc);
                    const u_cap = uc * std.math.tanh(u / uc);
                    act[n] = bf16.fromF32(g_cap * (1.0 / (1.0 + @exp(-g))) * u_cap * hw[tok * k + j]).toF32();
                }
                for (0..d) |m| {
                    var y: f32 = 0;
                    for (0..i) |n| {
                        const d_byte = hdn[(ex * d + m) * (i / 2) + (n / 2)];
                        const d_nib: usize = if ((n & 1) == 0) d_byte & 0xf else (d_byte >> 4) & 0xf;
                        const ds = hdns[(ex * d + m) * (i / 16) + (n / 16)].toF32();
                        y += act[n] * fp4_lut[d_nib] * ds;
                    }
                    expected[m] += y * hdngs[ex];
                }
            }
            for (expected, out[tok * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 4e-2 + 4e-2 * @abs(want));
        }
    }
}

test "tcl fused experts mxfp8 capped_swiglu before_down runs on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const fp8 = zml.floats.Float8E4M3FN;

    for ([_]i64{ 1, 8, 68 }) |t| {
        const k = 2;
        const e = 8;
        const d = 128;
        const i = 64;
        const gc: f32 = 8.0;
        const uc: f32 = 8.0;
        const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
        const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
        const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
        const gu: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d }, .f8e4m3fn);
        const gu_s: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d / 32 }, .u8);
        const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i }, .f8e4m3fn);
        const dn_s: Tensor = .init(.{ .expert = e, .d = d, .dout = i / 32 }, .u8);
        const Mod = struct {
            pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, gu_s_: Tensor, dn_: Tensor, dn_s_: Tensor) Tensor {
                const routing: api.LocalRouting = .{
                    .ids = ids_,
                    .weights = w_,
                    .global_num_experts = @intCast(gu_.dim(.expert)),
                    .local_num_experts = @intCast(gu_.dim(.expert)),
                };
                const gate_up_lin: nn.Linear = .{
                    .weight = gu_,
                    .tag = zml.Shape.toTag(.d),
                    .quantization = .{ .scheme = .mxfp8, .scales = gu_s_ },
                };
                const down_lin: nn.Linear = .{
                    .weight = dn_,
                    .tag = zml.Shape.toTag(.dout),
                    .quantization = .{ .scheme = .mxfp8, .scales = dn_s_ },
                };
                return fusedExperts(x_, routing, gate_up_lin, down_lin, .{
                    .activation = .{ .capped_swiglu = .{ .gate_cap = gc, .up_cap = uc } },
                    .quantize_input = false,
                    .routing_weight_placement = .before_down,
                });
            }
        };
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, gu_s, dn, dn_s }, .{});
        defer exe.deinit();

        var prng: std.Random.DefaultPrng = .init(@intCast(t + 500));
        const r = prng.random();
        const hx = try allocator.alloc(bf16, @intCast(t * d));
        defer allocator.free(hx);
        const hgu = try allocator.alloc(fp8, e * 2 * i * d);
        defer allocator.free(hgu);
        const hgus = try allocator.alloc(u8, e * 2 * i * (d / 32));
        defer allocator.free(hgus);
        const hdn = try allocator.alloc(fp8, e * d * i);
        defer allocator.free(hdn);
        const hdns = try allocator.alloc(u8, e * d * (i / 32));
        defer allocator.free(hdns);
        for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgus) |*v| v.* = @intCast(123 + r.uintLessThan(u8, 4)); // 2^-4 .. 2^-1
        hgus[0] = 0; // Exercise exact E8M0=0x00 -> 2^-127 (0x0040 BF16 subnormal) LUT entry.
        for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hdns) |*v| v.* = @intCast(123 + r.uintLessThan(u8, 4));
        const hids = try allocator.alloc(i32, @intCast(t * k));
        defer allocator.free(hids);
        const hw = try allocator.alloc(f32, @intCast(t * k));
        defer allocator.free(hw);
        for (0..@intCast(t)) |tok| for (0..k) |j| {
            hids[tok * k + j] = @intCast((tok * 3 + j * 5) % e);
            hw[tok * k + j] = if (j == 0) 0.65 else 0.35;
        };

        var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
        defer bx.deinit();
        var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(hids));
        defer bids.deinit();
        var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(hw));
        defer bw.deinit();
        var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
        defer bgu.deinit();
        var bgus: zml.Buffer = try .fromBytes(io, platform, gu_s.shape(), std.mem.sliceAsBytes(hgus));
        defer bgus.deinit();
        var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
        defer bdn.deinit();
        var bdns: zml.Buffer = try .fromBytes(io, platform, dn_s.shape(), std.mem.sliceAsBytes(hdns));
        defer bdns.deinit();
        var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bgus, bdn, bdns });
        defer result.deinit();
        var host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const out = host.items(bf16);

        const e8m0ToF32 = struct {
            fn f(byte: u8) f32 {
                if (byte == 0) return @bitCast(@as(u32, 0x00400000));
                return @bitCast(@as(u32, byte) << 23);
            }
        }.f;

        for (0..@intCast(t)) |tok| {
            var expected: [d]f32 = @splat(0);
            for (0..k) |j| {
                const ex: usize = @intCast(hids[tok * k + j]);
                var act: [i]f32 = undefined;
                for (0..i) |n| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..d) |m| {
                        const xv = hx[tok * d + m].toF32();
                        const gs = e8m0ToF32(hgus[((ex * 2 + 0) * i + n) * (d / 32) + (m / 32)]);
                        const us = e8m0ToF32(hgus[((ex * 2 + 1) * i + n) * (d / 32) + (m / 32)]);
                        g += xv * hgu[((ex * 2 + 0) * i + n) * d + m].toF32() * gs;
                        u += xv * hgu[((ex * 2 + 1) * i + n) * d + m].toF32() * us;
                    }
                    const g_cap = gc * std.math.tanh(g / gc);
                    const u_cap = uc * std.math.tanh(u / uc);
                    act[n] = g_cap * (1.0 / (1.0 + @exp(-g))) * u_cap * hw[tok * k + j];
                }
                for (0..d) |m| {
                    var y: f32 = 0;
                    for (0..i) |n| {
                        const ds = e8m0ToF32(hdns[(ex * d + m) * (i / 32) + (n / 32)]);
                        y += act[n] * hdn[(ex * d + m) * i + n].toF32() * ds;
                    }
                    expected[m] += y;
                }
            }
            for (expected, out[tok * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 8e-2 + 8e-2 * @abs(want));
        }
    }
}

test "tcl fused experts 4d fp8_block128 with shared_fp8 runs on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const fp8 = zml.floats.Float8E4M3FN;

    // 1. 4D `.concat_4d` `fp8_block128` (bf16 scales, IG=2, DG=2) + fused `.shared_fp8` across
    // both `.per_route` (`t = 1`) and `.blockwise` (`t = 16`).
    for ([_]i64{ 1, 16 }) |t| {
        const k = 2;
        const e = 8;
        const d = 256;
        const i = 256;
        const is = 128;
        const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
        const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
        const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
        const gu: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d }, .f8e4m3fn);
        const gu_s: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i / 128, .d = d / 128 }, .bf16);
        const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i }, .f8e4m3fn);
        const dn_s: Tensor = .init(.{ .expert = e, .d = d / 128, .dout = i / 128 }, .bf16);
        const sgu: Tensor = .init(.{ .dout = 2 * is, .d = d }, .f8e4m3fn);
        const sgu_s: Tensor = .init(.{ .dout = 2 * is / 128, .d = d / 128 }, .bf16);
        const sdn: Tensor = .init(.{ .dout = d, .d = is }, .f8e4m3fn);
        const sdn_s: Tensor = .init(.{ .dout = d / 128, .d = is / 128 }, .bf16);
        const sgw: Tensor = .init(.{ .dout = 1, .d = d }, .bf16);

        const Mod = struct {
            pub fn forward(
                x_: Tensor,
                ids_: Tensor,
                w_: Tensor,
                gu_: Tensor,
                gu_s_: Tensor,
                dn_: Tensor,
                dn_s_: Tensor,
                sgu_: Tensor,
                sgu_s_: Tensor,
                sdn_: Tensor,
                sdn_s_: Tensor,
                sgw_: Tensor,
            ) Tensor {
                const routing: api.LocalRouting = .{
                    .ids = ids_,
                    .weights = w_,
                    .global_num_experts = @intCast(gu_.dim(.expert)),
                    .local_num_experts = @intCast(gu_.dim(.expert)),
                };
                const gate_up_lin: nn.Linear = .{
                    .weight = gu_,
                    .tag = zml.Shape.toTag(.d),
                    .quantization = .{ .scheme = .fp8_block128, .scales = gu_s_ },
                };
                const down_lin: nn.Linear = .{
                    .weight = dn_,
                    .tag = zml.Shape.toTag(.dout),
                    .quantization = .{ .scheme = .fp8_block128, .scales = dn_s_ },
                };
                const shared: SharedExpert = .{
                    .gate_up = .{
                        .weight = sgu_,
                        .tag = zml.Shape.toTag(.d),
                        .quantization = .{ .scheme = .fp8_block128, .scales = sgu_s_ },
                    },
                    .down = .{
                        .weight = sdn_,
                        .tag = zml.Shape.toTag(.d),
                        .quantization = .{ .scheme = .fp8_block128, .scales = sdn_s_ },
                    },
                    .gate = .init(sgw_, null, .d),
                };
                return fusedExpertsWithShared(x_, routing, gate_up_lin, null, down_lin, shared, .{
                    .activation = .{ .swiglu = .{} },
                    .quantize_input = false,
                    .routing_weight_placement = .after_down,
                });
            }
        };
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, gu_s, dn, dn_s, sgu, sgu_s, sdn, sdn_s, sgw }, .{});
        defer exe.deinit();

        var prng: std.Random.DefaultPrng = .init(@intCast(777 + t));
        const r = prng.random();
        const hx = try allocator.alloc(bf16, @intCast(t * d));
        defer allocator.free(hx);
        const hgu = try allocator.alloc(fp8, e * 2 * i * d);
        defer allocator.free(hgu);
        const hgus = try allocator.alloc(bf16, e * 2 * (i / 128) * (d / 128));
        defer allocator.free(hgus);
        const hdn = try allocator.alloc(fp8, e * d * i);
        defer allocator.free(hdn);
        const hdns = try allocator.alloc(bf16, e * (d / 128) * (i / 128));
        defer allocator.free(hdns);
        const hsgu = try allocator.alloc(fp8, 2 * is * d);
        defer allocator.free(hsgu);
        const hsgus = try allocator.alloc(bf16, (2 * is / 128) * (d / 128));
        defer allocator.free(hsgus);
        const hsdn = try allocator.alloc(fp8, d * is);
        defer allocator.free(hsdn);
        const hsdns = try allocator.alloc(bf16, (d / 128) * (is / 128));
        defer allocator.free(hsdns);
        const hsgw = try allocator.alloc(bf16, d);
        defer allocator.free(hsgw);
        for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgus) |*v| v.* = .fromF32(0.0625 + 0.0625 * r.float(f32));
        for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hdns) |*v| v.* = .fromF32(0.0625 + 0.0625 * r.float(f32));
        for (hsgu) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hsgus) |*v| v.* = .fromF32(0.0625 + 0.0625 * r.float(f32));
        for (hsdn) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hsdns) |*v| v.* = .fromF32(0.0625 + 0.0625 * r.float(f32));
        for (hsgw) |*v| v.* = .fromF32(r.floatNorm(f32) / 16);
        const hids = try allocator.alloc(i32, @intCast(t * k));
        defer allocator.free(hids);
        const hw = try allocator.alloc(f32, @intCast(t * k));
        defer allocator.free(hw);
        for (0..@intCast(t)) |tok| for (0..k) |j| {
            hids[tok * k + j] = @intCast((tok * 3 + j * 5 + 2) % e);
            hw[tok * k + j] = if (j == 0) 0.65 else 0.35;
        };

        var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
        defer bx.deinit();
        var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(hids));
        defer bids.deinit();
        var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(hw));
        defer bw.deinit();
        var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
        defer bgu.deinit();
        var bgus: zml.Buffer = try .fromBytes(io, platform, gu_s.shape(), std.mem.sliceAsBytes(hgus));
        defer bgus.deinit();
        var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
        defer bdn.deinit();
        var bdns: zml.Buffer = try .fromBytes(io, platform, dn_s.shape(), std.mem.sliceAsBytes(hdns));
        defer bdns.deinit();
        var bsgu: zml.Buffer = try .fromBytes(io, platform, sgu.shape(), std.mem.sliceAsBytes(hsgu));
        defer bsgu.deinit();
        var bsgus: zml.Buffer = try .fromBytes(io, platform, sgu_s.shape(), std.mem.sliceAsBytes(hsgus));
        defer bsgus.deinit();
        var bsdn: zml.Buffer = try .fromBytes(io, platform, sdn.shape(), std.mem.sliceAsBytes(hsdn));
        defer bsdn.deinit();
        var bsdns: zml.Buffer = try .fromBytes(io, platform, sdn_s.shape(), std.mem.sliceAsBytes(hsdns));
        defer bsdns.deinit();
        var bsgw: zml.Buffer = try .fromBytes(io, platform, sgw.shape(), std.mem.sliceAsBytes(hsgw));
        defer bsgw.deinit();

        var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bgus, bdn, bdns, bsgu, bsgus, bsdn, bsdns, bsgw });
        defer result.deinit();
        var host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const out = host.items(bf16);

        for (0..@intCast(t)) |tok| {
            var expected: [d]f32 = @splat(0);
            for (0..k) |j| {
                const ex: usize = @intCast(hids[tok * k + j]);
                var act: [i]f32 = undefined;
                for (0..i) |n| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..d) |m| {
                        const xv = hx[tok * d + m].toF32();
                        const gs = hgus[((ex * 2 + 0) * (i / 128) + n / 128) * (d / 128) + m / 128].toF32();
                        const us = hgus[((ex * 2 + 1) * (i / 128) + n / 128) * (d / 128) + m / 128].toF32();
                        g += xv * hgu[((ex * 2 + 0) * i + n) * d + m].toF32() * gs;
                        u += xv * hgu[((ex * 2 + 1) * i + n) * d + m].toF32() * us;
                    }
                    act[n] = (g / (1 + @exp(-g))) * u;
                }
                for (0..d) |m| {
                    var y: f32 = 0;
                    for (0..i) |n| {
                        const ds = hdns[(ex * (d / 128) + m / 128) * (i / 128) + n / 128].toF32();
                        y += act[n] * hdn[(ex * d + m) * i + n].toF32() * ds;
                    }
                    expected[m] += hw[tok * k + j] * y;
                }
            }
            var sg_dot: f32 = 0;
            for (0..d) |m| sg_dot += hx[tok * d + m].toF32() * hsgw[m].toF32();
            const sg = 1.0 / (1.0 + @exp(-sg_dot));
            var sact: [is]f32 = undefined;
            for (0..is) |n| {
                var g: f32 = 0;
                var u: f32 = 0;
                for (0..d) |m| {
                    const xv = hx[tok * d + m].toF32();
                    const gs = hsgus[(n / 128) * (d / 128) + m / 128].toF32();
                    const us = hsgus[((is + n) / 128) * (d / 128) + m / 128].toF32();
                    g += xv * hsgu[n * d + m].toF32() * gs;
                    u += xv * hsgu[(is + n) * d + m].toF32() * us;
                }
                sact[n] = (g / (1 + @exp(-g))) * u;
            }
            for (0..d) |m| {
                var sy: f32 = 0;
                for (0..is) |n| {
                    const ds = hsdns[(m / 128) * (is / 128) + n / 128].toF32();
                    sy += sact[n] * hsdn[m * is + n].toF32() * ds;
                }
                expected[m] += sg * sy;
            }
            for (expected, out[tok * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 8e-2 + 8e-2 * @abs(want));
        }
    }

    // 2. 4D `.concat_4d` `fp8_block128` across `.per_route` (`t = 1`) and `.blockwise` (`t = 8, 68`).
    for ([_]i64{ 1, 8, 68 }) |t| {
        const k = 2;
        const e = 8;
        const d = 256;
        const i = 128;
        const x: Tensor = .init(.{ .t = t, .d = d }, .bf16);
        const ids: Tensor = .init(.{ .t = t, .topk = k }, .i32);
        const w: Tensor = .init(.{ .t = t, .topk = k }, .f32);
        const gu: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i, .d = d }, .f8e4m3fn);
        const gu_s: Tensor = .init(.{ .expert = e, .proj = 2, .dout = i / 128, .d = d / 128 }, .bf16);
        const dn: Tensor = .init(.{ .expert = e, .d = d, .dout = i }, .f8e4m3fn);
        const dn_s: Tensor = .init(.{ .expert = e, .d = d / 128, .dout = i / 128 }, .bf16);
        const Mod = struct {
            pub fn forward(x_: Tensor, ids_: Tensor, w_: Tensor, gu_: Tensor, gu_s_: Tensor, dn_: Tensor, dn_s_: Tensor) Tensor {
                const routing: api.LocalRouting = .{
                    .ids = ids_,
                    .weights = w_,
                    .global_num_experts = @intCast(gu_.dim(.expert)),
                    .local_num_experts = @intCast(gu_.dim(.expert)),
                };
                const gate_up_lin: nn.Linear = .{
                    .weight = gu_,
                    .tag = zml.Shape.toTag(.d),
                    .quantization = .{ .scheme = .fp8_block128, .scales = gu_s_ },
                };
                const down_lin: nn.Linear = .{
                    .weight = dn_,
                    .tag = zml.Shape.toTag(.dout),
                    .quantization = .{ .scheme = .fp8_block128, .scales = dn_s_ },
                };
                return fusedExperts(x_, routing, gate_up_lin, down_lin, .{
                    .activation = .{ .swiglu = .{} },
                    .quantize_input = false,
                    .routing_weight_placement = .after_down,
                });
            }
        };
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ x, ids, w, gu, gu_s, dn, dn_s }, .{});
        defer exe.deinit();

        var prng: std.Random.DefaultPrng = .init(@intCast(t + 800));
        const r = prng.random();
        const hx = try allocator.alloc(bf16, @intCast(t * d));
        defer allocator.free(hx);
        const hgu = try allocator.alloc(fp8, e * 2 * i * d);
        defer allocator.free(hgu);
        const hgus = try allocator.alloc(bf16, e * 2 * (i / 128) * (d / 128));
        defer allocator.free(hgus);
        const hdn = try allocator.alloc(fp8, e * d * i);
        defer allocator.free(hdn);
        const hdns = try allocator.alloc(bf16, e * (d / 128) * (i / 128));
        defer allocator.free(hdns);
        for (hx) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgu) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hgus) |*v| v.* = .fromF32(0.0625 + 0.0625 * r.float(f32));
        for (hdn) |*v| v.* = .fromF32(r.floatNorm(f32) * 0.5);
        for (hdns) |*v| v.* = .fromF32(0.0625 + 0.0625 * r.float(f32));
        const hids = try allocator.alloc(i32, @intCast(t * k));
        defer allocator.free(hids);
        const hw = try allocator.alloc(f32, @intCast(t * k));
        defer allocator.free(hw);
        for (0..@intCast(t)) |tok| for (0..k) |j| {
            hids[tok * k + j] = @intCast((tok * 3 + j * 5) % e);
            hw[tok * k + j] = if (j == 0) 0.7 else 0.3;
        };

        var bx: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(hx));
        defer bx.deinit();
        var bids: zml.Buffer = try .fromBytes(io, platform, ids.shape(), std.mem.sliceAsBytes(hids));
        defer bids.deinit();
        var bw: zml.Buffer = try .fromBytes(io, platform, w.shape(), std.mem.sliceAsBytes(hw));
        defer bw.deinit();
        var bgu: zml.Buffer = try .fromBytes(io, platform, gu.shape(), std.mem.sliceAsBytes(hgu));
        defer bgu.deinit();
        var bgus: zml.Buffer = try .fromBytes(io, platform, gu_s.shape(), std.mem.sliceAsBytes(hgus));
        defer bgus.deinit();
        var bdn: zml.Buffer = try .fromBytes(io, platform, dn.shape(), std.mem.sliceAsBytes(hdn));
        defer bdn.deinit();
        var bdns: zml.Buffer = try .fromBytes(io, platform, dn_s.shape(), std.mem.sliceAsBytes(hdns));
        defer bdns.deinit();

        var result = try exe.eval(allocator, io, .{ bx, bids, bw, bgu, bgus, bdn, bdns });
        defer result.deinit();
        var host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const out = host.items(bf16);

        for (0..@intCast(t)) |tok| {
            var expected: [d]f32 = @splat(0);
            for (0..k) |j| {
                const ex: usize = @intCast(hids[tok * k + j]);
                var act: [i]f32 = undefined;
                for (0..i) |n| {
                    var g: f32 = 0;
                    var u: f32 = 0;
                    for (0..d) |m| {
                        const xv = hx[tok * d + m].toF32();
                        const gs = hgus[((ex * 2 + 0) * (i / 128) + n / 128) * (d / 128) + m / 128].toF32();
                        const us = hgus[((ex * 2 + 1) * (i / 128) + n / 128) * (d / 128) + m / 128].toF32();
                        g += xv * hgu[((ex * 2 + 0) * i + n) * d + m].toF32() * gs;
                        u += xv * hgu[((ex * 2 + 1) * i + n) * d + m].toF32() * us;
                    }
                    act[n] = (g / (1 + @exp(-g))) * u;
                }
                for (0..d) |m| {
                    var y: f32 = 0;
                    for (0..i) |n| {
                        const ds = hdns[(ex * (d / 128) + m / 128) * (i / 128) + n / 128].toF32();
                        y += act[n] * hdn[(ex * d + m) * i + n].toF32() * ds;
                    }
                    expected[m] += hw[tok * k + j] * y;
                }
            }
            for (expected, out[tok * d ..][0..d]) |want, got| try std.testing.expectApproxEqAbs(want, got.toF32(), 8e-2 + 8e-2 * @abs(want));
        }
    }
}

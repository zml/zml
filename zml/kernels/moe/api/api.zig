const std = @import("std");

const Nvfp4QuantizationStrategy = @import("zml/quantization").Nvfp4QuantizationStrategy;
const Quantization = @import("zml/quantization").Quantization;
const stdx = @import("stdx");
const Tensor = @import("zml/core").Tensor;

const log = std.log.scoped(.@"zml/moe");

/// Tensors with an `.expert` axis hold one row per global expert and are sharded like the projections; other tensors are replicated.
pub const Options = struct {
    activation: Activation,
    /// Quantize activations for Triton FP8 GEMMs, using a scalar checkpoint input
    /// scale for per-tensor FP8 when provided. Also emulate quantized NVFP4 and MXFP8
    /// activations on Metal. Triton and Fly NVFP4 experts always quantize their activations.
    quantize_input: bool,
    /// Where routing weights are applied; Mosaic and TCL require after_down.
    routing_weight_placement: RoutingWeightPlacement,
    /// Norms computed inside the MoE; none by default.
    normalize: Normalize = .{},
    /// How quantized NVFP4 activations pick the E4M3 scale of each block.
    nvfp4_input_scale: Nvfp4QuantizationStrategy = .largest_maps_to_six,
};

/// Where the MoE normalizes. Sites are independent; null skips a site.
pub const Normalize = struct {
    /// Normalizes over `.d` the down projection of each route (one top-k slot of one token),
    /// before its routing weight. Requires `routing_weight_placement == .after_down`:
    /// a norm cancels a weight applied before it.
    per_route_after_down: ?Norm = null,
};

pub const Norm = union(enum) {
    rms: Rms,

    /// y = x * rsqrt(mean(x², .d) + eps) * scale
    /// `x` is rounded to the dtype of the MoE input, the norm is computed in FP32,
    /// and `y` is rounded to the dtype of the MoE input.
    pub const Rms = struct {
        eps: f32,
        /// Null: no scale. {.d}: one scale for all experts, replicated.
        /// {.expert, .d}: one scale per expert, sharded like the projections.
        scale: ?Tensor = null,
    };
};

/// Ends a MoE with `normalize.per_route_after_down`: normalizes the down projection
/// `x` {.t, .topk, .d} of every route with `norm`, weights it, drops routes without a
/// local expert, whose rows may hold any value, and sums over `.topk`.
/// `x` is in the dtype of the MoE input, and so is the result {.t, .d}.
pub fn sumNormalizedRoutes(x: Tensor, routing: LocalRouting, norm: Norm) Tensor {
    const local_ids = routing.localIds();
    const xf = x.convert(.f32);
    const normalized = switch (norm) {
        .rms => |rms| b: {
            var y = xf.mul(xf.mul(xf).mean(.d).addConstant(rms.eps).rsqrt().broad(xf.shape()));
            if (rms.scale) |scale| y = y.mul(if (scale.shape().hasTag(.expert) != null)
                // Dropped routes read expert zero.
                scale.convert(.f32).gather(.{ .expert = local_ids.maximum(.scalar(0, .i32)) }, .{})
            else
                scale.convert(.f32).broad(y.shape()));
            break :b y.convert(x.dtype());
        },
    };
    // Select dropped routes out: scaling them by zero would keep NaNs.
    return normalized.convert(.f32).mul(routing.weights.convert(.f32).broad(xf.shape()))
        .mask(local_ids.cmp(.GE, .scalar(0, .i32)), 0)
        .sum(.topk).squeeze(.topk).convert(x.dtype());
}

pub const ActivationKind = enum {
    /// Gelu activation function
    gelu,
    /// ReLU activation function
    relu,
    /// Squared ReLU activation function
    relu2,
    /// SiLU activation function
    silu,
    /// SwiGLU activation function (including clamped/clipped/scaled/biased variants)
    swiglu,
    /// SwiGLU activation function with step function
    swiglu_step,
    /// GeGlu activation function
    geglu,
    /// GeGlu activation function with tanh
    geglu_tanh,
    /// SwiGLU with soft-capped factors: softcap(gate) * sigmoid(gate) * softcap(up)
    capped_swiglu,
};

pub const Activation = union(ActivationKind) {
    gelu: void,
    relu: void,
    relu2: struct {
        /// Optional tanh soft-cap applied before ReLU: `relu(cap * tanh(x / cap))²`.
        clamp: ?f32 = null,
    },
    silu: void,
    swiglu: struct {
        limit: ?f32 = null,
        scale: ?f32 = null,
        bias: ?f32 = null,
    },
    swiglu_step: struct {
        limit: ?f32 = null,
    },
    geglu: void,
    geglu_tanh: void,
    capped_swiglu: struct {
        /// The gate factor is cap * tanh(gate / cap); the sigmoid reads the uncapped gate.
        gate_cap: f32,
        /// The up factor is cap * tanh(up / cap).
        up_cap: f32,
    },

    /// Ratio of the projection width to the activated width
    pub fn widthDivisor(self: Activation) i64 {
        return switch (self) {
            .gelu, .relu, .relu2, .silu => 1,
            .swiglu, .swiglu_step, .geglu, .geglu_tanh, .capped_swiglu => 2,
        };
    }

    pub fn applyActivation(self: Activation, input: Tensor, layout: ProjectionLayout) Tensor {
        const x = input.convert(.f32);
        return switch (self) {
            .gelu => x.gelu(),
            .relu => x.relu(),
            .relu2 => |parameters| b: {
                const clamped = if (parameters.clamp) |cap| x.softcap(cap) else x;
                const relu = clamped.relu();
                break :b relu.mul(relu);
            },
            .silu => x.silu(),
            .swiglu, .swiglu_step, .geglu, .geglu_tanh, .capped_swiglu => b: {
                const mid = @divFloor(x.dim(.out), 2);
                var gate, var up = switch (layout) {
                    .concatenated => .{ x.slice(.out, .{ .end = mid }), x.slice(.out, .{ .start = mid }) },
                    .row_interleaved_1 => .{ x.slice(.out, .{ .start = 0, .step = 2 }), x.slice(.out, .{ .start = 1, .step = 2 }) },
                    .row_interleaved_8 => blk: {
                        const grouped = x.splitAxis(.out, .{ .group = @divExact(mid, 8), .pair = 2, .row = 8 });
                        break :blk .{
                            grouped.slice(.pair, .{ .end = 1 }).merge(.{ .out = .{ .group, .pair, .row } }),
                            grouped.slice(.pair, .{ .start = 1 }).merge(.{ .out = .{ .group, .pair, .row } }),
                        };
                    },
                };

                break :b switch (self) {
                    .swiglu => |parameters| {
                        stdx.debug.assert(parameters.scale == null, "triton and fly moe backend don't support swiglu scale", .{});

                        const limit: ?Tensor = if (parameters.limit) |limit| .scalar(limit, x.dtype()) else null;

                        // Apply limit on gate and clamp up
                        gate = if (limit) |l| gate.minimum(l) else gate;
                        up = if (limit) |l| up.clamp(l.negate(), l) else up;

                        // Apply bias
                        up = if (parameters.bias) |bias| up.addConstant(bias) else up;

                        break :b gate.silu().mul(up);
                    },
                    .swiglu_step => |parameters| {
                        gate = gate.silu();

                        const limit: ?Tensor = if (parameters.limit) |limit| .scalar(limit, x.dtype()) else null;
                        gate = if (limit) |l| gate.minimum(l) else gate;
                        up = if (limit) |l| up.clamp(l.negate(), l) else up;
                        break :b gate.mul(up);
                    },
                    .capped_swiglu => |caps| gate.softcap(caps.gate_cap).mul(gate.sigmoid()).mul(up.softcap(caps.up_cap)),
                    .geglu_tanh => gate.gelu().mul(up),
                    .geglu => {
                        log.warn("The geglu activation function was requested but we only support the tanh approximation", .{});
                        break :b gate.gelu().mul(up);
                    },
                    else => unreachable, // already treated by the top-level switch
                };
            },
        };
    }
};

pub const RoutingWeightPlacement = enum { before_down, after_down };

/// The factor that dequantizes the GEMM output of each NVFP4 route in `ids` {.token, .topk}:
/// the scale of its input row, if rows have one, times the global scale of its expert.
/// Gate/up input rows are tokens and down input rows are routes; both expand to routes.
pub fn nvfp4OutputScale(row_scale: ?Tensor, quantization: Quantization, ids: Tensor) ?Tensor {
    const shape = ids.shape().withDtype(.f32);
    const rows: ?Tensor = if (row_scale) |scale| scale.reshape(.{ .token = ids.dim(.token), .topk = .auto }).broad(shape) else null;
    const global = (quantization.global_scale orelse return rows).asMultiplier();
    // Routes without a local expert produce no output; any expert works for them.
    const experts = if (global.rank() == 0) global.broad(shape) else global.withTags(.{.expert}).gather(.{ .expert = ids.maximum(.scalar(0, .i32)) }, .{});
    return if (rows) |r| r.mul(experts) else experts;
}

pub const ProjectionLayout = enum {
    concatenated, // G0 G1 … Gn U0 U1 … Un
    row_interleaved_1, // G0 U0 G1 U1 …
    row_interleaved_8, // G0…G7 U0…U7 G8…G15 U8…U15 …
};

/// How a backend expects the expert weights to be stored
/// The experts are loaded in this layout and forwardMoe reads it
pub const ExpertsLayout = struct {
    /// Gate/up ordering before applying the backend-specific packing.
    gate_up: ProjectionLayout,
    /// Backend specific transformation of the weights and scales.
    packing: Packing,

    pub const Packing = enum {
        /// Experts stacked as stored in the checkpoint.
        plain,
        /// Block scales swizzled to the 128x4 tensor-core layout (rows tiled by 4x32, columns by 4).
        swizzled_scales,
        /// MXFP4 gate/up rows interleaved by 8. E8M0 scales use 512-byte
        /// 128x4 atoms in MN-major order `[expert, k/128, rows/128, 512]`,
        /// represented as `[expert, k/128, rows]` i32 words of four scales.
        mxfp4_interleaved8,
    };
};

/// Routing for a local token batch and a contiguous range of experts.
/// IDs retain the model's global expert numbering, while the projection weights
/// contain only the local experts. Kernels compute those experts contributions and
/// `forwardMoe` sums them along the expert axis.
pub const LocalRouting = struct {
    /// Global expert IDs for local tokens, with shape {.t, .topk}
    ids: Tensor,
    weights: Tensor,
    global_num_experts: u32,
    local_num_experts: u32,
    /// Scalar i32 containing the first local expert's global ID.
    /// Null when all experts are local and global IDs already index the weights.
    expert_start: ?Tensor = null,

    /// Maps routing IDs to local weight indices, using -1 for nonlocal experts.
    /// For a shard owning experts 4–7, routing IDs [1, 6] become [-1, 2].
    pub fn localIds(self: LocalRouting) Tensor {
        const start = self.expert_start orelse return self.ids;
        const local = self.ids.cmp(.GE, start).logical(.AND, self.ids.cmp(.LT, start.addConstant(self.local_num_experts)));
        return local.select(self.ids.sub(start), .scalar(-1, .i32));
    }

    /// Returns a lookup table from every global expert ID to its local weight
    /// index or -1 if nonlocal. Returns null when every expert is local.
    pub fn expertMap(self: LocalRouting) ?Tensor {
        const start = self.expert_start orelse return null;
        const ids = Tensor.arange(.{ .end = self.global_num_experts }, .i32).withTags(.{.expert});
        const local = ids.cmp(.GE, start).logical(.AND, ids.cmp(.LT, start.addConstant(self.local_num_experts)));
        return local.select(ids.sub(start), .scalar(-1, .i32));
    }
};

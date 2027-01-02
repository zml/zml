const std = @import("std");

const platforms = @import("platforms");
const stdx = @import("stdx");

const nn = @import("zml/nn");
const Quantization = @import("zml/quantization").Quantization;
const meta = @import("zml/meta");

const zml = @import("zml/core");
pub const Activation = @import("zml/kernels/moe/api").Activation;
pub const ActivationKind = @import("zml/kernels/moe/api").ActivationKind;
pub const cute = @import("zml/kernels/moe/cute");
pub const ExpertsLayout = @import("zml/kernels/moe/api").ExpertsLayout;
pub const fly = @import("zml/kernels/moe/fly");
pub const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
pub const metal = @import("zml/kernels/moe/metal");
pub const mosaic_tpu = @import("zml/kernels/moe/mosaic_tpu");
pub const Options = @import("zml/kernels/moe/api").Options;
pub const ProjectionLayout = @import("zml/kernels/moe/api").ProjectionLayout;
pub const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
pub const stablehlo = @import("zml/kernels/moe/stablehlo");
pub const tcl = @import("zml/kernels/moe/tcl");
pub const triton = @import("zml/kernels/moe/triton");

const log = std.log.scoped(.@"zml/moe");

test {
    std.testing.refAllDecls(@This());
}

pub const Backend = enum {
    stablehlo,
    cute,
    triton,
    fly,
    mosaic_tpu,
    metal,
    tcl,

    pub fn auto(platform: *const zml.Platform, scheme: ?Quantization.Scheme, dtype: zml.DataType) !Backend {
        return switch (platform.target) {
            .cuda => b: {
                const s = scheme orelse break :b .triton;
                break :b switch (s) {
                    .mxfp4 => if (cute.isMxfp4Supported(platform))
                        .cute
                    else
                        .triton,
                    .nvfp4 => if (cute.isNvfp4Supported(platform))
                        .cute
                    else if (triton.isNvfp4Supported(platform))
                        .triton
                    else
                        error.UnsupportedQuantization,
                    .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => .triton,
                };
            },
            .rocm => b: {
                const s = scheme orelse break :b .triton;
                break :b switch (s) {
                    .mxfp4, .mxfp8 => if (zml.platform.rocm.computeCapability(platform) == .gfx942) .fly else .triton,
                    .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => .triton,
                    .nvfp4 => if (zml.platform.rocm.computeCapability(platform) == .gfx942) .fly else .triton,
                };
            },
            .oneapi => b: {
                const s = scheme orelse break :b .triton;
                break :b switch (s) {
                    .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32, .mxfp4, .nvfp4, .mxfp8 => .triton,
                };
            },
            .tpu => if (scheme == null) .mosaic_tpu else error.UnsupportedQuantization,
            .furiosa => b: {
                const s = scheme orelse break :b .tcl;
                break :b switch (s) {
                    .fp8_block128, .fp8_block32, .mxfp8 => if (dtype == .f8e4m3fn) .tcl else error.UnsupportedQuantization,
                    .nvfp4 => if (dtype == .u8 or dtype == .f4e2m1) .tcl else error.UnsupportedQuantization,
                    .mxfp4, .fp8_per_channel, .fp8_per_tensor => error.UnsupportedQuantization,
                };
            },
            .metal => b: {
                const s = scheme orelse break :b .metal;
                break :b switch (s) {
                    .nvfp4, .mxfp4, .mxfp8, .fp8_block128, .fp8_per_tensor => .metal,
                    .fp8_per_channel, .fp8_block32 => error.UnsupportedQuantization,
                };
            },
            else => error.UnimplementedMoEBackend,
        };
    }

    pub fn isAvailable(backend: Backend, platform: *const zml.Platform) bool {
        return switch (backend) {
            .stablehlo => true,
            .cute => cute.isAvailable(platform),
            .fly => switch (platform.target) {
                .rocm => zml.platform.rocm.computeCapability(platform) == .gfx942,
                else => false,
            },
            .triton => switch (platform.target) {
                .cuda, .rocm, .oneapi => true,
                else => false,
            },
            .mosaic_tpu => platform.target == .tpu,
            .metal => platform.target == .metal,
            .tcl => platform.target == .furiosa,
        };
    }

    pub fn supportsQuantizedInput(backend: Backend) bool {
        return backend != .tcl;
    }

    /// The layout contract the expert weights must have for a given backend with scheme
    pub fn expertsLayout(backend: Backend, scheme: ?Quantization.Scheme) !ExpertsLayout {
        return switch (backend) {
            .stablehlo => .{ .gate_up = .concatenated, .packing = .plain },
            .cute => if (scheme) |s| switch (s) {
                .mxfp4 => .{ .gate_up = .row_interleaved_8, .packing = .mxfp4_interleaved8 },
                .nvfp4 => .{ .gate_up = .row_interleaved_1, .packing = .swizzled_scales },
                else => error.UnsupportedQuantization,
            } else error.UnsupportedQuantization,
            .mosaic_tpu, .metal, .tcl => .{ .gate_up = .concatenated, .packing = .plain },
            .triton, .fly => if (scheme == .mxfp4) .{ .gate_up = .row_interleaved_1, .packing = .plain } else .{ .gate_up = .concatenated, .packing = .plain },
        };
    }
};

/// Check the shared token-wise contract for activations and routing tensors.
pub fn validateRoutingInputs(input: zml.Tensor, ids: zml.Tensor, weights: zml.Tensor) void {
    stdx.debug.assert(input.rank() == 2 and ids.rank() == 2 and weights.rank() == 2, "MoE expects input {{.t, .d}} and routing {{.t, .topk}}, got {f}, {f}, {f}", .{ input.shape(), ids.shape(), weights.shape() });
    stdx.debug.assert(input.dim(.t) == ids.dim(.t) and input.dim(.t) == weights.dim(.t), "MoE input and routing token counts must match", .{});
    stdx.debug.assert(ids.dim(.topk) == weights.dim(.topk), "MoE routing ids and weights must have matching top-k dimensions", .{});
    stdx.debug.assert(input.shape().hasTag(.t) == 0 and input.shape().hasTag(.d) == 1 and
        ids.shape().hasTag(.t) == 0 and ids.shape().hasTag(.topk) == 1 and
        weights.shape().hasTag(.t) == 0 and weights.shape().hasTag(.topk) == 1, "MoE expects ordered tags {{.t, .d}} for input and {{.t, .topk}} for routing", .{});
}

pub const Partitioning = struct {
    const Logical = zml.Sharding.Partitioning.Logical;

    in_specs: struct {
        input: Logical,
        ids: Logical,
        weights: Logical,
        gate_up: Logical,
        down: Logical,
    },
    out_specs: Logical,

    /// Shards the `.expert` dimension of both projections over `mesh_axis`.
    /// Other dimensions, input tokens, routing IDs/weights and output are replicated.
    pub fn expert(comptime mesh_axis: @EnumLiteral()) Partitioning {
        const experts: Logical = .parse(.{ .expert = mesh_axis });
        return .{
            .in_specs = .{
                .input = .replicated,
                .ids = .replicated,
                .weights = .replicated,
                .gate_up = experts,
                .down = experts,
            },
            .out_specs = .replicated,
        };
    }

    /// Shards the expert intermediate dimension (`.dout`) of both projections over `mesh_axis`
    /// (Expert-TP: every chip holds all experts with `I / C` intermediate width).
    pub fn tensor(comptime mesh_axis: @EnumLiteral()) Partitioning {
        const inter: Logical = .parse(.{ .dout = mesh_axis });
        return .{
            .in_specs = .{
                .input = .replicated,
                .ids = .replicated,
                .weights = .replicated,
                .gate_up = inter,
                .down = inter,
            },
            .out_specs = .replicated,
        };
    }
};

/// Dense shared expert (contiguous `[gate; up]` along `.dout` per local shard,
/// contracting `down` along `.dout`, and optional replicated scalar sigmoid `gate`).
pub const SharedExpert = tcl.SharedExpert;

/// Parallel dense MLP down projection (`act @ down^T`) evaluated alongside routed experts
/// to share a single kernel / `AllReduce`, producing stacked `{.branch = 2, .t, .d}`
/// (`[mlp_partial, moe_partial]`).
pub const ParallelDown = struct {
    act: zml.Tensor,
    down: nn.Linear,
};

fn mergeSplitGateUp(gate: nn.Linear, up: nn.Linear) nn.Linear {
    stdx.debug.assert(gate.weight.shape().hasTag(.dout) != null and up.weight.shape().hasTag(.dout) != null, "MoE split gate/up weights must carry .dout", .{});
    const weight = zml.Tensor.concatenate(&.{ gate.weight, up.weight }, .dout);
    const bias: ?zml.Tensor = if (gate.bias != null or up.bias != null)
        zml.Tensor.concatenate(&.{ gate.bias.?, up.bias.? }, .dout)
    else
        null;
    const quantization: ?Quantization = if (gate.quantization) |gq| blk: {
        const uq = up.quantization orelse stdx.debug.panic("MoE split gate/up must agree on quantization", .{});
        stdx.debug.assert(gq.scheme == uq.scheme, "MoE split gate/up must share quantization scheme", .{});
        stdx.debug.assert(gq.global_scale == null and uq.global_scale == null, "MoE split gate/up concatenation does not support separate global scales", .{});
        const scales = if (gq.scales.shape().hasTag(.dout) != null)
            zml.Tensor.concatenate(&.{ gq.scales, uq.scales }, .dout)
        else
            gq.scales;
        break :blk .{
            .scheme = gq.scheme,
            .scales = scales,
            .global_scale = null,
            .input_scale = gq.input_scale,
            .swizzled_scales = gq.swizzled_scales,
        };
    } else null;
    return .{
        .weight = weight,
        .bias = bias,
        .quantization = quantization,
        .tag = gate.tag,
    };
}

fn applySharedActivation(activation: Activation, gate: zml.Tensor, up: zml.Tensor) zml.Tensor {
    return switch (activation) {
        .swiglu => |p| blk: {
            var g = gate;
            var u = up;
            if (p.limit) |limit| {
                const l = zml.Tensor.scalar(limit, g.dtype());
                g = g.minimum(l);
                u = u.clamp(l.negate(), l);
            }
            if (p.bias) |bias| u = u.addConstant(bias);
            break :blk g.silu().mul(u);
        },
        .swiglu_step => |p| blk: {
            var g = gate.silu();
            var u = up;
            if (p.limit) |limit| {
                const l = zml.Tensor.scalar(limit, g.dtype());
                g = g.minimum(l);
                u = u.clamp(l.negate(), l);
            }
            break :blk g.mul(u);
        },
        .geglu, .geglu_tanh, .gelu => gate.gelu().mul(up),
        .capped_swiglu => |caps| gate.softcap(caps.gate_cap).mul(gate.sigmoid()).mul(up.softcap(caps.up_cap)),
        .silu => gate.silu().mul(up),
        .relu => gate.relu().mul(up),
        .relu2 => |p| blk: {
            const c = if (p.clamp) |cap| gate.softcap(cap) else gate;
            const r = c.relu();
            break :blk r.mul(r).mul(up);
        },
    };
}

fn dispatchFusedExperts(
    backend: Backend,
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    down: nn.Linear,
    opts: Options,
) zml.Tensor {
    var local_gate_up = gate_up;
    // Pre-stacked Expert-TP binds gate_up as 4D {.expert, .proj=2, .dout=I/C, .d};
    // TCL consumes 4D directly (zero HLO reshape), while other backends merge to 3D.
    if (backend != .tcl and local_gate_up.weight.shape().hasTag(.proj) != null) {
        local_gate_up.weight = local_gate_up.weight.merge(.{ .dout = .{ .proj, .dout } });
        if (local_gate_up.quantization) |*q| {
            if (q.scales.shape().hasTag(.proj) != null) {
                q.scales = q.scales.merge(.{ .dout = .{ .proj, .dout } });
            }
        }
        if (local_gate_up.bias) |bias| {
            if (bias.shape().hasTag(.proj) != null) {
                local_gate_up.bias = bias.merge(.{ .dout = .{ .proj, .dout } });
            }
        }
    }
    return switch (backend) {
        .stablehlo => stablehlo.fusedExperts(input, routing, local_gate_up, down, opts),
        .cute => cute.fusedExperts(input, routing, local_gate_up, down, opts),
        .triton => triton.fusedExperts(input, routing, local_gate_up, down, opts),
        .fly => fly.fusedExperts(input, routing, local_gate_up, down, opts),
        .mosaic_tpu => mosaic_tpu.fusedExperts(input, routing, local_gate_up, down, opts),
        .metal => metal.fusedExperts(input, routing, local_gate_up, down, opts),
        .tcl => tcl.fusedExperts(input, routing, local_gate_up, down, opts),
    };
}

/// Local shard dispatch for routed experts with optional separate `up` projection.
/// Routes directly to `tcl.fusedExpertsSplit` when `backend == .tcl` and `up != null`,
/// and falls back to concatenated `gate_up` dispatch on other backends.
pub fn fusedExperts(
    backend: Backend,
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    up: ?nn.Linear,
    down: nn.Linear,
    opts: Options,
) zml.Tensor {
    if (up) |up_linear| {
        if (backend == .tcl) return tcl.fusedExpertsSplit(input, routing, gate_up, up_linear, down, opts);
        return dispatchFusedExperts(backend, input, routing, mergeSplitGateUp(gate_up, up_linear), down, opts);
    }
    return dispatchFusedExperts(backend, input, routing, gate_up, down, opts);
}

/// Local shard dispatch for routed experts fused with a contiguous `[gate; up]` dense
/// shared expert (gated or ungated). Fuses into one kernel on `.tcl` when eligible, and
/// falls back to `fusedExperts` + local dense shared MLP sum on all other backends/shapes.
pub fn fusedExpertsWithShared(
    backend: Backend,
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    up: ?nn.Linear,
    down: nn.Linear,
    shared: SharedExpert,
    opts: Options,
) zml.Tensor {
    if (backend == .tcl and opts.activation == .swiglu and
        opts.activation.swiglu.limit == null and
        opts.activation.swiglu.scale == null and
        opts.activation.swiglu.bias == null and
        tcl.canFuseSharedExpertFor(input.dim(.t), gate_up.quantizationScheme(), shared))
    {
        return tcl.fusedExpertsWithShared(input, routing, gate_up, up, down, shared, opts);
    }

    const routed = fusedExperts(backend, input, routing, gate_up, up, down, opts);
    const sg_up = shared.gate_up.forward(input, input.dtype());
    const half = @divExact(sg_up.dim(.dout), 2);
    const s_gate = sg_up.slice(.dout, .{ .end = half });
    const s_up = sg_up.slice(.dout, .{ .start = half });
    const s_act = applySharedActivation(opts.activation, s_gate, s_up);
    var local_sdown = shared.down;
    if (local_sdown.bias) |bias| {
        local_sdown.bias = bias.mask(zml.ops.partitionId().cmp(.EQ, .scalar(0, .u32)), 0);
    }
    var shared_out = local_sdown.forward(s_act, s_act.dtype());
    if (shared.gate) |gate_proj| {
        const gate_scale = gate_proj.forward(input, input.dtype()).rename(.{ .dout = .d }).sigmoid().broad(input.shape());
        shared_out = shared_out.mul(gate_scale);
    }
    return routed.add(shared_out.reshape(routed.shape()));
}

/// Local shard dispatch for routed experts paired with a parallel dense MLP down projection,
/// returning stacked `{.branch = 2, .t, .d}` (`[mlp_partial, moe_partial]`). Fuses into one
/// kernel on `.tcl` when eligible, and falls back to separate local `mlp_down` + `fusedExperts`
/// + `stack` on all other backends/shapes.
pub fn fusedExpertsWithParallelDown(
    backend: Backend,
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    up: ?nn.Linear,
    down: nn.Linear,
    parallel_down: ParallelDown,
    opts: Options,
) zml.Tensor {
    if (backend == .tcl) {
        const routed_aux_ok = gate_up.quantizationScheme() == null or
            input.dim(.t) <= tcl.fp8_per_route_max_tokens;
        if (routed_aux_ok and tcl.canFuseParallelDown(input.dim(.t), input.dim(.d), parallel_down.act, parallel_down.down)) {
            return tcl.fusedExpertsWithParallelDown(input, routing, gate_up, up, down, parallel_down.act, parallel_down.down, opts);
        }
    }

    var local_mlp_down = parallel_down.down;
    if (local_mlp_down.bias) |bias| {
        local_mlp_down.bias = bias.mask(zml.ops.partitionId().cmp(.EQ, .scalar(0, .u32)), 0);
    }
    const mlp_partial = local_mlp_down.forward(parallel_down.act, parallel_down.act.dtype()).reshape(input.shape());
    const moe_partial = fusedExperts(backend, input, routing, gate_up, up, down, opts);
    return zml.Tensor.stack(&.{ mlp_partial, moe_partial }, 0, .branch);
}

const ValidatedSetup = struct {
    output_shape: zml.Shape,
    inter_sharded: bool,
    experts_sharded: bool,
    parallel: bool,
    expert_axis: ?u3,
    reduce_axis: ?u3,
    sharded_mesh_axis: ?zml.Shape.Tag,
    gate_up_specs: zml.ops.PartitionSpecs(nn.Linear),
    up_specs: ?zml.ops.PartitionSpecs(nn.Linear),
    down_specs: zml.ops.PartitionSpecs(nn.Linear),
    opts_specs: zml.ops.PartitionSpecs(Options),
};

fn expertLinearSpecs(
    linear: nn.Linear,
    inter_sharded: bool,
    experts_axis: ?zml.Shape.Tag,
    inter_axis: ?zml.Shape.Tag,
) zml.ops.PartitionSpecs(nn.Linear) {
    const Logical = zml.Sharding.Partitioning.Logical;
    var specs: zml.ops.PartitionSpecs(nn.Linear) = undefined;
    if (inter_sharded) {
        meta.mapAlloc(struct {
            fn spec(axis: zml.Shape.Tag, tensor: zml.Tensor) Logical {
                if (tensor.count() == 1) return .replicated;
                if (tensor.shape().hasTag(.dout) != null) {
                    return .{ .mapping = .{
                        .src = .init(&.{zml.Shape.toTag(.dout)}),
                        .tgt = .init(&.{axis}),
                    } };
                }
                return .replicated;
            }
        }.spec, zml.Compiler.current().arena.allocator(), inter_axis.?, linear, &specs) catch @panic("OOM");
    } else {
        meta.mapAlloc(struct {
            fn spec(ctx: struct { experts: i64, axis: ?zml.Shape.Tag }, tensor: zml.Tensor) Logical {
                const axis = ctx.axis orelse return .replicated;
                if (tensor.count() == 1) return .replicated;
                // Packed scales may be untagged; experts are their leading dimension.
                const dim = tensor.shape().hasTag(.expert) orelse 0;
                stdx.debug.assert(tensor.dim(dim) == ctx.experts, "MoE tensor must contain {} experts, got {f}", .{ ctx.experts, tensor.shape() });
                return .{ .mapping = .{
                    .src = .init(&.{if (tensor.shape().hasTag(.expert) != null) zml.Shape.toTag(.expert) else zml.Shape.toTag(._0)}),
                    .tgt = .init(&.{axis}),
                } };
            }
        }.spec, zml.Compiler.current().arena.allocator(), .{
            .experts = linear.weight.dim(.expert),
            .axis = experts_axis,
        }, linear, &specs) catch @panic("OOM");
    }
    return specs;
}

fn replicatedLinearSpecs(linear: nn.Linear) zml.ops.PartitionSpecs(nn.Linear) {
    return .{
        .weight = .replicated,
        .bias = if (linear.bias != null) .replicated else null,
        .quantization = if (linear.quantization) |q| .{
            .scales = .replicated,
            .global_scale = if (q.global_scale != null) .{ .value = .replicated } else null,
            .input_scale = if (q.input_scale != null) .{ .value = .replicated } else null,
        } else null,
    };
}

fn colParallelLinearSpecs(linear: nn.Linear, axis: ?zml.Shape.Tag) zml.ops.PartitionSpecs(nn.Linear) {
    const Logical = zml.Sharding.Partitioning.Logical;
    const a = axis orelse return replicatedLinearSpecs(linear);
    const dout = zml.Shape.toTag(.dout);
    const sharded: Logical = .{ .mapping = .{ .src = .init(&.{dout}), .tgt = .init(&.{a}) } };
    return .{
        .weight = sharded,
        .bias = if (linear.bias != null) sharded else null,
        .quantization = if (linear.quantization) |q| .{
            .scales = if (q.scales.shape().hasTag(.dout) != null and q.scales.dim(.dout) > 1) sharded else .replicated,
            .global_scale = if (q.global_scale) |gs| .{ .value = if (gs.value.shape().hasTag(.dout) != null) sharded else .replicated } else null,
            .input_scale = if (q.input_scale != null) .{ .value = .replicated } else null,
        } else null,
    };
}

fn rowParallelLinearSpecs(linear: nn.Linear, axis: ?zml.Shape.Tag) zml.ops.PartitionSpecs(nn.Linear) {
    const Logical = zml.Sharding.Partitioning.Logical;
    const a = axis orelse return replicatedLinearSpecs(linear);
    const contracting = linear.tag;
    const sharded_w: Logical = .{ .mapping = .{ .src = .init(&.{contracting}), .tgt = .init(&.{a}) } };
    return .{
        .weight = sharded_w,
        .bias = if (linear.bias != null) .replicated else null,
        .quantization = if (linear.quantization) |q| .{
            .scales = if (q.scales.rank() == 2 and q.scales.shape().hasTag(.sc) != null and q.scales.dim(.sc) > 1)
                .{ .mapping = .{ .src = .init(&.{zml.Shape.toTag(.sc)}), .tgt = .init(&.{a}) } }
            else if (q.scales.shape().hasTag(contracting) != null and q.scales.dim(contracting) > 1)
                sharded_w
            else
                .replicated,
            .global_scale = if (q.global_scale != null) .{ .value = .replicated } else null,
            .input_scale = if (q.input_scale != null) .{ .value = .replicated } else null,
        } else null,
    };
}

fn validateAndPlan(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    up: ?nn.Linear,
    down: nn.Linear,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
) ValidatedSetup {
    validateRoutingInputs(input, topk_ids, topk_weights);
    if (opts.normalize.per_route_after_down) |norm| {
        stdx.debug.assert(opts.routing_weight_placement == .after_down, "MoE normalize.per_route_after_down requires routing_weight_placement = .after_down: a norm cancels a routing weight applied before it", .{});
        switch (norm) {
            .rms => |rms| if (rms.scale) |scale| {
                // The down projection outputs the width of the input.
                const expected: zml.Shape = if (scale.shape().hasTag(.expert) != null)
                    .init(.{ .expert = down.weight.dim(.expert), .d = input.dim(.d) }, scale.dtype())
                else
                    .init(.{ .d = input.dim(.d) }, scale.dtype());
                stdx.debug.assert(scale.shape().eqlWithTags(expected), "MoE RMS norm scale must be {f}, got {f}", .{ expected, scale.shape() });
            },
        }
    }

    const shapes = .{
        .input = input.shape().withPartitioning(mesh, partitioning.in_specs.input),
        .ids = topk_ids.shape().withPartitioning(mesh, partitioning.in_specs.ids),
        .weights = topk_weights.shape().withPartitioning(mesh, partitioning.in_specs.weights),
        .gate_up = gate_up.weight.shape().withPartitioning(mesh, partitioning.in_specs.gate_up),
        .down = down.weight.shape().withPartitioning(mesh, partitioning.in_specs.down),
    };
    const output_shape = input.shape().withPartitioning(mesh, partitioning.out_specs);

    const tokens = shapes.input.partition(.t);
    const experts = shapes.gate_up.partition(.expert);
    const inter = shapes.gate_up.partition(.dout);
    // Local kernels require complete feature vectors and top-k routing lists.
    stdx.debug.assert(shapes.input.partition(.d) == .replicated and shapes.ids.partition(.topk) == .replicated and shapes.weights.partition(.topk) == .replicated, "MoE feature and top-k dimensions must be replicated", .{});
    stdx.debug.assert(!(experts.isSharded() and inter.isSharded()), "MoE cannot shard both experts and intermediate dimensions simultaneously", .{});
    // The parallel reduction must add contributions for the same token rows.
    stdx.debug.assert(shapes.ids.partition(.t) == tokens and shapes.weights.partition(.t) == tokens and output_shape.partition(.t) == tokens and output_shape.partition(.d) == .replicated, "MoE input, routing and output must have matching token partitioning", .{});
    stdx.debug.assert(shapes.down.partition(.expert) == experts and shapes.down.partition(.dout) == inter, "MoE projections must agree on weight partitioning", .{});
    const parallel_part = if (experts.isSharded()) experts else inter;
    stdx.debug.assert(!parallel_part.isSharded() or parallel_part != tokens, "MoE tokens must be replicated along the weight-sharded axis", .{});
    if (inter.isSharded()) {
        stdx.debug.assert(opts.normalize.per_route_after_down == null, "MoE Expert-TP does not support normalize.per_route_after_down", .{});
        stdx.debug.assert(down.bias == null, "MoE Expert-TP requires down projection without bias", .{});
    }
    const sharded_tag: zml.Shape.Tag = if (inter.isSharded()) zml.Shape.toTag(.dout) else zml.Shape.toTag(.expert);
    for ([_]zml.Shape{ shapes.gate_up, shapes.down }) |shape| {
        stdx.debug.assert(!shape.containsPartitionSpec(.open), "MoE kernel weight partitioning must be closed", .{});
        for (0..shape.rank()) |axis| {
            stdx.debug.assert(axis == shape.axis(sharded_tag) or shape.partition(axis) == .replicated, "MoE kernel weights can only be partitioned along experts or intermediate dimension", .{});
        }
    }
    if (up) |up_lin| {
        const up_shape = up_lin.weight.shape().withPartitioning(mesh, partitioning.in_specs.gate_up);
        stdx.debug.assert(up_shape.partition(.expert) == experts and up_shape.partition(.dout) == inter, "MoE split up projection must agree on weight partitioning", .{});
    }
    const reduce_axis = parallel_part.meshAxis();
    const parallel = if (reduce_axis) |axis| mesh.grid.axis_sizes[axis] > 1 else false;
    const expert_axis = if (experts.isSharded() and parallel) experts.meshAxis() else null;
    if (backend == .metal) stdx.debug.assert(!parallel, "This MoE backend does not support parallel execution", .{});

    const sharded_mesh_axis: ?zml.Shape.Tag = if (reduce_axis) |axis| mesh.logical.axes.get(axis) else null;
    const experts_mesh_axis: ?zml.Shape.Tag = if (experts.meshAxis()) |axis| mesh.logical.axes.get(axis) else null;
    const gate_up_specs = expertLinearSpecs(gate_up, inter.isSharded(), experts_mesh_axis, sharded_mesh_axis);
    const up_specs = if (up) |u| expertLinearSpecs(u, inter.isSharded(), experts_mesh_axis, sharded_mesh_axis) else null;
    const down_specs = expertLinearSpecs(down, inter.isSharded(), experts_mesh_axis, sharded_mesh_axis);

    // Option tensors with an `.expert` axis are sharded like the projections in EP; others are replicated.
    var opts_specs: zml.ops.PartitionSpecs(Options) = undefined;
    const Logical = zml.Sharding.Partitioning.Logical;
    const per_expert_spec: Logical = if (experts.isSharded()) down_specs.weight else .replicated;
    meta.mapAlloc(struct {
        fn spec(per_expert: Logical, tensor: zml.Tensor) Logical {
            return if (tensor.shape().hasTag(.expert) != null) per_expert else .replicated;
        }
    }.spec, zml.Compiler.current().arena.allocator(), per_expert_spec, opts, &opts_specs) catch @panic("OOM");

    return .{
        .output_shape = output_shape,
        .inter_sharded = inter.isSharded(),
        .experts_sharded = experts.isSharded(),
        .parallel = parallel,
        .expert_axis = expert_axis,
        .reduce_axis = if (parallel) reduce_axis else null,
        .sharded_mesh_axis = sharded_mesh_axis,
        .gate_up_specs = gate_up_specs,
        .up_specs = up_specs,
        .down_specs = down_specs,
        .opts_specs = opts_specs,
    };
}

/// Input has shape {.t, .d}; routing IDs and weights have shape {.t, .topk}.
/// Returns {.t, .d}. Flatten batched input with merge(.{ .t = .{ .b, .s } }).
/// A routing ID of -1 selects no expert: the route reads no weights and contributes zero.
/// Supports both expert parallelism (`.expert` sharded) and expert tensor parallelism
/// (`.dout` sharded, including 4D `{.expert, .proj, .dout, .d}` `gate_up`).
pub fn forwardMoe(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    down: nn.Linear,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
) zml.Tensor {
    return forwardMoeSplit(input, topk_ids, topk_weights, gate_up, null, down, backend, mesh, partitioning, opts);
}

/// Like `forwardMoe`, accepting an optional separate `up` projection (`gate_up` holds `gate`
/// when `up != null`, or stacked `gate_up` when `up == null`).
pub fn forwardMoeSplit(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    up: ?nn.Linear,
    down: nn.Linear,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
) zml.Tensor {
    const plan = validateAndPlan(input, topk_ids, topk_weights, gate_up, up, down, backend, mesh, partitioning, opts);

    const Call = struct {
        input: zml.Tensor,
        ids: zml.Tensor,
        weights: zml.Tensor,
        gate_up: nn.Linear,
        up: ?nn.Linear,
        down: nn.Linear,
        backend: Backend,
        opts: Options,
        mesh: *const zml.Mesh,
        expert_axis: ?u3,
        reduce_axis: ?u3,
        global_experts: u32,

        fn forward(args: @This(), _: zml.Shape) zml.Tensor {
            const routing: LocalRouting = .{
                .ids = args.ids,
                .weights = args.weights,
                .global_num_experts = args.global_experts,
                .local_num_experts = @intCast(args.gate_up.weight.dim(.expert)),
                .expert_start = if (args.expert_axis) |axis| zml.ops.axisIndex(args.mesh, args.mesh.logical.axes.get(axis)).convert(.i32).scale(args.gate_up.weight.dim(.expert)) else null,
            };
            const output = fusedExperts(args.backend, args.input, routing, args.gate_up, args.up, args.down, args.opts);
            return if (args.reduce_axis) |axis| zml.ops.allReduceOnAxis(output, zml.Tensor.add, args.mesh, args.mesh.logical.axes.get(axis)) else output;
        }
    };
    const args: Call = .{
        .input = input,
        .ids = topk_ids,
        .weights = topk_weights,
        .gate_up = gate_up,
        .up = up,
        .down = down,
        .backend = backend,
        .opts = opts,
        .mesh = mesh,
        .expert_axis = plan.expert_axis,
        .reduce_axis = plan.reduce_axis,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    };
    return zml.ops.manualComputation(Call.forward, args, plan.output_shape, mesh, .{
        .in_specs = .{
            .input = partitioning.in_specs.input,
            .ids = partitioning.in_specs.ids,
            .weights = partitioning.in_specs.weights,
            .gate_up = plan.gate_up_specs,
            .up = plan.up_specs,
            .down = plan.down_specs,
            .opts = plan.opts_specs,
        },
        .out_specs = partitioning.out_specs,
    });
}

/// Expert-TP routed experts combined with a TP-sharded dense shared expert (contiguous
/// `[gate; up]` per shard) into one fused kernel / single `AllReduce`, returning `{.t, .d}`.
pub fn forwardMoeWithShared(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    up: ?nn.Linear,
    down: nn.Linear,
    shared: SharedExpert,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
) zml.Tensor {
    const plan = validateAndPlan(input, topk_ids, topk_weights, gate_up, up, down, backend, mesh, partitioning, opts);
    stdx.debug.assert(!plan.experts_sharded, "forwardMoeWithShared requires Expert-TP or replicated partitioning (not expert-sharded)", .{});

    const Call = struct {
        input: zml.Tensor,
        ids: zml.Tensor,
        weights: zml.Tensor,
        gate_up: nn.Linear,
        up: ?nn.Linear,
        down: nn.Linear,
        shared: SharedExpert,
        backend: Backend,
        opts: Options,
        mesh: *const zml.Mesh,
        reduce_axis: ?u3,
        global_experts: u32,

        fn forward(args: @This(), _: zml.Shape) zml.Tensor {
            const routing: LocalRouting = .{
                .ids = args.ids,
                .weights = args.weights,
                .global_num_experts = args.global_experts,
                .local_num_experts = args.global_experts,
                .expert_start = null,
            };
            const output = fusedExpertsWithShared(args.backend, args.input, routing, args.gate_up, args.up, args.down, args.shared, args.opts);
            return if (args.reduce_axis) |axis| zml.ops.allReduceOnAxis(output, zml.Tensor.add, args.mesh, args.mesh.logical.axes.get(axis)) else output;
        }
    };
    const args: Call = .{
        .input = input,
        .ids = topk_ids,
        .weights = topk_weights,
        .gate_up = gate_up,
        .up = up,
        .down = down,
        .shared = shared,
        .backend = backend,
        .opts = opts,
        .mesh = mesh,
        .reduce_axis = plan.reduce_axis,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    };
    const inter_axis = if (plan.inter_sharded) plan.sharded_mesh_axis else null;
    return zml.ops.manualComputation(Call.forward, args, plan.output_shape, mesh, .{
        .in_specs = .{
            .input = partitioning.in_specs.input,
            .ids = partitioning.in_specs.ids,
            .weights = partitioning.in_specs.weights,
            .gate_up = plan.gate_up_specs,
            .up = plan.up_specs,
            .down = plan.down_specs,
            .shared = .{
                .gate_up = colParallelLinearSpecs(shared.gate_up, inter_axis),
                .down = rowParallelLinearSpecs(shared.down, inter_axis),
                .gate = if (shared.gate) |g| replicatedLinearSpecs(g) else null,
            },
            .opts = plan.opts_specs,
        },
        .out_specs = partitioning.out_specs,
    });
}

/// Expert-TP routed experts combined with a parallel TP-sharded dense MLP down projection
/// into one fused kernel / single batched `AllReduce`, returning `{.branch = 2, .t, .d}`
/// (`[mlp_partial, moe_partial]`).
pub fn forwardMoeWithParallelDown(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    up: ?nn.Linear,
    down: nn.Linear,
    parallel_down: ParallelDown,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
) zml.Tensor {
    const plan = validateAndPlan(input, topk_ids, topk_weights, gate_up, up, down, backend, mesh, partitioning, opts);
    stdx.debug.assert(!plan.experts_sharded, "forwardMoeWithParallelDown requires Expert-TP or replicated partitioning (not expert-sharded)", .{});

    const out_shape = zml.Shape.init(.{ .branch = 2, .t = input.dim(.t), .d = input.dim(.d) }, input.dtype())
        .withPartitioning(mesh, partitioning.out_specs);

    const Call = struct {
        input: zml.Tensor,
        ids: zml.Tensor,
        weights: zml.Tensor,
        gate_up: nn.Linear,
        up: ?nn.Linear,
        down: nn.Linear,
        parallel_down: ParallelDown,
        backend: Backend,
        opts: Options,
        mesh: *const zml.Mesh,
        reduce_axis: ?u3,
        global_experts: u32,

        fn forward(args: @This(), _: zml.Shape) zml.Tensor {
            const routing: LocalRouting = .{
                .ids = args.ids,
                .weights = args.weights,
                .global_num_experts = args.global_experts,
                .local_num_experts = args.global_experts,
                .expert_start = null,
            };
            const stacked = fusedExpertsWithParallelDown(args.backend, args.input, routing, args.gate_up, args.up, args.down, args.parallel_down, args.opts);
            return if (args.reduce_axis) |axis| zml.ops.allReduceOnAxis(stacked, zml.Tensor.add, args.mesh, args.mesh.logical.axes.get(axis)) else stacked;
        }
    };
    const args: Call = .{
        .input = input,
        .ids = topk_ids,
        .weights = topk_weights,
        .gate_up = gate_up,
        .up = up,
        .down = down,
        .parallel_down = parallel_down,
        .backend = backend,
        .opts = opts,
        .mesh = mesh,
        .reduce_axis = plan.reduce_axis,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    };
    const Logical = zml.Sharding.Partitioning.Logical;
    const inter_axis = if (plan.inter_sharded) plan.sharded_mesh_axis else null;
    const act_spec: Logical = if (inter_axis) |a| .{ .mapping = .{
        .src = .init(&.{parallel_down.down.tag}),
        .tgt = .init(&.{a}),
    } } else .replicated;
    return zml.ops.manualComputation(Call.forward, args, out_shape, mesh, .{
        .in_specs = .{
            .input = partitioning.in_specs.input,
            .ids = partitioning.in_specs.ids,
            .weights = partitioning.in_specs.weights,
            .gate_up = plan.gate_up_specs,
            .up = plan.up_specs,
            .down = plan.down_specs,
            .parallel_down = .{
                .act = act_spec,
                .down = rowParallelLinearSpecs(parallel_down.down, inter_axis),
            },
            .opts = plan.opts_specs,
        },
        .out_specs = partitioning.out_specs,
    });
}

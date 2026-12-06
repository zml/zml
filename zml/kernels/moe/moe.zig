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
pub const flashinfer_cutlass = @import("zml/kernels/moe/flashinfer_cutlass");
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
    flashinfer_cutlass,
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
                    .mxfp4 => if (cute.isAvailable(platform))
                        .cute
                    else
                        .triton,
                    .nvfp4 => if (cute.isNvfp4Supported(platform))
                        .cute
                    else if (flashinfer_cutlass.isNvfp4Supported(platform))
                        .flashinfer_cutlass
                    else if (triton.isNvfp4Supported(platform))
                        .triton
                    else
                        error.UnsupportedQuantization,
                    .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => .triton,
                };
            },
            .rocm => b: {
                const s = scheme orelse break :b .triton;
                const cc = zml.platform.rocm.computeCapability(platform);
                break :b switch (s) {
                    .mxfp4, .mxfp8, .nvfp4 => if (cc == .gfx942) .fly else .triton,
                    .fp8_block128 => if (cc == .gfx1201) .fly else .triton,
                    .fp8_per_channel, .fp8_per_tensor, .fp8_block32 => .triton,
                };
            },
            .oneapi => b: {
                const s = scheme orelse break :b .triton;
                break :b switch (s) {
                    .mxfp4, .nvfp4, .mxfp8 => .triton,
                    .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => error.UnsupportedQuantization,
                };
            },
            .tpu => if (scheme == null) .mosaic_tpu else error.UnsupportedQuantization,
            .furiosa => b: {
                const s = scheme orelse break :b .tcl;
                break :b switch (s) {
                    .fp8_block128 => if (dtype == .f8e4m3fn) .tcl else error.UnsupportedQuantization,
                    .mxfp4, .nvfp4, .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block32 => error.UnsupportedQuantization,
                };
            },
            .metal => b: {
                const s = scheme orelse break :b .metal;
                break :b switch (s) {
                    .nvfp4, .mxfp8, .fp8_block128 => .metal,
                    .mxfp4, .fp8_per_channel, .fp8_per_tensor, .fp8_block32 => error.UnsupportedQuantization,
                };
            },
            else => error.UnimplementedMoEBackend,
        };
    }

    pub fn isAvailable(backend: Backend, platform: *const zml.Platform) bool {
        return switch (backend) {
            .stablehlo => true,
            .cute => cute.isAvailable(platform),
            .flashinfer_cutlass => flashinfer_cutlass.isAvailable(platform),
            .fly => switch (platform.target) {
                .rocm => blk: {
                    const cc = zml.platform.rocm.computeCapability(platform);
                    break :blk cc == .gfx942 or cc == .gfx1201;
                },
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

    /// The layout contract the expert weights must have for a given backend with scheme
    pub fn expertsLayout(backend: Backend, scheme: ?Quantization.Scheme) !ExpertsLayout {
        return switch (backend) {
            .stablehlo => .{ .gate_up = .concatenated, .packing = .plain },
            .cute => if (scheme) |s| switch (s) {
                .mxfp4 => .{ .gate_up = .row_interleaved_8, .packing = .mxfp4_interleaved8 },
                .nvfp4 => .{ .gate_up = .row_interleaved_1, .packing = .swizzled_scales },
                else => error.UnsupportedQuantization,
            } else error.UnsupportedQuantization,
            .flashinfer_cutlass => if (scheme) |s| switch (s) {
                .nvfp4 => .{ .gate_up = .concatenated, .packing = .flashinfer_nvfp4 },
                else => error.UnsupportedQuantization,
            } else error.UnsupportedQuantization,
            .mosaic_tpu, .metal, .tcl => .{ .gate_up = .concatenated, .packing = .plain },
            .triton, .fly => if (scheme == .mxfp4) .{ .gate_up = .row_interleaved_1, .packing = .plain } else .{ .gate_up = .concatenated, .packing = .plain },
        };
    }

    pub fn register(backend: Backend, platform: *zml.Platform) !void {
        return switch (backend) {
            .stablehlo => {},
            .cute => {},
            .flashinfer_cutlass => flashinfer_cutlass.register(platform),
            .triton, .fly => {},
            .mosaic_tpu => {},
            .metal => {},
            .tcl => {},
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

    /// Shards the intermediate dimension (`.dout` on `gate_up` and contracting `.dout` on `down`)
    /// over `mesh_axis`. All experts, input tokens, routing IDs/weights and output are replicated.
    pub fn intermediate(comptime mesh_axis: @EnumLiteral()) Partitioning {
        const sharded: Logical = .parse(.{ .dout = mesh_axis });
        return .{
            .in_specs = .{
                .input = .replicated,
                .ids = .replicated,
                .weights = .replicated,
                .gate_up = sharded,
                .down = sharded,
            },
            .out_specs = .replicated,
        };
    }
};

/// Dispatches local (pre-all-reduce) fused experts for a single device shard inside
/// a `manualComputation`. Callers combining routed + shared partials before a single
/// standard `allReduce` can invoke this directly.
pub fn fusedExpertsLocal(
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    down: nn.Linear,
    backend: Backend,
    opts: Options,
) zml.Tensor {
    return switch (backend) {
        .stablehlo => stablehlo.fusedExperts(input, routing, gate_up, down, opts),
        .cute => cute.fusedExperts(input, routing, gate_up, down, opts),
        .flashinfer_cutlass => flashinfer_cutlass.fusedExperts(input, routing, gate_up, down, opts),
        .triton => triton.fusedExperts(input, routing, gate_up, down, opts),
        .fly => fly.fusedExperts(input, routing, gate_up, down, opts),
        .mosaic_tpu => mosaic_tpu.fusedExperts(input, routing, gate_up, down, opts),
        .metal => metal.fusedExperts(input, routing, gate_up, down, opts),
        .tcl => tcl.fusedExperts(input, routing, gate_up, down, opts),
    };
}

/// Input has shape {.t, .d}; routing IDs and weights have shape {.t, .topk}.
/// Returns {.t, .d}. Flatten batched input with merge(.{ .t = .{ .b, .s } }).
/// A routing ID of -1 selects no expert: the route reads no weights and contributes zero.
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
    const gate_up_inter = shapes.gate_up.partition(1);
    const down_inter = shapes.down.partition(2);
    // Local kernels require complete feature vectors and top-k routing lists.
    stdx.debug.assert(shapes.input.partition(.d) == .replicated and shapes.ids.partition(.topk) == .replicated and shapes.weights.partition(.topk) == .replicated, "MoE feature and top-k dimensions must be replicated", .{});
    // The reduction axis must add contributions for the same token rows.
    // Sharding tokens along that axis would mix contributions for different tokens.
    stdx.debug.assert(shapes.ids.partition(.t) == tokens and shapes.weights.partition(.t) == tokens and output_shape.partition(.t) == tokens and output_shape.partition(.d) == .replicated, "MoE input, routing and output must have matching token partitioning", .{});
    stdx.debug.assert(shapes.down.partition(.expert) == experts and gate_up_inter == down_inter, "MoE projections must agree on expert and intermediate partitioning", .{});
    stdx.debug.assert(!(experts.isSharded() and gate_up_inter.isSharded()), "MoE weights cannot be partitioned along both experts and intermediate simultaneously", .{});
    stdx.debug.assert((!experts.isSharded() or experts != tokens) and (!gate_up_inter.isSharded() or gate_up_inter != tokens), "MoE tokens must be replicated along the MoE reduction axis", .{});
    if (gate_up_inter.isSharded()) {
        stdx.debug.assert(down.bias == null, "MoE intermediate sharding does not support down_proj bias", .{});
        stdx.debug.assert(opts.normalize.per_route_after_down == null, "MoE intermediate sharding does not support per_route_after_down normalization", .{});
    }
    for ([_]struct { shape: zml.Shape, inter_axis: usize }{
        .{ .shape = shapes.gate_up, .inter_axis = 1 },
        .{ .shape = shapes.down, .inter_axis = 2 },
    }) |entry| {
        stdx.debug.assert(!entry.shape.containsPartitionSpec(.open), "MoE kernel weight partitioning must be closed", .{});
        for (0..entry.shape.rank()) |axis| {
            stdx.debug.assert(axis == entry.shape.axis(.expert) or axis == entry.inter_axis or entry.shape.partition(axis) == .replicated, "MoE kernel weights can only be partitioned along experts or intermediate", .{});
        }
    }
    const expert_axis = experts.meshAxis();
    const inter_axis = gate_up_inter.meshAxis();
    const reduce_axis = expert_axis orelse inter_axis;
    const parallel = if (reduce_axis) |axis| mesh.grid.axis_sizes[axis] > 1 else false;
    if (backend == .metal) stdx.debug.assert(!parallel, "This MoE backend does not support parallel MoE", .{});

    const Call = struct {
        input: zml.Tensor,
        ids: zml.Tensor,
        weights: zml.Tensor,
        gate_up: nn.Linear,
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
            const output = switch (args.backend) {
                .stablehlo => stablehlo.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .cute => cute.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .flashinfer_cutlass => flashinfer_cutlass.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .triton => triton.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .fly => fly.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .mosaic_tpu => mosaic_tpu.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .metal => metal.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .tcl => tcl.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
            };
            return if (args.reduce_axis) |axis| zml.ops.allReduceOnAxis(output, zml.Tensor.add, args.mesh, args.mesh.logical.axes.get(axis)) else output;
        }
    };
    const args: Call = .{
        .input = input,
        .ids = topk_ids,
        .weights = topk_weights,
        .gate_up = gate_up,
        .down = down,
        .backend = backend,
        .opts = opts,
        .mesh = mesh,
        .expert_axis = if (parallel) expert_axis else null,
        .reduce_axis = if (parallel) reduce_axis else null,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    };
    const Logical = zml.Sharding.Partitioning.Logical;
    var projection_specs: [2]zml.ops.PartitionSpecs(nn.Linear) = undefined;
    for ([_]struct { linear: nn.Linear, inter_dim: usize }{
        .{ .linear = gate_up, .inter_dim = 1 },
        .{ .linear = down, .inter_dim = 2 },
    }, &projection_specs) |entry, *specs| {
        meta.mapAlloc(struct {
            fn spec(ctx: struct { experts: i64, expert_axis: ?zml.Shape.Tag, inter_axis: ?zml.Shape.Tag, inter_dim: usize }, tensor: zml.Tensor) Logical {
                if (tensor.count() == 1) return .replicated;
                if (ctx.expert_axis) |axis| {
                    // Packed scales may be untagged; experts are their leading dimension.
                    const dim = tensor.shape().hasTag(.expert) orelse 0;
                    stdx.debug.assert(tensor.dim(dim) == ctx.experts, "MoE tensor must contain {} experts, got {f}", .{ ctx.experts, tensor.shape() });
                    return .{ .mapping = .{
                        .src = .init(&.{if (tensor.shape().hasTag(.expert) != null) zml.Shape.toTag(.expert) else zml.Shape.toTag(._0)}),
                        .tgt = .init(&.{axis}),
                    } };
                }
                if (ctx.inter_axis) |axis| {
                    if (tensor.rank() <= ctx.inter_dim) return .replicated;
                    const tag = tensor.shape().tag(ctx.inter_dim);
                    const src_tag = if (tag != zml.Shape.TagUnknown)
                        tag
                    else if (ctx.inter_dim == 1)
                        zml.Shape.toTag(._1)
                    else
                        zml.Shape.toTag(._2);
                    return .{ .mapping = .{
                        .src = .init(&.{src_tag}),
                        .tgt = .init(&.{axis}),
                    } };
                }
                return .replicated;
            }
        }.spec, zml.Compiler.current().arena.allocator(), .{
            .experts = entry.linear.weight.dim(.expert),
            .expert_axis = if (expert_axis) |axis| mesh.logical.axes.get(axis) else null,
            .inter_axis = if (inter_axis) |axis| mesh.logical.axes.get(axis) else null,
            .inter_dim = entry.inter_dim,
        }, entry.linear, specs) catch @panic("OOM");
    }
    // Option tensors with an `.expert` axis are sharded like the projections when EP is active; others are replicated.
    var opts_specs: zml.ops.PartitionSpecs(Options) = undefined;
    meta.mapAlloc(struct {
        fn spec(per_expert: Logical, tensor: zml.Tensor) Logical {
            return if (tensor.shape().hasTag(.expert) != null) per_expert else .replicated;
        }
    }.spec, zml.Compiler.current().arena.allocator(), if (expert_axis != null) projection_specs[1].weight else .replicated, opts, &opts_specs) catch @panic("OOM");
    return zml.ops.manualComputation(Call.forward, args, output_shape, mesh, .{
        .in_specs = .{
            .input = partitioning.in_specs.input,
            .ids = partitioning.in_specs.ids,
            .weights = partitioning.in_specs.weights,
            .gate_up = projection_specs[0],
            .down = projection_specs[1],
            .opts = opts_specs,
        },
        .out_specs = partitioning.out_specs,
    });
}

/// Like `forwardMoe`, but also computes a row-parallel gated shared-expert down
/// projection on each shard and sums the local routed + shared partials before a
/// single standard `allReduceOnAxis`. Requires intermediate sharding matching the
/// shared expert's `.dout` shard axis and no `shared_down.bias`.
pub fn forwardMoeWithShared(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    down: nn.Linear,
    shared_x1: zml.Tensor,
    shared_down: nn.Linear,
    shared_gate: zml.Tensor,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
) zml.Tensor {
    validateRoutingInputs(input, topk_ids, topk_weights);
    stdx.debug.assert(shared_down.bias == null, "forwardMoeWithShared does not support shared_down bias", .{});
    const shapes = .{
        .input = input.shape().withPartitioning(mesh, partitioning.in_specs.input),
        .gate_up = gate_up.weight.shape().withPartitioning(mesh, partitioning.in_specs.gate_up),
    };
    const output_shape = input.shape().withPartitioning(mesh, partitioning.out_specs);
    const inter_axis = shapes.gate_up.partition(1).meshAxis();
    const parallel = if (inter_axis) |axis| mesh.grid.axis_sizes[axis] > 1 else false;
    const Logical = zml.Sharding.Partitioning.Logical;
    const inter_logical: Logical = if (inter_axis) |axis| .{ .mapping = .{
        .src = .init(&.{zml.Shape.toTag(.dout)}),
        .tgt = .init(&.{mesh.logical.axes.get(axis)}),
    } } else .replicated;

    const Call = struct {
        input: zml.Tensor,
        ids: zml.Tensor,
        weights: zml.Tensor,
        gate_up: nn.Linear,
        down: nn.Linear,
        shared_x1: zml.Tensor,
        shared_down: nn.Linear,
        shared_gate: zml.Tensor,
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
                .local_num_experts = @intCast(args.gate_up.weight.dim(.expert)),
                .expert_start = null,
            };
            const routed_partial = fusedExpertsLocal(args.input, routing, args.gate_up, args.down, args.backend, args.opts);
            const shared_partial = args.shared_down.forward(args.shared_x1, args.shared_x1.dtype()).mul(args.shared_gate);
            const combined = routed_partial.add(shared_partial.reshape(routed_partial.shape()));
            return if (args.reduce_axis) |axis| zml.ops.allReduceOnAxis(combined, zml.Tensor.add, args.mesh, args.mesh.logical.axes.get(axis)) else combined;
        }
    };

    var projection_specs: [2]zml.ops.PartitionSpecs(nn.Linear) = undefined;
    for ([_]struct { linear: nn.Linear, inter_dim: usize }{
        .{ .linear = gate_up, .inter_dim = 1 },
        .{ .linear = down, .inter_dim = 2 },
    }, &projection_specs) |entry, *specs| {
        meta.mapAlloc(struct {
            fn spec(ctx: struct { inter_axis: ?zml.Shape.Tag, inter_dim: usize }, tensor: zml.Tensor) Logical {
                if (tensor.count() == 1) return .replicated;
                if (ctx.inter_axis) |axis| {
                    if (tensor.rank() <= ctx.inter_dim) return .replicated;
                    const tag = tensor.shape().tag(ctx.inter_dim);
                    const src_tag = if (tag != zml.Shape.TagUnknown)
                        tag
                    else if (ctx.inter_dim == 1)
                        zml.Shape.toTag(._1)
                    else
                        zml.Shape.toTag(._2);
                    return .{ .mapping = .{
                        .src = .init(&.{src_tag}),
                        .tgt = .init(&.{axis}),
                    } };
                }
                return .replicated;
            }
        }.spec, zml.Compiler.current().arena.allocator(), .{
            .inter_axis = if (inter_axis) |axis| mesh.logical.axes.get(axis) else null,
            .inter_dim = entry.inter_dim,
        }, entry.linear, specs) catch @panic("OOM");
    }
    var opts_specs: zml.ops.PartitionSpecs(Options) = undefined;
    meta.mapAlloc(struct {
        fn spec(_: void, _: zml.Tensor) Logical {
            return .replicated;
        }
    }.spec, zml.Compiler.current().arena.allocator(), {}, opts, &opts_specs) catch @panic("OOM");

    const shared_down_specs: zml.ops.PartitionSpecs(nn.Linear) = .{
        .weight = inter_logical,
        .bias = null,
        .quantization = if (shared_down.quantization) |q| .{
            .scales = if (q.scales.rank() == 2 and q.scales.dim(.sc) > 1) (if (inter_axis) |axis| Logical{ .mapping = .{
                .src = .init(&.{zml.Shape.toTag(.sc)}),
                .tgt = .init(&.{mesh.logical.axes.get(axis)}),
            } } else .replicated) else .replicated,
            .global_scale = if (q.global_scale != null) .{ .value = .replicated } else null,
            .input_scale = if (q.input_scale != null) .{ .value = .replicated } else null,
        } else null,
    };

    return zml.ops.manualComputation(Call.forward, .{
        .input = input,
        .ids = topk_ids,
        .weights = topk_weights,
        .gate_up = gate_up,
        .down = down,
        .shared_x1 = shared_x1,
        .shared_down = shared_down,
        .shared_gate = shared_gate,
        .backend = backend,
        .opts = opts,
        .mesh = mesh,
        .reduce_axis = if (parallel) inter_axis else null,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    }, output_shape, mesh, .{
        .in_specs = .{
            .input = partitioning.in_specs.input,
            .ids = partitioning.in_specs.ids,
            .weights = partitioning.in_specs.weights,
            .gate_up = projection_specs[0],
            .down = projection_specs[1],
            .shared_x1 = inter_logical,
            .shared_down = shared_down_specs,
            .shared_gate = .replicated,
            .opts = opts_specs,
        },
        .out_specs = partitioning.out_specs,
    });
}

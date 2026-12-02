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
                break :b switch (s) {
                    .mxfp4, .mxfp8 => if (zml.platform.rocm.computeCapability(platform) == .gfx942) .fly else .triton,
                    .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => .triton,
                    .nvfp4 => if (zml.platform.rocm.computeCapability(platform) == .gfx942) .fly else .triton,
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
};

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
    return forward(input, topk_ids, topk_weights, gate_up, down, backend, mesh, partitioning, opts, {});
}

/// `forwardMoe` for models that transform the output of each expert before mixing them,
/// such as a norm with per-expert parameters. A route is one top-k slot of one token.
///
/// `transform` is a layer: a struct of tensors and constants with
///
/// ```zig
/// pub fn forward(self: @This(), x: zml.Tensor) zml.Tensor
/// ```
///
/// * `x` {.t, .topk, .d} is the down projection of every route, in the dtype of `input`
///   and before its routing weight.
/// * Inside `forward`, the tensors of `transform` with an `.expert` axis hold the entry
///   of each route's expert: `.expert` is replaced by `.t, .topk`. Declare per-expert
///   parameters with that axis; they are sharded with the projections. Other tensors
///   are replicated and passed as given.
/// * The result keeps the axes of `x`, in any dtype. It is scaled by the routing weights
///   and summed over `.topk` in FP32, converted to the dtype of `input`, then summed
///   across expert shards.
///
/// `forward` must compute each route from that route alone. Routes whose ID is -1 or
/// whose expert is on another shard are discarded afterwards: they hold arbitrary
/// values and read the entries of an arbitrary expert.
///
/// Requires `opts.routing_weight_placement == .after_down`, as the weights scale the
/// output of `transform`, and a backend that keeps the output of each route:
/// `.stablehlo`, or `.triton`, which then runs its general GEMMs on BF16 activations.
/// Its specialized MXFP4 kernels mix the routes themselves.
pub fn forwardMoePerRoute(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    down: nn.Linear,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
    transform: anytype,
) zml.Tensor {
    stdx.debug.assert(opts.routing_weight_placement == .after_down, "MoE routing weights scale the output of the route transform: pass routing_weight_placement = .after_down, got {}", .{opts.routing_weight_placement});
    return forward(input, topk_ids, topk_weights, gate_up, down, backend, mesh, partitioning, opts, transform);
}

/// How the tensors of a value are sharded along the experts mesh axis.
const ExpertSharding = struct {
    experts: i64,
    /// Null replicates every tensor.
    axis: ?zml.Shape.Tag,
    /// Packed projection scales may be untagged, with experts as their leading dimension.
    untagged: enum { leading_experts, replicated },
};

fn expertSpecs(value: anytype, sharding: ExpertSharding) zml.ops.PartitionSpecs(@TypeOf(value)) {
    const Logical = zml.Sharding.Partitioning.Logical;
    var specs: zml.ops.PartitionSpecs(@TypeOf(value)) = undefined;
    meta.mapAlloc(struct {
        fn spec(ctx: ExpertSharding, tensor: zml.Tensor) Logical {
            const axis = ctx.axis orelse return .replicated;
            if (tensor.count() == 1) return .replicated;
            const tagged = tensor.shape().hasTag(.expert) != null;
            if (!tagged and ctx.untagged == .replicated) return .replicated;
            const dim = tensor.shape().hasTag(.expert) orelse 0;
            stdx.debug.assert(tensor.dim(dim) == ctx.experts, "MoE tensor must contain {} experts, got {f}", .{ ctx.experts, tensor.shape() });
            return .{ .mapping = .{
                .src = .init(&.{if (tagged) zml.Shape.toTag(.expert) else zml.Shape.toTag(._0)}),
                .tgt = .init(&.{axis}),
            } };
        }
    }.spec, zml.Compiler.current().arena.allocator(), sharding, value, &specs) catch @panic("OOM");
    return specs;
}

/// `transform` is void for the backend to mix the routes itself.
fn forward(
    input: zml.Tensor,
    topk_ids: zml.Tensor,
    topk_weights: zml.Tensor,
    gate_up: nn.Linear,
    down: nn.Linear,
    backend: Backend,
    mesh: *const zml.Mesh,
    partitioning: Partitioning,
    opts: Options,
    transform: anytype,
) zml.Tensor {
    validateRoutingInputs(input, topk_ids, topk_weights);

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
    // Local kernels require complete feature vectors and top-k routing lists.
    stdx.debug.assert(shapes.input.partition(.d) == .replicated and shapes.ids.partition(.topk) == .replicated and shapes.weights.partition(.topk) == .replicated, "MoE feature and top-k dimensions must be replicated", .{});
    // The expert-axis reduction must add contributions for the same token rows.
    // Sharding tokens along that axis would mix contributions for different tokens.
    stdx.debug.assert(shapes.ids.partition(.t) == tokens and shapes.weights.partition(.t) == tokens and output_shape.partition(.t) == tokens and output_shape.partition(.d) == .replicated, "MoE input, routing and output must have matching token partitioning", .{});
    stdx.debug.assert(shapes.down.partition(.expert) == experts and (!experts.isSharded() or experts != tokens), "MoE projections must agree on expert partitioning; tokens must be replicated along the expert axis", .{});
    for ([_]zml.Shape{ shapes.gate_up, shapes.down }) |shape| {
        stdx.debug.assert(!shape.containsPartitionSpec(.open), "MoE kernel weight partitioning must be closed", .{});
        for (0..shape.rank()) |axis| {
            stdx.debug.assert(axis == shape.axis(.expert) or shape.partition(axis) == .replicated, "MoE kernel weights can only be partitioned along experts", .{});
        }
    }
    const expert_axis = experts.meshAxis();
    const parallel = if (expert_axis) |axis| mesh.grid.axis_sizes[axis] > 1 else false;
    if (backend == .metal) stdx.debug.assert(!parallel, "This MoE backend does not support expert parallelism", .{});

    const Transform = @TypeOf(transform);
    const Call = struct {
        input: zml.Tensor,
        ids: zml.Tensor,
        weights: zml.Tensor,
        gate_up: nn.Linear,
        down: nn.Linear,
        transform: Transform,
        backend: Backend,
        opts: Options,
        mesh: *const zml.Mesh,
        expert_axis: ?u3,
        global_experts: u32,

        fn forward(args: @This(), _: zml.Shape) zml.Tensor {
            const routing: LocalRouting = .{
                .ids = args.ids,
                .weights = args.weights,
                .global_num_experts = args.global_experts,
                .local_num_experts = @intCast(args.gate_up.weight.dim(.expert)),
                .expert_start = if (args.expert_axis) |axis| zml.ops.axisIndex(args.mesh, args.mesh.logical.axes.get(axis)).convert(.i32).scale(args.gate_up.weight.dim(.expert)) else null,
            };
            const output = if (Transform == void) switch (args.backend) {
                .stablehlo => stablehlo.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .cute => cute.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .flashinfer_cutlass => flashinfer_cutlass.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .triton => triton.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .fly => fly.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .mosaic_tpu => mosaic_tpu.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .metal => metal.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .tcl => tcl.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
            } else b: {
                const x = switch (args.backend) {
                    .stablehlo => stablehlo.routeOutputs(args.input, routing, args.gate_up, args.down, args.opts),
                    .triton => triton.routeOutputs(args.input, routing, args.gate_up, args.down, args.opts),
                    .cute, .flashinfer_cutlass, .fly, .mosaic_tpu, .metal, .tcl => stdx.debug.panic("The {s} MoE backend mixes the routes in its kernels: it can't transform their outputs", .{@tagName(args.backend)}),
                };
                const local_ids = routing.localIds();
                // Routes without a local expert read expert 0; they are discarded below.
                var of_routes: Transform = undefined;
                meta.mapAlloc(struct {
                    fn ofRoutes(route_experts: zml.Tensor, tensor: zml.Tensor) zml.Tensor {
                        return if (tensor.shape().hasTag(.expert) != null) tensor.gather(.{ .expert = route_experts }, .{}) else tensor;
                    }
                }.ofRoutes, zml.Compiler.current().arena.allocator(), local_ids.maximum(.scalar(0, .i32)), args.transform, &of_routes) catch @panic("OOM");
                const y = of_routes.forward(x);
                stdx.debug.assert(y.shape().withDtype(x.dtype()).eqlWithTags(x.shape()), "MoE route transform must keep the axes of its input {f}, got {f}", .{ x.shape(), y.shape() });
                // Discarded routes hold arbitrary values: select them out, scaling by zero wouldn't.
                break :b y.convert(.f32).mul(args.weights.convert(.f32).broad(y.shape().withDtype(.f32)))
                    .mask(local_ids.cmp(.GE, .scalar(0, .i32)), 0)
                    .sum(.topk).squeeze(.topk).convert(args.input.dtype());
            };
            return if (args.expert_axis) |axis| zml.ops.allReduceOnAxis(output, zml.Tensor.add, args.mesh, args.mesh.logical.axes.get(axis)) else output;
        }
    };
    const args: Call = .{
        .input = input,
        .ids = topk_ids,
        .weights = topk_weights,
        .gate_up = gate_up,
        .down = down,
        .transform = transform,
        .backend = backend,
        .opts = opts,
        .mesh = mesh,
        .expert_axis = if (parallel) expert_axis else null,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    };
    const experts_mesh_axis: ?zml.Shape.Tag = if (expert_axis) |axis| mesh.logical.axes.get(axis) else null;
    const gate_up_specs = expertSpecs(gate_up, .{ .experts = gate_up.weight.dim(.expert), .axis = experts_mesh_axis, .untagged = .leading_experts });
    const down_specs = expertSpecs(down, .{ .experts = down.weight.dim(.expert), .axis = experts_mesh_axis, .untagged = .leading_experts });
    const InSpecs = zml.ops.PartitionSpecs(Call);
    // `PartitionSpecs` has no field for a transform without tensors.
    const in_specs: InSpecs = if (comptime @hasField(InSpecs, "transform")) .{
        .input = partitioning.in_specs.input,
        .ids = partitioning.in_specs.ids,
        .weights = partitioning.in_specs.weights,
        .gate_up = gate_up_specs,
        .down = down_specs,
        .transform = expertSpecs(transform, .{ .experts = gate_up.weight.dim(.expert), .axis = experts_mesh_axis, .untagged = .replicated }),
    } else .{
        .input = partitioning.in_specs.input,
        .ids = partitioning.in_specs.ids,
        .weights = partitioning.in_specs.weights,
        .gate_up = gate_up_specs,
        .down = down_specs,
    };
    return zml.ops.manualComputation(Call.forward, args, output_shape, mesh, .{
        .in_specs = in_specs,
        .out_specs = partitioning.out_specs,
    });
}

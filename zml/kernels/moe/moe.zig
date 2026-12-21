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
    oneapi,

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
                if (oneapiSyclMoeDisabled()) break :b .triton;
                const s = scheme orelse break :b if (dtype == .bf16) .oneapi else .triton;
                break :b switch (s) {
                    .fp8_block128, .fp8_per_tensor, .fp8_per_channel => if (dtype == .f8e4m3fn) .oneapi else .triton,
                    .fp8_block32, .mxfp4, .nvfp4, .mxfp8 => .triton,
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
            .oneapi => platform.target == .oneapi,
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
            .mosaic_tpu, .metal, .tcl, .oneapi => .{ .gate_up = .concatenated, .packing = .plain },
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
                .triton => triton.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .fly => fly.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .mosaic_tpu => mosaic_tpu.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .metal => metal.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .tcl => tcl.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .oneapi => oneapiFusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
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
        .backend = backend,
        .opts = opts,
        .mesh = mesh,
        .expert_axis = if (parallel) expert_axis else null,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    };
    const Logical = zml.Sharding.Partitioning.Logical;
    var projection_specs: [2]zml.ops.PartitionSpecs(nn.Linear) = undefined;
    for ([_]nn.Linear{ gate_up, down }, &projection_specs) |linear, *specs| {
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
            .axis = if (expert_axis) |axis| mesh.logical.axes.get(axis) else null,
        }, linear, specs) catch @panic("OOM");
    }
    // Option tensors with an `.expert` axis are sharded like the projections; others are replicated.
    var opts_specs: zml.ops.PartitionSpecs(Options) = undefined;
    meta.mapAlloc(struct {
        fn spec(per_expert: Logical, tensor: zml.Tensor) Logical {
            return if (tensor.shape().hasTag(.expert) != null) per_expert else .replicated;
        }
    }.spec, zml.Compiler.current().arena.allocator(), projection_specs[1].weight, opts, &opts_specs) catch @panic("OOM");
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

fn oneapiSyclMoeDisabled() bool {
    const raw = std.c.getenv("ZML_ONEAPI_DISABLE_SYCL_MOE") orelse return false;
    const val = std.mem.span(raw);
    return val.len > 0 and !std.mem.eql(u8, val, "0");
}

fn alignUp256(n: i64) i64 {
    return @divTrunc(n + 255, 256) * 256;
}

const oneapi_moe_max_chunk_tokens: i64 = 256;

fn computeOneapiMoeScratchBytes(
    num_tokens: i64,
    top_k: i64,
    num_experts: i64,
    hidden_size: i64,
    intermediate_size: i64,
    act_width_divisor: i64,
) i64 {
    const chunk_tokens = @min(num_tokens, oneapi_moe_max_chunk_tokens);
    const total_routes = chunk_tokens * top_k;
    const max_tiles = @min(total_routes, num_experts + @divTrunc(total_routes, 8)) + 1;
    const gate_up_n = intermediate_size * act_width_divisor;
    const max_split_k: i64 = if (chunk_tokens <= 2) 4 else if (chunk_tokens <= 4) 2 else 1;
    const down_bytes = if (max_split_k > 1)
        max_split_k * total_routes * hidden_size * 4
    else
        total_routes * hidden_size * 2;
    const gate_up_bytes = if (max_split_k > 1)
        max_split_k * total_routes * gate_up_n * 4
    else
        total_routes * gate_up_n * 2;

    var bytes: i64 = 0;
    bytes += alignUp256(max_tiles * 4) * 3;
    bytes += alignUp256(2 * 4);
    bytes += alignUp256(total_routes * 4);
    bytes += alignUp256(total_routes * 4);
    bytes += alignUp256(down_bytes);
    bytes += alignUp256(gate_up_bytes);
    bytes += alignUp256(total_routes * intermediate_size * 2);
    bytes += alignUp256(num_experts * 2 * 4);
    return bytes;
}

const OneapiMoeAttrs = struct {
    weight_mode: i32,
    activation: i32,
    weight_before_down: i32,
    has_bias1: i32,
    has_bias2: i32,
    has_act_limit: i32,
    act_limit: f32,
    act_bias: f32,
};

fn oneapiFusedExperts(
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    down: nn.Linear,
    opts: Options,
) zml.Tensor {
    if (input.dtype() != .bf16 or opts.quantize_input or opts.normalize.per_route_after_down != null) {
        return triton.fusedExperts(input, routing, gate_up, down, opts);
    }

    const num_tokens = input.dim(.t);
    const hidden_size = input.dim(.d);
    const top_k = routing.ids.dim(.topk);
    const w1 = gate_up.weight;
    const w2 = down.weight;
    if (w1.rank() != 3 or w2.rank() != 3) {
        return triton.fusedExperts(input, routing, gate_up, down, opts);
    }
    const num_experts = w1.dim(0);
    const gate_up_n = w1.dim(1);
    const intermediate_size = w2.dim(2);

    if (num_tokens <= 0 or top_k <= 0 or num_experts <= 0 or hidden_size <= 0 or intermediate_size <= 0) {
        return triton.fusedExperts(input, routing, gate_up, down, opts);
    }
    if (@rem(hidden_size, 32) != 0 or @rem(intermediate_size, 32) != 0) {
        return triton.fusedExperts(input, routing, gate_up, down, opts);
    }
    if (w1.dim(2) != hidden_size or w2.dim(0) != num_experts or w2.dim(1) != hidden_size) {
        return triton.fusedExperts(input, routing, gate_up, down, opts);
    }

    var activation_i32: i32 = 0;
    var has_act_limit_i32: i32 = 0;
    var act_limit: f32 = 0.0;
    var act_bias: f32 = 0.0;
    switch (opts.activation) {
        .swiglu => |p| {
            if (p.scale != null) return triton.fusedExperts(input, routing, gate_up, down, opts);
            activation_i32 = 0;
            if (p.limit) |lim| {
                has_act_limit_i32 = 1;
                act_limit = lim;
            }
            act_bias = p.bias orelse 0.0;
        },
        .geglu_tanh, .geglu => activation_i32 = 1,
        .silu => activation_i32 = 2,
        .gelu => activation_i32 = 3,
        .relu => activation_i32 = 4,
        .relu2 => activation_i32 = 5,
        .swiglu_step, .capped_swiglu => return triton.fusedExperts(input, routing, gate_up, down, opts),
    }

    const width_div = opts.activation.widthDivisor();
    if (gate_up_n != intermediate_size * width_div) {
        return triton.fusedExperts(input, routing, gate_up, down, opts);
    }

    const dummy_f32 = zml.Tensor.scalar(0, .f32).reshape(.{1});
    var weight_mode_i32: i32 = 0;
    var s1: zml.Tensor = dummy_f32;
    var s2: zml.Tensor = dummy_f32;

    if (gate_up.quantization == null and down.quantization == null) {
        if (w1.dtype() != .bf16 or w2.dtype() != .bf16) {
            return triton.fusedExperts(input, routing, gate_up, down, opts);
        }
        weight_mode_i32 = 0;
    } else if (gate_up.quantization != null and down.quantization != null) {
        const q1 = gate_up.quantization.?;
        const q2 = down.quantization.?;
        if (q1.scheme != q2.scheme or
            q1.global_scale != null or q2.global_scale != null or
            q1.input_scale != null or q2.input_scale != null or
            q1.swizzled_scales or q2.swizzled_scales or
            w1.dtype() != .f8e4m3fn or w2.dtype() != .f8e4m3fn)
        {
            return triton.fusedExperts(input, routing, gate_up, down, opts);
        }
        switch (q1.scheme) {
            .fp8_block128 => {
                if (@rem(hidden_size, 128) != 0 or @rem(intermediate_size, 128) != 0 or @rem(gate_up_n, 128) != 0) {
                    return triton.fusedExperts(input, routing, gate_up, down, opts);
                }
                const sd1 = q1.scales.dtype();
                if (sd1 != q2.scales.dtype() or (sd1 != .f32 and sd1 != .bf16)) {
                    return triton.fusedExperts(input, routing, gate_up, down, opts);
                }
                if (q1.scales.rank() != 3 or q1.scales.dim(0) != num_experts or
                    q1.scales.dim(1) != @divExact(gate_up_n, 128) or q1.scales.dim(2) != @divExact(hidden_size, 128) or
                    q2.scales.rank() != 3 or q2.scales.dim(0) != num_experts or
                    q2.scales.dim(1) != @divExact(hidden_size, 128) or q2.scales.dim(2) != @divExact(intermediate_size, 128))
                {
                    return triton.fusedExperts(input, routing, gate_up, down, opts);
                }
                weight_mode_i32 = if (sd1 == .f32) 1 else 2;
                s1 = q1.scales;
                s2 = q2.scales;
            },
            .fp8_per_tensor => {
                const c1: i64 = @intCast(q1.scales.count());
                const c2: i64 = @intCast(q2.scales.count());
                if ((c1 != 1 and c1 != num_experts) or (c2 != 1 and c2 != num_experts)) {
                    return triton.fusedExperts(input, routing, gate_up, down, opts);
                }
                weight_mode_i32 = 3;
                s1 = q1.scales.convert(.f32).reshape(.{c1});
                s2 = q2.scales.convert(.f32).reshape(.{c2});
            },
            .fp8_per_channel => {
                const c1: i64 = @intCast(q1.scales.count());
                const c2: i64 = @intCast(q2.scales.count());
                if (c1 != num_experts * gate_up_n or c2 != num_experts * hidden_size) {
                    return triton.fusedExperts(input, routing, gate_up, down, opts);
                }
                weight_mode_i32 = 4;
                s1 = q1.scales.convert(.f32).reshape(.{ num_experts, gate_up_n });
                s2 = q2.scales.convert(.f32).reshape(.{ num_experts, hidden_size });
            },
            else => return triton.fusedExperts(input, routing, gate_up, down, opts),
        }
    } else {
        return triton.fusedExperts(input, routing, gate_up, down, opts);
    }

    var has_bias1_i32: i32 = 0;
    var b1: zml.Tensor = dummy_f32;
    if (gate_up.bias) |bias1| {
        if (bias1.rank() != 2 or bias1.dim(0) != num_experts or bias1.dim(1) != gate_up_n) {
            return triton.fusedExperts(input, routing, gate_up, down, opts);
        }
        has_bias1_i32 = 1;
        b1 = bias1.convert(.f32).reshape(.{ num_experts, gate_up_n });
    }

    var has_bias2_i32: i32 = 0;
    var b2: zml.Tensor = dummy_f32;
    if (down.bias) |bias2| {
        if (bias2.rank() != 2 or bias2.dim(0) != num_experts or bias2.dim(1) != hidden_size) {
            return triton.fusedExperts(input, routing, gate_up, down, opts);
        }
        has_bias2_i32 = 1;
        b2 = bias2.convert(.f32).reshape(.{ num_experts, hidden_size });
    }

    const local_ids = routing.localIds().convert(.i32).reshape(.{ num_tokens, top_k });
    const routing_weights = routing.weights.convert(.f32).reshape(.{ num_tokens, top_k });
    const scratch_bytes = computeOneapiMoeScratchBytes(num_tokens, top_k, num_experts, hidden_size, intermediate_size, width_div);

    const out_shape = zml.Shape.init(.{ .t = num_tokens, .d = hidden_size }, .bf16);
    const scratch_shape = zml.Shape.init(.{scratch_bytes}, .u8);
    const attrs: OneapiMoeAttrs = .{
        .weight_mode = weight_mode_i32,
        .activation = activation_i32,
        .weight_before_down = if (opts.routing_weight_placement == .before_down) 1 else 0,
        .has_bias1 = has_bias1_i32,
        .has_bias2 = has_bias2_i32,
        .has_act_limit = has_act_limit_i32,
        .act_limit = act_limit,
        .act_bias = act_bias,
    };

    const results = zml.ops.customCall(
        "__oneapi$moe_forward",
        .{ input, local_ids, routing_weights, w1, w2, s1, s2, b1, b2 },
        .{ out_shape, scratch_shape },
        attrs,
        .{ .has_side_effect = false },
    );
    return results[0];
}

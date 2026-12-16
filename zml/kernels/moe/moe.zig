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
                    .fp8_block128 => if (dtype == .f8e4m3fn) .tcl else error.UnsupportedQuantization,
                    .mxfp4, .nvfp4, .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block32 => error.UnsupportedQuantization,
                };
            },
            .metal => b: {
                const s = scheme orelse break :b .metal;
                break :b switch (s) {
                    .nvfp4, .mxfp8, .fp8_block128, .fp8_per_tensor => .metal,
                    .mxfp4, .fp8_per_channel, .fp8_block32 => error.UnsupportedQuantization,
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

    /// Shards the `.expert` dimension of both projections over `mesh_axes`
    /// (a single enum literal such as `.experts` or an ordered tuple such as `.{ .data, .model }`).
    /// Other dimensions, input tokens, routing IDs/weights and output are replicated.
    pub fn expert(comptime mesh_axes: anytype) Partitioning {
        const experts: Logical = comptime blk: {
            const parsed: Logical = .parse(.{ .expert = mesh_axes });
            if (parsed.mapping.entries.get(0).dim == .open) {
                @compileError("moe.Partitioning.expert requires closed sharding (mesh axis, tuple of mesh axes, or .replicated), not .open");
            }
            break :blk parsed;
        };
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
    stdx.debug.assert(shapes.down.partition(.expert) == experts and !experts.overlaps(tokens), "MoE projections must agree on expert partitioning; tokens must be replicated along the expert axes", .{});
    for ([_]zml.Shape{ shapes.gate_up, shapes.down }) |shape| {
        stdx.debug.assert(!shape.containsPartitionSpec(.open), "MoE kernel weight partitioning must be closed", .{});
        for (0..shape.rank()) |axis| {
            stdx.debug.assert(axis == shape.axis(.expert) or shape.partition(axis) == .replicated, "MoE kernel weights can only be partitioned along experts", .{});
        }
    }
    const Logical = zml.Sharding.Partitioning.Logical;
    const expert_axes = experts.axes();
    var expert_partitions: u32 = 1;
    var expert_tags: Logical.MeshAxes = .empty;
    for (expert_axes.constSlice()) |axis| {
        expert_partitions *= mesh.grid.axis_sizes[axis];
        expert_tags.appendAssumeCapacity(mesh.logical.axes.get(axis));
    }
    const parallel = expert_partitions > 1;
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
        expert_tags: Logical.MeshAxes,
        global_experts: u32,

        fn forward(args: @This(), _: zml.Shape) zml.Tensor {
            const routing: LocalRouting = .{
                .ids = args.ids,
                .weights = args.weights,
                .global_num_experts = args.global_experts,
                .local_num_experts = @intCast(args.gate_up.weight.dim(.expert)),
                .expert_start = if (args.expert_tags.len > 0) zml.ops.linearAxisIndex(args.mesh, args.expert_tags.constSlice()).convert(.i32).scale(args.gate_up.weight.dim(.expert)) else null,
            };
            const output = switch (args.backend) {
                .stablehlo => stablehlo.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .cute => cute.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .triton => triton.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .fly => fly.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .mosaic_tpu => mosaic_tpu.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .metal => metal.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
                .tcl => tcl.fusedExperts(args.input, routing, args.gate_up, args.down, args.opts),
            };
            return if (args.expert_tags.len > 0) zml.ops.allReduceOnAxes(output, zml.Tensor.add, args.mesh, args.expert_tags.constSlice()) else output;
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
        .expert_tags = if (parallel) expert_tags else .empty,
        .global_experts = @intCast(gate_up.weight.dim(.expert)),
    };
    const expert_spec = Logical.fromShapeAxes(shapes.gate_up, .expert);
    var projection_specs: [2]zml.ops.PartitionSpecs(nn.Linear) = undefined;
    for ([_]nn.Linear{ gate_up, down }, &projection_specs) |linear, *specs| {
        meta.mapAlloc(struct {
            fn spec(ctx: struct { experts: i64, expert_spec: Logical }, tensor: zml.Tensor) Logical {
                if (ctx.expert_spec == .replicated or tensor.count() == 1) return .replicated;
                // Packed scales may be untagged; experts are their leading dimension.
                const dim = tensor.shape().hasTag(.expert) orelse 0;
                stdx.debug.assert(tensor.dim(dim) == ctx.experts, "MoE tensor must contain {} experts, got {f}", .{ ctx.experts, tensor.shape() });
                return if (tensor.shape().hasTag(.expert) != null) ctx.expert_spec else ctx.expert_spec.renameTag(.expert, ._0);
            }
        }.spec, zml.Compiler.current().arena.allocator(), .{
            .experts = linear.weight.dim(.expert),
            .expert_spec = expert_spec,
        }, linear, specs) catch @panic("OOM");
    }
    // Option tensors with an `.expert` axis are sharded like the projections; others are replicated.
    var opts_specs: zml.ops.PartitionSpecs(Options) = undefined;
    meta.mapAlloc(struct {
        fn spec(per_expert: Logical, tensor: zml.Tensor) Logical {
            return if (tensor.shape().hasTag(.expert) != null) per_expert else .replicated;
        }
    }.spec, zml.Compiler.current().arena.allocator(), expert_spec, opts, &opts_specs) catch @panic("OOM");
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

test "forwardMoe shards experts across multiple mesh axes" {
    if (comptime !zml.Target.cpu.isEnabled()) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;

    for ([_]u32{ 1, 2, 4 }) |data_parallel| {
        const platform = try zml.Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 4 } });
        defer platform.deinit(allocator, io);
        const dp = try platform.registerMesh("dp", .init(.{ .data = data_parallel, .model = null }));

        const num_tokens = 4;
        const width = 4;
        const intermediate = 4;
        const num_experts = 8;
        const topk = 2;

        const Outputs = struct { sharded: zml.Tensor, reference: zml.Tensor };
        const Functions = struct {
            fn forward(input: zml.Tensor) Outputs {
                const dp_mesh = zml.Compiler.current().mesh(.dp);
                const gate_up_shape: zml.Shape = .init(.{ .expert = num_experts, .dout = 2 * intermediate, .d = width }, .f32);
                const down_shape: zml.Shape = .init(.{ .expert = num_experts, .d = width, .dout = intermediate }, .f32);
                const gate_up_w = zml.Tensor.arange(.{ .end = @intCast(gate_up_shape.count()) }, .f32).scale(0.01).addConstant(-0.3).reshape(gate_up_shape);
                const down_w = zml.Tensor.arange(.{ .end = @intCast(down_shape.count()) }, .f32).scale(0.01).addConstant(-0.2).reshape(down_shape);
                const scale = zml.Tensor.arange(.{ .end = num_experts * width }, .f32).scale(0.05).addConstant(0.5).reshape(.{ .expert = num_experts, .d = width });

                const ids = zml.Tensor.constantTensor(.init(.{ .t = num_tokens, .topk = topk }, .i32), std.mem.sliceAsBytes(&[_]i32{
                    0, 7,
                    2, 5,
                    3, 4,
                    6, -1,
                }));
                const weights = zml.Tensor.constantTensor(.init(.{ .t = num_tokens, .topk = topk }, .f32), std.mem.sliceAsBytes(&[_]f32{
                    0.7, 0.3,
                    0.4, 0.6,
                    0.2, 0.8,
                    1.0, 0.0,
                }));
                const opts: Options = .{
                    .activation = .{ .swiglu = .{} },
                    .quantize_input = false,
                    .routing_weight_placement = .after_down,
                    .normalize = .{ .per_route_after_down = .{ .rms = .{ .eps = 1e-2, .scale = scale } } },
                };

                const sharded_gate_up: nn.Linear = .init(gate_up_w.withPartitioning(.dp, .{ .expert = .{ .data, .model } }), null, .d);
                const sharded_down: nn.Linear = .init(down_w.withPartitioning(.dp, .{ .expert = .{ .data, .model } }), null, .dout);
                const sharded = forwardMoe(
                    input,
                    ids,
                    weights,
                    sharded_gate_up,
                    sharded_down,
                    .stablehlo,
                    dp_mesh,
                    .expert(.{ .data, .model }),
                    opts,
                );
                const reference = forwardMoe(
                    input,
                    ids,
                    weights,
                    .init(gate_up_w, null, .d),
                    .init(down_w, null, .dout),
                    .stablehlo,
                    zml.Compiler.current().platform.replicated_mesh,
                    .expert(.replicated),
                    opts,
                );
                return .{ .sharded = sharded, .reference = reference };
            }
        };

        const input_shape: zml.Shape = .init(.{ .t = num_tokens, .d = width }, .f32);
        const exe = try platform.compileFn(allocator, io, Functions.forward, .{zml.Tensor.fromShape(input_shape)}, .{ .meshes = &.{dp} });
        defer exe.deinit();

        var input_vals: [num_tokens][width]f32 = undefined;
        for (0..num_tokens) |t| for (0..width) |d| {
            input_vals[t][d] = @as(f32, @floatFromInt(@as(i32, @intCast(t * width + d)) - 7)) * 0.25;
        };
        var input_buf = try zml.Buffer.fromBytes(io, platform, input_shape, std.mem.asBytes(&input_vals));
        defer input_buf.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var out: zml.Bufferized(Outputs) = undefined;
        runner.run(io, .{input_buf}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Outputs, &out);

        const sharded = try out.sharded.getValue([num_tokens][width]f32, io);
        const reference = try out.reference.getValue([num_tokens][width]f32, io);
        for (0..num_tokens) |t| for (0..width) |d| {
            try std.testing.expectApproxEqAbs(reference[t][d], sharded[t][d], 1e-4);
        };
    }
}

const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const ExpertsLayout = @import("zml/kernels/moe/api").ExpertsLayout;
const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
const nn = @import("zml/nn");
const nvfp4OutputScale = @import("zml/kernels/moe/api").nvfp4OutputScale;
const Options = @import("zml/kernels/moe/api").Options;
const ProjectionLayout = @import("zml/kernels/moe/api").ProjectionLayout;
const quantization = @import("zml/quantization");
const Quantization = quantization.Quantization;
const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const stdx = @import("stdx");
const triton = @import("zml/kernels/moe/triton");
const zml = @import("zml/core");
const Tensor = zml.Tensor;
const Shape = zml.Shape;
const DataType = zml.DataType;

const fly = @import("moe.zig");
pub const decode_moe = @import("decode_moe.zig");
pub const fp8_moe = @import("fp8_moe.zig");
pub const gemv = @import("gemv.zig");

const log = std.log.scoped(.@"zml/moe/fused_experts");

test {
    std.testing.refAllDecls(@This());
}

pub fn fusedExperts(
    hidden_states: Tensor,
    routing_: LocalRouting,
    gate_up_: nn.Linear,
    down_: nn.Linear,
    opts: Options,
) Tensor {
    const num_tokens = hidden_states.dim(.t);
    const gate_up_scheme = gate_up_.quantizationScheme();
    const down_scheme = down_.quantizationScheme();
    // MXFP8 runs only as decode GEMVs; Triton takes larger batches with the same weight layout.
    if (gate_up_scheme == .mxfp8 and num_tokens * routing_.ids.dim(.topk) > max_gemv_routes) {
        return triton.fusedExperts(hidden_states, routing_, gate_up_, down_, opts);
    }
    stdx.debug.assert(opts.normalize.per_route_after_down == null, "fly backend does not support normalize.per_route_after_down", .{});

    const expert_map_ = routing_.expertMap();
    const layout: ProjectionLayout = if (gate_up_scheme == .mxfp4) .row_interleaved_1 else .concatenated;
    const is_fp8_block128_rdna4 = gate_up_scheme == .fp8_block128 and down_scheme == .fp8_block128 and zml.kernel.fly.isRdna4(zml.Compiler.current().platform);
    // Fly kernels only read the row block size, which both projections share.
    const rdna4_bm: usize = fp8_moe.FusedMoeFp8Block128.BM;
    const launch_config: LaunchConfig = if (is_fp8_block128_rdna4)
        .{ .block_size_m = rdna4_bm, .block_size_n = fp8_moe.FusedMoeFp8Block128.BN, .block_size_k = fp8_moe.FusedMoeFp8Block128.BK, .group_size_m = 1, .num_warps = 4, .num_stages = 1 }
    else
        launchConfigForTokens(num_tokens);

    const hidden = hidden_states.reshape(.{ .token = num_tokens, .in = hidden_states.dim(.d) }).withTags(.{ .token, .in });
    const gate_up = gate_up_.weight.withTags(.{ .expert, .out, .in });
    const down = down_.weight.withTags(.{ .expert, .out, .mid });
    const routing_weights = routing_.weights.reshape(.{ .token = num_tokens, .in = routing_.weights.dim(.topk) }).withTags(.{ .token, .topk });
    const ids = routing_.ids.reshape(.{ .token = num_tokens, .in = routing_.ids.dim(.topk) }).withTags(.{ .token, .topk });

    stdx.debug.assert(hidden.dtype() == .bf16, "fly backend expected BF16 hidden states, got {}", .{hidden.dtype()});
    if (gate_up_scheme == .mxfp4 or gate_up_scheme == .nvfp4) {
        stdx.debug.assert(gate_up.dtype() == .u8 or gate_up.dtype() == .i8 or gate_up.dtype() == .f4e2m1, "fly backend expected u8, i8 or f4e2m1 gate_up data type when quantization scheme is mxfp4 or nvfp4, got {}", .{gate_up.dtype()});
    } else {
        stdx.debug.assert(gate_up.dtype() == .bf16 or gate_up.dtype() == .f8e4m3fn or gate_up.dtype() == .f8e4m3fnuz, "fly backend expected gate_up data type to be bf16, fp8e4m3fn or f8e4m3fnuz, got {}", .{gate_up.dtype()});
    }
    if (down_scheme == .mxfp4 or down_scheme == .nvfp4) {
        stdx.debug.assert(down.dtype() == .u8 or down.dtype() == .i8 or down.dtype() == .f4e2m1, "fly backend expected u8, i8 or f4e2m1 down data type when quantization scheme is mxfp4 or nvfp4, got {}", .{down.dtype()});
    } else {
        stdx.debug.assert(down.dtype() == .bf16 or down.dtype() == .f8e4m3fn or down.dtype() == .f8e4m3fnuz, "fly backend expected down data type to be bf16, fp8e4m3fn or f8e4m3fnuz, got {}", .{down.dtype()});
    }

    stdx.debug.assert(routing_weights.dtype() == .f32 or routing_weights.dtype() == .bf16, "fly backend expected f32 or bf16 routing weights, got {}", .{routing_weights.dtype()});
    stdx.debug.assert(ids.dtype() == .i32, "fly backend expected i32 expert ids, got {}", .{ids.dtype()});
    const gate_up_k = gate_up.dim(.in) * @as(i64, if (nn.isPackedFp4(gate_up_scheme, gate_up.dtype())) 2 else 1);
    const down_k = down.dim(.mid) * @as(i64, if (nn.isPackedFp4(down_scheme, down.dtype())) 2 else 1);
    stdx.debug.assert(hidden.dim(.in) == gate_up_k, "fly backend expected hidden width to match gate/up input width, got {} and {}", .{ hidden.dim(.in), gate_up_k });
    const activation_reduction = opts.activation.widthDivisor();
    stdx.debug.assert(@rem(gate_up.dim(.out), activation_reduction) == 0, "fly backend expected gate/up output width to be divisible by {}, got {}", .{ activation_reduction, gate_up.dim(.out) });
    stdx.debug.assert(down_k == @divFloor(gate_up.dim(.out), activation_reduction), "fly backend expected down input width to match activated width, got {} and {}", .{ down_k, @divFloor(gate_up.dim(.out), activation_reduction) });
    stdx.debug.assert(ids.dim(.token) == hidden.dim(.token) and routing_weights.dim(.token) == hidden.dim(.token), "fly backend expected routing ids and weights to match hidden token count, got {}, {} and {}", .{ ids.dim(.token), routing_weights.dim(.token), hidden.dim(.token) });
    stdx.debug.assert(ids.dim(.topk) == routing_weights.dim(.topk), "fly backend expected routing ids and weights to have matching top-k dimensions, got {} and {}", .{ ids.dim(.topk), routing_weights.dim(.topk) });
    stdx.debug.assert(gate_up.dim(.expert) == down.dim(.expert), "fly backend expected gate/up and down expert counts to match, got {} and {}", .{ gate_up.dim(.expert), down.dim(.expert) });
    if (expert_map_) |expert_map|
        stdx.debug.assert(expert_map.dtype() == .i32 and expert_map.rank() == 1, "fly backend expected a rank-1 i32 expert map, got rank {} and dtype {}", .{ expert_map.rank(), expert_map.dtype() });

    const num_experts = if (expert_map_) |expert_map| expert_map.dim(.expert) else gate_up.dim(.expert);
    const routing = if (is_fp8_block128_rdna4)
        prepareRoutingSorted(ids, num_experts, @intCast(launch_config.block_size_m))
    else
        prepareRouting(ids, num_experts, @intCast(launch_config.block_size_m));

    const expert_ids = if (expert_map_) |expert_map|
        expert_map.gather(.{ .expert = routing.expert_ids }, .{}).withTags(.{.g})
    else
        routing.expert_ids;

    const local_ids = routing_.localIds().reshape(ids.shape());

    const gate_up_operand = prepareOperand(hidden, gate_up_, local_ids, opts, routing);
    const gate_up_out = gemm(.{
        .input = gate_up_operand.input,
        .weight = gate_up,
        .bias = gate_up_.bias,
        .weight_scale = gate_up_.quantizationScales(),
        .routing = routing,
        .expert_ids = expert_ids,
        .launch_config = launch_config,
        .quant_scheme = gate_up_scheme,
        .top_k = @intCast(ids.dim(.topk)),
        .output_shape = Shape.init(.{ .token = routing.num_assignments, .out = gate_up.dim(.out) }, .bf16),
    });

    var activated = opts.activation.applyActivation(scaleRoutes(gate_up_out, gate_up_operand.output_scale), layout);
    if (opts.routing_weight_placement == .before_down) {
        const weights = routing_weights.reshape(.{ .token = routing.num_assignments }).convert(.f32);
        activated = activated.mul(weights.broad(activated.shape()));
    }

    const down_operand = prepareOperand(activated, down_, local_ids, opts, routing);
    const down_out = gemm(.{
        .input = down_operand.input,
        .weight = down,
        .bias = down_.bias,
        .weight_scale = down_.quantizationScales(),
        .routing_weights = if (opts.routing_weight_placement == .after_down) routing_weights else null,
        .routing = routing,
        .expert_ids = expert_ids,
        .launch_config = launch_config,
        .quant_scheme = down_scheme,
        .top_k = 1,
        .output_shape = Shape.init(.{ .token = num_tokens, .topk = ids.dim(.topk), .out = down.dim(.out) }, .bf16),
    });

    // Sorted MFMA tiles leave the rows of routes without an expert unwritten.
    const routed = local_ids.cmp(.GE, Tensor.scalar(0, .i32));
    const output = scaleRoutes(down_out, down_operand.output_scale).mask(routed, 0).sum(.topk).squeeze(.topk).convert(.bf16);

    return output.reshape(.{ .t = num_tokens, .d = down.dim(.out) });
}

// TODO(Corentin): unused for now
pub fn supports(hidden_states: Tensor, routing: LocalRouting, gate_up_: nn.Linear, down_: nn.Linear, opts: Options) bool {
    if (hidden_states.dtype() != .bf16 or gate_up_.quantizationScheme() != .mxfp4 or
        down_.quantizationScheme() != .mxfp4 or gate_up_.bias != null or down_.bias != null or
        opts.routing_weight_placement != .before_down) return false;
    const gate_up = gate_up_.weight;
    const down = down_.weight;
    if (gate_up.rank() != 3 or down.rank() != 3) return false;
    const gate_up_scale = gate_up_.quantizationScales() orelse return false;
    const down_scale = down_.quantizationScales() orelse return false;
    const experts = routing.global_num_experts;
    if (experts < 1 or experts > 512) return false;
    var max_width: i64 = hidden_states.dim(.d);
    inline for (.{ .{ gate_up, gate_up_scale }, .{ down, down_scale } }) |projection| {
        const weight, const scale = projection;
        const packing_factor: i64 = switch (weight.dtype()) {
            .u8, .i8 => 2,
            .f4e2m1 => 1,
            else => return false,
        };
        const n = weight.dim(1);
        const k = weight.dim(2) * packing_factor;
        if (!fly.Mfma.supportsShape(n, k)) return false;
        max_width = @max(max_width, n);
        if (weight.dim(0) < 1 or weight.dim(0) > 512 or
            scale.rank() != 3 or scale.dim(0) != weight.dim(0) or scale.dim(1) != n or scale.dim(2) != @divExact(k, 32)) return false;
        switch (scale.dtype()) {
            .u8, .i8, .f8e8m0 => {},
            else => return false,
        }
    }
    const routes = hidden_states.dim(.t) * routing.ids.dim(.topk);
    return routes > 0 and routes <= @divTrunc(std.math.maxInt(i32), max_width);
}

/// What a projection's GEMM reads, and the factor that dequantizes the output of each route.
const Operand = struct {
    input: Tensor,
    output_scale: ?Tensor = null,
};

/// The operand of `linear` for input `x`, whose routes select the local experts `ids`.
/// CDNA3 has no FP4 or FP8 MFMA for these formats: quantized activations are rounded
/// and widened to a format that holds them exactly.
fn prepareOperand(x: Tensor, linear: nn.Linear, ids: Tensor, opts: Options, routing: Routing) Operand {
    // Activations are rounded to BF16 like the inputs of BF16 GEMMs.
    const input = x.convert(.bf16);
    const scheme = linear.quantizationScheme() orelse return .{ .input = input };
    switch (scheme) {
        .nvfp4 => {
            // Decode GEMVs take the rounded values over their row scale in F16, the others in BF16.
            const rounded, const row_scale = fly.RoundNvfp4.call(input, opts.nvfp4_input_scale, if (routing.naive_block_assignment) .f16 else .bf16);
            return .{ .input = rounded, .output_scale = nvfp4OutputScale(row_scale, linear.quantization.?, ids) };
        },
        .mxfp8 => return .{ .input = if (opts.quantize_input) fly.RoundMxfp8.call(input) else input },
        .mxfp4, .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => return .{ .input = input },
    }
}

/// GEMM outputs {.token, ..., .out} in F32, times the factor of each route.
fn scaleRoutes(x: Tensor, scale: ?Tensor) Tensor {
    const result = x.convert(.f32);
    const factor = scale orelse return result;
    return result.mul(factor.reshape(result.shape().setDim(-1, 1).withDtype(.f32)).broad(result.shape()));
}

pub const GemmOptions = struct {
    input: Tensor,
    weight: Tensor,
    bias: ?Tensor = null,
    weight_scale: ?Tensor = null,
    routing_weights: ?Tensor = null,
    routing: Routing,
    expert_ids: Tensor,
    launch_config: LaunchConfig,
    quant_scheme: ?Quantization.Scheme = null,
    top_k: usize,
    output_shape: Shape,
};

pub fn gemm(opts: GemmOptions) zml.Tensor {
    if (opts.quant_scheme == .fp8_block128 and zml.kernel.fly.isRdna4(zml.Compiler.current().platform)) {
        stdx.debug.assert(!opts.routing.naive_block_assignment, "Fly FP8 block-128 MoE requires sorted routing", .{});
        const out_2d_shape = Shape.init(.{ .token = opts.routing.num_assignments, .out = opts.weight.dim(1) }, opts.output_shape.dtype());
        const flat_rw = if (opts.routing_weights) |rw| rw.reshape(.{ .token = opts.routing.num_assignments }).convert(.f32) else null;
        const out = fp8_moe.FusedMoeFp8Block128.call(
            opts.input,
            opts.weight,
            opts.weight_scale.?,
            opts.bias,
            flat_rw,
            opts.routing.sorted_token_ids,
            opts.expert_ids,
            opts.routing.num_tokens_post_padded,
            out_2d_shape,
            @intCast(opts.top_k),
            @intCast(opts.launch_config.block_size_m),
        );
        return out.reshape(opts.output_shape);
    }
    const scheme_supported = opts.quant_scheme == .mxfp4 or opts.quant_scheme == .nvfp4 or
        (opts.quant_scheme == .mxfp8 and opts.routing.naive_block_assignment);
    stdx.debug.assert(scheme_supported and opts.bias == null and opts.routing_weights == null, "Fly MoE requires MXFP4 or NVFP4 weights, or MXFP8 weights for decode, BF16 activations and routing weights before the down projection", .{});
    const weight = switch (opts.weight.dtype()) {
        .f4e2m1 => opts.weight.reshape(opts.weight.shape().setDim(2, @divExact(opts.weight.dim(2), 2)).append(.{ .nibble = 2 })).bitCast(.u8),
        .f8e4m3fn => opts.weight.bitCast(.u8),
        else => opts.weight,
    };
    // The kernels read one scale word per 32 weights: NVFP4 pairs its 16-weight E4M3 scales.
    const bytes = opts.weight_scale.?.bitCast(.u8);
    const scales = if (opts.quant_scheme == .nvfp4)
        bytes.reshape(bytes.shape().setDim(2, @divExact(bytes.dim(2), 2)).append(.{ .pair = 2 })).bitCast(.i16)
    else
        bytes;
    return fly.Mfma.call(opts.input, weight, scales, opts.routing.sorted_token_ids, opts.expert_ids, opts.routing.num_tokens_post_padded, opts.output_shape, opts.top_k, opts.routing.naive_block_assignment, opts.launch_config.block_size_m);
}

pub const Routing = struct {
    sorted_token_ids: Tensor,
    expert_ids: Tensor,
    num_tokens_post_padded: Tensor,
    max_num_tokens_padded: i64,
    num_assignments: i64,
    naive_block_assignment: bool,
};

/// Decode batches of at most this many routes use the grouped GEMV; larger ones
/// share weights across sorted MFMA rows.
const max_gemv_routes = 256;

pub fn prepareRouting(topk_ids: Tensor, num_experts: i64, block_size_m: i64) Routing {
    return prepareRoutingOpts(topk_ids, num_experts, block_size_m, false);
}

pub fn prepareRoutingSorted(topk_ids: Tensor, num_experts: i64, block_size_m: i64) Routing {
    return prepareRoutingOpts(topk_ids, num_experts, block_size_m, true);
}

fn prepareRoutingOpts(topk_ids: Tensor, num_experts: i64, block_size_m: i64, force_sorted: bool) Routing {
    std.debug.assert(num_experts > 0 and num_experts <= 512);
    std.debug.assert(block_size_m > 0 and block_size_m <= 128 and @mod(block_size_m, 16) == 0);
    const ids = topk_ids.withTags(.{ .token, .topk }).convert(.i32);
    const num_assignments = ids.dim(.token) * ids.dim(.topk);
    const naive_block_assignment = !force_sorted and num_assignments <= max_gemv_routes;
    const max_num_tokens_padded = if (naive_block_assignment or num_assignments < num_experts)
        num_assignments * block_size_m
    else
        (std.math.divCeil(i64, num_assignments + num_experts * (block_size_m - 1), block_size_m) catch unreachable) * block_size_m;
    const sorted_token_ids, const expert_ids, const num_tokens_post_padded = if (naive_block_assignment) blk: {
        break :blk .{
            Tensor.zeroes(Shape.init(.{ .g = 1 }, .i32)),
            ids.reshape(.{ .g = num_assignments }),
            Tensor.constant(.{ .i32 = @as(i32, @intCast(max_num_tokens_padded)) }).reshape(.{1}),
        };
    } else blk: {
        const flat_experts = ids.reshape(.{ .g = num_assignments });
        const aligned = fly.Align.call(
            flat_experts,
            max_num_tokens_padded,
            num_experts,
            block_size_m,
        );
        const sorted = fly.Sort.call(flat_experts, aligned.sorted_token_ids, aligned.cumsum);
        break :blk .{ sorted.sorted_token_ids, aligned.expert_ids, aligned.num_tokens_post_pad };
    };
    return .{
        .sorted_token_ids = sorted_token_ids,
        .expert_ids = expert_ids,
        .num_tokens_post_padded = num_tokens_post_padded,
        .max_num_tokens_padded = max_num_tokens_padded,
        .num_assignments = num_assignments,
        .naive_block_assignment = naive_block_assignment,
    };
}

// =============================================================================
// Phase 1: Decode BF16 GEMV, Hyper-Connections, and Fused RMSNorm-Gated (FlyDSL)
// =============================================================================

fn currentWaveSize() i32 {
    return zml.kernel.fly.waveSize(zml.Compiler.current().platform);
}

fn currentHasDot2Bf16() bool {
    return zml.kernel.fly.hasDot2Bf16(zml.Compiler.current().platform);
}

/// Wave-parameterized BF16 decode GEMV (`x: { .b, .d }`, `w: { .dout, .d }`) -> `{ .b, .dout }`.
pub fn bf16GemvOutDtype(x: Tensor, w: Tensor, out_dtype: DataType) Tensor {
    const num_tokens = x.dim(0);
    const k = x.dim(1);
    const n = w.dim(0);
    stdx.debug.assert(w.dim(1) == k and x.dtype() == .bf16 and w.dtype() == .bf16, "fly.bf16Gemv expects matching BF16 K", .{});
    const wave_sz = currentWaveSize();
    const vec_elems: i64 = if (@rem(k, @as(i64, wave_sz) * 8) == 0) 8 else 4;
    // Zero-barrier 2-row-per-wave streaming (halves x loads & eliminates LDS barriers) for
    // moderate N <= 2048; collaborative 4-wave row streaming for wider projections.
    const use_zero_barrier = wave_sz == 32 and n >= 1024 and n <= 2048 and @rem(k, @as(i64, wave_sz) * vec_elems) == 0;
    const waves_per_row: i64 = if (use_zero_barrier)
        1
    else if (@rem(k, @as(i64, wave_sz) * vec_elems * 4) == 0)
        4
    else if (@rem(k, @as(i64, wave_sz) * vec_elems * 2) == 0)
        2
    else
        1;
    const rows_per_wave: i64 = if (waves_per_row == 1 and n >= 512) 2 else 1;
    const waves_per_cta: i64 = if (waves_per_row > 1) waves_per_row else if (n >= 256) 4 else 2;
    const rows_per_cta = if (waves_per_row > 1) @as(i64, 1) else rows_per_wave * waves_per_cta;
    const grid_x = std.math.divCeil(i64, n, rows_per_cta) catch unreachable;
    return gemv.Bf16Gemv.Kernel.call(
        .{ .x = x, .w = w },
        .{ .out = Shape.init(.{ .b = num_tokens, .dout = n }, out_dtype) },
        .{
            .cfg = .{
                .n = n,
                .k = k,
                .out_dtype = zml.kernel.fly.from(out_dtype),
                .rows_per_wave = rows_per_wave,
                .waves_per_cta = waves_per_cta,
                .waves_per_row = waves_per_row,
                .wave_size = wave_sz,
                .vec_elems = vec_elems,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(grid_x), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    ).out;
}

pub fn bf16Gemv(x: Tensor, w: Tensor) Tensor {
    return bf16GemvOutDtype(x, w, .bf16);
}

/// Column-parallel BF16 GEMV: `x: {.b, .d}` replicated, `w: {.dout, .d}` sharded `.dout = .model`.
pub fn bf16GemvColumnParallel(x: Tensor, w: Tensor, mesh: *const zml.Mesh) Tensor {
    const out_shape = Shape.init(.{ .b = x.dim(0), .dout = w.dim(0) }, .bf16)
        .withPartitioning(mesh, .{ .b = .replicated, .dout = .model });
    const Call = struct {
        x: Tensor,
        w: Tensor,
        fn forward(args: @This(), _: Shape) Tensor {
            return bf16Gemv(args.x, args.w);
        }
    };
    return zml.ops.manualComputation(Call.forward, .{ .x = x, .w = w }, out_shape, mesh, .{
        .in_specs = .{
            .x = .replicated,
            .w = .parse(.{ .dout = .model }),
        },
        .out_specs = .parse(.{ .dout = .model }),
    });
}

/// Dual BF16 GEMV: `w_a` column-parallel (`.dout = .model`) and `w_b` replicated, sharing `x`.
pub fn bf16GemvColumnParallelAndReplicated(x: Tensor, w_a: Tensor, w_b: Tensor, mesh: *const zml.Mesh) struct { Tensor, Tensor } {
    const out_a_shape = Shape.init(.{ .b = x.dim(0), .dout = w_a.dim(0) }, .bf16)
        .withPartitioning(mesh, .{ .b = .replicated, .dout = .model });
    const out_b_shape = Shape.init(.{ .b = x.dim(0), .dout = w_b.dim(0) }, .bf16)
        .withPartitioning(mesh, .{ .b = .replicated, .dout = .replicated });
    const Call = struct {
        x: Tensor,
        w_a: Tensor,
        w_b: Tensor,
        fn forward(args: @This(), _: struct { Shape, Shape }) struct { Tensor, Tensor } {
            const num_tokens = args.x.dim(0);
            const k = args.x.dim(1);
            const n_a = args.w_a.dim(0);
            const n_b = args.w_b.dim(0);
            const wave_sz = currentWaveSize();
            const vec_elems: i64 = if (@rem(k, @as(i64, wave_sz) * 8) == 0) 8 else 4;
            const waves_per_row: i64 = if (@rem(k, @as(i64, wave_sz) * vec_elems * 4) == 0)
                4
            else if (@rem(k, @as(i64, wave_sz) * vec_elems * 2) == 0)
                2
            else
                1;
            const res = gemv.Bf16GemvDual.Kernel.call(
                .{ .x = args.x, .w_a = args.w_a, .w_b = args.w_b },
                .{
                    .out_a = Shape.init(.{ .b = num_tokens, .dout = n_a }, .bf16),
                    .out_b = Shape.init(.{ .b = num_tokens, .dout = n_b }, .bf16),
                },
                .{
                    .cfg = .{
                        .n_a = n_a,
                        .n_b = n_b,
                        .k = k,
                        .out_dtype = .bf16,
                        .waves_per_row = waves_per_row,
                        .wave_size = wave_sz,
                        .vec_elems = vec_elems,
                        .use_fdot2 = currentHasDot2Bf16(),
                    },
                    .grid = .{ @intCast(n_a + n_b), @intCast(num_tokens), 1 },
                    .threads = @intCast(waves_per_row * wave_sz),
                },
            );
            return .{ res.out_a, res.out_b };
        }
    };
    return zml.ops.manualComputation(
        Call.forward,
        .{ .x = x, .w_a = w_a, .w_b = w_b },
        .{ out_a_shape, out_b_shape },
        mesh,
        .{
            .in_specs = .{
                .x = .replicated,
                .w_a = .parse(.{ .dout = .model }),
                .w_b = .replicated,
            },
            .out_specs = .{
                .parse(.{ .dout = .model }),
                .replicated,
            },
        },
    );
}

/// Fused gated BF16 decode GEMV: `((x * sigmoid(gate)).to(bf16)) @ W^T`.
pub fn bf16GemvGated(x: Tensor, gate: Tensor, w: Tensor) Tensor {
    const num_tokens = x.dim(0);
    const k = x.dim(1);
    const n = w.dim(0);
    const wave_sz = currentWaveSize();
    const vec_elems: i64 = if (@rem(k, @as(i64, wave_sz) * 8) == 0) 8 else 4;
    const waves_per_row: i64 = if (@rem(k, @as(i64, wave_sz) * vec_elems * 4) == 0)
        4
    else if (@rem(k, @as(i64, wave_sz) * vec_elems * 2) == 0)
        2
    else
        1;
    return gemv.Bf16GemvGated.Kernel.call(
        .{ .x = x, .gate = gate, .w = w },
        .{ .out = Shape.init(.{ .b = num_tokens, .dout = n }, .bf16) },
        .{
            .cfg = .{
                .n = n,
                .k = k,
                .out_dtype = .bf16,
                .waves_per_row = waves_per_row,
                .wave_size = wave_sz,
                .vec_elems = vec_elems,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(n), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_row * wave_sz),
        },
    ).out;
}

/// Row-parallel BF16 GEMV with optional fused `sigmoid(gate)`.
pub fn bf16GemvRowParallelGated(x: Tensor, gate: ?Tensor, w: Tensor, mesh: *const zml.Mesh) Tensor {
    const out_shape = Shape.init(.{ .b = x.dim(0), .dout = w.dim(0) }, .bf16)
        .withPartitioning(mesh, .{ .b = .replicated, .dout = .replicated });
    const Call = struct {
        x: Tensor,
        gate: ?Tensor,
        w: Tensor,
        mesh: *const zml.Mesh,
        fn forward(args: @This(), _: Shape) Tensor {
            const partial = if (args.gate) |g| bf16GemvGated(args.x, g, args.w) else bf16Gemv(args.x, args.w);
            return zml.ops.allReduceOnAxis(partial, Tensor.add, args.mesh, .model);
        }
    };
    return zml.ops.manualComputation(Call.forward, .{ .x = x, .gate = gate, .w = w, .mesh = mesh }, out_shape, mesh, .{
        .in_specs = .{
            .x = .parse(.{ .d = .model }),
            .gate = if (gate != null) .parse(.{ .d = .model }) else null,
            .w = .parse(.{ .d = .model }),
        },
        .out_specs = .replicated,
    });
}

pub fn bf16GemvRowParallel(x: Tensor, w: Tensor, mesh: *const zml.Mesh) Tensor {
    return bf16GemvRowParallelGated(x, null, w, mesh);
}

/// Fused Hyper-Connection combine + grouped RMSNorm (`residual + value * injection`, then RMSNorm*(weight+1)).
pub fn hcCombineNorm(residual: Tensor, value: ?Tensor, injection: ?Tensor, weight: Tensor, hc_count: u32, eps: f32) struct { Tensor, Tensor } {
    const num_tokens = residual.dim(0);
    const total_d = residual.dim(1);
    const hc: i64 = @intCast(hc_count);
    const d = @divExact(total_d, hc);
    const has_combine = value != null and injection != null;
    const wave_sz = currentWaveSize();
    const max_waves = @divExact(d, @as(i64, wave_sz) * 8);
    const waves_per_cta: i64 = @min(max_waves, @as(i64, if (wave_sz == 32) 8 else 4));
    const res = gemv.HcCombineNorm.Kernel.call(
        .{
            .residual = residual,
            .value = value orelse residual,
            .injection = injection orelse residual,
            .weight = weight,
        },
        .{
            .combined = residual.shape(),
            .normalized = residual.shape(),
        },
        .{
            .cfg = .{
                .hc_count = hc,
                .d = d,
                .eps = eps,
                .has_combine = has_combine,
                .waves_per_cta = waves_per_cta,
                .wave_size = wave_sz,
            },
            .grid = .{ @intCast(num_tokens * hc), 1, 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    );
    return .{ if (has_combine) res.combined else residual, res.normalized };
}

/// Fused Hyper-Connection `down_inject` GEMV + `div(hc).silu()` / `div(hc).sigmoid().scale(2)`.
pub fn hcDownInjectAct(normalized: Tensor, w_down: Tensor, rank: i64, hc_count: u32, has_inject: bool) struct { Tensor, Tensor } {
    const num_tokens = normalized.dim(0);
    const k = normalized.dim(1);
    const hc: i64 = @intCast(hc_count);
    const wave_sz = currentWaveSize();
    const max_waves = @divExact(k, @as(i64, wave_sz) * 8);
    const waves_per_cta: i64 = @min(max_waves, @as(i64, 4));
    const total_rows = rank + @as(i64, if (has_inject) hc else 0);
    const res = gemv.HcDownInjectAct.Kernel.call(
        .{ .x = normalized, .w = w_down },
        .{
            .lowrank = Shape.init(.{ .b = num_tokens, .rank = rank }, .bf16),
            .injection = Shape.init(.{ .b = num_tokens, .hc = hc }, .bf16),
        },
        .{
            .cfg = .{
                .rank = rank,
                .hc_count = hc,
                .k = k,
                .has_inject = has_inject,
                .waves_per_cta = waves_per_cta,
                .wave_size = wave_sz,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(total_rows), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    );
    return .{ res.lowrank, res.injection };
}

/// Fused Hyper-Connection `up` GEMV + `sigmoid(gate) * normalized` + `mean(.hc)`.
pub fn hcUpGateMix(lowrank: Tensor, w_up: Tensor, normalized: Tensor, hc_count: u32) Tensor {
    const num_tokens = lowrank.dim(0);
    const rank = lowrank.dim(1);
    const hc: i64 = @intCast(hc_count);
    const d = @divExact(normalized.dim(1), hc);
    const wave_sz = currentWaveSize();
    const sub_width: i32 = if (@rem(rank, 16 * 8) == 0) 16 else 32;
    const waves_per_cta: i64 = 1;
    const rows_per_cta = waves_per_cta * @divExact(@as(i64, wave_sz), @as(i64, sub_width));
    const grid_x = std.math.divCeil(i64, d, rows_per_cta) catch unreachable;
    return gemv.HcUpGateMix.Kernel.call(
        .{ .lowrank = lowrank, .w_up = w_up, .normalized = normalized },
        .{ .mixed = Shape.init(.{ .b = num_tokens, .d = d }, .bf16) },
        .{
            .cfg = .{
                .hc_count = hc,
                .d = d,
                .rank = rank,
                .sub_width = sub_width,
                .waves_per_cta = waves_per_cta,
                .wave_size = wave_sz,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(grid_x), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    ).mixed;
}

/// Local (unsharded) fused RMSNorm + gated activation (SiLU or Sigmoid).
pub fn fusedRmsNormGatedLocal(x: Tensor, gate: Tensor, weight: Tensor, eps: f32, use_silu: bool) Tensor {
    const rows = x.dim(0) * x.dim(1);
    const d = x.dim(2);
    const wave_sz = currentWaveSize();
    const waves_per_cta: i64 = if (rows >= 256) 4 else if (rows >= 32) 2 else 1;
    const grid_x = std.math.divCeil(i64, rows, waves_per_cta) catch unreachable;
    return gemv.FusedRmsNormGated.Kernel.call(
        .{ .x = x, .gate = gate, .weight = weight },
        .{ .out = x.shape() },
        .{
            .cfg = .{
                .rows = rows,
                .d = d,
                .eps = eps,
                .use_silu = use_silu,
                .waves_per_cta = waves_per_cta,
                .wave_size = wave_sz,
            },
            .grid = .{ @intCast(grid_x), 1, 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    ).out;
}

/// Local (unsharded) fused RMSNorm + gated activation reading `z` from packed `qkvzab`.
pub fn fusedRmsNormGatedPackedLocal(
    x: Tensor,
    packed_qkvzab: Tensor,
    weight: Tensor,
    eps: f32,
    use_silu: bool,
    group_stride: i64,
    z_offset: i64,
    heads_per_group: i64,
) Tensor {
    const rows = x.dim(0) * x.dim(1);
    const d = x.dim(2);
    const wave_sz = currentWaveSize();
    const waves_per_cta: i64 = if (rows >= 256) 4 else if (rows >= 32) 2 else 1;
    const grid_x = std.math.divCeil(i64, rows, waves_per_cta) catch unreachable;
    return gemv.FusedRmsNormGated.Kernel.call(
        .{ .x = x, .gate = packed_qkvzab, .weight = weight },
        .{ .out = x.shape() },
        .{
            .cfg = .{
                .rows = rows,
                .d = d,
                .eps = eps,
                .use_silu = use_silu,
                .packed_group_stride = group_stride,
                .packed_z_offset = z_offset,
                .packed_heads_per_group = heads_per_group,
                .packed_num_v_heads = x.dim(1),
                .waves_per_cta = waves_per_cta,
                .wave_size = wave_sz,
            },
            .grid = .{ @intCast(grid_x), 1, 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    ).out;
}

/// Fused RMSNorm + gated activation (`x, gate: {.b, .h, .v}`, `weight: {.v}`) sharded `.h = .model`.
pub fn fusedRmsNormGated(x: Tensor, gate: Tensor, weight: Tensor, eps: f32, use_silu: bool, mesh: *const zml.Mesh) Tensor {
    const Call = struct {
        x: Tensor,
        gate: Tensor,
        weight: Tensor,
        eps: f32,
        use_silu: bool,
        fn forward(args: @This(), _: Shape) Tensor {
            return fusedRmsNormGatedLocal(args.x, args.gate, args.weight, args.eps, args.use_silu);
        }
    };
    return zml.ops.manualComputation(
        Call.forward,
        .{ .x = x, .gate = gate, .weight = weight, .eps = eps, .use_silu = use_silu },
        x.shape().withPartitioning(mesh, .{ .h = .model }),
        mesh,
        .{
            .in_specs = .{
                .x = .parse(.{ .h = .model }),
                .gate = .parse(.{ .h = .model }),
                .weight = .replicated,
            },
            .out_specs = .parse(.{ .h = .model }),
        },
    );
}

/// Fused RMSNorm + gated activation reading `z` directly from packed grouped `qkvzab: {.b, .dout}` (sharded `.dout = .model`).
pub fn fusedRmsNormGatedPacked(
    x: Tensor,
    packed_qkvzab: Tensor,
    weight: Tensor,
    eps: f32,
    use_silu: bool,
    group_stride: i64,
    z_offset: i64,
    heads_per_group: i64,
    mesh: *const zml.Mesh,
) Tensor {
    const Call = struct {
        x: Tensor,
        packed_qkvzab: Tensor,
        weight: Tensor,
        eps: f32,
        use_silu: bool,
        group_stride: i64,
        z_offset: i64,
        heads_per_group: i64,
        fn forward(args: @This(), _: Shape) Tensor {
            return fusedRmsNormGatedPackedLocal(
                args.x,
                args.packed_qkvzab,
                args.weight,
                args.eps,
                args.use_silu,
                args.group_stride,
                args.z_offset,
                args.heads_per_group,
            );
        }
    };
    return zml.ops.manualComputation(
        Call.forward,
        .{
            .x = x,
            .packed_qkvzab = packed_qkvzab,
            .weight = weight,
            .eps = eps,
            .use_silu = use_silu,
            .group_stride = group_stride,
            .z_offset = z_offset,
            .heads_per_group = heads_per_group,
        },
        x.shape().withPartitioning(mesh, .{ .h = .model }),
        mesh,
        .{
            .in_specs = .{
                .x = .parse(.{ .h = .model }),
                .packed_qkvzab = .parse(.{ .dout = .model }),
                .weight = .replicated,
            },
            .out_specs = .parse(.{ .h = .model }),
        },
    );
}

// =============================================================================
// Phase 2: Decode MoE, Shared Expert, and Router Top-K Softmax (FlyDSL)
// =============================================================================

/// Single-wave zero-LDS router top-K + softmax (`logits: { .b, .expert }`).
pub fn routerTopKSoftmax(logits: Tensor, top_k: usize) struct { Tensor, Tensor } {
    const num_tokens = logits.dim(0);
    const num_experts = logits.dim(1);
    const wave_sz = currentWaveSize();
    const res = decode_moe.RouterTopKSoftmax.Kernel.call(
        .{ .logits = logits.convert(.f32) },
        .{
            .scores = Shape.init(.{ .b = num_tokens, .topk = @as(i64, @intCast(top_k)) }, .f32),
            .ids = Shape.init(.{ .b = num_tokens, .topk = @as(i64, @intCast(top_k)) }, .i32),
        },
        .{
            .cfg = .{
                .num_experts = num_experts,
                .top_k = @intCast(top_k),
                .wave_size = wave_sz,
            },
            .grid = .{ @intCast(num_tokens), 1, 1 },
            .threads = wave_sz,
        },
    );
    return .{ res.scores, res.ids };
}

/// Local (unsharded) fused Router GEMV + SharedExpert gate_up SwiGLU + shared_gate sigmoid.
pub fn fusedRouterAndSharedGateUpLocal(
    x: Tensor,
    router_w: Tensor,
    s_gu_w: Tensor,
    s_gate_w: Tensor,
    interleaved: bool,
) struct { router_logits: Tensor, shared_mid: Tensor, shared_gate: Tensor } {
    const num_tokens = x.dim(0);
    const num_experts = router_w.dim(0);
    const s_n_half = @divExact(s_gu_w.dim(0), 2);
    const k_in = x.dim(1);
    const wave_sz = currentWaveSize();
    const waves_per_row: i64 = if (@rem(k_in, @as(i64, wave_sz) * 8 * 4) == 0)
        4
    else if (@rem(k_in, @as(i64, wave_sz) * 8 * 2) == 0)
        2
    else
        1;
    const res = decode_moe.FusedRouterAndSharedGateUp.Kernel.call(
        .{ .x = x, .w_router = router_w, .w_gu = s_gu_w, .w_gate = s_gate_w },
        .{
            .router_logits = Shape.init(.{ .b = num_tokens, .expert = num_experts }, .f32),
            .shared_mid = Shape.init(.{ .b = num_tokens, .mid = s_n_half }, .bf16),
            .shared_gate = Shape.init(.{ .b = num_tokens }, .f32),
        },
        .{
            .cfg = .{
                .num_experts = num_experts,
                .s_n_half = s_n_half,
                .k = k_in,
                .interleaved = interleaved,
                .waves_per_row = waves_per_row,
                .wave_size = wave_sz,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(num_experts + s_n_half + 1), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_row * wave_sz),
        },
    );
    return .{ .router_logits = res.router_logits, .shared_mid = res.shared_mid, .shared_gate = res.shared_gate };
}

/// Local (unsharded) fused Router GEMV + wave32 Top-K Softmax + SharedExpert gate_up SwiGLU + shared_gate sigmoid.
/// Accepts an optional pre-zeroed `counter` buffer (reset to 0 by the last router CTA on exit) so multi-layer
/// callers can thread one single 4-byte counter across all layers with zero per-layer memsets!
pub fn fusedRouterAndSharedGateUpTopKWithCounter(
    x: Tensor,
    router_w: Tensor,
    s_gu_w: Tensor,
    s_gate_w: Tensor,
    top_k: usize,
    interleaved: bool,
    counter_in_: ?Tensor,
) struct { scores: Tensor, ids: Tensor, shared_mid: Tensor, shared_gate: Tensor, counter: Tensor } {
    const num_tokens = x.dim(0);
    const num_experts = router_w.dim(0);
    const s_n_half = @divExact(s_gu_w.dim(0), 2);
    const k_in = x.dim(1);
    const wave_sz = currentWaveSize();
    const waves_per_cta: i64 = if (@rem(k_in, @as(i64, wave_sz) * 8 * 4) == 0)
        4
    else if (@rem(k_in, @as(i64, wave_sz) * 8 * 2) == 0)
        2
    else
        1;
    const router_rows_per_wave: i64 = if (num_experts >= 64) 2 else 1;
    const num_router_ctas = std.math.divCeil(i64, num_experts, waves_per_cta * router_rows_per_wave) catch unreachable;
    const counter_init = counter_in_ orelse Tensor.zeroes(Shape.init(.{ .b = num_tokens }, .i32));
    const res = decode_moe.FusedRouterAndSharedGateUpTopK.Kernel.call(
        .{
            .x = x,
            .w_router = router_w,
            .w_gu = s_gu_w,
            .w_gate = s_gate_w,
            .counter_in = counter_init,
        },
        .{
            .scores = Shape.init(.{ .b = num_tokens, .topk = @as(i64, @intCast(top_k)) }, .f32),
            .ids = Shape.init(.{ .b = num_tokens, .topk = @as(i64, @intCast(top_k)) }, .i32),
            .shared_mid = Shape.init(.{ .b = num_tokens, .mid = s_n_half }, .bf16),
            .shared_gate = Shape.init(.{ .b = num_tokens }, .f32),
            .router_logits = Shape.init(.{ .b = num_tokens, .expert = num_experts }, .f32),
            .counter_out = counter_init.shape(),
        },
        .{
            .cfg = .{
                .num_experts = num_experts,
                .top_k = @intCast(top_k),
                .s_n_half = s_n_half,
                .k = k_in,
                .interleaved = interleaved,
                .waves_per_cta = waves_per_cta,
                .router_rows_per_wave = router_rows_per_wave,
                .wave_size = wave_sz,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(num_router_ctas + s_n_half), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
            .output_operand_aliases = .{ .counter_out = .counter_in },
        },
    );
    return .{ .scores = res.scores, .ids = res.ids, .shared_mid = res.shared_mid, .shared_gate = res.shared_gate, .counter = res.counter_out };
}

pub fn fusedRouterAndSharedGateUpTopKLocal(
    x: Tensor,
    router_w: Tensor,
    s_gu_w: Tensor,
    s_gate_w: Tensor,
    top_k: usize,
    interleaved: bool,
) struct { scores: Tensor, ids: Tensor, shared_mid: Tensor, shared_gate: Tensor } {
    const r = fusedRouterAndSharedGateUpTopKWithCounter(x, router_w, s_gu_w, s_gate_w, top_k, interleaved, null);
    return .{ .scores = r.scores, .ids = r.ids, .shared_mid = r.shared_mid, .shared_gate = r.shared_gate };
}

/// Local (unsharded) decode FP8 block-128 routed MoE gate_up + SwiGLU.
pub fn fusedMoeGemvGateUpSwigluLocal(
    x: Tensor,
    w: Tensor,
    ws: Tensor,
    topk_ids: Tensor,
) Tensor {
    const num_tokens = x.dim(0);
    const k_in = x.dim(1);
    const n_half = @divExact(w.dim(1), 2);
    const top_k = topk_ids.dim(1);
    const wave_sz = currentWaveSize();
    const rows_per_wave: i64 = 1;
    const waves_per_cta: i64 = if (wave_sz == 32 and n_half >= 128) 4 else 1;
    const grid_x = std.math.divCeil(i64, n_half, rows_per_wave * waves_per_cta) catch unreachable;
    return decode_moe.FusedMoeGemvGateUpSwiglu.Kernel.call(
        .{ .x = x, .w = w, .ws = ws, .topk_ids = topk_ids.convert(.i32) },
        .{ .out = Shape.init(.{ .token = num_tokens, .topk = top_k, .mid = n_half }, .bf16) },
        .{
            .cfg = .{
                .n_half = n_half,
                .k = k_in,
                .top_k = top_k,
                .rows_per_wave = rows_per_wave,
                .waves_per_cta = waves_per_cta,
                .wave_size = wave_sz,
            },
            .grid = .{ @intCast(grid_x), @intCast(num_tokens * top_k), 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    ).out;
}

/// Local (unsharded) persistent 64-CTA pure-compute decode MoE megakernel (ZERO P2P).
pub fn fusedDecodeMoeMegakernelLocal(
    x: Tensor,
    router_w: Tensor,
    r_gu_w: Tensor,
    r_gu_s: Tensor,
    r_dn_w: Tensor,
    r_dn_s: Tensor,
    s_gu_w: Tensor,
    s_dn_w: Tensor,
    s_gate_w: Tensor,
    top_k: usize,
    interleaved: bool,
    ctrl_in: Tensor,
) struct { out: Tensor, ctrl: Tensor } {
    const num_tokens = x.dim(0);
    const k_in = x.dim(1);
    const num_experts = router_w.dim(0);
    const r_n_half = @divExact(r_gu_w.dim(1), 2);
    const s_n_half = @divExact(s_gu_w.dim(0), 2);
    const n_out = r_dn_w.dim(1);
    const wave_sz = currentWaveSize();
    const num_ctas: i64 = 64;
    const waves_per_cta: i64 = @divExact(@as(i64, 256), @as(i64, wave_sz));

    const res = decode_moe.FusedDecodeMoeMegakernel.Kernel.call(
        .{
            .x = x,
            .w_router = router_w,
            .r_gu_w = r_gu_w,
            .r_gu_s = r_gu_s,
            .r_dn_w = r_dn_w,
            .r_dn_s = r_dn_s,
            .s_gu_w = s_gu_w,
            .s_dn_w = s_dn_w,
            .s_gate_w = s_gate_w,
            .ctrl_in = ctrl_in,
        },
        .{
            .out = Shape.init(.{ .b = num_tokens, .d = n_out }, .bf16),
            .ctrl_out = ctrl_in.shape(),
            .router_logits = Shape.init(.{ .b = num_tokens, .expert = num_experts }, .f32),
            .topk_scores = Shape.init(.{ .b = num_tokens, .topk = @as(i64, @intCast(top_k)) }, .f32),
            .topk_ids = Shape.init(.{ .b = num_tokens, .topk = @as(i64, @intCast(top_k)) }, .i32),
            .r_mid = Shape.init(.{ .b = num_tokens, .topk = @as(i64, @intCast(top_k)), .mid = r_n_half }, .bf16),
            .s_mid = Shape.init(.{ .b = num_tokens, .mid = s_n_half }, .bf16),
            .s_gate = Shape.init(.{ .b = num_tokens }, .f32),
        },
        .{
            .cfg = .{
                .num_experts = num_experts,
                .top_k = @intCast(top_k),
                .k = k_in,
                .r_n_half = r_n_half,
                .s_n_half = s_n_half,
                .n_out = n_out,
                .interleaved = interleaved,
                .num_ctas = num_ctas,
                .waves_per_cta = waves_per_cta,
                .wave_size = wave_sz,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(num_ctas), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
            .output_operand_aliases = .{ .ctrl_out = .ctrl_in },
        },
    );
    return .{ .out = res.out, .ctrl = res.ctrl_out };
}

/// Local (unsharded) fused FP8 block-128 routed MoE down + top-k combine + BF16 shared down * shared_gate.
pub fn fusedMoeAndSharedDownCombineLocal(
    mid: Tensor,
    w: Tensor,
    ws: Tensor,
    topk_ids: Tensor,
    rw: Tensor,
    s_mid: Tensor,
    s_w: Tensor,
    s_gate: Tensor,
) Tensor {
    const num_tokens = s_mid.dim(0);
    const top_k = topk_ids.dim(1);
    const n_out = w.dim(1);
    const k_in = w.dim(2);
    const s_k_in = s_mid.dim(1);
    const wave_sz = currentWaveSize();
    const sub_width: i32 = if (wave_sz == 64 and (@rem(k_in, 512) != 0 or @rem(s_k_in, 512) != 0)) 32 else wave_sz;
    const subs_per_wave = @divExact(@as(i64, wave_sz), @as(i64, sub_width));
    const rows_per_wave: i64 = 2;
    const waves_per_cta: i64 = 4;
    const grid_x = std.math.divCeil(i64, n_out, rows_per_wave * subs_per_wave * waves_per_cta) catch unreachable;
    return decode_moe.FusedMoeAndSharedDownCombine.Kernel.call(
        .{
            .mid = mid,
            .w = w,
            .ws = ws,
            .topk_ids = topk_ids.convert(.i32),
            .rw = rw.convert(.f32),
            .s_mid = s_mid,
            .s_w = s_w,
            .s_gate = s_gate.convert(.f32),
        },
        .{ .out = Shape.init(.{ .b = num_tokens, .d = n_out }, .bf16) },
        .{
            .cfg = .{
                .n_out = n_out,
                .k_in = k_in,
                .s_k_in = s_k_in,
                .top_k = top_k,
                .rows_per_wave = rows_per_wave,
                .waves_per_cta = waves_per_cta,
                .sub_width = sub_width,
                .wave_size = wave_sz,
                .use_fdot2 = currentHasDot2Bf16(),
            },
            .grid = .{ @intCast(grid_x), @intCast(num_tokens), 1 },
            .threads = @intCast(waves_per_cta * wave_sz),
        },
    ).out;
}

/// Fused decode Router + TopK + FP8-block128 routed MoE + BF16 shared expert under intermediate TP sharding,
/// emitting a single standard XLA AllReduce across both branches.
/// Threads an optional pre-zeroed `counter` buffer (reset to 0 by the last router CTA on exit) across layers
/// so XLA emits at most ONE 4-byte initialization for the entire model instead of one copy per layer.
pub fn fusedDecodeMoeAndSharedExpertWithRouterAndCounter(
    x: Tensor,
    router_weight: Tensor,
    top_k: usize,
    routed_gate_up: nn.Linear,
    routed_down: nn.Linear,
    shared_gate_up_weight: Tensor,
    shared_gate_up_interleaved: bool,
    shared_down_weight: Tensor,
    shared_gate_weight: Tensor,
    mesh: *const zml.Mesh,
    comptime mesh_axis: @EnumLiteral(),
    counter_in_: ?Tensor,
) struct { Tensor, ?Tensor } {
    const wave_sz = currentWaveSize();
    const can_fuse_topk = @rem(x.dim(1), @as(i64, wave_sz) * 8) == 0 and top_k <= 16 and
        (std.math.divCeil(i64, router_weight.dim(0), wave_sz) catch unreachable) <= 16;

    const num_shards: i64 = @intCast(mesh.numPartitionsForLogicalAxis(mesh_axis));
    const local_r_n_half = @divExact(routed_gate_up.weight.dim(1), 2 * num_shards);
    const local_s_n_half = @divExact(shared_gate_up_weight.dim(0), 2 * num_shards);
    const can_megakernel = can_fuse_topk and
        (wave_sz == 32 or wave_sz == 64) and
        x.dim(0) == 1 and
        @rem(x.dim(1), @as(i64, wave_sz) * 16) == 0 and
        @rem(local_r_n_half, 256) == 0 and
        @rem(local_s_n_half, 256) == 0 and
        @rem(routed_down.weight.dim(1), 128) == 0;

    const out_shape = x.shape().withPartitioning(mesh, zml.Sharding.Partitioning.replicated(x.rank()));
    const sharded_dout: zml.Sharding.Partitioning.Logical = .parse(.{ .dout = mesh_axis });

    if (can_megakernel) {
        const ctrl_shape = Shape.init(.{ .b = x.dim(0), .c = 4 }, .i32)
            .withPartitioning(mesh, zml.Sharding.Partitioning.replicated(2));
        const ctrl_in = counter_in_ orelse Tensor.zeroes(Shape.init(.{ .b = x.dim(0), .c = 4 }, .i32))
            .withPartitioning(mesh, zml.Sharding.Partitioning.replicated(2));
        const LocalCall = struct {
            x: Tensor,
            router_w: Tensor,
            r_gu_w: Tensor,
            r_gu_s: Tensor,
            r_dn_w: Tensor,
            r_dn_s: Tensor,
            s_gu_w: Tensor,
            s_dn_w: Tensor,
            s_gate_w: Tensor,
            ctrl: Tensor,
            top_k: usize,
            interleaved: bool,

            fn forward(a: @This(), _: struct { Shape, Shape }) struct { Tensor, Tensor } {
                const res = fusedDecodeMoeMegakernelLocal(
                    a.x,
                    a.router_w,
                    a.r_gu_w,
                    a.r_gu_s,
                    a.r_dn_w,
                    a.r_dn_s,
                    a.s_gu_w,
                    a.s_dn_w,
                    a.s_gate_w,
                    a.top_k,
                    a.interleaved,
                    a.ctrl,
                );
                return .{ res.out, res.ctrl };
            }
        };
        const combined_partial, const ctrl_out = zml.ops.manualComputation(
            LocalCall.forward,
            .{
                .x = x,
                .router_w = router_weight,
                .r_gu_w = routed_gate_up.weight,
                .r_gu_s = routed_gate_up.quantizationScales().?,
                .r_dn_w = routed_down.weight,
                .r_dn_s = routed_down.quantizationScales().?,
                .s_gu_w = shared_gate_up_weight,
                .s_dn_w = shared_down_weight,
                .s_gate_w = shared_gate_weight,
                .ctrl = ctrl_in,
                .top_k = top_k,
                .interleaved = shared_gate_up_interleaved,
            },
            .{ out_shape, ctrl_shape },
            mesh,
            .{
                .in_specs = .{
                    .x = .replicated,
                    .router_w = .replicated,
                    .r_gu_w = sharded_dout,
                    .r_gu_s = sharded_dout,
                    .r_dn_w = sharded_dout,
                    .r_dn_s = sharded_dout,
                    .s_gu_w = sharded_dout,
                    .s_dn_w = sharded_dout,
                    .s_gate_w = .replicated,
                    .ctrl = .replicated,
                },
                .out_specs = .{ .replicated, .replicated },
            },
        );
        const ReduceCall = struct {
            partial: Tensor,
            mesh: *const zml.Mesh,
            fn forward(a: @This(), _: Shape) Tensor {
                return zml.ops.allReduceOnAxis(a.partial, Tensor.add, a.mesh, mesh_axis);
            }
        };
        const out = zml.ops.manualComputation(
            ReduceCall.forward,
            .{ .partial = combined_partial, .mesh = mesh },
            out_shape,
            mesh,
            .{
                .in_specs = .{ .partial = .replicated },
                .out_specs = .replicated,
            },
        );
        return .{ out, ctrl_out };
    }

    if (can_fuse_topk) {
        const counter_shape = Shape.init(.{ .b = x.dim(0) }, .i32)
            .withPartitioning(mesh, zml.Sharding.Partitioning.replicated(1));
        const counter_in = counter_in_ orelse Tensor.zeroes(Shape.init(.{ .b = x.dim(0) }, .i32))
            .withPartitioning(mesh, zml.Sharding.Partitioning.replicated(1));
        const LocalCall = struct {
            x: Tensor,
            router_w: Tensor,
            r_gu_w: Tensor,
            r_gu_s: Tensor,
            r_dn_w: Tensor,
            r_dn_s: Tensor,
            s_gu_w: Tensor,
            s_dn_w: Tensor,
            s_gate_w: Tensor,
            counter: Tensor,
            top_k: usize,
            interleaved: bool,

            fn forward(a: @This(), _: struct { Shape, Shape }) struct { Tensor, Tensor } {
                const r = fusedRouterAndSharedGateUpTopKWithCounter(
                    a.x,
                    a.router_w,
                    a.s_gu_w,
                    a.s_gate_w,
                    a.top_k,
                    a.interleaved,
                    a.counter,
                );
                const r_mid = fusedMoeGemvGateUpSwigluLocal(a.x, a.r_gu_w, a.r_gu_s, r.ids);
                const combined_partial = fusedMoeAndSharedDownCombineLocal(
                    r_mid,
                    a.r_dn_w,
                    a.r_dn_s,
                    r.ids,
                    r.scores,
                    r.shared_mid,
                    a.s_dn_w,
                    r.shared_gate,
                );
                return .{ combined_partial, r.counter };
            }
        };
        const combined_partial, const counter_out = zml.ops.manualComputation(
            LocalCall.forward,
            .{
                .x = x,
                .router_w = router_weight,
                .r_gu_w = routed_gate_up.weight,
                .r_gu_s = routed_gate_up.quantizationScales().?,
                .r_dn_w = routed_down.weight,
                .r_dn_s = routed_down.quantizationScales().?,
                .s_gu_w = shared_gate_up_weight,
                .s_dn_w = shared_down_weight,
                .s_gate_w = shared_gate_weight,
                .counter = counter_in,
                .top_k = top_k,
                .interleaved = shared_gate_up_interleaved,
            },
            .{ out_shape, counter_shape },
            mesh,
            .{
                .in_specs = .{
                    .x = .replicated,
                    .router_w = .replicated,
                    .r_gu_w = sharded_dout,
                    .r_gu_s = sharded_dout,
                    .r_dn_w = sharded_dout,
                    .r_dn_s = sharded_dout,
                    .s_gu_w = sharded_dout,
                    .s_dn_w = sharded_dout,
                    .s_gate_w = .replicated,
                    .counter = .replicated,
                },
                .out_specs = .{ .replicated, .replicated },
            },
        );
        const ReduceCall = struct {
            partial: Tensor,
            mesh: *const zml.Mesh,
            fn forward(a: @This(), _: Shape) Tensor {
                return zml.ops.allReduceOnAxis(a.partial, Tensor.add, a.mesh, mesh_axis);
            }
        };
        const out = zml.ops.manualComputation(
            ReduceCall.forward,
            .{ .partial = combined_partial, .mesh = mesh },
            out_shape,
            mesh,
            .{
                .in_specs = .{ .partial = .replicated },
                .out_specs = .replicated,
            },
        );
        return .{ out, counter_out };
    }

    const Call = struct {
        x: Tensor,
        router_w: Tensor,
        r_gu_w: Tensor,
        r_gu_s: Tensor,
        r_dn_w: Tensor,
        r_dn_s: Tensor,
        s_gu_w: Tensor,
        s_dn_w: Tensor,
        s_gate_w: Tensor,
        top_k: usize,
        interleaved: bool,
        mesh: *const zml.Mesh,

        fn forward(a: @This(), _: Shape) Tensor {
            const rs = fusedRouterAndSharedGateUpLocal(a.x, a.router_w, a.s_gu_w, a.s_gate_w, a.interleaved);
            const routing_weights, const topk_ids = routerTopKSoftmax(rs.router_logits, a.top_k);
            const r_mid = fusedMoeGemvGateUpSwigluLocal(a.x, a.r_gu_w, a.r_gu_s, topk_ids);
            const combined_partial = fusedMoeAndSharedDownCombineLocal(
                r_mid,
                a.r_dn_w,
                a.r_dn_s,
                topk_ids,
                routing_weights,
                rs.shared_mid,
                a.s_dn_w,
                rs.shared_gate,
            );
            return zml.ops.allReduceOnAxis(combined_partial, Tensor.add, a.mesh, mesh_axis);
        }
    };

    const out = zml.ops.manualComputation(
        Call.forward,
        .{
            .x = x,
            .router_w = router_weight,
            .r_gu_w = routed_gate_up.weight,
            .r_gu_s = routed_gate_up.quantizationScales().?,
            .r_dn_w = routed_down.weight,
            .r_dn_s = routed_down.quantizationScales().?,
            .s_gu_w = shared_gate_up_weight,
            .s_dn_w = shared_down_weight,
            .s_gate_w = shared_gate_weight,
            .top_k = top_k,
            .interleaved = shared_gate_up_interleaved,
            .mesh = mesh,
        },
        out_shape,
        mesh,
        .{
            .in_specs = .{
                .x = .replicated,
                .router_w = .replicated,
                .r_gu_w = sharded_dout,
                .r_gu_s = sharded_dout,
                .r_dn_w = sharded_dout,
                .r_dn_s = sharded_dout,
                .s_gu_w = sharded_dout,
                .s_dn_w = sharded_dout,
                .s_gate_w = .replicated,
            },
            .out_specs = .replicated,
        },
    );
    return .{ out, counter_in_ };
}

pub fn fusedDecodeMoeAndSharedExpertWithRouter(
    x: Tensor,
    router_weight: Tensor,
    top_k: usize,
    routed_gate_up: nn.Linear,
    routed_down: nn.Linear,
    shared_gate_up_weight: Tensor,
    shared_gate_up_interleaved: bool,
    shared_down_weight: Tensor,
    shared_gate_weight: Tensor,
    mesh: *const zml.Mesh,
    comptime mesh_axis: @EnumLiteral(),
) Tensor {
    const out, _ = fusedDecodeMoeAndSharedExpertWithRouterAndCounter(
        x,
        router_weight,
        top_k,
        routed_gate_up,
        routed_down,
        shared_gate_up_weight,
        shared_gate_up_interleaved,
        shared_down_weight,
        shared_gate_weight,
        mesh,
        mesh_axis,
        null,
    );
    return out;
}

/// Fused decode FP8-block128 routed MoE + BF16 shared expert with externally supplied routing.
pub fn fusedDecodeMoeAndSharedExpert(
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    routed_gate_up: nn.Linear,
    routed_down: nn.Linear,
    shared_gate_up_weight: Tensor,
    shared_gate_up_interleaved: bool,
    shared_down_weight: Tensor,
    shared_gate_weight: Tensor,
    mesh: *const zml.Mesh,
    comptime mesh_axis: @EnumLiteral(),
) Tensor {
    const Call = struct {
        x: Tensor,
        ids: Tensor,
        weights: Tensor,
        r_gu_w: Tensor,
        r_gu_s: Tensor,
        r_dn_w: Tensor,
        r_dn_s: Tensor,
        s_gu_w: Tensor,
        s_dn_w: Tensor,
        s_gate_w: Tensor,
        interleaved: bool,
        mesh: *const zml.Mesh,

        fn forward(a: @This(), _: Shape) Tensor {
            const num_tokens = a.x.dim(0);
            const k_in = a.x.dim(1);
            const s_n_half = @divExact(a.s_gu_w.dim(0), 2);
            const wave_sz = currentWaveSize();
            const waves_per_row: i64 = if (@rem(k_in, @as(i64, wave_sz) * 8 * 4) == 0) 4 else 2;

            const r_mid = fusedMoeGemvGateUpSwigluLocal(a.x, a.r_gu_w, a.r_gu_s, a.ids);
            const s_gu = decode_moe.FusedSharedGateUpSwiglu.Kernel.call(
                .{ .x = a.x, .w_gu = a.s_gu_w, .w_gate = a.s_gate_w },
                .{
                    .mid = Shape.init(.{ .b = num_tokens, .mid = s_n_half }, .bf16),
                    .gate_out = Shape.init(.{ .b = num_tokens }, .f32),
                },
                .{
                    .cfg = .{
                        .s_n_half = s_n_half,
                        .k = k_in,
                        .interleaved = a.interleaved,
                        .waves_per_row = waves_per_row,
                        .wave_size = wave_sz,
                        .use_fdot2 = currentHasDot2Bf16(),
                    },
                    .grid = .{ @intCast(s_n_half + 1), @intCast(num_tokens), 1 },
                    .threads = @intCast(waves_per_row * wave_sz),
                },
            );
            const combined_partial = fusedMoeAndSharedDownCombineLocal(
                r_mid,
                a.r_dn_w,
                a.r_dn_s,
                a.ids,
                a.weights,
                s_gu.mid,
                a.s_dn_w,
                s_gu.gate_out,
            );
            return zml.ops.allReduceOnAxis(combined_partial, Tensor.add, a.mesh, mesh_axis);
        }
    };

    const out_shape = x.shape().withPartitioning(mesh, zml.Sharding.Partitioning.replicated(x.rank()));
    const sharded_dout: zml.Sharding.Partitioning.Logical = .parse(.{ .dout = mesh_axis });
    return zml.ops.manualComputation(
        Call.forward,
        .{
            .x = x,
            .ids = topk_ids,
            .weights = topk_weights,
            .r_gu_w = routed_gate_up.weight,
            .r_gu_s = routed_gate_up.quantizationScales().?,
            .r_dn_w = routed_down.weight,
            .r_dn_s = routed_down.quantizationScales().?,
            .s_gu_w = shared_gate_up_weight,
            .s_dn_w = shared_down_weight,
            .s_gate_w = shared_gate_weight,
            .interleaved = shared_gate_up_interleaved,
            .mesh = mesh,
        },
        out_shape,
        mesh,
        .{
            .in_specs = .{
                .x = .replicated,
                .ids = .replicated,
                .weights = .replicated,
                .r_gu_w = sharded_dout,
                .r_gu_s = sharded_dout,
                .r_dn_w = sharded_dout,
                .r_dn_s = sharded_dout,
                .s_gu_w = sharded_dout,
                .s_dn_w = sharded_dout,
                .s_gate_w = .replicated,
            },
            .out_specs = .replicated,
        },
    );
}

// =============================================================================
// Config / validation helpers
// =============================================================================

const LaunchConfig = struct {
    block_size_m: usize,
    block_size_n: usize,
    block_size_k: usize,
    group_size_m: usize,
    num_warps: i32,
    num_stages: i32,
};

const launch_configs = [_]struct { tokens: i64, config: LaunchConfig }{
    .{ .tokens = 1, .config = .{ .block_size_m = 16, .block_size_n = 32, .block_size_k = 64, .group_size_m = 1, .num_warps = 4, .num_stages = 4 } },
    .{ .tokens = 2, .config = .{ .block_size_m = 16, .block_size_n = 32, .block_size_k = 64, .group_size_m = 1, .num_warps = 4, .num_stages = 4 } },
    .{ .tokens = 4, .config = .{ .block_size_m = 16, .block_size_n = 32, .block_size_k = 64, .group_size_m = 1, .num_warps = 4, .num_stages = 3 } },
    .{ .tokens = 8, .config = .{ .block_size_m = 16, .block_size_n = 128, .block_size_k = 128, .group_size_m = 1, .num_warps = 8, .num_stages = 3 } },
    .{ .tokens = 16, .config = .{ .block_size_m = 16, .block_size_n = 64, .block_size_k = 64, .group_size_m = 64, .num_warps = 4, .num_stages = 5 } },
    .{ .tokens = 24, .config = .{ .block_size_m = 16, .block_size_n = 64, .block_size_k = 128, .group_size_m = 1, .num_warps = 8, .num_stages = 2 } },
    .{ .tokens = 32, .config = .{ .block_size_m = 16, .block_size_n = 32, .block_size_k = 128, .group_size_m = 1, .num_warps = 4, .num_stages = 2 } },
    .{ .tokens = 48, .config = .{ .block_size_m = 16, .block_size_n = 32, .block_size_k = 128, .group_size_m = 64, .num_warps = 4, .num_stages = 2 } },
    .{ .tokens = 64, .config = .{ .block_size_m = 16, .block_size_n = 64, .block_size_k = 128, .group_size_m = 1, .num_warps = 4, .num_stages = 2 } },
    .{ .tokens = 96, .config = .{ .block_size_m = 16, .block_size_n = 128, .block_size_k = 128, .group_size_m = 1, .num_warps = 8, .num_stages = 3 } },
    .{ .tokens = 128, .config = .{ .block_size_m = 16, .block_size_n = 256, .block_size_k = 128, .group_size_m = 1, .num_warps = 8, .num_stages = 2 } },
    .{ .tokens = 256, .config = .{ .block_size_m = 16, .block_size_n = 256, .block_size_k = 128, .group_size_m = 1, .num_warps = 8, .num_stages = 2 } },
    .{ .tokens = 512, .config = .{ .block_size_m = 32, .block_size_n = 128, .block_size_k = 128, .group_size_m = 1, .num_warps = 8, .num_stages = 3 } },
    .{ .tokens = 1024, .config = .{ .block_size_m = 64, .block_size_n = 128, .block_size_k = 64, .group_size_m = 1, .num_warps = 4, .num_stages = 3 } },
    .{ .tokens = 1536, .config = .{ .block_size_m = 64, .block_size_n = 128, .block_size_k = 64, .group_size_m = 1, .num_warps = 4, .num_stages = 3 } },
    .{ .tokens = 2048, .config = .{ .block_size_m = 128, .block_size_n = 128, .block_size_k = 64, .group_size_m = 16, .num_warps = 8, .num_stages = 3 } },
    .{ .tokens = 3072, .config = .{ .block_size_m = 128, .block_size_n = 256, .block_size_k = 64, .group_size_m = 1, .num_warps = 8, .num_stages = 4 } },
    .{ .tokens = 4096, .config = .{ .block_size_m = 128, .block_size_n = 256, .block_size_k = 64, .group_size_m = 16, .num_warps = 8, .num_stages = 4 } },
};

fn launchConfigForTokens(num_tokens: i64) LaunchConfig {
    var best = launch_configs[0];
    for (launch_configs[1..]) |candidate| {
        // The table is ascending, so ties retain the smaller token bucket.
        if (@abs(candidate.tokens - num_tokens) < @abs(best.tokens - num_tokens)) {
            best = candidate;
        }
    }
    return best.config;
}

test "RoundMxfp8 rounds to E4M3 over power-of-two block scales" {
    const platform = zml.testing.env();
    if (platform.target != .rocm) return error.SkipZigTest;
    const Local = struct {
        fn forward(x: Tensor) [2]Tensor {
            const blocks = x.convert(.f32).splitAxis(.in, .{ .block = -1, .value = 32 });
            const scales = quantization.ceilPowerOfTwo(blocks.abs().max(.value).maximum(.scalar(1e-10, .f32)).scale(1.0 / 448.0));
            const values = blocks.div(scales.broad(blocks.shape())).convert(.f8e4m3fn).convert(.f32);
            const expected = values.mul(scales.broad(values.shape())).merge(.{ .in = .{ .block, .value } }).convert(.bf16);
            return .{ expected, fly.RoundMxfp8.call(x) };
        }
    };
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    // Magnitudes vary by row and within blocks, reaching E4M3 subnormals.
    const x: Tensor = .init(.{ .t = 13, .in = 2304 }, .bf16);
    var host = try zml.Slice.alloc(allocator, x.shape());
    defer host.free(allocator);
    for (host.items(zml.floats.BFloat16), 0..) |*value, i| {
        const row: i32 = @intCast(i / 2304);
        const pattern: f32 = @floatFromInt(@as(i32, @intCast((i * 37 + i / 7) % 97)) - 48);
        const spread = std.math.pow(f32, 2, @floatFromInt(@mod(@as(i32, @intCast(i)), 13) - 6));
        value.* = .fromF32(pattern * spread * std.math.pow(f32, 2, @floatFromInt(@mod(row * 5, 11) - 5)));
    }
    var input = try zml.Buffer.fromSlice(io, platform, host);
    defer input.deinit();
    var exe = try platform.compileFn(allocator, io, Local.forward, .{x}, .{});
    defer exe.deinit();
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var outputs: [2]zml.Buffer = undefined;
    runner.run(io, .{input}, .{&outputs}, .{ .wait = true });
    defer for (&outputs) |*output| output.deinit();
    try zml.testing.expectClose(io, outputs[0], outputs[1], .{ .absolute_tolerance = 0, .relative_tolerance = 0, .minimum_close_fraction = 1 });
}

test "RoundNvfp4 matches quantizeNvfp4Rows" {
    const platform = zml.testing.env();
    if (platform.target != .rocm) return error.SkipZigTest;
    const Outputs = struct { bf16: Tensor, f16: Tensor, reference: Tensor };
    const Local = struct {
        fn forward(x: Tensor, strategy: quantization.Nvfp4QuantizationStrategy) Outputs {
            const quantized = quantization.quantizeNvfp4Rows(x.convert(.f32), .in, strategy);
            const normalized, const row_scales = fly.RoundNvfp4.call(x, strategy, .f16);
            return .{
                .bf16 = fly.RoundNvfp4.call(x, strategy, .bf16)[0],
                .f16 = normalized.convert(.f32).mul(row_scales.?.withTags(.{.t}).broad(normalized.shape().withDtype(.f32))).convert(.bf16),
                .reference = quantization.dequantizeNvfp4(quantized, .in).convert(.bf16),
            };
        }
    };
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    // Rows of 144 blocks leave part of each 256-thread block idle; magnitudes vary by row.
    const x: Tensor = .init(.{ .t = 13, .in = 2304 }, .bf16);
    var host = try zml.Slice.alloc(allocator, x.shape());
    defer host.free(allocator);
    for (host.items(zml.floats.BFloat16), 0..) |*value, i| {
        const row: i32 = @intCast(i / 2304);
        const pattern: f32 = @floatFromInt(@as(i32, @intCast((i * 37 + i / 7) % 97)) - 48);
        value.* = .fromF32(pattern / 16 * std.math.pow(f32, 2, @floatFromInt(@mod(row * 5, 11) - 5)));
    }
    var input = try zml.Buffer.fromSlice(io, platform, host);
    defer input.deinit();
    for ([_]quantization.Nvfp4QuantizationStrategy{ .largest_maps_to_six, .best_of_four_or_six }) |strategy| {
        var exe = try platform.compileFn(allocator, io, Local.forward, .{ x, strategy }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outputs: zml.Bufferized(Outputs) = undefined;
        runner.run(io, .{input}, .{&outputs}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Outputs, &outputs);
        const exact: zml.testing.CompareOpts = .{ .absolute_tolerance = 0, .relative_tolerance = 0, .minimum_close_fraction = 1 };
        try zml.testing.expectClose(io, outputs.reference, outputs.bf16, exact);
        try zml.testing.expectClose(io, outputs.reference, outputs.f16, exact);
    }
}

test "Phase 1 FlyDSL GEMV, HC, and FusedRmsNormGated match Triton on ROCm" {
    const platform = zml.testing.env();
    if (platform.target != .rocm) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const fillBf16 = struct {
        fn run(slice: zml.Slice, seed: u64, scale: f32) void {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (slice.items(zml.floats.BFloat16)) |*v| {
                v.* = .fromF32((rng.float(f32) * 2.0 - 1.0) * scale);
            }
        }
    }.run;

    const tol: zml.testing.CompareOpts = .{ .absolute_tolerance = 2e-2, .relative_tolerance = 2e-2, .minimum_close_fraction = 0.995 };

    // 1. bf16Gemv ([1, 2048] x [6176, 2048])
    {
        const Mod = struct {
            fn forward(x: Tensor, w: Tensor) [2]Tensor {
                return .{ triton.bf16Gemv(x, w), bf16Gemv(x, w) };
            }
        };
        const sx = Shape.init(.{ .b = 1, .d = 2048 }, .bf16);
        const sw = Shape.init(.{ .dout = 6176, .d = 2048 }, .bf16);
        var hx = try zml.Slice.alloc(allocator, sx);
        defer hx.free(allocator);
        var hw = try zml.Slice.alloc(allocator, sw);
        defer hw.free(allocator);
        fillBf16(hx, 11, 0.25);
        fillBf16(hw, 12, 0.125);
        var bx = try zml.Buffer.fromSlice(io, platform, hx);
        defer bx.deinit();
        var bw = try zml.Buffer.fromSlice(io, platform, hw);
        defer bw.deinit();
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ Tensor.init(sx, .bf16), Tensor.init(sw, .bf16) }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [2]zml.Buffer = undefined;
        runner.run(io, .{ bx, bw }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
    }

    // 2. bf16GemvGated ([1, 2048] x [2048, 2048] + gate)
    {
        const Mod = struct {
            fn forward(x: Tensor, gate: Tensor, w: Tensor) [2]Tensor {
                const ref = x.convert(.f32).mul(gate.convert(.f32).sigmoid()).convert(.bf16).dot(w, .d);
                return .{ ref, bf16GemvGated(x, gate, w) };
            }
        };
        const sx = Shape.init(.{ .b = 1, .d = 2048 }, .bf16);
        const sw = Shape.init(.{ .dout = 2048, .d = 2048 }, .bf16);
        var hx = try zml.Slice.alloc(allocator, sx);
        defer hx.free(allocator);
        var hg = try zml.Slice.alloc(allocator, sx);
        defer hg.free(allocator);
        var hw = try zml.Slice.alloc(allocator, sw);
        defer hw.free(allocator);
        fillBf16(hx, 21, 0.5);
        fillBf16(hg, 22, 1.0);
        fillBf16(hw, 23, 0.125);
        var bx = try zml.Buffer.fromSlice(io, platform, hx);
        defer bx.deinit();
        var bg = try zml.Buffer.fromSlice(io, platform, hg);
        defer bg.deinit();
        var bw = try zml.Buffer.fromSlice(io, platform, hw);
        defer bw.deinit();
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ Tensor.init(sx, .bf16), Tensor.init(sx, .bf16), Tensor.init(sw, .bf16) }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [2]zml.Buffer = undefined;
        runner.run(io, .{ bx, bg, bw }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
    }

    // 3. hcCombineNorm ([1, 8192], hc=4, d=2048)
    {
        const Mod = struct {
            fn forward(res: Tensor, val: Tensor, inj: Tensor, wt: Tensor) [4]Tensor {
                const tc, const tn = triton.hcCombineNorm(res, val, inj, wt, 4, 1e-6);
                const fc, const fn_ = hcCombineNorm(res, val, inj, wt, 4, 1e-6);
                return .{ tc, fc, tn, fn_ };
            }
        };
        const sr = Shape.init(.{ .b = 1, .d = 8192 }, .bf16);
        const sv = Shape.init(.{ .b = 1, .d = 2048 }, .bf16);
        const si = Shape.init(.{ .b = 1, .hc = 4 }, .bf16);
        const sw = Shape.init(.{ .d = 8192 }, .bf16);
        var hr = try zml.Slice.alloc(allocator, sr);
        defer hr.free(allocator);
        var hv = try zml.Slice.alloc(allocator, sv);
        defer hv.free(allocator);
        var hi = try zml.Slice.alloc(allocator, si);
        defer hi.free(allocator);
        var hw = try zml.Slice.alloc(allocator, sw);
        defer hw.free(allocator);
        fillBf16(hr, 31, 0.5);
        fillBf16(hv, 32, 0.5);
        fillBf16(hi, 33, 1.0);
        fillBf16(hw, 34, 0.25);
        var br = try zml.Buffer.fromSlice(io, platform, hr);
        defer br.deinit();
        var bv = try zml.Buffer.fromSlice(io, platform, hv);
        defer bv.deinit();
        var bi = try zml.Buffer.fromSlice(io, platform, hi);
        defer bi.deinit();
        var bw = try zml.Buffer.fromSlice(io, platform, hw);
        defer bw.deinit();
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ Tensor.init(sr, .bf16), Tensor.init(sv, .bf16), Tensor.init(si, .bf16), Tensor.init(sw, .bf16) }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [4]zml.Buffer = undefined;
        runner.run(io, .{ br, bv, bi, bw }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
        try zml.testing.expectClose(io, outs[2], outs[3], tol);
    }

    // 4. hcDownInjectAct ([1, 8192] x [260, 8192])
    {
        const Mod = struct {
            fn forward(norm: Tensor, w: Tensor) [4]Tensor {
                const tl, const ti = triton.hcDownInjectAct(norm, w, 256, 4, true);
                const fl, const fi = hcDownInjectAct(norm, w, 256, 4, true);
                return .{ tl, fl, ti, fi };
            }
        };
        const sn = Shape.init(.{ .b = 1, .d = 8192 }, .bf16);
        const sw = Shape.init(.{ .dout = 260, .d = 8192 }, .bf16);
        var hn = try zml.Slice.alloc(allocator, sn);
        defer hn.free(allocator);
        var hw = try zml.Slice.alloc(allocator, sw);
        defer hw.free(allocator);
        fillBf16(hn, 41, 0.25);
        fillBf16(hw, 42, 0.0625);
        var bn = try zml.Buffer.fromSlice(io, platform, hn);
        defer bn.deinit();
        var bw = try zml.Buffer.fromSlice(io, platform, hw);
        defer bw.deinit();
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ Tensor.init(sn, .bf16), Tensor.init(sw, .bf16) }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [4]zml.Buffer = undefined;
        runner.run(io, .{ bn, bw }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
        try zml.testing.expectClose(io, outs[2], outs[3], tol);
    }

    // 5. hcUpGateMix ([1, 256], [8192, 256], [1, 8192])
    {
        const Mod = struct {
            fn forward(lr: Tensor, w: Tensor, norm: Tensor) [2]Tensor {
                return .{ triton.hcUpGateMix(lr, w, norm, 4), hcUpGateMix(lr, w, norm, 4) };
            }
        };
        const sl = Shape.init(.{ .b = 1, .rank = 256 }, .bf16);
        const sw = Shape.init(.{ .d = 8192, .rank = 256 }, .bf16);
        const sn = Shape.init(.{ .b = 1, .d = 8192 }, .bf16);
        var hl = try zml.Slice.alloc(allocator, sl);
        defer hl.free(allocator);
        var hw = try zml.Slice.alloc(allocator, sw);
        defer hw.free(allocator);
        var hn = try zml.Slice.alloc(allocator, sn);
        defer hn.free(allocator);
        fillBf16(hl, 51, 0.5);
        fillBf16(hw, 52, 0.25);
        fillBf16(hn, 53, 0.5);
        var bl = try zml.Buffer.fromSlice(io, platform, hl);
        defer bl.deinit();
        var bw = try zml.Buffer.fromSlice(io, platform, hw);
        defer bw.deinit();
        var bn = try zml.Buffer.fromSlice(io, platform, hn);
        defer bn.deinit();
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ Tensor.init(sl, .bf16), Tensor.init(sw, .bf16), Tensor.init(sn, .bf16) }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [2]zml.Buffer = undefined;
        runner.run(io, .{ bl, bw, bn }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
    }

    // 6. fusedRmsNormGatedLocal (contiguous [4, 16, 128] + packed qkvzab [1, 6176])
    {
        const Mod = struct {
            fn forward(x: Tensor, gate: Tensor, wt: Tensor) [2]Tensor {
                const xf = x.convert(.f32);
                const rms = xf.mul(xf).mean(.v).addConstant(1e-6).rsqrt();
                const ref = xf.mul(rms).mul(wt.convert(.f32).broad(xf.shape())).mul(gate.convert(.f32).silu()).convert(.bf16);
                return .{ ref, fusedRmsNormGatedLocal(x, gate, wt, 1e-6, true) };
            }
        };
        const sx = Shape.init(.{ .b = 4, .h = 16, .v = 128 }, .bf16);
        const sw = Shape.init(.{ .v = 128 }, .bf16);
        var hx = try zml.Slice.alloc(allocator, sx);
        defer hx.free(allocator);
        var hg = try zml.Slice.alloc(allocator, sx);
        defer hg.free(allocator);
        var hw = try zml.Slice.alloc(allocator, sw);
        defer hw.free(allocator);
        fillBf16(hx, 61, 0.5);
        fillBf16(hg, 62, 1.0);
        fillBf16(hw, 63, 0.5);
        var bx = try zml.Buffer.fromSlice(io, platform, hx);
        defer bx.deinit();
        var bg = try zml.Buffer.fromSlice(io, platform, hg);
        defer bg.deinit();
        var bw = try zml.Buffer.fromSlice(io, platform, hw);
        defer bw.deinit();
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{ Tensor.init(sx, .bf16), Tensor.init(sx, .bf16), Tensor.init(sw, .bf16) }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [2]zml.Buffer = undefined;
        runner.run(io, .{ bx, bg, bw }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
    }
}

test "Phase 2 FlyDSL decode MoE, router, and FP8 block-128 WMMA prefill match Triton on gfx1201" {
    const platform = zml.testing.env();
    if (!zml.kernel.fly.isRdna4(platform)) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const fillBf16 = struct {
        fn run(slice: zml.Slice, seed: u64, scale: f32) void {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (slice.items(zml.floats.BFloat16)) |*v| v.* = .fromF32((rng.float(f32) * 2.0 - 1.0) * scale);
        }
    }.run;
    const fillFp8 = struct {
        fn run(slice: zml.Slice, seed: u64, scale: f32) void {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (slice.items(zml.floats.Float8E4M3FN)) |*v| v.* = .fromF32((rng.float(f32) * 2.0 - 1.0) * scale);
        }
    }.run;
    const fillF32 = struct {
        fn run(slice: zml.Slice, seed: u64, lo: f32, hi: f32) void {
            var prng = std.Random.DefaultPrng.init(seed);
            const rng = prng.random();
            for (slice.items(f32)) |*v| v.* = lo + rng.float(f32) * (hi - lo);
        }
    }.run;

    const tol: zml.testing.CompareOpts = .{ .absolute_tolerance = 3e-2, .relative_tolerance = 3e-2, .minimum_close_fraction = 0.99 };

    // 1. RouterTopKSoftmax ([4, 256] -> topk=8)
    {
        const Mod = struct {
            fn forward(logits: Tensor) [4]Tensor {
                const ts, const ti = triton.routerTopKSoftmax(logits, 8);
                const fs, const fi = routerTopKSoftmax(logits, 8);
                return .{ ts, fs, ti.convert(.f32), fi.convert(.f32) };
            }
        };
        const sl = Shape.init(.{ .b = 4, .expert = 256 }, .f32);
        var hl = try zml.Slice.alloc(allocator, sl);
        defer hl.free(allocator);
        fillF32(hl, 101, -3.0, 3.0);
        var bl = try zml.Buffer.fromSlice(io, platform, hl);
        defer bl.deinit();
        var exe = try platform.compileFn(allocator, io, Mod.forward, .{Tensor.init(sl, .f32)}, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [4]zml.Buffer = undefined;
        runner.run(io, .{bl}, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], .{ .absolute_tolerance = 1e-4, .relative_tolerance = 1e-4, .minimum_close_fraction = 1.0 });
        try zml.testing.expectClose(io, outs[2], outs[3], .{ .absolute_tolerance = 0, .relative_tolerance = 0, .minimum_close_fraction = 1.0 });
    }

    // 2. Full decode MoE + SharedExpert + Router pipeline (local unsharded)
    {
        const E = 32;
        const K = 2048;
        const N_HALF = 256;
        const N_OUT = 2048;
        const TOP_K = 8;

        const Mod = struct {
            fn forward(
                x: Tensor,
                w_router: Tensor,
                w_sgu: Tensor,
                w_sgate: Tensor,
                w_rgu: Tensor,
                s_rgu: Tensor,
                w_rdn: Tensor,
                s_rdn: Tensor,
                w_sdn: Tensor,
            ) [2]Tensor {
                // Triton reference path
                const trs = triton.kernels.FusedRouterAndSharedGateUp.Kernel.call(
                    .{ .x_ptr = x, .w_router_ptr = w_router, .w_gu_ptr = w_sgu, .w_gate_ptr = w_sgate },
                    .{
                        .router_logits = Shape.init(.{ .b = 1, .expert = E }, .f32),
                        .shared_mid = Shape.init(.{ .b = 1, .mid = N_HALF }, .bf16),
                        .shared_gate = Shape.init(.{ .b = 1 }, .f32),
                    },
                    .{
                        .cfg = .{ .num_experts = E, .s_n_half = N_HALF, .k = K, .block_k = 1024, .interleaved = true },
                        .grid = .{ E + N_HALF + 1, 1, 1 },
                        .num_warps = 2,
                        .num_stages = 1,
                    },
                );
                const trw, const tids = triton.routerTopKSoftmax(trs.router_logits, TOP_K);
                const tmid = triton.kernels.FusedMoeGemvGateUpSwiglu.Kernel.call(
                    .{ .x_ptr = x, .w_ptr = w_rgu, .ws_ptr = s_rgu, .topk_ids_ptr = tids },
                    .{ .out = Shape.init(.{ .token = 1, .topk = TOP_K, .mid = N_HALF }, .bf16) },
                    .{
                        .cfg = .{ .n_half = N_HALF, .k = K, .top_k = TOP_K, .block_n = 1, .block_k = 512, .weight_dtype = .f8e4m3fn, .scale_dtype = .f32 },
                        .grid = .{ N_HALF, TOP_K, 1 },
                        .num_warps = 1,
                        .num_stages = 1,
                    },
                ).out;
                const tout = triton.kernels.FusedMoeAndSharedDownCombine.Kernel.call(
                    .{ .mid_ptr = tmid, .w_ptr = w_rdn, .ws_ptr = s_rdn, .topk_ids_ptr = tids, .rw_ptr = trw, .s_mid_ptr = trs.shared_mid, .s_w_ptr = w_sdn, .s_gate_ptr = trs.shared_gate },
                    .{ .out = Shape.init(.{ .b = 1, .d = N_OUT }, .bf16) },
                    .{
                        .cfg = .{ .n_out = N_OUT, .k_in = N_HALF, .s_k_in = N_HALF, .top_k = TOP_K, .block_n = 8, .weight_dtype = .f8e4m3fn, .scale_dtype = .f32, .routing_weight_dtype = .f32 },
                        .grid = .{ N_OUT / 8, 1, 1 },
                        .num_warps = 2,
                        .num_stages = 1,
                    },
                ).out;

                // FlyDSL path
                const frs = fusedRouterAndSharedGateUpLocal(x, w_router, w_sgu, w_sgate, true);
                const frw, const fids = routerTopKSoftmax(frs.router_logits, TOP_K);
                const fmid = fusedMoeGemvGateUpSwigluLocal(x, w_rgu, s_rgu, fids);
                const fout = fusedMoeAndSharedDownCombineLocal(fmid, w_rdn, s_rdn, fids, frw, frs.shared_mid, w_sdn, frs.shared_gate);
                return .{ tout, fout };
            }
        };

        const sx = Shape.init(.{ .b = 1, .d = K }, .bf16);
        const swr = Shape.init(.{ .expert = E, .d = K }, .bf16);
        const swsgu = Shape.init(.{ .dout = 2 * N_HALF, .d = K }, .bf16);
        const swsg = Shape.init(.{ .dout = 1, .d = K }, .bf16);
        const swrgu = Shape.init(.{ .expert = E, .dout = 2 * N_HALF, .d = K }, .f8e4m3fn);
        const ssrgu = Shape.init(.{ .expert = E, .sn = 2 * N_HALF / 128, .sk = K / 128 }, .f32);
        const swrdn = Shape.init(.{ .expert = E, .dout = N_OUT, .mid = N_HALF }, .f8e4m3fn);
        const ssrdn = Shape.init(.{ .expert = E, .sn = N_OUT / 128, .sk = N_HALF / 128 }, .f32);
        const swsdn = Shape.init(.{ .dout = N_OUT, .mid = N_HALF }, .bf16);

        var hx = try zml.Slice.alloc(allocator, sx);
        defer hx.free(allocator);
        var hwr = try zml.Slice.alloc(allocator, swr);
        defer hwr.free(allocator);
        var hwsgu = try zml.Slice.alloc(allocator, swsgu);
        defer hwsgu.free(allocator);
        var hwsg = try zml.Slice.alloc(allocator, swsg);
        defer hwsg.free(allocator);
        var hwrgu = try zml.Slice.alloc(allocator, swrgu);
        defer hwrgu.free(allocator);
        var hsrgu = try zml.Slice.alloc(allocator, ssrgu);
        defer hsrgu.free(allocator);
        var hwrdn = try zml.Slice.alloc(allocator, swrdn);
        defer hwrdn.free(allocator);
        var hsrdn = try zml.Slice.alloc(allocator, ssrdn);
        defer hsrdn.free(allocator);
        var hwsdn = try zml.Slice.alloc(allocator, swsdn);
        defer hwsdn.free(allocator);

        fillBf16(hx, 201, 0.25);
        fillBf16(hwr, 202, 0.25);
        fillBf16(hwsgu, 203, 0.125);
        fillBf16(hwsg, 204, 0.125);
        fillFp8(hwrgu, 205, 1.0);
        fillF32(hsrgu, 206, 0.05, 0.15);
        fillFp8(hwrdn, 207, 1.0);
        fillF32(hsrdn, 208, 0.05, 0.15);
        fillBf16(hwsdn, 209, 0.125);

        var bx = try zml.Buffer.fromSlice(io, platform, hx);
        defer bx.deinit();
        var bwr = try zml.Buffer.fromSlice(io, platform, hwr);
        defer bwr.deinit();
        var bwsgu = try zml.Buffer.fromSlice(io, platform, hwsgu);
        defer bwsgu.deinit();
        var bwsg = try zml.Buffer.fromSlice(io, platform, hwsg);
        defer bwsg.deinit();
        var bwrgu = try zml.Buffer.fromSlice(io, platform, hwrgu);
        defer bwrgu.deinit();
        var bsrgu = try zml.Buffer.fromSlice(io, platform, hsrgu);
        defer bsrgu.deinit();
        var bwrdn = try zml.Buffer.fromSlice(io, platform, hwrdn);
        defer bwrdn.deinit();
        var bsrdn = try zml.Buffer.fromSlice(io, platform, hsrdn);
        defer bsrdn.deinit();
        var bwsdn = try zml.Buffer.fromSlice(io, platform, hwsdn);
        defer bwsdn.deinit();

        var exe = try platform.compileFn(allocator, io, Mod.forward, .{
            Tensor.init(sx, .bf16),
            Tensor.init(swr, .bf16),
            Tensor.init(swsgu, .bf16),
            Tensor.init(swsg, .bf16),
            Tensor.init(swrgu, .f8e4m3fn),
            Tensor.init(ssrgu, .f32),
            Tensor.init(swrdn, .f8e4m3fn),
            Tensor.init(ssrdn, .f32),
            Tensor.init(swsdn, .bf16),
        }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [2]zml.Buffer = undefined;
        runner.run(io, .{ bx, bwr, bwsgu, bwsg, bwrgu, bsrgu, bwrdn, bsrdn, bwsdn }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
    }

    // 3. Prefill FP8 block-128 MoE (`fusedExperts` with Align + Sort + WMMA gate_up & down)
    {
        const T = 64;
        const E = 16;
        const K = 2048;
        const N_GU = 512;
        const N_DN = 2048;
        const TOP_K = 4;

        const Mod = struct {
            fn forward(x: Tensor, ids: Tensor, rw: Tensor, w_gu: Tensor, s_gu: Tensor, w_dn: Tensor, s_dn: Tensor) [2]Tensor {
                const gu_lin: nn.Linear = .{ .weight = w_gu, .tag = Shape.toTag(.d), .quantization = .{ .scheme = .fp8_block128, .scales = s_gu } };
                const dn_lin: nn.Linear = .{ .weight = w_dn, .tag = Shape.toTag(.mid), .quantization = .{ .scheme = .fp8_block128, .scales = s_dn } };
                const routing: LocalRouting = .{
                    .ids = ids,
                    .weights = rw,
                    .global_num_experts = E,
                    .local_num_experts = E,
                };
                const opts: Options = .{ .activation = .{ .swiglu = .{} }, .quantize_input = false, .routing_weight_placement = .after_down };
                return .{
                    triton.fusedExperts(x, routing, gu_lin, dn_lin, opts),
                    fusedExperts(x, routing, gu_lin, dn_lin, opts),
                };
            }
        };

        const sx = Shape.init(.{ .t = T, .d = K }, .bf16);
        const sids = Shape.init(.{ .t = T, .topk = TOP_K }, .i32);
        const srw = Shape.init(.{ .t = T, .topk = TOP_K }, .f32);
        const swgu = Shape.init(.{ .expert = E, .dout = N_GU, .d = K }, .f8e4m3fn);
        const ssgu = Shape.init(.{ .expert = E, .sn = N_GU / 128, .sk = K / 128 }, .f32);
        const swdn = Shape.init(.{ .expert = E, .dout = N_DN, .mid = N_GU / 2 }, .f8e4m3fn);
        const ssdn = Shape.init(.{ .expert = E, .sn = N_DN / 128, .sk = (N_GU / 2) / 128 }, .f32);

        var hx = try zml.Slice.alloc(allocator, sx);
        defer hx.free(allocator);
        var hids = try zml.Slice.alloc(allocator, sids);
        defer hids.free(allocator);
        var hrw = try zml.Slice.alloc(allocator, srw);
        defer hrw.free(allocator);
        var hwgu = try zml.Slice.alloc(allocator, swgu);
        defer hwgu.free(allocator);
        var hsgu = try zml.Slice.alloc(allocator, ssgu);
        defer hsgu.free(allocator);
        var hwdn = try zml.Slice.alloc(allocator, swdn);
        defer hwdn.free(allocator);
        var hsdn = try zml.Slice.alloc(allocator, ssdn);
        defer hsdn.free(allocator);

        fillBf16(hx, 301, 0.25);
        for (hids.items(i32), 0..) |*id, i| id.* = @intCast((i * 7 + i / TOP_K * 3) % E);
        fillF32(hrw, 302, 0.1, 0.4);
        fillFp8(hwgu, 303, 1.0);
        fillF32(hsgu, 304, 0.05, 0.15);
        fillFp8(hwdn, 305, 1.0);
        fillF32(hsdn, 306, 0.05, 0.15);

        var bx = try zml.Buffer.fromSlice(io, platform, hx);
        defer bx.deinit();
        var bids = try zml.Buffer.fromSlice(io, platform, hids);
        defer bids.deinit();
        var brw = try zml.Buffer.fromSlice(io, platform, hrw);
        defer brw.deinit();
        var bwgu = try zml.Buffer.fromSlice(io, platform, hwgu);
        defer bwgu.deinit();
        var bsgu = try zml.Buffer.fromSlice(io, platform, hsgu);
        defer bsgu.deinit();
        var bwdn = try zml.Buffer.fromSlice(io, platform, hwdn);
        defer bwdn.deinit();
        var bsdn = try zml.Buffer.fromSlice(io, platform, hsdn);
        defer bsdn.deinit();

        var exe = try platform.compileFn(allocator, io, Mod.forward, .{
            Tensor.init(sx, .bf16),
            Tensor.init(sids, .i32),
            Tensor.init(srw, .f32),
            Tensor.init(swgu, .f8e4m3fn),
            Tensor.init(ssgu, .f32),
            Tensor.init(swdn, .f8e4m3fn),
            Tensor.init(ssdn, .f32),
        }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [2]zml.Buffer = undefined;
        runner.run(io, .{ bx, bids, brw, bwgu, bsgu, bwdn, bsdn }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();
        try zml.testing.expectClose(io, outs[0], outs[1], tol);
    }
}

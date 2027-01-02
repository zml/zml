const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const ExpertsLayout = @import("zml/kernels/moe/api").ExpertsLayout;
const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
const nn = @import("zml/nn");
const Norm = @import("zml/kernels/moe/api").Norm;
const nvfp4OutputScale = @import("zml/kernels/moe/api").nvfp4OutputScale;
const Options = @import("zml/kernels/moe/api").Options;
const ProjectionLayout = @import("zml/kernels/moe/api").ProjectionLayout;
const quantization = @import("zml/quantization");
const Quantization = quantization.Quantization;
const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const stdx = @import("stdx");
const sumNormalizedRoutes = @import("zml/kernels/moe/api").sumNormalizedRoutes;
const zml = @import("zml/core");
const Tensor = zml.Tensor;
const Shape = zml.Shape;
const DataType = zml.DataType;
const toDType = zml.kernel.triton.from;

pub const kernels = @import("moe.zig");

const log = std.log.scoped(.@"zml/moe/triton");

/// Intel Triton cannot lower the conversion to E4M3FN in the MoE quantizers.
fn fp8StorageDtype(dtype: DataType) DataType {
    const fp8_support = zml.Compiler.current().platform.target != .oneapi;
    if (fp8_support) return dtype;
    stdx.debug.assert(dtype == .f8e4m3fn, "the byte encoder requires E4M3FN, got {}", .{dtype});
    return .u8;
}

fn numStages(config: LaunchConfig) i32 {
    const platform = zml.Compiler.current().platform;
    if (platform.target != .rocm) return config.num_stages;

    // ROCm buffers num_stages - 1 BF16 operand pairs in LDS. A single stage
    // reuses scratch space between operand layout conversions.
    const bytes_per_stage: i64 = @intCast(2 * config.block_size_k * (config.block_size_m + config.block_size_n));
    var stages = config.num_stages;
    for (platform.devices) |device| {
        const attribute = device.pjrt_desc.attribute(platform.pjrt_api, "shared_memory_per_block_optin");
        const limit = if (attribute) |value| value.int64 else 64 * 1024;
        stages = @intCast(@min(stages, @divTrunc(limit, bytes_per_stage) + 1));
    }
    return stages;
}

test {
    std.testing.refAllDecls(@This());
}

pub fn fusedExperts(
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    down: nn.Linear,
    options: Options,
) zml.Tensor {
    // HACK(Corentin): only rely on the scheme of gate_up for now.

    if (gate_up.quantization) |q| switch (q.scheme) {
        // The specialized kernels fuse every activation into their gate/up epilogue.
        .mxfp4 => if (zml.Compiler.current().platform.target == .cuda) {
            return fusedExpertsMxfp4(input, routing, gate_up, down, .{
                .activation = options.activation,
                .routing_weight_placement = options.routing_weight_placement,
                .norm = options.normalize.per_route_after_down,
            });
        },
        else => {},
    };

    const layout: ProjectionLayout = if (gate_up.quantizationScheme() == .mxfp4) .row_interleaved_1 else .concatenated;
    return fusedExpertsBase(input, routing, gate_up, down, layout, options);
}

pub fn fusedExpertsBase(
    hidden_states: Tensor,
    routing_: LocalRouting,
    gate_up_: nn.Linear,
    down_: nn.Linear,
    layout: ProjectionLayout,
    opts: Options,
) Tensor {
    const expert_map_ = routing_.expertMap();
    const num_tokens = hidden_states.dim(.t);
    const gate_up_scheme = gate_up_.quantizationScheme();
    const down_scheme = down_.quantizationScheme();
    const platform = zml.Compiler.current().platform;
    var launch_config = launchConfig(platform, gate_up_scheme, num_tokens);
    var down_launch_config = launchConfig(platform, down_scheme, num_tokens);
    // Both projections interpret the same routing tiles.
    const block_size_m = @min(launch_config.block_size_m, down_launch_config.block_size_m);
    launch_config.block_size_m = block_size_m;
    down_launch_config.block_size_m = block_size_m;

    const hidden = hidden_states.reshape(.{ .token = num_tokens, .in = hidden_states.dim(.d) }).withTags(.{ .token, .in });
    const gate_up = gate_up_.weight.withTags(.{ .expert, .out, .in });
    const down = down_.weight.withTags(.{ .expert, .out, .mid });
    const routing_weights = routing_.weights.reshape(.{ .token = num_tokens, .in = routing_.weights.dim(.topk) }).withTags(.{ .token, .topk });
    const ids = routing_.ids.reshape(.{ .token = num_tokens, .in = routing_.ids.dim(.topk) }).withTags(.{ .token, .topk });

    stdx.debug.assert(hidden.dtype() == .bf16, "triton backend expected BF16 hidden states, got {}", .{hidden.dtype()});
    if (gate_up_scheme == .mxfp4 or gate_up_scheme == .nvfp4) {
        stdx.debug.assert(gate_up.dtype() == .u8 or gate_up.dtype() == .i8 or gate_up.dtype() == .f4e2m1, "triton backend expected u8, i8 or f4e2m1 gate_up data type when quantization scheme is mxfp4 or nvfp4, got {}", .{gate_up.dtype()});
    } else {
        stdx.debug.assert(gate_up.dtype() == .bf16 or gate_up.dtype() == .f8e4m3fn or gate_up.dtype() == .f8e4m3fnuz, "triton backend expected gate_up data type to be bf16, fp8e4m3fn or f8e4m3fnuz, got {}", .{gate_up.dtype()});
    }
    if (down_scheme == .mxfp4 or down_scheme == .nvfp4) {
        stdx.debug.assert(down.dtype() == .u8 or down.dtype() == .i8 or down.dtype() == .f4e2m1, "triton backend expected u8, i8 or f4e2m1 down data type when quantization scheme is mxfp4 or nvfp4, got {}", .{down.dtype()});
    } else {
        stdx.debug.assert(down.dtype() == .bf16 or down.dtype() == .f8e4m3fn or down.dtype() == .f8e4m3fnuz, "triton backend expected down data type to be bf16, fp8e4m3fn or f8e4m3fnuz, got {}", .{down.dtype()});
    }

    stdx.debug.assert(routing_weights.dtype() == .f32 or routing_weights.dtype() == .bf16, "triton backend expected f32 or bf16 routing weights, got {}", .{routing_weights.dtype()});
    stdx.debug.assert(ids.dtype() == .i32, "triton backend expected i32 expert ids, got {}", .{ids.dtype()});
    const gate_up_k = gate_up.dim(.in) * @as(i64, if (nn.isPackedFp4(gate_up_scheme, gate_up.dtype())) 2 else 1);
    const down_k = down.dim(.mid) * @as(i64, if (nn.isPackedFp4(down_scheme, down.dtype())) 2 else 1);
    stdx.debug.assert(hidden.dim(.in) == gate_up_k, "triton backend expected hidden width to match gate/up input width, got {} and {}", .{ hidden.dim(.in), gate_up_k });
    const activation_reduction = opts.activation.widthDivisor();
    stdx.debug.assert(@rem(gate_up.dim(.out), activation_reduction) == 0, "triton backend expected gate/up output width to be divisible by {}, got {}", .{ activation_reduction, gate_up.dim(.out) });
    stdx.debug.assert(down_k == @divFloor(gate_up.dim(.out), activation_reduction), "triton backend expected down input width to match activated width, got {} and {}", .{ down_k, @divFloor(gate_up.dim(.out), activation_reduction) });
    stdx.debug.assert(ids.dim(.token) == hidden.dim(.token) and routing_weights.dim(.token) == hidden.dim(.token), "triton backend expected routing ids and weights to match hidden token count, got {}, {} and {}", .{ ids.dim(.token), routing_weights.dim(.token), hidden.dim(.token) });
    stdx.debug.assert(ids.dim(.topk) == routing_weights.dim(.topk), "triton backend expected routing ids and weights to have matching top-k dimensions, got {} and {}", .{ ids.dim(.topk), routing_weights.dim(.topk) });
    stdx.debug.assert(gate_up.dim(.expert) == down.dim(.expert), "triton backend expected gate/up and down expert counts to match, got {} and {}", .{ gate_up.dim(.expert), down.dim(.expert) });
    if (expert_map_) |expert_map|
        stdx.debug.assert(expert_map.dtype() == .i32 and expert_map.rank() == 1, "triton backend expected a rank-1 i32 expert map, got rank {} and dtype {}", .{ expert_map.rank(), expert_map.dtype() });

    const num_experts = if (expert_map_) |expert_map| expert_map.dim(.expert) else gate_up.dim(.expert);
    const routing = prepareRouting(ids, num_experts, @intCast(block_size_m));

    const expert_ids = if (expert_map_) |expert_map|
        expert_map.gather(.{ .expert = routing.expert_ids }, .{}).withTags(.{.g})
    else
        routing.expert_ids;

    const local_ids = routing_.localIds().reshape(ids.shape());
    const gate_up_operand = prepareOperand(hidden, gate_up_, local_ids, opts, .{});

    const gate_up_out = gemm(.{
        .input = gate_up_operand.input,
        .weight = gate_up,
        .bias = gate_up_.bias,
        .input_scale = gate_up_operand.input_scale,
        .weight_scale = gate_up_.quantizationScales(),
        .routing_weights = gate_up_operand.output_scale,
        .routing = routing,
        .expert_ids = expert_ids,
        .launch_config = launch_config,
        .quant_scheme = gate_up_scheme,
        .top_k = @intCast(ids.dim(.topk)),
        .output_shape = Shape.init(.{ .token = routing.num_assignments, .out = gate_up.dim(.out) }, .bf16),
    });

    const down_operand = prepareOperand(gate_up_out, down_, local_ids, opts, .{
        .activation = opts.activation,
        .layout = layout,
        .weights = switch (opts.routing_weight_placement) {
            .before_down => routing_weights.reshape(.{ .token = routing.num_assignments }).convert(.f32),
            .after_down => null,
        },
    });

    // With a norm, its epilogue applies the routing weights after normalizing.
    const norm = opts.normalize.per_route_after_down;
    const weights_in_gemm = opts.routing_weight_placement == .after_down and norm == null;
    const down_out = gemm(.{
        .input = down_operand.input,
        .weight = down,
        .bias = down_.bias,
        .input_scale = down_operand.input_scale,
        .weight_scale = down_.quantizationScales(),
        .routing_weights = product(down_operand.output_scale, if (weights_in_gemm) routing_weights else null),
        .routing = routing,
        .expert_ids = expert_ids,
        .launch_config = down_launch_config,
        .quant_scheme = down_scheme,
        .top_k = 1,
        .output_shape = Shape.init(.{ .token = num_tokens, .topk = ids.dim(.topk), .out = down.dim(.out) }, .bf16),
    });
    if (norm) |n| return sumNormalizedRoutes(down_out.rename(.{ .token = .t, .out = .d }), routing_, n);

    // Routes without an expert are never written.
    const output = down_out.convert(.f32).mask(ids.cmp(.GE, .scalar(0, .i32)), 0).sum(.topk).squeeze(.topk).convert(.bf16);

    return output.reshape(.{ .t = num_tokens, .d = down.dim(.out) });
}

pub const GemmOptions = struct {
    input: Tensor,
    weight: Tensor,
    bias: ?Tensor = null,
    input_scale: ?Tensor = null,
    weight_scale: ?Tensor = null,
    /// Multiplies the output of each route.
    routing_weights: ?Tensor = null,
    routing: Routing,
    expert_ids: Tensor,
    launch_config: LaunchConfig,
    quant_scheme: ?Quantization.Scheme = null,
    top_k: usize,
    output_shape: Shape,
};

pub fn gemm(opts: GemmOptions) Tensor {
    const platform = zml.Compiler.current().platform;
    const nvfp4 = opts.quant_scheme == .nvfp4;
    const dequantize_to_bf16 = requiresBf16Dot(platform, opts.quant_scheme);
    const weight = gemmOperand(opts.weight, dequantize_to_bf16);
    const input = gemmOperand(opts.input, dequantize_to_bf16);
    const weight_k = weight.dim(2) * @as(i64, if (opts.quant_scheme == .mxfp4 or nvfp4) 2 else 1);
    const input_k = input.dim(1) * @as(i64, if (nvfp4) 2 else 1);
    stdx.debug.assert(input_k == weight_k, "input width {} must match logical weight K {}", .{ input_k, weight_k });
    if (nvfp4) {
        stdx.debug.assert(@mod(weight_k, 32) == 0 and opts.weight_scale != null and opts.input_scale != null and opts.bias == null, "NVFP4 requires K divisible by 32, weight and input scales, and no bias", .{});
    }
    if (opts.quant_scheme == .mxfp4) {
        stdx.debug.assert(@mod(weight_k, 32) == 0 and opts.weight_scale != null, "MXFP4 requires K divisible by 32 and weight scales", .{});
        stdx.debug.assert(opts.input.dtype() == .bf16 and opts.input_scale == null, "MXFP4 requires BF16 activations without input scales", .{});
    }

    if (opts.quant_scheme == .fp8_block32) {
        const scales = opts.weight_scale orelse stdx.debug.panic("block32 FP8 requires weight scales", .{});
        stdx.debug.assert(weight.dtype() == .f8e4m3fn and @mod(weight.dim(1), 32) == 0 and @mod(weight_k, 32) == 0, "block32 FP8 requires E4M3FN weights with N and K divisible by 32", .{});
        stdx.debug.assert(scales.rank() == 3 and scales.dim(0) == weight.dim(0) and scales.dim(1) == @divExact(weight.dim(1), 32) and scales.dim(2) == @divExact(weight_k, 32), "block32 FP8 requires scales shaped [expert, N/32, K/32], got {f}", .{scales.shape()});
        stdx.debug.assert(scales.dtype() == .f8e8m0 or scales.dtype() == .bf16 or scales.dtype() == .f32, "unsupported block32 FP8 scale dtype {}", .{scales.dtype()});
    }

    stdx.debug.assert(opts.quant_scheme != null or (opts.input_scale == null and opts.weight_scale == null), "scales require a quantization scheme", .{});
    for ([_]i64{ weight.dim(1), weight.dim(2), input.dim(1), weight.dim(1) * weight.dim(2), opts.output_shape.dim(-1) }) |dim_or_stride| {
        stdx.debug.assert(dim_or_stride > 0 and @mod(dim_or_stride, 16) == 0, "FusedMoe dimensions and matrix strides must be positive multiples of 16, got {}", .{dim_or_stride});
    }
    const block_size_m: i64 = @intCast(opts.launch_config.block_size_m);
    const block_size_n: i64 = @intCast(opts.launch_config.block_size_n);
    const m_tokens = input.dim(0);
    const em_effective = if (m_tokens < block_size_m)
        @min(opts.routing.max_num_tokens_padded, opts.routing.num_assignments * block_size_m)
    else
        opts.routing.max_num_tokens_padded;
    stdx.debug.assert(@mod(em_effective, block_size_m) == 0, "routing capacity {} must be a multiple of block size {}", .{ em_effective, block_size_m });
    const grid_x =
        @divExact(em_effective, block_size_m) *
        (std.math.divCeil(i64, weight.dim(1), block_size_n) catch unreachable);

    const weight_scale: ?Tensor = if (opts.weight_scale) |scale| blk: {
        const scheme = opts.quant_scheme orelse break :blk scale;
        break :blk switch (scheme) {
            .mxfp4, .mxfp8, .nvfp4 => gemmScale(scale, dequantize_to_bf16),
            .fp8_per_channel => scale.reshape(.{ weight.dim(0), weight.dim(1), 1 }),
            .fp8_per_tensor => if (scale.count() == 1) scale else scale.reshape(.{ weight.dim(0), 1, 1 }),
            // Tiled FP8 uses ordinary dot products with FP32 scale arithmetic.
            .fp8_block32 => scale.convert(.f32),
            .fp8_block128 => scale,
        };
    } else null;

    const input_scale = if (opts.input_scale) |scale| gemmScale(scale, dequantize_to_bf16) else null;
    const stride_asm: i64 = if (input_scale) |scale| (if (scale.rank() == 2) scale.dim(1) else 0) else 0;
    const stride_ask: i64 = if (input_scale) |scale| (if (scale.rank() == 2) 1 else 0) else 0;
    const has_weight_scale_expert_stride = if (weight_scale) |scale|
        !(opts.quant_scheme == .fp8_per_tensor and scale.count() == 1)
    else
        false;
    const stride_bse: i64 = if (weight_scale) |scale| (if (scale.rank() == 3 and has_weight_scale_expert_stride) scale.dim(1) * scale.dim(2) else 0) else 0;
    const stride_bsk: i64 = if (weight_scale) |scale| (if (scale.rank() == 3) 1 else 0) else 0;
    const stride_bsn: i64 = if (weight_scale) |scale| (if (scale.rank() == 3) scale.dim(2) else 0) else 0;

    const dims: kernels.FusedMoe.Dims = .{
        .n = weight.dim(1),
        .k = weight_k,
        .em = em_effective,
        .num_valid_tokens = opts.routing.num_assignments,
        .stride_am = input.dim(1),
        .stride_be = weight.dim(1) * weight.dim(2),
        .stride_bn = weight.dim(2),
        .stride_cm = weight.dim(.out),
        .stride_asm = stride_asm,
        .stride_ask = stride_ask,
        .stride_bse = stride_bse,
        .stride_bsk = stride_bsk,
        .stride_bsn = stride_bsn,
        .stride_bbe = if (opts.bias) |bias| (if (bias.rank() == 2 and bias.dim(0) > 1) bias.dim(1) else 0) else 0,
        .stride_bbn = if (opts.bias) |bias| (if (bias.rank() > 0 and bias.dim(-1) > 1) 1 else 0) else 0,
    };
    // Intel Triton otherwise combines aligned MXFP8 weight loads into
    // 32-element vectors beyond the SPIR-V translator's limit.
    const weight_divisibility: u32 = if (platform.target == .oneapi and opts.quant_scheme == .mxfp8) 1 else 16;
    return kernels.FusedMoe.Kernel.call(
        .{
            .a_ptr = input,
            .b_ptr = weight,
            .b_bias_ptr = opts.bias orelse Tensor.scalar(0, .f32),
            .a_scale_ptr = input_scale orelse Tensor.scalar(1.0, .f32),
            .b_scale_ptr = weight_scale orelse Tensor.scalar(1.0, .f32),
            .routing_weights_ptr = opts.routing_weights orelse Tensor.scalar(1.0, .f32),
            .sorted_token_ids_ptr = opts.routing.sorted_token_ids,
            .expert_ids_ptr = opts.expert_ids,
            .num_tokens_post_padded_ptr = opts.routing.num_tokens_post_padded,
            .N_ptr = Tensor.constant(.{ .i64 = dims.n }).reshape(.{1}),
            .K_ptr = Tensor.constant(.{ .i64 = dims.k }).reshape(.{1}),
            .EM_ptr = Tensor.constant(.{ .i64 = dims.em }).reshape(.{1}),
            .num_valid_tokens_ptr = Tensor.constant(.{ .i64 = dims.num_valid_tokens }).reshape(.{1}),
            .stride_am_ptr = Tensor.constant(.{ .i64 = dims.stride_am }).reshape(.{1}),
            .stride_be_ptr = Tensor.constant(.{ .i64 = dims.stride_be }).reshape(.{1}),
            .stride_bn_ptr = Tensor.constant(.{ .i64 = dims.stride_bn }).reshape(.{1}),
            .stride_cm_ptr = Tensor.constant(.{ .i64 = dims.stride_cm }).reshape(.{1}),
            .stride_asm_ptr = Tensor.constant(.{ .i64 = dims.stride_asm }).reshape(.{1}),
            .stride_ask_ptr = Tensor.constant(.{ .i64 = dims.stride_ask }).reshape(.{1}),
            .stride_bse_ptr = Tensor.constant(.{ .i64 = dims.stride_bse }).reshape(.{1}),
            .stride_bsk_ptr = Tensor.constant(.{ .i64 = dims.stride_bsk }).reshape(.{1}),
            .stride_bsn_ptr = Tensor.constant(.{ .i64 = dims.stride_bsn }).reshape(.{1}),
            .stride_bbe_ptr = Tensor.constant(.{ .i64 = dims.stride_bbe }).reshape(.{1}),
            .stride_bbn_ptr = Tensor.constant(.{ .i64 = dims.stride_bbn }).reshape(.{1}),
        },
        .{ .c = opts.output_shape },
        .{
            .cfg = .{
                .a_dtype = toDType(input.dtype()),
                .b_dtype = toDType(weight.dtype()),
                .b_ptr_divisibility = weight_divisibility,
                .c_dtype = toDType(opts.output_shape.dtype()),
                .a_scale_dtype = if (input_scale) |scale| toDType(scale.dtype()) else null,
                .b_scale_dtype = if (weight_scale) |scale| toDType(scale.dtype()) else null,
                .b_bias_dtype = if (opts.bias) |bias| toDType(bias.dtype()) else null,
                .routing_weights_dtype = if (opts.routing_weights) |weights| toDType(weights.dtype()) else null,
                .block_size_m = opts.launch_config.block_size_m,
                .block_size_n = opts.launch_config.block_size_n,
                .block_size_k = opts.launch_config.block_size_k,
                .group_size_m = opts.launch_config.group_size_m,
                .top_k = opts.top_k,
                .naive_block_assignment = opts.routing.naive_block_assignment,
                .compute_type = .bf16,
                .quant_scheme = opts.quant_scheme,
                .dequantize_to_bf16 = dequantize_to_bf16,
                .dims = dims,
            },
            .grid = .{ @intCast(grid_x), 1, 1 },
            .num_warps = opts.launch_config.num_warps,
            .num_stages = numStages(opts.launch_config),
        },
    ).c;
}

fn gemmOperand(x: Tensor, dequantize_to_bf16: bool) Tensor {
    return switch (x.dtype()) {
        // Native FP4 tensors expose logical K. Triton reads two FP4 values per byte.
        .f4e2m1 => x.reshape(x.shape().setDim(-1, @divExact(x.dim(-1), 2)).append(.{ .nibble = 2 })).bitCast(.u8),
        .f8e4m3fn => if (dequantize_to_bf16) x.bitCast(.u8) else x,
        else => x,
    };
}

fn gemmScale(scale: Tensor, dequantize_to_bf16: bool) Tensor {
    // Both dot implementations read E8M0 scales as exponent bytes.
    if (scale.dtype() == .f8e8m0) return scale.bitCast(.u8);
    return gemmOperand(scale, dequantize_to_bf16);
}

pub const Routing = struct {
    sorted_token_ids: Tensor,
    expert_ids: Tensor,
    num_tokens_post_padded: Tensor,
    max_num_tokens_padded: i64,
    num_assignments: i64,
    naive_block_assignment: bool,
};

pub fn prepareRouting(topk_ids: Tensor, num_experts: i64, block_size_m: i64) Routing {
    stdx.debug.assert(block_size_m > 0 and @mod(block_size_m, 16) == 0, "routing block size must be a positive multiple of 16, got {}", .{block_size_m});
    const ids = topk_ids.withTags(.{ .token, .topk }).convert(.i32);
    const num_assignments = ids.dim(.token) * ids.dim(.topk);
    const sparsity_factor: i64 = 4;
    const naive_block_assignment = num_assignments * sparsity_factor <= num_experts;
    const max_num_tokens_padded = if (naive_block_assignment)
        num_assignments * block_size_m
    else if (num_assignments < num_experts)
        num_assignments * block_size_m
    else
        (std.math.divCeil(i64, num_assignments + num_experts * (block_size_m - 1), block_size_m) catch unreachable) * block_size_m;

    const sorted_token_ids, const expert_ids, const num_tokens_post_padded = if (naive_block_assignment) blk: {
        log.debug("Using naive block assignment for MoE kernels. Num assignments: {d}, Num experts: {d}", .{ num_assignments, num_experts });
        break :blk .{
            Tensor.zeroes(Shape.init(.{ .g = 1 }, .i32)),
            ids.reshape(.{ .g = num_assignments }),
            Tensor.constant(.{ .i32 = @as(i32, @intCast(max_num_tokens_padded)) }).reshape(.{1}),
        };
    } else alignBlockSize(ids, num_experts, block_size_m);

    return .{
        .sorted_token_ids = sorted_token_ids,
        .expert_ids = expert_ids,
        .num_tokens_post_padded = num_tokens_post_padded,
        .max_num_tokens_padded = max_num_tokens_padded,
        .num_assignments = num_assignments,
        .naive_block_assignment = naive_block_assignment,
    };
}

fn alignBlockSize(topk_ids: Tensor, num_experts: i64, block_size_m: i64) struct { Tensor, Tensor, Tensor } {
    const topk_ids_ = topk_ids.withTags(.{ .token, .topk }).convert(.i32);
    const num_tokens = topk_ids_.dim(.token);
    const topk = topk_ids_.dim(.topk);
    const num_assignments = num_tokens * topk;
    const max_num_tokens_padded = if (num_assignments < num_experts)
        num_assignments * block_size_m
    else
        (std.math.divCeil(i64, num_assignments + num_experts * (block_size_m - 1), block_size_m) catch unreachable) * block_size_m;
    const max_num_m_blocks = @divExact(max_num_tokens_padded, block_size_m);
    const warp_size: i64 = 32;
    const padded_num_experts: i64 = @intCast(std.math.ceilPowerOfTwoAssert(u64, @intCast(@max(num_experts, warp_size))));
    const sort_block_size: i64 = 256;
    const sort_grid_x: i64 = @min(std.math.divCeil(i64, num_assignments, sort_block_size) catch unreachable, 65535);

    const flat_experts = topk_ids_.reshape(.{ .g = num_assignments });
    var cumsums = Tensor.zeroes(Shape.init(.{ .g = num_experts + 1 }, .i32));
    var expert_ids = Tensor.zeroes(Shape.init(.{ .g = max_num_m_blocks }, .i32));
    var sorted_token_ids = Tensor.zeroes(Shape.init(.{ .g = max_num_tokens_padded }, .i32));
    var num_tokens_post_padded = Tensor.zeroes(Shape.init(.{ .g = 1 }, .i32));

    {
        const align_outs = kernels.MoeAlignBlockSize.Kernel.call(
            .{
                .topk_ids_ptr = flat_experts,
                .sorted_token_ids_ptr = sorted_token_ids,
                .expert_ids_ptr = expert_ids,
                .num_tokens_post_pad_ptr = num_tokens_post_padded,
                .cumsum_ptr = cumsums,
            },
            .{
                .sorted_token_ids = sorted_token_ids.shape(),
                .expert_ids = expert_ids.shape(),
                .num_tokens_post_pad = num_tokens_post_padded.shape(),
                .cumsum = cumsums.shape(),
            },
            .{
                .cfg = .{
                    .numel = @intCast(num_assignments),
                    .num_experts = @intCast(num_experts),
                    .padded_num_experts = @intCast(padded_num_experts),
                    .max_num_tokens_padded = @intCast(max_num_tokens_padded),
                    .max_num_m_blocks = @intCast(max_num_m_blocks),
                    .block_size_m = @intCast(block_size_m),
                    .hist_block = 256,
                },
                .grid = .{ 2, 1, 1 },
                .num_stages = 1,
                .num_warps = 8,
                .output_operand_aliases = .{
                    .sorted_token_ids = .sorted_token_ids_ptr,
                    .expert_ids = .expert_ids_ptr,
                    .num_tokens_post_pad = .num_tokens_post_pad_ptr,
                    .cumsum = .cumsum_ptr,
                },
            },
        );
        sorted_token_ids = align_outs.sorted_token_ids;
        expert_ids = align_outs.expert_ids;
        num_tokens_post_padded = align_outs.num_tokens_post_pad;
        cumsums = align_outs.cumsum;
    }

    {
        const sort_outs = kernels.CountAndSortExpertTokens.Kernel.call(
            .{
                .topk_ids_ptr = flat_experts,
                .sorted_token_ids_ptr = sorted_token_ids,
                .cumsum_ptr = cumsums,
            },
            .{
                .sorted_token_ids = sorted_token_ids.shape(),
                .cumsum = cumsums.shape(),
            },
            .{
                .cfg = .{
                    .numel = @intCast(num_assignments),
                    .num_experts = @intCast(num_experts),
                    .sort_block_size = @intCast(sort_block_size),
                },
                .grid = .{ @intCast(sort_grid_x), 1, 1 },
                .num_stages = 1,
                // The packaged Intel Triton compiler fails to compile this sort with four warps.
                .num_warps = if (zml.Compiler.current().platform.target == .oneapi) 1 else 4,
                .output_operand_aliases = .{
                    .sorted_token_ids = .sorted_token_ids_ptr,
                    .cumsum = .cumsum_ptr,
                },
            },
        );
        sorted_token_ids = sort_outs.sorted_token_ids;
        cumsums = sort_outs.cumsum;
    }

    return .{ sorted_token_ids, expert_ids, num_tokens_post_padded };
}

/// What a projection's GEMM reads: its input, the input's block scales, and the
/// factor that dequantizes the output of each route.
const Operand = struct {
    input: Tensor,
    input_scale: ?Tensor = null,
    output_scale: ?Tensor = null,
};

fn staticFp8InputScale(linear: nn.Linear, opts: Options) ?Tensor {
    if (!opts.quantize_input or linear.quantizationScheme() != .fp8_per_tensor)
        return null;

    const input_scale = linear.quantization.?.input_scale orelse return null;
    const scale = input_scale.asMultiplier();

    stdx.debug.assert(scale.rank() == 0, "Triton per-tensor FP8 input scale must be scalar", .{});

    return scale;
}

/// The operand of `linear` for the rows of `x` after `prologue`, whose routes select the
/// local experts `ids`.
fn prepareOperand(x: Tensor, linear: nn.Linear, ids: Tensor, opts: Options, prologue: RowPrologue) Operand {
    const scheme = linear.quantizationScheme();
    if (scheme == .nvfp4 and prologue.fusesWithNvfp4()) return nvfp4Operand(x, linear, ids, opts.nvfp4_input_scale, prologue);

    const rows = prologue.apply(x);
    switch (scheme orelse return .{ .input = rows.convert(.bf16) }) {
        // MXFP4 GEMMs read BF16 activations.
        .mxfp4 => return .{ .input = rows.convert(.bf16) },
        .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => |fp8| {
            if (!opts.quantize_input) return .{ .input = rows.convert(.bf16) };

            if (staticFp8InputScale(linear, opts)) |scale| {
                const dtype = linear.weight.dtype();
                const limit: f32 = if (dtype == .f8e4m3fnuz) 224 else 448;
                const input = rows.convert(.f32).div(scale).clamp(.scalar(-limit, .f32), .scalar(limit, .f32)).convert(dtype);
                return .{ .input = input, .input_scale = scale };
            }

            const input, const scale = quantizeFp8Input(rows, fp8, linear.weight.dtype());
            return .{ .input = input, .input_scale = scale };
        },
        .nvfp4 => return nvfp4Operand(rows, linear, ids, opts.nvfp4_input_scale, .{}),
    }
}

/// What the rows of a projection's input go through before their quantization.
const RowPrologue = struct {
    /// Rows hold the gate and up values of this activation.
    activation: ?Activation = null,
    layout: ProjectionLayout = .concatenated,
    /// `[token]` weight of each activated row.
    weights: ?Tensor = null,

    /// Whether the NVFP4 row quantizer runs the prologue itself.
    fn fusesWithNvfp4(self: RowPrologue) bool {
        return self.layout == .concatenated and kernels.QuantizeNvfp4Rows.supports(self.activation);
    }

    fn apply(self: RowPrologue, x: Tensor) Tensor {
        var rows = if (self.activation) |activation| activation.applyActivation(x, self.layout) else x;
        if (self.weights) |weights| rows = rows.mul(weights.broad(rows.shape()));
        return rows;
    }
};

/// NVFP4 activations, quantized row by row. Rows are rounded to BF16 like the inputs of
/// BF16 GEMMs, then normalized by a power of two that keeps their block scales in E4M3's
/// normal range, so no calibrated input scale is needed. The row scale and the expert's
/// global scale dequantize the output of each route.
fn nvfp4Operand(x: Tensor, linear: nn.Linear, ids: Tensor, strategy: quantization.Nvfp4QuantizationStrategy, prologue: RowPrologue) Operand {
    const quantized = quantizeNvfp4Rows(x, strategy, prologue);
    return .{ .input = quantized.values, .input_scale = quantized.scales, .output_scale = nvfp4OutputScale(quantized.global_scale, linear.quantization.?, ids) };
}

/// The rows of `x` after their prologue, as packed FP4 bytes, block scales and row scales.
fn quantizeNvfp4Rows(x: Tensor, strategy: quantization.Nvfp4QuantizationStrategy, prologue: RowPrologue) quantization.QuantizedInput {
    const input = x.withTags(.{ .token, .in });
    const rows = input.dim(.token);
    const width = if (prologue.activation != null) @divExact(input.dim(.in), 2) else input.dim(.in);
    const scale_dtype = fp8StorageDtype(.f8e4m3fn);
    const quantized = kernels.QuantizeNvfp4Rows.Kernel.call(
        .{ .x = input, .weights = prologue.weights orelse Tensor.scalar(1.0, .f32) },
        .{
            .values = Shape.init(.{ .token = rows, .in = @divExact(width, 2) }, .u8),
            .scales = Shape.init(.{ .token = rows, .sc = @divExact(width, 16) }, scale_dtype),
            .row_scale = Shape.init(.{ .token = rows, .in = 1 }, .f32),
        },
        .{
            .cfg = .{
                .width = width,
                .input_dtype = toDType(input.dtype()),
                .scale_dtype = toDType(scale_dtype),
                .strategy = strategy,
                .activation = prologue.activation,
                .weight_dtype = if (prologue.weights) |weights| toDType(weights.dtype()) else null,
            },
            .grid = .{ @intCast(rows), 1, 1 },
            .num_stages = 1,
            .num_warps = 8,
        },
    );
    return .{ .values = quantized.values, .scales = quantized.scales, .global_scale = quantized.row_scale };
}

/// The product of the factors that are present.
fn product(a: ?Tensor, b: ?Tensor) ?Tensor {
    const x = a orelse return b;
    const y = b orelse return x;
    return x.mul(y.convert(x.dtype()));
}

fn quantizeFp8Input(x: Tensor, scheme: Quantization.Scheme, output_dtype: DataType) struct { Tensor, Tensor } {
    const group_size: i64, const scale_dtype: DataType, const absmax_epsilon: f32 = switch (scheme) {
        .mxfp8 => .{ 32, .u8, 1e-10 },
        .fp8_per_channel, .fp8_per_tensor => .{ x.dim(1), .f32, 1e-10 },
        .fp8_block128 => .{ 128, .f32, 1e-10 },
        .fp8_block32 => .{ 32, .f32, 1e-4 },
        .mxfp4, .nvfp4 => unreachable,
    };
    stdx.debug.assert(x.rank() == 2, "expected a rank-2 activation matrix, got {f}", .{x.shape()});
    stdx.debug.assert(@mod(x.dim(1), group_size) == 0, "activation width must be divisible by group size {d}, got {d}", .{ group_size, x.dim(1) });

    const groups_per_row = @divExact(x.dim(1), group_size);
    const storage_dtype = if (scheme == .mxfp8) fp8StorageDtype(output_dtype) else output_dtype;
    const quantized = Shape.init(.{ .token = x.dim(0), .feature = x.dim(1) }, storage_dtype);
    const scales = Shape.init(.{ .token = x.dim(0), .group = groups_per_row }, scale_dtype);

    const outs = kernels.PerTokenGroupQuantFp8.Kernel.call(
        .{
            .y_ptr = x,
            .group_size_ptr = Tensor.constant(.{ .i64 = group_size }).reshape(.{1}),
            .y_num_columns_ptr = Tensor.constant(.{ .i64 = x.dim(1) }).reshape(.{1}),
            .y_row_stride_ptr = Tensor.constant(.{ .i64 = x.dim(1) }).reshape(.{1}),
            .eps_ptr = Tensor.scalar(absmax_epsilon, .f32),
        },
        .{ .y_q = quantized, .y_s = scales },
        .{
            .cfg = .{
                .input_dtype = toDType(x.dtype()),
                .output_dtype = toDType(quantized.dtype()),
                .scale_dtype = toDType(scales.dtype()),
                .block = std.math.ceilPowerOfTwoAssert(usize, @intCast(group_size)),
                .quant_scheme = scheme,
            },
            .grid = .{ @intCast(x.dim(0) * groups_per_row), 1, 1 },
            .num_stages = 1,
            .num_warps = 1,
        },
    );

    return .{ outs.y_q, outs.y_s };
}

test "SwiGLU uses FP32 math for concatenated and interleaved BF16 inputs" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const Local = struct {
        fn forward(x: Tensor, layout: ProjectionLayout, activation: Activation) Tensor {
            return activation.applyActivation(x, layout);
        }
    };
    const x: Tensor = .init(.{ .token = 1, .out = 6 }, .bf16);
    const gates = [_]f32{ 0.75, -1.25, 3.5 };
    const ups = [_]f32{ 0.875, -2.25, 4.5 };
    for ([_]ProjectionLayout{ .concatenated, .row_interleaved_1 }) |layout| {
        var values: [6]zml.floats.BFloat16 = undefined;
        for (gates, ups, 0..) |gate, up, i| {
            values[if (layout == .concatenated) i else 2 * i] = .fromF32(gate);
            values[if (layout == .concatenated) i + 3 else 2 * i + 1] = .fromF32(up);
        }
        var input = try zml.Buffer.fromBytes(io, platform, x.shape(), std.mem.asBytes(&values));
        defer input.deinit();
        for ([_]?f32{ null, 2 }) |threshold| {
            const activation: Activation = .{ .swiglu = .{ .limit = threshold } };
            var exe = try platform.compileFn(allocator, io, Local.forward, .{ x, layout, activation }, .{});
            defer exe.deinit();
            try zml.testing.expectEqualShapes(Shape.init(.{ .token = 1, .out = 3 }, .f32), exe.output_shapes[0]);
            var output = try exe.eval(allocator, io, .{input});
            defer output.deinit();
            var actual = try output.toSliceAlloc(allocator, io);
            defer actual.free(allocator);
            for (gates, ups, actual.constItems(f32)) |gate, up, value| {
                const g = if (threshold) |limit| @min(gate, limit) else gate;
                const u = if (threshold) |limit| std.math.clamp(up, -limit, limit) else up;
                try std.testing.expectApproxEqAbs(g / (1 + @exp(-g)) * u, value, 1e-6);
            }
        }
    }
}

test "FP8 routed GEMM with bias matches dequantized weights" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (platform.target != .cuda and platform.target != .oneapi) return error.SkipZigTest;

    const Local = struct {
        const Outputs = struct { actual: Tensor, expected: Tensor };

        fn expandScales(scales: Tensor, shape: Shape) Tensor {
            var expanded = scales.convert(.f32);
            for (0..shape.rank()) |axis| {
                const factor = @divExact(shape.dim(axis), expanded.dim(axis));
                const broad_shape = expanded.shape().insert(axis + 1, .{factor});
                const axes = Shape.range(broad_shape.rank(), .i64).remove(axis + 1);
                expanded = expanded.broadcast(broad_shape, axes.dims())
                    .reshape(expanded.shape().setDim(axis, shape.dim(axis)));
            }
            return expanded.withTags(shape.tags());
        }

        fn forward(x: Tensor, w: Tensor, scales: Tensor, ids: Tensor, weights: Tensor, bias: Tensor, scheme: Quantization.Scheme, mx_native: bool, quantize_input: bool) Outputs {
            const weight = w.convert(.f8e4m3fn);
            var input = x;
            var input_scale: ?Tensor = null;
            var reference_input = x.convert(.f32);
            if (quantize_input) {
                input, input_scale = quantizeFp8Input(x, scheme, .f8e4m3fn);
                const scale = if (scheme == .mxfp8) input_scale.?.bitCast(.f8e8m0) else input_scale.?;
                const values = if (input.dtype() == .u8) input.bitCast(.f8e4m3fn) else input;
                reference_input = values.convert(.f32).withTags(x.shape().tags())
                    .mul(expandScales(scale.convert(.f32), x.shape()));
            }
            const weight_scale = if (scheme == .mxfp8) blk: {
                const native = scales.convert(.f8e8m0);
                break :blk if (mx_native) native else native.bitCast(.u8);
            } else scales;
            const config = launchConfig(zml.Compiler.current().platform, scheme, x.dim(.token));
            const routing = prepareRouting(ids, w.dim(.expert), @intCast(config.block_size_m));
            const actual = gemm(.{
                .input = input,
                .weight = weight,
                .bias = bias,
                .input_scale = input_scale,
                .weight_scale = weight_scale,
                .routing_weights = weights,
                .routing = routing,
                .expert_ids = routing.expert_ids,
                .launch_config = config,
                .quant_scheme = scheme,
                .top_k = 1,
                .output_shape = Shape.init(.{ .token = x.dim(.token), .topk = 1, .out = w.dim(.out) }, .bf16),
            }).squeeze(.topk);
            const expanded_weight = weight.convert(.f32).mul(expandScales(scales, weight.shape()));
            const selected_weight = expanded_weight.gather(.{ .expert = ids.squeeze(.topk) }, .{});
            const dot = reference_input.dot(selected_weight, .in, .{});
            const selected_bias = if (bias.rank() == 2)
                bias.gather(.{ .expert = ids.squeeze(.topk) }, .{})
            else
                bias;
            const unweighted = dot.add(selected_bias.convert(.f32).broad(dot.shape()));
            const expected = unweighted.mul(weights.squeeze(.topk).convert(.f32).broad(unweighted.shape())).convert(.bf16);
            return .{ .actual = actual, .expected = expected };
        }
    };

    for ([_]Quantization.Scheme{ .mxfp8, .fp8_per_tensor, .fp8_per_channel, .fp8_block128 }) |scheme| {
        if (platform.target == .oneapi and scheme != .mxfp8) continue;
        for ([_]bool{ false, true }) |quantize_input| {
            for ([_]i64{ 1, 17 }) |tokens| {
                const n: i64 = if (scheme == .fp8_block128) 256 else 48;
                const scale_dims: [3]i64 = switch (scheme) {
                    .mxfp8 => .{ 8, n, 8 },
                    .fp8_per_tensor => if (tokens == 1) .{ 1, 1, 1 } else .{ 8, 1, 1 },
                    .fp8_per_channel => .{ 8, n, 1 },
                    .fp8_block128 => .{ 8, 2, 2 },
                    else => unreachable,
                };
                const x: Tensor = .init(.{ .token = tokens, .in = 256 }, .bf16);
                const w: Tensor = .init(.{ .expert = 8, .out = n, .in = 256 }, .bf16);
                const scales: Tensor = .init(.{ scale_dims[0], scale_dims[1], scale_dims[2] }, .f32);
                const ids: Tensor = .init(.{ .token = tokens, .topk = 1 }, .i32);
                const weights: Tensor = .init(.{ .token = tokens, .topk = 1 }, .bf16);
                const bias: Tensor = if (tokens == 1)
                    .init(.{ .out = n }, .bf16)
                else
                    .init(.{ .expert = 8, .out = n }, .f32);
                var exe = try platform.compileFn(allocator, io, Local.forward, .{ x, w, scales, ids, weights, bias, scheme, tokens == 1, quantize_input }, .{});
                defer exe.deinit();
                var buffers: [6]zml.Buffer = undefined;
                var initialized: usize = 0;
                defer for (buffers[0..initialized]) |*buffer| buffer.deinit();
                for ([_]Shape{ x.shape(), w.shape(), scales.shape(), ids.shape(), weights.shape(), bias.shape() }, 0..) |shape, i| {
                    const slice = try zml.Slice.alloc(allocator, shape);
                    defer slice.free(allocator);
                    for (0..shape.count()) |j| {
                        switch (i) {
                            2 => slice.items(f32)[j] = @as(f32, @floatFromInt(@as(u32, 1) << @as(u5, @intCast(j % 4)))) / 16,
                            3 => slice.items(i32)[j] = @intCast((j * 3 + 5) % 8),
                            5 => {
                                const value = @as(f32, @floatFromInt(@as(i32, @intCast(j % 17)) - 8)) / 2;
                                if (shape.dtype() == .f32) {
                                    slice.items(f32)[j] = value;
                                } else {
                                    slice.items(zml.floats.BFloat16)[j] = .fromF32(value);
                                }
                            },
                            else => slice.items(zml.floats.BFloat16)[j] = .fromF32(if (i == 4)
                                @as(f32, @floatFromInt(1 + j % 3)) / 4
                            else
                                @as(f32, @floatFromInt(@as(i32, @intCast((j * 7 + j / 256) % 13)) - 6)) / 4),
                        }
                    }
                    buffers[i] = try zml.Buffer.fromSlice(io, platform, slice);
                    initialized += 1;
                }
                var output: zml.Bufferized(Local.Outputs) = undefined;
                var runner = try exe.runner(allocator);
                defer runner.deinit(allocator);
                runner.run(io, .{ buffers[0], buffers[1], buffers[2], buffers[3], buffers[4], buffers[5] }, .{&output}, .{ .wait = true });
                defer zml.Buffer.deinitAll(Local.Outputs, &output);
                zml.testing.expectClose(io, output.expected, output.actual, .{ .absolute_tolerance = 0.03125, .relative_tolerance = 0.01 }) catch |err| {
                    log.warn("FP8 routed GEMM failed for scheme={s}, quantize_input={}, tokens={}", .{ @tagName(scheme), quantize_input, tokens });
                    return err;
                };
            }
        }
    }
}

test "NVFP4 row quantization matches the reference quantizer" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (!isNvfp4Supported(platform)) return error.SkipZigTest;

    const Local = struct {
        const Outputs = struct { actual: Tensor, expected: Tensor };
        const activation: Activation = .{ .capped_swiglu = .{ .gate_cap = 4, .up_cap = 25 } };

        /// Rows spanning several magnitudes, with zeros, negatives and an all-zero row.
        fn rows(tokens: i64, width: i64) Tensor {
            const shape = Shape.init(.{ .token = tokens, .in = width }, .i32);
            const flat = Tensor.iota(Shape.init(.{ .i = shape.count() }, .i32), .i);
            const values = flat.mul(flat.addConstant(11)).remainderConst(257).subConstant(128).convert(.f32).reshape(shape);
            const magnitude = Tensor.iota(shape, .token).remainderConst(5).subConstant(1).convert(.f32).scale(0.03);
            return values.mul(magnitude).convert(.bf16);
        }

        fn dequantize(quantized: quantization.QuantizedInput, shape: Shape) Tensor {
            const scales = if (quantized.scales.dtype() == .u8) quantized.scales.bitCast(.f8e4m3fn) else quantized.scales;
            return quantization.dequantizeNvfp4(.{ .values = quantized.values, .scales = scales, .global_scale = quantized.global_scale }, .in).reshape(shape);
        }

        fn forward(tokens: i64, width: i64, activated: bool, strategy: quantization.Nvfp4QuantizationStrategy) Outputs {
            const x = rows(tokens, if (activated) 2 * width else width);
            const weights: ?Tensor = if (activated) Tensor.iota(Shape.init(.{ .token = tokens }, .i32), .token).addConstant(1).convert(.f32).scale(0.125) else null;
            const shape = Shape.init(.{ .token = tokens, .in = width }, .f32);

            var reference = if (activated) activation.applyActivation(x.rename(.{ .in = .out }), .concatenated).rename(.{ .out = .in }) else x.convert(.f32);
            if (weights) |w| reference = reference.mul(w.broad(reference.shape()));
            const expected = quantization.quantizeNvfp4Rows(reference.convert(.bf16).optimizationBarrier().convert(.f32), .in, strategy);

            var actual = quantizeNvfp4Rows(x, strategy, .{ .activation = if (activated) activation else null, .weights = weights });
            // The kernel packs two FP4 values per byte.
            actual.values = actual.values.bitCast(.f4e2m1).reshape(shape.withDtype(.f4e2m1));
            return .{ .actual = dequantize(actual, shape), .expected = dequantize(expected, shape) };
        }
    };

    const cases = [_]struct { tokens: i64, width: i64, activated: bool, strategy: quantization.Nvfp4QuantizationStrategy }{
        .{ .tokens = 7, .width = 2304, .activated = false, .strategy = .largest_maps_to_six },
        .{ .tokens = 7, .width = 2304, .activated = false, .strategy = .best_of_four_or_six },
        .{ .tokens = 9, .width = 1152, .activated = true, .strategy = .best_of_four_or_six },
        .{ .tokens = 3, .width = 256, .activated = false, .strategy = .best_of_four_or_six },
    };
    for (cases) |case| {
        var exe = try platform.compileFn(allocator, io, Local.forward, .{ case.tokens, case.width, case.activated, case.strategy }, .{});
        defer exe.deinit();
        var output: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &output);
        // Plain rows quantize exactly; activated rows may round a BF16 ulp apart.
        const tolerance: f32 = if (case.activated) 0.02 else 0;
        zml.testing.expectClose(io, output.expected, output.actual, .{ .absolute_tolerance = tolerance, .relative_tolerance = tolerance }) catch |err| {
            log.warn("NVFP4 row quantization failed for tokens={}, width={}, activated={}, strategy={s}", .{ case.tokens, case.width, case.activated, @tagName(case.strategy) });
            return err;
        };
    }
}

test "NVFP4 routed GEMM matches dequantized operands" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (!isNvfp4Supported(platform)) return error.SkipZigTest;

    const Local = struct {
        const Outputs = struct { actual: Tensor, expected: Tensor };

        fn forward(x: Tensor, w: Tensor, scales: Tensor, ids: Tensor, strategy: quantization.Nvfp4QuantizationStrategy) Outputs {
            const linear: nn.Linear = .{
                .weight = w.convert(.f4e2m1),
                .tag = Shape.toTag(.in),
                .quantization = .{ .scheme = .nvfp4, .scales = scales.convert(.f8e4m3fn) },
            };
            const operand = prepareOperand(x, linear, ids, .{
                .activation = .{ .swiglu = .{} },
                .quantize_input = false,
                .routing_weight_placement = .before_down,
                .nvfp4_input_scale = strategy,
            }, .{});
            const config = launchConfig(zml.Compiler.current().platform, .nvfp4, x.dim(.token));
            const routing = prepareRouting(ids, w.dim(.expert), @intCast(config.block_size_m));
            const actual = gemm(.{
                .input = operand.input,
                .weight = linear.weight,
                .input_scale = operand.input_scale,
                .weight_scale = linear.quantization.?.scales,
                .routing_weights = operand.output_scale,
                .routing = routing,
                .expert_ids = routing.expert_ids,
                .launch_config = config,
                .quant_scheme = .nvfp4,
                .top_k = 1,
                .output_shape = Shape.init(.{ .token = x.dim(.token), .topk = 1, .out = w.dim(.out) }, .bf16),
            }).squeeze(.topk);

            // Dequantize the stored operands, not the values they were rounded from.
            const weight = quantization.dequantizeNvfp4(.{ .values = linear.weight, .scales = linear.quantization.?.scales, .global_scale = null }, .in);
            // The operand packs two FP4 values per byte.
            const values = operand.input.bitCast(.f4e2m1).reshape(.{ .token = x.dim(.token), .in = x.dim(.in) });
            const input_scale = operand.input_scale.?;
            const input_scales = if (input_scale.dtype() == .u8) input_scale.bitCast(.f8e4m3fn) else input_scale;
            const rows = quantization.dequantizeNvfp4(.{ .values = values, .scales = input_scales, .global_scale = null }, .in);
            const dot = rows.dot(weight.gather(.{ .expert = ids.squeeze(.topk) }, .{}), .in, .{});
            return .{ .actual = actual, .expected = dot.mul(operand.output_scale.?.squeeze(.topk).broad(dot.shape())).convert(.bf16) };
        }
    };

    const cases = [_]struct { tokens: i64, n: i64, k: i64, strategy: quantization.Nvfp4QuantizationStrategy }{
        .{ .tokens = 1, .n = 48, .k = 256, .strategy = .largest_maps_to_six },
        .{ .tokens = 17, .n = 48, .k = 256, .strategy = .largest_maps_to_six },
        .{ .tokens = 40, .n = 48, .k = 256, .strategy = .largest_maps_to_six },
        .{ .tokens = 17, .n = 48, .k = 256, .strategy = .best_of_four_or_six },
        .{ .tokens = 17, .n = 80, .k = 96, .strategy = .best_of_four_or_six },
    };
    for (cases) |case| {
        const x: Tensor = .init(.{ .token = case.tokens, .in = case.k }, .bf16);
        const w: Tensor = .init(.{ .expert = 8, .out = case.n, .in = case.k }, .f32);
        const scales: Tensor = .init(.{ .expert = 8, .out = case.n, .sc = @divExact(case.k, quantization.nvfp4_block_size) }, .f32);
        const ids: Tensor = .init(.{ .token = case.tokens, .topk = 1 }, .i32);
        var exe = try platform.compileFn(allocator, io, Local.forward, .{ x, w, scales, ids, case.strategy }, .{});
        defer exe.deinit();
        var buffers: [4]zml.Buffer = undefined;
        var initialized: usize = 0;
        defer for (buffers[0..initialized]) |*buffer| buffer.deinit();
        const fp4 = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.5, -1, -1.5, -2, -3, -4, -6, 0 };
        const width: usize = @intCast(case.k);
        for ([_]Shape{ x.shape(), w.shape(), scales.shape(), ids.shape() }, 0..) |shape, i| {
            const slice = try zml.Slice.alloc(allocator, shape);
            defer slice.free(allocator);
            for (0..shape.count()) |j| switch (i) {
                // Rows span five octaves so that each one needs its own scales.
                0 => slice.items(zml.floats.BFloat16)[j] = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast((j * 7 + j / width) % 13)) - 6)) / 64 *
                    @as(f32, @floatFromInt(@as(u32, 1) << @as(u5, @intCast(j / width % 5))))),
                1 => slice.items(f32)[j] = fp4[(j * 5 + j / width) % 16],
                2 => slice.items(f32)[j] = @as(f32, @floatFromInt(@as(u32, 1) << @as(u5, @intCast(j % 4)))) / 16,
                else => slice.items(i32)[j] = @intCast((j * 3 + 5) % 8),
            };
            buffers[i] = try zml.Buffer.fromSlice(io, platform, slice);
            initialized += 1;
        }
        var output: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ buffers[0], buffers[1], buffers[2], buffers[3] }, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &output);
        // Both sides accumulate the same exact products; only the FP32 summation order differs.
        try zml.testing.expectClose(io, output.expected, output.actual, .{ .absolute_tolerance = 1e-3, .relative_tolerance = 1e-2, .minimum_close_fraction = 1 });
    }
}

test "fused experts support BF16 and MXFP4 layouts, bias, and routing weights" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (platform.target != .cuda and platform.target != .oneapi) return error.SkipZigTest;
    const Local = struct {
        fn forward(x: Tensor, layout: ProjectionLayout, placement: RoutingWeightPlacement, storage_dtype: DataType) Tensor {
            const fp4 = storage_dtype != .bf16;
            const columns = Tensor.arange(.{ .end = 256 }, .i32).withTags(.{.dout});
            const is_gate = switch (layout) {
                .concatenated => columns.cmp(.LT, Tensor.scalar(128, .i32)),
                .row_interleaved_1 => columns.remainder(Tensor.scalar(2, .i32)).cmp(.EQ, Tensor.scalar(0, .i32)),
                .row_interleaved_8 => columns.divByConst(8).remainder(Tensor.scalar(2, .i32)).cmp(.EQ, Tensor.scalar(0, .i32)),
            };
            const dtype: DataType = if (fp4) .u8 else .bf16;
            // Packed low/high E2M1 values are (0.5, 1.5) and (1.5, -1).
            const gate_value = if (fp4) Tensor.scalar(0x31, .u8) else Tensor.scalar(0.5, .bf16);
            const up_value = if (fp4) Tensor.scalar(0xa3, .u8) else Tensor.scalar(1.5, .bf16);
            const gate_up_values = is_gate.select(gate_value, up_value);
            const scales = Tensor.constantTensor(.init(.{ .block = 4 }, .u8), &.{ 126, 128, 126, 128 });
            var gate_up: nn.Linear = .{
                .weight = gate_up_values.broad(Shape.init(.{ .expert = 8, .dout = 256, .d = @as(i64, if (fp4) 64 else 128) }, dtype)),
                .tag = Shape.toTag(.d),
                .quantization = if (fp4) .{
                    .scheme = .mxfp4,
                    .scales = scales.rename(.{ .block = .d }).broad(Shape.init(.{ .expert = 8, .dout = 256, .d = 4 }, .u8)),
                } else null,
            };
            var down: nn.Linear = .{
                .weight = (if (fp4) Tensor.scalar(0x22, .u8) else Tensor.scalar(1, .bf16)).broad(Shape.init(.{ .expert = 8, .d = 128, .dout = @as(i64, if (fp4) 64 else 128) }, dtype)),
                .bias = Tensor.scalar(2, .bf16).broad(Shape.init(.{ .expert = 8, .d = 128 }, .bf16)),
                .tag = Shape.toTag(.dout),
                .quantization = if (fp4) .{
                    .scheme = .mxfp4,
                    .scales = scales.rename(.{ .block = .dout }).broad(Shape.init(.{ .expert = 8, .d = 128, .dout = 4 }, .u8)),
                } else null,
            };
            if (storage_dtype == .f4e2m1) {
                gate_up.weight = gate_up.weight.bitCast(.f4e2m1).reshape(.{ .expert = 8, .dout = 256, .d = 128 });
                down.weight = down.weight.bitCast(.f4e2m1).reshape(.{ .expert = 8, .d = 128, .dout = 128 });
                gate_up.quantization.?.scales = gate_up.quantization.?.scales.bitCast(.f8e8m0);
                down.quantization.?.scales = down.quantization.?.scales.bitCast(.f8e8m0);
            }
            const route = Tensor.arange(.{ .end = 2 }, .i32).reshape(.{ .t = 1, .topk = 2 })
                .broad(Shape.init(.{ .t = x.dim(.t), .topk = 2 }, .i32));
            return fusedExpertsBase(x, .{
                .ids = route.addConstant(2),
                .weights = route.convert(.f32).addConstant(1).scale(0.25),
                .global_num_experts = 8,
                .local_num_experts = 8,
            }, gate_up, down, layout, .{
                .routing_weight_placement = placement,
                .quantize_input = false,
                .activation = .{ .swiglu = .{} },
            });
        }
    };
    for ([_]DataType{ .bf16, .u8, .f4e2m1 }) |storage_dtype| {
        const fp4 = storage_dtype != .bf16;
        const tokens: i64 = if (storage_dtype == .u8) 17 else 1;
        const x: Tensor = .init(.{ .t = tokens, .d = 128 }, .bf16);
        const host = try zml.Slice.alloc(allocator, x.shape());
        defer host.free(allocator);
        for (host.items(zml.floats.BFloat16), 0..) |*value, i| {
            const block_factor: f32 = if (i % 64 < 32) 1 else 0.5;
            const lane_factor: f32 = if (i % 2 == 0) 1 else 0.5;
            value.* = .fromF32(if (fp4) block_factor * lane_factor / 128 else 1.0 / 128.0);
        }
        var input = try zml.Buffer.fromSlice(io, platform, host);
        defer input.deinit();
        for ([_]ProjectionLayout{ .concatenated, .row_interleaved_1 }) |layout| {
            for ([_]RoutingWeightPlacement{ .before_down, .after_down }) |placement| {
                var exe = try platform.compileFn(allocator, io, Local.forward, .{ x, layout, placement, storage_dtype }, .{});
                defer exe.deinit();
                var output = try exe.eval(allocator, io, .{input});
                defer output.deinit();
                var actual = try output.toSliceAlloc(allocator, io);
                defer actual.free(allocator);
                // The scaled even and odd inputs sum to 3/8 and 3/16. The down
                // weights are all one with block scales alternating 0.5 and 2.
                const gate: f32 = if (fp4) 0.5 * 0.375 + 1.5 * 0.1875 else 0.5;
                const up: f32 = if (fp4) 1.5 * 0.375 - 0.1875 else 1.5;
                const down_sum: f32 = if (fp4) 128 * 1.25 else 128;
                const activation = gate / (1 + @exp(-gate)) * up;
                // The two routes have weights 0.25 and 0.5. Bias distinguishes placement.
                const bias: f32 = if (placement == .before_down) 4 else 1.5;
                const expected = down_sum * activation * 0.75 + bias;
                for (actual.constItems(zml.floats.BFloat16)) |value| {
                    try std.testing.expectApproxEqAbs(expected, value.toF32(), 0.5);
                }
            }
        }
    }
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

/// Use ordinary BF16 dots for block-scaled MoE on oneAPI.
fn requiresBf16Dot(platform: *const zml.Platform, scheme: ?Quantization.Scheme) bool {
    return platform.target == .oneapi and (scheme == .nvfp4 or scheme == .mxfp4 or scheme == .mxfp8);
}

/// The launch configuration of a projection's GEMM.
fn launchConfig(platform: *const zml.Platform, scheme: ?Quantization.Scheme, num_tokens: i64) LaunchConfig {
    if (requiresBf16Dot(platform, scheme)) {
        return .{
            .block_size_m = 16,
            .block_size_n = if (scheme == .nvfp4) 64 else 32,
            .block_size_k = 64,
            .group_size_m = 1,
            .num_warps = 4,
            .num_stages = 1,
        };
    }
    var config = launchConfigForTokens(num_tokens);
    switch (scheme orelse return config) {
        // Each K tile spans one scale block.
        .fp8_block128 => config.block_size_k = 128,
        .fp8_block32 => config.block_size_k = 32,
        .nvfp4 => if (isNvfp4Supported(platform)) {
            config = nvfp4LaunchConfig(num_tokens);
        },
        .mxfp4, .mxfp8, .fp8_per_channel, .fp8_per_tensor => {},
    }
    return config;
}

/// NVFP4 expert weights stream best through long K tiles, with native FP4 MMAs (sm_120)
/// and without them (sm_103). Tuned on an RTX 5090 and a GB300 with Inkling-2-Mini's
/// experts, close to vLLM's sm_120 choice.
fn nvfp4LaunchConfig(num_tokens: i64) LaunchConfig {
    // Decode reads each routed expert for a row or two; prefill shares it across more.
    const block_size_m: usize = if (num_tokens <= 64) 16 else 64;
    return .{ .block_size_m = block_size_m, .block_size_n = 64, .block_size_k = 256, .group_size_m = 1, .num_warps = 4, .num_stages = 3 };
}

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

test "MoE launch config selects the nearest token bucket" {
    try std.testing.expectEqualDeep(launchConfigForTokens(4), launchConfigForTokens(6));
    try std.testing.expectEqualDeep(launchConfigForTokens(8), launchConfigForTokens(7));
    try std.testing.expectEqualDeep(launchConfigForTokens(1), launchConfigForTokens(0));
    try std.testing.expectEqualDeep(launchConfigForTokens(4096), launchConfigForTokens(8192));
    try std.testing.expectEqual(@as(usize, 64), launchConfigForTokens(16).group_size_m);
    try std.testing.expectEqual(@as(i32, 5), launchConfigForTokens(16).num_stages);
}

pub fn isAvailable(platform: *const zml.Platform) bool {
    if (platform.target != .cuda) return false;
    const cc = zml.platform.cuda.computeCapability(platform) orelse return false;
    return cc.major == 10;
}

/// NVFP4 uses a BF16 dot on oneAPI, native block-scaled MMA on SM120,
/// and Triton's decomposition of that MMA on SM89, SM10x and ROCm.
pub fn isNvfp4Supported(platform: *const zml.Platform) bool {
    if (requiresBf16Dot(platform, .nvfp4)) return true;
    return switch (platform.target) {
        .rocm => true,
        .cuda => {
            const cc = zml.platform.cuda.computeCapability(platform) orelse return false;
            return switch (cc.major) {
                8 => cc.minor >= 9,
                10, 12 => true,
                else => false,
            };
        },
        else => false,
    };
}

pub const Config = struct {
    tokens: i64,
    hidden: i64,
    intermediate: i64,
    experts: i64,
    global_experts: i64,
    topk: i64,
    expert_offset: i64 = 0,
    activation: Activation,
    /// Scale the activation before FP8 quantization, or scale the down result before reduction.
    routing_weight_placement: RoutingWeightPlacement = .before_down,

    pub fn validate(c: Config) !void {
        if (c.tokens <= 0 or
            c.experts <= 0 or
            c.topk <= 0 or c.topk > c.global_experts or
            c.expert_offset < 0 or c.expert_offset + c.experts > c.global_experts)
        {
            return error.InvalidRoutingShape;
        }

        if (c.hidden < 128 or @mod(c.hidden, 128) != 0 or
            c.intermediate < 128 or @mod(c.intermediate, 128) != 0)
        {
            return error.InvalidHiddenShape;
        }

        const limit: ?f32 = switch (c.activation) {
            .swiglu => |swiglu| swiglu.limit,
            .swiglu_step => |step| step.limit,
            .capped_swiglu => |caps| {
                if (!std.math.isFinite(caps.gate_cap) or caps.gate_cap <= 0 or
                    !std.math.isFinite(caps.up_cap) or caps.up_cap <= 0) return error.InvalidCap;
                return;
            },
            .relu2 => |params| {
                if (params.clamp) |cap| {
                    if (!std.math.isFinite(cap) or cap <= 0) return error.InvalidCap;
                }
                return;
            },
            .gelu, .relu, .silu, .geglu, .geglu_tanh => null,
        };
        if (limit) |l| if (!std.math.isFinite(l) or l < 0) return error.InvalidLimit;
    }
};

fn validateInputs(
    c: Config,
    input: zml.Tensor,
    ids: zml.Tensor,
    expert_weights: zml.Tensor,
    gate_up: zml.Tensor,
    gate_up_scales: zml.Tensor,
    down: zml.Tensor,
    down_scales: zml.Tensor,
) void {
    stdx.debug.assert(gate_up_scales.rank() == 3 and down_scales.rank() == 3, "Invalid MXFP4 tensor layout, expected gate_up_scales and down_scales to be rank 3, got {f} and {f}", .{ gate_up_scales, down_scales });

    const shapes = .{
        .input = zml.Shape.init(.{ c.tokens, c.hidden }, .bf16),
        .ids = zml.Shape.init(.{ c.tokens, c.topk }, .i32),
        .expert_weights = zml.Shape.init(.{ c.tokens, c.topk }, .f32),
        .gate_up = zml.Shape.init(.{ c.experts, c.activation.widthDivisor() * c.intermediate, @divExact(c.hidden, 2) }, .i8),
        .gate_up_scales = zml.Shape.init(.{ c.experts, c.activation.widthDivisor() * c.intermediate, gate_up_scales.dim(2) }, .f8e8m0),
        .down = zml.Shape.init(.{ c.experts, c.hidden, @divExact(c.intermediate, 2) }, .i8),
        .down_scales = zml.Shape.init(.{ c.experts, c.hidden, down_scales.dim(2) }, .f8e8m0),
    };

    stdx.debug.assert(input.shape().eql(shapes.input) and
        ids.shape().eql(shapes.ids) and
        expert_weights.shape().eql(shapes.expert_weights) and
        // Note: we accept both i8 and u8 for gate_up and down
        // TODO: we should instead use f4e2m1
        (gate_up.shape().eql(shapes.gate_up) or gate_up.shape().eql(shapes.gate_up.withDtype(.u8))) and
        gate_up_scales.shape().eql(shapes.gate_up_scales) and
        (down.shape().eql(shapes.down) or down.shape().eql(shapes.down.withDtype(.u8))) and
        down_scales.shape().eql(shapes.down_scales),
        \\Invalid MXFP4 tensor layout:
        \\ - expected input={f}, got {f}
        \\ - expected ids={f}, got {f}
        \\ - expected expert_weights={f}, got {f}
        \\ - expected gate_up={f}, got {f}
        \\ - expected gate_up_scales={f}, got {f}
        \\ - expected down={f}, got {f}
        \\ - expected down_scales={f}, got {f}
    , .{
        shapes.input, input, //
        shapes.ids, ids, //
        shapes.expert_weights, expert_weights, //
        shapes.gate_up, gate_up, //
        shapes.gate_up_scales, gate_up_scales, //
        shapes.down, down, //
        shapes.down_scales, down_scales, //
    });

    stdx.debug.assert(
        gate_up_scales.dim(2) >= @divTrunc(c.hidden, 32) and
            down_scales.dim(2) >= @divTrunc(c.intermediate, 32),
        "Invalid MXFP4 tensor layout, not enough scales, expected a ratio of at most 32 for config {}, got {f} and {f}",
        .{ c, gate_up_scales, down_scales },
    );
}

/// Row-major MXFP4 E2M1 weights and linear E8M0 block32 scales.
/// BF16 activations are quantized on the GPU to FP8 with per-32 E8M0 scales.
pub fn fusedExpertsMxfp4(
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    down: nn.Linear,
    opts: struct {
        activation: Activation,
        routing_weight_placement: RoutingWeightPlacement,
        /// Normalizes each route after the down projection; requires after_down.
        norm: ?Norm,
    },
) zml.Tensor {
    stdx.debug.assert(input.dtype() == .bf16, "triton backend only supports bf16 inputs, got {}", .{input.dtype()});
    stdx.debug.assert(gate_up.bias == null and down.bias == null, "triton backend does not support projection bias for MXFP4 experts on CUDA", .{});

    const gq = gate_up.quantization orelse @panic("triton backend requires gate_up quantization to be set");
    const dq = down.quantization orelse @panic("triton backend requires down quantization to be set");
    stdx.debug.assert(gq.scheme == .mxfp4 and dq.scheme == .mxfp4, "triton expects gate_up and down quantization scheme to be mxfp4, got {} and {}", .{ gq.scheme, dq.scheme });

    // Weight storage for mxfp4 in HF is expressed as u8 or i8
    stdx.debug.assert(gate_up.weight.dtype() == .u8 or gate_up.weight.dtype() == .i8, "triton expects gate_up weight dtype to be u8 or i8, got {}", .{gate_up.weight.dtype()});
    stdx.debug.assert(down.weight.dtype() == .u8 or down.weight.dtype() == .i8, "triton expects down weight dtype to be u8 or i8, got {}", .{gate_up.weight.dtype()});

    const topk = routing.ids.dim(.topk);
    const experts = gate_up.weight.dim(.expert);
    const hidden = down.weight.dim(1);
    const intermediate = down.weight.dim(2) * 2;
    const ids = routing.localIds().convert(.i32).reshape(.{ .token = .auto, .topk = topk });
    const tokens = ids.dim(.token);

    const x = input.reshape(.{ tokens, hidden });
    const scales = routing.weights.convert(.f32).reshape(.{ tokens, topk });

    const cfg: Config = .{
        .tokens = tokens,
        .hidden = hidden,
        .intermediate = intermediate,
        .experts = experts,
        .global_experts = routing.global_num_experts,
        .topk = topk,
        .activation = opts.activation,
        .routing_weight_placement = opts.routing_weight_placement,
    };

    cfg.validate() catch |err| std.debug.panic("Invalid MXFP4 MoE configuration {}: {}", .{ cfg, err });
    validateInputs(cfg, x, ids, scales, gate_up.weight, gq.scales, down.weight, dq.scales);

    const bn = 16;
    const bk = 512;

    const tile_count = kernels.tiles(cfg.tokens, cfg.topk, cfg.experts, bn);

    // Quantize activations
    const q = kernels.Quant.Kernel.call(
        .{ .x = x },
        .{
            .q = .init(.{ cfg.tokens, cfg.hidden }, .f8e4m3fn),
            .s = .init(.{ cfg.tokens, @divTrunc(cfg.hidden, 32) }, .u8),
        },
        .{
            .cfg = .{ .tokens = cfg.tokens, .hidden = cfg.hidden },
            .grid = .{ @intCast(@divTrunc(cfg.tokens + kernels.quantRows(cfg.tokens) - 1, kernels.quantRows(cfg.tokens))), @intCast(@divTrunc(cfg.hidden, 128)), 1 },
            .num_warps = 4,
            .num_stages = 1,
        },
    );

    const dummy = zml.Tensor.scalar(0, .i32);
    var map = dummy;
    var perm = dummy;
    var sched = dummy;

    if (cfg.tokens != 1) {
        const r = kernels.Route.Kernel.call(
            .{ .ids = ids },
            .{ .counts = .init(.{cfg.experts}, .i32), .pos = .init(.{cfg.tokens * cfg.topk}, .i32) },
            .{ .cfg = .{
                .tokens = cfg.tokens,
                .topk = cfg.topk,
                .expert_offset = cfg.expert_offset,
            }, .grid = .{ @intCast(cfg.experts), 1, 1 }, .num_warps = 4, .num_stages = 1 },
        );

        const s = kernels.Schedule.Kernel.call(
            .{ .ids = ids, .counts = r.counts, .pos = r.pos },
            .{ .map = .init(.{tile_count * bn}, .i32), .perm = .init(.{cfg.tokens * cfg.topk}, .i32), .sched = .init(.{2 * tile_count + 1}, .i32) },
            .{
                .cfg = .{
                    .tokens = cfg.tokens,
                    .topk = cfg.topk,
                    .expert_offset = cfg.expert_offset,
                    .experts = cfg.experts,
                    .capacity = tile_count,
                    .group = bn,
                },
                .grid = .{ @intCast(@divTrunc(cfg.tokens * cfg.topk + 127, 128)), 1, 1 },
                .num_warps = 4,
                .num_stages = 1,
            },
        );

        map = s.map;
        perm = s.perm;
        sched = s.sched;
    }

    const up_columns = kernels.upColumns(cfg.activation, cfg.tokens);
    const m = kernels.GateUp.Kernel.call(
        .{ .q = q.q, .s = q.s, .w = gate_up.weight.bitCast(.u8), .ws = gq.scales.bitCast(.u8), .ids = ids, .rw = scales, .map = map, .sched = sched },
        .{ .mid = .init(.{ tile_count * bn, cfg.intermediate }, .f8e4m3fn), .ms = .init(.{ tile_count * bn, @divTrunc(cfg.intermediate, 32) }, .u8) },
        .{
            .cfg = .{
                .tokens = cfg.tokens,
                .hidden = cfg.hidden,
                .intermediate = cfg.intermediate,
                .experts = cfg.experts,
                .topk = cfg.topk,
                .expert_offset = cfg.expert_offset,
                .activation = cfg.activation,
                .scale_stride = gq.scales.dim(2),
                .routing_weight_placement = cfg.routing_weight_placement,
                .bn = bn,
                .bk = bk,
            },
            .grid = .{ @intCast(@divTrunc(cfg.intermediate, up_columns)), @intCast(tile_count), 1 },
            .num_warps = if (cfg.tokens <= 8) 4 else 8,
            .num_stages = 2,
            .global_scratch_memory_size = @intCast(128 * @divTrunc(cfg.intermediate, up_columns) * tile_count),
        },
    );

    const d = kernels.Down.Kernel.call(
        .{ .mid = m.mid, .ms = m.ms, .w = down.weight.bitCast(.u8), .ws = dq.scales.bitCast(.u8), .ids = ids, .sched = sched },
        .{ .d = .init(.{ tile_count * bn, cfg.hidden }, .bf16) },
        .{
            .cfg = .{
                .tokens = cfg.tokens,
                .hidden = cfg.hidden,
                .intermediate = cfg.intermediate,
                .experts = cfg.experts,
                .topk = cfg.topk,
                .expert_offset = cfg.expert_offset,
                .activation = cfg.activation,
                .scale_stride = dq.scales.dim(2),
                .routing_weight_placement = cfg.routing_weight_placement,
                .bn = bn,
                .bk = bk,
            },
            .grid = .{ @intCast(@divTrunc(cfg.hidden, 128)), @intCast(tile_count), 1 },
            .num_warps = if (cfg.tokens <= 8) 4 else 8,
            .num_stages = 2,
            .global_scratch_memory_size = @intCast(128 * @divTrunc(cfg.hidden, 128) * tile_count),
        },
    );

    const rms: ?Norm.Rms = if (opts.norm) |norm| switch (norm) {
        .rms => |rms| rms,
    } else null;
    const norm_scale: ?Tensor = if (rms) |r| r.scale else null;
    const combine_cfg: kernels.Combine.Cfg = .{
        .tokens = cfg.tokens,
        .hidden = cfg.hidden,
        .topk = cfg.topk,
        .expert_offset = cfg.expert_offset,
        .experts = cfg.experts,
        .routing_weight_placement = cfg.routing_weight_placement,
        .bn = bn,
        .norm = if (rms) |r| .{
            .eps = r.eps,
            // Inside a shard, a per-expert scale holds the local experts, indexed like the weights.
            .scale = if (norm_scale) |scale| (if (scale.shape().hasTag(.expert) != null) .per_expert else .shared) else null,
        } else null,
    };
    const grid = kernels.Combine.grid(combine_cfg);
    const num_warps = kernels.Combine.numWarps(combine_cfg);
    const y = if (norm_scale) |scale| kernels.Combine.ScaledKernel.call(
        .{ .d = d.d, .ids = ids, .perm = perm, .rw = scales, .scale = scale.convert(.f32) },
        .{ .y = x.shape() },
        .{ .cfg = combine_cfg, .grid = grid, .num_warps = num_warps, .num_stages = 1 },
    ).y else kernels.Combine.Kernel.call(
        .{ .d = d.d, .ids = ids, .perm = perm, .rw = scales },
        .{ .y = x.shape() },
        .{ .cfg = combine_cfg, .grid = grid, .num_warps = num_warps, .num_stages = 1 },
    ).y;
    return y.reshape(input.shape().dims()).withTags(input.shape());
}

test "MXFP4 clamped relu2 matches base activation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (platform.target != .cuda) return error.SkipZigTest;

    const Local = struct {
        const Outputs = struct { actual: Tensor, expected: Tensor };

        fn forward(x: Tensor, w1: Tensor, s1: Tensor, w2: Tensor, s2: Tensor, ids: Tensor, weights: Tensor, clamp: f32) Outputs {
            const activation: Activation = .{ .relu2 = .{ .clamp = clamp } };
            const gate_up: nn.Linear = .{
                .weight = w1,
                .tag = Shape.toTag(.in),
                .quantization = .{ .scheme = .mxfp4, .scales = s1 },
            };
            const down: nn.Linear = .{
                .weight = w2,
                .tag = Shape.toTag(.mid),
                .quantization = .{ .scheme = .mxfp4, .scales = s2 },
            };
            const routing: LocalRouting = .{
                .ids = ids,
                .weights = weights,
                .global_num_experts = @intCast(w1.dim(.expert)),
                .local_num_experts = @intCast(w1.dim(.expert)),
            };
            const actual = fusedExpertsMxfp4(x, routing, gate_up, down, .{
                .activation = activation,
                .routing_weight_placement = .after_down,
                .norm = null,
            });
            const expected = fusedExpertsBase(x, routing, gate_up, down, .concatenated, .{
                .activation = activation,
                .quantize_input = false,
                .routing_weight_placement = .after_down,
            });
            return .{ .actual = actual, .expected = expected };
        }
    };

    const tokens: i64 = 17;
    const hidden: i64 = 256;
    const intermediate: i64 = 256;
    const experts: i64 = 4;
    const x: Tensor = .init(.{ .t = tokens, .d = hidden }, .bf16);
    const w1: Tensor = .init(.{ .expert = experts, .out = intermediate, .in = @divExact(hidden, 2) }, .u8);
    const s1: Tensor = .init(.{ .expert = experts, .out = intermediate, .sc = @divExact(hidden, 32) }, .f8e8m0);
    const w2: Tensor = .init(.{ .expert = experts, .out = hidden, .mid = @divExact(intermediate, 2) }, .u8);
    const s2: Tensor = .init(.{ .expert = experts, .out = hidden, .sc = @divExact(intermediate, 32) }, .f8e8m0);
    const ids: Tensor = .init(.{ .t = tokens, .topk = 1 }, .i32);
    const weights: Tensor = .init(.{ .t = tokens, .topk = 1 }, .f32);

    var exe = try platform.compileFn(allocator, io, Local.forward, .{ x, w1, s1, w2, s2, ids, weights, @as(f32, 0.5) }, .{});
    defer exe.deinit();

    var bufs: [7]zml.Buffer = undefined;
    var init_n: usize = 0;
    defer for (bufs[0..init_n]) |*b| b.deinit();
    const shapes = [_]Shape{ x.shape(), w1.shape(), s1.shape(), w2.shape(), s2.shape(), ids.shape(), weights.shape() };
    for (shapes, 0..) |shape, i| {
        const slice = try zml.Slice.alloc(allocator, shape);
        defer slice.free(allocator);
        for (0..shape.count()) |j| {
            switch (i) {
                0 => slice.items(zml.floats.BFloat16)[j] = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast((j * 7 + 3) % 13)) - 6)) / 4.0),
                1, 3 => slice.items(u8)[j] = @intCast(((j * 5 + 1) % 7) | (((j * 3 + 2) % 7) << 4)),
                2, 4 => slice.items(u8)[j] = 125, // 2^-2 = 0.25
                5 => slice.items(i32)[j] = @intCast(j % @as(usize, @intCast(experts))),
                6 => slice.items(f32)[j] = 0.75,
                else => unreachable,
            }
        }
        bufs[i] = try zml.Buffer.fromSlice(io, platform, slice);
        init_n += 1;
    }

    var output: zml.Bufferized(Local.Outputs) = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{ bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6] }, .{&output}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Local.Outputs, &output);
    try zml.testing.expectClose(io, output.expected, output.actual, .{ .absolute_tolerance = 0.1, .relative_tolerance = 0.05 });
}

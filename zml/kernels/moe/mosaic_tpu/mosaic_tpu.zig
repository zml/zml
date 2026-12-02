const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const stdx = @import("stdx");

const nn = @import("zml/nn");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const Activation = @import("zml/kernels/moe/api").Activation;
const GlobalOptions = @import("zml/kernels/moe/api").Options;
const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
pub const gmm_ep = @import("gmm_ep.zig");

const log = std.log.scoped(.@"zml/moe/mosaic_tpu");

var gate_up_transpose: std.atomic.Value(bool) = .init(false);
var down_transpose: std.atomic.Value(bool) = .init(false);

fn warningTranspose(flag: *std.atomic.Value(bool), projection_name: []const u8, expected_shape: []const u8) void {
    if (!flag.swap(true, .monotonic)) {
        log.warn("{s} MoE weights are transposed at runtime; weights must be loaded with the correct shape {s} to avoid the transpose at runtime.", .{ projection_name, expected_shape });
    }
}

fn canonicalizeGateUp(w1: Tensor, hidden_size: i64) !Tensor {
    if (w1.rank() != 3) return error.InvalidShape;

    if (w1.dim(1) == hidden_size) return w1.withTags(.{ .expert, .in, .out });
    if (w1.dim(2) == hidden_size) {
        warningTranspose(&gate_up_transpose, "gate_up_proj", "[expert, in, out]");
        return w1.withTags(.{ .expert, .out, .in }).transpose(.{ .expert, .in, .out });
    }
    return error.InvalidShape;
}

fn canonicalizeDown(w2: Tensor, hidden_size: i64, gate_up_out: i64) !Tensor {
    if (w2.rank() != 3) return error.InvalidShape;

    const mid_size = @divFloor(gate_up_out, 2);
    if (w2.dim(1) == mid_size and w2.dim(2) == hidden_size) return w2.withTags(.{ .expert, .mid, .out });
    if (w2.dim(1) == hidden_size and w2.dim(2) == mid_size) {
        warningTranspose(&down_transpose, "down_proj", "[expert, mid, out]");
        return w2.withTags(.{ .expert, .out, .mid }).transpose(.{ .expert, .mid, .out });
    }
    return error.InvalidShape;
}

fn histogramCounts(ids: Tensor, valid: Tensor, num_bins: i64) Tensor {
    const zeros = Tensor.zeroes(.init(.{ .expert = num_bins }, .i32));
    const safe_ids = ids.mask(valid, 0);
    const updates = valid.convert(.i32);
    return zeros.scatterSlices(
        .{ .expert = safe_ids },
        updates,
        .{
            .update_fn = Tensor.ScatterOpts.increment,
            .indices_are_unique = false,
        },
    );
}

fn alignSortedRowsByGroup(rows: Tensor, expert_ids_sorted: Tensor, valid_sorted: Tensor, group_sizes: Tensor, tile_m: i64) struct {
    rows: Tensor,
    group_sizes: Tensor,
    positions: Tensor,
} {
    const num_groups = group_sizes.dim(.expert);
    const routes = rows.dim(.token);
    const max_padded_rows = @divFloor(routes + @min(routes, num_groups) * (tile_m - 1) + tile_m - 1, tile_m) * tile_m;

    const group_ends = group_sizes.cumulativeSum(.expert);
    const group_starts = Tensor.concatenate(&.{
        Tensor.zeroes(.init(.{ .expert = 1 }, .i32)),
        group_ends.slice(.expert, .{ .end = num_groups - 1 }),
    }, .expert);

    const padded_group_sizes = group_sizes.addConstant(tile_m - 1).divByConst(tile_m).mul(Tensor.scalar(tile_m, .i32));
    const padded_group_ends = padded_group_sizes.cumulativeSum(.expert);
    const padded_group_starts = Tensor.concatenate(&.{
        Tensor.zeroes(.init(.{ .expert = 1 }, .i32)),
        padded_group_ends.slice(.expert, .{ .end = num_groups - 1 }),
    }, .expert);

    const logical_positions = Tensor.arange(.{ .end = rows.dim(.token) }, .i32).withTags(.{.token});
    const safe_ids = expert_ids_sorted.mask(valid_sorted, 0);
    const group_start_per_token = group_starts.gather(.{ .expert = safe_ids }, .{});
    const padded_group_start_per_token = padded_group_starts.gather(.{ .expert = safe_ids }, .{});
    const padded_positions = logical_positions.sub(group_start_per_token)
        .add(padded_group_start_per_token)
        .mask(valid_sorted, -1)
        .withTags(.{.token});

    const padded = Tensor.zeroes(rows.shape().setDim(.token, max_padded_rows))
        .scatterSlices(
        .{ .token = padded_positions },
        rows,
        .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
    );

    return .{
        .rows = padded,
        .group_sizes = padded_group_sizes,
        .positions = padded_positions,
    };
}

fn permuteSmallBatch(hidden: Tensor, sorted_route: Tensor, topk: i64) Tensor {
    const num_tokens = hidden.dim(.token);
    const num_routes = num_tokens * topk;

    const token_indices = Tensor.arange(.{ .end = num_tokens }, .i32)
        .withTags(.{.token})
        .repeat1d(.token, @intCast(topk))
        .rename(.{ .token = .route });
    const token_indices_sorted = token_indices.gather(.{ .route = sorted_route }, .{}).rename(.{ .perm = .route });

    const onehot_shape = zml.Shape.init(.{ .route = num_routes, .token_src = num_tokens }, .i32);
    const token_indices_2d = token_indices_sorted.insertAxes(.last, .{.token_src}).broad(onehot_shape);
    const source_tokens_2d = Tensor.arange(.{ .end = num_tokens }, .i32)
        .withTags(.{.token_src})
        .insertAxes(0, .{.route})
        .broad(onehot_shape);
    const onehot = token_indices_2d.cmp(.EQ, source_tokens_2d).convert(hidden.dtype());

    return onehot.dot(hidden.rename(.{ .token = .token_src }), .token_src).rename(.{ .route = .token });
}

fn gmmDType(dtype: zml.DataType) mtt.DType {
    return switch (zml.kernel.mosaic_tpu.from(dtype)) {
        .bf16 => .bf16,
        .f16 => .f16,
        .f32 => .f32,
        else => stdx.debug.panic("mosaic_tpu MoE expects bf16/f16/f32 tensors, got {}", .{dtype}),
    };
}

const Projection = struct {
    weight: Tensor,
    scales: ?Tensor = null,
    block_k: i64 = 1,
    block_n: i64 = 1,
    packed_fp4: bool = false,
    per_channel: bool = false,
    transposed_weights: bool = false,
    transposed_scales: bool = false,

    fn nativeMx4(self: Projection, dtype: zml.DataType) bool {
        return self.packed_fp4 and (dtype == .bf16 or dtype == .f8e4m3fn) and self.scales.?.dtype() == .i8;
    }

    fn columnTile(self: Projection, dtype: zml.DataType, k: i64, n: i64) i64 {
        if (self.nativeMx4(dtype) and self.transposed_weights and self.transposed_scales and dtype == .bf16) {
            return if (@mod(n, 512) == 0) 512 else if (@mod(n, 256) == 0) 256 else 128;
        }
        if (self.nativeMx4(dtype)) {
            // Leave at least half the 32 MiB VMEM budget for activations, scales, and accumulators.
            for ([_]i64{ 1024, 768 }) |width| {
                const weight_buffers_bytes = 3 * width * @divExact(k, 2);
                if (@mod(n, width) == 0 and weight_buffers_bytes <= 16 * 1024 * 1024) return width;
            }
        }
        return if (@mod(n, 512) == 0) 512 else if (@mod(n, 256) == 0) 256 else 128;
    }

    fn quantized(linear: nn.Linear, input_size: i64) Projection {
        const q = linear.quantization.?;
        stdx.debug.assert(!q.swizzled_scales and q.global_scale == null and q.input_scale == null, "Mosaic quantized experts require plain block scales", .{});
        const block_k: i64 = switch (q.scheme) {
            .mxfp4, .mxfp8, .fp8_block32 => 32,
            .fp8_block128 => 128,
            .fp8_per_channel => input_size,
            else => stdx.debug.panic("Unsupported Mosaic expert scheme {}", .{q.scheme}),
        };
        stdx.debug.assert(q.scheme == .fp8_block128 or @mod(input_size, block_k) == 0, "Mosaic {} experts require K divisible by {}, got {}", .{ q.scheme, block_k, input_size });
        const is_fp4 = q.scheme == .mxfp4;
        const transposed_weights = is_fp4 and linear.weight.dtype() == .i8 and
            linear.tag != zml.Shape.TagUnknown and linear.weight.shape().tag(1) == linear.tag;
        var w = if (transposed_weights)
            linear.weight.withTags(.{ .expert, .in, .out })
        else
            linear.weight.withTags(.{ .expert, .out, .in });
        if (is_fp4 and w.dtype() == .f4e2m1) {
            w = w.splitAxis(.in, .{ .byte = @divExact(w.dim(.in), 2), .nibble = 2 }).bitCast(.i8).rename(.{ .byte = .in });
        } else if (is_fp4 and w.dtype() == .u8) {
            w = w.bitCast(.i8);
        }
        stdx.debug.assert(if (is_fp4) w.dtype() == .i8 else w.dtype() == .f8e4m3fn, "Invalid {} expert weight type {}", .{ q.scheme, w.dtype() });
        stdx.debug.assert(w.dim(.in) == @divExact(input_size, @as(i64, if (is_fp4) 2 else 1)), "Invalid contracting dimension for {} expert weights {}", .{ q.scheme, w.shape() });
        const out = w.dim(.out);
        const mx = q.scheme == .mxfp4 or q.scheme == .mxfp8;
        const per_channel = q.scheme == .fp8_per_channel;
        const block_n = if (mx or per_channel) 1 else block_k;
        const transposed_scales = is_fp4 and q.scales.dtype() == .i8 and
            linear.tag != zml.Shape.TagUnknown and q.scales.shape().tag(1) == linear.tag;
        var scales = if (transposed_scales)
            q.scales.withTags(.{ .expert, .block_k, .block_n })
        else
            q.scales.withTags(.{ .expert, .block_n, .block_k });
        stdx.debug.assert(scales.dim(.expert) == w.dim(.expert) and scales.dim(.block_k) == @divFloor(input_size + block_k - 1, block_k) and scales.dim(.block_n) == @divFloor(out + block_n - 1, block_n), "Invalid {} expert scales {} for weights {}", .{ q.scheme, scales.shape(), w.shape() });
        if (per_channel) stdx.debug.assert(scales.dtype() == .f32, "Per-channel FP8 expert scales must be F32, got {}", .{scales.dtype()});
        switch (scales.dtype()) {
            .f8e8m0 => scales = scales.bitCast(.i8),
            .i8, .u8 => {
                stdx.debug.assert(mx, "Byte scales require MX expert weights, got {}", .{q.scheme});
                scales = scales.bitCast(.i8);
            },
            .f32, .bf16, .f16 => {},
            else => stdx.debug.panic("Unsupported {} expert scale type {}", .{ q.scheme, scales.dtype() }),
        }
        return .{ .weight = w, .scales = scales, .block_k = block_k, .block_n = block_n, .packed_fp4 = is_fp4, .per_channel = per_channel, .transposed_weights = transposed_weights, .transposed_scales = transposed_scales };
    }
};

pub fn callGmmEp(
    lhs: Tensor,
    rhs_k_n: Tensor,
    group_sizes: Tensor,
    out_dtype: zml.DataType,
    fuse_act: gmm_ep.Cfg.FuseAct,
) Tensor {
    return groupedProjection(lhs, .{ .weight = rhs_k_n }, group_sizes, out_dtype, fuse_act, 128, false);
}

fn groupedProjection(input: Tensor, projection: Projection, group_sizes: Tensor, result_dtype: zml.DataType, fuse_act: gmm_ep.Cfg.FuseAct, tile_m: i64, quantize_input: bool) Tensor {
    // Mosaic has no vector<f16> load on TPU7x. Widen exactly for the MXU
    // and round back at the original projection boundary.
    const lhs = if (input.dtype() == .f16) input.convert(.f32) else input;
    const rhs_k_n = if (projection.weight.dtype() == .f16) projection.weight.convert(.f32) else projection.weight;
    const out_dtype = if (result_dtype == .f16) zml.DataType.f32 else result_dtype;
    const k = lhs.dim(1);
    const n = rhs_k_n.dim(.out);
    const out_n = switch (fuse_act) {
        .none => n,
        .silu, .gelu => @divExact(n, 2),
    };
    const aligned_k = @divFloor(k + 127, 128) * 128;
    const aligned_n = if (fuse_act == .none) @divFloor(out_n + 127, 128) * 128 else out_n;

    var x = lhs;
    var w = rhs_k_n;
    var scales = projection.scales;
    if (scales != null and (k != aligned_k or n != aligned_n)) {
        // A DMA window spanning the logical row end must read defined padding.
        x = x.withTags(.{ .token, .in }).pad(0, .{ .in = Tensor.Pad{ .high = aligned_k - k } });
        const packed_width: i64 = if (projection.packed_fp4) 2 else 1;
        w = w.pad(0, .{ .in = Tensor.Pad{ .high = @divExact(aligned_k - k, packed_width) }, .out = Tensor.Pad{ .high = aligned_n - n } });
        scales = scales.?.pad(0, .{
            .block_k = Tensor.Pad{ .high = (if (projection.per_channel) @as(i64, 1) else @divExact(aligned_k, projection.block_k)) - scales.?.dim(.block_k) },
            .block_n = Tensor.Pad{ .high = @divExact(aligned_n, projection.block_n) - scales.?.dim(.block_n) },
        });
    }

    const row_scale = if (quantize_input) blk: {
        const values = x.withTags(.{ .token, .in }).convert(.f32);
        const scale = values.abs().max(.in).maximum(Tensor.scalar(1e-10, .f32)).divByConst(448);
        x = values.div(scale.broad(values.shape())).clamp(.scalar(-448, .f32), .scalar(448, .f32)).convert(.f8e4m3fn);
        break :blk scale;
    } else null;

    const cfg: gmm_ep.Cfg = .{
        .size_m = lhs.dim(.token),
        .size_k = if (scales != null) aligned_k else k,
        .size_n = if (scales != null) aligned_n else n,
        .size_group = rhs_k_n.dim(.expert),
        .size_lhs_group = group_sizes.dim(.expert),
        .tile_m = tile_m,
        .tile_k = aligned_k,
        .tile_n = if (projection.scales != null) projection.columnTile(if (quantize_input) .f8e4m3fn else lhs.dtype(), aligned_k, aligned_n) else if (fuse_act == .none) aligned_n else out_n,
        .lhs_dtype = if (quantize_input) .f8e4m3fn else gmmDType(lhs.dtype()),
        .rhs_dtype = if (projection.scales != null) zml.kernel.mosaic_tpu.from(rhs_k_n.dtype()) else gmmDType(rhs_k_n.dtype()),
        .block_k = if (projection.per_channel) aligned_k else if (projection.scales != null) projection.block_k else 0,
        .block_n = projection.block_n,
        .scale_dtype = if (scales) |block_scales| zml.kernel.mosaic_tpu.from(block_scales.dtype()) else .f32,
        .packed_fp4 = projection.packed_fp4,
        .transposed_weights = projection.transposed_weights,
        .transposed_scales = projection.transposed_scales,
        .out_dtype = gmmDType(out_dtype),
        .acc_dtype = .f32,
        .size_lhs_sublane = if (quantize_input) 32 else if (projection.transposed_weights and projection.transposed_scales and projection.packed_fp4 and @mod(tile_m, 16) == 0) 16 else 8,
        .fuse_act = fuse_act,
    };

    const inputs: gmm_ep.TpuKernel.Inputs = .{
        .group_sizes = group_sizes.withTags(.{.expert}),
        .group_offset = Tensor.zeroes(.init(.{1}, .i32)),
        .lhs = x,
        .rhs = w,
    };
    const out_shape = zml.Shape.init(.{ .token = lhs.dim(.token), .out = aligned_n }, out_dtype);
    const vmem_bytes = 32 * 1024 * 1024;
    const out = if (scales) |block_scales| gmm_ep.ScaledKernel.call(.{
        .group_sizes = inputs.group_sizes,
        .group_offset = inputs.group_offset,
        .lhs = x,
        .rhs = w,
        .scales = block_scales,
    }, .{ .out = out_shape }, .{ .cfg = cfg, .extras = .{ .vmem_limit_bytes = vmem_bytes } }).out else gmm_ep.TpuKernel.call(inputs, .{ .out = out_shape }, .{ .cfg = cfg, .extras = .{ .vmem_limit_bytes = vmem_bytes } }).out;

    const postscaled = if (row_scale) |scale| out.mul(scale.withTags(.{ .token, .out }).broad(out.shape())) else out;
    return postscaled.slice(.out, .{ .end = out_n }).convert(result_dtype);
}

fn nativeMx4RowTile(routes: i64, experts: i64, fp8_input: bool, fast_dual_mxu: bool) i64 {
    // Scale the row window with expected routes per expert. Dual-MXU bf16 requires tile_m % 16 == 0.
    var rows: i64 = if (fp8_input) 32 else if (fast_dual_mxu) 16 else 8;
    const max_rows: i64 = if (fp8_input) 64 else 128;
    while (rows < max_rows and rows * experts < 16 * routes) rows *= 2;
    return rows;
}

pub fn fusedExperts(
    hidden_states: zml.Tensor,
    routing: LocalRouting,
    gate_up_: nn.Linear,
    down_: nn.Linear,
    opts: GlobalOptions,
) zml.Tensor {
    const gate_scheme = gate_up_.quantizationScheme();
    const down_scheme = down_.quantizationScheme();
    if (opts.quantize_input) {
        stdx.debug.assert(gate_scheme == down_scheme and (gate_scheme == .fp8_per_channel or gate_scheme == .mxfp4), "Mosaic FP8 activations require two MXFP4 or two per-channel FP8 projections", .{});
    } else {
        stdx.debug.assert(gate_scheme != .fp8_per_channel and down_scheme != .fp8_per_channel, "Mosaic per-channel FP8 weights require FP8 activations", .{});
    }

    stdx.debug.assert(routing.ids.dtype() == .i32, "Mosaic MoE routing IDs must be i32, got {}", .{routing.ids.dtype()});
    stdx.debug.assert(switch (routing.weights.dtype()) {
        .bf16, .f16, .f32 => true,
        else => false,
    }, "Mosaic MoE routing weights must be floating point, got {}", .{routing.weights.dtype()});

    const tokens = hidden_states.dim(.t);
    const hidden = hidden_states.reshape(.{ .token = tokens, .in = hidden_states.dim(.d) });
    const gate_up: Projection = if (gate_up_.quantization != null) .quantized(gate_up_, hidden.dim(.in)) else .{ .weight = canonicalizeGateUp(gate_up_.weight, hidden.dim(.in)) catch @panic("Invalid Mosaic gate/up shape") };
    const mid = switch (opts.activation) {
        .silu, .relu, .gelu => gate_up.weight.dim(.out),
        else => @divExact(gate_up.weight.dim(.out), 2),
    };
    const down: Projection = if (down_.quantization != null) .quantized(down_, mid) else .{ .weight = canonicalizeDown(down_.weight, hidden.dim(.in), 2 * mid) catch @panic("Invalid Mosaic down shape") };
    if (opts.quantize_input and gate_scheme == .mxfp4) stdx.debug.assert(gate_up.scales.?.dtype() == .i8 and down.scales.?.dtype() == .i8, "Symmetric FP8 from MXFP4 requires E8M0 scales", .{});
    stdx.debug.assert(gate_up.weight.dim(.expert) == down.weight.dim(.expert), "Mosaic MoE gate/up and down projections must have the same local expert count", .{});
    stdx.debug.assert(down.weight.dim(.out) == hidden.dim(.in), "Mosaic MoE down projection must restore the hidden width", .{});
    const weights = routing.weights.reshape(.{ .token = tokens, .topk = routing.weights.dim(.topk) });
    const ids = routing.localIds().reshape(.{ .token = tokens, .topk = routing.ids.dim(.topk) });

    const flat_ids = ids.transpose(.{ .topk, .token }).flatten().withTags(.{.route});
    const flat_weights = weights.transpose(.{ .topk, .token }).flatten().withTags(.{.route});
    const local_route_mask = flat_ids.cmp(.GE, .scalar(0, .i32)).logical(.AND, flat_ids.cmp(.LT, .scalar(routing.local_num_experts, .i32)));
    // Sort remote/invalid routes after all local experts (sentinel = local_num_experts) so they
    // never count into group_sizes[0] and never execute fake expert 0 in gmm_ep.
    const flat_ids_sort = flat_ids.mask(local_route_mask, @as(i32, @intCast(routing.local_num_experts)));

    const sorted_route = flat_ids_sort.argsort(.route, .{ .descending = false }).rename(.{ .route = .perm });
    const hidden_sorted = if (tokens == 1)
        hidden.broad(hidden.shape().setDim(.token, ids.dim(.topk)))
    else if (routing.expert_start != null)
        permuteSmallBatch(hidden, sorted_route, ids.dim(.topk))
    else blk: {
        // If not sharded, we can save the sort + gather by just repeating the hidden states for each expert and gathering with the sorted route
        const hidden_repeated = hidden.repeat1d(.token, @intCast(ids.dim(.topk))).rename(.{ .token = .route });
        break :blk hidden_repeated.gather(.{ .route = sorted_route }, .{}).rename(.{ .perm = .token });
    };
    const expert_ids_sorted = flat_ids_sort.gather(.{ .route = sorted_route }, .{}).rename(.{ .perm = .token });
    const local_route_mask_sorted = local_route_mask.gather(.{ .route = sorted_route }, .{}).rename(.{ .perm = .token });
    const router_weights_sorted = flat_weights.gather(.{ .route = sorted_route }, .{}).rename(.{ .perm = .token });

    const group_sizes = histogramCounts(flat_ids_sort, local_route_mask, gate_up.weight.dim(.expert));
    const activation_dtype: zml.DataType = if (opts.quantize_input) .f8e4m3fn else hidden.dtype();
    const fast_dual_mxu = !opts.quantize_input and gate_up.transposed_weights and gate_up.transposed_scales and down.transposed_weights and down.transposed_scales;
    const tile_m: i64 = if (gate_up.nativeMx4(activation_dtype) and down.nativeMx4(activation_dtype))
        nativeMx4RowTile(tokens * ids.dim(.topk), routing.global_num_experts, opts.quantize_input, fast_dual_mxu)
    else if (opts.quantize_input) 32 else if (gate_up.scales == null) 128 else if (tokens < 128) 8 else 32;
    const aligned_hidden = alignSortedRowsByGroup(hidden_sorted, expert_ids_sorted, local_route_mask_sorted, group_sizes, tile_m);
    const gather_pos_1 = aligned_hidden.positions.mask(local_route_mask_sorted, 0).rename(.{ .token = .route });

    const act_preserves_zero = switch (opts.activation) {
        .swiglu => |s| (s.bias orelse 0) == 0,
        else => true,
    };
    // Keep activations in the already-aligned layout between gate_up and down when no
    // per-expert gate_up bias is present, eliminating a gather and a full second scatter.
    const fuse_aligned_intermediate = gate_up_.bias == null and
        (opts.routing_weight_placement == .before_down or act_preserves_zero);

    var down_out = if (fuse_aligned_intermediate) blk: {
        const gate_up_aligned = groupedProjection(aligned_hidden.rows, gate_up, aligned_hidden.group_sizes, if (gate_up.scales != null) .f32 else hidden.dtype(), .none, tile_m, opts.quantize_input);
        const projected = if (gate_up.scales != null) gate_up_aligned.convert(hidden.dtype()).optimizationBarrier() else gate_up_aligned;
        var activated = opts.activation.applyActivation(projected, .concatenated);
        if (opts.routing_weight_placement == .before_down) {
            const aligned_weights = Tensor.zeroes(.init(.{ .token = aligned_hidden.rows.dim(.token) }, router_weights_sorted.dtype()))
                .scatterSlices(
                .{ .token = aligned_hidden.positions },
                router_weights_sorted.mask(local_route_mask_sorted, 0),
                .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
            );
            activated = activated.mul(aligned_weights.convert(activated.dtype()).broad(activated.shape()));
        }
        if (down.scales != null) activated = activated.convert(hidden.dtype());
        if (opts.quantize_input) activated = activated.optimizationBarrier();
        break :blk groupedProjection(activated, down, aligned_hidden.group_sizes, if (down.scales != null) .f32 else hidden.dtype(), .none, tile_m, opts.quantize_input)
            .gather(.{ .token = gather_pos_1 }, .{})
            .rename(.{ .route = .token });
    } else blk: {
        var gate_up_out = groupedProjection(aligned_hidden.rows, gate_up, aligned_hidden.group_sizes, if (gate_up.scales != null) .f32 else hidden.dtype(), .none, tile_m, opts.quantize_input)
            .gather(.{ .token = gather_pos_1 }, .{})
            .rename(.{ .route = .token });
        gate_up_out = gate_up_out.mask(local_route_mask_sorted.broad(gate_up_out.shape().withDtype(.bool)), 0);

        if (gate_up_.bias) |bias| {
            const bias_per_token = bias.withTags(.{ .expert, .out }).gather(.{ .expert = expert_ids_sorted.mask(local_route_mask_sorted, 0) }, .{});
            gate_up_out = gate_up_out.add(bias_per_token.convert(gate_up_out.dtype()));
        }

        const projected = if (gate_up.scales != null) gate_up_out.convert(hidden.dtype()).optimizationBarrier() else gate_up_out;
        var activated = opts.activation.applyActivation(projected, .concatenated);
        if (opts.routing_weight_placement == .before_down) activated = activated.mul(router_weights_sorted.convert(activated.dtype()).broad(activated.shape()));
        if (down.scales != null) activated = activated.convert(hidden.dtype());
        if (opts.quantize_input) activated = activated.optimizationBarrier();

        const aligned_activated = alignSortedRowsByGroup(activated, expert_ids_sorted, local_route_mask_sorted, group_sizes, tile_m);
        const gather_pos_2 = aligned_activated.positions.mask(local_route_mask_sorted, 0).rename(.{ .token = .route });
        break :blk groupedProjection(aligned_activated.rows, down, aligned_activated.group_sizes, if (down.scales != null) .f32 else hidden.dtype(), .none, tile_m, opts.quantize_input)
            .gather(.{ .token = gather_pos_2 }, .{})
            .rename(.{ .route = .token });
    };

    if (down_.bias) |bias| {
        const bias_per_token = bias.withTags(.{ .expert, .out }).gather(.{ .expert = expert_ids_sorted.mask(local_route_mask_sorted, 0) }, .{});
        down_out = down_out.add(bias_per_token.convert(down_out.dtype()));
    }

    if (opts.routing_weight_placement == .after_down) down_out = down_out.mul(router_weights_sorted.convert(down_out.dtype()).broad(down_out.shape()));
    // Mask after the bias and routing weight so an invalid route always contributes zero.
    const weighted = down_out.mask(local_route_mask_sorted.broad(down_out.shape().withDtype(.bool)), 0).convert(hidden.dtype());

    const combined = if (tokens == 1)
        if (down.scales != null) weighted.convert(.f32).sum(.token).squeeze(.token).convert(hidden.dtype()) else weighted.sum(.token).squeeze(.token)
    else blk: {
        const restore_indices = sorted_route.argsort(.perm, .{ .descending = false }).rename(.{ .perm = .restore });
        const unsorted = weighted.gather(.{ .token = restore_indices }, .{}).rename(.{ .restore = .route });
        const restored = unsorted.reshape(.{ .topk = ids.dim(.topk), .token = hidden.dim(.token), .out = down.weight.dim(.out) });
        break :blk if (down.scales != null) restored.convert(.f32).sum(.topk).squeeze(.topk).convert(hidden.dtype()) else restored.sum(.topk).squeeze(.topk);
    };
    return combined.reshape(.{ .t = tokens, .d = down.weight.dim(.out) });
}

const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const GlobalOptions = @import("zml/kernels/moe/api").Options;
const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
const mtt = @import("dsl/mosaic_tpu/builder");
const nn = @import("zml/nn");
const stdx = @import("stdx");
const zml = @import("zml/core");
const Tensor = zml.Tensor;

pub const gmm_ep = @import("gmm_ep.zig");

pub const Capability = zml.platform.tpu.ComputeCapability;

/// Whether Mosaic TPU MoE can execute unquantized experts on this TPU generation.
pub fn supportsCapability(cap: Capability) bool {
    return cap.supportsMatmul(.bf16, .bf16) and cap.smemCapacityBytes() >= 256 * 1024;
}

/// Whether Mosaic TPU MoE supports quantized MX/FP8 expert kernels on this TPU generation.
pub fn supportsQuantized(cap: Capability) bool {
    return supportsCapability(cap) and cap.supportsMatmul(.f8e4m3fn, .f8e4m3fn);
}

pub fn isAvailable(platform: *const zml.Platform) bool {
    return platform.target == .tpu and supportsCapability(zml.platform.tpu.computeCapability(platform));
}

fn canonicalizeProjection(cap: Capability, projection: nn.Linear, dtype: zml.DataType) !struct { weight: Tensor, transposed_weights: bool } {
    const weight = projection.weight;
    if (weight.rank() != 3) return error.InvalidShape;
    const expert_axis = weight.shape().hasTag(.expert) orelse return error.InvalidShape;
    const input_axis = weight.shape().hasTag(projection.tag) orelse return error.InvalidShape;
    if (expert_axis == input_axis) return error.InvalidShape;
    const output_axis = 3 - expert_axis - input_axis;
    const w_cast = if (weight.dtype() == dtype) weight else weight.convert(dtype);
    // Keep checkpoint `[expert, out, in]` layout untransposed when MXU-tile aligned so
    // `gmm_ep` uses hardware `transpose_rhs = true` without copying expert weights at runtime.
    const in_dim = w_cast.dim(input_axis);
    const out_dim = w_cast.dim(output_axis);
    const row_align: i64 = if (dtype == .bf16) cap.sublaneTiling(.bf16) else cap.numSublanes();
    if (expert_axis == 0 and output_axis == 1 and input_axis == 2 and
        @mod(out_dim, row_align) == 0 and @mod(in_dim, cap.numLanes()) == 0)
    {
        return .{ .weight = w_cast.withTags(.{ .expert, .out, .in }), .transposed_weights = false };
    }
    return .{
        .weight = w_cast.transpose(.{ expert_axis, input_axis, output_axis }).withTags(.{ .expert, .in, .out }),
        .transposed_weights = true,
    };
}

fn histogramCounts(ids: Tensor, valid: Tensor, num_bins: i64) Tensor {
    const routes = ids.dim(0);
    // Avoid offloading tiny per-layer routing histograms (e.g. 32 experts x <=1024 routes)
    // to SparseCore over HBM; a direct VPU equality reduction stays in VMEM.
    if (num_bins * routes <= 65536) {
        const shape: zml.Shape = .init(.{ .expert = num_bins, .route = routes }, .i32);
        const bins = Tensor.iota(shape, .expert);
        const ids_b = ids.withTags(.{.route}).insertAxes(0, .{.expert}).broad(shape);
        const valid_b = valid.withTags(.{.route}).insertAxes(0, .{.expert}).broad(shape.withDtype(.bool));
        return ids_b.cmp(.EQ, bins).logical(.AND, valid_b).convert(.i32).sum(.route).squeeze(.route);
    }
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

const AlignedGroupLayout = struct {
    group_sizes: Tensor,
    /// Aligned row of each sorted route, or -1 for invalid and remote routes. Scatters to these
    /// rows rely on XLA dropping the out-of-bounds updates: only the in-bounds rows are unique.
    positions: Tensor,
    max_padded_rows: i64,
};

fn computeAlignedGroupLayout(cap: Capability, routes: i64, expert_ids_sorted: Tensor, valid_sorted: Tensor, group_sizes: Tensor, tile_m: i64, row_align: i64) AlignedGroupLayout {
    const lanes: i64 = cap.numLanes();
    const sublanes: i64 = cap.numSublanes();
    const num_groups = group_sizes.dim(.expert);
    const raw_max = @divCeil(routes + @min(routes, num_groups) * (tile_m - 1), tile_m) * tile_m;
    const max_padded_rows = @divCeil(raw_max, row_align) * row_align;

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

    const group_offset = padded_group_starts.sub(group_starts);
    const table_chunks = @divCeil(num_groups, lanes);
    const table_pad = table_chunks * lanes - num_groups;
    const offset_padded = if (table_pad > 0)
        group_offset.pad(0, .{ .expert = Tensor.Pad{ .high = table_pad } })
    else
        group_offset;
    const offset_table = offset_padded
        .reshape(.{ .chunk = table_chunks, .sublane = 1, .c = lanes })
        .broad(.init(.{ .chunk = table_chunks, .sublane = sublanes, .c = lanes }, .i32))
        .merge(.{ .r = .{ .chunk, .sublane } });

    const routes_rows = @divCeil(@divCeil(routes, lanes), sublanes) * sublanes;
    const routes_pad = routes_rows * lanes - routes;
    const invalid_id: i32 = @intCast(num_groups);
    const ids_masked = expert_ids_sorted.mask(valid_sorted, invalid_id);
    const ids_padded = if (routes_pad > 0)
        ids_masked.pad(invalid_id, .{ .token = Tensor.Pad{ .high = routes_pad } })
    else
        ids_masked;
    const vmem_cap: i64 = @intCast(cap.vmemCapacityBytes());
    const buf_bytes: i64 = @intCast(
        zml.kernel.mosaic_tpu.vmemBufferBytes(cap, @intCast(table_chunks * sublanes), @intCast(lanes), .i32) +
            2 * zml.kernel.mosaic_tpu.vmemBufferBytes(cap, @intCast(routes_rows), @intCast(lanes), .i32),
    );
    const aligned_pos_vmem = @min(vmem_cap, @max(@divFloor(vmem_cap, 16), buf_bytes + 1024 * 1024));
    const pos_2d = gmm_ep.AlignedPositionsKernel.call(.{
        .group_offset = offset_table,
        .expert_ids = ids_padded.reshape(.{ .r = routes_rows, .c = lanes }),
    }, .{ .positions = zml.Shape.init(.{ .r = routes_rows, .c = lanes }, .i32) }, .{
        .cfg = .{
            .routes_rows = routes_rows,
            .table_chunks = table_chunks,
            .num_groups = num_groups,
            .capability = cap,
        },
        .extras = .{ .vmem_limit_bytes = aligned_pos_vmem },
    }).positions;
    const pos_flat = pos_2d.reshape(.{ .token = routes_rows * lanes });
    const padded_positions = if (routes_pad > 0) pos_flat.slice(.token, .{ .end = routes }) else pos_flat;

    return .{
        .group_sizes = padded_group_sizes,
        .positions = padded_positions,
        .max_padded_rows = max_padded_rows,
    };
}

fn alignSortedRowsByGroup(cap: Capability, rows: Tensor, expert_ids_sorted: Tensor, valid_sorted: Tensor, group_sizes: Tensor, tile_m: i64) struct {
    rows: Tensor,
    group_sizes: Tensor,
    positions: Tensor,
} {
    const layout = computeAlignedGroupLayout(cap, rows.dim(.token), expert_ids_sorted, valid_sorted, group_sizes, tile_m, tile_m);
    const padded = Tensor.zeroes(rows.shape().setDim(.token, layout.max_padded_rows))
        .scatterSlices(
        .{ .token = layout.positions },
        rows,
        .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
    );

    return .{
        .rows = padded,
        .group_sizes = layout.group_sizes,
        .positions = layout.positions,
    };
}

/// Places each sorted route's token row in its expert's tile-aligned group with one gather
/// from `[hidden; 0]`: padding rows read the trailing zero row.
fn alignHiddenByGroup(
    cap: Capability,
    hidden: Tensor,
    sorted_route: Tensor,
    expert_ids_sorted: Tensor,
    valid_sorted: Tensor,
    group_sizes: Tensor,
    router_weights_sorted: ?Tensor,
    topk: i64,
    emit_route_pos: bool,
    tile_m: i64,
    row_align: i64,
) struct {
    rows: Tensor,
    group_sizes: Tensor,
    positions: Tensor,
    padded_token_ids: ?Tensor,
    aligned_weights: ?Tensor,
    route_pos: ?Tensor,
} {
    const tokens = hidden.dim(.token);
    const routes = sorted_route.dim(.perm);
    const layout = computeAlignedGroupLayout(cap, routes, expert_ids_sorted, valid_sorted, group_sizes, tile_m, row_align);
    if (tokens == 1) {
        const padded_valid = Tensor.zeroes(.init(.{ .token = layout.max_padded_rows }, .i32))
            .scatterSlices(
                .{ .token = layout.positions },
                valid_sorted.convert(.i32),
                .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
            ).cmp(.NE, .scalar(0, .i32));
        const padded_shape = hidden.shape().setDim(.token, layout.max_padded_rows);
        return .{
            .rows = hidden.broad(padded_shape).mask(padded_valid.broad(padded_shape.withDtype(.bool)), 0),
            .group_sizes = layout.group_sizes,
            .positions = layout.positions,
            .padded_token_ids = null,
            .aligned_weights = null,
            .route_pos = null,
        };
    }
    const hidden_dim = hidden.dim(.in);
    const use_sc_gather = gmm_ep.supportsSparseCoreActiveRows(cap) and
        hidden.dtype() == .bf16 and
        tokens >= 128 and
        @mod(tokens, 2) == 0 and
        @mod(hidden_dim, 128) == 0 and
        @mod(tile_m, 16) == 0 and
        @mod(layout.max_padded_rows, 16) == 0;
    if (use_sc_gather) {
        const size_group = layout.group_sizes.dim(.expert);
        const group_pad = std.mem.alignForward(i64, size_group, 16);
        const gs_pad = if (group_pad > size_group)
            layout.group_sizes.withTags(.{.expert}).pad(0, .{ .expert = Tensor.Pad{ .high = group_pad - size_group } })
        else
            layout.group_sizes.withTags(.{.expert});
        const padded_token_ids, const aligned_weights, const route_pos = if (router_weights_sorted) |rw_sorted| blk: {
            const raw_gs_pad = if (group_pad > size_group)
                group_sizes.withTags(.{.expert}).pad(0, .{ .expert = Tensor.Pad{ .high = group_pad - size_group } })
            else
                group_sizes.withTags(.{.expert});
            const routes_pad = std.mem.alignForward(i64, routes, 64);
            const pos_pad = if (routes_pad > routes)
                layout.positions.withTags(.{.token}).pad(-1, .{ .token = Tensor.Pad{ .high = routes_pad - routes } })
            else
                layout.positions.withTags(.{.token});
            const rt_pad = if (routes_pad > routes)
                sorted_route.withTags(.{.perm}).pad(0, .{ .perm = Tensor.Pad{ .high = routes_pad - routes } })
            else
                sorted_route.withTags(.{.perm});
            const rw_f32 = rw_sorted.convert(.f32).withTags(.{.token});
            const rw_pad = if (routes_pad > routes)
                rw_f32.pad(0, .{ .token = Tensor.Pad{ .high = routes_pad - routes } })
            else
                rw_f32;
            const topk_stride = std.mem.alignForward(i64, topk, 8);
            const tokens_pad = std.mem.alignForward(i64, tokens, 16);
            const route_pos_len: i64 = if (emit_route_pos) tokens_pad * topk_stride else 16;
            const res = gmm_ep.ScatterRouteMetaScKernel.call(.{
                .raw_group_sizes = raw_gs_pad,
                .positions = pos_pad,
                .sorted_route = rt_pad,
                .router_weights = rw_pad,
                .padded_token_ids_in = Tensor.scalar(@as(i32, @intCast(tokens)), .i32).broad(.init(.{ .token = layout.max_padded_rows }, .i32)),
                .aligned_weights_in = Tensor.zeroes(.init(.{ .token = layout.max_padded_rows }, .f32)),
                .route_pos_in = Tensor.scalar(@as(i32, -1), .i32).broad(.init(.{ .pos = route_pos_len }, .i32)),
            }, .{
                .padded_token_ids = zml.Shape.init(.{ .token = layout.max_padded_rows }, .i32),
                .aligned_weights = zml.Shape.init(.{ .token = layout.max_padded_rows }, .f32),
                .route_pos = zml.Shape.init(.{ .pos = route_pos_len }, .i32),
            }, .{
                .cfg = .{
                    .tokens = tokens,
                    .routes_pad = routes_pad,
                    .size_m = layout.max_padded_rows,
                    .size_group = size_group,
                    .group_pad = group_pad,
                    .route_pos_len = route_pos_len,
                    .topk_stride = topk_stride,
                    .emit_route_pos = emit_route_pos,
                },
                .extras = .{
                    .device_type = .sparsecore,
                    .tiling = .compact,
                    .output_operand_aliases = .{
                        .padded_token_ids = .padded_token_ids_in,
                        .aligned_weights = .aligned_weights_in,
                        .route_pos = .route_pos_in,
                    },
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm, .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{ .hbm, .hbm, .hbm },
                    .disable_bounds_checks = true,
                    .disable_semaphore_checks = true,
                },
            });
            const aw = if (rw_sorted.dtype() == .f32) res.aligned_weights else res.aligned_weights.convert(rw_sorted.dtype());
            break :blk .{ res.padded_token_ids, @as(?Tensor, aw), if (emit_route_pos) @as(?Tensor, res.route_pos) else null };
        } else blk: {
            const token_indices_sorted = sorted_route.remainderConst(tokens).rename(.{ .perm = .token });
            const sentinel = Tensor.scalar(@as(i32, @intCast(tokens)), .i32);
            const ptids = sentinel.broad(.init(.{ .token = layout.max_padded_rows }, .i32))
                .scatterSlices(
                .{ .token = layout.positions },
                token_indices_sorted,
                .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
            );
            break :blk .{ ptids, null, null };
        };
        const padded_rows = gmm_ep.GatherActiveRowsScKernel.call(.{
            .group_sizes = gs_pad,
            .padded_token_ids = padded_token_ids,
            .src = hidden,
        }, .{
            .out = zml.Shape.init(.{ .token = layout.max_padded_rows, .in = hidden_dim }, .bf16),
        }, .{
            .cfg = .{
                .tokens = tokens,
                .size_m = layout.max_padded_rows,
                .hidden_dim = hidden_dim,
                .size_group = size_group,
                .group_pad = group_pad,
            },
            .extras = .{
                .device_type = .sparsecore,
                .tiling = .compact,
                .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
                .output_memory_spaces = &.{.hbm},
                .disable_bounds_checks = true,
                .disable_semaphore_checks = true,
            },
        }).out;
        return .{
            .rows = padded_rows,
            .group_sizes = layout.group_sizes,
            .positions = layout.positions,
            .padded_token_ids = padded_token_ids,
            .aligned_weights = aligned_weights,
            .route_pos = route_pos,
        };
    }
    // `flat_ids` is `[topk, token]` flattened, so flat route `r` belongs to token `r % tokens`.
    const token_indices_sorted = sorted_route.remainderConst(tokens).rename(.{ .perm = .token });
    const sentinel = Tensor.scalar(@as(i32, @intCast(tokens)), .i32);
    const padded_token_ids = sentinel.broad(.init(.{ .token = layout.max_padded_rows }, .i32))
        .scatterSlices(
        .{ .token = layout.positions },
        token_indices_sorted,
        .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
    );
    const zero_row = Tensor.zeroes(hidden.shape().setDim(.token, 1));
    const hidden_with_zero = Tensor.concatenate(&.{ hidden, zero_row }, .token);
    const padded_rows = hidden_with_zero.gather(.{ .token = padded_token_ids.rename(.{ .token = .padded }) }, .{}).rename(.{ .padded = .token });
    return .{
        .rows = padded_rows,
        .group_sizes = layout.group_sizes,
        .positions = layout.positions,
        .padded_token_ids = padded_token_ids,
        .aligned_weights = null,
        .route_pos = null,
    };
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
    global_scale: ?Tensor = null,
    block_k: i64 = 1,
    block_n: i64 = 1,
    packed_fp4: bool = false,
    transposed_weights: bool = false,
    transposed_scales: bool = false,

    fn nativeMx4(self: Projection, dtype: zml.DataType) bool {
        return self.packed_fp4 and (dtype == .bf16 or dtype == .f8e4m3fn) and self.scales.?.dtype() == .i8;
    }

    fn fastDualMxuBf16(self: Projection, dtype: zml.DataType) bool {
        if (dtype != .bf16 or self.transposed_weights != self.transposed_scales) return false;
        if (!self.packed_fp4 and self.weight.dtype() != .f8e4m3fn) return false;
        const input_k = self.weight.dim(.in) * @as(i64, if (self.packed_fp4) 2 else 1);
        if (input_k < 256 or @mod(input_k, 128) != 0) return false;
        const s_dt = self.scales.?.dtype();
        if (!self.packed_fp4 and s_dt == .f32 and self.block_k == 128 and self.block_n == 128 and
            @mod(self.weight.dim(.out), 256) == 0) return true;
        if (!self.transposed_weights) return false;
        return (s_dt == .i8 and self.block_k == 32 and self.block_n == 1) or
            (self.packed_fp4 and (s_dt == .f8e4m3fn or s_dt == .f32) and self.block_k == 16 and self.block_n == 1);
    }

    fn quantized(linear: nn.Linear, input_size: i64) Projection {
        const q = linear.quantization.?;
        stdx.debug.assert(!q.swizzled_scales and (q.scheme == .nvfp4 or (q.global_scale == null and q.input_scale == null)), "Mosaic quantized experts require plain block scales", .{});
        const block_k: i64 = switch (q.scheme) {
            .nvfp4 => 16,
            .mxfp4, .mxfp8, .fp8_block32 => 32,
            .fp8_block128 => 128,
            else => stdx.debug.panic("Unsupported Mosaic expert scheme {}", .{q.scheme}),
        };
        stdx.debug.assert(q.scheme == .fp8_block128 or @mod(input_size, block_k) == 0, "Mosaic {} experts require K divisible by {}, got {}", .{ q.scheme, block_k, input_size });
        const is_fp4 = q.scheme == .mxfp4 or q.scheme == .nvfp4;
        const is_mxfp8 = q.scheme == .mxfp8;
        const is_fp8_b128 = q.scheme == .fp8_block128;
        var transposed_weights = ((is_fp4 and linear.weight.dtype() == .i8) or ((is_mxfp8 or is_fp8_b128) and linear.weight.dtype() == .f8e4m3fn)) and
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
        const out = w.dim(.out);
        const fast_fp8_b128_shape = is_fp8_b128 and @mod(input_size, 128) == 0 and input_size >= 256 and @mod(out, 256) == 0;
        if ((q.scheme == .nvfp4 or (is_mxfp8 and @mod(input_size, 128) == 0 and input_size >= 256)) and !transposed_weights) {
            w = w.transpose(.{ .expert, .in, .out });
            transposed_weights = true;
        }
        stdx.debug.assert(if (is_fp4) w.dtype() == .i8 else w.dtype() == .f8e4m3fn, "Invalid {} expert weight type {}", .{ q.scheme, w.dtype() });
        stdx.debug.assert(w.dim(.in) == @divExact(input_size, @as(i64, if (is_fp4) 2 else 1)), "Invalid contracting dimension for {} expert weights {}", .{ q.scheme, w.shape() });
        const mx = q.scheme == .mxfp4 or is_mxfp8 or q.scheme == .nvfp4;
        const block_n = if (mx) 1 else block_k;
        var transposed_scales = ((is_fp4 and (q.scales.dtype() == .i8 or q.scheme == .nvfp4)) or
            (is_mxfp8 and q.scales.dtype() == .i8) or
            (is_fp8_b128 and (q.scales.dtype() == .f32 or q.scales.dtype() == .bf16))) and
            linear.tag != zml.Shape.TagUnknown and q.scales.shape().tag(1) == linear.tag;
        var scales = if (transposed_scales)
            q.scales.withTags(.{ .expert, .block_k, .block_n })
        else
            q.scales.withTags(.{ .expert, .block_n, .block_k });
        const expected_bk = @divCeil(input_size, block_k);
        const expected_bn = @divCeil(out, block_n);
        const valid_bk = scales.dim(.block_k) == expected_bk or
            (transposed_scales and (scales.dtype() == .i8 or scales.dtype() == .f8e4m3fn) and scales.dim(.block_k) == std.mem.alignForward(i64, expected_bk, 32)) or
            (is_fp8_b128 and scales.dim(.block_k) == std.mem.alignForward(i64, expected_bk, if (transposed_scales) 8 else 128));
        const valid_bn = scales.dim(.block_n) == expected_bn or
            (is_fp8_b128 and scales.dim(.block_n) == std.mem.alignForward(i64, expected_bn, if (transposed_scales) 128 else 8));
        stdx.debug.assert(scales.dim(.expert) == w.dim(.expert) and valid_bk and valid_bn, "Invalid {} expert scales {} for weights {}", .{ q.scheme, scales.shape(), w.shape() });
        var global_scale: ?Tensor = null;
        if (q.scheme == .nvfp4) {
            // Keep checkpoint `.f8e4m3fn` scales native (1B vs 4B F32) and apply per-expert
            // `global_scale` once in the FP32 MXU epilogue via SMEM scalar prefetch.
            if (q.global_scale) |gs| {
                const mult = gs.asMultiplier().convert(.f32);
                global_scale = if (mult.shape().count() == 1)
                    mult.asScalar().broad(.init(.{ .expert = w.dim(.expert) }, .f32))
                else
                    mult.reshape(.{ .expert = w.dim(.expert) });
            }
            if (!transposed_scales) {
                scales = scales.transpose(.{ .expert, .block_k, .block_n });
                transposed_scales = true;
            }
        } else {
            switch (scales.dtype()) {
                .f8e8m0 => scales = scales.bitCast(.i8),
                .i8, .u8 => {
                    stdx.debug.assert(mx, "Byte scales require MX expert weights, got {}", .{q.scheme});
                    scales = scales.bitCast(.i8);
                },
                .f32, .bf16, .f16 => {},
                else => stdx.debug.panic("Unsupported {} expert scale type {}", .{ q.scheme, scales.dtype() }),
            }
            if (is_mxfp8 and transposed_weights and !transposed_scales and scales.dtype() == .i8) {
                scales = scales.transpose(.{ .expert, .block_k, .block_n });
                transposed_scales = true;
            } else if (fast_fp8_b128_shape) {
                if (scales.dtype() != .f32) scales = scales.convert(.f32);
                if (transposed_scales != transposed_weights) {
                    scales = if (transposed_weights)
                        scales.transpose(.{ .expert, .block_k, .block_n })
                    else
                        scales.transpose(.{ .expert, .block_n, .block_k });
                    transposed_scales = transposed_weights;
                }
            }
        }
        return .{ .weight = w, .scales = scales, .global_scale = global_scale, .block_k = block_k, .block_n = block_n, .packed_fp4 = is_fp4, .transposed_weights = transposed_weights, .transposed_scales = transposed_scales };
    }
};

/// VMEM budget for two buffers of dual-MXU MXFP4 weight tiles (24 MiB on 64 MiB VMEM).
fn fastMx4WeightVmem(cap: Capability) i64 {
    return @divFloor(@as(i64, @intCast(cap.vmemCapacityBytes())) * 3, 8);
}

/// Picks the scaled kernel's weight column tile from the rest of `cfg`.
fn scaledColumnTile(cfg: gmm_ep.Cfg) i64 {
    const n = cfg.size_n;
    const cap = cfg.capability;
    const lanes: i64 = cap.numLanes();
    const mxu_cols: i64 = cap.mxuColumnSize();
    const dual_cols = 2 * mxu_cols;
    // Weight + scale bytes per output column.
    const column_bytes = if (cfg.packed_fp4) @divExact(cfg.size_k, 2) else cfg.size_k;
    const scale_col_bytes: i64 = if (cfg.block_k != 0)
        @divCeil(cfg.scaleKRows() * @as(i64, if (cfg.scale_dtype == .f32) 4 else 1), cfg.block_n)
    else
        0;
    const total_col_bytes = column_bytes + scale_col_bytes;
    const fast_weight_vmem = fastMx4WeightVmem(cap);
    if (gmm_ep.canUseFastMx4Bf16(cfg)) {
        if (cfg.fuse_act == .silu) {
            const mid = @divExact(n, 2);
            if (!gmm_ep.isFp8Block128(cfg)) return mid;
            if (3 * total_col_bytes * n <= fast_weight_vmem) return mid;
            for ([_]i64{ 4, 3, 2, 1 }) |mult| {
                const width = mult * mxu_cols;
                if (width <= mid and @mod(mid, width) == 0 and 3 * total_col_bytes * (2 * width) <= fast_weight_vmem) return width;
            }
            return mxu_cols;
        }
        if (gmm_ep.isFp8Block128(cfg)) {
            if (@mod(n, mxu_cols) == 0 and 3 * total_col_bytes * n <= fast_weight_vmem) return n;
            for ([_]i64{ 5, 4, 3, 2, 1 }) |mult| {
                const width = mult * dual_cols;
                if (@mod(n, width) == 0 and 3 * total_col_bytes * width <= fast_weight_vmem) return width;
            }
        }
        if (@mod(n, mxu_cols) == 0 and 2 * total_col_bytes * n <= fast_weight_vmem) return n;
        for ([_]i64{ 5, 4, 3, 2, 1 }) |mult| {
            const width = mult * dual_cols;
            if (@mod(n, width) == 0 and 2 * total_col_bytes * width <= fast_weight_vmem) return width;
        }
    } else if (cfg.packed_fp4 and cfg.scale_dtype == .i8 and (cfg.lhs_dtype == .bf16 or cfg.lhs_dtype == .f8e4m3fn)) {
        // Leave at least half the default VMEM budget (16 MiB on 64 MiB VMEM) for activations, scales, and accumulators.
        const weight_vmem_half = @divFloor(@as(i64, @intCast(cap.vmemCapacityBytes())), 4);
        for ([_]i64{ 4, 3 }) |mult| {
            const width = mult * mxu_cols;
            if (@mod(n, width) == 0 and 3 * width * column_bytes <= weight_vmem_half) return width;
        }
    }
    return if (@mod(n, dual_cols) == 0) dual_cols else if (@mod(n, mxu_cols) == 0) mxu_cols else lanes;
}

const SwigluParams = struct {
    limit: ?f32 = null,
    bias: ?f32 = null,
};

fn groupedProjection(cap: Capability, input: Tensor, projection: Projection, group_sizes: Tensor, result_dtype: zml.DataType, fuse_act: gmm_ep.Cfg.FuseAct, swiglu: SwigluParams, route_weights: ?Tensor, tile_m: i64, quantize_input: bool) Tensor {
    // Mosaic has no vector<f16> load on TPU. Widen exactly for the MXU
    // and round back at the original projection boundary.
    const lhs = if (input.dtype() == .f16) input.convert(.f32) else input;
    const rhs_k_n = if (projection.weight.dtype() == .f16) projection.weight.convert(.f32) else projection.weight;
    const out_dtype = if (result_dtype == .f16) zml.DataType.f32 else result_dtype;
    const k = lhs.dim(1);
    const n = rhs_k_n.dim(.out);
    const out_n = switch (fuse_act) {
        .none => n,
        .silu => @divExact(n, 2),
    };
    const lanes: i64 = cap.numLanes();
    const sublanes: i64 = cap.numSublanes();
    const bf16_sublane: i64 = cap.sublaneTiling(.bf16);
    const aligned_k = @divCeil(k, lanes) * lanes;
    const aligned_n = if (fuse_act == .none) @divCeil(out_n, lanes) * lanes else out_n;
    const rhs_aligned_n = if (fuse_act == .none) aligned_n else n;

    var x = lhs;
    var w = rhs_k_n;
    var scales = projection.scales;
    if (scales != null and (k != aligned_k or n != rhs_aligned_n)) {
        // A DMA window spanning the logical row end must read defined padding.
        x = x.withTags(.{ .token, .in }).pad(0, .{ .in = Tensor.Pad{ .high = aligned_k - k } });
        const packed_width: i64 = if (projection.packed_fp4) 2 else 1;
        w = w.pad(0, .{ .in = Tensor.Pad{ .high = @divExact(aligned_k - k, packed_width) }, .out = Tensor.Pad{ .high = rhs_aligned_n - n } });
        scales = scales.?.pad(0, .{
            .block_k = Tensor.Pad{ .high = @max(@as(i64, 0), @divExact(aligned_k, projection.block_k) - scales.?.dim(.block_k)) },
            .block_n = Tensor.Pad{ .high = @divExact(rhs_aligned_n, projection.block_n) - scales.?.dim(.block_n) },
        });
    }
    if (scales) |*s| {
        if (projection.transposed_scales and
            ((s.dtype() == .i8 and projection.block_k == 32) or (s.dtype() == .f8e4m3fn and projection.block_k == 16)) and
            @mod(s.dim(.block_k), 32) != 0)
        {
            const aligned_bk = std.mem.alignForward(i64, s.dim(.block_k), 32);
            s.* = s.pad(0, .{ .block_k = Tensor.Pad{ .high = aligned_bk - s.dim(.block_k) } });
        } else if (projection.transposed_scales == projection.transposed_weights and !projection.packed_fp4 and
            projection.block_k == 128 and projection.block_n == 128 and s.dtype() == .f32 and
            aligned_k >= 256 and @mod(out_n, 256) == 0 and @mod(tile_m, bf16_sublane) == 0)
        {
            const aligned_bk = std.mem.alignForward(i64, s.dim(.block_k), if (projection.transposed_scales) sublanes else lanes);
            const aligned_bn = std.mem.alignForward(i64, s.dim(.block_n), if (projection.transposed_scales) lanes else sublanes);
            if (aligned_bk > s.dim(.block_k) or aligned_bn > s.dim(.block_n)) {
                s.* = s.pad(0, .{
                    .block_k = Tensor.Pad{ .high = aligned_bk - s.dim(.block_k) },
                    .block_n = Tensor.Pad{ .high = aligned_bn - s.dim(.block_n) },
                });
            }
        }
    }

    const row_scale = if (quantize_input) blk: {
        const values = x.withTags(.{ .token, .in }).convert(.f32);
        const scale = values.abs().max(.in).maximum(Tensor.scalar(1e-10, .f32)).divByConst(448);
        x = values.div(scale.broad(values.shape())).clamp(.scalar(-448, .f32), .scalar(448, .f32)).convert(.f8e4m3fn);
        break :blk scale;
    } else null;

    const weight_rows: i64 = if (route_weights != null) @divCeil(@divCeil(lhs.dim(.token), lanes), sublanes) * sublanes else 0;
    const rw_2d: ?Tensor = if (route_weights) |rw| blk: {
        const w_pad = weight_rows * lanes - lhs.dim(.token);
        const rw_f32 = rw.convert(.f32);
        const padded = if (w_pad > 0) rw_f32.pad(0, .{ .token = Tensor.Pad{ .high = w_pad } }) else rw_f32;
        break :blk padded.reshape(.{ .r = weight_rows, .c = lanes });
    } else null;

    var cfg: gmm_ep.Cfg = .{
        .size_m = lhs.dim(.token),
        .size_k = if (scales != null) aligned_k else k,
        .size_n = if (scales != null) rhs_aligned_n else n,
        .size_group = rhs_k_n.dim(.expert),
        .size_lhs_group = group_sizes.dim(.expert),
        .tile_m = tile_m,
        .tile_k = aligned_k,
        .tile_n = aligned_n,
        .lhs_dtype = if (quantize_input) .f8e4m3fn else gmmDType(lhs.dtype()),
        .rhs_dtype = if (projection.scales != null) zml.kernel.mosaic_tpu.from(rhs_k_n.dtype()) else gmmDType(rhs_k_n.dtype()),
        .block_k = if (projection.scales != null) projection.block_k else 0,
        .block_n = projection.block_n,
        .scale_k_rows = if (scales) |block_scales| block_scales.dim(.block_k) else 0,
        .scale_n_cols = if (scales) |block_scales| block_scales.dim(.block_n) else 0,
        .scale_dtype = if (scales) |block_scales| zml.kernel.mosaic_tpu.from(block_scales.dtype()) else .f32,
        .packed_fp4 = projection.packed_fp4,
        .transposed_weights = projection.transposed_weights,
        .transposed_scales = projection.transposed_scales,
        .out_dtype = gmmDType(out_dtype),
        .acc_dtype = .f32,
        .size_lhs_sublane = if (quantize_input)
            @as(i64, cap.sublaneTiling(.f8e4m3fn))
        else if (projection.fastDualMxuBf16(lhs.dtype()) and @mod(tile_m, bf16_sublane) == 0)
            bf16_sublane
        else
            sublanes,
        .fuse_act = fuse_act,
        .has_route_weights = rw_2d != null,
        .has_global_scale = projection.global_scale != null,
        .weight_rows = weight_rows,
        .swiglu_limit = swiglu.limit,
        .swiglu_bias = swiglu.bias,
        .capability = cap,
    };
    if (scales != null) cfg.tile_n = scaledColumnTile(cfg);

    const expert_group_sizes = group_sizes.withTags(.{.expert});
    const group_offset = Tensor.zeroes(.init(.{1}, .i32));
    const gs_smem: ?Tensor = if (projection.global_scale) |gs| gs.convert(.f32).reshape(.{rhs_k_n.dim(.expert)}).bitCast(.i32) else null;
    const out_shape = zml.Shape.init(.{ .token = lhs.dim(.token), .out = aligned_n }, out_dtype);
    const vmem_cap: i64 = @intCast(cap.vmemCapacityBytes());
    const vmem_bytes: i64 = if (cfg.rhsTileN() > 4 * @as(i64, cap.mxuColumnSize())) @divFloor(vmem_cap * 3, 4) else @divFloor(vmem_cap, 2);
    const out = if (scales) |block_scales|
        if (gs_smem) |gs|
            if (rw_2d) |rw|
                gmm_ep.ScaledWeightedGlobalKernel.call(.{ .group_sizes = expert_group_sizes, .group_offset = group_offset, .global_scale = gs, .lhs = x, .rhs = w, .scales = block_scales, .route_weights = rw }, .{ .out = out_shape }, .{ .cfg = cfg, .extras = .{ .vmem_limit_bytes = vmem_bytes } }).out
            else
                gmm_ep.ScaledGlobalKernel.call(.{ .group_sizes = expert_group_sizes, .group_offset = group_offset, .global_scale = gs, .lhs = x, .rhs = w, .scales = block_scales }, .{ .out = out_shape }, .{ .cfg = cfg, .extras = .{ .vmem_limit_bytes = vmem_bytes } }).out
        else if (rw_2d) |rw|
            gmm_ep.ScaledWeightedKernel.call(.{ .group_sizes = expert_group_sizes, .group_offset = group_offset, .lhs = x, .rhs = w, .scales = block_scales, .route_weights = rw }, .{ .out = out_shape }, .{ .cfg = cfg, .extras = .{ .vmem_limit_bytes = vmem_bytes } }).out
        else
            gmm_ep.ScaledKernel.call(.{ .group_sizes = expert_group_sizes, .group_offset = group_offset, .lhs = x, .rhs = w, .scales = block_scales }, .{ .out = out_shape }, .{ .cfg = cfg, .extras = .{ .vmem_limit_bytes = vmem_bytes } }).out
    else
        gmm_ep.TpuKernel.call(.{ .group_sizes = expert_group_sizes, .group_offset = group_offset, .lhs = x, .rhs = w }, .{ .out = out_shape }, .{ .cfg = cfg, .extras = .{ .vmem_limit_bytes = vmem_bytes } }).out;

    const postscaled = if (row_scale) |scale| out.mul(scale.withTags(.{ .token, .out }).broad(out.shape())) else out;
    return postscaled.slice(.out, .{ .end = out_n }).convert(result_dtype);
}

fn nativeMx4RowTile(cap: Capability, routes: i64, experts: i64, local_experts: i64, fp8_input: bool, fast_dual_mxu: bool) i64 {
    // The dual-MXU bf16 path is bound by weight reads and dequantization, so a taller row tile
    // costs little on cold experts and saves re-dequantizing weights for hot prefill experts.
    if (fast_dual_mxu and !fp8_input and local_experts <= 128) {
        if (routes >= 24576) return 128;
        if (routes >= 3072) return 64;
        if (routes >= 1536) return 32;
        return 16;
    }
    // Scale the row window with expected routes per expert (~2x mean routes/expert).
    // Dual-MXU bf16 requires tile_m % sublaneTiling(.bf16) == 0.
    var rows: i64 = if (fp8_input)
        @as(i64, cap.sublaneTiling(.f8e4m3fn))
    else if (fast_dual_mxu)
        @as(i64, cap.sublaneTiling(.bf16))
    else
        @as(i64, cap.numSublanes());
    const max_rows: i64 = if (fp8_input) @max(rows, 64) else @max(rows, 128);
    while (rows < max_rows and rows * experts < 2 * routes) rows *= 2;
    return rows;
}

/// Only the dual-MXU path fuses SwiGLU, so this must imply `gmm_ep.canUseFastMx4Bf16` for gate/up.
fn canFuseMx4Swiglu(cap: Capability, gate_up: Projection, activation: Activation, hidden_dtype: zml.DataType, k: i64, mid: i64, tile_m: i64, quantize_input: bool) bool {
    if (!gmm_ep.supportsDualMxuMx4(cap)) return false;
    if (quantize_input or hidden_dtype != .bf16) return false;
    if (!gate_up.fastDualMxuBf16(hidden_dtype)) return false;
    const s_dt = gate_up.scales.?.dtype();
    const is_fp8_b128 = !gate_up.packed_fp4 and gate_up.block_k == 128 and gate_up.block_n == 128 and s_dt == .f32;
    if (!is_fp8_b128 and s_dt != .i8 and s_dt != .f8e4m3fn) return false;
    switch (activation) {
        .swiglu => |s| if (s.scale != null) return false,
        else => return false,
    }
    const lanes: i64 = cap.numLanes();
    const mxu_cols: i64 = cap.mxuColumnSize();
    const bf16_tile: i64 = cap.sublaneTiling(.bf16);
    const aligned_k = @divCeil(k, lanes) * lanes;
    if (@mod(aligned_k, 128) != 0 or aligned_k < 256 or @mod(mid, mxu_cols) != 0 or @mod(tile_m, bf16_tile) != 0) return false;
    if (is_fp8_b128) return true;
    const elem_div: i64 = if (gate_up.packed_fp4) 2 else 1;
    const scale_col_bytes = std.mem.alignForward(i64, @divExact(aligned_k, gate_up.block_k), 32);
    return 2 * (@divExact(aligned_k, elem_div) + scale_col_bytes) * (2 * mid) <= fastMx4WeightVmem(cap);
}

pub fn fusedExperts(
    hidden_states: zml.Tensor,
    routing: LocalRouting,
    gate_up_: nn.Linear,
    down_: nn.Linear,
    opts: GlobalOptions,
) zml.Tensor {
    const platform = zml.Compiler.current().platform;
    const cap: Capability = if (platform.target == .tpu) zml.platform.tpu.computeCapability(platform) else .v7x;
    const gate_scheme = gate_up_.quantizationScheme();
    const down_scheme = down_.quantizationScheme();
    // Only MXFP4 experts on TPUs with native FP8 matmul have an FP8 activation kernel.
    const quantize_input = opts.quantize_input and gate_scheme == .mxfp4 and cap.supportsMatmul(.f8e4m3fn, .f8e4m3fn);
    if (quantize_input) {
        stdx.debug.assert(down_scheme == .mxfp4, "Mosaic FP8 activations require two MXFP4 projections", .{});
    }

    stdx.debug.assert(routing.ids.dtype() == .i32, "Mosaic MoE routing IDs must be i32, got {}", .{routing.ids.dtype()});
    stdx.debug.assert(switch (routing.weights.dtype()) {
        .bf16, .f16, .f32 => true,
        else => false,
    }, "Mosaic MoE routing weights must be floating point, got {}", .{routing.weights.dtype()});

    const tokens = hidden_states.dim(.t);
    const hidden = hidden_states.reshape(.{ .token = tokens, .in = hidden_states.dim(.d) });
    const gate_up: Projection = if (gate_up_.quantization != null)
        .quantized(gate_up_, hidden.dim(.in))
    else blk: {
        const c = canonicalizeProjection(cap, gate_up_, hidden.dtype()) catch |e| stdx.debug.panic("Invalid Mosaic gate/up weights {f}: {}", .{ gate_up_.weight.shape(), e });
        break :blk .{ .weight = c.weight, .transposed_weights = c.transposed_weights };
    };
    const mid = @divExact(gate_up.weight.dim(.out), opts.activation.widthDivisor());
    const down: Projection = if (down_.quantization != null)
        .quantized(down_, mid)
    else blk: {
        const c = canonicalizeProjection(cap, down_, hidden.dtype()) catch |e| stdx.debug.panic("Invalid Mosaic down weights {f}: {}", .{ down_.weight.shape(), e });
        break :blk .{ .weight = c.weight.rename(.{ .in = .mid }), .transposed_weights = c.transposed_weights };
    };
    if (quantize_input and gate_scheme == .mxfp4) stdx.debug.assert(gate_up.scales.?.dtype() == .i8 and down.scales.?.dtype() == .i8, "Symmetric FP8 from MXFP4 requires E8M0 scales", .{});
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
    const expert_ids_sorted = flat_ids_sort.gather(.{ .route = sorted_route }, .{}).rename(.{ .perm = .token });
    // Derive sorted validity directly from `expert_ids_sorted` (remote routes were masked to
    // `local_num_experts`) to avoid offloading a 1D `pred` gather to SparseCore.
    const local_route_mask_sorted = expert_ids_sorted.cmp(.LT, .scalar(@as(i32, @intCast(routing.local_num_experts)), .i32));
    const router_weights_sorted = flat_weights.gather(.{ .route = sorted_route }, .{}).rename(.{ .perm = .token });

    const group_sizes = histogramCounts(flat_ids_sort, local_route_mask, gate_up.weight.dim(.expert));
    const activation_dtype: zml.DataType = if (quantize_input) .f8e4m3fn else hidden.dtype();
    const fast_dual_mxu = gmm_ep.supportsDualMxuMx4(cap) and !quantize_input and gate_up.fastDualMxuBf16(activation_dtype) and down.fastDualMxuBf16(activation_dtype);
    const lanes: i64 = cap.numLanes();
    const sublanes: i64 = cap.numSublanes();
    const tile_m: i64 = if (fast_dual_mxu or (gate_up.nativeMx4(activation_dtype) and down.nativeMx4(activation_dtype)))
        nativeMx4RowTile(cap, tokens * ids.dim(.topk), routing.global_num_experts, gate_up.weight.dim(.expert), quantize_input, fast_dual_mxu)
    else if (quantize_input)
        @as(i64, cap.sublaneTiling(.f8e4m3fn))
    else if (gate_up.scales == null) blk: {
        // Scale unquantized BF16/F32 row tile with expected routes per expert (~2x mean)
        // so small batches do not pad every active expert to 128 rows.
        var rows: i64 = if (hidden.dtype() == .bf16) @as(i64, cap.sublaneTiling(.bf16)) else sublanes;
        const routes = tokens * ids.dim(.topk);
        while (rows < lanes and rows * routing.global_num_experts < 2 * routes) rows *= 2;
        break :blk rows;
    } else if (tokens < lanes)
        sublanes
    else
        @max(sublanes, @as(i64, 32));

    const act_preserves_zero = switch (opts.activation) {
        .swiglu => |s| (s.bias orelse 0) == 0,
        else => true,
    };
    // Keep activations in the already-aligned layout between gate_up and down when no
    // per-expert gate_up bias is present, eliminating a gather and a full second scatter.
    const fuse_aligned_intermediate = gate_up_.bias == null and
        (opts.routing_weight_placement == .before_down or act_preserves_zero);
    const fuse_swiglu = fuse_aligned_intermediate and canFuseMx4Swiglu(cap, gate_up, opts.activation, hidden.dtype(), hidden.dim(.in), mid, tile_m, quantize_input);
    const has_per_route_norm = opts.normalize.per_route_after_down != null;
    const down_out_dim = down.weight.dim(.out);
    const fuse_down_route_weights = fuse_aligned_intermediate and fast_dual_mxu and !has_per_route_norm and
        hidden.dtype() == .bf16 and down_.bias == null and
        opts.routing_weight_placement == .after_down and
        @mod(down_out_dim, @as(i64, cap.mxuColumnSize())) == 0 and
        tile_m <= 128 and @mod(128, tile_m) == 0;
    const fast_bf16_down_out = !has_per_route_norm and (fast_dual_mxu or down.scales == null) and hidden.dtype() == .bf16 and down_.bias == null and
        (opts.routing_weight_placement == .before_down or down.scales == null or fuse_down_route_weights);
    const use_sc_combine_kernel = gmm_ep.supportsSparseCoreActiveRows(cap) and fuse_aligned_intermediate and fast_bf16_down_out and
        tokens >= 256 and @mod(down_out_dim, 128) == 0 and @mod(tile_m, 16) == 0;
    const use_combine_kernel = !use_sc_combine_kernel and gmm_ep.supportsCombineTokens(cap) and fuse_aligned_intermediate and fast_bf16_down_out and
        tokens > 1 and tokens <= 1024 and @mod(down_out_dim, @as(i64, cap.mxuColumnSize())) == 0 and @mod(tile_m, @as(i64, cap.sublaneTiling(.bf16))) == 0;
    const need_aligned_weights = fuse_aligned_intermediate and
        (opts.routing_weight_placement == .before_down or fuse_down_route_weights or (fast_bf16_down_out and tokens > 1));

    const aligned_hidden = alignHiddenByGroup(
        cap,
        hidden,
        sorted_route,
        expert_ids_sorted,
        local_route_mask_sorted,
        group_sizes,
        if (need_aligned_weights) router_weights_sorted else null,
        ids.dim(.topk),
        use_sc_combine_kernel,
        tile_m,
        if (use_combine_kernel) lanes else tile_m,
    );
    const gather_pos_1 = aligned_hidden.positions.mask(local_route_mask_sorted, 0).rename(.{ .token = .route });

    var down_out = if (fuse_aligned_intermediate) blk: {
        const fuse_route_weights = fuse_swiglu and opts.routing_weight_placement == .before_down and tile_m <= 128 and @mod(128, tile_m) == 0;
        const aligned_weights: ?Tensor = if (need_aligned_weights)
            aligned_hidden.aligned_weights orelse Tensor.zeroes(.init(.{ .token = aligned_hidden.rows.dim(.token) }, router_weights_sorted.dtype()))
                .scatterSlices(
                .{ .token = aligned_hidden.positions },
                router_weights_sorted.mask(local_route_mask_sorted, 0),
                .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
            )
        else
            null;
        var activated = if (fuse_swiglu)
            groupedProjection(
                cap,
                aligned_hidden.rows,
                gate_up,
                aligned_hidden.group_sizes,
                hidden.dtype(),
                .silu,
                .{ .limit = opts.activation.swiglu.limit, .bias = opts.activation.swiglu.bias },
                if (fuse_route_weights) aligned_weights else null,
                tile_m,
                quantize_input,
            )
        else act_blk: {
            const gate_up_out_dtype = if (gate_up.scales == null or (fast_dual_mxu and hidden.dtype() == .bf16)) hidden.dtype() else zml.DataType.f32;
            const gate_up_aligned = groupedProjection(cap, aligned_hidden.rows, gate_up, aligned_hidden.group_sizes, gate_up_out_dtype, .none, .{}, null, tile_m, quantize_input);
            const projected = if (gate_up.scales != null and gate_up_out_dtype != hidden.dtype()) gate_up_aligned.convert(hidden.dtype()).optimizationBarrier() else gate_up_aligned;
            break :act_blk opts.activation.applyActivation(projected, .concatenated);
        };
        if (opts.routing_weight_placement == .before_down and !fuse_route_weights) {
            if (fuse_swiglu) {
                activated = activated.convert(.f32)
                    .mul(aligned_weights.?.convert(.f32).broad(activated.shape().withDtype(.f32)))
                    .convert(hidden.dtype());
            } else {
                activated = activated.mul(aligned_weights.?.convert(activated.dtype()).broad(activated.shape()));
            }
        }
        if (!fuse_swiglu) {
            if (down.scales != null or down_.bias == null) activated = activated.convert(hidden.dtype());
            if (quantize_input) activated = activated.optimizationBarrier();
        }
        const down_out_dtype = if (fast_bf16_down_out or (has_per_route_norm and fast_dual_mxu and hidden.dtype() == .bf16 and down_.bias == null) or (down.scales == null and down_.bias == null)) hidden.dtype() else zml.DataType.f32;
        var down_aligned = groupedProjection(cap, activated, down, aligned_hidden.group_sizes, down_out_dtype, .none, .{}, if (fuse_down_route_weights) aligned_weights else null, tile_m, quantize_input);
        // Rows without a down bias can apply routing weights and combine straight from the aligned layout.
        if (down_.bias == null and tokens > 1 and (opts.routing_weight_placement == .before_down or fast_bf16_down_out)) {
            if (opts.routing_weight_placement == .after_down and !fuse_down_route_weights) {
                down_aligned = down_aligned.mul(aligned_weights.?.convert(down_aligned.dtype()).broad(down_aligned.shape()));
            }
            if (use_sc_combine_kernel) return combineActiveRowsSc(down_aligned, sorted_route, aligned_hidden.positions, aligned_hidden.route_pos, tokens, ids.dim(.topk));
            if (use_combine_kernel) return combineAlignedRows(cap, down_aligned, aligned_hidden.group_sizes, aligned_hidden.padded_token_ids.?, tokens);
            // Compose aligned-row lookup and unsorted restore into a single BF16 gather.
            const restore_indices = sorted_route.argsort(.perm, .{ .descending = false }).rename(.{ .perm = .restore });
            const restore_aligned_pos = gather_pos_1.gather(.{ .route = restore_indices }, .{}).rename(.{ .restore = .route });
            const unsorted = down_aligned.gather(.{ .token = restore_aligned_pos }, .{})
                .mask(local_route_mask.broad(.init(.{ .route = local_route_mask.dim(.route), .out = down_out_dim }, .bool)), 0)
                .convert(hidden.dtype());
            const restored = unsorted.reshape(.{ .topk = ids.dim(.topk), .token = tokens, .out = down_out_dim });
            return sumRoutes(restored, .topk, down.scales != null).reshape(.{ .t = tokens, .d = down_out_dim });
        }
        // Use SparseCore indirect DMA for larger BF16 row gathers so XLA doesn't
        // try to stage multi-tens-of-MiB aligned tables in scoped VMEM (e.g. bs=64).
        if (gmm_ep.supportsSparseCoreActiveRows(cap) and down_aligned.dtype() == .bf16 and
            @mod(down_aligned.dim(.token), 2) == 0 and down_aligned.dim(.token) >= 2 and
            @mod(down_out_dim, 128) == 0 and down_out_dim >= 128 and aligned_hidden.positions.dim(.token) >= 16)
        {
            break :blk gatherRowsSc(down_aligned, aligned_hidden.positions);
        }
        break :blk down_aligned.gather(.{ .token = gather_pos_1 }, .{}).rename(.{ .route = .token });
    } else blk: {
        const gate_up_f32 = gate_up.scales != null or gate_up_.bias != null;
        var gate_up_out = groupedProjection(cap, aligned_hidden.rows, gate_up, aligned_hidden.group_sizes, if (gate_up_f32) .f32 else hidden.dtype(), .none, .{}, null, tile_m, quantize_input)
            .gather(.{ .token = gather_pos_1 }, .{})
            .rename(.{ .route = .token });
        gate_up_out = gate_up_out.mask(local_route_mask_sorted.broad(gate_up_out.shape().withDtype(.bool)), 0);

        if (gate_up_.bias) |bias| {
            const bias_per_token = bias.withTags(.{ .expert, .out }).gather(.{ .expert = expert_ids_sorted.mask(local_route_mask_sorted, 0) }, .{});
            gate_up_out = gate_up_out.add(bias_per_token.convert(gate_up_out.dtype()));
        }

        const projected = if (gate_up_f32) gate_up_out.convert(hidden.dtype()).optimizationBarrier().convert(.f32) else gate_up_out;
        var activated = opts.activation.applyActivation(projected, .concatenated);
        if (opts.routing_weight_placement == .before_down) activated = activated.mul(router_weights_sorted.convert(activated.dtype()).broad(activated.shape()));
        if (gate_up_f32 or down.scales != null) activated = activated.convert(hidden.dtype());
        if (quantize_input) activated = activated.optimizationBarrier();

        const aligned_activated = alignSortedRowsByGroup(cap, activated, expert_ids_sorted, local_route_mask_sorted, group_sizes, tile_m);
        const gather_pos_2 = aligned_activated.positions.mask(local_route_mask_sorted, 0).rename(.{ .token = .route });
        const down_f32 = down.scales != null or down_.bias != null;
        break :blk groupedProjection(cap, aligned_activated.rows, down, aligned_activated.group_sizes, if (down_f32) .f32 else hidden.dtype(), .none, .{}, null, tile_m, quantize_input)
            .gather(.{ .token = gather_pos_2 }, .{})
            .rename(.{ .route = .token });
    };
    if (down_.bias) |bias| {
        const bias_per_token = bias.withTags(.{ .expert, .out }).gather(.{ .expert = expert_ids_sorted.mask(local_route_mask_sorted, 0) }, .{});
        down_out = down_out.add(bias_per_token.convert(down_out.dtype()));
    }

    const weighted = if (opts.normalize.per_route_after_down) |norm| blk: {
        // Match `api.sumNormalizedRoutes`: round the down projection to `hidden.dtype()`, compute
        // the RMS norm in F32, round back to `hidden.dtype()`, apply routing weights in F32, and
        // select dropped routes out (scaling by 0 would keep NaNs when `eps == 0`).
        const xf = down_out.convert(hidden.dtype()).convert(.f32);
        const normalized = switch (norm) {
            .rms => |rms| norm_blk: {
                var y = xf.mul(xf.mul(xf).mean(.out).addConstant(rms.eps).rsqrt().broad(xf.shape()));
                if (rms.scale) |scale| {
                    const s_f32 = scale.convert(.f32).rename(.{ .d = .out });
                    y = y.mul(if (s_f32.shape().hasTag(.expert) != null)
                        s_f32.gather(.{ .expert = expert_ids_sorted.mask(local_route_mask_sorted, 0) }, .{})
                    else
                        s_f32.broad(y.shape()));
                }
                break :norm_blk y.convert(hidden.dtype());
            },
        };
        break :blk normalized.convert(.f32)
            .mul(router_weights_sorted.convert(.f32).broad(xf.shape()))
            .mask(local_route_mask_sorted.broad(xf.shape().withDtype(.bool)), 0);
    } else blk: {
        if (opts.routing_weight_placement == .after_down and !fuse_down_route_weights) down_out = down_out.mul(router_weights_sorted.convert(down_out.dtype()).broad(down_out.shape()));
        // Mask after the bias and routing weight so an invalid route always contributes zero.
        break :blk down_out.mask(local_route_mask_sorted.broad(down_out.shape().withDtype(.bool)), 0).convert(hidden.dtype());
    };

    const f32_sum = down.scales != null or down_.bias != null or has_per_route_norm;
    const combined = if (tokens == 1)
        sumRoutes(weighted, .token, f32_sum)
    else blk: {
        const restore_indices = sorted_route.argsort(.perm, .{ .descending = false }).rename(.{ .perm = .restore });
        const unsorted = weighted.gather(.{ .token = restore_indices }, .{}).rename(.{ .restore = .route });
        break :blk sumRoutes(unsorted.reshape(.{ .topk = ids.dim(.topk), .token = tokens, .out = down_out_dim }), .topk, f32_sum);
    };
    return combined.convert(hidden.dtype()).reshape(.{ .t = tokens, .d = down_out_dim });
}

/// Gathers `positions.dim(.token)` BF16 rows from `src` via SparseCore indirect DMA,
/// writing zeros for negative/out-of-range sentinel positions without staging `src` in VMEM.
fn gatherRowsSc(src: Tensor, positions: Tensor) Tensor {
    const routes = positions.dim(.token);
    const routes_pad = std.mem.alignForward(i64, routes, 16);
    const hidden_dim = src.dim(.out);
    const pos_pad = if (routes_pad > routes)
        positions.pad(-1, .{ .token = Tensor.Pad{ .high = routes_pad - routes } })
    else
        positions;
    const gs_pad = Tensor.concatenate(&.{
        Tensor.scalar(@as(i32, @intCast(routes)), .i32).reshape(.{ .g = 1 }),
        Tensor.zeroes(.init(.{ .g = 15 }, .i32)),
    }, .g);
    const gathered = gmm_ep.GatherActiveRowsScKernel.call(.{
        .group_sizes = gs_pad,
        .padded_token_ids = pos_pad,
        .src = src,
    }, .{
        .out = zml.Shape.init(.{ .token = routes_pad, .out = hidden_dim }, .bf16),
    }, .{
        .cfg = .{
            .tokens = src.dim(.token),
            .size_m = routes_pad,
            .hidden_dim = hidden_dim,
            .size_group = 1,
            .group_pad = 16,
        },
        .extras = .{
            .device_type = .sparsecore,
            .tiling = .compact,
            .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
            .output_memory_spaces = &.{.hbm},
            .disable_bounds_checks = true,
            .disable_semaphore_checks = true,
        },
    }).out;
    return if (routes_pad == routes) gathered else gathered.slice(.token, .{ .end = routes });
}

/// Sums route contributions over `axis`, accumulating in F32 when `f32_sum`.
fn sumRoutes(routes: Tensor, axis: anytype, f32_sum: bool) Tensor {
    return if (f32_sum) routes.convert(.f32).sum(axis).squeeze(axis).convert(routes.dtype()) else routes.sum(axis).squeeze(axis);
}

/// Gathers and sums each token's active local expert rows via SparseCore, skipping remote (-1) routes.
fn combineActiveRowsSc(rows: Tensor, sorted_route: Tensor, positions: Tensor, prebuilt_route_pos: ?Tensor, tokens: i64, topk: i64) Tensor {
    const size_m = rows.dim(.token);
    const size_n = rows.dim(.out);
    const routes = sorted_route.dim(.perm);
    const topk_stride = std.mem.alignForward(i64, topk, 8);
    const tokens_pad = std.mem.alignForward(i64, tokens, 16);

    const route_pos_1d = prebuilt_route_pos orelse blk: {
        // Map each original route `k * tokens + t` directly to its aligned row (or -1 if remote), avoiding a second argsort.
        const route_pos_flat = Tensor.scalar(@as(i32, -1), .i32).broad(.init(.{ .route = routes }, .i32))
            .scatterSlices(
            .{ .route = sorted_route.rename(.{ .perm = .route }) },
            positions.rename(.{ .token = .route }),
            .{ .indices_are_unique = true, .update_fn = Tensor.ScatterOpts.override },
        );
        var route_pos_2d = route_pos_flat.reshape(.{ .topk = topk, .t = tokens }).transpose(.{ .t, .topk });
        if (tokens_pad > tokens or topk_stride > topk) {
            route_pos_2d = route_pos_2d.pad(-1, .{
                .t = Tensor.Pad{ .high = tokens_pad - tokens },
                .topk = Tensor.Pad{ .high = topk_stride - topk },
            });
        }
        break :blk route_pos_2d.flatten().withTags(.{.pos});
    };
    const out = gmm_ep.CombineActiveRowsScKernel.call(.{
        .route_pos = route_pos_1d,
        .src = rows,
    }, .{
        .out = zml.Shape.init(.{ .t = tokens_pad, .d = size_n }, .bf16),
    }, .{
        .cfg = .{
            .tokens_pad = tokens_pad,
            .size_m = size_m,
            .hidden_dim = size_n,
            .topk_stride = topk_stride,
        },
        .extras = .{
            .device_type = .sparsecore,
            .tiling = .compact,
            .input_memory_spaces = &.{ .hbm, .hbm },
            .output_memory_spaces = &.{.hbm},
            .disable_bounds_checks = true,
            .disable_semaphore_checks = true,
        },
    }).out;
    return if (tokens_pad == tokens) out else out.slice(.t, .{ .end = tokens });
}

/// Sums each token's weighted expert rows straight from the aligned layout with `CombineTokensKernel`.
fn combineAlignedRows(cap: Capability, rows: Tensor, group_sizes: Tensor, padded_token_ids: Tensor, tokens: i64) Tensor {
    const lanes: i64 = cap.numLanes();
    const sublanes: i64 = cap.numSublanes();
    const bf16_tile: i64 = cap.sublaneTiling(.bf16);
    const size_m = rows.dim(.token);
    const size_n = rows.dim(.out);
    const tok_rows = @divCeil(@divExact(size_m, lanes), sublanes) * sublanes;
    const tok_pad = tok_rows * lanes - size_m;
    const padded_ids = if (tok_pad > 0)
        padded_token_ids.pad(-1, .{ .token = Tensor.Pad{ .high = tok_pad } })
    else
        padded_token_ids;
    const tokens_pad = @divCeil(tokens, bf16_tile) * bf16_tile;
    const mxu_cols: i64 = cap.mxuColumnSize();
    const tile_n: i64 = if (tokens_pad <= 256 and size_n <= 6144 and @mod(size_n, mxu_cols) == 0)
        size_n
    else if (tokens_pad <= 512 and @mod(size_n, 2560) == 0)
        2560
    else if (@mod(size_n, 1024) == 0)
        1024
    else if (@mod(size_n, 512) == 0)
        512
    else
        mxu_cols;
    const vmem_cap: i64 = @intCast(cap.vmemCapacityBytes());
    const combined = gmm_ep.CombineTokensKernel.call(.{
        .group_sizes = group_sizes.withTags(.{.expert}),
        .padded_token_ids = padded_ids.reshape(.{ .r = tok_rows, .c = lanes }),
        .src = rows,
    }, .{ .out = zml.Shape.init(.{ .t = tokens_pad, .d = size_n }, .bf16) }, .{
        .cfg = .{
            .size_m = size_m,
            .size_n = size_n,
            .size_group = group_sizes.dim(.expert),
            .tokens_pad = tokens_pad,
            .tok_rows = tok_rows,
            .tile_n = tile_n,
            .capability = cap,
        },
        .extras = .{ .vmem_limit_bytes = @divFloor(vmem_cap * 3, 8) },
    }).out;
    return if (tokens_pad == tokens) combined else combined.slice(.t, .{ .end = tokens });
}

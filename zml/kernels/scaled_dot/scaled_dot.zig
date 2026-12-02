const std = @import("std");

const stdx = @import("stdx");
const zml = @import("zml/core");
const DataType = zml.DataType;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

pub const mosaic_tpu = @import("zml/kernels/scaled_dot/mosaic_tpu");
pub const ImplMode = mosaic_tpu.ImplMode;
pub const TileConfig = mosaic_tpu.TileConfig;

pub const BlockwiseScaledDotOpts = struct {
    block_k: i64,
    out_dtype: DataType = .bf16,
    rhs_scale_layout: enum {
        nk_blocks,
        k1n_blocks,
    } = .nk_blocks,
    impl: ImplMode = .auto,
    tile_override: ?TileConfig = null,
};

pub const W8A16ScaledDotOpts = struct {
    block_n: i64, // 1 (mxfp8), 32 (fp8_block32), or 128 (fp8_block128)
    block_k: i64, // 32 (fp8_block32, mxfp8) or 128 (fp8_block128)
    out_dtype: DataType = .bf16, // .bf16 or .f32
    lhs_block_k: ?i64 = null, // optional if lhs is pre-quantized FP8 with bk < 256
    rhs_scale_swizzled: bool = false,
    impl: ImplMode = .auto,
    tile_override: ?TileConfig = null,
};

/// Empirically verified on TPU7x: set `false` to attempt in-VMEM `M < 8` zero-pad in `decode_fp8`,
/// or `true` if Mosaic TPU layout/DMA passes require `M` padded to 32 in HBM.
pub var decode_pad_m_to_32: bool = false;

fn divCeil(a: i64, b: i64) i64 {
    return @divFloor(a + b - 1, b);
}

fn stripTags(t: Tensor) Tensor {
    var res = t;
    res._shape._tags.clear();
    res._shape._tags.resize(t.rank()) catch unreachable;
    @memset(res._shape._tags.slice(), Shape.TagUnknown);
    return res;
}

fn padTensorHigh(t: Tensor, axis_idx: usize, pad_high: i64, pad_val: anytype) Tensor {
    if (pad_high <= 0) return t;
    // Strip tags before padding on numeric axis index, then restore tags.
    const orig_shape = t.shape();
    const untagged = stripTags(t);
    const pad_spec: Tensor.Pad = .{ .high = pad_high };
    const padded = switch (axis_idx) {
        0 => untagged.pad(pad_val, .{ ._0 = pad_spec }),
        1 => untagged.pad(pad_val, .{ ._1 = pad_spec }),
        2 => untagged.pad(pad_val, .{ ._2 = pad_spec }),
        3 => untagged.pad(pad_val, .{ ._3 = pad_spec }),
        else => stdx.debug.panic("scaled_dot.padTensorHigh: unsupported axis {}", .{axis_idx}),
    };
    return padded.reshape(orig_shape.setDim(axis_idx, orig_shape.dim(axis_idx) + pad_high));
}

pub fn decodeScaleToF32(scale: Tensor) Tensor {
    if (scale.dtype() == .f32) return scale;
    if (scale.dtype() == .f8e8m0 or scale.dtype() == .u8) {
        const exp_u32 = (if (scale.dtype() == .u8) scale else scale.bitCast(.u8)).convert(.u32);
        const normal_bits = exp_u32.shiftLeft(.scalar(23, .u32));
        const with_zero = exp_u32.cmp(.EQ, .scalar(0, .u32)).select(.scalar(1 << 22, .u32), normal_bits);
        const bits = exp_u32.cmp(.EQ, .scalar(255, .u32)).select(.scalar(0x7fc0_0000, .u32), with_zero);
        return bits.bitCast(.f32);
    }
    return scale.convert(.f32);
}

fn inferBnS(n: i64, n_s: i64, block_k: i64) i64 {
    stdx.debug.assert(n > 0 and n_s > 0, "scaled_dot: expected positive N and N_s, got N={d}, N_s={d}", .{ n, n_s });
    if (n_s == n) return 1;
    if (n_s == 1) return n;
    if (divCeil(n, block_k) == n_s) return block_k;
    const min_b = divCeil(n, n_s);
    const max_b = @divFloor(n - 1, n_s - 1);
    stdx.debug.assert(min_b <= max_b, "scaled_dot: cannot infer rhs_scale N block size for N={d}, N_s={d}, block_k={d}", .{ n, n_s, block_k });
    var b: i64 = 2;
    const limit = @max(n, 512);
    while (b <= limit) {
        if (divCeil(n, b) == n_s) return b;
        if (b > @divFloor(std.math.maxInt(i64), 2)) break;
        b *= 2;
    }
    const first_256 = divCeil(@max(@as(i64, 256), min_b), 256) * 256;
    if (first_256 <= max_b) return first_256;
    if (@mod(n, n_s) == 0) return @divExact(n, n_s);
    return min_b;
}

fn prepareRhsScaleK1N(
    rhs_scale_raw: Tensor,
    has_batch: bool,
    batch_size: i64,
    n: i64,
    expected_k_blocks: i64,
    opts: BlockwiseScaledDotOpts,
) Tensor {
    const rhs_scale = stripTags(decodeScaleToF32(rhs_scale_raw));
    switch (opts.rhs_scale_layout) {
        .k1n_blocks => {
            if (has_batch) {
                stdx.debug.assert(rhs_scale.rank() == 4, "batched k1n_blocks rhs_scale must be rank 4, got {f}", .{rhs_scale});
                stdx.debug.assert(rhs_scale.dim(0) == batch_size and rhs_scale.dim(1) == expected_k_blocks and rhs_scale.dim(2) == 1 and rhs_scale.dim(3) == n, "unexpected k1n_blocks rhs_scale shape {f}", .{rhs_scale});
                return rhs_scale;
            }
            const s3 = if (rhs_scale.rank() == 3) rhs_scale else rhs_scale.reshape(.{ expected_k_blocks, 1, n });
            stdx.debug.assert(s3.dim(0) == expected_k_blocks and s3.dim(1) == 1 and s3.dim(2) == n, "unexpected k1n_blocks rhs_scale shape {f}", .{s3});
            return s3;
        },
        .nk_blocks => {
            if (has_batch) {
                stdx.debug.assert(rhs_scale.rank() == 3, "batched nk_blocks rhs_scale must be rank 3, got {f}", .{rhs_scale});
                stdx.debug.assert(rhs_scale.dim(0) == batch_size and rhs_scale.dim(2) == expected_k_blocks, "unexpected nk_blocks rhs_scale shape {f}", .{rhs_scale});
                const n_s = rhs_scale.dim(1);
                const expanded = if (n_s == n) rhs_scale else blk: {
                    const bn_s = inferBnS(n, n_s, opts.block_k);
                    const st = rhs_scale.stutter1d(1, @intCast(bn_s));
                    break :blk if (st.dim(1) == n) st else st.slice(1, .{ .end = n });
                };
                return expanded.transpose(.{ 0, 2, 1 }).insertAxes(2, .{._2});
            }
            const s2 = if (rhs_scale.rank() == 2) rhs_scale else rhs_scale.reshape(.{ rhs_scale.dim(-2), rhs_scale.dim(-1) });
            stdx.debug.assert(s2.dim(1) == expected_k_blocks, "unexpected nk_blocks rhs_scale K blocks: {f} vs expected {d}", .{ s2, expected_k_blocks });
            const n_s = s2.dim(0);
            const expanded = if (n_s == n) s2 else blk: {
                const bn_s = inferBnS(n, n_s, opts.block_k);
                const st = s2.stutter1d(0, @intCast(bn_s));
                break :blk if (st.dim(0) == n) st else st.slice(0, .{ .end = n });
            };
            return expanded.transpose(.{ 1, 0 }).insertAxes(1, .{._1});
        },
    }
}

fn broadcastBatchTensor(t: Tensor, target_batch: i64) Tensor {
    if (t.dim(0) == target_batch) return t;
    stdx.debug.assert(t.dim(0) == 1, "cannot broadcast batch dim {d} to {d}", .{ t.dim(0), target_batch });
    return t.repeat1d(0, @intCast(target_batch));
}

pub fn blockwiseScaledDot(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    opts: BlockwiseScaledDotOpts,
) Tensor {
    stdx.debug.assert(opts.block_k >= 256 and @mod(opts.block_k, 256) == 0, "blockwiseScaledDot requires block_k >= 256 and multiple of 256, got {d}", .{opts.block_k});
    stdx.debug.assert(opts.out_dtype == .bf16 or opts.out_dtype == .f32, "blockwiseScaledDot supports .bf16 or .f32 out_dtype, got {}", .{opts.out_dtype});
    stdx.debug.assert(lhs.rank() >= 2 and rhs.rank() >= 2 and rhs.rank() <= lhs.rank(), "invalid ranks lhs={f} rhs={f}", .{ lhs, rhs });
    stdx.debug.assert(lhs.dim(-1) == rhs.dim(-1), "K mismatch between lhs {f} and rhs {f}", .{ lhs, rhs });
    stdx.debug.assert(rhs.dtype() == .f8e4m3fn or rhs.dtype() == .f8e5m2, "rhs must be FP8 (f8e4m3fn/f8e5m2), got {}", .{rhs.dtype()});
    stdx.debug.assert(lhs.dtype() == .bf16 or lhs.dtype() == .f32 or lhs.dtype() == .f8e4m3fn or lhs.dtype() == .f8e5m2, "unsupported lhs dtype {}", .{lhs.dtype()});

    const lhs_dims = lhs.dims();
    const rhs_dims = rhs.dims();
    const lhs_batch_rank = lhs.rank() - 2;
    const rhs_batch_rank = rhs.rank() - 2;
    const m_orig = lhs_dims[lhs_batch_rank];
    const k_orig = lhs_dims[lhs_batch_rank + 1];
    const n_orig = rhs_dims[rhs_batch_rank];

    var b_lhs: i64 = 1;
    for (lhs_dims[0..lhs_batch_rank]) |d| b_lhs *= d;
    var b_rhs: i64 = 1;
    for (rhs_dims[0..rhs_batch_rank]) |d| b_rhs *= d;

    const batched_weights = (b_rhs > 1);
    if (batched_weights) {
        stdx.debug.assert(b_rhs == b_lhs, "batched rhs count {d} must match lhs batch count {d}", .{ b_rhs, b_lhs });
    }

    const batch_size: i64 = if (batched_weights) b_lhs else 1;
    const m_eff: i64 = if (batched_weights) m_orig else b_lhs * m_orig;
    const expected_k_blocks = divCeil(k_orig, opts.block_k);

    const lhs_flat = if (batched_weights)
        stripTags(lhs).reshape(.{ batch_size, m_eff, k_orig })
    else
        stripTags(lhs).reshape(.{ m_eff, k_orig });
    const rhs_flat = if (batched_weights)
        stripTags(rhs).reshape(.{ batch_size, n_orig, k_orig })
    else
        stripTags(rhs).reshape(.{ n_orig, k_orig });

    // Normalize rhs_scale to [B?, K_blocks, 1, N] f32.
    const rhs_scale_flat_raw = blk: {
        const rs_u = stripTags(rhs_scale);
        if (batched_weights) {
            if (opts.rhs_scale_layout == .k1n_blocks) {
                stdx.debug.assert(rs_u.rank() >= 3, "batched k1n_blocks rhs_scale must have rank >= 3, got {f}", .{rhs_scale});
                const rs_4d = if (rs_u.rank() == 3)
                    rs_u.insertAxes(0, .{._0})
                else blk_r: {
                    var b_rs: i64 = 1;
                    for (rs_u.dims()[0 .. rs_u.rank() - 3]) |d| b_rs *= d;
                    break :blk_r rs_u.reshape(.{ b_rs, rs_u.dim(-3), rs_u.dim(-2), rs_u.dim(-1) });
                };
                break :blk broadcastBatchTensor(rs_4d, batch_size);
            } else {
                stdx.debug.assert(rs_u.rank() >= 2, "batched nk_blocks rhs_scale must have rank >= 2, got {f}", .{rhs_scale});
                const rs_3d = if (rs_u.rank() == 2)
                    rs_u.insertAxes(0, .{._0})
                else blk_r: {
                    var b_rs: i64 = 1;
                    for (rs_u.dims()[0 .. rs_u.rank() - 2]) |d| b_rs *= d;
                    break :blk_r rs_u.reshape(.{ b_rs, rs_u.dim(-2), rs_u.dim(-1) });
                };
                break :blk broadcastBatchTensor(rs_3d, batch_size);
            }
        } else {
            if (opts.rhs_scale_layout == .k1n_blocks) {
                stdx.debug.assert(rs_u.rank() >= 3, "k1n_blocks rhs_scale must have rank >= 3, got {f}", .{rhs_scale});
                var b_rs: i64 = 1;
                for (rs_u.dims()[0 .. rs_u.rank() - 3]) |d| b_rs *= d;
                stdx.debug.assert(b_rs == 1, "unbatched rhs cannot take batched rhs_scale {f}", .{rhs_scale});
                break :blk rs_u.reshape(.{ rs_u.dim(-3), rs_u.dim(-2), rs_u.dim(-1) });
            } else {
                stdx.debug.assert(rs_u.rank() >= 2, "nk_blocks rhs_scale must have rank >= 2, got {f}", .{rhs_scale});
                var b_rs: i64 = 1;
                for (rs_u.dims()[0 .. rs_u.rank() - 2]) |d| b_rs *= d;
                stdx.debug.assert(b_rs == 1, "unbatched rhs cannot take batched rhs_scale {f}", .{rhs_scale});
                break :blk rs_u.reshape(.{ rs_u.dim(-2), rs_u.dim(-1) });
            }
        }
    };
    const rhs_scale_k1n = prepareRhsScaleK1N(rhs_scale_flat_raw, batched_weights, batch_size, n_orig, expected_k_blocks, opts);

    // Determine lhs_scale_mode and prepare normalized lhs & lhs_scale.
    const is_online_input = (lhs_flat.dtype() == .bf16 or lhs_flat.dtype() == .f32);
    var lhs_work = lhs_flat;
    var lhs_scale_mode: mosaic_tpu.LhsScaleMode = .online;
    var lhs_scale_norm: ?Tensor = null;

    if (is_online_input) {
        lhs_scale_mode = .online;
        if (lhs_scale) |ls_raw| {
            stdx.debug.assert(ls_raw.count() == 1, "blockwiseScaledDot rejects non-scalar lhs_scale {f} with unquantized lhs {f}", .{ ls_raw, lhs });
            const ls_f32 = decodeScaleToF32(ls_raw);
            lhs_work = lhs_work.convert(.f32).mul(ls_f32.asScalar().broad(lhs_work.shape().withDtype(.f32))).convert(lhs_work.dtype());
        }
    } else {
        if (lhs_scale == null) {
            lhs_scale_mode = .per_tensor;
            lhs_scale_norm = if (batched_weights)
                Tensor.scalar(1.0, .f32).broad(.init(.{ batch_size, 1, 1 }, .f32))
            else
                Tensor.scalar(1.0, .f32).reshape(.{ 1, 1 });
        } else {
            const ls_f32 = stripTags(decodeScaleToF32(lhs_scale.?));
            const ls_m = ls_f32.dim(-2);
            const ls_k = ls_f32.dim(-1);
            if (ls_f32.count() == 1) {
                lhs_scale_mode = .per_tensor;
                lhs_scale_norm = if (batched_weights)
                    ls_f32.asScalar().broad(.init(.{ batch_size, 1, 1 }, .f32))
                else
                    ls_f32.reshape(.{ 1, 1 });
            } else if (batched_weights) {
                var ls_3d = if (ls_f32.rank() == 2)
                    ls_f32.insertAxes(0, .{._0})
                else if (ls_f32.rank() == 3)
                    ls_f32
                else blk: {
                    var b_ls: i64 = 1;
                    for (ls_f32.dims()[0 .. ls_f32.rank() - 2]) |d| b_ls *= d;
                    break :blk ls_f32.reshape(.{ b_ls, ls_m, ls_k });
                };
                ls_3d = broadcastBatchTensor(ls_3d, batch_size);
                if (ls_m == 1 and ls_k == 1) {
                    lhs_scale_mode = .per_tensor;
                    lhs_scale_norm = ls_3d;
                } else if (ls_k == 1) {
                    lhs_scale_mode = .per_row;
                    lhs_scale_norm = if (ls_m == 1) ls_3d.repeat1d(1, @intCast(m_eff)) else ls_3d;
                } else {
                    stdx.debug.assert(ls_k == expected_k_blocks, "lhs_scale K dim {d} != expected {d}", .{ ls_k, expected_k_blocks });
                    lhs_scale_mode = .per_block;
                    lhs_scale_norm = if (ls_m == 1) ls_3d.repeat1d(1, @intCast(m_eff)) else ls_3d;
                }
            } else {
                // 2D flattened M_eff = b_lhs * m_orig
                const ls_2d = blk: {
                    if (ls_f32.rank() == 2) {
                        if (b_lhs > 1 and ls_m == m_orig) {
                            break :blk ls_f32.insertAxes(0, .{._0}).repeat1d(0, @intCast(b_lhs)).reshape(.{ m_eff, ls_k });
                        }
                        if (ls_m == 1) {
                            break :blk ls_f32.repeat1d(0, @intCast(m_eff));
                        }
                        break :blk ls_f32;
                    }
                    var b_ls: i64 = 1;
                    for (ls_f32.dims()[0 .. ls_f32.rank() - 2]) |d| b_ls *= d;
                    var ls_3d = ls_f32.reshape(.{ b_ls, ls_m, ls_k });
                    if (b_ls == 1 and b_lhs > 1) ls_3d = ls_3d.repeat1d(0, @intCast(b_lhs));
                    if (ls_m == 1 and m_orig > 1) ls_3d = ls_3d.repeat1d(1, @intCast(m_orig));
                    break :blk ls_3d.reshape(.{ m_eff, ls_k });
                };
                if (ls_k == 1) {
                    lhs_scale_mode = .per_row;
                    lhs_scale_norm = ls_2d;
                } else {
                    stdx.debug.assert(ls_k == expected_k_blocks, "lhs_scale K dim {d} != expected {d}", .{ ls_k, expected_k_blocks });
                    lhs_scale_mode = .per_block;
                    lhs_scale_norm = ls_2d;
                }
            }
        }
    }

    const plan = mosaic_tpu.selectPlan(
        batch_size,
        m_eff,
        n_orig,
        k_orig,
        opts.block_k,
        zml.kernel.mosaic_tpu.from(lhs_work.dtype()),
        zml.kernel.mosaic_tpu.from(opts.out_dtype),
        lhs_scale_mode,
        opts.impl,
        opts.tile_override,
        decode_pad_m_to_32,
    );

    const k_blocks_pad = @divExact(plan.k_pad, opts.block_k);

    // Pad lhs, rhs, rhs_scale to plan dims.
    const m_ax: usize = if (batched_weights) 1 else 0;
    const k_ax: usize = if (batched_weights) 2 else 1;
    const n_ax: usize = if (batched_weights) 1 else 0;
    const rs_k_ax: usize = if (batched_weights) 1 else 0;
    const rs_n_ax: usize = if (batched_weights) 3 else 2;

    var lhs_padded = padTensorHigh(lhs_work, m_ax, plan.m_pad - m_eff, 0);
    lhs_padded = padTensorHigh(lhs_padded, k_ax, plan.k_pad - k_orig, 0);

    var rhs_padded = padTensorHigh(rhs_flat, n_ax, plan.n_pad - n_orig, 0);
    rhs_padded = padTensorHigh(rhs_padded, k_ax, plan.k_pad - k_orig, 0);

    var rhs_scale_padded = padTensorHigh(rhs_scale_k1n, rs_k_ax, k_blocks_pad - expected_k_blocks, 0);
    rhs_scale_padded = padTensorHigh(rhs_scale_padded, rs_n_ax, plan.n_pad - n_orig, 0);

    const out_shape = if (batched_weights)
        Shape.init(.{ batch_size, plan.m_pad, plan.n_pad }, opts.out_dtype)
    else
        Shape.init(.{ plan.m_pad, plan.n_pad }, opts.out_dtype);

    const out_padded: Tensor = switch (plan.regime) {
        .decode_full_k => blk: {
            stdx.debug.assert(!batched_weights, "decode_full_k requires batch_size == 1", .{});
            const d_cfg: mosaic_tpu.decode_fp8.Cfg = .{
                .m = plan.m_pad,
                .n = plan.n_pad,
                .k = plan.k_pad,
                .bn = plan.bn,
                .bk = opts.block_k,
                .n_lane_mult = plan.n_lane_mult,
                .depth = plan.depth,
                .split_rhs_dma = plan.split_rhs_dma,
                .lhs_dtype = zml.kernel.mosaic_tpu.from(lhs_padded.dtype()),
                .rhs_dtype = zml.kernel.mosaic_tpu.from(rhs_padded.dtype()),
                .out_dtype = zml.kernel.mosaic_tpu.from(opts.out_dtype),
                .lhs_scale_mode = lhs_scale_mode,
                .impl = plan.impl,
                .vmem_limit_bytes = plan.vmem_limit_bytes,
            };
            if (lhs_scale_mode == .online) {
                break :blk mosaic_tpu.decode_fp8.OnlineKernel.call(
                    .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_padded },
                    .{ .out = out_shape },
                    .{ .cfg = d_cfg, .extras = .{ .vmem_limit_bytes = plan.vmem_limit_bytes } },
                ).out;
            }
            const ls_prepared = prepareDecodeLhsScale(lhs_scale_norm.?, lhs_scale_mode, plan.m_pad, m_eff, k_blocks_pad, expected_k_blocks);
            break :blk mosaic_tpu.decode_fp8.PreQuantKernel.call(
                .{ .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = ls_prepared, .rhs_scale = rhs_scale_padded },
                .{ .out = out_shape },
                .{ .cfg = d_cfg, .extras = .{ .vmem_limit_bytes = plan.vmem_limit_bytes } },
            ).out;
        },
        .prefill_pipeline => blk: {
            const p_cfg: mosaic_tpu.blockwise_fp8.Cfg = .{
                .batch_size = batch_size,
                .m = plan.m_pad,
                .n = plan.n_pad,
                .k = plan.k_pad,
                .bm = plan.bm,
                .bn = plan.bn,
                .in_block_size = plan.in_block_size,
                .bk = opts.block_k,
                .n_lane_mult = plan.n_lane_mult,
                .lhs_dtype = zml.kernel.mosaic_tpu.from(lhs_padded.dtype()),
                .rhs_dtype = zml.kernel.mosaic_tpu.from(rhs_padded.dtype()),
                .out_dtype = zml.kernel.mosaic_tpu.from(opts.out_dtype),
                .lhs_scale_mode = lhs_scale_mode,
                .impl = plan.impl,
                .vmem_limit_bytes = plan.vmem_limit_bytes,
            };
            if (lhs_scale_mode == .online) {
                break :blk mosaic_tpu.blockwise_fp8.OnlineKernel.call(
                    .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_padded },
                    .{ .out = out_shape },
                    .{ .cfg = p_cfg, .extras = .{ .vmem_limit_bytes = plan.vmem_limit_bytes } },
                ).out;
            }
            const ls_prepared = preparePipelineLhsScale(lhs_scale_norm.?, lhs_scale_mode, batched_weights, batch_size, plan.m_pad, m_eff, p_cfg.nIn(), p_cfg.stepsK(), k_blocks_pad, expected_k_blocks);
            break :blk mosaic_tpu.blockwise_fp8.PreQuantKernel.call(
                .{ .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = ls_prepared, .rhs_scale = rhs_scale_padded },
                .{ .out = out_shape },
                .{ .cfg = p_cfg, .extras = .{ .vmem_limit_bytes = plan.vmem_limit_bytes } },
            ).out;
        },
    };

    var out_sliced = out_padded;
    if (plan.m_pad > m_eff) {
        out_sliced = out_sliced.slice(m_ax, .{ .end = m_eff });
    }
    if (plan.n_pad > n_orig) {
        const slice_n_ax: usize = if (batched_weights) 2 else 1;
        out_sliced = out_sliced.slice(slice_n_ax, .{ .end = n_orig });
    }

    var res_shape = Shape.scalar(opts.out_dtype);
    for (0..lhs_batch_rank) |i| {
        res_shape = res_shape.appendDim(lhs_dims[i], lhs.shape().tag(i));
    }
    const m_tag = lhs.shape().tag(lhs_batch_rank);
    const n_tag = rhs.shape().tag(rhs_batch_rank);
    res_shape = res_shape.appendDim(m_orig, m_tag);
    res_shape = res_shape.appendDim(n_orig, if (n_tag != Shape.TagUnknown and res_shape.hasTag(n_tag) != null) Shape.TagUnknown else n_tag);
    return out_sliced.reshape(res_shape);
}

fn prepareDecodeLhsScale(
    ls: Tensor,
    mode: mosaic_tpu.LhsScaleMode,
    m_pad: i64,
    m_eff: i64,
    k_blocks_pad: i64,
    expected_k_blocks: i64,
) Tensor {
    switch (mode) {
        .online => unreachable,
        .per_tensor => return ls.asScalar().broad(.init(.{ 8, 128 }, .f32)),
        .per_row => {
            const padded_m = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            return padded_m.broad(.init(.{ m_pad, 128 }, .f32));
        },
        .per_block => {
            var p = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            p = padTensorHigh(p, 1, k_blocks_pad - expected_k_blocks, 0);
            const k128 = mosaic_tpu.alignUp(k_blocks_pad, 128);
            return padTensorHigh(p, 1, k128 - k_blocks_pad, 0);
        },
    }
}

fn preparePipelineLhsScale(
    ls: Tensor,
    mode: mosaic_tpu.LhsScaleMode,
    has_batch: bool,
    batch_size: i64,
    m_pad: i64,
    m_eff: i64,
    n_in: i64,
    steps_k: i64,
    k_blocks_pad: i64,
    expected_k_blocks: i64,
) Tensor {
    switch (mode) {
        .online => unreachable,
        .per_tensor => {
            if (has_batch) {
                return ls.reshape(.{ batch_size, 1, 1 }).broad(.init(.{ batch_size, 8, 128 }, .f32));
            }
            return ls.asScalar().broad(.init(.{ 8, 128 }, .f32));
        },
        .per_row => {
            if (has_batch) {
                const padded_m = padTensorHigh(ls, 1, m_pad - m_eff, 0);
                return padded_m.broad(.init(.{ batch_size, m_pad, 128 }, .f32));
            }
            const padded_m = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            return padded_m.broad(.init(.{ m_pad, 128 }, .f32));
        },
        .per_block => {
            const k128 = mosaic_tpu.alignUp(steps_k, 128);
            if (has_batch) {
                var p = padTensorHigh(ls, 1, m_pad - m_eff, 0);
                p = padTensorHigh(p, 2, k_blocks_pad - expected_k_blocks, 0);
                const reshaped = p.reshape(.{ batch_size, m_pad, n_in, steps_k }).transpose(.{ 0, 2, 1, 3 });
                return padTensorHigh(reshaped, 3, k128 - steps_k, 0);
            }
            var p = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            p = padTensorHigh(p, 1, k_blocks_pad - expected_k_blocks, 0);
            const reshaped = p.reshape(.{ m_pad, n_in, steps_k }).transpose(.{ 1, 0, 2 });
            return padTensorHigh(reshaped, 2, k128 - steps_k, 0);
        },
    }
}

fn inferW8A16LhsBlockK(k: i64, ls_k: i64) i64 {
    if (divCeil(k, 32) == ls_k) return 32;
    if (divCeil(k, 128) == ls_k) return 128;
    var b: i64 = 256;
    const limit = @max(k, 512);
    while (b <= limit) {
        if (divCeil(k, b) == ls_k) return b;
        if (b > @divFloor(std.math.maxInt(i64), 2)) break;
        b += 256;
    }
    stdx.debug.panic("w8a16ScaledDot: cannot infer lhs_block_k for K={d}, ls_k={d}", .{ k, ls_k });
}

fn prepareW8A16RhsScale(
    rs: Tensor,
    has_batch: bool,
    batch_size: i64,
    plan: mosaic_tpu.W8A16Plan,
    block_n: i64,
    block_k: i64,
) Tensor {
    // Convert .f8e8m0 -> .u8 so zero-padding is byte 0x00 (2^-127) and Mosaic receives compact 1B i8 scales.
    const rs_raw = if (rs.dtype() == .f8e8m0) stripTags(rs).bitCast(.u8) else stripTags(rs);
    if (block_n > 1) {
        // Compact `[B?, N_s_orig, K_s_orig]` -> `[B?, n_s_pad, k_s_pad]` (ZERO `[N, K]` expansion).
        const n_ax: usize = if (has_batch) 1 else 0;
        const k_ax: usize = if (has_batch) 2 else 1;
        stdx.debug.assert(plan.n_s_pad >= rs_raw.dim(n_ax) and plan.k_s_pad >= rs_raw.dim(k_ax), "prepareW8A16RhsScale: scale pad ({d}, {d}) smaller than rhs_scale ({d}, {d})", .{ plan.n_s_pad, plan.k_s_pad, rs_raw.dim(n_ax), rs_raw.dim(k_ax) });
        var p = padTensorHigh(rs_raw, n_ax, plan.n_s_pad - rs_raw.dim(n_ax), 0);
        p = padTensorHigh(p, k_ax, plan.k_s_pad - rs_raw.dim(k_ax), 0);
        return p;
    }

    // `block_n == 1` (`mxfp8` or per-row `fp8_block128`): compact `[B?, N, K_s]` padded only to `n_pad` and `k_s_pad`.
    const k_blocks_pad = @divExact(plan.k_pad, block_k);
    if (plan.regime == .decode_full_k or plan.in_block_size == plan.k_pad) {
        const n_ax: usize = if (has_batch) 1 else 0;
        const k_ax: usize = if (has_batch) 2 else 1;
        var p = padTensorHigh(rs_raw, n_ax, plan.n_pad - rs_raw.dim(n_ax), 0);
        p = padTensorHigh(p, k_ax, plan.k_s_pad - rs_raw.dim(k_ax), 0);
        return p;
    }

    // `n_in > 1` in prefill: `[B?, N, K_s]` -> `[B?, n_in, n_pad, k_s_pad]`
    const n_in = @divExact(plan.k_pad, plan.in_block_size);
    const steps_k_s = @divExact(plan.in_block_size, block_k);
    if (has_batch) {
        var p = padTensorHigh(rs_raw, 1, plan.n_pad - rs_raw.dim(1), 0);
        p = padTensorHigh(p, 2, k_blocks_pad - rs_raw.dim(2), 0);
        const reshaped = p.reshape(.{ batch_size, plan.n_pad, n_in, steps_k_s }).transpose(.{ 0, 2, 1, 3 });
        return padTensorHigh(reshaped, 3, plan.k_s_pad - steps_k_s, 0);
    }
    var p = padTensorHigh(rs_raw, 0, plan.n_pad - rs_raw.dim(0), 0);
    p = padTensorHigh(p, 1, k_blocks_pad - rs_raw.dim(1), 0);
    const reshaped = p.reshape(.{ plan.n_pad, n_in, steps_k_s }).transpose(.{ 1, 0, 2 });
    return padTensorHigh(reshaped, 2, plan.k_s_pad - steps_k_s, 0);
}

fn prepareW8A16DecodeLhsScale(
    ls_raw: Tensor,
    mode: mosaic_tpu.LhsScaleMode,
    m_pad: i64,
    m_eff: i64,
    k_pad: i64,
    lhs_block_k: i64,
) Tensor {
    const ls = if (ls_raw.dtype() == .f8e8m0) stripTags(ls_raw).bitCast(.u8) else stripTags(ls_raw);
    const pt_rows = mosaic_tpu.sublaneTile(mosaic_tpu.dtypeBytes(zml.kernel.mosaic_tpu.from(ls.dtype())));
    switch (mode) {
        .online => unreachable,
        .per_tensor => return ls.asScalar().broad(.init(.{ pt_rows, 128 }, ls.dtype())),
        .per_row => {
            const padded_m = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            return padded_m.broad(.init(.{ m_pad, 128 }, ls.dtype()));
        },
        .per_block => {
            const k_blocks_pad = @divExact(k_pad, lhs_block_k);
            const k128 = mosaic_tpu.alignUp(k_blocks_pad, 128);
            var p = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            p = padTensorHigh(p, 1, k128 - ls.dim(1), 0);
            return p;
        },
    }
}

fn prepareW8A16PipelineLhsScale(
    ls_raw: Tensor,
    mode: mosaic_tpu.LhsScaleMode,
    has_batch: bool,
    batch_size: i64,
    m_pad: i64,
    m_eff: i64,
    n_in: i64,
    in_block_size: i64,
    k_pad: i64,
    lhs_block_k: i64,
) Tensor {
    const ls = if (ls_raw.dtype() == .f8e8m0) stripTags(ls_raw).bitCast(.u8) else stripTags(ls_raw);
    const pt_rows = mosaic_tpu.sublaneTile(mosaic_tpu.dtypeBytes(zml.kernel.mosaic_tpu.from(ls.dtype())));
    switch (mode) {
        .online => unreachable,
        .per_tensor => {
            if (has_batch) {
                return ls.reshape(.{ batch_size, 1, 1 }).broad(.init(.{ batch_size, pt_rows, 128 }, ls.dtype()));
            }
            return ls.asScalar().broad(.init(.{ pt_rows, 128 }, ls.dtype()));
        },
        .per_row => {
            if (has_batch) {
                const padded_m = padTensorHigh(ls, 1, m_pad - m_eff, 0);
                return padded_m.broad(.init(.{ batch_size, m_pad, 128 }, ls.dtype()));
            }
            const padded_m = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            return padded_m.broad(.init(.{ m_pad, 128 }, ls.dtype()));
        },
        .per_block => {
            const steps_k_ls = @divExact(in_block_size, lhs_block_k);
            const k_blocks_pad = @divExact(k_pad, lhs_block_k);
            const k128 = mosaic_tpu.alignUp(steps_k_ls, 128);
            if (has_batch) {
                var p = padTensorHigh(ls, 1, m_pad - m_eff, 0);
                p = padTensorHigh(p, 2, k_blocks_pad - ls.dim(2), 0);
                const reshaped = p.reshape(.{ batch_size, m_pad, n_in, steps_k_ls }).transpose(.{ 0, 2, 1, 3 });
                return padTensorHigh(reshaped, 3, k128 - steps_k_ls, 0);
            }
            var p = padTensorHigh(ls, 0, m_pad - m_eff, 0);
            p = padTensorHigh(p, 1, k_blocks_pad - ls.dim(1), 0);
            const reshaped = p.reshape(.{ m_pad, n_in, steps_k_ls }).transpose(.{ 1, 0, 2 });
            return padTensorHigh(reshaped, 2, k128 - steps_k_ls, 0);
        },
    }
}

pub fn w8a16ScaledDot(
    lhs: Tensor,
    rhs: Tensor,
    lhs_scale: ?Tensor,
    rhs_scale: Tensor,
    opts: W8A16ScaledDotOpts,
) Tensor {
    stdx.debug.assert(!opts.rhs_scale_swizzled, "w8a16ScaledDot does not support swizzled rhs_scale", .{});
    stdx.debug.assert(opts.block_n == 1 or opts.block_n == 32 or opts.block_n == 128, "w8a16ScaledDot supports block_n in {{1, 32, 128}}, got {d}", .{opts.block_n});
    stdx.debug.assert(opts.block_k == 32 or opts.block_k == 128, "w8a16ScaledDot supports block_k in {{32, 128}}, got {d}", .{opts.block_k});
    stdx.debug.assert(opts.out_dtype == .bf16 or opts.out_dtype == .f32, "w8a16ScaledDot supports .bf16 or .f32 out_dtype, got {}", .{opts.out_dtype});
    stdx.debug.assert(lhs.rank() >= 2 and rhs.rank() >= 2 and rhs.rank() <= lhs.rank(), "invalid ranks lhs={f} rhs={f}", .{ lhs, rhs });
    stdx.debug.assert(lhs.dim(-1) == rhs.dim(-1), "K mismatch between lhs {f} and rhs {f}", .{ lhs, rhs });
    stdx.debug.assert(rhs.dtype() == .f8e4m3fn or rhs.dtype() == .f8e5m2, "rhs must be FP8 (f8e4m3fn/f8e5m2), got {}", .{rhs.dtype()});
    stdx.debug.assert(lhs.dtype() == .bf16 or lhs.dtype() == .f32 or lhs.dtype() == .f8e4m3fn or lhs.dtype() == .f8e5m2, "unsupported lhs dtype {}", .{lhs.dtype()});
    stdx.debug.assert(rhs_scale.dtype() == .f32 or rhs_scale.dtype() == .bf16 or rhs_scale.dtype() == .f8e8m0 or rhs_scale.dtype() == .u8, "unsupported rhs_scale dtype {}", .{rhs_scale.dtype()});

    const lhs_dims = lhs.dims();
    const rhs_dims = rhs.dims();
    const lhs_batch_rank = lhs.rank() - 2;
    const rhs_batch_rank = rhs.rank() - 2;
    const m_orig = lhs_dims[lhs_batch_rank];
    const k_orig = lhs_dims[lhs_batch_rank + 1];
    const n_orig = rhs_dims[rhs_batch_rank];

    var b_lhs: i64 = 1;
    for (lhs_dims[0..lhs_batch_rank]) |d| b_lhs *= d;
    var b_rhs: i64 = 1;
    for (rhs_dims[0..rhs_batch_rank]) |d| b_rhs *= d;

    const batched_weights = (b_rhs > 1);
    if (batched_weights) {
        stdx.debug.assert(b_rhs == b_lhs, "batched rhs count {d} must match lhs batch count {d}", .{ b_rhs, b_lhs });
    }

    const batch_size: i64 = if (batched_weights) b_lhs else 1;
    const m_eff: i64 = if (batched_weights) m_orig else b_lhs * m_orig;

    const lhs_flat = if (batched_weights)
        stripTags(lhs).reshape(.{ batch_size, m_eff, k_orig })
    else
        stripTags(lhs).reshape(.{ m_eff, k_orig });
    const rhs_flat = if (batched_weights)
        stripTags(rhs).reshape(.{ batch_size, n_orig, k_orig })
    else
        stripTags(rhs).reshape(.{ n_orig, k_orig });

    // Normalize compact rhs_scale to [B?, N_s, K_s] without any [N, K] expansion.
    const expected_n_s = divCeil(n_orig, opts.block_n);
    const expected_k_s = divCeil(k_orig, opts.block_k);
    const rs_norm: Tensor = blk: {
        const rs_u = stripTags(rhs_scale);
        stdx.debug.assert(rs_u.rank() >= 2, "w8a16ScaledDot rhs_scale must have rank >= 2, got {f}", .{rhs_scale});
        if (batched_weights) {
            const rs_3d = if (rs_u.rank() == 2)
                rs_u.insertAxes(0, .{._0})
            else blk_r: {
                var b_rs: i64 = 1;
                for (rs_u.dims()[0 .. rs_u.rank() - 2]) |d| b_rs *= d;
                break :blk_r rs_u.reshape(.{ b_rs, rs_u.dim(-2), rs_u.dim(-1) });
            };
            const rs_b = broadcastBatchTensor(rs_3d, batch_size);
            stdx.debug.assert(rs_b.dim(1) == expected_n_s and rs_b.dim(2) == expected_k_s, "unexpected batched rhs_scale shape {f} for N={d}, K={d}, bn={d}, bk={d}", .{ rs_b, n_orig, k_orig, opts.block_n, opts.block_k });
            break :blk rs_b;
        }
        var b_rs: i64 = 1;
        for (rs_u.dims()[0 .. rs_u.rank() - 2]) |d| b_rs *= d;
        stdx.debug.assert(b_rs == 1, "unbatched rhs cannot take batched rhs_scale {f}", .{rhs_scale});
        const rs_2d = rs_u.reshape(.{ rs_u.dim(-2), rs_u.dim(-1) });
        stdx.debug.assert(rs_2d.dim(0) == expected_n_s and rs_2d.dim(1) == expected_k_s, "unexpected rhs_scale shape {f} for N={d}, K={d}, bn={d}, bk={d}", .{ rs_2d, n_orig, k_orig, opts.block_n, opts.block_k });
        break :blk rs_2d;
    };

    // Determine lhs_scale_mode and normalized lhs / lhs_scale.
    const is_unquantized_lhs = (lhs_flat.dtype() == .bf16 or lhs_flat.dtype() == .f32);
    var lhs_work = lhs_flat;
    var lhs_scale_mode: mosaic_tpu.LhsScaleMode = .online;
    var lhs_scale_norm: ?Tensor = null;
    var lhs_block_k: i64 = 0;

    if (is_unquantized_lhs) {
        lhs_scale_mode = .online;
        if (lhs_scale) |ls_raw| {
            stdx.debug.assert(ls_raw.count() == 1, "w8a16ScaledDot rejects non-scalar lhs_scale {f} with unquantized lhs {f}", .{ ls_raw, lhs });
            const ls_f32 = decodeScaleToF32(ls_raw);
            lhs_work = lhs_work.convert(.f32).mul(ls_f32.asScalar().broad(lhs_work.shape().withDtype(.f32))).convert(.bf16);
        }
    } else {
        if (lhs_scale == null) {
            lhs_scale_mode = .per_tensor;
            lhs_scale_norm = if (batched_weights)
                Tensor.scalar(1.0, .f32).broad(.init(.{ batch_size, 1, 1 }, .f32))
            else
                Tensor.scalar(1.0, .f32).reshape(.{ 1, 1 });
        } else {
            const ls_raw = stripTags(lhs_scale.?);
            stdx.debug.assert(ls_raw.dtype() == .f32 or ls_raw.dtype() == .bf16 or ls_raw.dtype() == .f8e8m0 or ls_raw.dtype() == .u8, "unsupported lhs_scale dtype {}", .{ls_raw.dtype()});
            const ls_dt = if (ls_raw.dtype() == .f8e8m0) DataType.u8 else ls_raw.dtype();
            const ls_typed = if (ls_raw.dtype() == .f8e8m0) ls_raw.bitCast(.u8) else ls_raw;
            if (ls_typed.count() == 1) {
                lhs_scale_mode = .per_tensor;
                lhs_scale_norm = if (batched_weights)
                    ls_typed.asScalar().broad(.init(.{ batch_size, 1, 1 }, ls_dt))
                else
                    ls_typed.reshape(.{ 1, 1 });
            } else {
                const ls_m = ls_typed.dim(-2);
                const ls_k = ls_typed.dim(-1);
                if (batched_weights) {
                    var ls_3d = if (ls_typed.rank() == 2)
                        ls_typed.insertAxes(0, .{._0})
                    else if (ls_typed.rank() == 3)
                        ls_typed
                    else blk: {
                        var b_ls: i64 = 1;
                        for (ls_typed.dims()[0 .. ls_typed.rank() - 2]) |d| b_ls *= d;
                        break :blk ls_typed.reshape(.{ b_ls, ls_m, ls_k });
                    };
                    ls_3d = broadcastBatchTensor(ls_3d, batch_size);
                    if (ls_m == 1 and ls_k == 1) {
                        lhs_scale_mode = .per_tensor;
                        lhs_scale_norm = ls_3d;
                    } else if (ls_k == 1) {
                        lhs_scale_mode = .per_row;
                        lhs_scale_norm = if (ls_m == 1) ls_3d.repeat1d(1, @intCast(m_eff)) else ls_3d;
                    } else {
                        lhs_block_k = opts.lhs_block_k orelse inferW8A16LhsBlockK(k_orig, ls_k);
                        stdx.debug.assert(ls_k == divCeil(k_orig, lhs_block_k), "lhs_scale K dim {d} != ceil({d}/{d})", .{ ls_k, k_orig, lhs_block_k });
                        lhs_scale_mode = .per_block;
                        lhs_scale_norm = if (ls_m == 1) ls_3d.repeat1d(1, @intCast(m_eff)) else ls_3d;
                    }
                } else {
                    const ls_2d = blk: {
                        if (ls_typed.rank() == 2) {
                            if (b_lhs > 1 and ls_m == m_orig) {
                                break :blk ls_typed.insertAxes(0, .{._0}).repeat1d(0, @intCast(b_lhs)).reshape(.{ m_eff, ls_k });
                            }
                            if (ls_m == 1) {
                                break :blk ls_typed.repeat1d(0, @intCast(m_eff));
                            }
                            break :blk ls_typed;
                        }
                        var b_ls: i64 = 1;
                        for (ls_typed.dims()[0 .. ls_typed.rank() - 2]) |d| b_ls *= d;
                        var ls_3d = ls_typed.reshape(.{ b_ls, ls_m, ls_k });
                        if (b_ls == 1 and b_lhs > 1) ls_3d = ls_3d.repeat1d(0, @intCast(b_lhs));
                        if (ls_m == 1 and m_orig > 1) ls_3d = ls_3d.repeat1d(1, @intCast(m_orig));
                        break :blk ls_3d.reshape(.{ m_eff, ls_k });
                    };
                    if (ls_k == 1) {
                        lhs_scale_mode = .per_row;
                        lhs_scale_norm = ls_2d;
                    } else {
                        lhs_block_k = opts.lhs_block_k orelse inferW8A16LhsBlockK(k_orig, ls_k);
                        stdx.debug.assert(ls_k == divCeil(k_orig, lhs_block_k), "lhs_scale K dim {d} != ceil({d}/{d})", .{ ls_k, k_orig, lhs_block_k });
                        lhs_scale_mode = .per_block;
                        lhs_scale_norm = ls_2d;
                    }
                }
            }
        }
    }

    const rs_mtt_dt = zml.kernel.mosaic_tpu.from(if (rs_norm.dtype() == .f8e8m0) DataType.u8 else rs_norm.dtype());
    const ls_mtt_dt = if (lhs_scale_norm) |lsn| zml.kernel.mosaic_tpu.from(lsn.dtype()) else zml.kernel.mosaic_tpu.from(DataType.f32);

    const plan = mosaic_tpu.selectW8A16Plan(
        batch_size,
        m_eff,
        n_orig,
        k_orig,
        opts.block_n,
        opts.block_k,
        zml.kernel.mosaic_tpu.from(lhs_work.dtype()),
        rs_mtt_dt,
        ls_mtt_dt,
        zml.kernel.mosaic_tpu.from(opts.out_dtype),
        lhs_scale_mode,
        lhs_block_k,
        opts.impl,
        opts.tile_override,
        decode_pad_m_to_32,
    );

    const m_ax: usize = if (batched_weights) 1 else 0;
    const k_ax: usize = if (batched_weights) 2 else 1;
    const n_ax: usize = if (batched_weights) 1 else 0;

    var lhs_padded = padTensorHigh(lhs_work, m_ax, plan.m_pad - m_eff, 0);
    lhs_padded = padTensorHigh(lhs_padded, k_ax, plan.k_pad - k_orig, 0);

    var rhs_padded = padTensorHigh(rhs_flat, n_ax, plan.n_pad - n_orig, 0);
    rhs_padded = padTensorHigh(rhs_padded, k_ax, plan.k_pad - k_orig, 0);

    const rhs_scale_prepared = prepareW8A16RhsScale(rs_norm, batched_weights, batch_size, plan, opts.block_n, opts.block_k);

    const out_shape = if (batched_weights)
        Shape.init(.{ batch_size, plan.m_pad, plan.n_pad }, opts.out_dtype)
    else
        Shape.init(.{ plan.m_pad, plan.n_pad }, opts.out_dtype);

    const out_padded: Tensor = switch (plan.regime) {
        .decode_full_k => blk: {
            stdx.debug.assert(!batched_weights, "w8a16 decode_full_k requires batch_size == 1", .{});
            const d_cfg: mosaic_tpu.w8a16.Cfg = .{
                .m = plan.m_pad,
                .n = plan.n_pad,
                .k = plan.k_pad,
                .bn = plan.bn,
                .in_block_size = plan.k_pad,
                .block_n = opts.block_n,
                .block_k = opts.block_k,
                .n_s_pad = plan.n_s_pad,
                .k_s_pad = plan.k_s_pad,
                .n_lane_mult = plan.n_lane_mult,
                .depth = plan.depth,
                .split_rhs_dma = plan.split_rhs_dma,
                .lhs_dtype = zml.kernel.mosaic_tpu.from(lhs_padded.dtype()),
                .rhs_dtype = zml.kernel.mosaic_tpu.from(rhs_padded.dtype()),
                .rhs_scale_dtype = zml.kernel.mosaic_tpu.from(rhs_scale_prepared.dtype()),
                .lhs_scale_dtype = ls_mtt_dt,
                .out_dtype = zml.kernel.mosaic_tpu.from(opts.out_dtype),
                .lhs_scale_mode = lhs_scale_mode,
                .lhs_block_k = lhs_block_k,
                .impl = plan.impl,
                .vmem_limit_bytes = plan.vmem_limit_bytes,
            };
            if (lhs_scale_mode == .online) {
                break :blk mosaic_tpu.w8a16.DecodeKernel.call(
                    .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_prepared },
                    .{ .out = out_shape },
                    .{ .cfg = d_cfg, .extras = .{
                        .vmem_limit_bytes = plan.vmem_limit_bytes,
                        .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
                        .output_memory_spaces = &.{.hbm},
                    } },
                ).out;
            }
            const ls_prepared = prepareW8A16DecodeLhsScale(lhs_scale_norm.?, lhs_scale_mode, plan.m_pad, m_eff, plan.k_pad, lhs_block_k);
            break :blk mosaic_tpu.w8a16.DecodePreQuantKernel.call(
                .{ .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = ls_prepared, .rhs_scale = rhs_scale_prepared },
                .{ .out = out_shape },
                .{ .cfg = d_cfg, .extras = .{
                    .vmem_limit_bytes = plan.vmem_limit_bytes,
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{.hbm},
                } },
            ).out;
        },
        .prefill_pipeline => blk: {
            const p_cfg: mosaic_tpu.w8a16.Cfg = .{
                .batch_size = batch_size,
                .m = plan.m_pad,
                .n = plan.n_pad,
                .k = plan.k_pad,
                .bm = plan.bm,
                .bn = plan.bn,
                .in_block_size = plan.in_block_size,
                .block_n = opts.block_n,
                .block_k = opts.block_k,
                .n_s_pad = plan.n_s_pad,
                .k_s_pad = plan.k_s_pad,
                .n_lane_mult = plan.n_lane_mult,
                .lhs_dtype = zml.kernel.mosaic_tpu.from(lhs_padded.dtype()),
                .rhs_dtype = zml.kernel.mosaic_tpu.from(rhs_padded.dtype()),
                .rhs_scale_dtype = zml.kernel.mosaic_tpu.from(rhs_scale_prepared.dtype()),
                .lhs_scale_dtype = ls_mtt_dt,
                .out_dtype = zml.kernel.mosaic_tpu.from(opts.out_dtype),
                .lhs_scale_mode = lhs_scale_mode,
                .lhs_block_k = lhs_block_k,
                .impl = plan.impl,
                .vmem_limit_bytes = plan.vmem_limit_bytes,
            };
            if (lhs_scale_mode == .online) {
                break :blk mosaic_tpu.w8a16.PrefillKernel.call(
                    .{ .lhs = lhs_padded, .rhs = rhs_padded, .rhs_scale = rhs_scale_prepared },
                    .{ .out = out_shape },
                    .{ .cfg = p_cfg, .extras = .{
                        .vmem_limit_bytes = plan.vmem_limit_bytes,
                        .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
                        .output_memory_spaces = &.{.hbm},
                    } },
                ).out;
            }
            const ls_prepared = prepareW8A16PipelineLhsScale(lhs_scale_norm.?, lhs_scale_mode, batched_weights, batch_size, plan.m_pad, m_eff, p_cfg.nIn(), p_cfg.in_block_size, plan.k_pad, lhs_block_k);
            break :blk mosaic_tpu.w8a16.PrefillPreQuantKernel.call(
                .{ .lhs = lhs_padded, .rhs = rhs_padded, .lhs_scale = ls_prepared, .rhs_scale = rhs_scale_prepared },
                .{ .out = out_shape },
                .{ .cfg = p_cfg, .extras = .{
                    .vmem_limit_bytes = plan.vmem_limit_bytes,
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{.hbm},
                } },
            ).out;
        },
    };

    var out_sliced = out_padded;
    if (plan.m_pad > m_eff) {
        out_sliced = out_sliced.slice(m_ax, .{ .end = m_eff });
    }
    if (plan.n_pad > n_orig) {
        const slice_n_ax: usize = if (batched_weights) 2 else 1;
        out_sliced = out_sliced.slice(slice_n_ax, .{ .end = n_orig });
    }

    var res_shape = Shape.scalar(opts.out_dtype);
    for (0..lhs_batch_rank) |i| {
        res_shape = res_shape.appendDim(lhs_dims[i], lhs.shape().tag(i));
    }
    const m_tag = lhs.shape().tag(lhs_batch_rank);
    const n_tag = rhs.shape().tag(rhs_batch_rank);
    res_shape = res_shape.appendDim(m_orig, m_tag);
    res_shape = res_shape.appendDim(n_orig, if (n_tag != Shape.TagUnknown and res_shape.hasTag(n_tag) != null) Shape.TagUnknown else n_tag);
    return out_sliced.reshape(res_shape);
}

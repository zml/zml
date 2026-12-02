const std = @import("std");

const mlir = @import("mlir");
const mosaic_tpu_dialect = @import("mlir/dialects/mosaic_tpu");
const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");

pub const blockwise_fp8 = @import("blockwise_fp8.zig");
pub const decode_fp8 = @import("decode_fp8.zig");
pub const w8a16 = @import("w8a16.zig");

pub const LhsScaleMode = blockwise_fp8.LhsScaleMode;
pub const KernelImpl = blockwise_fp8.KernelImpl;
pub const alignUp = blockwise_fp8.alignUp;

pub const MiB: i64 = 1024 * 1024;
pub const PREFILL_VMEM_LIMIT_BYTES: i64 = 48 * MiB;
pub const DECODE_VMEM_LIMIT_BYTES: i64 = 56 * MiB;
pub const MIN_VMEM_LIMIT_BYTES: i64 = 16 * MiB;

pub const ImplMode = enum {
    auto,
    tpu_matmul,
    dual_mxu,
    decode_full_k,
};

pub const Regime = enum {
    decode_full_k,
    prefill_pipeline,
};

pub const TileConfig = struct {
    bm: i64,
    bn: i64,
    in_block_size: i64,
    n_lane_mult: i64 = 2,
    depth: i64 = 3,
    split_rhs_dma: i64 = 1,
    regime: ?Regime = null,
    kernel_impl: ?KernelImpl = null,
};

pub const ExecutionPlan = struct {
    regime: Regime,
    impl: KernelImpl,
    m_pad: i64,
    n_pad: i64,
    k_pad: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    n_lane_mult: i64,
    depth: i64,
    split_rhs_dma: i64,
    vmem_need_bytes: i64,
    vmem_limit_bytes: i64,
};

/// Sublane tiling factor on TPU v7x: `(8 * max(1, 4 / elem_bytes), 128)`.
/// 1B -> 32 rows, 2B -> 16 rows, 4B -> 8 rows.
pub fn sublaneTile(elem_bytes: i64) i64 {
    std.debug.assert(elem_bytes == 1 or elem_bytes == 2 or elem_bytes == 4);
    return 8 * @max(@as(i64, 1), @divExact(@as(i64, 4), elem_bytes));
}

pub fn paddedBytes(shape: []const i64, elem_bytes: i64) i64 {
    if (shape.len == 0) return 128 * 8 * elem_bytes;
    const lanes = alignUp(shape[shape.len - 1], 128);
    const rows = if (shape.len >= 2) alignUp(shape[shape.len - 2], sublaneTile(elem_bytes)) else 1;
    var lead: i64 = 1;
    for (shape[0 .. shape.len - @min(shape.len, 2)]) |d| lead *= d;
    return lead * rows * lanes * elem_bytes;
}

fn alignUpMiB(bytes: i64) i64 {
    return alignUp(bytes, MiB);
}

pub fn dtypeBytes(dt: mtt.DType) i64 {
    return switch (dt) {
        .f8e4m3fn, .f8e5m2, .f8e8m0, .i8 => 1,
        .bf16, .f16, .i16 => 2,
        .f32, .i32 => 4,
        else => 4,
    };
}

pub fn estimatePipelineVmem(
    batch_size: i64,
    m_pad: i64,
    n_pad: i64,
    k_pad: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    bk: i64,
    n_lane_mult: i64,
    lhs_bytes: i64,
    out_bytes: i64,
    lhs_scale_mode: LhsScaleMode,
) i64 {
    const steps_k = @divExact(in_block_size, bk);
    const n_batch = @divExact(m_pad, bm);
    const n_out = @divExact(n_pad, bn);
    const n_in = @divExact(k_pad, in_block_size);
    const online_quant = lhs_scale_mode == .online;
    const trivial_lhs = (batch_size == 1 and n_batch == 1 and n_in == 1);
    const compute_tile_n = 256 * n_lane_mult;
    const steps_n = @divExact(bn, compute_tile_n);
    const save_xq = online_quant and n_in == 1 and n_out > 1;
    const cache_local_xq = online_quant and (save_xq or steps_n > 1);

    const v_lhs = (if (trivial_lhs) @as(i64, 1) else @as(i64, 2)) * paddedBytes(&.{ bm, in_block_size }, lhs_bytes);
    const v_rhs = 3 * paddedBytes(&.{ bn, in_block_size }, 1);
    const v_rscale = 2 * paddedBytes(&.{ steps_k, 1, bn }, 4);
    const v_lscale: i64 = switch (lhs_scale_mode) {
        .online => 0,
        .per_tensor => (if (batch_size > 1) @as(i64, 2) else @as(i64, 1)) * paddedBytes(&.{ 8, 128 }, 4),
        .per_row => 2 * paddedBytes(&.{ bm, 128 }, 4),
        .per_block => 2 * paddedBytes(&.{ bm, alignUp(steps_k, 128) }, 4),
    };
    const v_out = 2 * paddedBytes(&.{ bm, bn }, out_bytes);
    const v_acc: i64 = if (n_in > 1) paddedBytes(&.{ bm, bn }, 4) else 0;
    const v_save_xq: i64 = if (cache_local_xq)
        paddedBytes(&.{ bm, in_block_size }, 1) + steps_k * paddedBytes(&.{ bm, 128 }, 4)
    else
        0;
    const v_vpu_quant: i64 = if (online_quant)
        2 * paddedBytes(&.{ bm, bk }, 4) + paddedBytes(&.{ bm, bk }, 1)
    else
        0;
    const v_vpu_acc = 2 * paddedBytes(&.{ bm, compute_tile_n }, 4);

    return v_lhs + v_rhs + v_rscale + v_lscale + v_out + v_acc + v_save_xq + v_vpu_quant + v_vpu_acc;
}

pub fn estimateDecodeVmem(
    m_pad: i64,
    k_pad: i64,
    bn: i64,
    bk: i64,
    depth: i64,
    n_lane_mult: i64,
    lhs_bytes: i64,
    out_bytes: i64,
    lhs_scale_mode: LhsScaleMode,
) i64 {
    const bm_vec = alignUp(m_pad, 32);
    const k_blocks = @divExact(k_pad, bk);
    const online_quant = lhs_scale_mode == .online;
    const compute_tile_n = 256 * n_lane_mult;

    const v_lhs: i64 = if (online_quant) paddedBytes(&.{ m_pad, k_pad }, lhs_bytes) else 0;
    const v_lhs_q = paddedBytes(&.{ bm_vec, k_pad }, 1);
    const v_lhs_s: i64 = switch (lhs_scale_mode) {
        .online, .per_block => paddedBytes(&.{ bm_vec, alignUp(k_blocks, 128) }, 4),
        .per_row => paddedBytes(&.{ bm_vec, 128 }, 4),
        .per_tensor => paddedBytes(&.{ 8, 128 }, 4),
    };
    const v_rhs = depth * paddedBytes(&.{ bn, k_pad }, 1);
    const v_rscale = depth * paddedBytes(&.{ k_blocks, 1, bn }, 4);
    const v_out = 2 * paddedBytes(&.{ m_pad, bn }, out_bytes);
    const v_vpu: i64 = (if (online_quant) 2 * paddedBytes(&.{ 32, bk }, 4) else 0) +
        paddedBytes(&.{ bm_vec, bn }, 4) +
        paddedBytes(&.{ bm_vec, compute_tile_n }, 4);

    return v_lhs + v_lhs_q + v_lhs_s + v_rhs + v_rscale + v_out + v_vpu;
}

fn pipelineScopedLimit(v_need: i64) i64 {
    return alignUpMiB(@min(PREFILL_VMEM_LIMIT_BYTES, @max(MIN_VMEM_LIMIT_BYTES, @divCeil(v_need * 5, 4))));
}

fn decodeScopedLimit(v_need: i64) i64 {
    return alignUpMiB(@min(DECODE_VMEM_LIMIT_BYTES, @max(MIN_VMEM_LIMIT_BYTES, @divCeil(v_need * 5, 4))));
}

fn pickDecodeBn(n: i64) [3]i64 {
    // Prefer largest bn (up to 1024) that keeps N-padding waste <= 25%.
    const candidates = [_]i64{ 1024, 512, 256 };
    var out: [3]i64 = .{ 256, 512, 1024 };
    var count: usize = 0;
    for (candidates) |bn| {
        const n_pad = alignUp(n, bn);
        if ((n_pad - n) * 4 <= n) {
            out[count] = bn;
            count += 1;
        }
    }
    for (candidates) |bn| {
        const n_pad = alignUp(n, bn);
        if ((n_pad - n) * 4 > n) {
            out[count] = bn;
            count += 1;
        }
    }
    return out;
}

pub fn selectPlan(
    batch_size: i64,
    m: i64,
    n: i64,
    k: i64,
    bk: i64,
    lhs_dt: mtt.DType,
    out_dt: mtt.DType,
    lhs_scale_mode: LhsScaleMode,
    impl_mode: ImplMode,
    override: ?TileConfig,
    decode_pad_m_to_32: bool,
) ExecutionPlan {
    const lhs_bytes = dtypeBytes(lhs_dt);
    const out_bytes = dtypeBytes(out_dt);
    // Mosaic TPU rejects 1-byte (32,128)-tiled `memref_slice` with M not aligned to tile dims (e.g. M < 32),
    // so PreQuantKernel pads M to a multiple of 32 in HBM whenever `lhs_scale_mode != .online`.
    const effective_decode_pad_m = decode_pad_m_to_32 or (lhs_scale_mode != .online and @mod(m, 32) != 0);

    if (override) |ov| {
        const regime: Regime = if (impl_mode == .decode_full_k) .decode_full_k else .prefill_pipeline;
        const m_pad = if (regime == .decode_full_k)
            (if (effective_decode_pad_m) alignUp(m, 32) else m)
        else
            alignUp(m, ov.bm);
        const n_pad = alignUp(n, ov.bn);
        const k_pad = alignUp(k, ov.in_block_size);
        const v_need = if (regime == .decode_full_k)
            estimateDecodeVmem(m_pad, k_pad, ov.bn, bk, ov.depth, ov.n_lane_mult, lhs_bytes, out_bytes, lhs_scale_mode)
        else
            estimatePipelineVmem(batch_size, m_pad, n_pad, k_pad, ov.bm, ov.bn, ov.in_block_size, bk, ov.n_lane_mult, lhs_bytes, out_bytes, lhs_scale_mode);
        return .{
            .regime = regime,
            .impl = if (impl_mode == .dual_mxu) .dual_mxu else .tpu_matmul,
            .m_pad = m_pad,
            .n_pad = n_pad,
            .k_pad = k_pad,
            .bm = ov.bm,
            .bn = ov.bn,
            .in_block_size = ov.in_block_size,
            .n_lane_mult = ov.n_lane_mult,
            .depth = ov.depth,
            .split_rhs_dma = ov.split_rhs_dma,
            .vmem_need_bytes = v_need,
            .vmem_limit_bytes = if (regime == .decode_full_k) decodeScopedLimit(v_need) else pipelineScopedLimit(v_need),
        };
    }

    // 1. Decode / small-M regime (`M <= 288`, `batch_size == 1`)
    const want_decode = (batch_size == 1 and m <= 288) and (impl_mode == .auto or impl_mode == .decode_full_k);
    if (want_decode) {
        const m_pad = if (effective_decode_pad_m) alignUp(m, 32) else m;
        const k_pad = alignUp(k, bk);
        const bn_order = pickDecodeBn(n);
        const depths = [_]i64{ 3, 2 };
        for (depths) |depth| {
            for (bn_order) |bn| {
                const n_pad = alignUp(n, bn);
                const n_lane_mult: i64 = if (bn >= 512) 2 else 1;
                const v_need = estimateDecodeVmem(m_pad, k_pad, bn, bk, depth, n_lane_mult, lhs_bytes, out_bytes, lhs_scale_mode);
                if (@divCeil(v_need * 5, 4) <= DECODE_VMEM_LIMIT_BYTES) {
                    const split: i64 = if (bn >= 1024 and @divExact(n_pad, bn) >= 2) 2 else 1;
                    return .{
                        .regime = .decode_full_k,
                        .impl = .tpu_matmul,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_pad,
                        .bm = alignUp(m_pad, 32),
                        .bn = bn,
                        .in_block_size = k_pad,
                        .n_lane_mult = n_lane_mult,
                        .depth = depth,
                        .split_rhs_dma = split,
                        .vmem_need_bytes = v_need,
                        .vmem_limit_bytes = decodeScopedLimit(v_need),
                    };
                }
            }
        }
        // If explicitly requested decode_full_k and even bn=256 depth=2 exceeded 56 MiB, fail only if forced, else fall through to pipeline.
        if (impl_mode == .decode_full_k) {
            const bn: i64 = 256;
            const v_need = estimateDecodeVmem(m_pad, k_pad, bn, bk, 2, 1, lhs_bytes, out_bytes, lhs_scale_mode);
            return .{
                .regime = .decode_full_k,
                .impl = .tpu_matmul,
                .m_pad = m_pad,
                .n_pad = alignUp(n, bn),
                .k_pad = k_pad,
                .bm = alignUp(m_pad, 32),
                .bn = bn,
                .in_block_size = k_pad,
                .n_lane_mult = 1,
                .depth = 2,
                .split_rhs_dma = 1,
                .vmem_need_bytes = v_need,
                .vmem_limit_bytes = @min(62 * MiB, alignUpMiB(@divCeil(v_need * 5, 4))),
            };
        }
    }

    // 2. Prefill / general `emitPipeline` regime (empirically tuned on TPU7x:
    //    `bm=128` avoids 64-VREG spilling, `bn=1024/512` maximizes MXU overlap, `n_in=1` enables `save_xq` and eliminates `acc_scratch`).
    const desired_impl: KernelImpl = if (impl_mode == .dual_mxu) .dual_mxu else .tpu_matmul;
    const m_aligned_32 = alignUp(m, 32);
    const bm_candidates = [_]i64{ 128, 256, 64, 32, 512 };
    const bn_candidates = [_]i64{ 1024, 512, 2048, 256 };

    // Order `bn` preferring minimal N-padding waste (<= 15%) and empirically optimal N tiles.
    var bn_order: [4]i64 = undefined;
    var bn_count: usize = 0;
    for (bn_candidates) |bn| {
        if (desired_impl == .dual_mxu and bn < 512) continue;
        const n_pad = alignUp(n, bn);
        if ((n_pad - n) * 100 <= n * 15) {
            bn_order[bn_count] = bn;
            bn_count += 1;
        }
    }
    for (bn_candidates) |bn| {
        if (desired_impl == .dual_mxu and bn < 512) continue;
        const n_pad = alignUp(n, bn);
        if ((n_pad - n) * 100 > n * 15) {
            bn_order[bn_count] = bn;
            bn_count += 1;
        }
    }

    const k_aligned = alignUp(k, bk);
    var in_blk_candidates: [16]i64 = undefined;
    var in_blk_count: usize = 0;
    // Prefer exact divisors of `k_aligned` that are multiples of `bk` (largest first, e.g. full K, K/2, K/4, ...),
    // then standard multiples `{2048, 1024, bk}` down to `bk`.
    const div_candidates = [_]i64{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 16 };
    for (div_candidates) |d| {
        if (@mod(k_aligned, d) == 0) {
            const cand = @divExact(k_aligned, d);
            if (cand >= bk and @mod(cand, bk) == 0 and cand <= 9216) {
                var seen = false;
                for (in_blk_candidates[0..in_blk_count]) |prev| {
                    if (prev == cand) {
                        seen = true;
                        break;
                    }
                }
                if (!seen and in_blk_count < in_blk_candidates.len) {
                    in_blk_candidates[in_blk_count] = cand;
                    in_blk_count += 1;
                }
            }
        }
    }
    const fixed_k = [_]i64{ 2048, 1024, 512, bk };
    for (fixed_k) |cand| {
        if (cand >= bk and @mod(cand, bk) == 0) {
            var seen = false;
            for (in_blk_candidates[0..in_blk_count]) |prev| {
                if (prev == cand) {
                    seen = true;
                    break;
                }
            }
            if (!seen and in_blk_count < in_blk_candidates.len) {
                in_blk_candidates[in_blk_count] = cand;
                in_blk_count += 1;
            }
        }
    }

    // Pass A: Prefer single-K-step (`n_in == 1`, `in_block_size == k_aligned`) when it fits within 48 MiB VMEM.
    if (k_aligned <= 9216) {
        for (bm_candidates) |bm_cand| {
            if (bm_cand == 512) continue;
            if (bm_cand > m_aligned_32 and bm_cand > 32) continue;
            const bm = @min(m_aligned_32, bm_cand);
            const m_pad = alignUp(m, bm);
            for (bn_order[0..bn_count]) |bn| {
                const n_pad = alignUp(n, bn);
                const n_lane_mult: i64 = if (bn >= 512) 2 else 1;
                const v_need = estimatePipelineVmem(batch_size, m_pad, n_pad, k_aligned, bm, bn, k_aligned, bk, n_lane_mult, lhs_bytes, out_bytes, lhs_scale_mode);
                if (@divCeil(v_need * 5, 4) <= PREFILL_VMEM_LIMIT_BYTES) {
                    return .{
                        .regime = .prefill_pipeline,
                        .impl = desired_impl,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_aligned,
                        .bm = bm,
                        .bn = bn,
                        .in_block_size = k_aligned,
                        .n_lane_mult = n_lane_mult,
                        .depth = 3,
                        .split_rhs_dma = 1,
                        .vmem_need_bytes = v_need,
                        .vmem_limit_bytes = pipelineScopedLimit(v_need),
                    };
                }
            }
        }
    }

    // Pass B: Multi-K-step fallback (`n_in > 1`).

    for (bm_candidates) |bm_cand| {
        if (bm_cand > m_aligned_32 and bm_cand > 32) continue;
        const bm = @min(m_aligned_32, bm_cand);
        const m_pad = alignUp(m, bm);
        for (bn_order[0..bn_count]) |bn| {
            const n_pad = alignUp(n, bn);
            const n_lane_mult: i64 = if (bn >= 512) 2 else 1;
            for (in_blk_candidates[0..in_blk_count]) |in_blk| {
                const k_pad = alignUp(k, in_blk);
                // Avoid excessive K padding (> 25%) when a smaller `in_blk` exists.
                if ((k_pad - k) * 4 > k and in_blk > bk) continue;
                const v_need = estimatePipelineVmem(batch_size, m_pad, n_pad, k_pad, bm, bn, in_blk, bk, n_lane_mult, lhs_bytes, out_bytes, lhs_scale_mode);
                if (@divCeil(v_need * 5, 4) <= PREFILL_VMEM_LIMIT_BYTES) {
                    return .{
                        .regime = .prefill_pipeline,
                        .impl = desired_impl,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_pad,
                        .bm = bm,
                        .bn = bn,
                        .in_block_size = in_blk,
                        .n_lane_mult = n_lane_mult,
                        .depth = 3,
                        .split_rhs_dma = 1,
                        .vmem_need_bytes = v_need,
                        .vmem_limit_bytes = pipelineScopedLimit(v_need),
                    };
                }
            }
        }
    }

    // Guaranteed minimal fallback (`bm = min(m_aligned_32, 32)`, `bn = 256/512`, `in_block_size = bk`).
    const fb_bm = @min(m_aligned_32, @as(i64, 32));
    const fb_bn: i64 = if (desired_impl == .dual_mxu) 512 else 256;
    const fb_mult: i64 = if (fb_bn >= 512) 2 else 1;
    const fb_m = alignUp(m, fb_bm);
    const fb_n = alignUp(n, fb_bn);
    const fb_k = alignUp(k, bk);
    const fb_v = estimatePipelineVmem(batch_size, fb_m, fb_n, fb_k, fb_bm, fb_bn, bk, bk, fb_mult, lhs_bytes, out_bytes, lhs_scale_mode);
    return .{
        .regime = .prefill_pipeline,
        .impl = desired_impl,
        .m_pad = fb_m,
        .n_pad = fb_n,
        .k_pad = fb_k,
        .bm = fb_bm,
        .bn = fb_bn,
        .in_block_size = bk,
        .n_lane_mult = fb_mult,
        .depth = 3,
        .split_rhs_dma = 1,
        .vmem_need_bytes = fb_v,
        .vmem_limit_bytes = pipelineScopedLimit(fb_v),
    };
}

pub const W8A16Plan = struct {
    regime: Regime,
    impl: KernelImpl,
    m_pad: i64,
    n_pad: i64,
    k_pad: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    n_s_pad: i64,
    k_s_pad: i64,
    n_lane_mult: i64,
    depth: i64,
    split_rhs_dma: i64,
    vmem_need_bytes: i64,
    vmem_limit_bytes: i64,
};

fn computeW8A16ScalePads(
    n_pad: i64,
    k_pad: i64,
    in_block_size: i64,
    block_n: i64,
    block_k: i64,
    rhs_scale_bytes: i64,
) struct { n_s_pad: i64, k_s_pad: i64 } {
    if (block_n > 1) {
        const load_rows = sublaneTile(rhs_scale_bytes);
        return .{
            .n_s_pad = alignUp(@divExact(n_pad, block_n), load_rows),
            .k_s_pad = alignUp(@divExact(k_pad, block_k), 128),
        };
    }
    return .{
        .n_s_pad = n_pad,
        .k_s_pad = alignUp(@divExact(in_block_size, block_k), 128),
    };
}

fn canPredecodeRhsScale(block_n: i64, n_s_pad: i64, k_s_pad: i64, rhs_scale_bytes: i64) bool {
    return block_n > 1 and rhs_scale_bytes < 4 and paddedBytes(&.{ n_s_pad, k_s_pad }, 4) <= 4 * MiB;
}

pub fn estimateW8A16PipelineVmem(
    batch_size: i64,
    m_pad: i64,
    n_pad: i64,
    k_pad: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    block_n: i64,
    block_k: i64,
    n_lane_mult: i64,
    lhs_bytes: i64,
    rhs_scale_bytes: i64,
    lhs_scale_bytes: i64,
    out_bytes: i64,
    lhs_scale_mode: LhsScaleMode,
    lhs_block_k: i64,
) i64 {
    const n_batch = @divExact(m_pad, bm);
    const n_in = @divExact(k_pad, in_block_size);
    const trivial_lhs = (batch_size == 1 and n_batch == 1 and n_in == 1);
    const compute_tile_n = 256 * n_lane_mult;
    const sp = computeW8A16ScalePads(n_pad, k_pad, in_block_size, block_n, block_k, rhs_scale_bytes);

    const v_lhs = (if (trivial_lhs) @as(i64, 1) else @as(i64, 2)) * paddedBytes(&.{ bm, in_block_size }, lhs_bytes);
    const v_rhs = 3 * paddedBytes(&.{ bn, in_block_size }, 1);
    const v_rscale_raw: i64 = if (block_n > 1)
        (if (batch_size > 1) @as(i64, 2) else @as(i64, 1)) * paddedBytes(&.{ sp.n_s_pad, sp.k_s_pad }, rhs_scale_bytes)
    else
        2 * paddedBytes(&.{ bn, sp.k_s_pad }, rhs_scale_bytes);
    const v_rscale_f32: i64 = if (canPredecodeRhsScale(block_n, sp.n_s_pad, sp.k_s_pad, rhs_scale_bytes))
        paddedBytes(&.{ sp.n_s_pad, sp.k_s_pad }, 4)
    else
        0;
    const v_rscale = v_rscale_raw + v_rscale_f32;
    const pt_rows = sublaneTile(lhs_scale_bytes);
    const v_lscale: i64 = switch (lhs_scale_mode) {
        .online => 0,
        .per_tensor => (if (batch_size > 1) @as(i64, 2) else @as(i64, 1)) * paddedBytes(&.{ pt_rows, 128 }, lhs_scale_bytes),
        .per_row => 2 * paddedBytes(&.{ bm, 128 }, lhs_scale_bytes),
        .per_block => 2 * paddedBytes(&.{ bm, alignUp(@divExact(in_block_size, lhs_block_k), 128) }, lhs_scale_bytes),
    };
    const v_out = 2 * paddedBytes(&.{ bm, bn }, out_bytes);
    const v_acc: i64 = if (n_in > 1) paddedBytes(&.{ bm, bn }, 4) else 0;
    const v_vpu = paddedBytes(&.{ bm, compute_tile_n }, 4) +
        2 * paddedBytes(&.{ 256, 256 }, 4) +
        2 * paddedBytes(&.{ 256, 256 }, 2);

    return v_lhs + v_rhs + v_rscale + v_lscale + v_out + v_acc + v_vpu;
}

pub fn estimateW8A16DecodeVmem(
    m_pad: i64,
    n_pad: i64,
    k_pad: i64,
    bn: i64,
    block_n: i64,
    block_k: i64,
    depth: i64,
    n_lane_mult: i64,
    lhs_bytes: i64,
    rhs_scale_bytes: i64,
    lhs_scale_bytes: i64,
    out_bytes: i64,
    lhs_scale_mode: LhsScaleMode,
    lhs_block_k: i64,
) i64 {
    const align_rows: i64 = if (lhs_bytes == 1 or (lhs_scale_mode != .online and lhs_scale_bytes == 1)) 32 else 16;
    const bm_vec = alignUp(m_pad, align_rows);
    const compute_tile_n = 256 * n_lane_mult;
    const sp = computeW8A16ScalePads(n_pad, k_pad, k_pad, block_n, block_k, rhs_scale_bytes);
    const pt_rows = sublaneTile(lhs_scale_bytes);

    const v_lhs_bf16 = paddedBytes(&.{ bm_vec, k_pad }, 2);
    const v_lhs_raw: i64 = if (lhs_bytes == 2 and m_pad == bm_vec) 0 else paddedBytes(&.{ m_pad, k_pad }, lhs_bytes);
    const v_lscale: i64 = switch (lhs_scale_mode) {
        .online => 0,
        .per_tensor => paddedBytes(&.{ pt_rows, 128 }, lhs_scale_bytes),
        .per_row => paddedBytes(&.{ m_pad, 128 }, lhs_scale_bytes),
        .per_block => paddedBytes(&.{ m_pad, alignUp(@divExact(k_pad, lhs_block_k), 128) }, lhs_scale_bytes),
    };
    const v_rhs = depth * paddedBytes(&.{ bn, k_pad }, 1);
    const v_rscale_raw: i64 = if (block_n > 1)
        paddedBytes(&.{ sp.n_s_pad, sp.k_s_pad }, rhs_scale_bytes)
    else
        depth * paddedBytes(&.{ bn, sp.k_s_pad }, rhs_scale_bytes);
    const v_rscale_f32: i64 = if (canPredecodeRhsScale(block_n, sp.n_s_pad, sp.k_s_pad, rhs_scale_bytes))
        paddedBytes(&.{ sp.n_s_pad, sp.k_s_pad }, 4)
    else
        0;
    const v_rscale = v_rscale_raw + v_rscale_f32;
    const v_out = 2 * paddedBytes(&.{ m_pad, bn }, out_bytes);
    const v_vpu = paddedBytes(&.{ bm_vec, bn }, 4) +
        paddedBytes(&.{ bm_vec, compute_tile_n }, 4) +
        2 * paddedBytes(&.{ 256, 256 }, 4);

    return v_lhs_bf16 + v_lhs_raw + v_lscale + v_rhs + v_rscale + v_out + v_vpu;
}

fn pickW8A16DecodeBn(n: i64) [3]i64 {
    if (n <= 256) return .{ 256, 512, 1024 };
    const candidates = [_]i64{ 1024, 512, 256 };
    const small_first = [_]i64{ 256, 512, 1024 };
    var out: [3]i64 = .{ 256, 512, 1024 };
    var count: usize = 0;
    // Prefer exact divisors first to eliminate multi-MB runtime HBM weight `pad` copies
    // (e.g. DeepSeek-V4.1 `wq_a_wkv` N=1792 = 7*256 avoids padding to 2048).
    for (candidates) |bn| {
        if (@mod(n, bn) == 0) {
            out[count] = bn;
            count += 1;
        }
    }
    for (candidates) |bn| {
        const n_pad = alignUp(n, bn);
        if (@mod(n, bn) != 0 and (n_pad - n) * 4 <= n) {
            out[count] = bn;
            count += 1;
        }
    }
    for (small_first) |bn| {
        const n_pad = alignUp(n, bn);
        if (@mod(n, bn) != 0 and (n_pad - n) * 4 > n) {
            out[count] = bn;
            count += 1;
        }
    }
    return out;
}

pub fn selectW8A16Plan(
    batch_size: i64,
    m: i64,
    n: i64,
    k: i64,
    block_n: i64,
    block_k: i64,
    lhs_dt: mtt.DType,
    rhs_scale_dt: mtt.DType,
    lhs_scale_dt: mtt.DType,
    out_dt: mtt.DType,
    lhs_scale_mode: LhsScaleMode,
    lhs_block_k: i64,
    impl_mode: ImplMode,
    override: ?TileConfig,
    decode_pad_m_to_32: bool,
) W8A16Plan {
    const lhs_bytes = dtypeBytes(lhs_dt);
    const rhs_scale_bytes = dtypeBytes(rhs_scale_dt);
    const lhs_scale_bytes = dtypeBytes(lhs_scale_dt);
    const out_bytes = dtypeBytes(out_dt);
    const effective_decode_pad_m = decode_pad_m_to_32 or ((lhs_bytes == 1 or lhs_scale_mode != .online) and @mod(m, 32) != 0);
    const min_in_blk: i64 = if (lhs_scale_mode == .per_block and lhs_block_k >= 256) lhs_block_k else 256;
    const min_bm: i64 = if (lhs_bytes == 1 or (lhs_scale_mode != .online and lhs_scale_bytes == 1)) 32 else 16;

    if (override) |ov| {
        const regime: Regime = ov.regime orelse if (impl_mode == .decode_full_k) .decode_full_k else .prefill_pipeline;
        const m_pad = if (regime == .decode_full_k)
            (if (effective_decode_pad_m) alignUp(m, 32) else m)
        else
            alignUp(m, ov.bm);
        const n_pad = alignUp(n, ov.bn);
        if (regime == .prefill_pipeline) {
            std.debug.assert(@mod(ov.in_block_size, min_in_blk) == 0);
        }
        const k_pad = if (regime == .decode_full_k)
            alignUp(k, alignUp(ov.in_block_size, min_in_blk))
        else
            alignUp(k, ov.in_block_size);
        const in_blk_eff = if (regime == .decode_full_k) k_pad else ov.in_block_size;
        const sp = computeW8A16ScalePads(n_pad, k_pad, in_blk_eff, block_n, block_k, rhs_scale_bytes);
        const v_need = if (regime == .decode_full_k)
            estimateW8A16DecodeVmem(m_pad, n_pad, k_pad, ov.bn, block_n, block_k, ov.depth, ov.n_lane_mult, lhs_bytes, rhs_scale_bytes, lhs_scale_bytes, out_bytes, lhs_scale_mode, lhs_block_k)
        else
            estimateW8A16PipelineVmem(batch_size, m_pad, n_pad, k_pad, ov.bm, ov.bn, in_blk_eff, block_n, block_k, ov.n_lane_mult, lhs_bytes, rhs_scale_bytes, lhs_scale_bytes, out_bytes, lhs_scale_mode, lhs_block_k);
        return .{
            .regime = regime,
            .impl = ov.kernel_impl orelse if (impl_mode == .tpu_matmul) .tpu_matmul else .dual_mxu,
            .m_pad = m_pad,
            .n_pad = n_pad,
            .k_pad = k_pad,
            .bm = ov.bm,
            .bn = ov.bn,
            .in_block_size = in_blk_eff,
            .n_s_pad = sp.n_s_pad,
            .k_s_pad = sp.k_s_pad,
            .n_lane_mult = ov.n_lane_mult,
            .depth = ov.depth,
            .split_rhs_dma = ov.split_rhs_dma,
            .vmem_need_bytes = v_need,
            .vmem_limit_bytes = if (regime == .decode_full_k) decodeScopedLimit(v_need) else pipelineScopedLimit(v_need),
        };
    }

    // 1. Decode / small-M regime (`M <= 288`, `batch_size == 1`)
    const want_decode = (batch_size == 1 and m <= 288);
    if (want_decode) {
        const m_pad = if (effective_decode_pad_m) alignUp(m, 32) else m;
        const k_pad = alignUp(k, min_in_blk);
        const bn_order = pickW8A16DecodeBn(n);
        const default_decode_impl: KernelImpl = if (m > 128) .tpu_matmul else .dual_mxu;
        const chosen_decode_impl: KernelImpl = switch (impl_mode) {
            .tpu_matmul => .tpu_matmul,
            .dual_mxu => .dual_mxu,
            else => default_decode_impl,
        };
        const depths = [_]i64{ 3, 2 };
        for (depths) |depth| {
            for (bn_order) |bn| {
                const n_pad = alignUp(n, bn);
                const n_lane_mult: i64 = if (bn >= 512) 2 else 1;
                const sp = computeW8A16ScalePads(n_pad, k_pad, k_pad, block_n, block_k, rhs_scale_bytes);
                const v_need = estimateW8A16DecodeVmem(m_pad, n_pad, k_pad, bn, block_n, block_k, depth, n_lane_mult, lhs_bytes, rhs_scale_bytes, lhs_scale_bytes, out_bytes, lhs_scale_mode, lhs_block_k);
                if (@divCeil(v_need * 5, 4) <= DECODE_VMEM_LIMIT_BYTES) {
                    const split: i64 = if (bn >= 1024 and @divExact(n_pad, bn) >= 2) 2 else 1;
                    return .{
                        .regime = .decode_full_k,
                        .impl = chosen_decode_impl,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_pad,
                        .bm = alignUp(m_pad, min_bm),
                        .bn = bn,
                        .in_block_size = k_pad,
                        .n_s_pad = sp.n_s_pad,
                        .k_s_pad = sp.k_s_pad,
                        .n_lane_mult = n_lane_mult,
                        .depth = depth,
                        .split_rhs_dma = split,
                        .vmem_need_bytes = v_need,
                        .vmem_limit_bytes = decodeScopedLimit(v_need),
                    };
                }
            }
        }
        if (impl_mode == .decode_full_k) {
            const bn: i64 = 256;
            const n_pad = alignUp(n, bn);
            const sp = computeW8A16ScalePads(n_pad, k_pad, k_pad, block_n, block_k, rhs_scale_bytes);
            const v_need = estimateW8A16DecodeVmem(m_pad, n_pad, k_pad, bn, block_n, block_k, 2, 1, lhs_bytes, rhs_scale_bytes, lhs_scale_bytes, out_bytes, lhs_scale_mode, lhs_block_k);
            return .{
                .regime = .decode_full_k,
                .impl = chosen_decode_impl,
                .m_pad = m_pad,
                .n_pad = n_pad,
                .k_pad = k_pad,
                .bm = alignUp(m_pad, min_bm),
                .bn = bn,
                .in_block_size = k_pad,
                .n_s_pad = sp.n_s_pad,
                .k_s_pad = sp.k_s_pad,
                .n_lane_mult = 1,
                .depth = 2,
                .split_rhs_dma = 1,
                .vmem_need_bytes = v_need,
                .vmem_limit_bytes = @min(62 * MiB, alignUpMiB(@divCeil(v_need * 5, 4))),
            };
        }
    }

    // 2. Prefill / general `emitPipeline` regime (`M > 288` or `batch_size > 1`):
    //    Empirically verified on TPU7x: `bm=1024/512` + `bn=1024/512` + `n_in == 1` amortizes VPU dequant
    //    across MXU compute, hitting 883-945 TFLOP/s (101.7% of native XLA bf16 dot).
    const desired_impl: KernelImpl = if (impl_mode == .tpu_matmul) .tpu_matmul else .dual_mxu;
    const m_aligned = alignUp(m, min_bm);
    const bm_candidates = [_]i64{ 1024, 512, 256, 128, 64, 32, 16 };
    const bn_candidates = [_]i64{ 1024, 512, 256 };

    var bn_order: [3]i64 = undefined;
    var bn_count: usize = 0;
    for (bn_candidates) |bn| {
        if (@mod(n, bn) == 0) {
            bn_order[bn_count] = bn;
            bn_count += 1;
        }
    }
    for (bn_candidates) |bn| {
        const n_pad = alignUp(n, bn);
        if (@mod(n, bn) != 0 and (n_pad - n) * 100 <= n * 15) {
            bn_order[bn_count] = bn;
            bn_count += 1;
        }
    }
    for (bn_candidates) |bn| {
        const n_pad = alignUp(n, bn);
        if (@mod(n, bn) != 0 and (n_pad - n) * 100 > n * 15) {
            bn_order[bn_count] = bn;
            bn_count += 1;
        }
    }

    const k_aligned = alignUp(k, min_in_blk);

    // Pass A: single-K-step (`n_in == 1`, `in_block_size == k_aligned`) within 48 MiB VMEM.
    if (k_aligned <= 9216) {
        for (bm_candidates) |bm_cand| {
            if (bm_cand < min_bm) continue;
            if (bm_cand > m_aligned and bm_cand > min_bm and (alignUp(m, bm_cand) - m) * 2 > m) continue;
            const bm = @max(min_bm, @min(m_aligned, bm_cand));
            const m_pad = alignUp(m, bm);
            for (bn_order[0..bn_count]) |bn| {
                const n_pad = alignUp(n, bn);
                const n_lane_mult: i64 = if (bn >= 512) 2 else 1;
                const sp = computeW8A16ScalePads(n_pad, k_aligned, k_aligned, block_n, block_k, rhs_scale_bytes);
                const v_need = estimateW8A16PipelineVmem(batch_size, m_pad, n_pad, k_aligned, bm, bn, k_aligned, block_n, block_k, n_lane_mult, lhs_bytes, rhs_scale_bytes, lhs_scale_bytes, out_bytes, lhs_scale_mode, lhs_block_k);
                if (@divCeil(v_need * 5, 4) <= PREFILL_VMEM_LIMIT_BYTES) {
                    return .{
                        .regime = .prefill_pipeline,
                        .impl = desired_impl,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_aligned,
                        .bm = bm,
                        .bn = bn,
                        .in_block_size = k_aligned,
                        .n_s_pad = sp.n_s_pad,
                        .k_s_pad = sp.k_s_pad,
                        .n_lane_mult = n_lane_mult,
                        .depth = 3,
                        .split_rhs_dma = 1,
                        .vmem_need_bytes = v_need,
                        .vmem_limit_bytes = pipelineScopedLimit(v_need),
                    };
                }
            }
        }
    }

    // Pass B: Multi-K-step fallback (`n_in > 1`).
    var in_blk_candidates: [16]i64 = undefined;
    var in_blk_count: usize = 0;
    const div_candidates = [_]i64{ 1, 2, 3, 4, 5, 6, 7, 8, 12, 16 };
    for (div_candidates) |d| {
        if (@mod(k_aligned, d) == 0) {
            const cand = @divExact(k_aligned, d);
            if (cand >= min_in_blk and @mod(cand, min_in_blk) == 0 and cand <= 9216) {
                var seen = false;
                for (in_blk_candidates[0..in_blk_count]) |prev| {
                    if (prev == cand) {
                        seen = true;
                        break;
                    }
                }
                if (!seen and in_blk_count < in_blk_candidates.len) {
                    in_blk_candidates[in_blk_count] = cand;
                    in_blk_count += 1;
                }
            }
        }
    }
    const fixed_k = [_]i64{ 4096, 2048, 1024, 512, 256, min_in_blk };
    for (fixed_k) |cand| {
        if (cand >= min_in_blk and @mod(cand, min_in_blk) == 0 and cand <= 9216) {
            var seen = false;
            for (in_blk_candidates[0..in_blk_count]) |prev| {
                if (prev == cand) {
                    seen = true;
                    break;
                }
            }
            if (!seen and in_blk_count < in_blk_candidates.len) {
                in_blk_candidates[in_blk_count] = cand;
                in_blk_count += 1;
            }
        }
    }

    for (bm_candidates) |bm_cand| {
        if (bm_cand < min_bm) continue;
        if (bm_cand > m_aligned and bm_cand > min_bm) continue;
        const bm = @max(min_bm, @min(m_aligned, bm_cand));
        const m_pad = alignUp(m, bm);
        for (bn_order[0..bn_count]) |bn| {
            const n_pad = alignUp(n, bn);
            const n_lane_mult: i64 = if (bn >= 512) 2 else 1;
            for (in_blk_candidates[0..in_blk_count]) |in_blk| {
                const k_pad = alignUp(k, in_blk);
                if ((k_pad - k) * 4 > k and in_blk > min_in_blk) continue;
                const sp = computeW8A16ScalePads(n_pad, k_pad, in_blk, block_n, block_k, rhs_scale_bytes);
                const v_need = estimateW8A16PipelineVmem(batch_size, m_pad, n_pad, k_pad, bm, bn, in_blk, block_n, block_k, n_lane_mult, lhs_bytes, rhs_scale_bytes, lhs_scale_bytes, out_bytes, lhs_scale_mode, lhs_block_k);
                if (@divCeil(v_need * 5, 4) <= PREFILL_VMEM_LIMIT_BYTES) {
                    return .{
                        .regime = .prefill_pipeline,
                        .impl = desired_impl,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_pad,
                        .bm = bm,
                        .bn = bn,
                        .in_block_size = in_blk,
                        .n_s_pad = sp.n_s_pad,
                        .k_s_pad = sp.k_s_pad,
                        .n_lane_mult = n_lane_mult,
                        .depth = 3,
                        .split_rhs_dma = 1,
                        .vmem_need_bytes = v_need,
                        .vmem_limit_bytes = pipelineScopedLimit(v_need),
                    };
                }
            }
        }
    }

    // Minimal fallback (`bm = min(m_aligned, 32)`, `bn = 256`, `in_block_size = min_in_blk`)
    const fb_bm = @max(min_bm, @min(m_aligned, @as(i64, 32)));
    const fb_bn: i64 = 256;
    const fb_m = alignUp(m, fb_bm);
    const fb_n = alignUp(n, fb_bn);
    const fb_k = alignUp(k, min_in_blk);
    const fb_sp = computeW8A16ScalePads(fb_n, fb_k, min_in_blk, block_n, block_k, rhs_scale_bytes);
    const fb_v = estimateW8A16PipelineVmem(batch_size, fb_m, fb_n, fb_k, fb_bm, fb_bn, min_in_blk, block_n, block_k, 1, lhs_bytes, rhs_scale_bytes, lhs_scale_bytes, out_bytes, lhs_scale_mode, lhs_block_k);
    return .{
        .regime = .prefill_pipeline,
        .impl = desired_impl,
        .m_pad = fb_m,
        .n_pad = fb_n,
        .k_pad = fb_k,
        .bm = fb_bm,
        .bn = fb_bn,
        .in_block_size = min_in_blk,
        .n_s_pad = fb_sp.n_s_pad,
        .k_s_pad = fb_sp.k_s_pad,
        .n_lane_mult = 1,
        .depth = 3,
        .split_rhs_dma = 1,
        .vmem_need_bytes = fb_v,
        .vmem_limit_bytes = pipelineScopedLimit(fb_v),
    };
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(blockwise_fp8);
    std.testing.refAllDecls(decode_fp8);
    std.testing.refAllDecls(w8a16);
}

test "sublaneTile and paddedBytes match TPU7x layout" {
    try std.testing.expectEqual(@as(i64, 32), sublaneTile(1));
    try std.testing.expectEqual(@as(i64, 16), sublaneTile(2));
    try std.testing.expectEqual(@as(i64, 8), sublaneTile(4));

    try std.testing.expectEqual(@as(i64, 32 * 128 * 1), paddedBytes(&.{ 1, 128 }, 1));
    try std.testing.expectEqual(@as(i64, 16 * 256 * 2), paddedBytes(&.{ 6, 256 }, 2));
    try std.testing.expectEqual(@as(i64, 8 * 128 * 4), paddedBytes(&.{ 1, 1 }, 4));
    try std.testing.expectEqual(@as(i64, 32 * 256 * 4), paddedBytes(&.{ 4, 8, 256 }, 4));
}

test "selectPlan stays within VMEM budgets across DeepSeek-V4.1-Flash shapes" {
    const shapes = [_][2]i64{
        .{ 7168, 2048 },
        .{ 2048, 7168 },
        .{ 4096, 7168 },
        .{ 7168, 4096 },
        .{ 18432, 7168 },
        .{ 7168, 9216 },
        .{ 2112, 7168 },
        .{ 512, 7168 },
        .{ 8192, 8192 },
    };
    const ms = [_]i64{ 1, 6, 48, 288, 512, 4096 };
    const bks = [_]i64{ 256, 512 };

    for (bks) |bk| {
        for (shapes) |nk| {
            for (ms) |m| {
                const plan = selectPlan(1, m, nk[0], nk[1], bk, .bf16, .bf16, .online, .auto, null, true);
                if (m <= 288) {
                    try std.testing.expectEqual(Regime.decode_full_k, plan.regime);
                    try std.testing.expect(plan.vmem_limit_bytes <= DECODE_VMEM_LIMIT_BYTES);
                } else {
                    try std.testing.expectEqual(Regime.prefill_pipeline, plan.regime);
                    try std.testing.expect(plan.vmem_limit_bytes <= PREFILL_VMEM_LIMIT_BYTES);
                }
                try std.testing.expect(plan.m_pad >= m);
                try std.testing.expect(plan.n_pad >= nk[0]);
                try std.testing.expect(plan.k_pad >= nk[1]);
                try std.testing.expectEqual(@as(i64, 0), @mod(plan.k_pad, bk));
            }
        }
    }
}

test "MLIR emission and verification for prefill, prequant, dual_mxu, and decode_full_k" {
    const a = std.testing.allocator;
    const ctx = try zml.kernel.mosaic_tpu.newContext();
    defer ctx.deinit();

    // 1. Prefill online tpu_matmul (n_in > 1, acc_scratch)
    {
        const ir = try blockwise_fp8.OnlineKernel.emit(a, .{
            .m = 512,
            .n = 1024,
            .k = 2048,
            .bm = 256,
            .bn = 512,
            .in_block_size = 1024,
            .bk = 256,
            .n_lane_mult = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .out_dtype = .bf16,
            .lhs_scale_mode = .online,
            .impl = .tpu_matmul,
        });
        defer a.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.enqueue_dma") != null);
        const mod = try mlir.Module.parse(ctx, ir);
        defer mod.deinit();
        try std.testing.expect(mod.operation().verify());
    }

    // 2. Prefill online dual_mxu + save_x_q (n_in == 1, n_out > 1) + 4D batch
    {
        const ir = try blockwise_fp8.OnlineKernel.emit(a, .{
            .batch_size = 2,
            .m = 256,
            .n = 1024,
            .k = 512,
            .bm = 256,
            .bn = 512,
            .in_block_size = 512,
            .bk = 512,
            .n_lane_mult = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .out_dtype = .f32,
            .lhs_scale_mode = .online,
            .impl = .dual_mxu,
        });
        defer a.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_push_rhs") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_acc_lhs") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_pop") != null);
        const mod = try mlir.Module.parse(ctx, ir);
        defer mod.deinit();
        try std.testing.expect(mod.operation().verify());
    }

    // 3. Prefill pre-quantized across per_block, per_row, per_tensor
    inline for (.{ LhsScaleMode.per_block, LhsScaleMode.per_row, LhsScaleMode.per_tensor }) |mode| {
        const ir = try blockwise_fp8.PreQuantKernel.emit(a, .{
            .m = 256,
            .n = 512,
            .k = 512,
            .bm = 256,
            .bn = 512,
            .in_block_size = 512,
            .bk = 256,
            .n_lane_mult = 2,
            .lhs_dtype = .f8e4m3fn,
            .rhs_dtype = .f8e4m3fn,
            .out_dtype = .bf16,
            .lhs_scale_mode = mode,
            .impl = .tpu_matmul,
        });
        defer a.free(ir);
        const mod = try mlir.Module.parse(ctx, ir);
        defer mod.deinit();
        try std.testing.expect(mod.operation().verify());
    }

    // 4. Decode full-K online & prequant
    {
        const ir_on = try decode_fp8.OnlineKernel.emit(a, .{
            .m = 32,
            .n = 2048,
            .k = 512,
            .bn = 1024,
            .bk = 256,
            .n_lane_mult = 2,
            .depth = 3,
            .split_rhs_dma = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .out_dtype = .bf16,
            .lhs_scale_mode = .online,
            .impl = .tpu_matmul,
        });
        defer a.free(ir_on);
        const mod = try mlir.Module.parse(ctx, ir_on);
        defer mod.deinit();
        try std.testing.expect(mod.operation().verify());
    }

    {
        const ir_pq = try decode_fp8.PreQuantKernel.emit(a, .{
            .m = 64,
            .n = 512,
            .k = 512,
            .bn = 512,
            .bk = 256,
            .n_lane_mult = 2,
            .depth = 2,
            .split_rhs_dma = 1,
            .lhs_dtype = .f8e4m3fn,
            .rhs_dtype = .f8e4m3fn,
            .out_dtype = .f32,
            .lhs_scale_mode = .per_block,
            .impl = .tpu_matmul,
        });
        defer a.free(ir_pq);
        const mod = try mlir.Module.parse(ctx, ir_pq);
        defer mod.deinit();
        try std.testing.expect(mod.operation().verify());
    }
}

fn expectNoMultiVregRowGather(ir: []const u8) !void {
    var it = std.mem.splitScalar(u8, ir, '\n');
    while (it.next()) |line| {
        if (std.mem.indexOf(u8, line, "dynamic_gather") != null) {
            try std.testing.expect(std.mem.indexOf(u8, line, "vector<32x256xf32>,") == null);
            try std.testing.expect(std.mem.indexOf(u8, line, "vector<16x256xf32>,") == null);
            try std.testing.expect(std.mem.indexOf(u8, line, "vector<256x256xf32>,") == null);
        }
    }
}

fn verifyW8A16IrAndSerde(ctx: *mlir.Context, ir: [:0]const u8) !void {
    try std.testing.expect(std.mem.indexOf(u8, ir, "broadcast_in_sublanes") == null);
    const mod = try mlir.Module.parse(ctx, ir);
    defer mod.deinit();
    try std.testing.expect(mod.operation().verify());

    mosaic_tpu_dialect.registerMosaicSerdePass();
    const prev = ctx.allowUnregisteredDialects();
    ctx.setAllowUnregisteredDialects(true);
    defer ctx.setAllowUnregisteredDialects(prev);

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    try pm.asOpPassManager().addPipeline("mosaic-serde{serialize=true}");
    try pm.runOnOp(mod.operation());
}

test "selectW8A16Plan stays within VMEM budgets and uses large bm / n_in=1 on DeepSeek shapes" {
    const shapes = [_][2]i64{
        .{ 7168, 2048 },
        .{ 2048, 7168 },
        .{ 4096, 7168 },
        .{ 7168, 4096 },
        .{ 18432, 7168 },
        .{ 7168, 9216 },
        .{ 2112, 7168 },
        .{ 512, 7168 },
        .{ 8192, 8192 },
    };
    const ms = [_]i64{ 1, 6, 48, 288, 512, 4096 };
    const schemes = [_]struct { bn: i64, bk: i64, sdt: mtt.DType }{
        .{ .bn = 32, .bk = 32, .sdt = .i8 }, // fp8_block32
        .{ .bn = 1, .bk = 32, .sdt = .i8 }, // mxfp8
        .{ .bn = 128, .bk = 128, .sdt = .f32 }, // fp8_block128
    };

    for (schemes) |sc| {
        for (shapes) |nk| {
            for (ms) |m| {
                const plan = selectW8A16Plan(1, m, nk[0], nk[1], sc.bn, sc.bk, .bf16, sc.sdt, .f32, .bf16, .online, 0, .auto, null, false);
                if (m <= 288) {
                    try std.testing.expectEqual(Regime.decode_full_k, plan.regime);
                    try std.testing.expect(plan.vmem_limit_bytes <= DECODE_VMEM_LIMIT_BYTES);
                } else {
                    try std.testing.expectEqual(Regime.prefill_pipeline, plan.regime);
                    try std.testing.expect(plan.vmem_limit_bytes <= PREFILL_VMEM_LIMIT_BYTES);
                    try std.testing.expectEqual(plan.k_pad, plan.in_block_size);
                    try std.testing.expect(plan.bm >= 128);
                }
                try std.testing.expect(plan.m_pad >= m);
                try std.testing.expect(plan.n_pad >= nk[0]);
                try std.testing.expect(plan.k_pad >= nk[1]);
                try std.testing.expectEqual(@as(i64, 0), @mod(plan.k_pad, 256));
            }
        }
    }
}

test "w8a16 MLIR emission, verify, and mosaic-serde{serialize=true} across decode, prefill, prequant, and schemes" {
    const a = std.testing.allocator;
    const ctx = try zml.kernel.mosaic_tpu.newContext();
    defer ctx.deinit();

    // 1. Prefill fp8_block32 (.i8 E8M0 scales), dual_mxu, full-K (n_in == 1)
    {
        const ir = try w8a16.PrefillKernel.emit(a, .{
            .m = 512,
            .n = 512,
            .k = 512,
            .bm = 512,
            .bn = 512,
            .in_block_size = 512,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = 32,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .bf16,
            .impl = .dual_mxu,
        });
        defer a.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "arith.extui") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.dynamic_gather") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_push_rhs") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_acc_lhs") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_pop") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "4194304") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "2143289344") != null);
        // Compact unexpanded rhs_scale memref (<32x128xi8>, NOT <512x512>)
        try std.testing.expect(std.mem.indexOf(u8, ir, "memref<32x128xi8") != null);
        try verifyW8A16IrAndSerde(ctx, ir);
    }

    // 2. Prefill mxfp8 (block_n=1, block_k=32, .f8e8m0), batched 3D, n_in > 1 (acc_scratch), f32 out
    {
        const ir = try w8a16.PrefillKernel.emit(a, .{
            .batch_size = 2,
            .m = 256,
            .n = 512,
            .k = 1024,
            .bm = 256,
            .bn = 512,
            .in_block_size = 512,
            .block_n = 1,
            .block_k = 32,
            .n_s_pad = 512,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .lhs_dtype = .f32,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .f8e8m0,
            .out_dtype = .f32,
            .impl = .dual_mxu,
        });
        defer a.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.bitcast") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "arith.extui") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "memref<2x2x512x128xf8E8M0FNU") != null);
        try verifyW8A16IrAndSerde(ctx, ir);
    }

    // 3. Prefill fp8_block128 (.f32 scales), single-MXU n_lane_mult=1, tpu_matmul
    {
        const ir = try w8a16.PrefillKernel.emit(a, .{
            .m = 256,
            .n = 256,
            .k = 512,
            .bm = 256,
            .bn = 256,
            .in_block_size = 512,
            .block_n = 128,
            .block_k = 128,
            .n_s_pad = 8,
            .k_s_pad = 128,
            .n_lane_mult = 1,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .f32,
            .out_dtype = .bf16,
            .impl = .tpu_matmul,
        });
        defer a.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul") != null);
        try verifyW8A16IrAndSerde(ctx, ir);
    }

    // 4. Decode fp8_block32 (M=1, bf16 lhs, split_rhs_dma=2, dual_mxu) + mxfp8 (M=6, f32 lhs) + fp8_block128 (M=48, bf16 scale)
    {
        const ir_b32 = try w8a16.DecodeKernel.emit(a, .{
            .m = 1,
            .n = 2048,
            .k = 512,
            .bn = 1024,
            .in_block_size = 512,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = 64,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .depth = 3,
            .split_rhs_dma = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .bf16,
            .impl = .dual_mxu,
        });
        defer a.free(ir_b32);
        try std.testing.expect(std.mem.indexOf(u8, ir_b32, "tpu.matmul_push_rhs") != null);
        try verifyW8A16IrAndSerde(ctx, ir_b32);

        const ir_mx = try w8a16.DecodeKernel.emit(a, .{
            .m = 6,
            .n = 512,
            .k = 512,
            .bn = 512,
            .in_block_size = 512,
            .block_n = 1,
            .block_k = 32,
            .n_s_pad = 512,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .depth = 2,
            .split_rhs_dma = 1,
            .lhs_dtype = .f32,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .f32,
            .impl = .dual_mxu,
        });
        defer a.free(ir_mx);
        try verifyW8A16IrAndSerde(ctx, ir_mx);

        const ir_b128 = try w8a16.DecodeKernel.emit(a, .{
            .m = 48,
            .n = 256,
            .k = 256,
            .bn = 256,
            .in_block_size = 256,
            .block_n = 128,
            .block_k = 128,
            .n_s_pad = 16,
            .k_s_pad = 128,
            .n_lane_mult = 1,
            .depth = 2,
            .split_rhs_dma = 1,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .bf16,
            .out_dtype = .bf16,
            .impl = .dual_mxu,
        });
        defer a.free(ir_b128);
        try verifyW8A16IrAndSerde(ctx, ir_b128);
    }

    // 5. Pre-quantized FP8 LHS with bk < 256 (per_block lhs_block_k=32 & 128, per_row, per_tensor)
    {
        const ir_p_pq = try w8a16.PrefillPreQuantKernel.emit(a, .{
            .m = 256,
            .n = 512,
            .k = 512,
            .bm = 256,
            .bn = 512,
            .in_block_size = 512,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = 32,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .lhs_dtype = .f8e4m3fn,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .lhs_scale_dtype = .bf16,
            .out_dtype = .bf16,
            .lhs_scale_mode = .per_block,
            .lhs_block_k = 128,
            .impl = .dual_mxu,
        });
        defer a.free(ir_p_pq);
        try verifyW8A16IrAndSerde(ctx, ir_p_pq);

        const ir_d_pq = try w8a16.DecodePreQuantKernel.emit(a, .{
            .m = 32,
            .n = 512,
            .k = 256,
            .bn = 512,
            .in_block_size = 256,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = 32,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .depth = 2,
            .split_rhs_dma = 1,
            .lhs_dtype = .f8e4m3fn,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .lhs_scale_dtype = .i8,
            .out_dtype = .f32,
            .lhs_scale_mode = .per_block,
            .lhs_block_k = 32,
            .impl = .dual_mxu,
        });
        defer a.free(ir_d_pq);
        try verifyW8A16IrAndSerde(ctx, ir_d_pq);
    }

    // 6. Regression (Bug 1): block_n > 1 (`fp8_block32`) with K = 12288 (`n_in > 1`, full-K `k_s_pad = 384`)
    {
        const plan = selectW8A16Plan(1, 512, 7168, 12288, 32, 32, .bf16, .i8, .f32, .bf16, .online, 0, .auto, null, false);
        try std.testing.expectEqual(Regime.prefill_pipeline, plan.regime);
        try std.testing.expect(plan.in_block_size < plan.k_pad);
        try std.testing.expectEqual(@as(i64, 384), plan.k_s_pad);
        try std.testing.expect(plan.vmem_limit_bytes <= PREFILL_VMEM_LIMIT_BYTES);

        const ir_k12k = try w8a16.PrefillKernel.emit(a, .{
            .m = plan.m_pad,
            .n = plan.n_pad,
            .k = plan.k_pad,
            .bm = plan.bm,
            .bn = plan.bn,
            .in_block_size = plan.in_block_size,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = plan.n_s_pad,
            .k_s_pad = plan.k_s_pad,
            .n_lane_mult = plan.n_lane_mult,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .bf16,
            .impl = plan.impl,
        });
        defer a.free(ir_k12k);
        try std.testing.expect(std.mem.indexOf(u8, ir_k12k, "x384xi8") != null);
        try verifyW8A16IrAndSerde(ctx, ir_k12k);
    }

    // 7. Regression (Bug 2): pre-quantized lhs with lhs_block_k = 512 and K = 768 (`K % lhs_block_k != 0`)
    {
        const p_prefill = selectW8A16Plan(1, 512, 512, 768, 32, 32, .f8e4m3fn, .i8, .f32, .bf16, .per_block, 512, .auto, null, false);
        try std.testing.expectEqual(Regime.prefill_pipeline, p_prefill.regime);
        try std.testing.expectEqual(@as(i64, 1024), p_prefill.k_pad);
        try std.testing.expectEqual(@as(i64, 1024), p_prefill.in_block_size);

        const p_decode = selectW8A16Plan(1, 6, 512, 768, 32, 32, .f8e4m3fn, .i8, .f32, .bf16, .per_block, 512, .auto, null, false);
        try std.testing.expectEqual(Regime.decode_full_k, p_decode.regime);
        try std.testing.expectEqual(@as(i64, 1024), p_decode.k_pad);
        try std.testing.expectEqual(@as(i64, 32), p_decode.m_pad);

        const ir_512 = try w8a16.PrefillPreQuantKernel.emit(a, .{
            .m = p_prefill.m_pad,
            .n = p_prefill.n_pad,
            .k = p_prefill.k_pad,
            .bm = p_prefill.bm,
            .bn = p_prefill.bn,
            .in_block_size = p_prefill.in_block_size,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = p_prefill.n_s_pad,
            .k_s_pad = p_prefill.k_s_pad,
            .n_lane_mult = p_prefill.n_lane_mult,
            .lhs_dtype = .f8e4m3fn,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .lhs_scale_dtype = .f32,
            .out_dtype = .bf16,
            .lhs_scale_mode = .per_block,
            .lhs_block_k = 512,
            .impl = p_prefill.impl,
        });
        defer a.free(ir_512);
        try verifyW8A16IrAndSerde(ctx, ir_512);
    }

    // 8. Regression (Bug 3): 1B `(32, 128)` sublane alignment in decode (`DecodePreQuantKernel` m=1 & m=32, .i8/.f32, and unscaled .f8e4m3fn m_pad=32)
    {
        const p_unscaled_fp8 = selectW8A16Plan(1, 6, 512, 256, 32, 32, .f8e4m3fn, .i8, .f32, .bf16, .online, 0, .auto, null, false);
        try std.testing.expectEqual(Regime.decode_full_k, p_unscaled_fp8.regime);
        try std.testing.expectEqual(@as(i64, 32), p_unscaled_fp8.m_pad);

        inline for (.{ @as(i64, 1), @as(i64, 32) }) |m_val| {
            inline for (.{ mtt.DType.i8, mtt.DType.f32 }) |ls_dt| {
                const ir_d = try w8a16.DecodePreQuantKernel.emit(a, .{
                    .m = m_val,
                    .n = 512,
                    .k = 256,
                    .bn = 512,
                    .in_block_size = 256,
                    .block_n = 32,
                    .block_k = 32,
                    .n_s_pad = 32,
                    .k_s_pad = 128,
                    .n_lane_mult = 2,
                    .depth = 2,
                    .split_rhs_dma = 1,
                    .lhs_dtype = .f8e4m3fn,
                    .rhs_dtype = .f8e4m3fn,
                    .rhs_scale_dtype = .i8,
                    .lhs_scale_dtype = ls_dt,
                    .out_dtype = .bf16,
                    .lhs_scale_mode = .per_block,
                    .lhs_block_k = 32,
                    .impl = .dual_mxu,
                });
                defer a.free(ir_d);
                if (m_val == 32) {
                    try std.testing.expect(std.mem.indexOf(u8, ir_d, "vector<32x256xf8E4M3FN>") != null);
                    if (ls_dt == .i8) {
                        try std.testing.expect(std.mem.indexOf(u8, ir_d, "vector<32x128xi8>") != null);
                    } else {
                        try std.testing.expect(std.mem.indexOf(u8, ir_d, "vector<32x128xf32>") != null);
                    }
                    try std.testing.expect(std.mem.indexOf(u8, ir_d, "vector<16x256xf8E4M3FN>") == null);
                }
                try verifyW8A16IrAndSerde(ctx, ir_d);
            }
        }
    }

    // 9. Regression (Target 2): rhs_s_f32 > 4 MiB fallback (`N=132096, K=4352`, load_rows=32/16) must narrow to `<8x128xf32>` and avoid multi-VREG `dynamic_gather`
    {
        const p_dec_e8m0 = selectW8A16Plan(1, 6, 132096, 4352, 32, 32, .bf16, .f8e8m0, .f32, .bf16, .online, 0, .auto, null, false);
        try std.testing.expectEqual(Regime.decode_full_k, p_dec_e8m0.regime);
        try std.testing.expect(p_dec_e8m0.n_s_pad * p_dec_e8m0.k_s_pad * 4 > 4 * 1024 * 1024);

        const ir_dec_e8m0 = try w8a16.DecodeKernel.emit(a, .{
            .m = p_dec_e8m0.m_pad,
            .n = p_dec_e8m0.n_pad,
            .k = p_dec_e8m0.k_pad,
            .bn = p_dec_e8m0.bn,
            .in_block_size = p_dec_e8m0.in_block_size,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = p_dec_e8m0.n_s_pad,
            .k_s_pad = p_dec_e8m0.k_s_pad,
            .n_lane_mult = p_dec_e8m0.n_lane_mult,
            .depth = p_dec_e8m0.depth,
            .split_rhs_dma = p_dec_e8m0.split_rhs_dma,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .f8e8m0,
            .out_dtype = .bf16,
            .impl = p_dec_e8m0.impl,
            .vmem_limit_bytes = p_dec_e8m0.vmem_limit_bytes,
        });
        defer a.free(ir_dec_e8m0);
        try expectNoMultiVregRowGather(ir_dec_e8m0);
        try std.testing.expect(std.mem.indexOf(u8, ir_dec_e8m0, "vector<256x256xi32>") == null);
        try verifyW8A16IrAndSerde(ctx, ir_dec_e8m0);

        const p_pre_e8m0 = selectW8A16Plan(1, 320, 132096, 4352, 32, 32, .bf16, .f8e8m0, .f32, .bf16, .online, 0, .auto, null, false);
        try std.testing.expectEqual(Regime.prefill_pipeline, p_pre_e8m0.regime);
        try std.testing.expect(p_pre_e8m0.n_s_pad * p_pre_e8m0.k_s_pad * 4 > 4 * 1024 * 1024);

        const ir_pre_e8m0 = try w8a16.PrefillKernel.emit(a, .{
            .m = p_pre_e8m0.m_pad,
            .n = p_pre_e8m0.n_pad,
            .k = p_pre_e8m0.k_pad,
            .bm = p_pre_e8m0.bm,
            .bn = p_pre_e8m0.bn,
            .in_block_size = p_pre_e8m0.in_block_size,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = p_pre_e8m0.n_s_pad,
            .k_s_pad = p_pre_e8m0.k_s_pad,
            .n_lane_mult = p_pre_e8m0.n_lane_mult,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .f8e8m0,
            .out_dtype = .bf16,
            .impl = p_pre_e8m0.impl,
            .vmem_limit_bytes = p_pre_e8m0.vmem_limit_bytes,
        });
        defer a.free(ir_pre_e8m0);
        try expectNoMultiVregRowGather(ir_pre_e8m0);
        try std.testing.expect(std.mem.indexOf(u8, ir_pre_e8m0, "vector<256x256xi32>") == null);
        try verifyW8A16IrAndSerde(ctx, ir_pre_e8m0);

        const p_dec_bf16 = selectW8A16Plan(1, 6, 132096, 4352, 32, 32, .bf16, .bf16, .f32, .bf16, .online, 0, .auto, null, false);
        try std.testing.expectEqual(Regime.decode_full_k, p_dec_bf16.regime);
        try std.testing.expect(p_dec_bf16.n_s_pad * p_dec_bf16.k_s_pad * 4 > 4 * 1024 * 1024);

        const ir_dec_bf16 = try w8a16.DecodeKernel.emit(a, .{
            .m = p_dec_bf16.m_pad,
            .n = p_dec_bf16.n_pad,
            .k = p_dec_bf16.k_pad,
            .bn = p_dec_bf16.bn,
            .in_block_size = p_dec_bf16.in_block_size,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = p_dec_bf16.n_s_pad,
            .k_s_pad = p_dec_bf16.k_s_pad,
            .n_lane_mult = p_dec_bf16.n_lane_mult,
            .depth = p_dec_bf16.depth,
            .split_rhs_dma = p_dec_bf16.split_rhs_dma,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .bf16,
            .out_dtype = .bf16,
            .impl = p_dec_bf16.impl,
            .vmem_limit_bytes = p_dec_bf16.vmem_limit_bytes,
        });
        defer a.free(ir_dec_bf16);
        try expectNoMultiVregRowGather(ir_dec_bf16);
        try std.testing.expect(std.mem.indexOf(u8, ir_dec_bf16, "vector<256x256xi32>") == null);
        try verifyW8A16IrAndSerde(ctx, ir_dec_bf16);

        // Also cover block_n=128 with load_rows=32 (> 4 MiB fallback path) -> narrows to <8x128xf32> before dynamic_gather
        const ir_b128_fallback = try w8a16.PrefillKernel.emit(a, .{
            .m = 512,
            .n = 1024,
            .k = 512,
            .bm = 512,
            .bn = 1024,
            .in_block_size = 512,
            .block_n = 128,
            .block_k = 128,
            .n_s_pad = 4128,
            .k_s_pad = 256,
            .n_lane_mult = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .f8e8m0,
            .out_dtype = .bf16,
            .impl = .dual_mxu,
        });
        defer a.free(ir_b128_fallback);
        try expectNoMultiVregRowGather(ir_b128_fallback);
        try std.testing.expect(std.mem.indexOf(u8, ir_b128_fallback, "vector<8x256xf32>,") != null);
        try verifyW8A16IrAndSerde(ctx, ir_b128_fallback);
    }
}

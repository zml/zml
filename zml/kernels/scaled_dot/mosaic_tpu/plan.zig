const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");

pub const w8a16 = @import("w8a16.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const KernelImpl = w8a16.KernelImpl;

/// Whether the W8A16 Mosaic TPU kernel supports `capability`.
/// The kernel tiles `[256, 256]` MXU chunks, 128-lane scale gathers, and 8-sublane VREG strips.
pub fn supportsW8A16(capability: Capability) bool {
    return capability.mxuColumnSize() == 256 and
        capability.numLanes() == 128 and
        capability.numSublanes() == 8 and
        capability.supportsMatmul(.bf16, .bf16);
}

/// Whether `capability` supports explicit dual-MXU accumulator staging for `n_lane_mult` MXUs.
pub fn supportsDualMxu(capability: Capability, n_lane_mult: i64) bool {
    return capability.numAccumulators() != null and
        capability.mxuColumnSize() == 256 and
        capability.numMxus() >= n_lane_mult;
}

const MiB: i64 = 1024 * 1024;

/// VMEM ceiling: 3/4 of TensorCore VMEM (48 MiB on 64 MiB v7x), reserving 1/4 for compiler spills.
pub fn vmemLimitBytes(capability: Capability) i64 {
    return @divFloor(@as(i64, @intCast(capability.vmemCapacityBytes())) * 3, 4);
}

/// Scoped VMEM limit for a kernel needing `v_need` bytes: 25% headroom rounded up to whole MiB,
/// clamped to `[min(16 MiB, cap), cap]` so XLA keeps the rest of VMEM free across ops.
fn scopedVmemLimit(v_need: i64, cap: i64) i64 {
    const min_limit = @min(16 * MiB, cap);
    return std.mem.alignForward(i64, @min(cap, @max(min_limit, @divCeil(v_need * 5, 4))), MiB);
}

/// Target-specific row alignment for a tile of this dtype. With full 32-bit packing,
/// 8 VPU sublanes span 8 x 2 = 16 BF16 rows or 8 x 4 = 32 FP8 rows.
fn sublaneTile(capability: Capability, dt: mtt.DType) i64 {
    return @intCast(capability.sublaneTiling(zml.kernel.mosaic_tpu.toDataType(dt)));
}

fn vmemBytes(capability: Capability, rows: i64, cols: i64, dt: mtt.DType) i64 {
    return @intCast(zml.kernel.mosaic_tpu.vmemBufferBytes(
        capability,
        @intCast(rows),
        @intCast(cols),
        zml.kernel.mosaic_tpu.toDataType(dt),
    ));
}

pub fn dtypeBytes(dt: mtt.DType) i64 {
    return switch (dt) {
        .f8e4m3fn, .f8e5m2, .f8e8m0, .i8 => 1,
        .bf16, .f16, .i16 => 2,
        .f32, .i32 => 4,
        else => 4,
    };
}

pub const Plan = struct {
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
    vmem_limit_bytes: i64,
};

fn computeScalePads(
    capability: Capability,
    n_pad: i64,
    k_pad: i64,
    in_block_size: i64,
    block_n: i64,
    block_k: i64,
    rhs_scale_dt: mtt.DType,
) struct { n_s_pad: i64, k_s_pad: i64 } {
    const lanes: i64 = capability.numLanes();
    if (block_n > 1) {
        return .{
            .n_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(n_pad, block_n), sublaneTile(capability, rhs_scale_dt)),
            .k_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(k_pad, block_k), lanes),
        };
    }
    return .{
        .n_s_pad = n_pad,
        .k_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(in_block_size, block_k), lanes),
    };
}

/// Whether the W8A16 kernel decodes a compact `[n_s_pad, k_s_pad]` rhs scale to F32 in VMEM once.
pub fn canPredecodeRhsScale(capability: Capability, block_n: i64, n_s_pad: i64, k_s_pad: i64, rhs_scale_dt: mtt.DType) bool {
    const predecode_budget = @divFloor(@as(i64, @intCast(capability.vmemCapacityBytes())), 16);
    return block_n > 1 and dtypeBytes(rhs_scale_dt) < 4 and vmemBytes(capability, n_s_pad, k_s_pad, .f32) <= predecode_budget;
}

fn estimateVmem(
    capability: Capability,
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
    lhs_dt: mtt.DType,
    rhs_scale_dt: mtt.DType,
    lhs_scale_dt: mtt.DType,
    out_dt: mtt.DType,
    lhs_block_k: i64,
    unpadded_m: bool,
) i64 {
    const lanes: i64 = capability.numLanes();
    const mxu_cols: i64 = capability.mxuColumnSize();
    const n_in = @divExact(k_pad, in_block_size);
    const lhs_bufs: i64 = if (batch_size == 1 and m_pad == bm and n_in == 1) 1 else 2;
    const rhs_bufs: i64 = if (batch_size == 1 and n_pad == bn and n_in == 1) 1 else 3;
    const out_bufs: i64 = if (batch_size == 1 and m_pad == bm and n_pad == bn) 1 else 2;
    const sp = computeScalePads(capability, n_pad, k_pad, in_block_size, block_n, block_k, rhs_scale_dt);

    const v_lhs = lhs_bufs * vmemBytes(capability, bm, in_block_size, lhs_dt) +
        if (unpadded_m and batch_size == 1 and m_pad == bm and n_in == 1) vmemBytes(capability, bm, in_block_size, .bf16) else 0;
    const v_rhs = rhs_bufs * vmemBytes(capability, bn, in_block_size, .f8e4m3fn);
    const v_rscale_raw = if (block_n > 1)
        (if (batch_size > 1) @as(i64, 2) else @as(i64, 1)) * vmemBytes(capability, sp.n_s_pad, sp.k_s_pad, rhs_scale_dt)
    else
        2 * vmemBytes(capability, bn, sp.k_s_pad, rhs_scale_dt);
    const v_rscale_f32 = if (canPredecodeRhsScale(capability, block_n, sp.n_s_pad, sp.k_s_pad, rhs_scale_dt))
        vmemBytes(capability, sp.n_s_pad, sp.k_s_pad, .f32)
    else
        0;
    const v_lscale = if (lhs_block_k > 0)
        lhs_bufs * vmemBytes(capability, bm, std.mem.alignForwardAnyAlign(i64, @divExact(in_block_size, lhs_block_k), lanes), lhs_scale_dt)
    else
        0;
    const v_out = out_bufs * vmemBytes(capability, bm, bn, out_dt);
    const v_acc = if (n_in > 1) vmemBytes(capability, bm, bn, .f32) else 0;
    const v_vpu = vmemBytes(capability, bm, mxu_cols * n_lane_mult, .f32) +
        2 * vmemBytes(capability, mxu_cols, mxu_cols, .f32) +
        2 * vmemBytes(capability, mxu_cols, mxu_cols, .bf16) +
        // Per-row (`block_n == 1`, mxfp8) scale unpacking emits `[256, 128]` i32/f32 gathers
        // that spill additional stack VMEM in LLO proportional to the weight tile.
        if (block_n == 1) 8 * vmemBytes(capability, bn, sp.k_s_pad, .f32) else 0;

    return v_lhs + v_rhs + v_rscale_raw + v_rscale_f32 + v_lscale + v_out + v_acc + v_vpu;
}

/// Orders `bn` candidates: exact divisors of `n` first (avoids HBM weight copy), then <=25% pad
/// largest-first, then remaining smallest-first.
fn pickBnOrder(n: i64) [3]i64 {
    if (n <= 256) return .{ 256, 512, 1024 };
    var out: [3]i64 = undefined;
    var count: usize = 0;
    for ([_]i64{ 1024, 512, 256 }) |bn| {
        if (@mod(n, bn) == 0) {
            out[count] = bn;
            count += 1;
        }
    }
    for ([_]i64{ 1024, 512, 256 }) |bn| {
        const n_pad = std.mem.alignForwardAnyAlign(i64, n, bn);
        if (@mod(n, bn) != 0 and (n_pad - n) * 4 <= n) {
            out[count] = bn;
            count += 1;
        }
    }
    for ([_]i64{ 256, 512, 1024 }) |bn| {
        const n_pad = std.mem.alignForwardAnyAlign(i64, n, bn);
        if (@mod(n, bn) != 0 and (n_pad - n) * 4 > n) {
            out[count] = bn;
            count += 1;
        }
    }
    return out;
}

pub fn selectPlan(
    capability: Capability,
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
    lhs_block_k: i64,
) Plan {
    const mxu_cols: i64 = capability.mxuColumnSize();
    const vmem_limit = vmemLimitBytes(capability);
    // Include BF16 because FP8 activations are converted to BF16 before the MXU multiply.
    const min_bm: i64 = @max(
        sublaneTile(capability, lhs_dt),
        @max(
            sublaneTile(capability, out_dt),
            @max(sublaneTile(capability, .bf16), if (lhs_block_k > 0) sublaneTile(capability, lhs_scale_dt) else @as(i64, 1)),
        ),
    );
    // Each MXU accumulator slot covers one group of numSublanes() FP32 result rows.
    const max_dual_bm: i64 = if (capability.numAccumulators()) |acc| @as(i64, acc) * capability.numSublanes() else 0;

    // M = 8, batch_size = 1. Both cases use FP8 weights and produce BF16 output.
    // The BF16 activations have no LHS scale.
    //
    // Activation matrix    Pipeline loads        MXU computes         Kernel stores
    // 8 BF16 rows       -> 8 real rows        -> 8 real + 8 zero   -> 8 rows
    //                      bm = 8                bm_vec = 16
    //
    // 8 FP8 rows        -> 8 real + 24 zero   -> 8 real + 24 zero  -> 32 rows
    //                      bm = 32               bm_vec = 32
    //
    // For FP8, the caller pads before the load and slices the output back to 8 rows.
    // The kernel widens the FP8 activations to FP32, multiplies by the LHS scale if present, then rounds to BF16. The MXU consumes all 32 rows (8 real + 24 zero).
    const unpadded_m = (batch_size == 1 and m < min_bm and lhs_dt == .bf16 and lhs_block_k == 0);
    const m_aligned = if (unpadded_m) m else std.mem.alignForwardAnyAlign(i64, m, min_bm);
    const k_aligned = std.mem.alignForwardAnyAlign(i64, k, mxu_cols);
    const bn_order = pickBnOrder(n);

    // Build tile height candidates: prefer single M tile when `m_aligned <= 1024`, then powers of two down to `min_bm`.
    var bm_cands: [9]i64 = undefined;
    var bm_count: usize = 0;
    if (m_aligned <= 1024) {
        bm_cands[bm_count] = m_aligned;
        bm_count += 1;
    }
    if (!unpadded_m) {
        for ([_]i64{ 1024, 512, 256, 128, 64, 32, 16, 8 }) |cand| {
            if (cand >= min_bm and cand < m_aligned) {
                bm_cands[bm_count] = cand;
                bm_count += 1;
            }
        }
    }

    // With 256-column MXU steps, K = 17919 pads to 17920. The widest eligible block is 8960.
    //
    //               0                 8960              17920
    // aligned K     |------------------|------------------|
    // pipeline      |     block 0      |     block 1      |
    // MXU steps     |     35 x 256     |     35 x 256     |
    // output tile        partial 0     +     partial 1       (FP32)
    //
    // Try equal block widths widest first, including full K when within the bound.
    // For each width, try M/N tiles against the VMEM budget before reducing the width.
    const max_in_block_size = 15360;
    var in_blk: i64 = @min(k_aligned, max_in_block_size);
    while (in_blk >= mxu_cols) : (in_blk -= mxu_cols) {
        if (@mod(k_aligned, in_blk) != 0) continue;

        for (bm_cands[0..bm_count]) |bm| {
            const m_pad = std.mem.alignForwardAnyAlign(i64, m, bm);
            if (m_pad > m_aligned and (m_pad - m) * 4 > m) continue;
            const bm_vec = std.mem.alignForwardAnyAlign(i64, bm, min_bm);
            const m_est = if (unpadded_m) bm_vec else m_pad;
            for (bn_order) |bn| {
                const n_pad = std.mem.alignForwardAnyAlign(i64, n, bn);
                const n_lane_mult: i64 = @min(@as(i64, capability.numMxus()), if (bn >= 2 * mxu_cols) @as(i64, 2) else @as(i64, 1));
                const impl: KernelImpl = if (supportsDualMxu(capability, n_lane_mult) and bm_vec <= max_dual_bm) .dual_mxu else .tpu_matmul;
                const sp = computeScalePads(capability, n_pad, k_aligned, in_blk, block_n, block_k, rhs_scale_dt);
                const v_need = estimateVmem(capability, batch_size, m_est, n_pad, k_aligned, bm_vec, bn, in_blk, block_n, block_k, n_lane_mult, lhs_dt, rhs_scale_dt, lhs_scale_dt, out_dt, lhs_block_k, unpadded_m);
                if (@divCeil(v_need * 5, 4) <= vmem_limit) {
                    return .{
                        .impl = impl,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_aligned,
                        .bm = bm,
                        .bn = bn,
                        .in_block_size = in_blk,
                        .n_s_pad = sp.n_s_pad,
                        .k_s_pad = sp.k_s_pad,
                        .n_lane_mult = n_lane_mult,
                        .vmem_limit_bytes = scopedVmemLimit(v_need, vmem_limit),
                    };
                }
            }
        }
    }

    // Minimal tile fallback (`bm = smallest`, `bn = mxu_cols`, `in_block_size = mxu_cols`).
    const fb_bm = bm_cands[bm_count - 1];
    const fb_bm_vec = std.mem.alignForwardAnyAlign(i64, fb_bm, min_bm);
    const fb_m = std.mem.alignForwardAnyAlign(i64, m, fb_bm);
    const fb_n = std.mem.alignForwardAnyAlign(i64, n, mxu_cols);
    const fb_sp = computeScalePads(capability, fb_n, k_aligned, mxu_cols, block_n, block_k, rhs_scale_dt);
    return .{
        .impl = if (supportsDualMxu(capability, 1) and fb_bm_vec <= max_dual_bm) .dual_mxu else .tpu_matmul,
        .m_pad = fb_m,
        .n_pad = fb_n,
        .k_pad = k_aligned,
        .bm = fb_bm,
        .bn = mxu_cols,
        .in_block_size = mxu_cols,
        .n_s_pad = fb_sp.n_s_pad,
        .k_s_pad = fb_sp.k_s_pad,
        .n_lane_mult = 1,
        .vmem_limit_bytes = vmem_limit,
    };
}

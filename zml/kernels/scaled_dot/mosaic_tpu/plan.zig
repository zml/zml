const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");

pub const weight_dequant = @import("weight_dequant.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const KernelImpl = weight_dequant.KernelImpl;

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

pub fn computeScalePads(
    capability: Capability,
    n_pad: i64,
    k_pad: i64,
    in_block_size: i64,
    block_n: i64,
    block_k: i64,
    rhs_scale_dt: mtt.DType,
    rhs_k_major: bool,
) struct { n_s_pad: i64, k_s_pad: i64 } {
    const lanes: i64 = capability.numLanes();
    if (block_n > 1) {
        if (rhs_k_major) {
            return .{
                .k_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(k_pad, block_k), sublaneTile(capability, rhs_scale_dt)),
                .n_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(n_pad, block_n), lanes),
            };
        }
        return .{
            .n_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(n_pad, block_n), sublaneTile(capability, rhs_scale_dt)),
            .k_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(k_pad, block_k), lanes),
        };
    }
    if (rhs_k_major) {
        // K-major block_n == 1 (MXFP4 / NVFP4 / K-major MXFP8): `[k_s_pad, n_pad]` windowed by `(k_s_pad, bn)`.
        return .{
            .n_s_pad = n_pad,
            .k_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(in_block_size, block_k), sublaneTile(capability, rhs_scale_dt)),
        };
    }
    return .{
        .n_s_pad = n_pad,
        .k_s_pad = std.mem.alignForwardAnyAlign(i64, @divExact(in_block_size, block_k), lanes),
    };
}

/// Whether the W8A16 kernel decodes a compact scale tensor to F32 in VMEM once.
pub fn canPredecodeRhsScale(capability: Capability, block_n: i64, n_s_pad: i64, k_s_pad: i64, rhs_scale_dt: mtt.DType, rhs_k_major: bool) bool {
    const predecode_budget = @divFloor(@as(i64, @intCast(capability.vmemCapacityBytes())), 16);
    const bytes = if (rhs_k_major) vmemBytes(capability, k_s_pad, n_s_pad, .f32) else vmemBytes(capability, n_s_pad, k_s_pad, .f32);
    return block_n > 1 and dtypeBytes(rhs_scale_dt) < 4 and bytes <= predecode_budget;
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
    rhs_k_major: bool,
    packed_fp4: bool,
) i64 {
    const lanes: i64 = capability.numLanes();
    const mxu_cols: i64 = capability.mxuColumnSize();
    const n_in = @divExact(k_pad, in_block_size);
    const lhs_bufs: i64 = if (batch_size == 1 and m_pad == bm and n_in == 1) 1 else 2;
    const rhs_bufs: i64 = if (batch_size == 1 and n_pad == bn and n_in == 1) 1 else 3;
    const out_bufs: i64 = if (batch_size == 1 and m_pad == bm and n_pad == bn) 1 else 2;
    const sp = computeScalePads(capability, n_pad, k_pad, in_block_size, block_n, block_k, rhs_scale_dt, rhs_k_major);

    const v_lhs = lhs_bufs * vmemBytes(capability, bm, in_block_size, lhs_dt) +
        if (unpadded_m and batch_size == 1 and m_pad == bm and n_in == 1) vmemBytes(capability, bm, in_block_size, .bf16) else 0;
    const rhs_k_rows = if (packed_fp4) @divExact(in_block_size, 2) else in_block_size;
    const rhs_vmem_dt: mtt.DType = if (packed_fp4) .i8 else .f8e4m3fn;
    const v_rhs = rhs_bufs * (if (rhs_k_major) vmemBytes(capability, rhs_k_rows, bn, rhs_vmem_dt) else vmemBytes(capability, bn, rhs_k_rows, rhs_vmem_dt));
    const v_rscale_raw = if (block_n > 1)
        (if (batch_size > 1) @as(i64, 2) else @as(i64, 1)) * (if (rhs_k_major) vmemBytes(capability, sp.k_s_pad, sp.n_s_pad, rhs_scale_dt) else vmemBytes(capability, sp.n_s_pad, sp.k_s_pad, rhs_scale_dt))
    else if (rhs_k_major)
        2 * vmemBytes(capability, sp.k_s_pad, bn, rhs_scale_dt)
    else
        2 * vmemBytes(capability, bn, sp.k_s_pad, rhs_scale_dt);
    const v_rscale_f32 = if (canPredecodeRhsScale(capability, block_n, sp.n_s_pad, sp.k_s_pad, rhs_scale_dt, rhs_k_major))
        (if (rhs_k_major) vmemBytes(capability, sp.k_s_pad, sp.n_s_pad, .f32) else vmemBytes(capability, sp.n_s_pad, sp.k_s_pad, .f32))
    else if (rhs_k_major and block_n == 1 and block_k == 32)
        vmemBytes(capability, 32, mxu_cols * n_lane_mult, .f32)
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
        // N-major per-row (`block_n == 1`, mxfp8) scale unpacking emits `[256, 128]` i32/f32 gathers
        // that spill additional stack VMEM in LLO proportional to the weight tile.
        if (block_n == 1 and !rhs_k_major) 8 * vmemBytes(capability, bn, sp.k_s_pad, .f32) else 0;

    return v_lhs + v_rhs + v_rscale_raw + v_rscale_f32 + v_lscale + v_out + v_acc + v_vpu;
}

/// Orders `bn` candidates: exact divisors of `n` first (avoids HBM weight copy), then <=25% pad
/// largest-first, then remaining smallest-first. For K-major weights, also includes larger tiles
/// (`4096, 2048`) when K is small (e.g. `wq_b`) and exact odd-256 multiples (e.g. `1792`) so both
/// MXUs stay active without padding HBM weights.
fn pickBnOrder(n: i64, k_aligned: i64, m_aligned: i64, rhs_k_major: bool) struct { items: [6]i64, len: usize } {
    var out: [6]i64 = undefined;
    var count: usize = 0;
    if (n <= 256) {
        out[0] = 256;
        out[1] = 512;
        out[2] = 1024;
        return .{ .items = out, .len = 3 };
    }
    if (rhs_k_major and k_aligned <= 2048 and m_aligned <= 64) {
        for ([_]i64{ 4096, 2048 }) |bn| {
            if (@mod(n, bn) == 0) {
                out[count] = bn;
                count += 1;
            }
        }
    }
    for ([_]i64{ 1024, 512 }) |bn| {
        if (@mod(n, bn) == 0) {
            out[count] = bn;
            count += 1;
        }
    }
    if (rhs_k_major and @mod(n, 256) == 0 and @mod(n, 512) == 256 and n >= 768 and n <= 2048) {
        out[count] = n;
        count += 1;
    }
    if (@mod(n, 256) == 0) {
        out[count] = 256;
        count += 1;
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
    return .{ .items = out, .len = count };
}

pub fn linearKSlab(k: i64, n: i64) i64 {
    // Target <= 3 MiB linear contiguous HBM slabs, dividing K in multiples of 256.
    // Prefer 1024/2048 so slabs align with 8-row (1024-K) scale groups for 4x scale reuse.
    const target_max: i64 = 3 * MiB;
    var best: i64 = 256;
    for ([_]i64{ 256, 512, 1024, 2048 }) |cand| {
        if (cand <= k and @mod(k, cand) == 0 and cand * n <= target_max) {
            best = cand;
        }
    }
    return best;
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
    rhs_k_major: bool,
    packed_fp4: bool,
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
    const unpadded_m = (m < min_bm and lhs_dt == .bf16 and lhs_block_k == 0);
    const m_aligned = if (unpadded_m) m else std.mem.alignForwardAnyAlign(i64, m, min_bm);
    const k_aligned = std.mem.alignForwardAnyAlign(i64, k, mxu_cols);
    const bn_order = pickBnOrder(n, k_aligned, m_aligned, rhs_k_major);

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

    // Fast path for decode K-major `fp8_block128` (`.f32` scales) and `fp8_block32` (`.i8`/`.f8e8m0`/`.f32` scales)
    // with BF16 activations: keep whole `N` (`bn = n`) so inner-K streaming (`runLinearKStream`) issues 100% linear
    // contiguous `[k_slab, N]` HBM DMAs into a 3-stage VMEM ring while keeping all MXU accumulators live across K
    // (zero 2D striding, zero `saveAcc`, ~0.25 us prologue).
    const is_b128_lk = (block_k == 128 and block_n == 128 and rhs_scale_dt == .f32);
    const is_b32_lk = (block_k == 32 and block_n == 32 and (rhs_scale_dt == .i8 or rhs_scale_dt == .f8e8m0 or rhs_scale_dt == .f32));
    if (rhs_k_major and batch_size == 1 and (is_b128_lk or is_b32_lk) and
        lhs_dt == .bf16 and lhs_block_k == 0 and !packed_fp4 and
        m_aligned <= 64 and n >= 512 and @mod(n, 256) == 0 and supportsDualMxu(capability, 2))
    {
        const m_est = if (unpadded_m) min_bm else m_aligned;
        const total_steps = @divCeil(n, 512);
        const acc_slots_per_step = @divExact(m_est, capability.numSublanes());
        const max_acc_slots: i64 = @intCast(capability.numAccumulators().?);
        const sp = computeScalePads(capability, n, k_aligned, k_aligned, block_n, block_k, rhs_scale_dt, true);
        const max_n_s_pad = if (is_b32_lk) capability.numLanes() * 2 else capability.numLanes();
        if (sp.n_s_pad <= max_n_s_pad and total_steps <= 16 and total_steps * acc_slots_per_step <= max_acc_slots) {
            const k_slab = linearKSlab(k_aligned, n);
            const num_stages = @min(@as(i64, 3), @divExact(k_aligned, k_slab));
            const scale_f32_bytes: i64 = if (rhs_scale_dt != .f32) vmemBytes(capability, sp.k_s_pad, sp.n_s_pad, .f32) else 0;
            const v_need = vmemBytes(capability, m_est, k_aligned, .bf16) * (if (unpadded_m) @as(i64, 2) else @as(i64, 1)) +
                num_stages * vmemBytes(capability, k_slab, n, .f8e4m3fn) +
                vmemBytes(capability, sp.k_s_pad, sp.n_s_pad, rhs_scale_dt) + scale_f32_bytes +
                vmemBytes(capability, m_est, n, out_dt) +
                2 * vmemBytes(capability, 256, 256, .bf16);
            if (@divCeil(v_need * 5, 4) <= vmem_limit) {
                return .{
                    .impl = .dual_mxu,
                    .m_pad = m_aligned,
                    .n_pad = n,
                    .k_pad = k_aligned,
                    .bm = m_aligned,
                    .bn = n,
                    .in_block_size = k_aligned,
                    .n_s_pad = sp.n_s_pad,
                    .k_s_pad = sp.k_s_pad,
                    .n_lane_mult = 2,
                    .vmem_limit_bytes = if (v_need <= 4 * MiB)
                        std.mem.alignForward(i64, @min(vmem_limit, @max(@min(8 * MiB, vmem_limit), @divCeil(v_need * 5, 4) + 2 * MiB)), MiB)
                    else
                        scopedVmemLimit(v_need, vmem_limit),
                };
            }
        }
    }

    // Try full aligned K first. If no M/N tile fits the VMEM budget, try smaller
    // MXU-aligned divisors, widest first, so all pipeline blocks have equal width.
    //
    // With 256-column MXU steps, K = 17919 pads to 17920.
    //
    //                  0                8960              17920
    // full K first     |------------- 70 x 256 --------------|
    // next divisor     |---- 35 x 256 ----|---- 35 x 256 ----|
    // split output          partial 0     +     partial 1       (FP32)
    var in_blk = k_aligned;
    while (in_blk >= mxu_cols) : (in_blk -= mxu_cols) {
        if (@mod(k_aligned, in_blk) != 0) continue;

        for (bm_cands[0..bm_count]) |bm| {
            const m_pad = std.mem.alignForwardAnyAlign(i64, m, bm);
            if (m_pad > m_aligned and (m_pad - m) * 4 > m) continue;
            const bm_vec = std.mem.alignForwardAnyAlign(i64, bm, min_bm);
            const m_est = if (unpadded_m) bm_vec else m_pad;
            for (bn_order.items[0..bn_order.len]) |bn| {
                const n_pad = std.mem.alignForwardAnyAlign(i64, n, bn);
                // Avoid single-buffered full-matrix DMA stalls on whole-N tiles (e.g. `wq_a` N=1792, K=5120):
                // split along K so weight DMAs overlap with MXU compute across tiles (batched ops already pipeline across batch).
                if (rhs_k_major and batch_size == 1 and n_pad == bn and in_blk == k_aligned and n_pad * k_aligned >= 4 * MiB and k_aligned >= 2048) continue;
                // Don't settle for single-MXU `bn = 256` or padded `bn` on an exact odd-256 multiple (`N = 768, 1280, 1792`)
                // when K can be split so the unpadded whole-N dual-MXU+tail tile runs on both MXUs with zero HBM weight pad.
                if (rhs_k_major and (bn == 256 or n_pad != n) and @mod(n, 256) == 0 and @mod(n, 512) == 256 and n >= 768 and n <= 2048 and in_blk > 1024) continue;
                const n_lane_mult: i64 = @min(@as(i64, capability.numMxus()), if (bn >= 2 * mxu_cols) @as(i64, 2) else @as(i64, 1));
                const impl: KernelImpl = if (supportsDualMxu(capability, n_lane_mult) and bm_vec <= max_dual_bm) .dual_mxu else .tpu_matmul;
                const sp = computeScalePads(capability, n_pad, k_aligned, in_blk, block_n, block_k, rhs_scale_dt, rhs_k_major);
                const v_need = estimateVmem(capability, batch_size, m_est, n_pad, k_aligned, bm_vec, bn, in_blk, block_n, block_k, n_lane_mult, lhs_dt, rhs_scale_dt, lhs_scale_dt, out_dt, lhs_block_k, unpadded_m, rhs_k_major, packed_fp4);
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
    const fb_sp = computeScalePads(capability, fb_n, k_aligned, mxu_cols, block_n, block_k, rhs_scale_dt, rhs_k_major);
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

fn estimatePostScaledVmem(
    capability: Capability,
    batch_size: i64,
    m_pad: i64,
    n_pad: i64,
    k_pad: i64,
    bm: i64,
    bn: i64,
    in_block_size: i64,
    n_lane_mult: i64,
    lhs_dt: mtt.DType,
    rhs_dt: mtt.DType,
    mxu_dt: mtt.DType,
    out_dt: mtt.DType,
    unpadded_m: bool,
    rhs_k_major: bool,
    is_per_channel: bool,
    has_lhs_row_scale: bool,
) i64 {
    const mxu_cols: i64 = capability.mxuColumnSize();
    const n_in = @divExact(k_pad, in_block_size);
    const lhs_bufs: i64 = if (batch_size == 1 and m_pad == bm and n_in == 1) 1 else 2;
    const rhs_bufs: i64 = if (batch_size == 1 and n_pad == bn and n_in == 1) 1 else 3;
    const out_bufs: i64 = if (batch_size == 1 and m_pad == bm and n_pad == bn) 1 else 2;

    const v_lhs = lhs_bufs * vmemBytes(capability, bm, in_block_size, lhs_dt) +
        if (unpadded_m and batch_size == 1 and m_pad == bm and n_in == 1) vmemBytes(capability, bm, in_block_size, .bf16) else 0;
    const v_rhs = rhs_bufs * (if (rhs_k_major) vmemBytes(capability, in_block_size, bn, rhs_dt) else vmemBytes(capability, bn, in_block_size, rhs_dt));
    const v_ch: i64 = if (!is_per_channel)
        0
    else if (bn >= 1024 and @mod(@divExact(bn, 128), 8) == 0)
        2 * vmemBytes(capability, @divExact(bn, 128), 128, .f32)
    else
        (if (batch_size > 1) @as(i64, 2) else @as(i64, 1)) * vmemBytes(capability, std.mem.alignForward(i64, @divExact(n_pad, 128), 8), 128, .f32);
    const v_lr: i64 = if (has_lhs_row_scale)
        (if (batch_size > 1 or m_pad > bm) @as(i64, 2) else @as(i64, 1)) * vmemBytes(capability, bm, 128, .f32)
    else
        0;
    const v_out = out_bufs * vmemBytes(capability, bm, bn, out_dt);
    const v_acc = if (n_in > 1) vmemBytes(capability, bm, bn, .f32) else 0;
    const v_vpu = vmemBytes(capability, bm, mxu_cols * n_lane_mult, .f32) +
        2 * vmemBytes(capability, mxu_cols, mxu_cols, mxu_dt);

    return v_lhs + v_rhs + v_ch + v_lr + v_out + v_acc + v_vpu;
}

pub fn selectPostScaledPlan(
    capability: Capability,
    batch_size: i64,
    m: i64,
    n: i64,
    k: i64,
    lhs_dt: mtt.DType,
    rhs_dt: mtt.DType,
    out_dt: mtt.DType,
    rhs_k_major: bool,
    native_fp8: bool,
    is_per_channel: bool,
    has_lhs_row_scale: bool,
) Plan {
    const mxu_cols: i64 = capability.mxuColumnSize();
    const vmem_limit = vmemLimitBytes(capability);
    const mxu_dt: mtt.DType = if (native_fp8) rhs_dt else .bf16;
    const min_bm: i64 = @max(
        sublaneTile(capability, lhs_dt),
        @max(sublaneTile(capability, mxu_dt), sublaneTile(capability, out_dt)),
    );
    const max_dual_bm: i64 = if (capability.numAccumulators()) |acc| @as(i64, acc) * capability.numSublanes() else 0;
    const unpadded_m = (m < min_bm and lhs_dt == .bf16 and !native_fp8 and !has_lhs_row_scale);
    const m_aligned = if (unpadded_m) m else std.mem.alignForwardAnyAlign(i64, m, min_bm);
    const k_aligned = std.mem.alignForwardAnyAlign(i64, k, mxu_cols);
    const bn_order = pickBnOrder(n, k_aligned, m_aligned, rhs_k_major);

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

    var in_blk = k_aligned;
    while (in_blk >= mxu_cols) : (in_blk -= mxu_cols) {
        if (@mod(k_aligned, in_blk) != 0) continue;

        for (bm_cands[0..bm_count]) |bm| {
            const m_pad = std.mem.alignForwardAnyAlign(i64, m, bm);
            if (m_pad > m_aligned and (m_pad - m) * 4 > m) continue;
            const bm_vec = std.mem.alignForwardAnyAlign(i64, bm, min_bm);
            const m_est = if (unpadded_m) bm_vec else m_pad;
            for (bn_order.items[0..bn_order.len]) |bn| {
                const n_pad = std.mem.alignForwardAnyAlign(i64, n, bn);
                if (rhs_k_major and batch_size == 1 and n_pad == bn and in_blk == k_aligned and n_pad * k_aligned >= 4 * MiB and k_aligned >= 2048) continue;
                if (rhs_k_major and (bn == 256 or n_pad != n) and @mod(n, 256) == 0 and @mod(n, 512) == 256 and n >= 768 and n <= 2048 and in_blk > 1024) continue;
                const n_lane_mult: i64 = @min(@as(i64, capability.numMxus()), if (bn >= 2 * mxu_cols) @as(i64, 2) else @as(i64, 1));
                const impl: KernelImpl = if (supportsDualMxu(capability, n_lane_mult) and bm_vec <= max_dual_bm) .dual_mxu else .tpu_matmul;
                const v_need = estimatePostScaledVmem(capability, batch_size, m_est, n_pad, k_aligned, bm_vec, bn, in_blk, n_lane_mult, lhs_dt, rhs_dt, mxu_dt, out_dt, unpadded_m, rhs_k_major, is_per_channel, has_lhs_row_scale);
                if (@divCeil(v_need * 5, 4) <= vmem_limit) {
                    return .{
                        .impl = impl,
                        .m_pad = m_pad,
                        .n_pad = n_pad,
                        .k_pad = k_aligned,
                        .bm = bm,
                        .bn = bn,
                        .in_block_size = in_blk,
                        .n_s_pad = 0,
                        .k_s_pad = 0,
                        .n_lane_mult = n_lane_mult,
                        .vmem_limit_bytes = scopedVmemLimit(v_need, vmem_limit),
                    };
                }
            }
        }
    }

    const fb_bm = bm_cands[bm_count - 1];
    const fb_bm_vec = std.mem.alignForwardAnyAlign(i64, fb_bm, min_bm);
    return .{
        .impl = if (supportsDualMxu(capability, 1) and fb_bm_vec <= max_dual_bm) .dual_mxu else .tpu_matmul,
        .m_pad = std.mem.alignForwardAnyAlign(i64, m, fb_bm),
        .n_pad = std.mem.alignForwardAnyAlign(i64, n, mxu_cols),
        .k_pad = k_aligned,
        .bm = fb_bm,
        .bn = mxu_cols,
        .in_block_size = mxu_cols,
        .n_s_pad = 0,
        .k_s_pad = 0,
        .n_lane_mult = 1,
        .vmem_limit_bytes = vmem_limit,
    };
}

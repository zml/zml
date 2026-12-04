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
        2 * vmemBytes(capability, mxu_cols, mxu_cols, .bf16);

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
    const min_bm: i64 = @max(
        sublaneTile(capability, lhs_dt),
        @max(
            sublaneTile(capability, out_dt),
            @max(sublaneTile(capability, .bf16), if (lhs_block_k > 0) sublaneTile(capability, lhs_scale_dt) else @as(i64, 1)),
        ),
    );
    const max_dual_bm: i64 = if (capability.numAccumulators()) |acc| @as(i64, acc) * capability.numSublanes() else 0;
    const unpadded_m = (batch_size == 1 and m < min_bm and lhs_dt == .bf16 and lhs_block_k == 0);
    const m_aligned = if (unpadded_m) m else std.mem.alignForwardAnyAlign(i64, m, min_bm);
    const k_aligned = std.mem.alignForwardAnyAlign(i64, k, mxu_cols);
    const bn_order = pickBnOrder(n);

    // Prefer single K step (`in_blk == k_aligned`), then exact power-of-two divisors of `k_aligned`.
    var in_blks: [6]i64 = undefined;
    var in_blk_count: usize = 0;
    if (k_aligned <= 9216) {
        in_blks[in_blk_count] = k_aligned;
        in_blk_count += 1;
    }
    for ([_]i64{ 4096, 2048, 1024, 512, 256 }) |cand| {
        if (cand < k_aligned and @mod(k_aligned, cand) == 0) {
            in_blks[in_blk_count] = cand;
            in_blk_count += 1;
        }
    }

    // Prefer single M tile when `m_aligned <= 1024`, then powers of two down to `min_bm`.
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

    for (in_blks[0..in_blk_count]) |in_blk| {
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

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(w8a16);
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

fn verifyW8A16IrAndSerde(ir: [:0]const u8) !void {
    try std.testing.expect(std.mem.indexOf(u8, ir, "broadcast_in_sublanes") == null);
    try mtt.expectSerializable(ir);
}

test "selectPlan stays within VMEM budgets and uses large bm / n_in=1 on DeepSeek shapes" {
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

    for ([_]Capability{ .v6e, .v7x, .v8i }) |cap| {
        for (schemes) |sc| {
            for (shapes) |nk| {
                for (ms) |m| {
                    const p = selectPlan(cap, 1, m, nk[0], nk[1], sc.bn, sc.bk, .bf16, sc.sdt, .f32, .bf16, 0);
                    try std.testing.expect(p.vmem_limit_bytes >= @min(16 * MiB, vmemLimitBytes(cap)) and p.vmem_limit_bytes <= vmemLimitBytes(cap));
                    try std.testing.expectEqual(p.k_pad, p.in_block_size);
                    if (m < 16) try std.testing.expectEqual(m, p.m_pad);
                    if (m > 288) try std.testing.expect(p.bm >= 128);
                    if (cap == .v6e) try std.testing.expectEqual(KernelImpl.tpu_matmul, p.impl);
                    try std.testing.expect(p.m_pad >= m);
                    try std.testing.expect(p.n_pad >= nk[0]);
                    try std.testing.expect(p.k_pad >= nk[1]);
                    try std.testing.expectEqual(@as(i64, 0), @mod(p.k_pad, cap.mxuColumnSize()));
                }
            }
        }
    }
    try std.testing.expect(!supportsW8A16(.v5p));
    try std.testing.expect(!supportsW8A16(.v8t));
    try std.testing.expect(supportsW8A16(.v6e));
    try std.testing.expect(supportsW8A16(.v7x));
    try std.testing.expect(supportsW8A16(.v8i));
}

test "w8a16 MLIR emission, verify, and mosaic-serde{serialize=true} across shapes, prequant, and schemes" {
    const a = std.testing.allocator;

    // 1. fp8_block32 (.i8 E8M0 scales), dual_mxu, full-K (n_in == 1)
    {
        const ir = try w8a16.Kernel.emit(a, .{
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
        try std.testing.expect(std.mem.indexOf(u8, ir, "memref<32x128xi8") != null);
        try verifyW8A16IrAndSerde(ir);
    }

    // 2. mxfp8 (block_n=1, block_k=32, .f8e8m0), batched 3D, n_in > 1 (acc_scratch), f32 out
    {
        const ir = try w8a16.Kernel.emit(a, .{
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
        try verifyW8A16IrAndSerde(ir);
    }

    // 3. fp8_block128 (.f32 scales), single-MXU n_lane_mult=1, tpu_matmul
    {
        const ir = try w8a16.Kernel.emit(a, .{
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
        try verifyW8A16IrAndSerde(ir);
    }

    // 4. Unpadded small-M (`M=1` bf16, `M=6` mxfp8 f32 out, `M=6` K=12288 with `n_in > 1`)
    {
        const ir_m1 = try w8a16.Kernel.emit(a, .{
            .m = 1,
            .n = 2048,
            .k = 512,
            .bm = 1,
            .bn = 1024,
            .in_block_size = 512,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = 64,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .bf16,
            .impl = .dual_mxu,
        });
        defer a.free(ir_m1);
        try std.testing.expect(std.mem.indexOf(u8, ir_m1, "tpu.matmul_push_rhs") != null);
        try verifyW8A16IrAndSerde(ir_m1);

        const ir_m6_mx = try w8a16.Kernel.emit(a, .{
            .m = 6,
            .n = 512,
            .k = 512,
            .bm = 6,
            .bn = 512,
            .in_block_size = 512,
            .block_n = 1,
            .block_k = 32,
            .n_s_pad = 512,
            .k_s_pad = 128,
            .n_lane_mult = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .f32,
            .impl = .dual_mxu,
        });
        defer a.free(ir_m6_mx);
        try verifyW8A16IrAndSerde(ir_m6_mx);

        const ir_m6_k12k = try w8a16.Kernel.emit(a, .{
            .m = 6,
            .n = 512,
            .k = 12288,
            .bm = 6,
            .bn = 512,
            .in_block_size = 4096,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = 32,
            .k_s_pad = 384,
            .n_lane_mult = 2,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .bf16,
            .impl = .dual_mxu,
        });
        defer a.free(ir_m6_k12k);
        try verifyW8A16IrAndSerde(ir_m6_k12k);
    }

    // 5. Pre-quantized FP8 LHS (`lhs_block_k = 128` with `n_in == 1`, and `lhs_block_k = 32` with `n_in > 1`)
    {
        const ir_pq_128 = try w8a16.PreQuantKernel.emit(a, .{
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
            .lhs_block_k = 128,
            .impl = .dual_mxu,
        });
        defer a.free(ir_pq_128);
        try std.testing.expect(std.mem.indexOf(u8, ir_pq_128, "memref<256x128xbf16") != null);
        try verifyW8A16IrAndSerde(ir_pq_128);

        const ir_pq_32 = try w8a16.PreQuantKernel.emit(a, .{
            .m = 32,
            .n = 512,
            .k = 1024,
            .bm = 32,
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
            .lhs_scale_dtype = .i8,
            .out_dtype = .f32,
            .lhs_block_k = 32,
            .impl = .dual_mxu,
        });
        defer a.free(ir_pq_32);
        try std.testing.expect(std.mem.indexOf(u8, ir_pq_32, "memref<2x32x128xi8") != null);
        try verifyW8A16IrAndSerde(ir_pq_32);
    }

    // 6. block_n > 1 (`fp8_block32`) with K = 12288 (`n_in > 1`, full-K `k_s_pad = 384`)
    {
        const p = selectPlan(.v7x, 1, 512, 7168, 12288, 32, 32, .bf16, .i8, .f32, .bf16, 0);
        try std.testing.expect(p.in_block_size < p.k_pad);
        try std.testing.expectEqual(@as(i64, 384), p.k_s_pad);
        try std.testing.expect(p.vmem_limit_bytes >= 16 * MiB and p.vmem_limit_bytes <= vmemLimitBytes(.v7x));
        // Small decode shapes stay scoped to 16 MiB so XLA retains VMEM headroom across layers.
        const p_dec = selectPlan(.v7x, 1, 64, 4096, 1280, 32, 32, .bf16, .i8, .f32, .bf16, 0);
        try std.testing.expectEqual(@as(i64, 16 * MiB), p_dec.vmem_limit_bytes);

        const ir_k12k = try w8a16.Kernel.emit(a, .{
            .m = p.m_pad,
            .n = p.n_pad,
            .k = p.k_pad,
            .bm = p.bm,
            .bn = p.bn,
            .in_block_size = p.in_block_size,
            .block_n = 32,
            .block_k = 32,
            .n_s_pad = p.n_s_pad,
            .k_s_pad = p.k_s_pad,
            .n_lane_mult = p.n_lane_mult,
            .lhs_dtype = .bf16,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale_dtype = .i8,
            .out_dtype = .bf16,
            .impl = p.impl,
        });
        defer a.free(ir_k12k);
        try std.testing.expect(std.mem.indexOf(u8, ir_k12k, "x384xi8") != null);
        try verifyW8A16IrAndSerde(ir_k12k);
    }

    // 7. rhs_s_f32 > 4 MiB fallback (`N=132096, K=4352`, load_rows=32/16) must narrow to `<8x128xf32>` and avoid multi-VREG `dynamic_gather`
    {
        for ([_]struct { m: i64, rs_dt: mtt.DType }{
            .{ .m = 6, .rs_dt = .f8e8m0 },
            .{ .m = 320, .rs_dt = .f8e8m0 },
            .{ .m = 6, .rs_dt = .bf16 },
        }) |tc| {
            const p = selectPlan(.v7x, 1, tc.m, 132096, 4352, 32, 32, .bf16, tc.rs_dt, .f32, .bf16, 0);
            try std.testing.expect(p.n_s_pad * p.k_s_pad * 4 > 4 * 1024 * 1024);
            const ir = try w8a16.Kernel.emit(a, .{
                .m = p.m_pad,
                .n = p.n_pad,
                .k = p.k_pad,
                .bm = p.bm,
                .bn = p.bn,
                .in_block_size = p.in_block_size,
                .block_n = 32,
                .block_k = 32,
                .n_s_pad = p.n_s_pad,
                .k_s_pad = p.k_s_pad,
                .n_lane_mult = p.n_lane_mult,
                .lhs_dtype = .bf16,
                .rhs_dtype = .f8e4m3fn,
                .rhs_scale_dtype = tc.rs_dt,
                .out_dtype = .bf16,
                .impl = p.impl,
            });
            defer a.free(ir);
            try expectNoMultiVregRowGather(ir);
            try std.testing.expect(std.mem.indexOf(u8, ir, "vector<256x256xi32>") == null);
            try verifyW8A16IrAndSerde(ir);
        }

        // Also cover block_n=128 with load_rows=32 (> 4 MiB fallback path) -> narrows to <8x128xf32> before dynamic_gather
        const ir_b128_fallback = try w8a16.Kernel.emit(a, .{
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
        try verifyW8A16IrAndSerde(ir_b128_fallback);
    }
}

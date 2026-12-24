//! CPU-only unit, MLIR-emission, and tracing tests for Intel XeGPU paged
//! attention kernels (zero GPU required).

const std = @import("std");

const mlir = @import("mlir");
const zml = @import("zml/core");
const xe = zml.kernel.xegpu;
const DType = xe.DType;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;

const common = @import("common.zig");
const paged_attn = @import("paged_attn.zig");
const paged_decode = @import("paged_decode.zig");
const paged_prefill = @import("paged_prefill.zig");
const paged_sparse = @import("paged_sparse.zig");
const xegpu = @import("xegpu.zig");

fn verifyMlirIr(ir: [:0]const u8) !void {
    const ctx = try xe.newContext();
    defer ctx.deinit();
    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

fn refDecodeF8E4M3FN(byte: u8) f32 {
    const u: u32 = byte;
    const sign: u32 = (u & 0x80) << 24;
    const mag: u32 = u & 0x7F;
    const mag_shl: u32 = mag << 20;
    const norm_bits: u32 = sign | (mag_shl +% 0x3C000000);
    const sub_biased: f32 = @bitCast(@as(u32, 0x3C800000) | mag_shl);
    const sub_mag: f32 = sub_biased - 0.015625;
    const sub_bits: u32 = sign | @as(u32, @bitCast(sub_mag));
    const finite_bits: u32 = if (mag < 8) sub_bits else norm_bits;
    const final_bits: u32 = if (mag == 0x7F) (sign | 0x7FC00000) else finite_bits;
    return @bitCast(final_bits);
}

fn refDecodeF8E5M2(byte: u8) f32 {
    const bits_u16: u16 = @as(u16, byte) << 8;
    const h: f16 = @bitCast(bits_u16);
    return @floatCast(h);
}

fn specF8E4M3FN(byte: u8) ?f32 {
    const sign: f32 = if ((byte & 0x80) != 0) -1.0 else 1.0;
    const exp: i32 = @intCast((byte >> 3) & 0xF);
    const mant: u32 = byte & 0x7;
    if (exp == 15 and mant == 7) return null; // NaN
    if (exp == 0) {
        if (mant == 0) return if ((byte & 0x80) != 0) -0.0 else 0.0;
        return sign * std.math.ldexp(@as(f32, @floatFromInt(mant)), -9);
    }
    const sig: f32 = 1.0 + @as(f32, @floatFromInt(mant)) / 8.0;
    return sign * std.math.ldexp(sig, exp - 7);
}

fn specF8E5M2(byte: u8) ?f32 {
    const sign: f32 = if ((byte & 0x80) != 0) -1.0 else 1.0;
    const exp: i32 = @intCast((byte >> 2) & 0x1F);
    const mant: u32 = byte & 0x3;
    if (exp == 31) {
        if (mant != 0) return null; // NaN
        return sign * std.math.inf(f32);
    }
    if (exp == 0) {
        if (mant == 0) return if ((byte & 0x80) != 0) -0.0 else 0.0;
        return sign * std.math.ldexp(@as(f32, @floatFromInt(mant)), -16);
    }
    const sig: f32 = 1.0 + @as(f32, @floatFromInt(mant)) / 4.0;
    return sign * std.math.ldexp(sig, exp - 15);
}

test "normalizeXeCores handles fallback, Xe-core counts, and XVE counts" {
    try std.testing.expectEqual(@as(i64, 32), common.normalizeXeCores(0));
    try std.testing.expectEqual(@as(i64, 32), common.normalizeXeCores(-1));
    try std.testing.expectEqual(@as(i64, 16), common.normalizeXeCores(16));
    try std.testing.expectEqual(@as(i64, 20), common.normalizeXeCores(20));
    try std.testing.expectEqual(@as(i64, 32), common.normalizeXeCores(32));
    try std.testing.expectEqual(@as(i64, 64), common.normalizeXeCores(64));
    try std.testing.expectEqual(@as(i64, 16), common.normalizeXeCores(128));
    try std.testing.expectEqual(@as(i64, 32), common.normalizeXeCores(256));
    try std.testing.expectEqual(@as(i64, 64), common.normalizeXeCores(512));
}

test "FP8 bit-decode formulas are bit-exact for all 256 f8e4m3fn and f8e5m2 patterns" {
    for (0..256) |i| {
        const byte: u8 = @intCast(i);

        // f8e4m3fn (OCP E4M3FN spec)
        const got_e4 = refDecodeF8E4M3FN(byte);
        if (specF8E4M3FN(byte)) |want_e4| {
            try std.testing.expectEqual(@as(u32, @bitCast(want_e4)), @as(u32, @bitCast(got_e4)));
            // Also verify bf16 truncation via top 16 bits is lossless for every finite value.
            const bits_e4: u32 = @bitCast(got_e4);
            try std.testing.expectEqual(@as(u32, 0), bits_e4 & 0xFFFF);
            const bf: zml.floats.BFloat16 = @bitCast(@as(u16, @truncate(bits_e4 >> 16)));
            try std.testing.expectEqual(want_e4, bf.toF32());
        } else {
            try std.testing.expect(std.math.isNan(got_e4));
        }

        // f8e5m2 (IEEE E5M2 spec)
        const got_e5 = refDecodeF8E5M2(byte);
        if (specF8E5M2(byte)) |want_e5| {
            try std.testing.expectEqual(@as(u32, @bitCast(want_e5)), @as(u32, @bitCast(got_e5)));
        } else {
            try std.testing.expect(std.math.isNan(got_e5));
        }
    }
}

test "PagedAttnDpas and PagedAttnSg16 emit verified MLIR for FP8 KV caches" {
    const allocator = std.testing.allocator;

    // PagedAttnDpas: bf16 + f8e4m3fn, f16 + f8e5m2 (non-16 page_size=12 fallback).
    inline for (.{ .{ zml.DataType.bf16, DType.f8e4m3fn }, .{ zml.DataType.f16, DType.f8e5m2 } }) |pair| {
        const q_zml_dt = pair[0];
        const kv_xe_dt = pair[1];
        const cfg: paged_attn.Config = .{
            .dtype = xe.from(q_zml_dt),
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 4,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 64,
            .page_size = 12,
            .num_seqs = 2,
            .max_blocks = 8,
            .causal = true,
            .sliding_window = -1,
            .scale = 0.125,
            .has_sinks = true,
            .bias_extent = 0,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 4, 16, 64 }, q_zml_dt),
            .init(.{ 16, 12, 2, 64 }, .u8),
            .init(.{ 16, 12, 2, 64 }, .u8),
            .init(.{ 2, 8 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 4, 16 }, .f32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 4, 16, 64 }, q_zml_dt),
        };
        const ir = try paged_attn.PagedAttnDpas.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try verifyMlirIr(ir);
    }

    // PagedAttnSg16: f32 query with f8e4m3fn and f8e5m2 KV caches.
    inline for (.{ DType.f8e4m3fn, DType.f8e5m2 }) |kv_xe_dt| {
        const cfg: paged_attn.Config = .{
            .dtype = .f32,
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 4,
            .num_heads = 8,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 8,
            .causal = true,
            .sliding_window = 32,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .has_sinks = true,
            .bias_extent = 16,
            .heads_per_wg = paged_attn.PagedAttnSg16.headsPerWg(4),
        };
        const shapes = [_]zml.Shape{
            .init(.{ 4, 8, 128 }, .f32),
            .init(.{ 16, 16, 2, 128 }, .u8),
            .init(.{ 16, 16, 2, 128 }, .u8),
            .init(.{ 2, 8 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 4, 8 }, .f32),
            .init(.{ 4, 8, 16 }, .f32),
            .init(.{ 4, 8, 128 }, .f32),
        };
        const ir = try paged_attn.PagedAttnSg16.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try verifyMlirIr(ir);
    }
}

test "chooseSplitPlan scales dynamically across 16, 20, 32, and 64 Xe cores" {
    // Small-batch long decode (B=1, hkv=2, group=8, hd=128, 8192 tokens = 512 tiles).
    const p16 = paged_decode.chooseSplitPlan(1, 2, 8, 128, 512, 16, 16);
    const p20 = paged_decode.chooseSplitPlan(1, 2, 8, 128, 512, 16, 20);
    const p32 = paged_decode.chooseSplitPlan(1, 2, 8, 128, 512, 16, 32);
    const p64 = paged_decode.chooseSplitPlan(1, 2, 8, 128, 512, 16, 64);
    const p0 = paged_decode.chooseSplitPlan(1, 2, 8, 128, 512, 16, 0);
    const p256_xve = paged_decode.chooseSplitPlan(1, 2, 8, 128, 512, 16, 256);

    try std.testing.expectEqual(@as(i64, 16), p16.grid_splits);
    try std.testing.expectEqual(@as(i64, 16), p20.grid_splits);
    try std.testing.expectEqual(@as(i64, 32), p32.grid_splits);
    try std.testing.expectEqual(@as(i64, 64), p64.grid_splits);
    try std.testing.expectEqual(p32, p0);
    try std.testing.expectEqual(p32, p256_xve);

    // Medium batch (base_wgs = 16, 512 tiles): splits scale smoothly with core count.
    const m16 = paged_decode.chooseSplitPlan(8, 2, 8, 128, 512, 16, 16);
    const m32 = paged_decode.chooseSplitPlan(8, 2, 8, 128, 512, 16, 32);
    const m64 = paged_decode.chooseSplitPlan(8, 2, 8, 128, 512, 16, 64);
    try std.testing.expect(m16.grid_splits <= m32.grid_splits and m32.grid_splits <= m64.grid_splits);
    try std.testing.expect(m64.grid_splits > m16.grid_splits);

    // Wide head (hd=256, n_d_sgs=2): splits scale across 16, 20, 32, 64 cores.
    const w16 = paged_decode.chooseSplitPlan(1, 2, 8, 256, 256, 16, 16);
    const w20 = paged_decode.chooseSplitPlan(1, 2, 8, 256, 256, 16, 20);
    const w32 = paged_decode.chooseSplitPlan(1, 2, 8, 256, 256, 16, 32);
    const w64 = paged_decode.chooseSplitPlan(1, 2, 8, 256, 256, 16, 64);
    try std.testing.expectEqual(@as(i64, 2), w32.n_d_sgs);
    try std.testing.expect(w16.grid_splits <= w20.grid_splits and w20.grid_splits <= w32.grid_splits and w32.grid_splits <= w64.grid_splits);
    try std.testing.expect(w64.grid_splits > w16.grid_splits);
}

test "PagedDecodeDirect and PagedDecodeSplitK emit verified MLIR for FP8 KV caches" {
    const allocator = std.testing.allocator;

    // 1. Even d_blocks (hd=128) with f8e4m3fn + bf16 and f8e5m2 + f16.
    inline for (.{ .{ zml.DataType.bf16, DType.f8e4m3fn }, .{ zml.DataType.f16, DType.f8e5m2 } }) |pair| {
        const q_zml_dt = pair[0];
        const kv_xe_dt = pair[1];
        const cfg: paged_decode.DecodeConfig = .{
            .dtype = xe.from(q_zml_dt),
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 4,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 16,
            .num_seqs = 4,
            .max_blocks = 32,
            .causal = true,
            .sliding_window = -1,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .has_sinks = true,
            .bias_extent = 0,
            .grid_splits = 1,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 4, 16, 128 }, q_zml_dt),
            .init(.{ 1024, 64 }, .i32),
            .init(.{ 1024, 256 }, .u8),
            .init(.{ 4, 32 }, .i32),
            .init(.{4}, .i32),
            .init(.{5}, .i32),
            .init(.{ 4, 16 }, .f32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 4, 16, 128 }, q_zml_dt),
        };
        const ir = try paged_decode.PagedDecodeDirect.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x16xi8>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "packed") == null);
        try verifyMlirIr(ir);
    }

    // 2. Odd d_blocks (hd=48, 3 d_blocks -> coalesced memref loads) + Split-K with f8e4m3fn KV.
    {
        const cfg: paged_decode.DecodeConfig = .{
            .dtype = .bf16,
            .kv_dtype = .f8e4m3fn,
            .total_q_tokens = 2,
            .num_heads = 8,
            .num_kv_heads = 2,
            .head_dim = 48,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 64,
            .causal = true,
            .sliding_window = -1,
            .scale = 1.0 / @sqrt(@as(f32, 48.0)),
            .has_sinks = false,
            .bias_extent = 0,
            .grid_splits = 8,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 2, 8, 48 }, .bf16),
            .init(.{ 1024, 24 }, .i32),
            .init(.{ 1024, 96 }, .u8),
            .init(.{ 2, 64 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 2, 8, 8, 48 }, .f32),
            .init(.{ 2, 8, 8 }, .f32),
            .init(.{ 2, 8, 8 }, .f32),
        };
        const ir = try paged_decode.PagedDecodeSplitK.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x4xi32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x16xi8>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "packed") == null);
        try verifyMlirIr(ir);
    }
}

test "PagedPrefillDpas emits verified MLIR for FP8 KV caches" {
    const allocator = std.testing.allocator;
    inline for (.{ .{ zml.DataType.bf16, DType.f8e4m3fn, 128 }, .{ zml.DataType.f16, DType.f8e5m2, 256 }, .{ zml.DataType.bf16, DType.f8e4m3fn, 48 } }) |tc| {
        const q_zml_dt = tc[0];
        const kv_xe_dt = tc[1];
        const hd: i64 = tc[2];
        const plan = paged_prefill.choosePlan(128, 2, 16, 2, hd, 64);
        const cfg: paged_prefill.PrefillConfig = .{
            .dtype = xe.from(q_zml_dt),
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 128,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = hd,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 16,
            .causal = true,
            .sliding_window = -1,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
            .has_sinks = true,
            .bias_extent = 0,
            .n_m_sgs = plan.n_m_sgs,
            .n_d_sgs = plan.n_d_sgs,
            .grid_q_blocks = plan.grid_q_blocks,
        };
        const kv_cols = 2 * hd;
        const shapes = [_]zml.Shape{
            .init(.{ 128, 16, hd }, q_zml_dt),
            .init(.{ 512, @divExact(kv_cols, 4) }, .i32),
            .init(.{ 512, kv_cols }, .u8),
            .init(.{ 2, 16 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 128, 16 }, .f32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 128, 16, hd }, q_zml_dt),
        };
        const ir = try paged_prefill.PagedPrefillDpas.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x16xi8>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tensor_desc<16x4xi32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "packed") == null);
        try verifyMlirIr(ir);
    }
}

test "chooseSparsePlan scales dynamically across 16, 20, 32, and 64 Xe cores" {
    // Qwen4-like decode: B=1, hkv=2, group=8, hd=128, topk=2048.
    const p16 = paged_sparse.chooseSparsePlan(1, 2, 8, 128, 2048, false, 16);
    const p20 = paged_sparse.chooseSparsePlan(1, 2, 8, 128, 2048, false, 20);
    const p32 = paged_sparse.chooseSparsePlan(1, 2, 8, 128, 2048, false, 32);
    const p64 = paged_sparse.chooseSparsePlan(1, 2, 8, 128, 2048, false, 64);
    const p0 = paged_sparse.chooseSparsePlan(1, 2, 8, 128, 2048, false, 0);
    const p256_xve = paged_sparse.chooseSparsePlan(1, 2, 8, 128, 2048, false, 256);

    try std.testing.expect(p16.grid_splits >= 1 and p16.n_k_sgs >= 2);
    try std.testing.expect(p20.grid_splits >= p16.grid_splits);
    try std.testing.expect(p32.grid_splits >= p20.grid_splits);
    try std.testing.expect(p64.grid_splits >= p32.grid_splits);
    try std.testing.expectEqual(p32, p0);
    try std.testing.expectEqual(p32, p256_xve);

    // Wide head (hd=256) Qwen4 decode uses n_d_sgs=2 and grid Split-K.
    const pw32 = paged_sparse.chooseSparsePlan(1, 2, 8, 256, 2048, false, 32);
    const pw64 = paged_sparse.chooseSparsePlan(1, 2, 8, 256, 2048, false, 64);
    try std.testing.expectEqual(@as(i64, 2), pw32.n_d_sgs);
    try std.testing.expectEqual(@as(i64, 1), pw32.n_k_sgs);
    try std.testing.expect(pw32.grid_splits > 1);
    try std.testing.expect(pw64.grid_splits >= pw32.grid_splits);

    // Large prefill stays single-kernel (grid_splits == 1).
    const pp = paged_sparse.chooseSparsePlan(512, 2, 8, 128, 2048, true, 32);
    try std.testing.expectEqual(@as(i64, 1), pp.grid_splits);
    try std.testing.expectEqual(@as(i64, 4), pp.n_k_sgs);

    // Tiny topk avoids split overhead.
    const ptiny = paged_sparse.chooseSparsePlan(1, 1, 1, 64, 8, false, 32);
    try std.testing.expectEqual(@as(i64, 1), ptiny.grid_splits);
    try std.testing.expectEqual(@as(i64, 1), ptiny.n_k_sgs);

    // SLM budget never exceeds 64 KB across large-batch decode / wide-head / prefill shapes.
    for ([_]i64{ 16, 48, 64, 112, 128, 256, 512, 1024 }) |hd| {
        for ([_]i64{ 1, 4, 8, 16 }) |grp| {
            for ([_]i64{ 8, 32, 256, 2048 }) |tk| {
                for ([_]bool{ false, true }) |prefill| {
                    for ([_]i64{ 16, 32, 64 }) |cores| {
                        const plan = paged_sparse.chooseSparsePlan(64, 2, grp, hd, tk, prefill, cores);
                        const active_rows = @min(paged_sparse.rows_per_tile, grp);
                        try std.testing.expect(paged_sparse.slmBytes(plan.n_k_sgs, plan.n_d_sgs, active_rows, hd) <= paged_sparse.max_slm_bytes);
                    }
                }
            }
        }
    }
}

test "PagedSparseDpasDirect emits verified MLIR for Qwen4 QSA prefill and FP8 KV" {
    const allocator = std.testing.allocator;

    // 1. Qwen4 QSA prefill: bf16, hd=128, group=8, topk=2048, sinks + rel_bias + padded indices.
    {
        const cfg: paged_sparse.SparseConfig = .{
            .dtype = .bf16,
            .kv_dtype = .bf16,
            .total_q_tokens = 256,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 16,
            .num_seqs = 4,
            .max_blocks = 256,
            .topk = 2048,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .has_sinks = true,
            .bias_extent = 32,
            .grid_splits = 1,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 256, 16, 128 }, .bf16),
            .init(.{ 128, 16, 2, 128 }, .bf16),
            .init(.{ 128, 16, 2, 128 }, .bf16),
            .init(.{ 256, 2048 }, .i32),
            .init(.{ 4, 256 }, .i32),
            .init(.{4}, .i32),
            .init(.{5}, .i32),
            .init(.{ 256, 16 }, .f32),
            .init(.{ 256, 16, 32 }, .f32),
            .init(.{ 256, 16, 128 }, .bf16),
        };
        const ir = try paged_sparse.PagedSparseDpasDirect.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try verifyMlirIr(ir);
    }

    // 2. FP8 KV caches (f8e4m3fn + f8e5m2) with bf16 and f16 queries, non-pow2 page_size=12, odd topk=65.
    inline for (.{ .{ zml.DataType.bf16, DType.f8e4m3fn }, .{ zml.DataType.f16, DType.f8e5m2 } }) |pair| {
        const q_zml_dt = pair[0];
        const kv_xe_dt = pair[1];
        const cfg: paged_sparse.SparseConfig = .{
            .dtype = xe.from(q_zml_dt),
            .kv_dtype = kv_xe_dt,
            .total_q_tokens = 8,
            .num_heads = 19,
            .num_kv_heads = 1,
            .head_dim = 128,
            .page_size = 12,
            .num_seqs = 3,
            .max_blocks = 32,
            .topk = 65,
            .scale = 0.08838835,
            .has_sinks = true,
            .bias_extent = 0,
            .grid_splits = 1,
            .n_k_sgs = 2,
            .n_d_sgs = 1,
        };
        const shapes = [_]zml.Shape{
            .init(.{ 8, 19, 128 }, q_zml_dt),
            .init(.{ 64, 12, 1, 128 }, .u8),
            .init(.{ 64, 12, 1, 128 }, .u8),
            .init(.{ 8, 65 }, .i32),
            .init(.{ 3, 32 }, .i32),
            .init(.{3}, .i32),
            .init(.{4}, .i32),
            .init(.{ 8, 19 }, .f32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 8, 19, 128 }, q_zml_dt),
        };
        const ir = try paged_sparse.PagedSparseDpasDirect.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        try verifyMlirIr(ir);
    }
}

test "PagedSparseDpasSplitK + PagedDecodeReduce emits verified MLIR for Qwen4/Mistral5 decode" {
    const allocator = std.testing.allocator;

    // 1. Qwen4 decode Split-K with WG-internal n_k_sgs=4, grid_splits=16, hd=128, f8e4m3fn KV.
    {
        const cfg: paged_sparse.SparseConfig = .{
            .dtype = .bf16,
            .kv_dtype = .f8e4m3fn,
            .total_q_tokens = 2,
            .num_heads = 16,
            .num_kv_heads = 2,
            .head_dim = 128,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 256,
            .topk = 2048,
            .scale = 1.0 / @sqrt(@as(f32, 128.0)),
            .has_sinks = false,
            .bias_extent = 0,
            .grid_splits = 16,
            .n_k_sgs = 4,
            .n_d_sgs = 1,
        };
        const split_shapes = [_]zml.Shape{
            .init(.{ 2, 16, 128 }, .bf16),
            .init(.{ 128, 16, 2, 128 }, .u8),
            .init(.{ 128, 16, 2, 128 }, .u8),
            .init(.{ 2, 2048 }, .i32),
            .init(.{ 2, 256 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 2, 16, 16, 128 }, .f32),
            .init(.{ 2, 16, 16 }, .f32),
            .init(.{ 2, 16, 16 }, .f32),
        };
        const split_ir = try paged_sparse.PagedSparseDpasSplitK.Kernel.emit(allocator, cfg, &split_shapes);
        defer allocator.free(split_ir);
        try std.testing.expect(std.mem.indexOf(u8, split_ir, "xegpu.dpas") != null);
        try verifyMlirIr(split_ir);
    }

    // 2. Wide-head Mistral5 / Qwen4 MQA decode: hd=512 (n_d_sgs=4), group=16, topk=2048, grid_splits=32.
    {
        const cfg: paged_sparse.SparseConfig = .{
            .dtype = .bf16,
            .kv_dtype = .f8e4m3fn,
            .total_q_tokens = 1,
            .num_heads = 16,
            .num_kv_heads = 1,
            .head_dim = 512,
            .page_size = 32,
            .num_seqs = 1,
            .max_blocks = 256,
            .topk = 2048,
            .scale = 1.0 / @sqrt(@as(f32, 512.0)),
            .has_sinks = true,
            .bias_extent = 0,
            .grid_splits = 32,
            .n_k_sgs = 1,
            .n_d_sgs = 4,
        };
        const split_shapes = [_]zml.Shape{
            .init(.{ 1, 16, 512 }, .bf16),
            .init(.{ 128, 32, 1, 512 }, .u8),
            .init(.{ 128, 32, 1, 512 }, .u8),
            .init(.{ 1, 2048 }, .i32),
            .init(.{ 1, 256 }, .i32),
            .init(.{1}, .i32),
            .init(.{2}, .i32),
            .init(.{ 1, 1, 1 }, .f32),
            .init(.{ 1, 16, 32, 512 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
        };
        const split_ir = try paged_sparse.PagedSparseDpasSplitK.Kernel.emit(allocator, cfg, &split_shapes);
        defer allocator.free(split_ir);
        try verifyMlirIr(split_ir);

        const reduce_shapes = [_]zml.Shape{
            .init(.{ 1, 16, 32, 512 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
            .init(.{ 1, 16, 32 }, .f32),
            .init(.{ 1, 16 }, .f32),
            .init(.{2}, .i32),
            .init(.{ 1, 16, 512 }, .bf16),
        };
        const reduce_ir = try paged_decode.PagedDecodeReduce.Kernel.emit(allocator, .{
            .dtype = .bf16,
            .total_q_tokens = 1,
            .num_heads = 16,
            .head_dim = 512,
            .num_splits = 32,
            .n_d_sgs = 4,
            .has_sinks = true,
            .num_seqs = 1,
        }, &reduce_shapes);
        defer allocator.free(reduce_ir);
        try verifyMlirIr(reduce_ir);
    }
}

test "PagedSparseSg16 emits verified MLIR for f32 queries and FP8 KV caches" {
    const allocator = std.testing.allocator;
    inline for (.{ .{ zml.DataType.f32, DType.f32, zml.DataType.f32 }, .{ zml.DataType.f32, DType.f8e4m3fn, zml.DataType.u8 }, .{ zml.DataType.bf16, DType.f8e5m2, zml.DataType.u8 } }) |tc| {
        const cfg: paged_sparse.SparseConfig = .{
            .dtype = xe.from(tc[0]),
            .kv_dtype = tc[1],
            .total_q_tokens = 6,
            .num_heads = 8,
            .num_kv_heads = 2,
            .head_dim = 160,
            .page_size = 16,
            .num_seqs = 2,
            .max_blocks = 16,
            .topk = 33,
            .scale = 0.079,
            .has_sinks = true,
            .bias_extent = 16,
            .heads_per_wg = paged_sparse.PagedSparseSg16.headsPerWg(4),
        };
        const shapes = [_]zml.Shape{
            .init(.{ 6, 8, 160 }, tc[0]),
            .init(.{ 32, 16, 2, 160 }, tc[2]),
            .init(.{ 32, 16, 2, 160 }, tc[2]),
            .init(.{ 6, 33 }, .i32),
            .init(.{ 2, 16 }, .i32),
            .init(.{2}, .i32),
            .init(.{3}, .i32),
            .init(.{ 6, 8 }, .f32),
            .init(.{ 6, 8, 16 }, .f32),
            .init(.{ 6, 8, 160 }, tc[0]),
        };
        const ir = try paged_sparse.PagedSparseSg16.Kernel.emit(allocator, cfg, &shapes);
        defer allocator.free(ir);
        try verifyMlirIr(ir);
    }
}

test "pagedAttention traces sparse indices and FP8 KV across all XeGPU dispatch paths on CPU" {
    const platform = zml.testing.env();

    var comp = zml.Compiler.init(std.testing.allocator, std.testing.io, platform, .{});
    defer comp.deinit();
    comp.activate();
    defer comp.deactivate();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = comp.pushBlock(block);
    defer scope.pop();

    const TraceCase = struct {
        total_q: i64,
        batch: usize,
        hkv: i64,
        hg: i64,
        hd: i64,
        page_size: i64 = 16,
        num_pages: i64 = 64,
        max_blocks: usize = 32,
        is_prefill: bool = false,
        max_seqlen_q: usize = 1,
        q_dt: zml.DataType = .bf16,
        kv_dt: zml.DataType = .bf16,
        topk: ?i64 = null,
        sink_rank: u8 = 0,
        bias_extent: i64 = 0,
    };

    const cases = [_]TraceCase{
        // Sparse .mask = .indices: Qwen4 prefill, Qwen4 decode Split-K + FP8 KV, Mistral5 wide-head + FP8 KV, f32 Sg16 fallback.
        .{ .total_q = 64, .batch = 2, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = true, .max_seqlen_q = 32, .q_dt = .bf16, .kv_dt = .bf16, .topk = 2048, .sink_rank = 1, .bias_extent = 16 },
        .{ .total_q = 2, .batch = 2, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .topk = 2048, .sink_rank = 2 },
        .{ .total_q = 1, .batch = 1, .hkv = 1, .hg = 16, .hd = 512, .page_size = 32, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e5m2, .topk = 2048, .sink_rank = 1 },
        .{ .total_q = 4, .batch = 2, .hkv = 2, .hg = 4, .hd = 160, .is_prefill = false, .q_dt = .f32, .kv_dt = .f8e4m3fn, .topk = 65, .sink_rank = 1, .bias_extent = 8 },
        // Standard .mask = .standard with FP8 KV: decode (even & odd d_blocks), prefill (hd=128 & 256), fallbacks (page_size=12, f32).
        .{ .total_q = 4, .batch = 4, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .sink_rank = 1 },
        .{ .total_q = 2, .batch = 2, .hkv = 2, .hg = 4, .hd = 48, .max_blocks = 64, .is_prefill = false, .q_dt = .f16, .kv_dt = .f8e5m2 },
        .{ .total_q = 128, .batch = 2, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = true, .max_seqlen_q = 64, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .sink_rank = 1 },
        .{ .total_q = 64, .batch = 2, .hkv = 2, .hg = 4, .hd = 256, .is_prefill = true, .max_seqlen_q = 32, .q_dt = .f16, .kv_dt = .f8e5m2 },
        .{ .total_q = 4, .batch = 2, .hkv = 2, .hg = 8, .hd = 64, .page_size = 12, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e4m3fn },
        .{ .total_q = 4, .batch = 2, .hkv = 2, .hg = 4, .hd = 128, .is_prefill = false, .q_dt = .f32, .kv_dt = .f8e5m2, .bias_extent = 16 },
    };

    for (cases) |c| {
        const q = zml.Tensor.zeroes(.init(.{ .b = c.total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.q_dt));
        const kc = zml.Tensor.zeroes(.init(.{ .page = c.num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.kv_dt));
        const vc = zml.Tensor.zeroes(.init(.{ .page = c.num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.kv_dt));
        const params: xegpu.Parameters = .{
            .block_table = zml.Tensor.zeroes(.init(.{ .b = @as(i64, @intCast(c.batch)), .p = @as(i64, @intCast(c.max_blocks)) }, .i32)),
            .seq_lens = zml.Tensor.zeroes(.init(.{ .b = @as(i64, @intCast(c.batch)) }, .i32)),
            .query_start_len = zml.Tensor.zeroes(.init(.{ .b = @as(i64, @intCast(c.batch + 1)) }, .i32)),
            .options_ = .{
                .batch_size = c.batch,
                .max_num_pages = c.max_blocks,
                .max_seqlen_q = c.max_seqlen_q,
                .is_prefill = c.is_prefill,
            },
        };
        const sink: ?zml.Tensor = switch (c.sink_rank) {
            0 => null,
            1 => zml.Tensor.zeroes(.init(.{ .h = c.hkv * c.hg }, .f32)),
            2 => zml.Tensor.zeroes(.init(.{ .b = c.total_q, .h = c.hkv * c.hg }, .f32)),
            else => unreachable,
        };
        const rel_bias: ?zml.Tensor = if (c.bias_extent > 0)
            zml.Tensor.zeroes(.init(.{ .b = c.total_q, .h = c.hkv * c.hg, .distance = c.bias_extent }, .f32))
        else
            null;
        const opts: AttentionOptions = .{
            .mask = if (c.topk) |tk|
                .{ .indices = zml.Tensor.zeroes(.init(.{ .b = c.total_q, .topk = tk }, .i32)) }
            else
                .{ .standard = .{ .causal = true } },
            .sink = sink,
            .rel_bias = rel_bias,
        };

        const out = xegpu.pagedAttention(params, q, kc, vc, opts);
        try zml.testing.expectEqualShapes(q.shape(), out.shape());
        try std.testing.expect(out.value().owner().?.verify());
    }
}

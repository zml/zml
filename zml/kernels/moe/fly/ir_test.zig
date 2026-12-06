//! Host-only MLIR emission, verification, and re-parse tests for the FlyDSL
//! MoE / GEMV / Hyper-Connection / RMSNorm-Gated kernels.
const std = @import("std");

const mlir = @import("mlir");
const zml = @import("zml/core");
const fly_moe = @import("zml/kernels/moe/fly");
const decode_moe = fly_moe.decode_moe;
const fp8_moe = fly_moe.fp8_moe;
const gemv = fly_moe.gemv;

fn expectValidIr(ir: [:0]const u8, needles: []const []const u8) !void {
    for (needles) |needle| {
        if (std.mem.indexOf(u8, ir, needle) == null) {
            std.debug.print("IR missing `{s}`:\n{s}\n", .{ needle, ir });
            return error.TestUnexpectedResult;
        }
    }
    const ctx = try zml.kernel.fly.newContext();
    defer ctx.deinit();
    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

test "Phase 1 GEMV, HC, and FusedRmsNormGated kernels emit verified wave32 MLIR" {
    const allocator = std.testing.allocator;

    // 1. Bf16Gemv
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 6176, 2048 }, .bf16),
            .init(.{ 1, 6176 }, .bf16),
        };
        const ir = try gemv.Bf16Gemv.Kernel.emit(allocator, .{ .n = 6176, .k = 2048, .rows_per_wave = 2, .waves_per_cta = 4, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_bf16_gemv", "gpu.shuffle xor", "rocdl.fdot2.f32.bf16" });
    }

    // 1b. Bf16GemvDual
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 4608, 2048 }, .bf16),
            .init(.{ 640, 2048 }, .bf16),
            .init(.{ 1, 4608 }, .bf16),
            .init(.{ 1, 640 }, .bf16),
        };
        const ir = try gemv.Bf16GemvDual.Kernel.emit(allocator, .{ .n_a = 4608, .n_b = 640, .k = 2048, .waves_per_row = 4, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_bf16_gemv_dual", "gpu.shuffle xor", "rocdl.fdot2.f32.bf16" });
    }

    // 2. Bf16GemvGated
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 2048, 2048 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
        };
        const ir = try gemv.Bf16GemvGated.Kernel.emit(allocator, .{ .n = 2048, .k = 2048, .waves_per_row = 4, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_bf16_gemv_gated", "gpu.shuffle xor", "math.exp2", "rocdl.fdot2.f32.bf16" });
    }

    // 3. HcCombineNorm
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 8192 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 1, 4 }, .bf16),
            .init(.{8192}, .bf16),
            .init(.{ 1, 8192 }, .bf16),
            .init(.{ 1, 8192 }, .bf16),
        };
        const ir = try gemv.HcCombineNorm.Kernel.emit(allocator, .{ .hc_count = 4, .d = 2048, .eps = 1e-6, .has_combine = true, .waves_per_cta = 8, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_hc_combine_norm", "math.rsqrt", "gpu.barrier" });
    }

    // 4. HcDownInjectAct
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 8192 }, .bf16),
            .init(.{ 260, 8192 }, .bf16),
            .init(.{ 1, 256 }, .bf16),
            .init(.{ 1, 4 }, .bf16),
        };
        const ir = try gemv.HcDownInjectAct.Kernel.emit(allocator, .{ .rank = 256, .hc_count = 4, .k = 8192, .has_inject = true, .waves_per_cta = 8, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_hc_down_inject_act", "gpu.shuffle xor", "math.exp2" });
    }

    // 5. HcUpGateMix
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 256 }, .bf16),
            .init(.{ 8192, 256 }, .bf16),
            .init(.{ 1, 8192 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
        };
        const ir = try gemv.HcUpGateMix.Kernel.emit(allocator, .{ .hc_count = 4, .d = 2048, .rank = 256, .sub_width = 16, .waves_per_cta = 1, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_hc_up_gate_mix", "gpu.shuffle xor", "math.exp2" });
    }

    // 6. FusedRmsNormGated (packed mode)
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 16, 128 }, .bf16),
            .init(.{ 1, 6176 }, .bf16),
            .init(.{128}, .bf16),
            .init(.{ 1, 16, 128 }, .bf16),
        };
        const ir = try gemv.FusedRmsNormGated.Kernel.emit(allocator, .{
            .rows = 16,
            .d = 128,
            .eps = 1e-6,
            .use_silu = true,
            .packed_group_stride = 772,
            .packed_z_offset = 512,
            .packed_heads_per_group = 2,
            .packed_num_v_heads = 16,
            .waves_per_cta = 1,
            .wave_size = 32,
        }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_fused_rms_norm_gated", "math.rsqrt", "gpu.shuffle xor" });
    }
}

test "Phase 2 decode MoE, router, and FP8 block-128 WMMA prefill kernels emit verified wave32 MLIR" {
    const allocator = std.testing.allocator;

    // 1. RouterTopKSoftmax
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 256 }, .f32),
            .init(.{ 1, 8 }, .f32),
            .init(.{ 1, 8 }, .i32),
        };
        const ir = try decode_moe.RouterTopKSoftmax.Kernel.emit(allocator, .{ .num_experts = 256, .top_k = 8, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_router_topk_softmax", "gpu.shuffle xor", "math.exp2" });
    }

    // 2. FusedRouterAndSharedGateUp
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 256, 2048 }, .bf16),
            .init(.{ 512, 2048 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 1, 256 }, .f32),
            .init(.{ 1, 256 }, .bf16),
            .init(.{1}, .f32),
        };
        const ir = try decode_moe.FusedRouterAndSharedGateUp.Kernel.emit(allocator, .{ .num_experts = 256, .s_n_half = 256, .k = 2048, .waves_per_row = 4, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_fused_router_and_shared_gate_up", "rocdl.fdot2.f32.bf16", "math.exp2" });
    }

    // 3. FusedMoeGemvGateUpSwiglu
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 256, 512, 2048 }, .f8e4m3fn),
            .init(.{ 256, 4, 16 }, .f32),
            .init(.{ 1, 8 }, .i32),
            .init(.{ 1, 8, 256 }, .bf16),
        };
        const ir = try decode_moe.FusedMoeGemvGateUpSwiglu.Kernel.emit(allocator, .{ .n_half = 256, .k = 2048, .top_k = 8, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_fused_moe_gemv_gate_up_swiglu", "rocdl.cvt.pk.f32.fp8", "gpu.shuffle xor" });
    }

    // 4. FusedMoeAndSharedDownCombine
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 8, 256 }, .bf16),
            .init(.{ 256, 2048, 256 }, .f8e4m3fn),
            .init(.{ 256, 16, 2 }, .f32),
            .init(.{ 1, 8 }, .i32),
            .init(.{ 1, 8 }, .f32),
            .init(.{ 1, 256 }, .bf16),
            .init(.{ 2048, 256 }, .bf16),
            .init(.{1}, .f32),
            .init(.{ 1, 2048 }, .bf16),
        };
        const ir = try decode_moe.FusedMoeAndSharedDownCombine.Kernel.emit(allocator, .{ .n_out = 2048, .k_in = 256, .s_k_in = 256, .top_k = 8, .rows_per_wave = 2, .waves_per_cta = 4, .wave_size = 32 }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_fused_moe_and_shared_down_combine", "rocdl.cvt.pk.f32.fp8", "rocdl.fdot2.f32.bf16" });
    }

    // 5. FusedMoeFp8Block128 (WMMA prefill, BN=64 & BN=128)
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1024, 2048 }, .bf16),
            .init(.{ 256, 512, 2048 }, .f8e4m3fn),
            .init(.{ 256, 4, 16 }, .f32),
            .init(.{}, .bf16),
            .init(.{}, .f32),
            .init(.{16384}, .i32),
            .init(.{512}, .i32),
            .init(.{1}, .i32),
            .init(.{ 8192, 512 }, .bf16),
        };
        const ir = try fp8_moe.FusedMoeFp8Block128.Kernel.emit(allocator, .{
            .n = 512,
            .k = 2048,
            .num_valid_tokens = 8192,
            .top_k_div = 8,
            .mul_routed_weight = false,
            .has_bias = false,
            .bn = 64,
        }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{
            "gpu.func @fly_fused_moe_fp8_block128_wmma",
            "!fly_rocdl.gfx120x.wmma<16x16x16, (bf16, bf16) -> f32",
            "rocdl.cvt.pk.f32.fp8",
        });
    }

    // 6. FusedDecodeMoeMegakernel (persistent 64-CTA pure-compute MoE megakernel, ZERO P2P)
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 256, 2048 }, .bf16),
            .init(.{ 256, 512, 2048 }, .f8e4m3fn),
            .init(.{ 256, 4, 16 }, .f32),
            .init(.{ 256, 2048, 256 }, .f8e4m3fn),
            .init(.{ 256, 16, 2 }, .f32),
            .init(.{ 512, 2048 }, .bf16),
            .init(.{ 2048, 256 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 1, 4 }, .i32),
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 1, 4 }, .i32),
            .init(.{ 1, 256 }, .f32),
            .init(.{ 1, 8 }, .f32),
            .init(.{ 1, 8 }, .i32),
            .init(.{ 1, 8, 256 }, .bf16),
            .init(.{ 1, 256 }, .bf16),
            .init(.{1}, .f32),
        };
        const ir = try decode_moe.FusedDecodeMoeMegakernel.Kernel.emit(allocator, .{
            .num_experts = 256,
            .top_k = 8,
            .k = 2048,
            .r_n_half = 256,
            .s_n_half = 256,
            .n_out = 2048,
            .interleaved = true,
            .num_ctas = 64,
            .waves_per_cta = 8,
            .wave_size = 32,
        }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{
            "gpu.func @fly_fused_decode_moe_megakernel",
            "llvm.atomicrmw add",
            "rocdl.cvt.pk.f32.fp8",
            "rocdl.fdot2.f32.bf16",
            "rocdl.s.sleep",
        });
    }
}

test "Wave64 (CDNA3 portable FMA) GEMV, HC, and decode MoE megakernel emit verified MLIR without fdot2" {
    const allocator = std.testing.allocator;

    // 1. Bf16Gemv wave64 + portable FMA (no rocdl.fdot2.f32.bf16)
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 4096, 2048 }, .bf16),
            .init(.{ 1, 4096 }, .bf16),
        };
        const ir = try gemv.Bf16Gemv.Kernel.emit(allocator, .{ .n = 4096, .k = 2048, .rows_per_wave = 2, .waves_per_cta = 4, .wave_size = 64, .use_fdot2 = false }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_bf16_gemv", "gpu.shuffle xor", "math.fma" });
        try std.testing.expect(std.mem.indexOf(u8, ir, "rocdl.fdot2.f32.bf16") == null);
    }

    // 2. HcUpGateMix wave64 + sub_width=16 + portable FMA
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 256 }, .bf16),
            .init(.{ 8192, 256 }, .bf16),
            .init(.{ 1, 8192 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
        };
        const ir = try gemv.HcUpGateMix.Kernel.emit(allocator, .{ .hc_count = 4, .d = 2048, .rank = 256, .sub_width = 16, .waves_per_cta = 1, .wave_size = 64, .use_fdot2 = false }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{ "gpu.func @fly_hc_up_gate_mix", "gpu.shuffle xor", "math.fma" });
        try std.testing.expect(std.mem.indexOf(u8, ir, "rocdl.fdot2.f32.bf16") == null);
    }

    // 3. FusedDecodeMoeMegakernel wave64 (4 waves/CTA = 256 threads) + portable FMA
    {
        const shapes = [_]zml.Shape{
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 256, 2048 }, .bf16),
            .init(.{ 256, 512, 2048 }, .f8e4m3fn),
            .init(.{ 256, 4, 16 }, .f32),
            .init(.{ 256, 2048, 256 }, .f8e4m3fn),
            .init(.{ 256, 16, 2 }, .f32),
            .init(.{ 512, 2048 }, .bf16),
            .init(.{ 2048, 256 }, .bf16),
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 1, 4 }, .i32),
            .init(.{ 1, 2048 }, .bf16),
            .init(.{ 1, 4 }, .i32),
            .init(.{ 1, 256 }, .f32),
            .init(.{ 1, 8 }, .f32),
            .init(.{ 1, 8 }, .i32),
            .init(.{ 1, 8, 256 }, .bf16),
            .init(.{ 1, 256 }, .bf16),
            .init(.{1}, .f32),
        };
        const ir = try decode_moe.FusedDecodeMoeMegakernel.Kernel.emit(allocator, .{
            .num_experts = 256,
            .top_k = 8,
            .k = 2048,
            .r_n_half = 256,
            .s_n_half = 256,
            .n_out = 2048,
            .interleaved = true,
            .num_ctas = 64,
            .waves_per_cta = 4,
            .wave_size = 64,
            .use_fdot2 = false,
        }, &shapes);
        defer allocator.free(ir);
        try expectValidIr(ir, &.{
            "gpu.func @fly_fused_decode_moe_megakernel",
            "llvm.atomicrmw add",
            "rocdl.cvt.pk.f32.fp8",
            "math.fma",
        });
        try std.testing.expect(std.mem.indexOf(u8, ir, "rocdl.fdot2.f32.bf16") == null);
    }
}

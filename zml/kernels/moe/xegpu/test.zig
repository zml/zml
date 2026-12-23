//! CPU-only MLIR emission and round-trip verifier unit tests for all Intel XeGPU
//! MoE kernels (runs with `--//platforms:oneapi=false --//platforms:cpu=true`, ZERO GPU).

const std = @import("std");

const api = @import("zml/kernels/moe/api");
const mlir = @import("mlir");
const nn = @import("zml/nn");
const quantization = @import("zml/quantization");
const Quantization = quantization.Quantization;
const zml = @import("zml/core");
const xegpu = @import("zml/kernels/moe/xegpu");

const Shape = zml.Shape;
const Tensor = zml.Tensor;
const xe = zml.kernel.xegpu;
const common = xegpu.common;
const gemm = xegpu.gemm;
const gemv = xegpu.gemv;
const routing_k = xegpu.routing_k;

fn verifyRoundTrip(ir: [:0]const u8) !void {
    const ctx = try xe.newContext();
    defer ctx.deinit();
    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

fn scaleZmlDType(sd: common.ScaleDType) zml.DataType {
    return switch (sd) {
        .none, .f32 => .f32,
        .bf16 => .bf16,
        .e8m0, .e4m3 => .i8,
    };
}

fn scaleShapeFor(mode: common.QuantMode, sd: common.ScaleDType, e: i64, n: i64, k: i64, per_expert: bool) Shape {
    const dt = scaleZmlDType(sd);
    return switch (mode) {
        .none => Shape.init(.{ 1, 1, 1 }, .f32),
        .fp8_per_tensor => Shape.init(.{ if (per_expert) e else 1, 1, 1 }, dt),
        .fp8_per_channel => Shape.init(.{ e, n, 1 }, dt),
        .fp8_block128 => Shape.init(.{ e, @divTrunc(n + 127, 128), @divTrunc(k + 127, 128) }, dt),
        .fp8_block32 => Shape.init(.{ e, @divTrunc(n + 31, 32), @divTrunc(k + 31, 32) }, dt),
        .mxfp8, .mxfp4 => Shape.init(.{ e, n, @divExact(k, 32) }, dt),
        .nvfp4 => Shape.init(.{ e, n, @divExact(k, 16) }, dt),
    };
}

test "ArgsortTiles emits verified MLIR for small, medium, and >2048 expert counts" {
    const allocator = std.testing.allocator;
    const cases = [_]struct { routes: i64, experts: i64, bm: i64 }{
        .{ .routes = 16, .experts = 8, .bm = 8 },
        .{ .routes = 272, .experts = 256, .bm = 16 },
        .{ .routes = 1024, .experts = 4096, .bm = 32 },
    };
    for (cases) |c| {
        const max_tiles = routing_k.ArgsortTiles.maxTiles(c.routes, c.experts, c.bm);
        const shapes = [_]Shape{
            Shape.init(.{c.routes}, .i32),
            Shape.init(.{c.routes}, .f32),
            Shape.init(.{c.routes}, .i32),
            Shape.init(.{c.routes}, .i32),
            Shape.init(.{c.routes}, .f32),
            Shape.init(.{ max_tiles, 4 }, .i32),
            Shape.init(.{2}, .i32),
        };
        const ir = try routing_k.ArgsortTiles.Kernel.emit(allocator, .{
            .num_routes = c.routes,
            .num_experts = c.experts,
            .tile_m = c.bm,
            .max_tiles = max_tiles,
        }, &shapes);
        defer allocator.free(ir);
        try verifyRoundTrip(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "memref.atomic_rmw") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.barrier") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.shuffle") != null);
    }
}

test "GatherActivations emits verified MLIR for bf16, f16, and f32" {
    const allocator = std.testing.allocator;
    for ([_]zml.DataType{ .bf16, .f16, .f32 }) |dt| {
        const shapes = [_]Shape{
            Shape.init(.{ 34, 256 }, dt),
            Shape.init(.{102}, .i32),
            Shape.init(.{2}, .i32),
            Shape.init(.{ 102, 256 }, dt),
        };
        const ir = try routing_k.GatherActivations.Kernel.emit(allocator, .{
            .num_routes = 102,
            .topk = 3,
            .hidden_size = 256,
            .dtype = xe.from(dt),
        }, &shapes);
        defer allocator.free(ir);
        try verifyRoundTrip(ir);
    }
}

test "Activate emits verified MLIR for all 9 activations, placements, and sorted/unsorted modes" {
    const allocator = std.testing.allocator;
    const activations = [_]api.Activation{
        .{ .swiglu = .{} },
        .{ .swiglu = .{ .limit = 0.25 } },
        .{ .swiglu = .{ .bias = 1.0 } },
        .{ .swiglu = .{ .limit = 7.0, .bias = 1.0 } },
        .{ .swiglu_step = .{} },
        .{ .swiglu_step = .{ .limit = 0.25 } },
        .{ .capped_swiglu = .{ .gate_cap = 4.0, .up_cap = 25.0 } },
        .geglu,
        .geglu_tanh,
        .silu,
        .gelu,
        .relu,
        .{ .relu2 = .{} },
        .{ .relu2 = .{ .clamp = 16.0 } },
    };

    for (activations) |act| {
        const div = act.widthDivisor();
        for ([_]zml.DataType{ .bf16, .f16 }) |dt| {
            for ([_]bool{ false, true }) |is_sorted| {
                for ([_]bool{ false, true }) |weight_before_down| {
                    for ([_]zml.DataType{ dt, .f32 }) |out_dt| {
                        const guard_len: i64 = if (is_sorted) 2 else 34;
                        const shapes = [_]Shape{
                            Shape.init(.{ 34, 128 * div }, dt),
                            Shape.init(.{34}, .f32),
                            Shape.init(.{guard_len}, .i32),
                            Shape.init(.{ 34, 128 }, out_dt),
                        };
                        const ir = try routing_k.Activate.Kernel.emit(allocator, .{
                            .num_routes = 34,
                            .num_experts = 8,
                            .intermediate = 128,
                            .dtype = xe.from(dt),
                            .out_dtype = xe.from(out_dt),
                            .activation = act,
                            .weight_before_down = weight_before_down,
                            .is_sorted = is_sorted,
                        }, &shapes);
                        defer allocator.free(ir);
                        try verifyRoundTrip(ir);
                    }
                }
            }
        }
    }
}

test "ReduceTopK emits verified MLIR for plain and fused per_route_after_down RMSNorm modes" {
    const allocator = std.testing.allocator;
    const norm_cases = [_]struct { mode: common.NormMode, eps: f32, scale_shape: Shape }{
        .{ .mode = .none, .eps = 0.0, .scale_shape = Shape.init(.{ 1, 1 }, .f32) },
        .{ .mode = .rms_unscaled, .eps = 1e-2, .scale_shape = Shape.init(.{ 1, 1 }, .f32) },
        .{ .mode = .rms_shared, .eps = 1e-2, .scale_shape = Shape.init(.{ 1, 256 }, .f32) },
        .{ .mode = .rms_per_expert, .eps = 1e-2, .scale_shape = Shape.init(.{ 8, 256 }, .f32) },
        .{ .mode = .rms_per_expert, .eps = 0.0, .scale_shape = Shape.init(.{ 8, 256 }, .f32) },
    };

    for (norm_cases) |nc| {
        for ([_]bool{ false, true }) |is_sorted| {
            for ([_]zml.DataType{ .bf16, .f16 }) |dt| {
                const shapes = [_]Shape{
                    Shape.init(.{ 34, 256 }, dt),
                    Shape.init(.{34}, .i32),
                    Shape.init(.{34}, .i32),
                    Shape.init(.{34}, .f32),
                    nc.scale_shape,
                    Shape.init(.{ 17, 256 }, dt),
                };
                const ir = try routing_k.ReduceTopK.Kernel.emit(allocator, .{
                    .num_tokens = 17,
                    .topk = 2,
                    .num_experts = 8,
                    .hidden_size = 256,
                    .dtype = xe.from(dt),
                    .weight_after_down = true,
                    .is_sorted = is_sorted,
                    .norm_mode = nc.mode,
                    .norm_eps = nc.eps,
                }, &shapes);
                defer allocator.free(ir);
                try verifyRoundTrip(ir);
                if (nc.mode != .none) {
                    try std.testing.expect(std.mem.indexOf(u8, ir, "math.rsqrt") != null);
                    try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.barrier") != null);
                }
            }
        }
    }
}

test "GroupedGemmDpas emits verified MLIR across all 8 quantization schemes, tile sizes, biases, and global scales" {
    const allocator = std.testing.allocator;

    const SchemeCase = struct {
        mode: common.QuantMode,
        sd: common.ScaleDType,
        per_expert: bool = true,
        gs: common.GlobalScaleMode = .none,
        act_scale: common.ActScaleMode = .none,
        bias: common.BiasMode = .none,
        act_dt: zml.DataType = .bf16,
        n: i64 = 256,
        k: i64 = 256,
        bm: i64 = 16,
        expect_2d_transpose: bool = true,
    };

    const cases = [_]SchemeCase{
        // Unquantized BF16 & F16 across BM = 8, 16, 32 + per-expert & shared biases.
        .{ .mode = .none, .sd = .none, .act_dt = .bf16, .bm = 8 },
        .{ .mode = .none, .sd = .none, .act_dt = .bf16, .bm = 16, .bias = .per_expert },
        .{ .mode = .none, .sd = .none, .act_dt = .bf16, .bm = 32, .bias = .shared },
        .{ .mode = .none, .sd = .none, .act_dt = .f16, .bm = 16, .bias = .per_expert },
        // FP8 per-tensor (scalar & per-expert), per-channel, block128 (f32 & bf16), block32 (f32, bf16, e8m0).
        .{ .mode = .fp8_per_tensor, .sd = .f32, .per_expert = false, .bm = 16 },
        .{ .mode = .fp8_per_tensor, .sd = .f32, .per_expert = true, .act_scale = .per_row, .bm = 16, .bias = .per_expert },
        .{ .mode = .fp8_per_channel, .sd = .f32, .act_scale = .per_row, .bm = 16, .act_dt = .f16 },
        .{ .mode = .fp8_block128, .sd = .f32, .bm = 16 },
        .{ .mode = .fp8_block128, .sd = .f32, .act_scale = .block128, .bm = 16 },
        .{ .mode = .fp8_block128, .sd = .bf16, .act_scale = .block128, .bm = 32, .bias = .per_expert },
        .{ .mode = .fp8_block32, .sd = .f32, .bm = 16 },
        .{ .mode = .fp8_block32, .sd = .bf16, .bm = 8 },
        .{ .mode = .fp8_block32, .sd = .e8m0, .bm = 16 },
        // MXFP8, MXFP4, NVFP4 (with per-expert and gate/up pair global scales).
        .{ .mode = .mxfp8, .sd = .e8m0, .bm = 16 },
        .{ .mode = .mxfp8, .sd = .e8m0, .bm = 32, .act_dt = .f16 },
        .{ .mode = .mxfp4, .sd = .e8m0, .bm = 8 },
        .{ .mode = .mxfp4, .sd = .e8m0, .bm = 16, .bias = .per_expert },
        .{ .mode = .mxfp4, .sd = .e8m0, .bm = 32, .act_dt = .f16 },
        .{ .mode = .nvfp4, .sd = .e4m3, .gs = .per_expert, .bm = 16 },
        .{ .mode = .nvfp4, .sd = .e4m3, .gs = .per_expert_pair, .bm = 32, .act_dt = .f16 },
        // Narrow / non-64B-pitch fallback shapes (still XMX DPAS, scalar memref weight loads!).
        .{ .mode = .none, .sd = .none, .n = 32, .k = 16, .bm = 8, .expect_2d_transpose = false },
        .{ .mode = .fp8_block128, .sd = .f32, .act_scale = .block128, .n = 64, .k = 128, .bm = 8, .expect_2d_transpose = false },
        .{ .mode = .fp8_block32, .sd = .e8m0, .n = 64, .k = 32, .bm = 8, .expect_2d_transpose = false },
        .{ .mode = .nvfp4, .sd = .e4m3, .gs = .per_expert, .n = 80, .k = 80, .bm = 8, .expect_2d_transpose = false },
    };

    const e: i64 = 8;
    const routes: i64 = 64;
    for (cases) |c| {
        const max_tiles = routing_k.ArgsortTiles.maxTiles(routes, e, c.bm);
        const w_cols = @divExact(c.k, c.mode.weightsPerDword());
        const act_scale_shape: Shape = switch (c.act_scale) {
            .none => Shape.init(.{ 1, 1 }, .f32),
            .per_row => Shape.init(.{ routes, 1 }, .f32),
            .block128 => Shape.init(.{ routes, @divExact(c.k, 128) }, .f32),
        };
        const gs_shape: Shape = switch (c.gs) {
            .none => Shape.init(.{ 1, 1 }, .f32),
            .per_expert => Shape.init(.{ e, 1 }, .f32),
            .per_expert_pair => Shape.init(.{ e, 2 }, .f32),
        };
        const bias_shape: Shape = switch (c.bias) {
            .none => Shape.init(.{ 1, 1 }, .f32),
            .per_expert => Shape.init(.{ e, c.n }, .f32),
            .shared => Shape.init(.{ 1, c.n }, .f32),
        };
        const shapes = [_]Shape{
            Shape.init(.{ routes, c.k }, c.act_dt),
            act_scale_shape,
            Shape.init(.{ e, c.n, w_cols }, .i32),
            scaleShapeFor(c.mode, c.sd, e, c.n, c.k, c.per_expert),
            gs_shape,
            bias_shape,
            Shape.init(.{ max_tiles, 4 }, .i32),
            Shape.init(.{ routes, c.n }, c.act_dt),
        };
        const ir = try gemm.GroupedGemmDpas.Kernel.emit(allocator, .{
            .num_routes = routes,
            .num_experts = e,
            .n = c.n,
            .k = c.k,
            .act_dtype = xe.from(c.act_dt),
            .quant_mode = c.mode,
            .scale_dtype = c.sd,
            .scale_per_expert = c.per_expert,
            .global_scale_mode = c.gs,
            .act_scale_mode = c.act_scale,
            .bias_mode = c.bias,
            .bm = c.bm,
        }, &shapes);
        defer allocator.free(ir);
        try verifyRoundTrip(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
        if (c.expect_2d_transpose) {
            try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.load_nd") != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "transpose = array<i64: 1, 0>") != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.store_nd") != null);
        }
    }
}

test "DecodeGemv emits verified MLIR across all 8 quantization schemes, dtypes, biases, and unaligned widths" {
    const allocator = std.testing.allocator;

    const Case = struct {
        mode: common.QuantMode,
        sd: common.ScaleDType,
        per_expert: bool = true,
        gs: common.GlobalScaleMode = .none,
        act_scale: common.ActScaleMode = .none,
        bias: common.BiasMode = .none,
        act_dt: zml.DataType = .bf16,
        n: i64 = 256,
        k: i64 = 128,
        is_gate_up: bool = true,
        packed_w: bool = true,
    };

    const cases = [_]Case{
        .{ .mode = .none, .sd = .none, .act_dt = .bf16, .bias = .per_expert },
        .{ .mode = .none, .sd = .none, .act_dt = .f16, .is_gate_up = false },
        .{ .mode = .none, .sd = .none, .act_dt = .f32, .packed_w = false, .bias = .shared },
        .{ .mode = .none, .sd = .none, .act_dt = .bf16, .n = 68, .k = 132, .packed_w = true },
        .{ .mode = .fp8_per_tensor, .sd = .f32, .per_expert = false },
        .{ .mode = .fp8_per_tensor, .sd = .f32, .per_expert = true, .act_scale = .per_row, .is_gate_up = false },
        .{ .mode = .fp8_per_channel, .sd = .f32, .act_scale = .per_row, .bias = .per_expert },
        .{ .mode = .fp8_block128, .sd = .f32 },
        .{ .mode = .fp8_block128, .sd = .f32, .act_scale = .block128 },
        .{ .mode = .fp8_block128, .sd = .bf16, .act_scale = .block128, .is_gate_up = false },
        .{ .mode = .fp8_block128, .sd = .f32, .act_scale = .block128, .packed_w = false },
        .{ .mode = .fp8_block32, .sd = .f32 },
        .{ .mode = .fp8_block32, .sd = .bf16 },
        .{ .mode = .fp8_block32, .sd = .e8m0 },
        .{ .mode = .mxfp8, .sd = .e8m0 },
        .{ .mode = .mxfp4, .sd = .e8m0, .bias = .per_expert },
        .{ .mode = .nvfp4, .sd = .e4m3, .gs = .per_expert },
        .{ .mode = .nvfp4, .sd = .e4m3, .gs = .per_expert_pair, .n = 160, .k = 80 },
        // Non-4-aligned FP8 scalar fallback.
        .{ .mode = .fp8_per_channel, .sd = .f32, .act_scale = .per_row, .n = 32, .k = 18, .packed_w = false },
    };

    const e: i64 = 8;
    const tokens: i64 = 2;
    const topk: i64 = 4;
    const routes = tokens * topk;

    for (cases) |c| {
        const x_rows = if (c.is_gate_up) tokens else routes;
        const act_scale_shape: Shape = switch (c.act_scale) {
            .none => Shape.init(.{ 1, 1 }, .f32),
            .per_row => Shape.init(.{ x_rows, 1 }, .f32),
            .block128 => Shape.init(.{ x_rows, @divExact(c.k, 128) }, .f32),
        };
        const w_shape: Shape = if (c.packed_w)
            Shape.init(.{ e, c.n, @divExact(c.k, c.mode.weightsPerDword()) }, .i32)
        else if (c.mode == .none)
            Shape.init(.{ e, c.n, c.k }, c.act_dt)
        else
            Shape.init(.{ e, c.n, c.k }, .i8);
        const gs_shape: Shape = switch (c.gs) {
            .none => Shape.init(.{ 1, 1 }, .f32),
            .per_expert => Shape.init(.{ e, 1 }, .f32),
            .per_expert_pair => Shape.init(.{ e, 2 }, .f32),
        };
        const bias_shape: Shape = switch (c.bias) {
            .none => Shape.init(.{ 1, 1 }, .f32),
            .per_expert => Shape.init(.{ e, c.n }, .f32),
            .shared => Shape.init(.{ 1, c.n }, .f32),
        };
        const shapes = [_]Shape{
            Shape.init(.{ x_rows, c.k }, c.act_dt),
            act_scale_shape,
            w_shape,
            scaleShapeFor(c.mode, c.sd, e, c.n, c.k, c.per_expert),
            gs_shape,
            bias_shape,
            Shape.init(.{routes}, .i32),
            Shape.init(.{ routes, c.n }, c.act_dt),
        };
        const ir = try gemv.DecodeGemv.Kernel.emit(allocator, .{
            .num_routes = routes,
            .topk = topk,
            .num_experts = e,
            .n = c.n,
            .k = c.k,
            .act_dtype = xe.from(c.act_dt),
            .quant_mode = c.mode,
            .scale_dtype = c.sd,
            .scale_per_expert = c.per_expert,
            .global_scale_mode = c.gs,
            .act_scale_mode = c.act_scale,
            .bias_mode = c.bias,
            .is_gate_up = c.is_gate_up,
            .packed_w_i32 = c.packed_w,
        }, &shapes);
        defer allocator.free(ir);
        try verifyRoundTrip(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.shuffle") != null);
    }
}

fn makeLinearForTrace(
    e: i64,
    n: i64,
    k: i64,
    act_dt: zml.DataType,
    scheme: ?Quantization.Scheme,
    scale_dt: ?zml.DataType,
    packed_fp4: bool,
    with_bias: bool,
    shared_bias: bool,
    scalar_per_tensor: bool,
    pair_gscale: bool,
    with_input_scale: bool,
) nn.Linear {
    const bias: ?Tensor = if (with_bias)
        (if (shared_bias) Tensor.zeroes(Shape.init(.{n}, act_dt)) else Tensor.zeroes(Shape.init(.{ e, n }, act_dt)))
    else
        null;

    const s = scheme orelse return .{
        .weight = Tensor.zeroes(Shape.init(.{ .expert = e, .out = n, .in = k }, act_dt)),
        .tag = Shape.toTag(.in),
        .bias = bias,
    };

    const weight: Tensor = switch (s) {
        .mxfp4, .nvfp4 => if (packed_fp4)
            Tensor.zeroes(Shape.init(.{ .expert = e, .out = n, .in = @divExact(k, 2) }, .u8))
        else
            Tensor.zeroes(Shape.init(.{ .expert = e, .out = n, .in = k }, .f4e2m1)),
        else => Tensor.zeroes(Shape.init(.{ .expert = e, .out = n, .in = k }, .f8e4m3fn)),
    };

    const scales: Tensor = switch (s) {
        .fp8_per_tensor => if (scalar_per_tensor)
            Tensor.zeroes(Shape.init(.{ 1, 1, 1 }, scale_dt orelse .f32))
        else
            Tensor.zeroes(Shape.init(.{ e, 1, 1 }, scale_dt orelse .f32)),
        .fp8_per_channel => Tensor.zeroes(Shape.init(.{ e, n, 1 }, scale_dt orelse .f32)),
        .fp8_block128 => Tensor.zeroes(Shape.init(.{ e, @divTrunc(n + 127, 128), @divTrunc(k + 127, 128) }, scale_dt orelse .f32)),
        .fp8_block32 => Tensor.zeroes(Shape.init(.{ e, @divTrunc(n + 31, 32), @divTrunc(k + 31, 32) }, scale_dt orelse .f32)),
        .mxfp8, .mxfp4 => Tensor.zeroes(Shape.init(.{ e, n, @divExact(k, 32) }, scale_dt orelse .f8e8m0)),
        .nvfp4 => Tensor.zeroes(Shape.init(.{ e, n, @divExact(k, 16) }, scale_dt orelse .f8e4m3fn)),
    };

    const gscale: ?Quantization.GlobalScale = if (s == .nvfp4) .{
        .value = if (pair_gscale)
            Tensor.zeroes(Shape.init(.{ e, 2 }, .f32)).addConstant(1.0)
        else
            Tensor.zeroes(Shape.init(.{e}, .f32)).addConstant(1.0),
        .operation = .divide,
    } else null;

    const iscale: ?Quantization.GlobalScale = if (with_input_scale) .{
        .value = Tensor.scalar(1.0, .f32),
        .operation = .multiply,
    } else null;

    return .{
        .weight = weight,
        .tag = Shape.toTag(.in),
        .bias = bias,
        .quantization = .{
            .scheme = s,
            .scales = scales,
            .global_scale = gscale,
            .input_scale = iscale,
        },
    };
}

test "xegpu.fusedExperts traces full pipeline on CPU across all schemes, activations, norms, decode, prefill, and chunking" {
    const platform = zml.testing.env();

    var comp = zml.Compiler.init(std.testing.allocator, std.testing.io, platform, .{});
    defer comp.deinit();
    comp.activate();
    defer comp.deactivate();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = comp.pushBlock(block);
    defer scope.pop();

    const TraceCase = struct {
        tokens: i64 = 17,
        topk: i64 = 2,
        experts: i64 = 8,
        d: i64 = 256,
        inter: i64 = 128,
        act_dt: zml.DataType = .bf16,
        scheme: ?Quantization.Scheme = null,
        scale_dt: ?zml.DataType = null,
        packed_fp4: bool = false,
        activation: api.Activation = .{ .swiglu = .{} },
        placement: api.RoutingWeightPlacement = .after_down,
        quantize_input: bool = false,
        bias: bool = false,
        shared_bias: bool = false,
        scalar_per_tensor: bool = false,
        pair_gscale: bool = false,
        with_input_scale: bool = false,
        norm: enum { none, unscaled, shared, per_expert, eps_zero } = .none,
        sharded_experts: bool = false,
    };

    const cases = [_]TraceCase{
        // Decode fast path (T=1, T=4) across BF16, F16, F32, unaligned widths, and all quant schemes.
        .{ .tokens = 1, .topk = 2, .act_dt = .bf16, .bias = true },
        .{ .tokens = 1, .topk = 4, .act_dt = .f16, .activation = .{ .relu2 = .{ .clamp = 16.0 } } },
        .{ .tokens = 2, .topk = 2, .act_dt = .f32, .d = 132, .inter = 68, .bias = true, .shared_bias = true },
        .{ .tokens = 4, .topk = 2, .scheme = .fp8_per_tensor, .scalar_per_tensor = true, .quantize_input = true, .with_input_scale = true },
        .{ .tokens = 1, .topk = 4, .scheme = .fp8_per_channel, .activation = .{ .capped_swiglu = .{ .gate_cap = 4.0, .up_cap = 25.0 } } },
        .{ .tokens = 1, .topk = 4, .scheme = .fp8_block128, .scale_dt = .bf16, .quantize_input = true },
        .{ .tokens = 1, .topk = 4, .scheme = .fp8_block32, .scale_dt = .f8e8m0, .quantize_input = true },
        .{ .tokens = 1, .topk = 4, .scheme = .mxfp8, .quantize_input = true },
        .{ .tokens = 1, .topk = 4, .scheme = .mxfp4, .packed_fp4 = true, .activation = .{ .relu2 = .{ .clamp = 0.5 } } },
        .{ .tokens = 1, .topk = 4, .scheme = .nvfp4, .packed_fp4 = false, .pair_gscale = true, .with_input_scale = true, .quantize_input = true },
        // Prefill DPAS paths: BM=8 (T=17,k=2), BM=16 (T=34,k=3), BM=32 (T=128,k=4).
        .{ .tokens = 17, .topk = 2, .act_dt = .bf16, .sharded_experts = true, .bias = true },
        .{ .tokens = 34, .topk = 3, .act_dt = .f16, .placement = .before_down, .activation = .{ .swiglu = .{ .limit = 7.0, .bias = 1.0 } } },
        .{ .tokens = 128, .topk = 4, .scheme = .fp8_per_tensor, .activation = .geglu_tanh, .quantize_input = true },
        .{ .tokens = 34, .topk = 3, .scheme = .fp8_per_channel, .activation = .{ .swiglu_step = .{ .limit = 0.25 } }, .quantize_input = true },
        .{ .tokens = 34, .topk = 3, .scheme = .fp8_block128, .scale_dt = .f32, .activation = .{ .relu2 = .{ .clamp = 16.0 } }, .quantize_input = true },
        .{ .tokens = 34, .topk = 3, .scheme = .fp8_block128, .scale_dt = .bf16, .activation = .silu },
        .{ .tokens = 34, .topk = 3, .scheme = .fp8_block32, .scale_dt = .bf16, .activation = .gelu },
        .{ .tokens = 34, .topk = 3, .scheme = .fp8_block32, .scale_dt = .f8e8m0, .activation = .relu },
        .{ .tokens = 34, .topk = 3, .scheme = .mxfp8, .quantize_input = true, .sharded_experts = true },
        .{ .tokens = 34, .topk = 3, .scheme = .mxfp4, .packed_fp4 = false, .activation = .{ .relu2 = .{ .clamp = 0.5 } } },
        .{ .tokens = 128, .topk = 4, .scheme = .mxfp4, .packed_fp4 = true, .placement = .before_down },
        .{ .tokens = 34, .topk = 3, .scheme = .nvfp4, .packed_fp4 = true, .with_input_scale = true, .quantize_input = true },
        .{ .tokens = 17, .topk = 2, .d = 160, .inter = 80, .scheme = .nvfp4, .packed_fp4 = true },
        // Fused per_route_after_down RMSNorm across all 3 scale modes + eps=0 (both decode and prefill).
        .{ .tokens = 1, .topk = 3, .norm = .unscaled, .sharded_experts = true },
        .{ .tokens = 17, .topk = 2, .norm = .shared, .activation = .{ .relu2 = .{} } },
        .{ .tokens = 17, .topk = 2, .norm = .per_expert, .scheme = .mxfp8, .sharded_experts = true },
        .{ .tokens = 17, .topk = 2, .norm = .eps_zero, .scheme = .mxfp4, .sharded_experts = true },
        // Large prefill exercising > 4096 route chunking (T=600, topk=8 -> 4800 routes -> 2 chunks).
        .{ .tokens = 600, .topk = 8, .experts = 16, .d = 128, .inter = 128, .scheme = .fp8_block128 },
    };

    for (cases) |c| {
        const input = Tensor.zeroes(Shape.init(.{ .t = c.tokens, .d = c.d }, c.act_dt));
        const ids = Tensor.zeroes(Shape.init(.{ .t = c.tokens, .topk = c.topk }, .i32));
        const weights = Tensor.zeroes(Shape.init(.{ .t = c.tokens, .topk = c.topk }, .f32)).addConstant(0.5);

        const gu_n = c.inter * c.activation.widthDivisor();
        const gate_up = makeLinearForTrace(
            c.experts,
            gu_n,
            c.d,
            c.act_dt,
            c.scheme,
            c.scale_dt,
            c.packed_fp4,
            c.bias,
            c.shared_bias,
            c.scalar_per_tensor,
            c.pair_gscale,
            c.with_input_scale,
        );
        const down = makeLinearForTrace(
            c.experts,
            c.d,
            c.inter,
            c.act_dt,
            c.scheme,
            c.scale_dt,
            c.packed_fp4,
            c.bias,
            c.shared_bias,
            c.scalar_per_tensor,
            false,
            c.with_input_scale,
        );

        const norm_opt: ?api.Norm = switch (c.norm) {
            .none => null,
            .unscaled => .{ .rms = .{ .eps = 1e-2, .scale = null } },
            .shared => .{ .rms = .{ .eps = 1e-2, .scale = Tensor.zeroes(Shape.init(.{ .d = c.d }, .f32)).addConstant(1.0) } },
            .per_expert => .{ .rms = .{ .eps = 1e-2, .scale = Tensor.zeroes(Shape.init(.{ .expert = c.experts, .d = c.d }, .f32)).addConstant(1.0) } },
            .eps_zero => .{ .rms = .{ .eps = 0.0, .scale = Tensor.zeroes(Shape.init(.{ .expert = c.experts, .d = c.d }, .f32)).addConstant(1.0) } },
        };

        const routing: api.LocalRouting = .{
            .ids = ids,
            .weights = weights,
            .global_num_experts = @intCast(if (c.sharded_experts) c.experts * 2 else c.experts),
            .local_num_experts = @intCast(c.experts),
            .expert_start = if (c.sharded_experts) Tensor.scalar(c.experts, .i32) else null,
        };

        const opts: api.Options = .{
            .activation = c.activation,
            .quantize_input = c.quantize_input,
            .routing_weight_placement = c.placement,
            .normalize = .{ .per_route_after_down = norm_opt },
        };

        try std.testing.expect(xegpu.isSupported(c.act_dt, gate_up, down, opts));
        const out = xegpu.fusedExperts(input, routing, gate_up, down, opts);
        try zml.testing.expectEqualShapes(Shape.init(.{ .t = c.tokens, .d = c.d }, c.act_dt), out.shape());
        try std.testing.expect(out.value().owner().?.verify());
    }
}

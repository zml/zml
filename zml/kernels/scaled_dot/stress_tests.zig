const std = @import("std");

const zml = @import("zml");
const scaled_dot = @import("zml/kernels/scaled_dot");
const DataType = zml.DataType;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

/// On-device FP8-quantized BF16 reference (simulates online blockwise FP8 LHS quantization
/// + blockwise RHS dequantization -> f32 dot) for large stress shapes where host FP64
/// simulation would exceed the 2-minute test budget.
fn deviceReference(
    lhs: Tensor,
    rhs: Tensor,
    rhs_scale: Tensor,
    bk: i64,
    out_dtype: DataType,
) Tensor {
    const m = lhs.dim(0);
    const k = lhs.dim(1);
    const n = rhs.dim(0);
    const k_blocks = @divExact(k, bk);

    const lhs_blk = lhs.reshape(.{ m, k_blocks, bk }).convert(.f32);
    const absmax = lhs_blk.abs().max(-1);
    const raw_scale = absmax.scale(1.0 / 448.0);
    const min_scale = Tensor.scalar(1e-30, .f32).broadcast(raw_scale.shape(), &.{});
    const safe_scale = raw_scale.maximum(min_scale).broadcast(lhs_blk.shape(), &.{ 0, 1, 2 });
    const raw_scale_b = raw_scale.broadcast(lhs_blk.shape(), &.{ 0, 1, 2 });
    const lhs_q = lhs_blk.div(safe_scale).clamp(Tensor.scalar(-448.0, .f32), Tensor.scalar(448.0, .f32)).convert(.f8e4m3fn);
    const lhs_deq = lhs_q.convert(.f32).mul(raw_scale_b).reshape(.{ m, k }).convert(.bf16);

    const rs_broad = rhs_scale.stutter1d(1, @intCast(bk)).reshape(.{ n, k });
    const rhs_deq = rhs.convert(.f32).mul(rs_broad).convert(.bf16);
    const dot_f32 = lhs_deq.dotGeneralWithDType(rhs_deq, &.{1}, &.{1}, &.{}, &.{}, .f32);
    return dot_f32.convert(out_dtype);
}

const Metrics = struct {
    close_fraction: Tensor,
    max_abs_err: Tensor,
    finite_fraction: Tensor,
};

fn deviceMetrics(expected: Tensor, actual: Tensor, atol: f32, rtol: f32) Metrics {
    const exp_f = expected.convert(.f32);
    const act_f = actual.convert(.f32);
    const diff = exp_f.sub(act_f).abs();
    const tol = exp_f.abs().scale(rtol).addConstant(atol);
    const is_close = diff.cmp(.LE, tol).convert(.f32);
    const both_finite = exp_f.isFinite().convert(.f32).mul(act_f.isFinite().convert(.f32));
    return .{
        .close_fraction = is_close.mean(0).mean(1).reshape(.{1}),
        .max_abs_err = diff.max(0).max(1).reshape(.{1}),
        .finite_fraction = both_finite.mean(0).mean(1).reshape(.{1}),
    };
}

fn generateInputs(m: i64, n: i64, k: i64, bk: i64) struct { lhs: Tensor, rhs: Tensor, rhs_scale: Tensor } {
    const k_blocks = @divExact(k, bk);
    const lhs_idx = Tensor.arange(.{ .end = m * k }, .i32).remainder(Tensor.scalar(19, .i32)).addConstant(-9);
    const lhs = lhs_idx.convert(.f32).scale(1.0 / 16.0).reshape(.{ m, k }).convert(.bf16);

    const rhs_idx = Tensor.arange(.{ .end = n * k }, .i32).remainder(Tensor.scalar(15, .i32)).addConstant(-7);
    const rhs = rhs_idx.convert(.f32).scale(1.0 / 8.0).reshape(.{ n, k }).convert(.f8e4m3fn);

    const rs_idx = Tensor.arange(.{ .end = n * k_blocks }, .i32).remainder(Tensor.scalar(5, .i32)).addConstant(1);
    const rs = rs_idx.convert(.f32).scale(0.25).reshape(.{ n, k_blocks });
    return .{ .lhs = lhs, .rhs = rhs, .rhs_scale = rs };
}

test "Stress: DeepSeek-V4.1-Flash heavy prefill shapes M=1024..8192 (18432x7168, 8192x8192, 7168x2048)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct { m: i64, n: i64, k: i64, bk: i64, out_dt: DataType, impl: scaled_dot.ImplMode };
    const cases = [_]Case{
        .{ .m = 1024, .n = 18432, .k = 7168, .bk = 256, .out_dt = .bf16, .impl = .tpu_matmul },
        .{ .m = 4096, .n = 8192, .k = 8192, .bk = 512, .out_dt = .bf16, .impl = .tpu_matmul },
        .{ .m = 4096, .n = 8192, .k = 8192, .bk = 512, .out_dt = .bf16, .impl = .dual_mxu },
        .{ .m = 8192, .n = 7168, .k = 2048, .bk = 256, .out_dt = .f32, .impl = .auto },
    };

    for (cases) |c| {
        const Fns = struct {
            fn runBoth(case: Case) Metrics {
                const inp = generateInputs(case.m, case.n, case.k, case.bk);
                const expected = deviceReference(inp.lhs, inp.rhs, inp.rhs_scale, case.bk, case.out_dt);
                const actual = scaled_dot.blockwiseScaledDot(inp.lhs, inp.rhs, null, inp.rhs_scale, .{
                    .block_k = case.bk,
                    .out_dtype = case.out_dt,
                    .rhs_scale_layout = .nk_blocks,
                    .impl = case.impl,
                });
                return deviceMetrics(expected, actual, 0.5, 0.04);
            }
        };

        const exe = try zml.module.compile(a, io, Fns.runBoth, .{c}, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var res: struct { close_fraction: zml.Buffer, max_abs_err: zml.Buffer, finite_fraction: zml.Buffer } = undefined;
        runner.run(io, .{}, .{&res}, .{ .wait = true });
        defer res.close_fraction.deinit();
        defer res.max_abs_err.deinit();
        defer res.finite_fraction.deinit();

        const cf = try res.close_fraction.getValue([1]f32, io);
        const mae = try res.max_abs_err.getValue([1]f32, io);
        const ff = try res.finite_fraction.getValue([1]f32, io);
        try std.testing.expectEqual(@as(f32, 1.0), ff[0]);
        try std.testing.expect(cf[0] >= 0.999);
        try std.testing.expect(mae[0] < 2.0);
    }
}

test "Stress: 4-device sdy.manual_computation TP and DP (TPU_VISIBLE_CHIPS=2,3)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu or platform.devices.len < 4) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const mesh = zml.testing.tpMesh();

    // 1. TP over N (N = 2048 -> 512 per device)
    {
        const m: i64 = 512;
        const n: i64 = 2048;
        const k: i64 = 2048;
        const bk: i64 = 256;
        const k_blocks = @divExact(k, bk);

        const Fns = struct {
            fn localTp(in: struct { x: Tensor, w: Tensor, ws: Tensor }, _: Shape) Tensor {
                return scaled_dot.blockwiseScaledDot(in.x, in.w, null, in.ws, .{
                    .block_k = 256,
                    .out_dtype = .bf16,
                    .rhs_scale_layout = .nk_blocks,
                });
            }
            fn forward(m_: *const zml.Mesh) struct { expected: Tensor, actual: Tensor } {
                const inp = generateInputs(m, n, k, bk);
                const x_t = inp.lhs.withTags(.{ .m, .k }).withPartitioning(m_, .{});
                const w_t = inp.rhs.withTags(.{ .n, .k }).withPartitioning(m_, .{ .n = .model });
                const ws_t = inp.rhs_scale.withTags(.{ .n, .kb }).withPartitioning(m_, .{ .n = .model });

                const expected = deviceReference(inp.lhs, inp.rhs, inp.rhs_scale, bk, .bf16);
                const actual = zml.ops.manualComputation(localTp, .{ .x = x_t, .w = w_t, .ws = ws_t }, Shape.init(.{ .m = m, .n = n }, .bf16), m_, .{
                    .in_specs = .{
                        .x = .replicated,
                        .w = .parse(.{ .n = .model }),
                        .ws = .parse(.{ .n = .model }),
                    },
                    .out_specs = .parse(.{ .n = .model }),
                });
                _ = k_blocks;
                return .{ .expected = expected, .actual = actual };
            }
        };

        const exe = try platform.compileFn(a, io, Fns.forward, .{mesh}, .{ .meshes = &.{mesh} });
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var res: struct { expected: zml.Buffer, actual: zml.Buffer } = undefined;
        runner.run(io, .{}, .{&res}, .{ .wait = true });
        defer res.expected.deinit();
        defer res.actual.deinit();

        try zml.testing.expectClose(io, res.expected, res.actual, .{
            .absolute_tolerance = 0.5,
            .relative_tolerance = 0.04,
            .minimum_close_fraction = 0.999,
        });
    }

    // 2. DP over M (M = 1024 -> 256 per device)
    {
        const m: i64 = 1024;
        const n: i64 = 1024;
        const k: i64 = 2048;
        const bk: i64 = 512;

        const Fns = struct {
            fn localDp(in: struct { x: Tensor, w: Tensor, ws: Tensor }, _: Shape) Tensor {
                return scaled_dot.blockwiseScaledDot(in.x, in.w, null, in.ws, .{
                    .block_k = 512,
                    .out_dtype = .f32,
                    .rhs_scale_layout = .nk_blocks,
                });
            }
            fn forward(m_: *const zml.Mesh) struct { expected: Tensor, actual: Tensor } {
                const inp = generateInputs(m, n, k, bk);
                const x_t = inp.lhs.withTags(.{ .m, .k }).withPartitioning(m_, .{ .m = .model });
                const w_t = inp.rhs.withTags(.{ .n, .k }).withPartitioning(m_, .{});
                const ws_t = inp.rhs_scale.withTags(.{ .n, .kb }).withPartitioning(m_, .{});

                const expected = deviceReference(inp.lhs, inp.rhs, inp.rhs_scale, bk, .f32);
                const actual = zml.ops.manualComputation(localDp, .{ .x = x_t, .w = w_t, .ws = ws_t }, Shape.init(.{ .m = m, .n = n }, .f32), m_, .{
                    .in_specs = .{
                        .x = .parse(.{ .m = .model }),
                        .w = .replicated,
                        .ws = .replicated,
                    },
                    .out_specs = .parse(.{ .m = .model }),
                });
                return .{ .expected = expected, .actual = actual };
            }
        };

        const exe = try platform.compileFn(a, io, Fns.forward, .{mesh}, .{ .meshes = &.{mesh} });
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var res: struct { expected: zml.Buffer, actual: zml.Buffer } = undefined;
        runner.run(io, .{}, .{&res}, .{ .wait = true });
        defer res.expected.deinit();
        defer res.actual.deinit();

        try zml.testing.expectClose(io, res.expected, res.actual, .{
            .absolute_tolerance = 0.5,
            .relative_tolerance = 0.04,
            .minimum_close_fraction = 0.999,
        });
    }
}

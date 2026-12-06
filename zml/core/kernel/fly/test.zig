const std = @import("std");

const fly_builder = @import("dsl/fly/builder");

const fly = @import("fly.zig");
const zml = @import("../../core.zig");

/// C = A + B over (M, N) f32, 128-bit vectorized and predicated on the
/// ragged edge.
const FlyVectorAdd = struct {
    const Cfg = struct {
        thr: fly.Layout = fly.ordered(.{ 8, 16 }, .{ 1, 0 }),
        val: fly.Layout = fly.ordered(.{ 1, 4 }, .{ 0, 1 }),
    };

    const K = fly.Kernel(Cfg, .{
        .name = "vector_add",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"c"},
        .run = run,
    });

    fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
        const a = K.args(b);
        fly_builder.emitVectorAdd(b, cfg.thr, cfg.val, a.a, a.b, a.c);
    }
};

/// C = A @ B^T with one MFMA-tiled block.
const FlyTiledMma = struct {
    const Cfg = struct { flavor: fly.MmaFlavor };
    const K = fly.Kernel(Cfg, .{
        .name = "tiled_mma",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"c"},
        .run = run,
    });

    fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
        const a = K.args(b);
        fly_builder.emitTiledMma(b, cfg.flavor, a.a, a.b, a.c);
    }
};

/// 16x16x16 GFX120x (RDNA4) SSA WMMA test kernel: C = A @ B^T.
/// Verifies the exact wave32 fragment layout:
///   - A[row, k]: lane l holds row = l % 16, k = (l / 16) * 8 + 0..7
///   - B[col, k]: lane l holds col = l % 16, k = (l / 16) * 8 + 0..7
///   - C[row, col]: lane l holds col = l % 16, row = (l / 16) * 8 + 0..7 (or row = l%16?)
/// Let's verify both BF16 and FP8 (f8e4m3fn) on gfx1201 hardware.
const FlyGfx120xWmmaSsa = struct {
    const Cfg = struct { elem_dtype: fly.DType };
    const K = fly.Kernel(Cfg, .{
        .name = "gfx120x_wmma_ssa",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"c"},
        .run = run,
    });

    fn run(b: *fly.Builder, cfg: Cfg) fly.FinishError!void {
        const a = K.args(b);
        const lane = b.threadId(.x).to(.i64);
        const rc = lane.remUnsigned(16);
        const half = lane.divUnsigned(16);
        const k_base = half.mul(8);

        const load_dt: fly.DType = if (cfg.elem_dtype == .f8e4m3fn) .i8 else cfg.elem_dtype;
        const load_atom = b.copyAtom(.{ .universal = @intCast(8 * @as(i64, load_dt.bitWidth())) }, load_dt);
        const a_ptr = if (cfg.elem_dtype == .f8e4m3fn) b.recast(a.a.emitIter(), .i8) else a.a.emitIter();
        const b_ptr = if (cfg.elem_dtype == .f8e4m3fn) b.recast(a.b.emitIter(), .i8) else a.b.emitIter();
        const a_frag = b.copyAtomLoad(load_atom, a_ptr.addOffset(rc.mul(16).add(k_base)).view(fly.L(8, 1)));
        const b_frag = b.copyAtomLoad(load_atom, b_ptr.addOffset(rc.mul(16).add(k_base)).view(fly.L(8, 1)));

        const acc0 = b.constant(.f32, 0.0).splat(8);
        const acc = if (cfg.elem_dtype == .f8e4m3fn)
            b.wmmaF32_16x16x16_Fp8Fp8(a_frag.bitCast(.i32), b_frag.bitCast(.i32), acc0)
        else blk: {
            const atom = b.mmaAtomGfx120x(cfg.elem_dtype, cfg.elem_dtype, .f32);
            break :blk b.mmaAtomCall(atom, a_frag, b_frag, acc0);
        };

        // On GFX120x WMMA 16x16x16: lane l holds col = l % 16, row = (l / 16) * 8 + i (i = 0..7)
        // Wait: let's store directly at (row, col) = (half*8 + i, rc) and verify against host C = A @ B^T!
        for (0..8) |i| {
            a.c.set(.{ half.mul(8).add(i), rc }, acc.extract(@intCast(i)));
        }
    }
};

test "fly kernel emits a module XLA can parse" {
    const shapes = [_]zml.Shape{ .init(.{ 100, 1000 }, .f32), .init(.{ 100, 1000 }, .f32), .init(.{ 100, 1000 }, .f32) };
    const ir = try FlyVectorAdd.K.emit(std.testing.allocator, .{}, &shapes);
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "gpu.func @vector_add(%arg0: !fly.ptr<f32, global>, %arg1: !fly.ptr<f32, global>, %arg2: !fly.ptr<f32, global>) kernel") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "fly.static : !fly.tile<[8|64]>") != null);
}

test "fly kernels run on rocm" {
    const platform = zml.testing.env();
    if (platform.target != .rocm) return error.SkipZigTest;

    const allocator = std.testing.allocator;

    // Compile `forward`, upload both inputs, run, and bring the result back.
    const call = struct {
        fn f(comptime forward: anytype, p: *const zml.Platform, ta: zml.Tensor, ha: anytype, tb: zml.Tensor, hb: anytype) !zml.Slice {
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, forward, .{ ta, tb }, p, .{});
            defer exe.deinit();
            var ba: zml.Buffer = try .fromBytes(std.testing.io, p, ta.shape(), std.mem.sliceAsBytes(ha));
            defer ba.deinit();
            var bb: zml.Buffer = try .fromBytes(std.testing.io, p, tb.shape(), std.mem.sliceAsBytes(hb));
            defer bb.deinit();
            var out = try exe.eval(std.testing.allocator, std.testing.io, .{ ba, bb });
            defer out.deinit();
            return out.toSliceAlloc(std.testing.allocator, std.testing.io);
        }
    }.f;

    // vector add: elementwise over a ragged (100, 1000), predicated at the edge.
    {
        const M, const N = .{ 100, 1000 };
        const Mod = struct {
            pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                return FlyVectorAdd.K.call(.{ .a = a, .b = b }, .{ .c = a.shape() }, .{
                    .cfg = .{},
                    .grid = .{ (M + 8 - 1) / 8, (N + 64 - 1) / 64, 1 },
                    .threads = 8 * 16,
                }).c;
            }
        };

        const ha = try allocator.alloc(f32, M * N);
        defer allocator.free(ha);
        const hb = try allocator.alloc(f32, M * N);
        defer allocator.free(hb);
        for (ha, hb, 0..) |*va, *vb, i| {
            va.* = @floatFromInt(i % 977);
            vb.* = @floatFromInt(1000 + (i % 313));
        }

        var host = try call(Mod.forward, platform, .init(.{ M, N }, .f32), ha, .init(.{ M, N }, .f32), hb);
        defer host.free(allocator);
        for (host.items(f32), 0..) |v, i| try std.testing.expectEqual(ha[i] + hb[i], v);
    }

    // tiled mma: C = A @ B^T in one block of 256 threads, over whatever matrix
    // atom this device has. CDNA multiplies f32 through MFMA; RDNA3+ has WMMA,
    // whose verifier rejects f32 operands, so the operand type and K come from
    // the flavour rather than being written into the test.
    if (fly.mmaFlavor(platform)) |flavor| switch (flavor) {
        inline else => |f| {
            const Elem = switch (comptime f.operandDType()) {
                .f32 => f32,
                .f16 => f16,
                else => @compileError("unhandled MMA operand type"),
            };
            const M, const N = .{ 64, 64 };
            const Kd = comptime f.blockK();
            const operand_dtype: zml.DataType = switch (comptime f.operandDType()) {
                .f32 => .f32,
                .f16 => .f16,
                else => unreachable,
            };

            const Mod = struct {
                pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                    return FlyTiledMma.K.call(.{ .a = a, .b = b }, .{ .c = zml.Shape.init(.{ M, N }, .f32) }, .{
                        .cfg = .{ .flavor = f },
                        .grid = .{ 1, 1, 1 },
                        .threads = comptime f.blockThreads(),
                    }).c;
                }
            };

            var ha: [M * Kd]Elem = undefined;
            var hb: [N * Kd]Elem = undefined;
            for (&ha, 0..) |*v, i| v.* = @as(Elem, @floatFromInt((i * 7) % 13)) - 6;
            for (&hb, 0..) |*v, i| v.* = @as(Elem, @floatFromInt((i * 5) % 11)) - 5;

            var host = try call(Mod.forward, platform, .init(.{ M, Kd }, operand_dtype), &ha, .init(.{ N, Kd }, operand_dtype), &hb);
            defer host.free(allocator);

            // f16 operands accumulate in f32, so the error is set by the input
            // rounding rather than the sum.
            const tol: f32 = if (Elem == f16) 1e-2 else 1e-3;
            const out = host.items(f32);
            for (0..M) |m| for (0..N) |n| {
                var acc: f32 = 0;
                for (0..Kd) |k| acc += @as(f32, ha[m * Kd + k]) * @as(f32, hb[n * Kd + k]);
                try std.testing.expectApproxEqAbs(acc, out[m * N + n], tol);
            };
        },
    };

    // GFX120x (RDNA4) SSA WMMA 16x16x16 verification for BF16 and FP8 (f8e4m3fn).
    if (fly.isRdna4(platform)) {
        // 1. BF16 -> F32
        {
            const Mod = struct {
                pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                    return FlyGfx120xWmmaSsa.K.call(.{ .a = a, .b = b }, .{ .c = zml.Shape.init(.{ 16, 16 }, .f32) }, .{
                        .cfg = .{ .elem_dtype = .bf16 },
                        .grid = .{ 1, 1, 1 },
                        .threads = 32,
                    }).c;
                }
            };
            var ha: [16 * 16]zml.floats.BFloat16 = undefined;
            var hb: [16 * 16]zml.floats.BFloat16 = undefined;
            for (0..16) |m| for (0..16) |k| {
                ha[m * 16 + k] = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast((m * 3 + k) % 7)) - 3)) * 0.5);
                hb[m * 16 + k] = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast((m * 5 + k * 2) % 7)) - 3)) * 0.5);
            };
            var host = try call(Mod.forward, platform, .init(.{ 16, 16 }, .bf16), &ha, .init(.{ 16, 16 }, .bf16), &hb);
            defer host.free(allocator);
            const out = host.items(f32);
            for (0..16) |m| for (0..16) |n| {
                var ref: f32 = 0;
                for (0..16) |k| ref += ha[m * 16 + k].toF32() * hb[n * 16 + k].toF32();
                try std.testing.expectApproxEqAbs(ref, out[m * 16 + n], 1e-2);
            };
        }
        // 2. FP8 (f8e4m3fn) -> F32
        {
            const Mod = struct {
                pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                    return FlyGfx120xWmmaSsa.K.call(.{ .a = a, .b = b }, .{ .c = zml.Shape.init(.{ 16, 16 }, .f32) }, .{
                        .cfg = .{ .elem_dtype = .f8e4m3fn },
                        .grid = .{ 1, 1, 1 },
                        .threads = 32,
                    }).c;
                }
            };
            var ha: [16 * 16]zml.floats.Float8E4M3FN = undefined;
            var hb: [16 * 16]zml.floats.Float8E4M3FN = undefined;
            for (0..16) |m| for (0..16) |k| {
                ha[m * 16 + k] = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast((m * 3 + k) % 5)) - 2)));
                hb[m * 16 + k] = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast((m * 5 + k * 2) % 5)) - 2)));
            };
            var host = try call(Mod.forward, platform, .init(.{ 16, 16 }, .f8e4m3fn), &ha, .init(.{ 16, 16 }, .f8e4m3fn), &hb);
            defer host.free(allocator);
            const out = host.items(f32);
            for (0..16) |m| for (0..16) |n| {
                var ref: f32 = 0;
                for (0..16) |k| ref += ha[m * 16 + k].toF32() * hb[n * 16 + k].toF32();
                try std.testing.expectApproxEqAbs(ref, out[m * 16 + n], 1e-2);
            };
        }
    }
}

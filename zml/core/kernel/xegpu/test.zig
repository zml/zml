const std = @import("std");

const xe = @import("xegpu.zig");
const zml = @import("../../core.zig");

const XeAdd2D = struct {
    const Cfg = struct {};
    const K = xe.Kernel(Cfg, .{
        .name = "xegpu_add_2d",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"c"},
        .run = run,
    });

    fn run(b: *xe.Builder, _: Cfg) xe.FinishError!void {
        const a = K.args(b);
        const row = b.blockId(.x).mul(8);
        const col = b.blockId(.y).mul(16);
        const td_a = a.a.ndDesc(&.{ 8, 16 }, .{});
        const td_b = a.b.ndDesc(&.{ 8, 16 }, .{});
        const td_c = a.c.ndDesc(&.{ 8, 16 }, .{});
        const va = td_a.load(.{ row, col }, .{ .l1_hint = .cached });
        const vb = td_b.load(.{ row, col }, .{ .l1_hint = .cached });
        td_c.store(va.add(vb), .{ row, col }, .{ .l1_hint = .write_back });
    }
};

const XeGemmDpas = struct {
    const Cfg = struct { k: i64 };
    const K = xe.Kernel(Cfg, .{
        .name = "xegpu_gemm_dpas",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"c"},
        .run = run,
    });

    fn run(b: *xe.Builder, cfg: Cfg) xe.FinishError!void {
        const a = K.args(b);
        const row = b.blockId(.x).mul(8);
        const col = b.blockId(.y).mul(16);
        const td_a = a.a.ndDesc(&.{ 8, 16 }, .{});
        const td_b = a.b.ndDesc(&.{ 16, 16 }, .{});
        const td_c = a.c.ndDesc(&.{ 8, 16 }, .{});

        const zero = b.splat(&.{8}, .f32, 0.0);
        var loop = b.openFor(0, cfg.k, 16, .{zero});
        {
            const va = td_a.load(.{ row, loop.iv }, .{});
            const vb = td_b.load(.{ loop.iv, col }, .{ .packed_ = true });
            loop.yield(.{b.dpas(va, vb, loop.carried[0], .{})});
        }
        td_c.store(loop.results[0], .{ row, col }, .{});
    }
};

const XeGemmSubgroup = struct {
    const Cfg = struct { k: i64 };
    const K = xe.Kernel(Cfg, .{
        .name = "xegpu_gemm_sg",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"c"},
        .run = run,
    });

    fn run(b: *xe.Builder, cfg: Cfg) xe.FinishError!void {
        const a = K.args(b);
        const lay_a: xe.LayoutSpec = .{ .layout = .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 } } };
        const lay_b: xe.LayoutSpec = .{ .layout = .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 2, 1 } } };
        const lay_c: xe.LayoutSpec = .{ .layout = .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 } } };

        const row = b.blockId(.x).mul(8);
        const col = b.blockId(.y).mul(16);
        const td_a = a.a.ndDesc(&.{ 8, 16 }, .{});
        const td_b = a.b.ndDesc(&.{ 16, 16 }, .{});
        const td_c = a.c.ndDesc(&.{ 8, 16 }, .{});

        const zero = b.splat(&.{ 8, 16 }, .f32, 0.0);
        var loop = b.openFor(0, cfg.k, 16, .{zero});
        {
            const va = td_a.load(.{ row, loop.iv }, .{ .layout = lay_a });
            const vb = td_b.load(.{ loop.iv, col }, .{ .layout = lay_b });
            const next = b.dpas(va, vb, loop.carried[0], .{
                .layout_a = lay_a,
                .layout_b = lay_b,
                .layout_cd = lay_c,
            });
            loop.yield(.{next});
        }
        td_c.store(loop.results[0], .{ row, col }, .{ .layout = lay_c });
    }
};

const XeGemmWorkgroup = struct {
    const Cfg = struct { k: i64 };
    const K = xe.Kernel(Cfg, .{
        .name = "xegpu_gemm_wg",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"c"},
        .run = run,
    });

    fn run(b: *xe.Builder, cfg: Cfg) xe.FinishError!void {
        const a = K.args(b);
        // 2x2 subgroups per workgroup (64 threads), each subgroup computes an 8x16 DPAS tile -> 16x32 WG tile.
        const lay_a: xe.LayoutSpec = .{ .layout = .{
            .sg_layout = &.{ 2, 2 },
            .sg_data = &.{ 8, 16 },
            .lane_layout = &.{ 1, 16 },
            .lane_data = &.{ 1, 1 },
        } };
        const lay_b: xe.LayoutSpec = .{ .layout = .{
            .sg_layout = &.{ 2, 2 },
            .sg_data = &.{ 16, 16 },
            .lane_layout = &.{ 1, 16 },
            .lane_data = &.{ 2, 1 },
        } };
        const lay_c: xe.LayoutSpec = .{ .layout = .{
            .sg_layout = &.{ 2, 2 },
            .sg_data = &.{ 8, 16 },
            .lane_layout = &.{ 1, 16 },
            .lane_data = &.{ 1, 1 },
        } };

        const row = b.blockId(.x).mul(16);
        const col = b.blockId(.y).mul(32);
        const td_a = a.a.ndDesc(&.{ 16, 16 }, .{});
        const td_b = a.b.ndDesc(&.{ 16, 32 }, .{});
        const td_c = a.c.ndDesc(&.{ 16, 32 }, .{});

        const zero = b.splat(&.{ 16, 32 }, .f32, 0.0);
        var loop = b.openFor(0, cfg.k, 16, .{zero});
        {
            const va = td_a.load(.{ row, loop.iv }, .{ .layout = lay_a });
            const vb = td_b.load(.{ loop.iv, col }, .{ .layout = lay_b });
            const next = b.dpas(va, vb, loop.carried[0], .{
                .layout_a = lay_a,
                .layout_b = lay_b,
                .layout_cd = lay_c,
            });
            loop.yield(.{next});
        }
        td_c.store(loop.results[0], .{ row, col }, .{ .layout = lay_c });
    }
};

const XeSlmCopy = struct {
    const Cfg = struct {};
    const K = xe.Kernel(Cfg, .{
        .name = "xegpu_slm_copy",
        .inputs = &.{"a"},
        .outputs = &.{"b"},
        .run = run,
    });

    fn run(b: *xe.Builder, _: Cfg) xe.FinishError!void {
        const a = K.args(b);
        const tid = b.threadId(.x);
        const slm = b.allocSlm(.i8, &.{64});
        const mdesc = slm.memDesc(&.{16}, .f32, .{});
        const val = b.memrefLoad(a.a, .{tid});
        mdesc.storeMatrix(val.mul(3.0).add(1.0), .{tid}, .{});
        b.fence(.slm, .workgroup);
        b.barrier();
        const rev = b.index(15).sub(tid);
        const out = mdesc.loadMatrix(.{rev}, &.{}, .{});
        b.memrefStore(out, a.b, .{tid});
    }
};

const XeDynamicSlmCopy = struct {
    const Cfg = struct {};
    const K = xe.Kernel(Cfg, .{
        .name = "xegpu_dyn_slm_copy",
        .inputs = &.{"a"},
        .outputs = &.{"b"},
        .run = run,
    });

    fn run(b: *xe.Builder, _: Cfg) xe.FinishError!void {
        const a = K.args(b);
        const tid = b.threadId(.x);
        const mdesc = b.dynamicSlm().memDesc(&.{16}, .f32, .{});
        const val = b.memrefLoad(a.a, .{tid});
        mdesc.storeMatrix(val.mul(2.0).add(5.0), .{tid}, .{});
        b.fence(.slm, .workgroup);
        b.barrier();
        const rev = b.index(15).sub(tid);
        const out = mdesc.loadMatrix(.{rev}, &.{}, .{});
        b.memrefStore(out, a.b, .{tid});
    }
};

test "xegpu kernel emits valid MLIR modules" {
    const add_shapes = [_]zml.Shape{ .init(.{ 64, 64 }, .f32), .init(.{ 64, 64 }, .f32), .init(.{ 64, 64 }, .f32) };
    const add_ir = try XeAdd2D.K.emit(std.testing.allocator, .{}, &add_shapes);
    defer std.testing.allocator.free(add_ir);
    try std.testing.expect(std.mem.indexOf(u8, add_ir, "gpu.func @xegpu_add_2d(%arg0: memref<64x64xf32>, %arg1: memref<64x64xf32>, %arg2: memref<64x64xf32>) kernel") != null);

    const gemm_shapes = [_]zml.Shape{ .init(.{ 64, 64 }, .f16), .init(.{ 64, 64 }, .f16), .init(.{ 64, 64 }, .f32) };
    const gemm_ir = try XeGemmDpas.K.emit(std.testing.allocator, .{ .k = 64 }, &gemm_shapes);
    defer std.testing.allocator.free(gemm_ir);
    try std.testing.expect(std.mem.indexOf(u8, gemm_ir, "xegpu.dpas") != null);

    const sg_ir = try XeGemmSubgroup.K.emit(std.testing.allocator, .{ .k = 64 }, &gemm_shapes);
    defer std.testing.allocator.free(sg_ir);
    try std.testing.expect(std.mem.indexOf(u8, sg_ir, "#xegpu.layout<") != null);

    const wg_ir = try XeGemmWorkgroup.K.emit(std.testing.allocator, .{ .k = 64 }, &gemm_shapes);
    defer std.testing.allocator.free(wg_ir);
    try std.testing.expect(std.mem.indexOf(u8, wg_ir, "sg_layout = [2, 2]") != null);

    const slm_shapes = [_]zml.Shape{ .init(.{16}, .f32), .init(.{16}, .f32) };
    const slm_ir = try XeSlmCopy.K.emit(std.testing.allocator, .{}, &slm_shapes);
    defer std.testing.allocator.free(slm_ir);
    try std.testing.expect(std.mem.indexOf(u8, slm_ir, "xegpu.create_mem_desc") != null);

    const dyn_slm_ir = try XeDynamicSlmCopy.K.emitOpts(std.testing.allocator, .{}, &slm_shapes, .{ .shared_mem_bytes = 64 });
    defer std.testing.allocator.free(dyn_slm_ir);
    try std.testing.expect(std.mem.indexOf(u8, dyn_slm_ir, "memref<64xi8, 3>") != null);
}

test "xegpu kernels run on oneapi" {
    const platform = zml.testing.env();
    if (platform.target != .oneapi) return error.SkipZigTest;

    const allocator = std.testing.allocator;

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

    // 1. 2D block elementwise add over 64x64 f32.
    {
        const M = 64;
        const N = 64;
        const Mod = struct {
            pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                return XeAdd2D.K.call(.{ .a = a, .b = b }, .{ .c = a.shape() }, .{
                    .cfg = .{},
                    .grid = .{ M / 8, N / 16, 1 },
                    .block = .{ 16, 1, 1 },
                }).c;
            }
        };

        const ha = try allocator.alloc(f32, M * N);
        defer allocator.free(ha);
        const hb = try allocator.alloc(f32, M * N);
        defer allocator.free(hb);
        for (ha, hb, 0..) |*va, *vb, i| {
            va.* = @floatFromInt(i % 131);
            vb.* = @floatFromInt(500 + (i % 73));
        }

        var host = try call(Mod.forward, platform, .init(.{ M, N }, .f32), ha, .init(.{ M, N }, .f32), hb);
        defer host.free(allocator);
        for (host.items(f32), 0..) |v, i| {
            try std.testing.expectApproxEqAbs(ha[i] + hb[i], v, 1e-4);
        }
    }

    // 2. Lane-level DPAS FP16 -> FP32 matmul (64x64 @ 64x64 -> 64x64).
    {
        const M = 64;
        const N = 64;
        const K = 64;
        const Mod = struct {
            pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                return XeGemmDpas.K.call(.{ .a = a, .b = b }, .{ .c = .init(.{ M, N }, .f32) }, .{
                    .cfg = .{ .k = K },
                    .grid = .{ M / 8, N / 16, 1 },
                    .block = .{ 16, 1, 1 },
                }).c;
            }
        };

        const ha = try allocator.alloc(f16, M * K);
        defer allocator.free(ha);
        const hb = try allocator.alloc(f16, K * N);
        defer allocator.free(hb);
        for (0..M) |i| {
            for (0..K) |k| {
                ha[i * K + k] = @floatFromInt(@as(i32, @intCast((i + k) % 5)) - 2);
            }
        }
        for (0..K) |k| {
            for (0..N) |j| {
                hb[k * N + j] = @floatFromInt(@as(i32, @intCast((k * 3 + j) % 7)) - 3);
            }
        }

        var host = try call(Mod.forward, platform, .init(.{ M, K }, .f16), ha, .init(.{ K, N }, .f16), hb);
        defer host.free(allocator);
        const out = host.items(f32);
        for (0..M) |i| {
            for (0..N) |j| {
                var expected: f32 = 0.0;
                for (0..K) |k| {
                    expected += @as(f32, @floatCast(ha[i * K + k])) * @as(f32, @floatCast(hb[k * N + j]));
                }
                try std.testing.expectApproxEqAbs(expected, out[i * N + j], 1e-2);
            }
        }
    }

    // 3. Subgroup-layout distributed DPAS FP16 -> FP32 matmul (64x64).
    {
        const M = 64;
        const N = 64;
        const K = 64;
        const Mod = struct {
            pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                return XeGemmSubgroup.K.call(.{ .a = a, .b = b }, .{ .c = .init(.{ M, N }, .f32) }, .{
                    .cfg = .{ .k = K },
                    .grid = .{ M / 8, N / 16, 1 },
                    .block = .{ 16, 1, 1 },
                }).c;
            }
        };

        const ha = try allocator.alloc(f16, M * K);
        defer allocator.free(ha);
        const hb = try allocator.alloc(f16, K * N);
        defer allocator.free(hb);
        for (0..M) |i| {
            for (0..K) |k| {
                ha[i * K + k] = @floatFromInt(@as(i32, @intCast((i * 2 + k) % 5)) - 2);
            }
        }
        for (0..K) |k| {
            for (0..N) |j| {
                hb[k * N + j] = @floatFromInt(@as(i32, @intCast((k + j * 3) % 7)) - 3);
            }
        }

        var host = try call(Mod.forward, platform, .init(.{ M, K }, .f16), ha, .init(.{ K, N }, .f16), hb);
        defer host.free(allocator);
        const out = host.items(f32);
        for (0..M) |i| {
            for (0..N) |j| {
                var expected: f32 = 0.0;
                for (0..K) |k| {
                    expected += @as(f32, @floatCast(ha[i * K + k])) * @as(f32, @floatCast(hb[k * N + j]));
                }
                try std.testing.expectApproxEqAbs(expected, out[i * N + j], 1e-2);
            }
        }
    }

    // 4. Workgroup-level multi-subgroup DPAS FP16 -> FP32 matmul (64x64, 2x2 subgroups/WG).
    {
        const M = 64;
        const N = 64;
        const K = 64;
        const Mod = struct {
            pub fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
                return XeGemmWorkgroup.K.call(.{ .a = a, .b = b }, .{ .c = .init(.{ M, N }, .f32) }, .{
                    .cfg = .{ .k = K },
                    .grid = .{ M / 16, N / 32, 1 },
                    .block = .{ 64, 1, 1 },
                }).c;
            }
        };

        const ha = try allocator.alloc(f16, M * K);
        defer allocator.free(ha);
        const hb = try allocator.alloc(f16, K * N);
        defer allocator.free(hb);
        for (0..M) |i| {
            for (0..K) |k| {
                ha[i * K + k] = @floatFromInt(@as(i32, @intCast((i + k * 2) % 5)) - 2);
            }
        }
        for (0..K) |k| {
            for (0..N) |j| {
                hb[k * N + j] = @floatFromInt(@as(i32, @intCast((k * 2 + j) % 7)) - 3);
            }
        }

        var host = try call(Mod.forward, platform, .init(.{ M, K }, .f16), ha, .init(.{ K, N }, .f16), hb);
        defer host.free(allocator);
        const out = host.items(f32);
        for (0..M) |i| {
            for (0..N) |j| {
                var expected: f32 = 0.0;
                for (0..K) |k| {
                    expected += @as(f32, @floatCast(ha[i * K + k])) * @as(f32, @floatCast(hb[k * N + j]));
                }
                try std.testing.expectApproxEqAbs(expected, out[i * N + j], 1e-2);
            }
        }
    }

    // 5. Static SLM (memref.alloca AS 3 -> xegpu.create_mem_desc + store_matrix + barrier + load_matrix).
    {
        const N = 16;
        const Mod = struct {
            pub fn forward(a: zml.Tensor) zml.Tensor {
                return XeSlmCopy.K.call(.{ .a = a }, .{ .b = a.shape() }, .{
                    .cfg = .{},
                    .grid = .{ 1, 1, 1 },
                    .block = .{ N, 1, 1 },
                }).b;
            }
        };

        var exe = try zml.module.compile(allocator, std.testing.io, Mod.forward, .{zml.Tensor.init(.{N}, .f32)}, platform, .{});
        defer exe.deinit();
        var ha: [N]f32 = undefined;
        for (&ha, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        var ba: zml.Buffer = try .fromBytes(std.testing.io, platform, .init(.{N}, .f32), std.mem.sliceAsBytes(&ha));
        defer ba.deinit();
        var out_buf = try exe.eval(allocator, std.testing.io, .{ba});
        defer out_buf.deinit();
        var host = try out_buf.toSliceAlloc(allocator, std.testing.io);
        defer host.free(allocator);
        for (host.items(f32), 0..) |v, i| {
            const expected = ha[N - 1 - i] * 3.0 + 1.0;
            try std.testing.expectApproxEqAbs(expected, v, 1e-4);
        }
    }

    // 6. Dynamic SLM (CallOpts.shared_mem_bytes -> trailing AS 3 memref via b.dynamicSlm()).
    {
        const N = 16;
        const Mod = struct {
            pub fn forward(a: zml.Tensor) zml.Tensor {
                return XeDynamicSlmCopy.K.call(.{ .a = a }, .{ .b = a.shape() }, .{
                    .cfg = .{},
                    .grid = .{ 1, 1, 1 },
                    .block = .{ N, 1, 1 },
                    .shared_mem_bytes = N * @sizeOf(f32),
                }).b;
            }
        };

        var exe = try zml.module.compile(allocator, std.testing.io, Mod.forward, .{zml.Tensor.init(.{N}, .f32)}, platform, .{});
        defer exe.deinit();
        var ha: [N]f32 = undefined;
        for (&ha, 0..) |*v, i| v.* = @floatFromInt(i + 1);
        var ba: zml.Buffer = try .fromBytes(std.testing.io, platform, .init(.{N}, .f32), std.mem.sliceAsBytes(&ha));
        defer ba.deinit();
        var out_buf = try exe.eval(allocator, std.testing.io, .{ba});
        defer out_buf.deinit();
        var host = try out_buf.toSliceAlloc(allocator, std.testing.io);
        defer host.free(allocator);
        for (host.items(f32), 0..) |v, i| {
            const expected = ha[N - 1 - i] * 2.0 + 5.0;
            try std.testing.expectApproxEqAbs(expected, v, 1e-4);
        }
    }
}

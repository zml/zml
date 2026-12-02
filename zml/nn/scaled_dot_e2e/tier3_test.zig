//! Tier 3 E2E Tests: Pairwise Cross-Feature Combinatorial Scenarios (>= 12 scenarios) on TPU v7x.
const std = @import("std");

const fixtures = @import("fixtures");
const oracle = @import("oracle");
const zml = @import("zml");

const Buffer = zml.Buffer;
const DataType = zml.DataType;
const Linear = zml.nn.Linear;
const Quantization = zml.Quantization;
const Shape = zml.Shape;
const Sharding = zml.Sharding;
const Tensor = zml.Tensor;

fn requireTpu() !*const zml.Platform {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    return platform;
}

fn allocRandomF64(allocator: std.mem.Allocator, seed: u64, count: usize, lo: f64, hi: f64) ![]f64 {
    const buf = try allocator.alloc(f64, count);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const span = hi - lo;
    for (buf) |*v| v.* = lo + rand.float(f64) * span;
    return buf;
}

fn encodeBytes(allocator: std.mem.Allocator, dt: DataType, vals: []const f64) ![]u8 {
    return switch (dt) {
        .f32 => blk: {
            const s = try oracle.encodeSliceF32(allocator, vals);
            const raw = try allocator.dupe(u8, std.mem.sliceAsBytes(s));
            allocator.free(s);
            break :blk raw;
        },
        .bf16 => blk: {
            const s = try oracle.encodeSliceBF16(allocator, vals);
            const raw = try allocator.dupe(u8, std.mem.sliceAsBytes(s));
            allocator.free(s);
            break :blk raw;
        },
        .f8e4m3fn => oracle.encodeSliceF8E4M3FN(allocator, vals),
        .f8e5m2 => oracle.encodeSliceF8E5M2(allocator, vals),
        .f8e8m0, .u8 => oracle.encodeSliceE8M0(allocator, vals),
        .f4e2m1 => oracle.encodeSlicePackedF4E2M1(allocator, vals),
        else => unreachable,
    };
}

// Scenario 1: requantizeWeight(fp8_block128 -> fp8_block256) -> Linear.forward(bias, global_scale) -> scaledDot
test "T3.01 requantizeWeight(bk128->bk256) -> Linear.forward(bias+gs) -> scaledDot chain" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const m: usize = 16;
    const k0: usize = 512;
    const h: usize = 256;
    const n: usize = 256;

    const x_vals = try allocRandomF64(allocator, 3010, m * k0, -0.5, 0.5);
    defer allocator.free(x_vals);
    const w1_vals = try allocRandomF64(allocator, 3011, h * k0, -1.0, 1.0);
    defer allocator.free(w1_vals);
    const s1_vals = try allocRandomF64(allocator, 3012, (h / 128) * (k0 / 128), 0.05, 0.25);
    defer allocator.free(s1_vals);
    const b1_vals = try allocRandomF64(allocator, 3013, h, -0.25, 0.25);
    defer allocator.free(b1_vals);

    const w2_vals = try allocRandomF64(allocator, 3014, n * h, -1.0, 1.0);
    defer allocator.free(w2_vals);
    const s2_vals = try allocRandomF64(allocator, 3015, n, 0.05, 0.25);
    defer allocator.free(s2_vals);

    const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
    defer allocator.free(x_bytes);
    const w1_bytes = try encodeBytes(allocator, .f8e4m3fn, w1_vals);
    defer allocator.free(w1_bytes);
    const s1_bytes = try encodeBytes(allocator, .f32, s1_vals);
    defer allocator.free(s1_bytes);
    const b1_bytes = try encodeBytes(allocator, .bf16, b1_vals);
    defer allocator.free(b1_bytes);
    const w2_bytes = try encodeBytes(allocator, .f8e4m3fn, w2_vals);
    defer allocator.free(w2_bytes);
    const s2_bytes = try encodeBytes(allocator, .f32, s2_vals);
    defer allocator.free(s2_bytes);

    const x_sh: Shape = .init(.{ .m = m, .k = k0 }, .bf16);
    const w1_sh: Shape = .init(.{ .h = h, .k = k0 }, .f8e4m3fn);
    const s1_sh: Shape = .init(.{ .h = h / 128, .k = k0 / 128 }, .f32);
    const b1_sh: Shape = .init(.{ .h = h }, .bf16);
    const w2_sh: Shape = .init(.{ .n = n, .h = h }, .f8e4m3fn);
    const s2_sh: Shape = .init(.{ .n = n, .h = 1 }, .f32);
    const gs_sh: Shape = .init(.{}, .f32);

    var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
    defer x_buf.deinit();
    var w1_buf = try Buffer.fromBytes(io, platform, w1_sh, w1_bytes);
    defer w1_buf.deinit();
    var s1_buf = try Buffer.fromBytes(io, platform, s1_sh, s1_bytes);
    defer s1_buf.deinit();
    var b1_buf = try Buffer.fromBytes(io, platform, b1_sh, b1_bytes);
    defer b1_buf.deinit();
    var w2_buf = try Buffer.fromBytes(io, platform, w2_sh, w2_bytes);
    defer w2_buf.deinit();
    var s2_buf = try Buffer.fromBytes(io, platform, s2_sh, s2_bytes);
    defer s2_buf.deinit();
    const gs_val: f32 = 0.5;
    var gs_buf = try Buffer.fromBytes(io, platform, gs_sh, std.mem.asBytes(&gs_val));
    defer gs_buf.deinit();

    const Local = struct {
        fn call(x: Tensor, w1: Tensor, s1: Tensor, b1: Tensor, w2: Tensor, s2: Tensor, gs: Tensor) Tensor {
            const req = fixtures.requantizeWeight(w1, s1, .fp8_block128, .fp8_block256, false);
            const lin: Linear = .{
                .weight = req.weight,
                .bias = b1,
                .tag = Shape.toTag(.k),
                .quantization = .{
                    .scheme = req.scheme,
                    .scales = req.scale,
                    .global_scale = .{ .value = gs, .operation = .multiply },
                },
            };
            const hidden = lin.forward(x, .bf16);
            return zml.nn.scaledDot(hidden, w2, null, s2, .bf16, .h, .{});
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{
        Tensor.fromShape(x_sh),
        Tensor.fromShape(w1_sh),
        Tensor.fromShape(s1_sh),
        Tensor.fromShape(b1_sh),
        Tensor.fromShape(w2_sh),
        Tensor.fromShape(s2_sh),
        Tensor.fromShape(gs_sh),
    }, .{});
    defer exe.deinit();
    var out_buf = try exe.eval(allocator, io, .{ x_buf, w1_buf, s1_buf, b1_buf, w2_buf, s2_buf, gs_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    // Unquantized 2-layer oracle
    const h_f64 = try oracle.computeScaledDotOracle(allocator, .{
        .m = m,
        .n = h,
        .k = k0,
        .lhs_bytes = x_bytes,
        .lhs_dtype = .bf16,
        .rhs_bytes = w1_bytes,
        .rhs_dtype = .f8e4m3fn,
        .rhs_scale = .{ .bytes = s1_bytes, .dtype = .f32, .n_scales = h / 128, .k_scales = k0 / 128, .block_n = 128, .block_k = 128 },
        .mode = .unquantized_math,
    });
    defer allocator.free(h_f64);
    for (0..m) |mi| for (0..h) |hi| {
        h_f64[mi * h + hi] = h_f64[mi * h + hi] * 0.5 + oracle.decodeElementF64(b1_bytes, .bf16, hi);
    };
    const w2_f64 = try oracle.dequantizeToF64(allocator, w2_bytes, .f8e4m3fn, .{
        .bytes = s2_bytes,
        .dtype = .f32,
        .n_scales = n,
        .k_scales = 1,
        .block_n = 1,
        .block_k = h,
    }, 1, n, h, .{});
    defer allocator.free(w2_f64);
    const expected = try oracle.matMulF64(allocator, h_f64, w2_f64, 1, m, n, h, false);
    defer allocator.free(expected);
    _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.25, .rtol = 0.10, .min_close_fraction = 0.995 });
}

// Scenario 2: Batched 3D [B=3, M=17, K=1024] + fp8_block512 + .f32 out + broadcast RHS
test "T3.02 3D batched M=17 + fp8_block512 + f32 out + broadcast RHS" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const b: usize = 3;
    const m: usize = 17;
    const n: usize = 300;
    const k: usize = 1024;

    const x_vals = try allocRandomF64(allocator, 3020, b * m * k, -1.5, 1.5);
    defer allocator.free(x_vals);
    const w_vals = try allocRandomF64(allocator, 3021, n * k, -1.5, 1.5);
    defer allocator.free(w_vals);
    const s_vals = try allocRandomF64(allocator, 3022, n * 2, 0.25, 1.5);
    defer allocator.free(s_vals);

    const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
    defer allocator.free(x_bytes);
    const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
    defer allocator.free(w_bytes);
    const s_bytes = try encodeBytes(allocator, .f32, s_vals);
    defer allocator.free(s_bytes);

    const x_sh: Shape = .init(.{ .b = b, .m = m, .k = k }, .bf16);
    const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
    const s_sh: Shape = .init(.{ .n = n, .k = 2 }, .f32);

    var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
    defer x_buf.deinit();
    var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
    defer w_buf.deinit();
    var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
    defer s_buf.deinit();

    const Local = struct {
        fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
            return zml.nn.scaledDot(x, w, null, s, .f32, .k, .{});
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_sh), Tensor.fromShape(w_sh), Tensor.fromShape(s_sh) }, .{});
    defer exe.deinit();
    var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const expected = try oracle.computeScaledDotOracle(allocator, .{
        .b = b,
        .m = m,
        .n = n,
        .k = k,
        .lhs_bytes = x_bytes,
        .lhs_dtype = .bf16,
        .rhs_bytes = w_bytes,
        .rhs_dtype = .f8e4m3fn,
        .rhs_scale = .{ .bytes = s_bytes, .dtype = .f32, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 512 },
        .rhs_batched = false,
        .mode = .quantized_contract,
        .online_bk = 512,
    });
    defer allocator.free(expected);
    _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
}

// Scenario 3: TP-sharded manualComputation (allReduceOnAxis) + fp8_block256 + non-aligned M=19, N=300
test "T3.03 TP manualComputation allReduceOnAxis + fp8_block256 + M=19, N=300" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const tp_size: i32 = @intCast(platform.devices.len);
    const logical = try Sharding.LogicalMesh.init(.{.model}, &.{.high_bandwidth}, &.{tp_size});
    const mesh: Sharding.Mesh = try .init("t3_tp", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

    const m: usize = 19;
    const n: usize = 300;
    const k: usize = @intCast(256 * tp_size);
    const sk: usize = k / 256;

    const x_vals = try allocRandomF64(allocator, 3030, m * k, -1.5, 1.5);
    defer allocator.free(x_vals);
    const w_vals = try allocRandomF64(allocator, 3031, n * k, -1.5, 1.5);
    defer allocator.free(w_vals);
    const s_vals = try allocRandomF64(allocator, 3032, n * sk, 0.25, 1.5);
    defer allocator.free(s_vals);

    const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
    defer allocator.free(x_bytes);
    const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
    defer allocator.free(w_bytes);
    const s_bytes = try encodeBytes(allocator, .f32, s_vals);
    defer allocator.free(s_bytes);

    const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
    const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
    const s_sh: Shape = .init(.{ .n = n, .k = sk }, .f32);

    var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
    defer x_buf.deinit();
    var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
    defer w_buf.deinit();
    var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
    defer s_buf.deinit();

    const Local = struct {
        const Inputs = struct { x: Tensor, w: Tensor, s: Tensor, mesh: *const Sharding.Mesh };
        fn body(in: Inputs, _: Shape) Tensor {
            const p = zml.nn.scaledDot(in.x, in.w, null, in.s, .f32, .k, .{});
            return zml.ops.allReduceOnAxis(p, Tensor.add, in.mesh, .model);
        }
        fn call(x: Tensor, w: Tensor, s: Tensor, m_ptr: *const Sharding.Mesh) Tensor {
            const o_sh: Shape = .init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .f32);
            return zml.ops.manualComputation(body, .{ .x = x, .w = w, .s = s, .mesh = m_ptr }, o_sh, m_ptr, .{
                .in_specs = .{ .x = .parse(.{ .k = .model }), .w = .parse(.{ .k = .model }), .s = .parse(.{ .k = .model }) },
                .out_specs = .replicated,
            });
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{
        Tensor.fromShape(x_sh),
        Tensor.fromShape(w_sh),
        Tensor.fromShape(s_sh),
        &mesh,
    }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
    defer exe.deinit();
    var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const expected = try oracle.computeScaledDotOracle(allocator, .{
        .m = m,
        .n = n,
        .k = k,
        .lhs_bytes = x_bytes,
        .lhs_dtype = .bf16,
        .rhs_bytes = w_bytes,
        .rhs_dtype = .f8e4m3fn,
        .rhs_scale = .{ .bytes = s_bytes, .dtype = .f32, .n_scales = n, .k_scales = sk, .block_n = 1, .block_k = 256 },
        .mode = .quantized_contract,
        .online_bk = k / @as(usize, @intCast(tp_size)),
    });
    defer allocator.free(expected);
    _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
}

// Scenario 4: quantizeInput (per-channel) + per-channel scaledDot + .f32 out + .bf16 weight scales
test "T3.04 quantizeInput(per_channel) + per-channel scaledDot + f32 out + bf16 scales" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const m: usize = 24;
    const n: usize = 128;
    const k: usize = 320;

    const x_vals = try allocRandomF64(allocator, 3040, m * k, -1.5, 1.5);
    defer allocator.free(x_vals);
    const w_vals = try allocRandomF64(allocator, 3041, n * k, -1.5, 1.5);
    defer allocator.free(w_vals);
    const ws_vals = try allocRandomF64(allocator, 3042, n, 0.25, 1.5);
    defer allocator.free(ws_vals);

    const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
    defer allocator.free(x_bytes);
    const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
    defer allocator.free(w_bytes);
    const ws_bytes = try encodeBytes(allocator, .bf16, ws_vals);
    defer allocator.free(ws_bytes);

    const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
    const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
    const ws_sh: Shape = .init(.{ .n = n, .k = 1 }, .bf16);

    var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
    defer x_buf.deinit();
    var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
    defer w_buf.deinit();
    var ws_buf = try Buffer.fromBytes(io, platform, ws_sh, ws_bytes);
    defer ws_buf.deinit();

    const Local = struct {
        fn call(x: Tensor, w: Tensor, ws: Tensor) Tensor {
            const q: Quantization = .{ .scheme = .fp8_per_channel, .scales = ws };
            const qi = zml.quantization.quantizeInput(q, x, Shape.toTag(.k), zml.Compiler.current().platform).?;
            return zml.nn.scaledDot(qi.values, w, qi.scales, ws, .f32, .k, .{});
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_sh), Tensor.fromShape(w_sh), Tensor.fromShape(ws_sh) }, .{});
    defer exe.deinit();
    var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const expected = try oracle.computeScaledDotOracle(allocator, .{
        .m = m,
        .n = n,
        .k = k,
        .lhs_bytes = x_bytes,
        .lhs_dtype = .bf16,
        .rhs_bytes = w_bytes,
        .rhs_dtype = .f8e4m3fn,
        .rhs_scale = .{ .bytes = ws_bytes, .dtype = .bf16, .n_scales = n, .k_scales = 1, .block_n = 1, .block_k = k },
        .mode = .quantized_contract,
        .online_bk = k,
        .online_floor_min = 4.48e-28,
    });
    defer allocator.free(expected);
    _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
}

// Scenario 5: Permuted axis tags ({.b, .k, .m} x {.n, .b, .k}) + fp8_block256 + online f32 lhs
test "T3.05 Permuted axis tags {.b,.k,.m} x {.n,.b,.k} + fp8_block256 + online f32 lhs" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const b: usize = 2;
    const m: usize = 13;
    const n: usize = 192;
    const k: usize = 512;

    const x_vals = try allocRandomF64(allocator, 3050, b * m * k, -1.5, 1.5);
    defer allocator.free(x_vals);
    const w_vals = try allocRandomF64(allocator, 3051, b * n * k, -1.5, 1.5);
    defer allocator.free(w_vals);
    const ws_vals = try allocRandomF64(allocator, 3052, b * n * 2, 0.25, 1.5);
    defer allocator.free(ws_vals);

    // Keep host buffers in canonical [b, m, k] / [b, n, k] where dim(-2) <= dim(-1),
    // then permute inside the graph so scaledDot exercises {.b, .k, .m} x {.n, .b, .k}.
    const x_sh: Shape = .init(.{ .b = b, .m = m, .k = k }, .f32);
    const w_sh: Shape = .init(.{ .b = b, .n = n, .k = k }, .f8e4m3fn);
    const ws_sh: Shape = .init(.{ .b = b, .n = n, .k = 2 }, .f32);

    const x_bytes = try encodeBytes(allocator, .f32, x_vals);
    defer allocator.free(x_bytes);
    const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
    defer allocator.free(w_bytes);
    const ws_bytes = try encodeBytes(allocator, .f32, ws_vals);
    defer allocator.free(ws_bytes);

    var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
    defer x_buf.deinit();
    var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
    defer w_buf.deinit();
    var ws_buf = try Buffer.fromBytes(io, platform, ws_sh, ws_bytes);
    defer ws_buf.deinit();

    const Local = struct {
        fn call(x: Tensor, w: Tensor, ws: Tensor) Tensor {
            const x_perm = x.transpose(.{ .b, .k, .m });
            const w_perm = w.transpose(.{ .n, .b, .k });
            const ws_perm = ws.transpose(.{ .n, .b, .k });
            return zml.nn.scaledDot(x_perm, w_perm, null, ws_perm, .bf16, .k, .{});
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_sh), Tensor.fromShape(w_sh), Tensor.fromShape(ws_sh) }, .{});
    defer exe.deinit();
    try zml.testing.expectEqualShapes(.init(.{ .b = b, .m = m, .n = n }, .bf16), exe.output_shapes[0]);

    var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const expected = try oracle.computeScaledDotOracle(allocator, .{
        .b = b,
        .m = m,
        .n = n,
        .k = k,
        .lhs_bytes = x_bytes,
        .lhs_dtype = .f32,
        .rhs_bytes = w_bytes,
        .rhs_dtype = .f8e4m3fn,
        .rhs_scale = .{ .bytes = ws_bytes, .dtype = .f32, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 256, .batch = b },
        .rhs_batched = true,
        .mode = .quantized_contract,
        .online_bk = 256,
    });
    defer allocator.free(expected);
    _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
}

// Scenario 6..12: Tier 3 bk128 + Linear + global_scale(.divide) + bias; mxfp4 -> requantizeWeight(bk512);
// fp8_block32 -> per_channel; dotWithDType equivalence; 2D [N/512, K/512] pre-quantized; multi-noncontracting; mxfp8 u8 scales
test "T3.06..T3.12 Pairwise combinations across Linear, mxfp4/mxfp8, block128/32->requant, and dotWithDType" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // T3.06: fp8_block128 + bf16 scales + Linear.forward + global_scale(.divide) + bias
    {
        const m: usize = 8;
        const n: usize = 256;
        const k: usize = 256;
        const x_vals = try allocRandomF64(allocator, 3060, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 3061, n * k, -1.0, 1.0);
        defer allocator.free(w_vals);
        const s_vals = try allocRandomF64(allocator, 3062, 2 * 2, 0.25, 1.5);
        defer allocator.free(s_vals);
        const b_vals = try allocRandomF64(allocator, 3063, n, -0.5, 0.5);
        defer allocator.free(b_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytes(allocator, .bf16, s_vals);
        defer allocator.free(s_bytes);
        const b_bytes = try encodeBytes(allocator, .bf16, b_vals);
        defer allocator.free(b_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const s_sh: Shape = .init(.{ .n = 2, .k = 2 }, .bf16);
        const b_sh: Shape = .init(.{ .n = n }, .bf16);
        const gs_sh: Shape = .init(.{}, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
        defer s_buf.deinit();
        var b_buf = try Buffer.fromBytes(io, platform, b_sh, b_bytes);
        defer b_buf.deinit();
        const gs_val: f32 = 2.0;
        var gs_buf = try Buffer.fromBytes(io, platform, gs_sh, std.mem.asBytes(&gs_val));
        defer gs_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor, b: Tensor, gs: Tensor) Tensor {
                const lin: Linear = .{
                    .weight = w,
                    .bias = b,
                    .tag = Shape.toTag(.k),
                    .quantization = .{
                        .scheme = .fp8_block128,
                        .scales = s,
                        .global_scale = .{ .value = gs, .operation = .divide },
                        .swizzled_scales = false,
                    },
                };
                return lin.forward(x, .bf16);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_sh),
            Tensor.fromShape(w_sh),
            Tensor.fromShape(s_sh),
            Tensor.fromShape(b_sh),
            Tensor.fromShape(gs_sh),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf, b_buf, gs_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_bytes, .dtype = .bf16, .n_scales = 2, .k_scales = 2, .block_n = 128, .block_k = 128 },
            .mode = .unquantized_math,
        });
        defer allocator.free(expected);
        for (0..m) |mi| for (0..n) |ni| {
            expected[mi * n + ni] = expected[mi * n + ni] * 0.5 + oracle.decodeElementF64(b_bytes, .bf16, ni);
        };
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.125, .rtol = 0.03, .min_close_fraction = 0.995 });
    }

    // T3.07 & T3.08: mxfp4 -> requantizeWeight(.fp8_block512) -> Linear.forward(.f32); fp8_block32 -> requantizeWeight(.fp8_per_channel) -> Linear.forward(.bf16)
    inline for (.{
        .{ .src = Quantization.Scheme.mxfp4, .tgt = fixtures.RequantizeTarget.fp8_block512, .w_dt = DataType.f4e2m1, .s_dt = DataType.f8e8m0, .bn = @as(usize, 1), .bk = @as(usize, 32), .out_dt = DataType.f32, .seed = @as(u64, 3070) },
        .{ .src = Quantization.Scheme.fp8_block32, .tgt = fixtures.RequantizeTarget.fp8_per_channel, .w_dt = DataType.f8e4m3fn, .s_dt = DataType.f32, .bn = @as(usize, 32), .bk = @as(usize, 32), .out_dt = DataType.bf16, .seed = @as(u64, 3080) },
    }) |tc| {
        const m: usize = 16;
        const n: usize = 128;
        const k: usize = 512;
        const sn = n / tc.bn;
        const sk = k / tc.bk;

        const x_vals = try allocRandomF64(allocator, tc.seed, m * k, -0.5, 0.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, tc.seed + 1, n * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const s_vals = try allocRandomF64(allocator, tc.seed + 2, sn * sk, 0.05, 0.25);
        defer allocator.free(s_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, tc.w_dt, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytes(allocator, tc.s_dt, s_vals);
        defer allocator.free(s_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, tc.w_dt);
        const s_sh: Shape = .init(.{ .n = sn, .k = sk }, tc.s_dt);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
        defer s_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                const req = fixtures.requantizeWeight(w, s, tc.src, tc.tgt, false);
                const lin: Linear = .{ .weight = req.weight, .tag = Shape.toTag(.k), .quantization = .{ .scheme = req.scheme, .scales = req.scale } };
                return lin.forward(x, tc.out_dt);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_sh), Tensor.fromShape(w_sh), Tensor.fromShape(s_sh) }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = if (tc.w_dt == .f4e2m1) .f4e2m1_packed else .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_bytes, .dtype = if (tc.s_dt == .f8e8m0) .f8e8m0 else .f32, .n_scales = sn, .k_scales = sk, .block_n = tc.bn, .block_k = tc.bk },
            .mode = .unquantized_math,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), if (tc.out_dt == .f32) .f32 else .bf16, expected, .{ .atol = 0.25, .rtol = 0.10, .min_close_fraction = 0.995 });
    }

    // T3.09: dotWithDType(f8 x f8 -> f32) + outer-product scale multiply vs scaledDot per-channel equivalence
    {
        const m: usize = 16;
        const n: usize = 64;
        const k: usize = 256;
        const x_vals = try allocRandomF64(allocator, 3090, m * k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 3091, n * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ls_vals = try allocRandomF64(allocator, 3092, m, 0.25, 1.5);
        defer allocator.free(ls_vals);
        const rs_vals = try allocRandomF64(allocator, 3093, n, 0.25, 1.5);
        defer allocator.free(rs_vals);

        const x_bytes = try encodeBytes(allocator, .f8e4m3fn, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ls_bytes = try encodeBytes(allocator, .f32, ls_vals);
        defer allocator.free(ls_bytes);
        const rs_bytes = try encodeBytes(allocator, .f32, rs_vals);
        defer allocator.free(rs_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .f8e4m3fn);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const ls_sh: Shape = .init(.{ .m = m, .k = 1 }, .f32);
        const rs_sh: Shape = .init(.{ .n = n, .k = 1 }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var ls_buf = try Buffer.fromBytes(io, platform, ls_sh, ls_bytes);
        defer ls_buf.deinit();
        var rs_buf = try Buffer.fromBytes(io, platform, rs_sh, rs_bytes);
        defer rs_buf.deinit();

        const Local = struct {
            const Outputs = struct { via_dot: Tensor, via_scaled: Tensor };
            fn call(x: Tensor, w: Tensor, ls: Tensor, rs: Tensor) Outputs {
                const raw = x.dotWithDType(w, .k, .f32);
                const via_dot = raw.mul(ls.squeeze(.k).broad(raw.shape())).mul(rs.squeeze(.k).broad(raw.shape()));
                const via_scaled = zml.nn.scaledDot(x, w, ls, rs, .f32, .k, .{});
                return .{ .via_dot = via_dot, .via_scaled = via_scaled };
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_sh),
            Tensor.fromShape(w_sh),
            Tensor.fromShape(ls_sh),
            Tensor.fromShape(rs_sh),
        }, .{});
        defer exe.deinit();
        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x_buf, w_buf, ls_buf, rs_buf }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);
        try zml.testing.expectClose(io, out.via_dot, out.via_scaled, .{ .absolute_tolerance = 1e-4, .relative_tolerance = 1e-4, .minimum_close_fraction = 1.0 });
    }

    // T3.10: pre-quantized lhs + fp8_block512 + 2D [divCeil(N, 512), K/512] scales (N=600) + .f32 out
    {
        const m: usize = 32;
        const n: usize = 600;
        const k: usize = 1024;
        const x_vals = try allocRandomF64(allocator, 3100, m * k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 3101, n * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ls_vals = try allocRandomF64(allocator, 3102, m * 2, 0.25, 1.5);
        defer allocator.free(ls_vals);
        const rs_vals = try allocRandomF64(allocator, 3103, 2 * 2, 0.25, 1.5);
        defer allocator.free(rs_vals);

        const x_bytes = try encodeBytes(allocator, .f8e4m3fn, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ls_bytes = try encodeBytes(allocator, .f32, ls_vals);
        defer allocator.free(ls_bytes);
        const rs_bytes = try encodeBytes(allocator, .f32, rs_vals);
        defer allocator.free(rs_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .f8e4m3fn);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const ls_sh: Shape = .init(.{ .m = m, .k = 2 }, .f32);
        const rs_sh: Shape = .init(.{ .n = 2, .k = 2 }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var ls_buf = try Buffer.fromBytes(io, platform, ls_sh, ls_bytes);
        defer ls_buf.deinit();
        var rs_buf = try Buffer.fromBytes(io, platform, rs_sh, rs_bytes);
        defer rs_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, ls: Tensor, rs: Tensor) Tensor {
                return zml.nn.scaledDot(x, w, ls, rs, .f32, .k, .{});
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_sh),
            Tensor.fromShape(w_sh),
            Tensor.fromShape(ls_sh),
            Tensor.fromShape(rs_sh),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ls_buf, rs_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .f8e4m3fn,
            .lhs_scale = .{ .bytes = ls_bytes, .dtype = .f32, .n_scales = m, .k_scales = 2, .block_n = 1, .block_k = 512 },
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = rs_bytes, .dtype = .f32, .n_scales = 2, .k_scales = 2, .block_n = 512, .block_k = 512 },
            .mode = .quantized_contract,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    }

    // T3.11: multi-noncontracting {.p=2, .m=7, .k=512} x {.n=128, .k=512} + fp8_block256 + .bf16 scales
    {
        const p: usize = 2;
        const m: usize = 7;
        const n: usize = 128;
        const k: usize = 512;
        const x_vals = try allocRandomF64(allocator, 3110, p * m * k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 3111, n * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const s_vals = try allocRandomF64(allocator, 3112, n * 2, 0.25, 1.5);
        defer allocator.free(s_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytes(allocator, .bf16, s_vals);
        defer allocator.free(s_bytes);

        const x_sh: Shape = .init(.{ .p = p, .m = m, .k = k }, .bf16);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const s_sh: Shape = .init(.{ .n = n, .k = 2 }, .bf16);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
        defer s_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return zml.nn.scaledDot(x, w, null, s, .bf16, .k, .{});
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_sh), Tensor.fromShape(w_sh), Tensor.fromShape(s_sh) }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .p = p, .m = m, .n = n }, .bf16), exe.output_shapes[0]);
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = p * m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_bytes, .dtype = .bf16, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = 256,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // T3.12: mxfp8 (.u8 scales in Linear) + online .bf16 lhs + bias + .f32 out
    {
        const m: usize = 8;
        const n: usize = 64;
        const k: usize = 128;
        const x_vals = try allocRandomF64(allocator, 3120, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 3121, n * k, -1.0, 1.0);
        defer allocator.free(w_vals);
        const s_vals = try allocRandomF64(allocator, 3122, n * (k / 32), 0.25, 1.5);
        defer allocator.free(s_vals);
        const b_vals = try allocRandomF64(allocator, 3123, n, -0.5, 0.5);
        defer allocator.free(b_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytes(allocator, .u8, s_vals);
        defer allocator.free(s_bytes);
        const b_bytes = try encodeBytes(allocator, .f32, b_vals);
        defer allocator.free(b_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const s_sh: Shape = .init(.{ .n = n, .k = k / 32 }, .u8);
        const b_sh: Shape = .init(.{ .n = n }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
        defer s_buf.deinit();
        var b_buf = try Buffer.fromBytes(io, platform, b_sh, b_bytes);
        defer b_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor, b: Tensor) Tensor {
                const lin: Linear = .{ .weight = w, .bias = b, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .mxfp8, .scales = s } };
                return lin.forward(x, .f32);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_sh),
            Tensor.fromShape(w_sh),
            Tensor.fromShape(s_sh),
            Tensor.fromShape(b_sh),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf, b_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_bytes, .dtype = .f8e8m0, .n_scales = n, .k_scales = k / 32, .block_n = 1, .block_k = 32 },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = true,
        });
        defer allocator.free(expected);
        for (0..m) |mi| for (0..n) |ni| {
            expected[mi * n + ni] += oracle.decodeElementF64(b_bytes, .f32, ni);
        };
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 5e-2, .rtol = 2e-2, .min_close_fraction = 1.0 });
    }
}

// T3.13..T3.15: W8A16 Linear.forward (.fp8_block32 .u8 scales) decode M=6, prefill M=320, and auto-sharded TP without outer manualComputation
test "T3.13..T3.15 W8A16 fp8_block32 ue8m0 Linear decode/prefill and auto-sharded TP" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // T3.13 & T3.14: Decode M=6 and Prefill M=320 via Linear.forward(.fp8_block32, .u8 scales)
    inline for (.{ @as(usize, 6), @as(usize, 320) }) |m| {
        const n: usize = 256;
        const k: usize = 256;
        const sn = n / 32;
        const sk = k / 32;

        const x_vals = try allocRandomF64(allocator, 3130 + m, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 3140 + m, n * k, -1.0, 1.0);
        defer allocator.free(w_vals);
        const s_vals = try allocRandomF64(allocator, 3150 + m, sn * sk, 0.25, 2.0);
        defer allocator.free(s_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytes(allocator, .u8, s_vals);
        defer allocator.free(s_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const s_sh: Shape = .init(.{ .n = sn, .k = sk }, .u8);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
        defer s_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                const lin: Linear = .{ .weight = w, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .fp8_block32, .scales = s } };
                return lin.forward(x, .bf16);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_sh), Tensor.fromShape(w_sh), Tensor.fromShape(s_sh) }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_bytes, .dtype = .f8e8m0, .n_scales = sn, .k_scales = sk, .block_n = 32, .block_k = 32 },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = true,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.2, .rtol = 0.03, .min_close_fraction = 0.999 });
    }

    // T3.15: Auto-sharded row-parallel TP (K sharded, automatic allReduceOnAxis) without outer manualComputation
    if (platform.devices.len >= 2) {
        const tp_size: i32 = @intCast(platform.devices.len);
        const logical = try zml.Sharding.LogicalMesh.init(.{.model}, &.{.high_bandwidth}, &.{tp_size});
        const mesh: zml.Sharding.Mesh = try .init("t3_w8a16_tp", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

        const m: usize = 8;
        const n: usize = 256;
        const k: usize = 512;
        const sn = n / 32;
        const sk = k / 32;

        const x_vals = try allocRandomF64(allocator, 3160, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 3161, n * k, -1.0, 1.0);
        defer allocator.free(w_vals);
        const s_vals = try allocRandomF64(allocator, 3162, sn * sk, 0.25, 2.0);
        defer allocator.free(s_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytes(allocator, .f8e8m0, s_vals);
        defer allocator.free(s_bytes);

        const x_sh = Shape.init(.{ .m = m, .k = k }, .bf16).withPartitioning(&mesh, .{ .k = .model });
        const w_sh = Shape.init(.{ .n = n, .k = k }, .f8e4m3fn).withPartitioning(&mesh, .{ .k = .model });
        const s_sh = Shape.init(.{ .n = sn, .k = sk }, .f8e8m0).withPartitioning(&mesh, .{ .k = .model });

        var x_buf = try Buffer.from(io, platform, x_sh, x_bytes, .{});
        defer x_buf.deinit();
        var w_buf = try Buffer.from(io, platform, w_sh, w_bytes, .{});
        defer w_buf.deinit();
        var s_buf = try Buffer.from(io, platform, s_sh, s_bytes, .{});
        defer s_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return zml.nn.scaledDot(x, w, null, s, .bf16, .k, .{});
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_sh),
            Tensor.fromShape(w_sh),
            Tensor.fromShape(s_sh),
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_bytes, .dtype = .f8e8m0, .n_scales = sn, .k_scales = sk, .block_n = 32, .block_k = 32 },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = true,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.25, .rtol = 0.03, .min_close_fraction = 0.999 });
    }
}

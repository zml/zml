//! Tier 2 E2E Tests: Boundary Value Analysis & Corner Cases across F1–F10 on TPU v7x.
//! Covers M=1,3,6,48,288; N=2112; K<bk; K%bk!=0; zero rows/blocks/scales; subnormals;
//! large dynamic range; saturation; [N/bn_s, K/bk] divCeil; asymmetric dtypes; fallback.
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

fn allocPatternedF64(allocator: std.mem.Allocator, seed: u64, count: usize, lo: f64, hi: f64) ![]f64 {
    const buf = try allocator.alloc(f64, count);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const span = hi - lo;
    for (buf) |*v| v.* = lo + rand.float(f64) * span;
    return buf;
}

fn toOracleOperandDType(dt: DataType) oracle.OperandDType {
    return switch (dt) {
        .f32 => .f32,
        .bf16 => .bf16,
        .f8e4m3fn => .f8e4m3fn,
        .f8e5m2 => .f8e5m2,
        .f4e2m1 => .f4e2m1_packed,
        else => unreachable,
    };
}

fn toOracleScaleDType(dt: DataType) oracle.ScaleDType {
    return switch (dt) {
        .f32 => .f32,
        .bf16 => .bf16,
        .f8e8m0, .u8 => .f8e8m0,
        else => unreachable,
    };
}

fn toOracleActualDType(dt: DataType) oracle.ActualDType {
    return switch (dt) {
        .f32 => .f32,
        .bf16 => .bf16,
        else => unreachable,
    };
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

fn runScaledDotRaw(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    m: usize,
    n: usize,
    k: usize,
    lhs_dt: DataType,
    lhs_vals: []const f64,
    rhs_dt: DataType,
    rhs_vals: []const f64,
    lhs_scale_dt: ?DataType,
    lhs_scale_vals: ?[]const f64,
    rhs_scale_dt: DataType,
    rhs_scale_vals: []const f64,
    block_n: usize,
    block_k: usize,
    out_dt: DataType,
    tier3_bf16_dequant: bool,
    tol: oracle.Tolerance,
) !void {
    const scale_n = std.math.divCeil(usize, n, block_n) catch unreachable;
    const scale_k = std.math.divCeil(usize, k, block_k) catch unreachable;

    const lhs_bytes = try encodeBytes(allocator, lhs_dt, lhs_vals);
    defer allocator.free(lhs_bytes);
    const rhs_bytes = try encodeBytes(allocator, rhs_dt, rhs_vals);
    defer allocator.free(rhs_bytes);
    const rs_bytes = try encodeBytes(allocator, rhs_scale_dt, rhs_scale_vals);
    defer allocator.free(rs_bytes);

    const lhs_shape: Shape = .init(.{ .m = @as(i64, @intCast(m)), .k = @as(i64, @intCast(k)) }, lhs_dt);
    const rhs_shape: Shape = .init(.{ .n = @as(i64, @intCast(n)), .k = @as(i64, @intCast(k)) }, rhs_dt);
    const rs_shape: Shape = .init(.{ .n = @as(i64, @intCast(scale_n)), .k = @as(i64, @intCast(scale_k)) }, rhs_scale_dt);

    var lhs_buf = try Buffer.fromBytes(io, platform, lhs_shape, lhs_bytes);
    defer lhs_buf.deinit();
    var rhs_buf = try Buffer.fromBytes(io, platform, rhs_shape, rhs_bytes);
    defer rhs_buf.deinit();
    var rs_buf = try Buffer.fromBytes(io, platform, rs_shape, rs_bytes);
    defer rs_buf.deinit();

    if (lhs_scale_dt) |ls_dt| {
        const ls_vals = lhs_scale_vals.?;
        const ls_bytes = try encodeBytes(allocator, ls_dt, ls_vals);
        defer allocator.free(ls_bytes);
        const ls_shape: Shape = .init(.{ .m = @as(i64, @intCast(m)), .k = @as(i64, @intCast(scale_k)) }, ls_dt);
        var ls_buf = try Buffer.fromBytes(io, platform, ls_shape, ls_bytes);
        defer ls_buf.deinit();

        const Local = struct {
            fn call(l: Tensor, r: Tensor, ls: Tensor, rs: Tensor, dt: DataType) Tensor {
                return zml.nn.scaledDot(l, r, ls, rs, dt, .k, .{ .rhs_scale_swizzled = false });
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(lhs_shape),
            Tensor.fromShape(rhs_shape),
            Tensor.fromShape(ls_shape),
            Tensor.fromShape(rs_shape),
            out_dt,
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, ls_buf, rs_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = lhs_bytes,
            .lhs_dtype = toOracleOperandDType(lhs_dt),
            .lhs_scale = .{ .bytes = ls_bytes, .dtype = toOracleScaleDType(ls_dt), .n_scales = m, .k_scales = scale_k, .block_n = 1, .block_k = block_k },
            .rhs_bytes = rhs_bytes,
            .rhs_dtype = toOracleOperandDType(rhs_dt),
            .rhs_scale = .{ .bytes = rs_bytes, .dtype = toOracleScaleDType(rhs_scale_dt), .n_scales = scale_n, .k_scales = scale_k, .block_n = block_n, .block_k = block_k },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = tier3_bf16_dequant,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), toOracleActualDType(out_dt), expected, tol);
    } else {
        const Local = struct {
            fn call(l: Tensor, r: Tensor, rs: Tensor, dt: DataType) Tensor {
                return zml.nn.scaledDot(l, r, null, rs, dt, .k, .{ .rhs_scale_swizzled = false });
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(lhs_shape),
            Tensor.fromShape(rhs_shape),
            Tensor.fromShape(rs_shape),
            out_dt,
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, rs_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = lhs_bytes,
            .lhs_dtype = toOracleOperandDType(lhs_dt),
            .rhs_bytes = rhs_bytes,
            .rhs_dtype = toOracleOperandDType(rhs_dt),
            .rhs_scale = .{ .bytes = rs_bytes, .dtype = toOracleScaleDType(rhs_scale_dt), .n_scales = scale_n, .k_scales = scale_k, .block_n = block_n, .block_k = block_k },
            .mode = .quantized_contract,
            .online_bk = block_k,
            .tier3_bf16_dequant = tier3_bf16_dequant,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), toOracleActualDType(out_dt), expected, tol);
    }
}

// ===========================================================================
// F1 Boundary: dotGeneralWithDType / dotWithDType — 5 tests
// ===========================================================================

test "T2 F1.1..F1.5 dotGeneralWithDType/dotWithDType M=1, N=2112, K=1, zeros, and cancellation" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Local = struct {
        fn call(l: Tensor, r: Tensor) Tensor {
            return l.dotWithDType(r, .k, .f32);
        }
    };

    inline for (.{
        .{ .m = @as(usize, 1), .n = @as(usize, 64), .k = @as(usize, 256), .mode = @as(u8, 0), .seed = @as(u64, 2101) },
        .{ .m = @as(usize, 6), .n = @as(usize, 2112), .k = @as(usize, 128), .mode = @as(u8, 0), .seed = @as(u64, 2102) },
        .{ .m = @as(usize, 16), .n = @as(usize, 32), .k = @as(usize, 1), .mode = @as(u8, 0), .seed = @as(u64, 2103) },
        .{ .m = @as(usize, 16), .n = @as(usize, 64), .k = @as(usize, 256), .mode = @as(u8, 1), .seed = @as(u64, 2104) }, // all zeros
        .{ .m = @as(usize, 8), .n = @as(usize, 16), .k = @as(usize, 256), .mode = @as(u8, 2), .seed = @as(u64, 2105) }, // alternating cancellation
    }) |tc| {
        const l_vals = try allocPatternedF64(allocator, tc.seed, tc.m * tc.k, -2.0, 2.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, tc.seed + 1, tc.n * tc.k, -2.0, 2.0);
        defer allocator.free(r_vals);

        if (tc.mode == 1) {
            @memset(l_vals, 0.0);
        } else if (tc.mode == 2) {
            for (l_vals, 0..) |*v, idx| v.* = if (idx % 2 == 0) 448.0 else -448.0;
            for (r_vals) |*v| v.* = 1.0;
        }

        const l_bytes = try encodeBytes(allocator, .f8e4m3fn, l_vals);
        defer allocator.free(l_bytes);
        const r_bytes = try encodeBytes(allocator, .f8e4m3fn, r_vals);
        defer allocator.free(r_bytes);

        const l_shape: Shape = .init(.{ .m = tc.m, .k = tc.k }, .f8e4m3fn);
        const r_shape: Shape = .init(.{ .n = tc.n, .k = tc.k }, .f8e4m3fn);

        var l_buf = try Buffer.fromBytes(io, platform, l_shape, l_bytes);
        defer l_buf.deinit();
        var r_buf = try Buffer.fromBytes(io, platform, r_shape, r_bytes);
        defer r_buf.deinit();

        var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(l_shape), Tensor.fromShape(r_shape) }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ l_buf, r_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = tc.m,
            .n = tc.n,
            .k = tc.k,
            .lhs_bytes = l_bytes,
            .lhs_dtype = .f8e4m3fn,
            .rhs_bytes = r_bytes,
            .rhs_dtype = .f8e4m3fn,
            .mode = .unquantized_math,
        });
        defer allocator.free(expected);
        const tol: oracle.Tolerance = if (tc.mode != 0)
            .{ .atol = 0.0, .rtol = 0.0, .min_close_fraction = 1.0 }
        else if (tc.m == 1)
            .{ .atol = 1e-4, .rtol = 1e-3, .min_close_fraction = 1.0 }
        else
            .{ .atol = 0.5, .rtol = 0.03, .min_close_fraction = 0.999 };
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, tol);
    }
}

// ===========================================================================
// F2 Boundary: Scheme.accepts / classify edge cases — 10 tests
// ===========================================================================

test "T2 F2.1..F2.10 Scheme.accepts and classify boundary cases for fp8_block256 and fp8_block512" {
    _ = try requireTpu();

    // Non-256-aligned N=2112 with divCeil
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block256), Quantization.Scheme.classify(
        .init(.{ .n = 2112, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 9, .k = 2 }, .f32),
    ));
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block512), Quantization.Scheme.classify(
        .init(.{ .n = 2112, .k = 1024 }, .f8e4m3fn),
        .init(.{ .n = 5, .k = 2 }, .f32),
    ));
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block256), Quantization.Scheme.classify(
        .init(.{ .n = 2112, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 2112, .k = 2 }, .f32),
    ));
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block512), Quantization.Scheme.classify(
        .init(.{ .n = 2112, .k = 1024 }, .f8e4m3fn),
        .init(.{ .n = 2112, .k = 2 }, .bf16),
    ));

    // Positive divCeil support for partial trailing K-blocks (K < bk and K % bk != 0) per M1 Scheme.accepts
    try std.testing.expect(Quantization.Scheme.fp8_block256.accepts(
        .init(.{ .n = 256, .k = 128 }, .f8e4m3fn),
        .init(.{ .n = 256, .k = 1 }, .f32),
    ));
    try std.testing.expect(Quantization.Scheme.fp8_block512.accepts(
        .init(.{ .n = 512, .k = 256 }, .f8e4m3fn),
        .init(.{ .n = 512, .k = 1 }, .f32),
    ));
    try std.testing.expect(Quantization.Scheme.fp8_block256.accepts(
        .init(.{ .n = 256, .k = 384 }, .f8e4m3fn),
        .init(.{ .n = 256, .k = 2 }, .f32),
    ));
    try std.testing.expect(Quantization.Scheme.fp8_block512.accepts(
        .init(.{ .n = 512, .k = 768 }, .f8e4m3fn),
        .init(.{ .n = 512, .k = 2 }, .f32),
    ));

    // Genuine negative rejections: wrong scale.dim(1), wrong scale.dim(0), .f8e8m0 scale dtype, rank-3 weight, scale.count() == 1
    try std.testing.expect(!Quantization.Scheme.fp8_block256.accepts(
        .init(.{ .n = 256, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 256, .k = 3 }, .f32),
    ));
    try std.testing.expect(!Quantization.Scheme.fp8_block512.accepts(
        .init(.{ .n = 512, .k = 1024 }, .f8e4m3fn),
        .init(.{ .n = 512, .k = 3 }, .f32),
    ));
    try std.testing.expect(!Quantization.Scheme.fp8_block256.accepts(
        .init(.{ .n = 256, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 2, .k = 2 }, .f32),
    ));
    try std.testing.expect(!Quantization.Scheme.fp8_block256.accepts(
        .init(.{ .n = 256, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 256, .k = 2 }, .f8e8m0),
    ));
    try std.testing.expect(!Quantization.Scheme.fp8_block512.accepts(
        .init(.{ .n = 512, .k = 1024 }, .f8e4m3fn),
        .init(.{ .n = 512, .k = 2 }, .f8e8m0),
    ));
    try std.testing.expect(!Quantization.Scheme.fp8_block256.accepts(
        .init(.{ .b = 2, .n = 256, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 256, .k = 2 }, .f32),
    ));
    try std.testing.expect(!Quantization.Scheme.fp8_block256.accepts(
        .init(.{ .n = 1, .k = 256 }, .f8e4m3fn),
        .init(.{ .n = 1, .k = 1 }, .f32),
    ));
    try std.testing.expect(!Quantization.Scheme.fp8_block512.accepts(
        .init(.{ .n = 1, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 1, .k = 1 }, .f32),
    ));

    // [1, 1] scale must classify as per_tensor, not block256/512; bf16 weight rejected
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_per_tensor), Quantization.Scheme.classify(
        .init(.{ .n = 256, .k = 256 }, .f8e4m3fn),
        .init(.{ .n = 1, .k = 1 }, .f32),
    ));
    try std.testing.expectEqual(@as(?Quantization.Scheme, null), Quantization.Scheme.classify(
        .init(.{ .n = 256, .k = 512 }, .bf16),
        .init(.{ .n = 256, .k = 2 }, .f32),
    ));
}

// ===========================================================================
// F3 & F4 Boundary: quantizeInput & requantizeWeight edge cases — 10 tests
// ===========================================================================

test "T2 F3.1..F3.5 quantizeInput zero-row, subnormal, large-range, M=1 per_tensor, and non-256 K per_channel" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct {
        scheme: Quantization.Scheme,
        m: usize,
        n: usize,
        k: usize,
        bk: usize,
        sn: usize,
        sk: usize,
        per_tensor: bool,
        kind: u64, // 0=zeros, 1=subnormals, 2=large_range, 3=normal
    };

    inline for (.{
        Case{ .scheme = .fp8_block256, .m = 4, .n = 64, .k = 512, .bk = 256, .sn = 64, .sk = 2, .per_tensor = false, .kind = 0 },
        Case{ .scheme = .fp8_block256, .m = 4, .n = 64, .k = 512, .bk = 256, .sn = 64, .sk = 2, .per_tensor = false, .kind = 1 },
        Case{ .scheme = .fp8_block512, .m = 4, .n = 64, .k = 1024, .bk = 512, .sn = 64, .sk = 2, .per_tensor = false, .kind = 2 },
        Case{ .scheme = .fp8_per_tensor, .m = 1, .n = 64, .k = 512, .bk = 512, .sn = 1, .sk = 1, .per_tensor = true, .kind = 3 },
        Case{ .scheme = .fp8_per_channel, .m = 3, .n = 64, .k = 300, .bk = 300, .sn = 64, .sk = 1, .per_tensor = false, .kind = 3 },
    }) |tc| {
        const x_vals = try allocPatternedF64(allocator, 2300 + tc.kind, tc.m * tc.k, -1.5, 1.5);
        defer allocator.free(x_vals);
        if (tc.kind == 0) {
            @memset(x_vals, 0.0);
        } else if (tc.kind == 1) {
            for (x_vals, 0..) |*v, idx| v.* = if (idx % 2 == 0) 1e-12 else -1e-20;
        } else if (tc.kind == 2) {
            for (x_vals, 0..) |*v, idx| {
                const row = idx / tc.k;
                v.* = if (row % 2 == 0) 1e4 else 1e-4;
            }
        }

        const w_vals = try allocPatternedF64(allocator, 2310 + tc.kind, tc.n * tc.k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ws_vals = try allocPatternedF64(allocator, 2320 + tc.kind, tc.sn * tc.sk, 0.5, 1.5);
        defer allocator.free(ws_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytes(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);

        const x_shape: Shape = .init(.{ .m = tc.m, .k = tc.k }, .bf16);
        const w_shape: Shape = .init(.{ .n = tc.n, .k = tc.k }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .n = tc.sn, .k = tc.sk }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_bytes);
        defer ws_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, ws: Tensor) Tensor {
                const q: Quantization = .{ .scheme = tc.scheme, .scales = ws };
                const tpu_p = zml.Compiler.current().platform;
                const linear: Linear = .{ .weight = w, .tag = Shape.toTag(.k), .quantization = q };
                if (tc.scheme == .fp8_block256 or tc.scheme == .fp8_block512) {
                    if (zml.quantization.quantizeInput(q, x, Shape.toTag(.k), tpu_p) != null) {
                        @panic("expected null quantizeInput for fp8_block256/512 on .tpu");
                    }
                    const qi = zml.quantization.quantizeBlockFp8(x, .k, tc.bk, .f8e4m3fn, .f32);
                    return linear.forwardQuantized(qi, .f32);
                }
                const qi = zml.quantization.quantizeInput(q, x, Shape.toTag(.k), tpu_p) orelse
                    @panic("expected non-null quantizeInput for fp8_per_channel/per_tensor on .tpu");
                return linear.forwardQuantized(qi, .f32);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
        }, .{});
        defer exe.deinit();

        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = tc.m,
            .n = tc.n,
            .k = tc.k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{
                .bytes = ws_bytes,
                .dtype = .f32,
                .n_scales = tc.sn,
                .k_scales = tc.sk,
                .block_n = if (tc.per_tensor) tc.n else 1,
                .block_k = tc.bk,
            },
            .mode = .quantized_contract,
            .online_bk = tc.bk,
            .online_per_tensor = false,
            .online_floor_min = 4.48e-28,
        });
        defer allocator.free(expected);

        if (tc.kind == 2) {
            // Split 1e4 rows {0, 2} from 1e-4 rows {1, 3} so large rows never mask FTZ on small rows.
            const rows_large = [_]usize{ 0, 2 };
            const rows_small = [_]usize{ 1, 3 };
            const exp_large = try allocator.alloc(f64, rows_large.len * tc.n);
            defer allocator.free(exp_large);
            const exp_small = try allocator.alloc(f64, rows_small.len * tc.n);
            defer allocator.free(exp_small);
            for (rows_large, 0..) |r, idx| @memcpy(exp_large[idx * tc.n ..][0..tc.n], expected[r * tc.n ..][0..tc.n]);
            for (rows_small, 0..) |r, idx| @memcpy(exp_small[idx * tc.n ..][0..tc.n], expected[r * tc.n ..][0..tc.n]);
            _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .f32, tc.n, &rows_large, exp_large, .{ .atol = 4096.0, .rtol = 0.03, .min_close_fraction = 0.999 });
            _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .f32, tc.n, &rows_small, exp_small, .{ .atol = 5e-4, .rtol = 0.03, .min_close_fraction = 1.0 });
        } else {
            const tol: oracle.Tolerance = switch (tc.kind) {
                0 => .{ .atol = 0.0, .rtol = 0.0, .min_close_fraction = 1.0 },
                1 => .{ .atol = 1e-12, .rtol = 5e-2, .min_close_fraction = 1.0 },
                else => .{ .atol = 0.5, .rtol = 0.04, .min_close_fraction = 0.995 },
            };
            _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, tol);
        }
    }
}

test "T2 F4.1..F4.5 requantizeWeight fallback (K<bk, K%bk!=0), N=2112 divCeil, zeros, and dynamic range" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct {
        n: usize,
        k: usize,
        src_bn: usize,
        src_bk: usize,
        target: fixtures.RequantizeTarget,
        expect_scheme: Quantization.Scheme,
        zeros: bool,
        dyn_range: bool,
    };

    inline for (.{
        Case{ .n = 256, .k = 128, .src_bn = 128, .src_bk = 128, .target = .fp8_block256, .expect_scheme = .fp8_per_channel, .zeros = false, .dyn_range = false },
        Case{ .n = 128, .k = 768, .src_bn = 128, .src_bk = 128, .target = .fp8_block512, .expect_scheme = .fp8_per_channel, .zeros = false, .dyn_range = false },
        Case{ .n = 2112, .k = 512, .src_bn = 128, .src_bk = 128, .target = .fp8_block256, .expect_scheme = .fp8_block256, .zeros = false, .dyn_range = false },
        Case{ .n = 256, .k = 512, .src_bn = 128, .src_bk = 128, .target = .fp8_block256, .expect_scheme = .fp8_block256, .zeros = true, .dyn_range = false },
        Case{ .n = 256, .k = 512, .src_bn = 128, .src_bk = 128, .target = .fp8_block256, .expect_scheme = .fp8_block256, .zeros = false, .dyn_range = true },
    }) |tc| {
        const m: usize = 6;
        const sn = std.math.divCeil(usize, tc.n, tc.src_bn) catch unreachable;
        const sk = std.math.divCeil(usize, tc.k, tc.src_bk) catch unreachable;

        const x_vals = try allocPatternedF64(allocator, 2401, m * tc.k, -0.5, 0.5);
        defer allocator.free(x_vals);
        const w_vals = try allocPatternedF64(allocator, 2402, tc.n * tc.k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const s_vals = try allocPatternedF64(allocator, 2403, sn * sk, 0.05, 0.25);
        defer allocator.free(s_vals);

        if (tc.zeros) {
            @memset(w_vals, 0.0);
        } else if (tc.dyn_range) {
            // Alternate 1e-4 and 1e2 across 128-row N blocks so each row preserves its 1e6x scale range.
            for (0..sn) |si| {
                const row_scale: f64 = if (si % 2 == 0) 1e-4 else 1e2;
                for (0..sk) |ki| s_vals[si * sk + ki] = row_scale;
            }
        }

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytes(allocator, .f32, s_vals);
        defer allocator.free(s_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = tc.k }, .bf16);
        const w_shape: Shape = .init(.{ .n = tc.n, .k = tc.k }, .f8e4m3fn);
        const s_shape: Shape = .init(.{ .n = sn, .k = sk }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_shape, s_bytes);
        defer s_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                const req = fixtures.requantizeWeight(w, s, .fp8_block128, tc.target, true);
                if (req.scheme != tc.expect_scheme) @panic("unexpected requantizeWeight fallback scheme");
                const linear: Linear = .{
                    .weight = req.weight,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = req.scheme, .scales = req.scale },
                };
                return linear.forward(x, .bf16);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(s_shape),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = tc.n,
            .k = tc.k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = s_bytes, .dtype = .f32, .n_scales = sn, .k_scales = sk, .block_n = tc.src_bn, .block_k = tc.src_bk },
            .mode = .unquantized_math,
        });
        defer allocator.free(expected);
        if (tc.dyn_range) {
            // Verify small (1e-4) and large (1e2) row bands independently so large rows never mask FTZ on small rows.
            const half_n = tc.n / 2;
            const act_small = try allocator.alloc(u8, m * half_n * 2);
            defer allocator.free(act_small);
            const exp_small = try allocator.alloc(f64, m * half_n);
            defer allocator.free(exp_small);
            const act_large = try allocator.alloc(u8, m * half_n * 2);
            defer allocator.free(act_large);
            const exp_large = try allocator.alloc(f64, m * half_n);
            defer allocator.free(exp_large);
            const raw = out_sl.constData();
            for (0..m) |mi| {
                @memcpy(act_small[mi * half_n * 2 ..][0 .. half_n * 2], raw[mi * tc.n * 2 ..][0 .. half_n * 2]);
                @memcpy(exp_small[mi * half_n ..][0..half_n], expected[mi * tc.n ..][0..half_n]);
                @memcpy(act_large[mi * half_n * 2 ..][0 .. half_n * 2], raw[(mi * tc.n + half_n) * 2 ..][0 .. half_n * 2]);
                @memcpy(exp_large[mi * half_n ..][0..half_n], expected[mi * tc.n + half_n ..][0..half_n]);
            }
            _ = try oracle.expectCloseF64(allocator, act_small, .bf16, exp_small, .{ .atol = 5e-4, .rtol = 0.15, .min_close_fraction = 0.995 });
            _ = try oracle.expectCloseF64(allocator, act_large, .bf16, exp_large, .{ .atol = 100.0, .rtol = 0.15, .min_close_fraction = 0.995 });
        } else {
            const tol: oracle.Tolerance = if (tc.zeros)
                .{ .atol = 0.0, .rtol = 0.0, .min_close_fraction = 1.0 }
            else
                .{ .atol = 0.25, .rtol = 0.10, .min_close_fraction = 0.995 };
            _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, tol);
        }
    }
}

// ===========================================================================
// F5, F6, F7, F8 Boundary: M=1,3,6,48,288, N=2112, K%bk!=0, zeros, subnormals,
// dynamic range, saturation, [N/bn_s, K/bk] divCeil, asymmetric dtypes
// ===========================================================================

test "T2 F5/F8 Decode boundary M=1,3,6,48,288 and N=2112 across bk=256/512" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    inline for (.{
        .{ .m = @as(usize, 1), .n = @as(usize, 2112), .k = @as(usize, 512), .bk = @as(usize, 256), .seed = @as(u64, 2501) },
        .{ .m = @as(usize, 3), .n = @as(usize, 2112), .k = @as(usize, 512), .bk = @as(usize, 256), .seed = @as(u64, 2502) },
        .{ .m = @as(usize, 6), .n = @as(usize, 2112), .k = @as(usize, 1024), .bk = @as(usize, 512), .seed = @as(u64, 2503) },
        .{ .m = @as(usize, 48), .n = @as(usize, 2112), .k = @as(usize, 512), .bk = @as(usize, 256), .seed = @as(u64, 2504) },
        .{ .m = @as(usize, 288), .n = @as(usize, 2112), .k = @as(usize, 1024), .bk = @as(usize, 512), .seed = @as(u64, 2505) },
        .{ .m = @as(usize, 3), .n = @as(usize, 300), .k = @as(usize, 384), .bk = @as(usize, 256), .seed = @as(u64, 2506) }, // K % bk != 0
        .{ .m = @as(usize, 6), .n = @as(usize, 300), .k = @as(usize, 768), .bk = @as(usize, 512), .seed = @as(u64, 2507) }, // K % bk != 0
    }) |tc| {
        const sk = std.math.divCeil(usize, tc.k, tc.bk) catch unreachable;
        const l_vals = try allocPatternedF64(allocator, tc.seed, tc.m * tc.k, -1.5, 1.5);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, tc.seed + 1, tc.n * tc.k, -1.5, 1.5);
        defer allocator.free(r_vals);
        const rs_vals = try allocPatternedF64(allocator, tc.seed + 2, tc.n * sk, 0.25, 1.5);
        defer allocator.free(rs_vals);

        try runScaledDotRaw(
            allocator,
            io,
            platform,
            tc.m,
            tc.n,
            tc.k,
            .bf16,
            l_vals,
            .f8e4m3fn,
            r_vals,
            null,
            null,
            .f32,
            rs_vals,
            1,
            tc.bk,
            .bf16,
            false,
            .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 },
        );
    }
}

test "T2 F6/F7 Zeros, subnormals, large dynamic range, overflow clamp, [N/bn_s, K/bk] divCeil, asymmetric dtypes" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. All-zero lhs row, zero rhs block, and zero scale entries -> exact zeros, no NaN/Inf
    {
        const m: usize = 4;
        const n: usize = 64;
        const k: usize = 512;
        const l_vals = try allocPatternedF64(allocator, 2601, m * k, -1.5, 1.5);
        defer allocator.free(l_vals);
        @memset(l_vals[0..k], 0.0); // row 0 all zero
        const r_vals = try allocPatternedF64(allocator, 2602, n * k, -1.5, 1.5);
        defer allocator.free(r_vals);
        @memset(r_vals[0..256], 0.0); // block (0,0) all zero
        const rs_vals = try allocPatternedF64(allocator, 2603, n * 2, 0.5, 1.5);
        defer allocator.free(rs_vals);
        rs_vals[2] = 0.0; // zero scale entry on row 1, blk 0
        rs_vals[3] = 0.0; // row 1 fully zero-scaled

        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 1, 256, .f32, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // 2. Subnormal FP8 values (M * 2^-9) and tiny scales (1e-12)
    {
        const m: usize = 8;
        const n: usize = 64;
        const k: usize = 256;
        const l_vals = try allocPatternedF64(allocator, 2604, m * k, -3.0 * std.math.ldexp(@as(f64, 1.0), -9), 3.0 * std.math.ldexp(@as(f64, 1.0), -9));
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2605, n * k, -7.0 * std.math.ldexp(@as(f64, 1.0), -9), 7.0 * std.math.ldexp(@as(f64, 1.0), -9));
        defer allocator.free(r_vals);
        const rs_vals = try allocator.alloc(f64, n);
        defer allocator.free(rs_vals);
        @memset(rs_vals, 1e-12);
        const ls_vals = try allocator.alloc(f64, m);
        defer allocator.free(ls_vals);
        @memset(ls_vals, 1e-12);

        try runScaledDotRaw(allocator, io, platform, m, n, k, .f8e4m3fn, l_vals, .f8e4m3fn, r_vals, .f32, ls_vals, .f32, rs_vals, 1, 256, .f32, false, .{ .atol = 1e-26, .rtol = 5e-3, .min_close_fraction = 1.0 });
    }

    // 3. Large dynamic range across adjacent K-blocks (1e-6 vs 1e4) + 1e20 overflow-safe scale
    {
        const m: usize = 8;
        const n: usize = 64;
        const k: usize = 512;
        const l_vals = try allocPatternedF64(allocator, 2606, m * k, 0.5, 1.5);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2607, n * k, 0.5, 1.5);
        defer allocator.free(r_vals);
        const rs_vals = try allocator.alloc(f64, n * 2);
        defer allocator.free(rs_vals);
        for (0..n) |ni| {
            rs_vals[ni * 2 + 0] = 1e-6;
            rs_vals[ni * 2 + 1] = 1e4;
        }
        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 1, 256, .f32, false, .{ .atol = 1.0, .rtol = 3e-2, .min_close_fraction = 0.999 });

        // Huge activation values (480.0 / 1e20 -> online quant clamps to [-448, 448], no NaN/Inf)
        for (l_vals, 0..) |*v, idx| v.* = if (idx % 2 == 0) 480.0 else -1e20;
        @memset(rs_vals, 1e-18);
        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 1, 256, .f32, false, .{ .atol = 5e-2, .rtol = 5e-2, .min_close_fraction = 0.99 });
    }

    // 4. 2D [N/bn_s, K/bk] divCeil (N=300, bn_s=256 -> scale_n=2) vs [N, K/bk]
    {
        const m: usize = 16;
        const n: usize = 300;
        const k: usize = 512;
        const l_vals = try allocPatternedF64(allocator, 2608, m * k, -1.5, 1.5);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2609, n * k, -1.5, 1.5);
        defer allocator.free(r_vals);
        const rs_vals = try allocPatternedF64(allocator, 2610, 2 * 2, 0.25, 1.5);
        defer allocator.free(rs_vals);
        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 256, 256, .bf16, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // 5. Asymmetric dtypes: f32 x f8e4m3fn, f8e4m3fn x f8e5m2, bf16 x f8e5m2
    {
        const m: usize = 16;
        const n: usize = 128;
        const k: usize = 512;
        const l_vals = try allocPatternedF64(allocator, 2611, m * k, -1.5, 1.5);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2612, n * k, -1.5, 1.5);
        defer allocator.free(r_vals);
        const ls_vals = try allocPatternedF64(allocator, 2613, m * 2, 0.5, 1.5);
        defer allocator.free(ls_vals);
        const rs_vals = try allocPatternedF64(allocator, 2614, n * 2, 0.5, 1.5);
        defer allocator.free(rs_vals);

        try runScaledDotRaw(allocator, io, platform, m, n, k, .f32, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 1, 256, .f32, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
        try runScaledDotRaw(allocator, io, platform, m, n, k, .f8e4m3fn, l_vals, .f8e5m2, r_vals, .f32, ls_vals, .f32, rs_vals, 1, 256, .f32, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
        // Online bf16 x f8e5m2 quantizes lhs to f8e5m2 (max 57344.0) matching blockwise_fp8.zig/tests.zig.
        {
            const l_bytes = try encodeBytes(allocator, .bf16, l_vals);
            defer allocator.free(l_bytes);
            const r_bytes = try encodeBytes(allocator, .f8e5m2, r_vals);
            defer allocator.free(r_bytes);
            const rs_bytes = try encodeBytes(allocator, .f32, rs_vals);
            defer allocator.free(rs_bytes);

            const l_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
            const r_shape: Shape = .init(.{ .n = n, .k = k }, .f8e5m2);
            const rs_shape: Shape = .init(.{ .n = n, .k = 2 }, .f32);
            var l_buf = try Buffer.fromBytes(io, platform, l_shape, l_bytes);
            defer l_buf.deinit();
            var r_buf = try Buffer.fromBytes(io, platform, r_shape, r_bytes);
            defer r_buf.deinit();
            var rs_buf = try Buffer.fromBytes(io, platform, rs_shape, rs_bytes);
            defer rs_buf.deinit();

            const Local = struct {
                fn call(l: Tensor, r: Tensor, rs: Tensor) Tensor {
                    return zml.nn.scaledDot(l, r, null, rs, .bf16, .k, .{ .rhs_scale_swizzled = false });
                }
            };
            var exe = try platform.compileFn(allocator, io, Local.call, .{
                Tensor.fromShape(l_shape),
                Tensor.fromShape(r_shape),
                Tensor.fromShape(rs_shape),
            }, .{});
            defer exe.deinit();
            var out_buf = try exe.eval(allocator, io, .{ l_buf, r_buf, rs_buf });
            defer out_buf.deinit();
            var out_sl = try out_buf.toSliceAlloc(allocator, io);
            defer out_sl.free(allocator);

            const expected = try oracle.computeScaledDotOracle(allocator, .{
                .m = m,
                .n = n,
                .k = k,
                .lhs_bytes = l_bytes,
                .lhs_dtype = .bf16,
                .rhs_bytes = r_bytes,
                .rhs_dtype = .f8e5m2,
                .rhs_scale = .{ .bytes = rs_bytes, .dtype = .f32, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 256 },
                .mode = .quantized_contract,
                .online_bk = 256,
                .online_q_dtype = .f8e5m2,
            });
            defer allocator.free(expected);
            _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
        }
    }
}

test "T2 F9 Boundary: Tier 3 subnormals + E8M0 0x00, mxfp4 odd N, block32 M=1 bf16, block128 K<128, zero blocks" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Tier 3 fp8_block32 E8M0 0x00 min scale (2^-127)
    {
        const m: usize = 3;
        const n: usize = 128;
        const k: usize = 64;
        const l_vals = try allocPatternedF64(allocator, 2901, m * k, -1.0, 1.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2902, n * k, -1.0, 1.0);
        defer allocator.free(r_vals);
        const rs_vals = try allocator.alloc(f64, n * 2);
        defer allocator.free(rs_vals);
        @memset(rs_vals, 0.0); // encodes E8M0 0x00 -> 2^-127

        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f8e8m0, rs_vals, 1, 32, .f32, true, .{ .atol = 1e-36, .rtol = 3e-2, .min_close_fraction = 1.0 });
    }

    // 2. Tier 3 partial fp8_block128 tile (N=192, K=192 -> scale [2, 2] divCeil)
    {
        const m: usize = 3;
        const n: usize = 192;
        const k: usize = 192;
        const l_vals = try allocPatternedF64(allocator, 2903, m * k, -1.0, 1.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2904, n * k, -1.0, 1.0);
        defer allocator.free(r_vals);
        const rs_vals = try allocPatternedF64(allocator, 2905, 2 * 2, 0.25, 1.5);
        defer allocator.free(rs_vals);

        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 128, 128, .bf16, true, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });
    }

    // 3. Tier 3 mxfp4 (packed .f4e2m1) with E8M0 0x00 on half the blocks + odd N=33
    {
        const m: usize = 5;
        const n: usize = 33;
        const k: usize = 64;
        const l_vals = try allocPatternedF64(allocator, 2911, m * k, -1.0, 1.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2912, n * k, -2.0, 2.0);
        defer allocator.free(r_vals);
        const rs_vals = try allocator.alloc(f64, n * 2);
        defer allocator.free(rs_vals);
        for (0..n) |ni| {
            rs_vals[ni * 2 + 0] = 0.0; // E8M0 0x00 -> 2^-127
            rs_vals[ni * 2 + 1] = 0.5;
        }

        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f4e2m1, r_vals, null, null, .f8e8m0, rs_vals, 1, 32, .f32, true, .{ .atol = 0.05, .rtol = 0.03, .min_close_fraction = 1.0 });
    }

    // 4. Tier 3 fp8_block32 with M=1 decode + .bf16 scales (N=64, K=64 -> scale [2, 2])
    {
        const m: usize = 1;
        const n: usize = 64;
        const k: usize = 64;
        const l_vals = try allocPatternedF64(allocator, 2913, m * k, -1.0, 1.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2914, n * k, -1.0, 1.0);
        defer allocator.free(r_vals);
        const rs_vals = try allocPatternedF64(allocator, 2915, 2 * 2, 0.25, 1.5);
        defer allocator.free(rs_vals);

        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .bf16, rs_vals, 32, 32, .bf16, true, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });
    }

    // 5. Tier 3 fp8_block128 with K < 128 (K=32) & non-aligned N=300 (divCeil -> scale [3, 1])
    {
        const m: usize = 5;
        const n: usize = 300;
        const k: usize = 32;
        const l_vals = try allocPatternedF64(allocator, 2916, m * k, -1.0, 1.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2917, n * k, -1.0, 1.0);
        defer allocator.free(r_vals);
        const rs_vals = try allocPatternedF64(allocator, 2918, 3 * 1, 0.25, 1.5);
        defer allocator.free(rs_vals);

        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 128, 128, .bf16, true, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });
    }

    // 6. Tier 3 fp8_block128 with zero weight blocks & zero scale blocks
    {
        const m: usize = 4;
        const n: usize = 128;
        const k: usize = 256;
        const l_vals = try allocPatternedF64(allocator, 2919, m * k, -1.0, 1.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2920, n * k, -1.0, 1.0);
        defer allocator.free(r_vals);
        @memset(r_vals[0..k], 0.0); // zero row 0
        const rs_vals = try allocPatternedF64(allocator, 2921, 1 * 2, 0.25, 1.5);
        defer allocator.free(rs_vals);
        rs_vals[1] = 0.0; // zero scale for K-block 1

        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f32, rs_vals, 128, 128, .f32, true, .{ .atol = 0.05, .rtol = 0.02, .min_close_fraction = 1.0 });
    }
}

test "T2 F10 Boundary: non-aligned TP col/row, 1D K%bk!=0, permuted Linear tag+bias, global_scale, multi-noncontracting" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Non-256-aligned M=17, N=2112 column-parallel TP sharding (divisible by 2 and 4)
    {
        const tp_size: i32 = @intCast(platform.devices.len);
        const logical = try Sharding.LogicalMesh.init(.{.model}, &.{.high_bandwidth}, &.{tp_size});
        const mesh: Sharding.Mesh = try .init("t2_tp", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

        const m: usize = 17;
        const n: usize = 2112;
        const k: usize = 512;
        const l_vals = try allocPatternedF64(allocator, 2906, m * k, -1.5, 1.5);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2907, n * k, -1.5, 1.5);
        defer allocator.free(r_vals);
        const rs_vals = try allocPatternedF64(allocator, 2908, n * 2, 0.25, 1.5);
        defer allocator.free(rs_vals);

        const l_bytes = try encodeBytes(allocator, .bf16, l_vals);
        defer allocator.free(l_bytes);
        const r_bytes = try encodeBytes(allocator, .f8e4m3fn, r_vals);
        defer allocator.free(r_bytes);
        const rs_bytes = try encodeBytes(allocator, .f32, rs_vals);
        defer allocator.free(rs_bytes);

        const l_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const r_shape: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const rs_shape: Shape = .init(.{ .n = n, .k = 2 }, .f32);
        var l_buf = try Buffer.fromBytes(io, platform, l_shape, l_bytes);
        defer l_buf.deinit();
        var r_buf = try Buffer.fromBytes(io, platform, r_shape, r_bytes);
        defer r_buf.deinit();
        var rs_buf = try Buffer.fromBytes(io, platform, rs_shape, rs_bytes);
        defer rs_buf.deinit();

        const Local = struct {
            const Inputs = struct { x: Tensor, w: Tensor, ws: Tensor };
            fn body(in: Inputs, _: Shape) Tensor {
                return zml.nn.scaledDot(in.x, in.w, null, in.ws, .bf16, .k, .{});
            }
            fn call(x: Tensor, w: Tensor, ws: Tensor, m_ptr: *const Sharding.Mesh) Tensor {
                const o_sh: Shape = .init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .bf16);
                return zml.ops.manualComputation(body, .{ .x = x, .w = w, .ws = ws }, o_sh, m_ptr, .{
                    .in_specs = .{ .x = .replicated, .w = .parse(.{ .n = .model }), .ws = .parse(.{ .n = .model }) },
                    .out_specs = .parse(.{ .n = .model }),
                });
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(l_shape),
            Tensor.fromShape(r_shape),
            Tensor.fromShape(rs_shape),
            &mesh,
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ l_buf, r_buf, rs_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = l_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = r_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = rs_bytes, .dtype = .f32, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = 256,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // 2. 1D vector lhs {.k=384} (non-256-aligned K % 256 != 0) x {.n=128, .k=384}
    {
        const n: usize = 128;
        const k: usize = 384;
        const x_vals = try allocPatternedF64(allocator, 2931, k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocPatternedF64(allocator, 2932, n * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ws_vals = try allocPatternedF64(allocator, 2933, n * 2, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytes(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);

        const x_shape: Shape = .init(.{ .k = k }, .bf16);
        const w_shape: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .n = n, .k = 2 }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_bytes);
        defer ws_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, ws: Tensor) Tensor {
                return zml.nn.scaledDot(x, w, null, ws, .bf16, .k, .{ .rhs_scale_swizzled = false });
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
        }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .n = n }, .bf16), exe.output_shapes[0]);
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = 1,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = ws_bytes, .dtype = .f32, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = 256,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // 3. Permuted Linear contracting tag (.d) with transposed weight {.d=512, .n=128} + bias
    {
        const m: usize = 7;
        const n: usize = 128;
        const k: usize = 512;
        const x_vals = try allocPatternedF64(allocator, 2934, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocPatternedF64(allocator, 2935, k * n, -1.0, 1.0);
        defer allocator.free(w_vals);
        const ws_vals = try allocPatternedF64(allocator, 2936, 2 * n, 0.25, 1.5);
        defer allocator.free(ws_vals);
        const b_vals = try allocPatternedF64(allocator, 2937, n, -0.5, 0.5);
        defer allocator.free(b_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytes(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);
        const b_bytes = try encodeBytes(allocator, .bf16, b_vals);
        defer allocator.free(b_bytes);

        const x_shape: Shape = .init(.{ .m = m, .d = k }, .bf16);
        const w_shape: Shape = .init(.{ .d = k, .n = n }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .d = 2, .n = n }, .f32);
        const b_shape: Shape = .init(.{ .n = n }, .bf16);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_bytes);
        defer ws_buf.deinit();
        var b_buf = try Buffer.fromBytes(io, platform, b_shape, b_bytes);
        defer b_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, ws: Tensor, b: Tensor) Tensor {
                const layer: Linear = .{
                    .weight = w,
                    .bias = b,
                    .tag = Shape.toTag(.d),
                    .quantization = .{ .scheme = .fp8_block256, .scales = ws, .swizzled_scales = false },
                };
                return layer.forward(x, .bf16);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
            Tensor.fromShape(b_shape),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf, b_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const w_nk = try allocator.alloc(f64, n * k);
        defer allocator.free(w_nk);
        for (0..k) |ki| for (0..n) |ni| {
            w_nk[ni * k + ki] = w_vals[ki * n + ni];
        };
        const ws_nk = try allocator.alloc(f64, n * 2);
        defer allocator.free(ws_nk);
        for (0..2) |kb| for (0..n) |ni| {
            ws_nk[ni * 2 + kb] = ws_vals[kb * n + ni];
        };

        const w_nk_bytes = try encodeBytes(allocator, .f8e4m3fn, w_nk);
        defer allocator.free(w_nk_bytes);
        const ws_nk_bytes = try encodeBytes(allocator, .f32, ws_nk);
        defer allocator.free(ws_nk_bytes);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_nk_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = ws_nk_bytes, .dtype = .f32, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = 256,
        });
        defer allocator.free(expected);
        for (0..m) |mi| for (0..n) |ni| {
            expected[mi * n + ni] += oracle.decodeElementF64(b_bytes, .bf16, ni);
        };
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // 4. Row-parallel TP M=17, N=300 via manualComputation + allReduceOnAxis (.model)
    {
        const tp_size: i32 = @intCast(platform.devices.len);
        const logical = try Sharding.LogicalMesh.init(.{.model}, &.{.high_bandwidth}, &.{tp_size});
        const mesh: Sharding.Mesh = try .init("t2_row_tp", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

        const m: usize = 17;
        const n: usize = 300;
        const k: usize = @intCast(256 * tp_size);
        const sk: usize = k / 256;

        const x_vals = try allocPatternedF64(allocator, 2938, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocPatternedF64(allocator, 2939, n * k, -1.0, 1.0);
        defer allocator.free(w_vals);
        const ws_vals = try allocPatternedF64(allocator, 2940, n * sk, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytes(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_shape: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .n = n, .k = sk }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_bytes);
        defer ws_buf.deinit();

        const Local = struct {
            const Inputs = struct { x: Tensor, w: Tensor, ws: Tensor, mesh: *const Sharding.Mesh };
            fn body(in: Inputs, _: Shape) Tensor {
                const p = zml.nn.scaledDot(in.x, in.w, null, in.ws, .f32, .k, .{});
                return zml.ops.allReduceOnAxis(p, Tensor.add, in.mesh, .model).convert(.bf16);
            }
            fn call(x: Tensor, w: Tensor, ws: Tensor, m_ptr: *const Sharding.Mesh) Tensor {
                const o_sh: Shape = .init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .bf16);
                return zml.ops.manualComputation(body, .{ .x = x, .w = w, .ws = ws, .mesh = m_ptr }, o_sh, m_ptr, .{
                    .in_specs = .{ .x = .parse(.{ .k = .model }), .w = .parse(.{ .k = .model }), .ws = .parse(.{ .k = .model }) },
                    .out_specs = .replicated,
                });
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
            &mesh,
        }, .{ .meshes = &.{ platform.replicated_mesh, &mesh } });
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
            .rhs_scale = .{ .bytes = ws_bytes, .dtype = .f32, .n_scales = n, .k_scales = sk, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = k / @as(usize, @intCast(tp_size)),
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // 5. Linear.forward with small (1e-4) and large (1e3) global_scale + bias (.f32 out)
    inline for (.{ @as(f32, 1e-4), @as(f32, 1e3) }) |gs_val| {
        const m: usize = 5;
        const n: usize = 128;
        const k: usize = 512;
        const x_vals = try allocPatternedF64(allocator, 2941, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocPatternedF64(allocator, 2942, n * k, -1.0, 1.0);
        defer allocator.free(w_vals);
        const ws_vals = try allocPatternedF64(allocator, 2943, n * 2, 0.25, 1.5);
        defer allocator.free(ws_vals);
        const b_vals = try allocPatternedF64(allocator, 2944, n, -0.5, 0.5);
        defer allocator.free(b_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytes(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);
        const b_bytes = try encodeBytes(allocator, .f32, b_vals);
        defer allocator.free(b_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_shape: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .n = n, .k = 2 }, .f32);
        const b_shape: Shape = .init(.{ .n = n }, .f32);
        const gs_shape: Shape = .init(.{}, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_bytes);
        defer ws_buf.deinit();
        var b_buf = try Buffer.fromBytes(io, platform, b_shape, b_bytes);
        defer b_buf.deinit();
        var gs_buf = try Buffer.fromBytes(io, platform, gs_shape, std.mem.asBytes(&gs_val));
        defer gs_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, ws: Tensor, b: Tensor, gs: Tensor) Tensor {
                const layer: Linear = .{
                    .weight = w,
                    .bias = b,
                    .tag = Shape.toTag(.k),
                    .quantization = .{
                        .scheme = .fp8_block256,
                        .scales = ws,
                        .global_scale = .{ .value = gs, .operation = .multiply },
                        .swizzled_scales = false,
                    },
                };
                return layer.forward(x, .f32);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
            Tensor.fromShape(b_shape),
            Tensor.fromShape(gs_shape),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf, b_buf, gs_buf });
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
            .rhs_scale = .{ .bytes = ws_bytes, .dtype = .f32, .n_scales = n, .k_scales = 2, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = 256,
        });
        defer allocator.free(expected);
        const mult: f64 = @floatCast(gs_val);
        for (0..m) |mi| for (0..n) |ni| {
            expected[mi * n + ni] = expected[mi * n + ni] * mult + oracle.decodeElementF64(b_bytes, .f32, ni);
        };
        const atol: f64 = if (gs_val < 1.0) 1e-3 else 600.0;
        const rtol: f64 = if (gs_val < 1.0) 3e-2 else 0.04;
        const min_cf: f64 = if (gs_val < 1.0) 0.999 else 0.995;
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = atol, .rtol = rtol, .min_close_fraction = min_cf });
    }

    // 6. Multi-noncontracting RHS {.p=2, .k=512, .n=64} with non-aligned M=3 and .f32 out
    {
        const m: usize = 3;
        const p: usize = 2;
        const n_sub: usize = 64;
        const k: usize = 512;
        const n_flat = p * n_sub;

        const x_vals = try allocPatternedF64(allocator, 2945, m * k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocPatternedF64(allocator, 2946, p * n_sub * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ws_vals = try allocPatternedF64(allocator, 2947, p * 2 * n_sub, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_bytes = try encodeBytes(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytes(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_host_bytes = try encodeBytes(allocator, .f32, ws_vals);
        defer allocator.free(ws_host_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_shape: Shape = .init(.{ .p = p, .n = n_sub, .k = k }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .p = p, .k = 2, .n = n_sub }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_host_bytes);
        defer ws_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, ws: Tensor) Tensor {
                return zml.nn.scaledDot(x, w.transpose(.{ .p, .k, .n }), null, ws.transpose(.{ .p, .k, .n }), .f32, .k, .{ .rhs_scale_swizzled = false });
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
        }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .m = m, .p = p, .n = n_sub }, .f32), exe.output_shapes[0]);
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const ws_nk = try allocator.alloc(f64, n_flat * 2);
        defer allocator.free(ws_nk);
        for (0..p) |pi| for (0..2) |kb| for (0..n_sub) |ni| {
            ws_nk[(pi * n_sub + ni) * 2 + kb] = ws_vals[(pi * 2 + kb) * n_sub + ni];
        };
        const ws_bytes = try encodeBytes(allocator, .f32, ws_nk);
        defer allocator.free(ws_bytes);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n_flat,
            .k = k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = ws_bytes, .dtype = .f32, .n_scales = n_flat, .k_scales = 2, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = 256,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }
}

test "T2 W8A16 Boundary: decode/prefill regime crossover, fp8_block32 [32,32] ue8m0 + 0xFF->NaN, mxfp8, fp8_block128" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. Decode (M=6 <= 288) and Prefill (M=320 > 288) fp8_block32 [ceil(N/32), K/32] .u8/.f8e8m0
    inline for (.{ @as(usize, 6), @as(usize, 320) }) |m| {
        inline for (.{ DataType.u8, DataType.f8e8m0 }) |s_dt| {
            const n: usize = 320; // non-256 aligned N
            const k: usize = 512;
            const sn = (n + 31) / 32;
            const sk = (k + 31) / 32;
            const l_vals = try allocPatternedF64(allocator, 2930 + m, m * k, -1.0, 1.0);
            defer allocator.free(l_vals);
            const r_vals = try allocPatternedF64(allocator, 2940 + m, n * k, -1.0, 1.0);
            defer allocator.free(r_vals);
            const rs_vals = try allocPatternedF64(allocator, 2950 + m, sn * sk, 0.25, 2.0);
            defer allocator.free(rs_vals);

            try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, s_dt, rs_vals, 32, 32, .bf16, true, .{ .atol = 0.25, .rtol = 0.03, .min_close_fraction = 0.999 });
        }
    }

    // 2. mxfp8 (M=288 decode & M=300 prefill) + fp8_block128 (N=256, K=512, per-row & 2D)
    {
        const m: usize = 288;
        const n: usize = 256;
        const k: usize = 256;
        const l_vals = try allocPatternedF64(allocator, 2960, m * k, -1.0, 1.0);
        defer allocator.free(l_vals);
        const r_vals = try allocPatternedF64(allocator, 2961, n * k, -1.0, 1.0);
        defer allocator.free(r_vals);
        const rs_mx = try allocPatternedF64(allocator, 2962, n * (k / 32), 0.25, 2.0);
        defer allocator.free(rs_mx);
        try runScaledDotRaw(allocator, io, platform, m, n, k, .bf16, l_vals, .f8e4m3fn, r_vals, null, null, .f8e8m0, rs_mx, 1, 32, .f32, true, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });

        const l_vals_300 = try allocPatternedF64(allocator, 2964, 300 * k, -1.0, 1.0);
        defer allocator.free(l_vals_300);
        const rs_128 = try allocPatternedF64(allocator, 2963, (n / 128) * (k / 128), 0.25, 1.5);
        defer allocator.free(rs_128);
        try runScaledDotRaw(allocator, io, platform, 300, n, k, .bf16, l_vals_300, .f8e4m3fn, r_vals, null, null, .f32, rs_128, 128, 128, .bf16, true, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });
    }

    // 3. Targeted E8M0 0x00 -> 2^-127 and 0xFF -> NaN assertion on TPU via fp8_block32
    {
        const m: usize = 2;
        const n: usize = 64;
        const k: usize = 64;
        const l_vals = try allocator.alloc(f64, m * k);
        defer allocator.free(l_vals);
        @memset(l_vals, 1.0);
        const r_vals = try allocator.alloc(f64, n * k);
        defer allocator.free(r_vals);
        @memset(r_vals, 1.0);

        const l_bytes = try encodeBytes(allocator, .bf16, l_vals);
        defer allocator.free(l_bytes);
        const r_bytes = try encodeBytes(allocator, .f8e4m3fn, r_vals);
        defer allocator.free(r_bytes);
        // [sn=2, sk=2]: block(0,0)=0xFF (NaN), block(0,1)=127 (1.0), block(1,0)=0x00 (2^-127), block(1,1)=127 (1.0)
        const rs_raw_bytes = [_]u8{ 0xFF, 127, 0x00, 127 };

        const l_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const r_shape: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const rs_shape: Shape = .init(.{ .n = 2, .k = 2 }, .f8e8m0);

        var l_buf = try Buffer.fromBytes(io, platform, l_shape, l_bytes);
        defer l_buf.deinit();
        var r_buf = try Buffer.fromBytes(io, platform, r_shape, r_bytes);
        defer r_buf.deinit();
        var rs_buf = try Buffer.fromBytes(io, platform, rs_shape, &rs_raw_bytes);
        defer rs_buf.deinit();

        const Local = struct {
            fn call(l: Tensor, r: Tensor, rs: Tensor) Tensor {
                return zml.nn.scaledDot(l, r, null, rs, .f32, .k, .{ .rhs_scale_swizzled = false });
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(l_shape),
            Tensor.fromShape(r_shape),
            Tensor.fromShape(rs_shape),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ l_buf, r_buf, rs_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const out_f32 = out_sl.items(f32);
        for (0..m) |mi| {
            for (0..32) |ni| {
                try std.testing.expect(std.math.isNan(out_f32[mi * n + ni]));
            }
            for (32..n) |ni| {
                const v = out_f32[mi * n + ni];
                try std.testing.expect(std.math.isFinite(v));
                try std.testing.expectApproxEqAbs(@as(f32, 32.0), v, 1e-3);
            }
        }
    }
}

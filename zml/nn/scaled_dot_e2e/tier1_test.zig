//! Tier 1 E2E Tests: Happy-path Feature Coverage across F1–F10 on TPU v7x.
//! Derived strictly from `PROJECT.md § Feature Inventory & Interface Contracts`.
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
    for (buf) |*v| {
        v.* = lo + rand.float(f64) * span;
    }
    return buf;
}

fn allocPositiveScalesF64(allocator: std.mem.Allocator, seed: u64, count: usize, lo: f64, hi: f64) ![]f64 {
    return allocRandomF64(allocator, seed, count, lo, hi);
}

fn uploadEncoded(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    shape: Shape,
    vals: []const f64,
) !Buffer {
    return switch (shape.dtype()) {
        .f32 => blk: {
            const enc = try oracle.encodeSliceF32(allocator, vals);
            defer allocator.free(enc);
            break :blk try Buffer.fromBytes(io, platform, shape, std.mem.sliceAsBytes(enc));
        },
        .bf16 => blk: {
            const enc = try oracle.encodeSliceBF16(allocator, vals);
            defer allocator.free(enc);
            break :blk try Buffer.fromBytes(io, platform, shape, std.mem.sliceAsBytes(enc));
        },
        .f8e4m3fn => blk: {
            const enc = try oracle.encodeSliceF8E4M3FN(allocator, vals);
            defer allocator.free(enc);
            break :blk try Buffer.fromBytes(io, platform, shape, enc);
        },
        .f8e5m2 => blk: {
            const enc = try oracle.encodeSliceF8E5M2(allocator, vals);
            defer allocator.free(enc);
            break :blk try Buffer.fromBytes(io, platform, shape, enc);
        },
        .f8e8m0 => blk: {
            const enc = try oracle.encodeSliceE8M0(allocator, vals);
            defer allocator.free(enc);
            break :blk try Buffer.fromBytes(io, platform, shape, enc);
        },
        .f4e2m1 => blk: {
            const enc = try oracle.encodeSlicePackedF4E2M1(allocator, vals);
            defer allocator.free(enc);
            break :blk try Buffer.fromBytes(io, platform, shape, enc);
        },
        else => unreachable,
    };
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

fn encodeBytesForOracle(allocator: std.mem.Allocator, dt: DataType, vals: []const f64) ![]u8 {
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

fn runScaledDot2DCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    seed: u64,
    m: usize,
    n: usize,
    k: usize,
    lhs_dt: DataType,
    rhs_dt: DataType,
    lhs_scale_dt: ?DataType,
    rhs_scale_dt: DataType,
    out_dt: DataType,
    block_n: usize,
    block_k: usize,
    tier3_bf16_dequant: bool,
    online_per_tensor: bool,
    tol: oracle.Tolerance,
) !void {
    const scale_n = std.math.divCeil(usize, n, block_n) catch unreachable;
    const scale_k = std.math.divCeil(usize, k, block_k) catch unreachable;

    const lhs_vals = try allocRandomF64(allocator, seed, m * k, -2.0, 2.0);
    defer allocator.free(lhs_vals);
    const rhs_vals = try allocRandomF64(allocator, seed + 1, n * k, -2.0, 2.0);
    defer allocator.free(rhs_vals);
    const rhs_scale_vals = try allocPositiveScalesF64(allocator, seed + 2, scale_n * scale_k, 0.25, 1.5);
    defer allocator.free(rhs_scale_vals);

    const lhs_bytes = try encodeBytesForOracle(allocator, lhs_dt, lhs_vals);
    defer allocator.free(lhs_bytes);
    const rhs_bytes = try encodeBytesForOracle(allocator, rhs_dt, rhs_vals);
    defer allocator.free(rhs_bytes);
    const rhs_scale_bytes = try encodeBytesForOracle(allocator, rhs_scale_dt, rhs_scale_vals);
    defer allocator.free(rhs_scale_bytes);

    const lhs_shape: Shape = .init(.{ .m = @as(i64, @intCast(m)), .k = @as(i64, @intCast(k)) }, lhs_dt);
    const rhs_shape: Shape = .init(.{ .n = @as(i64, @intCast(n)), .k = @as(i64, @intCast(k)) }, rhs_dt);
    const rhs_scale_shape: Shape = .init(.{ .n = @as(i64, @intCast(scale_n)), .k = @as(i64, @intCast(scale_k)) }, rhs_scale_dt);

    var lhs_buf = try Buffer.fromBytes(io, platform, lhs_shape, lhs_bytes);
    defer lhs_buf.deinit();
    var rhs_buf = try Buffer.fromBytes(io, platform, rhs_shape, rhs_bytes);
    defer rhs_buf.deinit();
    var rhs_scale_buf = try Buffer.fromBytes(io, platform, rhs_scale_shape, rhs_scale_bytes);
    defer rhs_scale_buf.deinit();

    var out_slice = if (lhs_scale_dt) |ls_dt| blk: {
        const ls_k = if (online_per_tensor) 1 else scale_k;
        const ls_m = if (online_per_tensor) 1 else m;
        const ls_vals = try allocPositiveScalesF64(allocator, seed + 3, ls_m * ls_k, 0.25, 1.5);
        defer allocator.free(ls_vals);
        const ls_bytes = try encodeBytesForOracle(allocator, ls_dt, ls_vals);
        defer allocator.free(ls_bytes);
        const ls_shape: Shape = .init(.{ .m = @as(i64, @intCast(ls_m)), .k = @as(i64, @intCast(ls_k)) }, ls_dt);
        var ls_buf = try Buffer.fromBytes(io, platform, ls_shape, ls_bytes);
        defer ls_buf.deinit();

        const Local = struct {
            fn call(l: Tensor, r: Tensor, ls: Tensor, rs: Tensor, dt: DataType) Tensor {
                return zml.nn.scaledDot(l, r, ls, rs, dt, .k, .{});
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(lhs_shape),
            Tensor.fromShape(rhs_shape),
            Tensor.fromShape(ls_shape),
            Tensor.fromShape(rhs_scale_shape),
            out_dt,
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, ls_buf, rhs_scale_buf });
        defer out_buf.deinit();

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = lhs_bytes,
            .lhs_dtype = toOracleOperandDType(lhs_dt),
            .lhs_scale = .{
                .bytes = ls_bytes,
                .dtype = toOracleScaleDType(ls_dt),
                .n_scales = ls_m,
                .k_scales = ls_k,
                .block_n = if (online_per_tensor) m else 1,
                .block_k = if (online_per_tensor) k else block_k,
            },
            .rhs_bytes = rhs_bytes,
            .rhs_dtype = toOracleOperandDType(rhs_dt),
            .rhs_scale = .{
                .bytes = rhs_scale_bytes,
                .dtype = toOracleScaleDType(rhs_scale_dt),
                .n_scales = scale_n,
                .k_scales = scale_k,
                .block_n = block_n,
                .block_k = block_k,
            },
            .mode = .quantized_contract,
            .tier3_bf16_dequant = tier3_bf16_dequant,
        });
        defer allocator.free(expected);

        const sl = try out_buf.toSliceAlloc(allocator, io);
        errdefer sl.free(allocator);
        _ = try oracle.expectCloseF64(allocator, sl.constData(), toOracleActualDType(out_dt), expected, tol);
        break :blk sl;
    } else blk: {
        const Local = struct {
            fn call(l: Tensor, r: Tensor, rs: Tensor, dt: DataType) Tensor {
                return zml.nn.scaledDot(l, r, null, rs, dt, .k, .{});
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(lhs_shape),
            Tensor.fromShape(rhs_shape),
            Tensor.fromShape(rhs_scale_shape),
            out_dt,
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, rhs_scale_buf });
        defer out_buf.deinit();

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = k,
            .lhs_bytes = lhs_bytes,
            .lhs_dtype = toOracleOperandDType(lhs_dt),
            .lhs_scale = null,
            .rhs_bytes = rhs_bytes,
            .rhs_dtype = toOracleOperandDType(rhs_dt),
            .rhs_scale = .{
                .bytes = rhs_scale_bytes,
                .dtype = toOracleScaleDType(rhs_scale_dt),
                .n_scales = scale_n,
                .k_scales = scale_k,
                .block_n = block_n,
                .block_k = block_k,
            },
            .mode = .quantized_contract,
            .online_bk = block_k,
            .online_per_tensor = online_per_tensor,
            .tier3_bf16_dequant = tier3_bf16_dequant,
        });
        defer allocator.free(expected);

        const sl = try out_buf.toSliceAlloc(allocator, io);
        errdefer sl.free(allocator);
        _ = try oracle.expectCloseF64(allocator, sl.constData(), toOracleActualDType(out_dt), expected, tol);
        break :blk sl;
    };
    out_slice.free(allocator);
}

// ===========================================================================
// F1: Explicit-DType Dot (`dotGeneralWithDType` / `dotWithDType`) — 5 tests
// ===========================================================================

test "T1 F1.1 dotGeneralWithDType 2D f8e4m3fn x f8e4m3fn -> f32" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const m: usize = 16;
    const n: usize = 32;
    const k: usize = 256;

    const lhs_vals = try allocRandomF64(allocator, 101, m * k, -2.0, 2.0);
    defer allocator.free(lhs_vals);
    const rhs_vals = try allocRandomF64(allocator, 102, n * k, -2.0, 2.0);
    defer allocator.free(rhs_vals);

    const lhs_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, lhs_vals);
    defer allocator.free(lhs_bytes);
    const rhs_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, rhs_vals);
    defer allocator.free(rhs_bytes);

    const lhs_shape: Shape = .init(.{ .m = m, .k = k }, .f8e4m3fn);
    const rhs_shape: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);

    var lhs_buf = try Buffer.fromBytes(io, platform, lhs_shape, lhs_bytes);
    defer lhs_buf.deinit();
    var rhs_buf = try Buffer.fromBytes(io, platform, rhs_shape, rhs_bytes);
    defer rhs_buf.deinit();

    const Local = struct {
        fn call(l: Tensor, r: Tensor) Tensor {
            return l.dotGeneralWithDType(r, &.{1}, &.{1}, &.{}, &.{}, .f32);
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(lhs_shape), Tensor.fromShape(rhs_shape) }, .{});
    defer exe.deinit();
    try zml.testing.expectEqualShapes(.init(.{ .m = m, .n = n }, .f32), exe.output_shapes[0]);

    var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const expected = try oracle.computeScaledDotOracle(allocator, .{
        .m = m,
        .n = n,
        .k = k,
        .lhs_bytes = lhs_bytes,
        .lhs_dtype = .f8e4m3fn,
        .rhs_bytes = rhs_bytes,
        .rhs_dtype = .f8e4m3fn,
        .mode = .unquantized_math,
    });
    defer allocator.free(expected);
    _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 0.5, .rtol = 0.03, .min_close_fraction = 0.999 });
}

test "T1 F1.2 dotGeneralWithDType 3D batched f8e4m3fn x f8e4m3fn -> f32" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const b: usize = 2;
    const m: usize = 16;
    const n: usize = 32;
    const k: usize = 128;

    const lhs_vals = try allocRandomF64(allocator, 103, b * m * k, -2.0, 2.0);
    defer allocator.free(lhs_vals);
    const rhs_vals = try allocRandomF64(allocator, 104, b * n * k, -2.0, 2.0);
    defer allocator.free(rhs_vals);

    const lhs_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, lhs_vals);
    defer allocator.free(lhs_bytes);
    const rhs_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, rhs_vals);
    defer allocator.free(rhs_bytes);

    const lhs_shape: Shape = .init(.{ .b = b, .m = m, .k = k }, .f8e4m3fn);
    const rhs_shape: Shape = .init(.{ .b = b, .n = n, .k = k }, .f8e4m3fn);

    var lhs_buf = try Buffer.fromBytes(io, platform, lhs_shape, lhs_bytes);
    defer lhs_buf.deinit();
    var rhs_buf = try Buffer.fromBytes(io, platform, rhs_shape, rhs_bytes);
    defer rhs_buf.deinit();

    const Local = struct {
        fn call(l: Tensor, r: Tensor) Tensor {
            return l.dotGeneralWithDType(r, &.{2}, &.{2}, &.{0}, &.{0}, .f32);
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(lhs_shape), Tensor.fromShape(rhs_shape) }, .{});
    defer exe.deinit();
    try zml.testing.expectEqualShapes(.init(.{ .b = b, .m = m, .n = n }, .f32), exe.output_shapes[0]);

    var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const expected = try oracle.computeScaledDotOracle(allocator, .{
        .b = b,
        .m = m,
        .n = n,
        .k = k,
        .lhs_bytes = lhs_bytes,
        .lhs_dtype = .f8e4m3fn,
        .rhs_bytes = rhs_bytes,
        .rhs_dtype = .f8e4m3fn,
        .rhs_batched = true,
        .mode = .unquantized_math,
    });
    defer allocator.free(expected);
    _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = 0.5, .rtol = 0.03, .min_close_fraction = 0.999 });
}

test "T1 F1.3..F1.5 dotWithDType tagged axes, bf16->f32, and f8e5m2->f32" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    inline for (.{
        .{ .dt = DataType.f8e4m3fn, .seed = @as(u64, 105), .m = @as(usize, 16), .n = @as(usize, 64), .k = @as(usize, 256), .atol = 0.5, .rtol = 0.03, .min_close = 0.999 },
        .{ .dt = DataType.bf16, .seed = @as(u64, 106), .m = @as(usize, 32), .n = @as(usize, 48), .k = @as(usize, 512), .atol = 1e-3, .rtol = 5e-3, .min_close = 1.0 },
        .{ .dt = DataType.f8e5m2, .seed = @as(u64, 107), .m = @as(usize, 16), .n = @as(usize, 32), .k = @as(usize, 128), .atol = 0.5, .rtol = 0.03, .min_close = 0.999 },
    }) |tc| {
        const lhs_vals = try allocRandomF64(allocator, tc.seed, tc.m * tc.k, -1.5, 1.5);
        defer allocator.free(lhs_vals);
        const rhs_vals = try allocRandomF64(allocator, tc.seed + 10, tc.n * tc.k, -1.5, 1.5);
        defer allocator.free(rhs_vals);

        const lhs_bytes = try encodeBytesForOracle(allocator, tc.dt, lhs_vals);
        defer allocator.free(lhs_bytes);
        const rhs_bytes = try encodeBytesForOracle(allocator, tc.dt, rhs_vals);
        defer allocator.free(rhs_bytes);

        const lhs_shape: Shape = .init(.{ .m = tc.m, .k = tc.k }, tc.dt);
        const rhs_shape: Shape = .init(.{ .n = tc.n, .k = tc.k }, tc.dt);

        var lhs_buf = try Buffer.fromBytes(io, platform, lhs_shape, lhs_bytes);
        defer lhs_buf.deinit();
        var rhs_buf = try Buffer.fromBytes(io, platform, rhs_shape, rhs_bytes);
        defer rhs_buf.deinit();

        const Local = struct {
            fn call(l: Tensor, r: Tensor) Tensor {
                return l.dotWithDType(r, .k, .f32);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(lhs_shape), Tensor.fromShape(rhs_shape) }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .m = tc.m, .n = tc.n }, .f32), exe.output_shapes[0]);

        var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = tc.m,
            .n = tc.n,
            .k = tc.k,
            .lhs_bytes = lhs_bytes,
            .lhs_dtype = toOracleOperandDType(tc.dt),
            .rhs_bytes = rhs_bytes,
            .rhs_dtype = toOracleOperandDType(tc.dt),
            .mode = .unquantized_math,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .f32, expected, .{ .atol = tc.atol, .rtol = tc.rtol, .min_close_fraction = tc.min_close });
    }
}

// ===========================================================================
// F2: TPU FP8 Blockwise Schemes (fp8_block256, fp8_block512) — 10 tests
// ===========================================================================

test "T1 F2.1..F2.4 Scheme classify and accepts for fp8_block256 and fp8_block512" {
    _ = try requireTpu();

    // fp8_block256: [N, K/256] and [N/256, K/256]
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block256), Quantization.Scheme.classify(
        .init(.{ .n = 256, .k = 512 }, .f8e4m3fn),
        .init(.{ .n = 256, .k = 2 }, .f32),
    ));
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block256), Quantization.Scheme.classify(
        .init(.{ .n = 512, .k = 1024 }, .f8e4m3fn),
        .init(.{ .n = 2, .k = 4 }, .bf16),
    ));

    // fp8_block512: [N, K/512] and [N/512, K/512]
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block512), Quantization.Scheme.classify(
        .init(.{ .n = 512, .k = 1024 }, .f8e4m3fn),
        .init(.{ .n = 512, .k = 2 }, .f32),
    ));
    try std.testing.expectEqual(@as(?Quantization.Scheme, .fp8_block512), Quantization.Scheme.classify(
        .init(.{ .n = 1024, .k = 1024 }, .f8e4m3fn),
        .init(.{ .n = 2, .k = 2 }, .bf16),
    ));
}

test "T1 F2.5..F2.10 fp8_block256 and fp8_block512 scaledDot & Linear forward" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 4 scaledDot cases: bk=256 (bf16/f32 out) and bk=512 (bf16/f32 out)
    try runScaledDot2DCase(allocator, io, platform, 201, 64, 256, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 202, 64, 256, 768, .bf16, .f8e4m3fn, null, .bf16, .f32, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 203, 64, 256, 1024, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 204, 64, 512, 1536, .bf16, .f8e4m3fn, null, .bf16, .f32, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });

    // 2 Linear.forward cases: fp8_block256 and fp8_block512
    inline for (.{
        .{ .scheme = Quantization.Scheme.fp8_block256, .bk = @as(usize, 256), .k = @as(usize, 512), .seed = @as(u64, 205) },
        .{ .scheme = Quantization.Scheme.fp8_block512, .bk = @as(usize, 512), .k = @as(usize, 1024), .seed = @as(u64, 206) },
    }) |lc| {
        const m: usize = 32;
        const n: usize = 256;
        const sk = lc.k / lc.bk;
        const x_vals = try allocRandomF64(allocator, lc.seed, m * lc.k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, lc.seed + 1, n * lc.k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const s_vals = try allocPositiveScalesF64(allocator, lc.seed + 2, n * sk, 0.25, 1.5);
        defer allocator.free(s_vals);

        const x_bytes = try encodeBytesForOracle(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytesForOracle(allocator, .f32, s_vals);
        defer allocator.free(s_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = lc.k }, .bf16);
        const w_shape: Shape = .init(.{ .n = n, .k = lc.k }, .f8e4m3fn);
        const s_shape: Shape = .init(.{ .n = n, .k = sk }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_shape, s_bytes);
        defer s_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                const layer: Linear = .{
                    .weight = w,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = lc.scheme, .scales = s },
                };
                return layer.forward(x, .bf16);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_shape), Tensor.fromShape(w_shape), Tensor.fromShape(s_shape) }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = m,
            .n = n,
            .k = lc.k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{
                .bytes = s_bytes,
                .dtype = .f32,
                .n_scales = n,
                .k_scales = sk,
                .block_n = 1,
                .block_k = lc.bk,
            },
            .mode = .quantized_contract,
            .online_bk = lc.bk,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    }
}

// ===========================================================================
// F3: TPU quantizeInput Wiring — 5 tests
// ===========================================================================

test "T1 F3.1..F3.5 quantizeInput across per_channel, per_tensor, block256, block512, and f32 input" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    inline for (.{
        .{ .scheme = Quantization.Scheme.fp8_per_channel, .x_dt = DataType.bf16, .bk = @as(usize, 512), .sn = @as(usize, 64), .sk = @as(usize, 1), .k = @as(usize, 512), .per_tensor = false, .seed = @as(u64, 301) },
        .{ .scheme = Quantization.Scheme.fp8_per_tensor, .x_dt = DataType.bf16, .bk = @as(usize, 512), .sn = @as(usize, 1), .sk = @as(usize, 1), .k = @as(usize, 512), .per_tensor = true, .seed = @as(u64, 302) },
        .{ .scheme = Quantization.Scheme.fp8_block256, .x_dt = DataType.bf16, .bk = @as(usize, 256), .sn = @as(usize, 64), .sk = @as(usize, 2), .k = @as(usize, 512), .per_tensor = false, .seed = @as(u64, 303) },
        .{ .scheme = Quantization.Scheme.fp8_block512, .x_dt = DataType.bf16, .bk = @as(usize, 512), .sn = @as(usize, 64), .sk = @as(usize, 2), .k = @as(usize, 1024), .per_tensor = false, .seed = @as(u64, 304) },
        .{ .scheme = Quantization.Scheme.fp8_per_channel, .x_dt = DataType.f32, .bk = @as(usize, 512), .sn = @as(usize, 64), .sk = @as(usize, 1), .k = @as(usize, 512), .per_tensor = false, .seed = @as(u64, 305) },
    }) |tc| {
        const m: usize = 32;
        const n: usize = 64;

        const x_vals = try allocRandomF64(allocator, tc.seed, m * tc.k, -2.0, 2.0);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, tc.seed + 10, n * tc.k, -2.0, 2.0);
        defer allocator.free(w_vals);
        const ws_vals = try allocPositiveScalesF64(allocator, tc.seed + 20, tc.sn * tc.sk, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_bytes = try encodeBytesForOracle(allocator, tc.x_dt, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytesForOracle(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = tc.k }, tc.x_dt);
        const w_shape: Shape = .init(.{ .n = n, .k = tc.k }, .f8e4m3fn);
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
                    // M1 contract: block256/block512 return null from quantizeInput on .tpu so Linear.forward
                    // routes through Tier 2's fused online-quant kernel; pre-quantized callers use quantizeBlockFp8.
                    if (zml.quantization.quantizeInput(q, x, Shape.toTag(.k), tpu_p) != null) {
                        @panic("expected null quantizeInput for fp8_block256/512 on .tpu");
                    }
                    const qi = zml.quantization.quantizeBlockFp8(x, .k, tc.bk, .f8e4m3fn, .f32);
                    return linear.forwardQuantized(qi, .bf16);
                }
                const qi = zml.quantization.quantizeInput(q, x, Shape.toTag(.k), tpu_p) orelse
                    @panic("expected non-null quantizeInput for fp8_per_channel/per_tensor on .tpu");
                return linear.forwardQuantized(qi, .bf16);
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
            .m = m,
            .n = n,
            .k = tc.k,
            .lhs_bytes = x_bytes,
            .lhs_dtype = toOracleOperandDType(tc.x_dt),
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{
                .bytes = ws_bytes,
                .dtype = .f32,
                .n_scales = tc.sn,
                .k_scales = tc.sk,
                .block_n = if (tc.per_tensor) n else 1,
                .block_k = tc.bk,
            },
            .mode = .quantized_contract,
            .online_bk = tc.bk,
            // quantizeInput on .tpu calls quantizePerTokenFp8 (per-token [M, 1] scales) even for .fp8_per_tensor.
            .online_per_tensor = false,
            .online_floor_min = 4.48e-28,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 1.0, .rtol = 0.05, .min_close_fraction = 0.995 });
    }
}

// ===========================================================================
// F4: Load-Time Weight Requantization (`requantizeWeight`) — 5 tests
// ===========================================================================

test "T1 F4.1..F4.5 requantizeWeight conversions into fp8_block256, fp8_block512, and fp8_per_channel" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const RequantCase = struct {
        seed: u64,
        w_dt: DataType,
        s_dt: DataType,
        src_scheme: ?Quantization.Scheme,
        target: fixtures.RequantizeTarget,
        n: usize,
        k: usize,
        src_bn: usize,
        src_bk: usize,
        tgt_bk: usize,
    };

    inline for (.{
        RequantCase{ .seed = 401, .w_dt = .f8e4m3fn, .s_dt = .f32, .src_scheme = .fp8_block128, .target = .fp8_block256, .n = 256, .k = 512, .src_bn = 128, .src_bk = 128, .tgt_bk = 256 },
        RequantCase{ .seed = 402, .w_dt = .f8e4m3fn, .s_dt = .bf16, .src_scheme = .fp8_block128, .target = .fp8_block512, .n = 256, .k = 1024, .src_bn = 128, .src_bk = 128, .tgt_bk = 512 },
        RequantCase{ .seed = 403, .w_dt = .f8e4m3fn, .s_dt = .f32, .src_scheme = .fp8_block128, .target = .fp8_per_channel, .n = 256, .k = 512, .src_bn = 128, .src_bk = 128, .tgt_bk = 512 },
        RequantCase{ .seed = 404, .w_dt = .f8e4m3fn, .s_dt = .f8e8m0, .src_scheme = .fp8_block32, .target = .fp8_block256, .n = 256, .k = 512, .src_bn = 32, .src_bk = 32, .tgt_bk = 256 },
        RequantCase{ .seed = 405, .w_dt = .f4e2m1, .s_dt = .f8e8m0, .src_scheme = .mxfp4, .target = .fp8_block256, .n = 128, .k = 512, .src_bn = 1, .src_bk = 32, .tgt_bk = 256 },
    }) |tc| {
        const m: usize = 32;
        const sn = std.math.divCeil(usize, tc.n, tc.src_bn) catch unreachable;
        const sk = std.math.divCeil(usize, tc.k, tc.src_bk) catch unreachable;

        const x_vals = try allocRandomF64(allocator, tc.seed, m * tc.k, -0.5, 0.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, tc.seed + 1, tc.n * tc.k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const s_vals = try allocPositiveScalesF64(allocator, tc.seed + 2, sn * sk, 0.05, 0.25);
        defer allocator.free(s_vals);

        const x_bytes = try encodeBytesForOracle(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, tc.w_dt, w_vals);
        defer allocator.free(w_bytes);
        const s_bytes = try encodeBytesForOracle(allocator, tc.s_dt, s_vals);
        defer allocator.free(s_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = tc.k }, .bf16);
        const w_shape: Shape = .init(.{ .n = tc.n, .k = tc.k }, tc.w_dt);
        const s_shape: Shape = .init(.{ .n = sn, .k = sk }, tc.s_dt);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_shape, s_bytes);
        defer s_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                const req = fixtures.requantizeWeight(w, s, tc.src_scheme, tc.target, false);
                const linear: Linear = .{
                    .weight = req.weight,
                    .tag = Shape.toTag(.k),
                    .quantization = .{ .scheme = req.scheme, .scales = req.scale },
                };
                return linear.forward(x, .bf16);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{ Tensor.fromShape(x_shape), Tensor.fromShape(w_shape), Tensor.fromShape(s_shape) }, .{});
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
            .rhs_dtype = toOracleOperandDType(tc.w_dt),
            .rhs_scale = .{
                .bytes = s_bytes,
                .dtype = toOracleScaleDType(tc.s_dt),
                .n_scales = sn,
                .k_scales = sk,
                .block_n = tc.src_bn,
                .block_k = tc.src_bk,
            },
            .mode = .unquantized_math,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.25, .rtol = 0.10, .min_close_fraction = 0.995 });
    }
}

// ===========================================================================
// F5 & F6: Blockwise bk >= 256 Kernel Path + Online / Pre-Quantized lhs — 12 tests
// ===========================================================================

test "T1 F5.1..F5.6 & F6.1..F6.6 bk=256/512/1024 with online bf16/f32 and pre-quantized lhs" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // F5 (6 cases): bk=256, bk=512, bk=1024 across bf16/f32 outputs
    try runScaledDot2DCase(allocator, io, platform, 501, 128, 256, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 502, 256, 512, 512, .bf16, .f8e4m3fn, null, .f32, .f32, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 503, 128, 512, 1024, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 504, 256, 256, 1024, .bf16, .f8e4m3fn, null, .bf16, .f32, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 505, 64, 256, 2048, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 1024, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 506, 64, 512, 2048, .bf16, .f8e4m3fn, null, .f32, .f32, 1, 1024, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });

    // F6 (6 cases): online bf16, online f32, pre-quantized lhs + lhs_scale across bk=256, bk=512, per_channel
    try runScaledDot2DCase(allocator, io, platform, 601, 32, 128, 512, .bf16, .f8e4m3fn, null, .f32, .f32, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 602, 32, 128, 512, .f32, .f8e4m3fn, null, .f32, .f32, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 603, 32, 128, 1024, .f32, .f8e4m3fn, null, .f32, .bf16, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 604, 32, 128, 512, .f8e4m3fn, .f8e4m3fn, .f32, .f32, .f32, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 605, 32, 128, 1024, .f8e4m3fn, .f8e4m3fn, .bf16, .bf16, .bf16, 1, 512, false, false, .{ .atol = 0.5, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 606, 32, 128, 512, .f8e4m3fn, .f8e4m3fn, .f32, .f32, .f32, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
}

// ===========================================================================
// F7: Generalized Shapes, Scale Grids, Out DTypes, 2D/3D+ — 8 tests
// ===========================================================================

test "T1 F7.1..F7.8 2D/3D batched/broadcast, 2D [N/bn_s, K/bk] scales, bf16/f32 outputs" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 2D scales [N/256, K/256] and [N/512, K/512]
    try runScaledDot2DCase(allocator, io, platform, 701, 32, 512, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 256, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 702, 32, 1024, 1024, .bf16, .f8e4m3fn, null, .f32, .f32, 512, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 703, 64, 256, 512, .f8e4m3fn, .f8e4m3fn, .bf16, .bf16, .f32, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 704, 64, 256, 512, .f8e4m3fn, .f8e4m3fn, .f32, .f32, .bf16, 1, 256, false, false, .{ .atol = 0.5, .rtol = 0.04, .min_close_fraction = 0.999 });

    // 3D batched RHS & 3D broadcast RHS (both online and pre-quantized, bf16 & f32 out)
    inline for (.{
        .{ .b = @as(usize, 3), .rhs_batched = true, .prequant = false, .out_dt = DataType.bf16, .seed = @as(u64, 705) },
        .{ .b = @as(usize, 3), .rhs_batched = true, .prequant = true, .out_dt = DataType.f32, .seed = @as(u64, 706) },
        .{ .b = @as(usize, 4), .rhs_batched = false, .prequant = false, .out_dt = DataType.f32, .seed = @as(u64, 707) },
        .{ .b = @as(usize, 4), .rhs_batched = false, .prequant = true, .out_dt = DataType.bf16, .seed = @as(u64, 708) },
    }) |bc| {
        const m: usize = 16;
        const n: usize = 128;
        const k: usize = 512;
        const bk: usize = 256;
        const sk = k / bk;
        const rhs_b: usize = if (bc.rhs_batched) bc.b else 1;

        const lhs_dt: DataType = if (bc.prequant) .f8e4m3fn else .bf16;
        const lhs_vals = try allocRandomF64(allocator, bc.seed, bc.b * m * k, -1.5, 1.5);
        defer allocator.free(lhs_vals);
        const rhs_vals = try allocRandomF64(allocator, bc.seed + 1, rhs_b * n * k, -1.5, 1.5);
        defer allocator.free(rhs_vals);
        const rs_vals = try allocPositiveScalesF64(allocator, bc.seed + 2, rhs_b * n * sk, 0.25, 1.5);
        defer allocator.free(rs_vals);

        const lhs_bytes = try encodeBytesForOracle(allocator, lhs_dt, lhs_vals);
        defer allocator.free(lhs_bytes);
        const rhs_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, rhs_vals);
        defer allocator.free(rhs_bytes);
        const rs_bytes = try encodeBytesForOracle(allocator, .f32, rs_vals);
        defer allocator.free(rs_bytes);

        const lhs_shape: Shape = .init(.{ .b = bc.b, .m = m, .k = k }, lhs_dt);
        const rhs_shape: Shape = if (bc.rhs_batched)
            .init(.{ .b = bc.b, .n = n, .k = k }, .f8e4m3fn)
        else
            .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const rs_shape: Shape = if (bc.rhs_batched)
            .init(.{ .b = bc.b, .n = n, .k = sk }, .f32)
        else
            .init(.{ .n = n, .k = sk }, .f32);

        var lhs_buf = try Buffer.fromBytes(io, platform, lhs_shape, lhs_bytes);
        defer lhs_buf.deinit();
        var rhs_buf = try Buffer.fromBytes(io, platform, rhs_shape, rhs_bytes);
        defer rhs_buf.deinit();
        var rs_buf = try Buffer.fromBytes(io, platform, rs_shape, rs_bytes);
        defer rs_buf.deinit();

        if (bc.prequant) {
            const ls_vals = try allocPositiveScalesF64(allocator, bc.seed + 3, bc.b * m * sk, 0.25, 1.5);
            defer allocator.free(ls_vals);
            const ls_bytes = try encodeBytesForOracle(allocator, .f32, ls_vals);
            defer allocator.free(ls_bytes);
            const ls_shape: Shape = .init(.{ .b = bc.b, .m = m, .k = sk }, .f32);
            var ls_buf = try Buffer.fromBytes(io, platform, ls_shape, ls_bytes);
            defer ls_buf.deinit();

            const Local = struct {
                fn call(l: Tensor, r: Tensor, ls: Tensor, rs: Tensor) Tensor {
                    return zml.nn.scaledDot(l, r, ls, rs, bc.out_dt, .k, .{});
                }
            };
            var exe = try platform.compileFn(allocator, io, Local.call, .{
                Tensor.fromShape(lhs_shape),
                Tensor.fromShape(rhs_shape),
                Tensor.fromShape(ls_shape),
                Tensor.fromShape(rs_shape),
            }, .{});
            defer exe.deinit();
            var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, ls_buf, rs_buf });
            defer out_buf.deinit();
            var out_sl = try out_buf.toSliceAlloc(allocator, io);
            defer out_sl.free(allocator);

            const expected = try oracle.computeScaledDotOracle(allocator, .{
                .b = bc.b,
                .m = m,
                .n = n,
                .k = k,
                .lhs_bytes = lhs_bytes,
                .lhs_dtype = .f8e4m3fn,
                .lhs_scale = .{ .bytes = ls_bytes, .dtype = .f32, .n_scales = m, .k_scales = sk, .block_n = 1, .block_k = bk, .batch = bc.b },
                .rhs_bytes = rhs_bytes,
                .rhs_dtype = .f8e4m3fn,
                .rhs_scale = .{ .bytes = rs_bytes, .dtype = .f32, .n_scales = n, .k_scales = sk, .block_n = 1, .block_k = bk, .batch = rhs_b },
                .rhs_batched = bc.rhs_batched,
                .mode = .quantized_contract,
            });
            defer allocator.free(expected);
            const tol: oracle.Tolerance = if (bc.out_dt == .f32)
                .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 }
            else
                .{ .atol = 0.5, .rtol = 0.04, .min_close_fraction = 0.999 };
            _ = try oracle.expectCloseF64(allocator, out_sl.constData(), toOracleActualDType(bc.out_dt), expected, tol);
        } else {
            const Local = struct {
                fn call(l: Tensor, r: Tensor, rs: Tensor) Tensor {
                    return zml.nn.scaledDot(l, r, null, rs, bc.out_dt, .k, .{});
                }
            };
            var exe = try platform.compileFn(allocator, io, Local.call, .{
                Tensor.fromShape(lhs_shape),
                Tensor.fromShape(rhs_shape),
                Tensor.fromShape(rs_shape),
            }, .{});
            defer exe.deinit();
            var out_buf = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, rs_buf });
            defer out_buf.deinit();
            var out_sl = try out_buf.toSliceAlloc(allocator, io);
            defer out_sl.free(allocator);

            const expected = try oracle.computeScaledDotOracle(allocator, .{
                .b = bc.b,
                .m = m,
                .n = n,
                .k = k,
                .lhs_bytes = lhs_bytes,
                .lhs_dtype = .bf16,
                .rhs_bytes = rhs_bytes,
                .rhs_dtype = .f8e4m3fn,
                .rhs_scale = .{ .bytes = rs_bytes, .dtype = .f32, .n_scales = n, .k_scales = sk, .block_n = 1, .block_k = bk, .batch = rhs_b },
                .rhs_batched = bc.rhs_batched,
                .mode = .quantized_contract,
                .online_bk = bk,
            });
            defer allocator.free(expected);
            const tol: oracle.Tolerance = if (bc.out_dt == .f32)
                .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 }
            else
                .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 };
            _ = try oracle.expectCloseF64(allocator, out_sl.constData(), toOracleActualDType(bc.out_dt), expected, tol);
        }
    }
}

// ===========================================================================
// F8: Decode (M=1..288) & Prefill (M=512+) Regimes — 5 tests
// ===========================================================================

test "T1 F8.1..F8.5 Decode (M=1, 16, 64, 288) and Prefill (M=512)" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    try runScaledDot2DCase(allocator, io, platform, 801, 1, 256, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 256, false, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    try runScaledDot2DCase(allocator, io, platform, 802, 16, 256, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 256, false, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 803, 64, 512, 1024, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 512, false, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 804, 288, 256, 512, .bf16, .f8e4m3fn, null, .f32, .f32, 1, 256, false, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 805, 512, 512, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 512, false, false, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.999 });
}

// ===========================================================================
// F9: 3-Tier .tpu scaledDot Dispatch (Tier 1, Tier 2, Tier 3) — 15 tests
// ===========================================================================

test "T1 F9.1..F9.5 Tier 1 per-channel and per-tensor native FP8 dispatch" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // per-channel online bf16 -> bf16 & f32
    try runScaledDot2DCase(allocator, io, platform, 901, 32, 128, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 902, 32, 128, 512, .bf16, .f8e4m3fn, null, .bf16, .f32, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    // per-channel pre-quantized lhs [M, 1]
    try runScaledDot2DCase(allocator, io, platform, 903, 32, 128, 512, .f8e4m3fn, .f8e4m3fn, .f32, .f32, .f32, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    // per-tensor [1, 1] online (nn.zig runs quantizePerTokenFp8 when lhs_scale == null) & pre-quantized
    try runScaledDot2DCase(allocator, io, platform, 904, 32, 128, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 128, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 905, 32, 128, 512, .f8e4m3fn, .f8e4m3fn, .f32, .f32, .f32, 128, 512, false, true, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
}

test "T1 F9.6..F9.15 Tier 2 (bk=256/512) and Tier 3 (bk128, bk32, mxfp8, mxfp4)" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // Tier 2 (2 cases)
    try runScaledDot2DCase(allocator, io, platform, 906, 32, 256, 512, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 256, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    try runScaledDot2DCase(allocator, io, platform, 907, 32, 256, 1024, .bf16, .f8e4m3fn, null, .f32, .f32, 1, 512, false, false, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });

    // Tier 3: fp8_block128 (2D tile [N/128, K/128] & per-row [N, K/128], bf16 & f32 out)
    try runScaledDot2DCase(allocator, io, platform, 908, 16, 256, 256, .bf16, .f8e4m3fn, null, .f32, .bf16, 128, 128, true, false, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });
    try runScaledDot2DCase(allocator, io, platform, 909, 16, 256, 256, .bf16, .f8e4m3fn, null, .bf16, .f32, 128, 128, true, false, .{ .atol = 5e-2, .rtol = 2e-2, .min_close_fraction = 1.0 });
    try runScaledDot2DCase(allocator, io, platform, 910, 16, 128, 256, .bf16, .f8e4m3fn, null, .f32, .bf16, 1, 128, true, false, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });

    // Tier 3: fp8_block32 (E8M0 & F32 scales)
    try runScaledDot2DCase(allocator, io, platform, 911, 16, 128, 128, .bf16, .f8e4m3fn, null, .f8e8m0, .bf16, 32, 32, true, false, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });
    try runScaledDot2DCase(allocator, io, platform, 912, 16, 128, 128, .bf16, .f8e4m3fn, null, .f32, .f32, 32, 32, true, false, .{ .atol = 5e-2, .rtol = 2e-2, .min_close_fraction = 1.0 });

    // Tier 3: mxfp8 (.f8e4m3fn + .f8e8m0 [N, K/32])
    try runScaledDot2DCase(allocator, io, platform, 913, 16, 128, 128, .bf16, .f8e4m3fn, null, .f8e8m0, .bf16, 1, 32, true, false, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });

    // Tier 3: mxfp4 (.f4e2m1 + .f8e8m0 [N, K/32]) via scaledDot and via Linear (packed .u8)
    try runScaledDot2DCase(allocator, io, platform, 914, 16, 128, 128, .bf16, .f4e2m1, null, .f8e8m0, .bf16, 1, 32, true, false, .{ .atol = 0.125, .rtol = 0.02, .min_close_fraction = 1.0 });
    try runScaledDot2DCase(allocator, io, platform, 915, 16, 128, 128, .bf16, .f4e2m1, null, .f8e8m0, .f32, 1, 32, true, false, .{ .atol = 5e-2, .rtol = 2e-2, .min_close_fraction = 1.0 });
}

// ===========================================================================
// F10: Tagged Axis Layouts, Linear Extras, Shardy TP/DP — 10 tests
// ===========================================================================

test "T1 F10.1..F10.5 Tagged axis permutations and Linear bias + global_scale" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 3 tagged axis permutations with bk=256 and bk=128
    const LocalTag = struct {
        fn call256(x: Tensor, w: Tensor, ws: Tensor) Tensor {
            return zml.nn.scaledDot(x, w, null, ws, .bf16, .k, .{});
        }
    };

    // Layout 1: transposed rhs {.k, .n}, scale {.k_blk, .n}
    {
        const m: usize = 16;
        const n: usize = 128;
        const k: usize = 512;
        const x_vals = try allocRandomF64(allocator, 1001, m * k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 1002, k * n, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ws_vals = try allocPositiveScalesF64(allocator, 1003, 2 * n, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_shape: Shape = .init(.{ .k = k, .n = n }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .k = 2, .n = n }, .f32);

        var x_buf = try uploadEncoded(allocator, io, platform, x_shape, x_vals);
        defer x_buf.deinit();
        var w_buf = try uploadEncoded(allocator, io, platform, w_shape, w_vals);
        defer w_buf.deinit();
        var ws_buf = try uploadEncoded(allocator, io, platform, ws_shape, ws_vals);
        defer ws_buf.deinit();

        var exe = try platform.compileFn(allocator, io, LocalTag.call256, .{ Tensor.fromShape(x_shape), Tensor.fromShape(w_shape), Tensor.fromShape(ws_shape) }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        // Transpose w_vals [k, n] -> [n, k] and ws_vals [2, n] -> [n, 2] for oracle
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

        const x_bytes = try encodeBytesForOracle(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, w_nk);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytesForOracle(allocator, .f32, ws_nk);
        defer allocator.free(ws_bytes);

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
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.999 });
    }

    // Layout 2: 1D vector lhs {.k=512} x {.n=128, .k=512} -> {.n=128}
    {
        const x_vals = try allocRandomF64(allocator, 1004, 512, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 1005, 128 * 512, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ws_vals = try allocPositiveScalesF64(allocator, 1006, 128 * 2, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_bytes = try encodeBytesForOracle(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytesForOracle(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);

        const x_shape: Shape = .init(.{ .k = 512 }, .bf16);
        const w_shape: Shape = .init(.{ .n = 128, .k = 512 }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .n = 128, .k = 2 }, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_bytes);
        defer ws_buf.deinit();

        var exe = try platform.compileFn(allocator, io, LocalTag.call256, .{ Tensor.fromShape(x_shape), Tensor.fromShape(w_shape), Tensor.fromShape(ws_shape) }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .n = 128 }, .bf16), exe.output_shapes[0]);
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const expected = try oracle.computeScaledDotOracle(allocator, .{
            .m = 1,
            .n = 128,
            .k = 512,
            .lhs_bytes = x_bytes,
            .lhs_dtype = .bf16,
            .rhs_bytes = w_bytes,
            .rhs_dtype = .f8e4m3fn,
            .rhs_scale = .{ .bytes = ws_bytes, .dtype = .f32, .n_scales = 128, .k_scales = 2, .block_n = 1, .block_k = 256 },
            .mode = .quantized_contract,
            .online_bk = 256,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // Layout 3: multi-noncontracting {.m=4, .k=512} x {.p=2, .k=512, .n=64} -> {.m=4, .p=2, .n=64}
    {
        const m: usize = 4;
        const p: usize = 2;
        const n_sub: usize = 64;
        const k: usize = 512;
        const n_flat = p * n_sub;

        const x_vals = try allocRandomF64(allocator, 1007, m * k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 1008, p * n_sub * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ws_vals = try allocPositiveScalesF64(allocator, 1009, p * 2 * n_sub, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_shape: Shape = .init(.{ .p = p, .n = n_sub, .k = k }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .p = p, .k = 2, .n = n_sub }, .f32);

        var x_buf = try uploadEncoded(allocator, io, platform, x_shape, x_vals);
        defer x_buf.deinit();
        var w_buf = try uploadEncoded(allocator, io, platform, w_shape, w_vals);
        defer w_buf.deinit();
        var ws_buf = try uploadEncoded(allocator, io, platform, ws_shape, ws_vals);
        defer ws_buf.deinit();

        const LocalLayout3 = struct {
            fn call(x: Tensor, w: Tensor, ws: Tensor) Tensor {
                return zml.nn.scaledDot(x, w.transpose(.{ .p, .k, .n }), null, ws.transpose(.{ .p, .k, .n }), .bf16, .k, .{});
            }
        };
        var exe = try platform.compileFn(allocator, io, LocalLayout3.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
        }, .{});
        defer exe.deinit();
        try zml.testing.expectEqualShapes(.init(.{ .m = m, .p = p, .n = n_sub }, .bf16), exe.output_shapes[0]);
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const ws_nk = try allocator.alloc(f64, n_flat * 2);
        defer allocator.free(ws_nk);
        for (0..p) |pi| for (0..2) |kb| for (0..n_sub) |ni| {
            ws_nk[(pi * n_sub + ni) * 2 + kb] = ws_vals[(pi * 2 + kb) * n_sub + ni];
        };

        const x_bytes = try encodeBytesForOracle(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytesForOracle(allocator, .f32, ws_nk);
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
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }

    // Linear with bias + global_scale (.multiply & .divide)
    inline for (.{ Quantization.GlobalScale.Operation.multiply, Quantization.GlobalScale.Operation.divide }) |gs_op| {
        const m: usize = 16;
        const n: usize = 128;
        const k: usize = 512;
        const x_vals = try allocRandomF64(allocator, 1010, m * k, -1.0, 1.0);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, 1011, n * k, -1.0, 1.0);
        defer allocator.free(w_vals);
        const ws_vals = try allocPositiveScalesF64(allocator, 1012, n * 2, 0.5, 1.5);
        defer allocator.free(ws_vals);
        const bias_vals = try allocRandomF64(allocator, 1013, n, -0.5, 0.5);
        defer allocator.free(bias_vals);

        const x_bytes = try encodeBytesForOracle(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytesForOracle(allocator, .f32, ws_vals);
        defer allocator.free(ws_bytes);
        const bias_bytes = try encodeBytesForOracle(allocator, .bf16, bias_vals);
        defer allocator.free(bias_bytes);

        const x_shape: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_shape: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const ws_shape: Shape = .init(.{ .n = n, .k = 2 }, .f32);
        const bias_shape: Shape = .init(.{ .n = n }, .bf16);
        const gs_shape: Shape = .init(.{}, .f32);

        var x_buf = try Buffer.fromBytes(io, platform, x_shape, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_shape, w_bytes);
        defer w_buf.deinit();
        var ws_buf = try Buffer.fromBytes(io, platform, ws_shape, ws_bytes);
        defer ws_buf.deinit();
        var bias_buf = try Buffer.fromBytes(io, platform, bias_shape, bias_bytes);
        defer bias_buf.deinit();
        const gs_val: f32 = 2.0;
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
                        .global_scale = .{ .value = gs, .operation = gs_op },
                    },
                };
                return layer.forward(x, .bf16);
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(w_shape),
            Tensor.fromShape(ws_shape),
            Tensor.fromShape(bias_shape),
            Tensor.fromShape(gs_shape),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, ws_buf, bias_buf, gs_buf });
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
        const mult: f64 = if (gs_op == .multiply) 2.0 else 0.5;
        for (0..m) |mi| {
            for (0..n) |ni| {
                const b_f64 = oracle.decodeElementF64(bias_bytes, .bf16, ni);
                expected[mi * n + ni] = expected[mi * n + ni] * mult + b_f64;
            }
        }
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 1.0, .rtol = 0.04, .min_close_fraction = 0.999 });
    }
}

test "T1 F10.6..F10.10 Shardy column-parallel & row-parallel manualComputation TP on TPU" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const tp_size: i32 = @intCast(platform.devices.len);
    const logical = try Sharding.LogicalMesh.init(.{.model}, &.{.high_bandwidth}, &.{tp_size});
    const mesh: Sharding.Mesh = try .init("t1_tp", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));

    // Column-parallel TP (rhs sharded along .n) & Row-parallel TP (contracting .k sharded + allReduceOnAxis)
    inline for (.{
        .{ .row_parallel = false, .bk = @as(usize, 256), .seed = @as(u64, 1020) },
        .{ .row_parallel = true, .bk = @as(usize, 256), .seed = @as(u64, 1021) },
        .{ .row_parallel = false, .bk = @as(usize, 512), .seed = @as(u64, 1022) },
        .{ .row_parallel = true, .bk = @as(usize, 512), .seed = @as(u64, 1023) },
        .{ .row_parallel = true, .bk = @as(usize, 1024), .seed = @as(u64, 1024) }, // per-channel via [N, 1]
    }) |tc| {
        const m: usize = 32;
        const n: usize = 256;
        const k: usize = @intCast(512 * tp_size);
        const sk: usize = if (tc.bk == 1024) 1 else k / tc.bk;

        const x_vals = try allocRandomF64(allocator, tc.seed, m * k, -1.5, 1.5);
        defer allocator.free(x_vals);
        const w_vals = try allocRandomF64(allocator, tc.seed + 1, n * k, -1.5, 1.5);
        defer allocator.free(w_vals);
        const ws_vals = try allocPositiveScalesF64(allocator, tc.seed + 2, n * sk, 0.25, 1.5);
        defer allocator.free(ws_vals);

        const x_bytes = try encodeBytesForOracle(allocator, .bf16, x_vals);
        defer allocator.free(x_bytes);
        const w_bytes = try encodeBytesForOracle(allocator, .f8e4m3fn, w_vals);
        defer allocator.free(w_bytes);
        const ws_bytes = try encodeBytesForOracle(allocator, .f32, ws_vals);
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

            fn colBody(in: Inputs, _: Shape) Tensor {
                return zml.nn.scaledDot(in.x, in.w, null, in.ws, .bf16, .k, .{});
            }

            fn rowBody(in: Inputs, _: Shape) Tensor {
                const partial = zml.nn.scaledDot(in.x, in.w, null, in.ws, .f32, .k, .{});
                return zml.ops.allReduceOnAxis(partial, Tensor.add, in.mesh, .model).convert(.bf16);
            }

            fn call(x: Tensor, w: Tensor, ws: Tensor, m_ptr: *const Sharding.Mesh) Tensor {
                const out_sh: Shape = .init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .bf16);
                if (tc.row_parallel) {
                    return zml.ops.manualComputation(
                        rowBody,
                        .{ .x = x, .w = w, .ws = ws, .mesh = m_ptr },
                        out_sh,
                        m_ptr,
                        .{
                            .in_specs = .{
                                .x = .parse(.{ .k = .model }),
                                .w = .parse(.{ .k = .model }),
                                .ws = if (ws.dim(.k) == 1) .replicated else .parse(.{ .k = .model }),
                            },
                            .out_specs = .replicated,
                        },
                    );
                } else {
                    return zml.ops.manualComputation(
                        colBody,
                        .{ .x = x, .w = w, .ws = ws, .mesh = m_ptr },
                        out_sh,
                        m_ptr,
                        .{
                            .in_specs = .{
                                .x = .replicated,
                                .w = .parse(.{ .n = .model }),
                                .ws = .parse(.{ .n = .model }),
                            },
                            .out_specs = .parse(.{ .n = .model }),
                        },
                    );
                }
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
            .rhs_scale = .{ .bytes = ws_bytes, .dtype = .f32, .n_scales = n, .k_scales = sk, .block_n = 1, .block_k = if (sk == 1) k else tc.bk },
            .mode = .quantized_contract,
            .online_bk = if (sk == 1) k / @as(usize, @intCast(tp_size)) else tc.bk,
        });
        defer allocator.free(expected);
        _ = try oracle.expectCloseF64(allocator, out_sl.constData(), .bf16, expected, .{ .atol = 0.6, .rtol = 0.04, .min_close_fraction = 0.995 });
    }
}

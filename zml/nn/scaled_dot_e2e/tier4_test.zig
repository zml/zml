//! Tier 4 E2E Tests: Real-World DeepSeek-V4.1-Flash Multi-Layer Workloads
//! and 4-Device 2D DP×TP Sharding on TPU v7x (`<= 2 min` budget using `matMulF64Rows`).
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

fn fillRandomBF16Bytes(allocator: std.mem.Allocator, seed: u64, count: usize, scale: f64) ![]u8 {
    const raw = try allocator.alloc(u8, count * 2);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const out = std.mem.bytesAsSlice(u16, raw);
    for (out) |*dst| {
        const v: f32 = @floatCast((rand.float(f64) * 2.0 - 1.0) * scale);
        dst.* = oracle.encodeBF16(v);
    }
    return raw;
}

fn fillRandomF8E4M3Bytes(allocator: std.mem.Allocator, seed: u64, count: usize, scale: f64) ![]u8 {
    const raw = try allocator.alloc(u8, count);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (raw) |*dst| {
        dst.* = oracle.encodeF8E4M3FN((rand.float(f64) * 2.0 - 1.0) * scale);
    }
    return raw;
}

fn fillRandomF32Bytes(allocator: std.mem.Allocator, seed: u64, count: usize, lo: f64, hi: f64) ![]u8 {
    const raw = try allocator.alloc(u8, count * 4);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    const out = std.mem.bytesAsSlice(f32, raw);
    const span = hi - lo;
    for (out) |*dst| {
        dst.* = @floatCast(lo + rand.float(f64) * span);
    }
    return raw;
}

fn fillRandomPackedMxfp4Bytes(allocator: std.mem.Allocator, seed: u64, num_elems: usize) ![]u8 {
    std.debug.assert(num_elems % 2 == 0);
    const raw = try allocator.alloc(u8, num_elems / 2);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (raw) |*dst| {
        const lo = (rand.float(f64) * 2.0 - 1.0) * 2.0;
        const hi = (rand.float(f64) * 2.0 - 1.0) * 2.0;
        dst.* = oracle.packF4E2M1Pair(lo, hi);
    }
    return raw;
}

fn fillRandomE8M0Bytes(allocator: std.mem.Allocator, seed: u64, count: usize, min_exp: u8, max_exp: u8) ![]u8 {
    const raw = try allocator.alloc(u8, count);
    var prng = std.Random.DefaultPrng.init(seed);
    const rand = prng.random();
    for (raw) |*dst| {
        dst.* = rand.intRangeAtMost(u8, min_exp, max_exp);
    }
    return raw;
}

/// Memory-lean streaming row-subset `f64` reference for large DeepSeek projections (`N*K` up to 130M+):
/// decodes only the requested `row_indices` of `lhs` and streams `rhs` per block without allocating `N*K` `f64`s.
fn computeSelectedRowsF64(
    allocator: std.mem.Allocator,
    row_indices: []const usize,
    n: usize,
    k: usize,
    lhs_bytes: []const u8,
    lhs_dt: oracle.OperandDType,
    rhs_bytes: []const u8,
    rhs_dt: oracle.OperandDType,
    rhs_scale: oracle.ScaleSpec,
) ![]f64 {
    const lhs_rows = try allocator.alloc(f64, row_indices.len * k);
    defer allocator.free(lhs_rows);
    for (row_indices, 0..) |mi, dst_r| {
        for (0..k) |ki| {
            lhs_rows[dst_r * k + ki] = oracle.decodeElementF64(lhs_bytes, lhs_dt, mi * k + ki);
        }
    }

    const out = try allocator.alloc(f64, row_indices.len * n);
    @memset(out, 0.0);

    const bk = rhs_scale.block_k;
    const k_blocks = std.math.divCeil(usize, k, bk) catch unreachable;
    for (0..n) |ni| {
        for (0..k_blocks) |kb| {
            const k_start = kb * bk;
            const k_end = @min(k_start + bk, k);
            const s = oracle.decodeScaleF64(rhs_scale.bytes, rhs_scale.dtype, oracle.scaleIndex(rhs_scale, 0, ni, k_start));
            for (k_start..k_end) |ki| {
                const rv = oracle.decodeElementF64(rhs_bytes, rhs_dt, ni * k + ki) * s;
                for (0..row_indices.len) |dst_r| {
                    out[dst_r * n + ni] += lhs_rows[dst_r * k + ki] * rv;
                }
            }
        }
    }
    return out;
}

/// Computes `matMulF64Rows` where `lhs_f64` is already decoded `[num_rows, K]` (for chained layers).
fn computeSelectedRowsFromDecodedLhs(
    allocator: std.mem.Allocator,
    lhs_rows_f64: []const f64,
    num_rows: usize,
    n: usize,
    k: usize,
    rhs_bytes: []const u8,
    rhs_dt: oracle.OperandDType,
    rhs_scale: oracle.ScaleSpec,
) ![]f64 {
    const out = try allocator.alloc(f64, num_rows * n);
    @memset(out, 0.0);
    const bk = rhs_scale.block_k;
    const k_blocks = std.math.divCeil(usize, k, bk) catch unreachable;
    for (0..n) |ni| {
        for (0..k_blocks) |kb| {
            const k_start = kb * bk;
            const k_end = @min(k_start + bk, k);
            const s = oracle.decodeScaleF64(rhs_scale.bytes, rhs_scale.dtype, oracle.scaleIndex(rhs_scale, 0, ni, k_start));
            for (k_start..k_end) |ki| {
                const rv = oracle.decodeElementF64(rhs_bytes, rhs_dt, ni * k + ki) * s;
                for (0..num_rows) |r| {
                    out[r * n + ni] += lhs_rows_f64[r * k + ki] * rv;
                }
            }
        }
    }
    return out;
}

// ===========================================================================
// Scenario 1: DeepSeek-V4.1-Flash MLA Q/KV Projection Chain
// (`2112×7168`, `512×7168`, `7168×2048`)
// ===========================================================================

test "T4.1 DeepSeek MLA Q/KV projection chain (2112x7168, 512x7168, 7168x2048)" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const m: usize = 16;
    const k_model: usize = 7168;
    const n_qkv: usize = 2112; // non-128-aligned (divCeil(2112, 128) = 17)
    const n_kv: usize = 512;
    const k_attn: usize = 2048;

    const x_bytes = try fillRandomBF16Bytes(allocator, 4101, m * k_model, 0.5);
    defer allocator.free(x_bytes);
    const w_qkv_bytes = try fillRandomF8E4M3Bytes(allocator, 4102, n_qkv * k_model, 1.0);
    defer allocator.free(w_qkv_bytes);
    const s_qkv_bytes = try fillRandomF32Bytes(allocator, 4103, 17 * (k_model / 128), 0.05, 0.25);
    defer allocator.free(s_qkv_bytes);
    const w_kv_bytes = try fillRandomF8E4M3Bytes(allocator, 4104, n_kv * k_model, 1.0);
    defer allocator.free(w_kv_bytes);
    const s_kv_bytes = try fillRandomF32Bytes(allocator, 4105, n_kv * (k_model / 256), 0.05, 0.25);
    defer allocator.free(s_kv_bytes);
    const w_o_bytes = try fillRandomF8E4M3Bytes(allocator, 4106, k_model * k_attn, 1.0);
    defer allocator.free(w_o_bytes);
    const s_o_bytes = try fillRandomF32Bytes(allocator, 4107, k_model * (k_attn / 256), 0.05, 0.25);
    defer allocator.free(s_o_bytes);

    const x_sh: Shape = .init(.{ .m = m, .k = k_model }, .bf16);
    const w_qkv_sh: Shape = .init(.{ .n = n_qkv, .k = k_model }, .f8e4m3fn);
    const s_qkv_sh: Shape = .init(.{ .n = 17, .k = k_model / 128 }, .f32);
    const w_kv_sh: Shape = .init(.{ .n = n_kv, .k = k_model }, .f8e4m3fn);
    const s_kv_sh: Shape = .init(.{ .n = n_kv, .k = k_model / 256 }, .f32);
    const w_o_sh: Shape = .init(.{ .k = k_model, .d = k_attn }, .f8e4m3fn);
    const s_o_sh: Shape = .init(.{ .k = k_model, .d = k_attn / 256 }, .f32);

    var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
    defer x_buf.deinit();
    var w_qkv_buf = try Buffer.fromBytes(io, platform, w_qkv_sh, w_qkv_bytes);
    defer w_qkv_buf.deinit();
    var s_qkv_buf = try Buffer.fromBytes(io, platform, s_qkv_sh, s_qkv_bytes);
    defer s_qkv_buf.deinit();
    var w_kv_buf = try Buffer.fromBytes(io, platform, w_kv_sh, w_kv_bytes);
    defer w_kv_buf.deinit();
    var s_kv_buf = try Buffer.fromBytes(io, platform, s_kv_sh, s_kv_bytes);
    defer s_kv_buf.deinit();
    var w_o_buf = try Buffer.fromBytes(io, platform, w_o_sh, w_o_bytes);
    defer w_o_buf.deinit();
    var s_o_buf = try Buffer.fromBytes(io, platform, s_o_sh, s_o_bytes);
    defer s_o_buf.deinit();

    const Local = struct {
        const Outputs = struct { qkv: Tensor, out: Tensor };
        fn call(x: Tensor, w_qkv: Tensor, s_qkv: Tensor, w_kv: Tensor, s_kv: Tensor, w_o: Tensor, s_o: Tensor) Outputs {
            const req_qkv = fixtures.requantizeWeight(w_qkv, s_qkv, .fp8_block128, .fp8_block256, false);
            const qkv_lin: Linear = .{
                .weight = req_qkv.weight,
                .tag = Shape.toTag(.k),
                .quantization = .{ .scheme = req_qkv.scheme, .scales = req_qkv.scale },
            };
            const qkv = qkv_lin.forward(x, .bf16);
            const kv_lat = zml.nn.scaledDot(x, w_kv, null, s_kv, .f32, .k, .{}).convert(.bf16);
            const q_slice = qkv.slice(.n, .{ .start = 0, .end = 1536 });
            const attn_in = Tensor.concatenate(&.{ q_slice, kv_lat }, .n).renameTag(.n, .d);
            const out = zml.nn.scaledDot(attn_in, w_o, null, s_o, .bf16, .d, .{});
            return .{ .qkv = qkv, .out = out };
        }
    };

    var exe = try platform.compileFn(allocator, io, Local.call, .{
        Tensor.fromShape(x_sh),
        Tensor.fromShape(w_qkv_sh),
        Tensor.fromShape(s_qkv_sh),
        Tensor.fromShape(w_kv_sh),
        Tensor.fromShape(s_kv_sh),
        Tensor.fromShape(w_o_sh),
        Tensor.fromShape(s_o_sh),
    }, .{});
    defer exe.deinit();

    var out: zml.Bufferized(Local.Outputs) = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{ x_buf, w_qkv_buf, s_qkv_buf, w_kv_buf, s_kv_buf, w_o_buf, s_o_buf }, .{&out}, .{ .wait = true });
    defer zml.Buffer.deinitAll(Local.Outputs, &out);

    var qkv_sl = try out.qkv.toSliceAlloc(allocator, io);
    defer qkv_sl.free(allocator);
    var out_sl = try out.out.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const rows = [_]usize{ 0, 7, 15 };
    const exp_qkv = try computeSelectedRowsF64(allocator, &rows, n_qkv, k_model, x_bytes, .bf16, w_qkv_bytes, .f8e4m3fn, .{
        .bytes = s_qkv_bytes,
        .dtype = .f32,
        .n_scales = 17,
        .k_scales = k_model / 128,
        .block_n = 128,
        .block_k = 128,
    });
    defer allocator.free(exp_qkv);
    _ = try oracle.expectCloseF64Rows(allocator, qkv_sl.constData(), .bf16, n_qkv, &rows, exp_qkv, .{ .atol = 0.5, .rtol = 0.12, .min_close_fraction = 0.99 });

    const exp_kv = try computeSelectedRowsF64(allocator, &rows, n_kv, k_model, x_bytes, .bf16, w_kv_bytes, .f8e4m3fn, .{
        .bytes = s_kv_bytes,
        .dtype = .f32,
        .n_scales = n_kv,
        .k_scales = k_model / 256,
        .block_n = 1,
        .block_k = 256,
    });
    defer allocator.free(exp_kv);

    const attn_rows_f64 = try allocator.alloc(f64, rows.len * k_attn);
    defer allocator.free(attn_rows_f64);
    for (0..rows.len) |r| {
        @memcpy(attn_rows_f64[r * k_attn ..][0..1536], exp_qkv[r * n_qkv ..][0..1536]);
        @memcpy(attn_rows_f64[r * k_attn + 1536 ..][0..n_kv], exp_kv[r * n_kv ..][0..n_kv]);
    }
    const exp_out = try computeSelectedRowsFromDecodedLhs(allocator, attn_rows_f64, rows.len, k_model, k_attn, w_o_bytes, .f8e4m3fn, .{
        .bytes = s_o_bytes,
        .dtype = .f32,
        .n_scales = k_model,
        .k_scales = k_attn / 256,
        .block_n = 1,
        .block_k = 256,
    });
    defer allocator.free(exp_out);
    _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .bf16, k_model, &rows, exp_out, .{ .atol = 2.0, .rtol = 0.15, .min_close_fraction = 0.985 });
}

// ===========================================================================
// Scenario 2: DeepSeek Attention Out + Layer Chain (`4096×7168` -> `7168×4096`)
// ===========================================================================

test "T4.2 DeepSeek Attention projection chain (4096x7168 -> 7168x4096) with fp8_block512 & bias" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const m: usize = 32;
    const k0: usize = 7168;
    const h: usize = 4096;

    const x_bytes = try fillRandomBF16Bytes(allocator, 4201, m * k0, 0.5);
    defer allocator.free(x_bytes);
    const w1_bytes = try fillRandomF8E4M3Bytes(allocator, 4202, h * k0, 1.0);
    defer allocator.free(w1_bytes);
    const s1_bytes = try fillRandomF32Bytes(allocator, 4203, h * (k0 / 512), 0.05, 0.25);
    defer allocator.free(s1_bytes);
    const b1_bytes = try fillRandomBF16Bytes(allocator, 4204, h, 0.25);
    defer allocator.free(b1_bytes);
    const w2_bytes = try fillRandomF8E4M3Bytes(allocator, 4205, k0 * h, 1.0);
    defer allocator.free(w2_bytes);
    const s2_bytes = try fillRandomF32Bytes(allocator, 4206, k0 * (h / 512), 0.05, 0.25);
    defer allocator.free(s2_bytes);

    const x_sh: Shape = .init(.{ .m = m, .k = k0 }, .bf16);
    const w1_sh: Shape = .init(.{ .h = h, .k = k0 }, .f8e4m3fn);
    const s1_sh: Shape = .init(.{ .h = h, .k = k0 / 512 }, .f32);
    const b1_sh: Shape = .init(.{ .h = h }, .bf16);
    const w2_sh: Shape = .init(.{ .k = k0, .h = h }, .f8e4m3fn);
    const s2_sh: Shape = .init(.{ .k = k0, .h = h / 512 }, .f32);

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

    const Local = struct {
        fn call(x: Tensor, w1: Tensor, s1: Tensor, b1: Tensor, w2: Tensor, s2: Tensor) Tensor {
            const q1: Quantization = .{ .scheme = .fp8_block512, .scales = s1 };
            // M1 contract: quantizeInput returns null on .tpu for fp8_block512; pre-quantize via quantizeBlockFp8.
            if (zml.quantization.quantizeInput(q1, x, Shape.toTag(.k), zml.Compiler.current().platform) != null) {
                @panic("expected null quantizeInput for fp8_block512 on .tpu");
            }
            const qi1 = zml.quantization.quantizeBlockFp8(x, .k, 512, .f8e4m3fn, .f32);
            const l1: Linear = .{ .weight = w1, .bias = b1, .tag = Shape.toTag(.k), .quantization = q1 };
            const h_act = l1.forwardQuantized(qi1, .bf16);
            const l2: Linear = .{
                .weight = w2,
                .tag = Shape.toTag(.h),
                .quantization = .{ .scheme = .fp8_block512, .scales = s2 },
            };
            return l2.forward(h_act, .bf16).add(x);
        }
    };
    var exe = try platform.compileFn(allocator, io, Local.call, .{
        Tensor.fromShape(x_sh),
        Tensor.fromShape(w1_sh),
        Tensor.fromShape(s1_sh),
        Tensor.fromShape(b1_sh),
        Tensor.fromShape(w2_sh),
        Tensor.fromShape(s2_sh),
    }, .{});
    defer exe.deinit();
    var out_buf = try exe.eval(allocator, io, .{ x_buf, w1_buf, s1_buf, b1_buf, w2_buf, s2_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const rows = [_]usize{ 0, 15, 31 };
    const h_rows = try computeSelectedRowsF64(allocator, &rows, h, k0, x_bytes, .bf16, w1_bytes, .f8e4m3fn, .{
        .bytes = s1_bytes,
        .dtype = .f32,
        .n_scales = h,
        .k_scales = k0 / 512,
        .block_n = 1,
        .block_k = 512,
    });
    defer allocator.free(h_rows);
    for (0..rows.len) |r| for (0..h) |hi| {
        h_rows[r * h + hi] += oracle.decodeElementF64(b1_bytes, .bf16, hi);
    };
    const out_rows = try computeSelectedRowsFromDecodedLhs(allocator, h_rows, rows.len, k0, h, w2_bytes, .f8e4m3fn, .{
        .bytes = s2_bytes,
        .dtype = .f32,
        .n_scales = k0,
        .k_scales = h / 512,
        .block_n = 1,
        .block_k = 512,
    });
    defer allocator.free(out_rows);
    for (rows, 0..) |mi, r| for (0..k0) |ki| {
        out_rows[r * k0 + ki] += oracle.decodeElementF64(x_bytes, .bf16, mi * k0 + ki);
    };

    _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .bf16, k0, &rows, out_rows, .{ .atol = 1.5, .rtol = 0.12, .min_close_fraction = 0.99 });
}

// ===========================================================================
// Scenario 3: DeepSeek SwiGLU MLP (`18432×7168` gate/up -> `7168×9216` down)
// Decode (`M=6`) and Prefill (`M=512`)
// ===========================================================================

test "T4.3 DeepSeek SwiGLU MLP (18432x7168 -> 7168x9216) decode M=6 and prefill M=512" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const k_model: usize = 7168;
    const n_gate_up: usize = 18432;
    const n_ffn: usize = 9216;

    const w_gu_bytes = try fillRandomF8E4M3Bytes(allocator, 4301, n_gate_up * k_model, 0.8);
    defer allocator.free(w_gu_bytes);
    const s_gu_bytes = try fillRandomF32Bytes(allocator, 4302, n_gate_up * (k_model / 256), 0.05, 0.2);
    defer allocator.free(s_gu_bytes);
    const w_dn_bytes = try fillRandomF8E4M3Bytes(allocator, 4303, k_model * n_ffn, 0.8);
    defer allocator.free(w_dn_bytes);
    const s_dn_bytes = try fillRandomF32Bytes(allocator, 4304, k_model * (n_ffn / 512), 0.05, 0.2);
    defer allocator.free(s_dn_bytes);

    const w_gu_sh: Shape = .init(.{ .n = n_gate_up, .k = k_model }, .f8e4m3fn);
    const s_gu_sh: Shape = .init(.{ .n = n_gate_up, .k = k_model / 256 }, .f32);
    const w_dn_sh: Shape = .init(.{ .k = k_model, .h = n_ffn }, .f8e4m3fn);
    const s_dn_sh: Shape = .init(.{ .k = k_model, .h = n_ffn / 512 }, .f32);

    var w_gu_buf = try Buffer.fromBytes(io, platform, w_gu_sh, w_gu_bytes);
    defer w_gu_buf.deinit();
    var s_gu_buf = try Buffer.fromBytes(io, platform, s_gu_sh, s_gu_bytes);
    defer s_gu_buf.deinit();
    var w_dn_buf = try Buffer.fromBytes(io, platform, w_dn_sh, w_dn_bytes);
    defer w_dn_buf.deinit();
    var s_dn_buf = try Buffer.fromBytes(io, platform, s_dn_sh, s_dn_bytes);
    defer s_dn_buf.deinit();

    inline for (.{ @as(usize, 6), @as(usize, 512) }) |m| {
        const x_bytes = try fillRandomBF16Bytes(allocator, 4310 + m, m * k_model, 0.5);
        defer allocator.free(x_bytes);
        const x_sh: Shape = .init(.{ .m = m, .k = k_model }, .bf16);
        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();

        const Local = struct {
            fn call(x: Tensor, w_gu: Tensor, s_gu: Tensor, w_dn: Tensor, s_dn: Tensor) Tensor {
                const gu = zml.nn.scaledDot(x, w_gu, null, s_gu, .bf16, .k, .{});
                const gate = gu.slice(.n, .{ .start = 0, .end = n_ffn }).renameTag(.n, .h);
                const up = gu.slice(.n, .{ .start = n_ffn, .end = n_gate_up }).renameTag(.n, .h);
                const act = gate.silu().mul(up);
                return zml.nn.scaledDot(act, w_dn, null, s_dn, .bf16, .h, .{});
            }
        };
        var exe = try platform.compileFn(allocator, io, Local.call, .{
            Tensor.fromShape(x_sh),
            Tensor.fromShape(w_gu_sh),
            Tensor.fromShape(s_gu_sh),
            Tensor.fromShape(w_dn_sh),
            Tensor.fromShape(s_dn_sh),
        }, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_gu_buf, s_gu_buf, w_dn_buf, s_dn_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const rows = [_]usize{ 0, m - 1 };
        const gu_rows = try computeSelectedRowsF64(allocator, &rows, n_gate_up, k_model, x_bytes, .bf16, w_gu_bytes, .f8e4m3fn, .{
            .bytes = s_gu_bytes,
            .dtype = .f32,
            .n_scales = n_gate_up,
            .k_scales = k_model / 256,
            .block_n = 1,
            .block_k = 256,
        });
        defer allocator.free(gu_rows);

        const act_rows = try allocator.alloc(f64, rows.len * n_ffn);
        defer allocator.free(act_rows);
        for (0..rows.len) |r| {
            for (0..n_ffn) |hi| {
                const g = gu_rows[r * n_gate_up + hi];
                const u = gu_rows[r * n_gate_up + n_ffn + hi];
                const silu_g = g / (1.0 + @exp(-g));
                act_rows[r * n_ffn + hi] = silu_g * u;
            }
        }

        const out_rows = try computeSelectedRowsFromDecodedLhs(allocator, act_rows, rows.len, k_model, n_ffn, w_dn_bytes, .f8e4m3fn, .{
            .bytes = s_dn_bytes,
            .dtype = .f32,
            .n_scales = k_model,
            .k_scales = n_ffn / 512,
            .block_n = 1,
            .block_k = 512,
        });
        defer allocator.free(out_rows);
        _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .bf16, k_model, &rows, out_rows, .{ .atol = 3.0, .rtol = 0.15, .min_close_fraction = 0.985 });
    }
}

// ===========================================================================
// Scenario 4: 4-Device 2D DP×TP (`LogicalMesh.init(..., .{2, 2})`)
// + `manualComputation` (`8192×8192`, `2048×7168`), skips cleanly if < 4 devices
// ===========================================================================

test "T4.4 4-device 2D DPxTP manualComputation (8192x8192 and 2048x7168)" {
    const platform = try requireTpu();
    if (platform.devices.len < 4) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const logical = try Sharding.LogicalMesh.init(.{ .data, .model }, &.{ .low_bandwidth, .high_bandwidth }, &.{ 2, 2 });
    const mesh: Sharding.Mesh = try .init("t4_dp_tp", &platform.physical_mesh, logical, .suggest(logical, &platform.physical_mesh));
    try std.testing.expectEqual(@as(u32, 2), mesh.numPartitionsForLogicalAxis(.data));
    try std.testing.expectEqual(@as(u32, 2), mesh.numPartitionsForLogicalAxis(.model));

    // Subtest A: Column-parallel 2D DPxTP (8192x8192, fp8_block256)
    {
        const m: usize = 64;
        const n: usize = 8192;
        const k: usize = 8192;

        const x_bytes = try fillRandomBF16Bytes(allocator, 4401, m * k, 0.5);
        defer allocator.free(x_bytes);
        const w_bytes = try fillRandomF8E4M3Bytes(allocator, 4402, n * k, 1.0);
        defer allocator.free(w_bytes);
        const s_bytes = try fillRandomF32Bytes(allocator, 4403, n * (k / 256), 0.05, 0.25);
        defer allocator.free(s_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const s_sh: Shape = .init(.{ .n = n, .k = k / 256 }, .f32);
        const out_sh: Shape = .init(.{ .m = m, .n = n }, .bf16);

        var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
        defer x_buf.deinit();
        var w_buf = try Buffer.fromBytes(io, platform, w_sh, w_bytes);
        defer w_buf.deinit();
        var s_buf = try Buffer.fromBytes(io, platform, s_sh, s_bytes);
        defer s_buf.deinit();

        const Local = struct {
            const Inputs = struct { x: Tensor, w: Tensor, s: Tensor };
            fn body(in: Inputs, _: Shape) Tensor {
                return zml.nn.scaledDot(in.x, in.w, null, in.s, .bf16, .k, .{});
            }
            fn call(x: Tensor, w: Tensor, s: Tensor, m_ptr: *const Sharding.Mesh) Tensor {
                const o_sh: Shape = .init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .bf16);
                return zml.ops.manualComputation(body, .{ .x = x, .w = w, .s = s }, o_sh, m_ptr, .{
                    .in_specs = .{ .x = .parse(.{ .m = .data }), .w = .parse(.{ .n = .model }), .s = .parse(.{ .n = .model }) },
                    .out_specs = .parse(.{ .m = .data, .n = .model }),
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
        try std.testing.expectEqualDeep(out_sh.withPartitioning(&mesh, .{ .m = .data, .n = .model })._sharding, exe.output_shapes[0]._sharding);

        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const rows = [_]usize{ 0, 31, 32, 63 };
        const exp_rows = try computeSelectedRowsF64(allocator, &rows, n, k, x_bytes, .bf16, w_bytes, .f8e4m3fn, .{
            .bytes = s_bytes,
            .dtype = .f32,
            .n_scales = n,
            .k_scales = k / 256,
            .block_n = 1,
            .block_k = 256,
        });
        defer allocator.free(exp_rows);
        _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .bf16, n, &rows, exp_rows, .{ .atol = 1.0, .rtol = 0.12, .min_close_fraction = 0.99 });
    }

    // Subtest B: Row-parallel 2D DPxTP (2048x7168, allReduceOnAxis .model, per-channel)
    {
        const m: usize = 32;
        const n: usize = 2048;
        const k: usize = 7168;

        const x_bytes = try fillRandomBF16Bytes(allocator, 4411, m * k, 0.5);
        defer allocator.free(x_bytes);
        const w_bytes = try fillRandomF8E4M3Bytes(allocator, 4412, n * k, 1.0);
        defer allocator.free(w_bytes);
        const s_bytes = try fillRandomF32Bytes(allocator, 4413, n, 0.05, 0.25);
        defer allocator.free(s_bytes);

        const x_sh: Shape = .init(.{ .m = m, .k = k }, .bf16);
        const w_sh: Shape = .init(.{ .n = n, .k = k }, .f8e4m3fn);
        const s_sh: Shape = .init(.{ .n = n, .k = 1 }, .f32);
        const out_sh: Shape = .init(.{ .m = m, .n = n }, .bf16);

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
                return zml.ops.allReduceOnAxis(p, Tensor.add, in.mesh, .model).convert(.bf16);
            }
            fn call(x: Tensor, w: Tensor, s: Tensor, m_ptr: *const Sharding.Mesh) Tensor {
                const o_sh: Shape = .init(.{ .m = x.dim(.m), .n = w.dim(.n) }, .bf16);
                return zml.ops.manualComputation(body, .{ .x = x, .w = w, .s = s, .mesh = m_ptr }, o_sh, m_ptr, .{
                    .in_specs = .{ .x = .parse(.{ .m = .data, .k = .model }), .w = .parse(.{ .k = .model }), .s = .replicated },
                    .out_specs = .parse(.{ .m = .data }),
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
        try std.testing.expectEqualDeep(out_sh.withPartitioning(&mesh, .{ .m = .data })._sharding, exe.output_shapes[0]._sharding);

        var out_buf = try exe.eval(allocator, io, .{ x_buf, w_buf, s_buf });
        defer out_buf.deinit();
        var out_sl = try out_buf.toSliceAlloc(allocator, io);
        defer out_sl.free(allocator);

        const rows = [_]usize{ 0, 15, 16, 31 };
        const exp_rows = try computeSelectedRowsF64(allocator, &rows, n, k, x_bytes, .bf16, w_bytes, .f8e4m3fn, .{
            .bytes = s_bytes,
            .dtype = .f32,
            .n_scales = n,
            .k_scales = 1,
            .block_n = 1,
            .block_k = k,
        });
        defer allocator.free(exp_rows);
        _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .bf16, n, &rows, exp_rows, .{ .atol = 1.0, .rtol = 0.12, .min_close_fraction = 0.99 });
    }
}

// ===========================================================================
// Scenario 5: Mixed-Precision Requantization Fallback Chain
// (`mxfp4` -> `fp8_block512`, `fp8_block128` -> `fp8_per_channel`, Tier 3 `bk128`)
// ===========================================================================

test "T4.5 Mixed-precision requantization chain (mxfp4->bk512, bk128->per_channel, Tier 3 bk128)" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const m: usize = 16;
    const k0: usize = 2048;
    const h1: usize = 1024;
    const h2: usize = 1024;
    const n_out: usize = 1024;

    const x_bytes = try fillRandomBF16Bytes(allocator, 4501, m * k0, 0.5);
    defer allocator.free(x_bytes);
    const w1_bytes = try fillRandomPackedMxfp4Bytes(allocator, 4502, h1 * k0);
    defer allocator.free(w1_bytes);
    const s1_bytes = try fillRandomE8M0Bytes(allocator, 4503, h1 * (k0 / 32), 124, 126); // 2^-3 .. 2^-1
    defer allocator.free(s1_bytes);

    const w2_bytes = try fillRandomF8E4M3Bytes(allocator, 4504, h2 * h1, 1.0);
    defer allocator.free(w2_bytes);
    const s2_bytes = try fillRandomF32Bytes(allocator, 4505, (h2 / 128) * (h1 / 128), 0.05, 0.2);
    defer allocator.free(s2_bytes);

    const w3_bytes = try fillRandomF8E4M3Bytes(allocator, 4506, n_out * h2, 1.0);
    defer allocator.free(w3_bytes);
    const s3_bytes = try fillRandomF32Bytes(allocator, 4507, (n_out / 128) * (h2 / 128), 0.05, 0.2);
    defer allocator.free(s3_bytes);

    const x_sh: Shape = .init(.{ .m = m, .k = k0 }, .bf16);
    const w1_sh: Shape = .init(.{ .a = h1, .k = k0 / 2 }, .u8);
    const s1_sh: Shape = .init(.{ .a = h1, .k = k0 / 32 }, .f8e8m0);
    const w2_sh: Shape = .init(.{ .b = h2, .a = h1 }, .f8e4m3fn);
    const s2_sh: Shape = .init(.{ .b = h2 / 128, .a = h1 / 128 }, .f32);
    const w3_sh: Shape = .init(.{ .n = n_out, .b = h2 }, .f8e4m3fn);
    const s3_sh: Shape = .init(.{ .n = n_out / 128, .b = h2 / 128 }, .f32);

    var x_buf = try Buffer.fromBytes(io, platform, x_sh, x_bytes);
    defer x_buf.deinit();
    var w1_buf = try Buffer.fromBytes(io, platform, w1_sh, w1_bytes);
    defer w1_buf.deinit();
    var s1_buf = try Buffer.fromBytes(io, platform, s1_sh, s1_bytes);
    defer s1_buf.deinit();
    var w2_buf = try Buffer.fromBytes(io, platform, w2_sh, w2_bytes);
    defer w2_buf.deinit();
    var s2_buf = try Buffer.fromBytes(io, platform, s2_sh, s2_bytes);
    defer s2_buf.deinit();
    var w3_buf = try Buffer.fromBytes(io, platform, w3_sh, w3_bytes);
    defer w3_buf.deinit();
    var s3_buf = try Buffer.fromBytes(io, platform, s3_sh, s3_bytes);
    defer s3_buf.deinit();

    const Local = struct {
        fn call(x: Tensor, w1: Tensor, s1: Tensor, w2: Tensor, s2: Tensor, w3: Tensor, s3: Tensor) Tensor {
            const req1 = fixtures.requantizeWeight(w1, s1, .mxfp4, .fp8_block512, false);
            const l1: Linear = .{ .weight = req1.weight, .tag = Shape.toTag(.k), .quantization = .{ .scheme = req1.scheme, .scales = req1.scale } };
            const y1 = l1.forward(x, .bf16);

            const req2 = fixtures.requantizeWeight(w2, s2, .fp8_block128, .fp8_per_channel, false);
            const l2: Linear = .{ .weight = req2.weight, .tag = Shape.toTag(.a), .quantization = .{ .scheme = req2.scheme, .scales = req2.scale } };
            const y2 = l2.forward(y1, .bf16);

            // Keep Layer 3 in Tier 3 fp8_block128
            const l3: Linear = .{ .weight = w3, .tag = Shape.toTag(.b), .quantization = .{ .scheme = .fp8_block128, .scales = s3 } };
            return l3.forward(y2, .bf16);
        }
    };

    var exe = try platform.compileFn(allocator, io, Local.call, .{
        Tensor.fromShape(x_sh),
        Tensor.fromShape(w1_sh),
        Tensor.fromShape(s1_sh),
        Tensor.fromShape(w2_sh),
        Tensor.fromShape(s2_sh),
        Tensor.fromShape(w3_sh),
        Tensor.fromShape(s3_sh),
    }, .{});
    defer exe.deinit();
    var out_buf = try exe.eval(allocator, io, .{ x_buf, w1_buf, s1_buf, w2_buf, s2_buf, w3_buf, s3_buf });
    defer out_buf.deinit();
    var out_sl = try out_buf.toSliceAlloc(allocator, io);
    defer out_sl.free(allocator);

    const rows = [_]usize{ 0, 8, 15 };
    const y1_rows = try computeSelectedRowsF64(allocator, &rows, h1, k0, x_bytes, .bf16, w1_bytes, .f4e2m1_packed, .{
        .bytes = s1_bytes,
        .dtype = .f8e8m0,
        .n_scales = h1,
        .k_scales = k0 / 32,
        .block_n = 1,
        .block_k = 32,
    });
    defer allocator.free(y1_rows);
    const y2_rows = try computeSelectedRowsFromDecodedLhs(allocator, y1_rows, rows.len, h2, h1, w2_bytes, .f8e4m3fn, .{
        .bytes = s2_bytes,
        .dtype = .f32,
        .n_scales = h2 / 128,
        .k_scales = h1 / 128,
        .block_n = 128,
        .block_k = 128,
    });
    defer allocator.free(y2_rows);
    const y3_rows = try computeSelectedRowsFromDecodedLhs(allocator, y2_rows, rows.len, n_out, h2, w3_bytes, .f8e4m3fn, .{
        .bytes = s3_bytes,
        .dtype = .f32,
        .n_scales = n_out / 128,
        .k_scales = h2 / 128,
        .block_n = 128,
        .block_k = 128,
    });
    defer allocator.free(y3_rows);

    _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .bf16, n_out, &rows, y3_rows, .{ .atol = 3.0, .rtol = 0.20, .min_close_fraction = 0.98 });
}

// ===========================================================================
// Scenario 6: DeepSeek-V4.1-Flash Exact Checkpoint Format (`fp8_block32` [32,32] `ue8m0`) W8A16
// ===========================================================================

test "T4.6 DeepSeek-V4.1-Flash fp8_block32 [32,32] ue8m0 W8A16 decode (M=6) and prefill (M=512)" {
    const platform = try requireTpu();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    inline for (.{ @as(usize, 6), @as(usize, 512) }) |m| {
        const n: usize = 2048;
        const k: usize = 2048;
        const sn = n / 32;
        const sk = k / 32;

        const x_bytes = try fillRandomBF16Bytes(allocator, 4600 + m, m * k, 0.5);
        defer allocator.free(x_bytes);
        const w_bytes = try fillRandomF8E4M3Bytes(allocator, 4610 + m, n * k, 1.0);
        defer allocator.free(w_bytes);
        const s_bytes = try fillRandomE8M0Bytes(allocator, 4620 + m, sn * sk, 124, 128);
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

        const rows = [_]usize{ 0, m / 2, m - 1 };
        const exp_rows = try computeSelectedRowsF64(allocator, &rows, n, k, x_bytes, .bf16, w_bytes, .f8e4m3fn, .{
            .bytes = s_bytes,
            .dtype = .f8e8m0,
            .n_scales = sn,
            .k_scales = sk,
            .block_n = 32,
            .block_k = 32,
        });
        defer allocator.free(exp_rows);
        _ = try oracle.expectCloseF64Rows(allocator, out_sl.constData(), .bf16, n, &rows, exp_rows, .{ .atol = 0.75, .rtol = 0.05, .min_close_fraction = 0.995 });
    }
}

const std = @import("std");

const func = @import("mlir/dialects/func");
const mlir = @import("mlir");
const stdx = @import("stdx");
const zml = @import("zml");
const scaled_dot = @import("zml/kernels/scaled_dot");
const DataType = zml.DataType;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

fn divCeil(a: i64, b: i64) i64 {
    return @divFloor(a + b - 1, b);
}

fn inferBnSTest(n: i64, n_s: i64, block_k: i64) i64 {
    if (n_s == n) return 1;
    if (n_s == 1) return n;
    if (divCeil(n, block_k) == n_s) return block_k;
    const min_b = divCeil(n, n_s);
    const max_b = @divFloor(n - 1, n_s - 1);
    var b: i64 = 2;
    const limit = @max(n, 512);
    while (b <= limit) {
        if (divCeil(n, b) == n_s) return b;
        if (b > @divFloor(std.math.maxInt(i64), 2)) break;
        b *= 2;
    }
    const first_256 = divCeil(@max(@as(i64, 256), min_b), 256) * 256;
    if (first_256 <= max_b) return first_256;
    if (@mod(n, n_s) == 0) return @divExact(n, n_s);
    return min_b;
}

fn fillDeterministicF32(slice: []f32, seed: u64, scale_mag: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice) |*v| {
        const u = rng.float(f32) * 2.0 - 1.0;
        v.* = u * scale_mag;
    }
}

fn roundTiesToEven(x: f64) f64 {
    const f = @floor(x);
    const diff = x - f;
    if (diff < 0.5) return f;
    if (diff > 0.5) return f + 1.0;
    return if (@mod(f, 2.0) == 0.0) f else f + 1.0;
}

fn quantizeScalarF8E4M3FN(val: f64) f64 {
    if (!std.math.isFinite(val)) return 0.0;
    const sign: f64 = if (val < 0.0) -1.0 else 1.0;
    const a = @min(@abs(val), 448.0);
    if (a == 0.0) return 0.0;
    if (a < std.math.pow(f64, 2.0, -6.0)) {
        const step = std.math.pow(f64, 2.0, -9.0);
        return sign * roundTiesToEven(a / step) * step;
    }
    const exp_f = @floor(@log2(a));
    const step = std.math.pow(f64, 2.0, exp_f - 3.0);
    const q = roundTiesToEven(a / step) * step;
    return sign * @min(q, 448.0);
}

fn quantizeScalarF8E5M2(val: f64) f64 {
    if (!std.math.isFinite(val)) return 0.0;
    const sign: f64 = if (val < 0.0) -1.0 else 1.0;
    const a = @min(@abs(val), 57344.0);
    if (a == 0.0) return 0.0;
    if (a < std.math.pow(f64, 2.0, -14.0)) {
        const step = std.math.pow(f64, 2.0, -16.0);
        return sign * roundTiesToEven(a / step) * step;
    }
    const exp_f = @floor(@log2(a));
    const step = std.math.pow(f64, 2.0, exp_f - 2.0);
    const q = roundTiesToEven(a / step) * step;
    return sign * @min(q, 57344.0);
}

fn readElemAsF64(slice: zml.Slice, idx: usize) f64 {
    return switch (slice.dtype()) {
        .f32 => @floatCast(slice.items(f32)[idx]),
        .bf16 => @floatCast(slice.items(zml.floats.BFloat16)[idx].toF32()),
        .f8e4m3fn => @floatCast(slice.items(zml.floats.Float8E4M3FN)[idx].toF32()),
        .f8e5m2 => @floatCast(slice.items(zml.floats.Float8E5M2)[idx].toF32()),
        .f8e8m0 => blk: {
            const v = slice.items(zml.floats.Float8E8M0)[idx];
            if (v.exponent == 255) break :blk std.math.nan(f64);
            break :blk @floatCast(v.toF32());
        },
        .u8 => blk: {
            const exp = slice.items(u8)[idx];
            if (exp == 255) break :blk std.math.nan(f64);
            break :blk @floatCast((zml.floats.Float8E8M0{ .exponent = exp }).toF32());
        },
        else => unreachable,
    };
}

fn writeF32ToSlice(slice: *zml.Slice, idx: usize, val: f32) void {
    switch (slice.dtype()) {
        .f32 => slice.items(f32)[idx] = val,
        .bf16 => slice.items(zml.floats.BFloat16)[idx] = .fromF32(val),
        .f8e4m3fn => slice.items(zml.floats.Float8E4M3FN)[idx] = .fromF32(val),
        .f8e5m2 => slice.items(zml.floats.Float8E5M2)[idx] = .fromF32(val),
        .f8e8m0 => slice.items(zml.floats.Float8E8M0)[idx] = .fromF32(val),
        .u8 => slice.items(u8)[idx] = zml.floats.Float8E8M0.fromF32(val).exponent,
        else => unreachable,
    }
}

/// Independent FP64 host oracle for blockwise scaled dot:
/// `lhs`: `[B?, M, K]`, `rhs`: `[B_rhs?, N, K]`, `lhs_scale`: optional, `rhs_scale`: `[B_rhs?, N_s, K_b]` or `[B_rhs?, K_b, 1, N]`.
/// When `simulate_online_quant` is true (BF16/F32 `lhs`), models per-block absmax FP8 quantization including
/// zero-row and non-finite (`inf`/`nan`) row zeroing so edge-case tests match exact kernel semantics.
fn hostBlockwiseReferenceF64(
    allocator: std.mem.Allocator,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: scaled_dot.BlockwiseScaledDotOpts,
) !zml.Slice {
    const lhs_dims = lhs.shape.dims();
    const rhs_dims = rhs.shape.dims();
    const m = lhs_dims[lhs_dims.len - 2];
    const k = lhs_dims[lhs_dims.len - 1];
    const n = rhs_dims[rhs_dims.len - 2];

    var b_lhs: i64 = 1;
    for (lhs_dims[0 .. lhs_dims.len - 2]) |d| b_lhs *= d;
    var b_rhs: i64 = 1;
    for (rhs_dims[0 .. rhs_dims.len - 2]) |d| b_rhs *= d;

    const bk = opts.block_k;
    const k_blocks = divCeil(k, bk);
    const is_online = (lhs.dtype() == .bf16 or lhs.dtype() == .f32);

    var out_dims_buf: [Shape.MAX_RANK]i64 = undefined;
    @memcpy(out_dims_buf[0 .. lhs_dims.len - 2], lhs_dims[0 .. lhs_dims.len - 2]);
    out_dims_buf[lhs_dims.len - 2] = m;
    out_dims_buf[lhs_dims.len - 1] = n;
    const out_shape = Shape.init(out_dims_buf[0..lhs_dims.len], .f32);
    const out = try zml.Slice.alloc(allocator, out_shape);
    errdefer out.free(allocator);

    const rs_dims = rhs_scale.shape.dims();
    const n_s = if (opts.rhs_scale_layout == .nk_blocks) rs_dims[rs_dims.len - 2] else n;
    const bn_s: i64 = if (n_s == n) 1 else inferBnSTest(n, n_s, bk);

    const fp8_max: f64 = if (rhs.dtype() == .f8e5m2) 57344.0 else 448.0;

    const rhs_f64 = try allocator.alloc(f64, @intCast(b_rhs * n * k));
    defer allocator.free(rhs_f64);
    for (0..rhs_f64.len) |i| rhs_f64[i] = readElemAsF64(rhs, i);

    const lhs_q_f64 = try allocator.alloc(f64, @intCast(b_lhs * m * k));
    defer allocator.free(lhs_q_f64);
    const lhs_s_f64 = try allocator.alloc(f64, @intCast(b_lhs * m * k_blocks));
    defer allocator.free(lhs_s_f64);
    const lhs_usable = try allocator.alloc(bool, @intCast(b_lhs * m * k_blocks));
    defer allocator.free(lhs_usable);

    for (0..@intCast(b_lhs)) |bu| {
        const b: i64 = @intCast(bu);
        for (0..@intCast(m)) |mu| {
            const mi: i64 = @intCast(mu);
            for (0..@intCast(k_blocks)) |kbu| {
                const kb: i64 = @intCast(kbu);
                const k_start = kb * bk;
                const k_end = @min(k, k_start + bk);
                const sk_idx: usize = @intCast((b * m + mi) * k_blocks + kb);

                var l_scale_eff: f64 = 1.0;
                var usable = true;
                if (is_online) {
                    var absmax: f64 = 0.0;
                    var kk: i64 = k_start;
                    while (kk < k_end) : (kk += 1) {
                        const l_idx: usize = @intCast((b * m + mi) * k + kk);
                        const v = readElemAsF64(lhs, l_idx);
                        if (!std.math.isFinite(v)) {
                            usable = false;
                            break;
                        }
                        const av = @abs(v);
                        if (av > absmax) absmax = av;
                    }
                    if (usable) {
                        const raw_s: f64 = absmax / fp8_max;
                        if (!(raw_s > 1e-30 and std.math.isFinite(raw_s))) {
                            usable = false;
                            l_scale_eff = 0.0;
                        } else {
                            l_scale_eff = raw_s;
                        }
                    } else {
                        l_scale_eff = 0.0;
                    }
                } else if (lhs_scale) |ls| {
                    const ls_dims = ls.shape.dims();
                    const ls_m = ls_dims[ls_dims.len - 2];
                    const ls_k = ls_dims[ls_dims.len - 1];
                    const b_ls: i64 = if (ls_dims.len > 2) ls_dims[0] else 1;
                    const lb: i64 = if (b_ls > 1) b else 0;
                    const lm: i64 = if (ls_m > 1) mi else 0;
                    const lk: i64 = if (ls_k > 1) kb else 0;
                    const ls_idx: usize = @intCast((lb * ls_m + lm) * ls_k + lk);
                    l_scale_eff = readElemAsF64(ls, ls_idx);
                }

                lhs_s_f64[sk_idx] = l_scale_eff;
                lhs_usable[sk_idx] = usable;
                var kk: i64 = k_start;
                while (kk < k_end) : (kk += 1) {
                    const l_idx: usize = @intCast((b * m + mi) * k + kk);
                    if (!usable) {
                        lhs_q_f64[l_idx] = 0.0;
                    } else {
                        var lv = readElemAsF64(lhs, l_idx);
                        if (is_online) {
                            const q_in = lv / l_scale_eff;
                            lv = if (rhs.dtype() == .f8e5m2)
                                quantizeScalarF8E5M2(q_in)
                            else
                                quantizeScalarF8E4M3FN(q_in);
                        }
                        lhs_q_f64[l_idx] = lv;
                    }
                }
            }
        }
    }

    const rs_f64 = try allocator.alloc(f64, @intCast(b_rhs * n * k_blocks));
    defer allocator.free(rs_f64);
    var b_rs: i64 = 1;
    const rs_lead = switch (opts.rhs_scale_layout) {
        .nk_blocks => rs_dims.len - 2,
        .k1n_blocks => rs_dims.len - 3,
    };
    for (rs_dims[0..rs_lead]) |d| b_rs *= d;
    for (0..@intCast(b_rhs)) |rbu| {
        const rb: i64 = @intCast(rbu);
        const rs_b: i64 = if (b_rs > 1) rb else 0;
        for (0..@intCast(n)) |nu| {
            const ni: i64 = @intCast(nu);
            for (0..@intCast(k_blocks)) |kbu| {
                const kb: i64 = @intCast(kbu);
                const r_scale_eff: f64 = switch (opts.rhs_scale_layout) {
                    .nk_blocks => blk: {
                        const ns_idx = @divFloor(ni, bn_s);
                        const idx: usize = @intCast((rs_b * n_s + ns_idx) * k_blocks + kb);
                        break :blk readElemAsF64(rhs_scale, idx);
                    },
                    .k1n_blocks => blk: {
                        const idx: usize = @intCast((rs_b * k_blocks + kb) * n + ni);
                        break :blk readElemAsF64(rhs_scale, idx);
                    },
                };
                rs_f64[@intCast((rb * n + ni) * k_blocks + kb)] = r_scale_eff;
            }
        }
    }

    const out_items = out.items(f32);
    var b: i64 = 0;
    while (b < b_lhs) : (b += 1) {
        const rb: i64 = if (b_rhs > 1) b else 0;
        var mi: i64 = 0;
        while (mi < m) : (mi += 1) {
            const l_base: usize = @intCast((b * m + mi) * k);
            const ls_base: usize = @intCast((b * m + mi) * k_blocks);
            var ni: i64 = 0;
            while (ni < n) : (ni += 1) {
                const r_base: usize = @intCast((rb * n + ni) * k);
                const rs_base: usize = @intCast((rb * n + ni) * k_blocks);
                var acc: f64 = 0.0;
                var kb: i64 = 0;
                while (kb < k_blocks) : (kb += 1) {
                    const kbu: usize = @intCast(kb);
                    if (!lhs_usable[ls_base + kbu]) continue;
                    const k_start: usize = @intCast(kb * bk);
                    const k_end: usize = @intCast(@min(k, (kb + 1) * bk));
                    const l_blk = lhs_q_f64[l_base + k_start .. l_base + k_end];
                    const r_blk = rhs_f64[r_base + k_start .. r_base + k_end];
                    var block_dot: f64 = 0.0;
                    for (l_blk, r_blk) |lv, rv| {
                        block_dot += lv * rv;
                    }
                    acc += block_dot * lhs_s_f64[ls_base + kbu] * rs_f64[rs_base + kbu];
                }
                const out_idx: usize = @intCast((b * m + mi) * n + ni);
                out_items[out_idx] = @floatCast(acc);
            }
        }
    }
    return out;
}

fn runAndCompare(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    lhs_host: zml.Slice,
    rhs_host: zml.Slice,
    lhs_scale_host: ?zml.Slice,
    rhs_scale_host: zml.Slice,
    opts: scaled_dot.BlockwiseScaledDotOpts,
    cmp_opts: zml.testing.CompareOpts,
) !void {
    const expected_f32 = try hostBlockwiseReferenceF64(allocator, lhs_host, rhs_host, lhs_scale_host, rhs_scale_host, opts);
    defer expected_f32.free(allocator);

    const expected = try zml.Slice.alloc(allocator, expected_f32.shape.withDtype(opts.out_dtype));
    defer expected.free(allocator);
    for (0..@intCast(expected_f32.shape.count())) |i| {
        writeF32ToSlice(&@constCast(&expected).*, i, expected_f32.items(f32)[i]);
    }

    var lhs_buf = try zml.Buffer.fromSlice(io, platform, lhs_host);
    defer lhs_buf.deinit();
    var rhs_buf = try zml.Buffer.fromSlice(io, platform, rhs_host);
    defer rhs_buf.deinit();
    var rhs_scale_buf = try zml.Buffer.fromSlice(io, platform, rhs_scale_host);
    defer rhs_scale_buf.deinit();

    var actual_buf: zml.Buffer = blk: {
        if (lhs_scale_host) |lsh| {
            var ls_buf = try zml.Buffer.fromSlice(io, platform, lsh);
            defer ls_buf.deinit();
            const exe = try zml.module.compile(
                allocator,
                io,
                scaled_dot.blockwiseScaledDot,
                .{ Tensor.fromShape(lhs_host.shape), Tensor.fromShape(rhs_host.shape), Tensor.fromShape(lsh.shape), Tensor.fromShape(rhs_scale_host.shape), opts },
                platform,
                .{},
            );
            defer exe.deinit();
            break :blk try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, ls_buf, rhs_scale_buf });
        } else {
            const exe = try zml.module.compile(
                allocator,
                io,
                scaled_dot.blockwiseScaledDot,
                .{ Tensor.fromShape(lhs_host.shape), Tensor.fromShape(rhs_host.shape), @as(?Tensor, null), Tensor.fromShape(rhs_scale_host.shape), opts },
                platform,
                .{},
            );
            defer exe.deinit();
            break :blk try exe.eval(allocator, io, .{ lhs_buf, rhs_buf, rhs_scale_buf });
        }
    };
    defer actual_buf.deinit();

    zml.testing.expectClose(io, expected, actual_buf, cmp_opts) catch |err| {
        const actual_sl = try actual_buf.toSliceAlloc(allocator, io);
        defer actual_sl.free(allocator);
        const count: usize = @min(@as(usize, 16), @as(usize, @intCast(expected.shape.count())));
        for (0..count) |i| {
            std.debug.print("  idx={d}: expected={d:.6} actual={d:.6}\n", .{ i, readElemAsF64(expected, i), readElemAsF64(actual_sl, i) });
        }
        return err;
    };
}

fn makeQuantizedSlice(allocator: std.mem.Allocator, shape: Shape, seed: u64, mag: f32) !zml.Slice {
    const sl = try zml.Slice.alloc(allocator, shape);
    const tmp = try allocator.alloc(f32, @intCast(shape.count()));
    defer allocator.free(tmp);
    fillDeterministicF32(tmp, seed, mag);
    for (tmp, 0..) |v, i| {
        writeF32ToSlice(&@constCast(&sl).*, i, v);
    }
    return sl;
}

fn makePositiveScaleSlice(allocator: std.mem.Allocator, shape: Shape, seed: u64, lo: f32, hi: f32) !zml.Slice {
    const sl = try zml.Slice.alloc(allocator, shape);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..@intCast(shape.count())) |i| {
        const v = lo + rng.float(f32) * (hi - lo);
        writeF32ToSlice(&@constCast(&sl).*, i, v);
    }
    return sl;
}

test "BlockwiseScaledDotOpts defaults match contract" {
    const opts: scaled_dot.BlockwiseScaledDotOpts = .{ .block_k = 256 };
    try std.testing.expectEqual(DataType.bf16, opts.out_dtype);
    try std.testing.expectEqual(.nk_blocks, opts.rhs_scale_layout);
    try std.testing.expectEqual(scaled_dot.ImplMode.auto, opts.impl);
    try std.testing.expectEqual(@as(?scaled_dot.TileConfig, null), opts.tile_override);
}

test "TPU blockwise online quant decode M=1,3,6,48,288 and prefill M=512 (bk=256,512,768)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const Case = struct { m: i64, n: i64, k: i64, bk: i64, lhs_dt: DataType, out_dt: DataType, impl: scaled_dot.ImplMode };
    const cases = [_]Case{
        .{ .m = 1, .n = 512, .k = 512, .bk = 256, .lhs_dt = .bf16, .out_dt = .bf16, .impl = .decode_full_k },
        .{ .m = 3, .n = 512, .k = 512, .bk = 256, .lhs_dt = .f32, .out_dt = .f32, .impl = .decode_full_k },
        .{ .m = 6, .n = 512, .k = 512, .bk = 512, .lhs_dt = .bf16, .out_dt = .bf16, .impl = .decode_full_k },
        .{ .m = 48, .n = 256, .k = 768, .bk = 768, .lhs_dt = .bf16, .out_dt = .f32, .impl = .auto },
        .{ .m = 288, .n = 256, .k = 512, .bk = 256, .lhs_dt = .bf16, .out_dt = .bf16, .impl = .auto },
        .{ .m = 512, .n = 256, .k = 512, .bk = 256, .lhs_dt = .bf16, .out_dt = .bf16, .impl = .tpu_matmul },
        .{ .m = 256, .n = 512, .k = 512, .bk = 512, .lhs_dt = .f32, .out_dt = .f32, .impl = .dual_mxu },
    };

    const n_cases = cases.len;
    var lhs_hosts: [n_cases]zml.Slice = undefined;
    var rhs_hosts: [n_cases]zml.Slice = undefined;
    var rs_hosts: [n_cases]zml.Slice = undefined;
    var exp_hosts: [n_cases]zml.Slice = undefined;
    var lhs_bufs: [n_cases]zml.Buffer = undefined;
    var rhs_bufs: [n_cases]zml.Buffer = undefined;
    var rs_bufs: [n_cases]zml.Buffer = undefined;
    var out_bufs: [n_cases]zml.Buffer = undefined;

    for (cases, 0..) |c, idx| {
        const k_blocks = divCeil(c.k, c.bk);
        lhs_hosts[idx] = try makeQuantizedSlice(a, Shape.init(.{ c.m, c.k }, c.lhs_dt), 100 + idx, 2.0);
        rhs_hosts[idx] = try makeQuantizedSlice(a, Shape.init(.{ c.n, c.k }, .f8e4m3fn), 200 + idx, 3.0);
        rs_hosts[idx] = try makePositiveScaleSlice(a, Shape.init(.{ c.n, k_blocks }, .f32), 300 + idx, 0.25, 1.5);
        const exp_f32 = try hostBlockwiseReferenceF64(a, lhs_hosts[idx], rhs_hosts[idx], null, rs_hosts[idx], .{
            .block_k = c.bk,
            .out_dtype = c.out_dt,
            .rhs_scale_layout = .nk_blocks,
        });
        defer exp_f32.free(a);
        exp_hosts[idx] = try zml.Slice.alloc(a, exp_f32.shape.withDtype(c.out_dt));
        for (0..@intCast(exp_f32.shape.count())) |ei| {
            writeF32ToSlice(&exp_hosts[idx], ei, exp_f32.items(f32)[ei]);
        }
        lhs_bufs[idx] = try zml.Buffer.fromSlice(io, platform, lhs_hosts[idx]);
        rhs_bufs[idx] = try zml.Buffer.fromSlice(io, platform, rhs_hosts[idx]);
        rs_bufs[idx] = try zml.Buffer.fromSlice(io, platform, rs_hosts[idx]);
    }
    defer for (0..n_cases) |idx| {
        lhs_hosts[idx].free(a);
        rhs_hosts[idx].free(a);
        rs_hosts[idx].free(a);
        exp_hosts[idx].free(a);
        lhs_bufs[idx].deinit();
        rhs_bufs[idx].deinit();
        rs_bufs[idx].deinit();
    };

    const Fns = struct {
        fn forward(
            x0: Tensor,
            w0: Tensor,
            s0: Tensor,
            x1: Tensor,
            w1: Tensor,
            s1: Tensor,
            x2: Tensor,
            w2: Tensor,
            s2: Tensor,
            x3: Tensor,
            w3: Tensor,
            s3: Tensor,
            x4: Tensor,
            w4: Tensor,
            s4: Tensor,
            x5: Tensor,
            w5: Tensor,
            s5: Tensor,
            x6: Tensor,
            w6: Tensor,
            s6: Tensor,
        ) [n_cases]Tensor {
            return .{
                scaled_dot.blockwiseScaledDot(x0, w0, null, s0, .{ .block_k = cases[0].bk, .out_dtype = cases[0].out_dt, .rhs_scale_layout = .nk_blocks, .impl = cases[0].impl }),
                scaled_dot.blockwiseScaledDot(x1, w1, null, s1, .{ .block_k = cases[1].bk, .out_dtype = cases[1].out_dt, .rhs_scale_layout = .nk_blocks, .impl = cases[1].impl }),
                scaled_dot.blockwiseScaledDot(x2, w2, null, s2, .{ .block_k = cases[2].bk, .out_dtype = cases[2].out_dt, .rhs_scale_layout = .nk_blocks, .impl = cases[2].impl }),
                scaled_dot.blockwiseScaledDot(x3, w3, null, s3, .{ .block_k = cases[3].bk, .out_dtype = cases[3].out_dt, .rhs_scale_layout = .nk_blocks, .impl = cases[3].impl }),
                scaled_dot.blockwiseScaledDot(x4, w4, null, s4, .{ .block_k = cases[4].bk, .out_dtype = cases[4].out_dt, .rhs_scale_layout = .nk_blocks, .impl = cases[4].impl }),
                scaled_dot.blockwiseScaledDot(x5, w5, null, s5, .{ .block_k = cases[5].bk, .out_dtype = cases[5].out_dt, .rhs_scale_layout = .nk_blocks, .impl = cases[5].impl }),
                scaled_dot.blockwiseScaledDot(x6, w6, null, s6, .{ .block_k = cases[6].bk, .out_dtype = cases[6].out_dt, .rhs_scale_layout = .nk_blocks, .impl = cases[6].impl }),
            };
        }
    };

    const exe = try zml.module.compile(
        a,
        io,
        Fns.forward,
        .{
            Tensor.fromShape(lhs_hosts[0].shape), Tensor.fromShape(rhs_hosts[0].shape), Tensor.fromShape(rs_hosts[0].shape),
            Tensor.fromShape(lhs_hosts[1].shape), Tensor.fromShape(rhs_hosts[1].shape), Tensor.fromShape(rs_hosts[1].shape),
            Tensor.fromShape(lhs_hosts[2].shape), Tensor.fromShape(rhs_hosts[2].shape), Tensor.fromShape(rs_hosts[2].shape),
            Tensor.fromShape(lhs_hosts[3].shape), Tensor.fromShape(rhs_hosts[3].shape), Tensor.fromShape(rs_hosts[3].shape),
            Tensor.fromShape(lhs_hosts[4].shape), Tensor.fromShape(rhs_hosts[4].shape), Tensor.fromShape(rs_hosts[4].shape),
            Tensor.fromShape(lhs_hosts[5].shape), Tensor.fromShape(rhs_hosts[5].shape), Tensor.fromShape(rs_hosts[5].shape),
            Tensor.fromShape(lhs_hosts[6].shape), Tensor.fromShape(rhs_hosts[6].shape), Tensor.fromShape(rs_hosts[6].shape),
        },
        platform,
        .{},
    );
    defer exe.deinit();

    var runner = try exe.runner(a);
    defer runner.deinit(a);
    runner.run(io, .{
        lhs_bufs[0], rhs_bufs[0], rs_bufs[0],
        lhs_bufs[1], rhs_bufs[1], rs_bufs[1],
        lhs_bufs[2], rhs_bufs[2], rs_bufs[2],
        lhs_bufs[3], rhs_bufs[3], rs_bufs[3],
        lhs_bufs[4], rhs_bufs[4], rs_bufs[4],
        lhs_bufs[5], rhs_bufs[5], rs_bufs[5],
        lhs_bufs[6], rhs_bufs[6], rs_bufs[6],
    }, .{
        &out_bufs[0], &out_bufs[1], &out_bufs[2], &out_bufs[3], &out_bufs[4], &out_bufs[5], &out_bufs[6],
    }, .{ .wait = true });
    defer for (&out_bufs) |*ob| ob.deinit();

    for (0..n_cases) |idx| {
        try zml.testing.expectClose(io, exp_hosts[idx], out_bufs[idx], .{
            .absolute_tolerance = 0.6,
            .relative_tolerance = 0.04,
            .minimum_close_fraction = 0.999,
        });
    }
}

test "TPU blockwise pre-quantized lhs_scale modes ([M, K/bk], [M, 1], [1, 1])" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const m: i64 = 32;
    const n: i64 = 256;
    const k: i64 = 512;
    const bk: i64 = 256;
    const k_blocks = @divExact(k, bk);

    const lhs = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f8e4m3fn), 401, 4.0);
    defer lhs.free(a);
    const rhs = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 402, 4.0);
    defer rhs.free(a);
    const rhs_scale = try makePositiveScaleSlice(a, Shape.init(.{ n, k_blocks }, .f32), 403, 0.1, 0.9);
    defer rhs_scale.free(a);

    const ls_full = try makePositiveScaleSlice(a, Shape.init(.{ m, k_blocks }, .f32), 410, 0.2, 1.2);
    defer ls_full.free(a);
    const ls_row = try makePositiveScaleSlice(a, Shape.init(.{ m, 1 }, .f32), 411, 0.2, 1.2);
    defer ls_row.free(a);
    const ls_scalar = try makePositiveScaleSlice(a, Shape.init(.{ 1, 1 }, .f32), 412, 0.2, 1.2);
    defer ls_scalar.free(a);

    const expected = [_]zml.Slice{
        try hostBlockwiseReferenceF64(a, lhs, rhs, ls_full, rhs_scale, .{ .block_k = bk, .out_dtype = .f32 }),
        try hostBlockwiseReferenceF64(a, lhs, rhs, ls_full, rhs_scale, .{ .block_k = bk, .out_dtype = .f32 }),
        try hostBlockwiseReferenceF64(a, lhs, rhs, ls_row, rhs_scale, .{ .block_k = bk, .out_dtype = .f32 }),
        try hostBlockwiseReferenceF64(a, lhs, rhs, ls_scalar, rhs_scale, .{ .block_k = bk, .out_dtype = .f32 }),
    };
    defer for (expected) |e| e.free(a);

    var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs);
    defer lhs_b.deinit();
    var rhs_b = try zml.Buffer.fromSlice(io, platform, rhs);
    defer rhs_b.deinit();
    var rs_b = try zml.Buffer.fromSlice(io, platform, rhs_scale);
    defer rs_b.deinit();
    var lsf_b = try zml.Buffer.fromSlice(io, platform, ls_full);
    defer lsf_b.deinit();
    var lsr_b = try zml.Buffer.fromSlice(io, platform, ls_row);
    defer lsr_b.deinit();
    var lss_b = try zml.Buffer.fromSlice(io, platform, ls_scalar);
    defer lss_b.deinit();

    const Fns = struct {
        fn forward(x: Tensor, w: Tensor, rs: Tensor, lf: Tensor, lr: Tensor, ls: Tensor) [4]Tensor {
            return .{
                scaled_dot.blockwiseScaledDot(x, w, lf, rs, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks, .impl = .decode_full_k }),
                scaled_dot.blockwiseScaledDot(x, w, lf, rs, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks, .impl = .tpu_matmul }),
                scaled_dot.blockwiseScaledDot(x, w, lr, rs, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks, .impl = .decode_full_k }),
                scaled_dot.blockwiseScaledDot(x, w, ls, rs, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks, .impl = .tpu_matmul }),
            };
        }
    };

    const exe = try zml.module.compile(
        a,
        io,
        Fns.forward,
        .{
            Tensor.fromShape(lhs.shape),
            Tensor.fromShape(rhs.shape),
            Tensor.fromShape(rhs_scale.shape),
            Tensor.fromShape(ls_full.shape),
            Tensor.fromShape(ls_row.shape),
            Tensor.fromShape(ls_scalar.shape),
        },
        platform,
        .{},
    );
    defer exe.deinit();

    var runner = try exe.runner(a);
    defer runner.deinit(a);
    var out_b: [4]zml.Buffer = undefined;
    runner.run(io, .{ lhs_b, rhs_b, rs_b, lsf_b, lsr_b, lss_b }, .{ &out_b[0], &out_b[1], &out_b[2], &out_b[3] }, .{ .wait = true });
    defer for (&out_b) |*ob| ob.deinit();

    for (0..4) |idx| {
        try zml.testing.expectClose(io, expected[idx], out_b[idx], .{
            .absolute_tolerance = 1.0,
            .relative_tolerance = 0.04,
            .minimum_close_fraction = 0.999,
        });
    }
}

test "TPU blockwise rhs_scale layouts (.nk_blocks 2D [N/128, K/bk], N=300/600, .k1n_blocks, and .f8e8m0)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const m: i64 = 48;
    const n: i64 = 512;
    const k: i64 = 512;
    const bk: i64 = 256;
    const k_blocks = @divExact(k, bk);

    const lhs = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f8e4m3fn), 501, 2.0);
    defer lhs.free(a);
    const rhs = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 502, 2.0);
    defer rhs.free(a);
    const ls = try makePositiveScaleSlice(a, Shape.init(.{ m, k_blocks }, .f32), 503, 0.5, 1.5);
    defer ls.free(a);

    // 1. 2D block scale [N/128, K/bk], 2. Native .k1n_blocks [K/bk, 1, N], 3. E8M0 (.f8e8m0), 4. N=300 bk=256, 5. N=600 bk=512
    const rs_2d = try makePositiveScaleSlice(a, Shape.init(.{ @divExact(n, 128), k_blocks }, .f32), 504, 0.25, 1.0);
    defer rs_2d.free(a);
    const rs_k1n = try makePositiveScaleSlice(a, Shape.init(.{ k_blocks, 1, n }, .f32), 505, 0.25, 1.0);
    defer rs_k1n.free(a);
    const rs_e8m0 = try makePositiveScaleSlice(a, Shape.init(.{ n, k_blocks }, .f8e8m0), 506, 0.25, 2.0);
    defer rs_e8m0.free(a);

    const l_300 = try makeQuantizedSlice(a, Shape.init(.{ 32, 256 }, .bf16), 520, 2.0);
    defer l_300.free(a);
    const r_300 = try makeQuantizedSlice(a, Shape.init(.{ 300, 256 }, .f8e4m3fn), 521, 2.0);
    defer r_300.free(a);
    const rs_300 = try makePositiveScaleSlice(a, Shape.init(.{ divCeil(300, 256), 1 }, .f32), 522, 0.25, 1.25);
    defer rs_300.free(a);

    const l_600 = try makeQuantizedSlice(a, Shape.init(.{ 32, 512 }, .bf16), 523, 2.0);
    defer l_600.free(a);
    const r_600 = try makeQuantizedSlice(a, Shape.init(.{ 600, 512 }, .f8e4m3fn), 524, 2.0);
    defer r_600.free(a);
    const rs_600 = try makePositiveScaleSlice(a, Shape.init(.{ divCeil(600, 512), 1 }, .f32), 525, 0.25, 1.25);
    defer rs_600.free(a);

    const exp0_f32 = try hostBlockwiseReferenceF64(a, lhs, rhs, ls, rs_2d, .{ .block_k = bk, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks });
    defer exp0_f32.free(a);
    const exp0 = try zml.Slice.alloc(a, exp0_f32.shape.withDtype(.bf16));
    defer exp0.free(a);
    for (0..@intCast(exp0_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp0).*, i, exp0_f32.items(f32)[i]);

    const exp1 = try hostBlockwiseReferenceF64(a, lhs, rhs, ls, rs_k1n, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .k1n_blocks });
    defer exp1.free(a);
    const exp2 = try hostBlockwiseReferenceF64(a, lhs, rhs, ls, rs_e8m0, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks });
    defer exp2.free(a);
    const exp3 = try hostBlockwiseReferenceF64(a, l_300, r_300, null, rs_300, .{ .block_k = 256, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks });
    defer exp3.free(a);
    const exp4 = try hostBlockwiseReferenceF64(a, l_600, r_600, null, rs_600, .{ .block_k = 512, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks });
    defer exp4.free(a);

    var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs);
    defer lhs_b.deinit();
    var rhs_b = try zml.Buffer.fromSlice(io, platform, rhs);
    defer rhs_b.deinit();
    var ls_b = try zml.Buffer.fromSlice(io, platform, ls);
    defer ls_b.deinit();
    var rs2d_b = try zml.Buffer.fromSlice(io, platform, rs_2d);
    defer rs2d_b.deinit();
    var rsk1n_b = try zml.Buffer.fromSlice(io, platform, rs_k1n);
    defer rsk1n_b.deinit();
    var rse8_b = try zml.Buffer.fromSlice(io, platform, rs_e8m0);
    defer rse8_b.deinit();
    var l300_b = try zml.Buffer.fromSlice(io, platform, l_300);
    defer l300_b.deinit();
    var r300_b = try zml.Buffer.fromSlice(io, platform, r_300);
    defer r300_b.deinit();
    var rs300_b = try zml.Buffer.fromSlice(io, platform, rs_300);
    defer rs300_b.deinit();
    var l600_b = try zml.Buffer.fromSlice(io, platform, l_600);
    defer l600_b.deinit();
    var r600_b = try zml.Buffer.fromSlice(io, platform, r_600);
    defer r600_b.deinit();
    var rs600_b = try zml.Buffer.fromSlice(io, platform, rs_600);
    defer rs600_b.deinit();

    const Fns = struct {
        fn forward(
            x: Tensor,
            w: Tensor,
            l_s: Tensor,
            r2d: Tensor,
            rk1n: Tensor,
            re8: Tensor,
            x3: Tensor,
            w3: Tensor,
            s3: Tensor,
            x6: Tensor,
            w6: Tensor,
            s6: Tensor,
        ) [5]Tensor {
            return .{
                scaled_dot.blockwiseScaledDot(x, w, l_s, r2d, .{ .block_k = bk, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks }),
                scaled_dot.blockwiseScaledDot(x, w, l_s, rk1n, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .k1n_blocks }),
                scaled_dot.blockwiseScaledDot(x, w, l_s, re8, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks }),
                scaled_dot.blockwiseScaledDot(x3, w3, null, s3, .{ .block_k = 256, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks }),
                scaled_dot.blockwiseScaledDot(x6, w6, null, s6, .{ .block_k = 512, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks }),
            };
        }
    };

    const exe = try zml.module.compile(
        a,
        io,
        Fns.forward,
        .{
            Tensor.fromShape(lhs.shape),   Tensor.fromShape(rhs.shape),    Tensor.fromShape(ls.shape),
            Tensor.fromShape(rs_2d.shape), Tensor.fromShape(rs_k1n.shape), Tensor.fromShape(rs_e8m0.shape),
            Tensor.fromShape(l_300.shape), Tensor.fromShape(r_300.shape),  Tensor.fromShape(rs_300.shape),
            Tensor.fromShape(l_600.shape), Tensor.fromShape(r_600.shape),  Tensor.fromShape(rs_600.shape),
        },
        platform,
        .{},
    );
    defer exe.deinit();

    var runner = try exe.runner(a);
    defer runner.deinit(a);
    var out_b: [5]zml.Buffer = undefined;
    runner.run(io, .{
        lhs_b, rhs_b, ls_b, rs2d_b, rsk1n_b, rse8_b, l300_b, r300_b, rs300_b, l600_b, r600_b, rs600_b,
    }, .{ &out_b[0], &out_b[1], &out_b[2], &out_b[3], &out_b[4] }, .{ .wait = true });
    defer for (&out_b) |*ob| ob.deinit();

    const expected = [_]zml.Slice{ exp0, exp1, exp2, exp3, exp4 };
    for (0..5) |idx| {
        try zml.testing.expectClose(io, expected[idx], out_b[idx], .{
            .absolute_tolerance = 0.4,
            .relative_tolerance = 0.04,
            .minimum_close_fraction = 0.999,
        });
    }
}

test "TPU blockwise edge cases: N=2112, K=192 (< bk), K=768 (K % bk != 0), tpu_matmul n_lane_mult=1" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const lhs0 = try makeQuantizedSlice(a, Shape.init(.{ 16, 768 }, .bf16), 601, 2.0);
    defer lhs0.free(a);
    const rhs0 = try makeQuantizedSlice(a, Shape.init(.{ 2112, 768 }, .f8e4m3fn), 602, 2.0);
    defer rhs0.free(a);
    const rs0 = try makePositiveScaleSlice(a, Shape.init(.{ 2112, 2 }, .f32), 603, 0.2, 1.0);
    defer rs0.free(a);

    const lhs1 = try makeQuantizedSlice(a, Shape.init(.{ 32, 192 }, .bf16), 604, 2.0);
    defer lhs1.free(a);
    const rhs1 = try makeQuantizedSlice(a, Shape.init(.{ 512, 192 }, .f8e4m3fn), 605, 2.0);
    defer rhs1.free(a);
    const rs1 = try makePositiveScaleSlice(a, Shape.init(.{ 512, 1 }, .f32), 606, 0.2, 1.0);
    defer rs1.free(a);

    const exp0_f32 = try hostBlockwiseReferenceF64(a, lhs0, rhs0, null, rs0, .{ .block_k = 512, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks });
    defer exp0_f32.free(a);
    const exp0 = try zml.Slice.alloc(a, exp0_f32.shape.withDtype(.bf16));
    defer exp0.free(a);
    for (0..@intCast(exp0_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp0).*, i, exp0_f32.items(f32)[i]);
    const exp1 = try hostBlockwiseReferenceF64(a, lhs1, rhs1, null, rs1, .{ .block_k = 256, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks });
    defer exp1.free(a);

    var l0_b = try zml.Buffer.fromSlice(io, platform, lhs0);
    defer l0_b.deinit();
    var r0_b = try zml.Buffer.fromSlice(io, platform, rhs0);
    defer r0_b.deinit();
    var s0_b = try zml.Buffer.fromSlice(io, platform, rs0);
    defer s0_b.deinit();
    var l1_b = try zml.Buffer.fromSlice(io, platform, lhs1);
    defer l1_b.deinit();
    var r1_b = try zml.Buffer.fromSlice(io, platform, rhs1);
    defer r1_b.deinit();
    var s1_b = try zml.Buffer.fromSlice(io, platform, rs1);
    defer s1_b.deinit();

    const Fns = struct {
        fn forward(x0: Tensor, w0: Tensor, s0: Tensor, x1: Tensor, w1: Tensor, s1: Tensor) [2]Tensor {
            return .{
                scaled_dot.blockwiseScaledDot(x0, w0, null, s0, .{ .block_k = 512, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks }),
                scaled_dot.blockwiseScaledDot(x1, w1, null, s1, .{
                    .block_k = 256,
                    .out_dtype = .f32,
                    .rhs_scale_layout = .nk_blocks,
                    .impl = .tpu_matmul,
                    .tile_override = .{ .bm = 32, .bn = 256, .in_block_size = 256, .n_lane_mult = 1 },
                }),
            };
        }
    };

    const exe = try zml.module.compile(
        a,
        io,
        Fns.forward,
        .{
            Tensor.fromShape(lhs0.shape), Tensor.fromShape(rhs0.shape), Tensor.fromShape(rs0.shape),
            Tensor.fromShape(lhs1.shape), Tensor.fromShape(rhs1.shape), Tensor.fromShape(rs1.shape),
        },
        platform,
        .{},
    );
    defer exe.deinit();

    var runner = try exe.runner(a);
    defer runner.deinit(a);
    var out_b: [2]zml.Buffer = undefined;
    runner.run(io, .{ l0_b, r0_b, s0_b, l1_b, r1_b, s1_b }, .{ &out_b[0], &out_b[1] }, .{ .wait = true });
    defer for (&out_b) |*ob| ob.deinit();

    try zml.testing.expectClose(io, exp0, out_b[0], .{ .absolute_tolerance = 0.4, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
    try zml.testing.expectClose(io, exp1, out_b[1], .{ .absolute_tolerance = 0.4, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
}

test "TPU blockwise numerical safety: zero rows, subnormal/large scales, inf/nan guard" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const m: i64 = 32;
    const n: i64 = 256;
    const k: i64 = 256;
    const bk: i64 = 256;

    const lhs = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f32), 701, 1.0);
    defer lhs.free(a);
    const lhs_items = lhs.items(f32);
    // Row 0: all zeros
    @memset(lhs_items[0..@intCast(k)], 0.0);
    // Row 1: subnormal scale (< 1e-32)
    @memset(lhs_items[@intCast(k)..@intCast(2 * k)], 1e-34);
    // Row 2: large dynamic range
    lhs_items[@intCast(2 * k)] = 1e4;
    lhs_items[@intCast(2 * k + 1)] = -1e4;
    // Row 3: +inf
    lhs_items[@intCast(3 * k)] = std.math.inf(f32);
    // Row 4: NaN
    lhs_items[@intCast(4 * k)] = std.math.nan(f32);

    const rhs = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 702, 1.0);
    defer rhs.free(a);
    const rs = try makePositiveScaleSlice(a, Shape.init(.{ n, 1 }, .f32), 703, 0.5, 1.5);
    defer rs.free(a);

    try runAndCompare(a, io, platform, lhs, rhs, null, rs, .{
        .block_k = bk,
        .out_dtype = .f32,
        .rhs_scale_layout = .nk_blocks,
    }, .{
        .absolute_tolerance = 0.25,
        .relative_tolerance = 0.03,
        .minimum_close_fraction = 0.999,
    });
}

test "TPU blockwise batched 3D (shared rhs and batched rhs)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const batch: i64 = 2;
    const m: i64 = 32;
    const n: i64 = 256;
    const k: i64 = 512;
    const bk: i64 = 256;
    const k_blocks = @divExact(k, bk);

    const lhs = try makeQuantizedSlice(a, Shape.init(.{ batch, m, k }, .bf16), 801, 2.0);
    defer lhs.free(a);

    const rhs0 = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 802, 2.0);
    defer rhs0.free(a);
    const rs0 = try makePositiveScaleSlice(a, Shape.init(.{ n, k_blocks }, .f32), 803, 0.25, 1.0);
    defer rs0.free(a);

    const rhs1 = try makeQuantizedSlice(a, Shape.init(.{ batch, n, k }, .f8e4m3fn), 804, 2.0);
    defer rhs1.free(a);
    const rs1 = try makePositiveScaleSlice(a, Shape.init(.{ batch, n, k_blocks }, .f32), 805, 0.25, 1.0);
    defer rs1.free(a);

    const exp0_f32 = try hostBlockwiseReferenceF64(a, lhs, rhs0, null, rs0, .{ .block_k = bk, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks });
    defer exp0_f32.free(a);
    const exp0 = try zml.Slice.alloc(a, exp0_f32.shape.withDtype(.bf16));
    defer exp0.free(a);
    for (0..@intCast(exp0_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp0).*, i, exp0_f32.items(f32)[i]);
    const exp1 = try hostBlockwiseReferenceF64(a, lhs, rhs1, null, rs1, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks });
    defer exp1.free(a);

    var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs);
    defer lhs_b.deinit();
    var r0_b = try zml.Buffer.fromSlice(io, platform, rhs0);
    defer r0_b.deinit();
    var s0_b = try zml.Buffer.fromSlice(io, platform, rs0);
    defer s0_b.deinit();
    var r1_b = try zml.Buffer.fromSlice(io, platform, rhs1);
    defer r1_b.deinit();
    var s1_b = try zml.Buffer.fromSlice(io, platform, rs1);
    defer s1_b.deinit();

    const Fns = struct {
        fn forward(x: Tensor, w0: Tensor, s0: Tensor, w1: Tensor, s1: Tensor) [2]Tensor {
            return .{
                scaled_dot.blockwiseScaledDot(x, w0, null, s0, .{ .block_k = bk, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks }),
                scaled_dot.blockwiseScaledDot(x, w1, null, s1, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks }),
            };
        }
    };

    const exe = try zml.module.compile(
        a,
        io,
        Fns.forward,
        .{
            Tensor.fromShape(lhs.shape),
            Tensor.fromShape(rhs0.shape),
            Tensor.fromShape(rs0.shape),
            Tensor.fromShape(rhs1.shape),
            Tensor.fromShape(rs1.shape),
        },
        platform,
        .{},
    );
    defer exe.deinit();

    var runner = try exe.runner(a);
    defer runner.deinit(a);
    var out_b: [2]zml.Buffer = undefined;
    runner.run(io, .{ lhs_b, r0_b, s0_b, r1_b, s1_b }, .{ &out_b[0], &out_b[1] }, .{ .wait = true });
    defer for (&out_b) |*ob| ob.deinit();

    try zml.testing.expectClose(io, exp0, out_b[0], .{ .absolute_tolerance = 0.4, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
    try zml.testing.expectClose(io, exp1, out_b[1], .{ .absolute_tolerance = 0.4, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
}

test "TPU blockwise 2-device Shardy manualComputation (TP over N)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu or platform.devices.len < 2) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;
    const mesh = zml.testing.tpMesh();

    const m: i64 = 32;
    const n: i64 = 512;
    const k: i64 = 512;
    const bk: i64 = 256;
    const k_blocks = @divExact(k, bk);

    const lhs_s = try makeQuantizedSlice(a, Shape.init(.{ .m = m, .k = k }, .bf16), 901, 2.0);
    defer lhs_s.free(a);
    const rhs_s = try makeQuantizedSlice(a, Shape.init(.{ .n = n, .k = k }, .f8e4m3fn), 902, 2.0);
    defer rhs_s.free(a);
    const rs_s = try makePositiveScaleSlice(a, Shape.init(.{ .n = n, .kb = k_blocks }, .f32), 903, 0.25, 1.0);
    defer rs_s.free(a);

    const expected_f32 = try hostBlockwiseReferenceF64(a, lhs_s, rhs_s, null, rs_s, .{ .block_k = bk, .out_dtype = .f32 });
    defer expected_f32.free(a);

    const Fns = struct {
        fn localTp(in: struct { x: Tensor, w: Tensor, ws: Tensor }, _: Shape) Tensor {
            return scaled_dot.blockwiseScaledDot(in.x, in.w, null, in.ws, .{
                .block_k = 256,
                .out_dtype = .f32,
                .rhs_scale_layout = .nk_blocks,
            });
        }
        fn forward(x: Tensor, w: Tensor, ws: Tensor, m_: *const zml.Mesh) Tensor {
            return zml.ops.manualComputation(localTp, .{ .x = x, .w = w, .ws = ws }, Shape.init(.{ .m = x.dim(0), .n = w.dim(0) }, .f32), m_, .{
                .in_specs = .{
                    .x = .replicated,
                    .w = .parse(.{ .n = .model }),
                    .ws = .parse(.{ .n = .model }),
                },
                .out_specs = .parse(.{ .n = .model }),
            });
        }
    };

    const x_t = Tensor.fromShape(lhs_s.shape).withPartitioning(mesh, .{});
    const w_t = Tensor.fromShape(rhs_s.shape).withPartitioning(mesh, .{ .n = .model });
    const ws_t = Tensor.fromShape(rs_s.shape).withPartitioning(mesh, .{ .n = .model });

    const exe = try platform.compileFn(a, io, Fns.forward, .{ x_t, w_t, ws_t, mesh }, .{ .meshes = &.{mesh} });
    defer exe.deinit();

    var x_buf = try zml.Buffer.from(io, platform, x_t.shape(), lhs_s.constData(), .{});
    defer x_buf.deinit();
    var w_buf = try zml.Buffer.from(io, platform, w_t.shape(), rhs_s.constData(), .{});
    defer w_buf.deinit();
    var ws_buf = try zml.Buffer.from(io, platform, ws_t.shape(), rs_s.constData(), .{});
    defer ws_buf.deinit();

    var runner = try exe.runner(a);
    defer runner.deinit(a);
    var out_buf: zml.Buffer = undefined;
    runner.run(io, .{ x_buf, w_buf, ws_buf }, .{&out_buf}, .{ .wait = true });
    defer out_buf.deinit();

    try zml.testing.expectClose(io, expected_f32, out_buf, .{
        .absolute_tolerance = 0.4,
        .relative_tolerance = 0.04,
        .minimum_close_fraction = 0.999,
    });
}

test "TPU blockwise 3D batched rhs [B, N, K] with 2D [N, K/bk] and .k1n_blocks rhs_scale" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const batch: i64 = 2;
    const m: i64 = 32;
    const n: i64 = 256;
    const k: i64 = 512;
    const bk: i64 = 256;
    const k_blocks = @divExact(k, bk);

    const lhs = try makeQuantizedSlice(a, Shape.init(.{ batch, m, k }, .bf16), 950, 2.0);
    defer lhs.free(a);
    const rhs = try makeQuantizedSlice(a, Shape.init(.{ batch, n, k }, .f8e4m3fn), 951, 2.0);
    defer rhs.free(a);
    const rs_2d = try makePositiveScaleSlice(a, Shape.init(.{ n, k_blocks }, .f32), 952, 0.25, 1.0);
    defer rs_2d.free(a);
    const rs_1b = try makePositiveScaleSlice(a, Shape.init(.{ 1, n, k_blocks }, .f32), 953, 0.25, 1.0);
    defer rs_1b.free(a);
    const rs_k1n = try makePositiveScaleSlice(a, Shape.init(.{ k_blocks, 1, n }, .f32), 954, 0.25, 1.0);
    defer rs_k1n.free(a);

    const exp0_f32 = try hostBlockwiseReferenceF64(a, lhs, rhs, null, rs_2d, .{ .block_k = bk, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks });
    defer exp0_f32.free(a);
    const exp0 = try zml.Slice.alloc(a, exp0_f32.shape.withDtype(.bf16));
    defer exp0.free(a);
    for (0..@intCast(exp0_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp0).*, i, exp0_f32.items(f32)[i]);
    const exp1 = try hostBlockwiseReferenceF64(a, lhs, rhs, null, rs_1b, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks });
    defer exp1.free(a);
    const exp2 = try hostBlockwiseReferenceF64(a, lhs, rhs, null, rs_k1n, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .k1n_blocks });
    defer exp2.free(a);

    var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs);
    defer lhs_b.deinit();
    var rhs_b = try zml.Buffer.fromSlice(io, platform, rhs);
    defer rhs_b.deinit();
    var rs2d_b = try zml.Buffer.fromSlice(io, platform, rs_2d);
    defer rs2d_b.deinit();
    var rs1b_b = try zml.Buffer.fromSlice(io, platform, rs_1b);
    defer rs1b_b.deinit();
    var rsk1n_b = try zml.Buffer.fromSlice(io, platform, rs_k1n);
    defer rsk1n_b.deinit();

    const Fns = struct {
        fn forward(x: Tensor, w: Tensor, s0: Tensor, s1: Tensor, s2: Tensor) [3]Tensor {
            return .{
                scaled_dot.blockwiseScaledDot(x, w, null, s0, .{ .block_k = bk, .out_dtype = .bf16, .rhs_scale_layout = .nk_blocks }),
                scaled_dot.blockwiseScaledDot(x, w, null, s1, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .nk_blocks }),
                scaled_dot.blockwiseScaledDot(x, w, null, s2, .{ .block_k = bk, .out_dtype = .f32, .rhs_scale_layout = .k1n_blocks }),
            };
        }
    };

    const exe = try zml.module.compile(
        a,
        io,
        Fns.forward,
        .{
            Tensor.fromShape(lhs.shape),
            Tensor.fromShape(rhs.shape),
            Tensor.fromShape(rs_2d.shape),
            Tensor.fromShape(rs_1b.shape),
            Tensor.fromShape(rs_k1n.shape),
        },
        platform,
        .{},
    );
    defer exe.deinit();

    var runner = try exe.runner(a);
    defer runner.deinit(a);
    var out_b: [3]zml.Buffer = undefined;
    runner.run(io, .{ lhs_b, rhs_b, rs2d_b, rs1b_b, rsk1n_b }, .{ &out_b[0], &out_b[1], &out_b[2] }, .{ .wait = true });
    defer for (&out_b) |*ob| ob.deinit();

    try zml.testing.expectClose(io, exp0, out_b[0], .{ .absolute_tolerance = 0.4, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
    try zml.testing.expectClose(io, exp1, out_b[1], .{ .absolute_tolerance = 0.4, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
    try zml.testing.expectClose(io, exp2, out_b[2], .{ .absolute_tolerance = 0.4, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
}

test "TPU blockwise pre-quantized lhs with M < 32 (M=1, 3, 6 across .per_block, .per_row, .per_tensor)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    const n: i64 = 256;
    const k: i64 = 512;
    const bk: i64 = 256;
    const k_blocks = @divExact(k, bk);

    const rhs = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 960, 4.0);
    defer rhs.free(a);
    const rhs_scale = try makePositiveScaleSlice(a, Shape.init(.{ n, k_blocks }, .f32), 961, 0.1, 0.9);
    defer rhs_scale.free(a);
    var rhs_b = try zml.Buffer.fromSlice(io, platform, rhs);
    defer rhs_b.deinit();
    var rs_b = try zml.Buffer.fromSlice(io, platform, rhs_scale);
    defer rs_b.deinit();

    inline for (.{ @as(i64, 1), @as(i64, 3), @as(i64, 6) }) |m| {
        const lhs = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f8e4m3fn), 970 + @as(u64, @intCast(m)), 4.0);
        defer lhs.free(a);
        const ls_block = try makePositiveScaleSlice(a, Shape.init(.{ m, k_blocks }, .f32), 980 + @as(u64, @intCast(m)), 0.2, 1.2);
        defer ls_block.free(a);
        const ls_row = try makePositiveScaleSlice(a, Shape.init(.{ m, 1 }, .f32), 990 + @as(u64, @intCast(m)), 0.2, 1.2);
        defer ls_row.free(a);
        const ls_tensor = try makePositiveScaleSlice(a, Shape.init(.{ 1, 1 }, .f32), 1000 + @as(u64, @intCast(m)), 0.2, 1.2);
        defer ls_tensor.free(a);

        inline for (.{ DataType.bf16, DataType.f32 }) |out_dt| {
            const exp_block_f32 = try hostBlockwiseReferenceF64(a, lhs, rhs, ls_block, rhs_scale, .{ .block_k = bk, .out_dtype = out_dt });
            defer exp_block_f32.free(a);
            const exp_row_f32 = try hostBlockwiseReferenceF64(a, lhs, rhs, ls_row, rhs_scale, .{ .block_k = bk, .out_dtype = out_dt });
            defer exp_row_f32.free(a);
            const exp_tensor_f32 = try hostBlockwiseReferenceF64(a, lhs, rhs, ls_tensor, rhs_scale, .{ .block_k = bk, .out_dtype = out_dt });
            defer exp_tensor_f32.free(a);

            const exp_block = if (out_dt == .bf16) blk: {
                const sl = try zml.Slice.alloc(a, exp_block_f32.shape.withDtype(.bf16));
                for (0..@intCast(exp_block_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&sl).*, i, exp_block_f32.items(f32)[i]);
                break :blk sl;
            } else exp_block_f32;
            defer if (out_dt == .bf16) exp_block.free(a);

            const exp_row = if (out_dt == .bf16) blk: {
                const sl = try zml.Slice.alloc(a, exp_row_f32.shape.withDtype(.bf16));
                for (0..@intCast(exp_row_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&sl).*, i, exp_row_f32.items(f32)[i]);
                break :blk sl;
            } else exp_row_f32;
            defer if (out_dt == .bf16) exp_row.free(a);

            const exp_tensor = if (out_dt == .bf16) blk: {
                const sl = try zml.Slice.alloc(a, exp_tensor_f32.shape.withDtype(.bf16));
                for (0..@intCast(exp_tensor_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&sl).*, i, exp_tensor_f32.items(f32)[i]);
                break :blk sl;
            } else exp_tensor_f32;
            defer if (out_dt == .bf16) exp_tensor.free(a);

            var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs);
            defer lhs_b.deinit();
            var lsb_b = try zml.Buffer.fromSlice(io, platform, ls_block);
            defer lsb_b.deinit();
            var lsr_b = try zml.Buffer.fromSlice(io, platform, ls_row);
            defer lsr_b.deinit();
            var lst_b = try zml.Buffer.fromSlice(io, platform, ls_tensor);
            defer lst_b.deinit();

            const Fns = struct {
                fn forward(x: Tensor, w: Tensor, rs: Tensor, lb: Tensor, lr: Tensor, lt: Tensor) [3]Tensor {
                    return .{
                        scaled_dot.blockwiseScaledDot(x, w, lb, rs, .{ .block_k = bk, .out_dtype = out_dt, .impl = .decode_full_k }),
                        scaled_dot.blockwiseScaledDot(x, w, lr, rs, .{ .block_k = bk, .out_dtype = out_dt, .impl = .decode_full_k }),
                        scaled_dot.blockwiseScaledDot(x, w, lt, rs, .{ .block_k = bk, .out_dtype = out_dt, .impl = .decode_full_k }),
                    };
                }
            };

            const exe = try zml.module.compile(
                a,
                io,
                Fns.forward,
                .{
                    Tensor.fromShape(lhs.shape),
                    Tensor.fromShape(rhs.shape),
                    Tensor.fromShape(rhs_scale.shape),
                    Tensor.fromShape(ls_block.shape),
                    Tensor.fromShape(ls_row.shape),
                    Tensor.fromShape(ls_tensor.shape),
                },
                platform,
                .{},
            );
            defer exe.deinit();

            var runner = try exe.runner(a);
            defer runner.deinit(a);
            var out_b: [3]zml.Buffer = undefined;
            runner.run(io, .{ lhs_b, rhs_b, rs_b, lsb_b, lsr_b, lst_b }, .{ &out_b[0], &out_b[1], &out_b[2] }, .{ .wait = true });
            defer for (&out_b) |*ob| ob.deinit();

            try zml.testing.expectClose(io, exp_block, out_b[0], .{ .absolute_tolerance = 1.0, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
            try zml.testing.expectClose(io, exp_row, out_b[1], .{ .absolute_tolerance = 1.0, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
            try zml.testing.expectClose(io, exp_tensor, out_b[2], .{ .absolute_tolerance = 1.0, .relative_tolerance = 0.04, .minimum_close_fraction = 0.999 });
        }
    }
}

fn emitBlockwiseMlir(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    lhs_shape: Shape,
    rhs_shape: Shape,
    lhs_scale_shape: ?Shape,
    rhs_scale_shape: Shape,
    opts: scaled_dot.BlockwiseScaledDotOpts,
) ![]u8 {
    var compiler: zml.Compiler = .init(allocator, io, platform, .{});
    defer compiler.deinit();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = compiler.pushBlock(block);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, lhs_shape), compiler.unknown_location);
    const lhs_t = Tensor.fromShape(lhs_shape);
    scope.registerTensorAsBlockArgument(lhs_t.id, 0);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, rhs_shape), compiler.unknown_location);
    const rhs_t = Tensor.fromShape(rhs_shape);
    scope.registerTensorAsBlockArgument(rhs_t.id, 1);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, rhs_scale_shape), compiler.unknown_location);
    const rs_t = Tensor.fromShape(rhs_scale_shape);
    scope.registerTensorAsBlockArgument(rs_t.id, 2);

    const ls_t: ?Tensor = if (lhs_scale_shape) |lss| blk: {
        _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, lss), compiler.unknown_location);
        const lt = Tensor.fromShape(lss);
        scope.registerTensorAsBlockArgument(lt.id, 3);
        break :blk lt;
    } else null;

    compiler.activate();
    const out_t = scaled_dot.blockwiseScaledDot(lhs_t, rhs_t, ls_t, rs_t, opts);
    _ = func.returns(compiler.mlir_ctx, &.{out_t.value()}, compiler.unknown_location).appendTo(block);
    compiler.deactivate();

    scope.pop();

    _ = func.func(compiler.mlir_ctx, .{
        .name = "main",
        .block = block,
        .location = compiler.unknown_location,
        .verify = false,
    }).appendTo(compiler.module.body());

    try compiler.mlir_pass_manager.runOnOp(compiler.module.operation());

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try aw.writer.print("{f}", .{compiler.module.operation().fmt(.{ .debug_info = false })});
    return aw.toOwnedSlice();
}

test "blockwiseScaledDot MLIR N-block expansion and u8/f8e8m0 E8M0 decode" {
    const platform = zml.testing.env();
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. N=384, K=1024, bk=512, rhs_scale=[2, 2] -> bn_s=256 (NOT 192)
    {
        const mlir_str = try emitBlockwiseMlir(
            a,
            io,
            platform,
            Shape.init(.{ 16, 1024 }, .bf16),
            Shape.init(.{ 384, 1024 }, .f8e4m3fn),
            null,
            Shape.init(.{ 2, 2 }, .f32),
            .{ .block_k = 512 },
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x256x2xf32>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x192x2xf32>") == null);
    }

    // 2. N=300, K=1024, bk=512, rhs_scale=[2, 2] -> bn_s=256 (NOT 150)
    {
        const mlir_str = try emitBlockwiseMlir(
            a,
            io,
            platform,
            Shape.init(.{ 16, 1024 }, .bf16),
            Shape.init(.{ 300, 1024 }, .f8e4m3fn),
            null,
            Shape.init(.{ 2, 2 }, .f32),
            .{ .block_k = 512 },
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x256x2xf32>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x150x2xf32>") == null);
    }

    // 3. N=640, K=512, bk=256, rhs_scale=[2, 2] -> bn_s=512 (NOT 320)
    {
        const mlir_str = try emitBlockwiseMlir(
            a,
            io,
            platform,
            Shape.init(.{ 16, 512 }, .bf16),
            Shape.init(.{ 640, 512 }, .f8e4m3fn),
            null,
            Shape.init(.{ 2, 2 }, .f32),
            .{ .block_k = 256 },
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x512x2xf32>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<2x320x2xf32>") == null);
    }

    // 4. .u8 and .f8e8m0 E8M0 scale decode (bit-assembly with 0->2^-127 and 255->NaN, no ui8->f32 convert)
    inline for (.{ DataType.u8, DataType.f8e8m0 }) |scale_dt| {
        const mlir_str = try emitBlockwiseMlir(
            a,
            io,
            platform,
            Shape.init(.{ 16, 512 }, .bf16),
            Shape.init(.{ 128, 512 }, .f8e4m3fn),
            null,
            Shape.init(.{ 128, 2 }, scale_dt),
            .{ .block_k = 256 },
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.shift_left") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.bitcast_convert") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "4194304") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "2143289344") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "xui8>) -> tensor<128x2xf32>") == null);
    }
}

test "TPU blockwise 2D N-block scales (N=384,300,640) and u8/f8e8m0 E8M0 scales" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. N=384, K=1024, bk=512, [2, 2]; N=300, K=1024, bk=512, [2, 2]; N=640, K=512, bk=256, [2, 2]
    const NCase = struct { m: i64, n: i64, k: i64, bk: i64 };
    const n_cases = [_]NCase{
        .{ .m = 16, .n = 384, .k = 1024, .bk = 512 },
        .{ .m = 16, .n = 300, .k = 1024, .bk = 512 },
        .{ .m = 16, .n = 640, .k = 512, .bk = 256 },
    };
    for (n_cases, 0..) |nc, idx| {
        const lhs = try makeQuantizedSlice(a, Shape.init(.{ nc.m, nc.k }, .bf16), 1100 + idx, 1.5);
        defer lhs.free(a);
        const rhs = try makeQuantizedSlice(a, Shape.init(.{ nc.n, nc.k }, .f8e4m3fn), 1200 + idx, 1.5);
        defer rhs.free(a);
        const rs = try zml.Slice.alloc(a, Shape.init(.{ 2, 2 }, .f32));
        defer rs.free(a);
        // Deliberately use distinct scales between block 0 and block 1 so mis-expansion fails loudly.
        rs.items(f32)[0] = 0.25;
        rs.items(f32)[1] = 0.5;
        rs.items(f32)[2] = 2.5;
        rs.items(f32)[3] = 3.0;
        try runAndCompare(a, io, platform, lhs, rhs, null, rs, .{ .block_k = nc.bk, .out_dtype = .f32 }, .{
            .absolute_tolerance = 0.5,
            .relative_tolerance = 0.04,
            .minimum_close_fraction = 0.999,
        });
    }

    // 2. .u8 and .f8e8m0 E8M0 scales: 0 (2^-127), 127 (1.0), 128 (2.0), 254 (2^127)
    inline for (.{ DataType.u8, DataType.f8e8m0 }) |scale_dt| {
        const m: i64 = 16;
        const n: i64 = 128;
        const k: i64 = 512;
        const bk: i64 = 256;
        const lhs = try zml.Slice.alloc(a, Shape.init(.{ m, k }, .bf16));
        defer lhs.free(a);
        for (0..@intCast(m)) |mi| {
            for (0..@intCast(k)) |ki| {
                // Keep products finite even when scale is 2^127 (exp=254) on small subset or normal rows.
                const v: f32 = if (mi < 4) 0x1p-120 else 0.5 * @as(f32, @floatFromInt(@as(i32, @intCast((ki % 5))) - 2));
                lhs.items(zml.floats.BFloat16)[mi * @as(usize, @intCast(k)) + ki] = .fromF32(v);
            }
        }
        const rhs = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 1300, 1.0);
        defer rhs.free(a);
        const rs = try zml.Slice.alloc(a, Shape.init(.{ n, 2 }, scale_dt));
        defer rs.free(a);
        const exps = [_]u8{ 127, 128, 0, 126 };
        for (0..@intCast(n)) |ni| {
            for (0..2) |kb| {
                const exp_val: u8 = exps[(ni + kb) % exps.len];
                if (scale_dt == .u8) {
                    rs.items(u8)[ni * 2 + kb] = exp_val;
                } else {
                    rs.items(zml.floats.Float8E8M0)[ni * 2 + kb] = .{ .exponent = exp_val };
                }
            }
        }
        try runAndCompare(a, io, platform, lhs, rhs, null, rs, .{ .block_k = bk, .out_dtype = .f32 }, .{
            .absolute_tolerance = 0.5,
            .relative_tolerance = 0.04,
            .minimum_close_fraction = 0.999,
        });

        // Verify exp=254 (2^127) stays finite with small lhs and exp=255 decodes to NaN.
        const rs_extreme = try zml.Slice.alloc(a, Shape.init(.{ n, 2 }, scale_dt));
        defer rs_extreme.free(a);
        const lhs_small = try zml.Slice.alloc(a, Shape.init(.{ m, k }, .bf16));
        defer lhs_small.free(a);
        for (lhs_small.items(zml.floats.BFloat16)) |*v| v.* = .fromF32(0x1p-120);
        const rhs_ones = try zml.Slice.alloc(a, Shape.init(.{ n, k }, .f8e4m3fn));
        defer rhs_ones.free(a);
        for (rhs_ones.items(zml.floats.Float8E4M3FN)) |*v| v.* = .fromF32(1.0);
        for (0..@intCast(n)) |ni| {
            for (0..2) |kb| {
                const exp_val: u8 = if (ni == 0) 255 else 254;
                if (scale_dt == .u8) {
                    rs_extreme.items(u8)[ni * 2 + kb] = exp_val;
                } else {
                    rs_extreme.items(zml.floats.Float8E8M0)[ni * 2 + kb] = .{ .exponent = exp_val };
                }
            }
        }
        var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs_small);
        defer lhs_b.deinit();
        var rhs_b = try zml.Buffer.fromSlice(io, platform, rhs_ones);
        defer rhs_b.deinit();
        var rs_b = try zml.Buffer.fromSlice(io, platform, rs_extreme);
        defer rs_b.deinit();

        const Fns = struct {
            fn forward(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return scaled_dot.blockwiseScaledDot(x, w, null, s, .{ .block_k = bk, .out_dtype = .f32 });
            }
        };
        const exe = try zml.module.compile(a, io, Fns.forward, .{
            Tensor.fromShape(lhs_small.shape),
            Tensor.fromShape(rhs_ones.shape),
            Tensor.fromShape(rs_extreme.shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: zml.Buffer = undefined;
        runner.run(io, .{ lhs_b, rhs_b, rs_b }, .{&out_b}, .{ .wait = true });
        defer out_b.deinit();
        const out_sl = try out_b.toSliceAlloc(a, io);
        defer out_sl.free(a);
        try std.testing.expect(std.math.isNan(out_sl.items(f32)[0]));
        try std.testing.expect(std.math.isFinite(out_sl.items(f32)[1]));
    }
}

fn emitW8A16Mlir(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    lhs_shape: Shape,
    rhs_shape: Shape,
    lhs_scale_shape: ?Shape,
    rhs_scale_shape: Shape,
    opts: scaled_dot.W8A16ScaledDotOpts,
) ![]u8 {
    var compiler: zml.Compiler = .init(allocator, io, platform, .{});
    defer compiler.deinit();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = compiler.pushBlock(block);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, lhs_shape), compiler.unknown_location);
    const lhs_t = Tensor.fromShape(lhs_shape);
    scope.registerTensorAsBlockArgument(lhs_t.id, 0);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, rhs_shape), compiler.unknown_location);
    const rhs_t = Tensor.fromShape(rhs_shape);
    scope.registerTensorAsBlockArgument(rhs_t.id, 1);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, rhs_scale_shape), compiler.unknown_location);
    const rs_t = Tensor.fromShape(rhs_scale_shape);
    scope.registerTensorAsBlockArgument(rs_t.id, 2);

    const ls_t: ?Tensor = if (lhs_scale_shape) |lss| blk: {
        _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, lss), compiler.unknown_location);
        const lt = Tensor.fromShape(lss);
        scope.registerTensorAsBlockArgument(lt.id, 3);
        break :blk lt;
    } else null;

    compiler.activate();
    const out_t = scaled_dot.w8a16ScaledDot(lhs_t, rhs_t, ls_t, rs_t, opts);
    _ = func.returns(compiler.mlir_ctx, &.{out_t.value()}, compiler.unknown_location).appendTo(block);
    compiler.deactivate();

    scope.pop();

    _ = func.func(compiler.mlir_ctx, .{
        .name = "main",
        .block = block,
        .location = compiler.unknown_location,
        .verify = false,
    }).appendTo(compiler.module.body());

    try compiler.mlir_pass_manager.runOnOp(compiler.module.operation());

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try aw.writer.print("{f}", .{compiler.module.operation().fmt(.{ .debug_info = false })});
    return aw.toOwnedSlice();
}

test "decodeScaleToF32 handles E8M0 0 -> 2^-127 and 255 -> NaN on CPU" {
    const platform = zml.testing.env();
    const a = std.testing.allocator;
    const io = std.testing.io;

    const exps = [_]u8{ 0, 1, 126, 127, 128, 254, 255, 129 };
    inline for (.{ DataType.u8, DataType.f8e8m0 }) |dt| {
        const in_sl = try zml.Slice.alloc(a, Shape.init(.{exps.len}, dt));
        defer in_sl.free(a);
        @memcpy(in_sl.data(), &exps);

        var in_buf = try zml.Buffer.fromSlice(io, platform, in_sl);
        defer in_buf.deinit();

        const Local = struct {
            fn call(s: Tensor) Tensor {
                return scaled_dot.decodeScaleToF32(s);
            }
        };
        const exe = try zml.module.compile(a, io, Local.call, .{Tensor.fromShape(in_sl.shape)}, platform, .{});
        defer exe.deinit();
        var out_buf = try exe.eval(a, io, .{in_buf});
        defer out_buf.deinit();
        const out_sl = try out_buf.toSliceAlloc(a, io);
        defer out_sl.free(a);

        const items = out_sl.items(f32);
        try std.testing.expectEqual(@as(f32, std.math.ldexp(@as(f32, 1.0), -127)), items[0]);
        try std.testing.expectEqual(@as(f32, std.math.ldexp(@as(f32, 1.0), -126)), items[1]);
        try std.testing.expectEqual(@as(f32, 0.5), items[2]);
        try std.testing.expectEqual(@as(f32, 1.0), items[3]);
        try std.testing.expectEqual(@as(f32, 2.0), items[4]);
        try std.testing.expectEqual(@as(f32, std.math.ldexp(@as(f32, 1.0), 127)), items[5]);
        try std.testing.expect(std.math.isNan(items[6]));
        try std.testing.expectEqual(@as(f32, 4.0), items[7]);
    }
}

test "W8A16ScaledDotOpts defaults and MLIR lowering verify zero HBM expansion" {
    const default_opts: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 32, .block_k = 32 };
    try std.testing.expectEqual(DataType.bf16, default_opts.out_dtype);
    try std.testing.expectEqual(@as(?i64, null), default_opts.lhs_block_k);
    try std.testing.expect(!default_opts.rhs_scale_swizzled);

    const platform = zml.testing.env();
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Decode M=6, fp8_block32 (.f8e8m0 and .u8) -> tpu_custom_call, compact scale tensor, zero HBM dequant
    inline for (.{ DataType.f8e8m0, DataType.u8 }) |scale_dt| {
        const mlir_str = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 6, 512 }, .bf16),
            Shape.init(.{ 512, 512 }, .f8e4m3fn),
            null,
            Shape.init(.{ 16, 16 }, scale_dt),
            .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16 },
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<32x128xui8>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<512x512xbf16>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<512x512xf32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.dot_general") == null);
    }

    // 2. Prefill M=512, N=1024, mxfp8 (.f8e8m0), f32 out -> tpu_custom_call, compact [1024, 128] scale
    {
        const mlir_str = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 512, 512 }, .bf16),
            Shape.init(.{ 1024, 512 }, .f8e4m3fn),
            null,
            Shape.init(.{ 1024, 16 }, .f8e8m0),
            .{ .block_n = 1, .block_k = 32, .out_dtype = .f32 },
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<1024x128xui8>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<1024x512xbf16>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<1024x512xf32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.dot_general") == null);
    }

    // 3. Non-aligned M=3, N=192, K=96 (< 256) fp8_block128 (.f32 scales) + 3D batched + pre-quantized FP8 lhs (bk=32)
    {
        const mlir_k96 = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 3, 96 }, .bf16),
            Shape.init(.{ 192, 96 }, .f8e4m3fn),
            null,
            Shape.init(.{ 2, 1 }, .f32),
            .{ .block_n = 128, .block_k = 128, .out_dtype = .bf16 },
        );
        defer a.free(mlir_k96);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k96, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k96, "tensor<3x192xbf16>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k96, "tensor<8x128xf32>") != null);

        const mlir_3d = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 2, 16, 256 }, .f8e4m3fn),
            Shape.init(.{ 2, 256, 256 }, .f8e4m3fn),
            Shape.init(.{ 2, 16, 8 }, .f8e8m0),
            Shape.init(.{ 2, 8, 8 }, .f8e8m0),
            .{ .block_n = 32, .block_k = 32, .out_dtype = .f32, .lhs_block_k = 32 },
        );
        defer a.free(mlir_3d);
        try std.testing.expect(std.mem.indexOf(u8, mlir_3d, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_3d, "tensor<2x16x256xf32>") != null);
    }

    // 4. Regression (Bug 1): fp8_block32 prefill with K = 12288 (`n_in > 1`) keeps full-K `rhs_scale` (`tensor<32x384xui8>`)
    {
        const mlir_k12k = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 512, 12288 }, .bf16),
            Shape.init(.{ 768, 12288 }, .f8e4m3fn),
            null,
            Shape.init(.{ 24, 384 }, .f8e8m0),
            .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16 },
        );
        defer a.free(mlir_k12k);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tensor<32x384xui8>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tensor<768x12288xbf16>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tensor<768x12288xf32>") == null);
    }

    // 5. Regression (Bug 2): prefill & decode with lhs_block_k = 512, K = 768 (`K % lhs_block_k != 0`)
    {
        const mlir_prefill_512 = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 512, 768 }, .f8e4m3fn),
            Shape.init(.{ 256, 768 }, .f8e4m3fn),
            Shape.init(.{ 512, 2 }, .f32),
            Shape.init(.{ 8, 24 }, .f8e8m0),
            .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16, .lhs_block_k = 512 },
        );
        defer a.free(mlir_prefill_512);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prefill_512, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prefill_512, "tensor<512x256xbf16>") != null);

        const mlir_decode_512 = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 6, 768 }, .f8e4m3fn),
            Shape.init(.{ 256, 768 }, .f8e4m3fn),
            Shape.init(.{ 6, 2 }, .f32),
            Shape.init(.{ 8, 24 }, .f8e8m0),
            .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16, .lhs_block_k = 512 },
        );
        defer a.free(mlir_decode_512);
        try std.testing.expect(std.mem.indexOf(u8, mlir_decode_512, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_decode_512, "tensor<6x256xbf16>") != null);
    }

    // 6. Regression (Bug 3): decode with unscaled/pre-quantized `.f8e4m3fn` (`M = 1`, `M = 6`) pads HBM LHS to 32 rows
    {
        const mlir_unscaled = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 6, 256 }, .f8e4m3fn),
            Shape.init(.{ 256, 256 }, .f8e4m3fn),
            null,
            Shape.init(.{ 8, 8 }, .f8e8m0),
            .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16 },
        );
        defer a.free(mlir_unscaled);
        try std.testing.expect(std.mem.indexOf(u8, mlir_unscaled, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_unscaled, "tensor<32x256xf8E4M3FN>") != null);

        const mlir_prequant_m1 = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 1, 256 }, .f8e4m3fn),
            Shape.init(.{ 256, 256 }, .f8e4m3fn),
            Shape.init(.{ 1, 8 }, .f8e8m0),
            Shape.init(.{ 8, 8 }, .f8e8m0),
            .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16, .lhs_block_k = 32 },
        );
        defer a.free(mlir_prequant_m1);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prequant_m1, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prequant_m1, "tensor<32x256xf8E4M3FN>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prequant_m1, "tensor<32x128xui8>") != null);
    }
}

fn hostW8A16ReferenceF64(
    allocator: std.mem.Allocator,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: scaled_dot.W8A16ScaledDotOpts,
) !zml.Slice {
    const lhs_dims = lhs.shape.dims();
    const rhs_dims = rhs.shape.dims();
    const m = lhs_dims[lhs_dims.len - 2];
    const k = lhs_dims[lhs_dims.len - 1];
    const n = rhs_dims[rhs_dims.len - 2];

    var b_lhs: i64 = 1;
    for (lhs_dims[0 .. lhs_dims.len - 2]) |d| b_lhs *= d;
    var b_rhs: i64 = 1;
    for (rhs_dims[0 .. rhs_dims.len - 2]) |d| b_rhs *= d;

    var out_dims_buf: [Shape.MAX_RANK]i64 = undefined;
    @memcpy(out_dims_buf[0 .. lhs_dims.len - 2], lhs_dims[0 .. lhs_dims.len - 2]);
    out_dims_buf[lhs_dims.len - 2] = m;
    out_dims_buf[lhs_dims.len - 1] = n;
    const out = try zml.Slice.alloc(allocator, Shape.init(out_dims_buf[0..lhs_dims.len], .f32));
    errdefer out.free(allocator);

    const k_s_rhs = divCeil(k, opts.block_k);
    const ls_bk: i64 = opts.lhs_block_k orelse k;
    const ls_k_count: i64 = if (lhs_scale) |ls| ls.shape.dim(ls.shape.rank() - 1) else 1;

    const lhs_f64 = try allocator.alloc(f64, @intCast(b_lhs * m * k));
    defer allocator.free(lhs_f64);
    for (0..@intCast(b_lhs)) |bu| {
        const b: i64 = @intCast(bu);
        for (0..@intCast(m)) |mu| {
            const mi: i64 = @intCast(mu);
            for (0..@intCast(k)) |ku| {
                const ki: i64 = @intCast(ku);
                const idx: usize = @intCast((b * m + mi) * k + ki);
                var lv = readElemAsF64(lhs, idx);
                if (lhs_scale) |ls| {
                    const ls_dims = ls.shape.dims();
                    const ls_m = ls_dims[ls_dims.len - 2];
                    const b_ls: i64 = if (ls_dims.len > 2) ls_dims[0] else 1;
                    const lb: i64 = if (b_ls > 1) b else 0;
                    const lm: i64 = if (ls_m > 1) mi else 0;
                    const lk: i64 = if (ls_k_count > 1) @divFloor(ki, ls_bk) else 0;
                    lv *= readElemAsF64(ls, @intCast((lb * ls_m + lm) * ls_k_count + lk));
                }
                lhs_f64[idx] = @floatCast(@as(f32, @floatCast(zml.floats.BFloat16.fromF32(@floatCast(lv)).toF32())));
            }
        }
    }

    const rhs_f64 = try allocator.alloc(f64, @intCast(b_rhs * n * k));
    defer allocator.free(rhs_f64);
    for (0..@intCast(b_rhs)) |bu| {
        const b: i64 = @intCast(bu);
        for (0..@intCast(n)) |nu| {
            const ni: i64 = @intCast(nu);
            const ns_idx = @divFloor(ni, opts.block_n);
            for (0..@intCast(k)) |ku| {
                const ki: i64 = @intCast(ku);
                const ks_idx = @divFloor(ki, opts.block_k);
                const idx: usize = @intCast((b * n + ni) * k + ki);
                const rs_val = readElemAsF64(rhs_scale, @intCast((b * divCeil(n, opts.block_n) + ns_idx) * k_s_rhs + ks_idx));
                const deq: f32 = @floatCast(readElemAsF64(rhs, idx) * rs_val);
                rhs_f64[idx] = @floatCast(zml.floats.BFloat16.fromF32(deq).toF32());
            }
        }
    }

    const out_items = out.items(f32);
    for (0..@intCast(b_lhs)) |bu| {
        const b: i64 = @intCast(bu);
        const rb: i64 = if (b_rhs > 1) b else 0;
        for (0..@intCast(m)) |mu| {
            const mi: i64 = @intCast(mu);
            const l_base: usize = @intCast((b * m + mi) * k);
            for (0..@intCast(n)) |nu| {
                const ni: i64 = @intCast(nu);
                const r_base: usize = @intCast((rb * n + ni) * k);
                var acc: f64 = 0.0;
                for (0..@intCast(k)) |ku| {
                    acc += lhs_f64[l_base + ku] * rhs_f64[r_base + ku];
                }
                out_items[@intCast((b * m + mi) * n + ni)] = @floatCast(acc);
            }
        }
    }
    return out;
}

test "TPU w8a16ScaledDot decode/prefill, E8M0 0x00/0xFF->NaN, n_in>1, 3D, and pre-quantized lhs" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Decode (M=6, N=320, K=512 fp8_block32 .f8e8m0) & Prefill (M=320, N=320, K=512 fp8_block32 .u8)
    inline for (.{
        .{ .m = @as(i64, 6), .s_dt = DataType.f8e8m0, .out_dt = DataType.bf16 },
        .{ .m = @as(i64, 320), .s_dt = DataType.u8, .out_dt = DataType.f32 },
    }) |tc| {
        const n: i64 = 320;
        const k: i64 = 512;
        const lhs = try makeQuantizedSlice(a, Shape.init(.{ tc.m, k }, .bf16), 2100 + @as(u64, @intCast(tc.m)), 1.0);
        defer lhs.free(a);
        const rhs = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 2101 + @as(u64, @intCast(tc.m)), 1.0);
        defer rhs.free(a);
        const rs = try makePositiveScaleSlice(a, Shape.init(.{ divCeil(n, 32), divCeil(k, 32) }, tc.s_dt), 2102 + @as(u64, @intCast(tc.m)), 0.25, 2.0);
        defer rs.free(a);

        const opts: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = tc.out_dt };
        const exp_f32 = try hostW8A16ReferenceF64(a, lhs, rhs, null, rs, opts);
        defer exp_f32.free(a);
        const exp = try zml.Slice.alloc(a, exp_f32.shape.withDtype(tc.out_dt));
        defer exp.free(a);
        for (0..@intCast(exp_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp).*, i, exp_f32.items(f32)[i]);

        var lb = try zml.Buffer.fromSlice(io, platform, lhs);
        defer lb.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs);
        defer rb.deinit();
        var rsb = try zml.Buffer.fromSlice(io, platform, rs);
        defer rsb.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return scaled_dot.w8a16ScaledDot(x, w, null, s, opts);
            }
        };
        const exe = try zml.module.compile(a, io, Local.call, .{ Tensor.fromShape(lhs.shape), Tensor.fromShape(rhs.shape), Tensor.fromShape(rs.shape) }, platform, .{});
        defer exe.deinit();
        var out_b = try exe.eval(a, io, .{ lb, rb, rsb });
        defer out_b.deinit();
        try zml.testing.expectClose(io, exp, out_b, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
    }

    // 2. Targeted E8M0 0x00 -> 2^-127, 0xFE -> 2^127, and 0xFF -> NaN across bn=256/512/1024 (N=256/512/2048) & M=6/320
    inline for (.{ @as(i64, 6), @as(i64, 320) }) |m_ext| {
        const k_ext: i64 = 256;
        const lhs_ext = try zml.Slice.alloc(a, Shape.init(.{ m_ext, k_ext }, .bf16));
        defer lhs_ext.free(a);
        for (0..@intCast(m_ext)) |mi| {
            const row_base = mi * @as(usize, @intCast(k_ext));
            for (0..@intCast(k_ext)) |ki| {
                const val: f32 = if (ki >= 32 and ki < 64) std.math.ldexp(@as(f32, 1.0), -120) else 1.0;
                lhs_ext.items(zml.floats.BFloat16)[row_base + ki] = .fromF32(val);
            }
        }
        var lb_ext = try zml.Buffer.fromSlice(io, platform, lhs_ext);
        defer lb_ext.deinit();

        const n_list = [_]i64{ 256, 512, 2048 };
        var r_slices: [n_list.len]zml.Slice = undefined;
        var rs_slices: [n_list.len]zml.Slice = undefined;
        var r_bufs: [n_list.len]zml.Buffer = undefined;
        var rs_bufs: [n_list.len]zml.Buffer = undefined;
        for (n_list, 0..) |n_ext, idx| {
            r_slices[idx] = try zml.Slice.alloc(a, Shape.init(.{ n_ext, k_ext }, .f8e4m3fn));
            for (r_slices[idx].items(zml.floats.Float8E4M3FN)) |*v| v.* = .fromF32(1.0);
            const n_s_ext = @divExact(n_ext, 32);
            const k_s_ext = @divExact(k_ext, 32);
            rs_slices[idx] = try zml.Slice.alloc(a, Shape.init(.{ n_s_ext, k_s_ext }, .f8e8m0));
            const rs_items = rs_slices[idx].items(zml.floats.Float8E8M0);
            for (0..@intCast(n_s_ext)) |ns| {
                const row_s = rs_items[ns * @as(usize, @intCast(k_s_ext)) ..][0..@intCast(k_s_ext)];
                if (ns == 0) {
                    // block (0, 0) = 0xFF (NaN) -> all N in [0..32) must produce NaN
                    row_s[0] = .{ .exponent = 0xFF };
                    for (row_s[1..]) |*s| s.* = .{ .exponent = 127 };
                } else if (ns == 2) {
                    // all blocks = 0x00 (2^-127 subnormal, flushed to 0.0 by TPU7x VPU FTZ) -> finite < 1e-34 (neither NaN nor 1.0)
                    for (row_s) |*s| s.* = .{ .exponent = 0x00 };
                } else {
                    // ns == 1 and ns >= 3 (covers bn=256/512/1024 tiles & split_rhs_dma=2):
                    // kb=0: 0x00 (2^-127), kb=1: 0xFE (2^127 * lhs=2^-120 -> 4096.0), kb=2..7: 127 (192.0) -> exact 4288.0
                    row_s[0] = .{ .exponent = 0x00 };
                    row_s[1] = .{ .exponent = 0xFE };
                    for (row_s[2..]) |*s| s.* = .{ .exponent = 127 };
                }
            }
            r_bufs[idx] = try zml.Buffer.fromSlice(io, platform, r_slices[idx]);
            rs_bufs[idx] = try zml.Buffer.fromSlice(io, platform, rs_slices[idx]);
        }
        defer for (&r_slices, &rs_slices, &r_bufs, &rs_bufs) |*rsl, *rssl, *rb, *rsb| {
            rb.deinit();
            rsb.deinit();
            rsl.free(a);
            rssl.free(a);
        };

        const ExtFns = struct {
            fn forward(x: Tensor, w0: Tensor, s0: Tensor, w1: Tensor, s1: Tensor, w2: Tensor, s2: Tensor) [3]Tensor {
                const o: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = .f32 };
                return .{
                    scaled_dot.w8a16ScaledDot(x, w0, null, s0, o),
                    scaled_dot.w8a16ScaledDot(x, w1, null, s1, o),
                    scaled_dot.w8a16ScaledDot(x, w2, null, s2, o),
                };
            }
        };
        const exe = try zml.module.compile(a, io, ExtFns.forward, .{
            Tensor.fromShape(lhs_ext.shape),
            Tensor.fromShape(r_slices[0].shape),
            Tensor.fromShape(rs_slices[0].shape),
            Tensor.fromShape(r_slices[1].shape),
            Tensor.fromShape(rs_slices[1].shape),
            Tensor.fromShape(r_slices[2].shape),
            Tensor.fromShape(rs_slices[2].shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_ext: [3]zml.Buffer = undefined;
        runner.run(io, .{ lb_ext, r_bufs[0], rs_bufs[0], r_bufs[1], rs_bufs[1], r_bufs[2], rs_bufs[2] }, .{ &out_ext[0], &out_ext[1], &out_ext[2] }, .{ .wait = true });
        defer for (&out_ext) |*ob| ob.deinit();

        for (n_list, 0..) |n_ext, idx| {
            const out_sl = try out_ext[idx].toSliceAlloc(a, io);
            defer out_sl.free(a);
            const items = out_sl.items(f32);
            const nu: usize = @intCast(n_ext);
            for (0..@intCast(m_ext)) |mi| {
                const row = items[mi * nu ..][0..nu];
                for (0..32) |ni| try std.testing.expect(std.math.isNan(row[ni]));
                for (32..64) |ni| try std.testing.expectEqual(@as(f32, 4288.0), row[ni]);
                for (64..96) |ni| {
                    // TPU7x VPU flushes 2^-127 FP32 subnormal (0x00) to 0.0; verify finite and < 1e-34 (neither NaN nor 1.0).
                    try std.testing.expect(std.math.isFinite(row[ni]));
                    try std.testing.expect(@abs(row[ni]) < 1e-34);
                }
                for (96..nu) |ni| try std.testing.expectEqual(@as(f32, 4288.0), row[ni]);
            }
        }
    }

    // 3. Prefill n_in > 1 (K=1024, in_block_size=512, fp8_block32) + pre-quantized lhs (K=384, lhs_block_k=256) + 3D batched (B=2)
    {
        const lhs_nin = try makeQuantizedSlice(a, Shape.init(.{ 320, 1024 }, .bf16), 2120, 1.0);
        defer lhs_nin.free(a);
        const rhs_nin = try makeQuantizedSlice(a, Shape.init(.{ 256, 1024 }, .f8e4m3fn), 2121, 1.0);
        defer rhs_nin.free(a);
        const rs_nin = try makePositiveScaleSlice(a, Shape.init(.{ 8, 32 }, .f8e8m0), 2122, 0.25, 2.0);
        defer rs_nin.free(a);
        const opts_nin: scaled_dot.W8A16ScaledDotOpts = .{
            .block_n = 32,
            .block_k = 32,
            .out_dtype = .bf16,
            .tile_override = .{ .bm = 128, .bn = 512, .in_block_size = 512 },
        };
        const exp_nin_f32 = try hostW8A16ReferenceF64(a, lhs_nin, rhs_nin, null, rs_nin, opts_nin);
        defer exp_nin_f32.free(a);
        const exp_nin = try zml.Slice.alloc(a, exp_nin_f32.shape.withDtype(.bf16));
        defer exp_nin.free(a);
        for (0..@intCast(exp_nin_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp_nin).*, i, exp_nin_f32.items(f32)[i]);

        const lhs_pq = try makeQuantizedSlice(a, Shape.init(.{ 6, 384 }, .f8e4m3fn), 2130, 1.0);
        defer lhs_pq.free(a);
        const ls_pq = try makePositiveScaleSlice(a, Shape.init(.{ 6, 2 }, .f32), 2131, 0.25, 1.5);
        defer ls_pq.free(a);
        const rhs_pq = try makeQuantizedSlice(a, Shape.init(.{ 256, 384 }, .f8e4m3fn), 2132, 1.0);
        defer rhs_pq.free(a);
        const rs_pq = try makePositiveScaleSlice(a, Shape.init(.{ 256, 12 }, .f8e8m0), 2133, 0.25, 2.0);
        defer rs_pq.free(a);
        const opts_pq: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 1, .block_k = 32, .out_dtype = .f32, .lhs_block_k = 256 };
        const exp_pq = try hostW8A16ReferenceF64(a, lhs_pq, rhs_pq, ls_pq, rs_pq, opts_pq);
        defer exp_pq.free(a);

        // 3D batched with canonical non-decreasing dims (2 <= 16 <= 256)
        const lhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 16, 256 }, .bf16), 2140, 1.0);
        defer lhs_3d.free(a);
        const rhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 256, 256 }, .f8e4m3fn), 2141, 1.0);
        defer rhs_3d.free(a);
        const rs_3d = try makePositiveScaleSlice(a, Shape.init(.{ 2, 2, 2 }, .f32), 2142, 0.25, 1.5);
        defer rs_3d.free(a);
        const opts_3d: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 128, .block_k = 128, .out_dtype = .f32 };
        const exp_3d = try hostW8A16ReferenceF64(a, lhs_3d, rhs_3d, null, rs_3d, opts_3d);
        defer exp_3d.free(a);

        var ln_b = try zml.Buffer.fromSlice(io, platform, lhs_nin);
        defer ln_b.deinit();
        var rn_b = try zml.Buffer.fromSlice(io, platform, rhs_nin);
        defer rn_b.deinit();
        var rsn_b = try zml.Buffer.fromSlice(io, platform, rs_nin);
        defer rsn_b.deinit();
        var lp_b = try zml.Buffer.fromSlice(io, platform, lhs_pq);
        defer lp_b.deinit();
        var lsp_b = try zml.Buffer.fromSlice(io, platform, ls_pq);
        defer lsp_b.deinit();
        var rp_b = try zml.Buffer.fromSlice(io, platform, rhs_pq);
        defer rp_b.deinit();
        var rsp_b = try zml.Buffer.fromSlice(io, platform, rs_pq);
        defer rsp_b.deinit();
        var l3_b = try zml.Buffer.fromSlice(io, platform, lhs_3d);
        defer l3_b.deinit();
        var r3_b = try zml.Buffer.fromSlice(io, platform, rhs_3d);
        defer r3_b.deinit();
        var rs3_b = try zml.Buffer.fromSlice(io, platform, rs_3d);
        defer rs3_b.deinit();

        const Fns = struct {
            fn forward(x0: Tensor, w0: Tensor, s0: Tensor, x1: Tensor, ls1: Tensor, w1: Tensor, s1: Tensor, x2: Tensor, w2: Tensor, s2: Tensor) [3]Tensor {
                return .{
                    scaled_dot.w8a16ScaledDot(x0, w0, null, s0, opts_nin),
                    scaled_dot.w8a16ScaledDot(x1, w1, ls1, s1, opts_pq),
                    scaled_dot.w8a16ScaledDot(x2, w2, null, s2, opts_3d),
                };
            }
        };
        const exe = try zml.module.compile(a, io, Fns.forward, .{
            Tensor.fromShape(lhs_nin.shape), Tensor.fromShape(rhs_nin.shape), Tensor.fromShape(rs_nin.shape),
            Tensor.fromShape(lhs_pq.shape),  Tensor.fromShape(ls_pq.shape),   Tensor.fromShape(rhs_pq.shape),
            Tensor.fromShape(rs_pq.shape),   Tensor.fromShape(lhs_3d.shape),  Tensor.fromShape(rhs_3d.shape),
            Tensor.fromShape(rs_3d.shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [3]zml.Buffer = undefined;
        runner.run(io, .{ ln_b, rn_b, rsn_b, lp_b, lsp_b, rp_b, rsp_b, l3_b, r3_b, rs3_b }, .{ &out_b[0], &out_b[1], &out_b[2] }, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        try zml.testing.expectClose(io, exp_nin, out_b[0], .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
        try zml.testing.expectClose(io, exp_pq, out_b[1], .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
        try zml.testing.expectClose(io, exp_3d, out_b[2], .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
    }
}

fn hostW8A16ReferenceRowsF64(
    allocator: std.mem.Allocator,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: scaled_dot.W8A16ScaledDotOpts,
    row_indices: []const usize,
) !zml.Slice {
    const m = lhs.shape.dim(0);
    const k = lhs.shape.dim(1);
    const n = rhs.shape.dim(0);
    const k_s_rhs = divCeil(k, opts.block_k);
    const ls_bk: i64 = opts.lhs_block_k orelse k;
    const ls_k_count: i64 = if (lhs_scale) |ls| ls.shape.dim(ls.shape.rank() - 1) else 1;

    const lhs_rows_f64 = try allocator.alloc(f64, row_indices.len * @as(usize, @intCast(k)));
    defer allocator.free(lhs_rows_f64);
    for (row_indices, 0..) |mu, ri| {
        const mi: i64 = @intCast(mu);
        std.debug.assert(mi < m);
        for (0..@intCast(k)) |ku| {
            const ki: i64 = @intCast(ku);
            const src_idx: usize = @intCast(mi * k + ki);
            var lv = readElemAsF64(lhs, src_idx);
            if (lhs_scale) |ls| {
                const ls_dims = ls.shape.dims();
                const ls_m = ls_dims[ls_dims.len - 2];
                const lm: i64 = if (ls_m > 1) mi else 0;
                const lk: i64 = if (ls_k_count > 1) @divFloor(ki, ls_bk) else 0;
                lv *= readElemAsF64(ls, @intCast(lm * ls_k_count + lk));
            }
            lhs_rows_f64[ri * @as(usize, @intCast(k)) + ku] = @floatCast(@as(f32, @floatCast(zml.floats.BFloat16.fromF32(@floatCast(lv)).toF32())));
        }
    }

    const rhs_f64 = try allocator.alloc(f64, @intCast(n * k));
    defer allocator.free(rhs_f64);
    for (0..@intCast(n)) |nu| {
        const ni: i64 = @intCast(nu);
        const ns_idx = @divFloor(ni, opts.block_n);
        for (0..@intCast(k)) |ku| {
            const ki: i64 = @intCast(ku);
            const ks_idx = @divFloor(ki, opts.block_k);
            const idx: usize = @intCast(ni * k + ki);
            const rs_val = readElemAsF64(rhs_scale, @intCast(ns_idx * k_s_rhs + ks_idx));
            const deq: f32 = @floatCast(readElemAsF64(rhs, idx) * rs_val);
            rhs_f64[idx] = @floatCast(zml.floats.BFloat16.fromF32(deq).toF32());
        }
    }

    const out = try zml.Slice.alloc(allocator, Shape.init(.{ @as(i64, @intCast(row_indices.len)), n }, opts.out_dtype));
    errdefer out.free(allocator);
    for (0..row_indices.len) |ri| {
        const l_base = ri * @as(usize, @intCast(k));
        for (0..@intCast(n)) |nu| {
            const r_base = nu * @as(usize, @intCast(k));
            var acc: f64 = 0.0;
            for (0..@intCast(k)) |ku| {
                acc += lhs_rows_f64[l_base + ku] * rhs_f64[r_base + ku];
            }
            writeF32ToSlice(&@constCast(&out).*, ri * @as(usize, @intCast(n)) + nu, @floatCast(acc));
        }
    }
    return out;
}

fn expectW8A16Close(
    allocator: std.mem.Allocator,
    io: std.Io,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: scaled_dot.W8A16ScaledDotOpts,
    actual: zml.Buffer,
) !void {
    const exp_f32 = try hostW8A16ReferenceF64(allocator, lhs, rhs, lhs_scale, rhs_scale, opts);
    defer exp_f32.free(allocator);
    const exp = try zml.Slice.alloc(allocator, exp_f32.shape.withDtype(opts.out_dtype));
    defer exp.free(allocator);
    for (0..@intCast(exp_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp).*, i, exp_f32.items(f32)[i]);
    try zml.testing.expectClose(io, exp, actual, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
}

fn expectW8A16RowsClose(
    allocator: std.mem.Allocator,
    io: std.Io,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: scaled_dot.W8A16ScaledDotOpts,
    actual: zml.Buffer,
    row_indices: []const usize,
) !void {
    const exp_rows = try hostW8A16ReferenceRowsF64(allocator, lhs, rhs, lhs_scale, rhs_scale, opts, row_indices);
    defer exp_rows.free(allocator);
    const actual_sl = try actual.toSliceAlloc(allocator, io);
    defer actual_sl.free(allocator);

    const n: usize = @intCast(rhs.shape.dim(0));
    const sampled_act = try zml.Slice.alloc(allocator, exp_rows.shape);
    defer sampled_act.free(allocator);
    for (row_indices, 0..) |mi, ri| {
        for (0..n) |ni| {
            const v = readElemAsF64(actual_sl, mi * n + ni);
            writeF32ToSlice(&@constCast(&sampled_act).*, ri * n + ni, @floatCast(v));
        }
    }

    var close_count: usize = 0;
    const total = row_indices.len * n;
    for (0..total) |i| {
        const av = readElemAsF64(sampled_act, i);
        const ev = readElemAsF64(exp_rows, i);
        try std.testing.expect(std.math.isFinite(av) and std.math.isFinite(ev));
        const scale = @max(@abs(av), @abs(ev));
        if (@abs(av - ev) <= 0.5 + 0.03 * scale) close_count += 1;
    }
    const frac = @as(f64, @floatFromInt(close_count)) / @as(f64, @floatFromInt(total));
    try std.testing.expect(frac >= 0.999);
}

test "TPU w8a16ScaledDot Tier 5: unaligned layouts, K=12288, and pre-quantized lhs modes" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Group A: Unaligned M/N/K, XLA {0,1}/{2,0,1} layouts, K%256!=0, K%32!=0, 3D batched
    {
        const UnalignedCase = struct {
            b: i64 = 1,
            m: i64,
            n: i64,
            k: i64,
            bn: i64,
            bk: i64,
            rs_dt: DataType,
            out_dt: DataType,
            seed: u64,
        };
        const cases = [_]UnalignedCase{
            .{ .m = 512, .n = 2112, .k = 128, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3001 },
            .{ .m = 289, .n = 33, .k = 384, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3011 },
            .{ .m = 1, .n = 2112, .k = 640, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3021 },
            .{ .m = 6, .n = 2112, .k = 128, .bn = 1, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3031 },
            .{ .m = 17, .n = 2112, .k = 384, .bn = 128, .bk = 128, .rs_dt = .f32, .out_dt = .bf16, .seed = 3041 },
            .{ .m = 33, .n = 256, .k = 256, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .f32, .seed = 3051 },
            .{ .b = 3, .m = 17, .n = 300, .k = 384, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3061 },
            .{ .m = 6, .n = 33, .k = 100, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3071 },
            .{ .m = 288, .n = 320, .k = 512, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3081 },
        };
        const n_cases = cases.len;
        var lhs_h: [n_cases]zml.Slice = undefined;
        var rhs_h: [n_cases]zml.Slice = undefined;
        var rs_h: [n_cases]zml.Slice = undefined;
        var lhs_b: [n_cases]zml.Buffer = undefined;
        var rhs_b: [n_cases]zml.Buffer = undefined;
        var rs_b: [n_cases]zml.Buffer = undefined;
        var in_shapes: [n_cases * 3]Tensor = undefined;
        var in_bufs: [n_cases * 3]zml.Buffer = undefined;
        inline for (cases, 0..) |tc, i| {
            const l_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.m, tc.k }, .bf16) else Shape.init(.{ tc.m, tc.k }, .bf16);
            const r_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.n, tc.k }, .f8e4m3fn) else Shape.init(.{ tc.n, tc.k }, .f8e4m3fn);
            const ns = divCeil(tc.n, tc.bn);
            const ks = divCeil(tc.k, tc.bk);
            const rs_shape = if (tc.b > 1) Shape.init(.{ tc.b, ns, ks }, tc.rs_dt) else Shape.init(.{ ns, ks }, tc.rs_dt);
            lhs_h[i] = try makeQuantizedSlice(a, l_shape, tc.seed, 1.0);
            rhs_h[i] = try makeQuantizedSlice(a, r_shape, tc.seed + 1, 1.0);
            rs_h[i] = try makePositiveScaleSlice(a, rs_shape, tc.seed + 2, 0.25, 2.0);
            lhs_b[i] = try zml.Buffer.fromSlice(io, platform, lhs_h[i]);
            rhs_b[i] = try zml.Buffer.fromSlice(io, platform, rhs_h[i]);
            rs_b[i] = try zml.Buffer.fromSlice(io, platform, rs_h[i]);
            in_shapes[i * 3 + 0] = Tensor.fromShape(l_shape);
            in_shapes[i * 3 + 1] = Tensor.fromShape(r_shape);
            in_shapes[i * 3 + 2] = Tensor.fromShape(rs_shape);
            in_bufs[i * 3 + 0] = lhs_b[i];
            in_bufs[i * 3 + 1] = rhs_b[i];
            in_bufs[i * 3 + 2] = rs_b[i];
        }
        defer for (0..n_cases) |i| {
            lhs_b[i].deinit();
            rhs_b[i].deinit();
            rs_b[i].deinit();
            lhs_h[i].free(a);
            rhs_h[i].free(a);
            rs_h[i].free(a);
        };

        const GroupAFn = struct {
            fn forward(ins: [n_cases * 3]Tensor) [n_cases]Tensor {
                var outs: [n_cases]Tensor = undefined;
                inline for (cases, 0..) |tc, i| {
                    outs[i] = scaled_dot.w8a16ScaledDot(ins[i * 3 + 0], ins[i * 3 + 1], null, ins[i * 3 + 2], .{
                        .block_n = tc.bn,
                        .block_k = tc.bk,
                        .out_dtype = tc.out_dt,
                    });
                }
                return outs;
            }
        };
        const exe = try zml.module.compile(a, io, GroupAFn.forward, .{in_shapes}, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [n_cases]zml.Buffer = undefined;
        runner.run(io, .{in_bufs}, .{&out_b}, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        inline for (cases, 0..) |tc, i| {
            try expectW8A16Close(a, io, lhs_h[i], rhs_h[i], null, rs_h[i], .{ .block_n = tc.bn, .block_k = tc.bk, .out_dtype = tc.out_dt }, out_b[i]);
        }
    }

    // Group B1: Pre-quantized .f8e4m3fn lhs (null, [1,1], [M,1]), f8e5m2 RHS, 3D batched, and .bf16/.f32/.f8e8m0 scale dtypes
    {
        const PQCase = struct {
            b: i64 = 1,
            m: i64,
            n: i64 = 256,
            k: i64 = 256,
            bn: i64,
            bk: i64,
            l_dt: DataType,
            r_dt: DataType = .f8e4m3fn,
            ls_kind: enum { none, scalar, per_row, per_block },
            ls_dt: DataType = .f32,
            ls_bk: ?i64 = null,
            rs_dt: DataType,
            out_dt: DataType,
            seed: u64,
        };
        const cases = [_]PQCase{
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .ls_kind = .none, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3101 },
            .{ .m = 320, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .ls_kind = .none, .rs_dt = .f8e8m0, .out_dt = .f32, .seed = 3111 },
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .ls_kind = .scalar, .ls_dt = .f8e8m0, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3121 },
            .{ .m = 320, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .ls_kind = .scalar, .ls_dt = .f32, .rs_dt = .f8e8m0, .out_dt = .f32, .seed = 3131 },
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .ls_kind = .per_row, .ls_dt = .bf16, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3141 },
            .{ .m = 320, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .ls_kind = .per_row, .ls_dt = .f8e8m0, .rs_dt = .f8e8m0, .out_dt = .f32, .seed = 3151 },
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .bf16, .r_dt = .f8e5m2, .ls_kind = .none, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3161 },
            .{ .b = 2, .m = 17, .bn = 32, .bk = 32, .l_dt = .bf16, .ls_kind = .none, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3171 },
            .{ .b = 2, .m = 17, .bn = 1, .bk = 32, .l_dt = .f8e4m3fn, .ls_kind = .per_block, .ls_dt = .f8e8m0, .ls_bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3181 },
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .bf16, .ls_kind = .none, .rs_dt = .bf16, .out_dt = .bf16, .seed = 3191 },
            .{ .m = 320, .bn = 32, .bk = 32, .l_dt = .bf16, .ls_kind = .none, .rs_dt = .f32, .out_dt = .f32, .seed = 3201 },
            .{ .m = 17, .bn = 128, .bk = 128, .l_dt = .bf16, .ls_kind = .none, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3211 },
            .{ .m = 320, .bn = 128, .bk = 128, .l_dt = .bf16, .ls_kind = .none, .rs_dt = .bf16, .out_dt = .f32, .seed = 3221 },
        };
        const n_cases = cases.len;
        var lhs_h: [n_cases]zml.Slice = undefined;
        var rhs_h: [n_cases]zml.Slice = undefined;
        var ls_h: [n_cases]?zml.Slice = @splat(null);
        var rs_h: [n_cases]zml.Slice = undefined;
        var lhs_b: [n_cases]zml.Buffer = undefined;
        var rhs_b: [n_cases]zml.Buffer = undefined;
        var ls_b: [n_cases]?zml.Buffer = @splat(null);
        var rs_b: [n_cases]zml.Buffer = undefined;
        inline for (cases, 0..) |tc, i| {
            const l_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.m, tc.k }, tc.l_dt) else Shape.init(.{ tc.m, tc.k }, tc.l_dt);
            const r_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.n, tc.k }, tc.r_dt) else Shape.init(.{ tc.n, tc.k }, tc.r_dt);
            const ns = divCeil(tc.n, tc.bn);
            const ks = divCeil(tc.k, tc.bk);
            const rs_shape = if (tc.b > 1) Shape.init(.{ tc.b, ns, ks }, tc.rs_dt) else Shape.init(.{ ns, ks }, tc.rs_dt);
            lhs_h[i] = try makeQuantizedSlice(a, l_shape, tc.seed, 1.0);
            rhs_h[i] = try makeQuantizedSlice(a, r_shape, tc.seed + 1, 1.0);
            rs_h[i] = try makePositiveScaleSlice(a, rs_shape, tc.seed + 2, 0.25, 2.0);
            lhs_b[i] = try zml.Buffer.fromSlice(io, platform, lhs_h[i]);
            rhs_b[i] = try zml.Buffer.fromSlice(io, platform, rhs_h[i]);
            rs_b[i] = try zml.Buffer.fromSlice(io, platform, rs_h[i]);

            const ls_shape_opt: ?Shape = switch (tc.ls_kind) {
                .none => null,
                .scalar => Shape.init(.{ 1, 1 }, tc.ls_dt),
                .per_row => if (tc.b > 1) Shape.init(.{ tc.b, tc.m, 1 }, tc.ls_dt) else Shape.init(.{ tc.m, 1 }, tc.ls_dt),
                .per_block => blk: {
                    const lk = divCeil(tc.k, tc.ls_bk.?);
                    break :blk if (tc.b > 1) Shape.init(.{ tc.b, tc.m, lk }, tc.ls_dt) else Shape.init(.{ tc.m, lk }, tc.ls_dt);
                },
            };
            if (ls_shape_opt) |lss| {
                ls_h[i] = try makePositiveScaleSlice(a, lss, tc.seed + 3, 0.25, 1.5);
                ls_b[i] = try zml.Buffer.fromSlice(io, platform, ls_h[i].?);
            }
        }
        defer for (0..n_cases) |i| {
            lhs_b[i].deinit();
            rhs_b[i].deinit();
            rs_b[i].deinit();
            if (ls_b[i]) |*b| b.deinit();
            lhs_h[i].free(a);
            rhs_h[i].free(a);
            rs_h[i].free(a);
            if (ls_h[i]) |s| s.free(a);
        };

        const InSlot = struct { x: Tensor, w: Tensor, ls: ?Tensor, rs: Tensor };
        const BufSlot = struct { x: zml.Buffer, w: zml.Buffer, ls: ?zml.Buffer, rs: zml.Buffer };
        var in_slots: [n_cases]InSlot = undefined;
        var buf_slots: [n_cases]BufSlot = undefined;
        for (0..n_cases) |i| {
            in_slots[i] = .{
                .x = Tensor.fromShape(lhs_h[i].shape),
                .w = Tensor.fromShape(rhs_h[i].shape),
                .ls = if (ls_h[i]) |s| Tensor.fromShape(s.shape) else null,
                .rs = Tensor.fromShape(rs_h[i].shape),
            };
            buf_slots[i] = .{ .x = lhs_b[i], .w = rhs_b[i], .ls = ls_b[i], .rs = rs_b[i] };
        }

        const GroupB1Fn = struct {
            fn forward(ins: [n_cases]InSlot) [n_cases]Tensor {
                var outs: [n_cases]Tensor = undefined;
                inline for (cases, 0..) |tc, i| {
                    outs[i] = scaled_dot.w8a16ScaledDot(ins[i].x, ins[i].w, ins[i].ls, ins[i].rs, .{
                        .block_n = tc.bn,
                        .block_k = tc.bk,
                        .out_dtype = tc.out_dt,
                        .lhs_block_k = tc.ls_bk,
                    });
                }
                return outs;
            }
        };
        const exe = try zml.module.compile(a, io, GroupB1Fn.forward, .{in_slots}, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [n_cases]zml.Buffer = undefined;
        runner.run(io, .{buf_slots}, .{&out_b}, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        inline for (cases, 0..) |tc, i| {
            try expectW8A16Close(a, io, lhs_h[i], rhs_h[i], ls_h[i], rs_h[i], .{
                .block_n = tc.bn,
                .block_k = tc.bk,
                .out_dtype = tc.out_dt,
                .lhs_block_k = tc.ls_bk,
            }, out_b[i]);
        }
    }

    // Group B2: Pre-quantized lhs_block_k = {32, 128, 256, 512} at K=640 across M=17 (.f8e8m0) and M=320 (.bf16)
    {
        const lbks = [_]i64{ 32, 128, 256, 512 };
        const m_vals = [_]i64{ 17, 320 };
        const n: i64 = 256;
        const k: i64 = 640;

        const rhs_h = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 3301, 1.0);
        defer rhs_h.free(a);
        const rs_h = try makePositiveScaleSlice(a, Shape.init(.{ divCeil(n, 32), divCeil(k, 32) }, .f8e8m0), 3302, 0.25, 2.0);
        defer rs_h.free(a);
        var rhs_b = try zml.Buffer.fromSlice(io, platform, rhs_h);
        defer rhs_b.deinit();
        var rs_b = try zml.Buffer.fromSlice(io, platform, rs_h);
        defer rs_b.deinit();

        inline for (m_vals, 0..) |m, mi| {
            const ls_dt: DataType = if (m == 17) .f8e8m0 else .bf16;
            const out_dt: DataType = if (m == 17) .bf16 else .f32;
            const lhs_h = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f8e4m3fn), 3310 + @as(u64, mi), 1.0);
            defer lhs_h.free(a);
            var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs_h);
            defer lhs_b.deinit();

            var ls_h: [lbks.len]zml.Slice = undefined;
            var ls_b: [lbks.len]zml.Buffer = undefined;
            var ls_shapes: [lbks.len]Tensor = undefined;
            inline for (lbks, 0..) |lbk, li| {
                const lss = Shape.init(.{ m, divCeil(k, lbk) }, ls_dt);
                ls_h[li] = try makePositiveScaleSlice(a, lss, 3320 + @as(u64, mi * 10 + li), 0.25, 1.5);
                ls_b[li] = try zml.Buffer.fromSlice(io, platform, ls_h[li]);
                ls_shapes[li] = Tensor.fromShape(lss);
            }
            defer for (0..lbks.len) |li| {
                ls_b[li].deinit();
                ls_h[li].free(a);
            };

            const LbkFn = struct {
                fn forward(x: Tensor, w: Tensor, rs: Tensor, ls: [lbks.len]Tensor) [lbks.len]Tensor {
                    var outs: [lbks.len]Tensor = undefined;
                    inline for (lbks, 0..) |lbk, li| {
                        outs[li] = scaled_dot.w8a16ScaledDot(x, w, ls[li], rs, .{
                            .block_n = 32,
                            .block_k = 32,
                            .out_dtype = out_dt,
                            .lhs_block_k = lbk,
                        });
                    }
                    return outs;
                }
            };
            const exe = try zml.module.compile(a, io, LbkFn.forward, .{
                Tensor.fromShape(lhs_h.shape),
                Tensor.fromShape(rhs_h.shape),
                Tensor.fromShape(rs_h.shape),
                ls_shapes,
            }, platform, .{});
            defer exe.deinit();
            var runner = try exe.runner(a);
            defer runner.deinit(a);
            var out_b: [lbks.len]zml.Buffer = undefined;
            runner.run(io, .{ lhs_b, rhs_b, rs_b, ls_b }, .{&out_b}, .{ .wait = true });
            defer for (&out_b) |*ob| ob.deinit();

            inline for (lbks, 0..) |lbk, li| {
                try expectW8A16Close(a, io, lhs_h, rhs_h, ls_h[li], rs_h, .{
                    .block_n = 32,
                    .block_k = 32,
                    .out_dtype = out_dt,
                    .lhs_block_k = lbk,
                }, out_b[li]);
            }
        }
    }

    // Group C: Prefill K = 12288 (n_in > 1, M = 512, N = 256) across fp8_block32 (.u8 online & pq32), mxfp8 (.f8e8m0), fp8_block128 (.f32)
    {
        const m: i64 = 512;
        const n: i64 = 256;
        const k: i64 = 12288;
        const sample_rows = [_]usize{ 0, 1, 15, 16, 63, 64, 127, 128, 255, 256, 288, 320, 383, 384, 510, 511 };

        const lhs_bf16 = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .bf16), 3401, 0.5);
        defer lhs_bf16.free(a);
        const lhs_fp8 = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f8e4m3fn), 3402, 1.0);
        defer lhs_fp8.free(a);
        const ls_pq32 = try makePositiveScaleSlice(a, Shape.init(.{ m, divCeil(k, 32) }, .f8e8m0), 3403, 0.25, 1.5);
        defer ls_pq32.free(a);
        const rhs_h = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 3404, 1.0);
        defer rhs_h.free(a);

        const rs_b32 = try makePositiveScaleSlice(a, Shape.init(.{ divCeil(n, 32), divCeil(k, 32) }, .u8), 3405, 0.25, 2.0);
        defer rs_b32.free(a);
        const rs_mx = try makePositiveScaleSlice(a, Shape.init(.{ n, divCeil(k, 32) }, .f8e8m0), 3406, 0.25, 2.0);
        defer rs_mx.free(a);
        const rs_b128 = try makePositiveScaleSlice(a, Shape.init(.{ divCeil(n, 128), divCeil(k, 128) }, .f32), 3407, 0.25, 1.5);
        defer rs_b128.free(a);

        var lb_bf16 = try zml.Buffer.fromSlice(io, platform, lhs_bf16);
        defer lb_bf16.deinit();
        var lb_fp8 = try zml.Buffer.fromSlice(io, platform, lhs_fp8);
        defer lb_fp8.deinit();
        var lsb_pq32 = try zml.Buffer.fromSlice(io, platform, ls_pq32);
        defer lsb_pq32.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs_h);
        defer rb.deinit();
        var rsb_b32 = try zml.Buffer.fromSlice(io, platform, rs_b32);
        defer rsb_b32.deinit();
        var rsb_mx = try zml.Buffer.fromSlice(io, platform, rs_mx);
        defer rsb_mx.deinit();
        var rsb_b128 = try zml.Buffer.fromSlice(io, platform, rs_b128);
        defer rsb_b128.deinit();

        const opts_b32: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16 };
        const opts_b32_pq: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16, .lhs_block_k = 32 };
        const opts_mx: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 1, .block_k = 32, .out_dtype = .bf16 };
        const opts_b128: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 128, .block_k = 128, .out_dtype = .f32 };

        const K12kFn = struct {
            fn forward(xb: Tensor, xq: Tensor, ls: Tensor, w: Tensor, s32: Tensor, smx: Tensor, s128: Tensor) [4]Tensor {
                return .{
                    scaled_dot.w8a16ScaledDot(xb, w, null, s32, opts_b32),
                    scaled_dot.w8a16ScaledDot(xq, w, ls, s32, opts_b32_pq),
                    scaled_dot.w8a16ScaledDot(xb, w, null, smx, opts_mx),
                    scaled_dot.w8a16ScaledDot(xb, w, null, s128, opts_b128),
                };
            }
        };
        const exe = try zml.module.compile(a, io, K12kFn.forward, .{
            Tensor.fromShape(lhs_bf16.shape),
            Tensor.fromShape(lhs_fp8.shape),
            Tensor.fromShape(ls_pq32.shape),
            Tensor.fromShape(rhs_h.shape),
            Tensor.fromShape(rs_b32.shape),
            Tensor.fromShape(rs_mx.shape),
            Tensor.fromShape(rs_b128.shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [4]zml.Buffer = undefined;
        runner.run(io, .{ lb_bf16, lb_fp8, lsb_pq32, rb, rsb_b32, rsb_mx, rsb_b128 }, .{ &out_b[0], &out_b[1], &out_b[2], &out_b[3] }, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        try expectW8A16RowsClose(a, io, lhs_bf16, rhs_h, null, rs_b32, opts_b32, out_b[0], &sample_rows);
        try expectW8A16RowsClose(a, io, lhs_fp8, rhs_h, ls_pq32, rs_b32, opts_b32_pq, out_b[1], &sample_rows);
        try expectW8A16RowsClose(a, io, lhs_bf16, rhs_h, null, rs_mx, opts_mx, out_b[2], &sample_rows);
        try expectW8A16RowsClose(a, io, lhs_bf16, rhs_h, null, rs_b128, opts_b128, out_b[3], &sample_rows);
    }
}

fn expectW8A16SampledCellsClose(
    allocator: std.mem.Allocator,
    io: std.Io,
    lhs: zml.Slice,
    rhs: zml.Slice,
    rhs_scale: zml.Slice,
    opts: scaled_dot.W8A16ScaledDotOpts,
    actual: zml.Buffer,
    row_indices: []const usize,
    col_indices: []const usize,
) !void {
    const k = lhs.shape.dim(1);
    const n = rhs.shape.dim(0);
    const k_s_rhs = divCeil(k, opts.block_k);

    const actual_sl = try actual.toSliceAlloc(allocator, io);
    defer actual_sl.free(allocator);

    const lhs_rows_f64 = try allocator.alloc(f64, row_indices.len * @as(usize, @intCast(k)));
    defer allocator.free(lhs_rows_f64);
    for (row_indices, 0..) |mu, ri| {
        for (0..@intCast(k)) |ku| {
            const lv = readElemAsF64(lhs, mu * @as(usize, @intCast(k)) + ku);
            lhs_rows_f64[ri * @as(usize, @intCast(k)) + ku] = @floatCast(@as(f32, @floatCast(zml.floats.BFloat16.fromF32(@floatCast(lv)).toF32())));
        }
    }

    const exp_sl = try zml.Slice.alloc(allocator, Shape.init(.{ @as(i64, @intCast(row_indices.len)), @as(i64, @intCast(col_indices.len)) }, opts.out_dtype));
    defer exp_sl.free(allocator);
    const act_sl = try zml.Slice.alloc(allocator, exp_sl.shape);
    defer act_sl.free(allocator);

    for (col_indices, 0..) |nu, ci| {
        const ni: i64 = @intCast(nu);
        const ns_idx = @divFloor(ni, opts.block_n);
        const r_base = nu * @as(usize, @intCast(k));
        for (row_indices, 0..) |mu, ri| {
            const l_base = ri * @as(usize, @intCast(k));
            var acc: f64 = 0.0;
            for (0..@intCast(k)) |ku| {
                const ki: i64 = @intCast(ku);
                const ks_idx = @divFloor(ki, opts.block_k);
                const rs_val = readElemAsF64(rhs_scale, @intCast(ns_idx * k_s_rhs + ks_idx));
                const deq: f32 = @floatCast(readElemAsF64(rhs, r_base + ku) * rs_val);
                const rhs_bf16: f64 = @floatCast(zml.floats.BFloat16.fromF32(deq).toF32());
                acc += lhs_rows_f64[l_base + ku] * rhs_bf16;
            }
            const cell_idx = ri * col_indices.len + ci;
            writeF32ToSlice(&@constCast(&exp_sl).*, cell_idx, @floatCast(acc));
            const av = readElemAsF64(actual_sl, mu * @as(usize, @intCast(n)) + nu);
            writeF32ToSlice(&@constCast(&act_sl).*, cell_idx, @floatCast(av));
        }
    }

    var close_count: usize = 0;
    const total = row_indices.len * col_indices.len;
    for (0..total) |i| {
        const av = readElemAsF64(act_sl, i);
        const ev = readElemAsF64(exp_sl, i);
        try std.testing.expect(std.math.isFinite(av) and std.math.isFinite(ev));
        const scale = @max(@abs(av), @abs(ev));
        if (@abs(av - ev) <= 0.5 + 0.03 * scale) close_count += 1;
    }
    const frac = @as(f64, @floatFromInt(close_count)) / @as(f64, @floatFromInt(total));
    try std.testing.expect(frac >= 0.999);
}

test "TPU w8a16ScaledDot rhs_s_f32 > 4 MiB fallback (N=132096, K=4352) and batched fp8_block32" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Batched 3D (B=2, M=320, N=512, K=512, bm=128) fp8_block32 .f8e8m0 (covers canPredecodeRhsScale == true with batch > 1 & nBatch > 1)
    {
        const lhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 320, 512 }, .bf16), 3601, 1.0);
        defer lhs_3d.free(a);
        const rhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 512, 512 }, .f8e4m3fn), 3602, 1.0);
        defer rhs_3d.free(a);
        const rs_3d = try makePositiveScaleSlice(a, Shape.init(.{ 2, 16, 16 }, .f8e8m0), 3603, 0.25, 2.0);
        defer rs_3d.free(a);
        const opts_3d: scaled_dot.W8A16ScaledDotOpts = .{
            .block_n = 32,
            .block_k = 32,
            .out_dtype = .bf16,
            .tile_override = .{ .bm = 128, .bn = 512, .in_block_size = 512 },
        };

        var lb = try zml.Buffer.fromSlice(io, platform, lhs_3d);
        defer lb.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs_3d);
        defer rb.deinit();
        var rsb = try zml.Buffer.fromSlice(io, platform, rs_3d);
        defer rsb.deinit();

        const Local = struct {
            fn forward(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return scaled_dot.w8a16ScaledDot(x, w, null, s, opts_3d);
            }
        };
        const exe = try zml.module.compile(a, io, Local.forward, .{ Tensor.fromShape(lhs_3d.shape), Tensor.fromShape(rhs_3d.shape), Tensor.fromShape(rs_3d.shape) }, platform, .{});
        defer exe.deinit();
        var out_b = try exe.eval(a, io, .{ lb, rb, rsb });
        defer out_b.deinit();
        try expectW8A16Close(a, io, lhs_3d, rhs_3d, null, rs_3d, opts_3d, out_b);
    }

    // 2. rhs_s_f32 > 4 MiB fallback (N=132096, K=4352, block_n=32, block_k=32):
    //    n_s_pad = 4128, k_s_pad = 256 -> 4,227,072 bytes > 4 MiB (`load_rows = 32` .f8e8m0 & `load_rows = 16` .bf16).
    {
        const n: i64 = 132096;
        const k: i64 = 4352;
        const n_s: i64 = divCeil(n, 32); // 4128
        const k_s: i64 = divCeil(k, 32); // 136

        const lhs_dec = try makeQuantizedSlice(a, Shape.init(.{ 6, k }, .bf16), 3701, 0.5);
        defer lhs_dec.free(a);
        const lhs_pre = try makeQuantizedSlice(a, Shape.init(.{ 320, k }, .bf16), 3702, 0.5);
        defer lhs_pre.free(a);

        // Tile a [256, 4352] non-uniform FP8 pattern across N=132096 (516 * 256 = 132096) for fast host setup.
        const rhs_pat = try makeQuantizedSlice(a, Shape.init(.{ 256, k }, .f8e4m3fn), 3703, 1.0);
        defer rhs_pat.free(a);
        const rhs_h = try zml.Slice.alloc(a, Shape.init(.{ n, k }, .f8e4m3fn));
        defer rhs_h.free(a);
        const pat_bytes = rhs_pat.constData();
        const dst_bytes = rhs_h.items(u8);
        const tile_count: usize = @intCast(@divExact(n, 256));
        for (0..tile_count) |t| {
            @memcpy(dst_bytes[t * pat_bytes.len .. (t + 1) * pat_bytes.len], pat_bytes);
        }

        const rs_e8m0 = try makePositiveScaleSlice(a, Shape.init(.{ n_s, k_s }, .f8e8m0), 3704, 0.25, 2.0);
        defer rs_e8m0.free(a);
        const rs_bf16 = try makePositiveScaleSlice(a, Shape.init(.{ n_s, k_s }, .bf16), 3705, 0.25, 2.0);
        defer rs_bf16.free(a);

        var lb_dec = try zml.Buffer.fromSlice(io, platform, lhs_dec);
        defer lb_dec.deinit();
        var lb_pre = try zml.Buffer.fromSlice(io, platform, lhs_pre);
        defer lb_pre.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs_h);
        defer rb.deinit();
        var rsb_e8m0 = try zml.Buffer.fromSlice(io, platform, rs_e8m0);
        defer rsb_e8m0.deinit();
        var rsb_bf16 = try zml.Buffer.fromSlice(io, platform, rs_bf16);
        defer rsb_bf16.deinit();

        const opts_t2: scaled_dot.W8A16ScaledDotOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16 };
        const T2Fn = struct {
            fn forward(xd: Tensor, xp: Tensor, w: Tensor, se: Tensor, sb: Tensor) [3]Tensor {
                return .{
                    scaled_dot.w8a16ScaledDot(xd, w, null, se, opts_t2),
                    scaled_dot.w8a16ScaledDot(xp, w, null, se, opts_t2),
                    scaled_dot.w8a16ScaledDot(xd, w, null, sb, opts_t2),
                };
            }
        };
        const exe = try zml.module.compile(a, io, T2Fn.forward, .{
            Tensor.fromShape(lhs_dec.shape),
            Tensor.fromShape(lhs_pre.shape),
            Tensor.fromShape(rhs_h.shape),
            Tensor.fromShape(rs_e8m0.shape),
            Tensor.fromShape(rs_bf16.shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [3]zml.Buffer = undefined;
        runner.run(io, .{ lb_dec, lb_pre, rb, rsb_e8m0, rsb_bf16 }, .{ &out_b[0], &out_b[1], &out_b[2] }, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        // Sample columns covering all chunk_idx in {0,1,2,3} (n_s % 32 in {0,8,16,24}), multiple n_tiles, and tail N-1.
        const sample_cols = [_]usize{
            0,      19,     256,    275,    512,    531,   768,   787,
            1024,   2048,   4096,   16384,  32768,  65536, 98304, 131072,
            131328, 131584, 131840, 132064, 132095,
        };
        const dec_rows = [_]usize{ 0, 1, 2, 3, 4, 5 };
        const pre_rows = [_]usize{ 0, 1, 15, 64, 128, 255, 256, 319 };
        try expectW8A16SampledCellsClose(a, io, lhs_dec, rhs_h, rs_e8m0, opts_t2, out_b[0], &dec_rows, &sample_cols);
        try expectW8A16SampledCellsClose(a, io, lhs_pre, rhs_h, rs_e8m0, opts_t2, out_b[1], &pre_rows, &sample_cols);
        try expectW8A16SampledCellsClose(a, io, lhs_dec, rhs_h, rs_bf16, opts_t2, out_b[2], &dec_rows, &sample_cols);
    }
}

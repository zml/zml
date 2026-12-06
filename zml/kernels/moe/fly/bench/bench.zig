//! Head-to-head single-GPU benchmark: FlyDSL vs. Triton for `zml/kernels/moe`
//! kernels on exact Qwen4-35B-A3B-FP8 shapes.
//!
//! Passes `L` distinct weight buffers (`[L]Tensor`, total > 128 MB) into each
//! compiled executable so:
//!   1. Zero `wrapped_slice` copies are emitted by XLA.
//!   2. Host/PJRT dispatch overhead is amortized across `L` invocations.
//!   3. Weight reads miss the 64 MB L3 Infinity Cache, matching real LLM decode.
//!
//! Run on gfx1201:
//!   HIP_VISIBLE_DEVICES=0 bazel run --@zml//platforms:rocm=true //zml/kernels/moe/fly/bench:bench
const std = @import("std");

const zml = @import("zml");
const Tensor = zml.Tensor;
const Shape = zml.Shape;
const moe_api = @import("zml/kernels/moe/api");
const fly = @import("zml/kernels/moe/fly");
const triton = @import("zml/kernels/moe/triton");

pub const std_options: std.Options = .{ .log_level = .warn };

const Backend = enum { triton, fly };

fn fillRandomBf16(slice: zml.Slice, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice.items(zml.floats.BFloat16)) |*v| {
        v.* = .fromF32((rng.float(f32) * 2.0 - 1.0) * scale);
    }
}

fn fillRandomF32(slice: zml.Slice, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice.items(f32)) |*v| {
        v.* = lo + rng.float(f32) * (hi - lo);
    }
}

fn fillRandomFp8(slice: zml.Slice, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice.items(zml.floats.Float8E4M3FN)) |*v| {
        v.* = .fromF32((rng.float(f32) * 2.0 - 1.0) * scale);
    }
}

fn medianUs(samples: []u64) f64 {
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return @as(f64, @floatFromInt(samples[samples.len / 2])) / 1000.0;
}

fn deinitOut(comptime T: type, out: *T) void {
    if (T == zml.Buffer) {
        out.deinit();
    } else {
        for (out) |*b| b.deinit();
    }
}

fn timePair(
    io: std.Io,
    r_tri: anytype,
    r_fly: anytype,
    inputs: anytype,
    comptime OutType: type,
    warmup: usize,
    iters: usize,
    layers: usize,
) [2]f64 {
    var s_tri: [64]u64 = undefined;
    var s_fly: [64]u64 = undefined;
    const n = @min(iters, s_tri.len);
    for (0..warmup) |_| {
        var o1: OutType = undefined;
        r_tri.run(io, inputs, .{&o1}, .{ .wait = true });
        deinitOut(OutType, &o1);
        var o2: OutType = undefined;
        r_fly.run(io, inputs, .{&o2}, .{ .wait = true });
        deinitOut(OutType, &o2);
    }
    for (0..n) |i| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        var o1: OutType = undefined;
        r_tri.run(io, inputs, .{&o1}, .{ .wait = true });
        const t1 = std.Io.Timestamp.now(io, .awake);
        deinitOut(OutType, &o1);
        s_tri[i] = @as(u64, @intCast(t0.durationTo(t1).nanoseconds)) / layers;

        const t2 = std.Io.Timestamp.now(io, .awake);
        var o2: OutType = undefined;
        r_fly.run(io, inputs, .{&o2}, .{ .wait = true });
        const t3 = std.Io.Timestamp.now(io, .awake);
        deinitOut(OutType, &o2);
        s_fly[i] = @as(u64, @intCast(t2.durationTo(t3).nanoseconds)) / layers;
    }
    return .{ medianUs(s_tri[0..n]), medianUs(s_fly[0..n]) };
}

fn printRow(name: []const u8, bytes_per_call: usize, tri_us: f64, fly_us: f64) void {
    const tri_gb = @as(f64, @floatFromInt(bytes_per_call)) / (tri_us * 1e3);
    const fly_gb = @as(f64, @floatFromInt(bytes_per_call)) / (fly_us * 1e3);
    const speedup = tri_us / fly_us;
    std.debug.print(
        "{s:<34} | {d:7.2} us ({d:5.1} GB/s) | {d:7.2} us ({d:5.1} GB/s) | {d:5.2}x\n",
        .{ name, tri_us, tri_gb, fly_us, fly_gb, speedup },
    );
}

fn allocWeightRing(
    comptime L: usize,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    shape: Shape,
    seed: u64,
    scale: f32,
) ![L]zml.Buffer {
    var host = try zml.Slice.alloc(allocator, shape);
    defer host.free(allocator);
    var bufs: [L]zml.Buffer = undefined;
    for (0..L) |i| {
        fillRandomBf16(host, seed + i, scale);
        bufs[i] = try zml.Buffer.fromSlice(io, platform, host);
    }
    return bufs;
}

fn deinitWeightRing(comptime L: usize, bufs: *[L]zml.Buffer) void {
    for (bufs) |*b| b.deinit();
}

fn benchBf16Gemv(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    label: []const u8,
    comptime N: i64,
    comptime K: i64,
    comptime L: usize,
    comptime R: usize,
) !void {
    const sx = Shape.init(.{ .b = 1, .d = K }, .bf16);
    const sw = Shape.init(.{ .dout = N, .d = K }, .bf16);
    var hx = try zml.Slice.alloc(allocator, sx);
    defer hx.free(allocator);
    fillRandomBf16(hx, 101, 0.25);
    var bx = try zml.Buffer.fromSlice(io, platform, hx);
    defer bx.deinit();
    var bws = try allocWeightRing(L, allocator, io, platform, sw, 1000, 0.125);
    defer deinitWeightRing(L, &bws);

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(x: Tensor, ws: [L]Tensor) Tensor {
                    var cur_x = x;
                    var acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        var rep_acc: Tensor = undefined;
                        inline for (0..L) |i| {
                            const y = switch (backend) {
                                .triton => triton.bf16Gemv(cur_x, ws[i]),
                                .fly => fly.bf16Gemv(cur_x, ws[i]),
                            };
                            rep_acc = if (i == 0) y else rep_acc.add(y);
                        }
                        acc = if (rep == 0) rep_acc else acc.add(rep_acc);
                        if (rep + 1 < R) {
                            const delta = rep_acc.slice(.dout, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16).rename(.{ .dout = .d });
                            cur_x = x.add(delta.broad(x.shape()));
                        }
                    }
                    return acc;
                }
            };
        }
    }.run;

    var w_tensors: [L]Tensor = undefined;
    for (&w_tensors) |*t| t.* = Tensor.init(sw, .bf16);
    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sx, .bf16), w_tensors }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sx, .bf16), w_tensors }, .{});
    defer exe_fly.deinit();

    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    {
        var o_tri: zml.Buffer = undefined;
        var o_fly: zml.Buffer = undefined;
        r_tri.run(io, .{ bx, bws }, .{&o_tri}, .{ .wait = true });
        defer o_tri.deinit();
        r_fly.run(io, .{ bx, bws }, .{&o_fly}, .{ .wait = true });
        defer o_fly.deinit();
        try zml.testing.expectClose(io, o_tri, o_fly, .{ .absolute_tolerance = 5e-1, .relative_tolerance = 5e-2, .minimum_close_fraction = 0.99 });
    }

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bx, bws }, zml.Buffer, 3, 15, L * R);
    const bytes: usize = @intCast((N * K + K + N) * 2);
    printRow(label, bytes, tri_us, fly_us);
}

fn benchBf16GemvGated(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
) !void {
    const N: i64 = 2048;
    const K: i64 = 2048;
    const L: usize = 20; // 20 * 8MB = 160 MB > L3
    const R: usize = 16; // 320 calls (~5 ms)
    const sx = Shape.init(.{ .b = 1, .d = K }, .bf16);
    const sw = Shape.init(.{ .dout = N, .d = K }, .bf16);
    var hx = try zml.Slice.alloc(allocator, sx);
    defer hx.free(allocator);
    var hg = try zml.Slice.alloc(allocator, sx);
    defer hg.free(allocator);
    fillRandomBf16(hx, 201, 0.25);
    fillRandomBf16(hg, 202, 1.0);
    var bx = try zml.Buffer.fromSlice(io, platform, hx);
    defer bx.deinit();
    var bg = try zml.Buffer.fromSlice(io, platform, hg);
    defer bg.deinit();
    var bws = try allocWeightRing(L, allocator, io, platform, sw, 2000, 0.125);
    defer deinitWeightRing(L, &bws);

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(x: Tensor, gate: Tensor, ws: [L]Tensor) Tensor {
                    var cur_x = x;
                    var acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        var rep_acc: Tensor = undefined;
                        inline for (0..L) |i| {
                            const y = switch (backend) {
                                .triton => triton.kernels.Bf16GemvGated.Kernel.call(
                                    .{ .x_ptr = cur_x, .gate_ptr = gate, .w_ptr = ws[i] },
                                    .{ .out = Shape.init(.{ .b = 1, .dout = N }, .bf16) },
                                    .{
                                        .cfg = .{ .n = N, .k = K, .block_k = 2048, .out_dtype = .bf16 },
                                        .grid = .{ @intCast(N), 1, 1 },
                                        .num_warps = 4,
                                        .num_stages = 1,
                                    },
                                ).out,
                                .fly => fly.bf16GemvGated(cur_x, gate, ws[i]),
                            };
                            rep_acc = if (i == 0) y else rep_acc.add(y);
                        }
                        acc = if (rep == 0) rep_acc else acc.add(rep_acc);
                        if (rep + 1 < R) {
                            const delta = rep_acc.slice(.dout, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16).rename(.{ .dout = .d });
                            cur_x = x.add(delta.broad(x.shape()));
                        }
                    }
                    return acc;
                }
            };
        }
    }.run;

    var w_tensors: [L]Tensor = undefined;
    for (&w_tensors) |*t| t.* = Tensor.init(sw, .bf16);
    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sx, .bf16), Tensor.init(sx, .bf16), w_tensors }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sx, .bf16), Tensor.init(sx, .bf16), w_tensors }, .{});
    defer exe_fly.deinit();

    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bx, bg, bws }, zml.Buffer, 3, 15, L * R);
    const bytes: usize = @intCast((N * K + 2 * K + N) * 2);
    printRow("bf16_gemv_gated [2048x2048]", bytes, tri_us, fly_us);
}

fn benchHcDownInjectAct(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
) !void {
    const L: usize = 32; // 32 * 4.26MB = 136 MB > L3
    const R: usize = 20; // 640 calls (~5 ms)
    const sn = Shape.init(.{ .b = 1, .d = 8192 }, .bf16);
    const sw = Shape.init(.{ .dout = 260, .d = 8192 }, .bf16);
    var hn = try zml.Slice.alloc(allocator, sn);
    defer hn.free(allocator);
    fillRandomBf16(hn, 301, 0.25);
    var bn = try zml.Buffer.fromSlice(io, platform, hn);
    defer bn.deinit();
    var bws = try allocWeightRing(L, allocator, io, platform, sw, 3000, 0.0625);
    defer deinitWeightRing(L, &bws);

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(norm: Tensor, ws: [L]Tensor) [2]Tensor {
                    var cur_norm = norm;
                    var lr_acc: Tensor = undefined;
                    var inj_acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        var rep_lr: Tensor = undefined;
                        var rep_inj: Tensor = undefined;
                        inline for (0..L) |i| {
                            const lr, const inj = switch (backend) {
                                .triton => triton.hcDownInjectAct(cur_norm, ws[i], 256, 4, true),
                                .fly => fly.hcDownInjectAct(cur_norm, ws[i], 256, 4, true),
                            };
                            rep_lr = if (i == 0) lr else rep_lr.add(lr);
                            rep_inj = if (i == 0) inj else rep_inj.add(inj);
                        }
                        lr_acc = if (rep == 0) rep_lr else lr_acc.add(rep_lr);
                        inj_acc = if (rep == 0) rep_inj else inj_acc.add(rep_inj);
                        if (rep + 1 < R) {
                            const delta = rep_lr.slice(.rank, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16).rename(.{ .rank = .d });
                            cur_norm = norm.add(delta.broad(norm.shape()));
                        }
                    }
                    return .{ lr_acc, inj_acc };
                }
            };
        }
    }.run;

    var w_tensors: [L]Tensor = undefined;
    for (&w_tensors) |*t| t.* = Tensor.init(sw, .bf16);
    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sn, .bf16), w_tensors }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sn, .bf16), w_tensors }, .{});
    defer exe_fly.deinit();

    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bn, bws }, [2]zml.Buffer, 3, 15, L * R);
    const bytes: usize = (260 * 8192 + 8192 + 260) * 2;
    printRow("hc_down_inject_act [260x8192]", bytes, tri_us, fly_us);
}

fn benchHcUpGateMix(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
) !void {
    const L: usize = 32; // 32 * 4.19MB = 134 MB > L3
    const R: usize = 20; // 640 calls (~5 ms)
    const sl = Shape.init(.{ .b = 1, .rank = 256 }, .bf16);
    const sw = Shape.init(.{ .d = 8192, .rank = 256 }, .bf16);
    const sn = Shape.init(.{ .b = 1, .d = 8192 }, .bf16);
    var hl = try zml.Slice.alloc(allocator, sl);
    defer hl.free(allocator);
    var hn = try zml.Slice.alloc(allocator, sn);
    defer hn.free(allocator);
    fillRandomBf16(hl, 401, 0.5);
    fillRandomBf16(hn, 403, 0.5);
    var bl = try zml.Buffer.fromSlice(io, platform, hl);
    defer bl.deinit();
    var bn = try zml.Buffer.fromSlice(io, platform, hn);
    defer bn.deinit();
    var bws = try allocWeightRing(L, allocator, io, platform, sw, 4000, 0.25);
    defer deinitWeightRing(L, &bws);

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(lr: Tensor, ws: [L]Tensor, norm: Tensor) Tensor {
                    var cur_lr = lr;
                    var acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        var rep_acc: Tensor = undefined;
                        inline for (0..L) |i| {
                            const y = switch (backend) {
                                .triton => triton.hcUpGateMix(cur_lr, ws[i], norm, 4),
                                .fly => fly.hcUpGateMix(cur_lr, ws[i], norm, 4),
                            };
                            rep_acc = if (i == 0) y else rep_acc.add(y);
                        }
                        acc = if (rep == 0) rep_acc else acc.add(rep_acc);
                        if (rep + 1 < R) {
                            const delta = rep_acc.slice(.d, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16).rename(.{ .d = .rank });
                            cur_lr = lr.add(delta.broad(lr.shape()));
                        }
                    }
                    return acc;
                }
            };
        }
    }.run;

    var w_tensors: [L]Tensor = undefined;
    for (&w_tensors) |*t| t.* = Tensor.init(sw, .bf16);
    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sl, .bf16), w_tensors, Tensor.init(sn, .bf16) }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sl, .bf16), w_tensors, Tensor.init(sn, .bf16) }, .{});
    defer exe_fly.deinit();

    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bl, bws, bn }, zml.Buffer, 3, 15, L * R);
    const bytes: usize = (8192 * 256 + 256 + 8192 + 2048) * 2;
    printRow("hc_up_gate_mix [8192x256]", bytes, tri_us, fly_us);
}

fn benchHcCombineNorm(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
) !void {
    const L: usize = 512;
    const sr = Shape.init(.{ .b = 1, .d = 8192 }, .bf16);
    const sv = Shape.init(.{ .b = 1, .d = 2048 }, .bf16);
    const si = Shape.init(.{ .b = 1, .hc = 4 }, .bf16);
    const sw = Shape.init(.{ .d = 8192 }, .bf16);
    var hr = try zml.Slice.alloc(allocator, sr);
    defer hr.free(allocator);
    var hv = try zml.Slice.alloc(allocator, sv);
    defer hv.free(allocator);
    var hi = try zml.Slice.alloc(allocator, si);
    defer hi.free(allocator);
    var hw = try zml.Slice.alloc(allocator, sw);
    defer hw.free(allocator);
    fillRandomBf16(hr, 501, 0.5);
    fillRandomBf16(hv, 502, 0.5);
    fillRandomBf16(hi, 503, 1.0);
    fillRandomBf16(hw, 504, 0.25);
    var br = try zml.Buffer.fromSlice(io, platform, hr);
    defer br.deinit();
    var bv = try zml.Buffer.fromSlice(io, platform, hv);
    defer bv.deinit();
    var bi = try zml.Buffer.fromSlice(io, platform, hi);
    defer bi.deinit();
    var bw = try zml.Buffer.fromSlice(io, platform, hw);
    defer bw.deinit();

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(res: Tensor, val: Tensor, inj: Tensor, wt: Tensor) Tensor {
                    var cur = res;
                    for (0..L) |_| {
                        _, const norm = switch (backend) {
                            .triton => triton.hcCombineNorm(cur, val, inj, wt, 4, 1e-6),
                            .fly => fly.hcCombineNorm(cur, val, inj, wt, 4, 1e-6),
                        };
                        cur = norm;
                    }
                    return cur;
                }
            };
        }
    }.run;

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sr, .bf16), Tensor.init(sv, .bf16), Tensor.init(si, .bf16), Tensor.init(sw, .bf16) }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sr, .bf16), Tensor.init(sv, .bf16), Tensor.init(si, .bf16), Tensor.init(sw, .bf16) }, .{});
    defer exe_fly.deinit();

    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ br, bv, bi, bw }, zml.Buffer, 5, 25, L);
    const bytes: usize = (8192 * 4 + 2048) * 2;
    printRow("hc_combine_norm [1,8192]", bytes, tri_us, fly_us);
}

fn benchFusedRmsNormGated(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    label: []const u8,
    comptime B: i64,
    comptime L: usize,
) !void {
    const sx = Shape.init(.{ .b = B, .h = 16, .v = 128 }, .bf16);
    const sw = Shape.init(.{ .v = 128 }, .bf16);
    var hx = try zml.Slice.alloc(allocator, sx);
    defer hx.free(allocator);
    var hg = try zml.Slice.alloc(allocator, sx);
    defer hg.free(allocator);
    var hw = try zml.Slice.alloc(allocator, sw);
    defer hw.free(allocator);
    fillRandomBf16(hx, 601, 0.5);
    fillRandomBf16(hg, 602, 1.0);
    fillRandomBf16(hw, 603, 0.5);
    var bx = try zml.Buffer.fromSlice(io, platform, hx);
    defer bx.deinit();
    var bg = try zml.Buffer.fromSlice(io, platform, hg);
    defer bg.deinit();
    var bw = try zml.Buffer.fromSlice(io, platform, hw);
    defer bw.deinit();

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(x: Tensor, gate: Tensor, wt: Tensor) Tensor {
                    var cur = x;
                    for (0..L) |_| {
                        cur = switch (backend) {
                            .triton => triton.kernels.FusedRmsNormGated.Kernel.call(
                                .{ .x_ptr = cur, .gate_ptr = gate, .weight_ptr = wt },
                                .{ .out = cur.shape() },
                                .{
                                    .cfg = .{ .d = 128, .eps = 1e-6, .use_silu = true },
                                    .grid = .{ @intCast(B * 16), 1, 1 },
                                    .num_warps = 2,
                                    .num_stages = 1,
                                },
                            ).out,
                            .fly => fly.fusedRmsNormGatedLocal(cur, gate, wt, 1e-6, true),
                        };
                    }
                    return cur;
                }
            };
        }
    }.run;

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sx, .bf16), Tensor.init(sx, .bf16), Tensor.init(sw, .bf16) }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sx, .bf16), Tensor.init(sx, .bf16), Tensor.init(sw, .bf16) }, .{});
    defer exe_fly.deinit();

    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bx, bg, bw }, zml.Buffer, 5, 25, L);
    const bytes: usize = @intCast((B * 16 * 128 * 3 + 128) * 2);
    printRow(label, bytes, tri_us, fly_us);
}

fn benchRouterTopKSoftmax(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    label: []const u8,
    comptime B: i64,
    comptime L: usize,
) !void {
    const E: i64 = 256;
    const K: i64 = 8;
    const sl = Shape.init(.{ .t = B, .expert = E }, .f32);
    var hl = try zml.Slice.alloc(allocator, sl);
    defer hl.free(allocator);
    fillRandomF32(hl, 701, -4.0, 4.0);
    var bl = try zml.Buffer.fromSlice(io, platform, hl);
    defer bl.deinit();

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(logits: Tensor) [2]Tensor {
                    var cur = logits;
                    var sc_acc: Tensor = undefined;
                    var id_acc: Tensor = undefined;
                    inline for (0..L) |i| {
                        const sc, const ids = switch (backend) {
                            .triton => triton.routerTopKSoftmax(cur, K),
                            .fly => fly.routerTopKSoftmax(cur, K),
                        };
                        sc_acc = if (i == 0) sc else sc_acc.add(sc);
                        id_acc = if (i == 0) ids else id_acc.add(ids);
                        if (i + 1 < L) {
                            const delta = sc.slice(.topk, .{ .end = 1 }).scale(1e-6).rename(.{ .topk = .expert });
                            cur = logits.add(delta.broad(logits.shape()));
                        }
                    }
                    return .{ sc_acc, id_acc };
                }
            };
        }
    }.run;

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{Tensor.init(sl, .f32)}, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{Tensor.init(sl, .f32)}, .{});
    defer exe_fly.deinit();
    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{bl}, [2]zml.Buffer, 5, 25, L);
    const bytes: usize = @intCast(B * (E + 2 * K) * 4);
    printRow(label, bytes, tri_us, fly_us);
}

fn benchFusedRouterAndSharedGateUp(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
) !void {
    const K: i64 = 2048;
    const E: i64 = 256;
    const S_N: i64 = 512; // 2 * 256
    const L: usize = 48; // 48 * 3.15 MB = 151 MB > L3
    const R: usize = 16; // 768 calls (~5 ms)

    const sx = Shape.init(.{ .b = 1, .d = K }, .bf16);
    const srw = Shape.init(.{ .expert = E, .d = K }, .bf16);
    const ssw = Shape.init(.{ .dout = S_N, .d = K }, .bf16);
    const ssg = Shape.init(.{ .d = K }, .bf16);
    var hx = try zml.Slice.alloc(allocator, sx);
    defer hx.free(allocator);
    fillRandomBf16(hx, 801, 0.25);
    var bx = try zml.Buffer.fromSlice(io, platform, hx);
    defer bx.deinit();
    var brws = try allocWeightRing(L, allocator, io, platform, srw, 8100, 0.125);
    defer deinitWeightRing(L, &brws);
    var bsws = try allocWeightRing(L, allocator, io, platform, ssw, 8200, 0.125);
    defer deinitWeightRing(L, &bsws);
    var bsgs = try allocWeightRing(L, allocator, io, platform, ssg, 8300, 0.125);
    defer deinitWeightRing(L, &bsgs);

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(x: Tensor, rws: [L]Tensor, sws: [L]Tensor, sgs: [L]Tensor) [4]Tensor {
                    var cur_x = x;
                    var counter: ?Tensor = null;
                    var sc_acc: Tensor = undefined;
                    var id_acc: Tensor = undefined;
                    var sm_acc: Tensor = undefined;
                    var sg_acc: Tensor = undefined;
                    for (0..R) |rep| {
                        var rep_sc: Tensor = undefined;
                        var rep_id: Tensor = undefined;
                        var rep_sm: Tensor = undefined;
                        var rep_sg: Tensor = undefined;
                        for (0..L) |i| {
                            const scores, const ids, const shared_mid, const shared_gate = switch (backend) {
                                .triton => blk: {
                                    const res = triton.kernels.FusedRouterAndSharedGateUp.Kernel.call(
                                        .{ .x_ptr = cur_x, .w_router_ptr = rws[i], .w_gu_ptr = sws[i], .w_gate_ptr = sgs[i] },
                                        .{
                                            .router_logits = Shape.init(.{ .b = 1, .expert = E }, .f32),
                                            .shared_mid = Shape.init(.{ .b = 1, .mid = S_N / 2 }, .bf16),
                                            .shared_gate = Shape.init(.{ .b = 1 }, .f32),
                                        },
                                        .{
                                            .cfg = .{ .num_experts = E, .s_n_half = S_N / 2, .k = K, .block_k = 1024, .interleaved = false },
                                            .grid = .{ E + S_N / 2 + 1, 1, 1 },
                                            .num_warps = 2,
                                            .num_stages = 1,
                                        },
                                    );
                                    const sc, const id = triton.routerTopKSoftmax(res.router_logits, 8);
                                    break :blk .{ sc, id, res.shared_mid, res.shared_gate };
                                },
                                .fly => blk: {
                                    const res = fly.fusedRouterAndSharedGateUpTopKWithCounter(cur_x, rws[i], sws[i], sgs[i], 8, false, counter);
                                    counter = res.counter;
                                    break :blk .{ res.scores, res.ids, res.shared_mid, res.shared_gate };
                                },
                            };
                            rep_sc = if (i == 0) scores else rep_sc.add(scores);
                            rep_id = if (i == 0) ids else rep_id.add(ids);
                            rep_sm = if (i == 0) shared_mid else rep_sm.add(shared_mid);
                            rep_sg = if (i == 0) shared_gate else rep_sg.add(shared_gate);
                        }
                        sc_acc = if (rep == 0) rep_sc else sc_acc.add(rep_sc);
                        id_acc = if (rep == 0) rep_id else id_acc.add(rep_id);
                        sm_acc = if (rep == 0) rep_sm else sm_acc.add(rep_sm);
                        sg_acc = if (rep == 0) rep_sg else sg_acc.add(rep_sg);
                        if (rep + 1 < R) {
                            const delta = rep_sg.convert(.f32).scale(1e-6).convert(.bf16).broad(x.shape());
                            cur_x = x.add(delta);
                        }
                    }
                    return .{ sc_acc, id_acc, sm_acc, sg_acc };
                }
            };
        }
    }.run;

    var rw_t: [L]Tensor = undefined;
    var sw_t: [L]Tensor = undefined;
    var sg_t: [L]Tensor = undefined;
    for (&rw_t) |*t| t.* = Tensor.init(srw, .bf16);
    for (&sw_t) |*t| t.* = Tensor.init(ssw, .bf16);
    for (&sg_t) |*t| t.* = Tensor.init(ssg, .bf16);

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sx, .bf16), rw_t, sw_t, sg_t }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sx, .bf16), rw_t, sw_t, sg_t }, .{});
    defer exe_fly.deinit();
    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    {
        var o_tri: [4]zml.Buffer = undefined;
        var o_fly: [4]zml.Buffer = undefined;
        r_tri.run(io, .{ bx, brws, bsws, bsgs }, .{&o_tri}, .{ .wait = true });
        defer for (&o_tri) |*o| o.deinit();
        r_fly.run(io, .{ bx, brws, bsws, bsgs }, .{&o_fly}, .{ .wait = true });
        defer for (&o_fly) |*o| o.deinit();
        try zml.testing.expectClose(io, o_tri[0], o_fly[0], .{ .absolute_tolerance = 1e-1, .relative_tolerance = 5e-2, .minimum_close_fraction = 0.99 });
        try zml.testing.expectClose(io, o_tri[2], o_fly[2], .{ .absolute_tolerance = 5e-1, .relative_tolerance = 5e-2, .minimum_close_fraction = 0.99 });
        try zml.testing.expectClose(io, o_tri[3], o_fly[3], .{ .absolute_tolerance = 1e-1, .relative_tolerance = 5e-2, .minimum_close_fraction = 0.99 });
    }

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bx, brws, bsws, bsgs }, [4]zml.Buffer, 3, 15, L * R);
    const bytes: usize = @intCast(((E + S_N + 1) * K + K + E * 2 + S_N / 2) * 2);
    printRow("router_shared_gu+topk [769x2048]", bytes, tri_us, fly_us);
}

fn benchFusedMoeGemvGateUp(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
) !void {
    const E: i64 = 256;
    const N_GU: i64 = 512;
    const K: i64 = 2048;
    const TOP_K: i64 = 8;
    const L: usize = 32; // 32 * 8 experts = all 256 experts = 256 MB cold GDDR6!
    const R: usize = 16; // 512 calls (~8 ms)

    const sx = Shape.init(.{ .t = 1, .d = K }, .bf16);
    const sw = Shape.init(.{ .expert = E, .dout = N_GU, .d = K }, .f8e4m3fn);
    const sws = Shape.init(.{ .expert = E, .sn = N_GU / 128, .sk = K / 128 }, .f32);
    const sids = Shape.init(.{ .t = 1, .topk = TOP_K }, .i32);

    var hx = try zml.Slice.alloc(allocator, sx);
    defer hx.free(allocator);
    var hw = try zml.Slice.alloc(allocator, sw);
    defer hw.free(allocator);
    var hws = try zml.Slice.alloc(allocator, sws);
    defer hws.free(allocator);
    fillRandomBf16(hx, 901, 0.25);
    fillRandomFp8(hw, 902, 1.0);
    fillRandomF32(hws, 903, 0.05, 0.15);

    var bx = try zml.Buffer.fromSlice(io, platform, hx);
    defer bx.deinit();
    var bw = try zml.Buffer.fromSlice(io, platform, hw);
    defer bw.deinit();
    var bws = try zml.Buffer.fromSlice(io, platform, hws);
    defer bws.deinit();

    var bids: [L]zml.Buffer = undefined;
    var hids = try zml.Slice.alloc(allocator, sids);
    defer hids.free(allocator);
    for (0..L) |i| {
        for (hids.items(i32), 0..) |*id, k| id.* = @intCast((i * @as(usize, @intCast(TOP_K)) + k) % @as(usize, @intCast(E)));
        bids[i] = try zml.Buffer.fromSlice(io, platform, hids);
    }
    defer deinitWeightRing(L, &bids);

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(x: Tensor, w: Tensor, ws: Tensor, ids_arr: [L]Tensor) Tensor {
                    var cur_x = x;
                    var acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        var rep_acc: Tensor = undefined;
                        inline for (0..L) |i| {
                            const y = switch (backend) {
                                .triton => triton.kernels.FusedMoeGemvGateUpSwiglu.Kernel.call(
                                    .{ .x_ptr = cur_x, .w_ptr = w, .ws_ptr = ws, .topk_ids_ptr = ids_arr[i] },
                                    .{ .out = Shape.init(.{ .token = 1, .topk = TOP_K, .mid = N_GU / 2 }, .bf16) },
                                    .{
                                        .cfg = .{
                                            .n_half = N_GU / 2,
                                            .k = K,
                                            .top_k = TOP_K,
                                            .block_n = 1,
                                            .block_k = 512,
                                            .weight_dtype = .f8e4m3fn,
                                            .scale_dtype = .f32,
                                            .activation = .{ .swiglu = .{} },
                                        },
                                        .grid = .{ N_GU / 2, TOP_K, 1 },
                                        .num_warps = 1,
                                        .num_stages = 1,
                                    },
                                ).out,
                                .fly => fly.fusedMoeGemvGateUpSwigluLocal(cur_x, w, ws, ids_arr[i]),
                            };
                            rep_acc = if (i == 0) y else rep_acc.add(y);
                        }
                        acc = if (rep == 0) rep_acc else acc.add(rep_acc);
                        if (rep + 1 < R) {
                            const delta = rep_acc.slice(.topk, .{ .end = 1 }).slice(.mid, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16).reshape(.{ .t = 1, .d = 1 });
                            cur_x = x.add(delta.broad(x.shape()));
                        }
                    }
                    return acc;
                }
            };
        }
    }.run;

    var ids_t: [L]Tensor = undefined;
    for (&ids_t) |*t| t.* = Tensor.init(sids, .i32);

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{ Tensor.init(sx, .bf16), Tensor.init(sw, .f8e4m3fn), Tensor.init(sws, .f32), ids_t }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{ Tensor.init(sx, .bf16), Tensor.init(sw, .f8e4m3fn), Tensor.init(sws, .f32), ids_t }, .{});
    defer exe_fly.deinit();
    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bx, bw, bws, bids }, zml.Buffer, 3, 15, L * R);
    const bytes: usize = @intCast(TOP_K * N_GU * K + K * 2 + TOP_K * (N_GU / 2) * 2);
    printRow("moe_gemv_gate_up_swiglu [8x512x2K]", bytes, tri_us, fly_us);
}

fn benchFusedMoeAndSharedDownCombine(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
) !void {
    const E: i64 = 256;
    const K_IN: i64 = 256;
    const N_OUT: i64 = 2048;
    const TOP_K: i64 = 8;
    const L: usize = 32; // 32 * 8 experts = all 256 experts = 128 MB cold GDDR6!
    const R: usize = 20; // 640 calls (~7 ms)

    const smid = Shape.init(.{ .t = 1, .topk = TOP_K, .d = K_IN }, .bf16);
    const sw = Shape.init(.{ .expert = E, .dout = N_OUT, .d = K_IN }, .f8e4m3fn);
    const sws = Shape.init(.{ .expert = E, .sn = N_OUT / 128, .sk = K_IN / 128 }, .f32);
    const sids = Shape.init(.{ .t = 1, .topk = TOP_K }, .i32);
    const srw = Shape.init(.{ .t = 1, .topk = TOP_K }, .f32);
    const ssm = Shape.init(.{ .t = 1, .d = K_IN }, .bf16);
    const ssw = Shape.init(.{ .dout = N_OUT, .d = K_IN }, .bf16);
    const ssg = Shape.init(.{ .t = 1 }, .bf16);

    var hmid = try zml.Slice.alloc(allocator, smid);
    defer hmid.free(allocator);
    var hw = try zml.Slice.alloc(allocator, sw);
    defer hw.free(allocator);
    var hws = try zml.Slice.alloc(allocator, sws);
    defer hws.free(allocator);
    var hrw = try zml.Slice.alloc(allocator, srw);
    defer hrw.free(allocator);
    var hsm = try zml.Slice.alloc(allocator, ssm);
    defer hsm.free(allocator);
    var hsw = try zml.Slice.alloc(allocator, ssw);
    defer hsw.free(allocator);
    var hsg = try zml.Slice.alloc(allocator, ssg);
    defer hsg.free(allocator);
    fillRandomBf16(hmid, 1001, 0.25);
    fillRandomFp8(hw, 1002, 1.0);
    fillRandomF32(hws, 1003, 0.05, 0.15);
    fillRandomF32(hrw, 1004, 0.05, 0.25);
    fillRandomBf16(hsm, 1005, 0.25);
    fillRandomBf16(hsw, 1006, 0.125);
    fillRandomBf16(hsg, 1007, 0.5);

    var bmid = try zml.Buffer.fromSlice(io, platform, hmid);
    defer bmid.deinit();
    var bw = try zml.Buffer.fromSlice(io, platform, hw);
    defer bw.deinit();
    var bws = try zml.Buffer.fromSlice(io, platform, hws);
    defer bws.deinit();
    var brw = try zml.Buffer.fromSlice(io, platform, hrw);
    defer brw.deinit();
    var bsm = try zml.Buffer.fromSlice(io, platform, hsm);
    defer bsm.deinit();
    var bsw = try zml.Buffer.fromSlice(io, platform, hsw);
    defer bsw.deinit();
    var bsg = try zml.Buffer.fromSlice(io, platform, hsg);
    defer bsg.deinit();

    var bids: [L]zml.Buffer = undefined;
    var hids = try zml.Slice.alloc(allocator, sids);
    defer hids.free(allocator);
    for (0..L) |i| {
        for (hids.items(i32), 0..) |*id, k| id.* = @intCast((i * @as(usize, @intCast(TOP_K)) + k) % @as(usize, @intCast(E)));
        bids[i] = try zml.Buffer.fromSlice(io, platform, hids);
    }
    defer deinitWeightRing(L, &bids);

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(mid: Tensor, w: Tensor, ws: Tensor, ids_arr: [L]Tensor, rw: Tensor, sm: Tensor, sw_t: Tensor, sg: Tensor) Tensor {
                    var cur_mid = mid;
                    var acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        var rep_acc: Tensor = undefined;
                        inline for (0..L) |i| {
                            const y = switch (backend) {
                                .triton => triton.kernels.FusedMoeAndSharedDownCombine.Kernel.call(
                                    .{
                                        .mid_ptr = cur_mid,
                                        .w_ptr = w,
                                        .ws_ptr = ws,
                                        .topk_ids_ptr = ids_arr[i],
                                        .rw_ptr = rw,
                                        .s_mid_ptr = sm,
                                        .s_w_ptr = sw_t,
                                        .s_gate_ptr = sg,
                                    },
                                    .{ .out = Shape.init(.{ .b = 1, .d = N_OUT }, .bf16) },
                                    .{
                                        .cfg = .{
                                            .n_out = N_OUT,
                                            .k_in = K_IN,
                                            .s_k_in = K_IN,
                                            .top_k = TOP_K,
                                            .block_n = 8,
                                            .weight_dtype = .f8e4m3fn,
                                            .scale_dtype = .f32,
                                            .routing_weight_dtype = .f32,
                                        },
                                        .grid = .{ N_OUT / 8, 1, 1 },
                                        .num_warps = 2,
                                        .num_stages = 1,
                                    },
                                ).out,
                                .fly => fly.fusedMoeAndSharedDownCombineLocal(cur_mid, w, ws, ids_arr[i], rw, sm, sw_t, sg),
                            };
                            rep_acc = if (i == 0) y else rep_acc.add(y);
                        }
                        acc = if (rep == 0) rep_acc else acc.add(rep_acc);
                        if (rep + 1 < R) {
                            const delta = rep_acc.slice(.d, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16).reshape(.{ .t = 1, .topk = 1, .d = 1 });
                            cur_mid = mid.add(delta.broad(mid.shape()));
                        }
                    }
                    return acc;
                }
            };
        }
    }.run;

    var ids_t: [L]Tensor = undefined;
    for (&ids_t) |*t| t.* = Tensor.init(sids, .i32);

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{
        Tensor.init(smid, .bf16),
        Tensor.init(sw, .f8e4m3fn),
        Tensor.init(sws, .f32),
        ids_t,
        Tensor.init(srw, .f32),
        Tensor.init(ssm, .bf16),
        Tensor.init(ssw, .bf16),
        Tensor.init(ssg, .bf16),
    }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{
        Tensor.init(smid, .bf16),
        Tensor.init(sw, .f8e4m3fn),
        Tensor.init(sws, .f32),
        ids_t,
        Tensor.init(srw, .f32),
        Tensor.init(ssm, .bf16),
        Tensor.init(ssw, .bf16),
        Tensor.init(ssg, .bf16),
    }, .{});
    defer exe_fly.deinit();
    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bmid, bw, bws, bids, brw, bsm, bsw, bsg }, zml.Buffer, 3, 15, L * R);
    const bytes: usize = @intCast(TOP_K * N_OUT * K_IN + N_OUT * K_IN * 2 + (TOP_K * K_IN + K_IN + N_OUT) * 2);
    printRow("moe_shared_down_combine [8x2Kx256]", bytes, tri_us, fly_us);
}

fn benchPrefillFusedExperts(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    label: []const u8,
    comptime T: i64,
    comptime R: usize,
) !void {
    const E: i64 = 256;
    const K: i64 = 2048;
    const N_GU: i64 = 512;
    const N_DN: i64 = 2048;
    const TOP_K: i64 = 8;

    const sx = Shape.init(.{ .t = T, .d = K }, .bf16);
    const sids = Shape.init(.{ .t = T, .topk = TOP_K }, .i32);
    const srw = Shape.init(.{ .t = T, .topk = TOP_K }, .f32);
    const swgu = Shape.init(.{ .expert = E, .dout = N_GU, .d = K }, .f8e4m3fn);
    const ssgu = Shape.init(.{ .expert = E, .sn = N_GU / 128, .sk = K / 128 }, .f32);
    const swdn = Shape.init(.{ .expert = E, .dout = N_DN, .mid = N_GU / 2 }, .f8e4m3fn);
    const ssdn = Shape.init(.{ .expert = E, .sn = N_DN / 128, .sk = (N_GU / 2) / 128 }, .f32);

    var hx = try zml.Slice.alloc(allocator, sx);
    defer hx.free(allocator);
    var hids = try zml.Slice.alloc(allocator, sids);
    defer hids.free(allocator);
    var hrw = try zml.Slice.alloc(allocator, srw);
    defer hrw.free(allocator);
    var hwgu = try zml.Slice.alloc(allocator, swgu);
    defer hwgu.free(allocator);
    var hsgu = try zml.Slice.alloc(allocator, ssgu);
    defer hsgu.free(allocator);
    var hwdn = try zml.Slice.alloc(allocator, swdn);
    defer hwdn.free(allocator);
    var hsdn = try zml.Slice.alloc(allocator, ssdn);
    defer hsdn.free(allocator);

    fillRandomBf16(hx, 1101, 0.25);
    // Uniform-ish realistic routing across all 256 experts (each expert gets ~32 tokens at T=1024).
    var prng = std.Random.DefaultPrng.init(1102);
    const rng = prng.random();
    for (hids.items(i32)) |*id| id.* = @intCast(rng.uintLessThan(u32, @intCast(E)));
    fillRandomF32(hrw, 1103, 0.05, 0.25);
    fillRandomFp8(hwgu, 1104, 1.0);
    fillRandomF32(hsgu, 1105, 0.05, 0.15);
    fillRandomFp8(hwdn, 1106, 1.0);
    fillRandomF32(hsdn, 1107, 0.05, 0.15);

    var bx = try zml.Buffer.fromSlice(io, platform, hx);
    defer bx.deinit();
    var bids = try zml.Buffer.fromSlice(io, platform, hids);
    defer bids.deinit();
    var brw = try zml.Buffer.fromSlice(io, platform, hrw);
    defer brw.deinit();
    var bwgu = try zml.Buffer.fromSlice(io, platform, hwgu);
    defer bwgu.deinit();
    var bsgu = try zml.Buffer.fromSlice(io, platform, hsgu);
    defer bsgu.deinit();
    var bwdn = try zml.Buffer.fromSlice(io, platform, hwdn);
    defer bwdn.deinit();
    var bsdn = try zml.Buffer.fromSlice(io, platform, hsdn);
    defer bsdn.deinit();

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(x: Tensor, ids: Tensor, rw: Tensor, w_gu: Tensor, s_gu: Tensor, w_dn: Tensor, s_dn: Tensor) Tensor {
                    const gu_lin: zml.nn.Linear = .{ .weight = w_gu, .tag = Shape.toTag(.d), .quantization = .{ .scheme = .fp8_block128, .scales = s_gu } };
                    const dn_lin: zml.nn.Linear = .{ .weight = w_dn, .tag = Shape.toTag(.mid), .quantization = .{ .scheme = .fp8_block128, .scales = s_dn } };
                    const routing: moe_api.LocalRouting = .{
                        .ids = ids,
                        .weights = rw,
                        .global_num_experts = E,
                        .local_num_experts = E,
                    };
                    const opts: moe_api.Options = .{ .activation = .{ .swiglu = .{} }, .quantize_input = false, .routing_weight_placement = .after_down };
                    var cur_x = x;
                    var acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        const y = switch (backend) {
                            .triton => triton.fusedExperts(cur_x, routing, gu_lin, dn_lin, opts),
                            .fly => fly.fusedExperts(cur_x, routing, gu_lin, dn_lin, opts),
                        };
                        acc = if (rep == 0) y else acc.add(y);
                        if (rep + 1 < R) {
                            const delta = y.slice(.t, .{ .end = 1 }).slice(.d, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16);
                            cur_x = x.add(delta.broad(x.shape()));
                        }
                    }
                    return acc;
                }
            };
        }
    }.run;

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{
        Tensor.init(sx, .bf16),
        Tensor.init(sids, .i32),
        Tensor.init(srw, .f32),
        Tensor.init(swgu, .f8e4m3fn),
        Tensor.init(ssgu, .f32),
        Tensor.init(swdn, .f8e4m3fn),
        Tensor.init(ssdn, .f32),
    }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{
        Tensor.init(sx, .bf16),
        Tensor.init(sids, .i32),
        Tensor.init(srw, .f32),
        Tensor.init(swgu, .f8e4m3fn),
        Tensor.init(ssgu, .f32),
        Tensor.init(swdn, .f8e4m3fn),
        Tensor.init(ssdn, .f32),
    }, .{});
    defer exe_fly.deinit();
    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bx, bids, brw, bwgu, bsgu, bwdn, bsdn }, zml.Buffer, 3, 11, R);
    // Weight bytes (256 MB gate_up + 128 MB down) + activation bytes
    const bytes: usize = @intCast(E * (N_GU * K + N_DN * (N_GU / 2)) + T * K * 4);
    printRow(label, bytes, tri_us, fly_us);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var run_p1 = true;
    var run_p2 = true;
    var router_only = false;
    var args_it = try std.process.Args.Iterator.initAllocator(init.minimal.args, allocator);
    defer args_it.deinit();
    _ = args_it.next();
    while (args_it.next()) |arg| {
        if (std.mem.eql(u8, arg, "--phase1")) {
            run_p1 = true;
            run_p2 = false;
        } else if (std.mem.eql(u8, arg, "--phase2")) {
            run_p1 = false;
            run_p2 = true;
        } else if (std.mem.eql(u8, arg, "--router-only")) {
            run_p1 = false;
            run_p2 = false;
            router_only = true;
        }
    }

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    if (router_only) {
        try benchFusedRouterAndSharedGateUp(allocator, io, platform);
        return;
    }

    if (run_p1) {
        std.debug.print("\n=== Phase 1 Benchmark: FlyDSL vs. Triton (zml/kernels/moe, cold GDDR6, zero copy) ===\n", .{});
        std.debug.print("{s:<34} | {s:<21} | {s:<21} | {s}\n", .{ "Kernel / Shape", "Triton", "FlyDSL", "Speedup" });
        std.debug.print("{s:-<34}-+-{s:-<21}-+-{s:-<21}-+-{s:-<7}\n", .{ "", "", "", "" });

        try benchBf16Gemv(allocator, io, platform, "bf16_gemv [6176x2048] (in_proj)", 6176, 2048, 8, 24);
        try benchBf16Gemv(allocator, io, platform, "bf16_gemv [4608x2048] (qkv_proj)", 4608, 2048, 10, 24);
        try benchBf16Gemv(allocator, io, platform, "bf16_gemv [2048x2048] (o_proj)", 2048, 2048, 20, 20);
        try benchBf16Gemv(allocator, io, platform, "bf16_gemv [640x2048] (qk_proj)", 640, 2048, 48, 16);
        try benchBf16GemvGated(allocator, io, platform);
        try benchHcDownInjectAct(allocator, io, platform);
        try benchHcUpGateMix(allocator, io, platform);
        try benchHcCombineNorm(allocator, io, platform);
        try benchFusedRmsNormGated(allocator, io, platform, "fused_rms_norm_gated [1,16,128]", 1, 512);
        try benchFusedRmsNormGated(allocator, io, platform, "fused_rms_norm_gated [1024,16,128]", 1024, 128);
    }

    if (run_p2) {
        std.debug.print("\n=== Phase 2 Benchmark: FlyDSL vs. Triton (MoE Decode, Router, FP8 Block-128 Prefill) ===\n", .{});
        std.debug.print("{s:<34} | {s:<21} | {s:<21} | {s}\n", .{ "Kernel / Shape", "Triton", "FlyDSL", "Speedup" });
        std.debug.print("{s:-<34}-+-{s:-<21}-+-{s:-<21}-+-{s:-<7}\n", .{ "", "", "", "" });

        try benchRouterTopKSoftmax(allocator, io, platform, "router_topk_softmax [1,256]", 1, 512);
        try benchRouterTopKSoftmax(allocator, io, platform, "router_topk_softmax [1024,256]", 1024, 128);
        try benchFusedRouterAndSharedGateUp(allocator, io, platform);
        try benchFusedMoeGemvGateUp(allocator, io, platform);
        try benchFusedMoeAndSharedDownCombine(allocator, io, platform);
        try benchPrefillFusedExperts(allocator, io, platform, "prefill_fp8_moe [T=256,E=256]", 256, 8);
        try benchPrefillFusedExperts(allocator, io, platform, "prefill_fp8_moe [T=1024,E=256]", 1024, 8);
    }
}

//! Head-to-head single-GPU benchmark: FlyDSL vs. Triton for Sparse Paged Attention
//! on exact Qwen4-35B-A3B-FP8 shapes (`hkv=1, hg=8, hd=256, topk=2051`).
//!
//! Run on gfx1201:
//!   HIP_VISIBLE_DEVICES=0 bazel run --@zml//platforms:rocm=true //zml/kernels/paged_attention/fly/bench:bench
const std = @import("std");

const zml = @import("zml");
const Shape = zml.Shape;
const Tensor = zml.Tensor;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const fly_pa = @import("zml/kernels/paged_attention/fly");
const tri_pa = @import("zml/kernels/paged_attention/triton");

pub const std_options: std.Options = .{ .log_level = .warn };

const Backend = enum { triton, fly };

fn fillBf16(slice: zml.Slice, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice.items(zml.floats.BFloat16)) |*v| v.* = .fromF32((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn medianUs(samples: []u64) f64 {
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    return @as(f64, @floatFromInt(samples[samples.len / 2])) / 1000.0;
}

fn timePair(io: std.Io, r_tri: anytype, r_fly: anytype, inputs: anytype, warmup: usize, iters: usize, calls: usize) [2]f64 {
    var s_tri: [64]u64 = undefined;
    var s_fly: [64]u64 = undefined;
    const n = @min(iters, s_tri.len);
    for (0..warmup) |_| {
        var o1: zml.Buffer = undefined;
        r_tri.run(io, inputs, .{&o1}, .{ .wait = true });
        o1.deinit();
        var o2: zml.Buffer = undefined;
        r_fly.run(io, inputs, .{&o2}, .{ .wait = true });
        o2.deinit();
    }
    for (0..n) |i| {
        const t0 = std.Io.Timestamp.now(io, .awake);
        var o1: zml.Buffer = undefined;
        r_tri.run(io, inputs, .{&o1}, .{ .wait = true });
        const t1 = std.Io.Timestamp.now(io, .awake);
        o1.deinit();
        s_tri[i] = @as(u64, @intCast(t0.durationTo(t1).nanoseconds)) / calls;

        const t2 = std.Io.Timestamp.now(io, .awake);
        var o2: zml.Buffer = undefined;
        r_fly.run(io, inputs, .{&o2}, .{ .wait = true });
        const t3 = std.Io.Timestamp.now(io, .awake);
        o2.deinit();
        s_fly[i] = @as(u64, @intCast(t2.durationTo(t3).nanoseconds)) / calls;
    }
    return .{ medianUs(s_tri[0..n]), medianUs(s_fly[0..n]) };
}

fn printRow(name: []const u8, tri_us: f64, fly_us: f64) void {
    std.debug.print("{s:<42} | {d:8.2} us | {d:8.2} us | {d:5.2}x\n", .{ name, tri_us, fly_us, tri_us / fly_us });
}

fn benchCase(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    label: []const u8,
    comptime B: i64,
    comptime TOPK: i64,
    comptime SEQ_LEN: i32,
    comptime IS_PREFILL: bool,
    comptime R: usize,
) !void {
    const HKV: i64 = 1;
    const HG: i64 = 8;
    const HD: i64 = 256;
    const PAGE_SIZE: i64 = 16;
    const NUM_PAGES: i64 = 512; // 8192 KV slots = 8 MB KV cache
    const MAX_PAGES: i64 = 512;

    const sq = Shape.init(.{ .b = B, .hkv = HKV, .hg = HG, .hd = HD }, .bf16);
    const sk = Shape.init(.{ .page = NUM_PAGES, .k_chunk = PAGE_SIZE, .hkv = HKV, .hd = HD }, .bf16);
    const si = Shape.init(.{ .b = B, .topk = TOPK }, .i32);
    const sbt = Shape.init(.{ .b = 1, .p = MAX_PAGES }, .i32);
    const ssl = Shape.init(.{ .b = 1 }, .i32);
    const sqsl = Shape.init(.{ .b = 2 }, .i32);

    var hq = try zml.Slice.alloc(allocator, sq);
    defer hq.free(allocator);
    var hk = try zml.Slice.alloc(allocator, sk);
    defer hk.free(allocator);
    var hv = try zml.Slice.alloc(allocator, sk);
    defer hv.free(allocator);
    var hi = try zml.Slice.alloc(allocator, si);
    defer hi.free(allocator);
    var hbt = try zml.Slice.alloc(allocator, sbt);
    defer hbt.free(allocator);

    fillBf16(hq, 11, 0.5);
    fillBf16(hk, 12, 0.5);
    fillBf16(hv, 13, 0.5);
    for (hbt.items(i32), 0..) |*p, i| p.* = @intCast((i * 13 + 7) % @as(usize, @intCast(NUM_PAGES)));

    var prng = std.Random.DefaultPrng.init(14);
    const rng = prng.random();
    const valid_k: usize = @min(@as(usize, @intCast(TOPK)), @as(usize, @intCast(SEQ_LEN)));
    for (0..@intCast(B)) |qi| {
        for (0..@intCast(TOPK)) |ki| {
            hi.items(i32)[qi * @as(usize, @intCast(TOPK)) + ki] = if (ki < valid_k)
                @intCast(rng.uintLessThan(u32, @intCast(SEQ_LEN)))
            else
                -1;
        }
    }
    const sl_v = [_]i32{SEQ_LEN};
    const qsl_v = [_]i32{ 0, @intCast(B) };

    var bq = try zml.Buffer.fromSlice(io, platform, hq);
    defer bq.deinit();
    var bk = try zml.Buffer.fromSlice(io, platform, hk);
    defer bk.deinit();
    var bv = try zml.Buffer.fromSlice(io, platform, hv);
    defer bv.deinit();
    var bi = try zml.Buffer.fromSlice(io, platform, hi);
    defer bi.deinit();
    var bbt = try zml.Buffer.fromSlice(io, platform, hbt);
    defer bbt.deinit();
    var bsl = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(ssl, std.mem.sliceAsBytes(&sl_v)));
    defer bsl.deinit();
    var bqsl = try zml.Buffer.fromSlice(io, platform, zml.Slice.init(sqsl, std.mem.sliceAsBytes(&qsl_v)));
    defer bqsl.deinit();

    const makeMod = struct {
        fn run(comptime backend: Backend) type {
            return struct {
                pub fn forward(q: Tensor, kc: Tensor, vc: Tensor, idx: Tensor, bt: Tensor, sl: Tensor, qsl: Tensor) Tensor {
                    const p: tri_pa.paged.Parameters = .{
                        .block_table = bt,
                        .seq_lens = sl,
                        .query_start_len = qsl,
                        .options_ = .{ .batch_size = 1, .max_num_pages = MAX_PAGES, .max_seqlen_q = B, .is_prefill = IS_PREFILL },
                    };
                    const opts: AttentionOptions = .{ .mask = .{ .indices = idx } };
                    var cur_q = q;
                    var acc: Tensor = undefined;
                    inline for (0..R) |rep| {
                        const y = switch (backend) {
                            .triton => tri_pa.paged.pagedSparseAttention(p, cur_q, kc, vc, opts),
                            .fly => fly_pa.paged.pagedSparseAttention(p, cur_q, kc, vc, opts),
                        };
                        acc = if (rep == 0) y else acc.add(y);
                        if (rep + 1 < R) {
                            const delta = y.slice(.b, .{ .end = 1 }).slice(.hkv, .{ .end = 1 }).slice(.hg, .{ .end = 1 }).slice(.hd, .{ .end = 1 }).convert(.f32).scale(1e-6).convert(.bf16);
                            cur_q = q.add(delta.broad(q.shape()));
                        }
                    }
                    return acc;
                }
            };
        }
    }.run;

    var exe_tri = try platform.compileFn(allocator, io, makeMod(.triton).forward, .{
        Tensor.init(sq, .bf16), Tensor.init(sk, .bf16), Tensor.init(sk, .bf16),  Tensor.init(si, .i32),
        Tensor.init(sbt, .i32), Tensor.init(ssl, .i32), Tensor.init(sqsl, .i32),
    }, .{});
    defer exe_tri.deinit();
    var exe_fly = try platform.compileFn(allocator, io, makeMod(.fly).forward, .{
        Tensor.init(sq, .bf16), Tensor.init(sk, .bf16), Tensor.init(sk, .bf16),  Tensor.init(si, .i32),
        Tensor.init(sbt, .i32), Tensor.init(ssl, .i32), Tensor.init(sqsl, .i32),
    }, .{});
    defer exe_fly.deinit();

    var r_tri = try exe_tri.runner(allocator);
    defer r_tri.deinit(allocator);
    var r_fly = try exe_fly.runner(allocator);
    defer r_fly.deinit(allocator);

    const tri_us, const fly_us = timePair(io, &r_tri, &r_fly, .{ bq, bk, bv, bi, bbt, bsl, bqsl }, 3, 15, R);
    printRow(label, tri_us, fly_us);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    std.debug.print("\n=== Phase 5 Benchmark: FlyDSL vs. Triton (Sparse Paged Attention, Qwen4 hkv=1, hg=8, hd=256) ===\n", .{});
    std.debug.print("{s:<42} | {s:<11} | {s:<11} | {s}\n", .{ "Kernel / Shape", "Triton", "FlyDSL", "Speedup" });
    std.debug.print("{s:-<42}-+-{s:-<11}-+-{s:-<11}-+-{s:-<7}\n", .{ "", "", "", "" });

    try benchCase(allocator, io, platform, "sparse_attn_3d decode [B=1, topk=2051, S=1K]", 1, 2051, 1024, false, 128);
    try benchCase(allocator, io, platform, "sparse_attn_3d decode [B=1, topk=2051, S=4K]", 1, 2051, 4096, false, 128);
    try benchCase(allocator, io, platform, "sparse_attn_2d prefill [B=256, topk=2051, S=1K]", 256, 2051, 1024, true, 12);
    try benchCase(allocator, io, platform, "sparse_attn_2d prefill [B=1024, topk=2051, S=2K]", 1024, 2051, 2048, true, 4);
}

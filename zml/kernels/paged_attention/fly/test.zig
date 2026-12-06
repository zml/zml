//! On-device numerical parity tests comparing FlyDSL vs. Triton Sparse Paged
//! Attention (`2D` prefill, `3D` split-KV decode + reduce, sinks, empty tiles)
//! on ROCm (`gfx1201`).
const std = @import("std");

const zml = @import("zml");
const Shape = zml.Shape;
const Tensor = zml.Tensor;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const fly_pa = @import("zml/kernels/paged_attention/fly");
const tri_pa = @import("zml/kernels/paged_attention/triton");

fn fillBf16(slice: zml.Slice, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice.items(zml.floats.BFloat16)) |*v| v.* = .fromF32((rng.float(f32) * 2.0 - 1.0) * scale);
}

fn fillF32(slice: zml.Slice, seed: u64, lo: f32, hi: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice.items(f32)) |*v| v.* = lo + rng.float(f32) * (hi - lo);
}

test "FlyDSL sparse paged attention 2D (prefill) and 3D (decode) match Triton on gfx1201" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    if (platform.target != .rocm) return error.SkipZigTest;

    const HKV: i64 = 1;
    const HG: i64 = 8;
    const HD: i64 = 256;
    const PAGE_SIZE: i64 = 16;
    const NUM_PAGES: i64 = 64;
    const MAX_PAGES: i64 = 64;
    const TOPK: i64 = 259; // non-power-of-two tail like Qwen4's 2051

    // 1. Prefill 2D (`B = 64`, 2 sequences, causal sparse indices with -1 padding)
    {
        const B: i64 = 64;
        const SEQS: i64 = 2;

        const Mod = struct {
            fn forward(q: Tensor, kc: Tensor, vc: Tensor, idx: Tensor, bt: Tensor, sl: Tensor, qsl: Tensor) [2]Tensor {
                const p: tri_pa.paged.Parameters = .{
                    .block_table = bt,
                    .seq_lens = sl,
                    .query_start_len = qsl,
                    .options_ = .{ .batch_size = SEQS, .max_num_pages = MAX_PAGES, .max_seqlen_q = B, .is_prefill = true },
                };
                const opts: AttentionOptions = .{ .mask = .{ .indices = idx } };
                return .{
                    tri_pa.paged.pagedSparseAttention(p, q, kc, vc, opts),
                    fly_pa.paged.pagedSparseAttention(p, q, kc, vc, opts),
                };
            }
        };

        const sq = Shape.init(.{ .b = B, .hkv = HKV, .hg = HG, .hd = HD }, .bf16);
        const sk = Shape.init(.{ .page = NUM_PAGES, .k_chunk = PAGE_SIZE, .hkv = HKV, .hd = HD }, .bf16);
        const si = Shape.init(.{ .b = B, .topk = TOPK }, .i32);
        const sbt = Shape.init(.{ .b = SEQS, .p = MAX_PAGES }, .i32);
        const ssl = Shape.init(.{ .b = SEQS }, .i32);
        const sqsl = Shape.init(.{ .b = SEQS + 1 }, .i32);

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

        fillBf16(hq, 101, 0.5);
        fillBf16(hk, 102, 0.5);
        fillBf16(hv, 103, 0.5);
        for (hbt.items(i32), 0..) |*p, i| p.* = @intCast((i * 7 + 3) % @as(usize, @intCast(NUM_PAGES)));

        var prng = std.Random.DefaultPrng.init(104);
        const rng = prng.random();
        for (0..@intCast(B)) |q_i| {
            const vis: usize = if (q_i < 40) 200 else 300;
            const n_valid: usize = if (q_i == 0) 0 else if (q_i < 10) 12 else @min(@as(usize, @intCast(TOPK)), vis);
            for (0..@intCast(TOPK)) |k_i| {
                hi.items(i32)[q_i * @as(usize, @intCast(TOPK)) + k_i] = if (k_i < n_valid) @intCast(rng.uintLessThan(u32, @intCast(vis))) else -1;
            }
        }
        const sl_v = [_]i32{ 200, 300 };
        const qsl_v = [_]i32{ 0, 40, @intCast(B) };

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

        var exe = try platform.compileFn(allocator, io, Mod.forward, .{
            Tensor.init(sq, .bf16),
            Tensor.init(sk, .bf16),
            Tensor.init(sk, .bf16),
            Tensor.init(si, .i32),
            Tensor.init(sbt, .i32),
            Tensor.init(ssl, .i32),
            Tensor.init(sqsl, .i32),
        }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [2]zml.Buffer = undefined;
        runner.run(io, .{ bq, bk, bv, bi, bbt, bsl, bqsl }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();

        try zml.testing.expectClose(io, outs[0], outs[1], .{ .absolute_tolerance = 1.5e-2, .relative_tolerance = 1.5e-2, .minimum_close_fraction = 0.999 });
    }

    // 2. Decode 3D split-KV + reduce (with sinks AND without sinks, B=1, TOPK=515)
    {
        const B: i64 = 1;
        const D_TOPK: i64 = 515;

        const Mod = struct {
            fn forward(q: Tensor, kc: Tensor, vc: Tensor, idx: Tensor, bt: Tensor, sl: Tensor, qsl: Tensor, sink: Tensor) [4]Tensor {
                const p: tri_pa.paged.Parameters = .{
                    .block_table = bt,
                    .seq_lens = sl,
                    .query_start_len = qsl,
                    .options_ = .{ .batch_size = 1, .max_num_pages = MAX_PAGES, .max_seqlen_q = 1, .is_prefill = false },
                };
                const opts_nosink: AttentionOptions = .{ .mask = .{ .indices = idx } };
                const opts_sink: AttentionOptions = .{ .mask = .{ .indices = idx }, .sink = sink };
                return .{
                    tri_pa.paged.pagedSparseAttention(p, q, kc, vc, opts_nosink),
                    fly_pa.paged.pagedSparseAttention(p, q, kc, vc, opts_nosink),
                    tri_pa.paged.pagedSparseAttention(p, q, kc, vc, opts_sink),
                    fly_pa.paged.pagedSparseAttention(p, q, kc, vc, opts_sink),
                };
            }
        };

        const sq = Shape.init(.{ .b = B, .hkv = HKV, .hg = HG, .hd = HD }, .bf16);
        const sk = Shape.init(.{ .page = NUM_PAGES, .k_chunk = PAGE_SIZE, .hkv = HKV, .hd = HD }, .bf16);
        const si = Shape.init(.{ .b = B, .topk = D_TOPK }, .i32);
        const sbt = Shape.init(.{ .b = 1, .p = MAX_PAGES }, .i32);
        const ssl = Shape.init(.{ .b = 1 }, .i32);
        const sqsl = Shape.init(.{ .b = 2 }, .i32);
        const ssink = Shape.init(.{ .h = HKV * HG }, .f32);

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
        var hsink = try zml.Slice.alloc(allocator, ssink);
        defer hsink.free(allocator);

        fillBf16(hq, 201, 0.5);
        fillBf16(hk, 202, 0.5);
        fillBf16(hv, 203, 0.5);
        fillF32(hsink, 204, -1.0, 2.0);
        for (hbt.items(i32), 0..) |*p, i| p.* = @intCast((i * 11 + 5) % @as(usize, @intCast(NUM_PAGES)));
        for (hi.items(i32), 0..) |*ix, i| ix.* = if (i < 350) @intCast(i * 2) else -1; // leaves trailing segments empty!
        const sl_v = [_]i32{800};
        const qsl_v = [_]i32{ 0, 1 };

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
        var bsink = try zml.Buffer.fromSlice(io, platform, hsink);
        defer bsink.deinit();

        var exe = try platform.compileFn(allocator, io, Mod.forward, .{
            Tensor.init(sq, .bf16),
            Tensor.init(sk, .bf16),
            Tensor.init(sk, .bf16),
            Tensor.init(si, .i32),
            Tensor.init(sbt, .i32),
            Tensor.init(ssl, .i32),
            Tensor.init(sqsl, .i32),
            Tensor.init(ssink, .f32),
        }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var outs: [4]zml.Buffer = undefined;
        runner.run(io, .{ bq, bk, bv, bi, bbt, bsl, bqsl, bsink }, .{&outs}, .{ .wait = true });
        defer for (&outs) |*o| o.deinit();

        try zml.testing.expectClose(io, outs[0], outs[1], .{ .absolute_tolerance = 1.5e-2, .relative_tolerance = 1.5e-2, .minimum_close_fraction = 0.999 });
        try zml.testing.expectClose(io, outs[2], outs[3], .{ .absolute_tolerance = 1.5e-2, .relative_tolerance = 1.5e-2, .minimum_close_fraction = 0.999 });
    }
}

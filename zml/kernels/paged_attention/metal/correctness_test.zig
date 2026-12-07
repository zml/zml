//! Checks the Metal paged attention kernels against a host oracle, with the
//! sliding windows, sinks and relative biases the stablehlo reference of the
//! shared paged attention test ignores.

const std = @import("std");

const zml = @import("zml/core");
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const metal = @import("zml/kernels/paged_attention/metal");

const max_blocks: usize = 8;
const num_pages: usize = 64;
const bias_extent: usize = 16;

const Case = struct {
    batch_size: usize,
    q_per_seq: usize = 1,
    /// Sequences with tokens, the rest are padding; all of them when null.
    active_seqs: ?usize = null,
    hkv: usize = 2,
    hg: usize,
    hd: usize,
    dt: zml.DataType = .bf16,
    causal: bool = true,
    sliding_window: ?u32 = null,
    with_sinks: bool = false,
    with_rel_bias: bool = false,
    page_size: usize = 16,
};

const cases = [_]Case{
    // One token per sequence: paged_decode_gqa, and fa_vec_paged for bf16 with one query head per KV head.
    .{ .batch_size = 1, .hg = 8, .hd = 128 },
    .{ .batch_size = 4, .hg = 8, .hd = 256, .sliding_window = 48, .with_sinks = true },
    .{ .batch_size = 16, .active_seqs = 14, .hg = 8, .hd = 256, .with_sinks = true, .with_rel_bias = true },
    .{ .batch_size = 16, .hg = 8, .hd = 512 },
    .{ .batch_size = 16, .hkv = 4, .hg = 4, .hd = 128, .dt = .f16, .sliding_window = 32 },
    .{ .batch_size = 4, .hkv = 4, .hg = 1, .hd = 128 },
    // A 32-position chunk that crosses a page boundary.
    .{ .batch_size = 16, .hg = 1, .hd = 64, .page_size = 48 },
    // Prefill across head dims 32 to 512, causal or not, with window, sinks, rel_bias, f16.
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 32 },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 64, .dt = .f16, .sliding_window = 32, .with_sinks = true },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 8, .hd = 128, .causal = false, .sliding_window = 32, .with_sinks = true, .with_rel_bias = true },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 256 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 512, .sliding_window = 48, .with_sinks = true },
    // A few query tokens per sequence, including hd=256 (bq=32) and non-16 page size.
    .{ .batch_size = 4, .q_per_seq = 8, .active_seqs = 3, .hg = 4, .hd = 128 },
    .{ .batch_size = 4, .q_per_seq = 8, .active_seqs = 3, .hg = 4, .hd = 256 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 128, .page_size = 12 },
};

/// The host copies of one run's inputs and output.
const Host = struct {
    q: zml.Slice,
    k_cache: zml.Slice,
    v_cache: zml.Slice,
    out: zml.Slice,
    block_table: []const i32,
    seq_lens: []const i32,
    cu_q: []const i32,
    sinks: ?[]const f32,
    rel_bias: ?[]const f32,
};

fn readElem(slice: zml.Slice, idx: usize) f64 {
    return switch (slice.shape.dtype()) {
        .bf16 => slice.items(zml.floats.BFloat16)[idx].toF32(),
        .f16 => @floatCast(slice.items(f16)[idx]),
        else => unreachable,
    };
}

fn check(allocator: std.mem.Allocator, c: Case, h: Host) !void {
    const total_q: usize = @intCast(h.q.shape.dim(.b));
    const nh = c.hkv * c.hg;
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(c.hd)));
    const num_seqs = h.seq_lens.len;
    const total_real: usize = @intCast(h.cu_q[num_seqs]);

    // Padding rows are zeroed.
    for (total_real * nh * c.hd..total_q * nh * c.hd) |i| {
        try std.testing.expectEqual(@as(f64, 0.0), readElem(h.out, i));
    }

    var max_kv: usize = 1;
    for (h.seq_lens) |sl| max_kv = @max(max_kv, @as(usize, @intCast(sl)));
    const scores = try allocator.alloc(f64, max_kv);
    defer allocator.free(scores);

    for (0..num_seqs) |s| {
        const q_start: usize = @intCast(h.cu_q[s]);
        const q_len = @as(usize, @intCast(h.cu_q[s + 1])) - q_start;
        const sl: usize = @intCast(h.seq_lens[s]);
        if (q_len == 0) continue;
        const ctx_len = sl - q_len;

        for (0..q_len) |qi| {
            const tok = q_start + qi;
            const q_abs: i64 = @intCast(ctx_len + qi);
            const kv_hi: usize = if (c.causal) @min(sl, @as(usize, @intCast(q_abs + 1))) else sl;
            const kv_lo: usize = if (c.sliding_window) |w| @intCast(@max(0, q_abs + 1 - @as(i64, w))) else 0;

            for (0..c.hkv) |kvh| {
                for (0..c.hg) |g| {
                    const head = kvh * c.hg + g;
                    const row = tok * nh + head;
                    var max_s: f64 = if (h.sinks) |snk| snk[head] else -std.math.inf(f64);
                    for (kv_lo..kv_hi) |kj| {
                        const page: usize = @intCast(h.block_table[s * max_blocks + kj / c.page_size]);
                        const kv_row = (page * c.page_size + kj % c.page_size) * c.hkv + kvh;
                        var dot: f64 = 0;
                        for (0..c.hd) |d| dot += readElem(h.q, row * c.hd + d) * readElem(h.k_cache, kv_row * c.hd + d);
                        var sc = dot * scale;
                        if (h.rel_bias) |rb| {
                            const dist = q_abs - @as(i64, @intCast(kj));
                            if (dist >= 0 and dist < bias_extent) sc += rb[row * bias_extent + @as(usize, @intCast(dist))];
                        }
                        scores[kj] = sc;
                        max_s = @max(max_s, sc);
                    }

                    var sum_p: f64 = if (h.sinks) |snk| @exp(@as(f64, snk[head]) - max_s) else 0.0;
                    for (kv_lo..kv_hi) |kj| {
                        scores[kj] = @exp(scores[kj] - max_s);
                        sum_p += scores[kj];
                    }
                    for (0..c.hd) |d| {
                        var acc: f64 = 0;
                        for (kv_lo..kv_hi) |kj| {
                            const page: usize = @intCast(h.block_table[s * max_blocks + kj / c.page_size]);
                            const kv_row = (page * c.page_size + kj % c.page_size) * c.hkv + kvh;
                            acc += scores[kj] * readElem(h.v_cache, kv_row * c.hd + d);
                        }
                        const expected: f64 = if (sum_p > 0.0) acc / sum_p else 0.0;
                        try std.testing.expectApproxEqAbs(expected, readElem(h.out, row * c.hd + d), 2.5e-2 + 2.5e-2 * @abs(expected));
                    }
                }
            }
        }
    }
}

fn randomBuffer(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, shape: zml.Shape, rand: std.Random) !zml.Buffer {
    const s = try zml.Slice.alloc(allocator, shape);
    defer s.free(allocator);
    switch (shape.dtype()) {
        .bf16 => for (s.items(zml.floats.BFloat16)) |*v| {
            v.* = .fromF32(rand.float(f32) * 2.0 - 1.0);
        },
        .f16 => for (s.items(f16)) |*v| {
            v.* = @floatCast(rand.float(f32) * 2.0 - 1.0);
        },
        .f32 => for (s.items(f32)) |*v| {
            v.* = rand.float(f32) * 2.0 - 1.0;
        },
        else => unreachable,
    }
    return zml.Buffer.fromSlice(io, platform, s);
}

test "metal paged attention: decode and prefill with sinks, window, rel_bias, f16" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, zml.testing.tpMesh() };

    for (cases, 0..) |c, ci| {
        const total_q = c.batch_size * c.q_per_seq;
        const nh = c.hkv * c.hg;

        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.dt);
        const kv_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.dt);
        const sink_shape: zml.Shape = .init(.{ .h = nh }, .f32);
        const bias_shape: zml.Shape = .init(.{ .b = total_q, .h = nh, .distance = bias_extent }, .bf16);

        var prng: std.Random.DefaultPrng = .init(9001 + ci);
        const rand = prng.random();

        var q_d = try randomBuffer(allocator, io, platform, q_shape, rand);
        defer q_d.deinit();
        var kc_d = try randomBuffer(allocator, io, platform, kv_shape, rand);
        defer kc_d.deinit();
        var vc_d = try randomBuffer(allocator, io, platform, kv_shape, rand);
        defer vc_d.deinit();

        const block_table = try allocator.alloc(i32, c.batch_size * max_blocks);
        defer allocator.free(block_table);
        const seq_lens = try allocator.alloc(i32, c.batch_size);
        defer allocator.free(seq_lens);
        const cu_q = try allocator.alloc(i32, c.batch_size + 1);
        defer allocator.free(cu_q);

        cu_q[0] = 0;
        for (0..c.batch_size) |s| {
            for (0..max_blocks) |blk| block_table[s * max_blocks + blk] = @intCast((s * 7 + blk * 3 + ci) % num_pages);
            if (s < (c.active_seqs orelse c.batch_size)) {
                const extra = (s * 13 + 7) % (max_blocks * c.page_size - c.q_per_seq);
                seq_lens[s] = @intCast(c.q_per_seq + extra);
                cu_q[s + 1] = cu_q[s] + @as(i32, @intCast(c.q_per_seq));
            } else {
                seq_lens[s] = 0;
                cu_q[s + 1] = cu_q[s];
            }
        }

        const params: metal.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = max_blocks,
            .max_seqlen_q = c.q_per_seq,
            .is_prefill = c.q_per_seq > 1,
        });
        var params_d: zml.Bufferized(metal.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(block_table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(cu_q)),
        };
        defer zml.Buffer.deinitAll(metal.Parameters, &params_d);

        var sink_d = if (c.with_sinks) try randomBuffer(allocator, io, platform, sink_shape, rand) else null;
        defer if (sink_d) |*b| b.deinit();
        var bias_d = if (c.with_rel_bias) try randomBuffer(allocator, io, platform, bias_shape, rand) else null;
        defer if (bias_d) |*b| b.deinit();

        const attn_opts: AttentionOptions = .{
            .mask = .{ .standard = .{ .causal = c.causal, .sliding_window = c.sliding_window } },
            .sink = if (c.with_sinks) zml.Tensor.fromShape(sink_shape) else null,
            .rel_bias = if (c.with_rel_bias) zml.Tensor.fromShape(bias_shape) else null,
        };
        const opts_d: zml.Bufferized(AttentionOptions) = .{ .mask = .{ .standard = {} }, .sink = sink_d, .rel_bias = bias_d };

        const exe = try platform.compileFn(
            allocator,
            io,
            metal.pagedAttention,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
            .{ .program_name = "metal_paged_oracle", .meshes = meshes },
        );
        defer exe.deinit();

        var out_d = try exe.eval(allocator, io, .{ params_d, q_d, kc_d, vc_d, opts_d });
        defer out_d.deinit();

        const q_h = try q_d.toSliceAlloc(allocator, io);
        defer q_h.free(allocator);
        const kc_h = try kc_d.toSliceAlloc(allocator, io);
        defer kc_h.free(allocator);
        const vc_h = try vc_d.toSliceAlloc(allocator, io);
        defer vc_h.free(allocator);
        const out_h = try out_d.toSliceAlloc(allocator, io);
        defer out_h.free(allocator);

        const sink_h = if (sink_d) |sd| try sd.toSliceAlloc(allocator, io) else null;
        defer if (sink_h) |s| s.free(allocator);
        var bias_f32: ?[]f32 = null;
        defer if (bias_f32) |b| allocator.free(b);
        if (bias_d) |bd| {
            const bh = try bd.toSliceAlloc(allocator, io);
            defer bh.free(allocator);
            const bf = try allocator.alloc(f32, bh.items(zml.floats.BFloat16).len);
            for (bh.items(zml.floats.BFloat16), bf) |x, *y| y.* = x.toF32();
            bias_f32 = bf;
        }

        try check(allocator, c, .{
            .q = q_h,
            .k_cache = kc_h,
            .v_cache = vc_h,
            .out = out_h,
            .block_table = block_table,
            .seq_lens = seq_lens,
            .cu_q = cu_q,
            .sinks = if (sink_h) |sh| sh.items(f32) else null,
            .rel_bias = bias_f32,
        });
    }
}

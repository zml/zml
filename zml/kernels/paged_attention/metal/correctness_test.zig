//! Checks the Metal paged attention kernels against the StableHLO reference
//! for all causal standard-mask configurations supported by StableHLO.

const std = @import("std");

const zml = @import("zml/core");
const metal = @import("zml/kernels/paged_attention/metal");
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const stablehlo = @import("zml/kernels/paged_attention/stablehlo");

const max_blocks: usize = 8;
const num_pages: usize = 64;

const Case = struct {
    batch_size: usize,
    q_per_seq: usize = 1,
    /// Total query rows when padded past `batch_size * q_per_seq`.
    total_q: ?usize = null,
    /// Sequences with tokens, the rest are padding; all of them when null.
    active_seqs: ?usize = null,
    hkv: usize = 2,
    hg: usize,
    hd: usize,
    dt: zml.DataType = .bf16,
    page_size: usize = 16,
    blocks: usize = max_blocks,
};

const cases = [_]Case{
    // Decode: paged_decode_gqa, and fa_vec_paged for bf16 with one query head per KV head.
    .{ .batch_size = 1, .hg = 8, .hd = 128 },
    .{ .batch_size = 16, .active_seqs = 14, .hg = 8, .hd = 256 },
    .{ .batch_size = 16, .hg = 8, .hd = 512 },
    .{ .batch_size = 16, .hkv = 4, .hg = 4, .hd = 128, .dt = .f16 },
    .{ .batch_size = 4, .hkv = 4, .hg = 1, .hd = 128 },
    // Padded decode-only step (`total_q > batch_size`) stays on the decode kernels.
    .{ .batch_size = 4, .total_q = 8, .hg = 4, .hd = 128 },
    .{ .batch_size = 4, .total_q = 8, .hg = 1, .hd = 128 },
    // A 32-position chunk crossing a page boundary (keep max seq_len <= 192 so StableHLO's bf16 mask iota stays exact).
    .{ .batch_size = 16, .hg = 1, .hd = 64, .page_size = 48, .blocks = 4 },
    // Prefill across head dims 32 to 512 in bf16 and f16.
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 32 },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 64, .dt = .f16 },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 8, .hd = 128 },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 256 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 512 },
    // Short prefill (incl. hd=256 bq=32) and non-16 page size.
    .{ .batch_size = 4, .q_per_seq = 8, .active_seqs = 3, .hg = 4, .hd = 128 },
    .{ .batch_size = 4, .q_per_seq = 8, .active_seqs = 3, .hg = 4, .hd = 256 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 128, .page_size = 12 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 128, .page_size = 32 },
};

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
        else => unreachable,
    }
    return zml.Buffer.fromSlice(io, platform, s);
}

test "metal paged attention matches stablehlo reference" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, zml.testing.tpMesh() };

    for (cases, 0..) |c, ci| {
        const total_q = c.total_q orelse c.batch_size * c.q_per_seq;
        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.dt);
        const kv_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.dt);

        var prng: std.Random.DefaultPrng = .init(9001 + ci);
        const rand = prng.random();

        var q_d = try randomBuffer(allocator, io, platform, q_shape, rand);
        defer q_d.deinit();
        var kc_d = try randomBuffer(allocator, io, platform, kv_shape, rand);
        defer kc_d.deinit();
        var vc_d = try randomBuffer(allocator, io, platform, kv_shape, rand);
        defer vc_d.deinit();

        const block_table = try allocator.alloc(i32, c.batch_size * c.blocks);
        defer allocator.free(block_table);
        const seq_lens = try allocator.alloc(i32, c.batch_size);
        defer allocator.free(seq_lens);
        const cu_q = try allocator.alloc(i32, c.batch_size + 1);
        defer allocator.free(cu_q);

        cu_q[0] = 0;
        for (0..c.batch_size) |s| {
            for (0..c.blocks) |blk| block_table[s * c.blocks + blk] = @intCast((s * 7 + blk * 3 + ci) % num_pages);
            if (s < (c.active_seqs orelse c.batch_size)) {
                const extra = (s * 13 + 7) % (c.blocks * c.page_size - c.q_per_seq);
                seq_lens[s] = @intCast(c.q_per_seq + extra);
                cu_q[s + 1] = cu_q[s] + @as(i32, @intCast(c.q_per_seq));
            } else {
                seq_lens[s] = 0;
                cu_q[s + 1] = cu_q[s];
            }
        }

        const params: metal.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = c.blocks,
            .max_seqlen_q = c.q_per_seq,
            .is_prefill = c.q_per_seq > 1,
        });
        const ref_params: stablehlo.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = c.blocks,
            .max_seqlen_q = c.q_per_seq,
            .is_prefill = c.q_per_seq > 1,
        });
        var params_d: zml.Bufferized(metal.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(block_table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(cu_q)),
        };
        defer zml.Buffer.deinitAll(metal.Parameters, &params_d);
        const ref_params_d: zml.Bufferized(stablehlo.Parameters) = .{
            .block_table = params_d.block_table,
            .seq_lens = params_d.seq_lens,
            .query_start_len = params_d.query_start_len,
        };

        const attn_opts: AttentionOptions = .{ .mask = .{ .standard = .{ .causal = true } } };
        const opts_d: zml.Bufferized(AttentionOptions) = .{ .mask = .{ .standard = {} }, .sink = null, .rel_bias = null };

        const ref_exe = try platform.compileFn(
            allocator,
            io,
            stablehlo.pagedAttention,
            .{ ref_params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
            .{ .program_name = "stablehlo_paged_ref", .meshes = meshes },
        );
        defer ref_exe.deinit();
        var ref_d = try ref_exe.eval(allocator, io, .{ ref_params_d, q_d, kc_d, vc_d, opts_d });
        defer ref_d.deinit();
        const ref_h = try ref_d.toSliceAlloc(allocator, io);
        defer ref_h.free(allocator);

        const exe = try platform.compileFn(
            allocator,
            io,
            metal.pagedAttention,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
            .{ .program_name = "metal_paged_test", .meshes = meshes },
        );
        defer exe.deinit();
        var out_d = try exe.eval(allocator, io, .{ params_d, q_d, kc_d, vc_d, opts_d });
        defer out_d.deinit();
        const out_h = try out_d.toSliceAlloc(allocator, io);
        defer out_h.free(allocator);

        try zml.testing.expectClose(io, ref_h, out_h, .{
            .absolute_tolerance = 2.5e-2,
            .relative_tolerance = 2.5e-2,
            .epsilon_relative = 1e-3,
            .minimum_close_fraction = 0.99,
        });
    }
}

test "metal paged attention handles non-finite relative biases" {
    try checkMaskedAttention(false);
}

test "metal paged attention handles non-finite sinks" {
    try checkMaskedAttention(true);
}

fn checkMaskedAttention(with_sinks: bool) !void {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const batch_size = 2;
    const hd = 32;
    const page_size = 16;
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, zml.testing.tpMesh() };

    // Vector and GQA decode with one or multiple splits, and tiled prefill.
    for ([_]struct { q: usize, hg: usize, pages: usize }{
        .{ .q = 1, .hg = 1, .pages = 1 },
        .{ .q = 1, .hg = 1, .pages = 4 },
        .{ .q = 1, .hg = 2, .pages = 1 },
        .{ .q = 1, .hg = 2, .pages = 4 },
        .{ .q = 2, .hg = 2, .pages = 4 },
    }) |c| {
        const total_q = batch_size * c.q;
        const seq_len = c.pages * page_size;
        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = 1, .hg = c.hg, .hd = hd }, .bf16);
        const kv_shape: zml.Shape = .init(.{ .page = c.pages, .k_chunk = page_size, .hkv = 1, .hd = hd }, .bf16);
        const bias_shape: zml.Shape = .init(.{ .b = total_q, .h = c.hg, .distance = seq_len }, .bf16);
        const sink_shape: zml.Shape = .init(.{ .b = total_q, .h = c.hg }, .f32);

        const q: [batch_size * 2 * 2 * hd]bf16 = @splat(.fromF32(0));
        const k: [4 * page_size * hd]bf16 = @splat(.fromF32(0));
        var v: [k.len]bf16 = undefined;
        for (&v, 0..) |*x, i| x.* = .fromF32(if ((i / hd) % 2 == 0) -1 else 1);
        var q_d = try zml.Buffer.fromBytes(io, platform, q_shape, std.mem.sliceAsBytes(q[0 .. total_q * c.hg * hd]));
        defer q_d.deinit();
        var k_d = try zml.Buffer.fromBytes(io, platform, kv_shape, std.mem.sliceAsBytes(k[0 .. seq_len * hd]));
        defer k_d.deinit();
        var v_d = try zml.Buffer.fromBytes(io, platform, kv_shape, std.mem.sliceAsBytes(v[0 .. seq_len * hd]));
        defer v_d.deinit();

        var biases: [batch_size * 2 * 2 * 4 * page_size]bf16 = undefined;
        @memset(&biases, .minus_inf);
        for (0..c.q * c.hg) |row| {
            biases[row * seq_len] = .fromF32(1);
            biases[row * seq_len + 1] = .fromF32(0);
            biases[row * seq_len + 2] = .nan;
            biases[row * seq_len + 3] = .inf;
        }
        // The second sequence is entirely masked.
        const sink_values = [_]f32{ -std.math.inf(f32), 0.0, std.math.nan(f32), std.math.inf(f32) };
        var sinks: [batch_size * 2 * 2]f32 = undefined;
        for (sinks[0 .. total_q * c.hg], 0..) |*sink, row| sink.* = sink_values[row % sink_values.len];
        const opts: AttentionOptions = .{
            .rel_bias = .fromShape(bias_shape),
            .sink = if (with_sinks) .fromShape(sink_shape) else null,
        };
        var opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .standard = {} },
            .sink = if (with_sinks) try .fromBytes(io, platform, sink_shape, std.mem.sliceAsBytes(sinks[0 .. total_q * c.hg])) else null,
            .rel_bias = try .fromBytes(io, platform, bias_shape, std.mem.sliceAsBytes(biases[0 .. total_q * c.hg * seq_len])),
        };
        defer zml.Buffer.deinitAll(AttentionOptions, &opts_d);

        var block_table: [batch_size * 4]i32 = undefined;
        for (block_table[0 .. batch_size * c.pages], 0..) |*p, i| p.* = @intCast(i % c.pages);
        const seq_lens: [batch_size]i32 = @splat(@intCast(seq_len));
        const cu_q = [3]i32{ 0, @intCast(c.q), @intCast(total_q) };
        const params: metal.Parameters = .init(.{
            .batch_size = batch_size,
            .max_num_pages = c.pages,
            .max_seqlen_q = c.q,
            .is_prefill = c.q > 1,
        });
        var params_d: zml.Bufferized(metal.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(block_table[0 .. batch_size * c.pages])),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(&seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(&cu_q)),
        };
        defer zml.Buffer.deinitAll(metal.Parameters, &params_d);

        const exe = try platform.compileFn(allocator, io, metal.pagedAttention, .{
            params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), opts,
        }, .{ .meshes = meshes });
        defer exe.deinit();
        var out_d = try exe.eval(allocator, io, .{ params_d, q_d, k_d, v_d, opts_d });
        defer out_d.deinit();
        const out = try out_d.toSliceAlloc(allocator, io);
        defer out.free(allocator);

        const weight: f32 = @exp(@as(f32, 1.0));
        for (out.constItems(bf16), 0..) |value, i| {
            const token = i / (c.hg * hd);
            const seq = token / c.q;
            const pos = seq_len - c.q + token % c.q;
            const sign: f32 = if (pos % 2 == 0) -1 else 1;
            const sink_weight: f32 = if (with_sinks and std.math.isFinite(sinks[i / hd])) 1.0 else 0.0;
            const expected = if (seq == 1) 0 else sign * (weight - 1) / (weight + 1 + sink_weight);
            try std.testing.expect(std.math.isFinite(value.toF32()));
            try std.testing.expectApproxEqAbs(expected, value.toF32(), 0.005);
        }
    }
}

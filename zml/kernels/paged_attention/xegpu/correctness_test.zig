//! Checks the XeGPU paged attention kernels against the StableHLO reference
//! for all causal standard-mask configurations supported by StableHLO.

const std = @import("std");

const zml = @import("zml/core");
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const stablehlo = @import("zml/kernels/paged_attention/stablehlo");
const xegpu = @import("zml/kernels/paged_attention/xegpu");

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
    // Decode across head dims 32 to 512, bf16/f16/f32, MHA and GQA, and split-K lengths.
    .{ .batch_size = 1, .hg = 8, .hd = 128 },
    .{ .batch_size = 4, .hg = 4, .hd = 32 },
    .{ .batch_size = 16, .active_seqs = 14, .hg = 8, .hd = 256 },
    .{ .batch_size = 4, .hg = 4, .hd = 512 },
    .{ .batch_size = 16, .hkv = 4, .hg = 4, .hd = 128, .dt = .f16 },
    .{ .batch_size = 3, .hg = 2, .hd = 128, .dt = .f32 },
    .{ .batch_size = 4, .hkv = 4, .hg = 1, .hd = 128 },
    // Padded decode-only step (`total_q > batch_size`) and non-16 page size fallback.
    .{ .batch_size = 4, .total_q = 8, .hg = 4, .hd = 128 },
    .{ .batch_size = 4, .hg = 4, .hd = 64, .page_size = 12 },
    // Longer decode exercising grid-level Split-K (keep max seq_len <= 192 so StableHLO's bf16 mask iota stays exact).
    .{ .batch_size = 2, .hg = 4, .hd = 128, .page_size = 16, .blocks = 12 },
    // Prefill across head dims 32 to 512 in bf16, f16, and f32.
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 32 },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 64, .dt = .f16 },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 8, .hd = 128 },
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 4, .hd = 256 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 512 },
    .{ .batch_size = 2, .q_per_seq = 18, .hg = 4, .hd = 64, .dt = .f32, .page_size = 32, .blocks = 4 },
    // Short prefill with inactive trailing sequence and varied page sizes.
    .{ .batch_size = 4, .q_per_seq = 8, .active_seqs = 3, .hg = 4, .hd = 128 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 128, .page_size = 12 },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 128, .page_size = 32, .blocks = 4 },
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
        .f32 => for (s.items(f32)) |*v| {
            v.* = rand.float(f32) * 2.0 - 1.0;
        },
        else => unreachable,
    }
    return zml.Buffer.fromSlice(io, platform, s);
}

test "xegpu paged attention matches stablehlo reference" {
    const platform = zml.testing.env();
    if (platform.target != .oneapi) return error.SkipZigTest;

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

        const params: xegpu.Parameters = .init(.{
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
        var params_d: zml.Bufferized(xegpu.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(block_table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(cu_q)),
        };
        defer zml.Buffer.deinitAll(xegpu.Parameters, &params_d);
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
            xegpu.pagedAttention,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
            .{ .program_name = "xegpu_paged_test", .meshes = meshes },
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

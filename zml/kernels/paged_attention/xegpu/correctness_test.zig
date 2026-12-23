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

fn fillRandomSlice(s: zml.Slice, rand: std.Random) void {
    switch (s.dtype()) {
        .bf16 => for (s.items(zml.floats.BFloat16)) |*v| {
            v.* = .fromF32(rand.float(f32) * 2.0 - 1.0);
        },
        .f16 => for (s.items(f16)) |*v| {
            v.* = @floatCast(rand.float(f32) * 2.0 - 1.0);
        },
        .f32 => for (s.items(f32)) |*v| {
            v.* = rand.float(f32) * 2.0 - 1.0;
        },
        .f8e4m3fn => for (s.items(zml.floats.Float8E4M3FN)) |*v| {
            v.* = .fromF32(rand.float(f32) * 2.0 - 1.0);
        },
        .f8e5m2 => for (s.items(zml.floats.Float8E5M2)) |*v| {
            v.* = .fromF32(rand.float(f32) * 2.0 - 1.0);
        },
        else => unreachable,
    }
}

fn sliceToF32Alloc(allocator: std.mem.Allocator, s: zml.Slice) ![]f32 {
    const n = s.shape.count();
    const out = try allocator.alloc(f32, n);
    switch (s.dtype()) {
        .bf16 => for (s.constItems(zml.floats.BFloat16), 0..) |v, i| {
            out[i] = v.toF32();
        },
        .f16 => for (s.constItems(f16), 0..) |v, i| {
            out[i] = @floatCast(v);
        },
        .f32 => @memcpy(out, s.constItems(f32)),
        .f8e4m3fn => for (s.constItems(zml.floats.Float8E4M3FN), 0..) |v, i| {
            out[i] = v.toF32();
        },
        .f8e5m2 => for (s.constItems(zml.floats.Float8E5M2), 0..) |v, i| {
            out[i] = v.toF32();
        },
        else => unreachable,
    }
    return out;
}

fn f32ToTypedSlice(allocator: std.mem.Allocator, shape: zml.Shape, vals: []const f32) !zml.Slice {
    const s = try zml.Slice.alloc(allocator, shape);
    switch (shape.dtype()) {
        .bf16 => for (s.items(zml.floats.BFloat16), vals) |*dst, v| {
            dst.* = .fromF32(v);
        },
        .f16 => for (s.items(f16), vals) |*dst, v| {
            dst.* = @floatCast(v);
        },
        .f32 => @memcpy(s.items(f32), vals),
        else => unreachable,
    }
    return s;
}

const Fp8KvCase = struct {
    batch_size: usize,
    q_per_seq: usize = 1,
    total_q: ?usize = null,
    active_seqs: ?usize = null,
    hkv: usize = 2,
    hg: usize,
    hd: usize,
    q_dt: zml.DataType = .bf16,
    kv_dt: zml.DataType = .f8e4m3fn,
    page_size: usize = 16,
    blocks: usize = max_blocks,
};

const fp8_kv_cases = [_]Fp8KvCase{
    // Decode DPAS (even & odd d_blocks, Split-K, wide head) across f8e4m3fn and f8e5m2.
    .{ .batch_size = 2, .hg = 8, .hd = 128, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .blocks = 12 },
    .{ .batch_size = 2, .hg = 4, .hd = 48, .q_dt = .f16, .kv_dt = .f8e5m2, .blocks = 12 },
    .{ .batch_size = 4, .active_seqs = 3, .total_q = 6, .hg = 4, .hd = 128, .q_dt = .f16, .kv_dt = .f8e5m2 },
    .{ .batch_size = 2, .hg = 4, .hd = 256, .q_dt = .bf16, .kv_dt = .f8e4m3fn },
    // Prefill DPAS across even/odd d_blocks and wide heads.
    .{ .batch_size = 2, .q_per_seq = 70, .hg = 8, .hd = 128, .q_dt = .bf16, .kv_dt = .f8e4m3fn },
    .{ .batch_size = 2, .q_per_seq = 36, .hg = 4, .hd = 48, .q_dt = .bf16, .kv_dt = .f8e4m3fn },
    .{ .batch_size = 2, .q_per_seq = 40, .hg = 4, .hd = 256, .q_dt = .f16, .kv_dt = .f8e5m2 },
    // Non-16 page_size fallback (PagedAttnDpas).
    .{ .batch_size = 3, .hg = 4, .hd = 64, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .page_size = 12 },
    .{ .batch_size = 2, .q_per_seq = 20, .hg = 4, .hd = 64, .q_dt = .f16, .kv_dt = .f8e5m2, .page_size = 12 },
    // f32 query fallback (PagedAttnSg16).
    .{ .batch_size = 3, .hg = 2, .hd = 128, .q_dt = .f32, .kv_dt = .f8e4m3fn },
    .{ .batch_size = 2, .q_per_seq = 18, .hg = 4, .hd = 64, .q_dt = .f32, .kv_dt = .f8e5m2, .page_size = 32, .blocks = 4 },
};

test "xegpu paged attention FP8 KV cache matches stablehlo reference" {
    const platform = zml.testing.env();
    if (platform.target != .oneapi) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, zml.testing.tpMesh() };

    for (fp8_kv_cases, 0..) |c, ci| {
        const total_q = c.total_q orelse c.batch_size * c.q_per_seq;
        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.q_dt);
        const kv_fp8_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.kv_dt);
        const kv_ref_shape: zml.Shape = kv_fp8_shape.withDtype(c.q_dt);

        var prng: std.Random.DefaultPrng = .init(19001 + ci);
        const rand = prng.random();

        var q_d = try randomBuffer(allocator, io, platform, q_shape, rand);
        defer q_d.deinit();

        const kc_fp8_s = try zml.Slice.alloc(allocator, kv_fp8_shape);
        defer kc_fp8_s.free(allocator);
        fillRandomSlice(kc_fp8_s, rand);
        const vc_fp8_s = try zml.Slice.alloc(allocator, kv_fp8_shape);
        defer vc_fp8_s.free(allocator);
        fillRandomSlice(vc_fp8_s, rand);

        const kc_f32 = try sliceToF32Alloc(allocator, kc_fp8_s);
        defer allocator.free(kc_f32);
        const vc_f32 = try sliceToF32Alloc(allocator, vc_fp8_s);
        defer allocator.free(vc_f32);

        const kc_ref_s = try f32ToTypedSlice(allocator, kv_ref_shape, kc_f32);
        defer kc_ref_s.free(allocator);
        const vc_ref_s = try f32ToTypedSlice(allocator, kv_ref_shape, vc_f32);
        defer vc_ref_s.free(allocator);

        var kc_fp8_d = try zml.Buffer.fromSlice(io, platform, kc_fp8_s);
        defer kc_fp8_d.deinit();
        var vc_fp8_d = try zml.Buffer.fromSlice(io, platform, vc_fp8_s);
        defer vc_fp8_d.deinit();
        var kc_ref_d = try zml.Buffer.fromSlice(io, platform, kc_ref_s);
        defer kc_ref_d.deinit();
        var vc_ref_d = try zml.Buffer.fromSlice(io, platform, vc_ref_s);
        defer vc_ref_d.deinit();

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
            .{ ref_params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_ref_shape), zml.Tensor.fromShape(kv_ref_shape), attn_opts },
            .{ .program_name = "stablehlo_paged_fp8_ref", .meshes = meshes },
        );
        defer ref_exe.deinit();
        var ref_d = try ref_exe.eval(allocator, io, .{ ref_params_d, q_d, kc_ref_d, vc_ref_d, opts_d });
        defer ref_d.deinit();
        const ref_h = try ref_d.toSliceAlloc(allocator, io);
        defer ref_h.free(allocator);

        const exe = try platform.compileFn(
            allocator,
            io,
            xegpu.pagedAttention,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_fp8_shape), zml.Tensor.fromShape(kv_fp8_shape), attn_opts },
            .{ .program_name = "xegpu_paged_fp8_test", .meshes = meshes },
        );
        defer exe.deinit();
        var out_d = try exe.eval(allocator, io, .{ params_d, q_d, kc_fp8_d, vc_fp8_d, opts_d });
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

fn hostSparseReference(
    allocator: std.mem.Allocator,
    total_q: usize,
    batch_size: usize,
    hkv: usize,
    hg: usize,
    hd: usize,
    page_size: usize,
    blocks: usize,
    topk: usize,
    scale: f32,
    q_f32: []const f32,
    k_f32: []const f32,
    v_f32: []const f32,
    indices: []const i32,
    block_table: []const i32,
    seq_lens: []const i32,
    cu_q: []const i32,
    sink: ?[]const f32,
    sink_rank: u8,
    rel_bias: ?[]const f32,
    bias_extent: usize,
) ![]f32 {
    const num_heads = hkv * hg;
    const out = try allocator.alloc(f32, total_q * num_heads * hd);
    @memset(out, 0.0);

    const scores = try allocator.alloc(f64, topk);
    defer allocator.free(scores);
    const valid = try allocator.alloc(bool, topk);
    defer allocator.free(valid);
    const kv_offs = try allocator.alloc(usize, topk);
    defer allocator.free(kv_offs);

    const total_active: usize = @intCast(cu_q[batch_size]);
    for (0..@min(total_q, total_active)) |q_idx| {
        var seq_id: usize = 0;
        while (seq_id + 1 < batch_size and cu_q[seq_id + 1] <= @as(i32, @intCast(q_idx))) : (seq_id += 1) {}
        const seq_len = seq_lens[seq_id];
        if (seq_len <= 0) continue;

        const q_start = cu_q[seq_id];
        const q_end = cu_q[seq_id + 1];
        const q_pos: i32 = seq_len - (q_end - q_start) + (@as(i32, @intCast(q_idx)) - q_start);

        for (0..hkv) |kv_h| {
            for (0..hg) |g| {
                const h = kv_h * hg + g;
                const q_base = (q_idx * num_heads + h) * hd;

                var any_valid = false;
                var max_s: f64 = -std.math.inf(f64);
                for (0..topk) |slot| {
                    const kpos = indices[q_idx * topk + slot];
                    if (kpos < 0 or kpos >= seq_len) {
                        valid[slot] = false;
                        continue;
                    }
                    valid[slot] = true;
                    any_valid = true;

                    const log_page: usize = @intCast(@divTrunc(kpos, @as(i32, @intCast(page_size))));
                    const in_page: usize = @intCast(@rem(kpos, @as(i32, @intCast(page_size))));
                    const phys_page: usize = @intCast(block_table[seq_id * blocks + log_page]);
                    const kv_base = ((phys_page * page_size + in_page) * hkv + kv_h) * hd;
                    kv_offs[slot] = kv_base;

                    var dot: f64 = 0.0;
                    for (0..hd) |d| {
                        dot += @as(f64, q_f32[q_base + d]) * @as(f64, k_f32[kv_base + d]);
                    }
                    var sc: f64 = dot * @as(f64, scale);
                    if (rel_bias) |rb| {
                        const dist = q_pos - kpos;
                        if (dist >= 0 and dist < @as(i32, @intCast(bias_extent))) {
                            sc += @as(f64, rb[(q_idx * num_heads + h) * bias_extent + @as(usize, @intCast(dist))]);
                        }
                    }
                    scores[slot] = sc;
                    if (sc > max_s) max_s = sc;
                }

                if (!any_valid) continue;

                var has_valid_sink = false;
                var sink_val: f64 = -std.math.inf(f64);
                if (sink) |snk| {
                    const raw_s: f32 = if (sink_rank == 1) snk[h] else snk[q_idx * num_heads + h];
                    if (raw_s > -1.0e37) {
                        has_valid_sink = true;
                        sink_val = @as(f64, raw_s);
                        if (sink_val > max_s) max_s = sink_val;
                    }
                }

                var denom: f64 = if (has_valid_sink) @exp(sink_val - max_s) else 0.0;
                for (0..topk) |slot| {
                    if (!valid[slot]) continue;
                    const w = @exp(scores[slot] - max_s);
                    scores[slot] = w;
                    denom += w;
                }
                if (denom == 0.0) continue;

                for (0..hd) |d| {
                    var acc: f64 = 0.0;
                    for (0..topk) |slot| {
                        if (!valid[slot]) continue;
                        acc += scores[slot] * @as(f64, v_f32[kv_offs[slot] + d]);
                    }
                    out[q_base + d] = @floatCast(acc / denom);
                }
            }
        }
    }
    return out;
}

const SparseCase = struct {
    batch_size: usize,
    q_per_seq: usize = 1,
    total_q: ?usize = null,
    active_seqs: ?usize = null,
    hkv: usize = 2,
    hg: usize,
    hd: usize,
    q_dt: zml.DataType = .bf16,
    kv_dt: zml.DataType = .bf16,
    page_size: usize = 16,
    blocks: usize = 32,
    topk: usize,
    sink_rank: u8 = 0,
    bias_extent: usize = 0,
    empty_row: ?usize = null,
};

const sparse_cases = [_]SparseCase{
    // 1. Qwen4 QSA prefill: bf16, hd=128, group=8, padded query rows, 1D sink (w/ -inf), rel_bias, duplicates + invalid indices.
    .{ .batch_size = 2, .q_per_seq = 16, .total_q = 36, .hkv = 2, .hg = 8, .hd = 128, .topk = 256, .sink_rank = 1, .bias_extent = 16 },
    // 2. Qwen4 decode Split-K + f8e4m3fn KV + 2D per-token sinks.
    .{ .batch_size = 2, .hkv = 2, .hg = 8, .hd = 128, .kv_dt = .f8e4m3fn, .blocks = 40, .topk = 513, .sink_rank = 2 },
    // 3. Mistral5 wide-head decode Split-K (hd=512, n_d_sgs=4) + f8e5m2 KV + 1D sink.
    .{ .batch_size = 1, .hkv = 1, .hg = 16, .hd = 512, .kv_dt = .f8e5m2, .page_size = 32, .blocks = 16, .topk = 257, .sink_rank = 1 },
    // 4. Large-batch decode (B=64, hd=128, group=8): verifies 64 KB SLM cap live on B70.
    .{ .batch_size = 64, .active_seqs = 60, .hkv = 2, .hg = 8, .hd = 128, .blocks = 16, .topk = 192 },
    // 5. Non-pow2 page_size=12, f16 + f8e5m2, odd hg=19, inactive seq + all-invalid empty-indices query row + sink.
    .{ .batch_size = 3, .active_seqs = 2, .total_q = 5, .hkv = 1, .hg = 19, .hd = 64, .q_dt = .f16, .kv_dt = .f8e5m2, .page_size = 12, .blocks = 12, .topk = 65, .sink_rank = 1, .empty_row = 1 },
    // 6. PagedSparseSg16 fallback: f32 query + f8e4m3fn KV, hd=160, 1D sink + rel_bias.
    .{ .batch_size = 2, .q_per_seq = 2, .total_q = 6, .hkv = 2, .hg = 4, .hd = 160, .q_dt = .f32, .kv_dt = .f8e4m3fn, .blocks = 12, .topk = 65, .sink_rank = 1, .bias_extent = 8 },
};

test "host sparse reference handles duplicates, invalid indices, sinks, and rel_bias" {
    const allocator = std.testing.allocator;
    const q_f32 = [_]f32{ 1.0, 0.0 };
    const k_f32 = [_]f32{
        1.0, 0.0, // kpos 0
        0.0, 1.0, // kpos 1
    };
    const v_f32 = [_]f32{
        2.0, 4.0, // kpos 0
        6.0, 8.0, // kpos 1
    };
    // Duplicate kpos=0 twice, invalid -1 and OOB 5 excluded.
    const indices = [_]i32{ 0, -1, 0, 5 };
    const block_table = [_]i32{0};
    const seq_lens = [_]i32{2};
    const cu_q = [_]i32{ 0, 1 };
    const sink = [_]f32{-std.math.inf(f32)};

    const out = try hostSparseReference(
        allocator,
        1,
        1,
        1,
        1,
        2,
        2,
        1,
        4,
        1.0,
        &q_f32,
        &k_f32,
        &v_f32,
        &indices,
        &block_table,
        &seq_lens,
        &cu_q,
        &sink,
        1,
        null,
        0,
    );
    defer allocator.free(out);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), out[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), out[1], 1e-6);

    // All-invalid indices with active sink still yields exact zeros.
    const empty_idx = [_]i32{ -1, 2, -5, 99 };
    const active_sink = [_]f32{0.5};
    const empty_out = try hostSparseReference(
        allocator,
        1,
        1,
        1,
        1,
        2,
        2,
        1,
        4,
        1.0,
        &q_f32,
        &k_f32,
        &v_f32,
        &empty_idx,
        &block_table,
        &seq_lens,
        &cu_q,
        &active_sink,
        1,
        null,
        0,
    );
    defer allocator.free(empty_out);
    try std.testing.expectEqual(@as(f32, 0.0), empty_out[0]);
    try std.testing.expectEqual(@as(f32, 0.0), empty_out[1]);
}

test "xegpu sparse paged attention (.mask = .indices) matches host f64 reference" {
    const platform = zml.testing.env();
    if (platform.target != .oneapi) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, zml.testing.tpMesh() };

    for (sparse_cases, 0..) |c, ci| {
        const total_q = c.total_q orelse c.batch_size * c.q_per_seq;
        const num_heads = c.hkv * c.hg;
        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.q_dt);
        const kv_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.kv_dt);
        const idx_shape: zml.Shape = .init(.{ .b = total_q, .topk = c.topk }, .i32);

        var prng: std.Random.DefaultPrng = .init(29001 + ci);
        const rand = prng.random();

        const q_s = try zml.Slice.alloc(allocator, q_shape);
        defer q_s.free(allocator);
        fillRandomSlice(q_s, rand);
        const kc_s = try zml.Slice.alloc(allocator, kv_shape);
        defer kc_s.free(allocator);
        fillRandomSlice(kc_s, rand);
        const vc_s = try zml.Slice.alloc(allocator, kv_shape);
        defer vc_s.free(allocator);
        fillRandomSlice(vc_s, rand);

        const q_f32 = try sliceToF32Alloc(allocator, q_s);
        defer allocator.free(q_f32);
        const k_f32 = try sliceToF32Alloc(allocator, kc_s);
        defer allocator.free(k_f32);
        const v_f32 = try sliceToF32Alloc(allocator, vc_s);
        defer allocator.free(v_f32);

        var q_d = try zml.Buffer.fromSlice(io, platform, q_s);
        defer q_d.deinit();
        var kc_d = try zml.Buffer.fromSlice(io, platform, kc_s);
        defer kc_d.deinit();
        var vc_d = try zml.Buffer.fromSlice(io, platform, vc_s);
        defer vc_d.deinit();

        const block_table = try allocator.alloc(i32, c.batch_size * c.blocks);
        defer allocator.free(block_table);
        const seq_lens = try allocator.alloc(i32, c.batch_size);
        defer allocator.free(seq_lens);
        const cu_q = try allocator.alloc(i32, c.batch_size + 1);
        defer allocator.free(cu_q);

        cu_q[0] = 0;
        for (0..c.batch_size) |s| {
            for (0..c.blocks) |blk| block_table[s * c.blocks + blk] = @intCast((s * 11 + blk * 5 + ci) % num_pages);
            if (s < (c.active_seqs orelse c.batch_size)) {
                const max_kv = c.blocks * c.page_size;
                const extra = (s * 29 + 19) % (max_kv - c.q_per_seq);
                seq_lens[s] = @intCast(c.q_per_seq + extra);
                cu_q[s + 1] = cu_q[s] + @as(i32, @intCast(c.q_per_seq));
            } else {
                seq_lens[s] = 0;
                cu_q[s + 1] = cu_q[s];
            }
        }

        const indices = try allocator.alloc(i32, total_q * c.topk);
        defer allocator.free(indices);
        const total_active: usize = @intCast(cu_q[c.batch_size]);
        for (0..total_q) |q_idx| {
            if (c.empty_row != null and q_idx == c.empty_row.?) {
                @memset(indices[q_idx * c.topk .. (q_idx + 1) * c.topk], -1);
                continue;
            }
            if (q_idx >= total_active) {
                @memset(indices[q_idx * c.topk .. (q_idx + 1) * c.topk], -1);
                continue;
            }
            var seq_id: usize = 0;
            while (seq_id + 1 < c.batch_size and cu_q[seq_id + 1] <= @as(i32, @intCast(q_idx))) : (seq_id += 1) {}
            const slen: usize = @intCast(seq_lens[seq_id]);
            for (0..c.topk) |slot| {
                const r = rand.intRangeLessThan(u32, 0, 10);
                if (r == 0) {
                    indices[q_idx * c.topk + slot] = -1;
                } else if (r == 1) {
                    indices[q_idx * c.topk + slot] = @intCast(slen + 3);
                } else if (r == 2 and slot > 0) {
                    // Duplicate entry to verify separate softmax weight handling.
                    indices[q_idx * c.topk + slot] = indices[q_idx * c.topk + slot - 1];
                } else {
                    indices[q_idx * c.topk + slot] = @intCast(rand.intRangeLessThan(usize, 0, slen));
                }
            }
        }

        const sink_buf: ?[]f32 = if (c.sink_rank > 0) blk: {
            const n = if (c.sink_rank == 1) num_heads else total_q * num_heads;
            const buf = try allocator.alloc(f32, n);
            for (buf, 0..) |*v, i| {
                // Mix finite sinks with -inf disabled sinks.
                v.* = if (i % 5 == 0) -std.math.inf(f32) else (rand.float(f32) * 2.0 - 1.0);
            }
            break :blk buf;
        } else null;
        defer if (sink_buf) |b| allocator.free(b);

        const bias_buf: ?[]f32 = if (c.bias_extent > 0) blk: {
            const buf = try allocator.alloc(f32, total_q * num_heads * c.bias_extent);
            for (buf) |*v| v.* = (rand.float(f32) * 0.5 - 0.25);
            break :blk buf;
        } else null;
        defer if (bias_buf) |b| allocator.free(b);

        const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c.hd)));
        const ref_f32 = try hostSparseReference(
            allocator,
            total_q,
            c.batch_size,
            c.hkv,
            c.hg,
            c.hd,
            c.page_size,
            c.blocks,
            c.topk,
            scale,
            q_f32,
            k_f32,
            v_f32,
            indices,
            block_table,
            seq_lens,
            cu_q,
            sink_buf,
            c.sink_rank,
            bias_buf,
            c.bias_extent,
        );
        defer allocator.free(ref_f32);
        const ref_h = try f32ToTypedSlice(allocator, q_shape, ref_f32);
        defer ref_h.free(allocator);

        const params: xegpu.Parameters = .init(.{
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

        const sink_shape: zml.Shape = if (c.sink_rank == 1)
            .init(.{ .h = num_heads }, .f32)
        else
            .init(.{ .b = total_q, .h = num_heads }, .f32);
        const bias_shape: zml.Shape = .init(.{ .b = total_q, .h = num_heads, .distance = @max(1, c.bias_extent) }, .f32);

        const attn_opts: AttentionOptions = .{
            .mask = .{ .indices = zml.Tensor.fromShape(idx_shape) },
            .scale = scale,
            .sink = if (sink_buf != null) zml.Tensor.fromShape(sink_shape) else null,
            .rel_bias = if (bias_buf != null) zml.Tensor.fromShape(bias_shape) else null,
        };
        var opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .indices = try .fromBytes(io, platform, idx_shape, std.mem.sliceAsBytes(indices)) },
            .sink = if (sink_buf) |s| try .fromBytes(io, platform, sink_shape, std.mem.sliceAsBytes(s)) else null,
            .rel_bias = if (bias_buf) |b| try .fromBytes(io, platform, bias_shape, std.mem.sliceAsBytes(b)) else null,
        };
        defer zml.Buffer.deinitAll(AttentionOptions, &opts_d);

        const exe = try platform.compileFn(
            allocator,
            io,
            xegpu.pagedAttention,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
            .{ .program_name = "xegpu_paged_sparse_test", .meshes = meshes },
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

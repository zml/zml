const std = @import("std");

const zml = @import("zml");
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const triton = @import("zml/kernels/paged_attention/triton");
const xegpu = @import("zml/kernels/paged_attention/xegpu");

const Kind = enum { decode, prefill, mixed };

const Case = struct {
    name: []const u8,
    kind: Kind,
    batch_size: usize,
    // For decode: all seqs have q_len = 1, seq_len = kv_len.
    // For prefill: all seqs have q_len = q_len, seq_len = kv_len.
    // For mixed: seq 0 has (q_len, prefill_kv_len), seqs 1..batch_size have (1, kv_len).
    q_len: usize,
    kv_len: usize,
    prefill_kv_len: usize = 0,
    hkv: usize,
    hg: usize,
    hd: usize,
    page_size: usize = 16,
    dtype: zml.DataType = .bf16,
};

const cases = [_]Case{
    // --- Decode: Qwen3 / Llama-3.1 style (Hkv=8, Hg=4 -> Hq=32, hd=128) ---
    .{ .name = "dec_b1_s512_h8g4_d128", .kind = .decode, .batch_size = 1, .q_len = 1, .kv_len = 512, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b1_s2048_h8g4_d128", .kind = .decode, .batch_size = 1, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b1_s4096_h8g4_d128", .kind = .decode, .batch_size = 1, .q_len = 1, .kv_len = 4096, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b1_s8192_h8g4_d128", .kind = .decode, .batch_size = 1, .q_len = 1, .kv_len = 8192, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b4_s2048_h8g4_d128", .kind = .decode, .batch_size = 4, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b16_s2048_h8g4_d128", .kind = .decode, .batch_size = 16, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b32_s2048_h8g4_d128", .kind = .decode, .batch_size = 32, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b16_s4096_h8g4_d128", .kind = .decode, .batch_size = 16, .q_len = 1, .kv_len = 4096, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "dec_b32_s4096_h8g4_d128", .kind = .decode, .batch_size = 32, .q_len = 1, .kv_len = 4096, .hkv = 8, .hg = 4, .hd = 128 },

    // --- Decode: Qwen3.5 / high-GQA (Hkv=2, Hg=8 -> Hq=16, hd=128) ---
    .{ .name = "dec_b1_s2048_h2g8_d128", .kind = .decode, .batch_size = 1, .q_len = 1, .kv_len = 2048, .hkv = 2, .hg = 8, .hd = 128 },
    .{ .name = "dec_b16_s2048_h2g8_d128", .kind = .decode, .batch_size = 16, .q_len = 1, .kv_len = 2048, .hkv = 2, .hg = 8, .hd = 128 },
    .{ .name = "dec_b32_s4096_h2g8_d128", .kind = .decode, .batch_size = 32, .q_len = 1, .kv_len = 4096, .hkv = 2, .hg = 8, .hd = 128 },

    // --- Decode: head_dim = 64, 256, 512 (Gemma-4 / Qwen) ---
    .{ .name = "dec_b16_s2048_h8g4_d64", .kind = .decode, .batch_size = 16, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 64 },
    .{ .name = "dec_b1_s4096_h8g4_d256", .kind = .decode, .batch_size = 1, .q_len = 1, .kv_len = 4096, .hkv = 8, .hg = 4, .hd = 256 },
    .{ .name = "dec_b16_s2048_h8g4_d256", .kind = .decode, .batch_size = 16, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 256 },
    .{ .name = "dec_b1_s4096_h8g4_d512", .kind = .decode, .batch_size = 1, .q_len = 1, .kv_len = 4096, .hkv = 8, .hg = 4, .hd = 512 },
    .{ .name = "dec_b8_s2048_h8g4_d512", .kind = .decode, .batch_size = 8, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 512 },

    // --- Decode: page_size = 32, 64 ---
    .{ .name = "dec_b16_s2048_h8g4_d128_p32", .kind = .decode, .batch_size = 16, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128, .page_size = 32 },
    .{ .name = "dec_b16_s2048_h8g4_d128_p64", .kind = .decode, .batch_size = 16, .q_len = 1, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128, .page_size = 64 },

    // --- Prefill: single & batched & chunked ---
    .{ .name = "pre_b1_q256_s256_h8g4_d128", .kind = .prefill, .batch_size = 1, .q_len = 256, .kv_len = 256, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "pre_b1_q512_s512_h8g4_d128", .kind = .prefill, .batch_size = 1, .q_len = 512, .kv_len = 512, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "pre_b1_q1024_s1024_h8g4_d128", .kind = .prefill, .batch_size = 1, .q_len = 1024, .kv_len = 1024, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "pre_b1_q2048_s2048_h8g4_d128", .kind = .prefill, .batch_size = 1, .q_len = 2048, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "pre_b4_q512_s512_h8g4_d128", .kind = .prefill, .batch_size = 4, .q_len = 512, .kv_len = 512, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "pre_b1_q256_s2048_h8g4_d128", .kind = .prefill, .batch_size = 1, .q_len = 256, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "pre_b1_q1024_s1024_h2g8_d128", .kind = .prefill, .batch_size = 1, .q_len = 1024, .kv_len = 1024, .hkv = 2, .hg = 8, .hd = 128 },
    .{ .name = "pre_b1_q1024_s1024_h8g4_d256", .kind = .prefill, .batch_size = 1, .q_len = 1024, .kv_len = 1024, .hkv = 8, .hg = 4, .hd = 256 },
    .{ .name = "pre_b1_q256_s2048_h8g4_d256", .kind = .prefill, .batch_size = 1, .q_len = 256, .kv_len = 2048, .hkv = 8, .hg = 4, .hd = 256 },

    // --- Mixed prefill + decode ---
    .{ .name = "mix_1p256s512_15d2048_h8g4_d128", .kind = .mixed, .batch_size = 16, .q_len = 256, .kv_len = 2048, .prefill_kv_len = 512, .hkv = 8, .hg = 4, .hd = 128 },
    .{ .name = "mix_1p256s256_15d2048_h8g4_d256", .kind = .mixed, .batch_size = 16, .q_len = 256, .kv_len = 2048, .prefill_kv_len = 256, .hkv = 8, .hg = 4, .hd = 256 },
};

const Args = struct {
    filter: ?[]const u8 = null,
    warmup: usize = 5,
    samples: usize = 25,
    check: bool = true,
    backend: enum { both, xegpu, triton } = .both,
};

fn parseArgs(init: std.process.Init) !Args {
    var result: Args = .{};
    var it = init.minimal.args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.startsWith(u8, arg, "--filter=")) {
            result.filter = arg["--filter=".len..];
        } else if (std.mem.startsWith(u8, arg, "--warmup=")) {
            result.warmup = try std.fmt.parseInt(usize, arg["--warmup=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--samples=")) {
            result.samples = try std.fmt.parseInt(usize, arg["--samples=".len..], 10);
        } else if (std.mem.eql(u8, arg, "--no-check")) {
            result.check = false;
        } else if (std.mem.startsWith(u8, arg, "--backend=")) {
            const v = arg["--backend=".len..];
            if (std.mem.eql(u8, v, "both")) result.backend = .both else if (std.mem.eql(u8, v, "xegpu")) result.backend = .xegpu else if (std.mem.eql(u8, v, "triton")) result.backend = .triton else return error.InvalidBackend;
        } else {
            return error.UnknownArg;
        }
    }
    return result;
}

fn fillRandom(slice: zml.Slice, rand: std.Random) void {
    switch (slice.dtype()) {
        .bf16 => for (slice.items(zml.floats.BFloat16)) |*v| {
            v.* = .fromF32(rand.float(f32) * 0.5 - 0.25);
        },
        .f16 => for (slice.items(f16)) |*v| {
            v.* = @floatCast(rand.float(f32) * 0.5 - 0.25);
        },
        .f32 => for (slice.items(f32)) |*v| {
            v.* = rand.float(f32) * 0.5 - 0.25;
        },
        else => unreachable,
    }
}

fn toF32(slice: zml.Slice, idx: usize) f32 {
    return switch (slice.dtype()) {
        .bf16 => slice.items(zml.floats.BFloat16)[idx].toF32(),
        .f16 => @floatCast(slice.items(f16)[idx]),
        .f32 => slice.items(f32)[idx],
        else => unreachable,
    };
}

fn maxAbsDiff(a: zml.Slice, b: zml.Slice) struct { max_diff: f32, non_finite: usize } {
    var max_d: f32 = 0.0;
    var nf: usize = 0;
    for (0..a.shape.count()) |i| {
        const va = toF32(a, i);
        const vb = toF32(b, i);
        if (!std.math.isFinite(va) or !std.math.isFinite(vb)) {
            nf += 1;
            continue;
        }
        const d = @abs(va - vb);
        if (d > max_d) max_d = d;
    }
    return .{ .max_diff = max_d, .non_finite = nf };
}

fn elapsedUs(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1000.0;
}

fn timeExe(
    allocator: std.mem.Allocator,
    io: std.Io,
    exe: *zml.Exe,
    args_tuple: anytype,
    warmup: usize,
    samples_n: usize,
    capture_out: bool,
) !struct { p50_us: f64, p10_us: f64, out_slice: ?zml.Slice } {
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);

    var out_buf: zml.Buffer = undefined;
    for (0..warmup) |_| {
        runner.run(io, args_tuple, .{&out_buf}, .{ .wait = true });
        out_buf.deinit();
    }

    var saved: ?zml.Slice = null;
    const samples = try allocator.alloc(f64, samples_n);
    defer allocator.free(samples);

    for (samples, 0..) |*s, i| {
        const t0: std.Io.Timestamp = .now(io, .awake);
        runner.run(io, args_tuple, .{&out_buf}, .{ .wait = true });
        s.* = elapsedUs(t0, io);
        if (capture_out and i == 0) {
            saved = try out_buf.toSliceAlloc(allocator, io);
        }
        out_buf.deinit();
    }

    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    const p50 = samples[samples.len / 2];
    const p10 = samples[samples.len / 10];
    return .{ .p50_us = p50, .p10_us = p10, .out_slice = saved };
}

pub fn main(init: std.process.Init) !void {
    const args = try parseArgs(init);
    const allocator = init.gpa;
    const io = init.io;

    const platform = try zml.Platform.auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    if (platform.target != .oneapi) {
        std.debug.print("Expected oneAPI platform, got {t}\n", .{platform.target});
        return error.OneApiRequired;
    }

    const meshes: []const *const zml.Mesh = &.{platform.replicated_mesh};
    std.debug.print(
        "{s:<34} | {s:>9} | {s:>9} | {s:>7} | {s:>12} | {s:>12} | {s:>8}\n",
        .{ "case", "triton_us", "xegpu_us", "speedup", "triton_metric", "xegpu_metric", "max_diff" },
    );
    std.debug.print("{s:-<108}\n", .{""});

    for (cases, 0..) |c, ci| {
        if (args.filter) |flt| {
            if (std.mem.indexOf(u8, c.name, flt) == null) continue;
        }

        const seq_lens = try allocator.alloc(i32, c.batch_size);
        defer allocator.free(seq_lens);
        const cu_q = try allocator.alloc(i32, c.batch_size + 1);
        defer allocator.free(cu_q);
        cu_q[0] = 0;

        var max_seq: usize = 0;
        var max_q: usize = 1;
        var sum_kv_tokens: u64 = 0;
        var total_qk_pairs: u64 = 0;
        var total_pages_needed: usize = 0;

        for (0..c.batch_size) |s| {
            const ql: usize = switch (c.kind) {
                .decode => 1,
                .prefill => c.q_len,
                .mixed => if (s == 0) c.q_len else 1,
            };
            const sl: usize = switch (c.kind) {
                .decode, .prefill => c.kv_len,
                .mixed => if (s == 0) c.prefill_kv_len else c.kv_len,
            };
            cu_q[s + 1] = cu_q[s] + @as(i32, @intCast(ql));
            seq_lens[s] = @intCast(sl);
            max_seq = @max(max_seq, sl);
            max_q = @max(max_q, ql);
            sum_kv_tokens += sl;
            const ctx_len = sl - ql;
            total_qk_pairs += @as(u64, ql) * @as(u64, ctx_len) + @as(u64, ql) * (@as(u64, ql) + 1) / 2;
            total_pages_needed += (sl + c.page_size - 1) / c.page_size;
        }

        const total_q: usize = @intCast(cu_q[c.batch_size]);
        const max_blocks = (max_seq + c.page_size - 1) / c.page_size;
        const num_pages = @max(total_pages_needed, max_blocks);

        const block_table = try allocator.alloc(i32, c.batch_size * max_blocks);
        defer allocator.free(block_table);
        @memset(block_table, -1);

        // Allocate distinct physical pages per sequence (shuffled stride to test realistic paged access).
        var page_cursor: usize = 0;
        for (0..c.batch_size) |s| {
            const sl: usize = @intCast(seq_lens[s]);
            const n_blks = (sl + c.page_size - 1) / c.page_size;
            for (0..n_blks) |blk| {
                // Co-prime permutation mod num_pages so pages are non-contiguous as in real serving.
                block_table[s * max_blocks + blk] = @intCast((page_cursor * 17 + 3) % num_pages);
                page_cursor += 1;
            }
        }

        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.dtype);
        const kv_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.dtype);

        var prng: std.Random.DefaultPrng = .init(1000 + ci);
        const rand = prng.random();

        const q_h = try zml.Slice.alloc(allocator, q_shape);
        defer q_h.free(allocator);
        fillRandom(q_h, rand);

        // Fill KV cache with smaller tile pattern to avoid slow host RNG on huge caches.
        const kc_h = try zml.Slice.alloc(allocator, kv_shape);
        defer kc_h.free(allocator);
        const vc_h = try zml.Slice.alloc(allocator, kv_shape);
        defer vc_h.free(allocator);
        const page_elems = c.page_size * c.hkv * c.hd;
        const fill_pages = @min(num_pages, 64);
        const kv_prefix_shape: zml.Shape = .init(.{ fill_pages, c.page_size, c.hkv, c.hd }, c.dtype);
        const page_bytes = page_elems * c.dtype.sizeOf();
        const kc_bytes = kc_h.items(u8);
        const vc_bytes = vc_h.items(u8);
        fillRandom(.init(kv_prefix_shape, kc_bytes[0 .. fill_pages * page_bytes]), rand);
        fillRandom(.init(kv_prefix_shape, vc_bytes[0 .. fill_pages * page_bytes]), rand);
        for (fill_pages..num_pages) |p| {
            const src_p = p % fill_pages;
            @memcpy(kc_bytes[p * page_bytes .. (p + 1) * page_bytes], kc_bytes[src_p * page_bytes .. (src_p + 1) * page_bytes]);
            @memcpy(vc_bytes[p * page_bytes .. (p + 1) * page_bytes], vc_bytes[src_p * page_bytes .. (src_p + 1) * page_bytes]);
        }

        var q_d = try zml.Buffer.fromSlice(io, platform, q_h);
        defer q_d.deinit();
        var kc_d = try zml.Buffer.fromSlice(io, platform, kc_h);
        defer kc_d.deinit();
        var vc_d = try zml.Buffer.fromSlice(io, platform, vc_h);
        defer vc_d.deinit();

        const is_prefill = c.kind != .decode;
        const xe_params: xegpu.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = max_blocks,
            .max_seqlen_q = max_q,
            .is_prefill = is_prefill,
        });
        const tri_params: triton.paged.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = max_blocks,
            .max_seqlen_q = max_q,
            .is_prefill = is_prefill,
        });

        var bt_d = try zml.Buffer.fromBytes(io, platform, xe_params.block_table.shape(), std.mem.sliceAsBytes(block_table));
        defer bt_d.deinit();
        var sl_d = try zml.Buffer.fromBytes(io, platform, xe_params.seq_lens.shape(), std.mem.sliceAsBytes(seq_lens));
        defer sl_d.deinit();
        var cuq_d = try zml.Buffer.fromBytes(io, platform, xe_params.query_start_len.shape(), std.mem.sliceAsBytes(cu_q));
        defer cuq_d.deinit();

        const xe_params_d: zml.Bufferized(xegpu.Parameters) = .{
            .block_table = bt_d,
            .seq_lens = sl_d,
            .query_start_len = cuq_d,
        };
        const tri_params_d: zml.Bufferized(triton.paged.Parameters) = .{
            .block_table = bt_d,
            .seq_lens = sl_d,
            .query_start_len = cuq_d,
        };

        const attn_opts: AttentionOptions = .{
            .mask = .{ .standard = .{ .causal = true } },
        };
        const opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .standard = {} },
            .sink = null,
            .rel_bias = null,
        };

        var tri_us: f64 = 0;
        var tri_out: ?zml.Slice = null;
        defer if (tri_out) |s| s.free(allocator);

        if (args.backend == .both or args.backend == .triton) {
            var tri_exe = try platform.compileFn(
                allocator,
                io,
                triton.paged.pagedAttention,
                .{ tri_params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
                .{ .program_name = "bench_triton", .meshes = meshes },
            );
            defer tri_exe.deinit();
            const res = try timeExe(allocator, io, &tri_exe, .{ tri_params_d, q_d, kc_d, vc_d, opts_d }, args.warmup, args.samples, args.check and args.backend == .both);
            tri_us = res.p50_us;
            tri_out = res.out_slice;
        }

        var xe_us: f64 = 0;
        var xe_out: ?zml.Slice = null;
        defer if (xe_out) |s| s.free(allocator);

        if (args.backend == .both or args.backend == .xegpu) {
            var xe_exe = try platform.compileFn(
                allocator,
                io,
                xegpu.pagedAttention,
                .{ xe_params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
                .{ .program_name = "bench_xegpu", .meshes = meshes },
            );
            defer xe_exe.deinit();
            const res = try timeExe(allocator, io, &xe_exe, .{ xe_params_d, q_d, kc_d, vc_d, opts_d }, args.warmup, args.samples, args.check and args.backend == .both);
            xe_us = res.p50_us;
            xe_out = res.out_slice;
        }

        const elem_bytes: f64 = @floatFromInt(c.dtype.sizeOf());
        const kv_bytes: f64 = 2.0 * @as(f64, @floatFromInt(sum_kv_tokens)) * @as(f64, @floatFromInt(c.hkv * c.hd)) * elem_bytes;
        const qo_bytes: f64 = 2.0 * @as(f64, @floatFromInt(total_q)) * @as(f64, @floatFromInt(c.hkv * c.hg * c.hd)) * elem_bytes;
        const total_bytes = kv_bytes + qo_bytes;
        const total_flops: f64 = 4.0 * @as(f64, @floatFromInt(total_qk_pairs)) * @as(f64, @floatFromInt(c.hkv * c.hg * c.hd));

        var tri_metric_buf: [32]u8 = undefined;
        var xe_metric_buf: [32]u8 = undefined;
        const tri_metric: []const u8 = if (tri_us > 0) switch (c.kind) {
            .decode => try std.fmt.bufPrint(&tri_metric_buf, "{d:>6.1} GB/s", .{total_bytes / (tri_us * 1e3)}),
            .prefill, .mixed => try std.fmt.bufPrint(&tri_metric_buf, "{d:>5.2} TFLOP", .{total_flops / (tri_us * 1e6)}),
        } else "-";
        const xe_metric: []const u8 = if (xe_us > 0) switch (c.kind) {
            .decode => try std.fmt.bufPrint(&xe_metric_buf, "{d:>6.1} GB/s", .{total_bytes / (xe_us * 1e3)}),
            .prefill, .mixed => try std.fmt.bufPrint(&xe_metric_buf, "{d:>5.2} TFLOP", .{total_flops / (xe_us * 1e6)}),
        } else "-";

        const speedup = if (tri_us > 0 and xe_us > 0) tri_us / xe_us else 0.0;
        var diff_buf: [32]u8 = undefined;
        const diff_str: []const u8 = if (tri_out != null and xe_out != null) blk: {
            const d = maxAbsDiff(tri_out.?, xe_out.?);
            if (d.non_finite > 0) {
                break :blk try std.fmt.bufPrint(&diff_buf, "NAN({d})", .{d.non_finite});
            }
            break :blk try std.fmt.bufPrint(&diff_buf, "{d:.4}", .{d.max_diff});
        } else "-";

        std.debug.print(
            "{s:<34} | {d:>9.1} | {d:>9.1} | {d:>6.2}x | {s:>12} | {s:>12} | {s:>8}\n",
            .{ c.name, tri_us, xe_us, speedup, tri_metric, xe_metric, diff_str },
        );
    }
}

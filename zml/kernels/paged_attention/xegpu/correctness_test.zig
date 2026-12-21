//! Correctness tests for Intel XeGPU paged attention kernels:
//! - Local (CPU/macOS): MLIR emission and verification for `PagedAttnSg16` and `PagedAttnDpas`,
//!   plus `Options`/`Parameters` tests.
//! - oneAPI (Intel Arc Pro B70): numerical accuracy against StableHLO, an exact f64 CPU reference
//!   (covering non-causal, sliding_window, 1D/2D sinks including -inf, rel_bias, custom scale,
//!   mixed prefill+decode, empty sequences, padding rows), and Triton across bf16, f16, and f32.

const std = @import("std");

const mlir = @import("mlir");
const zml = @import("zml/core");
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const stablehlo = @import("zml/kernels/paged_attention/stablehlo");
const xegpu = @import("zml/kernels/paged_attention/xegpu");

const num_pages: usize = 64;

fn toF32(slice: zml.Slice, idx: usize) f32 {
    return switch (slice.dtype()) {
        .bf16 => slice.items(zml.floats.BFloat16)[idx].toF32(),
        .f16 => @floatCast(slice.items(f16)[idx]),
        .f32 => slice.items(f32)[idx],
        else => unreachable,
    };
}

fn fillRandom(slice: zml.Slice, rand: std.Random) void {
    switch (slice.dtype()) {
        .bf16 => for (slice.items(zml.floats.BFloat16)) |*v| {
            v.* = .fromF32(rand.float(f32) * 2.0 - 1.0);
        },
        .f16 => for (slice.items(f16)) |*v| {
            v.* = @floatCast(rand.float(f32) * 2.0 - 1.0);
        },
        .f32 => for (slice.items(f32)) |*v| {
            v.* = rand.float(f32) * 2.0 - 1.0;
        },
        else => unreachable,
    }
}

/// Exact f64 CPU reference for standard paged attention with all AttentionOptions.
fn cpuReference(
    allocator: std.mem.Allocator,
    q: zml.Slice,
    kc: zml.Slice,
    vc: zml.Slice,
    block_table: []const i32,
    seq_lens: []const i32,
    cu_q: []const i32,
    sinks_2d: ?[]const f32,
    rel_bias: ?[]const f32,
    bias_extent: usize,
    causal: bool,
    sliding_window: ?u32,
    scale_opt: ?f32,
) !zml.Slice {
    const out = try zml.Slice.alloc(allocator, q.shape);
    @memset(out.items(u8), 0);

    const total_q: usize = @intCast(q.shape.dim(0));
    const hkv: usize = @intCast(q.shape.dim(1));
    const hg: usize = @intCast(q.shape.dim(2));
    const hd: usize = @intCast(q.shape.dim(3));
    const num_heads = hkv * hg;
    const page_size: usize = @intCast(kc.shape.dim(1));
    const num_seqs = seq_lens.len;
    const max_blocks = @divExact(block_table.len, num_seqs);
    const scale: f64 = if (scale_opt) |s| @floatCast(s) else 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));

    const active_tokens: usize = @intCast(cu_q[num_seqs]);
    var scores = try allocator.alloc(f64, max_blocks * page_size);
    defer allocator.free(scores);
    var acc = try allocator.alloc(f64, hd);
    defer allocator.free(acc);

    for (0..num_seqs) |s| {
        const q_start: usize = @intCast(cu_q[s]);
        const q_end: usize = @intCast(cu_q[s + 1]);
        const q_len = q_end - q_start;
        if (q_len == 0) continue;
        const seq_len: i64 = seq_lens[s];
        if (seq_len <= 0) continue;

        for (0..q_len) |q_local| {
            const q_idx = q_start + q_local;
            if (q_idx >= active_tokens or q_idx >= total_q) continue;
            const q_pos: i64 = seq_len - @as(i64, @intCast(q_len)) + @as(i64, @intCast(q_local));
            const kv_hi: i64 = if (causal) @min(seq_len, q_pos + 1) else seq_len;
            const kv_lo: i64 = if (sliding_window) |w| @max(@as(i64, 0), q_pos + 1 - @as(i64, @intCast(w))) else 0;
            if (kv_lo >= kv_hi) continue;

            const span_len: usize = @intCast(kv_hi - kv_lo);

            for (0..hkv) |kv_h| {
                for (0..hg) |g| {
                    const h = kv_h * hg + g;
                    const q_base = ((q_idx * hkv + kv_h) * hg + g) * hd;

                    var max_score: f64 = -std.math.inf(f64);
                    for (0..span_len) |ti| {
                        const k_pos: usize = @intCast(kv_lo + @as(i64, @intCast(ti)));
                        const log_page = k_pos / page_size;
                        const in_page = k_pos % page_size;
                        const phys_page: usize = @intCast(block_table[s * max_blocks + log_page]);
                        const k_base = ((phys_page * page_size + in_page) * hkv + kv_h) * hd;

                        var dot: f64 = 0.0;
                        for (0..hd) |d| {
                            dot += @as(f64, toF32(q, q_base + d)) * @as(f64, toF32(kc, k_base + d));
                        }
                        var sc = dot * scale;
                        if (rel_bias) |rb| {
                            const dist = q_pos - @as(i64, @intCast(k_pos));
                            if (dist >= 0 and dist < @as(i64, @intCast(bias_extent))) {
                                sc += @as(f64, rb[(q_idx * num_heads + h) * bias_extent + @as(usize, @intCast(dist))]);
                            }
                        }
                        scores[ti] = sc;
                        if (sc > max_score) max_score = sc;
                    }

                    var sink_logit: f64 = -std.math.inf(f64);
                    if (sinks_2d) |sk| {
                        sink_logit = @floatCast(sk[q_idx * num_heads + h]);
                        if (sink_logit > max_score) max_score = sink_logit;
                    }

                    @memset(acc, 0.0);
                    var denom: f64 = 0.0;
                    for (0..span_len) |ti| {
                        const w = @exp(scores[ti] - max_score);
                        denom += w;
                        const k_pos: usize = @intCast(kv_lo + @as(i64, @intCast(ti)));
                        const log_page = k_pos / page_size;
                        const in_page = k_pos % page_size;
                        const phys_page: usize = @intCast(block_table[s * max_blocks + log_page]);
                        const v_base = ((phys_page * page_size + in_page) * hkv + kv_h) * hd;
                        for (0..hd) |d| {
                            acc[d] += w * @as(f64, toF32(vc, v_base + d));
                        }
                    }
                    if (sinks_2d != null and !std.math.isNegativeInf(sink_logit)) {
                        denom += @exp(sink_logit - max_score);
                    }

                    const inv_d: f64 = if (denom > 0.0) 1.0 / denom else 0.0;
                    for (0..hd) |d| {
                        const val: f32 = @floatCast(acc[d] * inv_d);
                        switch (out.dtype()) {
                            .bf16 => out.items(zml.floats.BFloat16)[q_base + d] = .fromF32(val),
                            .f16 => out.items(f16)[q_base + d] = @floatCast(val),
                            .f32 => out.items(f32)[q_base + d] = val,
                            else => unreachable,
                        }
                    }
                }
            }
        }
    }

    return out;
}

fn expectCloseForDtype(io: std.Io, expected: zml.Slice, actual: zml.Slice) !void {
    // Check no NaNs / Infs first.
    for (0..actual.shape.count()) |i| {
        const v = toF32(actual, i);
        if (!std.math.isFinite(v)) {
            std.log.err("Non-finite output at index {d}: {d}", .{ i, v });
            return error.TestUnexpectedResult;
        }
    }
    const tol: f32 = switch (actual.dtype()) {
        .f32 => 1e-4,
        .bf16, .f16 => 1e-2,
        else => unreachable,
    };
    try zml.testing.expectClose(io, expected, actual, .{
        .absolute_tolerance = tol,
        .relative_tolerance = tol,
        .epsilon_relative = 1e-6,
    });
}

// =============================================================================
// Local (macOS / CPU) tests: Options, Parameters, and MLIR verification
// =============================================================================

test "xegpu Options and Parameters metadata" {
    const opts: xegpu.Options = .{
        .batch_size = 4,
        .max_num_pages = 8,
        .max_seqlen_q = 16,
        .is_prefill = true,
    };
    try std.testing.expect(opts.isPrefill());
    try std.testing.expectEqual(@as(usize, 8), opts.maxNumPages());

    const params: xegpu.Parameters = .init(opts);
    try std.testing.expectEqual(opts, params.options());
    try std.testing.expectEqual(@as(usize, (4 * 8 + 4 + 5) * @sizeOf(i32)), params.allocationSize());
}

test "xegpu kernels emit verifiable MLIR across head_dims, page_sizes, and dtypes" {
    const ctx = try zml.kernel.xegpu.newContext();
    defer ctx.deinit();

    const dtypes = [_]zml.kernel.xegpu.DType{ .bf16, .f16, .f32 };
    const head_dims = [_]i64{ 32, 64, 128 };
    const page_sizes = [_]i64{ 16, 32, 64 };

    for (dtypes) |dt| {
        const zml_dt: zml.DataType = switch (dt) {
            .bf16 => .bf16,
            .f16 => .f16,
            .f32 => .f32,
            else => unreachable,
        };
        for (head_dims) |hd| {
            for (page_sizes) |ps| {
                const cfg: xegpu.paged_attn.Config = .{
                    .dtype = dt,
                    .total_q_tokens = 12,
                    .num_heads = 8,
                    .num_kv_heads = 2,
                    .head_dim = hd,
                    .page_size = ps,
                    .num_seqs = 3,
                    .max_blocks = 4,
                    .causal = true,
                    .sliding_window = ps,
                    .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hd))),
                    .has_sinks = true,
                    .bias_extent = 16,
                    .heads_per_wg = 4,
                };
                const shapes = [_]zml.Shape{
                    .init(.{ 12, 8, hd }, zml_dt),
                    .init(.{ 16, ps, 2, hd }, zml_dt),
                    .init(.{ 16, ps, 2, hd }, zml_dt),
                    .init(.{ 3, 4 }, .i32),
                    .init(.{3}, .i32),
                    .init(.{4}, .i32),
                    .init(.{ 12, 8 }, .f32),
                    .init(.{ 12, 8, 16 }, .f32),
                    .init(.{ 12, 8, hd }, zml_dt),
                };

                const sg_ir = try xegpu.paged_attn.PagedAttnSg16.Kernel.emit(std.testing.allocator, cfg, &shapes);
                defer std.testing.allocator.free(sg_ir);
                const sg_mod = try mlir.Module.parse(ctx, sg_ir);
                defer sg_mod.deinit();
                try std.testing.expect(sg_mod.operation().verify());

                if (xegpu.paged_attn.PagedAttnDpas.isEligible(dt, hd, 4)) {
                    const dpas_ir = try xegpu.paged_attn.PagedAttnDpas.Kernel.emit(std.testing.allocator, cfg, &shapes);
                    defer std.testing.allocator.free(dpas_ir);
                    const dpas_mod = try mlir.Module.parse(ctx, dpas_ir);
                    defer dpas_mod.deinit();
                    try std.testing.expect(dpas_mod.operation().verify());
                }
            }
        }
    }
}

// =============================================================================
// oneAPI (real Intel Arc Pro B70 GPU) numerical correctness tests
// =============================================================================

const StandardCase = struct {
    name: []const u8,
    batch_size: usize,
    q_lens: []const i32,
    seq_lens: []const i32,
    total_q: ?usize = null,
    hkv: usize = 2,
    hg: usize = 4,
    hd: usize = 64,
    page_size: usize = 16,
    max_blocks: usize = 8,
    dt: zml.DataType = .bf16,
    scale: ?f32 = null,
    kind: xegpu.KernelKind = .auto,
};

test "xegpu paged attention matches StableHLO across decode, prefill, mixed, GQA, dtypes, and head dims" {
    const platform = zml.testing.env();
    if (platform.target != .oneapi) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, zml.testing.tpMesh() };

    const cases = [_]StandardCase{
        // Decode across head dims 32, 64, 128 and dtypes bf16, f16, f32.
        .{ .name = "decode_bf16_hd32_gqa4", .batch_size = 4, .q_lens = &.{ 1, 1, 1, 1 }, .seq_lens = &.{ 17, 35, 64, 5 }, .hg = 4, .hd = 32, .dt = .bf16 },
        .{ .name = "decode_f16_hd64_gqa8", .batch_size = 3, .q_lens = &.{ 1, 1, 1 }, .seq_lens = &.{ 40, 16, 75 }, .hg = 8, .hd = 64, .dt = .f16 },
        .{ .name = "decode_f32_hd128_gqa2", .batch_size = 3, .q_lens = &.{ 1, 1, 1 }, .seq_lens = &.{ 25, 48, 9 }, .hg = 2, .hd = 128, .dt = .f32 },
        .{ .name = "decode_bf16_hd128_mha", .batch_size = 3, .q_lens = &.{ 1, 1, 1 }, .seq_lens = &.{ 33, 64, 12 }, .hkv = 2, .hg = 1, .hd = 128, .dt = .bf16 },
        // Explicit sg16 path on GQA4 bf16 as well.
        .{ .name = "decode_bf16_hd64_gqa4_sg16", .batch_size = 3, .q_lens = &.{ 1, 1, 1 }, .seq_lens = &.{ 19, 32, 50 }, .hg = 4, .hd = 64, .dt = .bf16, .kind = .sg16 },
        // Prefill across page sizes 16, 32, 64 and head dims 32, 64, 128.
        .{ .name = "prefill_bf16_hd32_p16", .batch_size = 2, .q_lens = &.{ 24, 19 }, .seq_lens = &.{ 40, 19 }, .hg = 4, .hd = 32, .page_size = 16, .dt = .bf16 },
        .{ .name = "prefill_f16_hd64_p32", .batch_size = 2, .q_lens = &.{ 35, 12 }, .seq_lens = &.{ 67, 44 }, .hg = 4, .hd = 64, .page_size = 32, .dt = .f16 },
        .{ .name = "prefill_bf16_hd128_p64", .batch_size = 2, .q_lens = &.{ 20, 15 }, .seq_lens = &.{ 84, 64 }, .hg = 8, .hd = 128, .page_size = 64, .max_blocks = 4, .dt = .bf16 },
        .{ .name = "prefill_f32_hd64_p32_custom_scale", .batch_size = 2, .q_lens = &.{ 18, 10 }, .seq_lens = &.{ 50, 32 }, .hg = 4, .hd = 64, .page_size = 32, .dt = .f32, .scale = 0.2 },
        // Mixed prefill + decode + empty trailing sequence + padded total_q.
        .{ .name = "mixed_empty_padded_bf16_dpas", .batch_size = 5, .q_lens = &.{ 20, 1, 12, 1, 0 }, .seq_lens = &.{ 36, 51, 28, 17, 0 }, .total_q = 40, .hg = 4, .hd = 64, .page_size = 16, .dt = .bf16 },
        .{ .name = "mixed_empty_padded_f32_sg16", .batch_size = 4, .q_lens = &.{ 15, 1, 1, 0 }, .seq_lens = &.{ 31, 45, 16, 0 }, .total_q = 20, .hg = 2, .hd = 32, .page_size = 16, .dt = .f32 },
        // Head dim 256 (exercises sg16 fallback for hd > 128).
        .{ .name = "decode_bf16_hd256_gqa4", .batch_size = 2, .q_lens = &.{ 1, 1 }, .seq_lens = &.{ 21, 37 }, .hg = 4, .hd = 256, .page_size = 16, .dt = .bf16 },
        // Single-sequence batch + non-power-of-two GQA (hg=6) + zero scale.
        .{ .name = "single_seq_gqa6_zero_scale_bf16", .batch_size = 1, .q_lens = &.{5}, .seq_lens = &.{23}, .hkv = 1, .hg = 6, .hd = 64, .page_size = 16, .dt = .bf16, .scale = 0.0 },
    };

    for (cases, 0..) |c, ci| {
        std.debug.assert(c.q_lens.len == c.batch_size and c.seq_lens.len == c.batch_size);
        var cu_q = try allocator.alloc(i32, c.batch_size + 1);
        defer allocator.free(cu_q);
        cu_q[0] = 0;
        var max_q: usize = 1;
        for (0..c.batch_size) |s| {
            cu_q[s + 1] = cu_q[s] + c.q_lens[s];
            max_q = @max(max_q, @as(usize, @intCast(c.q_lens[s])));
        }
        const total_q = c.total_q orelse @as(usize, @intCast(cu_q[c.batch_size]));

        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.dt);
        const kv_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.dt);

        var prng: std.Random.DefaultPrng = .init(4200 + ci);
        const rand = prng.random();

        const q_h = try zml.Slice.alloc(allocator, q_shape);
        defer q_h.free(allocator);
        fillRandom(q_h, rand);
        const kc_h = try zml.Slice.alloc(allocator, kv_shape);
        defer kc_h.free(allocator);
        fillRandom(kc_h, rand);
        const vc_h = try zml.Slice.alloc(allocator, kv_shape);
        defer vc_h.free(allocator);
        fillRandom(vc_h, rand);

        var q_d = try zml.Buffer.fromSlice(io, platform, q_h);
        defer q_d.deinit();
        var kc_d = try zml.Buffer.fromSlice(io, platform, kc_h);
        defer kc_d.deinit();
        var vc_d = try zml.Buffer.fromSlice(io, platform, vc_h);
        defer vc_d.deinit();

        const block_table = try allocator.alloc(i32, c.batch_size * c.max_blocks);
        defer allocator.free(block_table);
        for (0..c.batch_size) |s| {
            for (0..c.max_blocks) |blk| {
                block_table[s * c.max_blocks + blk] = if (c.seq_lens[s] > 0)
                    @intCast((s * 11 + blk * 5 + ci) % num_pages)
                else
                    -1;
            }
        }

        const params: xegpu.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = c.max_blocks,
            .max_seqlen_q = max_q,
            .is_prefill = max_q > 1,
        });
        const ref_params: stablehlo.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = c.max_blocks,
            .max_seqlen_q = max_q,
            .is_prefill = max_q > 1,
        });

        var params_d: zml.Bufferized(xegpu.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(block_table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(c.seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(cu_q)),
        };
        defer zml.Buffer.deinitAll(xegpu.Parameters, &params_d);
        const ref_params_d: zml.Bufferized(stablehlo.Parameters) = .{
            .block_table = params_d.block_table,
            .seq_lens = params_d.seq_lens,
            .query_start_len = params_d.query_start_len,
        };

        const attn_opts: AttentionOptions = .{
            .mask = .{ .standard = .{ .causal = true } },
            .scale = c.scale,
        };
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

        const Wrapper = struct {
            pub fn run(p: xegpu.Parameters, q: zml.Tensor, kc: zml.Tensor, vc: zml.Tensor, o: AttentionOptions, k: xegpu.KernelKind) zml.Tensor {
                return xegpu.pagedAttentionWithKind(p, q, kc, vc, o, k);
            }
        };
        const exe = try platform.compileFn(
            allocator,
            io,
            Wrapper.run,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts, c.kind },
            .{ .program_name = "xegpu_paged_test", .meshes = meshes },
        );
        defer exe.deinit();
        var out_d = try exe.eval(allocator, io, .{ params_d, q_d, kc_d, vc_d, opts_d });
        defer out_d.deinit();
        const out_h = try out_d.toSliceAlloc(allocator, io);
        defer out_h.free(allocator);

        expectCloseForDtype(io, ref_h, out_h) catch |err| {
            std.log.err("Standard case '{s}' failed", .{c.name});
            return err;
        };
    }
}

const ExtendedCase = struct {
    name: []const u8,
    batch_size: usize,
    q_lens: []const i32,
    seq_lens: []const i32,
    total_q: ?usize = null,
    hkv: usize = 2,
    hg: usize = 4,
    hd: usize = 64,
    page_size: usize = 16,
    max_blocks: usize = 6,
    dt: zml.DataType = .bf16,
    causal: bool = true,
    sliding_window: ?u32 = null,
    scale: ?f32 = null,
    sink_mode: enum { none, rank1, rank2, rank1_neg_inf } = .none,
    bias_extent: usize = 0,
    kind: xegpu.KernelKind = .auto,
};

test "xegpu paged attention matches exact CPU reference across masks, sliding window, sinks, and rel_bias" {
    const platform = zml.testing.env();
    if (platform.target != .oneapi) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, zml.testing.tpMesh() };

    const cases = [_]ExtendedCase{
        // Non-causal (dpas bf16, dpas f16, sg16 f32)
        .{ .name = "non_causal_bf16_dpas", .batch_size = 2, .q_lens = &.{ 12, 1 }, .seq_lens = &.{ 28, 35 }, .hg = 4, .hd = 64, .dt = .bf16, .causal = false },
        .{ .name = "non_causal_f16_dpas", .batch_size = 2, .q_lens = &.{ 8, 5 }, .seq_lens = &.{ 24, 16 }, .hg = 8, .hd = 32, .dt = .f16, .causal = false },
        .{ .name = "non_causal_f32_sg16", .batch_size = 2, .q_lens = &.{ 10, 1 }, .seq_lens = &.{ 26, 20 }, .hg = 2, .hd = 64, .dt = .f32, .causal = false },
        // Sliding window (causal & non-causal, mid-page kv_lo)
        .{ .name = "sliding_causal_bf16_dpas", .batch_size = 3, .q_lens = &.{ 14, 1, 0 }, .seq_lens = &.{ 45, 53, 0 }, .total_q = 18, .hg = 4, .hd = 64, .dt = .bf16, .causal = true, .sliding_window = 11 },
        .{ .name = "sliding_non_causal_f16_dpas", .batch_size = 2, .q_lens = &.{ 9, 1 }, .seq_lens = &.{ 40, 37 }, .hg = 4, .hd = 128, .page_size = 32, .dt = .f16, .causal = false, .sliding_window = 19 },
        .{ .name = "sliding_causal_f32_sg16", .batch_size = 2, .q_lens = &.{ 12, 1 }, .seq_lens = &.{ 42, 33 }, .hg = 2, .hd = 32, .dt = .f32, .causal = true, .sliding_window = 9 },
        // 1D sink and 2D sink (including -inf disabled sink)
        .{ .name = "sink1d_bf16_dpas", .batch_size = 2, .q_lens = &.{ 10, 1 }, .seq_lens = &.{ 30, 25 }, .hg = 4, .hd = 64, .dt = .bf16, .sink_mode = .rank1 },
        .{ .name = "sink2d_f16_dpas", .batch_size = 2, .q_lens = &.{ 8, 1 }, .seq_lens = &.{ 24, 19 }, .hg = 8, .hd = 32, .dt = .f16, .sink_mode = .rank2 },
        .{ .name = "sink1d_f32_sg16", .batch_size = 2, .q_lens = &.{ 6, 1 }, .seq_lens = &.{ 22, 17 }, .hg = 2, .hd = 128, .dt = .f32, .sink_mode = .rank1 },
        .{ .name = "sink2d_f32_sg16", .batch_size = 2, .q_lens = &.{ 6, 1 }, .seq_lens = &.{ 22, 17 }, .hg = 1, .hd = 64, .dt = .f32, .sink_mode = .rank2 },
        .{ .name = "sink_neg_inf_bf16_dpas", .batch_size = 2, .q_lens = &.{ 5, 1 }, .seq_lens = &.{ 20, 15 }, .hg = 4, .hd = 32, .dt = .bf16, .sink_mode = .rank1_neg_inf },
        .{ .name = "sink_neg_inf_f32_sg16", .batch_size = 2, .q_lens = &.{ 5, 1 }, .seq_lens = &.{ 20, 15 }, .hg = 2, .hd = 32, .dt = .f32, .sink_mode = .rank1_neg_inf },
        // rel_bias (causal, non-causal, sliding window, combined with sink)
        .{ .name = "rel_bias_causal_bf16_dpas", .batch_size = 2, .q_lens = &.{ 12, 1 }, .seq_lens = &.{ 34, 29 }, .hg = 4, .hd = 64, .dt = .bf16, .bias_extent = 16 },
        .{ .name = "rel_bias_non_causal_f16_dpas", .batch_size = 2, .q_lens = &.{ 10, 1 }, .seq_lens = &.{ 26, 20 }, .hg = 4, .hd = 32, .dt = .f16, .causal = false, .bias_extent = 12 },
        .{ .name = "rel_bias_window_sink_f32_sg16", .batch_size = 2, .q_lens = &.{ 9, 1 }, .seq_lens = &.{ 35, 28 }, .hg = 2, .hd = 64, .dt = .f32, .causal = true, .sliding_window = 15, .sink_mode = .rank2, .bias_extent = 10, .scale = 0.15 },
        .{ .name = "rel_bias_window_sink_bf16_dpas", .batch_size = 2, .q_lens = &.{ 9, 1 }, .seq_lens = &.{ 35, 28 }, .hg = 8, .hd = 64, .dt = .bf16, .causal = false, .sliding_window = 15, .sink_mode = .rank2, .bias_extent = 10, .scale = 0.15 },
        // Empty sequence in middle & empty sliding window (zero output, no NaNs!)
        .{ .name = "empty_mid_seq_bf16_dpas", .batch_size = 4, .q_lens = &.{ 4, 0, 2, 0 }, .seq_lens = &.{ 18, 0, 10, 0 }, .total_q = 8, .hg = 4, .hd = 32, .dt = .bf16 },
        .{ .name = "empty_window_f32_sg16", .batch_size = 2, .q_lens = &.{ 2, 1 }, .seq_lens = &.{ 10, 5 }, .hg = 2, .hd = 32, .dt = .f32, .causal = true, .sliding_window = 0, .sink_mode = .rank1 },
        .{ .name = "empty_seqlen_zero_bf16_dpas", .batch_size = 2, .q_lens = &.{ 2, 1 }, .seq_lens = &.{ 0, 12 }, .hg = 4, .hd = 32, .dt = .bf16, .sink_mode = .rank1 },
        // Pure decode Split-K + WG-SLM-reduce across sinks, sliding_window, rel_bias, page_size 32/64, hd=256/512, empty/padded.
        .{ .name = "decode_splitk_sinks_window_bias_bf16", .batch_size = 3, .q_lens = &.{ 1, 1, 1 }, .seq_lens = &.{ 210, 145, 73 }, .total_q = 4, .hg = 4, .hd = 128, .page_size = 16, .max_blocks = 16, .dt = .bf16, .sliding_window = 95, .sink_mode = .rank2, .bias_extent = 32 },
        .{ .name = "decode_splitk_sink_neginf_p64_f16", .batch_size = 2, .q_lens = &.{ 1, 1 }, .seq_lens = &.{ 230, 140 }, .hg = 8, .hd = 128, .page_size = 64, .max_blocks = 4, .dt = .f16, .sink_mode = .rank1_neg_inf },
        .{ .name = "decode_splitk_hd256_window_sink_bf16", .batch_size = 2, .q_lens = &.{ 1, 1 }, .seq_lens = &.{ 195, 113 }, .hg = 4, .hd = 256, .page_size = 16, .max_blocks = 16, .dt = .bf16, .sliding_window = 80, .sink_mode = .rank1 },
        .{ .name = "decode_splitk_hd512_bf16", .batch_size = 2, .q_lens = &.{ 1, 1 }, .seq_lens = &.{ 180, 97 }, .hg = 4, .hd = 512, .page_size = 16, .max_blocks = 16, .dt = .bf16, .sink_mode = .rank1 },
        .{ .name = "decode_splitk_empty_seq_bf16", .batch_size = 3, .q_lens = &.{ 1, 0, 1 }, .seq_lens = &.{ 0, 0, 150 }, .total_q = 3, .hg = 4, .hd = 64, .page_size = 16, .max_blocks = 12, .dt = .bf16, .sink_mode = .rank1 },
        // Wide-head multi-Q-block prefill (hd=256 zero-barrier, hd=512 D-split) with sliding window, sinks, rel_bias.
        .{ .name = "prefill_hd256_window_sink_bias_bf16", .batch_size = 2, .q_lens = &.{ 40, 20 }, .seq_lens = &.{ 90, 55 }, .hg = 4, .hd = 256, .page_size = 16, .max_blocks = 8, .dt = .bf16, .sliding_window = 45, .sink_mode = .rank2, .bias_extent = 16 },
        .{ .name = "prefill_hd512_causal_bf16", .batch_size = 1, .q_lens = &.{24}, .seq_lens = &.{72}, .hg = 4, .hd = 512, .page_size = 16, .max_blocks = 8, .dt = .bf16, .sink_mode = .rank1 },
    };

    for (cases, 0..) |c, ci| {
        var cu_q = try allocator.alloc(i32, c.batch_size + 1);
        defer allocator.free(cu_q);
        cu_q[0] = 0;
        var max_q: usize = 1;
        for (0..c.batch_size) |s| {
            cu_q[s + 1] = cu_q[s] + c.q_lens[s];
            max_q = @max(max_q, @as(usize, @intCast(c.q_lens[s])));
        }
        const total_q = c.total_q orelse @as(usize, @intCast(cu_q[c.batch_size]));
        const num_heads = c.hkv * c.hg;

        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.dt);
        const kv_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.dt);

        var prng: std.Random.DefaultPrng = .init(7700 + ci);
        const rand = prng.random();

        const q_h = try zml.Slice.alloc(allocator, q_shape);
        defer q_h.free(allocator);
        fillRandom(q_h, rand);
        const kc_h = try zml.Slice.alloc(allocator, kv_shape);
        defer kc_h.free(allocator);
        fillRandom(kc_h, rand);
        const vc_h = try zml.Slice.alloc(allocator, kv_shape);
        defer vc_h.free(allocator);
        fillRandom(vc_h, rand);

        var q_d = try zml.Buffer.fromSlice(io, platform, q_h);
        defer q_d.deinit();
        var kc_d = try zml.Buffer.fromSlice(io, platform, kc_h);
        defer kc_d.deinit();
        var vc_d = try zml.Buffer.fromSlice(io, platform, vc_h);
        defer vc_d.deinit();

        const block_table = try allocator.alloc(i32, c.batch_size * c.max_blocks);
        defer allocator.free(block_table);
        for (0..c.batch_size) |s| {
            for (0..c.max_blocks) |blk| {
                block_table[s * c.max_blocks + blk] = if (c.seq_lens[s] > 0)
                    @intCast((s * 13 + blk * 7 + ci) % num_pages)
                else
                    -1;
            }
        }

        // Prepare optional sinks (1D or 2D) and expanded 2D copy for CPU reference.
        var sink_1d_h: ?[]f32 = null;
        defer if (sink_1d_h) |s| allocator.free(s);
        var sink_2d_h: ?[]f32 = null;
        defer if (sink_2d_h) |s| allocator.free(s);
        var sink_d: ?zml.Buffer = null;
        defer if (sink_d) |*b| b.deinit();
        var sink_tensor: ?zml.Tensor = null;

        switch (c.sink_mode) {
            .none => {},
            .rank1, .rank1_neg_inf => {
                const s1 = try allocator.alloc(f32, num_heads);
                sink_1d_h = s1;
                const s2 = try allocator.alloc(f32, total_q * num_heads);
                sink_2d_h = s2;
                for (0..num_heads) |h| {
                    s1[h] = if (c.sink_mode == .rank1_neg_inf) -std.math.inf(f32) else rand.float(f32) * 4.0 - 2.0;
                }
                for (0..total_q) |t| {
                    @memcpy(s2[t * num_heads .. (t + 1) * num_heads], s1);
                }
                const sink_shape: zml.Shape = .init(.{ .h = num_heads }, .f32);
                sink_tensor = zml.Tensor.fromShape(sink_shape);
                sink_d = try zml.Buffer.fromBytes(io, platform, sink_shape, std.mem.sliceAsBytes(s1));
            },
            .rank2 => {
                const s2 = try allocator.alloc(f32, total_q * num_heads);
                sink_2d_h = s2;
                for (s2) |*v| v.* = rand.float(f32) * 4.0 - 2.0;
                const sink_shape: zml.Shape = .init(.{ .b = total_q, .h = num_heads }, .f32);
                sink_tensor = zml.Tensor.fromShape(sink_shape);
                sink_d = try zml.Buffer.fromBytes(io, platform, sink_shape, std.mem.sliceAsBytes(s2));
            },
        }

        // Prepare optional rel_bias.
        var rb_h: ?[]f32 = null;
        defer if (rb_h) |r| allocator.free(r);
        var rb_d: ?zml.Buffer = null;
        defer if (rb_d) |*b| b.deinit();
        var rb_tensor: ?zml.Tensor = null;

        if (c.bias_extent > 0) {
            const rb = try allocator.alloc(f32, total_q * num_heads * c.bias_extent);
            rb_h = rb;
            for (rb) |*v| v.* = rand.float(f32) * 2.0 - 1.0;
            const rb_shape: zml.Shape = .init(.{ .b = total_q, .h = num_heads, .distance = c.bias_extent }, .f32);
            rb_tensor = zml.Tensor.fromShape(rb_shape);
            rb_d = try zml.Buffer.fromBytes(io, platform, rb_shape, std.mem.sliceAsBytes(rb));
        }

        const ref_h = try cpuReference(
            allocator,
            q_h,
            kc_h,
            vc_h,
            block_table,
            c.seq_lens,
            cu_q,
            sink_2d_h,
            rb_h,
            c.bias_extent,
            c.causal,
            c.sliding_window,
            c.scale,
        );
        defer ref_h.free(allocator);

        const params: xegpu.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = c.max_blocks,
            .max_seqlen_q = max_q,
            .is_prefill = max_q > 1,
        });
        var params_d: zml.Bufferized(xegpu.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(block_table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(c.seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(cu_q)),
        };
        defer zml.Buffer.deinitAll(xegpu.Parameters, &params_d);

        const attn_opts: AttentionOptions = .{
            .mask = .{ .standard = .{ .causal = c.causal, .sliding_window = c.sliding_window } },
            .scale = c.scale,
            .sink = sink_tensor,
            .rel_bias = rb_tensor,
        };
        const opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .standard = {} },
            .sink = sink_d,
            .rel_bias = rb_d,
        };

        const Wrapper = struct {
            pub fn run(p: xegpu.Parameters, q: zml.Tensor, kc: zml.Tensor, vc: zml.Tensor, o: AttentionOptions, k: xegpu.KernelKind) zml.Tensor {
                return xegpu.pagedAttentionWithKind(p, q, kc, vc, o, k);
            }
        };
        const exe = try platform.compileFn(
            allocator,
            io,
            Wrapper.run,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts, c.kind },
            .{ .program_name = "xegpu_paged_ext", .meshes = meshes },
        );
        defer exe.deinit();
        var out_d = try exe.eval(allocator, io, .{ params_d, q_d, kc_d, vc_d, opts_d });
        defer out_d.deinit();
        const out_h = try out_d.toSliceAlloc(allocator, io);
        defer out_h.free(allocator);

        expectCloseForDtype(io, ref_h, out_h) catch |err| {
            std.log.err("Extended case '{s}' failed", .{c.name});
            return err;
        };
    }
}

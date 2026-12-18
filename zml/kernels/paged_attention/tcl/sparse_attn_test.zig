const std = @import("std");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;

const correctness_test = @import("correctness_test.zig");
const TestDims = correctness_test.TestDims;
const attention_test = correctness_test.attention_test;
const testBuffer = correctness_test.testBuffer;
const sparse_attn = @import("sparse_attn.zig");
const Sparse = sparse_attn.Sparse;
const SparseCfg = sparse_attn.SparseCfg;
const SparseKeyPlan = sparse_attn.SparseKeyPlan;
const sparseKeyPlan = sparse_attn.sparseKeyPlan;
const paged = @import("tcl.zig").paged;

test "paged attention host reference sparse duplicates sentinels and qlen exceeding seq_len" {
    const bf16 = zml.floats.BFloat16;
    const queries: [3]bf16 = @splat(.fromF32(0));
    const keys: [2]bf16 = @splat(.fromF32(0));
    const values = [_]bf16{ .fromF32(2), .fromF32(4) };
    const q = zml.Slice.initConst(.init(.{ .b = 3, .hkv = 1, .hg = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&queries));
    const k = zml.Slice.initConst(.init(.{ .page = 1, .k_chunk = 2, .hkv = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&keys));
    const v = zml.Slice.initConst(k.shape, std.mem.sliceAsBytes(&values));
    // 3 active queries for a 2-key sequence (`qlen > seq_len`): row 0 has duplicates + OOB,
    // row 1 has negative sentinels + valid tail, row 2 is all invalid.
    const indices = [_]i32{
        0,  0,  1,  2,
        -4, -3, -1, 1,
        -1, -2, -9, std.math.maxInt(i32),
    };
    const res = try attention_test.reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 3 }, .{
        .indices = &indices,
        .topk = 4,
    });
    defer res.free(std.testing.allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0 / 3.0), res.constItems(f32)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), res.constItems(f32)[1], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), res.constItems(f32)[2]);

    const with_sink = try attention_test.reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 3 }, .{
        .indices = &indices,
        .topk = 4,
        .sink = &.{0},
    });
    defer with_sink.free(std.testing.allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), with_sink.constItems(f32)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), with_sink.constItems(f32)[1], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), with_sink.constItems(f32)[2]);
}

test "tcl sparse paged attention emits single-block head-tail and multi-chunk kernels" {
    try std.testing.expectEqual(SparseKeyPlan{ .a = 64, .nc = 1, .ck = 64, .kt = 0 }, sparseKeyPlan(17));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 2048, .nc = 1, .ck = 2048, .kt = 0 }, sparseKeyPlan(2048));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 2112, .nc = 1, .ck = 2048, .kt = 64 }, sparseKeyPlan(2051));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 4096, .nc = 2, .ck = 2048, .kt = 0 }, sparseKeyPlan(3200));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 4160, .nc = 2, .ck = 2048, .kt = 64 }, sparseKeyPlan(4100));

    const configs = [_]SparseCfg{
        .{ .t = 2, .tg = 2, .s = 2, .ap = 16, .raw_ap = 12, .a = 64, .nc = 1, .ck = 64, .kt = 0, .hkv = 2, .g = 4, .d = 64, .pages = 16, .valid_pages = 16, .pg = 16, .scale = 0.125, .use_sink = false },
        .{ .t = 1, .tg = 1, .s = 1, .ap = 256, .raw_ap = 250, .a = 2112, .nc = 1, .ck = 2048, .kt = 64, .hkv = 2, .g = 8, .d = 256, .pages = 512, .valid_pages = 512, .pg = 16, .scale = 0.0625, .use_sink = true },
        .{ .t = 1, .tg = 1, .s = 1, .ap = 8, .raw_ap = 2, .a = 64, .nc = 1, .ck = 64, .kt = 0, .hkv = 1, .g = 2, .d = 16, .pages = 8, .valid_pages = 5, .pg = 16, .scale = 0.25, .use_sink = true },
        .{ .t = 4, .tg = 2, .s = 1, .ap = 16, .raw_ap = 5, .a = 4160, .nc = 2, .ck = 2048, .kt = 64, .hkv = 1, .g = 4, .d = 32, .pages = 16, .valid_pages = 16, .pg = 48, .scale = 0.1767767, .use_sink = true },
    };
    for (configs) |cfg| {
        const ir = try Sparse.emit(std.testing.allocator, cfg);
        defer std.testing.allocator.free(ir);
        const expected_dpe: usize = if (cfg.nc == 1 and cfg.kt == 0) 2 else if (cfg.kt > 0) 4 else 2;
        try std.testing.expectEqual(expected_dpe, std.mem.count(u8, ir, "\"tcl.dpe\""));
        try std.testing.expect(std.mem.indexOf(u8, ir, "tcl.fusible") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "propagate_sparse_axis_from_op = \"None\"") != null);
        const expect_hint = if (cfg.tg * cfg.hkv * cfg.g * cfg.d < 256) "DefaultWithMaxNumUniqueShapes" else "ForLlmModelIOBound";
        try std.testing.expect(std.mem.indexOf(u8, ir, expect_hint) != null);
        const has_loop = (cfg.t > cfg.tg) or (cfg.nc > 1);
        try std.testing.expectEqual(has_loop, std.mem.indexOf(u8, ir, "\"tcl.graph.for\"") != null);
        if (cfg.pg == 48) {
            try std.testing.expect(std.mem.indexOf(u8, ir, "#tcl.ve_opcode<\"mul_q31\">") != null);
        }
    }
}

const SparsePattern = enum {
    mixed_holes_dups,
    all_invalid,
    tail_and_holes,
    tail_only_spike,
};

const SparseTestCase = struct {
    prefill: bool,
    seqs: []const [2]i32,
    padding: i64 = 0,
    topk: usize = 65,
    transposed_indices: bool = false,
    pattern: SparsePattern = .mixed_holes_dups,
    padding_page: i32 = -1,
    mask_all_pages: bool = false,
    poison_inactive_q: bool = true,
    poison_cache: enum { none, k, v, both } = .both,
    poison_value: f32 = std.math.nan(f32),
    scale: ?f32 = null,
    sink: ?[]const f32 = null,
};

fn fillSparseIndices(indices: []i32, case: SparseTestCase, starts: []const i32, seq_lens: []const i32, batch: usize, r: std.Random) void {
    const sentinels = [_]i32{ -1, -2, -3, -4, -9, std.math.minInt(i32) };
    @memset(indices, -1);
    const active_tokens: usize = @intCast(starts[batch]);
    // Put deceptive valid-looking indices on inactive padding rows to verify they are masked to 0.
    for (active_tokens * case.topk..indices.len) |idx| {
        indices[idx] = @intCast(idx % 5);
    }
    for (0..batch) |seq| {
        const len = seq_lens[seq];
        for (@intCast(starts[seq])..@intCast(starts[seq + 1])) |tok| {
            const row = indices[tok * case.topk ..][0..case.topk];
            for (row, 0..) |*slot, j| slot.* = sentinels[(tok + j) % sentinels.len];
            switch (case.pattern) {
                .all_invalid => {
                    if (case.topk >= 2) row[case.topk / 2] = @max(0, len) + @as(i32, @intCast(tok % 3));
                    if (case.topk >= 4) row[case.topk - 1] = std.math.maxInt(i32);
                },
                .tail_only_spike => {
                    if (len > 0) {
                        row[case.topk - 1] = len - 1;
                    }
                },
                .tail_and_holes => {
                    if (len <= 0) continue;
                    for (0..case.topk) |j| {
                        if (j >= case.topk - 3) {
                            // Qwen4-style tail entries (`2048..2051`) always populated with boundary/recent keys.
                            const tail_id = j - (case.topk - 3);
                            row[j] = switch (tail_id) {
                                0 => 0,
                                1 => @divTrunc(len, 2),
                                else => len - 1,
                            };
                        } else if ((j + tok) % 5 == 0) {
                            row[j] = sentinels[(j + tok) % sentinels.len];
                        } else if ((j + tok) % 17 == 1) {
                            row[j] = len + @as(i32, @intCast(j % 7));
                        } else {
                            row[j] = r.intRangeLessThan(i32, 0, len);
                        }
                    }
                },
                .mixed_holes_dups => {
                    if (len <= 0) continue;
                    for (0..case.topk) |j| {
                        if (j == case.topk - 1) {
                            row[j] = len - 1;
                        } else if (j < 3) {
                            // Explicit duplicate indices at slots 0, 1, 2.
                            row[j] = @mod(@as(i32, @intCast(tok * 7)), len);
                        } else if ((j + tok) % 4 == 0) {
                            row[j] = sentinels[(j + tok) % sentinels.len];
                        } else if ((j + tok) % 7 == 0) {
                            row[j] = len + @as(i32, @intCast(j));
                        } else {
                            row[j] = r.intRangeLessThan(i32, 0, len);
                        }
                    }
                },
            }
        }
    }
}

fn runSparseCases(comptime max_pages: usize, comptime num_pages: usize, cases: []const SparseTestCase, comptime dims: TestDims) !void {
    const platform = zml.testing.env();
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const hkv = dims.hkv;
    const g = dims.g;
    const d = dims.d;
    const page = dims.page;
    const batch = dims.batch;
    var prng: std.Random.DefaultPrng = .init(19);
    const r = prng.random();
    const kc = try allocator.alloc(bf16, num_pages * page * hkv * d);
    defer allocator.free(kc);
    const vc = try allocator.alloc(bf16, num_pages * page * hkv * d);
    defer allocator.free(vc);
    const k_t: Tensor = .init(.{ .page = num_pages, .k_chunk = page, .hkv = hkv, .hd = d }, dims.dtype);

    for (cases) |case| {
        var tokens: i64 = case.padding;
        for (case.seqs[0..batch]) |s| tokens += s[0];
        const params: paged.Parameters = .init(.{ .batch_size = batch, .max_num_pages = max_pages, .max_seqlen_q = 128, .is_prefill = case.prefill });
        const q_t: Tensor = .init(.{ .b = tokens, .hkv = hkv, .hg = g, .hd = d }, dims.dtype);
        const idx_shape: zml.Shape = if (case.transposed_indices)
            .init(.{ .topk = case.topk, .b = tokens }, .i32)
        else
            .init(.{ .b = tokens, .topk = case.topk }, .i32);
        const Mod = struct {
            pub fn forward(p: paged.Parameters, q_in: Tensor, k_in: Tensor, v_in: Tensor, opts_in: AttentionOptions) Tensor {
                return paged.pagedAttention(p, q_in, k_in, v_in, opts_in);
            }
        };
        const opts: AttentionOptions = .{
            .mask = .{ .indices = Tensor.fromShape(idx_shape) },
            .scale = case.scale,
            .sink = if (case.sink != null) Tensor.init(.{ .h = hkv * g }, .f32) else null,
        };
        const v_t: Tensor = .init(k_t.shape(), dims.dtype);
        var exe = try zml.module.compile(allocator, io, Mod.forward, .{ params, q_t, k_t, v_t, opts }, platform, .{});
        defer exe.deinit();

        var table: [batch][max_pages]i32 = @splat(@splat(case.padding_page));
        var seq_lens: [batch]i32 = undefined;
        var starts: [batch + 1]i32 = undefined;
        starts[0] = 0;
        var next_page: i32 = 0;
        for (case.seqs[0..batch], 0..) |s, seq| {
            seq_lens[seq] = s[1];
            starts[seq + 1] = starts[seq] + s[0];
            if (!case.mask_all_pages and s[1] > 0) {
                for (0..@intCast(std.math.divCeil(i32, s[1], page) catch unreachable)) |p| {
                    table[seq][p] = @mod(next_page * 7 + 3, @as(i32, num_pages));
                    next_page += 1;
                }
            }
        }

        const q = try allocator.alloc(bf16, @intCast(tokens * hkv * g * d));
        defer allocator.free(q);
        const active_q_elems = @as(usize, @intCast(starts[batch])) * hkv * g * d;
        for (q[0..active_q_elems]) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        for (q[active_q_elems..]) |*v| v.* = .fromF32(if (case.poison_inactive_q) case.poison_value else r.floatNorm(f32));

        const indices_rm = try allocator.alloc(i32, @intCast(tokens * @as(i64, @intCast(case.topk))));
        defer allocator.free(indices_rm);
        fillSparseIndices(indices_rm, case, &starts, &seq_lens, batch, r);

        const indices_buf = try allocator.alloc(i32, indices_rm.len);
        defer allocator.free(indices_buf);
        if (case.transposed_indices) {
            const tok_u: usize = @intCast(tokens);
            for (0..tok_u) |t_i| for (0..case.topk) |k_i| {
                indices_buf[k_i * tok_u + t_i] = indices_rm[t_i * case.topk + k_i];
            };
        } else {
            @memcpy(indices_buf, indices_rm);
        }

        for (kc) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        for (vc, 0..) |*v, i| v.* = .fromF32(if (dims.uniform) @as(f32, @floatFromInt(i % d)) / d else r.floatNorm(f32));
        if (dims.spikes.len > 0) {
            for (case.seqs[0..batch], 0..) |seq, row| {
                if (seq[1] <= 0) continue;
                for (0..@intCast(seq[1])) |key| {
                    const phys = table[row][key / page];
                    if (phys < 0 or phys >= num_pages) continue;
                    const slot: usize = @intCast(phys * @as(i32, page) + @as(i32, @intCast(key % page)));
                    const spike = std.mem.indexOfScalar(usize, dims.spikes, key) != null;
                    @memset(vc[slot * hkv * d ..][0 .. hkv * d], bf16.fromF32(if (spike) 512 else -4));
                }
            }
        }
        if (case.poison_cache != .none) {
            const live = try allocator.alloc(bool, num_pages * page);
            defer allocator.free(live);
            @memset(live, false);
            for (case.seqs[0..batch], 0..) |s, seq| {
                if (s[0] == 0 or s[1] <= 0) continue;
                for (0..@intCast(s[1])) |key| {
                    const physical = table[seq][key / page];
                    if (physical < 0 or physical >= num_pages) continue;
                    live[@as(usize, @intCast(physical)) * page + key % page] = true;
                }
            }
            const poison = bf16.fromF32(case.poison_value);
            for (live, 0..) |valid, slot| {
                if (valid) continue;
                const start = slot * hkv * d;
                if (case.poison_cache == .k or case.poison_cache == .both) @memset(kc[start..][0 .. hkv * d], poison);
                if (case.poison_cache == .v or case.poison_cache == .both) @memset(vc[start..][0 .. hkv * d], poison);
            }
        }

        var bk = try testBuffer(platform, k_t.shape(), kc);
        defer bk.deinit();
        var bv = try testBuffer(platform, k_t.shape(), vc);
        defer bv.deinit();
        var bq = try testBuffer(platform, q_t.shape(), q);
        defer bq.deinit();
        var bp: zml.Bufferized(paged.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(&table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(&seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(&starts)),
        };
        defer zml.Buffer.deinitAll(paged.Parameters, &bp);
        var opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .indices = try .fromBytes(io, platform, idx_shape, std.mem.sliceAsBytes(indices_buf)) },
            .sink = if (case.sink) |s| try .fromBytes(io, platform, opts.sink.?.shape(), std.mem.sliceAsBytes(s)) else null,
        };
        defer zml.Buffer.deinitAll(AttentionOptions, &opts_d);

        var result = try exe.eval(allocator, io, .{ bp, bq, bk, bv, opts_d });
        defer result.deinit();
        const host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);

        const expected = try attention_test.reference(
            allocator,
            .initConst(q_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(q)),
            .initConst(k_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(kc)),
            .initConst(k_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(vc)),
            @as([*]const i32, @ptrCast(&table))[0 .. batch * max_pages],
            &seq_lens,
            &starts,
            .{
                .scale = case.scale,
                .sink = case.sink,
                .indices = indices_rm,
                .topk = case.topk,
            },
        );
        defer expected.free(allocator);
        try std.testing.expectEqual(dims.dtype, host.shape.dtype());
        attention_test.expectClose(expected, host) catch |err| {
            std.log.err("TCL sparse attention fixture: {any}", .{case});
            return err;
        };
        for (active_q_elems..@intCast(tokens * hkv * g * d)) |index| {
            try std.testing.expectEqual(@as(f32, 0), attention_test.floatAt(host, index));
        }
    }
}

test "tcl sparse paged attention decode prefill sentinels transposed and poisoned NaN on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const sinks = [_]f32{ -std.math.inf(f32), -3.0, 0.0, 2.5, 6.0, -1.0, 1.0, 12.0 };
    const disabled: [8]f32 = @splat(-std.math.inf(f32));

    // Single-row decode, multi-row ragged decode, transposed `{.topk, .b}`, maxInt(i32) unused pages,
    // all-invalid rows (no sink, finite sink, -inf sink), and all-inactive batch (`trips == 0`).
    try runSparseCases(9, 24, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 97 }, .{ 0, 19 }, .{ 1, 1 }, .{ 1, 65 } }, .padding = 2, .topk = 37, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &.{ .{ 1, 97 }, .{ 0, 0 }, .{ 1, 33 }, .{ 1, 17 } }, .padding = 1, .topk = 65, .transposed_indices = true, .padding_page = std.math.maxInt(i32), .sink = &sinks },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 1, .topk = 41, .pattern = .all_invalid, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 1, .topk = 41, .pattern = .all_invalid, .padding_page = std.math.maxInt(i32), .sink = &sinks },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 1, .topk = 41, .pattern = .all_invalid, .padding_page = std.math.maxInt(i32), .sink = &disabled },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 2, .topk = 65, .mask_all_pages = true, .padding_page = std.math.maxInt(i32), .sink = &sinks },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 5, .topk = 65 },
    }, .{});

    // Ragged multi-sequence prefill, including `qlen > seq_len` (`.{ 6, 3 }`), inactive leading/middle sequences,
    // Inf-poisoned caches/queries, and custom scale.
    const ragged = [4][2]i32{ .{ 0, 17 }, .{ 19, 110 }, .{ 0, 0 }, .{ 6, 3 } };
    try runSparseCases(9, 24, &.{
        .{ .prefill = true, .seqs = &ragged, .padding = 5, .topk = 73, .padding_page = std.math.maxInt(i32), .scale = 0.2 },
        .{ .prefill = true, .seqs = &ragged, .padding = 5, .topk = 73, .transposed_indices = true, .padding_page = std.math.maxInt(i32), .poison_value = std.math.inf(f32), .sink = &sinks },
    }, .{});

    // Dtype boundaries (.f16, .f32) and single-sequence minimal table (`S == 1`, `raw_ap == 2`).
    inline for (.{ .f16, .f32 }) |dtype| {
        try runSparseCases(2, 5, &.{
            .{ .prefill = false, .seqs = &.{.{ 1, 19 }}, .topk = 17, .padding_page = std.math.maxInt(i32), .sink = &.{ 0.0, -std.math.inf(f32) } },
        }, .{ .batch = 1, .hkv = 1, .g = 2, .d = 8, .dtype = dtype });
    }
}

test "tcl sparse paged attention qwen4 topk 2051 non-pow2 hg 6 and page_size 48 on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    // Qwen4 `topk = 2051` (`2048 + 3`) across decode and ragged prefill, including a tail-only spike at slot 2050.
    const qwen_sinks = [_]f32{ -std.math.inf(f32), 0.0, 1.5, -2.0 };
    try runSparseCases(200, 260, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 3100 }, .{ 1, 17 }, .{ 0, 0 } }, .padding = 1, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &qwen_sinks },
        .{ .prefill = true, .seqs = &.{ .{ 5, 3100 }, .{ 0, 20 }, .{ 3, 2500 } }, .padding = 2, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32) },
    }, .{ .batch = 3, .hkv = 2, .g = 2, .d = 64 });
    try runSparseCases(200, 260, &.{
        .{ .prefill = false, .seqs = &.{.{ 1, 3100 }}, .topk = 2051, .pattern = .tail_only_spike, .padding_page = std.math.maxInt(i32) },
    }, .{ .batch = 1, .hkv = 1, .g = 2, .d = 64, .uniform_scores = true, .spikes = &.{3099} });

    // Exact Qwen4 TP=1 head geometry (`hkv = 2, hg = 8, hd = 256` = 4096 bf16 elements / query row,
    // exercising the staged 16 KiB `token_active` broadcast) for single-token decode and prefill.
    const qwen_tp1_sinks: [16]f32 = .{ -std.math.inf(f32), 0.0, 1.5, -2.0, 0.5, -1.0, 2.0, -0.5, 0.25, -3.0, 1.0, 0.0, -std.math.inf(f32), 0.75, -1.5, 2.5 };
    try runSparseCases(200, 260, &.{
        .{ .prefill = false, .seqs = &.{.{ 1, 3100 }}, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &qwen_tp1_sinks },
        .{ .prefill = true, .seqs = &.{.{ 3, 3100 }}, .padding = 1, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &qwen_tp1_sinks },
    }, .{ .batch = 1, .hkv = 2, .g = 8, .d = 256 });

    // Multi-chunk `topk = 3100` (`NC = 2` inner loop) and `topk = 4100` (`NC = 2` loop + `KT = 64` tail).
    try runSparseCases(260, 300, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 4100 }, .{ 1, 19 } }, .padding = 1, .topk = 3100, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4100 }, .{ 1, 19 } }, .padding = 1, .topk = 4100, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &.{ 0.0, -1.0 } },
    }, .{ .batch = 2, .hkv = 1, .g = 2, .d = 32 });

    // Non-power-of-two query group `hg = 6` (padded to 8, sliced back to 6).
    const hg6_sinks: [12]f32 = .{ 0.0, -std.math.inf(f32), 1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 0.0, -0.5, 4.0, -std.math.inf(f32) };
    try runSparseCases(12, 24, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 130 }, .{ 0, 15 }, .{ 1, 49 } }, .padding = 1, .topk = 97, .padding_page = std.math.maxInt(i32), .sink = &hg6_sinks },
        .{ .prefill = true, .seqs = &.{ .{ 7, 130 }, .{ 0, 0 }, .{ 3, 2 } }, .padding = 2, .topk = 65, .padding_page = std.math.maxInt(i32), .sink = &hg6_sinks },
    }, .{ .batch = 3, .hkv = 2, .g = 6, .d = 64 });

    // Non-power-of-two `page_size = 48` (exact `mul_q31` + remainder fixup across page boundaries 47/48/49/95/96).
    try runSparseCases(10, 20, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 47 }, .{ 1, 48 }, .{ 1, 49 }, .{ 1, 241 } }, .padding = 1, .topk = 129, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = true, .seqs = &.{ .{ 6, 241 }, .{ 0, 48 }, .{ 2, 96 }, .{ 1, 1 } }, .padding = 2, .topk = 97, .transposed_indices = true, .padding_page = std.math.maxInt(i32), .sink = &.{ 0.0, -std.math.inf(f32) } },
    }, .{ .batch = 4, .hkv = 1, .g = 2, .d = 32, .page = 48 });
}

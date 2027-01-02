const std = @import("std");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;

const paged_attn = @import("paged_attn.zig");
const Cfg = paged_attn.Cfg;
const Flash = paged_attn.Flash;
const OneShot = paged_attn.OneShot;
const maskCacheValues = paged_attn.maskCacheValues;
const prefill_block = paged_attn.prefill_block;
const Decode = @import("paged_decode.zig").Decode;
const DecodeMeta = @import("paged_decode.zig").DecodeMeta;
const HybridDecode = @import("hybrid_decode.zig").HybridDecode;
const paged = @import("tcl.zig").paged;

pub const attention_test = struct {
    pub const Options = struct {
        is_causal: bool = true,
        sliding_window: i32 = -1,
        scale: ?f32 = null,
        sink: ?[]const f32 = null,
        indices: ?[]const i32 = null,
        topk: usize = 0,
    };

    pub fn reference(allocator: std.mem.Allocator, q: zml.Slice, k: zml.Slice, v: zml.Slice, table: []const i32, lengths: []const i32, starts: []const i32, opts: Options) !zml.Slice {
        const bf16 = zml.floats.BFloat16;
        const hkv: usize = @intCast(q.shape.dim(.hkv));
        const groups: usize = @intCast(q.shape.dim(.hg));
        const d: usize = @intCast(q.shape.dim(.hd));
        const page: usize = @intCast(k.shape.dim(.k_chunk));
        const pages: usize = @intCast(k.shape.dim(.page));
        const max_pages = table.len / lengths.len;
        const scale = opts.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const queries = q.constItems(bf16);
        const keys = k.constItems(bf16);
        const values = v.constItems(bf16);
        const result = try zml.Slice.alloc(allocator, q.shape.withDtype(.f32));
        errdefer result.free(allocator);
        const out = result.items(f32);
        @memset(out, 0);
        const score_width = if (opts.indices != null) opts.topk else max_pages * page;
        const scores = try allocator.alloc(f32, @max(1, score_width));
        defer allocator.free(scores);

        for (lengths, 0..) |length, seq| {
            const qlen = starts[seq + 1] - starts[seq];
            for (@intCast(starts[seq])..@intCast(starts[seq + 1])) |token| {
                if (opts.indices) |sparse_indices| {
                    for (0..hkv) |h| for (0..groups) |g| {
                        const offset = ((token * hkv + h) * groups + g) * d;
                        const sink = if (opts.sink) |s| s[h * groups + g] else -std.math.inf(f32);
                        var maximum = sink;
                        @memset(scores[0..opts.topk], -std.math.inf(f32));
                        for (0..opts.topk) |j| {
                            const pos = sparse_indices[token * opts.topk + j];
                            if (pos < 0 or pos >= length) continue;
                            const key: usize = @intCast(pos);
                            if (key / page >= max_pages) continue;
                            const physical = table[seq * max_pages + key / page];
                            if (physical < 0 or physical >= pages) continue;
                            const kv_offset = ((@as(usize, @intCast(physical)) * page + key % page) * hkv + h) * d;
                            var dot: f32 = 0;
                            for (0..d) |i| dot += queries[offset + i].toF32() * keys[kv_offset + i].toF32();
                            scores[j] = dot * scale;
                            maximum = @max(maximum, scores[j]);
                        }
                        if (maximum == -std.math.inf(f32)) continue;
                        var denominator = @exp(sink - maximum);
                        for (scores[0..opts.topk]) |score| denominator += @exp(score - maximum);
                        if (denominator == 0) continue;
                        for (0..opts.topk) |j| {
                            if (scores[j] == -std.math.inf(f32)) continue;
                            const key: usize = @intCast(sparse_indices[token * opts.topk + j]);
                            const physical: usize = @intCast(table[seq * max_pages + key / page]);
                            const kv_offset = ((physical * page + key % page) * hkv + h) * d;
                            const probability = @exp(scores[j] - maximum) / denominator;
                            for (0..d) |i| out[offset + i] += probability * values[kv_offset + i].toF32();
                        }
                    };
                    continue;
                }
                const qpos = length - qlen + @as(i32, @intCast(token)) - starts[seq];
                if (qpos < 0) continue;
                for (0..hkv) |h| for (0..groups) |g| {
                    const offset = ((token * hkv + h) * groups + g) * d;
                    const sink = if (opts.sink) |s| s[h * groups + g] else -std.math.inf(f32);
                    var maximum = sink;
                    @memset(scores, -std.math.inf(f32));
                    for (0..@intCast(length)) |key| {
                        const pos: i32 = @intCast(key);
                        if (opts.is_causal and pos > qpos) continue;
                        if (opts.sliding_window > 0 and qpos - pos >= opts.sliding_window) continue;
                        const physical = table[seq * max_pages + key / page];
                        if (physical < 0 or physical >= pages) continue;
                        const kv_offset = ((@as(usize, @intCast(physical)) * page + key % page) * hkv + h) * d;
                        var dot: f32 = 0;
                        for (0..d) |i| dot += queries[offset + i].toF32() * keys[kv_offset + i].toF32();
                        scores[key] = dot * scale;
                        maximum = @max(maximum, scores[key]);
                    }
                    if (maximum == -std.math.inf(f32)) continue;
                    var denominator = @exp(sink - maximum);
                    for (scores[0..@intCast(length)]) |score| denominator += @exp(score - maximum);
                    for (0..@intCast(length)) |key| {
                        if (scores[key] == -std.math.inf(f32)) continue;
                        const physical: usize = @intCast(table[seq * max_pages + key / page]);
                        const kv_offset = ((physical * page + key % page) * hkv + h) * d;
                        const probability = @exp(scores[key] - maximum) / denominator;
                        for (0..d) |i| out[offset + i] += probability * values[kv_offset + i].toF32();
                    }
                };
            }
        }
        return result;
    }

    test "paged attention host reference scale and sink normalization" {
        const bf16 = zml.floats.BFloat16;
        const queries: [3]bf16 = @splat(.fromF32(1));
        const keys = [_]bf16{ .fromF32(0), .fromF32(1) };
        const values = [_]bf16{ .fromF32(2), .fromF32(4) };
        const q = zml.Slice.initConst(.init(.{ .b = 3, .hkv = 1, .hg = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&queries));
        const k = zml.Slice.initConst(.init(.{ .page = 1, .k_chunk = 2, .hkv = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&keys));
        const v = zml.Slice.initConst(k.shape, std.mem.sliceAsBytes(&values));
        const cases = [_]struct { opts: Options, expected: f32 }{
            .{ .opts = .{ .is_causal = false, .scale = 0 }, .expected = 3 },
            .{ .opts = .{ .is_causal = false, .scale = @log(@as(f32, 3)) }, .expected = 3.5 },
            .{ .opts = .{ .is_causal = false, .scale = @log(@as(f32, 3)), .sink = &.{0} }, .expected = 2.8 },
        };
        for (cases) |case| {
            const result = try reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 2 }, case.opts);
            defer result.free(std.testing.allocator);
            for (result.constItems(f32)[0..2]) |value| try std.testing.expectApproxEqAbs(case.expected, value, 1e-6);
            try std.testing.expectEqual(@as(f32, 0), result.constItems(f32)[2]);
        }
    }

    pub fn expectClose(expected: zml.Slice, actual: zml.Slice) !void {
        try std.testing.expectEqualSlices(i64, expected.shape.dims(), actual.shape.dims());
        for (expected.constItems(f32), 0..) |want, i| {
            const got = floatAt(actual, i);
            try std.testing.expect(std.math.isFinite(got));
            std.testing.expectApproxEqAbs(want, got, 3e-2 + 3e-2 * @abs(want)) catch |err| {
                std.log.err("paged attention mismatch at element {d}: expected {d}, got {d}", .{ i, want, got });
                return err;
            };
        }
    }

    pub fn floatAt(slice: zml.Slice, index: usize) f32 {
        return switch (slice.shape.dtype()) {
            .bf16 => slice.constItems(zml.floats.BFloat16)[index].toF32(),
            .f16 => @floatCast(slice.constItems(f16)[index]),
            .f32 => slice.constItems(f32)[index],
            else => unreachable,
        };
    }

    test "paged attention host reference windows sinks and padding" {
        const bf16 = zml.floats.BFloat16;
        const queries: [3]bf16 = @splat(.fromF32(0));
        const keys: [2]bf16 = @splat(.fromF32(0));
        const values = [_]bf16{ .fromF32(2), .fromF32(4) };
        const q = zml.Slice.initConst(.init(.{ .b = 3, .hkv = 1, .hg = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&queries));
        const k = zml.Slice.initConst(.init(.{ .page = 1, .k_chunk = 2, .hkv = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&keys));
        const v = zml.Slice.initConst(k.shape, std.mem.sliceAsBytes(&values));
        const cases = [_]struct { opts: Options, expected: [3]f32 }{
            .{ .opts = .{}, .expected = .{ 2, 3, 0 } },
            .{ .opts = .{ .sliding_window = 1 }, .expected = .{ 2, 4, 0 } },
            .{ .opts = .{ .is_causal = false, .sliding_window = 1 }, .expected = .{ 3, 4, 0 } },
            .{ .opts = .{ .sink = &.{0} }, .expected = .{ 1, 2, 0 } },
            .{ .opts = .{ .sink = &.{-std.math.inf(f32)} }, .expected = .{ 2, 3, 0 } },
        };
        for (cases) |case| {
            const result = try reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 2 }, case.opts);
            defer result.free(std.testing.allocator);
            try std.testing.expectEqualSlices(f32, &case.expected, result.constItems(f32));
        }
    }
};

const TestCase = struct {
    prefill: bool,
    seqs: []const [2]i32,
    padding: i64 = 0,
    opts: attention_test.Options = .{},
    mask_all: bool = false,
    padding_page: i32 = -1,
    poison: enum { none, k, v, both } = .none,
    poison_value: f32 = std.math.nan(f32),
};

pub const TestDims = struct {
    batch: usize = 4,
    hkv: usize = 2,
    g: usize = 4,
    d: usize = 64,
    page: usize = 16,
    uniform: bool = false,
    uniform_scores: bool = false,
    spikes: []const usize = &.{},
    dtype: zml.DataType = .bf16,
};

test "tcl paged attention unit scale and dtype boundaries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(16, 32, &.{.{ .prefill = true, .seqs = &@as([4][2]i32, @splat(.{ 32, 256 })), .opts = .{ .scale = 1.0 } }}, .{});
    inline for (.{ .f16, .f32 }) |dtype| {
        try runCases(2, 8, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 17 }, .{ 1, 1 }, .{ 1, 3 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sink = &.{ 0, -std.math.inf(f32) } } }}, .{ .hkv = 1, .g = 2, .d = 32, .dtype = dtype });
    }
}

test "tcl paged attention single decode row needs no rearrangement" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(16, 32, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } } },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 1 },
    }, .{ .batch = 1 });
    inline for (.{ 257, 320 }) |max_pages| {
        try runCases(max_pages, 2 * max_pages, &.{.{
            .prefill = false,
            .seqs = &.{ .{ 1, @intCast(max_pages * 16 - 1) }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } },
        }}, .{ .batch = 1, .hkv = 8, .g = 4, .d = 128 });
    }
    inline for (.{ 5, 1025 }) |max_pages| {
        try runCases(max_pages, 2 * max_pages, &.{.{
            .prefill = false,
            .seqs = &.{ .{ 1, @intCast(max_pages * 48 - 1) }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } },
        }}, .{ .batch = 1, .hkv = 1, .g = 1, .d = 32, .page = 48 });
    }
}

test "tcl paged attention packs inactive leading sequences and odd batches" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(16, 32, &.{
        .{ .prefill = false, .seqs = &.{ .{ 0, 17 }, .{ 1, 63 }, .{ 0, 23 }, .{ 1, 65 } }, .padding = 2 },
        .{ .prefill = true, .seqs = &.{ .{ 0, 17 }, .{ 33, 64 }, .{ 0, 23 }, .{ 2, 3 } }, .padding = 3 },
    }, .{});
    try runCases(2, 8, &.{
        .{ .prefill = false, .seqs = &.{ .{ 0, 9 }, .{ 1, 17 }, .{ 1, 1 }, .{ 0, 0 } }, .padding = 1 },
    }, .{ .batch = 3, .hkv = 1, .g = 2, .d = 32 });
}

test "tcl paged attention masks inactive decode rows across all heads" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(32, 64, &.{.{
        .prefill = false,
        .seqs = &.{ .{ 1, 511 }, .{ 1, 504 }, .{ 1, 497 }, .{ 1, 490 }, .{ 0, 483 }, .{ 1, 476 }, .{ 1, 469 }, .{ 1, 462 } },
        .padding = 1,
    }}, .{ .batch = 8 });
}

test "tcl paged attention invalid pages cannot wrap into slot zero" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true, .padding_page = 1 << 28 },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true, .padding_page = std.math.maxInt(i32) },
    };
    try runCases(2, 8, &cases, .{ .hkv = 1, .g = 1, .d = 32 });
}

test "tcl paged attention emits decode and prefill kernels with and without sinks" {
    inline for (.{ false, true }) |decode| {
        inline for (.{ false, true }) |use_sink| {
            const cfg: Cfg = .{ .tokens = if (decode) 2 else 8, .sequences = 2, .b = if (decode) 2 else 3, .i = if (decode) 1 else prefill_block, .a = 32, .chunk = 16, .hkv = 2, .g = 4, .d = 32, .pages = 8, .pg = 16, .scale = 0.125, .decode = decode, .use_sink = use_sink };
            const one_shot = try OneShot.emit(std.testing.allocator, cfg);
            defer std.testing.allocator.free(one_shot);
            const flash = try Flash.emit(std.testing.allocator, cfg);
            defer std.testing.allocator.free(flash);
            for ([_][]const u8{ one_shot, flash }) |ir| {
                try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, ir, "\"tcl.dpe\""));
                try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<f32") != null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<bf16") != null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "propagate_sparse_axis_from_op = \"Gather\"") != null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "allow_external_operators") == null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "instruction_mem_budget") == null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "enable_tactic_pruning") == null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "lowering_mode") == null);
            }
            try std.testing.expect(std.mem.indexOf(u8, one_shot, "\"tcl.graph.for\"") == null);
            try std.testing.expect(std.mem.indexOf(u8, flash, "\"tcl.graph.for\"") != null);
        }
    }
}

test "tcl paged attention cache masking emits a BF16 select without query replication" {
    const Mask = tcl.Kernel(usize, .{
        .name = "cache_mask",
        .inputs = &.{ "values", "valid" },
        .outputs = &.{"out"},
        .run = struct {
            fn run(b: *tcl.Builder, _: usize) tcl.FinishError!void {
                const B = b.axis("B", 2);
                const A = b.axis("A", 64);
                const Hkv = b.axis("Hkv", 2);
                const D = b.axis("D", 32);
                const t = try b.declareArgs(.{
                    .values = .{ .dtype = .bf16, .axes = &.{ B, A, Hkv, D } },
                    .valid = .{ .dtype = .i32, .axes = &.{ B, A } },
                });
                b.ret(&.{try maskCacheValues(b, t.values, t.valid)});
            }
        }.run,
    });
    const ir = try Mask.emit(std.testing.allocator, 0);
    defer std.testing.allocator.free(ir);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "\"tcl.ve_select\""));
    try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<bf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<i32") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "#tcl.ve_opcode<\"mulf\">") == null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "#tcl.symbol<\"I\">") == null);

    const decode = try Decode.emit(std.testing.allocator, .{ .t = 1, .a = 2048, .group = 1, .hkv = 4, .g = 2, .d = 256, .pages = 1024, .pg = 16, .scale = 1.0, .is_causal = true, .window = 1024, .use_sink = false });
    defer std.testing.allocator.free(decode);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, decode, "\"tcl.dpe\""));
    // Only score masking emits `tcl.ve_select` (no redundant K/V `maskCacheValues` passes).
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, decode, "\"tcl.ve_select\""));
    // Unit scale (`scale == 1.0`, e.g. Gemma-4) skips redundant QK multiply; only `keyed` multiplies.
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, decode, "#tcl.ve_opcode<\"mulf\">"));
    try std.testing.expect(std.mem.indexOf(u8, decode, "tcl.fusible") != null);
    try std.testing.expect(std.mem.indexOf(u8, decode, "propagate_sparse_axis_from_op = \"Gather\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, decode, "\"tcl.graph.reshape\"") == null);

    const meta_s1 = try DecodeMeta.emit(std.testing.allocator, .{ .t = 1, .s = 1, .ap = 81, .pg = 16, .pages = 1024, .is_causal = true, .window = 1024 });
    defer std.testing.allocator.free(meta_s1);
    try std.testing.expect(std.mem.indexOf(u8, meta_s1, "#tcl.symbol<\"AP\">, #tcl.symbol<\"PG\">") != null);

    const hybrid = try HybridDecode.emit(std.testing.allocator, .{ .t = 1, .s = 1, .hp = 256, .nc = 15, .cp = 512, .pg = 16, .hkv = 2, .g = 8, .d = 512, .pages = 4096, .scale = 1.0, .is_causal = true });
    defer std.testing.allocator.free(hybrid);
    // Tail loop has 2 exps (`rescale`, `maskedExp`) and head has 2 exps (`alpha`, single `exps` — no double exp).
    try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, hybrid, "#tcl.ve_opcode<\"exp\">"));
    try std.testing.expect(std.mem.indexOf(u8, hybrid, "\"tcl.graph.reshape\"") == null);
}

test "tcl paged attention excludes poisoned unused cache entries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const seqs = [_][2]i32{ .{ 1, 17 }, .{ 1, 31 }, .{ 0, 0 }, .{ 0, 23 } };
    try runCases(8, 32, &.{
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .k },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .v },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .poison_value = std.math.inf(f32) },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .poison_value = -std.math.inf(f32) },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .poison_value = 1e30 },
        // A sink selects OneShot's compact decode softmax instead of Decode.
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .opts = .{ .scale = 0.2, .sink = &.{ 0, -std.math.inf(f32) } } },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .mask_all = true, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &.{ .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } }, .padding = 4, .poison = .both },
    }, .{ .hkv = 1, .g = 2, .d = 32 });

    const mixed = [_][2]i32{ .{ 37, 65 }, .{ 0, 19 }, .{ 1, 17 }, .{ 4, 2 } };
    try runCases(8, 32, &.{
        .{ .prefill = true, .seqs = &mixed, .padding = 3, .poison = .k },
        .{ .prefill = true, .seqs = &mixed, .padding = 3, .poison = .v },
        .{ .prefill = true, .seqs = &mixed, .padding = 3, .poison = .both, .opts = .{ .is_causal = false, .sliding_window = 17, .scale = 0.2, .sink = &.{ 0, -std.math.inf(f32) } } },
    }, .{ .hkv = 1, .g = 2, .d = 32 });

    const boundary = [_][2]i32{ .{ 37, 4097 }, .{ 0, 0 }, .{ 1, 4096 }, .{ 2, 17 } };
    try runCases(257, 1028, &.{
        .{ .prefill = true, .seqs = &boundary, .padding = 3, .poison = .both },
        .{ .prefill = true, .seqs = &boundary, .padding = 3, .poison = .both, .poison_value = std.math.inf(f32), .opts = .{ .is_causal = false, .sliding_window = 33, .scale = 0.2, .sink = &.{ 0, -std.math.inf(f32) } } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 17, .sink = &.{ 0, -std.math.inf(f32) } } },
    }, .{ .hkv = 1, .g = 2, .d = 32 });
    try runCases(86, 344, &.{.{
        .prefill = true,
        .seqs = &.{ .{ 3, 4033 }, .{ 1, 4032 }, .{ 0, 0 }, .{ 1, 4031 } },
        .padding = 1,
        .poison = .both,
        .poison_value = -std.math.inf(f32),
        .opts = .{ .sliding_window = 49 },
    }}, .{ .hkv = 1, .g = 1, .d = 32, .page = 48 });
}

test "tcl paged attention runs on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    inline for (.{ 16, 320 }) |max_pages| {
        const cases = if (max_pages == 16) [_]TestCase{
            .{ .prefill = true, .seqs = &.{ .{ 37, 200 }, .{ 1, 77 }, .{ 20, 20 }, .{ 0, 0 } } },
            .{ .prefill = false, .seqs = &.{ .{ 1, 250 }, .{ 1, 3 }, .{ 1, 64 }, .{ 1, 129 } } },
        } else [_]TestCase{
            .{ .prefill = true, .seqs = &.{ .{ 37, 4500 }, .{ 1, 77 }, .{ 70, 70 }, .{ 0, 0 } } },
            .{ .prefill = false, .seqs = &.{ .{ 1, 5000 }, .{ 1, 3 }, .{ 1, 4097 }, .{ 1, 129 } } },
        };
        try runCases(max_pages, 2 * max_pages, &cases, .{});
    }
}

test "tcl paged attention options and inactive queries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const sinks = [_]f32{ -std.math.inf(f32), -5, 0, 2, 8, -1, 1, 20 };
    const disabled: [8]f32 = @splat(-std.math.inf(f32));
    const mixed = [4][2]i32{ .{ 37, 200 }, .{ 0, 0 }, .{ 1, 77 }, .{ 20, 20 } };
    const cases = [_]TestCase{
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .sliding_window = 17, .scale = 0.2, .sink = &sinks } },
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .is_causal = false, .sliding_window = 17, .scale = 0.2, .sink = &sinks } },
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .is_causal = false, .sliding_window = 0 } },
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .sliding_window = 1, .sink = &disabled } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 73 }, .{ 1, 1 }, .{ 0, 17 } }, .padding = 2, .opts = .{ .sink = &sinks } },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 4 },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true, .opts = .{ .sink = &sinks } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 73 }, .{ 1, 20 }, .{ 0, 17 } }, .padding = 2, .opts = .{ .is_causal = false, .sliding_window = 17, .scale = 0.2, .sink = &sinks } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 73 }, .{ 1, 20 }, .{ 0, 17 } }, .padding = 2, .opts = .{ .sliding_window = 1, .sink = &disabled } },
    };
    try runCases(16, 32, &cases, .{});
}

test "tcl paged attention chunk boundaries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = true, .seqs = &.{ .{ 37, 4097 }, .{ 0, 0 }, .{ 1, 4096 }, .{ 2, 4095 } }, .padding = 7, .opts = .{ .is_causal = false, .sliding_window = 33, .scale = 0.2, .sink = &.{ 0, 10 } } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sliding_window = 17, .sink = &.{ -std.math.inf(f32), 0 } } },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 4 },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 4097 })), .mask_all = true, .opts = .{ .sink = &.{ -std.math.inf(f32), 0 } } },
    };
    try runCases(257, 514, &cases, .{ .hkv = 1, .g = 2, .d = 32 });
    try runCases(256, 512, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 0, 0 }, .{ 0, 0 } }, .padding = 2 }}, .{ .hkv = 1, .g = 1, .d = 32 });
    try runCases(86, 172, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 4079 }, .{ 1, 4080 }, .{ 1, 4081 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sliding_window = 49 } }}, .{ .hkv = 1, .g = 1, .d = 32, .page = 48 });
}

test "tcl paged attention preserves constant values across chunks" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = false, .seqs = &.{ .{ 1, 64 }, .{ 1, 65 }, .{ 1, 66 }, .{ 0, 0 } }, .padding = 1 },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1 },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sliding_window = 1, .sink = &.{0} } },
        .{ .prefill = true, .seqs = &.{ .{ 37, 4097 }, .{ 0, 0 }, .{ 1, 77 }, .{ 2, 2 } }, .padding = 3 },
    };
    try runCases(257, 514, &cases, .{ .hkv = 1, .g = 1, .d = 32, .uniform = true });
}

test "tcl paged attention chunked decode on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = false, .seqs = &.{ .{ 1, 64 }, .{ 1, 65 }, .{ 1, 66 }, .{ 0, 0 } }, .padding = 1 },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1 },
    };
    try runCases(257, 514, &cases, .{ .hkv = 1, .g = 1, .d = 32 });
}

test "tcl paged attention hybrid decode on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(2049, 2101, &.{
        .{ .prefill = false, .seqs = &.{.{ 1, 300 }}, .poison = .both },
        .{ .prefill = false, .seqs = &.{.{ 1, 4097 }}, .poison = .both },
        .{ .prefill = false, .seqs = &.{.{ 1, 32784 }}, .poison = .both, .poison_value = std.math.inf(f32) },
        .{ .prefill = false, .seqs = &.{.{ 0, 0 }}, .padding = 1, .poison = .both },
        .{ .prefill = false, .seqs = &.{.{ 1, 17 }}, .mask_all = true, .poison = .both },
    }, .{ .batch = 1, .hkv = 1, .g = 2, .d = 32 });
    try runCases(2049, 2101, &.{.{ .prefill = false, .seqs = &.{.{ 1, 32784 }}, .poison = .both }}, .{ .batch = 1, .hkv = 1, .g = 2, .d = 32, .uniform_scores = true, .spikes = &.{ 4095, 4096, 12287, 12288, 32783 } });
}

test "tcl paged attention flash decode of many tokens on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const seqs = [_][2]i32{ .{ 1, 32784 }, .{ 1, 4097 }, .{ 1, 1 }, .{ 0, 0 } } ++ @as([12][2]i32, @splat(.{ 1, 300 }));
    try runCases(2049, 2600, &.{
        .{ .prefill = false, .seqs = &seqs, .padding = 1, .poison = .both },
        .{ .prefill = false, .seqs = &seqs, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 1024 } },
        .{ .prefill = false, .seqs = &seqs, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 5000, .sink = &.{ 0, -std.math.inf(f32) } } },
    }, .{ .batch = 16, .hkv = 1, .g = 2, .d = 32 });
    try runCases(2049, 2700, &.{
        .{ .prefill = true, .seqs = &.{ .{ 37, 32784 }, .{ 5, 9000 } }, .padding = 2, .poison = .both, .opts = .{ .sliding_window = 1024 } },
        .{ .prefill = true, .seqs = &.{ .{ 70, 32784 }, .{ 0, 0 } }, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 3000 } },
    }, .{ .batch = 2, .hkv = 1, .g = 2, .d = 32 });
}

test "tcl paged attention uniform probabilities on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(257, 514, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 64 }, .{ 1, 65 }, .{ 1, 66 }, .{ 0, 0 } }, .padding = 1 }}, .{ .hkv = 1, .g = 1, .d = 32, .uniform_scores = true });
}

test "tcl paged attention llama8b tp2 flash prefill and decode on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(170, 200, &.{
        .{ .prefill = true, .seqs = &.{.{ 169, 169 }}, .padding = 599, .poison = .both },
        .{ .prefill = false, .seqs = &.{.{ 1, 170 }}, .poison = .both },
    }, .{ .batch = 1, .hkv = 4, .g = 4, .d = 128 });
}

fn runCases(comptime max_pages: usize, comptime num_pages: usize, cases: []const TestCase, comptime dims: TestDims) !void {
    const platform = zml.testing.env();
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const hkv = dims.hkv;
    const g = dims.g;
    const d = dims.d;
    const page = dims.page;
    const batch = dims.batch;
    var prng: std.Random.DefaultPrng = .init(7);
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
        const Mod = struct {
            pub fn forward(p: paged.Parameters, q: Tensor, k: Tensor, v: Tensor, opts: AttentionOptions) Tensor {
                return paged.pagedAttention(p, q, k, v, opts);
            }
        };
        const opts: AttentionOptions = .{
            .mask = .{ .standard = .{
                .causal = case.opts.is_causal,
                .sliding_window = if (case.opts.sliding_window > 0) @intCast(case.opts.sliding_window) else null,
            } },
            .scale = case.opts.scale,
            .sink = if (case.opts.sink != null) Tensor.init(.{ .h = hkv * g }, .f32) else null,
        };
        const v_t: Tensor = .init(k_t.shape(), dims.dtype);
        var exe = try zml.module.compile(allocator, io, Mod.forward, .{ params, q_t, k_t, v_t, opts }, platform, .{});
        defer exe.deinit();

        const q = try allocator.alloc(bf16, @intCast(tokens * hkv * g * d));
        defer allocator.free(q);
        for (q) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        var table: [batch][max_pages]i32 = @splat(@splat(case.padding_page));
        var seq_lens: [batch]i32 = undefined;
        var starts: [batch + 1]i32 = undefined;
        starts[0] = 0;
        var next_page: i32 = 0;
        for (case.seqs[0..batch], 0..) |s, seq| {
            seq_lens[seq] = s[1];
            starts[seq + 1] = starts[seq] + s[0];
            if (!case.mask_all) {
                for (0..@intCast(std.math.divCeil(i32, s[1], page) catch unreachable)) |p| {
                    table[seq][p] = @mod(next_page * 7, @as(i32, num_pages));
                    next_page += 1;
                }
            }
        }

        for (kc) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        for (vc, 0..) |*v, i| v.* = .fromF32(if (dims.uniform) @as(f32, @floatFromInt(i % d)) / d else r.floatNorm(f32));
        if (dims.spikes.len > 0) {
            for (case.seqs[0..batch], 0..) |seq, row| {
                for (0..@intCast(seq[1])) |key| {
                    const slot: usize = @intCast(table[row][key / page] * @as(i32, page) + @as(i32, @intCast(key % page)));
                    const spike = std.mem.indexOfScalar(usize, dims.spikes, key) != null;
                    @memset(vc[slot * hkv * d ..][0 .. hkv * d], bf16.fromF32(if (spike) 32768 else 0));
                }
            }
        }
        if (case.poison != .none) {
            const live = try allocator.alloc(bool, num_pages * page);
            defer allocator.free(live);
            @memset(live, false);
            for (case.seqs[0..batch], 0..) |s, seq| {
                if (s[0] == 0) continue;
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
                if (case.poison == .k or case.poison == .both) @memset(kc[start..][0 .. hkv * d], poison);
                if (case.poison == .v or case.poison == .both) @memset(vc[start..][0 .. hkv * d], poison);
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
            .mask = .{ .standard = {} },
            .sink = if (case.opts.sink) |s| try .fromBytes(io, platform, opts.sink.?.shape(), std.mem.sliceAsBytes(s)) else null,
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
            case.opts,
        );
        defer expected.free(allocator);
        try std.testing.expectEqual(dims.dtype, host.shape.dtype());
        attention_test.expectClose(expected, host) catch |err| {
            std.log.err("TCL attention fixture: {any}", .{case});
            return err;
        };
        const active_elements = if (case.mask_all) 0 else @as(usize, @intCast(starts[batch])) * hkv * g * d;
        for (active_elements..@intCast(tokens * hkv * g * d)) |index| try std.testing.expectEqual(@as(f32, 0), attention_test.floatAt(host, index));
        for (case.seqs[0..batch], 0..) |seq, index| {
            const empty_queries: usize = @intCast(@max(0, seq[0] - seq[1]));
            const begin: usize = @as(usize, @intCast(starts[index])) * hkv * g * d;
            for (begin..begin + empty_queries * hkv * g * d) |element| try std.testing.expectEqual(@as(f32, 0), attention_test.floatAt(host, element));
        }
    }
}

pub fn testBuffer(platform: *const zml.Platform, shape: zml.Shape, values: []const zml.floats.BFloat16) !zml.Buffer {
    const slice = try zml.Slice.alloc(std.testing.allocator, shape);
    defer slice.free(std.testing.allocator);
    switch (shape.dtype()) {
        .bf16 => @memcpy(slice.items(zml.floats.BFloat16), values),
        .f16 => for (slice.items(f16), values) |*out, value| {
            out.* = @floatCast(value.toF32());
        },
        .f32 => for (slice.items(f32), values) |*out, value| {
            out.* = value.toF32();
        },
        else => unreachable,
    }
    return .fromBytes(std.testing.io, platform, shape, slice.bytes);
}

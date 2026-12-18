const std = @import("std");

const zml = @import("zml/core");
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;

const metal = @import("metal.zig");
const sparse_attn = @import("sparse_attn.zig");

const SinkMode = enum {
    none,
    rank1_finite,
    rank1_disabled_neg_inf,
    rank2_mixed,
    rank2_finite,
};

const IndexPattern = enum {
    /// Mix of boundary positions, duplicates, `-1`, `seq_len`, and huge OOB.
    mixed,
    /// Invalid `-1` slots across initial chunks before valid tail slots.
    holes,
    /// Identical valid keys duplicated across split-K chunk boundaries.
    duplicates,
    /// Prefill-like: early rows mostly `-1`, later rows increasingly populated.
    prefill_sparse,
    /// Every slot invalid (`-1` or `>= seq_len`), with entire KV cache poisoned with NaN.
    all_invalid,
};

const TestCase = struct {
    name: []const u8,
    dtype: zml.DataType = .bf16,
    head_dim: usize = 128,
    hkv: usize = 2,
    hg: usize = 4,
    page_size: usize = 16,
    topk: usize = 65,
    /// Per-sequence query lengths (`0` denotes an empty sequence).
    q_lens: []const usize = &.{ 1, 1 },
    /// Per-sequence KV lengths (must match `q_lens.len`).
    kv_lens: []const usize = &.{ 65, 49 },
    /// Total padded query capacity (`>= sum(q_lens)`). `null` uses exact active count.
    token_capacity: ?usize = null,
    is_prefill: bool = false,
    shuffle_pages: bool = true,
    scale: ?f32 = null,
    sink: SinkMode = .none,
    pattern: IndexPattern = .mixed,
    /// Optional forced split count (bypasses `metal.pagedAttention` only when comparing splits).
    forced_splits: ?i32 = null,
    /// When true, also run `forced_splits = 1` and verify direct parity.
    check_split_parity: bool = false,

    fn batchSize(self: TestCase) usize {
        return self.q_lens.len;
    }

    fn activeTokens(self: TestCase) usize {
        var total: usize = 0;
        for (self.q_lens) |l| total += l;
        return total;
    }

    fn tokens(self: TestCase) usize {
        return self.token_capacity orelse @max(1, self.activeTokens());
    }

    fn numHeads(self: TestCase) usize {
        return self.hkv * self.hg;
    }

    fn maxSeqLenQ(self: TestCase) usize {
        var m: usize = 1;
        for (self.q_lens) |l| m = @max(m, l);
        return m;
    }

    fn maxPagesPerSeq(self: TestCase) usize {
        var max_kv: usize = self.page_size;
        for (self.kv_lens) |l| max_kv = @max(max_kv, l);
        // Add one spare unused page so `-1` entries in `block_table` are always exercised.
        return (std.math.divCeil(usize, max_kv, self.page_size) catch unreachable) + 1;
    }
};

const HostFixture = struct {
    q_f32: []f32,
    k_f32: []f32,
    v_f32: []f32,
    indices: []i32,
    block_table: []i32,
    seq_lens: []i32,
    query_start_len: []i32,
    /// Either `[heads]` for rank-1 or `[tokens * heads]` for rank-2.
    sinks: []f32,
    max_pages: usize,
    total_pages: usize,

    fn init(allocator: std.mem.Allocator, c: TestCase) !HostFixture {
        const batch = c.batchSize();
        const toks = c.tokens();
        const heads = c.numHeads();
        const max_pages = c.maxPagesPerSeq();
        const total_pages = batch * max_pages;

        const f: HostFixture = .{
            .q_f32 = try allocator.alloc(f32, toks * heads * c.head_dim),
            .k_f32 = try allocator.alloc(f32, total_pages * c.page_size * c.hkv * c.head_dim),
            .v_f32 = try allocator.alloc(f32, total_pages * c.page_size * c.hkv * c.head_dim),
            .indices = try allocator.alloc(i32, toks * c.topk),
            .block_table = try allocator.alloc(i32, batch * max_pages),
            .seq_lens = try allocator.alloc(i32, batch),
            .query_start_len = try allocator.alloc(i32, batch + 1),
            .sinks = try allocator.alloc(f32, switch (c.sink) {
                .none, .rank1_finite, .rank1_disabled_neg_inf => heads,
                .rank2_finite, .rank2_mixed => toks * heads,
            }),
            .max_pages = max_pages,
            .total_pages = total_pages,
        };

        var rng = std.Random.DefaultPrng.init(42 + @as(u64, c.head_dim) * 13 + @as(u64, c.topk) * 7);
        const random = rng.random();
        for (f.q_f32) |*v| v.* = quantizeScalar(random.float(f32) * 2.0 - 1.0, c.dtype);
        for (f.k_f32) |*v| v.* = quantizeScalar(random.float(f32) * 2.0 - 1.0, c.dtype);
        for (f.v_f32) |*v| v.* = quantizeScalar(random.float(f32) * 2.0 - 1.0, c.dtype);

        switch (c.sink) {
            .none => @memset(f.sinks, 0.0),
            .rank1_finite => {
                for (f.sinks, 0..) |*s, h| s.* = @as(f32, @floatFromInt(@as(i32, @intCast(h % 5)) - 2)) * 0.75;
            },
            .rank1_disabled_neg_inf => @memset(f.sinks, -std.math.inf(f32)),
            .rank2_finite => {
                for (0..toks) |t| {
                    for (0..heads) |h| {
                        f.sinks[t * heads + h] = @as(f32, @floatFromInt(@as(i32, @intCast((t * 3 + h) % 7)) - 3)) * 0.6;
                    }
                }
            },
            .rank2_mixed => {
                for (0..toks) |t| {
                    for (0..heads) |h| {
                        f.sinks[t * heads + h] = if ((t + h) % 2 == 0)
                            -std.math.inf(f32)
                        else
                            @as(f32, @floatFromInt(@as(i32, @intCast((t * 5 + h) % 5)) - 2)) * 0.8;
                    }
                }
            },
        }

        // Poison entire cache with NaNs initially; only live physical token slots get finite data.
        @memset(f.k_f32, std.math.nan(f32));
        @memset(f.v_f32, std.math.nan(f32));
        @memset(f.block_table, -1);
        @memset(f.indices, -1);

        f.query_start_len[0] = 0;
        for (0..batch) |s| {
            const qlen = c.q_lens[s];
            const kvlen = c.kv_lens[s];
            f.seq_lens[s] = @intCast(kvlen);
            f.query_start_len[s + 1] = f.query_start_len[s] + @as(i32, @intCast(qlen));

            const live_pages = if (kvlen == 0) 0 else std.math.divCeil(usize, kvlen, c.page_size) catch unreachable;
            for (0..live_pages) |p| {
                f.block_table[s * max_pages + p] = @intCast(s * max_pages + p);
            }
            if (c.shuffle_pages and live_pages > 1) {
                random.shuffle(i32, f.block_table[s * max_pages ..][0..live_pages]);
            }

            // Populate finite K/V only for valid logical positions [0, kvlen).
            if (c.pattern != .all_invalid) {
                for (0..kvlen) |pos| {
                    const phys_page: usize = @intCast(f.block_table[s * max_pages + pos / c.page_size]);
                    const in_page = pos % c.page_size;
                    const base = (phys_page * c.page_size + in_page) * c.hkv * c.head_dim;
                    for (0..c.hkv * c.head_dim) |j| {
                        f.k_f32[base + j] = quantizeScalar(random.float(f32) * 2.0 - 1.0, c.dtype);
                        f.v_f32[base + j] = quantizeScalar(random.float(f32) * 2.0 - 1.0, c.dtype);
                    }
                }
            }

            const q_start: usize = @intCast(f.query_start_len[s]);
            const q_end: usize = @intCast(f.query_start_len[s + 1]);
            for (q_start..q_end) |t| {
                const row = f.indices[t * c.topk ..][0..c.topk];
                if (c.pattern == .all_invalid) {
                    for (row, 0..) |*idx, j| {
                        idx.* = switch (j % 3) {
                            0 => -1,
                            1 => @as(i32, @intCast(kvlen)),
                            else => 999_999,
                        };
                    }
                } else if (kvlen == 0) {
                    // Deliberately put non-negative indices when seq_len == 0 to verify `< kv_len` guard.
                    for (row, 0..) |*idx, j| idx.* = @intCast(j % 4);
                } else {
                    const l: i32 = @intCast(kvlen);
                    switch (c.pattern) {
                        .mixed => {
                            const boundary = [_]i32{ 0, l - 1, @divTrunc(l, 2), -1, l, 0, -7, 999_999, @max(0, l - 2) };
                            for (row, 0..) |*idx, j| {
                                idx.* = if (j < boundary.len) boundary[j] else switch (j % 17) {
                                    0 => -1,
                                    1 => l,
                                    2 => 0,
                                    3 => -5,
                                    else => @intCast((j * 37 + t * 13 + s * 7) % kvlen),
                                };
                            }
                        },
                        .holes => {
                            @memset(row, -1);
                            // Put OOB and negative values across early chunks, valid keys only in later chunks.
                            if (c.topk > 5) row[5] = l + 10;
                            if (c.topk > 33) row[33] = -9;
                            const first_valid = @min(c.topk - 1, 200);
                            row[first_valid] = @intCast((t * 3) % kvlen);
                            row[c.topk - 1] = @intCast((kvlen - 1 - (t % kvlen)));
                            if (c.topk > 210) row[210] = 0;
                        },
                        .duplicates => {
                            // Repeat the same positions across split-K chunk boundaries (multiples of 32).
                            const p0: i32 = 0;
                            const p1: i32 = @max(0, l - 1);
                            const p2: i32 = @divTrunc(l, 2);
                            for (row, 0..) |*idx, j| {
                                idx.* = switch (j % 5) {
                                    0, 1 => p0,
                                    2 => p1,
                                    3 => p2,
                                    else => -1,
                                };
                            }
                        },
                        .prefill_sparse => {
                            @memset(row, -1);
                            // Early query rows have very few valid entries (almost all chunks skipped);
                            // later rows fill progressively more slots.
                            const local_t = t - q_start;
                            const num_valid = if (local_t == 0) 0 else @min(c.topk, local_t * 19 + 3);
                            for (0..num_valid) |j| {
                                const slot = (j * 29 + local_t) % c.topk;
                                row[slot] = @intCast((j * 11 + local_t * 5) % kvlen);
                            }
                        },
                        .all_invalid => unreachable,
                    }
                }
            }
        }

        // Poison inactive padding query rows with NaNs to verify they are zeroed without touching Q.
        const active = c.activeTokens();
        if (active < toks) {
            @memset(f.q_f32[active * heads * c.head_dim ..], std.math.nan(f32));
            // Also give padding rows bogus indices that would OOB if accessed.
            @memset(f.indices[active * c.topk ..], 123_456);
        }

        return f;
    }

    fn sinkValue(self: HostFixture, c: TestCase, token: usize, head: usize) ?f64 {
        const raw: f32 = switch (c.sink) {
            .none => return null,
            .rank1_finite, .rank1_disabled_neg_inf => self.sinks[head],
            .rank2_finite, .rank2_mixed => self.sinks[token * c.numHeads() + head],
        };
        if (!std.math.isFinite(raw)) return null;
        return @floatCast(raw);
    }

    fn kvOffset(self: HostFixture, c: TestCase, seq: usize, pos: usize, ikv: usize) usize {
        const phys_page: usize = @intCast(self.block_table[seq * self.max_pages + pos / c.page_size]);
        return ((phys_page * c.page_size + pos % c.page_size) * c.hkv + ikv) * c.head_dim;
    }
};

fn quantizeScalar(x: f32, dtype: zml.DataType) f32 {
    return switch (dtype) {
        .bf16 => zml.floats.BFloat16.fromF32(x).toF32(),
        .f16 => @as(f32, @floatCast(@as(f16, @floatCast(x)))),
        else => unreachable,
    };
}

fn computeReferenceRow(
    c: TestCase,
    f: HostFixture,
    seq: usize,
    token: usize,
    head: usize,
    scores: []f64,
    valid_flags: []bool,
    out: []f64,
) void {
    @memset(out, 0.0);
    const kv_len: i32 = f.seq_lens[seq];
    if (kv_len <= 0) return;

    const scale: f64 = @floatCast(c.scale orelse (1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim)))));
    const ikv = head / c.hg;
    const q_row = f.q_f32[(token * c.numHeads() + head) * c.head_dim ..][0..c.head_dim];
    const idx_row = f.indices[token * c.topk ..][0..c.topk];

    var max_score: f64 = -std.math.inf(f64);
    var any_valid = false;
    for (idx_row, 0..) |pos, j| {
        if (pos < 0 or pos >= kv_len) {
            valid_flags[j] = false;
            scores[j] = -std.math.inf(f64);
            continue;
        }
        valid_flags[j] = true;
        any_valid = true;
        const k_off = f.kvOffset(c, seq, @intCast(pos), ikv);
        const k_row = f.k_f32[k_off..][0..c.head_dim];
        var dot: f64 = 0.0;
        for (q_row, k_row) |qv, kv| dot += @as(f64, qv) * @as(f64, kv);
        const sc = dot * scale;
        scores[j] = sc;
        max_score = @max(max_score, sc);
    }

    // Empty selection always yields 0.0 regardless of sink.
    if (!any_valid) return;

    const sink_opt = f.sinkValue(c, token, head);
    if (sink_opt) |s| max_score = @max(max_score, s);

    var denom: f64 = if (sink_opt) |s| @exp(s - max_score) else 0.0;
    for (idx_row, 0..) |pos, j| {
        if (!valid_flags[j]) continue;
        const w = @exp(scores[j] - max_score);
        denom += w;
        const v_off = f.kvOffset(c, seq, @intCast(pos), ikv);
        const v_row = f.v_f32[v_off..][0..c.head_dim];
        for (out, v_row) |*o, vv| o.* += w * @as(f64, vv);
    }
    if (denom > 0.0) {
        for (out) |*o| o.* /= denom;
    }
}

const Inputs = struct {
    q: zml.Tensor,
    k: zml.Tensor,
    v: zml.Tensor,
    indices: zml.Tensor,
    block_table: zml.Tensor,
    seq_lens: zml.Tensor,
    query_start_len: zml.Tensor,
    sinks: zml.Tensor,

    fn init(c: TestCase) Inputs {
        const toks = c.tokens();
        const batch = c.batchSize();
        const max_pages = c.maxPagesPerSeq();
        return .{
            .q = .init(.{ .b = toks, .hkv = c.hkv, .hg = c.hg, .hd = c.head_dim }, c.dtype),
            .k = .init(.{ .page = batch * max_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.head_dim }, c.dtype),
            .v = .init(.{ .page = batch * max_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.head_dim }, c.dtype),
            .indices = .init(.{ .b = toks, .topk = c.topk }, .i32),
            .block_table = .init(.{ .b = batch, .p = max_pages }, .i32),
            .seq_lens = .init(.{ .b = batch }, .i32),
            .query_start_len = .init(.{ .b = batch + 1 }, .i32),
            .sinks = switch (c.sink) {
                .none, .rank1_finite, .rank1_disabled_neg_inf => .init(.{ .h = c.numHeads() }, .f32),
                .rank2_finite, .rank2_mixed => .init(.{ .b = toks, .h = c.numHeads() }, .f32),
            },
        };
    }
};

fn forwardPublic(i: Inputs, c: TestCase) zml.Tensor {
    const params: metal.Parameters = .{
        .block_table = i.block_table,
        .seq_lens = i.seq_lens,
        .query_start_len = i.query_start_len,
        .options_ = .{
            .batch_size = c.batchSize(),
            .max_num_pages = c.maxPagesPerSeq(),
            .max_seqlen_q = c.maxSeqLenQ(),
            .is_prefill = c.is_prefill,
        },
    };
    const opts: AttentionOptions = .{
        .mask = .{ .indices = i.indices },
        .scale = c.scale,
        .sink = if (c.sink == .none) null else i.sinks,
    };
    return metal.pagedAttention(params, i.q, i.k, i.v, opts);
}

fn forwardForcedSplits(i: Inputs, c: TestCase, forced_splits: i32) zml.Tensor {
    const qh = i.q.merge(.{ .h = .{ .hkv, .hg } }).transpose(.{ .b, .h, .hd });
    const kc = i.k.transpose(.{ .page, .k_chunk, .hkv, .hd });
    const vc = i.v.transpose(.{ .page, .k_chunk, .hkv, .hd });
    const scale = c.scale orelse (1.0 / @sqrt(@as(f32, @floatFromInt(c.head_dim))));
    const sinks: ?zml.Tensor = if (c.sink == .none) null else switch (i.sinks.rank()) {
        1 => i.sinks.convert(.f32).withTags(.{.h}).broad(.init(.{ .b = qh.dim(.b), .h = qh.dim(.h) }, .f32)),
        else => i.sinks.convert(.f32).transpose(.{ .b, .h }),
    };
    const out = sparse_attn.call(qh, kc, vc, i.indices.transpose(.{ .b, .topk }), i.block_table, i.seq_lens, i.query_start_len, .{
        .scale = scale,
        .sinks = sinks,
        .forced_splits = forced_splits,
    });
    return out.splitAxis(.h, .{ .hkv = c.hkv, .hg = .auto }).transpose(i.q.shape());
}

fn uploadFloatTensor(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, shape: zml.Shape, src: []const f32) !zml.Buffer {
    return switch (shape.dtype()) {
        .bf16 => blk: {
            const buf = try allocator.alloc(zml.floats.BFloat16, src.len);
            defer allocator.free(buf);
            for (buf, src) |*d, s| d.* = .fromF32(s);
            break :blk try .fromBytes(io, platform, shape, std.mem.sliceAsBytes(buf));
        },
        .f16 => blk: {
            const buf = try allocator.alloc(f16, src.len);
            defer allocator.free(buf);
            for (buf, src) |*d, s| d.* = @floatCast(s);
            break :blk try .fromBytes(io, platform, shape, std.mem.sliceAsBytes(buf));
        },
        else => unreachable,
    };
}

fn uploadInputs(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, spec: Inputs, f: HostFixture) !zml.Bufferized(Inputs) {
    var result: zml.Bufferized(Inputs) = undefined;
    var initialized: usize = 0;
    errdefer {
        if (initialized > 0) result.q.deinit();
        if (initialized > 1) result.k.deinit();
        if (initialized > 2) result.v.deinit();
        if (initialized > 3) result.indices.deinit();
        if (initialized > 4) result.block_table.deinit();
        if (initialized > 5) result.seq_lens.deinit();
        if (initialized > 6) result.query_start_len.deinit();
        if (initialized > 7) result.sinks.deinit();
    }
    result.q = try uploadFloatTensor(allocator, io, platform, spec.q.shape(), f.q_f32);
    initialized += 1;
    result.k = try uploadFloatTensor(allocator, io, platform, spec.k.shape(), f.k_f32);
    initialized += 1;
    result.v = try uploadFloatTensor(allocator, io, platform, spec.v.shape(), f.v_f32);
    initialized += 1;
    result.indices = try .fromBytes(io, platform, spec.indices.shape(), std.mem.sliceAsBytes(f.indices));
    initialized += 1;
    result.block_table = try .fromBytes(io, platform, spec.block_table.shape(), std.mem.sliceAsBytes(f.block_table));
    initialized += 1;
    result.seq_lens = try .fromBytes(io, platform, spec.seq_lens.shape(), std.mem.sliceAsBytes(f.seq_lens));
    initialized += 1;
    result.query_start_len = try .fromBytes(io, platform, spec.query_start_len.shape(), std.mem.sliceAsBytes(f.query_start_len));
    initialized += 1;
    result.sinks = try .fromBytes(io, platform, spec.sinks.shape(), std.mem.sliceAsBytes(f.sinks));
    initialized += 1;
    return result;
}

fn sliceToF32(allocator: std.mem.Allocator, slice: zml.Slice, dtype: zml.DataType) ![]f32 {
    return switch (dtype) {
        .bf16 => blk: {
            const items = slice.items(zml.floats.BFloat16);
            const out = try allocator.alloc(f32, items.len);
            for (out, items) |*d, s| d.* = s.toF32();
            break :blk out;
        },
        .f16 => blk: {
            const items = slice.items(f16);
            const out = try allocator.alloc(f32, items.len);
            for (out, items) |*d, s| d.* = @floatCast(s);
            break :blk out;
        },
        else => unreachable,
    };
}

fn verifyAgainstReference(allocator: std.mem.Allocator, c: TestCase, f: HostFixture, actual: []const f32) !void {
    const heads = c.numHeads();
    const active = c.activeTokens();
    const toks = c.tokens();
    const scores = try allocator.alloc(f64, c.topk);
    defer allocator.free(scores);
    const valid_flags = try allocator.alloc(bool, c.topk);
    defer allocator.free(valid_flags);
    const expected = try allocator.alloc(f64, c.head_dim);
    defer allocator.free(expected);

    const abs_tol: f64 = if (c.dtype == .bf16) 0.005 else 0.002;
    const rel_tol: f64 = if (c.dtype == .bf16) 0.02 else 0.005;

    var failures: usize = 0;
    for (0..c.batchSize()) |seq| {
        const q_start: usize = @intCast(f.query_start_len[seq]);
        const q_end: usize = @intCast(f.query_start_len[seq + 1]);
        for (q_start..q_end) |t| {
            for (0..heads) |h| {
                computeReferenceRow(c, f, seq, t, h, scores, valid_flags, expected);
                const base = (t * heads + h) * c.head_dim;
                for (expected, actual[base..][0..c.head_dim], 0..) |want, got_f32, d| {
                    const got: f64 = @floatCast(got_f32);
                    const err = @abs(want - got);
                    const tol = abs_tol + rel_tol * @abs(want);
                    if (!std.math.isFinite(got) or err > tol) {
                        if (failures < 5) {
                            std.debug.print("FAIL [{s}] seq={d} tok={d} head={d} dim={d}: want={d:.6} got={d:.6} err={d:.6}\n", .{
                                c.name, seq, t, h, d, want, got, err,
                            });
                        }
                        failures += 1;
                    }
                }
            }
        }
    }

    // Padding rows must be exact finite 0.0.
    for (active..toks) |t| {
        const base = t * heads * c.head_dim;
        for (actual[base..][0 .. heads * c.head_dim], 0..) |v, j| {
            if (!std.math.isFinite(v) or v != 0.0) {
                if (failures < 5) {
                    std.debug.print("FAIL [{s}] padding tok={d} off={d}: expected 0.0, got {d}\n", .{ c.name, t, j, v });
                }
                failures += 1;
            }
        }
    }

    if (failures > 0) return error.TestExpectedEqual;
}

fn runCase(c: TestCase) !void {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const fixture = try HostFixture.init(arena, c);
    const spec = Inputs.init(c);
    var buffers = try uploadInputs(allocator, io, platform, spec, fixture);
    defer zml.Buffer.deinitAll(Inputs, &buffers);

    const exe = if (c.forced_splits) |forced|
        try platform.compileFn(allocator, io, forwardForcedSplits, .{ spec, c, forced }, .{})
    else
        try platform.compileFn(allocator, io, forwardPublic, .{ spec, c }, .{});
    defer exe.deinit();

    var output = try exe.eval(allocator, io, .{buffers});
    defer output.deinit();
    var host = try output.toSliceAlloc(allocator, io);
    defer host.free(allocator);

    const actual = try sliceToF32(arena, host, c.dtype);
    try verifyAgainstReference(arena, c, fixture, actual);

    if (c.check_split_parity) {
        const single_exe = try platform.compileFn(allocator, io, forwardForcedSplits, .{ spec, c, @as(i32, 1) }, .{});
        defer single_exe.deinit();
        var single_out = try single_exe.eval(allocator, io, .{buffers});
        defer single_out.deinit();
        var single_host = try single_out.toSliceAlloc(allocator, io);
        defer single_host.free(allocator);
        const single_f32 = try sliceToF32(arena, single_host, c.dtype);

        const parity_tol: f32 = if (c.dtype == .bf16) 0.008 else 0.002;
        for (actual, single_f32, 0..) |a, b_val, idx| {
            if (!std.math.isFinite(a) or !std.math.isFinite(b_val) or @abs(a - b_val) > parity_tol + 0.01 * @abs(b_val)) {
                std.debug.print("PARITY FAIL [{s}] idx={d}: multi={d:.6} single={d:.6}\n", .{ c.name, idx, a, b_val });
                return error.TestExpectedEqual;
            }
        }
    }
}

test "Qwen4 realistic sparse paged attention shapes (decode, spec-verify, prefill)" {
    const suite = [_]TestCase{
        .{
            .name = "qwen4_decode_t1_topk2051",
            .dtype = .bf16,
            .head_dim = 256,
            .hkv = 2,
            .hg = 8,
            .page_size = 16,
            .topk = 2051,
            .q_lens = &.{1},
            .kv_lens = &.{4097},
            .sink = .rank1_finite,
            .check_split_parity = true,
        },
        .{
            .name = "qwen4_spec_verify_t8_topk2051",
            .dtype = .bf16,
            .head_dim = 256,
            .hkv = 2,
            .hg = 8,
            .page_size = 16,
            .topk = 2051,
            .q_lens = &.{8},
            .kv_lens = &.{4097},
            .is_prefill = true,
            .sink = .rank2_finite,
        },
        .{
            .name = "qwen4_prefill_t32_sparse_topk2051",
            .dtype = .bf16,
            .head_dim = 256,
            .hkv = 2,
            .hg = 8,
            .page_size = 16,
            .topk = 2051,
            .q_lens = &.{32},
            .kv_lens = &.{2500},
            .is_prefill = true,
            .pattern = .prefill_sparse,
            .sink = .rank1_finite,
        },
    };
    for (suite) |c| try runCase(c);
}

test "DeepSeek-like MQA head_dim=512 sparse paged attention" {
    for ([_]zml.DataType{ .bf16, .f16 }) |dtype| {
        try runCase(.{
            .name = if (dtype == .bf16) "deepseek_mqa_d512_bf16" else "deepseek_mqa_d512_f16",
            .dtype = dtype,
            .head_dim = 512,
            .hkv = 1,
            .hg = 16,
            .page_size = 16,
            .topk = 513,
            .q_lens = &.{1},
            .kv_lens = &.{2049},
            .sink = .rank1_finite,
            .check_split_parity = true,
        });
    }
}

test "all fast head_dims in bf16 and f16 plus odd GQA groups" {
    for ([_]zml.DataType{ .bf16, .f16 }) |dtype| {
        for ([_]usize{ 32, 64, 128, 256, 512 }) |head_dim| {
            try runCase(.{
                .name = "fast_head_dim_matrix",
                .dtype = dtype,
                .head_dim = head_dim,
                .hkv = 2,
                .hg = 4,
                .page_size = 16,
                .topk = 129,
                .q_lens = &.{ 1, 1 },
                .kv_lens = &.{ 193, 97 },
                .sink = .rank1_finite,
            });
        }
    }

    const odd_groups = [_]TestCase{
        .{ .name = "odd_hg1_d32_bf16", .dtype = .bf16, .head_dim = 32, .hkv = 2, .hg = 1, .topk = 32, .q_lens = &.{1}, .kv_lens = &.{48} },
        .{ .name = "odd_hg3_d32_f16", .dtype = .f16, .head_dim = 32, .hkv = 2, .hg = 3, .topk = 65, .q_lens = &.{ 1, 2 }, .kv_lens = &.{ 80, 64 }, .is_prefill = true },
        .{ .name = "odd_hg5_d64_bf16", .dtype = .bf16, .head_dim = 64, .hkv = 2, .hg = 5, .topk = 97, .q_lens = &.{ 1, 3 }, .kv_lens = &.{ 120, 77 }, .is_prefill = true, .sink = .rank1_finite },
        .{ .name = "odd_hg19_d128_bf16", .dtype = .bf16, .head_dim = 128, .hkv = 1, .hg = 19, .topk = 129, .q_lens = &.{1}, .kv_lens = &.{257}, .sink = .rank1_finite },
        .{ .name = "odd_hg3_d512_f16", .dtype = .f16, .head_dim = 512, .hkv = 1, .hg = 3, .topk = 65, .q_lens = &.{1}, .kv_lens = &.{129}, .sink = .rank2_finite },
    };
    for (odd_groups) |c| try runCase(c);
}

test "general fallback head_dims in bf16 and f16" {
    for ([_]zml.DataType{ .bf16, .f16 }) |dtype| {
        for ([_]usize{ 1, 33, 96, 192 }) |head_dim| {
            try runCase(.{
                .name = "general_fallback_matrix",
                .dtype = dtype,
                .head_dim = head_dim,
                .hkv = 2,
                .hg = 3,
                .page_size = 16,
                .topk = 73,
                .q_lens = &.{ 2, 0, 1 },
                .kv_lens = &.{ 81, 0, 35 },
                .token_capacity = 5,
                .is_prefill = true,
                .sink = .rank2_mixed,
            });
        }
    }
    // Exercises the >512 head_dim array path in SparseGeneralPaged.
    try runCase(.{
        .name = "general_fallback_d576",
        .dtype = .bf16,
        .head_dim = 576,
        .hkv = 1,
        .hg = 2,
        .page_size = 16,
        .topk = 41,
        .q_lens = &.{1},
        .kv_lens = &.{49},
        .sink = .rank1_finite,
    });
}

test "holes, duplicates across split boundaries, scales, and non-pow2 page_size" {
    const suite = [_]TestCase{
        .{
            .name = "holes_multi_split_d128",
            .dtype = .bf16,
            .head_dim = 128,
            .hkv = 2,
            .hg = 4,
            .topk = 257,
            .q_lens = &.{1},
            .kv_lens = &.{129},
            .pattern = .holes,
            .sink = .rank1_finite,
            .check_split_parity = true,
        },
        .{
            .name = "holes_multi_split_d32_f16",
            .dtype = .f16,
            .head_dim = 32,
            .hkv = 1,
            .hg = 3,
            .topk = 257,
            .q_lens = &.{1},
            .kv_lens = &.{65},
            .pattern = .holes,
            .check_split_parity = true,
        },
        .{
            .name = "duplicates_across_splits_d256",
            .dtype = .bf16,
            .head_dim = 256,
            .hkv = 2,
            .hg = 4,
            .topk = 257,
            .q_lens = &.{1},
            .kv_lens = &.{129},
            .pattern = .duplicates,
            .sink = .rank1_finite,
            .check_split_parity = true,
        },
        .{
            .name = "negative_scale_d64",
            .dtype = .bf16,
            .head_dim = 64,
            .hkv = 2,
            .hg = 4,
            .topk = 129,
            .q_lens = &.{2},
            .kv_lens = &.{97},
            .is_prefill = true,
            .scale = -0.125,
            .sink = .rank1_finite,
        },
        .{
            .name = "zero_scale_with_sink_d128",
            .dtype = .bf16,
            .head_dim = 128,
            .hkv = 2,
            .hg = 4,
            .topk = 129,
            .q_lens = &.{1},
            .kv_lens = &.{65},
            .scale = 0.0,
            .sink = .rank1_finite,
            .check_split_parity = true,
        },
        .{
            .name = "zero_scale_no_sink_d33_general",
            .dtype = .f16,
            .head_dim = 33,
            .hkv = 1,
            .hg = 2,
            .topk = 41,
            .q_lens = &.{1},
            .kv_lens = &.{33},
            .scale = 0.0,
        },
        .{
            .name = "non_pow2_page_size6_d128",
            .dtype = .bf16,
            .head_dim = 128,
            .hkv = 2,
            .hg = 4,
            .page_size = 6,
            .topk = 65,
            .q_lens = &.{1},
            .kv_lens = &.{50},
            .sink = .rank1_finite,
        },
    };
    for (suite) |c| try runCase(c);
}

test "empty selections, zero seq_len, and disabled -inf sinks" {
    const sink_modes = [_]SinkMode{ .none, .rank1_finite, .rank1_disabled_neg_inf, .rank2_mixed };

    // All-invalid selections with NaN-poisoned KV caches across single-split, multi-split, and general paths.
    for (sink_modes) |sink| {
        try runCase(.{
            .name = "all_invalid_single_split",
            .head_dim = 128,
            .topk = 16,
            .q_lens = &.{1},
            .kv_lens = &.{65},
            .pattern = .all_invalid,
            .sink = sink,
        });
        try runCase(.{
            .name = "all_invalid_multi_split",
            .head_dim = 256,
            .topk = 257,
            .q_lens = &.{1},
            .kv_lens = &.{129},
            .pattern = .all_invalid,
            .sink = sink,
        });
        try runCase(.{
            .name = "all_invalid_general_d33",
            .head_dim = 33,
            .topk = 45,
            .q_lens = &.{1},
            .kv_lens = &.{65},
            .pattern = .all_invalid,
            .sink = sink,
        });
        // Active query row with seq_len == 0.
        try runCase(.{
            .name = "zero_seq_len_single_split",
            .head_dim = 64,
            .topk = 16,
            .q_lens = &.{1},
            .kv_lens = &.{0},
            .sink = sink,
        });
        try runCase(.{
            .name = "zero_seq_len_multi_split",
            .head_dim = 128,
            .topk = 257,
            .q_lens = &.{1},
            .kv_lens = &.{0},
            .sink = sink,
        });
        try runCase(.{
            .name = "zero_seq_len_general_d33",
            .head_dim = 33,
            .topk = 40,
            .q_lens = &.{1},
            .kv_lens = &.{0},
            .sink = sink,
        });
    }

    // Disabled -inf sink and mixed rank-2 finite/-inf sink WITH valid keys (single & multi split).
    for ([_]SinkMode{ .rank1_disabled_neg_inf, .rank2_mixed }) |sink| {
        try runCase(.{
            .name = "disabled_or_mixed_sink_valid_single",
            .head_dim = 128,
            .topk = 32,
            .q_lens = &.{ 2, 1 },
            .kv_lens = &.{ 65, 33 },
            .is_prefill = true,
            .sink = sink,
        });
        try runCase(.{
            .name = "disabled_or_mixed_sink_valid_multi",
            .head_dim = 256,
            .topk = 257,
            .q_lens = &.{ 2, 1 },
            .kv_lens = &.{ 129, 65 },
            .is_prefill = true,
            .sink = sink,
            .check_split_parity = true,
        });
    }
}

test "empty sequences, NaN padding rows, and mixed prefill + decode batch" {
    // Leading empty, prefill(5), middle empty, decode(1), prefill(3), trailing empty -> 9 active tokens, capacity 12.
    const q_lens = [_]usize{ 0, 5, 0, 1, 3, 0 };
    const kv_lens = [_]usize{ 0, 173, 0, 49, 257, 0 };

    const suite = [_]TestCase{
        .{
            .name = "mixed_batch_single_split_d128",
            .dtype = .bf16,
            .head_dim = 128,
            .hkv = 2,
            .hg = 4,
            .topk = 32,
            .q_lens = &q_lens,
            .kv_lens = &kv_lens,
            .token_capacity = 12,
            .is_prefill = true,
            .sink = .rank2_mixed,
        },
        .{
            .name = "mixed_batch_multi_split_d256_f16",
            .dtype = .f16,
            .head_dim = 256,
            .hkv = 2,
            .hg = 5,
            .topk = 257,
            .q_lens = &q_lens,
            .kv_lens = &kv_lens,
            .token_capacity = 12,
            .is_prefill = true,
            .sink = .rank2_finite,
            .check_split_parity = true,
        },
        .{
            .name = "mixed_batch_general_d96",
            .dtype = .bf16,
            .head_dim = 96,
            .hkv = 2,
            .hg = 3,
            .topk = 70,
            .q_lens = &q_lens,
            .kv_lens = &kv_lens,
            .token_capacity = 12,
            .is_prefill = true,
            .sink = .rank1_finite,
        },
        .{
            .name = "all_empty_sequences_padding_zeroed",
            .dtype = .bf16,
            .head_dim = 128,
            .hkv = 2,
            .hg = 4,
            .topk = 129,
            .q_lens = &.{ 0, 0 },
            .kv_lens = &.{ 0, 0 },
            .token_capacity = 3,
            .sink = .rank1_finite,
        },
    };
    for (suite) |c| try runCase(c);
}

test "single-split vs multi-split parity across all fast head_dims" {
    for ([_]usize{ 32, 64, 128, 256, 512 }) |head_dim| {
        try runCase(.{
            .name = "split_parity_forced8",
            .dtype = if (head_dim == 64 or head_dim == 256) .f16 else .bf16,
            .head_dim = head_dim,
            .hkv = 1,
            .hg = 5,
            .topk = 289,
            .q_lens = &.{ 1, 2 },
            .kv_lens = &.{ 193, 97 },
            .token_capacity = 4,
            .is_prefill = true,
            .sink = .rank2_mixed,
            .forced_splits = 8,
            .check_split_parity = true,
        });
    }
}

test "permuted tagged layouts and untagged rank-1 sink" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const c: TestCase = .{
        .name = "permuted_layouts",
        .dtype = .bf16,
        .head_dim = 128,
        .hkv = 2,
        .hg = 3,
        .page_size = 16,
        .topk = 73,
        .q_lens = &.{ 2, 1 },
        .kv_lens = &.{ 65, 33 },
        .is_prefill = true,
        .sink = .rank1_finite,
    };
    const fixture = try HostFixture.init(arena, c);
    const spec = Inputs.init(c);
    var buffers = try uploadInputs(allocator, io, platform, spec, fixture);
    defer zml.Buffer.deinitAll(Inputs, &buffers);

    const Mod = struct {
        fn forward(i: Inputs, tc: TestCase) zml.Tensor {
            const params: metal.Parameters = .{
                .block_table = i.block_table.transpose(.{ .p, .b }),
                .seq_lens = i.seq_lens,
                .query_start_len = i.query_start_len,
                .options_ = .{
                    .batch_size = tc.batchSize(),
                    .max_num_pages = tc.maxPagesPerSeq(),
                    .max_seqlen_q = tc.maxSeqLenQ(),
                    .is_prefill = tc.is_prefill,
                },
            };
            const q_perm = i.q.transpose(.{ .hkv, .b, .hd, .hg });
            const indices_perm = i.indices.transpose(.{ .topk, .b });
            const untagged_sink = i.sinks.reshape(.{tc.numHeads()});
            const out_perm = metal.pagedAttention(params, q_perm, i.k, i.v, .{
                .mask = .{ .indices = indices_perm },
                .sink = untagged_sink,
            });
            return out_perm.transpose(.{ .b, .hkv, .hg, .hd });
        }
    };

    const exe = try platform.compileFn(allocator, io, Mod.forward, .{ spec, c }, .{});
    defer exe.deinit();
    var output = try exe.eval(allocator, io, .{buffers});
    defer output.deinit();
    var host = try output.toSliceAlloc(allocator, io);
    defer host.free(allocator);
    const actual = try sliceToF32(arena, host, c.dtype);
    try verifyAgainstReference(arena, c, fixture, actual);
}

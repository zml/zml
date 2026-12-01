const std = @import("std");

const zml = @import("zml");
const flash_attention = @import("zml/kernels/flash_attention");

test "attention: q=1,qh=64,kh=8" {
    try testAttention(
        .init(.{ .q = 1, .h = 64, .hd = 64 }, .bf16),
        .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16),
        &.{63},
    );

    try testAttention(
        .init(.{ .q = 1, .h = 64, .hd = 64 }, .bf16),
        .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16),
        &.{36},
    );
}

test "attention: b=4,q=1,qh=64,kh=8" {
    // Full attention
    try testAttention(
        .init(.{ .b = 4, .q = 1, .h = 64, .hd = 64 }, .bf16),
        .init(.{ .b = 4, .k = 64, .h = 8, .hd = 64 }, .bf16),
        &.{ 63, 63, 63, 63 },
    );

    // Partial attention
    try testAttention(
        .init(.{ .b = 4, .q = 1, .h = 64, .hd = 64 }, .bf16),
        .init(.{ .b = 4, .k = 64, .h = 8, .hd = 64 }, .bf16),
        &.{ 61, 57, 23, 63 },
    );
}

test "attention: q=1,qh=8,kh=8" {
    try testAttention(
        .init(.{ .q = 1, .h = 8, .hd = 64 }, .bf16),
        .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16),
        &.{62},
    );
    try testAttention(
        .init(.{ .q = 1, .h = 8, .hd = 64 }, .bf16),
        .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16),
        &.{63},
    );
}

test "attention: q=1,k=4096,qh=32,kh=8,hd=128" {
    try testAttention(
        .init(.{ .q = 1, .h = 32, .hd = 128 }, .bf16),
        .init(.{ .k = 4096, .h = 8, .hd = 128 }, .bf16),
        &.{3000},
    );
}

test "attention: q=1,k=1000,qh=8,kh=2,hd=32" {
    try testAttention(
        .init(.{ .q = 1, .h = 8, .hd = 32 }, .bf16),
        .init(.{ .k = 1000, .h = 2, .hd = 32 }, .bf16),
        &.{900},
    );
}

test "attention: q=8,qh=64,kh=8" {
    try testAttention(
        .init(.{ .q = 8, .h = 64, .hd = 64 }, .bf16),
        .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16),
        &.{56},
    );
}

test "attention: prefill, q=k=300,qh=8,kh=4" {
    // Neither length is a multiple of the query (128) or key (64) tiles.
    try testAttention(
        .init(.{ .q = 300, .h = 8, .hd = 128 }, .bf16),
        .init(.{ .k = 300, .h = 4, .hd = 128 }, .bf16),
        &.{0},
    );
}

test "attention: prefill, q=200,k=1000,qh=4,kh=4,hd=64" {
    // Queries start at 800: every query tile sees full key tiles before the diagonal.
    try testAttention(
        .init(.{ .q = 200, .h = 4, .hd = 64 }, .bf16),
        .init(.{ .k = 1000, .h = 4, .hd = 64 }, .bf16),
        &.{800},
    );
}

test "attention: prefill, q=k=200,qh=4,kh=2,hd=32" {
    // Rows of 32 features only hold 4 16-byte vectors: the shared memory swizzle must stay inside them.
    try testAttention(
        .init(.{ .q = 200, .h = 4, .hd = 32 }, .bf16),
        .init(.{ .k = 200, .h = 2, .hd = 32 }, .bf16),
        &.{0},
    );
}

test "attention: prefill, q=k=130,qh=4,kh=2,hd=256" {
    try testAttention(
        .init(.{ .q = 130, .h = 4, .hd = 256 }, .bf16),
        .init(.{ .k = 130, .h = 2, .hd = 256 }, .bf16),
        &.{0},
    );
}

test "attention: prefill, b=2,q=150,k=300,qh=4,kh=2" {
    try testAttention(
        .init(.{ .b = 2, .q = 150, .h = 4, .hd = 128 }, .bf16),
        .init(.{ .b = 2, .k = 300, .h = 2, .hd = 128 }, .bf16),
        &.{ 150, 100 },
    );
}

test "attention: non-causal prefill, q=k=300,qh=8,kh=4" {
    try testAttentionOpts(
        .init(.{ .q = 300, .h = 8, .hd = 128 }, .bf16),
        .init(.{ .k = 300, .h = 4, .hd = 128 }, .bf16),
        &.{0},
        .{ .causal = false },
    );
}

test "attention: non-causal prefill, b=2,q=200,k=1000,qh=4,kh=4,hd=64" {
    // Queries are a suffix of the keys, as for the image tokens of a joint text/image attention.
    try testAttentionOpts(
        .init(.{ .b = 2, .q = 200, .h = 4, .hd = 64 }, .bf16),
        .init(.{ .b = 2, .k = 1000, .h = 4, .hd = 64 }, .bf16),
        &.{ 0, 0 },
        .{ .causal = false },
    );
}

test "attention: non-causal prefill, more queries than keys, q=300,k=100,qh=4,kh=2" {
    try testAttentionOpts(
        .init(.{ .q = 300, .h = 4, .hd = 128 }, .bf16),
        .init(.{ .k = 100, .h = 2, .hd = 128 }, .bf16),
        &.{0},
        .{ .causal = false },
    );
}

test "attention: non-causal decode ignores token_index, q=1,k=1000,qh=64,kh=8" {
    try testAttentionOpts(
        .init(.{ .q = 1, .h = 64, .hd = 64 }, .bf16),
        .init(.{ .k = 1000, .h = 8, .hd = 64 }, .bf16),
        &.{5},
        .{ .causal = false },
    );
}

test "attention: prefill hd=512 and f16 hd=64" {
    // Exercises M5 NAX (BQ=64 for hd<=256, BQ=32 2x2 D-split for hd=512) and M1-M4 Steel fallback.
    try testAttention(
        .init(.{ .q = 130, .h = 16, .hd = 64 }, .f16),
        .init(.{ .k = 130, .h = 2, .hd = 64 }, .f16),
        &.{0},
    );
    try testAttention(
        .init(.{ .q = 70, .h = 8, .hd = 512 }, .bf16),
        .init(.{ .k = 100, .h = 2, .hd = 512 }, .bf16),
        &.{30},
    );
}

test "attention: metal sliding window, f16, and live query truncation" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const q_len: i64 = 96;
    const k_len: i64 = 160;
    const live_q: u32 = 75;
    const start_pos: u32 = 40;
    const window: i32 = 32;

    const Cases = [_]struct { hd: i64, dt: zml.DataType, win: i32 }{
        .{ .hd = 64, .dt = .bf16, .win = window },
        .{ .hd = 128, .dt = .bf16, .win = window },
        .{ .hd = 256, .dt = .bf16, .win = window },
        .{ .hd = 512, .dt = .bf16, .win = window },
        .{ .hd = 128, .dt = .f16, .win = -1 },
        .{ .hd = 256, .dt = .f16, .win = window },
        .{ .hd = 512, .dt = .f16, .win = -1 },
    };

    for (Cases) |c| {
        const hd = c.hd;
        const q_shape: zml.Shape = .init(.{ .q = q_len, .h = 8, .hd = hd }, c.dt);
        const k_shape: zml.Shape = .init(.{ .k = k_len, .h = 2, .hd = hd }, c.dt);
        const ti_shape: zml.Shape = .init(.{}, .u32);

        var q = try attentionTestInput(q_shape, 101 + @as(u64, @intCast(hd)));
        defer q.deinit();
        var k = try attentionTestInput(k_shape, 202 + @as(u64, @intCast(hd)));
        defer k.deinit();
        var v = try attentionTestInput(k_shape, 303 + @as(u64, @intCast(hd)));
        defer v.deinit();
        var ti = try zml.Buffer.scalar(io, platform, start_pos, .u32);
        defer ti.deinit();

        const meta: flash_attention.metal.Metadata = .init();
        var meta_d: zml.Bufferized(flash_attention.metal.Metadata) = .{
            .num_tokens = try zml.Buffer.scalar(io, platform, live_q, .u32),
        };
        defer flash_attention.metal.Metadata.deinitBuffer(&meta_d);

        const KernelCall = struct {
            fn run(q_: zml.Tensor, k_: zml.Tensor, v_: zml.Tensor, pos_: zml.Tensor, m_: flash_attention.metal.Metadata, w_: i32) zml.Tensor {
                return flash_attention.metal.attentionOpts(q_, k_, v_, pos_, m_, .{ .causal = true, .sliding_window = w_ });
            }
        };

        const exe = try platform.compileFn(allocator, io, KernelCall.run, .{
            zml.Tensor.fromShape(q_shape),
            zml.Tensor.fromShape(k_shape),
            zml.Tensor.fromShape(k_shape),
            zml.Tensor.fromShape(ti_shape),
            meta,
            c.win,
        }, .{ .program_name = "fa_metal_window" });
        defer exe.deinit();

        var out_d = try exe.eval(allocator, io, .{ q, k, v, ti, meta_d });
        defer out_d.deinit();
        const out_h = try out_d.toSliceAlloc(allocator, io);
        defer out_h.free(allocator);
        const q_h = try q.toSliceAlloc(allocator, io);
        defer q_h.free(allocator);
        const k_h = try k.toSliceAlloc(allocator, io);
        defer k_h.free(allocator);
        const v_h = try v.toSliceAlloc(allocator, io);
        defer v_h.free(allocator);

        const readEl = struct {
            fn f(s: zml.Slice, idx: usize) f64 {
                return switch (s.shape.dtype()) {
                    .bf16 => s.items(zml.floats.BFloat16)[idx].toF32(),
                    .f16 => @floatCast(s.items(f16)[idx]),
                    else => unreachable,
                };
            }
        }.f;

        const nh: usize = 8;
        const nkv: usize = 2;
        const d: usize = @intCast(hd);
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(d)));
        const scores = try allocator.alloc(f64, @intCast(k_len));
        defer allocator.free(scores);

        for (0..@as(usize, @intCast(q_len))) |qi| {
            for (0..nh) |h| {
                const kvh = h / (nh / nkv);
                if (qi >= live_q) {
                    for (0..d) |di| {
                        const actual = readEl(out_h, (qi * nh + h) * d + di);
                        try std.testing.expectEqual(@as(f64, 0.0), actual);
                    }
                    continue;
                }
                const q_abs: i64 = @as(i64, start_pos) + @as(i64, @intCast(qi));
                const kv_lo: usize = if (c.win >= 0) @intCast(@max(@as(i64, 0), q_abs + 1 - c.win)) else 0;
                const kv_hi: usize = @intCast(@min(k_len, q_abs + 1));
                var max_s: f64 = -std.math.inf(f64);
                for (kv_lo..kv_hi) |kj| {
                    var dot: f64 = 0;
                    for (0..d) |di| {
                        dot += readEl(q_h, (qi * nh + h) * d + di) * readEl(k_h, (kj * nkv + kvh) * d + di);
                    }
                    scores[kj] = dot * scale;
                    max_s = @max(max_s, scores[kj]);
                }
                var sum_p: f64 = 0;
                for (kv_lo..kv_hi) |kj| {
                    scores[kj] = @exp(scores[kj] - max_s);
                    sum_p += scores[kj];
                }
                for (0..d) |di| {
                    var acc: f64 = 0;
                    for (kv_lo..kv_hi) |kj| {
                        acc += scores[kj] * readEl(v_h, (kj * nkv + kvh) * d + di);
                    }
                    const expected: f64 = acc / sum_p;
                    const actual = readEl(out_h, (qi * nh + h) * d + di);
                    try std.testing.expectApproxEqAbs(expected, actual, 2e-2 + 2e-2 * @abs(expected));
                }
            }
        }
    }
}

pub fn testAttention(q_shape: zml.Shape, k_shape: zml.Shape, token_index_h: []const u32) !void {
    return testAttentionOpts(q_shape, k_shape, token_index_h, .{});
}

fn testAttentionOpts(q_shape: zml.Shape, k_shape: zml.Shape, token_index_h: []const u32, opts: zml.attention.Options) !void {
    return testAttentionBackends(q_shape, k_shape, token_index_h, opts, std.enums.values(flash_attention.Backend));
}

fn testAttentionBackends(q_shape: zml.Shape, k_shape: zml.Shape, token_index_h: []const u32, opts: zml.attention.Options, backends: []const flash_attention.Backend) !void {
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    const platform = zml.testing.env();

    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const token_index_shape: zml.Shape = if (token_index_h.len > 1) b: {
        std.debug.assert(token_index_h.len == q_shape.dim(.b));
        break :b .init(.{ .b = q_shape.dim(.b) }, .u32);
    } else .init(.{}, .u32);

    const max_k_idx: i64 = k_shape.dim(.k) - 1;
    const max_q_idx: i64 = q_shape.dim(.q) - 1;
    if (opts.causal) {
        // Check for out of bound reads, token_index is ignored by non-causal attention.
        for (token_index_h) |index| {
            std.debug.assert(index + max_q_idx <= max_k_idx);
        }
    }

    const tensors: struct { q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, token_index: zml.Tensor } = .{
        .q = .fromShape(q_shape),
        .k = .fromShape(k_shape),
        .v = .fromShape(k_shape),
        .token_index = .fromShape(token_index_shape),
    };

    var q = try attentionTestInput(q_shape, 17);
    defer q.deinit();
    var k = try attentionTestInput(k_shape, 29);
    defer k.deinit();
    var v = try attentionTestInput(k_shape, 43);
    defer v.deinit();
    var token_index = try zml.Buffer.fromBytes(io, platform, token_index_shape, @ptrCast(token_index_h));
    defer token_index.deinit();

    const meshes = platform.meshes.values();
    const mesh = zml.testing.tpMesh();
    const partitioning: zml.attention.Partitioning = if (@rem(k_shape.dim(.h), mesh.numPartitionsForLogicalAxis(.model)) == 0) .head(.model) else .{
        .in_specs = .{ .q = .replicated, .k = .replicated, .v = .replicated },
        .out_specs = .replicated,
    };
    const AttentionCall = struct {
        fn forward(q_: zml.Tensor, k_: zml.Tensor, v_: zml.Tensor, position: zml.Tensor, metadata: zml.attention.Metadata, parameters: zml.attention.Parameters, opts_: zml.attention.Options, mesh_: *const zml.Mesh, partitioning_: zml.attention.Partitioning) zml.Tensor {
            return zml.attention.attentionOpts(q_, k_, v_, position, metadata, parameters, opts_, mesh_, partitioning_);
        }
    };
    const reference_metadata: zml.attention.Metadata = .{ .stablehlo = {} };
    const reference_parameters: zml.attention.Parameters = .{ .stablehlo = {} };
    const reference_exe = try platform.compileFn(allocator, io, AttentionCall.forward, .{ tensors.q, tensors.k, tensors.v, tensors.token_index, reference_metadata, reference_parameters, opts, mesh, partitioning }, .{
        .program_name = "attention_stablehlo",
        .meshes = meshes,
    });
    defer reference_exe.deinit();

    var reference_d = try reference_exe.eval(allocator, io, .{ q, k, v, token_index, reference_metadata });
    defer reference_d.deinit();
    try reference_d.await(io);
    try std.testing.expectEqualDeep(q_shape.withPartitioning(mesh, partitioning.out_specs)._sharding, reference_d.shape()._sharding);
    const reference_h: zml.Slice = try reference_d.toSliceAlloc(allocator, io);
    defer reference_h.free(allocator);

    for (backends) |backend| {
        if (!backend.isAvailable(platform)) continue;

        const metadata: flash_attention.Metadata = .init(.fromBackend(backend));
        const parameters: flash_attention.Parameters = .init(.fromBackend(backend));
        const exe = try platform.compileFn(
            allocator,
            io,
            AttentionCall.forward,
            .{ tensors.q, tensors.k, tensors.v, tensors.token_index, .{ .flash_attention = metadata }, .{ .flash_attention = parameters }, opts, mesh, partitioning },
            .{
                .program_name = try std.fmt.allocPrint(arena, "attention_{t}", .{backend}),
                .meshes = meshes,
            },
        );
        defer exe.deinit();

        var metadata_d = try metadata.initBuffer(io, platform);
        defer flash_attention.Metadata.deinitBuffer(&metadata_d);

        var output_d = try exe.eval(allocator, io, .{ q, k, v, token_index, metadata_d });
        defer output_d.deinit();
        try output_d.await(io);
        const output_h = try output_d.toSliceAlloc(allocator, io);
        defer output_h.free(allocator);

        errdefer std.log.err(
            \\ Attention test failed, {0t} output doesn't match reference.
            \\ - reference: {1d}
            \\ - {0t}: {2d}
        , .{ backend, reference_h, output_h });
        try zml.testing.expectClose(io, reference_h, output_h, .{
            .absolute_tolerance = 5e-3,
            .relative_tolerance = 1e-2,
            .epsilon_relative = 1e-3,
            .minimum_close_fraction = 0.99,
        });
    }
}

fn attentionTestInput(shape: zml.Shape, seed: u64) !zml.Buffer {
    const host = try zml.Slice.alloc(std.testing.allocator, shape);
    defer host.free(std.testing.allocator);
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    switch (shape.dtype()) {
        inline .bf16, .f16, .f32 => |dtype| {
            for (host.items(dtype.toZigType())) |*value| {
                const x = random.float(f32) * 4 - 2;
                value.* = if (dtype == .bf16) .fromF32(x) else @floatCast(x);
            }
        },
        else => unreachable,
    }
    return zml.Buffer.fromSlice(std.testing.io, zml.testing.env(), host);
}

/// Independent f64 oracle: the SDPA reference uses fast dot precision, so its
/// f32 result alone cannot establish the accuracy of the kernel's f32 arithmetic.
fn checkAttentionF32(q: zml.Slice, k: zml.Slice, v: zml.Slice, positions: []const u32, output: zml.Slice) !void {
    const Layout = struct {
        b: usize,
        s: usize,
        h: usize,
        d: usize,

        fn stride(shape: zml.Shape, tag: anytype) usize {
            const axis = shape.hasTag(tag) orelse return 0;
            var result: usize = 1;
            for (shape.dims()[axis + 1 ..]) |dim| result *= @intCast(dim);
            return result;
        }

        fn init(shape: zml.Shape) @This() {
            return .{ .b = stride(shape, .b), .s = if (shape.hasTag(.q) != null) stride(shape, .q) else stride(shape, .k), .h = stride(shape, .h), .d = stride(shape, .hd) };
        }

        fn offset(self: @This(), b: usize, s: usize, h: usize, d: usize) usize {
            return b * self.b + s * self.s + h * self.h + d * self.d;
        }
    };
    const ql = Layout.init(q.shape);
    const kl = Layout.init(k.shape);
    const vl = Layout.init(v.shape);
    const batch: usize = if (q.shape.hasTag(.b) != null) @intCast(q.shape.dim(.b)) else 1;
    const queries: usize = @intCast(q.shape.dim(.q));
    const heads: usize = @intCast(q.shape.dim(.h));
    const dim: usize = @intCast(q.shape.dim(.hd));
    const group: usize = @intCast(@divExact(q.shape.dim(.h), k.shape.dim(.h)));
    const scores = try std.testing.allocator.alloc(f64, @intCast(k.shape.dim(.k)));
    defer std.testing.allocator.free(scores);
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
    for (0..batch) |b| {
        const start: usize = positions[if (positions.len == 1) 0 else b];
        for (0..queries) |i| {
            for (0..heads) |h| {
                var maximum: f64 = -std.math.inf(f64);
                const active = scores[0 .. start + i + 1];
                for (active, 0..) |*score, j| {
                    var dot: f64 = 0;
                    for (0..dim) |d| dot += @as(f64, q.items(f32)[ql.offset(b, i, h, d)]) * @as(f64, k.items(f32)[kl.offset(b, j, h / group, d)]);
                    score.* = dot * scale;
                    maximum = @max(maximum, score.*);
                }
                var sum: f64 = 0;
                for (active) |*score| {
                    score.* = @exp(score.* - maximum);
                    sum += score.*;
                }
                for (0..dim) |d| {
                    var expected: f64 = 0;
                    for (active, 0..) |weight, j| expected += weight * @as(f64, v.items(f32)[vl.offset(b, j, h / group, d)]);
                    expected /= sum;
                    const actual = output.items(f32)[ql.offset(b, i, h, d)];
                    try std.testing.expectApproxEqAbs(expected, @as(f64, actual), 2e-5 + 2e-5 * @abs(expected));
                }
            }
        }
    }
}

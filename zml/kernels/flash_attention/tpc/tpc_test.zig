const std = @import("std");
const zml = @import("zml");

fn runAttentionCase(
    q_shape: zml.Shape,
    k_shape: zml.Shape,
    token_index_h: []const u32,
    causal: bool,
    seed: u64,
) !void {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const platform = zml.testing.env();

    try std.testing.expectEqual(zml.attention.Backend{ .flash_attention = .tpc }, zml.attention.Backend.auto(platform));

    const pos_shape: zml.Shape = if (token_index_h.len > 1)
        .init(.{ .b = q_shape.dim(.b) }, .u32)
    else
        .init(.{}, .u32);

    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    const makeBuf = struct {
        fn f(sh: zml.Shape, rnd: std.Random) !zml.Buffer {
            const h = try zml.Slice.alloc(std.testing.allocator, sh);
            defer h.free(std.testing.allocator);
            switch (sh.dtype()) {
                .bf16 => for (h.items(zml.floats.BFloat16)) |*v| {
                    v.* = .fromF32(rnd.float(f32) * 4 - 2);
                },
                .f32 => for (h.items(f32)) |*v| {
                    v.* = rnd.float(f32) * 4 - 2;
                },
                else => unreachable,
            }
            return zml.Buffer.fromSlice(std.testing.io, zml.testing.env(), h);
        }
    }.f;

    var q = try makeBuf(q_shape, random);
    defer q.deinit();
    var k = try makeBuf(k_shape, random);
    defer k.deinit();
    var v = try makeBuf(k_shape, random);
    defer v.deinit();
    var pos = try zml.Buffer.fromBytes(io, platform, pos_shape, @ptrCast(token_index_h));
    defer pos.deinit();

    const meshes = platform.meshes.values();
    const mesh = zml.testing.tpMesh();
    const partitioning: zml.attention.Partitioning = if (@rem(k_shape.dim(.h), mesh.numPartitionsForLogicalAxis(.model)) == 0) .head(.model) else .{
        .in_specs = .{ .q = .replicated, .k = .replicated, .v = .replicated },
        .out_specs = .replicated,
    };

    const AttentionCall = struct {
        fn forward(
            q_: zml.Tensor,
            k_: zml.Tensor,
            v_: zml.Tensor,
            position: zml.Tensor,
            metadata: zml.attention.Metadata,
            parameters: zml.attention.Parameters,
            opts_: zml.attention.Options,
            mesh_: *const zml.Mesh,
            partitioning_: zml.attention.Partitioning,
        ) zml.Tensor {
            return zml.attention.attentionOpts(q_, k_, v_, position, metadata, parameters, opts_, mesh_, partitioning_);
        }
    };

    const opts: zml.attention.Options = .{ .causal = causal };

    const ref_meta: zml.attention.Metadata = .{ .stablehlo = {} };
    const ref_params: zml.attention.Parameters = .{ .stablehlo = {} };
    const ref_exe = try platform.compileFn(allocator, io, AttentionCall.forward, .{
        zml.Tensor.fromShape(q_shape),
        zml.Tensor.fromShape(k_shape),
        zml.Tensor.fromShape(k_shape),
        zml.Tensor.fromShape(pos_shape),
        ref_meta,
        ref_params,
        opts,
        mesh,
        partitioning,
    }, .{ .program_name = "attn_ref", .meshes = meshes });
    defer ref_exe.deinit();
    var ref_d = try ref_exe.eval(allocator, io, .{ q, k, v, pos, ref_meta });
    defer ref_d.deinit();
    try ref_d.await(io);
    const ref_h = try ref_d.toSliceAlloc(allocator, io);
    defer ref_h.free(allocator);

    const tpc_meta: zml.attention.Metadata = .{ .flash_attention = .{ .tpc = {} } };
    const tpc_params: zml.attention.Parameters = .{ .flash_attention = .{ .tpc = {} } };
    const tpc_exe = try platform.compileFn(allocator, io, AttentionCall.forward, .{
        zml.Tensor.fromShape(q_shape),
        zml.Tensor.fromShape(k_shape),
        zml.Tensor.fromShape(k_shape),
        zml.Tensor.fromShape(pos_shape),
        tpc_meta,
        tpc_params,
        opts,
        mesh,
        partitioning,
    }, .{ .program_name = "attn_tpc", .meshes = meshes });
    defer tpc_exe.deinit();
    var tpc_d = try tpc_exe.eval(allocator, io, .{ q, k, v, pos, tpc_meta });
    defer tpc_d.deinit();
    try tpc_d.await(io);
    const tpc_h = try tpc_d.toSliceAlloc(allocator, io);
    defer tpc_h.free(allocator);

    try zml.testing.expectClose(io, ref_h, tpc_h, .{
        .absolute_tolerance = if (q_shape.dtype() == .f32) 1e-4 else 5e-3,
        .relative_tolerance = if (q_shape.dtype() == .f32) 1e-4 else 1e-2,
        .epsilon_relative = if (q_shape.dtype() == .f32) 1e-4 else 1e-3,
        .minimum_close_fraction = if (q_shape.dtype() == .f32) 0.999 else 0.99,
    });
}

test "tpc flash_attention: decode q=1,qh=64,kh=8" {
    try runAttentionCase(.init(.{ .q = 1, .h = 64, .hd = 64 }, .bf16), .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16), &.{63}, true, 1);
    try runAttentionCase(.init(.{ .q = 1, .h = 64, .hd = 64 }, .bf16), .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16), &.{36}, true, 2);
}

test "tpc flash_attention: batched decode b=4,q=1,qh=64,kh=8" {
    try runAttentionCase(.init(.{ .b = 4, .q = 1, .h = 64, .hd = 64 }, .bf16), .init(.{ .b = 4, .k = 64, .h = 8, .hd = 64 }, .bf16), &.{ 63, 63, 63, 63 }, true, 3);
    try runAttentionCase(.init(.{ .b = 4, .q = 1, .h = 64, .hd = 64 }, .bf16), .init(.{ .b = 4, .k = 64, .h = 8, .hd = 64 }, .bf16), &.{ 61, 57, 23, 63 }, true, 4);
}

test "tpc flash_attention: mha decode q=1,qh=8,kh=8" {
    try runAttentionCase(.init(.{ .q = 1, .h = 8, .hd = 64 }, .bf16), .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16), &.{62}, true, 5);
    try runAttentionCase(.init(.{ .q = 1, .h = 8, .hd = 64 }, .bf16), .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16), &.{63}, true, 6);
}

test "tpc flash_attention: multi-query q=8,qh=64,kh=8" {
    try runAttentionCase(.init(.{ .q = 8, .h = 64, .hd = 64 }, .bf16), .init(.{ .k = 64, .h = 8, .hd = 64 }, .bf16), &.{56}, true, 7);
}

test "tpc flash_attention: prefill q=k=300,qh=8,kh=4,hd=128" {
    try runAttentionCase(.init(.{ .q = 300, .h = 8, .hd = 128 }, .bf16), .init(.{ .k = 300, .h = 4, .hd = 128 }, .bf16), &.{0}, true, 8);
}

fn checkHostF64Oracle(
    q: zml.Slice,
    k: zml.Slice,
    v: zml.Slice,
    positions: []const u32,
    output: zml.Slice,
    causal: bool,
) !void {
    const batch: usize = if (q.shape.hasTag(.b) != null) @intCast(q.shape.dim(.b)) else 1;
    const queries: usize = @intCast(q.shape.dim(.q));
    const keys: usize = @intCast(k.shape.dim(.k));
    const heads: usize = @intCast(q.shape.dim(.h));
    const kv_heads: usize = @intCast(k.shape.dim(.h));
    const dim: usize = @intCast(q.shape.dim(.hd));
    const group: usize = @divExact(heads, kv_heads);
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
    const scores = try std.testing.allocator.alloc(f64, keys);
    defer std.testing.allocator.free(scores);

    const q_items = q.items(zml.floats.BFloat16);
    const k_items = k.items(zml.floats.BFloat16);
    const v_items = v.items(zml.floats.BFloat16);
    const o_items = output.items(zml.floats.BFloat16);

    var close_count: usize = 0;
    const total: usize = batch * queries * heads * dim;
    for (0..batch) |b| {
        const start: usize = positions[if (positions.len == 1) 0 else b];
        for (0..queries) |qi| {
            const lim: usize = if (causal) @min(keys, start + qi + 1) else keys;
            for (0..heads) |h| {
                const kh = h / group;
                var maxs: f64 = -std.math.inf(f64);
                for (0..lim) |ki| {
                    var dot: f64 = 0;
                    const q_base = ((b * queries + qi) * heads + h) * dim;
                    const k_base = ((b * keys + ki) * kv_heads + kh) * dim;
                    for (0..dim) |d| {
                        dot += @as(f64, q_items[q_base + d].toF32()) * @as(f64, k_items[k_base + d].toF32());
                    }
                    scores[ki] = dot * scale;
                    maxs = @max(maxs, scores[ki]);
                }
                var sum: f64 = 0;
                for (0..lim) |ki| {
                    scores[ki] = @exp(scores[ki] - maxs);
                    sum += scores[ki];
                }
                const o_base = ((b * queries + qi) * heads + h) * dim;
                for (0..dim) |d| {
                    var acc: f64 = 0;
                    for (0..lim) |ki| {
                        const v_base = ((b * keys + ki) * kv_heads + kh) * dim;
                        acc += scores[ki] * @as(f64, v_items[v_base + d].toF32());
                    }
                    const expected = acc / sum;
                    const actual: f64 = o_items[o_base + d].toF32();
                    const err = @abs(actual - expected);
                    if (err <= 5e-3 + 1e-2 * @abs(expected)) close_count += 1;
                }
            }
        }
    }
    const frac = @as(f64, @floatFromInt(close_count)) / @as(f64, @floatFromInt(total));
    try std.testing.expect(frac >= 0.99);
}

test "tpc flash_attention: chunked prefill q=200,k=1000,hd=64" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const platform = zml.testing.env();
    const q_shape = zml.Shape.init(.{ .q = 200, .h = 4, .hd = 64 }, .bf16);
    const k_shape = zml.Shape.init(.{ .k = 1000, .h = 4, .hd = 64 }, .bf16);
    const pos_shape = zml.Shape.init(.{}, .u32);
    const pos_h = [_]u32{800};

    var prng: std.Random.DefaultPrng = .init(9);
    const rnd = prng.random();
    const mkSlice = struct {
        fn f(sh: zml.Shape, r: std.Random) !zml.Slice {
            const h = try zml.Slice.alloc(std.testing.allocator, sh);
            for (h.items(zml.floats.BFloat16)) |*val| val.* = .fromF32(r.float(f32) * 4 - 2);
            return h;
        }
    }.f;
    const q_h = try mkSlice(q_shape, rnd);
    defer q_h.free(allocator);
    const k_h = try mkSlice(k_shape, rnd);
    defer k_h.free(allocator);
    const v_h = try mkSlice(k_shape, rnd);
    defer v_h.free(allocator);

    var q = try zml.Buffer.fromSlice(io, platform, q_h);
    defer q.deinit();
    var k = try zml.Buffer.fromSlice(io, platform, k_h);
    defer k.deinit();
    var v = try zml.Buffer.fromSlice(io, platform, v_h);
    defer v.deinit();
    var pos = try zml.Buffer.fromBytes(io, platform, pos_shape, @ptrCast(&pos_h));
    defer pos.deinit();

    const meshes = platform.meshes.values();
    const mesh = zml.testing.tpMesh();
    const partitioning: zml.attention.Partitioning = .head(.model);
    const Call = struct {
        fn forward(q_: zml.Tensor, k_: zml.Tensor, v_: zml.Tensor, p_: zml.Tensor, m_: zml.attention.Metadata, pa_: zml.attention.Parameters, mesh_: *const zml.Mesh, part_: zml.attention.Partitioning) zml.Tensor {
            return zml.attention.attentionOpts(q_, k_, v_, p_, m_, pa_, .{ .causal = true }, mesh_, part_);
        }
    };
    const meta: zml.attention.Metadata = .{ .flash_attention = .{ .tpc = {} } };
    const params: zml.attention.Parameters = .{ .flash_attention = .{ .tpc = {} } };
    const exe = try platform.compileFn(allocator, io, Call.forward, .{
        zml.Tensor.fromShape(q_shape),
        zml.Tensor.fromShape(k_shape),
        zml.Tensor.fromShape(k_shape),
        zml.Tensor.fromShape(pos_shape),
        meta,
        params,
        mesh,
        partitioning,
    }, .{ .program_name = "attn_tpc_chunked", .meshes = meshes });
    defer exe.deinit();
    var out_d = try exe.eval(allocator, io, .{ q, k, v, pos, meta });
    defer out_d.deinit();
    try out_d.await(io);
    const out_h = try out_d.toSliceAlloc(allocator, io);
    defer out_h.free(allocator);
    try checkHostF64Oracle(q_h, k_h, v_h, &pos_h, out_h, true);
}

test "tpc flash_attention: hd=32" {
    try runAttentionCase(.init(.{ .q = 200, .h = 4, .hd = 32 }, .bf16), .init(.{ .k = 200, .h = 2, .hd = 32 }, .bf16), &.{0}, true, 10);
}

test "tpc flash_attention: hd=256" {
    try runAttentionCase(.init(.{ .q = 130, .h = 4, .hd = 256 }, .bf16), .init(.{ .k = 130, .h = 2, .hd = 256 }, .bf16), &.{0}, true, 11);
}

test "tpc flash_attention: batched prefill b=2,q=150,k=300,hd=128" {
    try runAttentionCase(.init(.{ .b = 2, .q = 150, .h = 4, .hd = 128 }, .bf16), .init(.{ .b = 2, .k = 300, .h = 2, .hd = 128 }, .bf16), &.{ 150, 100 }, true, 12);
}

test "tpc flash_attention: non-causal prefill q=k=300" {
    try runAttentionCase(.init(.{ .q = 300, .h = 8, .hd = 128 }, .bf16), .init(.{ .k = 300, .h = 4, .hd = 128 }, .bf16), &.{0}, false, 13);
}

test "tpc flash_attention: non-causal batched b=2,q=200,k=1000" {
    try runAttentionCase(.init(.{ .b = 2, .q = 200, .h = 4, .hd = 64 }, .bf16), .init(.{ .b = 2, .k = 1000, .h = 4, .hd = 64 }, .bf16), &.{ 0, 0 }, false, 14);
}

test "tpc flash_attention: non-causal q>k q=300,k=100" {
    try runAttentionCase(.init(.{ .q = 300, .h = 4, .hd = 128 }, .bf16), .init(.{ .k = 100, .h = 2, .hd = 128 }, .bf16), &.{0}, false, 15);
}

test "tpc flash_attention: non-causal decode ignores token_index" {
    try runAttentionCase(.init(.{ .q = 1, .h = 64, .hd = 64 }, .bf16), .init(.{ .k = 1000, .h = 8, .hd = 64 }, .bf16), &.{5}, false, 16);
}

test "tpc flash_attention: f32 causal & non-causal" {
    try runAttentionCase(.init(.{ .q = 64, .h = 8, .hd = 128 }, .f32), .init(.{ .k = 128, .h = 4, .hd = 128 }, .f32), &.{64}, true, 17);
    try runAttentionCase(.init(.{ .q = 32, .h = 4, .hd = 64 }, .f32), .init(.{ .k = 64, .h = 4, .hd = 64 }, .f32), &.{0}, false, 18);
}

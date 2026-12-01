//! A block-scaled [M,K] × [N,K] contraction on TPU. Each group of 32
//! contracting channels has its own scale, so the MXU partials are scaled
//! independently before accumulating over K in FP32.
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");

const Tensor = zml.Tensor;
const group = 32;
const k_tile = 128;
const n_tile = 128;

const Config = struct {
    m: i64,
    n: i64,
    k: i64,
    tm: i64,
    lhs: mtt.DType,
    out: mtt.DType,
};

fn alignUp(n: i64, multiple: i64) i64 {
    return @divTrunc(n + multiple - 1, multiple) * multiple;
}

fn run(b: *mtt.Builder, cfg: Config) mtt.FinishError!void {
    const m_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .{ .program_id = 0 }, .zero } };
    const n_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .{ .program_id = 1 }, .zero } };
    const ls_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .zero, .{ .program_id = 0 } } };
    const rs_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .zero, .{ .program_id = 1 } } };
    const out_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .{ .program_id = 0 }, .{ .program_id = 1 } } };
    const groups = @divExact(cfg.k, group);
    const tile: []const i64 = &.{ cfg.tm, n_tile };
    const a = try b.declareArgsOpts(.{
        .pid_m = .{ .scalar = .i32 },
        .pid_n = .{ .scalar = .i32 },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.tm, cfg.k }, .dtype = cfg.lhs, .window = m_window } },
        .rhs = .{ .ref = .{ .shape = &.{ n_tile, cfg.k }, .dtype = .f8e4m3fn, .window = n_window } },
        .ls = .{ .ref = .{ .shape = &.{ groups, cfg.tm }, .dtype = .f32, .window = ls_window } },
        .rs = .{ .ref = .{ .shape = &.{ groups, n_tile }, .dtype = .f32, .window = rs_window } },
        .out = .{ .ref = .{ .shape = tile, .dtype = cfg.out, .window = out_window, .role = .output } },
    }, &.{}, .{
        .iteration_bounds = &.{ @divExact(cfg.m, cfg.tm), @divExact(cfg.n, n_tile) },
        .dimension_semantics = &.{ .parallel, .parallel },
        .pallas_window_params = true,
    });

    const zero = b.zeros(tile, .f32);
    const z = b.constIndex(0);
    var loop = b.openFor(z, b.constIndex(@divExact(cfg.k, k_tile)), b.constIndex(1), .{zero});
    const k0 = b.muli(loop.iv, b.constIndex(k_tile));
    const lhs = b.vectorLoadShape(a.lhs, &.{ z, k0 }, &.{ cfg.tm, k_tile });
    const rhs = b.vectorLoadShape(a.rhs, &.{ z, k0 }, &.{ n_tile, k_tile });
    var acc = loop.carried[0];
    for (0..k_tile / group) |g| {
        const k_offset = @as(i64, @intCast(g * group));
        const x = b.vectorExtractStridedSlice(lhs, &.{ 0, k_offset }, &.{ cfg.tm, group }, &.{ 1, 1 });
        const weights = b.vectorExtractStridedSlice(rhs, &.{ 0, k_offset }, &.{ n_tile, group }, &.{ 1, 1 });
        const w = b.transpose(weights.to(cfg.lhs), &.{ 1, 0 });
        const partial = b.matmulOpts(x, w, zero, .{
            .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}),
        });

        const scale_index = b.addi(b.muli(loop.iv, b.constIndex(k_tile / group)), b.constIndex(@intCast(g)));
        const rs = b.vectorLoadShape(a.rs, &.{ scale_index, z }, &.{ 1, n_tile });
        const scaled = if (cfg.lhs == .f8e4m3fn) blk: {
            const ls = b.vectorLoadShape(a.ls, &.{ scale_index, z }, &.{ 1, cfg.tm });
            break :blk b.mulf(partial, b.broadcastTo(b.transpose(ls, &.{ 1, 0 }), tile));
        } else partial;
        acc = b.addf(acc, b.mulf(scaled, b.broadcastTo(rs, tile)));
    }
    loop.yield(.{acc});
    b.refStore(a.out, loop.results[0].to(cfg.out));
}

const Kernel = zml.kernel.mosaic_tpu.Kernel(Config, .{
    .name = "block_scaled_dot",
    .target_serde_version = zml.kernel.mosaic_tpu.serde_version,
    .inputs = &.{ "lhs", "rhs", "ls", "rs" },
    .outputs = &.{"out"},
    .run = run,
});

pub fn isAvailable(platform: *const zml.Platform) bool {
    return platform.target == .tpu and std.mem.eql(u8, platform.devices[0].kind(), "TPU7x");
}

/// Compute a local shard. Scales use a group of 32 along K. RHS scale rows
/// may each cover one output channel or a contiguous block of output channels.
pub fn local(lhs: Tensor, rhs: Tensor, lhs_scale: ?Tensor, rhs_scale: Tensor, out_dtype: zml.DataType) Tensor {
    const m = lhs.dim(0);
    const n = rhs.dim(0);
    const k = lhs.dim(1);
    std.debug.assert(k == rhs.dim(1) and @mod(k, group) == 0);
    std.debug.assert(rhs.dtype() == .f8e4m3fn and ((lhs.dtype() == .f8e4m3fn and lhs_scale != null) or (lhs.dtype() == .bf16 and lhs_scale == null)));
    const tm: i64 = if (m <= 16) 16 else if (m <= 32) 32 else 128;
    const pm = alignUp(m, tm);
    const pn = alignUp(n, n_tile);
    const pk = alignUp(k, k_tile);
    const kg = @divExact(k, group);
    const pg = @divExact(pk, group);
    const block_n: i64 = if (rhs_scale.dim(0) == n) 1 else 32;
    std.debug.assert(rhs_scale.dim(0) == @divTrunc(n + block_n - 1, block_n));
    std.debug.assert(rhs_scale.dim(1) == kg);
    const l = lhs.withTags(.{ .m, .k }).pad(0, .{ .m = Tensor.Pad{ .high = pm - m }, .k = Tensor.Pad{ .high = pk - k } });
    const r = rhs.withTags(.{ .n, .k }).pad(0, .{ .n = Tensor.Pad{ .high = pn - n }, .k = Tensor.Pad{ .high = pk - k } });
    const sl = if (lhs_scale) |s|
        s.withTags(.{ .m, .kg }).convert(.f32).pad(1, .{ .m = Tensor.Pad{ .high = pm - m }, .kg = Tensor.Pad{ .high = pg - kg } }).transpose(.{ .kg, .m })
    else
        Tensor.scalar(1, .f32).broad(.init(.{ .kg = pg, .m = pm }, .f32));
    const rs = rhs_scale.withTags(.{ .blk, .kg }).convert(.f32);
    const sr = rs.broad(.init(.{ .blk = rhs_scale.dim(0), .within = block_n, .kg = kg }, .f32))
        .merge(.{ .n = .{ .blk, .within } })
        .slice(.n, .{ .end = n })
        .pad(1, .{ .n = Tensor.Pad{ .high = pn - n }, .kg = Tensor.Pad{ .high = pg - kg } })
        .transpose(.{ .kg, .n });
    const result = Kernel.call(.{ .lhs = l, .rhs = r, .ls = sl, .rs = sr }, .{ .out = .init(.{ .m = pm, .n = pn }, out_dtype) }, .{
        .cfg = .{ .m = pm, .n = pn, .k = pk, .tm = tm, .lhs = zml.kernel.mosaic_tpu.from(lhs.dtype()), .out = zml.kernel.mosaic_tpu.from(out_dtype) },
    }).out;
    return result.slice(.m, .{ .end = m }).slice(.n, .{ .end = n }).withTags(.{ lhs.shape().tag(0), rhs.shape().tag(0) });
}

test "TPU block-scaled MXU matches independently scaled group partials" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (!isAvailable(platform)) return error.SkipZigTest;

    // Non-multiple tails exercise real local projections, including TP=4 with 576 local channels.
    const m = 129;
    const n = 161;
    const k = 576;
    const groups = k / group;
    const FP8 = zml.DataType.f8e4m3fn.toZigType();
    const BF16 = zml.DataType.bf16.toZigType();
    const E8 = zml.DataType.f8e8m0.toZigType();
    var xs: [m][k]FP8 = undefined;
    var bs: [m][k]BF16 = undefined;
    var ws: [n][k]FP8 = undefined;
    var ls: [m][groups]E8 = undefined;
    var rs: [(n + 31) / 32][groups]E8 = undefined;
    for (&xs, &bs, &ls, 0..) |*x, *v, *s, i| {
        for (0..k) |j| {
            const value = @as(f32, @floatFromInt(@as(i32, @intCast((i * 3 + j * 7) % 13)) - 6)) / 4;
            x[j] = .fromF32(value);
            v[j] = .fromF32(value + 0.0078125);
        }
        for (s, 0..) |*e, g| e.* = @bitCast(@as(u8, @intCast(125 + (i + g) % 5)));
    }
    for (&ws, 0..) |*w, i| for (w, 0..) |*v, j| {
        v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast((i * 11 + j * 5) % 17)) - 8)) / 4);
    };
    for (&rs, 0..) |*s, i| for (s, 0..) |*v, g| {
        v.* = @bitCast(@as(u8, @intCast(125 + (i * 2 + g * 3) % 5)));
    };
    const wr = Tensor.init(.{ .n = n, .k = k }, .f8e4m3fn);
    const sl = Tensor.init(.{ .m = m, .kg = groups }, .f8e8m0);
    const sr = Tensor.init(.{ .n = (n + 31) / 32, .kg = groups }, .f8e8m0);
    var wb = try zml.Buffer.fromBytes(io, platform, wr.shape(), std.mem.asBytes(&ws));
    defer wb.deinit();
    var lb = try zml.Buffer.fromBytes(io, platform, sl.shape(), std.mem.asBytes(&ls));
    defer lb.deinit();
    var sb = try zml.Buffer.fromBytes(io, platform, sr.shape(), std.mem.asBytes(&rs));
    defer sb.deinit();
    for ([_]bool{ true, false }) |fp8| {
        const lhs = Tensor.init(.{ .m = m, .k = k }, if (fp8) .f8e4m3fn else .bf16);
        const scale_tensor: ?Tensor = if (fp8) sl else null;
        var exe = try platform.compileFn(allocator, io, local, .{ lhs, wr, scale_tensor, sr, zml.DataType.f32 }, .{});
        defer exe.deinit();
        var xb = try zml.Buffer.fromBytes(io, platform, lhs.shape(), if (fp8) std.mem.asBytes(&xs) else std.mem.asBytes(&bs));
        defer xb.deinit();
        const scale_buffer: ?zml.Buffer = if (fp8) lb else null;
        var out = try exe.eval(allocator, io, .{ xb, wb, scale_buffer, sb });
        defer out.deinit();
        const got = try out.getValue([m][n]f32, io);
        for (got, 0..) |row, mi| for (row, 0..) |v, ni| {
            var expected: f32 = 0;
            for (0..groups) |g| {
                var partial: f32 = 0;
                for (g * group..(g + 1) * group) |ki| {
                    const xv = if (fp8) xs[mi][ki].toF32() else bs[mi][ki].toF32();
                    partial += xv * ws[ni][ki].toF32();
                }
                const ls_value = if (fp8) ls[mi][g].toF32() else 1;
                expected += partial * ls_value * rs[ni / 32][g].toF32();
            }
            try std.testing.expectApproxEqAbs(expected, v, 0.0001);
        };
    }
}

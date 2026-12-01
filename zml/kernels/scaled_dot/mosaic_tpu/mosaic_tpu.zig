//! A block-scaled [M,K] × [N,K] contraction on TPU. Each group of 32
//! contracting channels has its own scale, so the MXU partials are scaled
//! independently before accumulating over K in FP32.
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");
const quantization = @import("zml/quantization");

const Tensor = zml.Tensor;
pub const NTile = zml.platform.TpuDenseNTile;
const group = 32;
const k_tile = 128;

const Config = struct {
    m: i64,
    n: i64,
    k: i64,
    tm: i64,
    tn: i64,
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
    const tile: []const i64 = &.{ cfg.tm, cfg.tn };
    const a = try b.declareArgsOpts(.{
        .pid_m = .{ .scalar = .i32 },
        .pid_n = .{ .scalar = .i32 },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.tm, cfg.k }, .dtype = cfg.lhs, .window = m_window } },
        .rhs = .{ .ref = .{ .shape = &.{ cfg.tn, cfg.k }, .dtype = .f8e4m3fn, .window = n_window } },
        .ls = .{ .ref = .{ .shape = &.{ groups, cfg.tm }, .dtype = .f32, .window = ls_window } },
        .rs = .{ .ref = .{ .shape = &.{ groups, cfg.tn }, .dtype = .f32, .window = rs_window } },
        .out = .{ .ref = .{ .shape = tile, .dtype = cfg.out, .window = out_window, .role = .output } },
    }, &.{}, .{
        .iteration_bounds = &.{ @divExact(cfg.m, cfg.tm), @divExact(cfg.n, cfg.tn) },
        .dimension_semantics = &.{ .parallel, .parallel },
        .pallas_window_params = true,
    });

    const zero = b.zeros(tile, .f32);
    const z = b.constIndex(0);
    var loop = b.openFor(z, b.constIndex(@divExact(cfg.k, k_tile)), b.constIndex(1), .{zero});
    const k0 = b.muli(loop.iv, b.constIndex(k_tile));
    const lhs = b.vectorLoadShape(a.lhs, &.{ z, k0 }, &.{ cfg.tm, k_tile });
    const rhs = b.vectorLoadShape(a.rhs, &.{ z, k0 }, &.{ cfg.tn, k_tile });
    var acc = loop.carried[0];
    for (0..k_tile / group) |g| {
        const k_offset = @as(i64, @intCast(g * group));
        const x = b.vectorExtractStridedSlice(lhs, &.{ 0, k_offset }, &.{ cfg.tm, group }, &.{ 1, 1 });
        const weights = b.vectorExtractStridedSlice(rhs, &.{ 0, k_offset }, &.{ cfg.tn, group }, &.{ 1, 1 });
        const w = b.transpose(weights.to(cfg.lhs), &.{ 1, 0 });
        const partial = b.matmulOpts(x, w, zero, .{
            .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}),
        });

        const scale_index = b.addi(b.muli(loop.iv, b.constIndex(k_tile / group)), b.constIndex(@intCast(g)));
        const rs = b.vectorLoadShape(a.rs, &.{ scale_index, z }, &.{ 1, cfg.tn });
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
    return localTiled(lhs, rhs, lhs_scale, rhs_scale, out_dtype, .n128);
}

pub fn localTiled(lhs: Tensor, rhs: Tensor, lhs_scale: ?Tensor, rhs_scale: Tensor, out_dtype: zml.DataType, n_tile: NTile) Tensor {
    const m = lhs.dim(0);
    const n = rhs.dim(0);
    const k = lhs.dim(1);
    std.debug.assert(k == rhs.dim(1) and @mod(k, group) == 0);
    std.debug.assert(rhs.dtype() == .f8e4m3fn and ((lhs.dtype() == .f8e4m3fn and lhs_scale != null) or (lhs.dtype() == .bf16 and lhs_scale == null)));
    const tm: i64 = if (m <= 16) 16 else if (m <= 32) 32 else 128;
    const tn: i64 = @backingInt(n_tile);
    const pm = alignUp(m, tm);
    const pn = alignUp(n, tn);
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
        .cfg = .{ .m = pm, .n = pn, .k = pk, .tm = tm, .tn = tn, .lhs = zml.kernel.mosaic_tpu.from(lhs.dtype()), .out = zml.kernel.mosaic_tpu.from(out_dtype) },
    }).out;
    return result.slice(.m, .{ .end = m }).slice(.n, .{ .end = n }).withTags(.{ lhs.shape().tag(0), rhs.shape().tag(0) });
}

const wide_k = 256;
const wide_groups = wide_k / group;

fn runRebasedFp8(b: *mtt.Builder, cfg: Config) mtt.FinishError!void {
    const m_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .{ .program_id = 0 }, .zero } };
    const n_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .{ .program_id = 1 }, .zero } };
    const ls_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .zero, .{ .program_id = 0 } } };
    const rs_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .zero, .{ .program_id = 1 } } };
    const out_window: mtt.ArgSpec.WindowSpec = .{ .transform_returns = &.{ .{ .program_id = 0 }, .{ .program_id = 1 } } };
    const tiles = @divExact(cfg.k, wide_k);
    const tile: []const i64 = &.{ cfg.tm, cfg.tn };
    const a = try b.declareArgsOpts(.{
        .pid_m = .{ .scalar = .i32 },
        .pid_n = .{ .scalar = .i32 },
        .lhs = .{ .ref = .{ .shape = &.{ cfg.tm, cfg.k }, .dtype = .f8e4m3fn, .window = m_window } },
        .rhs = .{ .ref = .{ .shape = &.{ cfg.tn, cfg.k }, .dtype = .f8e4m3fn, .window = n_window } },
        .ls = .{ .ref = .{ .shape = &.{ tiles, cfg.tm }, .dtype = .f32, .window = ls_window } },
        .rs = .{ .ref = .{ .shape = &.{ @divExact(cfg.k, group), cfg.tn }, .dtype = .i32, .window = rs_window } },
        .out = .{ .ref = .{ .shape = tile, .dtype = cfg.out, .window = out_window, .role = .output } },
    }, &.{}, .{
        .iteration_bounds = &.{ @divExact(cfg.m, cfg.tm), @divExact(cfg.n, cfg.tn) },
        .dimension_semantics = &.{ .parallel, .parallel },
        .pallas_window_params = true,
    });

    const zero = b.zeros(tile, .f32);
    const z = b.constIndex(0);
    var loop = b.openFor(z, b.constIndex(tiles), b.constIndex(1), .{zero});
    const k0 = b.muli(loop.iv, b.constIndex(wide_k));
    const g0 = b.muli(loop.iv, b.constIndex(wide_groups));
    const x = b.vectorLoadShape(a.lhs, &.{ z, k0 }, &.{ cfg.tm, wide_k });
    const w = b.vectorLoadShape(a.rhs, &.{ z, k0 }, &.{ cfg.tn, wide_k });

    const scales_shape: []const i64 = &.{ wide_groups, cfg.tn };
    const exponents = b.vectorLoadShape(a.rs, &.{ g0, z }, scales_shape);
    const common = b.multiReduction(.maxsi, exponents, b.zeros(&.{cfg.tn}, .i32), &.{0});
    // Scale each 32-wide group by 2^(its exponent - common). Relative factors
    // too small to encode as normal FP32 also round the FP8 weights to zero.
    const biased = b.subi(exponents.add(127), b.broadcastTo(common, scales_shape));
    const bits = b.shli(biased.maximum(0), b.splat(23, scales_shape, .i32));
    const scales = b.bitCast(bits, .f32).to(.bf16);
    const repeat = b.broadcastTo(b.shapeCast(scales, &.{ wide_groups, 1, cfg.tn }), &.{ wide_groups, group, cfg.tn });
    const weights = b.transpose(w, &.{ 1, 0 }).to(.bf16);
    const rebased = weights.mul(b.shapeCast(repeat, &.{ wide_k, cfg.tn })).to(.f8e4m3fn);
    const partial = b.matmulOpts(x, rebased, zero, .{
        .dimension_numbers = b.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}),
    });

    const ls = b.vectorLoadShape(a.ls, &.{ loop.iv, z }, &.{ 1, cfg.tm });
    const partial_ls = partial.mul(b.broadcastTo(b.transpose(ls, &.{ 1, 0 }), tile));
    // E8M0 byte 0 encodes 2^-127. Form it as 2^-126 × 0.5 so a subnormal
    // scale need not be a multiplication operand. Byte 255 propagates NaN.
    const abs_bits = b.shli(common.maximum(1), b.splat(23, &.{cfg.tn}, .i32));
    const abs_scale = b.where(common.eq(255), b.splat(std.math.nan(f32), &.{cfg.tn}, .f32), b.bitCast(abs_bits, .f32));
    const scaled = partial_ls.mul(b.broadcastTo(abs_scale, tile));
    const scaled_rs = b.where(b.broadcastTo(common.eq(0), tile), scaled.mul(@as(f32, 0.5)), scaled);
    loop.yield(.{loop.carried[0].add(scaled_rs)});
    b.refStore(a.out, loop.results[0].to(cfg.out));
}

const RebasedFp8Kernel = zml.kernel.mosaic_tpu.Kernel(Config, .{
    .name = "block_scaled_dot_rebased_fp8",
    .target_serde_version = zml.kernel.mosaic_tpu.serde_version,
    .inputs = &.{ "lhs", "rhs", "ls", "rs" },
    .outputs = &.{"out"},
    .run = runRebasedFp8,
});

/// Experimental TPU7x local shard. Quantizes BF16 activations in 256-wide blocks
/// and rebases eight checkpoint scale groups before each native FP8 dot.
/// Downscaling may round RHS subnormals. Use localTiled for original per-group
/// semantics.
pub fn localRebasedFp8(lhs: Tensor, rhs: Tensor, rhs_scale: Tensor, out_dtype: zml.DataType, n_tile: NTile) Tensor {
    const m = lhs.dim(0);
    const n = rhs.dim(0);
    const k = lhs.dim(1);
    std.debug.assert(k == rhs.dim(1) and @mod(k, group) == 0);
    std.debug.assert(lhs.dtype() == .bf16 and rhs.dtype() == .f8e4m3fn and rhs_scale.dtype() == .f8e8m0);
    const tm: i64 = if (m <= 16) 16 else if (m <= 32) 32 else 128;
    const tn: i64 = @backingInt(n_tile);
    const pm = alignUp(m, tm);
    const pn = alignUp(n, tn);
    const pk = alignUp(k, wide_k);
    const kg = @divExact(k, group);
    const pg = @divExact(pk, group);
    const block_n: i64 = if (rhs_scale.dim(0) == n) 1 else group;
    std.debug.assert(rhs_scale.dim(0) == @divTrunc(n + block_n - 1, block_n));
    std.debug.assert(rhs_scale.dim(1) == kg);

    const l = lhs.withTags(.{ .m, .k }).pad(0, .{ .m = Tensor.Pad{ .high = pm - m }, .k = Tensor.Pad{ .high = pk - k } });
    const r = rhs.withTags(.{ .n, .k }).pad(0, .{ .n = Tensor.Pad{ .high = pn - n }, .k = Tensor.Pad{ .high = pk - k } });
    const lhs_quantized = quantization.quantizeBlockFp8(l, .k, wide_k, .f8e4m3fn, .f8e8m0);
    const sl = lhs_quantized.scales.convert(.f32).transpose(.{ .k, .m });
    // Padding uses the lowest E8M0 exponent with zero weights, so it cannot
    // increase the common exponent in the last tile.
    const rs = rhs_scale.withTags(.{ .blk, .kg }).bitCast(.u8).convert(.i32);
    const sr = rs.broad(.init(.{ .blk = rhs_scale.dim(0), .within = block_n, .kg = kg }, .i32))
        .merge(.{ .n = .{ .blk, .within } })
        .slice(.n, .{ .end = n })
        .pad(0, .{ .n = Tensor.Pad{ .high = pn - n }, .kg = Tensor.Pad{ .high = pg - kg } })
        .transpose(.{ .kg, .n });
    const result = RebasedFp8Kernel.call(.{ .lhs = lhs_quantized.values, .rhs = r, .ls = sl, .rs = sr }, .{ .out = .init(.{ .m = pm, .n = pn }, out_dtype) }, .{
        .cfg = .{ .m = pm, .n = pn, .k = pk, .tm = tm, .tn = tn, .lhs = .f8e4m3fn, .out = zml.kernel.mosaic_tpu.from(out_dtype) },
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
    for ([_]struct { fp8: bool, n_tile: NTile }{
        .{ .fp8 = false, .n_tile = .n128 },
        .{ .fp8 = false, .n_tile = .n256 },
        .{ .fp8 = true, .n_tile = .n128 },
        .{ .fp8 = true, .n_tile = .n256 },
    }) |case| {
        const fp8 = case.fp8;
        const lhs = Tensor.init(.{ .m = m, .k = k }, if (fp8) .f8e4m3fn else .bf16);
        const scale_tensor: ?Tensor = if (fp8) sl else null;
        var exe = try platform.compileFn(allocator, io, localTiled, .{ lhs, wr, scale_tensor, sr, zml.DataType.f32, case.n_tile }, .{});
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

    // The quarter-step inputs quantize exactly after K=256 scaling. The
    // largest RHS exponent difference is four, and the rebased quarter-step
    // weights remain representable in E4M3FN throughout that range.
    for (&xs, &bs) |*x, *v| {
        for (x, v) |fp8, *bf16| bf16.* = .fromF32(fp8.toF32());
    }
    const lhs = Tensor.init(.{ .m = m, .k = k }, .bf16);
    var xb = try zml.Buffer.fromBytes(io, platform, lhs.shape(), std.mem.asBytes(&bs));
    defer xb.deinit();
    for ([_]NTile{ .n128, .n256 }) |n_tile| {
        var exe = try platform.compileFn(allocator, io, localRebasedFp8, .{ lhs, wr, sr, zml.DataType.f32, n_tile }, .{});
        defer exe.deinit();
        var out = try exe.eval(allocator, io, .{ xb, wb, sb });
        defer out.deinit();
        const got = try out.getValue([m][n]f32, io);
        var error_sq: f64 = 0;
        var reference_sq: f64 = 0;
        for (got, 0..) |row, mi| for (row, 0..) |v, ni| {
            var expected: f32 = 0;
            var magnitude: f32 = 0;
            for (0..k) |ki| {
                const term = xs[mi][ki].toF32() * ws[ni][ki].toF32() * rs[ni / 32][ki / group].toF32();
                expected += term;
                magnitude += @abs(term);
            }
            // Bound individual error against the sum of absolute products so
            // a near-zero result from cancellation can still pass.
            try std.testing.expectApproxEqAbs(expected, v, 0.0001 + 0.002 * magnitude);
            const diff: f64 = @as(f64, v) - @as(f64, expected);
            error_sq += diff * diff;
            reference_sq += @as(f64, expected) * @as(f64, expected);
        };
        // Check the whole output at both N tiles against the independent dot.
        try std.testing.expect(@sqrt(error_sq / reference_sq) <= 0.006);
    }
}

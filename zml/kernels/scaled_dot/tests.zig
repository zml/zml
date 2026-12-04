const std = @import("std");

const func = @import("mlir/dialects/func");
const mlir = @import("mlir");
const zml = @import("zml");
const scaled_dot = @import("zml/kernels/scaled_dot");
const DataType = zml.DataType;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

fn fillDeterministicF32(slice: []f32, seed: u64, scale_mag: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (slice) |*v| {
        const u = rng.float(f32) * 2.0 - 1.0;
        v.* = u * scale_mag;
    }
}

fn readElemAsF64(slice: zml.Slice, idx: usize) f64 {
    return switch (slice.dtype()) {
        .f32 => @floatCast(slice.items(f32)[idx]),
        .bf16 => @floatCast(slice.items(zml.floats.BFloat16)[idx].toF32()),
        .f8e4m3fn => @floatCast(slice.items(zml.floats.Float8E4M3FN)[idx].toF32()),
        .f8e5m2 => @floatCast(slice.items(zml.floats.Float8E5M2)[idx].toF32()),
        .f8e8m0 => blk: {
            const v = slice.items(zml.floats.Float8E8M0)[idx];
            if (v.exponent == 255) break :blk std.math.nan(f64);
            break :blk @floatCast(v.toF32());
        },
        .u8 => blk: {
            const exp = slice.items(u8)[idx];
            if (exp == 255) break :blk std.math.nan(f64);
            break :blk @floatCast((zml.floats.Float8E8M0{ .exponent = exp }).toF32());
        },
        else => unreachable,
    };
}

fn writeF32ToSlice(slice: *zml.Slice, idx: usize, val: f32) void {
    switch (slice.dtype()) {
        .f32 => slice.items(f32)[idx] = val,
        .bf16 => slice.items(zml.floats.BFloat16)[idx] = .fromF32(val),
        .f8e4m3fn => slice.items(zml.floats.Float8E4M3FN)[idx] = .fromF32(val),
        .f8e5m2 => slice.items(zml.floats.Float8E5M2)[idx] = .fromF32(val),
        .f8e8m0 => slice.items(zml.floats.Float8E8M0)[idx] = .fromF32(val),
        .u8 => slice.items(u8)[idx] = zml.floats.Float8E8M0.fromF32(val).exponent,
        else => unreachable,
    }
}

fn makeQuantizedSlice(allocator: std.mem.Allocator, shape: Shape, seed: u64, mag: f32) !zml.Slice {
    const sl = try zml.Slice.alloc(allocator, shape);
    const tmp = try allocator.alloc(f32, @intCast(shape.count()));
    defer allocator.free(tmp);
    fillDeterministicF32(tmp, seed, mag);
    for (tmp, 0..) |v, i| {
        writeF32ToSlice(&@constCast(&sl).*, i, v);
    }
    return sl;
}

fn makePositiveScaleSlice(allocator: std.mem.Allocator, shape: Shape, seed: u64, lo: f32, hi: f32) !zml.Slice {
    const sl = try zml.Slice.alloc(allocator, shape);
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (0..@intCast(shape.count())) |i| {
        const v = lo + rng.float(f32) * (hi - lo);
        writeF32ToSlice(&@constCast(&sl).*, i, v);
    }
    return sl;
}

const RefOpts = struct {
    block_n: i64,
    block_k: i64,
    out_dtype: DataType = .bf16,
    lhs_block_k: ?i64 = null,
};

fn callScaledDot(lhs: Tensor, rhs: Tensor, lhs_scale: ?Tensor, rhs_scale: Tensor, out_dtype: DataType) Tensor {
    if (lhs.rank() == 3) {
        return scaled_dot.call(lhs, rhs, lhs_scale, rhs_scale, Shape.init(.{ lhs.dim(0), lhs.dim(1), rhs.dim(1) }, out_dtype), .{
            .lhs_batching = &.{0},
            .rhs_batching = &.{0},
            .lhs_contracting = &.{2},
            .rhs_contracting = &.{2},
        });
    }
    std.debug.assert(lhs.rank() == 2 and rhs.rank() == 2);
    return scaled_dot.call(lhs, rhs, lhs_scale, rhs_scale, Shape.init(.{ lhs.dim(0), rhs.dim(0) }, out_dtype), .{
        .lhs_batching = &.{},
        .rhs_batching = &.{},
        .lhs_contracting = &.{1},
        .rhs_contracting = &.{1},
    });
}

fn emitW8A16Mlir(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    lhs_shape: Shape,
    rhs_shape: Shape,
    lhs_scale_shape: ?Shape,
    rhs_scale_shape: Shape,
    out_dtype: DataType,
) ![]u8 {
    var compiler: zml.Compiler = .init(allocator, io, platform, .{});
    defer compiler.deinit();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = compiler.pushBlock(block);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, lhs_shape), compiler.unknown_location);
    const lhs_t = Tensor.fromShape(lhs_shape);
    scope.registerTensorAsBlockArgument(lhs_t.id, 0);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, rhs_shape), compiler.unknown_location);
    const rhs_t = Tensor.fromShape(rhs_shape);
    scope.registerTensorAsBlockArgument(rhs_t.id, 1);

    _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, rhs_scale_shape), compiler.unknown_location);
    const rs_t = Tensor.fromShape(rhs_scale_shape);
    scope.registerTensorAsBlockArgument(rs_t.id, 2);

    const ls_t: ?Tensor = if (lhs_scale_shape) |lss| blk: {
        _ = block.addArgument(zml.mlir.Type.rankedTensor(compiler.mlir_ctx, lss), compiler.unknown_location);
        const lt = Tensor.fromShape(lss);
        scope.registerTensorAsBlockArgument(lt.id, 3);
        break :blk lt;
    } else null;

    compiler.activate();
    const out_t = callScaledDot(lhs_t, rhs_t, ls_t, rs_t, out_dtype);
    _ = func.returns(compiler.mlir_ctx, &.{out_t.value()}, compiler.unknown_location).appendTo(block);
    compiler.deactivate();

    scope.pop();

    _ = func.func(compiler.mlir_ctx, .{
        .name = "main",
        .block = block,
        .location = compiler.unknown_location,
        .verify = false,
    }).appendTo(compiler.module.body());

    try compiler.mlir_pass_manager.runOnOp(compiler.module.operation());

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try aw.writer.print("{f}", .{compiler.module.operation().fmt(.{ .debug_info = false })});
    return aw.toOwnedSlice();
}

test "W8A16 scaled_dot MLIR lowering verify zero HBM expansion" {
    const platform = zml.testing.env();
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Decode M=6, fp8_block32 (.f8e8m0 and .u8) -> tpu_custom_call, compact scale tensor, zero HBM dequant
    inline for (.{ DataType.f8e8m0, DataType.u8 }) |scale_dt| {
        const mlir_str = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 6, 512 }, .bf16),
            Shape.init(.{ 512, 512 }, .f8e4m3fn),
            null,
            Shape.init(.{ 16, 16 }, scale_dt),
            .bf16,
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<32x128xui8>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<512x512xbf16>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<512x512xf32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.dot_general") == null);
    }

    // 2. Prefill M=512, N=1024, mxfp8 (.f8e8m0), f32 out -> tpu_custom_call, compact [1024, 128] scale
    {
        const mlir_str = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 512, 512 }, .bf16),
            Shape.init(.{ 1024, 512 }, .f8e4m3fn),
            null,
            Shape.init(.{ 1024, 16 }, .f8e8m0),
            .f32,
        );
        defer a.free(mlir_str);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<1024x128xui8>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<1024x512xbf16>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "tensor<1024x512xf32>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_str, "stablehlo.dot_general") == null);
    }

    // 3. Non-aligned M=3, N=192, K=96 (< 256) fp8_block128 (.f32 scales) + 3D batched + pre-quantized FP8 lhs (bk=32)
    {
        const mlir_k96 = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 3, 96 }, .bf16),
            Shape.init(.{ 192, 96 }, .f8e4m3fn),
            null,
            Shape.init(.{ 2, 1 }, .f32),
            .bf16,
        );
        defer a.free(mlir_k96);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k96, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k96, "tensor<3x192xbf16>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k96, "tensor<8x128xf32>") != null);

        const mlir_3d = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 2, 16, 256 }, .f8e4m3fn),
            Shape.init(.{ 2, 256, 256 }, .f8e4m3fn),
            Shape.init(.{ 2, 16, 8 }, .f8e8m0),
            Shape.init(.{ 2, 8, 8 }, .f8e8m0),
            .f32,
        );
        defer a.free(mlir_3d);
        try std.testing.expect(std.mem.indexOf(u8, mlir_3d, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_3d, "tensor<2x16x256xf32>") != null);
    }

    // 4. Regression (Bug 1): fp8_block32 prefill with K = 12288 (`n_in > 1`) keeps full-K `rhs_scale` (`tensor<32x384xui8>`)
    {
        const mlir_k12k = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 512, 12288 }, .bf16),
            Shape.init(.{ 768, 12288 }, .f8e4m3fn),
            null,
            Shape.init(.{ 24, 384 }, .f8e8m0),
            .bf16,
        );
        defer a.free(mlir_k12k);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tensor<32x384xui8>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tensor<768x12288xbf16>") == null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_k12k, "tensor<768x12288xf32>") == null);
    }

    // 5. Regression: decode with unscaled/pre-quantized `.f8e4m3fn` (`M = 1`, `M = 6`) pads HBM LHS to 32 rows
    {
        const mlir_unscaled = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 6, 256 }, .f8e4m3fn),
            Shape.init(.{ 256, 256 }, .f8e4m3fn),
            null,
            Shape.init(.{ 8, 8 }, .f8e8m0),
            .bf16,
        );
        defer a.free(mlir_unscaled);
        try std.testing.expect(std.mem.indexOf(u8, mlir_unscaled, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_unscaled, "tensor<32x256xf8E4M3FN>") != null);

        const mlir_prequant_m1 = try emitW8A16Mlir(
            a,
            io,
            platform,
            Shape.init(.{ 1, 256 }, .f8e4m3fn),
            Shape.init(.{ 256, 256 }, .f8e4m3fn),
            Shape.init(.{ 1, 8 }, .f8e8m0),
            Shape.init(.{ 8, 8 }, .f8e8m0),
            .bf16,
        );
        defer a.free(mlir_prequant_m1);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prequant_m1, "tpu_custom_call") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prequant_m1, "tensor<32x256xf8E4M3FN>") != null);
        try std.testing.expect(std.mem.indexOf(u8, mlir_prequant_m1, "tensor<32x128xui8>") != null);
    }
}

fn hostW8A16ReferenceF64(
    allocator: std.mem.Allocator,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: RefOpts,
) !zml.Slice {
    const lhs_dims = lhs.shape.dims();
    const rhs_dims = rhs.shape.dims();
    const m = lhs_dims[lhs_dims.len - 2];
    const k = lhs_dims[lhs_dims.len - 1];
    const n = rhs_dims[rhs_dims.len - 2];

    var b_lhs: i64 = 1;
    for (lhs_dims[0 .. lhs_dims.len - 2]) |d| b_lhs *= d;
    var b_rhs: i64 = 1;
    for (rhs_dims[0 .. rhs_dims.len - 2]) |d| b_rhs *= d;

    var out_dims_buf: [Shape.MAX_RANK]i64 = undefined;
    @memcpy(out_dims_buf[0 .. lhs_dims.len - 2], lhs_dims[0 .. lhs_dims.len - 2]);
    out_dims_buf[lhs_dims.len - 2] = m;
    out_dims_buf[lhs_dims.len - 1] = n;
    const out = try zml.Slice.alloc(allocator, Shape.init(out_dims_buf[0..lhs_dims.len], .f32));
    errdefer out.free(allocator);

    const k_s_rhs = @divCeil(k, opts.block_k);
    const ls_bk: i64 = opts.lhs_block_k orelse k;
    const ls_k_count: i64 = if (lhs_scale) |ls| ls.shape.dim(ls.shape.rank() - 1) else 1;

    const lhs_f64 = try allocator.alloc(f64, @intCast(b_lhs * m * k));
    defer allocator.free(lhs_f64);
    for (0..@intCast(b_lhs)) |bu| {
        const b: i64 = @intCast(bu);
        for (0..@intCast(m)) |mu| {
            const mi: i64 = @intCast(mu);
            for (0..@intCast(k)) |ku| {
                const ki: i64 = @intCast(ku);
                const idx: usize = @intCast((b * m + mi) * k + ki);
                var lv = readElemAsF64(lhs, idx);
                if (lhs_scale) |ls| {
                    const ls_dims = ls.shape.dims();
                    const ls_m = ls_dims[ls_dims.len - 2];
                    const b_ls: i64 = if (ls_dims.len > 2) ls_dims[0] else 1;
                    const lb: i64 = if (b_ls > 1) b else 0;
                    const lm: i64 = if (ls_m > 1) mi else 0;
                    const lk: i64 = if (ls_k_count > 1) @divFloor(ki, ls_bk) else 0;
                    lv *= readElemAsF64(ls, @intCast((lb * ls_m + lm) * ls_k_count + lk));
                }
                lhs_f64[idx] = @floatCast(@as(f32, @floatCast(zml.floats.BFloat16.fromF32(@floatCast(lv)).toF32())));
            }
        }
    }

    const rhs_f64 = try allocator.alloc(f64, @intCast(b_rhs * n * k));
    defer allocator.free(rhs_f64);
    for (0..@intCast(b_rhs)) |bu| {
        const b: i64 = @intCast(bu);
        for (0..@intCast(n)) |nu| {
            const ni: i64 = @intCast(nu);
            const ns_idx = @divFloor(ni, opts.block_n);
            for (0..@intCast(k)) |ku| {
                const ki: i64 = @intCast(ku);
                const ks_idx = @divFloor(ki, opts.block_k);
                const idx: usize = @intCast((b * n + ni) * k + ki);
                const rs_val = readElemAsF64(rhs_scale, @intCast((b * @divCeil(n, opts.block_n) + ns_idx) * k_s_rhs + ks_idx));
                const deq: f32 = @floatCast(readElemAsF64(rhs, idx) * rs_val);
                rhs_f64[idx] = @floatCast(zml.floats.BFloat16.fromF32(deq).toF32());
            }
        }
    }

    const out_items = out.items(f32);
    for (0..@intCast(b_lhs)) |bu| {
        const b: i64 = @intCast(bu);
        const rb: i64 = if (b_rhs > 1) b else 0;
        for (0..@intCast(m)) |mu| {
            const mi: i64 = @intCast(mu);
            const l_base: usize = @intCast((b * m + mi) * k);
            for (0..@intCast(n)) |nu| {
                const ni: i64 = @intCast(nu);
                const r_base: usize = @intCast((rb * n + ni) * k);
                var acc: f64 = 0.0;
                for (0..@intCast(k)) |ku| {
                    acc += lhs_f64[l_base + ku] * rhs_f64[r_base + ku];
                }
                out_items[@intCast((b * m + mi) * n + ni)] = @floatCast(acc);
            }
        }
    }
    return out;
}

test "TPU W8A16 scaled_dot decode/prefill, E8M0 0x00/0xFF->NaN, 3D, and pre-quantized lhs" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Decode (M=6, N=320, K=512 fp8_block32 .f8e8m0) & Prefill (M=320, N=320, K=512 fp8_block32 .u8)
    inline for (.{
        .{ .m = @as(i64, 6), .s_dt = DataType.f8e8m0, .out_dt = DataType.bf16 },
        .{ .m = @as(i64, 320), .s_dt = DataType.u8, .out_dt = DataType.f32 },
    }) |tc| {
        const n: i64 = 320;
        const k: i64 = 512;
        const lhs = try makeQuantizedSlice(a, Shape.init(.{ tc.m, k }, .bf16), 2100 + @as(u64, @intCast(tc.m)), 1.0);
        defer lhs.free(a);
        const rhs = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 2101 + @as(u64, @intCast(tc.m)), 1.0);
        defer rhs.free(a);
        const rs = try makePositiveScaleSlice(a, Shape.init(.{ @divCeil(n, 32), @divCeil(k, 32) }, tc.s_dt), 2102 + @as(u64, @intCast(tc.m)), 0.25, 2.0);
        defer rs.free(a);

        const opts: RefOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = tc.out_dt };
        const exp_f32 = try hostW8A16ReferenceF64(a, lhs, rhs, null, rs, opts);
        defer exp_f32.free(a);
        const exp = try zml.Slice.alloc(a, exp_f32.shape.withDtype(tc.out_dt));
        defer exp.free(a);
        for (0..@intCast(exp_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp).*, i, exp_f32.items(f32)[i]);

        var lb = try zml.Buffer.fromSlice(io, platform, lhs);
        defer lb.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs);
        defer rb.deinit();
        var rsb = try zml.Buffer.fromSlice(io, platform, rs);
        defer rsb.deinit();

        const Local = struct {
            fn call(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return callScaledDot(x, w, null, s, tc.out_dt);
            }
        };
        const exe = try zml.module.compile(a, io, Local.call, .{ Tensor.fromShape(lhs.shape), Tensor.fromShape(rhs.shape), Tensor.fromShape(rs.shape) }, platform, .{});
        defer exe.deinit();
        var out_b = try exe.eval(a, io, .{ lb, rb, rsb });
        defer out_b.deinit();
        try zml.testing.expectClose(io, exp, out_b, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
    }

    // 2. Targeted E8M0 0x00 -> 2^-127, 0xFE -> 2^127, and 0xFF -> NaN across bn=256/512/1024 (N=256/512/2048) & M=6/320
    inline for (.{ @as(i64, 6), @as(i64, 320) }) |m_ext| {
        const k_ext: i64 = 256;
        const lhs_ext = try zml.Slice.alloc(a, Shape.init(.{ m_ext, k_ext }, .bf16));
        defer lhs_ext.free(a);
        for (0..@intCast(m_ext)) |mi| {
            const row_base = mi * @as(usize, @intCast(k_ext));
            for (0..@intCast(k_ext)) |ki| {
                const val: f32 = if (ki >= 32 and ki < 64) std.math.ldexp(@as(f32, 1.0), -120) else 1.0;
                lhs_ext.items(zml.floats.BFloat16)[row_base + ki] = .fromF32(val);
            }
        }
        var lb_ext = try zml.Buffer.fromSlice(io, platform, lhs_ext);
        defer lb_ext.deinit();

        const n_list = [_]i64{ 256, 512, 2048 };
        var r_slices: [n_list.len]zml.Slice = undefined;
        var rs_slices: [n_list.len]zml.Slice = undefined;
        var r_bufs: [n_list.len]zml.Buffer = undefined;
        var rs_bufs: [n_list.len]zml.Buffer = undefined;
        for (n_list, 0..) |n_ext, idx| {
            r_slices[idx] = try zml.Slice.alloc(a, Shape.init(.{ n_ext, k_ext }, .f8e4m3fn));
            for (r_slices[idx].items(zml.floats.Float8E4M3FN)) |*v| v.* = .fromF32(1.0);
            const n_s_ext = @divExact(n_ext, 32);
            const k_s_ext = @divExact(k_ext, 32);
            rs_slices[idx] = try zml.Slice.alloc(a, Shape.init(.{ n_s_ext, k_s_ext }, .f8e8m0));
            const rs_items = rs_slices[idx].items(zml.floats.Float8E8M0);
            for (0..@intCast(n_s_ext)) |ns| {
                const row_s = rs_items[ns * @as(usize, @intCast(k_s_ext)) ..][0..@intCast(k_s_ext)];
                if (ns == 0) {
                    // block (0, 0) = 0xFF (NaN) -> all N in [0..32) must produce NaN
                    row_s[0] = .{ .exponent = 0xFF };
                    for (row_s[1..]) |*s| s.* = .{ .exponent = 127 };
                } else if (ns == 2) {
                    // all blocks = 0x00 (2^-127 subnormal, flushed to 0.0 by TPU7x VPU FTZ) -> finite < 1e-34 (neither NaN nor 1.0)
                    for (row_s) |*s| s.* = .{ .exponent = 0x00 };
                } else {
                    // ns == 1 and ns >= 3 (covers bn=256/512/1024 tiles & split_rhs_dma=2):
                    // kb=0: 0x00 (2^-127), kb=1: 0xFE (2^127 * lhs=2^-120 -> 4096.0), kb=2..7: 127 (192.0) -> exact 4288.0
                    row_s[0] = .{ .exponent = 0x00 };
                    row_s[1] = .{ .exponent = 0xFE };
                    for (row_s[2..]) |*s| s.* = .{ .exponent = 127 };
                }
            }
            r_bufs[idx] = try zml.Buffer.fromSlice(io, platform, r_slices[idx]);
            rs_bufs[idx] = try zml.Buffer.fromSlice(io, platform, rs_slices[idx]);
        }
        defer for (&r_slices, &rs_slices, &r_bufs, &rs_bufs) |*rsl, *rssl, *rb, *rsb| {
            rb.deinit();
            rsb.deinit();
            rsl.free(a);
            rssl.free(a);
        };

        const ExtFns = struct {
            fn forward(x: Tensor, w0: Tensor, s0: Tensor, w1: Tensor, s1: Tensor, w2: Tensor, s2: Tensor) [3]Tensor {
                return .{
                    callScaledDot(x, w0, null, s0, .f32),
                    callScaledDot(x, w1, null, s1, .f32),
                    callScaledDot(x, w2, null, s2, .f32),
                };
            }
        };
        const exe = try zml.module.compile(a, io, ExtFns.forward, .{
            Tensor.fromShape(lhs_ext.shape),
            Tensor.fromShape(r_slices[0].shape),
            Tensor.fromShape(rs_slices[0].shape),
            Tensor.fromShape(r_slices[1].shape),
            Tensor.fromShape(rs_slices[1].shape),
            Tensor.fromShape(r_slices[2].shape),
            Tensor.fromShape(rs_slices[2].shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_ext: [3]zml.Buffer = undefined;
        runner.run(io, .{ lb_ext, r_bufs[0], rs_bufs[0], r_bufs[1], rs_bufs[1], r_bufs[2], rs_bufs[2] }, .{ &out_ext[0], &out_ext[1], &out_ext[2] }, .{ .wait = true });
        defer for (&out_ext) |*ob| ob.deinit();

        for (n_list, 0..) |n_ext, idx| {
            const out_sl = try out_ext[idx].toSliceAlloc(a, io);
            defer out_sl.free(a);
            const items = out_sl.items(f32);
            const nu: usize = @intCast(n_ext);
            for (0..@intCast(m_ext)) |mi| {
                const row = items[mi * nu ..][0..nu];
                for (0..32) |ni| try std.testing.expect(std.math.isNan(row[ni]));
                for (32..64) |ni| try std.testing.expectEqual(@as(f32, 4288.0), row[ni]);
                for (64..96) |ni| {
                    // TPU7x VPU flushes 2^-127 FP32 subnormal (0x00) to 0.0; verify finite and < 1e-34 (neither NaN nor 1.0).
                    try std.testing.expect(std.math.isFinite(row[ni]));
                    try std.testing.expect(@abs(row[ni]) < 1e-34);
                }
                for (96..nu) |ni| try std.testing.expectEqual(@as(f32, 4288.0), row[ni]);
            }
        }
    }

    // 3. Prefill (K=1024, fp8_block32) + pre-quantized lhs (K=384, lhs_block_k=128) + 3D batched (B=2)
    {
        const lhs_nin = try makeQuantizedSlice(a, Shape.init(.{ 320, 1024 }, .bf16), 2120, 1.0);
        defer lhs_nin.free(a);
        const rhs_nin = try makeQuantizedSlice(a, Shape.init(.{ 256, 1024 }, .f8e4m3fn), 2121, 1.0);
        defer rhs_nin.free(a);
        const rs_nin = try makePositiveScaleSlice(a, Shape.init(.{ 8, 32 }, .f8e8m0), 2122, 0.25, 2.0);
        defer rs_nin.free(a);
        const opts_nin: RefOpts = .{
            .block_n = 32,
            .block_k = 32,
            .out_dtype = .bf16,
        };
        const exp_nin_f32 = try hostW8A16ReferenceF64(a, lhs_nin, rhs_nin, null, rs_nin, opts_nin);
        defer exp_nin_f32.free(a);
        const exp_nin = try zml.Slice.alloc(a, exp_nin_f32.shape.withDtype(.bf16));
        defer exp_nin.free(a);
        for (0..@intCast(exp_nin_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp_nin).*, i, exp_nin_f32.items(f32)[i]);

        const lhs_pq = try makeQuantizedSlice(a, Shape.init(.{ 6, 384 }, .f8e4m3fn), 2130, 1.0);
        defer lhs_pq.free(a);
        const ls_pq = try makePositiveScaleSlice(a, Shape.init(.{ 6, 3 }, .f32), 2131, 0.25, 1.5);
        defer ls_pq.free(a);
        const rhs_pq = try makeQuantizedSlice(a, Shape.init(.{ 256, 384 }, .f8e4m3fn), 2132, 1.0);
        defer rhs_pq.free(a);
        const rs_pq = try makePositiveScaleSlice(a, Shape.init(.{ 256, 12 }, .f8e8m0), 2133, 0.25, 2.0);
        defer rs_pq.free(a);
        const opts_pq: RefOpts = .{ .block_n = 1, .block_k = 32, .out_dtype = .f32, .lhs_block_k = 128 };
        const exp_pq = try hostW8A16ReferenceF64(a, lhs_pq, rhs_pq, ls_pq, rs_pq, opts_pq);
        defer exp_pq.free(a);

        // 3D batched with canonical non-decreasing dims (2 <= 16 <= 256)
        const lhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 16, 256 }, .bf16), 2140, 1.0);
        defer lhs_3d.free(a);
        const rhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 256, 256 }, .f8e4m3fn), 2141, 1.0);
        defer rhs_3d.free(a);
        const rs_3d = try makePositiveScaleSlice(a, Shape.init(.{ 2, 2, 2 }, .f32), 2142, 0.25, 1.5);
        defer rs_3d.free(a);
        const opts_3d: RefOpts = .{ .block_n = 128, .block_k = 128, .out_dtype = .f32 };
        const exp_3d = try hostW8A16ReferenceF64(a, lhs_3d, rhs_3d, null, rs_3d, opts_3d);
        defer exp_3d.free(a);

        var ln_b = try zml.Buffer.fromSlice(io, platform, lhs_nin);
        defer ln_b.deinit();
        var rn_b = try zml.Buffer.fromSlice(io, platform, rhs_nin);
        defer rn_b.deinit();
        var rsn_b = try zml.Buffer.fromSlice(io, platform, rs_nin);
        defer rsn_b.deinit();
        var lp_b = try zml.Buffer.fromSlice(io, platform, lhs_pq);
        defer lp_b.deinit();
        var lsp_b = try zml.Buffer.fromSlice(io, platform, ls_pq);
        defer lsp_b.deinit();
        var rp_b = try zml.Buffer.fromSlice(io, platform, rhs_pq);
        defer rp_b.deinit();
        var rsp_b = try zml.Buffer.fromSlice(io, platform, rs_pq);
        defer rsp_b.deinit();
        var l3_b = try zml.Buffer.fromSlice(io, platform, lhs_3d);
        defer l3_b.deinit();
        var r3_b = try zml.Buffer.fromSlice(io, platform, rhs_3d);
        defer r3_b.deinit();
        var rs3_b = try zml.Buffer.fromSlice(io, platform, rs_3d);
        defer rs3_b.deinit();

        const Fns = struct {
            fn forward(x0: Tensor, w0: Tensor, s0: Tensor, x1: Tensor, ls1: Tensor, w1: Tensor, s1: Tensor, x2: Tensor, w2: Tensor, s2: Tensor) [3]Tensor {
                return .{
                    callScaledDot(x0, w0, null, s0, opts_nin.out_dtype),
                    callScaledDot(x1, w1, ls1, s1, opts_pq.out_dtype),
                    callScaledDot(x2, w2, null, s2, opts_3d.out_dtype),
                };
            }
        };
        const exe = try zml.module.compile(a, io, Fns.forward, .{
            Tensor.fromShape(lhs_nin.shape), Tensor.fromShape(rhs_nin.shape), Tensor.fromShape(rs_nin.shape),
            Tensor.fromShape(lhs_pq.shape),  Tensor.fromShape(ls_pq.shape),   Tensor.fromShape(rhs_pq.shape),
            Tensor.fromShape(rs_pq.shape),   Tensor.fromShape(lhs_3d.shape),  Tensor.fromShape(rhs_3d.shape),
            Tensor.fromShape(rs_3d.shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [3]zml.Buffer = undefined;
        runner.run(io, .{ ln_b, rn_b, rsn_b, lp_b, lsp_b, rp_b, rsp_b, l3_b, r3_b, rs3_b }, .{ &out_b[0], &out_b[1], &out_b[2] }, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        try zml.testing.expectClose(io, exp_nin, out_b[0], .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
        try zml.testing.expectClose(io, exp_pq, out_b[1], .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
        try zml.testing.expectClose(io, exp_3d, out_b[2], .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
    }
}

fn hostW8A16ReferenceRowsF64(
    allocator: std.mem.Allocator,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: RefOpts,
    row_indices: []const usize,
) !zml.Slice {
    const m = lhs.shape.dim(0);
    const k = lhs.shape.dim(1);
    const n = rhs.shape.dim(0);
    const k_s_rhs = @divCeil(k, opts.block_k);
    const ls_bk: i64 = opts.lhs_block_k orelse k;
    const ls_k_count: i64 = if (lhs_scale) |ls| ls.shape.dim(ls.shape.rank() - 1) else 1;

    const lhs_rows_f64 = try allocator.alloc(f64, row_indices.len * @as(usize, @intCast(k)));
    defer allocator.free(lhs_rows_f64);
    for (row_indices, 0..) |mu, ri| {
        const mi: i64 = @intCast(mu);
        std.debug.assert(mi < m);
        for (0..@intCast(k)) |ku| {
            const ki: i64 = @intCast(ku);
            const src_idx: usize = @intCast(mi * k + ki);
            var lv = readElemAsF64(lhs, src_idx);
            if (lhs_scale) |ls| {
                const ls_dims = ls.shape.dims();
                const ls_m = ls_dims[ls_dims.len - 2];
                const lm: i64 = if (ls_m > 1) mi else 0;
                const lk: i64 = if (ls_k_count > 1) @divFloor(ki, ls_bk) else 0;
                lv *= readElemAsF64(ls, @intCast(lm * ls_k_count + lk));
            }
            lhs_rows_f64[ri * @as(usize, @intCast(k)) + ku] = @floatCast(@as(f32, @floatCast(zml.floats.BFloat16.fromF32(@floatCast(lv)).toF32())));
        }
    }

    const rhs_f64 = try allocator.alloc(f64, @intCast(n * k));
    defer allocator.free(rhs_f64);
    for (0..@intCast(n)) |nu| {
        const ni: i64 = @intCast(nu);
        const ns_idx = @divFloor(ni, opts.block_n);
        for (0..@intCast(k)) |ku| {
            const ki: i64 = @intCast(ku);
            const ks_idx = @divFloor(ki, opts.block_k);
            const idx: usize = @intCast(ni * k + ki);
            const rs_val = readElemAsF64(rhs_scale, @intCast(ns_idx * k_s_rhs + ks_idx));
            const deq: f32 = @floatCast(readElemAsF64(rhs, idx) * rs_val);
            rhs_f64[idx] = @floatCast(zml.floats.BFloat16.fromF32(deq).toF32());
        }
    }

    const out = try zml.Slice.alloc(allocator, Shape.init(.{ @as(i64, @intCast(row_indices.len)), n }, opts.out_dtype));
    errdefer out.free(allocator);
    for (0..row_indices.len) |ri| {
        const l_base = ri * @as(usize, @intCast(k));
        for (0..@intCast(n)) |nu| {
            const r_base = nu * @as(usize, @intCast(k));
            var acc: f64 = 0.0;
            for (0..@intCast(k)) |ku| {
                acc += lhs_rows_f64[l_base + ku] * rhs_f64[r_base + ku];
            }
            writeF32ToSlice(&@constCast(&out).*, ri * @as(usize, @intCast(n)) + nu, @floatCast(acc));
        }
    }
    return out;
}

fn expectW8A16Close(
    allocator: std.mem.Allocator,
    io: std.Io,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: RefOpts,
    actual: zml.Buffer,
) !void {
    const exp_f32 = try hostW8A16ReferenceF64(allocator, lhs, rhs, lhs_scale, rhs_scale, opts);
    defer exp_f32.free(allocator);
    const exp = try zml.Slice.alloc(allocator, exp_f32.shape.withDtype(opts.out_dtype));
    defer exp.free(allocator);
    for (0..@intCast(exp_f32.shape.count())) |i| writeF32ToSlice(&@constCast(&exp).*, i, exp_f32.items(f32)[i]);
    try zml.testing.expectClose(io, exp, actual, .{ .absolute_tolerance = 0.25, .relative_tolerance = 0.03, .minimum_close_fraction = 0.999 });
}

fn expectW8A16RowsClose(
    allocator: std.mem.Allocator,
    io: std.Io,
    lhs: zml.Slice,
    rhs: zml.Slice,
    lhs_scale: ?zml.Slice,
    rhs_scale: zml.Slice,
    opts: RefOpts,
    actual: zml.Buffer,
    row_indices: []const usize,
) !void {
    const exp_rows = try hostW8A16ReferenceRowsF64(allocator, lhs, rhs, lhs_scale, rhs_scale, opts, row_indices);
    defer exp_rows.free(allocator);
    const actual_sl = try actual.toSliceAlloc(allocator, io);
    defer actual_sl.free(allocator);

    const n: usize = @intCast(rhs.shape.dim(0));
    const sampled_act = try zml.Slice.alloc(allocator, exp_rows.shape);
    defer sampled_act.free(allocator);
    for (row_indices, 0..) |mi, ri| {
        for (0..n) |ni| {
            const v = readElemAsF64(actual_sl, mi * n + ni);
            writeF32ToSlice(&@constCast(&sampled_act).*, ri * n + ni, @floatCast(v));
        }
    }

    var close_count: usize = 0;
    const total = row_indices.len * n;
    for (0..total) |i| {
        const av = readElemAsF64(sampled_act, i);
        const ev = readElemAsF64(exp_rows, i);
        try std.testing.expect(std.math.isFinite(av) and std.math.isFinite(ev));
        const scale = @max(@abs(av), @abs(ev));
        if (@abs(av - ev) <= 0.5 + 0.03 * scale) close_count += 1;
    }
    const frac = @as(f64, @floatFromInt(close_count)) / @as(f64, @floatFromInt(total));
    try std.testing.expect(frac >= 0.999);
}

test "TPU W8A16 scaled_dot unaligned layouts, K=12288, and pre-quantized lhs modes" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // Group A: Unaligned M/N/K, XLA {0,1}/{2,0,1} layouts, K%256!=0, K%32!=0, 3D batched
    {
        const UnalignedCase = struct {
            b: i64 = 1,
            m: i64,
            n: i64,
            k: i64,
            bn: i64,
            bk: i64,
            rs_dt: DataType,
            out_dt: DataType,
            seed: u64,
        };
        const cases = [_]UnalignedCase{
            .{ .m = 512, .n = 2112, .k = 128, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3001 },
            .{ .m = 289, .n = 33, .k = 384, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3011 },
            .{ .m = 1, .n = 2112, .k = 640, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3021 },
            .{ .m = 6, .n = 2112, .k = 128, .bn = 1, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3031 },
            .{ .m = 17, .n = 2112, .k = 384, .bn = 128, .bk = 128, .rs_dt = .f32, .out_dt = .bf16, .seed = 3041 },
            .{ .m = 33, .n = 256, .k = 256, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .f32, .seed = 3051 },
            .{ .b = 3, .m = 17, .n = 300, .k = 384, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3061 },
            .{ .m = 6, .n = 33, .k = 100, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3071 },
            .{ .m = 288, .n = 320, .k = 512, .bn = 32, .bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3081 },
        };
        const n_cases = cases.len;
        var lhs_h: [n_cases]zml.Slice = undefined;
        var rhs_h: [n_cases]zml.Slice = undefined;
        var rs_h: [n_cases]zml.Slice = undefined;
        var lhs_b: [n_cases]zml.Buffer = undefined;
        var rhs_b: [n_cases]zml.Buffer = undefined;
        var rs_b: [n_cases]zml.Buffer = undefined;
        var in_shapes: [n_cases * 3]Tensor = undefined;
        var in_bufs: [n_cases * 3]zml.Buffer = undefined;
        inline for (cases, 0..) |tc, i| {
            const l_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.m, tc.k }, .bf16) else Shape.init(.{ tc.m, tc.k }, .bf16);
            const r_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.n, tc.k }, .f8e4m3fn) else Shape.init(.{ tc.n, tc.k }, .f8e4m3fn);
            const ns = @divCeil(tc.n, tc.bn);
            const ks = @divCeil(tc.k, tc.bk);
            const rs_shape = if (tc.b > 1) Shape.init(.{ tc.b, ns, ks }, tc.rs_dt) else Shape.init(.{ ns, ks }, tc.rs_dt);
            lhs_h[i] = try makeQuantizedSlice(a, l_shape, tc.seed, 1.0);
            rhs_h[i] = try makeQuantizedSlice(a, r_shape, tc.seed + 1, 1.0);
            rs_h[i] = try makePositiveScaleSlice(a, rs_shape, tc.seed + 2, 0.25, 2.0);
            lhs_b[i] = try zml.Buffer.fromSlice(io, platform, lhs_h[i]);
            rhs_b[i] = try zml.Buffer.fromSlice(io, platform, rhs_h[i]);
            rs_b[i] = try zml.Buffer.fromSlice(io, platform, rs_h[i]);
            in_shapes[i * 3 + 0] = Tensor.fromShape(l_shape);
            in_shapes[i * 3 + 1] = Tensor.fromShape(r_shape);
            in_shapes[i * 3 + 2] = Tensor.fromShape(rs_shape);
            in_bufs[i * 3 + 0] = lhs_b[i];
            in_bufs[i * 3 + 1] = rhs_b[i];
            in_bufs[i * 3 + 2] = rs_b[i];
        }
        defer for (0..n_cases) |i| {
            lhs_b[i].deinit();
            rhs_b[i].deinit();
            rs_b[i].deinit();
            lhs_h[i].free(a);
            rhs_h[i].free(a);
            rs_h[i].free(a);
        };

        const GroupAFn = struct {
            fn forward(ins: [n_cases * 3]Tensor) [n_cases]Tensor {
                var outs: [n_cases]Tensor = undefined;
                inline for (cases, 0..) |tc, i| {
                    outs[i] = callScaledDot(ins[i * 3 + 0], ins[i * 3 + 1], null, ins[i * 3 + 2], tc.out_dt);
                }
                return outs;
            }
        };
        const exe = try zml.module.compile(a, io, GroupAFn.forward, .{in_shapes}, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [n_cases]zml.Buffer = undefined;
        runner.run(io, .{in_bufs}, .{&out_b}, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        inline for (cases, 0..) |tc, i| {
            try expectW8A16Close(a, io, lhs_h[i], rhs_h[i], null, rs_h[i], .{ .block_n = tc.bn, .block_k = tc.bk, .out_dtype = tc.out_dt }, out_b[i]);
        }
    }

    // Group B1: Unscaled & per-block FP8 lhs, f8e5m2 RHS, 3D batched, and .bf16/.f32/.f8e8m0 scale dtypes
    {
        const PQCase = struct {
            b: i64 = 1,
            m: i64,
            n: i64 = 256,
            k: i64 = 256,
            bn: i64,
            bk: i64,
            l_dt: DataType,
            r_dt: DataType = .f8e4m3fn,
            ls_dt: DataType = .f32,
            ls_bk: ?i64 = null,
            rs_dt: DataType,
            out_dt: DataType,
            seed: u64,
        };
        const cases = [_]PQCase{
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3101 },
            .{ .m = 320, .bn = 32, .bk = 32, .l_dt = .f8e4m3fn, .rs_dt = .f8e8m0, .out_dt = .f32, .seed = 3111 },
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .bf16, .r_dt = .f8e5m2, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3161 },
            .{ .b = 2, .m = 17, .bn = 32, .bk = 32, .l_dt = .bf16, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3171 },
            .{ .b = 2, .m = 17, .bn = 1, .bk = 32, .l_dt = .f8e4m3fn, .ls_dt = .f8e8m0, .ls_bk = 32, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3181 },
            .{ .m = 17, .bn = 32, .bk = 32, .l_dt = .bf16, .rs_dt = .bf16, .out_dt = .bf16, .seed = 3191 },
            .{ .m = 320, .bn = 32, .bk = 32, .l_dt = .bf16, .rs_dt = .f32, .out_dt = .f32, .seed = 3201 },
            .{ .m = 17, .bn = 128, .bk = 128, .l_dt = .bf16, .rs_dt = .f8e8m0, .out_dt = .bf16, .seed = 3211 },
            .{ .m = 320, .bn = 128, .bk = 128, .l_dt = .bf16, .rs_dt = .bf16, .out_dt = .f32, .seed = 3221 },
        };
        const n_cases = cases.len;
        var lhs_h: [n_cases]zml.Slice = undefined;
        var rhs_h: [n_cases]zml.Slice = undefined;
        var ls_h: [n_cases]?zml.Slice = @splat(null);
        var rs_h: [n_cases]zml.Slice = undefined;
        var lhs_b: [n_cases]zml.Buffer = undefined;
        var rhs_b: [n_cases]zml.Buffer = undefined;
        var ls_b: [n_cases]?zml.Buffer = @splat(null);
        var rs_b: [n_cases]zml.Buffer = undefined;
        inline for (cases, 0..) |tc, i| {
            const l_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.m, tc.k }, tc.l_dt) else Shape.init(.{ tc.m, tc.k }, tc.l_dt);
            const r_shape = if (tc.b > 1) Shape.init(.{ tc.b, tc.n, tc.k }, tc.r_dt) else Shape.init(.{ tc.n, tc.k }, tc.r_dt);
            const ns = @divCeil(tc.n, tc.bn);
            const ks = @divCeil(tc.k, tc.bk);
            const rs_shape = if (tc.b > 1) Shape.init(.{ tc.b, ns, ks }, tc.rs_dt) else Shape.init(.{ ns, ks }, tc.rs_dt);
            lhs_h[i] = try makeQuantizedSlice(a, l_shape, tc.seed, 1.0);
            rhs_h[i] = try makeQuantizedSlice(a, r_shape, tc.seed + 1, 1.0);
            rs_h[i] = try makePositiveScaleSlice(a, rs_shape, tc.seed + 2, 0.25, 2.0);
            lhs_b[i] = try zml.Buffer.fromSlice(io, platform, lhs_h[i]);
            rhs_b[i] = try zml.Buffer.fromSlice(io, platform, rhs_h[i]);
            rs_b[i] = try zml.Buffer.fromSlice(io, platform, rs_h[i]);

            if (tc.ls_bk) |lbk| {
                const lk = @divCeil(tc.k, lbk);
                const lss = if (tc.b > 1) Shape.init(.{ tc.b, tc.m, lk }, tc.ls_dt) else Shape.init(.{ tc.m, lk }, tc.ls_dt);
                ls_h[i] = try makePositiveScaleSlice(a, lss, tc.seed + 3, 0.25, 1.5);
                ls_b[i] = try zml.Buffer.fromSlice(io, platform, ls_h[i].?);
            }
        }
        defer for (0..n_cases) |i| {
            lhs_b[i].deinit();
            rhs_b[i].deinit();
            rs_b[i].deinit();
            if (ls_b[i]) |*b| b.deinit();
            lhs_h[i].free(a);
            rhs_h[i].free(a);
            rs_h[i].free(a);
            if (ls_h[i]) |s| s.free(a);
        };

        const InSlot = struct { x: Tensor, w: Tensor, ls: ?Tensor, rs: Tensor };
        const BufSlot = struct { x: zml.Buffer, w: zml.Buffer, ls: ?zml.Buffer, rs: zml.Buffer };
        var in_slots: [n_cases]InSlot = undefined;
        var buf_slots: [n_cases]BufSlot = undefined;
        for (0..n_cases) |i| {
            in_slots[i] = .{
                .x = Tensor.fromShape(lhs_h[i].shape),
                .w = Tensor.fromShape(rhs_h[i].shape),
                .ls = if (ls_h[i]) |s| Tensor.fromShape(s.shape) else null,
                .rs = Tensor.fromShape(rs_h[i].shape),
            };
            buf_slots[i] = .{ .x = lhs_b[i], .w = rhs_b[i], .ls = ls_b[i], .rs = rs_b[i] };
        }

        const GroupB1Fn = struct {
            fn forward(ins: [n_cases]InSlot) [n_cases]Tensor {
                var outs: [n_cases]Tensor = undefined;
                inline for (cases, 0..) |tc, i| {
                    outs[i] = callScaledDot(ins[i].x, ins[i].w, ins[i].ls, ins[i].rs, tc.out_dt);
                }
                return outs;
            }
        };
        const exe = try zml.module.compile(a, io, GroupB1Fn.forward, .{in_slots}, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [n_cases]zml.Buffer = undefined;
        runner.run(io, .{buf_slots}, .{&out_b}, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        inline for (cases, 0..) |tc, i| {
            try expectW8A16Close(a, io, lhs_h[i], rhs_h[i], ls_h[i], rs_h[i], .{
                .block_n = tc.bn,
                .block_k = tc.bk,
                .out_dtype = tc.out_dt,
                .lhs_block_k = tc.ls_bk,
            }, out_b[i]);
        }
    }

    // Group B2: Pre-quantized lhs_block_k = {32, 128} at K=640 across M=17 (.f8e8m0) and M=320 (.bf16)
    {
        const lbks = [_]i64{ 32, 128 };
        const m_vals = [_]i64{ 17, 320 };
        const n: i64 = 256;
        const k: i64 = 640;

        const rhs_h = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 3301, 1.0);
        defer rhs_h.free(a);
        const rs_h = try makePositiveScaleSlice(a, Shape.init(.{ @divCeil(n, 32), @divCeil(k, 32) }, .f8e8m0), 3302, 0.25, 2.0);
        defer rs_h.free(a);
        var rhs_b = try zml.Buffer.fromSlice(io, platform, rhs_h);
        defer rhs_b.deinit();
        var rs_b = try zml.Buffer.fromSlice(io, platform, rs_h);
        defer rs_b.deinit();

        inline for (m_vals, 0..) |m, mi| {
            const ls_dt: DataType = if (m == 17) .f8e8m0 else .bf16;
            const out_dt: DataType = if (m == 17) .bf16 else .f32;
            const lhs_h = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f8e4m3fn), 3310 + @as(u64, mi), 1.0);
            defer lhs_h.free(a);
            var lhs_b = try zml.Buffer.fromSlice(io, platform, lhs_h);
            defer lhs_b.deinit();

            var ls_h: [lbks.len]zml.Slice = undefined;
            var ls_b: [lbks.len]zml.Buffer = undefined;
            var ls_shapes: [lbks.len]Tensor = undefined;
            inline for (lbks, 0..) |lbk, li| {
                const lss = Shape.init(.{ m, @divCeil(k, lbk) }, ls_dt);
                ls_h[li] = try makePositiveScaleSlice(a, lss, 3320 + @as(u64, mi * 10 + li), 0.25, 1.5);
                ls_b[li] = try zml.Buffer.fromSlice(io, platform, ls_h[li]);
                ls_shapes[li] = Tensor.fromShape(lss);
            }
            defer for (0..lbks.len) |li| {
                ls_b[li].deinit();
                ls_h[li].free(a);
            };

            const LbkFn = struct {
                fn forward(x: Tensor, w: Tensor, rs: Tensor, ls: [lbks.len]Tensor) [lbks.len]Tensor {
                    var outs: [lbks.len]Tensor = undefined;
                    inline for (0..lbks.len) |li| {
                        outs[li] = callScaledDot(x, w, ls[li], rs, out_dt);
                    }
                    return outs;
                }
            };
            const exe = try zml.module.compile(a, io, LbkFn.forward, .{
                Tensor.fromShape(lhs_h.shape),
                Tensor.fromShape(rhs_h.shape),
                Tensor.fromShape(rs_h.shape),
                ls_shapes,
            }, platform, .{});
            defer exe.deinit();
            var runner = try exe.runner(a);
            defer runner.deinit(a);
            var out_b: [lbks.len]zml.Buffer = undefined;
            runner.run(io, .{ lhs_b, rhs_b, rs_b, ls_b }, .{&out_b}, .{ .wait = true });
            defer for (&out_b) |*ob| ob.deinit();

            inline for (lbks, 0..) |lbk, li| {
                try expectW8A16Close(a, io, lhs_h, rhs_h, ls_h[li], rs_h, .{
                    .block_n = 32,
                    .block_k = 32,
                    .out_dtype = out_dt,
                    .lhs_block_k = lbk,
                }, out_b[li]);
            }
        }
    }

    // Group C: K = 12288 (`n_in > 1`, `N = 256`) for both `M = 512` (online, pq32, mxfp8, block128) and unpadded `M = 6`
    {
        const m: i64 = 512;
        const n: i64 = 256;
        const k: i64 = 12288;
        const sample_rows = [_]usize{ 0, 1, 15, 16, 63, 64, 127, 128, 255, 256, 288, 320, 383, 384, 510, 511 };
        const dec_rows = [_]usize{ 0, 1, 2, 3, 4, 5 };

        const lhs_bf16 = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .bf16), 3401, 0.5);
        defer lhs_bf16.free(a);
        const lhs_dec = try makeQuantizedSlice(a, Shape.init(.{ 6, k }, .bf16), 3408, 0.5);
        defer lhs_dec.free(a);
        const lhs_fp8 = try makeQuantizedSlice(a, Shape.init(.{ m, k }, .f8e4m3fn), 3402, 1.0);
        defer lhs_fp8.free(a);
        const ls_pq32 = try makePositiveScaleSlice(a, Shape.init(.{ m, @divCeil(k, 32) }, .f8e8m0), 3403, 0.25, 1.5);
        defer ls_pq32.free(a);
        const rhs_h = try makeQuantizedSlice(a, Shape.init(.{ n, k }, .f8e4m3fn), 3404, 1.0);
        defer rhs_h.free(a);

        const rs_b32 = try makePositiveScaleSlice(a, Shape.init(.{ @divCeil(n, 32), @divCeil(k, 32) }, .u8), 3405, 0.25, 2.0);
        defer rs_b32.free(a);
        const rs_mx = try makePositiveScaleSlice(a, Shape.init(.{ n, @divCeil(k, 32) }, .f8e8m0), 3406, 0.25, 2.0);
        defer rs_mx.free(a);
        const rs_b128 = try makePositiveScaleSlice(a, Shape.init(.{ @divCeil(n, 128), @divCeil(k, 128) }, .f32), 3407, 0.25, 1.5);
        defer rs_b128.free(a);

        var lb_bf16 = try zml.Buffer.fromSlice(io, platform, lhs_bf16);
        defer lb_bf16.deinit();
        var lb_dec = try zml.Buffer.fromSlice(io, platform, lhs_dec);
        defer lb_dec.deinit();
        var lb_fp8 = try zml.Buffer.fromSlice(io, platform, lhs_fp8);
        defer lb_fp8.deinit();
        var lsb_pq32 = try zml.Buffer.fromSlice(io, platform, ls_pq32);
        defer lsb_pq32.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs_h);
        defer rb.deinit();
        var rsb_b32 = try zml.Buffer.fromSlice(io, platform, rs_b32);
        defer rsb_b32.deinit();
        var rsb_mx = try zml.Buffer.fromSlice(io, platform, rs_mx);
        defer rsb_mx.deinit();
        var rsb_b128 = try zml.Buffer.fromSlice(io, platform, rs_b128);
        defer rsb_b128.deinit();

        const opts_b32: RefOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16 };
        const opts_b32_pq: RefOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16, .lhs_block_k = 32 };
        const opts_mx: RefOpts = .{ .block_n = 1, .block_k = 32, .out_dtype = .bf16 };
        const opts_b128: RefOpts = .{ .block_n = 128, .block_k = 128, .out_dtype = .f32 };

        const K12kFn = struct {
            fn forward(xb: Tensor, xd: Tensor, xq: Tensor, ls: Tensor, w: Tensor, s32: Tensor, smx: Tensor, s128: Tensor) [5]Tensor {
                return .{
                    callScaledDot(xb, w, null, s32, opts_b32.out_dtype),
                    callScaledDot(xq, w, ls, s32, opts_b32_pq.out_dtype),
                    callScaledDot(xb, w, null, smx, opts_mx.out_dtype),
                    callScaledDot(xb, w, null, s128, opts_b128.out_dtype),
                    callScaledDot(xd, w, null, s32, opts_b32.out_dtype),
                };
            }
        };
        const exe = try zml.module.compile(a, io, K12kFn.forward, .{
            Tensor.fromShape(lhs_bf16.shape),
            Tensor.fromShape(lhs_dec.shape),
            Tensor.fromShape(lhs_fp8.shape),
            Tensor.fromShape(ls_pq32.shape),
            Tensor.fromShape(rhs_h.shape),
            Tensor.fromShape(rs_b32.shape),
            Tensor.fromShape(rs_mx.shape),
            Tensor.fromShape(rs_b128.shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [5]zml.Buffer = undefined;
        runner.run(io, .{ lb_bf16, lb_dec, lb_fp8, lsb_pq32, rb, rsb_b32, rsb_mx, rsb_b128 }, .{ &out_b[0], &out_b[1], &out_b[2], &out_b[3], &out_b[4] }, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        try expectW8A16RowsClose(a, io, lhs_bf16, rhs_h, null, rs_b32, opts_b32, out_b[0], &sample_rows);
        try expectW8A16RowsClose(a, io, lhs_fp8, rhs_h, ls_pq32, rs_b32, opts_b32_pq, out_b[1], &sample_rows);
        try expectW8A16RowsClose(a, io, lhs_bf16, rhs_h, null, rs_mx, opts_mx, out_b[2], &sample_rows);
        try expectW8A16RowsClose(a, io, lhs_bf16, rhs_h, null, rs_b128, opts_b128, out_b[3], &sample_rows);
        try expectW8A16RowsClose(a, io, lhs_dec, rhs_h, null, rs_b32, opts_b32, out_b[4], &dec_rows);
    }
}

fn expectW8A16SampledCellsClose(
    allocator: std.mem.Allocator,
    io: std.Io,
    lhs: zml.Slice,
    rhs: zml.Slice,
    rhs_scale: zml.Slice,
    opts: RefOpts,
    actual: zml.Buffer,
    row_indices: []const usize,
    col_indices: []const usize,
) !void {
    const k = lhs.shape.dim(1);
    const n = rhs.shape.dim(0);
    const k_s_rhs = @divCeil(k, opts.block_k);

    const actual_sl = try actual.toSliceAlloc(allocator, io);
    defer actual_sl.free(allocator);

    const lhs_rows_f64 = try allocator.alloc(f64, row_indices.len * @as(usize, @intCast(k)));
    defer allocator.free(lhs_rows_f64);
    for (row_indices, 0..) |mu, ri| {
        for (0..@intCast(k)) |ku| {
            const lv = readElemAsF64(lhs, mu * @as(usize, @intCast(k)) + ku);
            lhs_rows_f64[ri * @as(usize, @intCast(k)) + ku] = @floatCast(@as(f32, @floatCast(zml.floats.BFloat16.fromF32(@floatCast(lv)).toF32())));
        }
    }

    const exp_sl = try zml.Slice.alloc(allocator, Shape.init(.{ @as(i64, @intCast(row_indices.len)), @as(i64, @intCast(col_indices.len)) }, opts.out_dtype));
    defer exp_sl.free(allocator);
    const act_sl = try zml.Slice.alloc(allocator, exp_sl.shape);
    defer act_sl.free(allocator);

    for (col_indices, 0..) |nu, ci| {
        const ni: i64 = @intCast(nu);
        const ns_idx = @divFloor(ni, opts.block_n);
        const r_base = nu * @as(usize, @intCast(k));
        for (row_indices, 0..) |mu, ri| {
            const l_base = ri * @as(usize, @intCast(k));
            var acc: f64 = 0.0;
            for (0..@intCast(k)) |ku| {
                const ki: i64 = @intCast(ku);
                const ks_idx = @divFloor(ki, opts.block_k);
                const rs_val = readElemAsF64(rhs_scale, @intCast(ns_idx * k_s_rhs + ks_idx));
                const deq: f32 = @floatCast(readElemAsF64(rhs, r_base + ku) * rs_val);
                const rhs_bf16: f64 = @floatCast(zml.floats.BFloat16.fromF32(deq).toF32());
                acc += lhs_rows_f64[l_base + ku] * rhs_bf16;
            }
            const cell_idx = ri * col_indices.len + ci;
            writeF32ToSlice(&@constCast(&exp_sl).*, cell_idx, @floatCast(acc));
            const av = readElemAsF64(actual_sl, mu * @as(usize, @intCast(n)) + nu);
            writeF32ToSlice(&@constCast(&act_sl).*, cell_idx, @floatCast(av));
        }
    }

    var close_count: usize = 0;
    const total = row_indices.len * col_indices.len;
    for (0..total) |i| {
        const av = readElemAsF64(act_sl, i);
        const ev = readElemAsF64(exp_sl, i);
        try std.testing.expect(std.math.isFinite(av) and std.math.isFinite(ev));
        const scale = @max(@abs(av), @abs(ev));
        if (@abs(av - ev) <= 0.5 + 0.03 * scale) close_count += 1;
    }
    const frac = @as(f64, @floatFromInt(close_count)) / @as(f64, @floatFromInt(total));
    try std.testing.expect(frac >= 0.999);
}

test "TPU W8A16 scaled_dot rhs_s_f32 > 4 MiB fallback (N=132096, K=4352) and batched fp8_block32" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Batched 3D (B=2, M=320, N=512, K=512) fp8_block32 .f8e8m0 (covers canPredecodeRhsScale == true with batch > 1 & nBatch > 1)
    {
        const lhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 320, 512 }, .bf16), 3601, 1.0);
        defer lhs_3d.free(a);
        const rhs_3d = try makeQuantizedSlice(a, Shape.init(.{ 2, 512, 512 }, .f8e4m3fn), 3602, 1.0);
        defer rhs_3d.free(a);
        const rs_3d = try makePositiveScaleSlice(a, Shape.init(.{ 2, 16, 16 }, .f8e8m0), 3603, 0.25, 2.0);
        defer rs_3d.free(a);
        const opts_3d: RefOpts = .{
            .block_n = 32,
            .block_k = 32,
            .out_dtype = .bf16,
        };

        var lb = try zml.Buffer.fromSlice(io, platform, lhs_3d);
        defer lb.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs_3d);
        defer rb.deinit();
        var rsb = try zml.Buffer.fromSlice(io, platform, rs_3d);
        defer rsb.deinit();

        const Local = struct {
            fn forward(x: Tensor, w: Tensor, s: Tensor) Tensor {
                return callScaledDot(x, w, null, s, opts_3d.out_dtype);
            }
        };
        const exe = try zml.module.compile(a, io, Local.forward, .{ Tensor.fromShape(lhs_3d.shape), Tensor.fromShape(rhs_3d.shape), Tensor.fromShape(rs_3d.shape) }, platform, .{});
        defer exe.deinit();
        var out_b = try exe.eval(a, io, .{ lb, rb, rsb });
        defer out_b.deinit();
        try expectW8A16Close(a, io, lhs_3d, rhs_3d, null, rs_3d, opts_3d, out_b);
    }

    // 2. rhs_s_f32 > 4 MiB fallback (N=132096, K=4352, block_n=32, block_k=32):
    //    n_s_pad = 4128, k_s_pad = 256 -> 4,227,072 bytes > 4 MiB (`load_rows = 32` .f8e8m0 & `load_rows = 16` .bf16).
    {
        const n: i64 = 132096;
        const k: i64 = 4352;
        const n_s: i64 = @divCeil(n, 32); // 4128
        const k_s: i64 = @divCeil(k, 32); // 136

        const lhs_dec = try makeQuantizedSlice(a, Shape.init(.{ 6, k }, .bf16), 3701, 0.5);
        defer lhs_dec.free(a);
        const lhs_pre = try makeQuantizedSlice(a, Shape.init(.{ 320, k }, .bf16), 3702, 0.5);
        defer lhs_pre.free(a);

        // Tile a [256, 4352] non-uniform FP8 pattern across N=132096 (516 * 256 = 132096) for fast host setup.
        const rhs_pat = try makeQuantizedSlice(a, Shape.init(.{ 256, k }, .f8e4m3fn), 3703, 1.0);
        defer rhs_pat.free(a);
        const rhs_h = try zml.Slice.alloc(a, Shape.init(.{ n, k }, .f8e4m3fn));
        defer rhs_h.free(a);
        const pat_bytes = rhs_pat.constData();
        const dst_bytes = rhs_h.items(u8);
        const tile_count: usize = @intCast(@divExact(n, 256));
        for (0..tile_count) |t| {
            @memcpy(dst_bytes[t * pat_bytes.len .. (t + 1) * pat_bytes.len], pat_bytes);
        }

        const rs_e8m0 = try makePositiveScaleSlice(a, Shape.init(.{ n_s, k_s }, .f8e8m0), 3704, 0.25, 2.0);
        defer rs_e8m0.free(a);
        const rs_bf16 = try makePositiveScaleSlice(a, Shape.init(.{ n_s, k_s }, .bf16), 3705, 0.25, 2.0);
        defer rs_bf16.free(a);

        var lb_dec = try zml.Buffer.fromSlice(io, platform, lhs_dec);
        defer lb_dec.deinit();
        var lb_pre = try zml.Buffer.fromSlice(io, platform, lhs_pre);
        defer lb_pre.deinit();
        var rb = try zml.Buffer.fromSlice(io, platform, rhs_h);
        defer rb.deinit();
        var rsb_e8m0 = try zml.Buffer.fromSlice(io, platform, rs_e8m0);
        defer rsb_e8m0.deinit();
        var rsb_bf16 = try zml.Buffer.fromSlice(io, platform, rs_bf16);
        defer rsb_bf16.deinit();

        const opts_t2: RefOpts = .{ .block_n = 32, .block_k = 32, .out_dtype = .bf16 };
        const T2Fn = struct {
            fn forward(xd: Tensor, xp: Tensor, w: Tensor, se: Tensor, sb: Tensor) [3]Tensor {
                return .{
                    callScaledDot(xd, w, null, se, opts_t2.out_dtype),
                    callScaledDot(xp, w, null, se, opts_t2.out_dtype),
                    callScaledDot(xd, w, null, sb, opts_t2.out_dtype),
                };
            }
        };
        const exe = try zml.module.compile(a, io, T2Fn.forward, .{
            Tensor.fromShape(lhs_dec.shape),
            Tensor.fromShape(lhs_pre.shape),
            Tensor.fromShape(rhs_h.shape),
            Tensor.fromShape(rs_e8m0.shape),
            Tensor.fromShape(rs_bf16.shape),
        }, platform, .{});
        defer exe.deinit();
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        var out_b: [3]zml.Buffer = undefined;
        runner.run(io, .{ lb_dec, lb_pre, rb, rsb_e8m0, rsb_bf16 }, .{ &out_b[0], &out_b[1], &out_b[2] }, .{ .wait = true });
        defer for (&out_b) |*ob| ob.deinit();

        // Sample columns covering all chunk_idx in {0,1,2,3} (n_s % 32 in {0,8,16,24}), multiple n_tiles, and tail N-1.
        const sample_cols = [_]usize{
            0,      19,     256,    275,    512,    531,   768,   787,
            1024,   2048,   4096,   16384,  32768,  65536, 98304, 131072,
            131328, 131584, 131840, 132064, 132095,
        };
        const dec_rows = [_]usize{ 0, 1, 2, 3, 4, 5 };
        const pre_rows = [_]usize{ 0, 1, 15, 64, 128, 255, 256, 319 };
        try expectW8A16SampledCellsClose(a, io, lhs_dec, rhs_h, rs_e8m0, opts_t2, out_b[0], &dec_rows, &sample_cols);
        try expectW8A16SampledCellsClose(a, io, lhs_pre, rhs_h, rs_e8m0, opts_t2, out_b[1], &pre_rows, &sample_cols);
        try expectW8A16SampledCellsClose(a, io, lhs_dec, rhs_h, rs_bf16, opts_t2, out_b[2], &dec_rows, &sample_cols);
    }
}

test "TPU scaledDot and Linear.forward W8A16 (block128 partial, block32 E8M0, mxfp8)" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // 1. fp8_block128 partial [2, 2] on N=192, K=192 + fp8_block32 with E8M0 boundary exponents (0x00, 0xfe)
    {
        const x192_sl = try makeQuantizedSlice(allocator, .init(.{ .m = 8, .k = 192 }, .bf16), 1301, 0.5);
        defer x192_sl.free(allocator);
        const w192_sl = try makeQuantizedSlice(allocator, .init(.{ .n = 192, .k = 192 }, .f8e4m3fn), 1302, 2.0);
        defer w192_sl.free(allocator);
        const s192_sl = try makePositiveScaleSlice(allocator, .init(.{ .n = 2, .k = 2 }, .f32), 1303, 0.1, 0.5);
        defer s192_sl.free(allocator);

        const x32_sl = try makeQuantizedSlice(allocator, .init(.{ .m = 4, .k = 64 }, .bf16), 1304, 1.0);
        defer x32_sl.free(allocator);
        const w32_sl = try makeQuantizedSlice(allocator, .init(.{ .n = 64, .k = 64 }, .f8e4m3fn), 1305, 1.0);
        defer w32_sl.free(allocator);
        const s32_sl = try zml.Slice.alloc(allocator, .init(.{ .n = 2, .k = 2 }, .f8e8m0));
        defer s32_sl.free(allocator);
        // Include boundary exponents 0x00 (2^-127) and 0xfe (2^127) alongside 0x7e (0.5).
        s32_sl.items(zml.floats.Float8E8M0)[0] = .{ .exponent = 0x00 };
        s32_sl.items(zml.floats.Float8E8M0)[1] = .{ .exponent = 0x7e };
        s32_sl.items(zml.floats.Float8E8M0)[2] = .{ .exponent = 0xfe };
        s32_sl.items(zml.floats.Float8E8M0)[3] = .{ .exponent = 0x7f };
        // Scale down x32 row/cols in block where s=0xfe so product stays finite in f32/bf16.
        for (0..4) |mi| {
            for (0..32) |ki| {
                x32_sl.items(zml.floats.BFloat16)[mi * 64 + ki] = .fromF32(0x1p-120);
            }
        }

        var x192_b = try zml.Buffer.fromSlice(io, platform, x192_sl);
        defer x192_b.deinit();
        var w192_b = try zml.Buffer.fromSlice(io, platform, w192_sl);
        defer w192_b.deinit();
        var s192_b = try zml.Buffer.fromSlice(io, platform, s192_sl);
        defer s192_b.deinit();
        var x32_b = try zml.Buffer.fromSlice(io, platform, x32_sl);
        defer x32_b.deinit();
        var w32_b = try zml.Buffer.fromSlice(io, platform, w32_sl);
        defer w32_b.deinit();
        var s32_b = try zml.Buffer.fromSlice(io, platform, s32_sl);
        defer s32_b.deinit();

        const Local = struct {
            const Outputs = struct { out192: Tensor, out32: Tensor };
            fn forward(x192: Tensor, w192: Tensor, s192: Tensor, x32: Tensor, w32: Tensor, s32: Tensor) Outputs {
                return .{
                    .out192 = zml.nn.scaledDot(x192, w192, null, s192, .bf16, .k, .{}),
                    .out32 = zml.nn.scaledDot(x32, w32, null, s32, .f32, .k, .{}),
                };
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x192_sl.shape),
            Tensor.fromShape(w192_sl.shape),
            Tensor.fromShape(s192_sl.shape),
            Tensor.fromShape(x32_sl.shape),
            Tensor.fromShape(w32_sl.shape),
            Tensor.fromShape(s32_sl.shape),
        }, .{});
        defer exe.deinit();

        var out: zml.Bufferized(Local.Outputs) = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x192_b, w192_b, s192_b, x32_b, w32_b, s32_b }, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Local.Outputs, &out);

        try expectW8A16Close(allocator, io, x192_sl, w192_sl, null, s192_sl, .{ .block_n = 128, .block_k = 128, .out_dtype = .bf16 }, out.out192);
        try expectW8A16Close(allocator, io, x32_sl, w32_sl, null, s32_sl, .{ .block_n = 32, .block_k = 32, .out_dtype = .f32 }, out.out32);
    }

    // 2. Linear.forward with mxfp8 (.u8 E8M0 scales)
    {
        const m: i64 = 4;
        const n: i64 = 32;
        const k: i64 = 64;
        const x_sl = try makeQuantizedSlice(allocator, .init(.{ .m = m, .k = k }, .bf16), 1310, 0.5);
        defer x_sl.free(allocator);
        const w_mx8_sl = try makeQuantizedSlice(allocator, .init(.{ .n = n, .k = k }, .f8e4m3fn), 1311, 1.5);
        defer w_mx8_sl.free(allocator);
        const s_mx_sl = try zml.Slice.alloc(allocator, .init(.{ .n = n, .k = k / 32 }, .u8));
        defer s_mx_sl.free(allocator);
        for (0..@intCast(s_mx_sl.shape.count())) |i| s_mx_sl.items(u8)[i] = @intCast(125 + (i % 4));

        var x_b = try zml.Buffer.fromSlice(io, platform, x_sl);
        defer x_b.deinit();
        var wm8_b = try zml.Buffer.fromSlice(io, platform, w_mx8_sl);
        defer wm8_b.deinit();
        var smx_b = try zml.Buffer.fromSlice(io, platform, s_mx_sl);
        defer smx_b.deinit();

        const Local = struct {
            fn forward(x: Tensor, wm8: Tensor, smx: Tensor) Tensor {
                const l_mx8: zml.nn.Linear = .{ .weight = wm8, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .mxfp8, .scales = smx } };
                return l_mx8.forward(x, .bf16);
            }
        };

        var exe = try platform.compileFn(allocator, io, Local.forward, .{
            Tensor.fromShape(x_sl.shape),
            Tensor.fromShape(w_mx8_sl.shape),
            Tensor.fromShape(s_mx_sl.shape),
        }, .{});
        defer exe.deinit();

        var out_b: zml.Buffer = undefined;
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        runner.run(io, .{ x_b, wm8_b, smx_b }, .{&out_b}, .{ .wait = true });
        defer out_b.deinit();

        try expectW8A16Close(allocator, io, x_sl, w_mx8_sl, null, s_mx_sl, .{ .block_n = 1, .block_k = 32, .out_dtype = .bf16 }, out_b);
    }
}

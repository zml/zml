const std = @import("std");

const zml = @import("zml/core");
const mosaic = @import("zml/kernels/scaled_dot/mosaic_tpu");

const nn = @import("nn.zig");

const Shape = zml.Shape;
const Tensor = zml.Tensor;

const Placement = enum { replicated, data, contraction, output };
const Activations = enum { bf16, prequantized_fp8, dynamic_fp8, wide_fp8 };

fn forward(x: Tensor, w: Tensor, xs: Tensor, ws: Tensor, prequantized: bool, use_linear: bool) Tensor {
    const lhs = x.convert(if (prequantized) .f8e4m3fn else .bf16);
    const rhs = w.convert(.f8e4m3fn);
    const lhs_scales = xs.convert(.f8e8m0);
    const rhs_scales = ws.convert(.f8e8m0);
    const y = if (use_linear) blk: {
        const layer: nn.Linear = .{ .weight = rhs, .tag = Shape.toTag(.k), .quantization = .{ .scheme = .fp8_block32, .scales = rhs_scales } };
        break :blk if (prequantized)
            layer.forwardQuantized(.{ .values = lhs, .scales = lhs_scales, .global_scale = null }, .bf16)
        else
            layer.forward(lhs, .bf16);
    } else nn.scaledDot(lhs, rhs, if (prequantized) lhs_scales else null, rhs_scales, .f32, .k, .{});
    return y.reshape(.{y.shape().count()});
}

fn activation(row: usize, k: usize, activations: Activations) f32 {
    const i = (row * 3 + k) % 4;
    // The extra BF16 mantissa bits must survive a weight-only contraction.
    return switch (activations) {
        .bf16 => ([_]f32{ 1.03125, -0.515625, 1.5625, -2.0625 })[i],
        .prequantized_fp8 => ([_]f32{ 1, -0.5, 1.5, -2 })[i],
        // A peak of 270 selects the given E8M0 scale and rounds to 256.
        // All values stay normal when the wide path shares a power-of-two scale.
        .dynamic_fp8, .wide_fp8 => ([_]f32{ 270, -113, 57, -7.125 })[i] * scale(row + 1, k / 32),
    };
}

fn weight(row: usize, k: usize) f32 {
    const value: f32 = if ((row + k) % 2 == 0) 0.5 else -1;
    return if ((k / 32 + row / 3) % 2 == 0) value else -value;
}

fn scale(row: usize, group: usize) f32 {
    return ([_]f32{ 0.25, 0.5, 1, 2, 4 })[(row * 3 + group) % 5];
}

test "TPU dense scaled dot preserves BF16 and MXFP8 group scales" {
    const platform = zml.testing.env();
    if (!mosaic.isAvailable(platform)) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const mesh = zml.testing.tpMesh();
    const partitions = platform.devices.len;
    const k = 64 * partitions;
    const groups = @divExact(k, 32);

    // The precision variants share the test PJRT client and meshes.
    var fp8_platform = platform.*;
    fp8_platform.state.tpu.dense_precision = .fp8;
    var wide_platform = fp8_platform;
    wide_platform.state.tpu.dense_precision = .fp8_wide;
    wide_platform.state.tpu.dense_n_tile = .n256;

    for ([_]Placement{ .replicated, .data, .contraction, .output }) |placement| {
        const n: usize = switch (placement) {
            .replicated => 37,
            .output => 64 * partitions,
            else => 96,
        };
        const per_channel = placement == .contraction;
        const weight_scale_rows = if (per_channel) n else @divFloor(n + 31, 32);
        const m = if (placement == .replicated) 1 else 2 * partitions;
        var shapes = [_]Shape{
            .init(.{ .m = m, .k = k }, .f32),
            .init(.{ .n = n, .k = k }, .f32),
            .init(.{ .m = m, .k = groups }, .f32),
            .init(.{ .n = weight_scale_rows, .k = groups }, .f32),
        };
        for (&shapes, 0..) |*shape, i| {
            if (placement == .contraction) shape.* = shape.withPartitioning(mesh, .{ .k = .model });
            if (placement == .output and (i == 1 or i == 3)) shape.* = shape.withPartitioning(mesh, .{ .n = .model });
            if (placement == .data and (i == 0 or i == 2)) shape.* = shape.withPartitioning(mesh, .{ .m = .model });
        }
        for ([_]Activations{ .bf16, .prequantized_fp8, .dynamic_fp8, .wide_fp8 }) |activations| {
            const prequantized = activations == .prequantized_fp8;
            const dynamic = activations == .dynamic_fp8 or activations == .wide_fp8;
            const use_linear = placement == .data or dynamic;
            const compile_platform = switch (activations) {
                .dynamic_fp8 => &fp8_platform,
                .wide_fp8 => &wide_platform,
                else => platform,
            };
            var exe = try compile_platform.compileFn(allocator, io, forward, .{
                Tensor.fromShape(shapes[0]), Tensor.fromShape(shapes[1]), Tensor.fromShape(shapes[2]), Tensor.fromShape(shapes[3]), prequantized, use_linear,
            }, .{ .meshes = &.{ platform.replicated_mesh, mesh } });
            defer exe.deinit();

            var buffers: [4]zml.Buffer = undefined;
            var ready: usize = 0;
            defer for (buffers[0..ready]) |*b| b.deinit();
            for (shapes, 0..) |shape, operand| {
                const slice = try zml.Slice.alloc(allocator, shape);
                defer slice.free(allocator);
                const width: usize = @intCast(shape.dim(.k));
                for (slice.items(f32), 0..) |*val, i| {
                    const row = i / width;
                    const col = i % width;
                    val.* = switch (operand) {
                        0 => activation(row, col, activations),
                        1 => weight(row, col),
                        2 => scale(row + 1, col),
                        3 => scale(row, col),
                        else => unreachable,
                    };
                }
                buffers[operand] = try zml.Buffer.fromSlice(io, platform, slice);
                ready += 1;
            }

            var output = try exe.eval(allocator, io, .{ buffers[0], buffers[1], buffers[2], buffers[3] });
            defer output.deinit();
            const result = try output.toSliceAlloc(allocator, io);
            defer result.free(allocator);

            var squared_error: f64 = 0;
            var squared_reference: f64 = 0;
            for (0..m) |row| for (0..n) |col| {
                var expected: f32 = 0;
                var abs_partials: f32 = 0;
                for (0..groups) |group| {
                    var partial: f32 = 0;
                    const ls = scale(row + 1, group);
                    for (group * 32..(group + 1) * 32) |i| {
                        const scaled = switch (activations) {
                            .bf16 => activation(row, i, activations),
                            .prequantized_fp8 => activation(row, i, activations) * ls,
                            .dynamic_fp8, .wide_fp8 => ([_]f32{ 256, -112, 56, -7 })[(row * 3 + i) % 4] * ls,
                        };
                        partial += scaled * weight(col, i);
                    }
                    partial *= scale(if (per_channel) col else col / 32, group);
                    abs_partials += @abs(partial);
                    expected += partial;
                }
                const index = row * n + col;
                // Read the returned dtype directly; a device BF16-to-F32 round trip
                // may be removed when XLA enables excess precision.
                const actual = if (use_linear) result.items(zml.floats.BFloat16)[index].toF32() else result.items(f32)[index];
                errdefer std.debug.print("placement={t} activations={t} M={} N={} K={} row={} col={}\n", .{ placement, activations, m, n, k, row, col });
                if (dynamic) {
                    // The BF16 result can round by half a BF16 step. Bound
                    // errors in cancelling partials separately from overall RMS.
                    const partial_tolerance: f32 = if (activations == .wide_fp8) 0.01 else 0x1p-9;
                    const tolerance = 0x1p-8 * @abs(expected) + partial_tolerance * abs_partials;
                    try std.testing.expectApproxEqAbs(expected, actual, tolerance);
                    const delta: f64 = @as(f64, actual) - expected;
                    squared_error += delta * delta;
                    squared_reference += @as(f64, expected) * expected;
                } else {
                    if (use_linear) {
                        const bits: u32 = @bitCast(expected);
                        expected = @bitCast((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
                    }
                    try std.testing.expectEqual(expected, actual);
                }
            };
            if (dynamic) {
                const relative_rms = @sqrt(squared_error / squared_reference);
                errdefer std.debug.print("placement={t} activations={t} relative RMS={d}\n", .{ placement, activations, relative_rms });
                try std.testing.expect(relative_rms <= 0.012);
            }
        }
    }
}

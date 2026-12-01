const std = @import("std");

const zml = @import("zml/core");
const mosaic = @import("zml/kernels/scaled_dot/mosaic_tpu");

const nn = @import("nn.zig");

const Shape = zml.Shape;
const Tensor = zml.Tensor;

const Placement = enum { replicated, data, contraction, output };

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

fn activation(row: usize, k: usize, prequantized: bool) f32 {
    const i = (row * 3 + k) % 4;
    // The extra BF16 mantissa bits must survive a weight-only contraction.
    return if (prequantized)
        ([_]f32{ 1, -0.5, 1.5, -2 })[i]
    else
        ([_]f32{ 1.03125, -0.515625, 1.5625, -2.0625 })[i];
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
        for ([_]bool{ false, true }) |prequantized| {
            const use_linear = placement == .data;
            var exe = try platform.compileFn(allocator, io, forward, .{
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
                        0 => activation(row, col, prequantized),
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
            for (0..m) |row| for (0..n) |col| {
                var expected: f32 = 0;
                for (0..k) |i| {
                    const group = i / 32;
                    const lhs_scale = if (prequantized) scale(row + 1, group) else 1;
                    expected += activation(row, i, prequantized) * lhs_scale * weight(col, i) * scale(if (per_channel) col else col / 32, group);
                }
                const index = row * n + col;
                // Read the returned dtype directly; a device BF16-to-F32 round trip
                // may be removed when XLA enables excess precision.
                const actual = if (use_linear) blk: {
                    const bits: u32 = @bitCast(expected);
                    expected = @bitCast((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
                    break :blk result.items(zml.floats.BFloat16)[index].toF32();
                } else result.items(f32)[index];
                if (actual != expected) std.debug.print("placement={t} prequantized={} M={} N={} K={} row={} col={}\n", .{ placement, prequantized, m, n, k, row, col });
                try std.testing.expectEqual(expected, actual);
            };
        }
    }
}

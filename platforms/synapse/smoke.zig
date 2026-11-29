const std = @import("std");

const zml = @import("zml");

fn forward(a: zml.Tensor, b: zml.Tensor) zml.Tensor {
    return a.add(b).mul(b);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const platform: *zml.Platform = try .init(allocator, io, .synapse, .{});
    defer platform.deinit(allocator, io);
    std.log.info("\n{f}", .{platform.fmtVerbose()});

    const shape: zml.Shape = .init(.{ .d = 4 }, .f32);
    var executable = try platform.compileFn(allocator, io, forward, .{
        zml.Tensor.init(shape, .f32), zml.Tensor.init(shape, .f32),
    }, .{});
    defer executable.deinit();

    var a: [4]f32 = .{ 1, 2, 3, 4 };
    var b: [4]f32 = .{ 5, 6, 7, 8 };
    var a_buffer = try zml.Buffer.fromSlice(io, platform, .init(shape, std.mem.sliceAsBytes(&a)));
    defer a_buffer.deinit();
    var b_buffer = try zml.Buffer.fromSlice(io, platform, .init(shape, std.mem.sliceAsBytes(&b)));
    defer b_buffer.deinit();

    var runner = try executable.runner(allocator);
    defer runner.deinit(allocator);
    var result: zml.Buffer = undefined;
    runner.run(io, .{ a_buffer, b_buffer }, .{&result}, .{ .wait = true });
    defer result.deinit();
    const actual = try result.toSliceAlloc(allocator, io);
    defer actual.free(allocator);
    for (actual.items(f32), [_]f32{ 30, 48, 70, 96 }) |value, expected| {
        if (value != expected) return error.NumericalMismatch;
    }
    std.log.info("PASS native Synapse ZML arithmetic", .{});
}

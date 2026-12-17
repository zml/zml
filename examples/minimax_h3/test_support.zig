//! Synthetic checkpoint data for the Pi-H3 accelerator integration tests.
const std = @import("std");
const zml = @import("zml");

pub fn linear(outputs: i64, inputs: i64, dtype: zml.DataType, bias: bool, comptime placement: anytype) zml.nn.Linear {
    const shape = zml.Shape.init(.{ .dout = outputs, .d = inputs }, dtype).withPartitioning(zml.testing.tpMesh(), placement);
    return .init(.fromShape(shape), if (bias) .init(.{ .dout = outputs }, dtype) else null, .d);
}

const Fill = struct {
    seed: u64 = 0,

    fn buffer(self: *Fill, b: *zml.Buffer) !void {
        const shape = b.shape();
        const slice = try zml.Slice.alloc(std.testing.allocator, shape);
        defer slice.free(std.testing.allocator);
        var prng: std.Random.DefaultPrng = .init(self.seed);
        self.seed += 1;
        const modulation = shape.hasTags(.{ .t, .n, .mod, .k });
        const scale: f32 = if (shape.hasTag(.dout) != null) 0.02 else 1;
        switch (shape.dtype()) {
            inline .bf16, .f16, .f32 => |dtype| {
                for (slice.items(dtype.toZigType())) |*v| {
                    const value: f32 = if (modulation) 0.5 else if (shape.rank() == 1) 1 else (prng.random().float(f32) - 0.5) * scale;
                    v.* = switch (dtype) {
                        .bf16 => .fromF32(value),
                        .f16 => @floatCast(value),
                        .f32 => value,
                        else => unreachable,
                    };
                }
            },
            .i32 => for (slice.items(i32), 0..) |*v, i| {
                v.* = @intCast(i % 12);
            },
            else => unreachable,
        }
        b.* = try zml.Buffer.fromSlice(std.testing.io, zml.testing.env(), slice);
    }
};

pub fn fillBuffers(buffers: anytype) !void {
    var fill: Fill = .{};
    try zml.meta.visit(Fill.buffer, &fill, buffers);
}

/// Compare the actual model graph with native attention against the same graph
/// with test-only SDPA. Separate input buffers preserve donated hidden states.
pub fn compare(comptime forward: anytype, input: anytype, comptime backend_field: []const u8, name: [:0]const u8) !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const Input = @TypeOf(input);
    var outputs: [2]?zml.Slice = .{ null, null };
    defer for (outputs) |out| {
        if (out) |slice| slice.free(a);
    };
    for (&outputs, 0..) |*out, i| {
        var args = input;
        if (i == 1) @field(args, backend_field) = .stablehlo;
        const exe = try platform.compileFn(a, io, forward, .{args}, .{
            .program_name = name,
            .meshes = platform.meshes.values(),
        });
        defer exe.deinit();
        try std.testing.expectEqual(platform.devices.len, exe.num_partitions);
        var buffers = try zml.mem.bufferize(a, Input, &args);
        defer zml.Buffer.deinitAll(Input, &buffers);
        try fillBuffers(&buffers);
        var runner = try exe.runner(a);
        defer runner.deinit(a);
        // Replace the donated hidden handle so cleanup owns the output once.
        runner.run(io, .{buffers}, .{&buffers.hidden}, .{ .wait = true });
        out.* = try buffers.hidden.toSliceAlloc(a, io);
        try std.testing.expectEqual(.bf16, out.*.?.dtype());
    }
    try zml.testing.expectClose(io, outputs[0].?, outputs[1].?, .{
        .absolute_tolerance = 0.02,
        .relative_tolerance = 0.02,
        .minimum_close_fraction = 1,
    });
}

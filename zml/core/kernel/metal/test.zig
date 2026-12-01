const std = @import("std");

const mlir = @import("mlir");
const metal = @import("metal.zig");
const zml = @import("../../core.zig");

/// `out[i] = a[i] * scale + b[i]` over `n` floats.
const MetalAxpy = struct {
    const Cfg = struct {};
    const K = metal.Kernel(Cfg, .{
        .name = "axpy",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"out"},
        .constants = &.{ "scale", "n" },
        .run = run,
    });

    fn run(b: *metal.Builder, _: Cfg) metal.FinishError!void {
        const a = try b.declareArgs(.{
            .a = .{ .buffer = .{ .type = .float, .const_ = true } },
            .b = .{ .buffer = .{ .type = .float, .const_ = true } },
            .out = .{ .buffer = .{ .type = .float } },
            .scale = .{ .constant = .float },
            .n = .{ .constant = .uint },
            .tid = .{ .thread_position_in_grid = .uint },
        });
        b.returnIf(a.tid.ge(a.n));
        a.out.store(a.tid, b.fma(a.a.load(a.tid), a.scale, a.b.load(a.tid)));
    }
};

test "metal kernels run on metal" {
    const allocator = std.testing.allocator;

    const ir = try MetalAxpy.K.emit(allocator, .{});
    defer allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "air.fma") != null);

    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const n = 1000;
    const Mod = struct {
        pub fn forward(x: zml.Tensor, y: zml.Tensor) zml.Tensor {
            return MetalAxpy.K.call(.{ .a = x, .b = y }, .{ .out = x.shape() }, .{
                .cfg = .{},
                .grid = .{ (n + 255) / 256, 1, 1 },
                .threadgroup = .{ 256, 1, 1 },
                .constants = .{ .scale = .of(@as(f32, 0.5)), .n = .of(@as(u32, n)) },
            }).out;
        }
    };
    const x: zml.Tensor = .init(.{n}, .f32);
    var exe = try zml.module.compile(allocator, std.testing.io, Mod.forward, .{ x, zml.Tensor.init(.{n}, .f32) }, platform, .{});
    defer exe.deinit();

    var hx: [n]f32 = undefined;
    var hy: [n]f32 = undefined;
    for (&hx, &hy, 0..) |*a, *b, i| {
        a.* = @floatFromInt(i);
        b.* = 1;
    }
    var bx: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&hx));
    defer bx.deinit();
    var by: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&hy));
    defer by.deinit();
    var result = try exe.eval(allocator, std.testing.io, .{ bx, by });
    defer result.deinit();
    var host = try result.toSliceAlloc(allocator, std.testing.io);
    defer host.free(allocator);
    for (host.items(f32), hx, hy) |out, a, b| try std.testing.expectEqual(a * 0.5 + b, out);
}

const DualMatmulSteel = struct {
    const Cfg = struct {};
    const K = metal.Kernel(Cfg, .{
        .name = "matmul_steel",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"out"},
        .constants = &.{"k_dim"},
        .run = run,
    });

    fn run(b: *metal.Builder, _: Cfg) metal.FinishError!void {
        const a = try b.declareArgs(.{
            .a = .{ .buffer = .{ .type = .bfloat, .const_ = true } },
            .b = .{ .buffer = .{ .type = .bfloat, .const_ = true } },
            .out = .{ .buffer = .{ .type = .float } },
            .k_dim = .{ .constant = .int },
            .tid = .{ .thread_position_in_grid = .uint },
        });
        b.returnIf(a.tid.ge(a.k_dim));
        a.out.store(a.tid, a.a.load(a.tid).to(.float).add(a.b.load(a.tid).to(.float)));
    }
};

const DualMatmulNax = struct {
    const Cfg = struct {};
    const K = metal.Kernel(Cfg, .{
        .name = "matmul_nax",
        .inputs = &.{ "a", "b" },
        .outputs = &.{"out"},
        .constants = &.{ "k_dim", "n_dim" },
        .required_threads_per_threadgroup = true,
        .run = run,
    });

    fn run(b: *metal.Builder, _: Cfg) metal.FinishError!void {
        const a = try b.declareArgs(.{
            .a = .{ .buffer = .{ .type = .bfloat, .const_ = true } },
            .b = .{ .buffer = .{ .type = .bfloat, .const_ = true } },
            .out = .{ .buffer = .{ .type = .float } },
            .k_dim = .{ .constant = .int },
            .n_dim = .{ .constant = .int },
            .lane = .{ .thread_index_in_simdgroup = .ushort },
        });
        const coord = metal.nax.NaxCoord.compute(b, a.lane);
        const a_tile = metal.nax.NaxTile(.bfloat, 1, 1).initUndefined(b);
        const b_tile = metal.nax.NaxTile(.bfloat, 1, 2).initUndefined(b);
        const c_tile = metal.nax.NaxTile(.float, 1, 2).initZero(b);
        a_tile.load(b, a.a, a.k_dim, coord, .{ .vec4 = true });
        b_tile.load(b, a.b, a.n_dim, coord, .{ .vec4 = true });
        c_tile.matmulAccum(b, a_tile, b_tile, .{});
        c_tile.store(b, a.out, a.n_dim, coord, .{ .vec4 = true });
    }
};

test "metal.callDual emits dual-tier AIR custom call with pinned layouts" {
    const allocator = std.testing.allocator;
    const platform = zml.testing.env();

    var comp: zml.Compiler = .init(allocator, std.testing.io, platform, .{});
    defer comp.deinit();
    comp.activate();
    defer comp.deactivate();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = comp.pushBlock(block);
    defer scope.pop();

    const a = zml.Tensor.constant(zml.DataType.bf16.constant(0)).broad(zml.Shape.init(.{ 16, 16 }, .bf16));
    const b = zml.Tensor.constant(zml.DataType.bf16.constant(0)).broad(zml.Shape.init(.{ 16, 32 }, .bf16));
    const out_shape = zml.Shape.init(.{ 16, 32 }, .f32);

    const res = metal.callDual(
        DualMatmulSteel.K,
        DualMatmulNax.K,
        .{ .a = a, .b = b },
        .{ .out = out_shape },
        .{
            .cfg = .{},
            .grid = .{ 1, 1, 1 },
            .threadgroup = .{ 32, 1, 1 },
            .constants = .{ .k_dim = .of(@as(i32, 16)) },
        },
        .{
            .cfg = .{},
            .grid = .{ 1, 1, 1 },
            .threadgroup = .{ 32, 1, 1 },
            .threadgroup_memory = 1024,
            .constants = .{ .k_dim = .of(@as(i32, 16)), .n_dim = .of(@as(i32, 32)) },
        },
    ).out;

    try zml.testing.expectEqualShapes(out_shape, res.shape());

    var writer: std.Io.Writer.Allocating = .init(allocator);
    defer writer.deinit();
    try writer.writer.print("{f}", .{res.value().owner()});
    const text = writer.written();
    for ([_][]const u8{
        "__gpu$xla.gpu.air",
        "name = \"matmul_steel\"",
        "nax_name = \"matmul_nax\"",
        "nax_ir = ",
        "nax_matrix_16x32x16_multiply_accumulate",
        "nax_grid = [1 : i32, 1 : i32, 1 : i32]",
        "nax_threadgroup = [32 : i32, 1 : i32, 1 : i32]",
        "nax_threadgroup_memory = 1024 : i64",
        "nax_arguments = array<i32: 0, 1, 2, -1, -2>",
        "nax_constants = ",
        "nax_required_threads_per_threadgroup = true",
        "operand_layouts = [dense<[1, 0]> : tensor<2xindex>, dense<[1, 0]> : tensor<2xindex>]",
        "result_layouts = [dense<[1, 0]> : tensor<2xindex>]",
    }) |needle| {
        if (std.mem.indexOf(u8, text, needle) == null) {
            std.debug.print("missing `{s}` in:\n{s}\n", .{ needle, text });
            return error.TestExpectedEqual;
        }
    }
}

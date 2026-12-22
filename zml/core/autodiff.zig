//! Reverse-mode automatic differentiation, lowered by Enzyme (`enzyme.autodiff`).

const std = @import("std");

const enzyme = @import("mlir/dialects/enzyme");
const func = @import("mlir/dialects/func");
const meta = @import("zml/meta");
const mlir = @import("mlir");
const stdx = @import("stdx");

const Compiler = @import("Compiler.zig");
const mlirx = @import("mlirx.zig");
const Tensor = @import("tensor.zig").Tensor;

/// Returns the gradient of `func_(args...)` with respect to `args[0]`.
///
/// `func_` must return a scalar (rank-0) `Tensor`, typically a loss. The result
/// has the type of `args[0]`, with every `Tensor` replaced by its gradient. The
/// other arguments are constants: no gradient is computed for them.
///
/// `func_` is traced into its own MLIR function, so it may only use tensors
/// reachable from `args`.
pub fn grad(comptime func_: anytype, args: std.meta.ArgsTuple(@TypeOf(func_))) @TypeOf(args[0]) {
    const compiler = Compiler.current();
    const mlir_ctx = compiler.mlir_ctx;

    // Every tensor in `args`, in `meta.visit` order: those of `args[0]` come first.
    const inputs = compiler.alloc(Tensor, meta.count(Tensor, &args));
    meta.collectBuf(identity, {}, &args, inputs);
    const num_active = meta.count(Tensor, &args[0]);

    // Operands of `enzyme.autodiff`, resolved in the caller's scope.
    const operands = compiler.alloc(*const mlir.Value, inputs.len + 1);
    for (inputs, operands[0..inputs.len]) |t, *operand| operand.* = t.value();

    // Trace `func_` into a private function taking all the tensors as arguments.
    const fn_name = compiler.allocPrint("grad_fn_{d}", .{compiler.nextCompositeId()});
    const loss_dtype = blk: {
        const arg_types = compiler.alloc(*const mlir.Type, inputs.len);
        const arg_locs = compiler.alloc(*const mlir.Location, inputs.len);
        for (inputs, arg_types, arg_locs) |t, *ty, *loc| {
            ty.* = mlirx.Type.rankedTensor(mlir_ctx, t.shape());
            loc.* = compiler.unknown_location;
        }
        const block = mlir.Block.init(arg_types, arg_locs);

        const scope = compiler.pushBlock(block);
        defer scope.pop();

        var fn_args = args;
        const fn_tensors = meta.collectMutPtrs(Tensor, compiler.arena.allocator(), &fn_args) catch compiler.abortOOM();
        for (fn_tensors, 0..) |t, i| t.* = Tensor._result(t.shape(), block.argument(i));

        const loss = @call(.auto, func_, fn_args);
        if (@TypeOf(loss) != Tensor) {
            @compileError("zml.grad expects a function returning a Tensor, got " ++ @typeName(@TypeOf(loss)));
        }
        stdx.debug.assert(loss.rank() == 0, "zml.grad expects a function returning a scalar, got {f}", .{loss});

        _ = func.returns(mlir_ctx, &.{loss.value()}, compiler.location).appendTo(block);
        _ = func.func(mlir_ctx, .{
            .name = fn_name,
            .block = block,
            .location = compiler.location,
            .visibility = .private,
            .verify = false,
        }).appendTo(compiler.module.body());
        break :blk loss.dtype();
    };

    // Seed the reverse pass with d(loss)/d(loss) = 1.
    operands[inputs.len] = Tensor.scalar(1, loss_dtype).value();

    const activity = compiler.alloc(*const mlir.Attribute, inputs.len);
    for (activity, 0..) |*a, i| {
        a.* = enzyme.activityAttr(mlir_ctx, if (i < num_active) .enzyme_active else .enzyme_const);
    }
    const ret_activity = [_]*const mlir.Attribute{enzyme.activityAttr(mlir_ctx, .enzyme_activenoneed)};

    const result_types = compiler.alloc(*const mlir.Type, num_active);
    for (inputs[0..num_active], result_types) |t, *ty| ty.* = mlirx.Type.rankedTensor(mlir_ctx, t.shape());

    const op = enzyme.autodiff(mlir_ctx, operands, result_types, fn_name, activity, &ret_activity, .{}, compiler.location)
        .appendTo(compiler.currentScope().block);

    // Rebuild `args[0]` with the gradients in place of its tensors.
    var grads = args[0];
    const grad_tensors = meta.collectMutPtrs(Tensor, compiler.arena.allocator(), &grads) catch compiler.abortOOM();
    for (grad_tensors, 0..) |t, i| t.* = Tensor._result(t.shape(), op.result(i));
    return grads;
}

fn identity(t: Tensor) Tensor {
    return t;
}

test grad {
    const zml = @import("core.zig");
    const platform = zml.testing.env();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Linear = struct {
        weight: Tensor,
        bias: Tensor,

        /// sum((x @ weight + bias - y)^2)
        fn loss(self: @This(), x: Tensor, y: Tensor) Tensor {
            const pred = x.dot(self.weight, .k, .{}).add(self.bias.broad(y.shape()));
            const diff = pred.sub(y);
            return diff.mul(diff).sum(.b).sum(.n).squeeze(.b).squeeze(.n);
        }

        fn forward(self: @This(), x: Tensor, y: Tensor) @This() {
            return grad(loss, .{ self, x, y });
        }
    };

    const model: Linear = .{
        .weight = .init(.{ .k = 3, .n = 2 }, .f32),
        .bias = .init(.{ .n = 2 }, .f32),
    };
    const x: Tensor = .init(.{ .b = 4, .k = 3 }, .f32);
    const y: Tensor = .init(.{ .b = 4, .n = 2 }, .f32);

    var exe = try zml.module.compile(allocator, io, Linear.forward, .{ model, x, y }, platform, .{});
    defer exe.deinit();

    const w_data = [_]f32{ 0.5, -1.0, 2.0, 0.25, -0.5, 1.5 };
    const b_data = [_]f32{ 0.1, -0.2 };
    const x_data = [_]f32{ 1, 2, 3, -1, 0, 1, 2, -2, 0.5, 0, 1, -1 };
    const y_data = [_]f32{ 1, 0, -1, 2, 0.5, 0.5, 3, -3 };

    var w_buf: zml.Buffer = try .fromBytes(io, platform, model.weight.shape(), std.mem.sliceAsBytes(&w_data));
    defer w_buf.deinit();
    var b_buf: zml.Buffer = try .fromBytes(io, platform, model.bias.shape(), std.mem.sliceAsBytes(&b_data));
    defer b_buf.deinit();
    var x_buf: zml.Buffer = try .fromBytes(io, platform, x.shape(), std.mem.sliceAsBytes(&x_data));
    defer x_buf.deinit();
    var y_buf: zml.Buffer = try .fromBytes(io, platform, y.shape(), std.mem.sliceAsBytes(&y_data));
    defer y_buf.deinit();

    var result: zml.Bufferized(Linear) = undefined;
    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    runner.run(io, .{ zml.Bufferized(Linear){ .weight = w_buf, .bias = b_buf }, x_buf, y_buf }, .{&result}, .{ .wait = true });
    defer result.weight.deinit();
    defer result.bias.deinit();

    // Expected gradients: with r = x @ w + b - y,
    // dL/dw = 2 * x^T @ r and dL/db = 2 * sum_b(r).
    var r: [4][2]f32 = undefined;
    for (0..4) |b| for (0..2) |n| {
        var acc: f32 = b_data[n] - y_data[b * 2 + n];
        for (0..3) |k| acc += x_data[b * 3 + k] * w_data[k * 2 + n];
        r[b][n] = acc;
    };
    var dw: [3 * 2]f32 = @splat(0);
    var db: [2]f32 = @splat(0);
    for (0..4) |b| for (0..2) |n| {
        for (0..3) |k| dw[k * 2 + n] += 2 * x_data[b * 3 + k] * r[b][n];
        db[n] += 2 * r[b][n];
    };

    var got_dw = try result.weight.toSliceAlloc(allocator, io);
    defer got_dw.free(allocator);
    var got_db = try result.bias.toSliceAlloc(allocator, io);
    defer got_db.free(allocator);
    for (dw, got_dw.items(f32)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-4);
    for (db, got_db.items(f32)) |want, got| try std.testing.expectApproxEqAbs(want, got, 1e-4);
}

const std = @import("std");

const meta = @import("zml/meta");
const pjrt = @import("pjrt");
const stdx = @import("stdx");

const Buffer = @import("../buffer.zig").Buffer;
const Compiler = @import("../Compiler.zig");
const ops = @import("../ops.zig");
const Platform = @import("../platform.zig").Platform;
const Shape = @import("../shape.zig").Shape;
const Sharding = @import("../Sharding.zig");
const Tensor = @import("../tensor.zig").Tensor;

pub const Shard = struct {
    index: u32,
    count: u32,
};

const ctx_attr_name: [:0]const u8 = "zml_ctx";
const shard_count_attr_name: [:0]const u8 = "zml_shard_count";
const reserved_attr_names = [_][]const u8{ ctx_attr_name, shard_count_attr_name, "pjrt_api", "pjrt_client" };

/// Host-offloaded XLA FFI calls get no execution context and report device ordinal 0, so context is
/// passed as a `u64` attribute and shard identity as a pinned operand; `ctx` must outlive every
/// executable compiled with this call, and such executables are process-local. When reachable from a
/// model struct or compile arguments, context types holding handles like `std.Io` or self-referential
/// pointers should declare `pub const zml_no_meta_visit: void = {};`.
///
/// `func`: `fn (ctx: *Ctx, shard: Shard, inputs: TensorToCustomCallBuffer(I), outputs: ShapeToCustomCallBuffer(O), attrs: A) anyerror!void`
pub fn HostCall(
    Ctx: type,
    I: type,
    O: type,
    A: type,
    comptime func: anytype,
    comptime params: struct {
        name: [:0]const u8,
        has_side_effect: bool,
    },
) type {
    if (@typeInfo(A) == .@"struct") {
        inline for (reserved_attr_names) |reserved| {
            stdx.debug.assertComptime(
                !@hasField(A, reserved),
                "HostCall attribute '{s}' in {s} collides with reserved FFI attribute",
                .{ reserved, @typeName(A) },
            );
        }
    }

    const input_fields = @typeInfo(I).@"struct".field_names;

    const BodyInput = struct {
        inputs: I,
        index: ?Tensor,
        attrs: A,
        // Stored as an integer so zml.meta traversal skips host context pointers.
        ctx_addr: u64,
        shard_count: u32,

        fn body(self: @This(), local_output_shapes: O) ops.ShapeToTensor(O) {
            const mlir_ctx = Compiler.current().mlir_ctx;
            var operands: stdx.BoundedArray(Tensor, input_fields.len + 1) = .empty;
            inline for (input_fields) |field_name| {
                operands.appendAssumeCapacity(@field(self.inputs, field_name));
            }
            if (self.index) |idx| operands.appendAssumeCapacity(idx);

            return ops.typedCustomCall(
                params.name,
                .{
                    .has_side_effect = params.has_side_effect,
                    .compute_on_host = true,
                    .extra_attributes = &.{
                        .named(mlir_ctx, ctx_attr_name, .int(mlir_ctx, .u64, self.ctx_addr)),
                        .named(mlir_ctx, shard_count_attr_name, .int(mlir_ctx, .u32, self.shard_count)),
                    },
                },
                operands.constSlice(),
                local_output_shapes,
                self.attrs,
            );
        }
    };

    return struct {
        pub const ShardOptions = struct {
            /// Canonical axis tag obtained via `Shape.toTag(...)` (`Mesh.resolveLogicalAxis` compares pointer identity).
            axis: Shape.Tag,
            /// Tensor bound to a `shardIndexBuffer`.
            index: Tensor,
        };

        pub const CallOptions = struct {
            mesh: *const Sharding.Mesh,
            in_specs: ops.PartitionSpecs(I),
            out_specs: meta.MapRestrict(Shape, Sharding.Partitioning.Logical).map(O),
            /// Null: the handler sees shard 0 of 1.
            shard: ?ShardOptions = null,
        };

        /// Returns `error.Unsupported` when the plugin has no FFI extension. Safe to call more than once.
        pub fn register(platform: *const Platform) !void {
            if (platform.pjrt_api.ffi() == null) return error.Unsupported;
            try platform.registerFfi(.{
                .name = params.name,
                .platform_name = "Host",
                .handler = trampoline,
                .traits = .{
                    .command_buffer_compatible = true,
                },
            });
        }

        /// Emits the host-offloaded call wrapped in `manualComputation`.
        pub fn call(ctx: *Ctx, inputs: I, output_shapes: O, attrs: A, opts: CallOptions) ops.ShapeToTensor(O) {
            var count: u32 = 1;
            var pinned_index: ?Tensor = null;
            var index_spec: ?Sharding.Partitioning.Logical = null;
            if (opts.shard) |shard| {
                count = shardCount(opts.mesh, shard.axis);
                const expected: Shape = .init(.{ .shard = count }, .u32);
                stdx.debug.assert(shard.index.shape().eqlWithTags(expected), "HostCall shard index shape {f} does not match {f}", .{ shard.index.shape(), expected });
                // Pin before entering manualComputation so executable input bindings are still in scope.
                pinned_index = shard.index.onMemory(.host_pinned);
                index_spec = if (count > 1) shardAxisSpec(shard.axis) else .replicated;
            }

            return ops.manualComputation(
                BodyInput.body,
                .{
                    .inputs = inputs,
                    .index = pinned_index,
                    .attrs = attrs,
                    .ctx_addr = @intFromPtr(ctx),
                    .shard_count = count,
                },
                output_shapes,
                opts.mesh,
                .{
                    .in_specs = .{
                        .inputs = opts.in_specs,
                        .index = index_spec,
                    },
                    .out_specs = opts.out_specs,
                },
            );
        }

        fn trampoline(call_frame: *pjrt.ffi.CallFrame) callconv(.c) ?*pjrt.ffi.Error {
            if (call_frame.registeringHook()) return null;

            const raw_args = call_frame.args.buffers();
            const ctx: *Ctx = @ptrFromInt(@as(usize, @intCast(call_frame.attrs.getByName(.scalar, ctx_attr_name).?.get(u64))));
            const count = call_frame.attrs.getByName(.scalar, shard_count_attr_name).?.get(u32);
            const index: u32 = if (raw_args.len > input_fields.len) blk: {
                const value = std.mem.bytesToValue(u32, raw_args[input_fields.len].data[0..@sizeOf(u32)]);
                if (value >= count) {
                    return pjrt.ffi.Error.create(call_frame.api, .invalid_argument, "HostCall shard index out of range");
                }
                break :blk value;
            } else 0;

            const in_bufs, const out_bufs, const attrs = ops.customCallArgsFromPjrtCallFrame(I, O, A, call_frame);
            func(ctx, .{ .index = index, .count = count }, in_bufs, out_bufs, attrs) catch |err|
                return pjrt.ffi.Error.create(call_frame.api, .unknown, @errorName(err));
            return null;
        }
    };
}

/// Returns the partition count for `axis` on `mesh`, or 1 when `mesh` lacks `axis`.
pub fn shardCount(mesh: *const Sharding.Mesh, axis: anytype) u32 {
    const logical_axis = mesh.resolveLogicalAxis(Shape.toTag(axis)) orelse return 1;
    return mesh.grid.axis_sizes[logical_axis];
}

/// Returns `{ .shard = count }` of `.u32`, partitioned along `axis` when `count > 1`.
pub fn shardIndexShape(mesh: *const Sharding.Mesh, axis: anytype) Shape {
    const tag = Shape.toTag(axis);
    const count = shardCount(mesh, tag);
    const shape: Shape = .init(.{ .shard = count }, .u32);
    return if (count > 1) shape.withPartitioning(mesh, shardAxisSpec(tag)) else shape;
}

/// Allocates a `.host_pinned` buffer holding `0..count` matching `shardIndexShape`.
pub fn shardIndexBuffer(io: std.Io, platform: *const Platform, mesh: *const Sharding.Mesh, axis: anytype) !Buffer {
    const shape = shardIndexShape(mesh, axis);
    const count: usize = @intCast(shape.dim(0));
    var values: [Platform.MAX_NUM_DEVICES]u32 = undefined;
    for (values[0..count], 0..) |*value, i| value.* = @intCast(i);
    return .fromBytesOpts(io, platform, shape, std.mem.sliceAsBytes(values[0..count]), .{ .memory = .host_pinned });
}

fn shardAxisSpec(axis: Shape.Tag) Sharding.Partitioning.Logical {
    return .{ .mapping = .{
        .src = .init(&.{Shape.toTag(.shard)}),
        .tgt = .init(&.{axis}),
    } };
}

test HostCall {
    const zml = @import("../core.zig");
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (platform.pjrt_api.ffi() == null) return error.SkipZigTest;
    const mesh = zml.testing.tpMesh();

    const Ctx = struct {
        bias: i32,
        expected_shards: u32,
    };

    const AddBiasAndShard = HostCall(
        Ctx,
        struct { x: Tensor },
        struct { y: Shape },
        void,
        struct {
            fn handle(ctx: *Ctx, shard: Shard, inputs: anytype, outputs: anytype, _: void) !void {
                if (shard.count != ctx.expected_shards) return error.UnexpectedShardCount;
                const n = inputs.x.shape.count();
                const xs = @as([*]align(1) const i32, @ptrCast(inputs.x.ptr))[0..n];
                const ys = @as([*]align(1) i32, @ptrCast(outputs.y.ptr))[0..n];
                for (xs, ys) |x, *y| y.* = x + ctx.bias + @as(i32, @intCast(shard.index));
            }
        }.handle,
        .{ .name = "zml_test_host_call_add_bias_and_shard", .has_side_effect = false },
    );

    try AddBiasAndShard.register(platform);
    try AddBiasAndShard.register(platform);

    const num_shards = shardCount(mesh, .model);
    const per_shard: usize = 2;
    const shape: Shape = .init(.{ .x = @as(i64, num_shards) * per_shard }, .i32);
    const values = try allocator.alloc(i32, shape.count());
    defer allocator.free(values);
    for (values, 0..) |*value, i| value.* = @intCast(i * 10);

    var input = try Buffer.fromBytes(io, platform, shape, std.mem.sliceAsBytes(values));
    defer input.deinit();
    var shard_index = try shardIndexBuffer(io, platform, mesh, .model);
    defer shard_index.deinit();

    var ctx: Ctx = .{ .bias = 100, .expected_shards = num_shards };
    const forward = struct {
        fn run(x: Tensor, idx: Tensor, ctx_: *Ctx, mesh_: *const Sharding.Mesh) Tensor {
            return AddBiasAndShard.call(ctx_, .{ .x = x }, .{ .y = x.shape() }, {}, .{
                .mesh = mesh_,
                .in_specs = .{ .x = .parse(.{ .x = .model }) },
                .out_specs = .{ .y = .parse(.{ .x = .model }) },
                .shard = .{ .axis = Shape.toTag(.model), .index = idx },
            }).y;
        }
    }.run;

    const exe = try platform.compileFn(allocator, io, forward, .{
        .fromShape(shape),
        .fromShape(shard_index.shape()),
        &ctx,
        mesh,
    }, .{
        .meshes = &.{ platform.replicated_mesh, mesh },
    });
    defer exe.deinit();

    var output = try exe.eval(allocator, io, .{ input, shard_index });
    defer output.deinit();

    const actual = try output.toSliceAlloc(allocator, io);
    defer actual.free(allocator);

    for (actual.constItems(i32), 0..) |value, i| {
        const expected_shard: i32 = @intCast(i / per_shard);
        try std.testing.expectEqual(values[i] + ctx.bias + expected_shard, value);
    }
}

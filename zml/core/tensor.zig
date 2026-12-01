const std = @import("std");
const builtin = @import("builtin");

const constants = @import("zml/constants");
const meta = @import("zml/meta");
const mlir = @import("mlir");
const shardy = @import("mlir/dialects/shardy");
const stablehlo = @import("mlir/dialects/stablehlo");
const stdx = @import("stdx");

const Compiler = @import("Compiler.zig");
const DataType = @import("dtype.zig").DataType;
const mem = @import("mem.zig");
const Memory = @import("platform.zig").Memory;
const mlirx = @import("mlirx.zig");
const ops = @import("ops.zig");
const Platform = @import("platform.zig").Platform;
const Shape = @import("shape.zig").Shape;
const Sharding = @import("Sharding.zig");

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Tensor);
}

pub const Tensor = struct {
    pub const Id = enum(u64) { _ };
    var current_id: std.atomic.Value(u64) = .init(1);

    id: Tensor.Id,
    auto_broadcast: bool = false,
    _shape: Shape,
    _value: ?*const mlir.Value = null,

    const ResolvedAxis = u3;

    pub fn init(shape_like: anytype, dt: DataType) Tensor {
        return .fromShape(.init(shape_like, dt));
    }

    fn nextTensorId() Id {
        return @fromBackingInt(@intCast(Tensor.current_id.fetchAdd(1, .seq_cst)));
    }

    pub fn fromShape(shape_: Shape) Tensor {
        return .{ .id = nextTensorId(), ._shape = shape_ };
    }

    pub fn format(self: Tensor, writer: *std.Io.Writer) !void {
        try writer.print("Tensor({f})", .{self._shape});
    }

    /// Returns the shape of a Tensor.
    pub fn shape(self: Tensor) Shape {
        return self._shape;
    }

    /// Returns the datatype of a Tensor.
    pub fn dtype(self: Tensor) DataType {
        return self._shape.dtype();
    }

    /// Returns the rank of a Tensor.
    pub fn rank(self: Tensor) u4 {
        return self._shape.rank();
    }

    /// Returns the number of element of a Tensor.
    pub fn count(self: Tensor) usize {
        return self._shape.count();
    }

    /// Returns the size in bytes of a Tensor.
    pub fn byteSize(self: Tensor) usize {
        return self._shape.byteSize();
    }

    /// Internal: creates a graph tensor with dimensions, dtype and tags from `sh`,
    /// and open sharding for the partitioner to infer from graph constraints.
    pub fn _result(sh: Shape, val: *const mlir.Value) Tensor {
        var res: Tensor = .{ ._shape = sh, ._value = val, .id = nextTensorId() };
        res._shape._sharding = .open;

        if (builtin.mode == .debug) {
            // Check that the MLIR value actually have the same shape.
            const other = fromMlirValue(val);
            const eql_dtype = sh.dtype() == other.dtype();
            const eql_dims = std.mem.eql(i64, sh.dims(), other.dims());
            stdx.debug.internalAssert(eql_dims and eql_dtype, "Created a {f} from Mlir value but expected {f}", .{ other._shape, res._shape });
        }

        return res;
    }

    /// Internal: creates a constructor result and honors `sh`'s partitioning when
    /// it specifies a mesh.
    pub fn _resultPropagateSharding(sh: Shape, val: *const mlir.Value) Tensor {
        const result = _result(sh, val);
        const mesh = sh._sharding.mesh orelse return result;
        return result.withPartitioning(mesh, sh._sharding.partition);
    }

    /// Wraps an MLIR tensor value, deriving dimensions and dtype from its type.
    /// Dimension tags are unknown and sharding is open for partitioner inference.
    pub fn fromMlirValue(val: *const mlir.Value) Tensor {
        const ctx = Compiler.current();
        const ranked_tensor = val.type_().isA(mlir.RankedTensorType).?;
        const n = ranked_tensor.rank();

        stdx.debug.assert(n <= constants.MAX_RANK, "Can't represent MLIR tensor of rank {}, max supported rank is {}.", .{ n, constants.MAX_RANK });

        var sh: Shape = .{
            ._dtype = ctx.dtype(ranked_tensor.elementType()),
            ._dims = .empty,
            ._tags = .{ .buffer = @splat(Shape.TagUnknown), .len = n },
            ._sharding = .open,
        };
        for (0..n) |i| {
            sh._dims.appendAssumeCapacity(ranked_tensor.dimension(i));
        }
        return .{ ._shape = sh, ._value = val, .id = nextTensorId() };
    }

    /// Returns the dimension of axis 'axis_'.
    ///
    /// 'axis_' can be an integer or a tag.
    pub fn dim(self: Tensor, axis_: anytype) i64 {
        return self._shape.dim(axis_);
    }

    /// Returns the dimensions of a Tensor as a slice.
    pub fn dims(self: *const Tensor) []const i64 {
        return self._shape.dims();
    }

    /// Returns the index of axis 'axis_'.
    ///
    /// 'axis_' can be an integer or a tag.
    pub fn axis(self: Tensor, axis_: anytype) ResolvedAxis {
        return self._shape.axis(axis_);
    }

    /// Returns the indices of each of the given axes.
    ///
    /// 'axis_' can be an integer or a tag.
    pub fn axes(self: Tensor, axes_: anytype) stdx.BoundedArray(ResolvedAxis, constants.MAX_RANK) {
        return self._shape.axes(axes_);
    }

    /// Returns a Tensor tagged with the tags in 'tagz'.
    pub fn withTags(self: Tensor, tagz: anytype) Tensor {
        var res = self;
        res._shape = self._shape.withTags(tagz);
        return res;
    }

    /// Returns a Tensor tagged partially with the tags in 'tagz'.
    ///
    /// If 'tagz' is of length n, the n last dimensions of the Tensor will be tagged.
    pub fn withPartialTags(self: Tensor, tagz: anytype) Tensor {
        var res = self;
        res._shape = self._shape.withPartialTags(tagz);
        return res;
    }

    /// Declares this tensor's sharding on `mesh_`.
    /// Pass a `*const Mesh`, or a mesh name such as `.tp` during compilation.
    /// `partitioning` accepts a `Sharding.Partitioning` or a mapping from dimension
    /// tags to logical mesh axes, `.replicated`, or `.open`.
    ///
    /// During compilation, emits a graph constraint. For example,
    /// `x.withPartitioning(.tp, .{ .h = .model })` splits dimension `h` over `model`
    /// and leaves omitted dimensions open for inference. Use `.replicated` to
    /// keep a dimension whole on each shard.
    ///
    /// Outside compilation, updates the tensor's shape to describe an executable
    /// input's sharding. Omitted dimensions are replicated and no graph constraint is
    /// emitted. An explicit `Sharding.Partitioning` uses its supplied specs in both contexts.
    ///
    /// Executable inputs and explicitly annotated outputs must have no open
    /// dimensions. An output with no declared sharding defaults to replication.
    pub fn withPartitioning(self: Tensor, mesh_: anytype, partitioning: anytype) Tensor {
        if (@TypeOf(mesh_) == @EnumLiteral()) {
            const compiler = Compiler.currentOrNull() orelse @panic("Out side of compilation, withPartitioning expects an explicit *const zml.Mesh object as input");
            return self.withPartitioning(compiler.mesh(mesh_), partitioning);
        }

        if (@TypeOf(partitioning) != Sharding.Partitioning) {
            const default: Sharding.PartitionSpec = if (Compiler.currentOrNull() == null) .replicated else .open;
            const parsed = Sharding.Partitioning.parse(self._shape.tags(), mesh_, default, partitioning);
            return self.withPartitioning(mesh_, parsed);
        }

        const partitioned_shape = self._shape.withPartitioning(mesh_, partitioning);

        const ctx = Compiler.currentOrNull() orelse {
            var res = self;
            res._shape = partitioned_shape;
            return res;
        };

        const attr = ctx.tensorShardingAttr(ctx.allocator, partitioned_shape) catch @panic("OOM");

        const op_result = switch (ctx.partitioner) {
            .shardy => blk: {
                const op = shardy.sharding_constraint(
                    ctx.mlir_ctx,
                    self.value(),
                    attr.isA(shardy.TensorShardingAttr).?,
                    ctx.location,
                ).appendTo(currentBlock());
                break :blk op.result(0);
            },
            .gspmd => blk: {
                const op = stablehlo.custom_call(
                    ctx.mlir_ctx,
                    &.{self.value()},
                    &.{self.value().type_()},
                    .{
                        .call_target_name = "Sharding",
                        .has_side_effect = false,
                        .backend_config = .{ .original = "" },
                        .additional_attributes = &.{
                            .named(ctx.mlir_ctx, "mhlo.sharding", attr),
                        },
                    },
                    ctx.location,
                ).appendTo(currentBlock());
                break :blk op.result(0);
            },
        };

        var res = _result(partitioned_shape, op_result);
        res._shape = partitioned_shape;
        return res;
    }

    /// Emits a graph constraint requiring a complete copy on every device.
    /// Requires active compilation. For a replicated input or buffer description,
    /// use the default sharding from `Tensor.init` or `Shape.init`.
    pub fn replicate(self: Tensor) Tensor {
        const compiler = Compiler.current();
        const partitioning: Sharding.Partitioning = .repeat(.replicated, self.rank());
        return self.withPartitioning(compiler.platform.replicated_mesh, partitioning);
    }

    test withPartitioning {
        // Create two similar meshes,
        // Then check that tensor.withPartitioning don't confuse the meshes
        const dp_mp: Sharding.Mesh = .{
            .name = "dp_mp",
            .physical = undefined,
            .logical = .mesh(.{ .data = .low_bandwidth, .model = .high_bandwidth }),
            .bindings = .init(&.{.init(&.{.link_x})}),
            .grid = undefined,
        };

        const mp_dp: Sharding.Mesh = .{
            .name = "mp_dp",
            .physical = undefined,
            .logical = .mesh(.{ .model = .low_bandwidth, .data = .high_bandwidth }),
            .bindings = .init(&.{.init(&.{.link_x})}),
            .grid = undefined,
        };

        const x = Tensor.init(.{ .h = 8 }, .f32).withPartitioning(&dp_mp, .{ .h = .model });
        try std.testing.expectEqual(&dp_mp, x.shape()._sharding.mesh);
        try std.testing.expectEqual(Sharding.PartitionSpec.sharded(1), x.shape().partition(.h));
        try std.testing.expectEqual(&dp_mp, x.shape().reshape(.{ 2, 4 })._sharding.mesh);

        const x2 = x.withPartitioning(&mp_dp, .{ .h = .model });
        try std.testing.expectEqual(&mp_dp, x2.shape()._sharding.mesh);
        try std.testing.expectEqual(Sharding.PartitionSpec.sharded(0), x2.shape().partition(.h));
        try std.testing.expectEqual(&mp_dp, x2.shape().reshape(.{ 2, 4 })._sharding.mesh);

        const x2_replicated = x.withPartitioning(&mp_dp, .{ .h = .replicated });
        try std.testing.expectEqual(&mp_dp, x2_replicated.shape()._sharding.mesh);
        try std.testing.expectEqual(Sharding.PartitionSpec.replicated, x2_replicated.shape().partition(.h));
    }

    /// Copy the given tensor to the specified memory, preserving its sharding.
    pub fn toMemory(self: Tensor, kind: Memory.Kind) Tensor {
        const ctx = Compiler.current();
        switch (ctx.platform.target) {
            .cpu, .neuron, .metal => {
                // A single memory needs no copy, but the result must still be a distinct
                // tensor: `reuseBuffer` donations are keyed by tensor id.
                var res = _result(self._shape, self.value());
                res._shape._sharding = self._shape._sharding;
                return res;
            },
            .cuda, .rocm, .tpu, .oneapi, .furiosa => {},
        }

        const frontend_attributes: *const mlir.Attribute = .dict(ctx.mlir_ctx, &.{
            .named(
                ctx.mlir_ctx,
                "_xla_buffer_placement",
                .string(ctx.mlir_ctx, ctx.platform.memoryKind(kind)),
            ),
        });

        const op = stablehlo.custom_call(
            ctx.mlir_ctx,
            &.{self.value()},
            &.{self.value().type_()},
            .{
                .call_target_name = "annotate_device_placement",
                .has_side_effect = true,
                .backend_config = .{ .original = "" },
                .additional_attributes = &.{
                    .named(ctx.mlir_ctx, "mhlo.frontend_attributes", frontend_attributes),
                },
            },
            ctx.location,
        ).appendTo(currentBlock());

        var res = _result(self._shape, op.result(0));
        res._shape._sharding = self._shape._sharding;
        ctx.currentScope().id_to_memory.putNoClobber(ctx.currentScope().arena.allocator(), res.id, kind) catch @panic("OOM");
        return res;
    }

    test toMemory {
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const io = std.testing.io;

        const inputs: [8]f32 = .{ -3.0, -2, -1, 1, 2, 3, 5, -5 };
        const x_t = Tensor.init(.{8}, .f32);

        const Local = struct {
            fn memcpyH2D(x: Tensor) Tensor {
                return x.onMemory(.host_pinned).toMemory(.device);
            }
        };

        const exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local.memcpyH2D, .{x_t}, platform, .{});
        defer exe.deinit();

        var x_h = try zml.Buffer.fromBytesOpts(io, platform, x_t.shape(), @ptrCast(&inputs), .{ .memory = .host_pinned });
        defer x_h.deinit();

        const x_h_ptr: [*]f32 = @ptrCast(@alignCast(x_h.opaqueDevicePtr(0)));
        try std.testing.expectEqualSlices(f32, &inputs, x_h_ptr[0..8]);

        var x_d = try exe.eval(std.testing.allocator, io, .{x_h});
        defer x_d.deinit();

        try zml.testing.expectClose(std.testing.io, x_h, x_d, .exact_match);
    }

    /// Copy all the given tensor to the specified memory.
    /// The input struct is copied on the stack, so it must be a simple flat struct without pointers.
    pub fn toMemoryAll(flat_tensors: anytype, kind: Memory.Kind) @TypeOf(flat_tensors) {
        const ctx = Compiler.current();
        switch (ctx.platform.target) {
            .cpu, .neuron, .metal => return flat_tensors,
            .cuda, .rocm, .tpu, .oneapi, .furiosa => {},
        }

        var copy = flat_tensors;
        meta.visitFlatStruct(struct {
            fn toMemory(k: Memory.Kind, x: *Tensor) void {
                x.* = x.toMemory(k);
            }
        }.toMemory, kind, &copy);
        return copy;
    }

    /// Mark the given input tensor as being physically located on a specific memory.
    /// Has no effect if the input tensor is not an executable input.
    pub fn onMemory(self: Tensor, kind: Memory.Kind) Tensor {
        const ctx = Compiler.current();
        switch (ctx.platform.target) {
            .cpu, .neuron, .metal => return self,
            .cuda, .rocm, .tpu, .oneapi, .furiosa => {},
        }

        if (ctx.currentScope().id_to_argument.get(self.id) == null) {
            return self;
        }

        ctx.currentScope().id_to_memory.put(ctx.currentScope().arena.allocator(), self.id, kind) catch unreachable;

        return self;
    }

    /// Mark all the given input tensors as being physically located on a specific memory
    /// see `zml.Tensor.onMemory`
    pub fn onMemoryAll(tensors: anytype, kind: Memory.Kind) void {
        const ctx = Compiler.current();
        switch (ctx.platform.target) {
            // Only one memory kind on those platform
            .cpu, .neuron, .metal => return,
            .cuda, .rocm, .tpu, .oneapi, .furiosa => {},
        }

        meta.visit(struct {
            fn onMemory(k: Memory.Kind, x: *const Tensor) void {
                _ = x.onMemory(k);
            }
        }.onMemory, kind, &tensors);
    }

    /// Returns a Tensor with new tag names.
    pub fn rename(self: Tensor, renames: anytype) Tensor {
        var res = self;
        res._shape = self._shape.rename(renames);
        return res;
    }

    pub fn renameTag(self: Tensor, old: anytype, new: anytype) Tensor {
        var res = self;
        res._shape = self._shape.setTag(old, new);
        return res;
    }

    pub fn renameAxis(self: Tensor, ax: i8, name: @EnumLiteral()) Tensor {
        var res = self;
        res._shape._tags.set(self.axis(ax), @tagName(name).ptr);
        return res;
    }

    /// Returns the mlir.Value associated with the Tensor.
    ///
    /// This will fail if used outside of a Compiler context.
    pub fn value(self: Tensor) *const mlir.Value {
        const scope = Compiler.current().currentScope();
        return scope.id_to_argument.get(self.id) orelse
            self._value orelse
            @panic("Something went really wrong, tensor is not an argument nor has an mlir.Value");
    }

    /// Tell PJRT compiler that memory should be reuse between the two tensors.
    /// The compiler is already aggressively reusing tensors for intermediate results,
    /// but this API allows to reuse buffer between input and output arguments
    /// of a given function.
    /// Note this is visible from the outside. The caller of a function with donations
    /// cannot use the donated input's contents after execution. Runners destroy its
    /// handle automatically; raw `Exe.call` leaves it for the caller to deinit.
    /// For `reuseBuffer` to be effective, it needs to propagate all the way through the output.
    ///
    /// The sharding of the origin tensor is propagated to this one.
    pub fn reuseBuffer(self: Tensor, origin: Tensor) Tensor {
        const compilation_context = Compiler.current();
        const scope = compilation_context.currentScope();
        if (scope.id_to_donation.get(origin.id)) |og_donation| {
            // reuseBuffer is making the donation explicit
            const donation: Compiler.Donation = switch (og_donation) {
                .implicit => |input| .{ .explicit = input },
                .explicit => og_donation,
            };
            scope.id_to_donation.put(scope.arena.allocator(), self.id, donation) catch @panic("OOM");

            // The origin is mapped to a physical buffer either because it's an input or through `reuseBuffer`
            // We can now look at its sharding.
            if (origin._shape.isFullyReplicated()) {
                stdx.debug.assert(self.byteSize() == origin.byteSize(), ".reuseBuffer expects two tensors with same byteSize, got {f} ({B}) and {f} ({B})", .{ self, self.byteSize(), origin, origin.byteSize() });
            } else {
                // Origin is sharded, we can't just use the global byte size, we actually need the same byte size per shard.
                // We are stricter here and require the same shape.
                stdx.debug.assert(self._shape.eql(origin._shape), ".reuseBuffer expects two sharded tensors with same shape, got {f} and {f}", .{ self, origin });

                // Normally self sharding is unspecified and we can just propagate origin sharding,
                // but if the user called `.withPartitioning` explicitly it would be weird to override it silently, hence the check.
                stdx.debug.assert(self._shape._sharding.isCompatible(origin._shape._sharding), ".reuseBuffer expects compatible shardings, got {f} and {f}", .{ self, origin });
            }

            var res = self;
            res._shape._sharding = origin._shape._sharding;
            return res;
        } else {
            // Origin tensor doesn't has any physical buffer associated so we can move on.
            // This is allowed to allow a function like KVCache.update to call `reuseBuffer`,
            // even though the caller may have constructed the inputs internally.
            return self;
        }
    }

    test reuseBuffer {
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const io = std.testing.io;

        const inputs: [6]stdx.Packed(i4) = .{ .pack(-3.0, -2), .pack(-1, 1), .pack(2, 3), .pack(1, 2), .pack(3, 4), .pack(5, -5) };
        const x_t = Tensor.init(.{ 6, 2 }, .i4);
        const y_t = Tensor.init(.{ 6, 2 }, .i4);
        const z_t = Tensor.init(.{ 6, 2 }, .i4);

        const Local = struct {
            fn memcopy(x: Tensor, y: Tensor, z: Tensor) [2]Tensor {
                // the first output reuses the given y, but the second ouput does NOT reuse z.
                return .{ x.addConstant(1).reuseBuffer(y), z };
            }
        };

        const exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local.memcopy, .{ x_t, y_t, z_t }, platform, .{});
        defer exe.deinit();

        var x_d = try zml.Buffer.fromBytes(io, platform, x_t.shape(), @ptrCast(&inputs));
        defer x_d.deinit();

        var y_d = try zml.Buffer.uninitialized(io, platform, y_t.shape(), .{});
        defer y_d.deinit();

        var z_d = try zml.Buffer.uninitialized(io, platform, z_t.shape(), .{});
        defer z_d.deinit();

        var y_memory: [Platform.MAX_NUM_DEVICES]*anyopaque = undefined;
        for (0..y_d.numShards()) |dev| {
            y_memory[dev] = y_d.opaqueDevicePtr(dev);
        }

        var runner = try exe.runner(std.testing.allocator);
        defer runner.deinit(std.testing.allocator);

        for ([_]bool{ false, true }) |wait| {
            var z2_d: zml.Buffer = undefined;
            runner.run(io, .{ x_d, y_d, z_d }, .{ &y_d, &z2_d }, .{ .wait = wait });
            defer z2_d.deinit();
            try y_d.await(io);

            var output_memory: [Platform.MAX_NUM_DEVICES]*anyopaque = undefined;
            for (0..y_d.numShards()) |dev| {
                output_memory[dev] = y_d.opaqueDevicePtr(dev);
            }

            // Check that the replacement y_d reuses the donated device memory.
            try std.testing.expectEqualSlices(*anyopaque, y_memory[0..y_d.numShards()], output_memory[0..y_d.numShards()]);

            // Check that z_d and z2_d DO NOT POINT to the same addresses
            for (0..z2_d.numShards()) |dev| {
                try std.testing.expect(z2_d.opaqueDevicePtr(dev) != z_d.opaqueDevicePtr(dev));
            }
        }
    }

    /// Returns a Tensor containing the absolute value of each element of the input Tensor.
    pub fn abs(self: Tensor) Tensor {
        const op = stablehlo.abs(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        const dt = switch (self.dtype()) {
            .c64 => .f32,
            .c128 => .f64,
            else => self.dtype(),
        };

        return _result(self._shape.withDtype(dt), op.result(0));
    }

    /// Returns a Tensor whose elements have been bitcast to a target datatype.
    ///
    /// The Tensor shape needs to be compatible with the target datatype.
    pub fn bitCast(self: Tensor, dt: DataType) Tensor {
        const src_bit_size = self.dtype().bitSizeOf();
        const tgt_bit_size = dt.bitSizeOf();
        var res_shape = if (src_bit_size == tgt_bit_size)
            self._shape
        else if (src_bit_size > tgt_bit_size) gt: {
            const new_dim = std.math.divExact(u16, src_bit_size, tgt_bit_size) catch std.debug.panic("bitcast expects target datatype to be a multiple of source datatype when upcasting, got {} (bitsize of {}) and {} (bitsize of {})", .{ self.dtype(), src_bit_size, dt, tgt_bit_size });
            var res = self._shape;
            res = res.append(.{ .bitcast = new_dim });
            break :gt res;
        } else lt: {
            // several contiguous elements of self maps to one element of the result
            stdx.debug.assert(self.dim(-1) * src_bit_size == tgt_bit_size, "bitcast expects elements of the input tensor last dimension to map to one element of the target datatype, got {0} elements (bitsize of {0}x{1}={2}) and {3} (bitsize of {4})", .{ self.dim(-1), src_bit_size, self.dim(-1) * src_bit_size, dt, tgt_bit_size });
            break :lt self._shape.remove(-1);
        };

        res_shape = res_shape.withDtype(dt);

        const op = stablehlo.bitcast_convert(
            mlirCtx(),
            self.value(),
            mlirx.Type.rankedTensor(mlirCtx(), res_shape),
            currentLoc(),
        ).appendTo(currentBlock());

        return _result(res_shape, op.result(0));
    }

    /// Returns the given tensor as one contiguous buffer of bytes.
    pub fn bytes(self: Tensor) Tensor {
        return self.bitCast(.u8).flatten().withTags(.{.bytes});
    }

    /// Returns a Tensor containing the element-wise number of leading 0 bits in the input Tensor.
    pub fn countLeadingZeros(self: Tensor) Tensor {
        const op = stablehlo.count_leading_zeros(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor containing booleans indicating if each element of the input Tensor is finite.
    pub fn isFinite(self: Tensor) Tensor {
        const op = stablehlo.is_finite(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape.withDtype(.bool), op.result(0));
    }

    /// Returns a Tensor containing the element-wise number of bits set in the input Tensor.
    pub fn popcnt(self: Tensor) Tensor {
        stdx.debug.assert(self.dtype().isInteger(), "popcnt expects tensor type to be an integer, got {}", .{self.dtype()});
        const op = stablehlo.popcnt(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor containing the sign of the input Tensor element-wise.
    pub fn sign(self: Tensor) Tensor {
        const op = stablehlo.sign(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor containing the element-wise remainder of dividend 'self' and divisor 'other'.
    ///
    /// See https://pytorch.org/docs/stable/generated/torch.fmod.html for more details.
    pub fn fmod(self: Tensor, divisor: f32) Tensor {
        return self.remainder(scalar(divisor, .f32).broadcast(self._shape, &.{}));
    }

    test fmod {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const inputs: [2][6]f32 = .{ .{ -3.0, -2, -1, 1, 2, 3 }, .{ 1, 2, 3, 4, 5, -5 } };
        const expectations: [2][6]f32 = .{ .{ -1.0, -0.0, -1.0, 1.0, 0.0, 1.0 }, .{ 1.0000, 0.5000, 0.0000, 1.0000, 0.5000, -0.5000 } };
        const divisors: [2]f32 = .{ 2, -1.5 };

        inline for (inputs, expectations, divisors) |i, e, d| {
            const input: zml.Tensor = .init(.{6}, .f32);

            const exe = try zml.module.compile(
                std.testing.allocator,
                std.testing.io,
                Tensor.fmod,
                .{ input, d },
                platform,
                .{},
            );
            defer exe.deinit();

            var input_buffer = try zml.Buffer.fromBytes(std.testing.io, platform, input.shape(), std.mem.sliceAsBytes(&i));
            defer input_buffer.deinit();

            var output = try exe.eval(std.testing.allocator, std.testing.io, .{input_buffer});
            defer output.deinit();

            try zml.testing.expectClose(std.testing.io, zml.Slice.init(zml.Shape.init(.{6}, .f32), std.mem.sliceAsBytes(&e)), output, .{});
        }
    }

    /// Returns a Tensor containing the element-wise left-shift operation of 'self' by 'other'.
    pub fn shiftLeft(self: Tensor, other: Tensor) Tensor {
        return binaryOp("shiftLeft", stablehlo.shift_left)(self, other);
    }

    /// Returns a Tensor containing the element-wise arithmetic right-shift operation of 'self' by 'other'.
    pub fn shiftRightArithmetic(self: Tensor, other: Tensor) Tensor {
        return binaryOp("shiftRightArithmetic", stablehlo.shift_right_arithmetic)(self, other);
    }

    /// Returns a Tensor containing the element-wise logical right-shift operation of 'self' by 'other'.
    pub fn shiftRightLogical(self: Tensor, other: Tensor) Tensor {
        return binaryOp("shiftRightLogical", stablehlo.shift_right_logical)(self, other);
    }

    /// Returns the Cholesky decomposition of the input Tensor.
    ///
    /// 'lower' controls the form of the output Tensor. The output will be lower-triangular if 'lower' is true
    /// and upper-triangular otherwise.
    pub fn cholesky(self: Tensor, lower: bool) Tensor {
        stdx.debug.assert(self.rank() <= 2, "cholesky expects tensor rank to be <= 2, got {}", .{self.rank()});

        const op = stablehlo.cholesky(mlirCtx(), self.value(), lower, currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Solves the system of linear equations formed by the input tensors.
    pub fn triangularSolve(self: Tensor, other: Tensor, opts: stablehlo.TriangularSolveOpts) Tensor {
        stdx.debug.assert(self.dtype() == other.dtype(), "triangularSolve expects tensors to be of the same type, got {} and {}", .{ self.dtype(), other.dtype() });
        stdx.debug.assert(self.rank() >= 2 and self.rank() == other.rank(), "triangularSolve expects tensors to have the same rank >= 2, got {} and {}", .{ self.rank(), other.rank() });

        const op = stablehlo.triangular_solve(mlirCtx(), self.value(), other.value(), opts, currentLoc()).appendTo(currentBlock());
        return _result(other._shape, op.result(0));
    }

    /// Returns a Tensor containing the element-wise rounding towards the nearest integer, breaking ties away from zero, of the input Tensor.
    pub fn roundNearestAfz(self: Tensor) Tensor {
        stdx.debug.assert(self.dtype().isFloat(), "roundNearestAfz expects tensor type to be a float, got {}", .{self.dtype()});

        const op = stablehlo.round_nearest_afz(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor containing the element-wise rounding towards the nearest integer, breaking ties towards the even integer, of the input Tensor.
    pub fn roundNearestEven(self: Tensor) Tensor {
        stdx.debug.assert(self.dtype().isFloat(), "roundNearestEven expects tensor type to be a float, got {}", .{self.dtype()});

        const op = stablehlo.round_nearest_even(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor of complex number converted from a pair of real and imaginary Tensors.
    pub fn complex(re: Tensor, im: Tensor) Tensor {
        stdx.debug.assert(re._shape.eql(im._shape), "complex expects tensor shapes to match, got {f} and {f}", .{ re._shape, im._shape });
        stdx.debug.assert(re.dtype() == .f32 or re.dtype() == .f64, "complex expects tensors type to be f32 or f64, got {}", .{re.dtype()});

        const op = stablehlo.complex(mlirCtx(), re.value(), im.value(), currentLoc()).appendTo(currentBlock());
        const dt: DataType = if (re.dtype() == .f32) .c64 else .c128;
        return _result(re._shape.withDtype(dt), op.result(0));
    }

    /// Returns a Tensor containing the element-wise real part of the input Tensor.
    ///
    /// Tensor type can float or complex.
    pub fn real(self: Tensor) Tensor {
        stdx.debug.assert(self.dtype().isComplex() or self.dtype().isFloat(), "real expects tensor type to be a float or a complex, got {}", .{self.dtype()});

        if (self.dtype().isFloat()) {
            return self;
        }

        const dt: DataType = switch (self.dtype()) {
            .c64 => .f32,
            .c128 => .f64,
            else => unreachable,
        };
        const op = stablehlo.real(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape.withDtype(dt), op.result(0));
    }

    /// Returns a Tensor containing the element-wise imaginary part of the input Tensor.
    ///
    /// Tensor type can float or complex.
    pub fn imag(self: Tensor) Tensor {
        stdx.debug.assert(self.dtype().isFloat() or self.dtype().isComplex(), "imag expects tensor type to be a float or a complex, got {}", .{self.dtype()});

        // Real tensors don't have imaginary part.
        if (self.dtype().isFloat()) {
            return Tensor.constant(self.dtype().zero()).broad(self._shape);
        }

        const dt: DataType = switch (self.dtype()) {
            .bf16, .f16, .f32, .f64 => self.dtype(),
            .c64 => .f32,
            .c128 => .f64,
            else => unreachable,
        };
        const op = stablehlo.imag(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape.withDtype(dt), op.result(0));
    }

    /// Returns the Fast Fourier Transform (FFT) of the input Tensor.
    pub fn fft(self: Tensor, opts: stablehlo.FftOpts) Tensor {
        // TODO: support tagged API.

        stdx.debug.assert(1 <= opts.length.len and opts.length.len <= 3, "fft expects 'opts.length' length to be between 1 and 3 (inclusive), got {}", .{opts.length.len});
        stdx.debug.assert(opts.length.len <= self.rank(), "fft expects 'opts.length' length to be less than tensor rank, got {} and {}", .{ opts.length.len, self.rank() });

        const sh = switch (opts.kind) {
            .FFT, .IFFT => blk: {
                stdx.debug.assert(self.dtype().isComplex(), "fft({any}) expects tensor type to be complex, got {}", .{ opts, self.dtype() });

                break :blk self._shape;
            },
            .RFFT => blk: {
                stdx.debug.assert(self.dtype() == .f32 or self.dtype() == .f64, "fft({}) expects tensor type to be f32 or f64, got {}", .{ opts, self.dtype() });
                stdx.debug.assert(std.mem.eql(i64, self.dims()[self.rank() - opts.length.len ..], opts.length), "fft({}) expects tensor last dimensions to match given lengths, got {} and {}", .{ opts, self.dims()[self.rank() - opts.length.len ..].len, opts.length.len });

                const dt: DataType = switch (self.dtype()) {
                    .f32 => .c64,
                    else => .c128,
                };
                const shape_ = self._shape.setDim(-1, rfftOutputLen(self.dim(-1)));
                break :blk shape_.withDtype(dt);
            },
            .IRFFT => blk: {
                stdx.debug.assert(self.dtype().isComplex(), "fft({any}) expects tensor type to be complex, got {}", .{ opts, self.dtype() });
                const fft_dims = self.dims()[self.rank() - opts.length.len ..];
                const fft_last_dim_index = opts.length.len - 1;
                stdx.debug.assert(std.mem.eql(i64, fft_dims[0..fft_last_dim_index], opts.length[0..fft_last_dim_index]), "fft({any}) expects non-innermost tensor FFT dimensions to match given lengths, got {any} and {any}", .{ opts, fft_dims[0..fft_last_dim_index], opts.length[0..fft_last_dim_index] });
                stdx.debug.assert(self.dim(-1) == rfftOutputLen(opts.length[fft_last_dim_index]), "fft({any}) expects IRFFT innermost dimension to match the RFFT output length, got {} for FFT length {}", .{ opts, self.dim(-1), opts.length[fft_last_dim_index] });

                const dt: DataType = switch (self.dtype()) {
                    .c64 => .f32,
                    else => .f64,
                };
                const shape_ = self._shape.setDim(-1, opts.length[fft_last_dim_index]);
                break :blk shape_.withDtype(dt);
            },
        };

        const op = stablehlo.fft(mlirCtx(), self.value(), opts, currentLoc()).appendTo(currentBlock());
        return _result(sh, op.result(0));
    }

    fn rfftOutputLen(input_len: i64) i64 {
        const rfft_len_divisor = 2;
        const rfft_edge_bin_count = 1;
        return @divTrunc(input_len, rfft_len_divisor) + rfft_edge_bin_count;
    }

    test "Tensor.fft IRFFT restores RFFT last dimension" {
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const rfft_input_len: i64 = 10;

        const Local = struct {
            pub fn _fwd(x: Tensor) Tensor {
                const freq = x.fft(.{ .kind = .RFFT, .length = &.{rfft_input_len} });
                std.debug.assert(freq.dim(-1) == rfftOutputLen(rfft_input_len));
                const time = freq.fft(.{ .kind = .IRFFT, .length = &.{rfft_input_len} });
                std.debug.assert(time.dim(-1) == x.dim(-1));
                return time;
            }
        };

        var exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Local._fwd,
            .{Tensor.init(.{rfft_input_len}, .f32)},
            platform,
            .{},
        );
        defer exe.deinit();
    }

    pub const Rng = struct {
        _state: Tensor,
        algorithm: stablehlo.RngAlgorithmAttr.Type = .DEFAULT,

        pub const Buffer = mem.Bufferized(Rng);

        pub fn init() Rng {
            return .{ ._state = .init(.{2}, .u64) };
        }

        pub fn initBuffer(rng: Rng, io: std.Io, platform: *const Platform, seed: u128) !Buffer {
            return .{
                ._state = try .fromBytes(io, platform, rng._state._shape, std.mem.asBytes(&seed)),
            };
        }

        pub fn deinitBuffer(self: *Buffer) void {
            self._state.deinit();
        }

        /// Returns a Tensor of the given shape, filled with uniform random bits, and a new Rng state.
        ///
        /// The given Rng state should not be used anymore (or you'll get the same numbers again).
        /// The output is guaranteed to be deterministic function of `self` Rng state,
        /// but it is not guaranteed to be deterministic between implementations.
        pub fn bitGenerator(self: Rng, sh: Shape) struct { Rng, Tensor } {
            const op = stablehlo.rng_bit_generator(
                mlirCtx(),
                self.algorithm,
                self._state.value(),
                mlirx.Type.rankedTensor(mlirCtx(), self._state.shape()),
                mlirx.Type.rankedTensor(mlirCtx(), sh),
                currentLoc(),
            ).appendTo(currentBlock());
            return .{ self.update(op.result(0)), _resultPropagateSharding(sh, op.result(1)) };
        }

        fn update(self: Rng, new_state: *const mlir.Value) Rng {
            return .{
                ._state = _result(self._state._shape, new_state).reuseBuffer(self._state),
                .algorithm = self.algorithm,
            };
        }

        /// Returns a Tensor of the given shape, filled with uniformly sampled floating point numbers from an interval,
        /// and a new Rng state.
        ///
        /// https://en.wikipedia.org/wiki/Continuous_uniform_distribution
        pub fn uniform(
            self: Rng,
            shape_: Shape,
            opts: struct { min: f64 = 0, max: f64 = 1 },
        ) struct { Rng, Tensor } {
            const dt = if (shape_.dtype().isFloat()) shape_.dtype() else .f32;

            const mantissa_bit_count = @import("dtype.zig").mantissaSize(dt);
            const bit_count: usize = dt.bitSizeOf();
            const rng_bit_count = if (mantissa_bit_count < 8) 8 else bit_count;
            const uint_dtype: DataType = switch (bit_count) {
                8 => .u8,
                16 => .u16,
                32 => .u32,
                64 => .u64,
                else => stdx.debug.panic("uniform don't support non-byte aligned dtype. Got: {f}", .{shape_}),
            };

            const rng, const bits = self.bitGenerator(shape_.withDtype(uint_dtype));

            // Erase bits outside of mantissa.
            var float_bits = bits.shiftRightLogical(scalar(rng_bit_count - mantissa_bit_count, uint_dtype));

            // Set exponent bits to represent e^0 (eg 127 for f32).
            float_bits = float_bits.logical(.OR, scalar(1, dt).bitCast(uint_dtype));

            // float_bits now uniformly represents number in [1, 2[ range.
            // Let's convert to floats, and subtract one to go to [0, 1[ range.
            var floats = float_bits.bitCast(dt).sub(scalar(1, dt));
            floats = floats.mul(scalar(opts.max - opts.min, dt)).addConstant(opts.min);

            // Convert back to integer if needed.
            const result = floats.convert(shape_.dtype());
            return .{ rng, _resultPropagateSharding(shape_, result.value()) };
        }

        test uniform {
            const zml = @import("core.zig");
            const Stats = struct {
                const Stats = @This();

                mean: Tensor,
                variance: Tensor,
                min: Tensor,
                max: Tensor,

                pub fn uniformStats(
                    rand: Rng,
                    shape_: Shape,
                    opts: struct { min: f64, max: f64 },
                ) struct { Rng, Stats } {
                    const rng, const data = rand.uniform(shape_, .{ .min = opts.min, .max = opts.max });
                    const mean_ = data.mean(0);
                    const variance = data.sub(mean_.broad(data.shape())).pow(Tensor.scalar(2, .f32)).mean(0);
                    return .{ rng, .{
                        .mean = mean_,
                        .variance = variance,
                        .min = data.min(0),
                        .max = data.max(0),
                    } };
                }
            };

            const platform = zml.testing.env();
            // Compute stats over a uniform distribution on [-2, 10].
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Stats.uniformStats, .{ Rng.init(), Shape.init(.{1024}, .f32), .{ .min = -2, .max = 10 } }, platform, .{});
            defer exe.deinit();

            var rng_buffer = try Rng.init().initBuffer(std.testing.io, platform, 1234);
            defer rng_buffer._state.deinit();

            var stats: zml.Bufferized(Stats) = undefined;
            var runner = try exe.runner(std.testing.allocator);
            defer runner.deinit(std.testing.allocator);
            runner.run(std.testing.io, .{rng_buffer}, .{ &rng_buffer, &stats }, .{ .wait = true });
            defer stats.mean.deinit();
            defer stats.variance.deinit();
            defer stats.min.deinit();
            defer stats.max.deinit();

            // Check the Rng state has been modified.
            try std.testing.expect(try rng_buffer._state.getValue(u128, std.testing.io) != 1234);

            // Check the mean and variance are close to theoritical values.
            const mean_ = try stats.mean.getValue(f32, std.testing.io);
            try std.testing.expectApproxEqAbs(4, mean_, 0.03);

            const variance = try stats.variance.getValue(f32, std.testing.io);
            try std.testing.expectApproxEqAbs(12.0 * 12.0 / 12.0, variance, 0.01);

            // Check that no value is outside of the interval
            // and we have samples close to the edges.
            const min_ = try stats.min.getValue(f32, std.testing.io);
            try std.testing.expect(min_ >= -2);
            try std.testing.expectApproxEqAbs(-2, min_, 0.05);

            const max_ = try stats.max.getValue(f32, std.testing.io);
            try std.testing.expect(max_ < 10);
            try std.testing.expectApproxEqAbs(10, max_, 0.05);
        }

        /// Returns a Tensor of the given shape, filled with floating point numbers sampled from a normal distribution.
        ///
        /// Note: this uses stablehlo.rng which is deprecated.
        /// https://github.com/openxla/stablehlo/blob/main/rfcs/20240503-opset-deprecations.md
        pub fn normal(sh: Shape, opts: struct { mean: f64 = 0, stddev: f64 = 1 }) Tensor {
            stdx.debug.assert(sh.dtype().isFloat(), "normal expects tensor type to be a float, got {}", .{sh.dtype()});

            const a = Tensor.constant(DataType.Value.init(sh.dtype(), opts.mean));
            const b = Tensor.constant(DataType.Value.init(sh.dtype(), opts.stddev));
            const res_tensor_shape = Tensor.constantTensor(Shape.init(.{sh.rank()}, .i64), std.mem.sliceAsBytes(sh.dims()));
            const op = stablehlo.rng(mlirCtx(), a.value(), b.value(), res_tensor_shape.value(), .NORMAL, currentLoc()).appendTo(currentBlock());
            return _resultPropagateSharding(sh, op.result(0));
        }

        /// Returns a Tensor of the given shape, filled with floating point numbers sampled from a Gumbel distribution, and a new Rng state.
        ///
        /// Often used in ML because of the reparametrization tricks.
        /// Sampling from a gumbel distribution is equivalent to sample
        /// from a softmax distribution, but doesn't require to compute the sum of exponentials.
        /// https://en.wikipedia.org/wiki/Gumbel_distribution#Gumbel_reparametrization_tricks
        /// See `sampleTokens` for a practical use case.
        /// Note: we only implement the μ=0, β=1 version.
        pub fn gumbel(self: Rng, shape_: Shape) struct { Rng, Tensor } {
            const rand, const u = self.uniform(
                // Always use .f32 to have a big enough mantissa.
                shape_.withDtype(.f32),
                // We don't want 0 to be sampled otherwise `log` will return -inf.
                .{ .min = std.math.floatEps(f32), .max = 1 },
            );
            const result = u.log().scale(-1).log().scale(-1).convert(shape_.dtype());
            return .{ rand, _resultPropagateSharding(shape_, result.value()) };
        }

        test gumbel {
            const zml = @import("core.zig");
            const Stats = struct {
                const Stats = @This();

                mean: Tensor,
                variance: Tensor,
                actual_dist: Tensor,

                pub fn gumbelStats(rand: Rng, target_dist: Tensor) struct { Rng, Stats } {
                    const s = Shape.init(.{ .n = 1024, .d = 4 }, .f32);
                    const rng, const data = rand.gumbel(s);
                    const flat = data.flatten();
                    const mean_ = flat.mean(0);
                    const variance = flat.sub(mean_.broad(flat.shape())).pow(Tensor.scalar(2, .f32)).mean(0);

                    // Test out the gumbel reparametrization trick
                    var x = target_dist.log().withTags(.{.d}).broad(s);
                    x = x.add(data);
                    const samples = x.argMax(.d).indices.squeeze(.d);

                    // count 0, 1, 2 and 3 in samples:
                    // - map 0 to 1, 1 to 2**16, 2 to 2**32, 3 to N**58
                    // - sum in u64
                    // - split to [4]u16
                    const powers = blk: {
                        var powers: [4]u64 = undefined;
                        for (&powers, 0..) |*p, i| p.* = std.math.pow(u64, 2, i * 16);
                        break :blk powers;
                    };
                    const values = Tensor.constantTensor(Shape.init(.{4}, .u64), std.mem.sliceAsBytes(&powers)).withTags(.{.d});
                    const counts = values.gather(.{ .d = samples }, .{}).sum(.n).bitCast(.u16);
                    const actual_dist = counts.reshape(target_dist.shape()).convert(target_dist.dtype()).divByConst(s.dim(.n));
                    return .{ rng, .{ .mean = mean_, .variance = variance, .actual_dist = actual_dist } };
                }
            };

            const platform = zml.testing.env();

            const tgt_dist_data = [_]f32{ 2.0, 1.0, 4.0, 3.0 };
            const tgt_dist: Tensor = .init(.{tgt_dist_data.len}, .f32);

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Stats.gumbelStats, .{ Rng.init(), tgt_dist }, platform, .{});
            defer exe.deinit();

            var rng_buffer = try Rng.init().initBuffer(std.testing.io, platform, 1234);
            defer rng_buffer._state.deinit();
            var tgt_dist_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, tgt_dist.shape(), @ptrCast(&tgt_dist_data));
            defer tgt_dist_buffer.deinit();

            var stats: zml.Bufferized(Stats) = undefined;
            var runner = try exe.runner(std.testing.allocator);
            defer runner.deinit(std.testing.allocator);
            runner.run(std.testing.io, .{ rng_buffer, tgt_dist_buffer }, .{ &rng_buffer, &stats }, .{ .wait = true });
            defer stats.mean.deinit();
            defer stats.variance.deinit();
            defer stats.actual_dist.deinit();

            // Check the Rng state has been modified.
            try std.testing.expect(try rng_buffer._state.getValue(i128, std.testing.io) != 1234);

            // Check the mean and variance are close to theoritical values.
            const mean_ = try stats.mean.getValue(f32, std.testing.io);
            try std.testing.expectApproxEqAbs(0.5772, mean_, 0.02);

            const variance = try stats.variance.getValue(f32, std.testing.io);
            const pi = std.math.pi;
            try std.testing.expectApproxEqAbs(pi * pi / 6.0, variance, 0.03);

            // Check the distribution obtained with the gumbel trick matches the target distribution.
            const actual_dist = try stats.actual_dist.getValue([4]f32, std.testing.io);
            for (tgt_dist_data, actual_dist) |tgt, actual| {
                // We normalize tgt_dist to make it a well formed distribution.
                // We didn't do it before calling gumbel, because the gumbel trick
                // doesn't require normalized distributions as input.
                try std.testing.expectApproxEqAbs(tgt / 10.0, actual, 0.05);
            }
        }
    };

    /// Returns a Tensor containing the element-wise conversion to another floating point type.
    pub fn reducePrecision(self: Tensor, exponent_bits: i32, mantissa_bits: i32) Tensor {
        stdx.debug.assert(self.dtype().isFloat(), "reducePrecision expects tensor type to be a float, got {}", .{self.dtype()});
        stdx.debug.assert(1 <= exponent_bits, "reducePrecision expects 'exponent_bits' to be >= 1, got {}", .{exponent_bits});
        stdx.debug.assert(0 <= mantissa_bits, "reducePrecision expects 'mantissa_bits' to be positive, got {}", .{mantissa_bits});

        const op = stablehlo.reduce_precision(mlirCtx(), self.value(), exponent_bits, mantissa_bits, currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    fn convolution(self: Tensor, other: Tensor, opts: stablehlo.ConvolutionOpts) Tensor {
        stdx.debug.assert(self.rank() == other.rank(), "convolution expects tensor ranks to match, got {} and {}", .{ self.rank(), other.rank() });
        const N = self.rank();
        stdx.debug.guard(opts.window_strides.len == N - 2, @src());
        for (opts.window_strides) |s| stdx.debug.guard(0 < s, @src());
        stdx.debug.guard(opts.lhs_dilation.len == N - 2, @src());
        for (opts.lhs_dilation) |d| stdx.debug.guard(0 < d, @src());
        stdx.debug.guard(opts.rhs_dilation.len == N - 2, @src());
        for (opts.rhs_dilation) |d| stdx.debug.guard(0 < d, @src());
        stdx.debug.guard(opts.window_reversal.len == N - 2, @src());
        stdx.debug.guard(@rem(self.dim(opts.input_batch_dimension), opts.batch_group_count) == 0, @src());
        stdx.debug.guard(@rem(self.dim(opts.input_feature_dimension), opts.feature_group_count) == 0, @src());
        stdx.debug.guard(opts.input_spatial_dimensions.len == N - 2, @src());
        stdx.debug.guard(opts.input_batch_dimension != opts.input_feature_dimension, @src());
        stdx.debug.guard(0 <= opts.input_batch_dimension and opts.input_batch_dimension < N, @src());
        stdx.debug.guard(0 <= opts.input_feature_dimension and opts.input_feature_dimension < N, @src());
        for (opts.input_spatial_dimensions, 0..) |d, i| {
            stdx.debug.guard(d != opts.input_batch_dimension, @src());
            stdx.debug.guard(d != opts.input_feature_dimension, @src());
            stdx.debug.guard(0 <= d and d < N, @src());
            if (i < opts.input_spatial_dimensions.len - 1) continue;
            stdx.debug.guard(std.mem.indexOfScalar(i64, opts.input_spatial_dimensions[i + 1 ..], d) == null, @src());
        }
        stdx.debug.guard(other.dim(opts.kernel_input_feature_dimension) == @divTrunc(self.dim(opts.input_feature_dimension), opts.feature_group_count), @src());
        stdx.debug.guard(@rem(other.dim(opts.kernel_output_feature_dimension), opts.batch_group_count) == 0, @src());
        stdx.debug.guard(@rem(other.dim(opts.kernel_output_feature_dimension), opts.feature_group_count) == 0, @src());
        stdx.debug.guard(opts.kernel_spatial_dimensions.len == N - 2, @src());
        stdx.debug.guard(opts.kernel_input_feature_dimension != opts.kernel_output_feature_dimension, @src());
        stdx.debug.guard(0 <= opts.kernel_input_feature_dimension and opts.kernel_input_feature_dimension < N, @src());
        stdx.debug.guard(0 <= opts.kernel_output_feature_dimension and opts.kernel_output_feature_dimension < N, @src());
        for (opts.kernel_spatial_dimensions, 0..) |d, i| {
            stdx.debug.guard(d != opts.kernel_input_feature_dimension, @src());
            stdx.debug.guard(d != opts.kernel_output_feature_dimension, @src());
            stdx.debug.guard(0 <= d and d < N, @src());
            if (i < opts.kernel_spatial_dimensions.len - 1) continue;
            stdx.debug.guard(std.mem.indexOfScalar(i64, opts.kernel_spatial_dimensions[i + 1 ..], d) == null, @src());
        }
        stdx.debug.guard(opts.output_spatial_dimensions.len == N - 2, @src());
        stdx.debug.guard(opts.output_batch_dimension != opts.output_feature_dimension, @src());
        stdx.debug.guard(0 <= opts.output_batch_dimension and opts.output_batch_dimension < N, @src());
        stdx.debug.guard(0 <= opts.output_feature_dimension and opts.output_feature_dimension < N, @src());
        for (opts.output_spatial_dimensions, 0..) |d, i| {
            stdx.debug.guard(d != opts.output_batch_dimension, @src());
            stdx.debug.guard(d != opts.output_feature_dimension, @src());
            stdx.debug.guard(0 <= d and d < N, @src());
            if (i < opts.output_spatial_dimensions.len - 1) continue;
            stdx.debug.guard(std.mem.indexOfScalar(i64, opts.output_spatial_dimensions[i + 1 ..], d) == null, @src());
        }
        stdx.debug.guard(0 < opts.feature_group_count, @src());
        stdx.debug.guard(0 < opts.batch_group_count, @src());
        stdx.debug.guard(opts.feature_group_count == 1 or opts.batch_group_count == 1, @src());
        var used_opts = opts;
        used_opts.pad_shape = &.{ @intCast(N - 2), 2 };
        used_opts.precision_config = &.{ .DEFAULT, .DEFAULT };

        var new_shape = self._shape;
        var res_dim: i64 = undefined;

        for (0..N) |i| {
            if (i == @as(usize, @intCast(opts.output_batch_dimension))) {
                res_dim = @divTrunc(self.dim(opts.input_batch_dimension), opts.batch_group_count);
            } else if (i == @as(usize, @intCast(opts.output_feature_dimension))) {
                res_dim = other.dim(opts.kernel_output_feature_dimension);
            } else {
                // calculate spatial dimension value
                const spatial_dim: usize = std.mem.indexOfScalar(i64, opts.output_spatial_dimensions, @as(i64, @intCast(i))).?;
                const lhs_dim = opts.input_spatial_dimensions[spatial_dim];
                const rhs_dim = opts.kernel_spatial_dimensions[spatial_dim];
                const dilated_input_shape_lhs_dim: i64 = if (self.dim(lhs_dim) == 0) 0 else (self.dim(lhs_dim) - 1) * opts.lhs_dilation[spatial_dim] + 1;
                const left_pad_value, const right_pad_value = if (opts.pad_value.len == 1)
                    .{ opts.pad_value[0], opts.pad_value[0] }
                else
                    .{ opts.pad_value[2 * spatial_dim], opts.pad_value[2 * spatial_dim + 1] };
                const padded_input_shape_lhs_dim = left_pad_value + dilated_input_shape_lhs_dim + right_pad_value;
                const dilated_window_shape_lhs_dim: i64 = if (other.dim(rhs_dim) == 0) 0 else (other.dim(rhs_dim) - 1) * opts.rhs_dilation[spatial_dim] + 1;
                const is_empty_window_lhs_dim = padded_input_shape_lhs_dim == 0 or dilated_window_shape_lhs_dim > padded_input_shape_lhs_dim;
                res_dim = if (is_empty_window_lhs_dim) 0 else @divTrunc(padded_input_shape_lhs_dim - dilated_window_shape_lhs_dim, opts.window_strides[spatial_dim]) + 1;
            }

            new_shape = new_shape.set(i, res_dim);
        }

        // inferred shape '[1, 256, 1, 12008]' is incompatible with return type of operation '[1, 256, 1, 11978]'
        const op = stablehlo.convolution(
            mlirCtx(),
            self.value(),
            other.value(),
            mlirx.Type.rankedTensor(mlirCtx(), new_shape),
            used_opts,
            currentLoc(),
        ).appendTo(currentBlock());

        return _result(new_shape, op.result(0));
    }

    /// Returns a Tensor containing the result of the 1D convolution of 'input' by 'kernel'.
    pub fn conv1d(
        input: Tensor,
        kernel: Tensor,
        opts: struct {
            window_strides: i64 = 1,
            padding: []const i64 = &.{ 0, 0 },
            lhs_dilation: i64 = 1,
            rhs_dilation: i64 = 1,
            window_reversal: bool = false,
            input_batch_dimension: i64 = 0,
            input_feature_dimension: i64 = 1,
            input_spatial_dimensions: i64 = 2,
            kernel_output_feature_dimension: i64 = 0,
            kernel_input_feature_dimension: i64 = 1,
            kernel_spatial_dimensions: i64 = 2,
            output_batch_dimension: i64 = 0,
            output_feature_dimension: i64 = 1,
            output_spatial_dimensions: i64 = 2,
            feature_group_count: i64 = 1,
            batch_group_count: i64 = 1,
        },
    ) Tensor {
        return input.convolution(kernel, .{
            .window_strides = &.{opts.window_strides},
            .pad_value = opts.padding,
            .lhs_dilation = &.{opts.lhs_dilation},
            .rhs_dilation = &.{opts.rhs_dilation},
            .window_reversal = &.{opts.window_reversal},
            .input_batch_dimension = opts.input_batch_dimension,
            .input_feature_dimension = opts.input_feature_dimension,
            .input_spatial_dimensions = &.{opts.input_spatial_dimensions},
            .kernel_input_feature_dimension = opts.kernel_input_feature_dimension,
            .kernel_output_feature_dimension = opts.kernel_output_feature_dimension,
            .kernel_spatial_dimensions = &.{opts.kernel_spatial_dimensions},
            .output_batch_dimension = opts.output_batch_dimension,
            .output_feature_dimension = opts.output_feature_dimension,
            .output_spatial_dimensions = &.{opts.output_spatial_dimensions},
            .feature_group_count = opts.feature_group_count,
            .batch_group_count = opts.batch_group_count,
        });
    }

    /// Returns a Tensor containing the result of the 2D convolution of 'input' by 'kernel'.
    /// Defaults values correspond to a (B, C_in, W, H) image, (C_out, C_in, W, H) kernel weights and (B, C_out, W, H) output.
    pub fn conv2d(
        input: Tensor,
        kernel: Tensor,
        opts: struct {
            window_strides: []const i64 = &.{ 1, 1 },
            padding: []const i64 = &.{ 0, 0, 0, 0 },
            lhs_dilation: []const i64 = &.{ 1, 1 },
            rhs_dilation: []const i64 = &.{ 1, 1 },
            window_reversal: []const bool = &.{ false, false },
            input_batch_dimension: i64 = 0,
            input_feature_dimension: i64 = 1,
            input_spatial_dimensions: []const i64 = &.{ 2, 3 },
            kernel_input_feature_dimension: i64 = 1,
            kernel_output_feature_dimension: i64 = 0,
            kernel_spatial_dimensions: []const i64 = &.{ 2, 3 },
            output_batch_dimension: i64 = 0,
            output_feature_dimension: i64 = 1,
            output_spatial_dimensions: []const i64 = &.{ 2, 3 },
            feature_group_count: i64 = 1,
            batch_group_count: i64 = 1,
        },
    ) Tensor {
        return input.convolution(kernel, .{
            .window_strides = opts.window_strides,
            .pad_value = opts.padding,
            .lhs_dilation = opts.lhs_dilation,
            .rhs_dilation = opts.rhs_dilation,
            .window_reversal = opts.window_reversal,
            .input_batch_dimension = opts.input_batch_dimension,
            .input_feature_dimension = opts.input_feature_dimension,
            .input_spatial_dimensions = opts.input_spatial_dimensions,
            .kernel_input_feature_dimension = opts.kernel_input_feature_dimension,
            .kernel_output_feature_dimension = opts.kernel_output_feature_dimension,
            .kernel_spatial_dimensions = opts.kernel_spatial_dimensions,
            .output_batch_dimension = opts.output_batch_dimension,
            .output_feature_dimension = opts.output_feature_dimension,
            .output_spatial_dimensions = opts.output_spatial_dimensions,
            .feature_group_count = opts.feature_group_count,
            .batch_group_count = opts.batch_group_count,
        });
    }

    /// Returns a Tensor containing the element-wise addition of the input Tensors.
    pub fn add(self: Tensor, other: Tensor) Tensor {
        return binaryOp("add", stablehlo.add)(self, other);
    }

    /// Returns a Tensor containing the element-wise subtraction of the input Tensors.
    pub fn sub(self: Tensor, other: Tensor) Tensor {
        return binaryOp("subtract", stablehlo.subtract)(self, other);
    }

    /// Returns a Tensor containing the element-wise multiplication of the input Tensors.
    pub fn mul(self: Tensor, other: Tensor) Tensor {
        return binaryOp("mul", stablehlo.multiply)(self, other);
    }

    /// Returns a Tensor containing the element-wise division of the input Tensors.
    pub fn div(self: Tensor, other: Tensor) Tensor {
        return binaryOp("div", stablehlo.divide)(self, other);
    }

    /// Returns a Tensor containing the element-wise exponentiation of the input Tensors.
    pub fn pow(self: Tensor, other: Tensor) Tensor {
        return binaryOp("pow", stablehlo.power)(self, other);
    }

    /// Returns a Tensor containing the element-wise maximum operation of the input Tensors.
    pub fn maximum(self: Tensor, other: Tensor) Tensor {
        return binaryOp("maximum", stablehlo.maximum)(self, other);
    }

    /// Returns a Tensor containing the element-wise minimum operation of the input Tensors.
    pub fn minimum(self: Tensor, other: Tensor) Tensor {
        return binaryOp("minimum", stablehlo.minimum)(self, other);
    }

    /// Returns a Tensor containing the element-wise remainder of dividend 'self' and divisor 'other'.
    pub fn remainder(self: Tensor, other: Tensor) Tensor {
        return binaryOp("remainder", stablehlo.remainder)(self, other);
    }

    /// Returns a Tensor containing the element-wise substraction of the input Tensor with a constant.
    pub fn remainderConst(self: Tensor, b: anytype) Tensor {
        return self.remainder(.scalar(b, self.dtype()));
    }

    /// Returns a Tensor containing the element-wise addition of the input Tensor with a constant.
    pub fn addConstant(self: Tensor, b: anytype) Tensor {
        return self.add(.scalar(b, self.dtype()));
    }

    /// Returns a Tensor containing the element-wise substraction of the input Tensor with a constant.
    pub fn subConstant(self: Tensor, b: anytype) Tensor {
        return self.sub(.scalar(b, self.dtype()));
    }

    /// Returns a Tensor containing the element-wise division of the input Tensor by a constant.
    pub fn divByConst(self: Tensor, b: anytype) Tensor {
        return self.div(.scalar(b, self.dtype()));
    }

    /// Returns a Tensor containing the element-wise power of the input Tensor by a constant.
    pub fn powByConst(self: Tensor, b: anytype) Tensor {
        return self.pow(.scalar(b, self.dtype()));
    }

    /// Returns a Tensor containing the element-wise multiplication of the input Tensor by a constant.
    pub fn scale(self: Tensor, val: anytype) Tensor {
        return self.mul(.scalar(val, self.dtype()));
    }

    pub const LogicalOp = enum { OR, XOR, AND };

    /// Returns a Tensor containing the element-wise logical operation of the input Tensors.
    pub fn logical(self: Tensor, comptime logical_op: LogicalOp, other: Tensor) Tensor {
        return switch (logical_op) {
            .OR => binaryOp("or", stablehlo.or_)(self, other),
            .XOR => binaryOp("xor", stablehlo.xor)(self, other),
            .AND => binaryOp("and", stablehlo.and_)(self, other),
        };
    }

    /// Returns a Tensor containing the element-wise floor operation of the input Tensor.
    pub fn floor(self: Tensor) Tensor {
        return _result(self._shape, stablehlo.floor(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock()).result(0));
    }

    /// Returns a Tensor containing the element-wise ceil operation of the input Tensor.
    pub fn ceil(self: Tensor) Tensor {
        return _result(self._shape, stablehlo.ceil(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock()).result(0));
    }

    /// Returns a Tensor containing the element-wise conversion to another type.
    pub fn convert(self: Tensor, to: DataType) Tensor {
        if (to == self.dtype()) {
            return self;
        }

        const res_type = mlirx.Type.rankedTensor(mlirCtx(), self.shape().withDtype(to));
        const op = stablehlo.convert(mlirCtx(), self.value(), res_type, currentLoc()).appendTo(currentBlock());
        return _result(self._shape.withDtype(to), op.result(0));
    }

    test "convert f32 -> f4e2m1" {
        const floats = @import("floats.zig");
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const x_f32 = [_]f32{ 0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
        var x_f4: [x_f32.len / 2]floats.Float4E2M1.Packed = undefined;
        for (&x_f4, 0..) |*f4_pack, i| {
            f4_pack.* = .fromF32(x_f32[2 * i], x_f32[2 * i + 1]);
        }

        const x_d: Tensor = .init(.{x_f32.len}, .f32);
        const exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Tensor.convert,
            .{ x_d, .f4e2m1 },
            platform,
            .{},
        );
        defer exe.deinit();

        var x_d_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x_d.shape(), @ptrCast(&x_f32));
        defer x_d_buffer.deinit();

        var x_f4_xla_d = try exe.eval(std.testing.allocator, std.testing.io, .{x_d_buffer});
        defer x_f4_xla_d.deinit();
        const x_f4_xla = try x_f4_xla_d.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer x_f4_xla.free(std.testing.allocator);
        const x_f4_items = x_f4_xla.items(floats.Float4E2M1.Packed);

        errdefer std.log.warn("convert(f32 -> f4e2m1) failed !\ninput f32:\n{d}\nzml.floats computed:\n{d}\nxla computed:\n{d}", .{ stdx.fmt.slice(&x_f32), stdx.fmt.slice(&x_f4), x_f4_xla });
        try std.testing.expectEqualSlices(floats.Float4E2M1.Packed, &x_f4, x_f4_items);
    }

    test "convert f32 -> f8e3m4" {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const x = [_]f32{ 1.1 / 4.0, 1.1 / 8.0, 1.1 / 16.0, 1.1 / 32.0, 1.1 / 64.0, 1.1 / 128.0 };
        var x_f8e3: [x.len]zml.floats.Float8E3M4 = undefined;
        for (&x_f8e3, &x) |*xi_f8e3, xi| xi_f8e3.* = .fromF32(xi);

        const x_d: Tensor = .init(.{x.len}, .f32);
        const exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Tensor.convert,
            .{ x_d, .f8e3m4 },
            platform,
            .{},
        );
        defer exe.deinit();

        var x_d_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x_d.shape(), std.mem.sliceAsBytes(&x));
        defer x_d_buffer.deinit();

        var x_f8e3_xla_d = try exe.eval(std.testing.allocator, std.testing.io, .{x_d_buffer});
        defer x_f8e3_xla_d.deinit();
        const x_f8e3_xla = try x_f8e3_xla_d.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer x_f8e3_xla.free(std.testing.allocator);

        errdefer std.log.warn("convert(.f8e3m4) failed !\ninput f32:\n{d}\nzml.floats computed:\n{d}\nxla computed:\n{d}", .{ stdx.fmt.slice(&x), stdx.fmt.slice(&x_f8e3), x_f8e3_xla });
        try std.testing.expectEqualSlices(u8, @ptrCast(&x_f8e3), x_f8e3_xla.constData());
    }

    test "convert u2 -> u8" {
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const x_u2: [2]stdx.Packed(u2) = .{ .pack(0, 1, 2, 3), .pack(3, 2, 1, 0) };
        comptime std.debug.assert(@sizeOf(@TypeOf(x_u2)) == 2);
        const x_u8: [8]u8 = .{ 0, 1, 2, 3, 3, 2, 1, 0 };

        const x_u2_t: Tensor = .init(.{8}, .u2);
        const exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Tensor.convert,
            .{ x_u2_t, .u8 },
            platform,
            .{},
        );
        defer exe.deinit();

        var x_d_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x_u2_t.shape(), @ptrCast(&x_u2));
        defer x_d_buffer.deinit();

        var x_u8_xla_d = try exe.eval(std.testing.allocator, std.testing.io, .{x_d_buffer});
        defer x_u8_xla_d.deinit();
        const x_u8_xla = try x_u8_xla_d.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer x_u8_xla.free(std.testing.allocator);

        try std.testing.expectEqualSlices(u8, &x_u8, x_u8_xla.constData());
    }

    test "convert f4e2m1 -> f32" {
        const floats = @import("floats.zig");
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const x_f4_packed = [_]floats.Float4E2M1.Packed{ .fromF32(0, 0.5), .fromF32(1, 1.5), .fromF32(2, 3), .fromF32(4, 6) };

        const x_t: Tensor = .init(.{x_f4_packed.len * 2}, .f4e2m1);
        const exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Tensor.convert,
            .{ x_t, .f32 },
            platform,
            .{},
        );
        defer exe.deinit();

        var x_f4_d: zml.Buffer = try .fromBytes(std.testing.io, platform, x_t.shape(), @ptrCast(&x_f4_packed));
        defer x_f4_d.deinit();

        var x_f32_d = try exe.eval(std.testing.allocator, std.testing.io, .{x_f4_d});
        defer x_f32_d.deinit();
        const x_f32_h = try x_f32_d.toSliceAlloc(std.testing.allocator, std.testing.io);
        defer x_f32_h.free(std.testing.allocator);

        const x_f32_expected = [_]f32{ 0.0, 0.5, 1, 1.5, 2, 3, 4, 6 };
        errdefer std.log.warn("convert(f4e2m1x2 -> f32) failed !\ninput f4e2m1x2:\n{e}\nexpected:\n{any}\nxla computed:\n{any}", .{ stdx.fmt.slice(&x_f4_packed), x_f32_expected, x_f32_h });
        try std.testing.expectEqualSlices(f32, &x_f32_expected, x_f32_h.items(f32));
    }

    /// Returns a Tensor containing the element-wise rounding operation of the input Tensor.
    pub fn round(self: Tensor) Tensor {
        const round_op = stablehlo.round_nearest_even(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, round_op.result(0));
    }

    /// Returns a Tensor containing the element-wise clamping operation of the input Tensor.
    pub fn clamp(self: Tensor, min_: Tensor, max_: Tensor) Tensor {
        const op = stablehlo.clamp(mlirCtx(), min_.value(), self.value(), max_.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Matrix multiplication, where contracting axes are specified using their tags.
    /// eg dot(.{ .a, .b, .c }, .{ .a, .c, .d }, .c) -> .{ .a, .b, .d }
    /// Axes with the same tag on both sides, and which aren't contracting,
    /// are considered "batching axes".
    pub fn dot(lhs: Tensor, rhs: Tensor, args: anytype) Tensor {
        const dot_axes = lhs.dotAxes(rhs, args);
        return lhs.dotGeneral(rhs, dot_axes.contracting.constSlice(), dot_axes.batching.constSlice());
    }

    /// Matrix multiplication with tag-inferred axes and explicit output/accumulation dtype
    /// (e.g., `.f32` for `.f8e4m3fn` x `.f8e4m3fn`).
    pub fn dotWithDType(lhs: Tensor, rhs: Tensor, tags: anytype, out_dtype: DataType) Tensor {
        const dot_axes = lhs.dotAxes(rhs, tags);
        const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);
        var lhs_contracting: Axes = .empty;
        var rhs_contracting: Axes = .empty;
        for (dot_axes.contracting.constSlice()) |c_axes| {
            lhs_contracting.appendAssumeCapacity(c_axes[0]);
            rhs_contracting.appendAssumeCapacity(c_axes[1]);
        }
        var lhs_batching: Axes = .empty;
        var rhs_batching: Axes = .empty;
        for (dot_axes.batching.constSlice()) |b_axes| {
            lhs_batching.appendAssumeCapacity(b_axes[0]);
            rhs_batching.appendAssumeCapacity(b_axes[1]);
        }
        return lhs.dotGeneralWithDType(
            rhs,
            lhs_contracting.constSlice(),
            rhs_contracting.constSlice(),
            lhs_batching.constSlice(),
            rhs_batching.constSlice(),
            out_dtype,
        );
    }

    pub const DotAxes = struct {
        contracting: stdx.BoundedArray([2]i8, constants.MAX_RANK),
        batching: stdx.BoundedArray([2]i8, constants.MAX_RANK),
    };

    /// Returns contracting and batching axis pairs inferred from one or more tags.
    pub fn dotAxes(lhs: Tensor, rhs: Tensor, tags: anytype) DotAxes {
        const T = @TypeOf(tags);
        if (comptime T == Shape.Tag or T == @EnumLiteral()) {
            return lhs.dotAxes(rhs, @as([]const Shape.Tag, &.{Shape.toTag(tags)}));
        }

        const lhs_contracting_axes, _ = lhs.shape().parseAxes(tags);
        const rhs_contracting_axes, _ = rhs.shape().parseAxes(tags);
        var contracting_axes: stdx.BoundedArray([2]i8, constants.MAX_RANK) = .empty;
        for (lhs_contracting_axes.constSlice(), rhs_contracting_axes.constSlice()) |l, r| {
            contracting_axes.appendAssumeCapacity(.{ @intCast(l), @intCast(r) });
        }

        var batching_axes: stdx.BoundedArray([2]i8, constants.MAX_RANK) = .empty;
        for (0..lhs.rank()) |lhs_tag_index| {
            if (std.mem.indexOfScalar(u3, lhs_contracting_axes.constSlice(), @intCast(lhs_tag_index)) != null) {
                continue;
            }

            const lhs_tag = lhs.shape().tag(lhs_tag_index);
            if (rhs.shape().hasTag(lhs_tag)) |rhs_tag_index| {
                batching_axes.appendAssumeCapacity(.{ @intCast(lhs_tag_index), @intCast(rhs_tag_index) });
            }
        }

        return .{ .contracting = contracting_axes, .batching = batching_axes };
    }

    test dotAxes {
        const lhs: Tensor = .init(.{ .a = 20, .b = 21, .c = 22 }, .f32);
        const rhs: Tensor = .init(.{ .c = 22, .b = 21, .d = 23, .a = 20 }, .f32);

        const dot_axes = lhs.dotAxes(rhs, .{ .c, .a });

        try std.testing.expectEqualSlices([2]i8, &.{ .{ 2, 0 }, .{ 0, 3 } }, dot_axes.contracting.constSlice());
        try std.testing.expectEqualSlices([2]i8, &.{.{ 1, 1 }}, dot_axes.batching.constSlice());
    }

    test dot {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        inline for (.{
            .{ .{ .c = 20 }, .{ .c = 20 }, .c, .{} },
            .{
                .{ .a = 20, .b = 21, .c = 22 },
                .{ .a = 20, .d = 23, .c = 22 },
                .c,
                .{ .a = 20, .b = 21, .d = 23 },
            },
            .{
                .{ .a = 20, .b = 21, .c = 22 },
                .{ .c = 22, .d = 23, .e = 24 },
                .c,
                .{ .a = 20, .b = 21, .d = 23, .e = 24 },
            },
            // TODO(Corentin): Re-enable that
            //.{
            //    .{ .a = 20, .b = 21, .c = 22 },
            //    .{ .c = 22, .d = 23, .a = 20 },
            //    .{ .c, .a },
            //    .{ .b = 21, .d = 23 },
            //},
        }) |testcase| {
            const x: Tensor = .init(testcase[0], .f32);
            const y: Tensor = .init(testcase[1], .f32);
            const ctr = Shape.toTag(testcase[2]);
            const z_shape: Shape = .init(testcase[3], .f32);
            const forward = struct {
                fn forward(x_: Tensor, y_: Tensor, tag: Shape.Tag) Tensor {
                    return x_.dot(y_, tag);
                }
            }.forward;

            const exe = try zml.module.compile(
                std.testing.allocator,
                std.testing.io,
                forward,
                .{ x, y, ctr },
                platform,
                .{},
            );
            defer exe.deinit();

            try zml.testing.expectEqualShapes(Shape.init(z_shape, .f32), exe.output_shapes[0]);
        }
    }

    /// Generalized matrix multiplication of two tensors along the specified axes.
    /// In this version batching dimensions need to be explicitly specified.
    /// The result shape is made of (batching_axes ++ lhs_result_axes ++ rhs_result_axes.
    /// Where "result axes" are non-contracting, non-batching axes of each input tensor.
    pub fn dotGeneral(
        lhs: Tensor,
        rhs: Tensor,
        contracting_axes: []const [2]i8,
        batching_axes: []const [2]i8,
    ) Tensor {
        stdx.debug.assert(lhs.dtype() == rhs.dtype(), "dotGeneral expects tensors to be of the same type, got {} and {}", .{ lhs.dtype(), rhs.dtype() });

        const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);
        var lhs_contracting: Axes = .empty;
        var rhs_contracting: Axes = .empty;
        for (contracting_axes) |c_axes| {
            lhs_contracting.appendAssumeCapacity(c_axes[0]);
            rhs_contracting.appendAssumeCapacity(c_axes[1]);
        }
        var lhs_batching: Axes = .empty;
        var rhs_batching: Axes = .empty;
        for (batching_axes) |b_axes| {
            lhs_batching.appendAssumeCapacity(b_axes[0]);
            rhs_batching.appendAssumeCapacity(b_axes[1]);
        }

        return lhs.dotGeneralWithDType(
            rhs,
            lhs_contracting.constSlice(),
            rhs_contracting.constSlice(),
            lhs_batching.constSlice(),
            rhs_batching.constSlice(),
            lhs.dtype(),
        );
    }

    /// Generalized matrix multiplication with explicit output/accumulation element type.
    /// Same contracting/batching/result-shape semantics as `dotGeneral`, allowing e.g.
    /// `.f8e4m3fn` x `.f8e4m3fn` -> `.f32` via `stablehlo.dot_general`.
    pub fn dotGeneralWithDType(
        lhs: Tensor,
        rhs: Tensor,
        lhs_contracting_axes: []const i64,
        rhs_contracting_axes: []const i64,
        lhs_batching_axes: []const i64,
        rhs_batching_axes: []const i64,
        out_dtype: DataType,
    ) Tensor {
        stdx.debug.assert(lhs.dtype() != .bool and lhs.dtype().class() == rhs.dtype().class() and out_dtype.class() == lhs.dtype().class(), "dotGeneralWithDType expects compatible operand/output dtype classes, got {}, {} -> {}", .{ lhs.dtype(), rhs.dtype(), out_dtype });
        stdx.debug.assert(lhs_batching_axes.len == rhs_batching_axes.len, "dotGeneralWithDType expects matching batching axis counts, got {} and {}", .{ lhs_batching_axes.len, rhs_batching_axes.len });
        stdx.debug.assert(lhs_contracting_axes.len == rhs_contracting_axes.len, "dotGeneralWithDType expects matching contracting axis counts, got {} and {}", .{ lhs_contracting_axes.len, rhs_contracting_axes.len });

        const Axes = stdx.BoundedArray(i64, constants.MAX_RANK);

        var res_shape: Shape = .scalar(out_dtype);
        var resolved_lhs_batching: Axes = .empty;
        var resolved_rhs_batching: Axes = .empty;
        for (lhs_batching_axes, rhs_batching_axes) |raw_l, raw_r| {
            const l = lhs._shape.axis(raw_l);
            const r = rhs._shape.axis(raw_r);
            stdx.debug.assert(lhs._shape.dim(l) == rhs._shape.dim(r), "dotGeneralWithDType expects batching dimensions to be equal, got {} and {} in {f} and {f}", .{ l, r, lhs, rhs });
            stdx.debug.assert(std.mem.indexOfScalar(i64, resolved_lhs_batching.constSlice(), l) == null, "dotGeneralWithDType duplicate lhs batching axis {} in {f}", .{ l, lhs });
            stdx.debug.assert(std.mem.indexOfScalar(i64, resolved_rhs_batching.constSlice(), r) == null, "dotGeneralWithDType duplicate rhs batching axis {} in {f}", .{ r, rhs });
            var t = lhs._shape.tag(l);
            if (t == Shape.TagUnknown) t = rhs._shape.tag(r);
            res_shape = res_shape.appendDim(lhs._shape.dim(l), t);
            resolved_lhs_batching.appendAssumeCapacity(l);
            resolved_rhs_batching.appendAssumeCapacity(r);
        }

        var resolved_lhs_contracting: Axes = .empty;
        var resolved_rhs_contracting: Axes = .empty;
        for (lhs_contracting_axes, rhs_contracting_axes) |raw_l, raw_r| {
            const l = lhs._shape.axis(raw_l);
            const r = rhs._shape.axis(raw_r);
            stdx.debug.assert(lhs._shape.dim(l) == rhs._shape.dim(r), "dotGeneralWithDType expects contracting dimensions to be equal, got {} and {} in {f} and {f}", .{ l, r, lhs, rhs });
            stdx.debug.assert(std.mem.indexOfScalar(i64, resolved_lhs_contracting.constSlice(), l) == null, "dotGeneralWithDType duplicate lhs contracting axis {} in {f}", .{ l, lhs });
            stdx.debug.assert(std.mem.indexOfScalar(i64, resolved_rhs_contracting.constSlice(), r) == null, "dotGeneralWithDType duplicate rhs contracting axis {} in {f}", .{ r, rhs });
            stdx.debug.assert(std.mem.indexOfScalar(i64, resolved_lhs_batching.constSlice(), l) == null, "dotGeneralWithDType axis {} cannot be both batching and contracting in {f}", .{ l, lhs });
            stdx.debug.assert(std.mem.indexOfScalar(i64, resolved_rhs_batching.constSlice(), r) == null, "dotGeneralWithDType axis {} cannot be both batching and contracting in {f}", .{ r, rhs });
            resolved_lhs_contracting.appendAssumeCapacity(l);
            resolved_rhs_contracting.appendAssumeCapacity(r);
        }

        const res_rank = resolved_lhs_batching.len +
            (lhs.rank() - resolved_lhs_batching.len - resolved_lhs_contracting.len) +
            (rhs.rank() - resolved_rhs_batching.len - resolved_rhs_contracting.len);
        stdx.debug.assert(res_rank <= constants.MAX_RANK, "dotGeneralWithDType result rank {} exceeds MAX_RANK {}", .{ res_rank, constants.MAX_RANK });

        for (0..lhs.rank()) |l| {
            if (std.mem.indexOfScalar(i64, resolved_lhs_contracting.constSlice(), @intCast(l))) |_| continue;
            if (std.mem.indexOfScalar(i64, resolved_lhs_batching.constSlice(), @intCast(l))) |_| continue;
            res_shape = res_shape.appendDim(lhs._shape.dim(l), lhs._shape.tag(l));
        }
        for (0..rhs.rank()) |r| {
            if (std.mem.indexOfScalar(i64, resolved_rhs_contracting.constSlice(), @intCast(r))) |_| continue;
            if (std.mem.indexOfScalar(i64, resolved_rhs_batching.constSlice(), @intCast(r))) |_| continue;
            res_shape = res_shape.appendDim(rhs._shape.dim(r), rhs._shape.tag(r));
        }

        const op = stablehlo.dot_general(
            mlirCtx(),
            lhs.value(),
            rhs.value(),
            mlirx.Type.rankedTensor(mlirCtx(), res_shape),
            .{
                .lhs_batching_dimensions = resolved_lhs_batching.constSlice(),
                .rhs_batching_dimensions = resolved_rhs_batching.constSlice(),
                .lhs_contracting_dimensions = resolved_lhs_contracting.constSlice(),
                .rhs_contracting_dimensions = resolved_rhs_contracting.constSlice(),
                .dot_precision = .fast,
            },
            currentLoc(),
        ).appendTo(currentBlock());
        return _result(res_shape, op.result(0));
    }

    test dotGeneralWithDType {
        const floats = @import("floats.zig");
        const zml = @import("core.zig");
        const allocator = std.testing.allocator;
        const io = std.testing.io;
        const platform = zml.testing.env();

        // 1. Untagged 2D f8e4m3fn x f8e4m3fn -> f32 with negative contracting axis
        {
            const m = 4;
            const k = 8;
            const n = 8; // n >= m for canonical TPU host readback layout
            const lhs_t: Tensor = .init(.{ m, k }, .f8e4m3fn);
            const rhs_t: Tensor = .init(.{ n, k }, .f8e4m3fn);

            const Local = struct {
                fn forward(lhs: Tensor, rhs: Tensor) Tensor {
                    return lhs.dotGeneralWithDType(rhs, &.{-1}, &.{1}, &.{}, &.{}, .f32);
                }
            };
            var exe = try platform.compileFn(allocator, io, Local.forward, .{ lhs_t, rhs_t }, .{});
            defer exe.deinit();
            try zml.testing.expectEqualShapes(.init(.{ m, n }, .f32), exe.output_shapes[0]);

            var lhs_host: [m * k]floats.Float8E4M3FN = undefined;
            var rhs_host: [n * k]floats.Float8E4M3FN = undefined;
            for (&lhs_host, 0..) |*v, i| {
                const raw: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.5;
                v.* = .fromF32(std.math.clamp(raw, -448.0, 448.0));
            }
            for (&rhs_host, 0..) |*v, i| {
                const raw: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25;
                v.* = .fromF32(std.math.clamp(raw, -448.0, 448.0));
            }
            var expected: [m * n]f32 = undefined;
            for (0..m) |mi| {
                for (0..n) |ni| {
                    var acc: f64 = 0.0;
                    for (0..k) |ki| {
                        acc += @as(f64, lhs_host[mi * k + ki].toF32()) * @as(f64, rhs_host[ni * k + ki].toF32());
                    }
                    expected[mi * n + ni] = @floatCast(acc);
                }
            }

            var lhs_buf = try zml.Buffer.fromBytes(io, platform, lhs_t.shape(), std.mem.sliceAsBytes(&lhs_host));
            defer lhs_buf.deinit();
            var rhs_buf = try zml.Buffer.fromBytes(io, platform, rhs_t.shape(), std.mem.sliceAsBytes(&rhs_host));
            defer rhs_buf.deinit();

            var out = try exe.eval(allocator, io, .{ lhs_buf, rhs_buf });
            defer out.deinit();
            try zml.testing.expectClose(io, zml.Slice.init(.init(.{ m, n }, .f32), std.mem.sliceAsBytes(&expected)), out, .{ .absolute_tolerance = 1e-4, .relative_tolerance = 1e-4 });
        }

        // 2. BF16 x BF16 -> F32 and I8 x I8 -> I32 cross-dtype accumulation
        {
            const Local = struct {
                fn bf16ToF32(a: Tensor, b: Tensor) Tensor {
                    return a.dotGeneralWithDType(b, &.{1}, &.{1}, &.{}, &.{}, .f32);
                }
                fn i8ToI32(a: Tensor, b: Tensor) Tensor {
                    return a.dotGeneralWithDType(b, &.{1}, &.{1}, &.{}, &.{}, .i32);
                }
            };
            const m = 4;
            const k = 4;
            const n = 4;
            const a_bf16: Tensor = .init(.{ m, k }, .bf16);
            const b_bf16: Tensor = .init(.{ n, k }, .bf16);
            var exe_bf = try platform.compileFn(allocator, io, Local.bf16ToF32, .{ a_bf16, b_bf16 }, .{});
            defer exe_bf.deinit();
            try zml.testing.expectEqualShapes(.init(.{ m, n }, .f32), exe_bf.output_shapes[0]);

            var a_bf_host: [m * k]floats.BFloat16 = undefined;
            var b_bf_host: [n * k]floats.BFloat16 = undefined;
            for (&a_bf_host, 0..) |*v, i| v.* = .fromF32(@floatFromInt(@as(i32, @intCast(i)) - 5));
            for (&b_bf_host, 0..) |*v, i| v.* = .fromF32(@floatFromInt(@as(i32, @intCast(i % 5)) - 2));
            var exp_bf: [m * n]f32 = undefined;
            for (0..m) |mi| {
                for (0..n) |ni| {
                    var acc: f64 = 0.0;
                    for (0..k) |ki| acc += @as(f64, a_bf_host[mi * k + ki].toF32()) * @as(f64, b_bf_host[ni * k + ki].toF32());
                    exp_bf[mi * n + ni] = @floatCast(acc);
                }
            }
            var a_bf_buf = try zml.Buffer.fromBytes(io, platform, a_bf16.shape(), std.mem.sliceAsBytes(&a_bf_host));
            defer a_bf_buf.deinit();
            var b_bf_buf = try zml.Buffer.fromBytes(io, platform, b_bf16.shape(), std.mem.sliceAsBytes(&b_bf_host));
            defer b_bf_buf.deinit();
            var out_bf = try exe_bf.eval(allocator, io, .{ a_bf_buf, b_bf_buf });
            defer out_bf.deinit();
            try zml.testing.expectClose(io, zml.Slice.init(.init(.{ m, n }, .f32), std.mem.sliceAsBytes(&exp_bf)), out_bf, .{ .absolute_tolerance = 1e-4, .relative_tolerance = 1e-4 });

            const a_i8: Tensor = .init(.{ m, k }, .i8);
            const b_i8: Tensor = .init(.{ n, k }, .i8);
            var exe_i8 = try platform.compileFn(allocator, io, Local.i8ToI32, .{ a_i8, b_i8 }, .{});
            defer exe_i8.deinit();
            try zml.testing.expectEqualShapes(.init(.{ m, n }, .i32), exe_i8.output_shapes[0]);

            var a_i8_host: [m * k]i8 = undefined;
            var b_i8_host: [n * k]i8 = undefined;
            for (&a_i8_host, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i * 7 % 100)) - 50);
            for (&b_i8_host, 0..) |*v, i| v.* = @intCast(@as(i32, @intCast(i * 11 % 100)) - 50);
            var exp_i32: [m * n]i32 = undefined;
            for (0..m) |mi| {
                for (0..n) |ni| {
                    var acc: i32 = 0;
                    for (0..k) |ki| acc += @as(i32, a_i8_host[mi * k + ki]) * @as(i32, b_i8_host[ni * k + ki]);
                    exp_i32[mi * n + ni] = acc;
                }
            }
            var a_i8_buf = try zml.Buffer.fromBytes(io, platform, a_i8.shape(), std.mem.sliceAsBytes(&a_i8_host));
            defer a_i8_buf.deinit();
            var b_i8_buf = try zml.Buffer.fromBytes(io, platform, b_i8.shape(), std.mem.sliceAsBytes(&b_i8_host));
            defer b_i8_buf.deinit();
            var out_i32 = try exe_i8.eval(allocator, io, .{ a_i8_buf, b_i8_buf });
            defer out_i32.deinit();
            try zml.testing.expectClose(io, zml.Slice.init(.init(.{ m, n }, .i32), std.mem.sliceAsBytes(&exp_i32)), out_i32, .exact_match);
        }
    }

    test dotWithDType {
        const floats = @import("floats.zig");
        const zml = @import("core.zig");
        const allocator = std.testing.allocator;
        const io = std.testing.io;
        const platform = zml.testing.env();
        const tp = zml.testing.tpMesh();

        // 1. Batched 3D f8e4m3fn x f8e4m3fn -> f32 and bf16
        {
            const b = 2;
            const m = 4;
            const k = 8;
            const n = 8;
            const x_t: Tensor = .init(.{ .b = b, .m = m, .k = k }, .f8e4m3fn);
            const w_t: Tensor = .init(.{ .b = b, .n = n, .k = k }, .f8e4m3fn);

            const Local = struct {
                fn forwardF32(x: Tensor, w: Tensor) Tensor {
                    return x.dotWithDType(w, .k, .f32);
                }
                fn forwardBf16(x: Tensor, w: Tensor) Tensor {
                    return x.dotWithDType(w, .k, .bf16);
                }
            };

            var exe_f32 = try platform.compileFn(allocator, io, Local.forwardF32, .{ x_t, w_t }, .{});
            defer exe_f32.deinit();
            try zml.testing.expectEqualShapes(.init(.{ .b = b, .m = m, .n = n }, .f32), exe_f32.output_shapes[0]);

            var exe_bf16 = try platform.compileFn(allocator, io, Local.forwardBf16, .{ x_t, w_t }, .{});
            defer exe_bf16.deinit();
            try zml.testing.expectEqualShapes(.init(.{ .b = b, .m = m, .n = n }, .bf16), exe_bf16.output_shapes[0]);

            var x_host: [b * m * k]floats.Float8E4M3FN = undefined;
            var w_host: [b * n * k]floats.Float8E4M3FN = undefined;
            for (&x_host, 0..) |*v, i| v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(i % 11)) - 5)) * 0.5);
            for (&w_host, 0..) |*v, i| v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.25);

            var expected_f32: [b * m * n]f32 = undefined;
            var expected_bf16: [b * m * n]floats.BFloat16 = undefined;
            for (0..b) |bi| {
                for (0..m) |mi| {
                    for (0..n) |ni| {
                        var acc: f64 = 0.0;
                        for (0..k) |ki| {
                            const xv = x_host[(bi * m + mi) * k + ki].toF32();
                            const wv = w_host[(bi * n + ni) * k + ki].toF32();
                            acc += @as(f64, xv) * @as(f64, wv);
                        }
                        const f: f32 = @floatCast(acc);
                        expected_f32[(bi * m + mi) * n + ni] = f;
                        expected_bf16[(bi * m + mi) * n + ni] = .fromF32(f);
                    }
                }
            }

            var x_buf = try zml.Buffer.fromBytes(io, platform, x_t.shape(), std.mem.sliceAsBytes(&x_host));
            defer x_buf.deinit();
            var w_buf = try zml.Buffer.fromBytes(io, platform, w_t.shape(), std.mem.sliceAsBytes(&w_host));
            defer w_buf.deinit();

            var out_f32 = try exe_f32.eval(allocator, io, .{ x_buf, w_buf });
            defer out_f32.deinit();
            try zml.testing.expectClose(io, zml.Slice.init(.init(.{ b, m, n }, .f32), std.mem.sliceAsBytes(&expected_f32)), out_f32, .{ .absolute_tolerance = 1e-4, .relative_tolerance = 1e-4 });

            var out_bf16 = try exe_bf16.eval(allocator, io, .{ x_buf, w_buf });
            defer out_bf16.deinit();
            try zml.testing.expectClose(io, zml.Slice.init(.init(.{ b, m, n }, .bf16), std.mem.sliceAsBytes(&expected_bf16)), out_bf16, .{ .absolute_tolerance = 1e-2, .relative_tolerance = 1e-2 });
        }

        // 2. Multi-contracting + multi-batching axes
        {
            const b0 = 2;
            const b1 = 2;
            const m = 3;
            const k0 = 4;
            const k1 = 4;
            const n = 4; // dim(-1) >= dim(-2) for canonical TPU host layout on x, w, and output
            const x_shape = Shape.init(.{ .b0 = b0, .b1 = b1, .m = m, .k0 = k0, .k1 = k1 }, .f8e4m3fn);
            const w_shape = Shape.init(.{ .b1 = b1, .k1 = k1, .b0 = b0, .n = n, .k0 = k0 }, .f8e4m3fn);
            const x_flat_t: Tensor = .init(.{x_shape.count()}, .f8e4m3fn);
            const w_flat_t: Tensor = .init(.{w_shape.count()}, .f8e4m3fn);

            const Local = struct {
                const Outputs = struct { shaped: Tensor, flat: Tensor };
                fn forward(x_flat: Tensor, w_flat: Tensor) Outputs {
                    const x = x_flat.reshape(.{ .b0 = b0, .b1 = b1, .m = m, .k0 = k0, .k1 = k1 });
                    const w = w_flat.reshape(.{ .b1 = b1, .k1 = k1, .b0 = b0, .n = n, .k0 = k0 });
                    const res = x.dotWithDType(w, .{ .k0, .k1 }, .f32);
                    return .{ .shaped = res, .flat = res.flatten() };
                }
            };

            var exe = try platform.compileFn(allocator, io, Local.forward, .{ x_flat_t, w_flat_t }, .{});
            defer exe.deinit();
            try zml.testing.expectEqualShapes(.init(.{ .b0 = b0, .b1 = b1, .m = m, .n = n }, .f32), exe.output_shapes[0]);

            var x_host: [b0 * b1 * m * k0 * k1]floats.Float8E4M3FN = undefined;
            var w_host: [b1 * k1 * b0 * n * k0]floats.Float8E4M3FN = undefined;
            for (&x_host, 0..) |*v, i| v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.5);
            for (&w_host, 0..) |*v, i| v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.5);

            var expected: [b0 * b1 * m * n]f32 = undefined;
            for (0..b0) |b0_i| {
                for (0..b1) |b1_i| {
                    for (0..m) |mi| {
                        for (0..n) |ni| {
                            var acc: f64 = 0.0;
                            for (0..k0) |c0| {
                                for (0..k1) |c1| {
                                    const x_idx = (((b0_i * b1 + b1_i) * m + mi) * k0 + c0) * k1 + c1;
                                    const w_idx = (((b1_i * k1 + c1) * b0 + b0_i) * n + ni) * k0 + c0;
                                    acc += @as(f64, x_host[x_idx].toF32()) * @as(f64, w_host[w_idx].toF32());
                                }
                            }
                            expected[((b0_i * b1 + b1_i) * m + mi) * n + ni] = @floatCast(acc);
                        }
                    }
                }
            }

            var x_buf = try zml.Buffer.fromBytes(io, platform, x_flat_t.shape(), std.mem.sliceAsBytes(&x_host));
            defer x_buf.deinit();
            var w_buf = try zml.Buffer.fromBytes(io, platform, w_flat_t.shape(), std.mem.sliceAsBytes(&w_host));
            defer w_buf.deinit();
            var out: zml.Bufferized(Local.Outputs) = undefined;
            var runner = try exe.runner(allocator);
            defer runner.deinit(allocator);
            runner.run(io, .{ x_buf, w_buf }, .{&out}, .{ .wait = true });
            defer zml.Buffer.deinitAll(Local.Outputs, &out);
            try zml.testing.expectClose(io, zml.Slice.init(.init(.{b0 * b1 * m * n}, .f32), std.mem.sliceAsBytes(&expected)), out.flat, .{ .absolute_tolerance = 1e-4, .relative_tolerance = 1e-4 });
        }

        // 3. Shardy sharded execution across tpMesh() (n sharded and k sharded)
        {
            const m = 4;
            const k = 16;
            const n = 8;
            const x_in: Tensor = .fromShape(Shape.init(.{ .m = m, .k = k }, .f8e4m3fn).withPartitioning(tp, .{ .k = .model }));
            const w_in: Tensor = .fromShape(Shape.init(.{ .n = n, .k = k }, .f8e4m3fn).withPartitioning(tp, .{ .k = .model }));

            const Local = struct {
                fn forward(x: Tensor, w: Tensor) Tensor {
                    return x.dotWithDType(w, .k, .f32);
                }
            };

            var exe = try platform.compileFn(allocator, io, Local.forward, .{ x_in, w_in }, .{ .meshes = &.{tp} });
            defer exe.deinit();
            try zml.testing.expectEqualShapes(.init(.{ .m = m, .n = n }, .f32), exe.output_shapes[0]);

            var x_host: [m * k]floats.Float8E4M3FN = undefined;
            var w_host: [n * k]floats.Float8E4M3FN = undefined;
            for (&x_host, 0..) |*v, i| v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(i % 9)) - 4)) * 0.5);
            for (&w_host, 0..) |*v, i| v.* = .fromF32(@as(f32, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.25);

            var expected: [m * n]f32 = undefined;
            for (0..m) |mi| {
                for (0..n) |ni| {
                    var acc: f64 = 0.0;
                    for (0..k) |ki| acc += @as(f64, x_host[mi * k + ki].toF32()) * @as(f64, w_host[ni * k + ki].toF32());
                    expected[mi * n + ni] = @floatCast(acc);
                }
            }

            var x_buf = try zml.Buffer.fromSlice(io, platform, .init(x_in.shape(), std.mem.sliceAsBytes(&x_host)));
            defer x_buf.deinit();
            var w_buf = try zml.Buffer.fromSlice(io, platform, .init(w_in.shape(), std.mem.sliceAsBytes(&w_host)));
            defer w_buf.deinit();
            var out = try exe.eval(allocator, io, .{ x_buf, w_buf });
            defer out.deinit();
            try zml.testing.expectClose(io, zml.Slice.init(.init(.{ m, n }, .f32), std.mem.sliceAsBytes(&expected)), out, .{ .absolute_tolerance = 1e-4, .relative_tolerance = 1e-4 });
        }
    }

    /// Returns a Tensor containing the sigmoid function applied to each element of the input Tensor.
    pub fn sigmoid(self: Tensor) Tensor {
        const op = stablehlo.logistic(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    pub const logistic = sigmoid;

    /// Returns a Tensor containing the ReLU activation function applied to each element of the input Tensor.
    pub fn relu(self: Tensor) Tensor {
        return self.maximum(Tensor.constant(self.dtype().zero()).broad(.init(self.dims(), self.dtype())));
    }

    /// Returns a Tensor containing the leaky-ReLU activation function applied to each element of the input Tensor.
    ///
    /// LeakyReLU(x) = max(0,x) + negative_slope * min(0,x)
    /// ref: https://paperswithcode.com/method/leaky-relu
    pub fn leakyReLU(self: Tensor, negative_slope: f32) Tensor {
        const below_zero = self.scale(negative_slope).minimum(.scalar(0, self.dtype()));
        return self.relu().add(below_zero);
    }

    test leakyReLU {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const input: Tensor = .init(.{2}, .f32);
        var exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Tensor.leakyReLU,
            .{ input, 0.1 },
            platform,
            .{},
        );
        defer exe.deinit();

        var input_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input.shape(), std.mem.sliceAsBytes(&[_]f32{ -0.6884, 1.6795 }));
        defer input_buffer.deinit();

        var res = try exe.eval(std.testing.allocator, std.testing.io, .{input_buffer});
        defer res.deinit();

        const expectation: zml.Slice = .init(input.shape(), std.mem.sliceAsBytes(&[2]f32{ -0.0688, 1.6795 }));
        try zml.testing.expectClose(std.testing.io, expectation, res, .{});
    }

    /// Returns a Tensor containing the SwiGLU activation function applied to the input Tensor.
    pub fn swiglu(self: Tensor, beta: f32, w: Tensor, v: Tensor, b: Tensor, c: Tensor, tag: Shape.Tag) Tensor {
        var value_path = self.dot(w, tag);
        value_path = value_path.add(b.broad(value_path.shape()));

        const sigmoid_tensor = value_path.scale(beta).sigmoid();

        var gate_path = self.dot(v, tag);
        gate_path = gate_path.add(c.broad(gate_path.shape()));

        return value_path.mul(sigmoid_tensor).outer(gate_path);
    }

    test swiglu {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const input: Tensor = .init(.{ .d = 4 }, .f32);
        const beta = 3;
        const w: Tensor = .init(.{ .c = 3, .d = 4 }, .f32);
        const v: Tensor = .init(.{ .e = 3, .d = 4 }, .f32);
        const b: Tensor = .init(.{ .c = 3 }, .f32);
        const c: Tensor = .init(.{ .e = 3 }, .f32);

        var exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Tensor.swiglu,
            .{ input, beta, w, v, b, c, Shape.toTag(.d) },
            platform,
            .{},
        );
        defer exe.deinit();

        var input_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input.shape(), std.mem.sliceAsBytes(&[4]f32{ 1, 0, 1, 2 }));
        defer input_buffer.deinit();

        var w_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, w.shape(), std.mem.sliceAsBytes(&[3][4]f32{
            .{ 1, 0, 2, 0 },
            .{ 2, 1, 3, 3 },
            .{ 1, 1, 0, 0 },
        }));
        defer w_buffer.deinit();

        var v_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, v.shape(), std.mem.sliceAsBytes(&[3][4]f32{
            .{ 0, 0, 2, 1 },
            .{ 1, 2, 1, 3 },
            .{ 0, 0, 2, 0 },
        }));
        defer v_buffer.deinit();

        var b_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, b.shape(), std.mem.sliceAsBytes(&[3]f32{ 1, 1, 1 }));
        defer b_buffer.deinit();

        var c_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, c.shape(), std.mem.sliceAsBytes(&[3]f32{ 2, 2, 2 }));
        defer c_buffer.deinit();

        var res = try exe.eval(std.testing.allocator, std.testing.io, .{ input_buffer, w_buffer, v_buffer, b_buffer, c_buffer });
        defer res.deinit();

        const output_shape = Shape.init(.{ .c = 3, .e = 3 }, .f32);
        const expectation: zml.Slice = .init(output_shape, std.mem.sliceAsBytes(&[3][3]f32{
            .{ 23.999856, 39.99976, 15.999904 },
            .{ 72.000000, 120.000000, 48.000000 },
            .{ 11.970324, 19.950540, 7.980216 },
        }));

        try zml.testing.expectClose(std.testing.io, expectation, res, .{});
    }

    /// Returns an element-wise approximation of the error function, computed and returned in FP32.
    /// Uses the Eigen rational approximation from CHLO's FP32 erf legalization:
    /// https://github.com/openxla/stablehlo/blob/95ee4c70146864ed7d0a21dd135ccec37ece1b52/stablehlo/transforms/ChloLegalizeToStablehlo.cpp#L1038
    pub fn erf(input: Tensor) Tensor {
        const x = input.convert(.f32).clamp(.scalar(-4, .f32), .scalar(4, .f32));
        const x2 = x.mul(x);
        // Coefficients run from the highest degree to the constant term.
        const alpha = [_]f32{
            -2.72614225801306e-10,
            2.77068142495902e-08,
            -2.10102402082508e-06,
            -5.69250639462346e-05,
            -7.34990630326855e-04,
            -2.95459980854025e-03,
            -1.60960333262415e-02,
        };
        const beta = [_]f32{
            -1.45660718464996e-05,
            -2.13374055278905e-04,
            -1.68282697438203e-03,
            -7.37332916720468e-03,
            -1.42647390514189e-02,
        };
        var numerator = x2.scale(alpha[0]).addConstant(alpha[1]);
        inline for (alpha[2..]) |coefficient| {
            numerator = numerator.mul(x2).addConstant(coefficient);
        }
        var denominator = x2.scale(beta[0]).addConstant(beta[1]);
        inline for (beta[2..]) |coefficient| {
            denominator = denominator.mul(x2).addConstant(coefficient);
        }
        return x.mul(numerator).div(denominator).clamp(.scalar(-1, .f32), .scalar(1, .f32));
    }

    /// Returns an element-wise approximation of the complementary error function in FP32.
    /// Uses CHLO's Cephes-based approximation to preserve the small positive tail:
    /// https://github.com/openxla/stablehlo/blob/95ee4c70146864ed7d0a21dd135ccec37ece1b52/stablehlo/transforms/ChloLegalizeToStablehlo.cpp#L1018
    pub fn erfc(input: Tensor) Tensor {
        const x = input.convert(.f32);
        const abs_x = x.abs();
        const x2 = x.mul(x);
        const one = Tensor.scalar(1, .f32);

        // For |x| < 1, erf(x) = x T(x^2). Coefficients run from highest degree to constant.
        const t = [_]f32{
            7.853861353153693e-5,
            -8.010193625184903e-4,
            5.188327685732524e-3,
            -2.685381193529856e-2,
            1.128358514861418e-1,
            -3.761262582423300e-1,
            1.128379165726710,
        };
        var small_poly = x2.scale(t[0]).addConstant(t[1]);
        inline for (t[2..]) |coefficient| {
            small_poly = small_poly.mul(x2).addConstant(coefficient);
        }
        const small = x.mul(small_poly).negate().addConstant(1);

        // For |x| >= 1, evaluate exp(-x^2) / |x| times P(1/x^2) or R(1/x^2).
        const p = [_]f32{
            2.326819970068386e-2,
            -1.387039388740657e-1,
            3.687424674597105e-1,
            -5.824733027278666e-1,
            6.210004621745983e-1,
            -4.944515323274145e-1,
            3.404879937665872e-1,
            -2.741127028184656e-1,
            5.638259427386472e-1,
        };
        const r = [_]f32{
            -1.047766399936249e1,
            1.297719955372516e1,
            -7.495518717768503,
            2.921019019210786,
            -1.015265279202700,
            4.218463358204948e-1,
            -2.820767439740514e-1,
            5.641895067754075e-1,
        };
        const reciprocal_x2 = one.div(x2);
        var middle_poly = reciprocal_x2.scale(p[0]).addConstant(p[1]);
        inline for (p[2..]) |coefficient| {
            middle_poly = middle_poly.mul(reciprocal_x2).addConstant(coefficient);
        }
        var tail_poly = reciprocal_x2.scale(r[0]).addConstant(r[1]);
        inline for (r[2..]) |coefficient| {
            tail_poly = tail_poly.mul(reciprocal_x2).addConstant(coefficient);
        }
        const poly = abs_x.cmp(.LT, .scalar(2, .f32)).select(middle_poly, tail_poly);
        const z = x2.negate();
        const tail = z.exp().mul(one.div(abs_x)).mul(poly);
        // Match CHLO's underflow cutoff, then use erfc(-x) = 2 - erfc(x).
        const positive = z.cmp(.LT, .scalar(-88.72283905206835, .f32)).select(.scalar(0, .f32), tail);
        const large = x.cmp(.LT, .scalar(0, .f32)).select(positive.negate().addConstant(2), positive);
        return abs_x.cmp(.LT, one).select(small, large);
    }

    /// Returns a Tensor containing the Gaussian Error Linear Units (GeLU) activation function applied to each element of the input Tensor.
    ///
    /// We use an approximation of the erf function using tanh:
    ///   gelu(x) ≃ 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))
    /// see: https://paperswithcode.com/method/gelu
    pub fn gelu(x: Tensor) Tensor {
        const scaled_x_cube = x.mul(x).mul(x).scale(0.044715);
        const beta = std.math.sqrt(2.0 / std.math.pi);
        const tanh_ = x.add(scaled_x_cube).scale(beta).tanh();
        return tanh_.addConstant(1).mul(x).scale(0.5);
    }

    /// Returns a Tensor containing an approximation of the Gaussian Error Linear Units (GeLU) activation function applied to each element of the input Tensor.
    ///
    /// It's an even more crude approximation than gelu.
    pub fn quickGelu(x: Tensor) Tensor {
        return x.scale(1.702).sigmoid().mul(x);
    }

    /// Returns a Tensor containing the Sigmoid Linear Unit (SiLU) activation function applied to each element of the input Tensor.
    ///
    /// silu(x) = x σ(x)
    pub fn silu(x: Tensor) Tensor {
        return x.mul(.sigmoid(x));
    }

    /// Computes softmax along the given axis.
    /// y[i] = exp(x[i]) / ( Σ_k exp(x[k]) + bias )
    pub fn softmax(self: Tensor, axis_: anytype) Tensor {
        const a = self.axis(axis_);
        const max_val = self.max(a);
        const row_mask = max_val.cmp(.GT, .scalar(-std.math.inf(f64), self.dtype()));

        const exp_diff_max = self.sub(max_val).convert(.f32).exp();
        const res = exp_diff_max.div(exp_diff_max.sum(a)).convert(self.dtype());

        // If a row is full -inf return full 0 instead of full nan,
        // this fix attention when mask hides a full row.
        return row_mask.broad(self.shape()).select(res, .scalar(0, self.dtype()));
    }

    /// Computes softmax, but adds a bias to the sum of exponentiel.
    /// y[i] = exp(x[i]) / ( Σ_k exp(x[k]) + bias )
    pub fn softmaxBiased(self: Tensor, axis_: anytype, bias: ?Tensor) Tensor {
        const a = self.axis(axis_);

        if (bias == null) return self.softmax(axis_);
        const b = bias.?.convert(self.dtype()).broad(self.shape().setDim(a, 1));
        const max_val: Tensor = maximum(self.max(a), b);
        const exp_diff_max = self.sub(max_val).exp();
        const bias_diff_max = b.sub(max_val).exp();
        const res = exp_diff_max.div(exp_diff_max.sum(a).add(bias_diff_max));

        // The bias means that denominator won't be 0, we don't need to handle that case.
        return res;
    }

    /// Returns a Tensor containing the log of the sum of exponential over the given axis.
    pub fn logSumExp(self: Tensor, axis_: anytype) Tensor {
        const a = self.axis(axis_);
        // stabilization: shift `self` by it's max value before passing to exponent.
        const max_ = self.max(a);
        const log_sum_exp = log(sum(exp(self.sub(max_.broad(self._shape))), a));
        // restore the shift again
        return max_.add(log_sum_exp);
    }

    /// Returns a Tensor containing the sum of elements over the given axis.
    /// Output shape is the input shape with the axis_ dim set to 1.
    pub fn sum(self: Tensor, axis_: anytype) Tensor {
        const a = self.axis(axis_);
        return ops.reduce(.{self}, .{Tensor.constant(self.dtype().zero())}, &.{a}, struct {
            pub fn acc(args: ops.ReduceArgs) struct { Tensor } {
                return .{args.right.add(args.left.convert(args.right.dtype()))};
            }
        }.acc, .{})[0];
    }

    /// Returns a Tensor containing the mean of elements over the given axis.
    /// Output shape is the input shape with the axis_ dim set to 1.
    pub fn mean(self: Tensor, axis_: anytype) Tensor {
        return self.sum(axis_).divByConst(self.dim(axis_));
    }

    /// Returns a Tensor containing the cumulative sum of elements over the given axis.
    /// Output shape is the same as input shape.
    /// [0, 1, 0, 1, 0, 0, 1, 1].cumulativeSum(0) -> [0, 1, 1, 2, 2, 2, 3, 4]
    /// The last value contains the sum of all element in the array.
    pub fn cumulativeSum(self: Tensor, axis_: anytype) Tensor {
        const rk = self.rank();
        const a = self.axis(axis_);

        var window_dimensions = constants.ones_i64;
        window_dimensions[a] = self.dim(a);
        var padding: [constants.MAX_RANK][2]i64 = @splat(.{ 0, 0 });
        padding[a] = .{ self.dim(a) - 1, 0 };

        const result = ops.reduceWindow(
            1,
            .{self},
            .{.scalar(0, self.dtype())},
            .{
                .base_dilations = constants.ones_i64[0..rk],
                .window_dilations = constants.ones_i64[0..rk],
                .window_strides = constants.ones_i64[0..rk],
                .window_dimensions = window_dimensions[0..rk],
                .padding = padding[0..rk],
            },
            struct {
                fn add(values: ops.ReduceArgs) [1]Tensor {
                    return .{.add(values.left, values.right)};
                }
            }.add,
        );
        return result[0];
    }

    test cumulativeSum {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _cumsum(input: Tensor) Tensor {
                const x = input.withPartialTags(.{.n});
                const y = x.cumulativeSum(.n);
                // Check that tags are propagated
                std.debug.assert(y.shape().eqlWithTags(x.shape()));
                return y;
            }
        };

        const x: Tensor = .init(.{ 2, 5 }, .f32);

        var exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Local._cumsum,
            .{x},
            platform,
            .{},
        );
        defer exe.deinit();

        var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), @ptrCast(&[2][5]f32{ .{ 0, 1, 1, 0, 1 }, .{ 3, 1, 0, 2, 1 } }));
        defer x_buffer.deinit();

        var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
        defer res.deinit();

        try std.testing.expectEqual([2][5]f32{ .{ 0, 1, 2, 2, 3 }, .{ 3, 4, 4, 6, 7 } }, try res.getValue([2][5]f32, std.testing.io));
    }

    /// Returns a transposed Tensor computed using the given axes.
    pub fn transpose(self: Tensor, axes_: anytype) Tensor {
        const axes__ = self.axes(axes_).constSlice();
        const no_op = constants.AXES_IOTA;
        const default_perm = b: {
            var buf = constants.AXES_IOTA;
            std.mem.reverse(i64, &buf);
            break :b buf;
        };

        const permutation: []const i64 = if (axes__.len == 0)
            default_perm[constants.MAX_RANK - self.rank() ..]
        else
            toI64(axes__).constSlice();

        stdx.debug.assert(permutation.len == self.rank(), "transpose expects input tensor rank and 'axes_' length to be equal, got {f} and {any}", .{ self, permutation[0..@min(permutation.len, constants.MAX_RANK + 2)] });

        if (std.mem.eql(i64, permutation, no_op[0..self.rank()])) {
            return self;
        }

        const res_shape = self._shape.transpose(permutation);
        if (transposeIsJustAReshape(self.shape(), permutation)) {
            return self.reshape(res_shape);
        }

        const op = stablehlo.transpose(
            mlirCtx(),
            self.value(),
            mlirx.Type.rankedTensor(mlirCtx(), res_shape),
            .{ .permutation = toI64(permutation).constSlice() },
            currentLoc(),
        ).appendTo(currentBlock());
        return _result(res_shape, op.result(0));
    }

    pub fn swapAxes(self: Tensor, a: anytype, b: anytype) Tensor {
        if (self.axis(a) == self.axis(b)) return self;
        var perm: Shape.AxesArray = .empty;
        for (0..self.rank()) |i| {
            perm.appendAssumeCapacity(@intCast(i));
        }
        perm.set(self.axis(a), self.axis(b));
        perm.set(self.axis(b), self.axis(a));
        return self.transpose(perm.constSlice());
    }

    /// Returns a Tensor with the given axis unflattened.
    ///
    /// unflatten((d0, d1, axis_m, d3), 2, n) -> (d0, d1, n, d2_m, d3)
    pub fn unflatten(self: Tensor, axis_: i8, n: i64) Tensor {
        // TODO: move to torch.zig, this equivalent to `spitAxis`
        stdx.debug.assert(self.rank() < constants.MAX_RANK, "unflatten expects input tensor rank to be less than {}, got {}", .{ constants.MAX_RANK, self.rank() });

        const a = if (axis_ >= 0) self.axis(axis_) else self.axis(axis_) + 1;
        const new_dim = std.math.divExact(i64, self.dim(a), n) catch std.debug.panic("unflatten expects chosen dimension to be divisible by 'n' but {} is not divisible by {}", .{ self.dim(a), n });
        const new_shape = self._shape.set(a, n).insert(a + 1, .{ ._ = new_dim });

        const reshaped_val = stablehlo.reshape(
            mlirCtx(),
            self.value(),
            mlirx.Type.rankedTensor(mlirCtx(), new_shape),
            currentLoc(),
        ).appendTo(currentBlock());
        return _result(new_shape, reshaped_val.result(0));
    }

    /// Splits the given axis in several axes.
    /// eg: `Tensor.init(.{ .a = 10, .b = 3 }).split(.a, .{.a1 = 5, .a2 = 2});`
    /// The number of elements in the split shape must match the number of element
    /// in the target axis.
    pub fn splitAxis(self: Tensor, ax: anytype, split_shape: anytype) Tensor {
        const new_shape = self._shape.splitAxis(ax, split_shape);

        const reshaped_val = stablehlo.reshape(
            mlirCtx(),
            self.value(),
            mlirx.Type.rankedTensor(mlirCtx(), new_shape),
            currentLoc(),
        ).appendTo(currentBlock());
        return _result(new_shape, reshaped_val.result(0));
    }

    /// Merges two or more contiguous axes into one axis.
    pub fn merge(self: Tensor, merges_: anytype) Tensor {
        return self.reshape(self._shape.mergeAxes(merges_));
    }

    /// Merges two or more non-contiguous axes into one axis.
    /// Will make a transpose if needed.
    /// .{ .a, .b, .c }.mergeTranspose(.{ .a, .c }, .ac) -> .{ .b, .ac }
    pub fn mergeTranspose(self: Tensor, axes_: anytype, merged: @EnumLiteral()) Tensor {
        const cont = self.contiguous(axes_);
        return cont.reshape(cont._shape.mergeAxis(merged, axes_));
    }

    /// Transposes the input Tensor, such has the given axes end up in contiguous position.
    /// .{ .a, .b, .c, .d }.contiguous(.{ .c, .a }) -> .{ .b, .d, .c, .a }
    pub fn contiguous(self: Tensor, axes_: anytype) Tensor {
        const perm = self._shape.contiguousPerm(axes_);
        return self.transpose(perm.constSlice());
    }

    pub fn flatten(self: Tensor) Tensor {
        return self.reshape(.{self.count()});
    }

    pub const Slice = struct {
        start: i64 = 0,
        dyn_start: ?Tensor = null,
        len: i64 = to_the_end,
        end: i64 = to_the_end,
        step: i32 = 1,
        singleton: bool = false,

        /// Select the full slice
        pub const full: Slice = .{ .start = 0, .end = to_the_end, .step = 1 };

        /// Select a single element and drop the corresponding axis (to keep the axis use .{ .start = off, .len =1 })
        pub fn single(offset: i64) Slice {
            return .{ .start = offset, .end = offset + 1, .singleton = true };
        }

        /// Select a single element and drop the corresponding axis (to keep the axis use .{ .start = off, .len =1 })
        pub fn dyn(start: Tensor, len: i64) Slice {
            stdx.debug.assert(start.rank() == 0, "Slice.dyn expects scalar input, got {f}", .{start});
            return .{ .dyn_start = start, .len = len };
        }

        pub fn dynSingle(start: Tensor) Slice {
            stdx.debug.assert(start.rank() == 0, "Slice.dynSingle expects scalar input, got {f}", .{start});
            return .{ .dyn_start = start, .len = 1, .singleton = true };
        }

        pub fn absolute(s: Slice, d: i64) Slice {
            const start = if (s.start < 0) d + s.start else s.start;
            const end = if (s.singleton)
                start + 1
            else if (s.end == to_the_end)
                d
            else if (s.end < 0)
                d + s.end
            else if (s.len != to_the_end)
                start + s.len
            else
                s.end;
            const res: Slice = .{ .start = start, .end = end, .step = s.step, .singleton = s.singleton };
            stdx.debug.assert(start < end, "Slice {f} is invalid for axis of dimension {d} (resolved to {f})", .{ s, d, res });
            stdx.debug.assert(end <= d, "Slice {f} is invalid for axis of dimension {d} (resolved to {f})", .{ s, d, res });
            return res;
        }

        const to_the_end = std.math.maxInt(i64);

        pub fn format(s: Slice, writer: *std.Io.Writer) !void {
            const end = if (s.len != to_the_end) s.start +| s.len else s.end;
            if (s.dyn_start) |_| {
                if (s.singleton)
                    try writer.writeAll("[x]")
                else
                    try writer.print("[x..x+{}]", .{s.len});
            } else if (s.singleton) {
                try writer.print("[{d}]", .{s.start});
            } else if (end == to_the_end and s.step == 1) {
                try writer.print("[{d}..]", .{s.start});
            } else if (s.step == 1) {
                try writer.print("[{d}..{d}]", .{ s.start, end });
            } else {
                try writer.print("[{d}..{d}:{d}]", .{ s.start, end, s.step });
            }
        }
    };

    /// Slice a Tensor across a specific axes.
    ///
    /// Due to the nature of stablehlo, the length of the slices need to be known when compiling the IR.
    /// Examples:
    /// ```
    /// Tensor(.{.a=20,.b=30,.c=40 }).slice(.a, .{ .start = 5, .len = 11});
    /// Tensor(.{.a=20,.b=30,.c=40 }).slice(0, .single(5));
    /// ```
    pub fn slice(self: Tensor, axis_: anytype, slice_: Slice) Tensor {
        return self.slices(@as([]const ResolvedAxis, &.{self.axis(axis_)}), &.{slice_});
    }

    /// Slices a Tensor across many axes.
    ///
    /// ```
    /// Tensor(.{.a=20,.b=30,.c=40 }).slices(.{ .a, .b }, &.{ .start = 5, .end = 11}, .dyn(x) });
    /// Tensor(.{.a=20,.b=30,.c=40 }).slices(.{
    ///     .a = .{ .start = a_off, .len = 11 },
    ///     .b = .{ .start = b_off, .len = 12 },
    ///   });
    /// Tensor(.{ 20,30,40}).slices(.{ 0, 2 }, .{.dyn(a_off, .len = 20), .{ .start = 8, .len = 12 }});
    /// ```
    pub fn slices(self: Tensor, axes_: anytype, slices_: []const Slice) Tensor {
        // Note: with typed slices, the callsites are less akwards.
        if (@TypeOf(axes_) != []const ResolvedAxis) {
            const resolved_axes: []const ResolvedAxis = self._shape.parseAxes(axes_)[0].slice();
            return self.slices(resolved_axes, slices_);
        }

        const rk = self.rank();
        any_dyn: {
            for (slices_) |s| {
                if (s.dyn_start) |_| break :any_dyn;
            }
            return self.staticSlices(axes_, slices_);
        }

        const zero = scalar(0, .i64).value();
        var start_indices: [constants.MAX_RANK]*const mlir.Value = @splat(zero);
        var new_shape: Shape = self._shape;
        var to_remove: Shape.AxesArray = .empty;

        for (axes_, slices_) |a, s| {
            stdx.debug.assert(s.step == 1, "Tensor.slices doesn't support mixing strided and dynamic slices, got {f}", .{stdx.fmt.slice(slices_)});
            new_shape._dims.buffer[a] = s.len;
            start_indices[a] = if (s.dyn_start) |dyn|
                dyn.convert(.i64).value()
            else
                scalar(s.start, .i64).value();
            if (s.singleton) to_remove.appendAssumeCapacity(@intCast(a));
        }

        const op = stablehlo.dynamic_slice(
            mlirCtx(),
            self.value(),
            new_shape.dims(),
            start_indices[0..rk],
            currentLoc(),
        ).appendTo(currentBlock());

        const res = _result(new_shape, op.result(0));
        return res.reshape(new_shape.removeMany(to_remove.constSlice()));
    }

    fn staticSlices(self: Tensor, axes_: []const ResolvedAxis, slices_: []const Slice) Tensor {
        var start_indices: [constants.MAX_RANK]i64 = @splat(0);
        var strides: [constants.MAX_RANK]i64 = @splat(1);
        var limit_indices: [constants.MAX_RANK]i64 = self._shape._dims.buffer;
        var res_shape: Shape = self._shape;

        for (axes_, slices_) |a, s| {
            stdx.debug.assert(s.step > 0, "slice expects 'step' to be positive, got {} on axis {}", .{ s.step, a });
            stdx.debug.assert(s.step > 0, "slice expects 'step' to be positive, got {} on axis {}", .{ s.step, a });

            const args: Slice = s.absolute(self.dim(a));
            start_indices[a] = args.start;
            limit_indices[a] = args.end;
            strides[a] = args.step;
            res_shape = res_shape.setDim(a, std.math.divCeil(i64, args.end - args.start, args.step) catch unreachable);
        }

        const ctx = Compiler.current();
        const slice_op = stablehlo.slice(
            ctx.mlir_ctx,
            self.value(),
            start_indices[0..self.rank()],
            limit_indices[0..self.rank()],
            strides[0..self.rank()],
            mlirx.Type.rankedTensor(ctx.mlir_ctx, res_shape),
            ctx.location,
        ).appendTo(currentBlock());

        var res = _result(res_shape, slice_op.result(0));
        var to_remove: Shape.AxesArray = .empty;
        for (axes_, slices_) |a, s| {
            if (s.singleton) to_remove.appendAssumeCapacity(a);
        }
        return res.reshape(res_shape.removeMany(to_remove.constSlice()));
    }

    test slice {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const x: Tensor = .init(.{ 2, 5 }, .f32);

        var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[_]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }));
        defer x_buffer.deinit();

        // Wrap slice to hide the anytype in the signature.
        // TODO(wzk): stdx.meta.specifyFn (waiting 0.17 for SoA meta programming)
        const Local = struct {
            fn _slice1dAxis(input: Tensor, ax: i8, slice_: Tensor.Slice) Tensor {
                return input.slice(ax, slice_);
            }
        };

        inline for (.{
            .{ 0, Tensor.Slice{ .end = 1 }, [5]f32{ 0, 1, 2, 3, 4 } },
            .{ 1, Tensor.Slice{ .start = 1, .step = 2 }, [4]f32{ 1, 3, 6, 8 } },
            .{ -1, Tensor.Slice{ .start = -2 }, [4]f32{ 3, 4, 8, 9 } },
        }) |testcase| {
            const ax, const slice_, const expectation = testcase;
            var exe = try zml.module.compile(
                std.testing.allocator,
                std.testing.io,
                Local._slice1dAxis,
                .{ x, ax, slice_ },
                platform,
                .{},
            );
            defer exe.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, .{} });
            defer res.deinit();

            try std.testing.expectEqual(expectation, try res.getValue(@TypeOf(expectation), std.testing.io));
        }
    }

    test "dynamic slices" {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            fn dynSliceResolved(x: Tensor, ax: ResolvedAxis, dyn_slice: Slice) Tensor {
                return x.slice(ax, dyn_slice);
            }
        };

        inline for (.{
            .{ [10]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, Shape.init(.{10}, .f32), [2]f32{ 4, 5 }, 4, 0 },
            .{ [2][5]f32{ .{ 0, 1, 2, 3, 4 }, .{ 5, 6, 7, 8, 9 } }, Shape.init(.{ 2, 5 }, .f32), [4]f32{ 3, 4, 8, 9 }, 3, 1 },
        }) |testcase| {
            const x_data, const x_shape, const expectation, const z_value: i32, const ax = testcase;
            const x: Tensor = .fromShape(x_shape);
            const z: Tensor = .init(.{}, .i32);

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local.dynSliceResolved, .{ x, ax, .dyn(z, 2) }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&x_data));
            defer x_buffer.deinit();
            var z_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, z.shape(), std.mem.asBytes(&z_value));
            defer z_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, .{ .dyn_start = z_buffer } });
            defer res.deinit();

            try std.testing.expectEqual(expectation, try res.getValue(@TypeOf(expectation), std.testing.io));
        }
    }

    inline fn wrapIndex(self: Tensor, axis_: usize, idx: i64) i64 {
        return if (idx < 0) self.dim(axis_) + idx else idx;
    }

    /// Concatenates the input Tensors along the given axis.
    pub fn concatenate(tensors: []const Tensor, axis_: anytype) Tensor {
        if (tensors.len == 1) return tensors[0];
        const ctx = Compiler.current();
        var buffer = ctx.alloc(*const mlir.Value, tensors.len);
        std.debug.assert(tensors.len <= buffer.len);
        std.debug.assert(tensors.len > 0);
        const a = tensors[0].axis(axis_);
        // TODO(Corendos): Check that tensor axes match.

        var concatenated_dim: i64 = 0;
        for (tensors, 0..) |t, i| {
            buffer[i] = t.value();
            concatenated_dim += t.dim(a);
        }

        const res_shape = tensors[0]._shape.set(a, concatenated_dim);
        const op = stablehlo.concatenate(mlirCtx(), buffer, a, currentLoc()).appendTo(currentBlock());
        // log.debug("concatenate({}, {}, {d}) -> {d}", .{ tensors[0], tensors[1], a, res_shape });
        return _result(res_shape, op.result(0));
    }

    /// Concatenates the input Tensors along a new axis. The Tensors must have the same shape.
    /// For x, y, z of shape .{ .a = 10, .b = 11, .c = 12 }:
    /// - Tensor.stack(&.{x, y, z}, .b, .layers) -> .{ .a, .layers, .b, .c }
    /// - Tensor.stack(&.{x, y, z}, 1, .layers) -> .{ .a, .layers, .b, .c }
    /// - Tensor.stack(&.{x, y, z}, .last, .layers) -> .{ .a, .b, .c, .layers }
    pub fn stack(tensors: []const Tensor, axis_: anytype, tag: anytype) Tensor {
        const shape0 = tensors[0]._shape;
        const res_shape = shape0.insertTag(axis_, 1, tag);

        for (tensors[1..]) |tensor| {
            stdx.debug.assert(shape0.eqlWithTags(tensor._shape), "stack expects tensor shapes to match, got {f} and {f}", .{ shape0, tensor._shape });
        }

        const ctx = Compiler.current();
        var reshaped = ctx.alloc(Tensor, tensors.len);
        for (tensors, 0..) |tensor, i| {
            reshaped[i] = tensor.reshape(res_shape);
        }

        // Be careful here: we need to resolve ax before calling concatenate,
        // because we added an axis, so all
        const ax = if (@TypeOf(axis_) == @EnumLiteral() and axis_ == .last)
            shape0.rank()
        else
            shape0.axis(axis_);

        return Tensor.concatenate(reshaped, ax);
    }

    /// Repeats a Tensor several times along the given axis.
    ///
    /// * repeat1d(x, axis, 4) = concat(&.{x, x, x, x}, axis);
    /// * repeat1d([0, 1, 2, 3], 0, 2) = [0, 1, 2, 3, 0, 1, 2, 3]
    pub fn repeat1d(self: Tensor, axis_: anytype, n_rep: u63) Tensor {
        if (n_rep == 1) {
            return self;
        }

        const a = self.axis(axis_);
        const res_shape = self._shape.setDim(a, self.dim(a) * n_rep);

        const broadshape = self._shape.insert(a, .{n_rep});
        const repeat_dims = Shape.range(self.rank() + 1, self.dtype()).remove(a);

        return self.broadcast(broadshape, repeat_dims.dims()).reshape(res_shape);
    }

    /// Repeats a Tensor several times along the given axes.
    pub fn repeat(self: Tensor, n_reps: []const u63) Tensor {
        // TODO: this should support the tagged syntax: x.repeat(.{ .a = 3, .b = 2});
        stdx.debug.assert(n_reps.len == self.rank(), "repeat expects tensor rank and 'n_reps' length to be equal, got {} and {}", .{ self.rank(), n_reps.len });

        var res = self;
        for (n_reps, 0..) |n_rep, a| {
            if (n_rep == 1) continue;

            res = res.repeat1d(a, n_rep);
        }
        return res;
    }

    test repeat1d {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            fn repeat1d(x: Tensor, axis_: u3, n_reps: u32) Tensor {
                return x.repeat1d(axis_, n_reps);
            }
        };

        inline for (.{
            .{ [3]u8{ 1, 2, 3 }, Shape.init(.{3}, .u8), [6]u8{ 1, 2, 3, 1, 2, 3 }, 0, 2 },
            .{ [2][3]u8{ .{ 1, 2, 3 }, .{ 4, 5, 6 } }, Shape.init(.{ 2, 3 }, .u8), [2][6]u8{ .{ 1, 2, 3, 1, 2, 3 }, .{ 4, 5, 6, 4, 5, 6 } }, 1, 2 },
        }) |testcase| {
            const input_data, const shape_, const expectation, const ax, const reps = testcase;
            const input: Tensor = .fromShape(shape_);

            var exe = try zml.module.compile(
                std.testing.allocator,
                std.testing.io,
                Local.repeat1d,
                .{ input, ax, reps },
                platform,
                .{},
            );
            defer exe.deinit();

            var input_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input.shape(), std.mem.sliceAsBytes(&input_data));
            defer input_buffer.deinit();

            var output = try exe.eval(std.testing.allocator, std.testing.io, .{input_buffer});
            defer output.deinit();
            try std.testing.expectEqual(expectation, try output.getValue(@TypeOf(expectation), std.testing.io));
        }
    }

    /// Repeats in line each value along the given axis.
    ///
    /// * stutter1d([0, 1, 2, 3], -1, 2) = [0, 0, 1, 1, 2, 2, 3, 3]
    /// This is equivalent to repeat(ax+1) unless ax is the last axis.
    pub fn stutter1d(self: Tensor, axis_: i8, n_rep: u32) Tensor {
        stdx.debug.assert(n_rep > 0, "stutter1d expects a positive repeat count, got {}", .{n_rep});
        const a = self.axis(axis_);
        const broadshape = self._shape.insert(a + 1, .{n_rep});
        const res_shape = self._shape.setDim(a, self.dim(a) * @as(i64, n_rep));

        const stutter_dims = Shape.range(self.rank() + 1, self.dtype()).remove(a + 1);
        return self.broadcast(broadshape, stutter_dims.dims()).reshape(res_shape);
    }

    /// Repeats in line each value along the given axes.
    pub fn stutter(self: Tensor, n_reps: []const u32) Tensor {
        // TODO: this should support the tagged syntax: x.repeat(.{ .a = 3, .b = 2});
        stdx.debug.assert(n_reps.len == self.rank(), "stutter expects tensor rank and 'n_reps' length to be equal, got {} and {}", .{ self.rank(), n_reps.len });

        var res = self;
        for (n_reps, 0..) |n_rep, a| {
            if (n_rep == 1) continue;
            res = res.stutter1d(@intCast(a), n_rep);
        }
        return res;
    }

    test stutter1d {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            fn stutter1d(x: Tensor, axis_: u3, n_reps: u32) Tensor {
                return x.stutter1d(axis_, n_reps);
            }
        };

        inline for (.{
            .{ [3]u8{ 1, 2, 3 }, Shape.init(.{3}, .u8), [6]u8{ 1, 1, 2, 2, 3, 3 }, 0, 2 },
            .{ [2][3]u8{ .{ 1, 2, 3 }, .{ 4, 5, 6 } }, Shape.init(.{ 2, 3 }, .u8), [2][6]u8{ .{ 1, 1, 2, 2, 3, 3 }, .{ 4, 4, 5, 5, 6, 6 } }, 1, 2 },
            .{ [2][3]u8{ .{ 1, 2, 3 }, .{ 4, 5, 6 } }, Shape.init(.{ 2, 3 }, .u8), [2][6]u8{ .{ 1, 2, 3, 1, 2, 3 }, .{ 4, 5, 6, 4, 5, 6 } }, 0, 2 },
        }) |testcase| {
            const input_data, const shape_, const expectation, const ax, const reps = testcase;
            const input: Tensor = .fromShape(shape_);

            var exe = try zml.module.compile(
                std.testing.allocator,
                std.testing.io,
                Local.stutter1d,
                .{ input, ax, reps },
                platform,
                .{},
            );
            defer exe.deinit();

            var input_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, input.shape(), std.mem.sliceAsBytes(&input_data));
            defer input_buffer.deinit();

            var output = try exe.eval(std.testing.allocator, std.testing.io, .{input_buffer});
            defer output.deinit();
            try std.testing.expectEqual(expectation, try output.getValue(@TypeOf(expectation), std.testing.io));
        }
    }

    /// Returns a Tensor containing the element-wise negation of the input Tensor.
    pub fn negate(self: Tensor) Tensor {
        const negate_op = stablehlo.negate(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, negate_op.result(0));
    }

    /// Returns a Tensor containing the element-wise cosine of the input Tensor.
    pub fn cos(self: Tensor) Tensor {
        const cosine_op = stablehlo.cosine(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, cosine_op.result(0));
    }

    /// Returns a Tensor containing the element-wise sine of the input Tensor.
    pub fn sin(self: Tensor) Tensor {
        const sine_op = stablehlo.sine(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, sine_op.result(0));
    }

    /// Returns a Tensor containing the element-wise exponential operation of the input Tensor.
    pub fn exp(self: Tensor) Tensor {
        const op = stablehlo.exponential(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor containing the element-wise logarithm operation of the input Tensor.
    pub fn log(self: Tensor) Tensor {
        const op = stablehlo.log(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor containing the element-wise square-root of the input Tensor.
    pub fn sqrt(self: Tensor) Tensor {
        const sqrt_op = stablehlo.sqrt(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, sqrt_op.result(0));
    }

    /// Returns a Tensor containing the element-wise reverse square-root of the input Tensor.
    pub fn rsqrt(self: Tensor) Tensor {
        const rsqrt_op = stablehlo.rsqrt(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, rsqrt_op.result(0));
    }

    /// Returns a Tensor containing the element-wise hyperbolic tangent of the input Tensor.
    pub fn tanh(self: Tensor) Tensor {
        const tanh_op = stablehlo.tanh(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, tanh_op.result(0));
    }

    /// Returns a Tensor containing the element-wise exponential minus one operation of the input Tensor.
    pub fn exponentialMinusOne(self: Tensor) Tensor {
        const expm1_op = stablehlo.exponential_minus_one(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, expm1_op.result(0));
    }

    pub const ArangeArgs = struct {
        start: i64 = 0,
        end: i64,
        step: i64 = 1,
    };

    /// Returns a Tensor containing evenly spaced values within a given interval.
    pub fn arange(args: ArangeArgs, dt: DataType) Tensor {
        stdx.debug.assert(args.start <= args.end, "arange expects 'args.start' to be less than 'args.end', got {} and {}", .{ args.start, args.end });
        stdx.debug.assert(args.step > 0, "arange expects 'args.step' to be positive, got {}", .{args.step});

        const n_steps = std.math.divCeil(i64, args.end - args.start, args.step) catch unreachable;
        const sh = Shape.init(.{n_steps}, dt);
        var op = stablehlo.iota(
            mlirCtx(),
            0,
            mlirx.Type.rankedTensor(mlirCtx(), sh),
            currentLoc(),
        ).appendTo(currentBlock());
        var res = _result(sh, op.result(0));

        if (args.step != 1) {
            res = res.scale(args.step);
        }

        if (args.start != 0) {
            res = res.addConstant(args.start);
        }

        return res;
    }

    test arange {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Tensor.arange,
            .{ .{ .start = 2, .end = 26, .step = 4 }, .u32 },
            platform,
            .{},
        );
        defer exe.deinit();

        var output = try exe.eval(std.testing.allocator, std.testing.io, {});
        defer output.deinit();

        try zml.testing.expectClose(
            std.testing.io,
            zml.Slice.initConst(.init(.{6}, .u32), @ptrCast(&[_]u32{ 2, 6, 10, 14, 18, 22 })),
            output,
            .exact_match,
        );
    }

    /// Returns a Tensor containing values in increasing order starting from 0 along the given axis.
    ///
    /// The output dtype will be `.i32`, unless the given axis has a too big dimension, in that case we use `.i64`.
    /// In most program this shouldn't matter, because typically this will be used in a comparison,
    /// or explicitly converted by the user to do floating point arithmetic.
    pub fn iota(sh: Shape, axis_: anytype) Tensor {
        const a = sh.axis(axis_);
        const dt: DataType = if (sh.dim(a) <= std.math.maxInt(i32)) .i32 else .i64;
        const res_shape = sh.withDtype(dt);

        var op = stablehlo.iota(
            mlirCtx(),
            a,
            mlirx.Type.rankedTensor(mlirCtx(), res_shape),
            currentLoc(),
        ).appendTo(currentBlock());
        return _resultPropagateSharding(res_shape, op.result(0));
    }

    pub const LinspaceArgs = struct {
        start: f64,
        end: f64,
        steps: i64,
    };

    /// Returns a Tensor containing 'args.steps' values evenly spaced from 'args.start' to 'args.end', inclusive.
    pub fn linspace(args: LinspaceArgs, dt: DataType) Tensor {
        stdx.debug.assert(args.start < args.end, "linspace expects 'args.start' to be less than 'args.end', got {} and {}", .{ args.start, args.end });
        stdx.debug.assert(args.steps > 0, "linspace expects 'args.steps' to be positive, got {}", .{args.steps});
        stdx.debug.assert(dt.isFloat(), "linspace expects type to be a float, got {} (hint: use arange instead)", .{dt});

        const sh = Shape.init(.{args.steps}, dt);
        var iota_op = stablehlo.iota(
            mlirCtx(),
            0,
            mlirx.Type.rankedTensor(mlirCtx(), sh),
            currentLoc(),
        ).appendTo(currentBlock());
        var res = _result(sh, iota_op.result(0));

        if (args.steps != 1) {
            res = res.scale(args.steps);
        }

        if (args.start != 0) {
            res = res.addConstant(args.start);
        }

        return res;
    }

    /// Returns a 0-rank Tensor with the given value.
    pub fn scalar(val: anytype, dt: DataType) Tensor {
        const data = DataType.Value.init(dt, val);
        switch (dt.class()) {
            .float => stdx.debug.assert(!std.math.isNan(val), "scalar(NaN) is probably due to compiling a model with an uninitialized field", .{}),
            else => {},
        }
        return Tensor.constant(data);
    }

    test scalar {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _fwd() [6]Tensor {
                var res: [6]Tensor = undefined;
                const dtypes = .{ .bool, .u8, .i32, .f32, .bf16, .u64 };
                inline for (0..6) |i| res[i] = scalar(0, dtypes[i]);
                return res;
            }
        };

        var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._fwd, .{}, platform, .{});
        defer exe.deinit();
    }

    /// Returns a constant Tensor with the given value.
    pub fn constant(val: DataType.Value) Tensor {
        const op = stablehlo.constant(
            mlirCtx(),
            &.{},
            mlirx.Type.fromDType(mlirCtx(), val.dtype()),
            val.asBytes(),
            currentLoc(),
        ).appendTo(currentBlock());
        return _result(.init(&.{}, val.dtype()), op.result(0));
    }

    pub fn zeroes(sh: Shape) Tensor {
        const result = Tensor.constant(sh.dtype().zero()).broad(sh);
        return _resultPropagateSharding(sh, result.value());
    }

    pub fn uninitialized(sh: Shape) Tensor {
        const ctx = Compiler.current();
        const buffer_type = mlir.Type.memRef(
            mlirx.Type.fromDType(ctx.mlir_ctx, sh.dtype()),
            sh.dims(),
            null,
            null,
        );
        const buffer = stablehlo.createBuffer(ctx.mlir_ctx, buffer_type, ctx.location)
            .appendTo(currentBlock());
        const tensor = stablehlo.unpin(ctx.mlir_ctx, buffer.result(0), ctx.location)
            .appendTo(currentBlock());
        return _resultPropagateSharding(sh, tensor.result(0));
    }

    /// Embeds a buffer with concrete values into an Mlir program.
    pub fn constantTensor(sh: Shape, bytes_: []const u8) Tensor {
        const elem_type = mlirx.Type.fromDType(mlirCtx(), sh.dtype());
        //const elem_type = mlirx.denseElementAttrType(val.dtype()) orelse std.debug.panic("constantTensor expects a dtype that can be serialized to MLIR, like f32 or i32, got {f}", .{val.shape()});
        const constant_op = stablehlo.constant(mlirCtx(), sh.dims(), elem_type, bytes_, currentLoc()).appendTo(currentBlock());
        return _resultPropagateSharding(sh, constant_op.result(0));
    }

    /// Returns a Tensor containing the result of the outer product between the input Tensors.
    pub fn outer(self: Tensor, other: Tensor) Tensor {
        if (self.rank() + other.rank() == 1) {
            return self.mul(other);
        }

        const res_shape = self.shape().outer(other.shape());
        return self.broad(res_shape).mul(other.broad(res_shape));
    }

    /// Given a tensor and a shape of the same rank,
    /// will "broadcast" the given axes, so that `self` has the given shape.
    /// This happens by virtually repeating the data several time along each give axes.
    /// Note: most of the time the optimizer will make it so that the broadcast doesn't trigger a copy.
    /// Note: the tags of the return tensor will be from the `output_shape`.
    /// This means if you use and un-tagged broadcast on a tagged tensor,
    /// you will lose the tags.
    /// To avoid use favorise `.broad(shape)` when working with tagged tensors.
    pub fn broadcast(self: Tensor, output_shape: Shape, axes_: []const i64) Tensor {
        stdx.debug.assert(axes_.len == self.rank(), "broadcast expects axes_ to map all axes from self to axes of the output shape, got broadcast({f}, {f}, {any})", .{ self, output_shape, axes_ });
        for (0.., axes_) |self_ax, other_ax| {
            const d = self.dim(self_ax);
            stdx.debug.assert(d == 1 or d == output_shape.dim(other_ax), "broadcast expects shape axes to either be 1-sized or to match the target size. got broadcast({f}, {f}, {any}), error on self axis {d} mapping to other axis {d}", .{ self, output_shape, axes_, self_ax, other_ax });
        }

        const res_shape = output_shape.withDtype(self.dtype());
        if (std.mem.eql(i64, self.dims(), output_shape.dims())) {
            // No broadcast needed. We don't emit a new stablehlo value
            // but we propagate output_shape tags.
            return _result(res_shape, self.value());
        }
        const result_type = mlirx.Type.rankedTensor(mlirCtx(), res_shape);
        const broadcast_op = stablehlo.broadcast_in_dim(mlirCtx(), self.value(), axes_, result_type, currentLoc()).appendTo(currentBlock());
        return _result(res_shape, broadcast_op.result(0));
    }

    /// Broadcasts a Tensor to the given shape, adding axes at the beginning.
    pub fn broadcastLeft(self: Tensor, output_shape: Shape) Tensor {
        stdx.debug.assert(self.rank() <= output_shape.rank(), "broadcastLeft expects tensor rank to be less than output tensor rank, got {d} and {d}", .{ self.rank(), output_shape.rank() });

        const a = output_shape.rank() - self.rank();
        if (self.rank() == output_shape.rank() and std.mem.eql(i64, self.dims(), output_shape.dims())) {
            return self;
        }

        return self.broadcast(output_shape, Shape.range(output_shape.rank(), output_shape.dtype()).dims()[a..]);
    }

    /// Broadcasts a Tensor to the given shape, adding axes at the end.
    pub fn broadcastRight(self: Tensor, output_shape: Shape) Tensor {
        stdx.debug.assert(self.rank() <= output_shape.rank(), "broadcastRight expects tensor rank to be less than output tensor rank, got {d} and {d}", .{ self.rank(), output_shape.rank() });

        if (self.rank() == output_shape.rank() and self._shape.eql(output_shape)) {
            return self;
        }

        return self.broadcast(output_shape, Shape.range(self.rank(), output_shape.dtype()).dims());
    }

    /// Broadcasts a Tensor to the given shape, extending dimensions if needed.
    pub fn broad(self: Tensor, other: Shape) Tensor {
        // TODO: broad is too restrictive because sometime you only want to specify one specific axis
        // Note: if you code below, make sure to update Shape.canBroadcastTo.
        stdx.debug.assert(self._shape.canBroadcastTo(other), "Can't broadcast {f} to {f}", .{ self, other });

        // Already the right shape
        if (std.mem.eql(i64, self.dims(), other.dims())) return self;

        if (ops.LoweringCompatibility.preserveIntegerScalarBroadcast(self, other)) |rewritten| return rewritten;

        // Non ambiguous broadcasting
        // TODO: broad is error prone because of this:
        // it will happily broadcast .{ .a = 10, .b = 1 } to .{ .b = 10, .a = 5 }
        if (self._shape.rank() == 0 or self._shape.rank() == other.rank()) {
            return self.broadcast(other, constants.AXES_IOTA[0..self.rank()]);
        }

        // check that each axis of self maps to an axis of other
        var axes_: stdx.BoundedArray(i64, constants.MAX_RANK) = .empty;
        for (self._shape.tags()) |t| {
            axes_.appendAssumeCapacity(@intCast(other.axis(t)));
        }
        return self.broadcast(other, axes_.constSlice());
    }

    pub fn optimizationBarrier(self: Tensor) Tensor {
        const ctx = Compiler.current();

        const op = stablehlo.optimizationBarrier(
            ctx.mlir_ctx,
            &.{self.value()},
            &.{self.value().type_()},
            ctx.location,
        ).appendTo(ctx.currentScope().block);

        return _result(self.shape(), op.result(0));
    }

    /// Reshapes the input Tensor with the given shape.
    pub fn reshape(self: Tensor, output_shape_: anytype) Tensor {
        const output_shape = self._shape.reshape(output_shape_);
        const tensor_type = mlirx.Type.rankedTensor(mlirCtx(), output_shape);
        const reshape_value = stablehlo.reshape(mlirCtx(), self.value(), tensor_type, currentLoc()).appendTo(currentBlock());
        return _result(output_shape, reshape_value.result(0));
    }

    /// Converts the given 1 element Tensor into a 0-rank Tensor.
    pub fn asScalar(self: Tensor) Tensor {
        stdx.debug.assert(self.count() == 1, "Tensor.asScalar expects an input with exactly 1-element got {f}", .{self});
        return if (self.rank() == 0) self else self.reshape(.{});
    }

    pub const Pad = struct {
        low: i64 = 0,
        high: i64 = 0,
        interior: i64 = 0,
    };

    /// Pads the input Tensor with the given values.
    /// Usage: x.pad(0, .{ .a = .{ .low = 1, .high = 1 }});
    pub fn pad(self: Tensor, padding_value: anytype, paddings: anytype) Tensor {
        const _paddings = self.shape().parseAxesOptions(Pad, paddings, .{});

        const ZEROS: [constants.MAX_RANK]i64 = @splat(0);
        var low = ZEROS;
        var high = ZEROS;
        var interior = ZEROS;

        var res_shape = self._shape;
        for (_paddings.constSlice(), 0..) |padding, i| {
            low[i] = padding.low;
            high[i] = padding.high;
            interior[i] = padding.interior;

            var d: i64 = self.dim(i);
            d += low[i] + (@max(d - 1, 0) * interior[i]) + high[i];
            res_shape._dims.set(i, d);
        }

        const rk = self.rank();
        const pad_op = stablehlo.pad(
            mlirCtx(),
            self.value(),
            Tensor.scalar(padding_value, self.dtype()).value(),
            .{ .low = low[0..rk], .high = high[0..rk], .interior = interior[0..rk] },
            currentLoc(),
        ).appendTo(currentBlock());

        return _result(res_shape, pad_op.result(0));
    }

    /// Inserts 1-dim axes at the given position, with the given tags.
    /// `.{.a = 5, .b = 4}.insert(.b, .{ .c, .d }) -> .{ .a = 5, .c = 1, .d = 1, .b = 4 }`
    pub fn insertAxes(self: Tensor, axis_: anytype, tags: anytype) Tensor {
        const tags_ = Shape.parseTags(tags);
        const ax = if (@TypeOf(axis_) == @EnumLiteral() and axis_ == .last)
            self.rank()
        else
            self.axis(axis_);

        var res_shape = self._shape;
        const ones: [constants.MAX_RANK]i64 = @splat(1);
        res_shape._dims.insertSlice(ax, ones[0..tags_.len]) catch unreachable;
        res_shape._tags.insertSlice(ax, tags_) catch unreachable;

        return self.reshape(res_shape);
    }

    /// Appends a 1-dim axis, with the given tag.
    pub fn appendAxes(self: Tensor, t: anytype) Tensor {
        // stdx.debug.assert(self.rank() < Tensor.MAX_RANK - t.len, "appendAxis expects tensor rank to be small enough in order to extend it, got {} and {} (max is {})", .{ self.rank(), t.len, Tensor.MAX_RANK });

        return self.insertAxes(.last, t);
    }

    /// Drops a 1-dim axis at the given index
    pub fn squeeze(self: Tensor, axis_: anytype) Tensor {
        const a = self.axis(axis_);
        stdx.debug.assert(self.dim(a) == 1, "squeeze expects axis to be squeezed to have a dimension of 1, got {}", .{self.dim(a)});

        const new_shape = self._shape.remove(a);
        // log.debug("squeeze({}, {d}={d}) -> ({})", .{ self, axis, a, new_shape });

        return _result(new_shape, self.reshape(new_shape).value());
    }

    /// Returns a Tensor with the given axes reversed.
    pub fn reverse(self: Tensor, axes_: anytype) Tensor {
        const actual_axes = self._shape.axes(axes_);

        const reverse_op = stablehlo.reverse(mlirCtx(), self.value(), toI64(actual_axes.constSlice()).constSlice(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, reverse_op.result(0));
    }

    pub const GatherOpts = ops.GatherOpts;

    /// `gather` extracts slices from the given tensor at the specified offsets.
    /// example: `values.gather(.{ .a = idx }, .{})`
    ///
    /// * indices is a named list of integer tensors: eg `.{ .a = idx }`.
    /// Each names specify a gathering axis, it must refer to an axis of self,
    /// and the corresponding idx Tensor must contains valid indices into axis .a.
    /// All indices must have the same shape or broadcast to the same shape.
    ///
    /// * result is a tensor whose shape is similar to the input shape
    /// where the gathered axes have been replaced by axes from 'indices'.
    ///
    /// Some example input for the base case where we work on one axis:
    /// - gather(f:[a], .{ .a = idx:[n]})[n] == f[idx[n]]
    /// - gather(f:[a, b], .a, idx:[n])[n, b] == f[idx[n], b]
    /// - gather(f:[a,b,c], .{.b = idx:[n,m]})[a, n, m, c] == f[a, idx[n, m], c]
    ///
    /// If an axis in common between `self` and `indices`,
    /// it is treated as a "batching" axis, meaning that semantically
    /// the operator is doing a gather one time per dimension of this axis:
    /// - gather(f: [a,b,c], .{.b=idx: [a,n]})[a, n] == f[a, idx[a, n]]
    ///
    /// It's possible to pass several indices:
    /// - gather(f: [a,b,c], .{.b=idx_b[n], .c=idx_c[n]})[a, n] == f[a, idx_b[n], idx_c[n]]
    /// - gather(f: [a,b,c,d], .{.b=idx_b[a,n], .c=idx_c[a, n]})[a, n, d] == f[a, idx_b[a, n], idx_c[a, n], d]
    ///
    /// If `self` isn't tagged, you can use `gather_` to specify gathered axis by their position but batching won't be available.
    ///
    /// For performance it's better to have batching and gathering axes of `self` be the first one,
    /// so that gather can
    pub fn gather(self: Tensor, _indices: anytype, opts: GatherOpts) Tensor {
        const idx_per_axis, const idx_tags = Shape.parseStruct(Tensor, _indices);
        var idx_axes: Shape.AxesArray = .empty;
        for (idx_tags.slice()) |t| {
            idx_axes.appendAssumeCapacity(self.axis(t));
        }

        // TODO: sort indices following self.shape instead of asking the user to do it.
        return ops.gather(self, idx_axes.slice(), idx_per_axis.slice(), opts);
    }

    test gather {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _idx(idx_shape: anytype) Tensor {
                return Tensor.constant(.{ .i32 = 0 }).broad(Shape.init(idx_shape, .i64));
            }
        };

        const idx = Local._idx;

        {
            // Only test shapes
            var comp: zml.Compiler = .init(std.testing.allocator, std.testing.io, platform, .{});
            defer comp.deinit();
            comp.activate();
            defer comp.deactivate();

            const block = mlir.Block.init(&.{}, &.{});
            const scope = comp.pushBlock(block);
            defer scope.pop();

            inline for (.{
                .{ .{ .a = 10 }, .{ .a = idx(.{}) }, .{} },
                .{ .{ .a = 10 }, .{ .a = idx(.{ .n = 8 }) }, .{ .n = 8 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{}) }, .{ .b = 20 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{ .n = 8 }) }, .{ .n = 8, .b = 20 } },
                // .{ .{ .a = 10, .b = 20 }, 0, idx(.{ .n = 8 }), .{ .n = 8, .b = 20 } },
                // Favor val shape, instead of indices shape.
                .{ .{ .a = 10, .b = 20 }, .{ .b = idx(.{ .n = 8 }) }, .{ .a = 10, .n = 8 } },
                .{ .{ .a = 10, .b = 20, .c = 30 }, .{ .b = idx(.{ .n = 8 }) }, .{ .a = 10, .n = 8, .c = 30 } },
                // batching axes are implicits.
                .{ .{ .a = 10, .b = 20 }, .{ .b = idx(.{ .a = 10 }) }, .{ .a = 10 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{ .b = 20 }) }, .{ .b = 20 } },
                .{ .{ .a = 10, .b = 20 }, .{ .b = idx(.{ .a = 10, .n = 8 }) }, .{ .a = 10, .n = 8 } },
                // stablehlo.gather is biased toward indices shape (like gatherSlice).
                // This make it awkward to use when you have both batching dimension and new indices dimensions.
                // For now we reject those, and let user explicitly transpose self or indices if needed.
                // .{ .{ .a = 10, .b = 20 }, .{.b = idx(.{ .n = 8, .a = 10 })}, .{ .a = 10, .n = 8 } },
                // Also handle tuples
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{ .n = 8 }), .b = idx(.{ .n = 8 }) }, .{ .n = 8 } },
            }) |testcase| {
                const x_shape, const indices, const res_shape = testcase;
                const x = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(x_shape, .i64));
                const y = gather(x, indices, .{});
                try zml.testing.expectEqualShapes(Shape.init(res_shape, .f16), y.shape());
                try std.testing.expect(y.value().owner().verify());
            }

            inline for (.{
                .{ .{ 10, 20 }, &[_]u3{ 0, 1 }, &[_]Tensor{ idx(.{8}), idx(.{8}) }, .{8} },
            }) |testcase| {
                const x_shape, const idx_axes, const idx_per_axis, const res_shape = testcase;
                const x = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(x_shape, .i64));
                const y = ops.gather(x, idx_axes, idx_per_axis, .{});
                try zml.testing.expectEqualShapes(Shape.init(res_shape, .f16), y.shape());
                try std.testing.expect(y.value().owner().verify());
            }
        }
    }

    /// Gathers slices along the given axes with runtime indices.
    /// * slice_shape represents the shape of the slices to extract,
    ///   it must be smaller than original shape.
    ///   It must use a subset of self axes.
    ///   If slice_shape is **not** tagged, then it must have the same rank than self.
    /// * `indices` represents a set of coordinates.
    ///   The coordinates are read from the `.coord` axis, or last axis if `.coord` is not found.
    ///   The coordinate axis must have `slice_shape.rank()` dims.
    ///   The coordinates represent the "top-left" corner of the slice to extract.
    /// * the output tensor starts with axes from `indices`.
    /// * if the input tensor has tagged axes, matching `indices` axes,
    ///    they will be considered "batching" axes.
    ///
    /// Sample input/output shapes:
    /// * gatherSlices([A, B, C, D], .{.b=B', .c=C'}, [N, 2]) -> [N, A, B', C', D]
    /// * gatherSlices(x(a,b,c,d), .{.b=B', .c=C'}, g(n,m)) = z(n, a, b', c', d) = x(a, g(n, 0) + b', g(n, 1) + c', d)
    ///
    /// Note: the axis order of the result is different from gatherValues.
    /// This is because gatherSlices, favorizes contiguous copy of the extracted slices,
    /// while gatherValues, always copy values one by one, and as such don't have the same issues.
    /// In our example the contiguous dimension .d is not sliced
    /// and gatherSlices can copy data by group of C'*D elements.
    pub fn gatherSlices(self: Tensor, slice_shape_: anytype, indices: Tensor, opts: GatherOpts) Tensor {
        const slice_shape = if (@TypeOf(slice_shape_) == Shape) slice_shape_ else Shape.init(slice_shape_, .i32);
        // scoped_log.debug("gatherSlice({}, {f}, {})", .{ self, slice_shape, indices });

        const tagged_api = slice_shape.isFullyTagged();
        if (tagged_api) {
            for (slice_shape.tags()) |t| {
                stdx.debug.assert(self._shape.hasTag(t) != null, "gatherSlices expects `slices_shape` to only use tags from `self`. But {s} wasn't found in {f}", .{ t, self });
            }
        } else {
            // For untagged api, we require all slices to be specified.
            // Note: we could relax this and right align the slice.
            stdx.debug.assert(slice_shape.rank() == self.rank(), "gatherSlices expects `slice_shape.rank()` to match `self.rank()`. Got: gatherSlices({f}, slice={f}). To avoid specifying all axes in `slice_shape`, you can use tags.", .{ self, slice_shape });
        }

        const index_coord_axis = indices._shape.hasTag(.coord) orelse indices._shape.axis(-1);
        stdx.debug.assert(indices.dim(index_coord_axis) == slice_shape.rank(), "gatherSlices({f}, slice={f}, indices) expects 'indices' to be a tensor [..., {}], got {f}", .{ self, slice_shape, slice_shape.rank(), indices });

        // Compute result shape
        var res_shape = indices._shape.remove(index_coord_axis).withDtype(self.dtype());
        var slice_dims = self._shape._dims;
        var self_batch_axes: stdx.BoundedArray(i64, constants.MAX_RANK) = .empty;
        var indices_batch_axes: stdx.BoundedArray(i64, constants.MAX_RANK) = .empty;
        var start_index_map: stdx.BoundedArray(i64, constants.MAX_RANK) = .empty;
        var self_offset_axes: stdx.BoundedArray(i64, constants.MAX_RANK) = .empty;
        for (self._shape.tags(), 0..self.rank()) |t, self_ax| {
            const maybe_slice_ax: ?u3 = if (tagged_api) slice_shape.hasTag(t) else @intCast(self_ax);

            if (tagged_api and indices._shape.hasTag(t) != null) {
                // tag is both in self and indices -> it's a batching dim
                // Note: tags are required for batching.
                self_batch_axes.appendAssumeCapacity(@intCast(self_ax));
                indices_batch_axes.appendAssumeCapacity(indices._shape.axis(t));
                slice_dims.set(self_ax, 1);
                stdx.debug.assert(slice_shape.hasTag(t) == null, "gatherSlices expect axes to be either batches or slices axes. Axis {s} has been found both in `slices={f}` and `indices={f}`", .{ t, slice_shape, indices });
            } else if (maybe_slice_ax) |slice_ax| {
                // Specified axes contains the start offset of the slices,
                // and are collected in `start_index_map`.
                const slice_dim = slice_shape.dim(slice_ax);
                stdx.debug.assert(slice_dim <= self._shape.dim(self_ax), "gatherSlices expects `slice_shape` to be smaller than `self.shape()`. On axis {s}, got {f} > {f}.", .{ t, slice_shape, self._shape });
                slice_dims.set(self_ax, slice_dim);
                res_shape = res_shape.appendDim(slice_dim, t);
                start_index_map.appendAssumeCapacity(@intCast(self_ax));
                self_offset_axes.appendAssumeCapacity(res_shape.rank() - 1);
            } else {
                // non-batching, non-indexed axes
                res_shape = res_shape.appendDim(self.dim(self_ax), t);
                self_offset_axes.appendAssumeCapacity(res_shape.rank() - 1);
            }
        }

        const gather_op = stablehlo.gather(
            mlirCtx(),
            self.value(),
            indices.value(),
            slice_dims.constSlice(),
            .{
                .offset_dims = self_offset_axes.constSlice(),
                .collapsed_slice_dims = &.{},
                .operand_batching_dims = self_batch_axes.constSlice(),
                .start_indices_batching_dims = indices_batch_axes.constSlice(),
                .start_index_map = start_index_map.constSlice(),
                .index_vector_dim = index_coord_axis,
                .indices_are_sorted = opts.indices_are_sorted,
            },
            currentLoc(),
        ).appendTo(currentBlock());
        return _result(res_shape, gather_op.result(0));
    }

    test gatherSlices {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _gatherSlices(self: Tensor, slice_shape: Shape, indices: Tensor, opts: GatherOpts) Tensor {
                return self.gatherSlices(slice_shape, indices, opts);
            }
        };

        {
            // Only test shapes
            var comp: zml.Compiler = .init(std.testing.allocator, std.testing.io, platform, .{});
            defer comp.deinit();
            comp.activate();
            defer comp.deactivate();

            const block = mlir.Block.init(&.{}, &.{});
            const scope = comp.pushBlock(block);
            defer scope.pop();

            inline for (.{
                .{ .{ .a = 10 }, .{}, .{ ._ = 0 }, .{ .a = 10 } },
                .{ .{ .a = 10 }, .{ .a = 7 }, .{ ._ = 1 }, .{ .a = 7 } },
                .{ .{ .a = 10 }, .{ .a = 7 }, .{ .n = 8, ._ = 1 }, .{ .n = 8, .a = 7 } },
                .{ .{ .a = 10 }, .{ .a = 7 }, .{ .coord = 1, .n = 8 }, .{ .n = 8, .a = 7 } },
                // tags aren't required.
                .{ .{10}, .{7}, .{ .n = 8, ._ = 1 }, .{ .n = 8, ._ = 7 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = 7 }, .{ ._ = 1 }, .{ .a = 7, .b = 20 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = 7 }, .{ .n = 8, ._ = 1 }, .{ .n = 8, .a = 7, .b = 20 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = 7 }, .{ .n = 8, .coord = 1, .m = 9 }, .{ .n = 8, .m = 9, .a = 7, .b = 20 } },
                .{ .{ .a = 10, .b = 20 }, .{ .b = 17 }, .{ .n = 8, ._ = 1 }, .{ .n = 8, .a = 10, .b = 17 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = 7, .b = 17 }, .{ .n = 8, ._ = 2 }, .{ .n = 8, .a = 7, .b = 17 } },
                // Note: currently the order of the axes in the slice is not used.
                .{ .{ .a = 10, .b = 20 }, .{ .b = 17, .a = 7 }, .{ .n = 8, ._ = 2 }, .{ .n = 8, .a = 7, .b = 17 } },
                .{ .{ .a = 10, .b = 20, .c = 20 }, .{ .b = 17 }, .{ .n = 8, ._ = 1 }, .{ .n = 8, .a = 10, .b = 17, .c = 20 } },
                // batching dims
                .{ .{ .a = 10, .b = 20 }, .{ .b = 17 }, .{ .a = 10, ._ = 1 }, .{ .a = 10, .b = 17 } },
                .{ .{ .b = 200, .a = 100, .c = 300 }, .{ .c = 300 }, .{ .a = 100, .b = 200, ._ = 1 }, .{ .a = 100, .b = 200, .c = 300 } },
            }) |testcase| {
                const x_shape, const slice_dims, const idx_shape, const res_shape = testcase;
                const x = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(x_shape, .f16));
                const slice_shape = Shape.init(slice_dims, .u16);
                const idx = Tensor.constant(.{ .i32 = 0 }).broad(Shape.init(idx_shape, .i32));
                const y = gatherSlices(x, slice_shape, idx, .{});
                try zml.testing.expectEqualShapes(Shape.init(res_shape, .f16), y.shape());
                try std.testing.expect(y.value().owner().verify());

                _ = Local._gatherSlices(x, slice_shape, idx, .{ .indices_are_sorted = true });
            }
        }

        // Test with actual values.
        const operand: Tensor = .init(.{ .a = 2, .b = 4, .c = 6 }, .u16);
        const indices: Tensor = .init(.{ .n = 2, ._ = 2 }, .i32);
        var exe = try zml.module.compile(
            std.testing.allocator,
            std.testing.io,
            Local._gatherSlices,
            .{ operand, Shape.init(.{ .b = 2, .c = 3 }, .u16), indices, .{} },
            platform,
            .{},
        );
        defer exe.deinit();

        var indices_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, indices.shape(), std.mem.sliceAsBytes(&[2][2]i32{ .{ 2, 1 }, .{ 0, 3 } }));
        defer indices_buffer.deinit();
        var operand_buffer: zml.Buffer = b: {
            const temp_func = struct {
                fn forward() Tensor {
                    return Tensor.arange(.{ .end = 2 * 4 * 6 }, .u16).reshape(.{ .a = 2, .b = 4, .c = 6 });
                }
            }.forward;
            var temp_exe = try zml.module.compile(std.testing.allocator, std.testing.io, temp_func, .{}, platform, .{});
            defer temp_exe.deinit();

            const buffer = try temp_exe.eval(std.testing.allocator, std.testing.io, {});
            break :b buffer;
        };
        defer operand_buffer.deinit();
        var result = try exe.eval(std.testing.allocator, std.testing.io, .{ operand_buffer, indices_buffer });
        defer result.deinit();

        const expected: zml.Slice = .init(Shape.init(.{ 2, 2, 2, 3 }, .u16), std.mem.sliceAsBytes(&[2][2][2][3]u16{
            .{
                .{ .{ 13, 14, 15 }, .{ 19, 20, 21 } },
                .{ .{ 37, 38, 39 }, .{ 43, 44, 45 } },
            },
            .{
                .{ .{ 3, 4, 5 }, .{ 9, 10, 11 } },
                .{ .{ 27, 28, 29 }, .{ 33, 34, 35 } },
            },
        }));
        try zml.testing.expectClose(std.testing.io, expected, result, .{});
    }

    pub const ScatterOpts = struct {
        /// Promise scatter that all coordinates in `indices` are sorted, wrt to the final offset in `self`
        /// Result is undefined if the promise is violated.
        indices_are_sorted: bool = false,

        /// Promise scatter that slices don't overlap.
        /// Result is undefined if the promise is violated.
        /// This allows for better code generation, because it means that updates can be applied in parallel.
        indices_are_unique: bool = false,

        /// Function used to update previous value in `self` with values from `updates`.
        /// If `update_fn` is not associative (ie the order of execution matters),
        /// then you should make sure the slices don't overlap,
        /// otherwise the result will depend on the runtime scheduling
        /// of the operator which is backend specific.
        update_fn: *const fn (ops.ScatterArgs) struct { Tensor } = increment,

        pub fn increment(values: ops.ScatterArgs) struct { Tensor } {
            return .{values.input.add(values.update)};
        }

        pub fn override(values: ops.ScatterArgs) struct { Tensor } {
            return .{values.update};
        }
    };

    /// Update the given tensor, by copying `values` into slice by slice into `self`.
    /// The slices are chosen at runtime by interpreting indices as coordinates into `self`.
    /// This is a generalized version of `dynamicUpdateSlice` where more than one offset can be specified at a time.
    ///
    /// ### Arguments
    ///
    /// - Return a tensor with same shape than `self`, with updated content.
    /// - `indices` is a set of Tensor (typically rank 1), representing coordinates into `self`.
    ///   all indices must have the same shape, but scalars are accepted.
    /// - each `indices` entry contains offset along an axes into `self`.
    /// Typically axes are identified by their tags, but in the absence of tags on `indices`,
    /// The entry in indices will be assigned to axes of `self` from major to minor axis.
    /// It is recommended to have indices referencing only major axes of `self` for better performance.
    /// - `values` shape is obtained by concatenating the shape of `indices` with the shape of the slices to be extracted.
    /// - `opts`: `zml.Tensor.ScatterOpts` des
    ///
    /// ### Sample input/output shapes with corresponding pseudo-code.
    ///
    /// Basic `scatterSlices` with the first two axes (.a, .b) being indexed, and full (.c, .d) slice copies:
    ///
    /// ```
    /// fn scatterSlices(x[A, B, C, D], .{.a=off_a[N], .b=off_b[N]}, y[N, C, D]) [A, B, C, D] {
    ///     var z = x;
    ///     for (0..N) |n| {
    ///         for (0..C) |c| for (0..D) |d| {{
    ///             z[off_a[n],off_b[n],c,d] += y[n, c, d];
    ///         }}
    ///     }
    ///     return z;
    /// }
    /// ```
    ///
    /// `scatterSlices` with the first three axes (.a, .b, .c) being indexed, and a partial copy of (.c, .d).
    /// Note that .c axis is present both in the indices and updates, and `updates.dim(.c) < self.dim(.c)`.
    ///
    /// ```
    /// fn scatterSlices(x[A, B, C, D], .{.a=off_a[N], .b=off_b[N], .c=off_c[N]}, y[N, C', D]) [A, B, C, D] {
    ///     var z = x;
    ///     for (0..N) |n| {
    ///        for (0..C') |c| for (0..D) |d| {{
    ///           z[off_a[n],off_b[n],off_c[n]+c,d] += y[n, c, d];
    ///        }}
    ///     }
    ///     return z;
    /// }
    /// ```
    ///
    /// `scatterSlices` with the first axis .a being indexed, and where .b is used as a batching axis.
    /// Note that here .b axis is present in `self`, `off_a`, and `updates`,
    /// and is not mentionned in the axes of indices.
    ///
    /// ```
    /// fn scatterSlices(x[A, B, C, D], .{.a=off_a[B,N]}, y[N, B, C, D]) [A, B, C, D] {
    ///     var z = x;
    ///     for (0..B) |b| {
    ///         for (0..N) |n| {
    ///             for (0..C) |c| for (0..D) |d| {{
    ///                 z[off_a[b,n],b,c,d] += y[n, b, c, d];
    ///             }}
    ///         }
    ///     }
    ///     return z;
    /// }
    /// ```
    ///
    /// ### Warnings
    ///
    /// - if `opts.update_fn` is not associative not all calls to `scatterSlices` are sound.
    /// In particular if you scatter overlapping slices, with `zml.Tensor.ScatterOpts.override`,
    /// then the result will depend on the execution order that you don't control.
    /// - `scatterSlices` is a very expressive operator, and can lead to complicated code generation
    /// that requires host<->device synchronization.
    /// ZML tries to generate the easiest to optimize IR, and will warn you if it generates known problematic IR.
    pub fn scatterSlices(self: Tensor, indices: anytype, updates: Tensor, opts: ScatterOpts) Tensor {
        //scoped_log.debug("scatterSlices({}, {any}, {})", .{ self, indices, updates });

        const UpdateType = @TypeOf(ScatterOpts.increment);

        const Custom = struct {
            pub fn inc(values: ops.ScatterArgs, custom: *const UpdateType) struct { Tensor } {
                return @call(.auto, custom, .{values});
            }
        };

        return ops.scatter(.{self}, indices, .{updates}, Custom.inc, .{opts.update_fn}, opts)[0];
    }

    test scatterSlices {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _scatter(self: Tensor, indices: []const Tensor, updates: Tensor) Tensor {
                return self.scatterSlices(
                    indices,
                    updates,
                    .{ .update_fn = ScatterOpts.increment },
                );
            }

            pub fn _scatterCB(self: Tensor, coords: Tensor, updates: Tensor) Tensor {
                return self.scatterSlices(
                    .{ .c = coords.slice(.coord, .single(0)), .b = coords.slice(.coord, .single(1)) },
                    updates,
                    .{ .update_fn = ScatterOpts.increment },
                );
            }

            pub fn _idx(idx_shape: anytype) Tensor {
                return Tensor.constant(.{ .i32 = 0 }).broad(Shape.init(idx_shape, .i32));
            }
        };

        {
            // Only test shapes
            var comp: zml.Compiler = .init(std.testing.allocator, std.testing.io, platform, .{});
            defer comp.deinit();
            comp.activate();
            defer comp.deactivate();

            const block = mlir.Block.init(&.{}, &.{});
            defer block.deinit();
            const scope = comp.pushBlock(block);
            defer scope.pop();

            const idx = Local._idx;

            inline for (.{
                // This is equivalent to a dynamic update slice, update 3 values at given offset of axis .a:
                .{ .{ .a = 10 }, .{ .a = idx(.{}) }, .{ .a = 3 } },
                // Use .a as a batching axis with .a=10 x .n=8 updates of 2 elements of .b
                .{ .{ .a = 10, .b = 20 }, .{ .b = idx(.{ .a = 10, .n = 8 }) }, .{ .a = 10, .n = 8, .b = 2 } },
                // Same but with update transposed
                .{ .{ .a = 10, .b = 20 }, .{ .b = idx(.{ .a = 10, .n = 8 }) }, .{ .a = 10, .b = 2, .n = 8 } },
                // similar, but use the normalized form where a is no longer an explicit batching axis.
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{ .a2 = 10, .n = 8 }), .b = idx(.{ .a2 = 10, .n = 8 }) }, .{ .a2 = 10, .n = 8, .b = 2 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{ .a = 10, .n = 8 }), .b = idx(.{ .a = 10, .n = 8 }) }, .{ .a = 10, .n = 8, .b = 2 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{ .n = 8 }) }, .{ .n = 8, .a = 2 } },
                .{ .{ .a = 10, .b = 20 }, .{ .b = idx(.{ .n = 8 }), .a = idx(.{ .n = 8 }) }, .{ .n = 8, .a = 3, .b = 2 } },
                .{ .{ .a = 10, .b = 20 }, .{ .a = idx(.{ .n = 8 }), .b = idx(.{ .n = 8 }) }, .{ .a = 3, .n = 8, .b = 2 } },
            }) |testcase| {
                const x_shape, const indices, const updates_shapes = testcase;
                const x = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(x_shape, .f16));
                const updates = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(updates_shapes, .f16));

                const y = scatterSlices(x, indices, updates, .{});
                // Shape doesn't change with scatterSlices
                try zml.testing.expectEqualShapes(x.shape(), y.shape());
                try std.testing.expect(y.value().owner().verify());
            }
        }
        // Test with actual values, no batching.
        {
            const a: Tensor = .init(.{ 3, 3 }, .i32);

            const scatter_indices = Tensor.init(.{2}, .i32).withTags(.{.n});
            const updates = Tensor.init(.{ 2, 3 }, .i32).withTags(.{ .n, .b });

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._scatter, .{ a, &.{scatter_indices}, updates }, platform, .{});
            defer exe.deinit();

            var a_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, a.shape(), std.mem.sliceAsBytes(&[9]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }));
            defer a_buffer.deinit();
            var scatter_indices_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, scatter_indices.shape(), @ptrCast(&[2]i32{ 0, 2 }));
            defer scatter_indices_buffer.deinit();
            var updates_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, updates.shape(), std.mem.sliceAsBytes(&[2][3]i32{ .{ 10, 20, 30 }, .{ 70, 80, 90 } }));
            defer updates_buffer.deinit();
            var result = try exe.eval(std.testing.allocator, std.testing.io, .{ a_buffer, &.{scatter_indices_buffer}, updates_buffer });
            defer result.deinit();

            const expected = [3][3]i32{ .{ 10, 21, 32 }, .{ 3, 4, 5 }, .{ 76, 87, 98 } };
            try std.testing.expect(a.shape().eql(result.shape()));
            try std.testing.expectEqual(expected, result.getValue(@TypeOf(expected), std.testing.io));
        }
        // Test with setting individual values (no batching)
        {
            const a: Tensor = .init(.{9}, .i32);

            const scatter_indices = Tensor.init(.{2}, .i32).withTags(.{.n});
            const updates = Tensor.init(.{2}, .i32).withTags(.{.n});

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._scatter, .{ a, &.{scatter_indices}, updates }, platform, .{});
            defer exe.deinit();

            var a_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, a.shape(), std.mem.sliceAsBytes(&[9]i32{ 0, 1, 2, 3, 4, 5, 6, 7, 8 }));
            defer a_buffer.deinit();
            var scatter_indices_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, scatter_indices.shape(), std.mem.sliceAsBytes(&[2]i32{ 2, 7 }));
            defer scatter_indices_buffer.deinit();
            var updates_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, updates.shape(), std.mem.sliceAsBytes(&[2]i32{ 20, 70 }));
            defer updates_buffer.deinit();
            var result = try exe.eval(std.testing.allocator, std.testing.io, .{ a_buffer, &.{scatter_indices_buffer}, updates_buffer });
            defer result.deinit();

            const expected = [9]i32{ 0, 1, 22, 3, 4, 5, 6, 77, 8 };
            try std.testing.expect(a.shape().eql(result.shape()));
            try std.testing.expectEqual(expected, result.getValue(@TypeOf(expected), std.testing.io));
        }
        {
            // Test with actual values and batching along axis .a
            const operand: Tensor = .init(.{ .a = 2, .b = 3, .c = 4, .d = 2 }, .u16);
            const start_indices: Tensor = .init(.{ .n = 2, .a = 2, .m = 3, .coord = 2 }, .i32);
            const values: Tensor = .init(.{ .n = 2, .a = 2, .m = 3, .c = 2, .d = 2 }, .u16);

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._scatterCB, .{ operand, start_indices, values }, platform, .{});
            defer exe.deinit();

            var operand_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, operand.shape(), std.mem.sliceAsBytes(&@as([2 * 3 * 4 * 2]u16, @splat(0))));
            defer operand_buffer.deinit();
            var start_indices_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, start_indices.shape(), std.mem.sliceAsBytes(&[2][2][3][2]i32{
                .{
                    .{ .{ 0, 0 }, .{ 1, 0 }, .{ 2, 1 } },
                    .{ .{ 0, 1 }, .{ 1, 1 }, .{ 0, 9 } },
                },
                .{
                    .{ .{ 0, 0 }, .{ 2, 1 }, .{ 2, 2 } },
                    .{ .{ 1, 2 }, .{ 0, 1 }, .{ 1, 0 } },
                },
            }));
            defer start_indices_buffer.deinit();
            var values_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, values.shape(), std.mem.sliceAsBytes(&@as([2 * 2 * 3 * 2 * 2]u16, @splat(1))));
            defer values_buffer.deinit();
            var result = try exe.eval(std.testing.allocator, std.testing.io, .{ operand_buffer, start_indices_buffer, values_buffer });
            defer result.deinit();

            const expected = [2][3][4][2]u16{
                .{
                    .{ .{ 2, 2 }, .{ 3, 3 }, .{ 1, 1 }, .{ 0, 0 } },
                    .{ .{ 0, 0 }, .{ 0, 0 }, .{ 2, 2 }, .{ 2, 2 } },
                    .{ .{ 0, 0 }, .{ 0, 0 }, .{ 1, 1 }, .{ 1, 1 } },
                },
                .{
                    .{ .{ 0, 0 }, .{ 1, 1 }, .{ 1, 1 }, .{ 0, 0 } },
                    .{ .{ 2, 2 }, .{ 3, 3 }, .{ 1, 1 }, .{ 0, 0 } },
                    .{ .{ 0, 0 }, .{ 1, 1 }, .{ 1, 1 }, .{ 0, 0 } },
                },
            };
            try std.testing.expect(operand.shape().eql(result.shape()));
            try std.testing.expectEqual(expected, result.getValue(@TypeOf(expected), std.testing.io));
        }
    }

    /// Returns a Tensor containing the maximum over a given axis.
    pub fn max(self: Tensor, axis_: anytype) Tensor {
        const a = self.axis(axis_);
        return ops.reduce(
            .{self},
            .{Tensor.constant(self.dtype().minValue())},
            &.{a},
            struct {
                pub fn cmp(args: ops.ReduceArgs) struct { Tensor } {
                    return .{args.left.maximum(args.right)};
                }
            }.cmp,
            .{},
        )[0];
    }

    /// Returns a Tensor containing the minimum over a given axis.
    pub fn min(self: Tensor, axis_: anytype) Tensor {
        const a = self.axis(axis_);
        return ops.reduce(
            .{self},
            .{Tensor.constant(self.dtype().maxValue())},
            &.{a},
            struct {
                pub fn cmp(args: ops.ReduceArgs) struct { Tensor } {
                    return .{args.left.minimum(args.right)};
                }
            }.cmp,
            .{},
        )[0];
    }

    pub const ArgMaxRes = struct {
        values: Tensor,
        indices: Tensor,

        fn cmp(values: ops.ReduceArgs, indices: ops.ReduceArgs) [2]Tensor {
            const left_gt_right = values.left.cmp(.GT, values.right);
            const is_nan = values.left.cmp(.NE, values.left);
            const left_gt_or_nan = left_gt_right.logical(.OR, is_nan);

            // If values.left == values.right: keep the smallest idx.
            const is_same = values.left.cmp(.EQ, values.right);
            const is_first = indices.left.cmp(.LT, indices.right);
            const is_same_but_first = is_same.logical(.AND, is_first);
            const keep_left_idx = left_gt_or_nan.logical(.OR, is_same_but_first);
            // we are bubbling up Nan.
            const max_val = left_gt_or_nan.select(values.left, values.right);
            const max_idx = keep_left_idx.select(indices.left, indices.right);

            return .{ max_val, max_idx };
        }
    };

    pub fn argMax(x: Tensor, axis_: anytype) ArgMaxRes {
        const a = x.axis(axis_);
        const dt: DataType = if (x.dim(a) <= std.math.maxInt(i32)) .i32 else .i64;

        const values, const indices = ops.reduce(
            .{ x, Tensor.arange(.{ .end = x.dim(axis_) }, dt).broadcast(x.shape(), &.{a}) },
            .{ Tensor.constant(x.dtype().minValue()), Tensor.constant(dt.zero()) },
            &.{a},
            ArgMaxRes.cmp,
            .{},
        );
        return .{ .values = values, .indices = indices };
    }

    test argMax {
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const allocator = std.testing.allocator;
        const ArgMaxTest = struct {
            pub fn _fwd(x: Tensor) Tensor.ArgMaxRes {
                return x.argMax(1);
            }
        };

        const x: Tensor = .init(.{ 1, 5 }, .f32);
        var exe = try zml.module.compile(allocator, std.testing.io, ArgMaxTest._fwd, .{x}, platform, .{});
        defer exe.deinit();

        {
            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[1][5]f32{.{ 5.0, 4.1, 7.9, 0, 7.9 }}));
            defer x_buffer.deinit();

            var res: zml.Bufferized(Tensor.ArgMaxRes) = undefined;
            var runner = try exe.runner(allocator);
            defer runner.deinit(allocator);
            runner.run(std.testing.io, .{x_buffer}, .{&res}, .{ .wait = true });
            defer res.values.deinit();
            defer res.indices.deinit();
            const max_ = res.values.getValue(f32, std.testing.io);
            const max_idx = res.indices.getValue(i32, std.testing.io);
            try std.testing.expectEqual(max_, 7.9);
            // We should always return the first max found.
            try std.testing.expectEqual(max_idx, 2);
        }

        {
            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[1][5]f32{.{ 5.0, std.math.nan(f32), 7.9, 0, 7.9 }}));
            defer x_buffer.deinit();

            var res: zml.Bufferized(Tensor.ArgMaxRes) = undefined;
            var runner = try exe.runner(allocator);
            defer runner.deinit(allocator);
            runner.run(std.testing.io, .{x_buffer}, .{&res}, .{ .wait = true });
            defer res.values.deinit();
            defer res.indices.deinit();
            const max_ = try res.values.getValue(f32, std.testing.io);
            const max_idx = try res.indices.getValue(i32, std.testing.io);
            try std.testing.expect(std.math.isNan(max_));
            try std.testing.expectEqual(max_idx, 1);
        }
    }

    pub const SortRes = ArgMaxRes;

    pub const SortOpts = struct { descending: bool = false };

    /// Returns two Tensors. The first contains the sorted values and the second one contains the sorted indices.
    pub fn sort(self: Tensor, axis_: anytype, opts: SortOpts) SortRes {
        const a = self.axis(axis_);
        const indices = Tensor.arange(.{ .end = self.dim(a) }, .i32).broadcast(self._shape, &.{a});
        const direction: stablehlo.ComparisonDirectionAttr.Direction = if (opts.descending) .GT else .LT;
        const res = ops.sort(.{ self, indices }, a, struct {
            fn call(values: ops.SortArgs, _: ops.SortArgs, direction_: stablehlo.ComparisonDirectionAttr.Direction) Tensor {
                return values.left.cmp(direction_, values.right);
            }
        }.call, .{direction}, true);
        return .{ .values = res[0], .indices = res[1] };
    }

    pub const ArgSortOpts = SortOpts;

    /// Returns a Tensor containing the indices corresponding to the sorted values over the given axis.
    pub fn argsort(self: Tensor, axis_: anytype, opts: ArgSortOpts) Tensor {
        return self.sort(axis_, .{ .descending = opts.descending }).indices;
    }

    test argsort {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _argsort(x: Tensor, axis_: u3, opts: ArgSortOpts) Tensor {
                return x.argsort(axis_, opts);
            }
        };

        // 2D Tensor - dim = 1, ascending
        {
            const x: Tensor = .init(.{ 2, 5 }, .f32);

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._argsort, .{ x, 1, .{} }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[_]f32{ -0.9264, 0.7156, 1.0202, 0.3992, 1.2349, 1.0003, -0.1932, 1.3935, 0.7316, 0.0851 }));
            defer x_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
            defer res.deinit();

            const res_cpu = try res.toSliceAlloc(std.testing.allocator, std.testing.io);
            defer res_cpu.free(std.testing.allocator);

            try std.testing.expectEqualSlices(i32, &.{ 0, 3, 1, 2, 4, 1, 4, 3, 0, 2 }, res_cpu.items(i32));
        }

        // 3D Tensor, dim = 1, descending
        {
            const x: Tensor = .init(.{ 1, 5, 10 }, .f16);

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._argsort, .{ x, 1, .{ .descending = true } }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[_]f16{
                -0.2505, 1.2520,  -0.7041, 0.1066,  1.2773,  -1.7246, 0.8389,  1.1094,  0.0601,  1.0684,
                0.9619,  1.3916,  1.2246,  -0.1406, 0.3674,  -1.2480, -1.7051, -0.0934, 0.3435,  0.4373,
                1.3809,  0.5444,  -0.6079, 1.2031,  -0.6880, 1.2979,  -0.1869, 0.2991,  0.0156,  0.1847,
                0.6626,  -0.3040, -0.8726, -1.4805, -1.6943, 1.1055,  -2.0078, -0.5288, 0.8813,  0.8008,
                2.0527,  1.1230,  0.5430,  0.2494,  -0.9434, 0.7876,  0.1818,  0.9258,  -2.4902, 1.5918,
            }));
            defer x_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
            defer res.deinit();

            const res_cpu = try res.toSliceAlloc(std.testing.allocator, std.testing.io);
            defer res_cpu.free(std.testing.allocator);

            try std.testing.expectEqualSlices(i32, &.{
                4, 1, 1, 2, 0, 2, 0, 0, 3, 4,
                2, 0, 4, 4, 1, 3, 4, 4, 1, 0,
                1, 4, 2, 0, 2, 4, 2, 2, 0, 3,
                3, 2, 0, 1, 4, 1, 1, 1, 2, 1,
                0, 3, 3, 3, 3, 0, 3, 3, 4, 2,
            }, res_cpu.items(i32));
        }

        // 4D Tensor, dim = 3, ascending
        {
            const x: Tensor = .init(.{ 4, 2, 1, 4 }, .i32);

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._argsort, .{ x, 3, .{} }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[_]i32{
                89, 31, 22, 42,
                64, 39, 0,  30,
                64, 71, 46, 31,
                89, 82, 78, 86,
                55, 32, 43, 19,
                93, 24, 45, 72,
                64, 86, 62, 88,
                57, 21, 19, 12,
            }));
            defer x_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
            defer res.deinit();

            const res_cpu = try res.toSliceAlloc(std.testing.allocator, std.testing.io);
            defer res_cpu.free(std.testing.allocator);

            try std.testing.expectEqualSlices(i32, &.{
                2, 1, 3, 0,
                2, 3, 1, 0,
                3, 2, 0, 1,
                2, 1, 3, 0,
                3, 1, 2, 0,
                1, 2, 3, 0,
                2, 0, 1, 3,
                3, 2, 1, 0,
            }, res_cpu.items(i32));
        }
    }

    pub const TopKOpts = struct { descending: bool = true };

    /// Returns a Tensor representing the result of Top-K over the given axis.
    pub fn topK(self: Tensor, named_axis_: anytype, k: u32, opts: TopKOpts) SortRes {
        stdx.debug.assert(k > 0, "topK expects a k > 0, got 0", .{});
        const err_msg = "topK named axis should be an integer or a named axis, eg `x.topK(.{{ .best_token = .token }}, 16)` or `x.topK(-1, 16)`";
        const has_name: ?[:0]const u8, const a = switch (@typeInfo(@TypeOf(named_axis_))) {
            .int, .comptime_int => .{ null, self.axis(@as(i64, @intCast(named_axis_))) },
            .@"struct" => |info| blk: {
                stdx.debug.assertComptime(info.field_names.len == 1, err_msg, .{});
                break :blk .{ info.field_names[0], self.axis(@field(named_axis_, info.field_names[0])) };
            },
            else => stdx.debug.compileError(err_msg, .{}),
        };
        const ctx = Compiler.current();
        var result: SortRes = switch (ctx.platform.target) {
            // Work around https://github.com/aws-neuron/aws-neuron-sdk/issues/1339 until Neuron's sort+slice rewrite uses the slice size as k.
            .neuron => blk: {
                stdx.debug.assert(self.dtype().isFloat(), "Neuron Tensor.topK only supports float tensors, got {}", .{self.dtype()});
                stdx.debug.assert(k <= 16384, "Neuron AwsNeuronTopK supports k <= 16384, got {}", .{k});

                const last_axis: u4 = self.rank() - 1;
                const topk_input = if (a == last_axis) self else self.swapAxes(a, last_axis);
                const call_input = if (opts.descending) topk_input else topk_input.negate();
                const values_shape = topk_input.shape().setDim(last_axis, @intCast(k));
                const indices_shape = values_shape.withDtype(.i32);
                const result_types = [_]*const mlir.Type{
                    mlirx.Type.rankedTensor(ctx.mlir_ctx, values_shape),
                    mlirx.Type.rankedTensor(ctx.mlir_ctx, indices_shape),
                };

                var backend_config_buf: [32]u8 = undefined;
                const backend_config = std.fmt.bufPrint(&backend_config_buf, "{d}", .{k}) catch unreachable;
                const op = stablehlo.custom_call(
                    ctx.mlir_ctx,
                    &.{call_input.value()},
                    &result_types,
                    .{
                        .call_target_name = "AwsNeuronTopK",
                        .has_side_effect = false,
                        .backend_config = .{ .original = backend_config },
                    },
                    ctx.location,
                ).appendTo(currentBlock());

                var values = Tensor._result(values_shape, op.result(0));
                if (!opts.descending) values = values.negate();
                var indices = Tensor._result(indices_shape, op.result(1));
                if (a != last_axis) {
                    values = values.swapAxes(a, last_axis);
                    indices = indices.swapAxes(a, last_axis);
                }
                break :blk .{ .values = values, .indices = indices };
            },
            .cpu, .cuda, .rocm, .tpu, .oneapi, .metal, .furiosa => blk: {
                var sorted = self.sort(a, .{ .descending = opts.descending });
                sorted.values = sorted.values.slice(a, .{ .end = k });
                sorted.indices = sorted.indices.slice(a, .{ .end = k });
                break :blk sorted;
            },
        };
        if (has_name) |new_name| {
            result.values._shape._tags.set(a, new_name.ptr);
            result.indices._shape._tags.set(a, new_name.ptr);
        }
        return result;
    }

    pub const MaxPoolRes = ArgMaxRes;

    /// Computes the 1d maxPool operation on the input Tensor.
    pub fn maxPool1d(self: Tensor, opts: struct {
        window_dimensions: i64,
        window_strides: ?i64,
        base_dilations: i64 = 1,
        window_dilations: i64 = 1,
        padding: [2]i64 = .{ 0, 0 },
    }) MaxPoolRes {
        // TODO migrate to the following syntax.
        // maxPool(.{.a = .{ .stride = 5, .dilation = 2, .padding = .{0, 1} },
        //              .b = .{ .stride = 8, .dilation = 2, .padding = .{0, 1} }),
        // maxPool(.{
        //     .stride = .{ .a = 5, .b = 8 },
        //     .dilation = .{ .a = 2, .b = 2 },
        //     .padding = .{ .a = .{ 0, 2 }, .b = .{0, 2}
        // })

        // TODO: support maxPool on non last axis
        const a = self.axis(-1);
        const ones: [constants.MAX_RANK]i64 = @splat(1);
        var window_dimensions = ones;
        window_dimensions[a] = opts.window_dimensions;
        var window_strides = window_dimensions;
        if (opts.window_strides) |stride| window_strides[a] = stride;

        var base_dilations = ones;
        base_dilations[a] = opts.base_dilations;
        var window_dilations = ones;
        window_dilations[a] = opts.window_dilations;

        var padding: [constants.MAX_RANK][2]i64 = @splat(.{ 0, 0 });
        padding[a] = opts.padding;

        const values, const indices = ops.reduceWindow(
            2,
            .{ self, iota(self._shape, a) },
            .{ .constant(self.dtype().minValue()), .scalar(0, .i32) },
            .{
                .window_dimensions = window_dimensions[0..self.rank()],
                .window_strides = window_strides[0..self.rank()],
                .base_dilations = base_dilations[0..self.rank()],
                .window_dilations = window_dilations[0..self.rank()],
                .padding = padding[0..self.rank()],
            },
            &MaxPoolRes.cmp,
        );
        return .{ .values = values, .indices = indices };
    }

    /// Computes the 2d maxPool operation on the input Tensor.
    pub fn maxPool2d(self: Tensor, opts: struct {
        window_dimensions: [2]i64,
        window_strides: ?[2]i64 = null,
        base_dilations: [2]i64 = .{ 1, 1 },
        window_dilations: [2]i64 = .{ 1, 1 },
        padding: [2][2]i64 = .{ .{ 0, 0 }, .{ 0, 0 } },
    }) MaxPoolRes {
        // TODO: rewrite using modern ZML
        stdx.debug.guard(self.rank() == 3 or self.rank() == 4, @src());

        // TODO: support maxPool on non last axis
        // Note: the problem is initPoolArg assuming last axis
        const a = self.axis(-1);

        const window_dimensions = initPoolArg(self.rank(), &opts.window_dimensions);
        const window_strides = if (opts.window_strides) |ws| initPoolArg(self.rank(), &ws) else window_dimensions;
        const base_dilation = initPoolArg(self.rank(), &opts.base_dilations);
        const window_dilations = initPoolArg(self.rank(), &opts.window_dilations);

        var padding: [constants.MAX_RANK][2]i64 = @splat(.{ 0, 0 });
        padding[a - 1] = opts.padding[0];
        padding[a] = opts.padding[1];

        const values, const indices = ops.reduceWindow(
            2,
            .{ self, iota(self._shape, a) },
            .{ .constant(self.dtype().minValue()), .scalar(0, .i32) },
            .{
                .window_dimensions = window_dimensions[0..self.rank()],
                .window_strides = window_strides[0..self.rank()],
                .base_dilations = base_dilation[0..self.rank()],
                .window_dilations = window_dilations[0..self.rank()],
                .padding = padding[0..self.rank()],
            },
            &MaxPoolRes.cmp,
        );
        return .{ .values = values, .indices = indices };
    }

    /// Chunk a given tensor into exactly n parts of equal shape.
    /// `self.dim(axis_)` must be divisible by n_chunks.
    pub fn chunkExact(self: Tensor, axis_: anytype, n_chunks: comptime_int) [n_chunks]Tensor {
        const a = self.axis(axis_);
        const d = self.dim(a);
        const chunk_size = @divExact(d, n_chunks);
        var chunks: [n_chunks]Tensor = undefined;
        for (0..n_chunks) |i| {
            const start: i64 = @as(i64, @intCast(i)) * chunk_size;
            chunks[i] = self.slice(a, .{ .start = start, .end = start + chunk_size });
        }
        return chunks;
    }

    test chunkExact {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        // Only test shapes
        var comp: zml.Compiler = .init(std.testing.allocator, std.testing.io, platform, .{});
        defer comp.deinit();
        comp.activate();
        defer comp.deactivate();

        const block = mlir.Block.init(&.{}, &.{});
        defer block.deinit();
        const scope = comp.pushBlock(block);
        defer scope.pop();

        inline for (.{
            .{ .{ .a = 12 }, .a, 3, .{ .a = 4 } },
            .{ .{ .a = 12, .b = 2 }, .a, 3, .{ .a = 4, .b = 2 } },
            .{ .{ 12, 2 }, 0, 3, .{ 4, 2 } },
        }) |testcase| {
            const x_shape, const ax, const n_chunks, const res = testcase;
            const x = Tensor.constant(.{ .f16 = 0 }).broad(Shape.init(x_shape, .f16));
            const chunks = x.chunkExact(ax, n_chunks);

            const res_shape = Shape.init(res, .f16);
            for (chunks) |chk| {
                try zml.testing.expectEqualShapes(res_shape, chk.shape());
            }
        }
    }

    /// Chunk a given tensor into n parts of equal shape, and one part with the remaining items.
    /// When `self.dim(axis_)` is divisible by `n_chunks` it will return exactly `n_chunks`.
    pub fn chunkAllowTrailing(
        self: Tensor,
        axis_: i64,
        n_chunks: usize,
    ) []Tensor {
        const a = self.axis(axis_);
        const d: i64 = self.dim(a);
        const chunk_size: i64 = @divFloor(d, @as(i64, @intCast(n_chunks)));
        const tail_chunk_size: i64 = @rem(d, chunk_size);

        const len: usize = if (tail_chunk_size == 0) n_chunks else n_chunks + 1;
        const chunks = Compiler.current().alloc(Tensor, len);

        for (0.., chunks) |i, *chunk| {
            const start: i64 = @as(i64, @intCast(i)) * chunk_size;
            chunk.* = self.slice(a, .{ .start = start, .end = @min(start + chunk_size, d) });
        }
        return chunks;
    }

    test chunkAllowTrailing {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        // Only test shapes
        var comp: zml.Compiler = .init(std.testing.allocator, std.testing.io, platform, .{});
        defer comp.deinit();
        comp.activate();
        defer comp.deactivate();

        const block = mlir.Block.init(&.{}, &.{});
        defer block.deinit();
        const scope = comp.pushBlock(block);
        defer scope.pop();

        inline for (.{
            .{ .{ .a = 10 }, .a, 3, .{ .a = 3 }, .{ .a = 1 } },
            .{ .{ .a = 10, .b = 2 }, .a, 3, .{ .a = 3, .b = 2 }, .{ .a = 1, .b = 2 } },
            .{ .{ 10, 2 }, 0, 3, .{ 3, 2 }, .{ 1, 2 } },
            .{ .{ 12, 2 }, 0, 3, .{ 4, 2 }, .{} },
        }) |testcase| {
            const x_shape, const ax, const n_chunks, const res, const trailing = testcase;
            const x = Tensor.zeroes(.init(x_shape, .f16));
            const chunks = x.chunkAllowTrailing(x.axis(ax), n_chunks);

            const res_shape = Shape.init(res, .f16);
            for (chunks[0..n_chunks]) |chk| {
                try zml.testing.expectEqualShapes(res_shape, chk.shape());
            }
            const trailing_shape = Shape.init(trailing, .f16);
            if (trailing_shape.rank() > 0) {
                try std.testing.expectEqual(n_chunks + 1, chunks.len);
                try zml.testing.expectEqualShapes(trailing_shape, chunks[n_chunks].shape());
            } else {
                try std.testing.expectEqual(n_chunks, chunks.len);
            }
        }
    }

    pub fn split(self: Tensor, axis_: anytype, split_sizes: []const i64) []Tensor {
        stdx.debug.assert(split_sizes.len > 0, "split expects at least one 'split_sizes', got 0", .{});

        const a = self.axis(axis_);
        const d = self.dim(a);
        var split_sum: i64 = 0;
        for (split_sizes) |n| split_sum += n;
        stdx.debug.assert(split_sum == d, "split expects sum of 'split_sizes' values and axis dimension to be equal, got {} and {}", .{ split_sum, d });

        const res = Compiler.current().alloc(Tensor, split_sizes.len);

        var start: i64 = 0;
        for (split_sizes, 0..) |n, i| {
            res[i] = self.slice(a, .{ .start = start, .end = start + n });
            start += n;
        }
        return res;
    }

    test split {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _split(x: Tensor, axis_: i8, split_sizes: []const i64) []Tensor {
                return x.split(axis_, split_sizes);
            }
        };

        inline for (.{
            .{ [3]f32{ 0, 1, 2 }, Shape.init(.{3}, .f32), 0, [3]i64{ 1, 1, 1 }, &.{ [1]f32{0}, [1]f32{1}, [1]f32{2} } },
            .{ [10]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }, Shape.init(.{10}, .f32), 0, [2]i64{ 1, 9 }, &.{ [1]f32{0}, [9]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 } } },
            .{ [4][3]f32{ .{ 0, 1, 2 }, .{ 3, 4, 5 }, .{ 6, 7, 8 }, .{ 9, 10, 11 } }, Shape.init(.{ 4, 3 }, .f32), 0, [2]i64{ 1, 3 }, &.{ [1][3]f32{.{ 0, 1, 2 }}, [3][3]f32{ .{ 3, 4, 5 }, .{ 6, 7, 8 }, .{ 9, 10, 11 } } } },
            .{ [2][6]f32{ .{ 0, 1, 2, 3, 4, 5 }, .{ 6, 7, 8, 9, 10, 11 } }, Shape.init(.{ 2, 6 }, .f32), 1, [2]i64{ 2, 4 }, &.{ [2][2]f32{ .{ 0, 1 }, .{ 6, 7 } }, [2][4]f32{ .{ 2, 3, 4, 5 }, .{ 8, 9, 10, 11 } } } },
        }) |testcase| {
            const x_data, const x_shape, const ax, const args, const expectation = testcase;
            const x: Tensor = .fromShape(x_shape);

            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._split, .{ x, ax, &args }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&x_data));
            defer x_buffer.deinit();

            const res = try std.testing.allocator.alloc(zml.Buffer, expectation.len);
            defer std.testing.allocator.free(res);
            var runner = try exe.runner(std.testing.allocator);
            defer runner.deinit(std.testing.allocator);
            runner.run(std.testing.io, .{x_buffer}, res, .{ .wait = true });
            defer for (res) |*buffer| buffer.deinit();

            inline for (expectation, 0..) |expected, i| {
                try std.testing.expectEqual(expected, try res[i].getValue(@TypeOf(expected), std.testing.io));
            }
        }
    }

    /// Updates a slice of the input Tensor along a specific axis using the given 'update' Tensor, with a start offset known at runtime.
    /// Note this is the untagged api, if you have tags, you should use dynamicUpdateSlice directly.
    pub fn dynamicUpdateSlice1d(self: Tensor, update: Tensor, axis_: i64, offset: Tensor) Tensor {
        const placeholder = Tensor.scalar(0, .i32);
        var start_indices: [constants.MAX_RANK]Tensor = @splat(placeholder);
        start_indices[self.axis(axis_)] = offset;
        return self.dynamicUpdateSlice(start_indices[0..self.rank()], update);
    }

    /// Updates a part of the input Tensor using the given 'update' Tensor, with runtime known offsets.
    ///
    /// The offsets are specified similarly to the dynamicSlice api.
    /// It's semantically equivalent to:
    /// self.dynamicSlice(offsets_) := update
    /// Examples:
    /// ```
    /// Tensor(.{ .a = 2, .b = 5 }).dynamicUpdateSlice(.{ .a = scalar(1, .i32) }, Tensor(.{ .b = 5 }));
    /// ```
    pub fn dynamicUpdateSlice(self: Tensor, offset_: anytype, update_: Tensor) Tensor {
        // TODO: add updateSlice for when the offset isn't dynamic
        stdx.debug.assert(self.dtype() == update_.dtype(), "dynamicUpdateSlice expects input and 'update_' tensors to be of the same type, got {} and {}", .{ self.dtype(), update_.dtype() });

        const offset, const offset_tags = Shape.parseStruct(Tensor, offset_);
        // log.debug("offset: {any}, offset_tags: {any}", .{ offset, offset_tags });
        for (offset.constSlice(), 0..) |start_idx, i| {
            stdx.debug.assert(start_idx.rank() == 0, "dynamicUpdateSlice expects 'offset_' tensor ranks to be equal to 0, got {} at index {}", .{ start_idx.rank(), i });
        }

        const tagged_api = update_._shape.isFullyTagged() and self._shape.isFullyTagged() and offset_tags.len > 0;
        // When using tags, we can safely insert axis with a 1-dim.
        // the offset into the inserted axis will need to be specified through indices.
        var update = update_;
        if (tagged_api) {
            // Check that all update tags are known.
            for (update._shape._tags.constSlice()) |t| {
                stdx.debug.assert(self._shape.hasTag(t) != null, "dynamicUpdateSlice expects 'update_' tensor tags to be a subset of input tensor tags but {s} is missing (input shape is {f})", .{ t, self._shape });
            }

            var update_shape = self._shape;
            var prev_ax: i8 = -1;
            for (self._shape.tags(), 0..) |t, self_ax| {
                if (update._shape.hasTag(t)) |up_ax| {
                    stdx.debug.assert(up_ax == prev_ax + 1, "dynamicUpdateSlice expects 'update_' and input tensor axis to have the same order, got {f} and {f}. (hint: you need to explicitly transpose 'update_')", .{ update_, self });

                    update_shape._dims.set(self_ax, update.dim(up_ax));
                    prev_ax = up_ax;
                } else {
                    update_shape._dims.set(self_ax, 1);
                }
            }
            update = update.reshape(update_shape);
        }

        stdx.debug.assert(self.rank() == update.rank(), "dynamicUpdateSlice expects input and computed update tensors to have the same rank, got {f} and {f}", .{ self, update });

        for (self.dims(), update.dims(), 0..) |self_d, up_d, ax| {
            const t = self._shape.debugTag(ax);
            stdx.debug.assert(up_d <= self_d, "dynamicUpdateSlice expects 'update_' dimensions to be less than or equal to their corresponding dimension in input tensor, got {} and {} for axis .{s}", .{ up_d, self_d, t });

            if (tagged_api and up_d < self_d) {
                const axis_has_offset = std.mem.indexOfScalar(Shape.Tag, offset_tags.constSlice(), self._shape._tags.get(ax)) != null;

                stdx.debug.assert(axis_has_offset, "dynamicUpdateSlice expects 'update_' dimensions to be equal to their corresponding dimension in input tensor, got {} and {} for axis .{s} (hint: you need to provide an offset)", .{ up_d, self_d, t });
            }
        }

        const idx_dtype = if (offset.len > 0) offset.get(0).dtype() else .i32;
        const zero = Tensor.scalar(0, idx_dtype).value();
        var offset_values: [constants.MAX_RANK]*const mlir.Value = undefined;
        if (offset_tags.len == 0) {
            // Without offset tags we need the same number of offset than rank.
            stdx.debug.assert(self.rank() == offset.len, "dynamicUpdateSlice expects input tensor rank and 'offset_' length to be equal, got {} and {}", .{ self.rank(), offset.len });

            for (offset.constSlice(), 0..) |idx, i| {
                offset_values[i] = idx.value();
            }
        } else {
            // If an axis isn't specified, update the full slice.
            // This is only allowed when using tagged sliced.
            offset_values = @splat(zero);
            for (offset.constSlice(), offset_tags.constSlice()) |start, t| {
                const a = self._shape.hasTag(t) orelse stdx.debug.panic("dynamicUpdateSlice expects input tensor to have tags used in 'offset_' but {s} is missing (input shape is {f})", .{ t, self._shape });
                offset_values[a] = start.value();
            }
        }

        const op = stablehlo.dynamic_update_slice(
            mlirCtx(),
            self.value(),
            update.value(),
            offset_values[0..self.rank()],
            currentLoc(),
        ).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    test dynamicUpdateSlice {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        {
            const x = Tensor.init(.{10}, .f32).withTags(.{.a});
            const y = Tensor.init(.{2}, .f32).withTags(.{.a});
            const ids: Tensor = .init(.{}, .i32);
            const forward = struct {
                pub fn _fwd(x_: Tensor, idx_: struct { a: Tensor }, y_: Tensor) Tensor {
                    return x_.dynamicUpdateSlice(idx_, y_);
                }
            }._fwd;
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, forward, .{ x, .{ .a = ids }, y }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[10]f32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }));
            defer x_buffer.deinit();
            var y_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, y.shape(), std.mem.sliceAsBytes(&[2]f32{ -1, -1 }));
            defer y_buffer.deinit();
            var ids_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, ids.shape(), std.mem.sliceAsBytes(&[1]i32{4}));
            defer ids_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, .{ .a = ids_buffer }, y_buffer });
            defer res.deinit();

            try std.testing.expectEqual([10]f32{ 0, 1, 2, 3, -1, -1, 6, 7, 8, 9 }, try res.getValue([10]f32, std.testing.io));
        }

        {
            // Updates 2D, tagged api
            const x = Tensor.init(.{ 2, 5 }, .f32).withTags(.{ .a, .b });
            const y = Tensor.init(.{2}, .f32).withTags(.{.a});
            const ids: Tensor = .init(.{}, .i32);
            const forward = struct {
                pub fn _fwd(x_: Tensor, idx_: Tensor, y_: Tensor) Tensor {
                    return x_.dynamicUpdateSlice(.{ .b = idx_ }, y_);
                }
            }._fwd;
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, forward, .{ x, ids, y }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[2][5]f32{ .{ 0, 1, 2, 3, 4 }, .{ 5, 6, 7, 8, 9 } }));
            defer x_buffer.deinit();
            var y_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, y.shape(), std.mem.sliceAsBytes(&[2]f32{ -1, -1 }));
            defer y_buffer.deinit();
            var ids_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, ids.shape(), std.mem.sliceAsBytes(&[1]i32{3}));
            defer ids_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, ids_buffer, y_buffer });
            defer res.deinit();

            try std.testing.expectEqualDeep(
                [2][5]f32{ .{ 0, 1, 2, -1, 4 }, .{ 5, 6, 7, -1, 9 } },
                try res.getValue([2][5]f32, std.testing.io),
            );
        }

        {
            // Updates 2D slice, un-tagged api. Note that `y` needs to have a 1 dimension axis.
            const x: Tensor = .init(.{ 2, 5 }, .f32);
            const y: Tensor = .init(.{ 2, 1 }, .f32);
            const ids: Tensor = .init(.{}, .i32);
            const forward = struct {
                pub fn _fwd(x_: Tensor, idx_: Tensor, y_: Tensor) Tensor {
                    return x_.dynamicUpdateSlice(.{ zml.Tensor.scalar(0, .i32), idx_ }, y_);
                }
            }._fwd;
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, forward, .{ x, ids, y }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[2][5]f32{ .{ 0, 1, 2, 3, 4 }, .{ 5, 6, 7, 8, 9 } }));
            defer x_buffer.deinit();
            var y_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, y.shape(), std.mem.sliceAsBytes(&[2][1]f32{ .{-1}, .{-1} }));
            defer y_buffer.deinit();
            var ids_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, ids.shape(), std.mem.sliceAsBytes(&[1]i32{3}));
            defer ids_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, ids_buffer, y_buffer });
            defer res.deinit();

            try std.testing.expectEqualDeep(
                [2][5]f32{ .{ 0, 1, 2, -1, 4 }, .{ 5, 6, 7, -1, 9 } },
                res.getValue([2][5]f32, std.testing.io),
            );
        }

        {
            // Updates 2D, partial update
            const x = Tensor.init(.{ 2, 5 }, .f32).withTags(.{ .a, .b });
            const y = Tensor.init(.{1}, .f32).withTags(.{.a});
            const idx_a: Tensor = .init(.{}, .i32);
            const idx_b: Tensor = .init(.{}, .i32);
            const forward = struct {
                pub fn _fwd(x_: Tensor, idx_: struct { a: Tensor, b: Tensor }, y_: Tensor) Tensor {
                    return x_.dynamicUpdateSlice(idx_, y_);
                }
            }._fwd;
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, forward, .{ x, .{ .a = idx_a, .b = idx_b }, y }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[2][5]f32{ .{ 0, 1, 2, 3, 4 }, .{ 5, 6, 7, 8, 9 } }));
            defer x_buffer.deinit();
            var y_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, y.shape(), std.mem.sliceAsBytes(&[1]f32{-1}));
            defer y_buffer.deinit();
            var idx_a_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, idx_a.shape(), std.mem.sliceAsBytes(&[1]i32{1}));
            defer idx_a_buffer.deinit();
            var idx_b_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, idx_b.shape(), std.mem.sliceAsBytes(&[1]i32{3}));
            defer idx_b_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, .{ .a = idx_a_buffer, .b = idx_b_buffer }, y_buffer });
            defer res.deinit();

            try std.testing.expectEqualDeep(
                [2][5]f32{ .{ 0, 1, 2, 3, 4 }, .{ 5, 6, 7, -1, 9 } },
                res.getValue([2][5]f32, std.testing.io),
            );
        }

        {
            // Updates 2D, partial update, un-tagged api.
            const x: Tensor = .init(.{ 2, 5 }, .f32);
            const y: Tensor = .init(.{ 1, 1 }, .f32);
            const idx_a: Tensor = .init(.{}, .i32);
            const idx_b: Tensor = .init(.{}, .i32);
            const forward = struct {
                pub fn _fwd(x_: Tensor, idx_: [2]Tensor, y_: Tensor) Tensor {
                    return x_.dynamicUpdateSlice(&idx_, y_);
                }
            }._fwd;
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, forward, .{ x, .{ idx_a, idx_b }, y }, platform, .{});
            defer exe.deinit();

            var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[2][5]f32{ .{ 0, 1, 2, 3, 4 }, .{ 5, 6, 7, 8, 9 } }));
            defer x_buffer.deinit();
            var y_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, y.shape(), std.mem.sliceAsBytes(&[1][1]f32{.{-1}}));
            defer y_buffer.deinit();
            var idx_a_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, idx_a.shape(), std.mem.sliceAsBytes(&[1]i32{1}));
            defer idx_a_buffer.deinit();
            var idx_b_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, idx_b.shape(), std.mem.sliceAsBytes(&[1]i32{3}));
            defer idx_b_buffer.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, .{ idx_a_buffer, idx_b_buffer }, y_buffer });
            defer res.deinit();

            try std.testing.expectEqualDeep(
                [2][5]f32{ .{ 0, 1, 2, 3, 4 }, .{ 5, 6, 7, -1, 9 } },
                res.getValue([2][5]f32, std.testing.io),
            );
        }
    }

    /// Returns a Tensor containing the element-wise result of the given 'cmp' comparison between the two input Tensors.
    pub fn cmp(self: Tensor, direction: stablehlo.ComparisonDirectionAttr.Direction, other: Tensor) Tensor {
        stdx.debug.assert(self.dtype() == other.dtype(), "cmp expects input tensors to be of the same type, got {t} and {t}", .{ self.dtype(), other.dtype() });

        if (self.rank() == 0 and other.rank() != 0) return self.broadcast(other._shape, &.{}).cmp(direction, other);
        if (self.rank() != 0 and other.rank() == 0) return self.cmp(direction, other.broadcast(self._shape, &.{}));

        stdx.debug.assert(self._shape.eql(other._shape), "cmp expects input tensor shapes to match, got {f} and {f}", .{ self._shape, other._shape });

        const op = stablehlo.compare(
            mlirCtx(),
            self.value(),
            other.value(),
            stablehlo.ComparisonDirectionAttr.get(mlirCtx(), .{ .value = direction }).value(),
            getComparisonType(mlirCtx(), self.dtype()).value(),
            currentLoc(),
        ).appendTo(currentBlock());

        return _result(self._shape.withDtype(.bool), op.result(0));
    }

    /// For each vector in the input tensor,
    /// creates a diagonal-matrix where diagonal values are set to the vector values.
    pub fn toDiagonal(self: Tensor, axis_: anytype, new_tags: [2]@EnumLiteral()) Tensor {
        stdx.debug.assert(self.rank() < constants.MAX_RANK - 1, "toDiagonal expects input up to {d} rank, got {f}", .{ constants.MAX_RANK - 1, self });
        const a = self.axis(axis_);
        const d = self.dim(a);
        const p = self.shape()._sharding.partition.get(a);
        var res_shape = self._shape;
        res_shape._dims.replaceRange(a, 1, &.{ d, d }) catch unreachable;
        res_shape._tags.replaceRange(a, 1, &.{ @tagName(new_tags[0]), @tagName(new_tags[1]) }) catch unreachable;

        res_shape._sharding.partition = res_shape._sharding.partition.insert(a, p);

        const values = self.insertAxes(a + 1, .{new_tags[1]}).broad(res_shape);
        const zeros = Tensor.constant(self.dtype().zero()).broad(res_shape);

        const x = Tensor.iota(res_shape, a);
        const y = Tensor.iota(res_shape, a + 1);
        var res = x.cmp(.EQ, y).select(values, zeros);
        res._shape = res_shape;
        return res;
    }

    test toDiagonal {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _toDiag(input: Tensor) Tensor {
                const res = input.toDiagonal(-1, .{ .x, .y });
                std.debug.assert(res.dim(.x) == input.dim(-1));
                std.debug.assert(res.dim(.y) == input.dim(-1));
                return res;
            }
        };

        const x: Tensor = .init(.{ 2, 2 }, .u8);
        var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._toDiag, .{x}, platform, .{});
        defer exe.deinit();

        var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[2][2]u8{ .{ 1, 2 }, .{ 3, 4 } }));
        defer x_buffer.deinit();

        var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
        defer res.deinit();

        try std.testing.expectEqual(
            [2][2][2]u8{
                .{ .{ 1, 0 }, .{ 0, 2 } },
                .{ .{ 3, 0 }, .{ 0, 4 } },
            },
            try res.getValue([2][2][2]u8, std.testing.io),
        );
    }

    /// For each matrix specified by the two axes, returns the lower triangular part of it.
    /// The other elements are set to 0.
    /// Usage: `.{ .b = 32, .w = 20, .h = 20 }.triangular(.{ .w, .h}, 0);`
    ///
    /// * if `num_diagonals` is set to 0, the diagonal is not modified.
    /// * if set to -1, the diagonal is set to 0
    /// * if set to n, the n "quasi diagonal" above the diagonal are conserved.
    ///
    /// To get the upper triangular part, swap the order of axes:
    /// `.{ .b = 32, .w = 20, .h = 20 }.triangular(.{ .h, .w }, 0);`
    pub fn triangular(self: Tensor, axes_: anytype, num_diagonals: i32) Tensor {
        stdx.debug.assertComptime(stdx.meta.isTuple(@TypeOf(axes_)) and axes_.len == 2, "triangular expects exactly two axes to work on.", .{});
        const _axes = self.axes(axes_);

        const x = Tensor.iota(self.shape(), _axes.get(0));
        const y = Tensor.iota(self.shape(), _axes.get(1));

        const zeros = Tensor.constant(self.dtype().zero()).broad(self.shape());
        return x.addConstant(num_diagonals).cmp(.GE, y).select(self, zeros);
    }

    test triangular {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const Local = struct {
            pub fn _tri(input: Tensor, num_diagonals: i32) Tensor {
                return input.triangular(.{ -2, -1 }, num_diagonals);
            }
        };

        const x: Tensor = .init(.{ 3, 3 }, .u8);

        var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[3][3]u8{
            .{ 1, 1, 1 },
            .{ 1, 1, 1 },
            .{ 1, 1, 1 },
        }));
        defer x_buffer.deinit();

        {
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._tri, .{ x, 0 }, platform, .{});
            defer exe.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
            defer res.deinit();

            try std.testing.expectEqual(
                [3][3]u8{
                    .{ 1, 0, 0 },
                    .{ 1, 1, 0 },
                    .{ 1, 1, 1 },
                },
                try res.getValue([3][3]u8, std.testing.io),
            );
        }
        {
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._tri, .{ x, 1 }, platform, .{});
            defer exe.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
            defer res.deinit();

            try std.testing.expectEqual(
                [3][3]u8{
                    .{ 1, 1, 0 },
                    .{ 1, 1, 1 },
                    .{ 1, 1, 1 },
                },
                try res.getValue([3][3]u8, std.testing.io),
            );
        }
        {
            var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._tri, .{ x, -1 }, platform, .{});
            defer exe.deinit();

            var res = try exe.eval(std.testing.allocator, std.testing.io, .{x_buffer});
            defer res.deinit();

            try std.testing.expectEqual(
                [3][3]u8{
                    .{ 0, 0, 0 },
                    .{ 1, 0, 0 },
                    .{ 1, 1, 0 },
                },
                try res.getValue([3][3]u8, std.testing.io),
            );
        }
    }

    /// For each element at index `i`, if `bool_tensor[i] == true`, `output[i] = on_true[i]`
    /// otherwise, if `bool_tensor[i] == false`, `output[i] = on_false[i]`
    pub fn select(bool_tensor: Tensor, on_true: Tensor, on_false: Tensor) Tensor {
        stdx.debug.assert(bool_tensor.dtype() == .bool, "select expects input tensor type to be a boolean, got {}", .{bool_tensor.dtype()});
        stdx.debug.assert(on_true.dtype() == on_false.dtype(), "select expects 'on_true' and 'on_false' tensor types to be equal, got {} and {}", .{ on_true.dtype(), on_false.dtype() });

        if (bool_tensor.rank() != 0 and on_true.rank() == 0) {
            return bool_tensor.select(on_true.broad(bool_tensor.shape()), on_false);
        }
        if (bool_tensor.rank() != 0 and on_false.rank() == 0) {
            return bool_tensor.select(on_true, on_false.broad(bool_tensor.shape()));
        }

        stdx.debug.assert(bool_tensor._shape.eqlDims(on_true._shape), "select expects input tensor and 'on_true' tensor dimensions to match, got {f} and {f}", .{ bool_tensor._shape, on_true._shape });
        stdx.debug.assert(bool_tensor._shape.eqlDims(on_false._shape), "select expects input tensor and 'on_false' tensor dimensions to match, got {f} and {f}", .{ bool_tensor._shape, on_false._shape });

        const op = stablehlo.select(
            mlirCtx(),
            bool_tensor.value(),
            on_true.value(),
            on_false.value(),
            currentLoc(),
        ).appendTo(currentBlock());

        return _result(on_true._shape, op.result(0));
    }

    pub fn mask(x: Tensor, pred: Tensor, mask_value: anytype) Tensor {
        return pred.broad(x.shape()).select(x, .scalar(mask_value, x.dtype()));
    }

    /// Returns a Tensor containing the element-wise not logical operation of the input Tensor.
    pub fn not(self: Tensor) Tensor {
        const op = stablehlo.not(mlirCtx(), self.value(), currentLoc()).appendTo(currentBlock());
        return _result(self._shape, op.result(0));
    }

    /// Returns a Tensor containing boolean indicating if there is a non-zero value over the given axis.
    pub fn any(self: Tensor, axis_: anytype) Tensor {
        const pred = self.cmp(.NE, Tensor.constant(self.dims(), self.dtype().zero()));
        return ops.reduce(
            .{pred},
            .{Tensor.scalar(false, .bool)},
            &.{self.axis(axis_)},
            struct {
                pub fn acc(args: ops.ReduceArgs) Tensor {
                    return args.left.logical(.OR, args.right);
                }
            }.acc,
            .{},
        )[0];
    }

    /// Returns a Tensor containing boolean indicating if there is a non-zero value over the given axis.
    pub fn all(self: Tensor, axis_: anytype) Tensor {
        const pred = if (self.dtype() == .bool) self else self.cmp(.NE, Tensor.scalar(0, self.dtype()));
        return ops.reduce(
            .{pred},
            .{Tensor.scalar(true, .bool)},
            &.{self.axis(axis_)},
            struct {
                pub fn acc(args: ops.ReduceArgs) Tensor {
                    return args.left.logical(.AND, args.right);
                }
            }.acc,
            .{},
        )[0];
    }

    /// Given a set of N vectors of lengths A, B, C, D,
    /// returns N tensors of rank N, and shape (A, B, C, D).
    /// For any coordinate (a, b, c, d), we have:
    ///
    /// - res[0][a, b, c, d] == A[a]
    /// - res[1][a, b, c, d] == B[b]
    /// - res[2][a, b, c, d] == C[c]
    /// - res[3][a, b, c, d] == D[d]
    ///
    /// This is implemented with broadcasting, so typically it won't copy.
    /// In Pytorch/Numpy this is know as `meshgrid` with "ij" mode.
    /// See `zml.torch.meshgrid` for the "xy" mode.
    pub fn cartesianProduct(comptime N: u3, vectors: [N]Tensor) [N]Tensor {
        var out: @TypeOf(vectors) = undefined;
        _cartesianProduct(&vectors, &out);
        return out;
    }

    fn _cartesianProduct(vectors: []const Tensor, out: []Tensor) void {
        stdx.debug.assert(vectors.len >= 1, "cartesianProduct expects at least one input.", .{});
        stdx.debug.assert(vectors.len < constants.MAX_RANK, "cartesianProduct expects at most {} input vectors, received {} !", .{ constants.MAX_RANK - 1, vectors.len });
        for (vectors) |x| {
            stdx.debug.assert(x.rank() <= 1, "cartesianProduct expects 0 or 1 rank input vectors. Got: {any}", .{vectors});
            stdx.debug.assert(vectors[0].dtype() == x.dtype(), "cartesianProduct expects input vectors to have all the same dtype. Got: {any}", .{vectors});
        }

        var res_shape = Shape.init(.{}, vectors[0].dtype());
        for (vectors) |x| {
            if (x.rank() == 0) {
                res_shape = res_shape.appendDim(1, null);
            } else {
                res_shape = res_shape.appendDim(x.dim(0), x.shape().tag(0));
            }
        }

        for (out, vectors, 0..) |*o, x, i| {
            o.* = x.broadcast(res_shape, &[1]i64{@intCast(i)});
        }
    }

    test cartesianProduct {
        const zml = @import("core.zig");
        const platform = zml.testing.env();

        const x: Tensor = .init(.{6}, .i32);
        const y: Tensor = .init(.{4}, .i32);

        const Local = struct {
            pub fn _cartesianProduct2(a: Tensor, b: Tensor) [2]Tensor {
                return cartesianProduct(2, .{ a, b });
            }
        };

        var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._cartesianProduct2, .{ x, y }, platform, .{});
        defer exe.deinit();

        var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[_]i32{ 0, 1, 2, 3, 4, 5 }));
        defer x_buffer.deinit();
        var y_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, y.shape(), std.mem.sliceAsBytes(&[_]i32{ 0, 1, 2, 3 }));
        defer y_buffer.deinit();

        var xs: zml.Buffer = undefined;
        var ys: zml.Buffer = undefined;
        var runner = try exe.runner(std.testing.allocator);
        defer runner.deinit(std.testing.allocator);
        runner.run(std.testing.io, .{ x_buffer, y_buffer }, .{ &xs, &ys }, .{ .wait = true });
        defer xs.deinit();
        defer ys.deinit();

        try std.testing.expectEqualSlices(i64, &.{ 6, 4 }, xs.shape().dims());
        try std.testing.expectEqualSlices(i64, &.{ 6, 4 }, ys.shape().dims());
        try std.testing.expectEqualDeep(
            [6][4]i32{
                .{ 0, 0, 0, 0 },
                .{ 1, 1, 1, 1 },
                .{ 2, 2, 2, 2 },
                .{ 3, 3, 3, 3 },
                .{ 4, 4, 4, 4 },
                .{ 5, 5, 5, 5 },
            },
            try xs.getValue([6][4]i32, std.testing.io),
        );
        try std.testing.expectEqualDeep(
            [6][4]i32{
                .{ 0, 1, 2, 3 },
                .{ 0, 1, 2, 3 },
                .{ 0, 1, 2, 3 },
                .{ 0, 1, 2, 3 },
                .{ 0, 1, 2, 3 },
                .{ 0, 1, 2, 3 },
            },
            try ys.getValue([6][4]i32, std.testing.io),
        );
    }

    pub fn rollRight1d(self: Tensor, axis_: anytype, shift: i64) Tensor {
        const a = self.axis(axis_);
        const n = self.dim(a);
        const k = @mod(shift, n); // normalize shift to [0, n)
        if (k == 0) return self;
        return Tensor.concatenate(&.{
            self.slice(a, .{ .start = n - k, .end = n }),
            self.slice(a, .{ .start = 0, .end = n - k }),
        }, a);
    }

    /// Given a set of N vectors of lengths A, B, C, D,
    /// returns 1 tensors of rank N+1, and shape (A, B, C, D, N).
    /// For any coordinate (a, b, c, d), we have:
    ///
    /// - res[a, b, c, d] == (A[a], B[b], C[c], D[d])
    pub fn cartesianProductStacked(vectors: []const Tensor) Tensor {
        var out: stdx.BoundedArray(Tensor, constants.MAX_RANK) = .{ .buffer = undefined, .len = vectors.len };
        _cartesianProduct(vectors, out.slice());

        return Tensor.stack(out.constSlice(), .last, .coord);
    }

    test cartesianProductStacked {
        const zml = @import("core.zig");
        const platform = zml.testing.env();
        const x: Tensor = .init(.{6}, .i32);
        const y: Tensor = .init(.{4}, .i32);

        const Local = struct {
            pub fn _fwd(a: Tensor, b: Tensor) Tensor {
                return cartesianProductStacked(&.{ a, b });
            }
        };

        var exe = try zml.module.compile(std.testing.allocator, std.testing.io, Local._fwd, .{ x, y }, platform, .{});
        defer exe.deinit();

        var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&[_]i32{ 0, 1, 2, 3, 4, 5 }));
        defer x_buffer.deinit();
        var y_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, y.shape(), std.mem.sliceAsBytes(&[_]i32{ 0, 1, 2, 3 }));
        defer y_buffer.deinit();

        var z = try exe.eval(std.testing.allocator, std.testing.io, .{ x_buffer, y_buffer });
        defer z.deinit();

        try std.testing.expectEqualDeep(
            [6][4][2]i32{
                .{ .{ 0, 0 }, .{ 0, 1 }, .{ 0, 2 }, .{ 0, 3 } },
                .{ .{ 1, 0 }, .{ 1, 1 }, .{ 1, 2 }, .{ 1, 3 } },
                .{ .{ 2, 0 }, .{ 2, 1 }, .{ 2, 2 }, .{ 2, 3 } },
                .{ .{ 3, 0 }, .{ 3, 1 }, .{ 3, 2 }, .{ 3, 3 } },
                .{ .{ 4, 0 }, .{ 4, 1 }, .{ 4, 2 }, .{ 4, 3 } },
                .{ .{ 5, 0 }, .{ 5, 1 }, .{ 5, 2 }, .{ 5, 3 } },
            },
            try z.getValue([6][4][2]i32, std.testing.io),
        );
    }

    /// Smoothly bounds `x` to (-cap, cap).
    pub fn softcap(x: Tensor, cap: f32) Tensor {
        return x.divByConst(cap).tanh().scale(cap);
    }

    fn binaryOp(
        op_name: []const u8,
        op_fn: fn (*mlir.Context, *const mlir.Value, *const mlir.Value, *const mlir.Location) *mlir.Operation,
    ) fn (Tensor, Tensor) Tensor {
        return struct {
            pub fn binaryOpHelper(self: Tensor, other: Tensor) Tensor {
                stdx.debug.assert(self.dtype() == other.dtype(), "{s} expects tensor to be of same type, got {f} and {f}", .{ op_name, self, other });

                if (self.rank() == 0 and other.rank() != 0) {
                    return binaryOpHelper(self.broad(other._shape), other);
                }

                if (self.rank() != 0 and other.rank() == 0) {
                    return binaryOpHelper(self, other.broad(self._shape));
                }

                var other_ = other;
                var same_shape = self._shape.eql(other._shape);
                if (!same_shape and std.mem.eql(Shape.Tag, self._shape.tags(), other._shape.tags()) and other._shape.canBroadcastTo(self._shape)) {
                    // Only a restrictive version of broadcasting is allowed here, where all the tags matches already.
                    // Typical use case: `x.div(x.sum(.a))`
                    same_shape = true;
                    other_ = other.broad(self._shape);
                }

                stdx.debug.assert(same_shape, "{s} expects tensor shapes to match, got {f} and {f}", .{ op_name, self._shape, other._shape });

                const ret = @call(.auto, op_fn, .{ mlirCtx(), self.value(), other_.value(), mlir.Location.unknown(mlirCtx()) }).appendTo(currentBlock());
                return _result(self._shape, ret.result(0));
            }
        }.binaryOpHelper;
    }

    /// Insert code that will print the content of the given buffer at runtime.
    /// Use the name parameter to differentiate different print calls in the output.
    /// Only for debug purpose, it inserts device to host synchronization
    /// so it will slow down the program execution.
    pub fn print(input: Tensor, name: []const u8) void {
        const ctx = Compiler.current();
        const full_name = std.fmt.allocPrint(ctx.arena.allocator(), "{s}: {f}", .{ name, input.shape() }) catch @panic("OOM");
        defer ctx.arena.allocator().free(full_name);
        switch (ctx.platform.target) {
            .cpu, .cuda, .rocm, .metal => {
                ops.manualComputation((struct {
                    input: Tensor,
                    name: []const u8,

                    fn body(body_ctx: @This(), _: void) void {
                        ops.customCall("zml$print", body_ctx.input, {}, .{ .name = body_ctx.name }, .{ .has_side_effect = true });
                    }
                }).body, .{ .input = input, .name = full_name }, {}, ctx.platform.replicated_mesh, .{ .in_specs = .{ .input = .replicated } });
            },
            .oneapi, .neuron, .furiosa, .tpu => {},
        }
    }

    fn mlirCtx() *mlir.Context {
        return Compiler.current().mlir_ctx;
    }

    fn currentLoc() *const mlir.Location {
        return Compiler.current().location;
    }

    fn currentBlock() *mlir.Block {
        return Compiler.current().currentScope().block;
    }
};

fn initPoolArg(rank: usize, data: []const i64) [constants.MAX_RANK]i64 {
    // TODO use shape
    var result: [constants.MAX_RANK]i64 = @splat(1);
    const start = rank - data.len;
    @memcpy(result[start .. start + data.len], data);
    return result;
}

fn getPoolResDims(dt: DataType, in_dims: []const i64, base_dilations: @Vector(constants.MAX_RANK, i64), padding: []const i64, window_dimensions: @Vector(constants.MAX_RANK, i64), window_dilations: @Vector(constants.MAX_RANK, i64), window_strides: @Vector(constants.MAX_RANK, i64)) Shape {
    // TODO use shape
    var input_dims: [constants.MAX_RANK]i64 = @splat(1);
    @memcpy(input_dims[0..in_dims.len], in_dims);

    const input_dims_: @Vector(constants.MAX_RANK, i64) = input_dims;
    const splat_one: @Vector(constants.MAX_RANK, i64) = @splat(1);
    const dilated_input_shape: @Vector(constants.MAX_RANK, i64) = (input_dims_ - splat_one) * base_dilations + splat_one;
    var pad_slice0: @Vector(constants.MAX_RANK, i64) = @splat(padding[0]);
    var pad_slice1: @Vector(constants.MAX_RANK, i64) = @splat(padding[0]);
    if (padding.len > 1) {
        var idx: usize = 0;
        while (idx < in_dims.len * 2) : (idx += 2) {
            pad_slice0[idx / 2] = padding[idx];
            pad_slice1[idx / 2] = padding[idx + 1];
        }
    }
    const padded_input_shape: @Vector(constants.MAX_RANK, i64) = pad_slice0 + dilated_input_shape + pad_slice1;
    const dilated_window_shape = (window_dimensions - splat_one) * window_dilations + splat_one;
    const dims = @divFloor(padded_input_shape - dilated_window_shape, window_strides) + splat_one;
    const dims_arr: [constants.MAX_RANK]i64 = @bitCast(dims);
    return Shape.init(dims_arr[0..in_dims.len], dt);
}

fn getComparisonType(ctx: *mlir.Context, dtype: DataType) *const stablehlo.CompareTypeAttr {
    return .get(ctx, .{ .value = switch (dtype.class()) {
        .bool => .UNSIGNED,
        .integer => if (dtype.isSignedInt()) .SIGNED else .UNSIGNED,
        .float => .FLOAT,
        .complex => @panic("Can't compare complex numbers"),
    } });
}

test "Tensor.maxPool1d" {
    const zml = @import("core.zig");
    const platform = zml.testing.env();

    const MaxPool = struct {
        pub fn _fwd(x: zml.Tensor) Tensor.ArgMaxRes {
            return x.maxPool1d(.{
                .window_dimensions = 3,
                .window_strides = 2,
            });
        }
    };

    var data: [20]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @floatFromInt(i);

    const x: Tensor = .init(.{ 2, 2, 5 }, .f32);

    var exe = try zml.module.compile(std.testing.allocator, std.testing.io, MaxPool._fwd, .{x}, platform, .{});
    defer exe.deinit();

    var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&data));
    defer x_buffer.deinit();

    var result: zml.Bufferized(Tensor.ArgMaxRes) = undefined;
    var runner = try exe.runner(std.testing.allocator);
    defer runner.deinit(std.testing.allocator);
    runner.run(std.testing.io, .{x_buffer}, .{&result}, .{ .wait = true });
    defer result.values.deinit();
    defer result.indices.deinit();

    try zml.testing.expectEqualShapes(.init(.{ 2, 2, 2 }, .f32), result.values.shape());
    try zml.testing.expectEqualShapes(.init(.{ 2, 2, 2 }, .i32), result.indices.shape());
    try std.testing.expectEqualDeep(
        [2][2][2]f32{
            .{ .{ 2, 4 }, .{ 7, 9 } },
            .{ .{ 12, 14 }, .{ 17, 19 } },
        },
        result.values.getValue([2][2][2]f32, std.testing.io),
    );
}

test "Tensor.maxPool2d" {
    const zml = @import("core.zig");
    const platform = zml.testing.env();

    const MaxPool = struct {
        pub fn _fwd(x: Tensor) Tensor.ArgMaxRes {
            return x.maxPool2d(.{
                .window_dimensions = .{ 3, 2 },
                .window_strides = .{ 2, 1 },
            });
        }
    };

    var data: [100]f32 = undefined;
    for (&data, 0..) |*v, i| v.* = @floatFromInt(i);

    const x: Tensor = .init(.{ 2, 2, 5, 5 }, .f32);

    var exe = try zml.module.compile(std.testing.allocator, std.testing.io, MaxPool._fwd, .{x}, platform, .{});
    defer exe.deinit();

    var x_buffer: zml.Buffer = try .fromBytes(std.testing.io, platform, x.shape(), std.mem.sliceAsBytes(&data));
    defer x_buffer.deinit();

    var result: zml.Bufferized(Tensor.ArgMaxRes) = undefined;
    var runner = try exe.runner(std.testing.allocator);
    defer runner.deinit(std.testing.allocator);
    runner.run(std.testing.io, .{x_buffer}, .{&result}, .{ .wait = true });
    defer result.values.deinit();
    defer result.indices.deinit();

    try zml.testing.expectEqualShapes(Shape.init(.{ 2, 2, 2, 4 }, .f32), result.values.shape());
    try zml.testing.expectEqualShapes(Shape.init(.{ 2, 2, 2, 4 }, .i32), result.indices.shape());
    var buffer: [2][2][2][4]f32 = undefined;
    _ = try result.values.toSlice(std.testing.io, .init(result.values.shape(), std.mem.asBytes(&buffer)));
    try std.testing.expectEqualDeep(
        [2][2][2][4]f32{
            .{
                .{ .{ 11, 12, 13, 14 }, .{ 21, 22, 23, 24 } },
                .{ .{ 36, 37, 38, 39 }, .{ 46, 47, 48, 49 } },
            },
            .{
                .{ .{ 61, 62, 63, 64 }, .{ 71, 72, 73, 74 } },
                .{ .{ 86, 87, 88, 89 }, .{ 96, 97, 98, 99 } },
            },
        },
        buffer,
    );
}

fn _parseGatherCoord(self: Tensor, axes_: anytype) struct { bool, stdx.BoundedArray(u3, constants.MAX_RANK) } {
    const AxesT = @TypeOf(axes_);
    const axes_is_scalar = AxesT == @EnumLiteral() or AxesT == comptime_int or @typeInfo(AxesT) == .int;

    const coord_axes = if (axes_is_scalar)
        stdx.BoundedArray(u3, constants.MAX_RANK).fromSlice(&.{self.axis(axes_)}) catch unreachable
    else
        self.axes(axes_);

    return .{ axes_is_scalar, coord_axes };
}

fn toI64(values: anytype) stdx.BoundedArray(i64, constants.MAX_RANK) {
    var res: stdx.BoundedArray(i64, constants.MAX_RANK) = .empty;
    for (values) |val| res.appendAssumeCapacity(@intCast(val));
    return res;
}

fn transposeIsJustAReshape(x: Shape, permutation: []const i64) bool {
    var perm: stdx.BoundedArray(struct { u8, bool }, constants.MAX_RANK) = .empty;
    // Don't rewrite on invalid inputs.
    if (permutation.len > x.rank()) return false;
    for (permutation) |ax| {
        const squeezable = x.dim(ax) == 1;
        perm.appendAssumeCapacity(.{ @intCast(ax), squeezable });
    }

    var effective_ax: u8 = 0;
    for (0..perm.len) |i| {
        const ax, const squeezable = perm.get(i);
        if (squeezable) {
            // Effectively squeeze this axis by decrementing axes coming after by 1.
            for (i..perm.len) |j| {
                if (perm.buffer[j][0] > ax) {
                    perm.buffer[j][0] -= 1;
                }
            }
            continue;
        }

        if (ax != effective_ax) return false;
        effective_ax += 1;
    }

    return true;
}

test transposeIsJustAReshape {
    try std.testing.expect(transposeIsJustAReshape(Shape.init(.{ 5, 1, 3 }, .i32), &.{ 0, 1, 2 }));
    try std.testing.expect(transposeIsJustAReshape(Shape.init(.{ 5, 1, 3 }, .i32), &.{ 1, 0, 2 }));
    try std.testing.expect(!transposeIsJustAReshape(Shape.init(.{ 5, 1, 3 }, .i32), &.{ 2, 1, 0 }));
    try std.testing.expect(transposeIsJustAReshape(Shape.init(.{ 64, 8, 1, 128 }, .bf16), &.{ 0, 2, 1, 3 }));
    try std.testing.expect(!transposeIsJustAReshape(Shape.init(.{ 64, 8, 155, 128 }, .bf16), &.{ 0, 2, 1, 3 }));
    try std.testing.expect(transposeIsJustAReshape(Shape.init(.{ 64, 1, 1, 128 }, .bf16), &.{ 1, 2, 0, 3 }));
    try std.testing.expect(!transposeIsJustAReshape(Shape.init(.{ .b = 1, .h = 10, .q = 155, .hd = 1 }, .f32), &.{ 0, 2, 1, 3 }));
    try std.testing.expect(!transposeIsJustAReshape(Shape.init(.{ 1, 10, 155, 1 }, .f32), &.{ 0, 2, 3, 1 }));
    try std.testing.expect(transposeIsJustAReshape(Shape.init(.{ 1, 10, 155, 1 }, .f32), &.{ 0, 1, 3, 2 }));
}

test "unused tensor" {
    const zml = @import("core.zig");
    const platform = zml.testing.env();

    const Local = struct {
        pub fn _fwd(x: Tensor) Tensor {
            const y = x.addConstant(1);
            _ = y;
            return x;
        }
    };

    var exe = try zml.module.compile(
        std.testing.allocator,
        std.testing.io,
        Local._fwd,
        .{Tensor.init(.{10}, .f32)},
        platform,
        .{},
    );
    defer exe.deinit();
}

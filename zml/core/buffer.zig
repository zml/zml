const std = @import("std");
const builtin = @import("builtin");

const constants = @import("zml/constants");
const meta = @import("zml/meta");
const pjrt = @import("pjrt");
const platforms = @import("platforms");
const stdx = @import("stdx");

const DataType = @import("dtype.zig").DataType;
const mem = @import("mem.zig");
const Memory = @import("platform.zig").Memory;
const pjrtx = @import("pjrtx.zig");
const Platform = @import("platform.zig").Platform;
const Shape = @import("shape.zig").Shape;
const Sharding = @import("Sharding.zig");
const Slice = @import("slice.zig").Slice;
const Target = @import("platform.zig").Target;
const testing = @import("testing.zig");

const log = std.log.scoped(.zml);

test {
    std.testing.refAllDecls(Buffer);
    std.testing.refAllDecls(Buffer.HostAccessible);
}

/// Buffer is a multi-dimension array, whose memory is allocated on an accelerator.
///
/// * contains a handle that the ZML runtime can use to convert into a physical address, but there is no guarantee this address is visible from the CPU.
/// * created from host data by `fromSlice` or `fromBytes`.
pub const Buffer = struct {
    _platform: *const Platform,
    _shape: Shape,
    _shards: Shards,

    /// Whether executions may donate a buffer, writing their outputs into it.
    /// `HostAccessible.init` uses it to decide whether devices share allocations.
    pub const Donation = enum {
        /// Executions only read the buffer. Unlike XLA's undonatable buffers, the
        /// host may still rewrite a HostAccessible one between executions.
        undonatable,
        /// Executions may donate the buffer, replacing its handles with their outputs.
        donatable,
    };

    pub const HostAccessible = @import("buffer/HostAccessible.zig");

    pub const MAX_NUM_SHARDS: u16 = Platform.MAX_NUM_DEVICES;
    pub const Shards = stdx.BoundedArray(*pjrt.Buffer, MAX_NUM_SHARDS);

    pub const Shard = struct {
        _platform: *const Platform,
        _pjrt_buffer: *pjrt.Buffer,
        _local_shape: Shape,

        pub fn devicePtr(self: *const Shard) *anyopaque {
            return self._pjrt_buffer.opaqueDeviceMemoryDataPointer(self._platform.pjrt_api) catch @panic("PJRT opaqueDeviceMemoryDataPointer returned an unexpected error");
        }

        /// Copies this shard's bytes to `destination`, which must hold the
        /// shard's byte size, and waits for the copy. Requests an untiled
        /// row-major host layout when a 2D+ shard is not already row-major.
        pub fn toHost(self: *const Shard, io: std.Io, destination: []u8) !void {
            const host_layout = try rowMajorHostLayout(self._platform.pjrt_api, self._pjrt_buffer, self._local_shape);
            const maybe_event = try self._pjrt_buffer.toHostBuffer(self._platform.pjrt_api, destination, host_layout);
            if (maybe_event) |event| {
                defer event.deinit(self._platform.pjrt_api);
                try event.await(self._platform.pjrt_api, io);
            }
        }
    };

    pub const ShardIterator = struct {
        _platform: *const Platform,
        _shards: []const *pjrt.Buffer,
        _local_shape: Shape,
        _index: usize = 0,

        pub fn remaining(self: *ShardIterator) usize {
            return self._shards.len -| self._index;
        }

        pub fn next(self: *ShardIterator) ?Shard {
            defer self._index += 1;
            if (self._index >= self._shards.len) return null;

            return .{
                ._pjrt_buffer = self._shards[self._index],
                ._platform = self._platform,
                ._local_shape = self._local_shape,
            };
        }
    };

    pub const FromOptions = struct { wait: bool = true, memory: Memory.Kind = .default };

    /// Frees the accelerator memory.
    /// Depending on the platform, the memory is typically not released to the OS
    /// but just marked as available in the memory pool.
    pub fn deinit(self: *Buffer) void {
        for (self._shards.constSlice()) |buffer| {
            buffer.deinit(self._platform.pjrt_api);
        }
        self._shards = .empty;
    }

    /// Given a flat struct (static size, no slices) containing `zml.Buffer`, `deinit` each one of them.
    pub fn deinitAll(T: type, buffers: *mem.Bufferized(T)) void {
        meta.visitFlatStruct(struct {
            fn deinit(_: void, x: *Buffer) void {
                x.deinit();
            }
        }.deinit, {}, buffers);
    }

    /// Given an arbitrary struct `deinit` all `zml.Buffer` containing.
    /// If the struct contains slices of `zml.Buffer` the memory of the slices will NOT be freed,
    /// This only impacts device memory.
    pub fn freeDeviceMemoryButKeepHostMetadataMemory(T: type, buffers: *mem.Bufferized(T)) void {
        meta.visit(struct {
            fn deinit(_: void, x: *Buffer) void {
                x.deinit();
            }
        }.deinit, {}, buffers);
    }

    /// This Buffer shape.
    pub fn shape(self: Buffer) Shape {
        return self._shape;
    }

    pub fn numShards(self: Buffer) u32 {
        return @intCast(self._shards.len);
    }

    /// One shard per device of the shape's mesh (the platform's replicated
    /// mesh when it names none), in that mesh's canonical device order.
    pub fn shards(self: *const Buffer) ShardIterator {
        const packed_shape = self._shape.packedShape();
        const local_shape = if (self._shards.len == 0)
            packed_shape
        else
            placementOrPanic(self._platform, packed_shape).localShape(packed_shape);
        return .{
            ._platform = self._platform,
            ._shards = self._shards.constSlice(),
            ._local_shape = local_shape,
        };
    }

    pub fn format(self: Buffer, writer: *std.Io.Writer) !void {
        const pl = Sharding.Placement.init(&self._shape) catch |err| {
            return try writer.print("Buffer({f}) with invalid sharding {} ({})", .{ self._shape, self._shape._sharding, err });
        };
        try writer.print("{f}", .{pl});
    }

    /// Copies the content of the given buffer from host memory to the accelerator memory.
    pub fn from(
        io: std.Io,
        platform: *const Platform,
        shape_: Shape,
        data_: []const u8,
        opts: FromOptions,
    ) !Buffer {
        var pjrt_shards: Shards = .empty;
        const packed_shape = platform.placedShape(shape_.packedShape());
        const byte_strides = packed_shape.computeByteStrides();
        const placement = Sharding.Placement.initWithByteStrides(&packed_shape, byte_strides.constSlice()) catch |err| {
            @branchHint(.cold);
            std.debug.panic("Buffer shape {f} is incompatible with its mesh: {t}", .{ packed_shape, err });
        };
        const ty = pjrtx.bufferTypeFromDtype(packed_shape.dtype());
        const layout = platform.defaultMemoryLayout(placement.local_dims.constSlice(), packed_shape.dtype());

        errdefer for (pjrt_shards.slice()) |shard| {
            shard.deinit(platform.pjrt_api);
        };

        const byte_size: usize = if (packed_shape.rank() == 0)
            packed_shape.dtype().sizeOf()
        else
            @intCast(packed_shape.dim(0) * byte_strides.get(0));
        stdx.debug.assert(data_.len == byte_size, "Expected data length {}, got {}", .{ byte_size, data_.len });
        const base_ptr = data_.ptr;

        for (placement.mesh().?.devicesInCanonicalOrder(), 0..) |device, device_index| {
            const memory = deviceMemory(platform, device, opts.memory);
            const args: pjrt.Client.BufferFromHostBufferArgs = .{
                // Change for each device
                .data = placement.shardPtr(device_index, base_ptr),
                .dst = .{ .memory = memory.pjrt_memory },
                // Constant across devices
                .layout = layout,
                .dims = placement.local_dims.constSlice(),
                .buffer_type = ty,
                .byte_strides = byte_strides.constSlice(),
                .host_buffer_semantics = .ImmutableUntilTransferCompletes,
            };

            const pjrt_buffer, const event = try platform.pjrt_client.bufferFromHostBuffer(platform.pjrt_api, args);
            if (event) |ev| ev.deinit(platform.pjrt_api);

            pjrt_shards.appendAssumeCapacity(pjrt_buffer);
        }

        if (opts.wait) {
            try awaitShards(pjrt_shards.constSlice(), platform, io);
        }

        return .{ ._platform = platform, ._shape = shape_, ._shards = pjrt_shards };
    }

    /// Copies the given Zig bytes to the accelerator memory and
    /// return a Buffer with the given dimensions.
    pub fn fromBytes(io: std.Io, platform: *const Platform, sh: Shape, data: []const u8) !Buffer {
        return fromBytesOpts(io, platform, sh, data, .{});
    }

    pub fn fromBytesOpts(io: std.Io, platform: *const Platform, sh: Shape, data: []const u8, opts: FromOptions) !Buffer {
        return from(io, platform, sh, data, opts);
    }

    /// Copies the given zml.Slice to the accelerator memory and
    /// return a Buffer.
    pub fn fromSlice(io: std.Io, platform: *const Platform, slice: Slice) !Buffer {
        return fromSliceOpts(io, platform, slice, .{});
    }

    pub fn fromSliceOpts(io: std.Io, platform: *const Platform, slice: Slice, opts: FromOptions) !Buffer {
        return from(io, platform, slice.shape, std.mem.sliceAsBytes(slice.constData()), opts);
    }

    /// Creates a Buffer with a single element.
    pub fn scalar(io: std.Io, platform: *const Platform, val: anytype, dtype_: DataType) !Buffer {
        const x = dtype_.constant(val);
        return fromBytes(io, platform, .scalar(dtype_), x.asBytes());
    }

    pub fn await(self: Buffer, io: std.Io) !void {
        try awaitShards(self._shards.constSlice(), self._platform, io);
    }

    fn awaitShards(pjrt_shards: []const *pjrt.Buffer, platform: *const Platform, io: std.Io) !void {
        for (pjrt_shards) |shard| {
            const event = shard.readyEvent(platform.pjrt_api);
            defer event.deinit(platform.pjrt_api);
            try event.await(platform.pjrt_api, io);
        }
    }

    pub const UnitializedOptions = struct { memory: Memory.Kind = .default };

    pub fn uninitialized(
        _: std.Io,
        platform: *const Platform,
        shape_: Shape,
        opts: UnitializedOptions,
    ) !Buffer {
        std.log.debug("uninitialized {f}", .{shape_});
        var buffer: Buffer = .{
            ._platform = platform,
            ._shape = shape_,
            ._shards = .empty,
        };
        const metadata: PjrtBufferMetadata = .init(platform, shape_);
        errdefer for (buffer._shards.slice()) |shard| {
            shard.deinit(platform.pjrt_api);
        };

        for (metadata.placement.mesh().?.devicesInCanonicalOrder()) |device| {
            const memory = deviceMemory(platform, device, opts.memory);
            const args: pjrt.Client.CreateUninitializedBufferArgs = .{
                // Change for each device
                .dst = .{ .memory = memory.pjrt_memory },
                // Constant across devices
                .layout = metadata.layout,
                .dims = metadata.placement.local_dims.constSlice(),
                .element_type = metadata.ty,
            };

            const shard_buffer = try platform.pjrt_client.createUninitializedBuffer(platform.pjrt_api, args);
            buffer._shards.appendAssumeCapacity(shard_buffer);
        }

        return buffer;
    }

    /// Wraps pre-exisiting `pjrt.Buffer` shards into one `zml.Buffer`.
    pub fn fromPjrtBuffers(platform: *const Platform, sh: Shape, pjrt_buffers: []const *pjrt.Buffer) Buffer {
        stdx.debug.assert(pjrt_buffers.len <= MAX_NUM_SHARDS, "ZML doesn't support having more than {} shards. Received {} shards for one buffer.", .{ MAX_NUM_SHARDS, pjrt_buffers.len });
        stdx.debug.assert(pjrt_buffers.len > 0, "fromPjrtBuffers expects at least one buffer, got 0.", .{});

        return .{
            ._platform = platform,
            ._shape = sh,
            ._shards = Shards.fromSlice(pjrt_buffers) catch unreachable,
        };
    }

    /// Fetches the content of the given buffer into a stack variable of the given type.
    pub fn getValue(self: Buffer, T: type, io: std.Io) !T {
        stdx.debug.assert(self._shape.byteSize() == @sizeOf(T), "Buffer {f} has {d} bytes of data, can't load it to a {s} with {d} bytes", .{ self, self._shape.byteSize(), @typeName(T), @sizeOf(T) });
        var res: T = undefined;

        try self.toSlice(io, .init(self.shape(), std.mem.asBytes(&res)));

        return res;
    }

    /// Allocates an owning host-mapped buffer of `shape_` filled with `value`.
    ///
    /// Each distinct shard box is backed by a refcounted `.host_pinned`
    /// allocation shared across its replicas, filled once with `value`, and
    /// exposed to each device of its mesh as a `.default`-space view whose
    /// PJRT deletion callback frees the allocation when the last view goes
    /// away. Returns `error.Unsupported` when `!platform.supportsHostMapped()`.
    ///
    /// Rejects sub-byte dtypes (`bitSizeOf() < 8`) and dtype mismatches
    /// between `shape_` and `value`. Callers with packed sub-byte tensors
    /// should pass `shape.packedShape()` with a `.u8` `value`.
    pub fn splatHostMapped(
        io: std.Io,
        platform: *const Platform,
        shape_: Shape,
        value: DataType.Value,
    ) !Buffer {
        if (!platform.supportsHostMapped()) return error.Unsupported;
        stdx.debug.assert(
            shape_.dtype().bitSizeOf() >= 8,
            "Buffer.splatHostMapped does not support sub-byte dtype {t}; pass shape.packedShape() with a .u8 value",
            .{shape_.dtype()},
        );
        stdx.debug.assert(
            value.dtype() == shape_.dtype(),
            "Buffer.splatHostMapped value dtype {t} does not match shape {f}",
            .{ value.dtype(), shape_ },
        );

        const api = platform.pjrt_api;
        const metadata: PjrtBufferMetadata = .init(platform, shape_);
        const devices = metadata.placement.mesh().?.devicesInCanonicalOrder();
        const dims = metadata.placement.local_dims.constSlice();
        const shard_bytes = metadata.placement.localShape(metadata.shape).byteSize();
        const pattern = value.asBytes();
        std.debug.assert(pattern.len == shape_.dtype().sizeOf());

        // Creation holds a reference to every shared allocation and its views
        // one each. Declared before `pjrt_buffers`'s errdefer so a failure
        // destroys views first and this releases the owners.
        var shared: [MAX_NUM_SHARDS]?*SharedHostAllocation = @splat(null);
        var boxes: [MAX_NUM_SHARDS]Sharding.Placement.Slices = undefined;
        defer for (shared[0..devices.len]) |allocation| {
            if (allocation) |a| a.release();
        };

        var pjrt_buffers: Shards = .empty;
        errdefer for (pjrt_buffers.constSlice()) |buffer| buffer.deinit(api);

        for (devices, 0..) |device, index| {
            const box = metadata.placement.slices(index, metadata.shape);
            boxes[index] = box;
            const owner_index: usize = for (0..index) |prev| {
                if (sameShardBox(boxes[prev], box)) break prev;
            } else index;

            if (owner_index == index) {
                const host_memory = deviceMemory(platform, device, .host_pinned).pjrt_memory;
                const allocation = try SharedHostAllocation.create(io, platform, .{
                    .dims = dims,
                    .element_type = metadata.ty,
                    .layout = metadata.layout,
                    .memory = host_memory,
                });
                shared[index] = allocation;
                fillPattern(allocation.data[0..shard_bytes], pattern);
            }

            const allocation = shared[owner_index].?;
            const device_space = deviceMemory(platform, device, .default).pjrt_memory;
            pjrt_buffers.appendAssumeCapacity(try allocation.view(platform, .{
                .dims = dims,
                .element_type = metadata.ty,
                .layout = metadata.layout,
                .memory = device_space,
            }));
        }

        return fromPjrtBuffers(platform, shape_, pjrt_buffers.constSlice());
    }

    /// Copies the content of the Buffer to the provided slice.
    pub fn toSlice(self: Buffer, io: std.Io, slice: Slice) !void {
        stdx.debug.assert(self._shape.eql(slice.shape), "Buffer shape {f} doesn't match destination slice {f}", .{ self._shape, slice.shape });

        const placement = self.readbackPlacement();
        const local_shape = placement.localShape(self._shape);
        for (self._shards.constSlice(), 0..) |shard, shard_index| {
            // TODO: handle replicated information, we shouldn't iterate over all the devices unless needed
            const sub_slice = placement.shardSlice(shard_index, slice);
            if (!sub_slice.isContiguous()) return error.NonContiguousShardRead;

            const host_layout = try rowMajorHostLayout(self._platform.pjrt_api, shard, local_shape);
            const size_bytes = local_shape.byteSize();
            const destination = sub_slice.data()[0..size_bytes];
            const maybe_event = try shard.toHostBuffer(self._platform.pjrt_api, destination, host_layout);

            if (maybe_event) |event| {
                defer event.deinit(self._platform.pjrt_api);
                try event.await(self._platform.pjrt_api, io);
            }
        }
    }

    /// Copies the content of the Buffer to the provided slice.
    /// The returned slice owns the memory.
    pub fn toSliceAlloc(self: Buffer, allocator: std.mem.Allocator, io: std.Io) !Slice {
        const slice = try Slice.alloc(allocator, self.shape());
        errdefer slice.free(allocator);

        const placement = self.readbackPlacement();
        const local_shape = placement.localShape(self._shape);

        var shard_slice = try Slice.alloc(allocator, local_shape);
        defer shard_slice.free(allocator);

        for (self._shards.constSlice(), 0..) |shard, shard_index| {
            const sub_slice = placement.shardSlice(shard_index, slice);
            const host_layout = try rowMajorHostLayout(self._platform.pjrt_api, shard, local_shape);
            const maybe_event = try shard.toHostBuffer(self._platform.pjrt_api, shard_slice.data(), host_layout);
            if (maybe_event) |event| {
                defer event.deinit(self._platform.pjrt_api);
                try event.await(self._platform.pjrt_api, io);
            }

            // TODO: why is this using Slice.copy while `toSlice` errors out ?
            // TODO: why is this writing in a copy rather than directly in place.
            sub_slice.copy(shard_slice.constData());
        }

        return slice;
    }

    /// The placement of a buffer read back, which holds one shard per device
    /// of its mesh: an empty one was not loaded (a failed or cancelled load),
    /// or was freed.
    fn readbackPlacement(self: Buffer) Sharding.Placement {
        // `placementOrPanic` places a shape that names no mesh on the
        // platform's replicated mesh.
        const placement = placementOrPanic(self._platform, self._shape);
        const devices = placement.mesh().?.numDevices();
        stdx.debug.assert(
            self._shards.len == devices,
            "Buffer {f} holds {d} shards for {d} devices: it was not loaded, or was freed",
            .{ self._shape, self._shards.len, devices },
        );
        return placement;
    }

    /// The memory used by this Buffer across all devices, i.e.
    /// `num_devices * shard_byte_size` (`shard_byte_size` can be up to
    /// `self.shape().byteSize()` when the buffer is fully replicated).
    /// Returns `0` for an unloaded or freed buffer (`_shards.len == 0`) and
    /// asserts shard count matches its mesh otherwise.
    pub fn byteSize(self: Buffer) usize {
        if (self._shards.len == 0) return 0;
        const placement = self.readbackPlacement();
        return placement.localShape(self._shape).byteSize() * self._shards.len;
    }

    pub fn opaqueDevicePtr(self: Buffer, device_id: usize) *anyopaque {
        return self._shards.get(device_id).opaqueDeviceMemoryDataPointer(self._platform.pjrt_api) catch @panic("PJRT opaqueDeviceMemoryDataPointer returned an unexpected error");
    }

    /// Creates a view of the given buffer
    pub fn createView(self: Buffer) !Buffer {
        const platform = self._platform;

        var view_shards_buffer: [MAX_NUM_SHARDS]*pjrt.Buffer = undefined;
        var view_shard_list: std.ArrayList(*pjrt.Buffer) = .initBuffer(&view_shards_buffer);
        errdefer for (view_shard_list.items) |shard| {
            shard.deinit(platform.pjrt_api);
        };

        for (self._shards.constSlice()) |shard| {
            const view_shard = try platform.pjrt_client.createViewOfDeviceBuffer(platform.pjrt_api, .{
                .device_buffer_ptr = try shard.opaqueDeviceMemoryDataPointer(platform.pjrt_api),
                .dims = shard.dimensions(platform.pjrt_api),
                .element_type = shard.elementType(platform.pjrt_api),
                .layout = try shard.memoryLayout(platform.pjrt_api),
                .device = try shard.device(platform.pjrt_api),
            });
            view_shard_list.appendAssumeCapacity(view_shard);
        }

        return fromPjrtBuffers(platform, self._shape, view_shard_list.items);
    }
};

test "device round-trip" {
    const zml = @import("core.zig");
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const platform = zml.testing.env();
    const tp = zml.testing.tpMesh();

    const x: [8][8]u32 = .{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 8, 9, 10, 11, 12, 13, 14, 15 },
        .{ 16, 17, 18, 19, 20, 21, 22, 23 },
        .{ 24, 25, 26, 27, 28, 29, 30, 31 },
        .{ 32, 33, 34, 35, 36, 37, 38, 39 },
        .{ 40, 41, 42, 43, 44, 45, 46, 47 },
        .{ 48, 49, 50, 51, 52, 53, 54, 55 },
        .{ 56, 57, 58, 59, 60, 61, 62, 63 },
    };

    const x_h: zml.Slice = .init(.withPartitioning(
        .init(.{ .b = 8, .d = 8 }, .u32),
        tp,
        .{ .b = .model },
    ), std.mem.asBytes(&x));
    // no free: x_h is stack allocated
    const x_d: zml.Buffer = try .fromSlice(io, platform, x_h);
    try std.testing.expectEqual(platform.devices.len, x_d.numShards());

    {
        const x_h_reborn: zml.Slice = try x_d.toSliceAlloc(allocator, io);
        defer x_h_reborn.free(allocator);

        errdefer std.log.err(" - reference: {d}\n- actual: {d}", .{ x_h, x_h_reborn });
        try zml.testing.expectClose(io, x_h, x_h_reborn, .exact_match);
    }

    {
        var x_2: @TypeOf(x) = undefined;
        const x_h_reborn: zml.Slice = .init(x_h.shape, std.mem.asBytes(&x_2));
        // no free: x_h_reborn is stack allocated
        try x_d.toSlice(io, x_h_reborn);

        errdefer std.log.err(" - reference: {d}\n- actual: {d}", .{ x_h, x_h_reborn });
        try zml.testing.expectClose(io, x_h, x_h_reborn, .exact_match);
    }
}

test "a buffer on a sub-mesh has one shard per device of that mesh" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var devices: testing.Devices = try .init(allocator, io, 4);
    defer devices.deinit();
    const platform = devices.platform;
    // Two of the four devices, out of the platform's order.
    const nodes = [_]Sharding.PhysicalNode{ .device(platform.devices[3]), .device(platform.devices[1]) };
    var physical: Sharding.PhysicalMesh = try .fromTree(allocator, platform.target, .axis(.bus, .tree, &nodes));
    defer physical.deinit(allocator);
    const mesh: Sharding.Mesh = try .init("pair", &physical, .mesh(.{ .model = .high_bandwidth }), .parseBindings(.{ .model = .bus }));

    var values: [8]u32 = undefined;
    for (&values, 0..) |*value, i| value.* = @intCast(i);
    const shape = Shape.init(.{ .b = 4, .d = 2 }, .u32).withPartitioning(&mesh, .{ .b = .model });
    var buffer: Buffer = try .fromBytes(io, platform, shape, std.mem.sliceAsBytes(&values));
    defer buffer.deinit();
    try testing.expectShards(allocator, io, &buffer, std.mem.sliceAsBytes(&values), .default);

    const read: Slice = try buffer.toSliceAlloc(allocator, io);
    defer read.free(allocator);
    try std.testing.expectEqualSlices(u32, &values, read.constItems(u32));
    var into: [8]u32 = undefined;
    try buffer.toSlice(io, .init(shape, std.mem.sliceAsBytes(&into)));
    try std.testing.expectEqualSlices(u32, &values, &into);

    const pinned: Buffer.HostAccessible = try .init(allocator, io, platform, shape, .undonatable);
    defer pinned.deinit(allocator);
    pinned.view(u32).copyFrom(&values);
    try testing.expectShards(allocator, io, &pinned.buffer, std.mem.sliceAsBytes(&values), .host_pinned);
}

test "splatHostMapped shares allocations across replicas and frees them on deinit" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var devices: testing.Devices = try .init(allocator, io, 4);
    defer devices.deinit();
    const platform = devices.platform;
    if (!platform.supportsHostMapped()) return error.SkipZigTest;

    const baseline = liveHostAllocations();
    const mesh = try devices.mesh("tp");

    // Replicated across 4 devices: 1 shared host allocation.
    {
        const replicated_shape = Shape.init(.{ .row = 4, .col = 3 }, .u32);
        const value = DataType.Value.init(.u32, @as(u32, 0x1234_5678));
        var buf: Buffer = try .splatHostMapped(io, platform, replicated_shape, value);
        defer buf.deinit();
        try std.testing.expectEqual(baseline + 1, liveHostAllocations());
        const expected: [12]u32 = @splat(0x1234_5678);
        try testing.expectShards(allocator, io, &buf, std.mem.sliceAsBytes(&expected), .host_mapped);
    }
    try std.testing.expectEqual(baseline, liveHostAllocations());

    // Sharded across 4 devices: 4 distinct shard boxes -> 4 allocations.
    {
        const sharded_shape = Shape.init(.{ .row = 8, .col = 2 }, .u16).withPartitioning(&mesh, .{ .row = .model });
        const value = DataType.Value.init(.u16, @as(u16, 0xBEEF));
        var buf: Buffer = try .splatHostMapped(io, platform, sharded_shape, value);
        defer buf.deinit();
        try std.testing.expectEqual(baseline + 4, liveHostAllocations());
        const expected: [16]u16 = @splat(0xBEEF);
        try testing.expectShards(allocator, io, &buf, std.mem.sliceAsBytes(&expected), .host_mapped);
    }
    try std.testing.expectEqual(baseline, liveHostAllocations());

    // 2D mesh with 2 shards x 2 replicas -> 2 distinct shard boxes -> 2 allocations.
    {
        const nodes = [_]Sharding.PhysicalNode{
            .device(platform.devices[0]),
            .device(platform.devices[1]),
            .device(platform.devices[2]),
            .device(platform.devices[3]),
        };
        var physical: Sharding.PhysicalMesh = try .fromTree(allocator, platform.target, .axis(.bus, .tree, &.{
            .axis(.link, .tree, nodes[0..2]),
            .axis(.link, .tree, nodes[2..4]),
        }));
        defer physical.deinit(allocator);
        const dp_tp: Sharding.Mesh = try .init(
            "dp_tp",
            &physical,
            .mesh(.{ .data = .low_bandwidth, .model = .high_bandwidth }),
            .parseBindings(.{ .data = .bus, .model = .link }),
        );
        const shape = Shape.init(.{ .row = 4, .col = 2 }, .u8).withPartitioning(&dp_tp, .{ .row = .model });
        const value = DataType.Value.init(.u8, @as(u8, 0x5A));
        var buf: Buffer = try .splatHostMapped(io, platform, shape, value);
        defer buf.deinit();
        try std.testing.expectEqual(baseline + 2, liveHostAllocations());
        const expected: [8]u8 = @splat(0x5A);
        try testing.expectShards(allocator, io, &buf, &expected, .host_mapped);
    }
    try std.testing.expectEqual(baseline, liveHostAllocations());
}

pub const HostBufferError = pjrt.ApiError || std.mem.Allocator.Error;

pub const HostBufferArgs = struct {
    dims: []const i64,
    element_type: pjrt.BufferType,
    layout: pjrt.MemoryLayout,
    memory: *const pjrt.Memory,
};

/// An uninitialized buffer in a host memory space, once its allocation
/// completed: its host pointer is valid only then.
pub fn createHostBuffer(
    io: std.Io,
    platform: *const Platform,
    args: HostBufferArgs,
) HostBufferError!*pjrt.Buffer {
    const api = platform.pjrt_api;
    const buffer = try platform.pjrt_client.createUninitializedBuffer(api, .{
        .dims = args.dims,
        .element_type = args.element_type,
        .layout = args.layout,
        .dst = .{ .memory = args.memory },
    });
    errdefer buffer.deinit(api);
    const ready = buffer.readyEvent(api);
    defer ready.deinit(api);
    try ready.await(api, io);
    return buffer;
}

/// One host allocation that devices of a box read through views of it, in
/// their pinned host memory space or, for `host_mapped`, their default one:
/// the owner buffer is not a shard, every view holds a reference that its
/// deletion callback drops, and the last drop destroys the owner. PJRT runs
/// a view's callback once the view's memory is out of use, after any
/// execution still reading it, so the allocation outlives its readers
/// whatever order the shards are freed in, including views of the shards
/// (`Buffer.createView`) that their owner outlives. Allocated on the process
/// heap (`smp_allocator`): the last view may go long after the creator.
///
/// Writing through one view shows on every device, so a shard of a
/// replicated host-resident buffer must not be donated to an execution that
/// writes it, as with `Buffer.HostAccessible.init(.undonatable)`.
pub const SharedHostAllocation = struct {
    /// Allocations not released yet, counted in tests only.
    var live: if (builtin.is_test) std.atomic.Value(usize) else void = if (builtin.is_test) .init(0) else {};

    api: *const pjrt.Api,
    owner: *pjrt.Buffer,
    data: [*]u8,
    /// One per live view, and one for the creator while it creates them.
    references: std.atomic.Value(usize) = .init(1),

    pub fn create(
        io: std.Io,
        platform: *const Platform,
        args: HostBufferArgs,
    ) HostBufferError!*SharedHostAllocation {
        const api = platform.pjrt_api;
        const self = try std.heap.smp_allocator.create(SharedHostAllocation);
        errdefer std.heap.smp_allocator.destroy(self);
        const owner = try createHostBuffer(io, platform, args);
        errdefer owner.deinit(api);
        self.* = .{
            .api = api,
            .owner = owner,
            .data = @ptrCast(try owner.opaqueDeviceMemoryDataPointer(api)),
        };
        if (builtin.is_test) _ = live.fetchAdd(1, .monotonic);
        return self;
    }

    /// A shard view in `args.memory`, holding a reference: the host space of
    /// its device, or the default one where kernels read the allocation in
    /// place.
    pub fn view(
        self: *SharedHostAllocation,
        platform: *const Platform,
        args: HostBufferArgs,
    ) pjrt.ApiError!*pjrt.Buffer {
        _ = self.references.fetchAdd(1, .monotonic);
        errdefer self.release();
        return platform.pjrt_client.createViewOfDeviceBuffer(platform.pjrt_api, .{
            .device_buffer_ptr = self.data,
            .dims = args.dims,
            .element_type = args.element_type,
            .layout = args.layout,
            .memory = args.memory,
            .on_delete_callback = &onViewDeleted,
            .on_delete_callback_arg = self,
        });
    }

    fn onViewDeleted(_: ?*anyopaque, context: ?*anyopaque) callconv(.c) void {
        const self: *SharedHostAllocation = @ptrCast(@alignCast(context.?));
        self.release();
    }

    pub fn release(self: *SharedHostAllocation) void {
        if (self.references.fetchSub(1, .acq_rel) != 1) return;
        self.owner.deinit(self.api);
        std.heap.smp_allocator.destroy(self);
        if (builtin.is_test) _ = live.fetchSub(1, .monotonic);
    }
};

/// Shared host allocations not released yet, in tests.
pub fn liveHostAllocations() usize {
    if (!builtin.is_test) @compileError("buffer.liveHostAllocations is for tests");
    return SharedHostAllocation.live.load(.acquire);
}

fn sameShardBox(a: Sharding.Placement.Slices, b: Sharding.Placement.Slices) bool {
    if (a.len != b.len) return false;
    for (a.constSlice(), b.constSlice()) |sa, sb| {
        if (sa.start != sb.start or sa.size != sb.size) return false;
    }
    return true;
}

fn fillPattern(dst: []u8, pattern: []const u8) void {
    if (dst.len == 0) return;
    std.debug.assert(dst.len % pattern.len == 0);
    if (pattern.len == 1) {
        @memset(dst, pattern[0]);
        return;
    }
    @memcpy(dst[0..pattern.len], pattern);
    var filled: usize = pattern.len;
    while (filled < dst.len) {
        const step = @min(filled, dst.len - filled);
        @memcpy(dst[filled..][0..step], dst[0..step]);
        filled += step;
    }
}

pub const PjrtBufferMetadata = struct {
    shape: Shape,
    ty: pjrt.BufferType,
    placement: Sharding.Placement,
    layout: pjrt.MemoryLayout,

    /// Inline because the layout may point to stack memory, as with
    /// `Platform.defaultMemoryLayout`. Outside `Buffer` so that
    /// `Buffer.HostAccessible` can use it without it being part of the API:
    /// zml.zig only exports `Buffer` from this file.
    pub inline fn init(platform: *const Platform, shape_: Shape) PjrtBufferMetadata {

        // Shards use the PJRT shape, which packs sub-byte elements.
        const packed_shape = shape_.packedShape();
        const placement = placementOrPanic(platform, packed_shape);

        return .{
            .shape = packed_shape,
            .ty = pjrtx.bufferTypeFromDtype(packed_shape.dtype()),
            .placement = placement,
            .layout = platform.defaultMemoryLayout(placement.local_dims.constSlice(), packed_shape.dtype()),
        };
    }
};

/// Returns an untiled row-major host layout when a 2D+ shard is not already row-major,
/// or null to use PJRT's default copy.
pub fn rowMajorHostLayout(
    api: *const pjrt.Api,
    shard: *const pjrt.Buffer,
    local_shape: Shape,
) !?pjrt.MemoryLayout {
    if (local_shape.rank() < 2) return null;

    const row_major = constants.minorToMajor(local_shape.rank());
    const layout = try shard.memoryLayout(api);

    const is_row_major = switch (layout.view()) {
        .tiled => |tiled| std.mem.eql(i64, tiled.minor_to_major, row_major),
        .strides => |strides| blk: {
            const expected = local_shape.computeByteStrides();
            break :blk std.mem.eql(i64, strides.byte_strides, expected.constSlice());
        },
    };

    if (is_row_major) return null;

    return .tiled(.{ .minor_to_major = row_major, .tile_dims = &.{}, .tile_dims_sizes = &.{} });
}

/// The `kind` memory of `device`, a device of a buffer's mesh, which names it
/// by its index in `platform.devices`. Outside `Buffer` for `Buffer.HostAccessible`.
pub fn deviceMemory(platform: *const Platform, device: Sharding.Device, kind: Memory.Kind) *const Memory {
    stdx.debug.assert(device.id < platform.devices.len, "Mesh device {d} is not one of the {d} devices of {t}", .{ device.id, platform.devices.len, platform.target });
    return platform.devices[device.id].memory(kind) orelse stdx.debug.panic("Device {d} doesn't have {t} memory", .{ device.id, kind });
}

fn placementOrPanic(platform: *const Platform, shape: Shape) Sharding.Placement {
    const placed = platform.placedShape(shape);
    return Sharding.Placement.init(&placed) catch |err| {
        @branchHint(.cold);
        std.debug.panic("Buffer shape {f} is incompatible with its mesh: {t}", .{ shape, err });
    };
}

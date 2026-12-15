const std = @import("std");

const constants = @import("zml/constants");
const meta = @import("zml/meta");
const pjrt = @import("pjrt");
const stdx = @import("stdx");

const DataType = @import("dtype.zig").DataType;
const mem = @import("mem.zig");
const Memory = @import("platform.zig").Memory;
const pjrtx = @import("pjrtx.zig");
const Platform = @import("platform.zig").Platform;
const Shape = @import("shape.zig").Shape;
const Sharding = @import("Sharding.zig");
const Slice = @import("slice.zig").Slice;

test {
    std.testing.refAllDecls(Buffer);
    std.testing.refAllDecls(Buffer.HostAccessible);
}

/// Buffer is a multi-dimension array, whose memory is allocated on an accelerator.
///
/// * contains a handle that the ZML runtime can use to convert into a physical address, but there is no guarantee this address is visible from the CPU.
/// * loading weights from disk directly to the `device zml.aio.loadBuffers`
/// * can be created by calling `HostBuffer.toDevice(platform)`.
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

        pub fn devicePtr(self: *const Shard) *anyopaque {
            return self._pjrt_buffer.opaqueDeviceMemoryDataPointer(self._platform.pjrt_api) catch unreachable;
        }
    };

    pub const ShardIterator = struct {
        _platform: *const Platform,
        _shards: []const *pjrt.Buffer,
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
            };
        }
    };

    pub const HostEvents = stdx.BoundedArray(*pjrt.Event, MAX_NUM_SHARDS);

    pub const FromOptions = struct {
        wait: bool = true,
        memory: Memory.Kind = .default,
        /// When non-null, receives the `done_with_host_buffer` events instead of destroying them.
        /// The caller owns the returned events and must await and deinit them before mutating or
        /// freeing `data_`.
        host_events: ?*HostEvents = null,
    };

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

    pub fn shards(self: *const Buffer) ShardIterator {
        return .{
            ._platform = self._platform,
            ._shards = self._shards.constSlice(),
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
        var local_events: HostEvents = .empty;
        const placement = placementOrPanic(platform, shape_);
        const byte_strides = shape_.computeByteStrides();
        const ty = pjrtx.bufferTypeFromDtype(shape_.dtype());
        const devices = platform.physical_mesh.devices_in_canonical_order;
        const strides: ?[]const i64 = if (shape_.count() == 0) null else byte_strides.constSlice();

        if (opts.host_events) |events| events.* = .empty;

        errdefer {
            for (local_events.slice()) |ev| {
                ev.awaitRaw(platform.pjrt_api) catch {};
                ev.deinit(platform.pjrt_api);
            }
            for (pjrt_shards.slice()) |shard| {
                shard.deinit(platform.pjrt_api);
            }
        }

        stdx.debug.assert(platform.devices[0].memory(opts.memory) != null, "Device doesn't have {} memory", .{opts.memory});
        stdx.debug.assert(data_.len == shape_.hostByteSize(), "Expected data length {}, got {}", .{ shape_.hostByteSize(), data_.len });
        const base_ptr = data_.ptr;

        const Upload = struct {
            const Result = pjrt.ApiError!struct { *pjrt.Buffer, ?*pjrt.Event };

            fn shard(
                p: *const Platform,
                mem_kind: Memory.Kind,
                dev_id: usize,
                dev_idx: usize,
                pl: *const Sharding.Placement,
                b_ptr: [*]const u8,
                b_ty: pjrt.BufferType,
                byte_strides_: ?[]const i64,
            ) Result {
                const memory = p.devices[dev_id].memory(mem_kind).?;
                return p.pjrt_client.bufferFromHostBuffer(p.pjrt_api, .{
                    .data = pl.shardPtr(dev_idx, b_ptr),
                    .dst = .{ .memory = memory.pjrt_memory },
                    .layout = null,
                    .dims = pl.local_dims.constSlice(),
                    .buffer_type = b_ty,
                    .byte_strides = byte_strides_,
                    .host_buffer_semantics = .ImmutableUntilTransferCompletes,
                });
            }
        };

        if (platform.target == .tpu and devices.len > 1 and shape_.hostByteSize() >= 4 * 1024 * 1024) {
            var futures: [MAX_NUM_SHARDS]std.Io.Future(Upload.Result) = undefined;
            for (devices, 0..) |device, device_index| {
                futures[device_index] = io.async(Upload.shard, .{
                    platform,
                    opts.memory,
                    device.id,
                    device_index,
                    &placement,
                    base_ptr,
                    ty,
                    strides,
                });
            }

            var first_err: ?pjrt.ApiError = null;
            for (0..devices.len) |i| {
                if (futures[i].await(io)) |res| {
                    const pjrt_buffer, const event = res;
                    pjrt_shards.appendAssumeCapacity(pjrt_buffer);
                    if (event) |ev| local_events.appendAssumeCapacity(ev);
                } else |err| {
                    if (first_err == null) first_err = err;
                }
            }
            if (first_err) |err| return err;
        } else {
            for (devices, 0..) |device, device_index| {
                const pjrt_buffer, const event = try Upload.shard(
                    platform,
                    opts.memory,
                    device.id,
                    device_index,
                    &placement,
                    base_ptr,
                    ty,
                    strides,
                );
                pjrt_shards.appendAssumeCapacity(pjrt_buffer);
                if (event) |ev| local_events.appendAssumeCapacity(ev);
            }
        }

        if (opts.wait) {
            try awaitShards(pjrt_shards.constSlice(), platform, io);
        }

        if (opts.host_events) |events| {
            events.* = local_events;
        } else {
            for (local_events.slice()) |ev| ev.deinit(platform.pjrt_api);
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
        const placement = placementOrPanic(platform, shape_);
        const ty = pjrtx.bufferTypeFromDtype(shape_.dtype());
        errdefer for (buffer._shards.slice()) |shard| {
            shard.deinit(platform.pjrt_api);
        };

        stdx.debug.assert(platform.devices[0].memory(opts.memory) != null, "Device doesn't have {} memory", .{opts.memory});

        for (platform.physical_mesh.devices_in_canonical_order) |device| {
            const memory = platform.devices[device.id].memory(opts.memory).?;
            const args: pjrt.Client.CreateUninitializedBufferArgs = .{
                // Change for each device
                .dst = .{ .memory = memory.pjrt_memory },
                // Constant across devices
                .layout = null,
                .dims = placement.local_dims.constSlice(),
                .element_type = ty,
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
        stdx.debug.assert(self._shape.hostByteSize() == @sizeOf(T), "Buffer {f} has {d} bytes of data, can't load it to a {s} with {d} bytes", .{ self, self._shape.hostByteSize(), @typeName(T), @sizeOf(T) });
        var res: T = undefined;

        try self.toSlice(io, .init(self.shape(), std.mem.asBytes(&res)));

        return res;
    }

    /// Copies the content of the Buffer to the provided slice.
    pub fn toSlice(self: Buffer, io: std.Io, slice: Slice) !void {
        stdx.debug.assert(self._shape.eql(slice.shape), "Buffer shape {f} doesn't match destination slice {f}", .{ self._shape, slice.shape });

        const placement = placementOrPanic(self._platform, self._shape);
        const local_shape = placement.localShape(self._shape);
        if (local_shape.count() == 0) return;

        for (self._shards.constSlice(), 0..) |shard, shard_index| {
            // TODO: handle replicated information, we shouldn't iterate over all the devices unless needed
            const sub_slice = placement.shardSlice(shard_index, slice);
            if (!sub_slice.isContiguous()) return error.NonContiguousShardRead;

            const host_layout = try rowMajorHostLayout(self._platform.pjrt_api, shard, local_shape);

            if (try shard.toHostBuffer(self._platform.pjrt_api, sub_slice.data(), host_layout)) |event| {
                defer event.deinit(self._platform.pjrt_api);
                try event.await(self._platform.pjrt_api, io);
            }

            pjrtx.signExtendSubByteInts(local_shape.dtype(), sub_slice.data());
        }
    }

    /// Copies the content of the Buffer to the provided slice.
    /// The returned slice owns the memory.
    pub fn toSliceAlloc(self: Buffer, allocator: std.mem.Allocator, io: std.Io) !Slice {
        const slice = try Slice.alloc(allocator, self.shape());
        errdefer slice.free(allocator);

        const placement = placementOrPanic(self._platform, self._shape);
        const local_shape = placement.localShape(self._shape);
        if (local_shape.count() == 0) return slice;

        if (placement.shardSlice(0, slice).isContiguous()) {
            for (self._shards.constSlice(), 0..) |shard, shard_index| {
                const sub_slice = placement.shardSlice(shard_index, slice);
                const host_layout = try rowMajorHostLayout(self._platform.pjrt_api, shard, local_shape);
                if (try shard.toHostBuffer(self._platform.pjrt_api, sub_slice.data(), host_layout)) |event| {
                    defer event.deinit(self._platform.pjrt_api);
                    try event.await(self._platform.pjrt_api, io);
                }
            }
        } else {
            const shard_slice: Slice = try .alloc(allocator, local_shape);
            defer shard_slice.free(allocator);

            for (self._shards.constSlice(), 0..) |shard, shard_index| {
                const sub_slice = placement.shardSlice(shard_index, slice);
                const host_layout = try rowMajorHostLayout(self._platform.pjrt_api, shard, local_shape);

                if (try shard.toHostBuffer(self._platform.pjrt_api, shard_slice.data(), host_layout)) |event| {
                    defer event.deinit(self._platform.pjrt_api);
                    try event.await(self._platform.pjrt_api, io);
                }

                sub_slice.copy(shard_slice.constData());
            }
        }

        pjrtx.signExtendSubByteInts(local_shape.dtype(), slice.data());

        return slice;
    }

    /// The memory used by this Buffer across all devices
    /// ie: `num_devices * shard_byte_size`
    /// `shard_byte_size` can be up to `self.shape().byteSize()` when the buffer is fully replicated.
    pub fn byteSize(self: Buffer) usize {
        const placement = placementOrPanic(self._platform, self._shape);
        return placement.localShape(self._shape).byteSize() * self._shards.len;
    }

    pub fn opaqueDevicePtr(self: Buffer, device_id: usize) *anyopaque {
        return self._shards.get(device_id).opaqueDeviceMemoryDataPointer(self._platform.pjrt_api) catch unreachable;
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

    return .tiled(.{
        .minor_to_major = row_major,
        .tile_dims = &.{},
        .tile_dims_sizes = &.{},
    });
}

fn placementOrPanic(platform: *const Platform, shape: Shape) Sharding.Placement {
    var sh = shape;
    if (sh._sharding.mesh == null) sh._sharding.mesh = platform.replicated_mesh;
    return Sharding.Placement.init(&sh) catch |err| {
        @branchHint(.cold);
        std.debug.panic("Buffer shape {f} is incompatible with its mesh: {t}", .{ shape, err });
    };
}

test "device round-trip" {
    const zml = @import("core.zig");
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const platform = zml.testing.env();
    const tp = zml.testing.tpMesh();

    inline for (&[_]DataType{.u32} ++ DataType.sub_byte_types) |dtype| {
        const T = dtype.toZigType();

        const base: Shape = .init(.{ .b = 8, .d = 8 }, dtype);
        const x_h: Slice = try .alloc(allocator, base);
        defer x_h.free(allocator);

        for (x_h.items(T), 0..) |*v, i| v.* = switch (comptime dtype) {
            .u32 => @intCast(i),
            else => @bitCast(@as(@Int(.unsigned, dtype.bitSizeOf()), @truncate(i))),
        };

        var row_sharded = x_h;
        row_sharded.shape = base.withPartitioning(tp, .{ .b = .model });

        var x_d: zml.Buffer = try .fromSlice(io, platform, row_sharded);
        defer x_d.deinit();

        try std.testing.expectEqual(platform.devices.len, x_d.numShards());

        const x_h_reborn = try x_d.toSliceAlloc(allocator, io);
        defer x_h_reborn.free(allocator);

        try zml.testing.expectClose(io, row_sharded, x_h_reborn, .exact_match);

        const x_h_dst = try Slice.alloc(allocator, row_sharded.shape);
        defer x_h_dst.free(allocator);

        try x_d.toSlice(io, x_h_dst);
        try zml.testing.expectClose(io, row_sharded, x_h_dst, .exact_match);

        var col_sharded = x_h;
        col_sharded.shape = base.withPartitioning(tp, .{ .d = .model });

        var col_d: zml.Buffer = try .fromSlice(io, platform, col_sharded);
        defer col_d.deinit();

        const col_reborn = try col_d.toSliceAlloc(allocator, io);
        defer col_reborn.free(allocator);

        try zml.testing.expectClose(io, col_sharded, col_reborn, .exact_match);

        if (platform.target != .metal and platform.target != .tpu) {
            var view = try x_d.createView();
            defer view.deinit();

            const view_out = try view.toSliceAlloc(allocator, io);
            defer view_out.free(allocator);

            try zml.testing.expectClose(io, row_sharded, view_out, .exact_match);
        }
    }
}

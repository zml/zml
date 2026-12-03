const std = @import("std");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

const meta = @import("zml/meta");
const pjrt = @import("pjrt");

const Buffer = @import("buffer.zig").Buffer;
const Device = @import("platform.zig").Device;
const Memory = @import("platform.zig").Memory;
const Platform = @import("platform.zig").Platform;
const Tensor = @import("tensor.zig").Tensor;

const log = std.log.scoped(.@"zml/mem");

pub const DmaAllocator = union(enum) {
    passthrough: std.mem.Allocator,
    uib: UninitializedBufferAllocator,
    dmam: DmaMapAllocator,

    pub fn init(parent: std.mem.Allocator, device: *const Device) DmaAllocator {
        return switch (device.platform.target) {
            .cuda => .{ .dmam = .init(parent, device.platform) },
            .rocm, .oneapi, .tpu, .furiosa => .{ .uib = .init(device.memory(.host_pinned).?) },
            .cpu, .neuron, .metal => .{ .passthrough = parent },
        };
    }

    pub fn allocator(self: *const DmaAllocator) std.mem.Allocator {
        return switch (self.*) {
            .passthrough => |a| a,
            inline else => |*a| a.allocator(),
        };
    }
};

pub const UninitializedBufferAllocator = struct {
    memory: *const Memory,

    const Header = struct {
        buffer: *pjrt.Buffer,

        fn payloadAlignment(alignment: Alignment) Alignment {
            return alignment.max(.of(Header));
        }

        fn backingLen(len: usize, alignment: Alignment) ?usize {
            return std.math.add(usize, @sizeOf(Header) + payloadAlignment(alignment).toByteUnits() - 1, len) catch null;
        }

        fn payloadAddress(backing_address: usize, alignment: Alignment) usize {
            return payloadAlignment(alignment).forward(backing_address + @sizeOf(Header));
        }

        fn fromPayload(payload: [*]u8) *Header {
            return @ptrFromInt(@intFromPtr(payload) - @sizeOf(Header));
        }
    };

    pub fn init(memory: *const Memory) UninitializedBufferAllocator {
        return .{
            .memory = memory,
        };
    }

    pub fn allocator(self: *const UninitializedBufferAllocator) std.mem.Allocator {
        return .{
            .ptr = @constCast(self),
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, _: usize) ?[*]u8 {
        const self: *UninitializedBufferAllocator = @ptrCast(@alignCast(ctx));
        const pjrt_api = self.memory.platform.pjrt_api;
        const pjrt_client = self.memory.platform.pjrt_client;

        const total_len = Header.backingLen(len, alignment) orelse return null;

        const pjrt_buffer = pjrt_client.createUninitializedBuffer(pjrt_api, .{
            .dims = &.{@intCast(total_len)},
            .element_type = .u8,
            .layout = .tiled(.{
                .minor_to_major = &.{0},
                .tile_dims = &.{},
                .tile_dims_sizes = &.{},
            }),
            .dst = .{ .memory = self.memory.pjrt_memory },
        }) catch return null;

        const opaque_ptr: [*]u8 = @ptrCast(pjrt_buffer.opaqueDeviceMemoryDataPointer(pjrt_api) catch {
            pjrt_buffer.deinit(pjrt_api);
            return null;
        });
        const payload: [*]u8 = @ptrFromInt(Header.payloadAddress(@intFromPtr(opaque_ptr), alignment));
        std.debug.assert(@intFromPtr(payload) + len <= @intFromPtr(opaque_ptr) + total_len);

        Header.fromPayload(payload).* = .{
            .buffer = pjrt_buffer,
        };

        return payload;
    }

    fn free(ctx: *anyopaque, buf: []u8, alignment: Alignment, ret_addr: usize) void {
        _ = alignment;
        _ = ret_addr;
        const self: *UninitializedBufferAllocator = @ptrCast(@alignCast(ctx));
        const pjrt_api = self.memory.platform.pjrt_api;
        Header.fromPayload(buf.ptr).buffer.deinit(pjrt_api);
    }

    fn resize(ctx: *anyopaque, buf: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) bool {
        _ = ctx;
        _ = buf;
        _ = alignment;
        _ = new_len;
        _ = ret_addr;
        return false;
    }

    fn remap(ctx: *anyopaque, buf: []u8, alignment: Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        _ = ctx;
        _ = buf;
        _ = alignment;
        _ = new_len;
        _ = ret_addr;
        return null;
    }
};

pub const DmaMapAllocator = struct {
    parent: std.mem.Allocator,
    platform: *const Platform,

    pub fn init(parent: std.mem.Allocator, platform: *const Platform) DmaMapAllocator {
        return .{
            .parent = parent,
            .platform = platform,
        };
    }

    pub fn allocator(self: *const DmaMapAllocator) Allocator {
        return .{
            .ptr = @constCast(self),
            .vtable = &.{
                .alloc = alloc,
                .resize = resize,
                .remap = remap,
                .free = free,
            },
        };
    }

    fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
        const self: *const DmaMapAllocator = @ptrCast(@alignCast(ctx));
        const allocation = self.parent.rawAlloc(len, alignment, ret_addr);
        if (allocation) |loc| {
            const data = loc[0..len];
            self.platform.pjrt_client.dmaMap(self.platform.pjrt_api, @ptrCast(data)) catch {
                self.parent.rawFree(data, alignment, ret_addr);
                return null;
            };
        }
        return allocation;
    }

    fn resize(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
        _ = ctx;
        _ = buf;
        _ = alignment;
        _ = new_len;
        _ = ret_addr;
        return false;
    }

    fn remap(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
        _ = ctx;
        _ = buf;
        _ = alignment;
        _ = new_len;
        _ = ret_addr;
        return null;
    }

    fn free(ctx: *anyopaque, buf: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
        const self: *const DmaMapAllocator = @ptrCast(@alignCast(ctx));
        self.platform.pjrt_client.dmaUnmap(self.platform.pjrt_api, buf) catch {};
        self.parent.rawFree(buf, alignment, ret_addr);
    }
};

pub const FixedBufferPool = struct {
    buffer: []u8,
    block_size: usize,
    q_buf: []const u16,
    q: std.Io.Queue(u16),

    pub fn init(allocator: std.mem.Allocator, buffer_: []u8, blocks_: u16) !FixedBufferPool {
        const block_size = @divExact(buffer_.len, blocks_);
        const q_buf = try allocator.alloc(u16, blocks_);
        for (q_buf, 0..) |*idx, i| {
            idx.* = @intCast(i);
        }
        var q: std.Io.Queue(u16) = .init(q_buf);
        q.type_erased.len = q.type_erased.buffer.len; // make the queue full
        return .{
            .buffer = buffer_,
            .block_size = block_size,
            .q = q,
            .q_buf = q_buf,
        };
    }

    pub fn deinit(self: *FixedBufferPool, allocator: std.mem.Allocator) void {
        allocator.free(self.q_buf);
    }

    pub fn get(self: *FixedBufferPool, io: std.Io) ![]u8 {
        const idx = try self.q.getOneUncancelable(io);
        return self.buffer[idx * self.block_size ..][0..self.block_size];
    }

    fn inRange(sub_buffer: []const u8, buffer: []const u8) bool {
        return @intFromPtr(sub_buffer.ptr) >= @intFromPtr(buffer.ptr) and
            @intFromPtr(sub_buffer[sub_buffer.len - 1 ..].ptr) <= @intFromPtr(buffer[buffer.len - 1 ..].ptr);
    }

    pub fn put(self: *FixedBufferPool, io: std.Io, buf: []u8) void {
        // is the pointer in range ?
        std.debug.assert(inRange(buf, self.buffer));
        const idx = @divExact(@intFromPtr(buf.ptr) - @intFromPtr(self.buffer.ptr), self.block_size);
        self.q.putOneUncancelable(io, @intCast(idx)) catch unreachable;
    }
};

pub const DynamicBufferPool = struct {
    const Node = std.SinglyLinkedList.Node;
    const alignment: std.mem.Alignment = .of(Node);

    block_size: usize,
    max_blocks: usize,

    mutex: std.Io.Mutex = .init,
    condition: std.Io.Condition = .init,
    arena_state: std.heap.ArenaAllocator.State = .{},
    /// Blocks returned by `put`. A free block stores its list node in its first bytes.
    free_list: std.SinglyLinkedList = .{},
    in_flight: usize = 0,

    pub fn init(max_blocks: usize, block_size: usize) DynamicBufferPool {
        std.debug.assert(block_size >= @sizeOf(Node));
        return .{
            .block_size = block_size,
            .max_blocks = max_blocks,
        };
    }

    pub fn deinit(self: *DynamicBufferPool, allocator: std.mem.Allocator) void {
        self.arena_state.promote(allocator).deinit();
    }

    pub fn get(self: *DynamicBufferPool, allocator: std.mem.Allocator, io: std.Io) ![]u8 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        while (self.in_flight >= self.max_blocks) {
            try self.condition.wait(io, &self.mutex);
        }

        const block: [*]u8 = if (self.free_list.popFirst()) |node| @ptrCast(node) else block: {
            var arena = self.arena_state.promote(allocator);
            defer self.arena_state = arena.state;
            break :block (try arena.allocator().alignedAlloc(u8, alignment, self.block_size)).ptr;
        };
        self.in_flight += 1;
        return block[0..self.block_size];
    }

    /// `buf` must start at a block returned by `get` and must not be used afterwards.
    pub fn put(self: *DynamicBufferPool, io: std.Io, buf: []u8) void {
        const node: *Node = @ptrCast(@alignCast(buf.ptr));

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        self.free_list.prepend(node);
        self.in_flight -= 1;
        self.condition.signal(io);
    }
};

/// Return a clone of a type with Tensors replaced by Buffer.
/// Non-Tensor metadata is stripped out of the resulting struct.
/// Recursively descends into the type.
pub fn Bufferized(comptime T: type) type {
    @setEvalBranchQuota(10_000);
    return meta.MapRestrict(Tensor, Buffer).map(T);
}

fn bufferizeInner(allocator: std.mem.Allocator, model: anytype, bufferized_: *Bufferized(@TypeOf(model))) !void {
    @setEvalBranchQuota(10_000);
    const Model = @TypeOf(model);
    const ModelBufferized = Bufferized(Model);

    if (ModelBufferized == Buffer) {
        bufferized_.* = .{
            // I'm not sure I like that. I'd rather set all fields but _shards than leaving most of the m undefined.
            ._shape = model._shape,
            ._shards = .empty,
            ._platform = undefined,
        };
        return;
    }

    if (comptime meta.isBoundedArray(Model)) {
        bufferized_.len = model.len;
        for (model.constSlice(), bufferized_.slice()) |src, *dst| {
            try bufferizeInner(allocator, src, dst);
        }
        return;
    }

    const type_info = @typeInfo(ModelBufferized);
    switch (type_info) {
        .@"struct" => |struct_type_info| {
            inline for (struct_type_info.field_names) |field_name| {
                try bufferizeInner(allocator, @field(model, field_name), &@field(bufferized_, field_name));
            }
        },
        .@"union" => {
            switch (model) {
                inline else => |v, tag| {
                    bufferized_.* = @unionInit(ModelBufferized, @tagName(tag), undefined);
                    try bufferizeInner(allocator, v, &@field(bufferized_, @tagName(tag)));
                },
            }
        },
        .optional => |optional_type_info| {
            if (model == null) {
                bufferized_.* = null;
            } else {
                bufferized_.* = @as(optional_type_info.child, undefined);
                try bufferizeInner(allocator, model.?, &bufferized_.*.?);
            }
        },
        .array => for (model, bufferized_) |src, *dst| {
            try bufferizeInner(allocator, src, dst);
        },
        .pointer => |p| {
            switch (p.size) {
                .slice => {
                    bufferized_.* = try allocator.alignedAlloc(p.child, .fromByteUnits(p.attrs.@"align" orelse @alignOf(p.child)), model.len);
                    for (model, bufferized_.*) |src, *dst| {
                        try bufferizeInner(allocator, src, dst);
                    }
                },
                else => unreachable,
            }
        },
        .void, .int, .@"enum", .bool, .enum_literal, .float, .vector => {},
        else => unreachable,
    }
}

/// Convert a model to its bufferized form by replacing Tensor fields with Buffer
/// and allocating any required slices using the provided allocator.
pub inline fn bufferize(allocator: std.mem.Allocator, comptime ModelType: type, model: *const ModelType) !Bufferized(ModelType) {
    var bufferized: Bufferized(ModelType) = undefined;
    try bufferizeInner(allocator, model.*, &bufferized);
    return bufferized;
}

test "UninitializedBufferAllocator payload fits and is aligned" {
    const Header = UninitializedBufferAllocator.Header;

    // 56 bytes at 64-byte alignment used to land entirely past the backing buffer.
    const backing_address: usize = 0x10000;
    const payload_address = Header.payloadAddress(backing_address, .@"64");
    try std.testing.expect(payload_address + 56 <= backing_address + Header.backingLen(56, .@"64").?);

    // A less-aligned PJRT base used to yield a misaligned payload.
    try std.testing.expect(Alignment.@"64".check(Header.payloadAddress(backing_address + 16, .@"64")));
}

test "DynamicBufferPool recycles blocks returned as a prefix" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    var pool: DynamicBufferPool = .init(2, 64);
    defer pool.deinit(allocator);

    const a = try pool.get(allocator, io);
    const b = try pool.get(allocator, io);
    try std.testing.expect(a.ptr != b.ptr);

    // DirectShardWriter returns blocks truncated to the remaining transfer size.
    pool.put(io, a[0..10]);
    const c = try pool.get(allocator, io);
    try std.testing.expectEqual(a.ptr, c.ptr);
    try std.testing.expectEqual(64, c.len);

    pool.put(io, b);
    pool.put(io, c);
    try std.testing.expectEqual(2, pool.free_list.len());
}

test "DynamicBufferPool bounds and owns blocks under contention" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Worker = struct {
        fn run(pool: *DynamicBufferPool, id: u8, in_use: *std.atomic.Value(usize), failed: *std.atomic.Value(bool)) void {
            for (0..200) |_| {
                const buf = pool.get(std.testing.allocator, std.testing.io) catch {
                    failed.store(true, .monotonic);
                    return;
                };
                defer pool.put(std.testing.io, buf);

                if (in_use.fetchAdd(1, .monotonic) >= pool.max_blocks) failed.store(true, .monotonic);
                defer _ = in_use.fetchSub(1, .monotonic);

                @memset(buf, id);
                std.Thread.yield() catch {};
                for (buf) |byte| {
                    if (byte != id) failed.store(true, .monotonic);
                }
            }
        }
    };

    var pool: DynamicBufferPool = .init(2, 64);
    defer pool.deinit(allocator);

    var in_use: std.atomic.Value(usize) = .init(0);
    var failed: std.atomic.Value(bool) = .init(false);

    var group: std.Io.Group = .init;
    defer group.cancel(io);
    for (0..8) |id| group.async(io, Worker.run, .{ &pool, @as(u8, @intCast(id)), &in_use, &failed });
    try group.await(io);

    try std.testing.expect(!failed.load(.monotonic));
    try std.testing.expectEqual(0, pool.in_flight);
    try std.testing.expect(pool.free_list.len() <= pool.max_blocks);
}

test "bufferize handles arrays" {
    const Model = struct { layers: [2]Tensor };
    const model: Model = .{ .layers = .{
        .init(.{4}, .f32),
        .init(.{8}, .f32),
    } };
    const b = try bufferize(std.testing.allocator, Model, &model);
    try std.testing.expectEqual(model.layers[0].shape(), b.layers[0].shape());
    try std.testing.expectEqual(model.layers[1].shape(), b.layers[1].shape());
}

test "bufferize handles slices" {
    var layers = [_]Tensor{
        .init(.{4}, .f32),
        .init(.{8}, .f32),
    };
    const Model = struct { layers: []Tensor };
    const model: Model = .{ .layers = &layers };
    const b = try bufferize(std.testing.allocator, Model, &model);
    defer std.testing.allocator.free(b.layers);
    try std.testing.expectEqual(2, b.layers.len);
    try std.testing.expectEqual(model.layers[1].shape(), b.layers[1].shape());
}

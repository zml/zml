const std = @import("std");

const meta = @import("zml/meta");
const pjrt = @import("pjrt");
const stdx = @import("stdx");
const tracer = @import("zml/profiling").tracer;
pub const VFS = @import("vfs");

const Buffer = @import("buffer.zig").Buffer;
const Bufferized = @import("core.zig").Bufferized;
const CreateOptions = @import("platform.zig").CreateOptions;
const DataType = @import("dtype.zig").DataType;
const Exe = @import("exe.zig").Exe;
const mem = @import("mem.zig");
const Memory = @import("platform.zig").Memory;
const pjrtx = @import("pjrtx.zig");
const Platform = @import("platform.zig").Platform;
const safetensors = @import("safetensors.zig");
const Shape = @import("shape.zig").Shape;
const Sharding = @import("Sharding.zig");
const Placement = Sharding.Placement;
const Slice = @import("slice.zig").Slice;
const Tensor = @import("tensor.zig").Tensor;

const log = std.log.scoped(.@"zml/io");

pub const TensorStore = struct {
    pub const Binding = struct {
        tensors: []*safetensors.Tensor,
        transformed: bool,
        memory: Memory.Kind = .default,
    };

    registry: *safetensors.TensorRegistry,
    meshes: []const *const Sharding.Mesh,
    id_to_sources: std.AutoHashMapUnmanaged(Tensor.Id, Binding),
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,

    pub fn fromRegistry(allocator: std.mem.Allocator, registry: *safetensors.TensorRegistry, meshes: []const *const Sharding.Mesh) TensorStore {
        var arena: std.heap.ArenaAllocator = .init(allocator);
        return .{
            .registry = registry,
            .meshes = arena.allocator().dupe(*const Sharding.Mesh, meshes) catch @panic("OOM"),
            .id_to_sources = .empty,
            .allocator = allocator,
            .arena = arena,
        };
    }

    pub fn deinit(self: *TensorStore) void {
        self.id_to_sources.deinit(self.allocator);
        self.arena.deinit();
    }

    /// Record in the store which source back a tensor ID
    fn putSourcesNoClobber(self: *TensorStore, id: Tensor.Id, sources: Binding) std.mem.Allocator.Error!void {
        const gop = try self.id_to_sources.getOrPut(self.allocator, id);
        if (gop.found_existing) {
            stdx.debug.panic("Id {} already has associated sources", .{id});
        }
        errdefer self.id_to_sources.removeByPtr(gop.key_ptr);

        gop.value_ptr.* = sources;
    }

    fn getPtrFromKey(self: *const TensorStore, key: []const u8) ?*safetensors.Tensor {
        const tensor_desc_ptr = self.registry.tensors.getPtr(key) orelse return null;
        return tensor_desc_ptr;
    }

    fn dupeSource(self: *TensorStore, key: []const u8) ?*safetensors.Tensor {
        const entry = self.getPtrFromKey(key) orelse return null;

        const copy = self.arena.allocator().create(safetensors.Tensor) catch @panic("OOM");
        copy.* = entry.*;

        return copy;
    }

    fn getPtrFromId(self: *const TensorStore, id: usize) ?*safetensors.Tensor {
        const sources = self.id_to_sources.get(id) orelse return null;
        stdx.debug.assert(sources.tensors.len == 1, "Expect tensor with id {} to have only one source, got {}", .{ id, sources.tensors.len });
        return sources.tensors[0];
    }

    pub fn getReader(self: *const TensorStore, key: []const u8, io: std.Io, buffer: []u8) !safetensors.TensorReader {
        return self.registry.reader(io, key, buffer);
    }

    pub fn getReaderById(self: *const TensorStore, id: usize, io: std.Io, buffer: []u8) !safetensors.TensorReader {
        const sources = self.id_to_sources.get(id) orelse return error.NotFound;
        stdx.debug.assert(sources.tensors.len == 1, "Expect tensor with id {} to have only one source, got {}", .{ id, sources.tensors.len });

        return sources.tensors[0].reader(io, buffer, .{});
    }

    pub fn getSourcesById(self: *const TensorStore, id: Tensor.Id) ?Binding {
        return self.id_to_sources.get(id);
    }

    pub fn getShape(self: *const TensorStore, key: []const u8) ?Shape {
        const entry_ptr = self.getPtrFromKey(key) orelse return null;
        return entry_ptr.shape;
    }

    pub fn view(self: *TensorStore) View {
        return .{ .store = self };
    }

    pub fn mesh(store: *const TensorStore, name: @EnumLiteral()) *const Sharding.Mesh {
        const name_slice = @tagName(name);
        for (store.meshes) |m| {
            if (std.mem.eql(u8, name_slice, m.name)) {
                return m;
            }
        }
        std.debug.panic(
            \\Found no meshes named {s} in TensorStore.
            \\Try passing more meshes to `zml.TensorStore.fromRegistry`.
            \\Known meshes: {f}
        , .{ name_slice, stdx.fmt.slice(store.meshes) });
    }

    pub const View = struct {
        store: *TensorStore,

        prefix_buffer: [256]u8 = undefined,
        prefix_length: usize = 0,

        pub fn root(self: *const View) View {
            return .{
                .store = self.store,
            };
        }

        pub fn parent(self: *const View) View {
            const slice = self.prefix() orelse unreachable;
            const index = std.mem.lastIndexOfScalar(u8, slice[0 .. slice.len - 1], '.') orelse return self.root();
            var buffer: [256]u8 = undefined;
            @memcpy(buffer[0 .. index + 1], slice[0 .. index + 1]);
            return .{
                .store = self.store,
                .prefix_buffer = buffer,
                .prefix_length = index + 1,
            };
        }

        pub fn withPrefix(self: *const View, prefix_: []const u8) View {
            var buffer: [256]u8 = undefined;
            const new_prefix = makeKey(&buffer, "{s}{s}.", .{ self.prefix() orelse "", prefix_ });

            return .{
                .store = self.store,
                .prefix_buffer = buffer,
                .prefix_length = new_prefix.len,
            };
        }

        pub fn withLayer(self: *const View, index: usize) View {
            var buffer: [256]u8 = undefined;
            const new_prefix = makeKey(&buffer, "{s}{d}.", .{ self.prefix() orelse "", index });

            return .{
                .store = self.store,
                .prefix_buffer = buffer,
                .prefix_length = new_prefix.len,
            };
        }

        pub fn prefix(self: *const View) ?[]const u8 {
            return if (self.prefix_length == 0) null else self.prefix_buffer[0..self.prefix_length];
        }

        pub fn hasKey(self: *const View, subkey: []const u8) bool {
            var buffer: [256]u8 = undefined;
            const key = makeKey(&buffer, "{s}{s}", .{ self.prefix() orelse "", subkey });
            return for (self.store.registry.tensors.keys()) |k| {
                if (std.mem.startsWith(u8, k, key)) break true;
            } else false;
        }

        /// Creates a zml.Tensor from a specific entry in the store.
        pub fn createTensor(self: View, subkey: []const u8, tags: anytype, mesh_: @EnumLiteral(), partitioning: anytype) Tensor {
            return self.maybeCreateTensor(subkey, tags, mesh_, partitioning) orelse
                stdx.debug.panic("Checkpoint has no tensor named {s}{s}", .{ self.prefix() orelse "", subkey });
        }

        pub fn maybeCreateTensor(self: View, subkey: []const u8, tags: anytype, mesh_: @EnumLiteral(), partitioning: anytype) ?Tensor {
            const parsed_tags: ?[]const Shape.Tag = comptime parseTags(tags);
            if (mesh_ == .replicated) {
                return self.maybeCreateTensorInternal(subkey, parsed_tags, .replicated);
            }

            const resolved_mesh = self.store.mesh(mesh_);
            if (@TypeOf(partitioning) == Sharding.Partitioning) {
                return self.maybeCreateTensorInternal(subkey, parsed_tags, .{ .mesh = resolved_mesh, .partition = partitioning });
            }
            // Unspecified tensor axes are treated as replicated
            const partition: Sharding.Partitioning = if (parsed_tags) |p_tags|
                .parse(p_tags, resolved_mesh, .replicated, partitioning)
            else
                partitioning;
            return self.maybeCreateTensorInternal(subkey, parsed_tags, .{ .mesh = resolved_mesh, .partition = partition });
        }

        pub fn createHostPinnedTensor(self: View, subkey: []const u8, tags: anytype, mesh_: @EnumLiteral(), partitioning: anytype) Tensor {
            return self.maybeCreateHostPinnedTensor(subkey, tags, mesh_, partitioning) orelse
                stdx.debug.panic("Checkpoint has no tensor named {s}{s}", .{ self.prefix() orelse "", subkey });
        }

        pub fn maybeCreateHostPinnedTensor(self: View, subkey: []const u8, tags: anytype, mesh_: @EnumLiteral(), comptime partitioning: anytype) ?Tensor {
            const tensor = self.maybeCreateTensor(subkey, comptime parseTags(tags), mesh_, partitioning);
            if (tensor) |t| {
                const storage = self.store.id_to_sources.getPtr(t.id);
                storage.?.memory = .host_pinned;
            }
            return tensor;
        }

        pub fn createReplicatedTensor(self: View, subkey: []const u8, tags: anytype) Tensor {
            return self.maybeCreateTensorInternal(subkey, comptime parseTags(tags), .replicated) orelse
                stdx.debug.panic("Checkpoint has no tensor named {s}{s}", .{ self.prefix() orelse "", subkey });
        }

        fn maybeCreateTensorInternal(self: View, subkey: []const u8, tags: ?[]const Shape.Tag, sharding: Sharding) ?Tensor {
            var buffer: [256]u8 = undefined;
            const key = makeKey(&buffer, "{s}{s}", .{ self.prefix() orelse "", subkey });
            const source = self.store.dupeSource(key) orelse return null;

            const sources = self.store.arena.allocator().alloc(*safetensors.Tensor, 1) catch |e| std.debug.panic("Not handling {} errors", .{e});
            errdefer self.store.arena.allocator().free(sources);
            sources[0] = source;

            var shape = source.shape;
            if (tags) |user_tags| {
                stdx.debug.assert(user_tags.len == shape.rank(), "tensor {s} from store has shape {f}, but `createTensor` got only {d} tags: {f}", .{ key, source.shape, user_tags.len, stdx.fmt.stringsZ(user_tags) });
                @memcpy(shape._tags.slice(), user_tags);
            }
            shape._sharding = sharding;
            if (sharding.mesh) |mesh_| shape = shape.withPartitioning(mesh_, sharding.partition);

            const tensor: Tensor = .fromShape(shape);
            self.store.putSourcesNoClobber(tensor.id, .{ .tensors = sources, .transformed = false, .memory = .default }) catch |e| std.debug.panic("Not handling {} errors", .{e});

            return tensor;
        }

        /// Accepts "null" as tags
        fn parseTags(tags: anytype) ?[]const Shape.Tag {
            return if (@TypeOf(tags) == @TypeOf(null)) null else Shape.parseTags(tags);
        }

        pub fn maybeCreateBinding(self: View, sources: []const []const u8, shape: Shape) ?Tensor {
            const arena = self.store.arena.allocator();

            var tensor_list = std.ArrayList(*safetensors.Tensor).initCapacity(arena, sources.len) catch |e| std.debug.panic("Not handling {} errors", .{e});
            defer tensor_list.deinit(arena);

            var buffer: [256]u8 = undefined;
            for (sources) |subkey| {
                const key = makeKey(&buffer, "{s}{s}", .{ self.prefix() orelse "", subkey });
                const tensor = self.store.dupeSource(key) orelse return null;
                tensor_list.appendAssumeCapacity(tensor);
            }

            const tensors = tensor_list.toOwnedSlice(arena) catch unreachable;
            errdefer arena.free(tensors);

            const tensor: Tensor = .fromShape(shape);
            self.store.putSourcesNoClobber(tensor.id, .{ .tensors = tensors, .transformed = true }) catch |e| std.debug.panic("Not handling {} errors", .{e});

            return tensor;
        }

        /// Creates a tensor of `shape` backed by `sources`, in this order. Unlike
        /// `maybeCreateBinding`, the sources need not be whole checkpoint tensors: see
        /// `safetensors.Tensor.sliceFirstAxis`. A single source is copied by the loader as
        /// stored; several are left for the caller to assemble.
        pub fn createBindingFromSources(self: View, sources: []const safetensors.Tensor, shape: Shape) Tensor {
            const arena = self.store.arena.allocator();

            const tensors = arena.alloc(*safetensors.Tensor, sources.len) catch |e| std.debug.panic("Not handling {} errors", .{e});
            for (sources, tensors) |source, *copy| {
                copy.* = arena.create(safetensors.Tensor) catch |e| std.debug.panic("Not handling {} errors", .{e});
                copy.*.* = source;
            }

            const tensor: Tensor = .fromShape(shape);
            self.store.putSourcesNoClobber(tensor.id, .{ .tensors = tensors, .transformed = sources.len > 1 }) catch |e| std.debug.panic("Not handling {} errors", .{e});

            return tensor;
        }

        /// The checkpoint tensor stored as `subkey`, null when the checkpoint has none.
        pub fn getSource(self: View, subkey: []const u8) ?safetensors.Tensor {
            var buffer: [256]u8 = undefined;
            const key = makeKey(&buffer, "{s}{s}", .{ self.prefix() orelse "", subkey });
            const source = self.store.getPtrFromKey(key) orelse return null;
            return source.*;
        }

        pub fn getShape(self: View, subkey: []const u8) ?Shape {
            var buffer: [256]u8 = undefined;
            const key = makeKey(&buffer, "{s}{s}", .{ self.prefix() orelse "", subkey });
            return self.store.getShape(key);
        }

        pub fn getShapeOpts(self: View, subkey: []const u8, opts: struct { no_prefix: bool = false }) ?Shape {
            var buffer: [256]u8 = undefined;
            const key = if (opts.no_prefix)
                subkey
            else b: {
                break :b makeKey(&buffer, "{s}{s}", .{ self.prefix() orelse "", subkey });
            };
            return self.store.getShape(key);
        }

        pub fn getReader(self: View, subkey: []const u8, io: std.Io, buffer: []u8) !safetensors.TensorReader {
            var key_buffer: [256]u8 = undefined;
            const key = makeKey(&key_buffer, "{s}{s}", .{ self.prefix() orelse "", subkey });
            return self.store.getReader(key, io, buffer);
        }

        pub fn count(self: View) usize {
            var count_: usize = 0;
            const prefix_ = self.prefix() orelse "";
            var it = self.store.registry.tensors.iterator();
            while (it.next()) |item| {
                const key = item.key_ptr.*;
                if (std.mem.startsWith(u8, key, prefix_)) {
                    count_ += 1;
                }
            }
            return count_;
        }

        fn makeKey(buffer: []u8, comptime fmt: []const u8, args: anytype) []const u8 {
            const key = std.fmt.bufPrint(buffer, fmt, args) catch
                std.debug.panic("Expected key to be less than {} characters", .{buffer.len});
            return key;
        }
    };
};

pub const Loader = struct {
    allocator: std.mem.Allocator,
    platform: *const Platform,
    dma_allocators: []const mem.DmaAllocator,
    dma_chunk_size: usize,
    pinned_buffer_pools: []mem.DynamicBufferPool,
    host_staging_pool: HostStagingPool,
    group: stdx.Io.LimitedGroup,
    bytes_loaded: std.atomic.Value(usize) = .init(0),
    delivered: std.AutoHashMapUnmanaged(Tensor.Id, void) = .empty,

    pub const Opts = struct {
        pub const default: Opts = .{
            .parallelism = 1,
            .dma_chunks = 2,
            .dma_chunk_size = 4096,
        };
        parallelism: usize,
        dma_chunks: usize,
        dma_chunk_size: usize,
    };

    pub fn init(allocator: std.mem.Allocator, platform: *const Platform, opts: Opts) error{OutOfMemory}!Loader {
        const pool_count = platform.devices.len;
        const dma_allocators = try allocator.alloc(mem.DmaAllocator, pool_count);
        errdefer allocator.free(dma_allocators);
        for (platform.devices, 0..) |*device, i| {
            dma_allocators[i] = .init(allocator, device);
        }

        const buffer_pools = try allocator.alloc(mem.DynamicBufferPool, pool_count);
        errdefer allocator.free(buffer_pools);
        for (buffer_pools) |*pool_| {
            pool_.* = .init(opts.dma_chunks, opts.dma_chunk_size);
        }
        errdefer for (buffer_pools, 0..) |*pool_, i| {
            pool_.deinit(dma_allocators[i].allocator());
        };

        return .{
            .allocator = allocator,
            .platform = platform,
            .dma_allocators = dma_allocators,
            .dma_chunk_size = opts.dma_chunk_size,
            .pinned_buffer_pools = buffer_pools,
            .host_staging_pool = .init(platform.pjrt_api, opts.parallelism),
            .group = .init(opts.parallelism),
        };
    }

    pub fn deinit(self: *Loader) void {
        self.host_staging_pool.deinit(self.allocator);
        self.delivered.deinit(self.allocator);
        for (self.pinned_buffer_pools, self.dma_allocators) |*pool, *dma_allocator| pool.deinit(dma_allocator.allocator());
        self.allocator.free(self.pinned_buffer_pools);
        self.allocator.free(self.dma_allocators);
    }

    pub fn await(self: *Loader, io: std.Io) std.Io.Cancelable!void {
        try self.group.await(io);
        self.host_staging_pool.awaitAll(io);
    }

    pub fn openWriter(
        self: *Loader,
        io: std.Io,
        shape: Shape,
        buffer: *Buffer,
        memory: Memory.Kind,
    ) !MemoryWriter {
        return MemoryWriter.initWithStagingPool(
            self.allocator,
            io,
            self.platform,
            self.pinned_buffer_pools,
            self.dma_allocators,
            self.dma_chunk_size,
            &self.host_staging_pool,
            shape,
            buffer,
            memory,
        );
    }

    pub const LoadOpts = struct {
        progress: ?*std.Progress.Node = null,
    };

    pub const LoadError = error{TransformedTensorNotDelivered};

    pub fn load(self: *Loader, io: std.Io, comptime T: type, model: *const T, buffers: *Bufferized(T), store: *const TensorStore, opts: LoadOpts) LoadError!void {
        const tensor_count = meta.count(Tensor, model);

        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        defer arena.deinit();

        const flattened_buffers = arena.allocator().alloc(*Buffer, tensor_count) catch @panic("Errors can't be handled in `loadInner`");
        meta.forEachVisit(buffers, *Buffer, struct {
            fn call(i: usize, buffer: *Buffer, flattened_buffers_: []*Buffer) void {
                flattened_buffers_[i] = buffer;
            }
        }.call, .{flattened_buffers});

        const flattened_tensors = arena.allocator().alloc(*const Tensor, tensor_count) catch @panic("Errors can't be handled in `loadInner`");
        meta.forEachVisit(model, *const Tensor, struct {
            fn call(i: usize, tensor: *const Tensor, flattened_tensors_: []*const Tensor) void {
                flattened_tensors_[i] = tensor;
            }
        }.call, .{flattened_tensors});

        // Refuse before scheduling anything, so a failure leaves no task in flight.
        var missing: usize = 0;
        for (flattened_tensors) |tensor| {
            const sources = store.getSourcesById(tensor.id) orelse continue;
            if (!sources.transformed or self.delivered.contains(tensor.id)) {
                continue;
            }

            missing += 1;
            logNotDelivered(arena.allocator(), tensor, sources.tensors);
        }

        if (missing != 0) {
            return error.TransformedTensorNotDelivered;
        }

        for (flattened_tensors, flattened_buffers) |tensor, buffer| {
            if (store.getSourcesById(tensor.id)) |sources| {
                if (sources.transformed) continue;
            }

            self.group.async(io, defaultCallback, .{ self, io, tensor, buffer, store, opts });
        }
    }

    fn logNotDelivered(arena: std.mem.Allocator, tensor: *const Tensor, sources: []const *safetensors.Tensor) void {
        const max_names = 8;
        var names: std.Io.Writer.Allocating = .init(arena);
        for (sources[0..@min(sources.len, max_names)], 0..) |source, i| {
            names.writer.print("{s}{s}", .{ if (i != 0) ", " else "", source.name }) catch break;
        }

        if (sources.len > max_names) {
            names.writer.print(" and {} more", .{sources.len - max_names}) catch {};
        }

        log.err("Transformed tensor {} {f} was not delivered by loadExecute before load; sources: {s}", .{ tensor.id, tensor.shape(), names.written() });
    }

    pub fn loadBuffer(loader: *Loader, io: std.Io, buffer: *Buffer, tensor: *const Tensor, store: *const TensorStore, opts: LoadOpts) void {
        loader.group.async(io, defaultCallback, .{ loader, io, tensor, buffer, store, opts });
    }

    fn defaultCallback(self: *Loader, io: std.Io, tensor: *const Tensor, buffer: *Buffer, store: *const TensorStore, opts: LoadOpts) void {
        const sources = store.getSourcesById(tensor.id) orelse {
            std.log.debug("Failed to get sources for tensor with id: {}", .{tensor.id});
            return;
        };
        stdx.debug.assert(!sources.transformed and sources.tensors.len == 1, "Tensor {} is transformed or has {} sources; `load` only streams single-source tensors", .{ tensor.id, sources.tensors.len });

        self.loadSingleInner(io, sources.tensors[0], tensor.shape(), buffer, sources.memory, opts) catch |e| {
            log.err("Errors are not handled in `defaultCallback`, got {}", .{e});
            unreachable;
        };
    }

    fn loadSingle(self: *Loader, io: std.Io, source: *safetensors.Tensor, shape: Shape, buffer: *Buffer, loaded: *bool, opts: LoadOpts) void {
        self.loadSingleInner(io, source, shape, buffer, .device, opts) catch |e| {
            log.err("Failed to load tensor {s}: {}", .{ source.name, e });
            loaded.* = false;
            return;
        };
        loaded.* = true;
    }

    fn loadSingleInner(
        self: *Loader,
        io: std.Io,
        source: *const safetensors.Tensor,
        shape: Shape,
        buffer: *Buffer,
        memory: Memory.Kind,
        opts: LoadOpts,
    ) !void {
        const sources = [_]*const safetensors.Tensor{source};
        try self.loadConcatenated(io, &sources, shape, buffer, memory, opts);
    }

    /// Streams one or more checkpoint slices, concatenated in order, into `buffer` with `shape`.
    /// On `.buffered` backends, reads large single tensors in parallel axis-0 slices and reads
    /// multi-source concatenations in parallel directly into the pooled host staging buffer.
    pub fn loadConcatenated(
        self: *Loader,
        io: std.Io,
        sources: []const *const safetensors.Tensor,
        shape: Shape,
        buffer: *Buffer,
        memory: Memory.Kind,
        opts: LoadOpts,
    ) !void {
        var result: Buffer = undefined;
        var writer = try self.openWriter(io, shape, &result, memory);
        defer writer.deinit(self.allocator);
        // Direct writers allocate the destination at init; buffered writers do so at flush.
        errdefer if (writer == .direct) result.deinit();

        const scale = 1024;
        var node = if (opts.progress) |progress|
            progress.start(if (sources.len > 0) sources[0].name else "tensor", shape.byteSize() / scale)
        else
            null;
        defer if (node) |*n| n.end();
        if (node) |*n| writer.setProgress(n);
        defer if (node != null) writer.setProgress(null);

        const pad_cols: ?struct { src_row_bytes: usize, dst_row_bytes: usize } = blk: {
            if (shape.rank() != 2 or sources.len == 0) break :blk null;
            const first = sources[0].shape;
            if (first.rank() != 2 or first.dtype() != shape.dtype()) break :blk null;
            if (first.dim(1) >= shape.dim(1)) break :blk null;
            if (shape.dtype().bitSizeOf() < 8 or shape.dtype().bitSizeOf() % 8 != 0) break :blk null;
            const elem_bytes = shape.dtype().sizeOf();
            var total_rows: i64 = 0;
            for (sources) |source| {
                if (source.shape.rank() != 2 or source.shape.dtype() != shape.dtype() or source.shape.dim(1) != first.dim(1)) {
                    return error.InvalidConcatenatedSize;
                }
                total_rows += source.shape.dim(0);
            }
            if (total_rows != shape.dim(0)) return error.InvalidConcatenatedSize;
            break :blk .{
                .src_row_bytes = @as(usize, @intCast(first.dim(1))) * elem_bytes,
                .dst_row_bytes = @as(usize, @intCast(shape.dim(1))) * elem_bytes,
            };
        };

        if (writer == .buffered) {
            const dst = writer.buffered.interface.buffer;
            if (pad_cols) |pad| {
                if (shape.byteSize() == dst.len) {
                    try readMultiParallelPadded(io, sources, dst, pad.src_row_bytes, pad.dst_row_bytes);
                    writer.buffered.interface.end = dst.len;
                    _ = self.bytes_loaded.fetchAdd(dst.len, .monotonic);
                    if (node) |*n| n.setCompletedItems(dst.len / scale);
                    try writer.interface().flush();
                    buffer.* = result;
                    return;
                }
            } else if (sources.len == 1) {
                const source = sources[0];
                const total_bytes = source.shape.byteSize();
                if (total_bytes == dst.len and total_bytes >= 16 * 1024 * 1024 and
                    source.shape.rank() >= 1 and source.shape.dim(0) >= 8 and
                    source.shape.setDim(0, 1).hasWholeBytes())
                {
                    try readSingleParallel(io, source.*, dst);
                    writer.buffered.interface.end = dst.len;
                    _ = self.bytes_loaded.fetchAdd(dst.len, .monotonic);
                    if (node) |*n| n.setCompletedItems(dst.len / scale);
                    try writer.interface().flush();
                    buffer.* = result;
                    return;
                }
            } else if (sources.len > 1) {
                var total_bytes: usize = 0;
                var all_whole = true;
                for (sources) |source| {
                    if (!source.shape.hasWholeBytes()) {
                        all_whole = false;
                        break;
                    }
                    total_bytes += source.shape.byteSize();
                }
                if (all_whole and total_bytes == dst.len and (total_bytes >= 1 * 1024 * 1024 or sources.len >= 8)) {
                    try readMultiParallel(io, sources, dst);
                    writer.buffered.interface.end = dst.len;
                    _ = self.bytes_loaded.fetchAdd(dst.len, .monotonic);
                    if (node) |*n| n.setCompletedItems(dst.len / scale);
                    try writer.interface().flush();
                    buffer.* = result;
                    return;
                }
            }
        }

        var progress_writer: ProgressWriter = undefined;
        const active_writer: *std.Io.Writer = if (node) |*n| blk: {
            progress_writer = .init(writer.interface(), n, .{ .scale = scale });
            break :blk &progress_writer.interface;
        } else writer.interface();
        defer if (node != null) {
            _ = progress_writer.pre();
        };

        var total: usize = 0;
        if (pad_cols) |pad| {
            const pad_bytes = pad.dst_row_bytes - pad.src_row_bytes;
            for (sources) |source| {
                var reader = try source.reader(io, &.{}, .{});
                defer reader.deinit();

                const src_rows: usize = @intCast(source.shape.dim(0));
                for (0..src_rows) |_| {
                    reader.interface.streamExact(active_writer, pad.src_row_bytes) catch return error.TruncatedTensor;
                    try active_writer.splatByteAll(0, pad_bytes);
                }
                const row_total = src_rows * pad.dst_row_bytes;
                _ = self.bytes_loaded.fetchAdd(row_total, .monotonic);
                total += row_total;
            }
        } else {
            for (sources) |source| {
                var reader = try source.reader(io, &.{}, .{});
                defer reader.deinit();

                const streamed = try reader.interface.streamRemaining(active_writer);
                if (streamed != source.shape.byteSize()) return error.TruncatedTensor;
                _ = self.bytes_loaded.fetchAdd(streamed, .monotonic);
                total += streamed;
            }
        }

        if (total != shape.byteSize()) return error.InvalidConcatenatedSize;
        try active_writer.flush();
        buffer.* = result;
    }

    fn readSingleParallel(io: std.Io, source: safetensors.Tensor, dst: []u8) !void {
        const outer_dim = source.shape.dim(0);
        const slice_stride = source.shape.setDim(0, 1).byteSize();
        const num_workers: usize = @min(@as(usize, @intCast(outer_dim)), 32);
        const chunk: i64 = @divCeil(outer_dim, @as(i64, @intCast(num_workers)));

        const Worker = struct {
            fn run(
                w_io: std.Io,
                w_source: safetensors.Tensor,
                w_dst: []u8,
                w_stride: usize,
                start: i64,
                count: i64,
                failed: *std.atomic.Value(bool),
            ) void {
                if (failed.load(.monotonic)) return;
                const sub = w_source.sliceFirstAxis(start, count);
                var reader = sub.reader(w_io, &.{}, .{}) catch {
                    failed.store(true, .release);
                    return;
                };
                defer reader.deinit();

                const off: usize = @intCast(start * @as(i64, @intCast(w_stride)));
                const sz: usize = @intCast(count * @as(i64, @intCast(w_stride)));
                var fixed_w: std.Io.Writer = .fixed(w_dst[off..][0..sz]);
                const streamed = reader.interface.streamRemaining(&fixed_w) catch {
                    failed.store(true, .release);
                    return;
                };
                if (streamed != sz) failed.store(true, .release);
            }
        };

        var failed: std.atomic.Value(bool) = .init(false);
        var group: std.Io.Group = .init;
        defer group.cancel(io);
        for (0..num_workers) |w_idx| {
            const start = @as(i64, @intCast(w_idx)) * chunk;
            if (start >= outer_dim) break;
            const count = @min(chunk, outer_dim - start);
            group.async(io, Worker.run, .{ io, source, dst, slice_stride, start, count, &failed });
        }
        try group.await(io);
        if (failed.load(.acquire)) return error.TruncatedTensor;
    }

    fn readMultiParallel(io: std.Io, sources: []const *const safetensors.Tensor, dst: []u8) !void {
        const num_workers = @min(sources.len, 32);
        const chunk = @divCeil(sources.len, num_workers);

        const Worker = struct {
            fn run(
                w_io: std.Io,
                w_sources: []const *const safetensors.Tensor,
                w_dst: []u8,
                failed: *std.atomic.Value(bool),
            ) void {
                var off: usize = 0;
                for (w_sources) |src| {
                    if (failed.load(.monotonic)) return;
                    const sz = src.shape.byteSize();
                    var reader = src.reader(w_io, &.{}, .{}) catch {
                        failed.store(true, .release);
                        return;
                    };
                    defer reader.deinit();

                    var fixed_w: std.Io.Writer = .fixed(w_dst[off..][0..sz]);
                    const streamed = reader.interface.streamRemaining(&fixed_w) catch {
                        failed.store(true, .release);
                        return;
                    };
                    if (streamed != sz) {
                        failed.store(true, .release);
                        return;
                    }
                    off += sz;
                }
            }
        };

        var failed: std.atomic.Value(bool) = .init(false);
        var group: std.Io.Group = .init;
        defer group.cancel(io);

        var byte_offset: usize = 0;
        for (0..num_workers) |w_idx| {
            const start_i = w_idx * chunk;
            if (start_i >= sources.len) break;
            const end_i = @min(start_i + chunk, sources.len);
            var chunk_bytes: usize = 0;
            for (sources[start_i..end_i]) |src| chunk_bytes += src.shape.byteSize();
            group.async(io, Worker.run, .{
                io,
                sources[start_i..end_i],
                dst[byte_offset..][0..chunk_bytes],
                &failed,
            });
            byte_offset += chunk_bytes;
        }
        try group.await(io);
        if (failed.load(.acquire)) return error.TruncatedTensor;
    }

    fn readMultiParallelPadded(
        io: std.Io,
        sources: []const *const safetensors.Tensor,
        dst: []u8,
        src_row_bytes: usize,
        dst_row_bytes: usize,
    ) !void {
        const num_workers = @min(sources.len, 32);
        const chunk = @divCeil(sources.len, num_workers);

        const Worker = struct {
            fn run(
                w_io: std.Io,
                w_sources: []const *const safetensors.Tensor,
                w_dst: []u8,
                w_src_row: usize,
                w_dst_row: usize,
                failed: *std.atomic.Value(bool),
            ) void {
                var off: usize = 0;
                for (w_sources) |src| {
                    if (failed.load(.monotonic)) return;
                    const src_rows: usize = @intCast(src.shape.dim(0));
                    const src_bytes = src_rows * w_src_row;
                    const dst_bytes = src_rows * w_dst_row;
                    const dst_slice = w_dst[off..][0..dst_bytes];
                    const tail_off = dst_bytes - src_bytes;

                    var reader = src.reader(w_io, &.{}, .{}) catch {
                        failed.store(true, .release);
                        return;
                    };
                    defer reader.deinit();

                    // Stream raw rows into the tail of `dst_slice`, then expand forward in-place.
                    // Since `s_pos(r) - d_pos(r) = (src_rows - r) * (dst_row - src_row) > 0`
                    // and `d_pos(r) + dst_row <= s_pos(r + 1)`, `copyForwards` + zero-fill is exact.
                    var fixed_w: std.Io.Writer = .fixed(dst_slice[tail_off..][0..src_bytes]);
                    const streamed = reader.interface.streamRemaining(&fixed_w) catch {
                        failed.store(true, .release);
                        return;
                    };
                    if (streamed != src_bytes) {
                        failed.store(true, .release);
                        return;
                    }
                    for (0..src_rows) |r| {
                        const s_pos = tail_off + r * w_src_row;
                        const d_pos = r * w_dst_row;
                        std.mem.copyForwards(u8, dst_slice[d_pos..][0..w_src_row], dst_slice[s_pos..][0..w_src_row]);
                        @memset(dst_slice[d_pos + w_src_row .. d_pos + w_dst_row], 0);
                    }
                    off += dst_bytes;
                }
            }
        };

        var failed: std.atomic.Value(bool) = .init(false);
        var group: std.Io.Group = .init;
        defer group.cancel(io);

        var byte_offset: usize = 0;
        for (0..num_workers) |w_idx| {
            const start_i = w_idx * chunk;
            if (start_i >= sources.len) break;
            const end_i = @min(start_i + chunk, sources.len);
            var chunk_bytes: usize = 0;
            for (sources[start_i..end_i]) |src| {
                chunk_bytes += @as(usize, @intCast(src.shape.dim(0))) * dst_row_bytes;
            }
            group.async(io, Worker.run, .{
                io,
                sources[start_i..end_i],
                dst[byte_offset..][0..chunk_bytes],
                src_row_bytes,
                dst_row_bytes,
                &failed,
            });
            byte_offset += chunk_bytes;
        }
        try group.await(io);
        if (failed.load(.acquire)) return error.TruncatedTensor;
    }

    pub fn loadExecute(
        self: *Loader,
        arena: std.mem.Allocator,
        io: std.Io,
        tensor: Tensor,
        buffer: *Buffer,
        store: *const TensorStore,
        exe: *const Exe,
        opts: LoadOpts,
    ) error{ NotFound, OutOfMemory, LoadFailed, Canceled }!void {
        const sources = (store.getSourcesById(tensor.id) orelse return error.NotFound).tensors;
        const buffers = try arena.alloc(Buffer, sources.len);
        const loaded = try arena.alloc(bool, sources.len);
        @memset(loaded, false);
        defer for (buffers, loaded) |*b, l| if (l) b.deinit();

        var node = if (opts.progress) |progress| p: {
            var writer = std.Io.Writer.Allocating.init(arena);
            print: {
                writer.writer.writeAll("Running executable on ") catch break :print;
                for (sources, 0..) |source, i| {
                    writer.writer.print("{s}{s}", .{ if (i != 0) ", " else "", source.name }) catch break :print;
                }
            }
            break :p progress.start(writer.written(), 1);
        } else null;
        defer if (node) |*n| n.end();

        for (sources, 0..) |source, i| {
            self.group.async(io, loadSingle, .{ self, io, source, source.shape, &buffers[i], &loaded[i], .{} });
        }
        self.group.await(io) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
        };

        if (std.mem.findScalar(bool, loaded, false)) |_| {
            return error.LoadFailed;
        }

        var args = try exe.args(arena);
        var results = try exe.results(arena);

        args.set(.{buffers});
        exe.call(io, args, &results, .{ .wait = true });

        buffer.* = results.get(Buffer);
        try self.delivered.put(self.allocator, tensor.id, {});
    }
};

test "Loader.loadExecute cleans up donated and non-donated inputs" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = @import("testing.zig").env();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "inputs", .data = std.mem.asBytes(&[4]i32{ 1, 2, 10, 20 }) });
    const path = try tmp.dir.realPathFileAlloc(io, "inputs", allocator);
    defer allocator.free(path);

    const shape: Shape = .init(.{2}, .i32);
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try registry.registerTensor(.{ .name = "value", .file_uri = path, .shape = shape, .offset = 0 });
    try registry.registerTensor(.{ .name = "weight", .file_uri = path, .shape = shape, .offset = 2 * @sizeOf(i32) });
    var store: TensorStore = .fromRegistry(allocator, &registry, &.{platform.replicated_mesh});
    defer store.deinit();
    var loader = try Loader.init(allocator, platform, .{ .parallelism = 2, .dma_chunks = 2, .dma_chunk_size = 4096 });
    defer loader.deinit();

    inline for (.{ false, true }) |donate| {
        const Functions = struct {
            fn forward(value: Tensor, weight: Tensor) Tensor {
                const sum = value.add(weight);
                return if (donate) sum.reuseBuffer(value) else sum;
            }
        };
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        const tensor = store.view().maybeCreateBinding(&.{ "value", "weight" }, shape) orelse unreachable;
        const exe = try platform.compileFn(allocator, io, Functions.forward, .{ Tensor.fromShape(shape), Tensor.fromShape(shape) }, .{});
        defer exe.deinit();
        try std.testing.expectEqual(@as(usize, @intFromBool(donate)), exe.donated_input_indices.len);

        var output: Buffer = undefined;
        try loader.loadExecute(arena.allocator(), io, tensor, &output, &store, &exe, .{});
        defer output.deinit();
        try std.testing.expectEqual([2]i32{ 11, 22 }, try output.getValue([2]i32, io));
        try std.testing.expect(loader.delivered.contains(tensor.id));
    }
}

pub const ProgressWriter = struct {
    inner: *std.Io.Writer,
    progress: *std.Progress.Node,
    interface: std.Io.Writer,
    total: usize = 0,
    scale: usize,

    pub const InitOpts = struct {
        scale: usize = 1,
    };

    pub fn init(inner_: *std.Io.Writer, progress_: *std.Progress.Node, opts: InitOpts) ProgressWriter {
        return .{
            .inner = inner_,
            .progress = progress_,
            .scale = opts.scale,
            .interface = .{
                .buffer = inner_.buffer,
                .end = inner_.end,
                .vtable = &.{
                    .drain = drain,
                    .flush = flush,
                    .rebase = rebase,
                    .sendFile = sendFile,
                },
            },
        };
    }

    pub fn pre(self: *ProgressWriter) usize {
        self.inner.buffer = self.interface.buffer;
        self.inner.end = self.interface.end;
        return self.inner.end;
    }

    pub fn post(self: *ProgressWriter, len_pre: usize, total: usize) void {
        self.interface.buffer = self.inner.buffer;
        self.interface.end = self.inner.end;
        const drained_pre = len_pre -| self.interface.end;
        self.total += drained_pre + total;
        self.progress.setCompletedItems(self.total / self.scale);
    }

    pub fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *ProgressWriter = @alignCast(@fieldParentPtr("interface", w));
        const len_pre = self.pre();
        errdefer self.post(len_pre, 0);
        const total = try self.inner.vtable.drain(self.inner, data, splat);
        self.post(len_pre, total);
        return total;
    }

    pub fn sendFile(w: *std.Io.Writer, file_reader: *std.Io.File.Reader, limit: std.Io.Limit) std.Io.Writer.FileError!usize {
        const self: *ProgressWriter = @alignCast(@fieldParentPtr("interface", w));
        const len_pre = self.pre();
        errdefer self.post(len_pre, 0);
        const total = try self.inner.vtable.sendFile(self.inner, file_reader, limit);
        self.post(len_pre, total);
        return total;
    }

    pub fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
        const self: *ProgressWriter = @alignCast(@fieldParentPtr("interface", w));
        const len_pre = self.pre();
        defer self.post(len_pre, 0);
        try self.inner.vtable.flush(self.inner);
    }

    pub fn rebase(w: *std.Io.Writer, preserve: usize, capacity: usize) std.Io.Writer.Error!void {
        const self: *ProgressWriter = @alignCast(@fieldParentPtr("interface", w));
        const len_pre = self.pre();
        defer self.post(len_pre, 0);
        try self.inner.vtable.rebase(self.inner, preserve, capacity);
    }
};

/// Reusable host staging pool for `BufferedMemoryWriter` (used by `Loader` on backends like TPU
/// that upload via `Buffer.from`). Reuses allocations across tensors to avoid repeated OS
/// page-faults, and retains PJRT `done_with_host_buffer` events so disk reads for tensor N+1
/// overlap with device H2D tiling/DMA for tensor N.
pub const HostStagingPool = struct {
    const large_threshold_bytes: usize = 64 * 1024 * 1024;
    const max_large_slots: usize = 2;
    const max_small_slots_cap: usize = 8;
    const slot_alignment: std.mem.Alignment = .@"64";

    pub const Slot = struct {
        bytes: []align(64) u8 = &.{},
        host_events: Buffer.HostEvents = .empty,
        large: bool,
        in_use: bool = false,
        release_seq: u64 = 0,
    };

    const Bucket = struct {
        max_slots: usize,
        condition: std.Io.Condition = .init,
        slots: std.ArrayList(*Slot) = .empty,
        in_flight: usize = 0,
    };

    pjrt_api: *const pjrt.Api,
    mutex: std.Io.Mutex = .init,
    small: Bucket,
    large: Bucket,
    next_release_seq: u64 = 1,

    pub fn init(pjrt_api: *const pjrt.Api, parallelism: usize) HostStagingPool {
        return .{
            .pjrt_api = pjrt_api,
            .small = .{ .max_slots = @max(@as(usize, 1), @min(parallelism, max_small_slots_cap)) },
            .large = .{ .max_slots = max_large_slots },
        };
    }

    pub fn deinit(self: *HostStagingPool, allocator: std.mem.Allocator) void {
        inline for (.{ &self.small, &self.large }) |bucket| {
            for (bucket.slots.items) |slot| {
                for (slot.host_events.constSlice()) |ev| {
                    ev.awaitRaw(self.pjrt_api) catch {};
                    ev.deinit(self.pjrt_api);
                }
                slot.host_events = .empty;
                if (slot.bytes.len > 0) allocator.free(slot.bytes);
                allocator.destroy(slot);
            }
            bucket.slots.deinit(allocator);
        }
    }

    pub fn awaitAll(self: *HostStagingPool, io: std.Io) void {
        inline for (.{ &self.small, &self.large }) |bucket| {
            for (bucket.slots.items) |slot| {
                self.awaitSlotEvents(io, slot) catch |err| {
                    log.err("Failed awaiting host staging transfer event: {}", .{err});
                };
            }
        }
    }

    pub fn acquire(self: *HostStagingPool, allocator: std.mem.Allocator, io: std.Io, needed_bytes: usize) !*Slot {
        const is_large = needed_bytes > large_threshold_bytes;
        const bucket = if (is_large) &self.large else &self.small;

        const slot: *Slot = blk: {
            self.mutex.lockUncancelable(io);
            defer self.mutex.unlock(io);

            while (bucket.in_flight >= bucket.max_slots) {
                try bucket.condition.wait(io, &self.mutex);
            }

            // 1. Prefer an idle slot whose previous H2D host events have already finished.
            var ready_fit: ?*Slot = null;
            var ready_largest: ?*Slot = null;
            for (bucket.slots.items) |s| {
                if (s.in_use) continue;
                if (!self.allEventsReady(s.host_events)) continue;
                if (s.bytes.len >= needed_bytes) {
                    if (ready_fit == null or s.bytes.len < ready_fit.?.bytes.len) ready_fit = s;
                } else {
                    if (ready_largest == null or s.bytes.len > ready_largest.?.bytes.len) ready_largest = s;
                }
            }
            if (ready_fit orelse ready_largest) |chosen| {
                chosen.in_use = true;
                bucket.in_flight += 1;
                break :blk chosen;
            }

            // 2. Grow up to max_slots so disk reads overlap with in-flight H2D transfers.
            if (bucket.slots.items.len < bucket.max_slots) {
                const fresh = try allocator.create(Slot);
                errdefer allocator.destroy(fresh);
                fresh.* = .{ .large = is_large, .in_use = true };
                try bucket.slots.append(allocator, fresh);
                bucket.in_flight += 1;
                break :blk fresh;
            }

            // 3. Reuse the oldest-submitted idle slot (preferring one that already fits).
            var oldest_fit: ?*Slot = null;
            var oldest_any: ?*Slot = null;
            for (bucket.slots.items) |s| {
                if (s.in_use) continue;
                if (s.bytes.len >= needed_bytes) {
                    if (oldest_fit == null or s.release_seq < oldest_fit.?.release_seq) oldest_fit = s;
                }
                if (oldest_any == null or s.release_seq < oldest_any.?.release_seq) oldest_any = s;
            }
            const chosen = oldest_fit orelse oldest_any orelse unreachable;
            chosen.in_use = true;
            bucket.in_flight += 1;
            break :blk chosen;
        };

        errdefer self.release(io, slot, .empty);
        try self.awaitSlotEvents(io, slot);

        if (slot.bytes.len < needed_bytes) {
            const new_bytes = try allocator.alignedAlloc(u8, slot_alignment, needed_bytes);
            if (slot.bytes.len > 0) allocator.free(slot.bytes);
            slot.bytes = new_bytes;
        }
        return slot;
    }

    pub fn release(self: *HostStagingPool, io: std.Io, slot: *Slot, host_events: Buffer.HostEvents) void {
        const bucket = if (slot.large) &self.large else &self.small;

        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);

        std.debug.assert(slot.in_use);
        std.debug.assert(slot.host_events.len == 0);
        slot.host_events = host_events;
        slot.release_seq = self.next_release_seq;
        self.next_release_seq += 1;
        slot.in_use = false;
        bucket.in_flight -= 1;
        bucket.condition.signal(io);
    }

    fn allEventsReady(self: *const HostStagingPool, events: Buffer.HostEvents) bool {
        for (events.constSlice()) |ev| {
            if (!ev.isReady(self.pjrt_api)) return false;
        }
        return true;
    }

    fn awaitSlotEvents(self: *const HostStagingPool, io: std.Io, slot: *Slot) pjrt.ApiError!void {
        const events = slot.host_events;
        slot.host_events = .empty;
        var first_err: ?pjrt.ApiError = null;
        for (events.constSlice()) |ev| {
            defer ev.deinit(self.pjrt_api);
            ev.await(self.pjrt_api, io) catch |err| {
                if (first_err == null) first_err = err;
            };
        }
        if (first_err) |err| return err;
    }
};

pub const MemoryWriter = union(enum) {
    direct: DirectMemoryWriter,
    buffered: BufferedMemoryWriter,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        pools: []mem.DynamicBufferPool,
        dma_allocators: []const mem.DmaAllocator,
        dma_chunk_size: usize,
        shape: Shape,
        buffer: *Buffer,
        memory: Memory.Kind,
    ) !MemoryWriter {
        return initWithStagingPool(allocator, io, platform, pools, dma_allocators, dma_chunk_size, null, shape, buffer, memory);
    }

    pub fn initWithStagingPool(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        pools: []mem.DynamicBufferPool,
        dma_allocators: []const mem.DmaAllocator,
        dma_chunk_size: usize,
        host_staging_pool: ?*HostStagingPool,
        shape: Shape,
        buffer: *Buffer,
        memory: Memory.Kind,
    ) !MemoryWriter {
        return switch (platform.target) {
            .cuda, .rocm, .oneapi, .furiosa => .{
                .direct = try .init(allocator, io, platform, pools, dma_allocators, dma_chunk_size, shape, buffer, memory),
            },
            .tpu, .neuron, .cpu, .metal => if (memory == .host_pinned)
                std.debug.panic("Host pinned memory is not supported on {}", .{platform.target})
            else if (host_staging_pool) |pool|
                .{ .buffered = try .initPooled(allocator, io, platform, pool, shape, buffer) }
            else
                .{ .buffered = try .init(allocator, io, platform, shape, buffer) },
        };
    }

    pub fn interface(self: *MemoryWriter) *std.Io.Writer {
        return switch (self.*) {
            .direct => &self.direct.interface,
            .buffered => &self.buffered.interface,
        };
    }

    pub fn deinit(self: *MemoryWriter, allocator: std.mem.Allocator) void {
        switch (self.*) {
            .direct => self.direct.deinit(),
            .buffered => self.buffered.deinit(allocator),
        }
    }

    pub fn setProgress(self: *MemoryWriter, progress: ?*std.Progress.Node) void {
        switch (self.*) {
            .direct => self.direct.setProgress(progress),
            .buffered => {},
        }
    }
};

pub const BufferedMemoryWriter = struct {
    io: std.Io,
    platform: *const Platform,
    slice: Slice,
    buffer: *Buffer,
    pool: ?*HostStagingPool = null,
    slot: ?*HostStagingPool.Slot = null,
    flushed: bool = false,
    interface: std.Io.Writer,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, platform: *const Platform, shape: Shape, buffer: *Buffer) !BufferedMemoryWriter {
        const slice: Slice = try .alloc(allocator, shape);

        return .{
            .io = io,
            .platform = platform,
            .slice = slice,
            .buffer = buffer,
            .interface = .{
                .buffer = slice.data()[0..shape.byteSize()],
                .vtable = &.{
                    .drain = std.Io.Writer.fixedDrain,
                    .flush = flush,
                    .rebase = std.Io.Writer.failingRebase,
                },
            },
        };
    }

    pub fn initPooled(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        pool: *HostStagingPool,
        shape: Shape,
        buffer: *Buffer,
    ) !BufferedMemoryWriter {
        const slot = try pool.acquire(allocator, io, shape.hostByteSize());
        const slice: Slice = .init(shape, slot.bytes[0..shape.hostByteSize()]);

        return .{
            .io = io,
            .platform = platform,
            .slice = slice,
            .buffer = buffer,
            .pool = pool,
            .slot = slot,
            .interface = .{
                .buffer = slice.data()[0..shape.byteSize()],
                .vtable = &.{
                    .drain = std.Io.Writer.fixedDrain,
                    .flush = flush,
                    .rebase = std.Io.Writer.failingRebase,
                },
            },
        };
    }

    pub fn deinit(self: *BufferedMemoryWriter, allocator: std.mem.Allocator) void {
        if (self.pool) |pool| {
            if (self.slot) |slot| {
                pool.release(self.io, slot, .empty);
                self.slot = null;
            }
        } else {
            self.slice.free(allocator);
        }
    }

    pub fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
        const self: *BufferedMemoryWriter = @alignCast(@fieldParentPtr("interface", w));
        if (self.flushed) return;

        self.slice.unpackInPlace();

        if (self.pool) |pool| {
            const slot = self.slot orelse return std.Io.Writer.Error.WriteFailed;
            var host_events: Buffer.HostEvents = .empty;
            self.buffer.* = Buffer.from(
                self.io,
                self.platform,
                self.slice.shape,
                self.slice.constData(),
                .{ .wait = false, .host_events = &host_events },
            ) catch return std.Io.Writer.Error.WriteFailed;
            self.slot = null;
            self.flushed = true;
            pool.release(self.io, slot, host_events);
        } else {
            self.buffer.* = Buffer.from(
                self.io,
                self.platform,
                self.slice.shape,
                self.slice.constData(),
                .{ .wait = true },
            ) catch return std.Io.Writer.Error.WriteFailed;
            self.flushed = true;
        }
    }
};

const DirectShardWriter = struct {
    const vtable: std.Io.Writer.VTable = .{ .drain = drain, .flush = flush, .rebase = rebase };

    const EventContext = struct {
        self: *DirectShardWriter,
        err: ?*pjrt.Error = null,
        pjrt_event: *pjrt.Event,
        event: std.Io.Event = .unset,
        buffer: []u8,
    };

    allocator: std.mem.Allocator,
    io: std.Io,
    pjrt_api: *const pjrt.Api,
    pool: *mem.DynamicBufferPool,
    total: usize,

    transfer_manager: *pjrt.AsyncHostToDeviceTransferManager,
    // Keep the full staging buffer so teardown can return it on early exit.
    // The writer interface may expose only a prefix of it.
    buffer: ?[]u8,
    offset: usize = 0,

    interface: std.Io.Writer,
    flip_flop: u1 = 0,
    events_contexts: [2]?EventContext = @splat(null),

    /// Takes ownership of the transfer manager on success.
    pub fn init(io: std.Io, args: struct {
        allocator: std.mem.Allocator,
        pjrt_api: *const pjrt.Api,
        pool: *mem.DynamicBufferPool,
        transfer_manager: *pjrt.AsyncHostToDeviceTransferManager,
        total: usize,
    }) !DirectShardWriter {
        const buf = try args.pool.get(args.allocator, io);
        errdefer args.pool.put(io, buf);

        return .{
            .allocator = args.allocator,
            .io = io,
            .pjrt_api = args.pjrt_api,
            .pool = args.pool,
            .total = args.total,
            .transfer_manager = args.transfer_manager,
            .buffer = buf,
            .interface = .{
                .buffer = buf[0..@min(buf.len, args.total)],
                .vtable = &vtable,
            },
        };
    }

    pub fn deinit(self: *DirectShardWriter) void {
        // A failed flush can leave callbacks that still access this writer.
        for (&self.events_contexts) |*ctx| self.finishTransfer(ctx) catch {};
        if (self.buffer) |buf| self.pool.put(self.io, buf);
        self.transfer_manager.deinit(self.pjrt_api);
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, _: usize) std.Io.Writer.Error!usize {
        const self: *DirectShardWriter = @alignCast(@fieldParentPtr("interface", w));

        const chunk = data[0];
        if (chunk.len > self.interface.buffer.len) return std.Io.Writer.Error.WriteFailed;
        if (chunk.len > self.total - (self.offset + self.interface.end)) return std.Io.Writer.Error.WriteFailed;

        const needs_fresh_buffer = chunk.len > self.interface.buffer.len - self.interface.end;
        if (needs_fresh_buffer) {
            try self.interface.flush();
        }

        @memcpy(self.interface.buffer[self.interface.end..][0..chunk.len], chunk);
        self.interface.end += chunk.len;

        const buffer_full = self.interface.end == self.interface.buffer.len;
        if (buffer_full) {
            try self.interface.flush();
        }

        return chunk.len;
    }

    fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
        const self: *DirectShardWriter = @alignCast(@fieldParentPtr("interface", w));
        try self.flushBuffered();
    }

    fn rebase(w: *std.Io.Writer, preserve: usize, capacity: usize) std.Io.Writer.Error!void {
        const self: *DirectShardWriter = @alignCast(@fieldParentPtr("interface", w));
        if (self.interface.buffer.len - self.interface.end >= capacity) return;
        if (preserve != 0) return std.Io.Writer.Error.WriteFailed;
        try self.interface.flush();
    }

    fn flushBuffered(self: *DirectShardWriter) std.Io.Writer.Error!void {
        if (self.offset >= self.total) return;

        const pjrt_api = self.pjrt_api;

        const buffered = self.interface.buffered();

        const slice = buffered[0..@min(buffered.len, self.total - self.offset)];
        if (slice.len == 0) return;
        const is_last = (self.offset + slice.len) >= self.total;

        const transfer_event = self.transfer_manager.transferData(pjrt_api, 0, slice, @intCast(self.offset), is_last) catch |err| {
            log.err("error when transferring data to device: {any}", .{err});
            return std.Io.Writer.Error.WriteFailed;
        };

        const ctx = &self.events_contexts[@intCast(self.flip_flop)];
        ctx.* = .{
            .self = self,
            .buffer = self.buffer orelse @panic("Missing buffer."),
            .pjrt_event = transfer_event,
        };

        transfer_event.onReady(pjrt_api, EventContext, struct {
            fn call(err: ?*pjrt.Error, ctx_: *EventContext) void {
                ctx_.self.pool.put(ctx_.self.io, ctx_.buffer);
                ctx_.err = err;
                ctx_.event.set(ctx_.self.io);
            }
        }.call, &(ctx.*.?)) catch |err| {
            log.err("error when setting up transfer completion callback: {any}", .{err});
            // The transfer was submitted. Wait before teardown can return its buffer.
            transfer_event.awaitRaw(pjrt_api) catch {};
            transfer_event.deinit(pjrt_api);
            ctx.* = null;
            self.interface = .failing;
            return std.Io.Writer.Error.WriteFailed;
        };
        // The callback returns the buffer to the pool and may have run already.
        self.buffer = null;
        self.interface = .failing;

        try self.finishTransfer(&self.events_contexts[@intCast(self.flip_flop ^ 1)]);

        if (is_last) {
            try self.finishTransfer(ctx);
        } else {
            const buf = self.pool.get(self.allocator, self.io) catch |err| {
                log.err("unable to get a new buffer from the pool: {any}", .{err});
                return std.Io.Writer.Error.WriteFailed;
            };
            self.buffer = buf;
            self.interface = .{
                .buffer = buf[0..@min(buf.len, self.total - (self.offset + slice.len))],
                .vtable = &vtable,
            };
        }
        self.flip_flop ^= 1;
        self.offset += slice.len;
    }

    fn finishTransfer(self: *DirectShardWriter, slot: *?EventContext) std.Io.Writer.Error!void {
        const ctx = if (slot.*) |*ctx| ctx else return;
        const pjrt_api = self.pjrt_api;
        defer slot.* = null;
        ctx.event.waitUncancelable(self.io);
        defer ctx.pjrt_event.deinit(pjrt_api);
        if (ctx.err) |err| {
            defer err.deinit(pjrt_api);
            log.err("error while awaiting: {s}: {s}", .{
                @tagName(err.getCode(pjrt_api)),
                err.getMessage(pjrt_api),
            });
            return error.WriteFailed;
        }
    }
};

const ShardProgress = struct {
    const scale: usize = 1024;

    node: std.Progress.Node,
    label: [32]u8 = undefined,
    completed: usize = 0,

    fn set(self: *ShardProgress, completed: usize) void {
        self.completed = completed;
        self.node.setCompletedItems(std.math.divCeil(usize, self.completed, scale) catch unreachable);
    }
};

// Dispatch planning bridges two different orders:
//
// 1. Placement traversal emits byte ranges per shard writer, in device order.
//    That order is convenient for asking "what bytes belong to this shard?",
//    but it does not match how a tensor file is read.
//
// 2. Readers stream tensor bytes in global row-major order. DirectMemoryWriter
//    must therefore consume dispatch spans in increasing global byte offset.
//
// We first collect placement spans, sort them by global byte range, then fold
// identical ranges into one primary dispatch span plus mirror writers. Identical
// ranges represent replicated shard data: the reader provides those bytes once,
// the primary writer receives them zero-copy, and mirrors receive a copy.
const DispatchSpans = struct {
    const DispatchSpan = struct {
        start: usize,
        end: usize,
        primary_writer: usize,
        mirror_writer_start: usize,
        mirror_writer_len: usize,
    };

    const PlacementSpan = struct {
        writer_index: usize,
        start: usize,
        len: usize,
        order: usize,
    };

    spans: []DispatchSpan,
    mirror_writers: []usize,

    fn init(allocator: std.mem.Allocator, placement: Placement, shape: Shape) !DispatchSpans {
        const ordered_devices = placement.mesh().?.devicesInCanonicalOrder();

        var placement_spans: std.ArrayList(PlacementSpan) = .empty;
        defer placement_spans.deinit(allocator);

        if (ordered_devices.len > 0) {
            const first = try placement.packedByteSpans(0, shape);
            try placement_spans.ensureTotalCapacityPrecise(allocator, ordered_devices.len * first.len());
        }

        for (0..ordered_devices.len) |writer_index| {
            var iter = try placement.packedByteSpans(writer_index, shape);
            while (iter.next()) |span| {
                placement_spans.appendAssumeCapacity(.{
                    .writer_index = writer_index,
                    .start = span.start,
                    .len = span.len,
                    .order = placement_spans.items.len,
                });
            }
        }

        var spans: std.ArrayList(DispatchSpan) = try .initCapacity(allocator, placement_spans.items.len);
        errdefer spans.deinit(allocator);

        var mirror_writers: std.ArrayList(usize) = try .initCapacity(allocator, placement_spans.items.len);
        errdefer mirror_writers.deinit(allocator);

        try deduplicateByRange(allocator, placement_spans.items, shape.byteSize(), &spans, &mirror_writers);

        const spans_ = try spans.toOwnedSlice(allocator);
        errdefer allocator.free(spans_);

        const mirror_writers_ = try mirror_writers.toOwnedSlice(allocator);
        errdefer allocator.free(mirror_writers_);

        return .{
            .spans = spans_,
            .mirror_writers = mirror_writers_,
        };
    }

    fn deinit(self: DispatchSpans, allocator: std.mem.Allocator) void {
        allocator.free(self.spans);
        allocator.free(self.mirror_writers);
    }

    fn deduplicateByRange(
        allocator: std.mem.Allocator,
        placement_spans: []PlacementSpan,
        total_bytes: usize,
        spans: *std.ArrayList(DispatchSpan),
        mirror_writers: *std.ArrayList(usize),
    ) !void {
        const SortContext = struct {
            fn lessThan(_: void, lhs: PlacementSpan, rhs: PlacementSpan) bool {
                if (lhs.start != rhs.start) return lhs.start < rhs.start;
                if (lhs.len != rhs.len) return lhs.len < rhs.len;
                return lhs.order < rhs.order;
            }
        };

        std.mem.sort(PlacementSpan, placement_spans, {}, SortContext.lessThan);

        var i: usize = 0;
        var cursor: usize = 0;
        while (i < placement_spans.len) {
            const span = placement_spans[i];
            if (span.start != cursor) return error.NonContiguousShardPlacement;

            const mirror_writer_start = mirror_writers.items.len;
            var j = i + 1;
            while (j < placement_spans.len) : (j += 1) {
                const mirror = placement_spans[j];
                if (mirror.start != span.start or mirror.len != span.len) break;
                try mirror_writers.append(allocator, mirror.writer_index);
            }

            try spans.append(allocator, .{
                .start = span.start,
                .end = span.start + span.len,
                .primary_writer = span.writer_index,
                .mirror_writer_start = mirror_writer_start,
                .mirror_writer_len = j - i - 1,
            });
            cursor += span.len;
            i = j;
        }

        if (cursor != total_bytes) return error.NonContiguousShardPlacement;
    }
};

// Direct load writer state machine.
//
//     std.Io.Reader
//          |
//          v
//     DirectMemoryWriter.interface.buffer
//          | aliases active primary DirectShardWriter DMA buffer
//          v
//     commitWindow()
//          |-- primary: advance DirectShardWriter.interface.end
//          |-- mirrors: copy committed bytes with writeAll()
//          |-- boundaries: flush full shard buffers / chunk fence
//          v
//     DirectShardWriter.flushBuffered()
//          |
//          v
//     PJRT AsyncHostToDeviceTransferManager
//
// The public writer never owns a host staging buffer: it exposes a visible
// prefix of a real shard DMA buffer. The visible prefix may extend beyond the
// current dispatch span to coalesce reader requests, but `commitWindow` must
// scatter those bytes before submitting or rotating the active buffer. The
// first active-primary segment is zero-copy; crossed spans and mirrors treat
// the active buffer as scratch and copy into their own shard writers.
//
// `byte_cursor` is the global tensor position. Shard writer `interface.end` is
// local to the current shard DMA buffer.
pub const DirectMemoryWriter = struct {
    allocator: std.mem.Allocator,
    shard_writers: []DirectShardWriter,
    // Global stream-order spans produced from placement; this is the routing table for committed bytes.
    dispatch_spans: DispatchSpans,
    // Current entry in `dispatch_spans.spans`; advances whenever `byte_cursor` reaches that span end.
    span_index: usize = 0,
    // Global tensor byte offset already scattered into shard writers.
    byte_cursor: usize = 0,
    // Shard writer whose DMA buffer is currently exposed as `interface.buffer`.
    active_writer_index: usize,
    // Start offset of new reader bytes inside the active shard writer buffer.
    window_start: usize,
    // Logical maximum public alias window before forcing a cross-shard flush fence.
    dma_chunk_size: usize,
    shard_progress: ?[]ShardProgress = null,
    interface: std.Io.Writer,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        pools: []mem.DynamicBufferPool,
        dma_allocators: []const mem.DmaAllocator,
        dma_chunk_size: usize,
        shape: Shape,
        buffer: *Buffer,
        memory: Memory.Kind,
    ) !DirectMemoryWriter {
        var placed_shape = shape;
        if (placed_shape._sharding.mesh == null) placed_shape._sharding.mesh = platform.replicated_mesh;
        const placement = try Placement.init(&placed_shape);
        const ordered_devices = placement.mesh().?.devicesInCanonicalOrder();
        var shard_writers = try allocator.alloc(DirectShardWriter, ordered_devices.len);
        errdefer allocator.free(shard_writers);

        const pjrt_api = platform.pjrt_api;
        var pjrt_buffers: Buffer.Shards = .empty;
        errdefer for (pjrt_buffers.constSlice()) |pjrt_buffer| pjrt_buffer.deinit(pjrt_api);

        // Tear down transfer managers before destroying their destination handles.
        var initialized: usize = 0;
        errdefer for (shard_writers[0..initialized]) |*writer| writer.deinit();

        const shard_shape = placement.localShape(shape);
        const shape_spec: pjrt.ShapeSpec = .init(shard_shape.dims(), pjrtx.bufferTypeFromDtype(shard_shape.dtype()));
        for (ordered_devices, shard_writers) |device, *writer| {
            const transfer_manager = try platform.pjrt_client.createBuffersForAsyncHostToDevice(pjrt_api, .{
                .shape_specs = &.{shape_spec},
                .memory = platform.devices[device.id].memory(memory).?.pjrt_memory,
            });
            errdefer transfer_manager.deinit(pjrt_api);

            const pjrt_buffer_size = try transfer_manager.bufferSize(pjrt_api, 0);
            if (pjrt_buffer_size != shard_shape.byteSize()) return error.IncompatibleDeviceBufferSize;

            pjrt_buffers.appendAssumeCapacity(try transfer_manager.retrieveBuffer(pjrt_api, 0));

            writer.* = try .init(io, .{
                .allocator = dma_allocators[device.id].allocator(),
                .pjrt_api = pjrt_api,
                .pool = &pools[device.id],
                .transfer_manager = transfer_manager,
                .total = shard_shape.byteSize(),
            });
            initialized += 1;
        }

        const dispatch_spans: DispatchSpans = try .init(allocator, placement, placed_shape);
        errdefer dispatch_spans.deinit(allocator);

        const first_span = dispatch_spans.spans[0];
        const first_writer = &shard_writers[first_span.primary_writer];
        const first_window = @min(dma_chunk_size, first_writer.interface.buffer.len);

        buffer.* = .fromPjrtBuffers(platform, shape, pjrt_buffers.constSlice());
        return .{
            .allocator = allocator,
            .shard_writers = shard_writers,
            .dispatch_spans = dispatch_spans,
            .active_writer_index = first_span.primary_writer,
            .window_start = first_writer.interface.end,
            .dma_chunk_size = dma_chunk_size,
            .interface = .{
                .buffer = first_writer.interface.buffer[0..first_window],
                .end = 0,
                .vtable = &.{
                    .drain = drain,
                    .flush = flush,
                    .rebase = rebase,
                },
            },
        };
    }

    pub fn deinit(self: *DirectMemoryWriter) void {
        self.setProgress(null);
        for (self.shard_writers) |*writer| {
            writer.deinit();
        }
        self.allocator.free(self.shard_writers);
        self.dispatch_spans.deinit(self.allocator);
    }

    pub fn setProgress(self: *DirectMemoryWriter, progress: ?*std.Progress.Node) void {
        const parent = progress orelse {
            const states = self.shard_progress orelse return;
            for (states) |*s| {
                s.node.end();
            }
            self.allocator.free(states);
            self.shard_progress = null;
            return;
        };

        std.debug.assert(self.shard_progress == null);
        const states = self.allocator.alloc(ShardProgress, self.shard_writers.len) catch return;
        for (states, self.shard_writers, 0..) |*state, writer, i| {
            state.completed = 0;
            const label = std.fmt.bufPrint(&state.label, "shard[{d}]", .{i}) catch unreachable;
            const total_items = std.math.divCeil(usize, writer.total, ShardProgress.scale) catch unreachable;
            state.node = parent.start(label, total_items);
            state.node.setCompletedItems(0);
        }
        self.shard_progress = states;
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *DirectMemoryWriter = @alignCast(@fieldParentPtr("interface", w));

        try self.commitWindow();
        if (self.interface.end == self.interface.buffer.len) return std.Io.Writer.Error.WriteFailed;

        const consumed = consumed: {
            var n: usize = 0;
            for (data[0 .. data.len - 1]) |bytes| {
                const copied = self.writeWindow(bytes);
                n += copied;

                if (copied < bytes.len) break :consumed n;
            }

            const pattern = data[data.len - 1];
            switch (pattern.len) {
                0 => {},
                1 => {
                    const dest = self.interface.buffer[self.interface.end..];
                    const count = @min(dest.len, splat);
                    @memset(dest[0..count], pattern[0]);

                    self.interface.end += count;
                    n += count;
                },
                else => for (0..splat) |_| {
                    const copied = self.writeWindow(pattern);
                    n += copied;

                    if (copied < pattern.len) break;
                },
            }

            break :consumed n;
        };

        try self.commitWindow();
        return consumed;
    }

    fn writeWindow(self: *DirectMemoryWriter, bytes: []const u8) usize {
        const dest = self.interface.buffer[self.interface.end..];
        const n = @min(dest.len, bytes.len);
        @memcpy(dest[0..n], bytes[0..n]);
        self.interface.end += n;
        return n;
    }

    fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
        const self: *DirectMemoryWriter = @alignCast(@fieldParentPtr("interface", w));
        errdefer self.interface = .failing;

        // Commit the active public window if one remains
        if (self.span_index < self.dispatch_spans.spans.len) {
            try self.commitWindow();
        }

        for (self.shard_writers, 0..) |*shard_writer, i| {
            try shard_writer.interface.flush();
            if (self.shard_progress) |states| {
                states[i].set(shard_writer.total);
            }
        }

        self.interface = .failing;
    }

    fn rebase(w: *std.Io.Writer, preserve: usize, capacity: usize) std.Io.Writer.Error!void {
        const self: *DirectMemoryWriter = @alignCast(@fieldParentPtr("interface", w));

        if (self.interface.buffer.len - self.interface.end >= capacity) return;
        if (preserve != 0) return std.Io.Writer.Error.WriteFailed;

        try self.commitWindow();
        if (self.interface.buffer.len - self.interface.end < capacity) return std.Io.Writer.Error.WriteFailed;
    }

    // `interface.buffer` is a clipped alias of the active primary shard DMA
    // buffer. Reader writes advance only `DirectMemoryWriter.interface.end`;
    // this function scatters that visible range through dispatch spans.
    //
    // The leading segment for `active_writer_index` is already in the right
    // DMA buffer and is committed by advancing that shard writer. Later spans
    // use the same bytes as scratch and are copied before any full buffers are
    // submitted or the public alias is rotated.
    fn commitWindow(self: *DirectMemoryWriter) std.Io.Writer.Error!void {
        errdefer self.interface = .failing;
        // All dispatch spans are consumed; no shard DMA buffer remains valid to
        // expose as the public alias until flush marks the writer as failing.
        if (self.span_index >= self.dispatch_spans.spans.len) {
            self.interface.buffer = &.{};
            self.interface.end = 0;
            return;
        }

        // Only bytes after `window_start` are new reader writes. Bytes before
        // it may already be pending in the active shard writer.
        const source = self.interface.buffer[self.window_start..self.interface.end];
        if (source.len == 0) return;

        // The visible alias window may cross many dispatch spans. Walk the
        // global cursor and route each subrange to its primary and mirrors.
        var consumed: usize = 0;
        while (consumed < source.len) {
            if (self.span_index >= self.dispatch_spans.spans.len) return std.Io.Writer.Error.WriteFailed;

            const span = self.dispatch_spans.spans[self.span_index];
            if (self.byte_cursor < span.start or self.byte_cursor >= span.end) return std.Io.Writer.Error.WriteFailed;

            const n = @min(source.len - consumed, span.end - self.byte_cursor);
            const chunk = source[consumed..][0..n];

            // The first span in the active alias is already in the primary DMA
            // buffer. Later ranges use the active buffer as scratch and must be
            // copied into their real destination writer.
            if (span.primary_writer == self.active_writer_index and consumed == 0) {
                self.shard_writers[span.primary_writer].interface.end += n;
            } else {
                const primary_writer = &self.shard_writers[span.primary_writer];
                if (span.primary_writer == self.active_writer_index) {
                    @memmove(primary_writer.interface.buffer[primary_writer.interface.end..][0..n], chunk);
                    primary_writer.interface.end += n;
                } else {
                    try primary_writer.interface.writeAll(chunk);
                }
            }
            if (self.shard_progress) |states| {
                states[span.primary_writer].set(states[span.primary_writer].completed + n);
            }

            const mirror_writer_end = span.mirror_writer_start + span.mirror_writer_len;
            for (self.dispatch_spans.mirror_writers[span.mirror_writer_start..mirror_writer_end]) |mirror_writer_index| {
                const mirror_writer = &self.shard_writers[mirror_writer_index];
                if (mirror_writer_index == self.active_writer_index) {
                    @memmove(mirror_writer.interface.buffer[mirror_writer.interface.end..][0..n], chunk);
                    mirror_writer.interface.end += n;
                } else {
                    try mirror_writer.interface.writeAll(chunk);
                }
                if (self.shard_progress) |states| {
                    states[mirror_writer_index].set(states[mirror_writer_index].completed + n);
                }
            }

            self.byte_cursor += n;
            consumed += n;
            if (self.byte_cursor == span.end) {
                self.span_index += 1;
            }
        }

        // All scratch copies are complete now, so full DMA buffers may be
        // submitted without invalidating bytes still needed for scatter.
        for (self.shard_writers) |*writer| {
            if (writer.interface.end == writer.interface.buffer.len) {
                try writer.interface.flush();
            }
        }

        if (@mod(self.byte_cursor, self.dma_chunk_size) == 0) {
            for (self.shard_writers) |*writer| {
                try writer.interface.flush();
            }
        }

        // The last committed window may finish the tensor exactly. Leave an
        // empty public window so any further writes fail through std.Io.
        if (self.span_index >= self.dispatch_spans.spans.len) {
            self.interface.buffer = &.{};
            self.interface.end = 0;
            return;
        }

        // Rotate the public alias to the primary writer for the next stream
        // span. `window_start` preserves that writer's already-buffered prefix
        // so only newly advanced bytes are scattered on the next commit.
        const next_span = self.dispatch_spans.spans[self.span_index];
        const next_writer = &self.shard_writers[next_span.primary_writer];
        self.active_writer_index = next_span.primary_writer;
        self.window_start = next_writer.interface.end;

        // Publish the next public alias. Its backing memory is the next primary
        // shard buffer, but the visible length is allowed to coalesce across
        // upcoming spans until a buffer or tensor boundary.
        const total = self.dispatch_spans.spans[self.dispatch_spans.spans.len - 1].end;
        const buffer_remaining = next_writer.interface.buffer.len - self.window_start;
        const chunk_offset = @mod(self.byte_cursor, self.dma_chunk_size);
        const chunk_remaining = if (chunk_offset == 0) self.dma_chunk_size else self.dma_chunk_size - chunk_offset;
        const tensor_remaining = total - self.byte_cursor;
        const visible_remaining = @min(buffer_remaining, @min(chunk_remaining, tensor_remaining));
        if (visible_remaining == 0) return std.Io.Writer.Error.WriteFailed;

        self.interface.buffer = next_writer.interface.buffer[0 .. self.window_start + visible_remaining];
        self.interface.end = self.window_start;
    }
};

const DirectMemoryWriterDeviceTest = struct {
    const WriteMode = enum {
        stream_remaining,
        writable_slice_greedy,
    };

    pub const Scenario = struct {
        name: []const u8,
        create_options: CreateOptions,
        shape: Shape,
        logical_mesh: Sharding.LogicalMesh,
        strategy: Sharding.Strategy,
        write_mode: WriteMode = .stream_remaining,
        writable_slice_min_len: usize = 128,
        pool_chunks: usize = 4,
        pool_chunk_size: usize = 1 << 20,
        memory: Memory.Kind = .default,
    };

    allocator: std.mem.Allocator,
    io: std.Io,

    fn run(self: DirectMemoryWriterDeviceTest, scenario: Scenario, partitioning: anytype) !void {
        var platform = Platform.auto(self.allocator, self.io, scenario.create_options) catch return error.SkipZigTest;
        defer platform.deinit(self.allocator, self.io);

        const mesh: Sharding.Mesh = try .init(scenario.name, &platform.physical_mesh, scenario.logical_mesh, scenario.strategy);
        std.log.warn("mesh: {f}", .{mesh});
        try self.runDirectMemoryWriter(
            platform,
            scenario.shape.withPartitioning(&mesh, partitioning),
            scenario.write_mode,
            scenario.writable_slice_min_len,
            scenario.pool_chunks,
            scenario.pool_chunk_size,
            scenario.memory,
        );
    }

    fn runDirectMemoryWriter(
        self: DirectMemoryWriterDeviceTest,
        platform: *const Platform,
        shape: Shape,
        write_mode: WriteMode,
        writable_slice_min_len: usize,
        pool_chunks: usize,
        pool_chunk_size: usize,
        memory: Memory.Kind,
    ) !void {
        const expected_slice = try Slice.alloc(self.allocator, shape);
        defer expected_slice.free(self.allocator);

        const packed_bytes = try self.allocator.alloc(u8, shape.byteSize());
        defer self.allocator.free(packed_bytes);

        if (shape.dtype() == .f32) {
            for (expected_slice.items(f32), 0..) |*e, i| {
                e.* = @as(f32, @floatFromInt(i));
            }
            @memcpy(packed_bytes, expected_slice.constData());
        } else {
            for (packed_bytes, 0..) |*byte, i| byte.* = @truncate(i * 13 + 7);
            @memcpy(expected_slice.data()[0..packed_bytes.len], packed_bytes);
            expected_slice.unpackInPlace();
        }

        const pool_count = platform.devices.len;
        const dma_allocators = try self.allocator.alloc(mem.DmaAllocator, pool_count);
        defer self.allocator.free(dma_allocators);
        for (platform.devices, 0..) |*device, i| {
            dma_allocators[i] = .init(self.allocator, device);
        }

        const pools = try self.allocator.alloc(mem.DynamicBufferPool, pool_count);
        defer self.allocator.free(pools);
        for (pools) |*pool| {
            pool.* = .init(pool_chunks, pool_chunk_size);
        }
        defer for (pools, dma_allocators) |*pool, *dma_allocator| {
            pool.deinit(dma_allocator.allocator());
        };

        var written_buffer: Buffer = undefined;
        var writer: DirectMemoryWriter = try .init(
            self.allocator,
            self.io,
            platform,
            pools,
            dma_allocators,
            pool_chunk_size,
            shape,
            &written_buffer,
            memory,
        );
        defer writer.deinit();
        defer written_buffer.deinit();

        switch (write_mode) {
            .stream_remaining => {
                var reader: std.Io.Reader = .fixed(packed_bytes);
                const streamed = try reader.streamRemaining(&writer.interface);
                try std.testing.expectEqual(packed_bytes.len, streamed);
            },
            .writable_slice_greedy => {
                var offset: usize = 0;
                while (offset < packed_bytes.len) {
                    const min_len = @max(@as(usize, 1), writable_slice_min_len);
                    const dest = try writer.interface.writableSliceGreedy(min_len);
                    const to_write = @min(dest.len, packed_bytes.len - offset);
                    if (to_write == 0) return std.Io.Writer.Error.WriteFailed;
                    @memcpy(dest[0..to_write], packed_bytes[offset..][0..to_write]);
                    writer.interface.advance(to_write);
                    offset += to_write;
                }
            },
        }

        try writer.interface.flush();
        try written_buffer.await(self.io);

        var written_slice = try written_buffer.toSliceAlloc(self.allocator, self.io);
        defer written_slice.free(self.allocator);
        try std.testing.expectEqualSlices(u8, expected_slice.constData(), written_slice.constData());
    }
};

test "DirectMemoryWriter: replicated tensor" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "replicated_auto",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus2d },
            .cpu = .{ .device_count = 4 },
        },
        .shape = Shape.init(.{ .rows = 8, .cols = 128 }, .f32),
        .logical_mesh = .mesh(.{ .x = .high_bandwidth }),
        .strategy = .parseBindings(.{ .x = .link_x }),
    }, .{ .rows = .replicated, .cols = .replicated });
}

test "DirectMemoryWriter: 1D model split with 2x2 physical mesh" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "model_auto",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus2d },
            .cpu = .{ .device_count = 4 },
        },
        .shape = Shape.init(.{ .rows = 8, .cols = 1024 }, .f32),
        .logical_mesh = .mesh(.{ .model = .high_bandwidth }),
        .strategy = .parseBindings(.{ .model = .link_x }),
    }, .{ .rows = .replicated, .cols = .model });
}

test "DirectMemoryWriter: 2D batch/model split with 2x2 physical mesh" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "batch_model_2d_torus",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus2d },
            .cpu = .{ .device_count = 4 },
        },
        .shape = Shape.init(.{ .batch = 8, .model = 1024 }, .f32),
        .logical_mesh = .mesh(.{
            .batch = .low_bandwidth,
            .model = .high_bandwidth,
        }),
        .strategy = .parseBindings(.{ .batch = .link_x, .model = .link_y }),
    }, .{ .batch = .batch, .model = .model });
}

test "DirectMemoryWriter: folded model mesh with 2x2 physical mesh" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "model_folded_2d_torus",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus2d },
            .cpu = .{ .device_count = 4 },
        },
        .shape = Shape.init(.{ .model = 4096 }, .f32),
        .logical_mesh = .mesh(.{ .model = .high_bandwidth }),
        .strategy = blk: {
            var strategy: Sharding.Strategy = .parseBindings(.{ .model = .link_x });
            strategy.addFold(.link_x, &.{ .link_x, .link_y });
            break :blk strategy;
        },
    }, .{ .model = .model });
}

test "DirectMemoryWriter: writableSliceGreedy with mirrored shards" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "model_auto_writable_slice",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus2d },
            .cpu = .{ .device_count = 4 },
        },
        .shape = Shape.init(.{ .rows = 8, .cols = 1024 }, .f32),
        .logical_mesh = .mesh(.{ .model = .high_bandwidth }),
        .strategy = .parseBindings(.{ .model = .link_x }),
        .write_mode = .writable_slice_greedy,
        .writable_slice_min_len = 64,
        .pool_chunk_size = 1024,
    }, .{ .rows = .replicated, .cols = .model });
}

test "DirectMemoryWriter: 3D topology folded model + replicated batch" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "topology_3d_folded_model",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus3d },
            .cpu = .{ .device_count = 8 },
        },
        .shape = Shape.init(.{ .batch = 16, .model = 4096 }, .f32),
        .logical_mesh = .mesh(.{
            .batch = .low_bandwidth,
            .model = .high_bandwidth,
        }),
        .strategy = blk: {
            var strategy: Sharding.Strategy = .parseBindings(.{ .model = .link_x });
            strategy.addFold(.link_x, &.{ .link_x, .link_z });
            break :blk strategy;
        },
    }, .{ .batch = .replicated, .model = .model });
}

test "MemoryWriter can produce a host pinned buffer" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "host_pinned",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus1d },
        },
        .shape = Shape.init(.{ .batch = 16, .model = 4096 }, .f32),
        .logical_mesh = .mesh(.{ .model = .high_bandwidth }),
        .strategy = .parseBindings(.{ .model = .link_x }),
        .memory = .host_pinned,
    }, .{ .batch = .replicated, .model = .model });
}

test "DirectMemoryWriter: packed sub-byte tensors" {
    const zml = @import("core.zig");

    const case: DirectMemoryWriterDeviceTest = .{ .allocator = std.testing.allocator, .io = std.testing.io };

    const platform = zml.testing.env();
    if (platform.target == .tpu or platform.target == .neuron) return error.SkipZigTest;
    const tp = zml.testing.tpMesh();
    const dev_count: i64 = @intCast(platform.devices.len);

    for (DataType.sub_byte_types) |dtype| {
        const shape = Shape.init(.{ .rows = 4, .cols = 8 * dev_count }, dtype).withPartitioning(tp, .{ .cols = .model });
        try case.runDirectMemoryWriter(platform, shape, .stream_remaining, 1, 4, 8, .default);
    }
}

test "BufferedMemoryWriter: packed sub-byte tensors" {
    const zml = @import("core.zig");
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const tp = zml.testing.tpMesh();
    const dev_count: i64 = @intCast(platform.devices.len);

    for (DataType.sub_byte_types) |dtype| {
        for ([_]Shape{
            .init(.{ .rows = 3, .cols = 3 }, dtype),
            Shape.init(.{ .rows = 4, .cols = 8 * dev_count }, dtype).withPartitioning(tp, .{ .cols = .model }),
        }) |shape| {
            const packed_bytes = try allocator.alloc(u8, shape.byteSize());
            defer allocator.free(packed_bytes);

            for (packed_bytes, 0..) |*byte, i| byte.* = @truncate(i * 29 + 3);

            const expected = try Slice.alloc(allocator, shape);
            defer expected.free(allocator);
            @memcpy(expected.data()[0..packed_bytes.len], packed_bytes);
            expected.unpackInPlace();

            var buffer: Buffer = undefined;
            var writer: BufferedMemoryWriter = try .init(allocator, io, platform, shape, &buffer);
            defer writer.deinit(allocator);

            var reader: std.Io.Reader = .fixed(packed_bytes);
            try std.testing.expectEqual(packed_bytes.len, try reader.streamRemaining(&writer.interface));
            try writer.interface.flush();
            defer buffer.deinit();

            const restored = try buffer.toSliceAlloc(allocator, io);
            defer restored.free(allocator);
            try std.testing.expectEqualSlices(u8, expected.constData(), restored.constData());
        }
    }
}

test "HostStagingPool: reuses slots, separates buckets, and bounds concurrency" {
    const zml = @import("core.zig");
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();

    var pool: HostStagingPool = .init(platform.pjrt_api, 2);
    defer pool.deinit(allocator);

    // Same-bucket slot reuse (best-fit, zero extra allocations).
    const s1 = try pool.acquire(allocator, io, 4096);
    const s2 = try pool.acquire(allocator, io, 1024);
    try std.testing.expect(s1 != s2);
    pool.release(io, s1, .empty);
    pool.release(io, s2, .empty);

    const fit_small = try pool.acquire(allocator, io, 512);
    try std.testing.expectEqual(s2, fit_small);
    const fit_larger = try pool.acquire(allocator, io, 2048);
    try std.testing.expectEqual(s1, fit_larger);
    pool.release(io, fit_small, .empty);
    pool.release(io, fit_larger, .empty);
    try std.testing.expectEqual(@as(usize, 2), pool.small.slots.items.len);

    // Concurrency bound under contention.
    const Worker = struct {
        fn run(p: *HostStagingPool, id: u8, in_use: *std.atomic.Value(usize), failed: *std.atomic.Value(bool)) void {
            for (0..64) |_| {
                const slot = p.acquire(std.testing.allocator, std.testing.io, 1024) catch {
                    failed.store(true, .monotonic);
                    return;
                };
                defer p.release(std.testing.io, slot, .empty);

                if (in_use.fetchAdd(1, .monotonic) >= p.small.max_slots) failed.store(true, .monotonic);
                defer _ = in_use.fetchSub(1, .monotonic);

                @memset(slot.bytes[0..1024], id);
                std.Thread.yield() catch {};
                for (slot.bytes[0..1024]) |byte| {
                    if (byte != id) failed.store(true, .monotonic);
                }
            }
        }
    };

    var in_use: std.atomic.Value(usize) = .init(0);
    var failed: std.atomic.Value(bool) = .init(false);
    var group: std.Io.Group = .init;
    defer group.cancel(io);
    for (0..6) |id| group.async(io, Worker.run, .{ &pool, @as(u8, @intCast(id)), &in_use, &failed });
    try group.await(io);

    try std.testing.expect(!failed.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), pool.small.in_flight);
    try std.testing.expect(pool.small.slots.items.len <= pool.small.max_slots);
}

test "BufferedMemoryWriter: pooled reuse with sharded and sub-byte tensors" {
    const zml = @import("core.zig");
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const tp = zml.testing.tpMesh();
    const dev_count: i64 = @intCast(platform.devices.len);

    var pool: HostStagingPool = .init(platform.pjrt_api, 2);
    defer pool.deinit(allocator);

    const shapes = [_]Shape{
        Shape.init(.{ .rows = 8, .cols = 16 * dev_count }, .bf16).withPartitioning(tp, .{ .cols = .model }),
        Shape.init(.{ .rows = 4, .cols = 8 * dev_count }, .f4e2m1).withPartitioning(tp, .{ .cols = .model }),
        Shape.init(.{ .rows = 16, .cols = 16 * dev_count }, .f32).withPartitioning(tp, .{ .rows = .model }),
    };

    var buffers: [shapes.len]Buffer = undefined;
    var expected_slices: [shapes.len]Slice = undefined;
    var loaded: usize = 0;
    defer for (0..loaded) |i| {
        buffers[i].deinit();
        expected_slices[i].free(allocator);
    };

    for (shapes, 0..) |shape, idx| {
        const packed_bytes = try allocator.alloc(u8, shape.byteSize());
        defer allocator.free(packed_bytes);
        for (packed_bytes, 0..) |*byte, i| byte.* = @truncate(i * 17 + idx * 31 + 5);

        expected_slices[idx] = try Slice.alloc(allocator, shape);
        errdefer expected_slices[idx].free(allocator);
        @memcpy(expected_slices[idx].data()[0..packed_bytes.len], packed_bytes);
        expected_slices[idx].unpackInPlace();

        var writer: BufferedMemoryWriter = try .initPooled(allocator, io, platform, &pool, shape, &buffers[idx]);
        defer writer.deinit(allocator);

        var reader: std.Io.Reader = .fixed(packed_bytes);
        try std.testing.expectEqual(packed_bytes.len, try reader.streamRemaining(&writer.interface));
        try writer.interface.flush();
        loaded += 1;
    }

    pool.awaitAll(io);

    for (0..loaded) |i| {
        const restored = try buffers[i].toSliceAlloc(allocator, io);
        defer restored.free(allocator);
        try std.testing.expectEqualSlices(u8, expected_slices[i].constData(), restored.constData());
    }
}

test "Loader.loadConcatenated: multi-source parallel assembly" {
    const zml = @import("core.zig");
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const tp = zml.testing.tpMesh();
    const dev_count: i64 = @intCast(platform.devices.len);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const num_sources: usize = 16;
    const rows_per_source: usize = 2;
    const cols: usize = @intCast(8 * dev_count);
    const elem_count = num_sources * rows_per_source * cols;
    const host_vals = try allocator.alloc(i32, elem_count);
    defer allocator.free(host_vals);
    for (host_vals, 0..) |*v, i| v.* = @as(i32, @intCast(i)) * 3 - 7;

    try tmp.dir.writeFile(io, .{ .sub_path = "concat", .data = std.mem.sliceAsBytes(host_vals) });
    const path = try tmp.dir.realPathFileAlloc(io, "concat", allocator);
    defer allocator.free(path);

    const src_shape: Shape = .init(.{ @as(i64, @intCast(rows_per_source)), @as(i64, @intCast(cols)) }, .i32);
    const dst_shape = Shape.init(.{ .expert = @as(i64, @intCast(num_sources)), .rows = @as(i64, @intCast(rows_per_source)), .cols = @as(i64, @intCast(cols)) }, .i32)
        .withPartitioning(tp, .{ .cols = .model });

    var sources: [num_sources]safetensors.Tensor = undefined;
    var source_ptrs: [num_sources]*const safetensors.Tensor = undefined;
    // Assemble in reversed order to verify non-linear source ordering.
    for (0..num_sources) |i| {
        const src_idx = num_sources - 1 - i;
        sources[i] = .{
            .name = "chunk",
            .file_uri = path,
            .shape = src_shape,
            .offset = src_idx * src_shape.byteSize(),
        };
        source_ptrs[i] = &sources[i];
    }

    var loader: Loader = try .init(allocator, platform, .{ .parallelism = 4, .dma_chunks = 2, .dma_chunk_size = 4096 });
    defer loader.deinit();

    var buffer: Buffer = undefined;
    try loader.loadConcatenated(io, &source_ptrs, dst_shape, &buffer, .default, .{});
    defer buffer.deinit();
    try loader.await(io);

    const restored = try buffer.toSliceAlloc(allocator, io);
    defer restored.free(allocator);
    const got = restored.constItems(i32);
    const chunk_elems = rows_per_source * cols;
    for (0..num_sources) |i| {
        const src_idx = num_sources - 1 - i;
        try std.testing.expectEqualSlices(
            i32,
            host_vals[src_idx * chunk_elems ..][0..chunk_elems],
            got[i * chunk_elems ..][0..chunk_elems],
        );
    }
}

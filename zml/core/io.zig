const std = @import("std");

const meta = @import("zml/meta");
const pjrt = @import("pjrt");
const stdx = @import("stdx");
const tracer = @import("zml/profiling").tracer;
pub const VFS = @import("vfs");

const Buffer = @import("buffer.zig").Buffer;
const Bufferized = @import("core.zig").Bufferized;
const CreateOptions = @import("platform.zig").CreateOptions;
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
            .group = .init(opts.parallelism),
        };
    }

    pub fn deinit(self: *Loader) void {
        self.delivered.deinit(self.allocator);
        for (self.pinned_buffer_pools, 0..) |*pool, i| pool.deinit(self.dma_allocators[i].allocator());
        self.allocator.free(self.pinned_buffer_pools);
        self.allocator.free(self.dma_allocators);
    }

    pub fn await(self: *Loader, io: std.Io) std.Io.Cancelable!void {
        return self.group.await(io);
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
        source: *safetensors.Tensor,
        shape: Shape,
        buffer: *Buffer,
        memory: Memory.Kind,
        opts: LoadOpts,
    ) !void {
        // The source is copied as stored, byte for byte.
        stdx.debug.assert(source.byteSize() == shape.byteSize(), "Tensor {s} {f} has {d} bytes, but its target {f} needs {d}", .{ source.name, source.shape, source.byteSize(), shape, shape.byteSize() });

        var reader = try source.reader(io, &.{}, .{});
        defer reader.deinit();

        var writer = try MemoryWriter.init(
            self.allocator,
            io,
            self.platform,
            self.pinned_buffer_pools,
            self.dma_allocators,
            self.dma_chunk_size,
            shape,
            buffer,
            memory,
        );
        defer writer.deinit(self.allocator);

        const scale = 1024;

        if (opts.progress) |progress| {
            var node = progress.start(reader.tensor.name, reader.tensor.shape.byteSize() / scale);
            defer node.end();
            writer.setProgress(&node);
            defer writer.setProgress(null);
            var progress_writer: ProgressWriter = .init(writer.interface(), &node, .{ .scale = scale });
            const total = try reader.interface.streamRemaining(&progress_writer.interface);
            try progress_writer.interface.flush();
            _ = self.bytes_loaded.fetchAdd(total, .monotonic);
        } else {
            const total = try reader.interface.streamRemaining(writer.interface());
            try writer.interface().flush();
            _ = self.bytes_loaded.fetchAdd(total, .monotonic);
        }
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
        return switch (platform.target) {
            .cuda, .rocm, .oneapi, .furiosa => .{
                .direct = try .init(allocator, io, platform, pools, dma_allocators, dma_chunk_size, shape, buffer, memory),
            },
            .tpu, .neuron, .cpu, .metal => if (memory == .host_pinned)
                std.debug.panic("Host pinned memory is not supported on {}", .{platform.target})
            else
                .{ .buffered = try .init(allocator, io, platform, shape, buffer) },
        };
    }

    /// The writer to stream the whole tensor into, in global row-major order.
    /// In multi-process jobs, bytes owned only by remote devices are dropped.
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

const BufferedMemoryWriter = struct {
    io: std.Io,
    platform: *const Platform,
    shape: Shape,
    buffer: *Buffer,
    interface: std.Io.Writer,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, platform: *const Platform, shape: Shape, buffer: *Buffer) !BufferedMemoryWriter {
        return .{
            .io = io,
            .platform = platform,
            .shape = shape,
            .buffer = buffer,
            .interface = .{
                .buffer = try allocator.alloc(u8, shape.byteSize()),
                .vtable = &.{
                    .drain = std.Io.Writer.fixedDrain,
                    .flush = flush,
                    .rebase = std.Io.Writer.failingRebase,
                },
            },
        };
    }

    pub fn deinit(self: *BufferedMemoryWriter, allocator: std.mem.Allocator) void {
        if (self.interface.buffer.len > 0) {
            allocator.free(self.interface.buffer);
        }
    }

    pub fn flush(w: *std.Io.Writer) std.Io.Writer.Error!void {
        const self: *BufferedMemoryWriter = @alignCast(@fieldParentPtr("interface", w));

        self.buffer.* = Buffer.from(
            self.io,
            self.platform,
            self.shape,
            @ptrCast(self.interface.buffer),
            .{ .wait = true },
        ) catch return std.Io.Writer.Error.WriteFailed;
    }
};

const DirectShardWriter = struct {
    const EventContext = struct {
        self: *DirectShardWriter,
        err: ?*pjrt.Error = null,
        pjrt_event: *pjrt.Event,
        event: std.Io.Event = .unset,
        buffer: []u8,
    };

    allocator: std.mem.Allocator,
    io: std.Io,
    memory: *const Memory,
    pool: *mem.DynamicBufferPool,
    total: usize,
    pjrt_buffer: *pjrt.Buffer,

    transfer_manager: *pjrt.AsyncHostToDeviceTransferManager,
    offset: usize = 0,

    interface: std.Io.Writer,
    flip_flop: u1 = 0,
    events_contexts: [2]?EventContext = @splat(null),

    pub fn init(allocator: std.mem.Allocator, io: std.Io, memory: *const Memory, pool: *mem.DynamicBufferPool, shape: Shape) !DirectShardWriter {
        const shape_spec: pjrt.ShapeSpec = .init(shape.dims(), pjrtx.bufferTypeFromDtype(shape.dtype()));
        const transfer_manager = try memory.platform.pjrt_client.createBuffersForAsyncHostToDevice(
            memory.platform.pjrt_api,
            .{
                .shape_specs = &.{shape_spec},
                .memory = memory.pjrt_memory,
            },
        );
        errdefer transfer_manager.deinit(memory.platform.pjrt_api);

        const pjrt_buffer = try transfer_manager.retrieveBuffer(memory.platform.pjrt_api, 0);
        errdefer pjrt_buffer.deinit(memory.platform.pjrt_api);

        const buf = try pool.get(allocator, io);

        return .{
            .allocator = allocator,
            .io = io,
            .memory = memory,
            .pool = pool,
            .total = shape.byteSize(),
            .pjrt_buffer = pjrt_buffer,
            .transfer_manager = transfer_manager,
            .interface = .{
                .buffer = buf[0..@min(buf.len, shape.byteSize())],
                .vtable = &.{
                    .drain = drain,
                    .flush = flush,
                    .rebase = rebase,
                },
            },
        };
    }

    pub fn deinit(self: *DirectShardWriter) void {
        self.transfer_manager.deinit(self.memory.platform.pjrt_api);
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

        const pjrt_api = self.memory.platform.pjrt_api;

        const current_buffer = self.interface.buffer;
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
            .buffer = current_buffer,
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
            return std.Io.Writer.Error.WriteFailed;
        };

        if (self.events_contexts[@intCast(self.flip_flop ^ 1)]) |*ctx_previous| {
            defer self.events_contexts[@intCast(self.flip_flop ^ 1)] = null;
            ctx_previous.event.waitUncancelable(self.io);
            defer ctx_previous.pjrt_event.deinit(pjrt_api);
            if (ctx_previous.err) |e| {
                defer e.deinit(pjrt_api);
                log.err("error while awaiting: {s}: {s}", .{
                    @tagName(e.getCode(pjrt_api)),
                    e.getMessage(pjrt_api),
                });
                return std.Io.Writer.Error.WriteFailed;
            }
        }

        if (is_last) {
            defer ctx.* = null;
            defer self.interface = .failing;
            const ctx_ = &ctx.*.?;
            ctx_.event.waitUncancelable(self.io);
            defer ctx_.pjrt_event.deinit(pjrt_api);
            if (ctx_.err) |e| {
                defer e.deinit(pjrt_api);
                log.err("error while awaiting: {s}: {s}", .{
                    @tagName(e.getCode(pjrt_api)),
                    e.getMessage(pjrt_api),
                });
                return std.Io.Writer.Error.WriteFailed;
            }
        } else {
            self.interface.end = 0;
            const buf = self.pool.get(self.allocator, self.io) catch |err| {
                log.err("unable to get a new buffer from the pool: {any}", .{err});
                return std.Io.Writer.Error.WriteFailed;
            };
            self.interface.buffer = buf[0..@min(buf.len, self.total - (self.offset + slice.len))];
        }
        self.flip_flop ^= 1;
        self.offset += slice.len;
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
//
// In multi-process jobs only local devices have a shard writer. Ranges owned
// solely by remote devices still get a span, with a null primary writer, so
// the spans stay contiguous; their bytes are read and dropped.
const DispatchSpans = struct {
    const DispatchSpan = struct {
        start: usize,
        end: usize,
        /// Null when no local device owns this range.
        primary_writer: ?usize,
        mirror_writer_start: usize,
        mirror_writer_len: usize,
    };

    const PlacementSpan = struct {
        writer_index: ?usize,
        start: usize,
        len: usize,
        order: usize,
    };

    spans: []DispatchSpan,
    mirror_writers: []usize,

    /// `writer_by_device[i]` is the shard writer of the `i`-th device in mesh
    /// canonical order, or null when that device belongs to another process.
    fn init(allocator: std.mem.Allocator, shape: Shape, writer_by_device: []const ?usize) !DispatchSpans {
        const placement = try Sharding.Placement.init(&shape);
        const ordered_devices = placement.mesh().?.devicesInCanonicalOrder();
        std.debug.assert(writer_by_device.len == ordered_devices.len);

        var placement_span_count: usize = 0;
        for (0..ordered_devices.len) |device_index| {
            placement_span_count += placementSpanCount(shape, placement.slices(device_index, shape).constSlice());
        }

        var placement_spans: std.ArrayList(PlacementSpan) = try .initCapacity(allocator, placement_span_count);
        defer placement_spans.deinit(allocator);

        const byte_strides = shape.computeByteStrides();

        for (writer_by_device, 0..) |writer_index, device_index| {
            appendShardPlacementSpans(&placement_spans, shape, placement.slices(device_index, shape).constSlice(), byte_strides.constSlice(), writer_index);
        }

        std.debug.assert(placement_spans.items.len == placement_span_count);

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
            var primary_writer: ?usize = null;
            var j = i;
            while (j < placement_spans.len) : (j += 1) {
                const candidate = placement_spans[j];
                if (candidate.start != span.start or candidate.len != span.len) break;
                const writer_index = candidate.writer_index orelse continue;
                if (primary_writer == null) {
                    primary_writer = writer_index;
                } else {
                    try mirror_writers.append(allocator, writer_index);
                }
            }

            try spans.append(allocator, .{
                .start = span.start,
                .end = span.start + span.len,
                .primary_writer = primary_writer,
                .mirror_writer_start = mirror_writer_start,
                .mirror_writer_len = mirror_writers.items.len - mirror_writer_start,
            });
            cursor += span.len;
            i = j;
        }

        if (cursor != total_bytes) return error.NonContiguousShardPlacement;
    }

    fn appendPlacementSpan(placement_spans: *std.ArrayList(PlacementSpan), writer_index: ?usize, start: usize, len: usize) void {
        placement_spans.appendAssumeCapacity(.{
            .writer_index = writer_index,
            .start = start,
            .len = len,
            .order = placement_spans.items.len,
        });
    }

    fn appendShardPlacementSpans(
        placement_spans: *std.ArrayList(PlacementSpan),
        shape: Shape,
        slices: []const Placement.Slice1d,
        byte_strides: []const i64,
        writer_index: ?usize,
    ) void {
        if (shape.rank() == 0) {
            appendPlacementSpan(placement_spans, writer_index, 0, shape.byteSize());
            return;
        }

        appendShardAxisPlacementSpans(placement_spans, slices, byte_strides, writer_index, 0, contiguousSliceAxis(shape, slices), 0);
    }

    fn appendShardAxisPlacementSpans(
        placement_spans: *std.ArrayList(PlacementSpan),
        slices: []const Placement.Slice1d,
        byte_strides: []const i64,
        writer_index: ?usize,
        axis: usize,
        contiguous_axis: usize,
        base_start: i64,
    ) void {
        const slice = slices[axis];
        if (slice.size == 0) return;

        if (axis == contiguous_axis) {
            const span_start: usize = @intCast(base_start + slice.start * byte_strides[axis]);
            const span_len: usize = @intCast(slice.size * byte_strides[axis]);
            appendPlacementSpan(placement_spans, writer_index, span_start, span_len);
            return;
        }

        var i: i64 = 0;
        while (i < slice.size) : (i += 1) {
            const child_start = base_start + (slice.start + i) * byte_strides[axis];
            appendShardAxisPlacementSpans(placement_spans, slices, byte_strides, writer_index, axis + 1, contiguous_axis, child_start);
        }
    }

    fn placementSpanCount(shape: Shape, slices: []const Placement.Slice1d) usize {
        if (shape.rank() == 0) return 1;

        const contiguous_axis = contiguousSliceAxis(shape, slices);
        var count: usize = 1;
        for (slices[0..contiguous_axis]) |slice| {
            count *= @intCast(slice.size);
        }
        return count;
    }

    fn contiguousSliceAxis(shape: Shape, slices: []const Placement.Slice1d) usize {
        var axis = shape.rank() - 1;
        while (axis > 0) {
            const slice = slices[axis];
            if (slice.start != 0 or slice.size != shape.dim(axis)) break;
            axis -= 1;
        }
        return axis;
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
//
// Only devices owned by this process get a shard writer. Bytes of spans owned
// by remote devices only are still read, then dropped at commit. A window that
// starts in such a span has no destination buffer, so it borrows the unused
// tail of a local shard DMA buffer. Once every local shard is complete, it
// uses a block from the pool instead (`discard_block`).
const DirectMemoryWriter = struct {
    allocator: std.mem.Allocator,
    shard_writers: []DirectShardWriter,
    // Global stream-order spans produced from placement; this is the routing table for committed bytes.
    dispatch_spans: DispatchSpans,
    // Current entry in `dispatch_spans.spans`; advances whenever `byte_cursor` reaches that span end.
    span_index: usize = 0,
    // Global tensor byte offset already scattered into shard writers.
    byte_cursor: usize = 0,
    // Shard writer whose DMA buffer is currently exposed as `interface.buffer`,
    // or null when the window is empty or backed by `discard_block`.
    active_writer_index: ?usize = null,
    // Start offset of new reader bytes inside the active shard writer buffer.
    window_start: usize = 0,
    // Logical maximum public alias window before forcing a cross-shard flush fence.
    dma_chunk_size: usize,
    shard_progress: ?[]ShardProgress = null,
    // Pool block backing windows of remote-only spans once every local shard
    // is complete. Taken from the pool of `shard_writers[0]`.
    discard_block: ?[]u8 = null,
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
        // A zero-byte tensor yields no dispatch span, so no shard would ever
        // submit its final transfer.
        stdx.debug.assert(shape.byteSize() > 0, "DirectMemoryWriter doesn't support zero-byte tensors, got {f}", .{shape});

        var placed_shape = shape;
        if (placed_shape._sharding.mesh == null) placed_shape._sharding.mesh = platform.replicated_mesh;
        const placement = try Sharding.Placement.init(&placed_shape);
        const mesh = placement.mesh().?;
        // `Device.mesh_index` indexes `platform.physical_mesh`; any other
        // physical mesh would map shards to the wrong devices.
        stdx.debug.assert(mesh.physical == &platform.physical_mesh, "DirectMemoryWriter expects a mesh of this platform's physical mesh, got {f}", .{mesh.*});
        const ordered_devices = mesh.devicesInCanonicalOrder();

        // Shard writer `i` feeds local shard `i`, i.e. `platform.devices[i]`.
        var shard_writers = try allocator.alloc(DirectShardWriter, platform.devices.len);
        errdefer allocator.free(shard_writers);

        const writer_by_device = try allocator.alloc(?usize, ordered_devices.len);
        defer allocator.free(writer_by_device);
        @memset(writer_by_device, null);

        var initialized: usize = 0;
        errdefer for (shard_writers[0..initialized]) |*writer| {
            writer.deinit();
        };

        var pjrt_buffers: Buffer.Shards = .empty;
        for (platform.devices, 0..) |*device, i| {
            // `pools` and `dma_allocators` are indexed like `platform.devices`.
            const pool = &pools[i];
            const shard_dma_allocator = dma_allocators[i].allocator();
            const pjrt_mem = device.memory(memory).?;

            shard_writers[i] = try .init(shard_dma_allocator, io, pjrt_mem, pool, placement.localShape(placed_shape));
            initialized += 1;

            pjrt_buffers.appendAssumeCapacity(shard_writers[i].pjrt_buffer);
            writer_by_device[device.mesh_index] = i;
        }

        buffer.* = .fromPjrtBuffers(platform, shape, pjrt_buffers.constSlice());

        const dispatch_spans: DispatchSpans = try .init(allocator, placed_shape, writer_by_device);
        errdefer dispatch_spans.deinit(allocator);

        var self: DirectMemoryWriter = .{
            .allocator = allocator,
            .shard_writers = shard_writers,
            .dispatch_spans = dispatch_spans,
            .dma_chunk_size = dma_chunk_size,
            .interface = .{
                .buffer = &.{},
                .vtable = &.{
                    .drain = drain,
                    .flush = flush,
                    .rebase = rebase,
                },
            },
        };
        try self.exposeNextWindow();
        return self;
    }

    pub fn deinit(self: *DirectMemoryWriter) void {
        self.setProgress(null);
        self.releaseDiscardBlock();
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

        self.releaseDiscardBlock();
        self.interface = .failing;
    }

    fn releaseDiscardBlock(self: *DirectMemoryWriter) void {
        const block = self.discard_block orelse return;
        const writer = &self.shard_writers[0];
        writer.pool.put(writer.io, block);
        self.discard_block = null;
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

            // Bytes owned by remote devices only are dropped.
            if (span.primary_writer) |primary_index| {
                // The first span in the active alias is already in the primary DMA
                // buffer. Later ranges use the active buffer as scratch and must be
                // copied into their real destination writer.
                if (primary_index == self.active_writer_index and consumed == 0) {
                    self.shard_writers[primary_index].interface.end += n;
                } else {
                    const primary_writer = &self.shard_writers[primary_index];
                    if (primary_index == self.active_writer_index) {
                        @memmove(primary_writer.interface.buffer[primary_writer.interface.end..][0..n], chunk);
                        primary_writer.interface.end += n;
                    } else {
                        try primary_writer.interface.writeAll(chunk);
                    }
                }
                if (self.shard_progress) |states| {
                    states[primary_index].set(states[primary_index].completed + n);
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

        try self.exposeNextWindow();
    }

    // Rotates the public alias to the destination of the next stream span.
    fn exposeNextWindow(self: *DirectMemoryWriter) std.Io.Writer.Error!void {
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
        const backing = if (next_span.primary_writer) |primary_index| backing: {
            const next_writer = &self.shard_writers[primary_index];
            self.active_writer_index = primary_index;
            self.window_start = next_writer.interface.end;
            break :backing next_writer.interface.buffer;
        } else try self.borrowDiscardWindow();

        // Publish the next public alias. Its visible length is allowed to
        // coalesce across upcoming spans until a buffer or chunk boundary.
        // A remote-only window stops at the next local span, so local bytes
        // always land zero-copy in their primary buffer.
        const buffer_remaining = backing.len - self.window_start;
        const chunk_offset = @mod(self.byte_cursor, self.dma_chunk_size);
        const chunk_remaining = if (chunk_offset == 0) self.dma_chunk_size else self.dma_chunk_size - chunk_offset;
        const window_end = self.byte_cursor + @min(buffer_remaining, chunk_remaining);
        var run_end = next_span.end;
        for (self.dispatch_spans.spans[self.span_index + 1 ..]) |span| {
            if (run_end >= window_end) break;
            if (next_span.primary_writer == null and span.primary_writer != null) break;
            run_end = span.end;
        }
        const visible_remaining = @min(window_end, run_end) - self.byte_cursor;
        if (visible_remaining == 0) return std.Io.Writer.Error.WriteFailed;

        self.interface.buffer = backing[0 .. self.window_start + visible_remaining];
        self.interface.end = self.window_start;
    }

    // Returns free memory for a window over bytes that will be dropped: the
    // largest unused tail among local shard DMA buffers, or the discard block
    // once every local shard is complete.
    fn borrowDiscardWindow(self: *DirectMemoryWriter) std.Io.Writer.Error![]u8 {
        var best: ?usize = null;
        var best_free: usize = 0;
        for (self.shard_writers, 0..) |*writer, i| {
            const free = writer.interface.buffer.len - writer.interface.end;
            if (free > best_free) {
                best = i;
                best_free = free;
            }
        }
        if (best) |i| {
            const writer = &self.shard_writers[i];
            self.active_writer_index = i;
            self.window_start = writer.interface.end;
            return writer.interface.buffer;
        }

        // Every local shard has submitted its last transfer, which returned its
        // DMA buffers to the pool.
        const block = self.discard_block orelse block: {
            const writer = &self.shard_writers[0];
            const block = writer.pool.get(writer.allocator, writer.io) catch |err| {
                log.err("unable to get a discard buffer from the pool: {any}", .{err});
                return std.Io.Writer.Error.WriteFailed;
            };
            self.discard_block = block;
            break :block block;
        };
        self.active_writer_index = null;
        self.window_start = 0;
        return block;
    }
};

const DirectMemoryWriterDeviceTest = struct {
    const WriteMode = enum {
        stream_remaining,
        writable_slice_greedy,
        /// Streams from a `std.Io.File.Reader`, like `TensorReader`.
        file_reader,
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
        const slice = try Slice.alloc(self.allocator, shape);
        defer slice.free(self.allocator);

        for (slice.items(f32), 0..) |*e, i| {
            e.* = @as(f32, @floatFromInt(i));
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
        defer for (pools, 0..) |*pool, i| {
            pool.deinit(dma_allocators[i].allocator());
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
                var reader: std.Io.Reader = .fixed(slice.constData());
                const streamed = try reader.streamRemaining(&writer.interface);
                try std.testing.expectEqual(slice.constData().len, streamed);
            },
            .writable_slice_greedy => {
                var offset: usize = 0;
                while (offset < slice.constData().len) {
                    const min_len = @max(@as(usize, 1), writable_slice_min_len);
                    const dest = try writer.interface.writableSliceGreedy(min_len);
                    const to_write = @min(dest.len, slice.constData().len - offset);
                    if (to_write == 0) return std.Io.Writer.Error.WriteFailed;
                    @memcpy(dest[0..to_write], slice.constData()[offset..][0..to_write]);
                    writer.interface.advance(to_write);
                    offset += to_write;
                }
            },
            .file_reader => {
                var tmp = std.testing.tmpDir(.{});
                defer tmp.cleanup();
                try tmp.dir.writeFile(self.io, .{ .sub_path = "tensor", .data = slice.constData() });
                const file = try tmp.dir.openFile(self.io, "tensor", .{});
                defer file.close(self.io);
                // Like `TensorReader`, read exactly the tensor bytes.
                var file_reader = file.reader(self.io, &.{});
                try file_reader.interface.streamExact(&writer.interface, slice.constData().len);
            },
        }

        try writer.interface.flush();
        try written_buffer.await(self.io);

        var written_slice = try written_buffer.toSliceAlloc(self.allocator, self.io);
        defer written_slice.free(self.allocator);
        try std.testing.expectEqualSlices(u8, slice.constData(), written_slice.constData());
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

test "DirectMemoryWriter: file reader with mirrored column shards" {
    const case: DirectMemoryWriterDeviceTest = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
    };

    try case.run(.{
        .name = "model_auto_file_reader",
        .create_options = .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus2d },
            .cpu = .{ .device_count = 4 },
        },
        .shape = Shape.init(.{ .rows = 8, .cols = 1024 }, .f32),
        .logical_mesh = .mesh(.{ .model = .high_bandwidth }),
        .strategy = .parseBindings(.{ .model = .link_x }),
        .write_mode = .file_reader,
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

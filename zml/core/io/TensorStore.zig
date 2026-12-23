//! The new loader's store: it associates model tensors with checkpoint
//! sources and prefixed views, over the entries it takes from a checkpoint
//! registry. zml does not export it: models and the loader they use build
//! `zml.io.TensorStore` (io.zig), which borrows its registry, so production
//! changes go there and the new loader's here.
//!
//! The store owns those entries, the bindings, and every source (its
//! arena). Views and sources point to it: once `view` was called it must
//! not move, and it must outlive them and every load running against it
//! (`Loader.load` borrows it for the duration of the call). It borrows the
//! meshes of `Options.meshes`, which belong to the platform. Binding cannot
//! fail: a missing key panics with the key, and what the loader cannot fill
//! is its error (`Loader.load`'s `InvalidBinding`).
const std = @import("std");

const stdx = @import("stdx");

const MemorySpace = @import("../platform.zig").Memory.Kind;
const Platform = @import("../platform.zig").Platform;
const safetensors = @import("../safetensors.zig");
const Shape = @import("../shape.zig").Shape;
const Sharding = @import("../Sharding.zig");
const Tensor = @import("../tensor.zig").Tensor;

const TensorStore = @This();

/// Where the loader delivers a loaded tensor, on every device of its mesh
/// (`View.setMemory`). The destination is allocated once per device
/// whatever its pieces; the host kinds take no device memory.
pub const Memory = enum {
    /// Device memory.
    default,
    /// Buffers in each device's pinned host memory space. An executable
    /// that takes them as device inputs copies them to the device first.
    host_pinned,
    /// Pinned host memory that executables read in place: each device's
    /// buffer is a device-kind view of it (`createViewOfDeviceBuffer`),
    /// and the memory goes with the last view. For a table too large for
    /// device memory, of which a step reads a few rows. XLA counts the
    /// views against device memory.
    host_mapped,

    /// Whether the bytes live in host memory, written by the CPU.
    pub fn isHost(self: Memory) bool {
        return switch (self) {
            .default => false,
            .host_pinned, .host_mapped => true,
        };
    }

    /// The memory space of each device's delivered buffer.
    pub fn space(self: Memory) MemorySpace {
        return switch (self) {
            .default, .host_mapped => .default,
            .host_pinned => .host_pinned,
        };
    }
};

/// What the loader reads of a bound tensor (`bindingOf`): the source it
/// fills the tensor from.
pub const Binding = union(enum) {
    /// The loader fills the tensor from `source` (`Source.Placed.bind`),
    /// every byte no piece covers zero.
    load: Load,

    pub const Load = struct {
        source: Source.Placed,
        /// Where the loader delivers this tensor (`View.setMemory`).
        memory: Memory,
    };
};

pub const Source = @import("Source.zig");

registry: safetensors.TensorRegistry,
meshes: []const *const Sharding.Mesh,
fp8_target: ?Platform.Fp8Target,
id_to_sources: std.AutoHashMapUnmanaged(Tensor.Id, Binding),
allocator: std.mem.Allocator,
arena: std.heap.ArenaAllocator,
/// Where the first `view` found this store, which views, sources and
/// bindings point to; null before. `view`, `deinit`, `bindingOf`, and
/// `View` methods panic on a store that moved since.
viewed_at: ?*const TensorStore,

pub const Options = struct {
    /// The meshes `Source.withPartitioning` and `View.mesh` name. The slice
    /// is copied; the meshes must outlive the store.
    meshes: []const *const Sharding.Mesh = &.{},
    /// The platform's FP8 target (`platform.fp8Target()`), for model code
    /// that binds FP8 weights for the platform (`View.fp8Target`). zml's own
    /// bindings never read it.
    fp8_target: ?Platform.Fp8Target = null,
};

/// A store over the entries of `registry`, which must be complete: add
/// every checkpoint first (`TensorRegistry.addRepo` / `addFile`). Ownership
/// moves via `registry.take()`, leaving `registry` empty and consumed so
/// reusing or double-consuming it panics in all build modes while a deferred
/// `registry.deinit()` remains a safe no-op. The store's map stays
/// pointer-locked until `deinit`, so an entry's address is its checkpoint
/// tensor's identity (`View.get`).
pub fn init(allocator: std.mem.Allocator, registry: *safetensors.TensorRegistry, opts: Options) TensorStore {
    const taken = registry.take();
    var arena: std.heap.ArenaAllocator = .init(allocator);
    const meshes = arena.allocator().dupe(*const Sharding.Mesh, opts.meshes) catch @panic("OOM");
    var self: TensorStore = .{
        .registry = taken,
        .meshes = meshes,
        .fp8_target = opts.fp8_target,
        .id_to_sources = .empty,
        .allocator = allocator,
        .arena = arena,
        .viewed_at = null,
    };
    self.registry.tensors.lockPointers();
    return self;
}

/// Frees the bindings and the sources, then the registry entries `init`
/// took.
pub fn deinit(self: *TensorStore) void {
    self.assertUnmoved();
    self.id_to_sources.deinit(self.allocator);
    self.arena.deinit();
    self.registry.tensors.unlockPointers();
    self.registry.deinit();
}

/// The binding of tensor `id`, as the loader reads it; null when this store
/// did not bind it.
pub fn bindingOf(self: *const TensorStore, id: Tensor.Id) ?Binding {
    self.assertUnmoved();
    return self.id_to_sources.get(id);
}

/// The root view, with no prefix. It points to this store, which must not
/// move afterwards.
pub fn view(self: *TensorStore) View {
    self.assertUnmoved();
    if (self.viewed_at == null) self.viewed_at = self;
    return .{ ._store = self };
}

/// Panics when this store moved since its first `view`: its views, and what
/// they make, point to the address that `view` recorded.
fn assertUnmoved(self: *const TensorStore) void {
    const address = self.viewed_at orelse return;
    stdx.debug.assert(
        address == self,
        "TensorStore moved from {*} to {*} after its first view()",
        .{ address, self },
    );
}

/// The mesh `name` among `Options.meshes`; model code asks its `View`.
pub fn mesh(store: *const TensorStore, name: @EnumLiteral()) *const Sharding.Mesh {
    const name_slice = @tagName(name);
    for (store.meshes) |m| {
        if (std.mem.eql(u8, name_slice, m.name)) {
            return m;
        }
    }
    std.debug.panic(
        \\Found no meshes named {s} in TensorStore.
        \\Try passing more meshes to `zml.io.TensorStore.init`.
        \\Known meshes: {f}
    , .{ name_slice, stdx.fmt.slice(store.meshes) });
}

/// What model code holds: a key prefix over the store's checkpoint, to look
/// tensors up, bind them and set their memory. A value that keeps its own
/// copy of the prefix (256 bytes at most, longer panics) and points to the
/// store.
pub const View = struct {
    _store: *TensorStore,

    _prefix_buffer: [256]u8 = undefined,
    _prefix_length: usize = 0,

    fn assertStore(self: *const View) void {
        stdx.debug.assert(
            self._store.viewed_at == self._store,
            "TensorStore.View points to {*}, but store was viewed at {?*} (store moved or View bypassed view())",
            .{ self._store, self._store.viewed_at },
        );
    }

    /// The underlying `TensorStore` this view points to.
    pub fn store(self: View) *const TensorStore {
        self.assertStore();
        return self._store;
    }

    /// The store's root view, with no prefix.
    pub fn root(self: *const View) View {
        self.assertStore();
        return .{
            ._store = self._store,
        };
    }

    /// This view under `prefix_` and a dot: `withPrefix("model")` then
    /// `get("embed")` looks up `model.embed`. It only scopes lookups;
    /// nothing is bound.
    pub fn withPrefix(self: *const View, prefix_: []const u8) View {
        self.assertStore();
        var buffer: [256]u8 = undefined;
        const new_prefix = makeKey(&buffer, "{s}{s}.", .{ self.prefix(), prefix_ });

        return .{
            ._store = self._store,
            ._prefix_buffer = buffer,
            ._prefix_length = new_prefix.len,
        };
    }

    /// This view under `index` and a dot, as `withPrefix` of the number.
    pub fn withLayer(self: *const View, index: usize) View {
        self.assertStore();
        var buffer: [256]u8 = undefined;
        const new_prefix = makeKey(&buffer, "{s}{d}.", .{ self.prefix(), index });

        return .{
            ._store = self._store,
            ._prefix_buffer = buffer,
            ._prefix_length = new_prefix.len,
        };
    }

    /// The keys' prefix under this view, with its trailing dot; "" at the
    /// root.
    pub fn prefix(self: *const View) []const u8 {
        return self._prefix_buffer[0..self._prefix_length];
    }

    /// The checkpoint tensor `subkey`, the registry's own entry, whose
    /// address is the tensor's identity. Null when the checkpoint has none.
    pub fn get(self: View, subkey: []const u8) ?*const safetensors.Tensor {
        self.assertStore();
        var buffer: [256]u8 = undefined;
        const key = makeKey(&buffer, "{s}{s}", .{ self.prefix(), subkey });
        return self._store.registry.tensors.getPtr(key);
    }

    /// The checkpoint tensor `subkey`, with `tags` (null keeps the
    /// checkpoint's), placed on `mesh_` by `partitioning` and bound:
    /// `source(subkey, tags).withPartitioning(mesh_, partitioning).bind()`.
    /// Panics when the checkpoint has no such tensor.
    pub fn createTensor(self: View, subkey: []const u8, comptime tags: anytype, comptime mesh_: @EnumLiteral(), partitioning: anytype) Tensor {
        return self.maybeCreateTensor(subkey, tags, mesh_, partitioning) orelse
            stdx.debug.panic("Checkpoint has no tensor named {s}{s}", .{ self.prefix(), subkey });
    }

    /// Like `createTensor`, but null when the checkpoint has no such tensor.
    pub fn maybeCreateTensor(self: View, subkey: []const u8, comptime tags: anytype, comptime mesh_: @EnumLiteral(), partitioning: anytype) ?Tensor {
        const source_ = self.maybeSource(subkey, tags) orelse return null;
        return source_.withPartitioning(mesh_, partitioning).bind();
    }

    /// `createTensor` replicated on every device, without a mesh.
    pub fn createReplicatedTensor(self: View, subkey: []const u8, comptime tags: anytype) Tensor {
        return self.createTensor(subkey, tags, .replicated, .{});
    }

    /// Changes where the loader delivers `tensor` (`Memory`), for a
    /// decision made after the tensor was bound. `tensor` must be bound in
    /// this store.
    pub fn setMemory(self: View, tensor: Tensor, kind: Memory) void {
        self.assertStore();
        const binding = self._store.id_to_sources.getPtr(tensor.id) orelse
            stdx.debug.panic("Tensor {} {f} has no binding in this store", .{ tensor.id, tensor.shape() });
        switch (binding.*) {
            .load => |*load| load.memory = kind,
        }
    }

    /// See `TensorStore.mesh`.
    pub fn mesh(self: View, name: @EnumLiteral()) *const Sharding.Mesh {
        self.assertStore();
        return self._store.mesh(name);
    }

    /// See `Options.fp8_target`. Panics when the store has none.
    pub fn fp8Target(self: View) Platform.Fp8Target {
        self.assertStore();
        return self._store.fp8_target orelse
            stdx.debug.panic("TensorStore.Options.fp8_target is unset: binding FP8 weights for a platform needs it; pass platform.fp8Target()", .{});
    }

    /// The checkpoint tensor `subkey` as a `Source`, with `tags` (null keeps
    /// the checkpoint's). Panics when the checkpoint has no such tensor.
    pub fn source(self: View, subkey: []const u8, comptime tags: anytype) Source {
        self.assertStore();
        return self.maybeSource(subkey, tags) orelse
            stdx.debug.panic("Checkpoint has no tensor named {s}{s}", .{ self.prefix(), subkey });
    }

    /// Like `source`, but null when the checkpoint has no such tensor.
    pub fn maybeSource(self: View, subkey: []const u8, comptime tags: anytype) ?Source {
        self.assertStore();
        const has_tags: bool = comptime @TypeOf(tags) != @TypeOf(null);
        return .init(self, subkey, if (has_tags) Shape.parseTags(tags) else null);
    }

    /// The checkpoint tensors under this view's prefix: a scan of every key.
    pub fn count(self: View) usize {
        self.assertStore();
        var count_: usize = 0;
        const prefix_ = self.prefix();
        var it = self._store.registry.tensors.iterator();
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

test "get finds exact keys, the registry's own entries, and count the keys under a prefix" {
    var registry: safetensors.TensorRegistry = .init(std.testing.allocator);
    defer registry.deinit();
    try registry.registerTensor(.{ .file_uri = "weights", .name = "layer.experts.0.down_proj.weight", .shape = .init(.{4}, .u8), .offset = 0 });
    var store: TensorStore = .init(std.testing.allocator, &registry, .{ .fp8_target = .e4m3fn_swizzled_scales });
    defer store.deinit();
    // The store took ownership of the registry's entries.
    try std.testing.expect(registry.isConsumed());
    try std.testing.expectEqual(0, registry.tensors.count());

    const layer = store.view().withPrefix("layer");
    try std.testing.expectEqual(&store, layer.store());
    try std.testing.expectEqual(Platform.Fp8Target.e4m3fn_swizzled_scales, layer.fp8Target());
    const entry = layer.get("experts.0.down_proj.weight").?;
    try std.testing.expectEqual(entry, store.registry.tensors.getPtr("layer.experts.0.down_proj.weight").?);
    try std.testing.expectEqual(null, layer.get("experts.0.down_proj"));
    try std.testing.expectEqual(null, layer.get("weights"));
    try std.testing.expectEqualStrings("layer.", layer.prefix());
    try std.testing.expectEqualStrings("", layer.root().prefix());
    try std.testing.expectEqualStrings("layer.experts.0.", layer.withPrefix("experts").withLayer(0).prefix());
    try std.testing.expectEqual(1, layer.withPrefix("experts").count());
    try std.testing.expectEqual(0, layer.withPrefix("gate").count());

    // Every binding of the entry holds the entry itself.
    const tensor = layer.createReplicatedTensor("experts.0.down_proj.weight", null);
    try std.testing.expectEqual(entry, store.bindingOf(tensor.id).?.load.source.whole().?);
}

test "setMemory changes where the loader delivers a bound tensor" {
    var registry: safetensors.TensorRegistry = .init(std.testing.allocator);
    defer registry.deinit();
    try registry.registerTensor(.{ .file_uri = "weights", .name = "table", .shape = .init(.{ 4, 2 }, .u8), .offset = 0 });
    var store: TensorStore = .init(std.testing.allocator, &registry, .{});
    defer store.deinit();

    const view_ = store.view();
    const tensor = view_.createReplicatedTensor("table", null);
    try std.testing.expectEqual(Memory.default, store.bindingOf(tensor.id).?.load.memory);
    view_.setMemory(tensor, .host_mapped);
    try std.testing.expectEqual(Memory.host_mapped, store.bindingOf(tensor.id).?.load.memory);
    view_.setMemory(tensor, .default);
    try std.testing.expectEqual(Memory.default, store.bindingOf(tensor.id).?.load.memory);
}

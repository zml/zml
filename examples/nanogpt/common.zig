const std = @import("std");
const log = std.log;

const zml = @import("zml");

const backward = @import("backward.zig");
const inference = @import("inference.zig");
const model = @import("model.zig");
const optim = @import("optim.zig");

pub fn loadWeights(
    comptime T: type,
    layer: *const T,
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    store: *const zml.io.TensorStore,
) !zml.Bufferized(T) {
    var buffers = try zml.mem.bufferize(allocator, T, layer);
    //errdefer zml.Buffer.deinitAll(T, &buffers);
    errdefer zml.Buffer.freeDeviceMemoryButKeepHostMetadataMemory(T, &buffers);

    var loader: zml.io.Loader = try .init(allocator, platform, .default);
    defer loader.deinit();

    try loader.load(io, T, layer, &buffers, store, .{});
    try loader.await(io);

    return buffers;
}

/// Raw buffers checkpoint
pub fn saveWeights(allocator: std.mem.Allocator, io: std.Io, path: []const u8, weights: *const zml.Bufferized(model.Gpt)) !void {
    const bufs = try zml.meta.collectValues(zml.Buffer, allocator, weights);
    defer allocator.free(bufs);

    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    for (bufs) |b| {
        const s = try b.toSliceAlloc(allocator, io);
        defer s.free(allocator);
        try file.writeStreamingAll(io, s.constData());
    }
}

/// Reads a raw checkpoint back
pub fn loadCheckpoint(
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    path: []const u8,
    gpt: model.Gpt,
) !zml.Bufferized(model.Gpt) {
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(1 << 30));
    defer allocator.free(bytes);

    var weights = try zml.mem.bufferize(arena, model.Gpt, &gpt); // h slice lives in the arena, like loadWeights
    const ptrs = try zml.meta.collectMutPtrs(zml.Buffer, allocator, &weights);
    defer allocator.free(ptrs);

    var off: usize = 0;
    for (ptrs) |p| {
        const shape = p.shape();
        const n = shape.byteSize();
        p.* = try zml.Buffer.fromBytes(io, platform, shape, bytes[off..][0..n]);
        off += n;
    }
    if (off != bytes.len) return error.CheckpointSizeMismatch; // file doesn't match the model
    return weights;
}
/// Loads weights from a PyTorch safetensors file
pub fn loadSafetensors(
    allocator: std.mem.Allocator,
    arena: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    path: []const u8,
    config: model.Config,
) !zml.Bufferized(model.Gpt) {
    var registry = try zml.safetensors.TensorRegistry.fromPath(allocator, io, path);
    defer registry.deinit();
    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{});
    defer store.deinit();

    const gpt = try model.Gpt.init(arena, store.view(), config);
    return loadWeights(model.Gpt, &gpt, arena, io, platform, &store);
}

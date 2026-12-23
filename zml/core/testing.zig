const std = @import("std");
const builtin = @import("builtin");

const meta = @import("zml/meta");
const stdx = @import("stdx");

const Platform = @import("platform.zig").Platform;
const Sharding = @import("Sharding.zig");
const Slice = @import("slice.zig").Slice;
const zml = @import("core.zig");

const log = std.log.scoped(.@"zml/testing");

var _platform: ?*const Platform = null;

pub fn env() *const Platform {
    if (!builtin.is_test) @compileError("Cannot use zml.testing.env outside of a test block");
    if (_platform == null) {
        const memory_fraction = 0.90;
        const platform = Platform.auto(
            std.heap.c_allocator,
            std.testing.io,
            .{
                .cuda = .{ .allocator = .{ .vmm = .{ .memory_fraction = memory_fraction } } },
                .rocm = .{ .allocator = .{ .vmm = .{ .memory_fraction = memory_fraction } } },
                .metal = .{ .allocator = .{ .bfc = .{ .preallocate = false, .memory_fraction = memory_fraction } } },
                .oneapi = .{ .allocator = .{ .bfc = .{ .preallocate = true, .memory_fraction = memory_fraction } } },
            },
        ) catch @panic("Pjrt not available");

        // Register meshes required by flash attention.
        _ = platform.registerMesh("model", .mesh(.{ .model = .high_bandwidth })) catch unreachable;
        _platform = platform;
    }

    return _platform.?;
}

pub fn tpMesh() *const Sharding.Mesh {
    if (!builtin.is_test) @compileError("Cannot use zml.testing.tpMesh() outside of a test block");

    return _platform.?.meshes.get("model").?;
}

/// In neural network we generally care about the relative precision,
/// but on a given dimension, if the output is close to 0, then the precision
/// don't matter as much.
pub fn approxEq(comptime Float: type, l: Float, r: Float, tolerance: Float) bool {
    const closeRel = std.math.approxEqRel(Float, l, r, @floatCast(tolerance));
    const closeAbs = std.math.approxEqAbs(Float, l, r, @floatCast(tolerance / 2));
    return closeRel or closeAbs;
}

fn toSlice(allocator: std.mem.Allocator, io: std.Io, slice_or_buffer: anytype) !struct { Slice, bool } {
    return if (@TypeOf(slice_or_buffer) == zml.Buffer) b: {
        const slice = try slice_or_buffer.toSliceAlloc(allocator, io);
        break :b .{ slice, true };
    } else .{ slice_or_buffer, false };
}

/// Testing utility. Accepts both zml.Buffer and zml.Slice; a zml.Buffer is copied to the host for
/// comparison.
pub fn expectClose(io: std.Io, left_: anytype, right_: anytype, opts: CompareOpts) !void {
    const allocator = if (builtin.is_test) std.testing.allocator else std.heap.smp_allocator;
    var left: Slice, const should_free_left = try toSlice(allocator, io, left_);
    defer if (should_free_left) left.free(allocator);

    var right: Slice, const should_free_right = try toSlice(allocator, io, right_);
    defer if (should_free_right) right.free(allocator);

    const stderr = std.debug.lockStderr(&.{});
    defer std.debug.unlockStderr();
    const w = &stderr.file_writer.interface;

    //errdefer log.err("\n--> Left: {0d:24.3}\n--> Right: {1d:24.3}", .{ left, right });
    if (!std.mem.eql(i64, left.shape.dims(), right.shape.dims())) {
        try w.print("left.shape() {f} != right.shape() {f}\n", .{ left.shape, right.shape });
        return error.TestUnexpectedResult;
    }

    if (left.dtype() != right.dtype()) {
        try w.print("left.dtype ({}) != right.dtype ({})\n", .{ left.dtype(), right.dtype() });
        return error.TestUnexpectedResult;
    }

    switch (left.dtype()) {
        inline .bf16,
        .f16,
        .f32,
        .f64,
        .f4e2m1,
        .f8e3m4,
        .f8e4m3,
        .f8e4m3b11fnuz,
        .f8e4m3fn,
        .f8e4m3fnuz,
        .f8e5m2,
        .f8e5m2fnuz,
        .f8e8m0,
        => |t| {
            const L = t.toZigType();
            switch (right.dtype()) {
                inline .bf16,
                .f16,
                .f32,
                .f64,
                .f8e4m3b11fnuz,
                .f8e4m3fn,
                .f8e4m3fnuz,
                .f8e5m2,
                .f8e5m2fnuz,
                => |rt| {
                    const R = rt.toZigType();
                    const report: CompareOpts.Report = try .compareSlices(true, allocator, L, R, left, right, opts);
                    if (!report.ok(opts)) {
                        try w.print("{f}\n", .{report});
                        return error.TestUnexpectedResult;
                    }
                    return;
                },
                else => unreachable,
            }
        },
        inline .bool, .u2, .u4, .u8, .u16, .u32, .u64, .i2, .i4, .i8, .i16, .i32, .i64 => |t| {
            const T = t.toZigType();
            const report: CompareOpts.Report = try .compareSlices(false, allocator, T, T, left, right, opts);
            if (!report.ok(opts)) {
                try w.print("{f}\n", .{report});
                return error.TestUnexpectedResult;
            }
            return;
        },
        .c64, .c128 => @panic("TODO: support comparison of complex"),
    }
}

pub const CompareOpts = struct {
    absolute_tolerance: f32 = 1e-3,
    relative_tolerance: f32 = 1e-2,
    epsilon_relative: f32 = 1e-6,
    minimum_close_fraction: f32 = 0.999,

    pub const exact_match: CompareOpts = .{
        .absolute_tolerance = 0,
        .relative_tolerance = 0,
        .epsilon_relative = 0,
        .minimum_close_fraction = 1.00,
    };

    pub const Report = struct {
        nan_or_inf: bool,
        max_absolute_error: f32,
        mean_absolute_error: f32,
        rmse: f32,

        close_fraction: f32,

        p50_absolute_error: f32,
        p90_absolute_error: f32,
        p99_absolute_error: f32,
        p999_absolute_error: f32,

        pub fn ok(report: Report, opts: CompareOpts) bool {
            return !report.nan_or_inf and report.close_fraction >= opts.minimum_close_fraction;
        }

        fn compareSlices(comptime float_cmp: bool, allocator: std.mem.Allocator, comptime L: type, comptime R: type, left: Slice, right: Slice, opts: CompareOpts) !CompareOpts.Report {
            var left_iter = (&left).contiguousItemsIterator(L);
            var right_iter = (&right).contiguousItemsIterator(R);
            var left_chunk: []const L = &.{};
            var right_chunk: []const R = &.{};
            var acc: Accumulator = if (comptime float_cmp) try .init(allocator, left.shape.count()) else .initNoQuantiles(left.shape.count());
            defer acc.deinit(allocator);

            while (true) {
                if (left_chunk.len == 0) {
                    left_chunk = left_iter.next() orelse &.{};
                }
                if (right_chunk.len == 0) {
                    right_chunk = right_iter.next() orelse &.{};
                }

                if (left_chunk.len == 0 or right_chunk.len == 0) {
                    std.debug.assert(left_chunk.len == right_chunk.len);
                    return acc.report();
                }

                const n = @min(left_chunk.len, right_chunk.len);
                if (comptime float_cmp) {
                    acc.cmpFloatSlices(L, R, left_chunk[0..n], right_chunk[0..n], opts);
                } else {
                    acc.cmpIntSlices(L, left_chunk[0..n], right_chunk[0..n]);
                }

                left_chunk = left_chunk[n..];
                right_chunk = right_chunk[n..];
            }
        }

        pub fn format(
            self: Report,
            writer: *std.Io.Writer,
        ) std.Io.Writer.Error!void {
            try writer.print(
                \\    nan_or_inf: {}
                \\    max_absolute_error: {d}
                \\    mean_absolute_error: {d}
                \\    rmse: {d}
                \\    close_fraction: {d}
                \\    p50_absolute_error: {d}
                \\    p90_absolute_error: {d}
                \\    p99_absolute_error: {d}
                \\    p999_absolute_error: {d}
            , .{
                self.nan_or_inf,
                self.max_absolute_error,
                self.mean_absolute_error,
                self.rmse,
                self.close_fraction,
                self.p50_absolute_error,
                self.p90_absolute_error,
                self.p99_absolute_error,
                self.p999_absolute_error,
            });
        }
    };

    const Accumulator = struct {
        absolute_errors: []f32,
        relative_errors: []f32,
        expected_total_count: usize,
        processed_count: usize = 0,
        nan_or_inf: bool = false,
        max_absolute_error: f32 = 0,
        sum_absolute_error: f64 = 0,
        sum_squared_error: f64 = 0,
        count_close: usize = 0,

        fn init(allocator: std.mem.Allocator, count: usize) !Accumulator {
            const absolute_errors = try allocator.alloc(f32, count);
            errdefer allocator.free(absolute_errors);
            const relative_errors = try allocator.alloc(f32, count);

            @memset(absolute_errors, 0);
            @memset(relative_errors, 0);
            return .{
                .expected_total_count = count,
                .absolute_errors = absolute_errors,
                .relative_errors = relative_errors,
            };
        }

        fn initNoQuantiles(count: usize) Accumulator {
            return .{
                .expected_total_count = count,
                .absolute_errors = &.{},
                .relative_errors = &.{},
            };
        }

        fn deinit(self: *Accumulator, allocator: std.mem.Allocator) void {
            allocator.free(self.absolute_errors);
            allocator.free(self.relative_errors);
        }

        fn cmpFloatSlices(self: *Accumulator, comptime L: type, comptime R: type, left: []const L, right: []const R, opts: CompareOpts) void {
            std.debug.assert(left.len == right.len);
            std.debug.assert(self.processed_count + left.len <= self.absolute_errors.len);

            const start = self.processed_count;
            for (left, right, 0..) |l, r, i| {
                const l_f32 = zml.floats.floatCast(f32, l);
                const r_f32 = zml.floats.floatCast(f32, r);
                if (!std.math.isFinite(l_f32) or !std.math.isFinite(r_f32)) {
                    self.nan_or_inf = true;
                    continue;
                }
                const absolute_error: f32 = @abs(l_f32 - r_f32);
                self.max_absolute_error = @max(self.max_absolute_error, absolute_error);
                self.sum_absolute_error += absolute_error;
                self.sum_squared_error += absolute_error * absolute_error;

                const scale = @max(@abs(l_f32), @abs(r_f32));
                const tolerance = opts.absolute_tolerance + opts.relative_tolerance * scale;
                if (absolute_error <= tolerance) {
                    self.count_close += 1;
                }

                self.absolute_errors[start + i] = absolute_error;
                const denom = @max(opts.epsilon_relative, scale);
                self.relative_errors[start + i] = absolute_error / denom;
            }
            self.processed_count += left.len;
        }

        fn cmpIntSlices(self: *Accumulator, comptime T: type, left: []const T, right: []const T) void {
            std.debug.assert(left.len == right.len);

            for (left, right) |l, r| {
                switch (@typeInfo(T)) {
                    .bool, .int, .float => self.count_close += if (l == r) 1 else 0,
                    .vector => |vec| self.count_close += @popCount(@as(@Int(.unsigned, vec.len), @bitCast(l == r))),
                    else => @panic("cmpIntSlices expect int or vector of int"),
                }
            }
            self.processed_count += left.len;
        }

        fn report(self: *Accumulator) CompareOpts.Report {
            std.debug.assert(self.processed_count == self.expected_total_count);
            if (self.processed_count == 0) {
                return .{
                    .nan_or_inf = false,
                    .max_absolute_error = 0,
                    .mean_absolute_error = std.math.nan(f32),
                    .rmse = std.math.nan(f32),
                    .close_fraction = std.math.nan(f32),
                    .p50_absolute_error = 0,
                    .p90_absolute_error = 0,
                    .p99_absolute_error = 0,
                    .p999_absolute_error = 0,
                };
            }

            std.sort.heap(f32, self.absolute_errors, {}, std.sort.asc(f32));
            std.sort.heap(f32, self.relative_errors, {}, std.sort.asc(f32));

            const q = struct {
                fn q(values: []const f32, frac: f32) f32 {
                    if (values.len == 0) return 0;
                    const idx: usize = @intFromFloat(std.math.round(@as(f32, @floatFromInt(values.len - 1)) * frac));
                    return values[idx];
                }
            }.q;

            const mean_absolute_error = stdx.math.divFloat(f64, self.sum_absolute_error, self.processed_count);
            const rmse = std.math.sqrt(stdx.math.divFloat(f64, self.sum_squared_error, self.processed_count));
            const close_fraction = stdx.math.divFloat(f64, self.count_close, self.processed_count);

            return .{
                .nan_or_inf = self.nan_or_inf,
                .max_absolute_error = self.max_absolute_error,
                .mean_absolute_error = @floatCast(mean_absolute_error),
                .rmse = @floatCast(rmse),
                .close_fraction = @floatCast(close_fraction),
                .p50_absolute_error = q(self.absolute_errors, 0.5),
                .p90_absolute_error = q(self.absolute_errors, 0.9),
                .p99_absolute_error = q(self.absolute_errors, 0.99),
                .p999_absolute_error = q(self.absolute_errors, 0.999),
            };
        }
    };
};

pub fn compareFloats(allocator: std.mem.Allocator, comptime L: type, comptime R: type, left: []const L, right: []const R, opts: CompareOpts) !CompareOpts.Report {
    var acc: CompareOpts.Accumulator = try .init(allocator, left.len);
    defer acc.deinit(allocator);
    acc.cmpFloatSlices(true, L, R, left, right, opts);
    return acc.report();
}

pub fn expectEqualShapes(expected: zml.Shape, actual: zml.Shape) error{TestExpectedEqual}!void {
    if (expected.eqlWithTags(actual)) return;

    std.debug.print("Expected {f}, got {f}", .{ expected, actual });
    return error.TestExpectedEqual;
}

/// `device_count` devices for a loader test: the accelerator the tests run
/// on (`env`, shared and never freed) when it has exactly that many, otherwise
/// a CPU platform with `device_count` devices, freed by `deinit`. Requiring an
/// exact device count keeps `mesh()` cardinalities equal to
/// `platform.replicated_mesh`, which `Compiler.init` always appends. A value:
/// meshes point at `physical`, which lives on the heap.
pub const Devices = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const Platform,
    owned: ?*Platform,
    physical: *Sharding.PhysicalMesh,

    pub fn init(allocator: std.mem.Allocator, io: std.Io, device_count: usize) !Devices {
        const shared = env();
        const owned: ?*Platform = if (shared.target != .cpu and shared.devices.len == device_count)
            null
        else
            Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = @intCast(device_count) } }) catch |err| switch (err) {
                error.Unavailable, error.FileNotFound => return error.SkipZigTest,
                else => return err,
            };
        errdefer if (owned) |platform| platform.deinit(allocator, io);
        const platform: *const Platform = if (owned) |p| p else shared;
        const nodes = try allocator.alloc(Sharding.PhysicalNode, device_count);
        defer allocator.free(nodes);
        for (nodes, platform.devices[0..device_count]) |*node, device| node.* = .device(device);
        const physical = try allocator.create(Sharding.PhysicalMesh);
        errdefer allocator.destroy(physical);
        physical.* = try .fromTree(allocator, platform.target, .axis(.bus, .tree, nodes));
        errdefer physical.deinit(allocator);
        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .owned = owned,
            .physical = physical,
        };
    }

    pub fn deinit(self: *Devices) void {
        self.physical.deinit(self.allocator);
        self.allocator.destroy(self.physical);
        if (self.owned) |platform| platform.deinit(self.allocator, self.io);
        self.* = undefined;
    }

    /// A mesh named `name` whose one axis, `model`, spans the devices.
    pub fn mesh(self: *const Devices, name: []const u8) !Sharding.Mesh {
        return .init(name, self.physical, .mesh(.{ .model = .high_bandwidth }), .parseBindings(.{ .model = .bus }));
    }
};

pub const TensorBytes = struct {
    name: []const u8,
    /// The safetensors dtype name, such as "U16".
    dtype: []const u8,
    dims: []const i64,
    bytes: []const u8,
};

/// Writes `tensors` as the safetensors file `sub_path` of `dir`, in order,
/// and registers them from it.
pub fn writeSafetensors(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub_path: []const u8,
    registry: *zml.safetensors.TensorRegistry,
    tensors: []const TensorBytes,
) !void {
    try writeSafetensorsFile(allocator, io, dir, sub_path, tensors);
    const file = try dir.openFile(io, sub_path, .{});
    defer file.close(io);
    try registry.addFile(io, file, null);
}

/// Writes `tensors` as the safetensors file `sub_path` of `dir`, in order.
pub fn writeSafetensorsFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    sub_path: []const u8,
    tensors: []const TensorBytes,
) !void {
    var header: std.Io.Writer.Allocating = .init(allocator);
    defer header.deinit();
    const writer = &header.writer;
    try writer.writeByte('{');
    var offset: usize = 0;
    for (tensors, 0..) |tensor, index| {
        if (index != 0) try writer.writeByte(',');
        try writer.print("\"{s}\":{{\"dtype\":\"{s}\",\"shape\":[", .{ tensor.name, tensor.dtype });
        for (tensor.dims, 0..) |dim, axis| try writer.print("{s}{d}", .{ if (axis != 0) "," else "", dim });
        try writer.print("],\"data_offsets\":[{d},{d}]}}", .{ offset, offset + tensor.bytes.len });
        offset += tensor.bytes.len;
    }
    try writer.writeByte('}');

    const file = try dir.createFile(io, sub_path, .{});
    defer file.close(io);
    var header_len: [8]u8 = undefined;
    std.mem.writeInt(u64, &header_len, header.written().len, .little);
    try file.writePositionalAll(io, &header_len, 0);
    var position: u64 = header_len.len;
    try file.writePositionalAll(io, header.written(), position);
    position += header.written().len;
    for (tensors) |tensor| {
        try file.writePositionalAll(io, tensor.bytes, position);
        position += tensor.bytes.len;
    }
}

/// Distinct, nonzero bytes for test tensor number `seed`, non-periodic across
/// offsets so shard, stride, and direct-IO block boundaries stay distinguishable.
pub fn pattern(bytes: []u8, seed: u8) void {
    var offset: usize = 0;
    while (offset < bytes.len) {
        const block: u64 = @intCast(offset / 8);
        const word: u64 = std.hash.Wyhash.hash(seed, std.mem.asBytes(&block)) | 0x0101010101010101;
        const chunk = std.mem.asBytes(&word);
        const n = @min(bytes.len - offset, chunk.len);
        @memcpy(bytes[offset..][0..n], chunk[0..n]);
        offset += n;
    }
}

/// A store over a copy of `registry`, for a test that builds several stores
/// over one checkpoint: a store takes its registry's entries.
pub fn storeOf(allocator: std.mem.Allocator, registry: *const zml.safetensors.TensorRegistry, opts: zml.io.TensorStore.Options) !zml.io.TensorStore {
    var copy: zml.safetensors.TensorRegistry = .init(allocator);
    defer copy.deinit();
    for (registry.tensors.values()) |tensor| try copy.registerTensor(tensor);
    return .init(allocator, &copy, opts);
}

/// Loads `model` from `store` with a loader of its own and returns its
/// buffers, which the caller frees with `mem.deinitBufferized`. A recipe
/// for tests: production code creates its loader before building the
/// model, so the loader's set-up runs meanwhile.
pub fn load(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const Platform,
    model: anytype,
    store: *const zml.io.TensorStore,
) !zml.Bufferized(@TypeOf(model.*)) {
    var buffers = try zml.mem.bufferize(allocator, model);
    errdefer zml.mem.deinitBufferized(allocator, &buffers);
    var loader = try zml.io.Loader.init(allocator, io, platform, .{});
    defer loader.deinit();
    try loader.load(model, &buffers, store, .none);
    return buffers;
}

/// Reads every shard of `buffer` back, in its mesh's device order, and
/// checks that it lives in `memory`'s space and holds that device's box of
/// `global`, the whole tensor's row-major bytes (sub-byte elements packed).
/// A buffer without a mesh is replicated on the platform's devices. On
/// CPU/neuron/metal every memory kind is the one memory space, so only
/// CUDA/ROCm/oneAPI tell them apart.
pub fn expectShards(allocator: std.mem.Allocator, io: std.Io, buffer: *const zml.Buffer, global: []const u8, memory: zml.io.TensorStore.Memory) !void {
    const platform = buffer._platform;
    const shape = platform.placedShape(buffer.shape()).packedShape();
    try std.testing.expectEqual(shape.byteSize(), global.len);
    const placement: Sharding.Placement = try .init(&shape);
    const devices = placement.mesh().?.devicesInCanonicalOrder();
    try std.testing.expectEqual(devices.len, buffer._shards.len);
    const shard_bytes = placement.localShape(shape).byteSize();
    const actual = try allocator.alloc(u8, shard_bytes);
    defer allocator.free(actual);
    const expected = try allocator.alloc(u8, shard_bytes);
    defer allocator.free(expected);
    const rank = shape.rank();
    const strides = shape.computeByteStrides();
    var shards = buffer.shards();
    for (devices, 0..) |device, device_index| {
        const shard = shards.next().?;
        try std.testing.expect(shard._pjrt_buffer.memory(platform.pjrt_api) == platform.devices[device.id].memory(memory.space()).?.pjrt_memory);
        try shard.toHost(io, actual);
        // The device's box, one run of the last axis per index of the others.
        const box = placement.slices(device_index, shape);
        const run: usize = if (rank == 0) shape.dtype().sizeOf() else @intCast(box.get(rank - 1).size * strides.get(rank - 1));
        var index: [zml.Shape.MAX_RANK]i64 = @splat(0);
        var cursor: usize = 0;
        while (cursor < expected.len) : (cursor += run) {
            var offset: i64 = 0;
            for (0..rank) |axis| offset += (box.get(axis).start + index[axis]) * strides.get(axis);
            @memcpy(expected[cursor..][0..run], global[@intCast(offset)..][0..run]);
            var axis = rank -| 1;
            while (axis > 0) {
                axis -= 1;
                index[axis] += 1;
                if (index[axis] < box.get(axis).size) break;
                index[axis] = 0;
            }
        }
        try std.testing.expectEqualSlices(u8, expected, actual);
    }
}

/// Test a layer implementation against reference activations stored in a TensorStore.
/// The layer is expected to have a method with the name given by `func`.
/// The reference activations are expected to be stored under the keys:
/// - `{name}.in.0`, `{name}.in.1`, ... for inputs
/// - `{name}.out.0`, `{name}.out.1`, ... for outputs
///
/// The layer weights are expected to be provided in `layer_weights`.
/// The comparison tolerance can be adjusted with `tolerance`.
///
/// The function arguments need to be valid when initialized to undefined, meaning no slices,
/// no unions, no pointers.
pub fn testLayer(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    layer: anytype,
    comptime func: std.meta.DeclEnum(@TypeOf(layer)),
    activation_store: zml.io.TensorStore.View,
    name: []const u8,
    layer_weights: zml.Bufferized(@TypeOf(layer)),
    meshes: []const *const zml.Mesh,
    opts: CompareOpts,
) !void {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const forward = @field(@TypeOf(layer), @tagName(func));
    const ArgsT = stdx.meta.Tail(std.meta.ArgsTuple(@TypeOf(forward)));

    var args: ArgsT = undefined;

    const LocalContext = struct {
        activation_store: zml.io.TensorStore.View,
        index: usize = 0,
    };

    const input_name = try std.fmt.allocPrint(arena.allocator(), "{s}.in", .{name});
    const input_count = meta.count(zml.Tensor, &args);
    const store_input = activation_store.withPrefix(input_name);
    const expected_input_count = store_input.count();
    if (input_count != expected_input_count) {
        log.warn("Reference models uses {d} inputs, but implementation uses {d}", .{ expected_input_count, input_count });
    }

    var ctx = LocalContext{ .activation_store = store_input };
    try meta.visit(struct {
        fn cb(ctx_: *LocalContext, tensor: *zml.Tensor) !void {
            var buffer: [256]u8 = undefined;
            const subkey = std.fmt.bufPrint(&buffer, "{d}", .{ctx_.index}) catch unreachable;

            tensor.* = ctx_.activation_store.createReplicatedTensor(subkey, null);
            ctx_.index += 1;
        }
    }.cb, &ctx, &args);

    const exe = try platform.compile(allocator, io, layer, func, args, .{ .meshes = if (meshes.len != 0) meshes else &.{} });
    defer exe.deinit();

    const output_name = try std.fmt.allocPrint(arena.allocator(), "{s}.out", .{name});
    const output_count = exe.output_shapes.len;
    const store_output = activation_store.withPrefix(output_name);
    const expected_output_count = store_output.count();
    if (output_count != expected_output_count) {
        log.warn("Reference models produces {d} outputs, but implementation produces {d}", .{ expected_output_count, output_count });
    }

    var exe_args = try exe.args(allocator);
    defer exe_args.deinit(allocator);

    var exe_results = try exe.results(allocator);
    defer exe_results.deinit(allocator);

    var args_buffers = try load(allocator, io, platform, &args, activation_store.store());
    defer zml.mem.deinitBufferized(allocator, &args_buffers);

    exe_args.set(.{ layer_weights, args_buffers });

    var results = try allocator.alloc(zml.Buffer, output_count);
    defer allocator.free(results);

    try exe.call(io, exe_args, &exe_results, .{ .wait = true });
    exe_results.fill(.{results});
    defer for (results) |*result| result.deinit();

    var failed: bool = false;
    for (0..output_count) |i| {
        const expected_slice = s: {
            var buffer: [256]u8 = undefined;
            const subkey = try std.fmt.bufPrint(&buffer, "{d}", .{i});
            const tensor = store_output.get(subkey) orelse return error.TensorNotFound;
            const expected_slice: zml.Slice = try .alloc(allocator, tensor.shape);
            errdefer expected_slice.free(allocator);
            try tensor.read(io, expected_slice.data());
            break :s expected_slice;
        };
        defer expected_slice.free(allocator);

        const output_slice = try results[i].toSliceAlloc(allocator, io);
        defer output_slice.free(allocator);

        zml.testing.expectClose(io, expected_slice, output_slice, opts) catch |err| switch (err) {
            error.TestUnexpectedResult => {
                const stderr = std.debug.lockStderr(&.{});
                defer std.debug.unlockStderr();
                const w = &stderr.file_writer.interface;
                try w.print("{s}.{d} doesn't match !\n", .{ output_name, i });
                failed = true;
                continue;
            },
            else => return err,
        };
    }

    if (failed) {
        log.info("❌ check failed for {s} ! (absolute tolerance: {e} - relative tolerance: {e} - minimum_close_fraction: {d:0>3})", .{ name, opts.absolute_tolerance, opts.relative_tolerance, opts.minimum_close_fraction });
        return error.TestUnexpectedResult;
    } else {
        log.info("✅ all good for {s} ! (absolute tolerance: {e} - relative tolerance: {e} - minimum_close_fraction: {d:0>3})", .{ name, opts.absolute_tolerance, opts.relative_tolerance, opts.minimum_close_fraction });
    }
}

test testLayer {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = env();

    const Scale = struct {
        weight: zml.Tensor,

        pub fn forward(self: @This(), x: zml.Tensor) zml.Tensor {
            return x.mul(self.weight);
        }
    };
    const weight = [_]f32{ 2, -1, 0.5, 3 };
    const input = [_]f32{ 1, 2, 3, 4 };
    const output = [_]f32{ 2, -2, 1.5, 12 };
    const wrong_output = [_]f32{ 2, -2, 1.5, 99 };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: zml.safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try writeSafetensors(allocator, io, tmp.dir, "layer.safetensors", &registry, &.{
        .{ .name = "scale.weight", .dtype = "F32", .dims = &.{4}, .bytes = std.mem.sliceAsBytes(&weight) },
        .{ .name = "x.in.0", .dtype = "F32", .dims = &.{4}, .bytes = std.mem.sliceAsBytes(&input) },
        .{ .name = "x.out.0", .dtype = "F32", .dims = &.{4}, .bytes = std.mem.sliceAsBytes(&output) },
        .{ .name = "bad.in.0", .dtype = "F32", .dims = &.{4}, .bytes = std.mem.sliceAsBytes(&input) },
        .{ .name = "bad.out.0", .dtype = "F32", .dims = &.{4}, .bytes = std.mem.sliceAsBytes(&wrong_output) },
    });
    var store: zml.io.TensorStore = .init(allocator, &registry, .{});
    defer store.deinit();

    const layer: Scale = .{ .weight = store.view().withPrefix("scale").createReplicatedTensor("weight", null) };
    var layer_weights = try load(allocator, io, platform, &layer, &store);
    defer zml.mem.deinitBufferized(allocator, &layer_weights);
    try testLayer(allocator, io, platform, layer, .forward, store.view(), "x", layer_weights, &.{}, .{});
    try std.testing.expectError(error.TestUnexpectedResult, testLayer(allocator, io, platform, layer, .forward, store.view(), "bad", layer_weights, &.{}, .{}));
}

fn center(slice: anytype, i: usize) @TypeOf(slice) {
    const c = 20;
    const start = if (i < c) 0 else i - c;
    const end = @min(start + 2 * c, slice.len);
    return slice[start..end];
}

pub inline fn expectEqual(expected: anytype, actual: @TypeOf(expected)) !void {
    return std.testing.expectEqual(expected, actual);
}

test load {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: zml.safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    var bytes: [8]u8 = undefined;
    pattern(&bytes, 1);
    try writeSafetensors(allocator, io, tmp.dir, "weights.safetensors", &registry, &.{
        .{ .name = "weight", .dtype = "U8", .dims = &.{8}, .bytes = &bytes },
    });
    var store = try storeOf(allocator, &registry, .{});
    defer store.deinit();
    // The store took a copy: the registry still holds its entries.
    try std.testing.expectEqual(1, registry.tensors.count());

    const Model = struct { weight: zml.Tensor };
    const model: Model = .{ .weight = store.view().createReplicatedTensor("weight", null) };
    var buffers = try load(allocator, io, env(), &model, &store);
    defer zml.mem.deinitBufferized(allocator, &buffers);
    try expectShards(allocator, io, &buffers.weight, &bytes, .default);
}

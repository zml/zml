const std = @import("std");

const func = @import("mlir/dialects/func");
const mlir = @import("mlir");
const stablehlo = @import("mlir/dialects/stablehlo");
const stdx = @import("stdx");
const tcl_builder = @import("dsl/tcl/builder");
pub const Builder = tcl_builder.Builder;
pub const TensorOperation = tcl_builder.TensorOperation;
pub const Value = tcl_builder.Value;
pub const Axis = tcl_builder.Axis;
pub const Expr = tcl_builder.Expr;
pub const Dram = tcl_builder.Dram;
pub const Context = tcl_builder.Context;
pub const DType = tcl_builder.DType;
pub const VeOp = tcl_builder.VeOp;
pub const ReduceMode = tcl_builder.ReduceMode;
pub const Predicate = tcl_builder.Predicate;
pub const Tactic = tcl_builder.Tactic;
pub const CollectiveReduceOp = tcl_builder.CollectiveReduceOp;
pub const DmaEngine = tcl_builder.DmaEngine;
pub const PartialSumPolicy = tcl_builder.PartialSumPolicy;
pub const FinishError = tcl_builder.FinishError;

const DataType = @import("../../dtype.zig").DataType;
const ops = @import("../../ops.zig");
const Shape = @import("../../shape.zig").Shape;
const Tensor = @import("../../tensor.zig").Tensor;

test {
    _ = @import("test.zig");
}

const SpinLock = struct {
    locked: std.atomic.Value(bool) = .init(false),

    fn lock(self: *SpinLock) void {
        while (self.locked.cmpxchgWeak(false, true, .acquire, .monotonic) != null) {
            std.atomic.spinLoopHint();
        }
    }

    fn unlock(self: *SpinLock) void {
        self.locked.store(false, .release);
    }
};

var tcl_registry_lock: SpinLock = .{};
var tcl_global_registry: ?*mlir.DialectRegistry = null;

fn sharedRegistry() std.mem.Allocator.Error!*mlir.DialectRegistry {
    tcl_registry_lock.lock();
    defer tcl_registry_lock.unlock();

    if (tcl_global_registry == null) {
        mlir.registerPasses("Transforms");

        const registry = try mlir.DialectRegistry.init();
        tcl_builder.registerDialects(registry);
        func.registerExtensions(registry);
        tcl_global_registry = registry;
    }

    return tcl_global_registry.?;
}

/// Build a struct type with one field per name, all of type `FieldT`.
fn StructOf(comptime names: []const [:0]const u8, comptime FieldT: type) type {
    var name_slices: [names.len][]const u8 = undefined;
    for (names, 0..) |n, i| name_slices[i] = n;
    return @Struct(.auto, null, &name_slices, &@splat(FieldT), &@splat(.{}));
}

pub fn newContext() std.mem.Allocator.Error!*mlir.Context {
    const registry = try sharedRegistry();
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();
    return ctx;
}

pub fn from(dt: DataType) DType {
    return switch (dt) {
        .bool => .bool,
        .i4 => .i4,
        .i8 => .i8,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .u8 => .u8,
        .u16 => .u16,
        .u32 => .u32,
        .u64 => .u64,
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        .f64 => .f64,
        .f4e2m1 => .f4_e2,
        .f8e4m3fn => .f8_e4,
        .f8e5m2 => .f8_e5,
        .f8e8m0 => .f8_e8m0,
        else => std.debug.panic("zml.kernel.tcl.from: dtype {s} has no TCL equivalent", .{@tagName(dt)}),
    };
}

fn hashValue(hasher: *std.hash.Wyhash, val: anytype) void {
    const T = @TypeOf(val);
    switch (@typeInfo(T)) {
        .void => {},
        .bool => hasher.update(&.{@intFromBool(val)}),
        .int => |info| {
            const U = @Int(.unsigned, @max(8, ((info.bits + 7) / 8) * 8));
            const bits: U = @bitCast(@as(@Int(info.signedness, @bitSizeOf(U)), val));
            hasher.update(std.mem.asBytes(&bits));
        },
        .float => |info| {
            const U = @Int(.unsigned, info.bits);
            const bits: U = @bitCast(val);
            hasher.update(std.mem.asBytes(&bits));
        },
        .@"enum" => hashValue(hasher, @backingInt(val)),
        .optional => {
            if (val) |v| {
                hasher.update(&.{1});
                hashValue(hasher, v);
            } else {
                hasher.update(&.{0});
            }
        },
        .array => {
            for (val) |elem| hashValue(hasher, elem);
        },
        .@"struct" => |info| {
            inline for (info.field_names, info.field_attrs) |field_name, field_attr| {
                if (!field_attr.@"comptime") hashValue(hasher, @field(val, field_name));
            }
        },
        .@"union" => |info| {
            if (info.tag_type == null) @compileError("zml.kernel.tcl: untagged union not supported in kernel Config: " ++ @typeName(T));
            const tag = std.meta.activeTag(val);
            hashValue(hasher, tag);
            switch (val) {
                inline else => |payload| hashValue(hasher, payload),
            }
        },
        .pointer => |info| switch (info.size) {
            .slice => {
                hashValue(hasher, val.len);
                for (val) |elem| hashValue(hasher, elem);
            },
            .one => hashValue(hasher, val.*),
            else => @compileError("zml.kernel.tcl: unsupported pointer type in kernel Config: " ++ @typeName(T)),
        },
        else => @compileError("zml.kernel.tcl: unsupported type in kernel Config: " ++ @typeName(T)),
    }
}

fn eqlValue(a: anytype, b: @TypeOf(a)) bool {
    const T = @TypeOf(a);
    return switch (@typeInfo(T)) {
        .void => true,
        .bool, .int, .@"enum" => a == b,
        .float => |info| blk: {
            const U = @Int(.unsigned, info.bits);
            break :blk @as(U, @bitCast(a)) == @as(U, @bitCast(b));
        },
        .optional => if (a) |va| (if (b) |vb| eqlValue(va, vb) else false) else b == null,
        .array => blk: {
            for (a, b) |ea, eb| if (!eqlValue(ea, eb)) break :blk false;
            break :blk true;
        },
        .@"struct" => |info| blk: {
            inline for (info.field_names, info.field_attrs) |field_name, field_attr| {
                if (!field_attr.@"comptime" and !eqlValue(@field(a, field_name), @field(b, field_name))) break :blk false;
            }
            break :blk true;
        },
        .@"union" => |info| blk: {
            if (info.tag_type == null) @compileError("zml.kernel.tcl: untagged union not supported in kernel Config: " ++ @typeName(T));
            const tag_a = std.meta.activeTag(a);
            if (tag_a != std.meta.activeTag(b)) break :blk false;
            switch (a) {
                inline else => |pa, tag| break :blk eqlValue(pa, @field(b, @tagName(tag))),
            }
        },
        .pointer => |info| switch (info.size) {
            .slice => blk: {
                if (a.len != b.len) break :blk false;
                for (a, b) |ea, eb| if (!eqlValue(ea, eb)) break :blk false;
                break :blk true;
            },
            .one => eqlValue(a.*, b.*),
            else => @compileError("zml.kernel.tcl: unsupported pointer type in kernel Config: " ++ @typeName(T)),
        },
        else => @compileError("zml.kernel.tcl: unsupported type in kernel Config: " ++ @typeName(T)),
    };
}

fn cloneValue(allocator: std.mem.Allocator, val: anytype) std.mem.Allocator.Error!@TypeOf(val) {
    const T = @TypeOf(val);
    return switch (@typeInfo(T)) {
        .void, .bool, .int, .float, .@"enum" => val,
        .optional => if (val) |v| try cloneValue(allocator, v) else null,
        .array => blk: {
            var out: T = undefined;
            for (&out, val) |*dst, src| dst.* = try cloneValue(allocator, src);
            break :blk out;
        },
        .@"struct" => |info| blk: {
            var out: T = undefined;
            inline for (info.field_names, info.field_attrs) |field_name, field_attr| {
                if (!field_attr.@"comptime") @field(out, field_name) = try cloneValue(allocator, @field(val, field_name));
            }
            break :blk out;
        },
        .@"union" => switch (val) {
            inline else => |payload, tag| @unionInit(T, @tagName(tag), try cloneValue(allocator, payload)),
        },
        .pointer => |info| switch (info.size) {
            .slice => blk: {
                const copy = if (info.sentinel()) |s|
                    try allocator.allocSentinel(info.child, val.len, s)
                else
                    try allocator.alloc(info.child, val.len);
                for (copy, val) |*dst, src| dst.* = try cloneValue(allocator, src);
                break :blk copy;
            },
            .one => blk: {
                const copy = try allocator.create(info.child);
                copy.* = try cloneValue(allocator, val.*);
                break :blk copy;
            },
            else => @compileError("zml.kernel.tcl: unsupported pointer type in kernel Config: " ++ @typeName(T)),
        },
        else => @compileError("zml.kernel.tcl: unsupported type in kernel Config: " ++ @typeName(T)),
    };
}

fn Spec(comptime Config: type) type {
    return struct {
        name: [:0]const u8,
        inputs: []const [:0]const u8,
        outputs: []const [:0]const u8,
        run: *const fn (*Builder, Config) FinishError!void,
    };
}

/// A TCL function compiled by the Furiosa plugin as one native unit:
/// `declareArgs` declares the inputs in order, `ret` the outputs.
pub fn Kernel(
    comptime ConfigT: type,
    comptime spec: Spec(ConfigT),
) type {
    return struct {
        pub const name: [:0]const u8 = spec.name;
        pub const Config = ConfigT;
        pub const Inputs = StructOf(spec.inputs, Tensor);
        pub const Outputs = StructOf(spec.outputs, Shape);
        pub const Results = StructOf(spec.outputs, Tensor);

        pub const CallOpts = struct {
            cfg: ConfigT,
        };

        const ArgSpec = struct {
            dtype: DType,
            axes: []const i64,
            shards: i64,
        };

        const CachedBuild = struct {
            key_hash: u64,
            cfg: ConfigT,
            ir: [:0]const u8,
            inputs: [spec.inputs.len]ArgSpec,
            outputs: [spec.outputs.len]ArgSpec,
            updated: [spec.outputs.len]?usize,
        };

        const cache = struct {
            var lock: SpinLock = .{};
            var arena: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
            var entries: std.ArrayList(*const CachedBuild) = .empty;
        };

        fn dupeZ(allocator: std.mem.Allocator, s: []const u8) std.mem.Allocator.Error![:0]u8 {
            const copy = try allocator.allocSentinel(u8, s.len, 0);
            @memcpy(copy, s);
            return copy;
        }

        pub fn emit(allocator: std.mem.Allocator, cfg: ConfigT) ![:0]const u8 {
            const built = try getOrBuild(cfg);
            return dupeZ(allocator, built.ir);
        }

        fn hashConfig(cfg: ConfigT) u64 {
            var hasher = std.hash.Wyhash.init(0);
            hashValue(&hasher, cfg);
            return hasher.final();
        }

        fn captureSpec(allocator: std.mem.Allocator, t: tcl_builder.Tensor) !ArgSpec {
            const axes = try allocator.alloc(i64, t.axes.len);
            for (axes, t.axes) |*dst, a| dst.* = a.size;
            return .{ .dtype = t.dtype, .axes = axes, .shards = t.shards };
        }

        fn getOrBuild(cfg: ConfigT) !*const CachedBuild {
            const key_hash = hashConfig(cfg);
            {
                cache.lock.lock();
                defer cache.lock.unlock();
                for (cache.entries.items) |entry| {
                    if (entry.key_hash == key_hash and eqlValue(entry.cfg, cfg)) return entry;
                }
            }

            // Build outside the lock so concurrent callers do not spin across MLIR construction.
            var scratch: std.heap.ArenaAllocator = .init(std.heap.page_allocator);
            defer scratch.deinit();
            const tmp = scratch.allocator();

            const ctx = try newContext();
            defer ctx.deinit();

            var b = try Builder.open(tmp, ctx, name);
            defer b.deinit();
            try spec.run(&b, cfg);

            const results = b.results orelse std.debug.panic("zml.kernel.tcl.Kernel({s}): run did not call ret", .{name});
            if (b.args.len != spec.inputs.len or results.len != spec.outputs.len) {
                std.debug.panic("zml.kernel.tcl.Kernel({s}): {d} arguments and {d} results for {d} inputs and {d} outputs", .{ name, b.args.len, results.len, spec.inputs.len, spec.outputs.len });
            }

            var updated: [spec.outputs.len]?usize = undefined;
            for (&updated, results) |*dst, r| dst.* = b.updatedArgument(r);
            const ir = try b.finish();

            cache.lock.lock();
            defer cache.lock.unlock();
            for (cache.entries.items) |entry| {
                if (entry.key_hash == key_hash and eqlValue(entry.cfg, cfg)) return entry;
            }

            const persist = cache.arena.allocator();
            const entry = try persist.create(CachedBuild);
            var in_specs: [spec.inputs.len]ArgSpec = undefined;
            for (&in_specs, b.args) |*dst, arg| dst.* = try captureSpec(persist, arg);
            var out_specs: [spec.outputs.len]ArgSpec = undefined;
            for (&out_specs, results) |*dst, res| dst.* = try captureSpec(persist, res);

            entry.* = .{
                .key_hash = key_hash,
                .cfg = try cloneValue(persist, cfg),
                .ir = try dupeZ(persist, ir),
                .inputs = in_specs,
                .outputs = out_specs,
                .updated = updated,
            };
            try cache.entries.append(persist, entry);
            return entry;
        }

        fn check(t: ArgSpec, s: Shape, field: []const u8) void {
            var same = from(s.dtype()) == t.dtype;
            if (t.shards > 1) {
                // A partition holds one chip's share of a chip-split DRAM tensor.
                var n: i64 = 1;
                for (t.axes) |a| n *= a;
                same = same and n == @as(i64, @intCast(s.count())) * t.shards;
            } else {
                same = same and s.rank() == t.axes.len;
                if (same) for (t.axes, 0..) |a, i| {
                    same = same and a == s.dim(i);
                };
            }

            if (!same) std.debug.panic("zml.kernel.tcl.Kernel({s}): {s} is {f}, the TCL function has {s} over {d} axes", .{ name, field, s, @tagName(t.dtype), t.axes.len });
        }

        pub fn call(inputs: Inputs, outputs: Outputs, opts: CallOpts) Results {
            var inputs_arr: [spec.inputs.len]Tensor = undefined;
            var input_shapes: [spec.inputs.len]Shape = undefined;
            inline for (spec.inputs, 0..) |fname, i| {
                inputs_arr[i] = @field(inputs, fname);
                input_shapes[i] = inputs_arr[i].shape();
            }

            var outputs_arr: [spec.outputs.len]Shape = undefined;
            inline for (spec.outputs, 0..) |fname, i| outputs_arr[i] = @field(outputs, fname);

            const built = getOrBuild(opts.cfg) catch |err|
                std.debug.panic("zml.kernel.tcl.Kernel({s}).call: emit failed: {}", .{ name, err });

            for (built.inputs, input_shapes, spec.inputs) |t, s, n| check(t, s, n);
            for (built.outputs, outputs_arr, spec.outputs) |t, s, n| check(t, s, n);

            var aliases: stdx.BoundedArray(stablehlo.CustomCallOpts.OutputOperandAlias, spec.outputs.len) = .empty;
            for (built.updated, 0..) |input, output| if (input) |i| aliases.appendAssumeCapacity(.{
                .output_index = @intCast(output),
                .operand_index = @intCast(i),
            });
            const tensor_results = ops.tcl(inputs_arr, outputs_arr, .{ .ir = built.ir, .output_operand_aliases = aliases.constSlice() });
            var results: Results = undefined;
            inline for (spec.outputs, 0..) |fname, i| {
                @field(results, fname) = tensor_results[i];
            }

            return results;
        }
    };
}

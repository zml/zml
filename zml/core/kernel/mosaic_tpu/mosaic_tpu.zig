const std = @import("std");

const func = @import("mlir/dialects/func");
const mlir = @import("mlir");
const mosaic_tpu_builder = @import("dsl/mosaic_tpu/builder");
const Builder = mosaic_tpu_builder.Builder;
const DType = mosaic_tpu_builder.DType;
const FinishError = mosaic_tpu_builder.FinishError;
const mosaic_tpu_dialect = @import("mlir/dialects/mosaic_tpu");
const stablehlo = @import("mlir/dialects/stablehlo");
const stdx = @import("stdx");

const Compiler = @import("../../Compiler.zig");
const DataType = @import("../../dtype.zig").DataType;
const mlirx = @import("../../mlirx.zig");
const ops = @import("../../ops.zig");
const platform_ = @import("../../platform.zig");
const Shape = @import("../../shape.zig").Shape;
const Tensor = @import("../../tensor.zig").Tensor;

/// Build a struct type with one field per name, all of type `FieldT`.
fn StructOf(comptime names: []const [:0]const u8, comptime FieldT: type) type {
    var name_slices: [names.len][]const u8 = undefined;
    for (names, 0..) |n, i| name_slices[i] = n;
    return @Struct(.auto, null, &name_slices, &@splat(FieldT), &@splat(.{}));
}

fn makeKernelContext(comptime registerDialects: fn (*mlir.DialectRegistry) void) std.mem.Allocator.Error!*mlir.Context {
    mlir.registerPasses("Transforms");

    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();

    registerDialects(registry);

    func.registerExtensions(registry);

    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();

    return ctx;
}

fn resolveOutputOperandAliases(
    aliases_opt: anytype,
    operand_offset: i64,
) stdx.BoundedArray(stablehlo.CustomCallOpts.OutputOperandAlias, stablehlo.CustomCallOpts.MAX_RESULTS) {
    var out: stdx.BoundedArray(stablehlo.CustomCallOpts.OutputOperandAlias, stablehlo.CustomCallOpts.MAX_RESULTS) = .empty;

    if (aliases_opt) |a| {
        inline for (@typeInfo(@TypeOf(a)).@"struct".field_names, 0..) |field_name, output_index| {
            if (@field(a, field_name)) |operand| out.appendAssumeCapacity(.{
                .output_index = @intCast(output_index),
                .operand_index = @as(i64, @intCast(@backingInt(operand))) + operand_offset,
            });
        }
    }

    return out;
}

pub fn newContext() std.mem.Allocator.Error!*mlir.Context {
    return makeKernelContext(mosaic_tpu_builder.registerDialects);
}

pub fn from(dt: DataType) DType {
    return switch (dt) {
        .bool => .i1,
        .i2, .u2 => .i2,
        .i4, .u4 => .i4,
        .i8, .u8 => .i8,
        .i16, .u16 => .i16,
        .i32, .u32 => .i32,
        .i64, .u64 => .i64,
        .f4e2m1 => .f4e2m1,
        .f8e4m3fn => .f8e4m3fn,
        .f8e5m2 => .f8e5m2,
        .f8e8m0 => .f8e8m0,
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        .f64 => .f64,
        else => std.debug.panic("zml.kernel.mosaic_tpu.from: dtype {s} has no Mosaic-TPU equivalent", .{@tagName(dt)}),
    };
}

pub fn toDataType(dt: DType) DataType {
    return switch (dt) {
        .i1 => .bool,
        .i2 => .i2,
        .i4 => .i4,
        .i8 => .i8,
        .i16 => .i16,
        .i32 => .i32,
        .i64 => .i64,
        .f4e2m1 => .f4e2m1,
        .f8e4m3fn => .f8e4m3fn,
        .f8e5m2 => .f8e5m2,
        .f8e8m0 => .f8e8m0,
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        .f64 => .f64,
    };
}

/// Maps a TPU `ComputeCapability` to the plain TensorCore geometry expected by `dsl/mosaic_tpu.Builder`.
pub fn targetGeometry(capability: platform_.tpu.ComputeCapability) mosaic_tpu_builder.Target {
    return .{
        .num_lanes = capability.numLanes(),
        .num_sublanes = capability.numSublanes(),
        .mxu_column_size = capability.mxuColumnSize(),
        .num_mxus = capability.numMxus(),
        .num_accumulators = if (capability.numAccumulators()) |n| @intCast(n) else null,
    };
}

/// Estimate compact VMEM storage for 8-, 16-, and 32-bit scalar buffers,
/// including padding in the two tiled axes.
pub fn vmemBufferBytes(capability: platform_.tpu.ComputeCapability, rows: u64, cols: u64, dtype: DataType) u64 {
    const bits = dtype.bitSizeOf();
    std.debug.assert(bits == 8 or bits == 16 or bits == 32);

    var rowTile: u64 = @divExact(32, bits);

    if (capability.generation() < 4) rowTile *= 2;

    while (rowTile < @min(rows, capability.sublaneTiling(dtype))) rowTile *= 2;

    const rowAlignment = std.mem.Alignment.fromByteUnits(@intCast(rowTile));
    const laneAlignment = std.mem.Alignment.fromByteUnits(capability.numLanes());

    const paddedRows: u64 = rowAlignment.forward(@intCast(rows));
    const paddedCols: u64 = laneAlignment.forward(@intCast(cols));

    return paddedRows * paddedCols * dtype.sizeOf();
}

test "compact VMEM padding follows TensorCore vector layout" {
    try std.testing.expectEqual(24 * 128 * 4, vmemBufferBytes(.v7x, 17, 128, .f32));
    try std.testing.expectEqual(32 * 128 * 4, vmemBufferBytes(.v8t, 17, 128, .f32));
    try std.testing.expectEqual(32 * 128 * 2, vmemBufferBytes(.v7x, 17, 128, .bf16));
    try std.testing.expectEqual(128 * 4, vmemBufferBytes(.v7x, 1, 1, .f32));
    try std.testing.expectEqual(2 * 128 * 4, vmemBufferBytes(.v3, 1, 1, .f32));
}

pub const serde_version = mosaic_tpu_dialect.SERDE_VERSION;

fn Spec(comptime Config: type) type {
    return struct {
        name: [:0]const u8,
        target_serde_version: ?i32 = null,
        inputs: []const [:0]const u8,
        outputs: []const [:0]const u8,
        run: *const fn (*Builder, Config) FinishError!void,
    };
}

pub const DeviceType = enum {
    tc,
    sparsecore,
};

pub const Tiling = enum {
    compact,
    sparse_core,

    fn asWireString(self: Tiling) []const u8 {
        return switch (self) {
            .compact => "TILING_COMPACT",
            .sparse_core => "TILING_SPARSE_CORE",
        };
    }
};

pub const MemorySpace = enum(i64) {
    hbm = 0,
    vmem = 1,
    smem = 4,
};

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

        pub const CallExtras = struct {
            vmem_limit_bytes: ?i64 = null,
            disable_bounds_checks: ?bool = null,
            disable_semaphore_checks: ?bool = null,
            needs_layout_passes: bool = true,
            has_communication: ?bool = null,
            device_type: ?DeviceType = null,
            /// SparseCore operand tiling, `.compact` when unset; requires `device_type = .sparsecore`.
            tiling: ?Tiling = null,
            /// Empty, or one entry per input; `null` leaves that input unannotated.
            input_memory_spaces: []const ?MemorySpace = &.{},
            /// Empty, or one entry per output.
            output_memory_spaces: []const ?MemorySpace = &.{},
            /// Empty, or one entry per input. Not combinable with `dynamic_grid_bounds`.
            allow_input_fusion: []const bool = &.{},
            additional_attributes: []const mlir.NamedAttribute = &.{},
            output_operand_aliases: ?ops.CustomCallOutputOperandAliases(Inputs, Outputs) = null,
            dynamic_grid_bounds: []const Tensor = &.{},
        };

        pub const CallOpts = struct {
            cfg: ConfigT,
            extras: CallExtras = .{},
        };

        pub fn emit(allocator: std.mem.Allocator, cfg: ConfigT) ![:0]const u8 {
            return emitForTarget(allocator, cfg, .{});
        }

        pub fn emitForTarget(allocator: std.mem.Allocator, cfg: ConfigT, target: mosaic_tpu_builder.Target) ![:0]const u8 {
            const ctx = try newContext();
            defer ctx.deinit();

            var b = try mosaic_tpu_builder.Builder.openForTarget(allocator, ctx, name, target);
            defer b.deinit();

            try spec.run(&b, cfg);

            return b.finishOpts(&.{}, .{ .canonicalize = true });
        }

        /// XLA attributes that identify this kernel in TPU profiler traces.
        pub fn profilingAttributes() [2]mlir.NamedAttribute {
            const ctx = Compiler.current().mlir_ctx;
            return .{
                .named(ctx, "kernel_name", .string(ctx, name)),
                .named(ctx, "mhlo.frontend_attributes", .dict(ctx, &.{
                    .named(ctx, "kernel_metadata", .string(ctx, "{}")),
                })),
            };
        }

        pub fn call(inputs: Inputs, outputs: Outputs, opts: CallOpts) Results {
            const cur = Compiler.current();
            const extras = opts.extras;
            checkOperandCount(name, "input_memory_spaces", extras.input_memory_spaces.len, spec.inputs.len);
            checkOperandCount(name, "output_memory_spaces", extras.output_memory_spaces.len, spec.outputs.len);
            checkOperandCount(name, "allow_input_fusion", extras.allow_input_fusion.len, spec.inputs.len);
            stdx.debug.assert(extras.allow_input_fusion.len == 0 or extras.dynamic_grid_bounds.len == 0, "zml.kernel.mosaic_tpu.Kernel({s}).call: allow_input_fusion does not cover dynamic_grid_bounds", .{name});
            stdx.debug.assert(extras.tiling == null or extras.device_type == .sparsecore, "zml.kernel.mosaic_tpu.Kernel({s}).call: tiling needs device_type = .sparsecore", .{name});

            const target: mosaic_tpu_builder.Target = if (cur.platform.target == .tpu) blk: {
                const cap = platform_.tpu.computeCapability(cur.platform);
                if (extras.vmem_limit_bytes) |limit| {
                    stdx.debug.assert(
                        limit <= @as(i64, @intCast(cap.vmemCapacityBytes())),
                        "zml.kernel.mosaic_tpu.Kernel({s}).call: vmem_limit_bytes {} exceeds {s} VMEM capacity {}",
                        .{ name, limit, @tagName(cap), cap.vmemCapacityBytes() },
                    );
                }
                break :blk targetGeometry(cap);
            } else .{};
            const serde_pipeline: [:0]const u8 = if (spec.target_serde_version) |version|
                std.fmt.comptimePrint("mosaic-serde{{serialize=true target-version={d}}}", .{version})
            else
                default_serde_pipeline;

            const b64 = blk_body: {
                var key_buf: std.ArrayList(u8) = .empty;
                defer key_buf.deinit(cur.allocator);
                appendCacheKey(&key_buf, cur.allocator, @intFromPtr(spec.run)) catch @panic("OOM");
                appendCacheKey(&key_buf, cur.allocator, name) catch @panic("OOM");
                appendCacheKey(&key_buf, cur.allocator, serde_pipeline) catch @panic("OOM");
                appendCacheKey(&key_buf, cur.allocator, target) catch @panic("OOM");
                appendCacheKey(&key_buf, cur.allocator, opts.cfg) catch @panic("OOM");

                if (cur.mosaic_tpu_body_cache.get(key_buf.items)) |cached| {
                    break :blk_body cached;
                }

                const ir = emitForTarget(cur.allocator, opts.cfg, target) catch |err|
                    std.debug.panic("zml.kernel.mosaic_tpu.Kernel({s}).call: emit failed: {}", .{ name, err });
                defer cur.allocator.free(ir);

                const arena_alloc = cur.arena.allocator();
                const serialized = serializeIrBase64(arena_alloc, ir, serde_pipeline) catch |err|
                    std.debug.panic("zml.kernel.mosaic_tpu.Kernel({s}).call: serialize failed: {}", .{ name, err });
                const owned_key = arena_alloc.dupe(u8, key_buf.items) catch @panic("OOM");
                cur.mosaic_tpu_body_cache.put(arena_alloc, owned_key, serialized) catch @panic("OOM");
                break :blk_body serialized;
            };

            const backend_config = buildBackendConfig(cur.allocator, b64, spec.outputs.len > 1, extras) catch |err|
                std.debug.panic("zml.kernel.mosaic_tpu.Kernel({s}).call: backend_config build failed: {}", .{ name, err });
            defer cur.allocator.free(backend_config);

            var values: [spec.inputs.len]*const mlir.Value = undefined;
            inline for (spec.inputs, 0..) |fname, i| values[i] = @field(inputs, fname).value();

            var res_types: [spec.outputs.len]*const mlir.Type = undefined;
            inline for (&res_types, spec.outputs) |*r, fname| {
                r.* = mlirx.Type.rankedTensor(cur.mlir_ctx, @field(outputs, fname));
            }

            const aliases = resolveOutputOperandAliases(extras.output_operand_aliases, @intCast(extras.dynamic_grid_bounds.len));

            const op = callTpuCustomCall(.{
                .inputs = &values,
                .result_types = &res_types,
                .backend_config = backend_config,
                .aliases = aliases.constSlice(),
                .dynamic_grid_bounds = extras.dynamic_grid_bounds,
                .additional_attributes = extras.additional_attributes,
            });

            var results: Results = undefined;
            inline for (spec.outputs, 0..) |fname, i| {
                const out = @field(outputs, fname);
                @field(results, fname) = Tensor._result(out, op.result(i));
            }
            return results;
        }
    };
}

const InputMemorySpaceColor = struct {
    operand_index: i64,
    color: i64,
};

const OutputMemorySpaceColor = struct {
    color: i64,
    shape_index: ?[]const i64 = null,
};

const SparseCoreConfig = struct {
    tiling: []const u8,
};

const CustomCallConfig = struct {
    body: []const u8,
    has_communication: ?bool = null,
    serialization_format: i64 = 1,
    needs_layout_passes: bool = true,
    shape_invariant_numerics: bool = false,
    input_memory_space_colors: ?[]const InputMemorySpaceColor = null,
    output_memory_space_colors: ?[]const OutputMemorySpaceColor = null,
    allow_input_fusion: ?[]const bool = null,
    disable_bounds_checks: ?bool = null,
    disable_semaphore_checks: ?bool = null,
};

const ScopedMemoryConfig = struct {
    memory_space: i64 = 1,
    offset: i64 = 0,
    size: i64,
};

const BackendConfig = struct {
    custom_call_config: CustomCallConfig,
    sparse_core_config: ?SparseCoreConfig = null,
    device_type: ?[]const u8 = null,
    scoped_memory_configs: ?[]const ScopedMemoryConfig = null,
};

const default_serde_pipeline = "mosaic-serde{serialize=true}";

fn checkOperandCount(kernel_name: []const u8, option: []const u8, len: usize, expected: usize) void {
    stdx.debug.assert(len == 0 or len == expected, "zml.kernel.mosaic_tpu.Kernel({s}).call: {s} has {d} entries, expected {d}", .{ kernel_name, option, len, expected });
}

fn appendCacheKey(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, value: anytype) !void {
    const T = @TypeOf(value);
    switch (@typeInfo(T)) {
        .void => {},
        .bool => try buf.append(allocator, @intFromBool(value)),
        .int, .float => try buf.appendSlice(allocator, std.mem.asBytes(&value)),
        .@"enum" => {
            const tag = @backingInt(value);
            try buf.appendSlice(allocator, std.mem.asBytes(&tag));
        },
        .optional => {
            if (value) |v| {
                try buf.append(allocator, 1);
                try appendCacheKey(buf, allocator, v);
            } else {
                try buf.append(allocator, 0);
            }
        },
        .@"union" => |u| {
            const tag_type = u.tag_type orelse @compileError("mosaic_tpu cache key requires tagged union, got " ++ @typeName(T));
            const active: tag_type = value;
            try appendCacheKey(buf, allocator, active);
            switch (value) {
                inline else => |payload| try appendCacheKey(buf, allocator, payload),
            }
        },
        .array => |arr| {
            const len: u64 = arr.len;
            try buf.appendSlice(allocator, std.mem.asBytes(&len));
            for (value) |elem| try appendCacheKey(buf, allocator, elem);
        },
        .pointer => |ptr| switch (ptr.size) {
            .slice => {
                const len: u64 = value.len;
                try buf.appendSlice(allocator, std.mem.asBytes(&len));
                if (ptr.child == u8) {
                    try buf.appendSlice(allocator, value);
                } else {
                    for (value) |elem| try appendCacheKey(buf, allocator, elem);
                }
            },
            .one => switch (@typeInfo(ptr.child)) {
                .array => {
                    const slice: []const @typeInfo(ptr.child).array.child = value;
                    try appendCacheKey(buf, allocator, slice);
                },
                else => {
                    const addr: usize = @intFromPtr(value);
                    try buf.appendSlice(allocator, std.mem.asBytes(&addr));
                },
            },
            else => {
                const addr: usize = @intFromPtr(value);
                try buf.appendSlice(allocator, std.mem.asBytes(&addr));
            },
        },
        .@"struct" => |st| {
            inline for (st.field_names, st.field_attrs) |fname, attrs| {
                if (!attrs.@"comptime") {
                    try appendCacheKey(buf, allocator, @field(value, fname));
                }
            }
        },
        else => @compileError("mosaic_tpu cache key: unsupported config field type " ++ @typeName(T)),
    }
}

var register_serde_state: std.atomic.Value(u8) = .init(0);

fn registerMosaicSerdePassOnce() void {
    if (register_serde_state.load(.acquire) == 2) return;
    if (register_serde_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        mosaic_tpu_dialect.registerMosaicSerdePass();
        register_serde_state.store(2, .release);
        return;
    }
    while (register_serde_state.load(.acquire) != 2) std.atomic.spinLoopHint();
}

/// Runs `mosaic-serde` on `ir`, writes MLIR bytecode, and returns the base64-encoded body.
fn serializeIrBase64(
    allocator: std.mem.Allocator,
    ir: [:0]const u8,
    serde_pipeline: [:0]const u8,
) ![]u8 {
    const ctx = try newContext();
    defer ctx.deinit();

    const module = try mlir.Module.parse(ctx, ir);
    defer module.deinit();

    registerMosaicSerdePassOnce();
    const prev_allow_unregistered = ctx.allowUnregisteredDialects();
    ctx.setAllowUnregisteredDialects(true);
    defer ctx.setAllowUnregisteredDialects(prev_allow_unregistered);

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    try pm.asOpPassManager().addPipeline(serde_pipeline);
    try pm.runOnOp(module.operation());

    const Encoder = std.base64.standard.Encoder;
    var bytecode: std.Io.Writer.Allocating = .init(allocator);
    defer bytecode.deinit();
    try module.operation().writeBytecode(.{ .desired_emit_version = 0 }, &bytecode.writer);
    const buf = try allocator.alloc(u8, Encoder.calcSize(bytecode.written().len));
    _ = Encoder.encode(buf, bytecode.written());
    return buf;
}

/// Wraps a serialized base64 Mosaic body and `CallExtras` into `tpu_custom_call` backend config JSON.
fn buildBackendConfig(
    allocator: std.mem.Allocator,
    b64: []const u8,
    tuple_result: bool,
    extras: anytype,
) ![]u8 {

    // Dynamic grid bounds are the leading operands of the custom call.
    const operand_offset: i64 = @intCast(extras.dynamic_grid_bounds.len);
    var in_colors: std.ArrayList(InputMemorySpaceColor) = .empty;
    defer in_colors.deinit(allocator);
    for (extras.input_memory_spaces, 0..) |ms_opt, i| {
        if (ms_opt) |ms| {
            try in_colors.append(allocator, .{
                .operand_index = @as(i64, @intCast(i)) + operand_offset,
                .color = @backingInt(ms),
            });
        }
    }

    var out_colors: std.ArrayList(OutputMemorySpaceColor) = .empty;
    defer out_colors.deinit(allocator);
    const shape_idx_storage = try allocator.alloc([1]i64, extras.output_memory_spaces.len);
    defer allocator.free(shape_idx_storage);
    for (extras.output_memory_spaces, 0..) |ms_opt, i| {
        if (ms_opt) |ms| {
            shape_idx_storage[i] = .{@intCast(i)};
            try out_colors.append(allocator, .{
                .color = @backingInt(ms),
                .shape_index = if (tuple_result) &shape_idx_storage[i] else null,
            });
        }
    }

    const device_type_str: ?[]const u8 = if (extras.device_type) |dt| switch (dt) {
        .tc => "DEVICE_TYPE_TENSORCORE",
        .sparsecore => "DEVICE_TYPE_SPARSECORE",
    } else null;
    const sparse_core_config: ?SparseCoreConfig = if (extras.device_type == .sparsecore)
        .{ .tiling = (extras.tiling orelse Tiling.compact).asWireString() }
    else
        null;

    const config: BackendConfig = .{
        .custom_call_config = .{
            .body = b64,
            .has_communication = extras.has_communication,
            .needs_layout_passes = extras.needs_layout_passes,
            .input_memory_space_colors = if (in_colors.items.len > 0) in_colors.items else null,
            .output_memory_space_colors = if (out_colors.items.len > 0) out_colors.items else null,
            .allow_input_fusion = if (extras.allow_input_fusion.len > 0) extras.allow_input_fusion else null,
            .disable_bounds_checks = extras.disable_bounds_checks,
            .disable_semaphore_checks = extras.disable_semaphore_checks,
        },
        .sparse_core_config = sparse_core_config,
        .device_type = device_type_str,
        .scoped_memory_configs = if (extras.vmem_limit_bytes) |vmem|
            &.{.{ .size = vmem }}
        else
            null,
    };

    var json: std.Io.Writer.Allocating = .init(allocator);
    errdefer json.deinit();

    try json.writer.print("{f}", .{std.json.fmt(config, .{ .emit_null_optional_fields = false })});
    return try json.toOwnedSlice();
}

const TpuCustomCallArgs = struct {
    inputs: []const *const mlir.Value,
    result_types: []const *const mlir.Type,
    backend_config: []const u8,
    aliases: []const stablehlo.CustomCallOpts.OutputOperandAlias,
    dynamic_grid_bounds: []const Tensor,
    additional_attributes: []const mlir.NamedAttribute,
};

fn callTpuCustomCall(args: TpuCustomCallArgs) *mlir.Operation {
    const cur = Compiler.current();

    var all_inputs: stdx.BoundedArray(*const mlir.Value, stablehlo.CustomCallOpts.MAX_OPERANDS) = .empty;
    for (args.dynamic_grid_bounds) |t| all_inputs.appendAssumeCapacity(t.value());
    all_inputs.appendSliceAssumeCapacity(args.inputs);

    return stablehlo.custom_call(
        cur.mlir_ctx,
        all_inputs.constSlice(),
        args.result_types,
        .{
            .call_target_name = "tpu_custom_call",
            .backend_config = .{ .original = args.backend_config },
            .has_side_effect = false,
            .api_version = .original,
            .additional_attributes = args.additional_attributes,
            .output_operand_aliases = args.aliases,
        },
        cur.location,
    ).appendTo(cur.currentScope().block);
}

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

fn Spec(comptime Config: type) type {
    return struct {
        name: [:0]const u8,
        inputs: []const [:0]const u8,
        outputs: []const [:0]const u8,
        run: *const fn (*Builder, Config) FinishError!void,
    };
}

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
            has_communication: ?bool = null,
            collective_id: ?i64 = null,
            skip_device_barrier: ?bool = null,
            additional_attributes: []const mlir.NamedAttribute = &.{},
            output_operand_aliases: ?ops.CustomCallOutputOperandAliases(Inputs, Outputs) = null,
            dynamic_grid_bounds: []const Tensor = &.{},
        };

        pub const CallOpts = struct {
            cfg: ConfigT,
            extras: CallExtras = .{},
        };

        pub fn emit(allocator: std.mem.Allocator, cfg: ConfigT) ![:0]const u8 {
            const ctx = try newContext();
            defer ctx.deinit();

            var b = try mosaic_tpu_builder.Builder.open(allocator, ctx, name);
            defer b.deinit();

            try spec.run(&b, cfg);

            return b.finishOpts(&.{}, .{ .canonicalize = true });
        }

        pub fn call(inputs: Inputs, outputs: Outputs, opts: CallOpts) Results {
            const cur = Compiler.current();

            const ir = emit(cur.allocator, opts.cfg) catch |err|
                std.debug.panic("zml.kernel.mosaic_tpu.Kernel({s}).call: emit failed: {}", .{ name, err });
            defer cur.allocator.free(ir);

            const backend_config = buildBackendConfig(cur.allocator, ir, .{
                .vmem_limit_bytes = opts.extras.vmem_limit_bytes,
                .disable_bounds_checks = opts.extras.disable_bounds_checks,
                .disable_semaphore_checks = opts.extras.disable_semaphore_checks,
                .has_communication = opts.extras.has_communication,
                .collective_id = opts.extras.collective_id,
                .skip_device_barrier = opts.extras.skip_device_barrier,
            }) catch |err|
                std.debug.panic("zml.kernel.mosaic_tpu.Kernel({s}).call: backend_config build failed: {}", .{ name, err });
            defer cur.allocator.free(backend_config);

            var values: [spec.inputs.len]*const mlir.Value = undefined;
            inline for (spec.inputs, 0..) |fname, i| values[i] = @field(inputs, fname).value();

            var res_types: [spec.outputs.len]*const mlir.Type = undefined;
            inline for (&res_types, spec.outputs) |*r, fname| {
                r.* = mlirx.Type.rankedTensor(cur.mlir_ctx, @field(outputs, fname));
            }

            const aliases = resolveOutputOperandAliases(opts.extras.output_operand_aliases, @intCast(opts.extras.dynamic_grid_bounds.len));

            const op = callTpuCustomCall(.{
                .inputs = &values,
                .result_types = &res_types,
                .backend_config = backend_config,
                .aliases = aliases.constSlice(),
                .dynamic_grid_bounds = opts.extras.dynamic_grid_bounds,
                .additional_attributes = opts.extras.additional_attributes,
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

const CustomCallConfig = struct {
    body: []const u8,
    has_communication: ?bool = null,
    collective_id: ?i64 = null,
    serialization_format: i64 = 1,
    needs_layout_passes: bool = true,
    shape_invariant_numerics: bool = false,
    disable_bounds_checks: ?bool = null,
    disable_semaphore_checks: ?bool = null,
    skip_device_barrier: ?bool = null,
};

const ScopedMemoryConfig = struct {
    memory_space: i64 = 1,
    offset: i64 = 0,
    size: i64,
};

const BackendConfig = struct {
    custom_call_config: CustomCallConfig,
    scoped_memory_configs: ?[]const ScopedMemoryConfig = null,
};

const BackendConfigOpts = struct {
    vmem_limit_bytes: ?i64 = null,
    disable_bounds_checks: ?bool = null,
    disable_semaphore_checks: ?bool = null,
    has_communication: ?bool = null,
    collective_id: ?i64 = null,
    skip_device_barrier: ?bool = null,
};

fn buildBackendConfig(
    allocator: std.mem.Allocator,
    ir: [:0]const u8,
    opts: BackendConfigOpts,
) ![]u8 {
    const ctx = try newContext();
    defer ctx.deinit();

    const module = try mlir.Module.parse(ctx, ir);
    defer module.deinit();

    mosaic_tpu_dialect.registerMosaicSerdePass();
    const prev_allow_unregistered = ctx.allowUnregisteredDialects();
    ctx.setAllowUnregisteredDialects(true);
    defer ctx.setAllowUnregisteredDialects(prev_allow_unregistered);

    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    try pm.asOpPassManager().addPipeline("mosaic-serde{serialize=true}");
    try pm.runOnOp(module.operation());

    const Encoder = std.base64.standard.Encoder;
    const b64 = b64: {
        var bytecode: std.Io.Writer.Allocating = .init(allocator);
        defer bytecode.deinit();
        try module.operation().writeBytecode(.{ .desired_emit_version = 0 }, &bytecode.writer);
        const buf = try allocator.alloc(u8, Encoder.calcSize(bytecode.written().len));
        break :b64 Encoder.encode(buf, bytecode.written());
    };
    defer allocator.free(b64);

    const config = BackendConfig{
        .custom_call_config = .{
            .body = b64,
            .has_communication = opts.has_communication,
            .collective_id = opts.collective_id,
            .disable_bounds_checks = opts.disable_bounds_checks,
            .disable_semaphore_checks = opts.disable_semaphore_checks,
            .skip_device_barrier = opts.skip_device_barrier,
        },
        .scoped_memory_configs = if (opts.vmem_limit_bytes) |vmem|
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

test "mosaic_tpu backend_config serializes collective_id and skip_device_barrier" {
    const allocator = std.testing.allocator;
    const ctx = try newContext();
    defer ctx.deinit();

    var b = try mosaic_tpu_builder.Builder.open(allocator, ctx, "barrier_cfg");
    defer b.deinit();
    _ = try b.declareArgs(.{});
    const ir = try b.finish(&.{});
    defer allocator.free(ir);

    const plain = try buildBackendConfig(allocator, ir, .{});
    defer allocator.free(plain);
    try std.testing.expect(std.mem.indexOf(u8, plain, "\"collective_id\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, plain, "\"skip_device_barrier\"") == null);

    const with_collective = try buildBackendConfig(allocator, ir, .{
        .has_communication = true,
        .collective_id = 7,
        .skip_device_barrier = true,
    });
    defer allocator.free(with_collective);
    try std.testing.expect(std.mem.indexOf(u8, with_collective, "\"has_communication\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, with_collective, "\"collective_id\":7") != null);
    try std.testing.expect(std.mem.indexOf(u8, with_collective, "\"skip_device_barrier\":true") != null);
}

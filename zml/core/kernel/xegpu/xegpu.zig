const std = @import("std");

const func = @import("mlir/dialects/func");
const mlir = @import("mlir");
const stablehlo = @import("mlir/dialects/stablehlo");
const stdx = @import("stdx");
const xegpu_builder = @import("dsl/xegpu/builder");

pub const Builder = xegpu_builder.Builder;
pub const Value = xegpu_builder.Value;
pub const DType = xegpu_builder.DType;
pub const Layout = xegpu_builder.Layout;
pub const LayoutSpec = xegpu_builder.LayoutSpec;
pub const FinishError = xegpu_builder.FinishError;
pub const MemorySpace = xegpu_builder.MemorySpace;
pub const CachePolicy = xegpu_builder.CachePolicy;
pub const FenceScope = xegpu_builder.FenceScope;
pub const LaneShuffleMode = xegpu_builder.LaneShuffleMode;
pub const AtomicRMWKind = xegpu_builder.AtomicRMWKind;
pub const Dim = xegpu_builder.Dim;
pub const ShuffleMode = xegpu_builder.ShuffleMode;
pub const CombiningKind = xegpu_builder.CombiningKind;
pub const IndexArg = xegpu_builder.IndexArg;

const Compiler = @import("../../Compiler.zig");
const DataType = @import("../../dtype.zig").DataType;
const ops = @import("../../ops.zig");
const Shape = @import("../../shape.zig").Shape;
const Tensor = @import("../../tensor.zig").Tensor;

test {
    _ = @import("test.zig");
}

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
    return makeKernelContext(xegpu_builder.registerDialects);
}

pub fn from(dt: DataType) DType {
    return switch (dt) {
        .bool => .i1,
        .i4, .u4 => .i4,
        .i8, .u8 => .i8,
        .i16, .u16 => .i16,
        .i32, .u32 => .i32,
        .i64, .u64 => .i64,
        .f16 => .f16,
        .bf16 => .bf16,
        .f32 => .f32,
        .f64 => .f64,
        .f8e4m3fn => .f8e4m3fn,
        .f8e5m2 => .f8e5m2,
        .f8e8m0 => .f8e8m0fnu,
        .f4e2m1 => .f4e2m1fn,
        else => std.debug.panic("zml.kernel.xegpu.from: dtype {s} has no XeGPU equivalent", .{@tagName(dt)}),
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
        pub const arg_names = spec.inputs ++ spec.outputs;
        /// By name, as static row-major `memref` Values.
        pub const Args = StructOf(arg_names, Value);

        pub const CallOpts = struct {
            cfg: ConfigT,
            grid: [3]i32,
            block: [3]i32,
            /// Hardware subgroup size (16 on Xe2/PVC/BMG).
            subgroup_size: i32 = 16,
            /// Dynamic SLM size in bytes (appends trailing SLM memref accessed via
            /// `b.dynamicSlm()`). Static SLM via `b.allocSlm` needs 0.
            shared_mem_bytes: i64 = 0,
            /// Argument indices (inputs first, then outputs) to zero before launch.
            zeroed_args: []const i32 = &.{},
            output_operand_aliases: ?ops.CustomCallOutputOperandAliases(Inputs, Outputs) = null,
        };

        /// The arguments `run` was declared with.
        pub fn args(b: *Builder) Args {
            var out: Args = undefined;
            inline for (arg_names, 0..) |fname, i| @field(out, fname) = b.arg(i);
            return out;
        }

        /// `zeroed_args` index of an output.
        pub fn zeroedOutput(comptime f: std.meta.FieldEnum(Outputs)) i32 {
            return @intCast(spec.inputs.len + @backingInt(f));
        }

        /// Emits the XeGPU MLIR module for `shapes` (inputs, then outputs).
        pub fn emit(allocator: std.mem.Allocator, cfg: ConfigT, shapes: []const Shape) ![:0]const u8 {
            return emitOpts(allocator, cfg, shapes, .{});
        }

        pub fn emitOpts(
            allocator: std.mem.Allocator,
            cfg: ConfigT,
            shapes: []const Shape,
            opts: Builder.OpenOpts,
        ) ![:0]const u8 {
            std.debug.assert(shapes.len == arg_names.len);
            const ctx = try newContext();
            defer ctx.deinit();

            var b = try xegpu_builder.Builder.openOpts(allocator, ctx, name, opts);
            defer b.deinit();

            var specs: [arg_names.len]Builder.ArgSpec = undefined;
            inline for (arg_names, 0..) |fname, i| {
                const shape = shapes[i];
                specs[i] = .{
                    .name = fname,
                    .dtype = from(shape.dtype()),
                    .dims = shape.dims(),
                };
            }
            try b.declareArgsLow(&specs);

            try spec.run(&b, cfg);

            return b.finish();
        }

        pub fn call(inputs: Inputs, outputs: Outputs, opts: CallOpts) Results {
            const cur = Compiler.current();

            var inputs_arr: [spec.inputs.len]Tensor = undefined;
            inline for (spec.inputs, 0..) |fname, i| inputs_arr[i] = @field(inputs, fname);

            var outputs_arr: [spec.outputs.len]Shape = undefined;
            inline for (spec.outputs, 0..) |fname, i| outputs_arr[i] = @field(outputs, fname);

            var shapes: [arg_names.len]Shape = undefined;
            inline for (0..spec.inputs.len) |i| shapes[i] = inputs_arr[i].shape();
            inline for (0..spec.outputs.len) |i| shapes[spec.inputs.len + i] = outputs_arr[i];

            const ir = emitOpts(cur.allocator, opts.cfg, &shapes, .{
                .subgroup_size = opts.subgroup_size,
                .shared_mem_bytes = opts.shared_mem_bytes,
            }) catch |err|
                std.debug.panic("zml.kernel.xegpu.Kernel({s}).call: emit failed: {}", .{ name, err });
            defer cur.allocator.free(ir);

            const aliases = resolveOutputOperandAliases(opts.output_operand_aliases, 0);

            const tensor_results = ops.xegpu(inputs_arr, outputs_arr, .{
                .name = name,
                .ir = ir,
                .grid = opts.grid,
                .block = opts.block,
                .subgroup_size = opts.subgroup_size,
                .shared_mem_bytes = opts.shared_mem_bytes,
                .zeroed_args = opts.zeroed_args,
                .output_operand_aliases = aliases.constSlice(),
            });

            var results: Results = undefined;
            inline for (spec.outputs, 0..) |fname, i| @field(results, fname) = tensor_results[i];
            return results;
        }
    };
}

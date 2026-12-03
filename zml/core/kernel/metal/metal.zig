const std = @import("std");

const func = @import("mlir/dialects/func");
const metal_builder = @import("dsl/metal/builder");
pub const Builder = metal_builder.Builder;
pub const Value = metal_builder.Value;
pub const Scalar = metal_builder.Scalar;
pub const Type = metal_builder.Type;
pub const Struct = metal_builder.Struct;
pub const ArgSpec = metal_builder.ArgSpec;
pub const LoopOpts = metal_builder.LoopOpts;
pub const MemFlags = metal_builder.MemFlags;
pub const FinishError = metal_builder.FinishError;
pub const IfScope = metal_builder.IfScope;
pub const nax = metal_builder.nax;
pub const NaxCoord = nax.NaxCoord;
pub const NaxTile = nax.NaxTile;
pub const NaxMmaOpts = nax.NaxMmaOpts;
pub const steel = metal_builder.steel;
pub const SteelCoord = steel.SteelCoord;
pub const SteelTile = steel.SteelTile;
const mlir = @import("mlir");
const stablehlo = @import("mlir/dialects/stablehlo");

const Compiler = @import("../../Compiler.zig");
const DataType = @import("../../dtype.zig").DataType;
const mlirx = @import("../../mlirx.zig");
const ops = @import("../../ops.zig");
const platform_ = @import("../../platform.zig");
const Shape = @import("../../shape.zig").Shape;
const Tensor = @import("../../tensor.zig").Tensor;

test {
    _ = @import("test.zig");
}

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

pub fn newContext() std.mem.Allocator.Error!*mlir.Context {
    return makeKernelContext(metal_builder.registerDialects);
}

pub fn from(dt: DataType) Type {
    return switch (dt) {
        .bool => .bool,
        .i8 => .char,
        .i16 => .short,
        .i32 => .int,
        .i64 => .long,
        .u8 => .uchar,
        .u16 => .ushort,
        .u32 => .uint,
        .u64 => .ulong,
        .f16 => .half,
        .bf16 => .bfloat,
        .f32 => .float,
        else => std.debug.panic("zml.kernel.metal.from: dtype {s} has no MSL equivalent", .{@tagName(dt)}),
    };
}

/// The bytes of a `constant T &` argument: `.of(@as(i32, n))`, or a host
/// `extern struct` laid out like a `constant S &` argument.
pub const Constant = struct {
    buffer: [256]u8 = undefined,
    len: usize = 0,

    pub fn of(value: anytype) Constant {
        const raw = std.mem.asBytes(&value);
        var c: Constant = .{ .len = raw.len };
        @memcpy(c.buffer[0..raw.len], raw);
        return c;
    }

    pub fn bytes(self: *const Constant) []const u8 {
        return self.buffer[0..self.len];
    }
};

fn Spec(comptime Config: type) type {
    return struct {
        name: [:0]const u8,
        /// The arguments bound to input tensors.
        inputs: []const [:0]const u8,
        /// The arguments bound to output tensors; one named like an
        /// input updates it in place.
        outputs: []const [:0]const u8,
        /// The `constant` arguments given by value at the call.
        constants: []const [:0]const u8 = &.{},
        run: *const fn (*Builder, Config) FinishError!void,
        fast_math: bool = true,
    };
}

/// A Metal kernel: `run` declares its arguments with `declareArgs`, by
/// name, and builds its body.
pub fn Kernel(
    comptime ConfigT: type,
    comptime spec: Spec(ConfigT),
) type {
    return struct {
        pub const name: [:0]const u8 = spec.name;
        pub const input_names: []const [:0]const u8 = spec.inputs;
        pub const output_names: []const [:0]const u8 = spec.outputs;
        pub const Config = ConfigT;
        pub const Inputs = StructOf(spec.inputs, Tensor);
        pub const Outputs = StructOf(spec.outputs, Shape);
        pub const Results = StructOf(spec.outputs, Tensor);
        pub const Constants = StructOf(spec.constants, Constant);

        const aliases = blk: {
            const Alias = stablehlo.CustomCallOpts.OutputOperandAlias;
            var list: []const Alias = &.{};
            for (spec.outputs, 0..) |output, o| {
                if (indexOf(spec.inputs, output)) |i| list = list ++ &[_]Alias{.{ .output_index = o, .operand_index = i }};
            }
            break :blk list;
        };

        pub const CallOpts = struct {
            cfg: ConfigT,
            /// Threadgroups per grid.
            grid: [3]u32,
            /// Threads per threadgroup.
            threadgroup: [3]u32,
            /// Bytes of `[[threadgroup(0)]]` memory.
            threadgroup_memory: u64 = 0,
            constants: Constants = std.mem.zeroes(Constants),
        };

        pub fn emit(allocator: std.mem.Allocator, cfg: ConfigT) ![:0]const u8 {
            var arguments: std.ArrayList(metal_builder.Argument) = .empty;
            defer arguments.deinit(allocator);
            return build(allocator, cfg, &arguments);
        }

        fn build(allocator: std.mem.Allocator, cfg: ConfigT, arguments: *std.ArrayList(metal_builder.Argument)) ![:0]const u8 {
            const ctx = try newContext();
            defer ctx.deinit();
            var b = Builder.open(allocator, ctx, name, .{ .fast_math = spec.fast_math });
            defer b.deinit();
            try spec.run(&b, cfg);
            const ir = try b.finish();
            errdefer allocator.free(ir);
            try arguments.appendSlice(allocator, b.arguments.items);
            return ir;
        }

        fn indexOf(names: []const [:0]const u8, arg: []const u8) ?usize {
            for (names, 0..) |n, i| if (std.mem.eql(u8, n, arg)) return i;
            return null;
        }

        const Prepared = struct {
            ir: [:0]const u8,
            bindings: std.ArrayList(i32),
            constants: [spec.constants.len][]const u8,

            fn deinit(self: *Prepared, allocator: std.mem.Allocator) void {
                allocator.free(self.ir);
                self.bindings.deinit(allocator);
            }

            fn kernel(self: *const Prepared, opts: *const CallOpts) ops.MetalKernel {
                return .{
                    .name = name,
                    .ir = self.ir,
                    .grid = opts.grid,
                    .threadgroup = opts.threadgroup,
                    .threadgroup_memory = opts.threadgroup_memory,
                    .arguments = self.bindings.items,
                    .constants = &self.constants,
                };
            }
        };

        /// Builds the AIR module and binds its arguments. `opts` must outlive
        /// the returned `Prepared`, whose `constants` reference `opts.constants`.
        fn prepare(allocator: std.mem.Allocator, opts: *const CallOpts) Prepared {
            var arguments: std.ArrayList(metal_builder.Argument) = .empty;
            defer arguments.deinit(allocator);
            const ir = build(allocator, opts.cfg, &arguments) catch |err|
                std.debug.panic("zml.kernel.metal.Kernel({s}).call: emit failed: {}", .{ name, err });

            var constants: [spec.constants.len][]const u8 = undefined;
            inline for (spec.constants, 0..) |field, i| constants[i] = @field(opts.constants, field).bytes();

            var bound: [spec.outputs.len]bool = @splat(false);
            var bound_inputs: [spec.inputs.len]bool = @splat(false);
            var bound_constants: [spec.constants.len]bool = @splat(false);
            var bindings: std.ArrayList(i32) = .empty;
            for (arguments.items) |arg| {
                if (arg.kind == .threadgroup) {
                    // `threadgroup_memory` sizes `[[threadgroup(0)]]` alone.
                    if (arg.index != 0) std.debug.panic("zml.kernel.metal.Kernel({s}): threadgroup argument {s} is [[threadgroup({d})]], and only [[threadgroup(0)]] gets memory", .{ name, arg.name, arg.index });
                    continue;
                }
                std.debug.assert(arg.index == bindings.items.len);
                const input = indexOf(spec.inputs, arg.name);
                const output = indexOf(spec.outputs, arg.name);
                if (input) |i| bound_inputs[i] = true;
                if (output) |o| bound[o] = true;
                const binding: i32 = if (input) |i|
                    @intCast(i)
                else if (output) |o|
                    @intCast(spec.inputs.len + o)
                else if (indexOf(spec.constants, arg.name)) |k| blk: {
                    if (constants[k].len != arg.size) std.debug.panic("zml.kernel.metal.Kernel({s}): constant {s} has {d} bytes, the argument {d}", .{ name, arg.name, constants[k].len, arg.size });
                    bound_constants[k] = true;
                    break :blk -1 - @as(i32, @intCast(k));
                } else std.debug.panic("zml.kernel.metal.Kernel({s}): argument {s} is no input, output or constant", .{ name, arg.name });
                bindings.append(allocator, binding) catch @panic("OOM");
            }
            for (bound, spec.outputs) |b, output| if (!b) std.debug.panic("zml.kernel.metal.Kernel({s}): output {s} is no argument", .{ name, output });
            for (bound_inputs, spec.inputs) |b, input| if (!b) std.debug.panic("zml.kernel.metal.Kernel({s}): input {s} is no argument", .{ name, input });
            for (bound_constants, spec.constants) |b, constant| if (!b) std.debug.panic("zml.kernel.metal.Kernel({s}): constant {s} is no argument", .{ name, constant });

            return .{ .ir = ir, .bindings = bindings, .constants = constants };
        }

        pub fn call(inputs: Inputs, outputs: Outputs, opts: CallOpts) Results {
            return launch(@This(), null, inputs, outputs, opts, {});
        }
    };
}

/// Emits a single dual-tier `__gpu$xla.gpu.air` custom call containing both a
/// baseline M1-M4 Steel AIR kernel and an Apple M5+ NAX AIR kernel selected at
/// XLA compile time via `MetalComputeCapability::IsNaxEnabled`.
pub fn callDual(
    comptime SteelKernel: type,
    comptime NaxKernel: type,
    inputs: SteelKernel.Inputs,
    outputs: SteelKernel.Outputs,
    steel_opts: SteelKernel.CallOpts,
    nax_opts: NaxKernel.CallOpts,
) SteelKernel.Results {
    comptime {
        if (SteelKernel.input_names.len != NaxKernel.input_names.len)
            @compileError("zml.kernel.metal.callDual: SteelKernel and NaxKernel must have the same number of inputs");
        for (SteelKernel.input_names, NaxKernel.input_names) |s_in, n_in| {
            if (!std.mem.eql(u8, s_in, n_in))
                @compileError("zml.kernel.metal.callDual: SteelKernel and NaxKernel input names must match in order");
        }
        if (SteelKernel.output_names.len != NaxKernel.output_names.len)
            @compileError("zml.kernel.metal.callDual: SteelKernel and NaxKernel must have the same number of outputs");
        for (SteelKernel.output_names, NaxKernel.output_names) |s_out, n_out| {
            if (!std.mem.eql(u8, s_out, n_out))
                @compileError("zml.kernel.metal.callDual: SteelKernel and NaxKernel output names must match in order");
        }
    }

    return launch(SteelKernel, NaxKernel, inputs, outputs, steel_opts, nax_opts);
}

fn launch(comptime K: type, comptime NaxK: ?type, inputs: K.Inputs, outputs: K.Outputs, opts: K.CallOpts, nax_opts: if (NaxK) |N| N.CallOpts else void) K.Results {
    const allocator = Compiler.current().allocator;
    var prepared = K.prepare(allocator, &opts);
    defer prepared.deinit(allocator);
    var nax_prepared = if (NaxK) |N| N.prepare(allocator, &nax_opts) else {};
    defer if (NaxK != null) nax_prepared.deinit(allocator);

    var inputs_arr: [K.input_names.len]Tensor = undefined;
    inline for (K.input_names, 0..) |field, i| inputs_arr[i] = @field(inputs, field);
    var outputs_arr: [K.output_names.len]Shape = undefined;
    inline for (K.output_names, 0..) |field, i| outputs_arr[i] = @field(outputs, field);

    const tensor_results = ops.metal(inputs_arr, outputs_arr, .{
        .kernel = prepared.kernel(&opts),
        .nax = if (NaxK != null) nax_prepared.kernel(&nax_opts) else null,
        // A NAX kernel has the same names, so the same aliases.
        .output_operand_aliases = K.aliases,
    });
    var results: K.Results = undefined;
    inline for (K.output_names, 0..) |field, i| @field(results, field) = tensor_results[i];
    return results;
}

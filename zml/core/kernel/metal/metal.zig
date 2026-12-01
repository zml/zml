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
pub const nax = metal_builder.nax;
pub const NaxCoord = nax.NaxCoord;
pub const NaxTile = nax.NaxTile;
pub const NaxMmaOpts = nax.NaxMmaOpts;
pub const steel = metal_builder.steel;
pub const SteelCoord = steel.SteelCoord;
pub const SteelTile = steel.SteelTile;
pub const SteelMmaOpts = steel.SteelMmaOpts;
const mlir = @import("mlir");
const stablehlo = @import("mlir/dialects/stablehlo");
const stdx = @import("stdx");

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
        /// Pin `MTL4ComputePipelineDescriptor.requiredThreadsPerThreadgroup` to
        /// `threadgroup` (required for Apple M5+ NAX cooperative tensor kernels).
        required_threads_per_threadgroup: bool = false,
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
        pub const constant_names: []const [:0]const u8 = spec.constants;
        pub const default_required_threads_per_threadgroup: bool = spec.required_threads_per_threadgroup;
        pub const Config = ConfigT;
        pub const Inputs = StructOf(spec.inputs, Tensor);
        pub const Outputs = StructOf(spec.outputs, Shape);
        pub const Results = StructOf(spec.outputs, Tensor);
        pub const Constants = StructOf(spec.constants, Constant);

        pub const CallOpts = struct {
            cfg: ConfigT,
            /// Threadgroups per grid.
            grid: [3]u32,
            /// Threads per threadgroup.
            threadgroup: [3]u32,
            /// Bytes of `[[threadgroup(0)]]` memory.
            threadgroup_memory: u64 = 0,
            constants: Constants = std.mem.zeroes(Constants),
            /// Optional per-call override for `Spec.required_threads_per_threadgroup`.
            required_threads_per_threadgroup: ?bool = null,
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

        pub const Prepared = struct {
            ir: [:0]const u8,
            bindings: std.ArrayList(i32),
            constants: [spec.constants.len][]const u8,
            aliases: stdx.BoundedArray(stablehlo.CustomCallOpts.OutputOperandAlias, spec.outputs.len),
            required_threads_per_threadgroup: bool,

            pub fn deinit(self: *Prepared, allocator: std.mem.Allocator) void {
                allocator.free(self.ir);
                self.bindings.deinit(allocator);
            }
        };

        /// Builds the AIR module and resolves buffer/constant bindings and
        /// output-operand aliases. `opts` must outlive the returned `Prepared`
        /// because `constants` slices reference `opts.constants`.
        pub fn prepare(allocator: std.mem.Allocator, opts: *const CallOpts) Prepared {
            var arguments: std.ArrayList(metal_builder.Argument) = .empty;
            defer arguments.deinit(allocator);
            const ir = build(allocator, opts.cfg, &arguments) catch |err|
                std.debug.panic("zml.kernel.metal.Kernel({s}).call: emit failed: {}", .{ name, err });
            errdefer allocator.free(ir);

            var constants: [spec.constants.len][]const u8 = undefined;
            inline for (spec.constants, 0..) |field, i| constants[i] = @field(opts.constants, field).bytes();

            var bound: [spec.outputs.len]bool = @splat(false);
            var bound_inputs: [spec.inputs.len]bool = @splat(false);
            var bound_constants: [spec.constants.len]bool = @splat(false);
            var aliases: stdx.BoundedArray(stablehlo.CustomCallOpts.OutputOperandAlias, spec.outputs.len) = .empty;
            var bindings: std.ArrayList(i32) = .empty;
            errdefer bindings.deinit(allocator);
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
                const binding: i32 = if (input) |i| blk: {
                    if (output) |o| aliases.appendAssumeCapacity(.{ .output_index = @intCast(o), .operand_index = @intCast(i) });
                    break :blk @intCast(i);
                } else if (output) |o|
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

            return .{
                .ir = ir,
                .bindings = bindings,
                .constants = constants,
                .aliases = aliases,
                .required_threads_per_threadgroup = opts.required_threads_per_threadgroup orelse spec.required_threads_per_threadgroup,
            };
        }

        pub fn call(inputs: Inputs, outputs: Outputs, opts: CallOpts) Results {
            const cur = Compiler.current();
            const allocator = cur.allocator;

            var prepared = prepare(allocator, &opts);
            defer prepared.deinit(allocator);

            var inputs_arr: [spec.inputs.len]Tensor = undefined;
            inline for (spec.inputs, 0..) |field, i| inputs_arr[i] = @field(inputs, field);
            var outputs_arr: [spec.outputs.len]Shape = undefined;
            inline for (spec.outputs, 0..) |field, i| outputs_arr[i] = @field(outputs, field);

            const tensor_results = ops.metal(inputs_arr, outputs_arr, .{
                .name = name,
                .ir = prepared.ir,
                .grid = opts.grid,
                .threadgroup = opts.threadgroup,
                .threadgroup_memory = opts.threadgroup_memory,
                .arguments = prepared.bindings.items,
                .constants = &prepared.constants,
                .required_threads_per_threadgroup = prepared.required_threads_per_threadgroup,
                .output_operand_aliases = prepared.aliases.constSlice(),
            });
            var results: Results = undefined;
            inline for (spec.outputs, 0..) |field, i| @field(results, field) = tensor_results[i];
            return results;
        }
    };
}

fn aliasesMatch(
    a: []const stablehlo.CustomCallOpts.OutputOperandAlias,
    b: []const stablehlo.CustomCallOpts.OutputOperandAlias,
) bool {
    if (a.len != b.len) return false;
    for (a) |ea| {
        var found = false;
        for (b) |eb| {
            if (ea.output_index == eb.output_index and ea.operand_index == eb.operand_index) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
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

    const cur = Compiler.current();
    const allocator = cur.allocator;

    var steel_prep = SteelKernel.prepare(allocator, &steel_opts);
    defer steel_prep.deinit(allocator);
    var nax_prep = NaxKernel.prepare(allocator, &nax_opts);
    defer nax_prep.deinit(allocator);

    if (!aliasesMatch(steel_prep.aliases.constSlice(), nax_prep.aliases.constSlice())) {
        std.debug.panic("zml.kernel.metal.callDual({s}, {s}): Steel and NAX kernels must have identical output-operand aliases", .{ SteelKernel.name, NaxKernel.name });
    }

    var inputs_arr: [SteelKernel.input_names.len]Tensor = undefined;
    inline for (SteelKernel.input_names, 0..) |field, i| inputs_arr[i] = @field(inputs, field);
    var outputs_arr: [SteelKernel.output_names.len]Shape = undefined;
    inline for (SteelKernel.output_names, 0..) |field, i| outputs_arr[i] = @field(outputs, field);

    const tensor_results = ops.metal(inputs_arr, outputs_arr, .{
        .name = SteelKernel.name,
        .ir = steel_prep.ir,
        .grid = steel_opts.grid,
        .threadgroup = steel_opts.threadgroup,
        .threadgroup_memory = steel_opts.threadgroup_memory,
        .arguments = steel_prep.bindings.items,
        .constants = &steel_prep.constants,
        .required_threads_per_threadgroup = steel_prep.required_threads_per_threadgroup,
        .nax = .{
            .name = NaxKernel.name,
            .ir = nax_prep.ir,
            .grid = nax_opts.grid,
            .threadgroup = nax_opts.threadgroup,
            .threadgroup_memory = nax_opts.threadgroup_memory,
            .arguments = nax_prep.bindings.items,
            .constants = &nax_prep.constants,
            .required_threads_per_threadgroup = nax_prep.required_threads_per_threadgroup,
        },
        .output_operand_aliases = steel_prep.aliases.constSlice(),
    });
    var results: SteelKernel.Results = undefined;
    inline for (SteelKernel.output_names, 0..) |field, i| @field(results, field) = tensor_results[i];
    return results;
}

const std = @import("std");

const c = @import("c");
const func = @import("mlir/dialects/func");
const meta = @import("zml/meta");
const mlir = @import("mlir");
const pjrt = @import("pjrt");
const shardy = @import("mlir/dialects/shardy");
const stablehlo = @import("mlir/dialects/stablehlo");
const stdx = @import("stdx");
const tracer = @import("zml/profiling").tracer;
const upb = @import("upb");
const zio = @import("zio");

const Buffer = @import("buffer.zig").Buffer;
const DataType = @import("dtype.zig").DataType;
const Exe = @import("exe.zig").Exe;
const Memory = @import("platform.zig").Memory;
const mlirx = @import("mlirx.zig");
const ops = @import("ops.zig");
const pjrtx = @import("pjrtx.zig");
const Platform = @import("platform.zig").Platform;
const Shape = @import("shape.zig").Shape;
const Sharding = @import("Sharding.zig");
const Tensor = @import("tensor.zig").Tensor;
const TensorStore = @import("io.zig").TensorStore;

const Compiler = @This();
const log = std.log.scoped(.@"zml/Compiler");

pub const SINGLE_DEVICE_0_MESH_NAME = "__zml_single_device_0";

allocator: std.mem.Allocator,
io: std.Io,
arena: std.heap.ArenaAllocator,

options: Options,
mlir_registry: *mlir.DialectRegistry,
mlir_ctx: *mlir.Context,
mlir_pass_manager: *mlir.PassManager,
module: *mlir.Module,
platform: *const Platform,
meshes: []const *const Sharding.Mesh,
partitioner: Sharding.Partitioner,

mlir_known_types: std.enums.EnumArray(DataType, *const mlir.Type),

scopes: stdx.BoundedArray(Scope, 16) = .empty,
manual_computation_depth: usize = 0,
unknown_location: *const mlir.Location,
location: *const mlir.Location,

channel_id: i64 = 0,
composite_id: i64 = 0,
uses_single_device_0_mesh: bool = false,

threadlocal var _current: ?*Compiler = null;

var mlir_global_init_mutex: std.Io.Mutex = .init;
var mlir_global_registry: ?*mlir.DialectRegistry = null;

fn mlirRegistry(io: std.Io) *mlir.DialectRegistry {
    mlir_global_init_mutex.lockUncancelable(io);
    defer mlir_global_init_mutex.unlock(io);

    if (mlir_global_registry == null) {
        mlir.registerPasses("Transforms");

        const mlir_registry = mlir.DialectRegistry.init() catch unreachable;
        func.registerDialect(mlir_registry);
        stablehlo.registerDialect(mlir_registry);
        shardy.registerDialect(mlir_registry);
        func.registerExtensions(mlir_registry);

        mlir_global_registry = mlir_registry;
    }

    return mlir_global_registry.?;
}

pub const Options = struct {
    /// Incremented once after successful compilation.
    progress: std.Progress.Node = .none,
    meshes: []const *const Sharding.Mesh = &.{},
    store: ?*const TensorStore = null,
    // If null, will be initialized from the target
    partitioner: ?Sharding.Partitioner = null,
    /// HACK: Extra bytes added to the device memory size reported to XLA.
    /// Some buffers (e.g. engram tables) live in host-pinned memory but are declared to XLA as
    /// device memory, because XLA only supports a few GPU operations reading host-pinned memory.
    /// XLA then counts them against device memory, leaves no budget for temporary buffers and
    /// rematerializes aggressively. Callers set this to the per-device size of such buffers to
    /// compensate. Remove once XLA properly supports host-pinned inputs.
    extra_device_memory_bytes: u64 = 0,
    // Debugging options
    program_name: []const u8 = "zml",
    xla_dump_to: ?[]const u8 = null,
    xla_dump_fusion_visualization: bool = false,
    xla_dump_hlo_pass_re: ?[]const u8 = null,
    xla_dump_emitter_re: ?[]const u8 = null,
    xla_flags_override: []const FlagOverride = &.{},

    pub const FlagOverride = struct {
        name: []const u8,
        value: Value,

        pub const Value = union(enum) {
            bool: bool,
            int: i64,
            double: f64,
            string: []const u8,
        };
    };
};

/// Errors surfaced while lowering and compiling a ZML program.
pub const Error = std.mem.Allocator.Error ||
    std.Io.Writer.Error ||
    mlir.Error ||
    upb.SerializeError ||
    pjrtx.Client.CompileError ||
    error{ MissingDeviceInTile, OpenShardingAtBoundaries };

pub const Donation = union(enum) {
    implicit: u32,
    explicit: u32,
};

pub const Scope = struct {
    compiler: *Compiler,
    block: *mlir.Block,
    id_to_argument: std.AutoArrayHashMapUnmanaged(Tensor.Id, *const mlir.Value),
    id_to_donation: std.AutoArrayHashMapUnmanaged(Tensor.Id, Donation),
    id_to_memory: std.AutoArrayHashMapUnmanaged(Tensor.Id, Memory.Kind),
    arena: std.heap.ArenaAllocator,

    pub fn initFromBlock(compiler: *Compiler, block: *mlir.Block) Scope {
        const arena: std.heap.ArenaAllocator = .init(compiler.allocator);
        return .{
            .compiler = compiler,
            .block = block,
            .id_to_argument = .empty,
            .id_to_donation = .empty,
            .id_to_memory = .empty,
            .arena = arena,
        };
    }

    pub fn pop(self: *Scope) void {
        const compiler = self.compiler;
        std.debug.assert(self == compiler.currentScope());
        var arena = self.arena;
        _ = compiler.scopes.pop();
        arena.deinit();
    }

    pub fn registerTensorAsBlockArgument(scope: *Scope, id: Tensor.Id, arg_id: usize) void {
        scope.id_to_argument.put(scope.arena.allocator(), id, scope.block.argument(arg_id)) catch @panic("OOM");
    }

    pub fn value(scope: *Scope, x: Tensor) *const mlir.Value {
        return scope.id_to_argument.get(x.id) orelse
            x._value orelse
            @panic("Something went really wrong, tensor is not an argument nor has an mlir.Value");
    }
};

pub fn init(allocator: std.mem.Allocator, io: std.Io, platform: *const Platform, opts: Options) Compiler {
    var arena = std.heap.ArenaAllocator.init(allocator);
    const mlir_registry = mlirRegistry(io);
    var mlir_ctx = mlir.Context.init(.{ .registry = mlir_registry, .threading = false }) catch unreachable;
    mlir_ctx.loadAllAvailableDialects();

    const unknown_location: *const mlir.Location = .unknown(mlir_ctx);
    const module = mlir.Module.init(unknown_location);
    module.operation().setAttributeByName("sym_name", .string(mlir_ctx, opts.program_name));

    const pass_manager = mlir.PassManager.init(mlir_ctx);
    {
        var opm = pass_manager.asOpPassManager();
        const passes: []const []const u8 = &.{
            "canonicalize",
            "cse",
            "canonicalize",
        };
        for (passes) |pass| {
            opm.addPipeline(pass) catch unreachable;
        }
    }

    var mlir_known_types: std.enums.EnumArray(DataType, *const mlir.Type) = .initUndefined();
    {
        for (0.., &mlir_known_types.values) |i, *mlir_type| {
            mlir_type.* = mlirx.Type.fromDType(mlir_ctx, @fromBackingInt(@intCast(i)));
        }
    }

    var mesh_list: std.ArrayList(*const Sharding.Mesh) = .empty;
    mesh_list.appendSlice(arena.allocator(), opts.meshes) catch @panic("OOM");
    if (std.mem.indexOfScalar(*const Sharding.Mesh, mesh_list.items, platform.replicated_mesh) == null) {
        mesh_list.append(arena.allocator(), platform.replicated_mesh) catch @panic("OOM");
    }
    const meshes = mesh_list.items;
    validateMeshes(meshes) catch |err| stdx.debug.panic("Incompatible meshes: {t}", .{err});

    return .{
        .allocator = allocator,
        .io = io,
        .arena = arena,
        .mlir_registry = mlir_registry,
        .mlir_ctx = mlir_ctx,
        .mlir_pass_manager = pass_manager,
        .mlir_known_types = mlir_known_types,
        .module = module,
        .platform = platform,
        .options = opts,
        .partitioner = opts.partitioner orelse .fromTarget(platform.target),
        .meshes = meshes,
        .location = unknown_location,
        .unknown_location = unknown_location,
    };
}

pub fn deinit(self: *Compiler) void {
    if (_current == self) _current = null;
    std.debug.assert(self.scopes.len == 0);
    self.mlir_pass_manager.deinit();
    self.module.deinit();
    self.mlir_ctx.deinit();
    self.arena.deinit();
}

pub fn activate(self: *Compiler) void {
    std.debug.assert(_current == null);
    _current = self;
}

pub fn deactivate(self: *Compiler) void {
    _ = self;
    _current = null;
}

pub fn current() *Compiler {
    return currentOrNull().?;
}

pub fn currentOrNull() ?*Compiler {
    return _current;
}

pub fn currentScope(self: *Compiler) *Scope {
    return &self.scopes.slice()[self.scopes.len - 1];
}

pub fn pushBlock(self: *Compiler, block: *mlir.Block) *Scope {
    const scope = Scope.initFromBlock(self, block);
    self.scopes.appendAssumeCapacity(scope);
    return self.currentScope();
}

/// Change `Compiler.location` by appending a frame to the current stack of locations
/// Must be followed by a `defer compiler.popLocation`
pub fn pushLocation(self: *Compiler, location: std.builtin.SourceLocation, name: []const u8) void {
    var callee: *const mlir.Location = .fromSrc(self.mlir_ctx, location);
    if (name.len > 0) callee = callee.named(self.mlir_ctx, name);
    self.location = if (self.location == self.unknown_location) callee else .callSite(callee, self.location);
}

/// see `zml.Compiler.pushLocation`
pub fn pushLocationFmt(self: *Compiler, location: std.builtin.SourceLocation, comptime fmt: []const u8, args: anytype) void {
    const name = std.fmt.allocPrint(self.allocator, fmt, args) catch {
        return self.pushLocation(location, "<truncated>");
    };
    defer self.allocator.free(name);

    return self.pushLocation(location, name);
}

/// Remove last call frame pushed by `zml.Compiler.pushLocation`
pub fn popLocation(self: *Compiler) void {
    switch (self.location.inspect()) {
        .named, .file_line_col => {
            self.location = self.unknown_location;
            return;
        },
        .callsite => |callsite| {
            self.location = callsite.caller();
            return;
        },
        .unknown, .fused => @panic("unexpected location metadata"),
    }
}

test pushLocation {
    const mlir_registry = mlirRegistry(std.testing.io);
    var mlir_ctx = mlir.Context.init(.{ .registry = mlir_registry, .threading = false }) catch unreachable;
    defer mlir_ctx.deinit();
    mlir_ctx.loadAllAvailableDialects();

    const unknown_location: *const mlir.Location = .unknown(mlir_ctx);

    var compiler: Compiler = .{
        .allocator = std.testing.allocator,
        .io = std.testing.io,
        .arena = undefined,
        .mlir_registry = mlir_registry,
        .mlir_ctx = mlir_ctx,
        .mlir_pass_manager = undefined,
        .mlir_known_types = undefined,
        .module = undefined,
        .options = .{},
        .platform = undefined,
        .partitioner = undefined,
        .meshes = undefined,
        .location = unknown_location,
        .unknown_location = unknown_location,
    };

    compiler.pushLocation(@src(), "loc1");
    const loc1 = compiler.location;

    compiler.pushLocation(@src(), "loc2");
    compiler.popLocation();

    try std.testing.expectEqual(loc1, compiler.location);
    compiler.popLocation();

    try std.testing.expectEqual(unknown_location, compiler.location);
}

test "pushLocation with empty names" {
    var compiler = Compiler.init(std.testing.allocator, std.testing.io, @import("testing.zig").env(), .{});
    defer compiler.deinit();

    compiler.pushLocation(@src(), "");
    try std.testing.expectEqual(.file_line_col, std.meta.activeTag(compiler.location.inspect()));
    compiler.popLocation();
    try std.testing.expectEqual(compiler.unknown_location, compiler.location);
}

test "check compiler releases allocations" {
    const platform = @import("testing.zig").env();
    const Model = struct {
        fn forward(x: Tensor) Tensor {
            return x.add(x);
        }
    };

    // Repeating helps catch leaks that accumulate across compilations or cleanup that only works once.
    for (0..3) |_| {
        var gpa: std.heap.DebugAllocator(.{}) = .init;
        defer std.testing.expectEqual(.ok, gpa.deinit()) catch @panic("compiler leaked allocations");

        const input: Tensor = .init(.{4}, .f32);
        const exe = try compile(gpa.allocator(), std.testing.io, platform, Model.forward, .{input}, .{});
        defer exe.deinit();

        try std.testing.expectEqual(@as(usize, 1), exe.input_shapes.len);
        try std.testing.expectEqual(@as(usize, 1), exe.output_shapes.len);
        try std.testing.expectEqualSlices(i64, input.shape().dims(), exe.output_shapes[0].dims());
        try std.testing.expectEqual(input.dtype(), exe.output_shapes[0].dtype());
    }
}

test "hostSend and hostRecv emit verified StableHLO host transfers" {
    const platform = @import("testing.zig").env();
    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Model = struct {
        fn forward(hashes: Tensor) Tensor {
            const send_tok = ops.hostSend(hashes, 100, null);
            const recvd = ops.hostRecv(.init(.{ .b = hashes.dim(.b), .d = 16 }, .f32), 101, null);
            _ = ops.afterAll(&.{ send_tok, recvd.token });
            return recvd.tensor;
        }
    };

    var compiler = Compiler.init(allocator, io, platform, .{});
    defer compiler.deinit();

    const hashes: Tensor = .init(.{ .b = 4, .c = 24 }, .u32);
    var result = try compiler.emitMlir(Model.forward, .{hashes});
    defer {
        result.output_info.deinit(allocator);
        result.input_info.deinit(allocator);
    }
    _ = result.func.appendTo(compiler.module.body());

    const ir = try std.fmt.allocPrint(allocator, "{f}", .{result.func});
    defer allocator.free(ir);

    try std.testing.expect(std.mem.indexOf(u8, ir, "stablehlo.send") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "handle = 100, type = 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "stablehlo.recv") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "handle = 101, type = 3") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "is_host_transfer = true") != null);
    try std.testing.expect(compiler.nextChannelId() > 101);
}

test "hostSend and hostRecv emit maximal device-0 sharding on multi-device meshes" {
    if (comptime !@import("platform.zig").Target.cpu.isEnabled()) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const platform = try Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 2 } });
    defer platform.deinit(allocator, io);

    const logical: Sharding.LogicalMesh = try .init(.{.model}, &.{.high_bandwidth}, &.{2});
    const strategy: Sharding.Strategy = .suggest(logical, &platform.physical_mesh);
    const tp_mesh = try platform.registerMeshWithStrategy("tp", logical, strategy);

    const Model = struct {
        tp_mesh: *const Sharding.Mesh,

        fn forward(self: @This(), hashes: Tensor) Tensor {
            const send_tok = ops.hostSend(hashes, 100, null);
            const recv_shape = Shape.init(.{ .b = hashes.dim(.b), .d = 16 }, .f32)
                .withPartitioning(self.tp_mesh, .{ .b = .replicated, .d = .replicated });
            const recvd = ops.hostRecv(recv_shape, 101, send_tok);
            return recvd.tensor;
        }
    };

    const meshes = [_]*const Sharding.Mesh{ tp_mesh, platform.replicated_mesh };
    var compiler = Compiler.init(allocator, io, platform, .{ .meshes = &meshes });
    defer compiler.deinit();

    const hashes = Tensor.init(.{ .b = 4, .c = 24 }, .u32)
        .withPartitioning(tp_mesh, .{ .b = .replicated, .c = .replicated });
    var result = try compiler.emitMlir(Model.forward, .{ Model{ .tp_mesh = tp_mesh }, hashes });
    defer {
        result.output_info.deinit(allocator);
        result.input_info.deinit(allocator);
    }

    try addPartitionerOperations(&compiler);
    _ = result.func.appendTo(compiler.module.body());
    try compiler.mlir_pass_manager.runOnOp(compiler.module.operation());

    const ir = try std.fmt.allocPrint(allocator, "{f}", .{compiler.module.operation()});
    defer allocator.free(ir);

    try std.testing.expect(std.mem.indexOf(u8, ir, "sdy.mesh @__zml_single_device_0 = <[], device_ids=[0]>") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "#sdy.sharding_per_value<[<@__zml_single_device_0, []>]>") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "#sdy.sharding_per_value<[<@__zml_single_device_0, []>, <@__zml_single_device_0, []>]>") != null);
}

pub fn nextChannelId(self: *Compiler) i64 {
    self.channel_id += 1;
    return self.channel_id;
}

pub fn reserveChannelId(self: *Compiler, channel_id: i64) void {
    stdx.debug.assert(channel_id > 0, "channel_id must be positive, got {}", .{channel_id});
    self.channel_id = @max(self.channel_id, channel_id);
}

pub fn nextCompositeId(self: *Compiler) i64 {
    self.composite_id += 1;
    return self.composite_id;
}

pub fn mlirType(self: *const Compiler, dt: DataType) *const mlir.Type {
    return self.mlir_known_types.get(dt);
}

pub fn dtype(self: *const Compiler, mlir_type: *const mlir.Type) DataType {
    @setRuntimeSafety(false);
    for (0.., &self.mlir_known_types.values) |i, known_type| {
        if (known_type == mlir_type) return @fromBackingInt(@intCast(i));
    }
    std.debug.panic("Can't convert unknown mlir type to dtype: {f}", .{mlir_type});
}

pub fn abortOOM(self: *Compiler) noreturn {
    _ = self;
    @panic("OOM");
}

pub fn alloc(self: *Compiler, T: type, n: usize) []T {
    return self.arena.allocator().alloc(T, n) catch self.abortOOM();
}

pub fn allocPrint(self: *Compiler, comptime fmt: []const u8, args: anytype) []u8 {
    return std.fmt.allocPrint(self.arena.allocator(), fmt, args) catch self.abortOOM();
}

/// Lookup a mesh by it's name
pub fn mesh(compiler: *const Compiler, name: @EnumLiteral()) *const Sharding.Mesh {
    const name_slice = @tagName(name);
    for (compiler.meshes) |m| {
        if (std.mem.eql(u8, name_slice, m.name)) {
            return m;
        }
    }
    if (name == .replicated) return compiler.platform.replicated_mesh;
    std.debug.panic(
        \\Found no meshes named {s}.
        \\Try passing more meshes to `zml.compile`.
        \\Known meshes: {f}
    , .{ name_slice, stdx.fmt.slice(compiler.meshes) });
}

/// Find a mesh that covers all the given axes
pub fn resolveMesh(compiler: *const Compiler, logical_axes: anytype) *const Sharding.Mesh {
    if (@TypeOf(logical_axes) != []const Shape.Tag) {
        return compiler.resolveMesh(comptime Shape.parseTags(logical_axes));
    }

    var ok_meshe: ?*const Sharding.Mesh = null;
    for (compiler.meshes) |shd| {
        var covers_all: bool = true;
        for (logical_axes) |input_axis| {
            var covers_this: bool = false;
            for (shd.logical.axes.slice()) |existing_axis| {
                if (std.mem.eql(u8, std.mem.span(existing_axis), std.mem.span(input_axis))) {
                    covers_this = true;
                    break;
                }
            }
            covers_all = covers_all and covers_this;
        }
        if (covers_all) {
            if (ok_meshe) |first_match| {
                std.debug.panic(
                    \\Found two meshes covering axes: {any}, expected exacty one.
                    \\- First match: {f}
                    \\- Second match: {f}
                , .{ logical_axes, first_match, shd });
            }
            ok_meshe = shd;
        }
    }

    return ok_meshe orelse std.debug.panic(
        \\Found no meshes covering axes: {any}, expected exacty one.
        \\Try passing more meshes to `zml.compile`.
        \\Known meshes: {f}
    , .{ logical_axes, stdx.fmt.slice(compiler.meshes) });
}

pub fn Typed(comptime func_: anytype) type {
    return struct {
        pub fn compile(
            allocator: std.mem.Allocator,
            io: std.Io,
            platform: *const Platform,
            opts: Options,
            args: std.meta.ArgsTuple(@TypeOf(func_)),
        ) Error!Exe {
            return Compiler.compile(allocator, io, platform, func_, args, opts);
        }
    };
}

pub fn compile(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const Platform,
    comptime func_: anytype,
    args: std.meta.ArgsTuple(@TypeOf(func_)),
    opts: Options,
) Error!Exe {
    return switch (platform.io_impl) {
        .threaded => compileInternal(allocator, io, platform, func_, args, opts),
        .zio => try zio.blockInPlace(struct {
            fn call(allocator_: std.mem.Allocator, io_: std.Io, platform_: *const Platform, args_: @TypeOf(args), opts_: Options) Error!Exe {
                return try compileInternal(allocator_, io_, platform_, func_, args_, opts_);
            }
        }.call, .{ allocator, io, platform, args, opts }),
    };
}

pub fn compileInternal(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const Platform,
    comptime func_: anytype,
    args: std.meta.ArgsTuple(@TypeOf(func_)),
    opts: Options,
) Error!Exe {
    // TODO: Here we have somewhat of a requirement
    // Emitting MLIR requires to have the compiler context available at all times using `Compiler.current()`.
    // If in the future, we inject an Io that is not thread-based, we might have some surprises.
    //
    // I think the correct implementation would be to dispatch `emitMlir` to a thread pool, then wait for the result
    // asynchronously using the provided Io. For now, we'll simply make that blocking as it's not a big deal but keep
    // in mind we might want to revisit that later.
    //
    // This is NOT compatible with std.Io.Evented.
    // It is compatible with zio, hence the blockInPlace above.

    var span: tracer.Span = span: {
        const span_name = try tracer.formatSpanName(allocator, "zml.module.compile", .{
            .program_name = opts.program_name,
            .arg_count = args.len,
        });
        defer allocator.free(span_name);
        break :span .start(span_name);
    };
    defer span.end();

    var compiler: Compiler = .init(allocator, io, platform, opts);
    defer compiler.deinit();

    var result = try compiler.emitMlir(func_, args);
    defer {
        result.output_info.deinit(compiler.allocator);
        result.input_info.deinit(compiler.allocator);
    }

    try addPartitionerOperations(&compiler);

    _ = result.func.appendTo(compiler.module.body());

    // Mesh replication is encoded in shardings within one SPMD executable.
    const num_partitions = compiler.meshes[0].numDevices();
    const num_replicas = 1;
    const num_devices = num_partitions * num_replicas;

    compiler.module.operation().setAttributeByName(
        "mhlo.num_partitions",
        .int(compiler.mlir_ctx, .i32, num_partitions),
    );
    compiler.module.operation().setAttributeByName(
        "mhlo.num_replicas",
        .int(compiler.mlir_ctx, .i32, num_replicas),
    );

    compiler.mlir_pass_manager.runOnOp(compiler.module.operation()) catch |err| switch (err) {
        error.MlirUnexpected => {
            compiler.handleCompilationError(io, compiler.arena.allocator(), opts, err, "Failed to canonicalize invalid MLIR");
            @panic("ZML generated invalid mlir. Please open a bug report");
        },
    };

    const loaded_executable = compiler.compileModuleToPjrtExecutable(opts) catch |err| {
        compiler.handleCompilationError(io, compiler.arena.allocator(), opts, err, "Pjrt failed to compile the following MLIR");
        return err;
    };
    errdefer loaded_executable.deinit(platform.pjrt_api);

    log.debug("\n******** ZML generated MLIR ********\n{f}", .{compiler.module.operation()});

    const exe = try Exe.init(
        allocator,
        platform,
        loaded_executable,
        num_devices,
        num_partitions,
        // This will get copied into exe
        result.input_info.items(.shape),
        result.output_info.items(.shape),
        result.input_info.items(.aliasing_output),
    );
    errdefer exe.deinit();

    opts.progress.completeOne();
    return exe;
}

/// Declare all logical meshes used by this program
fn addPartitionerOperations(ctx: *Compiler) !void {
    const mlir_ctx = ctx.mlir_ctx;
    const module = ctx.module;

    switch (ctx.partitioner) {
        .gspmd => {
            // GSPMD doesn't use meshes, but explicit partitioning operations.
        },
        .shardy => {
            for (ctx.meshes) |shd| {
                _ = shardy.mesh(mlir_ctx, shd.name, shd.sdyMeshAttr(mlir_ctx), .unknown(mlir_ctx)).appendTo(module.body());
            }
            if (ctx.uses_single_device_0_mesh) {
                const single_device_mesh = shardy.MeshAttr.get(mlir_ctx, .{ .axes = &.{}, .device_ids = &.{0} });
                _ = shardy.mesh(mlir_ctx, SINGLE_DEVICE_0_MESH_NAME, single_device_mesh, .unknown(mlir_ctx)).appendTo(module.body());
            }
        },
    }
}

const EmitMlirResult = struct {
    func: *mlir.Operation,
    input_info: std.MultiArrayList(TensorInfo),
    output_info: std.MultiArrayList(TensorInfo),
};

pub const TensorInfo = struct {
    id: Tensor.Id,
    shape: Shape,
    value: *const mlir.Value,

    // Only used for input tensors, stores which output tensor ends up with their buffer
    aliasing_output: ?u32 = null,

    pub fn attributes(info: TensorInfo, compiler: *const Compiler, scope: *const Scope) AttributeList {
        var attrs: AttributeList = .empty;

        const mlir_ctx = compiler.mlir_ctx;
        const mesh_attr = compiler.tensorShardingAttr(info.shape);
        attrs.appendAssumeCapacity(switch (compiler.partitioner) {
            .gspmd => .named(mlir_ctx, "mhlo.sharding", mesh_attr),
            .shardy => shardy.shardingNamedAttr(mlir_ctx, mesh_attr.isA(shardy.TensorShardingAttr).?),
        });

        const memory = scope.id_to_memory.get(info.id) orelse .device;
        if (memory != .device) {
            attrs.appendAssumeCapacity(.named(
                mlir_ctx,
                "mhlo.memory_kind",
                .string(mlir_ctx, compiler.platform.memoryKind(memory)),
            ));
        }

        if (info.aliasing_output) |output_index| {
            attrs.appendAssumeCapacity(
                .named(mlir_ctx, "tf.aliasing_output", .int(mlir_ctx, .i32, output_index)),
            );
        }

        return attrs;
    }
};

const AttributeList = stdx.BoundedArray(mlir.NamedAttribute, 3);

fn emitMlir(compiler: *Compiler, comptime func_: anytype, args: std.meta.ArgsTuple(@TypeOf(func_))) !EmitMlirResult {
    const block = mlir.Block.init(&.{}, &.{});
    errdefer block.deinit();

    const fn_scope: *Scope = compiler.pushBlock(block);
    defer fn_scope.pop();

    var input_info = try createBlockArguments(compiler, fn_scope, &args);
    errdefer input_info.deinit(compiler.allocator);

    var output_info = blk: {
        compiler.activate();
        defer compiler.deactivate();

        var result = @call(.auto, func_, args);
        // Output collection can emit replication constraints, so it is part of tracing.
        break :blk try collectOutputInfo(compiler, fn_scope, &result);
    };
    errdefer output_info.deinit(compiler.allocator);

    // Finalize in a separate function that doesn't depend on `func` type.
    return try finalizeMlirFunc(compiler, fn_scope, input_info, output_info);
}

fn createBlockArguments(compiler: *Compiler, scope: *Scope, v: anytype) error{ OutOfMemory, OpenShardingAtBoundaries }!std.MultiArrayList(TensorInfo) {
    const CreateBlockArgumentsCb = struct {
        compiler: *Compiler,
        scope: *Scope,

        current_argument_id: u32 = 0,
        infos: std.MultiArrayList(TensorInfo) = .empty,

        fn cb(ctx: *@This(), tensor: *const Tensor) error{ OutOfMemory, OpenShardingAtBoundaries }!void {
            // Declare the program argument as a packed u8
            const og_shape = tensor._shape;
            if (og_shape.containsPartitionSpec(.open)) {
                log.err("Executable input {d} has open sharding: {f}. Specify a logical mesh axis or .replicated for every dimension.", .{ ctx.current_argument_id, og_shape });
                return error.OpenShardingAtBoundaries;
            }
            const packed_shape = og_shape.packedShape();
            const mlir_ctx = ctx.compiler.mlir_ctx;
            const mlir_type = mlirx.Type.rankedTensor(mlir_ctx, packed_shape);
            var location: *const mlir.Location = ctx.compiler.unknown_location;
            if (ctx.compiler.options.store) |store| {
                if (store.id_to_sources.get(tensor.id)) |sources| {
                    location = location.named(mlir_ctx, sources.tensors[0].name);
                }
            }
            var value = ctx.scope.block.addArgument(mlir_type, location);

            // But immediately create the MLIR value corresponding to the fp4 data.
            // That way the user code only sees a proper fp4 tensor.
            if (tensor.dtype().bitSizeOf() < 8) {
                value = unpack(ctx.compiler, ctx.scope, og_shape, value);
            }
            const gop = ctx.scope.id_to_argument.getOrPutValue(ctx.scope.arena.allocator(), tensor.id, value) catch @panic("OOM");
            if (gop.found_existing) std.debug.panic("Tensor with id {} has already been used once as an argument", .{tensor.id});

            // Associate each input argument with their own buffer
            ctx.scope.id_to_donation.putNoClobber(ctx.scope.arena.allocator(), tensor.id, .{ .implicit = ctx.current_argument_id }) catch @panic("OOM");

            defer ctx.current_argument_id += 1;

            try ctx.infos.append(ctx.compiler.allocator, .{
                .id = tensor.id,
                .shape = og_shape,
                .value = value,
            });
        }
    };

    var context: CreateBlockArgumentsCb = .{ .compiler = compiler, .scope = scope };
    errdefer context.infos.deinit(compiler.allocator);

    try meta.visit(CreateBlockArgumentsCb.cb, &context, v);

    return context.infos;
}

fn collectOutputInfo(compiler: *Compiler, scope: *Scope, v: anytype) error{ OutOfMemory, OpenShardingAtBoundaries }!std.MultiArrayList(TensorInfo) {
    const CollectOutputInfoCb = struct {
        compiler: *Compiler,
        scope: *Scope,

        infos: std.MultiArrayList(TensorInfo) = .empty,

        fn cb(ctx: *@This(), tensor: *const Tensor) !void {
            // Outputs with no declared sharding default to replication. Constrain the
            // returned value so the partitioner produces a replicated output buffer.
            const output = if (tensor.shape()._sharding.mesh != null or tensor.shape().isFullyReplicated()) tensor.* else tensor.replicate();
            const og_shape = output.shape();
            if (og_shape.containsPartitionSpec(.open)) {
                log.err("Executable output {d} has open sharding: {f}. Specify a logical mesh axis or .replicated for every dimension.", .{ ctx.infos.len, og_shape });
                return error.OpenShardingAtBoundaries;
            }
            var value = ctx.scope.id_to_argument.get(output.id) orelse
                output._value orelse
                @panic("no value found for output tensor");

            if (tensor.dtype().bitSizeOf() < 8) {
                value = repack(ctx.compiler, ctx.scope, og_shape, value);
            }

            try ctx.infos.append(ctx.compiler.allocator, .{
                .id = tensor.id,
                // const packed_shape = og_shape.packedShape();
                // TODO: clarify why this og_shape and not packedShape()
                .shape = og_shape,
                .value = value,
            });
        }
    };

    var context: CollectOutputInfoCb = .{ .compiler = compiler, .scope = scope };
    errdefer context.infos.deinit(compiler.allocator);

    try meta.visit(CollectOutputInfoCb.cb, &context, v);
    return context.infos;
}

fn finalizeMlirFunc(compiler: *Compiler, fn_scope: *Scope, input_info: std.MultiArrayList(TensorInfo), output_info: std.MultiArrayList(TensorInfo)) error{OutOfMemory}!EmitMlirResult {
    var arena_state = std.heap.ArenaAllocator.init(compiler.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const mlir_ctx = compiler.mlir_ctx;

    const fn_return = func.returns(mlir_ctx, output_info.items(.value), .unknown(mlir_ctx));
    _ = fn_return.appendTo(fn_scope.block);

    // Resolve donations
    for (0.., output_info.items(.id)) |output_index, output_id| {
        if (fn_scope.id_to_donation.get(output_id)) |donation| {
            const donated_input = switch (donation) {
                // don't emit implicit donation since they modify the way the function is called
                .implicit => continue,
                .explicit => |input| input,
            };
            const aliasing_output: *?u32 = &input_info.items(.aliasing_output)[donated_input];
            if (aliasing_output.*) |previous_aliased_output| {
                std.debug.panic("Input {d} buffer {} was reused twice with `reuseBuffer` for output {} and output {}. Expected `reuseBuffer` to be called at most once", .{ donated_input, input_info.items(.shape)[donated_input], previous_aliased_output, output_index });
            }
            aliasing_output.* = @intCast(output_index);
        }
    }

    // Input mesh/memory/aliasing attributes
    const input_attributes = try arena.alloc(*const mlir.Attribute, input_info.len);
    for (0.., input_attributes) |i, *input_attrs| {
        const attrs_list = input_info.get(i).attributes(compiler, fn_scope);
        input_attrs.* = .dict(mlir_ctx, attrs_list.constSlice());
    }

    // Output mesh/memory attributes
    const output_attributes = try arena.alloc(*const mlir.Attribute, output_info.len);
    for (0.., output_attributes) |i, *output_attrs| {
        const attrs_list = output_info.get(i).attributes(compiler, fn_scope);
        output_attrs.* = .dict(mlir_ctx, attrs_list.constSlice());
    }

    const input_types = try arena.alloc(*const mlir.Type, input_info.len);
    for (input_types, 0..) |*input_type, i| input_type.* = fn_scope.block.argument(i).type_();

    const output_types = try arena.alloc(*const mlir.Type, output_info.len);
    for (output_types, output_info.items(.value)) |*output_type, value| output_type.* = value.type_();

    const mlir_func = func.func(mlir_ctx, .{
        .name = "main",
        .args = input_types,
        .results = output_types,
        .block = fn_scope.block,
        .location = .unknown(mlir_ctx),
        .args_attributes = input_attributes,
        .results_attributes = output_attributes,
        .verify = false,
    });

    return .{
        .func = mlir_func,
        .input_info = input_info,
        .output_info = output_info,
    };
}

fn unpack(compiler: *Compiler, scope: *Scope, og_shape: Shape, tensor_value: *const mlir.Value) *const mlir.Value {
    const true_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, og_shape);
    const elem_per_bytes = @divExact(8, og_shape.dtype().bitSizeOf());
    const intermediary_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, og_shape.splitAxis(-1, .{ -1, elem_per_bytes }));

    const bit_cast_op = stablehlo.bitcast_convert(
        compiler.mlir_ctx,
        tensor_value,
        intermediary_type,
        .unknown(compiler.mlir_ctx),
    ).appendTo(scope.block);

    const reshape_op = stablehlo.reshape(
        compiler.mlir_ctx,
        bit_cast_op.result(0),
        true_type,
        .unknown(compiler.mlir_ctx),
    ).appendTo(scope.block);

    return reshape_op.result(0);
}

fn repack(compiler: *Compiler, scope: *Scope, og_shape: Shape, value: *const mlir.Value) *const mlir.Value {
    const packed_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, og_shape.packedShape());
    const elem_per_bytes = @divExact(8, og_shape.dtype().bitSizeOf());
    const intermediary_type = mlirx.Type.rankedTensor(compiler.mlir_ctx, og_shape.splitAxis(-1, .{ -1, elem_per_bytes }));

    const reshape_op = stablehlo.reshape(
        compiler.mlir_ctx,
        value,
        intermediary_type,
        .unknown(compiler.mlir_ctx),
    ).appendTo(scope.block);

    const bit_cast_op = stablehlo.bitcast_convert(
        compiler.mlir_ctx,
        reshape_op.result(0),
        packed_type,
        .unknown(compiler.mlir_ctx),
    ).appendTo(scope.block);

    return bit_cast_op.result(0);
}

fn validateMeshes(meshes: []const *const Sharding.Mesh) !void {
    stdx.debug.assert(meshes.len >= 1, "Waiting at leat 1 mesh strategy to be implemented", .{});

    for (meshes) |m| {
        const num_replicas = m.numReplicas();
        if (num_replicas > 1 and !std.mem.eql(u8, "replicated", m.name)) {
            // This seems like a performance footgun, rather that something anyone would want to use.
            // It's generally better to have meshes that cover all devices,
            // even if later it means that some mesh axis is never used.
            // Otherwise a "sharded" tensor can in fact be replicated because the underlying mesh has replicas
            // TODO(#914): decide if we should forbid this altogether
            // currently DirectMemoryWriter tests have replicated meshes depending on the platform they target
            log.warn("Mesh({s}) has numReplicas() == {d}. This imply that all tensor put on this mesh will be implicitly replicated {d} times.\n{f}", .{ m.name, num_replicas, num_replicas, m });
        }
        log.debug("Using {f}", .{m});
    }

    const first = meshes[0];
    const devices = first.numDevices();

    for (meshes[1..]) |m| {
        if (m.numDevices() != devices) {
            // todo: deviceAssignments should also be checked for consistency here, but for simplicity we just check the cardinality numbers
            return error.InconsistentMesheCardinality;
        }
    }
}

pub fn tensorShardingAttr(
    compiler: *const Compiler,
    shape: Shape,
) *const mlir.Attribute {
    const mesh_ = shape._sharding.mesh orelse compiler.platform.replicated_mesh;
    return switch (compiler.partitioner) {
        .shardy => mesh_.sdyShardingAttrForShape(compiler.mlir_ctx, shape).attribute(),
        .gspmd => mesh_.gspmdShardingAttrForShape(compiler.mlir_ctx, shape) catch @panic("Shape dimensions must be divisible by their mesh partitions"),
    };
}

fn setXlaOverrideFlag(map: *c.upb_Map, flag: []const u8, value: anytype, upb_arena: *c.upb_Arena) !void {
    const result = c.upb_Map_Set(
        map,
        .{ .str_val = upb.stringView(flag) },
        .{ .msg_val = blk: {
            const field = try upb.new(c.xla_OptionOverrideProto, upb_arena);
            switch (@typeInfo(@TypeOf(value))) {
                .bool => c.xla_OptionOverrideProto_set_bool_field(field, value),
                .comptime_int, .int => c.xla_OptionOverrideProto_set_int_field(field, @intCast(value)),
                .comptime_float, .float => c.xla_OptionOverrideProto_set_double_field(field, @floatCast(value)),
                .@"union" => {
                    if (@TypeOf(value) == Options.FlagOverride.Value) {
                        switch (value) {
                            .bool => |v| c.xla_OptionOverrideProto_set_bool_field(field, v),
                            .int => |v| c.xla_OptionOverrideProto_set_int_field(field, v),
                            .double => |v| c.xla_OptionOverrideProto_set_double_field(field, v),
                            .string => |v| c.xla_OptionOverrideProto_set_string_field(field, upb.stringView(v)),
                        }
                    } else std.debug.panic("Unsupported value type: {}", .{@TypeOf(value)});
                },
                else => c.xla_OptionOverrideProto_set_string_field(field, upb.stringView(value)),
            }
            break :blk @ptrCast(field);
        } },
        upb_arena,
    );

    if (result == false) {
        return std.mem.Allocator.Error.OutOfMemory;
    }
}

fn compileModuleToPjrtExecutable(compiler: *Compiler, opts: Options) !*pjrt.LoadedExecutable {
    const use_shardy_partitioner = switch (compiler.partitioner) {
        .shardy => true,
        .gspmd => false,
    };

    const platform = compiler.platform;
    const main_mesh = compiler.meshes[0];
    // Mesh replicas are part of the SPMD device set, not XLA program replicas.
    const num_partitions: i32 = @intCast(main_mesh.numDevices());
    const num_replicas = 1;

    const device_assignment = try main_mesh.deviceAssignment(compiler.allocator);
    defer compiler.allocator.free(device_assignment);

    var arena = std.heap.ArenaAllocator.init(compiler.allocator);
    defer arena.deinit();
    var upb_alloc: upb.Allocator = .init(arena.allocator());
    const upb_arena = c.upb_Arena_Init(null, 0, upb_alloc.inner());
    defer c.upb_Arena_Free(upb_arena);
    const options = blk: {
        const options = try upb.new(c.xla_CompileOptionsProto, upb_arena);
        c.xla_CompileOptionsProto_set_executable_build_options(options, executable_build_options_blk: {
            const exec_build_options = try upb.new(c.xla_ExecutableBuildOptionsProto, upb_arena);
            c.xla_ExecutableBuildOptionsProto_set_device_ordinal(exec_build_options, -1);
            c.xla_ExecutableBuildOptionsProto_set_num_replicas(exec_build_options, num_replicas);
            c.xla_ExecutableBuildOptionsProto_set_num_partitions(exec_build_options, num_partitions);
            c.xla_ExecutableBuildOptionsProto_set_use_spmd_partitioning(exec_build_options, true);
            c.xla_ExecutableBuildOptionsProto_set_use_shardy_partitioner(exec_build_options, use_shardy_partitioner);

            // Tell XLA how much device memory PJRT actually made available.
            // Without this, the GPU scheduler falls back to 80% of physical
            // memory. Programs whose donated inputs and outputs exceed that
            // artificial limit get a zero-byte temporary-memory budget and
            // can trigger excessive rematerialization.
            var device_memory_size: ?u64 = null;
            for (platform.devices) |device| {
                const bytes_limit = device.memoryStats().bytes_limit orelse {
                    device_memory_size = null;
                    break;
                };
                device_memory_size = @min(device_memory_size orelse bytes_limit, bytes_limit);
            }
            if (device_memory_size) |bytes_limit| {
                // HACK: See `Options.extra_device_memory_bytes`.
                c.xla_ExecutableBuildOptionsProto_set_device_memory_size(exec_build_options, @intCast(bytes_limit + opts.extra_device_memory_bytes));
            }

            c.xla_ExecutableBuildOptionsProto_set_device_assignment(exec_build_options, device_assignment_blk: {
                const device_assignment_proto = try upb.new(c.xla_DeviceAssignmentProto, upb_arena);

                c.xla_DeviceAssignmentProto_set_replica_count(device_assignment_proto, num_replicas);
                c.xla_DeviceAssignmentProto_set_computation_count(device_assignment_proto, num_partitions);

                const computation_devices = c.xla_DeviceAssignmentProto_resize_computation_devices(
                    device_assignment_proto,
                    @intCast(num_partitions),
                    upb_arena,
                );

                for (computation_devices[0..@intCast(num_partitions)], 0..) |*computation_device, i| {
                    computation_device.* = try upb.new(c.xla_DeviceAssignmentProto_ComputationDevice, upb_arena);
                    _ = c.xla_DeviceAssignmentProto_ComputationDevice_add_replica_device_ids(
                        computation_device.*,
                        @intCast(device_assignment[@intCast(i)]),
                        upb_arena,
                    );
                }

                break :device_assignment_blk device_assignment_proto;
            });

            break :executable_build_options_blk exec_build_options;
        });

        const overrides_map = c._xla_CompileOptionsProto_env_option_overrides_mutable_upb_map(options, upb_arena);
        switch (platform.target) {
            .cuda => {
                // NVIDIA recommends these settings
                // https://github.com/NVIDIA/JAX-Toolbox?tab=readme-ov-file#environment-variables
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_latency_hiding_scheduler", true, upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_experimental_scaled_dot_with_tile_ir", true, upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_experimental_enable_subchannel_dequantisation_fusion", true, upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_unsupported_enable_triton_multi_output_fusion", true, upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_command_buffer_scheduling_mode", "CONCURRENT", upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_command_buffer_update_mode", "SKIP_TEMP", upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_experimental_use_collective_kernels", "COLLECTIVE_KERNEL_ALL_REDUCE", upb_arena);
                // Add collectives to the default list
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_command_buffer", "COLLECTIVES_KERNEL,COLLECTIVES,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,FUSION", upb_arena);
                // With SKIP_TEMP, captured NCCL collectives can retain stale physical mappings
                // if VMM reclaims their backing under memory pressure, causing silent corruption.
                // Enable user buffers to assign color 1 and receive the reclaim exemption:
                // https://github.com/openxla/xla/pull/46029
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_nccl_user_buffers", true, upb_arena);
                // Enable for both Blackwell+ and Ampere+
                // try setXlaOverrideFlag(overrides_map, "xla_gpu_cudnn_gemm_fusion_level", 2, upb_arena);
            },
            .rocm => {
                try setXlaOverrideFlag(overrides_map, "xla_gpu_command_buffer_scheduling_mode", "CONCURRENT", upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_command_buffer_update_mode", "SKIP_TEMP", upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_experimental_use_collective_kernels", "COLLECTIVE_KERNEL_ALL_REDUCE", upb_arena);
                // Only capture all-reduce and all-gather collectives in HIP graphs; other collective types execute outside command buffers since they are unsupported in HIP graphs.
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_collectives_command_buffer_filter", "ALLREDUCE,ALLGATHER", upb_arena);
                // Add collectives to the default list
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_command_buffer", "COLLECTIVES_KERNEL,COLLECTIVES,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,FUSION", upb_arena);
                // With SKIP_TEMP, captured NCCL collectives can retain stale physical mappings
                // if VMM reclaims their backing under memory pressure, causing silent corruption.
                // Enable user buffers to assign color 1 and receive the reclaim exemption:
                // https://github.com/openxla/xla/pull/46029
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_nccl_user_buffers", true, upb_arena);
                // Enables fusion to produce output for multiple separate output.
                try setXlaOverrideFlag(overrides_map, "xla_gpu_unsupported_enable_triton_multi_output_fusion", true, upb_arena);
                // Rearranges operations so that communication between GPUs happens in the background while the compute units are busy doing computation.
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_latency_hiding_scheduler", true, upb_arena);
            },
            .metal => {
                try setXlaOverrideFlag(overrides_map, "xla_gpu_ftz", true, upb_arena);
            },
            .oneapi => {
                try setXlaOverrideFlag(overrides_map, "xla_gpu_autotune_level", 0, upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_enable_command_buffer", "CUBLASLT,CUSTOM_CALL,FUSION", upb_arena);
                try setXlaOverrideFlag(overrides_map, "xla_gpu_command_buffer_scheduling_mode", "CONCURRENT", upb_arena);
                // FIXME: Probably a problem in the Intel plugin.
                // Small SYCL graphs consume device memory outside the XLA buffer pool.
                try setXlaOverrideFlag(overrides_map, "xla_gpu_graph_min_graph_size", 16, upb_arena);

                // Grouped GEMM still needs a oneDNN lowering.
                try setXlaOverrideFlag(overrides_map, "xla_gpu_experimental_use_ragged_dot_grouped_gemm", false, upb_arena);
            },
            else => {},
        }

        for (opts.xla_flags_override) |flag_override| {
            try setXlaOverrideFlag(overrides_map, flag_override.name, flag_override.value, upb_arena);
        }

        if (opts.xla_dump_to) |xla_dump_to| {
            try setXlaOverrideFlag(overrides_map, "xla_dump_to", xla_dump_to, upb_arena);
            try setXlaOverrideFlag(overrides_map, "xla_dump_hlo_as_proto", true, upb_arena);
            if (opts.xla_dump_fusion_visualization) {
                try setXlaOverrideFlag(overrides_map, "xla_dump_fusion_visualization", true, upb_arena);
            }
            if (opts.xla_dump_hlo_pass_re) |re| {
                try setXlaOverrideFlag(overrides_map, "xla_dump_hlo_pass_re", re, upb_arena);
            }
            if (opts.xla_dump_emitter_re) |re| {
                try setXlaOverrideFlag(overrides_map, "xla_dump_emitter_re", re, upb_arena);
            }
        }

        switch (platform.target) {
            .rocm, .cuda, .oneapi => if (std.c.getenv("ZML_AUTOTUNE_CACHE_DIR")) |path| {
                try setXlaOverrideFlag(overrides_map, "xla_gpu_per_fusion_autotune_cache_dir", std.mem.span(path), upb_arena);
            },
            else => {},
        }

        break :blk options;
    };

    return try pjrtx.Client.compile(
        platform.pjrt_client,
        platform.pjrt_api,
        compiler.allocator,
        compiler.io,
        compiler.module,
        try upb.serialize(options, upb_arena),
    );
}

fn handleCompilationError(compiler: *Compiler, io: std.Io, allocator: std.mem.Allocator, opts: Options, err: anyerror, msg: []const u8) void {
    const module_op = compiler.module.operation().fmt(.{ .debug_info = true, .debug_info_pretty_form = true });
    const truncated_msg = "...<truncated>";
    var too_big: bool = true;

    const buffer: []u8 = allocator.alloc(u8, 8192) catch {
        log.err("{s} ({}):\n{f}", .{ msg, err, module_op });
        return;
    };
    defer allocator.free(buffer);

    var buffer_writer: std.Io.Writer = .fixed(buffer);
    const module_mlir: []const u8 = module_mlir: {
        module_op.format(&buffer_writer) catch {
            @memcpy(buffer[8192 - truncated_msg.len ..], truncated_msg);
            too_big = true;
            break :module_mlir buffer;
        };
        too_big = false;
        break :module_mlir buffer_writer.buffered();
    };

    log.err("{s} ({}):\n{s}", .{ msg, err, module_mlir });
    if (!too_big) return;

    if (opts.xla_dump_to == null) {
        log.warn("To see the full .mlir, set `zml.Compiler.Options.xla_dump_to`", .{});
        return;
    }

    const xla_dir = opts.xla_dump_to.?;
    const dir = std.Io.Dir.openDirAbsolute(io, xla_dir, .{}) catch dir: {
        std.Io.Dir.createDirAbsolute(io, xla_dir, .default_dir) catch |e| {
            log.err("Failed to dump mlir to {s}: {}", .{ xla_dir, e });
            return;
        };
        break :dir std.Io.Dir.openDirAbsolute(io, xla_dir, .{}) catch unreachable;
    };
    defer dir.close(io);

    const filename = std.fmt.allocPrint(allocator, "{s}.mlir", .{opts.program_name}) catch return;
    defer allocator.free(filename);

    const mlir_file = dir.createFile(io, filename, .{ .truncate = true }) catch |e| {
        log.err("Failed to dump mlir to {s}/{s}: {}", .{ xla_dir, filename, e });
        return;
    };
    defer mlir_file.close(io);

    // Reuse the previously allocated buffer
    var mlir_file_writer = mlir_file.writer(io, buffer);
    module_op.format(&mlir_file_writer.interface) catch |e| {
        log.err("Partial mlir dump at: {s}/{s} ({})", .{ xla_dir, filename, e });
        return;
    };
    mlir_file_writer.flush() catch |e| {
        log.err("Failed to dump mlir to {s}/{s}: {}", .{ xla_dir, filename, e });
        return;
    };

    log.warn("Full .mlir at: {s}/{s}", .{ xla_dir, filename });
}

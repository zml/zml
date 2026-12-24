const std = @import("std");

const arith = @import("mlir/dialects/arith");
const cf = @import("mlir/dialects/cf");
const common = @import("dsl/common/builder");
const func = @import("mlir/dialects/func");
const llvm = @import("mlir/dialects/llvm");
const math = @import("mlir/dialects/math");
const mlir = @import("mlir");
const scf = @import("mlir/dialects/scf");
const stdx = @import("stdx");
const ttir = @import("mlir/dialects/ttir");

const dtypes = @import("dtype.zig");
pub const DType = dtypes.DType;
const isFloatDtype = dtypes.isFloatDtype;
const dtypeBitwidth = dtypes.dtypeBitwidth;
const intBitwidth = dtypes.intBitwidth;

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Builder);
    std.testing.refAllDecls(Value);
}

pub const Value = struct {
    inner: *const mlir.Value,
    kernel: ?*Builder = null,

    pub const Shape = stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK);

    pub fn type_(self: Value) *const mlir.Type {
        return self.inner.type_();
    }

    fn kern(self: Value) *Builder {
        return self.kernel orelse @panic("Value has no owning kernel; use Builder.* helpers instead");
    }

    pub fn elemType(self: Value) *const mlir.Type {
        if (self.type_().isA(mlir.ShapedType)) |shaped| return shaped.elementType();
        return self.type_();
    }

    pub fn isTensor(self: Value) bool {
        return self.type_().isA(mlir.ShapedType) != null;
    }

    pub fn rank(self: Value) usize {
        if (self.type_().isA(mlir.ShapedType)) |shaped| return shaped.rank();
        return 0;
    }

    pub fn dim(self: Value, i: usize) i64 {
        return self.type_().isA(mlir.ShapedType).?.dimension(i);
    }

    pub fn shape(self: Value) Shape {
        var out: Shape = .empty;
        if (self.type_().isA(mlir.ShapedType)) |shaped| {
            const r = shaped.rank();
            for (0..r) |i| out.appendAssumeCapacity(shaped.dimension(i));
        }
        return out;
    }

    pub fn isFloatElem(self: Value) bool {
        const et = self.elemType();
        inline for (comptime std.meta.fieldNames(mlir.FloatTypes)) |field_name| {
            if (et.isA(mlir.FloatType(@field(mlir.FloatTypes, field_name))) != null) return true;
        }
        return false;
    }

    pub fn isIntElem(self: Value) bool {
        return self.elemType().isA(mlir.IntegerType) != null;
    }

    pub fn add(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.addf(l, r) else k.addi(l, r);
    }

    pub fn sub(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.subf(l, r) else k.subi(l, r);
    }

    pub fn mul(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.mulf(l, r) else k.muli(l, r);
    }

    pub fn div(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.divf(l, r) else k.divsi(l, r);
    }

    pub fn rem(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.remf(l, r) else k.remsi(l, r);
    }

    /// Ceil-div: `(x + (div - 1)) // div`. Comptime rhs folds `rhs - 1`.
    pub fn cdiv(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return switch (@typeInfo(@TypeOf(rhs))) {
            .comptime_int, .comptime_float => k.divsi(l.add(rhs - 1), r),
            else => k.divsi(k.addi(l, r.sub(1)), r),
        };
    }

    pub fn bitAnd(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return k.andi(l, r);
    }

    pub fn bitOr(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return k.ori(l, r);
    }

    pub fn minimum(self: Value, rhs: anytype) Value {
        return self.kern().minimum(self, rhs);
    }
    pub fn minimumOpts(self: Value, rhs: anytype, opts: MinMaxOpts) Value {
        return self.kern().minimumOpts(self, rhs, opts);
    }

    pub fn maximum(self: Value, rhs: anytype) Value {
        return self.kern().maximum(self, rhs);
    }
    pub fn maximumOpts(self: Value, rhs: anytype, opts: MinMaxOpts) Value {
        return self.kern().maximumOpts(self, rhs, opts);
    }

    pub fn lt(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.olt, l, r) else k.cmpi(.slt, l, r);
    }
    pub fn le(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.ole, l, r) else k.cmpi(.sle, l, r);
    }
    pub fn gt(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.ogt, l, r) else k.cmpi(.sgt, l, r);
    }
    pub fn ge(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.oge, l, r) else k.cmpi(.sge, l, r);
    }
    pub fn eq(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.oeq, l, r) else k.cmpi(.eq, l, r);
    }
    pub fn ne(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.broadcast(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.one, l, r) else k.cmpi(.ne, l, r);
    }

    pub fn to(self: Value, dtype: DType) Value {
        return self.kern().cast(self, dtype);
    }
    pub fn bitCast(self: Value, dtype: DType) Value {
        return self.kern().bitCast(self, dtype);
    }
    pub fn toOpts(self: Value, dtype: DType, opts: CastOpts) Value {
        return self.kern().castOpts(self, dtype, opts);
    }

    pub fn expandDims(self: Value, axis: i32) Value {
        return self.kern().expandDims(self, axis);
    }

    pub fn splatTo(self: Value, shape_: []const i64) Value {
        return self.kern().splat(self, shape_);
    }

    pub fn sum(self: Value) Value {
        return self.kern().sum(self);
    }
    pub fn sumOpts(self: Value, opts: ReduceOpts) Value {
        return self.kern().sumOpts(self, opts);
    }

    pub fn max(self: Value) Value {
        return self.kern().max(self);
    }
    pub fn maxOpts(self: Value, opts: ReduceOpts) Value {
        return self.kern().maxOpts(self, opts);
    }

    pub fn min(self: Value) Value {
        return self.kern().min(self);
    }
    pub fn minOpts(self: Value, opts: ReduceOpts) Value {
        return self.kern().minOpts(self, opts);
    }

    pub fn cumsum(self: Value) Value {
        return self.kern().cumsum(self);
    }
    pub fn cumsumOpts(self: Value, opts: ScanOpts) Value {
        return self.kern().cumsumOpts(self, opts);
    }

    pub fn cumprod(self: Value) Value {
        return self.kern().cumprod(self);
    }
    pub fn cumprodOpts(self: Value, opts: ScanOpts) Value {
        return self.kern().cumprodOpts(self, opts);
    }

    pub fn gather(self: Value, indices: Value, axis: i32) Value {
        return self.kern().gather(self, indices, axis);
    }

    pub fn abs(self: Value) Value {
        return self.kern().abs(self);
    }

    pub fn addPtr(self: Value, offset: anytype) Value {
        const k = self.kern();
        const off: Value = if (@TypeOf(offset) == Value) offset else k.lift(offset);
        const ptr = if (!self.isTensor() and off.isTensor()) k.splat(self, off.shape().constSlice()) else self;
        const off2 = if (self.isTensor() and !off.isTensor()) k.splat(off, self.shape().constSlice()) else off;
        return k.addptr(ptr, off2);
    }
};

/// Normalize a possibly-negative axis into `[0, ndim)`, matching Triton's `_wrap_axis`.
fn normalizedAxis(axis: i32, ndim: usize) ?i32 {
    const n: i32 = @intCast(ndim);
    if (axis < -n or axis >= n) return null;
    return if (axis >= 0) axis else axis + n;
}

fn wrapAxis(axis: i32, ndim: usize) i32 {
    return normalizedAxis(axis, ndim) orelse {
        const n: i32 = @intCast(ndim);
        std.debug.panic("invalid axis {d}. Expected {d} <= axis < {d}", .{ axis, -n, n });
    };
}

test "axis bounds exclude both out-of-range endpoints and all scalar axes" {
    try std.testing.expect(normalizedAxis(-3, 2) == null);
    try std.testing.expect(normalizedAxis(2, 2) == null);
    try std.testing.expect(normalizedAxis(-1, 0) == null);
    try std.testing.expect(normalizedAxis(0, 0) == null);
    try std.testing.expectEqual(@as(i32, 0), wrapAxis(-2, 2));
    try std.testing.expectEqual(@as(i32, 1), wrapAxis(1, 2));
}

fn computeReducedType(src_shape: []const i64, axis: i32, elem: *const mlir.Type) *const mlir.Type {
    if (src_shape.len <= 1) return elem;
    var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
    for (src_shape, 0..) |d, i| {
        if (@as(i32, @intCast(i)) != axis) out.appendAssumeCapacity(d);
    }
    return .rankedTensor(out.constSlice(), elem);
}

pub const ArgSpec = struct {
    name: []const u8,
    kind: Kind,

    pub const Kind = union(enum) {
        ptr: DType,
        scalar: DType,
        tensor: struct { []const i64, DType },
        ptr_opts: PtrOpts,
        scalar_opts: ScalarOpts,
    };

    pub const PtrOpts = struct {
        dtype: DType,
        address_space: i32 = 1,
        divisibility: ?u32 = 16,
    };

    pub const ScalarOpts = struct {
        dtype: DType,
        divisibility: ?u32 = null,
    };
};

pub const FinishError = error{InvalidMlir} || std.mem.Allocator.Error || std.Io.Writer.Error;

pub const ClampOpts = struct {
    propagate_nan: ttir.PropagateNan = .none,
};

pub const HistogramOpts = struct {
    mask: ?Value = null,
};

pub const PrintOpts = struct {
    hex: bool = false,
};

/// `axis=null` reduces all dims. Negative axes count from the last dimension.
pub const ReduceOpts = struct {
    axis: ?i32 = null,
    keep_dims: bool = false,
};

/// Negative axes count from the last dimension.
pub const ScanOpts = struct {
    axis: i32 = 0,
    reverse: bool = false,
};

pub const LoadOpts = struct {
    mask: ?Value = null,
    other: ?Value = null,
    cache_modifier: ttir.CacheModifier = .none,
    eviction_policy: ttir.EvictionPolicy = .normal,
    @"volatile": bool = false,
};

pub const StoreOpts = struct {
    mask: ?Value = null,
    cache_modifier: ttir.CacheModifier = .none,
    eviction_policy: ttir.EvictionPolicy = .normal,
};

pub const ReshapeOpts = struct {
    can_reorder: bool = false,
    efficient_layout: bool = false,
};

pub const DotOpts = struct {
    input_precision: ttir.InputPrecision = .tf32,
    max_num_imprecise_acc: i32 = 0,
};

pub const FpToFpOpts = struct {
    rounding: ?ttir.RoundingMode = null,
};

pub const AtomicRMWOpts = struct {
    mask: ?Value = null,
    sem: ttir.MemSemantic = .acq_rel,
    scope: ttir.MemSyncScope = .gpu,
};

pub const AtomicCasOpts = struct {
    sem: ttir.MemSemantic = .acq_rel,
    scope: ttir.MemSyncScope = .gpu,
};

pub const DotScaledOpts = struct {
    fast_math: bool = false,
    lhs_k_pack: bool = true,
    rhs_k_pack: bool = true,
};

pub const ExternElementwiseOpts = struct {
    is_pure: bool = true,
};

pub const DescriptorLoadOpts = struct {
    cache_modifier: ttir.CacheModifier = .none,
    eviction_policy: ttir.EvictionPolicy = .normal,
};

pub const InlineAsmOpts = struct {
    is_pure: bool = true,
    pack: i32 = 1,
};

/// Negative `dim` counts from the last dimension.
pub const CatOpts = struct {
    can_reorder: bool = false,
    dim: i32 = 0,
};

pub const CastOpts = struct {
    fp_downcast_rounding: ?ttir.RoundingMode = null,
    bitcast: bool = false,
};

pub const MinMaxOpts = struct {
    propagate_nan: ttir.PropagateNan = .none,
};

pub const DeviceAssertOpts = struct {
    mask: ?Value = null,
};

pub const ReturnIfOpts = struct {
    inline_return: bool = false,
};

pub fn ForScope(comptime N: usize) type {
    return common.ForScope(Builder, Value, N);
}

/// `if (cond) { ...; return; }`: `close` returns at the end of the body,
/// then the kernel continues after it.
pub const ReturnIfScope = struct {
    kernel: *Builder,
    ret_block: *mlir.Block,
    cont_block: *mlir.Block,
    opts: ReturnIfOpts,

    pub fn close(self: *ReturnIfScope) void {
        const k = self.kernel;
        if (self.opts.inline_return) {
            _ = ttir.return_(k.ctx, &.{}, k.loc()).appendTo(self.ret_block);
        } else {
            _ = cf.br(k.ctx, k.exitBlock(), &.{}, k.loc()).appendTo(self.ret_block);
        }
        k.popBlock();
        k.continueIn(self.cont_block);
    }
};

pub const IfOnlyScope = common.IfOnlyScope(Builder, Value);

pub fn IfScope(comptime N: usize) type {
    return common.IfScope(Builder, Value, N);
}

pub fn WhileScope(comptime N: usize, comptime M: usize) type {
    return common.WhileScope(Builder, Value, N, M);
}

pub fn ReduceArgs(comptime CtxT: type) type {
    return struct {
        src: Value,
        /// Negative axes count from the last dimension.
        axis: i32,
        elem: *const mlir.Type,
        result: *const mlir.Type,
        combine: *const fn (*Builder, Value, Value, CtxT) Value,
    };
}

pub fn ScanArgs(comptime CtxT: type) type {
    return struct {
        src: Value,
        /// Negative axes count from the last dimension.
        axis: i32,
        reverse: bool = false,
        elem: *const mlir.Type,
        result: *const mlir.Type,
        combine: *const fn (*Builder, Value, Value, CtxT) Value,
    };
}

pub fn registerDialects(registry: *mlir.DialectRegistry) void {
    inline for (.{ func, ttir, arith, scf, math, cf, llvm }) |dialect| dialect.registerDialect(registry);
}

pub const Builder = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    ctx: *mlir.Context,
    module: *mlir.Module,
    name: []const u8,
    func_op: ?*mlir.Operation,
    entry_block: ?*mlir.Block,
    exit_block: ?*mlir.Block = null,
    block_stack: common.BlockStack = .{},

    /// `noinline` is a Zig keyword — write `.{ .@"noinline" = true }`.
    pub const Opts = struct {
        @"noinline": bool = false,
    };

    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *mlir.Context,
        name: []const u8,
        args: []const ArgSpec,
    ) !Builder {
        return initOpts(allocator, ctx, name, args, .{});
    }

    pub fn initOpts(
        allocator: std.mem.Allocator,
        ctx: *mlir.Context,
        name: []const u8,
        args: []const ArgSpec,
        opts: Opts,
    ) !Builder {
        var b = try open(allocator, ctx, name);
        errdefer b.deinit();
        try b.declareArgsLowOpts(args, opts);
        return b;
    }

    pub fn open(
        allocator: std.mem.Allocator,
        ctx: *mlir.Context,
        name: []const u8,
    ) !Builder {
        const unknown_loc: *const mlir.Location = .unknown(ctx);
        const module: *mlir.Module = .init(unknown_loc);
        errdefer module.deinit();

        var arena: std.heap.ArenaAllocator = .init(allocator);
        errdefer arena.deinit();

        return .{
            .allocator = allocator,
            .arena = arena,
            .ctx = ctx,
            .module = module,
            .name = name,
            .func_op = null,
            .entry_block = null,
            .block_stack = .{},
        };
    }

    pub fn declareArgs(self: *Builder, spec: anytype) !common.NamedArgs(@TypeOf(spec), Value) {
        return self.declareArgsOpts(spec, .{});
    }

    pub fn declareArgsOpts(
        self: *Builder,
        spec: anytype,
        opts: Opts,
    ) !common.NamedArgs(@TypeOf(spec), Value) {
        const Spec = @TypeOf(spec);
        const field_names = @typeInfo(Spec).@"struct".field_names;

        var arg_specs: [field_names.len]ArgSpec = undefined;
        inline for (field_names, 0..) |field_name, i| {
            const raw = @field(spec, field_name);
            const kind: ArgSpec.Kind = if (@TypeOf(raw) == ArgSpec.Kind) raw else blk: {
                const variant = @typeInfo(@TypeOf(raw)).@"struct".field_names[0];
                const tag = @field(std.meta.Tag(ArgSpec.Kind), variant);
                const inner = @field(raw, variant);
                break :blk switch (tag) {
                    .ptr => .{ .ptr = inner },
                    .scalar => .{ .scalar = inner },
                    .tensor => .{ .tensor = inner },
                    .ptr_opts => .{ .ptr_opts = .{
                        .dtype = inner.dtype,
                        .address_space = if (@hasField(@TypeOf(inner), "address_space")) inner.address_space else 1,
                        .divisibility = if (@hasField(@TypeOf(inner), "divisibility")) inner.divisibility else 16,
                    } },
                    .scalar_opts => .{ .scalar_opts = .{
                        .dtype = inner.dtype,
                        .divisibility = if (@hasField(@TypeOf(inner), "divisibility")) inner.divisibility else null,
                    } },
                };
            };
            arg_specs[i] = .{ .name = field_name, .kind = kind };
        }

        try self.declareArgsLowOpts(&arg_specs, opts);

        var named: common.NamedArgs(Spec, Value) = undefined;
        inline for (field_names, 0..) |field_name, i| {
            @field(named, field_name) = self.arg(i);
        }
        return named;
    }

    fn declareArgsLowOpts(
        self: *Builder,
        args: []const ArgSpec,
        opts: Opts,
    ) !void {
        std.debug.assert(self.entry_block == null);
        const ctx = self.ctx;
        const unknown_loc: *const mlir.Location = .unknown(ctx);
        const scratch = self.arena.allocator();

        const arg_types = try scratch.alloc(*const mlir.Type, args.len);
        const arg_locs = try scratch.alloc(*const mlir.Location, args.len);
        for (arg_types, arg_locs, args) |*ty, *a_loc, a| {
            ty.* = switch (a.kind) {
                .ptr => |dt| ttir.pointerType(dt.toMlir(ctx), 1),
                .ptr_opts => |p| ttir.pointerType(p.dtype.toMlir(ctx), p.address_space),
                .scalar => |dt| dt.toMlir(ctx),
                .scalar_opts => |s| s.dtype.toMlir(ctx),
                .tensor => |t| .rankedTensor(t[0], t[1].toMlir(ctx)),
            };
            a_loc.* = unknown_loc.named(ctx, a.name);
        }

        const entry = mlir.Block.init(arg_types, arg_locs);

        const arg_attrs = try scratch.alloc(*const mlir.Attribute, args.len);
        const empty_dict: *const mlir.Attribute = .dict(ctx, &.{});
        var any_arg_attr = false;
        for (arg_attrs, args) |*attr, a| {
            attr.* = switch (a.kind) {
                .ptr => .dict(ctx, &.{ttir.divisibility(ctx, 16)}),
                .ptr_opts => |p| if (p.divisibility) |v|
                    .dict(ctx, &.{ttir.divisibility(ctx, v)})
                else
                    empty_dict,
                .scalar_opts => |s| if (s.divisibility) |v|
                    .dict(ctx, &.{ttir.divisibility(ctx, v)})
                else
                    empty_dict,
                else => empty_dict,
            };
            if (attr.* != empty_dict) any_arg_attr = true;
        }

        const func_op = ttir.func(ctx, .{
            .name = self.name,
            .args = arg_types,
            .args_attributes = if (any_arg_attr) arg_attrs else null,
            .results = &.{},
            .block = entry,
            .location = unknown_loc,
            .no_inline = opts.@"noinline",
        });
        _ = func_op.appendTo(self.module.body());

        self.func_op = func_op;
        self.entry_block = entry;
        self.block_stack.push(self.arena.allocator(), entry);
    }

    pub fn deinit(self: *Builder) void {
        self.module.deinit();
        self.arena.deinit();
    }

    pub fn arg(self: *Builder, i: usize) Value {
        const eb = self.entry_block orelse @panic("Builder.arg called before declareArgs");
        return .{ .inner = eb.argument(i), .kernel = self };
    }

    pub fn pushBlock(self: *Builder, b: *mlir.Block) void {
        self.block_stack.push(self.arena.allocator(), b);
    }

    pub fn popBlock(self: *Builder) void {
        self.block_stack.pop();
    }

    pub fn currentBlock(self: *Builder) *mlir.Block {
        return self.block_stack.current();
    }

    fn innerSlice(self: *Builder, values: []const Value) []const *const mlir.Value {
        const out = self.arena.allocator().alloc(*const mlir.Value, values.len) catch @panic("Builder.innerSlice OOM");
        for (values, 0..) |v, i| out[i] = v.inner;
        return out;
    }

    pub fn emit(self: *Builder, op: *mlir.Operation) Value {
        _ = op.appendTo(self.currentBlock());
        return .{ .inner = op.result(0), .kernel = self };
    }

    pub fn emitMulti(self: *Builder, op: *mlir.Operation, n: usize) []Value {
        _ = op.appendTo(self.currentBlock());
        const out = self.arena.allocator().alloc(Value, n) catch @panic("Builder.emitMulti OOM");
        for (0..n) |i| out[i] = .{ .inner = op.result(i), .kernel = self };
        return out;
    }

    pub fn yield(self: *Builder, values: anytype) []const Value {
        const T = @TypeOf(values);
        const info = @typeInfo(T);
        if (info != .@"struct" or !info.@"struct".is_tuple)
            @compileError("Builder.yield expects a tuple literal like `.{ v1, v2 }`");
        const n = info.@"struct".field_names.len;
        const out = self.arena.allocator().alloc(Value, n) catch @panic("Builder.yield OOM");
        inline for (info.@"struct".field_names, info.@"struct".field_types, 0..) |field_name, Field, i| {
            if (Field != Value)
                @compileError("Builder.yield: every tuple element must be a Value; got " ++ @typeName(Field));
            out[i] = @field(values, field_name);
        }
        return out;
    }

    pub fn loc(self: *const Builder) *const mlir.Location {
        return .unknown(self.ctx);
    }

    pub fn scalarTy(self: *const Builder, dtype: DType) *const mlir.Type {
        return dtype.toMlir(self.ctx);
    }

    pub fn tensorTy(self: *const Builder, shape: []const i64, dtype: DType) *const mlir.Type {
        return .rankedTensor(shape, dtype.toMlir(self.ctx));
    }

    fn loadResultType(self: *const Builder, ptr: Value) *const mlir.Type {
        _ = self;
        const pt = ptr.type_();
        if (pt.isA(mlir.ShapedType)) |shaped| {
            const elem_ptr_ty = shaped.elementType();
            const pointee = elem_ptr_ty.isA(ttir.PointerType).?.pointee();
            var shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
            for (0..shaped.rank()) |i| shape.appendAssumeCapacity(shaped.dimension(i));
            return .rankedTensor(shape.constSlice(), pointee);
        }
        return pt.isA(ttir.PointerType).?.pointee();
    }

    fn swapElem(self: *const Builder, src: Value, out_dtype: DType) *const mlir.Type {
        const out_elem = out_dtype.toMlir(self.ctx);
        if (src.isTensor()) return .rankedTensor(src.shape().constSlice(), out_elem);
        return out_elem;
    }

    // ==================== SPMD ====================

    pub fn programId(self: *Builder, dim: ttir.ProgramIDDim) Value {
        return self.emit(ttir.get_program_id(self.ctx, dim, self.loc()));
    }

    pub fn numPrograms(self: *Builder, dim: ttir.ProgramIDDim) Value {
        return self.emit(ttir.get_num_programs(self.ctx, dim, self.loc()));
    }

    pub fn assume(self: *Builder, cond: Value) void {
        _ = llvm.intr_assume(self.ctx, cond.inner, self.loc()).appendTo(self.currentBlock());
    }

    // ==================== constants ====================

    fn emitInt(self: *Builder, dtype: DType, value: i64) Value {
        return self.emit(arith.constant_int(self.ctx, value, dtype.toMlir(self.ctx), self.loc()));
    }

    fn emitFloat(self: *Builder, dtype: DType, value: f64) Value {
        return switch (dtype) {
            .f32 => self.emit(arith.constant_float(self.ctx, value, .f32, self.loc())),
            .f64 => self.emit(arith.constant_float(self.ctx, value, .f64, self.loc())),
            else => self.fpToFp(self.emitFloat(.f32, value), dtype),
        };
    }

    // ==================== ranges and shape manipulation ====================

    /// `[start, end)` as `tensor<(end-start)xi32>`. Both must fit in i32.
    pub fn makeRange(self: *Builder, start: anytype, end: anytype) Value {
        const s: i32 = @intCast(start);
        const e: i32 = @intCast(end);
        std.debug.assert(e >= s);
        const len: i64 = @intCast(e - s);
        const ty = mlir.Type.rankedTensor(&.{len}, .int(self.ctx, .i32));
        return self.emit(ttir.make_range(self.ctx, s, e, ty, self.loc()));
    }

    pub fn arange(self: *Builder, start: anytype, end: anytype, dtype: DType) Value {
        const r = self.makeRange(start, end);
        return switch (dtype) {
            .i32 => r,
            .i64 => self.extsi(r, dtype),
            .i16, .i8 => self.trunci(r, dtype),
            .f16, .bf16, .f32, .f64, .f8e4m3fn, .f8e4m3fnuz, .f8e5m2 => self.sitofp(r, dtype),
            else => @panic("Builder.arange: unsupported dtype"),
        };
    }

    /// Broadcast a scalar Value or literal across `shape`. Literals lift first via `lift`.
    pub fn splat(self: *Builder, value: anytype, shape: []const i64) Value {
        const v: Value = if (@TypeOf(value) == Value) value else self.lift(value);
        const ty: *const mlir.Type = .rankedTensor(shape, v.type_());
        return self.emit(ttir.splat(self.ctx, v.inner, ty, self.loc()));
    }

    /// Lift a Zig scalar to a DSL constant. Dtype follows the source type;
    /// unsigned ints are bit-cast (signless MLIR). Use `constant` for an explicit dtype.
    pub fn lift(self: *Builder, value: anytype) Value {
        const T = @TypeOf(value);
        if (T == Value) return value;
        return switch (@typeInfo(T)) {
            .comptime_int => blk: {
                if (value >= std.math.minInt(i32) and value <= std.math.maxInt(i32))
                    break :blk self.emitInt(.i32, value);
                if (value >= std.math.minInt(i64) and value <= std.math.maxInt(i64))
                    break :blk self.emitInt(.i64, value);
                if (value >= 0 and value <= std.math.maxInt(u64))
                    break :blk self.emitInt(.i64, @bitCast(@as(u64, value)));
                @compileError("Builder.lift: integer literal out of 64-bit range");
            },
            .int => |info| blk: {
                const signed = info.signedness == .signed;
                if (info.bits > 32) {
                    const v: i64 = if (signed) @intCast(value) else @bitCast(@as(u64, @intCast(value)));
                    break :blk self.emitInt(.i64, v);
                }
                const v32: i32 = if (signed) @intCast(value) else @bitCast(@as(u32, @intCast(value)));
                break :blk self.emitInt(.i32, v32);
            },
            .comptime_float => self.emitFloat(.f32, @floatCast(value)),
            .float => |info| switch (info.bits) {
                16 => self.emitFloat(.f16, @floatCast(value)),
                32 => self.emitFloat(.f32, @floatCast(value)),
                64 => self.emitFloat(.f64, value),
                else => @compileError("Builder.lift: unsupported float bitwidth"),
            },
            else => @compileError("Builder.lift: unsupported type " ++ @typeName(T)),
        };
    }

    /// `lift` but comptime scalars match `ref_elem`. Runtime Zig scalars keep their source width.
    fn liftMatching(self: *Builder, value: anytype, ref_elem: *const mlir.Type) Value {
        const T = @TypeOf(value);
        if (T == Value) return value;
        return switch (@typeInfo(T)) {
            .comptime_int, .comptime_float => self.constMatching(value, ref_elem),
            else => self.lift(value),
        };
    }

    /// Lift `value` and splat to `ref.shape` when `ref` is a tensor.
    pub fn broadcastLike(self: *Builder, value: anytype, ref: Value) Value {
        const v = self.liftMatching(value, ref.elemType());
        if (ref.isTensor() and !v.isTensor()) return self.splat(v, ref.shape().constSlice());
        return v;
    }

    /// Binary-op coercion: lift, int-width promote, scalar↔tensor splat, rank-align, size-1 broadcast.
    pub fn broadcast(self: *Builder, a: anytype, b: anytype) struct { Value, Value } {
        const a_ref: ?*const mlir.Type = if (@TypeOf(b) == Value) b.elemType() else null;
        const b_ref: ?*const mlir.Type = if (@TypeOf(a) == Value) a.elemType() else null;
        var av = if (a_ref) |t| self.liftMatching(a, t) else self.lift(a);
        var bv = if (b_ref) |t| self.liftMatching(b, t) else self.lift(b);

        if (av.isIntElem() and bv.isIntElem()) {
            const a_dt = self.mlirElemToDType(av.elemType());
            const b_dt = self.mlirElemToDType(bv.elemType());
            const aw = intBitwidth(a_dt);
            const bw = intBitwidth(b_dt);
            if (aw < bw) av = av.to(b_dt);
            if (bw < aw) bv = bv.to(a_dt);
        }

        if (av.isTensor() and !bv.isTensor()) bv = self.splat(bv, av.shape().constSlice());
        if (!av.isTensor() and bv.isTensor()) av = self.splat(av, bv.shape().constSlice());

        if (av.isTensor() and bv.isTensor()) {
            const a_rank = av.rank();
            const b_rank = bv.rank();
            if (a_rank < b_rank) {
                var n = b_rank - a_rank;
                while (n > 0) : (n -= 1) av = self.expandDims(av, 0);
            } else if (b_rank < a_rank) {
                var n = a_rank - b_rank;
                while (n > 0) : (n -= 1) bv = self.expandDims(bv, 0);
            }
            const a_sh = av.shape();
            const b_sh = bv.shape();
            var ret_shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
            var grow_a = false;
            var grow_b = false;
            for (0..a_sh.len) |i| {
                const l = a_sh.get(i);
                const r = b_sh.get(i);
                if (l == r) {
                    ret_shape.appendAssumeCapacity(l);
                } else if (l == 1) {
                    ret_shape.appendAssumeCapacity(r);
                    grow_a = true;
                } else if (r == 1) {
                    ret_shape.appendAssumeCapacity(l);
                    grow_b = true;
                } else {
                    std.debug.panic(
                        "Builder.broadcast: incompatible shapes {any} vs {any} at axis {d}",
                        .{ a_sh.constSlice(), b_sh.constSlice(), i },
                    );
                }
            }
            if (grow_a) av = self.broadcastTo(av, ret_shape.constSlice());
            if (grow_b) bv = self.broadcastTo(bv, ret_shape.constSlice());
        }

        return .{ av, bv };
    }

    fn mlirElemToDType(self: *const Builder, elem: *const mlir.Type) DType {
        inline for (comptime std.meta.fieldNames(DType)) |field_name| {
            const dt = @field(DType, field_name);
            if (elem.eql(dt.toMlir(self.ctx))) return dt;
        }
        @panic("element type not a recognized DSL DType");
    }

    /// `value` as a constant of `dtype`; a Value passes through. An integer is
    /// signed or an unsigned bit pattern of `dtype`'s width; anything else
    /// panics.
    pub fn constant(self: *Builder, dtype: DType, value: anytype) Value {
        const T = @TypeOf(value);
        if (T == Value) return value;
        if (isFloatDtype(dtype)) {
            const v_f64: f64 = switch (@typeInfo(T)) {
                .comptime_int, .int => @floatFromInt(value),
                .comptime_float, .float => @floatCast(value),
                else => @compileError("Builder.constant: unsupported scalar " ++ @typeName(T)),
            };
            return self.emitFloat(dtype, v_f64);
        }
        const v: i128 = switch (@typeInfo(T)) {
            .comptime_int, .int => value,
            .comptime_float, .float => @intFromFloat(value),
            else => @compileError("Builder.constant: unsupported scalar " ++ @typeName(T)),
        };
        return self.emitInt(dtype, intBits(v, @intCast(intBitwidth(dtype)), @tagName(dtype)));
    }

    /// `value` as the `i64` an integer constant of `bits` bits is built from.
    /// It may be signed or an unsigned bit pattern, so it must lie in
    /// [-2^(bits-1), 2^bits).
    fn intBits(value: i128, bits: u7, dtype: []const u8) i64 {
        if (value < -(@as(i128, 1) << (bits - 1)) or value >= @as(i128, 1) << bits)
            std.debug.panic("Builder.constant: {d} does not fit {s}", .{ value, dtype });
        return @truncate(value);
    }

    /// `value` as a constant of `like`'s element type; a Value passes through.
    pub fn constantLike(self: *Builder, value: anytype, like: Value) Value {
        if (@TypeOf(value) == Value) return value;
        return self.constMatching(value, like.elemType());
    }

    fn constMatching(self: *Builder, value: anytype, elem: *const mlir.Type) Value {
        return self.constant(self.mlirElemToDType(elem), value);
    }

    pub fn zeros(self: *Builder, shape: []const i64, dtype: DType) Value {
        return self.full(shape, 0, dtype);
    }

    pub fn ones(self: *Builder, shape: []const i64, dtype: DType) Value {
        return self.full(shape, 1, dtype);
    }

    pub fn full(self: *Builder, shape: []const i64, value: anytype, dtype: DType) Value {
        return self.splat(self.constant(dtype, value), shape);
    }

    /// 2-D mask `(m, 1) & (1, n)` — auto-broadcasts to `(m, n)`.
    pub fn mask2d(self: *Builder, cond_m: Value, cond_n: Value, _: i64, _: i64) Value {
        const cm2 = self.expandDims(cond_m, 1);
        const cn2 = self.expandDims(cond_n, 0);
        return cm2.bitAnd(cn2);
    }

    pub fn sum(self: *Builder, src: Value) Value {
        return self.sumOpts(src, .{});
    }

    pub fn sumOpts(self: *Builder, src: Value, opts: ReduceOpts) Value {
        return self.reduceDispatch(src, opts, .sum);
    }

    pub fn max(self: *Builder, src: Value) Value {
        return self.maxOpts(src, .{});
    }

    pub fn maxOpts(self: *Builder, src: Value, opts: ReduceOpts) Value {
        return self.reduceDispatch(src, opts, .max);
    }

    pub fn min(self: *Builder, src: Value) Value {
        return self.minOpts(src, .{});
    }

    pub fn minOpts(self: *Builder, src: Value, opts: ReduceOpts) Value {
        return self.reduceDispatch(src, opts, .min);
    }

    fn reduceDispatch(self: *Builder, src: Value, opts: ReduceOpts, comptime kind: enum { sum, max, min }) Value {
        const src_shape = src.shape();
        const input: Value, const axis: i32 = if (opts.axis) |a| .{
            src,
            wrapAxis(a, src_shape.len),
        } else blk: {
            var total: i64 = 1;
            for (0..src_shape.len) |i| total *= src_shape.get(i);
            break :blk .{ self.reshapeOpts(src, &.{total}, .{ .can_reorder = true }), 0 };
        };

        const elem = input.elemType();
        const in_shape = input.shape();
        const result_ty: *const mlir.Type = computeReducedType(in_shape.constSlice(), axis, elem);
        const is_float = input.isFloatElem();
        const Ctx = struct { is_float: bool, kind: @TypeOf(kind) };
        const combine = struct {
            fn c(kk: *Builder, lhs: Value, rhs: Value, cc: Ctx) Value {
                return switch (cc.kind) {
                    .sum => if (cc.is_float) kk.addf(lhs, rhs) else kk.addi(lhs, rhs),
                    .max => if (cc.is_float) kk.maxnumf(lhs, rhs) else kk.maxsi(lhs, rhs),
                    .min => if (cc.is_float) kk.minnumf(lhs, rhs) else kk.minsi(lhs, rhs),
                };
            }
        }.c;
        const out = self.reduce(Ctx{ .is_float = is_float, .kind = kind }, .{
            .src = input,
            .axis = axis,
            .elem = elem,
            .result = result_ty,
            .combine = combine,
        });

        if (!opts.keep_dims) return out;
        if (opts.axis == null) {
            var ones_shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
            for (0..src_shape.len) |_| ones_shape.appendAssumeCapacity(1);
            return self.splat(out, ones_shape.constSlice());
        }
        return self.expandDims(out, axis);
    }

    pub fn cumsum(self: *Builder, src: Value) Value {
        return self.cumsumOpts(src, .{});
    }

    pub fn cumsumOpts(self: *Builder, src: Value, opts: ScanOpts) Value {
        return self.scanDispatch(src, opts, .sum);
    }

    pub fn cumprod(self: *Builder, src: Value) Value {
        return self.cumprodOpts(src, .{});
    }

    pub fn cumprodOpts(self: *Builder, src: Value, opts: ScanOpts) Value {
        return self.scanDispatch(src, opts, .prod);
    }

    fn scanDispatch(self: *Builder, src: Value, opts: ScanOpts, comptime kind: enum { sum, prod }) Value {
        const elem = src.elemType();
        const is_float = src.isFloatElem();
        const Ctx = struct { is_float: bool, kind: @TypeOf(kind) };
        const combine = struct {
            fn c(kk: *Builder, lhs: Value, rhs: Value, cc: Ctx) Value {
                return switch (cc.kind) {
                    .sum => if (cc.is_float) kk.addf(lhs, rhs) else kk.addi(lhs, rhs),
                    .prod => if (cc.is_float) kk.mulf(lhs, rhs) else kk.muli(lhs, rhs),
                };
            }
        }.c;
        return self.scan(Ctx{ .is_float = is_float, .kind = kind }, .{
            .src = src,
            .axis = opts.axis,
            .reverse = opts.reverse,
            .elem = elem,
            .result = src.type_(),
            .combine = combine,
        });
    }

    /// `tt.expand_dims` — insert a size-1 dimension at `axis` (negative axes
    /// count from the result rank `rank + 1`). Scalars splat to `[1]`.
    pub fn expandDims(self: *Builder, value: Value, axis: i32) Value {
        const in_shape = value.shape();
        const norm = wrapAxis(axis, in_shape.len + 1);
        if (!value.isTensor()) return self.splat(value, &.{1});
        var out_shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        const ax: usize = @intCast(norm);
        for (0..in_shape.len + 1) |i| {
            if (i == ax) out_shape.appendAssumeCapacity(1) else out_shape.appendAssumeCapacity(in_shape.get(if (i < ax) i else i - 1));
        }
        const ty = mlir.Type.rankedTensor(out_shape.constSlice(), value.elemType());
        return self.emit(ttir.expand_dims(self.ctx, value.inner, norm, ty, self.loc()));
    }

    pub fn broadcastTo(self: *Builder, value: Value, result_shape: []const i64) Value {
        const elem = mlir.RankedTensorType.fromShaped(value.inner.type_().isA(mlir.ShapedType).?).elementType();
        const ty = mlir.Type.rankedTensor(result_shape, elem);
        return self.emit(ttir.broadcast(self.ctx, value.inner, ty, self.loc()));
    }

    // ==================== pointer arithmetic ====================

    pub fn addptr(self: *Builder, ptr: Value, offset: Value) Value {
        return self.emit(ttir.addptr(self.ctx, ptr.inner, offset.inner, self.loc()));
    }

    pub fn load(self: *Builder, ptr: Value) Value {
        return self.loadOpts(ptr, .{});
    }

    pub fn loadOpts(self: *Builder, ptr: Value, opts: LoadOpts) Value {
        if (opts.mask == null and opts.other != null) @panic("load requires a mask when other is provided");
        var ptr_v = ptr;
        var mask_v = opts.mask;
        var other_v = opts.other;
        if (ptr.isTensor()) {
            if (mask_v) |m| {
                ptr_v, mask_v = self.broadcast(ptr_v, m);
            }
            if (other_v) |o| {
                ptr_v, other_v = self.broadcast(ptr_v, o);
            }
        } else if ((mask_v != null and mask_v.?.isTensor()) or (other_v != null and other_v.?.isTensor())) {
            @panic("scalar pointer loads require scalar mask and fallback");
        }
        const mask_inner = if (mask_v) |m| m.inner else null;
        const other_inner = if (other_v) |o| o.inner else null;
        return self.emit(ttir.load(
            self.ctx,
            ptr_v.inner,
            self.loadResultType(ptr_v),
            opts.cache_modifier,
            opts.eviction_policy,
            opts.@"volatile",
            .{ .mask = mask_inner, .other = other_inner },
            self.loc(),
        ));
    }

    pub fn store(self: *Builder, ptr: Value, value: Value) void {
        self.storeOpts(ptr, value, .{});
    }

    fn broadcastTensors(self: *Builder, inputs: anytype) [inputs.len]Value {
        var tensors: [inputs.len]Value = inputs;
        if (inputs.len < 2) return tensors;

        for (tensors[1..]) |*v| {
            tensors[0], v.* = self.broadcast(tensors[0], v.*);
        }
        // Earlier operands may need to grow to match the final shape.
        for (tensors[1 .. tensors.len - 1]) |*v| {
            tensors[0], v.* = self.broadcast(tensors[0], v.*);
        }
        return tensors;
    }

    fn broadcastPtrValMask(self: *Builder, ptr: Value, val: Value, mask: ?Value) struct { Value, Value, ?Value } {
        const original = ptr.shape();
        var ptr_v: Value = undefined;
        var stored: Value = undefined;
        var mask_v: ?Value = null;
        if (mask) |m| {
            ptr_v, stored, mask_v = self.broadcastTensors(.{ ptr, val, m });
        } else {
            ptr_v, stored = self.broadcastTensors(.{ ptr, val });
        }
        if (!std.mem.eql(i64, original.constSlice(), ptr_v.shape().constSlice()))
            @panic("store operands cannot expand the pointer shape");
        return .{ ptr_v, stored, mask_v };
    }

    pub fn storeOpts(self: *Builder, ptr: Value, value: Value, opts: StoreOpts) void {
        var ptr_v = ptr;
        var stored = value;
        var mask_v = opts.mask;
        if (ptr.isTensor()) {
            ptr_v, stored, mask_v = self.broadcastPtrValMask(ptr, value, mask_v);
        } else {
            if (value.isTensor()) @panic("scalar pointer stores require a scalar value");
            if (mask_v) |m| {
                if (m.isTensor()) @panic("scalar pointer stores require a scalar mask");
            }
        }

        const mask_inner = if (mask_v) |m| m.inner else null;
        _ = ttir.store(self.ctx, ptr_v.inner, stored.inner, opts.cache_modifier, opts.eviction_policy, .{ .mask = mask_inner }, self.loc()).appendTo(self.currentBlock());
    }

    // ==================== arith: binary ====================

    pub fn addi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.addi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn subi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.subi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn muli(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.muli(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn addf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.addf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn subf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.subf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn mulf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.mulf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn divf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.divf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }

    pub fn cmpi(self: *Builder, predicate: arith.CmpIPredicate, lhs: Value, rhs: Value) Value {
        return self.emit(arith.cmpi(self.ctx, predicate, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn cmpf(self: *Builder, predicate: arith.CmpFPredicate, lhs: Value, rhs: Value) Value {
        return self.emit(arith.cmpf(self.ctx, predicate, lhs.inner, rhs.inner, self.loc()));
    }

    pub fn select(self: *Builder, cond: Value, t: Value, f: Value) Value {
        return self.emit(arith.select(self.ctx, cond.inner, t.inner, f.inner, self.loc()));
    }

    /// Select `x` where condition is true, `y` elsewhere. Auto-broadcasts.
    pub fn where(self: *Builder, condition: Value, x: Value, y: Value) Value {
        var c = condition;
        var xv, var yv = .{ x, y };
        xv, yv = self.broadcast(xv, yv);
        if (c.isTensor()) {
            c, xv = self.broadcast(c, xv);
            xv, yv = self.broadcast(xv, yv);
        } else {
            c, _ = self.broadcast(c, xv);
        }
        // Arithmetic broadcasting can widen i1 when the selected values are
        // integers. The select predicate must remain boolean.
        return self.select(c.to(.i1), xv, yv);
    }

    pub fn divsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.divsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn divui(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.divui(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn remsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.remsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn remui(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.remui(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn ceildivsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.ceildivsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn floordivsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.floordivsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }

    pub fn andi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.andi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn ori(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.ori(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn xori(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.xori(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn shli(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.shli(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn shrsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.shrsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn shrui(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.shrui(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }

    pub fn maxsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.maxsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn minsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.minsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }

    pub fn remf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.remf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn maximumf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.maximumf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn minimumf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.minimumf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn maxnumf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.maxnumf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn minnumf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.minnumf(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn negf(self: *Builder, src: Value) Value {
        return self.emit(arith.negf(self.ctx, src.inner, self.loc()));
    }

    pub fn maximum(self: *Builder, a: anytype, b: anytype) Value {
        return self.maximumOpts(a, b, .{});
    }

    pub fn maximumOpts(self: *Builder, a: anytype, b: anytype, opts: MinMaxOpts) Value {
        const l, const r = self.broadcast(a, b);
        if (l.isFloatElem()) {
            return switch (opts.propagate_nan) {
                .none => self.maxnumf(l, r),
                .all => self.maximumf(l, r),
            };
        }
        return self.maxsi(l, r);
    }

    pub fn minimum(self: *Builder, a: anytype, b: anytype) Value {
        return self.minimumOpts(a, b, .{});
    }

    pub fn minimumOpts(self: *Builder, a: anytype, b: anytype, opts: MinMaxOpts) Value {
        const l, const r = self.broadcast(a, b);
        if (l.isFloatElem()) {
            return switch (opts.propagate_nan) {
                .none => self.minnumf(l, r),
                .all => self.minimumf(l, r),
            };
        }
        return self.minsi(l, r);
    }

    // Casts — each preserves the src shape and swaps the element type to `out_dtype`.
    pub fn extsi(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.extsi(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn extui(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.extui(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn extf(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.extf(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn trunci(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.trunci(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn truncf(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.truncf(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn sitofp(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.sitofp(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn uitofp(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.uitofp(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn fptosi(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.fptosi(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn fptoui(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.fptoui(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    pub fn arithBitcast(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(arith.bitcast(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }

    // ==================== Triton-specific ops ====================

    /// tt.bitcast — same-bitwidth cast. Shape preserved from src.
    pub fn bitCast(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(ttir.bitcast(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }

    /// Numeric cast with auto-dispatch. Use `castOpts` for rounding / bitcast.
    pub fn cast(self: *Builder, src: Value, dtype: DType) Value {
        return self.castOpts(src, dtype, .{});
    }

    /// Numeric cast with options. Dispatch:
    ///   - fp → wider fp: extf, or tt.fp_to_fp from fp8.
    ///   - fp → narrower fp: truncf, or tt.fp_to_fp to fp8 or with rtz rounding.
    ///   - f16 ↔ bf16: tt.fp_to_fp. fp8 ↔ fp8: tt.fp_to_fp through f16.
    ///   - fp → int: fptosi. int → fp: sitofp. int ↔ int: extsi/trunci by width.
    ///   - i1 is unsigned: uitofp/extui.
    ///   - → i1: x != 0 (cmpi ne / cmpf une); fp8 compares in f16.
    pub fn castOpts(self: *Builder, src: Value, dtype: DType, opts: CastOpts) Value {
        if (opts.bitcast) return self.bitCast(src, dtype);
        const cur_elem = src.elemType();
        if (cur_elem.eql(dtype.toMlir(self.ctx))) return src;

        const cur_dtype = self.mlirElemToDType(cur_elem);
        const cur_bw = dtypeBitwidth(cur_dtype);
        const tgt_bw = dtypeBitwidth(dtype);
        const cur_is_float = isFloatDtype(cur_dtype);
        const tgt_is_float = isFloatDtype(dtype);

        if (dtype == .i1) {
            // Python's `bool(x)`: `x != 0`, unordered so NaN is true, as
            // Triton's Python casts it. LLVM has no fp8 type, so fp8 compares
            // in f16, which holds it exactly.
            const x = if (cur_is_float and cur_bw == 8) self.fpToFpOpts(src, .f16, .{}) else src;
            const l, const r = self.broadcast(x, 0);
            return if (cur_is_float) self.cmpf(.une, l, r) else self.cmpi(.ne, l, r);
        }

        if (cur_is_float and tgt_is_float) {
            const rounding = opts.fp_downcast_rounding orelse .rtne;

            if (cur_bw == 8 and tgt_bw == 8) {
                // Triton's NVIDIA backend has no fp8 -> fp8 conversion: go through
                // f16, which holds every fp8 value exactly, so it rounds once.
                return self.fpToFpOpts(self.fpToFpOpts(src, .f16, .{}), dtype, .{ .rounding = rounding });
            }

            if (tgt_bw > cur_bw) return if (cur_bw == 8) self.fpToFpOpts(src, dtype, .{}) else self.extf(src, dtype);
            if (tgt_bw < cur_bw and tgt_bw != 8 and rounding == .rtne) return self.truncf(src, dtype);
            return self.fpToFpOpts(src, dtype, .{ .rounding = rounding });
        }

        if (cur_is_float and !tgt_is_float) return self.fptosi(src, dtype);
        if (!cur_is_float and tgt_is_float) {
            if (cur_dtype == .i1) return self.uitofp(src, dtype);
            return self.sitofp(src, dtype);
        }

        if (tgt_bw > cur_bw) {
            if (cur_dtype == .i1) return self.extui(src, dtype);
            return self.extsi(src, dtype);
        }

        if (tgt_bw < cur_bw) return self.trunci(src, dtype);
        return self.arithBitcast(src, dtype);
    }
    /// tt.int_to_ptr — cast int (scalar or tensor) to pointer, preserving shape.
    pub fn intToPtr(self: *Builder, src: Value, pointee: DType, address_space: i32) Value {
        const ptr_elem = ttir.pointerType(pointee.toMlir(self.ctx), address_space);
        const result_type: *const mlir.Type = if (src.isTensor())
            .rankedTensor(src.shape().constSlice(), ptr_elem)
        else
            ptr_elem;
        return self.emit(ttir.int_to_ptr(self.ctx, src.inner, result_type, self.loc()));
    }
    /// tt.ptr_to_int — cast pointer (scalar or tensor) to integer, preserving shape.
    pub fn ptrToInt(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.emit(ttir.ptr_to_int(self.ctx, src.inner, self.swapElem(src, out_dtype), self.loc()));
    }
    /// tt.fp_to_fp with default rtne rounding. Use `fpToFpOpts` for other rounding modes.
    pub fn fpToFp(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.fpToFpOpts(src, out_dtype, .{ .rounding = .rtne });
    }
    /// tt.fp_to_fp with rounding option.
    pub fn fpToFpOpts(self: *Builder, src: Value, out_dtype: DType, opts: FpToFpOpts) Value {
        return self.emit(ttir.fp_to_fp(self.ctx, src.inner, self.swapElem(src, out_dtype), .{ .rounding = opts.rounding }, self.loc()));
    }
    /// tt.clampf with propagate_nan=.none. Use `clampfOpts` to override.
    pub fn clampf(self: *Builder, x: Value, lo: Value, hi: Value) Value {
        return self.clampfOpts(x, lo, hi, .{});
    }
    /// tt.clampf with full options.
    pub fn clampfOpts(self: *Builder, x: Value, lo: Value, hi: Value, opts: ClampOpts) Value {
        return self.emit(ttir.clampf(self.ctx, x.inner, lo.inner, hi.inner, opts.propagate_nan, self.loc()));
    }
    /// `tl.sqrt_rn(x)` — precise square root (IEEE round-to-nearest).
    pub fn sqrtRn(self: *Builder, x: Value) Value {
        return self.emit(ttir.precise_sqrt(self.ctx, x.inner, self.loc()));
    }
    /// `tl.div_rn(x, y)` — precise division (IEEE round-to-nearest).
    pub fn divRn(self: *Builder, x: Value, y: Value) Value {
        return self.emit(ttir.precise_divf(self.ctx, x.inner, y.inner, self.loc()));
    }
    /// `tl.umulhi(x, y)` — most-significant N bits of the 2N-bit unsigned product.
    pub fn umulhi(self: *Builder, x: Value, y: Value) Value {
        return self.emit(ttir.mulhiui(self.ctx, x.inner, y.inner, self.loc()));
    }

    /// tt.dot — matmul with accumulator. Result type = c_acc. Use `dotOpts` for precision.
    pub fn dot(self: *Builder, a: Value, b: Value, c_acc: Value) Value {
        return self.dotOpts(a, b, c_acc, .{});
    }

    /// tt.dot with full options. Result type = `c_acc.type_()`.
    pub fn dotOpts(self: *Builder, a: Value, b: Value, c_acc: Value, opts: DotOpts) Value {
        return self.emit(ttir.dot(self.ctx, a.inner, b.inner, c_acc.inner, c_acc.type_(), opts.input_precision, opts.max_num_imprecise_acc, self.loc()));
    }

    /// tt.reshape, element type preserved. Use `reshapeOpts` for can_reorder / efficient_layout.
    pub fn reshape(self: *Builder, src: Value, new_shape: []const i64) Value {
        return self.reshapeOpts(src, new_shape, .{});
    }

    /// tt.reshape with full options.
    pub fn reshapeOpts(self: *Builder, src: Value, new_shape: []const i64, opts: ReshapeOpts) Value {
        const result_ty = mlir.Type.rankedTensor(new_shape, src.elemType());
        return self.emit(ttir.reshape(self.ctx, src.inner, result_ty, opts.can_reorder, opts.efficient_layout, self.loc()));
    }

    /// tt.trans — permute dimensions. Result shape is src.shape permuted by order.
    pub fn trans(self: *Builder, src: Value, order: []const i32) Value {
        const src_shape = src.shape();
        std.debug.assert(order.len == src_shape.len);
        var out_shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (order) |i| out_shape.appendAssumeCapacity(src_shape.get(@intCast(i)));
        const result_type = mlir.Type.rankedTensor(out_shape.constSlice(), src.elemType());
        return self.emit(ttir.trans(self.ctx, src.inner, order, result_type, self.loc()));
    }

    /// `tl.permute(src, *dims)` — alias for `trans`.
    pub fn permute(self: *Builder, src: Value, order: []const i32) Value {
        return self.trans(src, order);
    }

    /// `tl.cat` along dim 0. Use `catOpts` for can_reorder / dim.
    pub fn cat(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.catOpts(lhs, rhs, .{});
    }

    /// `tl.cat` with full options: `join`, `permute` and `reshape`, as Triton lowers it.
    pub fn catOpts(self: *Builder, lhs: Value, rhs: Value, opts: CatOpts) Value {
        _ = opts.can_reorder;
        const ls = lhs.shape();
        const rs = rhs.shape();
        std.debug.assert(ls.len == rs.len);
        for (0..ls.len) |i| std.debug.assert(ls.get(i) == rs.get(i));
        const rank: i32 = @intCast(ls.len);
        const dim: usize = @intCast(wrapAxis(opts.dim, ls.len));
        var order: stdx.BoundedArray(i32, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..ls.len) |i| order.appendAssumeCapacity(@intCast(i));
        order.insert(dim, rank) catch unreachable;
        var new_shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..ls.len) |i| new_shape.appendAssumeCapacity(ls.get(i));
        new_shape.slice()[dim] = ls.get(dim) + rs.get(dim);
        return self.reshape(self.permute(self.join(lhs, rhs), order.constSlice()), new_shape.constSlice());
    }

    /// `tt.join` — stack two equal-shape tensors along a new minor dim of size 2.
    pub fn join(self: *Builder, lhs: Value, rhs: Value) Value {
        const ls = lhs.shape();
        var out_shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..ls.len) |i| out_shape.appendAssumeCapacity(ls.get(i));
        out_shape.appendAssumeCapacity(2);
        const result_type = mlir.Type.rankedTensor(out_shape.constSlice(), lhs.elemType());
        return self.emit(ttir.join(self.ctx, lhs.inner, rhs.inner, result_type, self.loc()));
    }

    /// `tt.split` — split a tensor whose last dim is 2 into two tensors with
    /// that last dim dropped. Returns (lhs, rhs).
    pub fn split(self: *Builder, src: Value) [2]Value {
        const ss = src.shape();
        std.debug.assert(ss.len >= 1 and ss.get(ss.len - 1) == 2);
        var out_shape: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..ss.len - 1) |i| out_shape.appendAssumeCapacity(ss.get(i));
        const result_type = mlir.Type.rankedTensor(out_shape.constSlice(), src.elemType());
        const op = ttir.split(self.ctx, src.inner, result_type, self.loc());
        _ = op.appendTo(self.currentBlock());
        return .{
            .{ .inner = op.result(0), .kernel = self },
            .{ .inner = op.result(1), .kernel = self },
        };
    }

    /// `tl.item(src)` / `tt.unsplat` — 1-element tensor → scalar of the same element type.
    pub fn item(self: *Builder, src: Value) Value {
        return self.emit(ttir.unsplat(self.ctx, src.inner, src.elemType(), self.loc()));
    }

    fn validateGather(src: Value, indices: Value, axis: usize) !void {
        if (!indices.isIntElem()) return error.NonIntegerIndices;
        const rank = src.rank();
        if (indices.rank() != rank) return error.RankMismatch;
        for (0..rank) |d| {
            if (d != axis and indices.dim(d) != src.dim(d)) return error.DimensionMismatch;
        }
    }

    /// `tt.gather` — output shape matches indices, element type matches src.
    /// Negative `axis` counts from the last dimension.
    pub fn gather(self: *Builder, src: Value, indices: Value, axis: i32) Value {
        const norm = wrapAxis(axis, src.rank());
        validateGather(src, indices, @intCast(norm)) catch |err| switch (err) {
            error.NonIntegerIndices => @panic("gather indices must be integers"),
            error.RankMismatch => @panic("gather source and indices must have the same rank"),
            error.DimensionMismatch => @panic("gather shapes must match outside the gather axis"),
        };
        const result_ty = mlir.Type.rankedTensor(indices.shape().constSlice(), src.elemType());
        return self.emit(ttir.gather(self.ctx, src.inner, indices.inner, norm, result_ty, false, self.loc()));
    }

    /// tt.histogram — output is `tensor<num_bins x i32>`. Use `histogramOpts` for mask.
    pub fn histogram(self: *Builder, src: Value, num_bins: i64) Value {
        return self.histogramOpts(src, num_bins, .{});
    }

    /// tt.histogram with mask option.
    pub fn histogramOpts(self: *Builder, src: Value, num_bins: i64, opts: HistogramOpts) Value {
        const result_ty = mlir.Type.rankedTensor(&.{num_bins}, DType.i32.toMlir(self.ctx));
        const mask_inner: ?*const mlir.Value = if (opts.mask) |m| m.inner else null;
        return self.emit(ttir.histogram(self.ctx, src.inner, result_ty, .{ .mask = mask_inner }, self.loc()));
    }

    /// tt.assert — device-side assert (i1 or tensor<...xi1>). Use `deviceAssertOpts` for mask.
    pub fn deviceAssert(self: *Builder, condition: Value, message: []const u8) void {
        self.deviceAssertOpts(condition, message, .{});
    }

    /// tt.assert with mask option.
    pub fn deviceAssertOpts(self: *Builder, condition: Value, message: []const u8, opts: DeviceAssertOpts) void {
        // TODO: threading mask through ttir.assert_ when supported.
        _ = opts.mask;
        _ = ttir.assert_(self.ctx, condition.inner, message, self.loc()).appendTo(self.currentBlock());
    }

    /// tt.atomic_rmw — returns old value. Use `atomicRmwOpts` for mask / sem / scope.
    pub fn atomicRmw(self: *Builder, rmw: ttir.RMWOp, ptr: Value, val: Value) Value {
        return self.atomicRmwOpts(rmw, ptr, val, .{});
    }

    /// tt.atomic_rmw with full options.
    pub fn atomicRmwOpts(self: *Builder, rmw: ttir.RMWOp, ptr: Value, val: Value, opts: AtomicRMWOpts) Value {
        const mask_inner: ?*const mlir.Value = if (opts.mask) |m| m.inner else null;
        return self.emit(ttir.atomic_rmw(self.ctx, rmw, ptr.inner, val.inner, opts.sem, opts.scope, .{ .mask = mask_inner }, self.loc()));
    }

    /// tt.atomic_cas — returns old value. Use `atomicCasOpts` for sem / scope.
    pub fn atomicCas(self: *Builder, ptr: Value, cmp: Value, val: Value) Value {
        return self.atomicCasOpts(ptr, cmp, val, .{});
    }

    /// tt.atomic_cas with full options.
    pub fn atomicCasOpts(self: *Builder, ptr: Value, cmp: Value, val: Value, opts: AtomicCasOpts) Value {
        return self.emit(ttir.atomic_cas(self.ctx, ptr.inner, cmp.inner, val.inner, opts.sem, opts.scope, self.loc()));
    }

    /// `tt.call` — call another tt.func in this module by symbol name.
    pub fn call(self: *Builder, callee: []const u8, operands: []const Value, result_types: []const *const mlir.Type) []Value {
        const op = ttir.call(self.ctx, callee, self.innerSlice(operands), result_types, .{}, self.loc());
        return self.emitMulti(op, result_types.len);
    }

    /// tt.dot_scaled — dot with microscaling factors. Use `dotScaledOpts` for options.
    pub fn dotScaled(
        self: *Builder,
        a: Value,
        b: Value,
        c_acc: Value,
        a_scale: ?Value,
        b_scale: ?Value,
        a_elem_type: ttir.ScaleDotElemType,
        b_elem_type: ttir.ScaleDotElemType,
    ) Value {
        return self.dotScaledOpts(a, b, c_acc, a_scale, b_scale, a_elem_type, b_elem_type, .{});
    }

    /// `tt.dot_scaled` with the full named-param set. Result type = `c_acc.type_()`.
    pub fn dotScaledOpts(
        self: *Builder,
        a: Value,
        b: Value,
        c_acc: Value,
        a_scale: ?Value,
        b_scale: ?Value,
        a_elem_type: ttir.ScaleDotElemType,
        b_elem_type: ttir.ScaleDotElemType,
        opts: DotScaledOpts,
    ) Value {
        const a_s: ?*const mlir.Value = if (a_scale) |s| s.inner else null;
        const b_s: ?*const mlir.Value = if (b_scale) |s| s.inner else null;
        return self.emit(ttir.dot_scaled(
            self.ctx,
            a.inner,
            b.inner,
            c_acc.inner,
            a_elem_type,
            b_elem_type,
            c_acc.type_(),
            opts.fast_math,
            opts.lhs_k_pack,
            opts.rhs_k_pack,
            .{ .a_scale = a_s, .b_scale = b_s },
            self.loc(),
        ));
    }

    /// tt.extern_elementwise — call a library symbol pointwise.
    /// Result is `tensor<result_shape x result_dtype>`; pass `&.{}` for scalar.
    pub fn externElementwise(
        self: *Builder,
        srcs: []const Value,
        result_shape: []const i64,
        result_dtype: DType,
        libname: []const u8,
        libpath: []const u8,
        symbol: []const u8,
    ) Value {
        return self.externElementwiseOpts(srcs, result_shape, result_dtype, libname, libpath, symbol, .{});
    }

    /// `tt.extern_elementwise` with the full named-param set.
    pub fn externElementwiseOpts(
        self: *Builder,
        srcs: []const Value,
        result_shape: []const i64,
        result_dtype: DType,
        libname: []const u8,
        libpath: []const u8,
        symbol: []const u8,
        opts: ExternElementwiseOpts,
    ) Value {
        const result_type: *const mlir.Type = if (result_shape.len == 0)
            result_dtype.toMlir(self.ctx)
        else
            .rankedTensor(result_shape, result_dtype.toMlir(self.ctx));
        return self.emit(ttir.extern_elementwise(
            self.ctx,
            self.innerSlice(srcs),
            result_type,
            libname,
            libpath,
            symbol,
            opts.is_pure,
            self.loc(),
        ));
    }

    /// tt.print — device-side print. `is_signed` has one entry per arg (1=signed, 0=unsigned).
    /// Use `devicePrintOpts` for hex.
    pub fn devicePrint(
        self: *Builder,
        prefix: []const u8,
        args: []const Value,
        is_signed: []const i32,
    ) void {
        self.devicePrintOpts(prefix, args, is_signed, .{});
    }

    /// tt.print with full options.
    pub fn devicePrintOpts(
        self: *Builder,
        prefix: []const u8,
        args: []const Value,
        is_signed: []const i32,
        opts: PrintOpts,
    ) void {
        _ = ttir.print(self.ctx, prefix, opts.hex, self.innerSlice(args), is_signed, self.loc()).appendTo(self.currentBlock());
    }

    /// tt.make_tensor_descriptor — build a TMA descriptor.
    /// shape/strides are runtime; block_shape/dtype describe the compile-time tile.
    pub fn makeTensorDescriptor(
        self: *Builder,
        base: Value,
        shape: []const Value,
        strides: []const Value,
        padding: ttir.PaddingOption,
        block_shape: []const i64,
        dtype: DType,
    ) Value {
        const result_type = ttir.tensorDescType(block_shape, dtype.toMlir(self.ctx), .{});
        return self.emit(ttir.make_tensor_descriptor(
            self.ctx,
            base.inner,
            self.innerSlice(shape),
            self.innerSlice(strides),
            padding,
            result_type,
            self.loc(),
        ));
    }

    /// tt.descriptor_load — TMA load. Use `descriptorLoadOpts` for cache / eviction.
    pub fn descriptorLoad(
        self: *Builder,
        desc: Value,
        indices: []const Value,
        shape: []const i64,
        dtype: DType,
    ) Value {
        return self.descriptorLoadOpts(desc, indices, shape, dtype, .{});
    }

    /// `tt.descriptor_load` with the full named-param set.
    pub fn descriptorLoadOpts(
        self: *Builder,
        desc: Value,
        indices: []const Value,
        shape: []const i64,
        dtype: DType,
        opts: DescriptorLoadOpts,
    ) Value {
        const result_ty = mlir.Type.rankedTensor(shape, dtype.toMlir(self.ctx));
        return self.emit(ttir.descriptor_load(self.ctx, desc.inner, self.innerSlice(indices), result_ty, opts.cache_modifier, opts.eviction_policy, self.loc()));
    }

    /// `tt.descriptor_store` — TMA store.
    pub fn descriptorStore(self: *Builder, desc: Value, src: Value, indices: []const Value) void {
        _ = ttir.descriptor_store(self.ctx, desc.inner, src.inner, self.innerSlice(indices), self.loc()).appendTo(self.currentBlock());
    }

    /// `tt.descriptor_reduce` — TMA reducing store.
    pub fn descriptorReduce(
        self: *Builder,
        kind: ttir.DescriptorReduceKind,
        desc: Value,
        src: Value,
        indices: []const Value,
    ) void {
        _ = ttir.descriptor_reduce(self.ctx, kind, desc.inner, src.inner, self.innerSlice(indices), self.loc()).appendTo(self.currentBlock());
    }

    /// tt.descriptor_gather — TMA gather by x_offsets + y_offset.
    pub fn descriptorGather(
        self: *Builder,
        desc: Value,
        x_offsets: Value,
        y_offset: Value,
        shape: []const i64,
        dtype: DType,
    ) Value {
        const result_ty = mlir.Type.rankedTensor(shape, dtype.toMlir(self.ctx));
        return self.emit(ttir.descriptor_gather(self.ctx, desc.inner, x_offsets.inner, y_offset.inner, result_ty, self.loc()));
    }

    /// `tt.descriptor_scatter` — TMA scatter.
    pub fn descriptorScatter(self: *Builder, desc: Value, x_offsets: Value, y_offset: Value, src: Value) void {
        _ = ttir.descriptor_scatter(self.ctx, desc.inner, x_offsets.inner, y_offset.inner, src.inner, self.loc()).appendTo(self.currentBlock());
    }

    // ==================== math dialect ====================

    pub fn exp(self: *Builder, x: Value) Value {
        return self.emit(math.exp(self.ctx, x.inner, self.loc()));
    }
    pub fn exp2(self: *Builder, x: Value) Value {
        return self.emit(math.exp2(self.ctx, x.inner, self.loc()));
    }
    pub fn log(self: *Builder, x: Value) Value {
        return self.emit(math.log(self.ctx, x.inner, self.loc()));
    }
    pub fn log2(self: *Builder, x: Value) Value {
        return self.emit(math.log2(self.ctx, x.inner, self.loc()));
    }
    pub fn sqrt(self: *Builder, x: Value) Value {
        return self.emit(math.sqrt(self.ctx, x.inner, self.loc()));
    }
    pub fn rsqrt(self: *Builder, x: Value) Value {
        return self.emit(math.rsqrt(self.ctx, x.inner, self.loc()));
    }
    pub fn sin(self: *Builder, x: Value) Value {
        return self.emit(math.sin(self.ctx, x.inner, self.loc()));
    }
    pub fn cos(self: *Builder, x: Value) Value {
        return self.emit(math.cos(self.ctx, x.inner, self.loc()));
    }
    pub fn tan(self: *Builder, x: Value) Value {
        return self.emit(math.tan(self.ctx, x.inner, self.loc()));
    }
    pub fn tanh(self: *Builder, x: Value) Value {
        return self.emit(math.tanh(self.ctx, x.inner, self.loc()));
    }
    pub fn erf(self: *Builder, x: Value) Value {
        return self.emit(math.erf(self.ctx, x.inner, self.loc()));
    }
    pub fn absf(self: *Builder, x: Value) Value {
        return self.emit(math.absf(self.ctx, x.inner, self.loc()));
    }
    pub fn absi(self: *Builder, x: Value) Value {
        return self.emit(math.absi(self.ctx, x.inner, self.loc()));
    }
    /// `tl.abs(x)` — absolute value, auto-dispatch by element type (float→`absf`,
    /// signed int→`absi`, unsigned int→no-op).
    pub fn abs(self: *Builder, x: Value) Value {
        if (x.isFloatElem()) return self.absf(x);
        return self.absi(x);
    }
    pub fn floor(self: *Builder, x: Value) Value {
        return self.emit(math.floor(self.ctx, x.inner, self.loc()));
    }
    pub fn ceil(self: *Builder, x: Value) Value {
        return self.emit(math.ceil(self.ctx, x.inner, self.loc()));
    }
    pub fn powf(self: *Builder, x: Value, y: Value) Value {
        return self.emit(math.powf(self.ctx, x.inner, y.inner, self.loc()));
    }
    pub fn fma(self: *Builder, a: Value, b: Value, c_: Value) Value {
        return self.emit(math.fma(self.ctx, a.inner, b.inner, c_.inner, self.loc()));
    }
    /// `math.clampf` — distinct from `tt.clampf` (no propagateNan attr).
    pub fn mathClampf(self: *Builder, value: Value, lo: Value, hi: Value) Value {
        return self.emit(math.clampf(self.ctx, value.inner, lo.inner, hi.inner, self.loc()));
    }
    /// `math.sincos` — returns (sin, cos).
    pub fn sincos(self: *Builder, x: Value) [2]Value {
        const op = math.sincos(self.ctx, x.inner, self.loc());
        _ = op.appendTo(self.currentBlock());
        return .{ .{ .inner = op.result(0), .kernel = self }, .{ .inner = op.result(1), .kernel = self } };
    }
    /// `math.fpowi` — float base, integer exponent.
    pub fn fpowi(self: *Builder, base: Value, power: Value) Value {
        return self.emit(math.fpowi(self.ctx, base.inner, power.inner, self.loc()));
    }
    pub fn ipowi(self: *Builder, base: Value, power: Value) Value {
        return self.emit(math.ipowi(self.ctx, base.inner, power.inner, self.loc()));
    }
    pub fn atan2(self: *Builder, y: Value, x: Value) Value {
        return self.emit(math.atan2(self.ctx, y.inner, x.inner, self.loc()));
    }
    pub fn copysign(self: *Builder, mag: Value, sign: Value) Value {
        return self.emit(math.copysign(self.ctx, mag.inner, sign.inner, self.loc()));
    }
    pub fn mathRound(self: *Builder, x: Value) Value {
        return self.emit(math.round(self.ctx, x.inner, self.loc()));
    }
    pub fn mathRoundEven(self: *Builder, x: Value) Value {
        return self.emit(math.roundeven(self.ctx, x.inner, self.loc()));
    }
    pub fn mathTrunc(self: *Builder, x: Value) Value {
        return self.emit(math.trunc(self.ctx, x.inner, self.loc()));
    }

    /// `arith.convertf` — same-bitwidth float cast (e.g. f16 ↔ bf16) with
    /// default rounding. Shape preserved from `src`. Use `convertfOpts` for
    /// `fastMath`.
    pub fn convertf(self: *Builder, src: Value, out_dtype: DType) Value {
        return self.convertfOpts(src, out_dtype, .{});
    }
    /// `arith.convertf` with the full named-param set.
    pub fn convertfOpts(self: *Builder, src: Value, out_dtype: DType, opts: arith.ConvertFOpts) Value {
        return self.emit(arith.convertf(self.ctx, src.inner, self.swapElem(src, out_dtype), opts, self.loc()));
    }
    /// `arith.scaling_truncf` — MXFP downcast with per-block scales, default
    /// options. Shape preserved from `src`. Use `scalingTruncfOpts` for
    /// `fastMath`.
    pub fn scalingTruncf(self: *Builder, src: Value, scale: Value, out_dtype: DType) Value {
        return self.scalingTruncfOpts(src, scale, out_dtype, .{});
    }
    /// `arith.scaling_truncf` with the full named-param set.
    pub fn scalingTruncfOpts(self: *Builder, src: Value, scale: Value, out_dtype: DType, opts: arith.ConvertFOpts) Value {
        return self.emit(arith.scaling_truncf(self.ctx, src.inner, scale.inner, self.swapElem(src, out_dtype), opts, self.loc()));
    }

    // ==================== tt.map_elementwise / elementwise_inline_asm ====================

    /// `tt.map_elementwise` — body builder receives one scalar Value per
    /// `srcs` tensor (repeated `pack` times, flattened), and must return the
    /// scalar results to feed back via `tt.map_elementwise.return`.
    pub fn mapElementwise(
        self: *Builder,
        srcs: []const Value,
        pack: i32,
        scalar_arg_types: []const *const mlir.Type,
        result_tensor_types: []const *const mlir.Type,
        comptime body_fn: anytype,
        body_ctx: anytype,
    ) []Value {
        const scratch = self.arena.allocator();
        const locs = scratch.alloc(*const mlir.Location, scalar_arg_types.len) catch @panic("Builder.mapElementwise OOM");
        for (locs) |*l| l.* = self.loc();
        const body_block = mlir.Block.init(scalar_arg_types, locs);

        self.pushBlock(body_block);
        const block_args = scratch.alloc(Value, scalar_arg_types.len) catch @panic("Builder.mapElementwise OOM");
        for (block_args, 0..) |*v, i| v.* = .{ .inner = body_block.argument(i), .kernel = self };
        const out_vals: []const Value = body_fn(self, block_args, body_ctx);
        _ = ttir.map_elementwise_return(self.ctx, self.innerSlice(out_vals), self.loc()).appendTo(body_block);
        self.popBlock();

        const op = ttir.map_elementwise(
            self.ctx,
            self.innerSlice(srcs),
            pack,
            body_block,
            result_tensor_types,
            self.loc(),
        );
        return self.emitMulti(op, result_tensor_types.len);
    }

    /// `tl.inline_asm_elementwise(asm, constraints, args, dtype)` — inline asm
    /// pointwise op with default options. Use `inlineAsmElementwiseOpts` for
    /// `is_pure` / `pack`.
    pub fn inlineAsmElementwise(
        self: *Builder,
        asm_string: []const u8,
        constraints: []const u8,
        args: []const Value,
        result_types: []const *const mlir.Type,
    ) []Value {
        return self.inlineAsmElementwiseOpts(asm_string, constraints, args, result_types, .{});
    }

    /// `tl.inline_asm_elementwise(asm, constraints, args, dtype, is_pure=..., pack=...)`
    /// with the full named-param set.
    pub fn inlineAsmElementwiseOpts(
        self: *Builder,
        asm_string: []const u8,
        constraints: []const u8,
        args: []const Value,
        result_types: []const *const mlir.Type,
        opts: InlineAsmOpts,
    ) []Value {
        const op = ttir.elementwise_inline_asm(self.ctx, asm_string, constraints, self.innerSlice(args), result_types, opts.is_pure, opts.pack, self.loc());
        return self.emitMulti(op, result_types.len);
    }

    // ==================== scf.parallel / scf.reduce / scf.forall ====================

    pub fn parallel(
        self: *Builder,
        lbs: []const Value,
        ubs: []const Value,
        steps: []const Value,
        inits: []const Value,
        reduction_result_types: []const *const mlir.Type,
        comptime body_fn: anytype,
        comptime combiners: anytype,
        body_ctx: anytype,
    ) []Value {
        std.debug.assert(lbs.len == ubs.len);
        std.debug.assert(inits.len == reduction_result_types.len);

        const scratch = self.arena.allocator();
        const idx_ty = mlir.Type.index(self.ctx);
        const iv_types = scratch.alloc(*const mlir.Type, lbs.len) catch @panic("Builder.parallel OOM");
        const iv_locs = scratch.alloc(*const mlir.Location, lbs.len) catch @panic("Builder.parallel OOM");
        for (iv_types, iv_locs) |*t, *l| {
            t.* = idx_ty;
            l.* = self.loc();
        }
        const body_block = mlir.Block.init(iv_types, iv_locs);

        self.pushBlock(body_block);
        const iv_args = scratch.alloc(Value, lbs.len) catch @panic("Builder.parallel OOM");
        for (iv_args, 0..) |*v, i| v.* = .{ .inner = body_block.argument(i), .kernel = self };
        const reduce_operands: []const Value = body_fn(self, iv_args, body_ctx);
        std.debug.assert(reduce_operands.len == reduction_result_types.len);

        // Build scf.reduce with one region per reduction.
        const red_blocks = scratch.alloc(*mlir.Block, combiners.len) catch @panic("Builder.parallel OOM");
        inline for (combiners, 0..) |comb, i| {
            const arg_ty = reduce_operands[i].type_();
            const arg_locs: [2]*const mlir.Location = .{ self.loc(), self.loc() };
            const red_block = mlir.Block.init(&.{ arg_ty, arg_ty }, &arg_locs);
            self.pushBlock(red_block);
            const lhs_v: Value = .{ .inner = red_block.argument(0), .kernel = self };
            const rhs_v: Value = .{ .inner = red_block.argument(1), .kernel = self };
            const combined: Value = comb(self, lhs_v, rhs_v, body_ctx);
            _ = scf.reduce_return(self.ctx, combined.inner, self.loc()).appendTo(red_block);
            self.popBlock();
            red_blocks[i] = red_block;
        }

        _ = scf.reduce(self.ctx, self.innerSlice(reduce_operands), red_blocks, self.loc()).appendTo(body_block);
        self.popBlock();

        const op = scf.parallel(
            self.ctx,
            self.innerSlice(lbs),
            self.innerSlice(ubs),
            self.innerSlice(steps),
            self.innerSlice(inits),
            body_block,
            reduction_result_types,
            self.loc(),
        );
        _ = op.appendTo(self.currentBlock());

        const out = self.arena.allocator().alloc(Value, reduction_result_types.len) catch @panic("Builder.parallel OOM");
        for (0..reduction_result_types.len) |i| out[i] = .{ .inner = op.result(i), .kernel = self };
        return out;
    }

    // ==================== reduce / scan ====================

    /// `tt.reduce` along `axis`, single-input. See `ReduceArgs` for fields.
    /// `ctx` is separate from `args` so `ReduceArgs(@TypeOf(ctx))` can be
    /// inferred.
    pub fn reduce(self: *Builder, ctx: anytype, args: ReduceArgs(@TypeOf(ctx))) Value {
        const axis = wrapAxis(args.axis, args.src.rank());
        const region = mlir.Block.init(&.{ args.elem, args.elem }, &.{ self.loc(), self.loc() });

        self.pushBlock(region);
        const lhs: Value = .{ .inner = region.argument(0), .kernel = self };
        const rhs: Value = .{ .inner = region.argument(1), .kernel = self };
        const combined: Value = args.combine(self, lhs, rhs, ctx);
        _ = ttir.reduce_return(self.ctx, &.{combined.inner}, self.loc()).appendTo(region);
        self.popBlock();

        const op = ttir.reduce(self.ctx, &.{args.src.inner}, axis, region, &.{args.result}, self.loc());
        _ = op.appendTo(self.currentBlock());
        return .{ .inner = op.result(0), .kernel = self };
    }

    /// `tt.scan` along `axis`, single-input. See `ScanArgs` for fields.
    pub fn scan(self: *Builder, ctx: anytype, args: ScanArgs(@TypeOf(ctx))) Value {
        const axis = wrapAxis(args.axis, args.src.rank());
        const region = mlir.Block.init(&.{ args.elem, args.elem }, &.{ self.loc(), self.loc() });

        self.pushBlock(region);
        const lhs: Value = .{ .inner = region.argument(0), .kernel = self };
        const rhs: Value = .{ .inner = region.argument(1), .kernel = self };
        const combined: Value = args.combine(self, lhs, rhs, ctx);
        _ = ttir.scan_return(self.ctx, &.{combined.inner}, self.loc()).appendTo(region);
        self.popBlock();

        const op = ttir.scan(self.ctx, &.{args.src.inner}, axis, args.reverse, region, &.{args.result}, self.loc());
        _ = op.appendTo(self.currentBlock());
        return .{ .inner = op.result(0), .kernel = self };
    }

    // ==================== SCF regions ====================

    /// `for iv in [lower, upper) step` carrying `inits`. Literal bounds take the
    /// type of a Value bound, else `lower` is lifted (`i32` when it fits).
    pub fn openFor(
        self: *Builder,
        lower: anytype,
        upper: anytype,
        step: anytype,
        inits: anytype,
    ) ForScope(common.arity(@TypeOf(inits), "openFor: inits")) {
        return self.openForOpts(lower, upper, step, inits, .{});
    }

    /// `openFor` with `scf.for` options.
    pub fn openForOpts(
        self: *Builder,
        lower: anytype,
        upper: anytype,
        step: anytype,
        inits: anytype,
        opts: common.ForOpts,
    ) ForScope(common.arity(@TypeOf(inits), "openFor: inits")) {
        return common.openFor(self, Value, common.forBounds(self, Value, lower, upper, step, Builder.lift), inits, opts);
    }

    pub fn returnIf(self: *Builder, cond: Value) void {
        self.returnIfOpts(cond, .{});
    }

    pub fn returnIfOpts(self: *Builder, cond: Value, opts: ReturnIfOpts) void {
        const current = self.currentBlock();
        const region = current.parentRegion() orelse @panic("Cannot build a Triton conditional return: the current block has no parent region");
        const cont_block = mlir.Block.init(&.{}, &.{});

        const ret_target: *mlir.Block = if (opts.inline_return) blk: {
            const rb = mlir.Block.init(&.{}, &.{});
            _ = ttir.return_(self.ctx, &.{}, self.loc()).appendTo(rb);
            region.appendOwnedBlock(rb);
            break :blk rb;
        } else self.exitBlock();

        region.appendOwnedBlock(cont_block);

        _ = cf.cond_br(self.ctx, cond.inner, ret_target, &.{}, cont_block, &.{}, .{}, self.loc()).appendTo(current);
        self.continueIn(cont_block);
    }

    /// The block every non-inline return branches to, which `finish` appends.
    fn exitBlock(self: *Builder) *mlir.Block {
        if (self.exit_block == null) {
            self.exit_block = mlir.Block.init(&.{}, &.{});
            _ = ttir.return_(self.ctx, &.{}, self.loc()).appendTo(self.exit_block.?);
        }
        return self.exit_block.?;
    }

    /// Continues in `block`, the fall-through of an early return, in place of
    /// the current block.
    fn continueIn(self: *Builder, block: *mlir.Block) void {
        self.block_stack.replaceTop(block);
    }

    pub fn openReturnIf(self: *Builder, cond: Value) ReturnIfScope {
        return self.openReturnIfOpts(cond, .{});
    }

    pub fn openReturnIfOpts(self: *Builder, cond: Value, opts: ReturnIfOpts) ReturnIfScope {
        const current = self.currentBlock();
        const region = current.parentRegion() orelse @panic("Cannot build a Triton conditional return scope: the current block has no parent region");

        const ret_block = mlir.Block.init(&.{}, &.{});
        const cont_block = mlir.Block.init(&.{}, &.{});
        region.appendOwnedBlock(ret_block);
        region.appendOwnedBlock(cont_block);

        _ = cf.cond_br(self.ctx, cond.inner, ret_block, &.{}, cont_block, &.{}, .{}, self.loc()).appendTo(current);

        self.pushBlock(ret_block);

        return .{
            .kernel = self,
            .ret_block = ret_block,
            .cont_block = cont_block,
            .opts = opts,
        };
    }

    pub fn openIf(self: *Builder, cond: Value) IfOnlyScope {
        return common.openIf(self, Value, cond);
    }

    pub fn openIfElse(self: *Builder, cond: Value, result_types: anytype) IfScope(common.arity(@TypeOf(result_types), "openIfElse: result_types")) {
        return common.openIfElse(self, Value, cond, result_types);
    }

    pub fn openWhile(
        self: *Builder,
        inits: anytype,
        after_types: anytype,
    ) WhileScope(common.arity(@TypeOf(inits), "openWhile: inits"), common.arity(@TypeOf(after_types), "openWhile: after_types")) {
        return common.openWhile(self, Value, inits, after_types);
    }

    // ==================== finalization ====================

    /// Append the final `tt.return` (kernels return nothing), verify the
    /// module, and serialize to a NUL-terminated TTIR string owned by the
    /// kernel's allocator (passed to `init`). Caller must
    /// `defer allocator.free(ir)`.
    pub fn finish(self: *Builder) FinishError![:0]const u8 {
        // After any `returnIf` call, the entry block already has a
        // `cf.cond_br` terminator; the fall-through block sits on the stack
        // as the new insertion point. `currentBlock()` returns that block
        // (the entry block if no cf was emitted), so the final terminator
        // goes to the correct "tail" block in either case.
        const current = self.currentBlock();
        if (self.exit_block) |exit| {
            const region = self.entry_block.?.parentRegion() orelse @panic("Cannot finalize the Triton kernel: the entry block has no parent region");
            region.appendOwnedBlock(exit);
            _ = cf.br(self.ctx, exit, &.{}, self.loc()).appendTo(current);
        } else {
            _ = ttir.return_(self.ctx, &.{}, self.loc()).appendTo(current);
        }

        try common.verify(self.module, "dsl/triton");

        var al: std.Io.Writer.Allocating = .init(self.allocator);
        defer al.deinit();

        try al.writer.print("{f}", .{self.module.operation().fmt(.{
            .debug_info = true,
            .debug_info_pretty_form = false,
            .print_name_loc_as_prefix = true,
        })});

        return try self.allocator.dupeSentinel(u8, al.written(), 0);
    }
};

test "cast between f16 and bf16 verifies in both directions" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    registerDialects(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();

    var b = try Builder.init(std.testing.allocator, ctx, "convert", &.{
        .{ .name = "x", .kind = .{ .scalar = .f16 } },
    });
    defer b.deinit();
    const x = b.arg(0);
    const bf = b.cast(x, .bf16);
    const fp = b.cast(bf, .f16);
    const bf_rtz = b.castOpts(x, .bf16, .{ .fp_downcast_rounding = .rtz });
    const fp_rtz = b.castOpts(bf, .f16, .{ .fp_downcast_rounding = .rtz });
    const vec_bf = b.cast(b.splat(x, &.{4}), .bf16);
    const vec_fp = b.cast(vec_bf, .f16);
    try std.testing.expect(bf.elemType().eql(DType.bf16.toMlir(ctx)));
    try std.testing.expect(fp.elemType().eql(DType.f16.toMlir(ctx)));
    try std.testing.expect(bf_rtz.elemType().eql(DType.bf16.toMlir(ctx)));
    try std.testing.expect(fp_rtz.elemType().eql(DType.f16.toMlir(ctx)));
    try std.testing.expect(vec_bf.elemType().eql(DType.bf16.toMlir(ctx)));
    try std.testing.expect(vec_fp.elemType().eql(DType.f16.toMlir(ctx)));
    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    try std.testing.expectEqual(@as(usize, 6), std.mem.count(u8, ir, "tt.fp_to_fp"));
    try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, ir, "arith.truncf"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "rounding = rtne : f16 -> bf16"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "rounding = rtne : bf16 -> f16"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "rounding = rtz : f16 -> bf16"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "rounding = rtz : bf16 -> f16"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "rounding = rtne : tensor<4xf16> -> tensor<4xbf16>"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "rounding = rtne : tensor<4xbf16> -> tensor<4xf16>"));
}

test "parallel emits a verified loop with index bounds" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    registerDialects(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();
    var b = try Builder.init(std.testing.allocator, ctx, "parallel_loop", &.{});
    defer b.deinit();

    const zero = b.emit(arith.constant_index(ctx, 0, b.loc()));
    const one = b.emit(arith.constant_index(ctx, 1, b.loc()));
    _ = b.parallel(&.{zero}, &.{one}, &.{one}, &.{}, &.{}, struct {
        fn body(_: *Builder, _: []const Value, _: void) []const Value {
            return &.{};
        }
    }.body, .{}, {});
    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
}

test "loads can expand pointer tensors while stores preserve their shape" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    registerDialects(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();
    var b = try Builder.init(std.testing.allocator, ctx, "masked_io", &.{
        .{ .name = "p", .kind = .{ .ptr = .f32 } },
    });
    defer b.deinit();

    const ptr = b.splat(b.arg(0), &.{ 4, 8 });
    const mask = b.full(&.{ 4, 1 }, 1, .i1);
    const row = b.full(&.{8}, 0, .f32);
    const scalar = b.constant(.f32, 0);
    const enabled = b.constant(.i1, 1);
    const loaded = b.loadOpts(ptr, .{ .mask = mask, .other = row });
    b.storeOpts(ptr, loaded, .{ .mask = enabled });
    _ = b.loadOpts(ptr, .{ .mask = enabled, .other = scalar });
    b.storeOpts(ptr, scalar, .{ .mask = mask });
    b.storeOpts(ptr, row, .{ .mask = mask });
    b.storeOpts(b.arg(0), scalar, .{ .mask = enabled });
    b.store(ptr, row);

    const narrow = b.splat(b.arg(0), &.{ 1, 1 });
    const masked = b.loadOpts(narrow, .{ .mask = mask });
    try std.testing.expectEqualSlices(i64, &.{ 4, 1 }, masked.shape().constSlice());
    const wide_mask = b.full(&.{ 4, 8 }, 1, .i1);
    const expanded = b.loadOpts(narrow, .{ .mask = wide_mask, .other = row });
    try std.testing.expectEqualSlices(i64, &.{ 4, 8 }, expanded.shape().constSlice());
    b.storeOpts(narrow, scalar, .{ .mask = enabled });

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
}

/// Reads the `axis` attribute of the op that produced `v`.
fn opAxis(v: Value) i32 {
    const attr = v.inner.owner().?.attributeByName("axis").?;
    return attr.isA(mlir.IntegerAttribute).?.value(i32);
}

test "negative axes count from the last dimension" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    registerDialects(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();
    var b = try Builder.init(std.testing.allocator, ctx, "negative_axes", &.{});
    defer b.deinit();

    const input = b.full(&.{ 4, 8 }, 1, .f32);

    // Reductions: 2D and 1D, with and without keep_dims, plus direct low-level reduce.
    const rows = b.sumOpts(input, .{ .axis = -1 });
    try std.testing.expectEqualSlices(i64, &.{4}, rows.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 1), opAxis(rows));
    const cols = b.maxOpts(input, .{ .axis = -2, .keep_dims = true });
    try std.testing.expectEqualSlices(i64, &.{ 1, 8 }, cols.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 0), opAxis(cols));
    const vec = b.full(&.{8}, 1, .f32);
    const scalar = b.minOpts(vec, .{ .axis = -1 });
    try std.testing.expect(!scalar.isTensor());
    const kept_1d = b.sumOpts(vec, .{ .axis = -1, .keep_dims = true });
    try std.testing.expectEqualSlices(i64, &.{1}, kept_1d.shape().constSlice());
    const raw_reduced = b.reduce({}, .{
        .src = input,
        .axis = -1,
        .elem = input.elemType(),
        .result = mlir.Type.rankedTensor(&.{4}, input.elemType()),
        .combine = struct {
            fn c(kk: *Builder, lhs: Value, rhs: Value, _: void) Value {
                return kk.addf(lhs, rhs);
            }
        }.c,
    });
    try std.testing.expectEqualSlices(i64, &.{4}, raw_reduced.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 1), opAxis(raw_reduced));

    // Scans: shape is unchanged, so assert the axis attribute on each tt.scan op.
    const scan_last = b.cumsumOpts(input, .{ .axis = -1 });
    try std.testing.expectEqualSlices(i64, &.{ 4, 8 }, scan_last.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 1), opAxis(scan_last));
    const scan_first = b.cumprodOpts(input, .{ .axis = -2 });
    try std.testing.expectEqualSlices(i64, &.{ 4, 8 }, scan_first.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 0), opAxis(scan_first));

    // expandDims: wraps against rank + 1 and splats scalars.
    const exp_last = b.expandDims(input, -1);
    try std.testing.expectEqualSlices(i64, &.{ 4, 8, 1 }, exp_last.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 2), opAxis(exp_last));
    const exp_mid = b.expandDims(input, -2);
    try std.testing.expectEqualSlices(i64, &.{ 4, 1, 8 }, exp_mid.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 1), opAxis(exp_mid));
    const exp_first = b.expandDims(input, -3);
    try std.testing.expectEqualSlices(i64, &.{ 1, 4, 8 }, exp_first.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 0), opAxis(exp_first));
    const exp_scalar = b.expandDims(b.constant(.f32, 0), -1);
    try std.testing.expectEqualSlices(i64, &.{1}, exp_scalar.shape().constSlice());

    // gather: result takes the indices' shape, so assert the axis attribute on tt.gather.
    const indices = b.full(&.{ 4, 2 }, 0, .i32);
    try std.testing.expectError(error.NonIntegerIndices, Builder.validateGather(input, input, 1));
    try std.testing.expectError(error.RankMismatch, Builder.validateGather(input, b.full(&.{4}, 0, .i32), 1));
    try std.testing.expectError(error.DimensionMismatch, Builder.validateGather(input, indices, 0));
    const gathered = b.gather(input, indices, -1);
    try std.testing.expectEqualSlices(i64, &.{ 4, 2 }, gathered.shape().constSlice());
    try std.testing.expectEqual(@as(i32, 1), opAxis(gathered));

    // catOpts: negative dim wraps via wrapAxis.
    const catted = b.catOpts(input, input, .{ .dim = -1 });
    try std.testing.expectEqualSlices(i64, &.{ 4, 16 }, catted.shape().constSlice());

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);

    try std.testing.expect(std.mem.indexOf(u8, ir, "axis = -") == null);
}

const std = @import("std");

const arith = @import("mlir/dialects/arith");
const common = @import("dsl/common/builder");
const func = @import("mlir/dialects/func");
const gpu = @import("mlir/dialects/gpu");
const math = @import("mlir/dialects/math");
const memref = @import("mlir/dialects/memref");
const mlir = @import("mlir");
const scf = @import("mlir/dialects/scf");
const stdx = @import("stdx");
const ub = @import("mlir/dialects/ub");
const vector = @import("mlir/dialects/vector");
const xegpu = @import("mlir/dialects/xegpu");

pub const dtypes = @import("dtype.zig");
pub const DType = dtypes.DType;

pub const MemorySpace = xegpu.MemorySpace;
pub const CachePolicy = xegpu.CachePolicy;
pub const FenceScope = xegpu.FenceScope;
pub const LaneShuffleMode = xegpu.LaneShuffleMode;
pub const AtomicRMWKind = arith.AtomicRMWKind;
pub const Dim = gpu.Dim;
pub const ShuffleMode = gpu.ShuffleMode;
pub const CombiningKind = vector.CombiningKind;
pub const IndexArg = xegpu.IndexArg;

pub const FinishError = error{ InvalidMlir, OutOfMemory } || std.Io.Writer.Error;

pub const gpu_module_name = "zml_xegpu_kernels";

pub fn registerDialects(registry: *mlir.DialectRegistry) void {
    inline for (.{ func, arith, scf, math, vector, memref, gpu, ub, xegpu }) |dialect| {
        dialect.registerDialect(registry);
    }
}

/// Distribution layout specification for workgroup, subgroup, or lane levels.
pub const Layout = struct {
    sg_layout: []const i32 = &.{},
    sg_data: []const i32 = &.{},
    inst_data: []const i32 = &.{},
    lane_layout: []const i32 = &.{},
    lane_data: []const i32 = &.{},
    order: []const i32 = &.{},

    pub fn toAttr(self: Layout, ctx: *mlir.Context) *const mlir.Attribute {
        return xegpu.layoutAttr(ctx, .{
            .sg_layout = self.sg_layout,
            .sg_data = self.sg_data,
            .inst_data = self.inst_data,
            .lane_layout = self.lane_layout,
            .lane_data = self.lane_data,
            .order = self.order,
        }) catch |err| std.debug.panic("xegpu.Layout.toAttr failed: {}", .{err});
    }

    pub fn slice(self: Layout, ctx: *mlir.Context, dims: []const i64) *const mlir.Attribute {
        return xegpu.sliceAttr(ctx, self.toAttr(ctx), dims) catch |err|
            std.debug.panic("xegpu.Layout.slice failed: {}", .{err});
    }
};

/// Either a structured `Layout` or a pre-built MLIR `DistributeLayoutAttr`
/// (such as a `SliceAttr` from `Layout.slice`).
pub const LayoutSpec = union(enum) {
    layout: Layout,
    attr: *const mlir.Attribute,

    pub fn toAttr(self: LayoutSpec, ctx: *mlir.Context) *const mlir.Attribute {
        return switch (self) {
            .layout => |l| l.toAttr(ctx),
            .attr => |a| a,
        };
    }
};

fn resolveLayout(ctx: *mlir.Context, spec: anytype) ?*const mlir.Attribute {
    const T = @TypeOf(spec);
    if (T == @TypeOf(null)) return null;
    if (@typeInfo(T) == .optional) {
        const inner = spec orelse return null;
        return resolveLayout(ctx, inner);
    }
    if (T == Layout) return spec.toAttr(ctx);
    if (T == LayoutSpec) return spec.toAttr(ctx);
    if (T == *const mlir.Attribute) return spec;
    if (T == *const xegpu.LayoutAttr or T == *const xegpu.SliceAttr) return spec.attribute();
    @compileError("expected Layout, LayoutSpec, *const mlir.Attribute, or null; got " ++ @typeName(T));
}

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Builder);
    std.testing.refAllDecls(Value);
}

// =============================================================================
// Value
// =============================================================================

pub const Value = struct {
    inner: *const mlir.Value,
    kernel: ?*Builder = null,

    pub const Shape = stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK);

    pub fn type_(self: Value) *const mlir.Type {
        return self.inner.type_();
    }

    fn kern(self: Value) *Builder {
        return self.kernel orelse @panic("xegpu.Value has no owning Builder");
    }

    pub fn isIndex(self: Value) bool {
        return self.type_().isA(mlir.IndexType) != null;
    }

    pub fn isVector(self: Value) bool {
        return self.type_().isA(mlir.VectorType) != null;
    }

    pub fn isMemRef(self: Value) bool {
        return self.type_().isA(mlir.MemRefType) != null;
    }

    pub fn isTensorDesc(self: Value) bool {
        return self.type_().isA(xegpu.TensorDescType) != null;
    }

    pub fn isMemDesc(self: Value) bool {
        return self.type_().isA(xegpu.MemDescType) != null;
    }

    pub fn isNbarrier(self: Value) bool {
        return self.type_().isA(xegpu.NbarrierType) != null;
    }

    pub fn scalarElemType(self: Value) *const mlir.Type {
        const ty = self.type_();
        if (ty.isA(mlir.VectorType)) |v| return v.shaped().elementType();
        if (ty.isA(mlir.MemRefType)) |m| return m.elementType();
        if (ty.isA(xegpu.TensorDescType)) |td| return td.elementType();
        if (ty.isA(xegpu.MemDescType)) |md| return md.elementType();
        return ty;
    }

    pub fn isFloatElem(self: Value) bool {
        return self.scalarElemType().isFloat();
    }

    pub fn elemDType(self: Value) DType {
        const et = self.scalarElemType();
        return dtypes.fromMlir(self.kern().ctx, et) orelse
            std.debug.panic("xegpu.Value.elemDType: unsupported type {f}", .{et});
    }

    pub fn rank(self: Value) usize {
        const ty = self.type_();
        if (ty.isA(mlir.VectorType)) |v| return v.shaped().rank();
        if (ty.isA(mlir.MemRefType)) |m| return m.rank();
        if (ty.isA(xegpu.TensorDescType)) |td| return td.rank();
        if (ty.isA(xegpu.MemDescType)) |md| return md.rank();
        return 0;
    }

    pub fn dim(self: Value, i: usize) i64 {
        const ty = self.type_();
        if (ty.isA(mlir.VectorType)) |v| return v.shaped().dimension(i);
        if (ty.isA(mlir.MemRefType)) |m| return m.dimension(i);
        if (ty.isA(xegpu.TensorDescType)) |td| return td.dimension(i);
        if (ty.isA(xegpu.MemDescType)) |md| return md.dimension(i);
        @panic("xegpu.Value.dim: value has no static dimensions");
    }

    pub fn shape(self: Value) Shape {
        var out: Shape = .empty;
        for (0..self.rank()) |i| out.appendAssumeCapacity(self.dim(i));
        return out;
    }

    // --------------------------------------------------------- XeGPU fluent ops

    /// Create an n-D `TensorDesc` over this memref or integer base pointer.
    pub fn ndDesc(self: Value, tile_shape: []const i64, opts: Builder.NdDescOpts) Value {
        return self.kern().ndDesc(self, tile_shape, opts);
    }

    /// `xegpu.load_nd` on this tensor descriptor at `offsets` (tuple of static ints / `Value`s).
    pub fn load(self: Value, offsets: anytype, opts: Builder.LoadNdOpts) Value {
        return self.kern().loadNd(self, offsets, opts);
    }

    /// `xegpu.store_nd` of `val` into this tensor descriptor at `offsets`.
    pub fn store(self: Value, val: Value, offsets: anytype, opts: Builder.StoreNdOpts) void {
        self.kern().storeNd(val, self, offsets, opts);
    }

    /// `xegpu.prefetch_nd` on this tensor descriptor at `offsets`.
    pub fn prefetch(self: Value, offsets: anytype, opts: Builder.PrefetchNdOpts) void {
        self.kern().prefetchNd(self, offsets, opts);
    }

    /// `xegpu.atomic_rmw` on this tensor descriptor.
    pub fn atomicRmw(self: Value, kind: AtomicRMWKind, mask: Value, val: Value, opts: Builder.AtomicRmwOpts) Value {
        return self.kern().atomicRmw(kind, self, mask, val, opts);
    }

    /// `xegpu.create_mem_desc` on this SLM memref.
    pub fn memDesc(self: Value, desc_shape: []const i64, dtype: DType, opts: Builder.MemDescOpts) Value {
        return self.kern().memDesc(self, desc_shape, dtype, opts);
    }

    /// `xegpu.load_matrix` on this SLM `MemDesc`.
    pub fn loadMatrix(self: Value, offsets: anytype, result_shape: []const i64, opts: Builder.LoadMatrixOpts) Value {
        return self.kern().loadMatrix(self, offsets, result_shape, opts);
    }

    /// `xegpu.store_matrix` into this SLM `MemDesc`.
    pub fn storeMatrix(self: Value, data: Value, offsets: anytype, opts: Builder.StoreMatrixOpts) void {
        self.kern().storeMatrix(data, self, offsets, opts);
    }

    /// `xegpu.nbarrier_arrive` on this named barrier.
    pub fn arrive(self: Value) void {
        self.kern().nbarrierArrive(self);
    }

    /// `xegpu.nbarrier_wait` on this named barrier.
    pub fn wait(self: Value) void {
        self.kern().nbarrierWait(self);
    }

    /// `xegpu.convert_layout` on this vector/scalar.
    pub fn convertLayout(self: Value, target: anytype, opts: Builder.ConvertLayoutOpts) Value {
        return self.kern().convertLayout(self, target, opts);
    }

    /// `xegpu.lane_shuffle` on this 1D lane vector.
    pub fn laneShuffle(self: Value, mode: LaneShuffleMode) Value {
        return self.kern().laneShuffle(self, mode);
    }

    /// `xegpu.truncf` to a microscaling float vector type.
    pub fn truncfMx(self: Value, dst_dtype: DType) Value {
        return self.kern().truncfMx(self, dst_dtype);
    }

    // --------------------------------------------------------- arithmetic

    pub fn add(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.emitFloat(arith.addf(k.ctx, l.inner, r.inner, k.loc())) else k.emit(arith.addi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn sub(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.emitFloat(arith.subf(k.ctx, l.inner, r.inner, k.loc())) else k.emit(arith.subi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn mul(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.emitFloat(arith.mulf(k.ctx, l.inner, r.inner, k.loc())) else k.emit(arith.muli(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn div(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.emitFloat(arith.divf(k.ctx, l.inner, r.inner, k.loc())) else k.emit(arith.divsi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn divUnsigned(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.divui(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn rem(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.emitFloat(arith.remf(k.ctx, l.inner, r.inner, k.loc())) else k.emit(arith.remsi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn remUnsigned(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.remui(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn cdiv(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.ceildivsi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn neg(self: Value) Value {
        const k = self.kern();
        if (self.isFloatElem()) return k.emitFloat(arith.negf(k.ctx, self.inner, k.loc()));
        return k.constantLike(0, self).sub(self);
    }

    pub fn abs(self: Value) Value {
        const k = self.kern();
        if (self.isFloatElem()) return k.emitFloat(math.absf(k.ctx, self.inner, k.loc()));
        const zero = k.constantLike(0, self);
        return self.lt(zero).select(zero.sub(self), self);
    }

    pub fn min(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.emitFloat(arith.minimumf(k.ctx, l.inner, r.inner, k.loc())) else k.emit(arith.minsi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn max(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.emitFloat(arith.maximumf(k.ctx, l.inner, r.inner, k.loc())) else k.emit(arith.maxsi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn minNum(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emitFloat(arith.minnumf(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn maxNum(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emitFloat(arith.maxnumf(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn bitAnd(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.andi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn bitOr(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.ori(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn bitXor(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.xori(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn shl(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.shli(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn shrS(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.shrsi(k.ctx, l.inner, r.inner, k.loc()));
    }

    pub fn shrU(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.shrui(k.ctx, l.inner, r.inner, k.loc()));
    }

    // --------------------------------------------------------- comparisons

    pub fn eq(self: Value, rhs: anytype) Value {
        return self.cmp(.eq, .oeq, rhs);
    }
    pub fn ne(self: Value, rhs: anytype) Value {
        return self.cmp(.ne, .une, rhs);
    }
    pub fn lt(self: Value, rhs: anytype) Value {
        return self.cmp(.slt, .olt, rhs);
    }
    pub fn le(self: Value, rhs: anytype) Value {
        return self.cmp(.sle, .ole, rhs);
    }
    pub fn gt(self: Value, rhs: anytype) Value {
        return self.cmp(.sgt, .ogt, rhs);
    }
    pub fn ge(self: Value, rhs: anytype) Value {
        return self.cmp(.sge, .oge, rhs);
    }

    pub fn cmpUnsigned(self: Value, pred: arith.CmpIPredicate, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.emit(arith.cmpi(k.ctx, pred, l.inner, r.inner, k.loc()));
    }

    fn cmp(self: Value, ipred: arith.CmpIPredicate, fpred: arith.CmpFPredicate, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem())
            k.emitFloat(arith.cmpf(k.ctx, fpred, l.inner, r.inner, k.loc()))
        else
            k.emit(arith.cmpi(k.ctx, ipred, l.inner, r.inner, k.loc()));
    }

    pub fn select(self: Value, t: anytype, f: anytype) Value {
        const k = self.kern();
        const tv, const fv = if (@TypeOf(t) == Value)
            k.coerce(t, f)
        else if (@TypeOf(f) == Value) blk: {
            const fv_, const tv_ = k.coerce(f, t);
            break :blk .{ tv_, fv_ };
        } else .{ k.lift(t), k.lift(f) };
        return k.emit(arith.select(k.ctx, self.inner, tv.inner, fv.inner, k.loc()));
    }

    // --------------------------------------------------------- math

    pub fn exp(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.exp(k.ctx, self.inner, k.loc()));
    }
    pub fn exp2(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.exp2(k.ctx, self.inner, k.loc()));
    }
    pub fn log(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.log(k.ctx, self.inner, k.loc()));
    }
    pub fn log2(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.log2(k.ctx, self.inner, k.loc()));
    }
    pub fn sqrt(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.sqrt(k.ctx, self.inner, k.loc()));
    }
    pub fn rsqrt(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.rsqrt(k.ctx, self.inner, k.loc()));
    }
    pub fn sin(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.sin(k.ctx, self.inner, k.loc()));
    }
    pub fn cos(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.cos(k.ctx, self.inner, k.loc()));
    }
    pub fn tanh(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.tanh(k.ctx, self.inner, k.loc()));
    }
    pub fn floor(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.floor(k.ctx, self.inner, k.loc()));
    }
    pub fn ceil(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.ceil(k.ctx, self.inner, k.loc()));
    }
    pub fn erf(self: Value) Value {
        const k = self.kern();
        return k.emitFloat(math.erf(k.ctx, self.inner, k.loc()));
    }
    pub fn fma(self: Value, b: anytype, c: anytype) Value {
        const k = self.kern();
        const a, const bv = k.coerce(self, b);
        const a2, const cv = k.coerce(a, c);
        return k.emitFloat(math.fma(k.ctx, a2.inner, bv.inner, cv.inner, k.loc()));
    }

    // --------------------------------------------------------- casts & vectors

    pub fn toIndex(self: Value) Value {
        if (self.isIndex()) return self;
        const k = self.kern();
        return k.emit(arith.index_cast(k.ctx, self.inner, .index(k.ctx), k.loc()));
    }

    pub fn fromIndex(self: Value, dst: DType) Value {
        const k = self.kern();
        return k.emit(arith.index_cast(k.ctx, self.inner, dst.toMlir(k.ctx), k.loc()));
    }

    pub fn to(self: Value, dst: DType) Value {
        return self.castImpl(dst, false);
    }

    pub fn toUnsigned(self: Value, dst: DType) Value {
        return self.castImpl(dst, true);
    }

    fn castImpl(self: Value, dst: DType, unsigned: bool) Value {
        const k = self.kern();
        if (self.isIndex()) {
            const int_ty = dst.toMlir(k.ctx);
            if (dst.isFloat()) {
                const as_i64 = k.emit(arith.index_cast(k.ctx, self.inner, .int(k.ctx, .i64), k.loc()));
                return as_i64.castImpl(dst, unsigned);
            }
            return if (unsigned)
                k.emit(arith.index_castui(k.ctx, self.inner, int_ty, k.loc()))
            else
                k.emit(arith.index_cast(k.ctx, self.inner, int_ty, k.loc()));
        }
        const src = self.elemDType();
        if (src == dst) return self;
        const dst_ty = k.withSameShape(self.type_(), dst);
        if (src.isFloat() and dst.isFloat()) {
            if (src.bitWidth() < dst.bitWidth()) return k.emit(arith.extf(k.ctx, self.inner, dst_ty, k.loc()));
            if (src.bitWidth() > dst.bitWidth()) return k.emit(arith.truncf(k.ctx, self.inner, dst_ty, k.loc()));
            return k.emit(arith.convertf(k.ctx, self.inner, dst_ty, .{}, k.loc()));
        }
        if (src.isFloat() and !dst.isFloat()) {
            return if (unsigned or dst == .i1)
                k.emit(arith.fptoui(k.ctx, self.inner, dst_ty, k.loc()))
            else
                k.emit(arith.fptosi(k.ctx, self.inner, dst_ty, k.loc()));
        }
        if (!src.isFloat() and dst.isFloat()) {
            return if (unsigned or src == .i1)
                k.emit(arith.uitofp(k.ctx, self.inner, dst_ty, k.loc()))
            else
                k.emit(arith.sitofp(k.ctx, self.inner, dst_ty, k.loc()));
        }
        if (src.bitWidth() < dst.bitWidth()) {
            return if (unsigned or src == .i1)
                k.emit(arith.extui(k.ctx, self.inner, dst_ty, k.loc()))
            else
                k.emit(arith.extsi(k.ctx, self.inner, dst_ty, k.loc()));
        }
        return k.emit(arith.trunci(k.ctx, self.inner, dst_ty, k.loc()));
    }

    pub fn bitCast(self: Value, dst: DType) Value {
        const k = self.kern();
        const src = self.elemDType();
        if (src == dst) return self;
        if (self.isVector()) {
            var s = self.shape();
            const last = s.len - 1;
            const total_bits = @as(u64, @intCast(s.get(last))) * src.bitWidth();
            std.debug.assert(total_bits % dst.bitWidth() == 0);
            s.set(last, @intCast(total_bits / dst.bitWidth()));
            const dst_ty = mlir.Type.vector(s.constSlice(), dst.toMlir(k.ctx));
            return k.emit(vector.bitcast(k.ctx, self.inner, dst_ty, k.loc()));
        }
        return k.emit(arith.bitcast(k.ctx, self.inner, dst.toMlir(k.ctx), k.loc()));
    }

    pub fn shapeCast(self: Value, new_shape: []const i64) Value {
        const k = self.kern();
        const dst_ty = mlir.Type.vector(new_shape, self.scalarElemType());
        return k.emit(vector.shape_cast(k.ctx, self.inner, dst_ty, k.loc()));
    }

    pub fn transpose(self: Value, perm: []const i64) Value {
        const k = self.kern();
        const s = self.shape();
        var dst_shape: Shape = .empty;
        for (perm) |p| dst_shape.appendAssumeCapacity(s.get(@intCast(p)));
        const dst_ty = mlir.Type.vector(dst_shape.constSlice(), self.scalarElemType());
        return k.emit(vector.transpose(k.ctx, self.inner, perm, dst_ty, k.loc()));
    }

    pub fn broadcast(self: Value, dst_shape: []const i64) Value {
        const k = self.kern();
        const dst_ty = mlir.Type.vector(dst_shape, self.scalarElemType());
        return k.emit(vector.broadcast(k.ctx, self.inner, dst_ty, k.loc()));
    }

    pub fn extract(self: Value, pos: []const i64) Value {
        const k = self.kern();
        const s = self.shape();
        const dst_ty = if (pos.len == s.len)
            self.scalarElemType()
        else
            mlir.Type.vector(s.constSlice()[pos.len..], self.scalarElemType());
        return k.emit(vector.extract(k.ctx, self.inner, pos, &.{}, dst_ty, k.loc()));
    }

    pub fn insert(self: Value, pos: []const i64, elem: Value) Value {
        const k = self.kern();
        return k.emit(vector.insert(k.ctx, elem.inner, self.inner, pos, &.{}, k.loc()));
    }

    pub fn reduce(self: Value, kind: CombiningKind) Value {
        const k = self.kern();
        return k.emit(vector.reduction(k.ctx, kind, self.inner, self.scalarElemType(), .{}, k.loc()));
    }

    pub fn multiReduce(self: Value, kind: CombiningKind, acc: Value, dims: []const i64) Value {
        const k = self.kern();
        return k.emit(vector.multi_reduction(k.ctx, kind, self.inner, acc.inner, dims, acc.type_(), k.loc()));
    }

    // --------------------------------------------------------- subgroup shuffle

    pub fn shuffle(self: Value, mode: ShuffleMode, offset: anytype, width: i32) Value {
        const k = self.kern();
        const off = if (@TypeOf(offset) == Value) offset else k.constant(.i32, offset);
        const w = k.constant(.i32, width);
        const op = gpu.shuffle(k.ctx, self.inner, off.inner, w.inner, mode, k.loc()).appendTo(k.currentBlock());
        return .{ .inner = op.result(0), .kernel = k };
    }

    pub fn shuffleXor(self: Value, offset: anytype, width: i32) Value {
        return self.shuffle(.xor, offset, width);
    }
    pub fn shuffleUp(self: Value, offset: anytype, width: i32) Value {
        return self.shuffle(.up, offset, width);
    }
    pub fn shuffleDown(self: Value, offset: anytype, width: i32) Value {
        return self.shuffle(.down, offset, width);
    }
    pub fn shuffleIdx(self: Value, lane: anytype, width: i32) Value {
        return self.shuffle(.idx, lane, width);
    }
};

// =============================================================================
// Builder
// =============================================================================

pub const Builder = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    ctx: *mlir.Context,
    module: *mlir.Module,
    name: []const u8,
    subgroup_size: i64 = 16,
    shared_mem_bytes: i64 = 0,
    fast_math: bool = false,
    blocks: common.BlockStack = .{},
    gpu_module_body: ?*mlir.Block = null,
    entry_block: ?*mlir.Block = null,
    arg_count: usize = 0,
    dynamic_slm_arg: ?usize = null,

    pub const OpenOpts = struct {
        subgroup_size: i64 = 16,
        /// Dynamic SLM size in bytes. When > 0, `declareArgs` / `declareArgsLow`
        /// appends a trailing `memref<Nxi8, 3>` parameter accessed via `b.dynamicSlm()`.
        shared_mem_bytes: i64 = 0,
    };

    pub const ArgSpec = struct {
        name: [:0]const u8 = "",
        dtype: DType,
        /// Static tensor shape (empty for a rank-0 scalar buffer `memref<T>`).
        dims: []const i64 = &.{},
        /// Optional OpenCL address space (null defaults to global AS 1 during lowering).
        memory_space: ?MemorySpace = null,
    };

    pub const ArgDecl = union(enum) {
        memref: struct {
            dtype: DType,
            shape: []const i64,
            memory_space: ?MemorySpace = null,
        },
        ptr_u64: void,
        index: void,
    };

    pub const NdDescOpts = struct {
        memory_space: MemorySpace = .global,
        array_length: i64 = 1,
        boundary_check: bool = true,
        layout: ?LayoutSpec = null,
        /// Required when `source` is a raw integer pointer (`ui64`/`i64`), omitted for memrefs.
        shape: []const IndexArg = &.{},
        strides: []const IndexArg = &.{},
    };

    pub const LoadNdOpts = struct {
        packed_: bool = false,
        transpose: []const i64 = &.{},
        l1_hint: ?CachePolicy = null,
        l2_hint: ?CachePolicy = null,
        l3_hint: ?CachePolicy = null,
        layout: ?LayoutSpec = null,
        /// Override automatic lane/subgroup result type inference.
        result_type: ?*const mlir.Type = null,
    };

    pub const StoreNdOpts = struct {
        l1_hint: ?CachePolicy = null,
        l2_hint: ?CachePolicy = null,
        l3_hint: ?CachePolicy = null,
        layout: ?LayoutSpec = null,
    };

    pub const PrefetchNdOpts = struct {
        l1_hint: ?CachePolicy = null,
        l2_hint: ?CachePolicy = null,
        l3_hint: ?CachePolicy = null,
        layout: ?LayoutSpec = null,
    };

    pub const DpasOpts = struct {
        layout_a: ?LayoutSpec = null,
        layout_b: ?LayoutSpec = null,
        layout_cd: ?LayoutSpec = null,
        /// Result element dtype when `acc == null`.
        result_dtype: DType = .f32,
        /// Override result type when `acc == null`.
        result_type: ?*const mlir.Type = null,
    };

    pub const DpasMxOpts = struct {
        layout_a: ?LayoutSpec = null,
        layout_b: ?LayoutSpec = null,
        layout_cd: ?LayoutSpec = null,
        layout_a_scale: ?LayoutSpec = null,
        layout_b_scale: ?LayoutSpec = null,
        result_dtype: DType = .f32,
        result_type: ?*const mlir.Type = null,
    };

    pub const GatherOpts = struct {
        l1_hint: ?CachePolicy = null,
        l2_hint: ?CachePolicy = null,
        l3_hint: ?CachePolicy = null,
        layout: ?LayoutSpec = null,
        contiguity: ?i64 = null,
        /// Required when `source` is a raw pointer instead of a memref.
        dtype: ?DType = null,
    };

    pub const ScatterOpts = struct {
        l1_hint: ?CachePolicy = null,
        l2_hint: ?CachePolicy = null,
        l3_hint: ?CachePolicy = null,
        layout: ?LayoutSpec = null,
        contiguity: ?i64 = null,
    };

    pub const PrefetchOpts = struct {
        l1_hint: ?CachePolicy = null,
        l2_hint: ?CachePolicy = null,
        l3_hint: ?CachePolicy = null,
        offset_align_byte: ?i64 = null,
        layout: ?LayoutSpec = null,
    };

    pub const AtomicRmwOpts = struct {
        layout: ?LayoutSpec = null,
    };

    pub const MemDescOpts = struct {
        stride: []const i64 = &.{},
        block: []const i64 = &.{},
    };

    pub const LoadMatrixOpts = struct {
        subgroup_block_io: bool = false,
        layout: ?LayoutSpec = null,
    };

    pub const StoreMatrixOpts = struct {
        subgroup_block_io: bool = false,
        layout: ?LayoutSpec = null,
    };

    pub const ConvertLayoutOpts = struct {
        input_layout: ?LayoutSpec = null,
    };

    pub fn open(allocator: std.mem.Allocator, ctx: *mlir.Context, name: []const u8) !Builder {
        return openOpts(allocator, ctx, name, .{});
    }

    pub fn openOpts(allocator: std.mem.Allocator, ctx: *mlir.Context, name: []const u8, opts: OpenOpts) !Builder {
        const location: *const mlir.Location = .unknown(ctx);
        const mod = mlir.Module.init(location);
        mod.operation().setAttributeByName("gpu.container_module", .unit(ctx));
        std.debug.assert(opts.shared_mem_bytes >= 0);
        return .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
            .ctx = ctx,
            .module = mod,
            .name = name,
            .subgroup_size = opts.subgroup_size,
            .shared_mem_bytes = opts.shared_mem_bytes,
        };
    }

    pub fn deinit(self: *Builder) void {
        self.blocks.blocks.deinit(self.allocator);
        self.module.deinit();
        self.arena.deinit();
    }

    pub fn loc(self: *const Builder) *const mlir.Location {
        return .unknown(self.ctx);
    }

    pub fn setFastMath(self: *Builder, enabled: bool) void {
        self.fast_math = enabled;
    }

    pub fn pushBlock(self: *Builder, block: *mlir.Block) void {
        self.blocks.push(self.allocator, block);
    }

    pub fn popBlock(self: *Builder) void {
        self.blocks.pop();
    }

    pub fn currentBlock(self: *const Builder) *mlir.Block {
        return self.blocks.current();
    }

    pub fn emit(self: *Builder, op: *mlir.Operation) Value {
        _ = op.appendTo(self.currentBlock());
        return .{ .inner = op.result(0), .kernel = self };
    }

    fn emitFloat(self: *Builder, op: *mlir.Operation) Value {
        if (self.fast_math) {
            const attr = arith.FastMathAttr.get(self.ctx, .{ .value = arith.FastMathFlags.fast }) catch unreachable;
            op.setAttributeByName("fastmath", attr.attribute());
        }
        return self.emit(op);
    }

    pub fn emitNone(self: *Builder, op: *mlir.Operation) void {
        _ = op.appendTo(self.currentBlock());
    }

    pub fn scalarTy(self: *const Builder, dt: DType) *const mlir.Type {
        return dt.toMlir(self.ctx);
    }

    pub fn vectorTy(self: *const Builder, shape: []const i64, dt: DType) *const mlir.Type {
        return mlir.Type.vector(shape, dt.toMlir(self.ctx));
    }

    fn withSameShape(self: *const Builder, ty: *const mlir.Type, dt: DType) *const mlir.Type {
        if (ty.isA(mlir.VectorType)) |v| {
            var dims: Value.Shape = .empty;
            for (0..v.shaped().rank()) |i| dims.appendAssumeCapacity(v.shaped().dimension(i));
            return mlir.Type.vector(dims.constSlice(), dt.toMlir(self.ctx));
        }
        return dt.toMlir(self.ctx);
    }

    // --------------------------------------------------------- arguments

    fn numericMemSpace(self: *const Builder, ms: MemorySpace) *const mlir.Attribute {
        return switch (ms) {
            .global => .int(self.ctx, .i64, 1),
            .slm => .int(self.ctx, .i64, 3),
        };
    }

    fn argDeclType(self: *Builder, raw: anytype) *const mlir.Type {
        const T = @TypeOf(raw);
        if (T == ArgDecl) {
            return switch (raw) {
                .memref => |m| mlir.Type.memRef(
                    m.dtype.storageElem().toMlir(self.ctx),
                    m.shape,
                    null,
                    if (m.memory_space) |ms| self.numericMemSpace(ms) else null,
                ),
                .ptr_u64 => .int(self.ctx, .u64),
                .index => .index(self.ctx),
            };
        }
        if (@hasField(T, "memref")) {
            const m = raw.memref;
            const dt: DType = m.dtype;
            const ms: ?MemorySpace = if (@hasField(@TypeOf(m), "memory_space")) m.memory_space else null;
            return mlir.Type.memRef(
                dt.storageElem().toMlir(self.ctx),
                m.shape,
                null,
                if (ms) |s| self.numericMemSpace(s) else null,
            );
        }
        if (@hasField(T, "ptr_u64")) return .int(self.ctx, .u64);
        if (@hasField(T, "index")) return .index(self.ctx);
        @compileError("declareArgs: expected .{ .memref = ... }, .{ .ptr_u64 = {} }, or .{ .index = {} }; got " ++ @typeName(T));
    }

    /// Declare named kernel arguments from a struct literal of `ArgDecl`s.
    pub fn declareArgs(self: *Builder, comptime spec: anytype) !common.NamedArgs(@TypeOf(spec), Value) {
        const field_names = @typeInfo(@TypeOf(spec)).@"struct".field_names;
        var arg_types: [field_names.len]*const mlir.Type = undefined;
        inline for (field_names, 0..) |fname, i| {
            arg_types[i] = self.argDeclType(@field(spec, fname));
        }
        try self.openKernelFunc(&arg_types);

        var out: common.NamedArgs(@TypeOf(spec), Value) = undefined;
        inline for (field_names, 0..) |fname, i| {
            @field(out, fname) = self.arg(i);
        }
        return out;
    }

    /// Low-level argument declaration from a runtime slice of `ArgSpec`s
    /// (used by `zml.kernel.xegpu.Kernel.emit`).
    pub fn declareArgsLow(self: *Builder, specs: []const ArgSpec) !void {
        const types = try self.arena.allocator().alloc(*const mlir.Type, specs.len);
        for (specs, 0..) |s, i| {
            const elem_ty = s.dtype.storageElem().toMlir(self.ctx);
            const mem_space = if (s.memory_space) |ms| self.numericMemSpace(ms) else null;
            types[i] = mlir.Type.memRef(elem_ty, s.dims, null, mem_space);
        }
        try self.openKernelFunc(types);
    }

    fn openKernelFunc(self: *Builder, arg_types: []const *const mlir.Type) !void {
        const all_types: []const *const mlir.Type = if (self.shared_mem_bytes > 0) blk: {
            const buf = try self.arena.allocator().alloc(*const mlir.Type, arg_types.len + 1);
            @memcpy(buf[0..arg_types.len], arg_types);
            buf[arg_types.len] = mlir.Type.memRef(
                .int(self.ctx, .i8),
                &.{self.shared_mem_bytes},
                null,
                .int(self.ctx, .i64, 3),
            );
            self.dynamic_slm_arg = arg_types.len;
            break :blk buf;
        } else blk: {
            self.dynamic_slm_arg = null;
            break :blk arg_types;
        };

        const locs = try self.arena.allocator().alloc(*const mlir.Location, all_types.len);
        @memset(locs, self.loc());
        const entry = mlir.Block.init(all_types, locs);
        const mod_body = mlir.Block.init(&.{}, &.{});
        _ = gpu.func(self.ctx, .{
            .name = self.name,
            .args = all_types,
            .block = entry,
            .location = self.loc(),
            .kernel = true,
        }).appendTo(mod_body);
        _ = gpu.module(self.ctx, gpu_module_name, mod_body, self.loc()).appendTo(self.module.body());

        self.gpu_module_body = mod_body;
        self.entry_block = entry;
        self.arg_count = all_types.len;
        self.blocks.clear();
        self.pushBlock(entry);
    }

    pub fn arg(self: *Builder, idx: usize) Value {
        const entry = self.entry_block orelse @panic("xegpu.Builder.arg: call declareArgs first");
        std.debug.assert(idx < self.arg_count);
        return .{ .inner = entry.argument(idx), .kernel = self };
    }

    /// Returns the trailing dynamic SLM buffer (`memref<shared_mem_bytes x i8, 3>`)
    /// bound by XLA when `OpenOpts`/`CallOpts.shared_mem_bytes > 0`.
    pub fn dynamicSlm(self: *Builder) Value {
        const idx = self.dynamic_slm_arg orelse
            @panic("xegpu.Builder.dynamicSlm: requires OpenOpts/CallOpts.shared_mem_bytes > 0");
        return self.arg(idx);
    }

    // --------------------------------------------------------- GPU IDs

    pub fn threadId(self: *Builder, dim: Dim) Value {
        return self.emit(gpu.thread_id(self.ctx, dim, self.loc()));
    }
    pub fn blockId(self: *Builder, dim: Dim) Value {
        return self.emit(gpu.block_id(self.ctx, dim, self.loc()));
    }
    pub fn blockDim(self: *Builder, dim: Dim) Value {
        return self.emit(gpu.block_dim(self.ctx, dim, self.loc()));
    }
    pub fn gridDim(self: *Builder, dim: Dim) Value {
        return self.emit(gpu.grid_dim(self.ctx, dim, self.loc()));
    }
    pub fn subgroupId(self: *Builder) Value {
        return self.emit(gpu.subgroup_id(self.ctx, self.loc()));
    }
    pub fn laneId(self: *Builder) Value {
        return self.emit(gpu.lane_id(self.ctx, self.loc()));
    }
    pub fn subgroupSize(self: *Builder) Value {
        return self.emit(gpu.subgroup_size(self.ctx, self.loc()));
    }
    pub fn numSubgroups(self: *Builder) Value {
        return self.emit(gpu.num_subgroups(self.ctx, self.loc()));
    }

    // --------------------------------------------------------- constants & coercion

    pub fn index(self: *Builder, v: i64) Value {
        return self.emit(arith.constant_index(self.ctx, v, self.loc()));
    }

    fn toF64(v: anytype) f64 {
        return switch (@typeInfo(@TypeOf(v))) {
            .comptime_float, .float => @floatCast(v),
            .comptime_int, .int => @floatFromInt(v),
            .bool => if (v) 1.0 else 0.0,
            else => @compileError("expected numeric or bool literal; got " ++ @typeName(@TypeOf(v))),
        };
    }

    fn toI64(v: anytype) i64 {
        return switch (@typeInfo(@TypeOf(v))) {
            .bool => if (v) 1 else 0,
            .comptime_int, .int => @intCast(v),
            .comptime_float, .float => @panic("xegpu: float literal passed for integer/index constant"),
            else => @compileError("expected numeric or bool literal; got " ++ @typeName(@TypeOf(v))),
        };
    }

    pub fn constant(self: *Builder, dt: DType, v: anytype) Value {
        if (dt.isFloat()) {
            const fv = toF64(v);
            return switch (dt) {
                .f16 => self.emit(arith.constant_float(self.ctx, fv, .f16, self.loc())),
                .bf16 => self.emit(arith.constant_float(self.ctx, fv, .bf16, self.loc())),
                .f32 => self.emit(arith.constant_float(self.ctx, fv, .f32, self.loc())),
                .tf32 => self.emit(arith.constant_float(self.ctx, fv, .tf32, self.loc())),
                .f64 => self.emit(arith.constant_float(self.ctx, fv, .f64, self.loc())),
                .f8e4m3fn => self.emit(arith.constant_float(self.ctx, fv, .f8e4m3fn, self.loc())),
                .f8e5m2 => self.emit(arith.constant_float(self.ctx, fv, .f8e5m2, self.loc())),
                .f8e8m0fnu => self.emit(arith.constant_float(self.ctx, fv, .f8e8m0fnu, self.loc())),
                .f4e2m1fn => self.emit(arith.constant_float(self.ctx, fv, .f4e2m1fn, self.loc())),
                else => unreachable,
            };
        }
        return self.emit(arith.constant_int(self.ctx, toI64(v), dt.toMlir(self.ctx), self.loc()));
    }

    /// Dense splat vector constant `arith.constant dense<v> : vector<shape x dt>`.
    pub fn splat(self: *Builder, shape: []const i64, dt: DType, v: anytype) Value {
        const vec_ty = self.vectorTy(shape, dt);
        if (dt.isFloat()) {
            return self.emit(arith.constant_dense_splat_f(self.ctx, toF64(v), vec_ty, self.loc()));
        }
        return self.emit(arith.constant_dense_splat_i(self.ctx, toI64(v), vec_ty, self.loc()));
    }

    /// `vector.step : vector<len x index>`.
    pub fn step(self: *Builder, len: i64) Value {
        const vec_ty = mlir.Type.vector(&.{len}, .index(self.ctx));
        return self.emit(vector.step(self.ctx, vec_ty, self.loc()));
    }

    /// `vector.constant_mask [dims] : vector<shape x i1>`.
    pub fn constantMask(self: *Builder, shape: []const i64, mask_dims: []const i64) Value {
        const vec_ty = mlir.Type.vector(shape, .int(self.ctx, .i1));
        return self.emit(vector.constant_mask(self.ctx, mask_dims, vec_ty, self.loc()));
    }

    pub fn lift(self: *Builder, v: anytype) Value {
        const T = @TypeOf(v);
        if (T == Value) return v;
        return switch (@typeInfo(T)) {
            .bool => self.constant(.i1, v),
            .comptime_int, .int => self.constant(.i32, v),
            .comptime_float, .float => self.constant(.f32, v),
            else => @compileError("xegpu.Builder.lift: unsupported type " ++ @typeName(T)),
        };
    }

    pub fn constantLike(self: *Builder, v: anytype, like: Value) Value {
        if (@TypeOf(v) == Value) return v;
        if (like.isIndex()) {
            return self.index(toI64(v));
        }
        const dt = like.elemDType();
        if (like.isVector()) {
            const s = like.shape();
            return self.splat(s.constSlice(), dt, v);
        }
        return self.constant(dt, v);
    }

    pub fn coerce(self: *Builder, lhs: Value, rhs_any: anytype) struct { Value, Value } {
        if (@TypeOf(rhs_any) != Value) {
            return .{ lhs, self.constantLike(rhs_any, lhs) };
        }
        const rhs: Value = rhs_any;
        if (lhs.type_().eql(rhs.type_())) return .{ lhs, rhs };
        if (lhs.isVector() and !rhs.isVector()) {
            const s = lhs.shape();
            return .{ lhs, rhs.broadcast(s.constSlice()) };
        }
        if (!lhs.isVector() and rhs.isVector()) {
            const s = rhs.shape();
            return .{ lhs.broadcast(s.constSlice()), rhs };
        }
        return .{ lhs, rhs };
    }

    // --------------------------------------------------------- XeGPU operations

    fn toIndexArgs(_: *Builder, offsets: anytype) stdx.BoundedArray(IndexArg, 16) {
        var out: stdx.BoundedArray(IndexArg, 16) = .empty;
        const T = @TypeOf(offsets);
        switch (@typeInfo(T)) {
            .pointer => |p| {
                if (p.size == .slice and p.child == IndexArg) {
                    out.appendSliceAssumeCapacity(offsets);
                    return out;
                }
                if (p.size == .slice and p.child == Value) {
                    for (offsets) |v| out.appendAssumeCapacity(.{ .dynamic = v.toIndex().inner });
                    return out;
                }
                if (p.size == .slice and p.child == i64) {
                    for (offsets) |s| out.appendAssumeCapacity(.{ .static = s });
                    return out;
                }
            },
            .@"struct" => |s| {
                if (s.is_tuple) {
                    inline for (s.field_names) |fname| {
                        const elem = @field(offsets, fname);
                        const ET = @TypeOf(elem);
                        if (ET == IndexArg) {
                            out.appendAssumeCapacity(elem);
                        } else if (ET == Value) {
                            out.appendAssumeCapacity(.{ .dynamic = elem.toIndex().inner });
                        } else if (@typeInfo(ET) == .comptime_int or @typeInfo(ET) == .int) {
                            out.appendAssumeCapacity(.{ .static = @intCast(elem) });
                        } else {
                            @compileError("offset element must be int, Value, or IndexArg; got " ++ @typeName(ET));
                        }
                    }
                    return out;
                }
            },
            else => {},
        }
        @compileError("offsets must be a tuple of ints/Values or a slice of IndexArg/Value/i64; got " ++ @typeName(T));
    }

    /// `xegpu.create_nd_tdesc`: creates a `TensorDesc` of `tile_shape` over
    /// `source` (a memref or raw integer pointer).
    pub fn ndDesc(self: *Builder, source: Value, tile_shape: []const i64, opts: NdDescOpts) Value {
        const elem_ty = if (source.isMemRef())
            source.scalarElemType()
        else
            @panic("xegpu.Builder.ndDesc: raw pointer sources must use ndDescTyped");
        return self.ndDescTyped(source, tile_shape, dtypes.fromMlir(self.ctx, elem_ty).?, opts);
    }

    /// `xegpu.create_nd_tdesc` with an explicit element `DType` (required for
    /// raw pointer sources).
    pub fn ndDescTyped(self: *Builder, source: Value, tile_shape: []const i64, dtype: DType, opts: NdDescOpts) Value {
        const has_non_default_enc = opts.memory_space != .global or opts.array_length != 1 or !opts.boundary_check;
        const enc = if (has_non_default_enc)
            (xegpu.blockTensorDescAttr(self.ctx, .{
                .memory_space = opts.memory_space,
                .array_length = opts.array_length,
                .boundary_check = opts.boundary_check,
            }) catch |err| std.debug.panic("xegpu.ndDesc: invalid block_tdesc_attr: {}", .{err}))
        else
            null;
        const layout = resolveLayout(self.ctx, opts.layout);
        const td_ty = xegpu.tensorDescType(self.ctx, .{
            .shape = tile_shape,
            .elementType = dtype.toMlir(self.ctx),
            .encoding = enc,
            .layout = layout,
        }) catch |err| std.debug.panic("xegpu.ndDesc: invalid tensor_desc type: {}", .{err});

        return self.emit(xegpu.create_nd_tdesc(self.ctx, source.inner, td_ty, .{
            .shape = opts.shape,
            .strides = opts.strides,
        }, self.loc()));
    }

    /// `xegpu.load_nd`: loads a block from `tdesc` at `offsets`.
    /// When `opts.result_type` is omitted:
    /// - If `opts.layout` or `tdesc`'s type carries a `DistributeLayoutAttr`,
    ///   infers the full subgroup/workgroup vector shape (`tdesc` shape).
    /// - Otherwise (lane level), infers `vector<total_elems / subgroup_size x elem>`.
    pub fn loadNd(self: *Builder, tdesc: Value, offsets: anytype, opts: LoadNdOpts) Value {
        const td = tdesc.type_().isA(xegpu.TensorDescType) orelse
            std.debug.panic("xegpu.loadNd: expected !xegpu.tensor_desc, got {f}", .{tdesc.type_()});
        const layout = resolveLayout(self.ctx, opts.layout);
        const result_ty = opts.result_type orelse blk: {
            const elem_ty = td.elementType();
            if (layout != null or td.layout() != null) {
                var dims: Value.Shape = .empty;
                for (0..td.rank()) |i| dims.appendAssumeCapacity(td.dimension(i));
                break :blk mlir.Type.vector(dims.constSlice(), elem_ty);
            }
            var total: i64 = 1;
            for (0..td.rank()) |i| total *= td.dimension(i);
            if (td.encoding()) |enc| {
                if (enc.isA(xegpu.BlockTensorDescAttr)) |ba| {
                    total *= ba.arrayLength();
                }
            }
            if (@rem(total, self.subgroup_size) != 0) {
                std.debug.panic("xegpu.loadNd: tile has {d} elements, not divisible by subgroup_size {d}", .{ total, self.subgroup_size });
            }
            break :blk mlir.Type.vector(&.{@divExact(total, self.subgroup_size)}, elem_ty);
        };
        const idx_args = self.toIndexArgs(offsets);
        return self.emit(xegpu.load_nd(self.ctx, tdesc.inner, idx_args.constSlice(), result_ty, .{
            .packed_ = opts.packed_,
            .transpose = opts.transpose,
            .l1_hint = opts.l1_hint,
            .l2_hint = opts.l2_hint,
            .l3_hint = opts.l3_hint,
            .layout = layout,
        }, self.loc()));
    }

    /// `xegpu.store_nd`: stores `val` into `tdesc` at `offsets`.
    pub fn storeNd(self: *Builder, val: Value, tdesc: Value, offsets: anytype, opts: StoreNdOpts) void {
        const idx_args = self.toIndexArgs(offsets);
        self.emitNone(xegpu.store_nd(self.ctx, val.inner, tdesc.inner, idx_args.constSlice(), .{
            .l1_hint = opts.l1_hint,
            .l2_hint = opts.l2_hint,
            .l3_hint = opts.l3_hint,
            .layout = resolveLayout(self.ctx, opts.layout),
        }, self.loc()));
    }

    /// `xegpu.prefetch_nd`: prefetches a block from `tdesc` at `offsets`.
    pub fn prefetchNd(self: *Builder, tdesc: Value, offsets: anytype, opts: PrefetchNdOpts) void {
        const idx_args = self.toIndexArgs(offsets);
        self.emitNone(xegpu.prefetch_nd(self.ctx, tdesc.inner, idx_args.constSlice(), .{
            .l1_hint = opts.l1_hint,
            .l2_hint = opts.l2_hint,
            .l3_hint = opts.l3_hint,
            .layout = resolveLayout(self.ctx, opts.layout),
        }, self.loc()));
    }

    /// `xegpu.dpas`: matrix multiply-accumulate `lhs * rhs (+ acc)`.
    pub fn dpas(self: *Builder, lhs: Value, rhs: Value, acc: ?Value, opts: DpasOpts) Value {
        const result_ty = opts.result_type orelse if (acc) |a| a.type_() else blk: {
            const ls = lhs.shape();
            const rs = rhs.shape();
            if (ls.len == 1) {
                break :blk mlir.Type.vector(&.{ls.get(0)}, opts.result_dtype.toMlir(self.ctx));
            }
            var res_shape: Value.Shape = .empty;
            for (0..ls.len - 2) |i| res_shape.appendAssumeCapacity(ls.get(i));
            res_shape.appendAssumeCapacity(ls.get(ls.len - 2));
            res_shape.appendAssumeCapacity(rs.get(rs.len - 1));
            break :blk mlir.Type.vector(res_shape.constSlice(), opts.result_dtype.toMlir(self.ctx));
        };
        return self.emit(xegpu.dpas(self.ctx, lhs.inner, rhs.inner, result_ty, .{
            .acc = if (acc) |a| a.inner else null,
            .layout_a = resolveLayout(self.ctx, opts.layout_a),
            .layout_b = resolveLayout(self.ctx, opts.layout_b),
            .layout_cd = resolveLayout(self.ctx, opts.layout_cd),
        }, self.loc()));
    }

    /// `xegpu.dpas_mx`: microscaling matrix multiply-accumulate.
    pub fn dpasMx(
        self: *Builder,
        a: Value,
        b: Value,
        acc: ?Value,
        scale_a: ?Value,
        scale_b: ?Value,
        opts: DpasMxOpts,
    ) Value {
        const result_ty = opts.result_type orelse if (acc) |ac| ac.type_() else blk: {
            const as = a.shape();
            const bs = b.shape();
            if (as.len == 1) {
                break :blk mlir.Type.vector(&.{as.get(0)}, opts.result_dtype.toMlir(self.ctx));
            }
            var res_shape: Value.Shape = .empty;
            for (0..as.len - 2) |i| res_shape.appendAssumeCapacity(as.get(i));
            res_shape.appendAssumeCapacity(as.get(as.len - 2));
            res_shape.appendAssumeCapacity(bs.get(bs.len - 1));
            break :blk mlir.Type.vector(res_shape.constSlice(), opts.result_dtype.toMlir(self.ctx));
        };
        return self.emit(xegpu.dpas_mx(self.ctx, a.inner, b.inner, result_ty, .{
            .acc = if (acc) |v| v.inner else null,
            .scale_a = if (scale_a) |v| v.inner else null,
            .scale_b = if (scale_b) |v| v.inner else null,
            .layout_a = resolveLayout(self.ctx, opts.layout_a),
            .layout_b = resolveLayout(self.ctx, opts.layout_b),
            .layout_cd = resolveLayout(self.ctx, opts.layout_cd),
            .layout_a_scale = resolveLayout(self.ctx, opts.layout_a_scale),
            .layout_b_scale = resolveLayout(self.ctx, opts.layout_b_scale),
        }, self.loc()));
    }

    /// `xegpu.load`: scattered gather from a 1D memref or pointer.
    pub fn gather(self: *Builder, source: Value, offsets: Value, mask: Value, opts: GatherOpts) Value {
        const elem_ty = if (opts.dtype) |dt|
            dt.toMlir(self.ctx)
        else if (source.isMemRef())
            source.scalarElemType()
        else
            @panic("xegpu.Builder.gather: raw pointer source requires opts.dtype");
        const result_ty = if (offsets.isVector()) blk: {
            const s = offsets.shape();
            break :blk mlir.Type.vector(s.constSlice(), elem_ty);
        } else elem_ty;
        return self.emit(xegpu.load(self.ctx, source.inner, offsets.inner, mask.inner, result_ty, .{
            .l1_hint = opts.l1_hint,
            .l2_hint = opts.l2_hint,
            .l3_hint = opts.l3_hint,
            .layout = resolveLayout(self.ctx, opts.layout),
            .contiguity = opts.contiguity,
        }, self.loc()));
    }

    /// `xegpu.store`: scattered store to a 1D memref or pointer.
    pub fn scatter(self: *Builder, val: Value, dest: Value, offsets: Value, mask: Value, opts: ScatterOpts) void {
        self.emitNone(xegpu.store(self.ctx, val.inner, dest.inner, offsets.inner, mask.inner, .{
            .l1_hint = opts.l1_hint,
            .l2_hint = opts.l2_hint,
            .l3_hint = opts.l3_hint,
            .layout = resolveLayout(self.ctx, opts.layout),
            .contiguity = opts.contiguity,
        }, self.loc()));
    }

    /// `xegpu.prefetch`: scattered prefetch from a 1D memref or pointer.
    pub fn prefetch(self: *Builder, source: Value, offsets: Value, opts: PrefetchOpts) void {
        self.emitNone(xegpu.prefetch(self.ctx, source.inner, offsets.inner, .{
            .l1_hint = opts.l1_hint,
            .l2_hint = opts.l2_hint,
            .l3_hint = opts.l3_hint,
            .offset_align_byte = opts.offset_align_byte,
            .layout = resolveLayout(self.ctx, opts.layout),
        }, self.loc()));
    }

    /// `xegpu.atomic_rmw`: atomic read-modify-write on a tensor descriptor.
    pub fn atomicRmw(self: *Builder, kind: AtomicRMWKind, tdesc: Value, mask: Value, val: Value, opts: AtomicRmwOpts) Value {
        return self.emit(xegpu.atomic_rmw(self.ctx, tdesc.inner, mask.inner, val.inner, val.type_(), kind, .{
            .layout = resolveLayout(self.ctx, opts.layout),
        }, self.loc()));
    }

    /// Static SLM allocation (`memref.alloca : memref<shape x dt, 3>`).
    /// Lowered to an internal address-space-3 global by XLA's XeGPU compiler.
    pub fn allocSlm(self: *Builder, dt: DType, shape: []const i64) Value {
        const ty = mlir.Type.memRef(dt.toMlir(self.ctx), shape, null, .int(self.ctx, .i64, 3));
        return self.emit(memref.alloca(self.ctx, ty, &.{}, &.{}, .{}, self.loc()));
    }

    /// `xegpu.create_mem_desc`: creates an SLM matrix descriptor.
    pub fn memDesc(self: *Builder, slm: Value, shape: []const i64, dt: DType, opts: MemDescOpts) Value {
        const ml = if (opts.stride.len > 0 or opts.block.len > 0)
            (xegpu.MemLayoutAttr.getStrideBlock(self.ctx, .{ .stride = opts.stride, .block = opts.block }) catch |err|
                std.debug.panic("xegpu.memDesc: invalid mem_layout: {}", .{err}))
        else
            null;
        const ty = xegpu.memDescType(self.ctx, .{
            .shape = shape,
            .elementType = dt.toMlir(self.ctx),
            .mem_layout = ml,
        }) catch |err| std.debug.panic("xegpu.memDesc: invalid mem_desc type: {}", .{err});
        return self.emit(xegpu.create_mem_desc(self.ctx, slm.inner, ty, self.loc()));
    }

    /// `xegpu.load_matrix`: loads a scalar (when `result_shape` is empty) or
    /// vector from an SLM `MemDesc`.
    pub fn loadMatrix(self: *Builder, mdesc: Value, offsets: anytype, result_shape: []const i64, opts: LoadMatrixOpts) Value {
        const md = mdesc.type_().isA(xegpu.MemDescType) orelse
            std.debug.panic("xegpu.loadMatrix: expected !xegpu.mem_desc, got {f}", .{mdesc.type_()});
        const result_ty = if (result_shape.len == 0)
            md.elementType()
        else
            mlir.Type.vector(result_shape, md.elementType());
        const idx_args = self.toIndexArgs(offsets);
        return self.emit(xegpu.load_matrix(self.ctx, mdesc.inner, idx_args.constSlice(), result_ty, .{
            .subgroup_block_io = opts.subgroup_block_io,
            .layout = resolveLayout(self.ctx, opts.layout),
        }, self.loc()));
    }

    /// `xegpu.store_matrix`: stores a scalar or vector into an SLM `MemDesc`.
    pub fn storeMatrix(self: *Builder, data: Value, mdesc: Value, offsets: anytype, opts: StoreMatrixOpts) void {
        const idx_args = self.toIndexArgs(offsets);
        self.emitNone(xegpu.store_matrix(self.ctx, data.inner, mdesc.inner, idx_args.constSlice(), .{
            .subgroup_block_io = opts.subgroup_block_io,
            .layout = resolveLayout(self.ctx, opts.layout),
        }, self.loc()));
    }

    pub fn allocNbarrier(self: *Builder, count: i64) void {
        self.emitNone(xegpu.alloc_nbarrier(self.ctx, count, self.loc()));
    }

    pub fn initNbarrier(self: *Builder, id: anytype, participants: anytype) Value {
        const id_v = if (@TypeOf(id) == Value) id else self.constant(.i8, id);
        const part_v = if (@TypeOf(participants) == Value) participants else self.constant(.i8, participants);
        return self.emit(xegpu.init_nbarrier(self.ctx, id_v.inner, part_v.inner, self.loc()));
    }

    pub fn nbarrierArrive(self: *Builder, nbar: Value) void {
        self.emitNone(xegpu.nbarrier_arrive(self.ctx, nbar.inner, self.loc()));
    }

    pub fn nbarrierWait(self: *Builder, nbar: Value) void {
        self.emitNone(xegpu.nbarrier_wait(self.ctx, nbar.inner, self.loc()));
    }

    pub fn fence(self: *Builder, memory_kind: MemorySpace, scope: FenceScope) void {
        self.emitNone(xegpu.fence(self.ctx, memory_kind, scope, self.loc()));
    }

    pub fn barrier(self: *Builder) void {
        self.emitNone(gpu.barrier(self.ctx, self.loc()));
    }

    pub fn convertLayout(self: *Builder, source: Value, target: anytype, opts: ConvertLayoutOpts) Value {
        const target_attr = resolveLayout(self.ctx, target) orelse
            @panic("xegpu.convertLayout: target layout cannot be null");
        return self.emit(xegpu.convert_layout(self.ctx, source.inner, target_attr, .{
            .input_layout = resolveLayout(self.ctx, opts.input_layout),
        }, self.loc()));
    }

    pub fn laneShuffle(self: *Builder, source: Value, mode: LaneShuffleMode) Value {
        return self.emit(xegpu.lane_shuffle(self.ctx, source.inner, mode, self.loc()));
    }

    pub fn truncfMx(self: *Builder, source: Value, dst_dtype: DType) Value {
        const dst_ty = self.withSameShape(source.type_(), dst_dtype);
        return self.emit(xegpu.truncf(self.ctx, source.inner, dst_ty, self.loc()));
    }

    // --------------------------------------------------------- memref scalar load/store

    /// `memref.load` of a scalar element (useful for rank-0 scalar buffers).
    pub fn memrefLoad(self: *Builder, mem: Value, indices: anytype) Value {
        const args = self.toIndexValues(indices);
        return self.emit(memref.load(self.ctx, mem.inner, args.constSlice(), .{}, self.loc()));
    }

    /// `memref.store` of a scalar element.
    pub fn memrefStore(self: *Builder, val: Value, mem: Value, indices: anytype) void {
        const args = self.toIndexValues(indices);
        self.emitNone(memref.store(self.ctx, val.inner, mem.inner, args.constSlice(), .{}, self.loc()));
    }

    fn toIndexValues(self: *Builder, indices: anytype) stdx.BoundedArray(*const mlir.Value, 16) {
        var out: stdx.BoundedArray(*const mlir.Value, 16) = .empty;
        const T = @TypeOf(indices);
        switch (@typeInfo(T)) {
            .@"struct" => |s| {
                if (s.is_tuple) {
                    inline for (s.field_names) |fname| {
                        const elem = @field(indices, fname);
                        const ET = @TypeOf(elem);
                        if (ET == Value) {
                            out.appendAssumeCapacity(elem.toIndex().inner);
                        } else if (@typeInfo(ET) == .comptime_int or @typeInfo(ET) == .int) {
                            out.appendAssumeCapacity(self.index(@intCast(elem)).inner);
                        } else {
                            @compileError("index element must be int or Value; got " ++ @typeName(ET));
                        }
                    }
                    return out;
                }
            },
            else => {},
        }
        @compileError("indices must be a tuple of ints/Values; got " ++ @typeName(T));
    }

    // --------------------------------------------------------- control flow (dsl/common)

    fn defaultForLower(self: *Builder, lower: anytype) Value {
        return self.index(@intCast(lower));
    }

    pub fn openFor(
        self: *Builder,
        lower: anytype,
        upper: anytype,
        step_val: anytype,
        inits: anytype,
    ) common.ForScope(Builder, Value, common.arity(@TypeOf(inits), "openFor: inits")) {
        return self.openForOpts(lower, upper, step_val, inits, .{});
    }

    pub fn openForOpts(
        self: *Builder,
        lower: anytype,
        upper: anytype,
        step_val: anytype,
        inits: anytype,
        opts: common.ForOpts,
    ) common.ForScope(Builder, Value, common.arity(@TypeOf(inits), "openFor: inits")) {
        const bounds = common.forBounds(self, Value, lower, upper, step_val, defaultForLower);
        return common.openFor(self, Value, bounds, inits, opts);
    }

    pub fn openIf(self: *Builder, cond: Value) common.IfOnlyScope(Builder, Value) {
        return common.openIf(self, Value, cond);
    }

    pub fn openIfElse(
        self: *Builder,
        cond: Value,
        result_types: anytype,
    ) common.IfScope(Builder, Value, common.arity(@TypeOf(result_types), "openIfElse: result_types")) {
        return common.openIfElse(self, Value, cond, result_types);
    }

    pub fn openWhile(
        self: *Builder,
        inits: anytype,
        after_types: anytype,
    ) common.WhileScope(
        Builder,
        Value,
        common.arity(@TypeOf(inits), "openWhile: inits"),
        common.arity(@TypeOf(after_types), "openWhile: after_types"),
    ) {
        return common.openWhile(self, Value, inits, after_types);
    }

    // --------------------------------------------------------- finish

    pub fn finish(self: *Builder) FinishError![:0]const u8 {
        if (self.blocks.blocks.items.len != 1) {
            std.debug.panic("xegpu.Builder.finish: {d} unclosed control-flow scope(s)", .{self.blocks.blocks.items.len - 1});
        }
        self.emitNone(gpu.return_(self.ctx, &.{}, self.loc()));
        try common.verify(self.module, "dsl/xegpu");

        var aw: std.Io.Writer.Allocating = .init(self.allocator);
        errdefer aw.deinit();
        try aw.writer.print("{f}\n", .{self.module.operation().fmt(.{ .debug_info = false })});
        return aw.toOwnedSliceSentinel(0);
    }
};

// =============================================================================
// Unit tests
// =============================================================================

fn testContext() !*mlir.Context {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    registerDialects(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();
    return ctx;
}

test "lane-level 2D block add verifies and round-trips" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "add_2d");
    defer b.deinit();

    const a = try b.declareArgs(.{
        .a = .{ .memref = .{ .dtype = .f32, .shape = &.{ 64, 64 } } },
        .b = .{ .memref = .{ .dtype = .f32, .shape = &.{ 64, 64 } } },
        .c = .{ .memref = .{ .dtype = .f32, .shape = &.{ 64, 64 } } },
    });
    const row = b.blockId(.x).mul(8);
    const col = b.blockId(.y).mul(16);
    const td_a = a.a.ndDesc(&.{ 8, 16 }, .{});
    const td_b = a.b.ndDesc(&.{ 8, 16 }, .{});
    const td_c = a.c.ndDesc(&.{ 8, 16 }, .{});
    const va = td_a.load(.{ row, col }, .{ .l1_hint = .cached });
    const vb = td_b.load(.{ row, col }, .{ .l1_hint = .cached });
    td_c.store(va.add(vb).mul(2.0), .{ row, col }, .{ .l1_hint = .write_back });

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.create_nd_tdesc") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.load_nd") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.store_nd") != null);

    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

test "lane-level DPAS GEMM with scf.for verifies and round-trips" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "gemm_dpas");
    defer b.deinit();

    const a = try b.declareArgs(.{
        .a = .{ .memref = .{ .dtype = .f16, .shape = &.{ 64, 64 } } },
        .b = .{ .memref = .{ .dtype = .f16, .shape = &.{ 64, 64 } } },
        .c = .{ .memref = .{ .dtype = .f32, .shape = &.{ 64, 64 } } },
    });
    const row = b.blockId(.x).mul(8);
    const col = b.blockId(.y).mul(16);
    const td_a = a.a.ndDesc(&.{ 8, 16 }, .{});
    const td_b = a.b.ndDesc(&.{ 16, 16 }, .{});
    const td_c = a.c.ndDesc(&.{ 8, 16 }, .{});

    const zero = b.splat(&.{8}, .f32, 0.0);
    var loop = b.openFor(0, 64, 16, .{zero});
    {
        const va = td_a.load(.{ row, loop.iv }, .{});
        const vb = td_b.load(.{ loop.iv, col }, .{ .packed_ = true });
        const next = b.dpas(va, vb, loop.carried[0], .{});
        loop.yield(.{next});
    }
    td_c.store(loop.results[0], .{ row, col }, .{});

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "xegpu.dpas") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "packed") != null);

    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

test "subgroup layout distributed GEMM verifies and round-trips" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "gemm_sg");
    defer b.deinit();

    const a = try b.declareArgs(.{
        .a = .{ .memref = .{ .dtype = .f16, .shape = &.{ 64, 64 } } },
        .b = .{ .memref = .{ .dtype = .f16, .shape = &.{ 64, 64 } } },
        .c = .{ .memref = .{ .dtype = .f32, .shape = &.{ 64, 64 } } },
    });
    const lay_a: LayoutSpec = .{ .layout = .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 } } };
    const lay_b: LayoutSpec = .{ .layout = .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 2, 1 } } };
    const lay_c: LayoutSpec = .{ .layout = .{ .lane_layout = &.{ 1, 16 }, .lane_data = &.{ 1, 1 } } };

    const row = b.blockId(.x).mul(8);
    const col = b.blockId(.y).mul(16);
    const td_a = a.a.ndDesc(&.{ 8, 16 }, .{});
    const td_b = a.b.ndDesc(&.{ 16, 16 }, .{});
    const td_c = a.c.ndDesc(&.{ 8, 16 }, .{});

    const init_c = td_c.load(.{ row, col }, .{ .layout = lay_c });
    var loop = b.openFor(0, 64, 16, .{init_c});
    {
        const va = td_a.load(.{ row, loop.iv }, .{ .layout = lay_a });
        const vb = td_b.load(.{ loop.iv, col }, .{ .layout = lay_b });
        const next = b.dpas(va, vb, loop.carried[0], .{
            .layout_a = lay_a,
            .layout_b = lay_b,
            .layout_cd = lay_c,
        });
        loop.yield(.{next});
    }
    td_c.store(loop.results[0], .{ row, col }, .{ .layout = lay_c });

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "#xegpu.layout<") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "vector<8x16xf32>") != null);

    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

test "SLM mem_desc, fence, barriers, and gather/scatter verify" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "slm_and_gather");
    defer b.deinit();

    const a = try b.declareArgs(.{
        .x = .{ .memref = .{ .dtype = .f32, .shape = &.{1024} } },
        .y = .{ .memref = .{ .dtype = .f32, .shape = &.{1024} } },
    });
    const slm = b.allocSlm(.i8, &.{4096});
    const mdesc = slm.memDesc(&.{ 32, 32 }, .f32, .{});
    const tid = b.threadId(.x);
    const loaded = mdesc.loadMatrix(.{ 0, tid }, &.{}, .{});
    b.barrier();
    b.fence(.slm, .workgroup);
    mdesc.storeMatrix(loaded.add(1.0), .{ 0, tid }, .{});

    const offs = b.step(16);
    const mask = b.constantMask(&.{16}, &.{16});
    const g = b.gather(a.x, offs, mask, .{ .l1_hint = .cached });
    b.scatter(g.exp(), a.y, offs, mask, .{ .l1_hint = .write_back });

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

test "dynamic SLM via OpenOpts.shared_mem_bytes appends trailing AS 3 memref" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.openOpts(std.testing.allocator, ctx, "dyn_slm", .{ .shared_mem_bytes = 256 });
    defer b.deinit();

    const a = try b.declareArgs(.{
        .x = .{ .memref = .{ .dtype = .f32, .shape = &.{16} } },
        .y = .{ .memref = .{ .dtype = .f32, .shape = &.{16} } },
    });
    const mdesc = b.dynamicSlm().memDesc(&.{64}, .f32, .{});
    const tid = b.threadId(.x);
    mdesc.storeMatrix(b.memrefLoad(a.x, .{tid}), .{tid}, .{});
    b.barrier();
    b.memrefStore(mdesc.loadMatrix(.{tid}, &.{}, .{}), a.y, .{tid});

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "memref<256xi8, 3>") != null);

    const parsed = try mlir.Module.parse(ctx, ir);
    defer parsed.deinit();
    try std.testing.expect(parsed.operation().verify());
}

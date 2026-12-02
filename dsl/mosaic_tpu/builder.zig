//! ZML Mosaic TPU DSL — a Zig builder for Mosaic TPU IR (the `tpu` dialect).
//!
//! Args are memrefs (`!memref<S x dtype, mem_space>`) plus optional scalars,
//! iteration-index, and semaphore args. The dialect must be registered into
//! the MLIR context — see `mlir/dialects/mosaic_tpu`. The entire Mosaic stack is
//! backed by the Mosaic dialect in the pinned XLA repository.

const std = @import("std");

const affine = @import("mlir/dialects/affine");
const arith = @import("mlir/dialects/arith");
const cf = @import("mlir/dialects/cf");
const func = @import("mlir/dialects/func");
const math = @import("mlir/dialects/math");
const memref = @import("mlir/dialects/memref");
const scf = @import("mlir/dialects/scf");
const vector = @import("mlir/dialects/vector");
/// `vector`-dialect enums re-exported for convenience.
/// Used by `vectorReduction` / `multiReduction`.
pub const CombiningKind = vector.CombiningKind;
const common = @import("dsl/common/builder");
const mlir = @import("mlir");
const stdx = @import("stdx");
const mosaic_tpu = @import("mlir/dialects/mosaic_tpu");
/// `tpu`-dialect enums re-exported for convenience.
pub const MemorySpace = mosaic_tpu.MemorySpace;
pub const ReductionKind = mosaic_tpu.ReductionKind;
pub const ContractPrecision = mosaic_tpu.ContractPrecision;
pub const RoundingMode = mosaic_tpu.RoundingMode;
pub const DimensionSemantics = mosaic_tpu.DimensionSemantics;
pub const CoreType = mosaic_tpu.CoreType;
pub const PipelineMode = mosaic_tpu.PipelineMode;
pub const RevisitMode = mosaic_tpu.RevisitMode;

const dtypes = @import("dtype.zig");
pub const DType = dtypes.DType;
const isFloatDtype = dtypes.isFloatDtype;
const dtypeBitwidth = dtypes.dtypeBitwidth;
const intBitwidth = dtypes.intBitwidth;

pub const pipeline = @import("pipeline.zig");

// =============================================================================
// Value — a handle to an MLIR value inside the kernel body.
// =============================================================================

/// MLIR SSA value with an optional back-pointer to its `Builder` for fluent ops.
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

    /// Element type of a vector / memref value, or the value's own type if
    /// scalar.
    pub fn elemType(self: Value) *const mlir.Type {
        if (self.type_().isA(mlir.ShapedType)) |shaped| return shaped.elementType();
        return self.type_();
    }

    /// True when this value is a vector (rank ≥ 1).
    pub fn isVector(self: Value) bool {
        return self.type_().isA(mlir.VectorType) != null;
    }

    /// True when this value is a memref.
    pub fn isMemRef(self: Value) bool {
        return self.type_().isA(mlir.MemRefType) != null;
    }

    /// True when the value is shaped (vector / memref / tensor).
    pub fn isShaped(self: Value) bool {
        return self.type_().isA(mlir.ShapedType) != null;
    }

    /// Rank of this value. Scalars have rank 0.
    pub fn rank(self: Value) usize {
        if (self.type_().isA(mlir.ShapedType)) |shaped| return shaped.rank();
        return 0;
    }

    /// `i`-th dim size of a shaped value; traps on scalar.
    pub fn dim(self: Value, i: usize) i64 {
        return self.type_().isA(mlir.ShapedType).?.dimension(i);
    }

    /// Shape as a stack-allocated BoundedArray. Use `.constSlice()` for `[]const i64`.
    pub fn shape(self: Value) Shape {
        var out: Shape = .empty;
        if (self.type_().isA(mlir.ShapedType)) |shaped| {
            const r = shaped.rank();
            for (0..r) |i| out.appendAssumeCapacity(shaped.dimension(i));
        }
        return out;
    }

    /// True if the element type is a floating-point type (f16/bf16/f32/f64/fp8/…).
    pub fn isFloatElem(self: Value) bool {
        const et = self.elemType();
        inline for (comptime std.meta.fieldNames(mlir.FloatTypes)) |field_name| {
            if (et.isA(mlir.FloatType(@field(mlir.FloatTypes, field_name))) != null) return true;
        }
        return false;
    }

    /// True if the element type is an integer type.
    pub fn isIntElem(self: Value) bool {
        return self.elemType().isA(mlir.IntegerType) != null;
    }

    // -------- fluent arithmetic (int/float auto-dispatch from elem type) --------

    pub fn add(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.addf(l, r) else k.addi(l, r);
    }

    pub fn sub(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.subf(l, r) else k.subi(l, r);
    }

    pub fn mul(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.mulf(l, r) else k.muli(l, r);
    }

    pub fn div(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.divf(l, r) else k.divsi(l, r);
    }

    pub fn rem(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.remf(l, r) else k.remsi(l, r);
    }

    pub fn bitAnd(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.andi(l, r);
    }

    pub fn bitOr(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return k.ori(l, r);
    }

    pub fn minimum(self: Value, rhs: anytype) Value {
        return self.kern().minimum(self, rhs);
    }
    pub fn maximum(self: Value, rhs: anytype) Value {
        return self.kern().maximum(self, rhs);
    }

    // -------- fluent comparisons (int predicates default; float uses cmpf) --------

    pub fn lt(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.olt, l, r) else k.cmpi(.slt, l, r);
    }
    pub fn le(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.ole, l, r) else k.cmpi(.sle, l, r);
    }
    pub fn gt(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.ogt, l, r) else k.cmpi(.sgt, l, r);
    }
    pub fn ge(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.oge, l, r) else k.cmpi(.sge, l, r);
    }
    pub fn eq(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.oeq, l, r) else k.cmpi(.eq, l, r);
    }
    pub fn ne(self: Value, rhs: anytype) Value {
        const k = self.kern();
        const l, const r = k.coerce(self, rhs);
        return if (l.isFloatElem()) k.cmpf(.one, l, r) else k.cmpi(.ne, l, r);
    }

    // -------- casts --------

    /// Numeric cast preserving shape (vector or scalar). Auto-dispatches on
    /// source / destination float-vs-int.
    pub fn to(self: Value, dtype: DType) Value {
        return self.kern().cast(self, dtype);
    }

    /// `tpu.bitcast` — same-bitwidth element-type swap.
    pub fn bitCast(self: Value, dtype: DType) Value {
        return self.kern().bitCast(self, dtype);
    }

    /// `tpu.bitcast` with an explicit vector result shape (for bitwidth-changing bitcasts).
    pub fn bitCastShape(self: Value, result_shape: []const i64, dtype: DType) Value {
        return self.kern().bitCastShape(self, result_shape, dtype);
    }

    /// Absolute value (float→absf, int→absi).
    pub fn abs(self: Value) Value {
        return self.kern().abs(self);
    }

    /// Best-effort fold to an `i64` for `arith.constant` (and `addi`/`muli` of folded
    /// operands). Returns `null` for anything else; the caller decides what to do.
    /// TODO(raph): check if there is no better way
    pub fn asConstantInt(self: Value) ?i64 {
        if (self.inner.isA(mlir.OpResult) == null) return null;

        const op = self.inner.owner();
        const op_name = op.name();

        if (std.mem.eql(u8, op_name, "arith.constant")) {
            const attr = op.attributeByName("value") orelse return null;
            const iattr = attr.isA(mlir.IntegerAttribute) orelse return null;
            return iattr.value(i64);
        }

        if (std.mem.eql(u8, op_name, "arith.muli")) {
            const lhs: Value = .{ .inner = op.operand(0), .kernel = self.kernel };
            const rhs: Value = .{ .inner = op.operand(1), .kernel = self.kernel };
            const lv = lhs.asConstantInt();
            const rv = rhs.asConstantInt();
            if (lv) |l| if (rv) |r| return l *% r;
            // One side null, the other known: still folds if the known side is 0.
            if (lv) |l| if (l == 0) return 0;
            if (rv) |r| if (r == 0) return 0;
            return null;
        }

        if (std.mem.eql(u8, op_name, "arith.addi")) {
            const lhs: Value = .{ .inner = op.operand(0), .kernel = self.kernel };
            const rhs: Value = .{ .inner = op.operand(1), .kernel = self.kernel };
            const lv = lhs.asConstantInt() orelse return null;
            const rv = rhs.asConstantInt() orelse return null;
            return lv +% rv;
        }

        return null;
    }
};

// =============================================================================
// Arg spec — describes one function parameter.
// =============================================================================

/// Per-arg specification for building `func.func`'s signature.
pub const ArgSpec = struct {
    name: []const u8,
    kind: Kind,

    pub const Kind = union(enum) {
        /// Plain scalar — typically used for grid sizes / dynamic dims passed
        /// in by the runtime. `.{ .scalar = .i32 }`.
        scalar: DType,
        /// Loop / grid iteration index — `index` type with optional
        /// `tpu.dimension_semantics` annotation.
        /// `.{ .iter = .{ .semantics = .parallel } }`.
        iter: IterOpts,
        /// Memref (the bread-and-butter kernel arg). The arg is typed as
        /// `memref<shape x dtype, #tpu.memory_space<...>>`.
        /// `.{ .ref = .{ .shape = &.{128, 256}, .dtype = .bf16, .memory_space = .vmem } }`.
        ref: RefSpec,
        /// `memref<shape x !tpu.(dma_)semaphore, semaphore_mem>` — the
        /// scratch-array form Pallas uses for semaphore pools. Pallas
        /// classifies it as `.scratch`, so it never appears in
        /// `window_params` / `transform_N`.
        sem_array: SemArraySpec,
        /// `!tpu.semaphore` or `!tpu.dma_semaphore`.
        /// `.{ .sem = .regular }` / `.{ .sem = .dma }`.
        sem: SemKind,
    };

    pub const IterOpts = struct {
        semantics: ?DimensionSemantics = null,
    };

    pub const RefSpec = struct {
        shape: []const i64,
        dtype: DType,
        memory_space: MemorySpace = .vmem,
        /// Emit `{sc.persistent}` on this memref argument. Sparse-core Pallas
        /// kernels mark persistent HBM operands this way.
        persistent: bool = false,
        /// Block window. `null` ⇒ trivial window (block == operand shape);
        /// VMEM trivial windows auto-get `pipeline_mode = synchronous`.
        window: ?WindowSpec = null,
        /// Pallas role of this operand. Only `.input`/`.output` get a
        /// `window_params` entry and a `transform_N` stub.
        /// `.scalar_prefetch` refs become trailing args of every
        /// `transform_N` body (Pallas's index_map sees them).
        /// `.scratch` refs are not visible to transforms or window_params.
        role: Role = .input,
    };

    pub const Role = enum { input, output, scratch, scalar_prefetch };

    pub const WindowSpec = struct {
        /// `null` ⇒ use the operand's full shape (trivial window).
        /// Determines `window_bounds` and the `transform_N` arity.
        block_shape: ?[]const i64 = null,
        /// `#tpu.pipeline_mode<…>`. `null` ⇒ auto-`synchronous` for VMEM trivial windows, omitted otherwise.
        pipeline_mode: ?PipelineMode = null,
        /// `#tpu.revisit_mode<…>`. `null` ⇒ omit.
        revisit_mode: ?RevisitMode = null,
        /// `#tpu.element_window<[pad_low], [pad_high]>`. `null` ⇒ omit.
        element_window: ?ElementWindowSpec = null,
        /// What `transform_N` returns. `null` ⇒ all-zero `block_rank` i32s
        /// (matching a trivial index_map). One entry per result; length
        /// must match `block_shape.len` (or operand rank if `block_shape`
        /// is `null`).
        transform_returns: ?[]const TransformReturn = null,
    };

    /// One return slot of a `transform_N` body. Mirrors what
    /// `lower_jaxpr_to_transform_func` produces — typically a select of
    /// program-ids, scalar-prefetch loads, or constants. We only encode
    /// the most common forms; drop to a custom transform body for anything
    /// fancier.
    pub const TransformReturn = union(enum) {
        /// Return `arith.constant 0 : i32`.
        zero,
        /// Return the Nth program-id (`%argN`).
        program_id: usize,
    };

    pub const ElementWindowSpec = struct {
        pad_low: []const i64,
        pad_high: []const i64,
    };

    pub const SemKind = enum { regular, dma };

    pub const SemArraySpec = struct {
        shape: []const i64,
        kind: SemKind = .dma,
    };
};

pub const FinishError = error{ InvalidMlir, MlirUnexpected } || std.mem.Allocator.Error || std.Io.Writer.Error;

// =============================================================================
// Named-param structs.
// =============================================================================

pub const VectorLoadOpts = struct {
    /// Per-dim load stride. Pass `&.{}` for unit-strided.
    strides: []const i32 = &.{},
    /// Optional element-wise mask. Must be a `vector<...xi1>` matching the
    /// load result shape.
    mask: ?Value = null,
};

pub const VectorStoreOpts = struct {
    strides: []const i32 = &.{},
    mask: ?Value = null,
    /// If true emits `tpu.vector_store ... add = true` (atomic-add semantics
    /// where supported).
    add: bool = false,
};

pub const MatmulOpts = struct {
    transpose_lhs: bool = false,
    transpose_rhs: bool = false,
    transpose_lhs_hint: bool = false,
    precision: ?ContractPrecision = null,
    /// Optional `#tpu.dot_dimension_numbers<...>` attribute. When omitted the
    /// canonicalizer derives one. Build with `mosaic_tpu.dotDimensionNumbersAttr`.
    dimension_numbers: ?*const mlir.Attribute = null,
};

pub const MatmulPushRhsOpts = struct {
    staging_register: i32 = 0,
    transpose: bool = false,
};

pub const MatmulAccLhsOpts = struct {
    /// Staging register index to load RHS from before the matmul.
    /// Leave `null` to reuse the RHS already loaded in the MXU.
    load_staged_rhs: ?i32 = null,
};

/// MXU accumulator geometry used by `Builder.allocAcc`, matching JAX's
/// `tpu_info.TPUInfo` accumulator sizing (`lowering.py:alloc_accumulator`).
/// Defaults to TPU v7x (`TPU7x`: 2x 256x256 MXUs, 128 lanes, 8 sublanes,
/// 128 accumulator entries per MXU).
pub const AccConfig = struct {
    num_mxus: usize = 2,
    mxu_column_size: i64 = 256,
    num_lanes: i64 = 128,
    num_sublanes: i64 = 8,
    num_accumulators: i32 = 128,
};

/// Handle to an allocated MXU accumulator slice, matching JAX's `AccRef`
/// (`pltpu.ACC(mxu)` in `jax/_src/pallas/mosaic/lowering.py`).
pub const AccRef = struct {
    /// Offset in units of vregs from the start of the MXU's accumulator memory space.
    base_address: i32,
    shape: [2]i64,
    dtype: DType,
    mxu_id: i32,
};

pub const EnqueueIndirectDmaOpts = struct {
    /// Optional i32 sentinel value; offsets equal to this value are skipped.
    offset_filter: ?Value = null,
    /// If true, add source values to target values (scatter) instead of overwriting.
    add: bool = false,
};

pub const ReduceOpts = struct {
    /// Reduction dim. Defaults to 0.
    dim: i64 = 0,
};

pub const SortOpts = struct {
    descending: bool = false,
};

pub const SemSignalOpts = struct {
    device_id: ?Value = null,
    core_id: ?Value = null,
    subcore_id: ?Value = null,
};

pub const EnqueueDmaOpts = struct {
    source_semaphore: ?Value = null,
    device_id: ?Value = null,
    core_id: ?Value = null,
    subcore_id: ?Value = null,
    priority: i32 = 0,
    strict_ordering: bool = false,
};

pub const WaitDma2Opts = struct {
    device_id: ?Value = null,
    core_id: ?Value = null,
    strict_ordering: bool = false,
};

pub const ReciprocalOpts = struct {
    approx: bool = false,
    full_range: bool = false,
};

pub const RotateOpts = struct {
    amount: i32,
    dimension: i32,
    stride: ?i32 = null,
    stride_dimension: ?i32 = null,
};

pub const DynamicRotateOpts = struct {
    dimension: i32,
    stride: ?i32 = null,
    stride_dimension: ?i32 = null,
};

pub const LoadGatherOpts = struct {
    mask: ?Value = null,
};

pub const StoreScatterOpts = struct {
    mask: ?Value = null,
    add: bool = false,
};

pub const CompressStoreOpts = struct {
    /// Dimension along which enabled elements are stored consecutively.
    /// Defaults to the innermost dimension (`rank - 1`), matching JAX's `plsc.store_compressed`.
    compress_dim: ?i32 = null,
    add: bool = false,
};

pub const ExpandLoadOpts = struct {
    /// Dimension along which enabled elements are loaded consecutively.
    /// Defaults to the innermost dimension (`rank - 1`), matching JAX's `plsc.load_expanded`.
    expand_dim: ?i32 = null,
};

pub const AnnotateOpts = mosaic_tpu.AnnotateOpts;

pub const ScanCountResult = struct {
    /// Running duplicate occurrence counts (`i32` vector, matching `values` shape).
    counts: Value,
    /// Boolean mask indicating one unique occurrence per counted duplicate (`i1` vector).
    mask: Value,
};

pub const CastOpts = struct {
    /// Forwarded to `tpu.fptosi` / `tpu.fptoui` / etc.
    rounding: ?RoundingMode = null,
    /// If true, perform a same-bitwidth `tpu.bitcast` instead of a numeric cast.
    bitcast: bool = false,
};

pub const MinMaxOpts = struct {
    /// IEEE NaN-propagation toggle. Default is non-propagating (maxnumf/minnumf).
    propagate_nan: bool = false,
};

// =============================================================================
// Builder — the main DSL builder.
// =============================================================================

pub fn registerDialects(registry: *mlir.DialectRegistry) void {
    inline for (.{ func, mosaic_tpu, arith, scf, math, cf, memref, vector, affine }) |dialect| dialect.registerDialect(registry);
}

/// The main DSL builder. Create with `init`, populate the body with helpers,
/// then call `finish` to get the IR string.
pub const Builder = struct {
    allocator: std.mem.Allocator,
    arena: std.heap.ArenaAllocator,
    ctx: *mlir.Context,
    module: *mlir.Module,
    /// Name of the kernel — used when `declareArgs` creates the `func.func`.
    name: []const u8,
    /// `func.func` op for this kernel. `null` between `open` and the first
    /// `declareArgs` call; populated thereafter.
    func_op: ?*mlir.Operation,
    /// Entry block for the `func.func`. `null` between `open` and the first
    /// `declareArgs` call; populated thereafter.
    entry_block: ?*mlir.Block,
    block_stack: common.BlockStack = .{},
    /// Cached `arith.constant 0 : index` Value (and the block it lives
    /// in) so repeat no-index loads / stores share an SSA value. See
    /// `zeroIndex` for the lookup logic.
    zero_index: ?Value = null,
    zero_index_block: ?*mlir.Block = null,
    /// Snapshot of the kernel's ref-args saved at `declareArgsLowOpts`
    /// time. `finish` walks this list to emit `transform_N` stubs when
    /// `pallas_window_params=true`. Allocated in `arena`.
    ref_args: []RefArgSnapshot = &.{},
    /// SMEM scalar-prefetch ref types — appended to every `transform_N`
    /// body's argument list. Empty when no `.scalar_prefetch` refs were
    /// declared.
    prefetch_args: []const *const mlir.Type = &.{},
    /// Number of grid program-ids (i32) at the head of every `transform_N`
    /// body. Equals `Opts.dimension_semantics.len`.
    grid_dim_count: usize = 0,
    /// Whether to emit Pallas-style `transform_N` stubs at `finish` time.
    /// Set by `declareArgsLowOpts` from `Opts.pallas_window_params`.
    emit_transform_stubs: bool = false,
    /// Optional prefix for generated transform function names.
    transform_name_prefix: ?[]const u8 = null,
    /// Whether generated transform functions carry `{sc.is_transform_indices}`.
    sc_transform_indices: bool = false,
    /// MXU accumulator geometry for `allocAcc`.
    acc_config: AccConfig = .{},
    /// Per-MXU accumulator allocation cursor (in accumulator entries, each
    /// covering `num_sublanes x mxu_column_size`), matching JAX's
    /// `LoweringContext.accumulator_offsets`.
    accumulator_offsets: [MAX_MXUS]i32 = @splat(0),
    /// Saved `accumulator_offsets` stack across `openRegion`/`closeRegion`
    /// (mirrors JAX's `_run_scoped_lowering_rule`).
    accumulator_offset_stack: stdx.BoundedArray([MAX_MXUS]i32, 16) = .empty,

    pub const MAX_MXUS: usize = 8;

    /// Per-ref-arg snapshot for `finish`-time `transform_N` stub emission.
    /// `skipped` = ANY/HBM/SEMAPHORE memory space (empty window, no transform).
    pub const RefArgSnapshot = struct {
        block_rank: i64,
        skipped: bool,
        role: ArgSpec.Role,
        transform_returns: ?[]const ArgSpec.TransformReturn = null,
    };

    /// Snapshot of the SMEM scalar-prefetch ref types (after the program-ids)
    /// — repeated as trailing args of every `transform_N` body to mirror
    /// Pallas's `lower_jaxpr_to_transform_func`.
    pub const PrefetchSnapshot = struct {
        /// Pre-built MLIR memref types (cached pointers from declareArgs time).
        types: []const *const mlir.Type,
    };

    /// Builder-level options. `noinline` is a Zig keyword — write `.{ .@"noinline" = true }`.
    pub const Opts = struct {
        @"noinline": bool = false,
        /// `tpu.core_type` on the `func.func`. `null` skips the attr.
        core_type: ?CoreType = .tc,
        /// One entry per grid dim. Empty list emits an empty array attr
        /// (matching Pallas's `dimension_semantics = []`) when
        /// `emit_dimension_semantics_attr` is true.
        dimension_semantics: []const DimensionSemantics = &.{},
        /// Emit `dimension_semantics = [...]`. Set to `false` for SparseCore
        /// kernels calling `coreId()` / `subcoreId()`, whose MLIR verifiers
        /// forbid a `dimension_semantics` attribute on the enclosing function.
        emit_dimension_semantics_attr: bool = true,
        /// Number of leading scalar-prefetch operands.
        scalar_prefetch: i64 = 0,
        /// Number of trailing scratch refs (memrefs holding kernel-local
        /// scratch state).
        scratch_operands: i64 = 0,
        /// Pallas's `iteration_bounds = array<i64: …>` — the grid shape
        /// (one entry per `dimension_semantics`). `null` omits the attr.
        iteration_bounds: ?[]const i64 = null,
        /// Emit `scalar_prefetch = N : i64`. Sparse-core kernels with no
        /// scalar prefetches omit the zero-valued attr.
        emit_scalar_prefetch_attr: bool = true,
        /// When `true`, auto-emit `window_params = [...]` and trailing
        /// `transform_N` stub funcs at `finish` time. Per-arg behavior
        /// matches `lowering.py:1014–1131`: ANY/HBM/SEMAPHORE refs get
        /// an empty `{}` and no transform; VMEM trivial windows
        /// auto-force `pipeline_mode = synchronous`. Override per-arg
        /// via `RefSpec.window`.
        pallas_window_params: bool = false,
        /// Include HBM refs in Pallas-style `window_params`. Tensor-core
        /// Pallas lowering skips HBM; sparse-core lowering includes it.
        window_hbm_refs: bool = false,
        /// Optional prefix for generated transform function names.
        transform_name_prefix: ?[]const u8 = null,
        /// Add `{sc.is_transform_indices}` to generated transform stubs.
        sc_transform_indices: bool = false,
        /// MXU accumulator geometry for `allocAcc`. Defaults to TPU v7x.
        acc_config: AccConfig = .{},
    };

    /// Create a sub-module containing a single public `func.func` of the
    /// given name, signature, and result types.
    pub fn init(
        allocator: std.mem.Allocator,
        ctx: *mlir.Context,
        name: []const u8,
        args: []const ArgSpec,
        result_types: []const *const mlir.Type,
    ) !Builder {
        return initOpts(allocator, ctx, name, args, result_types, .{});
    }

    pub fn initOpts(
        allocator: std.mem.Allocator,
        ctx: *mlir.Context,
        name: []const u8,
        args: []const ArgSpec,
        result_types: []const *const mlir.Type,
        opts: Opts,
    ) !Builder {
        var b = try open(allocator, ctx, name);
        errdefer b.deinit();
        try b.declareArgsLowOpts(args, result_types, opts);
        return b;
    }

    /// Create an empty `Builder` with no `func.func` yet.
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

    /// Declare the kernel's args from a named-field struct literal and
    /// return a `NamedArgs(Spec)`.
    pub fn declareArgs(self: *Builder, spec: anytype) !common.NamedArgs(@TypeOf(spec), Value) {
        return self.declareArgsOpts(spec, &.{}, .{});
    }

    pub fn declareArgsOpts(
        self: *Builder,
        spec: anytype,
        result_types: []const *const mlir.Type,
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
                    .scalar => .{ .scalar = inner },
                    .iter => .{ .iter = .{
                        .semantics = if (@hasField(@TypeOf(inner), "semantics")) inner.semantics else null,
                    } },
                    .ref => .{ .ref = .{
                        .shape = inner.shape,
                        .dtype = inner.dtype,
                        .memory_space = if (@hasField(@TypeOf(inner), "memory_space")) inner.memory_space else .vmem,
                        .persistent = if (@hasField(@TypeOf(inner), "persistent")) inner.persistent else false,
                        .window = if (@hasField(@TypeOf(inner), "window")) inner.window else null,
                        .role = if (@hasField(@TypeOf(inner), "role")) inner.role else .input,
                    } },
                    .sem_array => .{ .sem_array = .{
                        .shape = inner.shape,
                        .kind = if (@hasField(@TypeOf(inner), "kind")) inner.kind else .dma,
                    } },
                    .sem => .{ .sem = inner },
                };
            };
            arg_specs[i] = .{ .name = field_name, .kind = kind };
        }

        try self.declareArgsLowOpts(&arg_specs, result_types, opts);

        var named: common.NamedArgs(Spec, Value) = undefined;
        inline for (field_names, 0..) |field_name, i| {
            @field(named, field_name) = self.arg(i);
        }
        return named;
    }

    fn declareArgsLowOpts(
        self: *Builder,
        args: []const ArgSpec,
        result_types: []const *const mlir.Type,
        opts: Opts,
    ) !void {
        std.debug.assert(self.entry_block == null);
        self.acc_config = opts.acc_config;
        const ctx = self.ctx;
        const unknown_loc: *const mlir.Location = .unknown(ctx);
        const scratch = self.arena.allocator();

        const arg_types = try scratch.alloc(*const mlir.Type, args.len);
        const arg_locs = try scratch.alloc(*const mlir.Location, args.len);
        for (args, 0..) |a, i| {
            arg_types[i] = switch (a.kind) {
                .scalar => |dt| dt.toMlir(ctx),
                .iter => .index(ctx),
                .ref => |r| .memRef(
                    r.dtype.toMlir(ctx),
                    r.shape,
                    null,
                    r.memory_space.attribute(ctx),
                ),
                .sem => |s| switch (s) {
                    .regular => mosaic_tpu.semaphoreType(ctx),
                    .dma => mosaic_tpu.dmaSemaphoreType(ctx),
                },
                .sem_array => |sa| .memRef(
                    switch (sa.kind) {
                        .regular => mosaic_tpu.semaphoreType(ctx),
                        .dma => mosaic_tpu.dmaSemaphoreType(ctx),
                    },
                    sa.shape,
                    null,
                    MemorySpace.semaphore_mem.attribute(ctx),
                ),
            };
            arg_locs[i] = unknown_loc.named(ctx, a.name);
        }

        const entry = mlir.Block.init(arg_types, arg_locs);

        // Build per-arg attribute dicts.
        const arg_attrs = try scratch.alloc(*const mlir.Attribute, args.len);
        var any_arg_attr = false;
        for (args, 0..) |a, i| {
            const empty_dict: *const mlir.Attribute = .dict(ctx, &.{});
            switch (a.kind) {
                .iter => |io| {
                    if (io.semantics) |sem| {
                        arg_attrs[i] = .dict(ctx, &.{
                            mosaic_tpu.dimensionSemanticsNamedAttr(ctx, sem),
                        });
                        any_arg_attr = true;
                    } else {
                        arg_attrs[i] = empty_dict;
                    }
                },
                .ref => |r| {
                    if (r.persistent) {
                        arg_attrs[i] = .dict(ctx, &.{
                            .named(ctx, "sc.persistent", .unit(ctx)),
                        });
                        any_arg_attr = true;
                    } else {
                        arg_attrs[i] = empty_dict;
                    }
                },
                else => arg_attrs[i] = empty_dict,
            }
        }

        // Kernel-level func.func attributes. MLIR sorts attrs alphabetically on print.
        var extra_attrs: stdx.BoundedArray(mlir.NamedAttribute, 12) = .empty;
        if (opts.emit_dimension_semantics_attr) {
            const dim_sem_buf = try scratch.alloc(*const mlir.Attribute, opts.dimension_semantics.len);
            for (opts.dimension_semantics, 0..) |s, i| dim_sem_buf[i] = s.attribute(ctx);
            extra_attrs.appendAssumeCapacity(.named(ctx, "dimension_semantics", .array(ctx, dim_sem_buf)));
        }
        if (opts.iteration_bounds) |bounds| {
            extra_attrs.appendAssumeCapacity(.named(ctx, "iteration_bounds", .denseArray(ctx, .i64, bounds)));
        }
        if (opts.emit_scalar_prefetch_attr) {
            extra_attrs.appendAssumeCapacity(.named(ctx, "scalar_prefetch", .int(ctx, .i64, opts.scalar_prefetch)));
        }
        extra_attrs.appendAssumeCapacity(.named(ctx, "scratch_operands", .int(ctx, .i64, opts.scratch_operands)));
        if (opts.core_type) |ct| {
            extra_attrs.appendAssumeCapacity(mosaic_tpu.coreTypeNamedAttr(ctx, ct));
        }

        // Snapshot the ref args for `finish`-time stub emission. Only
        // `.input` / `.output` refs participate in `window_params` and
        // `transform_N` — `.scalar_prefetch` and `.scratch` are ignored
        // (they're tracked separately for transform-arg expansion).
        const arena_alloc = self.arena.allocator();
        var ref_args_buf: std.ArrayList(RefArgSnapshot) = .empty;
        var prefetch_types_buf: std.ArrayList(*const mlir.Type) = .empty;
        for (args, 0..) |a, i| switch (a.kind) {
            .ref => |r| {
                if (r.role == .input or r.role == .output) {
                    const block_shape = if (r.window) |w|
                        (w.block_shape orelse r.shape)
                    else
                        r.shape;
                    const skipped = isSkippedWindowSpace(r.memory_space) and !(opts.window_hbm_refs and r.memory_space == .hbm);
                    try ref_args_buf.append(arena_alloc, .{
                        .block_rank = @intCast(block_shape.len),
                        .skipped = skipped,
                        .role = r.role,
                        .transform_returns = if (r.window) |w| w.transform_returns else null,
                    });
                } else if (r.role == .scalar_prefetch) {
                    try prefetch_types_buf.append(arena_alloc, arg_types[i]);
                }
            },
            else => {},
        };
        self.ref_args = try arena_alloc.dupe(RefArgSnapshot, ref_args_buf.items);
        self.prefetch_args = try arena_alloc.dupe(*const mlir.Type, prefetch_types_buf.items);
        self.grid_dim_count = opts.dimension_semantics.len;
        self.emit_transform_stubs = opts.pallas_window_params;
        self.transform_name_prefix = opts.transform_name_prefix;
        self.sc_transform_indices = opts.sc_transform_indices;

        // window_params: one entry per `.input` / `.output` ref.
        //   ANY/HBM/SEMAPHORE → empty dict, no transform_N.
        //   Otherwise → {transform_indices, window_bounds, [pipeline_mode], [revisit_mode], [window_kind]}.
        //   VMEM trivial-window → auto-force pipeline_mode = synchronous.
        if (opts.pallas_window_params) {
            var idx: usize = 0;
            const wp_buf = try scratch.alloc(*const mlir.Attribute, self.ref_args.len);
            for (args) |a| switch (a.kind) {
                .ref => |r| {
                    if (r.role != .input and r.role != .output) continue;
                    if (isSkippedWindowSpace(r.memory_space) and !(opts.window_hbm_refs and r.memory_space == .hbm)) {
                        wp_buf[idx] = .dict(ctx, &.{});
                        idx += 1;
                        continue;
                    }

                    const w = r.window orelse ArgSpec.WindowSpec{};
                    const block_shape = w.block_shape orelse r.shape;
                    // `bm.has_trivial_window()` in pallas — block_shape ==
                    // operand_shape AND the index_map is the identity
                    // (returns all zeros).
                    const has_trivial_index_map = if (w.transform_returns) |trs| blk: {
                        for (trs) |tr| {
                            if (tr != .zero) break :blk false;
                        }
                        break :blk true;
                    } else true;
                    const trivial = std.mem.eql(i64, block_shape, r.shape) and has_trivial_index_map;

                    const resolved_pipeline: ?PipelineMode =
                        w.pipeline_mode orelse blk: {
                            // VMEM + trivial window ⇒ Buffered(1) ⇒ synchronous.
                            if (r.memory_space == .vmem and trivial) break :blk .synchronous;
                            break :blk null;
                        };

                    const sym_name = if (opts.transform_name_prefix) |prefix|
                        try std.fmt.allocPrint(scratch, "{s}_transform_{d}", .{ prefix, idx })
                    else
                        try std.fmt.allocPrint(scratch, "transform_{d}", .{idx});

                    var inner: stdx.BoundedArray(mlir.NamedAttribute, 5) = .empty;
                    if (resolved_pipeline) |pm| {
                        inner.appendAssumeCapacity(.named(ctx, "pipeline_mode", pm.attribute(ctx)));
                    }
                    if (w.revisit_mode) |rm| {
                        inner.appendAssumeCapacity(.named(ctx, "revisit_mode", rm.attribute(ctx)));
                    }
                    inner.appendAssumeCapacity(.named(ctx, "transform_indices", .flatSymbolRef(ctx, sym_name)));
                    inner.appendAssumeCapacity(.named(ctx, "window_bounds", .denseArray(ctx, .i64, block_shape)));
                    if (w.element_window) |ew| {
                        inner.appendAssumeCapacity(.named(ctx, "window_kind", mosaic_tpu.elementWindowAttr(ctx, ew.pad_low, ew.pad_high)));
                    }
                    wp_buf[idx] = .dict(ctx, inner.constSlice());
                    idx += 1;
                },
                else => {},
            };
            extra_attrs.appendAssumeCapacity(.named(ctx, "window_params", .array(ctx, wp_buf)));
        }

        const func_op = func.func(ctx, .{
            .name = self.name,
            .args = arg_types,
            .args_attributes = if (any_arg_attr) arg_attrs else null,
            .results = result_types,
            .block = entry,
            .location = unknown_loc,
            .no_inline = opts.@"noinline",
            // Body is empty at declare time — verify only at `finish`.
            .verify = false,
            .extra_attributes = extra_attrs.constSlice(),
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

    /// The i-th entry block argument.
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

    /// Unpack a slice of `Value`s into an arena-allocated slice of raw MLIR
    /// value pointers.
    fn innerSlice(self: *Builder, values: []const Value) []const *const mlir.Value {
        const out = self.arena.allocator().alloc(*const mlir.Value, values.len) catch @panic("Builder.innerSlice OOM");
        for (values, 0..) |v, i| out[i] = v.inner;
        return out;
    }

    /// Emit `op` into the current block and return its first result as a Value.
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

    // ==================== type helpers ====================

    pub fn scalarTy(self: *const Builder, dtype: DType) *const mlir.Type {
        return dtype.toMlir(self.ctx);
    }

    pub fn vectorTy(self: *const Builder, shape: []const i64, dtype: DType) *const mlir.Type {
        return .vector(shape, dtype.toMlir(self.ctx));
    }

    pub fn memRefTy(self: *const Builder, shape: []const i64, dtype: DType, memory_space: MemorySpace) *const mlir.Type {
        return .memRef(dtype.toMlir(self.ctx), shape, null, memory_space.attribute(self.ctx));
    }

    fn mlirElemToDType(self: *const Builder, elem: *const mlir.Type) DType {
        return dtypes.mlirElemToDType(self.ctx, elem);
    }

    /// Replace `src`'s element type with `out_dtype`, preserving rank/shape.
    fn swapElem(self: *const Builder, src: Value, out_dtype: DType) *const mlir.Type {
        const out_elem = out_dtype.toMlir(self.ctx);
        if (src.isVector()) return .vector(src.shape().constSlice(), out_elem);
        if (src.isMemRef()) {
            const mr = src.type_().isA(mlir.MemRefType).?;
            return .memRef(out_elem, src.shape().constSlice(), null, mr.memorySpace());
        }
        return out_elem;
    }

    // ==================== constants ====================

    fn emitInt(self: *Builder, dtype: DType, value: i64) Value {
        return self.emit(arith.constant_int(self.ctx, value, dtype.toMlir(self.ctx), self.loc()));
    }

    fn emitFloat(self: *Builder, dtype: DType, value: f64) Value {
        return switch (dtype) {
            .f16 => self.emit(arith.constant_float(self.ctx, value, .f16, self.loc())),
            .bf16 => self.emit(arith.constant_float(self.ctx, value, .bf16, self.loc())),
            .f32 => self.emit(arith.constant_float(self.ctx, value, .f32, self.loc())),
            .f64 => self.emit(arith.constant_float(self.ctx, value, .f64, self.loc())),
            // fp8 has no direct arith.constant; emit f32 then truncf.
            else => self.arithTruncf(self.emitFloat(.f32, value), dtype),
        };
    }

    /// Constant `index`-typed value (for memref / loop bounds).
    pub fn constIndex(self: *Builder, value: i64) Value {
        return self.emit(arith.constant_index(self.ctx, value, self.loc()));
    }

    /// `openFor`'s default lower bound, an `index` constant.
    fn indexBound(self: *Builder, value: anytype) Value {
        return self.constIndex(intBits(value, 64, "index"));
    }

    /// Lift a Zig scalar (or pass-through Value) to a DSL constant.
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

    /// Build an arith.constant of the given MLIR element type from a Zig
    /// numeric. Used for matching the type of an existing reference value.
    fn constMatching(self: *Builder, value: anytype, elem: *const mlir.Type) Value {
        if (elem.eql(.index(self.ctx))) return self.constIndex(intBits(value, 64, "index"));
        return self.constant(self.mlirElemToDType(elem), value);
    }

    fn liftMatching(self: *Builder, value: anytype, ref_elem: *const mlir.Type) Value {
        const T = @TypeOf(value);
        if (T == Value) return value;
        return switch (@typeInfo(T)) {
            .comptime_int, .comptime_float => self.constMatching(value, ref_elem),
            else => self.lift(value),
        };
    }

    /// Splat a scalar to a vector. Zig scalars take the dense-splat fast path
    /// (`arith.constant dense<v>`); a `Value` falls back to `vector.broadcast`.
    pub fn splat(self: *Builder, value: anytype, shape: []const i64, dtype: DType) Value {
        const T = @TypeOf(value);
        const ty = mlir.Type.vector(shape, dtype.toMlir(self.ctx));
        if (T == Value) return self.emit(vector.broadcast(self.ctx, value.inner, ty, self.loc()));
        if (isFloatDtype(dtype)) {
            const v_f64: f64 = switch (@typeInfo(T)) {
                .comptime_int, .int => @floatFromInt(value),
                .comptime_float, .float => @floatCast(value),
                else => @compileError("Builder.splat: unsupported scalar " ++ @typeName(T)),
            };
            return self.emit(arith.constant_dense_splat_f(self.ctx, v_f64, ty, self.loc()));
        }
        const v_i64: i64 = switch (@typeInfo(T)) {
            .comptime_int => @intCast(value),
            .int => |info| if (info.signedness == .signed) @intCast(value) else @bitCast(@as(u64, @intCast(value))),
            .comptime_float, .float => @intFromFloat(value),
            else => @compileError("Builder.splat: unsupported scalar " ++ @typeName(T)),
        };
        return self.emit(arith.constant_dense_splat_i(self.ctx, v_i64, ty, self.loc()));
    }

    /// Zero-valued vector of `shape x dtype`.
    pub fn zeros(self: *Builder, shape: []const i64, dtype: DType) Value {
        return self.splat(@as(i64, 0), shape, dtype);
    }

    pub fn ones(self: *Builder, shape: []const i64, dtype: DType) Value {
        return self.splat(@as(i64, 1), shape, dtype);
    }

    pub fn full(self: *Builder, shape: []const i64, value: anytype, dtype: DType) Value {
        return self.splat(value, shape, dtype);
    }

    /// Lift scalars and broadcast scalar → vector to match the other operand.
    pub fn coerce(self: *Builder, a: anytype, b: anytype) struct { Value, Value } {
        const a_ref: ?*const mlir.Type = if (@TypeOf(b) == Value) b.elemType() else null;
        const b_ref: ?*const mlir.Type = if (@TypeOf(a) == Value) a.elemType() else null;
        var av = if (a_ref) |t| self.liftMatching(a, t) else self.lift(a);
        var bv = if (b_ref) |t| self.liftMatching(b, t) else self.lift(b);

        // integer-width promotion (int family only).
        if (av.isIntElem() and bv.isIntElem()) {
            const a_dt = self.mlirElemToDType(av.elemType());
            const b_dt = self.mlirElemToDType(bv.elemType());
            const aw = intBitwidth(a_dt);
            const bw = intBitwidth(b_dt);
            if (aw < bw) av = av.to(b_dt);
            if (bw < aw) bv = bv.to(a_dt);
        }

        // scalar↔vector splat.
        if (av.isVector() and !bv.isVector()) {
            const dt = self.mlirElemToDType(av.elemType());
            bv = self.splat(bv, av.shape().constSlice(), dt);
        }
        if (!av.isVector() and bv.isVector()) {
            const dt = self.mlirElemToDType(bv.elemType());
            av = self.splat(av, bv.shape().constSlice(), dt);
        }

        return .{ av, bv };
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
    pub fn divsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.divsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn divui(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.divui(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    /// Mirrors `jax.numpy.floor_divide` (`jax/_src/numpy/ufuncs.py:2487`):
    /// truncating `divsi` plus the sign-correcting expansion
    ///   `q - 1 if (sign(a) != sign(b) and rem != 0) else q`.
    /// `lhs` must be a vector of i32. `rhs` is `anytype` — passing a
    /// scalar comptime int produces the dense<...> splat Pallas emits.
    /// JAX's MLIR canonicalizer does not fold the expansion away even
    /// when one operand is a constant, so this helper is needed for
    /// IR-equivalent floor-div with `pallas_call`.
    pub fn divFloor(self: *Builder, lhs: Value, rhs: anytype) Value {
        const shape = lhs.shape().constSlice();
        const rhs_v: Value = if (@TypeOf(rhs) == Value) rhs else self.splat(rhs, shape, .i32);
        const zero_v = self.zeros(shape, .i32);
        const one_v = self.ones(shape, .i32);
        const q = self.divsi(lhs, rhs_v);
        const sign_a = self.subi(
            self.extui(self.cmpi(.sgt, lhs, zero_v), .i32),
            self.extui(self.cmpi(.slt, lhs, zero_v), .i32),
        );
        const sign_b = self.subi(
            self.extui(self.cmpi(.sgt, rhs_v, zero_v), .i32),
            self.extui(self.cmpi(.slt, rhs_v, zero_v), .i32),
        );
        const sign_diff = self.cmpi(.ne, sign_a, sign_b);
        const rem_nz = self.cmpi(.ne, self.remsi(lhs, rhs_v), zero_v);
        const cond = self.andi(sign_diff, rem_nz);
        return self.select(cond, self.subi(q, one_v), q);
    }

    pub fn remsi(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.remsi(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn remui(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.remui(self.ctx, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn remf(self: *Builder, lhs: Value, rhs: Value) Value {
        return self.emit(arith.remf(self.ctx, lhs.inner, rhs.inner, self.loc()));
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
    pub fn cmpi(self: *Builder, predicate: arith.CmpIPredicate, lhs: Value, rhs: Value) Value {
        return self.emit(arith.cmpi(self.ctx, predicate, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn cmpf(self: *Builder, predicate: arith.CmpFPredicate, lhs: Value, rhs: Value) Value {
        return self.emit(arith.cmpf(self.ctx, predicate, lhs.inner, rhs.inner, self.loc()));
    }
    pub fn select(self: *Builder, cond: Value, t: Value, f: Value) Value {
        return self.emit(arith.select(self.ctx, cond.inner, t.inner, f.inner, self.loc()));
    }
    pub fn where(self: *Builder, condition: Value, x: Value, y: Value) Value {
        const xv, const yv = self.coerce(x, y);
        const c = if (condition.isVector() == xv.isVector()) condition else blk: {
            // Splat a scalar predicate to match a vector x/y.
            if (xv.isVector()) {
                break :blk self.splat(condition, xv.shape().constSlice(), .i1);
            }
            break :blk condition;
        };
        return self.select(c, xv, yv);
    }

    /// Elementwise max with auto-broadcast scalar→vector. Use `maxOpts`
    /// for NaN-propagation control.
    pub fn maximum(self: *Builder, a: anytype, b: anytype) Value {
        return self.maximumOpts(a, b, .{});
    }
    pub fn maximumOpts(self: *Builder, a: anytype, b: anytype, opts: MinMaxOpts) Value {
        const l, const r = self.coerce(a, b);
        if (l.isFloatElem()) {
            return if (opts.propagate_nan) self.maximumf(l, r) else self.maxnumf(l, r);
        }
        return self.maxsi(l, r);
    }
    pub fn minimum(self: *Builder, a: anytype, b: anytype) Value {
        return self.minimumOpts(a, b, .{});
    }
    pub fn minimumOpts(self: *Builder, a: anytype, b: anytype, opts: MinMaxOpts) Value {
        const l, const r = self.coerce(a, b);
        if (l.isFloatElem()) {
            return if (opts.propagate_nan) self.minimumf(l, r) else self.minnumf(l, r);
        }
        return self.minsi(l, r);
    }

    // ==================== arith casts ====================

    pub fn extsi(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.extsi(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn extui(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.extui(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn arithExtf(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.extf(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn trunci(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.trunci(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn arithTruncf(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.truncf(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn arithSitofp(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.sitofp(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn arithUitofp(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.uitofp(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn arithFptosi(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.fptosi(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn arithFptoui(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.fptoui(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn arithBitcast(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(arith.bitcast(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }

    /// `arith.index_cast` — cast between integer and `index` types.
    pub fn indexCast(self: *Builder, src: Value, target: *const mlir.Type) Value {
        return self.emit(arith.index_cast(self.ctx, src.inner, target, self.loc()));
    }

    /// Cast a scalar integer (i32 / i64 / …) to the `index` type. Common
    /// pattern for using i32 program-ids and scalar-prefetch values as
    /// memref offsets.
    pub fn toIndex(self: *Builder, src: Value) Value {
        return self.indexCast(src, .index(self.ctx));
    }

    // ==================== TPU casts ====================

    /// `tpu.bitcast` — same-bitwidth element-type swap. Shape preserved.
    pub fn bitCast(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(mosaic_tpu.bitcast(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }

    /// `tpu.bitcast` with an explicit vector result shape.
    /// Matches OpenXLA `BitcastOp::verify()`: when element bitwidth changes, requires
    /// `rank >= 2` and changes only the second-minor dimension (`dim(rank - 2)`),
    /// preserving `src.dim(rank - 2) * in_bw == result_shape[rank - 2] * out_bw`.
    pub fn bitCastShape(self: *Builder, src: Value, result_shape: []const i64, dt: DType) Value {
        std.debug.assert(src.isVector() and src.rank() >= 1);
        const src_bw = dtypeBitwidth(self.mlirElemToDType(src.elemType()));
        const dst_bw = dtypeBitwidth(dt);
        const r = src.rank();
        if (src_bw == dst_bw) {
            std.debug.assert(std.mem.eql(i64, src.shape().constSlice(), result_shape));
        } else {
            std.debug.assert(r >= 2 and result_shape.len == r);
            for (0..r) |i| {
                if (i == r - 2) {
                    std.debug.assert(src.dim(i) * @as(i64, @intCast(src_bw)) == result_shape[i] * @as(i64, @intCast(dst_bw)));
                } else {
                    std.debug.assert(src.dim(i) == result_shape[i]);
                }
            }
        }
        return self.emit(mosaic_tpu.bitcast(self.ctx, src.inner, self.vectorTy(result_shape, dt), self.loc()));
    }
    pub fn extf(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(mosaic_tpu.extf(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn truncf(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(mosaic_tpu.truncf(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn sitofp(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(mosaic_tpu.sitofp(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn uitofp(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(mosaic_tpu.uitofp(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn fptosi(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(mosaic_tpu.fptosi(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }
    pub fn fptoui(self: *Builder, src: Value, dt: DType) Value {
        return self.emit(mosaic_tpu.fptoui(self.ctx, src.inner, self.swapElem(src, dt), self.loc()));
    }

    /// Numeric cast with auto-dispatch. Routes through `arith.*` ops for the
    /// common float / int conversions (which don't carry a rounding-mode
    /// attribute). The `tpu.*` cast variants (`tpuTruncf`, `tpuFptosi`, …)
    /// are exposed separately for callers that need rounding-mode control —
    /// pass `opts.rounding` to opt in.
    pub fn cast(self: *Builder, src: Value, dt: DType) Value {
        return self.castOpts(src, dt, .{});
    }
    pub fn castOpts(self: *Builder, src: Value, dt: DType, opts: CastOpts) Value {
        if (opts.bitcast) return self.bitCast(src, dt);
        const cur_elem = src.elemType();
        const tgt_elem = dt.toMlir(self.ctx);
        if (cur_elem.eql(tgt_elem)) return src;
        const cur_dtype = self.mlirElemToDType(cur_elem);
        const cur_is_float = src.isFloatElem();
        const tgt_is_float = isFloatDtype(dt);
        if (cur_is_float and tgt_is_float) {
            const cur_bw = dtypeBitwidth(cur_dtype);
            const tgt_bw = dtypeBitwidth(dt);
            if (tgt_bw > cur_bw) return self.arithExtf(src, dt);
            return self.arithTruncf(src, dt);
        }
        if (cur_is_float and !tgt_is_float) return self.arithFptosi(src, dt);
        if (!cur_is_float and tgt_is_float) {
            if (cur_dtype == .i1) return self.arithUitofp(src, dt);
            return self.arithSitofp(src, dt);
        }
        const cur_bw = dtypeBitwidth(cur_dtype);
        const tgt_bw = dtypeBitwidth(dt);
        if (tgt_bw > cur_bw) return self.extsi(src, dt);
        if (tgt_bw < cur_bw) return self.trunci(src, dt);
        return self.arithBitcast(src, dt);
    }

    // ==================== math dialect ====================

    pub fn exp(self: *Builder, x: Value) Value {
        return self.emit(math.exp(self.ctx, x.inner, self.loc()));
    }
    /// `exp2(x)` → `exp(x * ln(2))`. Matches Pallas's TPU lowering rule
    /// (`jax/_src/pallas/mosaic/lowering.py:_exp2_lowering_rule`), which
    /// expands `lax.exp2_p` into the same `x * ln2` pattern in forward-compat
    /// mode. Materializes as an `arith.constant` (matching x's element type)
    /// + `arith.mulf x, ln2` + `math.exp`. For the raw `math.exp2` op
    /// (post-2025-07-26 cloud TPUs), use `mathExp2`.
    pub fn exp2(self: *Builder, x: Value) Value {
        const ln2 = self.constant(self.mlirElemToDType(x.elemType()), @as(f64, 0.6931471805599453));
        const ln2_bc = if (x.isShaped()) self.broadcastTo(ln2, x.shape().constSlice()) else ln2;
        return self.exp(self.mulf(x, ln2_bc));
    }
    pub fn mathExp2(self: *Builder, x: Value) Value {
        return self.emit(math.exp2(self.ctx, x.inner, self.loc()));
    }
    pub fn log(self: *Builder, x: Value) Value {
        return self.emit(math.log(self.ctx, x.inner, self.loc()));
    }
    pub fn log1p(self: *Builder, x: Value) Value {
        return self.emit(math.log1p(self.ctx, x.inner, self.loc()));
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

    // ==================== TPU memory: vector_load / vector_store / scalar load/store ====================

    /// Build the result vector type for a full-shape `tpu.vector_load` from
    /// the input ref's shape + element type.
    fn refVectorType(self: *Builder, ref: Value) *const mlir.Type {
        _ = self;
        const mr = ref.type_().isA(mlir.MemRefType) orelse @panic("Builder.refVectorType: not a memref");
        var s: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..mr.rank()) |i| s.appendAssumeCapacity(mr.dimension(i));
        return .vector(s.constSlice(), mr.elementType());
    }

    /// Full-shape `vector.load`. Use `tpuVectorLoad` for sublane stride / masking.
    pub fn refLoad(self: *Builder, ref: Value) Value {
        const result_ty = self.refVectorType(ref);
        const idx_inner = self.indicesOrZero(ref, &.{});
        return self.emit(vector.load(self.ctx, ref.inner, idx_inner, result_ty, .{}, self.loc()));
    }

    /// `vector.load(ref, indices)` — explicit `index`-typed offsets.
    pub fn vectorLoadAt(self: *Builder, ref: Value, indices: []const Value) Value {
        const result_ty = self.refVectorType(ref);
        const idx_inner = self.indicesOrZero(ref, indices);
        return self.emit(vector.load(self.ctx, ref.inner, idx_inner, result_ty, .{}, self.loc()));
    }

    /// `tpu.vector_load` — sublane stride + optional element-wise mask.
    pub fn tpuVectorLoad(self: *Builder, ref: Value, indices: []const Value, opts: VectorLoadOpts) Value {
        const ctx = self.ctx;
        const result_ty = self.refVectorType(ref);
        const idx_inner = self.indicesOrZero(ref, indices);
        const mask_inner: ?*const mlir.Value = if (opts.mask) |m| m.inner else null;
        return self.emit(mosaic_tpu.vector_load(ctx, ref.inner, idx_inner, result_ty, .{ .strides = opts.strides, .mask = mask_inner }, self.loc()));
    }

    /// `tpu.vector_load` with an explicit result vector shape.
    pub fn tpuVectorLoadShape(self: *Builder, ref: Value, indices: []const Value, shape: []const i64, opts: VectorLoadOpts) Value {
        const ctx = self.ctx;
        const result_ty = mlir.Type.vector(shape, ref.elemType());
        const idx_inner = self.indicesOrZero(ref, indices);
        const mask_inner: ?*const mlir.Value = if (opts.mask) |m| m.inner else null;
        return self.emit(mosaic_tpu.vector_load(ctx, ref.inner, idx_inner, result_ty, .{ .strides = opts.strides, .mask = mask_inner }, self.loc()));
    }

    /// `tpu.vector_store(value, ref)` — full-shape vector store.
    pub fn refStore(self: *Builder, ref: Value, value: Value) void {
        self.refStoreOpts(ref, value, &.{}, .{});
    }

    pub fn vectorStoreAt(self: *Builder, ref: Value, value: Value, indices: []const Value) void {
        self.refStoreOpts(ref, value, indices, .{});
    }

    pub fn refStoreOpts(self: *Builder, ref: Value, value: Value, indices: []const Value, opts: VectorStoreOpts) void {
        const idx_inner = self.indicesOrZero(ref, indices);
        const mask_inner: ?*const mlir.Value = if (opts.mask) |m| m.inner else null;
        _ = mosaic_tpu.vector_store(self.ctx, value.inner, ref.inner, idx_inner, .{ .strides = opts.strides, .add = opts.add, .mask = mask_inner }, self.loc()).appendTo(self.currentBlock());
    }

    /// `memref.load` — scalar load. Indices must be `index`-typed.
    pub fn scalarLoad(self: *Builder, ref: Value, indices: []const Value) Value {
        const idx_inner = self.indicesOrZero(ref, indices);
        return self.emit(memref.load(self.ctx, ref.inner, idx_inner, .{}, self.loc()));
    }

    /// `memref.store` — scalar store.
    pub fn scalarStore(self: *Builder, ref: Value, value: Value, indices: []const Value) void {
        const idx_inner = self.indicesOrZero(ref, indices);
        _ = memref.store(self.ctx, value.inner, ref.inner, idx_inner, .{}, self.loc()).appendTo(self.currentBlock());
    }

    /// Returns a `*const mlir.Value` slice of length `ref.rank()`, padding with
    /// a cached `arith.constant 0 : index` when `indices` is empty.
    fn indicesOrZero(self: *Builder, ref: Value, indices: []const Value) []const *const mlir.Value {
        const r = ref.rank();
        if (indices.len == r) return self.innerSlice(indices);
        std.debug.assert(indices.len == 0);
        const zero = self.zeroIndex();
        const out = self.arena.allocator().alloc(*const mlir.Value, r) catch @panic("Builder.indicesOrZero OOM");
        for (out) |*p| p.* = zero.inner;
        return out;
    }

    /// Return a cached `arith.constant 0 : index` Value, lazily emitting
    /// it the first time it's needed. The cache is invalidated whenever
    /// the insertion block changes — `index` constants are scoped to the
    /// block they're emitted in.
    fn zeroIndex(self: *Builder) Value {
        const block = self.currentBlock();
        if (self.zero_index) |z| {
            if (self.zero_index_block == block) return z;
        }
        const z = self.constIndex(0);
        self.zero_index = z;
        self.zero_index_block = block;
        return z;
    }

    /// `tpu.strided_load` — multi-dim strided load. Result shape is derived
    /// from `ref.shape / strides` (per-dim ceil divide).
    pub fn stridedLoad(self: *Builder, ref: Value, indices: []const Value, strides: []const i32) Value {
        const mr = ref.type_().isA(mlir.MemRefType) orelse @panic("stridedLoad: not a memref");
        var s: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..mr.rank()) |i| {
            const stride: i64 = if (i < strides.len) strides[i] else 1;
            const dim = mr.dimension(i);
            s.appendAssumeCapacity(@divTrunc(dim + stride - 1, stride));
        }
        const result_ty = mlir.Type.vector(s.constSlice(), mr.elementType());
        return self.emit(mosaic_tpu.strided_load(self.ctx, ref.inner, self.innerSlice(indices), strides, result_ty, self.loc()));
    }

    /// `tpu.strided_load` with an explicit result shape — when you know the
    /// load shape doesn't match the simple `ref.shape / strides` form (e.g.
    /// inner-dim crop).
    pub fn stridedLoadShape(self: *Builder, ref: Value, indices: []const Value, strides: []const i32, result_shape: []const i64) Value {
        const mr = ref.type_().isA(mlir.MemRefType) orelse @panic("stridedLoadShape: not a memref");
        const result_ty = mlir.Type.vector(result_shape, mr.elementType());
        return self.emit(mosaic_tpu.strided_load(self.ctx, ref.inner, self.innerSlice(indices), strides, result_ty, self.loc()));
    }

    /// `tpu.strided_store` — multi-dim strided store.
    pub fn stridedStore(self: *Builder, ref: Value, value: Value, indices: []const Value, strides: []const i32) void {
        _ = mosaic_tpu.strided_store(self.ctx, value.inner, ref.inner, self.innerSlice(indices), strides, self.loc()).appendTo(self.currentBlock());
    }

    /// `tpu.vector_load_idx` — SparseCore indirect gather from a VMEM memref
    /// (`plsc.load_gather` in JAX). Pass one `i32` index vector per dimension of `ref`.
    pub fn loadGather(self: *Builder, ref: Value, indices: []const Value, opts: LoadGatherOpts) Value {
        const mr = ref.type_().isA(mlir.MemRefType) orelse @panic("Builder.loadGather: not a memref");
        std.debug.assert(indices.len == mr.rank() and indices.len > 0);
        const first_idx = indices[0];
        std.debug.assert(first_idx.isVector());
        for (indices[1..]) |idx| std.debug.assert(idx.type_().eql(first_idx.type_()));
        const result_ty = mlir.Type.vector(first_idx.shape().constSlice(), mr.elementType());
        const mask_inner: ?*const mlir.Value = if (opts.mask) |m| m.inner else null;
        return self.emit(mosaic_tpu.vector_load_idx(
            self.ctx,
            ref.inner,
            self.innerSlice(indices),
            result_ty,
            .{ .mask = mask_inner },
            self.loc(),
        ));
    }

    /// `tpu.vector_store_idx` — SparseCore indirect scatter to a VMEM memref
    /// (`plsc.store_scatter` / `plsc.addupdate_scatter` in JAX).
    pub fn storeScatter(self: *Builder, ref: Value, indices: []const Value, value: Value, opts: StoreScatterOpts) void {
        const mr = ref.type_().isA(mlir.MemRefType) orelse @panic("Builder.storeScatter: not a memref");
        std.debug.assert(indices.len == mr.rank() and indices.len > 0);
        const mask_inner: ?*const mlir.Value = if (opts.mask) |m| m.inner else null;
        _ = mosaic_tpu.vector_store_idx(
            self.ctx,
            value.inner,
            ref.inner,
            self.innerSlice(indices),
            .{ .mask = mask_inner, .add = opts.add },
            self.loc(),
        ).appendTo(self.currentBlock());
    }

    /// `tpu.vector_store_idx` with `add = true` — mirrors JAX's `plsc.addupdate_scatter`.
    pub fn addUpdateScatter(self: *Builder, ref: Value, indices: []const Value, value: Value, mask: ?Value) void {
        self.storeScatter(ref, indices, value, .{ .mask = mask, .add = true });
    }

    /// `tpu.vector_compress_store` — SparseCore masked compressed store
    /// (`plsc.store_compressed` in JAX). Pass `&.{}` for `indices` to start at zero.
    pub fn storeCompressed(
        self: *Builder,
        ref: Value,
        value: Value,
        indices: []const Value,
        mask: Value,
        opts: CompressStoreOpts,
    ) void {
        std.debug.assert(ref.isMemRef() and value.isVector() and mask.isVector());
        const idx_inner = self.indicesOrZero(ref, indices);
        const compress_dim: i32 = opts.compress_dim orelse @as(i32, @intCast(value.rank())) - 1;
        _ = mosaic_tpu.vector_compress_store(
            self.ctx,
            value.inner,
            ref.inner,
            idx_inner,
            mask.inner,
            .{ .compress_dim = compress_dim, .add = opts.add },
            self.loc(),
        ).appendTo(self.currentBlock());
    }

    /// `tpu.vector_compress_store` with `add = true` — mirrors JAX's `plsc.addupdate_compressed`.
    pub fn addUpdateCompressed(
        self: *Builder,
        ref: Value,
        value: Value,
        indices: []const Value,
        mask: Value,
        opts: CompressStoreOpts,
    ) void {
        var o = opts;
        o.add = true;
        self.storeCompressed(ref, value, indices, mask, o);
    }

    /// `tpu.vector_expand_load` — SparseCore masked expanded load
    /// (`plsc.load_expanded` in JAX). Pass `&.{}` for `indices` to start at zero.
    pub fn loadExpanded(
        self: *Builder,
        ref: Value,
        indices: []const Value,
        mask: Value,
        opts: ExpandLoadOpts,
    ) Value {
        const mr = ref.type_().isA(mlir.MemRefType) orelse @panic("Builder.loadExpanded: not a memref");
        std.debug.assert(mask.isVector());
        const idx_inner = self.indicesOrZero(ref, indices);
        const expand_dim: i32 = opts.expand_dim orelse @as(i32, @intCast(mask.rank())) - 1;
        const result_ty = mlir.Type.vector(mask.shape().constSlice(), mr.elementType());
        return self.emit(mosaic_tpu.vector_expand_load(
            self.ctx,
            ref.inner,
            idx_inner,
            mask.inner,
            expand_dim,
            result_ty,
            self.loc(),
        ));
    }

    // ==================== TPU compute: matmul / iota / reciprocal ====================

    /// `tpu.matmul(lhs, rhs, acc)`. Result type is taken from `acc`. Use
    /// `matmulOpts` to set transposes / precision / dimension_numbers.
    pub fn matmul(self: *Builder, lhs: Value, rhs: Value, acc: Value) Value {
        return self.matmulOpts(lhs, rhs, acc, .{});
    }

    pub fn matmulOpts(self: *Builder, lhs: Value, rhs: Value, acc: Value, opts: MatmulOpts) Value {
        return self.emit(mosaic_tpu.matmul(
            self.ctx,
            lhs.inner,
            rhs.inner,
            acc.inner,
            acc.type_(),
            .{
                .transpose_lhs = opts.transpose_lhs,
                .transpose_rhs = opts.transpose_rhs,
                .transpose_lhs_hint = opts.transpose_lhs_hint,
                .precision = opts.precision,
                .dimension_numbers = opts.dimension_numbers,
            },
            self.loc(),
        ));
    }

    /// Allocate an MXU accumulator slice on `mxu_id`, matching JAX's
    /// `pltpu.ACC(mxu)` + `LoweringContext.alloc_accumulator`.
    /// Accumulator allocations made inside `openRegion`/`closeRegion` are
    /// automatically reclaimed on `closeRegion`.
    pub fn allocAcc(self: *Builder, shape: [2]i64, dtype: DType, mxu_id: i32) AccRef {
        const cfg = self.acc_config;
        std.debug.assert(dtype == .f32 or dtype == .i32);
        std.debug.assert(cfg.num_accumulators > 0);
        std.debug.assert(mxu_id >= 0 and @as(usize, @intCast(mxu_id)) < cfg.num_mxus and cfg.num_mxus <= MAX_MXUS);
        std.debug.assert(shape[1] == cfg.mxu_column_size);
        std.debug.assert(shape[0] > 0 and @rem(shape[0], cfg.num_sublanes) == 0);
        std.debug.assert(@rem(cfg.mxu_column_size, cfg.num_lanes) == 0);

        const idx: usize = @intCast(mxu_id);
        const base_entry = self.accumulator_offsets[idx];
        const num_entries: i32 = @intCast(@divExact(shape[0], cfg.num_sublanes));
        if (base_entry + num_entries > cfg.num_accumulators) {
            std.debug.panic(
                "Builder.allocAcc: accumulator space overflow on MXU {d} for shape [{d}, {d}] (offset {d}, need {d}, capacity {d})",
                .{ mxu_id, shape[0], shape[1], base_entry, num_entries, cfg.num_accumulators },
            );
        }
        self.accumulator_offsets[idx] += num_entries;
        const vregs_per_entry: i32 = @intCast(@divExact(cfg.mxu_column_size, cfg.num_lanes));
        return .{
            .base_address = base_entry * vregs_per_entry,
            .shape = shape,
            .dtype = dtype,
            .mxu_id = mxu_id,
        };
    }

    /// `tpu.matmul_push_rhs` — stage an RHS tile into `opts.staging_register` on `mxu_index`.
    /// Matches JAX's `pltpu.matmul_push_rhs`.
    pub fn matmulPushRhs(self: *Builder, rhs: Value, mxu_index: i32, opts: MatmulPushRhsOpts) void {
        std.debug.assert(rhs.isVector() and rhs.rank() >= 1);
        _ = mosaic_tpu.matmul_push_rhs(
            self.ctx,
            rhs.inner,
            mxu_index,
            .{ .staging_register = opts.staging_register, .transpose = opts.transpose },
            self.loc(),
        ).appendTo(self.currentBlock());
    }

    /// `tpu.matmul_acc_lhs` — multiply `lhs` against the active (or staged) RHS on
    /// `acc.mxu_id` and accumulate into `acc`. Matches JAX's `pltpu.matmul_acc_lhs`.
    pub fn matmulAccLhs(self: *Builder, acc: AccRef, lhs: Value, opts: MatmulAccLhsOpts) void {
        std.debug.assert(lhs.isVector() and lhs.rank() == 2);
        std.debug.assert(lhs.dim(0) == acc.shape[0]);
        _ = mosaic_tpu.matmul_acc_lhs(
            self.ctx,
            acc.base_address,
            lhs.inner,
            acc.mxu_id,
            .{ .load_staged_rhs = opts.load_staged_rhs },
            self.loc(),
        ).appendTo(self.currentBlock());
    }

    /// `tpu.matmul_pop` — dequeue and zero `acc` from `acc.mxu_id`.
    /// Matches JAX's `pltpu.matmul_pop`.
    pub fn matmulPop(self: *Builder, acc: AccRef) Value {
        return self.emit(mosaic_tpu.matmul_pop(
            self.ctx,
            acc.base_address,
            acc.mxu_id,
            self.vectorTy(&acc.shape, acc.dtype),
            self.loc(),
        ));
    }

    /// `tpu.matmul_lhs_fifo` — multiply `lhs` on `mxu_index` and push to the result FIFO.
    /// Matches JAX's `pltpu.matmul_lhs_fifo`.
    pub fn matmulLhsFifo(self: *Builder, lhs: Value, mxu_index: i32, opts: MatmulAccLhsOpts) void {
        std.debug.assert(lhs.isVector() and lhs.rank() >= 1);
        _ = mosaic_tpu.matmul_lhs_fifo(
            self.ctx,
            lhs.inner,
            mxu_index,
            .{ .load_staged_rhs = opts.load_staged_rhs },
            self.loc(),
        ).appendTo(self.currentBlock());
    }

    /// `tpu.matmul_pop_fifo` — pop a 2D result vector from the MXU result FIFO.
    /// Matches JAX's `pltpu.matmul_pop_fifo`.
    pub fn matmulPopFifo(self: *Builder, shape: [2]i64, dtype: DType, mxu_index: i32) Value {
        std.debug.assert(dtype == .f32 or dtype == .i32);
        return self.emit(mosaic_tpu.matmul_pop_fifo(
            self.ctx,
            mxu_index,
            self.vectorTy(&shape, dtype),
            self.loc(),
        ));
    }

    /// `tpu.pack_elementwise` — pack `sources` elementwise into `packed_dtype`,
    /// returning a signless integer vector of the same shape and element bitwidth
    /// as `sources`. Matches JAX's `pltpu.pack_elementwise` (`f32 -> bf16` and
    /// integer -> narrower integer).
    pub fn packElementwise(self: *Builder, sources: []const Value, packed_dtype: DType) Value {
        std.debug.assert(sources.len > 0);
        const first = sources[0];
        std.debug.assert(first.isVector() and first.rank() >= 1);
        const src_dtype = self.mlirElemToDType(first.elemType());
        for (sources[1..]) |s| {
            std.debug.assert(s.type_().eql(first.type_()));
        }
        const valid_pair = (src_dtype == .f32 and packed_dtype == .bf16) or
            (!isFloatDtype(src_dtype) and !isFloatDtype(packed_dtype));
        std.debug.assert(valid_pair);
        const src_bw = dtypeBitwidth(src_dtype);
        const packed_bw = dtypeBitwidth(packed_dtype);
        std.debug.assert(src_bw > packed_bw and src_bw % packed_bw == 0);
        const packing_factor = src_bw / packed_bw;
        std.debug.assert(sources.len == packing_factor);

        const out_dtype = dtypes.signlessIntForBitwidth(src_bw);
        const out_ty = self.vectorTy(first.shape().constSlice(), out_dtype);
        return self.emit(mosaic_tpu.pack_elementwise(
            self.ctx,
            self.innerSlice(sources),
            packed_dtype.toMlir(self.ctx),
            out_ty,
            self.loc(),
        ));
    }

    /// `tpu.unpack_elementwise` — extract element `index` of `packed_dtype` from
    /// an elementwise-packed signless integer vector `source` into `unpacked_dtype`.
    /// Matches JAX's `pltpu.unpack_elementwise`.
    pub fn unpackElementwise(self: *Builder, source: Value, index: i32, packed_dtype: DType, unpacked_dtype: DType) Value {
        std.debug.assert(source.isVector() and source.rank() >= 1);
        const src_dtype = self.mlirElemToDType(source.elemType());
        std.debug.assert(!isFloatDtype(src_dtype));
        const src_bw = dtypeBitwidth(src_dtype);
        const unpacked_bw = dtypeBitwidth(unpacked_dtype);
        const packed_bw = dtypeBitwidth(packed_dtype);
        std.debug.assert(src_bw == unpacked_bw);
        const valid_pair = (unpacked_dtype == .f32 and packed_dtype == .bf16) or
            (!isFloatDtype(unpacked_dtype) and !isFloatDtype(packed_dtype));
        std.debug.assert(valid_pair);
        std.debug.assert(unpacked_bw > packed_bw and unpacked_bw % packed_bw == 0);
        const packing_factor: i32 = @intCast(unpacked_bw / packed_bw);
        std.debug.assert(index >= 0 and index < packing_factor);

        const out_ty = self.vectorTy(source.shape().constSlice(), unpacked_dtype);
        return self.emit(mosaic_tpu.unpack_elementwise(
            self.ctx,
            source.inner,
            packed_dtype.toMlir(self.ctx),
            index,
            out_ty,
            self.loc(),
        ));
    }

    /// `tpu.iota` over the given shape / dimensions. Pass `null` for
    /// `dimensions` to use the default.
    pub fn iota(self: *Builder, shape: []const i64, dtype: DType, dimensions: ?[]const i32) Value {
        const ty = mlir.Type.vector(shape, dtype.toMlir(self.ctx));
        return self.emit(mosaic_tpu.iota(self.ctx, ty, .{ .dimensions = dimensions }, self.loc()));
    }

    /// 1-D `arange(0, n)`. TPU layout pass requires rank ≥ 2 with the lane dim
    /// trailing, so this emits a `<1xN>` `tpu.iota` then `shape_cast` to `<N>`.
    pub fn arange(self: *Builder, n: i64, dtype: DType) Value {
        const elem = dtype.toMlir(self.ctx);
        const ty_2d = .vector(&.{ 1, n }, elem);
        const iota_2d = self.emit(mosaic_tpu.iota(self.ctx, ty_2d, .{ .dimensions = &.{1} }, self.loc()));
        return self.shapeCast(iota_2d, &.{n});
    }

    /// `tpu.reciprocal(x)` with default options.
    pub fn reciprocal(self: *Builder, x: Value) Value {
        return self.reciprocalOpts(x, .{});
    }

    pub fn reciprocalOpts(self: *Builder, x: Value, opts: ReciprocalOpts) Value {
        return self.emit(mosaic_tpu.reciprocal(self.ctx, x.inner, .{
            .approx = opts.approx,
            .full_range = opts.full_range,
        }, self.loc()));
    }

    // ==================== Vector dialect helpers ====================
    //
    // The `tpu.*` shape ops (`reshape`, `transpose`,
    // `broadcastInSublanes`) are Mosaic-specific layout-aware variants.

    /// `vector.broadcast` to `shape`. For Zig scalar literals prefer `splat` (dense-splat fast path).
    pub fn broadcastTo(self: *Builder, src: Value, shape: []const i64) Value {
        const ty = mlir.Type.vector(shape, src.elemType());
        return self.emit(vector.broadcast(self.ctx, src.inner, ty, self.loc()));
    }

    /// `vector.shape_cast` — reshape preserving total lanes. `reshape` emits `tpu.reshape` instead.
    pub fn shapeCast(self: *Builder, src: Value, new_shape: []const i64) Value {
        const ty = mlir.Type.vector(new_shape, src.elemType());
        return self.emit(vector.shape_cast(self.ctx, src.inner, ty, self.loc()));
    }

    /// `vector.extract` — extract a scalar (or lower-rank vector) at a
    /// static position. Result shape = `src.shape[position.len..]`.
    pub fn vectorExtract(self: *Builder, src: Value, position: []const i64) Value {
        const sh = src.shape();
        var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (position.len..sh.len) |i| out.appendAssumeCapacity(sh.get(i));
        const ty: *const mlir.Type = if (out.len == 0)
            src.elemType()
        else
            .vector(out.constSlice(), src.elemType());
        return self.emit(vector.extract(self.ctx, src.inner, position, &.{}, ty, self.loc()));
    }

    /// `vector.extract_strided_slice` — statically slice a vector.
    pub fn vectorExtractStridedSlice(self: *Builder, src: Value, offsets: []const i64, sizes: []const i64, strides: []const i64) Value {
        const ty = mlir.Type.vector(sizes, src.elemType());
        return self.emit(vector.extract_strided_slice(self.ctx, src.inner, .{
            .offsets = offsets,
            .sizes = sizes,
            .strides = strides,
        }, ty, self.loc()));
    }

    /// `vector.reduction <kind>` — reduce a 1-D vector to a scalar.
    /// Emits the bare upstream op; on real TPU the layout pass may reject
    /// 1-D vectors, so prefer `reduceToScalar` for kernel-level reductions.
    pub fn vectorReductionFlat(self: *Builder, kind: CombiningKind, src: Value) Value {
        return self.emit(vector.reduction(self.ctx, kind, src.inner, src.elemType(), .{}, self.loc()));
    }

    /// 1-D vector → scalar. TPU vectors are 2-D, so this adds a leading
    /// singleton before reducing: shape_cast<N>→<1xN>, multi_reduction[1]→<1>, extract[0].
    /// `acc` is the reduction identity (e.g. `k.zeros(&.{1}, .f32)` for sum).
    pub fn reduceToScalar(self: *Builder, kind: CombiningKind, src: Value, acc: Value) Value {
        std.debug.assert(src.rank() == 1);
        const n = src.shape().get(0);
        const src_2d = self.shapeCast(src, &.{ 1, n });
        const reduced = self.multiReduction(kind, src_2d, acc, &.{1});
        return self.vectorExtract(reduced, &.{0});
    }

    /// `vector.multi_reduction <kind>` — reduce a multi-D vector along
    /// the given axes with an explicit accumulator. Result rank =
    /// `src.rank - axes.len`.
    pub fn multiReduction(
        self: *Builder,
        kind: CombiningKind,
        src: Value,
        acc: Value,
        axes: []const i64,
    ) Value {
        const sh = src.shape();
        var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        outer: for (0..sh.len) |i| {
            for (axes) |a| if (a == @as(i64, @intCast(i))) continue :outer;
            out.appendAssumeCapacity(sh.get(i));
        }
        const ty: *const mlir.Type = if (out.len == 0)
            src.elemType()
        else
            .vector(out.constSlice(), src.elemType());
        return self.emit(vector.multi_reduction(self.ctx, kind, src.inner, acc.inner, axes, ty, self.loc()));
    }

    /// `vector.load` with an explicit result shape — for `ref[i, j, :, k:k+BLOCK]`-style sliced loads.
    pub fn vectorLoadShape(self: *Builder, ref: Value, indices: []const Value, shape: []const i64) Value {
        const idx_inner = self.indicesOrZero(ref, indices);
        const ty = mlir.Type.vector(shape, ref.elemType());
        return self.emit(vector.load(self.ctx, ref.inner, idx_inner, ty, .{}, self.loc()));
    }

    // ==================== TPU shape ====================

    pub fn reshape(self: *Builder, src: Value, new_shape: []const i64) Value {
        const ty = mlir.Type.vector(new_shape, src.elemType());
        return self.emit(mosaic_tpu.reshape(self.ctx, src.inner, ty, self.loc()));
    }

    pub fn repeat(self: *Builder, src: Value, dimension: i32, times: i32) Value {
        const in_shape = src.shape();
        var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..in_shape.len) |i| {
            const d = in_shape.get(i);
            out.appendAssumeCapacity(if (i == @as(usize, @intCast(dimension))) d * times else d);
        }
        if (times == 1) return src;
        const ty = mlir.Type.vector(out.constSlice(), src.elemType());
        const sources = self.arena.allocator().alloc(*const mlir.Value, @intCast(times)) catch @panic("OOM");
        @memset(sources, src.inner);
        return self.emit(mosaic_tpu.concatenate(self.ctx, sources, dimension, ty, self.loc()));
    }

    pub fn concatenate(self: *Builder, sources: []const Value, dimension: i32) Value {
        std.debug.assert(sources.len > 0);
        const ax: usize = @intCast(dimension);
        var sum: i64 = 0;
        for (sources) |s| sum += s.dim(ax);
        const head = sources[0].shape();
        var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..head.len) |i| out.appendAssumeCapacity(if (i == ax) sum else head.get(i));
        const ty = mlir.Type.vector(out.constSlice(), sources[0].elemType());
        return self.emit(mosaic_tpu.concatenate(self.ctx, self.innerSlice(sources), dimension, ty, self.loc()));
    }

    pub fn transpose(self: *Builder, src: Value, permutation: []const i64) Value {
        const in_shape = src.shape();
        std.debug.assert(permutation.len == in_shape.len);
        var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (permutation) |p| out.appendAssumeCapacity(in_shape.get(@intCast(p)));
        const ty = mlir.Type.vector(out.constSlice(), src.elemType());
        return self.emit(mosaic_tpu.transpose(self.ctx, src.inner, permutation, ty, self.loc()));
    }

    pub fn broadcastInSublanes(self: *Builder, src: Value, lane: i32) Value {
        // Result shape = src shape (the op replicates within sublanes).
        return self.emit(mosaic_tpu.broadcast_in_sublanes(self.ctx, src.inner, lane, src.type_(), self.loc()));
    }

    pub fn rotate(self: *Builder, value: Value, opts: RotateOpts) Value {
        const amount = self.constant(.i32, opts.amount);
        return self.emit(mosaic_tpu.dynamic_rotate(self.ctx, value.inner, amount.inner, .{
            .dimension = opts.dimension,
            .stride = opts.stride,
            .stride_dimension = opts.stride_dimension,
        }, self.loc()));
    }

    /// `tpu.dynamic_rotate` with a runtime (or static) `i32` shift amount
    /// (mirrors dynamic `pltpu.roll`).
    pub fn dynamicRotate(self: *Builder, value: Value, amount: anytype, opts: DynamicRotateOpts) Value {
        const amt = if (@TypeOf(amount) == Value) amount else self.constant(.i32, amount);
        return self.emit(mosaic_tpu.dynamic_rotate(self.ctx, value.inner, amt.inner, .{
            .dimension = opts.dimension,
            .stride = opts.stride,
            .stride_dimension = opts.stride_dimension,
        }, self.loc()));
    }

    /// `tpu.dynamic_gather` — gather elements from `source` along `dimensions`
    /// indexed by `indices` (for a single dimension, equivalent to `jnp.take_along_axis`).
    pub fn dynamicGather(self: *Builder, source: Value, indices: Value, dimensions: []const i32) Value {
        std.debug.assert(source.isVector() and indices.isVector());
        const result_ty = mlir.Type.vector(indices.shape().constSlice(), source.elemType());
        return self.emit(mosaic_tpu.dynamic_gather(self.ctx, source.inner, indices.inner, dimensions, result_ty, self.loc()));
    }

    // ==================== TPU reductions / scan / sort ====================

    /// `tpu.all_reduce(input, dim, kind)` over a single dim.
    pub fn allReduce(self: *Builder, input: Value, kind: ReductionKind, dim: i64) Value {
        const in_shape = input.shape();
        var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..in_shape.len) |i| out.appendAssumeCapacity(if (i == @as(usize, @intCast(dim))) 1 else in_shape.get(i));
        const ty = mlir.Type.vector(out.constSlice(), input.elemType());
        return self.emit(mosaic_tpu.all_reduce(self.ctx, input.inner, dim, kind, ty, self.loc()));
    }

    /// SparseCore mask population count (`plsc.all_reduce_population_count` in JAX):
    /// reduces a 1D `i1` mask vector to `vector<(N / reduce_factor) x i32>` with `kind = .sum`.
    pub fn allReducePopCount(self: *Builder, mask: Value, reduce_factor: i64) Value {
        return self.maskAllReduce(mask, reduce_factor, .sum);
    }

    /// SparseCore mask find-first-set (`plsc.all_reduce_ffs` in JAX):
    /// reduces a 1D `i1` mask vector to `vector<(N / reduce_factor) x i32>` with `kind = .find_first_set`.
    pub fn allReduceFfs(self: *Builder, mask: Value, reduce_factor: i64) Value {
        return self.maskAllReduce(mask, reduce_factor, .find_first_set);
    }

    fn maskAllReduce(self: *Builder, mask: Value, reduce_factor: i64, kind: ReductionKind) Value {
        std.debug.assert(mask.isVector() and mask.rank() == 1);
        std.debug.assert(self.mlirElemToDType(mask.elemType()) == .i1);
        std.debug.assert(reduce_factor >= 1 and @rem(mask.dim(0), reduce_factor) == 0);
        const out_ty = self.vectorTy(&.{@divExact(mask.dim(0), reduce_factor)}, .i32);
        return self.emit(mosaic_tpu.all_reduce(self.ctx, mask.inner, 0, kind, out_ty, self.loc()));
    }

    /// `tpu.reduce_index(input, kind, axis)` — drop axis, replace with
    /// `index`-valued indices (integer).
    pub fn reduceIndex(self: *Builder, input: Value, kind: ReductionKind, axis: i32) Value {
        const in_shape = input.shape();
        var out: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (in_shape.constSlice(), 0..) |d, i| {
            if (@as(i32, @intCast(i)) != axis) out.appendAssumeCapacity(d);
        }
        const ty = mlir.Type.vector(out.constSlice(), .int(self.ctx, .i32));
        return self.emit(mosaic_tpu.reduce_index(self.ctx, input.inner, axis, kind, ty, self.loc()));
    }

    /// Scan the last dimension; a mask must be rank one with that dimension
    /// as its length. The result has the same shape as the input.
    pub fn scan(self: *Builder, input: Value, kind: ReductionKind, mask: ?Value) Value {
        const m_inner: ?*const mlir.Value = if (mask) |m| m.inner else null;
        return self.emit(mosaic_tpu.scan(self.ctx, input.inner, kind, input.type_(), .{ .mask = m_inner }, self.loc()));
    }

    /// `tpu.scan_count` — SparseCore running duplicate occurrence count
    /// (`plsc.scan_count` in JAX). If `mask` is `null`, all elements are counted.
    /// Returns `.{ .counts, .mask }` (matching JAX's `(counts, mask)` order).
    pub fn scanCount(self: *Builder, values: Value, mask: ?Value) ScanCountResult {
        std.debug.assert(values.isVector() and values.rank() >= 1);
        const shape = values.shape();
        const in_mask = mask orelse self.splat(@as(i64, 1), shape.constSlice(), .i1);
        const mask_ty = self.vectorTy(shape.constSlice(), .i1);
        const counts_ty = self.vectorTy(shape.constSlice(), .i32);
        const res = self.emitMulti(
            mosaic_tpu.scan_count(self.ctx, in_mask.inner, values.inner, mask_ty, counts_ty, self.loc()),
            2,
        );
        return .{ .counts = res[1], .mask = res[0] };
    }

    /// `tpu.sort(keys, values, mask?)` — returns (output_mask, sorted_keys, sorted_values).
    pub fn sort(self: *Builder, keys: Value, values: Value, mask: ?Value, opts: SortOpts) [3]Value {
        const m_inner: ?*const mlir.Value = if (mask) |m| m.inner else null;
        const out_mask_ty = if (mask) |m| m.type_() else blk: {
            // Default: vector<keys.shape x i1>.
            break :blk .vector(keys.shape().constSlice(), .integer(self.ctx, .i1));
        };
        const op = mosaic_tpu.sort(
            self.ctx,
            keys.inner,
            values.inner,
            out_mask_ty,
            keys.type_(),
            values.type_(),
            .{ .descending = opts.descending, .mask = m_inner },
            self.loc(),
        );
        _ = op.appendTo(self.currentBlock());
        return .{
            .{ .inner = op.result(0), .kernel = self },
            .{ .inner = op.result(1), .kernel = self },
            .{ .inner = op.result(2), .kernel = self },
        };
    }

    // ==================== TPU memref-shape ops ====================

    pub fn memRefSlice(
        self: *Builder,
        mem_ref: Value,
        base_idx: []const Value,
        result_shape: []const i64,
        dynamic_sizes: []const Value,
    ) Value {
        const mr = mem_ref.type_().isA(mlir.MemRefType) orelse @panic("memRefSlice: not a memref");
        const result_ty = mlir.Type.memRef(mr.elementType(), result_shape, null, mr.memorySpace());
        return self.emit(mosaic_tpu.memref_slice(self.ctx, mem_ref.inner, .{
            .base_idx = self.innerSlice(base_idx),
            .dynamic_sizes = self.innerSlice(dynamic_sizes),
        }, result_ty, self.loc()));
    }

    pub fn memRefSqueeze(self: *Builder, mem_ref: Value, result_shape: []const i64) Value {
        const mr = mem_ref.type_().isA(mlir.MemRefType) orelse @panic("memRefSqueeze: not a memref");
        const result_ty = mlir.Type.memRef(mr.elementType(), result_shape, null, mr.memorySpace());
        return self.emit(mosaic_tpu.memref_squeeze(self.ctx, mem_ref.inner, result_ty, self.loc()));
    }

    pub fn memRefReshape(self: *Builder, mem_ref: Value, result_shape: []const i64) Value {
        const mr = mem_ref.type_().isA(mlir.MemRefType) orelse @panic("memRefReshape: not a memref");
        const result_ty = mlir.Type.memRef(mr.elementType(), result_shape, null, mr.memorySpace());
        return self.emit(mosaic_tpu.memref_reshape(self.ctx, mem_ref.inner, result_ty, self.loc()));
    }

    pub fn memRefAlloca(self: *Builder, shape: []const i64, dtype: DType, memory_space: MemorySpace) Value {
        return self.emit(memref.alloca(self.ctx, self.memRefTy(shape, dtype, memory_space), &.{}, &.{}, .{}, self.loc()));
    }

    pub fn memRefBitcast(self: *Builder, mem_ref: Value, dt: DType) Value {
        const mr = mem_ref.type_().isA(mlir.MemRefType) orelse @panic("memRefBitcast: not a memref");
        var s: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..mr.rank()) |i| s.appendAssumeCapacity(mr.dimension(i));
        const result_ty = .memRef(dt.toMlir(self.ctx), s.constSlice(), null, mr.memorySpace());
        return self.emit(mosaic_tpu.memref_bitcast(self.ctx, mem_ref.inner, result_ty, self.loc()));
    }

    /// `tpu.memref_bitcast` with an explicit result shape — needed for the
    /// `bf16 → i32` packing trick in ragged-paged-attention's
    /// `strided_load_kv` path (`<64x128xbf16>` → `<32x128xi32>`).
    pub fn memRefBitcastShape(self: *Builder, mem_ref: Value, result_shape: []const i64, dt: DType) Value {
        const mr = mem_ref.type_().isA(mlir.MemRefType) orelse @panic("memRefBitcastShape: not a memref");
        const result_ty = mlir.Type.memRef(dt.toMlir(self.ctx), result_shape, null, mr.memorySpace());
        return self.emit(mosaic_tpu.memref_bitcast(self.ctx, mem_ref.inner, result_ty, self.loc()));
    }

    pub fn reinterpretCast(self: *Builder, mem_ref: Value, result_shape: []const i64, dt: DType) Value {
        const mr = mem_ref.type_().isA(mlir.MemRefType) orelse @panic("reinterpretCast: not a memref");
        const result_ty = mlir.Type.memRef(dt.toMlir(self.ctx), result_shape, null, mr.memorySpace());
        return self.emit(mosaic_tpu.reinterpret_cast(self.ctx, mem_ref.inner, result_ty, self.loc()));
    }

    pub fn assumeLayout(self: *Builder, src: Value) Value {
        return self.emit(mosaic_tpu.assume_layout(self.ctx, src.inner, src.type_(), self.loc()));
    }

    pub fn eraseMemRefLayout(self: *Builder, mem_ref: Value) Value {
        const mr = mem_ref.type_().isA(mlir.MemRefType) orelse @panic("eraseMemRefLayout: not a memref");
        var s: stdx.BoundedArray(i64, mlir.ShapedType.MAX_RANK) = .empty;
        for (0..mr.rank()) |i| s.appendAssumeCapacity(mr.dimension(i));
        // Result drops the layout but keeps shape, element type, memory space.
        const result_ty = .memRef(mr.elementType(), s.constSlice(), null, mr.memorySpace());
        return self.emit(mosaic_tpu.erase_memref_layout(self.ctx, mem_ref.inner, result_ty, self.loc()));
    }

    /// `tpu.annotate` — attach access/hazard assumptions to a memref (mirrors `pltpu.annotate`).
    pub fn annotate(self: *Builder, mem_ref: Value, opts: AnnotateOpts) Value {
        std.debug.assert(mem_ref.isMemRef());
        return self.emit(mosaic_tpu.annotate(self.ctx, mem_ref.inner, opts, self.loc()));
    }

    // ==================== Mask building ====================

    /// `tpu.create_mask` — 2-sided mask `[low, high)` per dim.
    pub fn createMask(self: *Builder, low_bounds: []const Value, high_bounds: []const Value, shape: []const i64) Value {
        const ty = mlir.Type.vector(shape, .integer(self.ctx, .i1));
        return self.emit(mosaic_tpu.create_mask(self.ctx, self.innerSlice(low_bounds), self.innerSlice(high_bounds), ty, self.loc()));
    }

    /// Convenience: 1-sided range mask `(0 <= idx < limit)` — emits two
    /// `index` constants and a `tpu.create_mask`.
    pub fn rangeMask(self: *Builder, limits: []const Value, shape: []const i64) Value {
        const zero = self.constIndex(0);
        const lows = self.arena.allocator().alloc(Value, limits.len) catch @panic("rangeMask OOM");
        for (lows) |*l| l.* = zero;
        return self.createMask(lows, limits, shape);
    }

    // ==================== Semaphores / DMA / barriers ====================

    pub fn semAlloc(self: *Builder, kind: ArgSpec.SemKind) Value {
        const elem = switch (kind) {
            .regular => mosaic_tpu.semaphoreType(self.ctx),
            .dma => mosaic_tpu.dmaSemaphoreType(self.ctx),
        };
        const ty = mlir.Type.memRef(elem, &.{}, null, MemorySpace.semaphore_mem.attribute(self.ctx));
        return self.emit(mosaic_tpu.sem_alloc(self.ctx, ty, self.loc()));
    }

    pub fn semBarrier(self: *Builder) Value {
        const ty = mlir.Type.memRef(mosaic_tpu.semaphoreType(self.ctx), &.{}, null, MemorySpace.semaphore_mem.attribute(self.ctx));
        return self.emit(mosaic_tpu.sem_barrier(self.ctx, ty, self.loc()));
    }

    pub fn semRead(self: *Builder, semaphore: Value) Value {
        return self.emit(mosaic_tpu.sem_read(self.ctx, semaphore.inner, self.loc()));
    }

    pub fn semWait(self: *Builder, semaphore: Value, amount: anytype) void {
        const a = if (@TypeOf(amount) == Value) amount else self.lift(amount);
        _ = mosaic_tpu.sem_wait(self.ctx, semaphore.inner, a.inner, self.loc()).appendTo(self.currentBlock());
    }

    pub fn semSignal(self: *Builder, semaphore: Value, amount: anytype) void {
        self.semSignalOpts(semaphore, amount, .{});
    }

    pub fn semSignalOpts(self: *Builder, semaphore: Value, amount: anytype, opts: SemSignalOpts) void {
        const a = if (@TypeOf(amount) == Value) amount else self.lift(amount);
        const dev: ?*const mlir.Value = if (opts.device_id) |d| d.inner else null;
        const core: ?*const mlir.Value = if (opts.core_id) |c_| c_.inner else null;
        const subcore: ?*const mlir.Value = if (opts.subcore_id) |sc| sc.inner else null;
        _ = mosaic_tpu.sem_signal(self.ctx, semaphore.inner, a.inner, .{
            .device_id = dev,
            .core_id = core,
            .subcore_id = subcore,
        }, self.loc()).appendTo(self.currentBlock());
    }

    pub fn barrier(self: *Builder, barrier_id: Value) void {
        _ = mosaic_tpu.barrier(self.ctx, barrier_id.inner, self.loc()).appendTo(self.currentBlock());
    }

    pub fn enqueueDma(self: *Builder, source: Value, target: Value, target_semaphore: Value, opts: EnqueueDmaOpts) void {
        const src_sem: ?*const mlir.Value = if (opts.source_semaphore) |s| s.inner else null;
        const dev: ?*const mlir.Value = if (opts.device_id) |d| d.inner else null;
        const core: ?*const mlir.Value = if (opts.core_id) |c_| c_.inner else null;
        const subcore: ?*const mlir.Value = if (opts.subcore_id) |sc| sc.inner else null;
        _ = mosaic_tpu.enqueue_dma(self.ctx, source.inner, target.inner, target_semaphore.inner, .{
            .source_semaphore = src_sem,
            .device_id = dev,
            .core_id = core,
            .subcore_id = subcore,
            .priority = opts.priority,
            .strict_ordering = opts.strict_ordering,
        }, self.loc()).appendTo(self.currentBlock());
    }

    pub fn waitDma2(self: *Builder, semaphore: Value, src: Value, dst: Value, opts: WaitDma2Opts) void {
        const dev: ?*const mlir.Value = if (opts.device_id) |d| d.inner else null;
        const core: ?*const mlir.Value = if (opts.core_id) |c_| c_.inner else null;
        _ = mosaic_tpu.wait_dma2(self.ctx, semaphore.inner, src.inner, dst.inner, .{
            .device_id = dev,
            .core_id = core,
            .strict_ordering = opts.strict_ordering,
        }, self.loc()).appendTo(self.currentBlock());
    }

    /// `tpu.enqueue_indirect_dma` — SparseCore vector-subcore indirect gather/scatter DMA.
    /// Gather when `source` is in HBM/VMEM_SHARED and `target` is in VMEM;
    /// scatter when `source` is in VMEM and `target` is in HBM/VMEM_SHARED.
    /// Matches JAX's `sc_lowering._dma_start_lowering_rule` indirect path.
    pub fn enqueueIndirectDma(
        self: *Builder,
        source: Value,
        target: Value,
        offsets: Value,
        semaphore: Value,
        opts: EnqueueIndirectDmaOpts,
    ) void {
        const filter: ?*const mlir.Value = if (opts.offset_filter) |f| f.inner else null;
        _ = mosaic_tpu.enqueue_indirect_dma(
            self.ctx,
            source.inner,
            target.inner,
            offsets.inner,
            semaphore.inner,
            .{ .offset_filter = filter, .add = opts.add },
            self.loc(),
        ).appendTo(self.currentBlock());
    }

    /// `tpu.wait_indirect_dma` — wait for a SparseCore indirect gather/scatter DMA.
    /// Matches JAX's `sc_lowering._dma_wait_lowering_rule` indirect path.
    pub fn waitIndirectDma(self: *Builder, semaphore: Value, src: Value, dst: Value) void {
        _ = mosaic_tpu.wait_indirect_dma(
            self.ctx,
            semaphore.inner,
            src.inner,
            dst.inner,
            self.loc(),
        ).appendTo(self.currentBlock());
    }

    pub fn deviceId(self: *Builder) Value {
        return self.emit(mosaic_tpu.device_id(self.ctx, self.loc()));
    }

    /// `tpu.core_id` — logical SparseCore core ID. Requires a SparseCore
    /// `core_type` and `.emit_dimension_semantics_attr = false`.
    pub fn coreId(self: *Builder) Value {
        return self.emit(mosaic_tpu.core_id(self.ctx, self.loc()));
    }

    /// `tpu.subcore_id` — logical SparseCore subcore ID. Requires a SparseCore
    /// `core_type` and `.emit_dimension_semantics_attr = false`.
    pub fn subcoreId(self: *Builder) Value {
        return self.emit(mosaic_tpu.subcore_id(self.ctx, self.loc()));
    }

    /// `tpu.trace_start` — pair with `traceStop`. Used by Pallas to mark
    /// einsum boundaries (e.g. `"nd,md->nm"`).
    pub fn traceStart(self: *Builder, level: i32, message: []const u8) void {
        _ = mosaic_tpu.trace_start(self.ctx, level, message, self.loc()).appendTo(self.currentBlock());
    }

    pub fn traceStop(self: *Builder) void {
        _ = mosaic_tpu.trace_stop(self.ctx, self.loc()).appendTo(self.currentBlock());
    }

    /// Build a `#tpu.dot_dimension_numbers<...>` attribute for `matmulOpts`.
    pub fn dotDimensionNumbers(
        self: *Builder,
        lhs_contracting: []const i64,
        rhs_contracting: []const i64,
        lhs_non_contracting: []const i64,
        rhs_non_contracting: []const i64,
        output_dim_order: []const i64,
        lhs_batch: []const i64,
        rhs_batch: []const i64,
    ) *const mlir.Attribute {
        return mosaic_tpu.dotDimensionNumbersAttr(
            self.ctx,
            lhs_contracting,
            rhs_contracting,
            lhs_non_contracting,
            rhs_non_contracting,
            output_dim_order,
            lhs_batch,
            rhs_batch,
        );
    }

    pub fn delay(self: *Builder, cycles: anytype) void {
        const c_ = if (@TypeOf(cycles) == Value) cycles else self.lift(cycles);
        _ = mosaic_tpu.delay(self.ctx, c_.inner, self.loc()).appendTo(self.currentBlock());
    }

    pub fn assumeMultiple(self: *Builder, src: Value, multiple: i32) Value {
        return self.emit(mosaic_tpu.assume_multiple(self.ctx, src.inner, multiple, self.loc()));
    }

    pub fn openRegion(self: *Builder) *mlir.Block {
        self.accumulator_offset_stack.appendAssumeCapacity(self.accumulator_offsets);
        const block = mlir.Block.init(&.{}, &.{});
        self.pushBlock(block);
        return block;
    }

    pub fn closeRegion(self: *Builder, block: *mlir.Block) void {
        _ = mosaic_tpu.yield(self.ctx, &.{}, self.loc()).appendTo(block);
        self.popBlock();
        self.accumulator_offsets = self.accumulator_offset_stack.pop().?;
        _ = mosaic_tpu.region(self.ctx, block, &.{}, self.loc()).appendTo(self.currentBlock());
    }

    // ==================== SCF regions ====================

    /// Open a scoped `scf.for`. Literal bounds take the type of a Value bound,
    /// else they are `index`. `inits` is `.{v1, v2, ...}` or an array.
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
        return common.openFor(self, Value, common.forBounds(self, Value, lower, upper, step, indexBound), inits, opts);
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

    /// Append `func.return` with the given results, verify the module, and
    /// serialize to a NUL-terminated MLIR string owned by the kernel's
    /// allocator. Caller must `defer allocator.free(ir)`.
    pub fn finish(self: *Builder, results: []const Value) FinishError![:0]const u8 {
        return self.finishOpts(results, .{});
    }

    pub const FinishOpts = struct {
        /// Run `canonicalize,cse` on the module before serializing — lets
        /// the user code stay one-line-per-Pallas-line and lean on MLIR
        /// to dedupe duplicated constants / identical subexpressions, the
        /// same way Pallas does (its lowering doesn't dedupe either; the
        /// IR you read in `debug=True` is post-canonicalize).
        canonicalize: bool = false,
    };

    pub fn finishOpts(self: *Builder, results: []const Value, opts: FinishOpts) FinishError![:0]const u8 {
        const current = self.currentBlock();
        _ = func.returns(self.ctx, self.innerSlice(results), self.loc()).appendTo(current);

        if (self.emit_transform_stubs) self.appendTransformStubs();

        try common.verify(self.module, "dsl/mosaic_tpu");

        if (opts.canonicalize) {
            const pm = mlir.PassManager.init(self.ctx);
            defer pm.deinit();
            // `canonicalize` folds `x * 1`, `x + 0`, etc.; `cse` then
            // dedupes identical constants and subexpressions. Same
            // pipeline `zml/Compiler.zig` runs on every compiled module.
            const opm = pm.asOpPassManager();
            inline for (.{ "canonicalize", "cse", "canonicalize" }) |pass| {
                try opm.addPipeline(pass);
            }
            try pm.runOnOp(self.module.operation());
        }

        var al: std.Io.Writer.Allocating = .init(self.allocator);
        defer al.deinit();
        try al.writer.print("{f}", .{self.module.operation().fmt(.{
            .debug_info = false,
        })});

        return try self.allocator.dupeSentinel(u8, al.written(), 0);
    }

    /// Emit `transform_N` stub funcs — one per non-skipped i/o ref-arg.
    /// Each takes `(i32 ×grid_dim_count, prefetch_refs...)` and returns
    /// `block_rank` i32 values per `RefArgSnapshot.transform_returns`
    /// (default: all zeros, matching a trivial index_map).
    fn appendTransformStubs(self: *Builder) void {
        const ctx = self.ctx;
        const unknown_loc: *const mlir.Location = .unknown(ctx);
        const i32_ty: *const mlir.Type = .int(ctx, .i32);

        const arena_alloc = self.arena.allocator();
        const total_args = self.grid_dim_count + self.prefetch_args.len;
        const arg_types = arena_alloc.alloc(*const mlir.Type, total_args) catch @panic("OOM");
        const arg_locs = arena_alloc.alloc(*const mlir.Location, total_args) catch @panic("OOM");
        for (0..self.grid_dim_count) |i| {
            arg_types[i] = i32_ty;
            arg_locs[i] = unknown_loc;
        }
        for (self.prefetch_args, 0..) |ty, i| {
            arg_types[self.grid_dim_count + i] = ty;
            arg_locs[self.grid_dim_count + i] = unknown_loc;
        }

        for (self.ref_args, 0..) |ra, idx| {
            if (ra.skipped) continue;

            const rank: usize = @intCast(ra.block_rank);
            const result_types = arena_alloc.alloc(*const mlir.Type, rank) catch @panic("OOM");
            for (result_types) |*r| r.* = i32_ty;

            const block = mlir.Block.init(arg_types, arg_locs);

            const c0 = arith.constant_int(ctx, 0, i32_ty, unknown_loc);
            _ = c0.appendTo(block);

            const ret_vals = arena_alloc.alloc(*const mlir.Value, rank) catch @panic("OOM");
            const returns = ra.transform_returns;
            for (ret_vals, 0..) |*v, i| {
                if (returns) |r_list| {
                    if (i < r_list.len) {
                        v.* = switch (r_list[i]) {
                            .zero => c0.result(0),
                            .program_id => |pid| block.argument(pid),
                        };
                        continue;
                    }
                }
                v.* = c0.result(0);
            }
            _ = func.returns(ctx, ret_vals, unknown_loc).appendTo(block);

            const name = if (self.transform_name_prefix) |prefix|
                std.fmt.allocPrint(arena_alloc, "{s}_transform_{d}", .{ prefix, idx }) catch @panic("OOM")
            else blk: {
                var name_buf: [32]u8 = undefined;
                break :blk arena_alloc.dupe(u8, std.fmt.bufPrint(&name_buf, "transform_{d}", .{idx}) catch unreachable) catch @panic("OOM");
            };

            var extra_attrs: stdx.BoundedArray(mlir.NamedAttribute, 1) = .empty;
            if (self.sc_transform_indices) {
                extra_attrs.appendAssumeCapacity(.named(ctx, "sc.is_transform_indices", .unit(ctx)));
            }

            const stub_op = func.func(ctx, .{
                .name = name,
                .args = arg_types,
                .results = result_types,
                .block = block,
                .location = unknown_loc,
                .verify = false,
                .extra_attributes = extra_attrs.constSlice(),
            });
            _ = stub_op.appendTo(self.module.body());
        }
    }
};

/// Memory spaces that don't support windowing (empty window_params, no transform_N).
fn isSkippedWindowSpace(ms: MemorySpace) bool {
    return switch (ms) {
        .hbm, .any, .semaphore_mem => true,
        else => false,
    };
}

// ==================== scope-type aliases pinned to Mosaic's Builder ====================

pub fn ForScope(comptime N: usize) type {
    return common.ForScope(Builder, Value, N);
}

pub const IfOnlyScope = common.IfOnlyScope(Builder, Value);

pub fn IfScope(comptime N: usize) type {
    return common.IfScope(Builder, Value, N);
}

pub fn WhileScope(comptime N: usize, comptime M: usize) type {
    return common.WhileScope(Builder, Value, N, M);
}

test {
    std.testing.refAllDecls(@This());
}

test "static rotate uses the current dynamic rotate operation" {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    registerDialects(registry);
    func.registerExtensions(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    defer ctx.deinit();
    ctx.loadAllAvailableDialects();
    var b = try Builder.init(std.testing.allocator, ctx, "rotate", &.{}, &.{});
    defer b.deinit();
    const input = b.zeros(&.{ 8, 128 }, .f32);
    const rotated = b.rotate(input, .{ .amount = 3, .dimension = 1 });
    try std.testing.expectEqualStrings("tpu.dynamic_rotate", rotated.inner.owner().name());
    const amount: Value = .{ .inner = rotated.inner.owner().operand(1), .kernel = &b };
    try std.testing.expectEqual(@as(?i64, 3), amount.asConstantInt());
    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
}

fn testContext() !*mlir.Context {
    const registry = try mlir.DialectRegistry.init();
    defer registry.deinit();
    registerDialects(registry);
    func.registerExtensions(registry);
    const ctx = try mlir.Context.init(.{ .registry = registry, .threading = false });
    ctx.loadAllAvailableDialects();
    return ctx;
}

fn verifyMosaicSerde(ctx: *mlir.Context, module: *mlir.Module) !void {
    mosaic_tpu.registerMosaicSerdePass();
    // `mosaic-serde{serialize=true}` rewrites `tpu.*` ops into unregistered `stable_mosaic.*` ops.
    ctx.setAllowUnregisteredDialects(true);
    const pm = mlir.PassManager.init(ctx);
    defer pm.deinit();
    try pm.asOpPassManager().addPipeline("mosaic-serde{serialize=true}");
    try pm.runOnOp(module.operation());
}

test "extended sub-byte and MX dtypes round-trip through MLIR" {
    const ctx = try testContext();
    defer ctx.deinit();

    inline for (.{
        .{ DType.i2, false, 2 },
        .{ DType.i4, false, 4 },
        .{ DType.f4e2m1, true, 4 },
        .{ DType.f8e8m0, true, 8 },
    }) |entry| {
        const dt, const is_float, const bw = entry;
        try std.testing.expectEqual(is_float, isFloatDtype(dt));
        try std.testing.expectEqual(@as(usize, bw), dtypeBitwidth(dt));
        try std.testing.expectEqual(dt, dtypes.mlirElemToDType(ctx, dt.toMlir(ctx)));
    }
    try std.testing.expectEqual(DType.i4, dtypes.signlessIntForBitwidth(4));
    try std.testing.expectEqual(DType.i8, dtypes.signlessIntForBitwidth(8));
    try std.testing.expectEqual(DType.i32, dtypes.signlessIntForBitwidth(32));

    var b = try Builder.open(std.testing.allocator, ctx, "mx_dtypes");
    defer b.deinit();
    const args = try b.declareArgs(.{
        .weights = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f4e2m1, .memory_space = .vmem } },
        .scales = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f8e8m0, .memory_space = .vmem } },
        .i4_buf = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .i4, .memory_space = .vmem } },
    });
    _ = b.refLoad(args.weights);
    _ = b.refLoad(args.scales);
    _ = b.refLoad(args.i4_buf);
    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "f4E2M1FN") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "f8E8M0FNU") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "i4") != null);
}

test "explicit dual-MXU matmul push/acc/pop, FIFO, and region accumulator scoping" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "dual_mxu");
    defer b.deinit();
    const args = try b.declareArgs(.{
        .lhs = .{ .ref = .{ .shape = &.{ 16, 256 }, .dtype = .bf16, .memory_space = .vmem } },
        .rhs = .{ .ref = .{ .shape = &.{ 256, 256 }, .dtype = .bf16, .memory_space = .vmem } },
        .out = .{ .ref = .{ .shape = &.{ 16, 256 }, .dtype = .f32, .memory_space = .vmem, .role = .output } },
    });

    const lhs = b.refLoad(args.lhs);
    const rhs = b.refLoad(args.rhs);

    // TPU7x defaults: mxu_column_size=256, num_lanes=128 => vregs_per_entry=2,
    // 16 rows / 8 sublanes = 2 entries => 4 vregs per [16, 256] accumulator.
    const acc0_a = b.allocAcc(.{ 16, 256 }, .f32, 0);
    const acc0_b = b.allocAcc(.{ 16, 256 }, .f32, 0);
    const acc1_a = b.allocAcc(.{ 16, 256 }, .f32, 1);
    try std.testing.expectEqual(@as(i32, 0), acc0_a.base_address);
    try std.testing.expectEqual(@as(i32, 4), acc0_b.base_address);
    try std.testing.expectEqual(@as(i32, 0), acc1_a.base_address);

    b.matmulPushRhs(rhs, 0, .{ .staging_register = 0, .transpose = true });
    b.matmulPushRhs(rhs, 1, .{ .staging_register = 1, .transpose = false });
    b.matmulAccLhs(acc0_a, lhs, .{ .load_staged_rhs = 0 });
    b.matmulAccLhs(acc0_b, lhs, .{}); // reuse active RHS
    b.matmulAccLhs(acc1_a, lhs, .{ .load_staged_rhs = 1 });
    const res0 = b.matmulPop(acc0_a).add(b.matmulPop(acc0_b));
    const res1 = b.matmulPop(acc1_a);

    // Scoped region reclaims its accumulator allocations on closeRegion.
    const region = b.openRegion();
    const scoped_acc = b.allocAcc(.{ 16, 256 }, .f32, 0);
    try std.testing.expectEqual(@as(i32, 8), scoped_acc.base_address);
    b.matmulAccLhs(scoped_acc, lhs, .{});
    _ = b.matmulPop(scoped_acc);
    b.closeRegion(region);

    const after_region = b.allocAcc(.{ 16, 256 }, .f32, 0);
    try std.testing.expectEqual(@as(i32, 8), after_region.base_address);
    b.matmulAccLhs(after_region, lhs, .{});
    const res_after = b.matmulPop(after_region);

    // FIFO path.
    b.matmulLhsFifo(lhs, 0, .{ .load_staged_rhs = 0 });
    const res_fifo = b.matmulPopFifo(.{ 16, 256 }, .f32, 0);

    b.refStore(args.out, res0.add(res1).add(res_after).add(res_fifo));
    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_push_rhs") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_acc_lhs") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_pop") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_lhs_fifo") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.matmul_pop_fifo") != null);
    try verifyMosaicSerde(ctx, b.module);
}

test "packElementwise and unpackElementwise round-trip and serialize" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "pack_unpack");
    defer b.deinit();
    const args = try b.declareArgs(.{
        .a = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f32, .memory_space = .vmem } },
        .b = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f32, .memory_space = .vmem } },
        .lo = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .i8, .memory_space = .vmem } },
        .hi = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .i8, .memory_space = .vmem } },
        .out_f = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f32, .memory_space = .vmem, .role = .output } },
        .out_i = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .i8, .memory_space = .vmem, .role = .output } },
    });

    // f32 -> packed bf16 (i32) -> f32
    const packed_bf16 = b.packElementwise(&.{ b.refLoad(args.a), b.refLoad(args.b) }, .bf16);
    try std.testing.expectEqual(DType.i32, dtypes.mlirElemToDType(ctx, packed_bf16.elemType()));
    const uf0 = b.unpackElementwise(packed_bf16, 0, .bf16, .f32);
    const uf1 = b.unpackElementwise(packed_bf16, 1, .bf16, .f32);
    b.refStore(args.out_f, uf0.add(uf1));

    // i8 -> packed i4 (i8) -> i8
    const packed_i4 = b.packElementwise(&.{ b.refLoad(args.lo), b.refLoad(args.hi) }, .i4);
    try std.testing.expectEqual(DType.i8, dtypes.mlirElemToDType(ctx, packed_i4.elemType()));
    const ui0 = b.unpackElementwise(packed_i4, 0, .i4, .i8);
    const ui1 = b.unpackElementwise(packed_i4, 1, .i4, .i8);
    b.refStore(args.out_i, ui0.add(ui1));

    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.pack_elementwise") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.unpack_elementwise") != null);
    try verifyMosaicSerde(ctx, b.module);
}

test "enqueueIndirectDma and waitIndirectDma verify and serialize on SC vector subcore" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "sc_indirect_dma");
    defer b.deinit();
    const args = try b.declareArgsOpts(.{
        .hbm_src = .{ .ref = .{ .shape = &.{ 64, 128 }, .dtype = .f32, .memory_space = .hbm } },
        .hbm_dst = .{ .ref = .{ .shape = &.{ 64, 128 }, .dtype = .f32, .memory_space = .hbm, .role = .output } },
        .offsets = .{ .ref = .{ .shape = &.{8}, .dtype = .i32, .memory_space = .vmem } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
    });

    const vmem_buf = b.memRefAlloca(&.{ 8, 128 }, .f32, .vmem);
    const dma_sem = b.semAlloc(.dma);

    // Gather HBM -> VMEM with memref offsets.
    b.enqueueIndirectDma(args.hbm_src, vmem_buf, args.offsets, dma_sem, .{});
    b.waitIndirectDma(dma_sem, args.hbm_src, vmem_buf);

    // Scatter VMEM -> HBM with vector offsets, offset_filter, and atomic add.
    const offsets_vec = b.refLoad(args.offsets);
    const filter = b.constant(.i32, -1);
    b.enqueueIndirectDma(vmem_buf, args.hbm_dst, offsets_vec, dma_sem, .{
        .offset_filter = filter,
        .add = true,
    });
    b.waitIndirectDma(dma_sem, vmem_buf, args.hbm_dst);

    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.enqueue_indirect_dma") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.wait_indirect_dma") != null);
    try verifyMosaicSerde(ctx, b.module);
}

test "dynamicGather, dynamicRotate, and annotate verify and serialize" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "indexer_tc_helpers");
    defer b.deinit();
    const args = try b.declareArgs(.{
        .scores = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f32, .memory_space = .vmem } },
        .idx = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .i32, .memory_space = .vmem } },
        .shift = .{ .scalar = .i32 },
        .out = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f32, .memory_space = .vmem, .role = .output } },
    });

    const ro_scores = b.annotate(args.scores, .{ .no_store = true });
    const gathered = b.dynamicGather(b.refLoad(ro_scores), b.refLoad(args.idx), &.{1});
    const rotated = b.dynamicRotate(gathered, args.shift, .{ .dimension = 1 });
    b.refStore(args.out, rotated);

    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.annotate") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.dynamic_gather") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.dynamic_rotate") != null);
    try verifyMosaicSerde(ctx, b.module);
}

test "SparseCore vector gather/scatter, compress/expand, scanCount, mask reductions, core/subcore IDs, and parallel loop verify and serialize" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "sc_radix_topk_ops");
    defer b.deinit();
    const args = try b.declareArgsOpts(.{
        .hist = .{ .ref = .{ .shape = &.{256}, .dtype = .i32, .memory_space = .vmem } },
        .vals = .{ .ref = .{ .shape = &.{16}, .dtype = .i32, .memory_space = .vmem } },
        .out = .{ .ref = .{ .shape = &.{16}, .dtype = .i32, .memory_space = .vmem, .role = .output } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
        .emit_dimension_semantics_attr = false,
        .emit_scalar_prefetch_attr = false,
    });

    const core = b.coreId();
    const subcore = b.subcoreId();
    const lane_base = core.mul(16).add(subcore);

    var loop = b.openForOpts(0, 32, 16, .{}, .{
        .sc_parallel_access = true,
        .sc_loop_unroll_factor = 2,
    });
    {
        const vals = b.refLoad(args.vals);
        const mask = vals.ge(0);
        const sc_res = b.scanCount(vals, mask);
        const popcnt = b.allReducePopCount(sc_res.mask, 1);
        const ffs = b.allReduceFfs(sc_res.mask, 1);

        // Indirect VMEM gather + atomic scatter add (histogram update).
        const idx = vals.bitAnd(255);
        const prev = b.loadGather(args.hist, &.{idx}, .{ .mask = sc_res.mask });
        b.addUpdateScatter(args.hist, &.{idx}, sc_res.counts, sc_res.mask);
        b.storeScatter(args.hist, &.{idx}, prev.add(popcnt).add(ffs), .{ .mask = mask });

        // Compressed store + expanded load.
        b.storeCompressed(args.out, vals, &.{}, sc_res.mask, .{});
        b.addUpdateCompressed(args.out, sc_res.counts, &.{}, sc_res.mask, .{});
        const expanded = b.loadExpanded(args.out, &.{}, mask, .{});
        const lane_vec = b.splat(lane_base, &.{16}, .i32);
        b.refStore(args.out, expanded.add(lane_vec));
        loop.close();
    }

    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.core_id") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.subcore_id") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "sc.parallel_access") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "sc.loop_unroll_factor = 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.scan_count") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.vector_load_idx") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.vector_store_idx") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.vector_compress_store") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.vector_expand_load") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "find_first_set") != null);
    try verifyMosaicSerde(ctx, b.module);
}

test "bitCastShape handles bitwidth-changing and same-bitwidth vector bitcasts and serializes" {
    const ctx = try testContext();
    defer ctx.deinit();

    var b = try Builder.open(std.testing.allocator, ctx, "bitcast_shape_test");
    defer b.deinit();
    const args = try b.declareArgs(.{
        .i32_in = .{ .ref = .{ .shape = &.{ 32, 128 }, .dtype = .i32, .memory_space = .vmem } },
        .fp8_in = .{ .ref = .{ .shape = &.{ 128, 128 }, .dtype = .f8e4m3fn, .memory_space = .vmem } },
        .f32_16 = .{ .ref = .{ .shape = &.{ 16, 128 }, .dtype = .f32, .memory_space = .vmem } },
        .f32_8 = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .f32, .memory_space = .vmem } },
        .out_fp8 = .{ .ref = .{ .shape = &.{ 128, 128 }, .dtype = .f8e4m3fn, .memory_space = .vmem, .role = .output } },
        .out_i32 = .{ .ref = .{ .shape = &.{ 32, 128 }, .dtype = .i32, .memory_space = .vmem, .role = .output } },
        .out_bf16 = .{ .ref = .{ .shape = &.{ 32, 128 }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
        .out_same = .{ .ref = .{ .shape = &.{ 8, 128 }, .dtype = .i32, .memory_space = .vmem, .role = .output } },
    });

    const v_i32 = b.refLoad(args.i32_in);
    const v_fp8_cast = b.bitCastShape(v_i32, &.{ 128, 128 }, .f8e4m3fn);
    try std.testing.expectEqualSlices(i64, &.{ 128, 128 }, v_fp8_cast.shape().constSlice());
    b.refStore(args.out_fp8, v_fp8_cast);

    const v_fp8 = b.refLoad(args.fp8_in);
    const v_i32_cast = v_fp8.bitCastShape(&.{ 32, 128 }, .i32);
    try std.testing.expectEqualSlices(i64, &.{ 32, 128 }, v_i32_cast.shape().constSlice());
    b.refStore(args.out_i32, v_i32_cast);

    const v_f32_16 = b.refLoad(args.f32_16);
    const v_bf16_cast = b.bitCastShape(v_f32_16, &.{ 32, 128 }, .bf16);
    try std.testing.expectEqualSlices(i64, &.{ 32, 128 }, v_bf16_cast.shape().constSlice());
    b.refStore(args.out_bf16, v_bf16_cast);

    const v_f32_8 = b.refLoad(args.f32_8);
    const v_same_cast = b.bitCastShape(v_f32_8, &.{ 8, 128 }, .i32);
    try std.testing.expectEqualSlices(i64, &.{ 8, 128 }, v_same_cast.shape().constSlice());
    b.refStore(args.out_same, v_same_cast);

    const ir = try b.finish(&.{});
    defer std.testing.allocator.free(ir);
    try std.testing.expect(std.mem.indexOf(u8, ir, "tpu.bitcast") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "vector<32x128xi32> -> vector<128x128xf8E4M3FN>") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "vector<128x128xf8E4M3FN> -> vector<32x128xi32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "vector<16x128xf32> -> vector<32x128xbf16>") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "vector<8x128xf32> -> vector<8x128xi32>") != null);
    try verifyMosaicSerde(ctx, b.module);
}

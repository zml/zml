//! Apple M1–M4 Steel (`8x8` `simdgroup_matrix`) tile helpers for `dsl/metal`.
//!
//! Mirrors `dsl/metal/nax.zig` (`NaxCoord` / `NaxTile`) for `8x8`
//! `simdgroup_matrix` fragments: each 32-lane simdgroup distributes an `8x8`
//! fragment across lanes as `elem_cols = 2` contiguous columns at `(row, col)`
//! (`thread_elements()`). Storing each fragment's 2 lane elements in a
//! `b.local(.vec(scalar, 2), ...)` slot makes tiles composable across loops and
//! branches while compiling directly to `air.simdgroup_matrix_8x8_*` registers.

const std = @import("std");

const builder = @import("builder.zig");
const Builder = builder.Builder;
const Scalar = builder.Scalar;
const Type = builder.Type;
const Value = builder.Value;

/// Per-lane coordinates `(row, col)` inside an `8x8` `simdgroup_matrix`
/// fragment (`elem_rows = 1`, `elem_cols = 2`: `(row, col)` and `(row, col + 1)`),
/// plus 4-lane row reductions (`simdShuffleXor` by `1` and `8`).
pub const SteelCoord = struct {
    /// Row in `[0..7]`.
    row: Value,
    /// Base column in `{0, 2, 4, 6}` (always 2-element aligned).
    col: Value,

    pub fn compute(b: *Builder, lane: Value) SteelCoord {
        const l = b.convert(lane, .ushort);
        const qid = l.shr(2);
        const row = qid.bitAnd(4).bitOr(l.shr(1).bitAnd(3)).to(.int);
        const col = qid.bitAnd(2).bitOr(l.bitAnd(1)).shl(1).to(.int);
        return .{ .row = row, .col = col };
    }

    pub fn rowReduceMax(b: *Builder, val: Value) Value {
        var x = val.rvalue();
        inline for (.{ 1, 8 }) |mask| {
            x = b.max(x, b.simdShuffleXor(x, b.constant(.ushort, mask)));
        }
        return x;
    }

    pub fn rowReduceSum(b: *Builder, val: Value) Value {
        var x = val.rvalue();
        inline for (.{ 1, 8 }) |mask| {
            x = x.add(b.simdShuffleXor(x, b.constant(.ushort, mask)));
        }
        return x;
    }
};

pub const SteelLoadOpts = struct {
    transpose: bool = false,
};

/// A simdgroup-resident tile of `tile_rows x tile_cols` `8x8`
/// `simdgroup_matrix` fragments (`(tile_rows * 8) x (tile_cols * 8)` elements).
pub fn SteelTile(comptime scalar: Scalar, comptime tile_rows: usize, comptime tile_cols: usize) type {
    comptime {
        if (!scalar.isFloat()) @compileError("dsl/metal/steel: SteelTile requires a float scalar (.half, .bfloat, or .float)");
        if (tile_rows == 0 or tile_cols == 0) @compileError("dsl/metal/steel: SteelTile dimensions must be > 0");
    }

    return struct {
        const Self = @This();

        pub const elem_scalar: Scalar = scalar;
        pub const vec2_type: Type = .vec(scalar, 2);
        pub const frag_rows: usize = 8;
        pub const frag_cols: usize = 8;
        pub const rows_per_tile: usize = tile_rows;
        pub const cols_per_tile: usize = tile_cols;

        frags: [tile_rows][tile_cols]Value,

        pub fn initZero(b: *Builder) Self {
            const zero = b.constant(vec2_type, 0);
            var self: Self = undefined;
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    self.frags[tr][tc] = b.local(vec2_type, zero);
                }
            }
            return self;
        }

        pub fn initUndefined(b: *Builder) Self {
            var self: Self = undefined;
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    self.frags[tr][tc] = b.local(vec2_type, null);
                }
            }
            return self;
        }

        pub fn clear(self: Self) void {
            const b = self.frags[0][0].kernel orelse @panic("dsl/metal/steel: tile has no builder");
            const zero = b.constant(vec2_type, 0);
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    self.frags[tr][tc].assign(zero);
                }
            }
        }

        pub fn getFrag(self: Self, comptime tr: usize, comptime tc: usize) Value {
            return self.frags[tr][tc].rvalue();
        }

        pub fn setFrag(self: Self, comptime tr: usize, comptime tc: usize, val: Value) void {
            self.frags[tr][tc].assign(val);
        }

        /// Loads the full `(tile_rows * 8) x (tile_cols * 8)` tile from `src_ptr`
        /// with row stride `stride_row` via `simdgroup_load`. When `opts.transpose`
        /// is true, loads the transposed `(tile_cols * 8) x (tile_rows * 8)`
        /// source matrix so fragment `(tr, tc)` holds the transposed `8x8` block.
        pub fn load(self: Self, b: *Builder, src_ptr: Value, stride_row: anytype, comptime opts: SteelLoadOpts) void {
            const base_ptr = src_ptr.rvalue();
            const src_t = base_ptr.pointer().pointee;
            if (src_t.isVector()) std.debug.panic("dsl/metal/steel: load expects a scalar pointer, got {s}", .{src_t.name()});
            const src_scalar = src_t.scalar;
            const stride = b.lift(stride_row);

            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    const src_r: comptime_int = if (opts.transpose) tc * frag_cols else tr * frag_rows;
                    const src_c: comptime_int = if (opts.transpose) tr * frag_rows else tc * frag_cols;
                    var p = if (src_r == 0) base_ptr else base_ptr.add(stride.mul(src_r));
                    if (src_c != 0) p = p.add(src_c);
                    const m = b.simdgroupLoad(p, stride, .{ .transpose = opts.transpose });
                    const elems = m.threadElements();
                    self.frags[tr][tc].assign(if (src_scalar == scalar) elems else elems.to(vec2_type));
                }
            }
        }

        /// Stores the full `(tile_rows * 8) x (tile_cols * 8)` tile to `dst_ptr`
        /// with row stride `stride_row` via `simdgroup_store`.
        pub fn store(self: Self, b: *Builder, dst_ptr: Value, stride_row: anytype) void {
            const base_ptr = dst_ptr.rvalue();
            const dst_t = base_ptr.pointer().pointee;
            if (dst_t.isVector()) std.debug.panic("dsl/metal/steel: store expects a scalar pointer, got {s}", .{dst_t.name()});
            const dst_scalar = dst_t.scalar;
            const dst_vec2: Type = .vec(dst_scalar, 2);
            const stride = b.lift(stride_row);

            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    const dst_r: comptime_int = tr * frag_rows;
                    const dst_c: comptime_int = tc * frag_cols;
                    var p = if (dst_r == 0) base_ptr else base_ptr.add(stride.mul(dst_r));
                    if (dst_c != 0) p = p.add(dst_c);
                    const cur = self.frags[tr][tc].rvalue();
                    const conv = if (dst_scalar == scalar) cur else cur.to(dst_vec2);
                    b.simdgroupStore(b.matrix(dst_scalar, conv), p, stride, .{});
                }
            }
        }

        pub fn scale(self: Self, b: *Builder, factor: anytype) void {
            const f = b.convert(b.lift(factor), vec2_type);
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    self.frags[tr][tc].assign(self.frags[tr][tc].rvalue().mul(f));
                }
            }
        }

        /// Tile multiply-accumulate: `c_tile += a_tile @ b_tile`. A transposed
        /// operand is transposed by `load(..., .{ .transpose = true })`.
        pub fn matmulAccum(c_tile: Self, b: *Builder, a_tile: anytype, b_tile: anytype) void {
            const ATile = @TypeOf(a_tile);
            const BTile = @TypeOf(b_tile);
            const TM = tile_rows;
            const TN = tile_cols;
            const TK = BTile.rows_per_tile;
            comptime {
                if (ATile.rows_per_tile != TM) @compileError("dsl/metal/steel: matmulAccum M dimensions do not match");
                if (BTile.cols_per_tile != TN) @compileError("dsl/metal/steel: matmulAccum N dimensions do not match");
                if (ATile.cols_per_tile != TK) @compileError("dsl/metal/steel: matmulAccum K dimensions do not match");
            }

            inline for (0..TK) |kk| {
                var ma: [TM]Value = undefined;
                inline for (0..TM) |mm| {
                    ma[mm] = b.matrix(ATile.elem_scalar, a_tile.getFrag(mm, kk));
                }
                inline for (0..TN) |nn| {
                    const mb = b.matrix(BTile.elem_scalar, b_tile.getFrag(kk, nn));
                    inline for (0..TM) |mm| {
                        const mc = b.matrix(scalar, c_tile.getFrag(mm, nn));
                        c_tile.setFrag(mm, nn, b.simdgroupMultiplyAccumulate(ma[mm], mb, mc).threadElements());
                    }
                }
            }
        }
    };
}

test "SteelTile loads, MMA, row reductions and stores" {
    const ctx = try builder.testContext();
    defer ctx.deinit();
    var b = Builder.open(std.testing.allocator, ctx, "k_steel", .{});
    defer b.deinit();
    const a = try b.declareArgs(.{
        .q = .{ .threadgroup = .bfloat },
        .k = .{ .threadgroup = .bfloat },
        .out = .{ .buffer = .{ .type = .bfloat } },
        .stride = .{ .constant = .int },
    });

    const rmax = SteelCoord.rowReduceMax(&b, b.constant(.float, 1.0));
    const rsum = SteelCoord.rowReduceSum(&b, rmax);

    const q_tile = SteelTile(.bfloat, 2, 4).initUndefined(&b);
    q_tile.load(&b, a.q, 40, .{});
    const k_t_tile = SteelTile(.bfloat, 4, 2).initUndefined(&b);
    k_t_tile.load(&b, a.k, 40, .{ .transpose = true });

    const c_tile = SteelTile(.float, 2, 2).initZero(&b);
    c_tile.clear();
    c_tile.matmulAccum(&b, q_tile, k_t_tile);
    c_tile.scale(&b, rsum);
    c_tile.store(&b, a.out, a.stride);

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    try builder.expectContains(ir, &.{
        "air.simdgroup_matrix_8x8_load",
        "air.simdgroup_matrix_8x8_multiply_accumulate",
        "air.simdgroup_matrix_8x8_store",
        "air.simd_shuffle_xor",
    });
}

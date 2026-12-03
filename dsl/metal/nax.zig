//! Apple M5+ NAX (`16x16` fragment / `NaxTile`) helpers for `dsl/metal`.
//!
//! Each 32-lane simdgroup distributes a `16x16` NAX fragment across lanes as
//! `kElemRows = 2` rows (`row_base`, `row_base + 8`) by `kElemCols = 4`
//! contiguous columns (`col_base .. col_base + 3`), matching MLX's
//! `BaseNAXFrag` layout. Storing each fragment as two `vec<scalar, 4>` locals
//! keeps all vector arithmetic, conversions, and loop-carried state ergonomic
//! while packing cleanly into `air.nax_matrix_16x32x16_multiply_accumulate`.

const std = @import("std");

const builder = @import("builder.zig");
const Builder = builder.Builder;
const Scalar = builder.Scalar;
const Type = builder.Type;
const Value = builder.Value;

pub const NaxMmaOpts = Builder.NaxMmaOpts;

/// Per-lane base coordinates inside a `16x16` NAX fragment.
///
/// Each lane owns 8 elements:
/// - row `row` at columns `col .. col + 3` (`frag[0]`)
/// - row `row + 8` at columns `col .. col + 3` (`frag[1]`)
pub const NaxCoord = struct {
    /// Base row in `[0..7]`.
    row: Value,
    /// Base column in `{0, 4, 8, 12}` (always 4-element aligned).
    col: Value,

    /// Computes `(row, col)` from `thread_index_in_simdgroup`.
    pub fn compute(b: *Builder, lane: Value) NaxCoord {
        const l = b.convert(lane, .int);
        const qid = l.shr(2);
        const row = qid.bitAnd(4).bitOr(l.shr(1).bitAnd(3));
        const col = qid.bitAnd(2).bitOr(l.bitAnd(1)).shl(2);
        return .{ .row = row, .col = col };
    }
};

pub const LoadStoreOpts = struct {
    /// When true (default), emit a single `vec<pointee, 4>` load/store per
    /// fragment row (2 vector accesses per 16x16 fragment instead of 8 scalar
    /// accesses). Requires the base pointer and `stride_row` to be 4-element
    /// aligned.
    vec4: bool = true,
};

fn writeRowAcc(slot: *Value, val: Value) void {
    if (slot.kind == .reference) {
        slot.assign(val);
    } else {
        slot.* = val;
    }
}

/// A simdgroup-resident tile of `tile_rows x tile_cols` NAX `16x16` fragments
/// (`(tile_rows * 16) x (tile_cols * 16)` elements total).
///
/// Backed by `b.local(.vec(scalar, 4), ...)` slots so tiles can be cleared,
/// accumulated across `openFor` loops, and conditionally updated inside
/// `openIf` / `openIfElse` without manual memory plumbing; `air-opt -O2`
/// promotes the locals to registers.
pub fn NaxTile(comptime scalar: Scalar, comptime tile_rows: usize, comptime tile_cols: usize) type {
    comptime {
        if (!scalar.isFloat()) @compileError("dsl/metal/nax: NaxTile requires a float scalar (.half, .bfloat, or .float)");
        if (tile_rows == 0 or tile_cols == 0) @compileError("dsl/metal/nax: NaxTile dimensions must be > 0");
    }

    return struct {
        const Self = @This();

        pub const elem_scalar: Scalar = scalar;
        pub const vec4_type: Type = .vec(scalar, 4);
        pub const frag_rows: usize = 16;
        pub const frag_cols: usize = 16;
        pub const elem_rows: usize = 2;
        pub const elem_cols: usize = 4;
        pub const elem_rows_jump: usize = 8;
        pub const rows_per_tile: usize = tile_rows;
        pub const cols_per_tile: usize = tile_cols;
        pub const rows_per_thread: usize = tile_rows * elem_rows;

        frags: [tile_rows][tile_cols][elem_rows]Value,

        /// Allocates a tile initialized to zero.
        pub fn initZero(b: *Builder) Self {
            const zero = b.constant(vec4_type, 0);
            var self: Self = undefined;
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    inline for (0..elem_rows) |r| {
                        self.frags[tr][tc][r] = b.local(vec4_type, zero);
                    }
                }
            }
            return self;
        }

        /// Allocates an uninitialized tile (to be filled by `load`).
        pub fn initUndefined(b: *Builder) Self {
            var self: Self = undefined;
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    inline for (0..elem_rows) |r| {
                        self.frags[tr][tc][r] = b.local(vec4_type, null);
                    }
                }
            }
            return self;
        }

        /// Resets all fragment elements in this tile to zero.
        pub fn clear(self: Self) void {
            const b = self.frags[0][0][0].kernel orelse @panic("dsl/metal/nax: tile has no builder");
            const zero = b.constant(vec4_type, 0);
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    inline for (0..elem_rows) |r| {
                        self.frags[tr][tc][r].assign(zero);
                    }
                }
            }
        }

        /// Reads the two `vec4` rows of fragment `(tr, tc)` as SSA values.
        pub fn getFrag(self: Self, comptime tr: usize, comptime tc: usize) [elem_rows]Value {
            return .{ self.frags[tr][tc][0].rvalue(), self.frags[tr][tc][1].rvalue() };
        }

        /// Writes two `vec4` rows into fragment `(tr, tc)`.
        pub fn setFrag(self: Self, comptime tr: usize, comptime tc: usize, val: [elem_rows]Value) void {
            self.frags[tr][tc][0].assign(val[0]);
            self.frags[tr][tc][1].assign(val[1]);
        }

        /// Reads a single `vec4` row (`r` in `{0, 1}`) of fragment `(tr, tc)`.
        pub fn getRow(self: Self, comptime tr: usize, comptime tc: usize, comptime r: usize) Value {
            return self.frags[tr][tc][r].rvalue();
        }

        /// Writes a single `vec4` row (`r` in `{0, 1}`) of fragment `(tr, tc)`.
        pub fn setRow(self: Self, comptime tr: usize, comptime tc: usize, comptime r: usize, val: Value) void {
            self.frags[tr][tc][r].assign(val);
        }

        /// Loads the full tile from `src_ptr` with row stride `stride_row` and
        /// column stride 1 (converting element type to `scalar` if needed).
        pub fn load(self: Self, b: *Builder, src_ptr: Value, stride_row: anytype, coord: NaxCoord, opts: LoadStoreOpts) void {
            const base_ptr = src_ptr.rvalue();
            const src_t = base_ptr.pointer().pointee;
            if (src_t.isVector()) std.debug.panic("dsl/metal/nax: load expects a scalar pointer, got {s}", .{src_t.name()});
            const src_scalar = src_t.scalar;
            const stride = b.lift(stride_row);
            const base = base_ptr.add(coord.row.mul(stride).add(coord.col));

            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    const row_off: comptime_int = tr * frag_rows + r * elem_rows_jump;
                    const row_base = if (row_off == 0) base else base.add(stride.mul(row_off));
                    inline for (0..tile_cols) |tc| {
                        const col_off: comptime_int = tc * frag_cols;
                        const p = if (col_off == 0) row_base else row_base.add(col_off);
                        const v_raw = if (opts.vec4)
                            p.to(.vec(src_scalar, 4)).load(0)
                        else
                            b.vec(.vec(src_scalar, 4), .{ p.load(0), p.load(1), p.load(2), p.load(3) });
                        const v = if (src_scalar == scalar) v_raw else v_raw.to(vec4_type);
                        self.frags[tr][tc][r].assign(v);
                    }
                }
            }
        }

        /// Loads rows `< max_rows` from `src_ptr` (all columns assumed in-bounds),
        /// zero-padding out-of-bounds rows. Matches `BaseNAXFrag::load_rows`.
        pub fn loadRows(self: Self, b: *Builder, src_ptr: Value, stride_row: anytype, max_rows: anytype, coord: NaxCoord) void {
            const base_ptr = src_ptr.rvalue();
            const src_t = base_ptr.pointer().pointee;
            if (src_t.isVector()) std.debug.panic("dsl/metal/nax: loadRows expects a scalar pointer, got {s}", .{src_t.name()});
            const src_scalar = src_t.scalar;
            const stride = b.lift(stride_row);
            const max_r = b.lift(max_rows);
            const zero = b.constant(vec4_type, 0);

            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    const row_off: comptime_int = tr * frag_rows + r * elem_rows_jump;
                    const row_idx = if (row_off == 0) coord.row else coord.row.add(row_off);
                    var if_row = b.openIfElse(row_idx.lt(max_r), .{});
                    {
                        const row_base = base_ptr.add(row_idx.mul(stride).add(coord.col));
                        inline for (0..tile_cols) |tc| {
                            const col_off: comptime_int = tc * frag_cols;
                            const p = if (col_off == 0) row_base else row_base.add(col_off);
                            const v_raw = b.vec(.vec(src_scalar, 4), .{ p.load(0), p.load(1), p.load(2), p.load(3) });
                            const v = if (src_scalar == scalar) v_raw else v_raw.to(vec4_type);
                            self.frags[tr][tc][r].assign(v);
                        }
                        if_row.elseBranch();
                    }
                    {
                        inline for (0..tile_cols) |tc| {
                            self.frags[tr][tc][r].assign(zero);
                        }
                        if_row.close();
                    }
                }
            }
        }

        /// Bounds-checked load for rows `< max_rows` and cols `< max_cols`,
        /// zero-padding out-of-bounds elements without reading past bounds.
        /// Matches `BaseNAXFrag::load_safe`.
        pub fn loadSafe(self: Self, b: *Builder, src_ptr: Value, stride_row: anytype, max_rows: anytype, max_cols: anytype, coord: NaxCoord) void {
            const base_ptr = src_ptr.rvalue();
            const src_t = base_ptr.pointer().pointee;
            if (src_t.isVector()) std.debug.panic("dsl/metal/nax: loadSafe expects a scalar pointer, got {s}", .{src_t.name()});
            const src_scalar = src_t.scalar;
            const src_zero = b.constant(src_t, 0);
            const zero = b.constant(vec4_type, 0);
            const stride = b.lift(stride_row);
            const max_r = b.lift(max_rows);
            const max_c = b.lift(max_cols);

            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    const row_off: comptime_int = tr * frag_rows + r * elem_rows_jump;
                    const row_idx = if (row_off == 0) coord.row else coord.row.add(row_off);
                    var if_row = b.openIfElse(row_idx.lt(max_r), .{});
                    {
                        const row_base = base_ptr.add(row_idx.mul(stride));
                        inline for (0..tile_cols) |tc| {
                            const col_off: comptime_int = tc * frag_cols;
                            const col_base = if (col_off == 0) coord.col else coord.col.add(col_off);
                            var elems: [elem_cols]Value = undefined;
                            inline for (0..elem_cols) |j| {
                                const j_int: comptime_int = j;
                                const c_idx = if (j_int == 0) col_base else col_base.add(j_int);
                                var t = b.openIfElse(c_idx.lt(max_c), .{src_t});
                                {
                                    t.yieldThen(.{row_base.load(c_idx)});
                                }
                                {
                                    t.yieldElse(.{src_zero});
                                }
                                elems[j] = t.results[0];
                            }
                            const v_raw = b.vec(.vec(src_scalar, 4), .{ elems[0], elems[1], elems[2], elems[3] });
                            const v = if (src_scalar == scalar) v_raw else v_raw.to(vec4_type);
                            self.frags[tr][tc][r].assign(v);
                        }
                        if_row.elseBranch();
                    }
                    {
                        inline for (0..tile_cols) |tc| {
                            self.frags[tr][tc][r].assign(zero);
                        }
                        if_row.close();
                    }
                }
            }
        }

        /// Stores the full tile to `dst_ptr` with row stride `stride_row` and
        /// column stride 1 (converting element type from `scalar` if needed).
        pub fn store(self: Self, b: *Builder, dst_ptr: Value, stride_row: anytype, coord: NaxCoord, opts: LoadStoreOpts) void {
            const base_ptr = dst_ptr.rvalue();
            const dst_t = base_ptr.pointer().pointee;
            if (dst_t.isVector()) std.debug.panic("dsl/metal/nax: store expects a scalar pointer, got {s}", .{dst_t.name()});
            const dst_scalar = dst_t.scalar;
            const stride = b.lift(stride_row);
            const base = base_ptr.add(coord.row.mul(stride).add(coord.col));

            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    const row_off: comptime_int = tr * frag_rows + r * elem_rows_jump;
                    const row_base = if (row_off == 0) base else base.add(stride.mul(row_off));
                    inline for (0..tile_cols) |tc| {
                        const col_off: comptime_int = tc * frag_cols;
                        const p = if (col_off == 0) row_base else row_base.add(col_off);
                        const v_src = self.frags[tr][tc][r].rvalue();
                        const v_dst = if (dst_scalar == scalar) v_src else v_src.to(.vec(dst_scalar, 4));
                        if (opts.vec4) {
                            p.to(.vec(dst_scalar, 4)).store(0, v_dst);
                        } else {
                            inline for (0..elem_cols) |j| {
                                const j_int: comptime_int = j;
                                p.store(j_int, v_dst.at(j_int));
                            }
                        }
                    }
                }
            }
        }

        /// Stores rows `< max_rows` to `dst_ptr` (all columns assumed in-bounds).
        /// Matches `BaseNAXFrag::store_rows`.
        pub fn storeRows(self: Self, b: *Builder, dst_ptr: Value, stride_row: anytype, max_rows: anytype, coord: NaxCoord) void {
            const base_ptr = dst_ptr.rvalue();
            const dst_t = base_ptr.pointer().pointee;
            if (dst_t.isVector()) std.debug.panic("dsl/metal/nax: storeRows expects a scalar pointer, got {s}", .{dst_t.name()});
            const dst_scalar = dst_t.scalar;
            const stride = b.lift(stride_row);
            const max_r = b.lift(max_rows);

            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    const row_off: comptime_int = tr * frag_rows + r * elem_rows_jump;
                    const row_idx = if (row_off == 0) coord.row else coord.row.add(row_off);
                    var if_row = b.openIf(row_idx.lt(max_r));
                    {
                        const row_base = base_ptr.add(row_idx.mul(stride).add(coord.col));
                        inline for (0..tile_cols) |tc| {
                            const col_off: comptime_int = tc * frag_cols;
                            const p = if (col_off == 0) row_base else row_base.add(col_off);
                            const v_src = self.frags[tr][tc][r].rvalue();
                            const v_dst = if (dst_scalar == scalar) v_src else v_src.to(.vec(dst_scalar, 4));
                            inline for (0..elem_cols) |j| {
                                const j_int: comptime_int = j;
                                p.store(j_int, v_dst.at(j_int));
                            }
                        }
                        if_row.close();
                    }
                }
            }
        }

        /// Bounds-checked store for rows `< max_rows` and cols `< max_cols`.
        /// Matches `BaseNAXFrag::store_safe`.
        pub fn storeSafe(self: Self, b: *Builder, dst_ptr: Value, stride_row: anytype, max_rows: anytype, max_cols: anytype, coord: NaxCoord) void {
            const base_ptr = dst_ptr.rvalue();
            const dst_t = base_ptr.pointer().pointee;
            if (dst_t.isVector()) std.debug.panic("dsl/metal/nax: storeSafe expects a scalar pointer, got {s}", .{dst_t.name()});
            const dst_scalar = dst_t.scalar;
            const stride = b.lift(stride_row);
            const max_r = b.lift(max_rows);
            const max_c = b.lift(max_cols);

            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    const row_off: comptime_int = tr * frag_rows + r * elem_rows_jump;
                    const row_idx = if (row_off == 0) coord.row else coord.row.add(row_off);
                    var if_row = b.openIf(row_idx.lt(max_r));
                    {
                        const row_base = base_ptr.add(row_idx.mul(stride));
                        inline for (0..tile_cols) |tc| {
                            const col_off: comptime_int = tc * frag_cols;
                            const col_base = if (col_off == 0) coord.col else coord.col.add(col_off);
                            const v_src = self.frags[tr][tc][r].rvalue();
                            const v_dst = if (dst_scalar == scalar) v_src else v_src.to(.vec(dst_scalar, 4));
                            inline for (0..elem_cols) |j| {
                                const j_int: comptime_int = j;
                                const c_idx = if (j_int == 0) col_base else col_base.add(j_int);
                                var if_col = b.openIf(c_idx.lt(max_c));
                                {
                                    row_base.store(c_idx, v_dst.at(j_int));
                                    if_col.close();
                                }
                            }
                        }
                        if_row.close();
                    }
                }
            }
        }

        /// Row-wise max reduction across all `tile_cols` fragments and across
        /// the 4 lanes sharing each row (`simdShuffleXor(..., 1)` + `simdShuffleXor(..., 8)`),
        /// accumulating into `row_acc[tr * 2 + r]`. Works for both SSA values
        /// and `b.local` references in `row_acc`.
        pub fn rowReduceMax(self: Self, b: *Builder, row_acc: *[rows_per_thread]Value) void {
            comptime {
                if (scalar == .bfloat) @compileError("dsl/metal/nax: rowReduceMax requires .float or .half (no bfloat simd_shuffle_xor)");
            }
            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    var v = self.frags[tr][0][r].rvalue();
                    inline for (1..tile_cols) |tc| {
                        v = b.max(v, self.frags[tr][tc][r].rvalue());
                    }
                    const thr = b.max(b.max(v.x(), v.y()), b.max(v.z(), v.w()));
                    const qgr = b.max(thr, b.simdShuffleXor(thr, 1));
                    const sgr = b.max(qgr, b.simdShuffleXor(qgr, 8));
                    const idx = tr * elem_rows + r;
                    writeRowAcc(&row_acc[idx], b.max(row_acc[idx].rvalue(), sgr));
                }
            }
        }

        /// Row-wise sum reduction across all `tile_cols` fragments and across
        /// the 4 lanes sharing each row (`simdShuffleXor(..., 1)` + `simdShuffleXor(..., 8)`),
        /// accumulating into `row_acc[tr * 2 + r]`. Works for both SSA values
        /// and `b.local` references in `row_acc`.
        pub fn rowReduceSum(self: Self, b: *Builder, row_acc: *[rows_per_thread]Value) void {
            comptime {
                if (scalar == .bfloat) @compileError("dsl/metal/nax: rowReduceSum requires .float or .half (no bfloat simd_shuffle_xor)");
            }
            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    var v = self.frags[tr][0][r].rvalue();
                    inline for (1..tile_cols) |tc| {
                        v = v.add(self.frags[tr][tc][r].rvalue());
                    }
                    const thr = v.x().add(v.y()).add(v.z().add(v.w()));
                    const qgr = thr.add(b.simdShuffleXor(thr, 1));
                    const sgr = qgr.add(b.simdShuffleXor(qgr, 8));
                    const idx = tr * elem_rows + r;
                    writeRowAcc(&row_acc[idx], row_acc[idx].rvalue().add(sgr));
                }
            }
        }

        /// Multiplies every element of row `r` by `scales[r]` in place.
        pub fn scaleRows(self: Self, b: *Builder, scales: *const [rows_per_thread]Value) void {
            inline for (0..tile_rows) |tr| {
                inline for (0..elem_rows) |r| {
                    const s = b.convert(scales[tr * elem_rows + r].rvalue(), vec4_type);
                    inline for (0..tile_cols) |tc| {
                        self.frags[tr][tc][r].assign(self.frags[tr][tc][r].rvalue().mul(s));
                    }
                }
            }
        }

        /// Multiplies every element in the tile by scalar `factor` in place.
        pub fn scale(self: Self, b: *Builder, factor: anytype) void {
            const f = b.convert(b.lift(factor), vec4_type);
            inline for (0..tile_rows) |tr| {
                inline for (0..tile_cols) |tc| {
                    inline for (0..elem_rows) |r| {
                        self.frags[tr][tc][r].assign(self.frags[tr][tc][r].rvalue().mul(f));
                    }
                }
            }
        }

        /// Tile multiply-accumulate: `c_tile += a_tile @ op(b_tile)` in `16x32x16`
        /// NAX MMAs (`tile_cols` must be even). Matches MLX's `tile_matmad_nax`.
        pub fn matmulAccum(c_tile: Self, b: *Builder, a_tile: anytype, b_tile: anytype, comptime opts: NaxMmaOpts) void {
            const ATile = @TypeOf(a_tile);
            const BTile = @TypeOf(b_tile);
            const TM = tile_rows;
            const TN = tile_cols;
            const TNb = if (opts.transpose_b) BTile.rows_per_tile else BTile.cols_per_tile;
            const TK = if (opts.transpose_b) BTile.cols_per_tile else BTile.rows_per_tile;
            comptime {
                if (ATile.rows_per_tile != TM) @compileError("dsl/metal/nax: matmulAccum M dimensions do not match");
                if (TNb != TN) @compileError("dsl/metal/nax: matmulAccum N dimensions do not match");
                if (ATile.cols_per_tile != TK) @compileError("dsl/metal/nax: matmulAccum K dimensions do not match");
                if (TN % 2 != 0) @compileError("dsl/metal/nax: matmulAccum requires even tile_cols");
            }

            inline for (0..TM) |mm| {
                inline for (0..TN / 2) |n2| {
                    const nn = n2 * 2;
                    inline for (0..TK) |kk| {
                        const a0 = a_tile.getFrag(mm, kk);
                        const b0 = if (opts.transpose_b) b_tile.getFrag(nn, kk) else b_tile.getFrag(kk, nn);
                        const b1 = if (opts.transpose_b) b_tile.getFrag(nn + 1, kk) else b_tile.getFrag(kk, nn + 1);
                        const c0, const c1 = b.naxMultiplyAccumulate16x32x16(
                            a0,
                            b0,
                            b1,
                            c_tile.getFrag(mm, nn),
                            c_tile.getFrag(mm, nn + 1),
                            opts,
                        );
                        c_tile.setFrag(mm, nn, c0);
                        c_tile.setFrag(mm, nn + 1, c1);
                    }
                }
            }
        }
    };
}

test "NaxTile loads, MMA, row reductions and stores" {
    const ctx = try builder.testContext();
    defer ctx.deinit();
    var b = Builder.open(std.testing.allocator, ctx, "k", .{});
    defer b.deinit();
    const a = try b.declareArgs(.{
        .q = .{ .buffer = .{ .type = .bfloat, .const_ = true } },
        .k = .{ .threadgroup = .bfloat },
        .out = .{ .buffer = .{ .type = .bfloat } },
        .stride = .{ .constant = .int },
        .max_rows = .{ .constant = .int },
        .max_cols = .{ .constant = .int },
        .lane = .{ .thread_index_in_simdgroup = .ushort },
    });

    const coord = NaxCoord.compute(&b, a.lane);

    const q_tile = NaxTile(.bfloat, 1, 1).initUndefined(&b);
    q_tile.load(&b, a.q, a.stride, coord, .{ .vec4 = true });
    q_tile.loadRows(&b, a.q, a.stride, a.max_rows, coord);
    q_tile.loadSafe(&b, a.q, a.stride, a.max_rows, a.max_cols, coord);

    const k_tile = NaxTile(.bfloat, 2, 1).initUndefined(&b);
    k_tile.load(&b, a.k, 72, coord, .{ .vec4 = false });

    const s_tile = NaxTile(.float, 1, 2).initZero(&b);
    s_tile.clear();
    s_tile.matmulAccum(&b, q_tile, k_tile, .{ .transpose_b = true });

    s_tile.scale(&b, 0.125);
    var row_max = [2]Value{ b.constant(.float, -1.0e38), b.constant(.float, -1.0e38) };
    s_tile.rowReduceMax(&b, &row_max);
    var row_sum = [2]Value{ b.local(.float, 0.0), b.local(.float, 0.0) };
    s_tile.rowReduceSum(&b, &row_sum);
    s_tile.scaleRows(&b, &row_sum);

    s_tile.store(&b, a.out, a.stride, coord, .{ .vec4 = true });
    s_tile.store(&b, a.out, a.stride, coord, .{ .vec4 = false });
    s_tile.storeRows(&b, a.out, a.stride, a.max_rows, coord);
    s_tile.storeSafe(&b, a.out, a.stride, a.max_rows, a.max_cols, coord);

    const ir = try b.finish();
    defer std.testing.allocator.free(ir);
    try builder.expectContains(ir, &.{
        "air.nax_matrix_16x32x16_multiply_accumulate",
        "false, true fastmath<fast> : vector<8xbf16>, vector<16xbf16>, vector<16xf32> -> vector<16xf32>",
        "air.simd_shuffle_xor",
        "air.convert",
        "vector<4xf32> to vector<4xbf16>",
        "llvm.shufflevector",
    });
}

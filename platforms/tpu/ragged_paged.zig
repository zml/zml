const std = @import("std");

const mlir = @import("mlir");
const mtt = @import("dsl/mosaic_tpu/builder");

pub const Cfg = struct {
    // Shapes that vary at compile-of-kernel time.
    num_q_tokens: i64,
    num_q_heads: i64,
    num_kv_heads: i64,
    head_dim: i64,
    total_num_pages: i64,
    page_size: i64,
    max_num_seqs: i64,
    pages_per_seq: i64,
    /// When true, `page_indices` stays in HBM (padded to `pageTableStride()` along dim 1) and
    /// each sequence's page table row is DMA'd into a single-sequence SMEM scratch buffer on
    /// sequence transitions. Prevents SMEM overflow at large `max_num_seqs * pages_per_seq`.
    page_indices_in_hbm: bool = false,
    pages_per_seq_pad: i64 = 0,

    // Block-level tuning knobs.
    num_kv_pages_per_block: i64,
    num_queries_per_block: i64,

    // Element types.
    q_dtype: mtt.DType = .bf16,
    kv_dtype: mtt.DType = .bf16,

    // Numeric knobs.
    sm_scale: f32,
    mask_value: f32 = -2.38197633e+38,
    /// Pre-mask softcap: `qk = soft_cap * tanh(qk / soft_cap)`.
    soft_cap: ?f32 = null,
    /// K dequant scale applied right after `stridedLoadKv` (mirrors Pallas's
    /// `k.astype(f32) * k_scale → k.astype(q_dtype)`).
    k_scale: ?f32 = null,
    v_scale: ?f32 = null,

    /// Whether to mask keys beyond the current query row.
    is_causal: bool = true,

    /// Sliding-window mask added on top of the validity/causal mask: any
    /// `(row, col)` with `row - sliding_window >= col` is masked out. Mirrors
    /// `kernel.py:391-393` in causal mode.
    sliding_window: ?i64 = null,
    /// Optional per-(q_token, q_head) attention sink logits `[num_q_tokens, num_q_heads, 128] f32`.
    has_sink: bool = false,
    /// Optional relative position bias distance extent (`0` disables relative bias).
    /// Input layout is `[rel_chunks, num_q_tokens, num_q_heads, 128] f32`.
    rel_bias_extent: i64 = 0,
    rel_bias_padded_extent: i64 = 128,
    vmem_limit_bytes: ?i64 = null,

    // Derived shape helpers — keeps the body readable.
    pub fn numCombinedKvHeads(self: Cfg) i64 {
        return 2 * self.num_kv_heads;
    }
    pub fn numQHeadsPerKvHead(self: Cfg) i64 {
        return @divExact(self.num_q_heads, self.num_kv_heads);
    }
    pub fn numQHeadsPerBlk(self: Cfg) i64 {
        return self.num_q_heads;
    }
    pub fn numCombinedKvHeadsPerBlk(self: Cfg) i64 {
        return self.numCombinedKvHeads();
    }
    pub fn numKvHeadsPerBlk(self: Cfg) i64 {
        return @divExact(self.numCombinedKvHeadsPerBlk(), 2);
    }
    pub fn numQPerBlk(self: Cfg) i64 {
        return self.num_queries_per_block;
    }
    pub fn numKvPerBlk(self: Cfg) i64 {
        return self.num_kv_pages_per_block * self.page_size;
    }
    pub fn numHeadsBlks(self: Cfg) i64 {
        return @divExact(self.num_q_heads, self.numQHeadsPerBlk());
    }
    pub fn numQBlks(self: Cfg) i64 {
        return @divExact(self.num_q_tokens, self.numQPerBlk());
    }
    pub fn flashQRows(self: Cfg) i64 {
        return self.numQPerBlk() * self.numQHeadsPerKvHead();
    }
    pub fn flashKRows(self: Cfg) i64 {
        return self.numKvPerBlk();
    }

    /// Pallas's `get_dtype_packing(dtype) = 32 // bitwidth(dtype)`. Mirrors
    /// `kernel.py:get_dtype_packing` exactly.
    pub fn kvPackingFactor(self: Cfg) i64 {
        return switch (self.kv_dtype) {
            .i32, .f32 => 1,
            .i16, .f16, .bf16 => 2,
            .i8, .f8e4m3fn, .f8e5m2 => 4,
            else => std.debug.panic("ragged_paged: unsupported KV dtype {s}", .{@tagName(self.kv_dtype)}),
        };
    }
    /// Same packing rule applied to `q_dtype` — used by `fold_on_2nd_minor`
    /// to decide whether to cast q to f32 before the trailing-dim reshape.
    pub fn qPackingFactor(self: Cfg) i64 {
        return switch (self.q_dtype) {
            .f32 => 1,
            .f16, .bf16 => 2,
            else => std.debug.panic("ragged_paged: unsupported Q dtype {s}", .{@tagName(self.q_dtype)}),
        };
    }
    /// `kv_load_step = max(1, kv_packing // 2)` — number of (k, v) pairs the
    /// caller unpacks from a single `b` strided-load (Pallas's outer-loop step).
    pub fn kvLoadStep(self: Cfg) i64 {
        const p = self.kvPackingFactor();
        return @max(@as(i64, 1), @divFloor(p, 2));
    }
    pub fn kvFlatRows(self: Cfg) i64 {
        return self.num_kv_pages_per_block * self.page_size * self.numCombinedKvHeadsPerBlk();
    }
    pub fn kvFlatI32Rows(self: Cfg) i64 {
        return @divExact(self.kvFlatRows(), self.kvPackingFactor());
    }
    pub fn relBiasChunks(self: Cfg) i64 {
        return @max(@as(i64, 1), @divExact(self.rel_bias_padded_extent, 128));
    }
    pub fn pageTableStride(self: Cfg) i64 {
        return if (self.pages_per_seq_pad != 0) self.pages_per_seq_pad else self.pages_per_seq;
    }
};

fn maskedStoreLM(
    k: *mtt.Builder,
    ref: mtt.Value,
    val: mtt.Value,
    kv_head_idx_idx: mtt.Value,
    start: mtt.Value,
    end: mtt.Value,
    group: i64,
) void {
    const shape = val.shape().constSlice();
    const iota = k.iota(shape, .i32, &.{0});
    const iota_div = k.divFloor(iota, @as(i32, @intCast(group)));
    const ge = k.cmpi(.sge, iota_div, k.broadcastTo(start, shape));
    const lt = k.cmpi(.slt, iota_div, k.broadcastTo(end, shape));
    const mask = k.andi(ge, lt);
    const slot_shape = [_]i64{ 1, shape[0], shape[1] };
    const val_3d = k.shapeCast(val, &slot_shape);
    const mask_3d = k.shapeCast(mask, &slot_shape);
    k.refStoreOpts(ref, val_3d, &.{ kv_head_idx_idx, k.constIndex(0), k.constIndex(0) }, .{ .mask = mask_3d, .strides = &.{} });
}

/// `pltpu.store(acc_ref, val, mask=…)` — group=1 so no floor-div.
fn maskedStoreAcc(
    k: *mtt.Builder,
    ref: mtt.Value,
    val: mtt.Value,
    q_head_offset_idx: mtt.Value,
    start: mtt.Value,
    end: mtt.Value,
) void {
    const shape = val.shape().constSlice();
    const iota = k.iota(shape, .i32, &.{0});
    const ge = k.cmpi(.sge, iota, k.broadcastTo(start, shape));
    const lt = k.cmpi(.slt, iota, k.broadcastTo(end, shape));
    const mask = k.andi(ge, lt);
    k.refStoreOpts(ref, val, &.{ k.constIndex(0), q_head_offset_idx, k.constIndex(0) }, .{ .mask = mask, .strides = &.{} });
}

/// `MultiPageAsyncCopyDescriptor.__init__` — `tpu.memref_slice → squeeze
/// → enqueue_dma` chain for one multi-page async KV block copy.
fn createKvAsyncCopyDescriptors(
    k: *mtt.Builder,
    cfg: Cfg,
    a: anytype,
    heads_blk_idx: mtt.Value, // i32
    seq_idx: mtt.Value, // i32
    kv_blk_idx: mtt.Value, // i32 — the block-relative page index
    buf_idx: mtt.Value, // i32
) void {
    const c0 = k.constant(.i32, 0);
    const start_kv_page_idx = k.muli(kv_blk_idx, k.constant(.i32, cfg.num_kv_pages_per_block));
    const kv_at_seq = k.scalarLoad(a.kv_lens, &.{k.toIndex(seq_idx)});
    const end_kv_page_idx = k.minsi(
        k.divsi(k.addi(kv_at_seq, k.constant(.i32, cfg.page_size - 1)), k.constant(.i32, cfg.page_size)),
        k.constant(.i32, cfg.pages_per_seq),
    );
    const heads_start = k.muli(heads_blk_idx, k.constant(.i32, cfg.numCombinedKvHeadsPerBlk()));
    const sem = k.semAt(a.sems, &.{buf_idx});

    if (comptime @hasField(@TypeOf(a), "seq_pages_smem")) {
        const prev_seq = k.scalarLoad(a.loaded_seq_smem, &.{k.constIndex(0)});
        var need_load = k.openIf(k.cmpi(.ne, seq_idx, prev_seq));
        {
            const p_sem = k.semAt(a.page_sem, &.{c0});
            const stride = cfg.pageTableStride();
            const p_src = k.memRefAt(a.page_indices, &.{ seq_idx, c0 }, &.{stride}, &.{});
            const p_dst = k.memRefAt(a.seq_pages_smem, &.{c0}, &.{stride}, &.{});
            k.enqueueDma(p_src, p_dst, p_sem, .{});
            k.waitDma2(p_sem, p_src, p_dst, .{});
            k.scalarStore(a.loaded_seq_smem, seq_idx, &.{k.constIndex(0)});
            need_load.close();
        }
    }

    const pages_per_blk: usize = @intCast(cfg.num_kv_pages_per_block);
    for (0..pages_per_blk) |pu| {
        const p_c = k.constant(.i32, @as(i64, @intCast(pu)));
        const page_idx = if (pu == 0) start_kv_page_idx else k.addi(start_kv_page_idx, p_c);
        const within = k.cmpi(.slt, page_idx, end_kv_page_idx);
        if (pu == 0) {
            const page_idx_safe = k.select(within, page_idx, c0);
            const page_table = if (comptime @hasField(@TypeOf(a), "seq_pages_smem"))
                k.scalarLoad(a.seq_pages_smem, &.{k.toIndex(page_idx_safe)})
            else
                k.scalarLoad(a.page_indices, &.{ k.toIndex(seq_idx), k.toIndex(page_idx_safe) });
            const src0 = k.memRefSlice(a.kv_pages, &.{ c0, c0, heads_start, c0 }, &.{ cfg.total_num_pages, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
            const src = k.memRefAt(src0, &.{ page_table, c0, c0, c0 }, &.{ cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
            const dst = k.memRefAt(a.kv_bufs, &.{ buf_idx, p_c, c0, c0, c0 }, &.{ cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
            k.enqueueDma(src, dst, sem, .{});
        } else {
            var if_w = k.openIf(within);
            {
                const page_table = if (comptime @hasField(@TypeOf(a), "seq_pages_smem"))
                    k.scalarLoad(a.seq_pages_smem, &.{k.toIndex(page_idx)})
                else
                    k.scalarLoad(a.page_indices, &.{ k.toIndex(seq_idx), k.toIndex(page_idx) });
                const src0 = k.memRefSlice(a.kv_pages, &.{ c0, c0, heads_start, c0 }, &.{ cfg.total_num_pages, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
                const src = k.memRefAt(src0, &.{ page_table, c0, c0, c0 }, &.{ cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
                const dst = k.memRefAt(a.kv_bufs, &.{ buf_idx, p_c, c0, c0, c0 }, &.{ cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
                k.enqueueDma(src, dst, sem, .{});
                if_w.close();
            }
        }
    }
}

fn waitKvDma(
    k: *mtt.Builder,
    cfg: Cfg,
    a: anytype,
    heads_blk_idx: mtt.Value,
    seq_idx: mtt.Value,
    kv_blk_idx: mtt.Value,
    buf_idx: mtt.Value,
) void {
    const c0 = k.constant(.i32, 0);
    const start_kv_page_idx = k.muli(kv_blk_idx, k.constant(.i32, cfg.num_kv_pages_per_block));
    const kv_at_seq = k.scalarLoad(a.kv_lens, &.{k.toIndex(seq_idx)});
    const end_kv_page_idx = k.minsi(
        k.divsi(k.addi(kv_at_seq, k.constant(.i32, cfg.page_size - 1)), k.constant(.i32, cfg.page_size)),
        k.constant(.i32, cfg.pages_per_seq),
    );
    const heads_start = k.muli(heads_blk_idx, k.constant(.i32, cfg.numCombinedKvHeadsPerBlk()));
    const sem = k.semAt(a.sems, &.{buf_idx});
    const src0 = k.memRefSlice(a.kv_pages, &.{ c0, c0, heads_start, c0 }, &.{ cfg.total_num_pages, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
    const src = k.memRefAt(src0, &.{ c0, c0, c0, c0 }, &.{ cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});

    const pages_per_blk: usize = @intCast(cfg.num_kv_pages_per_block);
    for (0..pages_per_blk) |pu| {
        const p_c = k.constant(.i32, @as(i64, @intCast(pu)));
        const dst = k.memRefAt(a.kv_bufs, &.{ buf_idx, p_c, c0, c0, c0 }, &.{ cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
        if (pu == 0) {
            k.waitDma2(sem, src, dst, .{});
        } else {
            const page_idx = k.addi(start_kv_page_idx, p_c);
            var if_w = k.openIf(k.cmpi(.slt, page_idx, end_kv_page_idx));
            {
                k.waitDma2(sem, src, dst, .{});
                if_w.close();
            }
        }
    }
}

const KvPair = struct { k: mtt.Value, v: mtt.Value };

/// Mirrors Pallas's `b_ref[b_start::b_step, :]` lowering:
///   - `b_step == 1` → `vector.load` (the slice is contiguous).
///   - `last_dim ≤ 128` and `b_step > 1` → `tpu.strided_load`.
///   - `last_dim > 128` → per-row `vector.load` + `tpu.concatenate`
///     (`jnp.stack([ref[start + i*step, :] for i in range(num_rows)])`).
fn loadStridedOrStack(
    k: *mtt.Builder,
    ref: mtt.Value,
    total_rows: i64,
    start_row: i64,
    stride: i32,
    out_rows: i64,
    out_last_dim: i64,
) mtt.Value {
    _ = total_rows;
    if (stride == 1) {
        return k.vectorLoadShape(ref, &.{ k.constIndex(start_row), k.constIndex(0) }, &.{ out_rows, out_last_dim });
    }
    if (out_last_dim <= 128) {
        return k.stridedLoadShape(ref, &.{ k.constIndex(start_row), k.constIndex(0) }, &.{ stride, 1 }, &.{ out_rows, out_last_dim });
    }
    const rows_count: usize = @intCast(out_rows);
    const rows = k.arena.allocator().alloc(mtt.Value, rows_count) catch @panic("loadStridedOrStack OOM");
    for (0..rows_count) |i| {
        const row_idx: i64 = start_row + @as(i64, @intCast(i)) * @as(i64, stride);
        rows[i] = k.vectorLoadShape(ref, &.{ k.constIndex(row_idx), k.constIndex(0) }, &.{ 1, out_last_dim });
    }
    return k.concatenate(rows, 0);
}

/// Pallas's `broadcast_to_shape(arr, shape)` — emit `tpu.concatenate` of
/// `shape[1] / arr.shape[1]` copies when expanding axis 1 (e.g.,
/// `<flash_q, 128>` → `<flash_q, head_dim>` for `head_dim > 128`).
fn broadcastToShape(k: *mtt.Builder, arr: mtt.Value, shape: []const i64) mtt.Value {
    const arr_shape = arr.shape();
    std.debug.assert(arr_shape.len == 2 and shape.len == 2);
    if (arr_shape.get(1) == shape[1]) return arr;
    std.debug.assert(arr_shape.get(0) == shape[0]);
    std.debug.assert(@mod(shape[1], arr_shape.get(1)) == 0);
    const repeats: usize = @intCast(@divExact(shape[1], arr_shape.get(1)));
    const sources = k.arena.allocator().alloc(mtt.Value, repeats) catch @panic("broadcastToShape OOM");
    for (sources) |*s| s.* = arr;
    return k.concatenate(sources, 1);
}

/// `strided_load_kv(ref, kv_head_chunk_idx * 2, num_combined_kv_heads_per_blk)`
/// — full Pallas parity.
///
/// - `packing == 1` (i32/f32): two strided loads in original dtype.
/// - `packing == 2` bf16: special-case shli + and + tpu.bitcast(f32) + truncf.
/// - `packing == 2` f16/i16, `packing == 4` (i8/u8/f8): generic shrui + trunci
///   + tpu.bitcast unpack producing `kv_load_step` (k, v) pairs.
fn stridedLoadKv(
    k: *mtt.Builder,
    cfg: Cfg,
    a: anytype,
    buf_idx: mtt.Value,
    kv_head_chunk_idx: i64,
) []const KvPair {
    const packing = cfg.kvPackingFactor();
    const start: i64 = kv_head_chunk_idx * 2;
    const step: i32 = @intCast(cfg.numCombinedKvHeadsPerBlk());

    const dst0 = k.memRefSlice(a.kv_bufs, &.{ buf_idx, k.constant(.i32, 0), k.constant(.i32, 0), k.constant(.i32, 0), k.constant(.i32, 0) }, &.{ 1, cfg.num_kv_pages_per_block, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim }, &.{});
    const dst1 = k.memRefSqueeze(dst0, &.{ cfg.num_kv_pages_per_block, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim });
    const flat = k.memRefReshape(dst1, &.{ cfg.kvFlatRows(), cfg.head_dim });

    if (packing == 1) {
        const k_v = loadStridedOrStack(k, flat, cfg.kvFlatRows(), start, step, cfg.flashKRows(), cfg.head_dim);
        const v_v = loadStridedOrStack(k, flat, cfg.kvFlatRows(), start + 1, step, cfg.flashKRows(), cfg.head_dim);
        const result = k.arena.allocator().alloc(KvPair, 1) catch @panic("stridedLoadKv OOM");
        result[0] = .{ .k = k_v, .v = v_v };
        return result;
    }

    std.debug.assert(packing == 2 or packing == 4 or packing == 8);
    std.debug.assert(@mod(step, packing) == 0);

    const ref_i32 = k.memRefBitcastShape(flat, &.{ cfg.kvFlatI32Rows(), cfg.head_dim }, .i32);
    const b_stride: i32 = @intCast(@divExact(cfg.numCombinedKvHeadsPerBlk(), packing));
    const b_start: i64 = @divExact(start, packing);
    const b = loadStridedOrStack(k, ref_i32, cfg.kvFlatI32Rows(), b_start, b_stride, cfg.flashKRows(), cfg.head_dim);

    const splat_shape = &[_]i64{ cfg.flashKRows(), cfg.head_dim };

    if (cfg.kv_dtype == .bf16) {
        const bk = k.shli(b, k.splat(@as(i32, 16), splat_shape, .i32));
        const bv = k.andi(b, k.splat(@as(i32, @bitCast(@as(u32, 0xFFFF0000))), splat_shape, .i32));
        const k_v = k.arithTruncf(bk.bitCast(.f32), cfg.kv_dtype);
        const v_v = k.arithTruncf(bv.bitCast(.f32), cfg.kv_dtype);
        const result = k.arena.allocator().alloc(KvPair, 1) catch @panic("stridedLoadKv OOM");
        result[0] = .{ .k = k_v, .v = v_v };
        return result;
    }

    const bitwidth: i64 = @divExact(@as(i64, 32), packing);
    const trunc_dtype: mtt.DType = switch (bitwidth) {
        16 => .i16,
        8 => .i8,
        else => std.debug.panic("ragged_paged: unsupported packing bitwidth {d}", .{bitwidth}),
    };
    const kv_load_step: usize = @intCast(cfg.kvLoadStep());
    const result = k.arena.allocator().alloc(KvPair, kv_load_step) catch @panic("stridedLoadKv OOM");
    var i: usize = 0;
    while (i < kv_load_step) : (i += 1) {
        const shift_k: i32 = @intCast(@as(i64, @intCast(i)) * 2 * bitwidth);
        const shift_v: i32 = @intCast((@as(i64, @intCast(i)) * 2 + 1) * bitwidth);
        const bk = k.shrui(b, k.splat(shift_k, splat_shape, .i32));
        const bv = k.shrui(b, k.splat(shift_v, splat_shape, .i32));
        const bk_trunc = k.trunci(bk, trunc_dtype);
        const bv_trunc = k.trunci(bv, trunc_dtype);
        result[i] = .{
            .k = bk_trunc.bitCast(cfg.kv_dtype),
            .v = bv_trunc.bitCast(cfg.kv_dtype),
        };
    }
    return result;
}

fn addRelBias(
    k: *mtt.Builder,
    cfg: Cfg,
    a: anytype,
    qk: mtt.Value,
    row_offset: mtt.Value,
    kv_len_start: mtt.Value,
    q_head_idx: i64,
) mtt.Value {
    if (comptime !@hasField(@TypeOf(a), "rel_bias")) return qk;
    if (cfg.rel_bias_extent <= 0) return qk;

    const flash_q: i64 = cfg.flashQRows();
    const flash_k: i64 = cfg.flashKRows();
    const num_q_per_blk: i64 = cfg.numQPerBlk();
    const num_q_heads_per_kv_head: i64 = cfg.numQHeadsPerKvHead();
    const c0 = k.constant(.i32, 0);
    const c1 = k.constant(.i32, 1);
    const c128 = k.constant(.i32, 128);
    const zero_128 = k.zeros(&.{ flash_q, 128 }, .i32);
    const c127_128 = k.splat(@as(i32, 127), &.{ flash_q, 128 }, .i32);
    const c128_128 = k.splat(@as(i32, 128), &.{ flash_q, 128 }, .i32);
    const extent_128 = k.splat(@as(i32, @intCast(cfg.rel_bias_extent)), &.{ flash_q, 128 }, .i32);
    const row_q_128 = k.divFloor(k.iota(&.{ flash_q, 128 }, .i32, &.{0}), @as(i32, @intCast(num_q_heads_per_kv_head)));
    const row_ids_128 = k.addi(k.broadcastTo(row_offset, &.{ flash_q, 128 }), row_q_128);
    const lane_iota_128 = k.iota(&.{ flash_q, 128 }, .i32, &.{1});

    const col_blocks: usize = @intCast(@divCeil(flash_k, 128));
    const parts = k.arena.allocator().alloc(mtt.Value, col_blocks) catch @panic("addRelBias OOM");
    for (0..col_blocks) |cb_idx| {
        const cb: i64 = @intCast(cb_idx);
        const cols_this = @min(@as(i64, 128), flash_k - cb * 128);
        const col_base = if (cb == 0) kv_len_start else k.addi(kv_len_start, k.constant(.i32, cb * 128));
        const min_dist = k.subi(row_offset, k.addi(col_base, k.constant(.i32, cols_this - 1)));
        const max_dist = k.subi(k.addi(row_offset, k.constant(.i32, num_q_per_blk - 1)), col_base);
        const c_start_raw = k.divsi(k.maxsi(min_dist, c0), c128);
        const c_end_raw = k.select(
            k.cmpi(.slt, max_dist, c0),
            c0,
            k.addi(k.divsi(max_dist, c128), c1),
        );
        const c_end = k.minsi(c_end_raw, k.constant(.i32, cfg.relBiasChunks()));
        const c_start = k.minsi(c_start_raw, c_end);

        const col_ids_128 = k.addi(k.broadcastTo(col_base, &.{ flash_q, 128 }), lane_iota_128);
        const dist_128 = k.subi(row_ids_128, col_ids_128);

        var loop = k.openFor(c_start, c_end, c1, .{k.zeros(&.{ flash_q, 128 }, .f32)});
        {
            const c = loop.iv;
            const bias_acc = loop.carried[0];
            const chunk_base = k.muli(c, c128);
            const local_idx = k.subi(dist_128, k.broadcastTo(chunk_base, &.{ flash_q, 128 }));
            const in_chunk = k.andi(
                k.andi(k.cmpi(.sge, local_idx, zero_128), k.cmpi(.slt, local_idx, c128_128)),
                k.cmpi(.slt, dist_128, extent_128),
            );
            const clipped = k.minsi(k.maxsi(local_idx, zero_128), c127_128);
            const rel_slice_4d = k.memRefSlice(
                a.rel_bias,
                &.{ c, c0, c0, c0 },
                &.{ 1, num_q_per_blk, cfg.numQHeadsPerBlk(), 128 },
                &.{},
            );
            const rel_slice_3d = k.memRefSqueeze(rel_slice_4d, &.{ num_q_per_blk, cfg.numQHeadsPerBlk(), 128 });
            const chunk_3d = k.vectorLoadShape(
                rel_slice_3d,
                &.{ k.constIndex(0), k.constIndex(q_head_idx), k.constIndex(0) },
                &.{ num_q_per_blk, num_q_heads_per_kv_head, 128 },
            );
            const chunk_2d = k.shapeCast(chunk_3d, &.{ flash_q, 128 });
            const gathered = k.dynamicGather(chunk_2d, clipped, &.{1});
            const next_bias = k.select(in_chunk, k.addf(bias_acc, gathered), bias_acc);
            loop.yield(.{next_bias});
        }
        parts[cb_idx] = if (cols_this == 128)
            loop.results[0]
        else
            k.vectorExtractStridedSlice(loop.results[0], &.{ 0, 0 }, &.{ flash_q, cols_this }, &.{ 1, 1 });
    }
    const total_bias = if (col_blocks == 1) parts[0] else k.concatenate(parts, 1);
    return k.addf(qk, total_bias);
}

/// `flash_attention(q, k, v, ...)` — one online-softmax step over `num_kv_per_blk`
/// keys.
fn flashAttention(
    k: *mtt.Builder,
    cfg: Cfg,
    a: anytype,
    q: mtt.Value,
    kv_k: mtt.Value,
    v: mtt.Value,
    /// Element type of `kv_k` as currently held — equal to `cfg.kv_dtype`
    /// unless `cfg.k_scale` was applied upstream (then `cfg.q_dtype`).
    /// Used for the masked-zero round-trip Pallas's `.astype(k.dtype)` does.
    k_input_dtype: mtt.DType,
    /// Same role as `k_input_dtype`, for `v`.
    v_input_dtype: mtt.DType,
    kv_head_idx: i64,
    q_head_idx: i64,
    kv_blk_idx: mtt.Value,
    is_first_kv_blk: mtt.Value,
    kv_len: mtt.Value,
    q_start: mtt.Value,
    q_end: mtt.Value,
    q_len: mtt.Value,
    q_len_start: mtt.Value,
) void {
    const flash_q: i64 = cfg.flashQRows();
    const flash_k: i64 = cfg.flashKRows();
    const head_dim: i64 = cfg.head_dim;
    const num_q_per_blk: i64 = cfg.numQPerBlk();
    const num_q_heads_per_kv_head: i64 = cfg.numQHeadsPerKvHead();

    const kv_len_start = k.muli(kv_blk_idx, k.constant(.i32, cfg.numKvPerBlk()));

    const kv_mask = k.cmpi(
        .slt,
        k.iota(&.{ flash_k, head_dim }, .i32, &.{0}),
        k.broadcastTo(k.subi(kv_len, kv_len_start), &.{ flash_k, head_dim }),
    );
    const k_zeroed = k.select(kv_mask, kv_k.to(.f32), k.zeros(&.{ flash_k, head_dim }, .f32)).to(k_input_dtype);
    const v_zeroed = k.select(kv_mask, v.to(.f32), k.zeros(&.{ flash_k, head_dim }, .f32)).to(v_input_dtype);

    k.traceStart(10, "nd,md->nm");
    const qk_raw = k.matmulOpts(
        q,
        k_zeroed,
        k.zeros(&.{ flash_q, flash_k }, .f32),
        .{ .dimension_numbers = k.dotDimensionNumbers(&.{1}, &.{1}, &.{0}, &.{0}, &.{ 0, 0, 1, 0 }, &.{}, &.{}) },
    );
    k.traceStop();
    var qk = k.mulf(qk_raw, k.splat(cfg.sm_scale, &.{ flash_q, flash_k }, .f32));

    const store_start = k.maxsi(k.subi(q_start, q_len_start), k.constant(.i32, 0));
    const store_end = k.minsi(k.subi(q_end, q_len_start), k.constant(.i32, num_q_per_blk));

    const row_offset = k.subi(k.addi(k.subi(kv_len, q_len), q_len_start), q_start);
    if (cfg.rel_bias_extent > 0) {
        qk = addRelBias(k, cfg, a, qk, row_offset, kv_len_start, q_head_idx);
    }
    const row_iota = k.iota(&.{ flash_q, flash_k }, .i32, &.{0});
    const row_q = k.divFloor(row_iota, @as(i32, @intCast(num_q_heads_per_kv_head)));
    const row_ids = k.addi(k.broadcastTo(row_offset, &.{ flash_q, flash_k }), row_q);
    const col_ids = k.addi(
        k.broadcastTo(kv_len_start, &.{ flash_q, flash_k }),
        k.iota(&.{ flash_q, flash_k }, .i32, &.{1}),
    );
    var score_mask = if (cfg.is_causal)
        k.cmpi(.slt, row_ids, col_ids)
    else
        // `row_ids < row_ids` is an all-false mask with the same bool shape
        // as the causal mask; sliding-window masking can still be OR-ed below.
        k.cmpi(.slt, row_ids, row_ids);
    if (cfg.sliding_window) |sw| {
        const sw_splat = k.splat(@as(i32, @intCast(sw)), &.{ flash_q, flash_k }, .i32);
        const window_mask = k.cmpi(.sge, k.subi(row_ids, sw_splat), col_ids);
        score_mask = k.ori(score_mask, window_mask);
    }
    if (cfg.soft_cap) |sc| {
        const sc_splat = k.splat(sc, &.{ flash_q, flash_k }, .f32);
        qk = k.mulf(sc_splat, k.tanh(k.divf(qk, sc_splat)));
    }
    const qk_masked = k.addf(
        qk,
        k.select(score_mask, k.splat(cfg.mask_value, &.{ flash_q, flash_k }, .f32), k.zeros(&.{ flash_q, flash_k }, .f32)),
    );

    // jnp.max → maximumf (NaN-propagating).
    const m_curr_v = k.multiReduction(.maximumf, qk_masked, k.splat(@as(f32, -std.math.inf(f32)), &.{flash_q}, .f32), &.{1});
    const m_curr_2d = k.shapeCast(m_curr_v, &.{ flash_q, 1 });
    const s_curr = k.exp(k.subf(qk_masked, k.broadcastTo(m_curr_2d, &.{ flash_q, flash_k })));

    const qkv = k.matmulOpts(
        s_curr,
        v_zeroed,
        k.zeros(&.{ flash_q, head_dim }, .f32),
        .{ .dimension_numbers = k.dotDimensionNumbers(&.{1}, &.{0}, &.{0}, &.{1}, &.{ 0, 0, 1, 1 }, &.{}, &.{}) },
    );

    // Pallas hardcodes the m/l-ref trailing dim to 128 (the TPU lane width)
    // regardless of `head_dim`. Broadcast m/l values to `head_dim` only
    // immediately before mixing with `qkv` / `o_curr`.
    const lm_lane: i64 = 128;

    const m_curr_bc = k.broadcastTo(m_curr_2d, &.{ flash_q, lm_lane });
    const l_curr_v = k.multiReduction(.add, s_curr, k.zeros(&.{flash_q}, .f32), &.{1});
    const l_curr_bc = k.broadcastTo(k.shapeCast(l_curr_v, &.{ flash_q, 1 }), &.{ flash_q, lm_lane });

    const head_l_ref_idx = k.constIndex(kv_head_idx);
    const m_prev_load = k.shapeCast(
        k.vectorLoadShape(a.m_ref, &.{ head_l_ref_idx, k.constIndex(0), k.constIndex(0) }, &.{ 1, flash_q, lm_lane }),
        &.{ flash_q, lm_lane },
    );
    const m_init = if (comptime @hasField(@TypeOf(a), "sink"))
        if (cfg.has_sink) blk: {
            const sink_3d = k.vectorLoadShape(
                a.sink,
                &.{ k.constIndex(0), k.constIndex(q_head_idx), k.constIndex(0) },
                &.{ num_q_per_blk, num_q_heads_per_kv_head, lm_lane },
            );
            break :blk k.shapeCast(sink_3d, &.{ flash_q, lm_lane });
        } else k.splat(@as(f32, -std.math.inf(f32)), &.{ flash_q, lm_lane }, .f32)
    else
        k.splat(@as(f32, -std.math.inf(f32)), &.{ flash_q, lm_lane }, .f32);
    const l_init = if (cfg.has_sink)
        k.splat(@as(f32, 1.0), &.{ flash_q, lm_lane }, .f32)
    else
        k.zeros(&.{ flash_q, lm_lane }, .f32);
    const m_prev = k.select(is_first_kv_blk, m_init, m_prev_load);
    const l_prev_load = k.shapeCast(
        k.vectorLoadShape(a.l_ref, &.{ head_l_ref_idx, k.constIndex(0), k.constIndex(0) }, &.{ 1, flash_q, lm_lane }),
        &.{ flash_q, lm_lane },
    );
    const l_prev = k.select(is_first_kv_blk, l_init, l_prev_load);

    const m_next = k.maximumf(m_prev, m_curr_bc);
    maskedStoreLM(k, a.m_ref, m_next, head_l_ref_idx, store_start, store_end, num_q_heads_per_kv_head);

    const alpha = k.exp(k.subf(m_prev, m_next));
    const beta = k.exp(k.subf(m_curr_bc, m_next));
    const l_alpha = k.mulf(alpha, l_prev);
    const l_next = k.addf(l_alpha, k.mulf(beta, l_curr_bc));
    const l_next_safe = k.select(
        k.cmpf(.oeq, l_next, k.zeros(&.{ flash_q, lm_lane }, .f32)),
        k.splat(@as(f32, 1.0), &.{ flash_q, lm_lane }, .f32),
        l_next,
    );
    maskedStoreLM(k, a.l_ref, l_next_safe, head_l_ref_idx, store_start, store_end, num_q_heads_per_kv_head);

    const q_head_idx_idx = k.constIndex(q_head_idx);
    const o_curr_3d = k.vectorLoadShape(a.acc_ref, &.{ k.constIndex(0), q_head_idx_idx, k.constIndex(0) }, &.{ num_q_per_blk, num_q_heads_per_kv_head, head_dim });
    const o_curr_pre = k.select(
        is_first_kv_blk,
        k.zeros(&.{ num_q_per_blk, num_q_heads_per_kv_head, head_dim }, .f32),
        o_curr_3d,
    );
    const o_curr = k.shapeCast(o_curr_pre, &.{ flash_q, head_dim });
    const l_alpha_bc = broadcastToShape(k, l_alpha, &.{ flash_q, head_dim });
    const beta_bc = broadcastToShape(k, beta, &.{ flash_q, head_dim });
    const l_next_safe_bc = broadcastToShape(k, l_next_safe, &.{ flash_q, head_dim });
    const out = k.divf(k.addf(k.mulf(l_alpha_bc, o_curr), k.mulf(beta_bc, qkv)), l_next_safe_bc);
    const out_3d = k.shapeCast(out, &.{ num_q_per_blk, num_q_heads_per_kv_head, head_dim });
    maskedStoreAcc(k, a.acc_ref, out_3d, q_head_idx_idx, store_start, store_end);
}

/// Emit the kernel body into a pre-opened `mtt.Builder`. The factory in
/// `zml/kernel/mosaic_tpu/mosaic_tpu.zig` opens the builder, calls this `run`, and finalizes the
/// IR with `b.finishOpts(&.{}, .{ .canonicalize = true })`.
pub fn run(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, false);
}

/// Variant with extra `.sink` and `.rel_bias` operands for attention sinks and
/// relative position biases.
pub fn runWithBias(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(b, cfg, true);
}

const KvBlockRange = struct { start: mtt.Value, end: mtt.Value };

/// Active `[start, end)` KV block range for `seq_idx` within query block `[q_blk_start, q_blk_end)`.
/// Skips causal-future blocks and pre-sliding-window blocks while guaranteeing at least one block
/// whenever `kv_len > 0` so every prefetched DMA is matched by a wait.
fn kvBlockRange(
    k: *mtt.Builder,
    cfg: Cfg,
    a: anytype,
    seq_idx: mtt.Value,
    q_blk_start: mtt.Value,
    q_blk_end: mtt.Value,
) KvBlockRange {
    const c0 = k.constant(.i32, 0);
    const c1 = k.constant(.i32, 1);
    const kv_per_blk = k.constant(.i32, cfg.numKvPerBlk());
    const kv_len = k.scalarLoad(a.kv_lens, &.{k.toIndex(seq_idx)});
    const full_end = k.divsi(k.addi(kv_len, k.constant(.i32, cfg.numKvPerBlk() - 1)), kv_per_blk);
    if (!cfg.is_causal and cfg.sliding_window == null) {
        return .{ .start = c0, .end = full_end };
    }
    const q_start = k.scalarLoad(a.cu_q_lens, &.{k.toIndex(seq_idx)});
    const q_end = k.scalarLoad(a.cu_q_lens, &.{k.toIndex(k.addi(seq_idx, c1))});
    const q_len = k.subi(q_end, q_start);
    const overlap_start = k.maxsi(q_start, q_blk_start);
    const overlap_end = k.minsi(q_end, q_blk_end);
    const q_base = k.subi(kv_len, q_len);
    const min_row_id = k.addi(q_base, k.subi(overlap_start, q_start));
    const max_row_id = k.addi(q_base, k.subi(k.subi(overlap_end, c1), q_start));
    const eff_end_tok = if (cfg.is_causal)
        k.minsi(kv_len, k.maxsi(c0, k.addi(max_row_id, c1)))
    else
        kv_len;
    const eff_end_raw = k.divsi(k.addi(eff_end_tok, k.constant(.i32, cfg.numKvPerBlk() - 1)), kv_per_blk);
    const has_kv = k.cmpi(.sgt, kv_len, c0);
    const blk_end = k.select(has_kv, k.maxsi(c1, eff_end_raw), c0);
    const blk_start = if (cfg.sliding_window) |sw| blk: {
        const eff_start_tok = k.maxsi(c0, k.addi(k.subi(min_row_id, k.constant(.i32, sw)), c1));
        const raw_start = k.divsi(eff_start_tok, kv_per_blk);
        break :blk k.select(has_kv, k.minsi(raw_start, k.subi(blk_end, c1)), c0);
    } else c0;
    return .{ .start = blk_start, .end = blk_end };
}

fn runImpl(b: *mtt.Builder, cfg: Cfg, comptime with_bias: bool) mtt.FinishError!void {
    if (cfg.page_indices_in_hbm) {
        return runBody(b, cfg, with_bias, true);
    }
    return runBody(b, cfg, with_bias, false);
}

fn runBody(b: *mtt.Builder, cfg: Cfg, comptime with_bias: bool, comptime hbm_page_indices: bool) mtt.FinishError!void {
    const q_transform: []const mtt.ArgSpec.TransformReturn = &.{
        .{ .program_id = 1 },
        .{ .program_id = 0 },
        .zero,
    };
    const rel_transform: []const mtt.ArgSpec.TransformReturn = &.{
        .zero,
        .{ .program_id = 1 },
        .{ .program_id = 0 },
        .zero,
    };
    const page_stride = cfg.pageTableStride();

    const a = if (with_bias and hbm_page_indices) try b.declareArgsOpts(.{
        .heads_blk_idx = .{ .scalar = .i32 },
        .q_blk_idx = .{ .scalar = .i32 },

        .kv_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .cu_q_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .seq_buf_idx = .{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .num_seqs = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },

        .page_indices = .{ .ref = .{ .shape = &.{ cfg.max_num_seqs, page_stride }, .dtype = .i32, .memory_space = .any } },
        .q = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },
        .kv_pages = .{ .ref = .{
            .shape = &.{ cfg.total_num_pages, cfg.page_size, cfg.numCombinedKvHeads(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .memory_space = .any,
        } },
        .sink = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), 128 },
            .dtype = .f32,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },
        .rel_bias = .{ .ref = .{
            .shape = &.{ cfg.relBiasChunks(), cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), 128 },
            .dtype = .f32,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = rel_transform },
        } },
        .o = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .role = .output,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },

        .kv_bufs = .{ .ref = .{
            .shape = &.{ 2, cfg.num_kv_pages_per_block, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .role = .scratch,
        } },
        .sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .l_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .m_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .acc_ref = .{ .ref = .{ .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim }, .dtype = .f32, .role = .scratch } },
        .seq_pages_smem = .{ .ref = .{ .shape = &.{page_stride}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .loaded_seq_smem = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .page_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .dimension_semantics = &.{ .arbitrary, .arbitrary },
        .iteration_bounds = &.{ cfg.numHeadsBlks(), cfg.numQBlks() },
        .scalar_prefetch = 4,
        .scratch_operands = 8,
        .pallas_window_params = true,
    }) else if (with_bias) try b.declareArgsOpts(.{
        .heads_blk_idx = .{ .scalar = .i32 },
        .q_blk_idx = .{ .scalar = .i32 },

        .kv_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .cu_q_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .seq_buf_idx = .{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .num_seqs = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .page_indices = .{ .ref = .{ .shape = &.{ cfg.max_num_seqs, cfg.pages_per_seq }, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },

        .q = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },
        .kv_pages = .{ .ref = .{
            .shape = &.{ cfg.total_num_pages, cfg.page_size, cfg.numCombinedKvHeads(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .memory_space = .any,
        } },
        .sink = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), 128 },
            .dtype = .f32,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },
        .rel_bias = .{ .ref = .{
            .shape = &.{ cfg.relBiasChunks(), cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), 128 },
            .dtype = .f32,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = rel_transform },
        } },
        .o = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .role = .output,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },

        .kv_bufs = .{ .ref = .{
            .shape = &.{ 2, cfg.num_kv_pages_per_block, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .role = .scratch,
        } },
        .sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .l_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .m_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .acc_ref = .{ .ref = .{ .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim }, .dtype = .f32, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{ .arbitrary, .arbitrary },
        .iteration_bounds = &.{ cfg.numHeadsBlks(), cfg.numQBlks() },
        .scalar_prefetch = 5,
        .scratch_operands = 5,
        .pallas_window_params = true,
    }) else if (hbm_page_indices) try b.declareArgsOpts(.{
        .heads_blk_idx = .{ .scalar = .i32 },
        .q_blk_idx = .{ .scalar = .i32 },

        .kv_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .cu_q_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .seq_buf_idx = .{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .num_seqs = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },

        .page_indices = .{ .ref = .{ .shape = &.{ cfg.max_num_seqs, page_stride }, .dtype = .i32, .memory_space = .any } },
        .q = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },
        .kv_pages = .{ .ref = .{
            .shape = &.{ cfg.total_num_pages, cfg.page_size, cfg.numCombinedKvHeads(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .memory_space = .any,
        } },
        .o = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .role = .output,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },

        .kv_bufs = .{ .ref = .{
            .shape = &.{ 2, cfg.num_kv_pages_per_block, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .role = .scratch,
        } },
        .sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .l_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .m_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .acc_ref = .{ .ref = .{ .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim }, .dtype = .f32, .role = .scratch } },
        .seq_pages_smem = .{ .ref = .{ .shape = &.{page_stride}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .loaded_seq_smem = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .page_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .dimension_semantics = &.{ .arbitrary, .arbitrary },
        .iteration_bounds = &.{ cfg.numHeadsBlks(), cfg.numQBlks() },
        .scalar_prefetch = 4,
        .scratch_operands = 8,
        .pallas_window_params = true,
    }) else try b.declareArgsOpts(.{
        .heads_blk_idx = .{ .scalar = .i32 },
        .q_blk_idx = .{ .scalar = .i32 },

        .kv_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .cu_q_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .seq_buf_idx = .{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .num_seqs = .{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .page_indices = .{ .ref = .{ .shape = &.{ cfg.max_num_seqs, cfg.pages_per_seq }, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },

        .q = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },
        .kv_pages = .{ .ref = .{
            .shape = &.{ cfg.total_num_pages, cfg.page_size, cfg.numCombinedKvHeads(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .memory_space = .any,
        } },
        .o = .{ .ref = .{
            .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.q_dtype,
            .role = .output,
            .window = mtt.ArgSpec.WindowSpec{ .transform_returns = q_transform },
        } },

        .kv_bufs = .{ .ref = .{
            .shape = &.{ 2, cfg.num_kv_pages_per_block, cfg.page_size, cfg.numCombinedKvHeadsPerBlk(), cfg.head_dim },
            .dtype = cfg.kv_dtype,
            .role = .scratch,
        } },
        .sems = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        // Pallas hardcodes the trailing dim to 128 (TPU lane width); see
        // `kernel.py:lm_scratch`.
        .l_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .m_ref = .{ .ref = .{ .shape = &.{ cfg.numKvHeadsPerBlk(), cfg.flashQRows(), 128 }, .dtype = .f32, .role = .scratch } },
        .acc_ref = .{ .ref = .{ .shape = &.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim }, .dtype = .f32, .role = .scratch } },
    }, &.{}, .{
        .dimension_semantics = &.{ .arbitrary, .arbitrary },
        .iteration_bounds = &.{ cfg.numHeadsBlks(), cfg.numQBlks() },
        .scalar_prefetch = 5,
        .scratch_operands = 5,
        .pallas_window_params = true,
    });

    const k = b;

    const c0 = k.constant(.i32, 0);
    const c1 = k.constant(.i32, 1);
    const num_q_per_blk_c = k.constant(.i32, cfg.numQPerBlk());
    const num_seqs = k.scalarLoad(a.num_seqs, &.{k.constIndex(0)});
    const init_seq_idx = k.scalarLoad(a.seq_buf_idx, &.{k.constIndex(0)});
    const init_buf_idx = k.scalarLoad(a.seq_buf_idx, &.{k.constIndex(1)});
    const q_len_start = k.muli(a.q_blk_idx, num_q_per_blk_c);
    const q_len_end = k.addi(q_len_start, num_q_per_blk_c);

    var i = k.openIf(k.cmpi(.eq, k.addi(a.heads_blk_idx, a.q_blk_idx), c0));
    {
        if (comptime hbm_page_indices) {
            k.scalarStore(a.loaded_seq_smem, k.constant(.i32, -1), &.{k.constIndex(0)});
        }
        const first_seq_idx = nextNonemptyKvSequence(k, cfg, a, init_seq_idx, num_seqs);
        var nonempty = k.openIf(k.cmpi(.slt, first_seq_idx, num_seqs));
        {
            const first_q_start = k.scalarLoad(a.cu_q_lens, &.{k.toIndex(first_seq_idx)});
            const first_qb_start = k.muli(k.divsi(first_q_start, num_q_per_blk_c), num_q_per_blk_c);
            const first_range = kvBlockRange(k, cfg, a, first_seq_idx, first_qb_start, k.addi(first_qb_start, num_q_per_blk_c));
            createKvAsyncCopyDescriptors(k, cfg, a, a.heads_blk_idx, first_seq_idx, first_range.start, init_buf_idx);
            nonempty.close();
        }
        i.close();
    }

    // Empty rows skip flashAttention, so their accumulator must already be zero.
    k.vectorStoreAt(a.acc_ref, k.zeros(&.{ cfg.numQPerBlk(), cfg.numQHeadsPerBlk(), cfg.head_dim }, .f32), &.{ k.constIndex(0), k.constIndex(0), k.constIndex(0) });

    var q_loop = k.openWhile(.{ c0, init_seq_idx, init_buf_idx }, .{ .i32, .i32, .i32 });
    {
        const done = q_loop.before_carried[0];
        const cur_seq_idx = q_loop.before_carried[1];
        const cur_buf_idx = q_loop.before_carried[2];
        const cu_at_num_seqs = k.scalarLoad(a.cu_q_lens, &.{k.toIndex(num_seqs)});
        const should_run = k.andi(
            k.cmpi(.slt, q_len_start, cu_at_num_seqs),
            k.cmpi(.slt, cur_seq_idx, num_seqs),
        );
        const cond = k.andi(k.cmpi(.eq, done, c0), should_run);
        q_loop.yieldBefore(cond, .{ done, cur_seq_idx, cur_buf_idx });
    }
    {
        const done = q_loop.after_carried[0];
        const cur_seq_idx = q_loop.after_carried[1];
        const cur_buf_idx = q_loop.after_carried[2];

        const q_start = k.scalarLoad(a.cu_q_lens, &.{k.toIndex(cur_seq_idx)});
        const q_end = k.scalarLoad(a.cu_q_lens, &.{k.toIndex(k.addi(cur_seq_idx, c1))});
        const q_len = k.subi(q_end, q_start);
        const kv_len = k.scalarLoad(a.kv_lens, &.{k.toIndex(cur_seq_idx)});
        const kv_range = kvBlockRange(k, cfg, a, cur_seq_idx, q_len_start, q_len_end);

        var kv_loop = k.openWhile(.{ kv_range.start, cur_buf_idx }, .{ .i32, .i32 });
        {
            const kv_blk = kv_loop.before_carried[0];
            const buf = kv_loop.before_carried[1];
            const cond = k.cmpi(.slt, kv_blk, kv_range.end);
            kv_loop.yieldBefore(cond, .{ kv_blk, buf });
        }
        {
            const kv_blk = kv_loop.after_carried[0];
            const cur_buf = kv_loop.after_carried[1];

            const next_kv_blk_raw = k.addi(kv_blk, c1);
            const is_last_kv = k.cmpi(.sge, next_kv_blk_raw, kv_range.end);
            const cur_seq_end = k.cmpi(.sle, q_end, q_len_end);
            const next_nonempty_seq = blk: {
                // Only sequence transitions need to scan for empty KV rows.
                var next_seq = k.openIfElse(k.andi(is_last_kv, cur_seq_end), .{.i32});
                {
                    const start_seq_idx = k.addi(cur_seq_idx, c1);
                    next_seq.yieldThen(.{nextNonemptyKvSequence(k, cfg, a, start_seq_idx, num_seqs)});
                }
                {
                    next_seq.yieldElse(.{cur_seq_idx});
                }
                break :blk next_seq.results[0];
            };
            const is_last_seq = k.cmpi(.eq, next_nonempty_seq, num_seqs);
            const next_seq_idx = k.select(is_last_seq, c0, next_nonempty_seq);
            const next_heads_blk_idx = k.select(is_last_seq, k.addi(a.heads_blk_idx, c1), a.heads_blk_idx);
            const next_buf = k.extui(k.cmpi(.eq, cur_buf, c0), .i32);

            var ii = k.openIf(k.cmpi(.slt, next_heads_blk_idx, k.constant(.i32, cfg.numHeadsBlks())));
            {
                const next_kv_blk = blk: {
                    if (cfg.sliding_window == null) break :blk k.select(is_last_kv, c0, next_kv_blk_raw);
                    var next_blk_if = k.openIfElse(is_last_kv, .{.i32});
                    {
                        const next_qb_start = k.select(
                            is_last_seq,
                            c0,
                            k.select(
                                cur_seq_end,
                                k.muli(k.divsi(k.scalarLoad(a.cu_q_lens, &.{k.toIndex(next_seq_idx)}), num_q_per_blk_c), num_q_per_blk_c),
                                q_len_end,
                            ),
                        );
                        const next_range = kvBlockRange(k, cfg, a, next_seq_idx, next_qb_start, k.addi(next_qb_start, num_q_per_blk_c));
                        next_blk_if.yieldThen(.{next_range.start});
                    }
                    {
                        next_blk_if.yieldElse(.{next_kv_blk_raw});
                    }
                    break :blk next_blk_if.results[0];
                };
                createKvAsyncCopyDescriptors(k, cfg, a, next_heads_blk_idx, next_seq_idx, next_kv_blk, next_buf);
                ii.close();
            }

            waitKvDma(k, cfg, a, a.heads_blk_idx, cur_seq_idx, kv_blk, cur_buf);

            const is_first_kv_blk = k.cmpi(.eq, kv_blk, kv_range.start);
            // for kv_head_chunk_idx in range(0, num_kv_heads_per_blk, kv_load_step) — unrolled at IR-emit time.
            const num_kv_heads_per_blk: usize = @intCast(cfg.numKvHeadsPerBlk());
            const kv_load_step: usize = @intCast(cfg.kvLoadStep());
            var kv_head_chunk_idx: usize = 0;
            while (kv_head_chunk_idx < num_kv_heads_per_blk) : (kv_head_chunk_idx += kv_load_step) {
                const kv_pairs = stridedLoadKv(k, cfg, a, cur_buf, @intCast(kv_head_chunk_idx));
                var step_idx: usize = 0;
                while (step_idx < kv_load_step) : (step_idx += 1) {
                    var kv_k_val = kv_pairs[step_idx].k;
                    var kv_v_val = kv_pairs[step_idx].v;
                    var k_input_dtype = cfg.kv_dtype;
                    var v_input_dtype = cfg.kv_dtype;
                    if (cfg.k_scale) |ks| {
                        const ks_splat = k.splat(ks, &.{ cfg.flashKRows(), cfg.head_dim }, .f32);
                        kv_k_val = k.mulf(kv_k_val.to(.f32), ks_splat).to(cfg.q_dtype);
                        k_input_dtype = cfg.q_dtype;
                    }
                    if (cfg.v_scale) |vs| {
                        const vs_splat = k.splat(vs, &.{ cfg.flashKRows(), cfg.head_dim }, .f32);
                        kv_v_val = k.mulf(kv_v_val.to(.f32), vs_splat).to(cfg.q_dtype);
                        v_input_dtype = cfg.q_dtype;
                    }
                    const kv_head_idx: i64 = @intCast(kv_head_chunk_idx + step_idx);
                    const q_head_idx = kv_head_idx * cfg.numQHeadsPerKvHead();

                    // `fold_on_2nd_minor` (kernel.py:255-262): when the
                    // 2nd-to-last dim is not a multiple of q's packing
                    // factor, cast q to f32 before the trailing-dim reshape
                    // so the layout pass can fold it cleanly.
                    var q_block = k.vectorLoadShape(a.q, &.{ k.constIndex(0), k.constIndex(q_head_idx), k.constIndex(0) }, &.{ cfg.numQPerBlk(), cfg.numQHeadsPerKvHead(), cfg.head_dim });
                    if (@mod(cfg.numQHeadsPerKvHead(), cfg.qPackingFactor()) != 0) {
                        q_block = q_block.to(.f32);
                    }
                    const q_2d = k.shapeCast(q_block, &.{ cfg.flashQRows(), cfg.head_dim });
                    flashAttention(k, cfg, a, q_2d, kv_k_val, kv_v_val, k_input_dtype, v_input_dtype, kv_head_idx, q_head_idx, kv_blk, is_first_kv_blk, kv_len, q_start, q_end, q_len, q_len_start);
                }
            }

            kv_loop.yieldAfter(.{ next_kv_blk_raw, next_buf });
        }
        const next_buf_idx = kv_loop.results[1];

        const next_seq_idx_outer = k.select(k.cmpi(.sle, q_end, q_len_end), k.addi(cur_seq_idx, c1), cur_seq_idx);
        const next_done = k.select(k.cmpi(.slt, q_end, q_len_end), done, c1);
        q_loop.yieldAfter(.{ next_done, next_seq_idx_outer, next_buf_idx });
    }
    const seq_idx_out = q_loop.results[1];
    const buf_idx_out = q_loop.results[2];

    k.scalarStore(a.seq_buf_idx, k.select(k.cmpi(.slt, seq_idx_out, num_seqs), seq_idx_out, c0), &.{k.constIndex(0)});
    k.scalarStore(a.seq_buf_idx, buf_idx_out, &.{k.constIndex(1)});

    k.vectorStoreAt(a.o, k.refLoad(a.acc_ref).to(cfg.q_dtype), &.{ k.constIndex(0), k.constIndex(0), k.constIndex(0) });
}

// Fixed drafter blocks can have query tokens without visible KV tokens.
// Keep their query positions, but never schedule a DMA for an empty KV row.
fn nextNonemptyKvSequence(
    k: *mtt.Builder,
    cfg: Cfg,
    a: anytype,
    start_seq_idx: mtt.Value,
    num_seqs: mtt.Value,
) mtt.Value {
    var loop = k.openWhile(.{start_seq_idx}, .{.i32});
    {
        const seq_idx = loop.before_carried[0];
        // The terminal index can equal the metadata array length.
        const safe_seq_idx = k.minsi(seq_idx, k.constant(.i32, cfg.max_num_seqs - 1));
        const kv_len = k.scalarLoad(a.kv_lens, &.{k.toIndex(safe_seq_idx)});
        const skip = k.andi(
            k.cmpi(.slt, seq_idx, num_seqs),
            k.cmpi(.sle, kv_len, k.constant(.i32, 0)),
        );
        loop.yieldBefore(skip, .{seq_idx});
    }
    {
        loop.yieldAfter(.{k.addi(loop.after_carried[0], k.constant(.i32, 1))});
    }
    return loop.results[0];
}

/// Open a builder, run the kernel body, and return the canonicalized MLIR IR.
/// Used by offline tooling (`examples/mosaic_ragged_paged`); production model
/// code goes through `zml.kernel.mosaic_tpu.Kernel(...).emit(...)` instead.
pub fn buildIr(allocator: std.mem.Allocator, ctx: *mlir.Context, cfg: Cfg) ![:0]const u8 {
    var b = try mtt.Builder.open(allocator, ctx, "ragged_paged_attention_kernel");
    defer b.deinit();
    try run(&b, cfg);
    return b.finishOpts(&.{}, .{ .canonicalize = true });
}

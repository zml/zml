//! Furiosa RNGD general paged attention TCL kernels (`OneShot` and `Flash`) and shared TCL DSL helpers.
const std = @import("std");

const builder = @import("dsl/tcl/builder");

const zml = @import("zml/core");
const tcl = zml.kernel.tcl;

pub const prefill_block = 32;
pub const score_min = -std.math.floatMax(f32);

pub const SoftmaxState = struct { max: builder.Tensor, sum: builder.Tensor, out: builder.Tensor };

pub fn chunkSoftmax(b: *tcl.Builder, cfg: anytype, q: builder.Tensor, k: builder.Tensor, v: builder.Tensor, mask: builder.Tensor) tcl.FinishError!SoftmaxState {
    const T = q.axes[0];
    const Hkv = q.axes[1];
    const G = q.axes[2];
    const D = q.axes[3];
    const keys = mask.axes[1..];
    var op = b.tensorOperation(.{});
    var scores_val = op.contract(q, k, &.{ Hkv, G, T, keys[0], keys[1] });
    if (cfg.scale != 1.0) scores_val = scores_val.mulf(cfg.scale);
    const scores = try op.commit(scores_val, .{});
    op = b.tensorOperation(.{});
    const sv = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(mask, .{}), .ne, 0, sv, score_min), .{});
    op = b.tensorOperation(.{});
    const max = try op.commit(op.fetch(masked, .{}).reduce(keys, .maxf), .{});
    const exps = try maskedExp(b, masked, max, mask);
    op = b.tensorOperation(.{});
    const sum = try op.commit(op.fetch(exps, .{}).reduce(keys, .addf), .{});
    op = b.tensorOperation(.{});
    const p = try op.commit(op.fetch(exps, .{}).mulf(1.0), .{ .dtype = .bf16 });
    op = b.tensorOperation(.{});
    const out = try op.commit(op.contract(v, p, &.{ T, Hkv, G, D }), .{});
    return .{ .max = max, .sum = sum, .out = out };
}

pub fn mergeSoftmax(b: *tcl.Builder, x: SoftmaxState, y: SoftmaxState) tcl.FinishError!SoftmaxState {
    var op = b.tensorOperation(.{ .tactic = .elementwise });
    const max = try op.commit(op.fetch(x.max, .{}).maxf(op.fetch(y.max, .{})), .{});
    const alpha = try expDifference(b, x.max, max);
    const beta = try expDifference(b, y.max, max);
    op = b.tensorOperation(.{});
    const xs = try op.commit(op.fetch(x.sum, .{}).mulf(op.fetch(alpha, .{})), .{});
    op = b.tensorOperation(.{});
    const sum = try op.commit(op.fetch(y.sum, .{}).mulf(op.fetch(beta, .{})).addf(op.fetch(xs, .{})), .{});
    op = b.tensorOperation(.{});
    const xo = try op.commit(op.fetch(x.out, .{}).mulf(op.fetch(alpha, .{})), .{});
    op = b.tensorOperation(.{});
    const out = try op.commit(op.fetch(y.out, .{}).mulf(op.fetch(beta, .{})).addf(op.fetch(xo, .{})), .{});
    return .{ .max = max, .sum = sum, .out = out };
}

pub const Cfg = struct {
    tokens: i64,
    sequences: i64,
    /// Query blocks and query rows per block.
    b: i64,
    i: i64,
    /// Keys per block (padded to whole chunks) and keys per chunk.
    a: i64,
    chunk: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    pg: i64,
    scale: f32,
    decode: bool,
    kv_dtype: tcl.DType = .bf16,
    use_sink: bool = false,
    is_causal: bool = true,
    window: i32 = -1,
};

/// Upcasts gathered FP8 KV cache tensors to BF16 in SRAM so HBM keeps 1-byte FP8 pages
/// while `Q @ K^T` and `P @ V` remain BF16 contractions. No-op for BF16 caches.
pub fn upcastKv(b: *tcl.Builder, t: builder.Tensor) tcl.FinishError!builder.Tensor {
    if (t.dtype == .bf16) return t;
    var op = b.tensorOperation(.{ .tactic = .elementwise });
    return op.commit(op.fetch(t, .{ .typecast_to = .f32 }).mulf(1.0), .{ .dtype = .bf16 });
}

/// Minimal RNGD compiler configuration aligned with `lower_to_native.cc`.
/// Prefill bounds tactic shapes searched (fewer for narrow heads) to keep compile time fast.
pub fn configure(b: *tcl.Builder, cfg: Cfg) void {
    const shapes: i64 = if (cfg.hkv * cfg.g * cfg.d >= 1024) 16 else 8;
    if (cfg.decode) b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .propagate_sparse_axis_from_op = "Gather",
        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
        .dma_preference = 0.5,
        .control_tu_clock_stall_cycles = 0,
    }) else b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .propagate_sparse_axis_from_op = "Gather",
        .tactic_hint = .{ .DefaultWithMaxNumUniqueShapes = shapes },
        .dma_preference = 0.5,
        .control_tu_clock_stall_cycles = 0,
    });
}

pub const Axes = struct {
    T: tcl.Axis,
    S: tcl.Axis,
    O: tcl.Axis,
    AP: tcl.Axis,
    B: tcl.Axis,
    I: tcl.Axis,
    Hkv: tcl.Axis,
    G: tcl.Axis,
    D: tcl.Axis,
    P: tcl.Axis,
    PG: tcl.Axis,

    pub fn init(b: *tcl.Builder, cfg: Cfg) Axes {
        return .{
            .T = b.axis("T", cfg.tokens),
            .S = b.axis("S", cfg.sequences),
            .O = b.axis("O", cfg.sequences + 1),
            .AP = b.axis("AP", @divExact(cfg.a, cfg.pg)),
            .B = b.axis("B", cfg.b),
            .I = b.axis("I", cfg.i),
            .Hkv = b.axis("Hkv", cfg.hkv),
            .G = b.axis("G", cfg.g),
            .D = b.axis("D", cfg.d),
            .P = b.axis("P", cfg.pages),
            .PG = b.axis("PG", cfg.pg),
        };
    }
};

pub const NativeInputs = struct {
    q: builder.Tensor,
    pages: builder.Tensor,
    seq_lens: builder.Tensor,
    query_offsets: builder.Tensor,
    k_cache: builder.Tensor,
    v_cache: builder.Tensor,
    sink: builder.Tensor,
};

pub fn declareInputs(b: *tcl.Builder, a: Axes, kv_dtype: tcl.DType) tcl.FinishError!NativeInputs {
    const t = try b.declareArgs(.{
        .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
        .pages = .{ .dtype = .i32, .axes = &.{ a.S, a.AP } },
        .seq_lens = .{ .dtype = .i32, .axes = &.{a.S} },
        .query_offsets = .{ .dtype = .i32, .axes = &.{a.O} },
        .k_cache = .{ .dtype = kv_dtype, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
        .v_cache = .{ .dtype = kv_dtype, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
        .sink = .{ .dtype = .f32, .axes = &.{ a.Hkv, a.G } },
    });
    return .{ .q = t.q, .pages = t.pages, .seq_lens = t.seq_lens, .query_offsets = t.query_offsets, .k_cache = t.k_cache, .v_cache = t.v_cache, .sink = t.sink };
}

pub const Prepared = struct {
    q: builder.Tensor,
    /// Page table rows: one per block for decode, one per sequence for prefill (blocks select theirs with `pick`).
    pages: builder.Tensor,
    pick: ?builder.Tensor,
    /// Per-block clamped sequence index (`[B]/i32`) for direct DRAM `block_table` gather in `OneShot`.
    seq: ?builder.Tensor = null,
    qpos: builder.Tensor,
    kvlen: builder.Tensor,
    row: builder.Tensor,
    active: builder.Tensor,
    /// Per page row: the first query position and the keys.
    first: builder.Tensor,
    keys: builder.Tensor,

    /// Selects per-block page rows from a DRAM `[S, AP]` table via TDMA gather when rows are
    /// 32-byte aligned (`AP >= 8` and divisible by 8) with `S >= 2, B >= 2`, avoiding an
    /// `O(B * S * AP)` VE einsum on wide prefill block tables.
    pub fn blockPagesFromDram(self: Prepared, b: *tcl.Builder, a: Axes, pages: builder.Tensor) tcl.FinishError!builder.Tensor {
        const pick = self.pick orelse return pages;
        if (self.seq) |seq| {
            const cols = pages.axes[1];
            if (a.S.size >= 2 and a.B.size >= 2 and cols.size >= 8 and @rem(cols.size, 8) == 0) {
                return b.gather(pages, seq, a.S, &.{ a.B, cols }, .{});
            }
        }
        return selectMetadata(b, pages, pick, a.S);
    }
};

pub fn countBefore(b: *tcl.Builder, ends: builder.Tensor, positions: builder.Tensor, axis: tcl.Axis) tcl.FinishError!builder.Tensor {
    var op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const distance = try op.commit(op.fetch(ends, .{}).subi(op.fetch(positions, .{})), .{});
    op = b.tensorOperation(.{});
    const passed = try op.commit(op.where(distance, .le, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    return op.commit(op.fetch(passed, .{}).reduce(&.{axis}, .addi), .{});
}

pub fn selector(b: *tcl.Builder, indices: builder.Tensor, axis: tcl.Axis, count: i64) tcl.FinishError!builder.Tensor {
    const source = try b.arange(count, .i32, &.{axis}, .{});
    var op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const distance = try op.commit(op.fetch(indices, .{}).subi(op.fetch(source, .{})), .{});
    op = b.tensorOperation(.{});
    return op.commit(op.where(distance, .eq, 0, 1, 0), .{});
}

// Keep metadata exact in I32 (avoids a DRAM pad+gather roundtrip for small S <= 32 tables).
pub fn selectMetadata(b: *tcl.Builder, values: builder.Tensor, selected: builder.Tensor, axis: tcl.Axis) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = if (values.axes.len > 1) .einsum_by_ve else .reduce_by_ve });
    return op.commit(op.fetch(selected, .{}).muli(op.fetch(values, .{})).reduce(&.{axis}, .addi), .{});
}

/// Reads adjacent I32 offsets inside the native unit: a separate `offsets[1:]` argument would
/// need alignment staging at every invocation. Uses `selectMetadata` rather than `b.slice` so
/// backward sparse-batch propagation under `propagate_sparse_axis_from_op = "Gather"` does not
/// project conflicting sparse batch ranges onto `query_offsets`.
pub fn prepareQueries(b: *tcl.Builder, cfg: Cfg, a: Axes, t: NativeInputs) tcl.FinishError!Prepared {
    const start_indices = try b.arange(cfg.sequences, .i32, &.{a.S}, .{});
    const end_indices = try b.arange(cfg.sequences + 1, .i32, &.{a.S}, .{ .start = 1 });
    const starts = try selectMetadata(b, t.query_offsets, try selector(b, start_indices, a.O, cfg.sequences + 1), a.O);
    const ends = try selectMetadata(b, t.query_offsets, try selector(b, end_indices, a.O, cfg.sequences + 1), a.O);
    var op = b.tensorOperation(.{});
    const qlen = try op.commit(op.fetch(ends, .{}).subi(op.fetch(starts, .{})), .{});
    const tokens = try b.arange(cfg.tokens, .i32, &.{a.T}, .{});
    const seq_of_token = try countBefore(b, ends, tokens, a.S);
    // Padding tokens follow all sequence ends; this vector avoids a symbolic scalar reduction in a vector operation.
    op = b.tensorOperation(.{});
    const token_tail = try op.commit(op.fetch(seq_of_token, .{}).subi(cfg.sequences), .{});
    op = b.tensorOperation(.{});
    const active = try op.commit(op.where(token_tail, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const token_seq = try op.commit(op.fetch(seq_of_token, .{}).binary(.mini, cfg.sequences - 1), .{});
    if (cfg.decode) {
        op = b.tensorOperation(.{});
        const live = try op.commit(op.where(qlen, .gt, 0, 1, 0), .{});
        op = b.tensorOperation(.{});
        const lengths = try op.commit(op.fetch(t.seq_lens, .{}).muli(op.fetch(live, .{})), .{});
        op = b.tensorOperation(.{});
        const qpos = try op.commit(op.fetch(lengths, .{}).subi(1), .{});
        op = b.tensorOperation(.{});
        const safe_start = try op.commit(op.fetch(starts, .{}).binary(.mini, cfg.tokens - 1), .{});
        const q = if (cfg.tokens == 1) t.q else try b.gather(t.q, safe_start, a.T, &.{ a.S, a.Hkv, a.G, a.D }, .{});
        return .{
            .q = try b.reshape(q, &.{ a.B, a.I, a.Hkv, a.G, a.D }, .{}),
            .pages = try b.reshape(t.pages, &.{ a.B, a.AP }, .{}),
            .pick = null,
            .qpos = try b.reshape(qpos, &.{ a.B, a.I }, .{}),
            .kvlen = try b.reshape(lengths, &.{a.B}, .{}),
            .row = token_seq,
            .active = active,
            .first = try b.reshape(qpos, &.{a.B}, .{}),
            .keys = try b.reshape(lengths, &.{a.B}, .{}),
        };
    }

    const shift = std.math.log2_int(u64, @intCast(cfg.i));
    op = b.tensorOperation(.{});
    const blocks = try op.commit(op.fetch(qlen, .{}).addi(cfg.i - 1).binary(.shr_arith, shift), .{});
    op = b.tensorOperation(.{});
    const block_end = try op.commit(op.fetch(blocks, .{}).cumsum(&.{a.S}), .{});
    op = b.tensorOperation(.{});
    const block_start = try op.commit(op.fetch(block_end, .{}).subi(op.fetch(blocks, .{})), .{});
    const block_ids = try b.arange(cfg.b, .i32, &.{a.B}, .{});
    const seq_of_block = try countBefore(b, block_end, block_ids, a.S);
    op = b.tensorOperation(.{});
    const beyond = try op.commit(op.fetch(seq_of_block, .{}).subi(cfg.sequences), .{});
    op = b.tensorOperation(.{});
    const live_block = try op.commit(op.where(beyond, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const seq = try op.commit(op.fetch(seq_of_block, .{}).binary(.mini, cfg.sequences - 1), .{});
    const pick = try selector(b, seq, a.S, cfg.sequences);
    const block_begin = try selectMetadata(b, block_start, pick, a.S);
    const begin = try selectMetadata(b, starts, pick, a.S);
    const query_length = try selectMetadata(b, qlen, pick, a.S);
    const key_length = try selectMetadata(b, t.seq_lens, pick, a.S);
    const local_rows = try b.arange(cfg.i, .i32, &.{a.I}, .{});
    op = b.tensorOperation(.{});
    const first_row = try op.commit(op.fetch(block_ids, .{}).subi(op.fetch(block_begin, .{})).muli(cfg.i), .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const qi = try op.commit(op.fetch(first_row, .{}).addi(op.fetch(local_rows, .{})), .{});
    op = b.tensorOperation(.{});
    const remaining = try op.commit(op.fetch(qi, .{}).subi(op.fetch(query_length, .{})), .{});
    op = b.tensorOperation(.{});
    const inside = try op.commit(op.where(remaining, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const live = try op.commit(op.fetch(inside, .{}).muli(op.fetch(live_block, .{})), .{});
    op = b.tensorOperation(.{});
    const qidx = try op.commit(op.fetch(qi, .{}).addi(op.fetch(begin, .{})).muli(op.fetch(live, .{})), .{});
    const q = try b.gather(t.q, qidx, a.T, &.{ a.B, a.I, a.Hkv, a.G, a.D }, .{});
    op = b.tensorOperation(.{});
    const pos = try op.commit(op.fetch(qi, .{}).addi(op.fetch(key_length, .{})).subi(op.fetch(query_length, .{})), .{});
    op = b.tensorOperation(.{});
    const qpos = try op.commit(op.where(live, .ne, 0, op.fetch(pos, .{}), -1), .{});
    op = b.tensorOperation(.{});
    const kvlen = try op.commit(op.fetch(key_length, .{}).muli(op.fetch(live_block, .{})), .{});

    const token_pick = try selector(b, token_seq, a.S, cfg.sequences);
    const token_begin = try selectMetadata(b, starts, token_pick, a.S);
    const token_block = try selectMetadata(b, block_start, token_pick, a.S);
    op = b.tensorOperation(.{});
    const row = try op.commit(op.fetch(token_block, .{}).muli(cfg.i).addi(op.fetch(tokens, .{})).subi(op.fetch(token_begin, .{})).binary(.maxi, 0).binary(.mini, cfg.b * cfg.i - 1), .{});
    op = b.tensorOperation(.{});
    const first = try op.commit(op.fetch(t.seq_lens, .{}).subi(op.fetch(qlen, .{})), .{});
    return .{ .q = q, .pages = t.pages, .pick = pick, .seq = seq, .qpos = qpos, .kvlen = kvlen, .row = row, .active = active, .first = first, .keys = t.seq_lens };
}

/// Per-block key-length upper bound for sparse KV gathers.
/// In causal prefill, query block `b` only attends to keys at `pos <= max_i(qpos[b, i])`,
/// skipping strictly upper-triangular `(q_block, kv_page)` tiles while preserving
/// multi-sequence packing, chunked prefill (`past_len > 0`), sliding windows, and
/// empty padding blocks (`qpos == -1` -> `0`).
fn effectiveKvLen(b: *tcl.Builder, cfg: Cfg, a: Axes, prepared: Prepared) tcl.FinishError!builder.Tensor {
    if (!cfg.is_causal or cfg.decode) return prepared.kvlen;
    const max_qpos = if (cfg.i == 1)
        try b.reshape(prepared.qpos, &.{a.B}, .{})
    else blk: {
        const reduce_op = b.tensorOperation(.{});
        break :blk try reduce_op.commit(reduce_op.fetch(prepared.qpos, .{}).reduce(&.{a.I}, .maxi), .{});
    };
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    return op.commit(
        op.fetch(max_qpos, .{}).addi(1).binary(.maxi, 0).binary(.mini, op.fetch(prepared.kvlen, .{})),
        .{},
    );
}

pub fn restoreQueries(b: *tcl.Builder, cfg: Cfg, a: Axes, prepared: Prepared, output: builder.Tensor) tcl.FinishError!builder.Tensor {
    if (cfg.decode and cfg.tokens == 1) return b.reshape(output, &.{ a.T, a.Hkv, a.G, a.D }, .{});
    const R = b.axis("R", cfg.b * cfg.i);
    const rows = try b.reshape(output, &.{ R, a.Hkv, a.G, a.D }, .{});
    const ordered = try b.gather(rows, prepared.row, R, &.{ a.T, a.Hkv, a.G, a.D }, .{});
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    // Establish the full data layout before broadcasting the I32 row mask.
    const values = op.fetch(ordered, .{});
    return op.commit(op.where(op.fetch(prepared.active, .{ .broadcast_to = ordered.axes }), .ne, 0, values, 0.0), .{ .dtype = .bf16 });
}

pub fn validIndices(b: *tcl.Builder, indices: builder.Tensor, count: i64) tcl.FinishError!struct { safe: builder.Tensor, valid: builder.Tensor } {
    var op = b.tensorOperation(.{});
    const safe = try op.commit(op.fetch(indices, .{}).binary(.maxi, 0).binary(.mini, count - 1), .{});
    op = b.tensorOperation(.{});
    const nonnegative = try op.commit(op.fetch(indices, .{}).addi(1).binary(.maxi, 0).binary(.mini, 1), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const valid = try op.commit(op.fetch(indices, .{}).muli(-1).addi(count).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(nonnegative, .{})), .{});
    return .{ .safe = safe, .valid = valid };
}

/// Validity is per sequence, not per query, so K/V are not replicated per row of a prefill block.
pub fn cacheMask(b: *tcl.Builder, valid_pages: builder.Tensor, kvlen: builder.Tensor, position: builder.Tensor) tcl.FinishError!builder.Tensor {
    var op = b.tensorOperation(.{});
    const pos = try op.commit(op.fetch(position, .{ .broadcast_to = valid_pages.axes }), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    return op.commit(op.fetch(pos, .{}).muli(-1).addi(op.fetch(kvlen, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(valid_pages, .{})), .{});
}

/// A select, not a multiply by zero: NaN/Inf in unwritten slots must not reach the contraction.
pub fn maskCacheValues(b: *tcl.Builder, values: builder.Tensor, valid: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    const data = op.fetch(values, .{});
    return op.commit(op.where(op.fetch(valid, .{ .broadcast_to = values.axes }), .ne, 0, data, 0.0), .{ .dtype = .bf16 });
}

pub fn attentionMask(b: *tcl.Builder, cfg: Cfg, qpos: builder.Tensor, kvlen: builder.Tensor, position: builder.Tensor, valid_keys: builder.Tensor, keys: []const tcl.Axis) tcl.FinishError!builder.Tensor {
    const axes = &.{ qpos.axes[0], qpos.axes[1], keys[0], keys[1] };
    const read: builder.TensorOperation.FetchOptions = .{ .broadcast_to = axes };
    // Elementwise operations require their first read to cover the output
    // axes, and each VE instruction must consume the current accumulator.
    var op = b.tensorOperation(.{});
    const pos = try op.commit(op.fetch(position, read), .{});
    op = b.tensorOperation(.{});
    const query = try op.commit(op.fetch(qpos, read), .{});
    op = b.tensorOperation(.{});
    var mask = try op.commit(op.fetch(valid_keys, read), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    mask = try op.commit(op.fetch(pos, .{}).muli(-1).addi(op.fetch(kvlen, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    mask = try op.commit(op.fetch(query, .{}).addi(1).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    if (cfg.is_causal) {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        mask = try op.commit(op.fetch(query, .{}).subi(op.fetch(pos, .{})).addi(1).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    }
    if (cfg.window > 0) {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        mask = try op.commit(op.fetch(pos, .{}).subi(op.fetch(query, .{})).addi(cfg.window).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    }
    return mask;
}

pub fn maskedScores(b: *tcl.Builder, a: Axes, cfg: Cfg, q: builder.Tensor, k: builder.Tensor, mask: builder.Tensor, keys: []const tcl.Axis) tcl.FinishError!builder.Tensor {
    const scores_axes = &.{ a.Hkv, a.G, a.B, a.I, keys[0], keys[1] };
    var op = b.tensorOperation(.{});
    var scores_val = op.contract(q, k, scores_axes);
    if (cfg.scale != 1.0) scores_val = scores_val.mulf(cfg.scale);
    const scores = try op.commit(scores_val, .{});
    op = b.tensorOperation(.{});
    const s = op.fetch(scores, .{});
    return op.commit(op.where(op.fetch(mask, .{}), .ne, 0, s, score_min), .{});
}

pub fn maskedExp(b: *tcl.Builder, scores: builder.Tensor, maximum: builder.Tensor, mask: builder.Tensor) tcl.FinishError!builder.Tensor {
    var op = b.tensorOperation(.{});
    const mask_f = try op.commit(op.fetch(mask, .{}).toFloat(), .{});
    op = b.tensorOperation(.{});
    // A sentinel minus itself gives exp(0), so masking only the logits fails for empty rows and fully masked chunks.
    // `scores` is already scrubbed to finite `score_min`, so `exp(scores - maximum)` is finite in `[0, 1]`;
    // multiplying by the `{0, 1}` float mask avoids `ve_select` broadcasting a scalar `branch_log` across packed lanes.
    const s = op.fetch(scores, .{});
    const m = op.fetch(maximum, .{});
    const mf = op.fetch(mask_f, .{});
    return op.commit(s.subf(m).exp().mulf(mf), .{});
}

pub fn expDifference(b: *tcl.Builder, x: builder.Tensor, maximum: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    const m = op.fetch(maximum, .{});
    return op.commit(op.fetch(x, .{}).subf(m).exp(), .{});
}

pub fn safeDenominator(b: *tcl.Builder, sum: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{});
    const s = op.fetch(sum, .{});
    return op.commit(op.where(s, .gt, 0, s, 1.0), .{});
}

pub const OneShot = tcl.Kernel(Cfg, .{
    .name = "attention",
    .inputs = &.{ "q", "pages", "seq_lens", "query_offsets", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: Cfg) tcl.FinishError!void {
            configure(b, cfg);
            const a: Axes = .init(b, cfg);
            const keys: []const tcl.Axis = &.{ a.AP, a.PG };
            const t = try declareInputs(b, a, cfg.kv_dtype);
            const prepared = try prepareQueries(b, cfg, a, t);
            const gather_kvlen = try effectiveKvLen(b, cfg, a, prepared);
            const page_indices = try validIndices(b, try prepared.blockPagesFromDram(b, a, prepared.pages), cfg.pages);
            const first_keys = try b.arange(cfg.a, .i32, &.{a.AP}, .{ .step = cfg.pg });
            const within_page = try b.arange(cfg.pg, .i32, &.{a.PG}, .{});
            var page_op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
            const remaining = try page_op.commit(page_op.fetch(gather_kvlen, .{}).subi(page_op.fetch(first_keys, .{})), .{});
            page_op = b.tensorOperation(.{});
            const live_pages = try page_op.commit(page_op.where(remaining, .gt, 0, 1, 0), .{});
            page_op = b.tensorOperation(.{});
            const page_vl = try page_op.commit(page_op.fetch(live_pages, .{}).reduce(&.{a.AP}, .addi), .{});
            const idx = page_indices.safe;
            page_op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
            const position = try page_op.commit(page_op.fetch(first_keys, .{}).addi(page_op.fetch(within_page, .{})), .{});
            page_op = b.tensorOperation(.{});
            const valid_keys = try page_op.commit(page_op.fetch(page_indices.valid, .{ .broadcast_to = &.{ a.B, a.AP, a.PG } }), .{});
            const k = try upcastKv(b, try b.gather(t.k_cache, idx, a.P, &.{ a.B, a.AP, a.PG, a.Hkv, a.D }, .{ .valid_length = page_vl }));
            const v = try upcastKv(b, try b.gather(t.v_cache, idx, a.P, &.{ a.B, a.AP, a.PG, a.Hkv, a.D }, .{ .valid_length = page_vl }));
            const mask = try attentionMask(b, cfg, prepared.qpos, prepared.kvlen, position, valid_keys, keys);
            const masked = try maskedScores(b, a, cfg, prepared.q, k, mask, keys);
            var op = b.tensorOperation(.{});
            const p = if (cfg.decode and !cfg.use_sink) compact: {
                const scores = op.fetch(masked, .{});
                const maximum = scores.reduce(keys, .maxf);
                const e = scores.subf(maximum).exp();
                const probabilities = try op.commit(e.divf(e.reduce(keys, .addf)), .{ .dtype = .bf16 });
                // Empty rows have uniform probabilities from finite sentinels: clear masked ones before the value contraction.
                op = b.tensorOperation(.{});
                break :compact try op.commit(op.where(op.fetch(mask, .{}), .ne, 0, op.fetch(probabilities, .{}), 0.0), .{ .dtype = .bf16 });
            } else tiled: {
                // Separate reductions schedule better for multi-query blocks and avoid duplicate max reductions with sinks.
                var m = op.fetch(masked, .{}).reduce(keys, .maxf);
                if (cfg.use_sink) m = m.maxf(op.fetch(t.sink, .{}));
                const maximum = try op.commit(m, .{});
                const e = try maskedExp(b, masked, maximum, mask);
                const exp_sink = if (cfg.use_sink) try expDifference(b, t.sink, maximum) else null;
                op = b.tensorOperation(.{});
                var sum = op.fetch(e, .{}).reduce(keys, .addf);
                if (exp_sink) |s| sum = sum.addf(op.fetch(s, .{}));
                const denominator = try safeDenominator(b, try op.commit(sum, .{}));
                op = b.tensorOperation(.{});
                break :tiled try op.commit(op.fetch(e, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
            };
            op = b.tensorOperation(.{});
            const output = try op.commit(op.contract(v, p, &.{ a.B, a.I, a.Hkv, a.G, a.D }), .{ .dtype = .bf16 });
            b.ret(&.{try restoreQueries(b, cfg, a, prepared, output)});
        }
    }.run,
});

pub const Flash = tcl.Kernel(Cfg, .{
    .name = "flash_attention",
    .inputs = &.{ "q", "pages", "seq_lens", "query_offsets", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: Cfg) tcl.FinishError!void {
            configure(b, cfg);
            const a: Axes = .init(b, cfg);
            const C = b.axis("C", @divExact(cfg.a, cfg.chunk));
            const Cp = b.axis("Cp", @divExact(cfg.chunk, cfg.pg));
            const chunk_keys: []const tcl.Axis = &.{ Cp, a.PG };
            const t = try declareInputs(b, a, cfg.kv_dtype);
            const prepared = try prepareQueries(b, cfg, a, t);
            const gather_kvlen = try effectiveKvLen(b, cfg, a, prepared);
            const shift = std.math.log2_int(u64, @intCast(cfg.chunk));
            // With a window, each page row's loop starts at the chunk holding its first visible key. TCL divides
            // by shifts, so chunks that are not a power of two run every chunk and the mask applies the window.
            const window = if (cfg.window > 0 and std.math.isPowerOfTwo(cfg.chunk)) blk: {
                var op = b.tensorOperation(.{});
                const start = try op.commit(op.fetch(prepared.first, .{}).subi(cfg.window - 1).binary(.maxi, 0).binary(.shr_arith, shift), .{});
                op = b.tensorOperation(.{});
                const count = try op.commit(op.fetch(prepared.keys, .{}).addi(cfg.chunk - 1).binary(.shr_arith, shift).subi(op.fetch(start, .{})), .{});
                break :blk .{ .start = start, .trips = try b.reduceMaxI32(count) };
            } else null;
            // Without a window, select per-block page rows `[B, AP]` once before the loop (either via
            // 32B-aligned DRAM gather or VE einsum) instead of repeating selection on every chunk.
            const page_source = if (window == null)
                try prepared.blockPagesFromDram(b, a, prepared.pages)
            else
                prepared.pages;
            const page_rows = page_source.axes[0];
            const by_row = try b.reshape(page_source, &.{ page_rows, C, Cp }, .{});
            const pages: ?builder.Tensor = if (window == null) blk: {
                const page_op = b.tensorOperation(.{});
                break :blk try page_op.commit(page_op.fetch(by_row, .{}), .{ .axes = &.{ C, page_rows, Cp } });
            } else null;
            const stats = &.{ a.Hkv, a.G, a.B, a.I };
            const out_axes = &.{ a.B, a.I, a.Hkv, a.G, a.D };
            var op = b.tensorOperation(.{});
            const inits = .{ try b.full(0, .f32, stats), try b.full(0, .f32, out_axes), try b.full(score_min, .f32, stats) };
            var loop = if (window) |w|
                b.openForBounded(C, w.trips, inits)
            else
                b.openFor(try b.symExpr(.div, try b.symExpr(.add, try b.reduceMaxI32(gather_kvlen), cfg.chunk - 1), cfg.chunk), inits);
            {
                const sum_acc, const qkv_acc, const max_acc = loop.carried;
                const local_pages = try b.arange(@divExact(cfg.chunk, cfg.pg), .i32, &.{Cp}, .{});
                const within_page = try b.arange(cfg.pg, .i32, &.{a.PG}, .{});
                op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                const local_pos = try op.commit(op.fetch(local_pages, .{}).muli(cfg.pg).addi(op.fetch(within_page, .{})), .{});
                var row_pages: builder.Tensor = undefined;
                var position: builder.Tensor = undefined;
                var first_keys: builder.Tensor = undefined;
                if (window) |w| {
                    op = b.tensorOperation(.{});
                    const chunk_index = try op.commit(op.fetch(w.start, .{}).addi(op.fetch(loop.iv, .{})), .{});
                    op = b.tensorOperation(.{});
                    const read_index = try op.commit(op.fetch(chunk_index, .{}).binary(.mini, @divExact(cfg.a, cfg.chunk) - 1), .{});
                    row_pages = if (page_rows.size > 1)
                        try b.gather(by_row, read_index, C, &.{ page_rows, Cp }, .{ .batch_axis = page_rows })
                    else
                        try b.gather(try b.reshape(by_row, &.{ C, Cp }, .{}), read_index, C, &.{ page_rows, Cp }, .{});
                    op = b.tensorOperation(.{});
                    const row_offset = try op.commit(op.fetch(chunk_index, .{}).muli(cfg.chunk), .{});
                    const offset = if (prepared.pick) |pick| try selectMetadata(b, row_offset, pick, a.S) else row_offset;
                    op = b.tensorOperation(.{});
                    position = try op.commit(op.fetch(local_pos, .{ .broadcast_to = &.{ a.B, Cp, a.PG } }).addi(op.fetch(offset, .{})), .{});
                    op = b.tensorOperation(.{});
                    first_keys = try op.commit(op.fetch(local_pages, .{ .broadcast_to = &.{ a.B, Cp } }).muli(cfg.pg).addi(op.fetch(offset, .{})), .{});
                } else {
                    row_pages = try b.indexRead(pages.?, loop.iv);
                    const offset = try b.symExpr(.mul, loop.iv, cfg.chunk);
                    op = b.tensorOperation(.{});
                    position = try op.commit(op.fetch(local_pos, .{}).addi(op.fetch(offset, .{})), .{});
                    op = b.tensorOperation(.{});
                    first_keys = try op.commit(op.fetch(local_pages, .{}).muli(cfg.pg).addi(op.fetch(offset, .{})), .{});
                }
                const block_pages = if (window == null)
                    row_pages
                else
                    try prepared.blockPagesFromDram(b, a, row_pages);
                const indices = try validIndices(b, block_pages, cfg.pages);
                const idx = indices.safe;
                op = b.tensorOperation(.{});
                const valid_keys = try op.commit(op.fetch(indices.valid, .{ .broadcast_to = &.{ a.B, Cp, a.PG } }), .{});
                op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                const remaining = try op.commit(op.fetch(gather_kvlen, .{}).subi(op.fetch(first_keys, .{})), .{});
                op = b.tensorOperation(.{});
                const live_pages = try op.commit(op.where(remaining, .gt, 0, 1, 0), .{});
                op = b.tensorOperation(.{});
                const cvl = try op.commit(op.fetch(live_pages, .{}).reduce(&.{Cp}, .addi), .{});
                const mask = try attentionMask(b, cfg, prepared.qpos, prepared.kvlen, position, valid_keys, chunk_keys);
                // Keep `[B, Cp, PG, Hkv, D]` unmerged so `Cp` sparsity propagates into QK, softmax, and PV.
                const k = try upcastKv(b, try b.gather(t.k_cache, idx, a.P, &.{ a.B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }));
                const v = try upcastKv(b, try b.gather(t.v_cache, idx, a.P, &.{ a.B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }));
                const masked = try maskedScores(b, a, cfg, prepared.q, k, mask, chunk_keys);
                op = b.tensorOperation(.{});
                const max_cur = try op.commit(op.fetch(masked, .{}).reduce(chunk_keys, .maxf), .{});
                op = b.tensorOperation(.{ .tactic = .elementwise });
                const max_new = try op.commit(op.fetch(max_cur, .{}).maxf(op.fetch(max_acc, .{})), .{});
                const rescale = try expDifference(b, max_acc, max_new);
                const e = try maskedExp(b, masked, max_new, mask);
                op = b.tensorOperation(.{});
                const sum_cur = try op.commit(op.fetch(e, .{}).reduce(chunk_keys, .addf), .{});
                op = b.tensorOperation(.{});
                const sum_new = try op.commit(op.fetch(sum_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(sum_cur, .{})), .{});
                op = b.tensorOperation(.{});
                // Materialize the narrowing conversion through the vector engine.
                const p = try op.commit(op.fetch(e, .{}).mulf(1.0), .{ .dtype = .bf16 });
                op = b.tensorOperation(.{});
                const qkv_cur = try op.commit(op.contract(p, v, out_axes), .{});
                op = b.tensorOperation(.{});
                const qkv_new = try op.commit(op.fetch(qkv_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(qkv_cur, .{})), .{});
                try loop.yield(.{ sum_new, qkv_new, max_new });
            }

            var sum = loop.results[0];
            var numerator = loop.results[1];
            if (cfg.use_sink) {
                op = b.tensorOperation(.{});
                const maximum = try op.commit(op.fetch(loop.results[2], .{}).maxf(op.fetch(t.sink, .{})), .{});
                const alpha = try expDifference(b, loop.results[2], maximum);
                const exp_sink = try expDifference(b, t.sink, maximum);
                op = b.tensorOperation(.{});
                sum = try op.commit(op.fetch(sum, .{}).mulf(op.fetch(alpha, .{})).addf(op.fetch(exp_sink, .{})), .{});
                op = b.tensorOperation(.{});
                numerator = try op.commit(op.fetch(numerator, .{}).mulf(op.fetch(alpha, .{})), .{});
            }
            const denominator = try safeDenominator(b, sum);
            op = b.tensorOperation(.{});
            const output = try op.commit(op.fetch(numerator, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
            b.ret(&.{try restoreQueries(b, cfg, a, prepared, output)});
        }
    }.run,
});

test "causal prefill emits per-block max_qpos gather upper bound while non-causal and decode skip it" {
    const base_cfg: Cfg = .{
        .tokens = 64,
        .sequences = 2,
        .b = 3,
        .i = prefill_block,
        .a = 128,
        .chunk = 64,
        .hkv = 2,
        .g = 4,
        .d = 64,
        .pages = 32,
        .pg = 16,
        .scale = 0.125,
        .decode = false,
        .is_causal = true,
    };
    const causal_oneshot = try OneShot.emit(std.testing.allocator, base_cfg);
    defer std.testing.allocator.free(causal_oneshot);
    const causal_flash = try Flash.emit(std.testing.allocator, base_cfg);
    defer std.testing.allocator.free(causal_flash);

    var noncausal_cfg = base_cfg;
    noncausal_cfg.is_causal = false;
    const noncausal_oneshot = try OneShot.emit(std.testing.allocator, noncausal_cfg);
    defer std.testing.allocator.free(noncausal_oneshot);
    const noncausal_flash = try Flash.emit(std.testing.allocator, noncausal_cfg);
    defer std.testing.allocator.free(noncausal_flash);

    try std.testing.expect(std.mem.indexOf(u8, causal_oneshot, "mode = #tcl.reduce_mode<\"Maxi\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, causal_flash, "mode = #tcl.reduce_mode<\"Maxi\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, noncausal_oneshot, "mode = #tcl.reduce_mode<\"Maxi\">") == null);
    try std.testing.expect(std.mem.indexOf(u8, noncausal_flash, "mode = #tcl.reduce_mode<\"Maxi\">") == null);
}

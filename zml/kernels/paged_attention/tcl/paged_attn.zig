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
    const scores = try op.commit(op.contract(q, k, &.{ Hkv, G, T, keys[0], keys[1] }).mulf(cfg.scale), .{});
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
    use_sink: bool = false,
    is_causal: bool = true,
    window: i32 = -1,
};

/// Prefill bounds the tactic shapes searched (fewer for narrow heads): the compute-bound hint compiles too slowly.
pub fn configure(b: *tcl.Builder, cfg: Cfg) void {
    const shapes: i64 = if (cfg.hkv * cfg.g * cfg.d >= 1024) 16 else 8;
    if (cfg.decode) b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .instruction_mem_budget = 0xB0000,
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tensor_unit_bridge_threshold_in_page = 12,
        .allow_external_operators = false,
        .enable_tactic_pruning = false,
        .scheduler_beam_search = true,
        .allow_reduce_by_ve_cluster_chip_reduce = false,
        .allow_reduce_by_ve_cluster_chip_reduce_base_population = false,
        .propagate_sparse_axis_from_op = "Gather",
        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
        .num_transaction_simulation_per_pe = 1024,
        .dma_preference = 0.8,
    }) else b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .instruction_mem_budget = 0xB0000,
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tensor_unit_bridge_threshold_in_page = 12,
        .allow_external_operators = false,
        .scheduler_beam_search = true,
        .allow_reduce_by_ve_cluster_chip_reduce = false,
        .allow_reduce_by_ve_cluster_chip_reduce_base_population = false,
        .tactic_hint = .{ .DefaultWithMaxNumUniqueShapes = shapes },
        .dma_preference = 1.2,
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

pub fn declareInputs(b: *tcl.Builder, a: Axes) tcl.FinishError!NativeInputs {
    const t = try b.declareArgs(.{
        .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
        .pages = .{ .dtype = .i32, .axes = &.{ a.S, a.AP } },
        .seq_lens = .{ .dtype = .i32, .axes = &.{a.S} },
        .query_offsets = .{ .dtype = .i32, .axes = &.{a.O} },
        .k_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
        .v_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
        .sink = .{ .dtype = .f32, .axes = &.{ a.Hkv, a.G } },
    });
    return .{ .q = t.q, .pages = t.pages, .seq_lens = t.seq_lens, .query_offsets = t.query_offsets, .k_cache = t.k_cache, .v_cache = t.v_cache, .sink = t.sink };
}

pub const Prepared = struct {
    q: builder.Tensor,
    /// Page table rows: one per block for decode, one per sequence for prefill (blocks select theirs with `pick`).
    pages: builder.Tensor,
    pick: ?builder.Tensor,
    qpos: builder.Tensor,
    kvlen: builder.Tensor,
    row: builder.Tensor,
    active: builder.Tensor,
    /// Per page row: the first query position and the keys.
    first: builder.Tensor,
    keys: builder.Tensor,

    /// WORKAROUND (TCC 2026.5.0b0): TCC has no tactic for selecting whole rows of 8192 pages, so flash
    /// attention selects per chunk. Repro: repro_metadata_einsum_by_ve_no_tactic.py. Remove once such
    /// products compile.
    pub fn blockPages(self: Prepared, b: *tcl.Builder, a: Axes, pages: builder.Tensor) tcl.FinishError!builder.Tensor {
        const pick = self.pick orelse return pages;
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

// Keep metadata exact in I32. WORKAROUND (TCC 2026.5.0b0): no native tactics for
// scalar gathers or four-byte-offset slices. Repro: repro_scalar_gather_no_axis_to_pad.py,
// repro_i32_slice_odd_offset.py. Remove once both compile.
pub fn selectMetadata(b: *tcl.Builder, values: builder.Tensor, selected: builder.Tensor, axis: tcl.Axis) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = if (values.axes.len > 1) .einsum_by_ve else .reduce_by_ve });
    return op.commit(op.fetch(selected, .{}).muli(op.fetch(values, .{})).reduce(&.{axis}, .addi), .{});
}

/// Reads adjacent I32 offsets inside the native unit: a separate `offsets[1:]` argument would
/// need alignment staging at every invocation.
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
    return .{ .q = q, .pages = t.pages, .pick = pick, .qpos = qpos, .kvlen = kvlen, .row = row, .active = active, .first = first, .keys = t.seq_lens };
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

pub fn attentionMask(b: *tcl.Builder, cfg: Cfg, qpos: builder.Tensor, kvlen: builder.Tensor, position: builder.Tensor, valid_keys: builder.Tensor) tcl.FinishError!builder.Tensor {
    const axes = &.{ qpos.axes[0], qpos.axes[1], position.axes[position.axes.len - 1] };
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

pub fn maskedScores(b: *tcl.Builder, a: Axes, cfg: Cfg, q: builder.Tensor, k: builder.Tensor, mask: builder.Tensor, keys: tcl.Axis) tcl.FinishError!builder.Tensor {
    const scores_axes = &.{ a.Hkv, a.G, a.B, a.I, keys };
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q, k, scores_axes).mulf(cfg.scale), .{});
    op = b.tensorOperation(.{});
    const s = op.fetch(scores, .{});
    return op.commit(op.where(op.fetch(mask, .{}), .ne, 0, s, score_min), .{});
}

pub fn maskedExp(b: *tcl.Builder, scores: builder.Tensor, maximum: builder.Tensor, mask: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{});
    const e = op.fetch(scores, .{}).subf(op.fetch(maximum, .{})).exp();
    // A sentinel minus itself gives exp(0), so masking only the logits fails for empty rows and fully masked chunks.
    return op.commit(op.where(op.fetch(mask, .{}), .ne, 0, e, 0.0), .{});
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
            const A = b.axis("A", cfg.a);
            const Nb = b.axis("Nb", cfg.pages * cfg.pg);
            const t = try declareInputs(b, a);
            const prepared = try prepareQueries(b, cfg, a, t);
            const kc = try b.reshape(t.k_cache, &.{ Nb, a.Hkv, a.D }, .{});
            const vc = try b.reshape(t.v_cache, &.{ Nb, a.Hkv, a.D }, .{});
            const page_indices = try validIndices(b, try prepared.blockPages(b, a, prepared.pages), cfg.pages);
            const within_page = try b.arange(cfg.pg, .i32, &.{a.PG}, .{});
            var slot_op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
            const flat_slots = try slot_op.commit(slot_op.fetch(page_indices.safe, .{}).muli(cfg.pg).addi(slot_op.fetch(within_page, .{})), .{});
            const expanded_slots = try b.reshape(flat_slots, &.{ a.B, A }, .{});
            slot_op = b.tensorOperation(.{});
            const valid = try slot_op.commit(slot_op.fetch(page_indices.valid, .{ .broadcast_to = &.{ a.B, a.AP, a.PG } }), .{});
            const valid_keys = try b.reshape(valid, &.{ a.B, A }, .{});
            slot_op = b.tensorOperation(.{});
            const slots = try slot_op.commit(slot_op.where(valid_keys, .ne, 0, slot_op.fetch(expanded_slots, .{}), 0), .{});
            const valid_length = if (cfg.decode) prepared.kvlen else null;
            const position = try b.arange(cfg.a, .i32, &.{A}, .{});
            const valid_cache = try cacheMask(b, valid_keys, prepared.kvlen, position);
            const k = try maskCacheValues(b, try b.gather(kc, slots, Nb, &.{ a.B, A, a.Hkv, a.D }, .{ .valid_length = valid_length }), valid_cache);
            const v = try maskCacheValues(b, try b.gather(vc, slots, Nb, &.{ a.B, A, a.Hkv, a.D }, .{ .valid_length = valid_length }), valid_cache);
            const mask = try attentionMask(b, cfg, prepared.qpos, prepared.kvlen, position, valid_keys);
            const masked = try maskedScores(b, a, cfg, prepared.q, k, mask, A);
            var op = b.tensorOperation(.{});
            const p = if (cfg.decode) compact: {
                const exp_sink = if (cfg.use_sink) sink: {
                    const maximum = try op.commit(op.fetch(masked, .{}).reduce(&.{A}, .maxf).maxf(op.fetch(t.sink, .{})), .{});
                    break :sink try expDifference(b, t.sink, maximum);
                } else null;
                op = b.tensorOperation(.{});
                const scores = op.fetch(masked, .{});
                var maximum = scores.reduce(&.{A}, .maxf);
                if (cfg.use_sink) maximum = maximum.maxf(op.fetch(t.sink, .{}));
                const e = scores.subf(maximum).exp();
                var sum = e.reduce(&.{A}, .addf);
                if (exp_sink) |s| sum = sum.addf(op.fetch(s, .{}));
                const probabilities = try op.commit(e.divf(sum), .{ .dtype = .bf16 });
                // Empty rows have uniform probabilities from finite sentinels: clear masked ones before the value contraction.
                op = b.tensorOperation(.{});
                break :compact try op.commit(op.where(op.fetch(mask, .{}), .ne, 0, op.fetch(probabilities, .{}), 0.0), .{ .dtype = .bf16 });
            } else tiled: {
                // Separate reductions schedule better for multi-query blocks with the current compiler.
                var m = op.fetch(masked, .{}).reduce(&.{A}, .maxf);
                if (cfg.use_sink) m = m.maxf(op.fetch(t.sink, .{}));
                const maximum = try op.commit(m, .{});
                const e = try maskedExp(b, masked, maximum, mask);
                const exp_sink = if (cfg.use_sink) try expDifference(b, t.sink, maximum) else null;
                op = b.tensorOperation(.{});
                var sum = op.fetch(e, .{}).reduce(&.{A}, .addf);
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
            const Ck = b.axis("Ck", cfg.chunk);
            const Cp = b.axis("Cp", @divExact(cfg.chunk, cfg.pg));
            const t = try declareInputs(b, a);
            const prepared = try prepareQueries(b, cfg, a, t);
            const rows = prepared.pages.axes[0];
            const by_row = try b.reshape(prepared.pages, &.{ rows, C, Cp }, .{});
            const page_op = b.tensorOperation(.{});
            const pages = try page_op.commit(page_op.fetch(by_row, .{}), .{ .axes = &.{ C, rows, Cp } });
            const stats = &.{ a.Hkv, a.G, a.B, a.I };
            const out_axes = &.{ a.B, a.I, a.Hkv, a.G, a.D };
            var op = b.tensorOperation(.{});
            const shift = std.math.log2_int(u64, @intCast(cfg.chunk));
            // With a window, each page row's loop starts at the chunk holding its first visible key. TCL divides
            // by shifts, so chunks that are not a power of two run every chunk and the mask applies the window.
            const window = if (cfg.window > 0 and std.math.isPowerOfTwo(cfg.chunk)) blk: {
                op = b.tensorOperation(.{});
                const start = try op.commit(op.fetch(prepared.first, .{}).subi(cfg.window - 1).binary(.maxi, 0).binary(.shr_arith, shift), .{});
                op = b.tensorOperation(.{});
                const count = try op.commit(op.fetch(prepared.keys, .{}).addi(cfg.chunk - 1).binary(.shr_arith, shift).subi(op.fetch(start, .{})), .{});
                // WORKAROUND (TCC 2026.5.0b0): TCC reads the loop index only as an index, so each trip's chunk per
                // row is built before the loop. Repro: repro_loop_index_as_data.py. Remove once the loop index
                // compiles as data.
                const trip = try b.arange(C.size, .i32, &.{C}, .{});
                op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                const chunks = try op.commit(op.fetch(trip, .{}).addi(op.fetch(start, .{})), .{ .axes = &.{ C, rows } });
                break :blk .{ .chunks = chunks, .trips = try b.reduceMaxI32(count) };
            } else null;
            const n = if (window) |w| w.trips else try b.symExpr(.div, try b.symExpr(.add, try b.reduceMaxI32(prepared.kvlen), cfg.chunk - 1), cfg.chunk);
            var loop = b.openFor(n, .{ try b.full(0, .f32, stats), try b.full(0, .f32, out_axes), try b.full(score_min, .f32, stats) });
            {
                const sum_acc, const qkv_acc, const max_acc = loop.carried;
                const local_pos = try b.arange(cfg.chunk, .i32, &.{Ck}, .{});
                const local_pages = try b.arange(@divExact(cfg.chunk, cfg.pg), .i32, &.{Cp}, .{});
                var row_pages: builder.Tensor = undefined;
                var position: builder.Tensor = undefined;
                var first_keys: builder.Tensor = undefined;
                if (window) |w| {
                    const chunk_index = try b.indexRead(w.chunks, loop.iv);
                    op = b.tensorOperation(.{});
                    const read_index = try op.commit(op.fetch(chunk_index, .{}).binary(.mini, @divExact(cfg.a, cfg.chunk) - 1), .{});
                    // WORKAROUND (TCC 2026.5.0b0): a batched gather of the chunk does not lower
                    // for some shapes. Repro: repro_batched_gather_all_tactics_failed.py. Remove
                    // once batched gathers of several rows compile.
                    row_pages = try selectMetadata(b, by_row, try selector(b, read_index, C, C.size), C);
                    op = b.tensorOperation(.{});
                    const row_offset = try op.commit(op.fetch(chunk_index, .{}).muli(cfg.chunk), .{});
                    const offset = if (prepared.pick) |pick| try selectMetadata(b, row_offset, pick, a.S) else row_offset;
                    op = b.tensorOperation(.{});
                    position = try op.commit(op.fetch(local_pos, .{ .broadcast_to = &.{ a.B, Ck } }).addi(op.fetch(offset, .{})), .{});
                    op = b.tensorOperation(.{});
                    first_keys = try op.commit(op.fetch(local_pages, .{ .broadcast_to = &.{ a.B, Cp } }).muli(cfg.pg).addi(op.fetch(offset, .{})), .{});
                } else {
                    row_pages = try b.indexRead(pages, loop.iv);
                    const offset = try b.symExpr(.mul, loop.iv, cfg.chunk);
                    op = b.tensorOperation(.{});
                    position = try op.commit(op.fetch(local_pos, .{}).addi(op.fetch(offset, .{})), .{});
                    op = b.tensorOperation(.{});
                    first_keys = try op.commit(op.fetch(local_pages, .{}).muli(cfg.pg).addi(op.fetch(offset, .{})), .{});
                }
                const indices = try validIndices(b, try prepared.blockPages(b, a, row_pages), cfg.pages);
                const idx = indices.safe;
                op = b.tensorOperation(.{});
                const valid_pages = try op.commit(op.fetch(indices.valid, .{ .broadcast_to = &.{ a.B, Cp, a.PG } }), .{});
                const valid_keys = try b.reshape(valid_pages, &.{ a.B, Ck }, .{});
                op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                const remaining = try op.commit(op.fetch(prepared.kvlen, .{}).subi(op.fetch(first_keys, .{})), .{});
                op = b.tensorOperation(.{});
                const live_pages = try op.commit(op.where(remaining, .gt, 0, 1, 0), .{});
                op = b.tensorOperation(.{});
                const cvl = try op.commit(op.fetch(live_pages, .{}).reduce(&.{Cp}, .addi), .{});
                const mask = try attentionMask(b, cfg, prepared.qpos, prepared.kvlen, position, valid_keys);
                const k = try b.reshape(try b.gather(t.k_cache, idx, a.P, &.{ a.B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }), &.{ a.B, Ck, a.Hkv, a.D }, .{});
                const v = try b.reshape(try b.gather(t.v_cache, idx, a.P, &.{ a.B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }), &.{ a.B, Ck, a.Hkv, a.D }, .{});
                const masked = try maskedScores(b, a, cfg, prepared.q, k, mask, Ck);
                op = b.tensorOperation(.{});
                const max_cur = try op.commit(op.fetch(masked, .{}).reduce(&.{Ck}, .maxf), .{});
                op = b.tensorOperation(.{ .tactic = .elementwise });
                const max_new = try op.commit(op.fetch(max_cur, .{}).maxf(op.fetch(max_acc, .{})), .{});
                const rescale = try expDifference(b, max_acc, max_new);
                const e = try maskedExp(b, masked, max_new, mask);
                op = b.tensorOperation(.{});
                const sum_cur = try op.commit(op.fetch(e, .{}).reduce(&.{Ck}, .addf), .{});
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

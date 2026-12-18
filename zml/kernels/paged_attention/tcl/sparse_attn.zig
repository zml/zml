//! Furiosa RNGD sparse paged attention TCL kernel (`opts.mask == .indices`).
const std = @import("std");

const builder = @import("dsl/tcl/builder");
const stdx = @import("stdx");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const paged_attn = @import("paged_attn.zig");
const SoftmaxState = paged_attn.SoftmaxState;
const countBefore = paged_attn.countBefore;
const expDifference = paged_attn.expDifference;
const maskCacheValues = paged_attn.maskCacheValues;
const maskedExp = paged_attn.maskedExp;
const mergeSoftmax = paged_attn.mergeSoftmax;
const safeDenominator = paged_attn.safeDenominator;
const score_min = paged_attn.score_min;
const selectMetadata = paged_attn.selectMetadata;
const selector = paged_attn.selector;
const validIndices = paged_attn.validIndices;

const sparse_chunk_keys = 2048;

pub const SparseKeyPlan = struct {
    a: i64,
    nc: i64,
    ck: i64,
    kt: i64,
};

pub fn attendSparse(parameters: anytype, q: Tensor, k_cache: Tensor, v_cache: Tensor, opts: AttentionOptions) Tensor {
    const raw_indices = opts.mask.indices;
    stdx.debug.assert(raw_indices.rank() == 2 and raw_indices.dtype() == .i32, "TCL sparse attention indices must be a rank-2 I32 tensor, got {f}", .{raw_indices.shape()});
    stdx.debug.assert(raw_indices.shape().hasTags(.{ .b, .topk }), "TCL sparse attention indices require .b and .topk tags, got {f}", .{raw_indices.shape()});
    stdx.debug.assert(raw_indices.dim(.b) == q.dim(.b) and raw_indices.dim(.topk) > 0, "TCL sparse attention indices {f} must match queries {f} with positive topk", .{ raw_indices.shape(), q.shape() });
    if (q.dim(.b) == 0) return Tensor.zeroes(q.shape());
    const indices_2d = raw_indices.transpose(.{ .b, .topk });

    const tokens = q.dim(.b);
    const sequences = parameters.seq_lens.dim(.b);
    const hkv = q.dim(.hkv);
    const hg = q.dim(.hg);
    const hd = q.dim(.hd);
    const pg = k_cache.dim(.k_chunk);
    const raw_pages = k_cache.dim(.page);
    const raw_ap = parameters.block_table.dim(.p);
    const raw_k = indices_2d.dim(.topk);
    const scale: f32 = opts.scale orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(hd))));

    const groups: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(hg)) catch unreachable);
    const extra_g = groups - hg;
    // Gather rows of `[Nb, Hkv, D]/bf16` must be at least 32 bytes and 32-byte aligned.
    const d_pad = if (hkv * hd < 16 or @rem(hkv * hd, 16) != 0)
        std.mem.alignForward(i64, @max(hd, 16), 16)
    else
        hd;
    const extra_d = d_pad - hd;
    const extra_pages: i64 = if (raw_pages * pg < 2) 1 else 0;
    const pages = raw_pages + extra_pages;
    stdx.debug.assert(pages * pg <= std.math.maxInt(i32), "TCL sparse attention padded cache slots must fit in I32", .{});

    // 8-entry (32-byte) block_table rows with at least 2 blocks (`repro_gather_one_row_table.py`).
    const min_ap: i64 = if (sequences == 1) 16 else 8;
    const ap8 = @max(min_ap, std.mem.alignForward(i64, raw_ap, 8));
    const extra_ap = ap8 - raw_ap;

    const tg = sparseTokenGroup(tokens, hkv, groups, d_pad);
    const t_pad = std.mem.alignForward(i64, tokens, tg);
    const extra_t = t_pad - tokens;

    const key_plan = sparseKeyPlan(raw_k);
    const extra_k = key_plan.a - raw_k;

    var queries = q.convert(.bf16);
    if (extra_t > 0 or extra_g > 0 or extra_d > 0) {
        queries = queries.pad(0, .{
            .b = Tensor.Pad{ .high = extra_t },
            .hg = Tensor.Pad{ .high = extra_g },
            .hd = Tensor.Pad{ .high = extra_d },
        });
    }
    var table = parameters.block_table;
    if (extra_ap > 0) {
        table = table.pad(-1, .{ .p = Tensor.Pad{ .high = extra_ap } });
    }
    var indices = indices_2d;
    if (extra_t > 0 or extra_k > 0) {
        indices = indices.pad(-1, .{
            .b = Tensor.Pad{ .high = extra_t },
            .topk = Tensor.Pad{ .high = extra_k },
        });
    }
    var kc = k_cache.convert(.bf16);
    var vc = v_cache.convert(.bf16);
    if (extra_pages > 0 or extra_d > 0) {
        kc = kc.pad(0, .{
            .page = Tensor.Pad{ .high = extra_pages },
            .hd = Tensor.Pad{ .high = extra_d },
        });
        vc = vc.pad(0, .{
            .page = Tensor.Pad{ .high = extra_pages },
            .hd = Tensor.Pad{ .high = extra_d },
        });
    }
    var sink = if (opts.sink) |s|
        s.convert(.f32).reshape(.{ .hkv = hkv, .hg = hg })
    else
        Tensor.zeroes(.init(.{ .hkv = hkv, .hg = hg }, .f32));
    if (extra_g > 0) {
        sink = sink.pad(0, .{ .hg = Tensor.Pad{ .high = extra_g } });
    }

    const cfg: SparseCfg = .{
        .t = t_pad,
        .tg = tg,
        .s = sequences,
        .ap = ap8,
        .raw_ap = raw_ap,
        .a = key_plan.a,
        .nc = key_plan.nc,
        .ck = key_plan.ck,
        .kt = key_plan.kt,
        .hkv = hkv,
        .g = groups,
        .d = d_pad,
        .pages = pages,
        .valid_pages = raw_pages,
        .pg = pg,
        .scale = scale,
        .use_sink = opts.sink != null,
    };
    var out = Sparse.call(.{
        .q = queries,
        .pages = table,
        .seq_lens = parameters.seq_lens,
        .query_offsets = parameters.query_start_len,
        .indices = indices,
        .k_cache = kc,
        .v_cache = vc,
        .sink = sink,
    }, .{ .out = queries.shape() }, .{ .cfg = cfg }).out;

    if (extra_t > 0) out = out.slice(.b, .{ .end = tokens });
    if (extra_g > 0) out = out.slice(.hg, .{ .end = hg });
    if (extra_d > 0) out = out.slice(.hd, .{ .end = hd });
    return out.convert(q.dtype());
}

pub fn sparseTokenGroup(tokens: i64, hkv: i64, groups: i64, d_pad: i64) i64 {
    const t_ceil: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(tokens)) catch unreachable);
    var tg: i64 = 4;
    while (tg > 1 and (tg > t_ceil or tg * hkv * groups > 16 or tg * hkv * d_pad > 2048)) {
        tg = @divExact(tg, 2);
    }
    return tg;
}

/// Decompose `raw_k` into power-of-two blocks in `[64, 2048]` so every DPE and VE reduction axis is a power of two.
pub fn sparseKeyPlan(raw_k: i64) SparseKeyPlan {
    if (raw_k <= sparse_chunk_keys) {
        const ck: i64 = @max(64, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(raw_k)) catch unreachable)));
        return .{ .a = ck, .nc = 1, .ck = ck, .kt = 0 };
    }
    const full = @divTrunc(raw_k, sparse_chunk_keys);
    const rem = @rem(raw_k, sparse_chunk_keys);
    if (rem == 0) {
        return .{ .a = full * sparse_chunk_keys, .nc = full, .ck = sparse_chunk_keys, .kt = 0 };
    }
    if (rem > 1024) {
        const nc = full + 1;
        return .{ .a = nc * sparse_chunk_keys, .nc = nc, .ck = sparse_chunk_keys, .kt = 0 };
    }
    const kt: i64 = @max(64, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(rem)) catch unreachable)));
    return .{ .a = full * sparse_chunk_keys + kt, .nc = full, .ck = sparse_chunk_keys, .kt = kt };
}

pub const SparseCfg = struct {
    t: i64,
    tg: i64,
    s: i64,
    ap: i64,
    raw_ap: i64,
    a: i64,
    nc: i64,
    ck: i64,
    kt: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    valid_pages: i64,
    pg: i64,
    scale: f32,
    use_sink: bool = false,
};

/// Narrow synthetic query tiles (< 256 elements) lack DPE value-contraction tactics under
/// `ForLlmModelIOBound`, so fall back to `DefaultWithMaxNumUniqueShapes` there.
fn configureSparse(b: *tcl.Builder, cfg: SparseCfg) void {
    if (cfg.tg * cfg.hkv * cfg.g * cfg.d < 256) b.compilerConfig(.{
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
        .propagate_sparse_axis_from_op = "None",
        .tactic_hint = .{ .DefaultWithMaxNumUniqueShapes = 8 },
        .num_transaction_simulation_per_pe = 1024,
        .dma_preference = 0.8,
    }) else b.compilerConfig(.{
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
        .propagate_sparse_axis_from_op = "None",
        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
        .num_transaction_simulation_per_pe = 1024,
        .dma_preference = 0.8,
    });
}

const SparseAxes = struct {
    T: tcl.Axis,
    TG: tcl.Axis,
    S: tcl.Axis,
    O: tcl.Axis,
    AP: tcl.Axis,
    TB: tcl.Axis,
    L8: tcl.Axis,
    A: tcl.Axis,
    Ck: tcl.Axis,
    Hkv: tcl.Axis,
    G: tcl.Axis,
    D: tcl.Axis,
    P: tcl.Axis,
    PG: tcl.Axis,
    Nb: tcl.Axis,

    fn init(b: *tcl.Builder, cfg: SparseCfg) SparseAxes {
        const ng = @divExact(cfg.t, cfg.tg);
        const T = b.axis("T", cfg.t);
        const A = b.axis("A", cfg.a);
        return .{
            .T = T,
            .TG = if (ng == 1) T else b.axis("TG", cfg.tg),
            .S = b.axis("S", cfg.s),
            .O = b.axis("O", cfg.s + 1),
            .AP = b.axis("AP", cfg.ap),
            .TB = b.axis("TB", cfg.s * @divExact(cfg.ap, 8)),
            .L8 = b.axis("L8", 8),
            .A = A,
            .Ck = if (cfg.nc == 1 and cfg.kt == 0) A else b.axis("Ck", cfg.ck),
            .Hkv = b.axis("Hkv", cfg.hkv),
            .G = b.axis("G", cfg.g),
            .D = b.axis("D", cfg.d),
            .P = b.axis("P", cfg.pages),
            .PG = b.axis("PG", cfg.pg),
            .Nb = b.axis("Nb", cfg.pages * cfg.pg),
        };
    }
};

pub const Sparse = tcl.Kernel(SparseCfg, .{
    .name = "sparse_paged_attention",
    .inputs = &.{ "q", "pages", "seq_lens", "query_offsets", "indices", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: SparseCfg) tcl.FinishError!void {
            configureSparse(b, cfg);
            const a: SparseAxes = .init(b, cfg);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
                .pages = .{ .dtype = .i32, .axes = &.{ a.S, a.AP } },
                .seq_lens = .{ .dtype = .i32, .axes = &.{a.S} },
                .query_offsets = .{ .dtype = .i32, .axes = &.{a.O} },
                .indices = .{ .dtype = .i32, .axes = &.{ a.T, a.A } },
                .k_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .v_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .sink = .{ .dtype = .f32, .axes = &.{ a.Hkv, a.G } },
            });
            const table_blocks = try b.reshape(t.pages, &.{ a.TB, a.L8 }, .{});
            const kc = try b.reshape(t.k_cache, &.{ a.Nb, a.Hkv, a.D }, .{});
            const vc = try b.reshape(t.v_cache, &.{ a.Nb, a.Hkv, a.D }, .{});
            const end_indices = try b.arange(cfg.s + 1, .i32, &.{a.S}, .{ .start = 1 });
            const ends = try selectMetadata(b, t.query_offsets, try selector(b, end_indices, a.O, cfg.s + 1), a.O);
            const all_tokens = try b.arange(cfg.t, .i32, &.{a.T}, .{});
            const sink = if (cfg.use_sink) t.sink else null;

            const ng = @divExact(cfg.t, cfg.tg);
            if (ng == 1) {
                const out = try sparseTokens(b, cfg, a, all_tokens, t.q, t.indices, ends, t.seq_lens, table_blocks, kc, vc, sink);
                return b.ret(&.{out});
            }

            const NG = b.axis("NG", ng);
            const token_grid = try b.reshape(all_tokens, &.{ NG, a.TG }, .{});
            const q_grid = try b.reshape(t.q, &.{ NG, a.TG, a.Hkv, a.G, a.D }, .{});
            const idx_grid = try b.reshape(t.indices, &.{ NG, a.TG, a.A }, .{});
            const active_tokens = try b.reduceMaxI32(ends);
            const trips = try b.symExpr(.div, try b.symExpr(.add, active_tokens, cfg.tg - 1), cfg.tg);
            var loop = b.openFor(trips, .{try b.full(0, .bf16, &.{ NG, a.TG, a.Hkv, a.G, a.D })});
            {
                const tokens = try b.indexRead(token_grid, loop.iv);
                const q_tile = try b.indexRead(q_grid, loop.iv);
                const idx_tile = try b.indexRead(idx_grid, loop.iv);
                const out_tile = try sparseTokens(b, cfg, a, tokens, q_tile, idx_tile, ends, t.seq_lens, table_blocks, kc, vc, sink);
                try loop.yield(.{try b.indexWrite(loop.carried[0], loop.iv, out_tile)});
            }
            b.ret(&.{try b.reshape(loop.results[0], &.{ a.T, a.Hkv, a.G, a.D }, .{})});
        }
    }.run,
});

fn sparseTokens(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    tokens: builder.Tensor,
    q_raw: builder.Tensor,
    idx_tile: builder.Tensor,
    ends: builder.Tensor,
    seq_lens: builder.Tensor,
    table_blocks: builder.Tensor,
    kc: builder.Tensor,
    vc: builder.Tensor,
    sink: ?builder.Tensor,
) tcl.FinishError!builder.Tensor {
    const seq_raw = try countBefore(b, ends, tokens, a.S);
    var op = b.tensorOperation(.{});
    const beyond = try op.commit(op.fetch(seq_raw, .{}).subi(@as(i32, @intCast(cfg.s))), .{});
    op = b.tensorOperation(.{});
    const token_active = try op.commit(op.where(beyond, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const seq = try op.commit(op.fetch(seq_raw, .{}).binary(.mini, @as(i32, @intCast(cfg.s - 1))), .{});
    const own = try selector(b, seq, a.S, cfg.s);
    const seq_len = try selectMetadata(b, seq_lens, own, a.S);
    const max_visible: i32 = @intCast(@min(cfg.raw_ap * cfg.pg, std.math.maxInt(i32)));
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const limit = try op.commit(op.fetch(seq_len, .{}).binary(.maxi, 0).binary(.mini, max_visible).muli(op.fetch(token_active, .{})), .{});
    const blocks_per_seq: i32 = @intCast(@divExact(cfg.ap, 8));
    op = b.tensorOperation(.{});
    const seq_base = try op.commit(op.fetch(seq, .{}).muli(blocks_per_seq), .{});
    // Stage `[TG] -> [TG, Hkv, G]` before scrubbing `[TG, Hkv, G, D]` so a single I32 broadcast
    // never spans >= 16 KiB on wide heads (e.g. Qwen4 `[1, 2, 8, 256]`).
    op = b.tensorOperation(.{});
    const active_heads = try op.commit(op.fetch(token_active, .{ .broadcast_to = &.{ a.TG, a.Hkv, a.G } }), .{});
    const q_tile = try maskCacheValues(b, q_raw, active_heads);

    if (cfg.nc == 1 and cfg.kt == 0) {
        const blk = try sparseBlockScores(b, cfg, a, q_tile, idx_tile, token_active, limit, seq_base, table_blocks, kc, vc, a.Ck);
        op = b.tensorOperation(.{});
        var maximum = try op.commit(op.fetch(blk.masked, .{}).reduce(&.{a.Ck}, .maxf), .{});
        if (sink) |s_logits| {
            op = b.tensorOperation(.{});
            maximum = try op.commit(op.fetch(maximum, .{}).maxf(op.fetch(s_logits, .{})), .{});
        }
        const e = try maskedExp(b, blk.masked, maximum, blk.valid_mask);
        const exp_sink = if (sink) |s_logits| try expDifference(b, s_logits, maximum) else null;
        op = b.tensorOperation(.{});
        var sum_val = op.fetch(e, .{}).reduce(&.{a.Ck}, .addf);
        if (exp_sink) |es| sum_val = sum_val.addf(op.fetch(es, .{}));
        const sum = try op.commit(sum_val, .{});
        const denominator = try safeDenominator(b, sum);
        op = b.tensorOperation(.{});
        const p = try op.commit(op.fetch(e, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
        op = b.tensorOperation(.{});
        return op.commit(op.contract(blk.v, p, &.{ a.TG, a.Hkv, a.G, a.D }), .{ .dtype = .bf16 });
    }

    const head_indices = if (cfg.kt == 0)
        idx_tile
    else blk: {
        const NH = if (cfg.nc == 1) a.Ck else b.axis("NH", cfg.nc * cfg.ck);
        break :blk try b.slice(idx_tile, a.A, 0, &.{ a.TG, NH }, .{});
    };

    var state: SoftmaxState = if (cfg.nc == 1)
        try sparseChunkState(b, cfg, a, q_tile, head_indices, token_active, limit, seq_base, table_blocks, kc, vc, a.Ck)
    else blk: {
        const NC = b.axis("NC", cfg.nc);
        const by_tok = try b.reshape(head_indices, &.{ a.TG, NC, a.Ck }, .{});
        var perm_op = b.tensorOperation(.{});
        const by_chunk = try perm_op.commit(perm_op.fetch(by_tok, .{}), .{ .axes = &.{ NC, a.TG, a.Ck } });
        const stats: []const tcl.Axis = &.{ a.Hkv, a.G, a.TG };
        const out_axes: []const tcl.Axis = &.{ a.TG, a.Hkv, a.G, a.D };
        var kloop = b.openFor(NC, .{ try b.full(score_min, .f32, stats), try b.full(0, .f32, stats), try b.full(0, .f32, out_axes) });
        {
            const chunk_idx = try b.indexRead(by_chunk, kloop.iv);
            const cur = try sparseChunkState(b, cfg, a, q_tile, chunk_idx, token_active, limit, seq_base, table_blocks, kc, vc, a.Ck);
            const merged = try mergeSoftmax(b, .{ .max = kloop.carried[0], .sum = kloop.carried[1], .out = kloop.carried[2] }, cur);
            try kloop.yield(.{ merged.max, merged.sum, merged.out });
        }
        break :blk .{ .max = kloop.results[0], .sum = kloop.results[1], .out = kloop.results[2] };
    };

    if (cfg.kt > 0) {
        const Kt = b.axis("Kt", cfg.kt);
        const tail_indices = try b.slice(idx_tile, a.A, cfg.nc * cfg.ck, &.{ a.TG, Kt }, .{});
        const tail_state = try sparseChunkState(b, cfg, a, q_tile, tail_indices, token_active, limit, seq_base, table_blocks, kc, vc, Kt);
        state = try mergeSoftmax(b, state, tail_state);
    }

    var sum = state.sum;
    var numerator = state.out;
    if (sink) |s_logits| {
        op = b.tensorOperation(.{});
        const maximum = try op.commit(op.fetch(state.max, .{}).maxf(op.fetch(s_logits, .{})), .{});
        const alpha = try expDifference(b, state.max, maximum);
        const exp_sink = try expDifference(b, s_logits, maximum);
        op = b.tensorOperation(.{ .tactic = .elementwise });
        sum = try op.commit(op.fetch(sum, .{}).mulf(op.fetch(alpha, .{})).addf(op.fetch(exp_sink, .{})), .{});
        op = b.tensorOperation(.{});
        numerator = try op.commit(op.fetch(numerator, .{}).mulf(op.fetch(alpha, .{})), .{});
    }
    const denominator = try safeDenominator(b, sum);
    op = b.tensorOperation(.{});
    return op.commit(op.fetch(numerator, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
}

fn sparseChunkState(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    q_tile: builder.Tensor,
    idx_block: builder.Tensor,
    token_active: builder.Tensor,
    limit: builder.Tensor,
    seq_base: builder.Tensor,
    table_blocks: builder.Tensor,
    kc: builder.Tensor,
    vc: builder.Tensor,
    keys_axis: tcl.Axis,
) tcl.FinishError!SoftmaxState {
    const blk = try sparseBlockScores(b, cfg, a, q_tile, idx_block, token_active, limit, seq_base, table_blocks, kc, vc, keys_axis);
    var op = b.tensorOperation(.{});
    const max = try op.commit(op.fetch(blk.masked, .{}).reduce(&.{keys_axis}, .maxf), .{});
    const exps = try maskedExp(b, blk.masked, max, blk.valid_mask);
    op = b.tensorOperation(.{});
    const sum = try op.commit(op.fetch(exps, .{}).reduce(&.{keys_axis}, .addf), .{});
    op = b.tensorOperation(.{});
    const p = try op.commit(op.fetch(exps, .{}).mulf(1.0), .{ .dtype = .bf16 });
    op = b.tensorOperation(.{});
    const out = try op.commit(op.contract(blk.v, p, &.{ a.TG, a.Hkv, a.G, a.D }), .{});
    return .{ .max = max, .sum = sum, .out = out };
}

fn sparseBlockScores(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    q_tile: builder.Tensor,
    idx_block: builder.Tensor,
    token_active: builder.Tensor,
    limit: builder.Tensor,
    seq_base: builder.Tensor,
    table_blocks: builder.Tensor,
    kc: builder.Tensor,
    vc: builder.Tensor,
    keys_axis: tcl.Axis,
) tcl.FinishError!struct { masked: builder.Tensor, valid_mask: builder.Tensor, v: builder.Tensor } {
    const slots = try sparseBlockSlots(b, cfg, a, idx_block, token_active, limit, seq_base, table_blocks, keys_axis);
    const k_raw = try b.gather(kc, slots.read_slots, a.Nb, &.{ a.TG, keys_axis, a.Hkv, a.D }, .{});
    const v_raw = try b.gather(vc, slots.read_slots, a.Nb, &.{ a.TG, keys_axis, a.Hkv, a.D }, .{});
    const cache_mask = if (cfg.hkv > 1 and cfg.hkv * cfg.d >= 4096) blk: {
        var mask_op = b.tensorOperation(.{});
        break :blk try mask_op.commit(mask_op.fetch(slots.valid_mask, .{ .broadcast_to = &.{ a.TG, keys_axis, a.Hkv } }), .{});
    } else slots.valid_mask;
    const k_tile = try maskCacheValues(b, k_raw, cache_mask);
    const v_tile = try maskCacheValues(b, v_raw, cache_mask);
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q_tile, k_tile, &.{ a.Hkv, a.G, a.TG, keys_axis }).mulf(cfg.scale), .{});
    op = b.tensorOperation(.{});
    const sv = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(slots.valid_mask, .{}), .ne, 0, sv, score_min), .{});
    return .{ .masked = masked, .valid_mask = slots.valid_mask, .v = v_tile };
}

fn sparseBlockSlots(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    idx_block: builder.Tensor,
    token_active: builder.Tensor,
    limit: builder.Tensor,
    seq_base: builder.Tensor,
    table_blocks: builder.Tensor,
    keys_axis: tcl.Axis,
) tcl.FinishError!struct { read_slots: builder.Tensor, valid_mask: builder.Tensor } {
    var op = b.tensorOperation(.{});
    const nonneg = try op.commit(op.where(idx_block, .ge, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const safe_idx = try op.commit(op.fetch(idx_block, .{}).binary(.maxi, 0), .{});
    op = b.tensorOperation(.{});
    const rem_seq = try op.commit(op.fetch(safe_idx, .{}).subi(op.fetch(limit, .{})), .{});
    op = b.tensorOperation(.{});
    const in_seq = try op.commit(op.where(rem_seq, .lt, 0, 1, 0), .{});
    const max_table_pos: i32 = @intCast(@min(cfg.ap * cfg.pg, std.math.maxInt(i32)) - 1);
    op = b.tensorOperation(.{});
    const clamped_idx = try op.commit(op.fetch(safe_idx, .{}).binary(.mini, max_table_pos), .{});

    var page_col: builder.Tensor = undefined;
    var page_off: ?builder.Tensor = null;
    if (cfg.pg == 1) {
        page_col = clamped_idx;
    } else if (std.math.isPowerOfTwo(@as(u64, @intCast(cfg.pg)))) {
        const shift: i32 = @intCast(std.math.log2_int(u64, @intCast(cfg.pg)));
        const mask_pg: i32 = @intCast(cfg.pg - 1);
        op = b.tensorOperation(.{});
        page_col = try op.commit(op.fetch(clamped_idx, .{}).binary(.shr_arith, shift), .{});
        op = b.tensorOperation(.{});
        page_off = try op.commit(op.fetch(clamped_idx, .{}).binary(.bit_andi, mask_pg), .{});
    } else {
        // Exact Q31 division by compile-time `pg` across `[0, maxInt(i32)]` with a ±1 remainder fixup.
        const pg_i32: i32 = @intCast(cfg.pg);
        const factor: i32 = @intCast(@divFloor(@as(i64, 1) << 31, cfg.pg));
        op = b.tensorOperation(.{});
        const q0 = try op.commit(op.fetch(clamped_idx, .{}).binary(.mul_q31, factor), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const r0 = try op.commit(op.fetch(q0, .{}).muli(-pg_i32).addi(op.fetch(clamped_idx, .{})), .{});
        op = b.tensorOperation(.{});
        const inc = try op.commit(op.where(r0, .ge, pg_i32, 1, 0), .{});
        op = b.tensorOperation(.{});
        const dec = try op.commit(op.where(r0, .lt, 0, 1, 0), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        page_col = try op.commit(op.fetch(q0, .{}).addi(op.fetch(inc, .{})).subi(op.fetch(dec, .{})), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        page_off = try op.commit(op.fetch(page_col, .{}).muli(-pg_i32).addi(op.fetch(clamped_idx, .{})), .{});
    }

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const blk_idx = try op.commit(op.fetch(page_col, .{}).binary(.shr_arith, 3).addi(op.fetch(seq_base, .{})), .{});
    op = b.tensorOperation(.{});
    const col_idx = try op.commit(op.fetch(page_col, .{}).binary(.bit_andi, 7), .{});
    const blk_rows = try b.gather(table_blocks, blk_idx, a.TB, &.{ a.TG, keys_axis, a.L8 }, .{});
    const lanes = try b.arange(8, .i32, &.{a.L8}, .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const dist = try op.commit(op.fetch(col_idx, .{}).subi(op.fetch(lanes, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const picked = try op.commit(op.where(op.fetch(dist, .{}), .eq, 0, op.fetch(blk_rows, .{}), 0), .{});
    op = b.tensorOperation(.{});
    const phys_page = try op.commit(op.fetch(picked, .{}).reduce(&.{a.L8}, .addi), .{});

    const pages = try validIndices(b, phys_page, cfg.valid_pages);
    const safe_slot = if (page_off) |off| blk: {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        break :blk try op.commit(op.fetch(pages.safe, .{}).muli(@as(i32, @intCast(cfg.pg))).addi(op.fetch(off, .{})), .{});
    } else pages.safe;

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const valid_key = try op.commit(op.fetch(nonneg, .{}).muli(op.fetch(in_seq, .{})).muli(op.fetch(pages.valid, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const valid_mask = try op.commit(op.fetch(valid_key, .{}).muli(op.fetch(token_active, .{})), .{});
    op = b.tensorOperation(.{});
    const spread = try op.commit(op.fetch(try b.arange(keys_axis.size, .i32, &.{keys_axis}, .{}), .{}).binary(.mini, @as(i32, @intCast(cfg.pages * cfg.pg - 1))), .{});
    op = b.tensorOperation(.{});
    const read_slots = try op.commit(op.where(op.fetch(valid_mask, .{}), .ne, 0, op.fetch(safe_slot, .{}), op.fetch(spread, .{ .broadcast_to = &.{ a.TG, keys_axis } })), .{});
    return .{ .read_slots = read_slots, .valid_mask = valid_mask };
}

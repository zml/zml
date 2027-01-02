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
const cacheMask = paged_attn.cacheMask;
const countBefore = paged_attn.countBefore;
const expDifference = paged_attn.expDifference;
const maskCacheValues = paged_attn.maskCacheValues;
const maskedExp = paged_attn.maskedExp;
const mergeSoftmax = paged_attn.mergeSoftmax;
const prefill_block = paged_attn.prefill_block;
const safeDenominator = paged_attn.safeDenominator;
const score_min = paged_attn.score_min;
const selectMetadata = paged_attn.selectMetadata;
const selector = paged_attn.selector;
const upcastKv = paged_attn.upcastKv;
const validIndices = paged_attn.validIndices;

const sparse_chunk_keys = 256;

fn gcd(a_: i64, b_: i64) i64 {
    var a = a_;
    var b = b_;
    while (b != 0) {
        const t = @rem(a, b);
        a = b;
        b = t;
    }
    return a;
}

fn lcm(a: i64, b: i64) i64 {
    return @divExact(a, gcd(a, b)) * b;
}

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

    // Gather rows of `[Nb, Hkv, D]/bf16` must be at least 32 bytes and 32-byte aligned.
    const d_pad = if (hkv * hd < 16 or @rem(hkv * hd, 16) != 0)
        std.mem.alignForward(i64, @max(hd, 16), 16)
    else
        hd;
    const extra_d = d_pad - hd;
    const extra_pages: i64 = if (raw_pages * pg < 2) 1 else 0;
    const pages = raw_pages + extra_pages;
    stdx.debug.assert(pages * pg <= std.math.maxInt(i32), "TCL sparse attention padded cache slots must fit in I32", .{});

    const tg = sparseTokenGroup(tokens, hkv, hg, d_pad);
    const t_pad = std.mem.alignForward(i64, tokens, tg);
    const extra_t = t_pad - tokens;

    const key_plan = sparseKeyPlan(raw_k);
    const extra_k = key_plan.a - raw_k;

    // For prefill (`tokens > 16`) with power-of-two pages `2..128`, enable the on-device
    // page-shared dense-prefix `Flash` fast path alongside the general sparse fallback.
    // When every active row's valid indices form a contiguous prefix `[0, 1, ..., count-1]`
    // (100% of Qwen4 <= 4K prefill), each KV page is gathered once per 32-token query block
    // instead of per-token random slot gathers (~25-35x lower HBM traffic), while non-prefix
    // rows zero-trip `Flash` and execute the general sparse loop with zero false positives.
    const use_dense_flash = tokens > 16 and
        pg >= 2 and
        pg <= 128 and
        std.math.isPowerOfTwo(@as(u64, @intCast(pg))) and
        key_plan.a >= 64;
    const dense_chunk: i64 = if (use_dense_flash) @max(pg, 128) else 0;
    const dense_cp: i64 = if (use_dense_flash) @divExact(dense_chunk, pg) else 0;
    // Enable the inline 2x16-bit VE bitmask `Flash` tier for `KV > 2K` 4-token-block-aligned
    // selections (100% of Qwen4 2K..64K prefill) whenever pages are multiples of 4 and chunk == 128.
    const use_bitmask_flash = use_dense_flash and
        pg >= 4 and
        @rem(pg, 4) == 0 and
        @rem(key_plan.a, 4) == 0 and
        dense_chunk == 128;

    // 8-entry (32-byte) block_table rows, also aligned to `dense_cp` when dense Flash is enabled.
    const ap_align: i64 = if (use_dense_flash) lcm(8, dense_cp) else 8;
    const ap8 = @max(ap_align, std.mem.alignForward(i64, raw_ap, ap_align));
    const extra_ap = ap8 - raw_ap;
    const dense_ap: i64 = if (use_dense_flash)
        @min(ap8, std.mem.alignForward(i64, std.math.divCeil(i64, key_plan.a, pg) catch unreachable, dense_cp))
    else
        0;
    const dense_b: i64 = if (use_dense_flash)
        (std.math.divCeil(i64, t_pad, prefill_block) catch unreachable) + sequences - 1
    else
        0;

    const native_fp8 = k_cache.dtype() == v_cache.dtype() and
        (k_cache.dtype() == .f8e4m3fn or k_cache.dtype() == .f8e5m2) and
        extra_d == 0 and @rem(hkv * d_pad, 32) == 0;
    const kv_dtype: tcl.DType = if (native_fp8) tcl.from(k_cache.dtype()) else .bf16;

    var queries = q.convert(.bf16);
    if (extra_t > 0 or extra_d > 0) {
        queries = queries.pad(0, .{
            .b = Tensor.Pad{ .high = extra_t },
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
    var kc = if (native_fp8) k_cache else k_cache.convert(.bf16);
    var vc = if (native_fp8) v_cache else v_cache.convert(.bf16);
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
    const sink = if (opts.sink) |s|
        s.convert(.f32).reshape(.{ .hkv = hkv, .hg = hg })
    else
        Tensor.zeroes(.init(.{ .hkv = hkv, .hg = hg }, .f32));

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
        .g = hg,
        .d = d_pad,
        .pages = pages,
        .valid_pages = raw_pages,
        .pg = pg,
        .scale = scale,
        .kv_dtype = kv_dtype,
        .use_sink = opts.sink != null,
        .dense_b = dense_b,
        .dense_i = if (use_dense_flash) prefill_block else 0,
        .dense_ap = dense_ap,
        .dense_chunk = dense_chunk,
        .use_bitmask_flash = use_bitmask_flash,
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
    if (extra_d > 0) out = out.slice(.hd, .{ .end = hd });
    return out.convert(q.dtype());
}

pub fn sparseTokenGroup(tokens: i64, hkv: i64, groups: i64, d_pad: i64) i64 {
    const t_ceil: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(tokens)) catch unreachable);
    var tg: i64 = 8;
    while (tg > 1 and (tg > t_ceil or tg * hkv * groups > 64 or tg * hkv * d_pad > 4096)) {
        tg = @divExact(tg, 2);
    }
    return tg;
}

/// Decompose `raw_k` into power-of-two blocks so every DPE and VE reduction axis is a power of two.
/// Small selections (`<= 256`) stay straight-line fusible (`nc == 1, kt == 0`); larger selections
/// chunk by `256` (`kt == 0`) so `sparseTokens` can early-exit on the last active key chunk.
pub fn sparseKeyPlan(raw_k: i64) SparseKeyPlan {
    if (raw_k <= sparse_chunk_keys) {
        const ck: i64 = @max(64, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(raw_k)) catch unreachable)));
        return .{ .a = ck, .nc = 1, .ck = ck, .kt = 0 };
    }
    const nc = std.math.divCeil(i64, raw_k, sparse_chunk_keys) catch unreachable;
    return .{ .a = nc * sparse_chunk_keys, .nc = nc, .ck = sparse_chunk_keys, .kt = 0 };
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
    kv_dtype: tcl.DType = .bf16,
    use_sink: bool = false,
    /// Optional page-shared dense-prefix `Flash` fast-path geometry (`dense_b > 0` enables it).
    dense_b: i64 = 0,
    dense_i: i64 = 0,
    dense_ap: i64 = 0,
    dense_chunk: i64 = 0,
    /// Optional 2x16-bit VE bitmask `Flash` tier for `KV > 2K` 4-block-aligned selections.
    use_bitmask_flash: bool = false,
};

/// Narrow synthetic query tiles (< 256 elements) lack DPE value-contraction tactics under
/// `ForLlmModelIOBound`, so fall back to `DefaultWithMaxNumUniqueShapes` there.
fn configureSparse(b: *tcl.Builder, cfg: SparseCfg) void {
    const sparse_prop: []const u8 = if (cfg.dense_b > 0) "Gather" else "None";
    if (cfg.tg * cfg.hkv * cfg.g * cfg.d < 256) b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .propagate_sparse_axis_from_op = sparse_prop,
        .tactic_hint = .{ .DefaultWithMaxNumUniqueShapes = 8 },
        .dma_preference = 0.5,
        .control_tu_clock_stall_cycles = 0,
    }) else b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .propagate_sparse_axis_from_op = sparse_prop,
        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
        .dma_preference = 0.5,
        .control_tu_clock_stall_cycles = 0,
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
            const ng = @divExact(cfg.t, cfg.tg);
            if (ng == 1 and cfg.nc == 1) b.fuse();
            configureSparse(b, cfg);
            const a: SparseAxes = .init(b, cfg);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
                .pages = .{ .dtype = .i32, .axes = &.{ a.S, a.AP } },
                .seq_lens = .{ .dtype = .i32, .axes = &.{a.S} },
                .query_offsets = .{ .dtype = .i32, .axes = &.{a.O} },
                .indices = .{ .dtype = .i32, .axes = &.{ a.T, a.A } },
                .k_cache = .{ .dtype = cfg.kv_dtype, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .v_cache = .{ .dtype = cfg.kv_dtype, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .sink = .{ .dtype = .f32, .axes = &.{ a.Hkv, a.G } },
            });
            const table_blocks = try b.reshape(t.pages, &.{ a.TB, a.L8 }, .{});
            const kc = try b.reshape(t.k_cache, &.{ a.Nb, a.Hkv, a.D }, .{});
            const vc = try b.reshape(t.v_cache, &.{ a.Nb, a.Hkv, a.D }, .{});
            const end_indices = try b.arange(cfg.s + 1, .i32, &.{a.S}, .{ .start = 1 });
            const ends = try selectMetadata(b, t.query_offsets, try selector(b, end_indices, a.O, cfg.s + 1), a.O);
            const all_tokens = try b.arange(cfg.t, .i32, &.{a.T}, .{});
            const sink = if (cfg.use_sink) t.sink else null;

            // Hoist per-token sequence metadata out of the `NG` tile loop.
            const seq_raw = try countBefore(b, ends, all_tokens, a.S);
            var op = b.tensorOperation(.{});
            const beyond = try op.commit(op.fetch(seq_raw, .{}).subi(@as(i32, @intCast(cfg.s))), .{});
            op = b.tensorOperation(.{});
            const all_active = try op.commit(op.where(beyond, .lt, 0, 1, 0), .{});
            op = b.tensorOperation(.{});
            const all_seq = try op.commit(op.fetch(seq_raw, .{}).binary(.mini, @as(i32, @intCast(cfg.s - 1))), .{});
            const all_own = try selector(b, all_seq, a.S, cfg.s);
            const all_seq_len = try selectMetadata(b, t.seq_lens, all_own, a.S);
            const max_visible: i32 = @intCast(@min(cfg.raw_ap * cfg.pg, std.math.maxInt(i32)));
            op = b.tensorOperation(.{ .tactic = .elementwise });
            const all_limit = try op.commit(op.fetch(all_seq_len, .{}).binary(.maxi, 0).binary(.mini, max_visible).muli(op.fetch(all_active, .{})), .{});
            const blocks_per_seq: i32 = @intCast(@divExact(cfg.ap, 8));
            op = b.tensorOperation(.{});
            const all_seq_base = try op.commit(op.fetch(all_seq, .{}).muli(blocks_per_seq), .{});

            if (ng == 1) {
                const out = try sparseTokens(b, cfg, a, t.q, t.indices, all_active, all_limit, all_seq_base, table_blocks, kc, vc, sink);
                return b.ret(&.{out});
            }

            const NG = b.axis("NG", ng);
            const q_grid = try b.reshape(t.q, &.{ NG, a.TG, a.Hkv, a.G, a.D }, .{});
            const idx_grid = try b.reshape(t.indices, &.{ NG, a.TG, a.A }, .{});
            const active_grid = try b.reshape(all_active, &.{ NG, a.TG }, .{});
            const limit_grid = try b.reshape(all_limit, &.{ NG, a.TG }, .{});
            const seq_base_grid = try b.reshape(all_seq_base, &.{ NG, a.TG }, .{});

            if (cfg.dense_b > 0) {
                const start_indices = try b.arange(cfg.s, .i32, &.{a.S}, .{});
                const starts = try selectMetadata(b, t.query_offsets, try selector(b, start_indices, a.O, cfg.s + 1), a.O);
                const prefix = try detectDensePrefix(b, cfg, a, NG, t.indices, all_limit);
                const db = try prepareDenseBlocks(b, cfg, a, t.q, t.pages, starts, ends, all_tokens, all_active, all_own);
                const cnt_raw = try b.gather(prefix.count, db.qidx, a.T, &.{ db.B, db.I }, .{});
                op = b.tensorOperation(.{ .tactic = .elementwise });
                const cnt_blk = try op.commit(op.fetch(cnt_raw, .{}).muli(op.fetch(db.live, .{})), .{});

                const dense_out = try densePrefixFlash(
                    b,
                    cfg,
                    a,
                    db,
                    cnt_blk,
                    prefix.any_mismatch,
                    t.k_cache,
                    t.v_cache,
                    sink,
                );

                // Tier 2 (optional): zero-scatter inline 2x16-bit VE bitmask `Flash` for
                // `KV > 2K` 4-token-block-aligned selections (exits with 0 trips when
                // `any_mismatch == 0` or `struct_ok == 0`, and falls back to exact sparse
                // if the pigeonhole uniqueness check detects any duplicate/overlap).
                var bm_out_opt: ?builder.Tensor = null;
                var need_sparse = prefix.any_mismatch;
                if (cfg.use_bitmask_flash) {
                    const b4 = try extractBlock4AndTails(b, cfg, a, NG, t.indices, prefix.in_bounds);
                    const bm = try bitmaskFlash(
                        b,
                        cfg,
                        a,
                        db,
                        all_limit,
                        cnt_blk,
                        b4,
                        prefix.any_mismatch,
                        t.k_cache,
                        t.v_cache,
                        sink,
                    );
                    bm_out_opt = bm.out;
                    op = b.tensorOperation(.{});
                    const not_bm = try op.commit(op.where(bm.use_bm, .eq, 0, 1, 0), .{});
                    op = b.tensorOperation(.{ .tactic = .elementwise });
                    need_sparse = try op.commit(
                        op.fetch(prefix.any_mismatch, .{}).muli(op.fetch(not_bm, .{})),
                        .{},
                    );
                }

                // Tier 3: general sparse fallback (`0` trips whenever Tier 1 or Tier 2 handled all rows).
                const grp_active: builder.Tensor = if (cfg.tg == 1)
                    try b.reshape(all_active, &.{NG}, .{})
                else blk: {
                    var g_op = b.tensorOperation(.{});
                    break :blk try g_op.commit(g_op.fetch(active_grid, .{}).reduce(&.{a.TG}, .maxi), .{});
                };
                op = b.tensorOperation(.{ .tactic = .elementwise });
                const grp_active_sparse = try op.commit(
                    op.fetch(grp_active, .{}).muli(op.fetch(need_sparse, .{})),
                    .{},
                );
                const gpos1 = try b.arange(ng + 1, .i32, &.{NG}, .{ .start = 1 });
                op = b.tensorOperation(.{ .tactic = .elementwise });
                const gact_pos = try op.commit(op.fetch(grp_active_sparse, .{}).muli(op.fetch(gpos1, .{})), .{});
                const sp_trips = try b.reduceMaxI32(gact_pos);

                var sp_loop = b.openForBounded(NG, sp_trips, .{try b.full(0, .bf16, &.{ NG, a.TG, a.Hkv, a.G, a.D })});
                {
                    const q_tile = try b.indexRead(q_grid, sp_loop.iv);
                    const idx_tile = try b.indexRead(idx_grid, sp_loop.iv);
                    const token_active = try b.indexRead(active_grid, sp_loop.iv);
                    const limit = try b.indexRead(limit_grid, sp_loop.iv);
                    const seq_base = try b.indexRead(seq_base_grid, sp_loop.iv);
                    const out_tile = try sparseTokens(b, cfg, a, q_tile, idx_tile, token_active, limit, seq_base, table_blocks, kc, vc, sink);
                    try sp_loop.yield(.{try b.indexWrite(sp_loop.carried[0], sp_loop.iv, out_tile)});
                }
                const sparse_out = try b.reshape(sp_loop.results[0], &.{ a.T, a.Hkv, a.G, a.D }, .{});
                const non_dense_out: builder.Tensor = if (bm_out_opt) |bm_out| blk: {
                    op = b.tensorOperation(.{ .tactic = .elementwise });
                    const bm_v = op.fetch(bm_out, .{});
                    const sp_v = op.fetch(sparse_out, .{});
                    break :blk try op.commit(op.where(op.fetch(need_sparse, .{}), .eq, 0, bm_v, sp_v), .{ .dtype = .bf16 });
                } else sparse_out;
                op = b.tensorOperation(.{ .tactic = .elementwise });
                const dense_v = op.fetch(dense_out, .{});
                const other_v = op.fetch(non_dense_out, .{});
                const final_out = try op.commit(op.where(op.fetch(prefix.any_mismatch, .{}), .eq, 0, dense_v, other_v), .{ .dtype = .bf16 });
                return b.ret(&.{final_out});
            }

            const active_tokens = try b.reduceMaxI32(ends);
            const trips = try b.symExpr(.div, try b.symExpr(.add, active_tokens, cfg.tg - 1), cfg.tg);
            var loop = b.openFor(trips, .{try b.full(0, .bf16, &.{ NG, a.TG, a.Hkv, a.G, a.D })});
            {
                const q_tile = try b.indexRead(q_grid, loop.iv);
                const idx_tile = try b.indexRead(idx_grid, loop.iv);
                const token_active = try b.indexRead(active_grid, loop.iv);
                const limit = try b.indexRead(limit_grid, loop.iv);
                const seq_base = try b.indexRead(seq_base_grid, loop.iv);
                const out_tile = try sparseTokens(b, cfg, a, q_tile, idx_tile, token_active, limit, seq_base, table_blocks, kc, vc, sink);
                try loop.yield(.{try b.indexWrite(loop.carried[0], loop.iv, out_tile)});
            }
            b.ret(&.{try b.reshape(loop.results[0], &.{ a.T, a.Hkv, a.G, a.D }, .{})});
        }
    }.run,
});

/// Exact on-device prefix detector: returns per-token valid index count (`count[t] in [0, min(A, limit[t])]`)
/// and scalar `any_mismatch in {0, 1}`. `any_mismatch == 0` iff for EVERY token `t` and column `c in 0..A-1`,
/// `c < count[t] => (indices[t, c] == c and 0 <= indices[t, c] < limit[t])` and
/// `c >= count[t] => !(0 <= indices[t, c] < limit[t])`. Zero false positives on duplicates, holes,
/// out-of-order rows, or OOB entries.
fn detectDensePrefix(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    NG: tcl.Axis,
    indices: builder.Tensor,
    all_limit: builder.Tensor,
) tcl.FinishError!struct { in_bounds: builder.Tensor, count: builder.Tensor, any_mismatch: builder.Tensor } {
    var op = b.tensorOperation(.{});
    const nonneg = try op.commit(op.where(indices, .ge, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const rem_lim = try op.commit(op.fetch(indices, .{}).subi(op.fetch(all_limit, .{})), .{});
    op = b.tensorOperation(.{});
    const in_lim = try op.commit(op.where(rem_lim, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const in_bounds = try op.commit(op.fetch(nonneg, .{}).muli(op.fetch(in_lim, .{})), .{});
    op = b.tensorOperation(.{});
    const count = try op.commit(op.fetch(in_bounds, .{}).reduce(&.{a.A}, .addi), .{});

    const cols = try b.arange(cfg.a, .i32, &.{a.A}, .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const col_diff = try op.commit(op.fetch(cols, .{}).subi(op.fetch(count, .{})), .{ .axes = &.{ a.T, a.A } });
    op = b.tensorOperation(.{});
    const in_pref = try op.commit(op.where(col_diff, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const eq_diff = try op.commit(op.fetch(indices, .{}).subi(op.fetch(cols, .{})), .{});
    op = b.tensorOperation(.{});
    const idx_eq = try op.commit(op.where(eq_diff, .eq, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const ok_pref = try op.commit(op.fetch(idx_eq, .{}).muli(op.fetch(in_bounds, .{})), .{});
    op = b.tensorOperation(.{});
    const bad_pref = try op.commit(op.where(ok_pref, .eq, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const mismatch = try op.commit(op.where(op.fetch(in_pref, .{}), .ne, 0, op.fetch(bad_pref, .{}), op.fetch(in_bounds, .{})), .{});
    op = b.tensorOperation(.{});
    const row_mis = try op.commit(op.fetch(mismatch, .{}).reduce(&.{a.A}, .maxi), .{});
    const grp_mis: builder.Tensor = if (cfg.tg == 1)
        try b.reshape(row_mis, &.{NG}, .{})
    else blk: {
        const row_mis_g = try b.reshape(row_mis, &.{ NG, a.TG }, .{});
        var g_op = b.tensorOperation(.{});
        break :blk try g_op.commit(g_op.fetch(row_mis_g, .{}).reduce(&.{a.TG}, .maxi), .{});
    };
    const any_mismatch = try b.reduceMaxI32(grp_mis);
    return .{ .in_bounds = in_bounds, .count = count, .any_mismatch = any_mismatch };
}

const DenseBlocks = struct {
    B: tcl.Axis,
    I: tcl.Axis,
    R: tcl.Axis,
    active_heads: builder.Tensor,
    live: builder.Tensor,
    qidx: builder.Tensor,
    q_blk: builder.Tensor,
    bp_full: builder.Tensor,
    row: builder.Tensor,
};

fn prepareDenseBlocks(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    q_in: builder.Tensor,
    pages_in: builder.Tensor,
    starts: builder.Tensor,
    ends: builder.Tensor,
    all_tokens: builder.Tensor,
    all_active: builder.Tensor,
    all_own: builder.Tensor,
) tcl.FinishError!DenseBlocks {
    const B = b.axis("DB", cfg.dense_b);
    const I = b.axis("DI", cfg.dense_i);
    const R = b.axis("DR", cfg.dense_b * cfg.dense_i);
    const shift_i: i32 = @intCast(std.math.log2_int(u64, @intCast(cfg.dense_i)));

    // Scrub inactive query rows once so NaN/Inf in padded queries never enters DPE.
    var op = b.tensorOperation(.{});
    const active_heads = try op.commit(op.fetch(all_active, .{ .broadcast_to = &.{ a.T, a.Hkv, a.G } }), .{});
    const q_clean = try maskCacheValues(b, q_in, active_heads);

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const qlen = try op.commit(op.fetch(ends, .{}).subi(op.fetch(starts, .{})), .{});
    op = b.tensorOperation(.{});
    const blocks = try op.commit(op.fetch(qlen, .{}).addi(@as(i32, @intCast(cfg.dense_i - 1))).binary(.shr_arith, shift_i), .{});
    op = b.tensorOperation(.{});
    const block_end = try op.commit(op.fetch(blocks, .{}).cumsum(&.{a.S}), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const block_start = try op.commit(op.fetch(block_end, .{}).subi(op.fetch(blocks, .{})), .{});
    const block_ids = try b.arange(cfg.dense_b, .i32, &.{B}, .{});
    const seq_of_block = try countBefore(b, block_end, block_ids, a.S);
    op = b.tensorOperation(.{});
    const b_beyond = try op.commit(op.fetch(seq_of_block, .{}).subi(@as(i32, @intCast(cfg.s))), .{});
    op = b.tensorOperation(.{});
    const live_block = try op.commit(op.where(b_beyond, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const seq_cl = try op.commit(op.fetch(seq_of_block, .{}).binary(.mini, @as(i32, @intCast(cfg.s - 1))), .{});
    const pick = try selector(b, seq_cl, a.S, cfg.s);
    const block_begin = try selectMetadata(b, block_start, pick, a.S);
    const begin = try selectMetadata(b, starts, pick, a.S);
    const query_length = try selectMetadata(b, qlen, pick, a.S);
    const local_rows = try b.arange(cfg.dense_i, .i32, &.{I}, .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const first_row = try op.commit(op.fetch(block_ids, .{}).subi(op.fetch(block_begin, .{})).muli(@as(i32, @intCast(cfg.dense_i))), .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const qi = try op.commit(op.fetch(first_row, .{}).addi(op.fetch(local_rows, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const remaining = try op.commit(op.fetch(qi, .{}).subi(op.fetch(query_length, .{})), .{});
    op = b.tensorOperation(.{});
    const inside = try op.commit(op.where(remaining, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const live = try op.commit(op.fetch(inside, .{}).muli(op.fetch(live_block, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const qidx = try op.commit(op.fetch(qi, .{}).addi(op.fetch(begin, .{})).muli(op.fetch(live, .{})), .{});
    const q_blk = try b.gather(q_clean, qidx, a.T, &.{ B, I, a.Hkv, a.G, a.D }, .{});

    const bp_full: builder.Tensor = if (cfg.s >= 2 and cfg.dense_b >= 2 and cfg.ap >= 8 and @rem(cfg.ap, 8) == 0)
        try b.gather(pages_in, seq_cl, a.S, &.{ B, a.AP }, .{})
    else if (cfg.s == 1) blk: {
        const flat_p = try b.reshape(pages_in, &.{a.AP}, .{});
        var bp_op = b.tensorOperation(.{});
        break :blk try bp_op.commit(bp_op.fetch(flat_p, .{ .broadcast_to = &.{ B, a.AP } }), .{});
    } else try selectMetadata(b, pages_in, pick, a.S);

    const token_begin = try selectMetadata(b, starts, all_own, a.S);
    const token_block = try selectMetadata(b, block_start, all_own, a.S);
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const row = try op.commit(
        op.fetch(token_block, .{}).muli(@as(i32, @intCast(cfg.dense_i))).addi(op.fetch(all_tokens, .{})).subi(op.fetch(token_begin, .{})).binary(.maxi, 0).binary(.mini, @as(i32, @intCast(cfg.dense_b * cfg.dense_i - 1))),
        .{},
    );

    return .{
        .B = B,
        .I = I,
        .R = R,
        .active_heads = active_heads,
        .live = live,
        .qidx = qidx,
        .q_blk = q_blk,
        .bp_full = bp_full,
        .row = row,
    };
}

/// Page-shared `Flash` fast path for dense-prefix prefill (`any_mismatch == 0`).
/// Reuses packed `[B, I=32]` query blocks, gathers each KV page once per block with causal
/// `valid_length` pruning, scrubs unwritten/invalid cache slots to prevent `NaN`/`Inf`
/// poisoning, and exits with `0` loop trips when `any_mismatch != 0`.
fn densePrefixFlash(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    db: DenseBlocks,
    cnt_blk: builder.Tensor,
    any_mismatch: builder.Tensor,
    k_cache: builder.Tensor,
    v_cache: builder.Tensor,
    sink: ?builder.Tensor,
) tcl.FinishError!builder.Tensor {
    const B = db.B;
    const I = db.I;
    const R = db.R;
    const cp_val = @divExact(cfg.dense_chunk, cfg.pg);
    const c_val = @divExact(cfg.dense_ap, cp_val);
    const C = b.axis("DC", c_val);
    const Cp = b.axis("DCp", cp_val);
    const chunk_keys: []const tcl.Axis = &.{ Cp, a.PG };

    var op = b.tensorOperation(.{});
    const gkv_raw = try op.commit(op.fetch(cnt_blk, .{}).reduce(&.{I}, .maxi), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const gkv_v = op.fetch(gkv_raw, .{});
    const gather_kvlen = try op.commit(op.where(op.fetch(any_mismatch, .{}), .eq, 0, gkv_v, 0), .{});

    // Zero-`sym_expr` dynamic chunk trip count (`0` when `any_mismatch != 0`).
    const c_starts = try b.arange(c_val * cfg.dense_chunk, .i32, &.{C}, .{ .step = cfg.dense_chunk });
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const c_diff = try op.commit(op.fetch(c_starts, .{}).subi(op.fetch(gather_kvlen, .{})), .{ .axes = &.{ B, C } });
    op = b.tensorOperation(.{});
    const c_need = try op.commit(op.where(c_diff, .lt, 0, 1, 0), .{});
    const c_any: builder.Tensor = if (cfg.dense_b == 1)
        try b.reshape(c_need, &.{C}, .{})
    else blk: {
        var r_op = b.tensorOperation(.{});
        break :blk try r_op.commit(r_op.fetch(c_need, .{}).reduce(&.{B}, .maxi), .{});
    };
    const c_pos1 = try b.arange(c_val + 1, .i32, &.{C}, .{ .start = 1 });
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const c_act = try op.commit(op.fetch(c_any, .{}).muli(op.fetch(c_pos1, .{})), .{});
    const flash_trips = try b.reduceMaxI32(c_act);

    const bp_d = if (cfg.dense_ap == cfg.ap)
        db.bp_full
    else
        try b.slice(db.bp_full, a.AP, 0, &.{ B, b.axis("APd", cfg.dense_ap) }, .{});
    const bp_by_r = try b.reshape(bp_d, &.{ B, C, Cp }, .{});
    op = b.tensorOperation(.{});
    const bp_c = try op.commit(op.fetch(bp_by_r, .{}), .{ .axes = &.{ C, B, Cp } });

    const stats: []const tcl.Axis = &.{ a.Hkv, a.G, B, I };
    const out_axes: []const tcl.Axis = &.{ B, I, a.Hkv, a.G, a.D };
    var loop = b.openForBounded(C, flash_trips, .{
        try b.full(0, .f32, stats),
        try b.full(0, .f32, out_axes),
        try b.full(score_min, .f32, stats),
    });
    {
        const sum_acc, const qkv_acc, const max_acc = loop.carried;
        const local_pages = try b.arange(cp_val, .i32, &.{Cp}, .{});
        const within_page = try b.arange(cfg.pg, .i32, &.{a.PG}, .{});
        op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
        const local_pos = try op.commit(op.fetch(local_pages, .{}).muli(@as(i32, @intCast(cfg.pg))).addi(op.fetch(within_page, .{})), .{});
        const row_pages = try b.indexRead(bp_c, loop.iv);
        const offset = try b.symExpr(.mul, loop.iv, cfg.dense_chunk);
        op = b.tensorOperation(.{});
        const position = try op.commit(op.fetch(local_pos, .{}).addi(op.fetch(offset, .{})), .{});
        op = b.tensorOperation(.{});
        const first_keys = try op.commit(op.fetch(local_pages, .{}).muli(@as(i32, @intCast(cfg.pg))).addi(op.fetch(offset, .{})), .{});

        const page_idx = try validIndices(b, row_pages, cfg.valid_pages);
        op = b.tensorOperation(.{});
        const valid_keys = try op.commit(op.fetch(page_idx.valid, .{ .broadcast_to = &.{ B, Cp, a.PG } }), .{});
        op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
        const rem_p = try op.commit(op.fetch(gather_kvlen, .{}).subi(op.fetch(first_keys, .{})), .{});
        op = b.tensorOperation(.{});
        const live_pages = try op.commit(op.where(rem_p, .gt, 0, 1, 0), .{});
        op = b.tensorOperation(.{});
        const cvl = try op.commit(op.fetch(live_pages, .{}).reduce(&.{Cp}, .addi), .{});

        const mask_axes: []const tcl.Axis = &.{ B, I, Cp, a.PG };
        const bcast: builder.TensorOperation.FetchOptions = .{ .broadcast_to = mask_axes };
        op = b.tensorOperation(.{});
        const pos_b = try op.commit(op.fetch(position, bcast), .{});
        op = b.tensorOperation(.{});
        const cnt_b = try op.commit(op.fetch(cnt_blk, bcast), .{});
        op = b.tensorOperation(.{});
        const vk_b = try op.commit(op.fetch(valid_keys, bcast), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const mask = try op.commit(
            op.fetch(pos_b, .{}).muli(-1).addi(op.fetch(cnt_b, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(vk_b, .{})),
            .{},
        );

        const kv_valid = try cacheMask(b, valid_keys, gather_kvlen, position);
        const k_raw = try upcastKv(b, try b.gather(k_cache, page_idx.safe, a.P, &.{ B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }));
        const v_raw = try upcastKv(b, try b.gather(v_cache, page_idx.safe, a.P, &.{ B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }));
        const k = try maskCacheValues(b, k_raw, kv_valid);
        const v = try maskCacheValues(b, v_raw, kv_valid);

        op = b.tensorOperation(.{});
        var scores_val = op.contract(db.q_blk, k, &.{ a.Hkv, a.G, B, I, Cp, a.PG });
        if (cfg.scale != 1.0) scores_val = scores_val.mulf(cfg.scale);
        const scores = try op.commit(scores_val, .{});
        op = b.tensorOperation(.{});
        const sv = op.fetch(scores, .{});
        const masked = try op.commit(op.where(op.fetch(mask, .{}), .ne, 0, sv, score_min), .{});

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
        const p = try op.commit(op.fetch(e, .{}).mulf(1.0), .{ .dtype = .bf16 });
        op = b.tensorOperation(.{});
        const qkv_cur = try op.commit(op.contract(p, v, out_axes), .{});
        op = b.tensorOperation(.{});
        const qkv_new = try op.commit(op.fetch(qkv_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(qkv_cur, .{})), .{});
        try loop.yield(.{ sum_new, qkv_new, max_new });
    }

    var sum = loop.results[0];
    var numerator = loop.results[1];
    if (sink) |s_logits| {
        op = b.tensorOperation(.{});
        const maximum = try op.commit(op.fetch(loop.results[2], .{}).maxf(op.fetch(s_logits, .{})), .{});
        const alpha = try expDifference(b, loop.results[2], maximum);
        const exp_sink = try expDifference(b, s_logits, maximum);
        op = b.tensorOperation(.{ .tactic = .elementwise });
        sum = try op.commit(op.fetch(sum, .{}).mulf(op.fetch(alpha, .{})).addf(op.fetch(exp_sink, .{})), .{});
        op = b.tensorOperation(.{});
        numerator = try op.commit(op.fetch(numerator, .{}).mulf(op.fetch(alpha, .{})), .{});
    }
    const denominator = try safeDenominator(b, sum);
    op = b.tensorOperation(.{});
    const out_blk = try op.commit(op.fetch(numerator, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });

    const rows = try b.reshape(out_blk, &.{ R, a.Hkv, a.G, a.D }, .{});
    const ordered = try b.gather(rows, db.row, R, &.{ a.T, a.Hkv, a.G, a.D }, .{});
    return maskCacheValues(b, ordered, db.active_heads);
}

const Block4Info = struct {
    G4: tcl.Axis,
    blk_id: builder.Tensor,
    tails_8: builder.Tensor,
    struct_ok: builder.Tensor,
};

/// Decomposes `[T, A]` valid indices into aligned 4-token block IDs (`blk_id: [T, A/4]`) plus
/// at most one partial/unaligned 4-tuple per token (`tails_8: [T, 8]`, 32B-aligned rows).
/// `struct_ok == 1` iff every token has `<= 1` partial 4-tuple (100% of Qwen4 `expandAndPackTail`).
fn extractBlock4AndTails(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    NG: tcl.Axis,
    indices: builder.Tensor,
    in_bounds: builder.Tensor,
) tcl.FinishError!Block4Info {
    const g4 = @divExact(cfg.a, 4);
    const G4 = b.axis("G4", g4);
    const L4 = b.axis("L4", 4);
    const One4 = b.axis("One4", 1);

    const idx4 = try b.reshape(indices, &.{ a.T, G4, L4 }, .{});
    const val4 = try b.reshape(in_bounds, &.{ a.T, G4, L4 }, .{});

    var idx_l: [4]builder.Tensor = undefined;
    var val_l: [4]builder.Tensor = undefined;
    inline for (0..4) |lane| {
        const s_i = try b.slice(idx4, L4, @intCast(lane), &.{ a.T, G4, One4 }, .{});
        idx_l[lane] = try b.reshape(s_i, &.{ a.T, G4 }, .{});
        const s_v = try b.slice(val4, L4, @intCast(lane), &.{ a.T, G4, One4 }, .{});
        val_l[lane] = try b.reshape(s_v, &.{ a.T, G4 }, .{});
    }

    var op = b.tensorOperation(.{ .tactic = .elementwise });
    const all_v = try op.commit(
        op.fetch(val_l[0], .{}).muli(op.fetch(val_l[1], .{})).muli(op.fetch(val_l[2], .{})).muli(op.fetch(val_l[3], .{})),
        .{},
    );
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const sum_v = try op.commit(
        op.fetch(val_l[0], .{}).addi(op.fetch(val_l[1], .{})).addi(op.fetch(val_l[2], .{})).addi(op.fetch(val_l[3], .{})),
        .{},
    );
    op = b.tensorOperation(.{});
    const any_v = try op.commit(op.where(sum_v, .gt, 0, 1, 0), .{});

    op = b.tensorOperation(.{});
    const mod4 = try op.commit(op.fetch(idx_l[0], .{}).binary(.bit_andi, 3), .{});
    op = b.tensorOperation(.{});
    const aligned = try op.commit(op.where(mod4, .eq, 0, 1, 0), .{});

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const d1 = try op.commit(op.fetch(idx_l[1], .{}).subi(op.fetch(idx_l[0], .{})), .{});
    op = b.tensorOperation(.{});
    const c1 = try op.commit(op.where(d1, .eq, 1, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const d2 = try op.commit(op.fetch(idx_l[2], .{}).subi(op.fetch(idx_l[0], .{})), .{});
    op = b.tensorOperation(.{});
    const c2 = try op.commit(op.where(d2, .eq, 2, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const d3 = try op.commit(op.fetch(idx_l[3], .{}).subi(op.fetch(idx_l[0], .{})), .{});
    op = b.tensorOperation(.{});
    const c3 = try op.commit(op.where(d3, .eq, 3, 1, 0), .{});

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const is_full4 = try op.commit(
        op.fetch(all_v, .{}).muli(op.fetch(aligned, .{})).muli(op.fetch(c1, .{})).muli(op.fetch(c2, .{})).muli(op.fetch(c3, .{})),
        .{},
    );
    op = b.tensorOperation(.{});
    const not_full4 = try op.commit(op.where(is_full4, .eq, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const is_partial4 = try op.commit(op.fetch(any_v, .{}).muli(op.fetch(not_full4, .{})), .{});

    op = b.tensorOperation(.{});
    const partial_cnt = try op.commit(op.fetch(is_partial4, .{}).reduce(&.{G4}, .addi), .{});
    op = b.tensorOperation(.{});
    const row_bad = try op.commit(op.where(partial_cnt, .gt, 1, 1, 0), .{});
    const grp_bad: builder.Tensor = if (cfg.tg == 1)
        try b.reshape(row_bad, &.{NG}, .{})
    else blk: {
        const row_bad_g = try b.reshape(row_bad, &.{ NG, a.TG }, .{});
        var g_op = b.tensorOperation(.{});
        break :blk try g_op.commit(g_op.fetch(row_bad_g, .{}).reduce(&.{a.TG}, .maxi), .{});
    };
    const any_bad = try b.reduceMaxI32(grp_bad);
    op = b.tensorOperation(.{});
    const struct_ok = try op.commit(op.where(any_bad, .eq, 0, 1, 0), .{});

    op = b.tensorOperation(.{});
    const blk_shift = try op.commit(op.fetch(idx_l[0], .{}).binary(.shr_arith, 2), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const blk_id = try op.commit(op.where(op.fetch(is_full4, .{}), .ne, 0, op.fetch(blk_shift, .{}), -1), .{});

    var tails: [4]builder.Tensor = undefined;
    inline for (0..4) |lane| {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const tv = try op.commit(op.fetch(is_partial4, .{}).muli(op.fetch(val_l[lane], .{})), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const cand = try op.commit(op.where(op.fetch(tv, .{}), .ne, 0, op.fetch(idx_l[lane], .{}), -1), .{});
        op = b.tensorOperation(.{});
        tails[lane] = try op.commit(op.fetch(cand, .{}).reduce(&.{G4}, .maxi), .{});
    }

    // Pack the 4 scalar tails into 32B-aligned `[T, L8]` rows (`[t0, t1, t2, t3, -1, -1, -1, -1]`).
    const lanes8 = try b.arange(8, .i32, &.{a.L8}, .{});
    var tails_8 = try b.full(-1, .i32, &.{ a.T, a.L8 });
    inline for (0..4) |lane| {
        op = b.tensorOperation(.{});
        const lane_b = try op.commit(op.fetch(lanes8, .{ .broadcast_to = &.{ a.T, a.L8 } }), .{});
        op = b.tensorOperation(.{});
        const t_b = try op.commit(op.fetch(tails[lane], .{ .broadcast_to = &.{ a.T, a.L8 } }), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        tails_8 = try op.commit(
            op.where(op.fetch(lane_b, .{}), .eq, @as(i32, @intCast(lane)), op.fetch(t_b, .{}), op.fetch(tails_8, .{})),
            .{},
        );
    }

    return .{
        .G4 = G4,
        .blk_id = blk_id,
        .tails_8 = tails_8,
        .struct_ok = struct_ok,
    };
}

/// Zero-scatter inline 2x16-bit VE bitmask `Flash` tier for `KV > 2K` 4-block-aligned selections.
/// Each 128-key chunk builds two non-negative 16-bit block masks (`rel in 0..15` and `16..31`,
/// max sum `<= G4 * 32768 << INT32_MAX` — zero bit-31 sign or signed-overflow hazard), expands
/// them via bit-test `word & bit_pat`, ORs in the `<= 4` tail keys, and runs an airtight
/// pigeonhole uniqueness check (`sum(sel_raw) == cnt_blk` iff zero duplicates, zero carries,
/// zero overlaps, and zero dropped keys).
fn bitmaskFlash(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    db: DenseBlocks,
    all_limit: builder.Tensor,
    cnt_blk: builder.Tensor,
    b4: Block4Info,
    any_mismatch: builder.Tensor,
    k_cache: builder.Tensor,
    v_cache: builder.Tensor,
    sink: ?builder.Tensor,
) tcl.FinishError!struct { out: builder.Tensor, use_bm: builder.Tensor } {
    const B = db.B;
    const I = db.I;
    const R = db.R;
    const G4 = b4.G4;
    const cp_val = @divExact(cfg.dense_chunk, cfg.pg);
    const c_val = @divExact(cfg.ap, cp_val);
    const C = b.axis("BC", c_val);
    const Cp = b.axis("BCp", cp_val);
    const One8 = b.axis("One8", 1);
    const chunk_keys: []const tcl.Axis = &.{ Cp, a.PG };

    // Gather per-token block IDs (`[B, I, G4]`), tails (`[B, I, 8]`), and limits (`[B, I]`).
    const blk_raw = try b.gather(b4.blk_id, db.qidx, a.T, &.{ B, I, G4 }, .{});
    var op = b.tensorOperation(.{});
    const live_g4 = try op.commit(op.fetch(db.live, .{ .broadcast_to = &.{ B, I, G4 } }), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const blk_ids_blk = try op.commit(op.where(op.fetch(live_g4, .{}), .ne, 0, op.fetch(blk_raw, .{}), -1), .{});

    const tails_raw = try b.gather(b4.tails_8, db.qidx, a.T, &.{ B, I, a.L8 }, .{});
    op = b.tensorOperation(.{});
    const live_l8 = try op.commit(op.fetch(db.live, .{ .broadcast_to = &.{ B, I, a.L8 } }), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const tails_blk = try op.commit(op.where(op.fetch(live_l8, .{}), .ne, 0, op.fetch(tails_raw, .{}), -1), .{});
    var tail_blk: [4]builder.Tensor = undefined;
    inline for (0..4) |lane| {
        const s_t = try b.slice(tails_blk, a.L8, @intCast(lane), &.{ B, I, One8 }, .{});
        tail_blk[lane] = try b.reshape(s_t, &.{ B, I }, .{});
    }

    const lim_raw = try b.gather(all_limit, db.qidx, a.T, &.{ B, I }, .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const lim_blk = try op.commit(op.fetch(lim_raw, .{}).muli(op.fetch(db.live, .{})), .{});
    op = b.tensorOperation(.{});
    const bm_kvlen_raw = try op.commit(op.fetch(lim_blk, .{}).reduce(&.{I}, .maxi), .{});

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const bm_run = try op.commit(op.fetch(any_mismatch, .{}).muli(op.fetch(b4.struct_ok, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const bm_kvlen_v = op.fetch(bm_kvlen_raw, .{});
    const bm_gather_kvlen = try op.commit(op.where(op.fetch(bm_run, .{}), .ne, 0, bm_kvlen_v, 0), .{});

    // Zero-`sym_expr` dynamic chunk trip count (`0` when `bm_run == 0`).
    const c_starts = try b.arange(c_val * cfg.dense_chunk, .i32, &.{C}, .{ .step = cfg.dense_chunk });
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const c_diff = try op.commit(op.fetch(c_starts, .{}).subi(op.fetch(bm_gather_kvlen, .{})), .{ .axes = &.{ B, C } });
    op = b.tensorOperation(.{});
    const c_need = try op.commit(op.where(c_diff, .lt, 0, 1, 0), .{});
    const c_any: builder.Tensor = if (cfg.dense_b == 1)
        try b.reshape(c_need, &.{C}, .{})
    else blk: {
        var r_op = b.tensorOperation(.{});
        break :blk try r_op.commit(r_op.fetch(c_need, .{}).reduce(&.{B}, .maxi), .{});
    };
    const c_pos1 = try b.arange(c_val + 1, .i32, &.{C}, .{ .start = 1 });
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const c_act = try op.commit(op.fetch(c_any, .{}).muli(op.fetch(c_pos1, .{})), .{});
    const bm_trips = try b.reduceMaxI32(c_act);

    const bp_by_r = try b.reshape(db.bp_full, &.{ B, C, Cp }, .{});
    op = b.tensorOperation(.{});
    const bp_c = try op.commit(op.fetch(bp_by_r, .{}), .{ .axes = &.{ C, B, Cp } });

    // Precompute 128-key chunk local positions and 2x16-bit test patterns outside the loop.
    const local_pages = try b.arange(cp_val, .i32, &.{Cp}, .{});
    const within_page = try b.arange(cfg.pg, .i32, &.{a.PG}, .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const local_pos = try op.commit(
        op.fetch(local_pages, .{}).muli(@as(i32, @intCast(cfg.pg))).addi(op.fetch(within_page, .{})),
        .{},
    );
    op = b.tensorOperation(.{});
    const blk_local = try op.commit(op.fetch(local_pos, .{}).binary(.shr_arith, 2), .{});
    op = b.tensorOperation(.{});
    const is_hi_16 = try op.commit(op.where(blk_local, .ge, 16, 1, 0), .{});
    op = b.tensorOperation(.{});
    const bit_shift = try op.commit(op.fetch(blk_local, .{}).binary(.bit_andi, 15), .{});
    const ones_128 = try b.full(1, .i32, &.{ Cp, a.PG });
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const bit_pat = try op.commit(op.fetch(ones_128, .{}).binary(.shl, op.fetch(bit_shift, .{})), .{});

    const stats: []const tcl.Axis = &.{ a.Hkv, a.G, B, I };
    const out_axes: []const tcl.Axis = &.{ B, I, a.Hkv, a.G, a.D };
    var loop = b.openForBounded(C, bm_trips, .{
        try b.full(0, .f32, stats),
        try b.full(0, .f32, out_axes),
        try b.full(score_min, .f32, stats),
        try b.full(0, .i32, &.{ B, I }),
    });
    {
        const sum_acc, const qkv_acc, const max_acc, const ones_acc = loop.carried;
        const row_pages = try b.indexRead(bp_c, loop.iv);
        const offset = try b.symExpr(.mul, loop.iv, cfg.dense_chunk);
        const base_blk = try b.symExpr(.mul, loop.iv, 32);
        op = b.tensorOperation(.{});
        const position = try op.commit(op.fetch(local_pos, .{}).addi(op.fetch(offset, .{})), .{});
        op = b.tensorOperation(.{});
        const first_keys = try op.commit(op.fetch(local_pages, .{}).muli(@as(i32, @intCast(cfg.pg))).addi(op.fetch(offset, .{})), .{});

        // Build two 16-bit block masks (`0..15` and `16..31`) in VE without scatter or bit-31 overflow.
        op = b.tensorOperation(.{});
        const rel = try op.commit(op.fetch(blk_ids_blk, .{}).subi(op.fetch(base_blk, .{})), .{});
        op = b.tensorOperation(.{});
        const lo_ge = try op.commit(op.where(rel, .ge, 0, 1, 0), .{});
        op = b.tensorOperation(.{});
        const lo_lt = try op.commit(op.where(rel, .lt, 16, 1, 0), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const in_lo = try op.commit(op.fetch(lo_ge, .{}).muli(op.fetch(lo_lt, .{})), .{});
        op = b.tensorOperation(.{});
        const rel_lo = try op.commit(op.fetch(rel, .{}).binary(.maxi, 0).binary(.mini, 15), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const bit_lo = try op.commit(op.fetch(in_lo, .{}).binary(.shl, op.fetch(rel_lo, .{})), .{});
        op = b.tensorOperation(.{});
        const mask_lo = try op.commit(op.fetch(bit_lo, .{}).reduce(&.{G4}, .addi), .{});

        op = b.tensorOperation(.{});
        const rel_hi_raw = try op.commit(op.fetch(rel, .{}).subi(16), .{});
        op = b.tensorOperation(.{});
        const hi_ge = try op.commit(op.where(rel_hi_raw, .ge, 0, 1, 0), .{});
        op = b.tensorOperation(.{});
        const hi_lt = try op.commit(op.where(rel_hi_raw, .lt, 16, 1, 0), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const in_hi = try op.commit(op.fetch(hi_ge, .{}).muli(op.fetch(hi_lt, .{})), .{});
        op = b.tensorOperation(.{});
        const rel_hi = try op.commit(op.fetch(rel_hi_raw, .{}).binary(.maxi, 0).binary(.mini, 15), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const bit_hi = try op.commit(op.fetch(in_hi, .{}).binary(.shl, op.fetch(rel_hi, .{})), .{});
        op = b.tensorOperation(.{});
        const mask_hi = try op.commit(op.fetch(bit_hi, .{}).reduce(&.{G4}, .addi), .{});

        const page_idx = try validIndices(b, row_pages, cfg.valid_pages);
        op = b.tensorOperation(.{});
        const valid_keys = try op.commit(op.fetch(page_idx.valid, .{ .broadcast_to = &.{ B, Cp, a.PG } }), .{});
        op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
        const rem_p = try op.commit(op.fetch(bm_gather_kvlen, .{}).subi(op.fetch(first_keys, .{})), .{});
        op = b.tensorOperation(.{});
        const live_pages = try op.commit(op.where(rem_p, .gt, 0, 1, 0), .{});
        op = b.tensorOperation(.{});
        const cvl = try op.commit(op.fetch(live_pages, .{}).reduce(&.{Cp}, .addi), .{});

        const mask_axes: []const tcl.Axis = &.{ B, I, Cp, a.PG };
        const bcast: builder.TensorOperation.FetchOptions = .{ .broadcast_to = mask_axes };
        op = b.tensorOperation(.{});
        const lo_b = try op.commit(op.fetch(mask_lo, bcast), .{});
        op = b.tensorOperation(.{});
        const hi_b = try op.commit(op.fetch(mask_hi, bcast), .{});
        op = b.tensorOperation(.{});
        const is_hi_b = try op.commit(op.fetch(is_hi_16, bcast), .{});
        op = b.tensorOperation(.{});
        const pat_b = try op.commit(op.fetch(bit_pat, bcast), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const word = try op.commit(op.where(op.fetch(is_hi_b, .{}), .ne, 0, op.fetch(hi_b, .{}), op.fetch(lo_b, .{})), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const hit_bits = try op.commit(op.fetch(word, .{}).binary(.bit_andi, op.fetch(pat_b, .{})), .{});
        op = b.tensorOperation(.{});
        var sel_raw = try op.commit(op.where(hit_bits, .ne, 0, 1, 0), .{});

        op = b.tensorOperation(.{});
        const pos_b = try op.commit(op.fetch(position, bcast), .{});
        inline for (0..4) |lane| {
            op = b.tensorOperation(.{});
            const tb = try op.commit(op.fetch(tail_blk[lane], bcast), .{});
            op = b.tensorOperation(.{ .tactic = .elementwise });
            const td = try op.commit(op.fetch(pos_b, .{}).subi(op.fetch(tb, .{})), .{});
            op = b.tensorOperation(.{});
            const th = try op.commit(op.where(td, .eq, 0, 1, 0), .{});
            op = b.tensorOperation(.{ .tactic = .elementwise });
            sel_raw = try op.commit(op.fetch(sel_raw, .{}).binary(.maxi, op.fetch(th, .{})), .{});
        }

        op = b.tensorOperation(.{});
        const ones_cur = try op.commit(op.fetch(sel_raw, .{}).reduce(chunk_keys, .addi), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const ones_new = try op.commit(op.fetch(ones_acc, .{}).addi(op.fetch(ones_cur, .{})), .{});

        op = b.tensorOperation(.{});
        const vk_b = try op.commit(op.fetch(valid_keys, bcast), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const mask = try op.commit(op.fetch(sel_raw, .{}).muli(op.fetch(vk_b, .{})), .{});

        const kv_valid = try cacheMask(b, valid_keys, bm_gather_kvlen, position);
        const k_raw = try upcastKv(b, try b.gather(k_cache, page_idx.safe, a.P, &.{ B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }));
        const v_raw = try upcastKv(b, try b.gather(v_cache, page_idx.safe, a.P, &.{ B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }));
        const k = try maskCacheValues(b, k_raw, kv_valid);
        const v = try maskCacheValues(b, v_raw, kv_valid);

        op = b.tensorOperation(.{});
        var scores_val = op.contract(db.q_blk, k, &.{ a.Hkv, a.G, B, I, Cp, a.PG });
        if (cfg.scale != 1.0) scores_val = scores_val.mulf(cfg.scale);
        const scores = try op.commit(scores_val, .{});
        op = b.tensorOperation(.{});
        const sv = op.fetch(scores, .{});
        const masked = try op.commit(op.where(op.fetch(mask, .{}), .ne, 0, sv, score_min), .{});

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
        const p = try op.commit(op.fetch(e, .{}).mulf(1.0), .{ .dtype = .bf16 });
        op = b.tensorOperation(.{});
        const qkv_cur = try op.commit(op.contract(p, v, out_axes), .{});
        op = b.tensorOperation(.{});
        const qkv_new = try op.commit(op.fetch(qkv_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(qkv_cur, .{})), .{});
        try loop.yield(.{ sum_new, qkv_new, max_new, ones_new });
    }

    // Pigeonhole uniqueness verification: `mask_ones_total == cnt_blk` everywhere iff zero duplicates,
    // zero carries, zero overlaps, and zero dropped keys.
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const ones_diff = try op.commit(op.fetch(loop.results[3], .{}).subi(op.fetch(cnt_blk, .{})), .{});
    op = b.tensorOperation(.{});
    const cell_bad = try op.commit(op.where(ones_diff, .ne, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const blk_bad = try op.commit(op.fetch(cell_bad, .{}).reduce(&.{I}, .maxi), .{});
    const any_dup = try b.reduceMaxI32(blk_bad);
    op = b.tensorOperation(.{});
    const exact_ok = try op.commit(op.where(any_dup, .eq, 0, 1, 0), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const use_bm = try op.commit(op.fetch(bm_run, .{}).muli(op.fetch(exact_ok, .{})), .{});

    var sum = loop.results[0];
    var numerator = loop.results[1];
    if (sink) |s_logits| {
        op = b.tensorOperation(.{});
        const maximum = try op.commit(op.fetch(loop.results[2], .{}).maxf(op.fetch(s_logits, .{})), .{});
        const alpha = try expDifference(b, loop.results[2], maximum);
        const exp_sink = try expDifference(b, s_logits, maximum);
        op = b.tensorOperation(.{ .tactic = .elementwise });
        sum = try op.commit(op.fetch(sum, .{}).mulf(op.fetch(alpha, .{})).addf(op.fetch(exp_sink, .{})), .{});
        op = b.tensorOperation(.{});
        numerator = try op.commit(op.fetch(numerator, .{}).mulf(op.fetch(alpha, .{})), .{});
    }
    const denominator = try safeDenominator(b, sum);
    op = b.tensorOperation(.{});
    const out_blk = try op.commit(op.fetch(numerator, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });

    const rows = try b.reshape(out_blk, &.{ R, a.Hkv, a.G, a.D }, .{});
    const ordered = try b.gather(rows, db.row, R, &.{ a.T, a.Hkv, a.G, a.D }, .{});
    const bm_out = try maskCacheValues(b, ordered, db.active_heads);
    return .{ .out = bm_out, .use_bm = use_bm };
}

fn sparseTokens(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    q_raw: builder.Tensor,
    idx_tile: builder.Tensor,
    token_active: builder.Tensor,
    limit: builder.Tensor,
    seq_base: builder.Tensor,
    table_blocks: builder.Tensor,
    kc: builder.Tensor,
    vc: builder.Tensor,
    sink: ?builder.Tensor,
) tcl.FinishError!builder.Tensor {
    // Stage `[TG] -> [TG, Hkv, G]` before scrubbing `[TG, Hkv, G, D]` so a single I32 broadcast
    // never spans >= 16 KiB on wide heads (e.g. Qwen4 `[1, 2, 8, 256]`).
    var op = b.tensorOperation(.{});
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
        const by_chunk = if (cfg.tg == 1)
            try b.reshape(by_tok, &.{ NC, a.TG, a.Ck }, .{})
        else perm_blk: {
            var perm_op = b.tensorOperation(.{});
            break :perm_blk try perm_op.commit(perm_op.fetch(by_tok, .{}), .{ .axes = &.{ NC, a.TG, a.Ck } });
        };

        // Bound inner key-chunk trips dynamically by the last chunk with any valid (`0 <= idx < limit`) slot.
        // Reducing along power-of-two `Ck` keeps VE reduction aligned and shrinks `reduceMaxI32` to `TG * NC` elements.
        var k_op = b.tensorOperation(.{});
        const k_nonneg = try k_op.commit(k_op.where(by_tok, .ge, 0, 1, 0), .{});
        k_op = b.tensorOperation(.{});
        const k_safe = try k_op.commit(k_op.fetch(by_tok, .{}).binary(.maxi, 0), .{});
        k_op = b.tensorOperation(.{});
        const k_rem = try k_op.commit(k_op.fetch(k_safe, .{}).subi(k_op.fetch(limit, .{})), .{});
        k_op = b.tensorOperation(.{});
        const k_in_seq = try k_op.commit(k_op.where(k_rem, .lt, 0, 1, 0), .{});
        k_op = b.tensorOperation(.{ .tactic = .elementwise });
        const k_valid = try k_op.commit(k_op.fetch(k_nonneg, .{}).muli(k_op.fetch(k_in_seq, .{})), .{});
        k_op = b.tensorOperation(.{});
        const chunk_has_valid = try k_op.commit(k_op.fetch(k_valid, .{}).reduce(&.{a.Ck}, .maxi), .{});
        const chunk_pos1 = try b.arange(cfg.nc + 1, .i32, &.{NC}, .{ .start = 1 });
        k_op = b.tensorOperation(.{});
        const active_chunk_num = try k_op.commit(
            k_op.fetch(chunk_has_valid, .{}).muli(k_op.fetch(chunk_pos1, .{})),
            .{},
        );
        const flat_chunks = if (cfg.tg == 1)
            try b.reshape(active_chunk_num, &.{NC}, .{})
        else
            try b.reshape(active_chunk_num, &.{b.axis("TGNC", cfg.tg * cfg.nc)}, .{});
        const k_trips = try b.reduceMaxI32(flat_chunks);

        const stats: []const tcl.Axis = &.{ a.Hkv, a.G, a.TG };
        const out_axes: []const tcl.Axis = &.{ a.TG, a.Hkv, a.G, a.D };
        var kloop = b.openForBounded(NC, k_trips, .{ try b.full(score_min, .f32, stats), try b.full(0, .f32, stats), try b.full(0, .f32, out_axes) });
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
    const k_tile = try upcastKv(b, try b.gather(kc, slots.read_slots, a.Nb, &.{ a.TG, keys_axis, a.Hkv, a.D }, .{}));
    const v_tile = try upcastKv(b, try b.gather(vc, slots.read_slots, a.Nb, &.{ a.TG, keys_axis, a.Hkv, a.D }, .{}));
    var op = b.tensorOperation(.{});
    var scores_val = op.contract(q_tile, k_tile, &.{ a.Hkv, a.G, a.TG, keys_axis });
    if (cfg.scale != 1.0) scores_val = scores_val.mulf(cfg.scale);
    const scores = try op.commit(scores_val, .{});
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

test "sparseKeyPlan chunks above 256 and Sparse emits bounded dynamic key loop" {
    const p64 = sparseKeyPlan(37);
    try std.testing.expectEqual(SparseKeyPlan{ .a = 64, .nc = 1, .ck = 64, .kt = 0 }, p64);
    const p256 = sparseKeyPlan(256);
    try std.testing.expectEqual(SparseKeyPlan{ .a = 256, .nc = 1, .ck = 256, .kt = 0 }, p256);
    const p2051 = sparseKeyPlan(2051);
    try std.testing.expectEqual(SparseKeyPlan{ .a = 2304, .nc = 9, .ck = 256, .kt = 0 }, p2051);
    const p3100 = sparseKeyPlan(3100);
    try std.testing.expectEqual(SparseKeyPlan{ .a = 3328, .nc = 13, .ck = 256, .kt = 0 }, p3100);

    const ir_dec = try Sparse.emit(std.testing.allocator, .{
        .t = 1,
        .tg = 1,
        .s = 1,
        .ap = 200,
        .raw_ap = 200,
        .a = p2051.a,
        .nc = p2051.nc,
        .ck = p2051.ck,
        .kt = p2051.kt,
        .hkv = 2,
        .g = 8,
        .d = 256,
        .pages = 260,
        .valid_pages = 260,
        .pg = 16,
        .scale = 0.0625,
        .use_sink = true,
    });
    defer std.testing.allocator.free(ir_dec);
    try std.testing.expect(std.mem.indexOf(u8, ir_dec, "tcl.graph.for") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_dec, "bound = #tcl.symbol<\"NC\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_dec, "tcl.graph.reduce_max_i32") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_dec, "Ck = 256") != null);

    const ir_pref = try Sparse.emit(std.testing.allocator, .{
        .t = 16,
        .tg = 4,
        .s = 2,
        .ap = 200,
        .raw_ap = 200,
        .a = p2051.a,
        .nc = p2051.nc,
        .ck = p2051.ck,
        .kt = p2051.kt,
        .hkv = 1,
        .g = 4,
        .d = 256,
        .pages = 260,
        .valid_pages = 260,
        .pg = 16,
        .scale = 0.0625,
    });
    defer std.testing.allocator.free(ir_pref);
    try std.testing.expect(std.mem.indexOf(u8, ir_pref, "TGNC = 36") != null);

    // Dual-path Qwen4 2c prefill (`T = 512, TG = 8, Hkv = 1, G = 8, D = 256, A = 2304, PG = 16`):
    // emits both the page-shared `DC` Flash loop and the `NG` sparse fallback with `Gather` propagation.
    try std.testing.expectEqual(@as(i64, 8), sparseTokenGroup(512, 1, 8, 256));
    try std.testing.expectEqual(@as(i64, 4), sparseTokenGroup(512, 2, 8, 256));
    const ir_dual = try Sparse.emit(std.testing.allocator, .{
        .t = 512,
        .tg = 8,
        .s = 16,
        .ap = 256,
        .raw_ap = 256,
        .a = p2051.a,
        .nc = p2051.nc,
        .ck = p2051.ck,
        .kt = p2051.kt,
        .hkv = 1,
        .g = 8,
        .d = 256,
        .pages = 512,
        .valid_pages = 512,
        .pg = 16,
        .scale = 0.0625,
        .use_sink = true,
        .dense_b = 31,
        .dense_i = 32,
        .dense_ap = 144,
        .dense_chunk = 128,
    });
    defer std.testing.allocator.free(ir_dual);
    try std.testing.expect(std.mem.indexOf(u8, ir_dual, "bound = #tcl.symbol<\"DC\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_dual, "bound = #tcl.symbol<\"NG\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_dual, "propagate_sparse_axis_from_op") != null);

    // 3-tier Qwen4 16K prefill (`T = 1024, S = 1, AP = 1128, PG = 16, A = 2304`):
    // emits dense-prefix (`DC`), 2x16-bit VE bitmask (`BC`, `G4 = 576`), and sparse fallback (`NG`).
    const ir_bm = try Sparse.emit(std.testing.allocator, .{
        .t = 1024,
        .tg = 8,
        .s = 1,
        .ap = 1128,
        .raw_ap = 1128,
        .a = p2051.a,
        .nc = p2051.nc,
        .ck = p2051.ck,
        .kt = p2051.kt,
        .hkv = 1,
        .g = 8,
        .d = 256,
        .pages = 1152,
        .valid_pages = 1152,
        .pg = 16,
        .scale = 0.0625,
        .use_sink = true,
        .dense_b = 32,
        .dense_i = 32,
        .dense_ap = 144,
        .dense_chunk = 128,
        .use_bitmask_flash = true,
    });
    defer std.testing.allocator.free(ir_bm);
    try std.testing.expect(std.mem.indexOf(u8, ir_bm, "bound = #tcl.symbol<\"DC\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_bm, "bound = #tcl.symbol<\"BC\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_bm, "bound = #tcl.symbol<\"NG\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir_bm, "G4 = 576") != null);
}

test "bitmaskFlash 2x16-bit halves and pigeonhole uniqueness exactness" {
    const evalRow = struct {
        fn check(indices: []const i32, limit: i32, total_chunks: usize) struct { struct_ok: bool, exact: bool, selected_count: usize, mask: [512]bool } {
            var mask: [512]bool = @splat(false);
            const g4 = indices.len / 4;
            var blk_ids: [64]i32 = @splat(-1);
            var tails: [4]i32 = @splat(-1);
            var partial_cnt: usize = 0;
            var cnt_valid: usize = 0;
            for (0..g4) |g| {
                var iv: [4]i32 = undefined;
                var vv: [4]bool = undefined;
                var any_v = false;
                var all_v = true;
                for (0..4) |l| {
                    iv[l] = indices[4 * g + l];
                    vv[l] = iv[l] >= 0 and iv[l] < limit;
                    if (vv[l]) {
                        any_v = true;
                        cnt_valid += 1;
                    } else {
                        all_v = false;
                    }
                }
                const full4 = all_v and ((iv[0] & 3) == 0) and (iv[1] == iv[0] + 1) and (iv[2] == iv[0] + 2) and (iv[3] == iv[0] + 3);
                if (full4) {
                    blk_ids[g] = iv[0] >> 2;
                } else if (any_v) {
                    partial_cnt += 1;
                    for (0..4) |l| {
                        if (vv[l]) tails[l] = @max(tails[l], iv[l]);
                    }
                }
            }
            if (partial_cnt > 1) return .{ .struct_ok = false, .exact = false, .selected_count = 0, .mask = mask };
            var ones_total: usize = 0;
            for (0..total_chunks) |c| {
                const base_blk: i32 = @intCast(c * 32);
                var mask_lo: i32 = 0;
                var mask_hi: i32 = 0;
                for (0..g4) |g| {
                    const rel = blk_ids[g] - base_blk;
                    if (rel >= 0 and rel < 16) mask_lo += @as(i32, 1) << @intCast(rel);
                    if (rel >= 16 and rel < 32) mask_hi += @as(i32, 1) << @intCast(rel - 16);
                }
                for (0..128) |k| {
                    const pos: i32 = @intCast(c * 128 + k);
                    const bl = k >> 2;
                    const word = if (bl >= 16) mask_hi else mask_lo;
                    const pat: i32 = @as(i32, 1) << @intCast(bl & 15);
                    var hit = (word & pat) != 0;
                    for (tails) |tk| {
                        if (pos == tk) hit = true;
                    }
                    if (hit) {
                        mask[@intCast(pos)] = true;
                        ones_total += 1;
                    }
                }
            }
            return .{ .struct_ok = true, .exact = ones_total == cnt_valid, .selected_count = ones_total, .mask = mask };
        }
    }.check;

    // 1. Unique 4-blocks spanning lo (bit 15 = block 15) + hi (bit 31 = block 31) + 3 tail tokens -> exact!
    var row1: [64]i32 = @splat(-1);
    for (0..4) |l| row1[l] = @intCast(15 * 4 + l); // blk 15 (bit 15 of mask_lo)
    for (0..4) |l| row1[4 + l] = @intCast(31 * 4 + l); // blk 31 (bit 15 of mask_hi)
    for (0..4) |l| row1[8 + l] = @intCast(64 * 4 + l); // blk 64 (chunk 2)
    row1[12] = 300;
    row1[13] = 301;
    row1[14] = 302;
    const r1 = evalRow(&row1, 400, 4);
    try std.testing.expect(r1.struct_ok and r1.exact);
    try std.testing.expectEqual(@as(usize, 15), r1.selected_count);
    try std.testing.expect(r1.mask[60] and r1.mask[127] and r1.mask[256] and r1.mask[302] and !r1.mask[64]);

    // 2. Duplicate 4-block (blk 15 twice, carries out of bit 15!) -> pigeonhole catches it!
    var row2: [64]i32 = @splat(-1);
    for (0..4) |l| row2[l] = @intCast(15 * 4 + l);
    for (0..4) |l| row2[4 + l] = @intCast(15 * 4 + l);
    const r2 = evalRow(&row2, 400, 4);
    try std.testing.expect(r2.struct_ok and !r2.exact);

    // 3. Tail key overlapping an already-selected 4-block -> pigeonhole catches it!
    var row3: [64]i32 = @splat(-1);
    for (0..4) |l| row3[l] = @intCast(10 * 4 + l);
    row3[4] = 42;
    const r3 = evalRow(&row3, 400, 4);
    try std.testing.expect(r3.struct_ok and !r3.exact);

    // 4. Two partial 4-tuples -> struct_ok rejects immediately!
    var row4: [64]i32 = @splat(-1);
    row4[0] = 5;
    row4[4] = 19;
    const r4 = evalRow(&row4, 400, 4);
    try std.testing.expect(!r4.struct_ok);
}

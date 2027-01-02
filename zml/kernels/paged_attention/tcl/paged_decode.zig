//! Furiosa RNGD straight-line paged decode TCL kernels (`DecodeMeta` and `Decode`).
const builder = @import("dsl/tcl/builder");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;
const paged_attn = @import("paged_attn.zig");
const configure = paged_attn.configure;
const countBefore = paged_attn.countBefore;
const score_min = paged_attn.score_min;
const selectMetadata = paged_attn.selectMetadata;
const selector = paged_attn.selector;
const upcastKv = paged_attn.upcastKv;
const validIndices = paged_attn.validIndices;

/// Decode contracts the gathered cache unmasked: the select gives unused entries (NaN included) zero
/// weight, and Furiosa KV caches are zero-initialized on allocation. Group tokens only past 16 tokens
/// or 128k token-key pairs so straight-line decode stays fusible (no `tcl.graph.for`).
const unmasked_decode_keys = 1 << 17;
const unmasked_group_tokens = 16;

pub const DecodeCfg = struct {
    t: i64,
    a: i64,
    group: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    pg: i64,
    scale: f32,
    is_causal: bool,
    window: i64,
    use_sink: bool,
    kv_dtype: tcl.DType = .bf16,
};

/// The token metadata depends only on parameters every layer shares, so one kernel computes it per forward pass.
pub fn decodeAttention(parameters: anytype, q: Tensor, k_cache: Tensor, v_cache: Tensor, sink: Tensor, cfg: DecodeCfg) Tensor {
    const columns = @divExact(cfg.a, cfg.pg);
    const table = parameters.block_table.pad(-1, .{ .p = Tensor.Pad{ .high = columns - parameters.block_table.dim(.p) } });
    const meta = DecodeMeta.call(.{ .seq_lens = parameters.seq_lens, .query_offsets = parameters.query_start_len, .table = table }, .{
        .pages = zml.Shape.init(.{ .t = cfg.t, .p = columns }, .i32),
        .bounds = zml.Shape.init(.{ .t = cfg.t }, .i32),
        .mask = zml.Shape.init(.{ .t = cfg.t, .p = columns, .k = cfg.pg }, .i32),
        .keyed = zml.Shape.init(.{ .t = cfg.t }, .f32),
    }, .{ .cfg = .{ .t = cfg.t, .s = parameters.seq_lens.dim(.b), .ap = columns, .pg = cfg.pg, .pages = cfg.pages, .is_causal = cfg.is_causal, .window = cfg.window } });
    return Decode.call(.{
        .q = q.convert(.bf16),
        .pages = meta.pages,
        .bounds = meta.bounds,
        .mask = meta.mask,
        .keyed = meta.keyed,
        .k_cache = if (cfg.kv_dtype == .bf16) k_cache.convert(.bf16) else k_cache,
        .v_cache = if (cfg.kv_dtype == .bf16) v_cache.convert(.bf16) else v_cache,
        .sink = sink,
    }, .{ .out = q.shape().withDtype(.bf16) }, .{ .cfg = cfg }).out;
}

pub const MetaCfg = struct { t: i64, s: i64, ap: i64, pg: i64, pages: i64, is_causal: bool, window: i64 };

/// Computes decode page indices, gather bounds, `[T, AP, PG]` sparse-preserving key mask, and keyed flag.
/// Keeps small-index selection VE-resident (avoiding 4-byte gather padding syncs) and fast-paths `T == 1, S == 1`.
pub const DecodeMeta = tcl.Kernel(MetaCfg, .{
    .name = "paged_decode_metadata",
    .inputs = &.{ "seq_lens", "query_offsets", "table" },
    .outputs = &.{ "pages", "bounds", "mask", "keyed" },
    .run = struct {
        fn run(b: *tcl.Builder, cfg: MetaCfg) tcl.FinishError!void {
            b.fuse();
            const T = b.axis("T", cfg.t);
            const S = b.axis("S", cfg.s);
            const O = b.axis("O", cfg.s + 1);
            const AP = b.axis("AP", cfg.ap);
            const PG = b.axis("PG", cfg.pg);
            const t = try b.declareArgs(.{
                .seq_lens = .{ .dtype = .i32, .axes = &.{S} },
                .query_offsets = .{ .dtype = .i32, .axes = &.{O} },
                .table = .{ .dtype = .i32, .axes = &.{ S, AP } },
            });
            var limit: builder.Tensor = undefined;
            var entries: builder.Tensor = undefined;
            if (cfg.t == 1 and cfg.s == 1) {
                const end = try selectMetadata(b, t.query_offsets, try selector(b, try b.arange(2, .i32, &.{T}, .{ .start = 1 }), O, 2), O);
                var visible = try b.reshape(t.seq_lens, &.{T}, .{});
                var op = b.tensorOperation(.{});
                const active = try op.commit(op.where(op.fetch(end, .{}), .gt, 0, 1, 0), .{});
                if (cfg.is_causal) {
                    op = b.tensorOperation(.{});
                    visible = try op.commit(op.fetch(visible, .{}).subi(op.fetch(end, .{})).addi(1), .{});
                }
                op = b.tensorOperation(.{});
                limit = try op.commit(op.fetch(visible, .{}).binary(.maxi, 0).binary(.mini, cfg.ap * cfg.pg).muli(op.fetch(active, .{})), .{});
                entries = try b.reshape(t.table, &.{ T, AP }, .{});
            } else {
                const ends = try selectMetadata(b, t.query_offsets, try selector(b, try b.arange(cfg.s + 1, .i32, &.{S}, .{ .start = 1 }), O, cfg.s + 1), O);
                const tokens = try b.arange(cfg.t, .i32, &.{T}, .{});
                const seq = try countBefore(b, ends, tokens, S);
                const own = try selector(b, seq, S, cfg.s);
                var op = b.tensorOperation(.{});
                const active = try op.commit(op.fetch(seq, .{}).muli(-1).addi(cfg.s).binary(.maxi, 0).binary(.mini, 1), .{});
                var visible = try selectMetadata(b, t.seq_lens, own, S);
                if (cfg.is_causal) {
                    const end = try selectMetadata(b, ends, own, S);
                    op = b.tensorOperation(.{});
                    visible = try op.commit(op.fetch(visible, .{}).subi(op.fetch(end, .{})).addi(op.fetch(tokens, .{})).addi(1), .{});
                }
                op = b.tensorOperation(.{});
                limit = try op.commit(op.fetch(visible, .{}).binary(.maxi, 0).binary(.mini, cfg.ap * cfg.pg).muli(op.fetch(active, .{})), .{});
                if (cfg.t >= 2 and cfg.s >= 2 and cfg.ap >= 8 and @rem(cfg.ap, 8) == 0) {
                    op = b.tensorOperation(.{});
                    const safe_seq = try op.commit(op.fetch(seq, .{}).binary(.mini, cfg.s - 1), .{});
                    entries = try b.gather(t.table, safe_seq, S, &.{ T, AP }, .{});
                } else {
                    entries = try selectMetadata(b, t.table, own, S);
                }
            }
            const pages = try validIndices(b, entries, cfg.pages);
            const firsts = try b.arange(cfg.ap * cfg.pg, .i32, &.{AP}, .{ .step = cfg.pg });
            var op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
            const used = try op.commit(op.fetch(limit, .{}).subi(op.fetch(firsts, .{})).binary(.maxi, 0).binary(.mini, 1), .{});
            op = b.tensorOperation(.{});
            const bounds = try op.commit(op.fetch(used, .{}).reduce(&.{AP}, .addi), .{});
            op = b.tensorOperation(.{});
            const spread = try op.commit(op.fetch(try b.arange(cfg.ap, .i32, &.{AP}, .{}), .{}).binary(.mini, cfg.pages - 1), .{});
            op = b.tensorOperation(.{});
            const read = try op.commit(op.where(op.fetch(used, .{}), .ne, 0, op.fetch(pages.safe, .{}), op.fetch(spread, .{ .broadcast_to = &.{ T, AP } })), .{});
            op = b.tensorOperation(.{});
            const keyed = try op.commit(op.fetch(used, .{}).muli(op.fetch(pages.valid, .{})).reduce(&.{AP}, .maxi).toFloat(), .{});
            op = b.tensorOperation(.{});
            const valid = try op.commit(op.fetch(pages.valid, .{ .broadcast_to = &.{ T, AP, PG } }), .{});
            const within_page = try b.arange(cfg.pg, .i32, &.{PG}, .{});
            op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
            const pos_2d = try op.commit(op.fetch(firsts, .{}).addi(op.fetch(within_page, .{})), .{});
            op = b.tensorOperation(.{});
            const position = try op.commit(op.fetch(pos_2d, .{ .broadcast_to = &.{ T, AP, PG } }), .{});
            op = b.tensorOperation(.{ .tactic = .elementwise });
            var mask = try op.commit(op.fetch(position, .{}).muli(-1).addi(op.fetch(limit, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(valid, .{})), .{});
            if (cfg.window > 0) {
                op = b.tensorOperation(.{ .tactic = .elementwise });
                mask = try op.commit(op.fetch(position, .{}).subi(op.fetch(limit, .{})).addi(cfg.window + 1).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
            }
            b.ret(&.{ read, bounds, mask, keyed });
        }
    }.run,
});

pub const Decode = tcl.Kernel(DecodeCfg, .{
    .name = "paged_decode_attention",
    .inputs = &.{ "q", "pages", "bounds", "mask", "keyed", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: DecodeCfg) tcl.FinishError!void {
            b.fuse();
            configure(b, .{ .tokens = cfg.t, .sequences = cfg.t, .b = cfg.t, .i = 1, .a = cfg.a, .chunk = cfg.a, .hkv = cfg.hkv, .g = cfg.g, .d = cfg.d, .pages = cfg.pages, .pg = cfg.pg, .scale = cfg.scale, .decode = true });
            const T = b.axis("T", cfg.t);
            const AP = b.axis("AP", @divExact(cfg.a, cfg.pg));
            const Hkv = b.axis("Hkv", cfg.hkv);
            const G = b.axis("G", cfg.g);
            const D = b.axis("D", cfg.d);
            const P = b.axis("P", cfg.pages);
            const PG = b.axis("PG", cfg.pg);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ T, Hkv, G, D } },
                .pages = .{ .dtype = .i32, .axes = &.{ T, AP } },
                .bounds = .{ .dtype = .i32, .axes = &.{T} },
                .mask = .{ .dtype = .i32, .axes = &.{ T, AP, PG } },
                .keyed = .{ .dtype = .f32, .axes = &.{T} },
                .k_cache = .{ .dtype = cfg.kv_dtype, .axes = &.{ P, PG, Hkv, D } },
                .v_cache = .{ .dtype = cfg.kv_dtype, .axes = &.{ P, PG, Hkv, D } },
                .sink = .{ .dtype = .f32, .axes = &.{ Hkv, G } },
            });
            const sink = if (cfg.use_sink) t.sink else null;
            const groups = @divExact(cfg.t, cfg.group);
            if (groups == 1) return b.ret(&.{try decodeTokens(b, cfg.scale, t.q, t.pages, t.bounds, t.mask, t.keyed, t.k_cache, t.v_cache, sink)});
            const NG = b.axis("NG", groups);
            const TG = b.axis("TG", @divExact(cfg.t, groups));
            var loop = b.openFor(groups, .{try b.scratchpad(.bf16, &.{ NG, TG, Hkv, G, D })});
            {
                const q = try b.indexRead(try b.reshape(t.q, &.{ NG, TG, Hkv, G, D }, .{}), loop.iv);
                const pages = try b.indexRead(try b.reshape(t.pages, &.{ NG, TG, AP }, .{}), loop.iv);
                const bounds = try b.indexRead(try b.reshape(t.bounds, &.{ NG, TG }, .{}), loop.iv);
                const mask = try b.indexRead(try b.reshape(t.mask, &.{ NG, TG, AP, PG }, .{}), loop.iv);
                const keyed = try b.indexRead(try b.reshape(t.keyed, &.{ NG, TG }, .{}), loop.iv);
                const out = try decodeTokens(b, cfg.scale, q, pages, bounds, mask, keyed, t.k_cache, t.v_cache, sink);
                try loop.yield(.{try b.indexWrite(loop.carried[0], loop.iv, out)});
            }
            b.ret(&.{try b.reshape(loop.results[0], &.{ T, Hkv, G, D }, .{})});
        }
    }.run,
});

/// Groups of at most `unmasked_group_tokens` tokens whose tokens times keys fit `unmasked_decode_keys`.
pub fn decodeGroups(tokens: i64, keys: i64) i64 {
    var groups: i64 = 1;
    while ((@divExact(tokens, groups) > unmasked_group_tokens or @divExact(tokens, groups) * keys > unmasked_decode_keys) and groups < tokens) {
        groups += 1;
        while (@rem(tokens, groups) != 0) groups += 1;
    }
    return groups;
}

/// `keyed` scales the softmax: zero for tokens without keys.
fn decodeTokens(b: *tcl.Builder, scale: f32, q: builder.Tensor, pages: builder.Tensor, bounds: builder.Tensor, key_mask: builder.Tensor, keyed: builder.Tensor, k_cache: builder.Tensor, v_cache: builder.Tensor, sink: ?builder.Tensor) tcl.FinishError!builder.Tensor {
    const T = q.axes[0];
    const Hkv = q.axes[1];
    const G = q.axes[2];
    const D = q.axes[3];
    const AP = pages.axes[1];
    const P = k_cache.axes[0];
    const PG = k_cache.axes[1];
    const keys: []const tcl.Axis = &.{ AP, PG };
    const k = try upcastKv(b, try b.gather(k_cache, pages, P, &.{ T, AP, PG, Hkv, D }, .{ .valid_length = bounds }));
    const v = try upcastKv(b, try b.gather(v_cache, pages, P, &.{ T, AP, PG, Hkv, D }, .{ .valid_length = bounds }));
    var op = b.tensorOperation(.{});
    var scores_val = op.contract(q, k, &.{ Hkv, G, T, AP, PG });
    if (scale != 1.0) scores_val = scores_val.mulf(scale);
    const scores = try op.commit(scores_val, .{});
    op = b.tensorOperation(.{});
    const s = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(key_mask, .{}), .ne, 0, s, score_min), .{});
    op = b.tensorOperation(.{});
    const p = if (sink) |logits| blk: {
        const maximum = try op.commit(op.fetch(masked, .{}).reduce(keys, .maxf).maxf(op.fetch(logits, .{ .broadcast_to = &.{ Hkv, G, T } })), .{});
        op = b.tensorOperation(.{});
        const e = try op.commit(op.fetch(masked, .{}).subf(op.fetch(maximum, .{})).exp(), .{});
        op = b.tensorOperation(.{});
        const sink_exp = try op.commit(op.fetch(maximum, .{}).mulf(-1).addf(op.fetch(logits, .{})).exp(), .{});
        op = b.tensorOperation(.{});
        const denominator = try op.commit(op.fetch(e, .{}).reduce(keys, .addf).addf(op.fetch(sink_exp, .{})), .{});
        op = b.tensorOperation(.{});
        break :blk try op.commit(op.fetch(e, .{}).divf(op.fetch(denominator, .{})).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
    } else blk: {
        const x = op.fetch(masked, .{});
        const e = x.subf(x.reduce(keys, .maxf)).exp();
        break :blk try op.commit(e.divf(e.reduce(keys, .addf)).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
    };
    op = b.tensorOperation(.{});
    return op.commit(op.contract(v, p, &.{ T, Hkv, G, D }), .{ .dtype = .bf16 });
}

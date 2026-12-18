//! Furiosa RNGD hybrid head + chunked-tail single-token decode TCL kernels (`HybridMeta` and `HybridDecode`).
const std = @import("std");

const builder = @import("dsl/tcl/builder");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;
const paged_attn = @import("paged_attn.zig");
const SoftmaxState = paged_attn.SoftmaxState;
const chunkSoftmax = paged_attn.chunkSoftmax;
const countBefore = paged_attn.countBefore;
const expDifference = paged_attn.expDifference;
const mergeSoftmax = paged_attn.mergeSoftmax;
const score_min = paged_attn.score_min;
const selectMetadata = paged_attn.selectMetadata;
const selector = paged_attn.selector;
const validIndices = paged_attn.validIndices;

pub const head_keys = 4096;
pub const tail_chunk_keys = 8192;

pub const HybridCfg = struct {
    t: i64,
    s: i64,
    /// Head pages, tail chunks and pages per tail chunk.
    hp: i64,
    nc: i64,
    cp: i64,
    pg: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    scale: f32,
    is_causal: bool,
};

pub fn hybridDecodeAttention(parameters: anytype, q: Tensor, k_cache: Tensor, v_cache: Tensor, scale: f32, is_causal: bool, plan: anytype) Tensor {
    const pg = k_cache.dim(.k_chunk);
    const t = q.dim(.b);
    const s = parameters.seq_lens.dim(.b);
    const hp = std.math.divCeil(i64, plan.head, pg) catch unreachable;
    const cp = std.math.divCeil(i64, plan.chunk, pg) catch unreachable;
    const nc = std.math.divCeil(i64, parameters.block_table.dim(.p) - hp, cp) catch unreachable;
    const cfg: HybridCfg = .{ .t = t, .s = s, .hp = hp, .nc = nc, .cp = cp, .pg = pg, .hkv = q.dim(.hkv), .g = q.dim(.hg), .d = q.dim(.hd), .pages = k_cache.dim(.page), .scale = scale, .is_causal = is_causal };
    const table = parameters.block_table.pad(-1, .{ .p = Tensor.Pad{ .high = hp + nc * cp - parameters.block_table.dim(.p) } });
    const meta = HybridMeta.call(.{ .seq_lens = parameters.seq_lens, .query_offsets = parameters.query_start_len, .table = table }, .{
        .hpages = zml.Shape.init(.{ .t = t, .p = hp }, .i32),
        .hmask = zml.Shape.init(.{ .t = t, .a = hp * pg }, .i32),
        .hbounds = zml.Shape.init(.{ .t = t }, .i32),
        .tpages = zml.Shape.init(.{ .c = nc, .t = t, .p = cp }, .i32),
        .tmask = zml.Shape.init(.{ .c = nc, .t = t, .a = cp * pg }, .i32),
        .tbounds = zml.Shape.init(.{ .c = nc, .t = t }, .i32),
        .limits = zml.Shape.init(.{ .t = t }, .i32),
        .keyed = zml.Shape.init(.{ .t = t }, .f32),
    }, .{ .cfg = cfg });
    return HybridDecode.call(.{
        .q = q.convert(.bf16),
        .hpages = meta.hpages,
        .hmask = meta.hmask,
        .hbounds = meta.hbounds,
        .tpages = meta.tpages,
        .tmask = meta.tmask,
        .tbounds = meta.tbounds,
        .limits = meta.limits,
        .keyed = meta.keyed,
        .k_cache = k_cache.convert(.bf16),
        .v_cache = v_cache.convert(.bf16),
    }, .{ .out = q.shape().withDtype(.bf16) }, .{ .cfg = cfg }).out;
}

/// Per token, once per forward pass. Tail chunks are chunk-major, only those holding keys of the
/// longest token; `limits` is the visible key count.
pub const HybridMeta = tcl.Kernel(HybridCfg, .{
    .name = "paged_hybrid_metadata",
    .inputs = &.{ "seq_lens", "query_offsets", "table" },
    .outputs = &.{ "hpages", "hmask", "hbounds", "tpages", "tmask", "tbounds", "limits", "keyed" },
    .run = struct {
        fn run(b: *tcl.Builder, cfg: HybridCfg) tcl.FinishError!void {
            const total = (cfg.hp + cfg.nc * cfg.cp) * cfg.pg;
            const T = b.axis("T", cfg.t);
            const S = b.axis("S", cfg.s);
            const O = b.axis("O", cfg.s + 1);
            const AP = b.axis("AP", cfg.hp + cfg.nc * cfg.cp);
            const HP = b.axis("HP", cfg.hp);
            const RP = b.axis("RP", cfg.nc * cfg.cp);
            const NC = b.axis("NC", cfg.nc);
            const CP = b.axis("CP", cfg.cp);
            const HA = b.axis("HA", cfg.hp * cfg.pg);
            const CK = b.axis("CK", cfg.cp * cfg.pg);
            const t = try b.declareArgs(.{
                .seq_lens = .{ .dtype = .i32, .axes = &.{S} },
                .query_offsets = .{ .dtype = .i32, .axes = &.{O} },
                .table = .{ .dtype = .i32, .axes = &.{ S, AP } },
            });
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
            const limit = try op.commit(op.fetch(visible, .{}).binary(.maxi, 0).binary(.mini, total).muli(op.fetch(active, .{})), .{});

            // WORKAROUND (TCC 2026.5.0b0): a 3-D one-hot product computes garbage when the one-hot is read
            // first, so the selection is 2-D per chunk. Repro: repro_onehot_einsum_by_ve_wrong_values_run.py.
            // Remove once it is exact on RNGD.
            const rows1 = try b.reshape(try b.slice(t.table, AP, cfg.hp, &.{ S, RP }, .{}), &.{ S, NC, CP }, .{});
            op = b.tensorOperation(.{});
            const rows = try op.commit(op.fetch(rows1, .{}), .{ .axes = &.{ NC, S, CP } });
            // Trips never exceed nc: `limit` is at most the table's keys.
            const trips = try b.symExpr(.div, try b.symExpr(.add, try b.reduceMaxI32(limit), cfg.cp * cfg.pg - 1 - cfg.hp * cfg.pg), cfg.cp * cfg.pg);
            var loop = b.openFor(trips, .{ try b.scratchpad(.i32, &.{ NC, T, CP }), try b.scratchpad(.i32, &.{ NC, T, CK }), try b.scratchpad(.i32, &.{ NC, T }), try b.full(0, .i32, &.{T}) });
            {
                const reads, const masks, const counts, const seen = loop.carried;
                const first = try b.symExpr(.add, try b.symExpr(.mul, loop.iv, cfg.cp * cfg.pg), cfg.hp * cfg.pg);
                const chunk = try hybridColumns(b, cfg, own, try b.indexRead(rows, loop.iv), limit, first, CP, CK);
                op = b.tensorOperation(.{});
                const any = try op.commit(op.fetch(seen, .{}).binary(.maxi, op.fetch(chunk.any, .{})), .{});
                try loop.yield(.{
                    try b.indexWrite(reads, loop.iv, chunk.pages),
                    try b.indexWrite(masks, loop.iv, chunk.mask),
                    try b.indexWrite(counts, loop.iv, chunk.bounds),
                    any,
                });
            }
            const head = try hybridColumns(b, cfg, own, try b.slice(t.table, AP, 0, &.{ S, HP }, .{}), limit, 0, HP, HA);
            op = b.tensorOperation(.{});
            const keyed = try op.commit(op.fetch(head.any, .{}).binary(.maxi, op.fetch(loop.results[3], .{})).toFloat(), .{});
            b.ret(&.{ head.pages, head.mask, head.bounds, loop.results[0], loop.results[1], loop.results[2], limit, keyed });
        }
    }.run,
});

/// Columns start at key `first`; sparse gathers never read past a token's `bounds`.
fn hybridColumns(b: *tcl.Builder, cfg: HybridCfg, own: builder.Tensor, table: builder.Tensor, limit: builder.Tensor, first: anytype, cols: tcl.Axis, keys: tcl.Axis) tcl.FinishError!struct { pages: builder.Tensor, mask: builder.Tensor, bounds: builder.Tensor, any: builder.Tensor } {
    const T = own.axes[0];
    const S = own.axes[1];
    const PG = b.axis("PG", cfg.pg);
    const pages = try validIndices(b, try selectMetadata(b, table, own, S), cfg.pages);
    var op = b.tensorOperation(.{});
    const firsts = try op.commit(op.fetch(try b.arange(cols.size * cfg.pg, .i32, &.{cols}, .{ .step = cfg.pg }), .{}).addi(if (@TypeOf(first) == builder.Tensor) op.fetch(first, .{}) else first), .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const used = try op.commit(op.fetch(limit, .{}).subi(op.fetch(firsts, .{})).binary(.maxi, 0).binary(.mini, 1), .{});
    op = b.tensorOperation(.{});
    const bounds = try op.commit(op.fetch(used, .{}).reduce(&.{cols}, .addi), .{});
    op = b.tensorOperation(.{});
    const any = try op.commit(op.fetch(used, .{}).muli(op.fetch(pages.valid, .{})).reduce(&.{cols}, .maxi), .{});
    op = b.tensorOperation(.{});
    const key_ids = try op.commit(op.fetch(try b.arange(keys.size, .i32, &.{keys}, .{}), .{}).addi(if (@TypeOf(first) == builder.Tensor) op.fetch(first, .{}) else first), .{});
    const to: []const tcl.Axis = &.{ T, cols, PG };
    op = b.tensorOperation(.{});
    const position = try op.commit(op.fetch(try b.reshape(key_ids, &.{ cols, PG }, .{}), .{ .broadcast_to = to }), .{});
    op = b.tensorOperation(.{});
    const valid = try op.commit(op.fetch(pages.valid, .{ .broadcast_to = to }), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const mask = try op.commit(op.fetch(position, .{}).muli(-1).addi(op.fetch(limit, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(valid, .{})), .{});
    return .{ .pages = pages.safe, .mask = try b.reshape(mask, &.{ T, keys }, .{}), .bounds = bounds, .any = any };
}

pub const HybridDecode = tcl.Kernel(HybridCfg, .{
    .name = "paged_hybrid_decode_attention",
    .inputs = &.{ "q", "hpages", "hmask", "hbounds", "tpages", "tmask", "tbounds", "limits", "keyed", "k_cache", "v_cache" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: HybridCfg) tcl.FinishError!void {
            b.fuse();
            const a = hybridAxes(b, cfg);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
                .hpages = .{ .dtype = .i32, .axes = &.{ a.T, a.HP } },
                .hmask = .{ .dtype = .i32, .axes = &.{ a.T, a.HA } },
                .hbounds = .{ .dtype = .i32, .axes = &.{a.T} },
                .tpages = .{ .dtype = .i32, .axes = &.{ a.NC, a.T, a.CP } },
                .tmask = .{ .dtype = .i32, .axes = &.{ a.NC, a.T, a.CK } },
                .tbounds = .{ .dtype = .i32, .axes = &.{ a.NC, a.T } },
                .limits = .{ .dtype = .i32, .axes = &.{a.T} },
                .keyed = .{ .dtype = .f32, .axes = &.{a.T} },
                .k_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .v_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
            });
            const tail = try hybridTail(b, cfg, a, t.q, t.tpages, t.tmask, t.tbounds, t.limits, t.k_cache, t.v_cache);
            b.ret(&.{try hybridHead(b, cfg, a, t.q, t.hpages, t.hmask, t.hbounds, t.keyed, t.k_cache, t.v_cache, tail)});
        }
    }.run,
});

const HybridAxes = struct { T: tcl.Axis, HP: tcl.Axis, HA: tcl.Axis, NC: tcl.Axis, CP: tcl.Axis, CK: tcl.Axis, Hkv: tcl.Axis, G: tcl.Axis, D: tcl.Axis, P: tcl.Axis, PG: tcl.Axis };

fn hybridAxes(b: *tcl.Builder, cfg: HybridCfg) HybridAxes {
    return .{
        .T = b.axis("T", cfg.t),
        .HP = b.axis("HP", cfg.hp),
        .HA = b.axis("HA", cfg.hp * cfg.pg),
        .NC = b.axis("NC", cfg.nc),
        .CP = b.axis("CP", cfg.cp),
        .CK = b.axis("CK", cfg.cp * cfg.pg),
        .Hkv = b.axis("Hkv", cfg.hkv),
        .G = b.axis("G", cfg.g),
        .D = b.axis("D", cfg.d),
        .P = b.axis("P", cfg.pages),
        .PG = b.axis("PG", cfg.pg),
    };
}

fn hybridTail(b: *tcl.Builder, cfg: HybridCfg, a: HybridAxes, q: builder.Tensor, tpages: builder.Tensor, tmask: builder.Tensor, tbounds: builder.Tensor, limits: builder.Tensor, k_cache: builder.Tensor, v_cache: builder.Tensor) tcl.FinishError!SoftmaxState {
    const stats: []const tcl.Axis = &.{ a.Hkv, a.G, a.T };
    const trips = try b.symExpr(.div, try b.symExpr(.add, try b.reduceMaxI32(limits), cfg.cp * cfg.pg - 1 - cfg.hp * cfg.pg), cfg.cp * cfg.pg);
    var loop = b.openFor(trips, .{ try b.full(score_min, .f32, stats), try b.full(0, .f32, stats), try b.full(0, .f32, &.{ a.T, a.Hkv, a.G, a.D }) });
    {
        const max, const sum, const out = loop.carried;
        const mask = try b.reshape(try b.indexRead(tmask, loop.iv), &.{ a.T, a.CP, a.PG }, .{});
        const bounds = try b.indexRead(tbounds, loop.iv);
        const pages = try b.indexRead(tpages, loop.iv);
        const k = try b.gather(k_cache, pages, a.P, &.{ a.T, a.CP, a.PG, a.Hkv, a.D }, .{ .valid_length = bounds });
        const v = try b.gather(v_cache, pages, a.P, &.{ a.T, a.CP, a.PG, a.Hkv, a.D }, .{ .valid_length = bounds });
        const merged = try mergeSoftmax(b, .{ .max = max, .sum = sum, .out = out }, try chunkSoftmax(b, cfg, q, k, v, mask));
        try loop.yield(.{ merged.max, merged.sum, merged.out });
    }
    return .{ .max = loop.results[0], .sum = loop.results[1], .out = loop.results[2] };
}

fn hybridHead(b: *tcl.Builder, cfg: HybridCfg, a: HybridAxes, q: builder.Tensor, hpages: builder.Tensor, hmask: builder.Tensor, hbounds: builder.Tensor, keyed: builder.Tensor, k_cache: builder.Tensor, v_cache: builder.Tensor, tail: SoftmaxState) tcl.FinishError!builder.Tensor {
    const head_mask = try b.reshape(hmask, &.{ a.T, a.HP, a.PG }, .{});
    const head_k = try b.gather(k_cache, hpages, a.P, &.{ a.T, a.HP, a.PG, a.Hkv, a.D }, .{ .valid_length = hbounds });
    const head_v = try b.gather(v_cache, hpages, a.P, &.{ a.T, a.HP, a.PG, a.Hkv, a.D }, .{ .valid_length = hbounds });
    const keys: []const tcl.Axis = &.{ a.HP, a.PG };
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q, head_k, &.{ a.Hkv, a.G, a.T, a.HP, a.PG }).mulf(cfg.scale), .{});
    op = b.tensorOperation(.{});
    const sv = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(head_mask, .{}), .ne, 0, sv, score_min), .{});
    op = b.tensorOperation(.{});
    const max = try op.commit(op.fetch(masked, .{}).reduce(keys, .maxf).maxf(op.fetch(tail.max, .{})), .{});
    const alpha = try expDifference(b, tail.max, max);
    op = b.tensorOperation(.{});
    const carried = try op.commit(op.fetch(tail.sum, .{}).mulf(op.fetch(alpha, .{})), .{});
    op = b.tensorOperation(.{});
    const denominator = try op.commit(op.fetch(masked, .{}).subf(op.fetch(max, .{})).exp().reduce(keys, .addf).addf(op.fetch(carried, .{})), .{});
    op = b.tensorOperation(.{});
    const p = try op.commit(op.fetch(masked, .{}).subf(op.fetch(max, .{})).exp().divf(op.fetch(denominator, .{})).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
    op = b.tensorOperation(.{});
    const head = try op.commit(op.contract(head_v, p, &.{ a.T, a.Hkv, a.G, a.D }), .{});
    op = b.tensorOperation(.{});
    const factor = try op.commit(op.fetch(alpha, .{}).divf(op.fetch(denominator, .{})), .{});
    op = b.tensorOperation(.{});
    return op.commit(op.fetch(tail.out, .{}).mulf(op.fetch(factor, .{})).addf(op.fetch(head, .{})).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
}

//! Metal paged attention kernels: fa_vec_paged and the split reduce of both
//! decode kernels, and paged_attention_tiled otherwise.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const attention = @import("zml/kernels/attention/metal");
const steel = attention.steel;

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const simd_width = attention.simd_width;

/// fa_vec_paged: bf16 decode over paged caches, one query head per
/// threadgroup. Simdgroup s takes position split s of the threadgroup.
pub const FaVecPaged = struct {
    pub const Cfg = struct {
        /// The key and value head dimension.
        head_dim: i32,
        /// The page size.
        block_size: i32,
        /// The in-page position stride, n_kv * head_dim elements.
        position_stride: i32,
        splits: i32,
        /// Number of splits processed per threadgroup (>= 1, divides `splits`).
        splits_per_tg: i32 = 1,
        has_window: bool = false,
        /// Reads a sink logit per query token and head, `sinks[tokens, heads]`.
        has_sinks: bool = false,
        /// Distances covered by the relative bias `rel_bias[tokens, heads, extent]`,
        /// added to the logit of the key that many positions before the query; 0 for none.
        bias_extent: i32 = 0,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_vec_paged",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "seq_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        switch (cfg.head_dim) {
            32, 64, 128, 256, 512 => {},
            else => std.debug.panic("fa_vec_paged: head_dim {d} unsupported (32, 64, 128, 256 or 512)", .{cfg.head_dim}),
        }
        if (cfg.splits_per_tg < 1 or @rem(cfg.splits, cfg.splits_per_tg) != 0)
            std.debug.panic("fa_vec_paged: splits_per_tg {d} must divide splits {d}", .{ cfg.splits_per_tg, cfg.splits });
        const char_in: ArgSpec = .{ .buffer = .{ .type = .char, .const_ = true, .restrict = true } };
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const a = try b.declareArgs(.{
            .args = .{ .constant_struct = DecodeArgs },
            .q = char_in,
            .k_cache = char_in,
            .v_cache = char_in,
            .block_tables = int_in,
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
            .dst = .{ .buffer = .{ .type = .char, .restrict = true } },
            .tgpig = .{ .threadgroup_position_in_grid = .uint3 },
            .tgpg = .{ .threadgroups_per_grid = .uint3 },
            .tiisg = .{ .thread_index_in_simdgroup = .ushort },
            .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
        });

        const D = cfg.head_dim;
        const D4 = @divExact(D, 4);
        const NWG = cfg.splits;

        const num_heads = a.args.field("num_heads");
        const group = num_heads.div(a.args.field("num_kv_heads"));
        const r = a.tgpig.at(2).to(.int);
        const iq2 = a.tgpig.at(1).to(.int);
        const ikv = iq2.div(group);
        const s_in_tg = a.sgitg.to(.int);
        const tg_x = a.tgpig.at(0).to(.int);
        const iwg = tg_x.mul(cfg.splits_per_tg).add(s_in_tg);
        const rid = r.to(.long).mul(num_heads.to(.uint)).add(iq2);
        const nrows = a.tgpg.at(2).to(.long).mul(num_heads.to(.uint));

        // Padding rows: PagedDecodeReduce zeroes them when there are splits.
        const num_seqs = a.args.field("num_seqs");
        var padding = b.openIf(r.ge(a.cu_seqlens_q.load(num_seqs)));
        {
            if (NWG == 1) {
                const dst4 = a.dst.to(.bfloat4).add(rid.mul(D4));
                var loop = b.openFor(a.tiisg.to(.short), D4, simd_width);
                {
                    dst4.store(loop.iv, b.constant(.float4, 0).to(.bfloat4));
                    loop.close();
                }
            }
            b.return_();
            padding.close();
        }

        const seq: Sequence = .of(b, a.cu_seqlens_q, a.seq_lens, num_seqs, if (cfg.has_window) a.args.field("sliding_window") else null, r);
        const live = if (NWG > 1) seq.liveSplits(b, simd_width, NWG) else b.lift(@as(i32, 1));

        if (NWG > 1) b.returnIf(iwg.ge(live));

        const decode: attention.VecDecode = .{
            .head_dim = D,
            .splits = NWG,
            .lane = a.tiisg,
            .split = iwg,
            .live = live,
            .row = rid,
            .rows = nrows,
            .q = a.q,
            .k = a.k_cache.add(ikv.to(.ulong).mul(D).mul(2)),
            .v = a.v_cache.add(ikv.to(.ulong).mul(D).mul(2)),
            .dst = a.dst,
            .args = a.args,
            .kv_len = seq.kv_len,
            .kv_lo = seq.kv_lo,
            .sinks = if (cfg.has_sinks) a.sinks else null,
            .rel_bias = if (cfg.bias_extent > 0) a.rel_bias else null,
            .bias_extent = cfg.bias_extent,
        };
        const pages: Pages = .{
            .table = a.block_tables.add(seq.idx.to(.ulong).mul(a.args.field("max_blocks").to(.uint))),
            .block_size = cfg.block_size,
            .position_stride = cfg.position_stride,
        };
        decode.run(b, pages);
    }

    /// K/V rows of a sequence's pages, `position_stride` elements apart in a
    /// page of `block_size` positions.
    const Pages = struct {
        table: Value,
        block_size: i32,
        position_stride: i32,

        /// The pages a chunk of 32 positions, starting at a multiple of 32, spans.
        const Paging = enum { one_page, two_pages, per_row };

        const Chunk = struct { p0_off: Value, p1_off: Value };

        fn paging(self: Pages) Paging {
            return if (@rem(self.block_size, simd_width) == 0) .one_page else if (self.block_size == 16) .two_pages else .per_row;
        }

        /// Looks up the chunk's pages once for its 32 rows.
        pub fn chunk(self: Pages, b: *Builder, ic: Value, kv_len: Value) Chunk {
            const page_bytes: u32 = @intCast(self.block_size * self.position_stride * 2);
            const p0_off = if (self.paging() != .per_row)
                self.table.load(ic.div(self.block_size)).to(.uint).to(.ulong).mul(b.constant(.uint, page_bytes))
            else
                b.constant(.ulong, 0);
            const p1_off = if (self.paging() == .two_pages)
                self.table.load(b.min(ic.add(16), kv_len.sub(1)).div(16)).to(.uint).to(.ulong).mul(b.constant(.uint, page_bytes))
            else
                p0_off;
            return .{ .p0_off = p0_off, .p1_off = p1_off };
        }

        pub fn row(self: Pages, b: *Builder, c: Chunk, cache: Value, p: Value, chunk_row: Value) Value {
            const BS = self.block_size;
            const row_bytes: u32 = @intCast(self.position_stride * 2);
            switch (self.paging()) {
                .one_page => return cache.add(c.p0_off.add(p.rem(BS).to(.uint).mul(b.constant(.uint, row_bytes)))),
                .two_pages => return cache.add(b.ternary(chunk_row.lt(16), c.p0_off, c.p1_off).add(p.rem(16).to(.uint).mul(b.constant(.uint, row_bytes)))),
                .per_row => {
                    const page = self.table.load(p.div(BS)).to(.uint).to(.ulong).mul(b.constant(.uint, BS * self.position_stride));
                    const in_page = p.rem(BS).to(.uint).mul(b.constant(.uint, self.position_stride));
                    return cache.add(page.add(in_page).mul(2));
                },
            }
        }
    };
};

/// The runtime arguments of the decode kernels, fa_vec_paged, paged_decode_gqa
/// and their split reduce.
pub const DecodeHostArgs = extern struct {
    num_heads: i32,
    num_kv_heads: i32,
    max_blocks: i32,
    num_seqs: i32,
    /// Below 0 for global attention.
    sliding_window: i32,
    /// Query heads per paged_decode_gqa threadgroup.
    heads_per_tg: i32,
    scale: f32,
};

pub const DecodeArgs: metal.Struct = .{ .name = "paged_decode_args", .fields = &.{
    .{ .name = "num_heads", .type = .int },
    .{ .name = "num_kv_heads", .type = .int },
    .{ .name = "max_blocks", .type = .int },
    .{ .name = "num_seqs", .type = .int },
    .{ .name = "sliding_window", .type = .int },
    .{ .name = "heads_per_tg", .type = .int },
    .{ .name = "scale", .type = .float },
} };

/// The sequence of decode query row `r` and the keys it attends, [kv_lo, kv_len).
pub const Sequence = struct {
    idx: Value,
    kv_len: Value,
    kv_lo: Value,

    pub fn of(b: *Builder, cu_seqlens_q: Value, seq_lens: Value, num_seqs: Value, sliding_window: ?Value, r: Value) Sequence {
        const lo = b.local(.int, 0);
        const hi = b.local(.int, num_seqs.sub(1));
        var search = b.openLoop(.{});
        {
            search.body(lo.lt(hi));
        }
        {
            const mid = lo.add(hi).add(1).shr(1);
            var half = b.openIfElse(cu_seqlens_q.load(mid).le(r), .{});
            {
                lo.assign(mid);
                half.elseBranch();
            }
            {
                hi.assign(mid.sub(1));
                half.close();
            }
            search.close();
        }
        const idx = lo.rvalue();
        const q_start = cu_seqlens_q.load(idx);
        const q_len = cu_seqlens_q.load(idx.add(1)).sub(q_start);
        const q_pos = r.sub(q_start);
        const kv_len = seq_lens.load(idx).sub(q_len).add(q_pos).add(1);
        const kv_lo = if (sliding_window) |window| b.max(0, kv_len.sub(window)) else b.constant(.int, 0);
        return .{ .idx = idx, .kv_len = kv_len, .kv_lo = kv_lo };
    }

    /// The splits, at most `splits`, whose first chunk of `chunk` keys holds
    /// keys of the sequence.
    pub fn liveSplits(seq: Sequence, b: *Builder, chunk: i32, splits: i32) Value {
        const chunks = seq.kv_len.add(chunk - 1).div(chunk).sub(seq.kv_lo.div(chunk));
        return b.ternary(seq.kv_len.le(seq.kv_lo), b.constant(.int, 0), b.min(splits, b.max(0, chunks)));
    }
};

/// paged_decode_reduce: merges the split partials of fa_vec_paged and
/// paged_decode_gqa.
pub const PagedDecodeReduce = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        /// Number of partials per row in `htmp`.
        splits: i32,
        /// Keys per chunk of the decode kernel.
        chunk: i32,
        has_window: bool = false,
        /// Adds a sink logit per query token and head, `sinks[tokens, heads]`.
        has_sinks: bool = false,
    };

    pub const simdgroups = 8;

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "paged_decode_reduce",
        .inputs = &.{ "htmp", "seq_lens", "cu_seqlens_q", "sinks" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const a = try b.declareArgs(.{
            .args = .{ .constant_struct = DecodeArgs },
            .htmp = .{ .buffer = .{ .type = .char, .const_ = true, .restrict = true } },
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .dst = .{ .buffer = .{ .type = .char, .restrict = true } },
            .tgpig = .{ .threadgroup_position_in_grid = .uint2 },
            .tgpg = .{ .threadgroups_per_grid = .uint2 },
            .tiisg = .{ .thread_index_in_simdgroup = .ushort },
            .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
        });
        const T4: Type = .vec(cfg.dtype.scalar, 4);
        const rid = a.tgpig.at(0).to(.ulong);
        const r = a.tgpig.at(0).div(a.args.field("num_heads").to(.uint)).to(.int);
        const i = a.tgpig.at(1).to(.int).mul(simdgroups).add(a.sgitg.to(.int));
        const dst4 = a.dst.to(T4).add(rid.mul(@divExact(cfg.head_dim, 4)));

        const live = b.local(.int, 0);
        const num_seqs = a.args.field("num_seqs");
        var real = b.openIf(r.lt(a.cu_seqlens_q.load(num_seqs)));
        {
            const seq: Sequence = .of(b, a.cu_seqlens_q, a.seq_lens, num_seqs, if (cfg.has_window) a.args.field("sliding_window") else null, r);
            live.assign(seq.liveSplits(b, cfg.chunk, cfg.splits));
            real.close();
        }
        var empty = b.openIf(live.le(0));
        {
            var lane0 = b.openIf(a.tiisg.eq(0));
            {
                dst4.store(i, b.constant(T4, 0));
                lane0.close();
            }
            b.return_();
            empty.close();
        }

        const merge: attention.MergeSplits = .{
            .htmp = a.htmp,
            .rows = a.tgpg.at(0),
            .row = rid,
            .i = i,
            .lane = a.tiisg,
            .live = live,
            .splits = cfg.splits,
            .head_dim = cfg.head_dim,
            .dst = dst4,
            .sinks = if (cfg.has_sinks) a.sinks else null,
        };
        merge.run(b);
    }
};

/// The runtime arguments of the tiled kernels, paged_attention_tiled and pa_nax.
pub const TiledHostArgs = extern struct {
    num_heads: i32,
    num_kv_heads: i32,
    max_num_blocks_per_seq: i32,
    num_seqs: i32,
    total_q_tokens: i32,
    /// Below 0 for global attention.
    sliding_window: i32,
    scale: f32,
};

pub const TiledArgs: metal.Struct = .{ .name = "paged_attention_args", .fields = &.{
    .{ .name = "num_heads", .type = .int },
    .{ .name = "num_kv_heads", .type = .int },
    .{ .name = "max_num_blocks_per_seq", .type = .int },
    .{ .name = "num_seqs", .type = .int },
    .{ .name = "total_q_tokens", .type = .int },
    .{ .name = "sliding_window", .type = .int },
    .{ .name = "scale", .type = .float },
} };

/// The K/V rows of a sequence's pages and a KV head: position `pos` is in
/// page `block_table[pos / block_size]` of `block_stride` elements, with
/// positions `token_stride` elements apart in a page.
pub const PagedRows = struct {
    block_table: Value,
    token_stride: Value,
    block_stride: Value,
    head_off: Value,
    block_size: i32,

    pub fn init(block_table: Value, kv_head: Value, num_kv_heads: Value, head_dim: i32, block_size: i32) PagedRows {
        const token_stride = num_kv_heads.to(.ulong).mul(head_dim);
        return .{
            .block_table = block_table,
            .token_stride = token_stride,
            .block_stride = token_stride.mul(@as(u64, @intCast(block_size))),
            .head_off = kv_head.to(.ulong).mul(head_dim),
            .block_size = block_size,
        };
    }

    /// The element offset of the row of position `pos`.
    pub fn offset(self: PagedRows, pos: Value) Value {
        const p = pos.to(.uint);
        const page = self.block_table.load(p.div(self.block_size)).to(.ulong).mul(self.block_stride);
        return page.add(p.rem(self.block_size).to(.ulong).mul(self.token_stride)).add(self.head_off);
    }

    /// The preloaded page base for `pos` (`block_table[page_idx] * block_stride + head_off`).
    pub fn pageBase(self: PagedRows, pos: Value) Value {
        return self.block_table.load(pos.to(.uint).div(self.block_size)).to(.ulong).mul(self.block_stride).add(self.head_off);
    }

    /// The element offset of `pos` using a preloaded page base from `pageBase`.
    pub fn offsetInPage(self: PagedRows, page_base: Value, pos: Value) Value {
        return page_base.add(pos.to(.uint).rem(self.block_size).to(.ulong).mul(self.token_stride));
    }
};

/// A tiled kernel's query block: each sequence starts a new block of `bq`
/// queries, so the blocks of sequence s start at `cu_seqlens_q[s] / bq + s`.
pub const QueryBlock = struct {
    seq_idx: Value,
    q_seq_start: Value,
    cur_q_len: Value,
    /// The block's first query within the sequence.
    q_pos_start: Value,
};

/// Finds query block `block` of the tiled kernels' `a`. Blocks past the last
/// sequence zero the padding rows they cover, and they and blocks past their
/// sequence's queries return.
pub fn locateQueryBlock(
    b: *Builder,
    a: anytype,
    comptime bq: i32,
    comptime head_dim: i32,
    block: Value,
    head: Value,
    q_stride: Value,
    tid: Value,
    comptime threads: i32,
) QueryBlock {
    const num_seqs = a.args.field("num_seqs");
    const total_q_tokens = a.args.field("total_q_tokens");

    const first_seq = b.local(.int, 0);
    const last_seq = b.local(.int, num_seqs);
    var search = b.openLoop(.{});
    {
        search.body(first_seq.lt(last_seq));
    }
    {
        const mid = first_seq.add(last_seq).add(1).shr(1);
        var half = b.openIfElse(a.cu_seqlens_q.load(mid).div(bq).add(mid).le(block), .{});
        {
            first_seq.assign(mid);
            half.elseBranch();
        }
        {
            last_seq.assign(mid.sub(1));
            half.close();
        }
        search.close();
    }

    var is_pad = b.openIf(first_seq.ge(num_seqs));
    {
        const total_real = a.cu_seqlens_q.load(num_seqs);
        const first_pad_block = total_real.div(bq).add(num_seqs);
        const pad_row_start = total_real.add(block.sub(first_pad_block).mul(bq));
        var has_pad = b.openIf(pad_row_start.lt(total_q_tokens));
        {
            const pad_rows = b.min(bq, total_q_tokens.sub(pad_row_start));
            const pad_base = a.out.add(pad_row_start.to(.long).mul(q_stride).add(head.to(.long).mul(head_dim)));
            attention.zeroRows(b, pad_base, pad_rows, q_stride, head_dim, tid, threads);
            has_pad.close();
        }
        b.return_();
        is_pad.close();
    }

    const seq_idx = first_seq.rvalue();
    const q_seq_start = a.cu_seqlens_q.load(seq_idx);
    const cur_q_len = a.cu_seqlens_q.load(seq_idx.add(1)).sub(q_seq_start);
    const q_block_start = q_seq_start.div(bq).add(seq_idx);
    const q_pos_start = block.sub(q_block_start).mul(bq);
    b.returnIf(q_pos_start.ge(cur_q_len));

    return .{
        .seq_idx = seq_idx,
        .q_seq_start = q_seq_start,
        .cur_q_len = cur_q_len,
        .q_pos_start = q_pos_start,
    };
}

/// paged_attention_tiled: FlashAttention-2 over 8x8 simdgroup matrices, causal
/// or bidirectional, one threadgroup per (query head, query block).
pub const PagedAttentionTiled = struct {
    pub const Cfg = struct {
        /// half or bfloat.
        dtype: Type,
        head_dim: i32,
        block_size: i32,
        /// Bidirectional when false.
        causal: bool = true,
        /// Sliding window enabled when true.
        has_window: bool = false,
        /// Reads a sink logit per query token and head, `sinks[tokens, heads]`.
        has_sinks: bool = false,
        /// Distances covered by the relative bias `rel_bias[tokens, heads, extent]`,
        /// added to the logit of the key that many positions before the query; 0 for none.
        bias_extent: i32 = 0,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "paged_attention_tiled",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "seq_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        const T = cfg.dtype;
        const a = try b.declareArgs(.{
            .out = .{ .buffer = .{ .type = T, .restrict = true } },
            .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .k_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .v_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .args = .{ .constant_struct = TiledArgs },
            .block_tables = .{ .buffer = .{ .type = .uint, .const_ = true, .restrict = true } },
            .seq_lens = .{ .buffer = .{ .type = .uint, .const_ = true, .restrict = true } },
            .cu_seqlens_q = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } },
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
            .shared_mem = .{ .threadgroup = .char },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .tgpg = .{ .threadgroups_per_grid = .uint3 },
            .tpt = .{ .thread_position_in_threadgroup = .uint3 },
            .sg_idx = .{ .simdgroup_index_in_threadgroup = .uint },
            .lane = .{ .thread_index_in_simdgroup = .uint },
        });

        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_dim) {
                inline 32, 64, 96, 128, 256, 512 => |hd| impl(b, scalar, hd, cfg, a),
                else => std.debug.panic("paged_attention_tiled: head_dim {d} unsupported", .{cfg.head_dim}),
            },
            else => std.debug.panic("paged_attention_tiled: {s} unsupported", .{cfg.dtype.name()}),
        }
    }

    fn impl(b: *Builder, comptime scalar: Scalar, comptime HEAD_SIZE: i32, cfg: Cfg, a: anytype) void {
        const tile = comptime steel.tileConfig(HEAD_SIZE).?;
        const BQ = tile.bq;
        const NUM_THREADS = tile.threads;

        const thread_idx = a.tpt.x().to(.int);
        const head_idx = a.tgp.x().to(.int);
        const q_block_global_idx = a.tgp.y().to(.int);
        const num_heads = a.tgpg.x().to(.int);
        const num_kv_heads = a.args.field("num_kv_heads");
        const kv_head_idx = head_idx.div(num_heads.div(num_kv_heads));
        const q_stride = num_heads.mul(HEAD_SIZE);

        const loc = locateQueryBlock(b, a, BQ, HEAD_SIZE, q_block_global_idx, head_idx, q_stride, thread_idx, NUM_THREADS);
        const seq_len = a.seq_lens.load(loc.seq_idx).to(.int);
        const first_token = loc.q_seq_start.add(loc.q_pos_start);
        const block_table = a.block_tables.add(loc.seq_idx.mul(a.args.field("max_num_blocks_per_seq")));
        const rows: PagedRows = .init(block_table, kv_head_idx, num_kv_heads, HEAD_SIZE, cfg.block_size);
        steel.attend(b, scalar, HEAD_SIZE, .{ .tid = thread_idx, .sg = a.sg_idx, .lane = a.lane }, a.shared_mem, .{
            .q = a.q.add(first_token.to(.long).mul(q_stride)).add(head_idx.mul(HEAD_SIZE)),
            .out = a.out.add(first_token.to(.long).mul(q_stride)).add(head_idx.mul(HEAD_SIZE)),
            .q_stride = q_stride,
            .valid_q = b.min(BQ, loc.cur_q_len.sub(loc.q_pos_start)),
            .seq_len = seq_len,
            .context_len = seq_len.sub(loc.cur_q_len),
            .q_pos_start = loc.q_pos_start,
            .scale = a.args.field("scale"),
            .causal = cfg.causal,
            .sliding_window = if (cfg.has_window) a.args.field("sliding_window") else null,
            .sinks = if (cfg.has_sinks) a.sinks else null,
            .rel_bias = if (cfg.bias_extent > 0) a.rel_bias else null,
            .bias_extent = cfg.bias_extent,
            .token_heads = .{ .first = first_token, .num_heads = num_heads, .head = head_idx },
        }, null, a.k_cache, a.v_cache, rows);
    }
};

test "the paged attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]i32{ 32, 64, 128, 256, 512 }) |head_dim| {
        for ([_][2]i32{ .{ 1, 1 }, .{ 8, 8 }, .{ 128, 8 } }) |launch| {
            allocator.free(try FaVecPaged.Kernel.emit(allocator, .{ .head_dim = head_dim, .block_size = 16, .position_stride = 2 * head_dim, .splits = launch[0], .splits_per_tg = launch[1] }));
            allocator.free(try FaVecPaged.Kernel.emit(allocator, .{ .head_dim = head_dim, .block_size = 64, .position_stride = 2 * head_dim, .splits = launch[0], .splits_per_tg = launch[1], .has_window = true, .has_sinks = true, .bias_extent = 1024 }));
        }
        for ([_]i32{ 16, 128 }) |splits| {
            allocator.free(try PagedDecodeReduce.Kernel.emit(allocator, .{ .dtype = .bfloat, .head_dim = head_dim, .splits = splits, .chunk = 32 }));
            allocator.free(try PagedDecodeReduce.Kernel.emit(allocator, .{ .dtype = .half, .head_dim = head_dim, .splits = splits, .chunk = 16, .has_window = true, .has_sinks = true }));
        }
    }
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_dim| {
            for ([_]bool{ true, false }) |causal| {
                allocator.free(try PagedAttentionTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_dim = head_dim, .block_size = 16, .causal = causal }));
                allocator.free(try PagedAttentionTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_dim = head_dim, .block_size = 12, .causal = causal, .has_window = true, .has_sinks = true, .bias_extent = 1024 }));
            }
        }
    }
}

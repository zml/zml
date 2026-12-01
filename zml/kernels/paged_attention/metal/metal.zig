const std = @import("std");

const stdx = @import("stdx");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const paged_attn = @import("paged_attn.zig");
const paged_attn_nax = @import("paged_attn_nax.zig");
const paged_decode_gqa = @import("paged_decode_gqa.zig");
const sparse_attn = @import("sparse_attn.zig");

const log = std.log.scoped(.@"zml/attention/metal");

test {
    _ = paged_attn;
    _ = paged_attn_nax;
    _ = paged_decode_gqa;
    _ = sparse_attn;
    _ = @import("sparse_attn_test.zig");
}

pub const Options = struct {
    batch_size: usize,
    max_num_pages: usize,
    max_seqlen_q: usize,
    is_prefill: bool,

    pub fn isPrefill(self: Options) bool {
        return self.is_prefill;
    }

    pub fn maxNumPages(self: Options) usize {
        return self.max_num_pages;
    }
};

pub const Parameters = struct {
    block_table: zml.Tensor,
    seq_lens: zml.Tensor,
    query_start_len: zml.Tensor,
    options_: Options,

    pub fn init(options_: Options) Parameters {
        return .{
            .block_table = .init(.{ .b = options_.batch_size, .p = options_.max_num_pages }, .i32),
            .seq_lens = .init(.{ .b = options_.batch_size }, .i32),
            .query_start_len = .init(.{ .b = options_.batch_size + 1 }, .i32),
            .options_ = options_,
        };
    }

    pub fn allocationSize(self: Parameters) usize {
        var allocation_size: usize = 0;

        allocation_size += self.block_table.byteSize();
        allocation_size += self.seq_lens.byteSize();
        allocation_size += self.query_start_len.byteSize();

        return allocation_size;
    }

    pub fn options(self: Parameters) Options {
        return self.options_;
    }
};

pub fn pagedAttention(parameters: Parameters, q: zml.Tensor, k_cache: zml.Tensor, v_cache: zml.Tensor, opts: AttentionOptions) zml.Tensor {
    const dtype = q.dtype();
    if (dtype != .bf16 and dtype != .f16) std.debug.panic("paged attention: Metal takes bf16 or f16 queries, not {t}", .{dtype});
    if (k_cache.dtype() != dtype or v_cache.dtype() != dtype) std.debug.panic("paged attention: Metal takes caches of the queries' {t}, not {t} and {t}", .{ dtype, k_cache.dtype(), v_cache.dtype() });

    const num_kv_heads = q.dim(.hkv);

    const qh = q.transpose(.{ .b, .hkv, .hg, .hd }).merge(.{ .h = .{ .hkv, .hg } });
    const kc = k_cache.transpose(.{ .page, .k_chunk, .hkv, .hd });
    const vc = v_cache.transpose(.{ .page, .k_chunk, .hkv, .hd });
    const scale = opts.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(q.dim(.hd))));
    const sinks: ?zml.Tensor = if (opts.sink) |sink| switch (sink.rank()) {
        // The kernels read a sink per token and head.
        1 => sink.convert(.f32).withTags(.{.h}).broad(.init(.{ .b = qh.dim(.b), .h = qh.dim(.h) }, .f32)),
        else => blk: {
            const s = sink.convert(.f32).transpose(.{ .b, .h });
            stdx.debug.assert(s.dim(.b) == qh.dim(.b) and s.dim(.h) == qh.dim(.h), "paged attention: sink shape {f} must match [tokens={d}, heads={d}]", .{ s.shape(), qh.dim(.b), qh.dim(.h) });
            break :blk s;
        },
    } else null;

    const out = switch (opts.mask) {
        .indices => |raw_indices| blk: {
            if (opts.rel_bias != null) @panic("paged attention: relative bias is not supported with sparse indices");
            stdx.debug.assert(
                raw_indices.rank() == 2 and raw_indices.dtype() == .i32 and raw_indices.shape().hasTags(.{ .b, .topk }),
                "paged attention: sparse indices must be an i32 tensor tagged .b, .topk, got {f}",
                .{raw_indices.shape()},
            );
            stdx.debug.assert(
                raw_indices.dim(.b) == q.dim(.b) and raw_indices.dim(.topk) > 0,
                "paged attention: sparse indices {f} must match queries {f} with topk > 0",
                .{ raw_indices.shape(), q.shape() },
            );
            stdx.debug.assert(
                q.dim(.hkv) == kc.dim(.hkv) and kc.shape().eql(vc.shape()) and q.dim(.hd) == kc.dim(.hd),
                "paged attention: sparse attention requires matching query and KV heads and head_dim",
                .{},
            );
            const indices = raw_indices.transpose(.{ .b, .topk });
            const block_table = if (parameters.block_table.shape().hasTags(.{ .b, .p }))
                parameters.block_table.transpose(.{ .b, .p })
            else
                parameters.block_table;
            break :blk sparse_attn.call(qh, kc, vc, indices, block_table, parameters.seq_lens, parameters.query_start_len, .{
                .scale = scale,
                .sinks = sinks,
            });
        },
        .standard => dispatch(qh, kc, vc, parameters.block_table, parameters.seq_lens, parameters.query_start_len, .{
            .is_causal = opts.mask.isCausal(),
            .sliding_window = if (opts.mask.slidingWindow()) |window| @intCast(window) else -1,
            .scale = scale,
            .max_seqlen_q = parameters.options_.max_seqlen_q,
            .sinks = sinks,
            .rel_bias = if (opts.rel_bias) |bias| bias.convert(.bf16).transpose(.{ .b, .h, .distance }) else null,
        }),
    };

    // [total_q_tokens, num_heads, head_dim] -> {.b, .hkv, .hg, .hd} (q's order)
    return out.splitAxis(.h, .{ .hkv = num_kv_heads, .hg = .auto }).transpose(q.shape());
}

const DispatchOptions = struct {
    is_causal: bool,
    /// Below 0 for global attention.
    sliding_window: i32,
    scale: f32,
    /// Maximum query tokens per sequence (used to pick optimal NAX BQ tile).
    max_seqlen_q: usize = 64,
    /// Optional logit softcapping (<= 0 disables).
    softcapping: f32 = 0,
    /// `[tokens, heads]` FP32 sink logits.
    sinks: ?zml.Tensor = null,
    /// `[tokens, heads, extent]` BF16 logit biases by distance from the query.
    rel_bias: ?zml.Tensor = null,
};

const DispatchCtx = struct {
    q: zml.Tensor,
    k_cache: zml.Tensor,
    v_cache: zml.Tensor,
    block_table: zml.Tensor,
    seq_lens: zml.Tensor,
    query_start_len: zml.Tensor,
    sinks: zml.Tensor,
    rel_bias: zml.Tensor,
    total_q_tokens: i32,
    num_heads: i32,
    head_dim: i32,
    block_size: i32,
    num_kv_heads: i32,
    num_seqs: i32,
    max_blocks: i32,
    bias_extent: i32,
    opts: DispatchOptions,
};

/// Launches GQA-grouped paged decode (or `fa_vec_paged` for MHA `gqa == 1`)
/// for causal single-token decode, and dual-tier Apple M5+ NAX / M1-M4 Steel
/// `paged_attn` tiled kernels for prefill / multi-token batches — all in pure
/// Zig `dsl/metal`.
///
/// `q` and the result are `[tokens, heads, head_dim]`, the caches
/// `[pages, block_size, kv_heads, head_dim]`, `block_table`
/// `[seqs, max_blocks]`, `seq_lens` `[seqs]` and `query_start_len`
/// `[seqs + 1]`, all i32.
fn dispatch(q: zml.Tensor, k_cache: zml.Tensor, v_cache: zml.Tensor, block_table: zml.Tensor, seq_lens: zml.Tensor, query_start_len: zml.Tensor, opts: DispatchOptions) zml.Tensor {
    const dtype = q.dtype();
    if (dtype != .bf16 and dtype != .f16) std.debug.panic("paged attention: Metal takes bf16 or f16 queries, not {t}", .{dtype});
    if (k_cache.dtype() != dtype or v_cache.dtype() != dtype) std.debug.panic("paged attention: Metal takes caches of the queries' {t}, not {t} and {t}", .{ dtype, k_cache.dtype(), v_cache.dtype() });

    const ctx: DispatchCtx = .{
        .q = q,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .block_table = block_table,
        .seq_lens = seq_lens,
        .query_start_len = query_start_len,
        .sinks = opts.sinks orelse zml.Tensor.zeroes(.init(.{1}, .f32)),
        .rel_bias = opts.rel_bias orelse zml.Tensor.zeroes(.init(.{1}, .bf16)),
        .total_q_tokens = @intCast(q.dim(0)),
        .num_heads = @intCast(q.dim(1)),
        .head_dim = @intCast(q.dim(2)),
        .block_size = @intCast(k_cache.dim(1)),
        .num_kv_heads = @intCast(k_cache.dim(2)),
        .num_seqs = @intCast(block_table.dim(0)),
        .max_blocks = @intCast(block_table.dim(1)),
        .bias_extent = if (opts.rel_bias) |bias| @intCast(bias.dim(.distance)) else 0,
        .opts = opts,
    };
    const group: i32 = @divExact(ctx.num_heads, ctx.num_kv_heads);

    const decode_head_dim = switch (ctx.head_dim) {
        32, 64, 128, 256, 512 => true,
        else => false,
    };
    const is_single_tok_decode = opts.is_causal and ctx.total_q_tokens == ctx.num_seqs and opts.softcapping <= 0 and decode_head_dim;

    if (is_single_tok_decode) {
        const kv_capacity = ctx.max_blocks * ctx.block_size;
        const span = if (opts.sliding_window < 0) kv_capacity else @min(kv_capacity, opts.sliding_window + 32);
        const core_count: i32 = @intCast(zml.Compiler.current().platform.coreCountPerDevice() orelse
            std.debug.panic("Metal device has no core_count attribute", .{}));

        // For GQA (group >= 2) or f16 decode, use the TG-staged GQA-grouped
        // decode kernel which reads K and V from DRAM ONCE across up to 8 query
        // heads (2x-8x KV bandwidth reduction at BS=1, 4, 16, 32!).
        if (group >= 2 or dtype == .f16) {
            return dispatchDecodeGqa(ctx, span, core_count);
        }

        // MHA (group == 1, bf16): no cross-head KV sharing to gain from TG
        // staging, so barrier-free register-direct FaVecPaged stays optimal.
        const args: paged_attn.FaVecPaged.HostArgs = .{
            .num_heads = ctx.num_heads,
            .n_kv = ctx.num_kv_heads,
            .max_blocks = ctx.max_blocks,
            .num_seqs = ctx.num_seqs,
            .scale = opts.scale,
            .sliding_window = opts.sliding_window,
        };
        const nrows = ctx.total_q_tokens * ctx.num_heads;
        const launch = vecLaunch(nrows, group, span, core_count);
        const num_tgs = @divExact(launch.splits, launch.splits_per_threadgroup);
        const cfg: paged_attn.FaVecPaged.Cfg = .{
            .head_dim = ctx.head_dim,
            .block_size = ctx.block_size,
            .position_stride = ctx.num_kv_heads * ctx.head_dim,
            .heads = launch.heads,
            .splits = launch.splits,
            .splits_per_tg = launch.splits_per_threadgroup,
            .sinks = opts.sinks != null,
            .bias_extent = ctx.bias_extent,
        };
        const dst = if (num_tgs == 1) q.shape() else zml.Shape.init(.{nrows * (ctx.head_dim * launch.splits + 2 * launch.splits)}, .f32);
        const out = paged_attn.FaVecPaged.Kernel.call(.{
            .q = q,
            .k_cache = k_cache,
            .v_cache = v_cache,
            .block_tables = block_table,
            .seq_lens = seq_lens,
            .cu_seqlens_q = query_start_len,
            .sinks = ctx.sinks,
            .rel_bias = ctx.rel_bias,
        }, .{ .dst = dst }, .{
            .cfg = cfg,
            .grid = .{ @intCast(num_tgs), @intCast(@divExact(ctx.num_heads, launch.heads)), @intCast(ctx.total_q_tokens) },
            .threadgroup = .{ 32, @intCast(launch.heads * launch.splits_per_threadgroup), 1 },
            .threadgroup_memory = paged_attn.FaVecPaged.threadgroupMemory(cfg),
            .constants = .{ .args = .of(args) },
        }).dst;
        if (num_tgs == 1) return out;

        return paged_attn.FaVecPagedReduce.Kernel.call(.{ .htmp = out, .seq_lens = seq_lens, .cu_seqlens_q = query_start_len, .sinks = ctx.sinks }, .{ .dst = q.shape() }, .{
            .cfg = .{ .splits = launch.splits, .head_dim = ctx.head_dim, .sinks = opts.sinks != null },
            .grid = .{ @intCast(nrows), @intCast(@divExact(ctx.head_dim, 4 * paged_attn.FaVecPagedReduce.simdgroups)), 1 },
            .threadgroup = .{ 32, paged_attn.FaVecPagedReduce.simdgroups, 1 },
            .constants = .{ .args = .of(args) },
        }).dst;
    }

    return dispatchTiledDualTier(ctx);
}

fn dispatchDecodeGqa(ctx: DispatchCtx, span: i32, core_count: i32) zml.Tensor {
    const group: i32 = @divExact(ctx.num_heads, ctx.num_kv_heads);
    const bk = paged_decode_gqa.PagedDecodeGqa.bk(ctx.head_dim);
    const launch = gqaDecodeLaunch(ctx.num_seqs, ctx.num_heads, group, span, bk, core_count);
    const dtype = metal.from(ctx.q.dtype());
    const has_window = ctx.opts.sliding_window >= 0;
    const has_sinks = ctx.opts.sinks != null;

    const args: paged_decode_gqa.HostArgs = .{
        .num_heads = ctx.num_heads,
        .num_kv_heads = ctx.num_kv_heads,
        .block_size = ctx.block_size,
        .max_blocks = ctx.max_blocks,
        .num_seqs = ctx.num_seqs,
        .sliding_window = ctx.opts.sliding_window,
        .bias_extent = ctx.bias_extent,
        .splits = launch.splits,
        .heads_per_tg = launch.heads,
        .scale = ctx.opts.scale,
    };
    const cfg: paged_decode_gqa.PagedDecodeGqa.Cfg = .{
        .dtype = dtype,
        .head_dim = ctx.head_dim,
        .block_size = ctx.block_size,
        .splits = launch.splits,
        .has_window = has_window,
        .has_sinks = has_sinks,
        .has_rel_bias = ctx.opts.rel_bias != null,
    };

    const nrows = ctx.total_q_tokens * ctx.num_heads;
    const dst_shape = if (launch.splits == 1)
        ctx.q.shape()
    else
        zml.Shape.init(.{nrows * (ctx.head_dim * launch.splits + 2 * launch.splits)}, .f32);

    const out = paged_decode_gqa.PagedDecodeGqa.Kernel.call(.{
        .q = ctx.q,
        .k_cache = ctx.k_cache,
        .v_cache = ctx.v_cache,
        .block_tables = ctx.block_table,
        .seq_lens = ctx.seq_lens,
        .cu_seqlens_q = ctx.query_start_len,
        .sinks = ctx.sinks,
        .rel_bias = ctx.rel_bias,
    }, .{ .dst = dst_shape }, .{
        .cfg = cfg,
        .grid = .{ @intCast(launch.splits), @intCast(@divExact(ctx.num_heads, launch.heads)), @intCast(ctx.total_q_tokens) },
        .threadgroup = .{ 32, @intCast(launch.heads), 1 },
        .threadgroup_memory = paged_decode_gqa.PagedDecodeGqa.threadgroupMemory(cfg),
        .constants = .{ .args = .of(args) },
    }).dst;

    if (launch.splits == 1) return out;

    const d4 = @divExact(ctx.head_dim, 4);
    const grid_y: u32 = @intCast(@divFloor(d4 + 7, 8));

    return paged_decode_gqa.PagedDecodeGqaReduce.Kernel.call(.{
        .htmp = out,
        .seq_lens = ctx.seq_lens,
        .cu_seqlens_q = ctx.query_start_len,
        .sinks = ctx.sinks,
    }, .{ .dst = ctx.q.shape() }, .{
        .cfg = .{
            .dtype = dtype,
            .head_dim = ctx.head_dim,
            .splits = launch.splits,
            .has_window = has_window,
            .has_sinks = has_sinks,
        },
        .grid = .{ @intCast(nrows), grid_y, 1 },
        .threadgroup = .{ 32, paged_decode_gqa.PagedDecodeGqaReduce.simdgroups, 1 },
        .constants = .{ .args = .of(args) },
    }).dst;
}

fn dispatchTiledDualTier(ctx: DispatchCtx) zml.Tensor {
    const steel_tile = paged_attn.PagedAttentionTiled.tileConfig(ctx.head_dim) orelse
        std.debug.panic("paged attention: head_dim {d} unsupported", .{ctx.head_dim});
    const dtype = metal.from(ctx.q.dtype());
    const has_window = ctx.opts.sliding_window >= 0;
    const has_sinks = ctx.opts.sinks != null;
    const has_softcap = ctx.opts.softcapping > 0;

    // M1-M4 Steel tile geometry.
    const steel_cfg: paged_attn.PagedAttentionTiled.Cfg = .{
        .dtype = dtype,
        .head_size = ctx.head_dim,
        .block_size = ctx.block_size,
        .bq = steel_tile[0],
        .tile_kv = steel_tile[1],
        .num_threads = steel_tile[2],
        .causal = ctx.opts.is_causal,
        .has_window = has_window,
        .sinks = has_sinks,
        .bias_extent = ctx.bias_extent,
        .has_softcap = has_softcap,
    };
    const steel_q_blocks: u32 = @intCast(@divFloor(ctx.total_q_tokens + steel_cfg.bq - 1, steel_cfg.bq) + ctx.num_seqs);

    // Apple M5+ NAX adaptive tile geometry.
    const nax_bq = paged_attn_nax.PagedAttnNax.selectBq(ctx.head_dim, ctx.opts.max_seqlen_q);
    const nax_cfg: paged_attn_nax.PagedAttnNax.Cfg = .{
        .dtype = dtype,
        .head_dim = ctx.head_dim,
        .bq = nax_bq,
        .block_size = ctx.block_size,
        .causal = ctx.opts.is_causal,
        .has_window = has_window,
        .has_sinks = has_sinks,
        .has_rel_bias = ctx.opts.rel_bias != null,
        .has_softcap = has_softcap,
    };
    const nax_q_blocks: u32 = @intCast(@divFloor(ctx.total_q_tokens + nax_bq - 1, nax_bq) + ctx.num_seqs);
    const nax_args: paged_attn_nax.PagedAttnNax.HostArgs = .{
        .num_heads = ctx.num_heads,
        .num_kv_heads = ctx.num_kv_heads,
        .block_size = ctx.block_size,
        .max_num_blocks_per_seq = ctx.max_blocks,
        .num_seqs = ctx.num_seqs,
        .total_q_tokens = ctx.total_q_tokens,
        .sliding_window = ctx.opts.sliding_window,
        .bias_extent = ctx.bias_extent,
        .scale = ctx.opts.scale,
        .softcapping = ctx.opts.softcapping,
    };

    const q_stride = ctx.num_heads * ctx.head_dim;
    const kv_head_stride = ctx.head_dim;
    const kv_block_stride = ctx.block_size * ctx.num_kv_heads * ctx.head_dim;

    return metal.callDual(
        paged_attn.PagedAttentionTiled.Kernel,
        paged_attn_nax.PagedAttnNax.Kernel,
        .{
            .q = ctx.q,
            .k_cache = ctx.k_cache,
            .v_cache = ctx.v_cache,
            .block_tables = ctx.block_table,
            .context_lens = ctx.seq_lens,
            .cu_seqlens_q = ctx.query_start_len,
            .sinks = ctx.sinks,
            .rel_bias = ctx.rel_bias,
        },
        .{ .out = ctx.q.shape() },
        .{
            .cfg = steel_cfg,
            .grid = .{ @intCast(ctx.num_heads), steel_q_blocks, 1 },
            .threadgroup = .{ @intCast(steel_cfg.num_threads), 1, 1 },
            .threadgroup_memory = paged_attn.PagedAttentionTiled.threadgroupMemory(steel_cfg),
            .constants = .{
                .num_kv_heads = .of(ctx.num_kv_heads),
                .scale = .of(ctx.opts.scale),
                .softcapping = .of(ctx.opts.softcapping),
                .max_num_blocks_per_seq = .of(ctx.max_blocks),
                .q_stride = .of(q_stride),
                .kv_block_stride = .of(kv_block_stride),
                .kv_head_stride = .of(kv_head_stride),
                .num_seqs = .of(ctx.num_seqs),
                .total_q_tokens = .of(ctx.total_q_tokens),
                .sliding_window = .of(ctx.opts.sliding_window),
            },
        },
        .{
            .cfg = nax_cfg,
            .grid = .{ @intCast(ctx.num_heads), nax_q_blocks, 1 },
            .threadgroup = .{ paged_attn_nax.PagedAttnNax.numThreads(ctx.head_dim, nax_bq), 1, 1 },
            .threadgroup_memory = paged_attn_nax.PagedAttnNax.threadgroupMemory(nax_cfg),
            .constants = .{ .args = .of(nax_args) },
        },
    ).out;
}

const GqaDecodeLaunch = struct {
    heads: i32,
    splits: i32,
};

/// Picks `heads` (largest divisor of `group` <= 8 so all GQA heads of a KV head
/// share ONE DRAM KV read!) and `splits` (power-of-2 <= 64 targeting ~4-6
/// threadgroups per GPU core, avoiding bloated `htmp` buffers at BS=16/32!).
fn gqaDecodeLaunch(num_seqs: i32, num_heads: i32, group: i32, span: i32, bk: i32, cores: i32) GqaDecodeLaunch {
    var heads: i32 = @min(group, 8);
    while (@rem(group, heads) != 0) heads -= 1;
    const kv_work = @max(1, num_seqs * @divExact(num_heads, heads));
    const target_tgs = 4 * cores;
    const want_raw = @divFloor(target_tgs + kv_work - 1, kv_work);
    const chunks = @max(1, @divFloor(span + bk - 1, bk));
    const cap = @min(@as(i32, 64), chunks);
    var splits: i32 = 1;
    while (splits < want_raw and splits * 2 <= cap) splits *= 2;
    return .{ .heads = heads, .splits = splits };
}

const VecLaunch = struct {
    heads: i32,
    splits: i32,
    splits_per_threadgroup: i32,
};

/// At most 256 threads, which every Apple GPU pipeline accepts. Splits past a
/// row's length exit early, so `splits` follows the core and row counts.
fn vecLaunch(rows: i32, group: i32, span: i32, cores: i32) VecLaunch {
    var heads: i32 = @min(group, 4);
    while (@rem(group, heads) != 0) heads -= 1;
    const want: i32 = if (rows <= 2 * cores) 128 else 64;
    const chunks = @divFloor(span + 31, 32);
    var splits: i32 = 1;
    while (splits * 2 <= @min(want, chunks)) splits *= 2;
    return .{ .heads = heads, .splits = splits, .splits_per_threadgroup = @min(splits, @divFloor(8, heads)) };
}

test vecLaunch {
    try std.testing.expectEqual(VecLaunch{ .heads = 4, .splits = 128, .splits_per_threadgroup = 2 }, vecLaunch(16, 4, 128000, 40));
    try std.testing.expectEqual(VecLaunch{ .heads = 2, .splits = 64, .splits_per_threadgroup = 4 }, vecLaunch(256, 2, 128000, 40));
    try std.testing.expectEqual(VecLaunch{ .heads = 4, .splits = 64, .splits_per_threadgroup = 2 }, vecLaunch(512, 4, 128000, 40));
    try std.testing.expectEqual(VecLaunch{ .heads = 3, .splits = 8, .splits_per_threadgroup = 2 }, vecLaunch(48, 6, 288, 40));
    try std.testing.expectEqual(VecLaunch{ .heads = 1, .splits = 1, .splits_per_threadgroup = 1 }, vecLaunch(8, 1, 20, 40));
}

test gqaDecodeLaunch {
    try std.testing.expectEqual(GqaDecodeLaunch{ .heads = 8, .splits = 64 }, gqaDecodeLaunch(1, 16, 8, 2048, 32, 40));
    try std.testing.expectEqual(GqaDecodeLaunch{ .heads = 8, .splits = 8 }, gqaDecodeLaunch(16, 16, 8, 2048, 32, 40));
    try std.testing.expectEqual(GqaDecodeLaunch{ .heads = 8, .splits = 4 }, gqaDecodeLaunch(32, 16, 8, 2048, 32, 40));
    try std.testing.expectEqual(GqaDecodeLaunch{ .heads = 2, .splits = 2 }, gqaDecodeLaunch(16, 16, 2, 2048, 32, 40));
    try std.testing.expectEqual(GqaDecodeLaunch{ .heads = 2, .splits = 1 }, gqaDecodeLaunch(32, 16, 2, 2048, 32, 40));
}

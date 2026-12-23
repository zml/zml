const std = @import("std");

const mlir = @import("mlir");
const stdx = @import("stdx");
const zml = @import("zml/core");
const xe = zml.kernel.xegpu;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;

const common = @import("common.zig");
const paged_attn = @import("paged_attn.zig");
const paged_decode = @import("paged_decode.zig");
const paged_prefill = @import("paged_prefill.zig");
const paged_sparse = @import("paged_sparse.zig");

test {
    _ = common;
    _ = paged_attn;
    _ = paged_decode;
    _ = paged_prefill;
    _ = paged_sparse;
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

fn deviceCoreCount() i64 {
    const platform = zml.Compiler.current().platform;
    const raw: i64 = if (platform.devices.len > 0) @intCast(platform.coreCountPerDevice() orelse 0) else 0;
    return if (raw > 0) raw else common.default_xe_cores;
}

fn isSupportedKvDtype(q_dtype: zml.DataType, kv_dtype: zml.DataType) bool {
    return kv_dtype == q_dtype or kv_dtype == .f8e4m3fn or kv_dtype == .f8e5m2;
}

pub fn pagedAttention(
    parameters: Parameters,
    q: zml.Tensor,
    k_cache: zml.Tensor,
    v_cache: zml.Tensor,
    opts: AttentionOptions,
) zml.Tensor {
    const dtype = q.dtype();
    if (dtype != .bf16 and dtype != .f16 and dtype != .f32) {
        std.debug.panic("paged attention: XeGPU takes bf16, f16, or f32 queries, not {t}", .{dtype});
    }
    if (k_cache.dtype() != v_cache.dtype() or !isSupportedKvDtype(dtype, k_cache.dtype())) {
        std.debug.panic(
            "paged attention: XeGPU takes caches of matching {t}, f8e4m3fn, or f8e5m2 dtype, not {t} and {t}",
            .{ dtype, k_cache.dtype(), v_cache.dtype() },
        );
    }
    const kv_dtype = k_cache.dtype();

    const qh = q.transpose(.{ .b, .hkv, .hg, .hd }).merge(.{ .h = .{ .hkv, .hg } });
    const kc = k_cache.transpose(.{ .page, .k_chunk, .hkv, .hd });
    const vc = v_cache.transpose(.{ .page, .k_chunk, .hkv, .hd });

    stdx.debug.assert(
        kc.shape().eql(vc.shape()) and q.dim(.hkv) == kc.dim(.hkv) and q.dim(.hd) == kc.dim(.hd),
        "paged attention: XeGPU requires matching KV cache shapes, KV heads, and head_dim (q={f}, k={f}, v={f})",
        .{ q.shape(), kc.shape(), vc.shape() },
    );
    const head_dim = qh.dim(.hd);
    stdx.debug.assert(
        head_dim >= 16 and @rem(head_dim, 16) == 0,
        "paged attention: XeGPU requires head_dim to be a positive multiple of 16, got {d}",
        .{head_dim},
    );

    const block_table = if (parameters.block_table.shape().hasTags(.{ .b, .p }))
        parameters.block_table.transpose(.{ .b, .p })
    else
        parameters.block_table;
    stdx.debug.assert(
        block_table.rank() == 2 and block_table.dtype() == .i32,
        "paged attention: block_table must be rank-2 i32, got {f}",
        .{block_table.shape()},
    );
    stdx.debug.assert(
        parameters.seq_lens.rank() == 1 and parameters.seq_lens.dtype() == .i32 and parameters.seq_lens.dim(0) == block_table.dim(0),
        "paged attention: seq_lens must be [num_seqs={d}] i32, got {f}",
        .{ block_table.dim(0), parameters.seq_lens.shape() },
    );
    stdx.debug.assert(
        parameters.query_start_len.rank() == 1 and parameters.query_start_len.dtype() == .i32 and parameters.query_start_len.dim(0) == block_table.dim(0) + 1,
        "paged attention: query_start_len must be [num_seqs+1={d}] i32, got {f}",
        .{ block_table.dim(0) + 1, parameters.query_start_len.shape() },
    );

    const scale: f32 = opts.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const sinks: zml.Tensor = if (opts.sink) |sink| switch (sink.rank()) {
        1 => blk: {
            stdx.debug.assert(
                sink.dim(0) == qh.dim(.h),
                "paged attention: 1D sink length {d} must match heads {d}",
                .{ sink.dim(0), qh.dim(.h) },
            );
            break :blk sink.convert(.f32).withTags(.{.h}).broad(.init(.{ .b = qh.dim(.b), .h = qh.dim(.h) }, .f32));
        },
        2 => blk: {
            const s = sink.convert(.f32).transpose(.{ .b, .h });
            stdx.debug.assert(
                s.dim(.b) == qh.dim(.b) and s.dim(.h) == qh.dim(.h),
                "paged attention: 2D sink shape {f} must match [tokens={d}, heads={d}]",
                .{ s.shape(), qh.dim(.b), qh.dim(.h) },
            );
            break :blk s;
        },
        else => std.debug.panic("paged attention: sink must be rank 1 or 2, got {f}", .{sink.shape()}),
    } else zml.Tensor.zeroes(.init(.{ 1, 1 }, .f32));

    const rel_bias: zml.Tensor = if (opts.rel_bias) |bias| blk: {
        const rb = bias.convert(.f32).transpose(.{ .b, .h, .distance });
        stdx.debug.assert(
            rb.dim(.b) == qh.dim(.b) and rb.dim(.h) == qh.dim(.h) and rb.dim(.distance) > 0,
            "paged attention: rel_bias shape {f} must match [tokens={d}, heads={d}, distance>0]",
            .{ rb.shape(), qh.dim(.b), qh.dim(.h) },
        );
        break :blk rb;
    } else zml.Tensor.zeroes(.init(.{ 1, 1, 1 }, .f32));

    const xe_dtype = xe.from(dtype);
    const xe_kv_dtype = xe.from(kv_dtype);
    const bias_extent: i64 = if (opts.rel_bias) |bias| bias.dim(.distance) else 0;

    const out = switch (opts.mask) {
        .indices => |raw_indices| blk: {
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
            const indices = raw_indices.transpose(.{ .b, .topk });
            break :blk dispatchSparse(.{
                .q = qh,
                .k_cache = kc,
                .v_cache = vc,
                .indices = indices,
                .block_table = block_table,
                .seq_lens = parameters.seq_lens,
                .query_start_len = parameters.query_start_len,
                .sinks = sinks,
                .rel_bias = rel_bias,
                .is_prefill = parameters.options_.is_prefill,
                .core_count = deviceCoreCount(),
                .cfg = .{
                    .dtype = xe_dtype,
                    .kv_dtype = xe_kv_dtype,
                    .total_q_tokens = qh.dim(0),
                    .num_heads = qh.dim(1),
                    .num_kv_heads = kc.dim(2),
                    .head_dim = head_dim,
                    .page_size = kc.dim(1),
                    .num_seqs = block_table.dim(0),
                    .max_blocks = block_table.dim(1),
                    .topk = indices.dim(1),
                    .scale = scale,
                    .has_sinks = opts.sink != null,
                    .bias_extent = bias_extent,
                },
            });
        },
        .standard => blk: {
            const sliding_window: i64 = if (opts.mask.slidingWindow()) |w| @intCast(w) else -1;
            break :blk dispatch(.{
                .q = qh,
                .k_cache = kc,
                .v_cache = vc,
                .block_table = block_table,
                .seq_lens = parameters.seq_lens,
                .query_start_len = parameters.query_start_len,
                .sinks = sinks,
                .rel_bias = rel_bias,
                .is_prefill = parameters.options_.is_prefill,
                .max_seqlen_q = @intCast(parameters.options_.max_seqlen_q),
                .core_count = deviceCoreCount(),
                .cfg = .{
                    .dtype = xe_dtype,
                    .kv_dtype = xe_kv_dtype,
                    .total_q_tokens = qh.dim(0),
                    .num_heads = qh.dim(1),
                    .num_kv_heads = kc.dim(2),
                    .head_dim = head_dim,
                    .page_size = kc.dim(1),
                    .num_seqs = block_table.dim(0),
                    .max_blocks = block_table.dim(1),
                    .causal = opts.mask.isCausal(),
                    .sliding_window = sliding_window,
                    .scale = scale,
                    .has_sinks = opts.sink != null,
                    .bias_extent = bias_extent,
                },
            });
        },
    };

    return out.splitAxis(.h, .{ .hkv = q.dim(.hkv), .hg = .auto }).transpose(q.shape());
}

const DispatchCtx = struct {
    q: zml.Tensor,
    k_cache: zml.Tensor,
    v_cache: zml.Tensor,
    block_table: zml.Tensor,
    seq_lens: zml.Tensor,
    query_start_len: zml.Tensor,
    sinks: zml.Tensor,
    rel_bias: zml.Tensor,
    is_prefill: bool,
    max_seqlen_q: i64,
    core_count: i64,
    cfg: paged_attn.Config,
};

const SparseDispatchCtx = struct {
    q: zml.Tensor,
    k_cache: zml.Tensor,
    v_cache: zml.Tensor,
    indices: zml.Tensor,
    block_table: zml.Tensor,
    seq_lens: zml.Tensor,
    query_start_len: zml.Tensor,
    sinks: zml.Tensor,
    rel_bias: zml.Tensor,
    is_prefill: bool,
    core_count: i64,
    cfg: paged_sparse.SparseConfig,
};

fn kvViews2d(k_cache: zml.Tensor, v_cache: zml.Tensor, kv_dtype: xe.DType, page_size: i64, num_kv_heads: i64, head_dim: i64) struct { zml.Tensor, zml.Tensor } {
    const kv_rows = k_cache.dim(0) * page_size;
    const kv_cols = num_kv_heads * head_dim;
    if (common.isFp8(kv_dtype)) {
        const k_i32 = k_cache.reshape(.{ kv_rows, @divExact(kv_cols, 4), 4 }).bitCast(.i32);
        const v_2d = v_cache.bitCast(.u8).reshape(.{ kv_rows, kv_cols });
        return .{ k_i32, v_2d };
    }
    const k_i32 = k_cache.reshape(.{ kv_rows, @divExact(kv_cols, 2), 2 }).bitCast(.i32);
    const v_2d = v_cache.reshape(.{ kv_rows, kv_cols });
    return .{ k_i32, v_2d };
}

fn kvViews4d(k_cache: zml.Tensor, v_cache: zml.Tensor, kv_dtype: xe.DType) struct { zml.Tensor, zml.Tensor } {
    if (common.isFp8(kv_dtype)) {
        return .{ k_cache.bitCast(.u8), v_cache.bitCast(.u8) };
    }
    return .{ k_cache, v_cache };
}

fn dispatchSparse(ctx: SparseDispatchCtx) zml.Tensor {
    const cfg = ctx.cfg;
    const group = @divExact(cfg.num_heads, cfg.num_kv_heads);
    const k_arg, const v_arg = kvViews4d(ctx.k_cache, ctx.v_cache, cfg.kv_dtype);

    if (paged_sparse.isDpasEligible(cfg.dtype, cfg.head_dim)) {
        const hg_tiles = @divTrunc(group + paged_sparse.rows_per_tile - 1, paged_sparse.rows_per_tile);
        const plan = paged_sparse.chooseSparsePlan(
            cfg.total_q_tokens,
            cfg.num_kv_heads,
            group,
            cfg.head_dim,
            cfg.topk,
            ctx.is_prefill,
            ctx.core_count,
        );

        var sp_cfg = cfg;
        sp_cfg.grid_splits = plan.grid_splits;
        sp_cfg.n_k_sgs = plan.n_k_sgs;
        sp_cfg.n_d_sgs = plan.n_d_sgs;

        const block_threads: i32 = @intCast(16 * plan.n_k_sgs * plan.n_d_sgs);

        if (plan.grid_splits == 1) {
            return paged_sparse.PagedSparseDpasDirect.Kernel.call(.{
                .q = ctx.q,
                .k_cache = k_arg,
                .v_cache = v_arg,
                .indices = ctx.indices,
                .block_table = ctx.block_table,
                .seq_lens = ctx.seq_lens,
                .query_start_len = ctx.query_start_len,
                .sinks = ctx.sinks,
                .rel_bias = ctx.rel_bias,
            }, .{ .out = ctx.q.shape() }, .{
                .cfg = sp_cfg,
                .grid = .{
                    @intCast(cfg.num_kv_heads * hg_tiles),
                    @intCast(cfg.total_q_tokens),
                    1,
                },
                .block = .{ block_threads, 1, 1 },
                .subgroup_size = 16,
            }).out;
        }

        const partials = paged_sparse.PagedSparseDpasSplitK.Kernel.call(.{
            .q = ctx.q,
            .k_cache = k_arg,
            .v_cache = v_arg,
            .indices = ctx.indices,
            .block_table = ctx.block_table,
            .seq_lens = ctx.seq_lens,
            .query_start_len = ctx.query_start_len,
            .rel_bias = ctx.rel_bias,
        }, .{
            .segm_o = .init(.{ cfg.total_q_tokens, cfg.num_heads, plan.grid_splits, cfg.head_dim }, .f32),
            .segm_m = .init(.{ cfg.total_q_tokens, cfg.num_heads, plan.grid_splits }, .f32),
            .segm_l = .init(.{ cfg.total_q_tokens, cfg.num_heads, plan.grid_splits }, .f32),
        }, .{
            .cfg = sp_cfg,
            .grid = .{
                @intCast(cfg.num_kv_heads * hg_tiles),
                @intCast(cfg.total_q_tokens),
                @intCast(plan.grid_splits),
            },
            .block = .{ block_threads, 1, 1 },
            .subgroup_size = 16,
        });

        return paged_decode.PagedDecodeReduce.Kernel.call(.{
            .segm_o = partials.segm_o,
            .segm_m = partials.segm_m,
            .segm_l = partials.segm_l,
            .sinks = ctx.sinks,
            .query_start_len = ctx.query_start_len,
        }, .{ .out = ctx.q.shape() }, .{
            .cfg = .{
                .dtype = cfg.dtype,
                .total_q_tokens = cfg.total_q_tokens,
                .num_heads = cfg.num_heads,
                .head_dim = cfg.head_dim,
                .num_splits = plan.grid_splits,
                .n_d_sgs = plan.n_d_sgs,
                .has_sinks = cfg.has_sinks,
                .num_seqs = cfg.num_seqs,
            },
            .grid = .{
                @intCast(cfg.num_heads),
                @intCast(cfg.total_q_tokens),
                @intCast(plan.n_d_sgs),
            },
            .block = .{ 16, 1, 1 },
            .subgroup_size = 16,
        }).out;
    }

    var sg_cfg = cfg;
    const heads_per_wg = paged_sparse.PagedSparseSg16.headsPerWg(group);
    sg_cfg.heads_per_wg = heads_per_wg;
    const hg_blks = @divExact(group, heads_per_wg);
    return paged_sparse.PagedSparseSg16.Kernel.call(.{
        .q = ctx.q,
        .k_cache = k_arg,
        .v_cache = v_arg,
        .indices = ctx.indices,
        .block_table = ctx.block_table,
        .seq_lens = ctx.seq_lens,
        .query_start_len = ctx.query_start_len,
        .sinks = ctx.sinks,
        .rel_bias = ctx.rel_bias,
    }, .{ .out = ctx.q.shape() }, .{
        .cfg = sg_cfg,
        .grid = .{
            @intCast(cfg.total_q_tokens),
            @intCast(cfg.num_kv_heads * hg_blks),
            1,
        },
        .block = .{ @intCast(16 * heads_per_wg), 1, 1 },
        .subgroup_size = 16,
    }).out;
}

fn dispatchPrefill(ctx: DispatchCtx) zml.Tensor {
    const cfg = ctx.cfg;
    const plan = paged_prefill.choosePlan(
        cfg.total_q_tokens,
        cfg.num_seqs,
        cfg.num_heads,
        cfg.num_kv_heads,
        cfg.head_dim,
        ctx.max_seqlen_q,
    );

    const k_i32, const v_2d = kvViews2d(ctx.k_cache, ctx.v_cache, cfg.kv_dtype, cfg.page_size, cfg.num_kv_heads, cfg.head_dim);

    return paged_prefill.PagedPrefillDpas.Kernel.call(.{
        .q = ctx.q,
        .k_i32 = k_i32,
        .v_2d = v_2d,
        .block_table = ctx.block_table,
        .seq_lens = ctx.seq_lens,
        .query_start_len = ctx.query_start_len,
        .sinks = ctx.sinks,
        .rel_bias = ctx.rel_bias,
    }, .{ .out = ctx.q.shape() }, .{
        .cfg = .{
            .dtype = cfg.dtype,
            .kv_dtype = cfg.kv_dtype,
            .total_q_tokens = cfg.total_q_tokens,
            .num_heads = cfg.num_heads,
            .num_kv_heads = cfg.num_kv_heads,
            .head_dim = cfg.head_dim,
            .page_size = cfg.page_size,
            .num_seqs = cfg.num_seqs,
            .max_blocks = cfg.max_blocks,
            .causal = cfg.causal,
            .sliding_window = cfg.sliding_window,
            .scale = cfg.scale,
            .has_sinks = cfg.has_sinks,
            .bias_extent = cfg.bias_extent,
            .n_m_sgs = plan.n_m_sgs,
            .n_d_sgs = plan.n_d_sgs,
            .grid_q_blocks = plan.grid_q_blocks,
        },
        .grid = .{
            @intCast(cfg.num_kv_heads),
            @intCast(plan.grid_q_blocks),
            1,
        },
        .block = .{ @intCast(16 * plan.n_m_sgs * plan.n_d_sgs), 1, 1 },
        .subgroup_size = 16,
    }).out;
}

fn dispatchDecode(ctx: DispatchCtx) zml.Tensor {
    const cfg = ctx.cfg;
    const group = @divExact(cfg.num_heads, cfg.num_kv_heads);
    const hg_tiles = @divTrunc(group + paged_decode.rows_per_tile - 1, paged_decode.rows_per_tile);
    const plan = paged_decode.chooseSplitPlan(
        cfg.total_q_tokens,
        cfg.num_kv_heads,
        group,
        cfg.head_dim,
        cfg.max_blocks,
        cfg.page_size,
        ctx.core_count,
    );

    const k_i32, const v_2d = kvViews2d(ctx.k_cache, ctx.v_cache, cfg.kv_dtype, cfg.page_size, cfg.num_kv_heads, cfg.head_dim);

    const dec_cfg: paged_decode.DecodeConfig = .{
        .dtype = cfg.dtype,
        .kv_dtype = cfg.kv_dtype,
        .total_q_tokens = cfg.total_q_tokens,
        .num_heads = cfg.num_heads,
        .num_kv_heads = cfg.num_kv_heads,
        .head_dim = cfg.head_dim,
        .page_size = cfg.page_size,
        .num_seqs = cfg.num_seqs,
        .max_blocks = cfg.max_blocks,
        .causal = cfg.causal,
        .sliding_window = cfg.sliding_window,
        .scale = cfg.scale,
        .has_sinks = cfg.has_sinks,
        .bias_extent = cfg.bias_extent,
        .grid_splits = plan.grid_splits,
        .n_k_sgs = plan.n_k_sgs,
        .n_d_sgs = plan.n_d_sgs,
    };

    const block_threads: i32 = @intCast(16 * plan.n_k_sgs * plan.n_d_sgs);

    if (plan.grid_splits == 1) {
        return paged_decode.PagedDecodeDirect.Kernel.call(.{
            .q = ctx.q,
            .k_i32 = k_i32,
            .v_2d = v_2d,
            .block_table = ctx.block_table,
            .seq_lens = ctx.seq_lens,
            .query_start_len = ctx.query_start_len,
            .sinks = ctx.sinks,
            .rel_bias = ctx.rel_bias,
        }, .{ .out = ctx.q.shape() }, .{
            .cfg = dec_cfg,
            .grid = .{
                @intCast(cfg.num_kv_heads * hg_tiles),
                @intCast(cfg.total_q_tokens),
                1,
            },
            .block = .{ block_threads, 1, 1 },
            .subgroup_size = 16,
        }).out;
    }

    const partials = paged_decode.PagedDecodeSplitK.Kernel.call(.{
        .q = ctx.q,
        .k_i32 = k_i32,
        .v_2d = v_2d,
        .block_table = ctx.block_table,
        .seq_lens = ctx.seq_lens,
        .query_start_len = ctx.query_start_len,
        .rel_bias = ctx.rel_bias,
    }, .{
        .segm_o = .init(.{ cfg.total_q_tokens, cfg.num_heads, plan.grid_splits, cfg.head_dim }, .f32),
        .segm_m = .init(.{ cfg.total_q_tokens, cfg.num_heads, plan.grid_splits }, .f32),
        .segm_l = .init(.{ cfg.total_q_tokens, cfg.num_heads, plan.grid_splits }, .f32),
    }, .{
        .cfg = dec_cfg,
        .grid = .{
            @intCast(cfg.num_kv_heads * hg_tiles),
            @intCast(cfg.total_q_tokens),
            @intCast(plan.grid_splits),
        },
        .block = .{ block_threads, 1, 1 },
        .subgroup_size = 16,
    });

    return paged_decode.PagedDecodeReduce.Kernel.call(.{
        .segm_o = partials.segm_o,
        .segm_m = partials.segm_m,
        .segm_l = partials.segm_l,
        .sinks = ctx.sinks,
        .query_start_len = ctx.query_start_len,
    }, .{ .out = ctx.q.shape() }, .{
        .cfg = .{
            .dtype = cfg.dtype,
            .total_q_tokens = cfg.total_q_tokens,
            .num_heads = cfg.num_heads,
            .head_dim = cfg.head_dim,
            .num_splits = plan.grid_splits,
            .n_d_sgs = plan.n_d_sgs,
            .has_sinks = cfg.has_sinks,
            .num_seqs = cfg.num_seqs,
        },
        .grid = .{
            @intCast(cfg.num_heads),
            @intCast(cfg.total_q_tokens),
            @intCast(plan.n_d_sgs),
        },
        .block = .{ 16, 1, 1 },
        .subgroup_size = 16,
    }).out;
}

fn dispatch(ctx: DispatchCtx) zml.Tensor {
    const kv_rows = ctx.k_cache.dim(0) * ctx.cfg.page_size;
    if (!ctx.is_prefill and paged_decode.isEligible(ctx.cfg.dtype, ctx.cfg.kv_dtype, ctx.cfg.num_kv_heads, ctx.cfg.head_dim, ctx.cfg.page_size, kv_rows)) {
        return dispatchDecode(ctx);
    }
    if (ctx.is_prefill and paged_prefill.isEligible(ctx.cfg.dtype, ctx.cfg.kv_dtype, ctx.cfg.num_heads, ctx.cfg.num_kv_heads, ctx.cfg.head_dim, ctx.cfg.page_size, kv_rows)) {
        return dispatchPrefill(ctx);
    }
    const k_arg, const v_arg = kvViews4d(ctx.k_cache, ctx.v_cache, ctx.cfg.kv_dtype);
    const group = @divExact(ctx.cfg.num_heads, ctx.cfg.num_kv_heads);
    if (paged_attn.PagedAttnDpas.isEligible(ctx.cfg.dtype, ctx.cfg.head_dim, group)) {
        const hg_tiles = @divTrunc(group + paged_attn.PagedAttnDpas.rows_per_tile - 1, paged_attn.PagedAttnDpas.rows_per_tile);
        return paged_attn.PagedAttnDpas.Kernel.call(.{
            .q = ctx.q,
            .k_cache = k_arg,
            .v_cache = v_arg,
            .block_table = ctx.block_table,
            .seq_lens = ctx.seq_lens,
            .query_start_len = ctx.query_start_len,
            .sinks = ctx.sinks,
            .rel_bias = ctx.rel_bias,
        }, .{ .out = ctx.q.shape() }, .{
            .cfg = ctx.cfg,
            .grid = .{
                @intCast(ctx.cfg.total_q_tokens),
                @intCast(ctx.cfg.num_kv_heads * hg_tiles),
                1,
            },
            .block = .{ 16, 1, 1 },
            .subgroup_size = 16,
        }).out;
    }

    var cfg = ctx.cfg;
    const heads_per_wg = paged_attn.PagedAttnSg16.headsPerWg(group);
    cfg.heads_per_wg = heads_per_wg;
    const hg_blks = @divExact(group, heads_per_wg);
    return paged_attn.PagedAttnSg16.Kernel.call(.{
        .q = ctx.q,
        .k_cache = k_arg,
        .v_cache = v_arg,
        .block_table = ctx.block_table,
        .seq_lens = ctx.seq_lens,
        .query_start_len = ctx.query_start_len,
        .sinks = ctx.sinks,
        .rel_bias = ctx.rel_bias,
    }, .{ .out = ctx.q.shape() }, .{
        .cfg = cfg,
        .grid = .{
            @intCast(cfg.total_q_tokens),
            @intCast(cfg.num_kv_heads * hg_blks),
            1,
        },
        .block = .{ @intCast(16 * heads_per_wg), 1, 1 },
        .subgroup_size = 16,
    }).out;
}

test "pagedAttention traces sparse indices and FP8 KV across all XeGPU dispatch paths on CPU" {
    const platform = zml.testing.env();

    var comp = zml.Compiler.init(std.testing.allocator, std.testing.io, platform, .{});
    defer comp.deinit();
    comp.activate();
    defer comp.deactivate();

    const block = mlir.Block.init(&.{}, &.{});
    const scope = comp.pushBlock(block);
    defer scope.pop();

    const TraceCase = struct {
        total_q: i64,
        batch: usize,
        hkv: i64,
        hg: i64,
        hd: i64,
        page_size: i64 = 16,
        num_pages: i64 = 64,
        max_blocks: usize = 32,
        is_prefill: bool = false,
        max_seqlen_q: usize = 1,
        q_dt: zml.DataType = .bf16,
        kv_dt: zml.DataType = .bf16,
        topk: ?i64 = null,
        sink_rank: u8 = 0,
        bias_extent: i64 = 0,
    };

    const cases = [_]TraceCase{
        // Sparse .mask = .indices: Qwen4 prefill, Qwen4 decode Split-K + FP8 KV, Mistral5 wide-head + FP8 KV, f32 Sg16 fallback.
        .{ .total_q = 64, .batch = 2, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = true, .max_seqlen_q = 32, .q_dt = .bf16, .kv_dt = .bf16, .topk = 2048, .sink_rank = 1, .bias_extent = 16 },
        .{ .total_q = 2, .batch = 2, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .topk = 2048, .sink_rank = 2 },
        .{ .total_q = 1, .batch = 1, .hkv = 1, .hg = 16, .hd = 512, .page_size = 32, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e5m2, .topk = 2048, .sink_rank = 1 },
        .{ .total_q = 4, .batch = 2, .hkv = 2, .hg = 4, .hd = 160, .is_prefill = false, .q_dt = .f32, .kv_dt = .f8e4m3fn, .topk = 65, .sink_rank = 1, .bias_extent = 8 },
        // Standard .mask = .standard with FP8 KV: decode (even & odd d_blocks), prefill (hd=128 & 256), fallbacks (page_size=12, f32).
        .{ .total_q = 4, .batch = 4, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .sink_rank = 1 },
        .{ .total_q = 2, .batch = 2, .hkv = 2, .hg = 4, .hd = 48, .max_blocks = 64, .is_prefill = false, .q_dt = .f16, .kv_dt = .f8e5m2 },
        .{ .total_q = 128, .batch = 2, .hkv = 2, .hg = 8, .hd = 128, .is_prefill = true, .max_seqlen_q = 64, .q_dt = .bf16, .kv_dt = .f8e4m3fn, .sink_rank = 1 },
        .{ .total_q = 64, .batch = 2, .hkv = 2, .hg = 4, .hd = 256, .is_prefill = true, .max_seqlen_q = 32, .q_dt = .f16, .kv_dt = .f8e5m2 },
        .{ .total_q = 4, .batch = 2, .hkv = 2, .hg = 8, .hd = 64, .page_size = 12, .is_prefill = false, .q_dt = .bf16, .kv_dt = .f8e4m3fn },
        .{ .total_q = 4, .batch = 2, .hkv = 2, .hg = 4, .hd = 128, .is_prefill = false, .q_dt = .f32, .kv_dt = .f8e5m2, .bias_extent = 16 },
    };

    for (cases) |c| {
        const q = zml.Tensor.zeroes(.init(.{ .b = c.total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.q_dt));
        const kc = zml.Tensor.zeroes(.init(.{ .page = c.num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.kv_dt));
        const vc = zml.Tensor.zeroes(.init(.{ .page = c.num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.kv_dt));
        const params: Parameters = .{
            .block_table = zml.Tensor.zeroes(.init(.{ .b = @as(i64, @intCast(c.batch)), .p = @as(i64, @intCast(c.max_blocks)) }, .i32)),
            .seq_lens = zml.Tensor.zeroes(.init(.{ .b = @as(i64, @intCast(c.batch)) }, .i32)),
            .query_start_len = zml.Tensor.zeroes(.init(.{ .b = @as(i64, @intCast(c.batch + 1)) }, .i32)),
            .options_ = .{
                .batch_size = c.batch,
                .max_num_pages = c.max_blocks,
                .max_seqlen_q = c.max_seqlen_q,
                .is_prefill = c.is_prefill,
            },
        };
        const sink: ?zml.Tensor = switch (c.sink_rank) {
            0 => null,
            1 => zml.Tensor.zeroes(.init(.{ .h = c.hkv * c.hg }, .f32)),
            2 => zml.Tensor.zeroes(.init(.{ .b = c.total_q, .h = c.hkv * c.hg }, .f32)),
            else => unreachable,
        };
        const rel_bias: ?zml.Tensor = if (c.bias_extent > 0)
            zml.Tensor.zeroes(.init(.{ .b = c.total_q, .h = c.hkv * c.hg, .distance = c.bias_extent }, .f32))
        else
            null;
        const opts: AttentionOptions = .{
            .mask = if (c.topk) |tk|
                .{ .indices = zml.Tensor.zeroes(.init(.{ .b = c.total_q, .topk = tk }, .i32)) }
            else
                .{ .standard = .{ .causal = true } },
            .sink = sink,
            .rel_bias = rel_bias,
        };

        const out = pagedAttention(params, q, kc, vc, opts);
        try zml.testing.expectEqualShapes(q.shape(), out.shape());
        try std.testing.expect(out.value().owner().?.verify());
    }
}

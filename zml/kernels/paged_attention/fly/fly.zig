//! FlyDSL Paged Attention backend for ROCm (`gfx1201` RDNA4 & `gfx942` CDNA3).
//!
//! Executes sparse paged attention (`opts.mask == .indices`) natively via FlyDSL
//! (`fly_sparse_attention_2d`, `fly_sparse_attention_3d`, `fly_sparse_attention_reduce`),
//! and delegates dense causal attention (`opts.mask == .standard`) to Triton so
//! non-sparse models continue working seamlessly.
const std = @import("std");

const stdx = @import("stdx");
const zml = @import("zml/core");
const fly_k = zml.kernel.fly;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const triton = @import("zml/kernels/paged_attention/triton");

pub const sparse = @import("sparse_unified_attention.zig");

pub fn isAvailable(platform: *const zml.Platform) bool {
    const cap = zml.platform.rocm.computeCapability(platform);
    return platform.target == .rocm and (cap == .gfx1201 or cap == .gfx942);
}

const SparseConfig = struct {
    tile_size: usize,
    num_segments: usize,
};

fn selectSparseConfig(count: usize, batch_size: usize, num_kv_heads: usize, cu_count: usize, all_decode: bool, is_wmma: bool) SparseConfig {
    std.debug.assert(count > 0 and batch_size > 0 and num_kv_heads > 0);
    if (!all_decode) return .{ .tile_size = if (is_wmma) 32 else 16, .num_segments = 1 };

    const target_num_prgms = cu_count * 2;
    const occupancy_splits = std.math.ceilPowerOfTwoAssert(usize, std.math.divCeil(usize, target_num_prgms, batch_size * num_kv_heads) catch unreachable);
    const tile: usize = if (is_wmma) 32 else 16;
    const tile_splits = std.math.ceilPowerOfTwoAssert(usize, std.math.divCeil(usize, count, tile) catch unreachable);
    return .{
        .tile_size = tile,
        .num_segments = @min(tile_splits, @min(@as(usize, 128), @max(@as(usize, 8), occupancy_splits))),
    };
}

fn useWmmaRdna4(q: zml.Tensor) bool {
    return fly_k.isRdna4(zml.Compiler.current().platform) and
        q.dtype() == .bf16 and
        q.dim(.hg) <= 16 and
        (q.dim(.hd) == 128 or q.dim(.hd) == 256);
}

pub const paged = struct {
    pub const Options = triton.paged.Options;
    pub const Parameters = triton.paged.Parameters;

    pub fn pagedAttention(parameters: Parameters, q: zml.Tensor, k_cache: zml.Tensor, v_cache: zml.Tensor, opts: AttentionOptions) zml.Tensor {
        if (opts.mask == .indices) {
            stdx.debug.assert(
                opts.rel_bias == null and (opts.sink == null or opts.sink.?.rank() == 1),
                "Fly sparse paged attention takes neither per-token sinks nor relative biases",
                .{},
            );
            return pagedSparseAttention(parameters, q, k_cache, v_cache, opts);
        }
        return triton.paged.pagedAttention(parameters, q, k_cache, v_cache, opts);
    }

    pub fn pagedSparseAttention(parameters: Parameters, q: zml.Tensor, k_cache: zml.Tensor, v_cache: zml.Tensor, opts: AttentionOptions) zml.Tensor {
        stdx.debug.assert(opts.mask == .indices, "Expected indices mask but got {}", .{opts.mask});
        const indices = opts.mask.indices;
        stdx.debug.assert(indices.rank() == 2 and indices.dtype() == .i32, "Sparse indices must be i32 [b, topk], got {f}", .{indices.shape()});
        stdx.debug.assert(indices.dim(.b) == q.dim(.b) and indices.dim(.topk) > 0, "Sparse indices {f} must match queries {f}", .{ indices.shape(), q.shape() });
        stdx.debug.assert(q.dtype() == k_cache.dtype() and q.dtype() == v_cache.dtype(), "Sparse attention requires matching Q/KV dtypes", .{});

        const platform = zml.Compiler.current().platform;
        const cu_count = platform.coreCountPerDevice() orelse 64;
        const tuning = selectSparseConfig(
            @intCast(indices.dim(.topk)),
            @intCast(parameters.block_table.dim(.b)),
            @intCast(q.dim(.hkv)),
            cu_count,
            !parameters.options_.is_prefill,
            useWmmaRdna4(q),
        );

        return if (tuning.num_segments == 1)
            pagedSparseAttention2d(parameters, q, k_cache, v_cache, opts, tuning)
        else
            pagedSparseAttention3d(parameters, q, k_cache, v_cache, opts, tuning);
    }

    fn buildConfig(parameters: Parameters, q: zml.Tensor, k_cache: zml.Tensor, v_cache: zml.Tensor, opts: AttentionOptions, tuning: SparseConfig) sparse.SparseAttentionConfig {
        const indices = opts.mask.indices;
        const group = q.dim(.hg);
        const num_kv_heads = q.dim(.hkv);
        const all_decode = !parameters.options_.is_prefill;
        const q_shape = q.shape().mergeAxes(.{ .h = .{ .hkv, .hg } });

        const qs = q_shape.computeElementStrides().constSlice();
        const ks = k_cache.shape().computeElementStrides().constSlice();
        const vs = v_cache.shape().computeElementStrides().constSlice();
        const is = indices.shape().computeElementStrides().constSlice();
        const ts = parameters.block_table.shape().computeElementStrides().constSlice();

        const platform = zml.Compiler.current().platform;
        const head_size_padded: i64 = @intCast(std.math.ceilPowerOfTwoAssert(u64, @intCast(@max(16, q.dim(.hd)))));
        const wave_size: i32 = fly_k.waveSize(platform);
        const wmma_rdna4 = useWmmaRdna4(q);
        const waves_per_cta: i64 = if (wmma_rdna4) 4 else @min(@as(i64, 8), @max(@as(i64, 4), group));

        return .{
            .dtype = fly_k.from(q.dtype()),
            .num_seqs = @intCast(parameters.block_table.dim(.b)),
            .num_query_heads = num_kv_heads * group,
            .num_queries_per_kv = group,
            .head_size = q.dim(.hd),
            .head_size_padded = head_size_padded,
            .block_size = k_cache.dim(.k_chunk),
            .tile_size = @intCast(tuning.tile_size),
            .indices_count = indices.dim(.topk),
            .num_segments = @intCast(tuning.num_segments),
            .decode_sequence_grid = all_decode and parameters.options_.max_seqlen_q == 1,
            .use_sinks = opts.sink != null,
            .scale = opts.scale orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(q.dim(.hd))))),
            .block_table_stride = ts[parameters.block_table.axis(.b)],
            .query_strides = .{ qs[q_shape.axis(.b)], qs[q_shape.axis(.h)], qs[q_shape.axis(.hd)] },
            .key_strides = .{ ks[k_cache.axis(.page)], ks[k_cache.axis(.k_chunk)], ks[k_cache.axis(.hkv)], ks[k_cache.axis(.hd)] },
            .value_strides = .{ vs[v_cache.axis(.page)], vs[v_cache.axis(.k_chunk)], vs[v_cache.axis(.hkv)], vs[v_cache.axis(.hd)] },
            .indices_strides = .{ is[indices.axis(.b)], is[indices.axis(.topk)] },
            .waves_per_cta = waves_per_cta,
            .wave_size = wave_size,
            .use_fdot2 = fly_k.hasDot2Bf16(platform),
            .use_wmma_rdna4 = wmma_rdna4,
        };
    }

    pub fn pagedSparseAttention2d(parameters: Parameters, q: zml.Tensor, k_cache: zml.Tensor, v_cache: zml.Tensor, opts: AttentionOptions, tuning: SparseConfig) zml.Tensor {
        std.debug.assert(tuning.num_segments == 1);
        const cfg = buildConfig(parameters, q, k_cache, v_cache, opts, tuning);
        const dummy_sink = zml.Tensor.scalar(0.0, .f32).reshape(.{1});
        const grid: [3]i32 = .{
            if (cfg.decode_sequence_grid) cfg.num_seqs else @intCast(q.dim(.b)),
            @intCast(q.dim(.hkv)),
            1,
        };
        return sparse.KernelSparseAttention2dPtr.Kernel.call(
            .{
                .query_ptr = q,
                .key_ptr = k_cache,
                .value_ptr = v_cache,
                .indices_ptr = opts.mask.indices,
                .block_tables_ptr = parameters.block_table,
                .seq_lens_ptr = parameters.seq_lens,
                .query_start_len_ptr = parameters.query_start_len,
                .sink_ptr = if (opts.sink) |sink| sink.convert(.f32) else dummy_sink,
            },
            .{ .output = q.shape() },
            .{
                .cfg = cfg,
                .grid = grid,
                .threads = @intCast(cfg.waves_per_cta * cfg.wave_size),
            },
        ).output;
    }

    pub fn pagedSparseAttention3d(parameters: Parameters, q: zml.Tensor, k_cache: zml.Tensor, v_cache: zml.Tensor, opts: AttentionOptions, tuning: SparseConfig) zml.Tensor {
        std.debug.assert(tuning.num_segments > 1);
        var cfg = buildConfig(parameters, q, k_cache, v_cache, opts, tuning);
        const partition = sparse.SparseSegments.init(cfg.indices_count, cfg.num_segments, cfg.tile_size);
        // Compact partial buffers to the exact launched segment count (halves L2 footprint!).
        cfg.num_segments = partition.launched;
        const dummy_sink = zml.Tensor.scalar(0.0, .f32).reshape(.{1});
        const grid: [3]i32 = .{
            if (cfg.decode_sequence_grid) cfg.num_seqs else @intCast(q.dim(.b)),
            @intCast(q.dim(.hkv)),
            @intCast(partition.launched),
        };
        const stats_shape = zml.Shape.init(.{ q.dim(.b), cfg.num_segments, cfg.num_query_heads }, .f32);
        const partials = sparse.KernelSparseAttention3dPtr.Kernel.call(
            .{
                .query_ptr = q,
                .key_ptr = k_cache,
                .value_ptr = v_cache,
                .indices_ptr = opts.mask.indices,
                .block_tables_ptr = parameters.block_table,
                .seq_lens_ptr = parameters.seq_lens,
                .query_start_len_ptr = parameters.query_start_len,
                .sink_ptr = if (opts.sink) |sink| sink.convert(.f32) else dummy_sink,
            },
            .{
                .output = .init(.{ q.dim(.b), cfg.num_query_heads, cfg.num_segments, cfg.head_size_padded }, .f32),
                .segm_max = stats_shape,
                .segm_expsum = stats_shape,
            },
            .{
                .cfg = cfg,
                .grid = grid,
                .threads = @intCast(cfg.waves_per_cta * cfg.wave_size),
            },
        );

        const wave_sz_i64: i64 = cfg.wave_size;
        const fast_reduce_wide = cfg.query_strides[2] == 1 and @rem(cfg.head_size, wave_sz_i64) == 0 and partition.launched >= 8 and q.dim(.b) <= 4;
        const fast_reduce_vec4 = !fast_reduce_wide and cfg.query_strides[2] == 1 and @rem(cfg.head_size, wave_sz_i64 * 4) == 0;
        const reduce_dim_blocks: i64 = if (fast_reduce_wide)
            @divExact(cfg.head_size, wave_sz_i64)
        else if (fast_reduce_vec4)
            @divExact(cfg.head_size, wave_sz_i64 * 4)
        else
            1;
        const reduce_waves: i64 = if (fast_reduce_wide)
            (if (partition.launched >= 32) @as(i64, 8) else @as(i64, 4))
        else if (fast_reduce_vec4 and partition.launched >= 8)
            4
        else
            1;

        return sparse.SparseReducePtr.Kernel.call(
            .{
                .segm_output_ptr = partials.output,
                .segm_max_ptr = partials.segm_max,
                .segm_expsum_ptr = partials.segm_expsum,
                .query_start_len_ptr = parameters.query_start_len,
            },
            .{ .output = q.shape() },
            .{
                .cfg = .{
                    .dtype = cfg.dtype,
                    .num_seqs = cfg.num_seqs,
                    .num_query_heads = cfg.num_query_heads,
                    .head_size = cfg.head_size,
                    .head_size_padded = cfg.head_size_padded,
                    .num_segments = cfg.num_segments,
                    .launched_segments = partition.launched,
                    .output_strides = cfg.query_strides,
                    .wave_size = cfg.wave_size,
                    .waves_per_cta = reduce_waves,
                    .dim_blocks = reduce_dim_blocks,
                },
                .grid = .{ @intCast(q.dim(.b)), @intCast(cfg.num_query_heads), @intCast(reduce_dim_blocks) },
                .threads = @intCast(reduce_waves * cfg.wave_size),
            },
        ).output;
    }
};

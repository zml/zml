const std = @import("std");

const mlir = @import("mlir");
const ragged_paged = @import("platforms/tpu/ragged_paged");
const stdx = @import("stdx");

const zml = @import("zml/core");
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
const ragged_attention = @import("ragged_attention.zig");
const sparse_attention = @import("sparse_attention.zig");

const log = std.log.scoped(.tpu_attention);

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(ragged_attention);
    std.testing.refAllDecls(sparse_attention);
}

pub const mosaic_tpu = struct {
    const PreparedInputs = struct {
        q: zml.Tensor,
        kv_pages: zml.Tensor,
        seq_lens: zml.Tensor,
        block_table: zml.Tensor,
        query_start_len: zml.Tensor,
        num_seqs: zml.Tensor,
    };

    pub fn alignedKernelHeadDim(head_dim: usize) usize {
        stdx.debug.assert(head_dim > 0, "mosaic_tpu ragged paged attention head_dim must be non-zero", .{});
        const alignment: usize = 128;
        return (std.math.divCeil(usize, head_dim, alignment) catch unreachable) * alignment;
    }

    pub const Options = struct {
        is_prefill: bool,
        batch_size: usize,
        max_num_pages: usize,
        max_seqlen_k: usize,
        max_token_count: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        pages_per_compute_block: usize = 1,

        pub fn isPrefill(self: Options) bool {
            return self.is_prefill;
        }

        pub fn maxNumPages(self: Options) usize {
            return self.max_num_pages;
        }
    };

    pub const Parameters = struct {
        opts: Options,
        block_table: zml.Tensor,
        seq_lens: zml.Tensor,
        query_start_len: zml.Tensor,

        pub fn init(opts: Options) Parameters {
            return .{
                .opts = opts,
                .block_table = zml.Tensor.init(.{ .b = opts.batch_size, .p = opts.max_num_pages }, .i32),
                .seq_lens = zml.Tensor.init(.{ .b = opts.batch_size }, .i32),
                .query_start_len = zml.Tensor.init(.{ .b = opts.batch_size + 1 }, .i32),
            };
        }

        pub fn options(self: Parameters) Options {
            return self.opts;
        }

        pub fn allocationSize(self: Parameters) usize {
            var allocation_size: usize = 0;
            allocation_size += self.block_table.byteSize();
            allocation_size += self.seq_lens.byteSize();
            allocation_size += self.query_start_len.byteSize();
            return allocation_size;
        }
    };

    fn raggedPagedKernelCall(
        q: zml.Tensor,
        kv_pages: zml.Tensor,
        seq_lens: zml.Tensor,
        block_table: zml.Tensor,
        query_start_len: zml.Tensor,
        num_seqs: zml.Tensor,
        sink: ?zml.Tensor,
        rel_bias: ?zml.Tensor,
        cfg: ragged_paged.Cfg,
    ) zml.Tensor {
        const mlir_ctx = zml.Compiler.current().mlir_ctx;
        const page_indices = if (cfg.page_indices_in_hbm and cfg.pageTableStride() > cfg.pages_per_seq)
            block_table.pad(0, .{ .p = zml.Tensor.Pad{ .high = cfg.pageTableStride() - cfg.pages_per_seq } })
        else
            block_table;
        if (sink != null or rel_bias != null) {
            const q_tokens = cfg.num_q_tokens;
            const q_heads = cfg.num_q_heads;
            const sink_shape = zml.Shape.init(.{ .b = q_tokens, .h = q_heads, .lane = 128 }, .f32);
            const sink_t = if (sink) |s| blk: {
                const s_f32 = s.convert(.f32);
                if (s_f32.rank() == 1) {
                    stdx.debug.assert(s_f32.dim(.h) == q_heads, "mosaic_tpu paged attention sink shape mismatch: {f}", .{s.shape()});
                    break :blk s_f32.broad(sink_shape);
                }
                stdx.debug.assert(s_f32.rank() == 2 and s_f32.dim(.b) == q_tokens and s_f32.dim(.h) == q_heads, "mosaic_tpu paged attention per-token sink shape mismatch: {f}", .{s.shape()});
                break :blk s_f32.transpose(.{ .b, .h }).appendAxes(.{.lane}).broad(sink_shape);
            } else zml.Tensor.zeroes(sink_shape);

            const rel_chunks = cfg.relBiasChunks();
            const rel_bias_t = if (rel_bias) |bias| blk: {
                var rb = bias.convert(.f32).transpose(.{ .b, .h, .distance });
                stdx.debug.assert(rb.dim(.b) == q_tokens and rb.dim(.h) == q_heads, "mosaic_tpu paged attention rel_bias shape mismatch: {f}", .{bias.shape()});
                const pad_d = cfg.rel_bias_padded_extent - cfg.rel_bias_extent;
                if (pad_d > 0) rb = rb.pad(0, .{ .distance = zml.Tensor.Pad{ .high = pad_d } });
                break :blk rb.splitAxis(.distance, .{ .rel_chunk = rel_chunks, .lane = 128 }).transpose(.{ .rel_chunk, .b, .h, .lane });
            } else zml.Tensor.zeroes(.init(.{ .rel_chunk = rel_chunks, .b = q_tokens, .h = q_heads, .lane = 128 }, .f32));

            const out = ragged_attention.KernelWithBias.call(
                .{
                    .kv_lens = seq_lens,
                    .cu_q_lens = query_start_len,
                    .seq_buf_idx = .zeroes(.init(.{2}, .i32)),
                    .num_seqs = num_seqs,
                    .page_indices = page_indices,
                    .q = q,
                    .kv_pages = kv_pages,
                    .sink = sink_t,
                    .rel_bias = rel_bias_t,
                },
                .{ .o = q.shape() },
                .{
                    .cfg = cfg,
                    .extras = .{
                        .vmem_limit_bytes = cfg.vmem_limit_bytes,
                        .additional_attributes = &.{
                            .named(mlir_ctx, "kernel_name", .string(mlir_ctx, "ragged_paged_attention_bias_kernel")),
                            .named(mlir_ctx, "mhlo.frontend_attributes", .dict(mlir_ctx, &.{
                                .named(mlir_ctx, "kernel_metadata", .string(mlir_ctx, "{}")),
                            })),
                        },
                    },
                },
            );
            return out.o;
        }
        const out = ragged_attention.Kernel.call(
            .{
                .kv_lens = seq_lens,
                .cu_q_lens = query_start_len,
                .seq_buf_idx = .zeroes(.init(.{2}, .i32)),
                .num_seqs = num_seqs,
                .page_indices = page_indices,
                .q = q,
                .kv_pages = kv_pages,
            },
            .{ .o = q.shape() },
            .{
                .cfg = cfg,
                .extras = .{
                    .vmem_limit_bytes = cfg.vmem_limit_bytes,
                    .additional_attributes = &.{
                        .named(mlir_ctx, "kernel_name", .string(mlir_ctx, "ragged_paged_attention_kernel")),
                        .named(mlir_ctx, "mhlo.frontend_attributes", .dict(mlir_ctx, &.{
                            .named(mlir_ctx, "kernel_metadata", .string(mlir_ctx, "{}")),
                        })),
                    },
                },
            },
        );
        return out.o;
    }

    fn activeSequenceCount(query_start_len: zml.Tensor) zml.Tensor {
        const start = query_start_len.slice(.b, .{ .end = query_start_len.dim(.b) - 1 });
        const end = query_start_len.slice(.b, .{ .start = 1 });
        const query_lens = end.sub(start);
        return query_lens
            .cmp(.GT, .zeroes(query_lens.shape()))
            .convert(.i32)
            .sum(.b)
            .reshape(.{1});
    }

    fn cfgDtype(dtype: zml.DataType) @FieldType(ragged_paged.Cfg, "q_dtype") {
        const cast = zml.kernel.mosaic_tpu.from(dtype);
        return switch (cast) {
            .bf16, .f16, .f32 => cast,
            else => stdx.debug.panic("mosaic_tpu ragged paged attention expects q/kv dtype bf16/f16/f32, got {}", .{dtype}),
        };
    }

    inline fn restoreQueryHeads(q_template: zml.Tensor, q_out: zml.Tensor) zml.Tensor {
        const restored = q_out.splitAxis(.h, .{ .hkv = q_template.dim(.hkv), .hg = q_template.dim(.hg) });
        if (restored.dim(.hd) == q_template.dim(.hd)) return restored;
        stdx.debug.assert(
            restored.dim(.hd) > q_template.dim(.hd),
            "mosaic_tpu ragged paged attention cannot restore output from head_dim {} to {}",
            .{ restored.dim(.hd), q_template.dim(.hd) },
        );
        return restored.slice(.hd, .{ .end = q_template.dim(.hd) });
    }

    inline fn alignQueryHeadDimForKernel(q: zml.Tensor, target_head_dim: i64) zml.Tensor {
        if (q.dim(.hd) == target_head_dim) return q;
        stdx.debug.assert(
            q.dim(.hd) < target_head_dim,
            "mosaic_tpu ragged paged attention q head_dim {} exceeds kernel/cache head_dim {}",
            .{ q.dim(.hd), target_head_dim },
        );
        return q.pad(0, .{ .hd = zml.Tensor.Pad{ .high = target_head_dim - q.dim(.hd) } });
    }

    inline fn prepareInputs(parameters: Parameters, q: zml.Tensor, kv_pages: zml.Tensor) PreparedInputs {
        const q_merged = q.merge(.{ .h = .{ .hkv, .hg } });
        const logical_head_dim: usize = @intCast(q_merged.dim(.hd));
        const cache_head_dim: usize = @intCast(kv_pages.dim(.hd));
        stdx.debug.assert(
            cache_head_dim == alignedKernelHeadDim(logical_head_dim),
            "mosaic_tpu ragged paged attention expects KV cache head_dim {} to match aligned logical head_dim {}",
            .{ cache_head_dim, logical_head_dim },
        );
        const q_ragged = alignQueryHeadDimForKernel(q_merged, kv_pages.dim(.hd));
        const query_start_len = parameters.query_start_len;

        return .{
            .q = q_ragged,
            .kv_pages = kv_pages,
            .seq_lens = parameters.seq_lens,
            .block_table = parameters.block_table,
            .query_start_len = query_start_len,
            .num_seqs = activeSequenceCount(query_start_len),
        };
    }

    fn chooseQueriesPerBlock(
        q_token_count: i64,
        num_q_heads: i64,
        num_kv_heads: i64,
        head_dim: i64,
        rel_bias_chunks: i64,
        has_rel_bias: bool,
        is_prefill: bool,
    ) i64 {
        // In single-token decode each sequence has 1 query token: keeping Q blocks at 1 avoids
        // computing flashAttention across all `batch_size` query rows for every sequence.
        if (!is_prefill) return 1;
        const hg = @divExact(num_q_heads, num_kv_heads);
        const target_flash_q: i64 = if (!has_rel_bias and head_dim <= 512 and num_kv_heads <= 4) 256 else 128;
        var max_q = @max(@as(i64, 1), @divFloor(target_flash_q, hg));
        // Cap acc_ref (`max_q * num_q_heads * head_dim * 4`) and rel_bias window to 2 MiB each.
        const acc_row_bytes = num_q_heads * head_dim * 4;
        if (acc_row_bytes > 0) max_q = @min(max_q, @max(@as(i64, 1), @divFloor(2 * 1024 * 1024, acc_row_bytes)));
        if (has_rel_bias) {
            const rel_row_bytes = rel_bias_chunks * num_q_heads * 128 * 4;
            if (rel_row_bytes > 0) max_q = @min(max_q, @max(@as(i64, 1), @divFloor(2 * 1024 * 1024, rel_row_bytes)));
        }
        var q = @min(q_token_count, max_q);
        while (q > 1 and @mod(q_token_count, q) != 0) q -= 1;
        return q;
    }

    fn chooseKvPagesPerBlock(
        min_pages: i64,
        pages_per_seq: i64,
        page_size: i64,
        num_kv_heads: i64,
        head_dim: i64,
        kv_dtype: zml.DataType,
        is_prefill: bool,
    ) i64 {
        const target_kv: i64 = if (is_prefill) 128 else 64;
        const elem_bytes: i64 = switch (kv_dtype) {
            .f32 => 4,
            .bf16, .f16 => 2,
            else => 1,
        };
        const page_bytes = 2 * page_size * (2 * num_kv_heads) * head_dim * elem_bytes; // double-buffered kv_bufs
        const max_pages_vmem = @max(min_pages, @divFloor(4 * 1024 * 1024, @max(@as(i64, 1), page_bytes)));
        var pages = min_pages;
        while (pages * 2 * page_size <= target_kv and pages * 2 <= pages_per_seq and pages * 2 <= max_pages_vmem) {
            pages *= 2;
        }
        return pages;
    }

    fn buildCfg(prepared_inputs: PreparedInputs, parameters: Parameters, opts: AttentionOptions) ragged_paged.Cfg {
        const q_shape = prepared_inputs.q.shape();
        const kv_pages_shape = prepared_inputs.kv_pages.shape();
        const block_table_shape = prepared_inputs.block_table.shape();

        const q_token_count = if (q_shape.hasTag(.q) != null) q_shape.dim(.q) else q_shape.dim(.b);
        const max_num_seqs = block_table_shape.dim(.b);
        const num_q_heads = q_shape.dim(.h);
        stdx.debug.assert(
            q_shape.dim(.hd) == kv_pages_shape.dim(.hd),
            "mosaic_tpu ragged paged attention expects q and KV cache head_dim to match, got {} and {}",
            .{ q_shape.dim(.hd), kv_pages_shape.dim(.hd) },
        );
        stdx.debug.assert(@mod(kv_pages_shape.dim(.hkv), 2) == 0, "Expected fused KV pages .hkv dimension to be even, got {}", .{kv_pages_shape.dim(.hkv)});
        const num_kv_heads = std.math.divExact(i64, kv_pages_shape.dim(.hkv), 2) catch
            stdx.debug.panic("Expected fused KV pages .hkv dimension to be even, got {}", .{kv_pages_shape.dim(.hkv)});
        const logical_head_dim: f64 = @floatFromInt(parameters.opts.head_dim);

        const sliding_window: ?i64 = if (opts.mask.slidingWindow()) |window| @intCast(window) else null;
        const rel_bias_extent: i64 = if (opts.rel_bias) |bias| bias.dim(.distance) else 0;
        const rel_bias_padded_extent: i64 = if (rel_bias_extent > 0) @divCeil(rel_bias_extent, 128) * 128 else 128;
        const rel_bias_chunks = @max(@as(i64, 1), @divExact(rel_bias_padded_extent, 128));
        const head_dim = q_shape.dim(.hd);
        const page_size = kv_pages_shape.dim(.k_chunk);
        const pages_per_seq: i64 = @intCast(parameters.opts.max_num_pages);
        const is_prefill = parameters.opts.is_prefill;
        const num_queries_per_block = chooseQueriesPerBlock(q_token_count, num_q_heads, num_kv_heads, head_dim, rel_bias_chunks, rel_bias_extent > 0, is_prefill);
        const num_kv_pages_per_block = chooseKvPagesPerBlock(@intCast(parameters.opts.pages_per_compute_block), pages_per_seq, page_size, num_kv_heads, head_dim, kv_pages_shape.dtype(), is_prefill);
        // Keep page_indices in HBM when the full [max_num_seqs, pages_per_seq] i32 table exceeds
        // 256 KiB (TPU SMEM is 1 MiB total), DMA'ing one sequence row at a time into SMEM scratch.
        const page_indices_in_hbm = max_num_seqs * pages_per_seq * 4 > 256 * 1024;
        const pages_per_seq_pad: i64 = if (page_indices_in_hbm) std.mem.alignForward(i64, pages_per_seq, 128) else pages_per_seq;

        return .{
            .num_q_tokens = q_token_count,
            .num_q_heads = num_q_heads,
            .num_kv_heads = num_kv_heads,
            .head_dim = head_dim,
            .total_num_pages = kv_pages_shape.dim(.page),
            .page_size = page_size,
            .max_num_seqs = max_num_seqs,
            .pages_per_seq = pages_per_seq,
            .page_indices_in_hbm = page_indices_in_hbm,
            .pages_per_seq_pad = pages_per_seq_pad,
            .num_kv_pages_per_block = num_kv_pages_per_block,
            .num_queries_per_block = num_queries_per_block,
            .q_dtype = cfgDtype(q_shape.dtype()),
            .kv_dtype = cfgDtype(kv_pages_shape.dtype()),
            .sm_scale = opts.scale orelse @floatCast(1.0 / @sqrt(logical_head_dim)),
            .is_causal = opts.mask.isCausal(),
            .sliding_window = sliding_window,
            .has_sink = opts.sink != null,
            .rel_bias_extent = rel_bias_extent,
            .rel_bias_padded_extent = rel_bias_padded_extent,
        };
    }

    pub fn pagedAttention(parameters: Parameters, q: zml.Tensor, kv_cache: zml.Tensor, opts: AttentionOptions) zml.Tensor {
        if (opts.mask == .indices) {
            stdx.debug.assert(opts.sink == null and opts.rel_bias == null, "Mosaic TPU sparse paged attention does not support sinks or relative bias", .{});
            const logical_head_dim: usize = @intCast(q.dim(.hd));
            const cache_head_dim: usize = @intCast(kv_cache.dim(.hd));
            stdx.debug.assert(
                cache_head_dim == alignedKernelHeadDim(logical_head_dim),
                "mosaic_tpu sparse paged attention expects KV cache head_dim {} to match aligned logical head_dim {}",
                .{ cache_head_dim, logical_head_dim },
            );
            const q_aligned = alignQueryHeadDimForKernel(q, kv_cache.dim(.hd));
            const sm_scale: f32 = opts.scale orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(parameters.opts.head_dim))));
            const out_aligned = sparse_attention.call(
                q_aligned,
                kv_cache,
                opts.mask.indices,
                parameters.seq_lens,
                parameters.block_table,
                parameters.query_start_len,
                sm_scale,
            );
            const restored = if (out_aligned.dim(.hd) == q.dim(.hd))
                out_aligned
            else
                out_aligned.slice(.hd, .{ .end = q.dim(.hd) });
            stdx.debug.assert(restored.shape().eql(q.shape()), "mosaic_tpu sparse paged attention output shape mismatch, got {f}, expected {f}", .{ restored.shape(), q.shape() });
            return restored;
        }
        const prepared = prepareInputs(parameters, q, kv_cache);
        const cfg = buildCfg(prepared, parameters, opts);
        const q_out = raggedPagedKernelCall(prepared.q, prepared.kv_pages, prepared.seq_lens, prepared.block_table, prepared.query_start_len, prepared.num_seqs, opts.sink, opts.rel_bias, cfg);
        const restored = restoreQueryHeads(q, q_out);
        stdx.debug.assert(restored.shape().eql(q.shape()), "mosaic_tpu ragged paged attention output shape mismatch, got {f}, expected {f}", .{ restored.shape(), q.shape() });
        return restored;
    }
};

test "mosaic_tpu aligns kernel head dimensions to 128" {
    try std.testing.expectEqual(@as(usize, 128), mosaic_tpu.alignedKernelHeadDim(64));
    try std.testing.expectEqual(@as(usize, 128), mosaic_tpu.alignedKernelHeadDim(128));
    try std.testing.expectEqual(@as(usize, 256), mosaic_tpu.alignedKernelHeadDim(180));
    try std.testing.expectEqual(@as(usize, 256), mosaic_tpu.alignedKernelHeadDim(256));
}

test "mosaic_tpu cfg uses kernel head dim and logical scale" {
    const parameters = mosaic_tpu.Parameters.init(.{
        .is_prefill = false,
        .batch_size = 1,
        .max_num_pages = 2,
        .max_seqlen_k = 32,
        .max_token_count = 1,
        .num_heads = 8,
        .num_kv_heads = 2,
        .head_dim = 64,
    });
    const prepared_inputs: mosaic_tpu.PreparedInputs = .{
        .q = zml.Tensor.init(.{ .b = 1, .h = 8, .hd = 128 }, .bf16),
        .kv_pages = zml.Tensor.init(.{ .page = 2, .k_chunk = 16, .hkv = 4, .hd = 128 }, .bf16),
        .seq_lens = parameters.seq_lens,
        .block_table = parameters.block_table,
        .query_start_len = parameters.query_start_len,
        .num_seqs = zml.Tensor.init(.{1}, .i32),
    };

    const cfg = mosaic_tpu.buildCfg(prepared_inputs, parameters, .{});
    try std.testing.expectEqual(@as(i64, 128), cfg.head_dim);
    try std.testing.expect(cfg.is_causal);
    try std.testing.expectApproxEqAbs(
        @as(f32, 1.0 / @sqrt(@as(f32, 64.0))),
        cfg.sm_scale,
        0.000001,
    );

    const non_causal_cfg = mosaic_tpu.buildCfg(prepared_inputs, parameters, .{ .mask = .{ .standard = .{ .causal = false } } });
    try std.testing.expect(!non_causal_cfg.is_causal);
    try std.testing.expectEqual(@as(?i64, null), non_causal_cfg.sliding_window);

    const window_cfg = mosaic_tpu.buildCfg(prepared_inputs, parameters, .{ .mask = .{ .standard = .{ .sliding_window = 16 } } });
    try std.testing.expect(window_cfg.is_causal);
    try std.testing.expectEqual(@as(?i64, 16), window_cfg.sliding_window);
}

fn expectTpuSparseAttentionParity(
    platform: *const zml.Platform,
    comptime num_q_tokens: usize,
    comptime batch_size: usize,
    comptime num_kv_heads: usize,
    comptime hg: usize,
    comptime head_dim: usize,
    comptime page_size: usize,
    comptime pages_per_seq: usize,
    comptime topk: usize,
    comptime unique_indices: bool,
) !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const mesh = platform.replicated_mesh;
    const BF16 = zml.floats.BFloat16;
    const total_pages: usize = batch_size * pages_per_seq + 1;
    const sm_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));

    const Inputs = struct {
        q: zml.Tensor,
        kv_pages: zml.Tensor,
        indices: zml.Tensor,
        seq_lens: zml.Tensor,
        block_table: zml.Tensor,
        query_start_len: zml.Tensor,
    };

    const Fn = struct {
        fn forward(in: Inputs) zml.Tensor {
            const params: mosaic_tpu.Parameters = .{
                .opts = .{
                    .is_prefill = num_q_tokens > batch_size,
                    .batch_size = batch_size,
                    .max_num_pages = pages_per_seq,
                    .max_seqlen_k = pages_per_seq * page_size,
                    .max_token_count = num_q_tokens,
                    .num_heads = num_kv_heads * hg,
                    .num_kv_heads = num_kv_heads,
                    .head_dim = head_dim,
                },
                .block_table = in.block_table,
                .seq_lens = in.seq_lens,
                .query_start_len = in.query_start_len,
            };
            return mosaic_tpu.pagedAttention(params, in.q, in.kv_pages, .{
                .mask = .{ .indices = in.indices },
                .scale = sm_scale,
            });
        }
    };

    const shapes: Inputs = .{
        .q = .fromShape(.init(.{ .b = num_q_tokens, .hkv = num_kv_heads, .hg = hg, .hd = head_dim }, .bf16)),
        .kv_pages = .fromShape(.init(.{ .page = total_pages, .k_chunk = page_size, .hkv = 2 * num_kv_heads, .hd = mosaic_tpu.alignedKernelHeadDim(head_dim) }, .bf16)),
        .indices = .fromShape(.init(.{ .b = num_q_tokens, .topk = topk }, .i32)),
        .seq_lens = .fromShape(.init(.{ .b = batch_size }, .i32)),
        .block_table = .fromShape(.init(.{ .b = batch_size, .p = pages_per_seq }, .i32)),
        .query_start_len = .fromShape(.init(.{ .b = batch_size + 1 }, .i32)),
    };

    var exe = try platform.compileFn(allocator, io, Fn.forward, .{shapes}, .{ .meshes = &.{mesh}, .program_name = "tpu_sparse_attn_parity" });
    defer exe.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const Slices = struct {
        q: zml.Slice,
        kv_pages: zml.Slice,
        indices: zml.Slice,
        seq_lens: zml.Slice,
        block_table: zml.Slice,
        query_start_len: zml.Slice,
    };
    var data: Slices = undefined;
    inline for (comptime std.meta.fieldNames(Inputs)) |field| @field(data, field) = try zml.Slice.alloc(arena, @field(shapes, field).shape());

    var rng = std.Random.DefaultPrng.init(1337 + num_q_tokens * 17 + num_kv_heads * 7 + page_size);
    const rand = rng.random();

    const q_items = data.q.items(BF16);
    for (q_items) |*v| v.* = .fromF32((rand.float(f32) - 0.5) * 1.5);

    // Fill KV cache with NaNs in page 0 (unused sentinel page) and random BF16 elsewhere.
    const cache_hd = mosaic_tpu.alignedKernelHeadDim(head_dim);
    const kv_items = data.kv_pages.items(BF16);
    for (0..total_pages) |p| {
        for (0..page_size) |t| {
            for (0..2 * num_kv_heads) |ch| {
                for (0..cache_hd) |d| {
                    const idx = ((p * page_size + t) * (2 * num_kv_heads) + ch) * cache_hd + d;
                    kv_items[idx] = if (p == 0 or d >= head_dim)
                        .fromF32(std.math.nan(f32))
                    else
                        .fromF32((rand.float(f32) - 0.5) * 1.5);
                }
            }
        }
    }

    // Permuted page table skipping page 0.
    const bt_items = data.block_table.items(i32);
    var next_p: i32 = @intCast(total_pages - 1);
    for (0..batch_size) |s| {
        for (0..pages_per_seq) |p| {
            bt_items[s * pages_per_seq + p] = next_p;
            next_p -= 1;
        }
    }

    // Mixed prefill + decode + empty sequence + trailing inactive query rows.
    const sl_items = data.seq_lens.items(i32);
    const qsl_items = data.query_start_len.items(i32);
    const max_kv: usize = pages_per_seq * page_size;
    var active_q: usize = 0;
    qsl_items[0] = 0;
    for (0..batch_size) |s| {
        const rem_q = if (num_q_tokens > 2) num_q_tokens - 2 - active_q else num_q_tokens - active_q;
        const q_cnt: usize = if (batch_size >= 3 and s == 1)
            0 // test empty sequence in the middle
        else if (s + 1 == batch_size)
            rem_q
        else
            @min(rem_q, @max(@as(usize, 1), rem_q / 2));
        active_q += q_cnt;
        qsl_items[s + 1] = @intCast(active_q);
        sl_items[s] = if (q_cnt == 0) 0 else @intCast(@max(@as(usize, 5), max_kv - (s * 7) % @max(@as(usize, 1), max_kv / 2)));
    }

    // Build diverse sparse indices: Qwen4-like 4-token blocks, unsorted, duplicates, -1, out-of-range, empty row.
    const idx_items = data.indices.items(i32);
    @memset(idx_items, -1);
    var cur_s: usize = 0;
    for (0..num_q_tokens) |qi| {
        while (cur_s < batch_size and qi >= @as(usize, @intCast(qsl_items[cur_s + 1]))) cur_s += 1;
        if (cur_s >= batch_size) continue; // inactive row stays all -1
        const seq_len: usize = @intCast(sl_items[cur_s]);
        if (qi == 0 and num_q_tokens >= 4) {
            // Test completely empty index list on an active query -> output must be 0.0.
            continue;
        }
        const row = idx_items[qi * topk ..][0..topk];
        if (unique_indices or qi % 2 == 1) {
            // Qwen4-like unique sorted 4-token compressed groups + tail + -1 + out-of-range padding.
            var out_i: usize = 0;
            var g: usize = 0;
            while (g * 4 + 3 < seq_len and out_i + 4 <= topk) : (g += 1) {
                if ((g + qi) % 3 == 0 or seq_len <= topk) {
                    for (0..4) |t| {
                        row[out_i] = @intCast(g * 4 + t);
                        out_i += 1;
                    }
                }
            }
            if (out_i < topk and seq_len > 0) {
                const tail: i32 = @intCast(seq_len - 1);
                var already_present = false;
                for (row[0..out_i]) |prev| {
                    if (prev == tail) {
                        already_present = true;
                        break;
                    }
                }
                if (!already_present) {
                    row[out_i] = tail;
                    out_i += 1;
                }
            }
            if (out_i < topk) {
                row[out_i] = @intCast(seq_len + 5); // out-of-range sentinel (must be ignored)
            }
        } else {
            // Unsorted + duplicate + out-of-range + -1 stress pattern.
            for (0..topk) |ti| {
                if (ti % 5 == 0) {
                    row[ti] = -1;
                } else if (ti % 11 == 0) {
                    row[ti] = @intCast(seq_len + 3); // out of range >= seq_len
                } else if (ti > 1 and ti % 13 == 0) {
                    row[ti] = row[ti - 1]; // intentional duplicate
                } else {
                    row[ti] = @intCast(rand.uintLessThan(usize, seq_len));
                }
            }
        }
    }

    var bufs: zml.Bufferized(Inputs) = undefined;
    const fields = comptime std.meta.fieldNames(Inputs);
    inline for (fields, 0..) |field, i| {
        errdefer inline for (fields[0..i]) |uploaded| @field(bufs, uploaded).deinit();
        @field(bufs, field) = try .fromSlice(io, platform, @field(data, field));
    }
    defer zml.Buffer.deinitAll(Inputs, &bufs);

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var out_buf: zml.Buffer = undefined;
    runner.run(io, .{bufs}, .{&out_buf}, .{ .wait = true });
    defer out_buf.deinit();

    const actual_slice = try out_buf.toSliceAlloc(arena, io);
    const actual_items = actual_slice.constItems(BF16);

    // Exact F32 host reference matching Triton / Qwen4 sparse attention semantics.
    cur_s = 0;
    for (0..num_q_tokens) |qi| {
        while (cur_s < batch_size and qi >= @as(usize, @intCast(qsl_items[cur_s + 1]))) cur_s += 1;
        const active = cur_s < batch_size;
        const seq_len: i32 = if (active) sl_items[cur_s] else 0;
        const idx_row = idx_items[qi * topk ..][0..topk];

        for (0..num_kv_heads) |hkv| {
            for (0..hg) |g| {
                var exp_out: [head_dim]f32 = @splat(0);
                if (active and seq_len > 0) {
                    var scores = try arena.alloc(f32, topk);
                    var max_s: f32 = -std.math.inf(f32);
                    var any_valid = false;
                    for (0..topk) |ti| {
                        const pos = idx_row[ti];
                        if (pos < 0 or pos >= seq_len) {
                            scores[ti] = -std.math.inf(f32);
                            continue;
                        }
                        any_valid = true;
                        const pos_u: usize = @intCast(pos);
                        const phys_p: usize = @intCast(bt_items[cur_s * pages_per_seq + pos_u / page_size]);
                        const in_p = pos_u % page_size;
                        const k_off = ((phys_p * page_size + in_p) * (2 * num_kv_heads) + 2 * hkv) * cache_hd;
                        const q_off = ((qi * num_kv_heads + hkv) * hg + g) * head_dim;
                        var dot: f32 = 0;
                        for (0..head_dim) |d| {
                            dot += q_items[q_off + d].toF32() * kv_items[k_off + d].toF32();
                        }
                        const s_val = dot * sm_scale;
                        scores[ti] = s_val;
                        if (s_val > max_s) max_s = s_val;
                    }
                    if (any_valid) {
                        var sum_e: f32 = 0;
                        for (0..topk) |ti| {
                            if (std.math.isNegativeInf(scores[ti])) continue;
                            const w = @exp(scores[ti] - max_s);
                            sum_e += w;
                            const pos_u: usize = @intCast(idx_row[ti]);
                            const phys_p: usize = @intCast(bt_items[cur_s * pages_per_seq + pos_u / page_size]);
                            const in_p = pos_u % page_size;
                            const v_off = ((phys_p * page_size + in_p) * (2 * num_kv_heads) + 2 * hkv + 1) * cache_hd;
                            for (0..head_dim) |d| {
                                exp_out[d] += w * kv_items[v_off + d].toF32();
                            }
                        }
                        for (0..head_dim) |d| exp_out[d] /= sum_e;
                    }
                }
                const out_off = ((qi * num_kv_heads + hkv) * hg + g) * head_dim;
                for (0..head_dim) |d| {
                    const got = actual_items[out_off + d].toF32();
                    try std.testing.expect(!std.math.isNan(got));
                    try std.testing.expectApproxEqAbs(exp_out[d], got, 2.5e-2);
                }
            }
        }
    }
}

test "mosaic_tpu sparse paged attention matches F32 reference across Qwen4 shapes" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;

    // Decode-only path (num_q_tokens == batch_size): Qwen4 TP=8 shape (hkv=1, hg=2, hd=256, ps=16).
    try expectTpuSparseAttentionParity(platform, 4, 4, 1, 2, 256, 16, 24, 320, false);
    // Batched decode SC-gather + 4-stage contiguous TC overlap path (bs=32, non-64-aligned topk=515).
    try expectTpuSparseAttentionParity(platform, 32, 32, 1, 2, 256, 64, 12, 515, false);
    // Prefill shape with duplicates -> exercises popcnt guard fallback to DecodeKernel.
    try expectTpuSparseAttentionParity(platform, 12, 3, 1, 2, 256, 16, 24, 320, false);
    // Prefill Grouped-Q bitmap path: Qwen4 TP=8 shape (num_q_tokens=128 > q_blk=64, multi-seq, ps=16).
    try expectTpuSparseAttentionParity(platform, 128, 3, 1, 2, 256, 16, 24, 256, true);
    // Prefill Grouped-Q bitmap path: Qwen4 TP=2 shape (hkv=1, hg=8, hd=256, ps=64).
    try expectTpuSparseAttentionParity(platform, 32, 3, 1, 8, 256, 64, 6, 256, true);
    // Multi-KV-head (hkv=2, hg=4, hd=256, ps=16) on both duplicate fallback and Grouped-Q prefill.
    try expectTpuSparseAttentionParity(platform, 8, 3, 2, 4, 256, 16, 8, 64, false);
    try expectTpuSparseAttentionParity(platform, 40, 3, 2, 4, 256, 16, 12, 96, true);
    // 128k-context Grouped-Q bitmap path (kv_words_pad=4096 > 2046 SC smem_tile cap).
    try expectTpuSparseAttentionParity(platform, 16, 1, 1, 2, 128, 64, 2048, 128, true);
}

fn expectTpuBiasAttentionParity(
    platform: *const zml.Platform,
    comptime num_q_tokens: usize,
    comptime batch_size: usize,
    comptime num_kv_heads: usize,
    comptime hg: usize,
    comptime head_dim: usize,
    comptime page_size: usize,
    comptime pages_per_seq: usize,
    comptime rel_extent: usize,
    comptime sliding_window: ?u32,
    comptime per_token_sink: bool,
) !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const mesh = platform.replicated_mesh;
    const BF16 = zml.floats.BFloat16;
    const num_heads = num_kv_heads * hg;
    const total_pages: usize = batch_size * pages_per_seq + 1;
    const sm_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));

    const Inputs = struct {
        q: zml.Tensor,
        kv_pages: zml.Tensor,
        sink: zml.Tensor,
        rel_bias: zml.Tensor,
        seq_lens: zml.Tensor,
        block_table: zml.Tensor,
        query_start_len: zml.Tensor,
    };

    const Fn = struct {
        fn forward(in: Inputs) zml.Tensor {
            const params: mosaic_tpu.Parameters = .{
                .opts = .{
                    .is_prefill = num_q_tokens > batch_size,
                    .batch_size = batch_size,
                    .max_num_pages = pages_per_seq,
                    .max_seqlen_k = pages_per_seq * page_size,
                    .max_token_count = num_q_tokens,
                    .num_heads = num_heads,
                    .num_kv_heads = num_kv_heads,
                    .head_dim = head_dim,
                },
                .block_table = in.block_table,
                .seq_lens = in.seq_lens,
                .query_start_len = in.query_start_len,
            };
            return mosaic_tpu.pagedAttention(params, in.q, in.kv_pages, .{
                .mask = .{ .standard = .{ .causal = true, .sliding_window = sliding_window } },
                .scale = sm_scale,
                .sink = in.sink,
                .rel_bias = in.rel_bias,
            });
        }
    };

    const sink_shape: zml.Shape = if (per_token_sink)
        .init(.{ .b = num_q_tokens, .h = num_heads }, .f32)
    else
        .init(.{ .h = num_heads }, .f32);
    const shapes: Inputs = .{
        .q = .fromShape(.init(.{ .b = num_q_tokens, .hkv = num_kv_heads, .hg = hg, .hd = head_dim }, .bf16)),
        .kv_pages = .fromShape(.init(.{ .page = total_pages, .k_chunk = page_size, .hkv = 2 * num_kv_heads, .hd = mosaic_tpu.alignedKernelHeadDim(head_dim) }, .bf16)),
        .sink = .fromShape(sink_shape),
        .rel_bias = .fromShape(.init(.{ .b = num_q_tokens, .h = num_heads, .distance = rel_extent }, .f32)),
        .seq_lens = .fromShape(.init(.{ .b = batch_size }, .i32)),
        .block_table = .fromShape(.init(.{ .b = batch_size, .p = pages_per_seq }, .i32)),
        .query_start_len = .fromShape(.init(.{ .b = batch_size + 1 }, .i32)),
    };

    var exe = try platform.compileFn(allocator, io, Fn.forward, .{shapes}, .{ .meshes = &.{mesh}, .program_name = "tpu_bias_attn_parity" });
    defer exe.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const Slices = struct {
        q: zml.Slice,
        kv_pages: zml.Slice,
        sink: zml.Slice,
        rel_bias: zml.Slice,
        seq_lens: zml.Slice,
        block_table: zml.Slice,
        query_start_len: zml.Slice,
    };
    var data: Slices = undefined;
    inline for (comptime std.meta.fieldNames(Inputs)) |field| @field(data, field) = try zml.Slice.alloc(arena, @field(shapes, field).shape());

    var rng = std.Random.DefaultPrng.init(4242 + num_q_tokens * 31 + page_size * 13 + rel_extent);
    const rand = rng.random();

    const q_items = data.q.items(BF16);
    for (q_items) |*v| v.* = .fromF32((rand.float(f32) - 0.5) * 1.2);

    const cache_hd = mosaic_tpu.alignedKernelHeadDim(head_dim);
    const kv_items = data.kv_pages.items(BF16);
    for (0..total_pages) |p| {
        for (0..page_size) |t| {
            for (0..2 * num_kv_heads) |ch| {
                for (0..cache_hd) |d| {
                    const idx = ((p * page_size + t) * (2 * num_kv_heads) + ch) * cache_hd + d;
                    kv_items[idx] = if (p == 0 or d >= head_dim)
                        .fromF32(std.math.nan(f32))
                    else
                        .fromF32((rand.float(f32) - 0.5) * 1.2);
                }
            }
        }
    }

    const sink_items = data.sink.items(f32);
    for (sink_items) |*v| v.* = (rand.float(f32) - 0.5) * 4.0;
    const rel_items = data.rel_bias.items(f32);
    for (rel_items) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

    const bt_items = data.block_table.items(i32);
    var next_p: i32 = @intCast(total_pages - 1);
    for (0..batch_size) |s| {
        for (0..pages_per_seq) |p| {
            bt_items[s * pages_per_seq + p] = next_p;
            next_p -= 1;
        }
    }

    const sl_items = data.seq_lens.items(i32);
    const qsl_items = data.query_start_len.items(i32);
    const max_kv: usize = pages_per_seq * page_size;
    var active_q: usize = 0;
    qsl_items[0] = 0;
    for (0..batch_size) |s| {
        const rem_q = num_q_tokens - active_q;
        const q_cnt: usize = if (s + 1 == batch_size) rem_q else @max(@as(usize, 1), rem_q / (batch_size - s));
        active_q += q_cnt;
        qsl_items[s + 1] = @intCast(active_q);
        const min_kv = @max(q_cnt, @min(max_kv, q_cnt + page_size * 2 + s * 17));
        sl_items[s] = @intCast(@min(max_kv, min_kv));
    }

    var bufs: zml.Bufferized(Inputs) = undefined;
    const fields = comptime std.meta.fieldNames(Inputs);
    inline for (fields, 0..) |field, i| {
        errdefer inline for (fields[0..i]) |uploaded| @field(bufs, uploaded).deinit();
        @field(bufs, field) = try .fromSlice(io, platform, @field(data, field));
    }
    defer zml.Buffer.deinitAll(Inputs, &bufs);

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var out_buf: zml.Buffer = undefined;
    runner.run(io, .{bufs}, .{&out_buf}, .{ .wait = true });
    defer out_buf.deinit();

    const actual_slice = try out_buf.toSliceAlloc(arena, io);
    const actual_items = actual_slice.constItems(BF16);

    var cur_s: usize = 0;
    for (0..num_q_tokens) |qi| {
        while (cur_s < batch_size and qi >= @as(usize, @intCast(qsl_items[cur_s + 1]))) cur_s += 1;
        const q_start: usize = @intCast(qsl_items[cur_s]);
        const q_end: usize = @intCast(qsl_items[cur_s + 1]);
        const q_len = q_end - q_start;
        const kv_len: usize = @intCast(sl_items[cur_s]);
        const row_pos: i64 = @as(i64, @intCast(kv_len - q_len)) + @as(i64, @intCast(qi - q_start));

        for (0..num_kv_heads) |hkv| {
            for (0..hg) |g| {
                const h = hkv * hg + g;
                const sink_val = if (per_token_sink) sink_items[qi * num_heads + h] else sink_items[h];
                var max_s: f32 = sink_val;
                var scores = try arena.alloc(f32, kv_len);
                for (0..kv_len) |col| {
                    const col_i: i64 = @intCast(col);
                    const dist = row_pos - col_i;
                    const masked = (col_i > row_pos) or (if (sliding_window) |sw| (row_pos - @as(i64, sw) >= col_i) else false);
                    if (masked) {
                        scores[col] = -std.math.inf(f32);
                        continue;
                    }
                    const phys_p: usize = @intCast(bt_items[cur_s * pages_per_seq + col / page_size]);
                    const in_p = col % page_size;
                    const k_off = ((phys_p * page_size + in_p) * (2 * num_kv_heads) + 2 * hkv) * cache_hd;
                    const q_off = ((qi * num_kv_heads + hkv) * hg + g) * head_dim;
                    var dot: f32 = 0;
                    for (0..head_dim) |d| dot += q_items[q_off + d].toF32() * kv_items[k_off + d].toF32();
                    var s_val = dot * sm_scale;
                    if (dist >= 0 and dist < rel_extent) {
                        s_val += rel_items[(qi * num_heads + h) * rel_extent + @as(usize, @intCast(dist))];
                    }
                    scores[col] = s_val;
                    if (s_val > max_s) max_s = s_val;
                }
                var sum_e: f32 = @exp(sink_val - max_s);
                var exp_out: [head_dim]f32 = @splat(0);
                for (0..kv_len) |col| {
                    if (std.math.isNegativeInf(scores[col])) continue;
                    const w = @exp(scores[col] - max_s);
                    sum_e += w;
                    const phys_p: usize = @intCast(bt_items[cur_s * pages_per_seq + col / page_size]);
                    const in_p = col % page_size;
                    const v_off = ((phys_p * page_size + in_p) * (2 * num_kv_heads) + 2 * hkv + 1) * cache_hd;
                    for (0..head_dim) |d| exp_out[d] += w * kv_items[v_off + d].toF32();
                }
                for (0..head_dim) |d| exp_out[d] /= sum_e;

                const out_off = ((qi * num_kv_heads + hkv) * hg + g) * head_dim;
                for (0..head_dim) |d| {
                    const got = actual_items[out_off + d].toF32();
                    try std.testing.expect(!std.math.isNan(got));
                    try std.testing.expectApproxEqAbs(exp_out[d], got, 2.5e-2);
                }
            }
        }
    }
}

test "mosaic_tpu ragged paged attention with sink and relative bias matches F32 reference" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;

    // Inkling-2-Mini TP=8 decode (hkv=1, hg=3 odd, hd=128, rel_extent=1024, sliding_window=1024, per-token sink).
    try expectTpuBiasAttentionParity(platform, 4, 4, 1, 3, 128, 64, 24, 1024, 1024, true);
    // Inkling-2-Mini TP=8 full-attention prefill with page_size=16 (< 128) & long KV > rel_extent.
    try expectTpuBiasAttentionParity(platform, 16, 2, 1, 3, 128, 16, 80, 1024, null, true);
    // Per-head sink + non-128-multiple rel_extent (200) + page_size=128 + multi-KV-head (hkv=2, hg=3).
    try expectTpuBiasAttentionParity(platform, 8, 2, 2, 3, 128, 128, 4, 200, 192, false);
}

fn expectTpuRaggedAttentionParity(
    platform: *const zml.Platform,
    comptime num_q_tokens: usize,
    comptime batch_size: usize,
    comptime num_kv_heads: usize,
    comptime hg: usize,
    comptime head_dim: usize,
    comptime page_size: usize,
    comptime pages_per_seq: usize,
    comptime sliding_window: ?u32,
    comptime is_prefill: bool,
) !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const mesh = platform.replicated_mesh;
    const BF16 = zml.floats.BFloat16;
    const num_heads = num_kv_heads * hg;
    const total_pages: usize = @min(batch_size * pages_per_seq + 1, 512);
    const sm_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));

    const Inputs = struct {
        q: zml.Tensor,
        kv_pages: zml.Tensor,
        seq_lens: zml.Tensor,
        block_table: zml.Tensor,
        query_start_len: zml.Tensor,
    };

    const Fn = struct {
        fn forward(in: Inputs) zml.Tensor {
            const params: mosaic_tpu.Parameters = .{
                .opts = .{
                    .is_prefill = is_prefill,
                    .batch_size = batch_size,
                    .max_num_pages = pages_per_seq,
                    .max_seqlen_k = pages_per_seq * page_size,
                    .max_token_count = num_q_tokens,
                    .num_heads = num_heads,
                    .num_kv_heads = num_kv_heads,
                    .head_dim = head_dim,
                },
                .block_table = in.block_table,
                .seq_lens = in.seq_lens,
                .query_start_len = in.query_start_len,
            };
            return mosaic_tpu.pagedAttention(params, in.q, in.kv_pages, .{
                .mask = .{ .standard = .{ .causal = true, .sliding_window = sliding_window } },
                .scale = sm_scale,
            });
        }
    };

    const cache_hd = mosaic_tpu.alignedKernelHeadDim(head_dim);
    const shapes: Inputs = .{
        .q = .fromShape(.init(.{ .b = num_q_tokens, .hkv = num_kv_heads, .hg = hg, .hd = head_dim }, .bf16)),
        .kv_pages = .fromShape(.init(.{ .page = total_pages, .k_chunk = page_size, .hkv = 2 * num_kv_heads, .hd = cache_hd }, .bf16)),
        .seq_lens = .fromShape(.init(.{ .b = batch_size }, .i32)),
        .block_table = .fromShape(.init(.{ .b = batch_size, .p = pages_per_seq }, .i32)),
        .query_start_len = .fromShape(.init(.{ .b = batch_size + 1 }, .i32)),
    };

    var exe = try platform.compileFn(allocator, io, Fn.forward, .{shapes}, .{ .meshes = &.{mesh}, .program_name = "tpu_ragged_attn_parity" });
    defer exe.deinit();

    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const Slices = struct {
        q: zml.Slice,
        kv_pages: zml.Slice,
        seq_lens: zml.Slice,
        block_table: zml.Slice,
        query_start_len: zml.Slice,
    };
    var data: Slices = undefined;
    inline for (comptime std.meta.fieldNames(Inputs)) |field| @field(data, field) = try zml.Slice.alloc(arena, @field(shapes, field).shape());

    var rng = std.Random.DefaultPrng.init(7777 + num_q_tokens * 19 + head_dim * 7 + pages_per_seq);
    const rand = rng.random();

    const q_items = data.q.items(BF16);
    for (q_items) |*v| v.* = .fromF32((rand.float(f32) - 0.5) * 1.2);

    const kv_items = data.kv_pages.items(BF16);
    for (0..total_pages) |p| {
        for (0..page_size) |t| {
            for (0..2 * num_kv_heads) |ch| {
                for (0..cache_hd) |d| {
                    const idx = ((p * page_size + t) * (2 * num_kv_heads) + ch) * cache_hd + d;
                    kv_items[idx] = if (p == 0 or d >= head_dim)
                        .fromF32(std.math.nan(f32))
                    else
                        .fromF32((rand.float(f32) - 0.5) * 1.2);
                }
            }
        }
    }

    const bt_items = data.block_table.items(i32);
    for (0..batch_size) |s| {
        for (0..pages_per_seq) |p| {
            bt_items[s * pages_per_seq + p] = @intCast(1 + ((s * 37 + p * 7) % (total_pages - 1)));
        }
    }

    const sl_items = data.seq_lens.items(i32);
    const qsl_items = data.query_start_len.items(i32);
    const max_kv: usize = @min(pages_per_seq * page_size, 320);
    var active_q: usize = 0;
    qsl_items[0] = 0;
    for (0..batch_size) |s| {
        const rem_q = num_q_tokens - active_q;
        const q_cnt: usize = if (s + 1 == batch_size) rem_q else if (is_prefill) @max(@as(usize, 1), rem_q / (batch_size - s)) else @min(@as(usize, 1), rem_q);
        active_q += q_cnt;
        qsl_items[s + 1] = @intCast(active_q);
        sl_items[s] = if (q_cnt == 0) 0 else @intCast(@min(max_kv, @max(q_cnt, q_cnt + page_size * 3 + (s % 5) * 19)));
    }

    var bufs: zml.Bufferized(Inputs) = undefined;
    const fields = comptime std.meta.fieldNames(Inputs);
    inline for (fields, 0..) |field, i| {
        errdefer inline for (fields[0..i]) |uploaded| @field(bufs, uploaded).deinit();
        @field(bufs, field) = try .fromSlice(io, platform, @field(data, field));
    }
    defer zml.Buffer.deinitAll(Inputs, &bufs);

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var out_buf: zml.Buffer = undefined;
    runner.run(io, .{bufs}, .{&out_buf}, .{ .wait = true });
    defer out_buf.deinit();

    const actual_slice = try out_buf.toSliceAlloc(arena, io);
    const actual_items = actual_slice.constItems(BF16);

    var cur_s: usize = 0;
    for (0..num_q_tokens) |qi| {
        while (cur_s < batch_size and qi >= @as(usize, @intCast(qsl_items[cur_s + 1]))) cur_s += 1;
        const q_start: usize = @intCast(qsl_items[cur_s]);
        const q_end: usize = @intCast(qsl_items[cur_s + 1]);
        const q_len = q_end - q_start;
        const kv_len: usize = @intCast(sl_items[cur_s]);
        const row_pos: i64 = @as(i64, @intCast(kv_len - q_len)) + @as(i64, @intCast(qi - q_start));

        for (0..num_kv_heads) |hkv| {
            for (0..hg) |g| {
                var max_s: f32 = -std.math.inf(f32);
                const scores = try arena.alloc(f32, kv_len);
                for (0..kv_len) |col| {
                    const col_i: i64 = @intCast(col);
                    const masked = (col_i > row_pos) or (if (sliding_window) |sw| (row_pos - @as(i64, sw) >= col_i) else false);
                    if (masked) {
                        scores[col] = -std.math.inf(f32);
                        continue;
                    }
                    const phys_p: usize = @intCast(bt_items[cur_s * pages_per_seq + col / page_size]);
                    const in_p = col % page_size;
                    const k_off = ((phys_p * page_size + in_p) * (2 * num_kv_heads) + 2 * hkv) * cache_hd;
                    const q_off = ((qi * num_kv_heads + hkv) * hg + g) * head_dim;
                    var dot: f32 = 0;
                    for (0..head_dim) |d| dot += q_items[q_off + d].toF32() * kv_items[k_off + d].toF32();
                    const s_val = dot * sm_scale;
                    scores[col] = s_val;
                    if (s_val > max_s) max_s = s_val;
                }
                var sum_e: f32 = 0;
                var exp_out: [head_dim]f32 = @splat(0);
                for (0..kv_len) |col| {
                    if (std.math.isNegativeInf(scores[col])) continue;
                    const w = @exp(scores[col] - max_s);
                    sum_e += w;
                    const phys_p: usize = @intCast(bt_items[cur_s * pages_per_seq + col / page_size]);
                    const in_p = col % page_size;
                    const v_off = ((phys_p * page_size + in_p) * (2 * num_kv_heads) + 2 * hkv + 1) * cache_hd;
                    for (0..head_dim) |d| exp_out[d] += w * kv_items[v_off + d].toF32();
                }
                for (0..head_dim) |d| exp_out[d] /= sum_e;

                const out_off = ((qi * num_kv_heads + hkv) * hg + g) * head_dim;
                for (0..head_dim) |d| {
                    const got = actual_items[out_off + d].toF32();
                    try std.testing.expect(!std.math.isNan(got));
                    try std.testing.expectApproxEqAbs(exp_out[d], got, 2.5e-2);
                }
            }
        }
    }
}

test "mosaic_tpu ragged paged attention Gemma4 shapes, sliding skip, and HBM page_indices" {
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;

    // Gemma 4 sliding prefill (head_dim=256, stride=1, sliding_window=128, multi-page KV block, Q block=128).
    try expectTpuRaggedAttentionParity(platform, 256, 1, 1, 2, 256, 16, 32, 128, true);
    // Gemma 4 full prefill (head_dim=512, stride=1, causal block skip, Q block=128).
    try expectTpuRaggedAttentionParity(platform, 256, 2, 1, 2, 512, 16, 32, null, true);
    // Multi-KV-head head_dim=256 (stride > 1 chunked stridedLoadShape).
    try expectTpuRaggedAttentionParity(platform, 64, 2, 2, 2, 256, 16, 24, 96, true);
    // Large block_table (> 256 KiB -> page_indices_in_hbm = true, 64x2048 i32 = 512 KiB) decode + prefill.
    try expectTpuRaggedAttentionParity(platform, 64, 64, 1, 2, 512, 16, 2048, null, false);
    try expectTpuRaggedAttentionParity(platform, 128, 64, 1, 2, 256, 16, 2048, 128, true);
}

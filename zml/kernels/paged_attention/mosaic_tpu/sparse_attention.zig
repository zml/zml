//! Native Mosaic TPU (`core_type = .tc`) Sparse Paged Attention (`.mask = .indices`) operating
//! directly on ZML's fused `.dense` KV cache `[total_num_pages, page_size, 2 * num_kv_heads, head_dim]`
//! with ZERO layout copies or reshapes of `kv_pages`.
//!
//! Two specialized execution paths share the exact same 4D `kv_pages` HBM layout:
//! 1. `DecodeKernel` (per-query dense token packing):
//!    - Scans each active query's `indices[q, 0..topk]` in SMEM, coalescing contiguous in-page runs
//!      directly from 4D `kv_pages[phys_page, t_start : t_start + run_len, :, :]` into double-buffered
//!      VMEM `kv_buf`. Preserves exact duplicate index weights, exits early at `total_active_q`, and
//!      avoids scanning inactive padding rows.
//! 2. `PrefillGroupedKernel` (Grouped-Q bitmap FlashAttention, used when `num_q_tokens > max_num_seqs`
//!    and no query has duplicate indices — verified via exact `popcnt` check with automatic fallback
//!    to `DecodeKernel` if duplicates exist):
//!    - Scatters valid `indices` into a compact 1-bit-per-key bitmap `[num_q_blocks, q_blk, kv_words]`
//!      (auto-offloaded to SparseCore) plus a per-Q-block active KV-tile table.
//!    - Processes `q_blk` queries (`q_rows = q_blk * hg = 128` MXU rows) simultaneously over only the
//!      active `kv_tile`-token KV blocks using full-page DMAs directly from 4D `kv_pages`, sharing
//!      KV HBM reads across all queries in the group and filling the 128x128/256 MXU.
const std = @import("std");

const mlir = @import("mlir");
const mtt = @import("dsl/mosaic_tpu/builder");
const stdx = @import("stdx");
const zml = @import("zml/core");

const LANES: i64 = 128;
const kDyn: i64 = std.math.minInt(i64);

pub const DecodeCfg = struct {
    num_q_tokens: i64,
    num_kv_heads: i64,
    hg: i64,
    hg_pad: i64,
    head_dim: i64,
    total_num_pages: i64,
    page_size: i64,
    max_num_seqs: i64,
    topk: i64,
    topk_pad: i64,
    kv_tile: i64,
    q_dtype: mtt.DType,
    kv_dtype: mtt.DType,
    sm_scale: f32,
    compacted_runs: bool = false,

    pub fn totalSlots(self: DecodeCfg) i64 {
        return self.total_num_pages * self.page_size;
    }
    pub fn kvPacking(self: DecodeCfg) i64 {
        return kvPackingOf(self.kv_dtype);
    }
    pub fn kvFlatRows(self: DecodeCfg) i64 {
        return self.kv_tile * 2 * self.num_kv_heads;
    }
    pub fn kvFlatI32Rows(self: DecodeCfg) i64 {
        return @divExact(self.kvFlatRows(), self.kvPacking());
    }
};

pub const PrefillCfg = struct {
    num_q_blocks: i64,
    q_blk: i64,
    q_rows: i64,
    num_kv_heads: i64,
    hg: i64,
    head_dim: i64,
    total_num_pages: i64,
    page_size: i64,
    pages_per_kv_tile: i64,
    kv_tile: i64,
    words_per_kv_tile: i64,
    kv_words_pad: i64,
    num_kv_tiles_pad: i64,
    max_num_seqs: i64,
    pages_per_seq: i64,
    pages_per_seq_pad: i64,
    q_dtype: mtt.DType,
    kv_dtype: mtt.DType,
    sm_scale: f32,

    pub fn kvPacking(self: PrefillCfg) i64 {
        return kvPackingOf(self.kv_dtype);
    }
    pub fn kvFlatRows(self: PrefillCfg) i64 {
        return self.kv_tile * 2 * self.num_kv_heads;
    }
    pub fn kvFlatI32Rows(self: PrefillCfg) i64 {
        return @divExact(self.kvFlatRows(), self.kvPacking());
    }
};

fn kvPackingOf(dt: mtt.DType) i64 {
    return switch (dt) {
        .f32 => 1,
        .bf16, .f16 => 2,
        else => stdx.debug.panic("sparse_attention: unsupported kv_dtype {s}", .{@tagName(dt)}),
    };
}

pub const DecodeKernel = zml.kernel.mosaic_tpu.Kernel(DecodeCfg, .{
    .name = "sparse_paged_attention_decode_kernel",
    .inputs = &.{ "query_start_len", "q", "kv_pages", "phys_slot", "run_len", "run_meta" },
    .outputs = &.{"o"},
    .run = runDecode,
});

pub const PrepareRunsScCfg = struct {
    num_q_tokens: i64,
    topk: i64,
    topk_pad: i64,
    total_num_pages: i64,
    page_size: i64,
    max_num_seqs: i64,
    seqs_pad: i64,
    qsl_pad: i64,
    pages_per_seq: i64,
    pages_per_seq_pad: i64,
    num_cores: i64 = 2,
    num_subcores: i64 = 16,
    lanes: i64 = 16,
};

pub const PrepareRunsScKernel = zml.kernel.mosaic_tpu.Kernel(PrepareRunsScCfg, .{
    .name = "sparse_paged_attention_prepare_runs_sc",
    .inputs = &.{ "indices", "block_table", "seq_lens", "query_start_len" },
    .outputs = &.{ "run_phys", "run_len", "run_meta" },
    .run = runPrepareRunsSc,
});

pub const GatherKvScCfg = struct {
    q_offset: i64,
    wave_q: i64,
    total_q_tokens: i64,
    num_kv_heads: i64,
    head_dim: i64,
    total_num_pages: i64,
    page_size: i64,
    topk: i64,
    topk_pad: i64,
    kv_dtype: mtt.DType,
    max_num_seqs: i64,
    seqs_pad: i64,
    qsl_pad: i64,
    pages_per_seq: i64,
    pages_per_seq_pad: i64,
    num_cores: i64 = 2,
    num_subcores: i64 = 16,
    lanes: i64 = 16,
    slots: i64 = 3,
    streams: i64 = 4,

    pub fn totalSlots(self: GatherKvScCfg) i64 {
        return self.total_num_pages * self.page_size;
    }
    pub fn chunksPerHead(self: GatherKvScCfg) i64 {
        return @divExact(self.head_dim, LANES);
    }
    pub fn stepTokens(self: GatherKvScCfg) i64 {
        return self.streams * self.lanes;
    }
};

pub const GatherKvScKernel = zml.kernel.mosaic_tpu.Kernel(GatherKvScCfg, .{
    .name = "sparse_paged_attention_gather_kv_sc",
    .inputs = &.{ "kv_pages", "indices", "block_table", "seq_lens", "query_start_len" },
    .outputs = &.{ "gathered_kv", "run_meta" },
    .run = runGatherKvSc,
});

pub const DecodeContiguousCfg = struct {
    q_offset: i64,
    wave_q: i64,
    total_q_tokens: i64,
    num_kv_heads: i64,
    hg: i64,
    hg_pad: i64,
    head_dim: i64,
    max_num_seqs: i64,
    topk: i64,
    topk_pad: i64,
    kv_tile: i64,
    max_wave_tiles: i64,
    q_dtype: mtt.DType,
    kv_dtype: mtt.DType,
    sm_scale: f32,
    num_stages: i64 = 4,

    pub fn chunksPerHead(self: DecodeContiguousCfg) i64 {
        return @divExact(self.head_dim, LANES);
    }
};

pub const DecodeContiguousKernel = zml.kernel.mosaic_tpu.Kernel(DecodeContiguousCfg, .{
    .name = "sparse_paged_attention_decode_contig_kernel",
    .inputs = &.{ "query_start_len", "run_meta", "q", "gathered_kv" },
    .outputs = &.{"o"},
    .run = runDecodeContiguous,
});

pub const PrefillKernel = zml.kernel.mosaic_tpu.Kernel(PrefillCfg, .{
    .name = "sparse_paged_attention_prefill_kernel",
    .inputs = &.{ "kv_lens", "query_start_len", "block_table", "q", "kv_pages", "key_bits", "tile_active" },
    .outputs = &.{"o"},
    .run = runPrefill,
});

pub const BuildBitmapScCfg = struct {
    num_q_tokens: i64,
    num_q_pad: i64,
    blk_rows: i64 = 4,
    topk: i64,
    topk_pad: i64,
    kv_words_pad: i64,
    words_per_kv_tile: i64,
    num_kv_tiles_pad: i64,
    max_num_seqs: i64,
    seqs_pad: i64,
    qsl_pad: i64,
    num_cores: i64 = 2,
    num_subcores: i64 = 16,
    lanes: i64 = 16,
};

pub const BuildBitmapScKernel = zml.kernel.mosaic_tpu.Kernel(BuildBitmapScCfg, .{
    .name = "sparse_paged_attention_build_bitmap_sc",
    .inputs = &.{ "indices", "seq_lens", "query_start_len" },
    .outputs = &.{ "key_bits", "sub_tile_active", "dup_flags" },
    .run = runBuildBitmapSc,
});

fn bitwiseOrScatter(values: zml.ops.ScatterArgs) struct { zml.Tensor } {
    return .{values.input.logical(.OR, values.update)};
}

pub fn call(
    q: zml.Tensor, // [num_q_tokens, num_kv_heads, hg, head_dim_aligned]
    kv_pages: zml.Tensor, // [total_num_pages, page_size, 2 * num_kv_heads, head_dim_aligned]
    indices: zml.Tensor, // [num_q_tokens, topk] i32
    seq_lens: zml.Tensor, // [max_num_seqs] i32
    block_table: zml.Tensor, // [max_num_seqs, pages_per_seq] i32
    query_start_len: zml.Tensor, // [max_num_seqs + 1] i32
    sm_scale: f32,
) zml.Tensor {
    const num_q_tokens = q.dim(0);
    const num_kv_heads = q.dim(1);
    const head_dim = q.dim(3);
    const page_size = kv_pages.dim(1);
    const combined_kv_heads = kv_pages.dim(2);
    const topk = indices.dim(1);
    const max_num_seqs = block_table.dim(0);
    const pages_per_seq = block_table.dim(1);

    stdx.debug.assert(combined_kv_heads == 2 * num_kv_heads, "sparse_attention: expected 2 * hkv ({d}), got {d}", .{ 2 * num_kv_heads, combined_kv_heads });
    stdx.debug.assert(kv_pages.dim(3) == head_dim and @mod(head_dim, LANES) == 0, "sparse_attention: head_dim ({d}) must be a multiple of 128 and match kv_pages", .{head_dim});
    stdx.debug.assert(indices.dim(0) == num_q_tokens, "sparse_attention: indices row count ({d}) must match q ({d})", .{ indices.dim(0), num_q_tokens });

    if (num_q_tokens == 0 or topk == 0) {
        return zml.Tensor.zeroes(q.shape());
    }

    const kv_tile_prefill: i64 = @max(@as(i64, 128), page_size);
    const max_seqlen_k = pages_per_seq * page_size;
    // Use Grouped-Q bitmap prefill whenever there are more query tokens than sequences
    // (prefill / chunked prefill), with an exact runtime popcnt guard for duplicate indices.
    const can_grouped_prefill = (num_q_tokens > max_num_seqs) and
        (num_q_tokens >= 8) and
        (max_seqlen_k > 0) and
        (@mod(kv_tile_prefill, page_size) == 0) and
        (@mod(kv_tile_prefill, LANES) == 0);

    if (!can_grouped_prefill) {
        return callDecode(q, kv_pages, indices, seq_lens, block_table, query_start_len, sm_scale);
    }

    const idx_i32 = if (indices.dtype() == .i32) indices else indices.convert(.i32);
    const sl_i32_all = if (seq_lens.dtype() == .i32) seq_lens else seq_lens.convert(.i32);
    const qsl_i32_all = if (query_start_len.dtype() == .i32) query_start_len else query_start_len.convert(.i32);

    // In mixed prefill+decode batches, `PrefillGroupedKernel` packs `q_blk` tokens (up to 64)
    // per Q-block and scans the union of active KV tiles per overlapping sequence, causing each
    // 1-token decode sequence to run full `[q_rows, kv_tile]` FlashAttention over all its KV tiles.
    // Route single-token sequences (`q_len == 1`) through the fast compact `callDecode` path
    // (`[max_num_seqs]` static shape) and keep `PrefillGroupedKernel` purely for multi-token prefill.
    const split_single_q = max_num_seqs >= 2;
    const is_single_q_opt: ?zml.Tensor, const q_start_opt: ?zml.Tensor, const pf_seq_lens: zml.Tensor, const dec_out_opt: ?zml.Tensor = if (split_single_q) blk_split: {
        const qsl_t = qsl_i32_all.withTags(.{.e});
        const q_start = qsl_t.slice(.e, .{ .end = max_num_seqs }).rename(.{ .e = .s });
        const q_end = qsl_t.slice(.e, .{ .start = 1 }).rename(.{ .e = .s });
        const q_len = q_end.sub(q_start);
        const sl_t = sl_i32_all.withTags(.{.s});
        const is_single = q_len.cmp(.EQ, .scalar(1, .i32))
            .logical(.AND, q_start.cmp(.GE, .scalar(0, .i32)))
            .logical(.AND, q_start.cmp(.LT, .scalar(@as(i32, @intCast(num_q_tokens)), .i32)))
            .logical(.AND, sl_t.cmp(.GT, .scalar(0, .i32)));
        const zeros_s = zml.Tensor.zeroes(sl_t.shape());
        const sl_pf = is_single.select(zeros_s, sl_t);
        const sl_dec = is_single.select(sl_t, zeros_s);
        const safe_row = is_single.select(q_start, zeros_s);
        const q_dec = q.withTags(.{ .b, .hkv, .hg, .hd })
            .gather(.{ .b = safe_row }, .{})
            .rename(.{ .s = .b });
        const idx_dec = idx_i32.withTags(.{ .b, .topk })
            .gather(.{ .b = safe_row }, .{})
            .rename(.{ .s = .b });
        const qsl_dec = zml.Tensor.iota(.init(.{ .e = max_num_seqs + 1 }, .i32), .e);
        const out_dec = callDecode(q_dec, kv_pages, idx_dec, sl_dec, block_table, qsl_dec, sm_scale);
        break :blk_split .{ is_single, q_start, sl_pf, out_dec };
    } else .{ null, null, sl_i32_all, null };

    const num_kv_tiles = @divCeil(max_seqlen_k, kv_tile_prefill);
    const words_per_kv_tile = @divExact(kv_tile_prefill, 32);
    const kv_words_pad = std.mem.alignForward(i64, num_kv_tiles * words_per_kv_tile, LANES);

    const hg = q.dim(2);
    const q_blk: i64 = prefillQBlk(hg);
    const num_q_pad = @divCeil(num_q_tokens, q_blk) * q_blk;
    const topk_pad = std.mem.alignForward(i64, topk, LANES);
    const platform = zml.Compiler.current().platform;
    const cap = if (platform.target == .tpu) zml.platform.tpu.computeCapability(platform) else .v7x;
    const num_kv_tiles_raw = @divExact(kv_words_pad, words_per_kv_tile);
    const num_kv_tiles_pad = std.mem.alignForward(i64, num_kv_tiles_raw, LANES);
    const sc_blk_rows: i64 = 4;
    const seqs_pad_sc = std.mem.alignForward(i64, max_num_seqs, 16);
    const qsl_pad_sc = std.mem.alignForward(i64, max_num_seqs + 1, 16);
    const sc_bitmap_vmem_words = sc_blk_rows * topk_pad + sc_blk_rows * kv_words_pad + num_kv_tiles_pad + seqs_pad_sc + qsl_pad_sc + 16;
    const use_sc_bitmap = (cap == .v7 or cap == .v7x) and sc_bitmap_vmem_words <= 112 * 1024 and
        words_per_kv_tile <= 16 and (words_per_kv_tile & (words_per_kv_tile - 1)) == 0 and
        @mod(kv_words_pad, 16 * words_per_kv_tile) == 0;

    const key_bits_raw, const sub_tile_active_opt, const no_dups = if (use_sc_bitmap) blk_sc: {
        const seqs_pad = std.mem.alignForward(i64, max_num_seqs, 16);
        const qsl_pad = std.mem.alignForward(i64, max_num_seqs + 1, 16);
        const idx_pad_q = if (num_q_pad > num_q_tokens or topk_pad > topk)
            idx_i32.withTags(.{ .b, .topk }).pad(-1, .{
                .b = zml.Tensor.Pad{ .high = num_q_pad - num_q_tokens },
                .topk = zml.Tensor.Pad{ .high = topk_pad - topk },
            })
        else
            idx_i32.withTags(.{ .b, .topk });
        const sl_pad = if (seqs_pad > max_num_seqs)
            pf_seq_lens.withTags(.{.s}).pad(0, .{ .s = zml.Tensor.Pad{ .high = seqs_pad - max_num_seqs } })
        else
            pf_seq_lens.withTags(.{.s});
        const qsl_padded = if (qsl_pad > max_num_seqs + 1)
            qsl_i32_all.withTags(.{.e}).pad(0, .{ .e = zml.Tensor.Pad{ .high = qsl_pad - (max_num_seqs + 1) } })
        else
            qsl_i32_all.withTags(.{.e});
        const sc_cfg: BuildBitmapScCfg = .{
            .num_q_tokens = num_q_tokens,
            .num_q_pad = num_q_pad,
            .blk_rows = sc_blk_rows,
            .topk = topk,
            .topk_pad = topk_pad,
            .kv_words_pad = kv_words_pad,
            .words_per_kv_tile = words_per_kv_tile,
            .num_kv_tiles_pad = num_kv_tiles_pad,
            .max_num_seqs = max_num_seqs,
            .seqs_pad = seqs_pad,
            .qsl_pad = qsl_pad,
        };
        const num_sub_blks = @divExact(num_q_pad, sc_blk_rows);
        const dup_len = sc_cfg.num_cores * sc_cfg.num_subcores * sc_cfg.lanes;
        const sc_out = BuildBitmapScKernel.call(
            .{
                .indices = idx_pad_q,
                .seq_lens = sl_pad,
                .query_start_len = qsl_padded,
            },
            .{
                .key_bits = zml.Shape.init(.{ .b = num_q_pad, .w = kv_words_pad }, .i32),
                .sub_tile_active = zml.Shape.init(.{ .sb = num_sub_blks, .t = num_kv_tiles_pad }, .i32),
                .dup_flags = zml.Shape.init(.{ .u = dup_len }, .i32),
            },
            .{
                .cfg = sc_cfg,
                .extras = .{
                    .device_type = .sparsecore,
                    .tiling = .compact,
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{ .hbm, .hbm, .hbm },
                    .disable_bounds_checks = true,
                    .disable_semaphore_checks = true,
                },
            },
        );
        const nd = sc_out.dup_flags.cmp(.EQ, .scalar(0, .i32)).all(.u).squeeze(.u);
        break :blk_sc .{ sc_out.key_bits, @as(?zml.Tensor, sc_out.sub_tile_active), nd };
    } else blk_tc: {
        // Fallback bitmap construction via StableHLO scatter on non-SC targets or >128k context.
        const q_iota = zml.Tensor.iota(.init(.{ .b = num_q_tokens }, .i32), .b);
        const seq_ends = qsl_i32_all.withTags(.{.e}).slice(.e, .{ .start = 1 });
        const q_seq_idx = q_iota.broad(.init(.{ .b = num_q_tokens, .e = max_num_seqs }, .i32))
            .cmp(.GE, seq_ends.broad(.init(.{ .b = num_q_tokens, .e = max_num_seqs }, .i32)))
            .convert(.i32)
            .sum(.e)
            .squeeze(.e);
        const q_active = q_seq_idx.cmp(.LT, .scalar(max_num_seqs, .i32));
        const safe_seq = q_seq_idx.minimum(.scalar(max_num_seqs - 1, .i32));
        const q_seq_len = pf_seq_lens.withTags(.{.s}).gather(.{ .s = safe_seq }, .{}).mask(q_active, 0);

        const idx_t = idx_i32.withTags(.{ .b, .topk });
        const valid = idx_t.cmp(.GE, .scalar(0, .i32))
            .logical(.AND, idx_t.cmp(.LT, q_seq_len.broad(idx_t.shape())));
        const word_idx = idx_t.divByConst(32).mask(valid, @as(i32, @intCast(kv_words_pad)));
        const bit_shift = idx_t.remainderConst(32).mask(valid, 0);
        const bit_val = zml.Tensor.scalar(@as(i32, 1), .i32).broad(idx_t.shape()).shiftLeft(bit_shift).mask(valid, 0);
        const kb = zml.Tensor.zeroes(.init(.{ .b = num_q_tokens, .w = kv_words_pad }, .i32))
            .scatterSlices(.{ .w = word_idx }, bit_val, .{
            .update_fn = bitwiseOrScatter,
            .indices_are_unique = false,
        });

        const valid_cnt = valid.convert(.i32).sum(.topk).squeeze(.topk);
        const unique_cnt = kb.popcnt().sum(.w).squeeze(.w);
        const nd = unique_cnt.cmp(.EQ, valid_cnt).all(.b).squeeze(.b);
        break :blk_tc .{ kb, @as(?zml.Tensor, null), nd };
    };

    const BranchCtx = struct {
        q: zml.Tensor,
        kv_pages: zml.Tensor,
        indices: zml.Tensor,
        key_bits_raw: zml.Tensor,
        sub_tile_active: ?zml.Tensor,
        seq_lens: zml.Tensor,
        block_table: zml.Tensor,
        query_start_len: zml.Tensor,
        sm_scale: f32,
        kv_tile: i64,
        kv_words_pad: i64,

        pub fn onTrue(self: @This()) zml.Tensor {
            return callPrefillGrouped(
                self.q,
                self.kv_pages,
                self.key_bits_raw,
                self.sub_tile_active,
                self.seq_lens,
                self.block_table,
                self.query_start_len,
                self.sm_scale,
                self.kv_tile,
                self.kv_words_pad,
            );
        }

        pub fn onFalse(self: @This()) zml.Tensor {
            return callDecode(
                self.q,
                self.kv_pages,
                self.indices,
                self.seq_lens,
                self.block_table,
                self.query_start_len,
                self.sm_scale,
            );
        }
    };
    const out_pf = zml.ops.@"if"(BranchCtx, .{
        .q = q,
        .kv_pages = kv_pages,
        .indices = idx_i32,
        .key_bits_raw = key_bits_raw,
        .sub_tile_active = sub_tile_active_opt,
        .seq_lens = pf_seq_lens,
        .block_table = block_table,
        .query_start_len = qsl_i32_all,
        .sm_scale = sm_scale,
        .kv_tile = kv_tile_prefill,
        .kv_words_pad = kv_words_pad,
    }, no_dups);

    if (dec_out_opt) |out_dec| {
        const oob_rows = zml.Tensor.iota(.init(.{ .s = max_num_seqs }, .i32), .s).addConstant(@as(i32, @intCast(num_q_tokens)));
        const scatter_rows = is_single_q_opt.?.select(q_start_opt.?, oob_rows);
        return out_pf.withTags(.{ .b, .hkv, .hg, .hd })
            .scatterSlices(.{ .b = scatter_rows }, out_dec.withTags(.{ .s, .hkv, .hg, .hd }), .{
                .indices_are_unique = true,
                .update_fn = zml.Tensor.ScatterOpts.override,
            })
            .withTags(q.shape().tags());
    }
    return out_pf;
}

fn callDecode(
    q: zml.Tensor,
    kv_pages: zml.Tensor,
    indices: zml.Tensor,
    seq_lens: zml.Tensor,
    block_table: zml.Tensor,
    query_start_len: zml.Tensor,
    sm_scale: f32,
) zml.Tensor {
    const num_q_tokens = q.dim(0);
    const num_kv_heads = q.dim(1);
    const hg = q.dim(2);
    const head_dim = q.dim(3);
    const total_num_pages = kv_pages.dim(0);
    const page_size = kv_pages.dim(1);
    const topk = indices.dim(1);
    const max_num_seqs = block_table.dim(0);
    const pages_per_seq = block_table.dim(1);

    const q_dtype = mttDtype(q.dtype());
    const kv_dtype = mttDtype(kv_pages.dtype());
    const tile_rows_q: i64 = if (q_dtype == .f32) 8 else 16;
    const hg_pad = std.mem.alignForward(i64, hg, tile_rows_q);

    const topk_pad = std.mem.alignForward(i64, topk, LANES);
    const kv_tile: i64 = blk_kt: {
        if (topk <= 128) break :blk_kt 128;
        if (topk <= 256) break :blk_kt 256;
        const bytes_512 = 2 * 512 * 2 * num_kv_heads * head_dim * @divExact(@as(i64, 4), kvPackingOf(kv_dtype));
        break :blk_kt if (bytes_512 <= 8 * 1024 * 1024) 512 else 256;
    };

    const q_pad = if (hg_pad > hg)
        q.withTags(.{ .b, .hkv, .hg, .hd }).pad(0, .{ .hg = zml.Tensor.Pad{ .high = hg_pad - hg } })
    else
        q;
    const idx_i32 = if (indices.dtype() == .i32) indices else indices.convert(.i32);
    const idx_pad = (if (topk_pad > topk)
        idx_i32.withTags(.{ .b, .topk }).pad(-1, .{ .topk = zml.Tensor.Pad{ .high = topk_pad - topk } })
    else
        idx_i32.withTags(.{ .b, .topk }));
    const bt_i32 = if (block_table.dtype() == .i32) block_table else block_table.convert(.i32);

    const sl_i32 = if (seq_lens.dtype() == .i32) seq_lens else seq_lens.convert(.i32);
    const qsl_i32 = if (query_start_len.dtype() == .i32) query_start_len else query_start_len.convert(.i32);
    const pages_per_seq_pad = std.mem.alignForward(i64, pages_per_seq, LANES);
    const seqs_pad = std.mem.alignForward(i64, max_num_seqs, LANES);
    const qsl_pad = std.mem.alignForward(i64, max_num_seqs + 1, LANES);

    const platform = zml.Compiler.current().platform;
    const cap = if (platform.target == .tpu) zml.platform.tpu.computeCapability(platform) else .v7x;
    const sc_vmem_words = 3 * topk_pad + pages_per_seq_pad + seqs_pad + qsl_pad + LANES;
    const use_sc_runs = (cap == .v7 or cap == .v7x) and (sc_vmem_words <= 112 * 1024);

    // For batched decode (bs >= 16) on TPU7x with 16-bit KV and 1 local KV head (Qwen4 TP=8),
    // offload scattered KV gathering to all 32 SparseCore subcores (3-slot x 4-stream indirect DMA,
    // zero VPU repacking) and overlap waves with a 4-stage contiguous TensorCore attention kernel.
    const chunks_per_head = @divExact(head_dim, LANES);
    const sc_gather_slots: i64 = if (chunks_per_head <= 2) 3 else 2;
    const sc_gather_vmem_words = sc_gather_slots * chunks_per_head * 4 * 16 * LANES + 2 * topk_pad + pages_per_seq_pad + seqs_pad + qsl_pad + LANES;
    const wave_size: i64 = if (num_q_tokens >= 32) 16 else if (num_q_tokens >= 16) 8 else 4;
    const n_waves_i64 = @divCeil(num_q_tokens, wave_size);
    const max_tiles_per_q = @divCeil(topk, kv_tile);
    const max_wave_tiles = wave_size * max_tiles_per_q;
    const tc_io_bytes = wave_size * num_kv_heads * hg_pad * head_dim * @divExact(@as(i64, 4), kvPackingOf(q_dtype));
    const can_sc_gather = (cap == .v7 or cap == .v7x) and
        (kv_dtype == .bf16 or kv_dtype == .f16) and
        (num_kv_heads == 1) and
        (chunks_per_head <= 4) and
        (num_q_tokens >= 8) and
        (topk >= 256) and
        (n_waves_i64 <= 8) and
        (sc_gather_vmem_words <= 112 * 1024) and
        (max_wave_tiles <= 4096) and
        (tc_io_bytes <= 4 * 1024 * 1024);

    if (can_sc_gather) {
        return callDecodeScGather(
            q_pad,
            kv_pages,
            idx_pad,
            sl_i32,
            bt_i32,
            qsl_i32,
            sm_scale,
            hg,
            hg_pad,
            topk,
            topk_pad,
            kv_tile,
            q_dtype,
            kv_dtype,
            wave_size,
            sc_gather_slots,
        );
    }

    const phys_slot, const run_len, const run_meta = if (use_sc_runs) blk_sc: {
        const bt_pad = if (pages_per_seq_pad > pages_per_seq)
            bt_i32.withTags(.{ .s, .p }).pad(0, .{ .p = zml.Tensor.Pad{ .high = pages_per_seq_pad - pages_per_seq } })
        else
            bt_i32;
        const sl_pad = if (seqs_pad > max_num_seqs)
            sl_i32.withTags(.{.s}).pad(0, .{ .s = zml.Tensor.Pad{ .high = seqs_pad - max_num_seqs } })
        else
            sl_i32.withTags(.{.s});
        const qsl_padded = if (qsl_pad > max_num_seqs + 1)
            qsl_i32.withTags(.{.e}).pad(0, .{ .e = zml.Tensor.Pad{ .high = qsl_pad - (max_num_seqs + 1) } })
        else
            qsl_i32.withTags(.{.e});
        const sc_cfg: PrepareRunsScCfg = .{
            .num_q_tokens = num_q_tokens,
            .topk = topk,
            .topk_pad = topk_pad,
            .total_num_pages = total_num_pages,
            .page_size = page_size,
            .max_num_seqs = max_num_seqs,
            .seqs_pad = seqs_pad,
            .qsl_pad = qsl_pad,
            .pages_per_seq = pages_per_seq,
            .pages_per_seq_pad = pages_per_seq_pad,
        };
        const sc_out = PrepareRunsScKernel.call(
            .{
                .indices = idx_pad,
                .block_table = bt_pad,
                .seq_lens = sl_pad,
                .query_start_len = qsl_padded,
            },
            .{
                .run_phys = zml.Shape.init(.{ .b = num_q_tokens, .topk = topk_pad }, .i32),
                .run_len = zml.Shape.init(.{ .b = num_q_tokens, .topk = topk_pad }, .i32),
                .run_meta = zml.Shape.init(.{ .b = num_q_tokens, .m = LANES }, .i32),
            },
            .{
                .cfg = sc_cfg,
                .extras = .{
                    .device_type = .sparsecore,
                    .tiling = .compact,
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{ .hbm, .hbm, .hbm },
                    .disable_bounds_checks = true,
                    .disable_semaphore_checks = true,
                    .needs_layout_passes = false,
                },
            },
        );
        break :blk_sc .{ sc_out.run_phys, sc_out.run_len, sc_out.run_meta };
    } else blk_tc: {
        // Fallback for non-v7x TPUs or oversized VMEM shapes: VPU gather + suffix-doubling.
        const q_iota = zml.Tensor.iota(.init(.{ .b = num_q_tokens }, .i32), .b);
        const seq_ends = qsl_i32.withTags(.{.e}).slice(.e, .{ .start = 1 });
        const q_seq_idx = q_iota.broad(.init(.{ .b = num_q_tokens, .e = max_num_seqs }, .i32))
            .cmp(.GE, seq_ends.broad(.init(.{ .b = num_q_tokens, .e = max_num_seqs }, .i32)))
            .convert(.i32)
            .sum(.e)
            .squeeze(.e);
        const q_active = q_seq_idx.cmp(.LT, .scalar(max_num_seqs, .i32));
        const safe_seq = q_seq_idx.minimum(.scalar(max_num_seqs - 1, .i32));
        const q_seq_len = sl_i32.withTags(.{.s}).gather(.{ .s = safe_seq }, .{}).mask(q_active, 0);

        const is_valid = idx_pad.cmp(.GE, .scalar(0, .i32))
            .logical(.AND, idx_pad.cmp(.LT, q_seq_len.broad(idx_pad.shape())));
        const safe_idx = is_valid.select(idx_pad, zml.Tensor.zeroes(idx_pad.shape()));
        const log_page = safe_idx.divByConst(page_size).minimum(.scalar(@as(i32, @intCast(pages_per_seq - 1)), .i32));
        const in_page = safe_idx.remainderConst(page_size);
        const phys_page = bt_i32.withTags(.{ .s, .p })
            .gather(.{ .s = safe_seq.broad(log_page.shape()), .p = log_page }, .{})
            .maximum(.scalar(0, .i32))
            .minimum(.scalar(@as(i32, @intCast(total_num_pages - 1)), .i32));
        const ps = is_valid.select(phys_page.scale(page_size).add(in_page), zml.Tensor.scalar(@as(i32, -1), .i32).broad(idx_pad.shape()));

        const next_slot = zml.Tensor.concatenate(&.{
            ps.slice(.topk, .{ .start = 1 }),
            zml.Tensor.scalar(@as(i32, -2), .i32).broad(.init(.{ .b = num_q_tokens, .topk = 1 }, .i32)),
        }, .topk);
        const next_valid = next_slot.cmp(.GE, .scalar(0, .i32));
        const next_is_neg1 = next_slot.cmp(.EQ, .scalar(-1, .i32));
        const valid_link = next_valid.logical(.AND, next_slot.cmp(.EQ, ps.addConstant(1)));
        var link = is_valid.select(valid_link, next_is_neg1);
        var run_len_mag = zml.Tensor.scalar(@as(i32, 1), .i32).broad(ps.shape());

        var stride: i64 = 1;
        while (stride < kv_tile and stride < topk_pad) : (stride *= 2) {
            const len_shifted = run_len_mag.slice(.topk, .{ .start = stride }).pad(0, .{ .topk = zml.Tensor.Pad{ .high = stride } });
            const link_shifted = link.slice(.topk, .{ .start = stride }).pad(false, .{ .topk = zml.Tensor.Pad{ .high = stride } });
            run_len_mag = link.select(run_len_mag.add(len_shifted), run_len_mag);
            link = link.logical(.AND, link_shifted);
        }
        const rl = is_valid.select(run_len_mag, run_len_mag.negate());
        const dummy_meta = zml.Tensor.zeroes(.init(.{ .b = num_q_tokens, .m = LANES }, .i32));
        break :blk_tc .{ ps, rl, dummy_meta };
    };

    const cfg: DecodeCfg = .{
        .num_q_tokens = num_q_tokens,
        .num_kv_heads = num_kv_heads,
        .hg = hg,
        .hg_pad = hg_pad,
        .head_dim = head_dim,
        .total_num_pages = total_num_pages,
        .page_size = page_size,
        .max_num_seqs = max_num_seqs,
        .topk = topk,
        .topk_pad = topk_pad,
        .kv_tile = kv_tile,
        .q_dtype = q_dtype,
        .kv_dtype = kv_dtype,
        .sm_scale = sm_scale,
        .compacted_runs = use_sc_runs,
    };

    const mlir_ctx = zml.Compiler.current().mlir_ctx;
    const out = DecodeKernel.call(
        .{
            .query_start_len = qsl_i32,
            .q = q_pad,
            .kv_pages = kv_pages,
            .phys_slot = phys_slot,
            .run_len = run_len,
            .run_meta = run_meta,
        },
        .{ .o = q_pad.shape() },
        .{
            .cfg = cfg,
            .extras = .{
                .device_type = .tc,
                .disable_bounds_checks = true,
                .input_memory_spaces = &.{ null, .hbm, .hbm, .hbm, .hbm, .hbm },
                .output_memory_spaces = &.{.hbm},
                .additional_attributes = &.{
                    .named(mlir_ctx, "kernel_name", .string(mlir_ctx, "sparse_paged_attention_decode_kernel")),
                },
            },
        },
    ).o;

    const tagged = out.withTags(.{ .b, .hkv, .hg, .hd });
    return if (hg_pad > hg) tagged.slice(.hg, .{ .end = hg }) else tagged;
}

fn schedulingGroupAttr(id: i32) mlir.NamedAttribute {
    const mlir_ctx = zml.Compiler.current().mlir_ctx;
    var num_buf: [24]u8 = undefined;
    const id_str = std.fmt.bufPrint(&num_buf, "{d}", .{id}) catch unreachable;
    return .named(mlir_ctx, "mhlo.frontend_attributes", .dict(mlir_ctx, &.{
        .named(mlir_ctx, "_scheduling_group_id", .string(mlir_ctx, id_str)),
    }));
}

fn callDecodeScGather(
    q_pad: zml.Tensor, // [num_q_tokens, 1, hg_pad, head_dim]
    kv_pages: zml.Tensor, // [total_num_pages, page_size, 2, head_dim]
    idx_pad: zml.Tensor, // [num_q_tokens, topk_pad] i32
    sl_i32: zml.Tensor, // [max_num_seqs] i32
    bt_i32: zml.Tensor, // [max_num_seqs, pages_per_seq] i32
    qsl_i32: zml.Tensor, // [max_num_seqs + 1] i32
    sm_scale: f32,
    hg: i64,
    hg_pad: i64,
    topk: i64,
    topk_pad: i64,
    kv_tile: i64,
    q_dtype: mtt.DType,
    kv_dtype: mtt.DType,
    wave_size: i64,
    slots: i64,
) zml.Tensor {
    const num_q_tokens = q_pad.dim(0);
    const num_kv_heads = q_pad.dim(1);
    const head_dim = q_pad.dim(3);
    const total_num_pages = kv_pages.dim(0);
    const page_size = kv_pages.dim(1);
    const max_num_seqs = bt_i32.dim(0);
    const pages_per_seq = bt_i32.dim(1);
    const pages_per_seq_pad = std.mem.alignForward(i64, pages_per_seq, LANES);
    const seqs_pad = std.mem.alignForward(i64, max_num_seqs, LANES);
    const qsl_pad = std.mem.alignForward(i64, max_num_seqs + 1, LANES);
    const chunks_per_head = @divExact(head_dim, LANES);

    const bt_pad = if (pages_per_seq_pad > pages_per_seq)
        bt_i32.withTags(.{ .s, .p }).pad(0, .{ .p = zml.Tensor.Pad{ .high = pages_per_seq_pad - pages_per_seq } })
    else
        bt_i32;
    const sl_pad = if (seqs_pad > max_num_seqs)
        sl_i32.withTags(.{.s}).pad(0, .{ .s = zml.Tensor.Pad{ .high = seqs_pad - max_num_seqs } })
    else
        sl_i32.withTags(.{.s});
    const qsl_padded = if (qsl_pad > max_num_seqs + 1)
        qsl_i32.withTags(.{.e}).pad(0, .{ .e = zml.Tensor.Pad{ .high = qsl_pad - (max_num_seqs + 1) } })
    else
        qsl_i32.withTags(.{.e});

    const q_tagged = q_pad.withTags(.{ .b, .hkv, .hg, .hd });
    const n_waves: usize = @intCast(@divCeil(num_q_tokens, wave_size));
    std.debug.assert(n_waves >= 1 and n_waves <= 8);

    const mlir_ctx = zml.Compiler.current().mlir_ctx;
    const launchGather = struct {
        fn call(
            kv_p: zml.Tensor,
            idx_w: zml.Tensor,
            bt_p: zml.Tensor,
            sl_p: zml.Tensor,
            qsl_p: zml.Tensor,
            q_off: i64,
            wq: i64,
            tot_q: i64,
            hkv: i64,
            hd: i64,
            cph: i64,
            tot_p: i64,
            ps: i64,
            tk: i64,
            tk_pad: i64,
            kv_dt: mtt.DType,
            m_seqs: i64,
            s_pad: i64,
            q_pad_len: i64,
            pps: i64,
            pps_pad: i64,
            n_slots: i64,
            sched_id: ?i32,
        ) GatherKvScKernel.Results {
            const sc_cfg: GatherKvScCfg = .{
                .q_offset = q_off,
                .wave_q = wq,
                .total_q_tokens = tot_q,
                .num_kv_heads = hkv,
                .head_dim = hd,
                .total_num_pages = tot_p,
                .page_size = ps,
                .topk = tk,
                .topk_pad = tk_pad,
                .kv_dtype = kv_dt,
                .max_num_seqs = m_seqs,
                .seqs_pad = s_pad,
                .qsl_pad = q_pad_len,
                .pages_per_seq = pps,
                .pages_per_seq_pad = pps_pad,
                .slots = n_slots,
            };
            var attrs_buf: [1]mlir.NamedAttribute = undefined;
            const attrs: []const mlir.NamedAttribute = if (sched_id) |sid| blk_a: {
                attrs_buf[0] = schedulingGroupAttr(sid);
                break :blk_a attrs_buf[0..1];
            } else &.{};
            return GatherKvScKernel.call(
                .{
                    .kv_pages = kv_p,
                    .indices = idx_w,
                    .block_table = bt_p,
                    .seq_lens = sl_p,
                    .query_start_len = qsl_p,
                },
                .{
                    .gathered_kv = zml.Shape.init(.{ .b = wq, .c = cph, .topk = tk_pad, .l = LANES }, .i32),
                    .run_meta = zml.Shape.init(.{ .b = wq, .m = LANES }, .i32),
                },
                .{
                    .cfg = sc_cfg,
                    .extras = .{
                        .device_type = .sparsecore,
                        .tiling = .compact,
                        .input_memory_spaces = &.{ .hbm, .hbm, .hbm, .hbm, .hbm },
                        .output_memory_spaces = &.{ .hbm, .hbm },
                        .disable_bounds_checks = true,
                        .disable_semaphore_checks = true,
                        .needs_layout_passes = false,
                        .additional_attributes = attrs,
                    },
                },
            );
        }
    }.call;

    const launchDecode = struct {
        fn call(
            ctx: *mlir.Context,
            qsl: zml.Tensor,
            meta: zml.Tensor,
            q_w: zml.Tensor,
            gkv: zml.Tensor,
            q_off: i64,
            wq: i64,
            tot_q: i64,
            hkv: i64,
            hg_: i64,
            hg_p: i64,
            hd: i64,
            m_seqs: i64,
            tk: i64,
            tk_pad: i64,
            kt: i64,
            q_dt: mtt.DType,
            kv_dt: mtt.DType,
            scale: f32,
            sched_id: ?i32,
        ) zml.Tensor {
            const dc_cfg: DecodeContiguousCfg = .{
                .q_offset = q_off,
                .wave_q = wq,
                .total_q_tokens = tot_q,
                .num_kv_heads = hkv,
                .hg = hg_,
                .hg_pad = hg_p,
                .head_dim = hd,
                .max_num_seqs = m_seqs,
                .topk = tk,
                .topk_pad = tk_pad,
                .kv_tile = kt,
                .max_wave_tiles = wq * @divCeil(tk, kt),
                .q_dtype = q_dt,
                .kv_dtype = kv_dt,
                .sm_scale = scale,
            };
            var attrs_buf: [2]mlir.NamedAttribute = undefined;
            attrs_buf[0] = .named(ctx, "kernel_name", .string(ctx, "sparse_paged_attention_decode_contig_kernel"));
            const attrs: []const mlir.NamedAttribute = if (sched_id) |sid| blk_a: {
                attrs_buf[1] = schedulingGroupAttr(sid);
                break :blk_a attrs_buf[0..2];
            } else attrs_buf[0..1];
            return DecodeContiguousKernel.call(
                .{
                    .query_start_len = qsl,
                    .run_meta = meta,
                    .q = q_w,
                    .gathered_kv = gkv,
                },
                .{ .o = q_w.shape() },
                .{
                    .cfg = dc_cfg,
                    .extras = .{
                        .device_type = .tc,
                        .disable_bounds_checks = true,
                        .input_memory_spaces = &.{ null, null, .hbm, .hbm },
                        .output_memory_spaces = &.{.hbm},
                        .additional_attributes = attrs,
                    },
                },
            ).o;
        }
    }.call;

    if (n_waves == 1) {
        const g = launchGather(
            kv_pages,
            idx_pad,
            bt_pad,
            sl_pad,
            qsl_padded,
            0,
            num_q_tokens,
            num_q_tokens,
            num_kv_heads,
            head_dim,
            chunks_per_head,
            total_num_pages,
            page_size,
            topk,
            topk_pad,
            kv_dtype,
            max_num_seqs,
            seqs_pad,
            qsl_pad,
            pages_per_seq,
            pages_per_seq_pad,
            slots,
            null,
        );
        const out_w = launchDecode(
            mlir_ctx,
            qsl_i32,
            g.run_meta,
            q_tagged,
            g.gathered_kv,
            0,
            num_q_tokens,
            num_q_tokens,
            num_kv_heads,
            hg,
            hg_pad,
            head_dim,
            max_num_seqs,
            topk,
            topk_pad,
            kv_tile,
            q_dtype,
            kv_dtype,
            sm_scale,
            null,
        );
        const tagged = out_w.withTags(.{ .b, .hkv, .hg, .hd });
        return if (hg_pad > hg) tagged.slice(.hg, .{ .end = hg }) else tagged;
    }

    var gids: [8]i32 = undefined;
    for (0..n_waves - 1) |i| gids[i] = @intCast(zml.Compiler.current().nextCompositeId());

    var outs: [8]zml.Tensor = undefined;
    const end0: i64 = @min(wave_size, num_q_tokens);
    var prev_g = launchGather(
        kv_pages,
        idx_pad.slice(.b, .{ .start = 0, .end = end0 }),
        bt_pad,
        sl_pad,
        qsl_padded,
        0,
        end0,
        num_q_tokens,
        num_kv_heads,
        head_dim,
        chunks_per_head,
        total_num_pages,
        page_size,
        topk,
        topk_pad,
        kv_dtype,
        max_num_seqs,
        seqs_pad,
        qsl_pad,
        pages_per_seq,
        pages_per_seq_pad,
        slots,
        null,
    );
    var prev_q_off: i64 = 0;
    var prev_wq: i64 = end0;
    var prev_q_slice = q_tagged.slice(.b, .{ .start = 0, .end = end0 });

    for (1..n_waves + 1) |w| {
        const has_next = w < n_waves;
        const gid: ?i32 = if (has_next) gids[w - 1] else null;
        const nxt_off: i64 = @as(i64, @intCast(w)) * wave_size;
        const nxt_end: i64 = @min(nxt_off + wave_size, num_q_tokens);
        const nxt_wq: i64 = nxt_end - nxt_off;
        var nxt_idx = if (has_next) idx_pad.slice(.b, .{ .start = nxt_off, .end = nxt_end }) else idx_pad;
        var nxt_q_slice = if (has_next) q_tagged.slice(.b, .{ .start = nxt_off, .end = nxt_end }) else prev_q_slice;

        const fenced = zml.ops.optimizationBarrier(.{
            .gkv = prev_g.gathered_kv,
            .gmeta = prev_g.run_meta,
            .prev_q = prev_q_slice,
            .prev_out = @as(?zml.Tensor, if (w >= 2) outs[w - 2] else null),
            .nxt_idx = @as(?zml.Tensor, if (has_next) nxt_idx else null),
            .nxt_q = @as(?zml.Tensor, if (has_next) nxt_q_slice else null),
        });
        const gkv = fenced.gkv;
        const gmeta = fenced.gmeta;
        prev_q_slice = fenced.prev_q;
        if (w >= 2) outs[w - 2] = fenced.prev_out.?;
        if (has_next) {
            nxt_idx = fenced.nxt_idx.?;
            nxt_q_slice = fenced.nxt_q.?;
        }

        outs[w - 1] = launchDecode(
            mlir_ctx,
            qsl_i32,
            gmeta,
            prev_q_slice,
            gkv,
            prev_q_off,
            prev_wq,
            num_q_tokens,
            num_kv_heads,
            hg,
            hg_pad,
            head_dim,
            max_num_seqs,
            topk,
            topk_pad,
            kv_tile,
            q_dtype,
            kv_dtype,
            sm_scale,
            gid,
        );

        if (has_next) {
            prev_g = launchGather(
                kv_pages,
                nxt_idx,
                bt_pad,
                sl_pad,
                qsl_padded,
                nxt_off,
                nxt_wq,
                num_q_tokens,
                num_kv_heads,
                head_dim,
                chunks_per_head,
                total_num_pages,
                page_size,
                topk,
                topk_pad,
                kv_dtype,
                max_num_seqs,
                seqs_pad,
                qsl_pad,
                pages_per_seq,
                pages_per_seq_pad,
                slots,
                gid,
            );
            prev_q_off = nxt_off;
            prev_wq = nxt_wq;
            prev_q_slice = nxt_q_slice;
        }
    }

    const cat = zml.Tensor.concatenate(outs[0..n_waves], 0).withTags(.{ .b, .hkv, .hg, .hd });
    return if (hg_pad > hg) cat.slice(.hg, .{ .end = hg }) else cat;
}

fn prefillQBlk(hg: i64) i64 {
    // Choose q_blk multiple of 8 (for i32 bits_buf) such that q_rows = q_blk * hg is a multiple of 16 and ~128.
    return if (hg <= 2)
        64
    else if (hg <= 4)
        32
    else if (hg <= 8)
        16
    else if (@mod(hg, 2) == 0)
        8
    else
        16;
}

fn callPrefillGrouped(
    q: zml.Tensor,
    kv_pages: zml.Tensor,
    key_bits_raw: zml.Tensor, // [num_q_tokens or num_q_pad, kv_words_pad] i32
    sub_tile_active: ?zml.Tensor, // [num_sub_blks, num_kv_tiles_pad] i32 (from BuildBitmapScKernel)
    seq_lens: zml.Tensor,
    block_table: zml.Tensor,
    query_start_len: zml.Tensor,
    sm_scale: f32,
    kv_tile: i64,
    kv_words_pad: i64,
) zml.Tensor {
    const num_q_tokens = q.dim(0);
    const num_kv_heads = q.dim(1);
    const hg = q.dim(2);
    const head_dim = q.dim(3);
    const total_num_pages = kv_pages.dim(0);
    const page_size = kv_pages.dim(1);
    const max_num_seqs = block_table.dim(0);
    const pages_per_seq = block_table.dim(1);

    const q_dtype = mttDtype(q.dtype());
    const kv_dtype = mttDtype(kv_pages.dtype());
    const q_blk: i64 = prefillQBlk(hg);
    const q_rows = q_blk * hg;
    const num_q_blocks = @divCeil(num_q_tokens, q_blk);
    const num_q_pad = num_q_blocks * q_blk;

    const pages_per_kv_tile = @divExact(kv_tile, page_size);
    const words_per_kv_tile = @divExact(kv_tile, 32);
    const num_kv_tiles_raw = @divExact(kv_words_pad, words_per_kv_tile);
    const num_kv_tiles_pad = std.mem.alignForward(i64, num_kv_tiles_raw, LANES);
    const pages_per_seq_pad = std.mem.alignForward(i64, pages_per_seq, LANES);

    const q_pad = if (num_q_pad > num_q_tokens)
        q.withTags(.{ .b, .hkv, .hg, .hd }).pad(0, .{ .b = zml.Tensor.Pad{ .high = num_q_pad - num_q_tokens } })
    else
        q.withTags(.{ .b, .hkv, .hg, .hd });
    // [num_kv_heads, num_q_blocks, q_rows, head_dim]
    const q_grouped = q_pad.transpose(.{ .hkv, .b, .hg, .hd }).reshape(.{ num_kv_heads, num_q_blocks, q_rows, head_dim });

    const bits_in_rows = key_bits_raw.dim(0);
    const bits_pad = if (num_q_pad > bits_in_rows)
        key_bits_raw.withTags(.{ .b, .w }).pad(0, .{ .b = zml.Tensor.Pad{ .high = num_q_pad - bits_in_rows } })
    else
        key_bits_raw.withTags(.{ .b, .w });
    const bits_3d = bits_pad.reshape(.{ num_q_blocks, q_blk, kv_words_pad });

    const tile_active = if (sub_tile_active) |sub_act| blk_sub: {
        const sub_per_qb = @divExact(sub_act.dim(0), num_q_blocks);
        break :blk_sub if (sub_per_qb == 1)
            sub_act.reshape(.{ .qb = num_q_blocks, .t = num_kv_tiles_pad })
        else
            sub_act.reshape(.{ .qb = num_q_blocks, .sb = sub_per_qb, .t = num_kv_tiles_pad }).sum(.sb).squeeze(.sb);
    } else blk_raw: {
        const active_raw = bits_pad
            .reshape(.{ .qb = num_q_blocks, .q = q_blk, .t = num_kv_tiles_raw, .w = words_per_kv_tile })
            .cmp(.NE, .scalar(0, .i32))
            .convert(.i32)
            .sum(.q)
            .squeeze(.q)
            .sum(.w)
            .squeeze(.w);
        break :blk_raw if (num_kv_tiles_pad > num_kv_tiles_raw)
            active_raw.pad(0, .{ .t = zml.Tensor.Pad{ .high = num_kv_tiles_pad - num_kv_tiles_raw } })
        else
            active_raw;
    };

    const bt_i32 = if (block_table.dtype() == .i32) block_table else block_table.convert(.i32);
    const bt_pad = if (pages_per_seq_pad > pages_per_seq)
        bt_i32.withTags(.{ .b, .p }).pad(0, .{ .p = zml.Tensor.Pad{ .high = pages_per_seq_pad - pages_per_seq } })
    else
        bt_i32;

    const cfg: PrefillCfg = .{
        .num_q_blocks = num_q_blocks,
        .q_blk = q_blk,
        .q_rows = q_rows,
        .num_kv_heads = num_kv_heads,
        .hg = hg,
        .head_dim = head_dim,
        .total_num_pages = total_num_pages,
        .page_size = page_size,
        .pages_per_kv_tile = pages_per_kv_tile,
        .kv_tile = kv_tile,
        .words_per_kv_tile = words_per_kv_tile,
        .kv_words_pad = kv_words_pad,
        .num_kv_tiles_pad = num_kv_tiles_pad,
        .max_num_seqs = max_num_seqs,
        .pages_per_seq = pages_per_seq,
        .pages_per_seq_pad = pages_per_seq_pad,
        .q_dtype = q_dtype,
        .kv_dtype = kv_dtype,
        .sm_scale = sm_scale,
    };

    const mlir_ctx = zml.Compiler.current().mlir_ctx;
    const out_grouped = PrefillKernel.call(
        .{
            .kv_lens = seq_lens,
            .query_start_len = query_start_len,
            .block_table = bt_pad,
            .q = q_grouped,
            .kv_pages = kv_pages,
            .key_bits = bits_3d,
            .tile_active = tile_active,
        },
        .{ .o = q_grouped.shape() },
        .{
            .cfg = cfg,
            .extras = .{
                .device_type = .tc,
                .disable_bounds_checks = true,
                .input_memory_spaces = &.{ null, null, .hbm, .hbm, .hbm, .hbm, .hbm },
                .output_memory_spaces = &.{.hbm},
                .additional_attributes = &.{
                    .named(mlir_ctx, "kernel_name", .string(mlir_ctx, "sparse_paged_attention_prefill_kernel")),
                },
            },
        },
    ).o;

    const out_4d = out_grouped.reshape(.{ .hkv = num_kv_heads, .b = num_q_pad, .hg = hg, .hd = head_dim }).transpose(.{ .b, .hkv, .hg, .hd });
    return if (num_q_pad > num_q_tokens) out_4d.slice(.b, .{ .end = num_q_tokens }) else out_4d;
}

fn mttDtype(dtype: zml.DataType) mtt.DType {
    const cast = zml.kernel.mosaic_tpu.from(dtype);
    return switch (cast) {
        .bf16, .f16, .f32 => cast,
        else => stdx.debug.panic("sparse_attention: unsupported dtype {}", .{dtype}),
    };
}

// ==================== Shared Mosaic TPU Helpers ====================

fn broadcastCols(b: *mtt.Builder, arr: mtt.Value, target_cols: i64) mtt.Value {
    const sh = arr.shape();
    std.debug.assert(sh.len == 2);
    if (sh.get(1) == target_cols) return arr;
    std.debug.assert(@mod(target_cols, sh.get(1)) == 0);
    const repeats: usize = @intCast(@divExact(target_cols, sh.get(1)));
    const srcs = b.arena.allocator().alloc(mtt.Value, repeats) catch @panic("sparse_attention OOM");
    for (srcs) |*s| s.* = arr;
    return b.concatenate(srcs, 1);
}

fn loadStrided2D(b: *mtt.Builder, ref: mtt.Value, start_row: i64, stride: i32, out_rows: i64, head_dim: i64) mtt.Value {
    if (stride == 1) {
        return b.vectorLoadShape(ref, &.{ b.constIndex(start_row), b.constIndex(0) }, &.{ out_rows, head_dim });
    }
    if (head_dim <= LANES) {
        return b.stridedLoadShape(ref, &.{ b.constIndex(start_row), b.constIndex(0) }, &.{ stride, 1 }, &.{ out_rows, head_dim });
    }
    const rows_n: usize = @intCast(out_rows);
    const rows = b.arena.allocator().alloc(mtt.Value, rows_n) catch @panic("sparse_attention OOM");
    for (0..rows_n) |i| {
        const r = start_row + @as(i64, @intCast(i)) * @as(i64, stride);
        rows[i] = b.vectorLoadShape(ref, &.{ b.constIndex(r), b.constIndex(0) }, &.{ 1, head_dim });
    }
    return b.concatenate(rows, 0);
}

const KvPair = struct { k: mtt.Value, v: mtt.Value };

/// Unpacks `(K, V)` for head `h_idx` from flattened `[kv_tile * 2 * num_kv_heads, head_dim]`.
/// When `kv_mask` is non-null, scrubs invalid rows to `+0.0` before unpacking packed `bf16`/`f16`
/// words (avoiding per-K/V `f32` round-trips while eliminating any NaN/Inf in uninitialized VMEM).
fn unpackKvFromFlat(
    b: *mtt.Builder,
    flat: mtt.Value,
    kv_dtype: mtt.DType,
    num_kv_heads: i64,
    kv_tile: i64,
    head_dim: i64,
    h_idx: i64,
    kv_mask: ?mtt.Value,
) KvPair {
    const packing = kvPackingOf(kv_dtype);
    if (packing == 1) {
        const stride: i32 = @intCast(2 * num_kv_heads);
        var k = loadStrided2D(b, flat, 2 * h_idx, stride, kv_tile, head_dim);
        var v = loadStrided2D(b, flat, 2 * h_idx + 1, stride, kv_tile, head_dim);
        if (kv_mask) |mask| {
            const z = b.zeros(&.{ kv_tile, head_dim }, .f32);
            k = b.select(mask, k, z);
            v = b.select(mask, v, z);
        }
        return .{ .k = k, .v = v };
    }

    const ref_i32 = b.memRefBitcastShape(flat, &.{ kv_tile * num_kv_heads, head_dim }, .i32);
    const b_raw = loadStrided2D(b, ref_i32, h_idx, @intCast(num_kv_heads), kv_tile, head_dim);
    const b_i32 = if (kv_mask) |mask|
        b.select(mask, b_raw, b.zeros(&.{ kv_tile, head_dim }, .i32))
    else
        b_raw;
    const sh = &[_]i64{ kv_tile, head_dim };
    if (kv_dtype == .bf16) {
        const bk = b.shli(b_i32, b.splat(@as(i32, 16), sh, .i32));
        const bv = b.andi(b_i32, b.splat(@as(i32, @bitCast(@as(u32, 0xFFFF0000))), sh, .i32));
        return .{
            .k = b.arithTruncf(bk.bitCast(.f32), .bf16),
            .v = b.arithTruncf(bv.bitCast(.f32), .bf16),
        };
    }
    const k_bits = b.trunci(b_i32, .i16);
    const v_bits = b.trunci(b.shrui(b_i32, b.splat(@as(i32, 16), sh, .i32)), .i16);
    return .{
        .k = k_bits.bitCast(.f16),
        .v = v_bits.bitCast(.f16),
    };
}

fn divByConst(b: *mtt.Builder, val: mtt.Value, comptime_d: i64) mtt.Value {
    if (comptime_d == 1) return val;
    if (std.math.isPowerOfTwo(@as(u64, @intCast(comptime_d)))) {
        const shift: i32 = @intCast(std.math.log2_int(u64, @intCast(comptime_d)));
        return b.shrui(val, b.constant(.i32, shift));
    }
    return b.divsi(val, b.constant(.i32, comptime_d));
}

fn modByConst(b: *mtt.Builder, val: mtt.Value, comptime_d: i64) mtt.Value {
    if (comptime_d == 1) return b.constant(.i32, 0);
    if (std.math.isPowerOfTwo(@as(u64, @intCast(comptime_d)))) {
        return b.andi(val, b.constant(.i32, comptime_d - 1));
    }
    return b.remsi(val, b.constant(.i32, comptime_d));
}

/// Online-softmax FlashAttention step updating `(m_ref[h], l_ref[h], acc_ref[h])` using
/// native TPU `math.exp2` with `sm_scale * log2(e)`.
/// - When `score_mask` is `null`, assumes all `kv_tile` columns are valid (full-tile fast path).
/// - When `first_tile` is `true`, initializes `(m_ref, l_ref, acc_ref)` directly without reading
///   previous state or rescaling `acc`.
fn onlineSoftmaxStepOpts(
    b: *mtt.Builder,
    m_ref: mtt.Value,
    l_ref: mtt.Value,
    acc_ref: mtt.Value,
    h_idx: mtt.Value,
    q_h: mtt.Value,
    k_clean: mtt.Value,
    v_clean: mtt.Value,
    score_mask: ?mtt.Value,
    q_rows: i64,
    kv_tile: i64,
    head_dim: i64,
    kv_dtype: mtt.DType,
    sm_scale: f32,
    comptime first_tile: bool,
) void {
    const z0_i = b.constIndex(0);
    const neg_inf_kv = b.splat(-std.math.inf(f32), &.{ q_rows, kv_tile }, .f32);
    const neg_inf_128 = b.splat(-std.math.inf(f32), &.{ q_rows, LANES }, .f32);
    const zeros_kv = b.zeros(&.{ q_rows, kv_tile }, .f32);
    const zeros_128 = b.zeros(&.{ q_rows, LANES }, .f32);
    const zeros_acc = b.zeros(&.{ q_rows, head_dim }, .f32);
    const scale_log2e: f32 = sm_scale * @as(f32, std.math.log2e);
    const scale_v = b.splat(scale_log2e, &.{ q_rows, kv_tile }, .f32);

    const qk_raw = b.matmulOpts(q_h, k_clean, zeros_kv, .{ .transpose_rhs = true });
    const qk = b.mulf(qk_raw, scale_v);
    const qk_for_max = if (score_mask) |sm| b.select(sm, qk, neg_inf_kv) else qk;

    const m_tile_1d = b.multiReduction(.maximumf, qk_for_max, b.splat(-std.math.inf(f32), &.{q_rows}, .f32), &.{1});
    const m_tile_128 = b.broadcastTo(b.shapeCast(m_tile_1d, &.{ q_rows, 1 }), &.{ q_rows, LANES });

    if (first_tile) {
        const m_safe = b.select(b.cmpf(.ogt, m_tile_128, neg_inf_128), m_tile_128, zeros_128);
        const m_safe_kv = broadcastCols(b, m_safe, kv_tile);
        const p_f32 = if (score_mask) |sm| blk_m: {
            const qk_shifted = b.select(sm, b.subf(qk, m_safe_kv), zeros_kv);
            break :blk_m b.select(sm, b.mathExp2(qk_shifted), zeros_kv);
        } else b.mathExp2(b.subf(qk, m_safe_kv));

        const l_tile_1d = b.multiReduction(.add, p_f32, b.zeros(&.{q_rows}, .f32), &.{1});
        const l_next = b.broadcastTo(b.shapeCast(l_tile_1d, &.{ q_rows, 1 }), &.{ q_rows, LANES });
        const p_mat = if (kv_dtype == .f32) p_f32 else p_f32.to(kv_dtype);
        const acc_next = b.matmulOpts(p_mat, v_clean, zeros_acc, .{});

        b.vectorStoreAt(m_ref, b.shapeCast(m_tile_128, &.{ 1, q_rows, LANES }), &.{ h_idx, z0_i, z0_i });
        b.vectorStoreAt(l_ref, b.shapeCast(l_next, &.{ 1, q_rows, LANES }), &.{ h_idx, z0_i, z0_i });
        b.vectorStoreAt(acc_ref, b.shapeCast(acc_next, &.{ 1, q_rows, head_dim }), &.{ h_idx, z0_i, z0_i });
        return;
    }

    const m_prev = b.shapeCast(b.vectorLoadShape(m_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, q_rows, LANES }), &.{ q_rows, LANES });
    const l_prev = b.shapeCast(b.vectorLoadShape(l_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, q_rows, LANES }), &.{ q_rows, LANES });
    const acc_prev = b.shapeCast(b.vectorLoadShape(acc_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, q_rows, head_dim }), &.{ q_rows, head_dim });

    const m_raw = b.maximumf(m_prev, m_tile_128);
    const m_safe = b.select(b.cmpf(.ogt, m_raw, neg_inf_128), m_raw, zeros_128);
    const prev_valid = b.cmpf(.ogt, m_prev, neg_inf_128);
    const alpha_128 = b.select(prev_valid, b.mathExp2(b.select(prev_valid, b.subf(m_prev, m_safe), zeros_128)), zeros_128);

    const m_safe_kv = broadcastCols(b, m_safe, kv_tile);
    const p_f32 = if (score_mask) |sm| blk_m: {
        const qk_shifted = b.select(sm, b.subf(qk, m_safe_kv), zeros_kv);
        break :blk_m b.select(sm, b.mathExp2(qk_shifted), zeros_kv);
    } else b.mathExp2(b.subf(qk, m_safe_kv));

    const l_tile_1d = b.multiReduction(.add, p_f32, b.zeros(&.{q_rows}, .f32), &.{1});
    const l_tile_128 = b.broadcastTo(b.shapeCast(l_tile_1d, &.{ q_rows, 1 }), &.{ q_rows, LANES });
    const l_next = b.addf(b.mulf(l_prev, alpha_128), l_tile_128);

    const p_mat = if (kv_dtype == .f32) p_f32 else p_f32.to(kv_dtype);
    const pv = b.matmulOpts(p_mat, v_clean, zeros_acc, .{});
    const alpha_hd = broadcastCols(b, alpha_128, head_dim);
    const acc_next = b.addf(b.mulf(acc_prev, alpha_hd), pv);

    b.vectorStoreAt(m_ref, b.shapeCast(m_raw, &.{ 1, q_rows, LANES }), &.{ h_idx, z0_i, z0_i });
    b.vectorStoreAt(l_ref, b.shapeCast(l_next, &.{ 1, q_rows, LANES }), &.{ h_idx, z0_i, z0_i });
    b.vectorStoreAt(acc_ref, b.shapeCast(acc_next, &.{ 1, q_rows, head_dim }), &.{ h_idx, z0_i, z0_i });
}

fn onlineSoftmaxStep(
    b: *mtt.Builder,
    m_ref: mtt.Value,
    l_ref: mtt.Value,
    acc_ref: mtt.Value,
    h_idx: mtt.Value,
    q_h: mtt.Value,
    k_clean: mtt.Value,
    v_clean: mtt.Value,
    score_mask: mtt.Value,
    q_rows: i64,
    kv_tile: i64,
    head_dim: i64,
    kv_dtype: mtt.DType,
    sm_scale: f32,
) void {
    onlineSoftmaxStepOpts(b, m_ref, l_ref, acc_ref, h_idx, q_h, k_clean, v_clean, score_mask, q_rows, kv_tile, head_dim, kv_dtype, sm_scale, false);
}

// ==================== Kernel 1: Decode / General Per-Query ====================

fn runDecode(b: *mtt.Builder, cfg: DecodeCfg) mtt.FinishError!void {
    const a = try b.declareArgsOpts(.{
        .query_start_len = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .q = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .hbm } },
        .kv_pages = .{ .ref = .{ .shape = &.{ cfg.total_num_pages, cfg.page_size, 2 * cfg.num_kv_heads, cfg.head_dim }, .dtype = cfg.kv_dtype, .memory_space = .hbm } },
        .phys_slot = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm } },
        .run_len = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm } },
        .run_meta = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, LANES }, .dtype = .i32, .memory_space = .hbm } },
        .o = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .hbm, .role = .output } },
        // VMEM scratch
        .kv_buf = .{ .ref = .{ .shape = &.{ 2, cfg.kv_tile, 2 * cfg.num_kv_heads, cfg.head_dim }, .dtype = cfg.kv_dtype, .memory_space = .vmem, .role = .scratch } },
        .q_buf = .{ .ref = .{ .shape = &.{ 2, cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .vmem, .role = .scratch } },
        .o_buf = .{ .ref = .{ .shape = &.{ 2, cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .vmem, .role = .scratch } },
        .o_zero_buf = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .vmem, .role = .scratch } },
        .m_ref = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.hg_pad, LANES }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .l_ref = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.hg_pad, LANES }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .acc_ref = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        // SMEM scratch
        .phys_smem = .{ .ref = .{ .shape = &.{ 2, cfg.topk_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .run_smem = .{ .ref = .{ .shape = &.{ 2, cfg.topk_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .meta_smem = .{ .ref = .{ .shape = &.{ 2, LANES }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .o_pending_smem = .{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        // Strictly separated DMA semaphores
        .kv_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .q_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .o_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .phys_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .run_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .meta_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .tc,
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .scratch_operands = 17,
    });

    // Zero-copy view of 4D kv_pages [P, page_size, 2*hkv, hd] as flat 3D [P*page_size, 2*hkv, hd]
    // (TPU tiling only applies to the minor (2*hkv, hd) axes).
    const kv_flat = b.memRefReshape(a.kv_pages, &.{ cfg.totalSlots(), 2 * cfg.num_kv_heads, cfg.head_dim });
    // kv_buf is strictly DMA-written (zero VPU stores), allowing Mosaic to overlap next-tile DMAs with VPU loads.
    const kv_buf = b.annotate(a.kv_buf, .{ .no_store = true });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const neg1 = b.constant(.i32, -1);
    const num_q_c = b.constant(.i32, cfg.num_q_tokens);
    const kv_tile_c = b.constant(.i32, cfg.kv_tile);

    b.scalarStore(a.o_pending_smem, neg1, &.{b.constIndex(0)});
    b.scalarStore(a.o_pending_smem, neg1, &.{b.constIndex(1)});
    for (0..@intCast(cfg.num_kv_heads)) |hu| {
        b.vectorStoreAt(a.o_zero_buf, b.zeros(&.{ 1, cfg.hg_pad, cfg.head_dim }, cfg.q_dtype), &.{ b.constIndex(@intCast(hu)), b.constIndex(0), b.constIndex(0) });
    }

    const total_active_q = b.minsi(
        b.maxsi(b.scalarLoad(a.query_start_len, &.{b.constIndex(cfg.max_num_seqs)}), c0),
        num_q_c,
    );

    const waitOutputSlot = struct {
        fn call(bb: *mtt.Builder, c_cfg: DecodeCfg, args_: anytype, slot: mtt.Value) void {
            const z0 = bb.constant(.i32, 0);
            const n1 = bb.constant(.i32, -1);
            const prev_q = bb.scalarLoad(args_.o_pending_smem, &.{bb.toIndex(slot)});
            var if_p = bb.openIf(bb.cmpi(.sge, prev_q, z0));
            {
                const sem = bb.semAt(args_.o_sem, &.{slot});
                const src = bb.memRefAt(args_.o_buf, &.{ slot, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
                const dst = bb.memRefAt(args_.o, &.{ prev_q, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
                bb.waitDma2(sem, src, dst, .{});
                bb.scalarStore(args_.o_pending_smem, n1, &.{bb.toIndex(slot)});
                if_p.close();
            }
        }
    }.call;

    const enqueueOutputSlot = struct {
        fn call(bb: *mtt.Builder, c_cfg: DecodeCfg, args_: anytype, slot: mtt.Value, q_idx: mtt.Value) void {
            const z0 = bb.constant(.i32, 0);
            const sem = bb.semAt(args_.o_sem, &.{slot});
            const src = bb.memRefAt(args_.o_buf, &.{ slot, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
            const dst = bb.memRefAt(args_.o, &.{ q_idx, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
            bb.enqueueDma(src, dst, sem, .{});
            bb.scalarStore(args_.o_pending_smem, q_idx, &.{bb.toIndex(slot)});
        }
    }.call;

    const copyQueryRow = struct {
        fn call(bb: *mtt.Builder, c_cfg: DecodeCfg, args_: anytype, q_idx: mtt.Value, slot: mtt.Value, wait: bool) void {
            const z0 = bb.constant(.i32, 0);
            const q_sem = bb.semAt(args_.q_sem, &.{slot});
            const p_sem = bb.semAt(args_.phys_sem, &.{slot});
            const r_sem = bb.semAt(args_.run_sem, &.{slot});
            const q_src = bb.memRefAt(args_.q, &.{ q_idx, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
            const q_dst = bb.memRefAt(args_.q_buf, &.{ slot, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
            const p_src = bb.memRefAt(args_.phys_slot, &.{ q_idx, z0 }, &.{c_cfg.topk_pad}, &.{});
            const p_dst = bb.memRefAt(args_.phys_smem, &.{ slot, z0 }, &.{c_cfg.topk_pad}, &.{});
            const r_src = bb.memRefAt(args_.run_len, &.{ q_idx, z0 }, &.{c_cfg.topk_pad}, &.{});
            const r_dst = bb.memRefAt(args_.run_smem, &.{ slot, z0 }, &.{c_cfg.topk_pad}, &.{});
            if (!wait) {
                bb.enqueueDma(q_src, q_dst, q_sem, .{});
                bb.enqueueDma(p_src, p_dst, p_sem, .{});
                bb.enqueueDma(r_src, r_dst, r_sem, .{});
                if (c_cfg.compacted_runs) {
                    const m_sem = bb.semAt(args_.meta_sem, &.{slot});
                    const m_src = bb.memRefAt(args_.run_meta, &.{ q_idx, z0 }, &.{LANES}, &.{});
                    const m_dst = bb.memRefAt(args_.meta_smem, &.{ slot, z0 }, &.{LANES}, &.{});
                    bb.enqueueDma(m_src, m_dst, m_sem, .{});
                }
            } else {
                bb.waitDma2(q_sem, q_src, q_dst, .{});
                bb.waitDma2(p_sem, p_src, p_dst, .{});
                bb.waitDma2(r_sem, r_src, r_dst, .{});
                if (c_cfg.compacted_runs) {
                    const m_sem = bb.semAt(args_.meta_sem, &.{slot});
                    const m_src = bb.memRefAt(args_.run_meta, &.{ q_idx, z0 }, &.{LANES}, &.{});
                    const m_dst = bb.memRefAt(args_.meta_smem, &.{ slot, z0 }, &.{LANES}, &.{});
                    bb.waitDma2(m_sem, m_src, m_dst, .{});
                }
            }
        }
    }.call;

    const waitKvTile = struct {
        fn call(bb: *mtt.Builder, c_cfg: DecodeCfg, args_: anytype, kv_f: mtt.Value, kv_b: mtt.Value, buf_slot: mtt.Value, n_valid: mtt.Value) void {
            const z0 = bb.constant(.i32, 0);
            const one = bb.constant(.i32, 1);
            const sem = bb.semAt(args_.kv_sem, &.{buf_slot});
            const total_slots = c_cfg.totalSlots();
            if (total_slots >= c_cfg.kv_tile) {
                const src = bb.memRefAt(kv_f, &.{ z0, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{n_valid});
                const dst = bb.memRefAt(kv_b, &.{ buf_slot, z0, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{n_valid});
                bb.waitDma2(sem, src, dst, .{});
            } else {
                const full_c = divByConst(bb, n_valid, total_slots);
                const rem_t = modByConst(bb, n_valid, total_slots);
                var wl = bb.openFor(z0, full_c, one, .{});
                {
                    const src = bb.memRefAt(kv_f, &.{ z0, z0, z0 }, &.{ total_slots, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
                    const dst = bb.memRefAt(kv_b, &.{ buf_slot, z0, z0, z0 }, &.{ total_slots, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
                    bb.waitDma2(sem, src, dst, .{});
                    wl.close();
                }
                var if_r = bb.openIf(bb.cmpi(.sgt, rem_t, z0));
                {
                    const src = bb.memRefAt(kv_f, &.{ z0, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{rem_t});
                    const dst = bb.memRefAt(kv_b, &.{ buf_slot, z0, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{rem_t});
                    bb.waitDma2(sem, src, dst, .{});
                    if_r.close();
                }
            }
        }
    }.call;

    const computeTile = struct {
        fn runHeads(
            bb: *mtt.Builder,
            c_cfg: DecodeCfg,
            args_: anytype,
            kv_b: mtt.Value,
            q_slot_i: mtt.Value,
            buf_s: mtt.Value,
            cur_cnt: mtt.Value,
            tile_len: i64,
            comptime masked: bool,
            comptime first_tile: bool,
        ) void {
            const z0 = bb.constant(.i32, 0);
            const z0_i = bb.constIndex(0);
            const score_mask: ?mtt.Value = if (masked)
                bb.cmpi(.slt, bb.iota(&.{ c_cfg.hg_pad, tile_len }, .i32, &.{1}), bb.splat(cur_cnt, &.{ c_cfg.hg_pad, tile_len }, .i32))
            else
                null;
            const kv_mask: ?mtt.Value = if (masked)
                bb.cmpi(.slt, bb.iota(&.{ tile_len, c_cfg.head_dim }, .i32, &.{0}), bb.splat(cur_cnt, &.{ tile_len, c_cfg.head_dim }, .i32))
            else
                null;
            const slot_ref = bb.memRefAt(kv_b, &.{ buf_s, z0, z0, z0 }, &.{ tile_len, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
            const flat_kv = bb.memRefReshape(slot_ref, &.{ tile_len * 2 * c_cfg.num_kv_heads, c_cfg.head_dim });

            for (0..@intCast(c_cfg.num_kv_heads)) |hu| {
                const h_i64: i64 = @intCast(hu);
                const h_idx = bb.constIndex(h_i64);
                const q_h = bb.shapeCast(
                    bb.vectorLoadShape(args_.q_buf, &.{ q_slot_i, h_idx, z0_i, z0_i }, &.{ 1, 1, c_cfg.hg_pad, c_cfg.head_dim }),
                    &.{ c_cfg.hg_pad, c_cfg.head_dim },
                );
                const kv = unpackKvFromFlat(bb, flat_kv, c_cfg.kv_dtype, c_cfg.num_kv_heads, tile_len, c_cfg.head_dim, h_i64, kv_mask);
                const k_clean = if (c_cfg.q_dtype == c_cfg.kv_dtype) kv.k else kv.k.to(c_cfg.q_dtype);
                onlineSoftmaxStepOpts(
                    bb,
                    args_.m_ref,
                    args_.l_ref,
                    args_.acc_ref,
                    h_idx,
                    q_h,
                    k_clean,
                    kv.v,
                    score_mask,
                    c_cfg.hg_pad,
                    tile_len,
                    c_cfg.head_dim,
                    c_cfg.kv_dtype,
                    c_cfg.sm_scale,
                    first_tile,
                );
            }
        }

        fn dispatch(
            bb: *mtt.Builder,
            c_cfg: DecodeCfg,
            args_: anytype,
            kv_b: mtt.Value,
            q_slot: mtt.Value,
            buf_s: mtt.Value,
            cur_cnt: mtt.Value,
            is_first: mtt.Value,
        ) void {
            const q_slot_i = bb.toIndex(q_slot);
            const kt_c = bb.constant(.i32, c_cfg.kv_tile);
            var if_full = bb.openIfElse(bb.cmpi(.eq, cur_cnt, kt_c), .{});
            {
                var if_f0 = bb.openIfElse(is_first, .{});
                {
                    runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, c_cfg.kv_tile, false, true);
                    if_f0.elseBranch();
                    runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, c_cfg.kv_tile, false, false);
                    if_f0.close();
                }
                if_full.elseBranch();
                {
                    if (c_cfg.kv_tile >= 256) {
                        var if_sm = bb.openIfElse(bb.cmpi(.sle, cur_cnt, bb.constant(.i32, LANES)), .{});
                        {
                            var if_s0 = bb.openIfElse(is_first, .{});
                            {
                                runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, LANES, true, true);
                                if_s0.elseBranch();
                                runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, LANES, true, false);
                                if_s0.close();
                            }
                            if_sm.elseBranch();
                            {
                                var if_p0 = bb.openIfElse(is_first, .{});
                                {
                                    runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, c_cfg.kv_tile, true, true);
                                    if_p0.elseBranch();
                                    runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, c_cfg.kv_tile, true, false);
                                    if_p0.close();
                                }
                            }
                            if_sm.close();
                        }
                    } else {
                        var if_p0 = bb.openIfElse(is_first, .{});
                        {
                            runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, c_cfg.kv_tile, true, true);
                            if_p0.elseBranch();
                            runHeads(bb, c_cfg, args_, kv_b, q_slot_i, buf_s, cur_cnt, c_cfg.kv_tile, true, false);
                            if_p0.close();
                        }
                    }
                }
                if_full.close();
            }
        }
    }.dispatch;

    // Active queries only: [0, total_active_q).
    var if_any_q = b.openIf(bbCmpGt(b, total_active_q, c0));
    {
        if (cfg.compacted_runs) {
            // Compacted valid-only run emitter (from PrepareRunsScKernel): zero invalid skips,
            // zero per-run minsi on full runs, plus cross-query kv_buf prefetching.
            const fillCompactedTile = struct {
                fn call(
                    bb: *mtt.Builder,
                    c_cfg: DecodeCfg,
                    args_: anytype,
                    kv_f: mtt.Value,
                    kv_b: mtt.Value,
                    idx_slot: mtt.Value,
                    buf_slot: mtt.Value,
                    raw_runs: mtt.Value,
                    want: mtt.Value,
                    r_in: mtt.Value,
                    p_in: mtt.Value,
                    l_in: mtt.Value,
                ) [3]mtt.Value {
                    const z0 = bb.constant(.i32, 0);
                    const one = bb.constant(.i32, 1);
                    const sentinel = bb.addi(want, one);
                    const idx_i = bb.toIndex(idx_slot);
                    const sem = bb.semAt(args_.kv_sem, &.{buf_slot});

                    // Emit all whole runs that fit within [dst, want).
                    var lp = bb.openWhile(.{ z0, r_in, p_in, l_in }, .{ .i32, .i32, .i32, .i32 });
                    {
                        const dst = lp.before_carried[0];
                        const r_c = lp.before_carried[1];
                        const p_c = lp.before_carried[2];
                        const l_c = lp.before_carried[3];
                        lp.yieldBefore(bb.cmpi(.sle, bb.addi(dst, l_c), want), .{ dst, r_c, p_c, l_c });
                    }
                    {
                        const dst = lp.after_carried[0];
                        const r_c = lp.after_carried[1];
                        const p_c = lp.after_carried[2];
                        const l_c = lp.after_carried[3];
                        const src = bb.memRefAt(kv_f, &.{ p_c, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{l_c});
                        const dst_ref = bb.memRefAt(kv_b, &.{ buf_slot, dst, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{l_c});
                        bb.enqueueDma(src, dst_ref, sem, .{});
                        const next_r = bb.addi(r_c, one);
                        var if_more = bb.openIfElse(bb.cmpi(.slt, next_r, raw_runs), .{ .i32, .i32 });
                        {
                            const nr_i = bb.toIndex(next_r);
                            if_more.yieldThen(.{
                                bb.scalarLoad(args_.phys_smem, &.{ idx_i, nr_i }),
                                bb.scalarLoad(args_.run_smem, &.{ idx_i, nr_i }),
                            });
                        }
                        {
                            if_more.yieldElse(.{ z0, sentinel });
                        }
                        lp.yieldAfter(.{ bb.addi(dst, l_c), next_r, if_more.results[0], if_more.results[1] });
                    }

                    // At most one run straddles the tile boundary.
                    const dst_after = lp.results[0];
                    const r_after = lp.results[1];
                    const p_after = lp.results[2];
                    const l_after = lp.results[3];
                    var if_rem = bb.openIfElse(bb.cmpi(.slt, dst_after, want), .{ .i32, .i32 });
                    {
                        const take = bb.subi(want, dst_after);
                        const src = bb.memRefAt(kv_f, &.{ p_after, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{take});
                        const dst_ref = bb.memRefAt(kv_b, &.{ buf_slot, dst_after, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{take});
                        bb.enqueueDma(src, dst_ref, sem, .{});
                        if_rem.yieldThen(.{ bb.addi(p_after, take), bb.subi(l_after, take) });
                    }
                    {
                        if_rem.yieldElse(.{ p_after, l_after });
                    }
                    return .{ r_after, if_rem.results[0], if_rem.results[1] };
                }
            }.call;

            const startQueryTile0 = struct {
                fn call(
                    bb: *mtt.Builder,
                    c_cfg: DecodeCfg,
                    args_: anytype,
                    kv_f: mtt.Value,
                    kv_b: mtt.Value,
                    slot: mtt.Value,
                    buf_slot: mtt.Value,
                ) [5]mtt.Value {
                    const z0 = bb.constant(.i32, 0);
                    const slot_i = bb.toIndex(slot);
                    const raw_runs = bb.scalarLoad(args_.meta_smem, &.{ slot_i, bb.constIndex(0) });
                    const tot = bb.scalarLoad(args_.meta_smem, &.{ slot_i, bb.constIndex(1) });
                    var if_pos = bb.openIfElse(bb.cmpi(.sgt, tot, z0), .{ .i32, .i32, .i32 });
                    {
                        const p0 = bb.scalarLoad(args_.phys_smem, &.{ slot_i, bb.constIndex(0) });
                        const l0 = bb.scalarLoad(args_.run_smem, &.{ slot_i, bb.constIndex(0) });
                        const want0 = bb.minsi(bb.constant(.i32, c_cfg.kv_tile), tot);
                        const nxt = fillCompactedTile(bb, c_cfg, args_, kv_f, kv_b, slot, buf_slot, raw_runs, want0, z0, p0, l0);
                        if_pos.yieldThen(.{ nxt[0], nxt[1], nxt[2] });
                    }
                    {
                        if_pos.yieldElse(.{ z0, z0, z0 });
                    }
                    return .{ raw_runs, tot, if_pos.results[0], if_pos.results[1], if_pos.results[2] };
                }
            }.call;

            copyQueryRow(b, cfg, a, c0, c0, false);
            copyQueryRow(b, cfg, a, c0, c0, true);
            const init_q = startQueryTile0(b, cfg, a, kv_flat, kv_buf, c0, c0);

            var q_lp = b.openFor(c0, total_active_q, c1, .{ c0, init_q[0], init_q[1], init_q[2], init_q[3], init_q[4] });
            {
                const q_idx = q_lp.iv;
                const cur_buf_in = q_lp.carried[0];
                const cur_runs = q_lp.carried[1];
                const cur_tot = q_lp.carried[2];
                const cur_r0 = q_lp.carried[3];
                const cur_p0 = q_lp.carried[4];
                const cur_l0 = q_lp.carried[5];

                const q_slot = b.andi(q_idx, c1);
                const next_q_slot = b.subi(c1, q_slot);
                const next_q = b.addi(q_idx, c1);
                const has_next_q = b.cmpi(.slt, next_q, total_active_q);

                var if_nq = b.openIf(has_next_q);
                {
                    copyQueryRow(b, cfg, a, next_q, next_q_slot, false);
                    if_nq.close();
                }
                waitOutputSlot(b, cfg, a, q_slot);

                const z0_i = b.constIndex(0);
                const q_slot_i = b.toIndex(q_slot);

                var if_tot = b.openIfElse(b.cmpi(.sgt, cur_tot, c0), .{ .i32, .i32, .i32, .i32, .i32, .i32 });
                {
                    const num_tiles = divByConst(b, b.addi(cur_tot, b.constant(.i32, cfg.kv_tile - 1)), cfg.kv_tile);
                    var t_lp = b.openFor(c0, num_tiles, c1, .{ cur_buf_in, cur_r0, cur_p0, cur_l0, c0, c0 });
                    {
                        const t_idx = t_lp.iv;
                        const buf_s = t_lp.carried[0];
                        const r_c = t_lp.carried[1];
                        const p_c = t_lp.carried[2];
                        const l_c = t_lp.carried[3];
                        const next_buf = b.subi(c1, buf_s);

                        const tile_base = b.muli(t_idx, kv_tile_c);
                        const cur_cnt = b.minsi(kv_tile_c, b.subi(cur_tot, tile_base));
                        const next_t = b.addi(t_idx, c1);

                        var if_nt = b.openIfElse(b.cmpi(.slt, next_t, num_tiles), .{ .i32, .i32, .i32, .i32, .i32 });
                        {
                            const nxt_cnt = b.minsi(kv_tile_c, b.subi(cur_tot, b.addi(tile_base, kv_tile_c)));
                            const nxt = fillCompactedTile(b, cfg, a, kv_flat, kv_buf, q_slot, next_buf, cur_runs, nxt_cnt, r_c, p_c, l_c);
                            if_nt.yieldThen(.{ nxt[0], nxt[1], nxt[2], c0, c0 });
                        }
                        {
                            // Last tile of query q: prefetch query q+1's tile 0 into next_buf to eliminate inter-query bubbles.
                            var if_hnq = b.openIfElse(has_next_q, .{ .i32, .i32, .i32, .i32, .i32 });
                            {
                                copyQueryRow(b, cfg, a, next_q, next_q_slot, true);
                                const nq = startQueryTile0(b, cfg, a, kv_flat, kv_buf, next_q_slot, next_buf);
                                if_hnq.yieldThen(.{ nq[2], nq[3], nq[4], nq[0], nq[1] });
                            }
                            {
                                if_hnq.yieldElse(.{ c0, c0, c0, c0, c0 });
                            }
                            if_nt.yieldElse(.{ if_hnq.results[0], if_hnq.results[1], if_hnq.results[2], if_hnq.results[3], if_hnq.results[4] });
                        }

                        waitKvTile(b, cfg, a, kv_flat, kv_buf, buf_s, cur_cnt);
                        computeTile(b, cfg, a, kv_buf, q_slot, buf_s, cur_cnt, b.cmpi(.eq, t_idx, c0));
                        t_lp.yield(.{ next_buf, if_nt.results[0], if_nt.results[1], if_nt.results[2], if_nt.results[3], if_nt.results[4] });
                    }

                    const z128 = b.zeros(&.{ cfg.hg_pad, LANES }, .f32);
                    const o128 = b.splat(@as(f32, 1.0), &.{ cfg.hg_pad, LANES }, .f32);
                    for (0..@intCast(cfg.num_kv_heads)) |hu| {
                        const h_idx = b.constIndex(@intCast(hu));
                        const l_val = b.shapeCast(b.vectorLoadShape(a.l_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, cfg.hg_pad, LANES }), &.{ cfg.hg_pad, LANES });
                        const acc_val = b.shapeCast(b.vectorLoadShape(a.acc_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, cfg.hg_pad, cfg.head_dim }), &.{ cfg.hg_pad, cfg.head_dim });
                        const denom = b.select(b.cmpf(.ogt, l_val, z128), l_val, o128);
                        const out_f32 = b.divf(acc_val, broadcastCols(b, denom, cfg.head_dim));
                        const out_q = if (cfg.q_dtype == .f32) out_f32 else out_f32.to(cfg.q_dtype);
                        b.vectorStoreAt(a.o_buf, b.shapeCast(out_q, &.{ 1, 1, cfg.hg_pad, cfg.head_dim }), &.{ q_slot_i, h_idx, z0_i, z0_i });
                    }
                    if_tot.yieldThen(.{ t_lp.results[0], t_lp.results[4], t_lp.results[5], t_lp.results[1], t_lp.results[2], t_lp.results[3] });
                }
                {
                    const z_out = b.zeros(&.{ 1, 1, cfg.hg_pad, cfg.head_dim }, cfg.q_dtype);
                    for (0..@intCast(cfg.num_kv_heads)) |hu| {
                        b.vectorStoreAt(a.o_buf, z_out, &.{ q_slot_i, b.constIndex(@intCast(hu)), z0_i, z0_i });
                    }
                    var if_hnq = b.openIfElse(has_next_q, .{ .i32, .i32, .i32, .i32, .i32 });
                    {
                        copyQueryRow(b, cfg, a, next_q, next_q_slot, true);
                        const nq = startQueryTile0(b, cfg, a, kv_flat, kv_buf, next_q_slot, cur_buf_in);
                        if_hnq.yieldThen(.{ nq[0], nq[1], nq[2], nq[3], nq[4] });
                    }
                    {
                        if_hnq.yieldElse(.{ c0, c0, c0, c0, c0 });
                    }
                    if_tot.yieldElse(.{ cur_buf_in, if_hnq.results[0], if_hnq.results[1], if_hnq.results[2], if_hnq.results[3], if_hnq.results[4] });
                }
                enqueueOutputSlot(b, cfg, a, q_slot, q_idx);
                q_lp.yield(.{ if_tot.results[0], if_tot.results[1], if_tot.results[2], if_tot.results[3], if_tot.results[4], if_tot.results[5] });
            }
        } else {
            // Uncompacted fallback path (non-v7x TPUs or oversized VMEM shapes).
            const fillTile = struct {
                fn call(bb: *mtt.Builder, c_cfg: DecodeCfg, args_: anytype, kv_f: mtt.Value, kv_b: mtt.Value, idx_slot: mtt.Value, buf_slot: mtt.Value, start_cursor: mtt.Value) [2]mtt.Value {
                    const z0 = bb.constant(.i32, 0);
                    const topk_c = bb.constant(.i32, c_cfg.topk);
                    const kt_c = bb.constant(.i32, c_cfg.kv_tile);
                    const idx_i = bb.toIndex(idx_slot);
                    const sem = bb.semAt(args_.kv_sem, &.{buf_slot});

                    var lp = bb.openWhile(.{ start_cursor, z0 }, .{ .i32, .i32 });
                    {
                        const cur = lp.before_carried[0];
                        const dst = lp.before_carried[1];
                        lp.yieldBefore(bb.andi(bb.cmpi(.slt, cur, topk_c), bb.cmpi(.slt, dst, kt_c)), .{ cur, dst });
                    }
                    {
                        const cur = lp.after_carried[0];
                        const dst = lp.after_carried[1];
                        const cur_i = bb.toIndex(cur);
                        const rlen = bb.scalarLoad(args_.run_smem, &.{ idx_i, cur_i });
                        var if_pos = bb.openIfElse(bb.cmpi(.sgt, rlen, z0), .{ .i32, .i32 });
                        {
                            const take = bb.minsi(rlen, bb.subi(kt_c, dst));
                            const pslot = bb.scalarLoad(args_.phys_smem, &.{ idx_i, cur_i });
                            const src = bb.memRefAt(kv_f, &.{ pslot, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{take});
                            const dst_ref = bb.memRefAt(kv_b, &.{ buf_slot, dst, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{take});
                            bb.enqueueDma(src, dst_ref, sem, .{});
                            if_pos.yieldThen(.{ bb.addi(cur, take), bb.addi(dst, take) });
                        }
                        {
                            if_pos.yieldElse(.{ bb.subi(cur, rlen), dst });
                        }
                        lp.yieldAfter(.{ if_pos.results[0], if_pos.results[1] });
                    }
                    return .{ lp.results[0], lp.results[1] };
                }
            }.call;

            copyQueryRow(b, cfg, a, c0, c0, false);

            var q_lp = b.openFor(c0, total_active_q, c1, .{});
            {
                const q_idx = q_lp.iv;
                const q_slot = b.andi(q_idx, c1);
                const next_q_slot = b.subi(c1, q_slot);
                const next_q = b.addi(q_idx, c1);

                var if_nq = b.openIf(b.cmpi(.slt, next_q, total_active_q));
                {
                    copyQueryRow(b, cfg, a, next_q, next_q_slot, false);
                    if_nq.close();
                }
                copyQueryRow(b, cfg, a, q_idx, q_slot, true);
                waitOutputSlot(b, cfg, a, q_slot);

                const z0_i = b.constIndex(0);
                const first = fillTile(b, cfg, a, kv_flat, kv_buf, q_slot, c0, c0);
                var t_lp = b.openWhile(.{ first[0], first[1], c0, c0 }, .{ .i32, .i32, .i32, .i32 });
                {
                    t_lp.yieldBefore(b.cmpi(.sgt, t_lp.before_carried[1], c0), t_lp.before_carried);
                }
                {
                    const cur_c = t_lp.after_carried[0];
                    const cur_cnt = t_lp.after_carried[1];
                    const buf_s = t_lp.after_carried[2];
                    const t_idx = t_lp.after_carried[3];
                    const next_buf = b.subi(c1, buf_s);

                    const nxt = fillTile(b, cfg, a, kv_flat, kv_buf, q_slot, next_buf, cur_c);
                    waitKvTile(b, cfg, a, kv_flat, kv_buf, buf_s, cur_cnt);
                    computeTile(b, cfg, a, kv_buf, q_slot, buf_s, cur_cnt, b.cmpi(.eq, t_idx, c0));
                    t_lp.yieldAfter(.{ nxt[0], nxt[1], next_buf, b.addi(t_idx, c1) });
                }
                const tiles_done = t_lp.results[3];

                const q_slot_i = b.toIndex(q_slot);
                var if_done = b.openIfElse(b.cmpi(.sgt, tiles_done, c0), .{});
                {
                    const z128 = b.zeros(&.{ cfg.hg_pad, LANES }, .f32);
                    const o128 = b.splat(@as(f32, 1.0), &.{ cfg.hg_pad, LANES }, .f32);
                    for (0..@intCast(cfg.num_kv_heads)) |hu| {
                        const h_idx = b.constIndex(@intCast(hu));
                        const l_val = b.shapeCast(b.vectorLoadShape(a.l_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, cfg.hg_pad, LANES }), &.{ cfg.hg_pad, LANES });
                        const acc_val = b.shapeCast(b.vectorLoadShape(a.acc_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, cfg.hg_pad, cfg.head_dim }), &.{ cfg.hg_pad, cfg.head_dim });
                        const denom = b.select(b.cmpf(.ogt, l_val, z128), l_val, o128);
                        const out_f32 = b.divf(acc_val, broadcastCols(b, denom, cfg.head_dim));
                        const out_q = if (cfg.q_dtype == .f32) out_f32 else out_f32.to(cfg.q_dtype);
                        b.vectorStoreAt(a.o_buf, b.shapeCast(out_q, &.{ 1, 1, cfg.hg_pad, cfg.head_dim }), &.{ q_slot_i, h_idx, z0_i, z0_i });
                    }
                    if_done.elseBranch();
                    {
                        const z_out = b.zeros(&.{ 1, 1, cfg.hg_pad, cfg.head_dim }, cfg.q_dtype);
                        for (0..@intCast(cfg.num_kv_heads)) |hu| {
                            b.vectorStoreAt(a.o_buf, z_out, &.{ q_slot_i, b.constIndex(@intCast(hu)), z0_i, z0_i });
                        }
                    }
                    if_done.close();
                }
                enqueueOutputSlot(b, cfg, a, q_slot, q_idx);
                q_lp.close();
            }
        }
        if_any_q.close();
    }

    waitOutputSlot(b, cfg, a, c0);
    waitOutputSlot(b, cfg, a, c1);

    // Zero any trailing inactive rows [total_active_q, num_q_tokens) without reading q or indices.
    var z_lp = b.openFor(total_active_q, num_q_c, c1, .{});
    {
        const sem = b.semAt(a.o_sem, &.{c0});
        const dst = b.memRefAt(a.o, &.{ z_lp.iv, c0, c0, c0 }, &.{ cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, &.{});
        b.enqueueDma(a.o_zero_buf, dst, sem, .{});
        z_lp.close();
    }
    var zw_lp = b.openFor(total_active_q, num_q_c, c1, .{});
    {
        const sem = b.semAt(a.o_sem, &.{c0});
        const dst = b.memRefAt(a.o, &.{ zw_lp.iv, c0, c0, c0 }, &.{ cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, &.{});
        b.waitDma2(sem, a.o_zero_buf, dst, .{});
        zw_lp.close();
    }
}

fn bbCmpGt(b: *mtt.Builder, lhs: mtt.Value, rhs: mtt.Value) mtt.Value {
    return b.cmpi(.sgt, lhs, rhs);
}

// ==================== Kernel 2: Grouped-Q Bitmap Prefill ====================

fn runPrefill(b: *mtt.Builder, cfg: PrefillCfg) mtt.FinishError!void {
    const a = try b.declareArgsOpts(.{
        .kv_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .query_start_len = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .block_table = .{ .ref = .{ .shape = &.{ cfg.max_num_seqs, cfg.pages_per_seq_pad }, .dtype = .i32, .memory_space = .hbm } },
        .q = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.num_q_blocks, cfg.q_rows, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .hbm } },
        .kv_pages = .{ .ref = .{ .shape = &.{ cfg.total_num_pages, cfg.page_size, 2 * cfg.num_kv_heads, cfg.head_dim }, .dtype = cfg.kv_dtype, .memory_space = .hbm } },
        .key_bits = .{ .ref = .{ .shape = &.{ cfg.num_q_blocks, cfg.q_blk, cfg.kv_words_pad }, .dtype = .i32, .memory_space = .hbm } },
        .tile_active = .{ .ref = .{ .shape = &.{ cfg.num_q_blocks, cfg.num_kv_tiles_pad }, .dtype = .i32, .memory_space = .hbm } },
        .o = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.num_q_blocks, cfg.q_rows, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .hbm, .role = .output } },
        // VMEM scratch
        .kv_buf = .{ .ref = .{ .shape = &.{ 2, cfg.pages_per_kv_tile, cfg.page_size, 2 * cfg.num_kv_heads, cfg.head_dim }, .dtype = cfg.kv_dtype, .memory_space = .vmem, .role = .scratch } },
        .q_buf = .{ .ref = .{ .shape = &.{ 2, cfg.num_kv_heads, cfg.q_rows, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .vmem, .role = .scratch } },
        .o_buf = .{ .ref = .{ .shape = &.{ 2, cfg.num_kv_heads, cfg.q_rows, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .vmem, .role = .scratch } },
        .bits_buf = .{ .ref = .{ .shape = &.{ 2, cfg.q_blk, cfg.kv_words_pad }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .m_ref = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.q_rows, LANES }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .l_ref = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.q_rows, LANES }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .acc_ref = .{ .ref = .{ .shape = &.{ cfg.num_kv_heads, cfg.q_rows, cfg.head_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        // SMEM scratch
        .seq_pages_smem = .{ .ref = .{ .shape = &.{cfg.pages_per_seq_pad}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .active_smem = .{ .ref = .{ .shape = &.{ 2, cfg.num_kv_tiles_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .o_pending_smem = .{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        // Strictly separated DMA semaphores
        .kv_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .q_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .bits_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .act_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .o_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .page_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .tc,
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .scratch_operands = 16,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const neg1 = b.constant(.i32, -1);
    const num_qb_c = b.constant(.i32, cfg.num_q_blocks);
    const max_seqs_c = b.constant(.i32, cfg.max_num_seqs);
    const q_blk_c = b.constant(.i32, cfg.q_blk);
    const kv_tile_c = b.constant(.i32, cfg.kv_tile);

    b.scalarStore(a.o_pending_smem, neg1, &.{b.constIndex(0)});
    b.scalarStore(a.o_pending_smem, neg1, &.{b.constIndex(1)});

    const waitOutputSlot = struct {
        fn call(bb: *mtt.Builder, c_cfg: PrefillCfg, args_: anytype, slot: mtt.Value) void {
            const z0 = bb.constant(.i32, 0);
            const n1 = bb.constant(.i32, -1);
            const prev_qb = bb.scalarLoad(args_.o_pending_smem, &.{bb.toIndex(slot)});
            var if_p = bb.openIf(bb.cmpi(.sge, prev_qb, z0));
            {
                const sem = bb.semAt(args_.o_sem, &.{slot});
                for (0..@intCast(c_cfg.num_kv_heads)) |hu| {
                    const hc = bb.constant(.i32, @as(i64, @intCast(hu)));
                    const src = bb.memRefAt(args_.o_buf, &.{ slot, hc, z0, z0 }, &.{ c_cfg.q_rows, c_cfg.head_dim }, &.{});
                    const dst = bb.memRefAt(args_.o, &.{ hc, prev_qb, z0, z0 }, &.{ c_cfg.q_rows, c_cfg.head_dim }, &.{});
                    bb.waitDma2(sem, src, dst, .{});
                }
                bb.scalarStore(args_.o_pending_smem, n1, &.{bb.toIndex(slot)});
                if_p.close();
            }
        }
    }.call;

    const enqueueOutputSlot = struct {
        fn call(bb: *mtt.Builder, c_cfg: PrefillCfg, args_: anytype, slot: mtt.Value, qb: mtt.Value) void {
            const z0 = bb.constant(.i32, 0);
            const sem = bb.semAt(args_.o_sem, &.{slot});
            for (0..@intCast(c_cfg.num_kv_heads)) |hu| {
                const hc = bb.constant(.i32, @as(i64, @intCast(hu)));
                const src = bb.memRefAt(args_.o_buf, &.{ slot, hc, z0, z0 }, &.{ c_cfg.q_rows, c_cfg.head_dim }, &.{});
                const dst = bb.memRefAt(args_.o, &.{ hc, qb, z0, z0 }, &.{ c_cfg.q_rows, c_cfg.head_dim }, &.{});
                bb.enqueueDma(src, dst, sem, .{});
            }
            bb.scalarStore(args_.o_pending_smem, qb, &.{bb.toIndex(slot)});
        }
    }.call;

    const copyQBlock = struct {
        fn call(bb: *mtt.Builder, c_cfg: PrefillCfg, args_: anytype, qb: mtt.Value, slot: mtt.Value, wait: bool) void {
            const z0 = bb.constant(.i32, 0);
            const q_sem = bb.semAt(args_.q_sem, &.{slot});
            const b_sem = bb.semAt(args_.bits_sem, &.{slot});
            const a_sem = bb.semAt(args_.act_sem, &.{slot});
            const b_src = bb.memRefAt(args_.key_bits, &.{ qb, z0, z0 }, &.{ c_cfg.q_blk, c_cfg.kv_words_pad }, &.{});
            const b_dst = bb.memRefAt(args_.bits_buf, &.{ slot, z0, z0 }, &.{ c_cfg.q_blk, c_cfg.kv_words_pad }, &.{});
            const a_src = bb.memRefAt(args_.tile_active, &.{ qb, z0 }, &.{c_cfg.num_kv_tiles_pad}, &.{});
            const a_dst = bb.memRefAt(args_.active_smem, &.{ slot, z0 }, &.{c_cfg.num_kv_tiles_pad}, &.{});
            for (0..@intCast(c_cfg.num_kv_heads)) |hu| {
                const hc = bb.constant(.i32, @as(i64, @intCast(hu)));
                const q_src = bb.memRefAt(args_.q, &.{ hc, qb, z0, z0 }, &.{ c_cfg.q_rows, c_cfg.head_dim }, &.{});
                const q_dst = bb.memRefAt(args_.q_buf, &.{ slot, hc, z0, z0 }, &.{ c_cfg.q_rows, c_cfg.head_dim }, &.{});
                if (!wait) bb.enqueueDma(q_src, q_dst, q_sem, .{}) else bb.waitDma2(q_sem, q_src, q_dst, .{});
            }
            if (!wait) {
                bb.enqueueDma(b_src, b_dst, b_sem, .{});
                bb.enqueueDma(a_src, a_dst, a_sem, .{});
            } else {
                bb.waitDma2(b_sem, b_src, b_dst, .{});
                bb.waitDma2(a_sem, a_src, a_dst, .{});
            }
        }
    }.call;

    const transferKvTile = struct {
        fn call(bb: *mtt.Builder, c_cfg: PrefillCfg, args_: anytype, tile_idx: mtt.Value, buf_slot: mtt.Value, wait: bool) void {
            const z0 = bb.constant(.i32, 0);
            const sem = bb.semAt(args_.kv_sem, &.{buf_slot});
            const base_p = bb.muli(tile_idx, bb.constant(.i32, c_cfg.pages_per_kv_tile));
            const max_page_c = bb.constant(.i32, c_cfg.pages_per_seq - 1);
            const max_phys_p = bb.constant(.i32, c_cfg.total_num_pages - 1);
            for (0..@intCast(c_cfg.pages_per_kv_tile)) |pu| {
                const p_c = bb.constant(.i32, @as(i64, @intCast(pu)));
                const dst = bb.memRefAt(args_.kv_buf, &.{ buf_slot, p_c, z0, z0, z0 }, &.{ c_cfg.page_size, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
                if (!wait) {
                    const log_p = bb.minsi(bb.addi(base_p, p_c), max_page_c);
                    const raw_phys = bb.scalarLoad(args_.seq_pages_smem, &.{bb.toIndex(log_p)});
                    const phys_p = bb.maxsi(z0, bb.minsi(raw_phys, max_phys_p));
                    const src = bb.memRefAt(args_.kv_pages, &.{ phys_p, z0, z0, z0 }, &.{ c_cfg.page_size, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
                    bb.enqueueDma(src, dst, sem, .{});
                } else {
                    const src = bb.memRefAt(args_.kv_pages, &.{ z0, z0, z0, z0 }, &.{ c_cfg.page_size, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
                    bb.waitDma2(sem, src, dst, .{});
                }
            }
        }
    }.call;

    const nextActiveTile = struct {
        fn call(bb: *mtt.Builder, args_: anytype, qb_slot: mtt.Value, start_t: mtt.Value, end_t: mtt.Value) mtt.Value {
            const z0 = bb.constant(.i32, 0);
            const one = bb.constant(.i32, 1);
            const slot_i = bb.toIndex(qb_slot);
            var lp = bb.openWhile(.{start_t}, .{.i32});
            {
                const t = lp.before_carried[0];
                const in_b = bb.cmpi(.slt, t, end_t);
                const safe_t = bb.minsi(t, bb.subi(end_t, one));
                const act = bb.scalarLoad(args_.active_smem, &.{ slot_i, bb.toIndex(safe_t) });
                lp.yieldBefore(bb.andi(in_b, bb.cmpi(.eq, act, z0)), .{t});
            }
            {
                lp.yieldAfter(.{bb.addi(lp.after_carried[0], one)});
            }
            return lp.results[0];
        }
    }.call;

    // Precompute constant index vectors used inside the KV tile loop.
    const row_iota_kv = b.iota(&.{ cfg.q_rows, cfg.kv_tile }, .i32, &.{0});
    const q_local_kv = if (cfg.hg == 1) row_iota_kv else b.divFloor(row_iota_kv, @as(i32, @intCast(cfg.hg)));
    const col_iota_kv = b.iota(&.{ cfg.q_rows, cfg.kv_tile }, .i32, &.{1});
    const col_iota_qblk = b.iota(&.{ cfg.q_blk, LANES }, .i32, &.{1});
    const col_div32_qblk = b.shrui(col_iota_qblk, b.splat(@as(i32, 5), &.{ cfg.q_blk, LANES }, .i32));
    const col_mod32_qrows = b.andi(b.iota(&.{ cfg.q_rows, LANES }, .i32, &.{1}), b.splat(@as(i32, 31), &.{ cfg.q_rows, LANES }, .i32));
    // Precompute single-vreg (8x128) sublane gather indices to expand each 8-row strip of `w_qblk`
    // into `cfg.hg` 8-row output strips without crossing vreg boundaries along dim 0.
    const rep_idx = b.arena.allocator().alloc(mtt.Value, @intCast(cfg.hg)) catch @panic("sparse_attention OOM");
    const sublane_iota = b.iota(&.{ 8, LANES }, .i32, &.{0});
    for (rep_idx, 0..) |*idx, ci| {
        const base = b.addi(sublane_iota, b.splat(@as(i32, @intCast(ci * 8)), &.{ 8, LANES }, .i32));
        idx.* = if (cfg.hg == 1) base else b.divFloor(base, @as(i32, @intCast(cfg.hg)));
    }
    const ones_qrows_128 = b.splat(@as(i32, 1), &.{ cfg.q_rows, LANES }, .i32);
    const zeros_qrows_128 = b.zeros(&.{ cfg.q_rows, LANES }, .i32);
    const kv_row_iota_hd = b.iota(&.{ cfg.kv_tile, cfg.head_dim }, .i32, &.{0});

    // Prefetch Q-block 0.
    copyQBlock(b, cfg, a, c0, c0, false);

    // Loop over all Q-blocks, carrying (seq_hint, loaded_seq).
    var qb_lp = b.openFor(c0, num_qb_c, c1, .{ c0, neg1 });
    {
        const qb = qb_lp.iv;
        const seq_hint_in = qb_lp.carried[0];
        const loaded_seq_in = qb_lp.carried[1];

        const qb_slot = b.andi(qb, c1);
        const next_qb_slot = b.subi(c1, qb_slot);
        const next_qb = b.addi(qb, c1);
        const qb_start = b.muli(qb, q_blk_c);
        const qb_end = b.addi(qb_start, q_blk_c);

        var if_nqb = b.openIf(b.cmpi(.slt, next_qb, num_qb_c));
        {
            copyQBlock(b, cfg, a, next_qb, next_qb_slot, false);
            if_nqb.close();
        }
        copyQBlock(b, cfg, a, qb, qb_slot, true);

        // Advance `seq_hint` to the first sequence whose query range ends after `qb_start`.
        var s_adv = b.openWhile(.{seq_hint_in}, .{.i32});
        {
            const s = s_adv.before_carried[0];
            const in_b = b.cmpi(.slt, s, max_seqs_c);
            const safe_s = b.minsi(s, b.subi(max_seqs_c, c1));
            const s_end = b.scalarLoad(a.query_start_len, &.{b.toIndex(b.addi(safe_s, c1))});
            s_adv.yieldBefore(b.andi(in_b, b.cmpi(.sle, s_end, qb_start)), .{s});
        }
        {
            s_adv.yieldAfter(.{b.addi(s_adv.after_carried[0], c1)});
        }
        const first_seq = s_adv.results[0];

        waitOutputSlot(b, cfg, a, qb_slot);

        const z0_i = b.constIndex(0);
        const qb_slot_i = b.toIndex(qb_slot);
        const neg_inf_128 = b.splat(-std.math.inf(f32), &.{ 1, cfg.q_rows, LANES }, .f32);
        const zeros_128 = b.zeros(&.{ 1, cfg.q_rows, LANES }, .f32);
        const zeros_acc = b.zeros(&.{ 1, cfg.q_rows, cfg.head_dim }, .f32);
        for (0..@intCast(cfg.num_kv_heads)) |hu| {
            const h_idx = b.constIndex(@intCast(hu));
            b.vectorStoreAt(a.m_ref, neg_inf_128, &.{ h_idx, z0_i, z0_i });
            b.vectorStoreAt(a.l_ref, zeros_128, &.{ h_idx, z0_i, z0_i });
            b.vectorStoreAt(a.acc_ref, zeros_acc, &.{ h_idx, z0_i, z0_i });
        }

        // Process every sequence `s` overlapping `[qb_start, qb_end)` (typically exactly 1 in prefill).
        var s_lp = b.openWhile(.{ first_seq, loaded_seq_in }, .{ .i32, .i32 });
        {
            const s = s_lp.before_carried[0];
            const in_b = b.cmpi(.slt, s, max_seqs_c);
            const safe_s = b.minsi(s, b.subi(max_seqs_c, c1));
            const s_start = b.scalarLoad(a.query_start_len, &.{b.toIndex(safe_s)});
            s_lp.yieldBefore(b.andi(in_b, b.cmpi(.slt, s_start, qb_end)), s_lp.before_carried);
        }
        {
            const s = s_lp.after_carried[0];
            const cur_loaded = s_lp.after_carried[1];
            const s_q_start = b.scalarLoad(a.query_start_len, &.{b.toIndex(s)});
            const s_q_end = b.scalarLoad(a.query_start_len, &.{b.toIndex(b.addi(s, c1))});
            const s_kv_len = b.scalarLoad(a.kv_lens, &.{b.toIndex(s)});
            const s_nonempty = b.andi(b.cmpi(.slt, s_q_start, s_q_end), b.cmpi(.sgt, s_kv_len, c0));

            var if_ne = b.openIfElse(s_nonempty, .{.i32});
            {
                var if_lt = b.openIf(b.cmpi(.ne, s, cur_loaded));
                {
                    const p_sem = b.semAt(a.page_sem, &.{c0});
                    const p_src = b.memRefAt(a.block_table, &.{ s, c0 }, &.{cfg.pages_per_seq_pad}, &.{});
                    const p_dst = b.memRefAt(a.seq_pages_smem, &.{c0}, &.{cfg.pages_per_seq_pad}, &.{});
                    b.enqueueDma(p_src, p_dst, p_sem, .{});
                    b.waitDma2(p_sem, p_src, p_dst, .{});
                    if_lt.close();
                }

                const num_t = b.minsi(
                    divByConst(b, b.addi(s_kv_len, b.constant(.i32, cfg.kv_tile - 1)), cfg.kv_tile),
                    b.constant(.i32, cfg.num_kv_tiles_pad),
                );
                const t0 = nextActiveTile(b, a, qb_slot, c0, num_t);
                var if_t0 = b.openIf(b.cmpi(.slt, t0, num_t));
                {
                    const q_global = b.addi(b.splat(qb_start, &.{ cfg.q_rows, cfg.kv_tile }, .i32), q_local_kv);
                    const row_in_seq = b.andi(
                        b.cmpi(.sge, q_global, b.splat(s_q_start, &.{ cfg.q_rows, cfg.kv_tile }, .i32)),
                        b.cmpi(.slt, q_global, b.splat(s_q_end, &.{ cfg.q_rows, cfg.kv_tile }, .i32)),
                    );

                    transferKvTile(b, cfg, a, t0, c0, false);

                    var t_lp = b.openWhile(.{ t0, c0 }, .{ .i32, .i32 });
                    {
                        t_lp.yieldBefore(b.cmpi(.slt, t_lp.before_carried[0], num_t), t_lp.before_carried);
                    }
                    {
                        const t = t_lp.after_carried[0];
                        const buf_s = t_lp.after_carried[1];
                        const next_buf = b.subi(c1, buf_s);
                        const next_t = nextActiveTile(b, a, qb_slot, b.addi(t, c1), num_t);

                        var if_nt = b.openIf(b.cmpi(.slt, next_t, num_t));
                        {
                            transferKvTile(b, cfg, a, next_t, next_buf, false);
                            if_nt.close();
                        }
                        transferKvTile(b, cfg, a, t, buf_s, true);

                        // Unpack [q_rows, kv_tile] bitmask from bits_buf[qb_slot] in VPU.
                        const w_base = b.muli(t, b.constant(.i32, cfg.words_per_kv_tile));
                        const num_halves: usize = @intCast(@divExact(cfg.kv_tile, LANES));
                        const bit_halves = b.arena.allocator().alloc(mtt.Value, num_halves) catch @panic("sparse_attention OOM");
                        for (0..num_halves) |hi| {
                            const w_off = if (hi == 0) w_base else b.addi(w_base, b.constant(.i32, @as(i64, @intCast(hi)) * 4));
                            const w_chunk = b.assumeMultiple(b.andi(w_off, b.constant(.i32, -128)), 128);
                            const bits_128 = b.shapeCast(
                                b.vectorLoadShape(a.bits_buf, &.{ qb_slot_i, z0_i, b.toIndex(w_chunk) }, &.{ 1, cfg.q_blk, LANES }),
                                &.{ cfg.q_blk, LANES },
                            );
                            const in_chunk = b.andi(w_off, b.constant(.i32, 127));
                            const g_idx = b.addi(b.splat(in_chunk, &.{ cfg.q_blk, LANES }, .i32), col_div32_qblk);
                            const w_qblk = b.dynamicGather(bits_128, g_idx, &.{1});
                            const w_rows = if (cfg.hg == 1) w_qblk else blk_rep: {
                                const num_strips: usize = @intCast(@divExact(cfg.q_blk, 8));
                                const hg_u: usize = @intCast(cfg.hg);
                                const out_chunks = b.arena.allocator().alloc(mtt.Value, num_strips * hg_u) catch @panic("sparse_attention OOM");
                                for (0..num_strips) |si| {
                                    const strip = if (num_strips == 1)
                                        w_qblk
                                    else
                                        b.vectorExtractStridedSlice(w_qblk, &.{ @as(i64, @intCast(si)) * 8, 0 }, &.{ 8, LANES }, &.{ 1, 1 });
                                    for (0..hg_u) |ci| {
                                        out_chunks[si * hg_u + ci] = b.dynamicGather(strip, rep_idx[ci], &.{0});
                                    }
                                }
                                if (out_chunks.len <= 16) {
                                    break :blk_rep b.concatenate(out_chunks, 0);
                                }
                                const n_groups = @divCeil(out_chunks.len, 16);
                                const groups = b.arena.allocator().alloc(mtt.Value, n_groups) catch @panic("sparse_attention OOM");
                                for (0..n_groups) |gi| {
                                    const sl = out_chunks[gi * 16 .. @min((gi + 1) * 16, out_chunks.len)];
                                    groups[gi] = if (sl.len == 1) sl[0] else b.concatenate(sl, 0);
                                }
                                break :blk_rep b.concatenate(groups, 0);
                            };
                            bit_halves[hi] = b.cmpi(.ne, b.andi(b.shrui(w_rows, col_mod32_qrows), ones_qrows_128), zeros_qrows_128);
                        }
                        const bit_mask = if (num_halves == 1) bit_halves[0] else b.concatenate(bit_halves, 1);

                        const k_base = b.muli(t, kv_tile_c);
                        const rem_k = b.subi(s_kv_len, k_base);
                        const col_in_seq = b.cmpi(.slt, col_iota_kv, b.splat(rem_k, &.{ cfg.q_rows, cfg.kv_tile }, .i32));
                        const score_mask = b.andi(bit_mask, b.andi(row_in_seq, col_in_seq));
                        const kv_mask = b.cmpi(.slt, kv_row_iota_hd, b.splat(rem_k, &.{ cfg.kv_tile, cfg.head_dim }, .i32));

                        const slot_ref = b.memRefAt(a.kv_buf, &.{ buf_s, c0, c0, c0, c0 }, &.{ cfg.pages_per_kv_tile, cfg.page_size, 2 * cfg.num_kv_heads, cfg.head_dim }, &.{});
                        const flat_kv = b.memRefReshape(slot_ref, &.{ cfg.kvFlatRows(), cfg.head_dim });

                        for (0..@intCast(cfg.num_kv_heads)) |hu| {
                            const h_i64: i64 = @intCast(hu);
                            const h_idx = b.constIndex(h_i64);
                            const q_h = b.shapeCast(
                                b.vectorLoadShape(a.q_buf, &.{ qb_slot_i, h_idx, z0_i, z0_i }, &.{ 1, 1, cfg.q_rows, cfg.head_dim }),
                                &.{ cfg.q_rows, cfg.head_dim },
                            );
                            const kv = unpackKvFromFlat(b, flat_kv, cfg.kv_dtype, cfg.num_kv_heads, cfg.kv_tile, cfg.head_dim, h_i64, kv_mask);
                            const k_clean = if (cfg.q_dtype == cfg.kv_dtype) kv.k else kv.k.to(cfg.q_dtype);
                            onlineSoftmaxStep(b, a.m_ref, a.l_ref, a.acc_ref, h_idx, q_h, k_clean, kv.v, score_mask, cfg.q_rows, cfg.kv_tile, cfg.head_dim, cfg.kv_dtype, cfg.sm_scale);
                        }
                        t_lp.yieldAfter(.{ next_t, next_buf });
                    }
                    if_t0.close();
                }
                if_ne.yieldThen(.{s});
            }
            {
                if_ne.yieldElse(.{cur_loaded});
            }
            s_lp.yieldAfter(.{ b.addi(s, c1), if_ne.results[0] });
        }
        const loaded_seq_out = s_lp.results[1];

        // Finalize output for this Q-block: acc / max(l, 1.0).
        const z128 = b.zeros(&.{ cfg.q_rows, LANES }, .f32);
        const o128 = b.splat(@as(f32, 1.0), &.{ cfg.q_rows, LANES }, .f32);
        for (0..@intCast(cfg.num_kv_heads)) |hu| {
            const h_idx = b.constIndex(@intCast(hu));
            const l_val = b.shapeCast(b.vectorLoadShape(a.l_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, cfg.q_rows, LANES }), &.{ cfg.q_rows, LANES });
            const acc_val = b.shapeCast(b.vectorLoadShape(a.acc_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, cfg.q_rows, cfg.head_dim }), &.{ cfg.q_rows, cfg.head_dim });
            const denom = b.select(b.cmpf(.ogt, l_val, z128), l_val, o128);
            const out_f32 = b.divf(acc_val, broadcastCols(b, denom, cfg.head_dim));
            const out_q = if (cfg.q_dtype == .f32) out_f32 else out_f32.to(cfg.q_dtype);
            b.vectorStoreAt(a.o_buf, b.shapeCast(out_q, &.{ 1, 1, cfg.q_rows, cfg.head_dim }), &.{ qb_slot_i, h_idx, z0_i, z0_i });
        }
        enqueueOutputSlot(b, cfg, a, qb_slot, qb);
        qb_lp.yield(.{ first_seq, loaded_seq_out });
    }

    waitOutputSlot(b, cfg, a, c0);
    waitOutputSlot(b, cfg, a, c1);
}

/// SparseCore parallel bitmap builder (2 cores x 16 subcores = 32 parallel units):
/// For each 8-query tile (`[8, topk_pad]` i32 in HBM -> `[8, kv_words_pad]` i32 in HBM),
/// builds the exact 1-bit-per-key mask directly in SC VMEM and detects duplicate valid indices
/// in one pass (avoiding SC's 2046-word smem_tile cap so 128k–256k contexts stay on SparseCore),
/// replacing XLA's slow generic `bitwise_or` scatter fusion (~12.5 ms/layer -> ~0.15 ms/layer).
fn runBuildBitmapSc(b: *mtt.Builder, cfg: BuildBitmapScCfg) mtt.FinishError!void {
    std.debug.assert(cfg.lanes == 16);
    std.debug.assert(cfg.blk_rows == 4 or cfg.blk_rows == 8);
    std.debug.assert(@mod(cfg.num_q_pad, cfg.blk_rows) == 0 and cfg.num_q_pad >= cfg.blk_rows);
    std.debug.assert(@mod(cfg.topk_pad, 128) == 0 and cfg.topk_pad >= 128);
    std.debug.assert(@mod(cfg.kv_words_pad, 128) == 0 and cfg.kv_words_pad >= 128);
    std.debug.assert(@mod(cfg.num_kv_tiles_pad, 16) == 0 and cfg.num_kv_tiles_pad >= 16);
    std.debug.assert(cfg.words_per_kv_tile >= 1 and cfg.words_per_kv_tile <= 16 and (cfg.words_per_kv_tile & (cfg.words_per_kv_tile - 1)) == 0);
    std.debug.assert(@mod(cfg.seqs_pad, 16) == 0 and cfg.seqs_pad >= cfg.max_num_seqs);
    std.debug.assert(@mod(cfg.qsl_pad, 16) == 0 and cfg.qsl_pad >= cfg.max_num_seqs + 1);

    const units = cfg.num_cores * cfg.num_subcores;
    const dup_len = units * cfg.lanes;
    const num_blks = @divExact(cfg.num_q_pad, cfg.blk_rows);
    const blk_rows_u: usize = @intCast(cfg.blk_rows);
    const wpt = cfg.words_per_kv_tile;
    const chunk_w: i64 = @max(@as(i64, 128), 16 * wpt);
    std.debug.assert(@mod(cfg.kv_words_pad, chunk_w) == 0);

    const Spec = mtt.ArgSpec.Kind;
    const a = try b.declareArgsOpts(.{
        .core_idx = Spec{ .scalar = .i32 },
        .subcore_idx = Spec{ .scalar = .i32 },
        .indices = Spec{ .ref = .{ .shape = &.{ cfg.num_q_pad, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm } },
        .seq_lens = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .hbm } },
        .query_start_len = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .hbm } },
        .key_bits = Spec{ .ref = .{ .shape = &.{ cfg.num_q_pad, cfg.kv_words_pad }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .sub_tile_active = Spec{ .ref = .{ .shape = &.{ num_blks, cfg.num_kv_tiles_pad }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .dup_flags = Spec{ .ref = .{ .shape = &.{dup_len}, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .sl_buf = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .qsl_buf = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .idx_buf = Spec{ .ref = .{ .shape = &.{ cfg.blk_rows, cfg.topk_pad }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .bits_buf = Spec{ .ref = .{ .shape = &.{ cfg.blk_rows, cfg.kv_words_pad }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .act_buf = Spec{ .ref = .{ .shape = &.{cfg.num_kv_tiles_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .dup_buf = Spec{ .ref = .{ .shape = &.{cfg.lanes}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .dma_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
        .dimension_semantics = &.{ .core_parallel, .subcore_parallel },
        .iteration_bounds = &.{ cfg.num_cores, cfg.num_subcores },
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .sc_transform_indices = true,
        .scratch_operands = 7,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c5 = b.constant(.i32, 5);
    const blk_rows_c = b.constant(.i32, cfg.blk_rows);
    const c16 = b.constant(.i32, 16);
    const c31 = b.constant(.i32, 31);
    const topk_c = b.constant(.i32, cfg.topk);
    const num_q_c = b.constant(.i32, cfg.num_q_tokens);
    const max_seqs_c = b.constant(.i32, cfg.max_num_seqs);
    const words_c = b.constant(.i32, cfg.kv_words_pad);
    const tiles_pad_c = b.constant(.i32, cfg.num_kv_tiles_pad);
    const chunk_w_c = b.constant(.i32, chunk_w);
    const chunk_w_m1_c = b.constant(.i32, chunk_w - 1);
    const neg_chunk_w_c = b.constant(.i32, -chunk_w);
    const wpt_shift: i32 = @intCast(std.math.log2_int(u64, @intCast(wpt)));
    const wpt_shift_c = b.constant(.i32, wpt_shift);
    const tiles_per_vec = @divExact(@as(i64, 16), wpt);

    const zero_v = b.zeros(&.{cfg.lanes}, .i32);
    const ones_v = b.splat(@as(i32, 1), &.{cfg.lanes}, .i32);
    const lane_iota = b.iota(&.{cfg.lanes}, .i32, &.{0});

    const sem = b.semAt(a.dma_sem, &.{c0});
    b.enqueueDma(a.seq_lens, a.sl_buf, sem, .{});
    b.enqueueDma(a.query_start_len, a.qsl_buf, sem, .{});
    b.waitDma2(sem, a.seq_lens, a.sl_buf, .{});
    b.waitDma2(sem, a.query_start_len, a.qsl_buf, .{});

    const total_active_q = b.minsi(b.scalarLoad(a.qsl_buf, &.{b.constIndex(cfg.max_num_seqs)}), num_q_c);
    const unit = b.addi(b.muli(a.core_idx, b.constant(.i32, cfg.num_subcores)), a.subcore_idx);

    var blk_lp = b.openFor(unit, b.constant(.i32, num_blks), b.constant(.i32, units), .{zero_v});
    {
        const blk = blk_lp.iv;
        const dup_in = blk_lp.carried[0];
        const q_base = b.muli(blk, blk_rows_c);
        const blk_active = b.cmpi(.slt, q_base, total_active_q);

        // Zero act_buf once per block (only `num_kv_tiles_pad / 16` vector stores).
        var za = b.openFor(c0, tiles_pad_c, c16, .{});
        {
            b.vectorStoreAt(a.act_buf, zero_v, &.{b.toIndex(b.assumeMultiple(za.iv, 16))});
            za.close();
        }

        var if_act = b.openIfElse(blk_active, .{zero_v});
        {
            const idx_hbm = b.memRefSlice(a.indices, &.{ q_base, c0 }, &.{ cfg.blk_rows, cfg.topk_pad }, &.{});
            b.enqueueDma(idx_hbm, a.idx_buf, sem, .{});

            // Advance `seq_idx` to the first sequence covering `q_base`, and compute
            // `max_blk_sl` across the `blk_rows` queries so we only zero and DMA the active
            // prefix `[0..blk_words)` instead of all 4096 words (full 128k context).
            var s_init = b.openWhile(.{c0}, .{.i32});
            {
                const s = s_init.before_carried[0];
                const in_b = b.cmpi(.slt, s, max_seqs_c);
                const safe_s = b.minsi(s, b.subi(max_seqs_c, c1));
                const s_end = b.scalarLoad(a.qsl_buf, &.{b.toIndex(b.addi(safe_s, c1))});
                s_init.yieldBefore(b.andi(in_b, b.cmpi(.sle, s_end, q_base)), .{s});
            }
            {
                s_init.yieldAfter(.{b.addi(s_init.after_carried[0], c1)});
            }
            const first_seq = s_init.results[0];

            var sl_lp = b.openFor(c0, blk_rows_c, c1, .{ c0, first_seq });
            {
                const r = sl_lp.iv;
                const cur_max = sl_lp.carried[0];
                const r_seq_in = sl_lp.carried[1];
                const q_idx = b.addi(q_base, r);
                var s_adv0 = b.openWhile(.{r_seq_in}, .{.i32});
                {
                    const s = s_adv0.before_carried[0];
                    const in_b = b.cmpi(.slt, s, max_seqs_c);
                    const safe_s = b.minsi(s, b.subi(max_seqs_c, c1));
                    const s_end = b.scalarLoad(a.qsl_buf, &.{b.toIndex(b.addi(safe_s, c1))});
                    s_adv0.yieldBefore(b.andi(in_b, b.cmpi(.sle, s_end, q_idx)), .{s});
                }
                {
                    s_adv0.yieldAfter(.{b.addi(s_adv0.after_carried[0], c1)});
                }
                const cur_s = s_adv0.results[0];
                const row_valid = b.andi(b.cmpi(.slt, q_idx, total_active_q), b.cmpi(.slt, cur_s, max_seqs_c));
                const safe_cur_s = b.minsi(cur_s, b.subi(max_seqs_c, c1));
                const r_sl = b.select(row_valid, b.scalarLoad(a.sl_buf, &.{b.toIndex(safe_cur_s)}), c0);
                sl_lp.yield(.{ b.maxsi(cur_max, r_sl), cur_s });
            }
            const max_blk_sl = sl_lp.results[0];
            const raw_words = b.shrui(b.addi(max_blk_sl, c31), c5);
            const blk_words = b.minsi(words_c, b.andi(b.addi(raw_words, chunk_w_m1_c), neg_chunk_w_c));

            b.waitDma2(sem, idx_hbm, a.idx_buf, .{});

            var if_nz_words = b.openIfElse(b.cmpi(.sgt, blk_words, c0), .{zero_v});
            {
                var r_lp = b.openFor(c0, blk_rows_c, c1, .{ dup_in, first_seq });
                {
                    const r = r_lp.iv;
                    const r_dup = r_lp.carried[0];
                    const r_seq_in = r_lp.carried[1];
                    const q_idx = b.addi(q_base, r);
                    const bits_row = b.memRefAt(a.bits_buf, &.{ r, c0 }, &.{cfg.kv_words_pad}, &.{});

                    // Zero only `[0..blk_words)` in VMEM.
                    var zr = b.openFor(c0, blk_words, c16, .{});
                    {
                        b.vectorStoreAt(bits_row, zero_v, &.{b.toIndex(b.assumeMultiple(zr.iv, 16))});
                        zr.close();
                    }

                    // Advance `r_seq` to the sequence owning `q_idx`.
                    var s_adv = b.openWhile(.{r_seq_in}, .{.i32});
                    {
                        const s = s_adv.before_carried[0];
                        const in_b = b.cmpi(.slt, s, max_seqs_c);
                        const safe_s = b.minsi(s, b.subi(max_seqs_c, c1));
                        const s_end = b.scalarLoad(a.qsl_buf, &.{b.toIndex(b.addi(safe_s, c1))});
                        s_adv.yieldBefore(b.andi(in_b, b.cmpi(.sle, s_end, q_idx)), .{s});
                    }
                    {
                        s_adv.yieldAfter(.{b.addi(s_adv.after_carried[0], c1)});
                    }
                    const cur_s = s_adv.results[0];
                    const row_valid = b.andi(b.cmpi(.slt, q_idx, total_active_q), b.cmpi(.slt, cur_s, max_seqs_c));
                    const safe_cur_s = b.minsi(cur_s, b.subi(max_seqs_c, c1));
                    const r_sl = b.select(row_valid, b.scalarLoad(a.sl_buf, &.{b.toIndex(safe_cur_s)}), c0);

                    var if_r = b.openIfElse(b.cmpi(.sgt, r_sl, c0), .{zero_v});
                    {
                        const r_idx = b.toIndex(r);
                        const c3 = b.constant(.i32, 3);
                        const c4 = b.constant(.i32, 4);
                        const c8 = b.constant(.i32, 8);
                        const c12 = b.constant(.i32, 12);
                        const c15 = b.constant(.i32, 15);
                        const c32 = b.constant(.i32, 32);
                        const c_ffff = b.constant(.i32, 0xFFFF);
                        const c_0xf = b.constant(.i32, 0xF);
                        const topk_v = b.splat(topk_c, &.{cfg.lanes}, .i32);
                        const r_sl_v = b.splat(r_sl, &.{cfg.lanes}, .i32);
                        const c3_v = b.splat(c3, &.{cfg.lanes}, .i32);
                        const c15_v = b.splat(c15, &.{cfg.lanes}, .i32);
                        const lane_mod4 = b.andi(lane_iota, c3_v);
                        const is_end_of_quad = b.cmpi(.eq, lane_mod4, c3_v);
                        const next_lane = b.minsi(b.addi(lane_iota, ones_v), c15_v);

                        // Accumulate duplicate hits directly into a 16-lane vector `dup_v`
                        // (zero cross-lane `dynamicGather` or VPU->scalar `vectorExtract` per update).
                        const orBitWordVmem = struct {
                            fn update(
                                bb: *mtt.Builder,
                                bits_row_: mtt.Value,
                                iota_: mtt.Value,
                                zv_: mtt.Value,
                                c4_: mtt.Value,
                                c15_: mtt.Value,
                                c16_: mtt.Value,
                                w_: mtt.Value,
                                mask_: mtt.Value,
                                dup_v_in_: mtt.Value,
                            ) mtt.Value {
                                const w_base = bb.toIndex(bb.assumeMultiple(bb.muli(bb.shrui(w_, c4_), c16_), 16));
                                const w_lane = bb.andi(w_, c15_);
                                const w_lane_v = bb.splat(w_lane, &.{16}, .i32);
                                const v_old = bb.vectorLoadShape(bits_row_, &.{w_base}, &.{16});
                                const m_v = bb.select(bb.cmpi(.eq, iota_, w_lane_v), bb.splat(mask_, &.{16}, .i32), zv_);
                                bb.vectorStoreAt(bits_row_, bb.ori(v_old, m_v), &.{w_base});
                                return bb.ori(dup_v_in_, bb.andi(v_old, m_v));
                            }
                        }.update;

                        const scPopCount16 = struct {
                            fn count(bb: *mtt.Builder, iota_: mtt.Value, mask_i1: mtt.Value, zv: mtt.Value, ov: mtt.Value) mtt.Value {
                                var acc = bb.select(mask_i1, ov, zv);
                                inline for (.{ 8, 4, 2, 1 }) |d| {
                                    const partner = bb.dynamicGather(acc, bb.xori(iota_, bb.splat(@as(i32, d), &.{16}, .i32)), &.{0});
                                    acc = bb.addi(acc, partner);
                                }
                                return bb.vectorExtract(acc, &.{0});
                            }
                        }.count;

                        const scAll16 = struct {
                            fn all(bb: *mtt.Builder, iota_: mtt.Value, mask_i1: mtt.Value, zv: mtt.Value, ov: mtt.Value) mtt.Value {
                                var acc = bb.select(mask_i1, ov, zv);
                                inline for (.{ 8, 4, 2, 1 }) |d| {
                                    const partner = bb.dynamicGather(acc, bb.xori(iota_, bb.splat(@as(i32, d), &.{16}, .i32)), &.{0});
                                    acc = bb.andi(acc, partner);
                                }
                                return bb.vectorExtract(acc, &.{0});
                            }
                        }.all;

                        var k_lp = b.openFor(c0, b.constant(.i32, cfg.topk_pad), c16, .{r_dup});
                        {
                            const ti = k_lp.iv;
                            const d_cur = k_lp.carried[0];
                            const v = b.vectorLoadShape(a.idx_buf, &.{ r_idx, b.toIndex(b.assumeMultiple(ti, 16)) }, &.{cfg.lanes});
                            const ti_v = b.addi(b.splat(ti, &.{cfg.lanes}, .i32), lane_iota);
                            const valid_v = b.andi(b.cmpi(.slt, ti_v, topk_v), b.andi(b.cmpi(.sge, v, zero_v), b.cmpi(.slt, v, r_sl_v)));

                            // Fast path: test 16 valid 4-aligned quads in ONE 16-lane reduction
                            // (hits ~99% of iterations on compressed-indexer models like Qwen4,
                            // and also covers 4-aligned 16-contiguous runs with a 3-compare scalar check).
                            const v_next = b.dynamicGather(v, next_lane, &.{0});
                            const ok_mod4 = b.cmpi(.eq, b.andi(v, c3_v), lane_mod4);
                            const ok_step = b.ori(is_end_of_quad, b.cmpi(.eq, v_next, b.addi(v, ones_v)));
                            const is_quad4 = b.cmpi(.ne, scAll16(b, lane_iota, b.andi(valid_v, b.andi(ok_mod4, ok_step)), zero_v, ones_v), c0);

                            var if_quad_fast = b.openIfElse(is_quad4, .{zero_v});
                            {
                                const v0 = b.vectorExtract(v, &.{0});
                                const v4 = b.vectorExtract(v, &.{4});
                                const v8 = b.vectorExtract(v, &.{8});
                                const v12 = b.vectorExtract(v, &.{12});
                                const is_q_contig = b.andi(
                                    b.cmpi(.eq, v4, b.addi(v0, c4)),
                                    b.andi(b.cmpi(.eq, v8, b.addi(v0, c8)), b.cmpi(.eq, v12, b.addi(v0, c12))),
                                );
                                var if_qc = b.openIfElse(is_q_contig, .{zero_v});
                                {
                                    const w = b.shrui(v0, c5);
                                    const off = b.andi(v0, c31);
                                    const lo_mask = b.shli(c_ffff, off);
                                    const dup0 = orBitWordVmem(b, bits_row, lane_iota, zero_v, c4, c15, c16, w, lo_mask, d_cur);
                                    var if_hi = b.openIfElse(b.cmpi(.sgt, off, c16), .{zero_v});
                                    {
                                        const hi_mask = b.shrui(c_ffff, b.subi(c32, off));
                                        const dup1 = orBitWordVmem(b, bits_row, lane_iota, zero_v, c4, c15, c16, b.addi(w, c1), hi_mask, dup0);
                                        if_hi.yieldThen(.{dup1});
                                    }
                                    {
                                        if_hi.yieldElse(.{dup0});
                                    }
                                    if_qc.yieldThen(.{if_hi.results[0]});
                                }
                                {
                                    var q_dup = d_cur;
                                    inline for (.{ v0, v4, v8, v12 }) |gp| {
                                        const w = b.shrui(gp, c5);
                                        const bit4 = b.shli(c_0xf, b.andi(gp, c31));
                                        q_dup = orBitWordVmem(b, bits_row, lane_iota, zero_v, c4, c15, c16, w, bit4, q_dup);
                                    }
                                    if_qc.yieldElse(.{q_dup});
                                }
                                if_quad_fast.yieldThen(.{if_qc.results[0]});
                            }
                            {
                                const valid_cnt = scPopCount16(b, lane_iota, valid_v, zero_v, ones_v);
                                var if_any = b.openIfElse(b.cmpi(.sgt, valid_cnt, c0), .{zero_v});
                                {
                                    var if_full = b.openIfElse(b.cmpi(.eq, valid_cnt, c16), .{zero_v});
                                    {
                                        const v0 = b.vectorExtract(v, &.{0});
                                        const v15 = b.vectorExtract(v, &.{15});
                                        var if_maybe_contig = b.openIfElse(b.cmpi(.eq, v15, b.addi(v0, c15)), .{.i32});
                                        {
                                            const is_ramp_v = b.cmpi(.eq, v, b.addi(b.splat(v0, &.{cfg.lanes}, .i32), lane_iota));
                                            if_maybe_contig.yieldThen(.{scAll16(b, lane_iota, is_ramp_v, zero_v, ones_v)});
                                        }
                                        {
                                            if_maybe_contig.yieldElse(.{c0});
                                        }
                                        const is_contig = b.cmpi(.ne, if_maybe_contig.results[0], c0);

                                        var if_contig = b.openIfElse(is_contig, .{zero_v});
                                        {
                                            const w = b.shrui(v0, c5);
                                            const off = b.andi(v0, c31);
                                            const lo_mask = b.shli(c_ffff, off);
                                            const dup0 = orBitWordVmem(b, bits_row, lane_iota, zero_v, c4, c15, c16, w, lo_mask, d_cur);
                                            var if_hi = b.openIfElse(b.cmpi(.sgt, off, c16), .{zero_v});
                                            {
                                                const hi_mask = b.shrui(c_ffff, b.subi(c32, off));
                                                const dup1 = orBitWordVmem(b, bits_row, lane_iota, zero_v, c4, c15, c16, b.addi(w, c1), hi_mask, dup0);
                                                if_hi.yieldThen(.{dup1});
                                            }
                                            {
                                                if_hi.yieldElse(.{dup0});
                                            }
                                            if_contig.yieldThen(.{if_hi.results[0]});
                                        }
                                        {
                                            var g_dup = d_cur;
                                            inline for (0..16) |lane| {
                                                const pos = b.vectorExtract(v, &.{@as(i64, @intCast(lane))});
                                                const w = b.shrui(pos, c5);
                                                const bit = b.shli(c1, b.andi(pos, c31));
                                                g_dup = orBitWordVmem(b, bits_row, lane_iota, zero_v, c4, c15, c16, w, bit, g_dup);
                                            }
                                            if_contig.yieldElse(.{g_dup});
                                        }
                                        if_full.yieldThen(.{if_contig.results[0]});
                                    }
                                    {
                                        var p_dup = d_cur;
                                        inline for (0..16) |lane| {
                                            const pos = b.vectorExtract(v, &.{@as(i64, @intCast(lane))});
                                            const ok_pos = b.andi(
                                                b.cmpi(.slt, b.addi(ti, b.constant(.i32, @as(i64, @intCast(lane)))), topk_c),
                                                b.andi(b.cmpi(.sge, pos, c0), b.cmpi(.slt, pos, r_sl)),
                                            );
                                            var if_ok = b.openIfElse(ok_pos, .{zero_v});
                                            {
                                                const w = b.shrui(pos, c5);
                                                const bit = b.shli(c1, b.andi(pos, c31));
                                                if_ok.yieldThen(.{orBitWordVmem(b, bits_row, lane_iota, zero_v, c4, c15, c16, w, bit, p_dup)});
                                            }
                                            {
                                                if_ok.yieldElse(.{p_dup});
                                            }
                                            p_dup = if_ok.results[0];
                                        }
                                        if_full.yieldElse(.{p_dup});
                                    }
                                    if_any.yieldThen(.{if_full.results[0]});
                                }
                                {
                                    if_any.yieldElse(.{d_cur});
                                }
                                if_quad_fast.yieldElse(.{if_any.results[0]});
                            }
                            k_lp.yield(.{if_quad_fast.results[0]});
                        }
                        if_r.yieldThen(.{k_lp.results[0]});
                    }
                    {
                        if_r.yieldElse(.{r_dup});
                    }
                    r_lp.yield(.{ if_r.results[0], cur_s });
                }

                // Compute `act_buf[0..blk_tiles)` directly in VMEM from the active `[0..blk_words)`
                // slice of `bits_buf` (eliminating XLA's full `[num_q_pad, 4096]` reduction).
                const blk_tiles = b.shrui(blk_words, wpt_shift_c);
                var t_lp = b.openFor(c0, blk_tiles, c16, .{});
                {
                    const t_base = b.assumeMultiple(t_lp.iv, 16);
                    const w_start = b.shli(t_base, wpt_shift_c);
                    var packed_act = zero_v;
                    for (0..@intCast(wpt)) |gu| {
                        const g_i64: i64 = @intCast(gu);
                        const w_off = b.assumeMultiple(b.addi(w_start, b.constant(.i32, g_i64 * 16)), 16);
                        var row_or = zero_v;
                        for (0..blk_rows_u) |ru| {
                            const rv = b.vectorLoadShape(a.bits_buf, &.{ b.constIndex(@as(i64, @intCast(ru))), b.toIndex(w_off) }, &.{cfg.lanes});
                            row_or = if (ru == 0) rv else b.ori(row_or, rv);
                        }
                        var fold_d: i64 = 1;
                        while (fold_d < wpt) : (fold_d *= 2) {
                            const partner = b.dynamicGather(row_or, b.xori(lane_iota, b.splat(@as(i32, @intCast(fold_d)), &.{cfg.lanes}, .i32)), &.{0});
                            row_or = b.ori(row_or, partner);
                        }
                        const dst_lo = g_i64 * tiles_per_vec;
                        const dst_hi = dst_lo + tiles_per_vec;
                        const src_idx = b.shli(b.subi(lane_iota, b.splat(@as(i32, @intCast(dst_lo)), &.{cfg.lanes}, .i32)), b.splat(wpt_shift, &.{cfg.lanes}, .i32));
                        const safe_src = b.andi(src_idx, b.splat(@as(i32, 15), &.{cfg.lanes}, .i32));
                        const gathered = b.dynamicGather(row_or, safe_src, &.{0});
                        const in_dst = b.andi(
                            b.cmpi(.sge, lane_iota, b.splat(@as(i32, @intCast(dst_lo)), &.{cfg.lanes}, .i32)),
                            b.cmpi(.slt, lane_iota, b.splat(@as(i32, @intCast(dst_hi)), &.{cfg.lanes}, .i32)),
                        );
                        packed_act = b.select(in_dst, gathered, packed_act);
                    }
                    b.vectorStoreAt(a.act_buf, b.select(b.cmpi(.ne, packed_act, zero_v), ones_v, zero_v), &.{b.toIndex(t_base)});
                    t_lp.close();
                }

                // DMA only the active `[0..blk_words)` prefix of `bits_buf` to HBM in `chunk_w` chunks.
                const chunk_w_i32: i32 = @intCast(chunk_w);
                var d_enq = b.openFor(c0, blk_words, chunk_w_c, .{});
                {
                    const d_off = b.assumeMultiple(d_enq.iv, chunk_w_i32);
                    const src_c = b.memRefSlice(a.bits_buf, &.{ c0, d_off }, &.{ cfg.blk_rows, chunk_w }, &.{});
                    const dst_c = b.memRefSlice(a.key_bits, &.{ q_base, d_off }, &.{ cfg.blk_rows, chunk_w }, &.{});
                    b.enqueueDma(src_c, dst_c, sem, .{});
                    d_enq.close();
                }
                var d_wait = b.openFor(c0, blk_words, chunk_w_c, .{});
                {
                    const d_off = b.assumeMultiple(d_wait.iv, chunk_w_i32);
                    const src_c = b.memRefSlice(a.bits_buf, &.{ c0, d_off }, &.{ cfg.blk_rows, chunk_w }, &.{});
                    const dst_c = b.memRefSlice(a.key_bits, &.{ q_base, d_off }, &.{ cfg.blk_rows, chunk_w }, &.{});
                    b.waitDma2(sem, src_c, dst_c, .{});
                    d_wait.close();
                }
                if_nz_words.yieldThen(.{r_lp.results[0]});
            }
            {
                if_nz_words.yieldElse(.{dup_in});
            }
            if_act.yieldThen(.{if_nz_words.results[0]});
        }
        {
            if_act.yieldElse(.{dup_in});
        }

        const act_hbm = b.memRefAt(a.sub_tile_active, &.{ blk, c0 }, &.{cfg.num_kv_tiles_pad}, &.{});
        b.enqueueDma(a.act_buf, act_hbm, sem, .{});
        b.waitDma2(sem, a.act_buf, act_hbm, .{});
        blk_lp.yield(.{if_act.results[0]});
    }

    b.vectorStoreAt(a.dup_buf, blk_lp.results[0], &.{b.constIndex(0)});
    const dup_hbm = b.memRefSlice(a.dup_flags, &.{b.muli(unit, c16)}, &.{cfg.lanes}, &.{});
    b.enqueueDma(a.dup_buf, dup_hbm, sem, .{});
    b.waitDma2(sem, a.dup_buf, dup_hbm, .{});
}

fn divByConstVec(b: *mtt.Builder, val: mtt.Value, comptime_d: i64, lanes: i64) mtt.Value {
    if (comptime_d == 1) return val;
    if (std.math.isPowerOfTwo(@as(u64, @intCast(comptime_d)))) {
        const shift: i32 = @intCast(std.math.log2_int(u64, @intCast(comptime_d)));
        return b.shrui(val, b.splat(shift, &.{lanes}, .i32));
    }
    return b.divsi(val, b.splat(@as(i32, @intCast(comptime_d)), &.{lanes}, .i32));
}

fn modByConstVec(b: *mtt.Builder, val: mtt.Value, comptime_d: i64, lanes: i64) mtt.Value {
    if (comptime_d == 1) return b.zeros(&.{lanes}, .i32);
    if (std.math.isPowerOfTwo(@as(u64, @intCast(comptime_d)))) {
        return b.andi(val, b.splat(@as(i32, @intCast(comptime_d - 1)), &.{lanes}, .i32));
    }
    return b.remsi(val, b.splat(@as(i32, @intCast(comptime_d)), &.{lanes}, .i32));
}

fn mulByConstVec(b: *mtt.Builder, val: mtt.Value, comptime_d: i64, lanes: i64) mtt.Value {
    if (comptime_d == 1) return val;
    if (std.math.isPowerOfTwo(@as(u64, @intCast(comptime_d)))) {
        const shift: i32 = @intCast(std.math.log2_int(u64, @intCast(comptime_d)));
        return b.shli(val, b.splat(shift, &.{lanes}, .i32));
    }
    return b.muli(val, b.splat(@as(i32, @intCast(comptime_d)), &.{lanes}, .i32));
}

fn scPrefixSum16(b: *mtt.Builder, vec: mtt.Value) mtt.Value {
    const all_ones = b.splat(@as(i64, 1), &.{16}, .i1);
    return b.scan(vec, .sum, all_ones);
}

/// SparseCore parallel physical-run preparer (2 cores x 16 subcores = 32 parallel units,
/// `needs_layout_passes = false` with hardware `tpu.scan` + `loadGather` + `storeScatter`).
/// For each query row, resolves valid logical indices through `block_table` into flat physical
/// KV slots, compacts contiguous physical runs (dropping all `-1` / out-of-range entries while
/// preserving duplicate indices as separate runs), and emits `(run_phys, run_len, run_meta)`
/// where `run_meta[q, 0] = raw_runs` and `run_meta[q, 1] = total_tokens`.
fn runPrepareRunsSc(b: *mtt.Builder, cfg: PrepareRunsScCfg) mtt.FinishError!void {
    std.debug.assert(cfg.lanes == 16);
    std.debug.assert(@mod(cfg.topk_pad, LANES) == 0 and cfg.topk_pad >= LANES);
    std.debug.assert(@mod(cfg.pages_per_seq_pad, LANES) == 0 and cfg.pages_per_seq_pad >= cfg.pages_per_seq);
    std.debug.assert(@mod(cfg.seqs_pad, LANES) == 0 and cfg.seqs_pad >= cfg.max_num_seqs);
    std.debug.assert(@mod(cfg.qsl_pad, LANES) == 0 and cfg.qsl_pad >= cfg.max_num_seqs + 1);

    const units = cfg.num_cores * cfg.num_subcores;
    const Spec = mtt.ArgSpec.Kind;
    const a = try b.declareArgsOpts(.{
        .core_idx = Spec{ .scalar = .i32 },
        .subcore_idx = Spec{ .scalar = .i32 },
        .indices = Spec{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm } },
        .block_table = Spec{ .ref = .{ .shape = &.{ cfg.max_num_seqs, cfg.pages_per_seq_pad }, .dtype = .i32, .memory_space = .hbm } },
        .seq_lens = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .hbm } },
        .query_start_len = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .hbm } },
        .run_phys = Spec{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .run_len = Spec{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .run_meta = Spec{ .ref = .{ .shape = &.{ cfg.num_q_tokens, LANES }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .sl_buf = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .qsl_buf = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .bt_buf = Spec{ .ref = .{ .shape = &.{cfg.pages_per_seq_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .idx_buf = Spec{ .ref = .{ .shape = &.{cfg.topk_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .out_phys_buf = Spec{ .ref = .{ .shape = &.{cfg.topk_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .out_len_buf = Spec{ .ref = .{ .shape = &.{cfg.topk_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .out_meta_buf = Spec{ .ref = .{ .shape = &.{LANES}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .dma_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
        .dimension_semantics = &.{ .core_parallel, .subcore_parallel },
        .iteration_bounds = &.{ cfg.num_cores, cfg.num_subcores },
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .sc_transform_indices = true,
        .scratch_operands = 8,
    });

    const scalarVmem = struct {
        fn load(bb: *mtt.Builder, ref: mtt.Value, idx: mtt.Value) mtt.Value {
            return bb.vectorExtract(bb.loadGather(ref, &.{bb.splat(idx, &.{16}, .i32)}, .{}), &.{0});
        }
    }.load;

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c16 = b.constant(.i32, cfg.lanes);
    const max_seqs_c = b.constant(.i32, cfg.max_num_seqs);
    const num_q_c = b.constant(.i32, cfg.num_q_tokens);
    const topk_pad_c = b.constant(.i32, cfg.topk_pad);

    const zero_v = b.zeros(&.{cfg.lanes}, .i32);
    const ones_v = b.splat(@as(i32, 1), &.{cfg.lanes}, .i32);
    const neg1_v = b.splat(@as(i32, -1), &.{cfg.lanes}, .i32);
    const neg2_v = b.splat(@as(i32, -2), &.{cfg.lanes}, .i32);
    const topk_v = b.splat(@as(i32, @intCast(cfg.topk)), &.{cfg.lanes}, .i32);
    const max_page_v = b.splat(@as(i32, @intCast(cfg.pages_per_seq - 1)), &.{cfg.lanes}, .i32);
    const max_phys_page_v = b.splat(@as(i32, @intCast(cfg.total_num_pages - 1)), &.{cfg.lanes}, .i32);
    const max_idx_v = b.splat(@as(i32, @intCast(cfg.topk_pad - 1)), &.{cfg.lanes}, .i32);
    const lane_iota = b.iota(&.{cfg.lanes}, .i32, &.{0});
    const is_lane0 = b.cmpi(.eq, lane_iota, zero_v);
    const is_lane1 = b.cmpi(.eq, lane_iota, ones_v);

    const sem = b.semAt(a.dma_sem, &.{c0});
    b.enqueueDma(a.seq_lens, a.sl_buf, sem, .{});
    b.enqueueDma(a.query_start_len, a.qsl_buf, sem, .{});
    b.waitDma2(sem, a.seq_lens, a.sl_buf, .{});
    b.waitDma2(sem, a.query_start_len, a.qsl_buf, .{});

    // Zero all 128 words of out_meta_buf once; per-query updates write only words 0..15.
    var zm = b.openFor(c0, b.constant(.i32, LANES), c16, .{});
    {
        b.vectorStoreAt(a.out_meta_buf, zero_v, &.{b.toIndex(zm.iv)});
        zm.close();
    }

    const total_active_q = b.minsi(
        b.maxsi(scalarVmem(b, a.qsl_buf, max_seqs_c), c0),
        num_q_c,
    );
    // Interleave across the 2 SparseCores first so small batches (2..32) use both cores.
    const unit = b.addi(b.muli(a.subcore_idx, b.constant(.i32, cfg.num_cores)), a.core_idx);

    var q_lp = b.openFor(unit, num_q_c, b.constant(.i32, units), .{});
    {
        const q = q_lp.iv;
        const meta_dst = b.memRefAt(a.run_meta, &.{ q, c0 }, &.{LANES}, &.{});

        var if_act = b.openIfElse(b.cmpi(.slt, q, total_active_q), .{});
        {
            // Binary search smallest `s` in [0, max_num_seqs] with qsl[s + 1] > q.
            var bs_lp = b.openWhile(.{ c0, max_seqs_c }, .{ .i32, .i32 });
            {
                bs_lp.yieldBefore(b.cmpi(.slt, bs_lp.before_carried[0], bs_lp.before_carried[1]), bs_lp.before_carried);
            }
            {
                const lo = bs_lp.after_carried[0];
                const hi = bs_lp.after_carried[1];
                const mid = b.shrui(b.addi(lo, hi), c1);
                const end_q = scalarVmem(b, a.qsl_buf, b.addi(mid, c1));
                const go_right = b.cmpi(.sle, end_q, q);
                bs_lp.yieldAfter(.{ b.select(go_right, b.addi(mid, c1), lo), b.select(go_right, hi, mid) });
            }
            const seq_idx = bs_lp.results[0];
            const row_valid = b.cmpi(.slt, seq_idx, max_seqs_c);
            const safe_seq = b.minsi(seq_idx, b.subi(max_seqs_c, c1));
            const q_sl = b.select(row_valid, scalarVmem(b, a.sl_buf, safe_seq), c0);

            var if_sl = b.openIfElse(b.cmpi(.sgt, q_sl, c0), .{});
            {
                const idx_src = b.memRefAt(a.indices, &.{ q, c0 }, &.{cfg.topk_pad}, &.{});
                const bt_src = b.memRefAt(a.block_table, &.{ safe_seq, c0 }, &.{cfg.pages_per_seq_pad}, &.{});
                b.enqueueDma(idx_src, a.idx_buf, sem, .{});
                b.enqueueDma(bt_src, a.bt_buf, sem, .{});
                b.waitDma2(sem, idx_src, a.idx_buf, .{});
                b.waitDma2(sem, bt_src, a.bt_buf, .{});

                // Pass 1: resolve logical indices -> flat physical KV slots in-place in idx_buf.
                const q_sl_v = b.splat(q_sl, &.{cfg.lanes}, .i32);
                var p1 = b.openForOpts(c0, topk_pad_c, c16, .{}, .{ .sc_parallel_access = true, .sc_loop_unroll_factor = 4 });
                {
                    const k = p1.iv;
                    const k_i = b.toIndex(k);
                    const v = b.tpuVectorLoadShape(a.idx_buf, &.{k_i}, &.{cfg.lanes}, .{});
                    const k_pos = b.addi(b.splat(k, &.{cfg.lanes}, .i32), lane_iota);
                    const ok = b.andi(b.cmpi(.slt, k_pos, topk_v), b.andi(b.cmpi(.sge, v, zero_v), b.cmpi(.slt, v, q_sl_v)));
                    const safe_v = b.select(ok, v, zero_v);
                    const log_page = b.minsi(divByConstVec(b, safe_v, cfg.page_size, cfg.lanes), max_page_v);
                    const in_page = modByConstVec(b, safe_v, cfg.page_size, cfg.lanes);
                    const phys_page = b.maxsi(zero_v, b.minsi(b.loadGather(a.bt_buf, &.{log_page}, .{}), max_phys_page_v));
                    const pslot = b.select(ok, b.addi(mulByConstVec(b, phys_page, cfg.page_size, cfg.lanes), in_page), neg1_v);
                    b.vectorStoreAt(a.idx_buf, pslot, &.{k_i});
                    p1.close();
                }

                // Pass 2: detect contiguous physical run starts/ends via hardware tpu.scan + storeScatter.
                var p2 = b.openForOpts(c0, topk_pad_c, c16, .{ zero_v, zero_v }, .{ .sc_parallel_access = true, .sc_loop_unroll_factor = 4 });
                {
                    const k = p2.iv;
                    const s_cnt = p2.carried[0];
                    const e_cnt = p2.carried[1];
                    const k_i = b.toIndex(k);
                    const v = b.tpuVectorLoadShape(a.idx_buf, &.{k_i}, &.{cfg.lanes}, .{});
                    const k_pos = b.addi(b.splat(k, &.{cfg.lanes}, .i32), lane_iota);

                    const prev_idx = b.maxsi(b.subi(k_pos, ones_v), zero_v);
                    const prev_v = b.select(b.cmpi(.eq, k_pos, zero_v), neg2_v, b.loadGather(a.idx_buf, &.{prev_idx}, .{}));
                    const next_idx = b.minsi(b.addi(k_pos, ones_v), max_idx_v);
                    const next_v = b.select(b.cmpi(.eq, k_pos, max_idx_v), neg2_v, b.loadGather(a.idx_buf, &.{next_idx}, .{}));

                    const is_valid = b.cmpi(.sge, v, zero_v);
                    const cont_prev = b.andi(b.cmpi(.sge, prev_v, zero_v), b.cmpi(.eq, v, b.addi(prev_v, ones_v)));
                    const cont_next = b.andi(b.cmpi(.sge, next_v, zero_v), b.cmpi(.eq, next_v, b.addi(v, ones_v)));
                    const is_start = b.andi(is_valid, b.xori(cont_prev, b.splat(@as(i64, 1), &.{cfg.lanes}, .i1)));
                    const is_end = b.andi(is_valid, b.xori(cont_next, b.splat(@as(i64, 1), &.{cfg.lanes}, .i1)));

                    const s_ranks = scPrefixSum16(b, b.select(is_start, ones_v, zero_v));
                    const s_pos = b.minsi(b.maxsi(b.subi(b.addi(s_cnt, s_ranks), ones_v), zero_v), max_idx_v);
                    b.storeScatter(a.out_phys_buf, &.{s_pos}, v, .{ .mask = is_start });
                    const s_cnt_next = b.addi(s_cnt, b.splat(b.vectorExtract(s_ranks, &.{cfg.lanes - 1}), &.{cfg.lanes}, .i32));

                    const e_ranks = scPrefixSum16(b, b.select(is_end, ones_v, zero_v));
                    const e_pos = b.minsi(b.maxsi(b.subi(b.addi(e_cnt, e_ranks), ones_v), zero_v), max_idx_v);
                    b.storeScatter(a.out_len_buf, &.{e_pos}, v, .{ .mask = is_end });
                    const e_cnt_next = b.addi(e_cnt, b.splat(b.vectorExtract(e_ranks, &.{cfg.lanes - 1}), &.{cfg.lanes}, .i32));

                    p2.yield(.{ s_cnt_next, e_cnt_next });
                }

                // Pass 3: compute run_len = end - start + 1 and total_tokens over ONLY the emitted runs.
                const raw_runs = b.vectorExtract(p2.results[0], &.{0});
                const runs_aligned16 = b.andi(b.addi(raw_runs, b.constant(.i32, 15)), b.constant(.i32, -16));
                const raw_runs_v = b.splat(raw_runs, &.{cfg.lanes}, .i32);
                var p3 = b.openForOpts(c0, runs_aligned16, c16, .{zero_v}, .{ .sc_parallel_access = true, .sc_loop_unroll_factor = 4 });
                {
                    const r = p3.iv;
                    const tot_acc = p3.carried[0];
                    const r_i = b.toIndex(r);
                    const st = b.tpuVectorLoadShape(a.out_phys_buf, &.{r_i}, &.{cfg.lanes}, .{});
                    const en = b.tpuVectorLoadShape(a.out_len_buf, &.{r_i}, &.{cfg.lanes}, .{});
                    const in_r = b.cmpi(.slt, b.addi(b.splat(r, &.{cfg.lanes}, .i32), lane_iota), raw_runs_v);
                    const rl = b.select(in_r, b.addi(b.subi(en, st), ones_v), zero_v);
                    b.vectorStoreAt(a.out_len_buf, rl, &.{r_i});
                    p3.yield(.{b.addi(tot_acc, rl)});
                }
                const total_tokens = b.vectorExtract(scPrefixSum16(b, p3.results[0]), &.{cfg.lanes - 1});

                var meta_v = b.select(is_lane0, b.splat(raw_runs, &.{cfg.lanes}, .i32), zero_v);
                meta_v = b.select(is_lane1, b.splat(total_tokens, &.{cfg.lanes}, .i32), meta_v);
                b.vectorStoreAt(a.out_meta_buf, meta_v, &.{b.constIndex(0)});
                b.enqueueDma(a.out_meta_buf, meta_dst, sem, .{});

                var if_runs = b.openIf(b.cmpi(.sgt, raw_runs, c0));
                {
                    const dma_len = b.assumeMultiple(
                        b.muli(b.shrui(b.addi(raw_runs, b.constant(.i32, LANES - 1)), b.constant(.i32, 7)), b.constant(.i32, LANES)),
                        LANES,
                    );
                    const p_src = b.memRefSlice(a.out_phys_buf, &.{c0}, &.{kDyn}, &.{dma_len});
                    const p_dst = b.memRefAt(a.run_phys, &.{ q, c0 }, &.{kDyn}, &.{dma_len});
                    const l_src = b.memRefSlice(a.out_len_buf, &.{c0}, &.{kDyn}, &.{dma_len});
                    const l_dst = b.memRefAt(a.run_len, &.{ q, c0 }, &.{kDyn}, &.{dma_len});
                    b.enqueueDma(p_src, p_dst, sem, .{});
                    b.enqueueDma(l_src, l_dst, sem, .{});
                    b.waitDma2(sem, p_src, p_dst, .{});
                    b.waitDma2(sem, l_src, l_dst, .{});
                    if_runs.close();
                }
                b.waitDma2(sem, a.out_meta_buf, meta_dst, .{});

                if_sl.elseBranch();
                {
                    b.vectorStoreAt(a.out_meta_buf, zero_v, &.{b.constIndex(0)});
                    b.enqueueDma(a.out_meta_buf, meta_dst, sem, .{});
                    b.waitDma2(sem, a.out_meta_buf, meta_dst, .{});
                }
                if_sl.close();
            }
            if_act.elseBranch();
            {
                b.vectorStoreAt(a.out_meta_buf, zero_v, &.{b.constIndex(0)});
                b.enqueueDma(a.out_meta_buf, meta_dst, sem, .{});
                b.waitDma2(sem, a.out_meta_buf, meta_dst, .{});
            }
            if_act.close();
        }
        q_lp.close();
    }
}

/// SparseCore parallel KV gather kernel (2 cores x 16 subcores = 32 parallel units,
/// `needs_layout_passes = false`):
/// Resolves logical `indices` through `block_table`, compacts valid physical slots via hardware
/// `tpu.scan` + `storeScatter` (skipping all `-1` / out-of-range entries), and gathers the
/// compacted KV rows from 4D `kv_pages` zero-copy into contiguous `gathered_kv` in HBM using
/// multi-slot x 4-stream pipelined `tpu.enqueue_indirect_dma` with zero VPU data repacking.
fn runGatherKvSc(b: *mtt.Builder, cfg: GatherKvScCfg) mtt.FinishError!void {
    std.debug.assert(cfg.lanes == 16);
    std.debug.assert(cfg.num_kv_heads == 1);
    std.debug.assert(cfg.kv_dtype == .bf16 or cfg.kv_dtype == .f16);
    std.debug.assert(@mod(cfg.topk_pad, LANES) == 0 and cfg.topk_pad >= LANES);
    std.debug.assert(@mod(cfg.pages_per_seq_pad, LANES) == 0 and cfg.pages_per_seq_pad >= cfg.pages_per_seq);
    std.debug.assert(@mod(cfg.seqs_pad, LANES) == 0 and cfg.seqs_pad >= cfg.max_num_seqs);
    std.debug.assert(@mod(cfg.qsl_pad, LANES) == 0 and cfg.qsl_pad >= cfg.max_num_seqs + 1);

    const chunks = cfg.chunksPerHead();
    const units = cfg.num_cores * cfg.num_subcores;
    const subcores_per_q: i64 = if (cfg.wave_q <= 8) 4 else if (cfg.wave_q <= 16) 2 else 1;
    const q_stride = @divExact(units, subcores_per_q);

    const Spec = mtt.ArgSpec.Kind;
    const a = try b.declareArgsOpts(.{
        .core_idx = Spec{ .scalar = .i32 },
        .subcore_idx = Spec{ .scalar = .i32 },
        .kv_pages = Spec{ .ref = .{ .shape = &.{ cfg.total_num_pages, cfg.page_size, 2 * cfg.num_kv_heads, cfg.head_dim }, .dtype = cfg.kv_dtype, .memory_space = .hbm } },
        .indices = Spec{ .ref = .{ .shape = &.{ cfg.wave_q, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm } },
        .block_table = Spec{ .ref = .{ .shape = &.{ cfg.max_num_seqs, cfg.pages_per_seq_pad }, .dtype = .i32, .memory_space = .hbm } },
        .seq_lens = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .hbm } },
        .query_start_len = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .hbm } },
        .gathered_kv = Spec{ .ref = .{ .shape = &.{ cfg.wave_q, chunks, cfg.topk_pad, LANES }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .run_meta = Spec{ .ref = .{ .shape = &.{ cfg.wave_q, LANES }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        // Scratch VMEM
        .sl_buf = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .qsl_buf = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .bt_buf = Spec{ .ref = .{ .shape = &.{cfg.pages_per_seq_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .idx_buf = Spec{ .ref = .{ .shape = &.{cfg.topk_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .pslot_buf = Spec{ .ref = .{ .shape = &.{cfg.topk_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .word_buf = Spec{ .ref = .{ .shape = &.{ cfg.slots, chunks, cfg.streams, cfg.lanes, LANES }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .out_meta_buf = Spec{ .ref = .{ .shape = &.{LANES}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        // Semaphores
        .read_sem = .{ .sem_array = .{ .shape = &.{ cfg.slots, cfg.streams }, .kind = .dma } },
        .write_sem = .{ .sem_array = .{ .shape = &.{cfg.slots}, .kind = .dma } },
        .aux_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .sc_vector_subcore,
        .dimension_semantics = &.{ .core_parallel, .subcore_parallel },
        .iteration_bounds = &.{ cfg.num_cores, cfg.num_subcores },
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .sc_transform_indices = true,
        .scratch_operands = 10,
    });

    // Zero-copy view of 4D kv_pages [P, page_size, 2, head_dim] bf16/f16 (`T(2,128)(2,1)`)
    // as flat 2D [total_slots * (head_dim / 128), 128] i32: row (pslot * chunks + c) holds
    // token `pslot`'s packed (K, V) words for columns [c*128 .. (c+1)*128).
    const kv_3d = b.memRefReshape(a.kv_pages, &.{ cfg.totalSlots(), 2, cfg.head_dim });
    const kv_i32 = b.memRefBitcastShape(kv_3d, &.{ cfg.totalSlots(), 1, cfg.head_dim }, .i32);
    const kv_128 = b.memRefReshape(kv_i32, &.{ cfg.totalSlots() * chunks, LANES });

    const scalarVmem = struct {
        fn load(bb: *mtt.Builder, ref: mtt.Value, idx: mtt.Value) mtt.Value {
            return bb.vectorExtract(bb.loadGather(ref, &.{bb.splat(idx, &.{16}, .i32)}, .{}), &.{0});
        }
    }.load;

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c16 = b.constant(.i32, cfg.lanes);
    const neg1_s = b.constant(.i32, -1);
    const max_seqs_c = b.constant(.i32, cfg.max_num_seqs);
    const total_q_c = b.constant(.i32, cfg.total_q_tokens);
    const wave_q_c = b.constant(.i32, cfg.wave_q);
    const q_off_c = b.constant(.i32, cfg.q_offset);
    const topk_pad_c = b.constant(.i32, cfg.topk_pad);

    const zero_v = b.zeros(&.{cfg.lanes}, .i32);
    const ones_v = b.splat(@as(i32, 1), &.{cfg.lanes}, .i32);
    const neg1_v = b.splat(@as(i32, -1), &.{cfg.lanes}, .i32);
    const topk_v = b.splat(@as(i32, @intCast(cfg.topk)), &.{cfg.lanes}, .i32);
    const max_page_v = b.splat(@as(i32, @intCast(cfg.pages_per_seq - 1)), &.{cfg.lanes}, .i32);
    const max_phys_page_v = b.splat(@as(i32, @intCast(cfg.total_num_pages - 1)), &.{cfg.lanes}, .i32);
    const max_idx_v = b.splat(@as(i32, @intCast(cfg.topk_pad - 1)), &.{cfg.lanes}, .i32);
    const lane_iota = b.iota(&.{cfg.lanes}, .i32, &.{0});
    const is_lane0 = b.cmpi(.eq, lane_iota, zero_v);

    const aux_sem = b.semAt(a.aux_sem, &.{c0});
    b.enqueueDma(a.seq_lens, a.sl_buf, aux_sem, .{});
    b.enqueueDma(a.query_start_len, a.qsl_buf, aux_sem, .{});
    b.waitDma2(aux_sem, a.seq_lens, a.sl_buf, .{});
    b.waitDma2(aux_sem, a.query_start_len, a.qsl_buf, .{});

    var zm = b.openFor(c0, b.constant(.i32, LANES), c16, .{});
    {
        b.vectorStoreAt(a.out_meta_buf, zero_v, &.{b.toIndex(zm.iv)});
        zm.close();
    }

    const total_active_q = b.minsi(
        b.maxsi(scalarVmem(b, a.qsl_buf, max_seqs_c), c0),
        total_q_c,
    );

    const unit = b.addi(b.muli(a.subcore_idx, b.constant(.i32, cfg.num_cores)), a.core_idx);
    const my_q_start = divByConst(b, unit, subcores_per_q);
    const my_part = modByConst(b, unit, subcores_per_q);
    const is_part0 = b.cmpi(.eq, my_part, c0);

    const emitGather = struct {
        fn call(
            bb: *mtt.Builder,
            c_cfg: GatherKvScCfg,
            args_: anytype,
            kv_flat: mtt.Value,
            g_step: mtt.Value,
            slot: mtt.Value,
            wait: bool,
        ) void {
            const z0 = bb.constant(.i32, 0);
            const n1_s = bb.constant(.i32, -1);
            const zv = bb.zeros(&.{c_cfg.lanes}, .i32);
            const n1_v = bb.splat(@as(i32, -1), &.{c_cfg.lanes}, .i32);
            const step_base = bb.muli(g_step, bb.constant(.i32, c_cfg.stepTokens()));
            const n_ch = c_cfg.chunksPerHead();

            var si: i64 = 0;
            while (si < c_cfg.streams) : (si += 1) {
                const s_c = bb.constant(.i32, si);
                const sem = bb.semAtStepwise(args_.read_sem, &.{ slot, s_c });
                const off = bb.addi(step_base, bb.constant(.i32, si * c_cfg.lanes));
                if (!wait) {
                    const pslots = bb.tpuVectorLoadShape(args_.pslot_buf, &.{bb.toIndex(off)}, &.{c_cfg.lanes}, .{});
                    const is_v = bb.cmpi(.sge, pslots, zv);
                    const pslots_scaled = mulByConstVec(bb, pslots, n_ch, c_cfg.lanes);
                    var ci: i64 = 0;
                    while (ci < n_ch) : (ci += 1) {
                        const row_off = bb.select(
                            is_v,
                            if (ci == 0) pslots_scaled else bb.addi(pslots_scaled, bb.splat(@as(i32, @intCast(ci)), &.{c_cfg.lanes}, .i32)),
                            n1_v,
                        );
                        const dst = bb.memRefAt(args_.word_buf, &.{ slot, bb.constant(.i32, ci), s_c, z0, z0 }, &.{ c_cfg.lanes, LANES }, &.{});
                        bb.enqueueIndirectDma(kv_flat, dst, row_off, sem, .{ .offset_filter = n1_s });
                    }
                } else {
                    var ci: i64 = 0;
                    while (ci < n_ch) : (ci += 1) {
                        const dst = bb.memRefAt(args_.word_buf, &.{ slot, bb.constant(.i32, ci), s_c, z0, z0 }, &.{ c_cfg.lanes, LANES }, &.{});
                        bb.waitIndirectDma(sem, kv_flat, dst);
                    }
                }
            }
        }
    }.call;

    const emitWrite = struct {
        fn call(
            bb: *mtt.Builder,
            c_cfg: GatherKvScCfg,
            args_: anytype,
            q_local: mtt.Value,
            g_step: mtt.Value,
            slot: mtt.Value,
            wait: bool,
        ) void {
            const z0 = bb.constant(.i32, 0);
            const tok_off = bb.muli(g_step, bb.constant(.i32, c_cfg.stepTokens()));
            const sem = bb.semAt(args_.write_sem, &.{slot});
            const n_ch = c_cfg.chunksPerHead();
            var ci: i64 = 0;
            while (ci < n_ch) : (ci += 1) {
                const c_c = bb.constant(.i32, ci);
                const src_3d = bb.memRefAt(args_.word_buf, &.{ slot, c_c, z0, z0, z0 }, &.{ c_cfg.streams, c_cfg.lanes, LANES }, &.{});
                const src_64 = bb.memRefReshape(src_3d, &.{ c_cfg.stepTokens(), LANES });
                const dst_64 = bb.memRefAt(args_.gathered_kv, &.{ q_local, c_c, tok_off, z0 }, &.{ c_cfg.stepTokens(), LANES }, &.{});
                if (!wait) {
                    bb.enqueueDma(src_64, dst_64, sem, .{});
                } else {
                    bb.waitDma2(sem, src_64, dst_64, .{});
                }
            }
        }
    }.call;

    const slots_c = b.constant(.i32, cfg.slots);
    const sub_q_c = b.constant(.i32, subcores_per_q);

    var q_lp = b.openFor(my_q_start, wave_q_c, b.constant(.i32, q_stride), .{});
    {
        const q_local = q_lp.iv;
        const q_global = b.addi(q_off_c, q_local);
        const meta_dst = b.memRefAt(a.run_meta, &.{ q_local, c0 }, &.{LANES}, &.{});

        var if_act = b.openIfElse(b.cmpi(.slt, q_global, total_active_q), .{});
        {
            var bs_lp = b.openWhile(.{ c0, max_seqs_c }, .{ .i32, .i32 });
            {
                bs_lp.yieldBefore(b.cmpi(.slt, bs_lp.before_carried[0], bs_lp.before_carried[1]), bs_lp.before_carried);
            }
            {
                const lo = bs_lp.after_carried[0];
                const hi = bs_lp.after_carried[1];
                const mid = b.shrui(b.addi(lo, hi), c1);
                const end_q = scalarVmem(b, a.qsl_buf, b.addi(mid, c1));
                const go_right = b.cmpi(.sle, end_q, q_global);
                bs_lp.yieldAfter(.{ b.select(go_right, b.addi(mid, c1), lo), b.select(go_right, hi, mid) });
            }
            const seq_idx = bs_lp.results[0];
            const row_valid = b.cmpi(.slt, seq_idx, max_seqs_c);
            const safe_seq = b.minsi(seq_idx, b.subi(max_seqs_c, c1));
            const q_sl = b.select(row_valid, scalarVmem(b, a.sl_buf, safe_seq), c0);

            var if_sl = b.openIfElse(b.cmpi(.sgt, q_sl, c0), .{});
            {
                const idx_src = b.memRefAt(a.indices, &.{ q_local, c0 }, &.{cfg.topk_pad}, &.{});
                const bt_src = b.memRefAt(a.block_table, &.{ safe_seq, c0 }, &.{cfg.pages_per_seq_pad}, &.{});
                b.enqueueDma(idx_src, a.idx_buf, aux_sem, .{});
                b.enqueueDma(bt_src, a.bt_buf, aux_sem, .{});
                b.waitDma2(aux_sem, idx_src, a.idx_buf, .{});
                b.waitDma2(aux_sem, bt_src, a.bt_buf, .{});

                // Fused pass: resolve logical indices -> flat physical slots AND compact valid slots.
                const q_sl_v = b.splat(q_sl, &.{cfg.lanes}, .i32);
                var p1 = b.openForOpts(c0, topk_pad_c, c16, .{zero_v}, .{ .sc_parallel_access = true, .sc_loop_unroll_factor = 4 });
                {
                    const k = p1.iv;
                    const v_cnt = p1.carried[0];
                    const v = b.tpuVectorLoadShape(a.idx_buf, &.{b.toIndex(k)}, &.{cfg.lanes}, .{});
                    const k_pos = b.addi(b.splat(k, &.{cfg.lanes}, .i32), lane_iota);
                    const ok = b.andi(b.cmpi(.slt, k_pos, topk_v), b.andi(b.cmpi(.sge, v, zero_v), b.cmpi(.slt, v, q_sl_v)));
                    const safe_v = b.select(ok, v, zero_v);
                    const log_page = b.minsi(divByConstVec(b, safe_v, cfg.page_size, cfg.lanes), max_page_v);
                    const in_page = modByConstVec(b, safe_v, cfg.page_size, cfg.lanes);
                    const phys_page = b.maxsi(zero_v, b.minsi(b.loadGather(a.bt_buf, &.{log_page}, .{}), max_phys_page_v));
                    const pslot = b.addi(mulByConstVec(b, phys_page, cfg.page_size, cfg.lanes), in_page);

                    const ranks = scPrefixSum16(b, b.select(ok, ones_v, zero_v));
                    const dst_pos = b.minsi(b.maxsi(b.subi(b.addi(v_cnt, ranks), ones_v), zero_v), max_idx_v);
                    b.storeScatter(a.pslot_buf, &.{dst_pos}, pslot, .{ .mask = ok });
                    p1.yield(.{b.addi(v_cnt, b.splat(b.vectorExtract(ranks, &.{cfg.lanes - 1}), &.{cfg.lanes}, .i32))});
                }
                const valid_count = b.vectorExtract(p1.results[0], &.{0});

                // Only part 0 writes run_meta[q_local, 0] = valid_count (overlapped with gather).
                var if_m0 = b.openIf(is_part0);
                {
                    const meta_v = b.select(is_lane0, b.splat(valid_count, &.{cfg.lanes}, .i32), zero_v);
                    b.vectorStoreAt(a.out_meta_buf, meta_v, &.{b.constIndex(0)});
                    b.enqueueDma(a.out_meta_buf, meta_dst, aux_sem, .{});
                    if_m0.close();
                }

                // Pad tail [valid_count, alignUp(valid_count, 64)) with -1 so offset_filter skips padding.
                const num_steps = b.shrui(b.addi(valid_count, b.constant(.i32, 63)), b.constant(.i32, 6));
                const pad_start = b.andi(valid_count, b.constant(.i32, -16));
                const pad_end = b.muli(num_steps, b.constant(.i32, cfg.stepTokens()));
                const valid_count_v = b.splat(valid_count, &.{cfg.lanes}, .i32);
                var pad_lp = b.openFor(pad_start, pad_end, c16, .{});
                {
                    const j = pad_lp.iv;
                    const j_i = b.toIndex(j);
                    const cur = b.tpuVectorLoadShape(a.pslot_buf, &.{j_i}, &.{cfg.lanes}, .{});
                    const j_pos = b.addi(b.splat(j, &.{cfg.lanes}, .i32), lane_iota);
                    b.vectorStoreAt(a.pslot_buf, b.select(b.cmpi(.slt, j_pos, valid_count_v), cur, neg1_v), &.{j_i});
                    pad_lp.close();
                }

                // Multi-slot x 4-stream pipelined indirect gather -> direct HBM write.
                const rem_steps = b.subi(num_steps, my_part);
                const my_steps = b.select(
                    b.cmpi(.sgt, rem_steps, c0),
                    divByConst(b, b.addi(rem_steps, b.constant(.i32, subcores_per_q - 1)), subcores_per_q),
                    c0,
                );
                const pre_limit = b.minsi(b.constant(.i32, cfg.slots - 1), my_steps);
                var pre_lp = b.openFor(c0, pre_limit, c1, .{});
                {
                    const g_step = b.addi(my_part, b.muli(pre_lp.iv, sub_q_c));
                    emitGather(b, cfg, a, kv_128, g_step, pre_lp.iv, false);
                    pre_lp.close();
                }

                var s_lp = b.openFor(c0, my_steps, c1, .{});
                {
                    const s_idx = s_lp.iv;
                    const slot = b.remsi(s_idx, slots_c);
                    const g_step = b.addi(my_part, b.muli(s_idx, sub_q_c));

                    emitGather(b, cfg, a, kv_128, g_step, slot, true);

                    var if_ww = b.openIf(b.cmpi(.sge, s_idx, c1));
                    {
                        const prev_s = b.subi(s_idx, c1);
                        const prev_slot = b.remsi(prev_s, slots_c);
                        const prev_g = b.addi(my_part, b.muli(prev_s, sub_q_c));
                        emitWrite(b, cfg, a, q_local, prev_g, prev_slot, true);
                        if_ww.close();
                    }

                    const pf_s = b.addi(s_idx, b.constant(.i32, cfg.slots - 1));
                    var if_pf = b.openIf(b.cmpi(.slt, pf_s, my_steps));
                    {
                        const pf_slot = b.remsi(pf_s, slots_c);
                        const pf_g = b.addi(my_part, b.muli(pf_s, sub_q_c));
                        emitGather(b, cfg, a, kv_128, pf_g, pf_slot, false);
                        if_pf.close();
                    }

                    emitWrite(b, cfg, a, q_local, g_step, slot, false);
                    s_lp.close();
                }

                var if_drain = b.openIf(b.cmpi(.sgt, my_steps, c0));
                {
                    const last_s = b.subi(my_steps, c1);
                    const last_slot = b.remsi(last_s, slots_c);
                    const last_g = b.addi(my_part, b.muli(last_s, sub_q_c));
                    emitWrite(b, cfg, a, q_local, last_g, last_slot, true);
                    if_drain.close();
                }

                var if_m0w = b.openIf(is_part0);
                {
                    b.waitDma2(aux_sem, a.out_meta_buf, meta_dst, .{});
                    if_m0w.close();
                }

                if_sl.elseBranch();
                {
                    var if_z0 = b.openIf(is_part0);
                    {
                        b.vectorStoreAt(a.out_meta_buf, zero_v, &.{b.constIndex(0)});
                        b.enqueueDma(a.out_meta_buf, meta_dst, aux_sem, .{});
                        b.waitDma2(aux_sem, a.out_meta_buf, meta_dst, .{});
                        if_z0.close();
                    }
                }
                if_sl.close();
            }
            if_act.elseBranch();
            {
                var if_z1 = b.openIf(is_part0);
                {
                    b.vectorStoreAt(a.out_meta_buf, zero_v, &.{b.constIndex(0)});
                    b.enqueueDma(a.out_meta_buf, meta_dst, aux_sem, .{});
                    b.waitDma2(aux_sem, a.out_meta_buf, meta_dst, .{});
                    if_z1.close();
                }
            }
            if_act.close();
        }
        q_lp.close();
    }
    _ = neg1_s;
}

/// 4-stage DMA-pipelined contiguous TensorCore decode attention kernel consuming
/// `GatherKvScKernel`'s compacted `[wave_q, chunks, topk_pad, 128] i32` HBM buffer.
/// Prefetches up to 3 contiguous KV tiles in flight across all queries in the wave,
/// loads all `wave_q` queries and stores all outputs in single contiguous DMAs, and
/// uses unmasked full-tile, small-128 tail, and first-tile fast paths with `math.exp2`.
fn runDecodeContiguous(b: *mtt.Builder, cfg: DecodeContiguousCfg) mtt.FinishError!void {
    std.debug.assert(cfg.num_kv_heads == 1);
    std.debug.assert(cfg.kv_dtype == .bf16 or cfg.kv_dtype == .f16);
    std.debug.assert(cfg.num_stages == 4);

    const chunks = cfg.chunksPerHead();
    const a = try b.declareArgsOpts(.{
        .query_start_len = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .run_meta = .{ .ref = .{ .shape = &.{ cfg.wave_q, LANES }, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .q = .{ .ref = .{ .shape = &.{ cfg.wave_q, 1, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .hbm } },
        .gathered_kv = .{ .ref = .{ .shape = &.{ cfg.wave_q, chunks, cfg.topk_pad, LANES }, .dtype = .i32, .memory_space = .hbm } },
        .o = .{ .ref = .{ .shape = &.{ cfg.wave_q, 1, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .hbm, .role = .output } },
        // VMEM scratch
        .kv_buf = .{ .ref = .{ .shape = &.{ cfg.num_stages, chunks, cfg.kv_tile, LANES }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .q_buf = .{ .ref = .{ .shape = &.{ cfg.wave_q, 1, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .vmem, .role = .scratch } },
        .o_buf = .{ .ref = .{ .shape = &.{ cfg.wave_q, 1, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .vmem, .role = .scratch } },
        .m_ref = .{ .ref = .{ .shape = &.{ 1, cfg.hg_pad, LANES }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .l_ref = .{ .ref = .{ .shape = &.{ 1, cfg.hg_pad, LANES }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        .acc_ref = .{ .ref = .{ .shape = &.{ 1, cfg.hg_pad, cfg.head_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
        // Flat tile schedule in SMEM
        .tile_q_smem = .{ .ref = .{ .shape = &.{cfg.max_wave_tiles}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .tile_off_smem = .{ .ref = .{ .shape = &.{cfg.max_wave_tiles}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .tile_cnt_smem = .{ .ref = .{ .shape = &.{cfg.max_wave_tiles}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .tile_first_smem = .{ .ref = .{ .shape = &.{cfg.max_wave_tiles}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .tile_last_smem = .{ .ref = .{ .shape = &.{cfg.max_wave_tiles}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        // Semaphores
        .kv_sem = .{ .sem_array = .{ .shape = &.{cfg.num_stages}, .kind = .dma } },
        .io_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .tc,
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .scratch_operands = 13,
    });

    const kv_buf = b.annotate(a.kv_buf, .{ .no_store = true });
    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const c3 = b.constant(.i32, 3);
    const z0_i = b.constIndex(0);
    const wave_q_c = b.constant(.i32, cfg.wave_q);
    const kv_tile_c = b.constant(.i32, cfg.kv_tile);
    const io_sem = b.semAt(a.io_sem, &.{c0});

    // Load all wave_q queries in one contiguous DMA (overlapped with schedule building).
    b.enqueueDma(a.q, a.q_buf, io_sem, .{});

    const total_active_q = b.minsi(
        b.maxsi(b.scalarLoad(a.query_start_len, &.{b.constIndex(cfg.max_num_seqs)}), c0),
        b.constant(.i32, cfg.total_q_tokens),
    );
    const active_wave_q = b.minsi(b.maxsi(b.subi(total_active_q, b.constant(.i32, cfg.q_offset)), c0), wave_q_c);
    const zero_out_row = b.zeros(&.{ 1, 1, cfg.hg_pad, cfg.head_dim }, cfg.q_dtype);

    // Build flat tile schedule across all active queries in this wave.
    var sched_lp = b.openFor(c0, active_wave_q, c1, .{c0});
    {
        const ql = sched_lp.iv;
        const n_in = sched_lp.carried[0];
        const vc = b.scalarLoad(a.run_meta, &.{ b.toIndex(ql), z0_i });
        var if_vc = b.openIfElse(b.cmpi(.sgt, vc, c0), .{.i32});
        {
            var t_lp = b.openFor(c0, vc, kv_tile_c, .{n_in});
            {
                const off = t_lp.iv;
                const idx = t_lp.carried[0];
                const idx_i = b.toIndex(idx);
                const cnt = b.minsi(kv_tile_c, b.subi(vc, off));
                b.scalarStore(a.tile_q_smem, ql, &.{idx_i});
                b.scalarStore(a.tile_off_smem, off, &.{idx_i});
                b.scalarStore(a.tile_cnt_smem, cnt, &.{idx_i});
                b.scalarStore(a.tile_first_smem, b.select(b.cmpi(.eq, off, c0), c1, c0), &.{idx_i});
                b.scalarStore(a.tile_last_smem, b.select(b.cmpi(.sge, b.addi(off, kv_tile_c), vc), c1, c0), &.{idx_i});
                t_lp.yield(.{b.addi(idx, c1)});
            }
            if_vc.yieldThen(.{t_lp.results[0]});
        }
        {
            b.vectorStoreAt(a.o_buf, zero_out_row, &.{ b.toIndex(ql), z0_i, z0_i, z0_i });
            if_vc.yieldElse(.{n_in});
        }
        sched_lp.yield(.{if_vc.results[0]});
    }
    const n_tiles = sched_lp.results[0];

    // Zero any inactive trailing rows in this wave.
    var z_lp = b.openFor(active_wave_q, wave_q_c, c1, .{});
    {
        b.vectorStoreAt(a.o_buf, zero_out_row, &.{ b.toIndex(z_lp.iv), z0_i, z0_i, z0_i });
        z_lp.close();
    }

    const dmaTile = struct {
        fn call(bb: *mtt.Builder, c_cfg: DecodeContiguousCfg, args_: anytype, kv_b: mtt.Value, ti: mtt.Value, stage: mtt.Value, wait: bool) void {
            const z0 = bb.constant(.i32, 0);
            const ti_i = bb.toIndex(ti);
            const q_t = bb.scalarLoad(args_.tile_q_smem, &.{ti_i});
            const off_t = bb.scalarLoad(args_.tile_off_smem, &.{ti_i});
            const cnt_t = bb.scalarLoad(args_.tile_cnt_smem, &.{ti_i});
            const dma_cnt = bb.andi(bb.addi(cnt_t, bb.constant(.i32, 63)), bb.constant(.i32, -64));
            const sem = bb.semAt(args_.kv_sem, &.{stage});
            const n_ch = c_cfg.chunksPerHead();
            var ci: i64 = 0;
            while (ci < n_ch) : (ci += 1) {
                const c_c = bb.constant(.i32, ci);
                const src = bb.memRefAt(args_.gathered_kv, &.{ q_t, c_c, off_t, z0 }, &.{ kDyn, LANES }, &.{dma_cnt});
                const dst = bb.memRefAt(kv_b, &.{ stage, c_c, z0, z0 }, &.{ kDyn, LANES }, &.{dma_cnt});
                if (!wait) {
                    bb.enqueueDma(src, dst, sem, .{});
                } else {
                    bb.waitDma2(sem, src, dst, .{});
                }
            }
        }
    }.call;

    const computeContigTile = struct {
        fn runBody(
            bb: *mtt.Builder,
            c_cfg: DecodeContiguousCfg,
            args_: anytype,
            kv_b: mtt.Value,
            q_i: mtt.Value,
            stage_i: mtt.Value,
            cur_cnt: mtt.Value,
            tile_len: i64,
            comptime masked: bool,
            comptime first_tile: bool,
        ) void {
            const z_i = bb.constIndex(0);
            const score_mask: ?mtt.Value = if (masked)
                bb.cmpi(.slt, bb.iota(&.{ c_cfg.hg_pad, tile_len }, .i32, &.{1}), bb.splat(cur_cnt, &.{ c_cfg.hg_pad, tile_len }, .i32))
            else
                null;
            const kv_mask: ?mtt.Value = if (masked)
                bb.cmpi(.slt, bb.iota(&.{ tile_len, c_cfg.head_dim }, .i32, &.{0}), bb.splat(cur_cnt, &.{ tile_len, c_cfg.head_dim }, .i32))
            else
                null;

            const n_ch: usize = @intCast(c_cfg.chunksPerHead());
            const k_val, const v_val = if (!masked and c_cfg.kv_dtype == .bf16) blk_strided: {
                // Full-tile unmasked BF16 fast path: bitcast each [tile_len, 128] i32 chunk to
                // [2 * tile_len, 128] bf16 and stride-2 load K (even rows) and V (odd rows)
                // directly from VMEM, eliminating shli/andi/arithTruncf unpacking ALU ops.
                const z0 = bb.constant(.i32, 0);
                const k_parts = bb.arena.allocator().alloc(mtt.Value, n_ch) catch @panic("sparse_attention OOM");
                const v_parts = bb.arena.allocator().alloc(mtt.Value, n_ch) catch @panic("sparse_attention OOM");
                for (0..n_ch) |ci| {
                    const chunk_i32 = bb.memRefAt(kv_b, &.{ stage_i, bb.constant(.i32, @as(i64, @intCast(ci))), z0, z0 }, &.{ tile_len, LANES }, &.{});
                    const chunk_bf16 = bb.memRefBitcastShape(chunk_i32, &.{ 2 * tile_len, LANES }, .bf16);
                    k_parts[ci] = bb.stridedLoadShape(chunk_bf16, &.{ z_i, z_i }, &.{ 2, 1 }, &.{ tile_len, LANES });
                    v_parts[ci] = bb.stridedLoadShape(chunk_bf16, &.{ bb.constIndex(1), z_i }, &.{ 2, 1 }, &.{ tile_len, LANES });
                }
                break :blk_strided .{
                    if (n_ch == 1) k_parts[0] else bb.concatenate(k_parts, 1),
                    if (n_ch == 1) v_parts[0] else bb.concatenate(v_parts, 1),
                };
            } else blk_unpack: {
                const parts = bb.arena.allocator().alloc(mtt.Value, n_ch) catch @panic("sparse_attention OOM");
                for (0..n_ch) |ci| {
                    parts[ci] = bb.shapeCast(
                        bb.vectorLoadShape(kv_b, &.{ bb.toIndex(stage_i), bb.constIndex(@intCast(ci)), z_i, z_i }, &.{ 1, 1, tile_len, LANES }),
                        &.{ tile_len, LANES },
                    );
                }
                const b_raw = if (n_ch == 1) parts[0] else bb.concatenate(parts, 1);
                const b_i32 = if (kv_mask) |m| bb.select(m, b_raw, bb.zeros(&.{ tile_len, c_cfg.head_dim }, .i32)) else b_raw;

                const sh = &[_]i64{ tile_len, c_cfg.head_dim };
                if (c_cfg.kv_dtype == .bf16) {
                    const bk = bb.shli(b_i32, bb.splat(@as(i32, 16), sh, .i32));
                    const bv = bb.andi(b_i32, bb.splat(@as(i32, @bitCast(@as(u32, 0xFFFF0000))), sh, .i32));
                    break :blk_unpack .{ bb.arithTruncf(bk.bitCast(.f32), .bf16), bb.arithTruncf(bv.bitCast(.f32), .bf16) };
                }
                const k_bits = bb.trunci(b_i32, .i16);
                const v_bits = bb.trunci(bb.shrui(b_i32, bb.splat(@as(i32, 16), sh, .i32)), .i16);
                break :blk_unpack .{ k_bits.bitCast(.f16), v_bits.bitCast(.f16) };
            };
            const k_clean = if (c_cfg.q_dtype == c_cfg.kv_dtype) k_val else k_val.to(c_cfg.q_dtype);
            const q_h = bb.shapeCast(
                bb.vectorLoadShape(args_.q_buf, &.{ q_i, z_i, z_i, z_i }, &.{ 1, 1, c_cfg.hg_pad, c_cfg.head_dim }),
                &.{ c_cfg.hg_pad, c_cfg.head_dim },
            );
            onlineSoftmaxStepOpts(
                bb,
                args_.m_ref,
                args_.l_ref,
                args_.acc_ref,
                z_i,
                q_h,
                k_clean,
                v_val,
                score_mask,
                c_cfg.hg_pad,
                tile_len,
                c_cfg.head_dim,
                c_cfg.kv_dtype,
                c_cfg.sm_scale,
                first_tile,
            );
        }

        fn dispatch(
            bb: *mtt.Builder,
            c_cfg: DecodeContiguousCfg,
            args_: anytype,
            kv_b: mtt.Value,
            q_i: mtt.Value,
            stage_i: mtt.Value,
            cur_cnt: mtt.Value,
            is_first: mtt.Value,
        ) void {
            const kt_c = bb.constant(.i32, c_cfg.kv_tile);
            var if_full = bb.openIfElse(bb.cmpi(.eq, cur_cnt, kt_c), .{});
            {
                var if_f0 = bb.openIfElse(is_first, .{});
                {
                    runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, c_cfg.kv_tile, false, true);
                    if_f0.elseBranch();
                    runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, c_cfg.kv_tile, false, false);
                    if_f0.close();
                }
                if_full.elseBranch();
                {
                    if (c_cfg.kv_tile >= 256) {
                        var if_sm = bb.openIfElse(bb.cmpi(.sle, cur_cnt, bb.constant(.i32, LANES)), .{});
                        {
                            var if_s0 = bb.openIfElse(is_first, .{});
                            {
                                runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, LANES, true, true);
                                if_s0.elseBranch();
                                runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, LANES, true, false);
                                if_s0.close();
                            }
                            if_sm.elseBranch();
                            {
                                var if_p0 = bb.openIfElse(is_first, .{});
                                {
                                    runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, c_cfg.kv_tile, true, true);
                                    if_p0.elseBranch();
                                    runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, c_cfg.kv_tile, true, false);
                                    if_p0.close();
                                }
                            }
                            if_sm.close();
                        }
                    } else {
                        var if_p0 = bb.openIfElse(is_first, .{});
                        {
                            runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, c_cfg.kv_tile, true, true);
                            if_p0.elseBranch();
                            runBody(bb, c_cfg, args_, kv_b, q_i, stage_i, cur_cnt, c_cfg.kv_tile, true, false);
                            if_p0.close();
                        }
                    }
                }
                if_full.close();
            }
        }
    }.dispatch;

    // Pre-fill up to 3 stages of the 4-stage DMA ring.
    const pre_tiles = b.minsi(c3, n_tiles);
    var pre_lp = b.openFor(c0, pre_tiles, c1, .{});
    {
        dmaTile(b, cfg, a, kv_buf, pre_lp.iv, pre_lp.iv, false);
        pre_lp.close();
    }

    b.waitDma2(io_sem, a.q, a.q_buf, .{});

    const z128 = b.zeros(&.{ cfg.hg_pad, LANES }, .f32);
    const o128 = b.splat(@as(f32, 1.0), &.{ cfg.hg_pad, LANES }, .f32);

    var ti_lp = b.openFor(c0, n_tiles, c1, .{});
    {
        const ti = ti_lp.iv;
        const stage = b.andi(ti, c3);
        const pf_ti = b.addi(ti, c3);
        var if_pf = b.openIf(b.cmpi(.slt, pf_ti, n_tiles));
        {
            dmaTile(b, cfg, a, kv_buf, pf_ti, b.andi(pf_ti, c3), false);
            if_pf.close();
        }

        dmaTile(b, cfg, a, kv_buf, ti, stage, true);

        const ti_i = b.toIndex(ti);
        const q_t = b.scalarLoad(a.tile_q_smem, &.{ti_i});
        const cnt_t = b.scalarLoad(a.tile_cnt_smem, &.{ti_i});
        const is_first = b.cmpi(.ne, b.scalarLoad(a.tile_first_smem, &.{ti_i}), c0);
        const is_last = b.cmpi(.ne, b.scalarLoad(a.tile_last_smem, &.{ti_i}), c0);
        const q_i = b.toIndex(q_t);

        computeContigTile(b, cfg, a, kv_buf, q_i, stage, cnt_t, is_first);

        var if_last = b.openIf(is_last);
        {
            const l_val = b.shapeCast(b.vectorLoadShape(a.l_ref, &.{ z0_i, z0_i, z0_i }, &.{ 1, cfg.hg_pad, LANES }), &.{ cfg.hg_pad, LANES });
            const acc_val = b.shapeCast(b.vectorLoadShape(a.acc_ref, &.{ z0_i, z0_i, z0_i }, &.{ 1, cfg.hg_pad, cfg.head_dim }), &.{ cfg.hg_pad, cfg.head_dim });
            const denom = b.select(b.cmpf(.ogt, l_val, z128), l_val, o128);
            const out_f32 = b.divf(acc_val, broadcastCols(b, denom, cfg.head_dim));
            const out_q = if (cfg.q_dtype == .f32) out_f32 else out_f32.to(cfg.q_dtype);
            b.vectorStoreAt(a.o_buf, b.shapeCast(out_q, &.{ 1, 1, cfg.hg_pad, cfg.head_dim }), &.{ q_i, z0_i, z0_i, z0_i });
            if_last.close();
        }
        ti_lp.close();
    }

    // Store all wave_q outputs in one contiguous DMA.
    b.enqueueDma(a.o_buf, a.o, io_sem, .{});
    b.waitDma2(io_sem, a.o_buf, a.o, .{});
}

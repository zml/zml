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
const DECODE_BLK: i64 = 64;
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
    pages_per_seq: i64,
    pages_per_seq_pad: i64,
    topk: i64,
    topk_pad: i64,
    num_idx_blks_pad: i64,
    kv_tile: i64,
    q_dtype: mtt.DType,
    kv_dtype: mtt.DType,
    sm_scale: f32,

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
    .inputs = &.{ "kv_lens", "query_start_len", "block_table", "q", "kv_pages", "indices", "blk_kind" },
    .outputs = &.{"o"},
    .run = runDecode,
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
    topk: i64,
    topk_pad: i64,
    kv_words_pad: i64,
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
    .outputs = &.{ "key_bits", "dup_flags" },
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
    const num_kv_tiles = @divCeil(max_seqlen_k, kv_tile_prefill);
    const words_per_kv_tile = @divExact(kv_tile_prefill, 32);
    const kv_words_pad = std.mem.alignForward(i64, num_kv_tiles * words_per_kv_tile, LANES);

    const hg = q.dim(2);
    const q_blk: i64 = prefillQBlk(hg);
    const num_q_pad = @divCeil(num_q_tokens, q_blk) * q_blk;
    const topk_pad = std.mem.alignForward(i64, topk, LANES);
    const platform = zml.Compiler.current().platform;
    const cap = if (platform.target == .tpu) zml.platform.tpu.computeCapability(platform) else .v7x;
    const use_sc_bitmap = (cap == .v7 or cap == .v7x) and kv_words_pad <= 4096 and topk_pad <= 8192;

    const key_bits_raw, const no_dups = if (use_sc_bitmap) blk_sc: {
        const seqs_pad = std.mem.alignForward(i64, max_num_seqs, 16);
        const qsl_pad = std.mem.alignForward(i64, max_num_seqs + 1, 16);
        const idx_pad_q = if (num_q_pad > num_q_tokens or topk_pad > topk)
            idx_i32.withTags(.{ .b, .topk }).pad(-1, .{
                .b = zml.Tensor.Pad{ .high = num_q_pad - num_q_tokens },
                .topk = zml.Tensor.Pad{ .high = topk_pad - topk },
            })
        else
            idx_i32.withTags(.{ .b, .topk });
        const sl_i32 = if (seq_lens.dtype() == .i32) seq_lens else seq_lens.convert(.i32);
        const sl_pad = if (seqs_pad > max_num_seqs)
            sl_i32.withTags(.{.s}).pad(0, .{ .s = zml.Tensor.Pad{ .high = seqs_pad - max_num_seqs } })
        else
            sl_i32.withTags(.{.s});
        const qsl_i32 = if (query_start_len.dtype() == .i32) query_start_len else query_start_len.convert(.i32);
        const qsl_padded = if (qsl_pad > max_num_seqs + 1)
            qsl_i32.withTags(.{.e}).pad(0, .{ .e = zml.Tensor.Pad{ .high = qsl_pad - (max_num_seqs + 1) } })
        else
            qsl_i32.withTags(.{.e});
        const sc_cfg: BuildBitmapScCfg = .{
            .num_q_tokens = num_q_tokens,
            .num_q_pad = num_q_pad,
            .topk = topk,
            .topk_pad = topk_pad,
            .kv_words_pad = kv_words_pad,
            .max_num_seqs = max_num_seqs,
            .seqs_pad = seqs_pad,
            .qsl_pad = qsl_pad,
        };
        const dup_len = sc_cfg.num_cores * sc_cfg.num_subcores * sc_cfg.lanes;
        const sc_out = BuildBitmapScKernel.call(
            .{
                .indices = idx_pad_q,
                .seq_lens = sl_pad,
                .query_start_len = qsl_padded,
            },
            .{
                .key_bits = zml.Shape.init(.{ .b = num_q_pad, .w = kv_words_pad }, .i32),
                .dup_flags = zml.Shape.init(.{ .u = dup_len }, .i32),
            },
            .{
                .cfg = sc_cfg,
                .extras = .{
                    .device_type = .sparsecore,
                    .tiling = .compact,
                    .input_memory_spaces = &.{ .hbm, .hbm, .hbm },
                    .output_memory_spaces = &.{ .hbm, .hbm },
                    .disable_bounds_checks = true,
                    .disable_semaphore_checks = true,
                },
            },
        );
        const nd = sc_out.dup_flags.cmp(.EQ, .scalar(0, .i32)).all(.u).squeeze(.u);
        break :blk_sc .{ sc_out.key_bits, nd };
    } else blk_tc: {
        // Fallback bitmap construction via StableHLO scatter on non-SC targets or >128k context.
        const q_iota = zml.Tensor.iota(.init(.{ .b = num_q_tokens }, .i32), .b);
        const seq_ends = query_start_len.withTags(.{.e}).slice(.e, .{ .start = 1 });
        const q_seq_idx = q_iota.broad(.init(.{ .b = num_q_tokens, .e = max_num_seqs }, .i32))
            .cmp(.GE, seq_ends.broad(.init(.{ .b = num_q_tokens, .e = max_num_seqs }, .i32)))
            .convert(.i32)
            .sum(.e)
            .squeeze(.e);
        const q_active = q_seq_idx.cmp(.LT, .scalar(max_num_seqs, .i32));
        const safe_seq = q_seq_idx.minimum(.scalar(max_num_seqs - 1, .i32));
        const q_seq_len = seq_lens.withTags(.{.s}).gather(.{ .s = safe_seq }, .{}).mask(q_active, 0);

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
        break :blk_tc .{ kb, nd };
    };

    const BranchCtx = struct {
        q: zml.Tensor,
        kv_pages: zml.Tensor,
        indices: zml.Tensor,
        key_bits_raw: zml.Tensor,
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
    return zml.ops.@"if"(BranchCtx, .{
        .q = q,
        .kv_pages = kv_pages,
        .indices = idx_i32,
        .key_bits_raw = key_bits_raw,
        .seq_lens = seq_lens,
        .block_table = block_table,
        .query_start_len = query_start_len,
        .sm_scale = sm_scale,
        .kv_tile = kv_tile_prefill,
        .kv_words_pad = kv_words_pad,
    }, no_dups);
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
    const num_idx_blks = @divExact(topk_pad, DECODE_BLK);
    const num_idx_blks_pad = std.mem.alignForward(i64, num_idx_blks, LANES);
    const pages_per_seq_pad = std.mem.alignForward(i64, pages_per_seq, LANES);
    const kv_tile: i64 = if (topk <= 128) 128 else 256;

    const q_pad = if (hg_pad > hg)
        q.withTags(.{ .b, .hkv, .hg, .hd }).pad(0, .{ .hg = zml.Tensor.Pad{ .high = hg_pad - hg } })
    else
        q;
    const idx_i32 = if (indices.dtype() == .i32) indices else indices.convert(.i32);
    const idx_pad = if (topk_pad > topk)
        idx_i32.withTags(.{ .b, .topk }).pad(-1, .{ .topk = zml.Tensor.Pad{ .high = topk_pad - topk } })
    else
        idx_i32;
    const bt_i32 = if (block_table.dtype() == .i32) block_table else block_table.convert(.i32);
    const bt_pad = if (pages_per_seq_pad > pages_per_seq)
        bt_i32.withTags(.{ .b, .p }).pad(0, .{ .p = zml.Tensor.Pad{ .high = pages_per_seq_pad - pages_per_seq } })
    else
        bt_i32;

    // Classify every 64-index block on the VPU so DecodeKernel skips empty blocks in 1 cycle,
    // emits full-page DMAs directly for contiguous prefix ramps, and steps by 4 on aligned quads.
    // Code legend: 0 = empty, 2 = 16 aligned valid 4-token groups, 3 = general, 4+n = leading contiguous ramp of n valid tokens (1..64) followed by invalid.
    const sl_i32 = if (seq_lens.dtype() == .i32) seq_lens else seq_lens.convert(.i32);
    const qsl_i32 = if (query_start_len.dtype() == .i32) query_start_len else query_start_len.convert(.i32);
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

    const idx_3d = idx_pad.reshape(.{ .b = num_q_tokens, .blk = num_idx_blks, .lane = DECODE_BLK });
    const valid = idx_3d.cmp(.GE, .scalar(0, .i32))
        .logical(.AND, idx_3d.cmp(.LT, q_seq_len.broad(idx_3d.shape())));
    const valid_cnt = valid.convert(.i32).sum(.lane).squeeze(.lane);
    const lane_iota = zml.Tensor.iota(.init(.{ .lane = DECODE_BLK }, .i32), .lane).broad(idx_3d.shape());
    const idx0 = idx_3d.slice(.lane, .{ .end = 1 }).broad(idx_3d.shape());
    const expect_valid = lane_iota.cmp(.LT, valid_cnt.broad(idx_3d.shape()));
    const ramp_match = valid.select(idx_3d.cmp(.EQ, idx0.add(lane_iota)), zml.Tensor.scalar(true, .bool).broad(idx_3d.shape()));
    const matches_ramp = valid.cmp(.EQ, expect_valid).logical(.AND, ramp_match);
    const is_prefix_ramp = matches_ramp.all(.lane).squeeze(.lane);

    const is_empty = valid_cnt.cmp(.EQ, .scalar(0, .i32));
    const ramp_code = valid_cnt.addConstant(4);
    var blk_kind_raw = is_prefix_ramp.select(ramp_code, zml.Tensor.scalar(@as(i32, 3), .i32).broad(valid_cnt.shape()));
    if (page_size >= 4 and @mod(page_size, 4) == 0) {
        const idx_4d = idx_pad.reshape(.{ .b = num_q_tokens, .blk = num_idx_blks, .q4 = @divExact(DECODE_BLK, 4), .r4 = 4 });
        const r4_iota = zml.Tensor.iota(.init(.{ .r4 = 4 }, .i32), .r4).broad(idx_4d.shape());
        const q4_base = idx_4d.slice(.r4, .{ .end = 1 }).broad(idx_4d.shape());
        const q4_ok = q4_base.remainderConst(4).cmp(.EQ, .scalar(0, .i32))
            .logical(.AND, idx_4d.cmp(.EQ, q4_base.add(r4_iota)));
        const is_quad4 = valid_cnt.cmp(.EQ, .scalar(DECODE_BLK, .i32))
            .logical(.AND, q4_ok.all(.r4).squeeze(.r4).all(.q4).squeeze(.q4));
        blk_kind_raw = is_prefix_ramp.select(
            ramp_code,
            is_quad4.select(zml.Tensor.scalar(@as(i32, 2), .i32).broad(valid_cnt.shape()), zml.Tensor.scalar(@as(i32, 3), .i32).broad(valid_cnt.shape())),
        );
    }
    blk_kind_raw = is_empty.select(zml.Tensor.zeroes(valid_cnt.shape()), blk_kind_raw);
    const blk_kind_pad = if (num_idx_blks_pad > num_idx_blks)
        blk_kind_raw.pad(0, .{ .blk = zml.Tensor.Pad{ .high = num_idx_blks_pad - num_idx_blks } })
    else
        blk_kind_raw;

    const cfg: DecodeCfg = .{
        .num_q_tokens = num_q_tokens,
        .num_kv_heads = num_kv_heads,
        .hg = hg,
        .hg_pad = hg_pad,
        .head_dim = head_dim,
        .total_num_pages = total_num_pages,
        .page_size = page_size,
        .max_num_seqs = max_num_seqs,
        .pages_per_seq = pages_per_seq,
        .pages_per_seq_pad = pages_per_seq_pad,
        .topk = topk,
        .topk_pad = topk_pad,
        .num_idx_blks_pad = num_idx_blks_pad,
        .kv_tile = kv_tile,
        .q_dtype = q_dtype,
        .kv_dtype = kv_dtype,
        .sm_scale = sm_scale,
    };

    const mlir_ctx = zml.Compiler.current().mlir_ctx;
    const out = DecodeKernel.call(
        .{
            .kv_lens = seq_lens,
            .query_start_len = query_start_len,
            .block_table = bt_pad,
            .q = q_pad,
            .kv_pages = kv_pages,
            .indices = idx_pad,
            .blk_kind = blk_kind_pad,
        },
        .{ .o = q_pad.shape() },
        .{
            .cfg = cfg,
            .extras = .{
                .device_type = .tc,
                .disable_bounds_checks = true,
                .input_memory_spaces = &.{ null, null, .hbm, .hbm, .hbm, .hbm, .hbm },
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

    const active_raw = bits_pad
        .reshape(.{ .qb = num_q_blocks, .q = q_blk, .t = num_kv_tiles_raw, .w = words_per_kv_tile })
        .cmp(.NE, .scalar(0, .i32))
        .convert(.i32)
        .sum(.q)
        .squeeze(.q)
        .sum(.w)
        .squeeze(.w);
    const tile_active = if (num_kv_tiles_pad > num_kv_tiles_raw)
        active_raw.pad(0, .{ .t = zml.Tensor.Pad{ .high = num_kv_tiles_pad - num_kv_tiles_raw } })
    else
        active_raw;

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

fn unpackKvFromFlat(b: *mtt.Builder, flat: mtt.Value, kv_dtype: mtt.DType, num_kv_heads: i64, kv_tile: i64, head_dim: i64, h_idx: i64) KvPair {
    const packing = kvPackingOf(kv_dtype);
    if (packing == 1) {
        const stride: i32 = @intCast(2 * num_kv_heads);
        return .{
            .k = loadStrided2D(b, flat, 2 * h_idx, stride, kv_tile, head_dim),
            .v = loadStrided2D(b, flat, 2 * h_idx + 1, stride, kv_tile, head_dim),
        };
    }

    const ref_i32 = b.memRefBitcastShape(flat, &.{ kv_tile * num_kv_heads, head_dim }, .i32);
    const b_i32 = loadStrided2D(b, ref_i32, h_idx, @intCast(num_kv_heads), kv_tile, head_dim);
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

/// Online-softmax FlashAttention step updating `(m_ref[h], l_ref[h], acc_ref[h])`.
/// Leaves rows with all-false `score_mask` completely untouched (`m_ref` preserves `-inf`
/// until the first valid key is seen).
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
    const z0_i = b.constIndex(0);
    const neg_inf_kv = b.splat(-std.math.inf(f32), &.{ q_rows, kv_tile }, .f32);
    const neg_inf_128 = b.splat(-std.math.inf(f32), &.{ q_rows, LANES }, .f32);
    const zeros_kv = b.zeros(&.{ q_rows, kv_tile }, .f32);
    const zeros_128 = b.zeros(&.{ q_rows, LANES }, .f32);
    const zeros_acc = b.zeros(&.{ q_rows, head_dim }, .f32);
    const scale_v = b.splat(sm_scale, &.{ q_rows, kv_tile }, .f32);

    const qk_raw = b.matmulOpts(q_h, k_clean, zeros_kv, .{ .transpose_rhs = true });
    const qk = b.mulf(qk_raw, scale_v);
    const qk_for_max = b.select(score_mask, qk, neg_inf_kv);

    const m_tile_1d = b.multiReduction(.maximumf, qk_for_max, b.splat(-std.math.inf(f32), &.{q_rows}, .f32), &.{1});
    const m_tile_128 = b.broadcastTo(b.shapeCast(m_tile_1d, &.{ q_rows, 1 }), &.{ q_rows, LANES });

    const m_prev = b.shapeCast(b.vectorLoadShape(m_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, q_rows, LANES }), &.{ q_rows, LANES });
    const l_prev = b.shapeCast(b.vectorLoadShape(l_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, q_rows, LANES }), &.{ q_rows, LANES });
    const acc_prev = b.shapeCast(b.vectorLoadShape(acc_ref, &.{ h_idx, z0_i, z0_i }, &.{ 1, q_rows, head_dim }), &.{ q_rows, head_dim });

    const m_raw = b.maximumf(m_prev, m_tile_128);
    const m_safe = b.select(b.cmpf(.ogt, m_raw, neg_inf_128), m_raw, zeros_128);
    const prev_valid = b.cmpf(.ogt, m_prev, neg_inf_128);
    const alpha_128 = b.select(prev_valid, b.exp(b.select(prev_valid, b.subf(m_prev, m_safe), zeros_128)), zeros_128);

    const m_safe_kv = broadcastCols(b, m_safe, kv_tile);
    const qk_shifted = b.select(score_mask, b.subf(qk, m_safe_kv), zeros_kv);
    const p_f32 = b.select(score_mask, b.exp(qk_shifted), zeros_kv);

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

// ==================== Kernel 1: Decode / General Per-Query ====================

fn runDecode(b: *mtt.Builder, cfg: DecodeCfg) mtt.FinishError!void {
    const a = try b.declareArgsOpts(.{
        .kv_lens = .{ .ref = .{ .shape = &.{cfg.max_num_seqs}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .query_start_len = .{ .ref = .{ .shape = &.{cfg.max_num_seqs + 1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
        .block_table = .{ .ref = .{ .shape = &.{ cfg.max_num_seqs, cfg.pages_per_seq_pad }, .dtype = .i32, .memory_space = .hbm } },
        .q = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.num_kv_heads, cfg.hg_pad, cfg.head_dim }, .dtype = cfg.q_dtype, .memory_space = .hbm } },
        .kv_pages = .{ .ref = .{ .shape = &.{ cfg.total_num_pages, cfg.page_size, 2 * cfg.num_kv_heads, cfg.head_dim }, .dtype = cfg.kv_dtype, .memory_space = .hbm } },
        .indices = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm } },
        .blk_kind = .{ .ref = .{ .shape = &.{ cfg.num_q_tokens, cfg.num_idx_blks_pad }, .dtype = .i32, .memory_space = .hbm } },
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
        .seq_pages_smem = .{ .ref = .{ .shape = &.{cfg.pages_per_seq_pad}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .idx_smem = .{ .ref = .{ .shape = &.{ 2, cfg.topk_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .blk_kind_smem = .{ .ref = .{ .shape = &.{ 2, cfg.num_idx_blks_pad }, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        .o_pending_smem = .{ .ref = .{ .shape = &.{2}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
        // Strictly separated DMA semaphores
        .kv_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .q_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .o_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .idx_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .bk_sem = .{ .sem_array = .{ .shape = &.{2}, .kind = .dma } },
        .page_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
    }, &.{}, .{
        .core_type = .tc,
        .emit_scalar_prefetch_attr = true,
        .pallas_window_params = true,
        .window_hbm_refs = true,
        .scratch_operands = 17,
    });

    const c0 = b.constant(.i32, 0);
    const c1 = b.constant(.i32, 1);
    const neg1 = b.constant(.i32, -1);
    const num_q_c = b.constant(.i32, cfg.num_q_tokens);
    const max_seqs_c = b.constant(.i32, cfg.max_num_seqs);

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
            const i_sem = bb.semAt(args_.idx_sem, &.{slot});
            const bk_sem = bb.semAt(args_.bk_sem, &.{slot});
            const q_src = bb.memRefAt(args_.q, &.{ q_idx, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
            const q_dst = bb.memRefAt(args_.q_buf, &.{ slot, z0, z0, z0 }, &.{ c_cfg.num_kv_heads, c_cfg.hg_pad, c_cfg.head_dim }, &.{});
            const i_src = bb.memRefAt(args_.indices, &.{ q_idx, z0 }, &.{c_cfg.topk_pad}, &.{});
            const i_dst = bb.memRefAt(args_.idx_smem, &.{ slot, z0 }, &.{c_cfg.topk_pad}, &.{});
            const bk_src = bb.memRefAt(args_.blk_kind, &.{ q_idx, z0 }, &.{c_cfg.num_idx_blks_pad}, &.{});
            const bk_dst = bb.memRefAt(args_.blk_kind_smem, &.{ slot, z0 }, &.{c_cfg.num_idx_blks_pad}, &.{});
            if (!wait) {
                bb.enqueueDma(q_src, q_dst, q_sem, .{});
                bb.enqueueDma(i_src, i_dst, i_sem, .{});
                bb.enqueueDma(bk_src, bk_dst, bk_sem, .{});
            } else {
                bb.waitDma2(q_sem, q_src, q_dst, .{});
                bb.waitDma2(i_sem, i_src, i_dst, .{});
                bb.waitDma2(bk_sem, bk_src, bk_dst, .{});
            }
        }
    }.call;

    const waitKvTile = struct {
        fn call(bb: *mtt.Builder, c_cfg: DecodeCfg, args_: anytype, buf_slot: mtt.Value, n_valid: mtt.Value) void {
            const z0 = bb.constant(.i32, 0);
            const one = bb.constant(.i32, 1);
            const sem = bb.semAt(args_.kv_sem, &.{buf_slot});
            const full_p = divByConst(bb, n_valid, c_cfg.page_size);
            const rem_t = modByConst(bb, n_valid, c_cfg.page_size);
            var wl = bb.openFor(z0, full_p, one, .{});
            {
                const src = bb.memRefAt(args_.kv_pages, &.{ z0, z0, z0, z0 }, &.{ c_cfg.page_size, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
                const dst = bb.memRefAt(args_.kv_buf, &.{ buf_slot, z0, z0, z0 }, &.{ c_cfg.page_size, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{});
                bb.waitDma2(sem, src, dst, .{});
                wl.close();
            }
            var if_r = bb.openIf(bb.cmpi(.sgt, rem_t, z0));
            {
                const src = bb.memRefAt(args_.kv_pages, &.{ z0, z0, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{rem_t});
                const dst = bb.memRefAt(args_.kv_buf, &.{ buf_slot, z0, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{rem_t});
                bb.waitDma2(sem, src, dst, .{});
                if_r.close();
            }
        }
    }.call;

    // Coalesces contiguous in-page token runs directly from 4D `kv_pages` into `kv_buf[buf_slot, 0..n_valid)`.
    // Uses VPU-classified 64-index blocks (`blk_kind_smem`) to skip empty blocks in 1 cycle, emit direct
    // page DMAs for contiguous prefix ramps, and step by 4 on aligned compressed-indexer quads.
    const fillTile = struct {
        fn call(bb: *mtt.Builder, c_cfg: DecodeCfg, args_: anytype, idx_slot: mtt.Value, buf_slot: mtt.Value, seq_len: mtt.Value, start_cursor: mtt.Value) [2]mtt.Value {
            const z0 = bb.constant(.i32, 0);
            const one = bb.constant(.i32, 1);
            const two = bb.constant(.i32, 2);
            const four = bb.constant(.i32, 4);
            const blk_c = bb.constant(.i32, DECODE_BLK);
            const topk_c = bb.constant(.i32, c_cfg.topk);
            const kv_tile_c = bb.constant(.i32, c_cfg.kv_tile);
            const page_sz_c = bb.constant(.i32, c_cfg.page_size);
            const max_page_c = bb.constant(.i32, c_cfg.pages_per_seq - 1);
            const max_phys_p = bb.constant(.i32, c_cfg.total_num_pages - 1);
            const idx_i = bb.toIndex(idx_slot);
            const sem = bb.semAt(args_.kv_sem, &.{buf_slot});

            var lp = bb.openWhile(.{ start_cursor, z0 }, .{ .i32, .i32 });
            {
                const cur = lp.before_carried[0];
                const dst = lp.before_carried[1];
                lp.yieldBefore(bb.andi(bb.cmpi(.slt, cur, topk_c), bb.cmpi(.slt, dst, kv_tile_c)), .{ cur, dst });
            }
            {
                const cur = lp.after_carried[0];
                const dst = lp.after_carried[1];
                const blk = divByConst(bb, cur, DECODE_BLK);
                const off = modByConst(bb, cur, DECODE_BLK);
                const blk_start = bb.muli(blk, blk_c);
                const blk_end = bb.minsi(bb.addi(blk_start, blk_c), topk_c);
                const kind = bb.scalarLoad(args_.blk_kind_smem, &.{ idx_i, bb.toIndex(blk) });

                var if_empty = bb.openIfElse(bb.cmpi(.eq, kind, z0), .{ .i32, .i32 });
                {
                    // Case 0: empty 64-index block — skip in 1 cycle.
                    if_empty.yieldThen(.{ blk_end, dst });
                }
                {
                    var if_ramp = bb.openIfElse(bb.cmpi(.sgt, kind, four), .{ .i32, .i32 });
                    {
                        // Case 4+n: contiguous prefix ramp of `ramp_n` valid tokens starting at `idx_smem[blk_start]`.
                        const ramp_n = bb.subi(kind, four);
                        const rem_ramp = bb.maxsi(z0, bb.subi(ramp_n, off));
                        const take_total = bb.minsi(rem_ramp, bb.subi(kv_tile_c, dst));
                        const base_pos = bb.addi(bb.scalarLoad(args_.idx_smem, &.{ idx_i, bb.toIndex(blk_start) }), off);

                        var r_emit = bb.openWhile(.{z0}, .{.i32});
                        {
                            r_emit.yieldBefore(bb.cmpi(.slt, r_emit.before_carried[0], take_total), .{r_emit.before_carried[0]});
                        }
                        {
                            const em = r_emit.after_carried[0];
                            const p = bb.addi(base_pos, em);
                            const log_p = bb.minsi(divByConst(bb, p, c_cfg.page_size), max_page_c);
                            const in_p = modByConst(bb, p, c_cfg.page_size);
                            const raw_phys = bb.scalarLoad(args_.seq_pages_smem, &.{bb.toIndex(log_p)});
                            const phys_p = bb.maxsi(z0, bb.minsi(raw_phys, max_phys_p));
                            const chunk = bb.minsi(bb.subi(take_total, em), bb.subi(page_sz_c, in_p));

                            const src = bb.memRefAt(args_.kv_pages, &.{ phys_p, in_p, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{chunk});
                            const dst_ref = bb.memRefAt(args_.kv_buf, &.{ buf_slot, bb.addi(dst, em), z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{chunk});
                            bb.enqueueDma(src, dst_ref, sem, .{});
                            r_emit.yieldAfter(.{bb.addi(em, chunk)});
                        }
                        const done_ramp = bb.cmpi(.sge, bb.addi(off, take_total), ramp_n);
                        const next_cur = bb.select(done_ramp, blk_end, bb.addi(cur, take_total));
                        if_ramp.yieldThen(.{ next_cur, bb.addi(dst, take_total) });
                    }
                    {
                        const rem_dst = bb.subi(kv_tile_c, dst);
                        const use_quad = if (c_cfg.page_size >= 4 and @mod(c_cfg.page_size, 4) == 0)
                            bb.andi(bb.cmpi(.eq, kind, two), bb.andi(bb.cmpi(.eq, bb.andi(off, bb.constant(.i32, 3)), z0), bb.cmpi(.sge, rem_dst, four)))
                        else
                            bb.cmpi(.slt, z0, z0);

                        var if_quad = bb.openIfElse(use_quad, .{ .i32, .i32 });
                        {
                            // Case 2: 16 aligned valid 4-token groups — coalesce in steps of 4.
                            const pos = bb.scalarLoad(args_.idx_smem, &.{ idx_i, bb.toIndex(cur) });
                            const log_p = bb.minsi(divByConst(bb, pos, c_cfg.page_size), max_page_c);
                            const in_p = modByConst(bb, pos, c_cfg.page_size);
                            const raw_phys = bb.scalarLoad(args_.seq_pages_smem, &.{bb.toIndex(log_p)});
                            const phys_p = bb.maxsi(z0, bb.minsi(raw_phys, max_phys_p));

                            const max_q = bb.andi(bb.minsi(bb.minsi(bb.subi(blk_end, cur), rem_dst), bb.subi(page_sz_c, in_p)), bb.constant(.i32, -4));
                            var qlp = bb.openWhile(.{four}, .{.i32});
                            {
                                const r = qlp.before_carried[0];
                                const in_b = bb.cmpi(.slt, r, max_q);
                                const safe_c = bb.minsi(bb.addi(cur, r), bb.subi(topk_c, one));
                                const nxt_pos = bb.scalarLoad(args_.idx_smem, &.{ idx_i, bb.toIndex(safe_c) });
                                qlp.yieldBefore(bb.andi(in_b, bb.cmpi(.eq, nxt_pos, bb.addi(pos, r))), .{r});
                            }
                            {
                                qlp.yieldAfter(.{bb.addi(qlp.after_carried[0], four)});
                            }
                            const run_len = qlp.results[0];
                            const src = bb.memRefAt(args_.kv_pages, &.{ phys_p, in_p, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{run_len});
                            const dst_ref = bb.memRefAt(args_.kv_buf, &.{ buf_slot, dst, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{run_len});
                            bb.enqueueDma(src, dst_ref, sem, .{});
                            if_quad.yieldThen(.{ bb.addi(cur, run_len), bb.addi(dst, run_len) });
                        }
                        {
                            // Case 3: general scalar coalescing fallback.
                            const pos = bb.scalarLoad(args_.idx_smem, &.{ idx_i, bb.toIndex(cur) });
                            const valid = bb.andi(bb.cmpi(.sge, pos, z0), bb.cmpi(.slt, pos, seq_len));
                            var if_v = bb.openIfElse(valid, .{ .i32, .i32 });
                            {
                                const log_p = bb.minsi(divByConst(bb, pos, c_cfg.page_size), max_page_c);
                                const in_p = modByConst(bb, pos, c_cfg.page_size);
                                const raw_phys = bb.scalarLoad(args_.seq_pages_smem, &.{bb.toIndex(log_p)});
                                const phys_p = bb.maxsi(z0, bb.minsi(raw_phys, max_phys_p));

                                const rem_idx = bb.subi(blk_end, cur);
                                const rem_page = bb.subi(page_sz_c, in_p);
                                const rem_seq = bb.subi(seq_len, pos);
                                const max_run = bb.minsi(bb.minsi(rem_idx, rem_dst), bb.minsi(rem_page, rem_seq));

                                var rlp = bb.openWhile(.{one}, .{.i32});
                                {
                                    const r = rlp.before_carried[0];
                                    const in_b = bb.cmpi(.slt, r, max_run);
                                    const safe_c = bb.minsi(bb.addi(cur, r), bb.subi(topk_c, one));
                                    const nxt_pos = bb.scalarLoad(args_.idx_smem, &.{ idx_i, bb.toIndex(safe_c) });
                                    const contig = bb.cmpi(.eq, nxt_pos, bb.addi(pos, r));
                                    rlp.yieldBefore(bb.andi(in_b, contig), .{r});
                                }
                                {
                                    rlp.yieldAfter(.{bb.addi(rlp.after_carried[0], one)});
                                }
                                const run_len = rlp.results[0];

                                const src = bb.memRefAt(args_.kv_pages, &.{ phys_p, in_p, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{run_len});
                                const dst_ref = bb.memRefAt(args_.kv_buf, &.{ buf_slot, dst, z0, z0 }, &.{ kDyn, 2 * c_cfg.num_kv_heads, c_cfg.head_dim }, &.{run_len});
                                bb.enqueueDma(src, dst_ref, sem, .{});
                                if_v.yieldThen(.{ bb.addi(cur, run_len), bb.addi(dst, run_len) });
                            }
                            {
                                if_v.yieldElse(.{ bb.addi(cur, one), dst });
                            }
                            if_quad.yieldElse(.{ if_v.results[0], if_v.results[1] });
                        }
                        if_ramp.yieldElse(.{ if_quad.results[0], if_quad.results[1] });
                    }
                    if_empty.yieldElse(.{ if_ramp.results[0], if_ramp.results[1] });
                }
                lp.yieldAfter(.{ if_empty.results[0], if_empty.results[1] });
            }
            return .{ lp.results[0], lp.results[1] };
        }
    }.call;

    // Active queries only: [0, total_active_q).
    var if_any_q = b.openIf(bbCmpGt(b, total_active_q, c0));
    {
        copyQueryRow(b, cfg, a, c0, c0, false);

        var q_lp = b.openFor(c0, total_active_q, c1, .{ c0, neg1 });
        {
            const q_idx = q_lp.iv;
            const seq_in = q_lp.carried[0];
            const loaded_seq_in = q_lp.carried[1];

            const q_slot = b.andi(q_idx, c1);
            const next_q_slot = b.subi(c1, q_slot);
            const next_q = b.addi(q_idx, c1);

            var if_nq = b.openIf(b.cmpi(.slt, next_q, total_active_q));
            {
                copyQueryRow(b, cfg, a, next_q, next_q_slot, false);
                if_nq.close();
            }
            copyQueryRow(b, cfg, a, q_idx, q_slot, true);

            // Advance `seq_idx` past any empty/completed sequences.
            var s_adv = b.openWhile(.{seq_in}, .{.i32});
            {
                const s = s_adv.before_carried[0];
                const in_b = b.cmpi(.slt, s, max_seqs_c);
                const safe_s = b.minsi(s, b.subi(max_seqs_c, c1));
                const s_end = b.scalarLoad(a.query_start_len, &.{b.toIndex(b.addi(safe_s, c1))});
                s_adv.yieldBefore(b.andi(in_b, b.cmpi(.sge, q_idx, s_end)), .{s});
            }
            {
                s_adv.yieldAfter(.{b.addi(s_adv.after_carried[0], c1)});
            }
            const seq_idx = s_adv.results[0];

            waitOutputSlot(b, cfg, a, q_slot);

            // Load sequence page table when switching sequences.
            var if_load_tbl = b.openIf(b.cmpi(.ne, seq_idx, loaded_seq_in));
            {
                const p_sem = b.semAt(a.page_sem, &.{c0});
                const p_src = b.memRefAt(a.block_table, &.{ seq_idx, c0 }, &.{cfg.pages_per_seq_pad}, &.{});
                const p_dst = b.memRefAt(a.seq_pages_smem, &.{c0}, &.{cfg.pages_per_seq_pad}, &.{});
                b.enqueueDma(p_src, p_dst, p_sem, .{});
                b.waitDma2(p_sem, p_src, p_dst, .{});
                if_load_tbl.close();
            }

            const z0_i = b.constIndex(0);
            const neg_inf_128 = b.splat(-std.math.inf(f32), &.{ 1, cfg.hg_pad, LANES }, .f32);
            const zeros_128 = b.zeros(&.{ 1, cfg.hg_pad, LANES }, .f32);
            const zeros_acc = b.zeros(&.{ 1, cfg.hg_pad, cfg.head_dim }, .f32);
            for (0..@intCast(cfg.num_kv_heads)) |hu| {
                const h_idx = b.constIndex(@intCast(hu));
                b.vectorStoreAt(a.m_ref, neg_inf_128, &.{ h_idx, z0_i, z0_i });
                b.vectorStoreAt(a.l_ref, zeros_128, &.{ h_idx, z0_i, z0_i });
                b.vectorStoreAt(a.acc_ref, zeros_acc, &.{ h_idx, z0_i, z0_i });
            }

            const seq_len = b.scalarLoad(a.kv_lens, &.{b.toIndex(seq_idx)});
            var if_has_kv = b.openIfElse(b.cmpi(.sgt, seq_len, c0), .{.i32});
            {
                const first = fillTile(b, cfg, a, q_slot, c0, seq_len, c0);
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

                    const nxt = fillTile(b, cfg, a, q_slot, next_buf, seq_len, cur_c);
                    waitKvTile(b, cfg, a, buf_s, cur_cnt);

                    const score_mask = b.cmpi(.slt, b.iota(&.{ cfg.hg_pad, cfg.kv_tile }, .i32, &.{1}), b.splat(cur_cnt, &.{ cfg.hg_pad, cfg.kv_tile }, .i32));
                    const kv_mask = b.cmpi(.slt, b.iota(&.{ cfg.kv_tile, cfg.head_dim }, .i32, &.{0}), b.splat(cur_cnt, &.{ cfg.kv_tile, cfg.head_dim }, .i32));
                    const zeros_hd_f32 = b.zeros(&.{ cfg.kv_tile, cfg.head_dim }, .f32);
                    const slot_ref = b.memRefAt(a.kv_buf, &.{ buf_s, c0, c0, c0 }, &.{ cfg.kv_tile, 2 * cfg.num_kv_heads, cfg.head_dim }, &.{});
                    const flat_kv = b.memRefReshape(slot_ref, &.{ cfg.kvFlatRows(), cfg.head_dim });
                    const q_slot_i = b.toIndex(q_slot);

                    for (0..@intCast(cfg.num_kv_heads)) |hu| {
                        const h_i64: i64 = @intCast(hu);
                        const h_idx = b.constIndex(h_i64);
                        const q_h = b.shapeCast(
                            b.vectorLoadShape(a.q_buf, &.{ q_slot_i, h_idx, z0_i, z0_i }, &.{ 1, 1, cfg.hg_pad, cfg.head_dim }),
                            &.{ cfg.hg_pad, cfg.head_dim },
                        );
                        const kv = unpackKvFromFlat(b, flat_kv, cfg.kv_dtype, cfg.num_kv_heads, cfg.kv_tile, cfg.head_dim, h_i64);
                        const k_clean = b.select(kv_mask, kv.k.to(.f32), zeros_hd_f32).to(cfg.q_dtype);
                        const v_clean = b.select(kv_mask, kv.v.to(.f32), zeros_hd_f32).to(cfg.kv_dtype);
                        onlineSoftmaxStep(b, a.m_ref, a.l_ref, a.acc_ref, h_idx, q_h, k_clean, v_clean, score_mask, cfg.hg_pad, cfg.kv_tile, cfg.head_dim, cfg.kv_dtype, cfg.sm_scale);
                    }
                    t_lp.yieldAfter(.{ nxt[0], nxt[1], next_buf, b.addi(t_idx, c1) });
                }
                if_has_kv.yieldThen(.{t_lp.results[3]});
            }
            {
                if_has_kv.yieldElse(.{c0});
            }
            const tiles_done = if_has_kv.results[0];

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
            q_lp.yield(.{ seq_idx, seq_idx });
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
    const zeros_kv_hd_f32 = b.zeros(&.{ cfg.kv_tile, cfg.head_dim }, .f32);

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
                            const kv = unpackKvFromFlat(b, flat_kv, cfg.kv_dtype, cfg.num_kv_heads, cfg.kv_tile, cfg.head_dim, h_i64);
                            const k_clean = b.select(kv_mask, kv.k.to(.f32), zeros_kv_hd_f32).to(cfg.q_dtype);
                            const v_clean = b.select(kv_mask, kv.v.to(.f32), zeros_kv_hd_f32).to(cfg.kv_dtype);
                            onlineSoftmaxStep(b, a.m_ref, a.l_ref, a.acc_ref, h_idx, q_h, k_clean, v_clean, score_mask, cfg.q_rows, cfg.kv_tile, cfg.head_dim, cfg.kv_dtype, cfg.sm_scale);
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
/// builds the exact 1-bit-per-key mask in SMEM and detects duplicate valid indices in one pass,
/// replacing XLA's slow generic `bitwise_or` scatter fusion (~12.5 ms/layer -> ~0.15 ms/layer).
fn runBuildBitmapSc(b: *mtt.Builder, cfg: BuildBitmapScCfg) mtt.FinishError!void {
    std.debug.assert(cfg.lanes == 16);
    std.debug.assert(@mod(cfg.num_q_pad, 8) == 0 and cfg.num_q_pad >= 8);
    std.debug.assert(@mod(cfg.topk_pad, 128) == 0 and cfg.topk_pad >= 128);
    std.debug.assert(@mod(cfg.kv_words_pad, 128) == 0 and cfg.kv_words_pad >= 128);
    std.debug.assert(@mod(cfg.seqs_pad, 16) == 0 and cfg.seqs_pad >= cfg.max_num_seqs);
    std.debug.assert(@mod(cfg.qsl_pad, 16) == 0 and cfg.qsl_pad >= cfg.max_num_seqs + 1);

    const units = cfg.num_cores * cfg.num_subcores;
    const dup_len = units * cfg.lanes;
    const Spec = mtt.ArgSpec.Kind;
    const a = try b.declareArgsOpts(.{
        .core_idx = Spec{ .scalar = .i32 },
        .subcore_idx = Spec{ .scalar = .i32 },
        .indices = Spec{ .ref = .{ .shape = &.{ cfg.num_q_pad, cfg.topk_pad }, .dtype = .i32, .memory_space = .hbm } },
        .seq_lens = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .hbm } },
        .query_start_len = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .hbm } },
        .key_bits = Spec{ .ref = .{ .shape = &.{ cfg.num_q_pad, cfg.kv_words_pad }, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .dup_flags = Spec{ .ref = .{ .shape = &.{dup_len}, .dtype = .i32, .memory_space = .hbm, .role = .output } },
        .sl_buf = Spec{ .ref = .{ .shape = &.{cfg.seqs_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .qsl_buf = Spec{ .ref = .{ .shape = &.{cfg.qsl_pad}, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .idx_buf = Spec{ .ref = .{ .shape = &.{ 8, cfg.topk_pad }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .bits_buf = Spec{ .ref = .{ .shape = &.{ 8, cfg.kv_words_pad }, .dtype = .i32, .memory_space = .vmem, .role = .scratch } },
        .bits_smem = Spec{ .ref = .{ .shape = &.{cfg.kv_words_pad}, .dtype = .i32, .memory_space = .smem, .role = .scratch } },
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
    const c8 = b.constant(.i32, 8);
    const c16 = b.constant(.i32, 16);
    const c31 = b.constant(.i32, 31);
    const topk_c = b.constant(.i32, cfg.topk);
    const num_q_c = b.constant(.i32, cfg.num_q_tokens);
    const max_seqs_c = b.constant(.i32, cfg.max_num_seqs);
    const words_c = b.constant(.i32, cfg.kv_words_pad);
    const num_blks = @divExact(cfg.num_q_pad, 8);

    const zero_v = b.zeros(&.{cfg.lanes}, .i32);
    const lane_iota = b.iota(&.{cfg.lanes}, .i32, &.{0});

    const sem = b.semAt(a.dma_sem, &.{c0});
    b.enqueueDma(a.seq_lens, a.sl_buf, sem, .{});
    b.enqueueDma(a.query_start_len, a.qsl_buf, sem, .{});
    b.waitDma2(sem, a.seq_lens, a.sl_buf, .{});
    b.waitDma2(sem, a.query_start_len, a.qsl_buf, .{});

    const total_active_q = b.minsi(b.scalarLoad(a.qsl_buf, &.{b.constIndex(cfg.max_num_seqs)}), num_q_c);
    const unit = b.addi(b.muli(a.core_idx, b.constant(.i32, cfg.num_subcores)), a.subcore_idx);

    var blk_lp = b.openFor(unit, b.constant(.i32, num_blks), b.constant(.i32, units), .{c0});
    {
        const blk = blk_lp.iv;
        const dup_in = blk_lp.carried[0];
        const q_base = b.muli(blk, c8);
        const blk_active = b.cmpi(.slt, q_base, total_active_q);

        var if_act = b.openIfElse(blk_active, .{.i32});
        {
            const idx_hbm = b.memRefSlice(a.indices, &.{ q_base, c0 }, &.{ 8, cfg.topk_pad }, &.{});
            b.enqueueDma(idx_hbm, a.idx_buf, sem, .{});
            b.waitDma2(sem, idx_hbm, a.idx_buf, .{});

            // Advance `seq_idx` once to the first sequence covering `q_base`.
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

            var r_lp = b.openFor(c0, c8, c1, .{ dup_in, s_init.results[0] });
            {
                const r = r_lp.iv;
                const r_dup = r_lp.carried[0];
                const r_seq_in = r_lp.carried[1];
                const q_idx = b.addi(q_base, r);
                const bits_row = b.memRefAt(a.bits_buf, &.{ r, c0 }, &.{cfg.kv_words_pad}, &.{});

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

                var if_r = b.openIfElse(b.cmpi(.sgt, r_sl, c0), .{.i32});
                {
                    // Active word count aligned up to 16 (<= kv_words_pad).
                    const raw_w = b.shrui(b.addi(r_sl, c31), c5);
                    const act_w = b.minsi(b.andi(b.addi(raw_w, b.constant(.i32, 15)), b.constant(.i32, -16)), words_c);

                    var z_sm = b.openFor(c0, act_w, c1, .{});
                    {
                        b.scalarStore(a.bits_smem, c0, &.{b.toIndex(z_sm.iv)});
                        z_sm.close();
                    }

                    const r_idx = b.toIndex(r);
                    const c3 = b.constant(.i32, 3);
                    const c15 = b.constant(.i32, 15);
                    const c32 = b.constant(.i32, 32);
                    const c_ffff = b.constant(.i32, 0xFFFF);
                    const c_0xf = b.constant(.i32, 0xF);
                    const ones_v = b.splat(@as(i32, 1), &.{cfg.lanes}, .i32);
                    const topk_v = b.splat(topk_c, &.{cfg.lanes}, .i32);
                    const r_sl_v = b.splat(r_sl, &.{cfg.lanes}, .i32);
                    const c3_v = b.splat(c3, &.{cfg.lanes}, .i32);
                    const c15_v = b.splat(c15, &.{cfg.lanes}, .i32);
                    const lane_mod4 = b.andi(lane_iota, c3_v);
                    const is_end_of_quad = b.cmpi(.eq, lane_mod4, c3_v);
                    const next_lane = b.minsi(b.addi(lane_iota, ones_v), c15_v);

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
                        const v = b.vectorLoadShape(a.idx_buf, &.{ r_idx, b.toIndex(ti) }, &.{cfg.lanes});
                        const ti_v = b.addi(b.splat(ti, &.{cfg.lanes}, .i32), lane_iota);
                        const valid_v = b.andi(b.cmpi(.slt, ti_v, topk_v), b.andi(b.cmpi(.sge, v, zero_v), b.cmpi(.slt, v, r_sl_v)));
                        // Single butterfly gives both `cnt == 0` (skip) and `cnt == 16` (all valid).
                        const valid_cnt = scPopCount16(b, lane_iota, valid_v, zero_v, ones_v);

                        var if_any = b.openIfElse(b.cmpi(.sgt, valid_cnt, c0), .{.i32});
                        {
                            var if_full = b.openIfElse(b.cmpi(.eq, valid_cnt, c16), .{.i32});
                            {
                                // 1-cycle endpoint pre-filter skips the `is_contig` butterfly on sparse chunks.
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

                                var if_contig = b.openIfElse(is_contig, .{.i32});
                                {
                                    // Fast path 1: 16 consecutive valid tokens — set 16 bits in 1 or 2 SMEM writes.
                                    const w = b.shrui(v0, c5);
                                    const off = b.andi(v0, c31);
                                    const lo_mask = b.shli(c_ffff, off);
                                    const w_idx = b.toIndex(w);
                                    const old0 = b.scalarLoad(a.bits_smem, &.{w_idx});
                                    b.scalarStore(a.bits_smem, b.ori(old0, lo_mask), &.{w_idx});
                                    const dup0 = b.ori(d_cur, b.andi(old0, lo_mask));
                                    var if_hi = b.openIfElse(b.cmpi(.sgt, off, c16), .{.i32});
                                    {
                                        const hi_mask = b.shrui(c_ffff, b.subi(c32, off));
                                        const w1_idx = b.toIndex(b.addi(w, c1));
                                        const old1 = b.scalarLoad(a.bits_smem, &.{w1_idx});
                                        b.scalarStore(a.bits_smem, b.ori(old1, hi_mask), &.{w1_idx});
                                        if_hi.yieldThen(.{b.ori(dup0, b.andi(old1, hi_mask))});
                                    }
                                    {
                                        if_hi.yieldElse(.{dup0});
                                    }
                                    if_contig.yieldThen(.{if_hi.results[0]});
                                }
                                {
                                    // Fast path 2: 4 aligned valid 4-token compressed groups — 4 SMEM writes.
                                    const v_next = b.dynamicGather(v, next_lane, &.{0});
                                    const ok_mod4 = b.cmpi(.eq, b.andi(v, c3_v), lane_mod4);
                                    const ok_step = b.ori(is_end_of_quad, b.cmpi(.eq, v_next, b.addi(v, ones_v)));
                                    const is_quad4 = b.cmpi(.ne, scAll16(b, lane_iota, b.andi(ok_mod4, ok_step), zero_v, ones_v), c0);

                                    var if_quad = b.openIfElse(is_quad4, .{.i32});
                                    {
                                        var q_dup = d_cur;
                                        inline for ([_]i64{ 0, 4, 8, 12 }) |qlane| {
                                            const gp = b.vectorExtract(v, &.{qlane});
                                            const w = b.shrui(gp, c5);
                                            const bit4 = b.shli(c_0xf, b.andi(gp, c31));
                                            const w_idx = b.toIndex(w);
                                            const old = b.scalarLoad(a.bits_smem, &.{w_idx});
                                            b.scalarStore(a.bits_smem, b.ori(old, bit4), &.{w_idx});
                                            q_dup = b.ori(q_dup, b.andi(old, bit4));
                                        }
                                        if_quad.yieldThen(.{q_dup});
                                    }
                                    {
                                        var g_dup = d_cur;
                                        inline for (0..16) |lane| {
                                            const pos = b.vectorExtract(v, &.{@as(i64, @intCast(lane))});
                                            const w = b.shrui(pos, c5);
                                            const bit = b.shli(c1, b.andi(pos, c31));
                                            const w_idx = b.toIndex(w);
                                            const old = b.scalarLoad(a.bits_smem, &.{w_idx});
                                            b.scalarStore(a.bits_smem, b.ori(old, bit), &.{w_idx});
                                            g_dup = b.ori(g_dup, b.andi(old, bit));
                                        }
                                        if_quad.yieldElse(.{g_dup});
                                    }
                                    if_contig.yieldElse(.{if_quad.results[0]});
                                }
                                if_full.yieldThen(.{if_contig.results[0]});
                            }
                            {
                                // Partial chunk (1..15 valid elements): vector-register extract, no extra butterflies.
                                var p_dup = d_cur;
                                inline for (0..16) |lane| {
                                    const pos = b.vectorExtract(v, &.{@as(i64, @intCast(lane))});
                                    const ok_pos = b.andi(
                                        b.cmpi(.slt, b.addi(ti, b.constant(.i32, @as(i64, @intCast(lane)))), topk_c),
                                        b.andi(b.cmpi(.sge, pos, c0), b.cmpi(.slt, pos, r_sl)),
                                    );
                                    var if_ok = b.openIfElse(ok_pos, .{.i32});
                                    {
                                        const w = b.shrui(pos, c5);
                                        const bit = b.shli(c1, b.andi(pos, c31));
                                        const w_idx = b.toIndex(w);
                                        const old = b.scalarLoad(a.bits_smem, &.{w_idx});
                                        b.scalarStore(a.bits_smem, b.ori(old, bit), &.{w_idx});
                                        if_ok.yieldThen(.{b.ori(p_dup, b.andi(old, bit))});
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
                        k_lp.yield(.{if_any.results[0]});
                    }

                    // Pack active SMEM words into VMEM 16-lane vectors, then zero any trailing words.
                    var pk = b.openFor(c0, act_w, c16, .{});
                    {
                        const base_w = pk.iv;
                        var w_vec = zero_v;
                        inline for (0..16) |lane| {
                            const w_s = b.scalarLoad(a.bits_smem, &.{b.toIndex(b.addi(base_w, b.constant(.i32, @as(i64, @intCast(lane)))))});
                            const is_lane = b.cmpi(.eq, lane_iota, b.splat(@as(i32, @intCast(lane)), &.{cfg.lanes}, .i32));
                            w_vec = b.select(is_lane, b.splat(w_s, &.{cfg.lanes}, .i32), w_vec);
                        }
                        b.vectorStoreAt(bits_row, w_vec, &.{b.toIndex(base_w)});
                        pk.close();
                    }
                    var zt = b.openFor(act_w, words_c, c16, .{});
                    {
                        b.vectorStoreAt(bits_row, zero_v, &.{b.toIndex(zt.iv)});
                        zt.close();
                    }
                    if_r.yieldThen(.{k_lp.results[0]});
                }
                {
                    var zr = b.openFor(c0, words_c, c16, .{});
                    {
                        b.vectorStoreAt(bits_row, zero_v, &.{b.toIndex(zr.iv)});
                        zr.close();
                    }
                    if_r.yieldElse(.{r_dup});
                }
                r_lp.yield(.{ if_r.results[0], cur_s });
            }
            if_act.yieldThen(.{r_lp.results[0]});
        }
        {
            // Entire 8-row block is inactive padding: zero directly in VMEM without reading indices.
            inline for (0..8) |ru| {
                const bits_row = b.memRefAt(a.bits_buf, &.{ b.constant(.i32, @as(i64, @intCast(ru))), c0 }, &.{cfg.kv_words_pad}, &.{});
                var zr = b.openFor(c0, words_c, c16, .{});
                {
                    b.vectorStoreAt(bits_row, zero_v, &.{b.toIndex(zr.iv)});
                    zr.close();
                }
            }
            if_act.yieldElse(.{dup_in});
        }

        const out_hbm = b.memRefSlice(a.key_bits, &.{ q_base, c0 }, &.{ 8, cfg.kv_words_pad }, &.{});
        b.enqueueDma(a.bits_buf, out_hbm, sem, .{});
        b.waitDma2(sem, a.bits_buf, out_hbm, .{});
        blk_lp.yield(.{if_act.results[0]});
    }

    const dup_flag = b.select(b.cmpi(.ne, blk_lp.results[0], c0), c1, c0);
    b.vectorStoreAt(a.dup_buf, b.splat(dup_flag, &.{cfg.lanes}, .i32), &.{b.constIndex(0)});
    const dup_hbm = b.memRefSlice(a.dup_flags, &.{b.muli(unit, c16)}, &.{cfg.lanes}, &.{});
    b.enqueueDma(a.dup_buf, dup_hbm, sem, .{});
    b.waitDma2(sem, a.dup_buf, dup_hbm, .{});
}

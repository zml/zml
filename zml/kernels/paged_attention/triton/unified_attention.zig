const std = @import("std");

const mlir = @import("mlir");
const ttir = @import("mlir/dialects/ttir");

const zml = @import("zml/core");
const tri = zml.kernel.triton;
const Builder = tri.Builder;
const Value = tri.Value;
const DType = tri.DType;

const log = std.log.scoped(.@"zml/attention/triton");

pub const FP8_E4M3_MIN: f32 = -448.0;
pub const FP8_E4M3_MAX: f32 = 448.0;

/// `log_2(e)` — pre-multiply with this to turn `exp(x)` into `exp2(x * RCP_LN2)`.
const RCP_LN2: f32 = 1.4426950408889634;

pub const KernelUnifiedAttention2dPtr = struct {
    pub const Config = struct {
        query_capacity: i64,
        q_dtype: DType,
        kv_dtype: DType,
        k_strides: [3]i64,
        v_strides: [3]i64,
        o_dtype: DType,
        scale_dtype: DType = .f32,

        num_query_heads: i64,
        num_queries_per_kv: i64,

        block_size: i64,
        tile_size: i64,
        head_size: i64,
        head_size_padded: i64,

        use_alibi_slopes: bool,
        use_qq_bias: bool,
        use_softcap: bool,
        use_sinks: bool,
        sliding_window: i64,
        /// Sinks laid out `[token, head]` instead of one per head.
        per_token_sinks: bool = false,
        /// Width of a `[token, head, distance]` logit bias indexed by the distance from
        /// the query to the key; zero disables it.
        rel_bias_extent: i64 = 0,
        rel_bias_dtype: DType = .f32,

        stride_k_cache_3: i64 = 1,
        stride_v_cache_3: i64 = 1,

        block_q: i64,
        block_m: i64,
        use_fp8: bool,
        fp8_min: f32 = FP8_E4M3_MIN,
        fp8_max: f32 = FP8_E4M3_MAX,
        all_decode: bool = false,
        is_causal: bool = true,
    };

    pub const Kernel = tri.Kernel(Config, .{
        .name = "kernel_unified_attention_2d_ptr",
        .inputs = &.{
            "query_ptr",           "key_cache_ptr",       "value_cache_ptr",        "sink_ptr",
            "block_tables_ptr",    "seq_lens_ptr",        "alibi_slopes_ptr",       "qq_bias_ptr",
            "rel_bias_ptr",        "scale_ptr",           "k_scale_ptr",            "v_scale_ptr",
            "out_scale_ptr",       "softcap_ptr",         "block_table_stride_ptr", "query_stride_0_ptr",
            "query_stride_1_ptr",  "output_stride_0_ptr", "output_stride_1_ptr",    "qq_bias_stride_0_ptr",
            "query_start_len_ptr", "num_seqs_ptr",
        },
        .outputs = &.{"output"},
        .run = run,
    });
    fn run(b: *Builder, cfg: Config) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .query_ptr = .{ .ptr = cfg.q_dtype },
            .key_cache_ptr = .{ .ptr = cfg.kv_dtype },
            .value_cache_ptr = .{ .ptr = cfg.kv_dtype },
            .sink_ptr = .{ .ptr = cfg.scale_dtype },
            .block_tables_ptr = .{ .ptr = .i32 },
            .seq_lens_ptr = .{ .ptr = .i32 },
            .alibi_slopes_ptr = .{ .ptr = cfg.scale_dtype },
            .qq_bias_ptr = .{ .ptr = cfg.scale_dtype },
            .rel_bias_ptr = .{ .ptr = cfg.rel_bias_dtype },
            .scale_ptr = .{ .ptr = .f32 },
            .k_scale_ptr = .{ .ptr = .f32 },
            .v_scale_ptr = .{ .ptr = .f32 },
            .out_scale_ptr = .{ .ptr = .f32 },
            .softcap_ptr = .{ .ptr = .f32 },
            .block_table_stride_ptr = .{ .ptr = .i64 },
            .query_stride_0_ptr = .{ .ptr = .i64 },
            .query_stride_1_ptr = .{ .ptr = .i64 },
            .output_stride_0_ptr = .{ .ptr = .i64 },
            .output_stride_1_ptr = .{ .ptr = .i64 },
            .qq_bias_stride_0_ptr = .{ .ptr = .i64 },
            .query_start_len_ptr = .{ .ptr = .i32 },
            .num_seqs_ptr = .{ .ptr = .i32 },
            .output_ptr = .{ .ptr = cfg.o_dtype },
        });

        const scale = b.load(a.scale_ptr);
        const k_scale = b.load(a.k_scale_ptr);
        const v_scale = b.load(a.v_scale_ptr);
        const out_scale = b.load(a.out_scale_ptr);
        const softcap = b.load(a.softcap_ptr);
        const block_table_stride = b.load(a.block_table_stride_ptr);
        const query_stride_0 = b.load(a.query_stride_0_ptr);
        const query_stride_1 = b.load(a.query_stride_1_ptr);
        const output_stride_0 = b.load(a.output_stride_0_ptr);
        const output_stride_1 = b.load(a.output_stride_1_ptr);
        const qq_bias_stride_0 = b.load(a.qq_bias_stride_0_ptr);
        const num_seqs = b.load(a.num_seqs_ptr);

        kernelUnifiedAttention2d(
            b,
            a.output_ptr,
            a.query_ptr,
            a.key_cache_ptr,
            a.value_cache_ptr,
            a.sink_ptr,
            a.block_tables_ptr,
            a.seq_lens_ptr,
            a.alibi_slopes_ptr,
            a.qq_bias_ptr,
            a.rel_bias_ptr,
            scale,
            k_scale,
            v_scale,
            out_scale,
            softcap,
            block_table_stride,
            query_stride_0,
            query_stride_1,
            output_stride_0,
            output_stride_1,
            qq_bias_stride_0,
            a.query_start_len_ptr,
            num_seqs,
            cfg,
        );
    }
};

/// Direct port of Python `kernel_unified_attention_3d_ptr`.
pub const KernelUnifiedAttention3dPtr = struct {
    pub const Config = struct {
        q_dtype: DType,
        kv_dtype: DType,
        k_strides: [3]i64,
        v_strides: [3]i64,
        scale_dtype: DType = .f32,

        num_query_heads: i64,
        num_queries_per_kv: i64,

        block_size: i64,
        tile_size: i64,
        head_size: i64,
        head_size_padded: i64,

        use_alibi_slopes: bool,
        use_qq_bias: bool,
        use_softcap: bool,
        use_sinks: bool,
        sliding_window: i64,
        /// Sinks laid out `[token, head]` instead of one per head.
        per_token_sinks: bool = false,
        /// Width of a `[token, head, distance]` logit bias indexed by the distance from
        /// the query to the key; zero disables it.
        rel_bias_extent: i64 = 0,
        rel_bias_dtype: DType = .f32,

        stride_k_cache_3: i64 = 1,
        stride_v_cache_3: i64 = 1,

        block_q: i64,
        block_m: i64,
        num_segments_per_seq: i64,
        all_decode: bool = false,
        is_causal: bool = true,
    };

    pub const Kernel = tri.Kernel(Config, .{
        .name = "kernel_unified_attention_3d_ptr",
        .inputs = &.{
            "query_ptr",            "key_cache_ptr",          "value_cache_ptr",    "sink_ptr",
            "block_tables_ptr",     "seq_lens_ptr",           "alibi_slopes_ptr",   "qq_bias_ptr",
            "rel_bias_ptr",         "scale_ptr",              "k_scale_ptr",        "v_scale_ptr",
            "softcap_ptr",          "block_table_stride_ptr", "query_stride_0_ptr", "query_stride_1_ptr",
            "qq_bias_stride_0_ptr", "query_start_len_ptr",    "num_seqs_ptr",
        },
        .outputs = &.{ "segm_output", "segm_max", "segm_expsum" },
        .run = run,
    });
    fn run(b: *Builder, cfg: Config) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .query_ptr = .{ .ptr = cfg.q_dtype },
            .key_cache_ptr = .{ .ptr = cfg.kv_dtype },
            .value_cache_ptr = .{ .ptr = cfg.kv_dtype },
            .sink_ptr = .{ .ptr = cfg.scale_dtype },
            .block_tables_ptr = .{ .ptr = .i32 },
            .seq_lens_ptr = .{ .ptr = .i32 },
            .alibi_slopes_ptr = .{ .ptr = cfg.scale_dtype },
            .qq_bias_ptr = .{ .ptr = cfg.scale_dtype },
            .rel_bias_ptr = .{ .ptr = cfg.rel_bias_dtype },
            .scale_ptr = .{ .ptr = .f32 },
            .k_scale_ptr = .{ .ptr = .f32 },
            .v_scale_ptr = .{ .ptr = .f32 },
            .softcap_ptr = .{ .ptr = .f32 },
            .block_table_stride_ptr = .{ .ptr = .i64 },
            .query_stride_0_ptr = .{ .ptr = .i64 },
            .query_stride_1_ptr = .{ .ptr = .i64 },
            .qq_bias_stride_0_ptr = .{ .ptr = .i64 },
            .query_start_len_ptr = .{ .ptr = .i32 },
            .num_seqs_ptr = .{ .ptr = .i32 },
            .segm_output_ptr = .{ .ptr = .f32 },
            .segm_max_ptr = .{ .ptr = .f32 },
            .segm_expsum_ptr = .{ .ptr = .f32 },
        });

        const scale = b.load(a.scale_ptr);
        const k_scale = b.load(a.k_scale_ptr);
        const v_scale = b.load(a.v_scale_ptr);
        const softcap = b.load(a.softcap_ptr);
        const block_table_stride = b.load(a.block_table_stride_ptr);
        const query_stride_0 = b.load(a.query_stride_0_ptr);
        const query_stride_1 = b.load(a.query_stride_1_ptr);
        const qq_bias_stride_0 = b.load(a.qq_bias_stride_0_ptr);
        const num_seqs = b.load(a.num_seqs_ptr);

        kernelUnifiedAttention3d(
            b,
            a.segm_output_ptr,
            a.segm_max_ptr,
            a.segm_expsum_ptr,
            a.query_ptr,
            a.key_cache_ptr,
            a.value_cache_ptr,
            a.sink_ptr,
            a.block_tables_ptr,
            a.seq_lens_ptr,
            a.alibi_slopes_ptr,
            a.qq_bias_ptr,
            a.rel_bias_ptr,
            scale,
            k_scale,
            v_scale,
            softcap,
            block_table_stride,
            query_stride_0,
            query_stride_1,
            qq_bias_stride_0,
            a.query_start_len_ptr,
            num_seqs,
            cfg,
        );
    }
};

/// Direct port of Python `reduce_segments_ptr`.
pub const ReduceSegmentsPtr = struct {
    pub const Config = struct {
        o_dtype: DType,
        scale_dtype: DType = .f32,

        num_query_heads: i64,
        tile_size: i64,
        head_size: i64,
        head_size_padded: i64,

        block_q: i64,
        num_segments_per_seq: i64,

        use_fp8: bool,
        fp8_min: f32 = FP8_E4M3_MIN,
        fp8_max: f32 = FP8_E4M3_MAX,
    };

    pub const Kernel = tri.Kernel(Config, .{
        .name = "reduce_segments_ptr",
        .inputs = &.{
            "segm_output_ptr",        "segm_max_ptr",        "segm_expsum_ptr",     "seq_lens_ptr",
            "num_seqs_ptr",           "out_scale_inv_ptr",   "output_stride_0_ptr", "output_stride_1_ptr",
            "block_table_stride_ptr", "query_start_len_ptr",
        },
        .outputs = &.{"output"},
        .run = run,
    });
    fn run(b: *Builder, cfg: Config) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .segm_output_ptr = .{ .ptr = .f32 },
            .segm_max_ptr = .{ .ptr = .f32 },
            .segm_expsum_ptr = .{ .ptr = .f32 },
            .seq_lens_ptr = .{ .ptr = .i32 },
            .num_seqs_ptr = .{ .ptr = .i32 },
            .out_scale_inv_ptr = .{ .ptr = .f32 },
            .output_stride_0_ptr = .{ .ptr = .i64 },
            .output_stride_1_ptr = .{ .ptr = .i64 },
            .block_table_stride_ptr = .{ .ptr = .i64 },
            .query_start_len_ptr = .{ .ptr = .i32 },
            .output_ptr = .{ .ptr = cfg.o_dtype },
        });

        const num_seqs = b.load(a.num_seqs_ptr);
        const out_scale_inv = b.load(a.out_scale_inv_ptr);
        const output_stride_0 = b.load(a.output_stride_0_ptr);
        const output_stride_1 = b.load(a.output_stride_1_ptr);
        const block_table_stride = b.load(a.block_table_stride_ptr);

        reduceSegments(
            b,
            a.output_ptr,
            a.segm_output_ptr,
            a.segm_max_ptr,
            a.segm_expsum_ptr,
            a.seq_lens_ptr,
            num_seqs,
            out_scale_inv,
            output_stride_0,
            output_stride_1,
            block_table_stride,
            a.query_start_len_ptr,
            cfg,
        );
    }
};

// ============================================================================
// Helpers
// ============================================================================

fn ctx() *mlir.Context {
    return zml.Compiler.current().mlir_ctx;
}

fn isFp8(dt: DType) bool {
    return dt == .f8e4m3fn or dt == .f8e5m2;
}

fn fastExp(k: *Builder, x: Value) Value {
    return k.exp2(x.mul(RCP_LN2));
}

fn cdivFn(x: Value, y: anytype) Value {
    return switch (@typeInfo(@TypeOf(y))) {
        .comptime_int, .comptime_float => x.add(y - 1).div(y),
        else => x.add(y).sub(1).div(y),
    };
}

fn applySoftcap(k: *Builder, s_val: Value, x: Value) Value {
    const sdiv = s_val.div(x);
    const p1 = k.exp2(sdiv);
    const p2 = k.exp2(k.negf(sdiv));
    return x.mul(p1.sub(p2)).div(p1.add(p2));
}

fn findSeqIdx(
    k: *Builder,
    query_start_len_ptr: Value,
    target_idx: Value,
    num_seqs: Value,
    block_q: i64,
    use_q_block_mode: bool,
) Value {
    const left_init = k.constant(.i32, 0);

    var w = k.openWhile(.{ left_init, num_seqs }, .{ .i32, .i32 });
    {
        const left = w.before_carried[0];
        const right = w.before_carried[1];
        w.yieldBefore(left.lt(right), .{ left, right });
    }
    {
        const left = w.after_carried[0];
        const right = w.after_carried[1];
        const mid = left.add(right).div(2);
        const val = k.load(query_start_len_ptr.addPtr(mid));
        const mid_val = if (use_q_block_mode)
            val.div(@as(i32, @intCast(block_q))).add(mid)
        else
            val;

        var i = k.openIfElse(mid_val.le(target_idx), .{ .i32, .i32 });
        {
            i.yieldThen(.{ mid.add(1), right });
        }
        {
            i.yieldElse(.{ left, mid });
        }
        w.yieldAfter(.{ i.results[0], i.results[1] });
    }

    return w.results[0].sub(1);
}

fn dequantKv(loaded: Value, scale: Value, kv_is_fp8: bool, q_dtype: DType) Value {
    if (!kv_is_fp8 or isFp8(q_dtype)) return loaded;
    return loaded.to(.f32).mul(scale).to(q_dtype);
}

/// Exclude trailing rows that would otherwise address the next query tile.
pub fn queryPositionMask(query_pos: Value, query_len: Value, row: Value, tile_rows: i64) Value {
    const within_sequence = query_pos.lt(query_len);
    if (tile_rows == row.shape().get(0)) return within_sequence;
    return within_sequence.bitAnd(row.lt(@as(i32, @intCast(tile_rows))));
}

/// Offsets of `[token, head]` entries.
pub fn tokenHeadOffsets(token: Value, head: Value, num_query_heads: i64) Value {
    return token.mul(@as(i32, @intCast(num_query_heads))).add(head);
}

/// Adds to the log2 scores `S` the bias of each key `distance` positions before its
/// query, read from the query rows' biases for distances below `extent`.
pub fn addRelBias(k: *Builder, S: Value, row_ptrs: Value, distance: Value, mask: Value, extent: i64, dtype: DType) Value {
    const shape = S.shape();
    const near = distance.ge(0).bitAnd(distance.lt(@as(i32, @intCast(extent))));
    const bias = k.loadOpts(k.broadcastTo(row_ptrs.expandDims(1), shape.constSlice()).addPtr(distance), .{
        .mask = near.bitAnd(mask),
        .other = k.zeros(shape.constSlice(), dtype),
    });
    return S.add(bias.to(.f32).mul(RCP_LN2));
}

fn kernelUnifiedAttention2d(
    k: *Builder,
    output_ptr: Value,
    query_ptr: Value,
    key_cache_ptr: Value,
    value_cache_ptr: Value,
    sink_ptr: Value,
    block_tables_ptr: Value,
    seq_lens_ptr: Value,
    alibi_slopes_ptr: Value,
    qq_bias_ptr: Value,
    rel_bias_ptr: Value,
    scale: Value,
    k_scale: Value,
    v_scale: Value,
    out_scale: Value,
    softcap: Value,
    block_table_stride: Value,
    query_stride_0: Value,
    query_stride_1: Value,
    output_stride_0: Value,
    output_stride_1: Value,
    qq_bias_stride_0: Value,
    query_start_len_ptr: Value,
    num_seqs: Value,
    config: KernelUnifiedAttention2dPtr.Config,
) void {
    const BLOCK_M: i64 = config.block_m;
    const BLOCK_Q: i64 = config.block_q;
    const BLOCK_SIZE: i64 = config.block_size;
    const TILE_SIZE: i64 = config.tile_size;
    const HEAD_SIZE: i64 = config.head_size;
    const HEAD_SIZE_PADDED: i64 = config.head_size_padded;
    const NUM_QUERIES_PER_KV: i64 = config.num_queries_per_kv;
    const NUM_QUERY_HEADS: i64 = config.num_query_heads;
    const SLIDING_WINDOW: i64 = config.sliding_window;
    const stride_k_cache_0 = k.constant(.i64, config.k_strides[0]);
    const stride_k_cache_1 = k.constant(.i64, config.k_strides[1]);
    const stride_k_cache_2 = k.constant(.i64, config.k_strides[2]);
    const stride_v_cache_0 = k.constant(.i64, config.v_strides[0]);
    const stride_v_cache_1 = k.constant(.i64, config.v_strides[1]);
    const stride_v_cache_2 = k.constant(.i64, config.v_strides[2]);

    const kv_head_idx = k.programId(.x);
    const q_block_global_idx = k.programId(.y);

    const offs_m = k.arange(0, BLOCK_M, .i32);
    const offs_d = k.arange(0, HEAD_SIZE_PADDED, .i32);
    const dim_mask: Value = if (HEAD_SIZE_PADDED != HEAD_SIZE)
        offs_d.lt(@as(i32, @intCast(HEAD_SIZE)))
    else
        k.full(&.{HEAD_SIZE_PADDED}, 1, .i1);
    const query_offset_1 = kv_head_idx.mul(@as(i32, @intCast(NUM_QUERIES_PER_KV)))
        .add(offs_m.rem(@as(i32, @intCast(NUM_QUERIES_PER_KV))));
    const query_mask_1 = query_offset_1.lt(@as(i32, @intCast(NUM_QUERY_HEADS)));

    // Give each program a disjoint capacity tile for zeroing. The attention
    // work below uses sequence-relative tiles and only stores live tokens.
    const active_tokens = k.load(query_start_len_ptr.addPtr(num_seqs));
    const first_token = q_block_global_idx.mul(@as(i32, @intCast(BLOCK_Q)));
    var clear_tail = k.openIf(first_token.add(BLOCK_Q).gt(active_tokens).bitAnd(first_token.lt(config.query_capacity)));
    {
        const token = first_token.add(offs_m.div(@as(i32, @intCast(NUM_QUERIES_PER_KV))));
        const row_mask = queryPositionMask(token, k.constant(.i32, config.query_capacity), offs_m, BLOCK_Q * NUM_QUERIES_PER_KV)
            .bitAnd(token.ge(active_tokens)).bitAnd(query_mask_1);
        const offset = token.expandDims(1).mul(output_stride_0)
            .add(query_offset_1.expandDims(1).mul(output_stride_1))
            .add(offs_d.expandDims(0));
        k.storeOpts(output_ptr.addPtr(offset), k.zeros(&.{ BLOCK_M, HEAD_SIZE_PADDED }, config.o_dtype), .{
            .mask = k.mask2d(row_mask, dim_mask, BLOCK_M, HEAD_SIZE_PADDED),
        });
        clear_tail.close();
    }

    const qk_scale = scale.mul(RCP_LN2);

    const seq_idx = findSeqIdx(k, query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, true);

    const q_start_raw = k.load(query_start_len_ptr.addPtr(seq_idx));
    const q_block_start_idx = q_start_raw.div(@as(i32, @intCast(BLOCK_Q))).add(seq_idx);

    const q_block_local_idx = q_block_global_idx.sub(q_block_start_idx);

    const cur_batch_in_all_start_index = q_start_raw;
    // Match Python's left-to-right `query_start_len_ptr + seq_idx + 1`: two `tt.addptr`s.
    const cur_batch_in_all_stop_index = k.load(query_start_len_ptr.addPtr(seq_idx).addPtr(1));
    const cur_batch_query_len = cur_batch_in_all_stop_index.sub(cur_batch_in_all_start_index);

    // Python: if q_block_local_idx * BLOCK_Q >= cur_batch_query_len: return
    const out_of_range = q_block_local_idx.mul(@as(i32, @intCast(BLOCK_Q))).ge(cur_batch_query_len);
    k.returnIf(out_of_range);

    const offs_t = k.arange(0, TILE_SIZE, .i32);

    // query_pos = q_block_local_idx * BLOCK_Q + offs_m // NUM_QUERIES_PER_KV
    const q_local_bq = q_block_local_idx.mul(@as(i32, @intCast(BLOCK_Q)));
    const query_pos = q_local_bq.add(offs_m.div(@as(i32, @intCast(NUM_QUERIES_PER_KV))));

    const query_offset_0 = cur_batch_in_all_start_index.add(query_pos);

    const qo0_2d = k.expandDims(query_offset_0, 1).mul(query_stride_0);
    const qo1_2d = k.expandDims(query_offset_1, 1).mul(query_stride_1);
    const query_offset = qo0_2d.add(qo1_2d).add(k.expandDims(offs_d, 0));

    const query_mask_0 = queryPositionMask(query_pos, cur_batch_query_len, offs_m, BLOCK_Q * NUM_QUERIES_PER_KV);

    // Q : (BLOCK_M, HEAD_SIZE_PADDED)
    const q_mask_ab = k.mask2d(query_mask_0, dim_mask, BLOCK_M, HEAD_SIZE_PADDED);
    const q_mask_c = query_mask_1.expandDims(1);
    const q_mask = q_mask_ab.bitAnd(q_mask_c);
    const q_cache_mod: ttir.CacheModifier =
        if (config.all_decode or BLOCK_M >= NUM_QUERY_HEADS) .cg else .none;
    const Q = k.loadOpts(query_ptr.addPtr(query_offset), .{
        .mask = q_mask,
        .other = k.zeros(&.{ BLOCK_M, HEAD_SIZE_PADDED }, config.q_dtype),
        .cache_modifier = q_cache_mod,
    });

    const block_table_offset = seq_idx.to(.i64).mul(block_table_stride);

    // M init — sinks or -inf. Padding rows read no sink.
    const m_init: Value = if (config.use_sinks) mb: {
        const offsets = if (config.per_token_sinks) tokenHeadOffsets(query_offset_0, query_offset_1, NUM_QUERY_HEADS) else query_offset_1;
        const loaded = k.loadOpts(sink_ptr.addPtr(offsets), .{
            .mask = query_mask_0.bitAnd(query_mask_1),
            .other = k.full(&.{BLOCK_M}, -std.math.inf(f32), config.scale_dtype),
        });
        break :mb loaded.to(.f32).mul(RCP_LN2);
    } else k.full(&.{BLOCK_M}, -std.math.inf(f32), .f32);

    const l_init = k.full(&.{BLOCK_M}, 1.0, .f32);
    const acc_init = k.zeros(&.{ BLOCK_M, HEAD_SIZE_PADDED }, .f32);

    const seq_len = k.load(seq_lens_ptr.addPtr(seq_idx));
    const context_len = seq_len.sub(cur_batch_query_len);

    const alibi_slope: Value = if (config.use_alibi_slopes)
        k.loadOpts(alibi_slopes_ptr.addPtr(query_offset_1), .{
            .mask = query_mask_1,
            .other = k.full(&.{BLOCK_M}, 0.0, config.scale_dtype),
        })
    else
        k.zeros(&.{BLOCK_M}, config.scale_dtype);

    // In the `use_qq_bias = true` branch, the tensor offset auto-splats the
    // scalar ptr via addPtr. In the else branch there is no offset, so we
    // need an explicit splatTo to give expandDims a tensor to work on.
    const qq_bias_row_ptrs: Value = if (config.use_qq_bias)
        qq_bias_ptr.addPtr(query_pos.to(.i64).mul(qq_bias_stride_0))
    else
        qq_bias_ptr.splatTo(&.{BLOCK_M});

    const rel_bias_rows: ?Value = if (config.rel_bias_extent > 0)
        rel_bias_ptr.addPtr(tokenHeadOffsets(query_offset_0, query_offset_1, NUM_QUERY_HEADS).to(.i64).mul(config.rel_bias_extent))
    else
        null;

    // In causal mode, each query block only scans keys up to the last query
    // represented in this block. In non-causal mode, scan the whole sequence
    // so draft rows can attend to all rows written for the same sequence.
    const max_seq_prefix_len = if (config.is_causal) b: {
        const max_prefix_raw = context_len.add(q_local_bq).add(@as(i32, @intCast(BLOCK_Q)));
        break :b max_prefix_raw.minimum(seq_len);
    } else seq_len;

    const num_tiles = cdivFn(max_seq_prefix_len, @as(i32, @intCast(TILE_SIZE)));

    // Sliding-window tile pruning — comptime branch.
    var tile_start: Value = k.constant(.i32, 0);
    var tile_end: Value = num_tiles;
    if (SLIDING_WINDOW > 0) {
        const qpos_lo = q_local_bq;
        if (config.is_causal) {
            const qpos_hi_raw = qpos_lo.add(@as(i32, @intCast(BLOCK_Q - 1)));
            const qpos_hi = qpos_hi_raw.minimum(cur_batch_query_len.sub(1));
            const first_allowed_key = context_len.add(qpos_lo).sub(@as(i32, @intCast(SLIDING_WINDOW - 1)));
            const last_allowed_key = context_len.add(qpos_hi);
            tile_start = first_allowed_key.div(@as(i32, @intCast(TILE_SIZE))).maximum(0);
            tile_end = last_allowed_key.div(@as(i32, @intCast(TILE_SIZE))).add(1).minimum(num_tiles);
        } else {
            const first_allowed_key = context_len.add(qpos_lo).sub(@as(i32, @intCast(SLIDING_WINDOW - 1)));
            tile_start = first_allowed_key.div(@as(i32, @intCast(TILE_SIZE))).maximum(0);
        }
    }

    const kv_cache_mod: ttir.CacheModifier =
        if (config.all_decode) .cg else .none;

    const block_tables_ptr_shifted = block_tables_ptr.addPtr(block_table_offset);

    // Iterate through tiles (loop carries M, L, acc).
    var loop = k.openFor(tile_start, tile_end, 1, .{ m_init, l_init, acc_init });
    {
        const j = loop.iv;
        const M = loop.carried[0];
        const L = loop.carried[1];
        const acc = loop.carried[2];

        const seq_offset = j.mul(@as(i32, @intCast(TILE_SIZE))).add(offs_t);

        const tile_mask: Value = seq_offset.lt(max_seq_prefix_len);

        const physical_block_idx = k.load(
            block_tables_ptr_shifted.addPtr(seq_offset.div(@as(i32, @intCast(BLOCK_SIZE)))),
        ).to(.i64);

        const v_offset = k.expandDims(physical_block_idx, 1).mul(stride_v_cache_0)
            .add(kv_head_idx.to(.i64).mul(stride_v_cache_2))
            .add(k.expandDims(offs_d, 0).mul(config.stride_v_cache_3))
            .add(k.expandDims(seq_offset.rem(@as(i32, @intCast(BLOCK_SIZE))), 1).mul(stride_v_cache_1));

        // k_offset : (HEAD_SIZE_PADDED, TILE_SIZE)
        const k_offset = k.expandDims(physical_block_idx, 0).mul(stride_k_cache_0)
            .add(kv_head_idx.to(.i64).mul(stride_k_cache_2))
            .add(k.expandDims(offs_d, 1).mul(config.stride_k_cache_3))
            .add(k.expandDims(seq_offset.rem(@as(i32, @intCast(BLOCK_SIZE))), 0).mul(stride_k_cache_1));

        // K : (HEAD_SIZE_PADDED, TILE_SIZE)
        const k_mask = k.mask2d(dim_mask, tile_mask, HEAD_SIZE_PADDED, TILE_SIZE);
        const K_load = k.loadOpts(key_cache_ptr.addPtr(k_offset), .{
            .mask = k_mask,
            .other = k.zeros(&.{ HEAD_SIZE_PADDED, TILE_SIZE }, config.kv_dtype),
            .cache_modifier = kv_cache_mod,
        });
        const K = dequantKv(K_load, k_scale, isFp8(config.kv_dtype), config.q_dtype);

        // V : (TILE_SIZE, HEAD_SIZE_PADDED)
        const v_mask = k.mask2d(tile_mask, dim_mask, TILE_SIZE, HEAD_SIZE_PADDED);
        const V_load = k.loadOpts(value_cache_ptr.addPtr(v_offset), .{
            .mask = v_mask,
            .other = k.zeros(&.{ TILE_SIZE, HEAD_SIZE_PADDED }, config.kv_dtype),
            .cache_modifier = kv_cache_mod,
        });
        const V = dequantKv(V_load, v_scale, isFp8(config.kv_dtype), config.q_dtype);

        // S : (BLOCK_M, TILE_SIZE)
        const acc_zero = k.zeros(&.{ BLOCK_M, TILE_SIZE }, .f32);
        const qk = k.dot(Q, K, acc_zero);
        var S = qk_scale.mul(qk);

        if (config.use_softcap) {
            S = applySoftcap(k, S, softcap).mul(RCP_LN2);
        }

        const ql_2d_i32 = query_pos.expandDims(1);
        const so_2d = seq_offset.expandDims(0);
        const seq_mask = if (config.is_causal) b: {
            // seq_offset[None, :] < context_len + query_pos[:, None] + 1
            const rhs = ql_2d_i32.add(context_len).add(1);
            break :b so_2d.lt(rhs);
        } else k.broadcastTo(tile_mask.expandDims(0), &.{ BLOCK_M, TILE_SIZE });

        // S = tl.where(qmask_1 & qmask_0 & seq_mask, S, -inf)
        const qm0_2d = query_mask_0.expandDims(1);
        const qm1_2d = query_mask_1.expandDims(1);
        const keep_mask = qm1_2d.bitAnd(qm0_2d).bitAnd(seq_mask);
        S = k.where(keep_mask, S, k.full(&.{ BLOCK_M, TILE_SIZE }, -std.math.inf(f32), .f32));

        if (SLIDING_WINDOW > 0) {
            const diff = ql_2d_i32.add(context_len).sub(so_2d);
            const in_win = diff.lt(@as(i32, @intCast(SLIDING_WINDOW)));
            S = k.where(in_win, S, k.full(&.{ BLOCK_M, TILE_SIZE }, -std.math.inf(f32), .f32));
        }

        if (config.use_alibi_slopes) {
            const alibi_2d = alibi_slope.expandDims(1);
            const pos_diff = seq_offset.sub(context_len).to(config.scale_dtype).expandDims(0);
            S = S.add(alibi_2d.mul(pos_diff).to(.f32).mul(RCP_LN2));
        }

        if (config.use_qq_bias) {
            const key_rel_pos = seq_offset.sub(context_len);
            const is_query_key = key_rel_pos.ge(0)
                .bitAnd(key_rel_pos.to(.i64).lt(qq_bias_stride_0));
            const qq_ptrs = qq_bias_row_ptrs.expandDims(1)
                .addPtr(key_rel_pos.to(.i64).expandDims(0));
            const qq_bias = k.loadOpts(qq_ptrs, .{
                .mask = is_query_key.expandDims(0),
                .other = k.zeros(&.{ BLOCK_M, TILE_SIZE }, config.scale_dtype),
            });
            S = S.add(qq_bias.to(.f32).mul(RCP_LN2));
        }

        if (rel_bias_rows) |row_ptrs| {
            const distance = ql_2d_i32.add(context_len).sub(so_2d);
            S = addRelBias(k, S, row_ptrs, distance, qm0_2d.bitAnd(qm1_2d), config.rel_bias_extent, config.rel_bias_dtype);
        }

        // m_j = max(M, max(S, axis=1)). Keep an empty row's maximum at -inf for later
        // tiles; use a finite shift only for the exponent arithmetic below.
        const m_j = M.maximum(k.maxOpts(S, .{ .axis = 1 }));
        const safe_m_j = k.where(m_j.gt(-std.math.inf(f32)), m_j, k.full(&.{BLOCK_M}, 0.0, .f32));

        // P = exp2(S - safe_m_j[:, None]); l_j = sum(P, axis=1); alpha = exp2(M - safe_m_j)
        const mj_2d = safe_m_j.expandDims(1);
        const P = k.exp2(S.sub(mj_2d));
        const l_j = k.sumOpts(P, .{ .axis = 1 });
        const alpha = k.exp2(M.sub(safe_m_j));

        const alpha_2d = alpha.expandDims(1);
        const acc_scaled = acc.mul(alpha_2d);
        const new_L = L.mul(alpha).add(l_j);
        const new_M = m_j;

        const P_cast = P.to(config.q_dtype);
        const new_acc = k.dot(P_cast, V, acc_scaled);

        loop.yield(.{ new_M, new_L, new_acc });
    }
    const L_final = loop.results[1];
    var acc_final = loop.results[2];

    const L_2d = k.expandDims(L_final, 1);
    const one_over_L = k.full(&.{ BLOCK_M, 1 }, 1.0, .f32).div(L_2d);
    acc_final = acc_final.mul(k.broadcastTo(one_over_L, &.{ BLOCK_M, HEAD_SIZE_PADDED }));

    if (config.use_fp8) {
        acc_final = acc_final.mul(out_scale);
        acc_final = k.clampf(
            acc_final,
            k.full(&.{ BLOCK_M, HEAD_SIZE_PADDED }, config.fp8_min, .f32),
            k.full(&.{ BLOCK_M, HEAD_SIZE_PADDED }, config.fp8_max, .f32),
        );
    }

    const oo0_2d = query_offset_0.expandDims(1).mul(output_stride_0);
    const oo1_2d = query_offset_1.expandDims(1).mul(output_stride_1);
    const output_offset = oo0_2d.add(oo1_2d).add(k.expandDims(offs_d, 0));

    const store_mask = k.mask2d(query_mask_0, dim_mask, BLOCK_M, HEAD_SIZE_PADDED)
        .bitAnd(query_mask_1.expandDims(1));
    k.storeOpts(
        output_ptr.addPtr(output_offset),
        acc_final.to(config.o_dtype),
        .{ .mask = store_mask },
    );
}

fn kernelUnifiedAttention3d(
    k: *Builder,
    segm_output_ptr: Value,
    segm_max_ptr: Value,
    segm_expsum_ptr: Value,
    query_ptr: Value,
    key_cache_ptr: Value,
    value_cache_ptr: Value,
    sink_ptr: Value,
    block_tables_ptr: Value,
    seq_lens_ptr: Value,
    alibi_slopes_ptr: Value,
    qq_bias_ptr: Value,
    rel_bias_ptr: Value,
    scale: Value,
    k_scale: Value,
    v_scale: Value,
    softcap: Value,
    block_table_stride: Value,
    query_stride_0: Value,
    query_stride_1: Value,
    qq_bias_stride_0: Value,
    query_start_len_ptr: Value,
    num_seqs: Value,
    config: KernelUnifiedAttention3dPtr.Config,
) void {
    const BLOCK_M: i64 = config.block_m;
    const BLOCK_Q: i64 = config.block_q;
    const BLOCK_SIZE: i64 = config.block_size;
    const TILE_SIZE: i64 = config.tile_size;
    const HEAD_SIZE: i64 = config.head_size;
    const HEAD_SIZE_PADDED: i64 = config.head_size_padded;
    const NUM_QUERIES_PER_KV: i64 = config.num_queries_per_kv;
    const NUM_QUERY_HEADS: i64 = config.num_query_heads;
    const NUM_SEGMENTS_PER_SEQ: i64 = config.num_segments_per_seq;
    const SLIDING_WINDOW: i64 = config.sliding_window;
    const stride_k_cache_0 = k.constant(.i64, config.k_strides[0]);
    const stride_k_cache_1 = k.constant(.i64, config.k_strides[1]);
    const stride_k_cache_2 = k.constant(.i64, config.k_strides[2]);
    const stride_v_cache_0 = k.constant(.i64, config.v_strides[0]);
    const stride_v_cache_1 = k.constant(.i64, config.v_strides[1]);
    const stride_v_cache_2 = k.constant(.i64, config.v_strides[2]);

    const q_block_global_idx = k.programId(.x);
    const kv_head_idx = k.programId(.y);
    const segm_idx = k.programId(.z);

    const qk_scale = scale.mul(RCP_LN2);

    const seq_idx = findSeqIdx(k, query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, true);

    const q_start_raw = k.load(query_start_len_ptr.addPtr(seq_idx));
    const q_block_start_idx = q_start_raw.div(@as(i32, @intCast(BLOCK_Q))).add(seq_idx);
    const q_block_local_idx = q_block_global_idx.sub(q_block_start_idx);

    const cur_batch_in_all_start_index = q_start_raw;
    // Match Python's left-to-right `query_start_len_ptr + seq_idx + 1`: two `tt.addptr`s.
    const cur_batch_in_all_stop_index = k.load(query_start_len_ptr.addPtr(seq_idx).addPtr(1));
    const cur_batch_query_len = cur_batch_in_all_stop_index.sub(cur_batch_in_all_start_index);

    const q_out_of_range = q_block_local_idx.mul(@as(i32, @intCast(BLOCK_Q))).ge(cur_batch_query_len);
    k.returnIf(q_out_of_range);

    const seq_len = k.load(seq_lens_ptr.addPtr(seq_idx));
    const tiles_per_segment = cdivFn(seq_len, @as(i32, @intCast(NUM_SEGMENTS_PER_SEQ * TILE_SIZE)));

    const segm_lo = segm_idx.mul(tiles_per_segment).mul(@as(i32, @intCast(TILE_SIZE)));
    const segm_out_of_range = segm_lo.ge(seq_len);
    k.returnIf(segm_out_of_range);

    const offs_m = k.arange(0, BLOCK_M, .i32);
    const offs_d = k.arange(0, HEAD_SIZE_PADDED, .i32);
    const offs_t = k.arange(0, TILE_SIZE, .i32);

    const q_local_bq = q_block_local_idx.mul(@as(i32, @intCast(BLOCK_Q)));
    const query_pos = q_local_bq.add(offs_m.div(@as(i32, @intCast(NUM_QUERIES_PER_KV))));

    const query_offset_0 = cur_batch_in_all_start_index.add(query_pos);
    const query_offset_1 = kv_head_idx.mul(@as(i32, @intCast(NUM_QUERIES_PER_KV)))
        .add(offs_m.rem(@as(i32, @intCast(NUM_QUERIES_PER_KV))));

    // query_offset = qo_0[:, None]*qstride_0 + qo_1[:, None]*qstride_1 + offs_d[None, :]
    // Inline `expandDims(offs_d, 0)` *inside* the chain so it's emitted after
    // the qo0+qo1 addi
    const qo0_2d = k.expandDims(query_offset_0, 1).mul(query_stride_0);
    const qo1_2d = k.expandDims(query_offset_1, 1).mul(query_stride_1);
    const query_offset = qo0_2d.add(qo1_2d).add(k.expandDims(offs_d, 0));

    const dim_mask: Value = if (HEAD_SIZE_PADDED != HEAD_SIZE)
        offs_d.lt(@as(i32, @intCast(HEAD_SIZE)))
    else
        k.full(&.{HEAD_SIZE_PADDED}, 1, .i1);
    const query_mask_0 = queryPositionMask(query_pos, cur_batch_query_len, offs_m, BLOCK_Q * NUM_QUERIES_PER_KV);
    const query_mask_1 = query_offset_1.lt(@as(i32, @intCast(NUM_QUERY_HEADS)));

    const q_mask_pre = k.expandDims(query_mask_0, 1).bitAnd(k.expandDims(query_mask_1, 1));
    const q_mask_partial: Value = if (HEAD_SIZE_PADDED != HEAD_SIZE)
        q_mask_pre.bitAnd(k.expandDims(dim_mask, 0))
    else
        q_mask_pre;
    const q_ptrs = query_ptr.addPtr(query_offset);
    const Q = k.loadOpts(q_ptrs, .{
        .mask = k.broadcastTo(q_mask_partial, &.{ BLOCK_M, HEAD_SIZE_PADDED }),
        .other = k.zeros(&.{ BLOCK_M, HEAD_SIZE_PADDED }, config.q_dtype),
    });

    const block_table_offset = seq_idx.to(.i64).mul(block_table_stride);

    // M init: USE_SINKS + segm_idx==0 → loaded sinks; else -inf. Padding rows read no sink.
    const segm_is_zero = segm_idx.eq(0);
    const m_init: Value = if (config.use_sinks) mb: {
        var mi = k.openIfElse(segm_is_zero, .{k.tensorTy(&.{BLOCK_M}, .f32)});
        {
            const offsets = if (config.per_token_sinks) tokenHeadOffsets(query_offset_0, query_offset_1, NUM_QUERY_HEADS) else query_offset_1;
            const loaded = k.loadOpts(sink_ptr.addPtr(offsets), .{
                .mask = query_mask_0.bitAnd(query_mask_1),
                .other = k.full(&.{BLOCK_M}, -std.math.inf(f32), config.scale_dtype),
            });
            mi.yieldThen(.{loaded.to(.f32).mul(RCP_LN2)});
        }
        {
            mi.yieldElse(.{k.full(&.{BLOCK_M}, -std.math.inf(f32), .f32)});
        }
        break :mb mi.results[0];
    } else k.full(&.{BLOCK_M}, -std.math.inf(f32), .f32);

    const l_init = k.full(&.{BLOCK_M}, 1.0, .f32);
    const acc_init = k.zeros(&.{ BLOCK_M, HEAD_SIZE_PADDED }, .f32);

    const context_len = seq_len.sub(cur_batch_query_len);

    const alibi_slope: Value = if (config.use_alibi_slopes)
        k.loadOpts(alibi_slopes_ptr.addPtr(query_offset_1), .{
            .mask = query_mask_1,
            .other = k.full(&.{BLOCK_M}, 0.0, config.scale_dtype),
        })
    else
        k.zeros(&.{BLOCK_M}, config.scale_dtype);

    // See 2d-body note on qq_bias_row_ptrs: else branch needs an explicit splatTo
    // (no sibling offset to auto-broadcast against).
    const qq_bias_row_ptrs: Value = if (config.use_qq_bias)
        qq_bias_ptr.addPtr(query_pos.to(.i64).mul(qq_bias_stride_0))
    else
        qq_bias_ptr.splatTo(&.{BLOCK_M});

    const rel_bias_rows: ?Value = if (config.rel_bias_extent > 0)
        rel_bias_ptr.addPtr(tokenHeadOffsets(query_offset_0, query_offset_1, NUM_QUERY_HEADS).to(.i64).mul(config.rel_bias_extent))
    else
        null;

    const max_seq_prefix_len = if (config.is_causal) b: {
        const max_prefix_raw = context_len.add(q_local_bq).add(@as(i32, @intCast(BLOCK_Q)));
        break :b max_prefix_raw.minimum(seq_len);
    } else seq_len;
    const num_tiles = cdivFn(max_seq_prefix_len, @as(i32, @intCast(TILE_SIZE)));

    var segm_tile_lo = segm_idx.mul(tiles_per_segment);
    var segm_tile_hi = segm_idx.add(1).mul(tiles_per_segment).minimum(num_tiles);
    if (SLIDING_WINDOW > 0) {
        // Sliding window: only the window's tiles hold visible keys, so they are the ones
        // split, over the segments reduceSegments reads for this sequence length. A segment
        // left without tiles runs no iteration, and its -inf max (or the sink, in segment 0)
        // gives it no weight there.
        const first_allowed_key = context_len.add(q_local_bq).sub(@as(i32, @intCast(SLIDING_WINDOW - 1)));
        const first_tile = first_allowed_key.div(@as(i32, @intCast(TILE_SIZE))).maximum(0);
        const read_segments = cdivFn(seq_len, tiles_per_segment.mul(@as(i32, @intCast(TILE_SIZE))));
        const window_tiles_per_segment = cdivFn(num_tiles.sub(first_tile), read_segments);
        segm_tile_lo = first_tile.add(segm_idx.mul(window_tiles_per_segment));
        segm_tile_hi = first_tile.add(segm_idx.add(1).mul(window_tiles_per_segment)).minimum(num_tiles);
    }

    const kv_cache_mod: ttir.CacheModifier =
        if (config.all_decode) .cg else .none;

    var loop = k.openFor(segm_tile_lo, segm_tile_hi, 1, .{ m_init, l_init, acc_init });
    {
        const j = loop.iv;
        const M = loop.carried[0];
        const L = loop.carried[1];
        const acc = loop.carried[2];

        const seq_offset = j.mul(@as(i32, @intCast(TILE_SIZE))).add(offs_t);
        const tile_mask: Value = seq_offset.lt(max_seq_prefix_len);

        const physical_block_idx = k.load(
            block_tables_ptr.addPtr(block_table_offset).addPtr(seq_offset.div(@as(i32, @intCast(BLOCK_SIZE)))),
        ).to(.i64);
        const v_offset = k.expandDims(physical_block_idx, 1).mul(stride_v_cache_0)
            .add(kv_head_idx.to(.i64).mul(stride_v_cache_2))
            .add(k.expandDims(offs_d, 0).mul(config.stride_v_cache_3))
            .add(k.expandDims(seq_offset.rem(@as(i32, @intCast(BLOCK_SIZE))), 1).mul(stride_v_cache_1));

        const k_offset = k.expandDims(physical_block_idx, 0).mul(stride_k_cache_0)
            .add(kv_head_idx.to(.i64).mul(stride_k_cache_2))
            .add(k.expandDims(offs_d, 1).mul(config.stride_k_cache_3))
            .add(k.expandDims(seq_offset.rem(@as(i32, @intCast(BLOCK_SIZE))), 0).mul(stride_k_cache_1));

        const k_mask_partial: Value = if (HEAD_SIZE_PADDED != HEAD_SIZE)
            k.expandDims(dim_mask, 1).bitAnd(k.expandDims(tile_mask, 0))
        else
            k.expandDims(tile_mask, 0);
        const K_load = k.loadOpts(key_cache_ptr.addPtr(k_offset), .{
            .mask = k.broadcastTo(k_mask_partial, &.{ HEAD_SIZE_PADDED, TILE_SIZE }),
            .other = k.zeros(&.{ HEAD_SIZE_PADDED, TILE_SIZE }, config.kv_dtype),
            .cache_modifier = kv_cache_mod,
        });
        const K = dequantKv(K_load, k_scale, isFp8(config.kv_dtype), config.q_dtype);

        const v_mask_partial: Value = if (HEAD_SIZE_PADDED != HEAD_SIZE)
            k.expandDims(tile_mask, 1).bitAnd(k.expandDims(dim_mask, 0))
        else
            k.expandDims(tile_mask, 1);
        const V_load = k.loadOpts(value_cache_ptr.addPtr(v_offset), .{
            .mask = k.broadcastTo(v_mask_partial, &.{ TILE_SIZE, HEAD_SIZE_PADDED }),
            .other = k.zeros(&.{ TILE_SIZE, HEAD_SIZE_PADDED }, config.kv_dtype),
            .cache_modifier = kv_cache_mod,
        });
        const V = dequantKv(V_load, v_scale, isFp8(config.kv_dtype), config.q_dtype);

        const ql_2d_i32 = query_pos.expandDims(1);
        const so_2d = seq_offset.expandDims(0);
        const seq_mask = if (config.is_causal) b: {
            // seq_offset[None, :] < context_len + query_pos[:, None] + 1
            const rhs = context_len.add(ql_2d_i32).add(1);
            break :b so_2d.lt(rhs);
        } else k.broadcastTo(tile_mask.expandDims(0), &.{ BLOCK_M, TILE_SIZE });

        const acc_zero = k.zeros(&.{ BLOCK_M, TILE_SIZE }, .f32);
        const qk = k.dot(Q, K, acc_zero);
        var S = qk_scale.mul(qk);

        if (config.use_softcap) {
            S = applySoftcap(k, S, softcap).mul(RCP_LN2);
        }

        const qm0_2d = query_mask_0.expandDims(1);
        const qm1_2d = query_mask_1.expandDims(1);
        const keep_mask = qm1_2d.bitAnd(qm0_2d).bitAnd(seq_mask);
        S = k.where(keep_mask, S, k.full(&.{ BLOCK_M, TILE_SIZE }, -std.math.inf(f32), .f32));

        if (SLIDING_WINDOW > 0) {
            const diff = ql_2d_i32.add(context_len).sub(so_2d);
            const in_win = diff.lt(@as(i32, @intCast(SLIDING_WINDOW)));
            S = k.where(in_win, S, k.full(&.{ BLOCK_M, TILE_SIZE }, -std.math.inf(f32), .f32));
        }

        if (config.use_alibi_slopes) {
            const alibi_2d = alibi_slope.expandDims(1);
            const pos_diff = seq_offset.sub(context_len).to(config.scale_dtype).expandDims(0);
            S = S.add(alibi_2d.mul(pos_diff).to(.f32).mul(RCP_LN2));
        }

        if (config.use_qq_bias) {
            const key_rel_pos = seq_offset.sub(context_len);
            const is_query_key = key_rel_pos.ge(0)
                .bitAnd(key_rel_pos.to(.i64).lt(qq_bias_stride_0));
            const qq_ptrs = qq_bias_row_ptrs.expandDims(1)
                .addPtr(key_rel_pos.to(.i64).expandDims(0));
            const qq_bias = k.loadOpts(qq_ptrs, .{
                .mask = is_query_key.expandDims(0),
                .other = k.zeros(&.{ BLOCK_M, TILE_SIZE }, config.scale_dtype),
            });
            S = S.add(qq_bias.to(.f32).mul(RCP_LN2));
        }

        if (rel_bias_rows) |row_ptrs| {
            const distance = ql_2d_i32.add(context_len).sub(so_2d);
            S = addRelBias(k, S, row_ptrs, distance, qm0_2d.bitAnd(qm1_2d), config.rel_bias_extent, config.rel_bias_dtype);
        }

        // Keep an empty row's maximum at -inf for later tiles; use a finite shift only for
        // the exponent arithmetic below.
        const m_j = M.maximum(k.maxOpts(S, .{ .axis = 1 }));
        const safe_m_j = k.where(m_j.gt(-std.math.inf(f32)), m_j, k.full(&.{BLOCK_M}, 0.0, .f32));

        const mj_2d = safe_m_j.expandDims(1);
        const P = k.exp2(S.sub(mj_2d));
        const l_j = k.sumOpts(P, .{ .axis = 1 });
        const alpha = k.exp2(M.sub(safe_m_j));

        const alpha_2d = alpha.expandDims(1);
        const acc_scaled = acc.mul(alpha_2d);
        const new_L = L.mul(alpha).add(l_j);

        const P_cast = P.to(config.q_dtype);
        const new_acc = k.dot(P_cast, V, acc_scaled);

        loop.yield(.{ m_j, new_L, new_acc });
    }
    const M_final = loop.results[0];
    const L_final = loop.results[1];
    const acc_final = loop.results[2];

    // segm_output_offset = qo_0[:, None].to(i64) * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
    //                    + qo_1[:, None] * (NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED)
    //                    + segm_idx * HEAD_SIZE_PADDED + offs_d[None, :]
    const segm_out_head_stride_i32: i32 = @intCast(NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED);
    const segm_out_token_stride_i64: i64 = NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED;

    // Inline `segm_idx * HEAD_SIZE_PADDED` and `offs_d[None, :]` inside the chain
    // so each term's ops emit in source order
    const oo0_2d = k.expandDims(query_offset_0, 1).to(.i64).mul(segm_out_token_stride_i64);
    const oo1_2d = k.expandDims(query_offset_1, 1).mul(segm_out_head_stride_i32);
    const segm_output_offset = oo0_2d.add(oo1_2d)
        .add(segm_idx.mul(@as(i32, @intCast(HEAD_SIZE_PADDED))))
        .add(k.expandDims(offs_d, 0));

    const store_mask_2d = k.mask2d(query_mask_0, dim_mask, BLOCK_M, HEAD_SIZE_PADDED)
        .bitAnd(query_mask_1.expandDims(1));
    k.storeOpts(
        segm_output_ptr.addPtr(segm_output_offset),
        acc_final,
        .{ .mask = store_mask_2d },
    );

    // segm_offset = qo_0.to(i64) * (NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ)
    //             + qo_1 * NUM_SEGMENTS_PER_SEQ + segm_idx
    const segm_head_stride_i32: i32 = @intCast(NUM_SEGMENTS_PER_SEQ);
    const segm_token_stride_i64: i64 = NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ;
    const segm_offset = query_offset_0.to(.i64).mul(segm_token_stride_i64)
        .add(query_offset_1.mul(segm_head_stride_i32))
        .add(segm_idx);
    const store_mask_1d = query_mask_0.bitAnd(query_mask_1);
    k.storeOpts(segm_max_ptr.addPtr(segm_offset), M_final, .{ .mask = store_mask_1d });
    k.storeOpts(segm_expsum_ptr.addPtr(segm_offset), L_final, .{ .mask = store_mask_1d });
}

fn reduceSegments(
    k: *Builder,
    output_ptr: Value,
    segm_output_ptr: Value,
    segm_max_ptr: Value,
    segm_expsum_ptr: Value,
    seq_lens_ptr: Value,
    num_seqs: Value,
    out_scale_inv: Value,
    output_stride_0: Value,
    output_stride_1: Value,
    block_table_stride: Value,
    query_start_len_ptr: Value,
    config: ReduceSegmentsPtr.Config,
) void {
    _ = block_table_stride;

    const TILE_SIZE: i64 = config.tile_size;
    const HEAD_SIZE: i64 = config.head_size;
    const HEAD_SIZE_PADDED: i64 = config.head_size_padded;
    const NUM_QUERY_HEADS: i64 = config.num_query_heads;
    const NUM_SEGMENTS_PER_SEQ: i64 = config.num_segments_per_seq;
    const BLOCK_Q: i64 = config.block_q;

    const query_token_idx = k.programId(.x);
    const query_head_idx = k.programId(.y);

    const offs_d = k.arange(0, HEAD_SIZE_PADDED, .i32);
    const dim_mask: Value = if (HEAD_SIZE_PADDED != HEAD_SIZE)
        offs_d.lt(@as(i32, @intCast(HEAD_SIZE)))
    else
        k.full(&.{HEAD_SIZE_PADDED}, 1, .i1);
    const output_offset = query_token_idx.to(.i64).mul(output_stride_0)
        .add(query_head_idx.to(.i64).mul(output_stride_1))
        .add(offs_d.to(.i64));

    // The launch covers the padded query capacity, but the attention pass only
    // writes scratch for active tokens. Zero the tail before looking up a
    // sequence or dividing by its segment size (zero for inactive sequences).
    const active_tokens = k.load(query_start_len_ptr.addPtr(num_seqs));
    const inactive = query_token_idx.ge(active_tokens);
    k.storeOpts(output_ptr.addPtr(output_offset), k.zeros(&.{HEAD_SIZE_PADDED}, config.o_dtype), .{
        .mask = dim_mask.bitAnd(inactive),
    });
    k.returnIf(inactive);

    const seq_idx = findSeqIdx(k, query_start_len_ptr, query_token_idx, num_seqs, BLOCK_Q, false);

    const seq_len = k.load(seq_lens_ptr.addPtr(seq_idx));
    const tiles_per_segment = cdivFn(seq_len, @as(i32, @intCast(NUM_SEGMENTS_PER_SEQ * TILE_SIZE)));
    const act_num_segments = cdivFn(seq_len, tiles_per_segment.mul(@as(i32, @intCast(TILE_SIZE))));

    const seg_range = k.arange(0, NUM_SEGMENTS_PER_SEQ, .i32);
    const segm_mask = seg_range.lt(act_num_segments);

    // segm_offset = query_token_idx*NQH*NSPS + query_head_idx*NSPS + arange(NSPS)
    const tok_stride: i64 = NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ;
    const head_stride: i32 = @intCast(NUM_SEGMENTS_PER_SEQ);
    const segm_offset = query_token_idx.to(.i64).mul(tok_stride)
        .add(query_head_idx.mul(head_stride).to(.i64))
        .add(seg_range.to(.i64));

    const segm_max_loaded = k.loadOpts(segm_max_ptr.addPtr(segm_offset), .{
        .mask = segm_mask,
        .other = k.full(&.{NUM_SEGMENTS_PER_SEQ}, -std.math.inf(f32), .f32),
    });
    const segm_expsum = k.loadOpts(segm_expsum_ptr.addPtr(segm_offset), .{
        .mask = segm_mask,
        .other = k.zeros(&.{NUM_SEGMENTS_PER_SEQ}, .f32),
    });
    // Empty segments must not set the maximum. Unvisited segments retain the M=-inf, L=1
    // initial state; segments that saw only masked keys end with M=-inf, L=0.
    const valid_segment = segm_mask
        .bitAnd(segm_expsum.gt(0.0))
        .bitAnd(segm_max_loaded.gt(-std.math.inf(f32)));
    const segm_max = k.where(valid_segment, segm_max_loaded, k.full(&.{NUM_SEGMENTS_PER_SEQ}, -std.math.inf(f32), .f32));
    const max_of_valid = k.max(segm_max);
    const overall_max = k.where(max_of_valid.gt(-std.math.inf(f32)), max_of_valid, k.constant(.f32, 0.0));

    const segment_scale = k.where(valid_segment, k.exp2(segm_max.sub(overall_max)), k.zeros(&.{NUM_SEGMENTS_PER_SEQ}, .f32));
    const overall_expsum = k.sum(segm_expsum.mul(segment_scale));

    // segm_output_offset : (NSPS, HSP)
    const out_tok_stride: i64 = NUM_QUERY_HEADS * NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED;
    const out_head_stride: i32 = @intCast(NUM_SEGMENTS_PER_SEQ * HEAD_SIZE_PADDED);
    const head_size_padded_i32: i32 = @intCast(HEAD_SIZE_PADDED);
    const base = query_token_idx.to(.i64).mul(out_tok_stride)
        .add(query_head_idx.mul(out_head_stride).to(.i64));
    const seg_off_2d = b: {
        const seg_col_i32 = k.expandDims(seg_range, 1); // (NSPS, 1) i32
        const seg_col_scaled = seg_col_i32.mul(head_size_padded_i32); // (NSPS, 1) i32
        break :b seg_col_scaled.to(.i64); // extsi → (NSPS, 1) i64
    };
    const dim_off_2d = b: {
        const dim_row_i32 = k.expandDims(offs_d, 0); // (1, HSP) i32
        break :b dim_row_i32.to(.i64); // extsi → (1, HSP) i64
    };
    const seg_offset_2d_full = k.broadcastTo(base.add(seg_off_2d), &.{ NUM_SEGMENTS_PER_SEQ, HEAD_SIZE_PADDED });
    const dim_offset_2d_full = k.broadcastTo(dim_off_2d, &.{ NUM_SEGMENTS_PER_SEQ, HEAD_SIZE_PADDED });
    const segm_output_offset = seg_offset_2d_full.add(dim_offset_2d_full);

    var segm_output = k.loadOpts(
        segm_output_ptr.addPtr(segm_output_offset),
        .{
            .mask = k.mask2d(segm_mask, dim_mask, NUM_SEGMENTS_PER_SEQ, HEAD_SIZE_PADDED),
            .other = k.zeros(&.{ NUM_SEGMENTS_PER_SEQ, HEAD_SIZE_PADDED }, .f32),
        },
    );
    segm_output = segm_output.mul(segment_scale.expandDims(1));
    const acc_sum = k.sumOpts(segm_output, .{ .axis = 0 });

    var acc = k.where(
        overall_expsum.eq(0.0),
        k.full(&.{HEAD_SIZE_PADDED}, 0.0, .f32),
        acc_sum.div(overall_expsum),
    );

    if (config.use_fp8) {
        acc = acc.mul(out_scale_inv);
        acc = k.clampf(
            acc,
            k.full(&.{HEAD_SIZE_PADDED}, config.fp8_min, .f32),
            k.full(&.{HEAD_SIZE_PADDED}, config.fp8_max, .f32),
        );
    }

    k.storeOpts(
        output_ptr.addPtr(output_offset),
        acc.to(config.o_dtype),
        .{ .mask = dim_mask },
    );
}

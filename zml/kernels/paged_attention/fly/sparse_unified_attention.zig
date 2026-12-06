//! FlyDSL Sparse Paged Attention (`fly_sparse_attention_2d`, `fly_sparse_attention_3d`,
//! `fly_sparse_attention_reduce`) optimized for RDNA4 (`gfx1201`, wave32) while keeping
//! CDNA (`wave64`) compatibility.
//!
//! RDNA4 WMMA Architecture (`hkv=1, hg<=16, hd∈{128,256}` on `gfx1201` wave32):
//!   - 4 wave32s (`128` threads) splitting `hd` (`hd/4` dims/wave = `2` or `4` WMMA tiles/wave).
//!   - Zero `K_lds` & zero `V_lds`: `K` and `V` stream via single-block batched `global_load_b128`
//!     straight into registers; `V` transposes in-register via 12 wave32 shuffles (`transpose16x16Bf16Wave32`).
//!   - Double-buffered `s_lds` (`4.6–9.2 KB` total LDS) needs only 1 `s_barrier` per non-empty tile
//!     and 0 barriers on empty tiles; single-tile 3D decode segments short-circuit empty segments before Q.
//!   - `SparseReducePtr` uses 64-CU single-load LDS-cached 8-wave reduction (2 barriers total).
const std = @import("std");

const zml = @import("zml/core");
const fly = zml.kernel.fly;
const Builder = fly.Builder;
const DType = fly.DType;
const Value = fly.Value;

const RCP_LN2: f64 = 1.4426950408889634;

pub const SparseSegments = struct {
    tiles_per_segment: i64,
    span: i64,
    launched: i64,

    pub fn init(count: i64, capacity: i64, tile: i64) SparseSegments {
        std.debug.assert(count > 0 and capacity > 0 and tile > 0);
        const tiles = std.math.divCeil(i64, count, capacity * tile) catch unreachable;
        return .{
            .tiles_per_segment = tiles,
            .span = tiles * tile,
            .launched = std.math.divCeil(i64, count, tiles * tile) catch unreachable,
        };
    }
};

pub const SparseAttentionConfig = struct {
    dtype: DType,
    num_seqs: i32,
    num_query_heads: i64,
    num_queries_per_kv: i64,
    head_size: i64,
    head_size_padded: i64,
    block_size: i64,
    tile_size: i64 = 16,
    indices_count: i64,
    num_segments: i64 = 1,
    decode_sequence_grid: bool = false,
    use_sinks: bool = false,
    scale: f32,
    block_table_stride: i64,
    query_strides: [3]i64,
    key_strides: [4]i64,
    value_strides: [4]i64,
    indices_strides: [2]i64,
    waves_per_cta: i64 = 8,
    wave_size: i32 = 32,
    use_fdot2: bool = true,
    use_wmma_rdna4: bool = true,
};

fn loadVec(b: *Builder, ptr: Value, offset: Value, dtype: DType, comptime count: i64) Value {
    const atom = b.copyAtom(.{ .universal = @intCast(count * @as(i64, dtype.bitWidth())) }, dtype);
    return b.copyAtomLoad(atom, ptr.addOffset(offset).view(fly.L(count, 1)));
}

fn storeVec(b: *Builder, ptr: Value, offset: Value, vec: Value, dtype: DType, comptime count: i64) void {
    const atom = b.copyAtom(.{ .universal = @intCast(count * @as(i64, dtype.bitWidth())) }, dtype);
    b.copyAtomStore(atom, vec, ptr.addOffset(offset).view(fly.L(count, 1)));
}

fn waveSum(v: Value, wave_size: i32) Value {
    return switch (wave_size) {
        32 => v.waveReduce(.add, 32),
        64 => v.waveReduce(.add, 64),
        else => unreachable,
    };
}

fn dotBf16Vec(b: *Builder, q: Value, k: Value, comptime V: i64, use_fdot2: bool) Value {
    comptime std.debug.assert(V == 2 or V == 4 or V == 8);
    var a0 = b.constant(.f32, 0.0);
    var a1 = b.constant(.f32, 0.0);
    inline for (0..@divExact(V, 2)) |pair| {
        const idx0: i64 = @intCast(pair * 2);
        const idx1: i64 = idx0 + 1;
        const qp = q.shuffleVector(q, &.{ idx0, idx1 });
        const kp = k.shuffleVector(k, &.{ idx0, idx1 });
        if ((pair & 1) == 0) {
            a0 = b.dot2Bf16Compat(qp, kp, a0, use_fdot2);
        } else {
            a1 = b.dot2Bf16Compat(qp, kp, a1, use_fdot2);
        }
    }
    return a0.add(a1);
}

fn transpose16x16Bf16Wave32(b: *Builder, v_in: Value, lane: Value) Value {
    const u_vec = v_in.bitCast(.i32); // vector<4 x i32>
    var u: [4]Value = undefined;
    inline for (0..4) |p| u[p] = u_vec.extract(@intCast(p));

    const mask_lo = b.constant(.i32, 0xFFFF);
    const lane_i32 = lane.to(.i32);
    const r0_eq0 = lane_i32.bitAnd(1).eq(0);
    const r1_eq0 = lane_i32.bitAnd(2).eq(0);
    const r2_eq0 = lane_i32.bitAnd(4).eq(0);
    const need_swap_h_r3 = lane_i32.shrU(4).bitXor(lane_i32.shrU(3)).bitAnd(1).ne(0);

    // Stage 1: swap r0 <-> bf16 halfword bit (xor 1).
    inline for (0..4) |p| {
        const peer = u[p].shuffleXor(1, 32);
        const lo_pair = u[p].bitAnd(mask_lo).bitOr(peer.bitAnd(mask_lo).shl(16));
        const hi_pair = peer.shrU(16).bitOr(u[p].shrU(16).shl(16));
        u[p] = r0_eq0.select(lo_pair, hi_pair);
    }

    // Stage 2: swap r1 <-> p0 (xor 2) -> only 2 shuffles.
    inline for (0..2) |p1| {
        const a = u[2 * p1 + 0];
        const c = u[2 * p1 + 1];
        const recv = r1_eq0.select(c, a).shuffleXor(2, 32);
        u[2 * p1 + 0] = r1_eq0.select(a, recv);
        u[2 * p1 + 1] = r1_eq0.select(recv, c);
    }

    // Stage 3: swap r2 <-> p1 (xor 4) -> only 2 shuffles.
    inline for (0..2) |q0| {
        const a = u[q0];
        const c = u[2 + q0];
        const recv = r2_eq0.select(c, a).shuffleXor(4, 32);
        u[q0] = r2_eq0.select(a, recv);
        u[2 + q0] = r2_eq0.select(recv, c);
    }

    // Stage 4: swap r3 <-> half (xor 24) for lanes where half != r3.
    var out_i32 = b.constant(.i32, 0).splat(4);
    inline for (0..4) |q| {
        const peer = u[q].shuffleXor(24, 32);
        out_i32 = out_i32.insert(@intCast(q), need_swap_h_r3.select(peer, u[q]));
    }
    return out_i32.bitCast(.bf16);
}

fn findSeqIdx(b: *Builder, query_start_len: Value, target_idx: Value, num_seqs: i32) Value {
    var w = b.openWhile(.{ b.constant(.i64, 0), b.constant(.i64, num_seqs) }, .{ .i64, .i64 });
    {
        w.yieldBefore(w.before_carried[0].lt(w.before_carried[1]), .{ w.before_carried[0], w.before_carried[1] });
    }
    {
        const left = w.after_carried[0];
        const right = w.after_carried[1];
        const mid = left.add(right).divUnsigned(2);
        const val = query_start_len.at(mid).to(.i64);
        var branch = b.openIfElse(val.le(target_idx), .{ left, right });
        {
            branch.yieldThen(.{ mid.add(1), right });
        }
        {
            branch.yieldElse(.{ left, mid });
        }
        w.yieldAfter(.{ branch.results[0], branch.results[1] });
    }
    return w.results[0].sub(1);
}

pub const KernelSparseAttention2dPtr = KernelSparseAttentionPtr(false);
pub const KernelSparseAttention3dPtr = KernelSparseAttentionPtr(true);

fn KernelSparseAttentionPtr(comptime split_k: bool) type {
    return struct {
        pub const Config = SparseAttentionConfig;
        pub const Kernel = fly.Kernel(Config, .{
            .name = if (split_k) "fly_sparse_attention_3d" else "fly_sparse_attention_2d",
            .inputs = &.{
                "query_ptr",        "key_ptr",      "value_ptr",           "indices_ptr",
                "block_tables_ptr", "seq_lens_ptr", "query_start_len_ptr", "sink_ptr",
            },
            .outputs = if (split_k) &.{ "output", "segm_max", "segm_expsum" } else &.{"output"},
            .run = run,
        });

        fn run(b: *Builder, cfg: Config) fly.FinishError!void {
            std.debug.assert(split_k or cfg.num_segments == 1);
            std.debug.assert(cfg.tile_size == 16 or cfg.tile_size == 32);
            const wave_sz: i64 = cfg.wave_size;
            const threads: i64 = cfg.waves_per_cta * wave_sz;
            const partition = SparseSegments.init(cfg.indices_count, cfg.num_segments, cfg.tile_size);

            // Keep IEEE inf handling intact for online softmax (-inf sentinels).
            const a = Kernel.args(b);

            const program = b.blockId(.x).to(.i64);
            const kv_head = if (cfg.num_query_heads == cfg.num_queries_per_kv) b.constant(.i64, 0) else b.blockId(.y).to(.i64);
            const slot = if (split_k) b.blockId(.z).to(.i64) else b.constant(.i64, 0);
            const segment = if (split_k) slot.eq(0).select(b.constant(.i64, partition.launched - 1), slot.sub(1)) else slot;
            const segment_start = segment.mul(partition.span);

            const active_cond = if (!cfg.decode_sequence_grid)
                program.lt(a.query_start_len_ptr.at(cfg.num_seqs).to(.i64))
            else
                b.constant(.i1, 1);

            var active = b.openIf(active_cond);
            {
                const seq = if (cfg.decode_sequence_grid) program else findSeqIdx(b, a.query_start_len_ptr, program, cfg.num_seqs);
                const seq_len = a.seq_lens_ptr.at(seq).to(.i64);
                const query_start = a.query_start_len_ptr.at(seq).to(.i64);
                const query_end = a.query_start_len_ptr.at(seq.add(1)).to(.i64);
                const query = if (cfg.decode_sequence_grid) query_start else program;

                const live_seq = if (cfg.decode_sequence_grid) query_start.lt(query_end) else b.constant(.i1, 1);
                var live = b.openIf(live_seq);
                {
                    const is_wmma_rdna4 = cfg.use_wmma_rdna4 and cfg.wave_size == 32 and cfg.waves_per_cta == 4 and
                        (cfg.tile_size == 16 or cfg.tile_size == 32) and cfg.dtype == .bf16 and
                        cfg.num_queries_per_kv <= 16 and
                        (cfg.head_size == 128 or cfg.head_size == 256) and
                        cfg.query_strides[2] == 1 and cfg.key_strides[3] == 1 and cfg.value_strides[3] == 1;

                    const is_fast_bf16 = cfg.dtype == .bf16 and
                        cfg.query_strides[2] == 1 and cfg.key_strides[3] == 1 and cfg.value_strides[3] == 1 and
                        @rem(cfg.head_size, wave_sz * 2) == 0 and
                        (@divTrunc(cfg.head_size, wave_sz) == 2 or @divTrunc(cfg.head_size, wave_sz) == 4 or @divTrunc(cfg.head_size, wave_sz) == 8);

                    if (is_wmma_rdna4) {
                        runWmmaRdna4(b, cfg, a, query, seq, seq_len, kv_head, segment, segment_start, partition);
                    } else if (is_fast_bf16) {
                        runFastBf16(b, cfg, a, query, seq, seq_len, kv_head, segment, segment_start, partition, threads);
                    } else {
                        runGeneric(b, cfg, a, query, seq, seq_len, kv_head, segment, segment_start, partition, threads);
                    }
                    live.close();
                }
                active.close();
            }
        }

        /// Zero-KV-LDS RDNA4 (`gfx120x.wmma<16x16x16, (bf16, bf16) -> f32>`) sparse
        /// attention for `TILE_K ∈ {16, 32}`, `4` wave32s (`128` threads), `HG <= 16`,
        /// `HD ∈ {128, 256}`:
        ///   - Zero `K_lds` & zero `V_lds`: `K` streams via `global_load_b128` directly
        ///     into WMMA B-fragments; `V` streams via `global_load_b128` overlapped with
        ///     the score barrier + softmax, then transposes 100% in registers via 12
        ///     wave32 shuffles (`transpose16x16Bf16Wave32`).
        ///   - Double-buffered `s_lds` (`2.5–9.2 KB` total LDS -> max RDNA4 occupancy!)
        ///     needs only ONE `s_barrier` per non-empty tile and ZERO barriers on empty
        ///     tiles.
        ///   - Single-tile decode segments (`tiles_per_segment == 1`) short-circuit empty
        ///     segments before touching `Q` or `KV`.
        fn runWmmaRdna4(
            b: *Builder,
            cfg: Config,
            a: anytype,
            query: Value,
            seq: Value,
            seq_len: Value,
            kv_head: Value,
            segment: Value,
            segment_start: Value,
            partition: SparseSegments,
        ) void {
            const tid = b.threadId(.x).to(.i64);
            const wave_id = tid.divUnsigned(32); // 0..3
            const lane = tid.remUnsigned(32); // 0..31
            const rc = lane.remUnsigned(16); // 0..15
            const half = lane.divUnsigned(16); // 0..1

            const q_ptr = a.query_ptr.emitIter();
            const k_ptr = a.key_ptr.emitIter();
            const v_ptr = a.value_ptr.emitIter();
            const idx_ptr = a.indices_ptr.emitIter();
            const bt_ptr = a.block_tables_ptr.emitIter();
            const out_ptr = a.output.emitIter();
            const sink_ptr = if (cfg.use_sinks) a.sink_ptr.emitIter() else undefined;

            const indices_row = query.mul(cfg.indices_strides[0]);
            const bt_row = seq.mul(cfg.block_table_stride);
            const k_kv_base = kv_head.mul(cfg.key_strides[2]);
            const v_kv_base = kv_head.mul(cfg.value_strides[2]);
            const fzero = b.constant(.f32, 0.0);
            const neg_inf = b.constant(.f32, -std.math.inf(f32));
            const scale_ln2 = b.constant(.f32, @as(f64, cfg.scale) * RCP_LN2);
            const rcp_ln2_v = b.constant(.f32, RCP_LN2);
            const izero = b.constant(.i32, 0);
            const ione = b.constant(.i32, 1);
            const zero8_bf16 = b.constant(.bf16, 0.0).splat(8);
            const zero8_f32 = fzero.splat(8);
            const wmma = b.mmaAtomGfx120x(.bf16, .bf16, .f32);

            const rc_valid = rc.lt(cfg.num_queries_per_kv);
            const rc_h_global = kv_head.mul(cfg.num_queries_per_kv).add(rc);

            switch (cfg.tile_size) {
                inline 16, 32 => |TILE_K| {
                    switch (cfg.head_size) {
                        inline 128, 256 => |HD_C| {
                            const HD_PER_WAVE: i64 = @divExact(HD_C, 4); // 32 or 64
                            const N_TILES: usize = @intCast(@divExact(HD_PER_WAVE, 16)); // 2 or 4
                            const S_HEADS: i64 = if (cfg.num_queries_per_kv <= 8) 8 else 16;
                            const S_STRIDE: i64 = TILE_K + 4; // 20 or 36 -> 128-bit aligned & conflict-free
                            const S_WAVE_STRIDE: i64 = S_HEADS * S_STRIDE;
                            const S_BUF_STRIDE: i64 = 4 * S_WAVE_STRIDE;
                            const N_BUFS: i64 = if (partition.tiles_per_segment == 1) 1 else 2;

                            // ONLY LDS allocation in the entire kernel: 2.5 KB (decode) or 9.2 KB (prefill)!
                            const s_lds = b.sharedArray(.f32, N_BUFS * S_BUF_STRIDE, 16);
                            const s_lds_ptr = s_lds.emitIter();

                            const wave_d_base = wave_id.mul(HD_PER_WAVE);
                            const q_row_off = query.mul(cfg.query_strides[0]).add(rc_h_global.mul(cfg.query_strides[1]));

                            // Fast single-tile empty-segment early exit (before touching Q or KV!).
                            const can_early_exit = split_k and partition.tiles_per_segment == 1;
                            if (can_early_exit) {
                                const sel0 = segment_start.add(if (TILE_K == 16) rc else lane);
                                const lane_active = if (TILE_K == 16) half.eq(0).bitAnd(sel0.lt(cfg.indices_count)) else sel0.lt(cfg.indices_count);
                                var ld_p0 = b.openIfElse(lane_active, .{b.constant(.i64, -1)});
                                {
                                    ld_p0.yieldThen(.{idx_ptr.addOffset(indices_row.add(sel0.mul(cfg.indices_strides[1]))).ptrLoad().to(.i64)});
                                }
                                {
                                    ld_p0.yieldElse(.{b.constant(.i64, -1)});
                                }
                                const pos0 = ld_p0.results[0];
                                const vld0 = lane_active.bitAnd(pos0.ge(0)).bitAnd(pos0.lt(seq_len));
                                const bit0 = vld0.select(ione.shl((if (TILE_K == 16) rc else lane).to(.i32)), izero);
                                const vbits0 = bit0.waveReduce(.add, 32);

                                const skip_empty = if (cfg.use_sinks) vbits0.eq(0).bitAnd(segment.ne(0)) else vbits0.eq(0);
                                var empty_br = b.openIfElse(skip_empty, .{});
                                {
                                    var w0_e = b.openIf(wave_id.eq(0).bitAnd(half.eq(0)).bitAnd(rc_valid));
                                    {
                                        const stats_off = query.mul(cfg.num_segments).add(segment).mul(cfg.num_query_heads).add(rc_h_global);
                                        a.segm_max.emitIter().addOffset(stats_off).ptrStore(neg_inf);
                                        a.segm_expsum.emitIter().addOffset(stats_off).ptrStore(fzero);
                                        w0_e.close();
                                    }
                                    empty_br.elseBranch();
                                }
                                {
                                    // Non-empty (or segment 0 with sinks): load ALL N_TILES of Q in 1 basic block!
                                    var lq = b.openIfElse(rc_valid, @as([N_TILES]Value, @splat(zero8_bf16)));
                                    {
                                        var q_res: [N_TILES]Value = undefined;
                                        inline for (0..N_TILES) |nt| {
                                            const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(half.mul(8));
                                            q_res[nt] = loadVec(b, q_ptr, q_row_off.add(d_col), .bf16, 8);
                                        }
                                        lq.yieldThen(q_res);
                                    }
                                    {
                                        lq.yieldElse(@as([N_TILES]Value, @splat(zero8_bf16)));
                                    }
                                    const q_frags = lq.results;

                                    var init_m = neg_inf;
                                    var init_l = fzero;
                                    if (cfg.use_sinks) {
                                        var ls = b.openIfElse(segment.eq(0).bitAnd(rc_valid), .{ neg_inf, fzero });
                                        {
                                            ls.yieldThen(.{ sink_ptr.addOffset(rc_h_global).ptrLoad().mul(rcp_ln2_v), b.constant(.f32, 1.0) });
                                        }
                                        {
                                            ls.yieldElse(.{ neg_inf, fzero });
                                        }
                                        init_m = ls.results[0];
                                        init_l = ls.results[1];
                                    }

                                    var state: [2 + N_TILES]Value = undefined;
                                    state[0] = init_m;
                                    state[1] = init_l;
                                    inline for (0..N_TILES) |nt| state[2 + nt] = zero8_f32;

                                    var non_e = b.openIfElse(vbits0.ne(0), state);
                                    {
                                        const next_s = runWmmaTile(
                                            b,
                                            cfg,
                                            TILE_K,
                                            N_TILES,
                                            S_HEADS,
                                            S_STRIDE,
                                            S_WAVE_STRIDE,
                                            wmma,
                                            k_ptr,
                                            v_ptr,
                                            bt_ptr,
                                            s_lds,
                                            s_lds_ptr,
                                            b.constant(.i64, 0),
                                            bt_row,
                                            k_kv_base,
                                            v_kv_base,
                                            wave_id,
                                            lane,
                                            rc,
                                            half,
                                            wave_d_base,
                                            q_frags,
                                            pos0,
                                            vld0,
                                            vbits0,
                                            state,
                                            scale_ln2,
                                            fzero,
                                            neg_inf,
                                            zero8_bf16,
                                            zero8_f32,
                                        );
                                        non_e.yieldThen(next_s);
                                    }
                                    {
                                        non_e.yieldElse(state);
                                    }

                                    storeWmmaEpilogue(b, cfg, a, N_TILES, out_ptr, query, kv_head, segment, wave_id, rc, half, rc_valid, rc_h_global, wave_d_base, fzero, non_e.results);
                                    empty_br.close();
                                }
                                return;
                            }

                            // 0. Load ALL N_TILES of Q[rc, wave*HD_PER_WAVE + ...] in 1 single basic block!
                            var lq = b.openIfElse(rc_valid, @as([N_TILES]Value, @splat(zero8_bf16)));
                            {
                                var q_res: [N_TILES]Value = undefined;
                                inline for (0..N_TILES) |nt| {
                                    const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(half.mul(8));
                                    q_res[nt] = loadVec(b, q_ptr, q_row_off.add(d_col), .bf16, 8);
                                }
                                lq.yieldThen(q_res);
                            }
                            {
                                lq.yieldElse(@as([N_TILES]Value, @splat(zero8_bf16)));
                            }
                            const q_frags = lq.results;

                            var init_m = neg_inf;
                            var init_l = fzero;
                            if (cfg.use_sinks) {
                                var ls = b.openIfElse(segment.eq(0).bitAnd(rc_valid), .{ neg_inf, fzero });
                                {
                                    ls.yieldThen(.{ sink_ptr.addOffset(rc_h_global).ptrLoad().mul(rcp_ln2_v), b.constant(.f32, 1.0) });
                                }
                                {
                                    ls.yieldElse(.{ neg_inf, fzero });
                                }
                                init_m = ls.results[0];
                                init_l = ls.results[1];
                            }

                            // Carried state: [m, l, acc[0..N_TILES], buf_idx (0/1 for double-buffered s_lds)].
                            var carried_init: [3 + N_TILES]Value = undefined;
                            carried_init[0] = init_m;
                            carried_init[1] = init_l;
                            inline for (0..N_TILES) |nt| carried_init[2 + nt] = zero8_f32;
                            carried_init[2 + N_TILES] = b.constant(.i64, 0);

                            var tloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, partition.tiles_per_segment), b.constant(.i64, 1), carried_init);
                            {
                                const tile_base = segment_start.add(tloop.iv.mul(TILE_K));
                                const sel = tile_base.add(if (TILE_K == 16) rc else lane);
                                const lane_active = if (TILE_K == 16) half.eq(0).bitAnd(sel.lt(cfg.indices_count)) else sel.lt(cfg.indices_count);

                                var ld_p = b.openIfElse(lane_active, .{b.constant(.i64, -1)});
                                {
                                    ld_p.yieldThen(.{idx_ptr.addOffset(indices_row.add(sel.mul(cfg.indices_strides[1]))).ptrLoad().to(.i64)});
                                }
                                {
                                    ld_p.yieldElse(.{b.constant(.i64, -1)});
                                }
                                const pos = ld_p.results[0];
                                const vld = lane_active.bitAnd(pos.ge(0)).bitAnd(pos.lt(seq_len));
                                const bit = vld.select(ione.shl((if (TILE_K == 16) rc else lane).to(.i32)), izero);
                                const vbits = bit.waveReduce(.add, 32);

                                var tile_branch = b.openIfElse(vbits.ne(0), tloop.carried);
                                {
                                    const buf_idx = tloop.carried[2 + N_TILES];
                                    const buf_off = if (N_BUFS == 2) buf_idx.mul(S_BUF_STRIDE) else b.constant(.i64, 0);
                                    var cur_s: [2 + N_TILES]Value = undefined;
                                    inline for (0..2 + N_TILES) |ci| cur_s[ci] = tloop.carried[ci];

                                    const next_s = runWmmaTile(
                                        b,
                                        cfg,
                                        TILE_K,
                                        N_TILES,
                                        S_HEADS,
                                        S_STRIDE,
                                        S_WAVE_STRIDE,
                                        wmma,
                                        k_ptr,
                                        v_ptr,
                                        bt_ptr,
                                        s_lds,
                                        s_lds_ptr,
                                        buf_off,
                                        bt_row,
                                        k_kv_base,
                                        v_kv_base,
                                        wave_id,
                                        lane,
                                        rc,
                                        half,
                                        wave_d_base,
                                        q_frags,
                                        pos,
                                        vld,
                                        vbits,
                                        cur_s,
                                        scale_ln2,
                                        fzero,
                                        neg_inf,
                                        zero8_bf16,
                                        zero8_f32,
                                    );
                                    var next_carried: [3 + N_TILES]Value = undefined;
                                    inline for (0..2 + N_TILES) |ci| next_carried[ci] = next_s[ci];
                                    next_carried[2 + N_TILES] = if (N_BUFS == 2) buf_idx.bitXor(1) else buf_idx;
                                    tile_branch.yieldThen(next_carried);
                                }
                                {
                                    tile_branch.yieldElse(tloop.carried);
                                }
                                tloop.yield(tile_branch.results);
                            }

                            var final_s: [2 + N_TILES]Value = undefined;
                            inline for (0..2 + N_TILES) |ci| final_s[ci] = tloop.results[ci];
                            storeWmmaEpilogue(b, cfg, a, N_TILES, out_ptr, query, kv_head, segment, wave_id, rc, half, rc_valid, rc_h_global, wave_d_base, fzero, final_s);
                        },
                        else => unreachable,
                    }
                },
                else => unreachable,
            }
        }

        fn runWmmaTile(
            b: *Builder,
            cfg: Config,
            comptime TILE_K: i64,
            comptime N_TILES: usize,
            S_HEADS: i64,
            comptime S_STRIDE: i64,
            S_WAVE_STRIDE: i64,
            wmma: Value,
            k_ptr: Value,
            v_ptr: Value,
            bt_ptr: Value,
            s_lds: anytype,
            s_lds_ptr: Value,
            buf_off: Value,
            bt_row: Value,
            k_kv_base: Value,
            v_kv_base: Value,
            wave_id: Value,
            lane: Value,
            rc: Value,
            half: Value,
            wave_d_base: Value,
            q_frags: [N_TILES]Value,
            pos: Value,
            vld: Value,
            vbits: Value,
            state: [2 + N_TILES]Value,
            scale_ln2: Value,
            fzero: Value,
            neg_inf: Value,
            zero8_bf16: Value,
            zero8_f32: Value,
        ) [2 + N_TILES]Value {
            const izero = b.constant(.i32, 0);
            const ione = b.constant(.i32, 1);

            // 1. Resolve page & in_page in registers (only 3 shuffles, ZERO LDS!).
            var ld_bt = b.openIfElse(vld, .{ izero, izero });
            {
                const p_idx = pos.divUnsigned(cfg.block_size);
                const in_p = pos.remUnsigned(cfg.block_size).to(.i32);
                const page = bt_ptr.addOffset(bt_row.add(p_idx)).ptrLoad().to(.i32);
                ld_bt.yieldThen(.{ page, in_p });
            }
            {
                ld_bt.yieldElse(.{ izero, izero });
            }
            const vld_i32 = vld.select(ione, izero);
            const page_i32 = ld_bt.results[0];
            const inp_i32 = ld_bt.results[1];

            const vld_other = vld_i32.shuffleXor(16, 32);
            const page_other = page_i32.shuffleXor(16, 32);
            const inp_other = inp_i32.shuffleXor(16, 32);

            const vld_lo = half.eq(0).select(vld_i32, vld_other).ne(0);
            const page_lo = half.eq(0).select(page_i32, page_other).to(.i64);
            const inp_lo = half.eq(0).select(inp_i32, inp_other).to(.i64);
            const k_off_lo = page_lo.mul(cfg.key_strides[0]).add(inp_lo.mul(cfg.key_strides[1])).add(k_kv_base);
            const v_off_lo = page_lo.mul(cfg.value_strides[0]).add(inp_lo.mul(cfg.value_strides[1])).add(v_kv_base);

            const vld_hi = if (TILE_K == 32) half.eq(0).select(vld_other, vld_i32).ne(0) else undefined;
            const page_hi = if (TILE_K == 32) half.eq(0).select(page_other, page_i32).to(.i64) else undefined;
            const inp_hi = if (TILE_K == 32) half.eq(0).select(inp_other, inp_i32).to(.i64) else undefined;
            const k_off_hi = if (TILE_K == 32) page_hi.mul(cfg.key_strides[0]).add(inp_hi.mul(cfg.key_strides[1])).add(k_kv_base) else undefined;
            const v_off_hi = if (TILE_K == 32) page_hi.mul(cfg.value_strides[0]).add(inp_hi.mul(cfg.value_strides[1])).add(v_kv_base) else undefined;

            // 2. Batch-issue ALL K 128-bit loads in 1 basic block per half-tile, then Q @ K^T!
            //    Splitting K loads from V loads cuts peak live VGPRs by 32 (higher RDNA4 occupancy!)
            //    while V loads still overlap 100% with b.barrier() + softmax below.
            var ld_k0 = b.openIfElse(vld_lo, @as([N_TILES]Value, @splat(zero8_bf16)));
            {
                var k0: [N_TILES]Value = undefined;
                inline for (0..N_TILES) |nt| {
                    const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(half.mul(8));
                    k0[nt] = loadVec(b, k_ptr, k_off_lo.add(d_col), .bf16, 8);
                }
                ld_k0.yieldThen(k0);
            }
            {
                ld_k0.yieldElse(@as([N_TILES]Value, @splat(zero8_bf16)));
            }

            var k_raw1: [N_TILES]Value = undefined;
            if (TILE_K == 32) {
                var ld_k1 = b.openIfElse(vld_hi, @as([N_TILES]Value, @splat(zero8_bf16)));
                {
                    var k1: [N_TILES]Value = undefined;
                    inline for (0..N_TILES) |nt| {
                        const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(half.mul(8));
                        k1[nt] = loadVec(b, k_ptr, k_off_hi.add(d_col), .bf16, 8);
                    }
                    ld_k1.yieldThen(k1);
                }
                {
                    ld_k1.yieldElse(@as([N_TILES]Value, @splat(zero8_bf16)));
                }
                k_raw1 = ld_k1.results;
            }

            // 3. Q @ K^T via gfx120x.wmma<16x16x16> (k_raw0/k_raw1 die immediately after!).
            var s0 = zero8_f32;
            var s1 = zero8_f32;
            inline for (0..N_TILES) |nt| {
                s0 = b.mmaAtomCall(wmma, q_frags[nt], ld_k0.results[nt], s0);
                if (TILE_K == 32) s1 = b.mmaAtomCall(wmma, q_frags[nt], k_raw1[nt], s1);
            }

            // 4. Store partial QK scores into double-buffered s_lds[buf, wave_id, head, key].
            const w_s_base = buf_off.add(wave_id.mul(S_WAVE_STRIDE));
            if (S_HEADS == 8) {
                var h0_only = b.openIf(half.eq(0));
                {
                    inline for (0..8) |i| {
                        const row_s_off = w_s_base.add(@as(i64, @intCast(i)) * S_STRIDE);
                        s_lds.set(row_s_off.add(rc), s0.extract(@intCast(i)));
                        if (TILE_K == 32) s_lds.set(row_s_off.add(rc.add(16)), s1.extract(@intCast(i)));
                    }
                    h0_only.close();
                }
            } else {
                inline for (0..8) |i| {
                    const h_row = half.mul(8).add(@as(i64, @intCast(i)));
                    const row_s_off = w_s_base.add(h_row.mul(S_STRIDE));
                    s_lds.set(row_s_off.add(rc), s0.extract(@intCast(i)));
                    if (TILE_K == 32) s_lds.set(row_s_off.add(rc.add(16)), s1.extract(@intCast(i)));
                }
            }

            // 5. Batch-issue ALL V 128-bit loads in 1 basic block per half-tile BEFORE the barrier
            //    so V memory latency overlaps 100% with b.barrier() + softmax!
            var ld_v0 = b.openIfElse(vld_lo, @as([N_TILES]Value, @splat(zero8_bf16)));
            {
                var v0: [N_TILES]Value = undefined;
                inline for (0..N_TILES) |nt| {
                    const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(half.mul(8));
                    v0[nt] = loadVec(b, v_ptr, v_off_lo.add(d_col), .bf16, 8);
                }
                ld_v0.yieldThen(v0);
            }
            {
                ld_v0.yieldElse(@as([N_TILES]Value, @splat(zero8_bf16)));
            }
            const v_raw0 = ld_v0.results;

            var v_raw1: [N_TILES]Value = undefined;
            if (TILE_K == 32) {
                var ld_v1 = b.openIfElse(vld_hi, @as([N_TILES]Value, @splat(zero8_bf16)));
                {
                    var v1: [N_TILES]Value = undefined;
                    inline for (0..N_TILES) |nt| {
                        const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(half.mul(8));
                        v1[nt] = loadVec(b, v_ptr, v_off_hi.add(d_col), .bf16, 8);
                    }
                    ld_v1.yieldThen(v1);
                }
                {
                    ld_v1.yieldElse(@as([N_TILES]Value, @splat(zero8_bf16)));
                }
                v_raw1 = ld_v1.results;
            }

            // ONLY barrier in the entire tile!
            b.barrier();

            // 4. Vectorized 128-bit s_lds sum + online exp2 softmax in registers!
            const cur_m = state[0];
            const cur_l = state[1];
            const rc_s = if (S_HEADS == 8) rc.bitAnd(7) else rc;
            const h_s_off = buf_off.add(rc_s.mul(S_STRIDE)).add(half.mul(8));
            const scale4 = scale_ln2.splat(4);

            const s0_lo = loadVec(b, s_lds_ptr, h_s_off, .f32, 4)
                .add(loadVec(b, s_lds_ptr, h_s_off.add(S_WAVE_STRIDE), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(2 * S_WAVE_STRIDE), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(3 * S_WAVE_STRIDE), .f32, 4))
                .mul(scale4);
            const s0_hi = loadVec(b, s_lds_ptr, h_s_off.add(4), .f32, 4)
                .add(loadVec(b, s_lds_ptr, h_s_off.add(S_WAVE_STRIDE + 4), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(2 * S_WAVE_STRIDE + 4), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(3 * S_WAVE_STRIDE + 4), .f32, 4))
                .mul(scale4);
            const s1_lo = if (TILE_K == 32) loadVec(b, s_lds_ptr, h_s_off.add(16), .f32, 4)
                .add(loadVec(b, s_lds_ptr, h_s_off.add(S_WAVE_STRIDE + 16), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(2 * S_WAVE_STRIDE + 16), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(3 * S_WAVE_STRIDE + 16), .f32, 4))
                .mul(scale4) else undefined;
            const s1_hi = if (TILE_K == 32) loadVec(b, s_lds_ptr, h_s_off.add(20), .f32, 4)
                .add(loadVec(b, s_lds_ptr, h_s_off.add(S_WAVE_STRIDE + 20), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(2 * S_WAVE_STRIDE + 20), .f32, 4))
                .add(loadVec(b, s_lds_ptr, h_s_off.add(3 * S_WAVE_STRIDE + 20), .f32, 4))
                .mul(scale4) else undefined;

            var sv0: [8]Value = undefined;
            var sv1: [8]Value = undefined;
            var local_max = cur_m;
            const half8_i32 = half.mul(8).to(.i32);
            inline for (0..8) |i| {
                const k0_i32 = half8_i32.add(@as(i32, @intCast(i)));
                const raw0 = if (i < 4) s0_lo.extract(@intCast(i)) else s0_hi.extract(@intCast(i - 4));
                const v0_ok = vbits.shrU(k0_i32).bitAnd(1).ne(0);
                sv0[i] = v0_ok.select(raw0, neg_inf);
                local_max = local_max.maxNum(sv0[i]);
                if (TILE_K == 32) {
                    const k1_i32 = k0_i32.add(16);
                    const raw1 = if (i < 4) s1_lo.extract(@intCast(i)) else s1_hi.extract(@intCast(i - 4));
                    const v1_ok = vbits.shrU(k1_i32).bitAnd(1).ne(0);
                    sv1[i] = v1_ok.select(raw1, neg_inf);
                    local_max = local_max.maxNum(sv1[i]);
                }
            }
            const tile_max = local_max.maxNum(local_max.shuffleXor(16, 32));
            const next_m = tile_max.gt(neg_inf).select(tile_max, fzero);
            const alpha = b.exp2(cur_m.sub(next_m));

            var p0_vec = zero8_bf16;
            var p1_vec = zero8_bf16;
            var p_sum = fzero;
            inline for (0..8) |i| {
                const w0_v = b.exp2(sv0[i].sub(next_m));
                p_sum = p_sum.add(w0_v);
                p0_vec = p0_vec.insert(@intCast(i), w0_v.to(.bf16));
                if (TILE_K == 32) {
                    const w1_v = b.exp2(sv1[i].sub(next_m));
                    p_sum = p_sum.add(w1_v);
                    p1_vec = p1_vec.insert(@intCast(i), w1_v.to(.bf16));
                }
            }
            const tile_sum = p_sum.add(p_sum.shuffleXor(16, 32));
            const next_l = cur_l.mul(alpha).add(tile_sum);

            var alpha_vec = zero8_f32;
            inline for (0..8) |i| {
                const src_lane = half8_i32.add(@as(i32, @intCast(i)));
                alpha_vec = alpha_vec.insert(@intCast(i), alpha.shuffle(.idx, src_lane, 32));
            }

            // 5. In-register 16x16 BF16 V transpose + P @ V via gfx120x.wmma<16x16x16> (ZERO V_lds!).
            var next_state: [2 + N_TILES]Value = undefined;
            next_state[0] = next_m;
            next_state[1] = next_l;
            inline for (0..N_TILES) |nt| {
                const vf0 = transpose16x16Bf16Wave32(b, v_raw0[nt], lane);
                var a_nt = state[2 + nt].mul(alpha_vec);
                a_nt = b.mmaAtomCall(wmma, p0_vec, vf0, a_nt);
                if (TILE_K == 32) {
                    const vf1 = transpose16x16Bf16Wave32(b, v_raw1[nt], lane);
                    a_nt = b.mmaAtomCall(wmma, p1_vec, vf1, a_nt);
                }
                next_state[2 + nt] = a_nt;
            }
            return next_state;
        }

        fn storeWmmaEpilogue(
            b: *Builder,
            cfg: Config,
            a: anytype,
            comptime N_TILES: usize,
            out_ptr: Value,
            query: Value,
            kv_head: Value,
            segment: Value,
            wave_id: Value,
            rc: Value,
            half: Value,
            rc_valid: Value,
            rc_h_global: Value,
            wave_d_base: Value,
            fzero: Value,
            results: [2 + N_TILES]Value,
        ) void {
            const final_m = results[0];
            const final_l = results[1];

            if (split_k) {
                var w0_st = b.openIf(wave_id.eq(0).bitAnd(half.eq(0)).bitAnd(rc_valid));
                {
                    const stats_off = query.mul(cfg.num_segments).add(segment).mul(cfg.num_query_heads).add(rc_h_global);
                    a.segm_max.emitIter().addOffset(stats_off).ptrStore(final_m);
                    a.segm_expsum.emitIter().addOffset(stats_off).ptrStore(final_l);
                    w0_st.close();
                }
                if (cfg.num_queries_per_kv <= 8) {
                    var h0_st = b.openIf(half.eq(0));
                    {
                        inline for (0..8) |i| {
                            if (i < @as(usize, @intCast(cfg.num_queries_per_kv))) {
                                const l_h = final_l.shuffle(.idx, @as(i32, @intCast(i)), 32);
                                var valid_h = b.openIf(l_h.gt(fzero));
                                {
                                    const hg = kv_head.mul(cfg.num_queries_per_kv).add(@as(i64, @intCast(i)));
                                    const o_row_base = query.mul(cfg.num_query_heads).add(hg).mul(cfg.num_segments).add(segment).mul(cfg.head_size_padded);
                                    inline for (0..N_TILES) |nt| {
                                        const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(rc);
                                        out_ptr.addOffset(o_row_base.add(d_col)).ptrStore(results[2 + nt].extract(@intCast(i)));
                                    }
                                    valid_h.close();
                                }
                            }
                        }
                        h0_st.close();
                    }
                } else {
                    inline for (0..8) |i| {
                        const h_loc = half.mul(8).add(@as(i64, @intCast(i)));
                        const l_h = final_l.shuffle(.idx, h_loc.to(.i32), 32);
                        var valid_h = b.openIf(h_loc.lt(cfg.num_queries_per_kv).bitAnd(l_h.gt(fzero)));
                        {
                            const hg = kv_head.mul(cfg.num_queries_per_kv).add(h_loc);
                            const o_row_base = query.mul(cfg.num_query_heads).add(hg).mul(cfg.num_segments).add(segment).mul(cfg.head_size_padded);
                            inline for (0..N_TILES) |nt| {
                                const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(rc);
                                out_ptr.addOffset(o_row_base.add(d_col)).ptrStore(results[2 + nt].extract(@intCast(i)));
                            }
                            valid_h.close();
                        }
                    }
                }
            } else {
                if (cfg.num_queries_per_kv <= 8) {
                    var h0_st = b.openIf(half.eq(0));
                    {
                        inline for (0..8) |i| {
                            if (i < @as(usize, @intCast(cfg.num_queries_per_kv))) {
                                const l_h = final_l.shuffle(.idx, @as(i32, @intCast(i)), 32);
                                const inv_d = b.constant(.f32, 1.0).div(l_h.gt(fzero).select(l_h, b.constant(.f32, 1.0)));
                                const hg = kv_head.mul(cfg.num_queries_per_kv).add(@as(i64, @intCast(i)));
                                const o_row_base = query.mul(cfg.query_strides[0]).add(hg.mul(cfg.query_strides[1]));
                                inline for (0..N_TILES) |nt| {
                                    const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(rc);
                                    const out_v = results[2 + nt].extract(@intCast(i)).mul(inv_d).to(.bf16);
                                    out_ptr.addOffset(o_row_base.add(d_col)).ptrStore(out_v);
                                }
                            }
                        }
                        h0_st.close();
                    }
                } else {
                    inline for (0..8) |i| {
                        const h_loc = half.mul(8).add(@as(i64, @intCast(i)));
                        var valid_h = b.openIf(h_loc.lt(cfg.num_queries_per_kv));
                        {
                            const l_h = final_l.shuffle(.idx, h_loc.to(.i32), 32);
                            const inv_d = b.constant(.f32, 1.0).div(l_h.gt(fzero).select(l_h, b.constant(.f32, 1.0)));
                            const hg = kv_head.mul(cfg.num_queries_per_kv).add(h_loc);
                            const o_row_base = query.mul(cfg.query_strides[0]).add(hg.mul(cfg.query_strides[1]));
                            inline for (0..N_TILES) |nt| {
                                const d_col = wave_d_base.add(@as(i64, @intCast(nt)) * 16).add(rc);
                                const out_v = results[2 + nt].extract(@intCast(i)).mul(inv_d).to(.bf16);
                                out_ptr.addOffset(o_row_base.add(d_col)).ptrStore(out_v);
                            }
                            valid_h.close();
                        }
                    }
                }
            }
        }

        fn runFastBf16(
            b: *Builder,
            cfg: Config,
            a: anytype,
            query: Value,
            seq: Value,
            seq_len: Value,
            kv_head: Value,
            segment: Value,
            segment_start: Value,
            partition: SparseSegments,
            threads: i64,
        ) void {
            const wave_sz: i64 = cfg.wave_size;
            const elems_per_lane = @divExact(cfg.head_size, wave_sz);
            const heads_per_wave = std.math.divCeil(i64, cfg.num_queries_per_kv, cfg.waves_per_cta) catch unreachable;
            std.debug.assert(heads_per_wave >= 1 and heads_per_wave <= 4);

            const tid = b.threadId(.x).to(.i64);
            const wave_id = tid.divUnsigned(wave_sz);
            const lane = tid.remUnsigned(wave_sz);

            const q_ptr = a.query_ptr.emitIter();
            const k_ptr = a.key_ptr.emitIter();
            const v_ptr = a.value_ptr.emitIter();
            const idx_ptr = a.indices_ptr.emitIter();
            const bt_ptr = a.block_tables_ptr.emitIter();
            const out_ptr = a.output.emitIter();
            const sink_ptr = if (cfg.use_sinks) a.sink_ptr.emitIter() else undefined;

            const indices_row = query.mul(cfg.indices_strides[0]);
            const bt_row = seq.mul(cfg.block_table_stride);
            const fzero = b.constant(.f32, 0.0);
            const neg_inf = b.constant(.f32, -std.math.inf(f32));
            const scale_ln2 = b.constant(.f32, @as(f64, cfg.scale) * RCP_LN2);
            const rcp_ln2_v = b.constant(.f32, RCP_LN2);
            const izero = b.constant(.i32, 0);
            const ione = b.constant(.i32, 1);

            switch (cfg.tile_size) {
                inline 16, 32 => |TILE_K| {
                    switch (elems_per_lane) {
                        inline 2, 4, 8 => |V| {
                            const lane_v = lane.mul(V);
                            const zero_bf16 = b.constant(.bf16, 0.0).splat(V);
                            const zero_f32 = fzero.splat(V);

                            // LDS: K[TILE_K, HD] + V[TILE_K, HD] (16 KB for TILE_K=16, HD=256!) + tile metadata.
                            const k_lds = b.sharedArray(.bf16, TILE_K * cfg.head_size, 16);
                            const v_lds = b.sharedArray(.bf16, TILE_K * cfg.head_size, 16);
                            const k_lds_ptr = k_lds.emitIter();
                            const v_lds_ptr = v_lds.emitIter();
                            const valid_lds = b.sharedArray(.i32, TILE_K, 16);
                            const k_off_lds = b.sharedArray(.i64, TILE_K, 16);
                            const v_off_lds = b.sharedArray(.i64, TILE_K, 16);
                            const nonempty_lds = b.sharedArray(.i32, 1, 16);

                            const k_kv_base = kv_head.mul(cfg.key_strides[2]);
                            const v_kv_base = kv_head.mul(cfg.value_strides[2]);

                            // Cooperative KV Global->LDS geometry: each wave loads 1 full HD row per step!
                            const row_iters: usize = @intCast(std.math.divCeil(i64, TILE_K, cfg.waves_per_cta) catch unreachable);
                            _ = threads;

                            switch (heads_per_wave) {
                                inline 1, 2, 4 => |HPW| {
                                    var q_vecs: [HPW]Value = undefined;
                                    var init_m: [HPW]Value = undefined;
                                    var init_l: [HPW]Value = undefined;
                                    var init_acc: [HPW]Value = undefined;
                                    var h_valid: [HPW]Value = undefined;
                                    var h_global: [HPW]Value = undefined;

                                    inline for (0..HPW) |hi| {
                                        const h_loc = wave_id.add(@as(i64, @intCast(hi)) * cfg.waves_per_cta);
                                        const hv = h_loc.lt(cfg.num_queries_per_kv);
                                        const hg = kv_head.mul(cfg.num_queries_per_kv).add(h_loc);
                                        h_valid[hi] = hv;
                                        h_global[hi] = hg;

                                        var lq = b.openIfElse(hv, .{zero_bf16});
                                        {
                                            const q_off = query.mul(cfg.query_strides[0]).add(hg.mul(cfg.query_strides[1])).add(lane_v);
                                            lq.yieldThen(.{loadVec(b, q_ptr, q_off, .bf16, V)});
                                        }
                                        {
                                            lq.yieldElse(.{zero_bf16});
                                        }
                                        q_vecs[hi] = lq.results[0];

                                        if (cfg.use_sinks) {
                                            const use_s = segment.eq(0).bitAnd(hv);
                                            var ls = b.openIfElse(use_s, .{ neg_inf, fzero });
                                            {
                                                ls.yieldThen(.{ sink_ptr.addOffset(hg).ptrLoad().mul(rcp_ln2_v), b.constant(.f32, 1.0) });
                                            }
                                            {
                                                ls.yieldElse(.{ neg_inf, fzero });
                                            }
                                            init_m[hi] = ls.results[0];
                                            init_l[hi] = ls.results[1];
                                        } else {
                                            init_m[hi] = neg_inf;
                                            init_l[hi] = fzero;
                                        }
                                        init_acc[hi] = zero_f32;
                                    }

                                    var carried_init: [3 * HPW]Value = undefined;
                                    inline for (0..HPW) |hi| {
                                        carried_init[3 * hi + 0] = init_m[hi];
                                        carried_init[3 * hi + 1] = init_l[hi];
                                        carried_init[3 * hi + 2] = init_acc[hi];
                                    }

                                    var tloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, partition.tiles_per_segment), b.constant(.i64, 1), carried_init);
                                    {
                                        const tile_base = segment_start.add(tloop.iv.mul(TILE_K));

                                        // 1. Wave 0 resolves TILE_K sparse indices & block_table pages in parallel!
                                        var w0 = b.openIf(wave_id.eq(0));
                                        {
                                            var my_vld = izero;
                                            if (TILE_K <= wave_sz) {
                                                var in_t = b.openIf(lane.lt(TILE_K));
                                                {
                                                    const sel = tile_base.add(lane);
                                                    var ld_p = b.openIfElse(sel.lt(cfg.indices_count), .{b.constant(.i64, -1)});
                                                    {
                                                        ld_p.yieldThen(.{idx_ptr.addOffset(indices_row.add(sel.mul(cfg.indices_strides[1]))).ptrLoad().to(.i64)});
                                                    }
                                                    {
                                                        ld_p.yieldElse(.{b.constant(.i64, -1)});
                                                    }
                                                    const pos = ld_p.results[0];
                                                    const vld = sel.lt(cfg.indices_count).bitAnd(pos.ge(0)).bitAnd(pos.lt(seq_len));
                                                    const v_i32 = vld.select(ione, izero);
                                                    valid_lds.set(lane, v_i32);

                                                    var ld_bt = b.openIfElse(vld, .{ b.constant(.i64, 0), b.constant(.i64, 0) });
                                                    {
                                                        const p_idx = pos.divUnsigned(cfg.block_size);
                                                        const in_p = pos.remUnsigned(cfg.block_size);
                                                        const page = bt_ptr.addOffset(bt_row.add(p_idx)).ptrLoad().to(.i64);
                                                        ld_bt.yieldThen(.{
                                                            page.mul(cfg.key_strides[0]).add(in_p.mul(cfg.key_strides[1])).add(k_kv_base),
                                                            page.mul(cfg.value_strides[0]).add(in_p.mul(cfg.value_strides[1])).add(v_kv_base),
                                                        });
                                                    }
                                                    {
                                                        ld_bt.yieldElse(.{ b.constant(.i64, 0), b.constant(.i64, 0) });
                                                    }
                                                    k_off_lds.set(lane, ld_bt.results[0]);
                                                    v_off_lds.set(lane, ld_bt.results[1]);
                                                    in_t.close();
                                                }
                                                const v_read = lane.lt(TILE_K).select(valid_lds.at(lane.lt(TILE_K).select(lane, b.constant(.i64, 0))), izero);
                                                my_vld = v_read;
                                            }
                                            const any_vld = waveSum(my_vld, cfg.wave_size);
                                            var l0 = b.openIf(lane.eq(0));
                                            {
                                                nonempty_lds.set(0, any_vld);
                                                l0.close();
                                            }
                                            w0.close();
                                        }
                                        b.barrier();

                                        const tile_nonempty = nonempty_lds.at(0).gt(0);
                                        var tile_branch = b.openIfElse(tile_nonempty, tloop.carried);
                                        {
                                            // 2. Cooperative 128-bit Global -> LDS load of K[TILE_K, HD] and V[TILE_K, HD].
                                            for (0..row_iters) |ri| {
                                                const t = wave_id.add(@as(i64, @intCast(ri)) * cfg.waves_per_cta);
                                                var in_r = b.openIf(t.lt(TILE_K));
                                                {
                                                    const vld = valid_lds.at(t).ne(0);
                                                    var kv_ld = b.openIfElse(vld, .{ zero_bf16, zero_bf16 });
                                                    {
                                                        kv_ld.yieldThen(.{
                                                            loadVec(b, k_ptr, k_off_lds.at(t).add(lane_v), .bf16, V),
                                                            loadVec(b, v_ptr, v_off_lds.at(t).add(lane_v), .bf16, V),
                                                        });
                                                    }
                                                    {
                                                        kv_ld.yieldElse(.{ zero_bf16, zero_bf16 });
                                                    }
                                                    const lds_off = t.mul(cfg.head_size).add(lane_v);
                                                    storeVec(b, k_lds_ptr, lds_off, kv_ld.results[0], .bf16, V);
                                                    storeVec(b, v_lds_ptr, lds_off, kv_ld.results[1], .bf16, V);
                                                    in_r.close();
                                                }
                                            }
                                            b.barrier();

                                            // 3. Per-wave tiled attention: QK^T (dot2Bf16) -> 1 tile softmax -> PV (FMA)!
                                            var next_state: [3 * HPW]Value = undefined;
                                            inline for (0..HPW) |hi| {
                                                const cur_m = tloop.carried[3 * hi + 0];
                                                const cur_l = tloop.carried[3 * hi + 1];
                                                const cur_acc = tloop.carried[3 * hi + 2];

                                                var scores: [TILE_K]Value = undefined;
                                                var tile_max = cur_m;
                                                for (0..TILE_K) |ti| {
                                                    const t_i: i64 = @intCast(ti);
                                                    const k_vec = loadVec(b, k_lds_ptr, lane_v.add(t_i * cfg.head_size), .bf16, V);
                                                    const dot_s = waveSum(dotBf16Vec(b, q_vecs[hi], k_vec, V, cfg.use_fdot2), cfg.wave_size).mul(scale_ln2);
                                                    const s = valid_lds.at(t_i).ne(0).select(dot_s, neg_inf);
                                                    scores[ti] = s;
                                                    tile_max = tile_max.maxNum(s);
                                                }

                                                const next_m = tile_max.gt(neg_inf).select(tile_max, fzero);
                                                const alpha = b.exp2(cur_m.sub(next_m));
                                                var acc = cur_acc.mul(alpha.splat(V));
                                                var l_sum = cur_l.mul(alpha);

                                                for (0..TILE_K) |ti| {
                                                    const t_i: i64 = @intCast(ti);
                                                    const p = b.exp2(scores[ti].sub(next_m));
                                                    l_sum = l_sum.add(p);
                                                    const v_vec = loadVec(b, v_lds_ptr, lane_v.add(t_i * cfg.head_size), .bf16, V).to(.f32);
                                                    acc = b.fma(v_vec, p.splat(V), acc);
                                                }

                                                next_state[3 * hi + 0] = next_m;
                                                next_state[3 * hi + 1] = l_sum;
                                                next_state[3 * hi + 2] = acc;
                                            }
                                            tile_branch.yieldThen(next_state);
                                        }
                                        {
                                            tile_branch.yieldElse(tloop.carried);
                                        }
                                        b.barrier();
                                        tloop.yield(tile_branch.results);
                                    }

                                    // 4. Epilogue: 128-bit coalesced store!
                                    inline for (0..HPW) |hi| {
                                        const res_m = tloop.results[3 * hi + 0];
                                        const res_l = tloop.results[3 * hi + 1];
                                        const res_acc = tloop.results[3 * hi + 2];
                                        var valid_h = b.openIf(h_valid[hi]);
                                        {
                                            if (split_k) {
                                                const stats_off = query.mul(cfg.num_segments).add(segment).mul(cfg.num_query_heads).add(h_global[hi]);
                                                var l0 = b.openIf(lane.eq(0));
                                                {
                                                    a.segm_max.emitIter().addOffset(stats_off).ptrStore(res_m);
                                                    a.segm_expsum.emitIter().addOffset(stats_off).ptrStore(res_l);
                                                    l0.close();
                                                }
                                                var has_mass = b.openIf(res_l.gt(fzero));
                                                {
                                                    const o_off = query.mul(cfg.num_query_heads).add(h_global[hi]).mul(cfg.num_segments).add(segment).mul(cfg.head_size_padded).add(lane_v);
                                                    storeVec(b, out_ptr, o_off, res_acc, .f32, V);
                                                    has_mass.close();
                                                }
                                            } else {
                                                const inv_d = b.constant(.f32, 1.0).div(res_l.gt(fzero).select(res_l, b.constant(.f32, 1.0)));
                                                const out_v = res_acc.mul(inv_d.splat(V)).to(.bf16);
                                                const o_off = query.mul(cfg.query_strides[0]).add(h_global[hi].mul(cfg.query_strides[1])).add(lane_v);
                                                storeVec(b, out_ptr, o_off, out_v, .bf16, V);
                                            }
                                            valid_h.close();
                                        }
                                    }
                                },
                                else => unreachable,
                            }
                        },
                        else => unreachable,
                    }
                },
                else => unreachable,
            }
        }

        fn runGeneric(
            b: *Builder,
            cfg: Config,
            a: anytype,
            query: Value,
            seq: Value,
            seq_len: Value,
            kv_head: Value,
            segment: Value,
            segment_start: Value,
            partition: SparseSegments,
            threads: i64,
        ) void {
            _ = threads;
            const wave_sz: i64 = cfg.wave_size;
            const d_parts: usize = @intCast(std.math.divCeil(i64, cfg.head_size, wave_sz) catch unreachable);
            std.debug.assert(d_parts <= 16);

            const tid = b.threadId(.x).to(.i64);
            const wave_id = tid.divUnsigned(wave_sz);
            const lane = tid.remUnsigned(wave_sz);

            const q_ptr = a.query_ptr.emitIter();
            const k_ptr = a.key_ptr.emitIter();
            const v_ptr = a.value_ptr.emitIter();
            const idx_ptr = a.indices_ptr.emitIter();
            const bt_ptr = a.block_tables_ptr.emitIter();
            const out_ptr = a.output.emitIter();
            const sink_ptr = if (cfg.use_sinks) a.sink_ptr.emitIter() else undefined;

            const indices_row = query.mul(cfg.indices_strides[0]);
            const bt_row = seq.mul(cfg.block_table_stride);
            const k_kv_base = kv_head.mul(cfg.key_strides[2]);
            const v_kv_base = kv_head.mul(cfg.value_strides[2]);
            const fzero = b.constant(.f32, 0.0);
            const neg_inf = b.constant(.f32, -std.math.inf(f32));
            const scale_ln2 = b.constant(.f32, @as(f64, cfg.scale) * RCP_LN2);
            const rcp_ln2_v = b.constant(.f32, RCP_LN2);

            // Loop over heads assigned to this wave (runtime loop supports arbitrary hg!).
            var hloop = b.openFor(wave_id, b.constant(.i64, cfg.num_queries_per_kv), b.constant(.i64, cfg.waves_per_cta), .{});
            {
                const hg = kv_head.mul(cfg.num_queries_per_kv).add(hloop.iv);
                var q_reg: [16]Value = undefined;
                for (0..d_parts) |p| {
                    const d = lane.add(@as(i64, @intCast(p)) * wave_sz);
                    var ld_q = b.openIfElse(d.lt(cfg.head_size), .{fzero});
                    {
                        const q_off = query.mul(cfg.query_strides[0]).add(hg.mul(cfg.query_strides[1])).add(d.mul(cfg.query_strides[2]));
                        ld_q.yieldThen(.{q_ptr.addOffset(q_off).ptrLoad().to(.f32)});
                    }
                    {
                        ld_q.yieldElse(.{fzero});
                    }
                    q_reg[p] = ld_q.results[0];
                }

                var init_m = neg_inf;
                var init_l = fzero;
                if (cfg.use_sinks) {
                    var ls = b.openIfElse(segment.eq(0), .{ neg_inf, fzero });
                    {
                        ls.yieldThen(.{ sink_ptr.addOffset(hg).ptrLoad().mul(rcp_ln2_v), b.constant(.f32, 1.0) });
                    }
                    {
                        ls.yieldElse(.{ neg_inf, fzero });
                    }
                    init_m = ls.results[0];
                    init_l = ls.results[1];
                }

                // Carry (m, l, acc[0..d_parts-1]) via flat array of up to 18 values.
                const acc_vec_init = fzero.splat(@intCast(d_parts));
                var sloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, partition.span), b.constant(.i64, 1), .{ init_m, init_l, acc_vec_init });
                {
                    const sel = segment_start.add(sloop.iv);
                    var ld_p = b.openIfElse(sel.lt(cfg.indices_count), .{b.constant(.i64, -1)});
                    {
                        ld_p.yieldThen(.{idx_ptr.addOffset(indices_row.add(sel.mul(cfg.indices_strides[1]))).ptrLoad().to(.i64)});
                    }
                    {
                        ld_p.yieldElse(.{b.constant(.i64, -1)});
                    }
                    const pos = ld_p.results[0];
                    const vld = sel.lt(cfg.indices_count).bitAnd(pos.ge(0)).bitAnd(pos.lt(seq_len));
                    var step = b.openIfElse(vld, sloop.carried);
                    {
                        const p_idx = pos.divUnsigned(cfg.block_size);
                        const in_p = pos.remUnsigned(cfg.block_size);
                        const page = bt_ptr.addOffset(bt_row.add(p_idx)).ptrLoad().to(.i64);
                        const k_row = page.mul(cfg.key_strides[0]).add(in_p.mul(cfg.key_strides[1])).add(k_kv_base);
                        const v_row = page.mul(cfg.value_strides[0]).add(in_p.mul(cfg.value_strides[1])).add(v_kv_base);

                        var dot_acc = fzero;
                        for (0..d_parts) |p| {
                            const d = lane.add(@as(i64, @intCast(p)) * wave_sz);
                            var ld_k = b.openIfElse(d.lt(cfg.head_size), .{fzero});
                            {
                                ld_k.yieldThen(.{k_ptr.addOffset(k_row.add(d.mul(cfg.key_strides[3]))).ptrLoad().to(.f32)});
                            }
                            {
                                ld_k.yieldElse(.{fzero});
                            }
                            dot_acc = b.fma(q_reg[p], ld_k.results[0], dot_acc);
                        }
                        const s = waveSum(dot_acc, cfg.wave_size).mul(scale_ln2);
                        const next_m = sloop.carried[0].maxNum(s);
                        const alpha = b.exp2(sloop.carried[0].sub(next_m));
                        const p_w = b.exp2(s.sub(next_m));
                        const next_l = sloop.carried[1].mul(alpha).add(p_w);
                        var next_acc = sloop.carried[2].mul(alpha.splat(@intCast(d_parts)));
                        for (0..d_parts) |p| {
                            const d = lane.add(@as(i64, @intCast(p)) * wave_sz);
                            var ld_v = b.openIfElse(d.lt(cfg.head_size), .{fzero});
                            {
                                ld_v.yieldThen(.{v_ptr.addOffset(v_row.add(d.mul(cfg.value_strides[3]))).ptrLoad().to(.f32)});
                            }
                            {
                                ld_v.yieldElse(.{fzero});
                            }
                            next_acc = next_acc.insert(@intCast(p), b.fma(ld_v.results[0], p_w, next_acc.extract(@intCast(p))));
                        }
                        step.yieldThen(.{ next_m, next_l, next_acc });
                    }
                    {
                        step.yieldElse(sloop.carried);
                    }
                    sloop.yield(step.results);
                }

                const res_m = sloop.results[0];
                const res_l = sloop.results[1];
                const res_acc = sloop.results[2];

                if (split_k) {
                    const stats_off = query.mul(cfg.num_segments).add(segment).mul(cfg.num_query_heads).add(hg);
                    var l0 = b.openIf(lane.eq(0));
                    {
                        a.segm_max.emitIter().addOffset(stats_off).ptrStore(res_m);
                        a.segm_expsum.emitIter().addOffset(stats_off).ptrStore(res_l);
                        l0.close();
                    }
                    var has_mass = b.openIf(res_l.gt(fzero));
                    {
                        const base_o = query.mul(cfg.num_query_heads).add(hg).mul(cfg.num_segments).add(segment).mul(cfg.head_size_padded);
                        for (0..d_parts) |p| {
                            const d = lane.add(@as(i64, @intCast(p)) * wave_sz);
                            var in_d = b.openIf(d.lt(cfg.head_size));
                            {
                                out_ptr.addOffset(base_o.add(d)).ptrStore(res_acc.extract(@intCast(p)));
                                in_d.close();
                            }
                        }
                        has_mass.close();
                    }
                } else {
                    const inv_d = b.constant(.f32, 1.0).div(res_l.gt(fzero).select(res_l, b.constant(.f32, 1.0)));
                    const base_o = query.mul(cfg.query_strides[0]).add(hg.mul(cfg.query_strides[1]));
                    for (0..d_parts) |p| {
                        const d = lane.add(@as(i64, @intCast(p)) * wave_sz);
                        var in_d = b.openIf(d.lt(cfg.head_size));
                        {
                            out_ptr.addOffset(base_o.add(d.mul(cfg.query_strides[2]))).ptrStore(res_acc.extract(@intCast(p)).mul(inv_d).to(cfg.dtype));
                            in_d.close();
                        }
                    }
                }
                hloop.close();
            }
        }
    };
}

/// Parallel multi-wave split-KV reduction kernel (`fly_sparse_attention_reduce`).
/// For `waves_per_cta = 4` (`128` threads) and `dim_blocks = 2` (128 dims/block = 4 f32/lane):
///   - Each wave reduces `launched_segments / 4` segments in parallel with 128-bit vector loads.
///   - Final 4-wave sum uses a tiny `2 KB` LDS buffer + single `s_barrier`!
pub const SparseReducePtr = struct {
    pub const Config = struct {
        dtype: DType,
        num_seqs: i32,
        num_query_heads: i64,
        head_size: i64,
        head_size_padded: i64,
        num_segments: i64,
        launched_segments: i64,
        output_strides: [3]i64,
        wave_size: i32 = 32,
        waves_per_cta: i64 = 1,
        dim_blocks: i64 = 1,
    };

    pub const Kernel = fly.Kernel(Config, .{
        .name = "fly_sparse_attention_reduce",
        .inputs = &.{ "segm_output_ptr", "segm_max_ptr", "segm_expsum_ptr", "query_start_len_ptr" },
        .outputs = &.{"output"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Config) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        const a = Kernel.args(b);

        const query = b.blockId(.x).to(.i64);
        const head = b.blockId(.y).to(.i64);
        const dim_blk = b.blockId(.z).to(.i64);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);

        const active_queries = a.query_start_len_ptr.at(cfg.num_seqs).to(.i64);
        var active = b.openIf(query.lt(active_queries));
        {
            const segm_out_ptr = a.segm_output_ptr.emitIter();
            const segm_max_ptr = a.segm_max_ptr.emitIter();
            const segm_sum_ptr = a.segm_expsum_ptr.emitIter();
            const out_ptr = a.output.emitIter();

            const fzero = b.constant(.f32, 0.0);
            const neg_inf = b.constant(.f32, -std.math.inf(f32));

            const qh_base = query.mul(cfg.num_query_heads).add(head).mul(cfg.num_segments);
            const out_base = query.mul(cfg.output_strides[0]).add(head.mul(cfg.output_strides[1]));

            // 1. Fast 64-CU single-load LDS-cached parallel reduction (4 or 8 waves, only 2 barriers!).
            //    dim_per_blk == wave_sz (32 dims/block = 1 f32/lane -> 8 blocks/head = 64 blocks on B=1, H=8!)
            const dim_per_blk = @divTrunc(cfg.head_size, cfg.dim_blocks);
            if (cfg.output_strides[2] == 1 and
                @rem(cfg.head_size, cfg.dim_blocks) == 0 and
                dim_per_blk == wave_sz and
                (cfg.waves_per_cta == 4 or cfg.waves_per_cta == 8))
            {
                switch (cfg.waves_per_cta) {
                    inline 4, 8 => |W| {
                        const threads_i64: i64 = W * wave_sz;
                        const izero = b.constant(.i32, 0);
                        const ione = b.constant(.i32, 1);
                        const valid_lds = b.sharedArray(.i32, cfg.launched_segments, 16);
                        const sm_lds = b.sharedArray(.f32, cfg.launched_segments, 16);
                        const ss_lds = b.sharedArray(.f32, cfg.launched_segments, 16);
                        const wmax_lds = b.sharedArray(.f32, W, 16);
                        const denom_lds = b.sharedArray(.f32, W, 16);
                        const red_lds = b.sharedArray(.f32, W * wave_sz, 16);

                        // Load segm_max & segm_expsum ONCE across all W*32 threads + wave-reduce max!
                        var mloop = b.openFor(tid, b.constant(.i64, cfg.launched_segments), b.constant(.i64, threads_i64), .{neg_inf});
                        {
                            const s = mloop.iv;
                            const st_off = query.mul(cfg.num_segments).add(s).mul(cfg.num_query_heads).add(head);
                            const sm = segm_max_ptr.addOffset(st_off).ptrLoad();
                            const ss = segm_sum_ptr.addOffset(st_off).ptrLoad();
                            const is_v = ss.gt(fzero);
                            valid_lds.set(s, is_v.select(ione, izero));
                            sm_lds.set(s, sm);
                            ss_lds.set(s, ss);
                            mloop.yield(.{mloop.carried[0].maxNum(is_v.select(sm, neg_inf))});
                        }
                        const wmax = switch (cfg.wave_size) {
                            32 => mloop.results[0].waveReduce(.maxf, 32),
                            64 => mloop.results[0].waveReduce(.maxf, 64),
                            else => unreachable,
                        };
                        var l0_m = b.openIf(lane.eq(0));
                        {
                            wmax_lds.set(wave_id, wmax);
                            l0_m.close();
                        }
                        b.barrier();

                        var gmax = wmax_lds.at(0);
                        inline for (1..W) |wi| gmax = gmax.maxNum(wmax_lds.at(@as(i64, @intCast(wi))));
                        const safe_max = gmax.gt(neg_inf).select(gmax, fzero);

                        // Accumulate segm_output & denom in W-way parallel (only ~8 iters/wave for W=8!).
                        const d_off = dim_blk.mul(wave_sz).add(lane);
                        var aloop = b.openFor(wave_id, b.constant(.i64, cfg.launched_segments), b.constant(.i64, W), .{ fzero, fzero });
                        {
                            const s = aloop.iv;
                            var non_z = b.openIfElse(valid_lds.at(s).ne(0), aloop.carried);
                            {
                                const r = b.exp2(sm_lds.at(s).sub(safe_max));
                                const seg_base = qh_base.add(s).mul(cfg.head_size_padded);
                                const pv = segm_out_ptr.addOffset(seg_base.add(d_off)).ptrLoad();
                                non_z.yieldThen(.{
                                    b.fma(pv, r, aloop.carried[0]),
                                    b.fma(ss_lds.at(s), r, aloop.carried[1]),
                                });
                            }
                            {
                                non_z.yieldElse(aloop.carried);
                            }
                            aloop.yield(non_z.results);
                        }

                        red_lds.set(wave_id.mul(wave_sz).add(lane), aloop.results[0]);
                        var l0_d = b.openIf(lane.eq(0));
                        {
                            denom_lds.set(wave_id, aloop.results[1]);
                            l0_d.close();
                        }
                        b.barrier();

                        var w0 = b.openIf(wave_id.eq(0));
                        {
                            var denom = denom_lds.at(0);
                            var sum_v = red_lds.at(lane);
                            inline for (1..W) |wi| {
                                denom = denom.add(denom_lds.at(@as(i64, @intCast(wi))));
                                sum_v = sum_v.add(red_lds.at(lane.add(@as(i64, @intCast(wi)) * wave_sz)));
                            }
                            const inv_denom = b.constant(.f32, 1.0).div(denom.gt(fzero).select(denom, b.constant(.f32, 1.0)));
                            out_ptr.addOffset(out_base.add(d_off)).ptrStore(sum_v.mul(inv_denom).to(cfg.dtype));
                            w0.close();
                        }
                        active.close();
                        return;
                    },
                    else => unreachable,
                }
            }

            // General fallback: find global max & denominator across launched segments.
            var mloop = b.openFor(lane, b.constant(.i64, cfg.launched_segments), b.constant(.i64, wave_sz), .{neg_inf});
            {
                const s = mloop.iv;
                const st_off = query.mul(cfg.num_segments).add(s).mul(cfg.num_query_heads).add(head);
                const sm = segm_max_ptr.addOffset(st_off).ptrLoad();
                const ss = segm_sum_ptr.addOffset(st_off).ptrLoad();
                const cand = ss.gt(fzero).select(sm, neg_inf);
                mloop.yield(.{mloop.carried[0].maxNum(cand)});
            }
            const gmax = switch (cfg.wave_size) {
                32 => mloop.results[0].waveReduce(.maxf, 32),
                64 => mloop.results[0].waveReduce(.maxf, 64),
                else => unreachable,
            };
            const safe_max = gmax.gt(neg_inf).select(gmax, fzero);

            var dloop = b.openFor(lane, b.constant(.i64, cfg.launched_segments), b.constant(.i64, wave_sz), .{fzero});
            {
                const s = dloop.iv;
                const st_off = query.mul(cfg.num_segments).add(s).mul(cfg.num_query_heads).add(head);
                const sm = segm_max_ptr.addOffset(st_off).ptrLoad();
                const ss = segm_sum_ptr.addOffset(st_off).ptrLoad();
                const contrib = ss.gt(fzero).select(ss.mul(b.exp2(sm.sub(safe_max))), fzero);
                dloop.yield(.{dloop.carried[0].add(contrib)});
            }
            const denom = waveSum(dloop.results[0], cfg.wave_size);
            const inv_denom = b.constant(.f32, 1.0).div(denom.gt(fzero).select(denom, b.constant(.f32, 1.0)));

            if (cfg.output_strides[2] == 1 and
                @rem(cfg.head_size, cfg.dim_blocks) == 0 and
                dim_per_blk == wave_sz * 4 and
                (cfg.waves_per_cta == 1 or cfg.waves_per_cta == 4))
            {
                const d_off = dim_blk.mul(dim_per_blk).add(lane.mul(4));
                const zero4 = fzero.splat(4);

                var aloop = b.openFor(wave_id, b.constant(.i64, cfg.launched_segments), b.constant(.i64, cfg.waves_per_cta), .{zero4});
                {
                    const s = aloop.iv;
                    const st_off = query.mul(cfg.num_segments).add(s).mul(cfg.num_query_heads).add(head);
                    const ss = segm_sum_ptr.addOffset(st_off).ptrLoad();
                    var non_z = b.openIfElse(ss.gt(fzero), .{aloop.carried[0]});
                    {
                        const sm = segm_max_ptr.addOffset(st_off).ptrLoad();
                        const rescale4 = b.exp2(sm.sub(safe_max)).splat(4);
                        const seg_base = qh_base.add(s).mul(cfg.head_size_padded);
                        const pv = loadVec(b, segm_out_ptr, seg_base.add(d_off), .f32, 4);
                        non_z.yieldThen(.{b.fma(pv, rescale4, aloop.carried[0])});
                    }
                    {
                        non_z.yieldElse(.{aloop.carried[0]});
                    }
                    aloop.yield(.{non_z.results[0]});
                }

                if (cfg.waves_per_cta == 4) {
                    const red_lds = b.sharedArray(.f32, 4 * dim_per_blk, 16);
                    const red_lds_ptr = red_lds.emitIter();
                    const lane4 = lane.mul(4);
                    storeVec(b, red_lds_ptr, wave_id.mul(dim_per_blk).add(lane4), aloop.results[0], .f32, 4);
                    b.barrier();
                    var w0 = b.openIf(wave_id.eq(0));
                    {
                        const sum4 = loadVec(b, red_lds_ptr, lane4, .f32, 4)
                            .add(loadVec(b, red_lds_ptr, lane4.add(dim_per_blk), .f32, 4))
                            .add(loadVec(b, red_lds_ptr, lane4.add(2 * dim_per_blk), .f32, 4))
                            .add(loadVec(b, red_lds_ptr, lane4.add(3 * dim_per_blk), .f32, 4));
                        storeVec(b, out_ptr, out_base.add(d_off), sum4.mul(inv_denom.splat(4)).to(cfg.dtype), cfg.dtype, 4);
                        w0.close();
                    }
                } else {
                    storeVec(b, out_ptr, out_base.add(d_off), aloop.results[0].mul(inv_denom.splat(4)).to(cfg.dtype), cfg.dtype, 4);
                }
            } else {
                const d_parts: usize = @intCast(std.math.divCeil(i64, cfg.head_size, wave_sz) catch unreachable);
                var aloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, cfg.launched_segments), b.constant(.i64, 1), .{fzero.splat(@intCast(d_parts))});
                {
                    const s = aloop.iv;
                    const st_off = query.mul(cfg.num_segments).add(s).mul(cfg.num_query_heads).add(head);
                    const ss = segm_sum_ptr.addOffset(st_off).ptrLoad();
                    var non_z = b.openIfElse(ss.gt(fzero), aloop.carried);
                    {
                        const sm = segm_max_ptr.addOffset(st_off).ptrLoad();
                        const rescale = b.exp2(sm.sub(safe_max));
                        const seg_base = qh_base.add(s).mul(cfg.head_size_padded);
                        var acc = aloop.carried[0];
                        for (0..d_parts) |p| {
                            const d = lane.add(@as(i64, @intCast(p)) * wave_sz);
                            var in_d = b.openIfElse(d.lt(cfg.head_size), .{fzero});
                            {
                                in_d.yieldThen(.{segm_out_ptr.addOffset(seg_base.add(d)).ptrLoad()});
                            }
                            {
                                in_d.yieldElse(.{fzero});
                            }
                            acc = acc.insert(@intCast(p), b.fma(in_d.results[0], rescale, acc.extract(@intCast(p))));
                        }
                        non_z.yieldThen(.{acc});
                    }
                    {
                        non_z.yieldElse(aloop.carried);
                    }
                    aloop.yield(non_z.results);
                }
                for (0..d_parts) |p| {
                    const d = lane.add(@as(i64, @intCast(p)) * wave_sz);
                    var in_d = b.openIf(d.lt(cfg.head_size));
                    {
                        out_ptr.addOffset(out_base.add(d.mul(cfg.output_strides[2]))).ptrStore(aloop.results[0].extract(@intCast(p)).mul(inv_denom).to(cfg.dtype));
                        in_d.close();
                    }
                }
            }
            active.close();
        }
    }
};

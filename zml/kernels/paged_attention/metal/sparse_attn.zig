//! Metal sparse paged attention kernels (`.mask = .indices`):
//! - `SparseVecPaged` + `SparseVecPagedReduce`: vectorized fast path for
//!   head dimensions 32, 64, 128, 256, and 512 in `bf16` and `f16`, amortizing
//!   K/V loads across up to 4 query heads per KV head in registers and up to 2
//!   head-tiles per threadgroup in L1.
//! - `SparseGeneralPaged`: fallback for any other head dimension >= 1.

const std = @import("std");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const attention = @import("zml/kernels/attention/metal");

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Type = metal.Type;
const Value = metal.Value;

const flt_max = std.math.floatMax(f32);
const masked_score = attention.masked_score;
const log2e = attention.log2e;
const simd_width = attention.simd_width;
const max_splits_limit: i32 = 4 * simd_width;
const min_chunks_per_split: i32 = 2;
const min_auto_splits: i32 = 4;
const invalid_slot: u32 = std.math.maxInt(u32);
const max_hpt_limit: usize = 4;
const max_ni_limit: usize = 4;
const max_np_limit: usize = 4;
const max_general_unroll_chunks: usize = 16;

pub const Args: metal.Struct = .{ .name = "sparse_paged_args", .fields = &.{
    .{ .name = "num_heads", .type = .int },
    .{ .name = "n_kv", .type = .int },
    .{ .name = "max_blocks", .type = .int },
    .{ .name = "num_seqs", .type = .int },
    .{ .name = "topk", .type = .int },
    .{ .name = "scale", .type = .float },
} };

pub const HostArgs = extern struct {
    num_heads: i32,
    n_kv: i32,
    max_blocks: i32,
    num_seqs: i32,
    topk: i32,
    scale: f32,
};

pub const SparseLaunch = struct {
    /// Query heads processed simultaneously by one simdgroup (1..4).
    hpt: i32,
    /// Number of `hpt`-wide head tiles covering one KV head's GQA group.
    head_tiles: i32,
    /// Adjacent head-tiles packed into one threadgroup (1 or 2).
    tgs_heads: i32,
    /// Total split-K partitions across selection chunks (power of 2, 1..128).
    splits: i32,
    /// Splits packed into one threadgroup (`tgs_heads * splits_per_tg <= 8`).
    splits_per_tg: i32,
};

pub fn isFastHeadDim(head_dim: i32) bool {
    return switch (head_dim) {
        32, 64, 128, 256, 512 => true,
        else => false,
    };
}

/// Occupancy-aware launch sizing for `SparseVecPaged`.
/// Keeps `tgs_heads * splits_per_tg <= 8` (at most 256 threads per threadgroup)
/// for M1/M2 compatibility while scaling split-K for decode, speculative
/// verification, and prefill.
pub fn sparseLaunch(tokens: i32, hkv: i32, group: i32, head_dim: i32, topk: i32, cores: i32) SparseLaunch {
    std.debug.assert(tokens > 0 and hkv > 0 and group > 0 and topk > 0);
    const max_hpt: i32 = if (head_dim <= 256) 4 else 2;
    const head_tiles = @divFloor(group + max_hpt - 1, max_hpt);
    const hpt = @divFloor(group + head_tiles - 1, head_tiles);
    const tgs_heads: i32 = if (@rem(head_tiles, 2) == 0) 2 else 1;

    const chunks = @divFloor(topk + simd_width - 1, simd_width);
    const base_work: i64 = @as(i64, tokens) * @as(i64, hkv) * @as(i64, head_tiles);
    const target_sgs: i64 = @as(i64, @max(cores, 1)) * 8;
    const max_splits: i32 = @min(max_splits_limit, @divFloor(chunks, min_chunks_per_split));

    var splits: i32 = 1;
    if (max_splits >= min_auto_splits and base_work * @as(i64, min_auto_splits) <= target_sgs) {
        splits = min_auto_splits;
        while (splits * 2 <= max_splits and base_work * @as(i64, splits) < target_sgs) {
            splits *= 2;
        }
    }
    const splits_per_tg = @min(splits, @divFloor(8, tgs_heads));
    return .{
        .hpt = hpt,
        .head_tiles = head_tiles,
        .tgs_heads = tgs_heads,
        .splits = splits,
        .splits_per_tg = splits_per_tg,
    };
}

/// Binary searches `cu_seqlens_q[0..num_seqs]` for the largest sequence index
/// `seq` with `cu_seqlens_q[seq] <= r`, skipping empty sequences.
fn findSeqIdx(b: *Builder, cu_seqlens_q: Value, num_seqs: Value, r: Value) Value {
    const first_seq = b.local(.int, 0);
    const last_seq = b.local(.int, num_seqs.sub(1));
    var search = b.openLoop(.{});
    {
        search.body(first_seq.lt(last_seq));
    }
    {
        const mid = first_seq.add(last_seq).add(1).div(2);
        var half = b.openIfElse(cu_seqlens_q.load(mid).le(r), .{});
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
    return first_seq.rvalue();
}

const SinkInfo = struct {
    active: Value,
    log2: Value,
};

/// Loads a sink logit via integer bitcast so fast-math float ops never see
/// `-inf` (disabled sink) or `NaN`.
fn loadSinkLog2(b: *Builder, sinks: Value, rid: Value) SinkInfo {
    const bits = sinks.to(.uint).load(rid);
    const exp_mask = b.constant(.uint, 0x7F800000);
    // Finite iff exponent bits are not all 1s (excludes -inf, +inf, and NaN).
    const active = bits.bitAnd(exp_mask).ne(exp_mask);
    const safe_f32 = b.ternary(active, bits, b.constant(.uint, 0)).asType(.float);
    const clamped = b.clamp(safe_f32, -flt_max / 4.0, flt_max / 4.0);
    return .{
        .active = active,
        .log2 = clamped.mul(log2e),
    };
}

fn cacheElemOffsetFromSlot(b: *Builder, slot: Value, position_stride: i32) Value {
    return slot.to(.ulong).mul(b.constant(.ulong, @as(u64, @intCast(position_stride))));
}

fn lookupPhysicalSlot(b: *Builder, pt: Value, pos_lane: Value, valid_lane: Value, block_size: i32) Value {
    const safe_pos = b.ternary(valid_lane, pos_lane, b.constant(.int, 0)).to(.uint);
    const bs: u32 = @intCast(block_size);
    const bs_u = b.constant(.uint, bs);
    var slot_scope = b.openIfElse(valid_lane, .{.uint});
    {
        const page = if (std.math.isPowerOfTwo(bs))
            pt.load(safe_pos.shr(@as(u32, @ctz(bs)))).to(.uint)
        else
            pt.load(safe_pos.div(bs_u)).to(.uint);
        const in_page = if (std.math.isPowerOfTwo(bs))
            safe_pos.bitAnd(bs - 1)
        else
            safe_pos.rem(bs_u);
        const phys_slot = if (std.math.isPowerOfTwo(bs))
            page.shl(@as(u32, @ctz(bs))).bitOr(in_page)
        else
            page.mul(bs_u).add(in_page);
        slot_scope.yieldThen(.{phys_slot});
    }
    {
        slot_scope.yieldElse(.{b.constant(.uint, invalid_slot)});
    }
    return slot_scope.results[0];
}

/// Fast vectorized sparse paged attention kernel for `head_dim` in
/// `{32, 64, 128, 256, 512}` and `dtype` in `{.bfloat, .half}`.
pub const SparseVecPaged = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        block_size: i32,
        /// `n_kv * head_dim` elements.
        position_stride: i32,
        /// Query heads per KV head (`hg`).
        group: i32,
        /// Query heads processed in registers by one simdgroup.
        hpt: i32,
        /// Number of `hpt`-wide head tiles per KV head.
        head_tiles: i32,
        /// Head tiles packed per threadgroup (1 or 2).
        tgs_heads: i32,
        /// Number of split-K partitions (1 for single-pass).
        splits: i32,
        /// Reads FP32 sink logits `sinks[tokens, num_heads]`.
        sinks: bool = false,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "sparse_vec_paged",
        .inputs = &.{ "q", "k_cache", "v_cache", "indices", "block_tables", "seq_lens", "cu_seqlens_q", "sinks" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!isFastHeadDim(cfg.head_dim)) {
            std.debug.panic("sparse_vec_paged: head_dim {d} unsupported (32, 64, 128, 256 or 512)", .{cfg.head_dim});
        }
        switch (cfg.dtype.scalar) {
            .bfloat, .half => {},
            else => std.debug.panic("sparse_vec_paged: {s} unsupported (bfloat or half)", .{cfg.dtype.name()}),
        }
        std.debug.assert(cfg.block_size > 0);
        std.debug.assert(cfg.hpt >= 1 and cfg.hpt <= @as(i32, @intCast(max_hpt_limit)));
        std.debug.assert(cfg.head_tiles >= 1 and cfg.tgs_heads >= 1 and @rem(cfg.head_tiles, cfg.tgs_heads) == 0);
        std.debug.assert(cfg.splits >= 1 and cfg.splits <= max_splits_limit);

        const char_in: ArgSpec = .{ .buffer = .{ .type = .char, .const_ = true } };
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true } };
        const a = try b.declareArgs(.{
            .args = .{ .constant_struct = Args },
            .q = char_in,
            .k_cache = char_in,
            .v_cache = char_in,
            .indices = int_in,
            .block_tables = int_in,
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true } },
            .dst = .{ .buffer = .{ .type = .char } },
            .tgpig = .{ .threadgroup_position_in_grid = .uint3 },
            .tgpg = .{ .threadgroups_per_grid = .uint3 },
            .tiisg = .{ .thread_index_in_simdgroup = .ushort },
            .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
            .nsg = .{ .simdgroups_per_threadgroup = .ushort },
        });

        const VecT: Type = .vec(cfg.dtype.scalar, 4);
        const D = cfg.head_dim;
        const D4 = @divExact(D, 4);
        const NL = @min(D4, simd_width);
        const R = @divExact(simd_width, NL);
        const NI = @divExact(D4, NL);
        const C = simd_width;
        const BS = cfg.block_size;
        const PS = cfg.position_stride;
        const HPT = cfg.hpt;
        const HEAD_TILES = cfg.head_tiles;
        const TGS_H = cfg.tgs_heads;
        const HT_GROUPS = @divExact(HEAD_TILES, TGS_H);
        const NWG = cfg.splits;
        const has_head_tail = HEAD_TILES * HPT > cfg.group;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const group = b.constant(.int, cfg.group);
        const r = a.tgpig.at(2).to(.int);
        const tg_y = a.tgpig.at(1).to(.int);
        const ikv = tg_y.div(HT_GROUPS);
        const ht_in_kv = if (TGS_H == 1)
            tg_y.rem(HT_GROUPS)
        else
            tg_y.rem(HT_GROUPS).mul(TGS_H).add(a.sgitg.rem(TGS_H).to(.int));
        const h_base_in_group = ht_in_kv.mul(HPT);
        const q_head_base = ikv.mul(group).add(h_base_in_group);
        const iwg = if (NWG == 1)
            b.constant(.int, 0)
        else
            a.tgpig.at(0).to(.int).mul(a.nsg.div(TGS_H).to(.int)).add(a.sgitg.div(TGS_H).to(.int));
        const nrows = a.tgpg.at(2).to(.ulong).mul(num_heads.to(.uint));

        // Padding query rows: zero directly when NWG == 1; reducer zeroes them when NWG > 1.
        var padding = b.openIf(r.ge(a.cu_seqlens_q.load(a.args.field("num_seqs"))));
        {
            if (NWG == 1) {
                for (0..@intCast(HPT)) |hh| {
                    const h_off: i32 = @intCast(hh);
                    var valid_h = if (has_head_tail) b.openIf(h_base_in_group.add(h_off).lt(group)) else null;
                    {
                        const rid_h = r.to(.ulong).mul(num_heads.to(.uint)).add(q_head_base.add(h_off).to(.uint));
                        const dst4 = a.dst.to(VecT).add(rid_h.mul(b.constant(.ulong, D4)));
                        var loop = b.openFor(a.tiisg.to(.short), D4, simd_width);
                        {
                            dst4.store(loop.iv, b.constant(.float4, 0).to(VecT));
                            loop.close();
                        }
                        if (valid_h) |*scope| scope.close();
                    }
                }
            }
            b.return_();
            padding.close();
        }

        const seq_idx = findSeqIdx(b, a.cu_seqlens_q, a.args.field("num_seqs"), r);
        const kv_len = a.seq_lens.load(seq_idx);
        const topk = a.args.field("topk");
        const total_chunks = topk.add(C - 1).div(C);
        const live = if (NWG > 1)
            b.ternary(kv_len.le(0), b.constant(.int, 0), b.min(NWG, total_chunks))
        else
            b.constant(.int, 1);

        if (NWG > 1) {
            b.returnIf(iwg.ge(live));
        }

        const pt = a.block_tables.add(seq_idx.to(.ulong).mul(a.args.field("max_blocks").to(.uint)));
        const k_cache = a.k_cache.add(ikv.to(.ulong).mul(b.constant(.ulong, @as(u64, @intCast(D)) * 2)));
        const v_cache = a.v_cache.add(ikv.to(.ulong).mul(b.constant(.ulong, @as(u64, @intCast(D)) * 2)));
        const indices_row = a.indices.add(r.to(.ulong).mul(topk.to(.uint)));

        const lane = if (R == 1) a.tiisg else a.tiisg.rem(NL);
        const sub = if (R == 1) b.constant(.int, 0) else a.tiisg.div(NL).to(.int);

        // Hold per-head Q, O, M, and S in individual locals so mem2reg always
        // promotes them to registers even with -disable-loop-unrolling.
        const sinked = cfg.sinks and NWG == 1;
        var qr: [max_hpt_limit][max_ni_limit]Value = undefined;
        var o: [max_hpt_limit][max_ni_limit]Value = undefined;
        var M: [max_hpt_limit]Value = undefined;
        var S: [max_hpt_limit]Value = undefined;
        for (0..@intCast(HPT)) |hh| {
            for (0..@intCast(NI)) |ii| {
                qr[hh][ii] = b.local(.float4, b.constant(.float4, 0));
                o[hh][ii] = b.local(.float4, b.constant(.float4, 0));
            }
            M[hh] = b.local(.float, masked_score);
            S[hh] = b.local(.float, 0.0);

            const h_off: i32 = @intCast(hh);
            const rid_h = r.to(.ulong).mul(num_heads.to(.uint)).add(q_head_base.add(h_off).to(.uint));
            var valid_h = if (has_head_tail) b.openIf(h_base_in_group.add(h_off).lt(group)) else null;
            {
                const q4 = a.q.add(rid_h.mul(b.constant(.ulong, @as(u64, @intCast(D)) * 2))).to(VecT).add(lane);
                for (0..@intCast(NI)) |ii| {
                    qr[hh][ii].assign(q4.load(@as(i32, @intCast(ii)) * NL).to(.float4));
                }
                if (sinked) {
                    const sink_info = loadSinkLog2(b, a.sinks, rid_h);
                    M[hh].assign(b.ternary(sink_info.active, sink_info.log2, b.constant(.float, masked_score)));
                    S[hh].assign(b.ternary(sink_info.active, b.constant(.float, 1.0), b.constant(.float, 0.0)));
                }
                if (valid_h) |*scope| scope.close();
            }
        }

        const scale_log2 = a.args.field("scale").mul(log2e);

        var has_kv = if (NWG == 1) b.openIf(kv_len.gt(0)) else null;
        {
            const ic0 = b.local(.int, iwg);
            var blocks = b.openLoop(.{});
            {
                blocks.body(ic0.lt(total_chunks));
            }
            {
                // 1. Coalesced 32-lane load of selection indices.
                const ic = ic0.mul(C);
                const slot_idx = ic.add(a.tiisg.to(.int));
                var pos_scope = b.openIfElse(slot_idx.lt(topk), .{.int});
                {
                    pos_scope.yieldThen(.{indices_row.load(slot_idx)});
                }
                {
                    pos_scope.yieldElse(.{b.constant(.int, -1)});
                }
                const pos_lane = pos_scope.results[0];
                const valid_lane = pos_lane.ge(0).bitAnd(pos_lane.lt(kv_len));

                // 2. Skip completely invalid tiles in 2 cycles.
                var any_valid = b.openIf(b.simdAny(valid_lane));
                {
                    // 3. Once-per-tile parallel page-table lookup packed into one u32 slot
                    // (`invalid_slot` for invalid lanes), cutting broadcasts from 6 to 2 per slot.
                    const slot_lane = lookupPhysicalSlot(b, pt, pos_lane, valid_lane, BS);

                    // 4. QK loop: load K once per valid slot and dot against all HPT query heads.
                    var s: [max_hpt_limit]Value = undefined;
                    for (0..@intCast(HPT)) |hh| s[hh] = b.local(.float, 0.0);

                    var qk = b.openForOpts(b.constant(.short, 0), @divExact(C, R), 1, full);
                    {
                        const cc = qk.iv;
                        if (R == 1) {
                            const cc_u = cc.to(.ushort);
                            const phys_slot = b.simdBroadcast(slot_lane, cc_u);
                            // Uniform across the simdgroup when R == 1.
                            var do_k = b.openIf(phys_slot.ne(invalid_slot));
                            {
                                const elem_off = cacheElemOffsetFromSlot(b, phys_slot, PS);
                                const pk4 = k_cache.add(elem_off.mul(2)).to(VecT).add(lane);
                                var k_reg: [max_ni_limit]Value = undefined;
                                for (0..@intCast(NI)) |ii| {
                                    k_reg[ii] = pk4.load(@as(i32, @intCast(ii)) * NL).to(.float4);
                                }
                                for (0..@intCast(HPT)) |hh| {
                                    var d = b.dot(k_reg[0], qr[hh][0]);
                                    for (1..@intCast(NI)) |ii| {
                                        d = d.add(b.dot(k_reg[ii], qr[hh][ii]));
                                    }
                                    const sum_d = b.simdSum(d);
                                    s[hh].assign(b.ternary(a.tiisg.to(.short).eq(cc), sum_d, s[hh].rvalue()));
                                }
                                do_k.close();
                            }
                        } else {
                            // R > 1 (D == 32 or D == 64 -> NI == 1): keep shuffles outside per-subgroup branch.
                            const row = cc.to(.int).mul(R).add(sub);
                            const phys_slot = b.simdShuffle(slot_lane, row);
                            const valid_slot = phys_slot.ne(invalid_slot);
                            var any_slot = b.openIf(b.simdAny(valid_slot));
                            {
                                var k_scope = b.openIfElse(valid_slot, .{.float4});
                                {
                                    const elem_off = cacheElemOffsetFromSlot(b, phys_slot, PS);
                                    const pk4 = k_cache.add(elem_off.mul(2)).to(VecT).add(lane);
                                    k_scope.yieldThen(.{pk4.load(0).to(.float4)});
                                }
                                {
                                    k_scope.yieldElse(.{b.constant(.float4, 0)});
                                }
                                const k0 = k_scope.results[0];
                                for (0..@intCast(HPT)) |hh| {
                                    var x = b.dot(k0, qr[hh][0]);
                                    var mask: i32 = 1;
                                    while (mask < NL) : (mask *= 2) {
                                        x = x.add(b.simdShuffleXor(x, b.constant(.ushort, mask)));
                                    }
                                    const t = b.simdShuffle(x, a.tiisg.rem(R).mul(NL));
                                    s[hh].assign(b.ternary(a.tiisg.div(R).to(.short).eq(cc), t, s[hh].rvalue()));
                                }
                                any_slot.close();
                            }
                        }
                        qk.close();
                    }

                    // 5. Fast-math-safe log2 online softmax per head.
                    var vs: [max_hpt_limit]Value = undefined;
                    for (0..@intCast(HPT)) |hh| {
                        const logit = s[hh].mul(scale_log2);
                        const score = b.ternary(valid_lane, logit, b.constant(.float, masked_score));
                        const tile_max = b.simdMax(score);
                        const m_old = M[hh].rvalue();
                        const has_prev = S[hh].gt(0.0);
                        const m_new = b.ternary(has_prev, b.max(m_old, tile_max), tile_max);
                        // Keep all exp2 arguments <= 0 and finite even on masked lanes.
                        const m_diff = b.ternary(has_prev, m_old.sub(m_new), b.constant(.float, 0.0));
                        const ms = b.ternary(has_prev, b.fast().exp2(m_diff), b.constant(.float, 0.0));
                        const diff = b.ternary(valid_lane, logit.sub(m_new), b.constant(.float, 0.0));
                        const w = b.ternary(valid_lane, b.fast().exp2(diff), b.constant(.float, 0.0));
                        M[hh].assign(m_new);
                        S[hh].assign(S[hh].mul(ms).add(b.simdSum(w)));
                        for (0..@intCast(NI)) |ii| {
                            o[hh][ii].assign(o[hh][ii].mul(ms));
                        }
                        vs[hh] = w;
                    }

                    // 6. PV loop: reuse slot register; load V once for all HPT heads.
                    var pv = b.openForOpts(b.constant(.short, 0), @divExact(C, R), 1, full);
                    {
                        const cc = pv.iv;
                        if (R == 1) {
                            const cc_u = cc.to(.ushort);
                            const phys_slot = b.simdBroadcast(slot_lane, cc_u);
                            var do_v = b.openIf(phys_slot.ne(invalid_slot));
                            {
                                const elem_off = cacheElemOffsetFromSlot(b, phys_slot, PS);
                                const pv4 = v_cache.add(elem_off.mul(2)).to(VecT).add(lane);
                                var v_reg: [max_ni_limit]Value = undefined;
                                for (0..@intCast(NI)) |ii| {
                                    v_reg[ii] = pv4.load(@as(i32, @intCast(ii)) * NL).to(.float4);
                                }
                                for (0..@intCast(HPT)) |hh| {
                                    const w = b.vec(.float4, .{b.simdBroadcast(vs[hh], cc_u)});
                                    for (0..@intCast(NI)) |ii| {
                                        o[hh][ii].assign(b.fma(v_reg[ii], w, o[hh][ii].rvalue()));
                                    }
                                }
                                do_v.close();
                            }
                        } else {
                            const row = cc.to(.int).mul(R).add(sub);
                            const phys_slot = b.simdShuffle(slot_lane, row);
                            const valid_slot = phys_slot.ne(invalid_slot);
                            var any_slot = b.openIf(b.simdAny(valid_slot));
                            {
                                var w_heads: [max_hpt_limit]Value = undefined;
                                for (0..@intCast(HPT)) |hh| {
                                    w_heads[hh] = b.vec(.float4, .{b.simdShuffle(vs[hh], row)});
                                }
                                var do_v = b.openIf(valid_slot);
                                {
                                    const elem_off = cacheElemOffsetFromSlot(b, phys_slot, PS);
                                    const pv4 = v_cache.add(elem_off.mul(2)).to(VecT).add(lane);
                                    const v0 = pv4.load(0).to(.float4);
                                    for (0..@intCast(HPT)) |hh| {
                                        o[hh][0].assign(b.fma(v0, w_heads[hh], o[hh][0].rvalue()));
                                    }
                                    do_v.close();
                                }
                                any_slot.close();
                            }
                        }
                        pv.close();
                    }

                    any_valid.close();
                }

                blocks.next();
                ic0.assign(ic0.add(live));
                blocks.close();
            }
            if (has_kv) |*scope| scope.close();
        }

        // Cross-subgroup output reduction when R > 1.
        if (R > 1) {
            var mask: i32 = NL;
            while (mask < simd_width) : (mask *= 2) {
                for (0..@intCast(HPT)) |hh| {
                    o[hh][0].assign(o[hh][0].add(b.simdShuffleXor(o[hh][0].rvalue(), b.constant(.ushort, mask))));
                }
            }
        }

        var first = if (R > 1) b.openIf(sub.eq(0)) else null;
        for (0..@intCast(HPT)) |hh| {
            const h_off: i32 = @intCast(hh);
            var valid_h = if (has_head_tail) b.openIf(h_base_in_group.add(h_off).lt(group)) else null;
            {
                const rid_h = r.to(.ulong).mul(num_heads.to(.uint)).add(q_head_base.add(h_off).to(.uint));
                if (NWG == 1) {
                    const has_mass = S[hh].gt(0.0);
                    const safe_s = b.ternary(has_mass, S[hh], b.constant(.float, 1.0));
                    const inv_sum = b.ternary(has_mass, b.lift(1.0).div(safe_s), b.constant(.float, 0.0));
                    const dst4 = a.dst.to(VecT).add(rid_h.mul(b.constant(.ulong, D4))).add(lane);
                    for (0..@intCast(NI)) |ii| {
                        dst4.store(@as(i32, @intCast(ii)) * NL, o[hh][ii].mul(inv_sum).to(VecT));
                    }
                } else {
                    // [rows][D4][splits] float4 partials, then [rows][splits] (S, M_log2).
                    // Empty splits skip partial numerator writes; reducer checks Sj > 0.
                    var nonempty = b.openIf(S[hh].gt(0.0));
                    {
                        const dst4 = a.dst.to(.float4).add(rid_h.mul(b.constant(.ulong, @as(u64, @intCast(D4)) * @as(u64, @intCast(NWG)))));
                        for (0..@intCast(NI)) |ii| {
                            const i = lane.to(.int).add(@as(i32, @intCast(ii)) * NL);
                            dst4.store(i.mul(NWG).add(iwg), o[hh][ii]);
                        }
                        nonempty.close();
                    }
                    var lane0 = b.openIf(a.tiisg.eq(0));
                    {
                        const stats_base = nrows.mul(b.constant(.ulong, @as(u64, @intCast(D)) * @as(u64, @intCast(NWG))))
                            .add(rid_h.mul(b.constant(.ulong, @as(u64, @intCast(2 * NWG)))));
                        const dst1 = a.dst.to(.float).add(stats_base);
                        dst1.store(b.lift(2).mul(iwg), S[hh]);
                        dst1.store(b.lift(2).mul(iwg).add(1), M[hh]);
                        lane0.close();
                    }
                }
                if (valid_h) |*scope| scope.close();
            }
        }
        if (first) |*scope| scope.close();
    }
};

/// Zero-smem parallel reducer merging `SparseVecPaged` split partials.
pub const SparseVecPagedReduce = struct {
    pub const Cfg = struct {
        dtype: Type,
        splits: i32,
        head_dim: i32,
        sinks: bool = false,
    };

    pub const simdgroups: i32 = 8;

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "sparse_vec_paged_reduce",
        .inputs = &.{ "htmp", "seq_lens", "cu_seqlens_q", "sinks" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!isFastHeadDim(cfg.head_dim)) {
            std.debug.panic("sparse_vec_paged_reduce: head_dim {d} unsupported", .{cfg.head_dim});
        }
        switch (cfg.dtype.scalar) {
            .bfloat, .half => {},
            else => std.debug.panic("sparse_vec_paged_reduce: {s} unsupported (bfloat or half)", .{cfg.dtype.name()}),
        }
        const NWG = cfg.splits;
        if (NWG < 2 or NWG > max_splits_limit) {
            std.debug.panic("sparse_vec_paged_reduce: splits {d} out of range [2, {d}]", .{ NWG, max_splits_limit });
        }

        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true } };
        const a = try b.declareArgs(.{
            .args = .{ .constant_struct = Args },
            .htmp = .{ .buffer = .{ .type = .char, .const_ = true } },
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true } },
            .dst = .{ .buffer = .{ .type = .char } },
            .tgpig = .{ .threadgroup_position_in_grid = .uint2 },
            .tgpg = .{ .threadgroups_per_grid = .uint2 },
            .tiisg = .{ .thread_index_in_simdgroup = .ushort },
            .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
        });

        const VecT: Type = .vec(cfg.dtype.scalar, 4);
        const NP = @divFloor(NWG + simd_width - 1, simd_width);
        const DV = cfg.head_dim;
        const DV4 = @divExact(DV, 4);

        const rid = a.tgpig.at(0).to(.ulong);
        const r = a.tgpig.at(0).div(a.args.field("num_heads").to(.uint)).to(.int);
        const i = a.tgpig.at(1).to(.int).mul(simdgroups).add(a.sgitg.to(.int));
        const dst4 = a.dst.to(VecT).add(rid.mul(b.constant(.ulong, DV4)));

        const total_chunks = a.args.field("topk").add(simd_width - 1).div(simd_width);
        const live = b.local(.int, 0);
        var real = b.openIf(r.lt(a.cu_seqlens_q.load(a.args.field("num_seqs"))));
        {
            const seq_idx = findSeqIdx(b, a.cu_seqlens_q, a.args.field("num_seqs"), r);
            const kv_len = a.seq_lens.load(seq_idx);
            live.assign(b.ternary(kv_len.le(0), b.constant(.int, 0), b.min(NWG, total_chunks)));
            real.close();
        }
        var empty = b.openIf(live.le(0));
        {
            var lane0 = b.openIf(a.tiisg.eq(0));
            {
                dst4.store(i, b.constant(.float4, 0).to(VecT));
                lane0.close();
            }
            b.return_();
            empty.close();
        }

        const stats_base = a.tgpg.at(0).to(.ulong).mul(b.constant(.ulong, @as(u64, @intCast(DV)) * @as(u64, @intCast(NWG))))
            .add(rid.mul(b.constant(.ulong, @as(u64, @intCast(2 * NWG)))));
        const ss = a.htmp.to(.float).add(stats_base);

        var Mj: [max_np_limit]Value = undefined;
        var Sj: [max_np_limit]Value = undefined;
        var has_j: [max_np_limit]Value = undefined;
        var has_lane = b.constant(.bool, false);
        var mx = b.constant(.float, masked_score);
        for (0..@intCast(NP)) |j| {
            const idx = a.tiisg.to(.int).add(@as(i32, @intCast(j)) * simd_width);
            var load_s = b.openIfElse(idx.lt(live), .{.float});
            {
                load_s.yieldThen(.{ss.load(idx.mul(2))});
            }
            {
                load_s.yieldElse(.{b.constant(.float, 0.0)});
            }
            const sj = load_s.results[0];
            const ok = sj.gt(0.0);
            var load_m = b.openIfElse(ok, .{.float});
            {
                load_m.yieldThen(.{ss.load(idx.mul(2).add(1))});
            }
            {
                load_m.yieldElse(.{b.constant(.float, masked_score)});
            }
            const mj = load_m.results[0];
            Sj[j] = sj;
            Mj[j] = mj;
            has_j[j] = ok;
            mx = b.ternary(ok, b.ternary(has_lane, b.max(mx, mj), mj), mx);
            has_lane = has_lane.bitOr(ok);
        }

        // If every live split was empty, the numerator is zero regardless of sink.
        var no_splits = b.openIf(b.simdAny(has_lane).eq(false));
        {
            var lane0 = b.openIf(a.tiisg.eq(0));
            {
                dst4.store(i, b.constant(.float4, 0).to(VecT));
                lane0.close();
            }
            b.return_();
            no_splits.close();
        }

        const split_m = b.simdMax(mx);
        var m = split_m;
        var sink_active = b.constant(.bool, false);
        var sink_log2 = b.constant(.float, 0.0);
        if (cfg.sinks) {
            const sink_info = loadSinkLog2(b, a.sinks, rid);
            sink_active = sink_info.active;
            sink_log2 = sink_info.log2;
            m = b.ternary(sink_active, b.max(split_m, sink_log2), split_m);
        }

        var Wj: [max_np_limit]Value = undefined;
        var sum = b.constant(.float, 0.0);
        for (0..@intCast(NP)) |j| {
            const diff = b.ternary(has_j[j], Mj[j].sub(m), b.constant(.float, 0.0));
            const w = b.ternary(has_j[j], b.fast().exp2(diff), b.constant(.float, 0.0));
            Wj[j] = w;
            sum = sum.add(Sj[j].mul(w));
        }
        var S = b.simdSum(sum);
        if (cfg.sinks) {
            const sink_diff = b.ternary(sink_active, sink_log2.sub(m), b.constant(.float, 0.0));
            const sink_w = b.ternary(sink_active, b.fast().exp2(sink_diff), b.constant(.float, 0.0));
            S = S.add(sink_w);
        }
        const has_mass = S.gt(0.0);
        const safe_s = b.ternary(has_mass, S, b.constant(.float, 1.0));
        const inv_sum = b.ternary(has_mass, b.lift(1.0).div(safe_s), b.constant(.float, 0.0));

        const htmp4 = a.htmp.to(.float4).add(rid.mul(b.constant(.ulong, @as(u64, @intCast(DV4)) * @as(u64, @intCast(NWG)))));
        const acc = b.local(.float4, b.constant(.float4, 0));
        for (0..@intCast(NP)) |j| {
            const idx = a.tiisg.to(.int).add(@as(i32, @intCast(j)) * simd_width);
            var ok = b.openIf(has_j[j]);
            {
                acc.assign(b.fma(htmp4.load(i.mul(NWG).add(idx)), b.vec(.float4, .{Wj[j]}), acc.rvalue()));
                ok.close();
            }
        }
        const v = b.simdSum(acc.rvalue());
        var lane0 = b.openIf(a.tiisg.eq(0));
        {
            dst4.store(i, v.mul(inv_sum).to(VecT));
            lane0.close();
        }
    }
};

/// General sparse paged attention fallback for any `head_dim >= 1` not covered
/// by `SparseVecPaged` (e.g., 1, 33, 96, 192).
pub const SparseGeneralPaged = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        block_size: i32,
        /// `n_kv * head_dim` elements.
        position_stride: i32,
        sinks: bool = false,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "sparse_general_paged",
        .inputs = &.{ "q", "k_cache", "v_cache", "indices", "block_tables", "seq_lens", "cu_seqlens_q", "sinks" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (cfg.head_dim <= 0) std.debug.panic("sparse_general_paged: head_dim must be positive, got {d}", .{cfg.head_dim});
        switch (cfg.dtype.scalar) {
            .bfloat, .half => {},
            else => std.debug.panic("sparse_general_paged: {s} unsupported (bfloat or half)", .{cfg.dtype.name()}),
        }
        std.debug.assert(cfg.block_size > 0);

        const data_in: ArgSpec = .{ .buffer = .{ .type = cfg.dtype, .const_ = true } };
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true } };
        const a = try b.declareArgs(.{
            .args = .{ .constant_struct = Args },
            .q = data_in,
            .k_cache = data_in,
            .v_cache = data_in,
            .indices = int_in,
            .block_tables = int_in,
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true } },
            .dst = .{ .buffer = .{ .type = cfg.dtype } },
            .tgpig = .{ .threadgroup_position_in_grid = .uint3 },
            .tiisg = .{ .thread_index_in_simdgroup = .ushort },
        });

        const T = cfg.dtype;
        const D = cfg.head_dim;
        const BS = cfg.block_size;
        const PS = cfg.position_stride;
        const chunks: usize = @intCast(@divFloor(D + simd_width - 1, simd_width));
        const unroll_regs = chunks <= max_general_unroll_chunks;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const group = num_heads.div(a.args.field("n_kv"));
        const r = a.tgpig.at(0).to(.int);
        const h = a.tgpig.at(1).to(.int);
        const ikv = h.div(group);
        const lane = a.tiisg.to(.int);
        const rid = r.to(.ulong).mul(num_heads.to(.uint)).add(h.to(.uint));
        const dst_row = a.dst.add(rid.mul(b.constant(.ulong, D)));

        // Zero padding query rows and exit before touching q or caches.
        var padding = b.openIf(r.ge(a.cu_seqlens_q.load(a.args.field("num_seqs"))));
        {
            var z = b.openFor(lane, D, simd_width);
            {
                dst_row.store(z.iv, b.constant(T, 0));
                z.close();
            }
            b.return_();
            padding.close();
        }

        const seq_idx = findSeqIdx(b, a.cu_seqlens_q, a.args.field("num_seqs"), r);
        const kv_len = a.seq_lens.load(seq_idx);
        var no_kv = b.openIf(kv_len.le(0));
        {
            var z = b.openFor(lane, D, simd_width);
            {
                dst_row.store(z.iv, b.constant(T, 0));
                z.close();
            }
            b.return_();
            no_kv.close();
        }

        const topk = a.args.field("topk");
        const pt = a.block_tables.add(seq_idx.to(.ulong).mul(a.args.field("max_blocks").to(.uint)));
        const k_base = a.k_cache.add(ikv.to(.ulong).mul(b.constant(.ulong, D)));
        const v_base = a.v_cache.add(ikv.to(.ulong).mul(b.constant(.ulong, D)));
        const indices_row = a.indices.add(r.to(.ulong).mul(topk.to(.uint)));
        const q_row = a.q.add(rid.mul(b.constant(.ulong, D)));

        // Keep register storage fully promoted for head_dim <= 512.
        var q_locals: [max_general_unroll_chunks]Value = undefined;
        var o_locals: [max_general_unroll_chunks]Value = undefined;
        const q_arr = if (!unroll_regs) b.array(.float, @intCast(chunks)) else undefined;
        const o_arr = if (!unroll_regs) b.array(.float, @intCast(chunks)) else undefined;

        if (unroll_regs) {
            for (0..chunks) |c| {
                const dim = lane.add(@as(i32, @intCast(c)) * simd_width);
                const full_chunk = (@as(i32, @intCast(c + 1)) * simd_width) <= D;
                if (full_chunk) {
                    q_locals[c] = q_row.load(dim).to(.float);
                } else {
                    var q_scope = b.openIfElse(dim.lt(D), .{.float});
                    {
                        q_scope.yieldThen(.{q_row.load(dim).to(.float)});
                    }
                    {
                        q_scope.yieldElse(.{b.constant(.float, 0.0)});
                    }
                    q_locals[c] = q_scope.results[0];
                }
                o_locals[c] = b.local(.float, 0.0);
            }
        } else {
            var init = b.openForOpts(b.constant(.int, 0), @as(i32, @intCast(chunks)), 1, full);
            {
                const dim = lane.add(init.iv.mul(simd_width));
                var q_scope = b.openIfElse(dim.lt(D), .{.float});
                {
                    q_scope.yieldThen(.{q_row.load(dim).to(.float)});
                }
                {
                    q_scope.yieldElse(.{b.constant(.float, 0.0)});
                }
                q_arr.store(init.iv, q_scope.results[0]);
                o_arr.store(init.iv, b.constant(.float, 0.0));
                init.close();
            }
        }

        const M = b.local(.float, masked_score);
        const S = b.local(.float, 0.0);
        if (cfg.sinks) {
            const sink_info = loadSinkLog2(b, a.sinks, rid);
            M.assign(b.ternary(sink_info.active, sink_info.log2, b.constant(.float, masked_score)));
            S.assign(b.ternary(sink_info.active, b.constant(.float, 1.0), b.constant(.float, 0.0)));
        }

        const scale_log2 = a.args.field("scale").mul(log2e);

        var tiles = b.openFor(b.constant(.int, 0), topk, simd_width);
        {
            const slot_idx = tiles.iv.add(lane);
            var pos_scope = b.openIfElse(slot_idx.lt(topk), .{.int});
            {
                pos_scope.yieldThen(.{indices_row.load(slot_idx)});
            }
            {
                pos_scope.yieldElse(.{b.constant(.int, -1)});
            }
            const pos_lane = pos_scope.results[0];
            const valid_lane = pos_lane.ge(0).bitAnd(pos_lane.lt(kv_len));

            var any_valid = b.openIf(b.simdAny(valid_lane));
            {
                const slot_lane = lookupPhysicalSlot(b, pt, pos_lane, valid_lane, BS);

                const s = b.local(.float, 0.0);
                var qk = b.openForOpts(b.constant(.short, 0), simd_width, 1, full);
                {
                    const cc = qk.iv;
                    const cc_u = cc.to(.ushort);
                    const phys_slot = b.simdBroadcast(slot_lane, cc_u);
                    var do_k = b.openIf(phys_slot.ne(invalid_slot));
                    {
                        const k_row = k_base.add(cacheElemOffsetFromSlot(b, phys_slot, PS));
                        const d = b.local(.float, 0.0);
                        if (unroll_regs) {
                            for (0..chunks) |c| {
                                const dim = lane.add(@as(i32, @intCast(c)) * simd_width);
                                const full_chunk = (@as(i32, @intCast(c + 1)) * simd_width) <= D;
                                if (full_chunk) {
                                    d.assign(b.fma(q_locals[c], k_row.load(dim).to(.float), d.rvalue()));
                                } else {
                                    var in_d = b.openIf(dim.lt(D));
                                    {
                                        d.assign(b.fma(q_locals[c], k_row.load(dim).to(.float), d.rvalue()));
                                        in_d.close();
                                    }
                                }
                            }
                        } else {
                            var dims = b.openForOpts(b.constant(.int, 0), @as(i32, @intCast(chunks)), 1, full);
                            {
                                const dim = lane.add(dims.iv.mul(simd_width));
                                var in_d = b.openIf(dim.lt(D));
                                {
                                    d.assign(b.fma(q_arr.load(dims.iv), k_row.load(dim).to(.float), d.rvalue()));
                                    in_d.close();
                                }
                                dims.close();
                            }
                        }
                        const sum_d = b.simdSum(d.rvalue());
                        s.assign(b.ternary(a.tiisg.to(.short).eq(cc), sum_d, s.rvalue()));
                        do_k.close();
                    }
                    qk.close();
                }

                const logit = s.mul(scale_log2);
                const score = b.ternary(valid_lane, logit, b.constant(.float, masked_score));
                const tile_max = b.simdMax(score);
                const m_old = M.rvalue();
                const has_prev = S.gt(0.0);
                const m_new = b.ternary(has_prev, b.max(m_old, tile_max), tile_max);
                const m_diff = b.ternary(has_prev, m_old.sub(m_new), b.constant(.float, 0.0));
                const ms = b.ternary(has_prev, b.fast().exp2(m_diff), b.constant(.float, 0.0));
                const diff = b.ternary(valid_lane, logit.sub(m_new), b.constant(.float, 0.0));
                const w = b.ternary(valid_lane, b.fast().exp2(diff), b.constant(.float, 0.0));
                M.assign(m_new);
                S.assign(S.mul(ms).add(b.simdSum(w)));

                if (unroll_regs) {
                    for (0..chunks) |c| o_locals[c].assign(o_locals[c].mul(ms));
                } else {
                    var rescale = b.openForOpts(b.constant(.int, 0), @as(i32, @intCast(chunks)), 1, full);
                    {
                        o_arr.store(rescale.iv, o_arr.load(rescale.iv).mul(ms));
                        rescale.close();
                    }
                }

                var pv = b.openForOpts(b.constant(.short, 0), simd_width, 1, full);
                {
                    const cc = pv.iv;
                    const cc_u = cc.to(.ushort);
                    const phys_slot = b.simdBroadcast(slot_lane, cc_u);
                    var do_v = b.openIf(phys_slot.ne(invalid_slot));
                    {
                        const v_row = v_base.add(cacheElemOffsetFromSlot(b, phys_slot, PS));
                        const w_slot = b.simdBroadcast(w, cc_u);
                        if (unroll_regs) {
                            for (0..chunks) |c| {
                                const dim = lane.add(@as(i32, @intCast(c)) * simd_width);
                                const full_chunk = (@as(i32, @intCast(c + 1)) * simd_width) <= D;
                                if (full_chunk) {
                                    o_locals[c].assign(b.fma(v_row.load(dim).to(.float), w_slot, o_locals[c].rvalue()));
                                } else {
                                    var in_d = b.openIf(dim.lt(D));
                                    {
                                        o_locals[c].assign(b.fma(v_row.load(dim).to(.float), w_slot, o_locals[c].rvalue()));
                                        in_d.close();
                                    }
                                }
                            }
                        } else {
                            var dims = b.openForOpts(b.constant(.int, 0), @as(i32, @intCast(chunks)), 1, full);
                            {
                                const dim = lane.add(dims.iv.mul(simd_width));
                                var in_d = b.openIf(dim.lt(D));
                                {
                                    o_arr.store(dims.iv, b.fma(v_row.load(dim).to(.float), w_slot, o_arr.load(dims.iv)));
                                    in_d.close();
                                }
                                dims.close();
                            }
                        }
                        do_v.close();
                    }
                    pv.close();
                }

                any_valid.close();
            }
            tiles.close();
        }

        const has_mass = S.gt(0.0);
        const safe_s = b.ternary(has_mass, S, b.constant(.float, 1.0));
        const inv_sum = b.ternary(has_mass, b.lift(1.0).div(safe_s), b.constant(.float, 0.0));
        if (unroll_regs) {
            for (0..chunks) |c| {
                const dim = lane.add(@as(i32, @intCast(c)) * simd_width);
                const full_chunk = (@as(i32, @intCast(c + 1)) * simd_width) <= D;
                if (full_chunk) {
                    dst_row.store(dim, o_locals[c].mul(inv_sum).to(T));
                } else {
                    var in_d = b.openIf(dim.lt(D));
                    {
                        dst_row.store(dim, o_locals[c].mul(inv_sum).to(T));
                        in_d.close();
                    }
                }
            }
        } else {
            var store = b.openForOpts(b.constant(.int, 0), @as(i32, @intCast(chunks)), 1, full);
            {
                const dim = lane.add(store.iv.mul(simd_width));
                var in_d = b.openIf(dim.lt(D));
                {
                    dst_row.store(dim, o_arr.load(store.iv).mul(inv_sum).to(T));
                    in_d.close();
                }
                store.close();
            }
        }
    }
};

pub const CallOptions = struct {
    scale: f32,
    /// `[tokens, heads]` FP32 sink logits, or null when unused.
    sinks: ?zml.Tensor = null,
    /// Optional split override for parity tests (`null` selects automatically).
    forced_splits: ?i32 = null,
};

/// Dispatches Metal sparse paged attention over canonical contiguous tensors:
/// - `q`: `[tokens, num_heads, head_dim]` (`bf16` or `f16`)
/// - `k_cache`, `v_cache`: `[pages, block_size, num_kv_heads, head_dim]`
/// - `indices`: `[tokens, topk]` (`i32`)
/// - `block_table`: `[num_seqs, max_blocks]` (`i32`)
/// - `seq_lens`: `[num_seqs]` (`i32`)
/// - `query_start_len`: `[num_seqs + 1]` (`i32`)
pub fn call(
    q: zml.Tensor,
    k_cache: zml.Tensor,
    v_cache: zml.Tensor,
    indices: zml.Tensor,
    block_table: zml.Tensor,
    seq_lens: zml.Tensor,
    query_start_len: zml.Tensor,
    opts: CallOptions,
) zml.Tensor {
    const dtype = q.dtype();
    const metal_dtype = metal.from(dtype);
    const total_q_tokens: i32 = @intCast(q.dim(0));
    const num_heads: i32 = @intCast(q.dim(1));
    const head_dim: i32 = @intCast(q.dim(2));
    const block_size: i32 = @intCast(k_cache.dim(1));
    const num_kv_heads: i32 = @intCast(k_cache.dim(2));
    const group: i32 = @divExact(num_heads, num_kv_heads);
    const num_seqs: i32 = @intCast(block_table.dim(0));
    const max_blocks: i32 = @intCast(block_table.dim(1));
    const topk: i32 = @intCast(indices.dim(1));
    std.debug.assert(@as(u64, @intCast(k_cache.dim(0))) * @as(u64, @intCast(k_cache.dim(1))) < invalid_slot);

    const sinks = opts.sinks orelse zml.Tensor.zeroes(.init(.{1}, .f32));
    const args: HostArgs = .{
        .num_heads = num_heads,
        .n_kv = num_kv_heads,
        .max_blocks = max_blocks,
        .num_seqs = num_seqs,
        .topk = topk,
        .scale = opts.scale,
    };

    const inputs: SparseVecPaged.Kernel.Inputs = .{
        .q = q,
        .k_cache = k_cache,
        .v_cache = v_cache,
        .indices = indices,
        .block_tables = block_table,
        .seq_lens = seq_lens,
        .cu_seqlens_q = query_start_len,
        .sinks = sinks,
    };

    if (!isFastHeadDim(head_dim)) {
        return SparseGeneralPaged.Kernel.call(inputs, .{ .dst = q.shape() }, .{
            .cfg = .{
                .dtype = metal_dtype,
                .head_dim = head_dim,
                .block_size = block_size,
                .position_stride = num_kv_heads * head_dim,
                .sinks = opts.sinks != null,
            },
            .grid = .{ @intCast(total_q_tokens), @intCast(num_heads), 1 },
            .threadgroup = .{ @intCast(simd_width), 1, 1 },
            .constants = .{ .args = .of(args) },
        }).dst;
    }

    const core_count: i32 = @intCast(zml.Compiler.current().platform.coreCountPerDevice() orelse 32);
    var launch = sparseLaunch(total_q_tokens, num_kv_heads, group, head_dim, topk, core_count);
    if (opts.forced_splits) |forced| {
        std.debug.assert(forced >= 1 and forced <= max_splits_limit);
        launch.splits = forced;
        launch.splits_per_tg = @min(forced, @divFloor(8, launch.tgs_heads));
        while (@rem(launch.splits, launch.splits_per_tg) != 0) launch.splits_per_tg -= 1;
    }

    const nrows: i64 = @as(i64, total_q_tokens) * @as(i64, num_heads);
    const dst = if (launch.splits == 1)
        q.shape()
    else
        zml.Shape.init(.{nrows * (@as(i64, head_dim) * launch.splits + 2 * @as(i64, launch.splits))}, .f32);

    const out = SparseVecPaged.Kernel.call(inputs, .{ .dst = dst }, .{
        .cfg = .{
            .dtype = metal_dtype,
            .head_dim = head_dim,
            .block_size = block_size,
            .position_stride = num_kv_heads * head_dim,
            .group = group,
            .hpt = launch.hpt,
            .head_tiles = launch.head_tiles,
            .tgs_heads = launch.tgs_heads,
            .splits = launch.splits,
            .sinks = opts.sinks != null,
        },
        .grid = .{
            @intCast(@divExact(launch.splits, launch.splits_per_tg)),
            @intCast(num_kv_heads * @divExact(launch.head_tiles, launch.tgs_heads)),
            @intCast(total_q_tokens),
        },
        .threadgroup = .{ @intCast(simd_width), @intCast(launch.tgs_heads * launch.splits_per_tg), 1 },
        .constants = .{ .args = .of(args) },
    }).dst;

    if (launch.splits == 1) return out;

    return SparseVecPagedReduce.Kernel.call(.{
        .htmp = out,
        .seq_lens = seq_lens,
        .cu_seqlens_q = query_start_len,
        .sinks = sinks,
    }, .{ .dst = q.shape() }, .{
        .cfg = .{
            .dtype = metal_dtype,
            .splits = launch.splits,
            .head_dim = head_dim,
            .sinks = opts.sinks != null,
        },
        .grid = .{ @intCast(nrows), @intCast(@divExact(head_dim, 4 * SparseVecPagedReduce.simdgroups)), 1 },
        .threadgroup = .{ @intCast(simd_width), @intCast(SparseVecPagedReduce.simdgroups), 1 },
        .constants = .{ .args = .of(args) },
    }).dst;
}

test sparseLaunch {
    // Qwen4 decode: T=1, hkv=2, hg=8, D=256, topk=2051 (65 chunks -> max 32 splits), 40 cores.
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 4, .head_tiles = 2, .tgs_heads = 2, .splits = 32, .splits_per_tg = 4 },
        sparseLaunch(1, 2, 8, 256, 2051, 40),
    );
    // Qwen4 spec-verify: T=8 -> base_work=32, target=320 -> splits=16.
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 4, .head_tiles = 2, .tgs_heads = 2, .splits = 16, .splits_per_tg = 4 },
        sparseLaunch(8, 2, 8, 256, 2051, 40),
    );
    // Qwen4 prefill: T=32 -> base_work=128, 128*4 > 320 -> single-pass avoids low-split reducer.
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 4, .head_tiles = 2, .tgs_heads = 2, .splits = 1, .splits_per_tg = 1 },
        sparseLaunch(32, 2, 8, 256, 2051, 40),
    );
    // DeepSeek MQA large D=512: hkv=1, hg=16, topk=513 (17 chunks -> max 8 splits).
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 2, .head_tiles = 8, .tgs_heads = 2, .splits = 8, .splits_per_tg = 4 },
        sparseLaunch(1, 1, 16, 512, 513, 40),
    );
    // Short selection (topk=65, 3 chunks) stays single-pass rather than launching a reducer.
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 3, .head_tiles = 2, .tgs_heads = 2, .splits = 1, .splits_per_tg = 1 },
        sparseLaunch(1, 2, 5, 64, 65, 40),
    );
    // Odd group=19, D=128 with enough chunks splits; odd head_tiles -> tgs_heads=1.
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 4, .head_tiles = 5, .tgs_heads = 1, .splits = 8, .splits_per_tg = 8 },
        sparseLaunch(2, 2, 19, 128, 513, 40),
    );
    // Single chunk never splits.
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 1, .head_tiles = 1, .tgs_heads = 1, .splits = 1, .splits_per_tg = 1 },
        sparseLaunch(1, 1, 1, 128, 32, 40),
    );
    // Large batch skips splitting.
    try std.testing.expectEqual(
        SparseLaunch{ .hpt = 4, .head_tiles = 2, .tgs_heads = 2, .splits = 1, .splits_per_tg = 1 },
        sparseLaunch(128, 2, 8, 256, 2051, 40),
    );
}

test "sparse paged attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]Type{ .bfloat, .half }) |dtype| {
        for ([_]i32{ 32, 64, 128, 256, 512 }) |head_dim| {
            for ([_]i32{ 1, 3, 5, 8, 19 }) |group| {
                for ([_]i32{ 1, 8, 64 }) |splits| {
                    var launch = sparseLaunch(1, 2, group, head_dim, 2051, 40);
                    launch.splits = splits;
                    for ([_]bool{ false, true }) |sinks| {
                        const ir = try SparseVecPaged.Kernel.emit(allocator, .{
                            .dtype = dtype,
                            .head_dim = head_dim,
                            .block_size = 16,
                            .position_stride = 2 * head_dim,
                            .group = group,
                            .hpt = launch.hpt,
                            .head_tiles = launch.head_tiles,
                            .tgs_heads = launch.tgs_heads,
                            .splits = splits,
                            .sinks = sinks,
                        });
                        defer allocator.free(ir);
                        try std.testing.expect(std.mem.find(u8, ir, "air.simd_any") != null);
                        try std.testing.expect(std.mem.find(u8, ir, "air.fast_exp2") != null);
                        // No private array allocas in the fast path.
                        try std.testing.expect(std.mem.find(u8, ir, "!llvm.array") == null);
                    }
                }
            }
            for ([_]i32{ 2, 16, 128 }) |splits| {
                for ([_]bool{ false, true }) |sinks| {
                    const ir = try SparseVecPagedReduce.Kernel.emit(allocator, .{
                        .dtype = dtype,
                        .splits = splits,
                        .head_dim = head_dim,
                        .sinks = sinks,
                    });
                    defer allocator.free(ir);
                    try std.testing.expect(std.mem.find(u8, ir, "air.fast_exp2") != null);
                    try std.testing.expect(std.mem.find(u8, ir, "!llvm.array") == null);
                }
            }
        }
        for ([_]i32{ 1, 33, 96, 192, 600 }) |head_dim| {
            for ([_]bool{ false, true }) |sinks| {
                const ir = try SparseGeneralPaged.Kernel.emit(allocator, .{
                    .dtype = dtype,
                    .head_dim = head_dim,
                    .block_size = 16,
                    .position_stride = 2 * head_dim,
                    .sinks = sinks,
                });
                defer allocator.free(ir);
                try std.testing.expect(std.mem.find(u8, ir, "air.simd_any") != null);
                if (head_dim <= 512) {
                    try std.testing.expect(std.mem.find(u8, ir, "!llvm.array") == null);
                }
            }
        }
    }
}

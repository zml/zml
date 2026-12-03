//! GQA-grouped paged decode kernel (`PagedDecodeGqa` + `PagedDecodeGqaReduce`)
//! in pure Zig `dsl/metal`.
//!
//! Packs up to `HG = 8` GQA query heads of the same KV head into one
//! threadgroup (`HG` simdgroups = `HG * 32` threads), staging each K/V chunk
//! into threadgroup memory via coalesced 16-byte `uint4` loads ONCE across all
//! `HG` query heads (2x-8x lower KV DRAM bandwidth at BS=1..32).
//!
//! Supports:
//! - BF16 & F16, `head_dim` in `{32, 64, 128, 256, 512}`
//! - Arbitrary `block_size` with power-of-2 shift/mask fast path
//! - Single-TG `splits == 1` direct output (zero reduce dispatch) and
//!   split-K `splits <= 64` with `PagedDecodeGqaReduce`
//! - `sliding_window`, `sinks`, `rel_bias`, and fused padding-row zeroing.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const paged_attn = @import("paged_attn.zig");

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const masked_score: f32 = -1.7e38;
const simd_width: i32 = 32;

pub const Args: metal.Struct = .{ .name = "paged_decode_gqa_args", .fields = &.{
    .{ .name = "num_heads", .type = .int },
    .{ .name = "num_kv_heads", .type = .int },
    .{ .name = "block_size", .type = .int },
    .{ .name = "max_blocks", .type = .int },
    .{ .name = "num_seqs", .type = .int },
    .{ .name = "sliding_window", .type = .int },
    .{ .name = "bias_extent", .type = .int },
    .{ .name = "splits", .type = .int },
    .{ .name = "heads_per_tg", .type = .int },
    .{ .name = "scale", .type = .float },
} };

pub const HostArgs = extern struct {
    num_heads: i32,
    num_kv_heads: i32,
    block_size: i32,
    max_blocks: i32,
    num_seqs: i32,
    sliding_window: i32,
    bias_extent: i32,
    splits: i32,
    heads_per_tg: i32,
    scale: f32,
};

const SeqInfo = struct {
    idx: Value,
    kv_len: Value,
    kv_lo: Value,
};

fn findSequence(
    b: *Builder,
    cu_seqlens_q: Value,
    seq_lens: Value,
    num_seqs: Value,
    sliding_window: Value,
    r: Value,
    has_window: bool,
) SeqInfo {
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
    const kv_lo = if (has_window)
        b.ternary(sliding_window.ge(0), b.max(0, kv_len.sub(sliding_window)), b.constant(.int, 0))
    else
        b.constant(.int, 0);
    return .{ .idx = idx, .kv_len = kv_len, .kv_lo = kv_lo };
}

fn computeLiveSplits(b: *Builder, seq: SeqInfo, comptime BK: i32, splits: Value) Value {
    const chunks = seq.kv_len.add(BK - 1).div(BK).sub(seq.kv_lo.div(BK));
    return b.ternary(seq.kv_len.le(seq.kv_lo), b.constant(.int, 0), b.min(splits, b.max(0, chunks)));
}

pub const PagedDecodeGqa = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        block_size: i32,
        splits: i32,
        has_window: bool = false,
        has_sinks: bool = false,
        has_rel_bias: bool = false,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "paged_decode_gqa",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "seq_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .run = run,
    });

    pub fn bk(head_dim: i32) i32 {
        return if (head_dim == 512) 16 else 32;
    }

    pub fn threadgroupMemory(cfg: Cfg) u64 {
        const b_k: u64 = @intCast(bk(cfg.head_dim));
        const ld: u64 = @intCast(cfg.head_dim + 8);
        return b_k * ld * @as(u64, @intCast(cfg.dtype.size()));
    }

    fn loadPagedChunkToSmem(
        b: *Builder,
        smem: Value,
        kv_cache: Value,
        block_table: Value,
        ic: Value,
        kv_len: Value,
        kv_head_idx: Value,
        num_kv_heads: Value,
        tid: Value,
        tgp_size: Value,
        block_size: i32,
        comptime BD: i32,
        comptime BK: i32,
    ) void {
        const LD = BD + 8;
        const HEAD_VEC = @divExact(BD, 8);
        const TOTAL_VECS = BK * HEAD_VEC;
        const kv_token_stride = num_kv_heads.to(.ulong).mul(BD);
        const kv_block_stride = kv_token_stride.mul(@as(u64, @intCast(block_size)));
        const head_off = kv_head_idx.to(.ulong).mul(BD);
        const is_pow2 = block_size > 0 and (block_size & (block_size - 1)) == 0;
        const block_shift: i32 = if (is_pow2) @intCast(@ctz(@as(u32, @intCast(block_size)))) else 0;
        const block_mask: i32 = block_size - 1;

        var loop = b.openFor(tid, TOTAL_VECS, tgp_size);
        {
            const idx = loop.iv;
            const r = idx.div(HEAD_VEC);
            const dv = idx.rem(HEAD_VEC);
            const pos = ic.add(r);
            var val = b.openIfElse(pos.lt(kv_len), .{.uint4});
            {
                const blk_idx = if (is_pow2) pos.shr(block_shift) else pos.div(block_size);
                const in_blk = if (is_pow2) pos.bitAnd(block_mask) else pos.rem(block_size);
                const pb = block_table.load(blk_idx).to(.ulong);
                const off = pb.mul(kv_block_stride).add(in_blk.to(.ulong).mul(kv_token_stride)).add(head_off).add(dv.mul(8).to(.ulong));
                val.yieldThen(.{kv_cache.add(off).to(.uint4).load(0)});
            }
            {
                val.yieldElse(.{b.constant(.uint4, 0)});
            }
            smem.add(r.mul(LD).add(dv.mul(8))).to(.uint4).store(0, val.results[0]);
            loop.close();
        }
    }

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!cfg.dtype.eql(.bfloat) and !cfg.dtype.eql(.half)) {
            std.debug.panic("paged_decode_gqa: unsupported dtype {s}", .{cfg.dtype.name()});
        }
        if (cfg.block_size <= 0) {
            std.debug.panic("paged_decode_gqa: block_size must be > 0, got {d}", .{cfg.block_size});
        }
        const T = cfg.dtype;
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const a = try b.declareArgs(.{
            .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .k_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .v_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .block_tables = int_in,
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
            .dst = .{ .buffer = .{ .type = .char, .restrict = true } },
            .args = .{ .constant_struct = Args },
            .shared_mem = .{ .threadgroup = .char },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .tgpg = .{ .threadgroups_per_grid = .uint3 },
            .lane = .{ .thread_index_in_simdgroup = .uint },
            .sgid = .{ .simdgroup_index_in_threadgroup = .uint },
        });

        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_dim) {
                inline 32, 64, 128, 256, 512 => |hd| impl(b, scalar, hd, comptime bk(hd), cfg, a),
                else => std.debug.panic("paged_decode_gqa: unsupported head_dim {d}", .{cfg.head_dim}),
            },
            else => unreachable,
        }
    }

    fn impl(b: *Builder, comptime scalar: Scalar, comptime BD: i32, comptime BK: i32, cfg: Cfg, a: anytype) void {
        const T = cfg.dtype;
        const T4: Type = .vec(scalar, 4);
        const D4: i32 = @divExact(BD, 4);
        const NL: i32 = @min(D4, simd_width);
        const R: i32 = @divExact(simd_width, NL);
        const NI: i32 = @divExact(D4, NL);
        const LD: i32 = BD + 8;
        const USE_VEC128 = R == 1 and @rem(NI, 2) == 0;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const num_kv_heads = a.args.field("num_kv_heads");
        const max_blocks = a.args.field("max_blocks");
        const num_seqs = a.args.field("num_seqs");
        const sliding_window = a.args.field("sliding_window");
        const bias_extent = a.args.field("bias_extent");
        const splits = a.args.field("splits");
        const hg = a.args.field("heads_per_tg");
        const scale = a.args.field("scale");

        const group = num_heads.div(num_kv_heads);
        const groups_per_kv = group.div(hg);
        const r = a.tgp.z().to(.int);
        const tg_head = a.tgp.y().to(.int);
        const ikv = tg_head.div(groups_per_kv);
        const h_in_tg = a.sgid.to(.int);
        const iq = ikv.mul(group).add(tg_head.rem(groups_per_kv).mul(hg)).add(h_in_tg);
        const iwg = a.tgp.x().to(.int);
        const rid = r.to(.ulong).mul(num_heads.to(.ulong)).add(iq.to(.ulong));
        const nrows = a.tgpg.z().to(.ulong).mul(num_heads.to(.ulong));
        const tid = a.sgid.mul(32).add(a.lane).to(.int);
        const tgp_size = hg.mul(32);

        // Padding rows: uniform across entire threadgroup.
        var pad_row = b.openIf(r.ge(a.cu_seqlens_q.load(num_seqs)));
        {
            if (cfg.splits == 1) {
                const dst4 = a.dst.to(T4).add(rid.mul(D4));
                const z4 = b.constant(T4, 0);
                var z = b.openFor(a.lane.to(.int), D4, 32);
                {
                    dst4.store(z.iv, z4);
                    z.close();
                }
            }
            b.return_();
            pad_row.close();
        }

        const seq = findSequence(b, a.cu_seqlens_q, a.seq_lens, num_seqs, sliding_window, r, cfg.has_window);
        const live = if (cfg.splits > 1) computeLiveSplits(b, seq, BK, splits) else b.constant(.int, 1);
        if (cfg.splits > 1) {
            b.returnIf(iwg.ge(live));
        }

        const pt = a.block_tables.add(seq.idx.to(.ulong).mul(max_blocks.to(.ulong)));
        const sub_lane = if (R == 1) a.lane.to(.int) else a.lane.rem(@as(u32, @intCast(NL))).to(.int);
        const sub_row = if (R == 1) b.constant(.int, 0) else a.lane.div(@as(u32, @intCast(NL))).to(.int);
        const vec: paged_attn.VecRow(scalar) = .{ .nl = NL, .ni = NI, .use_vec128 = USE_VEC128, .lane = sub_lane };

        // Load this simdgroup's query head once into registers.
        const qr = b.array(.float4, @intCast(NI));
        vec.loadToFloat4(b, a.q.add(rid.mul(BD)), qr);

        const o = b.array(.float4, @intCast(NI));
        var zero_o = b.openForOpts(b.constant(.short, 0), NI, 1, full);
        {
            o.store(zero_o.iv, b.constant(.float4, 0.0));
            zero_o.close();
        }

        const log2e: f32 = std.math.log2e;
        const scale_log2 = scale.mul(log2e);
        const sinked = cfg.has_sinks and (cfg.splits == 1);
        const S = b.local(.float, @as(f32, if (sinked) 1.0 else 0.0));
        const M = if (sinked) b.local(.float, a.sinks.load(rid).mul(log2e)) else b.local(.float, masked_score);

        const kv_smem = a.shared_mem.to(T);
        const ic0 = b.local(.int, seq.kv_lo.div(BK).add(iwg));

        var blocks = b.openLoop(.{});
        {
            const ic = ic0.mul(BK);
            var past = b.openIf(ic.ge(seq.kv_len));
            {
                blocks.breakLoop();
                past.close();
            }

            // 1. Cooperatively load K chunk ONCE across all `hg` query heads.
            loadPagedChunkToSmem(b, kv_smem, a.k_cache, pt, ic, seq.kv_len, ikv, num_kv_heads, tid, tgp_size, cfg.block_size, BD, BK);
            b.threadgroupBarrier(.mem_threadgroup);

            // 2. QK dot products from TG memory (each simdgroup = 1 query head).
            const s = b.local(.float, 0.0);
            var qk = b.openForOpts(b.constant(.short, 0), @divExact(BK, R), 1, full);
            {
                const cc = qk.iv;
                const row = if (R == 1) cc.to(.int) else cc.to(.int).mul(R).add(sub_row);
                const d = vec.dotWithFloat4(b, kv_smem.add(row.mul(LD)), qr);
                if (R == 1) {
                    s.assign(b.ternary(a.lane.to(.short).eq(cc), b.simdSum(d), s.rvalue()));
                } else {
                    var x = d;
                    comptime var mask: i32 = 1;
                    inline while (mask < NL) : (mask *= 2) {
                        x = x.add(b.simdShuffleXor(x, b.constant(.ushort, mask)));
                    }
                    const t = b.simdShuffle(x, a.lane.rem(@as(u32, @intCast(R))).mul(@as(u32, @intCast(NL))).to(.ushort));
                    s.assign(b.ternary(a.lane.div(@as(u32, @intCast(R))).to(.short).eq(cc), t, s.rvalue()));
                }
                qk.close();
            }

            // 3. Numerically safe online softmax over BK keys in registers.
            const lane_i = a.lane.to(.int);
            const pos = ic.add(lane_i);
            const in_kv = lane_i.lt(BK).bitAnd(pos.lt(seq.kv_len)).bitAnd(pos.ge(seq.kv_lo));
            const logit = b.local(.float, s.mul(scale_log2));
            if (cfg.has_rel_bias) {
                var add_bias = b.openIf(in_kv);
                {
                    logit.assign(logit.add(paged_attn.loadRelBias(b, a.rel_bias, rid, seq.kv_len.sub(1).sub(pos), bias_extent).mul(log2e)));
                    add_bias.close();
                }
            }
            const score = b.ternary(in_kv, logit.rvalue(), b.constant(.float, masked_score));

            const prev_m = M.rvalue();
            const grown_m = b.max(prev_m, b.simdMax(score));
            const grew = grown_m.gt(prev_m);
            const was_empty = if (sinked) b.constant(.bool, false) else prev_m.le(masked_score);
            const ms = b.ternary(grew, b.ternary(was_empty, 0.0, b.fast().exp2(prev_m.sub(grown_m))), 1.0);
            const eff_m = b.ternary(grew.eq(false).bitAnd(was_empty), 0.0, grown_m);
            M.assign(grown_m);

            const vs = b.ternary(in_kv, b.fast().exp2(score.sub(eff_m)), 0.0);
            S.assign(S.mul(ms).add(b.simdSum(vs)));

            var rescale = b.openForOpts(b.constant(.short, 0), NI, 1, full);
            {
                o.store(rescale.iv, o.load(rescale.iv).mul(ms));
                rescale.close();
            }

            // 4. Cooperatively load V chunk ONCE across all `hg` query heads.
            b.threadgroupBarrier(.mem_threadgroup);
            loadPagedChunkToSmem(b, kv_smem, a.v_cache, pt, ic, seq.kv_len, ikv, num_kv_heads, tid, tgp_size, cfg.block_size, BD, BK);
            b.threadgroupBarrier(.mem_threadgroup);

            // 5. PV accumulation from TG memory.
            var pv = b.openForOpts(b.constant(.short, 0), @divExact(BK, R), 1, full);
            {
                const cc = pv.iv;
                const row = if (R == 1) cc.to(.int) else cc.to(.int).mul(R).add(sub_row);
                const w_scalar = if (R == 1) b.simdBroadcast(vs, cc.to(.ushort)) else b.simdShuffle(vs, row.to(.ushort));
                vec.accumWeightedRow(b, kv_smem.add(row.mul(LD)), o, b.vec(.float4, .{w_scalar}));
                pv.close();
            }

            b.threadgroupBarrier(.mem_threadgroup);

            blocks.next();
            ic0.assign(ic0.add(live));
            blocks.close();
        }

        // Reduce partial O across R sub-rows within the simdgroup when R > 1.
        comptime var mask: i32 = NL;
        inline while (mask < simd_width) : (mask *= 2) {
            var sum_o = b.openForOpts(b.constant(.short, 0), NI, 1, full);
            {
                o.store(sum_o.iv, o.load(sum_o.iv).add(b.simdShuffleXor(o.load(sum_o.iv), b.constant(.ushort, mask))));
                sum_o.close();
            }
        }

        if (R > 1) {
            b.returnIf(sub_row.ne(0));
        }

        if (cfg.splits == 1) {
            const inv_sum = b.ternary(S.gt(0.0), b.lift(1.0).div(S), 0.0);
            vec.storeOutput(b, a.dst.to(T4).add(rid.mul(D4)), o, inv_sum, true);
        } else {
            const nwg_u = splits.to(.ulong);
            vec.storeStrided(b, a.dst.to(.float4).add(rid.mul(D4).mul(nwg_u)), o, nwg_u, iwg.to(.ulong));
            var lane0 = b.openIf(a.lane.eq(0));
            {
                const dst1 = a.dst.to(.float).add(nrows.mul(BD).mul(nwg_u)).add(rid.mul(nwg_u.mul(2)));
                dst1.store(iwg.mul(2), S);
                dst1.store(iwg.mul(2).add(1), M);
                lane0.close();
            }
        }
    }
};

pub const PagedDecodeGqaReduce = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        splits: i32,
        has_window: bool = false,
        has_sinks: bool = false,
    };

    pub const simdgroups: u32 = 8;

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "paged_decode_gqa_reduce",
        .inputs = &.{ "htmp", "seq_lens", "cu_seqlens_q", "sinks" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!cfg.dtype.eql(.bfloat) and !cfg.dtype.eql(.half)) {
            std.debug.panic("paged_decode_gqa_reduce: unsupported dtype {s}", .{cfg.dtype.name()});
        }
        if (cfg.splits < 1 or cfg.splits > 64) {
            std.debug.panic("paged_decode_gqa_reduce: splits {d} out of range (1..64)", .{cfg.splits});
        }
        const T = cfg.dtype;
        const T4: Type = .vec(T.scalar, 4);
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const a = try b.declareArgs(.{
            .htmp = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .dst = .{ .buffer = .{ .type = T, .restrict = true } },
            .args = .{ .constant_struct = Args },
            .tgp = .{ .threadgroup_position_in_grid = .uint2 },
            .tgpg = .{ .threadgroups_per_grid = .uint2 },
            .lane = .{ .thread_index_in_simdgroup = .uint },
            .sgid = .{ .simdgroup_index_in_threadgroup = .uint },
        });

        const BD = cfg.head_dim;
        const D4 = @divExact(BD, 4);
        const NP: i32 = @divFloor(cfg.splits + simd_width - 1, simd_width);
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const num_seqs = a.args.field("num_seqs");
        const sliding_window = a.args.field("sliding_window");
        const splits = a.args.field("splits");

        const rid = a.tgp.x().to(.ulong);
        const r = a.tgp.x().div(num_heads.to(.uint)).to(.int);
        const i = a.tgp.y().to(.int).mul(@as(i32, @intCast(simdgroups))).add(a.sgid.to(.int));
        b.returnIf(i.ge(D4));

        const dst4 = a.dst.to(T4).add(rid.mul(D4));

        const live = b.local(.int, 0);
        var real = b.openIf(r.lt(a.cu_seqlens_q.load(num_seqs)));
        {
            const seq = findSequence(b, a.cu_seqlens_q, a.seq_lens, num_seqs, sliding_window, r, cfg.has_window);
            const live_val = switch (PagedDecodeGqa.bk(BD)) {
                inline 16, 32 => |bk_v| computeLiveSplits(b, seq, bk_v, splits),
                else => unreachable,
            };
            live.assign(live_val);
            real.close();
        }
        var empty = b.openIf(live.le(0));
        {
            var lane0 = b.openIf(a.lane.eq(0));
            {
                dst4.store(i, b.constant(T4, 0));
                lane0.close();
            }
            b.return_();
            empty.close();
        }

        const nwg_u = splits.to(.ulong);
        const ss = a.htmp.add(a.tgpg.x().to(.ulong).mul(BD).mul(nwg_u)).add(rid.mul(nwg_u.mul(2)));

        const mj = b.array(.float, @intCast(NP));
        const sj = b.array(.float, @intCast(NP));
        const mx = b.local(.float, masked_score);
        var load = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = load.iv;
            const idx = a.lane.to(.int).add(j.to(.int).mul(simd_width));
            const ok = idx.lt(live);
            mj.store(j, b.ternary(ok, ss.load(idx.mul(2).add(1)), b.constant(.float, masked_score)));
            sj.store(j, b.ternary(ok, ss.load(idx.mul(2)), b.constant(.float, 0.0)));
            mx.assign(b.max(mx.rvalue(), mj.load(j)));
            load.close();
        }

        const log2e: f32 = std.math.log2e;
        const sink_val = if (cfg.has_sinks) a.sinks.load(rid).mul(log2e) else b.constant(.float, masked_score);
        const m = if (cfg.has_sinks) b.max(b.simdMax(mx.rvalue()), sink_val) else b.simdMax(mx.rvalue());

        const sum = b.local(.float, 0.0);
        var weigh = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = weigh.iv;
            const idx = a.lane.to(.int).add(j.to(.int).mul(simd_width));
            const ok = idx.lt(live).bitAnd(mj.load(j).gt(masked_score));
            const w = b.ternary(ok, b.fast().exp2(mj.load(j).sub(m)), 0.0);
            mj.store(j, w);
            sum.assign(sum.add(sj.load(j).mul(w)));
            weigh.close();
        }

        const total_s = if (cfg.has_sinks)
            b.simdSum(sum.rvalue()).add(b.fast().exp2(sink_val.sub(m)))
        else
            b.simdSum(sum.rvalue());
        const inv_sum = b.ternary(total_s.gt(0.0), b.lift(1.0).div(total_s), 0.0);

        const htmp4 = a.htmp.to(.float4).add(rid.mul(D4).mul(nwg_u));
        const acc = b.local(.float4, b.constant(.float4, 0.0));
        var parts = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = parts.iv;
            const idx = a.lane.to(.int).add(j.to(.int).mul(simd_width));
            var ok = b.openIf(idx.lt(live));
            {
                acc.assign(acc.add(htmp4.load(i.to(.ulong).mul(nwg_u).add(idx.to(.ulong))).mul(mj.load(j))));
                ok.close();
            }
            parts.close();
        }
        const v = b.simdSum(acc.rvalue());
        var lane0 = b.openIf(a.lane.eq(0));
        {
            dst4.store(i, v.mul(inv_sum).to(T4));
            lane0.close();
        }
    }
};

test "the GQA paged decode kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 128, 256, 512 }) |head_dim| {
            for ([_]i32{ 1, 8, 64 }) |splits| {
                allocator.free(try PagedDecodeGqa.Kernel.emit(allocator, .{
                    .dtype = dtype,
                    .head_dim = head_dim,
                    .block_size = 16,
                    .splits = splits,
                }));
                allocator.free(try PagedDecodeGqa.Kernel.emit(allocator, .{
                    .dtype = dtype,
                    .head_dim = head_dim,
                    .block_size = 12,
                    .splits = splits,
                    .has_window = true,
                    .has_sinks = true,
                    .has_rel_bias = true,
                }));
                if (splits > 1) {
                    allocator.free(try PagedDecodeGqaReduce.Kernel.emit(allocator, .{
                        .dtype = dtype,
                        .head_dim = head_dim,
                        .splits = splits,
                        .has_window = true,
                        .has_sinks = true,
                    }));
                }
            }
        }
    }
}

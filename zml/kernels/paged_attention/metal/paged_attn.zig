//! Metal paged attention kernels: fa_vec_paged and its split-K reduce for
//! decode, and paged_attention_tiled with zero_padding_rows otherwise.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const SteelCoord = metal.SteelCoord;
const SteelTile = metal.SteelTile;
const Type = metal.Type;
const Value = metal.Value;

const flt_max = std.math.floatMax(f32);
/// A masked score: below any real one yet finite, since fast math assumes
/// no infinities. Halved so subtracting a running maximum cannot overflow.
const masked_score = -flt_max / 2.0;
const max_half = 65504.0;
const simd_width = 32;

/// Lane layout for vectorized Q/K/V row access: uses single 128-bit `uint4`
/// transactions for pairs of `vec<scalar, 4>` when `use_vec128` holds
/// (`R == 1` and even `NI`), or `vec<scalar, 4>` otherwise.
pub fn VecRow(comptime scalar: Scalar) type {
    const T4: Type = .vec(scalar, 4);
    const full: metal.LoopOpts = .{ .unroll = .full };
    return struct {
        const Self = @This();
        nl: i32,
        ni: i32,
        use_vec128: bool,
        lane: Value,

        fn forEachRow(self: Self, b: *Builder, row_ptr: Value, ctx: anytype, comptime f: anytype) void {
            if (self.use_vec128) {
                const p = row_ptr.to(.uint4).add(self.lane);
                var pi: i32 = 0;
                while (pi < @divExact(self.ni, 2)) : (pi += 1) {
                    const v4 = p.load(pi * self.nl);
                    f(b, ctx, b.constant(.short, pi * 2), b.vec(.uint2, .{ v4.x(), v4.y() }).asType(T4).to(.float4));
                    f(b, ctx, b.constant(.short, pi * 2 + 1), b.vec(.uint2, .{ v4.z(), v4.w() }).asType(T4).to(.float4));
                }
            } else {
                const p = row_ptr.to(T4).add(self.lane);
                var loop = b.openForOpts(b.constant(.short, 0), self.ni, 1, full);
                {
                    f(b, ctx, loop.iv, p.load(loop.iv.to(.int).mul(self.nl)).to(.float4));
                    loop.close();
                }
            }
        }

        fn forEachSlot(self: Self, b: *Builder, ctx: anytype, comptime f: anytype) void {
            if (self.use_vec128) {
                var pi: i32 = 0;
                while (pi < @divExact(self.ni, 2)) : (pi += 1) {
                    const base = self.lane.to(.int).add(pi * self.nl).mul(2);
                    f(b, ctx, b.constant(.short, pi * 2), base);
                    f(b, ctx, b.constant(.short, pi * 2 + 1), base.add(1));
                }
            } else {
                var loop = b.openForOpts(b.constant(.short, 0), self.ni, 1, full);
                {
                    f(b, ctx, loop.iv, self.lane.to(.int).add(loop.iv.to(.int).mul(self.nl)));
                    loop.close();
                }
            }
        }

        pub fn loadToFloat4(self: Self, b: *Builder, row_ptr: Value, dst: Value) void {
            self.forEachRow(b, row_ptr, dst, struct {
                fn op(_: *Builder, d: Value, slot: Value, val: Value) void {
                    d.store(slot, val);
                }
            }.op);
        }

        pub fn dotWithFloat4(self: Self, b: *Builder, row_ptr: Value, qr: Value) Value {
            const d = b.local(.float, 0.0);
            self.forEachRow(b, row_ptr, .{ .d = d, .qr = qr }, struct {
                fn op(builder: *Builder, c: anytype, slot: Value, val: Value) void {
                    c.d.assign(c.d.add(builder.dot(val, c.qr.load(slot))));
                }
            }.op);
            return d.rvalue();
        }

        pub fn accumWeightedRow(self: Self, b: *Builder, row_ptr: Value, o: Value, w: Value) void {
            self.forEachRow(b, row_ptr, .{ .o = o, .w = w }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, val: Value) void {
                    c.o.store(slot, c.o.load(slot).add(val.mul(c.w)));
                }
            }.op);
        }

        pub fn accumFloat4(self: Self, b: *Builder, src_f4: Value, o: Value, weight: Value) void {
            self.forEachSlot(b, .{ .src = src_f4, .o = o, .w = weight }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                    c.o.store(slot, c.o.load(slot).add(c.src.load(col).mul(c.w)));
                }
            }.op);
        }

        pub fn storeOutput(self: Self, b: *Builder, dst_ptr: Value, o: Value, scale: ?Value, comptime cast_t4: bool) void {
            self.forEachSlot(b, .{ .dst = dst_ptr, .o = o, .s = scale }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                    const v = if (c.s) |sv| c.o.load(slot).mul(sv) else c.o.load(slot);
                    c.dst.store(col, if (cast_t4) v.to(T4) else v);
                }
            }.op);
        }

        pub fn storeStrided(self: Self, b: *Builder, dst_f4: Value, o: Value, stride: anytype, offset: Value) void {
            self.forEachSlot(b, .{ .dst = dst_f4, .o = o, .stride = stride, .off = offset }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                    const idx = if (@TypeOf(c.stride) == Value) col.to(.ulong).mul(c.stride).add(c.off) else col.mul(c.stride).add(c.off);
                    c.dst.store(idx, c.o.load(slot));
                }
            }.op);
        }
    };
}

/// Bounds-checked BF16 relative position bias lookup (0 when out of range).
pub fn loadRelBias(b: *Builder, rel_bias: Value, row_head: Value, distance: Value, extent: Value) Value {
    var in_range = b.openIfElse(distance.ge(0).bitAnd(distance.lt(extent)), .{.float});
    {
        in_range.yieldThen(.{rel_bias.load(row_head.mul(extent.to(.ulong)).add(distance.to(.ulong))).to(.float)});
    }
    {
        in_range.yieldElse(.{b.constant(.float, 0.0)});
    }
    return in_range.results[0];
}

/// fa_vec_paged: bf16 decode over paged caches. Simdgroup s takes query head
/// s % heads of the threadgroup's KV head group and position split s / heads.
pub const FaVecPaged = struct {
    pub const Cfg = struct {
        /// The key and value head dimension.
        head_dim: i32,
        /// The page size.
        block_size: i32,
        /// The in-page position stride, n_kv * head_dim elements.
        position_stride: i32,
        heads: i32,
        splits: i32,
        /// Number of splits processed per threadgroup (>= 1, divides `splits`).
        /// When > 1, splits within the threadgroup are reduced in threadgroup
        /// memory; when equal to `splits`, the final bf16 output is written
        /// directly without launching `FaVecPagedReduce`.
        splits_per_tg: i32 = 1,
        /// Reads a sink logit per query token and head, `sinks[tokens, heads]`.
        sinks: bool = false,
        /// Distances covered by the relative bias `rel_bias[tokens, heads, extent]`,
        /// added to the logit of the key that many positions before the query; 0 for none.
        bias_extent: i32 = 0,
    };

    pub fn threadgroupMemory(cfg: Cfg) u64 {
        // Only reduce inside threadgroup memory when all splits live in 1 TG
        // (eliminating FaVecPagedReduce). When NTG > 1, skip TG memory & barriers
        // to preserve full warp occupancy.
        if (cfg.splits_per_tg <= 1 or cfg.splits_per_tg != cfg.splits) return 0;
        const slots: u64 = @intCast(cfg.heads * (cfg.splits_per_tg - 1));
        const per_slot: u64 = @intCast(cfg.head_dim + 2);
        return slots * per_slot * @sizeOf(f32);
    }

    pub const Args: metal.Struct = .{ .name = "fa_vec_paged_args", .fields = &.{
        .{ .name = "num_heads", .type = .int },
        .{ .name = "n_kv", .type = .int },
        .{ .name = "max_blocks", .type = .int },
        .{ .name = "num_seqs", .type = .int },
        .{ .name = "scale", .type = .float },
        .{ .name = "sliding_window", .type = .int },
    } };

    pub const HostArgs = extern struct {
        num_heads: i32,
        n_kv: i32,
        max_blocks: i32,
        num_seqs: i32,
        scale: f32,
        /// Below 0 for global attention.
        sliding_window: i32,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_vec_paged",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "seq_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        switch (cfg.head_dim) {
            32, 64, 128, 256, 512 => {},
            else => std.debug.panic("fa_vec_paged: head_dim {d} unsupported (32, 64, 128, 256 or 512)", .{cfg.head_dim}),
        }
        if (cfg.splits_per_tg < 1 or @rem(cfg.splits, cfg.splits_per_tg) != 0)
            std.debug.panic("fa_vec_paged: splits_per_tg {d} must divide splits {d}", .{ cfg.splits_per_tg, cfg.splits });
        const char_in: ArgSpec = .{ .buffer = .{ .type = .char, .const_ = true, .restrict = true } };
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const intra_tg_reduce = cfg.splits_per_tg > 1 and cfg.splits_per_tg == cfg.splits;
        if (intra_tg_reduce) {
            const a = try b.declareArgs(.{
                .args = .{ .constant_struct = Args },
                .q = char_in,
                .k_cache = char_in,
                .v_cache = char_in,
                .block_tables = int_in,
                .seq_lens = int_in,
                .cu_seqlens_q = int_in,
                .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
                .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
                .dst = .{ .buffer = .{ .type = .char, .restrict = true } },
                .shared = .{ .threadgroup = .float },
                .tgpig = .{ .threadgroup_position_in_grid = .uint3 },
                .tgpg = .{ .threadgroups_per_grid = .uint3 },
                .tiisg = .{ .thread_index_in_simdgroup = .ushort },
                .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
                .nsg = .{ .simdgroups_per_threadgroup = .ushort },
            });
            impl(b, cfg, a, a.shared);
        } else {
            const a = try b.declareArgs(.{
                .args = .{ .constant_struct = Args },
                .q = char_in,
                .k_cache = char_in,
                .v_cache = char_in,
                .block_tables = int_in,
                .seq_lens = int_in,
                .cu_seqlens_q = int_in,
                .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
                .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
                .dst = .{ .buffer = .{ .type = .char, .restrict = true } },
                .tgpig = .{ .threadgroup_position_in_grid = .uint3 },
                .tgpg = .{ .threadgroups_per_grid = .uint3 },
                .tiisg = .{ .thread_index_in_simdgroup = .ushort },
                .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
                .nsg = .{ .simdgroups_per_threadgroup = .ushort },
            });
            impl(b, cfg, a, null);
        }
    }

    fn impl(b: *Builder, cfg: Cfg, a: anytype, shared_opt: ?Value) void {
        const D = cfg.head_dim;
        const D4 = @divExact(D, 4);
        // A K/V row spans NL lanes of NI float4s; a simdgroup reads R rows per step.
        const NL = @min(D4, simd_width);
        const R = @divExact(simd_width, NL);
        const NI = @divExact(D4, NL);
        const C = simd_width;
        const BS = cfg.block_size;
        const PS = cfg.position_stride;
        const paging: Paging = if (@rem(BS, C) == 0) .one_page else if (BS == 16) .two_pages else .per_row;
        const HG = cfg.heads;
        const NWG = cfg.splits;
        const SPT = cfg.splits_per_tg;
        const NTG = @divExact(NWG, SPT);
        const intra_tg = SPT > 1 and NTG == 1;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const group = num_heads.div(a.args.field("n_kv"));
        const groups = group.div(HG);
        const r = a.tgpig.at(2).to(.int);
        const tg_head = a.tgpig.at(1).to(.int);
        const ikv = tg_head.div(groups);
        const h_in_tg = a.sgitg.rem(HG).to(.int);
        const s_in_tg = a.sgitg.div(HG).to(.int);
        const tg_x = a.tgpig.at(0).to(.int);
        const iq2 = ikv.mul(group).add(tg_head.rem(groups).mul(HG)).add(h_in_tg);
        const iwg = tg_x.mul(SPT).add(s_in_tg);
        const rid = r.to(.long).mul(num_heads.to(.uint)).add(iq2);
        const nrows = a.tgpg.at(2).to(.long).mul(num_heads.to(.uint));

        // Padding rows: FaVecPagedReduce zeroes them when there are multiple TGs.
        var padding = b.openIf(r.ge(a.cu_seqlens_q.load(a.args.field("num_seqs"))));
        {
            if (NTG == 1) {
                var zero_owner = if (intra_tg) b.openIf(s_in_tg.eq(0)) else null;
                const dst4 = a.dst.to(.bfloat4).add(rid.mul(D4));
                var loop = b.openFor(a.tiisg.to(.short), D4, simd_width);
                {
                    dst4.store(loop.iv, b.constant(.float4, 0).to(.bfloat4));
                    loop.close();
                }
                if (zero_owner) |*scope| scope.close();
            }
            b.return_();
            padding.close();
        }

        const seq = sequenceOf(b, a, r);
        const kv_len = seq.kv_len;
        const kv_lo = seq.kv_lo;
        const ic0_lo = kv_lo.div(C);
        const live = if (NWG > 1) liveSplits(b, seq, NWG) else b.lift(@as(i32, 1));

        // Early exit for idle splits (NTG > 1) or empty sequences (intra_tg).
        if (!intra_tg and NWG > 1) {
            b.returnIf(iwg.ge(live));
        } else if (intra_tg) {
            var empty = b.openIf(live.le(0));
            {
                var zero_owner = b.openIf(s_in_tg.eq(0));
                {
                    const dst4 = a.dst.to(.bfloat4).add(rid.mul(D4));
                    var loop = b.openFor(a.tiisg.to(.short), D4, simd_width);
                    {
                        dst4.store(loop.iv, b.constant(.float4, 0).to(.bfloat4));
                        loop.close();
                    }
                    zero_owner.close();
                }
                b.return_();
                empty.close();
            }
        }

        const pt = a.block_tables.add(seq.idx.to(.ulong).mul(a.args.field("max_blocks").to(.uint)));
        const k_cache = a.k_cache.add(ikv.to(.ulong).mul(D).mul(2));
        const v_cache = a.v_cache.add(ikv.to(.ulong).mul(D).mul(2));

        const vec: VecRow(.bfloat) = .{
            .nl = NL,
            .ni = NI,
            .use_vec128 = R == 1 and @rem(NI, 2) == 0,
            .lane = if (R == 1) a.tiisg else a.tiisg.rem(NL),
        };
        const sub = a.tiisg.div(NL).to(.int);
        const o = b.array(.float4, @intCast(NI));
        var zero_o = b.openForOpts(b.constant(.short, 0), NI, 1, full);
        {
            o.store(zero_o.iv, b.constant(.float4, 0));
            zero_o.close();
        }

        // A sink is one more logit with a zero value. With splits, the reduction adds it.
        const log2e: f32 = std.math.log2e;
        const scale_log2 = a.args.field("scale").mul(log2e);
        const sinked = cfg.sinks and NWG == 1;
        const S = b.local(.float, @as(f32, if (sinked) 1.0 else 0.0));
        const M = if (sinked) b.local(.float, a.sinks.load(rid).mul(log2e)) else b.local(.float, -flt_max / 2.0);

        // When intra_tg is active, idle simdgroups skip KV work but still reach the barrier.
        var active = if (intra_tg) b.openIf(iwg.lt(live)) else null;
        {
            const qr = b.array(.float4, @intCast(NI));
            vec.loadToFloat4(b, a.q.add(rid.mul(D).mul(2)), qr);

            const ic0 = b.local(.int, ic0_lo.add(iwg));
            var blocks = b.openLoop(.{});
            {
                const ic = ic0.mul(C);
                var past = b.openIf(ic.ge(kv_len));
                {
                    blocks.breakLoop();
                    past.close();
                }

                // Hoist page-table lookups out of the 32-row QK and PV inner loops.
                const page_bytes: u32 = @intCast(BS * PS * 2);
                const row_bytes: u32 = @intCast(PS * 2);
                const p0_off = if (paging != .per_row)
                    pt.load(ic.div(BS)).to(.uint).to(.ulong).mul(b.constant(.uint, page_bytes))
                else
                    b.constant(.ulong, 0);
                const p1_clamped = if (paging == .two_pages) b.min(ic.add(16), kv_len.sub(1)) else ic;
                const p1_off = if (paging == .two_pages)
                    pt.load(p1_clamped.div(16)).to(.uint).to(.ulong).mul(b.constant(.uint, page_bytes))
                else
                    p0_off;

                const s = b.local(.float, 0.0);
                var qk = b.openForOpts(b.constant(.short, 0), @divExact(C, R), 1, full);
                {
                    const cc = qk.iv;
                    const row = if (R == 1) cc.to(.int) else cc.to(.int).mul(R).add(sub);
                    const p = b.min(ic.add(row), kv_len.sub(1));
                    const k_row_ptr = cachedRowPtr(b, k_cache, pt, p, row, p0_off, p1_off, BS, PS, row_bytes, paging);
                    const d = vec.dotWithFloat4(b, k_row_ptr, qr);
                    if (R == 1) {
                        s.assign(b.ternary(a.tiisg.to(.short).eq(cc), b.simdSum(d), s.rvalue()));
                    } else {
                        var x = d;
                        var mask: i32 = 1;
                        while (mask < NL) : (mask *= 2) x = x.add(b.simdShuffleXor(x, b.constant(.ushort, mask)));
                        const t = b.simdShuffle(x, a.tiisg.rem(R).mul(NL));
                        s.assign(b.ternary(a.tiisg.div(R).to(.short).eq(cc), t, s.rvalue()));
                    }
                    qk.close();
                }

                const pos = ic.add(a.tiisg.to(.int));
                const in_kv = pos.lt(kv_len).bitAnd(pos.ge(kv_lo));
                var logit = s.mul(scale_log2);
                // The query is at kv_len - 1.
                if (cfg.bias_extent > 0) logit = logit.add(relativeBias(b, a.rel_bias, rid, kv_len.sub(1).sub(pos), cfg.bias_extent).mul(log2e));
                const score = b.ternary(in_kv, logit, b.constant(.float, -max_half));

                const m = M.rvalue();
                M.assign(b.simdMax(b.max(M.rvalue(), score)));
                const ms = b.fast().exp2(m.sub(M));
                const vs = b.fast().exp2(score.sub(M));
                S.assign(S.mul(ms).add(b.simdSum(vs)));

                var rescale = b.openForOpts(b.constant(.short, 0), NI, 1, full);
                {
                    o.store(rescale.iv, o.load(rescale.iv).mul(ms));
                    rescale.close();
                }

                var pv = b.openForOpts(b.constant(.short, 0), @divExact(C, R), 1, full);
                {
                    const cc = pv.iv;
                    const row = if (R == 1) cc.to(.int) else cc.to(.int).mul(R).add(sub);
                    const p = b.min(ic.add(row), kv_len.sub(1));
                    const v_row_ptr = cachedRowPtr(b, v_cache, pt, p, row, p0_off, p1_off, BS, PS, row_bytes, paging);
                    const w = b.vec(.float4, .{if (R == 1) b.simdBroadcast(vs, cc.to(.ushort)) else b.simdShuffle(vs, row)});
                    vec.accumWeightedRow(b, v_row_ptr, o, w);
                    pv.close();
                }

                blocks.next();
                ic0.assign(ic0.add(live));
                blocks.close();
            }

            var mask: i32 = NL;
            while (mask < simd_width) : (mask *= 2) {
                var sum = b.openForOpts(b.constant(.short, 0), NI, 1, full);
                {
                    o.store(sum.iv, o.load(sum.iv).add(b.simdShuffleXor(o.load(sum.iv), b.constant(.ushort, mask))));
                    sum.close();
                }
            }
        }
        if (active) |*scope| scope.close();

        if (intra_tg) {
            const shared = shared_opt.?;
            const smem_o4 = shared.to(.float4);
            const smem_sm = shared.add(HG * (SPT - 1) * D);

            // Non-zero splits in the threadgroup stage their (o, S, M) into shared memory.
            var stage = b.openIf(s_in_tg.gt(0).bitAnd(iwg.lt(live)));
            {
                var first_s = if (R > 1) b.openIf(sub.eq(0)) else null;
                const slot = h_in_tg.mul(SPT - 1).add(s_in_tg.sub(1));
                vec.storeOutput(b, smem_o4.add(slot.mul(D4)), o, null, false);
                var lane0 = b.openIf(a.tiisg.eq(0));
                {
                    smem_sm.store(slot.mul(2), S);
                    smem_sm.store(slot.mul(2).add(1), M);
                    lane0.close();
                }
                if (first_s) |*scope| scope.close();
                stage.close();
            }

            b.threadgroupBarrier(.mem_threadgroup);

            // Split 0 of each head in the threadgroup merges all live splits and writes bf16 directly.
            var reducer = b.openIf(s_in_tg.eq(0));
            {
                var first_r = if (R > 1) b.openIf(sub.eq(0)) else null;
                const head_base = h_in_tg.mul(SPT - 1);
                const m_all = b.local(.float, M.rvalue());
                const sink_val = if (cfg.sinks) a.sinks.load(rid).mul(log2e) else null;
                if (sink_val) |sv| m_all.assign(b.max(m_all.rvalue(), sv));
                var find_max = b.openForOpts(b.constant(.int, 1), SPT, 1, full);
                {
                    const k = find_max.iv;
                    const k_slot = head_base.add(k.sub(1));
                    const mk = b.ternary(k.lt(live), smem_sm.load(k_slot.mul(2).add(1)), b.constant(.float, -flt_max / 2.0));
                    m_all.assign(b.max(m_all.rvalue(), mk));
                    find_max.close();
                }

                const w0 = b.fast().exp2(M.sub(m_all));
                const s_all = b.local(.float, S.mul(w0));
                if (sink_val) |sv| s_all.assign(s_all.add(b.fast().exp2(sv.sub(m_all))));
                var scale0 = b.openForOpts(b.constant(.short, 0), NI, 1, full);
                {
                    o.store(scale0.iv, o.load(scale0.iv).mul(w0));
                    scale0.close();
                }

                var merge = b.openForOpts(b.constant(.int, 1), SPT, 1, full);
                {
                    const k = merge.iv;
                    var k_live = b.openIf(k.lt(live));
                    {
                        const k_slot = head_base.add(k.sub(1));
                        const wk = b.fast().exp2(smem_sm.load(k_slot.mul(2).add(1)).sub(m_all));
                        s_all.assign(s_all.add(smem_sm.load(k_slot.mul(2)).mul(wk)));
                        vec.accumFloat4(b, smem_o4.add(k_slot.mul(D4)), o, wk);
                        k_live.close();
                    }
                    merge.close();
                }

                const inv_sum = b.ternary(s_all.eq(0.0), 0.0, b.lift(1.0).div(s_all));
                vec.storeOutput(b, a.dst.to(.bfloat4).add(rid.mul(D4)), o, inv_sum, true);
                if (first_r) |*scope| scope.close();
                reducer.close();
            }
            return;
        }

        var first = if (R > 1) b.openIf(sub.eq(0)) else null;
        if (NWG == 1) {
            const inv_sum = b.ternary(S.eq(0.0), 0.0, b.lift(1.0).div(S));
            vec.storeOutput(b, a.dst.to(.bfloat4).add(rid.mul(D4)), o, inv_sum, true);
        } else {
            // [rows][D4][splits] float4 partials, then [rows][splits] (S, M).
            vec.storeStrided(b, a.dst.to(.float4).add(rid.mul(D4).mul(NWG)), o, NWG, iwg);
            var lane0 = b.openIf(a.tiisg.eq(0));
            {
                const dst1 = a.dst.to(.float).add(nrows.mul(D).mul(NWG)).add(rid.mul(2 * NWG));
                dst1.store(b.lift(2).mul(iwg), S);
                dst1.store(b.lift(2).mul(iwg).add(1), M);
                lane0.close();
            }
        }
        if (first) |*scope| scope.close();
    }

    /// The pages a chunk of 32 positions, starting at a multiple of 32, spans.
    const Paging = enum { one_page, two_pages, per_row };

    fn cachedRowPtr(
        b: *Builder,
        cache: Value,
        pt: Value,
        p: Value,
        row: Value,
        p0_off: Value,
        p1_off: Value,
        BS: i32,
        PS: i32,
        row_bytes: u32,
        paging: Paging,
    ) Value {
        switch (paging) {
            .one_page => return cache.add(p0_off.add(p.rem(BS).to(.uint).mul(b.constant(.uint, row_bytes)))),
            .two_pages => return cache.add(b.ternary(row.lt(16), p0_off, p1_off).add(p.rem(16).to(.uint).mul(b.constant(.uint, row_bytes)))),
            .per_row => {
                const page = pt.load(p.div(BS)).to(.uint).to(.ulong).mul(b.constant(.uint, BS * PS));
                const in_page = p.rem(BS).to(.uint).mul(b.constant(.uint, PS));
                return cache.add(page.add(in_page).mul(2));
            },
        }
    }
};

/// The sequence of query row `r` and its causal KV range [kv_lo, kv_len).
fn sequenceOf(b: *Builder, a: anytype, r: Value) struct { idx: Value, kv_len: Value, kv_lo: Value } {
    const first_seq = b.local(.int, 0);
    const last_seq = b.local(.int, a.args.field("num_seqs").sub(1));
    var search = b.openLoop(.{});
    {
        search.body(first_seq.lt(last_seq));
    }
    {
        const mid = first_seq.add(last_seq).add(1).div(2);
        var half = b.openIfElse(a.cu_seqlens_q.load(mid).le(r), .{});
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
    const idx = first_seq.rvalue();
    const q_pos = r.sub(a.cu_seqlens_q.load(idx));
    const query_len = a.cu_seqlens_q.load(idx.add(1)).sub(a.cu_seqlens_q.load(idx));
    const kv_len = a.seq_lens.load(idx).sub(query_len).add(q_pos).add(1);
    const kv_lo = b.ternary(a.args.field("sliding_window").lt(0), 0, b.max(0, kv_len.sub(a.args.field("sliding_window"))));
    return .{ .idx = idx, .kv_len = kv_len, .kv_lo = kv_lo };
}

fn liveSplits(b: *Builder, seq: anytype, splits: i32) Value {
    const chunks = seq.kv_len.add(simd_width - 1).div(simd_width).sub(seq.kv_lo.div(simd_width));
    return b.min(splits, chunks);
}

/// The bias `rel_bias[row, distance]` of the key `distance` positions before the
/// query, for distances below `extent`; 0 otherwise.
fn relativeBias(b: *Builder, rel_bias: Value, row: Value, distance: Value, extent: i32) Value {
    const bias = rel_bias.load(row.mul(extent).add(b.clamp(distance, 0, extent - 1))).to(.float);
    return b.ternary(distance.ge(0).bitAnd(distance.lt(extent)), bias, b.constant(.float, 0));
}

/// fa_vec_paged_reduce: merges the fa_vec_paged split partials.
pub const FaVecPagedReduce = struct {
    pub const Cfg = struct {
        /// Number of threadgroup partials per row in `htmp`.
        splits: i32,
        /// Splits already merged inside each threadgroup by `FaVecPaged`.
        splits_per_tg: i32 = 1,
        /// The head dimension.
        head_dim: i32,
        /// Adds a sink logit per query token and head, `sinks[tokens, heads]`.
        sinks: bool = false,
    };

    pub const simdgroups = 8;

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_vec_paged_reduce",
        .inputs = &.{ "htmp", "seq_lens", "cu_seqlens_q", "sinks" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const a = try b.declareArgs(.{
            .args = .{ .constant_struct = FaVecPaged.Args },
            .htmp = .{ .buffer = .{ .type = .char, .const_ = true, .restrict = true } },
            .seq_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .dst = .{ .buffer = .{ .type = .char, .restrict = true } },
            .tgpig = .{ .threadgroup_position_in_grid = .uint2 },
            .tgpg = .{ .threadgroups_per_grid = .uint2 },
            .tiisg = .{ .thread_index_in_simdgroup = .ushort },
            .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
        });
        const NWG = cfg.splits;
        const SPT = cfg.splits_per_tg;
        if (NWG > 4 * simd_width) std.debug.panic("fa_vec_paged_reduce: {d} splits, at most {d}", .{ NWG, 4 * simd_width });
        const NP = @divFloor(NWG + simd_width - 1, simd_width);
        const DV = cfg.head_dim;
        const DV4 = @divExact(DV, 4);
        const full: metal.LoopOpts = .{ .unroll = .full };

        const rid = a.tgpig.at(0).to(.ulong);
        const r = a.tgpig.at(0).div(a.args.field("num_heads").to(.uint)).to(.int);
        const i = a.tgpig.at(1).to(.int).mul(simdgroups).add(a.sgitg.to(.int));
        const dst4 = a.dst.to(.bfloat4).add(rid.mul(DV4));

        const live = b.local(.int, 0);
        var real = b.openIf(r.lt(a.cu_seqlens_q.load(a.args.field("num_seqs"))));
        {
            const raw_live = liveSplits(b, sequenceOf(b, a, r), NWG * SPT);
            const live_tgs = if (SPT > 1)
                b.ternary(raw_live.gt(0), raw_live.add(SPT - 1).div(SPT), b.constant(.int, 0))
            else
                raw_live;
            live.assign(live_tgs);
            real.close();
        }
        var empty = b.openIf(live.le(0));
        {
            var lane0 = b.openIf(a.tiisg.eq(0));
            {
                dst4.store(i, b.constant(.float4, 0).to(.bfloat4));
                lane0.close();
            }
            b.return_();
            empty.close();
        }

        const ss = a.htmp.to(.float).add(a.tgpg.at(0).to(.ulong).mul(DV).mul(NWG)).add(rid.mul(2 * NWG));
        const Mj = b.array(.float, @intCast(NP));
        const Sj = b.array(.float, @intCast(NP));
        const mx = b.local(.float, -flt_max / 2.0);
        var load = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = load.iv;
            const idx = a.tiisg.to(.int).add(j.to(.int).mul(simd_width));
            const ok = idx.lt(live);
            Mj.store(j, b.ternary(ok, ss.load(idx.mul(2).add(1)), b.constant(.float, -flt_max / 2.0)));
            Sj.store(j, b.ternary(ok, ss.load(idx.mul(2)), b.constant(.float, 0)));
            mx.assign(b.max(mx.rvalue(), Mj.load(j)));
            load.close();
        }
        const log2e: f32 = std.math.log2e;
        const sink = if (cfg.sinks) a.sinks.load(rid).mul(log2e) else null;
        const m = if (sink) |x| b.max(b.simdMax(mx.rvalue()), x) else b.simdMax(mx.rvalue());
        const sum = b.local(.float, 0.0);
        var weigh = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = weigh.iv;
            Mj.store(j, b.fast().exp2(Mj.load(j).sub(m)));
            sum.assign(sum.add(Sj.load(j).mul(Mj.load(j))));
            weigh.close();
        }
        const S = if (sink) |x| b.simdSum(sum.rvalue()).add(b.fast().exp2(x.sub(m))) else b.simdSum(sum.rvalue());
        const inv_sum = b.ternary(S.eq(0.0), 0.0, b.lift(1.0).div(S));

        const htmp4 = a.htmp.to(.float4).add(rid.mul(DV4).mul(NWG));
        const acc = b.local(.float4, b.constant(.float4, 0));
        var parts = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = parts.iv;
            const idx = a.tiisg.to(.int).add(j.to(.int).mul(simd_width));
            var ok = b.openIf(idx.lt(live));
            {
                acc.assign(acc.add(htmp4.load(i.mul(NWG).add(idx)).mul(Mj.load(j))));
                ok.close();
            }
            parts.close();
        }
        const v = b.simdSum(acc.rvalue());
        var lane0 = b.openIf(a.tiisg.eq(0));
        {
            dst4.store(i, v.mul(inv_sum).to(.bfloat4));
            lane0.close();
        }
    }
};

/// zero_padding_rows: zeroes the output rows past the last real token.
pub const ZeroPaddingRows = struct {
    pub const Cfg = struct { dtype: Type };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "zero_padding_rows",
        .inputs = &.{ "cu_seqlens_q", "out" },
        .outputs = &.{"out"},
        .constants = &.{ "num_seqs", "row_stride" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        switch (cfg.dtype.scalar) {
            .bfloat, .half => {},
            else => std.debug.panic("zero_padding_rows: {s} unsupported (half or bfloat)", .{cfg.dtype.name()}),
        }
        const a = try b.declareArgs(.{
            .out = .{ .buffer = .{ .type = cfg.dtype } },
            .cu_seqlens_q = .{ .buffer = .{ .type = .int, .const_ = true } },
            .num_seqs = .{ .constant = .int },
            .row_stride = .{ .constant = .int },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .tpt = .{ .thread_position_in_threadgroup = .uint3 },
            .ntg = .{ .threads_per_threadgroup = .uint3 },
        });
        const row = a.tgp.x().to(.int);
        b.returnIf(row.lt(a.cu_seqlens_q.load(a.num_seqs)));
        const dst = a.out.add(row.to(.ulong).mul(a.row_stride.to(.ulong)));
        var loop = b.openFor(a.tpt.x().to(.int), a.row_stride, a.ntg.x().to(.int));
        {
            dst.store(loop.iv, b.constant(cfg.dtype, 0));
            loop.close();
        }
    }
};

/// paged_attention_tiled: FlashAttention-2 over 8x8 simdgroup matrices, causal
/// or bidirectional, one threadgroup per (query head, query block).
pub const PagedAttentionTiled = struct {
    pub const Cfg = struct {
        /// half or bfloat.
        dtype: Type,
        head_size: i32,
        block_size: i32,
        bq: i32 = 32,
        tile_kv: i32 = 32,
        num_threads: i32 = 128,
        /// Bidirectional when false.
        causal: bool = true,
        /// Sliding window enabled when true.
        has_window: bool = false,
        /// Reads a sink logit per query token and head, `sinks[tokens, heads]`.
        sinks: bool = false,
        /// Distances covered by the relative bias `rel_bias[tokens, heads, extent]`,
        /// added to the logit of the key that many positions before the query; 0 for none.
        bias_extent: i32 = 0,
        /// Logit softcapping enabled when true.
        has_softcap: bool = false,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "paged_attention_tiled",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "context_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .constants = &.{ "num_kv_heads", "scale", "softcapping", "max_num_blocks_per_seq", "q_stride", "kv_block_stride", "kv_head_stride", "num_seqs", "total_q_tokens", "sliding_window" },
        .run = run,
    });

    fn supported(cfg: Cfg) bool {
        const tile = tileConfig(cfg.head_size) orelse return false;
        return (cfg.dtype.eql(.half) or cfg.dtype.eql(.bfloat)) and
            cfg.block_size > 0 and
            cfg.bq == tile[0] and cfg.tile_kv == tile[1] and cfg.num_threads == tile[2];
    }

    /// The (bq, tile_kv, num_threads) of a head size, null when unsupported.
    pub fn tileConfig(head_size: i64) ?[3]i32 {
        return switch (head_size) {
            32, 64, 96, 128 => .{ 32, 32, 128 },
            256 => .{ 32, 24, 128 },
            512 => .{ 16, 8, 64 },
            else => null,
        };
    }

    pub fn threadgroupMemory(cfg: Cfg) u64 {
        const elem_bytes: i32 = @intCast(cfg.dtype.size());
        const ld = cfg.head_size + @divExact(16, elem_bytes);
        // Q_smem and O_smem (BQ rows of T) alias K_smem + V_smem (2 * TILE_KV rows of T).
        return @intCast(@max(cfg.bq, 2 * cfg.tile_kv) * ld * elem_bytes);
    }

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!supported(cfg)) std.debug.panic("paged_attention_tiled: {s} at head size {d}, block size {d} and tiles {d}, {d}, {d} unsupported", .{ cfg.dtype.name(), cfg.head_size, cfg.block_size, cfg.bq, cfg.tile_kv, cfg.num_threads });
        const T = cfg.dtype;
        const int_arg: ArgSpec = .{ .constant = .int };
        const float_arg: ArgSpec = .{ .constant = .float };
        const a = try b.declareArgs(.{
            .out = .{ .buffer = .{ .type = T, .restrict = true } },
            .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .k_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .v_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .num_kv_heads = int_arg,
            .scale = float_arg,
            .softcapping = float_arg,
            .block_tables = .{ .buffer = .{ .type = .uint, .const_ = true, .restrict = true } },
            .context_lens = .{ .buffer = .{ .type = .uint, .const_ = true, .restrict = true } },
            .max_num_blocks_per_seq = int_arg,
            .q_stride = int_arg,
            .kv_block_stride = int_arg,
            .kv_head_stride = int_arg,
            .cu_seqlens_q = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } },
            .num_seqs = int_arg,
            .total_q_tokens = int_arg,
            .sliding_window = int_arg,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
            .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
            .shared_mem = .{ .threadgroup = .char },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .tgpg = .{ .threadgroups_per_grid = .uint3 },
            .tpt = .{ .thread_position_in_threadgroup = .uint3 },
            .sg_idx = .{ .simdgroup_index_in_threadgroup = .uint },
            .lane = .{ .thread_index_in_simdgroup = .uint },
        });

        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_size) {
                inline 32, 64, 96, 128, 256, 512 => |hd| impl(b, scalar, hd, cfg, a),
                else => unreachable,
            },
            else => unreachable,
        }
    }

    fn impl(b: *Builder, comptime scalar: Scalar, comptime HEAD_SIZE: i32, cfg: Cfg, a: anytype) void {
        const T = cfg.dtype;
        const BLOCK_SIZE = cfg.block_size;
        const tile = comptime tileConfig(HEAD_SIZE).?;
        const BQ: i32 = tile[0];
        const TILE_KV: i32 = tile[1];
        const NUM_THREADS: i32 = tile[2];
        const NUM_SG: i32 = @divExact(NUM_THREADS, simd_width);
        const TD: usize = @intCast(@divExact(HEAD_SIZE, 8));
        const TK: usize = @intCast(@divExact(TILE_KV, 8));
        comptime std.debug.assert(@divExact(BQ, NUM_SG) == 8);
        const unroll: metal.LoopOpts = .{ .unroll = .enable };
        const VEC_IO: i32 = 8;
        const HEAD_VEC: i32 = @divExact(HEAD_SIZE, VEC_IO);

        const thread_idx = a.tpt.x().to(.int);
        const head_idx = a.tgp.x().to(.int);
        const q_block_global_idx = a.tgp.y().to(.int);
        const num_heads = a.tgpg.x().to(.int);
        const kv_head_idx = head_idx.div(num_heads.div(a.num_kv_heads));
        const kv_token_stride = a.num_kv_heads.mul(a.kv_head_stride);

        const first_seq = b.local(.int, 0);
        const last_seq = b.local(.int, a.num_seqs);
        var search = b.openLoop(.{});
        {
            search.body(first_seq.lt(last_seq));
        }
        {
            const mid = first_seq.add(last_seq).add(1).div(2);
            var half = b.openIfElse(a.cu_seqlens_q.load(mid).div(BQ).add(mid).le(q_block_global_idx), .{});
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
        // Blocks past the last active sequence zero trailing padding rows directly,
        // eliminating a separate ZeroPaddingRows dispatch.
        var is_pad = b.openIf(first_seq.ge(a.num_seqs));
        {
            const total_real = a.cu_seqlens_q.load(a.num_seqs);
            const first_pad_block = total_real.div(BQ).add(a.num_seqs);
            const pad_row_start = total_real.add(q_block_global_idx.sub(first_pad_block).mul(BQ));
            var has_pad = b.openIf(pad_row_start.lt(a.total_q_tokens));
            {
                const pad_rows = b.min(BQ, a.total_q_tokens.sub(pad_row_start));
                const pad_base = a.out.add(pad_row_start.to(.long).mul(a.q_stride)).add(head_idx.mul(HEAD_SIZE));
                const zero_v = b.constant(.uint4, 0);
                var z = b.openFor(thread_idx, pad_rows.mul(HEAD_VEC), NUM_THREADS);
                {
                    const i = z.iv;
                    const r = i.div(HEAD_VEC);
                    const dv = i.rem(HEAD_VEC);
                    pad_base.add(r.to(.long).mul(a.q_stride).add(dv.mul(VEC_IO))).to(.uint4).store(0, zero_v);
                    z.close();
                }
                has_pad.close();
            }
            b.return_();
            is_pad.close();
        }

        const seq_idx = first_seq.rvalue();
        const q_seq_start = a.cu_seqlens_q.load(seq_idx);
        const cur_batch_query_len = a.cu_seqlens_q.load(seq_idx.add(1)).sub(q_seq_start);
        const q_block_start = q_seq_start.div(BQ).add(seq_idx);
        const q_pos_start = q_block_global_idx.sub(q_block_start).mul(BQ);
        b.returnIf(q_pos_start.ge(cur_batch_query_len));

        const seq_len = a.context_lens.load(seq_idx).to(.int);
        const context_len = seq_len.sub(cur_batch_query_len);
        const valid_q = b.min(BQ, cur_batch_query_len.sub(q_pos_start));

        const LD: i32 = HEAD_SIZE + VEC_IO;
        const LD_VEC: i32 = @divExact(LD, VEC_IO);
        const Q_smem = a.shared_mem.to(T);
        const K_smem = Q_smem;
        const V_smem = K_smem.add(TILE_KV * LD);

        const log2e: f32 = std.math.log2e;
        const scale_log2 = a.scale.mul(log2e);

        const q_base = a.q.add(q_seq_start.add(q_pos_start).to(.long).mul(a.q_stride)).add(head_idx.mul(HEAD_SIZE));
        const Q_smem_v = Q_smem.to(.uint4);
        var load_q = b.openFor(thread_idx, BQ * HEAD_VEC, NUM_THREADS);
        {
            const i = load_q.iv;
            const r = i.div(HEAD_VEC);
            const dv = i.rem(HEAD_VEC);
            var value = b.openIfElse(r.lt(valid_q), .{.uint4});
            {
                value.yieldThen(.{q_base.add(r.to(.long).mul(a.q_stride).add(dv.mul(VEC_IO))).to(.uint4).load(0)});
            }
            {
                value.yieldElse(.{b.constant(.uint4, 0)});
            }
            Q_smem_v.store(r.mul(LD_VEC).add(dv), value.results[0]);
            load_q.close();
        }
        b.threadgroupBarrier(.mem_threadgroup);

        const q_tile = SteelTile(scalar, 1, TD).initUndefined(b);
        q_tile.load(b, Q_smem.add(a.sg_idx.mul(8).mul(LD)), LD, .{});
        b.threadgroupBarrier(.mem_threadgroup);

        const coord = SteelCoord.compute(b, a.lane);

        // This lane's query row and token, clamped to a real token for padding rows.
        const row_token = q_seq_start.add(q_pos_start).add(b.min(a.sg_idx.mul(8).add(coord.row).to(.int), valid_q.sub(1)));
        const row_head = row_token.to(.long).mul(num_heads).add(head_idx);
        const max_score = if (cfg.sinks) b.local(.float, a.sinks.load(row_head).mul(log2e)) else b.local(.float, masked_score);
        const sum_score = b.local(.float, @as(f32, if (cfg.sinks) 1.0 else 0.0));

        const o_tile = SteelTile(.float, 1, TD).initZero(b);
        const s_tile = SteelTile(.float, 1, TK).initUndefined(b);

        const block_table = a.block_tables.add(seq_idx.mul(a.max_num_blocks_per_seq));
        const min_q_pos = context_len.add(q_pos_start);
        const max_q_pos = context_len.add(q_pos_start).add(valid_q).sub(1);
        const num_kv_tiles = seq_len.add(TILE_KV - 1).div(TILE_KV);
        const kb_start = if (cfg.has_window)
            b.max(0, min_q_pos.add(1).sub(a.sliding_window)).div(TILE_KV)
        else
            b.constant(.int, 0);
        const kb_end = if (cfg.causal)
            b.ternary(max_q_pos.lt(0), 0, b.min(num_kv_tiles, max_q_pos.add(TILE_KV).div(TILE_KV)))
        else
            num_kv_tiles;

        const block_is_pow2 = BLOCK_SIZE > 0 and (BLOCK_SIZE & (BLOCK_SIZE - 1)) == 0;
        const block_shift: i32 = if (block_is_pow2) @intCast(@ctz(@as(u32, @intCast(BLOCK_SIZE)))) else 0;
        const block_mask: i32 = BLOCK_SIZE - 1;
        const T2: Type = .vec(scalar, 2);
        const VEC_BYTES: i32 = if (HEAD_SIZE >= 256) 16 else 8;
        const VEC: i32 = @divExact(VEC_BYTES, 2);
        const LoadUnit: Type = if (VEC_BYTES == 16) .uint4 else .uint2;
        comptime std.debug.assert(@rem(LD, VEC) == 0);

        var tiles = b.openFor(kb_start, kb_end, 1);
        {
            const tile_start = tiles.iv.mul(TILE_KV);

            var rows = b.openForOpts(0, @divExact(TILE_KV, NUM_SG), 1, unroll);
            {
                const t = a.sg_idx.mul(@divExact(TILE_KV, NUM_SG)).add(rows.iv).to(.int);
                const kv_pos = tile_start.add(t);
                var present = b.openIfElse(kv_pos.lt(seq_len), .{});
                {
                    const blk_idx = if (block_is_pow2) kv_pos.shr(block_shift) else kv_pos.div(BLOCK_SIZE);
                    const in_blk = if (block_is_pow2) kv_pos.bitAnd(block_mask) else kv_pos.rem(BLOCK_SIZE);
                    const pb = block_table.load(blk_idx).to(.long);
                    const off = pb.mul(a.kv_block_stride).add(in_blk.to(.long).mul(kv_token_stride)).add(kv_head_idx.to(.long).mul(a.kv_head_stride));
                    const k_ptr = a.k_cache.add(off);
                    const v_ptr = a.v_cache.add(off);
                    var loop = b.openForOpts(a.lane.mul(VEC).to(.int), HEAD_SIZE, simd_width * VEC, unroll);
                    {
                        const d = loop.iv;
                        K_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, k_ptr.add(d).to(LoadUnit).load(0));
                        V_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, v_ptr.add(d).to(LoadUnit).load(0));
                        loop.close();
                    }
                    present.elseBranch();
                }
                {
                    const zero = b.constant(LoadUnit, 0);
                    var loop = b.openForOpts(a.lane.mul(VEC).to(.int), HEAD_SIZE, simd_width * VEC, unroll);
                    {
                        const d = loop.iv;
                        K_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, zero);
                        V_smem.add(t.mul(LD).add(d)).to(LoadUnit).store(0, zero);
                        loop.close();
                    }
                    present.close();
                }
                rows.close();
            }
            b.threadgroupBarrier(.mem_threadgroup);

            s_tile.clear();
            inline for (0..TD) |d| {
                const q_frag = b.matrix(scalar, q_tile.getFrag(0, d));
                inline for (0..TK) |k| {
                    const k_frag = b.simdgroupLoad(K_smem.add(@as(i32, @intCast(k * 8 * LD + d * 8))), LD, .{ .transpose = true });
                    const s_frag = b.matrix(.float, s_tile.getFrag(0, k));
                    s_tile.setFrag(0, k, b.simdgroupMultiplyAccumulate(q_frag, k_frag, s_frag).threadElements());
                }
            }

            const q_abs_pos = context_len.add(q_pos_start).add(a.sg_idx.mul(8)).add(coord.row).to(.int);
            const row_masked = a.sg_idx.mul(8).add(coord.row).ge(valid_q);
            var tile_no_mask = if (cfg.has_softcap or cfg.bias_extent > 0)
                b.constant(.bool, false)
            else
                tile_start.add(TILE_KV).le(seq_len);
            if (!cfg.has_softcap and cfg.bias_extent == 0) {
                if (cfg.causal) tile_no_mask = tile_no_mask.bitAnd(tile_start.add(TILE_KV - 1).le(min_q_pos));
                if (cfg.has_window) tile_no_mask = tile_no_mask.bitAnd(tile_start.ge(max_q_pos.add(1).sub(a.sliding_window)));
            }

            var masking = b.openIfElse(tile_no_mask.bitAnd(row_masked.eq(false)), .{});
            {
                s_tile.scale(b, scale_log2);
                masking.elseBranch();
            }
            {
                inline for (0..TK) |k| {
                    const sv = s_tile.getFrag(0, k);
                    var elems: [2]Value = undefined;
                    inline for (0..2) |jj| {
                        const raw_elem = sv.at(@as(i32, @intCast(jj)));
                        var s = if (cfg.has_softcap) blk: {
                            const raw = raw_elem.mul(a.scale);
                            break :blk b.precise().tanh(b.clamp(raw.div(a.softcapping), @as(f32, -10.0), @as(f32, 10.0))).mul(a.softcapping).mul(log2e);
                        } else raw_elem.mul(scale_log2);
                        const kv_pos = tile_start.add(@as(i32, @intCast(k * 8 + jj))).add(coord.col);
                        if (cfg.bias_extent > 0) s = s.add(relativeBias(b, a.rel_bias, row_head, q_abs_pos.sub(kv_pos), cfg.bias_extent).mul(log2e));
                        var masked = row_masked.bitOr(kv_pos.ge(seq_len));
                        if (cfg.causal) masked = masked.bitOr(kv_pos.gt(q_abs_pos));
                        if (cfg.has_window) masked = masked.bitOr(kv_pos.lt(q_abs_pos.add(1).sub(a.sliding_window)));
                        elems[jj] = b.ternary(masked, masked_score, s);
                    }
                    s_tile.setFrag(0, k, b.vec(.float2, .{ elems[0], elems[1] }));
                }
                masking.close();
            }

            var local_max = b.constant(.float, masked_score);
            inline for (0..TK) |k| {
                const sv = s_tile.getFrag(0, k);
                local_max = b.max(local_max, b.max(sv.x(), sv.y()));
            }
            const row_max = SteelCoord.rowReduceMax(b, local_max);

            const prev_max = max_score.rvalue();
            const grown_max = b.max(prev_max, row_max);
            const grew = grown_max.gt(prev_max);
            const was_empty = if (cfg.sinks) b.constant(.bool, false) else prev_max.le(masked_score);
            const factor = b.ternary(grew, b.ternary(was_empty, 0.0, b.fast().exp2(prev_max.sub(grown_max))), 1.0);
            const new_max = b.ternary(grew.eq(false).bitAnd(was_empty), 0.0, grown_max);
            max_score.assign(grown_max);

            var local_sum = b.constant(.float, 0.0);
            inline for (0..TK) |k| {
                const sv = s_tile.getFrag(0, k);
                const p0 = b.ternary(sv.x().le(masked_score), 0.0, b.fast().exp2(sv.x().sub(new_max)));
                const p1 = b.ternary(sv.y().le(masked_score), 0.0, b.fast().exp2(sv.y().sub(new_max)));
                s_tile.setFrag(0, k, b.vec(.float2, .{ p0, p1 }));
                local_sum = local_sum.add(p0).add(p1);
            }
            sum_score.assign(sum_score.mul(factor).add(SteelCoord.rowReduceSum(b, local_sum)));
            o_tile.scale(b, factor);

            inline for (0..TK) |k| {
                const p_frag = b.matrix(scalar, s_tile.getFrag(0, k).to(T2));
                inline for (0..TD) |d| {
                    const v_frag = b.simdgroupLoad(V_smem.add(@as(i32, @intCast(k * 8 * LD + d * 8))), LD, .{});
                    const o_frag = b.matrix(.float, o_tile.getFrag(0, d));
                    o_tile.setFrag(0, d, b.simdgroupMultiplyAccumulate(p_frag, v_frag, o_frag).threadElements());
                }
            }

            b.threadgroupBarrier(.mem_threadgroup);
            tiles.close();
        }

        const inv_sum = b.ternary(sum_score.gt(0.0), b.lift(1.0).div(sum_score), 0.0);
        o_tile.scale(b, inv_sum);

        const O_smem = a.shared_mem.to(T);
        o_tile.store(b, O_smem.add(a.sg_idx.mul(8).mul(LD)), LD, .{});
        b.threadgroupBarrier(.mem_threadgroup);

        const out_base = a.out.add(q_seq_start.add(q_pos_start).to(.long).mul(a.q_stride)).add(head_idx.mul(HEAD_SIZE));
        const O_smem_v = O_smem.to(.uint4);
        var write_out = b.openFor(thread_idx, valid_q.mul(HEAD_VEC), NUM_THREADS);
        {
            const i = write_out.iv;
            const r = i.div(HEAD_VEC);
            const dv = i.rem(HEAD_VEC);
            const value = O_smem_v.load(r.mul(LD_VEC).add(dv));
            out_base.add(r.to(.long).mul(a.q_stride).add(dv.mul(VEC_IO))).to(.uint4).store(0, value);
            write_out.close();
        }
    }
};

test "the paged attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]i32{ 32, 64, 128, 256, 512 }) |head_dim| {
        for ([_][3]i32{ .{ 1, 1, 1 }, .{ 4, 1, 1 }, .{ 2, 4, 4 }, .{ 2, 8, 4 }, .{ 4, 128, 2 } }) |launch| {
            allocator.free(try FaVecPaged.Kernel.emit(allocator, .{ .head_dim = head_dim, .block_size = 16, .position_stride = 2 * head_dim, .heads = launch[0], .splits = launch[1], .splits_per_tg = launch[2] }));
            allocator.free(try FaVecPaged.Kernel.emit(allocator, .{ .head_dim = head_dim, .block_size = 64, .position_stride = 2 * head_dim, .heads = launch[0], .splits = launch[1], .splits_per_tg = launch[2], .sinks = true, .bias_extent = 1024 }));
        }
        for ([_][2]i32{ .{ 8, 4 }, .{ 64, 2 } }) |red| {
            allocator.free(try FaVecPagedReduce.Kernel.emit(allocator, .{ .splits = red[0], .splits_per_tg = red[1], .head_dim = head_dim }));
            allocator.free(try FaVecPagedReduce.Kernel.emit(allocator, .{ .splits = red[0], .splits_per_tg = red[1], .head_dim = head_dim, .sinks = true }));
        }
    }
    for ([_]Type{ .half, .bfloat }) |dtype| {
        allocator.free(try ZeroPaddingRows.Kernel.emit(allocator, .{ .dtype = dtype }));
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_size| {
            const tile = PagedAttentionTiled.tileConfig(head_size).?;
            for ([_]bool{ true, false }) |causal| {
                allocator.free(try PagedAttentionTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_size = head_size, .block_size = 16, .bq = tile[0], .tile_kv = tile[1], .num_threads = tile[2], .causal = causal }));
                allocator.free(try PagedAttentionTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_size = head_size, .block_size = 12, .bq = tile[0], .tile_kv = tile[1], .num_threads = tile[2], .causal = causal, .has_window = true, .sinks = true, .bias_extent = 1024, .has_softcap = true }));
            }
        }
    }
}

//! Metal paged attention kernels: fa_vec_paged and its split-K reduce for
//! decode, and paged_attention_tiled otherwise.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const attention = @import("zml/kernels/attention/metal");
const steel = attention.steel;

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

/// A masked score: below any real one yet finite, since fast math assumes
/// no infinities. Halved so subtracting a running maximum cannot overflow.
const masked_score = -std.math.floatMax(f32) / 2.0;
const log2e: f32 = std.math.log2e;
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

        pub fn storeOutput(self: Self, b: *Builder, dst_ptr: Value, o: Value, scale: Value) void {
            self.forEachSlot(b, .{ .dst = dst_ptr, .o = o, .s = scale }, struct {
                fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                    c.dst.store(col, c.o.load(slot).mul(c.s).to(T4));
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

/// fa_vec_paged: bf16 decode over paged caches, one query head per
/// threadgroup. Simdgroup s takes position split s of the threadgroup.
pub const FaVecPaged = struct {
    pub const Cfg = struct {
        /// The key and value head dimension.
        head_dim: i32,
        /// The page size.
        block_size: i32,
        /// The in-page position stride, n_kv * head_dim elements.
        position_stride: i32,
        splits: i32,
        /// Number of splits processed per threadgroup (>= 1, divides `splits`).
        splits_per_tg: i32 = 1,
        /// Reads a sink logit per query token and head, `sinks[tokens, heads]`.
        sinks: bool = false,
        /// Distances covered by the relative bias `rel_bias[tokens, heads, extent]`,
        /// added to the logit of the key that many positions before the query; 0 for none.
        bias_extent: i32 = 0,
    };

    pub const HostArgs = extern struct {
        num_heads: i32,
        n_kv: i32,
        max_blocks: i32,
        num_seqs: i32,
        scale: f32,
        /// Below 0 for global attention.
        sliding_window: i32,
    };

    pub const Args: metal.Struct = .of("fa_vec_paged_args", HostArgs);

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
        });
        impl(b, cfg, a);
    }

    fn impl(b: *Builder, cfg: Cfg, a: anytype) void {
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
        const NWG = cfg.splits;
        const SPT = cfg.splits_per_tg;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const group = num_heads.div(a.args.field("n_kv"));
        const r = a.tgpig.at(2).to(.int);
        const iq2 = a.tgpig.at(1).to(.int);
        const ikv = iq2.div(group);
        const s_in_tg = a.sgitg.to(.int);
        const tg_x = a.tgpig.at(0).to(.int);
        const iwg = tg_x.mul(SPT).add(s_in_tg);
        const rid = r.to(.long).mul(num_heads.to(.uint)).add(iq2);
        const nrows = a.tgpg.at(2).to(.long).mul(num_heads.to(.uint));

        // Padding rows: FaVecPagedReduce zeroes them when there are splits.
        var padding = b.openIf(r.ge(a.cu_seqlens_q.load(a.args.field("num_seqs"))));
        {
            if (NWG == 1) {
                const dst4 = a.dst.to(.bfloat4).add(rid.mul(D4));
                var loop = b.openFor(a.tiisg.to(.short), D4, simd_width);
                {
                    dst4.store(loop.iv, b.constant(.float4, 0).to(.bfloat4));
                    loop.close();
                }
            }
            b.return_();
            padding.close();
        }

        const seq = sequenceOf(b, a, r);
        const kv_len = seq.kv_len;
        const kv_lo = seq.kv_lo;
        const ic0_lo = kv_lo.div(C);
        const live = if (NWG > 1) liveSplits(b, seq, NWG) else b.lift(@as(i32, 1));

        if (NWG > 1) b.returnIf(iwg.ge(live));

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
        const scale_log2 = a.args.field("scale").mul(log2e);
        const sinked = cfg.sinks and NWG == 1;
        const S = b.local(.float, @as(f32, if (sinked) 1.0 else 0.0));
        const M = if (sinked) b.local(.float, a.sinks.load(rid).mul(log2e)) else b.local(.float, masked_score);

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
            if (cfg.bias_extent > 0) logit = logit.add(attention.relativeBias(b, a.rel_bias, rid, kv_len.sub(1).sub(pos), cfg.bias_extent).mul(log2e));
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

        var first = if (R > 1) b.openIf(sub.eq(0)) else null;
        if (NWG == 1) {
            const inv_sum = b.ternary(S.eq(0.0), 0.0, b.lift(1.0).div(S));
            vec.storeOutput(b, a.dst.to(.bfloat4).add(rid.mul(D4)), o, inv_sum);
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

/// fa_vec_paged_reduce: merges the fa_vec_paged split partials.
pub const FaVecPagedReduce = struct {
    pub const Cfg = struct {
        /// Number of partials per row in `htmp`.
        splits: i32,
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
            live.assign(liveSplits(b, sequenceOf(b, a, r), NWG));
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
        const mx = b.local(.float, masked_score);
        var load = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = load.iv;
            const idx = a.tiisg.to(.int).add(j.to(.int).mul(simd_width));
            const ok = idx.lt(live);
            Mj.store(j, b.ternary(ok, ss.load(idx.mul(2).add(1)), b.constant(.float, masked_score)));
            Sj.store(j, b.ternary(ok, ss.load(idx.mul(2)), b.constant(.float, 0)));
            mx.assign(b.max(mx.rvalue(), Mj.load(j)));
            load.close();
        }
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

/// The runtime arguments of the tiled kernels, paged_attention_tiled and pa_nax.
pub const TiledHostArgs = extern struct {
    num_heads: i32,
    num_kv_heads: i32,
    max_num_blocks_per_seq: i32,
    num_seqs: i32,
    total_q_tokens: i32,
    /// Below 0 for global attention.
    sliding_window: i32,
    /// 0 without a relative bias.
    bias_extent: i32,
    scale: f32,
};

pub const TiledArgs: metal.Struct = .of("paged_attention_args", TiledHostArgs);

/// paged_attention_tiled: FlashAttention-2 over 8x8 simdgroup matrices, causal
/// or bidirectional, one threadgroup per (query head, query block).
pub const PagedAttentionTiled = struct {
    pub const Cfg = struct {
        /// half or bfloat.
        dtype: Type,
        head_size: i32,
        block_size: i32,
        /// Bidirectional when false.
        causal: bool = true,
        /// Sliding window enabled when true.
        has_window: bool = false,
        /// Reads a sink logit per query token and head, `sinks[tokens, heads]`.
        sinks: bool = false,
        /// Distances covered by the relative bias `rel_bias[tokens, heads, extent]`,
        /// added to the logit of the key that many positions before the query; 0 for none.
        bias_extent: i32 = 0,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "paged_attention_tiled",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "context_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        const T = cfg.dtype;
        const a = try b.declareArgs(.{
            .out = .{ .buffer = .{ .type = T, .restrict = true } },
            .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .k_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .v_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .args = .{ .constant_struct = TiledArgs },
            .block_tables = .{ .buffer = .{ .type = .uint, .const_ = true, .restrict = true } },
            .context_lens = .{ .buffer = .{ .type = .uint, .const_ = true, .restrict = true } },
            .cu_seqlens_q = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } },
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
                else => std.debug.panic("paged_attention_tiled: head size {d} unsupported", .{cfg.head_size}),
            },
            else => std.debug.panic("paged_attention_tiled: {s} unsupported", .{cfg.dtype.name()}),
        }
    }

    /// K/V rows of a sequence's pages and a KV head.
    const Rows = struct {
        block_table: Value,
        token_stride: Value,
        head_off: Value,
        block_size: i32,

        pub fn offset(self: Rows, pos: Value) Value {
            const block_size = self.block_size;
            const block_is_pow2 = (block_size & (block_size - 1)) == 0;
            const block_shift: i32 = if (block_is_pow2) @intCast(@ctz(@as(u32, @intCast(block_size)))) else 0;
            const blk_idx = if (block_is_pow2) pos.shr(block_shift) else pos.div(block_size);
            const in_blk = if (block_is_pow2) pos.bitAnd(block_size - 1) else pos.rem(block_size);
            const pb = self.block_table.load(blk_idx).to(.long);
            return pb.mul(self.token_stride.mul(block_size)).add(in_blk.to(.long).mul(self.token_stride)).add(self.head_off);
        }
    };

    fn impl(b: *Builder, comptime scalar: Scalar, comptime HEAD_SIZE: i32, cfg: Cfg, a: anytype) void {
        const tile = comptime steel.tileConfig(HEAD_SIZE).?;
        const BQ = tile.bq;
        const NUM_THREADS = tile.threads;
        const VEC_IO: i32 = 8;
        const HEAD_VEC: i32 = @divExact(HEAD_SIZE, VEC_IO);

        const thread_idx = a.tpt.x().to(.int);
        const head_idx = a.tgp.x().to(.int);
        const q_block_global_idx = a.tgp.y().to(.int);
        const num_heads = a.tgpg.x().to(.int);
        const num_kv_heads = a.args.field("num_kv_heads");
        const num_seqs = a.args.field("num_seqs");
        const total_q_tokens = a.args.field("total_q_tokens");
        const kv_head_idx = head_idx.div(num_heads.div(num_kv_heads));
        const q_stride = num_heads.mul(HEAD_SIZE);

        const first_seq = b.local(.int, 0);
        const last_seq = b.local(.int, num_seqs);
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
        // Blocks past the last active sequence zero the trailing padding rows.
        var is_pad = b.openIf(first_seq.ge(num_seqs));
        {
            const total_real = a.cu_seqlens_q.load(num_seqs);
            const first_pad_block = total_real.div(BQ).add(num_seqs);
            const pad_row_start = total_real.add(q_block_global_idx.sub(first_pad_block).mul(BQ));
            var has_pad = b.openIf(pad_row_start.lt(total_q_tokens));
            {
                const pad_rows = b.min(BQ, total_q_tokens.sub(pad_row_start));
                const pad_base = a.out.add(pad_row_start.to(.long).mul(q_stride)).add(head_idx.mul(HEAD_SIZE));
                const zero_v = b.constant(.uint4, 0);
                var z = b.openFor(thread_idx, pad_rows.mul(HEAD_VEC), NUM_THREADS);
                {
                    const i = z.iv;
                    const r = i.div(HEAD_VEC);
                    const dv = i.rem(HEAD_VEC);
                    pad_base.add(r.to(.long).mul(q_stride).add(dv.mul(VEC_IO))).to(.uint4).store(0, zero_v);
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
        const first_token = q_seq_start.add(q_pos_start);
        const rows: Rows = .{
            .block_table = a.block_tables.add(seq_idx.mul(a.args.field("max_num_blocks_per_seq"))),
            .token_stride = num_kv_heads.mul(HEAD_SIZE),
            .head_off = kv_head_idx.to(.long).mul(HEAD_SIZE),
            .block_size = cfg.block_size,
        };
        steel.attend(b, scalar, HEAD_SIZE, .{ .tid = thread_idx, .sg = a.sg_idx, .lane = a.lane }, a.shared_mem, .{
            .q = a.q.add(first_token.to(.long).mul(q_stride)).add(head_idx.mul(HEAD_SIZE)),
            .out = a.out.add(first_token.to(.long).mul(q_stride)).add(head_idx.mul(HEAD_SIZE)),
            .q_stride = q_stride,
            .valid_q = b.min(BQ, cur_batch_query_len.sub(q_pos_start)),
            .seq_len = seq_len,
            .context_len = seq_len.sub(cur_batch_query_len),
            .q_pos_start = q_pos_start,
            .scale = a.args.field("scale"),
            .causal = cfg.causal,
            .sliding_window = if (cfg.has_window) a.args.field("sliding_window") else null,
            .sinks = if (cfg.sinks) a.sinks else null,
            .rel_bias = if (cfg.bias_extent > 0) a.rel_bias else null,
            .bias_extent = cfg.bias_extent,
            .token_heads = .{ .first = first_token, .num_heads = num_heads, .head = head_idx },
        }, a.k_cache, a.v_cache, rows);
    }
};

test "the paged attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]i32{ 32, 64, 128, 256, 512 }) |head_dim| {
        for ([_][2]i32{ .{ 1, 1 }, .{ 8, 8 }, .{ 128, 8 } }) |launch| {
            allocator.free(try FaVecPaged.Kernel.emit(allocator, .{ .head_dim = head_dim, .block_size = 16, .position_stride = 2 * head_dim, .splits = launch[0], .splits_per_tg = launch[1] }));
            allocator.free(try FaVecPaged.Kernel.emit(allocator, .{ .head_dim = head_dim, .block_size = 64, .position_stride = 2 * head_dim, .splits = launch[0], .splits_per_tg = launch[1], .sinks = true, .bias_extent = 1024 }));
        }
        for ([_]i32{ 16, 128 }) |splits| {
            allocator.free(try FaVecPagedReduce.Kernel.emit(allocator, .{ .splits = splits, .head_dim = head_dim }));
            allocator.free(try FaVecPagedReduce.Kernel.emit(allocator, .{ .splits = splits, .head_dim = head_dim, .sinks = true }));
        }
    }
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_size| {
            for ([_]bool{ true, false }) |causal| {
                allocator.free(try PagedAttentionTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_size = head_size, .block_size = 16, .causal = causal }));
                allocator.free(try PagedAttentionTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_size = head_size, .block_size = 12, .causal = causal, .has_window = true, .sinks = true, .bias_extent = 1024 }));
            }
        }
    }
}

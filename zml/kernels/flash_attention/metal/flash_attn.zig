//! Metal flash attention over contiguous `[batch, keys, kv_heads, head_dim]`
//! K/V, causal from `token_index`: fa_vec and fa_vec_reduce for decode,
//! fa_tiled otherwise.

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

/// Lane layout for vectorized Q/K/V row access in `FaVec`: loads/stores pairs
/// of adjacent `bfloat4`s via single 128-bit `uint4` transactions when
/// `use_vec128` holds (`R == 1` and even `NI`), or `bfloat4` otherwise.
const VecRow = struct {
    nl: i32,
    ni: i32,
    use_vec128: bool,
    lane: Value,

    const full: metal.LoopOpts = .{ .unroll = .full };

    fn forEachRow(self: VecRow, b: *Builder, row_ptr: Value, ctx: anytype, comptime f: anytype) void {
        if (self.use_vec128) {
            const p = row_ptr.to(.uint4).add(self.lane);
            var pi: i32 = 0;
            while (pi < @divExact(self.ni, 2)) : (pi += 1) {
                const v4 = p.load(pi * self.nl);
                f(b, ctx, b.constant(.short, pi * 2), b.vec(.uint2, .{ v4.x(), v4.y() }).asType(.bfloat4).to(.float4));
                f(b, ctx, b.constant(.short, pi * 2 + 1), b.vec(.uint2, .{ v4.z(), v4.w() }).asType(.bfloat4).to(.float4));
            }
        } else {
            const p = row_ptr.to(.bfloat4).add(self.lane);
            var loop = b.openForOpts(b.constant(.short, 0), self.ni, 1, full);
            {
                f(b, ctx, loop.iv, p.load(loop.iv.mul(self.nl)).to(.float4));
                loop.close();
            }
        }
    }

    fn forEachSlot(self: VecRow, b: *Builder, ctx: anytype, comptime f: anytype) void {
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

    fn loadToFloat4(self: VecRow, b: *Builder, row_ptr: Value, dst: Value) void {
        self.forEachRow(b, row_ptr, dst, struct {
            fn op(_: *Builder, d: Value, slot: Value, val: Value) void {
                d.store(slot, val);
            }
        }.op);
    }

    fn dotWithFloat4(self: VecRow, b: *Builder, row_ptr: Value, qr: Value) Value {
        const d = b.local(.float, 0.0);
        self.forEachRow(b, row_ptr, .{ .d = d, .qr = qr }, struct {
            fn op(builder: *Builder, c: anytype, slot: Value, val: Value) void {
                c.d.assign(c.d.add(builder.dot(val, c.qr.load(slot))));
            }
        }.op);
        return d.rvalue();
    }

    fn accumWeightedRow(self: VecRow, b: *Builder, row_ptr: Value, o: Value, w: Value) void {
        self.forEachRow(b, row_ptr, .{ .o = o, .w = w }, struct {
            fn op(_: *Builder, c: anytype, slot: Value, val: Value) void {
                c.o.store(slot, c.o.load(slot).add(val.mul(c.w)));
            }
        }.op);
    }

    fn accumFloat4(self: VecRow, b: *Builder, src_f4: Value, o: Value, weight: Value) void {
        self.forEachSlot(b, .{ .src = src_f4, .o = o, .w = weight }, struct {
            fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                c.o.store(slot, c.o.load(slot).add(c.src.load(col).mul(c.w)));
            }
        }.op);
    }

    fn storeOutput(self: VecRow, b: *Builder, dst_ptr: Value, o: Value, scale: ?Value, comptime cast_bf16: bool) void {
        self.forEachSlot(b, .{ .dst = dst_ptr, .o = o, .s = scale }, struct {
            fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                const v = if (c.s) |sv| c.o.load(slot).mul(sv) else c.o.load(slot);
                c.dst.store(col, if (cast_bf16) v.to(.bfloat4) else v);
            }
        }.op);
    }

    fn storeStrided(self: VecRow, b: *Builder, dst_f4: Value, o: Value, stride: i32, offset: Value) void {
        self.forEachSlot(b, .{ .dst = dst_f4, .o = o, .stride = stride, .off = offset }, struct {
            fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                c.dst.store(col.mul(c.stride).add(c.off), c.o.load(slot));
            }
        }.op);
    }
};

/// fa_vec: bf16 decode, one query per batch row. Simdgroup s takes query head
/// s % heads of the threadgroup's KV head group and position split s / heads.
pub const FaVec = struct {
    pub const Cfg = struct {
        head_dim: i32,
        heads: i32,
        splits: i32,
        /// Number of splits processed per threadgroup (>= 1, divides `splits`).
        splits_per_tg: i32 = 1,
    };

    pub fn threadgroupMemory(cfg: Cfg) u64 {
        if (cfg.splits_per_tg <= 1 or cfg.splits_per_tg != cfg.splits) return 0;
        const slots: u64 = @intCast(cfg.heads * (cfg.splits_per_tg - 1));
        const per_slot: u64 = @intCast(cfg.head_dim + 2);
        return slots * per_slot * @sizeOf(f32);
    }

    pub const Args: metal.Struct = .{ .name = "fa_vec_args", .fields = &.{
        .{ .name = "num_heads", .type = .int },
        .{ .name = "n_kv", .type = .int },
        .{ .name = "k_len", .type = .int },
        .{ .name = "scale", .type = .float },
    } };

    pub const HostArgs = extern struct {
        num_heads: i32,
        n_kv: i32,
        k_len: i32,
        scale: f32,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_vec",
        .inputs = &.{ "q", "k", "v", "token_index" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        switch (cfg.head_dim) {
            32, 64, 128, 256, 512 => {},
            else => std.debug.panic("fa_vec: head_dim {d} unsupported (32, 64, 128, 256 or 512)", .{cfg.head_dim}),
        }
        if (cfg.splits_per_tg < 1 or @rem(cfg.splits, cfg.splits_per_tg) != 0)
            std.debug.panic("fa_vec: splits_per_tg {d} must divide splits {d}", .{ cfg.splits_per_tg, cfg.splits });
        const char_in: ArgSpec = .{ .buffer = .{ .type = .char, .const_ = true, .restrict = true } };
        const intra_tg_reduce = cfg.splits_per_tg > 1 and cfg.splits_per_tg == cfg.splits;
        if (intra_tg_reduce) {
            const a = try b.declareArgs(.{
                .args = .{ .constant_struct = Args },
                .q = char_in,
                .k = char_in,
                .v = char_in,
                .token_index = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } },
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
                .k = char_in,
                .v = char_in,
                .token_index = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } },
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
        const HG = cfg.heads;
        const NWG = cfg.splits;
        const SPT = cfg.splits_per_tg;
        const NTG = @divExact(NWG, SPT);
        const intra_tg = SPT > 1 and NTG == 1;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const n_kv = a.args.field("n_kv");
        const group = num_heads.div(n_kv);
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

        const kv_len = b.min(a.token_index.load(r).add(1), a.args.field("k_len"));
        const live = if (NWG > 1) liveSplits(b, kv_len, NWG) else b.lift(@as(i32, 1));

        if (!intra_tg and NWG > 1) {
            b.returnIf(iwg.ge(live));
        }

        const position_bytes = n_kv.to(.ulong).mul(D * 2);
        const first = r.to(.ulong).mul(a.args.field("k_len").to(.ulong)).mul(position_bytes).add(ikv.to(.ulong).mul(D * 2));
        const k0 = a.k.add(first);
        const v0 = a.v.add(first);

        const vec: VecRow = .{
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

        const S = b.local(.float, 0.0);
        const M = b.local(.float, -flt_max / 2.0);

        var active = if (intra_tg) b.openIf(iwg.lt(live)) else null;
        {
            const qr = b.array(.float4, @intCast(NI));
            vec.loadToFloat4(b, a.q.add(rid.mul(D).mul(2)), qr);

            const ic0 = b.local(.int, iwg);
            var blocks = b.openLoop(.{});
            {
                const ic = ic0.mul(C);
                var past = b.openIf(ic.ge(kv_len));
                {
                    blocks.breakLoop();
                    past.close();
                }

                const s = b.local(.float, 0.0);
                var qk = b.openForOpts(b.constant(.short, 0), @divExact(C, R), 1, full);
                {
                    const cc = qk.iv;
                    const p = b.min(if (R == 1) ic.add(cc) else ic.add(cc.to(.int).mul(R)).add(sub), kv_len.sub(1));
                    const d = vec.dotWithFloat4(b, k0.add(p.to(.ulong).mul(position_bytes)), qr);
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
                const scale_log2 = a.args.field("scale").mul(@as(f32, std.math.log2e));
                const score = b.ternary(pos.lt(kv_len), s.mul(scale_log2), b.constant(.float, -max_half));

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
                    const row = cc.to(.int).mul(R).add(sub);
                    const p = b.min(if (R == 1) ic.add(cc) else ic.add(row), kv_len.sub(1));
                    const w = b.vec(.float4, .{if (R == 1) b.simdBroadcast(vs, cc.to(.ushort)) else b.simdShuffle(vs, row)});
                    vec.accumWeightedRow(b, v0.add(p.to(.ulong).mul(position_bytes)), o, w);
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

            var reducer = b.openIf(s_in_tg.eq(0));
            {
                var first_r = if (R > 1) b.openIf(sub.eq(0)) else null;
                const head_base = h_in_tg.mul(SPT - 1);
                const m_all = b.local(.float, M.rvalue());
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

        var first_row = if (R > 1) b.openIf(sub.eq(0)) else null;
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
        if (first_row) |*scope| scope.close();
    }
};

fn liveSplits(b: *Builder, kv_len: Value, splits: i32) Value {
    return b.min(splits, kv_len.add(simd_width - 1).div(simd_width));
}

/// fa_vec_reduce: merges the fa_vec split partials.
pub const FaVecReduce = struct {
    pub const Cfg = struct {
        splits: i32,
        splits_per_tg: i32 = 1,
        head_dim: i32,
    };

    pub const simdgroups = 8;

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_vec_reduce",
        .inputs = &.{ "htmp", "token_index" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        const a = try b.declareArgs(.{
            .args = .{ .constant_struct = FaVec.Args },
            .htmp = .{ .buffer = .{ .type = .char, .const_ = true, .restrict = true } },
            .token_index = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } },
            .dst = .{ .buffer = .{ .type = .char, .restrict = true } },
            .tgpig = .{ .threadgroup_position_in_grid = .uint2 },
            .tgpg = .{ .threadgroups_per_grid = .uint2 },
            .tiisg = .{ .thread_index_in_simdgroup = .ushort },
            .sgitg = .{ .simdgroup_index_in_threadgroup = .ushort },
        });
        const NWG = cfg.splits;
        const SPT = cfg.splits_per_tg;
        if (NWG > 4 * simd_width) std.debug.panic("fa_vec_reduce: {d} splits, at most {d}", .{ NWG, 4 * simd_width });
        const NP = @divFloor(NWG + simd_width - 1, simd_width);
        const DV = cfg.head_dim;
        const DV4 = @divExact(DV, 4);
        const full: metal.LoopOpts = .{ .unroll = .full };

        const rid = a.tgpig.at(0).to(.ulong);
        const r = a.tgpig.at(0).div(a.args.field("num_heads").to(.uint)).to(.int);
        const i = a.tgpig.at(1).to(.int).mul(simdgroups).add(a.sgitg.to(.int));
        const dst4 = a.dst.to(.bfloat4).add(rid.mul(DV4));
        const raw_live = liveSplits(b, b.min(a.token_index.load(r).add(1), a.args.field("k_len")), NWG * SPT);
        const live = if (SPT > 1)
            b.ternary(raw_live.gt(0), raw_live.add(SPT - 1).div(SPT), b.constant(.int, 0))
        else
            raw_live;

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
        const m = b.simdMax(mx.rvalue());
        const sum = b.local(.float, 0.0);
        var weigh = b.openForOpts(b.constant(.short, 0), NP, 1, full);
        {
            const j = weigh.iv;
            Mj.store(j, b.fast().exp2(Mj.load(j).sub(m)));
            sum.assign(sum.add(Sj.load(j).mul(Mj.load(j))));
            weigh.close();
        }
        const S = b.simdSum(sum.rvalue());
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

/// fa_tiled: FlashAttention-2 over 8x8 simdgroup matrices (Apple M1-M4 Steel).
/// Supports causal & non-causal, sliding window, GQA, BF16 & F16, and zeroing
/// queries past `live`.
pub const FaTiled = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_size: i32,
        bq: i32 = 32,
        tile_kv: i32 = 32,
        num_threads: i32 = 128,
        causal: bool = true,
        has_window: bool = false,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_tiled",
        .inputs = &.{ "q", "k", "v", "token_index", "live" },
        .outputs = &.{"out"},
        .constants = &.{ "num_kv_heads", "scale", "q_len", "k_len", "sliding_window" },
        .run = run,
    });

    fn supported(cfg: Cfg) bool {
        const tile = tileConfig(cfg.head_size) orelse return false;
        return (cfg.dtype.eql(.half) or cfg.dtype.eql(.bfloat)) and
            cfg.bq == tile[0] and cfg.tile_kv == tile[1] and cfg.num_threads == tile[2];
    }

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
        return @intCast(@max(cfg.bq, 2 * cfg.tile_kv) * ld * elem_bytes);
    }

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!supported(cfg)) std.debug.panic("fa_tiled: {s} at head size {d} and tiles {d}, {d}, {d} unsupported", .{ cfg.dtype.name(), cfg.head_size, cfg.bq, cfg.tile_kv, cfg.num_threads });
        const T = cfg.dtype;
        const int_arg: ArgSpec = .{ .constant = .int };
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const a = try b.declareArgs(.{
            .out = .{ .buffer = .{ .type = T, .restrict = true } },
            .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .k = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .v = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .token_index = int_in,
            .live = int_in,
            .num_kv_heads = int_arg,
            .scale = .{ .constant = .float },
            .q_len = int_arg,
            .k_len = int_arg,
            .sliding_window = int_arg,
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
        const q_pos_start = a.tgp.y().to(.int).mul(BQ);
        const batch = a.tgp.z().to(.int);
        const num_heads = a.tgpg.x().to(.int);
        const kv_head_idx = head_idx.div(num_heads.div(a.num_kv_heads));
        const q_stride = num_heads.mul(HEAD_SIZE);
        const kv_token_stride = a.num_kv_heads.mul(HEAD_SIZE);

        const block_rows = b.min(BQ, a.q_len.sub(q_pos_start));
        b.returnIf(block_rows.le(0));

        const live = a.live.load(0);
        const valid_q = b.min(block_rows, b.max(0, live.sub(q_pos_start)));
        const out_base = a.out.add(batch.mul(a.q_len).add(q_pos_start).to(.long).mul(q_stride).add(head_idx.mul(HEAD_SIZE)));

        var dead = b.openIf(valid_q.le(0));
        {
            const zero_v = b.constant(.uint4, 0);
            var zero = b.openFor(thread_idx, block_rows.mul(HEAD_VEC), NUM_THREADS);
            {
                const i = zero.iv;
                const r = i.div(HEAD_VEC);
                const dv = i.rem(HEAD_VEC);
                out_base.add(r.to(.long).mul(q_stride).add(dv.mul(VEC_IO))).to(.uint4).store(0, zero_v);
                zero.close();
            }
            b.return_();
            dead.close();
        }

        // Query i of the batch row is at position context_len + i.
        const context_len = if (cfg.causal) a.token_index.load(batch) else b.constant(.int, 0);
        const seq_len = if (cfg.causal) b.min(a.k_len, context_len.add(live)) else a.k_len;
        const kv_base = batch.to(.long).mul(a.k_len).mul(kv_token_stride).add(kv_head_idx.mul(HEAD_SIZE));

        const LD: i32 = HEAD_SIZE + VEC_IO;
        const LD_VEC: i32 = @divExact(LD, VEC_IO);
        const Q_smem = a.shared_mem.to(T);
        const K_smem = Q_smem;
        const V_smem = K_smem.add(TILE_KV * LD);
        const scale_log2 = a.scale.mul(@as(f32, std.math.log2e));

        const q_base = a.q.add(batch.mul(a.q_len).add(q_pos_start).to(.long).mul(q_stride).add(head_idx.mul(HEAD_SIZE)));
        const Q_smem_v = Q_smem.to(.uint4);
        var load_q = b.openFor(thread_idx, BQ * HEAD_VEC, NUM_THREADS);
        {
            const i = load_q.iv;
            const r = i.div(HEAD_VEC);
            const dv = i.rem(HEAD_VEC);
            var value = b.openIfElse(r.lt(valid_q), .{.uint4});
            {
                value.yieldThen(.{q_base.add(r.to(.long).mul(q_stride).add(dv.mul(VEC_IO))).to(.uint4).load(0)});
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
        const max_score = b.local(.float, masked_score);
        const sum_score = b.local(.float, 0.0);
        const o_tile = SteelTile(.float, 1, TD).initZero(b);
        const s_tile = SteelTile(.float, 1, TK).initUndefined(b);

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
                    const off = kv_base.add(kv_pos.to(.long).mul(kv_token_stride));
                    const k_ptr = a.k.add(off);
                    const v_ptr = a.v.add(off);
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
            var tile_no_mask = tile_start.add(TILE_KV).le(seq_len);
            if (cfg.causal) tile_no_mask = tile_no_mask.bitAnd(tile_start.add(TILE_KV - 1).le(min_q_pos));
            if (cfg.has_window) tile_no_mask = tile_no_mask.bitAnd(tile_start.ge(max_q_pos.add(1).sub(a.sliding_window)));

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
                        const s = sv.at(@as(i32, @intCast(jj))).mul(scale_log2);
                        const kv_pos = tile_start.add(@as(i32, @intCast(k * 8 + jj))).add(coord.col);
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
            const was_empty = prev_max.le(masked_score);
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

        const O_smem_v = O_smem.to(.uint4);
        var write_out = b.openFor(thread_idx, block_rows.mul(HEAD_VEC), NUM_THREADS);
        {
            const i = write_out.iv;
            const r = i.div(HEAD_VEC);
            const dv = i.rem(HEAD_VEC);
            const value = b.ternary(r.lt(valid_q), O_smem_v.load(r.mul(LD_VEC).add(dv)), b.constant(.uint4, 0));
            out_base.add(r.to(.long).mul(q_stride).add(dv.mul(VEC_IO))).to(.uint4).store(0, value);
            write_out.close();
        }
    }
};

test "the flash attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]i32{ 32, 64, 128, 256, 512 }) |head_dim| {
        for ([_][3]i32{ .{ 1, 1, 1 }, .{ 4, 1, 1 }, .{ 2, 4, 4 }, .{ 2, 8, 4 }, .{ 4, 128, 2 } }) |launch| {
            allocator.free(try FaVec.Kernel.emit(allocator, .{ .head_dim = head_dim, .heads = launch[0], .splits = launch[1], .splits_per_tg = launch[2] }));
        }
        for ([_][2]i32{ .{ 8, 4 }, .{ 64, 2 } }) |red| {
            allocator.free(try FaVecReduce.Kernel.emit(allocator, .{ .splits = red[0], .splits_per_tg = red[1], .head_dim = head_dim }));
        }
    }
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_size| {
            const tile = FaTiled.tileConfig(head_size).?;
            for ([_]bool{ true, false }) |causal| {
                for ([_]bool{ false, true }) |has_window| {
                    allocator.free(try FaTiled.Kernel.emit(allocator, .{
                        .dtype = dtype,
                        .head_size = head_size,
                        .bq = tile[0],
                        .tile_kv = tile[1],
                        .num_threads = tile[2],
                        .causal = causal,
                        .has_window = has_window,
                    }));
                }
            }
        }
    }
}

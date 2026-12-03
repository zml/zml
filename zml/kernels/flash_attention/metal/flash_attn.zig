//! Metal flash attention over contiguous `[batch, keys, kv_heads, head_dim]`
//! K/V, causal from `token_index`: fa_vec and fa_vec_reduce for decode,
//! fa_tiled otherwise.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const steel = @import("zml/kernels/attention/metal").steel;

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

    fn storeOutput(self: VecRow, b: *Builder, dst_ptr: Value, o: Value, scale: Value) void {
        self.forEachSlot(b, .{ .dst = dst_ptr, .o = o, .s = scale }, struct {
            fn op(_: *Builder, c: anytype, slot: Value, col: Value) void {
                c.dst.store(col, c.o.load(slot).mul(c.s).to(.bfloat4));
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
    };

    pub const HostArgs = extern struct {
        num_heads: i32,
        n_kv: i32,
        k_len: i32,
        scale: f32,
    };

    pub const Args: metal.Struct = .of("fa_vec_args", HostArgs);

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
        const char_in: ArgSpec = .{ .buffer = .{ .type = .char, .const_ = true, .restrict = true } };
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
        const HG = cfg.heads;
        const NWG = cfg.splits;
        const full: metal.LoopOpts = .{ .unroll = .full };

        const num_heads = a.args.field("num_heads");
        const n_kv = a.args.field("n_kv");
        const group = num_heads.div(n_kv);
        const groups = group.div(HG);
        const r = a.tgpig.at(2).to(.int);
        const tg_head = a.tgpig.at(1).to(.int);
        const ikv = tg_head.div(groups);
        const iq2 = ikv.mul(group).add(tg_head.rem(groups).mul(HG)).add(a.sgitg.rem(HG).to(.int));
        const iwg = a.tgpig.at(0).to(.int).mul(a.nsg.div(HG).to(.int)).add(a.sgitg.div(HG).to(.int));
        const rid = r.to(.long).mul(num_heads.to(.uint)).add(iq2);
        const nrows = a.tgpg.at(2).to(.long).mul(num_heads.to(.uint));

        const kv_len = b.min(a.token_index.load(r).add(1), a.args.field("k_len"));
        const live = if (NWG > 1) liveSplits(b, kv_len, NWG) else b.lift(@as(i32, 1));

        if (NWG > 1) b.returnIf(iwg.ge(live));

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

        const scale_log2 = a.args.field("scale").mul(log2e);
        const S = b.local(.float, 0.0);
        const M = b.local(.float, masked_score);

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

        var first_row = if (R > 1) b.openIf(sub.eq(0)) else null;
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
        if (NWG > 4 * simd_width) std.debug.panic("fa_vec_reduce: {d} splits, at most {d}", .{ NWG, 4 * simd_width });
        const NP = @divFloor(NWG + simd_width - 1, simd_width);
        const DV = cfg.head_dim;
        const DV4 = @divExact(DV, 4);
        const full: metal.LoopOpts = .{ .unroll = .full };

        const rid = a.tgpig.at(0).to(.ulong);
        const r = a.tgpig.at(0).div(a.args.field("num_heads").to(.uint)).to(.int);
        const i = a.tgpig.at(1).to(.int).mul(simdgroups).add(a.sgitg.to(.int));
        const dst4 = a.dst.to(.bfloat4).add(rid.mul(DV4));
        const live = liveSplits(b, b.min(a.token_index.load(r).add(1), a.args.field("k_len")), NWG);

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
/// Supports causal & non-causal, GQA, BF16 & F16, and zeroing queries past
/// `live`.
pub const FaTiled = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_size: i32,
        causal: bool = true,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_tiled",
        .inputs = &.{ "q", "k", "v", "token_index", "live" },
        .outputs = &.{"out"},
        .constants = &.{ "num_kv_heads", "scale", "q_len", "k_len" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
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
                else => std.debug.panic("fa_tiled: head size {d} unsupported", .{cfg.head_size}),
            },
            else => std.debug.panic("fa_tiled: {s} unsupported", .{cfg.dtype.name()}),
        }
    }

    /// K/V rows of the batch row and KV head, `stride` elements apart.
    const Rows = struct {
        base: Value,
        stride: Value,

        pub fn offset(self: Rows, pos: Value) Value {
            return self.base.add(pos.to(.long).mul(self.stride));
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
        const kv_base = batch.to(.long).mul(a.k_len).mul(kv_token_stride).add(kv_head_idx.mul(HEAD_SIZE));
        steel.attend(b, scalar, HEAD_SIZE, .{ .tid = thread_idx, .sg = a.sg_idx, .lane = a.lane }, a.shared_mem, .{
            .q = a.q.add(batch.mul(a.q_len).add(q_pos_start).to(.long).mul(q_stride).add(head_idx.mul(HEAD_SIZE))),
            .out = out_base,
            .q_stride = q_stride,
            .valid_q = valid_q,
            .zero_rows_to = block_rows,
            .seq_len = if (cfg.causal) b.min(a.k_len, context_len.add(live)) else a.k_len,
            .context_len = context_len,
            .q_pos_start = q_pos_start,
            .scale = a.scale,
            .causal = cfg.causal,
        }, a.k, a.v, Rows{ .base = kv_base, .stride = kv_token_stride });
    }
};

test "the flash attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]i32{ 32, 64, 128, 256, 512 }) |head_dim| {
        for ([_][2]i32{ .{ 1, 1 }, .{ 4, 1 }, .{ 2, 4 }, .{ 4, 128 } }) |launch| {
            allocator.free(try FaVec.Kernel.emit(allocator, .{ .head_dim = head_dim, .heads = launch[0], .splits = launch[1] }));
        }
        for ([_]i32{ 8, 128 }) |splits| {
            allocator.free(try FaVecReduce.Kernel.emit(allocator, .{ .splits = splits, .head_dim = head_dim }));
        }
    }
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_size| {
            for ([_]bool{ true, false }) |causal| {
                allocator.free(try FaTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_size = head_size, .causal = causal }));
            }
        }
    }
}

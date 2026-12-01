//! Unified pure-Zig `dsl/metal` MoE QMM kernels for both Apple M5+ NAX (`16x16`
//! `NaxTile`) and Apple M1–M4 Steel (`8x8` `SteelTile`) tiers:
//! - `QmmNax` (`moe_qmm_nax`): expert-aligned NAX `BM in {16, 32, 64}` (`BK=64, TGP=128`)
//! - `QmmNaxPacked` (`moe_qmm_nax_packed`): multi-expert packed NAX `BM=16, BN=128, BK=64`
//! - `QmmSteel` (`moe_qmm_steel`): expert-aligned Steel `BM in {16, 32}` (`BK=32`)
//! - `QmmSteelPacked` (`moe_qmm_steel_packed`): multi-expert packed Steel `BM=16, BN=32, BK=32`
//!
//! Shares `loadXsTile`, `MoeWsLoader`, segment scanning, and epilogue scatter across
//! both tiers and modes via comptime specialization, while preserving NAX `direct_x` /
//! `direct_out` fast paths, `.required_threads_per_threadgroup = true`, and Steel `f32`.

const std = @import("std");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const Builder = metal.Builder;
const NaxCoord = metal.NaxCoord;
const NaxTile = metal.NaxTile;
const Scalar = metal.Scalar;
const SteelTile = metal.SteelTile;
const Type = metal.Type;
const Value = metal.Value;

const common = @import("common.zig");
const ActCfg = common.ActCfg;
const QuantMode = common.QuantMode;

pub const Tier = enum { nax, steel };

pub fn bnForBm(tier: Tier, bm: u32) u32 {
    return switch (tier) {
        .nax => if (bm == 16) 128 else 64,
        .steel => if (bm == 32) 64 else 32,
    };
}

pub fn tgpForBm(tier: Tier, bm: u32) u32 {
    return switch (tier) {
        .nax => 128,
        .steel => if (bm == 32) 128 else 64,
    };
}

pub fn threadgroupMemory(tier: Tier, bm: u32, act_scalar: Scalar, packed_mode: bool) u64 {
    const elem_bytes: u64 = act_scalar.size();
    const bk_pad: u64 = (if (tier == .nax) @as(u64, 64) else 32) + 16 / elem_bytes;
    const bn: u64 = bnForBm(tier, bm);
    const smem_xw: u64 = (bn + bm) * bk_pad * elem_bytes;
    const smem_y: u64 = @as(u64, bm) * bn * @sizeOf(f32);
    const smem_bytes: u64 = std.mem.alignForward(u64, if (packed_mode) smem_xw else @max(smem_xw, smem_y), 16);
    const aux_arrays: u64 = if (packed_mode) 4 else 3;
    return std.mem.alignForward(u64, smem_bytes + aux_arrays * @as(u64, bm) * @sizeOf(i32), 16);
}

/// Coalesced 2-thread-per-row weight loader parameterized over `(bk, bn, bk_pad, tgp_size, act_scalar)`:
/// - NAX (`bk=64, tgp=128`): 32 elems/thread, `iters = (bn * 2) / 128` (1 for `bn=64`, 2 for `bn=128`)
/// - Steel (`bk=32, tgp=64|128`): 16 elems/thread, `iters = 1`
fn MoeWsLoader(comptime act_scalar: Scalar, comptime bk: usize, comptime bn: usize, comptime bk_pad: usize, comptime tgp_size: usize) type {
    const elems_per_thr: usize = bk / 2;
    const rows_per_iter: usize = tgp_size / 2;
    const iters: usize = bn / rows_per_iter;
    comptime {
        if (iters * rows_per_iter != bn) @compileError("MoeWsLoader: bn must be divisible by tgp_size / 2");
        if (elems_per_thr % 16 != 0) @compileError("MoeWsLoader: elems_per_thr must be a multiple of 16");
    }
    const is_16bit = (act_scalar == .bfloat or act_scalar == .half);
    const act_type: Type = .{ .scalar = act_scalar };
    const vec4: Type = .vec(act_scalar, 4);

    return struct {
        const Self = @This();

        mode: QuantMode,
        act_cfg: ActCfg,
        kk0: Value,
        k_dim: Value,
        k_aligned_vec: Value,
        valid_n: [iters]Value,
        dst_ptr: [iters]Value,
        w_row: [iters]Value,
        s_row: [iters]Value,
        pc_scale: [iters]Value,

        pub fn init(b: *Builder, mode: QuantMode, act_cfg: ActCfg, ws: Value, w_base: Value, s_base: Value, e: Value, y_col: Value, k_dim: Value, n_dim: Value, tid: Value) Self {
            const kk0 = tid.bitAnd(1).mul(@as(i32, elems_per_thr));
            const local_row = tid.shr(1);
            const e_u64 = e.to(.ulong);
            const n_u64 = n_dim.to(.ulong);
            const k_u64 = k_dim.to(.ulong);
            const nb_u64 = n_dim.add(127).div(128).to(.ulong);
            const kb_u64 = k_dim.add(127).div(128).to(.ulong);
            const row_w_bytes = switch (mode) {
                .none => k_u64.mul(@as(u64, act_scalar.size())),
                .mxfp4, .nvfp4 => k_u64.div(@as(u64, 2)),
                .fp8_block128, .fp8_per_channel, .mxfp8 => k_u64,
            };
            const kk0_w_bytes = switch (mode) {
                .none => kk0.to(.ulong).mul(@as(u64, act_scalar.size())),
                .mxfp4, .nvfp4 => kk0.shr(1).to(.ulong),
                .fp8_block128, .fp8_per_channel, .mxfp8 => kk0.to(.ulong),
            };

            var self: Self = .{
                .mode = mode,
                .act_cfg = act_cfg,
                .kk0 = kk0,
                .k_dim = k_dim,
                .k_aligned_vec = switch (mode) {
                    .none => if (is_16bit) k_dim.bitAnd(7).eq(0) else k_dim.bitAnd(3).eq(0),
                    else => k_dim.bitAnd(15).eq(0),
                },
                .valid_n = undefined,
                .dst_ptr = undefined,
                .w_row = undefined,
                .s_row = undefined,
                .pc_scale = undefined,
            };

            inline for (0..iters) |it| {
                const n_row = if (it == 0) local_row else local_row.add(@as(i32, @intCast(it * rows_per_iter)));
                const n = y_col.add(n_row);
                const safe_n = b.min(n, n_dim.sub(1));
                const en = e_u64.mul(n_u64).add(safe_n.to(.ulong));

                self.dst_ptr[it] = ws.add(n_row.mul(@as(i32, bk_pad)).add(kk0));
                self.valid_n[it] = n.lt(n_dim);
                self.w_row[it] = w_base.add(en.mul(row_w_bytes).add(kk0_w_bytes));
                self.pc_scale[it] = b.constant(.float, 256.0);
                self.s_row[it] = switch (mode) {
                    .fp8_block128 => s_base.add(e_u64.mul(nb_u64).add(safe_n.shr(7).to(.ulong)).mul(kb_u64).mul(@as(u64, if (act_cfg.scale_f32) 4 else 2))),
                    .fp8_per_channel => blk: {
                        self.pc_scale[it] = common.loadF8Scale(act_cfg, s_base, en).mul(256.0);
                        break :blk s_base;
                    },
                    .mxfp8 => s_base.add(en.mul(k_u64.div(@as(u64, 32)))),
                    .mxfp4, .nvfp4 => s_base.add(en.mul(k_u64.div(@as(u64, if (mode == .nvfp4) 16 else 32)))),
                    .none => s_base,
                };
            }
            return self;
        }

        fn emitFp4Group16(self: Self, b: *Builder, dst: Value, w_ptr: Value, s_row: Value, kg: Value, comptime grp: usize) void {
            const off: i32 = @intCast(grp * 16);
            const sc = if (self.mode == .nvfp4)
                common.decE4m3ScaleX2p22(b, s_row.load(kg.shr(4)))
            else
                common.decE8m0Scale(b, s_row.load(kg.shr(5)), 16384.0);
            const q2 = w_ptr.add(@as(i32, @intCast(grp * 8))).to(.uint2).load(0);
            inline for (0..2) |wi| {
                const v0, const v1 = common.dec8E2m1Over16384(b, q2.at(@as(i32, @intCast(wi))));
                common.storeFloat4AsVec4(act_scalar, dst, off + @as(i32, @intCast(wi * 8)), v0.mul(sc));
                common.storeFloat4AsVec4(act_scalar, dst, off + @as(i32, @intCast(wi * 8 + 4)), v1.mul(sc));
            }
        }

        fn loadFp4Group16(self: Self, b: *Builder, dst: Value, w_ptr: Value, s_row: Value, k0: Value, comptime grp: usize) void {
            const off: i32 = @intCast(grp * 16);
            const kg = if (grp == 0) k0 else k0.add(off);
            if (grp == 0) {
                self.emitFp4Group16(b, dst, w_ptr, s_row, kg, grp);
            } else {
                var if_g = b.openIfElse(kg.lt(self.k_dim), .{});
                {
                    self.emitFp4Group16(b, dst, w_ptr, s_row, kg, grp);
                    if_g.elseBranch();
                }
                {
                    inline for (0..4) |z| dst.add(off + @as(i32, @intCast(z * 4))).to(vec4).store(0, b.constant(vec4, 0.0));
                    if_g.close();
                }
            }
        }

        fn loadScalarTail(self: Self, b: *Builder, dst: Value, w_ptr: Value, k0: Value, sc: ?Value) void {
            var i_loop = b.openFor(0, @as(i32, elems_per_thr), 1);
            {
                const i = i_loop.iv;
                var in_b = b.openIfElse(k0.add(i).lt(self.k_dim), .{});
                {
                    const val = if (sc) |s| blk: {
                        const v = common.dec1E4m3Over256(w_ptr.load(i)).mul(s);
                        break :blk if (act_scalar == .float) v else v.to(act_type);
                    } else w_ptr.load(i);
                    dst.store(i, val);
                    in_b.elseBranch();
                }
                {
                    dst.store(i, b.constant(act_type, 0.0));
                    in_b.close();
                }
                i_loop.close();
            }
        }

        pub fn load(self: Self, b: *Builder, k_base: Value) void {
            const k0 = k_base.add(self.kk0);
            const full_chunk = k0.add(@as(i32, elems_per_thr)).le(self.k_dim);

            inline for (0..iters) |it| {
                const dst = self.dst_ptr[it];
                var if_valid = b.openIfElse(self.valid_n[it].bitAnd(k0.lt(self.k_dim)), .{});
                {
                    switch (self.mode) {
                        .none => {
                            const w_ptr = self.w_row[it].to(act_type).add(k_base.to(.ulong));
                            var if_vec = b.openIfElse(full_chunk.bitAnd(self.k_aligned_vec), .{});
                            {
                                if (is_16bit) {
                                    inline for (0..elems_per_thr / 8) |j| {
                                        const off: i32 = @intCast(j * 8);
                                        const h0, const h1 = common.splitUint4ToHalf4Pair(b, act_scalar, w_ptr.add(off).to(.uint4).load(0));
                                        dst.add(off).to(vec4).store(0, h0);
                                        dst.add(off + 4).to(vec4).store(0, h1);
                                    }
                                } else {
                                    inline for (0..elems_per_thr / 4) |j| {
                                        const off: i32 = @intCast(j * 4);
                                        dst.add(off).to(.float4).store(0, w_ptr.add(off).to(.float4).load(0));
                                    }
                                }
                                if_vec.elseBranch();
                            }
                            {
                                self.loadScalarTail(b, dst, w_ptr, k0, null);
                                if_vec.close();
                            }
                        },
                        .fp8_block128, .fp8_per_channel, .mxfp8 => {
                            const w_ptr = self.w_row[it].add(k_base.to(.ulong));
                            const sc = switch (self.mode) {
                                .fp8_block128 => common.loadF8Scale(self.act_cfg, self.s_row[it], k0.shr(7)).mul(256.0),
                                .fp8_per_channel => self.pc_scale[it],
                                .mxfp8 => common.decE8m0Scale(b, self.s_row[it].load(k0.shr(5)), 256.0),
                                else => unreachable,
                            };
                            var if_vec = b.openIfElse(full_chunk.bitAnd(self.k_aligned_vec), .{});
                            {
                                inline for (0..elems_per_thr / 16) |j| {
                                    const off: i32 = @intCast(j * 16);
                                    const q = w_ptr.add(off).to(.uint4).load(0);
                                    inline for (0..4) |sub| {
                                        const v = common.dec4E4m3Over256(b, q.at(@as(i32, @intCast(sub)))).mul(sc);
                                        common.storeFloat4AsVec4(act_scalar, dst, off + @as(i32, @intCast(sub * 4)), v);
                                    }
                                }
                                if_vec.elseBranch();
                            }
                            {
                                self.loadScalarTail(b, dst, w_ptr, k0, sc);
                                if_vec.close();
                            }
                        },
                        .mxfp4, .nvfp4 => {
                            const w_ptr = self.w_row[it].add(k_base.shr(1).to(.ulong));
                            if (comptime elems_per_thr == 32) {
                                var if_vec = b.openIfElse(full_chunk.bitAnd(self.k_dim.bitAnd(31).eq(0)), .{});
                                {
                                    const q = w_ptr.to(.uint4).load(0);
                                    const sc0, const sc1 = if (self.mode == .nvfp4) blk: {
                                        const g0 = k0.shr(4);
                                        break :blk .{
                                            common.decE4m3ScaleX2p22(b, self.s_row[it].load(g0)),
                                            common.decE4m3ScaleX2p22(b, self.s_row[it].load(g0.add(1))),
                                        };
                                    } else blk: {
                                        const sc_both = common.decE8m0Scale(b, self.s_row[it].load(k0.shr(5)), 16384.0);
                                        break :blk .{ sc_both, sc_both };
                                    };
                                    inline for (0..4) |sub| {
                                        const sc = if (sub < 2) sc0 else sc1;
                                        const v0, const v1 = common.dec8E2m1Over16384(b, q.at(@as(i32, @intCast(sub))));
                                        common.storeFloat4AsVec4(act_scalar, dst, @as(i32, @intCast(sub * 8)), v0.mul(sc));
                                        common.storeFloat4AsVec4(act_scalar, dst, @as(i32, @intCast(sub * 8 + 4)), v1.mul(sc));
                                    }
                                    if_vec.elseBranch();
                                }
                                {
                                    inline for (0..2) |grp| self.loadFp4Group16(b, dst, w_ptr, self.s_row[it], k0, grp);
                                    if_vec.close();
                                }
                            } else {
                                inline for (0..elems_per_thr / 16) |grp| self.loadFp4Group16(b, dst, w_ptr, self.s_row[it], k0, grp);
                            }
                        },
                    }
                    if_valid.elseBranch();
                }
                {
                    inline for (0..elems_per_thr / 4) |j| dst.add(@as(i32, @intCast(j * 4))).to(vec4).store(0, b.constant(vec4, 0.0));
                    if_valid.close();
                }
            }
        }
    };
}

const BaseCfg = struct {
    mode: QuantMode,
    act_scalar: Scalar,
    act: ActCfg,
};

fn QmmEmitter(comptime tier: Tier, comptime packed_mode: bool, comptime act_scalar: Scalar, comptime bm: usize) type {
    const bk: usize = if (tier == .nax) 64 else 32;
    const bk_pad: usize = comptime bk + 16 / act_scalar.size();
    const bn: usize = comptime @intCast(bnForBm(tier, @intCast(bm)));
    const wm: usize = if (tier == .nax) (if (bm == 16) 1 else 2) else (if (bm == 32) 2 else 1);
    const wn: usize = if (tier == .nax and bm == 16) 4 else 2;
    const tgp_size: usize = wm * wn * 32;
    const frag: usize = if (tier == .nax) 16 else 8;
    const sm: usize = bm / wm;
    const sn: usize = bn / wn;
    const tm_tiles: usize = sm / frag;
    const tn_tiles: usize = sn / frag;
    const is_16bit = (act_scalar == .bfloat or act_scalar == .half);
    const act_type: Type = .{ .scalar = act_scalar };
    const vec4: Type = .vec(act_scalar, 4);
    const DTile = if (tier == .nax) NaxTile(.float, tm_tiles, tn_tiles) else SteelTile(.float, tm_tiles, tn_tiles);
    const Coord = if (tier == .nax) NaxCoord else void;
    const WsLoader = MoeWsLoader(act_scalar, bk, bn, bk_pad, tgp_size);

    comptime {
        if (packed_mode and bm * bn * 4 > bn * bk_pad * act_scalar.size())
            @compileError("Ys_f32 must fit inside Ws without clobbering Xs");
    }

    return struct {
        const Self = @This();

        b: *Builder,
        cfg: BaseCfg,
        x: Value,
        w: Value,
        scale: Value,
        gu_gscale: Value,
        dn_gscale: Value,
        out: Value,
        p: Value,
        ws: Value,
        xs: Value,
        ys_f32: Value,
        row_orig: Value,
        row_x_idx: Value,
        row_rw: Value,
        y_row: Value,
        y_col: Value,
        tid: Value,
        tm: Value,
        tn: Value,
        sgp_sm: Value,
        sgp_sn: Value,
        x_sgp: Value,
        coord: Coord,
        direct_x: ?Value,
        direct_out: ?Value,
        d_tile: DTile,

        fn loadXsTile(self: Self, row_start: Value, row_count: Value, k_base: Value, gs_g: Value, gs_u: Value) void {
            const b = self.b;
            const k_dim = self.p.field("k");
            const k_u64 = k_dim.to(.ulong);
            const x_stride = if (self.cfg.act.kind.isGated()) k_u64.mul(@as(u64, 2)) else k_u64;

            if (is_16bit and !self.cfg.act.hasInputTransform()) {
                const fast_ok = k_base.add(@as(i32, bk)).le(k_dim).bitAnd(k_dim.bitAnd(7).eq(0));
                var if_fast = b.openIfElse(fast_ok, .{});
                {
                    const chunks_per_row: i32 = @intCast(bk / 8);
                    var ch_loop = b.openFor(self.tid, row_count.mul(chunks_per_row), @as(i32, tgp_size));
                    {
                        const ch = ch_loop.iv;
                        const m = row_start.add(ch.div(chunks_per_row));
                        const kk = ch.rem(chunks_per_row).mul(8);
                        const src = self.x.add(self.row_x_idx.load(m).to(.ulong).mul(x_stride).add(k_base.add(kk).to(.ulong)));
                        const h0, const h1 = common.splitUint4ToHalf4Pair(b, act_scalar, src.to(.uint4).load(0));
                        const dst = self.xs.add(m.mul(@as(i32, bk_pad)).add(kk));
                        dst.to(vec4).store(0, h0);
                        dst.add(4).to(vec4).store(0, h1);
                        ch_loop.close();
                    }
                    if_fast.elseBranch();
                }
                {
                    self.loadXsTileGeneral(row_start, row_count, k_base, k_dim, x_stride, gs_g, gs_u);
                    if_fast.close();
                }
            } else {
                self.loadXsTileGeneral(row_start, row_count, k_base, k_dim, x_stride, gs_g, gs_u);
            }
        }

        fn loadXsTileGeneral(self: Self, row_start: Value, row_count: Value, k_base: Value, k_dim: Value, x_stride: Value, gs_g: Value, gs_u: Value) void {
            const b = self.b;
            const chunks_per_row: i32 = @intCast(bk / 4);
            var ch_loop = b.openFor(self.tid, row_count.mul(chunks_per_row), @as(i32, tgp_size));
            {
                const ch = ch_loop.iv;
                const m = row_start.add(ch.div(chunks_per_row));
                const kk = ch.rem(chunks_per_row).mul(4);
                const k = k_base.add(kk);
                const dst = self.xs.add(m.mul(@as(i32, bk_pad)).add(kk));

                var if_oob = b.openIfElse(k.ge(k_dim), .{});
                {
                    dst.to(vec4).store(0, b.constant(vec4, 0.0));
                    if_oob.elseBranch();
                }
                {
                    const src = self.x.add(self.row_x_idx.load(m).to(.ulong).mul(x_stride));
                    const aligned4 = k.add(4).le(k_dim).bitAnd(k_dim.bitAnd(3).eq(0));
                    var if_a4 = b.openIfElse(aligned4, .{});
                    {
                        if (!self.cfg.act.hasInputTransform()) {
                            dst.to(vec4).store(0, src.add(k).to(vec4).load(0));
                        } else {
                            const g = common.loadVec4AsFloat4(act_scalar, src, k);
                            const u = if (self.cfg.act.kind.isGated()) common.loadVec4AsFloat4(act_scalar, src, k_dim.add(k)) else b.constant(.float4, 0.0);
                            const y = common.applyAct4(b, self.cfg.act, g, u, gs_g, gs_u, self.row_rw.load(m), self.p.field("act_param0"), self.p.field("act_param1"));
                            common.storeFloat4AsVec4(act_scalar, dst, 0, y);
                        }
                        if_a4.elseBranch();
                    }
                    {
                        common.applyAct4Tail(b, act_scalar, self.cfg.act, src, dst, k, k_dim, gs_g, gs_u, self.row_rw.load(m), self.p.field("act_param0"), self.p.field("act_param1"), true);
                        if_a4.close();
                    }
                    if_oob.close();
                }
                ch_loop.close();
            }
        }

        fn emitZeroXs(self: Self, tgp_bm: Value) void {
            const b = self.b;
            const chunks_per_row: i32 = @intCast(bk / 4);
            const total_chunks = if (packed_mode)
                b.constant(.int, @as(i32, bm * (bk / 4)))
            else
                b.constant(.int, @as(i32, bm)).sub(tgp_bm).mul(chunks_per_row);
            var ch_loop = b.openFor(self.tid, total_chunks, @as(i32, tgp_size));
            {
                const ch = ch_loop.iv;
                const m = if (packed_mode) ch.div(chunks_per_row) else tgp_bm.add(ch.div(chunks_per_row));
                const kk = ch.rem(chunks_per_row).mul(4);
                self.xs.add(m.mul(@as(i32, bk_pad)).add(kk)).to(vec4).store(0, b.constant(vec4, 0.0));
                ch_loop.close();
            }
        }

        fn emitMma(self: Self, k_base: Value) void {
            const b = self.b;
            const k_dim = self.p.field("k");
            switch (tier) {
                .nax => {
                    var kk1_loop = b.openFor(0, @as(i32, bk), 32);
                    {
                        const kk1 = kk1_loop.iv;
                        const a_tile = NaxTile(act_scalar, tm_tiles, 2).initUndefined(b);
                        const b_tile = NaxTile(act_scalar, tn_tiles, 2).initUndefined(b);
                        const xs_ptr = if (wm == 1) self.xs.add(kk1) else self.xs.add(self.tm.mul(@as(i32, bk_pad)).add(kk1));
                        if (self.direct_x) |dx| {
                            var if_dx = b.openIfElse(dx, .{});
                            {
                                const rem_k = k_dim.sub(k_base.add(kk1));
                                var done_k = b.openIf(rem_k.le(0));
                                {
                                    kk1_loop.breakLoop();
                                    done_k.close();
                                }
                                var if_full = b.openIfElse(self.sgp_sm.eq(@as(i32, sm)).bitAnd(rem_k.ge(32)), .{});
                                {
                                    a_tile.load(b, self.x_sgp.add(k_base.add(kk1)), k_dim, self.coord, .{ .vec4 = true });
                                    if_full.elseBranch();
                                }
                                {
                                    a_tile.loadSafe(b, self.x_sgp.add(k_base.add(kk1)), k_dim, self.sgp_sm, b.min(32, rem_k), self.coord);
                                    if_full.close();
                                }
                                if_dx.elseBranch();
                            }
                            {
                                a_tile.load(b, xs_ptr, @as(i32, bk_pad), self.coord, .{ .vec4 = true });
                                if_dx.close();
                            }
                        } else {
                            a_tile.load(b, xs_ptr, @as(i32, bk_pad), self.coord, .{ .vec4 = true });
                        }
                        b_tile.load(b, self.ws.add(self.tn.mul(@as(i32, bk_pad)).add(kk1)), @as(i32, bk_pad), self.coord, .{ .vec4 = true });
                        self.d_tile.matmulAccum(b, a_tile, b_tile, .{ .transpose_b = true });
                        kk1_loop.close();
                    }
                },
                .steel => {
                    inline for (0..bk / 8) |kk| {
                        const k_off: i32 = @intCast(kk * 8);
                        const a_tile = SteelTile(act_scalar, tm_tiles, 1).initUndefined(b);
                        const b_tile = SteelTile(act_scalar, 1, tn_tiles).initUndefined(b);
                        const xs_ptr = if (wm == 1) self.xs.add(k_off) else self.xs.add(self.tm.mul(@as(i32, bk_pad)).add(k_off));
                        a_tile.load(b, xs_ptr, @as(i32, bk_pad), .{});
                        b_tile.load(b, self.ws.add(self.tn.mul(@as(i32, bk_pad)).add(k_off)), @as(i32, bk_pad), .{ .transpose = true });
                        self.d_tile.matmulAccum(b, a_tile, b_tile, .{});
                    }
                },
            }
        }

        fn emitYsScatter(self: Self, e: Value, offset: Value, offset_next: Value) void {
            const b = self.b;
            const n_dim = self.p.field("n");
            const scatter = self.p.field("scatter_out_by_order");
            const ys_dst = if (wm == 1) self.ys_f32.add(self.tn) else self.ys_f32.add(self.tm.mul(@as(i32, bn)).add(self.tn));

            if (tier == .nax and wm > 1) {
                var has_sm = b.openIf(self.sgp_sm.gt(0));
                self.d_tile.store(b, ys_dst, @as(i32, bn), self.coord, .{ .vec4 = true });
                has_sm.close();
            } else switch (tier) {
                .nax => self.d_tile.store(b, ys_dst, @as(i32, bn), self.coord, .{ .vec4 = true }),
                .steel => self.d_tile.store(b, ys_dst, @as(i32, bn), .{}),
            }
            b.threadgroupBarrier(.mem_threadgroup);

            const m_init = self.tid.div(@as(i32, bn));
            const col = self.tid.rem(@as(i32, bn));
            var col_valid = b.openIf(self.y_col.add(col).lt(n_dim));
            {
                const dn_gs = common.getDownGScale(b, self.cfg.act, self.dn_gscale, e);
                const n_u64 = n_dim.to(.ulong);
                var m_loop = b.openFor(if (packed_mode) offset.add(m_init) else m_init, offset_next, @as(i32, tgp_size / bn));
                {
                    const m = m_loop.iv;
                    const sc = if (self.cfg.act.rw_mode == .after_down) dn_gs.mul(self.row_rw.load(m)) else dn_gs;
                    const v = self.ys_f32.load(m.mul(@as(i32, bn)).add(col)).mul(sc);
                    const dst_row = b.ternary(scatter.ne(0), self.row_orig.load(m), self.y_row.add(m)).to(.ulong);
                    common.storeOutElem(act_scalar, self.cfg.act, self.out, dst_row.mul(n_u64).add(self.y_col.add(col).to(.ulong)), v);
                    m_loop.close();
                }
                col_valid.close();
            }
            if (packed_mode) b.threadgroupBarrier(.mem_threadgroup);
        }

        fn emitSegment(self: Self, e: Value, offset: Value, offset_next: Value) void {
            const b = self.b;
            const k_dim = self.p.field("k");
            const n_dim = self.p.field("n");
            const gs_g, const gs_u = common.getGateUpGScales(b, self.cfg.act, self.gu_gscale, e);
            const ws_loader = WsLoader.init(b, self.cfg.mode, self.cfg.act, self.ws, self.w, self.scale, e, self.y_col, k_dim, n_dim, self.tid);
            if (packed_mode) self.d_tile.clear();

            const seg_rows = if (packed_mode) offset_next.sub(offset) else offset_next;
            var k_loop = b.openFor(0, k_dim, @as(i32, bk));
            {
                const k_base = k_loop.iv;
                if (self.direct_x) |dx| {
                    var need_xs = b.openIf(dx.eq(false));
                    self.loadXsTile(offset, seg_rows, k_base, gs_g, gs_u);
                    need_xs.close();
                } else {
                    self.loadXsTile(offset, seg_rows, k_base, gs_g, gs_u);
                }
                ws_loader.load(b, k_base);
                b.threadgroupBarrier(.mem_threadgroup);

                if (tier == .nax and wm > 1) {
                    var has_sm = b.openIf(self.sgp_sm.gt(0));
                    self.emitMma(k_base);
                    has_sm.close();
                } else {
                    self.emitMma(k_base);
                }
                b.threadgroupBarrier(.mem_threadgroup);
                k_loop.close();
            }

            if (tier == .nax) {
                if (self.direct_out) |dout| {
                    var if_dout = b.openIfElse(dout, .{});
                    {
                        var valid_sg = b.openIf(if (wm == 1) self.sgp_sn.gt(0) else self.sgp_sm.gt(0).bitAnd(self.sgp_sn.gt(0)));
                        {
                            const y_sgp = self.out.add(self.y_row.add(self.tm).to(.ulong).mul(n_dim.to(.ulong)).add(self.y_col.add(self.tn).to(.ulong)));
                            const fast_store = (if (packed_mode) offset.eq(0).bitAnd(offset_next.eq(@as(i32, sm))) else self.sgp_sm.eq(@as(i32, sm)))
                                .bitAnd(self.sgp_sn.eq(@as(i32, sn))).bitAnd(n_dim.bitAnd(3).eq(0));
                            var if_fast = b.openIfElse(fast_store, .{});
                            {
                                self.d_tile.store(b, y_sgp, n_dim, self.coord, .{ .vec4 = true });
                                if_fast.elseBranch();
                            }
                            {
                                if (packed_mode)
                                    self.d_tile.storeSlice(b, y_sgp, n_dim, offset, offset_next, 0, self.sgp_sn, self.coord)
                                else
                                    self.d_tile.storeSafe(b, y_sgp, n_dim, self.sgp_sm, self.sgp_sn, self.coord);
                                if_fast.close();
                            }
                            valid_sg.close();
                        }
                        if_dout.elseBranch();
                    }
                    {
                        self.emitYsScatter(e, offset, offset_next);
                        if_dout.close();
                    }
                    return;
                }
            }
            self.emitYsScatter(e, offset, offset_next);
        }

        pub fn emit(b: *Builder, cfg: BaseCfg) metal.FinishError!void {
            const out_type: Type = if (cfg.act.output_f32) .float else act_type;
            const a = if (packed_mode) try b.declareArgs(.{
                .x = .{ .buffer = .{ .type = act_type, .const_ = true } },
                .w = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .scale = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .order = .{ .buffer = .{ .type = .int, .const_ = true } },
                .sorted_experts = .{ .buffer = .{ .type = .int, .const_ = true } },
                .route_weights = .{ .buffer = .{ .type = .float, .const_ = true } },
                .gu_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .dn_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .out = .{ .buffer = .{ .type = out_type } },
                .p = .{ .constant_struct = common.MoeKernelParamsStruct },
                .shmem = .{ .threadgroup = .uchar },
                .tgid = .{ .threadgroup_position_in_grid = .uint3 },
                .sg = .{ .simdgroup_index_in_threadgroup = .uint },
                .sl = .{ .thread_index_in_simdgroup = .uint },
            }) else try b.declareArgs(.{
                .x = .{ .buffer = .{ .type = act_type, .const_ = true } },
                .w = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .scale = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .order = .{ .buffer = .{ .type = .int, .const_ = true } },
                .tile_table = .{ .buffer = .{ .type = .int4, .const_ = true } },
                .route_weights = .{ .buffer = .{ .type = .float, .const_ = true } },
                .gu_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .dn_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .out = .{ .buffer = .{ .type = out_type } },
                .p = .{ .constant_struct = common.MoeKernelParamsStruct },
                .shmem = .{ .threadgroup = .uchar },
                .tgid = .{ .threadgroup_position_in_grid = .uint3 },
                .sg = .{ .simdgroup_index_in_threadgroup = .uint },
                .sl = .{ .thread_index_in_simdgroup = .uint },
            });

            const k_dim = a.p.field("k");
            const n_dim = a.p.field("n");
            const e_dim = a.p.field("e");
            const stride_x_is_token = a.p.field("stride_x_is_token");
            const y_col = a.tgid.x().to(.int).mul(@as(i32, bn));

            const y_row, const tgp_bm, const e_aligned = if (packed_mode) blk: {
                const yr = a.tgid.y().to(.int).mul(@as(i32, bm));
                const bm_rows = b.clamp(a.p.field("r").sub(yr), 0, @as(i32, bm));
                b.returnIf(bm_rows.le(0).bitOr(y_col.ge(n_dim)));
                break :blk .{ yr, bm_rows, @as(Value, undefined) };
            } else blk: {
                const tile = a.tile_table.load(a.tgid.y());
                b.returnIf(tile.x().lt(0).bitOr(tile.x().ge(e_dim)).bitOr(tile.z().le(0)).bitOr(y_col.ge(n_dim)));
                break :blk .{ tile.y(), tile.z(), tile.x() };
            };

            const smem_xw: usize = comptime (bn + bm) * bk_pad * act_scalar.size();
            const smem_bytes: usize = comptime std.mem.alignForward(usize, if (packed_mode) smem_xw else @max(smem_xw, bm * bn * 4), 16);
            const ws = a.shmem.to(act_type);
            const row_orig = a.shmem.add(@as(i32, smem_bytes)).to(.int);
            const row_x_idx = a.shmem.add(@as(i32, smem_bytes + bm * 4)).to(.int);
            const row_rw = a.shmem.add(@as(i32, smem_bytes + bm * 8)).to(.float);
            const row_expert: Value = if (packed_mode) a.shmem.add(@as(i32, smem_bytes + bm * 12)).to(.int) else undefined;

            const sg = a.sg.to(.int);
            const sl = a.sl.to(.int);
            const tid = sg.mul(32).add(sl);
            const tm = if (wm == 1) b.constant(.int, 0) else sg.div(@as(i32, wn)).mul(@as(i32, sm));
            const tn = if (wm == 1) sg.mul(@as(i32, sn)) else sg.rem(@as(i32, wn)).mul(@as(i32, sn));
            const direct_x: ?Value = if (tier == .nax and !cfg.act.hasInputTransform())
                stride_x_is_token.eq(0).bitAnd(k_dim.ge(@as(i32, bk))).bitAnd(k_dim.bitAnd(7).eq(0))
            else
                null;
            const direct_out: ?Value = if (tier == .nax and !cfg.act.output_f32 and !cfg.act.has_down_gscale and cfg.act.rw_mode == .none)
                a.p.field("scatter_out_by_order").eq(0)
            else
                null;

            var load_meta = b.openIf(tid.lt(tgp_bm));
            {
                const s = y_row.add(tid);
                const orow = a.order.load(s);
                row_orig.store(tid, orow);
                row_x_idx.store(tid, b.ternary(stride_x_is_token.ne(0), orow.div(a.p.field("topk")), s));
                row_rw.store(tid, if (cfg.act.rw_mode != .none) a.route_weights.load(orow) else b.constant(.float, 1.0));
                if (packed_mode) row_expert.store(tid, a.sorted_experts.load(s));
                load_meta.close();
            }

            const self: Self = .{
                .b = b,
                .cfg = cfg,
                .x = a.x,
                .w = a.w,
                .scale = a.scale,
                .gu_gscale = a.gu_gscale,
                .dn_gscale = a.dn_gscale,
                .out = a.out,
                .p = a.p,
                .ws = ws,
                .xs = ws.add(@as(i32, bn * bk_pad)),
                .ys_f32 = a.shmem.to(.float),
                .row_orig = row_orig,
                .row_x_idx = row_x_idx,
                .row_rw = row_rw,
                .y_row = y_row,
                .y_col = y_col,
                .tid = tid,
                .tm = tm,
                .tn = tn,
                .sgp_sm = if (wm == 1) tgp_bm else b.clamp(tgp_bm.sub(tm), 0, @as(i32, sm)),
                .sgp_sn = b.clamp(n_dim.sub(y_col.add(tn)), 0, @as(i32, sn)),
                .x_sgp = if (direct_x != null) a.x.add(y_row.add(tm).to(.ulong).mul(k_dim.to(.ulong))) else undefined,
                .coord = if (tier == .nax) NaxCoord.compute(b, sl) else {},
                .direct_x = direct_x,
                .direct_out = direct_out,
                .d_tile = if (packed_mode) DTile.initUndefined(b) else DTile.initZero(b),
            };

            if (direct_x) |dx| {
                var zero_xs = b.openIf(dx.eq(false));
                self.emitZeroXs(tgp_bm);
                zero_xs.close();
            } else {
                self.emitZeroXs(tgp_bm);
            }
            b.threadgroupBarrier(.mem_threadgroup);

            if (packed_mode) {
                const seg_n = b.local(.int, 0);
                var seg_loop = b.openLoop(.{});
                {
                    seg_loop.body(seg_n.lt(tgp_bm));
                    const offset = seg_n.rvalue();
                    const e = row_expert.load(offset);
                    seg_n.assign(offset.add(1));

                    var scan_same = b.openLoop(.{});
                    {
                        var c = b.openAnd();
                        c.term(seg_n.lt(tgp_bm));
                        scan_same.body(c.close(row_expert.load(seg_n).eq(e)));
                        seg_n.assign(seg_n.add(1));
                        scan_same.next();
                        scan_same.close();
                    }

                    const offset_next = seg_n.rvalue();
                    var valid_e = b.openIf(e.ge(0).bitAnd(e.lt(e_dim)));
                    {
                        self.emitSegment(e, offset, offset_next);
                        valid_e.close();
                    }
                    seg_loop.next();
                    seg_loop.close();
                }
            } else {
                self.emitSegment(e_aligned, b.constant(.int, 0), tgp_bm);
            }
        }
    };
}

pub fn Qmm(comptime tier: Tier, comptime packed_mode: bool) type {
    const kernel_name = switch (tier) {
        .nax => if (packed_mode) "moe_qmm_nax_packed" else "moe_qmm_nax",
        .steel => if (packed_mode) "moe_qmm_steel_packed" else "moe_qmm_steel",
    };

    return struct {
        pub const Cfg = if (packed_mode) struct {
            mode: QuantMode,
            act_scalar: Scalar,
            act: ActCfg,
        } else struct {
            mode: QuantMode,
            act_scalar: Scalar,
            act: ActCfg,
            bm: u32,
        };

        pub const Kernel = metal.Kernel(Cfg, .{
            .name = kernel_name,
            .inputs = &.{ "x", "w", "scale", "order", if (packed_mode) "sorted_experts" else "tile_table", "route_weights", "gu_gscale", "dn_gscale" },
            .outputs = &.{"out"},
            .constants = &.{"p"},
            .required_threads_per_threadgroup = (tier == .nax),
            .run = run,
        });

        fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
            const base: BaseCfg = .{ .mode = cfg.mode, .act_scalar = cfg.act_scalar, .act = cfg.act };
            switch (tier) {
                .nax => switch (cfg.act_scalar) {
                    inline .bfloat, .half => |sc| if (packed_mode)
                        try QmmEmitter(.nax, true, sc, 16).emit(b, base)
                    else switch (cfg.bm) {
                        inline 16, 32, 64 => |bm| try QmmEmitter(.nax, false, sc, bm).emit(b, base),
                        else => std.debug.panic("{s}: unsupported bm {d}", .{ kernel_name, cfg.bm }),
                    },
                    else => std.debug.panic("{s}: unsupported act_scalar {t}", .{ kernel_name, cfg.act_scalar }),
                },
                .steel => switch (cfg.act_scalar) {
                    inline .bfloat, .half, .float => |sc| if (packed_mode)
                        try QmmEmitter(.steel, true, sc, 16).emit(b, base)
                    else switch (cfg.bm) {
                        inline 16, 32 => |bm| try QmmEmitter(.steel, false, sc, bm).emit(b, base),
                        else => std.debug.panic("{s}: unsupported bm {d}", .{ kernel_name, cfg.bm }),
                    },
                    else => std.debug.panic("{s}: unsupported act_scalar {t}", .{ kernel_name, cfg.act_scalar }),
                },
            }
        }
    };
}

pub const QmmNax = Qmm(.nax, false);
pub const QmmNaxPacked = Qmm(.nax, true);
pub const QmmSteel = Qmm(.steel, false);
pub const QmmSteelPacked = Qmm(.steel, true);

test "qmm NAX and Steel kernels emit verified AIR across formats and BMs" {
    const allocator = std.testing.allocator;
    inline for (.{
        .{ QuantMode.none, Scalar.bfloat },
        .{ QuantMode.none, Scalar.half },
        .{ QuantMode.none, Scalar.float },
        .{ QuantMode.fp8_block128, Scalar.bfloat },
        .{ QuantMode.fp8_per_channel, Scalar.bfloat },
        .{ QuantMode.mxfp8, Scalar.bfloat },
        .{ QuantMode.mxfp4, Scalar.bfloat },
        .{ QuantMode.nvfp4, Scalar.bfloat },
    }) |entry| {
        const mode, const sc = entry;
        inline for (.{ Tier.nax, Tier.steel }) |tier| {
            if (tier == .nax and sc == .float) continue;
            const needle = if (tier == .nax) "nax_matrix_16x32x16_multiply_accumulate" else "simdgroup_matrix_8x8_multiply_accumulate";
            const bms = if (tier == .nax) .{ 16, 32, 64 } else .{ 16, 32 };
            inline for (bms) |bm| {
                const ir = try Qmm(tier, false).Kernel.emit(allocator, .{
                    .mode = mode,
                    .act_scalar = sc,
                    .act = .{ .kind = .none, .rw_mode = .after_down, .output_f32 = true },
                    .bm = bm,
                });
                defer allocator.free(ir);
                try std.testing.expect(std.mem.indexOf(u8, ir, needle) != null);
            }
            const ir_p = try Qmm(tier, true).Kernel.emit(allocator, .{
                .mode = mode,
                .act_scalar = sc,
                .act = if (tier == .nax) .{ .kind = .swiglu, .has_limit = true } else .{ .kind = .geglu_tanh },
            });
            defer allocator.free(ir_p);
            try std.testing.expect(std.mem.indexOf(u8, ir_p, needle) != null);
        }
    }
}

//! MoE matmul over expert-aligned row tiles:
//! - `moe_qmm_nax`: NAX `nax.Tile`s, `BM` 32 or 64 (`BN = 64, BK = 64`).
//! - `moe_qmm_steel`: 8x8 simdgroup `steel.Tile`s, `BM` 16 or 32 (`BK = 32`).

const std = @import("std");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const Builder = metal.Builder;
const nax = metal.nax;
const Scalar = metal.Scalar;
const steel = metal.steel;
const Type = metal.Type;
const Value = metal.Value;

const common = @import("common.zig");
const ActCfg = common.ActCfg;
const QuantMode = common.QuantMode;

pub const Tier = enum { nax, steel };

/// `if (cond)` when there is a condition, so the body is written once.
fn openIfSome(b: *Builder, cond: ?Value) ?metal.IfScope {
    return if (cond) |c| b.openIf(c) else null;
}

/// Tile sizes of a QMM kernel and its threadgroup memory: the X and W tiles, reused for the F32
/// output tile, then three `bm`-entry row arrays.
pub const Geometry = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    bk_pad: u32,
    wm: u32,
    wn: u32 = 2,
    tile_bytes: u32,

    pub fn init(tier: Tier, act_scalar: Scalar, bm: u32) Geometry {
        const elem: u32 = @intCast(act_scalar.size());
        const bk: u32 = if (tier == .nax) 64 else 32;
        const bk_pad = bk + 16 / elem;
        const bn: u32 = if (tier == .nax or bm == 32) 64 else 32;
        return .{
            .bm = bm,
            .bn = bn,
            .bk = bk,
            .bk_pad = bk_pad,
            .wm = if (tier == .nax or bm == 32) 2 else 1,
            .tile_bytes = std.mem.alignForward(u32, @max((bn + bm) * bk_pad * elem, bm * bn * @sizeOf(f32)), 16),
        };
    }

    pub fn threads(self: Geometry) u32 {
        return self.wm * self.wn * 32;
    }

    pub fn memory(self: Geometry) u32 {
        return std.mem.alignForward(u32, self.tile_bytes + 3 * self.bm * @sizeOf(i32), 16);
    }
};

/// Coalesced 2-thread-per-row weight loader: one `bn`-row tile per threadgroup of `2 * bn` threads,
/// `bk / 2` elements per thread (32 on NAX, 16 on Steel).
fn MoeWsLoader(comptime act_scalar: Scalar, comptime bk: usize, comptime bn: usize, comptime bk_pad: usize, comptime tgp_size: usize) type {
    const elems_per_thr: usize = bk / 2;
    comptime {
        if (tgp_size != 2 * bn) @compileError("MoeWsLoader: expects two threads per weight row");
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
        valid_n: Value,
        dst_ptr: Value,
        w_row: Value,
        s_row: Value,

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
                .nvfp4, .mxfp4 => k_u64.div(@as(u64, 2)),
                .fp8_block128, .fp8_per_tensor, .mxfp8 => k_u64,
            };
            const kk0_w_bytes = switch (mode) {
                .none => kk0.to(.ulong).mul(@as(u64, act_scalar.size())),
                .nvfp4, .mxfp4 => kk0.shr(1).to(.ulong),
                .fp8_block128, .fp8_per_tensor, .mxfp8 => kk0.to(.ulong),
            };

            const k_aligned_vec = switch (mode) {
                .none => if (is_16bit) k_dim.bitAnd(7).eq(0) else k_dim.bitAnd(3).eq(0),
                else => k_dim.bitAnd(15).eq(0),
            };
            const n = y_col.add(local_row);
            const safe_n = b.min(n, n_dim.sub(1));
            const en = e_u64.mul(n_u64).add(safe_n.to(.ulong));
            const dst_ptr = ws.add(local_row.mul(@as(i32, bk_pad)).add(kk0));
            const valid_n = n.lt(n_dim);
            const w_row = w_base.add(en.mul(row_w_bytes).add(kk0_w_bytes));
            const s_row = switch (mode) {
                .fp8_block128 => s_base.add(e_u64.mul(nb_u64).add(safe_n.shr(7).to(.ulong)).mul(kb_u64).mul(@as(u64, if (act_cfg.scale_f32) 4 else 2))),
                .fp8_per_tensor => s_base.add(e_u64.mul(@as(u64, if (act_cfg.scale_f32) 4 else 2))),
                .mxfp8, .mxfp4 => s_base.add(en.mul(k_u64.div(@as(u64, 32)))),
                .nvfp4 => s_base.add(en.mul(k_u64.div(@as(u64, 16)))),
                .none => s_base,
            };
            return .{
                .mode = mode,
                .act_cfg = act_cfg,
                .kk0 = kk0,
                .k_dim = k_dim,
                .k_aligned_vec = k_aligned_vec,
                .valid_n = valid_n,
                .dst_ptr = dst_ptr,
                .w_row = w_row,
                .s_row = s_row,
            };
        }

        fn emitFp4Group16(b: *Builder, dst: Value, w_ptr: Value, s_row: Value, kg: Value, comptime grp: usize) void {
            const off: i32 = grp * 16;
            const sc = common.decE4m3ScaleX2p22(b, s_row.load(kg.shr(4)));
            const q2 = w_ptr.add(@as(i32, grp * 8)).to(.uint2).load(0);
            inline for (0..2) |wi| {
                const v0, const v1 = common.dec8E2m1Over16384(b, q2.at(@as(i32, wi)));
                common.storeFloat4AsVec4(act_scalar, dst, off + @as(i32, wi * 8), v0.mul(sc));
                common.storeFloat4AsVec4(act_scalar, dst, off + @as(i32, wi * 8 + 4), v1.mul(sc));
            }
        }

        fn loadFp4Group16(self: Self, b: *Builder, dst: Value, w_ptr: Value, s_row: Value, k0: Value, comptime grp: usize) void {
            const off: i32 = grp * 16;
            const kg = if (grp == 0) k0 else k0.add(off);
            if (grp == 0) {
                emitFp4Group16(b, dst, w_ptr, s_row, kg, grp);
            } else {
                var if_g = b.openIfElse(kg.lt(self.k_dim), .{});
                {
                    emitFp4Group16(b, dst, w_ptr, s_row, kg, grp);
                    if_g.elseBranch();
                }
                {
                    inline for (0..4) |z| dst.add(off + @as(i32, z * 4)).to(vec4).store(0, b.constant(vec4, 0.0));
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

            const dst = self.dst_ptr;
            var if_valid = b.openIfElse(self.valid_n.bitAnd(k0.lt(self.k_dim)), .{});
            {
                switch (self.mode) {
                    .none => {
                        const w_ptr = self.w_row.to(act_type).add(k_base.to(.ulong));
                        var if_vec = b.openIfElse(full_chunk.bitAnd(self.k_aligned_vec), .{});
                        {
                            if (is_16bit) {
                                inline for (0..elems_per_thr / 8) |j| {
                                    const off: i32 = j * 8;
                                    const h0, const h1 = common.splitUint4ToHalf4Pair(act_scalar, w_ptr.add(off).to(.uint4).load(0));
                                    dst.add(off).to(vec4).store(0, h0);
                                    dst.add(off + 4).to(vec4).store(0, h1);
                                }
                            } else {
                                inline for (0..elems_per_thr / 4) |j| {
                                    const off: i32 = j * 4;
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
                    .fp8_block128, .fp8_per_tensor, .mxfp8 => {
                        const w_ptr = self.w_row.add(k_base.to(.ulong));
                        const sc = switch (self.mode) {
                            .fp8_block128 => common.loadF8Scale(self.act_cfg, self.s_row, k0.shr(7)).mul(256.0),
                            .fp8_per_tensor => common.loadF8Scale(self.act_cfg, self.s_row, b.constant(.int, 0)).mul(256.0),
                            .mxfp8 => common.decE8m0Scale(b, self.s_row.load(k0.shr(5)), 256.0),
                            else => unreachable,
                        };
                        var if_vec = b.openIfElse(full_chunk.bitAnd(self.k_aligned_vec), .{});
                        {
                            inline for (0..elems_per_thr / 16) |j| {
                                const off: i32 = j * 16;
                                const q = w_ptr.add(off).to(.uint4).load(0);
                                inline for (0..4) |sub| {
                                    const v = common.dec4E4m3Over256(b, q.at(@as(i32, sub))).mul(sc);
                                    common.storeFloat4AsVec4(act_scalar, dst, off + @as(i32, sub * 4), v);
                                }
                            }
                            if_vec.elseBranch();
                        }
                        {
                            self.loadScalarTail(b, dst, w_ptr, k0, sc);
                            if_vec.close();
                        }
                    },
                    .mxfp4 => {
                        const w_ptr = self.w_row.add(k_base.shr(1).to(.ulong));
                        const sc = common.decE8m0Scale(b, self.s_row.load(k0.shr(5)), 16384.0);
                        if (comptime elems_per_thr == 32) {
                            const q = w_ptr.to(.uint4).load(0);
                            inline for (0..4) |sub| {
                                const v0, const v1 = common.dec8E2m1Over16384(b, q.at(@as(i32, sub)));
                                common.storeFloat4AsVec4(act_scalar, dst, @as(i32, sub * 8), v0.mul(sc));
                                common.storeFloat4AsVec4(act_scalar, dst, @as(i32, sub * 8 + 4), v1.mul(sc));
                            }
                        } else {
                            const q2 = w_ptr.to(.uint2).load(0);
                            inline for (0..2) |wi| {
                                const v0, const v1 = common.dec8E2m1Over16384(b, q2.at(@as(i32, wi)));
                                common.storeFloat4AsVec4(act_scalar, dst, @as(i32, wi * 8), v0.mul(sc));
                                common.storeFloat4AsVec4(act_scalar, dst, @as(i32, wi * 8 + 4), v1.mul(sc));
                            }
                        }
                    },
                    .nvfp4 => {
                        const w_ptr = self.w_row.add(k_base.shr(1).to(.ulong));
                        if (comptime elems_per_thr == 32) {
                            var if_vec = b.openIfElse(full_chunk.bitAnd(self.k_dim.bitAnd(31).eq(0)), .{});
                            {
                                const q = w_ptr.to(.uint4).load(0);
                                const g0 = k0.shr(4);
                                const sc0 = common.decE4m3ScaleX2p22(b, self.s_row.load(g0));
                                const sc1 = common.decE4m3ScaleX2p22(b, self.s_row.load(g0.add(1)));
                                inline for (0..4) |sub| {
                                    const sc = if (sub < 2) sc0 else sc1;
                                    const v0, const v1 = common.dec8E2m1Over16384(b, q.at(@as(i32, sub)));
                                    common.storeFloat4AsVec4(act_scalar, dst, @as(i32, sub * 8), v0.mul(sc));
                                    common.storeFloat4AsVec4(act_scalar, dst, @as(i32, sub * 8 + 4), v1.mul(sc));
                                }
                                if_vec.elseBranch();
                            }
                            {
                                inline for (0..2) |grp| self.loadFp4Group16(b, dst, w_ptr, self.s_row, k0, grp);
                                if_vec.close();
                            }
                        } else {
                            inline for (0..elems_per_thr / 16) |grp| self.loadFp4Group16(b, dst, w_ptr, self.s_row, k0, grp);
                        }
                    },
                }
                if_valid.elseBranch();
            }
            {
                inline for (0..elems_per_thr / 4) |j| dst.add(@as(i32, j * 4)).to(vec4).store(0, b.constant(vec4, 0.0));
                if_valid.close();
            }
        }
    };
}

pub const Cfg = struct {
    mode: QuantMode,
    act_scalar: Scalar,
    act: ActCfg,
    proj: common.Projection,
    bm: u32,
};

fn QmmEmitter(comptime tier: Tier, comptime act_scalar: Scalar, comptime bm: usize) type {
    const geo: Geometry = comptime .init(tier, act_scalar, bm);
    const bk: usize = geo.bk;
    const bk_pad: usize = geo.bk_pad;
    const bn: usize = geo.bn;
    const wm: usize = geo.wm;
    const wn: usize = geo.wn;
    const tgp_size: usize = geo.threads();
    const frag: usize = if (tier == .nax) 16 else 8;
    const sm: usize = bm / wm;
    const sn: usize = bn / wn;
    const tm_tiles: usize = sm / frag;
    const tn_tiles: usize = sn / frag;
    const is_16bit = (act_scalar == .bfloat or act_scalar == .half);
    const act_type: Type = .{ .scalar = act_scalar };
    const vec4: Type = .vec(act_scalar, 4);
    const DTile = if (tier == .nax) nax.Tile(.float, tm_tiles, tn_tiles) else steel.Tile(.float, tm_tiles, tn_tiles);
    const Coord = if (tier == .nax) nax.Coord else void;
    const WsLoader = MoeWsLoader(act_scalar, bk, bn, bk_pad, tgp_size);

    return struct {
        const Self = @This();

        b: *Builder,
        cfg: Cfg,
        x: Value,
        w: Value,
        scale: Value,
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
        d_tile: DTile,

        fn loadXsTile(self: Self, row_start: Value, row_count: Value, k_base: Value) void {
            const b = self.b;
            const k_dim = self.p.field("k");
            const x_stride = k_dim.to(.ulong);

            if (is_16bit) {
                const fast_ok = k_base.add(@as(i32, bk)).le(k_dim).bitAnd(k_dim.bitAnd(7).eq(0));
                var if_fast = b.openIfElse(fast_ok, .{});
                {
                    const chunks_per_row: i32 = bk / 8;
                    var ch_loop = b.openFor(self.tid, row_count.mul(chunks_per_row), @as(i32, tgp_size));
                    {
                        const ch = ch_loop.iv;
                        const m = row_start.add(ch.div(chunks_per_row));
                        const kk = ch.rem(chunks_per_row).mul(8);
                        const src = self.x.add(self.row_x_idx.load(m).to(.ulong).mul(x_stride).add(k_base.add(kk).to(.ulong)));
                        const h0, const h1 = common.splitUint4ToHalf4Pair(act_scalar, src.to(.uint4).load(0));
                        const dst = self.xs.add(m.mul(@as(i32, bk_pad)).add(kk));
                        dst.to(vec4).store(0, h0);
                        dst.add(4).to(vec4).store(0, h1);
                        ch_loop.close();
                    }
                    if_fast.elseBranch();
                }
                {
                    self.loadXsTileGeneral(row_start, row_count, k_base, k_dim, x_stride);
                    if_fast.close();
                }
            } else {
                self.loadXsTileGeneral(row_start, row_count, k_base, k_dim, x_stride);
            }
        }

        fn loadXsTileGeneral(self: Self, row_start: Value, row_count: Value, k_base: Value, k_dim: Value, x_stride: Value) void {
            const b = self.b;
            const chunks_per_row: i32 = bk / 4;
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
                    dst.to(vec4).store(0, src.add(k).to(vec4).load(0));
                    if_oob.close();
                }
                ch_loop.close();
            }
        }

        fn emitZeroXs(self: Self, tgp_bm: Value) void {
            const b = self.b;
            const chunks_per_row: i32 = bk / 4;
            const total_chunks = b.constant(.int, @as(i32, bm)).sub(tgp_bm).mul(chunks_per_row);
            var ch_loop = b.openFor(self.tid, total_chunks, @as(i32, tgp_size));
            {
                const ch = ch_loop.iv;
                const m = tgp_bm.add(ch.div(chunks_per_row));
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
                        const a_tile = nax.Tile(act_scalar, tm_tiles, 2).initUndefined(b);
                        const b_tile = nax.Tile(act_scalar, tn_tiles, 2).initUndefined(b);
                        const xs_ptr = self.xs.add(self.tm.mul(@as(i32, bk_pad)).add(kk1));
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
                                    a_tile.load(b, self.x_sgp.add(k_base.add(kk1)), k_dim, self.coord, null);
                                    if_full.elseBranch();
                                }
                                {
                                    a_tile.load(b, self.x_sgp.add(k_base.add(kk1)), k_dim, self.coord, .{ .rows = self.sgp_sm, .cols = b.min(32, rem_k) });
                                    if_full.close();
                                }
                                if_dx.elseBranch();
                            }
                            {
                                a_tile.load(b, xs_ptr, @as(i32, bk_pad), self.coord, null);
                                if_dx.close();
                            }
                        } else {
                            a_tile.load(b, xs_ptr, @as(i32, bk_pad), self.coord, null);
                        }
                        b_tile.load(b, self.ws.add(self.tn.mul(@as(i32, bk_pad)).add(kk1)), @as(i32, bk_pad), self.coord, null);
                        self.d_tile.matmulAccum(b, a_tile, b_tile, .{ .transpose_b = true });
                        kk1_loop.close();
                    }
                },
                .steel => {
                    inline for (0..bk / 8) |kk| {
                        const k_off: i32 = kk * 8;
                        const a_tile = steel.Tile(act_scalar, tm_tiles, 1).initUndefined(b);
                        const b_tile = steel.Tile(act_scalar, 1, tn_tiles).initUndefined(b);
                        const xs_ptr = if (wm == 1) self.xs.add(k_off) else self.xs.add(self.tm.mul(@as(i32, bk_pad)).add(k_off));
                        a_tile.load(b, xs_ptr, @as(i32, bk_pad), .{});
                        b_tile.load(b, self.ws.add(self.tn.mul(@as(i32, bk_pad)).add(k_off)), @as(i32, bk_pad), .{ .transpose = true });
                        self.d_tile.matmulAccum(b, a_tile, b_tile);
                    }
                },
            }
        }

        fn emitYsScatter(self: Self, e: Value, rows: Value) void {
            const b = self.b;
            const n_dim = self.p.field("n");
            const ys_dst = if (wm == 1) self.ys_f32.add(self.tn) else self.ys_f32.add(self.tm.mul(@as(i32, bn)).add(self.tn));

            switch (tier) {
                .nax => {
                    var has_sm = b.openIf(self.sgp_sm.gt(0));
                    self.d_tile.store(b, ys_dst, @as(i32, bn), self.coord, null);
                    has_sm.close();
                },
                .steel => self.d_tile.store(b, ys_dst, @as(i32, bn)),
            }
            b.threadgroupBarrier(.mem_threadgroup);

            const m_init = self.tid.div(@as(i32, bn));
            const col = self.tid.rem(@as(i32, bn));
            var col_valid = b.openIf(self.y_col.add(col).lt(n_dim));
            {
                const dn_gs = common.getDownGScale(b, self.cfg.act, self.dn_gscale, e);
                const n_u64 = n_dim.to(.ulong);
                var m_loop = b.openFor(m_init, rows, @as(i32, tgp_size / bn));
                {
                    const m = m_loop.iv;
                    const sc = if (self.cfg.act.rw == .after_down) dn_gs.mul(self.row_rw.load(m)) else dn_gs;
                    const v = self.ys_f32.load(m.mul(@as(i32, bn)).add(col)).mul(sc);
                    const dst_row = (if (self.cfg.proj == .down) self.row_orig.load(m) else self.y_row.add(m)).to(.ulong);
                    common.storeOutElem(act_scalar, self.cfg.proj == .down, self.out, dst_row.mul(n_u64).add(self.y_col.add(col).to(.ulong)), v);
                    m_loop.close();
                }
                col_valid.close();
            }
        }

        fn emitSegment(self: Self, e: Value, row_start: Value, rows: Value) void {
            const b = self.b;
            const k_dim = self.p.field("k");
            const n_dim = self.p.field("n");
            const ws_loader = WsLoader.init(b, self.cfg.mode, self.cfg.act, self.ws, self.w, self.scale, e, self.y_col, k_dim, n_dim, self.tid);

            var k_loop = b.openFor(0, k_dim, @as(i32, bk));
            {
                const k_base = k_loop.iv;
                var need_xs = openIfSome(b, if (self.direct_x) |dx| dx.eq(false) else null);
                self.loadXsTile(row_start, rows, k_base);
                if (need_xs) |*s| s.close();
                ws_loader.load(b, k_base);
                b.threadgroupBarrier(.mem_threadgroup);

                var has_sm = openIfSome(b, if (tier == .nax) self.sgp_sm.gt(0) else null);
                self.emitMma(k_base);
                if (has_sm) |*s| s.close();
                b.threadgroupBarrier(.mem_threadgroup);
                k_loop.close();
            }

            if (tier == .nax and self.cfg.proj == .gate_up) {
                var valid_sg = b.openIf(self.sgp_sm.gt(0).bitAnd(self.sgp_sn.gt(0)));
                {
                    const y_sgp = self.out.add(self.y_row.add(self.tm).to(.ulong).mul(n_dim.to(.ulong)).add(self.y_col.add(self.tn).to(.ulong)));
                    const fast_store = self.sgp_sm.eq(@as(i32, sm)).bitAnd(self.sgp_sn.eq(@as(i32, sn))).bitAnd(n_dim.bitAnd(3).eq(0));
                    var if_fast = b.openIfElse(fast_store, .{});
                    {
                        self.d_tile.store(b, y_sgp, n_dim, self.coord, null);
                        if_fast.elseBranch();
                    }
                    {
                        self.d_tile.store(b, y_sgp, n_dim, self.coord, .{ .rows = self.sgp_sm, .cols = self.sgp_sn });
                        if_fast.close();
                    }
                    valid_sg.close();
                }
                return;
            }
            self.emitYsScatter(e, rows);
        }

        pub fn emit(b: *Builder, cfg: Cfg) metal.FinishError!void {
            const out_type: Type = if (cfg.proj == .down) .float else act_type;
            const a = try b.declareArgs(.{
                .x = .{ .buffer = .{ .type = act_type, .const_ = true } },
                .w = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .scale = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .order = .{ .buffer = .{ .type = .int, .const_ = true } },
                .tile_table = .{ .buffer = .{ .type = .int4, .const_ = true } },
                .route_weights = .{ .buffer = .{ .type = .float, .const_ = true } },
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
            const y_col = a.tgid.x().to(.int).mul(@as(i32, bn));

            const tile = a.tile_table.load(a.tgid.y());
            b.returnIf(tile.x().lt(0).bitOr(tile.x().ge(e_dim)).bitOr(tile.z().le(0)).bitOr(y_col.ge(n_dim)));
            const y_row = tile.y();
            const tgp_bm = tile.z();
            const e = tile.x();

            const smem_bytes: usize = geo.tile_bytes;
            const ws = a.shmem.to(act_type);
            const row_orig = a.shmem.add(@as(i32, smem_bytes)).to(.int);
            const row_x_idx = a.shmem.add(@as(i32, smem_bytes + bm * 4)).to(.int);
            const row_rw = a.shmem.add(@as(i32, smem_bytes + bm * 8)).to(.float);

            const sg = a.sg.to(.int);
            const sl = a.sl.to(.int);
            const tid = sg.mul(32).add(sl);
            const tm = if (wm == 1) b.constant(.int, 0) else sg.div(@as(i32, wn)).mul(@as(i32, sm));
            const tn = if (wm == 1) sg.mul(@as(i32, sn)) else sg.rem(@as(i32, wn)).mul(@as(i32, sn));
            // NAX down reads its sorted, contiguous rows straight from `x`.
            const direct_x: ?Value = if (tier == .nax and cfg.proj == .down)
                k_dim.ge(@as(i32, bk)).bitAnd(k_dim.bitAnd(7).eq(0))
            else
                null;

            var load_meta = b.openIf(tid.lt(tgp_bm));
            {
                const s = y_row.add(tid);
                const orow = a.order.load(s);
                row_orig.store(tid, orow);
                row_x_idx.store(tid, if (cfg.proj == .gate_up) orow.div(a.p.field("topk")) else s);
                row_rw.store(tid, if (cfg.act.rw != null) a.route_weights.load(orow) else b.constant(.float, 1.0));
                load_meta.close();
            }

            const self: Self = .{
                .b = b,
                .cfg = cfg,
                .x = a.x,
                .w = a.w,
                .scale = a.scale,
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
                .coord = if (tier == .nax) nax.Coord.compute(b, sl) else {},
                .direct_x = direct_x,
                .d_tile = DTile.initZero(b),
            };

            var zero_xs = openIfSome(b, if (direct_x) |dx| dx.eq(false) else null);
            self.emitZeroXs(tgp_bm);
            if (zero_xs) |*s| s.close();
            b.threadgroupBarrier(.mem_threadgroup);

            self.emitSegment(e, b.constant(.int, 0), tgp_bm);
        }
    };
}

pub fn Qmm(comptime tier: Tier) type {
    const kernel_name = switch (tier) {
        .nax => "moe_qmm_nax",
        .steel => "moe_qmm_steel",
    };

    return struct {
        pub const Kernel = metal.Kernel(Cfg, .{
            .name = kernel_name,
            .inputs = &.{ "x", "w", "scale", "order", "tile_table", "route_weights", "dn_gscale" },
            .outputs = &.{"out"},
            .constants = &.{"p"},
            .run = run,
        });

        fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
            std.debug.assert(!cfg.act.hasInputTransform());
            switch (tier) {
                .nax => switch (cfg.act_scalar) {
                    inline .bfloat, .half => |sc| switch (cfg.bm) {
                        inline 32, 64 => |bm| try QmmEmitter(.nax, sc, bm).emit(b, cfg),
                        else => std.debug.panic("{s}: unsupported bm {d}", .{ kernel_name, cfg.bm }),
                    },
                    else => std.debug.panic("{s}: unsupported act_scalar {t}", .{ kernel_name, cfg.act_scalar }),
                },
                .steel => switch (cfg.act_scalar) {
                    inline .bfloat, .half, .float => |sc| switch (cfg.bm) {
                        inline 16, 32 => |bm| try QmmEmitter(.steel, sc, bm).emit(b, cfg),
                        else => std.debug.panic("{s}: unsupported bm {d}", .{ kernel_name, cfg.bm }),
                    },
                    else => std.debug.panic("{s}: unsupported act_scalar {t}", .{ kernel_name, cfg.act_scalar }),
                },
            }
        }
    };
}

test "qmm NAX and Steel kernels emit verified AIR across formats and BMs" {
    const allocator = std.testing.allocator;
    inline for (.{
        .{ QuantMode.none, Scalar.bfloat },
        .{ QuantMode.none, Scalar.half },
        .{ QuantMode.none, Scalar.float },
        .{ QuantMode.fp8_block128, Scalar.bfloat },
        .{ QuantMode.fp8_per_tensor, Scalar.bfloat },
        .{ QuantMode.mxfp8, Scalar.bfloat },
        .{ QuantMode.mxfp4, Scalar.bfloat },
        .{ QuantMode.nvfp4, Scalar.bfloat },
    }) |entry| {
        const mode, const sc = entry;
        inline for (.{ Tier.nax, Tier.steel }) |tier| {
            if (tier == .nax and sc == .float) continue;
            const bms = if (tier == .nax) .{ 32, 64 } else .{ 16, 32 };
            inline for (bms) |bm| {
                for ([_]common.Projection{ .gate_up, .down }) |proj| {
                    allocator.free(try Qmm(tier).Kernel.emit(allocator, .{
                        .mode = mode,
                        .act_scalar = sc,
                        .act = .{ .rw = if (proj == .down) .after_down else null },
                        .proj = proj,
                        .bm = bm,
                    }));
                }
            }
        }
    }
}

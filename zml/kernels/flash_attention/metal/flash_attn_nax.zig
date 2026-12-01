//! Apple M5+ NAX (`NaxTile` 16x32x16 cooperative tensor MMA) FlashAttention
//! forward kernel in pure Zig `dsl/metal`.
//!
//! Supports causal & non-causal attention, sliding window, GQA, live query
//! truncation with fused padding-row zeroing, `head_dim` in
//! `{32, 64, 96, 128, 256, 512}`, BF16 & F16:
//! - `hd in {32, 64, 96, 128}`: `BQ = 64, WM = 4, WN = 1` (128 threads),
//!   Q resident in registers (`BK = 64` for 32/64/128, `BK = 32` for 96;
//!   side-by-side K/V for 32/64/96, aliased K/V for 128).
//! - `hd == 256`: zero-spill 2-way D-split (`BQ = 32, BK = 32, WM = 2, WN = 2`,
//!   128 threads, `TD_HALF = 8`, Q slice resident in registers).
//! - `hd == 512`: zero-spill 2-way D-split (`BQ = 32, BK = 32, WM = 2, WN = 2`,
//!   128 threads, `TD_HALF = 16`, Q/K/V streamed in 2 chunks of 128 dims).

const std = @import("std");

const metal = @import("zml/core").kernel.metal;

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const NaxCoord = metal.NaxCoord;
const NaxTile = metal.NaxTile;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const masked_score: f32 = -1.7e38;
const log2e: f32 = std.math.log2e;
const kU: i32 = 16;

const NaxAttnSpec = struct {
    bq: i32,
    bk: i32,
    bd: i32,
    wm: i32,
    wn: i32 = 1,
    d_chunks: i32 = 1,
    side_by_side_kv: bool = false,

    fn tgpSize(comptime s: NaxAttnSpec) i32 {
        return s.wm * s.wn * 32;
    }
    fn dHalf(comptime s: NaxAttnSpec) i32 {
        return @divExact(s.bd, s.wn);
    }
    fn dChunk(comptime s: NaxAttnSpec) i32 {
        return @divExact(s.dHalf(), s.d_chunks);
    }
    fn tk(comptime s: NaxAttnSpec) usize {
        return @intCast(@divExact(s.bk, kU));
    }
    fn tdHalf(comptime s: NaxAttnSpec) usize {
        return @intCast(@divExact(s.dHalf(), kU));
    }
    fn tdChunk(comptime s: NaxAttnSpec) usize {
        return @intCast(@divExact(s.dChunk(), kU));
    }
    fn ldHalf(comptime s: NaxAttnSpec) i32 {
        return s.dChunk() + 8;
    }
    fn ld(comptime s: NaxAttnSpec) i32 {
        return if (s.d_chunks > 1) s.wn * s.ldHalf() else s.bd + 8;
    }
    fn kvSmemBytes(comptime s: NaxAttnSpec, elem_bytes: u64) u64 {
        return @as(u64, if (s.side_by_side_kv) 2 else 1) * @as(u64, @intCast(s.bk * s.ld())) * elem_bytes;
    }
    fn smemBytes(comptime s: NaxAttnSpec, elem_bytes: u64) u64 {
        const s_bytes: u64 = if (s.wn > 1) @as(u64, @intCast(s.wm * s.wn * kU * s.bk)) * @sizeOf(f32) else 0;
        return s.kvSmemBytes(elem_bytes) + s_bytes;
    }
};

fn specFor(comptime hd: i32) NaxAttnSpec {
    return switch (hd) {
        32 => .{ .bq = 64, .bk = 64, .bd = 32, .wm = 4, .side_by_side_kv = true },
        64 => .{ .bq = 64, .bk = 64, .bd = 64, .wm = 4, .side_by_side_kv = true },
        96 => .{ .bq = 64, .bk = 32, .bd = 96, .wm = 4, .side_by_side_kv = true },
        128 => .{ .bq = 64, .bk = 64, .bd = 128, .wm = 4, .side_by_side_kv = false },
        256 => .{ .bq = 32, .bk = 32, .bd = 256, .wm = 2, .wn = 2 },
        512 => .{ .bq = 32, .bk = 32, .bd = 512, .wm = 2, .wn = 2, .d_chunks = 2 },
        else => @compileError("fa_nax: unsupported head_dim"),
    };
}

pub const FaNax = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        causal: bool = true,
        has_window: bool = false,
    };

    pub const Args: metal.Struct = .{ .name = "fa_nax_args", .fields = &.{
        .{ .name = "num_heads", .type = .int },
        .{ .name = "num_kv_heads", .type = .int },
        .{ .name = "q_len", .type = .int },
        .{ .name = "k_len", .type = .int },
        .{ .name = "scale", .type = .float },
        .{ .name = "sliding_window", .type = .int },
    } };

    pub const HostArgs = extern struct {
        num_heads: i32,
        num_kv_heads: i32,
        q_len: i32,
        k_len: i32,
        scale: f32,
        sliding_window: i32,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_nax",
        .inputs = &.{ "q", "k", "v", "token_index", "live" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .required_threads_per_threadgroup = true,
        .run = run,
    });

    pub fn bq(head_dim: i64) i32 {
        return switch (head_dim) {
            inline 32, 64, 96, 128, 256, 512 => |hd| comptime specFor(hd).bq,
            else => std.debug.panic("fa_nax: unsupported head_dim {d}", .{head_dim}),
        };
    }

    pub fn numThreads(head_dim: i64) u32 {
        return switch (head_dim) {
            inline 32, 64, 96, 128, 256, 512 => |hd| comptime @intCast(specFor(hd).tgpSize()),
            else => std.debug.panic("fa_nax: unsupported head_dim {d}", .{head_dim}),
        };
    }

    pub fn threadgroupMemory(cfg: Cfg) u64 {
        const elem_bytes: u64 = @intCast(cfg.dtype.size());
        return switch (cfg.head_dim) {
            inline 32, 64, 96, 128, 256, 512 => |hd| (comptime specFor(hd)).smemBytes(elem_bytes),
            else => std.debug.panic("fa_nax: unsupported head_dim {d}", .{cfg.head_dim}),
        };
    }

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!cfg.dtype.eql(.bfloat) and !cfg.dtype.eql(.half)) {
            std.debug.panic("fa_nax: unsupported dtype {s}", .{cfg.dtype.name()});
        }
        const T = cfg.dtype;
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true } };
        const a = try b.declareArgs(.{
            .q = .{ .buffer = .{ .type = T, .const_ = true } },
            .k = .{ .buffer = .{ .type = T, .const_ = true } },
            .v = .{ .buffer = .{ .type = T, .const_ = true } },
            .token_index = int_in,
            .live = int_in,
            .out = .{ .buffer = .{ .type = T } },
            .args = .{ .constant_struct = Args },
            .shared_mem = .{ .threadgroup = .char },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .sg = .{ .simdgroup_index_in_threadgroup = .uint },
            .lane = .{ .thread_index_in_simdgroup = .uint },
        });

        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_dim) {
                inline 32, 64, 96, 128, 256, 512 => |hd| impl(b, scalar, comptime specFor(hd), cfg, a),
                else => std.debug.panic("fa_nax: unsupported head_dim {d}", .{cfg.head_dim}),
            },
            else => unreachable,
        }
    }

    fn loadKvTile(
        b: *Builder,
        comptime spec: NaxAttnSpec,
        comptime d_chunk: i32,
        smem: Value,
        kv_base: Value,
        tile_start: Value,
        seq_len: Value,
        kv_stride: Value,
        tid: Value,
    ) void {
        const LD = comptime spec.ld();
        const TGP_SIZE = comptime spec.tgpSize();
        const ROW_VECS = comptime if (spec.d_chunks == 1) @divExact(spec.bd, 8) else spec.wn * @divExact(spec.dChunk(), 8);
        const TOTAL_VECS = comptime spec.bk * ROW_VECS;

        var loop = b.openFor(tid, TOTAL_VECS, TGP_SIZE);
        {
            const idx = loop.iv;
            const r = idx.div(ROW_VECS);
            const v = idx.rem(ROW_VECS);
            const kv_pos = tile_start.add(r);
            const src_d, const dst_off = if (comptime spec.d_chunks == 1)
                .{ v.mul(8), r.mul(LD).add(v.mul(8)) }
            else blk: {
                const HALF_VEC = comptime @divExact(spec.dChunk(), 8);
                const half_id = v.shr(@as(i32, @intCast(@ctz(@as(u32, @intCast(HALF_VEC))))));
                const dv = v.bitAnd(HALF_VEC - 1);
                break :blk .{
                    half_id.mul(comptime spec.dHalf()).add(d_chunk * comptime spec.dChunk()).add(dv.mul(8)),
                    r.mul(LD).add(half_id.mul(comptime spec.ldHalf())).add(dv.mul(8)),
                };
            };
            var val = b.openIfElse(kv_pos.lt(seq_len), .{.uint4});
            {
                val.yieldThen(.{kv_base.add(kv_pos.to(.long).mul(kv_stride).add(src_d)).to(.uint4).load(0)});
            }
            {
                val.yieldElse(.{b.constant(.uint4, 0)});
            }
            smem.add(dst_off).to(.uint4).store(0, val.results[0]);
            loop.close();
        }
    }

    fn zeroOutRows(
        b: *Builder,
        comptime spec: NaxAttnSpec,
        out_base: Value,
        row_begin: anytype,
        row_end: Value,
        q_stride: Value,
        tid: Value,
    ) void {
        const HEAD_VEC = comptime @divExact(spec.bd, 8);
        const begin = b.lift(row_begin);
        const nrows = row_end.sub(begin);
        var has_rows = b.openIf(nrows.gt(0));
        {
            const total_vecs = nrows.mul(HEAD_VEC);
            const z = b.constant(.uint4, 0);
            var loop = b.openFor(tid, total_vecs, comptime spec.tgpSize());
            {
                const idx = loop.iv;
                const r = begin.add(idx.div(HEAD_VEC));
                const dv = idx.rem(HEAD_VEC);
                out_base.add(r.to(.long).mul(q_stride).add(dv.mul(8))).to(.uint4).store(0, z);
                loop.close();
            }
            has_rows.close();
        }
    }

    fn softmaxAndUpdate(
        b: *Builder,
        comptime scalar: Scalar,
        comptime spec: NaxAttnSpec,
        cfg: Cfg,
        s_tile: NaxTile(.float, 1, spec.tk()),
        p_tile: NaxTile(scalar, 1, spec.tk()),
        o_tile: NaxTile(.float, 1, spec.tdHalf()),
        max_score: *[2]Value,
        sum_score: *[2]Value,
        tile_start: Value,
        seq_len: Value,
        min_q_pos: Value,
        max_q_pos: Value,
        context_len: Value,
        q_pos_start: Value,
        tm: Value,
        coord: NaxCoord,
        scale_log2: Value,
        sliding_window: Value,
    ) void {
        const BK = spec.bk;
        const TK = comptime spec.tk();

        var tile_no_mask = tile_start.add(BK).le(seq_len);
        if (cfg.causal) tile_no_mask = tile_no_mask.bitAnd(tile_start.add(BK - 1).le(min_q_pos));
        if (cfg.has_window) tile_no_mask = tile_no_mask.bitAnd(tile_start.ge(max_q_pos.add(1).sub(sliding_window)));

        var fast_mask = b.openIfElse(tile_no_mask, .{});
        {
            s_tile.scale(b, scale_log2);
            fast_mask.elseBranch();
        }
        {
            const base_row = context_len.add(q_pos_start).add(tm);
            const masked_v = b.constant(.float, masked_score);
            inline for (0..TK) |ik| {
                inline for (0..2) |ii| {
                    const q_abs = base_row.add(coord.row).add(@as(i32, @intCast(ii * 8)));
                    const row_v = s_tile.getRow(0, ik, ii);
                    var elems: [4]Value = undefined;
                    inline for (0..4) |jj| {
                        const kv_pos = tile_start.add(@as(i32, @intCast(ik * 16 + jj))).add(coord.col);
                        var masked = kv_pos.ge(seq_len);
                        if (cfg.causal) masked = masked.bitOr(kv_pos.gt(q_abs));
                        if (cfg.has_window) masked = masked.bitOr(kv_pos.lt(q_abs.add(1).sub(sliding_window)));
                        elems[jj] = b.ternary(masked, masked_v, row_v.at(@as(i32, @intCast(jj))).mul(scale_log2));
                    }
                    s_tile.setRow(0, ik, ii, b.vec(.float4, .{ elems[0], elems[1], elems[2], elems[3] }));
                }
            }
            fast_mask.close();
        }

        // Numerically safe online softmax (handles all-masked tiles without NaN).
        var tile_max = [2]Value{ b.local(.float, masked_score), b.local(.float, masked_score) };
        s_tile.rowReduceMax(b, &tile_max);

        var factor: [2]Value = undefined;
        var eff_max: [2]Value = undefined;
        inline for (0..2) |r| {
            const prev_max = max_score[r].rvalue();
            const grown_max = b.max(prev_max, tile_max[r].rvalue());
            const grew = grown_max.gt(prev_max);
            const was_empty = prev_max.le(masked_score);
            factor[r] = b.ternary(grew, b.ternary(was_empty, 0.0, b.fast().exp2(prev_max.sub(grown_max))), 1.0);
            eff_max[r] = b.ternary(grew.eq(false).bitAnd(was_empty), 0.0, grown_max);
            max_score[r].assign(grown_max);
        }

        const zero4 = b.constant(.float4, 0.0);
        const mask4 = b.constant(.float4, masked_score);
        const p_vec4: Type = .vec(scalar, 4);
        inline for (0..TK) |ik| {
            inline for (0..2) |ii| {
                const s_v = s_tile.getRow(0, ik, ii);
                const em_v = b.convert(eff_max[ii], .float4);
                const prob_v = b.ternary(s_v.le(mask4), zero4, b.fast().exp2(s_v.sub(em_v)));
                s_tile.setRow(0, ik, ii, prob_v);
                p_tile.setRow(0, ik, ii, prob_v.to(p_vec4));
            }
        }

        inline for (0..2) |r| {
            sum_score[r].assign(sum_score[r].mul(factor[r]));
        }
        s_tile.rowReduceSum(b, sum_score);
        o_tile.scaleRows(b, &factor);
    }

    fn impl(b: *Builder, comptime scalar: Scalar, comptime spec: NaxAttnSpec, cfg: Cfg, a: anytype) void {
        const T = cfg.dtype;
        const BQ = spec.bq;
        const BK = spec.bk;
        const BD = spec.bd;
        const TK = comptime spec.tk();
        const TD_HALF = comptime spec.tdHalf();
        const TD_CHUNK = comptime spec.tdChunk();
        const LD = comptime spec.ld();

        const tid = a.sg.mul(32).add(a.lane).to(.int);
        const sg_m = if (comptime spec.wn == 2) a.sg.shr(1).to(.int) else a.sg.to(.int);
        const sg_d = if (comptime spec.wn == 2) a.sg.bitAnd(1).to(.int) else b.constant(.int, 0);

        const head_idx = a.tgp.x().to(.int);
        const q_pos_start = a.tgp.y().to(.int).mul(BQ);
        const batch = a.tgp.z().to(.int);
        const num_heads = a.args.field("num_heads");
        const num_kv_heads = a.args.field("num_kv_heads");
        const q_len = a.args.field("q_len");
        const k_len = a.args.field("k_len");
        const scale = a.args.field("scale");
        const sliding_window = a.args.field("sliding_window");
        const kv_head_idx = head_idx.div(num_heads.div(num_kv_heads));

        const q_stride = num_heads.to(.long).mul(BD);
        const kv_stride = num_kv_heads.to(.long).mul(BD);

        const block_rows = b.min(BQ, q_len.sub(q_pos_start));
        b.returnIf(block_rows.le(0));

        const live_q = a.live.load(0);
        const valid_q = b.min(block_rows, b.max(0, live_q.sub(q_pos_start)));

        const q_block_off = batch.to(.long).mul(q_len).add(q_pos_start).mul(q_stride).add(head_idx.to(.long).mul(BD));
        const out_block = a.out.add(q_block_off);

        var dead = b.openIf(valid_q.le(0));
        {
            zeroOutRows(b, spec, out_block, 0, block_rows, q_stride, tid);
            b.return_();
            dead.close();
        }

        const context_len = if (cfg.causal) a.token_index.load(batch) else b.constant(.int, 0);
        const seq_len = if (cfg.causal) b.min(k_len, context_len.add(live_q)) else k_len;

        const q_block = a.q.add(q_block_off);
        const kv_batch_off = batch.to(.long).mul(k_len).mul(kv_stride).add(kv_head_idx.to(.long).mul(BD));
        const k_base = a.k.add(kv_batch_off);
        const v_base = a.v.add(kv_batch_off);

        const tm = sg_m.mul(kU);
        const sg_valid_q = b.clamp(valid_q.sub(tm), 0, kU);
        const d_off: ?Value = if (comptime spec.wn == 2) sg_d.mul(comptime spec.dHalf()) else null;
        const sg_row_off = if (d_off) |off| tm.to(.long).mul(q_stride).add(off) else tm.to(.long).mul(q_stride);
        const q_sg = q_block.add(sg_row_off);
        const out_sg = out_block.add(sg_row_off);

        const coord = NaxCoord.compute(b, a.lane);
        const scale_log2 = scale.mul(log2e);

        const q_reg = if (comptime spec.d_chunks == 1) blk: {
            const reg = NaxTile(scalar, 1, TD_HALF).initUndefined(b);
            var full_q = b.openIfElse(sg_valid_q.eq(kU), .{});
            {
                reg.load(b, q_sg, q_stride, coord, .{ .vec4 = true });
                full_q.elseBranch();
            }
            {
                var part_q = b.openIfElse(sg_valid_q.gt(0), .{});
                {
                    reg.loadRows(b, q_sg, q_stride, sg_valid_q, coord);
                    part_q.elseBranch();
                }
                {
                    reg.clear();
                    part_q.close();
                }
                full_q.close();
            }
            break :blk reg;
        } else NaxTile(scalar, 1, 1).initUndefined(b);

        const o_tile = NaxTile(.float, 1, TD_HALF).initZero(b);
        var max_score = [2]Value{ b.local(.float, masked_score), b.local(.float, masked_score) };
        var sum_score = [2]Value{ b.local(.float, 0.0), b.local(.float, 0.0) };

        const min_q_pos = context_len.add(q_pos_start);
        const max_q_pos = context_len.add(q_pos_start).add(valid_q).sub(1);
        const num_kv_tiles = seq_len.add(BK - 1).div(BK);

        const kb_start = if (cfg.has_window)
            b.max(0, min_q_pos.add(1).sub(sliding_window)).div(BK)
        else
            b.constant(.int, 0);
        const kb_end = if (cfg.causal)
            b.ternary(max_q_pos.lt(0), 0, b.min(num_kv_tiles, max_q_pos.add(BK).div(BK)))
        else
            num_kv_tiles;

        const kv_smem = a.shared_mem.to(T);
        const k_smem = kv_smem;
        const v_smem = if (comptime spec.side_by_side_kv) kv_smem.add(BK * LD) else kv_smem;
        const kv_half_off: ?Value = if (comptime spec.wn == 1)
            null
        else if (comptime spec.d_chunks == 1)
            d_off.?
        else
            sg_d.mul(comptime spec.ldHalf());
        const k_half = if (kv_half_off) |off| k_smem.add(off) else k_smem;
        const v_half = if (kv_half_off) |off| v_smem.add(off) else v_smem;

        const s_smem_pair = if (comptime spec.wn == 2) blk: {
            const kv_bytes: i32 = @intCast(spec.kvSmemBytes(@intCast(T.size())));
            const s_smem = a.shared_mem.add(kv_bytes).to(.float);
            break :blk .{
                .my = s_smem.add(sg_m.mul(2).add(sg_d).mul(kU * BK)),
                .peer = s_smem.add(sg_m.mul(2).add(sg_d.bitXor(1)).mul(kU * BK)),
            };
        } else null;

        const s_tile = NaxTile(.float, 1, TK).initUndefined(b);
        const peer_s = if (comptime spec.wn == 2) NaxTile(.float, 1, TK).initUndefined(b) else {};
        const p_tile = NaxTile(scalar, 1, TK).initUndefined(b);
        const k_tile = NaxTile(scalar, 2, 1).initUndefined(b);
        const v_tile = NaxTile(scalar, 1, 2).initUndefined(b);

        var tiles = b.openFor(kb_start, kb_end, 1);
        {
            const tile_start = tiles.iv.mul(BK);

            // 1. Q @ K^T (single-pass for d_chunks == 1, streamed across chunks for hd == 512).
            inline for (0..@as(usize, @intCast(spec.d_chunks))) |dc| {
                const d_chunk: i32 = @intCast(dc);
                loadKvTile(b, spec, d_chunk, k_smem, k_base, tile_start, seq_len, kv_stride, tid);
                if (comptime spec.side_by_side_kv) {
                    loadKvTile(b, spec, 0, v_smem, v_base, tile_start, seq_len, kv_stride, tid);
                }
                b.threadgroupBarrier(.mem_threadgroup);

                var active_qk = b.openIf(sg_valid_q.gt(0));
                {
                    if (dc == 0) s_tile.clear();
                    inline for (0..TD_CHUNK) |id| {
                        const q_frag = if (comptime spec.d_chunks == 1) q_reg.getFrag(0, id) else blk: {
                            const q_ptr = q_sg.add(@as(i32, @intCast(d_chunk * spec.dChunk() + @as(i32, @intCast(id)) * kU)));
                            var full_q = b.openIfElse(sg_valid_q.eq(kU), .{});
                            {
                                q_reg.load(b, q_ptr, q_stride, coord, .{ .vec4 = true });
                                full_q.elseBranch();
                            }
                            {
                                q_reg.loadRows(b, q_ptr, q_stride, sg_valid_q, coord);
                                full_q.close();
                            }
                            break :blk q_reg.getFrag(0, 0);
                        };
                        inline for (0..TK / 2) |ik2| {
                            const ik = ik2 * 2;
                            k_tile.load(b, k_half.add(@as(i32, @intCast(ik * 16 * LD + id * 16))), LD, coord, .{ .vec4 = true });
                            const c0, const c1 = b.naxMultiplyAccumulate16x32x16(
                                q_frag,
                                k_tile.getFrag(0, 0),
                                k_tile.getFrag(1, 0),
                                s_tile.getFrag(0, ik),
                                s_tile.getFrag(0, ik + 1),
                                .{ .transpose_b = true },
                            );
                            s_tile.setFrag(0, ik, c0);
                            s_tile.setFrag(0, ik + 1, c1);
                        }
                    }

                    if (comptime spec.wn == 1) {
                        softmaxAndUpdate(b, scalar, spec, cfg, s_tile, p_tile, o_tile, &max_score, &sum_score, tile_start, seq_len, min_q_pos, max_q_pos, context_len, q_pos_start, tm, coord, scale_log2, sliding_window);
                    } else if (dc == spec.d_chunks - 1) {
                        s_tile.store(b, s_smem_pair.my, BK, coord, .{ .vec4 = true });
                    }
                    active_qk.close();
                }

                if (comptime spec.d_chunks > 1 or spec.wn == 2) {
                    b.threadgroupBarrier(.mem_threadgroup);
                }
            }

            // 2. D-split score exchange across (sg_m, 0) <-> (sg_m, 1) + online softmax.
            if (comptime spec.wn == 2) {
                if (comptime spec.d_chunks == 1) {
                    loadKvTile(b, spec, 0, v_smem, v_base, tile_start, seq_len, kv_stride, tid);
                }
                var active_sm = b.openIf(sg_valid_q.gt(0));
                {
                    peer_s.load(b, s_smem_pair.peer, BK, coord, .{ .vec4 = true });
                    inline for (0..TK) |ik| {
                        inline for (0..2) |ii| {
                            s_tile.setRow(0, ik, ii, s_tile.getRow(0, ik, ii).add(peer_s.getRow(0, ik, ii)));
                        }
                    }
                    softmaxAndUpdate(b, scalar, spec, cfg, s_tile, p_tile, o_tile, &max_score, &sum_score, tile_start, seq_len, min_q_pos, max_q_pos, context_len, q_pos_start, tm, coord, scale_log2, sliding_window);
                    active_sm.close();
                }
                if (comptime spec.d_chunks == 1) {
                    b.threadgroupBarrier(.mem_threadgroup);
                }
            }

            // 3. P @ V accumulation.
            inline for (0..@as(usize, @intCast(spec.d_chunks))) |dc| {
                if (comptime spec.d_chunks > 1) {
                    loadKvTile(b, spec, @intCast(dc), v_smem, v_base, tile_start, seq_len, kv_stride, tid);
                    b.threadgroupBarrier(.mem_threadgroup);
                } else if (comptime spec.wn == 1 and !spec.side_by_side_kv) {
                    b.threadgroupBarrier(.mem_threadgroup);
                    loadKvTile(b, spec, 0, v_smem, v_base, tile_start, seq_len, kv_stride, tid);
                    b.threadgroupBarrier(.mem_threadgroup);
                }

                var active_pv = b.openIf(sg_valid_q.gt(0));
                {
                    const id_base = dc * TD_CHUNK;
                    inline for (0..TK) |ik| {
                        const p_frag = p_tile.getFrag(0, ik);
                        inline for (0..TD_CHUNK / 2) |id2| {
                            const id = id2 * 2;
                            v_tile.load(b, v_half.add(@as(i32, @intCast(ik * 16 * LD + id * 16))), LD, coord, .{ .vec4 = true });
                            const c0, const c1 = b.naxMultiplyAccumulate16x32x16(
                                p_frag,
                                v_tile.getFrag(0, 0),
                                v_tile.getFrag(0, 1),
                                o_tile.getFrag(0, id_base + id),
                                o_tile.getFrag(0, id_base + id + 1),
                                .{},
                            );
                            o_tile.setFrag(0, id_base + id, c0);
                            o_tile.setFrag(0, id_base + id + 1, c1);
                        }
                    }
                    active_pv.close();
                }

                b.threadgroupBarrier(.mem_threadgroup);
            }

            tiles.close();
        }

        // Normalize and store O.
        var has_q = b.openIf(sg_valid_q.gt(0));
        {
            var rcp: [2]Value = undefined;
            inline for (0..2) |r| {
                const ss = sum_score[r].rvalue();
                rcp[r] = b.ternary(ss.gt(0.0), b.lift(1.0).div(ss), 0.0);
            }
            o_tile.scaleRows(b, &rcp);
            var full_o = b.openIfElse(sg_valid_q.eq(kU), .{});
            {
                o_tile.store(b, out_sg, q_stride, coord, .{ .vec4 = true });
                full_o.elseBranch();
            }
            {
                o_tile.storeRows(b, out_sg, q_stride, sg_valid_q, coord);
                full_o.close();
            }
            has_q.close();
        }

        var trailing = b.openIf(valid_q.lt(block_rows));
        {
            zeroOutRows(b, spec, out_block, valid_q, block_rows, q_stride, tid);
            trailing.close();
        }
    }
};

test "the NAX flash attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_dim| {
            for ([_]bool{ true, false }) |causal| {
                for ([_]bool{ false, true }) |has_window| {
                    allocator.free(try FaNax.Kernel.emit(allocator, .{
                        .dtype = dtype,
                        .head_dim = head_dim,
                        .causal = causal,
                        .has_window = has_window,
                    }));
                }
            }
        }
    }
}

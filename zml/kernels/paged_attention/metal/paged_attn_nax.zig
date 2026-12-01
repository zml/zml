//! Apple M5+ NAX (`NaxTile` 16x32x16 cooperative tensor MMA) PagedAttention
//! tiled kernel in pure Zig `dsl/metal`.
//!
//! Features:
//! - Adaptive query tile `BQ = 16 / 32 / 64` for `hd in {32, 64, 96, 128}`
//!   (selected from `max_seqlen_q` so small-Q / multi-token decode launches
//!   zero idle simdgroups while prefill maximizes 4x KV reuse across 4 SGs).
//! - Zero-spill 2-way D-split (`BQ = 32, BK = 32, WM = 2, WN = 2`, 128 threads)
//!   for `hd == 256` (Q slice in registers) and `hd == 512` (streamed Q/K/V).
//! - Cooperative 16-byte (`uint4`) paged KV staging with power-of-2 shift/mask
//!   fast path and arbitrary `block_size` support.
//! - Full feature parity: causal & non-causal, sliding_window, NaN-free
//!   softcapping, sinks, rel_bias, fused padding-row zeroing, BF16 & F16.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const paged_attn = @import("paged_attn.zig");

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

fn specFor(comptime hd: i32, comptime bq: i32) NaxAttnSpec {
    return switch (hd) {
        32 => .{ .bq = bq, .bk = 64, .bd = 32, .wm = @divExact(bq, kU), .side_by_side_kv = true },
        64 => .{ .bq = bq, .bk = 64, .bd = 64, .wm = @divExact(bq, kU), .side_by_side_kv = true },
        96 => .{ .bq = bq, .bk = 32, .bd = 96, .wm = @divExact(bq, kU), .side_by_side_kv = true },
        128 => .{ .bq = bq, .bk = 64, .bd = 128, .wm = @divExact(bq, kU), .side_by_side_kv = false },
        256 => .{ .bq = 32, .bk = 32, .bd = 256, .wm = 2, .wn = 2 },
        512 => .{ .bq = 32, .bk = 32, .bd = 512, .wm = 2, .wn = 2, .d_chunks = 2 },
        else => @compileError("pa_nax: unsupported head_dim"),
    };
}

pub const PagedAttnNax = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        bq: i32,
        block_size: i32,
        causal: bool = true,
        has_window: bool = false,
        has_sinks: bool = false,
        has_rel_bias: bool = false,
        has_softcap: bool = false,
    };

    pub const Args: metal.Struct = .{ .name = "pa_nax_args", .fields = &.{
        .{ .name = "num_heads", .type = .int },
        .{ .name = "num_kv_heads", .type = .int },
        .{ .name = "block_size", .type = .int },
        .{ .name = "max_num_blocks_per_seq", .type = .int },
        .{ .name = "num_seqs", .type = .int },
        .{ .name = "total_q_tokens", .type = .int },
        .{ .name = "sliding_window", .type = .int },
        .{ .name = "bias_extent", .type = .int },
        .{ .name = "scale", .type = .float },
        .{ .name = "softcapping", .type = .float },
    } };

    pub const HostArgs = extern struct {
        num_heads: i32,
        num_kv_heads: i32,
        block_size: i32,
        max_num_blocks_per_seq: i32,
        num_seqs: i32,
        total_q_tokens: i32,
        sliding_window: i32,
        bias_extent: i32,
        scale: f32,
        softcapping: f32,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "pa_nax",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "context_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .required_threads_per_threadgroup = true,
        .run = run,
    });

    pub fn selectBq(head_dim: i64, max_seqlen_q: usize) i32 {
        if (head_dim >= 256) return 32;
        if (max_seqlen_q > 32) return 64;
        if (max_seqlen_q > 16) return 32;
        return 16;
    }

    pub fn numThreads(head_dim: i64, bq: i32) u32 {
        if (head_dim >= 256) return 128;
        return @intCast(@divExact(bq, kU) * 32);
    }

    pub fn threadgroupMemory(cfg: Cfg) u64 {
        const elem_bytes: u64 = @intCast(cfg.dtype.size());
        return switch (cfg.head_dim) {
            inline 32, 64, 96, 128, 256, 512 => |hd| (comptime specFor(hd, 32)).smemBytes(elem_bytes),
            else => std.debug.panic("pa_nax: unsupported head_dim {d}", .{cfg.head_dim}),
        };
    }

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!cfg.dtype.eql(.bfloat) and !cfg.dtype.eql(.half)) {
            std.debug.panic("pa_nax: unsupported dtype {s}", .{cfg.dtype.name()});
        }
        if (cfg.block_size <= 0) {
            std.debug.panic("pa_nax: block_size must be > 0, got {d}", .{cfg.block_size});
        }
        const T = cfg.dtype;
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true } };
        const a = try b.declareArgs(.{
            .q = .{ .buffer = .{ .type = T, .const_ = true } },
            .k_cache = .{ .buffer = .{ .type = T, .const_ = true } },
            .v_cache = .{ .buffer = .{ .type = T, .const_ = true } },
            .block_tables = int_in,
            .context_lens = int_in,
            .cu_seqlens_q = int_in,
            .sinks = .{ .buffer = .{ .type = .float, .const_ = true } },
            .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true } },
            .out = .{ .buffer = .{ .type = T } },
            .args = .{ .constant_struct = Args },
            .shared_mem = .{ .threadgroup = .char },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .sg = .{ .simdgroup_index_in_threadgroup = .uint },
            .lane = .{ .thread_index_in_simdgroup = .uint },
        });

        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_dim) {
                inline 32, 64, 96, 128 => |hd| switch (cfg.bq) {
                    inline 16, 32, 64 => |bq_v| impl(b, scalar, comptime specFor(hd, bq_v), cfg, a),
                    else => std.debug.panic("pa_nax: unsupported bq {d} (16, 32, or 64)", .{cfg.bq}),
                },
                inline 256, 512 => |hd| impl(b, scalar, comptime specFor(hd, 32), cfg, a),
                else => std.debug.panic("pa_nax: unsupported head_dim {d}", .{cfg.head_dim}),
            },
            else => unreachable,
        }
    }

    fn loadPagedKvTile(
        b: *Builder,
        comptime spec: NaxAttnSpec,
        comptime d_chunk: i32,
        smem: Value,
        kv_cache: Value,
        block_table: Value,
        tile_start: Value,
        seq_len: Value,
        kv_head_idx: Value,
        num_kv_heads: Value,
        tid: Value,
        block_size: i32,
    ) void {
        const LD = comptime spec.ld();
        const TGP_SIZE = comptime spec.tgpSize();
        const ROW_VECS = comptime if (spec.d_chunks == 1) @divExact(spec.bd, 8) else spec.wn * @divExact(spec.dChunk(), 8);
        const TOTAL_VECS = comptime spec.bk * ROW_VECS;
        const kv_token_stride = num_kv_heads.to(.ulong).mul(spec.bd);
        const kv_block_stride = kv_token_stride.mul(@as(u64, @intCast(block_size)));
        const head_off = kv_head_idx.to(.ulong).mul(spec.bd);
        const is_pow2 = block_size > 0 and (block_size & (block_size - 1)) == 0;
        const block_shift: i32 = if (is_pow2) @intCast(@ctz(@as(u32, @intCast(block_size)))) else 0;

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
                const blk_idx = if (is_pow2) kv_pos.shr(block_shift) else kv_pos.div(block_size);
                const in_blk = if (is_pow2) kv_pos.bitAnd(block_size - 1) else kv_pos.rem(block_size);
                const pb = block_table.load(blk_idx).to(.ulong);
                const off = pb.mul(kv_block_stride).add(in_blk.to(.ulong).mul(kv_token_stride)).add(head_off).add(src_d.to(.ulong));
                val.yieldThen(.{kv_cache.add(off).to(.uint4).load(0)});
            }
            {
                val.yieldElse(.{b.constant(.uint4, 0)});
            }
            smem.add(dst_off).to(.uint4).store(0, val.results[0]);
            loop.close();
        }
    }

    const SeqLoc = struct {
        seq_idx: Value,
        q_seq_start: Value,
        cur_q_len: Value,
        q_pos_start: Value,
    };

    fn findSeqOrZeroPadding(
        b: *Builder,
        comptime spec: NaxAttnSpec,
        a: anytype,
        head_idx: Value,
        q_block_global_idx: Value,
        tid: Value,
    ) SeqLoc {
        const BQ = spec.bq;
        const BD = spec.bd;
        const HEAD_VEC = comptime @divExact(BD, 8);
        const num_seqs = a.args.field("num_seqs");
        const num_heads = a.args.field("num_heads");
        const total_q_tokens = a.args.field("total_q_tokens");

        const first_seq = b.local(.int, 0);
        const last_seq = b.local(.int, num_seqs);
        var search = b.openLoop(.{});
        {
            search.body(first_seq.lt(last_seq));
        }
        {
            const mid = first_seq.add(last_seq).add(1).shr(1);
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

        var is_pad = b.openIf(first_seq.ge(num_seqs));
        {
            const total_real = a.cu_seqlens_q.load(num_seqs);
            const first_pad_block = total_real.div(BQ).add(num_seqs);
            const pad_row_start = total_real.add(q_block_global_idx.sub(first_pad_block).mul(BQ));
            var has_pad = b.openIf(pad_row_start.lt(total_q_tokens));
            {
                const pad_rows = b.min(BQ, total_q_tokens.sub(pad_row_start));
                const q_stride = num_heads.to(.long).mul(BD);
                const pad_base = a.out.add(pad_row_start.to(.long).mul(q_stride).add(head_idx.to(.long).mul(BD)));
                const z = b.constant(.uint4, 0);
                var loop = b.openFor(tid, pad_rows.mul(HEAD_VEC), comptime spec.tgpSize());
                {
                    const idx = loop.iv;
                    const r = idx.div(HEAD_VEC);
                    const dv = idx.rem(HEAD_VEC);
                    pad_base.add(r.to(.long).mul(q_stride).add(dv.mul(8))).to(.uint4).store(0, z);
                    loop.close();
                }
                has_pad.close();
            }
            b.return_();
            is_pad.close();
        }

        const seq_idx = first_seq.rvalue();
        const q_seq_start = a.cu_seqlens_q.load(seq_idx);
        const cur_q_len = a.cu_seqlens_q.load(seq_idx.add(1)).sub(q_seq_start);
        const q_block_start = q_seq_start.div(BQ).add(seq_idx);
        const q_pos_start = q_block_global_idx.sub(q_block_start).mul(BQ);
        b.returnIf(q_pos_start.ge(cur_q_len));

        return .{
            .seq_idx = seq_idx,
            .q_seq_start = q_seq_start,
            .cur_q_len = cur_q_len,
            .q_pos_start = q_pos_start,
        };
    }

    fn softmaxAndUpdate(
        b: *Builder,
        comptime scalar: Scalar,
        comptime spec: NaxAttnSpec,
        cfg: Cfg,
        a: anytype,
        s_tile: NaxTile(.float, 1, spec.tk()),
        p_tile: NaxTile(scalar, 1, spec.tk()),
        o_tile: NaxTile(.float, 1, spec.tdHalf()),
        max_score: *[2]Value,
        sum_score: *[2]Value,
        row_head: *const [2]Value,
        tile_start: Value,
        seq_len: Value,
        min_q_pos: Value,
        max_q_pos: Value,
        context_len: Value,
        q_pos_start: Value,
        tm: Value,
        coord: NaxCoord,
        scale_log2: Value,
    ) void {
        const BK = spec.bk;
        const TK = comptime spec.tk();
        const scale = a.args.field("scale");
        const softcapping = a.args.field("softcapping");
        const sliding_window = a.args.field("sliding_window");
        const bias_extent = a.args.field("bias_extent");

        var tile_no_mask = if (cfg.has_softcap or cfg.has_rel_bias)
            b.constant(.bool, false)
        else
            tile_start.add(BK).le(seq_len);
        if (!cfg.has_softcap and !cfg.has_rel_bias) {
            if (cfg.causal) tile_no_mask = tile_no_mask.bitAnd(tile_start.add(BK - 1).le(min_q_pos));
            if (cfg.has_window) tile_no_mask = tile_no_mask.bitAnd(tile_start.ge(max_q_pos.add(1).sub(sliding_window)));
        }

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
                        const raw_elem = row_v.at(@as(i32, @intCast(jj)));
                        var s = if (cfg.has_softcap) blk: {
                            const raw = raw_elem.mul(scale);
                            break :blk b.precise().tanh(b.clamp(raw.div(softcapping), @as(f32, -10.0), @as(f32, 10.0))).mul(softcapping).mul(log2e);
                        } else raw_elem.mul(scale_log2);
                        if (cfg.has_rel_bias) {
                            s = s.add(paged_attn.loadRelBias(b, a.rel_bias, row_head[ii].rvalue(), q_abs.sub(kv_pos), bias_extent).mul(log2e));
                        }
                        var masked = kv_pos.ge(seq_len);
                        if (cfg.causal) masked = masked.bitOr(kv_pos.gt(q_abs));
                        if (cfg.has_window) masked = masked.bitOr(kv_pos.lt(q_abs.add(1).sub(sliding_window)));
                        elems[jj] = b.ternary(masked, masked_v, s);
                    }
                    s_tile.setRow(0, ik, ii, b.vec(.float4, .{ elems[0], elems[1], elems[2], elems[3] }));
                }
            }
            fast_mask.close();
        }

        var tile_max = [2]Value{ b.local(.float, masked_score), b.local(.float, masked_score) };
        s_tile.rowReduceMax(b, &tile_max);

        var factor: [2]Value = undefined;
        var eff_max: [2]Value = undefined;
        inline for (0..2) |r| {
            const prev_max = max_score[r].rvalue();
            const grown_max = b.max(prev_max, tile_max[r].rvalue());
            const grew = grown_max.gt(prev_max);
            const was_empty = if (cfg.has_sinks) b.constant(.bool, false) else prev_max.le(masked_score);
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
        const q_block_global_idx = a.tgp.y().to(.int);
        const num_heads = a.args.field("num_heads");
        const num_kv_heads = a.args.field("num_kv_heads");
        const max_blocks = a.args.field("max_num_blocks_per_seq");
        const scale = a.args.field("scale");
        const sliding_window = a.args.field("sliding_window");
        const kv_head_idx = head_idx.div(num_heads.div(num_kv_heads));

        const loc = findSeqOrZeroPadding(b, spec, a, head_idx, q_block_global_idx, tid);
        const seq_len = a.context_lens.load(loc.seq_idx);
        const context_len = seq_len.sub(loc.cur_q_len);
        const valid_q = b.min(BQ, loc.cur_q_len.sub(loc.q_pos_start));

        const q_stride = num_heads.to(.long).mul(BD);
        const q_block_off = loc.q_seq_start.add(loc.q_pos_start).to(.long).mul(q_stride).add(head_idx.to(.long).mul(BD));
        const q_block = a.q.add(q_block_off);
        const out_block = a.out.add(q_block_off);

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
        const row_head = [2]Value{ b.local(.ulong, b.constant(.ulong, 0)), b.local(.ulong, b.constant(.ulong, 0)) };
        if (cfg.has_sinks or cfg.has_rel_bias) {
            const num_heads_u = num_heads.to(.ulong);
            const head_u = head_idx.to(.ulong);
            var active_rh = b.openIf(sg_valid_q.gt(0));
            {
                inline for (0..2) |ii| {
                    const local_q = b.min(tm.add(coord.row).add(@as(i32, @intCast(ii * 8))), valid_q.sub(1));
                    const rh = loc.q_seq_start.add(loc.q_pos_start).add(local_q).to(.ulong).mul(num_heads_u).add(head_u);
                    row_head[ii].assign(rh);
                    if (cfg.has_sinks) {
                        max_score[ii].assign(a.sinks.load(rh).mul(log2e));
                        sum_score[ii].assign(1.0);
                    }
                }
                active_rh.close();
            }
        }

        const block_table = a.block_tables.add(loc.seq_idx.to(.long).mul(max_blocks));

        const min_q_pos = context_len.add(loc.q_pos_start);
        const max_q_pos = context_len.add(loc.q_pos_start).add(valid_q).sub(1);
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
                loadPagedKvTile(b, spec, d_chunk, k_smem, a.k_cache, block_table, tile_start, seq_len, kv_head_idx, num_kv_heads, tid, cfg.block_size);
                if (comptime spec.side_by_side_kv) {
                    loadPagedKvTile(b, spec, 0, v_smem, a.v_cache, block_table, tile_start, seq_len, kv_head_idx, num_kv_heads, tid, cfg.block_size);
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
                        softmaxAndUpdate(b, scalar, spec, cfg, a, s_tile, p_tile, o_tile, &max_score, &sum_score, &row_head, tile_start, seq_len, min_q_pos, max_q_pos, context_len, loc.q_pos_start, tm, coord, scale_log2);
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
                    loadPagedKvTile(b, spec, 0, v_smem, a.v_cache, block_table, tile_start, seq_len, kv_head_idx, num_kv_heads, tid, cfg.block_size);
                }
                var active_sm = b.openIf(sg_valid_q.gt(0));
                {
                    peer_s.load(b, s_smem_pair.peer, BK, coord, .{ .vec4 = true });
                    inline for (0..TK) |ik| {
                        inline for (0..2) |ii| {
                            s_tile.setRow(0, ik, ii, s_tile.getRow(0, ik, ii).add(peer_s.getRow(0, ik, ii)));
                        }
                    }
                    softmaxAndUpdate(b, scalar, spec, cfg, a, s_tile, p_tile, o_tile, &max_score, &sum_score, &row_head, tile_start, seq_len, min_q_pos, max_q_pos, context_len, loc.q_pos_start, tm, coord, scale_log2);
                    active_sm.close();
                }
                if (comptime spec.d_chunks == 1) {
                    b.threadgroupBarrier(.mem_threadgroup);
                }
            }

            // 3. P @ V accumulation.
            inline for (0..@as(usize, @intCast(spec.d_chunks))) |dc| {
                if (comptime spec.d_chunks > 1) {
                    loadPagedKvTile(b, spec, @intCast(dc), v_smem, a.v_cache, block_table, tile_start, seq_len, kv_head_idx, num_kv_heads, tid, cfg.block_size);
                    b.threadgroupBarrier(.mem_threadgroup);
                } else if (comptime spec.wn == 1 and !spec.side_by_side_kv) {
                    b.threadgroupBarrier(.mem_threadgroup);
                    loadPagedKvTile(b, spec, 0, v_smem, a.v_cache, block_table, tile_start, seq_len, kv_head_idx, num_kv_heads, tid, cfg.block_size);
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
    }
};

test "the NAX paged attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_dim| {
            const bqs: []const i32 = if (head_dim >= 256) &.{32} else &.{ 16, 32, 64 };
            for (bqs) |bq| {
                allocator.free(try PagedAttnNax.Kernel.emit(allocator, .{
                    .dtype = dtype,
                    .head_dim = head_dim,
                    .bq = bq,
                    .block_size = 16,
                    .causal = true,
                }));
                allocator.free(try PagedAttnNax.Kernel.emit(allocator, .{
                    .dtype = dtype,
                    .head_dim = head_dim,
                    .bq = bq,
                    .block_size = 12,
                    .causal = false,
                    .has_window = true,
                    .has_sinks = true,
                    .has_rel_bias = true,
                    .has_softcap = true,
                }));
            }
        }
    }
}

//! pa_nax: paged attention over `nax.Tile` 16x32x16 MMA (Apple M5 and later),
//! causal or bidirectional, with sliding windows, sinks and relative biases;
//! blocks past the last sequence zero the padding rows.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const nax = @import("zml/kernels/attention/metal").nax;
const paged_attn = @import("paged_attn.zig");

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

pub const PagedAttnNax = struct {
    /// paged_attention_tiled's config and the query tile.
    pub const Cfg = struct {
        tiled: paged_attn.PagedAttentionTiled.Cfg,
        bq: i32,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "pa_nax",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "seq_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    pub fn selectBq(head_dim: i64, max_seqlen_q: usize) i32 {
        if (head_dim == 512) return 32;
        if (head_dim == 256) return if (max_seqlen_q > 32) 64 else 32;
        if (head_dim == 96 or head_dim == 128) return 16;
        if (max_seqlen_q > 32) return 64;
        if (max_seqlen_q > 16) return 32;
        return 16;
    }

    pub fn tileSpec(cfg: Cfg) nax.Spec {
        return nax.specFor(cfg.tiled.head_dim, cfg.bq) orelse std.debug.panic("pa_nax: unsupported head_dim {d}", .{cfg.tiled.head_dim});
    }

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        const T = cfg.tiled.dtype;
        switch (T.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.tiled.head_dim) {
                inline 32, 64 => |hd| switch (cfg.bq) {
                    inline 16, 32, 64 => |bq_v| try dispatchImpl(b, scalar, comptime nax.specFor(hd, bq_v).?, cfg.tiled),
                    else => std.debug.panic("pa_nax: unsupported bq {d} (16, 32, or 64)", .{cfg.bq}),
                },
                inline 96, 128 => |hd| switch (cfg.bq) {
                    16 => try dispatchImpl(b, scalar, comptime nax.specFor(hd, 16).?, cfg.tiled),
                    else => std.debug.panic("pa_nax: unsupported bq {d} for head_dim {d} (16)", .{ cfg.bq, hd }),
                },
                256 => switch (cfg.bq) {
                    inline 32, 64 => |bq_v| try dispatchImpl(b, scalar, comptime nax.specFor(256, bq_v).?, cfg.tiled),
                    else => std.debug.panic("pa_nax: unsupported bq {d} for head_dim 256 (32 or 64)", .{cfg.bq}),
                },
                512 => try dispatchImpl(b, scalar, comptime nax.specFor(512, 32).?, cfg.tiled),
                else => std.debug.panic("pa_nax: unsupported head_dim {d}", .{cfg.tiled.head_dim}),
            },
            else => std.debug.panic("pa_nax: unsupported dtype {s}", .{T.name()}),
        }
    }

    fn dispatchImpl(b: *Builder, comptime scalar: Scalar, comptime spec: nax.Spec, cfg: paged_attn.PagedAttentionTiled.Cfg) metal.FinishError!void {
        const T: Type = .{ .scalar = scalar };
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        if (comptime spec.wn > 1) {
            const a = try b.declareArgs(.{
                .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .k_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .v_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .block_tables = int_in,
                .seq_lens = int_in,
                .cu_seqlens_q = int_in,
                .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
                .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
                .out = .{ .buffer = .{ .type = T, .restrict = true } },
                .args = .{ .constant_struct = paged_attn.TiledArgs },
                .shared_mem = .{ .threadgroup = .char },
                .tgp = .{ .threadgroup_position_in_grid = .uint3 },
                .sg = .{ .simdgroup_index_in_threadgroup = .uint },
                .lane = .{ .thread_index_in_simdgroup = .uint },
            });
            impl(b, scalar, spec, cfg, a, a.shared_mem);
        } else {
            const a = try b.declareArgs(.{
                .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .k_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .v_cache = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .block_tables = int_in,
                .seq_lens = int_in,
                .cu_seqlens_q = int_in,
                .sinks = .{ .buffer = .{ .type = .float, .const_ = true, .restrict = true } },
                .rel_bias = .{ .buffer = .{ .type = .bfloat, .const_ = true, .restrict = true } },
                .out = .{ .buffer = .{ .type = T, .restrict = true } },
                .args = .{ .constant_struct = paged_attn.TiledArgs },
                .tgp = .{ .threadgroup_position_in_grid = .uint3 },
                .sg = .{ .simdgroup_index_in_threadgroup = .uint },
                .lane = .{ .thread_index_in_simdgroup = .uint },
            });
            impl(b, scalar, spec, cfg, a, null);
        }
    }

    /// K or V rows of a sequence's pages and a KV head, deduplicating `block_table`
    /// loads whenever `block_size` is a multiple of 16 or 32.
    const Rows = struct {
        cache: Value,
        paged: paged_attn.PagedRows,

        pub fn rowPtr(self: Rows, pos: Value, d: Value) Value {
            return self.cache.add(self.paged.offset(pos).add(d.to(.ulong)));
        }

        pub fn tilePtrs(
            self: Rows,
            b: *Builder,
            comptime TK: usize,
            tile_start: Value,
            last_kv: Value,
            coord: metal.nax.Coord,
            d_col: Value,
        ) [TK][2]Value {
            const d_u = d_col.to(.ulong);
            var ptrs: [TK][2]Value = undefined;
            if (@rem(self.paged.block_size, 32) == 0) {
                inline for (0..TK / 2) |ik2| {
                    const base32: i32 = @intCast(ik2 * 32);
                    const pb = self.paged.pageBase(b.min(tile_start.add(base32), last_kv)).add(d_u);
                    inline for (0..2) |sub| {
                        const ik = ik2 * 2 + sub;
                        inline for (0..2) |r| {
                            const off: i32 = @intCast(ik * 16 + r * 8);
                            const kv_pos = b.min(tile_start.add(coord.row).add(off), last_kv);
                            ptrs[ik][r] = self.cache.add(self.paged.offsetInPage(pb, kv_pos));
                        }
                    }
                }
            } else if (@rem(self.paged.block_size, 16) == 0) {
                inline for (0..TK) |ik| {
                    const base16: i32 = @intCast(ik * 16);
                    const pb = self.paged.pageBase(b.min(tile_start.add(base16), last_kv)).add(d_u);
                    inline for (0..2) |r| {
                        const off: i32 = @intCast(ik * 16 + r * 8);
                        const kv_pos = b.min(tile_start.add(coord.row).add(off), last_kv);
                        ptrs[ik][r] = self.cache.add(self.paged.offsetInPage(pb, kv_pos));
                    }
                }
            } else {
                inline for (0..TK) |ik| {
                    inline for (0..2) |r| {
                        const off: i32 = @intCast(ik * 16 + r * 8);
                        const kv_pos = b.min(tile_start.add(coord.row).add(off), last_kv);
                        ptrs[ik][r] = self.cache.add(self.paged.offset(kv_pos).add(d_u));
                    }
                }
            }
            return ptrs;
        }
    };

    fn impl(b: *Builder, comptime scalar: Scalar, comptime spec: nax.Spec, cfg: paged_attn.PagedAttentionTiled.Cfg, a: anytype, shared_mem: ?Value) void {
        const BQ = spec.bq;
        const BD = spec.bd;

        const th: nax.Threads = .init(b, spec, a.sg, a.lane);

        const head_idx = a.tgp.x().to(.int);
        const q_block_global_idx = a.tgp.y().to(.int);
        const num_heads = a.args.field("num_heads");
        const num_kv_heads = a.args.field("num_kv_heads");
        const max_blocks = a.args.field("max_num_blocks_per_seq");
        const kv_head_idx = head_idx.div(num_heads.div(num_kv_heads));

        const q_stride = num_heads.to(.long).mul(BD);
        const loc = paged_attn.locateQueryBlock(b, a, BQ, BD, q_block_global_idx, head_idx, q_stride, th.tid, comptime spec.tgpSize());
        const seq_len = a.seq_lens.load(loc.seq_idx);
        const first_token = loc.q_seq_start.add(loc.q_pos_start);
        const q_block_off = first_token.to(.long).mul(q_stride).add(head_idx.to(.long).mul(BD));
        const block_table = a.block_tables.add(loc.seq_idx.to(.long).mul(max_blocks));
        const paged: paged_attn.PagedRows = .init(block_table, kv_head_idx, num_kv_heads, BD, cfg.block_size);
        const k_rows: Rows = .{ .cache = a.k_cache, .paged = paged };
        const v_rows: Rows = .{ .cache = a.v_cache, .paged = paged };

        nax.attend(b, scalar, spec, th, shared_mem, .{
            .q = a.q.add(q_block_off),
            .out = a.out.add(q_block_off),
            .q_stride = q_stride,
            .valid_q = b.min(BQ, loc.cur_q_len.sub(loc.q_pos_start)),
            .seq_len = seq_len,
            .context_len = seq_len.sub(loc.cur_q_len),
            .q_pos_start = loc.q_pos_start,
            .scale = a.args.field("scale"),
            .causal = cfg.causal,
            .sliding_window = if (cfg.has_window) a.args.field("sliding_window") else null,
            .sinks = if (cfg.has_sinks) a.sinks else null,
            .rel_bias = if (cfg.bias_extent > 0) a.rel_bias else null,
            .bias_extent = cfg.bias_extent,
            .token_heads = .{ .first = first_token, .num_heads = num_heads, .head = head_idx },
        }, k_rows, v_rows);
    }
};

test "the NAX paged attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_dim| {
            const bqs: []const i32 = if (head_dim == 512) &.{32} else if (head_dim == 256) &.{ 32, 64 } else if (head_dim == 96 or head_dim == 128) &.{16} else &.{ 16, 32, 64 };
            for (bqs) |bq| {
                allocator.free(try PagedAttnNax.Kernel.emit(allocator, .{
                    .tiled = .{ .dtype = dtype, .head_dim = head_dim, .block_size = 16, .causal = true },
                    .bq = bq,
                }));
                allocator.free(try PagedAttnNax.Kernel.emit(allocator, .{
                    .tiled = .{ .dtype = dtype, .head_dim = head_dim, .block_size = 32, .causal = true },
                    .bq = bq,
                }));
                allocator.free(try PagedAttnNax.Kernel.emit(allocator, .{
                    .tiled = .{ .dtype = dtype, .head_dim = head_dim, .block_size = 12, .causal = false, .has_window = true, .has_sinks = true, .bias_extent = 1024 },
                    .bq = bq,
                }));
            }
        }
    }
}

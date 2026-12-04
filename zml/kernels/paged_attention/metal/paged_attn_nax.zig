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
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        bq: i32,
        block_size: i32,
        causal: bool = true,
        has_window: bool = false,
        has_sinks: bool = false,
        /// 0 without a relative bias.
        bias_extent: i32 = 0,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "pa_nax",
        .inputs = &.{ "q", "k_cache", "v_cache", "block_tables", "seq_lens", "cu_seqlens_q", "sinks", "rel_bias" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .run = run,
    });

    pub fn selectBq(head_dim: i64, max_seqlen_q: usize) i32 {
        if (head_dim >= 256) return 32;
        if (max_seqlen_q > 32) return 64;
        if (max_seqlen_q > 16) return 32;
        return 16;
    }

    pub fn tileSpec(cfg: Cfg) nax.Spec {
        return nax.specFor(cfg.head_dim, cfg.bq) orelse std.debug.panic("pa_nax: unsupported head_dim {d}", .{cfg.head_dim});
    }

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        if (!cfg.dtype.eql(.bfloat) and !cfg.dtype.eql(.half)) {
            std.debug.panic("pa_nax: unsupported dtype {s}", .{cfg.dtype.name()});
        }
        if (cfg.block_size <= 0) {
            std.debug.panic("pa_nax: block_size must be > 0, got {d}", .{cfg.block_size});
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
            .out = .{ .buffer = .{ .type = T, .restrict = true } },
            .args = .{ .constant_struct = paged_attn.TiledArgs },
            .shared_mem = .{ .threadgroup = .char },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .sg = .{ .simdgroup_index_in_threadgroup = .uint },
            .lane = .{ .thread_index_in_simdgroup = .uint },
        });

        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_dim) {
                inline 32, 64, 96, 128 => |hd| switch (cfg.bq) {
                    inline 16, 32, 64 => |bq_v| impl(b, scalar, comptime nax.specFor(hd, bq_v).?, cfg, a),
                    else => std.debug.panic("pa_nax: unsupported bq {d} (16, 32, or 64)", .{cfg.bq}),
                },
                inline 256, 512 => |hd| impl(b, scalar, comptime nax.specFor(hd, 32).?, cfg, a),
                else => std.debug.panic("pa_nax: unsupported head_dim {d}", .{cfg.head_dim}),
            },
            else => unreachable,
        }
    }

    /// K or V rows of a sequence's pages and a KV head.
    const Rows = struct {
        cache: Value,
        block_table: Value,
        token_stride: Value,
        block_stride: Value,
        head_off: Value,
        block_size: i32,

        fn init(comptime spec: nax.Spec, cache: Value, block_table: Value, kv_head_idx: Value, num_kv_heads: Value, block_size: i32) Rows {
            const token_stride = num_kv_heads.to(.ulong).mul(spec.bd);
            return .{
                .cache = cache,
                .block_table = block_table,
                .token_stride = token_stride,
                .block_stride = token_stride.mul(@as(u64, @intCast(block_size))),
                .head_off = kv_head_idx.to(.ulong).mul(spec.bd),
                .block_size = block_size,
            };
        }

        pub fn rowPtr(self: Rows, pos: Value, d: Value) Value {
            const off = paged_attn.pagedOffset(self.block_table, pos, self.block_size, self.token_stride, self.block_stride);
            return self.cache.add(off.add(self.head_off).add(d.to(.ulong)));
        }
    };

    fn impl(b: *Builder, comptime scalar: Scalar, comptime spec: nax.Spec, cfg: Cfg, a: anytype) void {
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

        nax.attend(b, scalar, spec, th, a.shared_mem, .{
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
        }, Rows.init(spec, a.k_cache, block_table, kv_head_idx, num_kv_heads, cfg.block_size), Rows.init(spec, a.v_cache, block_table, kv_head_idx, num_kv_heads, cfg.block_size));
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
                    .bias_extent = 1024,
                }));
            }
        }
    }
}

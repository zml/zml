//! fa_nax: FlashAttention forward over `nax.Tile` 16x32x16 MMA (Apple M5 and
//! later), causal or bidirectional, zeroing queries past `live`. `tileSpec`
//! gives the tiles of each head dimension.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const attention = @import("zml/kernels/attention/metal");
const nax = attention.nax;

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

pub const FaNax = struct {
    pub const Cfg = struct {
        dtype: Type,
        head_dim: i32,
        causal: bool = true,
    };

    /// The runtime arguments of fa_nax and fa_tiled.
    pub const HostArgs = extern struct {
        num_heads: i32,
        num_kv_heads: i32,
        q_len: i32,
        k_len: i32,
        scale: f32,
    };

    pub const Args: metal.Struct = .{ .name = "fa_nax_args", .fields = &.{
        .{ .name = "num_heads", .type = .int },
        .{ .name = "num_kv_heads", .type = .int },
        .{ .name = "q_len", .type = .int },
        .{ .name = "k_len", .type = .int },
        .{ .name = "scale", .type = .float },
    } };

    /// The tiles of a head dimension, null when unsupported.
    pub fn tileSpec(head_dim: i64) ?nax.Spec {
        return nax.specFor(head_dim, 64);
    }

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_nax",
        .inputs = &.{ "q", "k", "v", "token_index", "live" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_dim) {
                inline 32, 64, 96, 128, 256, 512 => |hd| try dispatchImpl(b, scalar, comptime tileSpec(hd).?, cfg),
                else => std.debug.panic("fa_nax: unsupported head_dim {d}", .{cfg.head_dim}),
            },
            else => std.debug.panic("fa_nax: unsupported dtype {s}", .{cfg.dtype.name()}),
        }
    }

    fn dispatchImpl(b: *Builder, comptime scalar: Scalar, comptime spec: nax.Spec, cfg: Cfg) metal.FinishError!void {
        const T: Type = .{ .scalar = scalar };
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        if (comptime spec.wn > 1) {
            const a = try b.declareArgs(.{
                .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .k = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .v = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .token_index = int_in,
                .live = int_in,
                .out = .{ .buffer = .{ .type = T, .restrict = true } },
                .args = .{ .constant_struct = Args },
                .shared_mem = .{ .threadgroup = .char },
                .tgp = .{ .threadgroup_position_in_grid = .uint3 },
                .sg = .{ .simdgroup_index_in_threadgroup = .uint },
                .lane = .{ .thread_index_in_simdgroup = .uint },
            });
            impl(b, scalar, spec, cfg, a, a.shared_mem);
        } else {
            const a = try b.declareArgs(.{
                .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .k = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .v = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
                .token_index = int_in,
                .live = int_in,
                .out = .{ .buffer = .{ .type = T, .restrict = true } },
                .args = .{ .constant_struct = Args },
                .tgp = .{ .threadgroup_position_in_grid = .uint3 },
                .sg = .{ .simdgroup_index_in_threadgroup = .uint },
                .lane = .{ .thread_index_in_simdgroup = .uint },
            });
            impl(b, scalar, spec, cfg, a, null);
        }
    }

    /// K or V rows of the batch row and KV head, `stride` elements apart.
    const Rows = struct {
        base: Value,
        stride: Value,

        pub fn rowPtr(self: Rows, pos: Value, d: Value) Value {
            return self.base.add(pos.to(.long).mul(self.stride).add(d));
        }
    };

    fn impl(b: *Builder, comptime scalar: Scalar, comptime spec: nax.Spec, cfg: Cfg, a: anytype, shared_mem: ?Value) void {
        const BQ = spec.bq;
        const BD = spec.bd;

        const th: nax.Threads = .init(b, spec, a.sg, a.lane);

        const head_idx = a.tgp.x().to(.int);
        const q_pos_start = a.tgp.y().to(.int).mul(BQ);
        const batch = a.tgp.z().to(.int);
        const num_heads = a.args.field("num_heads");
        const num_kv_heads = a.args.field("num_kv_heads");
        const q_len = a.args.field("q_len");
        const k_len = a.args.field("k_len");
        const scale = a.args.field("scale");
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
            attention.zeroRows(b, out_block, block_rows, q_stride, BD, th.tid, comptime spec.tgpSize());
            b.return_();
            dead.close();
        }

        const context_len = if (cfg.causal) a.token_index.load(batch) else b.constant(.int, 0);
        const seq_len = if (cfg.causal) b.min(k_len, context_len.add(live_q)) else k_len;

        const kv_batch_off = batch.to(.long).mul(k_len).mul(kv_stride).add(kv_head_idx.to(.long).mul(BD));
        nax.attend(b, scalar, spec, th, shared_mem, .{
            .q = a.q.add(q_block_off),
            .out = out_block,
            .q_stride = q_stride,
            .valid_q = valid_q,
            .seq_len = seq_len,
            .context_len = context_len,
            .q_pos_start = q_pos_start,
            .scale = scale,
            .causal = cfg.causal,
        }, Rows{ .base = a.k.add(kv_batch_off), .stride = kv_stride }, Rows{ .base = a.v.add(kv_batch_off), .stride = kv_stride });

        var trailing = b.openIf(valid_q.lt(block_rows));
        {
            attention.zeroRows(b, out_block.add(valid_q.to(.long).mul(q_stride)), block_rows.sub(valid_q), q_stride, BD, th.tid, comptime spec.tgpSize());
            trailing.close();
        }
    }
};

test "the NAX flash attention kernels emit verified modules" {
    const allocator = std.testing.allocator;
    for ([_]Type{ .half, .bfloat }) |dtype| {
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_dim| {
            for ([_]bool{ true, false }) |causal| {
                allocator.free(try FaNax.Kernel.emit(allocator, .{
                    .dtype = dtype,
                    .head_dim = head_dim,
                    .causal = causal,
                }));
            }
        }
    }
}

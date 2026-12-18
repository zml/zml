//! Metal flash attention over contiguous `[batch, keys, kv_heads, head_dim]`
//! K/V, causal from `token_index`: fa_vec and fa_vec_reduce for decode,
//! fa_tiled otherwise.

const std = @import("std");

const metal = @import("zml/core").kernel.metal;
const attention = @import("zml/kernels/attention/metal");
const steel = attention.steel;
const flash_attn_nax = @import("flash_attn_nax.zig");

const ArgSpec = metal.ArgSpec;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const simd_width = attention.simd_width;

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

    pub const Args: metal.Struct = .{ .name = "fa_vec_args", .fields = &.{
        .{ .name = "num_heads", .type = .int },
        .{ .name = "n_kv", .type = .int },
        .{ .name = "k_len", .type = .int },
        .{ .name = "scale", .type = .float },
    } };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_vec",
        .inputs = &.{ "q", "k", "v", "token_index" },
        .outputs = &.{"dst"},
        .constants = &.{"args"},
        .fast_math = false,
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

        const D = cfg.head_dim;
        const HG = cfg.heads;
        const NWG = cfg.splits;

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
        const decode: attention.VecDecode = .{
            .head_dim = D,
            .splits = NWG,
            .lane = a.tiisg,
            .split = iwg,
            .live = live,
            .row = rid,
            .rows = nrows,
            .q = a.q,
            .k = a.k.add(first),
            .v = a.v.add(first),
            .dst = a.dst,
            .args = a.args,
            .kv_len = kv_len,
        };
        const keys: Keys = .{ .position_bytes = position_bytes };
        decode.run(b, keys);
    }

    /// K/V rows `position_bytes` apart from the batch row's first.
    const Keys = struct {
        position_bytes: Value,

        pub fn chunk(_: Keys, _: *Builder, _: Value, _: Value) void {}

        pub fn row(self: Keys, _: *Builder, _: void, base: Value, p: Value, _: Value) Value {
            return base.add(p.to(.ulong).mul(self.position_bytes));
        }
    };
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
        .fast_math = false,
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
        const rid = a.tgpig.at(0).to(.ulong);
        const r = a.tgpig.at(0).div(a.args.field("num_heads").to(.uint)).to(.int);
        const i = a.tgpig.at(1).to(.int).mul(simdgroups).add(a.sgitg.to(.int));
        const dst4 = a.dst.to(.bfloat4).add(rid.mul(@divExact(cfg.head_dim, 4)));
        const live = liveSplits(b, b.min(a.token_index.load(r).add(1), a.args.field("k_len")), cfg.splits);
        const merge: attention.MergeSplits = .{
            .htmp = a.htmp,
            .rows = a.tgpg.at(0),
            .row = rid,
            .i = i,
            .lane = a.tiisg,
            .live = live,
            .splits = cfg.splits,
            .head_dim = cfg.head_dim,
            .dst = dst4,
        };
        merge.run(b);
    }
};

/// fa_tiled: FlashAttention-2 over 8x8 simdgroup matrices (Apple M1-M4 Steel).
/// Supports causal & non-causal, GQA, BF16 & F16, and zeroing queries past
/// `live`.
pub const FaTiled = struct {
    pub const Cfg = flash_attn_nax.FaNax.Cfg;

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "fa_tiled",
        .inputs = &.{ "q", "k", "v", "token_index", "live" },
        .outputs = &.{"out"},
        .constants = &.{"args"},
        .fast_math = false,
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        const T = cfg.dtype;
        const int_in: ArgSpec = .{ .buffer = .{ .type = .int, .const_ = true, .restrict = true } };
        const a = try b.declareArgs(.{
            .out = .{ .buffer = .{ .type = T, .restrict = true } },
            .q = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .k = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .v = .{ .buffer = .{ .type = T, .const_ = true, .restrict = true } },
            .token_index = int_in,
            .live = int_in,
            .args = .{ .constant_struct = flash_attn_nax.FaNax.Args },
            .shared_mem = .{ .threadgroup = .char },
            .tgp = .{ .threadgroup_position_in_grid = .uint3 },
            .tgpg = .{ .threadgroups_per_grid = .uint3 },
            .tpt = .{ .thread_position_in_threadgroup = .uint3 },
            .sg_idx = .{ .simdgroup_index_in_threadgroup = .uint },
            .lane = .{ .thread_index_in_simdgroup = .uint },
        });

        switch (cfg.dtype.scalar) {
            inline .bfloat, .half => |scalar| switch (cfg.head_dim) {
                inline 32, 64, 96, 128, 256, 512 => |hd| impl(b, scalar, hd, cfg, a),
                else => std.debug.panic("fa_tiled: head_dim {d} unsupported", .{cfg.head_dim}),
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

        const thread_idx = a.tpt.x().to(.int);
        const head_idx = a.tgp.x().to(.int);
        const q_pos_start = a.tgp.y().to(.int).mul(BQ);
        const batch = a.tgp.z().to(.int);
        const num_heads = a.tgpg.x().to(.int);
        const num_kv_heads = a.args.field("num_kv_heads");
        const q_len = a.args.field("q_len");
        const k_len = a.args.field("k_len");
        const kv_head_idx = head_idx.div(num_heads.div(num_kv_heads));
        const q_stride = num_heads.mul(HEAD_SIZE);
        const kv_token_stride = num_kv_heads.mul(HEAD_SIZE);

        const block_rows = b.min(BQ, q_len.sub(q_pos_start));
        b.returnIf(block_rows.le(0));

        const live = a.live.load(0);
        const valid_q = b.min(block_rows, b.max(0, live.sub(q_pos_start)));
        const out_base = a.out.add(batch.mul(q_len).add(q_pos_start).to(.long).mul(q_stride).add(head_idx.mul(HEAD_SIZE)));

        var dead = b.openIf(valid_q.le(0));
        {
            attention.zeroRows(b, out_base, block_rows, q_stride, HEAD_SIZE, thread_idx, NUM_THREADS);
            b.return_();
            dead.close();
        }

        // Query i of the batch row is at position context_len + i.
        const context_len = if (cfg.causal) a.token_index.load(batch) else b.constant(.int, 0);
        const kv_base = batch.to(.long).mul(k_len).mul(kv_token_stride).add(kv_head_idx.mul(HEAD_SIZE));
        steel.attend(b, scalar, HEAD_SIZE, .{ .tid = thread_idx, .sg = a.sg_idx, .lane = a.lane }, a.shared_mem, .{
            .q = a.q.add(batch.mul(q_len).add(q_pos_start).to(.long).mul(q_stride).add(head_idx.mul(HEAD_SIZE))),
            .out = out_base,
            .q_stride = q_stride,
            .valid_q = valid_q,
            .seq_len = if (cfg.causal) b.min(k_len, context_len.add(live)) else k_len,
            .context_len = context_len,
            .q_pos_start = q_pos_start,
            .scale = a.args.field("scale"),
            .causal = cfg.causal,
        }, block_rows, a.k, a.v, Rows{ .base = kv_base, .stride = kv_token_stride });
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
        for ([_]i32{ 32, 64, 96, 128, 256, 512 }) |head_dim| {
            for ([_]bool{ true, false }) |causal| {
                allocator.free(try FaTiled.Kernel.emit(allocator, .{ .dtype = dtype, .head_dim = head_dim, .causal = causal }));
            }
        }
    }
}

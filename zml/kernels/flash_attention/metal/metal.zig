const std = @import("std");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const nn = @import("zml/nn");
const flash_attn = @import("flash_attn.zig");
const flash_attn_nax = @import("flash_attn_nax.zig");

pub const Metadata = struct {
    /// Live queries of a single-sequence prefill; 0 means all.
    num_tokens: zml.Tensor,

    pub fn init() Metadata {
        return .{ .num_tokens = .fromShape(.scalar(.u32)) };
    }

    pub fn initBuffer(self: Metadata, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(Metadata) {
        _ = self;
        return .{ .num_tokens = try zml.Buffer.scalar(io, platform, 0, .u32) };
    }

    pub fn deinitBuffer(self: *zml.Bufferized(Metadata)) void {
        self.num_tokens.deinit();
    }
};

pub const AttentionOpts = struct {
    causal: bool = true,
    /// Below 0 for global attention.
    sliding_window: i32 = -1,
};

/// Causal attention: fa_vec for bf16 decode, dual-tier NAX/Steel prefill
/// otherwise, sdpa for unsupported dtypes and head sizes.
pub fn attention(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, token_index: zml.Tensor, metadata: Metadata) zml.Tensor {
    return attentionOpts(q, k, v, token_index, metadata, .{});
}

/// Flash attention on Metal with configurable causal masking and sliding window.
/// Uses fa_vec for causal global bf16 decode, dual-tier Apple M5+ NAX / M1-M4
/// Steel pure-Zig Metal DSL kernels for BF16/F16 head_dim in
/// {32, 64, 96, 128, 256, 512}, and nn.sdpa for unsupported dtypes or head sizes.
pub fn attentionOpts(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, token_index: zml.Tensor, metadata: Metadata, opts: AttentionOpts) zml.Tensor {
    const dtype = q.dtype();
    const head_dim = q.dim(.hd);
    if (!((dtype == .bf16 or dtype == .f16) and k.dtype() == dtype and v.dtype() == dtype and supportedHeadDim(head_dim))) {
        const seq_len = k.dim(.k);
        const mask: ?zml.Tensor = if (opts.causal)
            nn.causalAttnMask(.{ .q = seq_len, .k = seq_len }, dtype, null)
                .gatherSlices(zml.Shape.init(.{ .q = q.dim(.q) }, dtype), token_index.appendAxes(.{.coord}), .{})
        else
            null;
        return nn.sdpa(q, k, v, .{ .attn_mask = mask });
    }

    const batched = q.shape().hasTag(.b) != null;
    const qb = if (batched) q.transpose(.{ .b, .q, .h, .hd }) else q.transpose(.{ .q, .h, .hd }).insertAxes(0, .{.b});
    const kb = if (batched) k.transpose(.{ .b, .k, .h, .hd }) else k.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b});
    const vb = if (batched) v.transpose(.{ .b, .k, .h, .hd }) else v.transpose(.{ .k, .h, .hd }).insertAxes(0, .{.b});
    const positions = token_index.convert(.i32).broad(.init(.{ .b = qb.dim(.b) }, .i32));
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));

    const vec_head_dim = head_dim == 32 or head_dim == 64 or head_dim == 128 or head_dim == 256 or head_dim == 512;
    const out = if (opts.causal and opts.sliding_window < 0 and qb.dim(.q) == 1 and dtype == .bf16 and vec_head_dim)
        decode(qb, kb, vb, positions, scale)
    else
        prefillDualTier(qb, kb, vb, positions, liveQueries(qb, metadata), scale, opts);
    return (if (batched) out else out.squeeze(.b)).transpose(q.shape());
}

fn supportedHeadDim(head_dim: i64) bool {
    return switch (head_dim) {
        32, 64, 96, 128, 256, 512 => true,
        else => false,
    };
}

fn liveQueries(q: zml.Tensor, metadata: Metadata) zml.Tensor {
    const all: zml.Tensor = .scalar(q.dim(.q), .i32);
    if (q.dim(.b) != 1 or q.dim(.q) == 1) return all;
    const num_tokens = metadata.num_tokens.convert(.i32);
    return num_tokens.cmp(.GE, .scalar(1, .i32)).select(num_tokens.minimum(all), all);
}

/// `q` is `[b, 1, h, hd]`, `k` and `v` `[b, k, kv_h, hd]`.
fn decode(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, positions: zml.Tensor, scale: f32) zml.Tensor {
    const batch: i32 = @intCast(q.dim(.b));
    const num_heads: i32 = @intCast(q.dim(.h));
    const head_dim: i32 = @intCast(q.dim(.hd));
    const num_kv_heads: i32 = @intCast(k.dim(.h));
    const keys: i32 = @intCast(k.dim(.k));
    const nrows = batch * num_heads;
    const core_count = blk: {
        const platform = zml.Compiler.current().platform;
        break :blk platform.coreCountPerDevice() orelse std.debug.panic("Metal device has no core_count attribute", .{});
    };
    const launch = vecLaunch(nrows, @divExact(num_heads, num_kv_heads), keys, @intCast(core_count));
    const num_tgs = @divExact(launch.splits, launch.splits_per_threadgroup);
    const args: flash_attn.FaVec.HostArgs = .{ .num_heads = num_heads, .n_kv = num_kv_heads, .k_len = keys, .scale = scale };
    const cfg: flash_attn.FaVec.Cfg = .{
        .head_dim = head_dim,
        .heads = launch.heads,
        .splits = launch.splits,
        .splits_per_tg = launch.splits_per_threadgroup,
    };

    const dst = if (num_tgs == 1) q.shape() else zml.Shape.init(.{nrows * (head_dim * launch.splits + 2 * launch.splits)}, .f32);
    const out = flash_attn.FaVec.Kernel.call(.{ .q = q, .k = k, .v = v, .token_index = positions }, .{ .dst = dst }, .{
        .cfg = cfg,
        .grid = .{ @intCast(num_tgs), @intCast(@divExact(num_heads, launch.heads)), @intCast(batch) },
        .threadgroup = .{ 32, @intCast(launch.heads * launch.splits_per_threadgroup), 1 },
        .threadgroup_memory = flash_attn.FaVec.threadgroupMemory(cfg),
        .constants = .{ .args = .of(args) },
    }).dst;
    if (num_tgs == 1) return out;

    return flash_attn.FaVecReduce.Kernel.call(.{ .htmp = out, .token_index = positions }, .{ .dst = q.shape() }, .{
        .cfg = .{ .splits = launch.splits, .head_dim = head_dim },
        .grid = .{ @intCast(nrows), @intCast(@divExact(head_dim, 4 * flash_attn.FaVecReduce.simdgroups)), 1 },
        .threadgroup = .{ 32, flash_attn.FaVecReduce.simdgroups, 1 },
        .constants = .{ .args = .of(args) },
    }).dst;
}

/// Dual-tier M5+ NAX (`NaxTile` 64 TFLOPS) + M1-M4 Steel (`simdgroup_matrix`
/// 8x8) FlashAttention forward kernel, both in pure Zig `dsl/metal`.
/// `q` is `[b, q, h, hd]`, `k` and `v` `[b, k, kv_h, hd]`.
fn prefillDualTier(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, positions: zml.Tensor, live: zml.Tensor, scale: f32, opts: AttentionOpts) zml.Tensor {
    const batch: u32 = @intCast(q.dim(.b));
    const queries: i32 = @intCast(q.dim(.q));
    const num_heads: u32 = @intCast(q.dim(.h));
    const num_kv_heads: i32 = @intCast(k.dim(.h));
    const keys: i32 = @intCast(k.dim(.k));
    const head_dim = q.dim(.hd);
    const dtype = metal.from(q.dtype());
    const has_window = opts.sliding_window >= 0;

    // M1-M4 Steel tile geometry.
    const steel_tile = flash_attn.FaTiled.tileConfig(head_dim) orelse unreachable;
    const steel_cfg: flash_attn.FaTiled.Cfg = .{
        .dtype = dtype,
        .head_size = @intCast(head_dim),
        .bq = steel_tile[0],
        .tile_kv = steel_tile[1],
        .num_threads = steel_tile[2],
        .causal = opts.causal,
        .has_window = has_window,
    };
    const steel_q_blocks: u32 = @intCast(@divFloor(queries + steel_cfg.bq - 1, steel_cfg.bq));

    // Apple M5+ NAX tile geometry.
    const nax_cfg: flash_attn_nax.FaNax.Cfg = .{
        .dtype = dtype,
        .head_dim = @intCast(head_dim),
        .causal = opts.causal,
        .has_window = has_window,
    };
    const nax_bq = flash_attn_nax.FaNax.bq(head_dim);
    const nax_q_blocks: u32 = @intCast(@divFloor(queries + nax_bq - 1, nax_bq));
    const nax_args: flash_attn_nax.FaNax.HostArgs = .{
        .num_heads = @intCast(num_heads),
        .num_kv_heads = num_kv_heads,
        .q_len = queries,
        .k_len = keys,
        .scale = scale,
        .sliding_window = opts.sliding_window,
    };

    return metal.callDual(
        flash_attn.FaTiled.Kernel,
        flash_attn_nax.FaNax.Kernel,
        .{ .q = q, .k = k, .v = v, .token_index = positions, .live = live },
        .{ .out = q.shape() },
        .{
            .cfg = steel_cfg,
            .grid = .{ num_heads, steel_q_blocks, batch },
            .threadgroup = .{ @intCast(steel_cfg.num_threads), 1, 1 },
            .threadgroup_memory = flash_attn.FaTiled.threadgroupMemory(steel_cfg),
            .constants = .{
                .num_kv_heads = .of(num_kv_heads),
                .scale = .of(scale),
                .q_len = .of(queries),
                .k_len = .of(keys),
                .sliding_window = .of(opts.sliding_window),
            },
        },
        .{
            .cfg = nax_cfg,
            .grid = .{ num_heads, nax_q_blocks, batch },
            .threadgroup = .{ flash_attn_nax.FaNax.numThreads(head_dim), 1, 1 },
            .threadgroup_memory = flash_attn_nax.FaNax.threadgroupMemory(nax_cfg),
            .constants = .{ .args = .of(nax_args) },
        },
    ).out;
}

const VecLaunch = struct {
    heads: i32,
    splits: i32,
    splits_per_threadgroup: i32,
};

/// At most 256 threads, which every Apple GPU pipeline accepts. Splits past a
/// row's length exit early, so `splits` follows the core and row counts.
fn vecLaunch(rows: i32, group: i32, span: i32, cores: i32) VecLaunch {
    var heads: i32 = @min(group, 4);
    while (@rem(group, heads) != 0) heads -= 1;
    const want: i32 = if (rows <= 2 * cores) 128 else 64;
    const chunks = @divFloor(span + 31, 32);
    var splits: i32 = 1;
    while (splits * 2 <= @min(want, chunks)) splits *= 2;
    return .{ .heads = heads, .splits = splits, .splits_per_threadgroup = @min(splits, @divFloor(8, heads)) };
}

test vecLaunch {
    try std.testing.expectEqual(VecLaunch{ .heads = 4, .splits = 128, .splits_per_threadgroup = 2 }, vecLaunch(16, 4, 128000, 40));
    try std.testing.expectEqual(VecLaunch{ .heads = 1, .splits = 1, .splits_per_threadgroup = 1 }, vecLaunch(8, 1, 20, 40));
}

test {
    std.testing.refAllDecls(flash_attn);
    std.testing.refAllDecls(flash_attn_nax);
}

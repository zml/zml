//! Furiosa RNGD paged attention in TCL: f32 softmax and accumulation, BF16 contractions.
//! `defaultPlan` picks fusible BF16 decode kernels, else one-shot attention or a device loop over key chunks.
//! `Repro:` files are in the reproducer repository, platform/furiosa.
const std = @import("std");

const stdx = @import("stdx");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;

const hybrid_decode = @import("hybrid_decode.zig");
const paged_attn = @import("paged_attn.zig");
const paged_decode = @import("paged_decode.zig");
const sparse_attn = @import("sparse_attn.zig");

const Cfg = paged_attn.Cfg;
const Flash = paged_attn.Flash;
const OneShot = paged_attn.OneShot;
const prefill_block = paged_attn.prefill_block;

test {
    _ = hybrid_decode;
    _ = paged_attn;
    _ = paged_decode;
    _ = sparse_attn;
    const correctness_test = @import("correctness_test.zig");
    _ = @import("sparse_attn_test.zig");
    std.testing.refAllDecls(correctness_test.attention_test);
}

/// WORKAROUND (TCC 2026.5.0b0): flash decode with 8192-key chunks fails to
/// lower, so decode chunks hold 4096 keys. Repro: repro_flash_decode_8k_chunks.py.
/// Remove once 8192-key chunks compile.
const chunk_keys = 4096;
const flash_chunk_pairs = 512 * 2048;
/// WORKAROUND (TCC 2026.5.0b0): TCC's SRAM beam search fails to schedule `Flash`
/// when an `f32` score chunk exceeds 64 MiB (`16 * 512 * 2048` elements), e.g.
/// 1-chip 32-head prefill (`Hkv=8, G=4, B=64, I=32, Ck=512`). Bound total score
/// elements across query heads as well as per-head query-key pairs.
const flash_chunk_scores = 16 * flash_chunk_pairs;
const prefill_chunk_keys = 2048;

/// Bounds the key chunk length for `Flash` and `OneShot` so both per-head
/// query-key pairs (`rows * chunk <= flash_chunk_pairs`) and total `f32` score
/// elements (`query_heads * rows * chunk <= flash_chunk_scores`, 64 MiB) fit in
/// RNGD SRAM while staying aligned to `alignment`.
pub fn flashChunkKeys(
    keys: i64,
    rows: i64,
    query_heads: i64,
    alignment: i64,
    decode: bool,
) i64 {
    const max_chunk: i64 = if (decode) chunk_keys else prefill_chunk_keys;
    const pair_budget = @min(
        flash_chunk_pairs,
        @divTrunc(flash_chunk_scores, query_heads),
    );
    const key_budget = @min(max_chunk, @divTrunc(pair_budget, rows));
    const chunk_limit = @max(1, @divTrunc(key_budget, alignment)) * alignment;
    return @min(keys, chunk_limit);
}

/// WORKAROUND (TCC 2026.5.0b0): block counts that are not a power of two slow TCC's layout
/// search or panic its allocator. Repro: repro_flash_allocator_block_group_panic.py.
/// Remove once any count compiles.
fn prefillBlocks(tokens: i64, sequences: i64, block: i64) i64 {
    const blocks = @divTrunc(tokens + sequences * (block - 1), block);
    return @intCast(std.math.ceilPowerOfTwo(u64, @intCast(blocks)) catch unreachable);
}

fn prefillBlock(tokens: i64, sequences: i64) i64 {
    const short = prefill_block / 2;
    return if (short * prefillBlocks(tokens, sequences, short) < prefill_block * prefillBlocks(tokens, sequences, prefill_block)) short else prefill_block;
}

/// A straight-line head over each token's first `head` keys, then a device loop over
/// `chunk`-key chunks (none when zero), with tokens in groups of `group`.
pub const Plan = struct {
    head: i64,
    chunk: i64,
    group: i64,
};

pub var calibration_plan: ?Plan = null;

pub const paged = struct {
    pub const Options = struct {
        batch_size: usize,
        max_num_pages: usize,
        max_seqlen_q: usize,
        is_prefill: bool,

        pub fn isPrefill(self: Options) bool {
            return self.is_prefill;
        }

        pub fn maxNumPages(self: Options) usize {
            return self.max_num_pages;
        }
    };

    pub const Parameters = struct {
        block_table: Tensor,
        seq_lens: Tensor,
        query_start_len: Tensor,
        options_: Options,

        pub fn init(options_: Options) Parameters {
            return .{
                .block_table = .init(.{ .b = options_.batch_size, .p = options_.max_num_pages }, .i32),
                .seq_lens = .init(.{ .b = options_.batch_size }, .i32),
                .query_start_len = .init(.{ .b = options_.batch_size + 1 }, .i32),
                .options_ = options_,
            };
        }

        pub fn allocationSize(self: Parameters) usize {
            var allocation_size: usize = 0;

            allocation_size += self.block_table.byteSize();
            allocation_size += self.seq_lens.byteSize();
            allocation_size += self.query_start_len.byteSize();

            return allocation_size;
        }

        pub fn options(self: Parameters) Options {
            return self.options_;
        }
    };

    /// `q` is `{.b = tokens, .hkv, .hg, .hd}`, the caches `{.page, .k_chunk, .hkv, .hd}`.
    /// Sinks are one logit per query head.
    pub fn pagedAttention(parameters: Parameters, q: Tensor, k_cache: Tensor, v_cache: Tensor, opts: AttentionOptions) Tensor {
        stdx.debug.assert(opts.rel_bias == null and (opts.sink == null or opts.sink.?.rank() == 1), "TCL paged attention supports only per-head sinks and no relative bias", .{});
        stdx.debug.assert(q.rank() == 4 and k_cache.rank() == 4 and v_cache.rank() == 4 and k_cache.shape().eqlDims(v_cache.shape()), "TCL attention requires matching rank-four split K/V caches", .{});
        stdx.debug.assert(q.dtype().isFloat() and k_cache.dtype().isFloat() and v_cache.dtype().isFloat(), "TCL attention requires floating-point queries and caches", .{});
        stdx.debug.assert(q.dim(.hkv) == k_cache.dim(.hkv) and q.dim(.hd) == k_cache.dim(.hd) and q.dim(.hg) > 0, "TCL attention query and cache head dimensions must match", .{});
        stdx.debug.assert(parameters.block_table.dtype() == .i32 and parameters.seq_lens.dtype() == .i32 and parameters.query_start_len.dtype() == .i32, "TCL attention metadata must be I32", .{});
        stdx.debug.assert(parameters.block_table.dim(.b) == parameters.seq_lens.dim(.b) and parameters.query_start_len.dim(.b) == parameters.seq_lens.dim(.b) + 1, "TCL attention metadata batch dimensions must match", .{});
        stdx.debug.assert(parameters.seq_lens.dim(.b) > 0 and parameters.block_table.dim(.p) > 0 and k_cache.dim(.page) > 0 and k_cache.dim(.k_chunk) > 0, "TCL attention requires nonempty sequence and cache capacities", .{});
        stdx.debug.assert(k_cache.dim(.page) * k_cache.dim(.k_chunk) <= std.math.maxInt(i32) and q.dim(.b) <= std.math.maxInt(i32), "TCL attention indices must fit in I32", .{});
        const compiler = zml.Compiler.current();
        stdx.debug.assert(compiler.platform.target == .furiosa, "TCL attention requires Furiosa chips", .{});
        const attributes = compiler.platform.devices[0].pjrt_device.attributes(compiler.platform.pjrt_api) catch
            std.debug.panic("TCL attention could not verify the Furiosa device's PE range", .{});
        defer attributes.deinit();
        const first_pe = attributes.get("pe_start");
        const last_pe = attributes.get("pe_end");
        stdx.debug.assert(first_pe != null and first_pe.? == .int64 and first_pe.?.int64 == 0 and
            last_pe != null and last_pe.? == .int64 and last_pe.?.int64 == 7, "TCL attention requires a complete 8-PE RNGD chip", .{});
        if (opts.mask == .indices) return sparse_attn.attendSparse(parameters, q, k_cache, v_cache, opts);
        return attend(parameters, q, k_cache, v_cache, opts);
    }

    fn attend(parameters: Parameters, q: Tensor, k_cache: Tensor, v_cache: Tensor, opts: AttentionOptions) Tensor {
        if (q.dim(.b) == 0) return Tensor.zeroes(q.shape());
        const page = k_cache.dim(.k_chunk);
        // WORKAROUND (TCC 2026.5.0b0): no DPE tactic for 32-key attention, so pad to
        // at least 64 keys with invalid pages. Repro: repro_decode_32_keys_no_tactic.py.
        // Remove once 16- to 48-key decode compiles.
        const keys = @max(parameters.block_table.dim(.p), std.math.divCeil(i64, 64, page) catch unreachable) * page;
        // WORKAROUND (TCC 2026.5.0b0): TCC fails to allocate a 4080-key chunk (85
        // pages of 48), so chunks hold whole pages and a multiple of 64 keys. Repro:
        // repro_flash_allocator_block_group_panic.py. Remove once such chunks compile.
        const key_alignment = @divExact(page, @as(i64, @intCast(std.math.gcd(@as(u64, @intCast(page)), 64)))) * 64;
        const alignment = if (key_alignment <= chunk_keys) key_alignment else page;
        const decode = !parameters.options_.is_prefill and q.dim(.b) == parameters.seq_lens.dim(.b);
        const block = if (decode) 1 else prefillBlock(q.dim(.b), parameters.seq_lens.dim(.b));
        const block_count = if (decode) q.dim(.b) else prefillBlocks(q.dim(.b), parameters.seq_lens.dim(.b), block);
        const rows = block_count * block;
        // WORKAROUND (TCC 2026.5.0b0): attention over query groups of a size
        // other than a power of two fails ("Inconsistent tensor group
        // offsets"): pad the groups with zero queries, whose outputs are
        // dropped. Repro:
        // repro_flash_prefill_group6_inconsistent_offsets.py (zml/reproducer,
        // platform/furiosa). Remove once any group size compiles.
        const padded_groups: i64 = @intCast(
            std.math.ceilPowerOfTwo(u64, @intCast(q.dim(.hg))) catch unreachable,
        );
        const chunk = flashChunkKeys(
            keys,
            rows,
            q.dim(.hkv) * padded_groups,
            alignment,
            decode,
        );
        var cfg: Cfg = .{
            .tokens = q.dim(.b),
            .sequences = parameters.seq_lens.dim(.b),
            .b = block_count,
            .i = block,
            .a = (std.math.divCeil(i64, keys, chunk) catch unreachable) * chunk,
            .chunk = chunk,
            .hkv = q.dim(.hkv),
            .g = q.dim(.hg),
            .d = q.dim(.hd),
            .pages = k_cache.dim(.page),
            .pg = page,
            .scale = opts.scale orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(q.dim(.hd))))),
            .decode = decode,
            .use_sink = opts.sink != null,
            .is_causal = opts.mask.isCausal(),
            .window = @intCast(opts.mask.slidingWindow() orelse 0),
        };
        const plain_decode = decode and !cfg.use_sink and cfg.window == 0;
        // WORKAROUND (TCC 2026.5.0b0): an in-unit cache conversion and several tokens
        // over a non-power-of-two page count fail to compile, so straight decode reads
        // BF16 caches and pads the table. Repro: repro_sparse_propagation_transmute.py,
        // repro_metadata_page_count_cover_valid_range.py. Remove once both compile.
        const straight = decode and k_cache.dtype() == .bf16 and v_cache.dtype() == .bf16;
        const straight_keys = if (straight and cfg.tokens > 1) @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(@divExact(keys, page))) catch unreachable)) * page else keys;
        const plan = calibration_plan orelse defaultPlan(cfg, straight_keys, parameters.block_table.dim(.p), plain_decode and straight, straight, chunk);
        const sink = if (opts.sink) |s| s.convert(.f32).reshape(.{ .hkv = cfg.hkv, .hg = cfg.g }) else Tensor.zeroes(.init(.{ .hkv = cfg.hkv, .hg = cfg.g }, .f32));
        if (plan.head > 0 and plan.chunk > 0) {
            stdx.debug.assert(plain_decode and cfg.tokens == 1, "TCL hybrid attention takes one plain decode token", .{});
            return hybrid_decode.hybridDecodeAttention(parameters, q, k_cache, v_cache, cfg.scale, cfg.is_causal, plan).convert(q.dtype());
        }
        if (plan.chunk == 0 and straight) {
            return paged_decode.decodeAttention(parameters, q, k_cache, v_cache, sink, .{
                .t = cfg.tokens,
                .a = straight_keys,
                .group = plan.group,
                .hkv = cfg.hkv,
                .g = cfg.g,
                .d = cfg.d,
                .pages = cfg.pages,
                .pg = page,
                .scale = cfg.scale,
                .is_causal = cfg.is_causal,
                .window = cfg.window,
                .use_sink = cfg.use_sink,
            }).convert(q.dtype());
        }
        cfg.chunk = if (plan.chunk > 0) plan.chunk else keys;
        cfg.a = (std.math.divCeil(i64, keys, cfg.chunk) catch unreachable) * cfg.chunk;
        const table = parameters.block_table.pad(-1, .{ .p = Tensor.Pad{ .high = @divExact(cfg.a, page) - parameters.block_table.dim(.p) } });
        const extra = padded_groups - cfg.g;
        cfg.g = padded_groups;
        const queries = q.convert(.bf16).pad(0, .{ .hg = Tensor.Pad{ .high = extra } });
        const inputs: OneShot.Inputs = .{
            .q = queries,
            .pages = table,
            .seq_lens = parameters.seq_lens,
            .query_offsets = parameters.query_start_len,
            .k_cache = k_cache.convert(.bf16),
            .v_cache = v_cache.convert(.bf16),
            .sink = sink.pad(0, .{ .hg = Tensor.Pad{ .high = extra } }),
        };
        const outputs: OneShot.Outputs = .{ .out = queries.shape() };
        const out = if (cfg.a == cfg.chunk)
            OneShot.call(inputs, outputs, .{ .cfg = cfg }).out
        else
            Flash.call(inputs, outputs, .{ .cfg = cfg }).out;
        return out.slice(.hg, .{ .end = padded_groups - extra }).convert(q.dtype());
    }
};

fn defaultPlan(cfg: Cfg, keys: i64, columns: i64, plain_decode: bool, straight: bool, chunk: i64) Plan {
    // WORKAROUND (TCC 2026.5.0b0): the hybrid kernel's tail does not compile in
    // reasonable time for 2 or 4 KV heads wider than 128, which run flash instead.
    // Repro: repro_hybrid_decode_slow_compile.py. Remove once that tail compiles.
    if (plain_decode and cfg.tokens == 1 and columns > std.math.divCeil(i64, straight_decode_keys, cfg.pg) catch unreachable) {
        if (cfg.d <= 128 or cfg.hkv == 1 or cfg.hkv >= 8) return .{ .head = hybrid_decode.head_keys, .chunk = hybrid_decode.tail_chunk_keys, .group = 1 };
        return .{ .head = 0, .chunk = chunk, .group = cfg.b * cfg.i };
    }
    if (straight and cfg.window > 0) {
        const window_chunk = @max(window_chunk_keys, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(cfg.window)) catch unreachable)));
        const chunks: i64 = if (cfg.tokens < chunked_decode_tokens) window_flash_chunks else batch_window_flash_chunks;
        if (window_chunk <= chunk and @rem(window_chunk, cfg.pg) == 0 and keys >= chunks * window_chunk)
            return .{ .head = 0, .chunk = window_chunk, .group = cfg.tokens };
    }
    if (straight and keys <= decode_keys and (cfg.tokens < chunked_decode_tokens or keys <= straight_batch_decode_keys))
        return .{ .head = keys, .chunk = 0, .group = @divExact(cfg.tokens, paged_decode.decodeGroups(cfg.tokens, keys)) };
    if (chunk == keys) return .{ .head = keys, .chunk = 0, .group = cfg.tokens };
    return .{ .head = 0, .chunk = chunk, .group = cfg.b * cfg.i };
}

const window_chunk_keys = 1024;
const window_flash_chunks = 16;
const batch_window_flash_chunks = 4;

/// Widest block table the straight-line decode kernel takes for one token.
/// WORKAROUND (TCC 2026.5.0b0): several tokens do not use it, as TCC cannot
/// propagate gather bounds outside a loop over a token axis. Repro:
/// repro_sparse_propagation_loop.py. Remove once such kernels propagate.
const straight_decode_keys = 32768;

/// Keys a straight-line decode kernel attends to in one pass. WORKAROUND (TCC
/// 2026.5.0b0): TCC fails on the decode metadata for 131072 keys in pages of 16.
/// Repro: repro_metadata_einsum_by_ve_no_tactic.py. Remove once that compiles.
const decode_keys = 65536;

const chunked_decode_tokens = 16;
const straight_batch_decode_keys = 8192;

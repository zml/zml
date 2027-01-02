//! Furiosa RNGD paged attention in TCL: f32 softmax and accumulation, BF16 contractions.
//! `defaultPlan` picks fusible BF16 decode kernels, else one-shot attention or a device loop over key chunks.
//! `Repro:` files are in the reproducer repository, platform/furiosa.
const std = @import("std");

const stdx = @import("stdx");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;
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

const chunk_keys = 8192;
const flash_chunk_pairs = 512 * 2048;
const prefill_chunk_keys = 2048;

/// Align prefill query blocks so 8-PE sharding over `Hkv * B` stays balanced without
/// blindly rounding up to the next power of two (e.g. `hkv=8` keeps exact `B=5`, `hkv=4`
/// aligns `5 -> 6`, `hkv=1` aligns `5 -> 8`).
fn prefillBlocks(tokens: i64, sequences: i64, block: i64, hkv: i64) i64 {
    const blocks = @divTrunc(tokens + sequences * (block - 1), block);
    if (blocks <= 2 or hkv >= 8) return blocks;
    const target_align: i64 = if (hkv >= 2) 2 else 4;
    const ceil_pow2: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(blocks)) catch unreachable);
    return std.mem.alignForward(i64, blocks, @min(target_align, ceil_pow2));
}

fn prefillBlock(tokens: i64, sequences: i64, hkv: i64) i64 {
    const short = prefill_block / 2;
    return if (short * prefillBlocks(tokens, sequences, short, hkv) < prefill_block * prefillBlocks(tokens, sequences, prefill_block, hkv)) short else prefill_block;
}

/// Choose the key chunk size for `OneShot` / `Flash`.
/// Keeps exact `keys` when a single chunk fits (`OneShot`), and otherwise floors the chunk's page
/// count to a power of two so `Flash`'s `Cp` axis shards cleanly across 8 PEs without prime/odd
/// repartition blowups (and enables shift-based sliding-window chunk skipping).
fn flashChunkKeys(keys: i64, rows: i64, page: i64, decode: bool) i64 {
    // A flash chunk's query-key pairs are bounded: the largest chunks do not finish compiling.
    const max_keys = @min(@as(i64, if (decode) chunk_keys else prefill_chunk_keys), @divTrunc(flash_chunk_pairs, rows));
    const max_pages = @max(1, @divTrunc(max_keys, page));
    if (keys <= max_pages * page) return keys;
    const pow2_pages = @as(i64, 1) << std.math.log2_int(u64, @intCast(max_pages));
    return pow2_pages * page;
}

test "flashChunkKeys keeps OneShot exact and floors Flash chunk pages to power of two" {
    try std.testing.expectEqual(@as(i64, 1296), flashChunkKeys(1296, 384, 16, false));
    try std.testing.expectEqual(@as(i64, 1024), flashChunkKeys(2560, 768, 16, false));
    try std.testing.expectEqual(@as(i64, 1536), flashChunkKeys(4128, 128, 48, false));
    try std.testing.expectEqual(@as(i64, 8192), flashChunkKeys(32784, 16, 16, true));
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
        const keys = @max(parameters.block_table.dim(.p), std.math.divCeil(i64, 32, page) catch unreachable) * page;
        const decode = !parameters.options_.is_prefill and q.dim(.b) == parameters.seq_lens.dim(.b);
        const hkv = q.dim(.hkv);
        const block = if (decode) 1 else prefillBlock(q.dim(.b), parameters.seq_lens.dim(.b), hkv);
        const block_count = if (decode) q.dim(.b) else prefillBlocks(q.dim(.b), parameters.seq_lens.dim(.b), block, hkv);
        const rows = block_count * block;
        const chunk = flashChunkKeys(keys, rows, page, decode);
        const native_fp8 = k_cache.dtype() == v_cache.dtype() and
            (k_cache.dtype() == .f8e4m3fn or k_cache.dtype() == .f8e5m2) and
            @rem(page * hkv * q.dim(.hd), 32) == 0;
        const native_kv = (k_cache.dtype() == .bf16 and v_cache.dtype() == .bf16) or native_fp8;
        const kv_dtype: tcl.DType = if (native_fp8) tcl.from(k_cache.dtype()) else .bf16;
        var cfg: Cfg = .{
            .tokens = q.dim(.b),
            .sequences = parameters.seq_lens.dim(.b),
            .b = block_count,
            .i = block,
            .a = (std.math.divCeil(i64, keys, chunk) catch unreachable) * chunk,
            .chunk = chunk,
            .hkv = hkv,
            .g = q.dim(.hg),
            .d = q.dim(.hd),
            .pages = k_cache.dim(.page),
            .pg = page,
            .scale = opts.scale orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(q.dim(.hd))))),
            .decode = decode,
            .kv_dtype = kv_dtype,
            .use_sink = opts.sink != null,
            .is_causal = opts.mask.isCausal(),
            .window = @intCast(opts.mask.slidingWindow() orelse 0),
        };
        const plain_decode = decode and !cfg.use_sink and cfg.window == 0;
        const straight = decode and native_kv;
        const plan = calibration_plan orelse defaultPlan(cfg, keys, parameters.block_table.dim(.p), plain_decode and straight, straight, chunk);
        const sink = if (opts.sink) |s| s.convert(.f32).reshape(.{ .hkv = cfg.hkv, .hg = cfg.g }) else Tensor.zeroes(.init(.{ .hkv = cfg.hkv, .hg = cfg.g }, .f32));
        if (plan.head > 0 and plan.chunk > 0) {
            stdx.debug.assert(plain_decode and cfg.tokens == 1, "TCL hybrid attention takes one plain decode token", .{});
            return hybrid_decode.hybridDecodeAttention(parameters, q, k_cache, v_cache, cfg.scale, cfg.is_causal, plan).convert(q.dtype());
        }
        if (plan.chunk == 0 and straight) {
            return paged_decode.decodeAttention(parameters, q, k_cache, v_cache, sink, .{
                .t = cfg.tokens,
                .a = keys,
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
                .kv_dtype = kv_dtype,
            }).convert(q.dtype());
        }
        cfg.chunk = if (plan.chunk > 0) plan.chunk else keys;
        cfg.a = (std.math.divCeil(i64, keys, cfg.chunk) catch unreachable) * cfg.chunk;
        const table = parameters.block_table.pad(-1, .{ .p = Tensor.Pad{ .high = @divExact(cfg.a, page) - parameters.block_table.dim(.p) } });
        const queries = q.convert(.bf16);
        const inputs: OneShot.Inputs = .{
            .q = queries,
            .pages = table,
            .seq_lens = parameters.seq_lens,
            .query_offsets = parameters.query_start_len,
            .k_cache = if (native_fp8) k_cache else k_cache.convert(.bf16),
            .v_cache = if (native_fp8) v_cache else v_cache.convert(.bf16),
            .sink = sink,
        };
        const outputs: OneShot.Outputs = .{ .out = queries.shape() };
        const out = if (cfg.a == cfg.chunk)
            OneShot.call(inputs, outputs, .{ .cfg = cfg }).out
        else
            Flash.call(inputs, outputs, .{ .cfg = cfg }).out;
        return out.convert(q.dtype());
    }
};

fn defaultPlan(cfg: Cfg, keys: i64, columns: i64, plain_decode: bool, straight: bool, chunk: i64) Plan {
    if (plain_decode and cfg.tokens == 1 and columns > std.math.divCeil(i64, straight_decode_keys, cfg.pg) catch unreachable) {
        return .{ .head = hybrid_decode.head_keys, .chunk = hybrid_decode.tail_chunk_keys, .group = 1 };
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

/// Widest block table the straight-line decode kernel takes for one token before
/// switching to `HybridDecode`. Note: `B = 2..15` up to `decode_keys` already
/// uses straight-line `Decode` (`defaultPlan` below), whereas multi-token
/// `HybridDecode` / looped decode remains gated until `FuriosaCompiler`
/// `sparse_axis.zig` seeds and propagates gather bounds inside `.loop` bodies
/// (`repro_sparse_propagation_loop.py`).
const straight_decode_keys = 32768;

/// Keys a straight-line decode kernel attends to in one pass.
const decode_keys = 131072;

const chunked_decode_tokens = 16;
const straight_batch_decode_keys = 8192;

test "tcl paged attention emits native FP8 KV gathers with SRAM upcast and block_table gather" {
    inline for (.{ .{ tcl.DType.f8_e4, "!tcl.logical<f8E4M3FN" }, .{ tcl.DType.f8_e5, "!tcl.logical<f8E5M2" } }) |spec| {
        const kv_dtype = spec[0];
        const kv_tag = spec[1];

        const decode = try paged_decode.Decode.emit(std.testing.allocator, .{
            .t = 4,
            .a = 256,
            .group = 4,
            .hkv = 2,
            .g = 4,
            .d = 64,
            .pages = 32,
            .pg = 16,
            .scale = 0.125,
            .is_causal = true,
            .window = 0,
            .use_sink = false,
            .kv_dtype = kv_dtype,
        });
        defer std.testing.allocator.free(decode);
        try std.testing.expect(std.mem.indexOf(u8, decode, kv_tag) != null);
        try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, decode, "typecast_to = f32"));
        try std.testing.expect(std.mem.indexOf(u8, decode, "tcl.fusible") != null);

        const hybrid = try hybrid_decode.HybridDecode.emit(std.testing.allocator, .{
            .t = 1,
            .s = 1,
            .hp = 256,
            .nc = 2,
            .cp = 512,
            .pg = 16,
            .hkv = 2,
            .g = 4,
            .d = 64,
            .pages = 2048,
            .scale = 0.125,
            .is_causal = true,
            .kv_dtype = kv_dtype,
        });
        defer std.testing.allocator.free(hybrid);
        try std.testing.expect(std.mem.indexOf(u8, hybrid, kv_tag) != null);
        try std.testing.expectEqual(@as(usize, 4), std.mem.count(u8, hybrid, "typecast_to = f32"));

        const cfg: Cfg = .{
            .tokens = 8,
            .sequences = 2,
            .b = 2,
            .i = prefill_block,
            .a = 128,
            .chunk = 64,
            .hkv = 2,
            .g = 4,
            .d = 64,
            .pages = 32,
            .pg = 16,
            .scale = 0.125,
            .decode = false,
            .kv_dtype = kv_dtype,
        };
        const one_shot = try OneShot.emit(std.testing.allocator, cfg);
        defer std.testing.allocator.free(one_shot);
        const flash = try Flash.emit(std.testing.allocator, cfg);
        defer std.testing.allocator.free(flash);
        for ([_][]const u8{ one_shot, flash }) |ir| {
            try std.testing.expect(std.mem.indexOf(u8, ir, kv_tag) != null);
            try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, ir, "typecast_to = f32"));
        }
        // Aligned 32B block_table rows (`AP = 8`, `S = 2`, `B = 2`) gather directly from DRAM in OneShot.
        try std.testing.expectEqual(@as(usize, 5), std.mem.count(u8, one_shot, "\"tcl.graph.gather\""));
    }

    const meta = try paged_decode.DecodeMeta.emit(std.testing.allocator, .{
        .t = 4,
        .s = 4,
        .ap = 16,
        .pg = 16,
        .pages = 64,
        .is_causal = true,
        .window = 0,
    });
    defer std.testing.allocator.free(meta);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, meta, "\"tcl.graph.gather\""));

    // Windowed Flash emits a bounded dynamic loop (`openForBounded`) and native batched gather
    // for multi-row tables (unbatched 2D gather when `page_rows == 1`).
    const windowed_multi = try Flash.emit(std.testing.allocator, .{
        .tokens = 8,
        .sequences = 2,
        .b = 2,
        .i = prefill_block,
        .a = 128,
        .chunk = 64,
        .hkv = 2,
        .g = 4,
        .d = 64,
        .pages = 32,
        .pg = 16,
        .scale = 0.125,
        .decode = false,
        .window = 64,
    });
    defer std.testing.allocator.free(windowed_multi);
    try std.testing.expect(std.mem.indexOf(u8, windowed_multi, "bound = #tcl.symbol<\"C\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, windowed_multi, "operandSegmentSizes = array<i32: 1, 3>") != null);
    try std.testing.expect(std.mem.indexOf(u8, windowed_multi, "batch_axis = #tcl.symbol<\"S\">") != null);

    const windowed_single = try Flash.emit(std.testing.allocator, .{
        .tokens = 1,
        .sequences = 1,
        .b = 1,
        .i = 1,
        .a = 128,
        .chunk = 64,
        .hkv = 2,
        .g = 4,
        .d = 64,
        .pages = 32,
        .pg = 16,
        .scale = 0.125,
        .decode = true,
        .window = 64,
    });
    defer std.testing.allocator.free(windowed_single);
    try std.testing.expect(std.mem.indexOf(u8, windowed_single, "bound = #tcl.symbol<\"C\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, windowed_single, "batch_axis") == null);

    const meta_131k = try paged_decode.DecodeMeta.emit(std.testing.allocator, .{
        .t = 4,
        .s = 4,
        .ap = @divExact(decode_keys, 16),
        .pg = 16,
        .pages = 64,
        .is_causal = true,
        .window = 0,
    });
    defer std.testing.allocator.free(meta_131k);
    try std.testing.expect(std.mem.indexOf(u8, meta_131k, "AP = 8192") != null);

    const hybrid_meta_multi = try hybrid_decode.HybridMeta.emit(std.testing.allocator, .{
        .t = 4,
        .s = 2,
        .hp = 64,
        .nc = 2,
        .cp = 64,
        .pg = 16,
        .hkv = 2,
        .g = 4,
        .d = 64,
        .pages = 256,
        .scale = 0.125,
        .is_causal = true,
    });
    defer std.testing.allocator.free(hybrid_meta_multi);
    try std.testing.expect(std.mem.indexOf(u8, hybrid_meta_multi, "\"tcl.graph.slice\"") != null);
}

test "tcl paged attention FP8 KV cache runs on furiosa" {
    const platform = zml.testing.env();
    if (platform.target != .furiosa) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const correctness_test = @import("correctness_test.zig");

    const hkv: usize = 2;
    const g: usize = 4;
    const d: usize = 64;
    const page: usize = 16;
    const batch: usize = 4;
    const max_pages: usize = 16;
    const num_pages: usize = 32;

    inline for (.{ zml.DataType.f8e4m3fn, zml.DataType.f8e5m2 }) |kv_dtype| {
        const Fp8T = if (kv_dtype == .f8e4m3fn) zml.floats.Float8E4M3FN else zml.floats.Float8E5M2;
        var prng: std.Random.DefaultPrng = .init(19);
        const r = prng.random();
        const total_kv = num_pages * page * hkv * d;
        const kc_fp8 = try allocator.alloc(Fp8T, total_kv);
        defer allocator.free(kc_fp8);
        const vc_fp8 = try allocator.alloc(Fp8T, total_kv);
        defer allocator.free(vc_fp8);
        const kc_ref = try allocator.alloc(bf16, total_kv);
        defer allocator.free(kc_ref);
        const vc_ref = try allocator.alloc(bf16, total_kv);
        defer allocator.free(vc_ref);
        for (kc_fp8, kc_ref) |*fp8_v, *ref_v| {
            fp8_v.* = Fp8T.fromF32(r.floatNorm(f32) * 0.5);
            ref_v.* = bf16.fromF32(fp8_v.toF32());
        }
        for (vc_fp8, vc_ref) |*fp8_v, *ref_v| {
            fp8_v.* = Fp8T.fromF32(r.floatNorm(f32) * 0.5);
            ref_v.* = bf16.fromF32(fp8_v.toF32());
        }
        const k_t: Tensor = .init(.{ .page = num_pages, .k_chunk = page, .hkv = hkv, .hd = d }, kv_dtype);
        const v_t: Tensor = .init(k_t.shape(), kv_dtype);
        var bk = try zml.Buffer.fromBytes(io, platform, k_t.shape(), std.mem.sliceAsBytes(kc_fp8));
        defer bk.deinit();
        var bv = try zml.Buffer.fromBytes(io, platform, v_t.shape(), std.mem.sliceAsBytes(vc_fp8));
        defer bv.deinit();

        const cases = [_]struct { prefill: bool, seqs: [batch][2]i32 }{
            .{ .prefill = false, .seqs = .{ .{ 1, 250 }, .{ 1, 3 }, .{ 1, 64 }, .{ 1, 129 } } },
            .{ .prefill = true, .seqs = .{ .{ 37, 200 }, .{ 1, 77 }, .{ 20, 20 }, .{ 0, 0 } } },
        };
        for (cases) |case| {
            var tokens: i64 = 0;
            for (case.seqs) |s| tokens += s[0];
            const params: paged.Parameters = .init(.{ .batch_size = batch, .max_num_pages = max_pages, .max_seqlen_q = 128, .is_prefill = case.prefill });
            const q_t: Tensor = .init(.{ .b = tokens, .hkv = hkv, .hg = g, .hd = d }, .bf16);
            const Mod = struct {
                pub fn forward(p: paged.Parameters, q: Tensor, k: Tensor, v: Tensor, opts: AttentionOptions) Tensor {
                    return paged.pagedAttention(p, q, k, v, opts);
                }
            };
            const opts: AttentionOptions = .{ .mask = .{ .standard = .{ .causal = true } } };
            var exe = try zml.module.compile(allocator, io, Mod.forward, .{ params, q_t, k_t, v_t, opts }, platform, .{});
            defer exe.deinit();

            const q = try allocator.alloc(bf16, @intCast(tokens * hkv * g * d));
            defer allocator.free(q);
            for (q) |*v| v.* = .fromF32(r.floatNorm(f32));
            var table: [batch][max_pages]i32 = @splat(@splat(-1));
            var seq_lens: [batch]i32 = undefined;
            var starts: [batch + 1]i32 = undefined;
            starts[0] = 0;
            var next_page: i32 = 0;
            for (case.seqs, 0..) |s, seq| {
                seq_lens[seq] = s[1];
                starts[seq + 1] = starts[seq] + s[0];
                for (0..@intCast(std.math.divCeil(i32, s[1], page) catch unreachable)) |p| {
                    table[seq][p] = @mod(next_page * 7, @as(i32, num_pages));
                    next_page += 1;
                }
            }

            var bq = try zml.Buffer.fromBytes(io, platform, q_t.shape(), std.mem.sliceAsBytes(q));
            defer bq.deinit();
            var bp: zml.Bufferized(paged.Parameters) = .{
                .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(&table)),
                .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(&seq_lens)),
                .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(&starts)),
            };
            defer zml.Buffer.deinitAll(paged.Parameters, &bp);
            var opts_d: zml.Bufferized(AttentionOptions) = .{ .mask = .{ .standard = {} } };
            defer zml.Buffer.deinitAll(AttentionOptions, &opts_d);

            var result = try exe.eval(allocator, io, .{ bp, bq, bk, bv, opts_d });
            defer result.deinit();
            const host = try result.toSliceAlloc(allocator, io);
            defer host.free(allocator);
            const expected = try correctness_test.attention_test.reference(
                allocator,
                .initConst(q_t.shape(), std.mem.sliceAsBytes(q)),
                .initConst(k_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(kc_ref)),
                .initConst(v_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(vc_ref)),
                @as([*]const i32, @ptrCast(&table))[0 .. batch * max_pages],
                &seq_lens,
                &starts,
                .{},
            );
            defer expected.free(allocator);
            try correctness_test.attention_test.expectClose(expected, host);
        }
    }
}

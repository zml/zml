//! Furiosa RNGD paged attention in TCL: f32 softmax and accumulation, BF16 contractions.
//! `defaultPlan` picks fusible BF16 decode kernels, else one-shot attention or a device loop over key chunks.
//! `Repro:` files are in the reproducer repository, platform/furiosa.
const std = @import("std");

const builder = @import("dsl/tcl/builder");
const stdx = @import("stdx");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const tcl = zml.kernel.tcl;
const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;

/// WORKAROUND (TCC 2026.5.0b0): flash decode with 8192-key chunks fails to
/// lower, so decode chunks hold 4096 keys. Repro: repro_flash_decode_8k_chunks.py.
/// Remove once 8192-key chunks compile.
const chunk_keys = 4096;
const flash_chunk_pairs = 512 * 2048;
const prefill_chunk_keys = 2048;
const prefill_block = 32;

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
        if (opts.mask == .indices) return attendSparse(parameters, q, k_cache, v_cache, opts);
        return attend(parameters, q, k_cache, v_cache, opts);
    }

    fn attendSparse(parameters: Parameters, q: Tensor, k_cache: Tensor, v_cache: Tensor, opts: AttentionOptions) Tensor {
        const raw_indices = opts.mask.indices;
        stdx.debug.assert(raw_indices.rank() == 2 and raw_indices.dtype() == .i32, "TCL sparse attention indices must be a rank-2 I32 tensor, got {f}", .{raw_indices.shape()});
        stdx.debug.assert(raw_indices.shape().hasTags(.{ .b, .topk }), "TCL sparse attention indices require .b and .topk tags, got {f}", .{raw_indices.shape()});
        stdx.debug.assert(raw_indices.dim(.b) == q.dim(.b) and raw_indices.dim(.topk) > 0, "TCL sparse attention indices {f} must match queries {f} with positive topk", .{ raw_indices.shape(), q.shape() });
        if (q.dim(.b) == 0) return Tensor.zeroes(q.shape());
        const indices_2d = raw_indices.transpose(.{ .b, .topk });

        const tokens = q.dim(.b);
        const sequences = parameters.seq_lens.dim(.b);
        const hkv = q.dim(.hkv);
        const hg = q.dim(.hg);
        const hd = q.dim(.hd);
        const pg = k_cache.dim(.k_chunk);
        const raw_pages = k_cache.dim(.page);
        const raw_ap = parameters.block_table.dim(.p);
        const raw_k = indices_2d.dim(.topk);
        const scale: f32 = opts.scale orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(hd))));

        const groups: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(hg)) catch unreachable);
        const extra_g = groups - hg;
        // Gather rows of `[Nb, Hkv, D]/bf16` must be at least 32 bytes and 32-byte aligned.
        const d_pad = if (hkv * hd < 16 or @rem(hkv * hd, 16) != 0)
            std.mem.alignForward(i64, @max(hd, 16), 16)
        else
            hd;
        const extra_d = d_pad - hd;
        const extra_pages: i64 = if (raw_pages * pg < 2) 1 else 0;
        const pages = raw_pages + extra_pages;
        stdx.debug.assert(pages * pg <= std.math.maxInt(i32), "TCL sparse attention padded cache slots must fit in I32", .{});

        // 8-entry (32-byte) block_table rows with at least 2 blocks (`repro_gather_one_row_table.py`).
        const min_ap: i64 = if (sequences == 1) 16 else 8;
        const ap8 = @max(min_ap, std.mem.alignForward(i64, raw_ap, 8));
        const extra_ap = ap8 - raw_ap;

        const tg = sparseTokenGroup(tokens, hkv, groups, d_pad);
        const t_pad = std.mem.alignForward(i64, tokens, tg);
        const extra_t = t_pad - tokens;

        const key_plan = sparseKeyPlan(raw_k);
        const extra_k = key_plan.a - raw_k;

        var queries = q.convert(.bf16);
        if (extra_t > 0 or extra_g > 0 or extra_d > 0) {
            queries = queries.pad(0, .{
                .b = Tensor.Pad{ .high = extra_t },
                .hg = Tensor.Pad{ .high = extra_g },
                .hd = Tensor.Pad{ .high = extra_d },
            });
        }
        var table = parameters.block_table;
        if (extra_ap > 0) {
            table = table.pad(-1, .{ .p = Tensor.Pad{ .high = extra_ap } });
        }
        var indices = indices_2d;
        if (extra_t > 0 or extra_k > 0) {
            indices = indices.pad(-1, .{
                .b = Tensor.Pad{ .high = extra_t },
                .topk = Tensor.Pad{ .high = extra_k },
            });
        }
        var kc = k_cache.convert(.bf16);
        var vc = v_cache.convert(.bf16);
        if (extra_pages > 0 or extra_d > 0) {
            kc = kc.pad(0, .{
                .page = Tensor.Pad{ .high = extra_pages },
                .hd = Tensor.Pad{ .high = extra_d },
            });
            vc = vc.pad(0, .{
                .page = Tensor.Pad{ .high = extra_pages },
                .hd = Tensor.Pad{ .high = extra_d },
            });
        }
        var sink = if (opts.sink) |s|
            s.convert(.f32).reshape(.{ .hkv = hkv, .hg = hg })
        else
            Tensor.zeroes(.init(.{ .hkv = hkv, .hg = hg }, .f32));
        if (extra_g > 0) {
            sink = sink.pad(0, .{ .hg = Tensor.Pad{ .high = extra_g } });
        }

        const cfg: SparseCfg = .{
            .t = t_pad,
            .tg = tg,
            .s = sequences,
            .ap = ap8,
            .raw_ap = raw_ap,
            .a = key_plan.a,
            .nc = key_plan.nc,
            .ck = key_plan.ck,
            .kt = key_plan.kt,
            .hkv = hkv,
            .g = groups,
            .d = d_pad,
            .pages = pages,
            .valid_pages = raw_pages,
            .pg = pg,
            .scale = scale,
            .use_sink = opts.sink != null,
        };
        var out = Sparse.call(.{
            .q = queries,
            .pages = table,
            .seq_lens = parameters.seq_lens,
            .query_offsets = parameters.query_start_len,
            .indices = indices,
            .k_cache = kc,
            .v_cache = vc,
            .sink = sink,
        }, .{ .out = queries.shape() }, .{ .cfg = cfg }).out;

        if (extra_t > 0) out = out.slice(.b, .{ .end = tokens });
        if (extra_g > 0) out = out.slice(.hg, .{ .end = hg });
        if (extra_d > 0) out = out.slice(.hd, .{ .end = hd });
        return out.convert(q.dtype());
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
        // A flash chunk's query-key pairs are bounded: the largest chunks do not finish compiling.
        const chunk_limit = @max(1, @divTrunc(@min(@as(i64, if (decode) chunk_keys else prefill_chunk_keys), @divTrunc(flash_chunk_pairs, rows)), alignment)) * alignment;
        const chunk = @min(keys, chunk_limit);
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
            return hybridDecodeAttention(parameters, q, k_cache, v_cache, cfg.scale, cfg.is_causal, plan).convert(q.dtype());
        }
        if (plan.chunk == 0 and straight) {
            return decodeAttention(parameters, q, k_cache, v_cache, sink, .{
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
        // WORKAROUND (TCC 2026.5.0b0): attention over query groups of a size
        // other than a power of two fails ("Inconsistent tensor group
        // offsets"): pad the groups with zero queries, whose outputs are
        // dropped. Repro:
        // repro_flash_prefill_group6_inconsistent_offsets.py (zml/reproducer,
        // platform/furiosa). Remove once any group size compiles.
        const groups: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(cfg.g)) catch unreachable);
        const extra = groups - cfg.g;
        cfg.g = groups;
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
        return out.slice(.hg, .{ .end = groups - extra }).convert(q.dtype());
    }
};

fn defaultPlan(cfg: Cfg, keys: i64, columns: i64, plain_decode: bool, straight: bool, chunk: i64) Plan {
    // WORKAROUND (TCC 2026.5.0b0): the hybrid kernel's tail does not compile in
    // reasonable time for 2 or 4 KV heads wider than 128, which run flash instead.
    // Repro: repro_hybrid_decode_slow_compile.py. Remove once that tail compiles.
    if (plain_decode and cfg.tokens == 1 and columns > std.math.divCeil(i64, straight_decode_keys, cfg.pg) catch unreachable) {
        if (cfg.d <= 128 or cfg.hkv == 1 or cfg.hkv >= 8) return .{ .head = head_keys, .chunk = tail_chunk_keys, .group = 1 };
        return .{ .head = 0, .chunk = chunk, .group = cfg.b * cfg.i };
    }
    if (straight and cfg.window > 0) {
        const window_chunk = @max(window_chunk_keys, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(cfg.window)) catch unreachable)));
        const chunks: i64 = if (cfg.tokens < chunked_decode_tokens) window_flash_chunks else batch_window_flash_chunks;
        if (window_chunk <= chunk and @rem(window_chunk, cfg.pg) == 0 and keys >= chunks * window_chunk)
            return .{ .head = 0, .chunk = window_chunk, .group = cfg.tokens };
    }
    if (straight and keys <= decode_keys and (cfg.tokens < chunked_decode_tokens or keys <= straight_batch_decode_keys))
        return .{ .head = keys, .chunk = 0, .group = @divExact(cfg.tokens, decodeGroups(cfg.tokens, keys)) };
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

/// Decode contracts the gathered cache unmasked: the select gives unused entries (NaN included) zero
/// weight. WORKAROUND (TCC 2026.5.0b0): TCC panics ("slice out of bounds") on score contractions of more
/// tokens times keys than this. Repro: repro_gather_einsum_slice_panic.py. Remove once larger products compile.
const unmasked_decode_keys = 1 << 17;

const masked_decode_keys = 4096;

const DecodeCfg = struct {
    t: i64,
    a: i64,
    group: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    pg: i64,
    scale: f32,
    is_causal: bool,
    window: i64,
    use_sink: bool,
};

/// The token metadata depends only on parameters every layer shares, so one kernel computes it per forward pass.
fn decodeAttention(parameters: paged.Parameters, q: Tensor, k_cache: Tensor, v_cache: Tensor, sink: Tensor, cfg: DecodeCfg) Tensor {
    const columns = @divExact(cfg.a, cfg.pg);
    const table = parameters.block_table.pad(0, .{ .p = Tensor.Pad{ .high = columns - parameters.block_table.dim(.p) } });
    const meta = DecodeMeta.call(.{ .seq_lens = parameters.seq_lens, .query_offsets = parameters.query_start_len, .table = table }, .{
        .pages = zml.Shape.init(.{ .t = cfg.t, .p = columns }, .i32),
        .bounds = zml.Shape.init(.{ .t = cfg.t }, .i32),
        .mask = zml.Shape.init(.{ .t = cfg.t, .a = cfg.a }, .i32),
        .keyed = zml.Shape.init(.{ .t = cfg.t }, .f32),
    }, .{ .cfg = .{ .t = cfg.t, .s = parameters.seq_lens.dim(.b), .ap = columns, .pg = cfg.pg, .pages = cfg.pages, .is_causal = cfg.is_causal, .window = cfg.window } });
    return Decode.call(.{
        .q = q.convert(.bf16),
        .pages = meta.pages,
        .bounds = meta.bounds,
        .mask = meta.mask,
        .keyed = meta.keyed,
        .k_cache = k_cache.convert(.bf16),
        .v_cache = v_cache.convert(.bf16),
        .sink = sink,
    }, .{ .out = q.shape().withDtype(.bf16) }, .{ .cfg = cfg }).out;
}

const MetaCfg = struct { t: i64, s: i64, ap: i64, pg: i64, pages: i64, is_causal: bool, window: i64 };

/// WORKAROUND (TCC 2026.5.0b0): one-hot row selection and `attentionMask`'s clamp arithmetic, as TCC
/// fails on small integer gathers and the plugin's comparisons. Repro: repro_scalar_gather_no_axis_to_pad.py,
/// repro_row_broadcast_past_4096.py. Remove once both compile.
const DecodeMeta = tcl.Kernel(MetaCfg, .{
    .name = "paged_decode_metadata",
    .inputs = &.{ "seq_lens", "query_offsets", "table" },
    .outputs = &.{ "pages", "bounds", "mask", "keyed" },
    .run = struct {
        fn run(b: *tcl.Builder, cfg: MetaCfg) tcl.FinishError!void {
            const T = b.axis("T", cfg.t);
            const S = b.axis("S", cfg.s);
            const O = b.axis("O", cfg.s + 1);
            const AP = b.axis("AP", cfg.ap);
            const PG = b.axis("PG", cfg.pg);
            const A = b.axis("A", cfg.ap * cfg.pg);
            const t = try b.declareArgs(.{
                .seq_lens = .{ .dtype = .i32, .axes = &.{S} },
                .query_offsets = .{ .dtype = .i32, .axes = &.{O} },
                .table = .{ .dtype = .i32, .axes = &.{ S, AP } },
            });
            const ends = try selectMetadata(b, t.query_offsets, try selector(b, try b.arange(cfg.s + 1, .i32, &.{S}, .{ .start = 1 }), O, cfg.s + 1), O);
            const tokens = try b.arange(cfg.t, .i32, &.{T}, .{});
            const seq = try countBefore(b, ends, tokens, S);
            const own = try selector(b, seq, S, cfg.s);
            var op = b.tensorOperation(.{});
            const active = try op.commit(op.fetch(seq, .{}).muli(-1).addi(cfg.s).binary(.maxi, 0).binary(.mini, 1), .{});
            var visible = try selectMetadata(b, t.seq_lens, own, S);
            if (cfg.is_causal) {
                const end = try selectMetadata(b, ends, own, S);
                op = b.tensorOperation(.{});
                visible = try op.commit(op.fetch(visible, .{}).subi(op.fetch(end, .{})).addi(op.fetch(tokens, .{})).addi(1), .{});
            }
            op = b.tensorOperation(.{});
            const limit = try op.commit(op.fetch(visible, .{}).binary(.maxi, 0).binary(.mini, cfg.ap * cfg.pg).muli(op.fetch(active, .{})), .{});
            const entries = try selectMetadata(b, t.table, own, S);
            const pages = try validIndices(b, entries, cfg.pages);
            const firsts = try b.arange(cfg.ap * cfg.pg, .i32, &.{AP}, .{ .step = cfg.pg });
            op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
            const used = try op.commit(op.fetch(limit, .{}).subi(op.fetch(firsts, .{})).binary(.maxi, 0).binary(.mini, 1), .{});
            op = b.tensorOperation(.{});
            const bounds = try op.commit(op.fetch(used, .{}).reduce(&.{AP}, .addi), .{});
            op = b.tensorOperation(.{});
            const spread = try op.commit(op.fetch(try b.arange(cfg.ap, .i32, &.{AP}, .{}), .{}).binary(.mini, cfg.pages - 1), .{});
            op = b.tensorOperation(.{});
            const read = try op.commit(op.where(op.fetch(used, .{}), .ne, 0, op.fetch(pages.safe, .{}), op.fetch(spread, .{ .broadcast_to = &.{ T, AP } })), .{});
            op = b.tensorOperation(.{});
            const keyed = try op.commit(op.fetch(used, .{}).muli(op.fetch(pages.valid, .{})).reduce(&.{AP}, .maxi).toFloat(), .{});
            op = b.tensorOperation(.{});
            const valid = try op.commit(op.fetch(pages.valid, .{ .broadcast_to = &.{ T, AP, PG } }), .{});
            op = b.tensorOperation(.{});
            const position = try op.commit(op.fetch(try b.arange(cfg.ap * cfg.pg, .i32, &.{A}, .{}), .{ .broadcast_to = &.{ T, A } }), .{});
            op = b.tensorOperation(.{ .tactic = .elementwise });
            var mask = try op.commit(op.fetch(position, .{}).muli(-1).addi(op.fetch(limit, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(try b.reshape(valid, &.{ T, A }, .{}), .{})), .{});
            if (cfg.window > 0) {
                op = b.tensorOperation(.{ .tactic = .elementwise });
                mask = try op.commit(op.fetch(position, .{}).subi(op.fetch(limit, .{})).addi(cfg.window + 1).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
            }
            b.ret(&.{ read, bounds, mask, keyed });
        }
    }.run,
});

const Decode = tcl.Kernel(DecodeCfg, .{
    .name = "paged_decode_attention",
    .inputs = &.{ "q", "pages", "bounds", "mask", "keyed", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: DecodeCfg) tcl.FinishError!void {
            b.fuse();
            configure(b, .{ .tokens = cfg.t, .sequences = cfg.t, .b = cfg.t, .i = 1, .a = cfg.a, .chunk = cfg.a, .hkv = cfg.hkv, .g = cfg.g, .d = cfg.d, .pages = cfg.pages, .pg = cfg.pg, .scale = cfg.scale, .decode = true });
            const T = b.axis("T", cfg.t);
            const A = b.axis("A", cfg.a);
            const AP = b.axis("AP", @divExact(cfg.a, cfg.pg));
            const Hkv = b.axis("Hkv", cfg.hkv);
            const G = b.axis("G", cfg.g);
            const D = b.axis("D", cfg.d);
            const P = b.axis("P", cfg.pages);
            const PG = b.axis("PG", cfg.pg);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ T, Hkv, G, D } },
                .pages = .{ .dtype = .i32, .axes = &.{ T, AP } },
                .bounds = .{ .dtype = .i32, .axes = &.{T} },
                .mask = .{ .dtype = .i32, .axes = &.{ T, A } },
                .keyed = .{ .dtype = .f32, .axes = &.{T} },
                .k_cache = .{ .dtype = .bf16, .axes = &.{ P, PG, Hkv, D } },
                .v_cache = .{ .dtype = .bf16, .axes = &.{ P, PG, Hkv, D } },
                .sink = .{ .dtype = .f32, .axes = &.{ Hkv, G } },
            });
            const sink = if (cfg.use_sink) t.sink else null;
            const groups = @divExact(cfg.t, cfg.group);
            if (groups == 1) return b.ret(&.{try decodeTokens(b, cfg.scale, t.q, t.pages, t.bounds, t.mask, t.keyed, t.k_cache, t.v_cache, sink)});
            const NG = b.axis("NG", groups);
            const TG = b.axis("TG", @divExact(cfg.t, groups));
            var loop = b.openFor(groups, .{try b.scratchpad(.bf16, &.{ NG, TG, Hkv, G, D })});
            {
                const q = try b.indexRead(try b.reshape(t.q, &.{ NG, TG, Hkv, G, D }, .{}), loop.iv);
                const pages = try b.indexRead(try b.reshape(t.pages, &.{ NG, TG, AP }, .{}), loop.iv);
                const bounds = try b.indexRead(try b.reshape(t.bounds, &.{ NG, TG }, .{}), loop.iv);
                const mask = try b.indexRead(try b.reshape(t.mask, &.{ NG, TG, A }, .{}), loop.iv);
                const keyed = try b.indexRead(try b.reshape(t.keyed, &.{ NG, TG }, .{}), loop.iv);
                const out = try decodeTokens(b, cfg.scale, q, pages, bounds, mask, keyed, t.k_cache, t.v_cache, sink);
                try loop.yield(.{try b.indexWrite(loop.carried[0], loop.iv, out)});
            }
            b.ret(&.{try b.reshape(loop.results[0], &.{ T, Hkv, G, D }, .{})});
        }
    }.run,
});

const unmasked_group_tokens = 4;

/// Groups of at most `unmasked_group_tokens` tokens whose tokens times keys fit `unmasked_decode_keys`.
fn decodeGroups(tokens: i64, keys: i64) i64 {
    var groups: i64 = 1;
    while ((@divExact(tokens, groups) > unmasked_group_tokens or @divExact(tokens, groups) * keys > unmasked_decode_keys) and groups < tokens) {
        groups += 1;
        while (@rem(tokens, groups) != 0) groups += 1;
    }
    return groups;
}

/// `keyed` scales the softmax: zero for tokens without keys.
fn decodeTokens(b: *tcl.Builder, scale: f32, q: builder.Tensor, pages: builder.Tensor, bounds: builder.Tensor, mask: builder.Tensor, keyed: builder.Tensor, k_cache: builder.Tensor, v_cache: builder.Tensor, sink: ?builder.Tensor) tcl.FinishError!builder.Tensor {
    const T = q.axes[0];
    const Hkv = q.axes[1];
    const G = q.axes[2];
    const D = q.axes[3];
    const AP = pages.axes[1];
    const P = k_cache.axes[0];
    const PG = k_cache.axes[1];
    const keys: []const tcl.Axis = &.{ AP, PG };
    const key_mask = try b.reshape(mask, &.{ T, AP, PG }, .{});
    var k = try b.gather(k_cache, pages, P, &.{ T, AP, PG, Hkv, D }, .{ .valid_length = bounds });
    var v = try b.gather(v_cache, pages, P, &.{ T, AP, PG, Hkv, D }, .{ .valid_length = bounds });
    if (T.size == 1 and AP.size * PG.size <= masked_decode_keys) {
        k = try maskCacheValues(b, k, key_mask);
        v = try maskCacheValues(b, v, key_mask);
    }
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q, k, &.{ Hkv, G, T, AP, PG }).mulf(scale), .{});
    op = b.tensorOperation(.{});
    const s = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(key_mask, .{}), .ne, 0, s, score_min), .{});
    op = b.tensorOperation(.{});
    const p = if (sink) |logits| blk: {
        const maximum = try op.commit(op.fetch(masked, .{}).reduce(keys, .maxf).maxf(op.fetch(logits, .{ .broadcast_to = &.{ Hkv, G, T } })), .{});
        op = b.tensorOperation(.{});
        const e = try op.commit(op.fetch(masked, .{}).subf(op.fetch(maximum, .{})).exp(), .{});
        op = b.tensorOperation(.{});
        const sink_exp = try op.commit(op.fetch(maximum, .{}).mulf(-1).addf(op.fetch(logits, .{})).exp(), .{});
        op = b.tensorOperation(.{});
        const denominator = try op.commit(op.fetch(e, .{}).reduce(keys, .addf).addf(op.fetch(sink_exp, .{})), .{});
        op = b.tensorOperation(.{});
        break :blk try op.commit(op.fetch(e, .{}).divf(op.fetch(denominator, .{})).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
    } else blk: {
        const x = op.fetch(masked, .{});
        const e = x.subf(x.reduce(keys, .maxf)).exp();
        break :blk try op.commit(e.divf(e.reduce(keys, .addf)).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
    };
    op = b.tensorOperation(.{});
    return op.commit(op.contract(v, p, &.{ T, Hkv, G, D }), .{ .dtype = .bf16 });
}

const head_keys = 4096;
const tail_chunk_keys = 8192;

const HybridCfg = struct {
    t: i64,
    s: i64,
    /// Head pages, tail chunks and pages per tail chunk.
    hp: i64,
    nc: i64,
    cp: i64,
    pg: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    scale: f32,
    is_causal: bool,
};

fn hybridDecodeAttention(parameters: paged.Parameters, q: Tensor, k_cache: Tensor, v_cache: Tensor, scale: f32, is_causal: bool, plan: Plan) Tensor {
    const pg = k_cache.dim(.k_chunk);
    const t = q.dim(.b);
    const s = parameters.seq_lens.dim(.b);
    const hp = std.math.divCeil(i64, plan.head, pg) catch unreachable;
    const cp = std.math.divCeil(i64, plan.chunk, pg) catch unreachable;
    const nc = std.math.divCeil(i64, parameters.block_table.dim(.p) - hp, cp) catch unreachable;
    const cfg: HybridCfg = .{ .t = t, .s = s, .hp = hp, .nc = nc, .cp = cp, .pg = pg, .hkv = q.dim(.hkv), .g = q.dim(.hg), .d = q.dim(.hd), .pages = k_cache.dim(.page), .scale = scale, .is_causal = is_causal };
    const table = parameters.block_table.pad(-1, .{ .p = Tensor.Pad{ .high = hp + nc * cp - parameters.block_table.dim(.p) } });
    const meta = HybridMeta.call(.{ .seq_lens = parameters.seq_lens, .query_offsets = parameters.query_start_len, .table = table }, .{
        .hpages = zml.Shape.init(.{ .t = t, .p = hp }, .i32),
        .hmask = zml.Shape.init(.{ .t = t, .a = hp * pg }, .i32),
        .hbounds = zml.Shape.init(.{ .t = t }, .i32),
        .tpages = zml.Shape.init(.{ .c = nc, .t = t, .p = cp }, .i32),
        .tmask = zml.Shape.init(.{ .c = nc, .t = t, .a = cp * pg }, .i32),
        .tbounds = zml.Shape.init(.{ .c = nc, .t = t }, .i32),
        .limits = zml.Shape.init(.{ .t = t }, .i32),
        .keyed = zml.Shape.init(.{ .t = t }, .f32),
    }, .{ .cfg = cfg });
    return HybridDecode.call(.{
        .q = q.convert(.bf16),
        .hpages = meta.hpages,
        .hmask = meta.hmask,
        .hbounds = meta.hbounds,
        .tpages = meta.tpages,
        .tmask = meta.tmask,
        .tbounds = meta.tbounds,
        .limits = meta.limits,
        .keyed = meta.keyed,
        .k_cache = k_cache.convert(.bf16),
        .v_cache = v_cache.convert(.bf16),
    }, .{ .out = q.shape().withDtype(.bf16) }, .{ .cfg = cfg }).out;
}

/// Per token, once per forward pass. Tail chunks are chunk-major, only those holding keys of the
/// longest token; `limits` is the visible key count.
const HybridMeta = tcl.Kernel(HybridCfg, .{
    .name = "paged_hybrid_metadata",
    .inputs = &.{ "seq_lens", "query_offsets", "table" },
    .outputs = &.{ "hpages", "hmask", "hbounds", "tpages", "tmask", "tbounds", "limits", "keyed" },
    .run = struct {
        fn run(b: *tcl.Builder, cfg: HybridCfg) tcl.FinishError!void {
            const total = (cfg.hp + cfg.nc * cfg.cp) * cfg.pg;
            const T = b.axis("T", cfg.t);
            const S = b.axis("S", cfg.s);
            const O = b.axis("O", cfg.s + 1);
            const AP = b.axis("AP", cfg.hp + cfg.nc * cfg.cp);
            const HP = b.axis("HP", cfg.hp);
            const RP = b.axis("RP", cfg.nc * cfg.cp);
            const NC = b.axis("NC", cfg.nc);
            const CP = b.axis("CP", cfg.cp);
            const HA = b.axis("HA", cfg.hp * cfg.pg);
            const CK = b.axis("CK", cfg.cp * cfg.pg);
            const t = try b.declareArgs(.{
                .seq_lens = .{ .dtype = .i32, .axes = &.{S} },
                .query_offsets = .{ .dtype = .i32, .axes = &.{O} },
                .table = .{ .dtype = .i32, .axes = &.{ S, AP } },
            });
            const ends = try selectMetadata(b, t.query_offsets, try selector(b, try b.arange(cfg.s + 1, .i32, &.{S}, .{ .start = 1 }), O, cfg.s + 1), O);
            const tokens = try b.arange(cfg.t, .i32, &.{T}, .{});
            const seq = try countBefore(b, ends, tokens, S);
            const own = try selector(b, seq, S, cfg.s);
            var op = b.tensorOperation(.{});
            const active = try op.commit(op.fetch(seq, .{}).muli(-1).addi(cfg.s).binary(.maxi, 0).binary(.mini, 1), .{});
            var visible = try selectMetadata(b, t.seq_lens, own, S);
            if (cfg.is_causal) {
                const end = try selectMetadata(b, ends, own, S);
                op = b.tensorOperation(.{});
                visible = try op.commit(op.fetch(visible, .{}).subi(op.fetch(end, .{})).addi(op.fetch(tokens, .{})).addi(1), .{});
            }
            op = b.tensorOperation(.{});
            const limit = try op.commit(op.fetch(visible, .{}).binary(.maxi, 0).binary(.mini, total).muli(op.fetch(active, .{})), .{});

            // WORKAROUND (TCC 2026.5.0b0): a 3-D one-hot product computes garbage when the one-hot is read
            // first, so the selection is 2-D per chunk. Repro: repro_onehot_einsum_by_ve_wrong_values_run.py.
            // Remove once it is exact on RNGD.
            const rows1 = try b.reshape(try b.slice(t.table, AP, cfg.hp, &.{ S, RP }, .{}), &.{ S, NC, CP }, .{});
            op = b.tensorOperation(.{});
            const rows = try op.commit(op.fetch(rows1, .{}), .{ .axes = &.{ NC, S, CP } });
            // Trips never exceed nc: `limit` is at most the table's keys.
            const trips = try b.symExpr(.div, try b.symExpr(.add, try b.reduceMaxI32(limit), cfg.cp * cfg.pg - 1 - cfg.hp * cfg.pg), cfg.cp * cfg.pg);
            var loop = b.openFor(trips, .{ try b.scratchpad(.i32, &.{ NC, T, CP }), try b.scratchpad(.i32, &.{ NC, T, CK }), try b.scratchpad(.i32, &.{ NC, T }), try b.full(0, .i32, &.{T}) });
            {
                const reads, const masks, const counts, const seen = loop.carried;
                const first = try b.symExpr(.add, try b.symExpr(.mul, loop.iv, cfg.cp * cfg.pg), cfg.hp * cfg.pg);
                const chunk = try hybridColumns(b, cfg, own, try b.indexRead(rows, loop.iv), limit, first, CP, CK);
                op = b.tensorOperation(.{});
                const any = try op.commit(op.fetch(seen, .{}).binary(.maxi, op.fetch(chunk.any, .{})), .{});
                try loop.yield(.{
                    try b.indexWrite(reads, loop.iv, chunk.pages),
                    try b.indexWrite(masks, loop.iv, chunk.mask),
                    try b.indexWrite(counts, loop.iv, chunk.bounds),
                    any,
                });
            }
            const head = try hybridColumns(b, cfg, own, try b.slice(t.table, AP, 0, &.{ S, HP }, .{}), limit, 0, HP, HA);
            op = b.tensorOperation(.{});
            const keyed = try op.commit(op.fetch(head.any, .{}).binary(.maxi, op.fetch(loop.results[3], .{})).toFloat(), .{});
            b.ret(&.{ head.pages, head.mask, head.bounds, loop.results[0], loop.results[1], loop.results[2], limit, keyed });
        }
    }.run,
});

/// Columns start at key `first`; sparse gathers never read past a token's `bounds`.
fn hybridColumns(b: *tcl.Builder, cfg: HybridCfg, own: builder.Tensor, table: builder.Tensor, limit: builder.Tensor, first: anytype, cols: tcl.Axis, keys: tcl.Axis) tcl.FinishError!struct { pages: builder.Tensor, mask: builder.Tensor, bounds: builder.Tensor, any: builder.Tensor } {
    const T = own.axes[0];
    const S = own.axes[1];
    const PG = b.axis("PG", cfg.pg);
    const pages = try validIndices(b, try selectMetadata(b, table, own, S), cfg.pages);
    var op = b.tensorOperation(.{});
    const firsts = try op.commit(op.fetch(try b.arange(cols.size * cfg.pg, .i32, &.{cols}, .{ .step = cfg.pg }), .{}).addi(if (@TypeOf(first) == builder.Tensor) op.fetch(first, .{}) else first), .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const used = try op.commit(op.fetch(limit, .{}).subi(op.fetch(firsts, .{})).binary(.maxi, 0).binary(.mini, 1), .{});
    op = b.tensorOperation(.{});
    const bounds = try op.commit(op.fetch(used, .{}).reduce(&.{cols}, .addi), .{});
    op = b.tensorOperation(.{});
    const any = try op.commit(op.fetch(used, .{}).muli(op.fetch(pages.valid, .{})).reduce(&.{cols}, .maxi), .{});
    op = b.tensorOperation(.{});
    const key_ids = try op.commit(op.fetch(try b.arange(keys.size, .i32, &.{keys}, .{}), .{}).addi(if (@TypeOf(first) == builder.Tensor) op.fetch(first, .{}) else first), .{});
    const to: []const tcl.Axis = &.{ T, cols, PG };
    op = b.tensorOperation(.{});
    const position = try op.commit(op.fetch(try b.reshape(key_ids, &.{ cols, PG }, .{}), .{ .broadcast_to = to }), .{});
    op = b.tensorOperation(.{});
    const valid = try op.commit(op.fetch(pages.valid, .{ .broadcast_to = to }), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const mask = try op.commit(op.fetch(position, .{}).muli(-1).addi(op.fetch(limit, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(valid, .{})), .{});
    return .{ .pages = pages.safe, .mask = try b.reshape(mask, &.{ T, keys }, .{}), .bounds = bounds, .any = any };
}

const SoftmaxState = struct { max: builder.Tensor, sum: builder.Tensor, out: builder.Tensor };

const HybridDecode = tcl.Kernel(HybridCfg, .{
    .name = "paged_hybrid_decode_attention",
    .inputs = &.{ "q", "hpages", "hmask", "hbounds", "tpages", "tmask", "tbounds", "limits", "keyed", "k_cache", "v_cache" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: HybridCfg) tcl.FinishError!void {
            b.fuse();
            const a = hybridAxes(b, cfg);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
                .hpages = .{ .dtype = .i32, .axes = &.{ a.T, a.HP } },
                .hmask = .{ .dtype = .i32, .axes = &.{ a.T, a.HA } },
                .hbounds = .{ .dtype = .i32, .axes = &.{a.T} },
                .tpages = .{ .dtype = .i32, .axes = &.{ a.NC, a.T, a.CP } },
                .tmask = .{ .dtype = .i32, .axes = &.{ a.NC, a.T, a.CK } },
                .tbounds = .{ .dtype = .i32, .axes = &.{ a.NC, a.T } },
                .limits = .{ .dtype = .i32, .axes = &.{a.T} },
                .keyed = .{ .dtype = .f32, .axes = &.{a.T} },
                .k_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .v_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
            });
            const tail = try hybridTail(b, cfg, a, t.q, t.tpages, t.tmask, t.tbounds, t.limits, t.k_cache, t.v_cache);
            b.ret(&.{try hybridHead(b, cfg, a, t.q, t.hpages, t.hmask, t.hbounds, t.keyed, t.k_cache, t.v_cache, tail)});
        }
    }.run,
});

const HybridAxes = struct { T: tcl.Axis, HP: tcl.Axis, HA: tcl.Axis, NC: tcl.Axis, CP: tcl.Axis, CK: tcl.Axis, Hkv: tcl.Axis, G: tcl.Axis, D: tcl.Axis, P: tcl.Axis, PG: tcl.Axis };

fn hybridAxes(b: *tcl.Builder, cfg: HybridCfg) HybridAxes {
    return .{
        .T = b.axis("T", cfg.t),
        .HP = b.axis("HP", cfg.hp),
        .HA = b.axis("HA", cfg.hp * cfg.pg),
        .NC = b.axis("NC", cfg.nc),
        .CP = b.axis("CP", cfg.cp),
        .CK = b.axis("CK", cfg.cp * cfg.pg),
        .Hkv = b.axis("Hkv", cfg.hkv),
        .G = b.axis("G", cfg.g),
        .D = b.axis("D", cfg.d),
        .P = b.axis("P", cfg.pages),
        .PG = b.axis("PG", cfg.pg),
    };
}

fn hybridTail(b: *tcl.Builder, cfg: HybridCfg, a: HybridAxes, q: builder.Tensor, tpages: builder.Tensor, tmask: builder.Tensor, tbounds: builder.Tensor, limits: builder.Tensor, k_cache: builder.Tensor, v_cache: builder.Tensor) tcl.FinishError!SoftmaxState {
    const stats: []const tcl.Axis = &.{ a.Hkv, a.G, a.T };
    const trips = try b.symExpr(.div, try b.symExpr(.add, try b.reduceMaxI32(limits), cfg.cp * cfg.pg - 1 - cfg.hp * cfg.pg), cfg.cp * cfg.pg);
    var loop = b.openFor(trips, .{ try b.full(score_min, .f32, stats), try b.full(0, .f32, stats), try b.full(0, .f32, &.{ a.T, a.Hkv, a.G, a.D }) });
    {
        const max, const sum, const out = loop.carried;
        const mask = try b.reshape(try b.indexRead(tmask, loop.iv), &.{ a.T, a.CP, a.PG }, .{});
        const bounds = try b.indexRead(tbounds, loop.iv);
        const pages = try b.indexRead(tpages, loop.iv);
        const k = try b.gather(k_cache, pages, a.P, &.{ a.T, a.CP, a.PG, a.Hkv, a.D }, .{ .valid_length = bounds });
        const v = try b.gather(v_cache, pages, a.P, &.{ a.T, a.CP, a.PG, a.Hkv, a.D }, .{ .valid_length = bounds });
        const merged = try mergeSoftmax(b, .{ .max = max, .sum = sum, .out = out }, try chunkSoftmax(b, cfg, q, k, v, mask));
        try loop.yield(.{ merged.max, merged.sum, merged.out });
    }
    return .{ .max = loop.results[0], .sum = loop.results[1], .out = loop.results[2] };
}

fn hybridHead(b: *tcl.Builder, cfg: HybridCfg, a: HybridAxes, q: builder.Tensor, hpages: builder.Tensor, hmask: builder.Tensor, hbounds: builder.Tensor, keyed: builder.Tensor, k_cache: builder.Tensor, v_cache: builder.Tensor, tail: SoftmaxState) tcl.FinishError!builder.Tensor {
    const head_mask = try b.reshape(hmask, &.{ a.T, a.HP, a.PG }, .{});
    const head_k = try b.gather(k_cache, hpages, a.P, &.{ a.T, a.HP, a.PG, a.Hkv, a.D }, .{ .valid_length = hbounds });
    const head_v = try b.gather(v_cache, hpages, a.P, &.{ a.T, a.HP, a.PG, a.Hkv, a.D }, .{ .valid_length = hbounds });
    const keys: []const tcl.Axis = &.{ a.HP, a.PG };
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q, head_k, &.{ a.Hkv, a.G, a.T, a.HP, a.PG }).mulf(cfg.scale), .{});
    op = b.tensorOperation(.{});
    const sv = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(head_mask, .{}), .ne, 0, sv, score_min), .{});
    op = b.tensorOperation(.{});
    const max = try op.commit(op.fetch(masked, .{}).reduce(keys, .maxf).maxf(op.fetch(tail.max, .{})), .{});
    const alpha = try expDifference(b, tail.max, max);
    op = b.tensorOperation(.{});
    const carried = try op.commit(op.fetch(tail.sum, .{}).mulf(op.fetch(alpha, .{})), .{});
    op = b.tensorOperation(.{});
    const denominator = try op.commit(op.fetch(masked, .{}).subf(op.fetch(max, .{})).exp().reduce(keys, .addf).addf(op.fetch(carried, .{})), .{});
    op = b.tensorOperation(.{});
    const p = try op.commit(op.fetch(masked, .{}).subf(op.fetch(max, .{})).exp().divf(op.fetch(denominator, .{})).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
    op = b.tensorOperation(.{});
    const head = try op.commit(op.contract(head_v, p, &.{ a.T, a.Hkv, a.G, a.D }), .{});
    op = b.tensorOperation(.{});
    const factor = try op.commit(op.fetch(alpha, .{}).divf(op.fetch(denominator, .{})), .{});
    op = b.tensorOperation(.{});
    return op.commit(op.fetch(tail.out, .{}).mulf(op.fetch(factor, .{})).addf(op.fetch(head, .{})).mulf(op.fetch(keyed, .{})), .{ .dtype = .bf16 });
}

fn chunkSoftmax(b: *tcl.Builder, cfg: HybridCfg, q: builder.Tensor, k: builder.Tensor, v: builder.Tensor, mask: builder.Tensor) tcl.FinishError!SoftmaxState {
    const T = q.axes[0];
    const Hkv = q.axes[1];
    const G = q.axes[2];
    const D = q.axes[3];
    const keys = mask.axes[1..];
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q, k, &.{ Hkv, G, T, keys[0], keys[1] }).mulf(cfg.scale), .{});
    op = b.tensorOperation(.{});
    const sv = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(mask, .{}), .ne, 0, sv, score_min), .{});
    op = b.tensorOperation(.{});
    const max = try op.commit(op.fetch(masked, .{}).reduce(keys, .maxf), .{});
    const exps = try maskedExp(b, masked, max, mask);
    op = b.tensorOperation(.{});
    const sum = try op.commit(op.fetch(exps, .{}).reduce(keys, .addf), .{});
    op = b.tensorOperation(.{});
    const p = try op.commit(op.fetch(exps, .{}).mulf(1.0), .{ .dtype = .bf16 });
    op = b.tensorOperation(.{});
    const out = try op.commit(op.contract(v, p, &.{ T, Hkv, G, D }), .{});
    return .{ .max = max, .sum = sum, .out = out };
}

fn mergeSoftmax(b: *tcl.Builder, x: SoftmaxState, y: SoftmaxState) tcl.FinishError!SoftmaxState {
    var op = b.tensorOperation(.{ .tactic = .elementwise });
    const max = try op.commit(op.fetch(x.max, .{}).maxf(op.fetch(y.max, .{})), .{});
    const alpha = try expDifference(b, x.max, max);
    const beta = try expDifference(b, y.max, max);
    op = b.tensorOperation(.{});
    const xs = try op.commit(op.fetch(x.sum, .{}).mulf(op.fetch(alpha, .{})), .{});
    op = b.tensorOperation(.{});
    const sum = try op.commit(op.fetch(y.sum, .{}).mulf(op.fetch(beta, .{})).addf(op.fetch(xs, .{})), .{});
    op = b.tensorOperation(.{});
    const xo = try op.commit(op.fetch(x.out, .{}).mulf(op.fetch(alpha, .{})), .{});
    op = b.tensorOperation(.{});
    const out = try op.commit(op.fetch(y.out, .{}).mulf(op.fetch(beta, .{})).addf(op.fetch(xo, .{})), .{});
    return .{ .max = max, .sum = sum, .out = out };
}

const Cfg = struct {
    tokens: i64,
    sequences: i64,
    /// Query blocks and query rows per block.
    b: i64,
    i: i64,
    /// Keys per block (padded to whole chunks) and keys per chunk.
    a: i64,
    chunk: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    pg: i64,
    scale: f32,
    decode: bool,
    use_sink: bool = false,
    is_causal: bool = true,
    window: i32 = -1,
};

/// Prefill bounds the tactic shapes searched (fewer for narrow heads): the compute-bound hint compiles too slowly.
fn configure(b: *tcl.Builder, cfg: Cfg) void {
    const shapes: i64 = if (cfg.hkv * cfg.g * cfg.d >= 1024) 16 else 8;
    if (cfg.decode) b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .instruction_mem_budget = 0xB0000,
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tensor_unit_bridge_threshold_in_page = 12,
        .allow_external_operators = false,
        .enable_tactic_pruning = false,
        .scheduler_beam_search = true,
        .allow_reduce_by_ve_cluster_chip_reduce = false,
        .allow_reduce_by_ve_cluster_chip_reduce_base_population = false,
        .propagate_sparse_axis_from_op = "Gather",
        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
        .num_transaction_simulation_per_pe = 1024,
        .dma_preference = 0.8,
    }) else b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .instruction_mem_budget = 0xB0000,
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tensor_unit_bridge_threshold_in_page = 12,
        .allow_external_operators = false,
        .scheduler_beam_search = true,
        .allow_reduce_by_ve_cluster_chip_reduce = false,
        .allow_reduce_by_ve_cluster_chip_reduce_base_population = false,
        .tactic_hint = .{ .DefaultWithMaxNumUniqueShapes = shapes },
        .dma_preference = 1.2,
    });
}

const Axes = struct {
    T: tcl.Axis,
    S: tcl.Axis,
    O: tcl.Axis,
    AP: tcl.Axis,
    B: tcl.Axis,
    I: tcl.Axis,
    Hkv: tcl.Axis,
    G: tcl.Axis,
    D: tcl.Axis,
    P: tcl.Axis,
    PG: tcl.Axis,

    fn init(b: *tcl.Builder, cfg: Cfg) Axes {
        return .{
            .T = b.axis("T", cfg.tokens),
            .S = b.axis("S", cfg.sequences),
            .O = b.axis("O", cfg.sequences + 1),
            .AP = b.axis("AP", @divExact(cfg.a, cfg.pg)),
            .B = b.axis("B", cfg.b),
            .I = b.axis("I", cfg.i),
            .Hkv = b.axis("Hkv", cfg.hkv),
            .G = b.axis("G", cfg.g),
            .D = b.axis("D", cfg.d),
            .P = b.axis("P", cfg.pages),
            .PG = b.axis("PG", cfg.pg),
        };
    }
};

const NativeInputs = struct {
    q: builder.Tensor,
    pages: builder.Tensor,
    seq_lens: builder.Tensor,
    query_offsets: builder.Tensor,
    k_cache: builder.Tensor,
    v_cache: builder.Tensor,
    sink: builder.Tensor,
};

fn declareInputs(b: *tcl.Builder, a: Axes) tcl.FinishError!NativeInputs {
    const t = try b.declareArgs(.{
        .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
        .pages = .{ .dtype = .i32, .axes = &.{ a.S, a.AP } },
        .seq_lens = .{ .dtype = .i32, .axes = &.{a.S} },
        .query_offsets = .{ .dtype = .i32, .axes = &.{a.O} },
        .k_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
        .v_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
        .sink = .{ .dtype = .f32, .axes = &.{ a.Hkv, a.G } },
    });
    return .{ .q = t.q, .pages = t.pages, .seq_lens = t.seq_lens, .query_offsets = t.query_offsets, .k_cache = t.k_cache, .v_cache = t.v_cache, .sink = t.sink };
}

const Prepared = struct {
    q: builder.Tensor,
    /// Page table rows: one per block for decode, one per sequence for prefill (blocks select theirs with `pick`).
    pages: builder.Tensor,
    pick: ?builder.Tensor,
    qpos: builder.Tensor,
    kvlen: builder.Tensor,
    row: builder.Tensor,
    active: builder.Tensor,
    /// Per page row: the first query position and the keys.
    first: builder.Tensor,
    keys: builder.Tensor,

    /// WORKAROUND (TCC 2026.5.0b0): TCC has no tactic for selecting whole rows of 8192 pages, so flash
    /// attention selects per chunk. Repro: repro_metadata_einsum_by_ve_no_tactic.py. Remove once such
    /// products compile.
    fn blockPages(self: Prepared, b: *tcl.Builder, a: Axes, pages: builder.Tensor) tcl.FinishError!builder.Tensor {
        const pick = self.pick orelse return pages;
        return selectMetadata(b, pages, pick, a.S);
    }
};

fn countBefore(b: *tcl.Builder, ends: builder.Tensor, positions: builder.Tensor, axis: tcl.Axis) tcl.FinishError!builder.Tensor {
    var op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const distance = try op.commit(op.fetch(ends, .{}).subi(op.fetch(positions, .{})), .{});
    op = b.tensorOperation(.{});
    const passed = try op.commit(op.where(distance, .le, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    return op.commit(op.fetch(passed, .{}).reduce(&.{axis}, .addi), .{});
}

fn selector(b: *tcl.Builder, indices: builder.Tensor, axis: tcl.Axis, count: i64) tcl.FinishError!builder.Tensor {
    const source = try b.arange(count, .i32, &.{axis}, .{});
    var op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const distance = try op.commit(op.fetch(indices, .{}).subi(op.fetch(source, .{})), .{});
    op = b.tensorOperation(.{});
    return op.commit(op.where(distance, .eq, 0, 1, 0), .{});
}

// Keep metadata exact in I32. WORKAROUND (TCC 2026.5.0b0): no native tactics for
// scalar gathers or four-byte-offset slices. Repro: repro_scalar_gather_no_axis_to_pad.py,
// repro_i32_slice_odd_offset.py. Remove once both compile.
fn selectMetadata(b: *tcl.Builder, values: builder.Tensor, selected: builder.Tensor, axis: tcl.Axis) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = if (values.axes.len > 1) .einsum_by_ve else .reduce_by_ve });
    return op.commit(op.fetch(selected, .{}).muli(op.fetch(values, .{})).reduce(&.{axis}, .addi), .{});
}

/// Reads adjacent I32 offsets inside the native unit: a separate `offsets[1:]` argument would
/// need alignment staging at every invocation.
fn prepareQueries(b: *tcl.Builder, cfg: Cfg, a: Axes, t: NativeInputs) tcl.FinishError!Prepared {
    const start_indices = try b.arange(cfg.sequences, .i32, &.{a.S}, .{});
    const end_indices = try b.arange(cfg.sequences + 1, .i32, &.{a.S}, .{ .start = 1 });
    const starts = try selectMetadata(b, t.query_offsets, try selector(b, start_indices, a.O, cfg.sequences + 1), a.O);
    const ends = try selectMetadata(b, t.query_offsets, try selector(b, end_indices, a.O, cfg.sequences + 1), a.O);
    var op = b.tensorOperation(.{});
    const qlen = try op.commit(op.fetch(ends, .{}).subi(op.fetch(starts, .{})), .{});
    const tokens = try b.arange(cfg.tokens, .i32, &.{a.T}, .{});
    const seq_of_token = try countBefore(b, ends, tokens, a.S);
    // Padding tokens follow all sequence ends; this vector avoids a symbolic scalar reduction in a vector operation.
    op = b.tensorOperation(.{});
    const token_tail = try op.commit(op.fetch(seq_of_token, .{}).subi(cfg.sequences), .{});
    op = b.tensorOperation(.{});
    const active = try op.commit(op.where(token_tail, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const token_seq = try op.commit(op.fetch(seq_of_token, .{}).binary(.mini, cfg.sequences - 1), .{});
    if (cfg.decode) {
        op = b.tensorOperation(.{});
        const live = try op.commit(op.where(qlen, .gt, 0, 1, 0), .{});
        op = b.tensorOperation(.{});
        const lengths = try op.commit(op.fetch(t.seq_lens, .{}).muli(op.fetch(live, .{})), .{});
        op = b.tensorOperation(.{});
        const qpos = try op.commit(op.fetch(lengths, .{}).subi(1), .{});
        op = b.tensorOperation(.{});
        const safe_start = try op.commit(op.fetch(starts, .{}).binary(.mini, cfg.tokens - 1), .{});
        const q = if (cfg.tokens == 1) t.q else try b.gather(t.q, safe_start, a.T, &.{ a.S, a.Hkv, a.G, a.D }, .{});
        return .{
            .q = try b.reshape(q, &.{ a.B, a.I, a.Hkv, a.G, a.D }, .{}),
            .pages = try b.reshape(t.pages, &.{ a.B, a.AP }, .{}),
            .pick = null,
            .qpos = try b.reshape(qpos, &.{ a.B, a.I }, .{}),
            .kvlen = try b.reshape(lengths, &.{a.B}, .{}),
            .row = token_seq,
            .active = active,
            .first = try b.reshape(qpos, &.{a.B}, .{}),
            .keys = try b.reshape(lengths, &.{a.B}, .{}),
        };
    }

    const shift = std.math.log2_int(u64, @intCast(cfg.i));
    op = b.tensorOperation(.{});
    const blocks = try op.commit(op.fetch(qlen, .{}).addi(cfg.i - 1).binary(.shr_arith, shift), .{});
    op = b.tensorOperation(.{});
    const block_end = try op.commit(op.fetch(blocks, .{}).cumsum(&.{a.S}), .{});
    op = b.tensorOperation(.{});
    const block_start = try op.commit(op.fetch(block_end, .{}).subi(op.fetch(blocks, .{})), .{});
    const block_ids = try b.arange(cfg.b, .i32, &.{a.B}, .{});
    const seq_of_block = try countBefore(b, block_end, block_ids, a.S);
    op = b.tensorOperation(.{});
    const beyond = try op.commit(op.fetch(seq_of_block, .{}).subi(cfg.sequences), .{});
    op = b.tensorOperation(.{});
    const live_block = try op.commit(op.where(beyond, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const seq = try op.commit(op.fetch(seq_of_block, .{}).binary(.mini, cfg.sequences - 1), .{});
    const pick = try selector(b, seq, a.S, cfg.sequences);
    const block_begin = try selectMetadata(b, block_start, pick, a.S);
    const begin = try selectMetadata(b, starts, pick, a.S);
    const query_length = try selectMetadata(b, qlen, pick, a.S);
    const key_length = try selectMetadata(b, t.seq_lens, pick, a.S);
    const local_rows = try b.arange(cfg.i, .i32, &.{a.I}, .{});
    op = b.tensorOperation(.{});
    const first_row = try op.commit(op.fetch(block_ids, .{}).subi(op.fetch(block_begin, .{})).muli(cfg.i), .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const qi = try op.commit(op.fetch(first_row, .{}).addi(op.fetch(local_rows, .{})), .{});
    op = b.tensorOperation(.{});
    const remaining = try op.commit(op.fetch(qi, .{}).subi(op.fetch(query_length, .{})), .{});
    op = b.tensorOperation(.{});
    const inside = try op.commit(op.where(remaining, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const live = try op.commit(op.fetch(inside, .{}).muli(op.fetch(live_block, .{})), .{});
    op = b.tensorOperation(.{});
    const qidx = try op.commit(op.fetch(qi, .{}).addi(op.fetch(begin, .{})).muli(op.fetch(live, .{})), .{});
    const q = try b.gather(t.q, qidx, a.T, &.{ a.B, a.I, a.Hkv, a.G, a.D }, .{});
    op = b.tensorOperation(.{});
    const pos = try op.commit(op.fetch(qi, .{}).addi(op.fetch(key_length, .{})).subi(op.fetch(query_length, .{})), .{});
    op = b.tensorOperation(.{});
    const qpos = try op.commit(op.where(live, .ne, 0, op.fetch(pos, .{}), -1), .{});
    op = b.tensorOperation(.{});
    const kvlen = try op.commit(op.fetch(key_length, .{}).muli(op.fetch(live_block, .{})), .{});

    const token_pick = try selector(b, token_seq, a.S, cfg.sequences);
    const token_begin = try selectMetadata(b, starts, token_pick, a.S);
    const token_block = try selectMetadata(b, block_start, token_pick, a.S);
    op = b.tensorOperation(.{});
    const row = try op.commit(op.fetch(token_block, .{}).muli(cfg.i).addi(op.fetch(tokens, .{})).subi(op.fetch(token_begin, .{})).binary(.maxi, 0).binary(.mini, cfg.b * cfg.i - 1), .{});
    op = b.tensorOperation(.{});
    const first = try op.commit(op.fetch(t.seq_lens, .{}).subi(op.fetch(qlen, .{})), .{});
    return .{ .q = q, .pages = t.pages, .pick = pick, .qpos = qpos, .kvlen = kvlen, .row = row, .active = active, .first = first, .keys = t.seq_lens };
}

fn restoreQueries(b: *tcl.Builder, cfg: Cfg, a: Axes, prepared: Prepared, output: builder.Tensor) tcl.FinishError!builder.Tensor {
    if (cfg.decode and cfg.tokens == 1) return b.reshape(output, &.{ a.T, a.Hkv, a.G, a.D }, .{});
    const R = b.axis("R", cfg.b * cfg.i);
    const rows = try b.reshape(output, &.{ R, a.Hkv, a.G, a.D }, .{});
    const ordered = try b.gather(rows, prepared.row, R, &.{ a.T, a.Hkv, a.G, a.D }, .{});
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    // Establish the full data layout before broadcasting the I32 row mask.
    const values = op.fetch(ordered, .{});
    return op.commit(op.where(op.fetch(prepared.active, .{ .broadcast_to = ordered.axes }), .ne, 0, values, 0.0), .{ .dtype = .bf16 });
}

const score_min = -std.math.floatMax(f32);

fn validIndices(b: *tcl.Builder, indices: builder.Tensor, count: i64) tcl.FinishError!struct { safe: builder.Tensor, valid: builder.Tensor } {
    var op = b.tensorOperation(.{});
    const safe = try op.commit(op.fetch(indices, .{}).binary(.maxi, 0).binary(.mini, count - 1), .{});
    op = b.tensorOperation(.{});
    const nonnegative = try op.commit(op.fetch(indices, .{}).addi(1).binary(.maxi, 0).binary(.mini, 1), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const valid = try op.commit(op.fetch(indices, .{}).muli(-1).addi(count).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(nonnegative, .{})), .{});
    return .{ .safe = safe, .valid = valid };
}

/// Validity is per sequence, not per query, so K/V are not replicated per row of a prefill block.
fn cacheMask(b: *tcl.Builder, valid_pages: builder.Tensor, kvlen: builder.Tensor, position: builder.Tensor) tcl.FinishError!builder.Tensor {
    var op = b.tensorOperation(.{});
    const pos = try op.commit(op.fetch(position, .{ .broadcast_to = valid_pages.axes }), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    return op.commit(op.fetch(pos, .{}).muli(-1).addi(op.fetch(kvlen, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(valid_pages, .{})), .{});
}

/// A select, not a multiply by zero: NaN/Inf in unwritten slots must not reach the contraction.
fn maskCacheValues(b: *tcl.Builder, values: builder.Tensor, valid: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    const data = op.fetch(values, .{});
    return op.commit(op.where(op.fetch(valid, .{ .broadcast_to = values.axes }), .ne, 0, data, 0.0), .{ .dtype = .bf16 });
}

fn attentionMask(b: *tcl.Builder, cfg: Cfg, qpos: builder.Tensor, kvlen: builder.Tensor, position: builder.Tensor, valid_keys: builder.Tensor) tcl.FinishError!builder.Tensor {
    const axes = &.{ qpos.axes[0], qpos.axes[1], position.axes[position.axes.len - 1] };
    const read: builder.TensorOperation.FetchOptions = .{ .broadcast_to = axes };
    // Elementwise operations require their first read to cover the output
    // axes, and each VE instruction must consume the current accumulator.
    var op = b.tensorOperation(.{});
    const pos = try op.commit(op.fetch(position, read), .{});
    op = b.tensorOperation(.{});
    const query = try op.commit(op.fetch(qpos, read), .{});
    op = b.tensorOperation(.{});
    var mask = try op.commit(op.fetch(valid_keys, read), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    mask = try op.commit(op.fetch(pos, .{}).muli(-1).addi(op.fetch(kvlen, .{})).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    mask = try op.commit(op.fetch(query, .{}).addi(1).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    if (cfg.is_causal) {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        mask = try op.commit(op.fetch(query, .{}).subi(op.fetch(pos, .{})).addi(1).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    }
    if (cfg.window > 0) {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        mask = try op.commit(op.fetch(pos, .{}).subi(op.fetch(query, .{})).addi(cfg.window).binary(.maxi, 0).binary(.mini, 1).muli(op.fetch(mask, .{})), .{});
    }
    return mask;
}

fn maskedScores(b: *tcl.Builder, a: Axes, cfg: Cfg, q: builder.Tensor, k: builder.Tensor, mask: builder.Tensor, keys: tcl.Axis) tcl.FinishError!builder.Tensor {
    const scores_axes = &.{ a.Hkv, a.G, a.B, a.I, keys };
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q, k, scores_axes).mulf(cfg.scale), .{});
    op = b.tensorOperation(.{});
    const s = op.fetch(scores, .{});
    return op.commit(op.where(op.fetch(mask, .{}), .ne, 0, s, score_min), .{});
}

fn maskedExp(b: *tcl.Builder, scores: builder.Tensor, maximum: builder.Tensor, mask: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{});
    const e = op.fetch(scores, .{}).subf(op.fetch(maximum, .{})).exp();
    // A sentinel minus itself gives exp(0), so masking only the logits fails for empty rows and fully masked chunks.
    return op.commit(op.where(op.fetch(mask, .{}), .ne, 0, e, 0.0), .{});
}

fn expDifference(b: *tcl.Builder, x: builder.Tensor, maximum: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{ .tactic = .elementwise });
    const m = op.fetch(maximum, .{});
    return op.commit(op.fetch(x, .{}).subf(m).exp(), .{});
}

fn safeDenominator(b: *tcl.Builder, sum: builder.Tensor) tcl.FinishError!builder.Tensor {
    const op = b.tensorOperation(.{});
    const s = op.fetch(sum, .{});
    return op.commit(op.where(s, .gt, 0, s, 1.0), .{});
}

const OneShot = tcl.Kernel(Cfg, .{
    .name = "attention",
    .inputs = &.{ "q", "pages", "seq_lens", "query_offsets", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: Cfg) tcl.FinishError!void {
            configure(b, cfg);
            const a: Axes = .init(b, cfg);
            const A = b.axis("A", cfg.a);
            const Nb = b.axis("Nb", cfg.pages * cfg.pg);
            const t = try declareInputs(b, a);
            const prepared = try prepareQueries(b, cfg, a, t);
            const kc = try b.reshape(t.k_cache, &.{ Nb, a.Hkv, a.D }, .{});
            const vc = try b.reshape(t.v_cache, &.{ Nb, a.Hkv, a.D }, .{});
            const page_indices = try validIndices(b, try prepared.blockPages(b, a, prepared.pages), cfg.pages);
            const within_page = try b.arange(cfg.pg, .i32, &.{a.PG}, .{});
            var slot_op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
            const flat_slots = try slot_op.commit(slot_op.fetch(page_indices.safe, .{}).muli(cfg.pg).addi(slot_op.fetch(within_page, .{})), .{});
            const expanded_slots = try b.reshape(flat_slots, &.{ a.B, A }, .{});
            slot_op = b.tensorOperation(.{});
            const valid = try slot_op.commit(slot_op.fetch(page_indices.valid, .{ .broadcast_to = &.{ a.B, a.AP, a.PG } }), .{});
            const valid_keys = try b.reshape(valid, &.{ a.B, A }, .{});
            slot_op = b.tensorOperation(.{});
            const slots = try slot_op.commit(slot_op.where(valid_keys, .ne, 0, slot_op.fetch(expanded_slots, .{}), 0), .{});
            const valid_length = if (cfg.decode) prepared.kvlen else null;
            const position = try b.arange(cfg.a, .i32, &.{A}, .{});
            const valid_cache = try cacheMask(b, valid_keys, prepared.kvlen, position);
            const k = try maskCacheValues(b, try b.gather(kc, slots, Nb, &.{ a.B, A, a.Hkv, a.D }, .{ .valid_length = valid_length }), valid_cache);
            const v = try maskCacheValues(b, try b.gather(vc, slots, Nb, &.{ a.B, A, a.Hkv, a.D }, .{ .valid_length = valid_length }), valid_cache);
            const mask = try attentionMask(b, cfg, prepared.qpos, prepared.kvlen, position, valid_keys);
            const masked = try maskedScores(b, a, cfg, prepared.q, k, mask, A);
            var op = b.tensorOperation(.{});
            const p = if (cfg.decode) compact: {
                const exp_sink = if (cfg.use_sink) sink: {
                    const maximum = try op.commit(op.fetch(masked, .{}).reduce(&.{A}, .maxf).maxf(op.fetch(t.sink, .{})), .{});
                    break :sink try expDifference(b, t.sink, maximum);
                } else null;
                op = b.tensorOperation(.{});
                const scores = op.fetch(masked, .{});
                var maximum = scores.reduce(&.{A}, .maxf);
                if (cfg.use_sink) maximum = maximum.maxf(op.fetch(t.sink, .{}));
                const e = scores.subf(maximum).exp();
                var sum = e.reduce(&.{A}, .addf);
                if (exp_sink) |s| sum = sum.addf(op.fetch(s, .{}));
                const probabilities = try op.commit(e.divf(sum), .{ .dtype = .bf16 });
                // Empty rows have uniform probabilities from finite sentinels: clear masked ones before the value contraction.
                op = b.tensorOperation(.{});
                break :compact try op.commit(op.where(op.fetch(mask, .{}), .ne, 0, op.fetch(probabilities, .{}), 0.0), .{ .dtype = .bf16 });
            } else tiled: {
                // Separate reductions schedule better for multi-query blocks with the current compiler.
                var m = op.fetch(masked, .{}).reduce(&.{A}, .maxf);
                if (cfg.use_sink) m = m.maxf(op.fetch(t.sink, .{}));
                const maximum = try op.commit(m, .{});
                const e = try maskedExp(b, masked, maximum, mask);
                const exp_sink = if (cfg.use_sink) try expDifference(b, t.sink, maximum) else null;
                op = b.tensorOperation(.{});
                var sum = op.fetch(e, .{}).reduce(&.{A}, .addf);
                if (exp_sink) |s| sum = sum.addf(op.fetch(s, .{}));
                const denominator = try safeDenominator(b, try op.commit(sum, .{}));
                op = b.tensorOperation(.{});
                break :tiled try op.commit(op.fetch(e, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
            };
            op = b.tensorOperation(.{});
            const output = try op.commit(op.contract(v, p, &.{ a.B, a.I, a.Hkv, a.G, a.D }), .{ .dtype = .bf16 });
            b.ret(&.{try restoreQueries(b, cfg, a, prepared, output)});
        }
    }.run,
});

const Flash = tcl.Kernel(Cfg, .{
    .name = "flash_attention",
    .inputs = &.{ "q", "pages", "seq_lens", "query_offsets", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: Cfg) tcl.FinishError!void {
            configure(b, cfg);
            const a: Axes = .init(b, cfg);
            const C = b.axis("C", @divExact(cfg.a, cfg.chunk));
            const Ck = b.axis("Ck", cfg.chunk);
            const Cp = b.axis("Cp", @divExact(cfg.chunk, cfg.pg));
            const t = try declareInputs(b, a);
            const prepared = try prepareQueries(b, cfg, a, t);
            const rows = prepared.pages.axes[0];
            const by_row = try b.reshape(prepared.pages, &.{ rows, C, Cp }, .{});
            const page_op = b.tensorOperation(.{});
            const pages = try page_op.commit(page_op.fetch(by_row, .{}), .{ .axes = &.{ C, rows, Cp } });
            const stats = &.{ a.Hkv, a.G, a.B, a.I };
            const out_axes = &.{ a.B, a.I, a.Hkv, a.G, a.D };
            var op = b.tensorOperation(.{});
            const shift = std.math.log2_int(u64, @intCast(cfg.chunk));
            // With a window, each page row's loop starts at the chunk holding its first visible key. TCL divides
            // by shifts, so chunks that are not a power of two run every chunk and the mask applies the window.
            const window = if (cfg.window > 0 and std.math.isPowerOfTwo(cfg.chunk)) blk: {
                op = b.tensorOperation(.{});
                const start = try op.commit(op.fetch(prepared.first, .{}).subi(cfg.window - 1).binary(.maxi, 0).binary(.shr_arith, shift), .{});
                op = b.tensorOperation(.{});
                const count = try op.commit(op.fetch(prepared.keys, .{}).addi(cfg.chunk - 1).binary(.shr_arith, shift).subi(op.fetch(start, .{})), .{});
                // WORKAROUND (TCC 2026.5.0b0): TCC reads the loop index only as an index, so each trip's chunk per
                // row is built before the loop. Repro: repro_loop_index_as_data.py. Remove once the loop index
                // compiles as data.
                const trip = try b.arange(C.size, .i32, &.{C}, .{});
                op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                const chunks = try op.commit(op.fetch(trip, .{}).addi(op.fetch(start, .{})), .{ .axes = &.{ C, rows } });
                break :blk .{ .chunks = chunks, .trips = try b.reduceMaxI32(count) };
            } else null;
            const n = if (window) |w| w.trips else try b.symExpr(.div, try b.symExpr(.add, try b.reduceMaxI32(prepared.kvlen), cfg.chunk - 1), cfg.chunk);
            var loop = b.openFor(n, .{ try b.full(0, .f32, stats), try b.full(0, .f32, out_axes), try b.full(score_min, .f32, stats) });
            {
                const sum_acc, const qkv_acc, const max_acc = loop.carried;
                const local_pos = try b.arange(cfg.chunk, .i32, &.{Ck}, .{});
                const local_pages = try b.arange(@divExact(cfg.chunk, cfg.pg), .i32, &.{Cp}, .{});
                var row_pages: builder.Tensor = undefined;
                var position: builder.Tensor = undefined;
                var first_keys: builder.Tensor = undefined;
                if (window) |w| {
                    const chunk_index = try b.indexRead(w.chunks, loop.iv);
                    op = b.tensorOperation(.{});
                    const read_index = try op.commit(op.fetch(chunk_index, .{}).binary(.mini, @divExact(cfg.a, cfg.chunk) - 1), .{});
                    // WORKAROUND (TCC 2026.5.0b0): a batched gather of the chunk does not lower
                    // for some shapes. Repro: repro_batched_gather_all_tactics_failed.py. Remove
                    // once batched gathers of several rows compile.
                    row_pages = try selectMetadata(b, by_row, try selector(b, read_index, C, C.size), C);
                    op = b.tensorOperation(.{});
                    const row_offset = try op.commit(op.fetch(chunk_index, .{}).muli(cfg.chunk), .{});
                    const offset = if (prepared.pick) |pick| try selectMetadata(b, row_offset, pick, a.S) else row_offset;
                    op = b.tensorOperation(.{});
                    position = try op.commit(op.fetch(local_pos, .{ .broadcast_to = &.{ a.B, Ck } }).addi(op.fetch(offset, .{})), .{});
                    op = b.tensorOperation(.{});
                    first_keys = try op.commit(op.fetch(local_pages, .{ .broadcast_to = &.{ a.B, Cp } }).muli(cfg.pg).addi(op.fetch(offset, .{})), .{});
                } else {
                    row_pages = try b.indexRead(pages, loop.iv);
                    const offset = try b.symExpr(.mul, loop.iv, cfg.chunk);
                    op = b.tensorOperation(.{});
                    position = try op.commit(op.fetch(local_pos, .{}).addi(op.fetch(offset, .{})), .{});
                    op = b.tensorOperation(.{});
                    first_keys = try op.commit(op.fetch(local_pages, .{}).muli(cfg.pg).addi(op.fetch(offset, .{})), .{});
                }
                const indices = try validIndices(b, try prepared.blockPages(b, a, row_pages), cfg.pages);
                const idx = indices.safe;
                op = b.tensorOperation(.{});
                const valid_pages = try op.commit(op.fetch(indices.valid, .{ .broadcast_to = &.{ a.B, Cp, a.PG } }), .{});
                const valid_keys = try b.reshape(valid_pages, &.{ a.B, Ck }, .{});
                op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
                const remaining = try op.commit(op.fetch(prepared.kvlen, .{}).subi(op.fetch(first_keys, .{})), .{});
                op = b.tensorOperation(.{});
                const live_pages = try op.commit(op.where(remaining, .gt, 0, 1, 0), .{});
                op = b.tensorOperation(.{});
                const cvl = try op.commit(op.fetch(live_pages, .{}).reduce(&.{Cp}, .addi), .{});
                const mask = try attentionMask(b, cfg, prepared.qpos, prepared.kvlen, position, valid_keys);
                const k = try b.reshape(try b.gather(t.k_cache, idx, a.P, &.{ a.B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }), &.{ a.B, Ck, a.Hkv, a.D }, .{});
                const v = try b.reshape(try b.gather(t.v_cache, idx, a.P, &.{ a.B, Cp, a.PG, a.Hkv, a.D }, .{ .valid_length = cvl }), &.{ a.B, Ck, a.Hkv, a.D }, .{});
                const masked = try maskedScores(b, a, cfg, prepared.q, k, mask, Ck);
                op = b.tensorOperation(.{});
                const max_cur = try op.commit(op.fetch(masked, .{}).reduce(&.{Ck}, .maxf), .{});
                op = b.tensorOperation(.{ .tactic = .elementwise });
                const max_new = try op.commit(op.fetch(max_cur, .{}).maxf(op.fetch(max_acc, .{})), .{});
                const rescale = try expDifference(b, max_acc, max_new);
                const e = try maskedExp(b, masked, max_new, mask);
                op = b.tensorOperation(.{});
                const sum_cur = try op.commit(op.fetch(e, .{}).reduce(&.{Ck}, .addf), .{});
                op = b.tensorOperation(.{});
                const sum_new = try op.commit(op.fetch(sum_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(sum_cur, .{})), .{});
                op = b.tensorOperation(.{});
                // Materialize the narrowing conversion through the vector engine.
                const p = try op.commit(op.fetch(e, .{}).mulf(1.0), .{ .dtype = .bf16 });
                op = b.tensorOperation(.{});
                const qkv_cur = try op.commit(op.contract(p, v, out_axes), .{});
                op = b.tensorOperation(.{});
                const qkv_new = try op.commit(op.fetch(qkv_acc, .{}).mulf(op.fetch(rescale, .{})).addf(op.fetch(qkv_cur, .{})), .{});
                try loop.yield(.{ sum_new, qkv_new, max_new });
            }

            var sum = loop.results[0];
            var numerator = loop.results[1];
            if (cfg.use_sink) {
                op = b.tensorOperation(.{});
                const maximum = try op.commit(op.fetch(loop.results[2], .{}).maxf(op.fetch(t.sink, .{})), .{});
                const alpha = try expDifference(b, loop.results[2], maximum);
                const exp_sink = try expDifference(b, t.sink, maximum);
                op = b.tensorOperation(.{});
                sum = try op.commit(op.fetch(sum, .{}).mulf(op.fetch(alpha, .{})).addf(op.fetch(exp_sink, .{})), .{});
                op = b.tensorOperation(.{});
                numerator = try op.commit(op.fetch(numerator, .{}).mulf(op.fetch(alpha, .{})), .{});
            }
            const denominator = try safeDenominator(b, sum);
            op = b.tensorOperation(.{});
            const output = try op.commit(op.fetch(numerator, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
            b.ret(&.{try restoreQueries(b, cfg, a, prepared, output)});
        }
    }.run,
});

const sparse_chunk_keys = 2048;

const SparseKeyPlan = struct {
    a: i64,
    nc: i64,
    ck: i64,
    kt: i64,
};

fn sparseTokenGroup(tokens: i64, hkv: i64, groups: i64, d_pad: i64) i64 {
    const t_ceil: i64 = @intCast(std.math.ceilPowerOfTwo(u64, @intCast(tokens)) catch unreachable);
    var tg: i64 = 4;
    while (tg > 1 and (tg > t_ceil or tg * hkv * groups > 16 or tg * hkv * d_pad > 2048)) {
        tg = @divExact(tg, 2);
    }
    return tg;
}

/// Decompose `raw_k` into power-of-two blocks in `[64, 2048]` so every DPE and VE reduction axis is a power of two.
fn sparseKeyPlan(raw_k: i64) SparseKeyPlan {
    if (raw_k <= sparse_chunk_keys) {
        const ck: i64 = @max(64, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(raw_k)) catch unreachable)));
        return .{ .a = ck, .nc = 1, .ck = ck, .kt = 0 };
    }
    const full = @divTrunc(raw_k, sparse_chunk_keys);
    const rem = @rem(raw_k, sparse_chunk_keys);
    if (rem == 0) {
        return .{ .a = full * sparse_chunk_keys, .nc = full, .ck = sparse_chunk_keys, .kt = 0 };
    }
    if (rem > 1024) {
        const nc = full + 1;
        return .{ .a = nc * sparse_chunk_keys, .nc = nc, .ck = sparse_chunk_keys, .kt = 0 };
    }
    const kt: i64 = @max(64, @as(i64, @intCast(std.math.ceilPowerOfTwo(u64, @intCast(rem)) catch unreachable)));
    return .{ .a = full * sparse_chunk_keys + kt, .nc = full, .ck = sparse_chunk_keys, .kt = kt };
}

const SparseCfg = struct {
    t: i64,
    tg: i64,
    s: i64,
    ap: i64,
    raw_ap: i64,
    a: i64,
    nc: i64,
    ck: i64,
    kt: i64,
    hkv: i64,
    g: i64,
    d: i64,
    pages: i64,
    valid_pages: i64,
    pg: i64,
    scale: f32,
    use_sink: bool = false,
};

/// Narrow synthetic query tiles (< 256 elements) lack DPE value-contraction tactics under
/// `ForLlmModelIOBound`, so fall back to `DefaultWithMaxNumUniqueShapes` there.
fn configureSparse(b: *tcl.Builder, cfg: SparseCfg) void {
    if (cfg.tg * cfg.hkv * cfg.g * cfg.d < 256) b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .instruction_mem_budget = 0xB0000,
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tensor_unit_bridge_threshold_in_page = 12,
        .allow_external_operators = false,
        .enable_tactic_pruning = false,
        .scheduler_beam_search = true,
        .allow_reduce_by_ve_cluster_chip_reduce = false,
        .allow_reduce_by_ve_cluster_chip_reduce_base_population = false,
        .propagate_sparse_axis_from_op = "None",
        .tactic_hint = .{ .DefaultWithMaxNumUniqueShapes = 8 },
        .num_transaction_simulation_per_pe = 1024,
        .dma_preference = 0.8,
    }) else b.compilerConfig(.{
        .enable_einsum_fusion = true,
        .padding_policy = .{ .Small = 1.1 },
        .instruction_mem_budget = 0xB0000,
        .reshape_einsum_mode = .{ .Reshape = .{ .permute = false } },
        .tensor_unit_bridge_threshold_in_page = 12,
        .allow_external_operators = false,
        .enable_tactic_pruning = false,
        .scheduler_beam_search = true,
        .allow_reduce_by_ve_cluster_chip_reduce = false,
        .allow_reduce_by_ve_cluster_chip_reduce_base_population = false,
        .propagate_sparse_axis_from_op = "None",
        .tactic_hint = .{ .ForLlmModelIOBound = 200 },
        .num_transaction_simulation_per_pe = 1024,
        .dma_preference = 0.8,
    });
}

const SparseAxes = struct {
    T: tcl.Axis,
    TG: tcl.Axis,
    S: tcl.Axis,
    O: tcl.Axis,
    AP: tcl.Axis,
    TB: tcl.Axis,
    L8: tcl.Axis,
    A: tcl.Axis,
    Ck: tcl.Axis,
    Hkv: tcl.Axis,
    G: tcl.Axis,
    D: tcl.Axis,
    P: tcl.Axis,
    PG: tcl.Axis,
    Nb: tcl.Axis,

    fn init(b: *tcl.Builder, cfg: SparseCfg) SparseAxes {
        const ng = @divExact(cfg.t, cfg.tg);
        const T = b.axis("T", cfg.t);
        const A = b.axis("A", cfg.a);
        return .{
            .T = T,
            .TG = if (ng == 1) T else b.axis("TG", cfg.tg),
            .S = b.axis("S", cfg.s),
            .O = b.axis("O", cfg.s + 1),
            .AP = b.axis("AP", cfg.ap),
            .TB = b.axis("TB", cfg.s * @divExact(cfg.ap, 8)),
            .L8 = b.axis("L8", 8),
            .A = A,
            .Ck = if (cfg.nc == 1 and cfg.kt == 0) A else b.axis("Ck", cfg.ck),
            .Hkv = b.axis("Hkv", cfg.hkv),
            .G = b.axis("G", cfg.g),
            .D = b.axis("D", cfg.d),
            .P = b.axis("P", cfg.pages),
            .PG = b.axis("PG", cfg.pg),
            .Nb = b.axis("Nb", cfg.pages * cfg.pg),
        };
    }
};

const Sparse = tcl.Kernel(SparseCfg, .{
    .name = "sparse_paged_attention",
    .inputs = &.{ "q", "pages", "seq_lens", "query_offsets", "indices", "k_cache", "v_cache", "sink" },
    .outputs = &.{"out"},
    .run = struct {
        fn run(b: *tcl.Builder, cfg: SparseCfg) tcl.FinishError!void {
            configureSparse(b, cfg);
            const a: SparseAxes = .init(b, cfg);
            const t = try b.declareArgs(.{
                .q = .{ .dtype = .bf16, .axes = &.{ a.T, a.Hkv, a.G, a.D } },
                .pages = .{ .dtype = .i32, .axes = &.{ a.S, a.AP } },
                .seq_lens = .{ .dtype = .i32, .axes = &.{a.S} },
                .query_offsets = .{ .dtype = .i32, .axes = &.{a.O} },
                .indices = .{ .dtype = .i32, .axes = &.{ a.T, a.A } },
                .k_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .v_cache = .{ .dtype = .bf16, .axes = &.{ a.P, a.PG, a.Hkv, a.D } },
                .sink = .{ .dtype = .f32, .axes = &.{ a.Hkv, a.G } },
            });
            const table_blocks = try b.reshape(t.pages, &.{ a.TB, a.L8 }, .{});
            const kc = try b.reshape(t.k_cache, &.{ a.Nb, a.Hkv, a.D }, .{});
            const vc = try b.reshape(t.v_cache, &.{ a.Nb, a.Hkv, a.D }, .{});
            const end_indices = try b.arange(cfg.s + 1, .i32, &.{a.S}, .{ .start = 1 });
            const ends = try selectMetadata(b, t.query_offsets, try selector(b, end_indices, a.O, cfg.s + 1), a.O);
            const all_tokens = try b.arange(cfg.t, .i32, &.{a.T}, .{});
            const sink = if (cfg.use_sink) t.sink else null;

            const ng = @divExact(cfg.t, cfg.tg);
            if (ng == 1) {
                const out = try sparseTokens(b, cfg, a, all_tokens, t.q, t.indices, ends, t.seq_lens, table_blocks, kc, vc, sink);
                return b.ret(&.{out});
            }

            const NG = b.axis("NG", ng);
            const token_grid = try b.reshape(all_tokens, &.{ NG, a.TG }, .{});
            const q_grid = try b.reshape(t.q, &.{ NG, a.TG, a.Hkv, a.G, a.D }, .{});
            const idx_grid = try b.reshape(t.indices, &.{ NG, a.TG, a.A }, .{});
            const active_tokens = try b.reduceMaxI32(ends);
            const trips = try b.symExpr(.div, try b.symExpr(.add, active_tokens, cfg.tg - 1), cfg.tg);
            var loop = b.openFor(trips, .{try b.full(0, .bf16, &.{ NG, a.TG, a.Hkv, a.G, a.D })});
            {
                const tokens = try b.indexRead(token_grid, loop.iv);
                const q_tile = try b.indexRead(q_grid, loop.iv);
                const idx_tile = try b.indexRead(idx_grid, loop.iv);
                const out_tile = try sparseTokens(b, cfg, a, tokens, q_tile, idx_tile, ends, t.seq_lens, table_blocks, kc, vc, sink);
                try loop.yield(.{try b.indexWrite(loop.carried[0], loop.iv, out_tile)});
            }
            b.ret(&.{try b.reshape(loop.results[0], &.{ a.T, a.Hkv, a.G, a.D }, .{})});
        }
    }.run,
});

fn sparseTokens(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    tokens: builder.Tensor,
    q_raw: builder.Tensor,
    idx_tile: builder.Tensor,
    ends: builder.Tensor,
    seq_lens: builder.Tensor,
    table_blocks: builder.Tensor,
    kc: builder.Tensor,
    vc: builder.Tensor,
    sink: ?builder.Tensor,
) tcl.FinishError!builder.Tensor {
    const seq_raw = try countBefore(b, ends, tokens, a.S);
    var op = b.tensorOperation(.{});
    const beyond = try op.commit(op.fetch(seq_raw, .{}).subi(@as(i32, @intCast(cfg.s))), .{});
    op = b.tensorOperation(.{});
    const token_active = try op.commit(op.where(beyond, .lt, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const seq = try op.commit(op.fetch(seq_raw, .{}).binary(.mini, @as(i32, @intCast(cfg.s - 1))), .{});
    const own = try selector(b, seq, a.S, cfg.s);
    const seq_len = try selectMetadata(b, seq_lens, own, a.S);
    const max_visible: i32 = @intCast(@min(cfg.raw_ap * cfg.pg, std.math.maxInt(i32)));
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const limit = try op.commit(op.fetch(seq_len, .{}).binary(.maxi, 0).binary(.mini, max_visible).muli(op.fetch(token_active, .{})), .{});
    const blocks_per_seq: i32 = @intCast(@divExact(cfg.ap, 8));
    op = b.tensorOperation(.{});
    const seq_base = try op.commit(op.fetch(seq, .{}).muli(blocks_per_seq), .{});
    // Stage `[TG] -> [TG, Hkv, G]` before scrubbing `[TG, Hkv, G, D]` so a single I32 broadcast
    // never spans >= 16 KiB on wide heads (e.g. Qwen4 `[1, 2, 8, 256]`).
    op = b.tensorOperation(.{});
    const active_heads = try op.commit(op.fetch(token_active, .{ .broadcast_to = &.{ a.TG, a.Hkv, a.G } }), .{});
    const q_tile = try maskCacheValues(b, q_raw, active_heads);

    if (cfg.nc == 1 and cfg.kt == 0) {
        const blk = try sparseBlockScores(b, cfg, a, q_tile, idx_tile, token_active, limit, seq_base, table_blocks, kc, vc, a.Ck);
        op = b.tensorOperation(.{});
        var maximum = try op.commit(op.fetch(blk.masked, .{}).reduce(&.{a.Ck}, .maxf), .{});
        if (sink) |s_logits| {
            op = b.tensorOperation(.{});
            maximum = try op.commit(op.fetch(maximum, .{}).maxf(op.fetch(s_logits, .{})), .{});
        }
        const e = try maskedExp(b, blk.masked, maximum, blk.valid_mask);
        const exp_sink = if (sink) |s_logits| try expDifference(b, s_logits, maximum) else null;
        op = b.tensorOperation(.{});
        var sum_val = op.fetch(e, .{}).reduce(&.{a.Ck}, .addf);
        if (exp_sink) |es| sum_val = sum_val.addf(op.fetch(es, .{}));
        const sum = try op.commit(sum_val, .{});
        const denominator = try safeDenominator(b, sum);
        op = b.tensorOperation(.{});
        const p = try op.commit(op.fetch(e, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
        op = b.tensorOperation(.{});
        return op.commit(op.contract(blk.v, p, &.{ a.TG, a.Hkv, a.G, a.D }), .{ .dtype = .bf16 });
    }

    const head_indices = if (cfg.kt == 0)
        idx_tile
    else blk: {
        const NH = if (cfg.nc == 1) a.Ck else b.axis("NH", cfg.nc * cfg.ck);
        break :blk try b.slice(idx_tile, a.A, 0, &.{ a.TG, NH }, .{});
    };

    var state: SoftmaxState = if (cfg.nc == 1)
        try sparseChunkState(b, cfg, a, q_tile, head_indices, token_active, limit, seq_base, table_blocks, kc, vc, a.Ck)
    else blk: {
        const NC = b.axis("NC", cfg.nc);
        const by_tok = try b.reshape(head_indices, &.{ a.TG, NC, a.Ck }, .{});
        var perm_op = b.tensorOperation(.{});
        const by_chunk = try perm_op.commit(perm_op.fetch(by_tok, .{}), .{ .axes = &.{ NC, a.TG, a.Ck } });
        const stats: []const tcl.Axis = &.{ a.Hkv, a.G, a.TG };
        const out_axes: []const tcl.Axis = &.{ a.TG, a.Hkv, a.G, a.D };
        var kloop = b.openFor(NC, .{ try b.full(score_min, .f32, stats), try b.full(0, .f32, stats), try b.full(0, .f32, out_axes) });
        {
            const chunk_idx = try b.indexRead(by_chunk, kloop.iv);
            const cur = try sparseChunkState(b, cfg, a, q_tile, chunk_idx, token_active, limit, seq_base, table_blocks, kc, vc, a.Ck);
            const merged = try mergeSoftmax(b, .{ .max = kloop.carried[0], .sum = kloop.carried[1], .out = kloop.carried[2] }, cur);
            try kloop.yield(.{ merged.max, merged.sum, merged.out });
        }
        break :blk .{ .max = kloop.results[0], .sum = kloop.results[1], .out = kloop.results[2] };
    };

    if (cfg.kt > 0) {
        const Kt = b.axis("Kt", cfg.kt);
        const tail_indices = try b.slice(idx_tile, a.A, cfg.nc * cfg.ck, &.{ a.TG, Kt }, .{});
        const tail_state = try sparseChunkState(b, cfg, a, q_tile, tail_indices, token_active, limit, seq_base, table_blocks, kc, vc, Kt);
        state = try mergeSoftmax(b, state, tail_state);
    }

    var sum = state.sum;
    var numerator = state.out;
    if (sink) |s_logits| {
        op = b.tensorOperation(.{});
        const maximum = try op.commit(op.fetch(state.max, .{}).maxf(op.fetch(s_logits, .{})), .{});
        const alpha = try expDifference(b, state.max, maximum);
        const exp_sink = try expDifference(b, s_logits, maximum);
        op = b.tensorOperation(.{ .tactic = .elementwise });
        sum = try op.commit(op.fetch(sum, .{}).mulf(op.fetch(alpha, .{})).addf(op.fetch(exp_sink, .{})), .{});
        op = b.tensorOperation(.{});
        numerator = try op.commit(op.fetch(numerator, .{}).mulf(op.fetch(alpha, .{})), .{});
    }
    const denominator = try safeDenominator(b, sum);
    op = b.tensorOperation(.{});
    return op.commit(op.fetch(numerator, .{}).divf(op.fetch(denominator, .{})), .{ .dtype = .bf16 });
}

fn sparseChunkState(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    q_tile: builder.Tensor,
    idx_block: builder.Tensor,
    token_active: builder.Tensor,
    limit: builder.Tensor,
    seq_base: builder.Tensor,
    table_blocks: builder.Tensor,
    kc: builder.Tensor,
    vc: builder.Tensor,
    keys_axis: tcl.Axis,
) tcl.FinishError!SoftmaxState {
    const blk = try sparseBlockScores(b, cfg, a, q_tile, idx_block, token_active, limit, seq_base, table_blocks, kc, vc, keys_axis);
    var op = b.tensorOperation(.{});
    const max = try op.commit(op.fetch(blk.masked, .{}).reduce(&.{keys_axis}, .maxf), .{});
    const exps = try maskedExp(b, blk.masked, max, blk.valid_mask);
    op = b.tensorOperation(.{});
    const sum = try op.commit(op.fetch(exps, .{}).reduce(&.{keys_axis}, .addf), .{});
    op = b.tensorOperation(.{});
    const p = try op.commit(op.fetch(exps, .{}).mulf(1.0), .{ .dtype = .bf16 });
    op = b.tensorOperation(.{});
    const out = try op.commit(op.contract(blk.v, p, &.{ a.TG, a.Hkv, a.G, a.D }), .{});
    return .{ .max = max, .sum = sum, .out = out };
}

fn sparseBlockScores(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    q_tile: builder.Tensor,
    idx_block: builder.Tensor,
    token_active: builder.Tensor,
    limit: builder.Tensor,
    seq_base: builder.Tensor,
    table_blocks: builder.Tensor,
    kc: builder.Tensor,
    vc: builder.Tensor,
    keys_axis: tcl.Axis,
) tcl.FinishError!struct { masked: builder.Tensor, valid_mask: builder.Tensor, v: builder.Tensor } {
    const slots = try sparseBlockSlots(b, cfg, a, idx_block, token_active, limit, seq_base, table_blocks, keys_axis);
    const k_raw = try b.gather(kc, slots.read_slots, a.Nb, &.{ a.TG, keys_axis, a.Hkv, a.D }, .{});
    const v_raw = try b.gather(vc, slots.read_slots, a.Nb, &.{ a.TG, keys_axis, a.Hkv, a.D }, .{});
    const cache_mask = if (cfg.hkv > 1 and cfg.hkv * cfg.d >= 4096) blk: {
        var mask_op = b.tensorOperation(.{});
        break :blk try mask_op.commit(mask_op.fetch(slots.valid_mask, .{ .broadcast_to = &.{ a.TG, keys_axis, a.Hkv } }), .{});
    } else slots.valid_mask;
    const k_tile = try maskCacheValues(b, k_raw, cache_mask);
    const v_tile = try maskCacheValues(b, v_raw, cache_mask);
    var op = b.tensorOperation(.{});
    const scores = try op.commit(op.contract(q_tile, k_tile, &.{ a.Hkv, a.G, a.TG, keys_axis }).mulf(cfg.scale), .{});
    op = b.tensorOperation(.{});
    const sv = op.fetch(scores, .{});
    const masked = try op.commit(op.where(op.fetch(slots.valid_mask, .{}), .ne, 0, sv, score_min), .{});
    return .{ .masked = masked, .valid_mask = slots.valid_mask, .v = v_tile };
}

fn sparseBlockSlots(
    b: *tcl.Builder,
    cfg: SparseCfg,
    a: SparseAxes,
    idx_block: builder.Tensor,
    token_active: builder.Tensor,
    limit: builder.Tensor,
    seq_base: builder.Tensor,
    table_blocks: builder.Tensor,
    keys_axis: tcl.Axis,
) tcl.FinishError!struct { read_slots: builder.Tensor, valid_mask: builder.Tensor } {
    var op = b.tensorOperation(.{});
    const nonneg = try op.commit(op.where(idx_block, .ge, 0, 1, 0), .{});
    op = b.tensorOperation(.{});
    const safe_idx = try op.commit(op.fetch(idx_block, .{}).binary(.maxi, 0), .{});
    op = b.tensorOperation(.{});
    const rem_seq = try op.commit(op.fetch(safe_idx, .{}).subi(op.fetch(limit, .{})), .{});
    op = b.tensorOperation(.{});
    const in_seq = try op.commit(op.where(rem_seq, .lt, 0, 1, 0), .{});
    const max_table_pos: i32 = @intCast(@min(cfg.ap * cfg.pg, std.math.maxInt(i32)) - 1);
    op = b.tensorOperation(.{});
    const clamped_idx = try op.commit(op.fetch(safe_idx, .{}).binary(.mini, max_table_pos), .{});

    var page_col: builder.Tensor = undefined;
    var page_off: ?builder.Tensor = null;
    if (cfg.pg == 1) {
        page_col = clamped_idx;
    } else if (std.math.isPowerOfTwo(@as(u64, @intCast(cfg.pg)))) {
        const shift: i32 = @intCast(std.math.log2_int(u64, @intCast(cfg.pg)));
        const mask_pg: i32 = @intCast(cfg.pg - 1);
        op = b.tensorOperation(.{});
        page_col = try op.commit(op.fetch(clamped_idx, .{}).binary(.shr_arith, shift), .{});
        op = b.tensorOperation(.{});
        page_off = try op.commit(op.fetch(clamped_idx, .{}).binary(.bit_andi, mask_pg), .{});
    } else {
        // Exact Q31 division by compile-time `pg` across `[0, maxInt(i32)]` with a ±1 remainder fixup.
        const pg_i32: i32 = @intCast(cfg.pg);
        const factor: i32 = @intCast(@divFloor(@as(i64, 1) << 31, cfg.pg));
        op = b.tensorOperation(.{});
        const q0 = try op.commit(op.fetch(clamped_idx, .{}).binary(.mul_q31, factor), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        const r0 = try op.commit(op.fetch(q0, .{}).muli(-pg_i32).addi(op.fetch(clamped_idx, .{})), .{});
        op = b.tensorOperation(.{});
        const inc = try op.commit(op.where(r0, .ge, pg_i32, 1, 0), .{});
        op = b.tensorOperation(.{});
        const dec = try op.commit(op.where(r0, .lt, 0, 1, 0), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        page_col = try op.commit(op.fetch(q0, .{}).addi(op.fetch(inc, .{})).subi(op.fetch(dec, .{})), .{});
        op = b.tensorOperation(.{ .tactic = .elementwise });
        page_off = try op.commit(op.fetch(page_col, .{}).muli(-pg_i32).addi(op.fetch(clamped_idx, .{})), .{});
    }

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const blk_idx = try op.commit(op.fetch(page_col, .{}).binary(.shr_arith, 3).addi(op.fetch(seq_base, .{})), .{});
    op = b.tensorOperation(.{});
    const col_idx = try op.commit(op.fetch(page_col, .{}).binary(.bit_andi, 7), .{});
    const blk_rows = try b.gather(table_blocks, blk_idx, a.TB, &.{ a.TG, keys_axis, a.L8 }, .{});
    const lanes = try b.arange(8, .i32, &.{a.L8}, .{});
    op = b.tensorOperation(.{ .tactic = .einsum_by_ve });
    const dist = try op.commit(op.fetch(col_idx, .{}).subi(op.fetch(lanes, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const picked = try op.commit(op.where(op.fetch(dist, .{}), .eq, 0, op.fetch(blk_rows, .{}), 0), .{});
    op = b.tensorOperation(.{});
    const phys_page = try op.commit(op.fetch(picked, .{}).reduce(&.{a.L8}, .addi), .{});

    const pages = try validIndices(b, phys_page, cfg.valid_pages);
    const safe_slot = if (page_off) |off| blk: {
        op = b.tensorOperation(.{ .tactic = .elementwise });
        break :blk try op.commit(op.fetch(pages.safe, .{}).muli(@as(i32, @intCast(cfg.pg))).addi(op.fetch(off, .{})), .{});
    } else pages.safe;

    op = b.tensorOperation(.{ .tactic = .elementwise });
    const valid_key = try op.commit(op.fetch(nonneg, .{}).muli(op.fetch(in_seq, .{})).muli(op.fetch(pages.valid, .{})), .{});
    op = b.tensorOperation(.{ .tactic = .elementwise });
    const valid_mask = try op.commit(op.fetch(valid_key, .{}).muli(op.fetch(token_active, .{})), .{});
    op = b.tensorOperation(.{});
    const spread = try op.commit(op.fetch(try b.arange(keys_axis.size, .i32, &.{keys_axis}, .{}), .{}).binary(.mini, @as(i32, @intCast(cfg.pages * cfg.pg - 1))), .{});
    op = b.tensorOperation(.{});
    const read_slots = try op.commit(op.where(op.fetch(valid_mask, .{}), .ne, 0, op.fetch(safe_slot, .{}), op.fetch(spread, .{ .broadcast_to = &.{ a.TG, keys_axis } })), .{});
    return .{ .read_slots = read_slots, .valid_mask = valid_mask };
}

test {
    std.testing.refAllDecls(attention_test);
}

const attention_test = struct {
    pub const Options = struct {
        is_causal: bool = true,
        sliding_window: i32 = -1,
        scale: ?f32 = null,
        sink: ?[]const f32 = null,
        indices: ?[]const i32 = null,
        topk: usize = 0,
    };

    pub fn reference(allocator: std.mem.Allocator, q: zml.Slice, k: zml.Slice, v: zml.Slice, table: []const i32, lengths: []const i32, starts: []const i32, opts: Options) !zml.Slice {
        const bf16 = zml.floats.BFloat16;
        const hkv: usize = @intCast(q.shape.dim(.hkv));
        const groups: usize = @intCast(q.shape.dim(.hg));
        const d: usize = @intCast(q.shape.dim(.hd));
        const page: usize = @intCast(k.shape.dim(.k_chunk));
        const pages: usize = @intCast(k.shape.dim(.page));
        const max_pages = table.len / lengths.len;
        const scale = opts.scale orelse 1.0 / @sqrt(@as(f32, @floatFromInt(d)));
        const queries = q.constItems(bf16);
        const keys = k.constItems(bf16);
        const values = v.constItems(bf16);
        const result = try zml.Slice.alloc(allocator, q.shape.withDtype(.f32));
        errdefer result.free(allocator);
        const out = result.items(f32);
        @memset(out, 0);
        const score_width = if (opts.indices != null) opts.topk else max_pages * page;
        const scores = try allocator.alloc(f32, @max(1, score_width));
        defer allocator.free(scores);

        for (lengths, 0..) |length, seq| {
            const qlen = starts[seq + 1] - starts[seq];
            for (@intCast(starts[seq])..@intCast(starts[seq + 1])) |token| {
                if (opts.indices) |sparse_indices| {
                    for (0..hkv) |h| for (0..groups) |g| {
                        const offset = ((token * hkv + h) * groups + g) * d;
                        const sink = if (opts.sink) |s| s[h * groups + g] else -std.math.inf(f32);
                        var maximum = sink;
                        @memset(scores[0..opts.topk], -std.math.inf(f32));
                        for (0..opts.topk) |j| {
                            const pos = sparse_indices[token * opts.topk + j];
                            if (pos < 0 or pos >= length) continue;
                            const key: usize = @intCast(pos);
                            if (key / page >= max_pages) continue;
                            const physical = table[seq * max_pages + key / page];
                            if (physical < 0 or physical >= pages) continue;
                            const kv_offset = ((@as(usize, @intCast(physical)) * page + key % page) * hkv + h) * d;
                            var dot: f32 = 0;
                            for (0..d) |i| dot += queries[offset + i].toF32() * keys[kv_offset + i].toF32();
                            scores[j] = dot * scale;
                            maximum = @max(maximum, scores[j]);
                        }
                        if (maximum == -std.math.inf(f32)) continue;
                        var denominator = @exp(sink - maximum);
                        for (scores[0..opts.topk]) |score| denominator += @exp(score - maximum);
                        if (denominator == 0) continue;
                        for (0..opts.topk) |j| {
                            if (scores[j] == -std.math.inf(f32)) continue;
                            const key: usize = @intCast(sparse_indices[token * opts.topk + j]);
                            const physical: usize = @intCast(table[seq * max_pages + key / page]);
                            const kv_offset = ((physical * page + key % page) * hkv + h) * d;
                            const probability = @exp(scores[j] - maximum) / denominator;
                            for (0..d) |i| out[offset + i] += probability * values[kv_offset + i].toF32();
                        }
                    };
                    continue;
                }
                const qpos = length - qlen + @as(i32, @intCast(token)) - starts[seq];
                if (qpos < 0) continue;
                for (0..hkv) |h| for (0..groups) |g| {
                    const offset = ((token * hkv + h) * groups + g) * d;
                    const sink = if (opts.sink) |s| s[h * groups + g] else -std.math.inf(f32);
                    var maximum = sink;
                    @memset(scores, -std.math.inf(f32));
                    for (0..@intCast(length)) |key| {
                        const pos: i32 = @intCast(key);
                        if (opts.is_causal and pos > qpos) continue;
                        if (opts.sliding_window > 0 and qpos - pos >= opts.sliding_window) continue;
                        const physical = table[seq * max_pages + key / page];
                        if (physical < 0 or physical >= pages) continue;
                        const kv_offset = ((@as(usize, @intCast(physical)) * page + key % page) * hkv + h) * d;
                        var dot: f32 = 0;
                        for (0..d) |i| dot += queries[offset + i].toF32() * keys[kv_offset + i].toF32();
                        scores[key] = dot * scale;
                        maximum = @max(maximum, scores[key]);
                    }
                    if (maximum == -std.math.inf(f32)) continue;
                    var denominator = @exp(sink - maximum);
                    for (scores[0..@intCast(length)]) |score| denominator += @exp(score - maximum);
                    for (0..@intCast(length)) |key| {
                        if (scores[key] == -std.math.inf(f32)) continue;
                        const physical: usize = @intCast(table[seq * max_pages + key / page]);
                        const kv_offset = ((physical * page + key % page) * hkv + h) * d;
                        const probability = @exp(scores[key] - maximum) / denominator;
                        for (0..d) |i| out[offset + i] += probability * values[kv_offset + i].toF32();
                    }
                };
            }
        }
        return result;
    }

    test "paged attention host reference scale and sink normalization" {
        const bf16 = zml.floats.BFloat16;
        const queries: [3]bf16 = @splat(.fromF32(1));
        const keys = [_]bf16{ .fromF32(0), .fromF32(1) };
        const values = [_]bf16{ .fromF32(2), .fromF32(4) };
        const q = zml.Slice.initConst(.init(.{ .b = 3, .hkv = 1, .hg = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&queries));
        const k = zml.Slice.initConst(.init(.{ .page = 1, .k_chunk = 2, .hkv = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&keys));
        const v = zml.Slice.initConst(k.shape, std.mem.sliceAsBytes(&values));
        const cases = [_]struct { opts: Options, expected: f32 }{
            .{ .opts = .{ .is_causal = false, .scale = 0 }, .expected = 3 },
            .{ .opts = .{ .is_causal = false, .scale = @log(@as(f32, 3)) }, .expected = 3.5 },
            .{ .opts = .{ .is_causal = false, .scale = @log(@as(f32, 3)), .sink = &.{0} }, .expected = 2.8 },
        };
        for (cases) |case| {
            const result = try reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 2 }, case.opts);
            defer result.free(std.testing.allocator);
            for (result.constItems(f32)[0..2]) |value| try std.testing.expectApproxEqAbs(case.expected, value, 1e-6);
            try std.testing.expectEqual(@as(f32, 0), result.constItems(f32)[2]);
        }
    }

    pub fn expectClose(expected: zml.Slice, actual: zml.Slice) !void {
        try std.testing.expectEqualSlices(i64, expected.shape.dims(), actual.shape.dims());
        for (expected.constItems(f32), 0..) |want, i| {
            const got = floatAt(actual, i);
            try std.testing.expect(std.math.isFinite(got));
            std.testing.expectApproxEqAbs(want, got, 3e-2 + 3e-2 * @abs(want)) catch |err| {
                std.log.err("paged attention mismatch at element {d}: expected {d}, got {d}", .{ i, want, got });
                return err;
            };
        }
    }

    fn floatAt(slice: zml.Slice, index: usize) f32 {
        return switch (slice.shape.dtype()) {
            .bf16 => slice.constItems(zml.floats.BFloat16)[index].toF32(),
            .f16 => @floatCast(slice.constItems(f16)[index]),
            .f32 => slice.constItems(f32)[index],
            else => unreachable,
        };
    }

    test "paged attention host reference windows sinks and padding" {
        const bf16 = zml.floats.BFloat16;
        const queries: [3]bf16 = @splat(.fromF32(0));
        const keys: [2]bf16 = @splat(.fromF32(0));
        const values = [_]bf16{ .fromF32(2), .fromF32(4) };
        const q = zml.Slice.initConst(.init(.{ .b = 3, .hkv = 1, .hg = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&queries));
        const k = zml.Slice.initConst(.init(.{ .page = 1, .k_chunk = 2, .hkv = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&keys));
        const v = zml.Slice.initConst(k.shape, std.mem.sliceAsBytes(&values));
        const cases = [_]struct { opts: Options, expected: [3]f32 }{
            .{ .opts = .{}, .expected = .{ 2, 3, 0 } },
            .{ .opts = .{ .sliding_window = 1 }, .expected = .{ 2, 4, 0 } },
            .{ .opts = .{ .is_causal = false, .sliding_window = 1 }, .expected = .{ 3, 4, 0 } },
            .{ .opts = .{ .sink = &.{0} }, .expected = .{ 1, 2, 0 } },
            .{ .opts = .{ .sink = &.{-std.math.inf(f32)} }, .expected = .{ 2, 3, 0 } },
        };
        for (cases) |case| {
            const result = try reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 2 }, case.opts);
            defer result.free(std.testing.allocator);
            try std.testing.expectEqualSlices(f32, &case.expected, result.constItems(f32));
        }
    }
};

const TestCase = struct {
    prefill: bool,
    seqs: []const [2]i32,
    padding: i64 = 0,
    opts: attention_test.Options = .{},
    mask_all: bool = false,
    padding_page: i32 = -1,
    poison: enum { none, k, v, both } = .none,
    poison_value: f32 = std.math.nan(f32),
};

const TestDims = struct {
    batch: usize = 4,
    hkv: usize = 2,
    g: usize = 4,
    d: usize = 64,
    page: usize = 16,
    uniform: bool = false,
    uniform_scores: bool = false,
    spikes: []const usize = &.{},
    dtype: zml.DataType = .bf16,
};

test "tcl paged attention unit scale and dtype boundaries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(16, 32, &.{.{ .prefill = true, .seqs = &@as([4][2]i32, @splat(.{ 32, 256 })), .opts = .{ .scale = 1.0 } }}, .{});
    inline for (.{ .f16, .f32 }) |dtype| {
        try runCases(2, 8, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 17 }, .{ 1, 1 }, .{ 1, 3 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sink = &.{ 0, -std.math.inf(f32) } } }}, .{ .hkv = 1, .g = 2, .d = 32, .dtype = dtype });
    }
}

test "tcl paged attention single decode row needs no rearrangement" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(16, 32, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } } },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 1 },
    }, .{ .batch = 1 });
    inline for (.{ 257, 320 }) |max_pages| {
        try runCases(max_pages, 2 * max_pages, &.{.{
            .prefill = false,
            .seqs = &.{ .{ 1, @intCast(max_pages * 16 - 1) }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } },
        }}, .{ .batch = 1, .hkv = 8, .g = 4, .d = 128 });
    }
    inline for (.{ 5, 1025 }) |max_pages| {
        try runCases(max_pages, 2 * max_pages, &.{.{
            .prefill = false,
            .seqs = &.{ .{ 1, @intCast(max_pages * 48 - 1) }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } },
        }}, .{ .batch = 1, .hkv = 1, .g = 1, .d = 32, .page = 48 });
    }
}

test "tcl paged attention packs inactive leading sequences and odd batches" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(16, 32, &.{
        .{ .prefill = false, .seqs = &.{ .{ 0, 17 }, .{ 1, 63 }, .{ 0, 23 }, .{ 1, 65 } }, .padding = 2 },
        .{ .prefill = true, .seqs = &.{ .{ 0, 17 }, .{ 33, 64 }, .{ 0, 23 }, .{ 2, 3 } }, .padding = 3 },
    }, .{});
    try runCases(2, 8, &.{
        .{ .prefill = false, .seqs = &.{ .{ 0, 9 }, .{ 1, 17 }, .{ 1, 1 }, .{ 0, 0 } }, .padding = 1 },
    }, .{ .batch = 3, .hkv = 1, .g = 2, .d = 32 });
}

test "tcl paged attention masks inactive decode rows across all heads" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(32, 64, &.{.{
        .prefill = false,
        .seqs = &.{ .{ 1, 511 }, .{ 1, 504 }, .{ 1, 497 }, .{ 1, 490 }, .{ 0, 483 }, .{ 1, 476 }, .{ 1, 469 }, .{ 1, 462 } },
        .padding = 1,
    }}, .{ .batch = 8 });
}

test "tcl paged attention invalid pages cannot wrap into slot zero" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true, .padding_page = 1 << 28 },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true, .padding_page = std.math.maxInt(i32) },
    };
    try runCases(2, 8, &cases, .{ .hkv = 1, .g = 1, .d = 32 });
}

test "tcl paged attention emits decode and prefill kernels with and without sinks" {
    inline for (.{ false, true }) |decode| {
        inline for (.{ false, true }) |use_sink| {
            const cfg: Cfg = .{ .tokens = if (decode) 2 else 8, .sequences = 2, .b = if (decode) 2 else 3, .i = if (decode) 1 else prefill_block, .a = 32, .chunk = 16, .hkv = 2, .g = 4, .d = 32, .pages = 8, .pg = 16, .scale = 0.125, .decode = decode, .use_sink = use_sink };
            const one_shot = try OneShot.emit(std.testing.allocator, cfg);
            defer std.testing.allocator.free(one_shot);
            const flash = try Flash.emit(std.testing.allocator, cfg);
            defer std.testing.allocator.free(flash);
            for ([_][]const u8{ one_shot, flash }) |ir| {
                try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, ir, "\"tcl.dpe\""));
                try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<f32") != null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<bf16") != null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "allow_external_operators = false") != null);
                try std.testing.expect(std.mem.indexOf(u8, ir, "lowering_mode") == null);
            }
            try std.testing.expect(std.mem.indexOf(u8, one_shot, "\"tcl.graph.for\"") == null);
            try std.testing.expect(std.mem.indexOf(u8, flash, "\"tcl.graph.for\"") != null);
        }
    }
}

test "tcl paged attention cache masking emits a BF16 select without query replication" {
    const Mask = tcl.Kernel(usize, .{
        .name = "cache_mask",
        .inputs = &.{ "values", "valid" },
        .outputs = &.{"out"},
        .run = struct {
            fn run(b: *tcl.Builder, _: usize) tcl.FinishError!void {
                const B = b.axis("B", 2);
                const A = b.axis("A", 64);
                const Hkv = b.axis("Hkv", 2);
                const D = b.axis("D", 32);
                const t = try b.declareArgs(.{
                    .values = .{ .dtype = .bf16, .axes = &.{ B, A, Hkv, D } },
                    .valid = .{ .dtype = .i32, .axes = &.{ B, A } },
                });
                b.ret(&.{try maskCacheValues(b, t.values, t.valid)});
            }
        }.run,
    });
    const ir = try Mask.emit(std.testing.allocator, 0);
    defer std.testing.allocator.free(ir);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ir, "\"tcl.ve_select\""));
    try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<bf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "!tcl.logical<i32") != null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "#tcl.ve_opcode<\"mulf\">") == null);
    try std.testing.expect(std.mem.indexOf(u8, ir, "#tcl.symbol<\"I\">") == null);

    const decode = try Decode.emit(std.testing.allocator, .{ .t = 2, .a = 64, .group = 2, .hkv = 2, .g = 4, .d = 32, .pages = 8, .pg = 16, .scale = 0.125, .is_causal = true, .window = 0, .use_sink = false });
    defer std.testing.allocator.free(decode);
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, decode, "\"tcl.dpe\""));
    try std.testing.expect(std.mem.indexOf(u8, decode, "tcl.fusible") != null);
    try std.testing.expect(std.mem.indexOf(u8, decode, "propagate_sparse_axis_from_op = \"Gather\"") != null);
}

test "tcl paged attention excludes poisoned unused cache entries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const seqs = [_][2]i32{ .{ 1, 17 }, .{ 1, 31 }, .{ 0, 0 }, .{ 0, 23 } };
    try runCases(8, 32, &.{
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .k },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .v },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .poison_value = std.math.inf(f32) },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .poison_value = -std.math.inf(f32) },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .poison_value = 1e30 },
        // A sink selects OneShot's compact decode softmax instead of Decode.
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .opts = .{ .scale = 0.2, .sink = &.{ 0, -std.math.inf(f32) } } },
        .{ .prefill = false, .seqs = &seqs, .padding = 2, .poison = .both, .mask_all = true, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &.{ .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 }, .{ 0, 0 } }, .padding = 4, .poison = .both },
    }, .{ .hkv = 1, .g = 2, .d = 32 });

    const mixed = [_][2]i32{ .{ 37, 65 }, .{ 0, 19 }, .{ 1, 17 }, .{ 4, 2 } };
    try runCases(8, 32, &.{
        .{ .prefill = true, .seqs = &mixed, .padding = 3, .poison = .k },
        .{ .prefill = true, .seqs = &mixed, .padding = 3, .poison = .v },
        .{ .prefill = true, .seqs = &mixed, .padding = 3, .poison = .both, .opts = .{ .is_causal = false, .sliding_window = 17, .scale = 0.2, .sink = &.{ 0, -std.math.inf(f32) } } },
    }, .{ .hkv = 1, .g = 2, .d = 32 });

    const boundary = [_][2]i32{ .{ 37, 4097 }, .{ 0, 0 }, .{ 1, 4096 }, .{ 2, 17 } };
    try runCases(257, 1028, &.{
        .{ .prefill = true, .seqs = &boundary, .padding = 3, .poison = .both },
        .{ .prefill = true, .seqs = &boundary, .padding = 3, .poison = .both, .poison_value = std.math.inf(f32), .opts = .{ .is_causal = false, .sliding_window = 33, .scale = 0.2, .sink = &.{ 0, -std.math.inf(f32) } } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 17, .sink = &.{ 0, -std.math.inf(f32) } } },
    }, .{ .hkv = 1, .g = 2, .d = 32 });
    try runCases(86, 344, &.{.{
        .prefill = true,
        .seqs = &.{ .{ 3, 4033 }, .{ 1, 4032 }, .{ 0, 0 }, .{ 1, 4031 } },
        .padding = 1,
        .poison = .both,
        .poison_value = -std.math.inf(f32),
        .opts = .{ .sliding_window = 49 },
    }}, .{ .hkv = 1, .g = 1, .d = 32, .page = 48 });
}

test "tcl paged attention runs on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    inline for (.{ 16, 320 }) |max_pages| {
        const cases = if (max_pages == 16) [_]TestCase{
            .{ .prefill = true, .seqs = &.{ .{ 37, 200 }, .{ 1, 77 }, .{ 20, 20 }, .{ 0, 0 } } },
            .{ .prefill = false, .seqs = &.{ .{ 1, 250 }, .{ 1, 3 }, .{ 1, 64 }, .{ 1, 129 } } },
        } else [_]TestCase{
            .{ .prefill = true, .seqs = &.{ .{ 37, 4500 }, .{ 1, 77 }, .{ 70, 70 }, .{ 0, 0 } } },
            .{ .prefill = false, .seqs = &.{ .{ 1, 5000 }, .{ 1, 3 }, .{ 1, 4097 }, .{ 1, 129 } } },
        };
        try runCases(max_pages, 2 * max_pages, &cases, .{});
    }
}

test "tcl paged attention options and inactive queries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const sinks = [_]f32{ -std.math.inf(f32), -5, 0, 2, 8, -1, 1, 20 };
    const disabled: [8]f32 = @splat(-std.math.inf(f32));
    const mixed = [4][2]i32{ .{ 37, 200 }, .{ 0, 0 }, .{ 1, 77 }, .{ 20, 20 } };
    const cases = [_]TestCase{
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .sliding_window = 17, .scale = 0.2, .sink = &sinks } },
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .is_causal = false, .sliding_window = 17, .scale = 0.2, .sink = &sinks } },
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .is_causal = false, .sliding_window = 0 } },
        .{ .prefill = true, .seqs = &mixed, .padding = 5, .opts = .{ .sliding_window = 1, .sink = &disabled } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 73 }, .{ 1, 1 }, .{ 0, 17 } }, .padding = 2, .opts = .{ .sink = &sinks } },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 4 },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 17 })), .mask_all = true, .opts = .{ .sink = &sinks } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 73 }, .{ 1, 20 }, .{ 0, 17 } }, .padding = 2, .opts = .{ .is_causal = false, .sliding_window = 17, .scale = 0.2, .sink = &sinks } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 251 }, .{ 0, 73 }, .{ 1, 20 }, .{ 0, 17 } }, .padding = 2, .opts = .{ .sliding_window = 1, .sink = &disabled } },
    };
    try runCases(16, 32, &cases, .{});
}

test "tcl paged attention chunk boundaries on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = true, .seqs = &.{ .{ 37, 4097 }, .{ 0, 0 }, .{ 1, 4096 }, .{ 2, 4095 } }, .padding = 7, .opts = .{ .is_causal = false, .sliding_window = 33, .scale = 0.2, .sink = &.{ 0, 10 } } },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sliding_window = 17, .sink = &.{ -std.math.inf(f32), 0 } } },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 4 },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 4097 })), .mask_all = true, .opts = .{ .sink = &.{ -std.math.inf(f32), 0 } } },
    };
    try runCases(257, 514, &cases, .{ .hkv = 1, .g = 2, .d = 32 });
    try runCases(256, 512, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 0, 0 }, .{ 0, 0 } }, .padding = 2 }}, .{ .hkv = 1, .g = 1, .d = 32 });
    try runCases(86, 172, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 4079 }, .{ 1, 4080 }, .{ 1, 4081 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sliding_window = 49 } }}, .{ .hkv = 1, .g = 1, .d = 32, .page = 48 });
}

test "tcl paged attention preserves constant values across chunks" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = false, .seqs = &.{ .{ 1, 64 }, .{ 1, 65 }, .{ 1, 66 }, .{ 0, 0 } }, .padding = 1 },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1 },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1, .opts = .{ .sliding_window = 1, .sink = &.{0} } },
        .{ .prefill = true, .seqs = &.{ .{ 37, 4097 }, .{ 0, 0 }, .{ 1, 77 }, .{ 2, 2 } }, .padding = 3 },
    };
    try runCases(257, 514, &cases, .{ .hkv = 1, .g = 1, .d = 32, .uniform = true });
}

test "tcl paged attention chunked decode on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const cases = [_]TestCase{
        .{ .prefill = false, .seqs = &.{ .{ 1, 64 }, .{ 1, 65 }, .{ 1, 66 }, .{ 0, 0 } }, .padding = 1 },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4095 }, .{ 1, 4096 }, .{ 1, 4097 }, .{ 0, 0 } }, .padding = 1 },
    };
    try runCases(257, 514, &cases, .{ .hkv = 1, .g = 1, .d = 32 });
}

test "tcl paged attention hybrid decode on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(2049, 2101, &.{
        .{ .prefill = false, .seqs = &.{.{ 1, 300 }}, .poison = .both },
        .{ .prefill = false, .seqs = &.{.{ 1, 4097 }}, .poison = .both },
        .{ .prefill = false, .seqs = &.{.{ 1, 32784 }}, .poison = .both, .poison_value = std.math.inf(f32) },
        .{ .prefill = false, .seqs = &.{.{ 0, 0 }}, .padding = 1, .poison = .both },
        .{ .prefill = false, .seqs = &.{.{ 1, 17 }}, .mask_all = true, .poison = .both },
    }, .{ .batch = 1, .hkv = 1, .g = 2, .d = 32 });
    try runCases(2049, 2101, &.{.{ .prefill = false, .seqs = &.{.{ 1, 32784 }}, .poison = .both }}, .{ .batch = 1, .hkv = 1, .g = 2, .d = 32, .uniform_scores = true, .spikes = &.{ 4095, 4096, 12287, 12288, 32783 } });
}

test "tcl paged attention flash decode of many tokens on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const seqs = [_][2]i32{ .{ 1, 32784 }, .{ 1, 4097 }, .{ 1, 1 }, .{ 0, 0 } } ++ @as([12][2]i32, @splat(.{ 1, 300 }));
    try runCases(2049, 2600, &.{
        .{ .prefill = false, .seqs = &seqs, .padding = 1, .poison = .both },
        .{ .prefill = false, .seqs = &seqs, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 1024 } },
        .{ .prefill = false, .seqs = &seqs, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 5000, .sink = &.{ 0, -std.math.inf(f32) } } },
    }, .{ .batch = 16, .hkv = 1, .g = 2, .d = 32 });
    try runCases(2049, 2700, &.{
        .{ .prefill = true, .seqs = &.{ .{ 37, 32784 }, .{ 5, 9000 } }, .padding = 2, .poison = .both, .opts = .{ .sliding_window = 1024 } },
        .{ .prefill = true, .seqs = &.{ .{ 70, 32784 }, .{ 0, 0 } }, .padding = 1, .poison = .both, .opts = .{ .sliding_window = 3000 } },
    }, .{ .batch = 2, .hkv = 1, .g = 2, .d = 32 });
}

test "tcl paged attention uniform probabilities on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    try runCases(257, 514, &.{.{ .prefill = false, .seqs = &.{ .{ 1, 64 }, .{ 1, 65 }, .{ 1, 66 }, .{ 0, 0 } }, .padding = 1 }}, .{ .hkv = 1, .g = 1, .d = 32, .uniform_scores = true });
}

fn runCases(comptime max_pages: usize, comptime num_pages: usize, cases: []const TestCase, comptime dims: TestDims) !void {
    const platform = zml.testing.env();
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const hkv = dims.hkv;
    const g = dims.g;
    const d = dims.d;
    const page = dims.page;
    const batch = dims.batch;
    var prng: std.Random.DefaultPrng = .init(7);
    const r = prng.random();
    const kc = try allocator.alloc(bf16, num_pages * page * hkv * d);
    defer allocator.free(kc);
    const vc = try allocator.alloc(bf16, num_pages * page * hkv * d);
    defer allocator.free(vc);
    const k_t: Tensor = .init(.{ .page = num_pages, .k_chunk = page, .hkv = hkv, .hd = d }, dims.dtype);

    for (cases) |case| {
        var tokens: i64 = case.padding;
        for (case.seqs[0..batch]) |s| tokens += s[0];
        const params: paged.Parameters = .init(.{ .batch_size = batch, .max_num_pages = max_pages, .max_seqlen_q = 128, .is_prefill = case.prefill });
        const q_t: Tensor = .init(.{ .b = tokens, .hkv = hkv, .hg = g, .hd = d }, dims.dtype);
        const Mod = struct {
            pub fn forward(p: paged.Parameters, q: Tensor, k: Tensor, v: Tensor, opts: AttentionOptions) Tensor {
                return paged.pagedAttention(p, q, k, v, opts);
            }
        };
        const opts: AttentionOptions = .{
            .mask = .{ .standard = .{
                .causal = case.opts.is_causal,
                .sliding_window = if (case.opts.sliding_window > 0) @intCast(case.opts.sliding_window) else null,
            } },
            .scale = case.opts.scale,
            .sink = if (case.opts.sink != null) Tensor.init(.{ .h = hkv * g }, .f32) else null,
        };
        const v_t: Tensor = .init(k_t.shape(), dims.dtype);
        var exe = try zml.module.compile(allocator, io, Mod.forward, .{ params, q_t, k_t, v_t, opts }, platform, .{});
        defer exe.deinit();

        const q = try allocator.alloc(bf16, @intCast(tokens * hkv * g * d));
        defer allocator.free(q);
        for (q) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        var table: [batch][max_pages]i32 = @splat(@splat(case.padding_page));
        var seq_lens: [batch]i32 = undefined;
        var starts: [batch + 1]i32 = undefined;
        starts[0] = 0;
        var next_page: i32 = 0;
        for (case.seqs[0..batch], 0..) |s, seq| {
            seq_lens[seq] = s[1];
            starts[seq + 1] = starts[seq] + s[0];
            if (!case.mask_all) {
                for (0..@intCast(std.math.divCeil(i32, s[1], page) catch unreachable)) |p| {
                    table[seq][p] = @mod(next_page * 7, @as(i32, num_pages));
                    next_page += 1;
                }
            }
        }

        for (kc) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        for (vc, 0..) |*v, i| v.* = .fromF32(if (dims.uniform) @as(f32, @floatFromInt(i % d)) / d else r.floatNorm(f32));
        if (dims.spikes.len > 0) {
            for (case.seqs[0..batch], 0..) |seq, row| {
                for (0..@intCast(seq[1])) |key| {
                    const slot: usize = @intCast(table[row][key / page] * @as(i32, page) + @as(i32, @intCast(key % page)));
                    const spike = std.mem.indexOfScalar(usize, dims.spikes, key) != null;
                    @memset(vc[slot * hkv * d ..][0 .. hkv * d], bf16.fromF32(if (spike) 32768 else 0));
                }
            }
        }
        if (case.poison != .none) {
            const live = try allocator.alloc(bool, num_pages * page);
            defer allocator.free(live);
            @memset(live, false);
            for (case.seqs[0..batch], 0..) |s, seq| {
                if (s[0] == 0) continue;
                for (0..@intCast(s[1])) |key| {
                    const physical = table[seq][key / page];
                    if (physical < 0 or physical >= num_pages) continue;
                    live[@as(usize, @intCast(physical)) * page + key % page] = true;
                }
            }
            const poison = bf16.fromF32(case.poison_value);
            for (live, 0..) |valid, slot| {
                if (valid) continue;
                const start = slot * hkv * d;
                if (case.poison == .k or case.poison == .both) @memset(kc[start..][0 .. hkv * d], poison);
                if (case.poison == .v or case.poison == .both) @memset(vc[start..][0 .. hkv * d], poison);
            }
        }
        var bk = try testBuffer(platform, k_t.shape(), kc);
        defer bk.deinit();
        var bv = try testBuffer(platform, k_t.shape(), vc);
        defer bv.deinit();
        var bq = try testBuffer(platform, q_t.shape(), q);
        defer bq.deinit();
        var bp: zml.Bufferized(paged.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(&table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(&seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(&starts)),
        };
        defer zml.Buffer.deinitAll(paged.Parameters, &bp);
        var opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .standard = {} },
            .sink = if (case.opts.sink) |s| try .fromBytes(io, platform, opts.sink.?.shape(), std.mem.sliceAsBytes(s)) else null,
        };
        defer zml.Buffer.deinitAll(AttentionOptions, &opts_d);
        var result = try exe.eval(allocator, io, .{ bp, bq, bk, bv, opts_d });
        defer result.deinit();
        const host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);
        const expected = try attention_test.reference(
            allocator,
            .initConst(q_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(q)),
            .initConst(k_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(kc)),
            .initConst(k_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(vc)),
            @as([*]const i32, @ptrCast(&table))[0 .. batch * max_pages],
            &seq_lens,
            &starts,
            case.opts,
        );
        defer expected.free(allocator);
        try std.testing.expectEqual(dims.dtype, host.shape.dtype());
        attention_test.expectClose(expected, host) catch |err| {
            std.log.err("TCL attention fixture: {any}", .{case});
            return err;
        };
        const active_elements = if (case.mask_all) 0 else @as(usize, @intCast(starts[batch])) * hkv * g * d;
        for (active_elements..@intCast(tokens * hkv * g * d)) |index| try std.testing.expectEqual(@as(f32, 0), attention_test.floatAt(host, index));
        for (case.seqs[0..batch], 0..) |seq, index| {
            const empty_queries: usize = @intCast(@max(0, seq[0] - seq[1]));
            const begin: usize = @as(usize, @intCast(starts[index])) * hkv * g * d;
            for (begin..begin + empty_queries * hkv * g * d) |element| try std.testing.expectEqual(@as(f32, 0), attention_test.floatAt(host, element));
        }
    }
}

fn testBuffer(platform: *const zml.Platform, shape: zml.Shape, values: []const zml.floats.BFloat16) !zml.Buffer {
    const slice = try zml.Slice.alloc(std.testing.allocator, shape);
    defer slice.free(std.testing.allocator);
    switch (shape.dtype()) {
        .bf16 => @memcpy(slice.items(zml.floats.BFloat16), values),
        .f16 => for (slice.items(f16), values) |*out, value| {
            out.* = @floatCast(value.toF32());
        },
        .f32 => for (slice.items(f32), values) |*out, value| {
            out.* = value.toF32();
        },
        else => unreachable,
    }
    return .fromBytes(std.testing.io, platform, shape, slice.bytes);
}

test "paged attention host reference sparse duplicates sentinels and qlen exceeding seq_len" {
    const bf16 = zml.floats.BFloat16;
    const queries: [3]bf16 = @splat(.fromF32(0));
    const keys: [2]bf16 = @splat(.fromF32(0));
    const values = [_]bf16{ .fromF32(2), .fromF32(4) };
    const q = zml.Slice.initConst(.init(.{ .b = 3, .hkv = 1, .hg = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&queries));
    const k = zml.Slice.initConst(.init(.{ .page = 1, .k_chunk = 2, .hkv = 1, .hd = 1 }, .bf16), std.mem.sliceAsBytes(&keys));
    const v = zml.Slice.initConst(k.shape, std.mem.sliceAsBytes(&values));
    // 3 active queries for a 2-key sequence (`qlen > seq_len`): row 0 has duplicates + OOB,
    // row 1 has negative sentinels + valid tail, row 2 is all invalid.
    const indices = [_]i32{
        0,  0,  1,  2,
        -4, -3, -1, 1,
        -1, -2, -9, std.math.maxInt(i32),
    };
    const res = try attention_test.reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 3 }, .{
        .indices = &indices,
        .topk = 4,
    });
    defer res.free(std.testing.allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 8.0 / 3.0), res.constItems(f32)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), res.constItems(f32)[1], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), res.constItems(f32)[2]);

    const with_sink = try attention_test.reference(std.testing.allocator, q, k, v, &.{0}, &.{2}, &.{ 0, 3 }, .{
        .indices = &indices,
        .topk = 4,
        .sink = &.{0},
    });
    defer with_sink.free(std.testing.allocator);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), with_sink.constItems(f32)[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), with_sink.constItems(f32)[1], 1e-6);
    try std.testing.expectEqual(@as(f32, 0.0), with_sink.constItems(f32)[2]);
}

test "tcl sparse paged attention emits single-block head-tail and multi-chunk kernels" {
    try std.testing.expectEqual(SparseKeyPlan{ .a = 64, .nc = 1, .ck = 64, .kt = 0 }, sparseKeyPlan(17));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 2048, .nc = 1, .ck = 2048, .kt = 0 }, sparseKeyPlan(2048));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 2112, .nc = 1, .ck = 2048, .kt = 64 }, sparseKeyPlan(2051));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 4096, .nc = 2, .ck = 2048, .kt = 0 }, sparseKeyPlan(3200));
    try std.testing.expectEqual(SparseKeyPlan{ .a = 4160, .nc = 2, .ck = 2048, .kt = 64 }, sparseKeyPlan(4100));

    const configs = [_]SparseCfg{
        .{ .t = 2, .tg = 2, .s = 2, .ap = 16, .raw_ap = 12, .a = 64, .nc = 1, .ck = 64, .kt = 0, .hkv = 2, .g = 4, .d = 64, .pages = 16, .valid_pages = 16, .pg = 16, .scale = 0.125, .use_sink = false },
        .{ .t = 1, .tg = 1, .s = 1, .ap = 256, .raw_ap = 250, .a = 2112, .nc = 1, .ck = 2048, .kt = 64, .hkv = 2, .g = 8, .d = 256, .pages = 512, .valid_pages = 512, .pg = 16, .scale = 0.0625, .use_sink = true },
        .{ .t = 1, .tg = 1, .s = 1, .ap = 8, .raw_ap = 2, .a = 64, .nc = 1, .ck = 64, .kt = 0, .hkv = 1, .g = 2, .d = 16, .pages = 8, .valid_pages = 5, .pg = 16, .scale = 0.25, .use_sink = true },
        .{ .t = 4, .tg = 2, .s = 1, .ap = 16, .raw_ap = 5, .a = 4160, .nc = 2, .ck = 2048, .kt = 64, .hkv = 1, .g = 4, .d = 32, .pages = 16, .valid_pages = 16, .pg = 48, .scale = 0.1767767, .use_sink = true },
    };
    for (configs) |cfg| {
        const ir = try Sparse.emit(std.testing.allocator, cfg);
        defer std.testing.allocator.free(ir);
        const expected_dpe: usize = if (cfg.nc == 1 and cfg.kt == 0) 2 else if (cfg.kt > 0) 4 else 2;
        try std.testing.expectEqual(expected_dpe, std.mem.count(u8, ir, "\"tcl.dpe\""));
        try std.testing.expect(std.mem.indexOf(u8, ir, "tcl.fusible") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "propagate_sparse_axis_from_op = \"None\"") != null);
        const expect_hint = if (cfg.tg * cfg.hkv * cfg.g * cfg.d < 256) "DefaultWithMaxNumUniqueShapes" else "ForLlmModelIOBound";
        try std.testing.expect(std.mem.indexOf(u8, ir, expect_hint) != null);
        const has_loop = (cfg.t > cfg.tg) or (cfg.nc > 1);
        try std.testing.expectEqual(has_loop, std.mem.indexOf(u8, ir, "\"tcl.graph.for\"") != null);
        if (cfg.pg == 48) {
            try std.testing.expect(std.mem.indexOf(u8, ir, "#tcl.ve_opcode<\"mul_q31\">") != null);
        }
    }
}

const SparsePattern = enum {
    mixed_holes_dups,
    all_invalid,
    tail_and_holes,
    tail_only_spike,
};

const SparseTestCase = struct {
    prefill: bool,
    seqs: []const [2]i32,
    padding: i64 = 0,
    topk: usize = 65,
    transposed_indices: bool = false,
    pattern: SparsePattern = .mixed_holes_dups,
    padding_page: i32 = -1,
    mask_all_pages: bool = false,
    poison_inactive_q: bool = true,
    poison_cache: enum { none, k, v, both } = .both,
    poison_value: f32 = std.math.nan(f32),
    scale: ?f32 = null,
    sink: ?[]const f32 = null,
};

fn fillSparseIndices(indices: []i32, case: SparseTestCase, starts: []const i32, seq_lens: []const i32, batch: usize, r: std.Random) void {
    const sentinels = [_]i32{ -1, -2, -3, -4, -9, std.math.minInt(i32) };
    @memset(indices, -1);
    const active_tokens: usize = @intCast(starts[batch]);
    // Put deceptive valid-looking indices on inactive padding rows to verify they are masked to 0.
    for (active_tokens * case.topk..indices.len) |idx| {
        indices[idx] = @intCast(idx % 5);
    }
    for (0..batch) |seq| {
        const len = seq_lens[seq];
        for (@intCast(starts[seq])..@intCast(starts[seq + 1])) |tok| {
            const row = indices[tok * case.topk ..][0..case.topk];
            for (row, 0..) |*slot, j| slot.* = sentinels[(tok + j) % sentinels.len];
            switch (case.pattern) {
                .all_invalid => {
                    if (case.topk >= 2) row[case.topk / 2] = @max(0, len) + @as(i32, @intCast(tok % 3));
                    if (case.topk >= 4) row[case.topk - 1] = std.math.maxInt(i32);
                },
                .tail_only_spike => {
                    if (len > 0) {
                        row[case.topk - 1] = len - 1;
                    }
                },
                .tail_and_holes => {
                    if (len <= 0) continue;
                    for (0..case.topk) |j| {
                        if (j >= case.topk - 3) {
                            // Qwen4-style tail entries (`2048..2051`) always populated with boundary/recent keys.
                            const tail_id = j - (case.topk - 3);
                            row[j] = switch (tail_id) {
                                0 => 0,
                                1 => @divTrunc(len, 2),
                                else => len - 1,
                            };
                        } else if ((j + tok) % 5 == 0) {
                            row[j] = sentinels[(j + tok) % sentinels.len];
                        } else if ((j + tok) % 17 == 1) {
                            row[j] = len + @as(i32, @intCast(j % 7));
                        } else {
                            row[j] = r.intRangeLessThan(i32, 0, len);
                        }
                    }
                },
                .mixed_holes_dups => {
                    if (len <= 0) continue;
                    for (0..case.topk) |j| {
                        if (j == case.topk - 1) {
                            row[j] = len - 1;
                        } else if (j < 3) {
                            // Explicit duplicate indices at slots 0, 1, 2.
                            row[j] = @mod(@as(i32, @intCast(tok * 7)), len);
                        } else if ((j + tok) % 4 == 0) {
                            row[j] = sentinels[(j + tok) % sentinels.len];
                        } else if ((j + tok) % 7 == 0) {
                            row[j] = len + @as(i32, @intCast(j));
                        } else {
                            row[j] = r.intRangeLessThan(i32, 0, len);
                        }
                    }
                },
            }
        }
    }
}

fn runSparseCases(comptime max_pages: usize, comptime num_pages: usize, cases: []const SparseTestCase, comptime dims: TestDims) !void {
    const platform = zml.testing.env();
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const bf16 = zml.floats.BFloat16;
    const hkv = dims.hkv;
    const g = dims.g;
    const d = dims.d;
    const page = dims.page;
    const batch = dims.batch;
    var prng: std.Random.DefaultPrng = .init(19);
    const r = prng.random();
    const kc = try allocator.alloc(bf16, num_pages * page * hkv * d);
    defer allocator.free(kc);
    const vc = try allocator.alloc(bf16, num_pages * page * hkv * d);
    defer allocator.free(vc);
    const k_t: Tensor = .init(.{ .page = num_pages, .k_chunk = page, .hkv = hkv, .hd = d }, dims.dtype);

    for (cases) |case| {
        var tokens: i64 = case.padding;
        for (case.seqs[0..batch]) |s| tokens += s[0];
        const params: paged.Parameters = .init(.{ .batch_size = batch, .max_num_pages = max_pages, .max_seqlen_q = 128, .is_prefill = case.prefill });
        const q_t: Tensor = .init(.{ .b = tokens, .hkv = hkv, .hg = g, .hd = d }, dims.dtype);
        const idx_shape: zml.Shape = if (case.transposed_indices)
            .init(.{ .topk = case.topk, .b = tokens }, .i32)
        else
            .init(.{ .b = tokens, .topk = case.topk }, .i32);
        const Mod = struct {
            pub fn forward(p: paged.Parameters, q_in: Tensor, k_in: Tensor, v_in: Tensor, opts_in: AttentionOptions) Tensor {
                return paged.pagedAttention(p, q_in, k_in, v_in, opts_in);
            }
        };
        const opts: AttentionOptions = .{
            .mask = .{ .indices = Tensor.fromShape(idx_shape) },
            .scale = case.scale,
            .sink = if (case.sink != null) Tensor.init(.{ .h = hkv * g }, .f32) else null,
        };
        const v_t: Tensor = .init(k_t.shape(), dims.dtype);
        var exe = try zml.module.compile(allocator, io, Mod.forward, .{ params, q_t, k_t, v_t, opts }, platform, .{});
        defer exe.deinit();

        var table: [batch][max_pages]i32 = @splat(@splat(case.padding_page));
        var seq_lens: [batch]i32 = undefined;
        var starts: [batch + 1]i32 = undefined;
        starts[0] = 0;
        var next_page: i32 = 0;
        for (case.seqs[0..batch], 0..) |s, seq| {
            seq_lens[seq] = s[1];
            starts[seq + 1] = starts[seq] + s[0];
            if (!case.mask_all_pages and s[1] > 0) {
                for (0..@intCast(std.math.divCeil(i32, s[1], page) catch unreachable)) |p| {
                    table[seq][p] = @mod(next_page * 7 + 3, @as(i32, num_pages));
                    next_page += 1;
                }
            }
        }

        const q = try allocator.alloc(bf16, @intCast(tokens * hkv * g * d));
        defer allocator.free(q);
        const active_q_elems = @as(usize, @intCast(starts[batch])) * hkv * g * d;
        for (q[0..active_q_elems]) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        for (q[active_q_elems..]) |*v| v.* = .fromF32(if (case.poison_inactive_q) case.poison_value else r.floatNorm(f32));

        const indices_rm = try allocator.alloc(i32, @intCast(tokens * @as(i64, @intCast(case.topk))));
        defer allocator.free(indices_rm);
        fillSparseIndices(indices_rm, case, &starts, &seq_lens, batch, r);

        const indices_buf = try allocator.alloc(i32, indices_rm.len);
        defer allocator.free(indices_buf);
        if (case.transposed_indices) {
            const tok_u: usize = @intCast(tokens);
            for (0..tok_u) |t_i| for (0..case.topk) |k_i| {
                indices_buf[k_i * tok_u + t_i] = indices_rm[t_i * case.topk + k_i];
            };
        } else {
            @memcpy(indices_buf, indices_rm);
        }

        for (kc) |*v| v.* = .fromF32(if (dims.uniform or dims.uniform_scores) 0 else r.floatNorm(f32));
        for (vc, 0..) |*v, i| v.* = .fromF32(if (dims.uniform) @as(f32, @floatFromInt(i % d)) / d else r.floatNorm(f32));
        if (dims.spikes.len > 0) {
            for (case.seqs[0..batch], 0..) |seq, row| {
                if (seq[1] <= 0) continue;
                for (0..@intCast(seq[1])) |key| {
                    const phys = table[row][key / page];
                    if (phys < 0 or phys >= num_pages) continue;
                    const slot: usize = @intCast(phys * @as(i32, page) + @as(i32, @intCast(key % page)));
                    const spike = std.mem.indexOfScalar(usize, dims.spikes, key) != null;
                    @memset(vc[slot * hkv * d ..][0 .. hkv * d], bf16.fromF32(if (spike) 512 else -4));
                }
            }
        }
        if (case.poison_cache != .none) {
            const live = try allocator.alloc(bool, num_pages * page);
            defer allocator.free(live);
            @memset(live, false);
            for (case.seqs[0..batch], 0..) |s, seq| {
                if (s[0] == 0 or s[1] <= 0) continue;
                for (0..@intCast(s[1])) |key| {
                    const physical = table[seq][key / page];
                    if (physical < 0 or physical >= num_pages) continue;
                    live[@as(usize, @intCast(physical)) * page + key % page] = true;
                }
            }
            const poison = bf16.fromF32(case.poison_value);
            for (live, 0..) |valid, slot| {
                if (valid) continue;
                const start = slot * hkv * d;
                if (case.poison_cache == .k or case.poison_cache == .both) @memset(kc[start..][0 .. hkv * d], poison);
                if (case.poison_cache == .v or case.poison_cache == .both) @memset(vc[start..][0 .. hkv * d], poison);
            }
        }

        var bk = try testBuffer(platform, k_t.shape(), kc);
        defer bk.deinit();
        var bv = try testBuffer(platform, k_t.shape(), vc);
        defer bv.deinit();
        var bq = try testBuffer(platform, q_t.shape(), q);
        defer bq.deinit();
        var bp: zml.Bufferized(paged.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(&table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(&seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(&starts)),
        };
        defer zml.Buffer.deinitAll(paged.Parameters, &bp);
        var opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .indices = try .fromBytes(io, platform, idx_shape, std.mem.sliceAsBytes(indices_buf)) },
            .sink = if (case.sink) |s| try .fromBytes(io, platform, opts.sink.?.shape(), std.mem.sliceAsBytes(s)) else null,
        };
        defer zml.Buffer.deinitAll(AttentionOptions, &opts_d);

        var result = try exe.eval(allocator, io, .{ bp, bq, bk, bv, opts_d });
        defer result.deinit();
        const host = try result.toSliceAlloc(allocator, io);
        defer host.free(allocator);

        const expected = try attention_test.reference(
            allocator,
            .initConst(q_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(q)),
            .initConst(k_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(kc)),
            .initConst(k_t.shape().withDtype(.bf16), std.mem.sliceAsBytes(vc)),
            @as([*]const i32, @ptrCast(&table))[0 .. batch * max_pages],
            &seq_lens,
            &starts,
            .{
                .scale = case.scale,
                .sink = case.sink,
                .indices = indices_rm,
                .topk = case.topk,
            },
        );
        defer expected.free(allocator);
        try std.testing.expectEqual(dims.dtype, host.shape.dtype());
        attention_test.expectClose(expected, host) catch |err| {
            std.log.err("TCL sparse attention fixture: {any}", .{case});
            return err;
        };
        for (active_q_elems..@intCast(tokens * hkv * g * d)) |index| {
            try std.testing.expectEqual(@as(f32, 0), attention_test.floatAt(host, index));
        }
    }
}

test "tcl sparse paged attention decode prefill sentinels transposed and poisoned NaN on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    const sinks = [_]f32{ -std.math.inf(f32), -3.0, 0.0, 2.5, 6.0, -1.0, 1.0, 12.0 };
    const disabled: [8]f32 = @splat(-std.math.inf(f32));

    // Single-row decode, multi-row ragged decode, transposed `{.topk, .b}`, maxInt(i32) unused pages,
    // all-invalid rows (no sink, finite sink, -inf sink), and all-inactive batch (`trips == 0`).
    try runSparseCases(9, 24, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 97 }, .{ 0, 19 }, .{ 1, 1 }, .{ 1, 65 } }, .padding = 2, .topk = 37, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &.{ .{ 1, 97 }, .{ 0, 0 }, .{ 1, 33 }, .{ 1, 17 } }, .padding = 1, .topk = 65, .transposed_indices = true, .padding_page = std.math.maxInt(i32), .sink = &sinks },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 1, .topk = 41, .pattern = .all_invalid, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 1, .topk = 41, .pattern = .all_invalid, .padding_page = std.math.maxInt(i32), .sink = &sinks },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 1, .topk = 41, .pattern = .all_invalid, .padding_page = std.math.maxInt(i32), .sink = &disabled },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 1, 45 })), .padding = 2, .topk = 65, .mask_all_pages = true, .padding_page = std.math.maxInt(i32), .sink = &sinks },
        .{ .prefill = false, .seqs = &@as([4][2]i32, @splat(.{ 0, 0 })), .padding = 5, .topk = 65 },
    }, .{});

    // Ragged multi-sequence prefill, including `qlen > seq_len` (`.{ 6, 3 }`), inactive leading/middle sequences,
    // Inf-poisoned caches/queries, and custom scale.
    const ragged = [4][2]i32{ .{ 0, 17 }, .{ 19, 110 }, .{ 0, 0 }, .{ 6, 3 } };
    try runSparseCases(9, 24, &.{
        .{ .prefill = true, .seqs = &ragged, .padding = 5, .topk = 73, .padding_page = std.math.maxInt(i32), .scale = 0.2 },
        .{ .prefill = true, .seqs = &ragged, .padding = 5, .topk = 73, .transposed_indices = true, .padding_page = std.math.maxInt(i32), .poison_value = std.math.inf(f32), .sink = &sinks },
    }, .{});

    // Dtype boundaries (.f16, .f32) and single-sequence minimal table (`S == 1`, `raw_ap == 2`).
    inline for (.{ .f16, .f32 }) |dtype| {
        try runSparseCases(2, 5, &.{
            .{ .prefill = false, .seqs = &.{.{ 1, 19 }}, .topk = 17, .padding_page = std.math.maxInt(i32), .sink = &.{ 0.0, -std.math.inf(f32) } },
        }, .{ .batch = 1, .hkv = 1, .g = 2, .d = 8, .dtype = dtype });
    }
}

test "tcl sparse paged attention qwen4 topk 2051 non-pow2 hg 6 and page_size 48 on furiosa" {
    if (zml.testing.env().target != .furiosa) return error.SkipZigTest;
    // Qwen4 `topk = 2051` (`2048 + 3`) across decode and ragged prefill, including a tail-only spike at slot 2050.
    const qwen_sinks = [_]f32{ -std.math.inf(f32), 0.0, 1.5, -2.0 };
    try runSparseCases(200, 260, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 3100 }, .{ 1, 17 }, .{ 0, 0 } }, .padding = 1, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &qwen_sinks },
        .{ .prefill = true, .seqs = &.{ .{ 5, 3100 }, .{ 0, 20 }, .{ 3, 2500 } }, .padding = 2, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32) },
    }, .{ .batch = 3, .hkv = 2, .g = 2, .d = 64 });
    try runSparseCases(200, 260, &.{
        .{ .prefill = false, .seqs = &.{.{ 1, 3100 }}, .topk = 2051, .pattern = .tail_only_spike, .padding_page = std.math.maxInt(i32) },
    }, .{ .batch = 1, .hkv = 1, .g = 2, .d = 64, .uniform_scores = true, .spikes = &.{3099} });

    // Exact Qwen4 TP=1 head geometry (`hkv = 2, hg = 8, hd = 256` = 4096 bf16 elements / query row,
    // exercising the staged 16 KiB `token_active` broadcast) for single-token decode and prefill.
    const qwen_tp1_sinks: [16]f32 = .{ -std.math.inf(f32), 0.0, 1.5, -2.0, 0.5, -1.0, 2.0, -0.5, 0.25, -3.0, 1.0, 0.0, -std.math.inf(f32), 0.75, -1.5, 2.5 };
    try runSparseCases(200, 260, &.{
        .{ .prefill = false, .seqs = &.{.{ 1, 3100 }}, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &qwen_tp1_sinks },
        .{ .prefill = true, .seqs = &.{.{ 3, 3100 }}, .padding = 1, .topk = 2051, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &qwen_tp1_sinks },
    }, .{ .batch = 1, .hkv = 2, .g = 8, .d = 256 });

    // Multi-chunk `topk = 3100` (`NC = 2` inner loop) and `topk = 4100` (`NC = 2` loop + `KT = 64` tail).
    try runSparseCases(260, 300, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 4100 }, .{ 1, 19 } }, .padding = 1, .topk = 3100, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = false, .seqs = &.{ .{ 1, 4100 }, .{ 1, 19 } }, .padding = 1, .topk = 4100, .pattern = .tail_and_holes, .padding_page = std.math.maxInt(i32), .sink = &.{ 0.0, -1.0 } },
    }, .{ .batch = 2, .hkv = 1, .g = 2, .d = 32 });

    // Non-power-of-two query group `hg = 6` (padded to 8, sliced back to 6).
    const hg6_sinks: [12]f32 = .{ 0.0, -std.math.inf(f32), 1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 0.0, -0.5, 4.0, -std.math.inf(f32) };
    try runSparseCases(12, 24, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 130 }, .{ 0, 15 }, .{ 1, 49 } }, .padding = 1, .topk = 97, .padding_page = std.math.maxInt(i32), .sink = &hg6_sinks },
        .{ .prefill = true, .seqs = &.{ .{ 7, 130 }, .{ 0, 0 }, .{ 3, 2 } }, .padding = 2, .topk = 65, .padding_page = std.math.maxInt(i32), .sink = &hg6_sinks },
    }, .{ .batch = 3, .hkv = 2, .g = 6, .d = 64 });

    // Non-power-of-two `page_size = 48` (exact `mul_q31` + remainder fixup across page boundaries 47/48/49/95/96).
    try runSparseCases(10, 20, &.{
        .{ .prefill = false, .seqs = &.{ .{ 1, 47 }, .{ 1, 48 }, .{ 1, 49 }, .{ 1, 241 } }, .padding = 1, .topk = 129, .padding_page = std.math.maxInt(i32) },
        .{ .prefill = true, .seqs = &.{ .{ 6, 241 }, .{ 0, 48 }, .{ 2, 96 }, .{ 1, 1 } }, .padding = 2, .topk = 97, .transposed_indices = true, .padding_page = std.math.maxInt(i32), .sink = &.{ 0.0, -std.math.inf(f32) } },
    }, .{ .batch = 4, .hkv = 1, .g = 2, .d = 32, .page = 48 });
}

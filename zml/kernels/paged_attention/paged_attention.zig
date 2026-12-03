const std = @import("std");

const stdx = @import("stdx");

const zml = @import("zml/core");
pub const AttentionMask = @import("zml/kernels/paged_attention/options").AttentionMask;
pub const AttentionOptions = @import("zml/kernels/paged_attention/options").AttentionOptions;
pub const cute = @import("zml/kernels/paged_attention/cute");
const metal = @import("zml/kernels/paged_attention/metal");
const tpu = @import("zml/kernels/paged_attention/mosaic_tpu");
const stablehlo = @import("zml/kernels/paged_attention/stablehlo");
pub const tcl = @import("zml/kernels/paged_attention/tcl");
const triton = @import("zml/kernels/paged_attention/triton");

const PagedAttention = @This();

test {
    std.testing.refAllDecls(Backend);
    std.testing.refAllDecls(Options);
    std.testing.refAllDecls(Parameters);
    std.testing.refAllDecls(KvCache);

    std.testing.refAllDecls(@This());
}

pub const Backend = enum {
    cute,
    triton,
    mosaic_tpu,
    metal,
    stablehlo,
    tcl,

    pub fn auto(platform: *const zml.Platform) Backend {
        return switch (platform.target) {
            .cuda => if (cute.isAvailable(platform)) .cute else .triton,
            .rocm => .triton,
            .oneapi => .triton,
            .tpu => .mosaic_tpu,
            .metal => .metal,
            .cpu => .stablehlo,
            .furiosa => .tcl,
            .neuron => stdx.debug.panic("Paged attention is not supported on {s} yet", .{@tagName(platform.target)}),
        };
    }

    pub fn isAvailable(backend: Backend, platform: *const zml.Platform) bool {
        return switch (backend) {
            .cute => cute.isAvailable(platform),
            .stablehlo => true,
            .tcl => platform.target == .furiosa,
            .triton => switch (platform.target) {
                .cuda, .rocm, .oneapi => true,
                .cpu, .tpu, .neuron, .metal, .furiosa => false,
            },
            .metal => platform.target == .metal,
            .mosaic_tpu => platform.target == .tpu,
        };
    }
};

pub const Options = union(Backend) {
    cute: cute.Options,
    triton: triton.paged.Options,
    mosaic_tpu: tpu.mosaic_tpu.Options,
    metal: metal.Options,
    stablehlo: stablehlo.Options,
    tcl: tcl.paged.Options,

    const Args = struct {
        backend: Backend,
        is_prefill: bool,
        batch_size: u32,
        batch_size_prefill: ?u32 = null,
        batch_size_decode: ?u32 = null,
        seq_len: u32,
        max_num_pages: u32,
        max_token_count: u32,
        num_heads: u32,
        num_kv_heads: u32,
        head_dim: u32,
        max_seqlen_q: u32,
    };

    pub fn fromBackend(args: Args) Options {
        return switch (args.backend) {
            .mosaic_tpu => .{
                .mosaic_tpu = .{
                    .is_prefill = args.is_prefill,
                    .batch_size = args.batch_size,
                    .max_num_pages = args.max_num_pages,
                    .max_seqlen_k = args.seq_len,
                    .max_token_count = args.max_token_count,
                    .num_heads = args.num_heads,
                    .num_kv_heads = args.num_kv_heads,
                    .head_dim = args.head_dim,
                },
            },
            inline .cute, .triton, .metal, .stablehlo, .tcl => |t| @unionInit(Options, @tagName(t), .{
                .batch_size = args.batch_size,
                .max_num_pages = args.max_num_pages,
                .max_seqlen_q = args.max_seqlen_q,
                .is_prefill = args.is_prefill,
            }),
        };
    }

    pub fn isPrefill(self: Options) bool {
        return switch (self) {
            inline else => |v| v.isPrefill(),
        };
    }

    pub fn maxNumPages(self: Options) usize {
        return switch (self) {
            inline else => |v| v.maxNumPages(),
        };
    }
};

pub const Parameters = union(Backend) {
    cute: cute.Parameters,
    triton: triton.paged.Parameters,
    mosaic_tpu: tpu.mosaic_tpu.Parameters,
    metal: metal.Parameters,
    stablehlo: stablehlo.Parameters,
    tcl: tcl.paged.Parameters,

    pub fn init(options_: Options) Parameters {
        return switch (options_) {
            inline else => |opts, backend| @unionInit(Parameters, @tagName(backend), .init(opts)),
        };
    }

    pub fn options(self: Parameters) Options {
        return switch (self) {
            inline else => |v, backend| @unionInit(Options, @tagName(backend), v.options()),
        };
    }

    pub fn allocationSize(self: Parameters) usize {
        return switch (self) {
            inline else => |v| v.allocationSize(),
        };
    }

    pub fn onMemory(self: Parameters, memory: zml.platform.Memory.Kind) Parameters {
        zml.Tensor.onMemoryAll(&self, memory);
        return self;
    }

    pub fn toMemory(self: Parameters, memory: zml.platform.Memory.Kind) Parameters {
        return zml.Tensor.toMemoryAll(self, memory);
    }
};

pub const KvCache = union(enum) {
    split: struct {
        k: zml.Tensor,
        v: zml.Tensor,
    },
    // TODO: rename `dense` to `fused`.
    dense: zml.Tensor,

    pub fn update(
        self: KvCache,
        new_k: zml.Tensor,
        new_v: zml.Tensor,
        slot_mapping: zml.Tensor,
        chunk_size: u32,
        backend: Backend,
    ) KvCache {
        const page_index, const offset = getPageAndOffsetFromSlotMapping(slot_mapping, chunk_size);

        const kv: KvCache = switch (self) {
            .split => |split| switch (backend) {
                .cute, .triton, .mosaic_tpu, .metal, .stablehlo, .tcl => .{
                    .split = .{
                        .k = split.k.scatterSlices(
                            .{ .page = page_index, .k_chunk = offset },
                            new_k,
                            .{ .update_fn = zml.Tensor.ScatterOpts.override, .indices_are_unique = false, .indices_are_sorted = false },
                        ).reuseBuffer(self.split.k),
                        .v = split.v.scatterSlices(
                            .{ .page = page_index, .k_chunk = offset },
                            new_v,
                            .{ .update_fn = zml.Tensor.ScatterOpts.override, .indices_are_unique = false, .indices_are_sorted = false },
                        ).reuseBuffer(self.split.v),
                    },
                },
            },
            .dense => @panic("TODO"),
        };

        return kv;
    }

    pub fn getPageAndOffsetFromSlotMapping(slot_mapping: zml.Tensor, page_size: u32) [2]zml.Tensor {
        const page_index = slot_mapping.divByConst(page_size);
        const offset = slot_mapping.remainder(.scalar(page_size, slot_mapping.dtype()));
        return .{ page_index, offset };
    }
};

pub const Partitioning = zml.ops.ManualPartitioning(Attention.forward);

pub fn pagedAttention(parameters: Parameters, q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, kv_cache: KvCache, opts: AttentionOptions, mesh: *const zml.Mesh, partitioning: Partitioning) zml.Tensor {
    _ = k;
    _ = v;
    const args: Attention = .{ .parameters = parameters, .q = q, .kv_cache = kv_cache, .opts = opts };
    return zml.ops.manualComputation(Attention.forward, args, q.shape(), mesh, partitioning);
}

const Attention = struct {
    parameters: Parameters,
    q: zml.Tensor,
    kv_cache: KvCache,
    opts: AttentionOptions,

    fn forward(args: @This(), _: zml.Shape) zml.Tensor {
        return switch (args.parameters) {
            .cute => |p| switch (args.kv_cache) {
                .split => |split| cute.pagedAttention(p, args.q, split.k, split.v, args.opts),
                .dense => @panic("CuTe paged attention requires split KV pages"),
            },
            .triton => |triton_parameters| switch (args.kv_cache) {
                .split => |split| triton.paged.pagedAttention(triton_parameters, args.q, split.k, split.v, args.opts),
                .dense => std.debug.panic("fused KV pages are only supported with the mosaic_tpu backend", .{}),
            },
            .mosaic_tpu => |mosaic_tpu_parameters| switch (args.kv_cache) {
                .split => std.debug.panic("split KV pages is not supported with the mosaic_tpu backend", .{}),
                .dense => tpu.mosaic_tpu.pagedAttention(mosaic_tpu_parameters, args.q, args.kv_cache.dense, args.opts),
            },
            .metal => |metal_parameters| switch (args.kv_cache) {
                .split => |split| metal.pagedAttention(metal_parameters, args.q, split.k, split.v, args.opts),
                .dense => std.debug.panic("fused KV pages are only supported with the mosaic_tpu backend", .{}),
            },
            .stablehlo => |params| switch (args.kv_cache) {
                .split => |split| stablehlo.pagedAttention(params, args.q, split.k, split.v, args.opts),
                .dense => std.debug.panic("fused KV pages are only supported with the mosaic_tpu backend", .{}),
            },
            .tcl => |params| switch (args.kv_cache) {
                .split => |split| tcl.paged.pagedAttention(params, args.q, split.k, split.v, args.opts),
                .dense => std.debug.panic("TCL paged attention takes separate K and V pages", .{}),
            },
        };
    }
};

test "Backend.auto selects mosaic_tpu on TPU" {
    const platform: zml.Platform = .{
        .arena = undefined,
        .target = .tpu,
        .pjrt_api = undefined,
        .pjrt_client = undefined,
        .state = zml.platform.State.init(.tpu),
        .devices = &.{},
        .memories = &.{},
        .physical_mesh = undefined,
        .replicated_mesh = undefined,
        .meshes = .empty,
        .io_impl = .threaded,
    };

    try std.testing.expectEqual(Backend.mosaic_tpu, Backend.auto(&platform));
}

test "Backend.auto selects triton on oneAPI" {
    const platform: zml.Platform = .{
        .arena = undefined,
        .target = .oneapi,
        .pjrt_api = undefined,
        .pjrt_client = undefined,
        .state = zml.platform.State.init(.oneapi),
        .devices = &.{},
        .memories = &.{},
        .physical_mesh = undefined,
        .replicated_mesh = undefined,
        .meshes = .empty,
        .io_impl = .threaded,
    };

    try std.testing.expectEqual(Backend.triton, Backend.auto(&platform));
}

test pagedAttention {
    const platform = zml.testing.env();
    const reference_backend: Backend = if (Backend.triton.isAvailable(platform))
        .triton
    else if (Backend.metal.isAvailable(platform))
        .stablehlo
    else
        return error.SkipZigTest;
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const num_pages = 64;
    const page_size = 16;
    const max_num_pages = 16;
    const prefill_token_count = 32;
    const num_prefill = 1;
    const num_decode = 6;
    const active_batch_size = num_prefill + num_decode;
    const batch_size = active_batch_size + 1;
    const query_token_count = prefill_token_count + num_decode;
    const dt: zml.DataType = .bf16;
    const tp = zml.testing.tpMesh();
    const num_kv_heads = tp.numPartitionsForLogicalAxis(.model);
    const partition = .{ .hkv = .model };
    const head_dims = [_]i64{ 32, 64, 128, 256, 512 };
    for (head_dims) |hd| {
        const tensors: struct { q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, kv_cache: KvCache } = .{
            .q = zml.Tensor.fromShape(.init(.{ .b = query_token_count, .hkv = num_kv_heads, .hg = 4, .hd = hd }, dt)).withPartitioning(tp, partition),
            .k = zml.Tensor.fromShape(.init(.{ .b = query_token_count, .hkv = num_kv_heads, .hd = hd }, dt)).withPartitioning(tp, partition),
            .v = zml.Tensor.fromShape(.init(.{ .b = query_token_count, .hkv = num_kv_heads, .hd = hd }, dt)).withPartitioning(tp, partition),
            .kv_cache = .{
                .split = .{
                    .k = zml.Tensor.fromShape(.init(.{ .page = num_pages, .k_chunk = page_size, .hkv = num_kv_heads, .hd = hd }, dt)).withPartitioning(tp, partition),
                    .v = zml.Tensor.fromShape(.init(.{ .page = num_pages, .k_chunk = page_size, .hkv = num_kv_heads, .hd = hd }, dt)).withPartitioning(tp, partition),
                },
            },
        };

        const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, tp };
        const rng_q = try platform.compileFn(allocator, io, zml.Tensor.Rng.normal, .{ tensors.q.shape(), .{} }, .{ .meshes = meshes });
        defer rng_q.deinit();
        const rng_k = try platform.compileFn(allocator, io, zml.Tensor.Rng.normal, .{ tensors.k.shape(), .{} }, .{ .meshes = meshes });
        defer rng_k.deinit();
        const rng_kv_cache = try platform.compileFn(allocator, io, zml.Tensor.Rng.normal, .{ tensors.kv_cache.split.k.shape(), .{} }, .{ .meshes = meshes });
        defer rng_kv_cache.deinit();

        const triton_options_args: Options.Args = .{
            .backend = .triton,
            .is_prefill = true,
            .batch_size = batch_size,
            .batch_size_prefill = num_prefill,
            .batch_size_decode = num_decode,
            .seq_len = max_num_pages * page_size,
            .max_num_pages = max_num_pages,
            .max_token_count = 16 * page_size,
            .num_heads = @intCast(tensors.q.dim(.hg) * tensors.q.dim(.hkv)),
            .num_kv_heads = @intCast(tensors.q.dim(.hkv)),
            .head_dim = @intCast(tensors.q.dim(.hd)),
            .max_seqlen_q = 16 * 2,
        };
        const triton_parameters: Parameters = .init(.fromBackend(triton_options_args));
        var q = try rng_q.eval(allocator, io, {});
        defer q.deinit();
        var new_k = try rng_k.eval(allocator, io, {});
        defer new_k.deinit();
        var new_v = try rng_k.eval(allocator, io, {});
        defer new_v.deinit();

        var kv_cache_d: zml.Bufferized(KvCache) = .{ .split = undefined };
        kv_cache_d.split.k = try rng_kv_cache.eval(allocator, io, .{});
        defer kv_cache_d.split.k.deinit();
        kv_cache_d.split.v = try rng_kv_cache.eval(allocator, io, .{});
        defer kv_cache_d.split.v.deinit();

        const block_table: [batch_size][max_num_pages]i32 = .{
            // prefilling pages 9-10
            .{ 0, 1, 9, 10, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
            // generation
            .{ 0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
            .{ 0, 1, 2, 3, 4, 6, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1 },
            .{ 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63 },
            .{ 0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
            .{ 0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
            .{ 0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
            .{ -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1 },
        };

        const seq_lens: [batch_size]i32 = .{
            4 * page_size,
            4 * page_size + 3,
            7 * page_size + 11,
            15 * page_size + 9,
            4 * page_size + 3,
            4 * page_size + 3,
            4 * page_size + 3,
            0,
        };

        const query_start_len: [batch_size + 1]i32 = .{ 0, 32, 33, 34, 35, 36, 37, 38, 38 };
        var triton_parameters_d: zml.Bufferized(Parameters) = .{ .triton = .{
            .block_table = try .fromBytes(io, platform, triton_parameters.triton.block_table.shape(), @ptrCast(&block_table)),
            .seq_lens = try .fromBytes(io, platform, triton_parameters.triton.seq_lens.shape(), @ptrCast(&seq_lens)),
            .query_start_len = try .fromBytes(io, platform, triton_parameters.triton.query_start_len.shape(), @ptrCast(&query_start_len)),
        } };
        defer zml.Buffer.deinitAll(Parameters, &triton_parameters_d);

        const all_backends = std.enums.values(Backend);
        // stablehlo ignores these options, mosaic_tpu requires a dense
        // KV cache instead of the split cache used by this test.
        const option_sensitive_backends = [_]Backend{ .triton, .cute, .metal, .tcl };
        const test_cases = [_]struct {
            name: []const u8,
            attention_options: AttentionOptions,
            backends: []const Backend,
        }{
            .{
                .name = "unbounded",
                .attention_options = .{ .mask = .{ .standard = .{} } },
                .backends = all_backends,
            },
            .{
                .name = "non_causal",
                .attention_options = .{ .mask = .{ .standard = .{ .causal = false } } },
                .backends = &option_sensitive_backends,
            },
            .{
                .name = "sliding_window",
                .attention_options = .{ .mask = .{ .standard = .{ .sliding_window = page_size } } },
                .backends = &option_sensitive_backends,
            },
        };

        for (test_cases) |test_case| {
            var results_per_backend: std.enums.EnumArray(Backend, ?zml.Slice) = .initFill(null);
            defer {
                for (std.enums.values(Backend)) |backend| {
                    if (results_per_backend.get(backend)) |slice| slice.free(allocator);
                }
            }

            for (test_case.backends) |backend| {
                if (!backend.isAvailable(platform)) {
                    std.log.warn("paged_attention backend {t} not available", .{backend});
                    continue;
                }
                std.log.warn("Testing paged_attention {s} with backend {t}", .{ test_case.name, backend });

                var backend_options_args = triton_options_args;
                backend_options_args.backend = backend;
                const parameters: Parameters = .init(.fromBackend(backend_options_args));

                const head_spec: zml.Sharding.Partitioning.Logical = .parse(.{ .hkv = .model });
                const partitioning: Partitioning = .{
                    .in_specs = .{
                        .parameters = try zml.ops.partitionSpecsAlloc(arena, parameters, .replicated),
                        .q = head_spec,
                        .kv_cache = .{ .split = .{ .k = head_spec, .v = head_spec } },
                        .opts = .{ .mask = .{ .standard = {} }, .sink = null },
                    },
                    .out_specs = head_spec,
                };

                const exe = try platform.compileFn(
                    allocator,
                    io,
                    pagedAttention,
                    .{ parameters, tensors.q, tensors.k, tensors.v, tensors.kv_cache, test_case.attention_options, tp, partitioning },
                    .{ .program_name = try std.fmt.allocPrint(arena, "paged_attention_{s}_{t}", .{ test_case.name, backend }), .meshes = meshes },
                );
                defer exe.deinit();

                const parameters_d: zml.Bufferized(Parameters) = switch (parameters) {
                    .triton => triton_parameters_d,
                    inline .cute, .metal, .mosaic_tpu, .stablehlo, .tcl => |_, t| @unionInit(zml.Bufferized(Parameters), @tagName(t), .{
                        .block_table = triton_parameters_d.triton.block_table,
                        .seq_lens = triton_parameters_d.triton.seq_lens,
                        .query_start_len = triton_parameters_d.triton.query_start_len,
                    }),
                };

                var output_d = try exe.eval(allocator, io, .{ parameters_d, q, new_k, new_v, kv_cache_d, .{ .mask = .{ .standard = {} }, .sink = null } });
                defer output_d.deinit();
                results_per_backend.set(backend, try output_d.toSliceAlloc(allocator, io));
            }

            const reference = results_per_backend.get(reference_backend) orelse {
                std.log.warn("test pagedAttention {s} has no {t} reference", .{ test_case.name, reference_backend });
                continue;
            };

            var num_failed: u32 = 0;
            for (std.enums.values(Backend)) |backend| {
                if (backend == reference_backend) continue;
                const output_h = results_per_backend.get(backend) orelse continue;

                const tolerance: zml.testing.CompareOpts = .{
                    .absolute_tolerance = 1e-2,
                    .relative_tolerance = 1e-2,
                    .epsilon_relative = 1e-6,
                };

                zml.testing.expectClose(io, reference, output_h, tolerance) catch |err| switch (err) {
                    error.TestUnexpectedResult => {
                        num_failed += 1;
                        std.log.err("test pagedAttention {s} failed on backend {t} against reference {t}", .{
                            test_case.name,
                            backend,
                            reference_backend,
                        });
                    },
                    else => |e| return e,
                };
            }

            if (num_failed > 0) return error.TestUnexpectedResult;
        }
    }
}

test "metal paged attention: decode BS=1,4,16 GQA and prefill BQ=64,16 with sinks, window, rel_bias, f16" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const tp = zml.testing.tpMesh();
    const meshes: []const *const zml.Mesh = &.{ platform.replicated_mesh, tp };

    const Oracle = struct {
        fn readElem(slice: zml.Slice, idx: usize) f64 {
            return switch (slice.shape.dtype()) {
                .bf16 => slice.items(zml.floats.BFloat16)[idx].toF32(),
                .f16 => @floatCast(slice.items(f16)[idx]),
                else => unreachable,
            };
        }

        fn check(
            alloc: std.mem.Allocator,
            q_h: zml.Slice,
            kc_h: zml.Slice,
            vc_h: zml.Slice,
            out_h: zml.Slice,
            block_table: []const i32,
            max_blocks: usize,
            seq_lens: []const i32,
            cu_q: []const i32,
            sinks_opt: ?[]const f32,
            rel_bias_opt: ?[]const f32,
            bias_extent: usize,
            causal: bool,
            sliding_window: ?u32,
        ) !void {
            const total_q: usize = @intCast(q_h.shape.dim(.b));
            const hkv: usize = @intCast(q_h.shape.dim(.hkv));
            const hg: usize = @intCast(q_h.shape.dim(.hg));
            const hd: usize = @intCast(q_h.shape.dim(.hd));
            const block_size: usize = @intCast(kc_h.shape.dim(.k_chunk));
            const nh = hkv * hg;
            const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
            const num_seqs = seq_lens.len;
            const total_real: usize = @intCast(cu_q[num_seqs]);

            // Verify padding rows are zeroed.
            for (total_real..total_q) |tok| {
                for (0..nh) |h| {
                    for (0..hd) |d| {
                        const actual = readElem(out_h, (tok * nh + h) * hd + d);
                        try std.testing.expectEqual(@as(f64, 0.0), actual);
                    }
                }
            }

            var max_kv: usize = 1;
            for (seq_lens) |sl| max_kv = @max(max_kv, @as(usize, @intCast(sl)));
            const scores = try alloc.alloc(f64, max_kv);
            defer alloc.free(scores);

            for (0..num_seqs) |s| {
                const q_start: usize = @intCast(cu_q[s]);
                const q_end: usize = @intCast(cu_q[s + 1]);
                const q_len = q_end - q_start;
                const sl: usize = @intCast(seq_lens[s]);
                if (q_len == 0) continue;
                const ctx_len = sl - q_len;

                for (0..q_len) |qi| {
                    const tok = q_start + qi;
                    const q_abs: i64 = @intCast(ctx_len + qi);
                    const kv_hi: usize = if (causal) @min(sl, @as(usize, @intCast(q_abs + 1))) else sl;
                    const kv_lo: usize = if (sliding_window) |w|
                        @intCast(@max(@as(i64, 0), q_abs + 1 - @as(i64, w)))
                    else
                        0;

                    for (0..hkv) |kvh| {
                        for (0..hg) |g| {
                            const h = kvh * hg + g;
                            var max_s: f64 = if (sinks_opt) |snk| snk[h] else -std.math.inf(f64);
                            for (kv_lo..kv_hi) |kj| {
                                const blk = @as(usize, @intCast(block_table[s * max_blocks + (kj / block_size)]));
                                const in_p = kj % block_size;
                                var dot: f64 = 0;
                                for (0..hd) |d| {
                                    const qv = readElem(q_h, (tok * nh + h) * hd + d);
                                    const kv = readElem(kc_h, ((blk * block_size + in_p) * hkv + kvh) * hd + d);
                                    dot += qv * kv;
                                }
                                var sc = dot * scale;
                                if (rel_bias_opt) |rb| {
                                    const dist = q_abs - @as(i64, @intCast(kj));
                                    if (dist >= 0 and dist < @as(i64, @intCast(bias_extent))) {
                                        sc += rb[(tok * nh + h) * bias_extent + @as(usize, @intCast(dist))];
                                    }
                                }
                                scores[kj] = sc;
                                max_s = @max(max_s, sc);
                            }

                            var sum_p: f64 = if (sinks_opt) |snk| @exp(@as(f64, snk[h]) - max_s) else 0.0;
                            for (kv_lo..kv_hi) |kj| {
                                scores[kj] = @exp(scores[kj] - max_s);
                                sum_p += scores[kj];
                            }
                            for (0..hd) |d| {
                                var acc: f64 = 0;
                                for (kv_lo..kv_hi) |kj| {
                                    const blk = @as(usize, @intCast(block_table[s * max_blocks + (kj / block_size)]));
                                    const in_p = kj % block_size;
                                    const vv = readElem(vc_h, ((blk * block_size + in_p) * hkv + kvh) * hd + d);
                                    acc += scores[kj] * vv;
                                }
                                const expected: f64 = if (sum_p > 0.0) acc / sum_p else 0.0;
                                const actual = readElem(out_h, (tok * nh + h) * hd + d);
                                const tol = 2.5e-2 + 2.5e-2 * @abs(expected);
                                try std.testing.expectApproxEqAbs(expected, actual, tol);
                            }
                        }
                    }
                }
            }
        }
    };

    const Case = struct {
        batch_size: usize,
        q_per_seq: usize,
        active_seqs: usize,
        hkv: usize,
        hg: usize,
        hd: usize,
        dt: zml.DataType,
        causal: bool,
        sliding_window: ?u32,
        with_sinks: bool,
        with_rel_bias: bool,
        page_size: usize = 16,
    };

    const cases = [_]Case{
        // Pure decode BS=1, 4, 16 exercising paged_decode_gqa (splits>1 and splits=1, gqa=1,4,8, hd=128,256,512)
        .{ .batch_size = 1, .q_per_seq = 1, .active_seqs = 1, .hkv = 2, .hg = 8, .hd = 128, .dt = .bf16, .causal = true, .sliding_window = null, .with_sinks = false, .with_rel_bias = false },
        .{ .batch_size = 4, .q_per_seq = 1, .active_seqs = 4, .hkv = 2, .hg = 8, .hd = 256, .dt = .bf16, .causal = true, .sliding_window = 48, .with_sinks = true, .with_rel_bias = false },
        .{ .batch_size = 16, .q_per_seq = 1, .active_seqs = 14, .hkv = 2, .hg = 8, .hd = 256, .dt = .bf16, .causal = true, .sliding_window = null, .with_sinks = true, .with_rel_bias = true },
        .{ .batch_size = 16, .q_per_seq = 1, .active_seqs = 16, .hkv = 2, .hg = 8, .hd = 512, .dt = .bf16, .causal = true, .sliding_window = null, .with_sinks = false, .with_rel_bias = false },
        .{ .batch_size = 16, .q_per_seq = 1, .active_seqs = 16, .hkv = 4, .hg = 4, .hd = 128, .dt = .f16, .causal = true, .sliding_window = 32, .with_sinks = false, .with_rel_bias = false },
        .{ .batch_size = 4, .q_per_seq = 1, .active_seqs = 4, .hkv = 4, .hg = 1, .hd = 128, .dt = .bf16, .causal = true, .sliding_window = null, .with_sinks = false, .with_rel_bias = false },
        // A 32-position chunk that crosses a page boundary.
        .{ .batch_size = 16, .q_per_seq = 1, .active_seqs = 16, .hkv = 2, .hg = 1, .hd = 64, .dt = .bf16, .causal = true, .sliding_window = null, .with_sinks = false, .with_rel_bias = false, .page_size = 48 },
        // Prefill BQ=64 (NAX) + Steel fallback across hd=64, 128, 256, 512, causal/non-causal/window/sinks/rel_bias/f16
        .{ .batch_size = 2, .q_per_seq = 70, .active_seqs = 2, .hkv = 2, .hg = 4, .hd = 64, .dt = .f16, .causal = true, .sliding_window = 32, .with_sinks = true, .with_rel_bias = false },
        .{ .batch_size = 2, .q_per_seq = 70, .active_seqs = 2, .hkv = 2, .hg = 8, .hd = 128, .dt = .bf16, .causal = false, .sliding_window = 32, .with_sinks = true, .with_rel_bias = true },
        .{ .batch_size = 2, .q_per_seq = 70, .active_seqs = 2, .hkv = 2, .hg = 4, .hd = 256, .dt = .bf16, .causal = true, .sliding_window = null, .with_sinks = false, .with_rel_bias = false },
        .{ .batch_size = 2, .q_per_seq = 40, .active_seqs = 2, .hkv = 2, .hg = 4, .hd = 512, .dt = .bf16, .causal = true, .sliding_window = 48, .with_sinks = true, .with_rel_bias = false },
        // Multi-token decode BQ=16 (max_seqlen_q <= 16)
        .{ .batch_size = 4, .q_per_seq = 8, .active_seqs = 3, .hkv = 2, .hg = 4, .hd = 128, .dt = .bf16, .causal = true, .sliding_window = null, .with_sinks = false, .with_rel_bias = false },
    };

    for (cases, 0..) |c, ci| {
        const total_q = c.batch_size * c.q_per_seq;
        const max_blocks: usize = 8;
        const num_pages: usize = 64;
        const bias_extent: usize = 16;
        const nh = c.hkv * c.hg;

        const q_shape: zml.Shape = .init(.{ .b = total_q, .hkv = c.hkv, .hg = c.hg, .hd = c.hd }, c.dt);
        const kv_shape: zml.Shape = .init(.{ .page = num_pages, .k_chunk = c.page_size, .hkv = c.hkv, .hd = c.hd }, c.dt);
        const sink_shape: zml.Shape = .init(.{ .h = nh }, .f32);
        const bias_shape: zml.Shape = .init(.{ .b = total_q, .h = nh, .distance = bias_extent }, .bf16);

        var prng: std.Random.DefaultPrng = .init(9001 + ci);
        const rand = prng.random();

        const makeRandBuf = struct {
            fn f(alloc: std.mem.Allocator, io_: std.Io, plat: *const zml.Platform, shape: zml.Shape, r: std.Random) !zml.Buffer {
                const s = try zml.Slice.alloc(alloc, shape);
                defer s.free(alloc);
                switch (shape.dtype()) {
                    .bf16 => for (s.items(zml.floats.BFloat16)) |*v| {
                        v.* = .fromF32(r.float(f32) * 2.0 - 1.0);
                    },
                    .f16 => for (s.items(f16)) |*v| {
                        v.* = @floatCast(r.float(f32) * 2.0 - 1.0);
                    },
                    .f32 => for (s.items(f32)) |*v| {
                        v.* = r.float(f32) * 2.0 - 1.0;
                    },
                    else => unreachable,
                }
                return zml.Buffer.fromSlice(io_, plat, s);
            }
        }.f;

        var q_d = try makeRandBuf(allocator, io, platform, q_shape, rand);
        defer q_d.deinit();
        var kc_d = try makeRandBuf(allocator, io, platform, kv_shape, rand);
        defer kc_d.deinit();
        var vc_d = try makeRandBuf(allocator, io, platform, kv_shape, rand);
        defer vc_d.deinit();

        const block_table = try allocator.alloc(i32, c.batch_size * max_blocks);
        defer allocator.free(block_table);
        const seq_lens = try allocator.alloc(i32, c.batch_size);
        defer allocator.free(seq_lens);
        const cu_q = try allocator.alloc(i32, c.batch_size + 1);
        defer allocator.free(cu_q);

        cu_q[0] = 0;
        for (0..c.batch_size) |s| {
            for (0..max_blocks) |b| {
                block_table[s * max_blocks + b] = @intCast((s * 7 + b * 3 + ci) % num_pages);
            }
            if (s < c.active_seqs) {
                const extra = (s * 13 + 7) % (max_blocks * c.page_size - c.q_per_seq);
                seq_lens[s] = @intCast(c.q_per_seq + extra);
                cu_q[s + 1] = cu_q[s] + @as(i32, @intCast(c.q_per_seq));
            } else {
                seq_lens[s] = 0;
                cu_q[s + 1] = cu_q[s];
            }
        }

        const params: metal.Parameters = .init(.{
            .batch_size = c.batch_size,
            .max_num_pages = max_blocks,
            .max_seqlen_q = c.q_per_seq,
            .is_prefill = c.q_per_seq > 1,
        });
        var params_d: zml.Bufferized(metal.Parameters) = .{
            .block_table = try .fromBytes(io, platform, params.block_table.shape(), std.mem.sliceAsBytes(block_table)),
            .seq_lens = try .fromBytes(io, platform, params.seq_lens.shape(), std.mem.sliceAsBytes(seq_lens)),
            .query_start_len = try .fromBytes(io, platform, params.query_start_len.shape(), std.mem.sliceAsBytes(cu_q)),
        };
        defer zml.Buffer.deinitAll(metal.Parameters, &params_d);

        var sink_d = if (c.with_sinks) try makeRandBuf(allocator, io, platform, sink_shape, rand) else null;
        defer if (sink_d) |*b| b.deinit();
        var bias_d = if (c.with_rel_bias) try makeRandBuf(allocator, io, platform, bias_shape, rand) else null;
        defer if (bias_d) |*b| b.deinit();

        const attn_opts: AttentionOptions = .{
            .mask = .{ .standard = .{ .causal = c.causal, .sliding_window = c.sliding_window } },
            .sink = if (c.with_sinks) zml.Tensor.fromShape(sink_shape) else null,
            .rel_bias = if (c.with_rel_bias) zml.Tensor.fromShape(bias_shape) else null,
        };
        const opts_d: zml.Bufferized(AttentionOptions) = .{
            .mask = .{ .standard = {} },
            .sink = sink_d,
            .rel_bias = bias_d,
        };

        const exe = try platform.compileFn(
            allocator,
            io,
            metal.pagedAttention,
            .{ params, zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(kv_shape), zml.Tensor.fromShape(kv_shape), attn_opts },
            .{ .program_name = "metal_paged_oracle", .meshes = meshes },
        );
        defer exe.deinit();

        var out_d = try exe.eval(allocator, io, .{ params_d, q_d, kc_d, vc_d, opts_d });
        defer out_d.deinit();

        const q_h = try q_d.toSliceAlloc(allocator, io);
        defer q_h.free(allocator);
        const kc_h = try kc_d.toSliceAlloc(allocator, io);
        defer kc_h.free(allocator);
        const vc_h = try vc_d.toSliceAlloc(allocator, io);
        defer vc_h.free(allocator);
        const out_h = try out_d.toSliceAlloc(allocator, io);
        defer out_h.free(allocator);

        const sink_h_opt = if (sink_d) |sd| try sd.toSliceAlloc(allocator, io) else null;
        defer if (sink_h_opt) |s| s.free(allocator);
        var bias_f32_opt: ?[]f32 = null;
        defer if (bias_f32_opt) |b| allocator.free(b);
        if (bias_d) |bd| {
            const bh = try bd.toSliceAlloc(allocator, io);
            defer bh.free(allocator);
            const bf = try allocator.alloc(f32, bh.items(zml.floats.BFloat16).len);
            for (bh.items(zml.floats.BFloat16), 0..) |x, idx| bf[idx] = x.toF32();
            bias_f32_opt = bf;
        }

        try Oracle.check(
            allocator,
            q_h,
            kc_h,
            vc_h,
            out_h,
            block_table,
            max_blocks,
            seq_lens,
            cu_q,
            if (sink_h_opt) |sh| sh.items(f32) else null,
            bias_f32_opt,
            bias_extent,
            c.causal,
            c.sliding_window,
        );
    }
}

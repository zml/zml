const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const common = @import("../common.zig");
const inference = @import("inference.zig");

const log = std.log.scoped(.llama);

pub const Config = struct {
    bos_token_id: u32,
    eos_token_id: EosTokens,
    head_dim: ?u32 = null,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    rope_theta: f32,
    max_position_embeddings: u32,
    rms_norm_eps: f32,
    hf_rope_impl: bool = true,
    tie_word_embeddings: bool = false,
    rope_scaling: zml.nn.RopeOpts.Scaling = .{ .default = .{} },

    pub const EosTokens = union(enum) {
        int: u32,
        ints: []u32,

        const Helpers = stdx.json.UnionHelpers(@This());
        pub const jsonParse = Helpers.jsonParse;
        pub const jsonParseFromValue = Helpers.jsonParseFromValue;
        pub const jsonStringify = Helpers.jsonStringify;
    };
};

const Options = struct {
    sampling_strategy: ?zml.nn.SamplingStrategy,
    max_seq_len: u32,
};

pub const LoadedModel = struct {
    inner: Model,
    parsed_config: std.json.Parsed(Config),
    decode_chunk_size: u32 = 1,

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        repo: std.Io.Dir,
        store: zml.io.TensorStore.View,
        generation: common.GenerationOptions,
    ) !LoadedModel {
        const parsed_config = try common.parseConfig(Config, allocator, io, repo);
        errdefer parsed_config.deinit();

        const options: Options = .{
            .sampling_strategy = generation.sampling_strategy,
            .max_seq_len = parsed_config.value.max_position_embeddings,
        };

        return .{
            .inner = try .init(allocator, store, parsed_config.value, options),
            .parsed_config = parsed_config,
            .decode_chunk_size = generation.decode_chunk_size,
        };
    }

    pub fn deinit(self: *LoadedModel, allocator: std.mem.Allocator) void {
        self.inner.deinit(allocator);
        self.parsed_config.deinit();
    }

    pub fn loadBuffers(
        self: *const LoadedModel,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        store: *zml.io.TensorStore,
        progress: *std.Progress.Node,
    ) !Buffers {
        progress.increaseEstimatedTotalItems(store.view().count());
        const now: std.Io.Timestamp = .now(io, .awake);

        var buffers = try zml.mem.bufferize(allocator, Model, &self.inner);
        errdefer self.unloadBuffers(&buffers, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .{
            .dma_chunks = 32,
            .dma_chunk_size = 256 * zml.MiB,
            .parallelism = 16,
        });
        defer loader.deinit();

        try loadWeightLayouts(allocator, io, platform, &loader, &self.inner, &buffers, store, progress);
        try loader.load(io, Model, &self.inner, &buffers, store, .{ .progress = progress });
        try loader.await(io);

        const took = now.untilNow(io, .awake);
        const total_bytes: u64 = loader.bytes_loaded.raw;
        const bytes_per_sec: u64 = @intFromFloat(@as(f64, @floatFromInt(total_bytes)) / (@as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s));
        log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ total_bytes, took, bytes_per_sec });

        return buffers;
    }

    pub fn unloadBuffers(_: *const LoadedModel, buffers: *Buffers, allocator: std.mem.Allocator) void {
        if (buffers.lm_head) |*lm_head| zml.nn.Linear.unloadBuffers(lm_head);
        Llama.unloadBuffers(&buffers.model, allocator);
    }

    pub fn compile(
        self: *const LoadedModel,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        backend: zml.attention.Backend,
        meshes: common.Meshes,
        seqlen: usize,
        progress: *std.Progress.Node,
    ) !inference.CompiledModel {
        var params = inference.CompilationParameters.init(self.inner, self.parsed_config.value, @intCast(seqlen), backend, meshes);
        params.decode_chunk_size = self.decode_chunk_size;

        return inference.CompiledModel.init(allocator, io, platform, self, self.inner, params, progress);
    }
};

pub const Buffers = zml.Bufferized(Model);

fn layoutWeight(store: zml.io.TensorStore.View, name: []const u8, weight: zml.Tensor) zml.Tensor {
    const flag = std.c.getenv("ZML_SYNAPSE_TRANSPOSE_WEIGHTS") orelse return weight;
    const mode = std.mem.span(flag);
    if (!std.mem.eql(u8, mode, "1") and !std.mem.eql(u8, mode, "all") and !std.mem.eql(u8, mode, "down") and !std.mem.eql(u8, mode, "mme") and !std.mem.eql(u8, mode, "qkv") and !std.mem.eql(u8, mode, "mlp") and !std.mem.eql(u8, mode, "vocab")) return weight;
    const mesh = store.store.mesh(.model);
    if (mesh.physical.target != .synapse or weight.rank() != 2 or weight.dtype() != .bf16) return weight;
    if (mesh.numDevices() != 1 and !std.mem.eql(u8, mode, "mme") and !std.mem.eql(u8, mode, "down")) return weight;
    const qkv = std.mem.eql(u8, name, "q_proj.weight") or std.mem.eql(u8, name, "k_proj.weight") or std.mem.eql(u8, name, "v_proj.weight");
    const mlp = std.mem.eql(u8, name, "up_proj.weight") or std.mem.eql(u8, name, "gate_proj.weight") or std.mem.eql(u8, name, "down_proj.weight");
    const mme = std.mem.eql(u8, name, "down_proj.weight") or std.mem.eql(u8, name, "o_proj.weight");
    if (std.mem.eql(u8, mode, "down") and !std.mem.eql(u8, name, "down_proj.weight")) return weight;
    if (std.mem.eql(u8, mode, "mme") and !mme) return weight;
    if (std.mem.eql(u8, mode, "qkv") and !qkv) return weight;
    if (std.mem.eql(u8, mode, "mlp") and !mlp) return weight;
    if (std.mem.eql(u8, mode, "vocab") and !std.mem.eql(u8, name, "weight")) return weight;
    return store.maybeCreateBinding(&.{name}, weight.shape().transpose(.{ 1, 0 })) orelse weight;
}

// Transpose each selected BF16 weight once at load time. Cache executables by
// source shape; the timed forward then uses the transposed tagged dimension.
fn loadWeightLayouts(
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    loader: *zml.io.Loader,
    model: *const Model,
    buffers: *Buffers,
    store: *zml.io.TensorStore,
    progress: *std.Progress.Node,
) !void {
    var cached: std.ArrayList(zml.Exe) = .empty;
    defer {
        for (cached.items) |*exe| exe.deinit();
        cached.deinit(allocator);
    }
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const count = zml.meta.count(zml.Tensor, model);
    const tensors = try arena.allocator().alloc(*const zml.Tensor, count);
    const weights = try arena.allocator().alloc(*zml.Buffer, count);
    zml.meta.forEachVisit(model, *const zml.Tensor, struct {
        fn call(i: usize, tensor: *const zml.Tensor, output: []*const zml.Tensor) void {
            output[i] = tensor;
        }
    }.call, .{tensors});
    zml.meta.forEachVisit(buffers, *zml.Buffer, struct {
        fn call(i: usize, buffer: *zml.Buffer, output: []*zml.Buffer) void {
            output[i] = buffer;
        }
    }.call, .{weights});
    for (tensors, weights) |tensor, buffer| {
        const sources = store.getSourcesById(tensor.id) orelse continue;
        if (!sources.transformed) continue;
        if (sources.tensors.len != 1) return error.InvalidWeightLayout;
        const source_shape = sources.tensors[0].shape;
        const result_shape = tensor.shape();
        if (source_shape.rank() != 2 or result_shape.rank() != 2 or
            source_shape.dtype() != .bf16 or result_shape.dtype() != .bf16 or
            source_shape.dim(0) != result_shape.dim(1) or source_shape.dim(1) != result_shape.dim(0)) return error.InvalidWeightLayout;
        const sharded_source_shape = result_shape.transpose(.{ 1, 0 });
        const index = found: {
            for (cached.items, 0..) |*exe, i| {
                const shape = exe.input_shapes[0];
                if (shape.eql(sharded_source_shape)) break :found i;
            }
            const Transpose = struct {
                fn forward(inputs: [1]zml.Tensor) zml.Tensor {
                    const t = inputs[0].transpose(.{ 1, 0 }).withTags(.{ .d, .dout });
                    if (inputs[0]._shape._sharding.mesh != null) {
                        return t.withPartitioning(.model, .{ .d = .model, .dout = .replicated });
                    }
                    return t;
                }
            };
            const inputs: [1]zml.Tensor = .{.fromShape(sharded_source_shape)};
            try cached.ensureUnusedCapacity(allocator, 1);
            const exe = try platform.compileFn(allocator, io, Transpose.forward, .{inputs}, .{ .meshes = store.meshes });
            cached.appendAssumeCapacity(exe);
            break :found cached.items.len - 1;
        };
        var scratch: std.heap.ArenaAllocator = .init(allocator);
        defer scratch.deinit();
        try loader.loadExecute(scratch.allocator(), io, tensor.*, buffer, store, &cached.items[index], .{ .progress = progress });
    }
}

/// Llama architecture, using huggingface transformers naming.
/// Dimensions of activations: {.b, .s, .d}
pub const Model = struct {
    lm_head: ?zml.nn.Linear,
    model: Llama,

    gen_opts: zml.nn.SamplingStrategy = .{},
    config: Config,

    pub fn init(
        allocator: std.mem.Allocator,
        store: zml.io.TensorStore.View,
        config: Config,
        options: Options,
    ) !Model {
        const lm_head: ?zml.nn.Linear = if (store.withPrefix("lm_head").maybeCreateTensor(
            "weight",
            .{ .dout, .d },
            .model,
            .{ .dout = .model, .d = .replicated },
        )) |weight|
            .init(layoutWeight(store.withPrefix("lm_head"), "weight", weight), null, .d)
        else
            null;

        const replicate_embed = blk: {
            if (lm_head == null) break :blk false;
            if (std.c.getenv("ZML_REPLICATE_EMBED")) |flag| {
                const s = std.mem.span(flag);
                break :blk s.len > 0 and s[0] != '0';
            }
            break :blk true;
        };

        return .{
            .lm_head = lm_head,
            .model = try .init(allocator, store.withPrefix("model"), config, replicate_embed),
            .gen_opts = options.sampling_strategy orelse .{},
            .config = config,
        };
    }

    pub fn deinit(self: Model, allocator: std.mem.Allocator) void {
        self.model.deinit(allocator);
    }

    pub fn loadBuffers(
        self: *const Model,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        store: *zml.io.TensorStore,
        progress: *std.Progress.Node,
    ) !zml.Bufferized(Model) {
        progress.increaseEstimatedTotalItems(store.view().count());
        const now: std.Io.Timestamp = .now(io, .awake);

        var buffers = try zml.mem.bufferize(allocator, Model, self);
        errdefer Model.unloadBuffers(&buffers, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .{
            .dma_chunks = 32,
            .dma_chunk_size = 256 * zml.MiB,
            .parallelism = 16,
        });
        defer loader.deinit();

        try loadWeightLayouts(allocator, io, platform, &loader, self, &buffers, store, progress);
        try loader.load(io, Model, self, &buffers, store, .{ .progress = progress });
        try loader.await(io);

        const took = now.untilNow(io, .awake);
        const total_bytes: u64 = loader.bytes_loaded.raw;
        const bytes_per_sec: u64 = @intFromFloat(@as(f64, @floatFromInt(total_bytes)) / (@as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s));
        log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ total_bytes, took, bytes_per_sec });

        return buffers;
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Model), allocator: std.mem.Allocator) void {
        if (self.lm_head) |*lm_head| zml.nn.Linear.unloadBuffers(lm_head);
        Llama.unloadBuffers(&self.model, allocator);
    }

    fn lmHead(self: Model) LmHead {
        return .init(self);
    }

    /// Predicts the token at `token_index` position.
    /// Returns:
    ///  - updated `tokens`,
    ///  - updated KV cache
    ///  - a Rng state to allow for probabilistic generation
    pub fn forward(
        self: Model,
        tokens_: zml.Tensor,
        token_index: zml.Tensor,
        active_length: zml.Tensor,
        kv_cache: KvCache,
        rng: zml.Tensor.Rng,
        attention_metadata: zml.attention.Metadata,
        attention_parameters: zml.attention.Parameters,
    ) struct { zml.Tensor, KvCache, zml.Tensor.Rng } {
        const tokens = tokens_.withPartialTags(.{.s});

        const out, const updated_kv_cache = self.model.forward(
            tokens,
            token_index,
            kv_cache,
            attention_metadata,
            attention_parameters,
        );

        const sample = LmHead.forward(.{
            .lm_head = self.lmHead(),
            .hidden = out,
            .active_length = active_length,
            .rng = rng,
        });

        return .{ sample.tokens, updated_kv_cache, sample.rng };
    }
};

const Llama = struct {
    embed_tokens: zml.nn.TokenEmbedding,
    norm: RmsNorm,
    layers: []TransformerLayer,

    pub fn init(allocator: std.mem.Allocator, store: zml.io.TensorStore.View, config: Config, replicate_embed: bool) !Llama {
        const layers = try allocator.alloc(TransformerLayer, config.num_hidden_layers);
        errdefer allocator.free(layers);

        for (layers, 0..) |*layer, i| {
            layer.* = try .init(store.withPrefix("layers").withLayer(i), config);
        }

        return .{
            .embed_tokens = .{
                .weight = if (replicate_embed)
                    store.createTensor(
                        "embed_tokens.weight",
                        .{ .voc, .d },
                        .model,
                        .{ .voc = .replicated, .d = .replicated },
                    )
                else
                    store.createTensor(
                        "embed_tokens.weight",
                        .{ .voc, .d },
                        .model,
                        .{ .voc = .replicated, .d = .model },
                    ),
            },
            .norm = .{
                .weight = store.withPrefix("norm").createTensor("weight", .{.d}, .model, .{ .d = .replicated }),
                .eps = config.rms_norm_eps,
            },
            .layers = layers,
        };
    }

    pub fn deinit(self: Llama, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Llama), allocator: std.mem.Allocator) void {
        self.embed_tokens.weight.deinit();
        RmsNorm.unloadBuffers(&self.norm);
        for (self.layers) |*layer| {
            TransformerLayer.unloadBuffers(layer);
        }
        allocator.free(self.layers);
    }

    /// Forward one token, using KV cache for previous tokens.
    /// Returns result and updated KV cache.
    pub fn forward(
        self: Llama,
        tokens: zml.Tensor,
        token_index: zml.Tensor,
        kv_cache: KvCache,
        attention_metadata: zml.attention.Metadata,
        attention_parameters: zml.attention.Parameters,
    ) struct { zml.Tensor, KvCache } {
        const embeds = self.embed_tokens.forward(tokens).withPartialTags(.{.d});
        var hidden = embeds;
        var updated_kv_cache = kv_cache;
        var kv_cache_index = zml.Tensor.scalar(0, .u32);

        for (self.layers) |layer| {
            const result = TransformerLayer.forward(.{
                .layer = layer,
                .hidden = hidden,
                .token_index = token_index,
                .kv_cache = updated_kv_cache,
                .kv_cache_index = kv_cache_index,
                .attention_metadata = attention_metadata,
                .attention_parameters = attention_parameters,
            });
            hidden = result.hidden;
            updated_kv_cache = result.kv_cache;
            kv_cache_index = kv_cache_index.add(zml.Tensor.scalar(@as(u32, 1), .u32));
        }

        return .{ self.norm.forward(hidden), updated_kv_cache.reuseBuffer(kv_cache) };
    }
};

pub const EmbedTokens = struct {
    embed_tokens: zml.nn.TokenEmbedding,

    pub const Input = struct {
        embedding: EmbedTokens,
        tokens: zml.Tensor,
    };

    pub const Output = struct {
        hidden: zml.Tensor,
    };

    pub fn forward(input: Input) Output {
        const tokens = input.tokens.withPartialTags(.{.s});
        return .{ .hidden = input.embedding.embed_tokens.forward(tokens)
            .withPartialTags(.{.d})
            .replicate() };
    }
};

pub const LmHead = struct {
    lm_head: ?zml.nn.Linear,
    embed_tokens: zml.nn.TokenEmbedding,
    norm: RmsNorm,
    gen_opts: zml.nn.SamplingStrategy,

    pub fn init(mdl: Model) LmHead {
        return .{
            .lm_head = mdl.lm_head,
            .embed_tokens = mdl.model.embed_tokens,
            .norm = mdl.model.norm,
            .gen_opts = mdl.gen_opts,
        };
    }

    pub const Input = struct {
        lm_head: LmHead,
        hidden: zml.Tensor,
        active_length: zml.Tensor,
        rng: zml.Tensor.Rng,
    };

    pub const Output = struct {
        tokens: zml.Tensor,
        rng: zml.Tensor.Rng,
    };

    pub fn forward(input: Input) Output {
        const self = input.lm_head;
        const last_index = input.active_length.convert(.i32).addConstant(-1);
        const hidden = self.norm.forward(input.hidden.withPartialTags(.{ .s, .d }).slice(.s, .dyn(last_index, 1)));

        var logits = blk: {
            if (self.lm_head) |lm_head| {
                break :blk lm_head.forward(hidden, hidden.dtype()).rename(.{ .dout = .d });
            } else {
                break :blk self.embed_tokens.weight.withTags(.{ .voc, .d }).dot(hidden, .d);
            }
        };

        if (logits.shape().hasTag(.voc) == null)
            logits = logits.rename(.{ .d = .voc });

        const next_tokens, const new_rng = zml.nn.sampleTokens(logits, self.gen_opts, input.rng);
        return .{ .tokens = next_tokens.convert(.u32), .rng = new_rng };
    }
};

pub const TransformerLayer = struct {
    input_layernorm: RmsNorm,
    self_attn: SelfAttn,
    post_attention_layernorm: RmsNorm,
    mlp: Mlp,

    pub fn init(store: zml.io.TensorStore.View, config: Config) !TransformerLayer {
        return .{
            .input_layernorm = .init(store.withPrefix("input_layernorm"), config.rms_norm_eps),
            .self_attn = try .init(store.withPrefix("self_attn"), config),
            .post_attention_layernorm = .init(store.withPrefix("post_attention_layernorm"), config.rms_norm_eps),
            .mlp = .init(store.withPrefix("mlp")),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(TransformerLayer)) void {
        RmsNorm.unloadBuffers(&self.input_layernorm);
        SelfAttn.unloadBuffers(&self.self_attn);
        RmsNorm.unloadBuffers(&self.post_attention_layernorm);
        Mlp.unloadBuffers(&self.mlp);
    }

    pub const Input = struct {
        layer: TransformerLayer,
        hidden: zml.Tensor,
        token_index: zml.Tensor,
        kv_cache: KvCache,
        kv_cache_index: zml.Tensor,
        attention_metadata: zml.attention.Metadata,
        attention_parameters: zml.attention.Parameters,
    };

    pub const Output = struct {
        hidden: zml.Tensor,
        kv_cache: KvCache,
    };

    pub fn forward(input: Input) Output {
        const self = input.layer;
        const x0 = input.hidden;
        // Self Attention
        //log.debug("TransformerLayer({f}) -> {f}", .{ x0, self.input_layernorm.forward(x0) });
        stdx.debug.assert(x0.rank() >= 2 and x0.shape().hasTags(.{ .s, .d }), "TransformerLayer expected input shape: {{..., .s, .d}}, received: {f}", .{x0});

        // Keep the residual stream replicated to avoid repeated gathers before q/k/v.
        const x0_replicated = x0.withPartitioning(.model, .{ .d = .replicated });
        const x0_normalized = self.input_layernorm.forward(x0_replicated);
        const delta0, const updated_kv_cache = self.self_attn.forward(
            x0_normalized,
            input.token_index,
            input.kv_cache,
            input.kv_cache_index,
            input.attention_metadata,
            input.attention_parameters,
        );

        // Fully Connected
        const x1 = x0_replicated.add(delta0).withPartitioning(.model, .{ .d = .replicated });
        const x1_normalized = self.post_attention_layernorm.forward(x1);
        const x2 = self.mlp.forward(x1_normalized)
            .rename(.{ .dout = .d })
            .withPartitioning(.model, .{ .d = .replicated })
            .add(x1)
            .withPartitioning(.model, .{ .d = .replicated });

        return .{ .hidden = x2.reuseBuffer(x0), .kv_cache = updated_kv_cache };
    }
};

const RmsNorm = struct {
    weight: zml.Tensor,
    eps: f32,

    pub fn init(store: zml.io.TensorStore.View, eps: f32) RmsNorm {
        return .{
            .weight = store.createTensor("weight", .{.d}, .model, .{ .d = .replicated }),
            .eps = eps,
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(RmsNorm)) void {
        self.weight.deinit();
    }

    /// L2 normalization of input tensor along `.d` axis.
    pub fn forward(self: RmsNorm, input: zml.Tensor) zml.Tensor {
        const x = if (input.shape().isFullyTagged()) input else input.withPartialTags(.{.d});
        const normalized = zml.nn.rmsNorm(x, .d, self.eps);
        return normalized.mul(self.weight.convert(x.dtype()).withTags(.{.d}).broad(x.shape()));
    }
};

const Mlp = struct {
    up_proj: zml.nn.Linear, // (dim -> hidden_dim)
    gate_proj: zml.nn.Linear, // (dim -> hidden_dim)
    down_proj: zml.nn.Linear, // (hidden_dim -> dim)

    pub fn init(store: zml.io.TensorStore.View) Mlp {
        return .{
            .up_proj = .init(layoutWeight(store, "up_proj.weight", store.createTensor("up_proj.weight", .{ .dout, .d }, .model, .{ .dout = .model })), null, .d),
            .gate_proj = .init(layoutWeight(store, "gate_proj.weight", store.createTensor("gate_proj.weight", .{ .dout, .d }, .model, .{ .dout = .model })), null, .d),
            .down_proj = .init(layoutWeight(store, "down_proj.weight", store.createTensor("down_proj.weight", .{ .dout, .d }, .model, .{ .d = .model })), null, .d),
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(Mlp)) void {
        zml.Buffer.deinitAll(Mlp, self);
    }

    pub fn forward(self: Mlp, x: zml.Tensor) zml.Tensor {
        const proj = self.up_proj.forward(x, x.dtype());
        var output = self.gate_proj.forward(x, x.dtype());
        output = output.silu().mul(proj).rename(.{ .dout = .d });
        return self.down_proj.forward(output, output.dtype());
    }
};

const SelfAttn = struct {
    q_proj: zml.nn.Linear,
    k_proj: zml.nn.Linear,
    v_proj: zml.nn.Linear,

    q_norm: ?RmsNorm,
    k_norm: ?RmsNorm,

    o_proj: zml.nn.Linear,
    num_heads: i64 = undefined,
    num_kv_heads: i64 = 0,
    rope_opts: zml.nn.RopeOpts = undefined,

    pub fn init(store: zml.io.TensorStore.View, config: Config) !SelfAttn {
        var rope_scaling = config.rope_scaling;
        rope_scaling.setRopeTheta(config.rope_theta);
        return .{
            .q_proj = .init(layoutWeight(store, "q_proj.weight", store.createTensor("q_proj.weight", .{ .dout, .d }, .model, .{ .dout = .model })), null, .d),
            .k_proj = .init(layoutWeight(store, "k_proj.weight", store.createTensor("k_proj.weight", .{ .dout, .d }, .model, .{ .dout = .model })), null, .d),
            .v_proj = .init(layoutWeight(store, "v_proj.weight", store.createTensor("v_proj.weight", .{ .dout, .d }, .model, .{ .dout = .model })), null, .d),
            .o_proj = .init(layoutWeight(store, "o_proj.weight", store.createTensor("o_proj.weight", .{ .dout, .d }, .model, .{ .d = .model })), null, .d),
            // TODO(Corentin): fix that
            .q_norm = null,
            .k_norm = null,
            .num_heads = @intCast(config.num_attention_heads),
            .num_kv_heads = @intCast(config.num_key_value_heads),
            .rope_opts = .{
                .layout = if (config.hf_rope_impl) .real_im_pass else .interleaved,
                .scaling = rope_scaling,
            },
        };
    }

    pub fn unloadBuffers(self: *zml.Bufferized(SelfAttn)) void {
        zml.Buffer.deinitAll(SelfAttn, self);
    }

    /// Self zml.attention.
    ///   - If token_index is set, x is assumed to be the representation of one new token,
    /// and kv_cache will be read for the previous tokens.
    ///   - If token_index is not set, x is assumed to be the representation of all tokens
    /// since the beginning of the sequence, and kv_cache won't be read.
    /// In both case, kv_cache will be updated with the computed key and value.
    /// x: {.b, .s, .d } -> .{.b, .s, .d}
    pub fn forward(
        self: SelfAttn,
        x: zml.Tensor,
        token_index: zml.Tensor,
        kv_cache: KvCache,
        kv_cache_index: zml.Tensor,
        attention_metadata: zml.attention.Metadata,
        attention_parameters: zml.attention.Parameters,
    ) struct { zml.Tensor, KvCache } {
        const num_kv_heads = if (self.num_kv_heads > 0) self.num_kv_heads else self.num_heads;

        // Make hidden state replicated once and reuse it across q/k/v projections.
        // This avoids paying gather-style collectives independently for each projection.
        const x_qkv = x.withPartitioning(.model, .{ .d = .replicated });

        var q = self.q_proj.forward(x_qkv, x_qkv.dtype()).splitAxis(-1, .{ .h = self.num_heads, .hd = .auto });
        var k = self.k_proj.forward(x_qkv, x_qkv.dtype()).splitAxis(-1, .{ .h = num_kv_heads, .hd = .auto });
        var v = self.v_proj.forward(x_qkv, x_qkv.dtype()).splitAxis(-1, .{ .h = num_kv_heads, .hd = .auto });

        // In self-attention, .s axis is used both for keys and queries.
        const pos_index = b: {
            const temp = zml.Tensor.arange(.{ .end = x.dim(.s) }, token_index.dtype()).withTags(.{.s}).broad(zml.Shape.init(.{ .s = x.dim(.s) }, token_index.dtype()));
            break :b temp.add(token_index.broad(temp.shape()));
        };

        if (self.q_norm) |norm| q = norm.forward(q.rename(.{ .hd = .d })).rename(.{ .d = .hd });
        if (self.k_norm) |norm| k = norm.forward(k.rename(.{ .hd = .d })).rename(.{ .d = .hd });
        q = zml.nn.rope(q, pos_index, self.rope_opts);
        k = zml.nn.rope(k, pos_index, self.rope_opts);
        q = q.rename(.{ .s = .q });
        k = k.rename(.{ .s = .k });
        v = v.rename(.{ .s = .k });

        const dtype = q.dtype();
        const new_kv_cache = kv_cache.updateAt(k, v, token_index, kv_cache_index);
        k = new_kv_cache.keysAt(kv_cache_index).convert(dtype);
        v = new_kv_cache.valuesAt(kv_cache_index).convert(dtype);

        const attn_output = zml.attention.attention(
            q,
            k,
            v,
            token_index,
            attention_metadata,
            attention_parameters,
            zml.Compiler.current().mesh(.model),
            .head(.model),
        );

        const attn = attn_output.merge(.{ .d = .{ .h, .hd } }).rename(.{ .q = .s });
        const delta = self.o_proj.forward(attn, attn.dtype())
            .rename(.{ .dout = .d })
            .withPartitioning(.model, .{ .d = .replicated });
        return .{ delta, new_kv_cache };
    }
};

pub const KvCache = struct {
    k: zml.Tensor,
    v: zml.Tensor,

    pub const Buffer = zml.Bufferized(KvCache);

    pub fn init(kv_shape: zml.Shape, mesh: *const zml.Mesh) KvCache {
        const sharded_shape = kv_shape.withPartitioning(mesh, .{ .h = .model });

        return .{
            .k = .fromShape(sharded_shape),
            .v = .fromShape(sharded_shape),
        };
    }

    pub fn initBuffer(kv: KvCache, io: std.Io, platform: *const zml.Platform) !Buffer {
        return .{
            .k = try zml.Buffer.uninitialized(io, platform, kv.k.shape(), .{}),
            .v = try zml.Buffer.uninitialized(io, platform, kv.v.shape(), .{}),
        };
    }

    pub fn deinitBuffer(kv: *Buffer) void {
        kv.k.deinit();
        kv.v.deinit();
    }

    pub fn keysAt(kv: KvCache, layer_index: zml.Tensor) zml.Tensor {
        return kv.k.slice(.layer, .dynSingle(layer_index));
    }

    pub fn valuesAt(kv: KvCache, layer_index: zml.Tensor) zml.Tensor {
        return kv.v.slice(.layer, .dynSingle(layer_index));
    }

    pub fn updateAt(kv: KvCache, new_k: zml.Tensor, new_v: zml.Tensor, token_index: zml.Tensor, layer_index: zml.Tensor) KvCache {
        const k_shape = kv.k.shape().drop(.layer);
        return .{
            .k = kv.k.scatterSlices(.{ .layer = layer_index, .k = token_index }, new_k.convert(kv.k.dtype()).transpose(k_shape), .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override }).reuseBuffer(kv.k),
            .v = kv.v.scatterSlices(.{ .layer = layer_index, .k = token_index }, new_v.convert(kv.v.dtype()).transpose(kv.v.shape().drop(.layer)), .{ .indices_are_sorted = true, .update_fn = zml.Tensor.ScatterOpts.override }).reuseBuffer(kv.v),
        };
    }

    pub fn reuseBuffer(kv: KvCache, other: KvCache) KvCache {
        return .{
            .k = kv.k.reuseBuffer(other.k),
            .v = kv.v.reuseBuffer(other.v),
        };
    }
};

const std = @import("std");
const log = std.log;

const zml = @import("zml");

const inference = @import("inference.zig");

// Choose wether to store weights as ZML format (NanoGPT, {out, in}) or HF (full GPT-2, {in, out})
fn linearWeight(view: zml.io.TensorStore.View, name: []const u8, config: Config, comptime in: anytype, comptime out: anytype) zml.Tensor {
    return switch (config.model_type) {
        .nanogpt => view.createReplicatedTensor(name, .{ out, in }),
        .gpt2 => view.createReplicatedTensor(name, .{ in, out }),
    };
}

// .f32 to validate against PyTorch. .bf16 for mixed training
pub var matmul_dtype: zml.DataType = .f32;

// Mixed matmul: matmul_dtype input, f32 output
pub fn mm(a: zml.Tensor, b: zml.Tensor, axes: anytype) zml.Tensor {
    return a.convert(matmul_dtype).dot(b.convert(matmul_dtype), axes).convert(.f32);
}

/// Input of a zml.nn.Linear: Linear.forward converts its weight to the input dtype.
pub fn mmIn(x: zml.Tensor) zml.Tensor {
    return x.convert(matmul_dtype);
}

/// Causal attention through the CuTe FlashAttention-2 kernels (CUDA, bf16) instead of the
/// materialized {b, h, q, k} scores: forward returns the logsumexp the backward needs.
pub var flash_attention: bool = false;

const flash = zml.flash_attention.cute;

/// Kernels run on the local batch shard of the "dp" mesh.
fn batchSpec() zml.Sharding.Partitioning.Logical {
    return .parse(.{ .b = .data });
}

const FlashForward = struct {
    q: zml.Tensor,
    k: zml.Tensor,
    v: zml.Tensor,

    fn body(args: FlashForward, _: struct { out: zml.Shape, lse: zml.Shape }) flash.TrainOutput {
        return flash.attentionTrain(args.q, args.k, args.v);
    }
};

/// q: {b, q, h, hd}, k, v: {b, k, h, hd} -> out: {b, q, h, hd} bf16, lse: {b, h, q} f32.
pub fn flashForward(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor) flash.TrainOutput {
    const args: FlashForward = .{ .q = q.convert(.bf16), .k = k.convert(.bf16), .v = v.convert(.bf16) };
    const lse = zml.Shape.init(.{ .b = q.dim(.b), .h = q.dim(.h), .q = q.dim(.q) }, .f32);
    return zml.ops.manualComputation(FlashForward.body, args, .{ .out = args.q.shape(), .lse = lse }, zml.Compiler.current().mesh(.dp), .{
        .in_specs = .{ .q = batchSpec(), .k = batchSpec(), .v = batchSpec() },
        .out_specs = .{ .out = batchSpec(), .lse = batchSpec() },
    });
}

const FlashBackward = struct {
    q: zml.Tensor,
    k: zml.Tensor,
    v: zml.Tensor,
    out: zml.Tensor,
    lse: zml.Tensor,
    dout: zml.Tensor,

    fn body(args: FlashBackward, _: struct { dq: zml.Shape, dk: zml.Shape, dv: zml.Shape }) flash.Gradients {
        return flash.attentionBackward(args.q, args.k, args.v, args.out, args.lse, args.dout);
    }
};

/// Gradients of `flashForward` with respect to q, k, v (bf16), given its result and dout {b, q, h, hd}.
pub fn flashBackward(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, fwd: flash.TrainOutput, dout: zml.Tensor) flash.Gradients {
    const args: FlashBackward = .{ .q = q.convert(.bf16), .k = k.convert(.bf16), .v = v.convert(.bf16), .out = fwd.out, .lse = fwd.lse, .dout = dout.convert(.bf16) };
    return zml.ops.manualComputation(FlashBackward.body, args, .{ .dq = args.q.shape(), .dk = args.k.shape(), .dv = args.v.shape() }, zml.Compiler.current().mesh(.dp), .{
        .in_specs = .{ .q = batchSpec(), .k = batchSpec(), .v = batchSpec(), .out = batchSpec(), .lse = batchSpec(), .dout = batchSpec() },
        .out_specs = .{ .dq = batchSpec(), .dk = batchSpec(), .dv = batchSpec() },
    });
}

pub const Mlp = struct {
    c_fc: zml.nn.Linear,
    c_proj: zml.nn.Linear,
    gelu_tanh: bool,

    pub fn init(view: zml.io.TensorStore.View, config: Config) Mlp {
        return .{
            .c_fc = .init(
                linearWeight(view, "c_fc.weight", config, .d, .dout),
                if (config.bias) view.createReplicatedTensor("c_fc.bias", .{.dout}) else null,
                .d,
            ),
            .c_proj = .init(
                linearWeight(view, "c_proj.weight", config, .dout, .d),
                if (config.bias) view.createReplicatedTensor("c_proj.bias", .{.d}) else null,
                .dout,
            ),
            .gelu_tanh = config.model_type == .gpt2,
        };
    }

    pub fn forward(self: Mlp, input: zml.Tensor) zml.Tensor {
        // x ──c_fc──> h ──gelu──> g ──c_proj──> y
        const x = if (input.shape().isFullyTagged()) input else input.withPartialTags(.{.d});
        const fc = self.c_fc.forward(mmIn(x), .f32);
        const output = if (self.gelu_tanh) fc.gelu() else geluExact(fc);
        //const output = fc.gelu();
        // Omit dropout as it doesn't exist in ZML
        return self.c_proj.forward(mmIn(output), .f32);
    }
};

pub const Attn = struct {
    c_attn: zml.nn.Linear,
    c_proj: zml.nn.Linear,
    n_head: u64,
    n_embd: u64,

    pub fn init(view: zml.io.TensorStore.View, config: Config) Attn {
        return .{
            .c_attn = .init(
                linearWeight(view, "c_attn.weight", config, .d, .dout),
                if (config.bias) view.createReplicatedTensor("c_attn.bias", .{.dout}) else null,
                .d,
            ),
            .c_proj = .init(
                linearWeight(view, "c_proj.weight", config, .dout, .d),
                if (config.bias) view.createReplicatedTensor("c_proj.bias", .{.d}) else null,
                .dout,
            ),
            .n_head = config.n_head,
            .n_embd = config.n_embd,
        };
    }

    pub fn forward(self: Attn, input: zml.Tensor) zml.Tensor {
        // B, T, D
        const x = input.withTags(.{ .b, .t, .d });

        // Q, K, V
        const qkv = self.c_attn.forward(mmIn(x), .f32);
        var q, var k, var v = qkv.chunkExact(.dout, 3);
        q = q.splitAxis(.dout, .{ .h = self.n_head, .hd = .auto }).rename(.{ .t = .q });
        k = k.splitAxis(.dout, .{ .h = self.n_head, .hd = .auto }).rename(.{ .t = .k });
        v = v.splitAxis(.dout, .{ .h = self.n_head, .hd = .auto }).rename(.{ .t = .k }); // Same axis as k

        // Self-attention
        var y = if (flash_attention) flashForward(q, k, v).out.convert(.f32) else blk: {
            var att = mm(q, k, .hd);
            const hd: f32 = @floatFromInt(k.dim(.hd));
            att = att.scale(1.0 / @sqrt(hd));
            const mask = zml.nn.causalAttnMask(.{ .q = att.dim(.q), .k = att.dim(.k) }, att.dtype(), null);
            att = att.add(mask.broad(att.shape()));
            att = att.softmax(.k);
            break :blk mm(att, v, .k);
        };
        y = y.transpose(.{ .b, .q, .h, .hd }).merge(.{ .dout = .{ .h, .hd } });

        return self.c_proj.forward(mmIn(y), .f32).rename(.{ .q = .t });
    }
};

pub const Block = struct {
    ln_1: zml.nn.LayerNorm,
    attn: Attn,
    ln_2: zml.nn.LayerNorm,
    mlp: Mlp,

    pub fn init(view: zml.io.TensorStore.View, config: Config) Block {
        return .{
            .ln_1 = .{
                .weight = view.withPrefix("ln_1").createReplicatedTensor("weight", .{.d}),
                .bias = if (config.bias) view.withPrefix("ln_1").createReplicatedTensor("bias", .{.d}) else null,
            },
            .attn = Attn.init(view.withPrefix("attn"), config),
            .ln_2 = .{
                .weight = view.withPrefix("ln_2").createReplicatedTensor("weight", .{.d}),
                .bias = if (config.bias) view.withPrefix("ln_2").createReplicatedTensor("bias", .{.d}) else null,
            },
            .mlp = Mlp.init(view.withPrefix("mlp"), config),
        };
    }

    pub fn forward(self: Block, input: zml.Tensor) zml.Tensor {
        const input_withtags = input.withTags(.{ .b, .t, .d });
        var x = self.ln_1.forward(input_withtags);
        x = input_withtags.add(self.attn.forward(x));
        return x.add(self.mlp.forward((self.ln_2.forward((x)))));
    }
};

const Transformer = struct {
    wte: zml.nn.TokenEmbedding,
    wpe: zml.nn.TokenEmbedding,
    h: []Block,
    ln_f: zml.nn.LayerNorm,

    pub fn init(arena: std.mem.Allocator, view: zml.io.TensorStore.View, config: Config) !Transformer {
        const h = try arena.alloc(Block, @intCast(config.n_layer));
        for (h, 0..) |*block, i| {
            block.* = Block.init(view.withPrefix("h").withLayer(i), config);
        }
        return .{
            .wte = .{ .weight = view.withPrefix("wte").createReplicatedTensor("weight", .{ .voc, .d }) },
            .wpe = .{ .weight = view.withPrefix("wpe").createReplicatedTensor("weight", .{ .voc, .d }) },
            .h = h,
            .ln_f = .{
                .weight = view.withPrefix("ln_f").createReplicatedTensor("weight", .{.d}),
                .bias = if (config.bias) view.withPrefix("ln_f").createReplicatedTensor("bias", .{.d}) else null,
            },
        };
    }
};

pub const Gpt = struct {
    config: Config,
    transformer: Transformer,

    pub fn init(arena: std.mem.Allocator, view: zml.io.TensorStore.View, config: Config) !Gpt {
        const tview = if (view.hasKey("transformer.wte.weight")) view.withPrefix("transformer") else view;
        const transformer: Transformer = try Transformer.init(arena, tview, config);

        return .{
            .config = config,
            .transformer = transformer,
        };
    }

    /// Embeddings, transformer blocks and final LayerNorm
    fn hidden(self: Gpt, idx: zml.Tensor) zml.Tensor {
        const idx_tagged = idx.withTags(.{ .b, .t });
        const pos = zml.Tensor.arange(.{ .end = idx_tagged.dim(.t) }, .i64).withTags(.{.t});
        const tok_emb = self.transformer.wte.forward(idx_tagged);
        const pos_emb = self.transformer.wpe.forward(pos);
        var x = tok_emb.add(pos_emb.broad(tok_emb.shape()));
        for (self.transformer.h) |block| x = block.forward(x);
        return self.transformer.ln_f.forward(x);
    }

    fn head(self: Gpt, x: zml.Tensor) zml.Tensor {
        return mm(x, self.transformer.wte.weight.withTags(.{ .voc, .d }), .d);
    }

    /// Logits at every position: {b, t} -> {b, t, voc}.
    pub fn logitsAll(self: Gpt, idx: zml.Tensor) zml.Tensor {
        return self.head(self.hidden(idx));
    }

    pub fn forward(self: Gpt, idx: zml.Tensor) zml.Tensor {
        const x = self.hidden(idx);
        return self.head(x.slice(.t, .{ .start = x.dim(.t) - 1 }));
    }

    pub fn forwardAll(self: Gpt, idx: zml.Tensor, config: Config, active_length: zml.Tensor, rng: zml.Tensor.Rng) inference.Output {
        var x = self.hidden(idx);
        for (self.transformer.h) |block| {
            x = block.forward(x);
        }

        x = self.transformer.ln_f.forward(x);

        const last_index = active_length.convert(.i32).addConstant(-1);
        x = x.slice(.t, .dyn(last_index, 1)); // {b, t, d} -> {b, 1, d}
        const logits = self.head(x);
        const next_tokens, const new_rng = zml.nn.sampleTokens(
            logits,
            .{ .topk = @intCast(config.vocab_size), .temperature = 0.8 },
            rng,
        );
        return .{ .tokens = next_tokens.convert(.u32), .rng = new_rng };
    }
};

pub const Config = struct {
    vocab_size: u64,
    n_layer: u64,
    n_head: u64,
    n_embd: u64,
    block_size: u64 = 0, // nanoGPT name
    n_positions: u64 = 0, // HF name for block_size
    bias: bool = true, // HF GPT-2 always has biases
    model_type: enum { nanogpt, gpt2 } = .nanogpt, // set by HF config.json
};

pub fn parseConfig(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !Config {
    const file = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);

    var buffer: [256]u8 = undefined;
    var file_reader = file.reader(io, &buffer);
    var reader: std.json.Reader = .init(allocator, &file_reader.interface);
    defer reader.deinit();

    const parsed = try std.json.parseFromTokenSource(Config, allocator, &reader, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();

    var config = parsed.value;
    if (config.model_type == .gpt2) config.block_size = config.n_positions;
    return config;
}

/// Exact GELU function
/// 0.5 · x · (1 + erf(x / √2))
pub fn geluExact(x: zml.Tensor) zml.Tensor {
    return x.scale(1.0 / std.math.sqrt2).erf().addConstant(1).mul(x).scale(0.5);
}

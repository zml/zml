//! Parakeet FastConformer encoder and TDT prediction/joint network.
//! Tensor names and LSTM gate ordering follow Transformers' ParakeetForTDT.
const std = @import("std");
const zml = @import("zml");
const stablehlo = @import("mlir/dialects/stablehlo");
const Tensor = zml.Tensor;
const View = zml.io.TensorStore.View;

pub const Config = struct {
    hidden_size: i64,
    num_attention_heads: i64,
    num_hidden_layers: usize,
    decoder_hidden_size: i64,
    num_decoder_layers: usize,
    blank_token_id: i32,
    vocab_size: usize,
    durations: []const i32,
    max_symbols_per_step: usize,
    scale_input: bool,
    num_mel_bins: i64,
    nvfp4_options: Nvfp4Options = .{},
    subsampling_batch_size: i64 = 0,
    fp8_input_scales: []const f32 = &.{},
};

pub const Nvfp4Options = struct {
    block_m: usize = 64,
    block_n: usize = 64,
    block_k: usize = 256,
    warps: i32 = 4,
    stages: i32 = 3,
    fp8_cublas: bool = false,
};

const Linear = struct {
    weight: Tensor,
    bias: ?Tensor,
    scales: ?Tensor = null,
    global_scale: ?Tensor = null,
    native_nvfp4: bool = false,
    native_fp8: bool = false,
    static_input_scale: f32 = 0,
    nvfp4_options: Nvfp4Options = .{},

    fn init(store: View) Linear {
        return .{
            .weight = store.createReplicatedTensor("weight", null),
            .bias = if (store.hasKey("bias")) store.createReplicatedTensor("bias", null) else null,
            .scales = if (store.hasKey("weight_scale")) store.createReplicatedTensor("weight_scale", null) else null,
            .global_scale = if (store.hasKey("weight_global_scale")) store.createReplicatedTensor("weight_global_scale", null) else null,
            .native_nvfp4 = store.hasKey("weight_native_nvfp4"),
            .native_fp8 = store.hasKey("weight_native_fp8"),
        };
    }

    fn forward(self: Linear, x: Tensor) Tensor {
        if (self.scales) |scales| {
            if (self.native_nvfp4 or self.native_fp8) return self.forwardNativeQuantized(x, scales);
            const scheme: zml.nn.Quantization.Scheme = if (self.weight.dtype() == .u8) .nvfp4 else .fp8_block128;
            const linear: zml.nn.Linear = .{
                .weight = self.weight.withTags(.{ .n, .k }),
                .bias = if (self.bias) |bias| bias.withTags(.{.n}) else null,
                .tag = zml.Shape.toTag(.k),
                .quantization = .{
                    .scheme = scheme,
                    .scales = scales.withTags(.{ .n, .k }),
                    .global_scale = if (self.global_scale) |scale| .{ .value = scale, .operation = .multiply } else null,
                },
            };
            const rows = @divExact(@as(i64, @intCast(x.shape().count())), x.dim(@as(i64, @intCast(x.rank() - 1))));
            const result = linear.forward(x.reshape(.{ .m = rows, .k = x.dim(@as(i64, @intCast(x.rank() - 1))) }), x.dtype());
            return result.reshape(x.shape().setDim(@as(i64, @intCast(x.rank() - 1)), self.weight.dim(0)));
        }
        const y = x.dotGeneral(self.weight, &.{.{ @intCast(x.rank() - 1), 1 }}, &.{});
        return if (self.bias) |bias| y.add(bias.broadcast(y.shape(), &.{@intCast(y.rank() - 1)})) else y;
    }

    fn forwardNativeQuantized(self: Linear, x: Tensor, scales: Tensor) Tensor {
        const cc = zml.platform.cuda.computeCapability(zml.Compiler.current().platform) orelse @panic("Native quantized GEMM requires CUDA");
        if (self.native_nvfp4 and cc.major != 12) @panic("Native NVFP4 requires SM120");
        if (self.native_fp8 and cc.major < 9 and !(cc.major == 8 and cc.minor >= 9)) @panic("Native FP8 requires SM89 or newer");
        const width = x.dim(-1);
        const rows = @divExact(@as(i64, @intCast(x.shape().count())), width);
        const n = self.weight.dim(0);
        const matrix = x.reshape(.{ .token = rows, .in = width }).convert(.bf16);
        const input: zml.quantization.QuantizedInput = if (self.native_nvfp4)
            zml.quantization.quantizeNvfp4(matrix, null, .in, .largest_maps_to_six)
        else if (self.static_input_scale > 0) .{
            .values = matrix.convert(.f32).scale(1.0 / self.static_input_scale).clamp(Tensor.scalar(-448, .f32), Tensor.scalar(448, .f32)).convert(.f8e4m3fn),
            .scales = Tensor.scalar(self.static_input_scale, .f32).broadcastLeft(.init(.{ rows, 1 }, .f32)),
            .global_scale = null,
        } else zml.quantization.quantizeBlockFp8(matrix, .in, width, .f8e4m3fn, .f32);
        if (self.native_fp8 and self.nvfp4_options.fp8_cublas) {
            // Keep FP8 operands and an FP32 accumulator explicitly in HLO,
            // rather than dequantizing both operands before multiplication.
            const compiler = zml.Compiler.current();
            const shape = zml.Shape.init(.{ rows, n }, .f32);
            const operation = stablehlo.dot_general(compiler.mlir_ctx, input.values.value(), self.weight.value(), zml.mlir.Type.rankedTensor(compiler.mlir_ctx, shape), .{
                .lhs_batching_dimensions = &.{},
                .rhs_batching_dimensions = &.{},
                .lhs_contracting_dimensions = &.{1},
                .rhs_contracting_dimensions = &.{1},
                .dot_precision = .fast,
            }, compiler.location).appendTo(compiler.currentScope().block);
            const dot = Tensor._result(shape, operation.result(0));
            const scaled = dot.mul(input.scales.reshape(.{ rows, 1 }).broadcast(dot.shape(), &.{ 0, 1 }))
                .mul(scales.transpose(.{ 1, 0 }).broadcast(dot.shape(), &.{ 0, 1 }))
                .reshape(x.shape().setDim(-1, n)).convert(x.dtype());
            return if (self.bias) |bias| scaled.add(bias.broadcast(scaled.shape(), &.{@intCast(scaled.rank() - 1)})) else scaled;
        }
        const block_m: i64 = @intCast(self.nvfp4_options.block_m);
        const padded = (std.math.divCeil(i64, rows, block_m) catch unreachable) * block_m;
        // A dense matrix is the one-expert case of ZML's existing native
        // block-scaled GEMM. Routing is static, with no token sorting.
        const result = zml.moe.triton.gemm(.{
            .input = input.values,
            .weight = self.weight.reshape(.{ .expert = 1, .out = n, .in = self.weight.dim(1) }),
            .input_scale = input.scales,
            .weight_scale = scales.reshape(.{ 1, n, scales.dim(1) }),
            .routing_weights = if (self.global_scale) |scale| scale.asScalar().broadcastLeft(.init(.{ rows, 1 }, .f32)) else null,
            .routing = .{
                .sorted_token_ids = Tensor.iota(.init(.{padded}, .i32), 0),
                .expert_ids = Tensor.scalar(0, .i32).broadcastLeft(.init(.{@divExact(padded, block_m)}, .i32)),
                .num_tokens_post_padded = Tensor.scalar(padded, .i32).reshape(.{1}),
                .max_num_tokens_padded = padded,
                .num_assignments = rows,
                .naive_block_assignment = false,
            },
            .expert_ids = Tensor.scalar(0, .i32).broadcastLeft(.init(.{ rows, 1 }, .i32)),
            .launch_config = .{ .block_size_m = self.nvfp4_options.block_m, .block_size_n = self.nvfp4_options.block_n, .block_size_k = self.nvfp4_options.block_k, .group_size_m = 1, .num_warps = self.nvfp4_options.warps, .num_stages = self.nvfp4_options.stages },
            .quant_scheme = if (self.native_nvfp4) .nvfp4 else .fp8_per_channel,
            .top_k = 1,
            .output_shape = .init(.{ .token = rows, .topk = 1, .out = n }, .bf16),
        }).reshape(x.shape().setDim(-1, n)).convert(x.dtype());
        return if (self.bias) |bias| result.add(bias.broadcast(result.shape(), &.{@intCast(result.rank() - 1)})) else result;
    }
};

const Norm = struct {
    weight: Tensor,
    bias: Tensor,

    fn init(store: View) Norm {
        return .{ .weight = store.createReplicatedTensor("weight", null), .bias = store.createReplicatedTensor("bias", null) };
    }

    fn forward(self: Norm, x: Tensor) Tensor {
        return (zml.nn.LayerNorm{ .weight = self.weight, .bias = self.bias }).forward(x);
    }
};

const Conv = struct {
    weight: Tensor,
    bias: ?Tensor,

    fn init(store: View) Conv {
        return .{
            .weight = store.createReplicatedTensor("weight", null),
            .bias = if (store.hasKey("bias")) store.createReplicatedTensor("bias", null) else null,
        };
    }

    fn forward1d(self: Conv, x: Tensor) Tensor {
        const padding = @divTrunc(self.weight.dim(2) - 1, 2);
        const y = Tensor.conv1d(x, self.weight, .{
            .padding = &.{ padding, padding },
            .feature_group_count = if (self.weight.dim(1) == 1) x.dim(1) else 1,
        });
        return if (self.bias) |bias| y.add(bias.broadcast(y.shape(), &.{1})) else y;
    }

    fn forward2d(self: Conv, x: Tensor, stride: i64) Tensor {
        const padding = @divTrunc(self.weight.dim(2) - 1, 2);
        const y = Tensor.conv2d(x, self.weight, .{
            .padding = &.{ padding, padding, padding, padding },
            .window_strides = &.{ stride, stride },
            .feature_group_count = if (self.weight.dim(1) == 1) x.dim(1) else 1,
        });
        return if (self.bias) |bias| y.add(bias.broadcast(y.shape(), &.{1})) else y;
    }
};

const FeedForward = struct {
    linear1: Linear,
    linear2: Linear,

    fn init(store: View, options: Nvfp4Options) FeedForward {
        var result: FeedForward = .{ .linear1 = .init(store.withPrefix("linear1")), .linear2 = .init(store.withPrefix("linear2")) };
        result.linear1.nvfp4_options = options;
        result.linear2.nvfp4_options = options;
        return result;
    }

    fn forward(self: FeedForward, x: Tensor) Tensor {
        return self.linear2.forward(self.linear1.forward(x).silu());
    }
};

const Attention = struct {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    relative_k_proj: Linear,
    bias_u: Tensor,
    bias_v: Tensor,

    fn init(store: View) Attention {
        return .{
            .q_proj = .init(store.withPrefix("q_proj")),
            .k_proj = .init(store.withPrefix("k_proj")),
            .v_proj = .init(store.withPrefix("v_proj")),
            .o_proj = .init(store.withPrefix("o_proj")),
            .relative_k_proj = .init(store.withPrefix("relative_k_proj")),
            .bias_u = store.createReplicatedTensor("bias_u", null),
            .bias_v = store.createReplicatedTensor("bias_v", null),
        };
    }

    fn forward(self: Attention, x: Tensor, positions: Tensor, heads: i64) Tensor {
        const batch = x.dim(0);
        const time = x.dim(1);
        const width = @divExact(x.dim(2), heads);
        const q = self.q_proj.forward(x).reshape(.{ batch, time, heads, width }).transpose(.{ 0, 2, 1, 3 });
        const k = self.k_proj.forward(x).reshape(.{ batch, time, heads, width }).transpose(.{ 0, 2, 1, 3 });
        const v = self.v_proj.forward(x).reshape(.{ batch, time, heads, width }).transpose(.{ 0, 2, 1, 3 });
        const p = self.relative_k_proj.forward(positions).reshape(.{ 1, 2 * time - 1, heads, width }).transpose(.{ 0, 2, 1, 3 }).broadcast(.init(.{ batch, heads, 2 * time - 1, width }, x.dtype()), &.{ 0, 1, 2, 3 });
        const qu = q.add(self.bias_u.broadcast(q.shape(), &.{ 1, 3 }));
        const qv = q.add(self.bias_v.broadcast(q.shape(), &.{ 1, 3 }));
        const content = qu.dotGeneral(k, &.{.{ 3, 3 }}, &.{ .{ 0, 0 }, .{ 1, 1 } });
        var relative = qv.dotGeneral(p, &.{.{ 3, 3 }}, &.{ .{ 0, 0 }, .{ 1, 1 } });
        const zero = Tensor.scalar(0, x.dtype()).broadcastLeft(.init(.{ batch, heads, time, 1 }, x.dtype()));
        relative = Tensor.concatenate(&.{ zero, relative }, 3).reshape(.{ batch, heads, 2 * time, time });
        relative = relative.slice(2, .{ .start = 1 }).reshape(.{ batch, heads, time, 2 * time - 1 });
        relative = relative.slice(3, .{ .end = time });
        const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(width)));
        const probabilities = content.add(relative).scale(scale).softmax(3);
        const attended = probabilities.dotGeneral(v, &.{.{ 3, 2 }}, &.{ .{ 0, 0 }, .{ 1, 1 } });
        return self.o_proj.forward(attended.transpose(.{ 0, 2, 1, 3 }).reshape(.{ batch, time, heads * width }));
    }
};

const ConformerConv = struct {
    pointwise_conv1: Conv,
    depthwise_conv: Conv,
    pointwise_conv2: Conv,
    norm: Norm,
    mean: Tensor,
    variance: Tensor,

    fn init(store: View) ConformerConv {
        const norm = store.withPrefix("norm");
        return .{
            .pointwise_conv1 = .init(store.withPrefix("pointwise_conv1")),
            .depthwise_conv = .init(store.withPrefix("depthwise_conv")),
            .pointwise_conv2 = .init(store.withPrefix("pointwise_conv2")),
            .norm = .init(norm),
            .mean = norm.createReplicatedTensor("running_mean", null),
            .variance = norm.createReplicatedTensor("running_var", null),
        };
    }

    fn forward(self: ConformerConv, input: Tensor) Tensor {
        var x = self.pointwise_conv1.forward1d(input.transpose(.{ 0, 2, 1 }));
        const halves = x.chunkExact(1, 2);
        x = self.depthwise_conv.forward1d(halves[0].mul(halves[1].sigmoid()));
        const scale = self.norm.weight.div(self.variance.addConstant(1e-5).sqrt());
        x = x.sub(self.mean.broadcast(x.shape(), &.{1})).mul(scale.broadcast(x.shape(), &.{1}));
        x = x.add(self.norm.bias.broadcast(x.shape(), &.{1})).silu();
        return self.pointwise_conv2.forward1d(x).transpose(.{ 0, 2, 1 });
    }
};

const Block = struct {
    feed_forward1: FeedForward,
    feed_forward2: FeedForward,
    self_attn: Attention,
    conv: ConformerConv,
    norm_feed_forward1: Norm,
    norm_feed_forward2: Norm,
    norm_self_att: Norm,
    norm_conv: Norm,
    norm_out: Norm,

    fn init(store: View, options: Nvfp4Options) Block {
        return .{
            .feed_forward1 = .init(store.withPrefix("feed_forward1"), options),
            .feed_forward2 = .init(store.withPrefix("feed_forward2"), options),
            .self_attn = .init(store.withPrefix("self_attn")),
            .conv = .init(store.withPrefix("conv")),
            .norm_feed_forward1 = .init(store.withPrefix("norm_feed_forward1")),
            .norm_feed_forward2 = .init(store.withPrefix("norm_feed_forward2")),
            .norm_self_att = .init(store.withPrefix("norm_self_att")),
            .norm_conv = .init(store.withPrefix("norm_conv")),
            .norm_out = .init(store.withPrefix("norm_out")),
        };
    }

    fn forward(self: Block, input: Tensor, positions: Tensor, heads: i64) Tensor {
        var x = input.add(self.feed_forward1.forward(self.norm_feed_forward1.forward(input)).scale(0.5));
        x = x.add(self.self_attn.forward(self.norm_self_att.forward(x), positions, heads));
        x = x.add(self.conv.forward(self.norm_conv.forward(x)));
        x = x.add(self.feed_forward2.forward(self.norm_feed_forward2.forward(x)).scale(0.5));
        return self.norm_out.forward(x);
    }
};

pub const Encoder = struct {
    config: Config,
    subsampling: [5]Conv,
    projection: Linear,
    layers: []Block,
    output_projection: Linear,

    pub fn init(allocator: std.mem.Allocator, store: View, config: Config) !Encoder {
        const subsampling = store.withPrefix("encoder.subsampling");
        const blocks = store.withPrefix("encoder.layers");
        const layers = try allocator.alloc(Block, config.num_hidden_layers);
        if (config.fp8_input_scales.len != 0 and config.fp8_input_scales.len != 4 * layers.len) return error.InvalidCalibration;
        for (layers, 0..) |*layer, index| {
            layer.* = .init(blocks.withLayer(index), config.nvfp4_options);
            if (config.fp8_input_scales.len != 0) {
                const scales = config.fp8_input_scales[index * 4 ..][0..4];
                layer.feed_forward1.linear1.static_input_scale = scales[0];
                layer.feed_forward1.linear2.static_input_scale = scales[1];
                layer.feed_forward2.linear1.static_input_scale = scales[2];
                layer.feed_forward2.linear2.static_input_scale = scales[3];
            }
        }
        return .{
            .config = config,
            .subsampling = .{
                .init(subsampling.withPrefix("layers.0")),
                .init(subsampling.withPrefix("layers.2")),
                .init(subsampling.withPrefix("layers.3")),
                .init(subsampling.withPrefix("layers.5")),
                .init(subsampling.withPrefix("layers.6")),
            },
            .projection = .init(subsampling.withPrefix("linear")),
            .layers = layers,
            .output_projection = .init(store.withPrefix("encoder_projector")),
        };
    }

    pub fn forward(self: Encoder, features: Tensor) Tensor {
        return self.forwardBatch(features).slice(0, .single(0));
    }

    pub fn forwardBatch(self: Encoder, features: Tensor) Tensor {
        var x = self.subsample(features);
        if (self.config.scale_input) x = x.scale(@sqrt(@as(f32, @floatFromInt(self.config.hidden_size))));
        const time = x.dim(1);
        const half = @divExact(self.config.hidden_size, 2);
        const indexes = Tensor.iota(.init(.{2 * time - 1}, .f32), 0).convert(.f32);
        const positions = indexes.scale(-1).addConstant(@as(f32, @floatFromInt(time - 1)));
        const exponent = Tensor.iota(.init(.{half}, .f32), 0).convert(.f32).scale(-2.0 * @log(@as(f32, 10000)) / @as(f32, @floatFromInt(self.config.hidden_size)));
        const angles = positions.broadcast(.init(.{ 2 * time - 1, half }, .f32), &.{0})
            .mul(exponent.exp().broadcast(.init(.{ 2 * time - 1, half }, .f32), &.{1}));
        const position_embeddings = Tensor.concatenate(&.{
            angles.sin().reshape(.{ 2 * time - 1, half, 1 }),
            angles.cos().reshape(.{ 2 * time - 1, half, 1 }),
        }, 2).reshape(.{ 1, 2 * time - 1, self.config.hidden_size });
        for (self.layers) |layer| x = layer.forward(x, position_embeddings.convert(x.dtype()), self.config.num_attention_heads);
        return self.output_projection.forward(x).convert(.f32);
    }

    fn subsample(self: Encoder, features: Tensor) Tensor {
        const Stem = struct {
            convs: [5]Conv,
            projection: Linear,
            fn forward(stem: @This(), input: Tensor) Tensor {
                const batch = input.dim(0);
                var x = input.convert(stem.convs[0].weight.dtype()).reshape(.{ batch, 1, input.dim(1), input.dim(2) });
                x = stem.convs[0].forward2d(x, 2).relu();
                x = stem.convs[2].forward2d(stem.convs[1].forward2d(x, 2), 1).relu();
                x = stem.convs[4].forward2d(stem.convs[3].forward2d(x, 2), 1).relu();
                return stem.projection.forward(x.transpose(.{ 0, 2, 1, 3 }).reshape(.{ batch, x.dim(2), x.dim(1) * x.dim(3) }));
            }
        };
        const stem: Stem = .{ .convs = self.subsampling, .projection = self.projection };
        const chunk = self.config.subsampling_batch_size;
        if (chunk == 0 or features.dim(0) <= chunk) return stem.forward(features);
        std.debug.assert(chunk > 0 and @mod(features.dim(0), chunk) == 0);
        const Loop = struct {
            stem: Stem,
            features: Tensor,
            chunk: i64,
            pub const State = struct { index: Tensor, output: Tensor };
            pub fn cond(ctx: @This(), s: State) Tensor {
                return s.index.cmp(.LT, Tensor.scalar(ctx.features.dim(0), .i32));
            }
            pub fn body(ctx: @This(), s: State) State {
                const part = ctx.stem.forward(ctx.features.slice(0, .dyn(s.index, ctx.chunk)));
                return .{ .index = s.index.addConstant(ctx.chunk), .output = s.output.dynamicUpdateSlice1d(part, 0, s.index) };
            }
        };
        return zml.ops.@"while"(Loop, .{ .stem = stem, .features = features, .chunk = chunk }, .{
            .index = Tensor.scalar(0, .i32),
            .output = Tensor.scalar(0, self.subsampling[0].weight.dtype()).broadcastLeft(.init(.{ features.dim(0), @divTrunc(features.dim(1) + 7, 8), self.config.hidden_size }, self.subsampling[0].weight.dtype())),
        }).output;
    }
};

const LstmLayer = struct {
    input: Linear,
    recurrent: Linear,
};

pub const Step = struct {
    embedding: Tensor,
    layers: []LstmLayer,
    projection: Linear,
    joint: Linear,

    pub fn init(allocator: std.mem.Allocator, store: View, config: Config) !Step {
        const layers = try allocator.alloc(LstmLayer, config.num_decoder_layers);
        var key: [64]u8 = undefined;
        for (layers, 0..) |*layer, index| {
            layer.* = .{
                .input = .{
                    .weight = store.createReplicatedTensor(try std.fmt.bufPrint(&key, "decoder.lstm.weight_ih_l{d}", .{index}), null),
                    .bias = store.createReplicatedTensor(try std.fmt.bufPrint(&key, "decoder.lstm.bias_ih_l{d}", .{index}), null),
                },
                .recurrent = .{
                    .weight = store.createReplicatedTensor(try std.fmt.bufPrint(&key, "decoder.lstm.weight_hh_l{d}", .{index}), null),
                    .bias = store.createReplicatedTensor(try std.fmt.bufPrint(&key, "decoder.lstm.bias_hh_l{d}", .{index}), null),
                },
            };
        }
        return .{
            .embedding = store.createReplicatedTensor("decoder.embedding.weight", null),
            .layers = layers,
            .projection = .init(store.withPrefix("decoder.decoder_projector")),
            .joint = .init(store.withPrefix("joint.head")),
        };
    }

    pub const Result = struct { logits: Tensor, hidden: Tensor, cell: Tensor };

    pub fn forward(self: Step, encoded: Tensor, frame: Tensor, token: Tensor, hidden: Tensor, cell: Tensor) Result {
        var x = self.embedding.slice(0, .dynSingle(token));
        var next_hidden: [8]Tensor = undefined;
        var next_cell: [8]Tensor = undefined;
        for (self.layers, 0..) |layer, index| {
            const gates = layer.input.forward(x).add(layer.recurrent.forward(hidden.slice(0, .single(@intCast(index))))).chunkExact(0, 4);
            const c = gates[1].sigmoid().mul(cell.slice(0, .single(@intCast(index)))).add(gates[0].sigmoid().mul(gates[2].tanh()));
            x = gates[3].sigmoid().mul(c.tanh());
            next_hidden[index] = x.reshape(.{ 1, x.dim(0) });
            next_cell[index] = c.reshape(.{ 1, c.dim(0) });
        }
        const logits = self.joint.forward(self.projection.forward(x).add(encoded.slice(0, .dynSingle(frame))).relu());
        return .{
            .logits = logits,
            .hidden = Tensor.concatenate(next_hidden[0..self.layers.len], 0),
            .cell = Tensor.concatenate(next_cell[0..self.layers.len], 0),
        };
    }

    pub fn forwardBatch(self: Step, encoded: Tensor, frame: Tensor, token: Tensor, hidden: Tensor, cell: Tensor) Result {
        const batch = token.dim(0);
        var x = self.embedding.withTags(.{ .v, .h }).gather(.{ .v = token.withTags(.{.b}) }, .{}).reshape(.{ batch, self.embedding.dim(1) });
        var next_hidden: [8]Tensor = undefined;
        var next_cell: [8]Tensor = undefined;
        for (self.layers, 0..) |layer, index| {
            const gates = layer.input.forward(x).add(layer.recurrent.forward(hidden.slice(0, .single(@intCast(index))))).chunkExact(1, 4);
            const c = gates[1].sigmoid().mul(cell.slice(0, .single(@intCast(index)))).add(gates[0].sigmoid().mul(gates[2].tanh()));
            x = gates[3].sigmoid().mul(c.tanh());
            next_hidden[index] = x.reshape(.{ 1, batch, x.dim(1) });
            next_cell[index] = c.reshape(.{ 1, batch, c.dim(1) });
        }
        const current = encoded.withTags(.{ .b, .t, .h }).gather(.{ .t = frame.withTags(.{.b}) }, .{}).reshape(.{ batch, encoded.dim(2) });
        return .{
            .logits = self.joint.forward(self.projection.forward(x).add(current).relu()),
            .hidden = Tensor.concatenate(next_hidden[0..self.layers.len], 0),
            .cell = Tensor.concatenate(next_cell[0..self.layers.len], 0),
        };
    }
};

/// Complete greedy decoding on device. Rows must have the same valid length;
/// the benchmark buckets by exact feature length, never by unmasked padding.
pub const Decode = struct {
    step: Step,
    config: Config,

    pub const Result = struct { tokens: Tensor, unfinished: Tensor };

    pub fn forward(self: Decode, encoded: Tensor) Result {
        const batch = encoded.dim(0);
        const capacity = encoded.dim(1) * @as(i64, @intCast(self.config.max_symbols_per_step));
        const Loop = struct {
            step: Step,
            config: Config,
            encoded: Tensor,
            pub const State = struct { frame: Tensor, token: Tensor, hidden: Tensor, cell: Tensor, tokens: Tensor, iteration: Tensor, symbols: Tensor };

            pub fn cond(ctx: @This(), s: State) Tensor {
                const active = s.frame.cmp(.LT, Tensor.scalar(ctx.encoded.dim(1), .i32)).logical(.AND, s.symbols.cmp(.LT, Tensor.scalar(ctx.config.max_symbols_per_step, .i32)));
                return active.any(0).asScalar().logical(.AND, s.iteration.cmp(.LT, Tensor.scalar(s.tokens.dim(0), .i32)));
            }

            pub fn body(ctx: @This(), s: State) State {
                const active = s.frame.cmp(.LT, Tensor.scalar(ctx.encoded.dim(1), .i32)).logical(.AND, s.symbols.cmp(.LT, Tensor.scalar(ctx.config.max_symbols_per_step, .i32)));
                const r = ctx.step.forwardBatch(ctx.encoded, s.frame.minimum(Tensor.scalar(ctx.encoded.dim(1) - 1, .i32)), s.token, s.hidden, s.cell);
                const predicted = r.logits.slice(1, .{ .end = @intCast(ctx.config.vocab_size) }).argMax(1).indices.squeeze(1).convert(.i32);
                const duration_idx = r.logits.slice(1, .{ .start = @intCast(ctx.config.vocab_size) }).argMax(1).indices.squeeze(1);
                const durations = Tensor.constantTensor(.init(.{ctx.config.durations.len}, .i32), std.mem.sliceAsBytes(ctx.config.durations));
                const advance = durations.withTags(.{.d}).gather(.{ .d = duration_idx.withTags(.{.b}) }, .{}).reshape(.{predicted.dim(0)});
                const blank = predicted.cmp(.EQ, Tensor.scalar(ctx.config.blank_token_id, .i32));
                const emit = active.logical(.AND, blank.not());
                const offset = blank.select(advance.maximum(Tensor.scalar(1, .i32)), advance);
                const state_mask = emit.broadcast(s.hidden.shape().withDtype(.bool), &.{1});
                return .{
                    .frame = active.select(s.frame.add(offset), s.frame),
                    .token = emit.select(predicted, s.token),
                    .hidden = state_mask.select(r.hidden, s.hidden),
                    .cell = state_mask.select(r.cell, s.cell),
                    .tokens = s.tokens.dynamicUpdateSlice1d(emit.select(predicted, Tensor.scalar(ctx.config.blank_token_id, .i32)).reshape(.{ 1, predicted.dim(0) }), 0, s.iteration),
                    .iteration = s.iteration.addConstant(1),
                    .symbols = offset.cmp(.EQ, Tensor.scalar(0, .i32)).select(s.symbols.addConstant(1), Tensor.scalar(0, .i32)),
                };
            }
        };
        const state_shape = zml.Shape.init(.{ self.config.num_decoder_layers, batch, self.config.decoder_hidden_size }, .f32);
        const state = zml.ops.@"while"(Loop, .{ .step = self.step, .config = self.config, .encoded = encoded }, .{
            .frame = Tensor.scalar(0, .i32).broadcastLeft(.init(.{batch}, .i32)),
            .token = Tensor.scalar(self.config.blank_token_id, .i32).broadcastLeft(.init(.{batch}, .i32)),
            .hidden = Tensor.scalar(0, .f32).broadcastLeft(state_shape),
            .cell = Tensor.scalar(0, .f32).broadcastLeft(state_shape),
            .tokens = Tensor.scalar(self.config.blank_token_id, .i32).broadcastLeft(.init(.{ capacity, batch }, .i32)),
            .iteration = Tensor.scalar(0, .i32),
            .symbols = Tensor.scalar(0, .i32).broadcastLeft(.init(.{batch}, .i32)),
        });
        return .{ .tokens = state.tokens, .unfinished = state.frame.cmp(.LT, Tensor.scalar(encoded.dim(1), .i32)) };
    }
};

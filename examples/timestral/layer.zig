const std = @import("std");
const zml = @import("zml");
const stdx = zml.stdx;

const debug = @import("./debug.zig");
const domain = @import("./domain.zig");

const assertTags = debug.assertTags;
const assertedTags = debug.assertedTags;
const Tensor = zml.Tensor;
const TwoStreamsTensor = domain.TwoStreamsTensor;

pub const RmsNorm = struct {
    /// `{.hidden}` learned scale.
    scale: Tensor,
    eps: f32,

    pub fn init(store: zml.io.TensorStore.View, eps: f32) RmsNorm {
        return .{
            .scale = store.createTensor(
                "scale",
                .{.hidden},
                .replicated,
                .{ .hidden = .replicated },
            ),
            .eps = eps,
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(RmsNorm)) void {
        buf.scale.deinit();
    }

    /// Normalizes over `.hidden`, in f32, then casts back to the input dtype before scaling.
    pub fn forward(self: RmsNorm, x: Tensor) Tensor {
        const out = zml.nn.rmsNorm(x, .hidden, self.eps);
        const scale = self.scale.convert(out.dtype()).broad(out.shape());
        return .mul(out, scale);
    }
};

/// Rotary position embedding (sin/cos concatenation), with partial rotation.
///
/// Only the first `rotary_dim` dimensions of each head rotate. The inverse-frequency
/// table is zero-padded past `rotary_dim / 2`, so the remaining dimensions get `cos=1`,
/// `sin=0`, which is the identity rotation.
pub const SinCosRope = struct {
    /// Head dimension.
    dim: u32,
    base: f32,
    rotary_dim: u32,
    /// Output dtype of the `cos`/`sin` tables.
    dtype: zml.DataType,

    pub const CosSin = struct {
        cos: Tensor,
        sin: Tensor,
    };

    /// `dim / 2` f32 inverse frequencies, zero past `rotary_dim / 2`.
    fn invFreq(self: SinCosRope) Tensor {
        const idx: Tensor = .arange(.{ .end = self.rotary_dim, .step = 2 }, .f32);
        const exponent = idx.divByConst(@as(f32, @floatFromInt(self.rotary_dim)));
        const base: Tensor = .scalar(self.base, .f32);
        const rotating = Tensor.scalar(1.0, .f32).broad(exponent.shape())
            .div(base.broad(exponent.shape()).pow(exponent));
        const n_pad = self.dim / 2 - self.rotary_dim / 2;
        const out = if (n_pad == 0)
            rotating
        else
            Tensor.concatenate(&.{ rotating, .zeroes(.init(.{n_pad}, .f32)) }, 0);
        return out;
    }

    /// `(cos, sin)` tables in `dtype`, each `positions.shape ++ {axis = dim}`, for integer `positions` of any shape.
    pub fn forward(self: SinCosRope, positions: Tensor, axis: anytype) CosSin {
        stdx.debug.assert(positions.rank() == 2, "positions must be 2D", .{});

        const inv_freq = self.invFreq().withTags(.{axis}).appendAxes(.{.d});
        const pos = positions.appendAxes(.{.d}).convert(.f32);

        const freqs: Tensor = .dot(pos, inv_freq, .d);
        const emb: Tensor = .concatenate(&.{ freqs, freqs }, axis);
        return .{
            .cos = emb.cos().convert(self.dtype),
            .sin = emb.sin().convert(self.dtype),
        };
    }
};

pub const ResidualBlock = struct {
    hidden_layer: zml.nn.Linear,
    output_layer: zml.nn.Linear,
    residual_layer: zml.nn.Linear,

    pub fn init(store: zml.io.TensorStore.View) ResidualBlock {
        return .{
            .hidden_layer = loadLinear(store.withPrefix("hidden_layer"), .{ .h, .in }),
            .output_layer = loadLinear(store.withPrefix("output_layer"), .{ .out, .h }),
            .residual_layer = loadLinear(store.withPrefix("residual_layer"), .{ .out, .in }),
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(ResidualBlock)) void {
        zml.nn.Linear.unloadBuffers(&buf.hidden_layer);
        zml.nn.Linear.unloadBuffers(&buf.output_layer);
        zml.nn.Linear.unloadBuffers(&buf.residual_layer);
    }

    /// `x` has an `.in` axis; the output has it replaced by `.out`.
    pub fn forward(self: ResidualBlock, x: Tensor) Tensor {
        const h = self.hidden_layer.forward(x, x.dtype()).silu();
        const out = self.output_layer.forward(h, h.dtype());
        return out.add(self.residual_layer.forward(x, x.dtype()));
    }
};

/// SwiGLU MLP with one fused input projection; computes `gate * silu(up)`.
pub const FusedSwiGlu = struct {
    /// `{.out = 2 * hidden_dim, .in = d}`, fused gate and up projections.
    w12: zml.nn.Linear,
    /// `{.out = d, .in = hidden_dim}` output projection.
    w3: zml.nn.Linear,

    pub fn init(store: zml.io.TensorStore.View) FusedSwiGlu {
        return .{
            .w12 = loadLinear(store.withPrefix("w12"), .{ .out, .in }),
            .w3 = loadLinear(store.withPrefix("w3"), .{ .out, .in }),
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(FusedSwiGlu)) void {
        zml.nn.Linear.unloadBuffers(&buf.w12);
        zml.nn.Linear.unloadBuffers(&buf.w3);
    }

    /// `x` has a `.d` axis; the output has the same shape.
    pub fn forward(self: FusedSwiGlu, x: Tensor) Tensor {
        const gate, const up = self.w12.forward(x.renameTag(.hidden, .in), x.dtype()).chunkExact(.out, 2);
        const h = gate.mul(up.silu()).renameTag(.out, .in);
        return self.w3.forward(h, x.dtype()).renameTag(.out, .hidden);
    }
};

/// Multi-head attention.
///
/// If passed through, applies RoPE. With the `sdpa_sigmoid` gate, the attention output is
/// multiplied by `sigmoid(x @ W_g)` before the output projection.
pub const Attention = struct {
    pub const AttentionGate = enum { none, sdpa_sigmoid };

    const AnyMask = union(enum) {
        mask: Tensor,
        two_stream_mask: TwoStreamsTensor,
    };

    const Options = struct {
        num_heads: u32,
        /// With a two-stream mask, attend the encoder and decoder queries separately
        /// instead of computing the full (encoder + decoder)² scores.
        split_context_horizon_attn: bool,
    };

    options: Options,
    wQKV: zml.nn.Linear,
    wO: zml.nn.Linear,
    /// Present iff the gate is `sdpa_sigmoid`.
    gate: ?zml.nn.Linear,

    pub fn embedDim(self: Attention) i64 {
        return self.wQKV.weight.dim(.in);
    }

    pub fn headDim(self: Attention) i64 {
        return @divExact(self.embedDim(), self.options.num_heads);
    }

    pub fn init(store: zml.io.TensorStore.View, options: Options) Attention {
        const gate = if (store.hasKey("_gate"))
            loadLinear(store.withPrefix("_gate"), .{ .d, .in })
        else
            null;
        return .{
            .options = options,
            .wQKV = loadLinear(store.withPrefix("wQKV"), .{ .qkv_proj, .in }),
            .wO = loadLinear(store.withPrefix("wO"), .{ .out, .d }),
            .gate = gate,
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(Attention)) void {
        zml.nn.Linear.unloadBuffers(&buf.wQKV);
        zml.nn.Linear.unloadBuffers(&buf.wO);
        if (buf.gate) |*g| zml.nn.Linear.unloadBuffers(g);
    }

    /// Attend over `seq_axis` of `x`; all other axes of `x` (besides `hidden_axis`) are batch axes.
    ///
    /// - `x`: carries `seq_axis` and `hidden_axis`, plus any batch axes.
    /// - `mask`: boolean, `true` where attention is allowed; carries `.q` and `.k` (query/key
    ///   positions along `seq_axis`) and must broadcast to the attention scores.
    /// - `rope`: optional; `cos`/`sin` carry `seq_axis` and `.hd`, plus a subset of `x`'s batch axes.
    ///
    /// Returns a tensor with the same tags as `x`.
    pub fn forward(
        self: Attention,
        x: Tensor,
        mask: AnyMask,
        seq_axis: anytype,
        hidden_axis: anytype,
        rope: ?SinCosRope.CosSin,
    ) Tensor {
        // Project input: `hidden_axis` -> `.qkv_proj`
        const qkv_proj = self.wQKV.forward(x.renameTag(hidden_axis, .in), x.dtype());

        // Split dimension: `.qkv_proj` -> `.hd, .h`
        var qkv = self.splitQKV(qkv_proj);
        if (rope) |rp| qkv = applyRotary(qkv, rp, .hd);

        // Rename for sdpa: `seq_axis` -> `.q` / `.k`
        qkv.q = qkv.q.renameTag(seq_axis, .q);
        qkv.k = qkv.k.renameTag(seq_axis, .k);
        qkv.v = qkv.v.renameTag(seq_axis, .k);

        var h: Tensor = switch (mask) {
            .mask => |m| sdpa(qkv, m),
            .two_stream_mask => |m| t: {
                if (!self.options.split_context_horizon_attn) break :t sdpa(qkv, m.all(.k, .q));

                const n = m.enc_to_enc.dim(.k);

                const enc_qkv: QKV = .{
                    .q = qkv.q.slice(.q, .{ .end = n }),
                    .k = qkv.k.slice(.k, .{ .end = n }),
                    .v = qkv.v.slice(.k, .{ .end = n }),
                };
                const enc = sdpa(enc_qkv, m.enc_to_enc);

                const dec_qkv: QKV = .{
                    .q = qkv.q.slice(.q, .{ .start = n }),
                    .k = qkv.k,
                    .v = qkv.v,
                };
                const dec = sdpa(dec_qkv, m.decToAll(.k));

                break :t .concatenate(&.{ enc, dec }, .q);
            },
        };
        h = h.mergeTranspose(.{ .h, .hd }, .d).renameTag(.q, seq_axis);

        if (self.gate) |gate| {
            const g = gate.forward(x.renameTag(hidden_axis, .in), x.dtype());
            h = .mul(h, g.sigmoid());
        }
        return self.wO.forward(h, h.dtype()).renameTag(.out, hidden_axis);
    }

    const QKV = struct {
        q: Tensor,
        k: Tensor,
        v: Tensor,
    };

    /// Split the input into Q, K, V heads.
    fn splitQKV(self: Attention, qkv: Tensor) QKV {
        const q, const k, const v = qkv.splitAxis(.qkv_proj, .{
            .qkv = 3,
            .hd = self.headDim(),
            .h = self.options.num_heads,
        }).chunkExact(.qkv, 3);
        return .{
            .q = q.squeeze(.qkv),
            .k = k.squeeze(.qkv),
            .v = v.squeeze(.qkv),
        };
    }

    fn rotateHalf(x: Tensor, axis: anytype) Tensor {
        stdx.debug.assert(x.dim(axis) >= 0, "Must know axis dimension", .{});
        const midpoint = @divTrunc(x.dim(axis), 2);
        const x1 = x.slice(axis, .{ .end = midpoint });
        const x2 = x.slice(axis, .{ .start = midpoint });
        return .concatenate(&.{ x2.negate(), x1 }, axis);
    }

    /// Rotate `q`, `k` along `axis` (the head dim, e.g. `.hd`).
    ///
    /// `cos`/`sin` must carry `axis` and a subset of `q`'s other axes; they are broadcast to `q`'s shape
    /// (e.g. over the heads axis `.h`).
    fn applyRotary(qkv: QKV, rope: SinCosRope.CosSin, axis: anytype) QKV {
        const shape = qkv.q.shape();
        const cos = rope.cos.broad(shape);
        const sin = rope.sin.broad(shape);
        const q: Tensor = .add(.mul(qkv.q, cos), .mul(rotateHalf(qkv.q, axis), sin));
        const k: Tensor = .add(.mul(qkv.k, cos), .mul(rotateHalf(qkv.k, axis), sin));
        return .{ .q = q, .k = k, .v = qkv.v };
    }

    /// Scaled dot-product attention; `q`, `k`, `v` carry `.head` and `.head_dim` axes.
    ///
    /// `mask` is boolean, true = attend. Returns `.head` and `.head_dim` merged (head-major) into `.hidden`.
    fn sdpa(qkv: QKV, mask: Tensor) Tensor {
        const dtype = qkv.q.dtype();
        const attn_mask = mask.select(.scalar(0, dtype), .scalar(-std.math.inf(f32), dtype));

        return zml.nn.sdpa(qkv.q, qkv.k, qkv.v, .{ .attn_mask = attn_mask });
    }
};

/// Multi-head attention over the time or variate axis.
///
/// Time attention applies RoPE; variate attention has no positional encoding. With the
/// `sdpa_sigmoid` gate, the attention output is multiplied by `sigmoid(x @ W_g)` before
/// the output projection.
/// The attention(s) of one layer kind, in order, each a pre-norm residual, then one MLP.
pub const TransformerBlock = struct {
    pub const Kind = enum { time, variate };

    pub const Mask = struct {
        time: TwoStreamsTensor,
        variate: Tensor,
    };

    /// Ordered attention axes each layer kind runs before its shared MLP.
    pub const KindList = struct {
        pub const max_size = 2;
        inner: stdx.BoundedArray(Kind, max_size),

        pub fn fromString(s: []const u8) ?KindList {
            if (std.ascii.eqlIgnoreCase(s, "time")) {
                return .{ .inner = .init(&.{.time}) };
            } else if (std.ascii.eqlIgnoreCase(s, "time_variate")) {
                return .{ .inner = .init(&.{ .time, .variate }) };
            } else if (std.ascii.eqlIgnoreCase(s, "variate")) {
                return .{ .inner = .init(&.{.variate}) };
            } else if (std.ascii.eqlIgnoreCase(s, "variate_time")) {
                return .{ .inner = .init(&.{ .variate, .time }) };
            }
            return null;
        }

        pub fn jsonParse(
            allocator: std.mem.Allocator,
            source: anytype,
            options: std.json.ParseOptions,
        ) !KindList {
            const s = try std.json.innerParse([]const u8, allocator, source, options);
            return fromString(s) orelse error.InvalidCharacter;
        }
    };

    /// Normalize input and dispatch attention between time and variate coordinates.
    const AttentionBlock = struct {
        attention: Attention,
        norm: RmsNorm,
        kind: Kind,

        pub fn unloadBuffers(buf: *zml.Bufferized(AttentionBlock)) void {
            Attention.unloadBuffers(&buf.attention);
            RmsNorm.unloadBuffers(&buf.norm);
        }

        pub fn forward(
            self: AttentionBlock,
            x: Tensor,
            mask: Mask,
            rope: SinCosRope.CosSin,
        ) Tensor {
            assertTags(x, .{ .row, .token, .hidden });
            assertTags(mask.time.enc_to_enc, .{ .row, .token_q, .token_k });
            assertTags(mask.variate, .{ .token, .row_q, .row_k });
            assertTags(rope.cos, .{ .row, .token, .hd });

            var h: Tensor = self.norm.forward(x);
            if (self.kind == .time) {
                const msk = mask.time.renameTag(.token_k, .k).renameTag(.token_q, .q);
                h = self.attention.forward(h, .{ .two_stream_mask = msk }, .token, .hidden, rope);
            } else {
                const msk = mask.variate.renameTag(.row_q, .q).renameTag(.row_k, .k);
                h = self.attention.forward(h, .{ .mask = msk }, .row, .hidden, null);
            }

            const out: Tensor = .add(x, h);
            return assertedTags(out, .{ .row, .token, .hidden });
        }
    };

    const AttentionBlockList = stdx.BoundedArray(AttentionBlock, KindList.max_size);

    attns: AttentionBlockList,
    mlp_norm: RmsNorm,
    mlp: FusedSwiGlu,

    pub const Options = struct {
        num_heads: u32,
        eps: f32,
        split_context_horizon_attn: bool,
    };

    pub fn init(store: zml.io.TensorStore.View, options: Options, kinds: KindList) TransformerBlock {
        var attns: AttentionBlockList = .empty;
        const attns_store = store.withPrefix("attns");
        const attn_norms_store = store.withPrefix("attn_norms");
        for (kinds.inner.slice(), 0..) |kd, i| {
            const attention: Attention = .init(
                attns_store.withLayer(i),
                .{
                    .num_heads = options.num_heads,
                    .split_context_horizon_attn = options.split_context_horizon_attn,
                },
            );
            const norm: RmsNorm = .init(attn_norms_store.withLayer(i), options.eps);
            attns.appendAssumeCapacity(.{ .attention = attention, .norm = norm, .kind = kd });
        }
        return .{
            .attns = attns,
            .mlp_norm = .init(store.withPrefix("mlp_norm"), options.eps),
            .mlp = .init(store.withPrefix("mlp")),
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(TransformerBlock)) void {
        for (buf.attns.slice()) |*an| {
            AttentionBlock.unloadBuffers(an);
        }
        RmsNorm.unloadBuffers(&buf.mlp_norm);
        FusedSwiGlu.unloadBuffers(&buf.mlp);
    }

    pub fn forward(self: TransformerBlock, x: Tensor, mask: Mask, rope: SinCosRope.CosSin) Tensor {
        var h = x;
        for (self.attns.slice()) |an| {
            h = an.forward(h, mask, rope);
        }
        const normed = self.mlp_norm.forward(h);
        return .add(h, self.mlp.forward(normed));
    }
};

/// Load a replicated linear layer with `weight` tagged `{out, in}` and `bias` tagged `{out}`.
fn loadLinear(store: zml.io.TensorStore.View, tags: anytype) zml.nn.Linear {
    const out, const in = tags;
    return .init(
        store.createTensor("weight", .{ out, in }, .replicated, .{}),
        store.maybeCreateTensor("bias", .{out}, .replicated, .{}),
        in,
    );
}

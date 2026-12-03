const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const scaling = @import("./scaling.zig");
const layer = @import("./layer.zig");
const masking = @import("./masking.zig");
const debug = @import("./debug.zig");
const meta = @import("./meta.zig");

const assertTags = debug.assertTags;
const assertedTags = debug.assertedTags;
const Tensor = zml.Tensor;

pub const Config = struct {
    pub const KindList = layer.TransformerBlock.KindList;
    pub const AttentionGate = layer.Attention.AttentionGate;

    patch_size: u32,
    d_model: u32,
    num_heads: u32,
    mlp_hidden_dim: u32,
    block_schedule: []const KindList,
    quantile_knots: []const f32,
    block_size: u32,
    context_length: u32,
    rope_theta: f32,
    rope_partial_factor: f32,
    norm_eps: f32,
    attn_bias: bool,
    mlp_bias: bool,
    time_attn_gate: AttentionGate,
    variate_attn_gate: AttentionGate,
    minimum_scale: f32,
    use_asinh: bool,
    stabilize_with_global: bool,
    covariate_enabled: bool,
    split_context_horizon_attn: bool,
    attend_missing_patches: bool,
    quantile_width_factor: f32,

    pub fn headDim(self: Config) u32 {
        return self.d_model / self.num_heads;
    }

    /// Head dimensions rotated by RoPE; the rest pass through unrotated.
    pub fn ropeDim(self: Config) u32 {
        const head_dim: f64 = @floatFromInt(self.headDim());
        return @intFromFloat(head_dim * self.rope_partial_factor);
    }

    pub fn numQuantiles(self: Config) u32 {
        return @intCast(self.quantile_knots.len);
    }

    pub fn medianIndex(self: Config) u32 {
        const m = std.mem.findScalar(f32, self.quantile_knots, 0.5);
        if (m == null) @panic("Median level 0.5 is required");
        return @intCast(m.?);
    }

    pub fn pick(self: Config, comptime SubConf: type) SubConf {
        return meta.shallowPick(self, SubConf);
    }
};

pub const Roles = enum(u8) {
    target = 0,
    past_covariate = 1,
    know_covariate = 2,
};

// TODO we will need to merge all inputs into one (with roles) to handle fixed shape.
// TODO missing left pad_to_patch when not a multiple of 32
pub const PreProcessor = struct {
    /// Series whose dimensions are predicted.
    pub const TargetsSeries = struct {
        values: Tensor,
        mask: Tensor,

        /// Compute mask from infinite and NaN data and replace missing values.
        ///
        /// Input tensor with dimensions {.batch, .variate, .time}
        pub fn make(targets: Tensor) TargetsSeries {
            assertTags(targets, .{ .batch, .variate, .time });

            const mask = targets.isFinite(); // exclude NaN and inf
            const values = mask.select(targets, .scalar(0, targets.dtype()));

            return .{
                .values = assertedTags(values, .{ .batch, .variate, .time }),
                .mask = assertedTags(mask, .{ .batch, .variate, .time }),
            };
        }
    };

    pub const Rows = struct {
        /// Time series and covariate values.
        values: Tensor,
        /// Validity mask.
        mask: Tensor,
        /// Type of the time series covariate (target, past only, or known future).
        roles: Tensor,
        /// Index in the batch.
        group: Tensor,

        pub fn make(targets: TargetsSeries) Rows {
            assertTags(targets.values, .{ .batch, .variate, .time });
            assertTags(targets.mask, .{ .batch, .variate, .time });

            const n_batch = targets.values.dim(.batch);
            const n_variate = targets.values.dim(.variate);

            const values = ffillMissing(targets.values, targets.mask, .time);
            const roles = Tensor.scalar(@backingInt(Roles.target), .u8)
                .broad(.init(.{ .batch = n_batch, .variate = n_variate }, .u8));
            const group = Tensor.arange(.{ .end = n_batch }, .u32)
                .withTags(.{.batch})
                .broad(roles.shape().withDtype(.u32));

            return .{
                .values = assertedTags(asRows(values), .{ .row, .time }),
                .mask = assertedTags(asRows(targets.mask), .{ .row, .time }),
                .roles = assertedTags(asRows(roles), .{.row}),
                .group = assertedTags(asRows(group), .{.row}),
            };
        }

        pub fn asRows(x: Tensor) Tensor {
            return x.merge(.{ .row = .{ .batch, .variate } });
        }

        /// Forward-fill unobserved positions.
        /// Leading unobserved positions are forward filled with the unobserved value.
        fn ffillMissing(inputs: Tensor, mask: Tensor, axis: anytype) Tensor {
            // A tensor like inputs with an arange across axis.
            // We replaced the masked indices with preceding non masked index.
            var idx = Tensor.iota(inputs.shape(), axis);
            idx = mask.select(idx, .scalar(0, idx.dtype()));
            idx = idx.cumulativeMax(axis);

            // Gather indices to forward fill masked values.
            const ax = inputs.axis(axis);
            return zml.ops.gather(
                inputs,
                &.{ax},
                &.{idx.renameTag(ax, ._gather_axis)}, // gathered axis must not share its tag with inputs
                .{ .indices_are_sorted = true },
            ).renameTag(._gather_axis, inputs.shape().tag(ax));
        }
    };

    pub fn forward(targets: Tensor) Rows {
        assertTags(targets, .{ .batch, .variate, .time });
        return .make(.make(targets));
    }
};

pub const PatchBuilder = struct {
    pub const Options = struct {
        minimum_scale: f32,
        patch_size: u32,
        scale_factor_exponent: f32 = 10.0,
        stabilize_with_global: bool,
        use_asinh: bool,
    };

    options: Options,

    pub const PatchRows = struct {
        values: Tensor,
        mask: Tensor,
    };

    pub const Output = struct {
        rows: PatchRows,
        stats: scaling.LocationScales,
    };

    /// Scale input time series patch-wise.
    ///
    /// Input and output rows are in shape `{.row, .time}`.
    pub fn forward(self: PatchBuilder, rows: PreProcessor.Rows) Output {
        assertTags(rows.values, .{ .row, .time });
        assertTags(rows.mask, .{ .row, .time });
        // Scaling locations and scale for all timesteps
        var time_stats = scaling.computeCausalStatistics(
            rows.values,
            rows.mask,
            .{
                .minimum_scale = self.options.minimum_scale,
                .stabilize_with_global = self.options.stabilize_with_global,
            },
            .time,
        );
        // Use only the last value in each patch for its whole patch
        const ps: u31 = @intCast(self.options.patch_size);
        time_stats.scales = scaling.patchwiseBroadcastLast(time_stats.scales, .time, ps);
        time_stats.locations = scaling.patchwiseBroadcastLast(time_stats.locations, .time, ps);
        // Scale inputs with locations and scales
        const scaled = scaling.scaleByAffineAsinh(rows.values, rows.mask, time_stats, self.options.use_asinh);

        // Preserve only one value per patch in the stats (the broadcased one)
        const locations = self.toPatches(time_stats.locations).slice(.patch_time, .single(0));
        const scales = self.toPatches(time_stats.scales).slice(.patch_time, .single(0));

        return .{
            .rows = .{
                .values = assertedTags(self.toPatches(scaled), .{ .row, .token, .patch_time }),
                .mask = assertedTags(self.toPatches(rows.mask), .{ .row, .token, .patch_time }),
            },
            .stats = .{
                .locations = assertedTags(locations, .{ .row, .token }),
                .scales = assertedTags(scales, .{ .row, .token }),
            },
        };
    }

    /// Denormalize with last values in the input.
    pub fn denormalize(self: PatchBuilder, y: Tensor, stats: scaling.LocationScales) Tensor {
        assertTags(y, .{ .row, .time, .quantile });
        assertTags(stats.locations, .{ .row, .token });
        assertTags(stats.scales, .{ .row, .token });

        const last_loc = stats.locations.slice(.token, .single(-1)).broad(y.shape());
        const last_scale = stats.scales.slice(.token, .single(-1)).broad(y.shape());

        const out = scaling.denormalizeQuantiles(
            y,
            .{ .locations = last_loc, .scales = last_scale },
            self.options.use_asinh,
            .quantile,
        );
        return assertedTags(out, .{ .row, .time, .quantile });
    }

    /// Split the `.time` axis into a `.token` sequence axis and a `.patch_time` patch dimension.
    pub fn toPatches(self: PatchBuilder, x: Tensor) Tensor {
        return x.splitAxis(.time, .{ .token = .auto, .patch_time = self.options.patch_size });
    }
};

pub const PatchRepresentation = struct {
    patch_size: u32,
    patch_proj: layer.ResidualBlock,
    forecast_query: Tensor,

    pub fn init(store: zml.io.TensorStore.View, patch_size: u32) PatchRepresentation {
        const query = store.createTensor("forecast_query", .{.hidden}, .replicated, .{ .hidden = .replicated });
        return .{
            .patch_size = patch_size,
            .patch_proj = .init(store.withPrefix("patch_proj")),
            .forecast_query = query,
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(PatchRepresentation)) void {
        layer.ResidualBlock.unloadBuffers(&buf.patch_proj);
        buf.forecast_query.deinit();
    }

    /// Embed `{.row, .time}` rows into `{.row, .token, .hidden}` patch tokens.
    pub fn forward(self: *const PatchRepresentation, rows: PatchBuilder.PatchRows) Tensor {
        assertTags(rows.values, .{ .row, .token, .patch_time });
        assertTags(rows.mask, .{ .row, .token, .patch_time });
        const dtype = rows.values.dtype();
        const x: Tensor = .concatenate(&[_]Tensor{ rows.values, rows.mask.not().convert(dtype) }, .patch_time);
        const out = self.patch_proj.forward(x.renameTag(.patch_time, .in)).renameTag(.out, .hidden);
        return assertedTags(out, .{ .row, .token, .hidden });
    }

    pub fn forecast_tokens(self: *const PatchRepresentation, rows: i64, n_patches: i64) Tensor {
        assertTags(self.forecast_query, .{.hidden});
        const token = self.forecast_query.reshape(.{ .row = 1, .token = 1, .hidden = .auto });
        return token.broad(token.shape().setDim(.row, rows).setDim(.token, n_patches));
    }
};

pub const AttentionLocator = struct {
    pub const Options = struct {
        attend_missing_patches: bool,
    };

    options: Options,
    horizon_patches: u32,

    pub const Location = struct {
        time_mask: Tensor,
        variate_mask: Tensor,
        positions: Tensor,
    };

    pub fn forward(self: *const AttentionLocator, observed: Tensor, group: Tensor) Location {
        assertTags(observed, .{ .row, .token, .patch_time });
        const observed_patches = observed.any(.patch_time).squeeze(.patch_time);

        const context_masks = masking.Context.forward(observed_patches, self.options.attend_missing_patches);
        const time_mask = masking.Window.forward(context_masks.attended, self.horizon_patches);
        const variate_mask = masking.Variate.forward(context_masks.attended, group, self.horizon_patches);
        const positions = masking.Position.forward(observed_patches, group, self.horizon_patches);

        return .{
            .time_mask = assertedTags(time_mask, .{ .row, .token_q, .token_k }),
            .variate_mask = assertedTags(variate_mask, .{ .token, .row_q, .row_k }),
            .positions = assertedTags(positions, .{ .row, .token }),
        };
    }
};

pub const Transformer = struct {
    pub const Options = struct {
        d_model: u32,
        rope_theta: f32,
        rope_dim: u32,
        num_heads: u32,
        norm_eps: f32,
        block_schedule: []const layer.TransformerBlock.KindList,
    };

    layers: []layer.TransformerBlock,
    rope: layer.SinCosRope,
    out_norm: layer.RmsNorm,

    pub fn init(
        allocator: std.mem.Allocator,
        store: zml.io.TensorStore.View,
        options: Options,
    ) Transformer {
        const layers = allocator.alloc(layer.TransformerBlock, options.block_schedule.len) catch @panic("OOM");
        const layer_store = store.withPrefix("layers");
        for (layers, options.block_schedule, 0..) |*lay, *bs, i| {
            lay.* = .init(
                layer_store.withLayer(i),
                .{ .num_heads = options.num_heads, .eps = options.norm_eps },
                bs.*,
            );
        }

        return .{
            .layers = layers,
            .rope = .{
                .dim = options.d_model / options.num_heads,
                .rotary_dim = options.rope_dim,
                .base = options.rope_theta,
                .dtype = .f32,
            },
            .out_norm = .init(store.withPrefix("out_norm"), options.norm_eps),
        };
    }

    pub fn deinit(self: Transformer, allocator: std.mem.Allocator) void {
        allocator.free(self.layers);
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(Transformer), allocator: std.mem.Allocator) void {
        for (buf.layers) |*tb| {
            layer.TransformerBlock.unloadBuffers(tb);
        }
        allocator.free(buf.layers);
        layer.RmsNorm.unloadBuffers(&buf.out_norm);
    }

    pub const Inputs = struct {
        inputs: Tensor,
        time_mask: Tensor,
        variate_mask: Tensor,
        positions: Tensor,
    };

    /// Run the stack on `inputs` `(R, N, D)` with integer time `positions` `(R, N)`."""
    pub fn forward(self: Transformer, x: Inputs) Tensor {
        assertTags(x.inputs, .{ .row, .token, .hidden });
        assertTags(x.positions, .{ .row, .token });
        assertTags(x.variate_mask, .{ .token, .row_q, .row_k });
        assertTags(x.time_mask, .{ .row, .token_q, .token_k });

        const cos_sin = self.rope.forward(x.positions, .hd);
        assertTags(cos_sin.cos, .{ .row, .token, .hd });

        var h = x.inputs;
        for (self.layers) |lay| {
            h = lay.forward(.{
                .inputs = h,
                .time_mask = x.time_mask,
                .variate_mask = x.variate_mask,
                .cos_sin = cos_sin,
            });
        }
        return self.out_norm.forward(h);
    }
};

/// Map each decoder token to `patch_size` monotone quantile vectors in normalized space.
pub const QuantileHead = struct {
    pub const Options = struct {
        num_quantiles: u32,
        patch_size: u32,
        quantile_width_factor: f32,
        quantile_knots: []const f32,
        median_index: u32,
    };

    opts: Options,
    projection: layer.ResidualBlock,

    pub fn init(store: zml.io.TensorStore.View, options: Options) QuantileHead {
        return .{
            .opts = options,
            .projection = .init(store.withPrefix("projection")),
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(QuantileHead)) void {
        layer.ResidualBlock.unloadBuffers(&buf.projection);
    }

    /// `(R, N, D)` to normalized quantiles `(R, N * patch_size, Q)` in at least fp32.
    pub fn forward(self: QuantileHead, x: Tensor) Tensor {
        assertTags(x, .{ .row, .token, .hidden });
        const raw = self.projection.forward(x.renameTag(.hidden, .in)).renameTag(.out, .hidden);
        //         *leading, n_patches, _ = raw.shape
        const preds = raw.splitAxis(
            .hidden,
            .{ .time = self.opts.patch_size, .quantile = self.opts.num_quantiles },
        );
        const qtls = monotoneQuantiles(
            preds,
            self.opts.quantile_knots,
            self.opts.median_index,
            self.opts.quantile_width_factor,
        );
        return qtls.merge(.{ .time = .{ .token, .time } });
    }

    /// Non-crossing quantiles from raw head outputs along the last axis (`monotone_cumsum`).
    ///
    /// The median channel is free. The others fan out from it as
    /// `median -/+ cumsum(width_factor * dp * softplus(raw))`, `dp` being the probability gap
    /// to the next level inward, so unequal knot spacing is respected.
    fn monotoneQuantiles(raw: Tensor, levels: []const f32, median_index: u32, width_factor: f32) Tensor {
        const n_levels: i64 = @intCast(levels.len);

        // Constant computation depending only on the config, as Tensor computation for simplicity.
        // XLA should inline it (input is ~20 levels).
        const lvls: Tensor = .constantTensor(
            .init(.{ .quantile = n_levels }, .f32),
            std.mem.sliceAsBytes(levels),
        );
        const width_btm = t: {
            const lo = lvls.slice(.quantile, .{ .end = median_index });
            const hi = lvls.slice(.quantile, .{ .start = 1, .end = median_index + 1 });
            const diff: Tensor = .sub(hi, lo);
            const width: Tensor = .mul(diff, .scalar(width_factor, .f32));
            break :t width;
        };
        const width_top = t: {
            const lo = lvls.slice(.quantile, .{ .start = median_index, .end = n_levels - 1 });
            const hi = lvls.slice(.quantile, .{ .start = median_index + 1 });
            const diff: Tensor = .sub(hi, lo);
            const width: Tensor = .mul(diff, .scalar(width_factor, .f32));
            break :t width;
        };

        const raw_sfp = zml.nn.softplus(raw, .{});

        const median = raw.slice(.quantile, .{ .start = median_index, .end = median_index + 1 });
        const top: Tensor = t: {
            const raw_sfp_top = raw_sfp.slice(.quantile, .{ .start = median_index + 1 });
            const inc_top: Tensor = .mul(width_top.broad(raw_sfp_top.shape()), raw_sfp_top);
            const sum = inc_top.cumulativeSum(.quantile);
            break :t .add(median.broad(sum.shape()), sum);
        };
        const btm: Tensor = t: {
            const raw_sfp_btm = raw_sfp.slice(.quantile, .{ .end = median_index });
            const inc_btm: Tensor = .mul(width_btm.broad(raw_sfp_btm.shape()), raw_sfp_btm);
            const sum = inc_btm.reverse(.{.quantile}).cumulativeSum(.quantile).reverse(.{.quantile});
            break :t .sub(median.broad(sum.shape()), sum);
        };

        const h: Tensor = .concatenate(&.{ btm, median, top }, .quantile);
        // Clamp +- inf
        const max = std.math.floatMax(f32);
        return h.clamp(.scalar(-max, .f32), .scalar(max, .f32));
    }
};

pub const QuantileRefiner = struct {
    pub const Options = struct {
        patch_size: u32,
        median_index: u32,
        minimum_scale: f32,
    };

    pub const Inputs = struct {
        context: Tensor,
        quantiles: Tensor,
        mask: Tensor,
        target_rows: Tensor,
        stats: scaling.LocationScales,
    };

    options: Options,

    pub fn init(options: Options) QuantileRefiner {
        return .{ .options = options };
    }

    /// Move one decoded block from the anchor frame to the advancing refine frame it was trained in.
    ///
    /// The model denormalizes the whole block `(R, H * patch_size, Q)` with the frame of the
    /// last context patch. The first horizon patch keeps that frame; each later one is
    /// re-denormalized with :func:`timestral.scaler.advancing_block_frames`. Covariate rows
    /// keep their quantiles.
    pub fn forward(self: QuantileRefiner, in: Inputs) Tensor {
        assertTags(in.context, .{ .row, .time });
        assertTags(in.mask, .{ .row, .time });
        assertTags(in.quantiles, .{ .row, .time, .quantile });
        assertTags(in.target_rows, .{.row});
        assertTags(in.stats.locations, .{ .row, .token });
        assertTags(in.stats.scales, .{ .row, .token });

        const loc0 = in.stats.locations.slice(.token, .single(-1));
        const scale0 = in.stats.scales.slice(.token, .single(-1));
        // assertTags(loc0, .{.row});
        // assertTags(scale0, .{.row});
        const median = in.quantiles.slice(.quantile, .single(self.options.median_index))
            .splitAxis(.time, .{ .token = .auto, .patch_time = self.options.patch_size })
            .convert(.f64);
        // assertTags(median, .{ .row, .token, .patch_time });

        const sinh_median: Tensor = t: {
            const shape = median.shape();
            const dtype = median.dtype();
            const diff: Tensor = .sub(median, loc0.broad(shape).convert(dtype));
            break :t .div(diff, scale0.broad(shape).convert(dtype));
        };
        // assertTags(sinh_median, .{ .row, .token, .patch_time });
        const stats_j = scaling.advancingBlockFrames(in.context, in.mask, sinh_median, self.options.minimum_scale)
            .convert(in.quantiles.dtype());
        // assertTags(stats_j.locations, .{ .row, .token });
        // assertTags(stats_j.scales, .{ .row, .token });
        const first: Tensor = .cmp(.iota(stats_j.locations.shape(), .token), .EQ, .scalar(0, .i32));
        // assertTags(first, .{ .row, .token }); // bool

        const loc_j = first.select(loc0.broad(first.shape()), stats_j.locations)
            .stutter1d(.token, self.options.patch_size)
            .renameTag(.token, .time);
        const scale_j = first.select(scale0.broad(first.shape()), stats_j.scales)
            .stutter1d(.token, self.options.patch_size)
            .renameTag(.token, .time);
        // assertTags(loc_j, .{ .row, .time });
        // assertTags(scale_j, .{ .row, .time });

        const sinh_norm: Tensor = t: {
            const s = in.quantiles.shape();
            break :t .div(.sub(in.quantiles, loc0.broad(s)), scale0.broad(s));
        };
        // assertTags(sinh_norm, .{ .row, .time, .quantile });
        const refined: Tensor = t: {
            const s = sinh_norm.shape();
            const r: Tensor = .add(.mul(sinh_norm, scale_j.broad(s)), loc_j.broad(s));
            break :t scaling.clampNonFiniteAlongAxis(r, .quantile);
        };
        // assertTags(refined, .{ .row, .time, .quantile });

        // assertTags(out, .{ .row, .time, .quantile });
        return in.target_rows.broad(in.quantiles.shape()).select(refined, in.quantiles);
    }
};

pub const Model = struct {
    patch_builder: PatchBuilder,
    representation: PatchRepresentation,
    attn_locator: AttentionLocator,
    transformer: Transformer,
    head: QuantileHead,
    refiner: QuantileRefiner,

    pub fn init(allocator: std.mem.Allocator, store: zml.io.TensorStore.View, config: Config) Model {
        return .{
            .representation = .init(store.withPrefix("representation"), config.patch_size),
            .patch_builder = .{ .options = config.pick(PatchBuilder.Options) },
            .attn_locator = .{
                .options = config.pick(AttentionLocator.Options),
                .horizon_patches = config.block_size,
            },
            .transformer = .init(allocator, store.withPrefix("transformer"), .{
                .d_model = config.d_model,
                .rope_theta = config.rope_theta,
                .rope_dim = config.ropeDim(),
                .num_heads = config.num_heads,
                .norm_eps = config.norm_eps,
                .block_schedule = config.block_schedule,
            }),
            .head = .init(store.withPrefix("head"), .{
                .num_quantiles = config.numQuantiles(),
                .patch_size = config.patch_size,
                .quantile_width_factor = config.quantile_width_factor,
                .quantile_knots = config.quantile_knots,
                .median_index = config.medianIndex(),
            }),
            .refiner = .init(.{
                .patch_size = config.patch_size,
                .median_index = config.medianIndex(),
                .minimum_scale = config.minimum_scale,
            }),
        };
    }

    pub fn deinit(self: Model, allocator: std.mem.Allocator) void {
        self.transformer.deinit(allocator);
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(Model), allocator: std.mem.Allocator) void {
        PatchRepresentation.unloadBuffers(&buf.representation);
        Transformer.unloadBuffers(&buf.transformer, allocator);
        QuantileHead.unloadBuffers(&buf.head);
    }

    pub fn forward(self: Model, targets: Tensor) Tensor {
        // Tokens for past time steps
        assertTags(targets, .{ .batch, .variate, .time });
        const preprocessed = PreProcessor.forward(targets);
        const patches = self.patch_builder.forward(preprocessed);
        const x_enc = self.representation.forward(patches.rows);
        assertTags(x_enc, .{ .row, .token, .hidden });

        // Tokens for future/forecast time steps
        const horizon_patches = self.attn_locator.horizon_patches;
        const x_dec = self.representation.forecast_tokens(x_enc.dim(.row), horizon_patches);
        assertTags(x_dec, .{ .row, .token, .hidden });

        // Whole window tokens (past+future) passed through transformer
        const x: Tensor = .concatenate(&.{ x_enc, x_dec }, .token);
        const attn_loc = self.attn_locator.forward(
            patches.rows.mask,
            preprocessed.group,
        );
        const h = self.transformer.forward(.{
            .inputs = x,
            // TODO take attention locator Location
            .time_mask = attn_loc.time_mask,
            .variate_mask = attn_loc.variate_mask,
            .positions = attn_loc.positions,
        });
        assertTags(h, .{ .row, .token, .hidden });

        // Decode heads over forecast horizon
        const qtls = self.head.forward(h.slice(.token, .{ .start = x_enc.dim(.token) }));
        assertTags(qtls, .{ .row, .time, .quantile });

        // Denormalized quantiles
        const denorm = self.patch_builder.denormalize(qtls, patches.stats);
        assertTags(denorm, .{ .row, .time, .quantile });

        // WIP
        // TODO take preprocessed as input
        const out = self.refiner.forward(.{
            .context = preprocessed.values,
            .mask = preprocessed.mask,
            .quantiles = denorm,
            // TODO smart role utilities (as tensor, select from enum...)
            .target_rows = .cmp(preprocessed.roles, .EQ, .scalar(@backingInt(Roles.target), preprocessed.roles.dtype())),
            .stats = patches.stats,
        });

        return out;
    }
};

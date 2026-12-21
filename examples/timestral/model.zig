//! Timestral symbolic model from https://github.com/mistralai/timestral.
//!
//! This model is a time series (a curve over time) prediction model.
//! It processes numbers (floats) across a time dimension to predict the next value of the time
//! series using a transformer in a similar fashion to how an LLM processes previous text tokens
//! to predict the next one. Several differences however make sharing abstractions a challenge.
//! The model is agnostic to the unit of time and only predicts the next step. In essence, it
//! "keeps drawing the curve", regardless of the axis, the user knows if one time step is a second
//! or a day.
//!
//! INPUTS
//!
//! Inputs are made not of one but potentially *multiple* sequences in a lockstep for a single
//! prediction. For instance, to predict the sales of an item, a user may provide that item's sales
//! history, but also *covariate* time series that help explain the pattern: weather, holidays and
//! discount calendar, etc. They may also predict the sales of multiple items in a single shot,
//! not only sharing covariates, but also providing the model with an explanation for item sales
//! interactions. Finally, some of the time series provided by the user to boost predictions
//! can also be known in the *future* / *forecast horizon*. This is true for holidays and discounts,
//! which can be understood as plannings. It can also be the case that a model utilizing more data
//! and a physics model does a better job, as for instance with the weather.
//! This sums up the three categories of inputs a user can provide:
//!   - targets: time series to predict,
//!   - past-only covariates: observations used to boost prediction,
//!   - future-known covariates: observations and planning known in the future (not implemented).
//!
//! One user input is therefore N time series, split in three categories. They will have different
//! treatment in the model.
//!
//! Contrary to a text token which is an index in a vocabulary, the inputs here are *numerics* and
//! therefore go through steps of preprocessing such as scaling (there are no tokenizers).
//! Scaling is done *causally*: only past information is used to scale a given input in time.
//! Information can also be missing at any time step, independently, and is represented with NaN.
//! This can accommodate a failing sensor or step in the user data collections.
//!
//! Covariates can also be categorical (not implemented), in which case they receive an additional
//! preprocessing to convert them to a numerical value.
//!
//!
//! OUTPUTS
//!
//! The model outputs 21 *quantiles* to represent a numerical probability distribution. The median
//! (0.5 quantile) *must* be one of them. In fact, the quantiles are predicted as a distance to
//! the median and receive a post-processing treatment to ensure they are increasing.
//! Only the median is back-fed as input for auto-regressive decoding.
//!
//!
//! PATCHES AND PREDICTION SHOTS
//!
//! The time steps are joined together by groups of 32, becoming a single "patch" key in the
//! attention processing (similar to a text token). During decoding, the model predicts multiple
//! patches at once, all kept (not drafted). The maximum number of patches decoded at once is
//! the training "block size" of 32. It is not detailed how changing this affects the model
//! performance.
//!
//!
//! ATTENTION
//!
//! In its simplest form, the attention is a classic causal SDPA operation. Three things however
//! make it more complex in practice.
//!
//! First, the user missing values are masked away during the attention, so the attention kernel
//! must be able to handle arbitrary masks.
//!
//! Second, attention layers come in two kinds in the model. The first is the causal time attention.
//! The second is variate attention: at a fixed time step, non-causal attention is applied across
//! covariates to pull information from other time series. Attention is before anything a mechanism
//! to handle a dynamic number of inputs, which is what is happening with the number of covariate
//! time series which changes for each request.
//! This is one place where variate categories are applied: a special block triangular matrix is
//! combined with the missing value mask so that only some categories can attend to others.
//!
//! Finally, known future covariates (not implemented) completely change the shape of the attention
//! operation in the time dimension. Without it, the attention uses "decode tokens" over the future
//! patches to attend over the past data. With data available on the decode patches, the model
//! processes both a "decode token" and the known future covariates. This is modeled as
//! "two streams" of attention: one encoder stream with known data and one decoder stream with
//! "decode tokens". This is computed as a single attention matrix over twice the historical and
//! future number of patches representing both streams, where a large part of the attention
//! is masked away.
//!
//! BATCHING AND RAGGED
//!
//! Let's call B the batch dimension (one per user/request), T the time dimension, and V the
//! variate dimension. To avoid fixing a maximum number of variates that would be masked away,
//! the author code merges both batch and variate dimension into a single row dimension (keeping
//! an origin index side tensor). This impacts the variate attention that must also combine the
//! mask with a block diagonal mask so that one user time series does not attend to another user's
//! data. With fully materialized attention as it is done here, this is not necessarily a win.
//! A fully ragged implementation could put all time series end to end, but this implementation is
//! to be decided alongside the attention implementations as its materialization would increase
//! memory usage once more.
//!
//!
//! FLAVORS
//!
//! Contrary to text, there is no single usage of a time series foundation model. Some domains may
//! require, or not, the use of covariates, future-known covariates, categorical covariates, missing
//! data etc. All are currently significant operations that could be disabled for custom uses, that
//! is, at least until they can be made zero-cost abstractions (e.g. not materialized attention).
//!
//!
//! SERVING
//!
//! Before diving into the specificities of a server-side implementation, let's first be clear that
//! given the size of these models (up to 2B parameters across competing models), and the end usage
//! (some may be neither latency nor throughput sensitive as in monitoring jobs), an inference
//! server may not be the proper way to use these models.
//!
//! There are no popular APIs for serving such models that tools have built on, but designing one
//! is not particularly difficult. It would however share little with a text completion API.
//! Inputs are not only floats, but also multidimensional. Many tuning parameters
//! (temperature, etc.) also have no meaning here. Down one level, there are no tokenizers to apply.
//!
//! Some similarities do exist. In many cases it is theoretically possible to build a KV cache for
//! the attention, assuming custom kernels that handle the specificities of the masking and
//! variate attention. One big blocker however is to be found (for timestral at least) in future
//! known covariates. Their scaling accounts for data over the forecast horizon and therefore changes
//! at every decode step (invalidating KV cache).

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;
const log = std.log.scoped(.timestral);

const scaling = @import("./scaling.zig");
const layer = @import("./layer.zig");
const masking = @import("./masking.zig");
const debug = @import("./debug.zig");
const meta = @import("./meta.zig");
const domain = @import("./domain.zig");

const assertTags = debug.assertTags;
const assertedTags = debug.assertedTags;
const Tensor = zml.Tensor;
const Role = domain.Role;
const MaskedTensor = domain.MaskedTensor;
const RaggedIndices = domain.RaggedIndices;
const TwoStreamsTensor = domain.TwoStreamsTensor;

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

    pub fn medianIndex(self: Config) u32 {
        const m = std.mem.findScalar(f32, self.quantile_knots, 0.5);
        if (m == null) @panic("Median level 0.5 is required");
        return @intCast(m.?);
    }

    pub fn pick(self: Config, comptime SubConf: type) SubConf {
        return meta.shallowPick(self, SubConf);
    }
};

/// Whether float64 computations must be disabled because the platform does not support them.
pub fn disableF64(platform: *const zml.Platform) bool {
    return platform.target == .metal;
}

/// Dtype of the scaling statistics: float64 as in the reference, unless disabled.
fn statsDtype(disable_f64: bool) zml.DataType {
    return if (disable_f64) .f32 else .f64;
}

/// User inputs with variates and batch reshaped in a single dimension.
///
/// Individual times series are flushed right in the `values` buffer and missing
/// values (including the initial padding) is filled with `NaN`.
pub const RaggedInputs = struct {
    /// Time series and covariate values, shape `{.row, .time}`.
    values: zml.Tensor,
    /// Indices for folded batch and variate dimensions, shape `{.row}`.
    ragged: RaggedIndices,

    pub fn make(targets: Tensor) RaggedInputs {
        assertTags(targets, .{ .batch, .variate, .time });

        const n_batch = targets.dim(.batch);
        const n_variates = targets.dim(.variate);

        const roles = Role.target.intoTensor()
            .broad(.init(.{ .batch = n_batch, .variate = n_variates }, .u8));
        const groups = Tensor.arange(.{ .end = n_batch }, .u32)
            .withTags(.{.batch})
            .broad(roles.shape().withDtype(.u32));

        return .{
            .values = assertedTags(asRows(targets), .{ .row, .time }),
            .ragged = .{
                .roles = assertedTags(asRows(roles), .{.row}),
                .groups = assertedTags(asRows(groups), .{.row}),
            },
        };
    }

    fn asRows(x: Tensor) Tensor {
        return x.merge(.{ .row = .{ .batch, .variate } });
    }
};

/// Handle user input and computes mask.
pub const PreProcessor = struct {
    pub fn forward(series: Tensor, ragged: RaggedIndices) MaskedTensor {
        assertTags(series, .{ .row, .time });
        assertTags(ragged.roles, .{.row});
        assertTags(ragged.groups, .{.row});

        // Exclude NaN and inf. Note the original implementation does not exclude +-inf on
        // non target rows, but this should not have any impact because if they were use, they
        // would blow up the whole neural net.
        const mask = series.isFinite();
        // Forward fill is done only on targets, otherwise replaced with zeros.
        // We first replace non-finites with zeros, then ffill with a mask set to true
        // on non-target roles.
        const values: Tensor = t: {
            const is_target = Role.target.selectIn(ragged.roles).broad(mask.shape());
            const ffill_mask: Tensor = .logical(mask, .OR, is_target.not());
            const ffill_series = mask.select(series, .scalar(0.0, series.dtype()));
            break :t ffillMissing(.{ .values = ffill_series, .mask = ffill_mask }, 0.0, .time);
        };

        return .{
            .values = assertedTags(values, .{ .row, .time }),
            .mask = assertedTags(mask, .{ .row, .time }),
        };
    }

    /// Forward-fill unobserved positions.
    ///
    /// Leading unobserved positions are filled with the desired value.
    fn ffillMissing(in: MaskedTensor, leading_val: f32, axis: anytype) Tensor {
        // Mask fill so that leading unobserved values have the correct value
        const vals = in.mask.select(in.values, .scalar(leading_val, in.values.dtype()));

        // A tensor like inputs with an arange across axis.
        // We replaced the masked indices with preceding non masked index.
        var idx = Tensor.iota(vals.shape(), axis);
        idx = in.mask.select(idx, .scalar(0, idx.dtype()));
        idx = idx.cumulativeMax(axis);

        // Gather indices to forward fill masked values.
        const ax = vals.axis(axis);
        return zml.ops.gather(
            vals,
            &.{ax},
            &.{idx.renameTag(ax, ._gather_axis)}, // gathered axis must not share its tag with inputs
            .{ .indices_are_sorted = true },
        ).renameTag(._gather_axis, vals.shape().tag(ax));
    }
};

/// Splits rows over a time horizon into patches of `patch_size` dimensions.
///
/// The remaining dimension for the sequence of time is called `.token` and the
/// new dimension inside a patch is called `.patch_time`. It will become an hidden
/// dimension in the neural net.
///
/// The builder scales the inputs
pub const PatchBuilder = struct {
    pub const Options = struct {
        patch_size: u32,
        use_asinh: bool,
        stats: scaling.CausalStatsOptions,
        disable_f64: bool,
    };

    options: Options,

    pub const Output = struct {
        /// Scaled values split in patches, shape `{.row, .token, .patch_time}`.
        rows: MaskedTensor,
        /// Scales and offsets used to normalized.
        stats: scaling.LocationScales,
    };

    /// Scale input time series patch-wise.
    ///
    /// Input and output rows are in shape `{.row, .time}`.
    pub fn forward(self: PatchBuilder, rows: MaskedTensor) Output {
        assertTags(rows.values, .{ .row, .time });
        assertTags(rows.mask, .{ .row, .time });
        stdx.debug.assert(
            @rem(rows.values.dim(.time), self.options.patch_size) == 0,
            "Time steps is not an multiple of the patch_size",
            .{},
        );

        // Scaling locations and scale for all timesteps
        const dtype = statsDtype(self.options.disable_f64);
        var stats = scaling.computeCausalStatistics(rows.values, rows.mask, self.options.stats, .time, dtype);

        // Reshape in patches
        stats.locations = self.toPatches(stats.locations);
        stats.scales = self.toPatches(stats.scales);
        const vals = self.toPatches(rows.values);
        const mask = self.toPatches(rows.mask);

        // Use only the last value in each patch for its whole patch
        stats.locations = scaling.broadcastLast(stats.locations, .patch_time);
        stats.scales = scaling.broadcastLast(stats.scales, .patch_time);

        // Scale inputs with locations and scales
        const scaled = scaling.scaleByAffineAsinh(vals, mask, stats, self.options.use_asinh);

        // Preserve only one value per patch in the stats (the broadcased one)
        const locations = stats.locations.slice(.patch_time, .single(0));
        const scales = stats.scales.slice(.patch_time, .single(0));

        return .{
            .rows = .{
                .values = assertedTags(scaled, .{ .row, .token, .patch_time }),
                .mask = assertedTags(mask, .{ .row, .token, .patch_time }),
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

        const last_stats: scaling.LocationScales = .{
            .locations = stats.locations.slice(.token, .single(-1)).broad(y.shape()),
            .scales = stats.scales.slice(.token, .single(-1)).broad(y.shape()),
        };

        const inverted = scaling.invertAffineAsinh(y, last_stats, self.options.use_asinh);
        const out = scaling.clampNonFiniteAlongAxis(inverted, .quantile);
        return assertedTags(out, .{ .row, .time, .quantile });
    }

    /// Split the `.time` axis into a `.token` sequence axis and a `.patch_time` patch dimension.
    pub fn toPatches(self: PatchBuilder, x: Tensor) Tensor {
        return x.splitAxis(.time, .{ .token = .auto, .patch_time = self.options.patch_size });
    }
};

/// Initial time-series embedding time patches into a neural-net hidden dimmension.
pub const PatchRepresentation = struct {
    patch_proj: layer.ResidualBlock,
    /// Learned embedding used as input token for each forecast patch, shape `{.hidden}`.
    forecast_query: Tensor,

    pub fn init(store: zml.io.TensorStore.View) PatchRepresentation {
        const query = store.createTensor("forecast_query", .{.hidden}, .replicated, .{ .hidden = .replicated });
        return .{
            .patch_proj = .init(store.withPrefix("patch_proj")),
            .forecast_query = query,
        };
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(PatchRepresentation)) void {
        layer.ResidualBlock.unloadBuffers(&buf.patch_proj);
        buf.forecast_query.deinit();
    }

    /// Embed `{.row, .time}` rows into `{.row, .token, .hidden}` patch tokens.
    pub fn forward(self: *const PatchRepresentation, in: MaskedTensor) Tensor {
        assertTags(in.values, .{ .row, .token, .patch_time });
        assertTags(in.mask, .{ .row, .token, .patch_time });
        const dtype = in.values.dtype();
        const x: Tensor = .concatenate(&[_]Tensor{ in.values, in.mask.not().convert(dtype) }, .patch_time);
        const out = self.patch_proj.forward(x.renameTag(.patch_time, .in)).renameTag(.out, .hidden);
        return assertedTags(out, .{ .row, .token, .hidden });
    }

    pub fn forecast_tokens(self: *const PatchRepresentation, rows: i64, n_patches: i64) Tensor {
        assertTags(self.forecast_query, .{.hidden});
        const token = self.forecast_query.reshape(.{ .row = 1, .token = 1, .hidden = .auto });
        return token.broad(token.shape().setDim(.row, rows).setDim(.token, n_patches));
    }
};

pub const AttentionPlanner = struct {
    pub const Options = struct {
        attend_missing_patches: bool,
    };

    options: Options,
    horizon_patches: u32,

    pub const Plan = struct {
        /// Attention mask across time tokens within a row, shape `{.row, .token_q, .token_k}`.
        time_mask: TwoStreamsTensor,
        /// Attention mask across rows of the same group at each token, shape `{.token, .row_q, .row_k}`.
        variate_mask: Tensor,
        /// Integer time positions used for RoPE, shape `{.row, .token}`.
        positions: Tensor,
    };

    pub fn forward(self: *const AttentionPlanner, observed: Tensor, ragged: RaggedIndices) Plan {
        assertTags(observed, .{ .row, .token, .patch_time });
        const observed_patches = observed.any(.patch_time).squeeze(.patch_time);

        const context_masks = masking.Context.forward(observed_patches, self.options.attend_missing_patches);
        const time_mask = masking.Window.forward(context_masks.attended, self.horizon_patches);
        const variate_mask = masking.Variate.singleStream(context_masks.attended, ragged, self.horizon_patches);
        const positions = masking.Position.forward(observed_patches, ragged.groups, self.horizon_patches);

        return .{
            .time_mask = time_mask,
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
        split_context_horizon_attn: bool,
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
                .{
                    .num_heads = options.num_heads,
                    .eps = options.norm_eps,
                    .split_context_horizon_attn = options.split_context_horizon_attn,
                },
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

    /// Run the stack on `inputs` `(R, N, D)` with integer time `positions` `(R, N)`."""
    pub fn forward(self: Transformer, inputs: Tensor, plan: AttentionPlanner.Plan) Tensor {
        assertTags(inputs, .{ .row, .token, .hidden });
        assertTags(plan.positions, .{ .row, .token });
        assertTags(plan.variate_mask, .{ .token, .row_q, .row_k });
        assertTags(plan.time_mask.enc_to_enc, .{ .row, .token_q, .token_k });

        const cos_sin = self.rope.forward(plan.positions, .hd);
        assertTags(cos_sin.cos, .{ .row, .token, .hd });

        var h = inputs;
        for (self.layers) |lay| {
            h = lay.forward(h, .{ .time = plan.time_mask, .variate = plan.variate_mask }, cos_sin);
        }
        return self.out_norm.forward(h);
    }
};

/// Map each decoder token to `patch_size` monotone quantile vectors in normalized space.
pub const QuantileHead = struct {
    pub const Options = struct {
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

    /// `(R, N, D)` to normalized quantiles logits `(R, N * patch_size, Q)` in at least fp32.
    pub fn forward(self: QuantileHead, x: Tensor) Tensor {
        assertTags(x, .{ .row, .token, .hidden });
        // Projections spits out quantiles logits for each of the time steps in the patch.
        // The median is in normalized space, and other quantiles are gap from the median.
        const raw = self.projection.forward(x.renameTag(.hidden, .in));
        const preds = raw.splitAxis(
            .out,
            .{ .patch_time = self.opts.patch_size, .quantile = self.opts.quantile_knots.len },
        );

        // Turn the quantiles gaps from the median into order sequence of normalized quantiles.
        const qtls = monotoneQuantiles(
            preds,
            self.opts.quantile_knots,
            self.opts.median_index,
            self.opts.quantile_width_factor,
        );
        return qtls.merge(.{ .time = .{ .token, .patch_time } });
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

/// Moves each horizon patch from the last-context frame to its own frame.
pub const HorizonReframer = struct {
    pub const Options = struct {
        patch_size: u32,
        median_index: u32,
        minimum_scale: f32,
        disable_f64: bool,
    };

    options: Options,

    pub fn init(options: Options) HorizonReframer {
        return .{ .options = options };
    }

    /// Move one decoded block from the anchor frame to the advancing refine frame it was trained in.
    ///
    /// The model denormalizes the whole block `(R, H * patch_size, Q)` with the frame of the
    /// last context patch. The first horizon patch keeps that frame; each later one is
    /// re-denormalized with `advancingBlockFrame`. Covariate rows keep their quantiles.
    pub fn forward(
        self: HorizonReframer,
        quantiles: Tensor,
        in: Model.Inputs,
        stats: scaling.LocationScales,
    ) Tensor {
        assertTags(in.series.values, .{ .row, .time });
        assertTags(in.series.mask, .{ .row, .time });
        assertTags(quantiles, .{ .row, .time, .quantile });
        assertTags(in.ragged.roles, .{.row});
        assertTags(stats.locations, .{ .row, .token });
        assertTags(stats.scales, .{ .row, .token });

        const target_rows = Role.target.selectIn(in.ragged.roles);

        const loc0 = stats.locations.slice(.token, .single(-1));
        assertTags(loc0, .{.row});
        const scale0 = stats.scales.slice(.token, .single(-1));
        assertTags(scale0, .{.row});
        const median = quantiles.slice(.quantile, .single(self.options.median_index))
            .splitAxis(.time, .{ .token = .auto, .patch_time = self.options.patch_size });
        assertTags(median, .{ .row, .token, .patch_time });

        const sinh_median: Tensor = t: {
            const shape = median.shape();
            const dtype = median.dtype();
            const diff: Tensor = .sub(median, loc0.broad(shape).convert(dtype));
            break :t .div(diff, scale0.broad(shape).convert(dtype));
        };
        assertTags(sinh_median, .{ .row, .token, .patch_time });

        const stats_j = scaling.advancingBlockFrames(
            in.series.values,
            in.series.mask,
            sinh_median,
            self.options.minimum_scale,
            statsDtype(self.options.disable_f64),
        )
            .convert(quantiles.dtype());
        assertTags(stats_j.locations, .{ .row, .token });
        assertTags(stats_j.scales, .{ .row, .token });
        const first: Tensor = .cmp(.iota(stats_j.locations.shape(), .token), .EQ, .scalar(0, .i32));
        assertTags(first, .{ .row, .token });

        const loc_j = first.select(loc0.broad(first.shape()), stats_j.locations)
            .stutter1d(.token, self.options.patch_size)
            .renameTag(.token, .time);
        const scale_j = first.select(scale0.broad(first.shape()), stats_j.scales)
            .stutter1d(.token, self.options.patch_size)
            .renameTag(.token, .time);
        assertTags(loc_j, .{ .row, .time });
        assertTags(scale_j, .{ .row, .time });

        const sinh_norm: Tensor = t: {
            const s = quantiles.shape();
            break :t .div(.sub(quantiles, loc0.broad(s)), scale0.broad(s));
        };
        assertTags(sinh_norm, .{ .row, .time, .quantile });
        const refined: Tensor = t: {
            const s = sinh_norm.shape();
            const r: Tensor = .add(.mul(sinh_norm, scale_j.broad(s)), loc_j.broad(s));
            break :t scaling.clampNonFiniteAlongAxis(r, .quantile);
        };
        assertTags(refined, .{ .row, .time, .quantile });

        const out = target_rows.broad(quantiles.shape()).select(refined, quantiles);
        return assertedTags(out, .{ .row, .time, .quantile });
    }
};

pub const FeedbackBuilder = struct {
    pub const Options = struct {
        median_index: u32,
        extreme_value_threshold: f32 = 1e30,
    };

    options: Options,

    pub fn forward(self: FeedbackBuilder, quantiles: Tensor, roles: Tensor) MaskedTensor {
        assertTags(quantiles, .{ .row, .time, .quantile });
        assertTags(roles, .{.row});

        // TODO must fill known future
        const medians = quantiles.slice(.quantile, .single(self.options.median_index));
        var feedback = self.zeroExtremeValues(medians);
        var mask = Tensor.scalar(true, .bool).broad(feedback.shape());

        // Feedback for past covariate is zeros and masked out.
        const past_rows = Role.past_cov.selectIn(roles).broad(feedback.shape());
        feedback = past_rows.select(.scalar(0, feedback.dtype()), feedback);
        mask = past_rows.select(.scalar(false, mask.dtype()), mask);

        return .{
            .values = assertedTags(feedback, .{ .row, .time }),
            .mask = assertedTags(mask, .{ .row, .time }),
        };
    }

    fn zeroExtremeValues(self: FeedbackBuilder, x: Tensor) Tensor {
        const threshold: Tensor = .scalar(self.options.extreme_value_threshold, x.dtype());
        const zero: Tensor = .scalar(0, x.dtype());

        const in_threshold: Tensor = .cmp(x.abs(), .LT, threshold);
        const to_keep: Tensor = .logical(in_threshold, .AND, x.isFinite());
        return to_keep.select(x, zero);
    }
};

pub const Model = struct {
    /// Preprocessed inputs with variates and batch reshaped in a single dimension.
    pub const Inputs = struct {
        /// Masked time series and covariate values, shape `{.row, .time}`.
        series: MaskedTensor,
        /// Indices for original variates and batch indices, shape `{.row}`.
        ragged: RaggedIndices,
    };

    patch_builder: PatchBuilder,
    representation: PatchRepresentation,
    attn_planner: AttentionPlanner,
    transformer: Transformer,
    head: QuantileHead,
    reframer: HorizonReframer,

    pub fn init(
        allocator: std.mem.Allocator,
        store: zml.io.TensorStore.View,
        config: Config,
        horizon_patches: u32,
        disable_f64: bool,
    ) Model {
        const stats_options = config.pick(scaling.CausalStatsOptions);
        return .{
            .representation = .init(store.withPrefix("representation")),
            .patch_builder = .{ .options = .{
                .stats = stats_options,
                .patch_size = config.patch_size,
                .use_asinh = config.use_asinh,
                .disable_f64 = disable_f64,
            } },
            .attn_planner = .{
                .options = config.pick(AttentionPlanner.Options),
                .horizon_patches = horizon_patches,
            },
            .transformer = .init(
                allocator,
                store.withPrefix("transformer"),
                config.pick(Transformer.Options),
            ),
            .head = .init(store.withPrefix("head"), config.pick(QuantileHead.Options)),
            .reframer = .init(.{
                .patch_size = config.patch_size,
                .median_index = config.medianIndex(),
                .minimum_scale = config.minimum_scale,
                .disable_f64 = disable_f64,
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

    pub fn forward(self: Model, in: Inputs) Tensor {
        const patches = self.patch_builder.forward(in.series);
        const x_enc = self.representation.forward(patches.rows);
        assertTags(x_enc, .{ .row, .token, .hidden });

        // Tokens for future/forecast time steps
        const horizon_patches = self.attn_planner.horizon_patches;
        const x_dec = self.representation.forecast_tokens(x_enc.dim(.row), horizon_patches);
        assertTags(x_dec, .{ .row, .token, .hidden });

        // Whole window tokens (past+future) passed through transformer
        const attn_plan = self.attn_planner.forward(
            patches.rows.mask,
            in.ragged,
        );
        const x: Tensor = .concatenate(&.{ x_enc, x_dec }, .token);
        const h = self.transformer.forward(x, attn_plan);
        assertTags(h, .{ .row, .token, .hidden });

        // Decode heads over forecast horizon produce quantile logits yet to be turned into quantiles.
        const qlogits = self.head.forward(h.slice(.token, .{ .start = x_enc.dim(.token) }));
        assertTags(qlogits, .{ .row, .time, .quantile });

        // Reverse the scaling applied during preprocessing
        const denorm = self.patch_builder.denormalize(qlogits, patches.stats);
        assertTags(denorm, .{ .row, .time, .quantile });

        // Reframe quantile logits in their own frame and converts gaps to median to quantiles.
        const quantiles = self.reframer.forward(denorm, in, patches.stats);
        assertTags(quantiles, .{ .row, .time, .quantile });

        return quantiles;
    }

    pub fn quantileCount(self: Model) u32 {
        return @intCast(self.head.opts.quantile_knots.len);
    }
};

pub const AutoRegressor = struct {
    const While = @This();

    pub const Options = struct {
        patch_size: u32,
        horizon_patches: u32,
        forecast_steps: u32,
    };

    pub const State = struct {
        /// The inputs for the next run of the model (mix user and autoregressive data).
        inputs: Model.Inputs,
        // Filled quantile output of the model for each finished iteration.
        outputs: Tensor,
        // A 0D tensor with the current decoding iteration.
        iter: Tensor,
    };

    model: Model,
    feedback_builder: FeedbackBuilder,
    options: Options,

    pub fn deinit(self: AutoRegressor, allocator: std.mem.Allocator) void {
        self.model.deinit(allocator);
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(AutoRegressor), allocator: std.mem.Allocator) void {
        Model.unloadBuffers(&buf.model, allocator);
    }

    pub fn cond(self: While, state: State) zml.Tensor {
        return .cmp(state.iter, .LT, .scalar(self.iterCount(), state.iter.dtype()));
    }

    pub fn body(self: While, state: State) State {
        // Tokens for past time steps, from user preprocessing or autoregressive feedback
        assertTags(state.inputs.series.values, .{ .row, .time });
        assertTags(state.inputs.series.mask, .{ .row, .time });

        // Quantile logits in the time domain
        const quantiles = self.model.forward(state.inputs);
        assertTags(quantiles, .{ .row, .time, .quantile });

        const feedback = self.feedback_builder.forward(quantiles, state.inputs.ragged.roles);

        const values = slideWindow(state.inputs.series.values, feedback.values);
        const mask = slideWindow(state.inputs.series.mask, feedback.mask);

        const outputs: Tensor = t: {
            const offset = state.iter.scale(self.iterSize());
            break :t state.outputs.dynamicUpdateSlice(.{ .time = offset }, quantiles);
        };

        return .{
            .inputs = .{
                .series = .{
                    .values = values,
                    .mask = mask,
                },
                .ragged = state.inputs.ragged,
            },
            .outputs = outputs,
            .iter = .add(state.iter, .scalar(1, state.iter.dtype())),
        };
    }

    /// Append `new` to `window` along `.time` and keep the last `window.dim(.time)` steps.
    ///
    /// Works whether the window is longer or shorter than the appended steps.
    fn slideWindow(window: Tensor, new: Tensor) Tensor {
        const len = window.dim(.time);
        const joined: Tensor = .concatenate(&.{ window, new }, .time);
        return joined.slice(.time, .{ .start = -len });
    }

    /// Number of time steps in one iteration.
    pub fn iterSize(self: While) u32 {
        return self.options.horizon_patches * self.options.patch_size;
    }

    /// Number of iterations this autoregressor will perform.
    pub fn iterCount(self: While) u32 {
        std.debug.assert(self.options.forecast_steps % self.iterSize() == 0);
        return self.options.forecast_steps / self.iterSize();
    }

    pub fn initialState(self: While, inputs: Model.Inputs) State {
        const step_count = self.iterCount() * self.iterSize();
        const in_shape = inputs.series.values.shape();
        const n_quantiles = self.model.quantileCount();
        const out_shape: zml.Shape = .init(
            .{ .row = in_shape.dim(.row), .time = step_count, .quantile = n_quantiles },
            in_shape.dtype(),
        );
        return .{
            .inputs = inputs,
            .outputs = .zeroes(out_shape),
            .iter = .scalar(0, .u32),
        };
    }
};

pub const PostProcessor = struct {
    pub const Options = struct {
        median_index: u32,
        stats: scaling.CausalStatsOptions,
        disable_f64: bool,
        // TODO should these be set separately for every element in the batch?
        quantile_real_cap_k: f32 = 1e4,
        clip_nonnegative: bool = true,
    };

    options: Options,

    pub fn forward(self: PostProcessor, quantiles: Tensor, inputs: MaskedTensor) Tensor {
        // We do quantile operations on all outputs (covariate) even tough we care only about
        // targets. The rest is junk that will be discarded.
        var qtls = quantiles;
        if (self.options.quantile_real_cap_k > 0) {
            qtls = self.capQuantiles(quantiles, inputs);
        }
        // TODO should we handle symetric averaging here
        // In practice: twice the cost for better precision: in benchmarks, not server?

        if (self.options.clip_nonnegative) {
            qtls = clipNonNegative(qtls, inputs);
        }

        return assertedTags(qtls, .{ .row, .time, .quantile });
    }

    /// Clamp to a minimum of zeros series whose observed context is non-negative.
    ///
    /// Context must also have at least one observation (similar to author implementation),
    /// though in practice a series with no observation is pure junk.
    /// Other rows are left untouched.
    ///
    /// Contrary to the author implementation, this is done on forward filled preprocessed
    /// inputs, so the mask is not applied to check filter out negatives in
    /// unobserved positions.
    fn clipNonNegative(quantiles: Tensor, inputs: MaskedTensor) Tensor {
        assertTags(quantiles, .{ .row, .time, .quantile });
        assertTags(inputs.values, .{ .row, .time });
        assertTags(inputs.mask, .{ .row, .time });

        const zero: Tensor = .constant(quantiles.dtype().zero());

        // Values are forward filled (leading gaps are 0), so no mask needed here.
        const all_nonneg = Tensor.cmp(inputs.values, .GE, zero).all(.time);
        const any_obs = inputs.mask.any(.time);
        const eligible: Tensor = .logical(any_obs, .AND, all_nonneg);

        const clipped = quantiles.clampMin(zero);
        const out = eligible.broad(quantiles.shape()).select(clipped, quantiles);
        return assertedTags(out, .{ .row, .time, .quantile });
    }

    /// Clamp quantiles around the range of each row's observed context.
    ///
    /// The bounds are the observed minimum and maximum of the context (0 when nothing is
    /// observed), widened by the causal scale at the last time step multiplied by
    /// `quantile_real_cap_k`.
    /// Guards against forecasts exploding far outside the data range.
    fn capQuantiles(self: PostProcessor, quantiles: Tensor, inputs: MaskedTensor) Tensor {
        assertTags(quantiles, .{ .row, .time, .quantile });
        assertTags(inputs.values, .{ .row, .time });
        assertTags(inputs.mask, .{ .row, .time });

        const dtype = inputs.values.dtype();
        const pos_inf: Tensor = .constant(dtype.maxValue());
        const neg_inf: Tensor = .constant(dtype.minValue());
        const zero: Tensor = .constant(dtype.zero());

        // Observed context extrema, `{.row, .time = 1}`; non-finite (no observation) becomes 0.
        const ctx_max: Tensor = t: {
            const max = inputs.mask.select(inputs.values, neg_inf).max(.time);
            break :t max.isFinite().select(max, zero);
        };
        const ctx_min: Tensor = t: {
            const min = inputs.mask.select(inputs.values, pos_inf).min(.time);
            break :t min.isFinite().select(min, zero);
        };

        // Causal scale at the last time step, `{.row, .time = 1}`.
        const stats_dtype = statsDtype(self.options.disable_f64);
        const stats = scaling.computeCausalStatistics(
            inputs.values,
            inputs.mask,
            self.options.stats,
            .time,
            stats_dtype,
        );
        const anchor_scale = stats.scales.slice(.time, .{ .start = -1 })
            .scale(self.options.quantile_real_cap_k);

        const lo = Tensor.sub(ctx_min, anchor_scale).broad(quantiles.shape());
        const hi = Tensor.add(ctx_max, anchor_scale).broad(quantiles.shape());
        const out = quantiles.clamp(lo, hi);
        return assertedTags(out, .{ .row, .time, .quantile });
    }
};

pub const Forecaster = struct {
    pub const Options = struct {
        /// Number of time steps to forecast in the future.
        forecast_steps: u32,
        /// Number of token predicted in one forward pass; maximum size is the model block size.
        per_shot_horizon_patches: u32,
        /// Wether to lower original f64 computation to a lower precision.
        disable_f64: bool,
    };

    autoregressor: AutoRegressor,
    post_processor: PostProcessor,
    options: Options,

    pub fn init(
        allocator: std.mem.Allocator,
        store: zml.io.TensorStore.View,
        config: Config,
        options: Options,
    ) Forecaster {
        return .{
            .post_processor = .{
                .options = .{
                    .stats = config.pick(scaling.CausalStatsOptions),
                    .median_index = config.medianIndex(),
                    .disable_f64 = options.disable_f64,
                },
            },
            .autoregressor = .{
                .model = .init(allocator, store, config, options.per_shot_horizon_patches, options.disable_f64),
                .feedback_builder = .{ .options = config.pick(FeedbackBuilder.Options) },
                .options = .{
                    .horizon_patches = options.per_shot_horizon_patches,
                    .patch_size = config.patch_size,
                    .forecast_steps = options.forecast_steps,
                },
            },
            .options = options,
        };
    }

    pub fn deinit(self: Forecaster, allocator: std.mem.Allocator) void {
        self.autoregressor.deinit(allocator);
    }

    pub fn unloadBuffers(buf: *zml.Bufferized(Forecaster), allocator: std.mem.Allocator) void {
        AutoRegressor.unloadBuffers(&buf.autoregressor, allocator);
    }

    pub fn forward(self: Forecaster, in: RaggedInputs) Tensor {
        assertTags(in.values, .{ .row, .time });
        assertTags(in.ragged.roles, .{.row});
        assertTags(in.ragged.groups, .{.row});

        const preprocessed = PreProcessor.forward(in.values, in.ragged);
        const state = zml.ops.while_(
            AutoRegressor,
            self.autoregressor,
            self.autoregressor.initialState(.{ .series = preprocessed, .ragged = in.ragged }),
        );
        const quantiles = self.post_processor.forward(state.outputs, preprocessed);

        return assertedTags(quantiles, .{ .row, .time, .quantile });
    }
};

pub const Buffers = zml.Bufferized(Forecaster);

pub const LoadedForecaster = struct {
    const ParsedConfig = std.json.Parsed(Config);
    inner: Forecaster,
    parsed_config: ParsedConfig,

    /// Read the model config and create a symbolic model.
    ///
    /// `per_shot_horizon_patches` defaults to `block_size`.
    /// `forecast_steps` defaults to one shot: `per_shot_horizon_patches * patch_size`.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        repo: std.Io.Dir,
        store: zml.io.TensorStore.View,
        forecast_steps: ?u32,
        per_shot_horizon_patches: ?u32,
        disable_f64: bool,
    ) !LoadedForecaster {
        const parsed_config = try parseConfig(Config, allocator, io, repo);
        errdefer parsed_config.deinit();

        const config = parsed_config.value;
        const per_shot = per_shot_horizon_patches orelse config.block_size;
        const steps = forecast_steps orelse per_shot * config.patch_size;

        return .{
            .inner = .init(allocator, store, config, .{
                .forecast_steps = steps,
                .per_shot_horizon_patches = per_shot,
                .disable_f64 = disable_f64,
            }),
            .parsed_config = parsed_config,
        };
    }

    pub const SizingError = error{InvalidSizing};

    /// Check the static sizes chosen for tracing against the model configuration.
    pub fn checkSizing(config: Config, options: Forecaster.Options, in: RaggedInputs) SizingError!void {
        const max_context = in.values.dim(.time);
        if (max_context == 0) {
            log.err("Context must not be empty", .{});
            return error.InvalidSizing;
        }
        if (@rem(max_context, config.patch_size) != 0) {
            log.err("Context ({d}) must be a multiple of patch_size ({d})", .{ max_context, config.patch_size });
            return error.InvalidSizing;
        }
        if (max_context > config.context_length) {
            log.warn(
                "Context ({d}) exceeds the trained context_length ({d})",
                .{ max_context, config.context_length },
            );
        }

        if (in.values.dim(.row) == 0) {
            log.err("Ragged batch must not be empty", .{});
            return error.InvalidSizing;
        }

        if (options.per_shot_horizon_patches == 0 or options.per_shot_horizon_patches > config.block_size) {
            log.err(
                "per_shot_horizon_patches ({d}) must be in [1, block_size ({d})]",
                .{ options.per_shot_horizon_patches, config.block_size },
            );
            return error.InvalidSizing;
        }
        const time_steps_per_shot = options.per_shot_horizon_patches * config.patch_size;
        if (options.forecast_steps == 0 or options.forecast_steps % time_steps_per_shot != 0) {
            log.err(
                "forecast_steps ({d}) must be a positive multiple of per_shot_horizon_patches * patch_size ({d})",
                .{ options.forecast_steps, time_steps_per_shot },
            );
            return error.InvalidSizing;
        }
    }

    pub fn deinit(self: *LoadedForecaster, allocator: std.mem.Allocator) void {
        self.inner.deinit(allocator);
        self.parsed_config.deinit();
    }

    pub fn loadBuffers(
        self: *const LoadedForecaster,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        store: *zml.io.TensorStore,
    ) !Buffers {
        var buffers = try zml.mem.bufferize(allocator, Forecaster, &self.inner);
        errdefer self.unloadBuffers(&buffers, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .default);
        defer loader.deinit();

        try loader.load(io, Forecaster, &self.inner, &buffers, store, .{});
        try loader.await(io);

        return buffers;
    }

    pub fn unloadBuffers(self: *const LoadedForecaster, buffers: *Buffers, allocator: std.mem.Allocator) void {
        _ = self;
        Forecaster.unloadBuffers(buffers, allocator);
    }

    fn parseConfig(comptime T: type, allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir) !std.json.Parsed(T) {
        const file = try dir.openFile(io, "config.json", .{});
        defer file.close(io);

        var buffer: [256]u8 = undefined;
        var file_reader = file.reader(io, &buffer);
        var reader: std.json.Reader = .init(allocator, &file_reader.interface);
        defer reader.deinit();

        return try std.json.parseFromTokenSource(T, allocator, &reader, .{ .ignore_unknown_fields = true });
    }
};

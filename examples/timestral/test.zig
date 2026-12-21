//! Layers test for timestral meant to reproduce the original author code at
//! https://github.com/mistralai/timestral.
//!
//! Many layers required adding custom capture in the author's code, either because there were
//! no `torch.nn.Module` associated with a significant number of PyTorch operations,
//! or because the code and tensor organization was slightly reworked.
//! This was important for iterative development but only the full model forward test can be
//! kept as a compatibility check.

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const masking = @import("masking.zig");
const model = @import("model.zig");
const domain = @import("domain.zig");
const layer = @import("layer.zig");

const Tensor = zml.Tensor;

pub const std_options: std.Options = .{
    .log_level = .info,
};

const Args = struct {
    model: []const u8,
    activations: []const u8,

    pub const help =
        \\Use test-activations --model=<path> --activations=<path>
        \\
        \\ Validate the Timestral implementation against activation fixtures.
        \\
        \\ Options:
        \\   --model=<path>            Path to the model repository
        \\   --activations=<path>      Path to activation safetensors
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const args = stdx.flags.parse(init.minimal.args, Args);

    const platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    var activation_registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.activations);
    defer activation_registry.deinit();

    var activation_store: zml.io.TensorStore = .fromRegistry(allocator, &activation_registry, &.{platform.replicated_mesh});
    defer activation_store.deinit();

    // Forecast steps of the reference run: time dimension of the forecaster output `(row, time, quantile)`.
    const forecast_steps: u32 = blk: {
        const out = activation_store.getShape("forecaster.out.0") orelse return error.NotFound;
        break :blk @intCast(out.dim(1));
    };

    var loaded: TestModel = undefined;
    try loaded.init(allocator, io, platform, args.model, forecast_steps);
    defer loaded.deinit(allocator);

    const ctx: TestContext = .{
        .allocator = allocator,
        .io = io,
        .platform = platform,
        .activations = activation_store.view(),
    };

    // Individual layers.
    try ctx.testLayer(
        SinCosRopeTest{ .inner = loaded.loaded.inner.autoregressor.model.transformer.rope },
        "model.transformer.rope",
        {},
    );
    try ctx.testLayer(
        RmsNormTest{ .inner = loaded.loaded.inner.autoregressor.model.transformer.out_norm },
        "model.transformer.out_norm",
        .{ .inner = loaded.weights.autoregressor.model.transformer.out_norm },
    );
    try ctx.testLayer(
        FusedSwiGluTest{ .inner = loaded.loaded.inner.autoregressor.model.transformer.layers[0].mlp },
        "model.transformer.layers.0.mlp",
        .{ .inner = loaded.weights.autoregressor.model.transformer.layers[0].mlp },
    );
    try ctx.testLayer(
        AttentionTest{ .inner = loaded.loaded.inner.autoregressor.model.transformer.layers[0].attns.get(0).attention, .is_time = true },
        "model.transformer.layers.0.attns.0",
        .{ .inner = loaded.weights.autoregressor.model.transformer.layers[0].attns.get(0).attention },
    );
    // Layer 3 is `time_variate`: attention 1 is the variate one.
    try ctx.testLayer(
        AttentionTest{ .inner = loaded.loaded.inner.autoregressor.model.transformer.layers[3].attns.get(1).attention, .is_time = false },
        "model.transformer.layers.3.attns.1",
        .{ .inner = loaded.weights.autoregressor.model.transformer.layers[3].attns.get(1).attention },
    );

    // Bigger blocks from `model`.
    try ctx.testLayer(PreProcessorTest{}, "preprocessor_rows", {});
    try ctx.testLayer(PatchBuilderTest{ .inner = loaded.loaded.inner.autoregressor.model.patch_builder }, "model.patch_builder", {});
    try ctx.testLayer(
        PatchRepresentationTest{ .inner = loaded.loaded.inner.autoregressor.model.representation },
        "model.patch_representation",
        .{ .inner = loaded.weights.autoregressor.model.representation },
    );
    try ctx.testLayer(
        AttentionPlannerTest{ .inner = loaded.loaded.inner.autoregressor.model.attn_planner },
        "model.attn_planner",
        {},
    );
    try ctx.testLayer(
        TransformerBlockTest{
            .inner = loaded.loaded.inner.autoregressor.model.transformer.layers[0],
            .horizon_patches = loaded.loaded.inner.autoregressor.model.attn_planner.horizon_patches,
        },
        "model.transformer.layers.0",
        .{ .inner = loaded.weights.autoregressor.model.transformer.layers[0] },
    );
    try ctx.testLayer(
        TransformerBlockTest{
            .inner = loaded.loaded.inner.autoregressor.model.transformer.layers[3],
            .horizon_patches = loaded.loaded.inner.autoregressor.model.attn_planner.horizon_patches,
        },
        "model.transformer.layers.3",
        .{ .inner = loaded.weights.autoregressor.model.transformer.layers[3] },
    );
    try ctx.testLayer(
        TransformerTest{
            .inner = loaded.loaded.inner.autoregressor.model.transformer,
            .horizon_patches = loaded.loaded.inner.autoregressor.model.attn_planner.horizon_patches,
        },
        "model.transformer",
        .{ .inner = loaded.weights.autoregressor.model.transformer },
    );
    try ctx.testLayer(
        QuantileHeadTest{ .inner = loaded.loaded.inner.autoregressor.model.head },
        "model.head",
        .{ .inner = loaded.weights.autoregressor.model.head },
    );
    try ctx.testLayer(
        QuantileDenormTest{ .inner = loaded.loaded.inner.autoregressor.model.patch_builder },
        "model.quantile_denorm",
        {},
    );
    try ctx.testLayer(
        HorizonReframerTest{ .inner = loaded.loaded.inner.autoregressor.model.reframer },
        "quantile_reframer",
        {},
    );

    // Full model.
    try ctx.testLayer(
        ForecasterTest{ .inner = loaded.loaded.inner },
        "forecaster",
        .{ .inner = loaded.weights },
    );
}

/// Arguments shared by every `zml.testing.testLayer` call.
const TestContext = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    activations: zml.io.TensorStore.View,

    fn testLayer(self: TestContext, layr: anytype, name: []const u8, layer_weights: zml.Bufferized(@TypeOf(layr))) !void {
        return zml.testing.testLayer(
            self.allocator,
            self.io,
            self.platform,
            layr,
            .forward,
            self.activations,
            name,
            layer_weights,
            &.{},
            .{},
        );
    }
};

/// Symbolic model with its weights loaded on the platform.
const TestModel = struct {
    registry: zml.safetensors.TensorRegistry,
    store: zml.io.TensorStore,
    loaded: model.LoadedForecaster,
    weights: model.Buffers,

    /// Initialized in place because `store` keeps a pointer to `registry`.
    fn init(self: *TestModel, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, path: []const u8, forecast_steps: u32) !void {
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);

        self.registry = try .fromPath(allocator, io, path);
        errdefer self.registry.deinit();

        self.store = .fromRegistry(allocator, &self.registry, &.{platform.replicated_mesh});
        errdefer self.store.deinit();

        self.loaded = try .init(allocator, io, dir, self.store.view(), forecast_steps, null, model.disableF64(platform));
        errdefer self.loaded.deinit(allocator);

        self.weights = try self.loaded.loadBuffers(allocator, io, platform, &self.store);
    }

    fn deinit(self: *TestModel, allocator: std.mem.Allocator) void {
        self.loaded.unloadBuffers(&self.weights, allocator);
        self.loaded.deinit(allocator);
        self.store.deinit();
        self.registry.deinit();
    }
};

const SinCosRopeTest = struct {
    inner: layer.SinCosRope,

    pub fn forward(self: SinCosRopeTest, _: Tensor, positions: Tensor) layer.SinCosRope.CosSin {
        return self.inner.forward(positions, .dim_head);
    }
};

const RmsNormTest = struct {
    inner: layer.RmsNorm,

    pub fn forward(self: RmsNormTest, x: Tensor) Tensor {
        return self.inner.forward(x.withPartialTags(.{.hidden}));
    }
};

const FusedSwiGluTest = struct {
    inner: layer.FusedSwiGlu,

    pub fn forward(self: FusedSwiGluTest, x: Tensor) Tensor {
        return self.inner.forward(x.withPartialTags(.{.hidden}));
    }
};

const AttentionTest = struct {
    inner: layer.Attention,
    is_time: bool,

    pub fn forward(self: AttentionTest, x: Tensor, mask: Tensor, cos: Tensor, sin: Tensor) Tensor {
        const tagged_x = x.withTags(.{ .row, .token, .hidden });
        if (self.is_time) {
            const tagged_mask = mask.squeeze(1).withTags(.{ .row, .q, .k });
            return self.inner.forward(tagged_x, .{ .mask = tagged_mask }, .token, .hidden, .{
                .cos = cos.withTags(.{ .row, .token, .hd }),
                .sin = sin.withTags(.{ .row, .token, .hd }),
            });
        } else {
            const tagged_mask = mask.squeeze(1).withTags(.{ .token, .q, .k });
            return self.inner.forward(tagged_x, .{ .mask = tagged_mask }, .row, .hidden, null);
        }
    }
};

const PreProcessorTest = struct {
    pub fn forward(_: PreProcessorTest, values: Tensor, roles: Tensor, groups: Tensor) model.Model.Inputs {
        const ragged: domain.RaggedIndices = .{
            .groups = groups.withTags(.{.row}),
            .roles = roles.withTags(.{.row}),
        };
        return .{
            .series = model.PreProcessor.forward(values.withTags(.{ .row, .time }), ragged),
            .ragged = ragged,
        };
    }
};

const PatchBuilderTest = struct {
    inner: model.PatchBuilder,

    pub fn forward(self: PatchBuilderTest, values: Tensor, mask: Tensor) model.PatchBuilder.Output {
        return self.inner.forward(.{
            .values = values.withTags(.{ .row, .time }),
            .mask = mask.withTags(.{ .row, .time }),
        });
    }
};

const PatchRepresentationTest = struct {
    inner: model.PatchRepresentation,

    pub fn forward(self: PatchRepresentationTest, values: Tensor, mask: Tensor) Tensor {
        return self.inner.forward(.{
            .values = values.withTags(.{ .row, .token, .patch_time }),
            .mask = mask.withTags(.{ .row, .token, .patch_time }),
        });
    }
};

const AttentionPlannerTest = struct {
    inner: model.AttentionPlanner,

    /// Same layout as the reference: the time mask as one full `{.row, .token_q, .token_k}` tensor.
    const Plan = struct {
        time_mask: Tensor,
        variate_mask: Tensor,
        positions: Tensor,
    };

    pub fn forward(self: AttentionPlannerTest, observed: Tensor, groups: Tensor, roles: Tensor) Plan {
        const ragged: domain.RaggedIndices = .{
            .groups = groups.withTags(.{.row}),
            .roles = roles.withTags(.{.row}).convert(.u8),
        };
        const plan = self.inner.forward(observed.withTags(.{ .row, .token, .patch_time }), ragged);
        return .{
            .time_mask = plan.time_mask.all(.token_k, .token_q),
            .variate_mask = plan.variate_mask,
            .positions = plan.positions,
        };
    }
};

/// Split a full `{.row, .token_q, .token_k}` time mask into its encoder/decoder streams.
fn splitTimeMask(full: Tensor, horizon_patches: u32) domain.TwoStreamsTensor {
    const n = full.dim(.token_k) - horizon_patches;
    const enc_q = full.slice(.token_q, .{ .end = n });
    const dec_q = full.slice(.token_q, .{ .start = n });
    return .{
        .enc_to_enc = enc_q.slice(.token_k, .{ .end = n }),
        .dec_to_enc = dec_q.slice(.token_k, .{ .end = n }),
        .dec_to_dec = dec_q.slice(.token_k, .{ .start = n }),
    };
}

const TransformerBlockTest = struct {
    inner: layer.TransformerBlock,
    horizon_patches: u32,

    pub fn forward(self: TransformerBlockTest, x: Tensor, time_mask: Tensor, variate_mask: Tensor, cos: Tensor, sin: Tensor) Tensor {
        return self.inner.forward(
            x.withTags(.{ .row, .token, .hidden }),
            .{
                .time = splitTimeMask(time_mask.squeeze(1).withTags(.{ .row, .token_q, .token_k }), self.horizon_patches),
                .variate = variate_mask.squeeze(1).withTags(.{ .token, .row_q, .row_k }),
            },
            .{
                .cos = cos.withTags(.{ .row, .token, .hd }),
                .sin = sin.withTags(.{ .row, .token, .hd }),
            },
        );
    }
};

const TransformerTest = struct {
    inner: model.Transformer,
    horizon_patches: u32,

    pub fn forward(self: TransformerTest, x: Tensor, time_mask: Tensor, variate_mask: Tensor, positions: Tensor) Tensor {
        return self.inner.forward(x.withTags(.{ .row, .token, .hidden }), .{
            .time_mask = splitTimeMask(time_mask.squeeze(1).withTags(.{ .row, .token_q, .token_k }), self.horizon_patches),
            .variate_mask = variate_mask.squeeze(1).withTags(.{ .token, .row_q, .row_k }),
            .positions = positions.withTags(.{ .row, .token }),
        });
    }
};

const QuantileHeadTest = struct {
    inner: model.QuantileHead,

    pub fn forward(self: QuantileHeadTest, x: Tensor) Tensor {
        return self.inner.forward(x.withTags(.{ .row, .token, .hidden }));
    }
};

const QuantileDenormTest = struct {
    inner: model.PatchBuilder,

    pub fn forward(self: QuantileDenormTest, y: Tensor, locations: Tensor, scales: Tensor) Tensor {
        return self.inner.denormalize(
            y.withTags(.{ .row, .time, .quantile }),
            .{
                .locations = locations.withTags(.{ .row, .token }),
                .scales = scales.withTags(.{ .row, .token }),
            },
        );
    }
};

const HorizonReframerTest = struct {
    inner: model.HorizonReframer,

    /// Captured with `target_rows = None`, so `loc` / `scale` are `in.3` / `in.4`.
    /// `loc` / `scale` are already one value per patch `(R, T / patch_size)`.
    pub fn forward(
        self: HorizonReframerTest,
        quantiles: Tensor,
        context: Tensor,
        mask: Tensor,
        target_rows: Tensor,
        loc: Tensor,
        scale: Tensor,
    ) Tensor {
        // Turn the boolean target mask back into roles.
        const is_target = target_rows.withTags(.{.row});
        const roles = is_target.select(
            domain.Role.target.intoTensor().broad(is_target.shape()),
            domain.Role.past_cov.intoTensor().broad(is_target.shape()),
        );
        return self.inner.forward(
            quantiles.withTags(.{ .row, .time, .quantile }),
            .{
                .series = .{
                    .values = context.withTags(.{ .row, .time }),
                    .mask = mask.withTags(.{ .row, .time }),
                },
                .ragged = .{
                    .roles = roles,
                    // Unused by the reframer.
                    .groups = .zeroes(roles.shape()),
                },
            },
            .{
                .locations = loc.withTags(.{ .row, .token }),
                .scales = scale.withTags(.{ .row, .token }),
            },
        );
    }
};

const ForecasterTest = struct {
    inner: model.Forecaster,

    /// Ragged rows `(R, T)` with missing values as NaN. Returns quantiles `(R, H, Q)`.
    /// Non-target rows are zeroed, as in the capture.
    pub fn forward(self: ForecasterTest, values: Tensor, groups: Tensor, roles_: Tensor) Tensor {
        const roles = roles_.withTags(.{.row});
        const quantiles = self.inner.forward(.{
            .values = values.withTags(.{ .row, .time }),
            .ragged = .{
                .groups = groups.withTags(.{.row}),
                .roles = roles,
            },
        });
        const is_target = domain.Role.target.selectIn(roles).broad(quantiles.shape().withDtype(.bool));
        return is_target.select(quantiles, .scalar(0.0, quantiles.dtype()));
    }
};

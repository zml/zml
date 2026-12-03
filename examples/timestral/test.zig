const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const main_ = @import("main.zig");
const masking = @import("masking.zig");
const model = @import("model.zig");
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

    var loaded: LoadedModel = undefined;
    try loaded.init(allocator, io, platform, args.model);
    defer loaded.deinit(allocator);

    var activation_registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.activations);
    defer activation_registry.deinit();

    var activation_store: zml.io.TensorStore = .fromRegistry(allocator, &activation_registry, &.{platform.replicated_mesh});
    defer activation_store.deinit();

    const ctx: TestContext = .{
        .allocator = allocator,
        .io = io,
        .platform = platform,
        .activations = activation_store.view(),
    };

    // Individual layers.
    try ctx.testLayer(
        SinCosRopeTest{ .inner = loaded.model.transformer.rope },
        "model.transformer.rope",
        {},
    );
    try ctx.testLayer(
        RmsNormTest{ .inner = loaded.model.transformer.out_norm },
        "model.transformer.out_norm",
        .{ .inner = loaded.weights.transformer.out_norm },
    );
    try ctx.testLayer(
        FusedSwiGluTest{ .inner = loaded.model.transformer.layers[0].mlp },
        "model.transformer.layers.0.mlp",
        .{ .inner = loaded.weights.transformer.layers[0].mlp },
    );
    try ctx.testLayer(
        AttentionTest{ .inner = loaded.model.transformer.layers[0].attns.get(0).attention, .is_time = true },
        "model.transformer.layers.0.attns.0",
        .{ .inner = loaded.weights.transformer.layers[0].attns.get(0).attention },
    );
    // Layer 3 is `time_variate`: attention 1 is the variate one.
    try ctx.testLayer(
        AttentionTest{ .inner = loaded.model.transformer.layers[3].attns.get(1).attention, .is_time = false },
        "model.transformer.layers.3.attns.1",
        .{ .inner = loaded.weights.transformer.layers[3].attns.get(1).attention },
    );

    // Bigger blocks from `model`.
    try ctx.testLayer(PreprocessorTargetsSeriesTest{}, "preprocessor_targets", {});
    try ctx.testLayer(PreprocessorRowsTest{}, "preprocessor_rows", {});
    try ctx.testLayer(PatchBuilderTest{ .inner = loaded.model.patch_builder }, "model.patch_builder", {});
    try ctx.testLayer(
        PatchRepresentationTest{ .inner = loaded.model.representation },
        "model.patch_representation",
        .{ .inner = loaded.weights.representation },
    );
    try ctx.testLayer(
        AttentionPlannerTest{ .inner = loaded.model.attn_planner },
        "model.attn_planner",
        {},
    );
    try ctx.testLayer(
        TransformerBlockTest{ .inner = loaded.model.transformer.layers[0] },
        "model.transformer.layers.0",
        .{ .inner = loaded.weights.transformer.layers[0] },
    );
    try ctx.testLayer(
        TransformerBlockTest{ .inner = loaded.model.transformer.layers[3] },
        "model.transformer.layers.3",
        .{ .inner = loaded.weights.transformer.layers[3] },
    );
    try ctx.testLayer(
        TransformerTest{ .inner = loaded.model.transformer },
        "model.transformer",
        .{ .inner = loaded.weights.transformer },
    );
    try ctx.testLayer(
        QuantileHeadTest{ .inner = loaded.model.head },
        "model.head",
        .{ .inner = loaded.weights.head },
    );
    try ctx.testLayer(QuantileDenormTest{ .inner = loaded.model.patch_builder }, "model.quantile_denorm", {});
    try ctx.testLayer(
        HorizonReframerTest{ .inner = loaded.model.reframer },
        "quantile_reframer",
        {},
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
const LoadedModel = struct {
    config: std.json.Parsed(model.Config),
    registry: zml.safetensors.TensorRegistry,
    store: zml.io.TensorStore,
    model: model.Model,
    weights: zml.Bufferized(model.Model),

    /// Initialized in place because `store` keeps a pointer to `registry`.
    fn init(self: *LoadedModel, allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, path: []const u8) !void {
        var dir = try std.Io.Dir.cwd().openDir(io, path, .{});
        defer dir.close(io);

        self.config = try main_.parseConfig(model.Config, allocator, io, dir);
        errdefer self.config.deinit();

        self.registry = try .fromPath(allocator, io, path);
        errdefer self.registry.deinit();

        self.store = .fromRegistry(allocator, &self.registry, &.{platform.replicated_mesh});
        errdefer self.store.deinit();

        // Keeps slices into `config`, which must outlive it.
        self.model = .init(allocator, self.store.view(), self.config.value);

        self.weights = try zml.mem.bufferize(allocator, model.Model, &self.model);
        errdefer model.Model.unloadBuffers(&self.weights, allocator);

        var loader: zml.io.Loader = try .init(allocator, platform, .default);
        defer loader.deinit();

        try loader.load(io, model.Model, &self.model, &self.weights, &self.store, .{});
        try loader.await(io);
    }

    fn deinit(self: *LoadedModel, allocator: std.mem.Allocator) void {
        model.Model.unloadBuffers(&self.weights, allocator);
        self.model.deinit(allocator);
        self.store.deinit();
        self.registry.deinit();
        self.config.deinit();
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
            return self.inner.forward(tagged_x, tagged_mask, .token, .hidden, .{
                .cos = cos.withTags(.{ .row, .token, .hd }),
                .sin = sin.withTags(.{ .row, .token, .hd }),
            });
        } else {
            const tagged_mask = mask.squeeze(1).withTags(.{ .token, .q, .k });
            return self.inner.forward(tagged_x, tagged_mask, .row, .hidden, null);
        }
    }
};

const PreprocessorTargetsSeriesTest = struct {
    pub fn forward(_: PreprocessorTargetsSeriesTest, targets: Tensor) model.PreProcessor.TargetsSeries {
        return .make(targets.withTags(.{ .batch, .variate, .time }));
    }
};

const PreprocessorRowsTest = struct {
    pub fn forward(_: PreprocessorRowsTest, values: Tensor, mask: Tensor) model.PreProcessor.Rows {
        return .make(.{
            .values = values.withTags(.{ .batch, .variate, .time }),
            .mask = mask.withTags(.{ .batch, .variate, .time }),
        });
    }
};

const PatchBuilderTest = struct {
    inner: model.PatchBuilder,

    pub fn forward(self: PatchBuilderTest, values: Tensor, mask: Tensor) model.PatchBuilder.Output {
        return self.inner.forward(.{
            .values = values.withTags(.{ .row, .time }),
            .mask = mask.withTags(.{ .row, .time }),
            // Unused by the scaler.
            .roles = undefined,
            .group = undefined,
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

    pub fn forward(self: AttentionPlannerTest, observed: Tensor, group: Tensor) model.AttentionPlanner.Plan {
        return self.inner.forward(
            observed.withTags(.{ .row, .token, .patch_time }),
            group.withTags(.{.row}),
        );
    }
};

const TransformerBlockTest = struct {
    inner: layer.TransformerBlock,

    pub fn forward(self: TransformerBlockTest, x: Tensor, time_mask: Tensor, variate_mask: Tensor, cos: Tensor, sin: Tensor) Tensor {
        return self.inner.forward(
            x.withTags(.{ .row, .token, .hidden }),
            .{
                .time = time_mask.squeeze(1).withTags(.{ .row, .token_q, .token_k }),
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

    pub fn forward(self: TransformerTest, x: Tensor, time_mask: Tensor, variate_mask: Tensor, positions: Tensor) Tensor {
        return self.inner.forward(x.withTags(.{ .row, .token, .hidden }), .{
            .time_mask = time_mask.squeeze(1).withTags(.{ .row, .token_q, .token_k }),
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
            model.Role.target.intoTensor().broad(is_target.shape()),
            model.Role.past_covariate.intoTensor().broad(is_target.shape()),
        );
        return self.inner.forward(
            quantiles.withTags(.{ .row, .time, .quantile }),
            .{
                .values = context.withTags(.{ .row, .time }),
                .mask = mask.withTags(.{ .row, .time }),
                .roles = roles,
                // Unused by the reframer.
                .group = .zeroes(roles.shape()),
            },
            .{
                .locations = loc.withTags(.{ .row, .token }),
                .scales = scale.withTags(.{ .row, .token }),
            },
        );
    }
};

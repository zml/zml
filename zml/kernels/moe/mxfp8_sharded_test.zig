//! 4-shard expert-mesh Triton MXFP8 MoE test (GLM-5.4 routed experts):
//! exercises 256 experts at top-8 reaching every shard and real 6144/2048 dims,
//! with E8M0 scales varying across expert, output row, and K-group.
const std = @import("std");

const fixtures = @import("zml/kernels/moe/fixtures");
const GlobalOptions = @import("zml/kernels/moe/api").Options;
const reference = @import("zml/kernels/moe/stablehlo");
const zml = @import("zml");
const Tensor = zml.Tensor;
const Shape = zml.Shape;

const Outputs = struct { actual: Tensor, expected: Tensor };

test "Triton MXFP8 4-shard expert-mesh" {
    const platform = zml.testing.env();
    if (!zml.moe.Backend.triton.isAvailable(platform)) return error.SkipZigTest;
    const expert_mesh = platform.meshes.get("experts") orelse
        try @constCast(platform).registerMesh("experts", .mesh(.{ .experts = .high_bandwidth }));
    const shards = expert_mesh.numPartitionsForLogicalAxis(.experts);
    if (shards < 2) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Spec = struct {
        experts: i64,
        width: i64,
        intermediate: i64,
        tokens: i64,
        topk: i64,
    };
    const Mxfp8Case = struct {
        fn makeScales(shape: Shape, seed: i64) Tensor {
            // Vary E8M0 exponents across expert, output row, and K-group using
            // coprime strides so any shard/row/group indexing bug is exposed.
            const e = Tensor.iota(shape.withDtype(.i32), 0).mul(Tensor.scalar(7, .i32));
            const r = Tensor.iota(shape.withDtype(.i32), 1).mul(Tensor.scalar(13, .i32));
            const g = Tensor.iota(shape.withDtype(.i32), 2).mul(Tensor.scalar(5, .i32));
            const exp_offset = e.add(r).add(g).addConstant(seed).remainder(Tensor.scalar(5, .i32));
            // Exponents 121..125 (2^-6 .. 2^-2) keep 6144-wide sums in BF16 normal range.
            return exp_offset.addConstant(121).convert(.u8).bitCast(.f8e8m0);
        }

        fn makeLinear(shape: Shape, weight_mult: i64, scale_seed: i64) zml.nn.Linear {
            const weight = fixtures.generateDeterministicTensor(shape, weight_mult, 16).convert(.f8e4m3fn);
            const scale_shape: Shape = .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 32) }, .f8e8m0);
            return .{
                .weight = weight,
                .tag = shape.tag(2),
                .quantization = .{
                    .scheme = .mxfp8,
                    .scales = makeScales(scale_shape, scale_seed),
                },
            };
        }

        fn forward(input: Tensor, spec: Spec, mesh: *const zml.Mesh, num_shards: i64) Outputs {
            const gate_up = makeLinear(.init(.{ .expert = spec.experts, .dout = 2 * spec.intermediate, .d = spec.width }, .bf16), 7, 1);
            const down = makeLinear(.init(.{ .expert = spec.experts, .d = spec.width, .dout = spec.intermediate }, .bf16), 11, 3);

            // Spread every token's top-k routes across all expert shards.
            const route_shape = Shape.init(.{ .t = spec.tokens, .topk = spec.topk }, .i32);
            const t_idx = Tensor.iota(route_shape, .t);
            const k_idx = Tensor.iota(route_shape, .topk);
            const per_shard = @divExact(spec.experts, num_shards);
            const ids = k_idx.mul(Tensor.scalar(per_shard, .i32))
                .add(t_idx.mul(Tensor.scalar(17, .i32)))
                .add(k_idx.mul(Tensor.scalar(3, .i32)))
                .remainder(Tensor.scalar(spec.experts, .i32));
            const weights = k_idx.add(t_idx).remainder(Tensor.scalar(4, .i32)).convert(.f32).addConstant(1).scale(0.125);

            const opts: GlobalOptions = .{
                .activation = .{ .swiglu = .{} },
                .quantize_input = true,
                .routing_weight_placement = .after_down,
            };
            const actual = zml.moe.forwardMoe(input, ids, weights, gate_up, down, .triton, mesh, .{
                .in_specs = .{
                    .input = .replicated,
                    .ids = .replicated,
                    .weights = .replicated,
                    .gate_up = .parse(.{ .expert = .experts }),
                    .down = .parse(.{ .expert = .experts }),
                },
                .out_specs = .replicated,
            }, opts);
            const expected = reference.reference(input, ids, weights, gate_up, down, .{
                .activation = .{ .swiglu = .{} },
                .quantize_input = true,
                .routing_weight_placement = .after_down,
                .input_quantization = .automatic,
            });
            return .{ .actual = actual, .expected = expected };
        }
    };

    const specs = [_]Spec{
        // (a) Full GLM-5.4 expert count (256) and top-8 reaching every shard.
        .{ .experts = 256, .width = 256, .intermediate = 256, .tokens = 16, .topk = 8 },
        // (b) Real GLM-5.4 hidden/intermediate dimensions (6144/2048) sharded across experts.
        .{ .experts = 8, .width = 6144, .intermediate = 2048, .tokens = 8, .topk = 4 },
    };

    for (specs) |spec| {
        const input_shape = Shape.init(.{ .t = spec.tokens, .d = spec.width }, .bf16).withPartitioning(expert_mesh, .{ .t = .replicated, .d = .replicated });
        var exe = try platform.compileFn(allocator, io, Mxfp8Case.forward, .{ Tensor.fromShape(input_shape), spec, expert_mesh, @as(i64, @intCast(shards)) }, .{ .meshes = &.{expert_mesh} });
        defer exe.deinit();

        var host = try zml.Slice.alloc(allocator, input_shape);
        defer host.free(allocator);
        for (host.items(zml.floats.BFloat16), 0..) |*value, i| {
            const f = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + i / 128) % 23)) - 11)) / 32.0;
            value.* = .fromF32(f);
        }
        var input = try zml.Buffer.fromSlice(io, platform, host);
        defer input.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var output: zml.Bufferized(Outputs) = undefined;
        runner.run(io, .{input}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Outputs, &output);

        try zml.testing.expectClose(io, output.expected, output.actual, .{
            .absolute_tolerance = 0.015625,
            .relative_tolerance = 0.02,
            .minimum_close_fraction = 1,
        });
    }
}

test "CuTe SM10x MXFP8 4-shard expert-mesh (GLM-5.4 6144/2048)" {
    const platform = zml.testing.env();
    if (!zml.moe.cute.isMxfp8Supported(platform)) return error.SkipZigTest;
    const expert_mesh = platform.meshes.get("experts") orelse
        try @constCast(platform).registerMesh("experts", .mesh(.{ .experts = .high_bandwidth }));
    const shards = expert_mesh.numPartitionsForLogicalAxis(.experts);
    if (shards < 2) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const Spec = struct {
        experts: i64,
        width: i64,
        intermediate: i64,
        tokens: i64,
        topk: i64,
    };
    const CuteMxfp8Case = struct {
        fn makeScales(shape: Shape, seed: i64) Tensor {
            const e = Tensor.iota(shape.withDtype(.i32), 0).mul(Tensor.scalar(7, .i32));
            const r = Tensor.iota(shape.withDtype(.i32), 1).mul(Tensor.scalar(13, .i32));
            const g = Tensor.iota(shape.withDtype(.i32), 2).mul(Tensor.scalar(5, .i32));
            const exp_offset = e.add(r).add(g).addConstant(seed).remainder(Tensor.scalar(5, .i32));
            return exp_offset.addConstant(121).convert(.u8).bitCast(.f8e8m0);
        }

        fn makeLinear(shape: Shape, weight_mult: i64, scale_seed: i64) zml.nn.Linear {
            const weight = fixtures.generateDeterministicTensor(shape, weight_mult, 16).convert(.f8e4m3fn);
            const scale_shape: Shape = .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 32) }, .f8e8m0);
            return .{
                .weight = weight,
                .tag = shape.tag(2),
                .quantization = .{
                    .scheme = .mxfp8,
                    .scales = makeScales(scale_shape, scale_seed),
                },
            };
        }

        fn forward(input: Tensor, spec: Spec, mesh: *const zml.Mesh, num_shards: i64, use_triton_ref: bool, placement: zml.moe.RoutingWeightPlacement) Outputs {
            const canonical: fixtures.ExpertFixture = .{
                .gate_up = makeLinear(.init(.{ .expert = spec.experts, .dout = 2 * spec.intermediate, .d = spec.width }, .bf16), 7, 1),
                .down = makeLinear(.init(.{ .expert = spec.experts, .d = spec.width, .dout = spec.intermediate }, .bf16), 11, 3),
            };
            const prepared = fixtures.prepareForBackend(canonical, .cute, false);

            const route_shape = Shape.init(.{ .t = spec.tokens, .topk = spec.topk }, .i32);
            const t_idx = Tensor.iota(route_shape, .t);
            const k_idx = Tensor.iota(route_shape, .topk);
            const per_shard = @divExact(spec.experts, num_shards);
            const ids = k_idx.mul(Tensor.scalar(per_shard, .i32))
                .add(t_idx.mul(Tensor.scalar(17, .i32)))
                .add(k_idx.mul(Tensor.scalar(3, .i32)))
                .remainder(Tensor.scalar(spec.experts, .i32));
            const weights = k_idx.add(t_idx).remainder(Tensor.scalar(4, .i32)).convert(.f32).addConstant(1).scale(0.125);

            const opts: GlobalOptions = .{
                .activation = .{ .swiglu = .{} },
                .quantize_input = true,
                .routing_weight_placement = placement,
            };
            const part: zml.moe.Partitioning = .{
                .in_specs = .{
                    .input = .replicated,
                    .ids = .replicated,
                    .weights = .replicated,
                    .gate_up = .parse(.{ .expert = .experts }),
                    .down = .parse(.{ .expert = .experts }),
                },
                .out_specs = .replicated,
            };
            const actual = zml.moe.forwardMoe(input, ids, weights, prepared.gate_up, prepared.down, .cute, mesh, part, opts);
            const expected = if (use_triton_ref)
                zml.moe.forwardMoe(input, ids, weights, canonical.gate_up, canonical.down, .triton, mesh, part, opts)
            else
                reference.reference(input, ids, weights, canonical.gate_up, canonical.down, .{
                    .activation = .{ .swiglu = .{} },
                    .quantize_input = true,
                    .routing_weight_placement = placement,
                    .input_quantization = .automatic,
                });
            return .{ .actual = actual, .expected = expected };
        }
    };

    // Cover every tile width on 4 shards (with tileN using global_experts) plus .before_down
    // and a 0-local-route shard (tokens=1, topk=2 on 4 shards):
    // - tokens=1, topk=2 -> direct (N=8), 2 shards receive 0 routes
    // - tokens=1, topk=8 -> direct (N=8), all shards active
    // - tokens=16, topk=8, experts=16 -> N=16 (.after_down and .before_down)
    // - tokens=512, topk=8, experts=256 -> rpe=16 -> N=32 (real GLM-5.4 256-expert geometry)
    // - tokens=1024, topk=8, experts=256 -> rpe=32 -> N=64
    // - tokens=1024, topk=8, experts=64 -> rpe=128 -> N=128
    const Case = struct {
        spec: Spec,
        triton_ref: bool,
        placement: zml.moe.RoutingWeightPlacement = .after_down,
    };
    const cases = [_]Case{
        .{ .spec = .{ .experts = 16, .width = 6144, .intermediate = 2048, .tokens = 1, .topk = 2 }, .triton_ref = false },
        .{ .spec = .{ .experts = 16, .width = 6144, .intermediate = 2048, .tokens = 1, .topk = 8 }, .triton_ref = false },
        .{ .spec = .{ .experts = 16, .width = 6144, .intermediate = 2048, .tokens = 16, .topk = 8 }, .triton_ref = false },
        .{ .spec = .{ .experts = 16, .width = 6144, .intermediate = 2048, .tokens = 16, .topk = 8 }, .triton_ref = false, .placement = .before_down },
        .{ .spec = .{ .experts = 256, .width = 6144, .intermediate = 2048, .tokens = 512, .topk = 8 }, .triton_ref = true },
        .{ .spec = .{ .experts = 256, .width = 6144, .intermediate = 2048, .tokens = 1024, .topk = 8 }, .triton_ref = true },
        .{ .spec = .{ .experts = 64, .width = 6144, .intermediate = 2048, .tokens = 1024, .topk = 8 }, .triton_ref = true },
    };

    for (cases) |c| {
        const spec = c.spec;
        const input_shape = Shape.init(.{ .t = spec.tokens, .d = spec.width }, .bf16).withPartitioning(expert_mesh, .{ .t = .replicated, .d = .replicated });
        var exe = try platform.compileFn(allocator, io, CuteMxfp8Case.forward, .{ Tensor.fromShape(input_shape), spec, expert_mesh, @as(i64, @intCast(shards)), c.triton_ref, c.placement }, .{ .meshes = &.{expert_mesh} });
        defer exe.deinit();

        var host = try zml.Slice.alloc(allocator, input_shape);
        defer host.free(allocator);
        for (host.items(zml.floats.BFloat16), 0..) |*value, i| {
            const f = @as(f32, @floatFromInt(@as(i32, @intCast((i * 13 + i / 128) % 23)) - 11)) / 32.0;
            value.* = .fromF32(f);
        }
        var input = try zml.Buffer.fromSlice(io, platform, host);
        defer input.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var output: zml.Bufferized(Outputs) = undefined;
        runner.run(io, .{input}, .{&output}, .{ .wait = true });
        defer zml.Buffer.deinitAll(Outputs, &output);

        try zml.testing.expectClose(io, output.expected, output.actual, .{
            .absolute_tolerance = 0.02,
            .relative_tolerance = 0.03,
            .minimum_close_fraction = 1,
        });
    }
}

const std = @import("std");

const zml = @import("zml");
const Tensor = zml.Tensor;
const Shape = zml.Shape;
const moe_metal = @import("zml/kernels/moe/metal");
const moe_ref = @import("zml/kernels/moe/stablehlo");
const moe_api = @import("zml/kernels/moe/api");
const Activation = moe_api.Activation;
const Placement = moe_api.RoutingWeightPlacement;

fn elapsedUs(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1000.0;
}

// ============================================================================
// 1. Generic zml.kernel.metal.callDual test (constant struct, TG mem, NAX tier)
// ============================================================================

const DualScaleBiasParams = extern struct {
    n: i32,
    bias: f32,
};

const DualScaleBiasStruct: zml.kernel.metal.Struct = .{
    .name = "DualScaleBiasParams",
    .fields = &.{
        .{ .name = "n", .type = .int },
        .{ .name = "bias", .type = .float },
    },
};

const DualScaleBias = struct {
    const Cfg = struct { scale: i32 };

    const SteelKernel = zml.kernel.metal.Kernel(Cfg, .{
        .name = "scale_bias_base",
        .inputs = &.{"x"},
        .outputs = &.{"y"},
        .constants = &.{"p"},
        .run = run,
    });

    const NaxKernel = zml.kernel.metal.Kernel(Cfg, .{
        .name = "scale_bias_nax",
        .inputs = &.{"x"},
        .outputs = &.{"y"},
        .constants = &.{"p"},
        .required_threads_per_threadgroup = true,
        .run = run,
    });

    fn run(b: *zml.kernel.metal.Builder, cfg: Cfg) zml.kernel.metal.FinishError!void {
        const a = try b.declareArgs(.{
            .x = .{ .buffer = .{ .type = .float, .const_ = true } },
            .y = .{ .buffer = .{ .type = .float } },
            .p = .{ .constant_struct = DualScaleBiasStruct },
            .smem = .{ .threadgroup = .float },
            .tid = .{ .thread_index_in_threadgroup = .uint },
            .gid = .{ .thread_position_in_grid = .uint },
        });
        var in_b = b.openIf(a.gid.to(.int).lt(a.p.field("n")));
        {
            const scale: f32 = @floatFromInt(cfg.scale);
            a.smem.store(a.tid, b.fma(a.x.load(a.gid), scale, a.p.field("bias")));
            b.threadgroupBarrier(.mem_threadgroup);
            a.y.store(a.gid, a.smem.load(a.tid));
            in_b.close();
        }
    }
};

fn runDualAirKernelFn(x: Tensor) Tensor {
    const params: DualScaleBiasParams = .{ .n = @intCast(x.dim(0)), .bias = 1.5 };
    return zml.kernel.metal.callDual(
        DualScaleBias.SteelKernel,
        DualScaleBias.NaxKernel,
        .{ .x = x },
        .{ .y = x.shape() },
        .{
            .cfg = .{ .scale = 3 },
            .grid = .{ 4, 1, 1 },
            .threadgroup = .{ 32, 1, 1 },
            .threadgroup_memory = 32 * @sizeOf(f32),
            .constants = .{ .p = .of(params) },
        },
        .{
            .cfg = .{ .scale = 3 },
            .grid = .{ 4, 1, 1 },
            .threadgroup = .{ 32, 1, 1 },
            .threadgroup_memory = 32 * @sizeOf(f32),
            .constants = .{ .p = .of(params) },
        },
    ).y;
}

test "Metal zml.kernel.metal.callDual dual-tier execution" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const shape = Shape.init(.{ .n = 128 }, .f32);
    const exe = try platform.compileFn(allocator, io, runDualAirKernelFn, .{Tensor.fromShape(shape)}, .{});
    defer exe.deinit();

    var host_in = try zml.Slice.alloc(allocator, shape);
    defer host_in.free(allocator);
    var host_exp = try zml.Slice.alloc(allocator, shape);
    defer host_exp.free(allocator);
    for (host_in.items(f32), host_exp.items(f32), 0..) |*inp, *exp, i| {
        const v: f32 = @as(f32, @floatFromInt(i)) * 0.25 - 10.0;
        inp.* = v;
        exp.* = v * 3.0 + 1.5;
    }

    var buf_in = try zml.Buffer.fromSlice(io, platform, host_in);
    defer buf_in.deinit();
    var buf_exp = try zml.Buffer.fromSlice(io, platform, host_exp);
    defer buf_exp.deinit();

    var runner = try exe.runner(allocator);
    defer runner.deinit(allocator);
    var buf_out: zml.Buffer = undefined;
    runner.run(io, .{buf_in}, .{&buf_out}, .{ .wait = true });
    defer buf_out.deinit();

    try zml.testing.expectClose(io, buf_exp, buf_out, .{
        .absolute_tolerance = 1e-5,
        .relative_tolerance = 1e-5,
        .minimum_close_fraction = 1,
    });
}

// ============================================================================
// 2. Metal Tensor.topK GPU correctness (f32/f16/bf16, asc/desc, rank 1/2/3, swapAxes)
// ============================================================================

const TopKOut = struct {
    actual_vals: Tensor,
    actual_idxs: Tensor,
    ref_vals: Tensor,
    ref_idxs: Tensor,
};

fn topKForward(x: Tensor, axis: i64, k: u32, descending: bool) TopKOut {
    const actual = x.topK(axis, k, .{ .descending = descending });
    const sorted = x.sort(axis, .{ .descending = descending });
    const ax = x.axis(axis);
    return .{
        .actual_vals = actual.values,
        .actual_idxs = actual.indices,
        .ref_vals = sorted.values.slice(ax, .{ .end = k }),
        .ref_idxs = sorted.indices.slice(ax, .{ .end = k }),
    };
}

test "Metal Tensor.topK correctness across dtypes, ranks, and directions" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const TopKCase = struct {
        shape: Shape,
        axis: i64,
        k: u32,
        descending: bool,
    };
    const cases = [_]TopKCase{
        // Router 1D & 2D (Qwen3.6 E=256 k=8)
        .{ .shape = Shape.init(.{ .e = 256 }, .f32), .axis = 0, .k = 8, .descending = true },
        .{ .shape = Shape.init(.{ .t = 4, .e = 256 }, .bf16), .axis = 1, .k = 8, .descending = true },
        .{ .shape = Shape.init(.{ .t = 4, .e = 128 }, .f16), .axis = 1, .k = 8, .descending = true },
        // Ascending
        .{ .shape = Shape.init(.{ .t = 3, .e = 64 }, .f32), .axis = 1, .k = 5, .descending = false },
        // Large N (multi-stage radix path)
        .{ .shape = Shape.init(.{ .t = 2, .v = 2048 }, .f32), .axis = 1, .k = 16, .descending = true },
        // Rank 3 + non-last axis (exercises swapAxes + layout constraints!)
        .{ .shape = Shape.init(.{ .b = 2, .n = 48, .c = 3 }, .f32), .axis = 1, .k = 4, .descending = true },
        // Edge cases k=1 and k=n
        .{ .shape = Shape.init(.{ .t = 2, .e = 16 }, .f32), .axis = 1, .k = 1, .descending = true },
        .{ .shape = Shape.init(.{ .t = 2, .e = 16 }, .f32), .axis = 1, .k = 16, .descending = true },
    };

    for (cases) |c| {
        const exe = try platform.compileFn(allocator, io, topKForward, .{ Tensor.fromShape(c.shape), c.axis, c.k, c.descending }, .{});
        defer exe.deinit();

        var host = try zml.Slice.alloc(allocator, c.shape);
        defer host.free(allocator);
        // Distinct values per row (no ties so index comparison is exact!).
        switch (c.shape.dtype()) {
            inline .f32, .f16, .bf16 => |dt| {
                const items = host.items(dt.toZigType());
                for (items, 0..) |*dst, idx| {
                    // Permute with a coprime multiplier so values are strictly distinct in small dims.
                    const scrambled: i32 = @intCast((idx * 73 + 19) % 4093);
                    const f: f32 = @as(f32, @floatFromInt(scrambled - 2046)) * 0.0625;
                    dst.* = if (dt == .bf16) .fromF32(f) else @floatCast(f);
                }
            },
            else => unreachable,
        }

        var buf_in = try zml.Buffer.fromSlice(io, platform, host);
        defer buf_in.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var out: zml.Bufferized(TopKOut) = undefined;
        runner.run(io, .{buf_in}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(TopKOut, &out);

        try zml.testing.expectClose(io, out.ref_vals, out.actual_vals, .{
            .absolute_tolerance = 0,
            .relative_tolerance = 0,
            .minimum_close_fraction = 1,
        });
        // For bf16/f16, distinct float32 inputs may round to equal bf16 values on large N, so compare values always
        // and indices for f32 (strictly distinct).
        if (c.shape.dtype() == .f32) {
            try zml.testing.expectClose(io, out.ref_idxs, out.actual_idxs, .{
                .absolute_tolerance = 0,
                .relative_tolerance = 0,
                .minimum_close_fraction = 1,
            });
        }
    }
}

// ============================================================================
// 3. Extended Metal MoE tests: fp8_per_channel, mxfp4, tail tiles, invalid routes
// ============================================================================

const MoeCase = struct {
    scheme: ?zml.Quantization.Scheme,
    act_dtype: zml.DataType = .bf16,
    scale_dtype_override: ?zml.DataType = null,
    activation: Activation = .{ .swiglu = .{} },
    placement: Placement = .after_down,
    tokens: i64,
    topk: i64,
    experts: i64,
    width: i64,
    intermediate: i64,
    invalid_routes: bool = false,
    packed_bm16: bool = false,
};

fn detTensor(shape: Shape, mult: i64, div: f64) Tensor {
    return Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32)
        .mul(Tensor.scalar(mult, .i32)).addConstant(3)
        .remainder(Tensor.scalar(17, .i32)).addConstant(-8)
        .convert(.f32).scale(1.0 / div).reshape(shape.withDtype(.f32));
}

fn fp4Tensor(shape: Shape, mult: i64) Tensor {
    const lut = Tensor.constantTensor(.init(.{ .v = 16 }, .f32), std.mem.sliceAsBytes(&[_]f32{
        0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6,
    }));
    const idx = Tensor.arange(.{ .end = @intCast(shape.count()) }, .i32);
    const pair = idx.div(Tensor.scalar(2, .i32));
    const even = pair.mul(Tensor.scalar(mult, .i32)).addConstant(3).remainder(Tensor.scalar(17, .i32)).remainder(Tensor.scalar(16, .i32));
    const odd = pair.mul(Tensor.scalar(3, .i32)).addConstant(7).remainder(Tensor.scalar(19, .i32)).remainder(Tensor.scalar(16, .i32));
    const sel = idx.remainder(Tensor.scalar(2, .i32)).cmp(.EQ, Tensor.scalar(0, .i32)).select(even, odd);
    return lut.gather(.{ .v = sel }, .{}).convert(.f4e2m1).reshape(shape.withDtype(.f4e2m1));
}

fn makeLinear(shape: Shape, scheme: ?zml.Quantization.Scheme, scale_dt_override: ?zml.DataType, mult: i64) zml.nn.Linear {
    const s = scheme orelse return .{
        .weight = detTensor(shape, mult, 16.0).convert(shape.dtype()),
        .tag = shape.tag(2),
    };
    const w = switch (s) {
        .mxfp4, .nvfp4 => fp4Tensor(shape, mult),
        else => detTensor(shape, mult, 16.0).convert(.f8e4m3fn),
    };
    const default_scale_shape: Shape = switch (s) {
        .mxfp4, .mxfp8 => .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 32) }, .f8e8m0),
        .nvfp4 => .init(.{ shape.dim(0), shape.dim(1), @divExact(shape.dim(2), 16) }, .f8e4m3fn),
        .fp8_per_channel => .init(.{ shape.dim(0), shape.dim(1), 1 }, scale_dt_override orelse .f32),
        .fp8_block128 => .init(.{ shape.dim(0), @divExact(shape.dim(1), 128), @divExact(shape.dim(2), 128) }, scale_dt_override orelse .f32),
        else => unreachable,
    };
    const scales = Tensor.arange(.{ .end = @intCast(default_scale_shape.count()) }, .i32)
        .remainder(Tensor.scalar(3, .i32)).convert(.f32).addConstant(1).scale(1.0 / 16.0)
        .reshape(default_scale_shape.withDtype(.f32)).convert(default_scale_shape.dtype());
    const global_scale: ?zml.Quantization.GlobalScale = if (s == .nvfp4)
        .{
            .value = Tensor.arange(.{ .end = @intCast(shape.dim(0)) }, .i32)
                .remainder(Tensor.scalar(2, .i32)).addConstant(1).convert(.f32).scale(0.5).withTags(.{.expert}),
            .operation = .multiply,
        }
    else
        null;
    return .{
        .weight = w,
        .tag = shape.tag(2),
        .quantization = .{
            .scheme = s,
            .scales = scales,
            .global_scale = global_scale,
        },
    };
}

const MoeOut = struct {
    expected: Tensor,
    actual: Tensor,
};

fn moeForward(x: Tensor, c: MoeCase) MoeOut {
    const proj_n: i64 = switch (c.activation) {
        .silu, .gelu, .relu => c.intermediate,
        else => 2 * c.intermediate,
    };
    const gu = makeLinear(.init(.{ .expert = c.experts, .dout = proj_n, .d = c.width }, c.act_dtype), c.scheme, c.scale_dtype_override, 7);
    const dn = makeLinear(.init(.{ .expert = c.experts, .d = c.width, .dout = c.intermediate }, c.act_dtype), c.scheme, c.scale_dtype_override, 11);

    const t_idx = Tensor.arange(.{ .end = @intCast(c.tokens) }, .i32).withTags(.{.t}).broad(.init(.{ .t = c.tokens, .topk = c.topk }, .i32));
    const k_idx = Tensor.arange(.{ .end = @intCast(c.topk) }, .i32).withTags(.{.topk}).broad(.init(.{ .t = c.tokens, .topk = c.topk }, .i32));
    var ids = t_idx.mul(Tensor.scalar(3, .i32)).add(k_idx.mul(Tensor.scalar(2, .i32))).remainder(Tensor.scalar(c.experts, .i32));
    if (c.invalid_routes) {
        // Make token 0 have ALL invalid (-1) routes, and make every 3rd route of other tokens invalid (-1).
        const all_invalid_tok0 = t_idx.cmp(.EQ, Tensor.scalar(0, .i32));
        const partial_invalid = t_idx.add(k_idx).remainder(Tensor.scalar(3, .i32)).cmp(.EQ, Tensor.scalar(0, .i32));
        ids = all_invalid_tok0.logical(.OR, partial_invalid).select(Tensor.scalar(-1, .i32).broad(ids.shape()), ids);
    }
    const weights = k_idx.addConstant(1).convert(.f32).scale(1.0 / @as(f32, @floatFromInt(c.topk + 1))).convert(c.act_dtype);
    const routing: moe_api.LocalRouting = .{
        .ids = ids,
        .weights = weights,
        .global_num_experts = @intCast(c.experts),
        .local_num_experts = @intCast(c.experts),
    };
    const opts: moe_api.Options = .{
        .activation = c.activation,
        .routing_weight_placement = c.placement,
        .quantize_input = false,
    };

    return .{
        .expected = moe_ref.reference(x, ids, weights, gu, dn, .{
            .activation = c.activation,
            .quantize_input = false,
            .input_quantization = .none,
            .routing_weight_placement = c.placement,
        }),
        .actual = if (c.packed_bm16)
            moe_metal.fusedExpertsPacked(x, routing, gu, dn, opts)
        else
            moe_metal.fusedExperts(x, routing, gu, dn, opts),
    };
}

test "Metal MoE extended formats, tail tiles, and invalid routes" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const cases = [_]MoeCase{
        // fp8_per_channel (f32 scales) across all 3 regimes + tail tile
        .{ .scheme = .fp8_per_channel, .tokens = 1, .topk = 4, .experts = 8, .width = 160, .intermediate = 96 },
        .{ .scheme = .fp8_per_channel, .tokens = 6, .topk = 4, .experts = 8, .width = 160, .intermediate = 96 },
        .{ .scheme = .fp8_per_channel, .tokens = 45, .topk = 4, .experts = 8, .width = 160, .intermediate = 96 },
        // fp8_per_channel (bf16 scales) across prefill + decode
        .{ .scheme = .fp8_per_channel, .scale_dtype_override = .bf16, .tokens = 1, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
        .{ .scheme = .fp8_per_channel, .scale_dtype_override = .bf16, .tokens = 40, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
        // fp8_block128 (bf16 scales) across decode + prefill
        .{ .scheme = .fp8_block128, .scale_dtype_override = .bf16, .tokens = 1, .topk = 4, .experts = 8, .width = 256, .intermediate = 128 },
        .{ .scheme = .fp8_block128, .scale_dtype_override = .bf16, .tokens = 33, .topk = 4, .experts = 8, .width = 256, .intermediate = 128 },
        // mxfp4 across all 3 regimes + tail tile (width=192, inter=96)
        .{ .scheme = .mxfp4, .tokens = 1, .topk = 4, .experts = 8, .width = 192, .intermediate = 96 },
        .{ .scheme = .mxfp4, .tokens = 6, .topk = 4, .experts = 8, .width = 192, .intermediate = 96 },
        .{ .scheme = .mxfp4, .tokens = 35, .topk = 4, .experts = 8, .width = 192, .intermediate = 96 },
        // nvfp4 tail tiles (width=192, inter=80 — non-multiple of 128/64/32!) + GeGLU
        .{ .scheme = .nvfp4, .activation = .geglu, .tokens = 1, .topk = 4, .experts = 8, .width = 192, .intermediate = 80 },
        .{ .scheme = .nvfp4, .activation = .geglu, .tokens = 5, .topk = 4, .experts = 8, .width = 192, .intermediate = 80 },
        .{ .scheme = .nvfp4, .activation = .geglu, .tokens = 35, .topk = 4, .experts = 8, .width = 192, .intermediate = 80 },
        // bf16 tail tiles (width=160, inter=96, odd R=57 & R=135)
        .{ .scheme = null, .act_dtype = .bf16, .tokens = 19, .topk = 3, .experts = 6, .width = 160, .intermediate = 96 },
        .{ .scheme = null, .act_dtype = .bf16, .tokens = 45, .topk = 3, .experts = 6, .width = 160, .intermediate = 96 },
        // Invalid negative expert IDs (-1, including all -1 token 0) across all 3 regimes!
        .{ .scheme = .fp8_block128, .tokens = 2, .topk = 4, .experts = 8, .width = 128, .intermediate = 128, .invalid_routes = true },
        .{ .scheme = .fp8_block128, .tokens = 6, .topk = 4, .experts = 8, .width = 128, .intermediate = 128, .invalid_routes = true },
        .{ .scheme = .fp8_block128, .tokens = 40, .topk = 4, .experts = 8, .width = 128, .intermediate = 128, .invalid_routes = true },
        // NAX BM=64 regime (avg_r >= 40)
        .{ .scheme = .fp8_block128, .tokens = 96, .topk = 4, .experts = 8, .width = 256, .intermediate = 128 },
        .{ .scheme = .nvfp4, .tokens = 96, .topk = 4, .experts = 8, .width = 256, .intermediate = 128 },
    };

    for (cases, 0..) |c, ci| {
        const shape = Shape.init(.{ .t = c.tokens, .d = c.width }, c.act_dtype);
        const exe = try platform.compileFn(allocator, io, moeForward, .{ Tensor.fromShape(shape), c }, .{});
        defer exe.deinit();

        var host = try zml.Slice.alloc(allocator, shape);
        defer host.free(allocator);
        switch (c.act_dtype) {
            .bf16 => for (host.items(zml.floats.BFloat16), 0..) |*dst, idx| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + idx / 64) % 23)) - 11)) / 32.0;
                dst.* = .fromF32(f);
            },
            .f16 => for (host.items(f16), 0..) |*dst, idx| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + idx / 64) % 23)) - 11)) / 32.0;
                dst.* = @floatCast(f);
            },
            .f32 => for (host.items(f32), 0..) |*dst, idx| {
                dst.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + idx / 64) % 23)) - 11)) / 32.0;
            },
            else => unreachable,
        }
        var buf_in = try zml.Buffer.fromSlice(io, platform, host);
        defer buf_in.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var out: zml.Bufferized(MoeOut) = undefined;
        runner.run(io, .{buf_in}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(MoeOut, &out);

        zml.testing.expectClose(io, out.expected, out.actual, .{
            .absolute_tolerance = if (c.scheme == .nvfp4 or c.scheme == .mxfp4) 0.0625 else 0.015625,
            .relative_tolerance = 0.02,
            .minimum_close_fraction = 1,
        }) catch |err| {
            std.debug.print("Extended MoE case {d} failed: {any}\n", .{ ci, c });
            return err;
        };
    }
}

fn runMoeCases(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, label: []const u8, cases: []const MoeCase) !void {
    for (cases, 0..) |c, ci| {
        const shape = Shape.init(.{ .t = c.tokens, .d = c.width }, c.act_dtype);
        const exe = try platform.compileFn(allocator, io, moeForward, .{ Tensor.fromShape(shape), c }, .{});
        defer exe.deinit();

        var host = try zml.Slice.alloc(allocator, shape);
        defer host.free(allocator);
        switch (c.act_dtype) {
            .bf16 => for (host.items(zml.floats.BFloat16), 0..) |*dst, idx| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + idx / 64) % 23)) - 11)) / 32.0;
                dst.* = .fromF32(f);
            },
            .f16 => for (host.items(f16), 0..) |*dst, idx| {
                const f: f32 = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + idx / 64) % 23)) - 11)) / 32.0;
                dst.* = @floatCast(f);
            },
            .f32 => for (host.items(f32), 0..) |*dst, idx| {
                dst.* = @as(f32, @floatFromInt(@as(i32, @intCast((idx * 13 + idx / 64) % 23)) - 11)) / 32.0;
            },
            else => unreachable,
        }
        var buf_in = try zml.Buffer.fromSlice(io, platform, host);
        defer buf_in.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var out: zml.Bufferized(MoeOut) = undefined;
        runner.run(io, .{buf_in}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(MoeOut, &out);

        zml.testing.expectClose(io, out.expected, out.actual, .{
            .absolute_tolerance = if (c.scheme == .nvfp4 or c.scheme == .mxfp4) 0.0625 else 0.015625,
            .relative_tolerance = 0.02,
            .minimum_close_fraction = 1,
        }) catch |err| {
            std.debug.print("{s} case {d} failed: {any}\n", .{ label, ci, c });
            return err;
        };
    }
}

test "Metal MoE BS=4/16/32 kROWS=2 grouped GEMV across formats, placements, and invalid routes" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const cases = [_]MoeCase{
        // BS=4 (R=32, E=64 -> Regime 2 kROWS=2, exercises count==1 and count>=2)
        .{ .scheme = null, .act_dtype = .bf16, .placement = .after_down, .tokens = 4, .topk = 8, .experts = 64, .width = 256, .intermediate = 128 },
        .{ .scheme = .fp8_block128, .placement = .before_down, .tokens = 4, .topk = 8, .experts = 64, .width = 256, .intermediate = 128 },
        .{ .scheme = .mxfp8, .placement = .after_down, .tokens = 4, .topk = 8, .experts = 64, .width = 256, .intermediate = 128 },
        .{ .scheme = .mxfp4, .placement = .before_down, .tokens = 4, .topk = 8, .experts = 64, .width = 256, .intermediate = 128 },
        .{ .scheme = .nvfp4, .activation = .geglu, .placement = .after_down, .tokens = 4, .topk = 8, .experts = 64, .width = 256, .intermediate = 128 },
        // BS=16 (R=128, E=64 -> avg_r=2, Regime 2 kROWS=2, exercises odd/even expert counts + invalid routes)
        .{ .scheme = .nvfp4, .placement = .before_down, .tokens = 16, .topk = 8, .experts = 64, .width = 256, .intermediate = 128, .invalid_routes = true },
        .{ .scheme = .fp8_block128, .placement = .after_down, .tokens = 16, .topk = 8, .experts = 64, .width = 256, .intermediate = 128, .invalid_routes = true },
        .{ .scheme = null, .act_dtype = .bf16, .placement = .before_down, .tokens = 16, .topk = 8, .experts = 64, .width = 160, .intermediate = 96 },
        // BS=32 (R=256, E=128 -> avg_r=2, Regime 2 kROWS=2, Gemma-4 non-512 K stride-256 FP4 path)
        .{ .scheme = .nvfp4, .activation = .geglu, .placement = .after_down, .tokens = 32, .topk = 8, .experts = 128, .width = 320, .intermediate = 160 },
        .{ .scheme = .mxfp8, .placement = .before_down, .tokens = 32, .topk = 8, .experts = 128, .width = 256, .intermediate = 128, .invalid_routes = true },
        .{ .scheme = .mxfp4, .placement = .after_down, .tokens = 32, .topk = 8, .experts = 128, .width = 320, .intermediate = 160 },
    };
    try runMoeCases(std.testing.allocator, std.testing.io, platform, "BS=4/16/32 kROWS=2", &cases);
}

test "Metal MoE packed BM=16 segment QMM across formats, placements, tail tiles, and invalid routes" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const cases = [_]MoeCase{
        // Multi-expert packed BM=16 with low avg_r (~2..4) across all formats, placements, global_scale, and invalid routes
        .{ .scheme = null, .act_dtype = .bf16, .placement = .after_down, .tokens = 16, .topk = 4, .experts = 32, .width = 160, .intermediate = 96, .packed_bm16 = true },
        .{ .scheme = null, .act_dtype = .f16, .placement = .before_down, .tokens = 19, .topk = 3, .experts = 24, .width = 160, .intermediate = 96, .packed_bm16 = true },
        .{ .scheme = null, .act_dtype = .f32, .placement = .after_down, .tokens = 11, .topk = 4, .experts = 16, .width = 160, .intermediate = 96, .packed_bm16 = true },
        .{ .scheme = .fp8_block128, .placement = .after_down, .tokens = 16, .topk = 8, .experts = 64, .width = 256, .intermediate = 128, .invalid_routes = true, .packed_bm16 = true },
        .{ .scheme = .fp8_per_channel, .placement = .before_down, .tokens = 17, .topk = 5, .experts = 32, .width = 160, .intermediate = 96, .packed_bm16 = true },
        .{ .scheme = .mxfp8, .placement = .before_down, .tokens = 16, .topk = 8, .experts = 64, .width = 256, .intermediate = 128, .invalid_routes = true, .packed_bm16 = true },
        .{ .scheme = .mxfp4, .placement = .after_down, .tokens = 19, .topk = 4, .experts = 32, .width = 192, .intermediate = 96, .packed_bm16 = true },
        .{ .scheme = .nvfp4, .activation = .geglu, .placement = .after_down, .tokens = 16, .topk = 8, .experts = 64, .width = 192, .intermediate = 80, .invalid_routes = true, .packed_bm16 = true },
        .{ .scheme = .nvfp4, .placement = .before_down, .tokens = 32, .topk = 8, .experts = 64, .width = 256, .intermediate = 128, .packed_bm16 = true },
    };
    try runMoeCases(std.testing.allocator, std.testing.io, platform, "Packed BM=16", &cases);
}

test "Metal MoE geglu_tanh large-magnitude gate (no fast-math tanh NaN)" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    // Cover Regime 1 (tokens=1, unsorted GEMV), Regime 2 (tokens=5, grouped GEMV),
    // and Regime 3 (tokens=35, NAX/Steel QMM) with |x| in [25, 50] so gate pre-activations
    // easily reach |g| >= 25 (0.044715 * g^3 > 500 -> fast-math tanh would overflow to NaN).
    const cases = [_]MoeCase{
        .{ .scheme = .nvfp4, .activation = .geglu_tanh, .tokens = 1, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
        .{ .scheme = .nvfp4, .activation = .geglu_tanh, .tokens = 5, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
        .{ .scheme = .nvfp4, .activation = .geglu_tanh, .tokens = 35, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
        .{ .scheme = null, .activation = .geglu_tanh, .tokens = 1, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
        .{ .scheme = null, .activation = .geglu_tanh, .tokens = 5, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
        .{ .scheme = null, .activation = .geglu_tanh, .tokens = 35, .topk = 4, .experts = 8, .width = 128, .intermediate = 128 },
    };

    for (cases, 0..) |c, ci| {
        const shape = Shape.init(.{ .t = c.tokens, .d = c.width }, c.act_dtype);
        const exe = try platform.compileFn(allocator, io, moeForward, .{ Tensor.fromShape(shape), c }, .{});
        defer exe.deinit();

        var host = try zml.Slice.alloc(allocator, shape);
        defer host.free(allocator);
        for (host.items(zml.floats.BFloat16), 0..) |*dst, idx| {
            const mag: f32 = 25.0 + @as(f32, @floatFromInt(idx % 26)); // [25.0, 50.0]
            const sign: f32 = if ((idx % 2) == 0) 1.0 else -1.0;
            dst.* = .fromF32(sign * mag);
        }
        var buf_in = try zml.Buffer.fromSlice(io, platform, host);
        defer buf_in.deinit();

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var out: zml.Bufferized(MoeOut) = undefined;
        runner.run(io, .{buf_in}, .{&out}, .{ .wait = true });
        defer zml.Buffer.deinitAll(MoeOut, &out);

        var actual_host = try out.actual.toSliceAlloc(allocator, io);
        defer actual_host.free(allocator);
        for (actual_host.items(zml.floats.BFloat16)) |v| {
            try std.testing.expect(!std.math.isNan(v.toF32()));
            try std.testing.expect(!std.math.isInf(v.toF32()));
        }

        var expected_host = try out.expected.toSliceAlloc(allocator, io);
        defer expected_host.free(allocator);
        var max_abs: f32 = 0.0;
        for (expected_host.items(zml.floats.BFloat16)) |v| {
            const fv: f32 = @abs(v.toF32());
            if (fv > max_abs) max_abs = fv;
        }
        try std.testing.expect(max_abs > 10.0);

        zml.testing.expectClose(io, out.expected, out.actual, .{
            .absolute_tolerance = @max(@as(f32, 1.0), max_abs * 0.02),
            .relative_tolerance = 0.03,
            .minimum_close_fraction = 1,
        }) catch |err| {
            std.debug.print("Large-magnitude geglu_tanh case {d} (max_abs={d:.1}) failed: {any}\n", .{ ci, max_abs, c });
            return err;
        };
    }
}

// ============================================================================
// 4. Realistic M5 Max MoE Microbenchmark (enable via ZML_MOE_BENCH=1)
// ============================================================================

const BenchSpec = struct {
    label: []const u8,
    scheme: ?zml.Quantization.Scheme,
    activation: Activation,
    experts: i64,
    topk: i64,
    width: i64,
    intermediate: i64,
    tokens: i64,
};

const bench_layers = 8;

fn benchForward(
    x: Tensor,
    ids: Tensor,
    weights: Tensor,
    gu_w: Tensor,
    gu_s: ?Tensor,
    dn_w: Tensor,
    dn_s: ?Tensor,
    spec: BenchSpec,
) Tensor {
    const gu_q: ?zml.Quantization = if (spec.scheme) |s| .{
        .scheme = s,
        .scales = gu_s.?,
        .global_scale = if (s == .nvfp4) .{ .value = Tensor.scalar(1, .f32).broad(.init(.{ .expert = spec.experts }, .f32)), .operation = .multiply } else null,
    } else null;
    const dn_q: ?zml.Quantization = if (spec.scheme) |s| .{
        .scheme = s,
        .scales = dn_s.?,
        .global_scale = if (s == .nvfp4) .{ .value = Tensor.scalar(1, .f32).broad(.init(.{ .expert = spec.experts }, .f32)), .operation = .multiply } else null,
    } else null;

    const gu: zml.nn.Linear = .{ .weight = gu_w, .tag = gu_w.shape().tag(2), .quantization = gu_q };
    const dn: zml.nn.Linear = .{ .weight = dn_w, .tag = dn_w.shape().tag(2), .quantization = dn_q };
    var cur = x;
    for (0..bench_layers) |_| {
        cur = moe_metal.fusedExperts(cur, .{
            .ids = ids,
            .weights = weights,
            .global_num_experts = @intCast(spec.experts),
            .local_num_experts = @intCast(spec.experts),
        }, gu, dn, .{
            .activation = spec.activation,
            .routing_weight_placement = .after_down,
            .quantize_input = false,
        });
    }
    return cur;
}

test "Metal MoE microbenchmark" {
    const platform = zml.testing.env();
    if (platform.target != .metal) return error.SkipZigTest;
    if (std.c.getenv("ZML_MOE_BENCH") == null) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;

    const specs = [_]BenchSpec{
        // Qwen3.6-35B-A3B-FP8 (E=256, k=8, D=2048, I=512, FP8 block-128, SwiGLU)
        .{ .label = "Qwen3.6 FP8   BS=1  decode  (M=1)  ", .scheme = .fp8_block128, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 1 },
        .{ .label = "Qwen3.6 FP8   BS=4  decode  (M=4)  ", .scheme = .fp8_block128, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 4 },
        .{ .label = "Qwen3.6 FP8   BS=16 decode  (M=16) ", .scheme = .fp8_block128, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 16 },
        .{ .label = "Qwen3.6 FP8   BS=1  prefill (M=144)", .scheme = .fp8_block128, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 144 },
        .{ .label = "Qwen3.6 FP8   BS=4  prefill (M=576)", .scheme = .fp8_block128, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 576 },
        // Qwen3.6 NVFP4 (E=256, k=8, D=2048, I=512, NVFP4, SwiGLU)
        .{ .label = "Qwen3.6 NVFP4 BS=4  decode  (M=4)  ", .scheme = .nvfp4, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 4 },
        .{ .label = "Qwen3.6 NVFP4 BS=16 decode  (M=16) ", .scheme = .nvfp4, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 16 },
        .{ .label = "Qwen3.6 NVFP4 BS=32 decode  (M=32) ", .scheme = .nvfp4, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 32 },
        .{ .label = "Qwen3.6 NVFP4 BS=1  prefill (M=128)", .scheme = .nvfp4, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 128 },
        .{ .label = "Qwen3.6 NVFP4 BS=4  prefill (M=512)", .scheme = .nvfp4, .activation = .{ .swiglu = .{} }, .experts = 256, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 512 },
        // gemma-4-26B-A4B-it-NVFP4 (E=128, k=8, D=2816, I=704, NVFP4, GeGLU)
        .{ .label = "Gemma4  NVFP4 BS=1  decode  (M=1)  ", .scheme = .nvfp4, .activation = .geglu, .experts = 128, .topk = 8, .width = 2816, .intermediate = 704, .tokens = 1 },
        .{ .label = "Gemma4  NVFP4 BS=4  decode  (M=4)  ", .scheme = .nvfp4, .activation = .geglu, .experts = 128, .topk = 8, .width = 2816, .intermediate = 704, .tokens = 4 },
        .{ .label = "Gemma4  NVFP4 BS=16 decode  (M=16) ", .scheme = .nvfp4, .activation = .geglu, .experts = 128, .topk = 8, .width = 2816, .intermediate = 704, .tokens = 16 },
        .{ .label = "Gemma4  NVFP4 BS=32 decode  (M=32) ", .scheme = .nvfp4, .activation = .geglu, .experts = 128, .topk = 8, .width = 2816, .intermediate = 704, .tokens = 32 },
        .{ .label = "Gemma4  NVFP4 BS=1  prefill (M=144)", .scheme = .nvfp4, .activation = .geglu, .experts = 128, .topk = 8, .width = 2816, .intermediate = 704, .tokens = 144 },
        .{ .label = "Gemma4  NVFP4 BS=4  prefill (M=576)", .scheme = .nvfp4, .activation = .geglu, .experts = 128, .topk = 8, .width = 2816, .intermediate = 704, .tokens = 576 },
        // BF16 (E=128, k=8, D=2048, I=512, SwiGLU)
        .{ .label = "BF16    E=128 BS=1  decode  (M=1)  ", .scheme = null, .activation = .{ .swiglu = .{} }, .experts = 128, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 1 },
        .{ .label = "BF16    E=128 BS=4  decode  (M=4)  ", .scheme = null, .activation = .{ .swiglu = .{} }, .experts = 128, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 4 },
        .{ .label = "BF16    E=128 BS=1  prefill (M=144)", .scheme = null, .activation = .{ .swiglu = .{} }, .experts = 128, .topk = 8, .width = 2048, .intermediate = 512, .tokens = 144 },
    };

    std.debug.print("\n=== ZML Metal MoE Microbenchmark (1 layer, median of 30 iters) ===\n", .{});
    for (specs) |spec| {
        const x_shape = Shape.init(.{ .t = spec.tokens, .d = spec.width }, .bf16);
        const ids_shape = Shape.init(.{ .t = spec.tokens, .topk = spec.topk }, .i32);
        const rw_shape = Shape.init(.{ .t = spec.tokens, .topk = spec.topk }, .bf16);

        const w_dtype: zml.DataType = if (spec.scheme) |s| switch (s) {
            .nvfp4, .mxfp4 => .f4e2m1,
            else => .f8e4m3fn,
        } else .bf16;
        const gu_w_shape = Shape.init(.{ .expert = spec.experts, .dout = 2 * spec.intermediate, .d = spec.width }, w_dtype);
        const dn_w_shape = Shape.init(.{ .expert = spec.experts, .d = spec.width, .dout = spec.intermediate }, w_dtype);

        const gu_s_shape: ?Shape = if (spec.scheme) |s| switch (s) {
            .fp8_block128 => Shape.init(.{ .expert = spec.experts, .dout = @divExact(2 * spec.intermediate, 128), .d = @divExact(spec.width, 128) }, .f32),
            .nvfp4 => Shape.init(.{ .expert = spec.experts, .dout = 2 * spec.intermediate, .d = @divExact(spec.width, 16) }, .f8e4m3fn),
            else => unreachable,
        } else null;
        const dn_s_shape: ?Shape = if (spec.scheme) |s| switch (s) {
            .fp8_block128 => Shape.init(.{ .expert = spec.experts, .d = @divExact(spec.width, 128), .dout = @divExact(spec.intermediate, 128) }, .f32),
            .nvfp4 => Shape.init(.{ .expert = spec.experts, .d = spec.width, .dout = @divExact(spec.intermediate, 16) }, .f8e4m3fn),
            else => unreachable,
        } else null;

        const exe = try platform.compileFn(allocator, io, benchForward, .{
            Tensor.fromShape(x_shape),
            Tensor.fromShape(ids_shape),
            Tensor.fromShape(rw_shape),
            Tensor.fromShape(gu_w_shape),
            if (gu_s_shape) |s| Tensor.fromShape(s) else null,
            Tensor.fromShape(dn_w_shape),
            if (dn_s_shape) |s| Tensor.fromShape(s) else null,
            spec,
        }, .{});
        defer exe.deinit();

        // Populate realistic router IDs (BS=4 decode with ~30% expert overlap, prefill Zipf-ish distribution).
        var h_x = try zml.Slice.alloc(allocator, x_shape);
        defer h_x.free(allocator);
        @memset(h_x.data(), 0x3c); // ~0.5 bf16

        var h_ids = try zml.Slice.alloc(allocator, ids_shape);
        defer h_ids.free(allocator);
        const ids_items = h_ids.items(i32);
        var prng = std.Random.DefaultPrng.init(42);
        const rng = prng.random();
        for (0..@intCast(spec.tokens)) |t| {
            // Simulate realistic topk distinct experts per token (with mild locality across tokens).
            const base: usize = @intCast((t * 5) % @as(usize, @intCast(spec.experts)));
            for (0..@intCast(spec.topk)) |k| {
                const e: usize = if (k < 2) (base + k) % @as(usize, @intCast(spec.experts)) else rng.intRangeLessThan(usize, 0, @intCast(spec.experts));
                ids_items[t * @as(usize, @intCast(spec.topk)) + k] = @intCast(e);
            }
        }

        var h_rw = try zml.Slice.alloc(allocator, rw_shape);
        defer h_rw.free(allocator);
        for (h_rw.items(zml.floats.BFloat16)) |*v| v.* = .fromF32(1.0 / @as(f32, @floatFromInt(spec.topk)));

        var h_gu_w = try zml.Slice.alloc(allocator, gu_w_shape);
        defer h_gu_w.free(allocator);
        @memset(h_gu_w.data(), 0x22);
        var h_dn_w = try zml.Slice.alloc(allocator, dn_w_shape);
        defer h_dn_w.free(allocator);
        @memset(h_dn_w.data(), 0x22);

        var b_x = try zml.Buffer.fromSlice(io, platform, h_x);
        defer b_x.deinit();
        var b_ids = try zml.Buffer.fromSlice(io, platform, h_ids);
        defer b_ids.deinit();
        var b_rw = try zml.Buffer.fromSlice(io, platform, h_rw);
        defer b_rw.deinit();
        var b_gu_w = try zml.Buffer.fromSlice(io, platform, h_gu_w);
        defer b_gu_w.deinit();
        var b_dn_w = try zml.Buffer.fromSlice(io, platform, h_dn_w);
        defer b_dn_w.deinit();

        var b_gu_s: ?zml.Buffer = null;
        defer if (b_gu_s) |*b| b.deinit();
        var b_dn_s: ?zml.Buffer = null;
        defer if (b_dn_s) |*b| b.deinit();
        if (gu_s_shape) |s| {
            var hs = try zml.Slice.alloc(allocator, s);
            defer hs.free(allocator);
            @memset(hs.data(), 0x38);
            b_gu_s = try zml.Buffer.fromSlice(io, platform, hs);
        }
        if (dn_s_shape) |s| {
            var hs = try zml.Slice.alloc(allocator, s);
            defer hs.free(allocator);
            @memset(hs.data(), 0x38);
            b_dn_s = try zml.Buffer.fromSlice(io, platform, hs);
        }

        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);

        // Warmup 5 iterations
        for (0..5) |_| {
            var out: zml.Buffer = undefined;
            runner.run(io, .{ b_x, b_ids, b_rw, b_gu_w, b_gu_s, b_dn_w, b_dn_s }, .{&out}, .{ .wait = true });
            out.deinit();
        }

        const iters = 30;
        var times: [iters]f64 = undefined;
        for (0..iters) |it| {
            const t0: std.Io.Timestamp = .now(io, .awake);
            var out: zml.Buffer = undefined;
            runner.run(io, .{ b_x, b_ids, b_rw, b_gu_w, b_gu_s, b_dn_w, b_dn_s }, .{&out}, .{ .wait = true });
            times[it] = elapsedUs(t0, io);
            out.deinit();
        }
        std.mem.sort(f64, &times, {}, std.sort.asc(f64));
        const med_us = times[iters / 2] / @as(f64, @floatFromInt(bench_layers));
        const flops: f64 = 2.0 * @as(f64, @floatFromInt(spec.tokens * spec.topk)) *
            (@as(f64, @floatFromInt(spec.width * 2 * spec.intermediate)) + @as(f64, @floatFromInt(spec.intermediate * spec.width)));
        const tflops = (flops / (med_us * 1e-6)) / 1e12;
        std.debug.print("  {s} | per-layer = {d:7.1} us ({d:5.2} ms/40L) | {d:5.2} TFLOPS\n", .{
            spec.label,
            med_us,
            med_us * 40.0 / 1000.0,
            tflops,
        });
    }
}

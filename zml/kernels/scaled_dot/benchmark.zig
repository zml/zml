const std = @import("std");

const zml = @import("zml");
const scaled_dot = @import("zml/kernels/scaled_dot");
const DataType = zml.DataType;
const Shape = zml.Shape;
const Tensor = zml.Tensor;

const BenchImpl = enum {
    auto,
    tpu_matmul_m1,
    tpu_matmul_m2,
    dual_mxu,
    decode_full_k,
    w8a16,
    per_channel,
    bf16_dot,
    four_way,
    all,
};

const BenchSuite = enum {
    full,
    standard,
    quick,
};

const W8A16ImplArg = enum {
    auto,
    tpu_matmul,
    dual_mxu,
};

const Args = struct {
    impl: BenchImpl = .auto,
    suite: BenchSuite = .full,
    bk: i64 = 256,
    out_dtype: DataType = .bf16,
    shape: ?[]const u8 = null,
    m_filter: ?i64 = null,
    bm_override: ?i64 = null,
    bn_override: ?i64 = null,
    in_blk_override: ?i64 = null,
    w8a16_impl: W8A16ImplArg = .auto,
    split_rhs_dma: ?i64 = null,
    warmup: usize = 5,
    samples: usize = 31,
    xplane: bool = true,
    profile_dir: ?[]const u8 = null,
    output_json: ?[]const u8 = null,
};

const ShapeSpec = struct {
    name: []const u8,
    n: i64,
    k: i64,
};

const ShapeTriple = struct {
    m: i64,
    n: i64,
    k: i64,
};

const dsv41_shapes = [_]ShapeSpec{
    .{ .name = "7168x2048", .n = 7168, .k = 2048 },
    .{ .name = "2048x7168", .n = 2048, .k = 7168 },
    .{ .name = "4096x7168", .n = 4096, .k = 7168 },
    .{ .name = "7168x4096", .n = 7168, .k = 4096 },
    .{ .name = "18432x7168", .n = 18432, .k = 7168 },
    .{ .name = "7168x9216", .n = 7168, .k = 9216 },
    .{ .name = "2112x7168", .n = 2112, .k = 7168 },
    .{ .name = "512x7168", .n = 512, .k = 7168 },
    .{ .name = "8192x8192", .n = 8192, .k = 8192 },
};

const all_ms = [_]i64{ 1, 6, 16, 48, 64, 288, 512, 1024, 2048, 4096, 8192 };

// Exact 31 (M, N, K) shapes from zml/nn/scaled_dot_e2e/vllm_baseline_results.json.
const standard_shapes = [_]ShapeTriple{
    .{ .m = 16, .n = 7168, .k = 2048 },
    .{ .m = 16, .n = 2048, .k = 7168 },
    .{ .m = 16, .n = 4096, .k = 7168 },
    .{ .m = 16, .n = 7168, .k = 4096 },
    .{ .m = 16, .n = 18432, .k = 7168 },
    .{ .m = 16, .n = 7168, .k = 9216 },
    .{ .m = 16, .n = 2112, .k = 7168 },
    .{ .m = 16, .n = 512, .k = 7168 },
    .{ .m = 16, .n = 8192, .k = 8192 },
    .{ .m = 2048, .n = 7168, .k = 2048 },
    .{ .m = 2048, .n = 2048, .k = 7168 },
    .{ .m = 2048, .n = 4096, .k = 7168 },
    .{ .m = 2048, .n = 7168, .k = 4096 },
    .{ .m = 2048, .n = 18432, .k = 7168 },
    .{ .m = 2048, .n = 7168, .k = 9216 },
    .{ .m = 2048, .n = 2112, .k = 7168 },
    .{ .m = 2048, .n = 512, .k = 7168 },
    .{ .m = 2048, .n = 8192, .k = 8192 },
    .{ .m = 1, .n = 7168, .k = 2048 },
    .{ .m = 6, .n = 7168, .k = 2048 },
    .{ .m = 48, .n = 7168, .k = 2048 },
    .{ .m = 64, .n = 7168, .k = 2048 },
    .{ .m = 288, .n = 7168, .k = 2048 },
    .{ .m = 512, .n = 7168, .k = 4096 },
    .{ .m = 1024, .n = 7168, .k = 4096 },
    .{ .m = 4096, .n = 7168, .k = 4096 },
    .{ .m = 8192, .n = 7168, .k = 4096 },
    .{ .m = 1, .n = 2112, .k = 7168 },
    .{ .m = 64, .n = 18432, .k = 7168 },
    .{ .m = 288, .n = 7168, .k = 9216 },
    .{ .m = 8192, .n = 8192, .k = 8192 },
};

const quick_shapes = [_]ShapeTriple{
    .{ .m = 1, .n = 7168, .k = 2048 },
    .{ .m = 16, .n = 2112, .k = 7168 },
    .{ .m = 64, .n = 18432, .k = 7168 },
    .{ .m = 288, .n = 7168, .k = 9216 },
    .{ .m = 512, .n = 7168, .k = 4096 },
    .{ .m = 2048, .n = 8192, .k = 8192 },
    .{ .m = 8192, .n = 7168, .k = 4096 },
};

fn inSuite(suite: BenchSuite, m: i64, n: i64, k: i64) bool {
    return switch (suite) {
        .full => true,
        .standard => blk: {
            for (standard_shapes) |s| {
                if (s.m == m and s.n == n and s.k == k) break :blk true;
            }
            break :blk false;
        },
        .quick => blk: {
            for (quick_shapes) |s| {
                if (s.m == m and s.n == n and s.k == k) break :blk true;
            }
            break :blk false;
        },
    };
}

const JsonRow = struct {
    m: i64,
    n: i64,
    k: i64,
    mode: []const u8,
    device_us: ?f64,
    kernel_us: ?f64,
    wall_us: f64,
    median_us: f64,
    p10_us: f64,
    p90_us: f64,
    tflops: f64,
    hbm_gb_s: f64,
};

pub fn main(init: std.process.Init) !void {
    const args = try parseArgs(init);
    const platform = try zml.Platform.auto(init.gpa, init.io, .{});
    defer platform.deinit(init.gpa, init.io);
    if (platform.target != .tpu) return error.TpuRequired;

    const mesh = try platform.registerMesh("tp", .mesh(.{ .model = .high_bandwidth }));
    std.debug.print("SCALED_DOT_BENCHMARK suite={s} bk={d} out_dtype={s} impl={s} xplane={} warmup={d} samples={d}\n{f}\n", .{
        @tagName(args.suite), args.bk, @tagName(args.out_dtype), @tagName(args.impl), args.xplane, args.warmup, args.samples, platform.fmtVerbose(),
    });

    var json_rows: std.ArrayList(JsonRow) = .empty;
    defer json_rows.deinit(init.gpa);
    var case_idx: usize = 0;

    if (args.impl == .four_way) {
        const FourWayCase = struct { impl: BenchImpl, bk: i64, mode_name: []const u8 };
        const four_way_cases = [_]FourWayCase{
            .{ .impl = .w8a16, .bk = 32, .mode_name = "w8a16_block32" },
            .{ .impl = .auto, .bk = 256, .mode_name = "blockwise_256" },
            .{ .impl = .auto, .bk = 512, .mode_name = "blockwise_512" },
            .{ .impl = .per_channel, .bk = 0, .mode_name = "per_channel" },
        };
        for (dsv41_shapes) |sp| {
            if (args.shape) |want| {
                if (!std.mem.eql(u8, want, sp.name)) continue;
            }
            for (all_ms) |m| {
                if (args.m_filter) |want_m| {
                    if (want_m != m) continue;
                }
                if (!inSuite(args.suite, m, sp.n, sp.k)) continue;
                for (four_way_cases) |fw| {
                    var case_args = args;
                    case_args.bk = if (fw.bk > 0) fw.bk else sp.k;
                    const row = try runCase(init.gpa, init.io, platform, mesh, sp, m, fw.impl, fw.mode_name, case_args, case_idx);
                    case_idx += 1;
                    try json_rows.append(init.gpa, row);
                }
            }
        }
    } else {
        const single_impls = [_]BenchImpl{args.impl};
        const all_impls = [_]BenchImpl{ .decode_full_k, .tpu_matmul_m1, .tpu_matmul_m2, .dual_mxu, .w8a16, .per_channel, .bf16_dot };
        const impls: []const BenchImpl = if (args.impl == .all) &all_impls else &single_impls;

        for (dsv41_shapes) |sp| {
            if (args.shape) |want| {
                if (!std.mem.eql(u8, want, sp.name)) continue;
            }
            for (all_ms) |m| {
                if (args.m_filter) |want_m| {
                    if (want_m != m) continue;
                }
                if (!inSuite(args.suite, m, sp.n, sp.k)) continue;
                for (impls) |impl| {
                    if (impl == .decode_full_k and m > 288) continue;
                    const mode_name: []const u8 = switch (impl) {
                        .w8a16 => "w8a16_block32",
                        .per_channel => "per_channel",
                        else => if (args.bk == 512) "blockwise_512" else if (args.bk == 256) "blockwise_256" else @tagName(impl),
                    };
                    const row = try runCase(init.gpa, init.io, platform, mesh, sp, m, impl, mode_name, args, case_idx);
                    case_idx += 1;
                    try json_rows.append(init.gpa, row);
                }
            }
        }
    }

    if (args.output_json) |json_path| {
        try writeJsonResults(init.gpa, init.io, json_path, json_rows.items);
    }
}

fn writeJsonResults(a: std.mem.Allocator, io: std.Io, path: []const u8, rows: []const JsonRow) !void {
    var aw: std.Io.Writer.Allocating = .init(a);
    defer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\n  \"results\": [\n");
    for (rows, 0..) |r, idx| {
        if (idx > 0) try w.writeAll(",\n");
        var dev_buf: [32]u8 = undefined;
        const dev_str = if (r.device_us) |d| try std.fmt.bufPrint(&dev_buf, "{d:.3}", .{d}) else "null";
        var kern_buf: [32]u8 = undefined;
        const kern_str = if (r.kernel_us) |ku| try std.fmt.bufPrint(&kern_buf, "{d:.3}", .{ku}) else "null";
        try w.print(
            "    {{\"m\": {d}, \"n\": {d}, \"k\": {d}, \"mode\": \"{s}\", \"device_us\": {s}, \"kernel_us\": {s}, \"wall_us\": {d:.3}, \"median_us\": {d:.3}, \"p10_us\": {d:.3}, \"p90_us\": {d:.3}, \"tflops\": {d:.3}, \"hbm_gb_s\": {d:.2}}}",
            .{ r.m, r.n, r.k, r.mode, dev_str, kern_str, r.wall_us, r.median_us, r.p10_us, r.p90_us, r.tflops, r.hbm_gb_s },
        );
    }
    try w.writeAll("\n  ]\n}\n");
    var file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, aw.written());
}

fn parseArgs(init: std.process.Init) !Args {
    var result: Args = .{};
    var it = init.minimal.args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.startsWith(u8, arg, "--impl=")) {
            const val = arg["--impl=".len..];
            result.impl = std.meta.stringToEnum(BenchImpl, val) orelse return error.InvalidImpl;
        } else if (std.mem.startsWith(u8, arg, "--suite=")) {
            const val = arg["--suite=".len..];
            result.suite = std.meta.stringToEnum(BenchSuite, val) orelse return error.InvalidSuite;
        } else if (std.mem.startsWith(u8, arg, "--bk=")) {
            result.bk = try std.fmt.parseInt(i64, arg["--bk=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--out_dtype=")) {
            result.out_dtype = std.meta.stringToEnum(DataType, arg["--out_dtype=".len..]) orelse return error.InvalidDType;
        } else if (std.mem.startsWith(u8, arg, "--shape=")) {
            result.shape = arg["--shape=".len..];
        } else if (std.mem.startsWith(u8, arg, "--m=")) {
            result.m_filter = try std.fmt.parseInt(i64, arg["--m=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--bm=")) {
            result.bm_override = try std.fmt.parseInt(i64, arg["--bm=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--bn=")) {
            result.bn_override = try std.fmt.parseInt(i64, arg["--bn=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--in_blk=")) {
            result.in_blk_override = try std.fmt.parseInt(i64, arg["--in_blk=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--w8a16_impl=")) {
            const val = arg["--w8a16_impl=".len..];
            result.w8a16_impl = std.meta.stringToEnum(W8A16ImplArg, val) orelse return error.InvalidW8A16Impl;
        } else if (std.mem.startsWith(u8, arg, "--split_rhs_dma=")) {
            const v = try std.fmt.parseInt(i64, arg["--split_rhs_dma=".len..], 10);
            if (v != 1 and v != 2) return error.InvalidSplitRhsDma;
            result.split_rhs_dma = v;
        } else if (std.mem.startsWith(u8, arg, "--warmup=")) {
            result.warmup = try std.fmt.parseInt(usize, arg["--warmup=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--samples=")) {
            result.samples = try std.fmt.parseInt(usize, arg["--samples=".len..], 10);
        } else if (std.mem.eql(u8, arg, "--xplane")) {
            result.xplane = true;
        } else if (std.mem.eql(u8, arg, "--no-xplane")) {
            result.xplane = false;
        } else if (std.mem.startsWith(u8, arg, "--profile-dir=")) {
            result.profile_dir = arg["--profile-dir=".len..];
        } else if (std.mem.startsWith(u8, arg, "--output-json=")) {
            result.output_json = arg["--output-json=".len..];
        } else if (std.mem.eql(u8, arg, "--help")) {
            std.debug.print("scaled_dot benchmark [--impl=auto|tpu_matmul_m1|tpu_matmul_m2|dual_mxu|decode_full_k|w8a16|per_channel|bf16_dot|four_way|all] [--suite=full|standard|quick] [--bk=256|512] [--out_dtype=bf16|f32] [--shape=NxK] [--m=M] [--bm=BM] [--bn=BN] [--in_blk=K] [--w8a16_impl=auto|tpu_matmul|dual_mxu] [--split_rhs_dma=1|2] [--xplane|--no-xplane] [--warmup=5] [--samples=31] [--profile-dir=PATH] [--output-json=PATH]\n", .{});
            std.process.exit(0);
        } else return error.UnknownArgument;
    }
    return result;
}

const BenchCfg = struct {
    m: i64,
    n: i64,
    k: i64,
    bk: i64,
    out_dtype: DataType,
    impl: BenchImpl,
    bm_override: ?i64 = null,
    bn_override: ?i64 = null,
    in_blk_override: ?i64 = null,
    w8a16_impl: W8A16ImplArg = .auto,
    split_rhs_dma: ?i64 = null,
};

fn forward(lhs: Tensor, rhs: Tensor, rhs_scale: Tensor, cfg: BenchCfg) Tensor {
    if (cfg.impl == .bf16_dot) {
        return lhs.dotGeneralWithDType(rhs.convert(.bf16), &.{1}, &.{1}, &.{}, &.{}, .f32).convert(cfg.out_dtype);
    }
    if (cfg.impl == .per_channel) {
        const abs_max = lhs.convert(.f32).abs().max(1);
        const raw_s = abs_max.scale(1.0 / 448.0);
        const usable = raw_s.cmp(.GT, .scalar(1e-30, .f32));
        const safe_s = usable.select(raw_s, .scalar(1.0, .f32));
        const lhs_scale = usable.select(raw_s, .scalar(0.0, .f32));
        const lhs_q = lhs.convert(.f32).div(safe_s.broad(lhs.shape().withDtype(.f32))).clamp(.scalar(-448.0, .f32), .scalar(448.0, .f32)).convert(.f8e4m3fn);
        const raw_dot = lhs_q.dotGeneralWithDType(rhs, &.{1}, &.{1}, &.{}, &.{}, .f32);
        return raw_dot.mul(lhs_scale.broad(raw_dot.shape())).mul(rhs_scale.broad(raw_dot.shape())).convert(cfg.out_dtype);
    }
    if (cfg.impl == .w8a16) {
        const w8a16_impl_mode: scaled_dot.ImplMode = switch (cfg.w8a16_impl) {
            .auto => .auto,
            .tpu_matmul => .tpu_matmul,
            .dual_mxu => .dual_mxu,
        };
        const base_plan = scaled_dot.mosaic_tpu.selectW8A16Plan(1, cfg.m, cfg.n, cfg.k, 32, 32, .bf16, .i8, .f32, zml.kernel.mosaic_tpu.from(cfg.out_dtype), .online, 0, w8a16_impl_mode, null, scaled_dot.decode_pad_m_to_32);
        const has_ov = cfg.bm_override != null or cfg.bn_override != null or cfg.in_blk_override != null or cfg.split_rhs_dma != null;
        const tile_ov: ?scaled_dot.TileConfig = if (has_ov) .{
            .bm = cfg.bm_override orelse base_plan.bm,
            .bn = cfg.bn_override orelse base_plan.bn,
            .in_block_size = cfg.in_blk_override orelse base_plan.in_block_size,
            .n_lane_mult = if ((cfg.bn_override orelse base_plan.bn) >= 512) 2 else 1,
            .depth = base_plan.depth,
            .split_rhs_dma = cfg.split_rhs_dma orelse base_plan.split_rhs_dma,
            .regime = base_plan.regime,
            .kernel_impl = switch (cfg.w8a16_impl) {
                .auto => base_plan.impl,
                .tpu_matmul => .tpu_matmul,
                .dual_mxu => .dual_mxu,
            },
        } else null;
        return scaled_dot.w8a16ScaledDot(lhs, rhs, null, rhs_scale, .{
            .block_n = 32,
            .block_k = 32,
            .out_dtype = cfg.out_dtype,
            .impl = w8a16_impl_mode,
            .tile_override = tile_ov,
        });
    }
    const base_plan = scaled_dot.mosaic_tpu.selectPlan(1, cfg.m, cfg.n, cfg.k, cfg.bk, .bf16, zml.kernel.mosaic_tpu.from(cfg.out_dtype), .online, .auto, null, scaled_dot.decode_pad_m_to_32);
    const kernel_impl: scaled_dot.ImplMode = switch (cfg.impl) {
        .auto => .auto,
        .tpu_matmul_m1, .tpu_matmul_m2 => .tpu_matmul,
        .dual_mxu => .dual_mxu,
        .decode_full_k => .decode_full_k,
        .w8a16, .per_channel, .bf16_dot, .four_way, .all => unreachable,
    };
    const bm_ov = cfg.bm_override orelse if (cfg.m <= 288) @min(scaled_dot.mosaic_tpu.alignUp(cfg.m, 32), 288) else base_plan.bm;
    const bn_ov = cfg.bn_override orelse base_plan.bn;
    const in_blk_ov = cfg.in_blk_override orelse if (cfg.m <= 288) @min(cfg.k, 2048) else base_plan.in_block_size;
    const tile_ov: ?scaled_dot.TileConfig = switch (cfg.impl) {
        .tpu_matmul_m1 => .{
            .bm = bm_ov,
            .bn = bn_ov,
            .in_block_size = in_blk_ov,
            .n_lane_mult = 1,
        },
        .tpu_matmul_m2 => .{
            .bm = bm_ov,
            .bn = @max(bn_ov, 512),
            .in_block_size = in_blk_ov,
            .n_lane_mult = 2,
        },
        .dual_mxu => if (cfg.bm_override != null or cfg.bn_override != null or cfg.in_blk_override != null) .{
            .bm = bm_ov,
            .bn = @max(bn_ov, 512),
            .in_block_size = in_blk_ov,
            .n_lane_mult = 2,
        } else null,
        .auto => if (cfg.bm_override != null or cfg.bn_override != null or cfg.in_blk_override != null) .{
            .bm = bm_ov,
            .bn = bn_ov,
            .in_block_size = in_blk_ov,
            .n_lane_mult = if (bn_ov >= 512) 2 else 1,
        } else null,
        else => null,
    };
    return scaled_dot.blockwiseScaledDot(lhs, rhs, null, rhs_scale, .{
        .block_k = cfg.bk,
        .out_dtype = cfg.out_dtype,
        .rhs_scale_layout = .k1n_blocks,
        .impl = kernel_impl,
        .tile_override = tile_ov,
    });
}

fn divCeil(a: i64, b: i64) i64 {
    return @divFloor(a + b - 1, b);
}

fn runCase(
    a: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    mesh: *const zml.Mesh,
    sp: ShapeSpec,
    m: i64,
    impl: BenchImpl,
    mode_name: []const u8,
    args: Args,
    case_idx: usize,
) !JsonRow {
    const effective_bk: i64 = if (impl == .w8a16) 32 else args.bk;
    const k_blocks = divCeil(sp.k, effective_bk);
    const lhs_shape = Shape.init(.{ m, sp.k }, .bf16);
    const rhs_shape = Shape.init(.{ sp.n, sp.k }, .f8e4m3fn);
    const rs_shape: Shape = switch (impl) {
        .w8a16 => Shape.init(.{ divCeil(sp.n, 32), k_blocks }, .f8e8m0),
        .per_channel => Shape.init(.{ 1, sp.n }, .f32),
        else => Shape.init(.{ k_blocks, 1, sp.n }, .f32),
    };

    const cfg: BenchCfg = .{
        .m = m,
        .n = sp.n,
        .k = sp.k,
        .bk = effective_bk,
        .out_dtype = args.out_dtype,
        .impl = impl,
        .bm_override = args.bm_override,
        .bn_override = args.bn_override,
        .in_blk_override = args.in_blk_override,
        .w8a16_impl = args.w8a16_impl,
        .split_rhs_dma = args.split_rhs_dma,
    };

    const compile_start: std.Io.Timestamp = .now(io, .awake);
    const exe = try platform.compileFn(a, io, forward, .{
        Tensor.fromShape(lhs_shape),
        Tensor.fromShape(rhs_shape),
        Tensor.fromShape(rs_shape),
        cfg,
    }, .{
        .program_name = "scaled_dot_bench",
        .meshes = &.{mesh},
    });
    defer exe.deinit();
    const compile_ms = elapsedUs(compile_start, io) / 1000.0;

    var runner = try exe.runner(a);
    defer runner.deinit(a);

    const lhs_sl = try zml.Slice.alloc(a, lhs_shape);
    defer lhs_sl.free(a);
    @memset(lhs_sl.data(), 0x3f);
    const rhs_sl = try zml.Slice.alloc(a, rhs_shape);
    defer rhs_sl.free(a);
    @memset(rhs_sl.data(), 0x38);
    const rs_sl = try zml.Slice.alloc(a, rs_shape);
    defer rs_sl.free(a);
    if (impl == .w8a16) {
        @memset(rs_sl.data(), 126); // 0.5 in E8M0
    } else {
        for (rs_sl.items(f32)) |*v| v.* = 0.5;
    }

    var lhs_buf = try zml.Buffer.fromSlice(io, platform, lhs_sl);
    defer lhs_buf.deinit();
    var rhs_buf = try zml.Buffer.fromSlice(io, platform, rhs_sl);
    defer rhs_buf.deinit();
    var rs_buf = try zml.Buffer.fromSlice(io, platform, rs_sl);
    defer rs_buf.deinit();

    var out_buf: zml.Buffer = undefined;
    for (0..args.warmup) |_| {
        runner.run(io, .{ lhs_buf, rhs_buf, rs_buf }, .{&out_buf}, .{ .wait = true });
        out_buf.deinit();
    }

    var owned_tmp_dir: ?[]const u8 = null;
    defer if (owned_tmp_dir) |tmp_dir| {
        std.Io.Dir.cwd().deleteTree(io, tmp_dir) catch {};
        a.free(tmp_dir);
    };
    const effective_profile_dir: ?[]const u8 = if (args.xplane) blk: {
        if (args.profile_dir) |p| break :blk p;
        const tmp_dir = try std.fmt.allocPrint(a, "/tmp/zml_sd_xplane_{d}_{d}", .{ std.c.getpid(), case_idx });
        errdefer a.free(tmp_dir);
        try std.Io.Dir.cwd().createDirPath(io, tmp_dir);
        owned_tmp_dir = tmp_dir;
        break :blk tmp_dir;
    } else args.profile_dir;

    const session = try std.fmt.allocPrint(a, "sd-{s}-m{d}-{s}-{d}", .{ sp.name, m, mode_name, case_idx });
    defer a.free(session);
    var profiler = if (effective_profile_dir) |path| try platform.profiler(a, io, .{
        .repository_path = path,
        .session_id = session,
        .host_tracer_level = 0,
        .device_tracer_level = 1,
        .python_tracer_level = 0,
        .raise_error_on_start_failure = true,
    }) else null;
    defer if (profiler) |*p| p.deinit();
    if (profiler) |*p| try p.start();

    const times = try a.alloc(f64, args.samples);
    defer a.free(times);
    for (times) |*t| {
        const start: std.Io.Timestamp = .now(io, .awake);
        runner.run(io, .{ lhs_buf, rhs_buf, rs_buf }, .{&out_buf}, .{ .wait = true });
        t.* = elapsedUs(start, io);
        out_buf.deinit();
    }
    var device_us: ?f64 = null;
    var kernel_us: ?f64 = null;
    if (profiler) |*p| {
        if (try p.stop()) |prof_res| {
            const parsed = try parseXPlaneDeviceUs(a, io, prof_res.perfetto_path);
            device_us = parsed.device_us;
            kernel_us = parsed.kernel_us;
        }
    }

    std.mem.sort(f64, times, {}, std.sort.asc(f64));
    const median = times[times.len / 2];
    const p10 = times[times.len / 10];
    const p90 = times[(times.len - 1) * 9 / 10];
    const effective_us = device_us orelse median;

    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(sp.n)) * @as(f64, @floatFromInt(sp.k));
    const tflops = flops / (effective_us * 1e6);

    const out_bytes: f64 = if (args.out_dtype == .f32) 4.0 else 2.0;
    const scale_bytes: f64 = switch (impl) {
        .w8a16 => @as(f64, @floatFromInt(divCeil(sp.n, 32) * k_blocks)) * 1.0,
        .per_channel => @as(f64, @floatFromInt(sp.n)) * 4.0,
        .bf16_dot => @as(f64, @floatFromInt(sp.n * sp.k)) * 1.0,
        else => @as(f64, @floatFromInt(sp.n * k_blocks)) * 4.0,
    };
    const hbm_bytes: f64 =
        @as(f64, @floatFromInt(m * sp.k)) * 2.0 +
        @as(f64, @floatFromInt(sp.n * sp.k)) * 1.0 +
        scale_bytes +
        @as(f64, @floatFromInt(m * sp.n)) * out_bytes;
    const hbm_gb_s = hbm_bytes / (effective_us * 1e3);

    var dev_buf: [32]u8 = undefined;
    const dev_str = if (device_us) |d| try std.fmt.bufPrint(&dev_buf, "{d:.2}", .{d}) else "n/a";
    var kern_buf: [32]u8 = undefined;
    const kern_str = if (kernel_us) |ku| try std.fmt.bufPrint(&kern_buf, "{d:.2}", .{ku}) else "n/a";
    std.debug.print("BENCH shape={s} m={d} bk={d} impl={s} mode={s} out={s} compile_ms={d:.1} device_us={s} kernel_us={s} wall_us={d:.2} p10_us={d:.2} p90_us={d:.2} tflops={d:.2} hbm_gb_s={d:.1}\n", .{
        sp.name, m, effective_bk, @tagName(impl), mode_name, @tagName(args.out_dtype), compile_ms, dev_str, kern_str, median, p10, p90, tflops, hbm_gb_s,
    });

    return .{
        .m = m,
        .n = sp.n,
        .k = sp.k,
        .mode = mode_name,
        .device_us = device_us,
        .kernel_us = kernel_us,
        .wall_us = median,
        .median_us = median,
        .p10_us = p10,
        .p90_us = p90,
        .tflops = tflops,
        .hbm_gb_s = hbm_gb_s,
    };
}

const XPlaneTimings = struct {
    device_us: ?f64,
    kernel_us: ?f64,
};

const TraceSpan = struct {
    ts: f64,
    dur: f64,
};

const TraceOp = struct {
    ts: f64,
    dur: f64,
    is_custom_call: bool,
};

fn tokenSlice(tok: std.json.Token) ?[]const u8 {
    return switch (tok) {
        .string, .allocated_string, .number, .allocated_number => |s| s,
        else => null,
    };
}

fn readJsonString(jr: *std.json.Reader, ea: std.mem.Allocator) ![]const u8 {
    const nt = try jr.peekNextTokenType();
    if (nt != .string) {
        try jr.skipValue();
        return "";
    }
    const tok = try jr.nextAlloc(ea, .alloc_always);
    return tokenSlice(tok) orelse "";
}

fn readJsonI64(jr: *std.json.Reader, ea: std.mem.Allocator) !?i64 {
    const nt = try jr.peekNextTokenType();
    if (nt != .number and nt != .string) {
        try jr.skipValue();
        return null;
    }
    const tok = try jr.nextAlloc(ea, .alloc_always);
    const s = tokenSlice(tok) orelse return null;
    return std.fmt.parseInt(i64, s, 10) catch null;
}

fn readJsonF64(jr: *std.json.Reader, ea: std.mem.Allocator) !?f64 {
    const nt = try jr.peekNextTokenType();
    if (nt != .number and nt != .string) {
        try jr.skipValue();
        return null;
    }
    const tok = try jr.nextAlloc(ea, .alloc_always);
    const s = tokenSlice(tok) orelse return null;
    return std.fmt.parseFloat(f64, s) catch null;
}

fn parseXPlaneDeviceUs(a: std.mem.Allocator, io: std.Io, perfetto_path: []const u8) !XPlaneTimings {
    var file = try std.Io.Dir.cwd().openFile(io, perfetto_path, .{});
    defer file.close(io);

    var io_buf: [64 * 1024]u8 = undefined;
    var fr = file.reader(io, &io_buf);
    var jr: std.json.Reader = .init(a, &fr.interface);
    defer jr.deinit();

    var event_arena: std.heap.ArenaAllocator = .init(a);
    defer event_arena.deinit();

    var tpu0_pid: ?i64 = null;
    var xla_modules_tid: ?i64 = null;
    var xla_ops_tid: ?i64 = null;

    var modules: std.ArrayList(TraceSpan) = .empty;
    defer modules.deinit(a);
    var ops: std.ArrayList(TraceOp) = .empty;
    defer ops.deinit(a);

    if ((try jr.next()) != .object_begin) return .{ .device_us = null, .kernel_us = null };
    while (true) {
        const nt = try jr.peekNextTokenType();
        if (nt == .object_end) {
            _ = try jr.next();
            break;
        }
        _ = event_arena.reset(.retain_capacity);
        const ea = event_arena.allocator();
        const top_key = tokenSlice(try jr.nextAlloc(ea, .alloc_always)) orelse return error.InvalidTraceJson;
        if (!std.mem.eql(u8, top_key, "traceEvents")) {
            try jr.skipValue();
            continue;
        }
        if ((try jr.peekNextTokenType()) != .array_begin) {
            try jr.skipValue();
            continue;
        }
        _ = try jr.next(); // consume .array_begin

        while (true) {
            const ent = try jr.peekNextTokenType();
            if (ent == .array_end) {
                _ = try jr.next();
                break;
            }
            if (ent != .object_begin) {
                try jr.skipValue();
                continue;
            }
            _ = try jr.next(); // consume .object_begin

            _ = event_arena.reset(.retain_capacity);
            const ev_alloc = event_arena.allocator();

            var ph: []const u8 = "";
            var pid: ?i64 = null;
            var tid: ?i64 = null;
            var ts: ?f64 = null;
            var dur: ?f64 = null;
            var name: []const u8 = "";
            var args_name: []const u8 = "";
            var is_custom_call = false;

            while (true) {
                const kt = try jr.peekNextTokenType();
                if (kt == .object_end) {
                    _ = try jr.next();
                    break;
                }
                const k = tokenSlice(try jr.nextAlloc(ev_alloc, .alloc_always)) orelse return error.InvalidTraceJson;
                if (std.mem.eql(u8, k, "ph")) {
                    ph = try readJsonString(&jr, ev_alloc);
                } else if (std.mem.eql(u8, k, "pid")) {
                    pid = try readJsonI64(&jr, ev_alloc);
                } else if (std.mem.eql(u8, k, "tid")) {
                    tid = try readJsonI64(&jr, ev_alloc);
                } else if (std.mem.eql(u8, k, "ts")) {
                    ts = try readJsonF64(&jr, ev_alloc);
                } else if (std.mem.eql(u8, k, "dur")) {
                    dur = try readJsonF64(&jr, ev_alloc);
                } else if (std.mem.eql(u8, k, "name")) {
                    name = try readJsonString(&jr, ev_alloc);
                } else if (std.mem.eql(u8, k, "args")) {
                    const is_meta = std.mem.eql(u8, ph, "M");
                    const is_tpu0_op = (tpu0_pid != null and pid != null and pid.? == tpu0_pid.? and xla_ops_tid != null and tid != null and tid.? == xla_ops_tid.?);
                    if ((!is_meta and !is_tpu0_op) or (try jr.peekNextTokenType()) != .object_begin) {
                        try jr.skipValue();
                    } else {
                        _ = try jr.next(); // consume .object_begin
                        while (true) {
                            const akt = try jr.peekNextTokenType();
                            if (akt == .object_end) {
                                _ = try jr.next();
                                break;
                            }
                            const ak = tokenSlice(try jr.nextAlloc(ev_alloc, .alloc_always)) orelse return error.InvalidTraceJson;
                            if (is_meta and std.mem.eql(u8, ak, "name")) {
                                args_name = try readJsonString(&jr, ev_alloc);
                            } else if (is_tpu0_op and std.mem.eql(u8, ak, "hlo_category")) {
                                const cat = try readJsonString(&jr, ev_alloc);
                                if (std.mem.eql(u8, cat, "custom-call")) is_custom_call = true;
                            } else {
                                try jr.skipValue();
                            }
                        }
                    }
                } else {
                    try jr.skipValue();
                }
            }

            if (std.mem.eql(u8, ph, "M")) {
                if (pid) |p| {
                    if (std.mem.eql(u8, name, "process_name") and std.mem.eql(u8, args_name, "/device:TPU:0")) {
                        tpu0_pid = p;
                    } else if (tpu0_pid != null and p == tpu0_pid.? and std.mem.eql(u8, name, "thread_name")) {
                        if (tid) |t| {
                            if (std.mem.eql(u8, args_name, "XLA Modules")) {
                                xla_modules_tid = t;
                            } else if (std.mem.eql(u8, args_name, "XLA Ops")) {
                                xla_ops_tid = t;
                            }
                        }
                    }
                }
            } else if (std.mem.eql(u8, ph, "X") and tpu0_pid != null and pid != null and pid.? == tpu0_pid.?) {
                if (tid != null and ts != null and dur != null) {
                    if (xla_modules_tid != null and tid.? == xla_modules_tid.?) {
                        try modules.append(a, .{ .ts = ts.?, .dur = dur.? });
                    } else if (xla_ops_tid != null and tid.? == xla_ops_tid.?) {
                        try ops.append(a, .{ .ts = ts.?, .dur = dur.?, .is_custom_call = is_custom_call });
                    }
                }
            }
        }
    }

    std.mem.sort(TraceSpan, modules.items, {}, struct {
        fn less(_: void, x: TraceSpan, y: TraceSpan) bool {
            return x.ts < y.ts;
        }
    }.less);
    std.mem.sort(TraceOp, ops.items, {}, struct {
        fn less(_: void, x: TraceOp, y: TraceOp) bool {
            return x.ts < y.ts;
        }
    }.less);

    var run_durs: std.ArrayList(f64) = .empty;
    defer run_durs.deinit(a);
    var kernel_durs: std.ArrayList(f64) = .empty;
    defer kernel_durs.deinit(a);

    if (modules.items.len > 0) {
        for (modules.items) |mod| {
            var matched: usize = 0;
            var min_ts: f64 = std.math.inf(f64);
            var max_end: f64 = -std.math.inf(f64);
            var cc_sum: f64 = 0.0;
            for (ops.items) |op| {
                const op_end = op.ts + op.dur;
                if (op.ts >= mod.ts - 1.0 and op_end <= mod.ts + mod.dur + 1.0) {
                    min_ts = @min(min_ts, op.ts);
                    max_end = @max(max_end, op_end);
                    if (op.is_custom_call) cc_sum += op.dur;
                    matched += 1;
                }
            }
            const span = if (matched > 0) @max(0.0, max_end - min_ts) else mod.dur;
            try run_durs.append(a, span);
            if (cc_sum > 0.0) try kernel_durs.append(a, cc_sum);
        }
    } else if (ops.items.len > 0) {
        // Fallback: cluster consecutive XLA Ops separated by gaps > 25 us.
        var cur_start = ops.items[0].ts;
        var cur_end = ops.items[0].ts + ops.items[0].dur;
        var cc_sum: f64 = if (ops.items[0].is_custom_call) ops.items[0].dur else 0.0;
        for (ops.items[1..]) |op| {
            if (op.ts - cur_end > 25.0) {
                try run_durs.append(a, @max(0.0, cur_end - cur_start));
                if (cc_sum > 0.0) try kernel_durs.append(a, cc_sum);
                cur_start = op.ts;
                cur_end = op.ts + op.dur;
                cc_sum = if (op.is_custom_call) op.dur else 0.0;
            } else {
                cur_end = @max(cur_end, op.ts + op.dur);
                if (op.is_custom_call) cc_sum += op.dur;
            }
        }
        try run_durs.append(a, @max(0.0, cur_end - cur_start));
        if (cc_sum > 0.0) try kernel_durs.append(a, cc_sum);
    }

    std.mem.sort(f64, run_durs.items, {}, std.sort.asc(f64));
    std.mem.sort(f64, kernel_durs.items, {}, std.sort.asc(f64));

    return .{
        .device_us = if (run_durs.items.len > 0) run_durs.items[run_durs.items.len / 2] else null,
        .kernel_us = if (kernel_durs.items.len > 0) kernel_durs.items[kernel_durs.items.len / 2] else null,
    };
}

fn elapsedUs(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1000.0;
}

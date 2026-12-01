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

const Args = struct {
    impl: BenchImpl = .auto,
    bk: i64 = 256,
    out_dtype: DataType = .bf16,
    shape: ?[]const u8 = null,
    m_filter: ?i64 = null,
    bm_override: ?i64 = null,
    bn_override: ?i64 = null,
    in_blk_override: ?i64 = null,
    warmup: usize = 5,
    samples: usize = 31,
    profile_dir: ?[]const u8 = null,
    output_json: ?[]const u8 = null,
};

const ShapeSpec = struct {
    name: []const u8,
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

const JsonRow = struct {
    m: i64,
    n: i64,
    k: i64,
    mode: []const u8,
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
    std.debug.print("SCALED_DOT_BENCHMARK bk={d} out_dtype={s} impl={s} warmup={d} samples={d}\n{f}\n", .{
        args.bk, @tagName(args.out_dtype), @tagName(args.impl), args.warmup, args.samples, platform.fmtVerbose(),
    });

    var json_rows: std.ArrayList(JsonRow) = .empty;
    defer json_rows.deinit(init.gpa);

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
                for (four_way_cases) |fw| {
                    var case_args = args;
                    case_args.bk = if (fw.bk > 0) fw.bk else sp.k;
                    const row = try runCase(init.gpa, init.io, platform, mesh, sp, m, fw.impl, fw.mode_name, case_args, null);
                    try json_rows.append(init.gpa, row);
                }
            }
        }
    } else {
        const single_impls = [_]BenchImpl{args.impl};
        const all_impls = [_]BenchImpl{ .decode_full_k, .tpu_matmul_m1, .tpu_matmul_m2, .dual_mxu, .w8a16, .per_channel, .bf16_dot };
        const impls: []const BenchImpl = if (args.impl == .all) &all_impls else &single_impls;

        var profiled = false;
        for (dsv41_shapes) |sp| {
            if (args.shape) |want| {
                if (!std.mem.eql(u8, want, sp.name)) continue;
            }
            for (all_ms) |m| {
                if (args.m_filter) |want_m| {
                    if (want_m != m) continue;
                }
                for (impls) |impl| {
                    if (impl == .decode_full_k and m > 288) continue;
                    const capture_profile = !profiled and args.profile_dir != null and (args.impl != .all or impl == .tpu_matmul_m2 or impl == .decode_full_k or impl == .w8a16);
                    const mode_name: []const u8 = switch (impl) {
                        .w8a16 => "w8a16_block32",
                        .per_channel => "per_channel",
                        else => if (args.bk == 512) "blockwise_512" else if (args.bk == 256) "blockwise_256" else @tagName(impl),
                    };
                    const row = try runCase(init.gpa, init.io, platform, mesh, sp, m, impl, mode_name, args, if (capture_profile) args.profile_dir else null);
                    try json_rows.append(init.gpa, row);
                    if (capture_profile) profiled = true;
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
        try w.print(
            "    {{\"m\": {d}, \"n\": {d}, \"k\": {d}, \"mode\": \"{s}\", \"median_us\": {d:.3}, \"p10_us\": {d:.3}, \"p90_us\": {d:.3}, \"tflops\": {d:.3}, \"hbm_gb_s\": {d:.2}}}",
            .{ r.m, r.n, r.k, r.mode, r.median_us, r.p10_us, r.p90_us, r.tflops, r.hbm_gb_s },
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
        } else if (std.mem.startsWith(u8, arg, "--warmup=")) {
            result.warmup = try std.fmt.parseInt(usize, arg["--warmup=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--samples=")) {
            result.samples = try std.fmt.parseInt(usize, arg["--samples=".len..], 10);
        } else if (std.mem.startsWith(u8, arg, "--profile-dir=")) {
            result.profile_dir = arg["--profile-dir=".len..];
        } else if (std.mem.startsWith(u8, arg, "--output-json=")) {
            result.output_json = arg["--output-json=".len..];
        } else if (std.mem.eql(u8, arg, "--help")) {
            std.debug.print("scaled_dot benchmark [--impl=auto|tpu_matmul_m1|tpu_matmul_m2|dual_mxu|decode_full_k|w8a16|per_channel|bf16_dot|four_way|all] [--bk=256|512] [--out_dtype=bf16|f32] [--shape=NxK] [--m=M] [--warmup=5] [--samples=31] [--profile-dir=PATH] [--output-json=PATH]\n", .{});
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
        const base_plan = scaled_dot.mosaic_tpu.selectW8A16Plan(1, cfg.m, cfg.n, cfg.k, 32, 32, .bf16, .i8, .f32, zml.kernel.mosaic_tpu.from(cfg.out_dtype), .online, 0, .auto, null, scaled_dot.decode_pad_m_to_32);
        const tile_ov: ?scaled_dot.TileConfig = if (cfg.bm_override != null or cfg.bn_override != null or cfg.in_blk_override != null) .{
            .bm = cfg.bm_override orelse base_plan.bm,
            .bn = cfg.bn_override orelse base_plan.bn,
            .in_block_size = cfg.in_blk_override orelse base_plan.in_block_size,
            .n_lane_mult = if ((cfg.bn_override orelse base_plan.bn) >= 512) 2 else 1,
        } else null;
        return scaled_dot.w8a16ScaledDot(lhs, rhs, null, rhs_scale, .{
            .block_n = 32,
            .block_k = 32,
            .out_dtype = cfg.out_dtype,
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
    profile_dir: ?[]const u8,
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

    const session = try std.fmt.allocPrint(a, "sd-{s}-m{d}-{s}", .{ sp.name, m, mode_name });
    defer a.free(session);
    var profiler = if (profile_dir) |path| try platform.profiler(a, io, .{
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
    if (profiler) |*p| _ = try p.stop();

    std.mem.sort(f64, times, {}, std.sort.asc(f64));
    const median = times[times.len / 2];
    const p10 = times[times.len / 10];
    const p90 = times[(times.len - 1) * 9 / 10];

    const flops: f64 = 2.0 * @as(f64, @floatFromInt(m)) * @as(f64, @floatFromInt(sp.n)) * @as(f64, @floatFromInt(sp.k));
    const tflops = flops / (median * 1e6);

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
    const hbm_gb_s = hbm_bytes / (median * 1e3);

    std.debug.print("BENCH shape={s} m={d} bk={d} impl={s} mode={s} out={s} compile_ms={d:.1} median_us={d:.2} p10_us={d:.2} p90_us={d:.2} tflops={d:.2} hbm_gb_s={d:.1}\n", .{
        sp.name, m, effective_bk, @tagName(impl), mode_name, @tagName(args.out_dtype), compile_ms, median, p10, p90, tflops, hbm_gb_s,
    });

    return .{
        .m = m,
        .n = sp.n,
        .k = sp.k,
        .mode = mode_name,
        .median_us = median,
        .p10_us = p10,
        .p90_us = p90,
        .tflops = tflops,
        .hbm_gb_s = hbm_gb_s,
    };
}

fn elapsedUs(start: std.Io.Timestamp, io: std.Io) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io, .awake).toNanoseconds())) / 1000.0;
}

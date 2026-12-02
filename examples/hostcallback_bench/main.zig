//! TEMP benchmark: ZML port of ~/gb10-idle-latency/ncclgraph/jax_repro.py.
//!
//! A TP=2-decode-like step: `layers` x (bf16 matmul, tanh, cross-process all-reduce), with
//! everything replicated. When XLA captures collectives in command buffers, NCCL adds a host
//! callback (hostStreamPlanCallback) per collective, so each one waits for a GPU->host handoff.
//!
//! One process per GB10, process 0 hosts the coordinator:
//!
//!   gb10-1$ bazel run -c opt //examples/hostcallback_bench --@zml//platforms:cuda=true -- \
//!       --coordinator=10.0.0.1:29600 --process-index=0 --process-count=2
//!   gb10-2$ ... --process-index=1 ...
//!
//! ZML_CMDBUF_COLLECTIVES replaces `xla_gpu_enable_command_buffer` verbatim; unset keeps collectives
//! out of command buffers. Add them back with
//! ZML_CMDBUF_COLLECTIVES=COLLECTIVES_KERNEL,COLLECTIVES,CUBLAS,CUBLASLT,CUDNN,CUSTOM_CALL,DYNAMIC_SLICE_FUSION,FUSION
//! --process-count=1 runs the same graph on one device, where the all-reduces vanish.
//!
//! Each step also carries a plan made by process 0 for every process (block pages and sampling
//! noise). Every process feeds its own `.host` row of the plan; one all-reduce over `.host`
//! keeps process 0's row and drops the others, so followers never need the plan on the host.

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const log = std.log.scoped(.hostcallback_bench);

const CliArgs = struct {
    pub const help =
        \\ hostcallback_bench --coordinator=10.0.0.1:29600 --process-index=0 --process-count=2
        \\     [--target=cuda] [--layers=64] [--batch=8] [--hidden=2048] [--pages=512] [--warmup=30] [--iters=200]
    ;
    coordinator: []const u8 = "127.0.0.1:29600",
    process_index: usize = 0,
    process_count: usize = 2,
    target: zml.Target = .cuda,
    layers: usize = 64,
    batch: usize = 8,
    hidden: usize = 2048,
    pages: usize = 512,
    warmup: usize = 30,
    iters: usize = 200,
    // Keep the process alive this long after the last step, so a profiler can
    // collect the GPU timestamps of the final kernels (nsys hardware tracing).
    linger_ms: u64 = 0,
};

const Kernel = struct {
    h: zml.Tensor, // {b, d}
    w: zml.Tensor, // {layer, d, o}
    layers: usize,

    fn run(self: Kernel, _: zml.Shape) zml.Tensor {
        var h = self.h;
        for (0..self.layers) |l| {
            const w = self.w.slice(.layer, .single(@intCast(l)));
            h = zml.ops.allReduce(h.dot(w, .d).tanh().rename(.{ .o = .d }), zml.Tensor.add);
        }
        return h;
    }
};

/// What process 0 decides for every process at each step.
/// Each field has a leading `.host` axis, sharded over `.host`: row `i` is fed by process `i`,
/// and only row 0 holds the real plan.
const Plan = struct {
    pages: zml.Tensor, // {host, page} i32: block table
    noise: zml.Tensor, // {host, b, d} bf16: sampling noise
};

/// The plan as every process sees it after the sync: `.host` removed, replicated.
const SyncedPlan = struct {
    pages: zml.Tensor, // {page}
    noise: zml.Tensor, // {b, d}
};

const PlanShapes = struct { pages: zml.Shape, noise: zml.Shape };
const SyncedShapes = PlanShapes;

const SyncPlan = struct {
    fn run(plan: Plan, _: SyncedShapes) SyncedPlan {
        const mesh = zml.Compiler.current().mesh(.step);
        const is_master = zml.ops.axisIndex(mesh, .host).cmp(.EQ, zml.Tensor.scalar(0, .u32));
        // Zero the followers' rows instead of trusting them to feed zeros.
        const pages = zeroUnless(is_master, plan.pages).squeeze(.host);
        const noise = zeroUnless(is_master, plan.noise).squeeze(.host);

        // Pack the plan into one i32 vector so it crosses hosts in a single all-reduce:
        // process 0's values plus the followers' zeros. The bf16 noise travels as its bits,
        // which adding zeros leaves untouched.
        const page_count = pages.dim(.page);
        const noise_bits = noise.bitCast(.i16).convert(.i32).merge(.{ .plan = .{ .b, .d } });
        const packed_plan = zml.Tensor.concatenate(&.{ pages.rename(.{ .page = .plan }), noise_bits }, .plan);
        const synced = zml.ops.allReduceOnAxis(packed_plan, zml.Tensor.add, mesh, .host);

        const parts = synced.split(.plan, &.{ page_count, noise_bits.dim(.plan) });
        return .{
            .pages = parts[0].rename(.{ .plan = .page }),
            .noise = parts[1].splitAxis(.plan, .{ .b = noise.dim(.b), .d = noise.dim(.d) }).convert(.i16).bitCast(.bf16),
        };
    }

    fn zeroUnless(cond: zml.Tensor, x: zml.Tensor) zml.Tensor {
        return zml.Tensor.select(cond.broad(x.shape()), x, zml.Tensor.scalar(0, x.dtype()).broad(x.shape()));
    }
};

const StepOut = struct {
    h: zml.Tensor,
    pages: zml.Tensor, // the synced block table, returned to check it on every process
};

fn step(h: zml.Tensor, w: zml.Tensor, plan: Plan, layers: usize) StepOut {
    const mesh = zml.Compiler.current().mesh(.step);
    const host_rows: zml.Sharding.Partitioning.Logical = .parse(.{ .host = .host });
    const synced = zml.ops.manualComputation(
        SyncPlan.run,
        plan,
        .{ .pages = plan.pages.shape().remove(.host), .noise = plan.noise.shape().remove(.host) },
        mesh,
        .{ .in_specs = .{ .pages = host_rows, .noise = host_rows }, .out_specs = .{ .pages = .replicated, .noise = .replicated } },
    );
    const out = zml.ops.manualComputation(
        Kernel.run,
        .{ .h = h.add(synced.noise), .w = w, .layers = layers },
        h.shape(),
        mesh,
        .{ .in_specs = .{ .h = .replicated, .w = .replicated }, .out_specs = .replicated },
    );
    return .{ .h = out, .pages = synced.pages };
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = stdx.flags.parse(init.minimal.args, CliArgs);

    const distributed: ?*zml.Distributed = if (args.process_count > 1) try .init(allocator, io, .{
        .coordinator_address = try .parseLiteral(args.coordinator),
        .process_index = args.process_index,
        .process_count = args.process_count,
    }) else null;
    // Also destroys the platforms it created.
    defer if (distributed) |d| d.deinit();
    const platform: *zml.Platform = if (distributed) |d|
        try d.platform(args.target, .{})
    else
        try .init(allocator, io, args.target, .{});
    defer if (distributed == null) platform.deinit(allocator, io);
    log.info("\n{f}", .{platform.fmtVerbose()});

    // `.host` lands on the `.network` axis: one row of the plan per process.
    const mesh = try platform.registerMesh("step", .mesh(.{ .host = .low_bandwidth }));
    const hosts = mesh.numPartitionsForLogicalAxis(.host);

    const h_shape = zml.Shape.init(.{ .b = args.batch, .d = args.hidden }, .bf16).withPartitioning(mesh, .{});
    const w_shape = zml.Shape.init(.{ .layer = args.layers, .d = args.hidden, .o = args.hidden }, .bf16).withPartitioning(mesh, .{});
    const plan_shapes: PlanShapes = .{
        .pages = zml.Shape.init(.{ .host = hosts, .page = args.pages }, .i32).withPartitioning(mesh, .{ .host = .host }),
        .noise = zml.Shape.init(.{ .host = hosts, .b = args.batch, .d = args.hidden }, .bf16).withPartitioning(mesh, .{ .host = .host }),
    };
    const plan_args: Plan = .{ .pages = .fromShape(plan_shapes.pages), .noise = .fromShape(plan_shapes.noise) };

    var exe = blk: {
        const start: std.Io.Timestamp = .now(io, .awake);
        defer log.info("compiled in {f}", .{start.untilNow(io, .awake)});
        break :blk try platform.compileFn(allocator, io, step, .{ .fromShape(h_shape), .fromShape(w_shape), plan_args, args.layers }, .{ .meshes = &.{mesh} });
    };
    defer exe.deinit();

    var h_buf = try filledBuffer(allocator, io, platform, h_shape, 1.0);
    defer h_buf.deinit();
    var w_buf = try filledBuffer(allocator, io, platform, w_shape, 1e-3);
    defer w_buf.deinit();

    var exe_args = try exe.args(allocator);
    defer exe_args.deinit(allocator);
    var exe_results = try exe.results(allocator);
    defer exe_results.deinit(allocator);
    var planner: Planner = try .init(allocator, plan_shapes, args.process_index);
    defer planner.deinit(allocator);

    const samples = try allocator.alloc(u64, args.iters);
    defer allocator.free(samples);
    var start: std.Io.Timestamp = undefined;
    for (0..args.warmup + args.iters) |i| {
        start = .now(io, .awake);
        var plan = try planner.upload(io, platform, i);
        defer zml.Buffer.deinitAll(Plan, &plan);
        exe_args.set(.{ h_buf, w_buf, plan });
        exe.call(io, exe_args, &exe_results, .{});
        var out = exe_results.get(zml.Bufferized(StepOut));
        try out.h.await(io);
        zml.Buffer.deinitAll(StepOut, &out);
        if (i >= args.warmup) samples[i - args.warmup] = @intCast(start.untilNow(io, .awake).nanoseconds);
    }

    // Checksum of one more step, to compare results across settings and processes.
    {
        const check_step = args.warmup + args.iters;
        var plan = try planner.upload(io, platform, check_step);
        defer zml.Buffer.deinitAll(Plan, &plan);
        exe_args.set(.{ h_buf, w_buf, plan });
        exe.call(io, exe_args, &exe_results, .{});
        var out = exe_results.get(zml.Bufferized(StepOut));
        defer zml.Buffer.deinitAll(StepOut, &out);

        // Every process must see process 0's block table, whatever it fed itself.
        const pages = try out.pages.toSliceAlloc(allocator, io);
        defer pages.free(allocator);
        for (pages.items(i32), 0..) |page, j| {
            if (page != Planner.page(check_step, j)) {
                log.err("plan sync failed on process {d}: page {d} is {d}, expected {d}", .{ args.process_index, j, page, Planner.page(check_step, j) });
                return error.PlanSyncFailed;
            }
        }
        log.info("plan sync ok: {d} pages from process 0", .{pages.items(i32).len});

        const slice = try out.h.toSliceAlloc(allocator, io);
        defer slice.free(allocator);
        const values = slice.items(zml.floats.BFloat16);
        var sum: f64 = 0;
        for (values) |v| sum += v.toF32();
        log.info("checksum: first {d:.6}  sum {d:.4}  (n={d})", .{ values[0].toF32(), sum, values.len });
    }

    var total: u64 = 0;
    for (samples) |s| total += s;
    std.mem.sort(u64, samples, {}, std.sort.asc(u64));
    const ms = struct {
        fn f(ns: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / std.time.ns_per_ms;
        }
    }.f;
    log.info("process {d}/{d}, {d} layers: mean {d:.2} ms/step  p50 {d:.2}  p90 {d:.2}  max {d:.2}  (n={d}, ZML_CMDBUF_COLLECTIVES={s})", .{
        args.process_index,
        args.process_count,
        args.layers,
        ms(total / samples.len),
        ms(samples[samples.len / 2]),
        ms(samples[samples.len * 9 / 10]),
        ms(samples[samples.len - 1]),
        samples.len,
        if (std.c.getenv("ZML_CMDBUF_COLLECTIVES")) |v| std.mem.span(v) else "unset",
    });
    if (args.linger_ms > 0) {
        try io.sleep(.fromMilliseconds(@intCast(args.linger_ms)), .awake);
    }
}

/// Builds the host side of each step's plan. Process 0 writes the real plan in row 0; every
/// other row, and every row on followers, holds junk that the sync must drop.
const Planner = struct {
    pages: zml.Slice,
    noise: zml.Slice,
    is_master: bool,

    fn init(allocator: std.mem.Allocator, shapes: PlanShapes, process_index: usize) !Planner {
        const pages: zml.Slice = try .alloc(allocator, shapes.pages);
        errdefer pages.free(allocator);
        const noise: zml.Slice = try .alloc(allocator, shapes.noise);
        return .{ .pages = pages, .noise = noise, .is_master = process_index == 0 };
    }

    fn deinit(self: Planner, allocator: std.mem.Allocator) void {
        self.pages.free(allocator);
        self.noise.free(allocator);
    }

    fn page(step_index: usize, j: usize) i32 {
        return @intCast((step_index * 7919 + j * 31) % 65536);
    }

    fn upload(self: Planner, io: std.Io, platform: *const zml.Platform, step_index: usize) !zml.Bufferized(Plan) {
        const pages = self.pages.items(i32);
        const noise = self.noise.items(zml.floats.BFloat16);
        @memset(pages, -1);
        @memset(noise, .fromF32(1000));
        if (self.is_master) {
            const row_pages = pages.len / @as(usize, @intCast(self.pages.shape.dim(.host)));
            for (pages[0..row_pages], 0..) |*p, j| p.* = page(step_index, j);
            const row_noise = noise.len / @as(usize, @intCast(self.noise.shape.dim(.host)));
            for (noise[0..row_noise], 0..) |*n, k| n.* = .fromF32(@as(f32, @floatFromInt((step_index * 13 + k) % 97)) * 1e-4);
        }
        var pages_buf: zml.Buffer = try .fromSlice(io, platform, self.pages);
        errdefer pages_buf.deinit();
        return .{ .pages = pages_buf, .noise = try .fromSlice(io, platform, self.noise) };
    }
};

fn filledBuffer(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, shape: zml.Shape, value: f32) !zml.Buffer {
    const slice = try zml.Slice.alloc(allocator, shape);
    defer slice.free(allocator);
    @memset(slice.items(zml.floats.BFloat16), .fromF32(value));
    return .fromSlice(io, platform, slice);
}

//! Helpers for the //zml/nn:bench_<name> targets, one per bench/<name>.zig file.
//!
//! A bench file imports nn.zig and this file only, so an edit rebuilds one small test binary.
//! `compare` compiles two implementations of the same function and prints, for each:
//!   kernels    leaf thunks in XLA's thunk_sequence.txt: kernel launches, library calls
//!              (cuBLAS, ...) and memcpys; control flow is not counted, a while body once.
//!   temp       PJRT CompiledMemoryStats.temp_size_in_bytes.
//!   hlo_in     HLO instructions in the module zml emits (XLA before_optimizations).
//!   hlo_out    HLO instructions after XLA optimizations, fused computations included.
//!   median_us  wall time of one call, inputs on device, waiting for the outputs.
//! then checks that both return the same outputs. Dumps go to $ZML_BENCH_DUMP (default
//! ~/.cache/zml-nn-bench/<program>); ZML_BENCH_VERBOSE=1 also prints each counted thunk.
//!
//! Example, bench/rms_norm.zig, run with `bazel run //zml/nn:bench_rms_norm`:
//!
//!     const nn = @import("zml/nn");
//!     const zml = @import("zml/core");
//!     const bench = @import("bench.zig");
//!
//!     fn old(x: zml.Tensor) zml.Tensor { ... copy of the function before the change ... }
//!     fn new(x: zml.Tensor) zml.Tensor { return nn.rmsNorm(x, .d, 1e-6); }
//!
//!     test "rmsNorm" {
//!         const x: zml.Tensor = .init(.{ .b = 64, .d = 4096 }, .bf16);
//!         try bench.compare("rms_norm_bf16", old, new, .{x}, .{}, .{});
//!     }
const std = @import("std");

const zml = @import("zml/core");

var _platform: ?*zml.Platform = null;

/// Platform shared by every bench in the binary. GPU memory is not preallocated, so several
/// bench processes can share one device.
pub fn platform() *const zml.Platform {
    if (_platform == null) {
        const p = zml.Platform.auto(std.heap.c_allocator, std.testing.io, .{
            .cuda = .{ .allocator = .{ .bfc = .{ .preallocate = false, .memory_fraction = 0.4 } } },
            .rocm = .{ .allocator = .{ .bfc = .{ .preallocate = false, .memory_fraction = 0.4 } } },
        }) catch @panic("PJRT not available");
        std.debug.print("bench platform: {s}, {d} device(s)\n", .{ @tagName(p.target), p.devices.len });
        _platform = p;
    }
    return _platform.?;
}

pub const Options = struct {
    /// Timed calls after warmup. With 0 the function is compiled but not run.
    iters: usize = 20,
    warmup: usize = 3,
    /// Host data for the first inputs, in argument order. The remaining inputs get seeded
    /// random values: floats in [-1, 1), integers in [0, int_range), other dtypes zeros.
    inputs: []const zml.Slice = &.{},
    int_range: u32 = 8,
    seed: u64 = 0,
};

pub const Result = struct {
    name: []const u8,
    kernels: ?usize = null,
    temp_bytes: ?u64 = null,
    hlo_in: ?usize = null,
    hlo_out: ?usize = null,
    median_us: ?f64 = null,
    /// Host copies of the outputs of the last call.
    outputs: []zml.Slice = &.{},

    pub fn deinit(self: *Result, allocator: std.mem.Allocator) void {
        for (self.outputs) |o| o.free(allocator);
        allocator.free(self.outputs);
    }
};

/// Measures `old` and `new` called with the same `args`, prints both rows and fails the test
/// if their outputs differ by more than `tolerance`.
pub fn compare(
    case: []const u8,
    comptime old: anytype,
    comptime new: anytype,
    args: std.meta.ArgsTuple(@TypeOf(new)),
    opts: Options,
    tolerance: zml.testing.CompareOpts,
) !void {
    const allocator = std.testing.allocator;
    var old_name: [128]u8 = undefined;
    var new_name: [128]u8 = undefined;

    var a = try measure(allocator, try std.fmt.bufPrint(&old_name, "{s}_old", .{case}), old, args, opts);
    defer a.deinit(allocator);
    var b = try measure(allocator, try std.fmt.bufPrint(&new_name, "{s}_new", .{case}), new, args, opts);
    defer b.deinit(allocator);

    printRows(case, &.{ a, b });
    try expectSameOutputs(a, b, tolerance);
}

/// Compiles `func` for `args`, reads its XLA metrics and, unless opts.iters is 0, runs it.
/// `name` is the XLA program name: use letters, digits and underscores.
pub fn measure(
    allocator: std.mem.Allocator,
    name: []const u8,
    comptime func: anytype,
    args: std.meta.ArgsTuple(@TypeOf(func)),
    opts: Options,
) !Result {
    const io = std.testing.io;
    const p = platform();

    const dump_dir = try dumpDir(allocator, name);
    defer allocator.free(dump_dir);
    std.Io.Dir.cwd().deleteTree(io, dump_dir) catch {};
    try std.Io.Dir.cwd().createDirPath(io, dump_dir);

    var exe = try p.compileFn(allocator, io, func, args, .{
        .program_name = name,
        .xla_dump_to = dump_dir,
        .xla_flags_override = &.{.{ .name = "xla_dump_hlo_as_text", .value = .{ .bool = true } }},
    });
    defer exe.deinit();

    var result: Result = .{ .name = name };
    if (exe.memoryStats()) |stats| result.temp_bytes = stats.temp_size_in_bytes else |_| {}
    try readDump(allocator, io, dump_dir, &result);
    if (opts.iters == 0) return result;

    var rng = std.Random.DefaultPrng.init(opts.seed);
    const inputs = try allocator.alloc(zml.Buffer, exe.input_shapes.len);
    defer allocator.free(inputs);
    var uploaded: usize = 0;
    defer for (inputs[0..uploaded]) |*b| b.deinit();
    for (exe.input_shapes, 0..) |shape, i| {
        if (i < opts.inputs.len) {
            inputs[i] = try .fromSlice(io, p, opts.inputs[i]);
        } else {
            const slice = try zml.Slice.alloc(allocator, shape);
            defer slice.free(allocator);
            fillRandom(slice, rng.random(), opts.int_range);
            inputs[i] = try .fromSlice(io, p, slice);
        }
        uploaded += 1;
    }

    var call_args = try exe.args(allocator);
    defer call_args.deinit(allocator);
    for (inputs, 0..) |b, i| call_args.setPartial(.{b}, i);
    var results = try exe.results(allocator);
    defer results.deinit(allocator);

    const outputs = try allocator.alloc(zml.Buffer, exe.output_shapes.len);
    defer allocator.free(outputs);
    const samples = try allocator.alloc(f64, opts.iters);
    defer allocator.free(samples);
    const total = opts.warmup + opts.iters;
    for (0..total) |it| {
        const start: std.Io.Timestamp = .now(io, .awake);
        exe.call(io, call_args, &results, .{ .wait = true });
        takeOutputs(&exe, &results, outputs);
        for (outputs) |o| try o.await(io);
        const ns: i64 = @intCast(start.untilNow(io, .awake).toNanoseconds());
        if (it >= opts.warmup) samples[it - opts.warmup] = @as(f64, @floatFromInt(ns)) / 1000;
        if (it + 1 < total) for (outputs) |*o| o.deinit();
    }
    std.mem.sort(f64, samples, {}, std.sort.asc(f64));
    result.median_us = samples[samples.len / 2];

    result.outputs = try allocator.alloc(zml.Slice, outputs.len);
    for (outputs, result.outputs) |*o, *host| {
        host.* = try o.toSliceAlloc(allocator, io);
        o.deinit();
    }
    return result;
}

pub fn printRows(case: []const u8, rows: []const Result) void {
    std.debug.print("\n== {s}\n{s:<28} {s:>8} {s:>12} {s:>8} {s:>8} {s:>10}\n", .{ case, "program", "kernels", "temp_KiB", "hlo_in", "hlo_out", "median_us" });
    for (rows) |r| {
        var kernels: [16]u8 = undefined;
        var temp: [24]u8 = undefined;
        var hlo_in: [16]u8 = undefined;
        var hlo_out: [16]u8 = undefined;
        var median: [24]u8 = undefined;
        std.debug.print("{s:<28} {s:>8} {s:>12} {s:>8} {s:>8} {s:>10}\n", .{
            r.name,
            optInt(&kernels, r.kernels),
            if (r.temp_bytes) |t| std.fmt.bufPrint(&temp, "{d:.1}", .{@as(f64, @floatFromInt(t)) / 1024}) catch "?" else "n/a",
            optInt(&hlo_in, r.hlo_in),
            optInt(&hlo_out, r.hlo_out),
            if (r.median_us) |m| std.fmt.bufPrint(&median, "{d:.1}", .{m}) catch "?" else "n/a",
        });
    }
}

pub fn expectSameOutputs(a: Result, b: Result, tolerance: zml.testing.CompareOpts) !void {
    if (a.outputs.len != b.outputs.len) {
        std.debug.print("outputs: {s} returns {d}, {s} returns {d}\n", .{ a.name, a.outputs.len, b.name, b.outputs.len });
        return error.TestUnexpectedResult;
    }
    for (a.outputs, b.outputs, 0..) |l, r, i| {
        zml.testing.expectClose(std.testing.io, l, r, tolerance) catch |err| {
            std.debug.print("outputs: MISMATCH on output {d} ({f})\n", .{ i, l.shape });
            return err;
        };
    }
    std.debug.print("outputs: {d} match\n", .{a.outputs.len});
}

fn optInt(buf: []u8, v: ?usize) []const u8 {
    return if (v) |x| std.fmt.bufPrint(buf, "{d}", .{x}) catch "?" else "n/a";
}

fn dumpDir(allocator: std.mem.Allocator, name: []const u8) ![]u8 {
    if (std.c.getenv("ZML_BENCH_DUMP")) |root| return std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.span(root), name });
    if (std.c.getenv("TEST_TMPDIR")) |root| return std.fmt.allocPrint(allocator, "{s}/{s}", .{ std.mem.span(root), name });
    if (std.c.getenv("HOME")) |home| return std.fmt.allocPrint(allocator, "{s}/.cache/zml-nn-bench/{s}", .{ std.mem.span(home), name });
    return std.fmt.allocPrint(allocator, "/tmp/zml-nn-bench/{s}", .{name});
}

fn takeOutputs(exe: *const zml.Exe, results: *zml.Exe.Results, out: []zml.Buffer) void {
    const n = results.flat_buffers.num_devices;
    for (out, 0..) |*o, i| {
        var shards: [zml.Platform.MAX_NUM_DEVICES]@TypeOf(results.flat_buffers.raw_buffers[0]) = undefined;
        for (0..n) |d| shards[d] = results.flat_buffers.buffers[d][i];
        o.* = zml.Buffer.fromPjrtBuffers(exe.platform, exe.output_shapes[i], shards[0..n]);
    }
}

fn fillRandom(slice: zml.Slice, random: std.Random, int_range: u32) void {
    switch (slice.shape.dtype()) {
        inline .f16, .bf16, .f32, .f64 => |dt| {
            const T = dt.toZigType();
            for (slice.items(T)) |*v| {
                const f = random.float(f32) * 2 - 1;
                v.* = switch (@typeInfo(T)) {
                    .float => @floatCast(f),
                    else => T.fromF32(f),
                };
            }
        },
        inline .i8, .i16, .i32, .i64, .u8, .u16, .u32, .u64 => |dt| {
            const T = dt.toZigType();
            const hi: T = @intCast(@max(1, @min(int_range, std.math.maxInt(T))));
            for (slice.items(T)) |*v| v.* = random.intRangeLessThan(T, 0, hi);
        },
        else => @memset(slice.data(), 0),
    }
}

fn readDump(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8, r: *Result) !void {
    var dir = try std.Io.Dir.openDirAbsolute(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    const verbose = std.c.getenv("ZML_BENCH_VERBOSE") != null;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        const Kind = enum { thunks, hlo_in, hlo_out };
        const kind: Kind = if (std.mem.endsWith(u8, entry.name, ".thunk_sequence.txt"))
            .thunks
        else if (std.mem.endsWith(u8, entry.name, ".before_optimizations.txt"))
            .hlo_in
        else if (std.mem.endsWith(u8, entry.name, "after_optimizations.txt"))
            .hlo_out
        else
            continue;
        const text = try dir.readFileAlloc(io, entry.name, allocator, .limited(512 << 20));
        defer allocator.free(text);
        switch (kind) {
            .thunks => r.kernels = (r.kernels orelse 0) + countThunks(text, if (verbose) r.name else null),
            .hlo_in => r.hlo_in = (r.hlo_in orelse 0) + countHloInstructions(text),
            .hlo_out => r.hlo_out = (r.hlo_out orelse 0) + countHloInstructions(text),
        }
    }
    if (verbose) std.debug.print("{s}: dump in {s}\n", .{ r.name, dir_path });
}

/// Counts leaf thunks: lines such as `003: kCustomKernel [...] kernel=gemm_fusion_dot, ...`,
/// skipping thunks that only hold other thunks.
fn countThunks(text: []const u8, print_as: ?[]const u8) usize {
    const containers: []const []const u8 = &.{ "kWhile", "kConditional", "kSequential", "kCommandBuffer", "kWaitForStreams" };
    var n: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    next_line: while (lines.next()) |line| {
        const t = std.mem.trimStart(u8, line, " \t");
        const colon = std.mem.find(u8, t, ": k") orelse continue;
        if (colon == 0) continue;
        for (t[0..colon]) |c| if (!std.ascii.isDigit(c)) continue :next_line;
        const kind_end = std.mem.findAnyPos(u8, t, colon + 2, " [") orelse t.len;
        const kind = t[colon + 2 .. kind_end];
        for (containers) |c| if (std.mem.eql(u8, kind, c)) continue :next_line;
        n += 1;
        if (print_as) |name| std.debug.print("{s}: {s}\n", .{ name, t[0..@min(t.len, 160)] });
    }
    return n;
}

/// Counts `name = ...` lines of an HLO text dump.
fn countHloInstructions(text: []const u8) usize {
    var n: usize = 0;
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| {
        const t = std.mem.trimStart(u8, line, " \t");
        if (std.mem.startsWith(u8, t, "HloModule")) continue;
        if (std.mem.find(u8, t, " = ") != null) n += 1;
    }
    return n;
}

test countThunks {
    const text =
        \\001: kCustomKernel [source | next=002 (1)] kernel=loop_fusion, launch dimensions=...
        \\002: kWhile [prev=001 (1) | sink]
        \\    003: kGemm [source | sink] gemm
        \\
    ;
    try std.testing.expectEqual(2, countThunks(text, null));
}

test countHloInstructions {
    const text =
        \\HloModule m, entry_computation_layout={(f32[])->f32[]}
        \\
        \\ENTRY %main.1 (Arg_0.1: f32[]) -> f32[] {
        \\  %Arg_0.1 = f32[] parameter(0)
        \\  ROOT %add.1 = f32[] add(%Arg_0.1, %Arg_0.1)
        \\}
    ;
    try std.testing.expectEqual(2, countHloInstructions(text));
}

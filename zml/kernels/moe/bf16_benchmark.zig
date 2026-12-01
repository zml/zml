//! Hy4-shaped local BF16 experts, including routing and top-k combination.
const std = @import("std");
const zml = @import("zml");

const Inputs = struct { x: zml.Tensor, ids: zml.Tensor, weights: zml.Tensor, w1: zml.Tensor, w2: zml.Tensor };

pub fn main(init: std.process.Init) !void {
    var profile = false;
    var concentrated = false;
    var tokens: i64 = 16;
    var backend: zml.moe.Backend = .cute;
    var it = init.minimal.args.iterate();
    _ = it.next();
    while (it.next()) |arg| {
        if (std.mem.startsWith(u8, arg, "--tokens=")) {
            tokens = try std.fmt.parseInt(i64, arg[9..], 10);
        } else if (std.mem.startsWith(u8, arg, "--backend=")) {
            backend = std.meta.stringToEnum(zml.moe.Backend, arg[10..]) orelse return error.InvalidBackend;
        } else if (std.mem.eql(u8, arg, "--concentrated")) {
            concentrated = true;
        } else if (std.mem.eql(u8, arg, "--profile")) {
            profile = true;
        } else return error.UnknownArgument;
    }
    if (tokens <= 0 or (backend != .cute and backend != .triton)) return error.InvalidArgument;
    const platform = try zml.Platform.auto(init.gpa, init.io, .{});
    defer platform.deinit(init.gpa, init.io);
    if (platform.devices.len != 1) return error.SingleGpuRequired;
    const a: Inputs = .{
        .x = .fromShape(.init(.{ .t = tokens, .d = 1536 }, .bf16)),
        .ids = .fromShape(.init(.{ .t = tokens, .topk = 16 }, .i32)),
        .weights = .fromShape(.init(.{ .t = tokens, .topk = 16 }, .f32)),
        .w1 = .fromShape(.init(.{ .expert = 256, .out = 3072, .in = 1536 }, .bf16)),
        .w2 = .fromShape(.init(.{ .expert = 256, .out = 1536, .in = 1536 }, .bf16)),
    };
    const exe = try platform.compileFn(init.gpa, init.io, forward, .{ a, backend }, .{});
    defer exe.deinit();
    var buffers: zml.Bufferized(Inputs) = undefined;
    inline for (@typeInfo(Inputs).@"struct".field_names) |name| {
        const shape = @field(a, name).shape();
        var host = try zml.Slice.alloc(init.gpa, shape);
        defer host.free(init.gpa);
        if (comptime std.mem.eql(u8, name, "ids")) {
            for (host.items(i32), 0..) |*id, i| {
                const expert: i32 = @intCast(if (concentrated) (if (i % 16 < 8) i % 16 else 256 + i % 16 - 8) else ((i / 16) * 17 + (i % 16) * 31) % 512);
                id.* = if (expert < 256) expert else -1;
            }
        } else if (comptime std.mem.eql(u8, name, "weights")) {
            @memset(host.items(f32), 0.25);
        } else {
            // Exactly representable, finite weights: matrix data cannot fold into the executable.
            @memset(host.items(zml.DataType.bf16.toZigType()), .fromF32(0.015625));
        }
        @field(buffers, name) = try zml.Buffer.fromSlice(init.io, platform, host);
    }
    defer zml.Buffer.deinitAll(Inputs, &buffers);
    var runner = try exe.runner(init.gpa);
    defer runner.deinit(init.gpa);
    var output: zml.Buffer = undefined;
    for (0..20) |_| {
        runner.run(init.io, .{buffers}, .{&output}, .{ .wait = true });
        output.deinit();
    }
    var cuda = try std.DynLib.open("libcuda.so.1");
    defer cuda.close();
    const ProfilerFn = *const fn () callconv(.c) c_int;
    const start_profile = cuda.lookup(ProfilerFn, "cuProfilerStart") orelse return error.ProfilerUnavailable;
    const stop_profile = cuda.lookup(ProfilerFn, "cuProfilerStop") orelse return error.ProfilerUnavailable;
    if (profile) _ = start_profile();
    var samples: [101]f64 = undefined;
    for (&samples) |*sample| {
        const start: std.Io.Timestamp = .now(init.io, .awake);
        runner.run(init.io, .{buffers}, .{&output}, .{ .wait = true });
        sample.* = @as(f64, @floatFromInt(start.untilNow(init.io, .awake).toNanoseconds())) / 1000;
        output.deinit();
    }
    if (profile) _ = stop_profile();
    std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
    std.debug.print("BF16_MOE backend={s} concentrated={} tokens={d} topk=16 local_experts=256 global_experts=512 hidden=1536 intermediate=1536 p50_us={d:.3} p90_us={d:.3} timing=synchronized_invocation samples=101\n", .{ @tagName(backend), concentrated, tokens, samples[50], samples[90] });
}

fn forward(a: Inputs, backend: zml.moe.Backend) zml.Tensor {
    const routing: zml.moe.LocalRouting = .{ .ids = a.ids, .weights = a.weights, .global_num_experts = 256, .local_num_experts = 256 };
    const options: zml.moe.Options = .{ .activation = .{ .swiglu = .{ .limit = 10 } }, .quantize_input = false, .routing_weight_placement = .after_down };
    const gate_up: zml.nn.Linear = .{ .weight = a.w1, .tag = "in" };
    const down: zml.nn.Linear = .{ .weight = a.w2, .tag = "in" };
    return switch (backend) {
        .cute => zml.moe.cute.fusedExperts(a.x, routing, gate_up, down, options),
        .triton => zml.moe.triton.fusedExperts(a.x, routing, gate_up, down, options),
        else => unreachable,
    };
}

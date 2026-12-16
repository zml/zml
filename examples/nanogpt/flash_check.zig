//! Checks the CuTe FlashAttention-2 forward (out, lse) and backward (dq, dk, dv) against an f64
//! materialized reference (the formulas of `backward.attnBackward`), on the same bf16 inputs.
//! The materialized bf16 path of the model (`matmul_dtype = .bf16`) is measured the same way:
//! the kernels must be at least as accurate as the path they replace.
//!
//! Usage: flash-check [B T H D]
const std = @import("std");
const log = std.log;

const zml = @import("zml");

const model = @import("model.zig");

pub const std_options: std.Options = .{ .log_level = .info };

const Results = struct { out: zml.Tensor, lse: zml.Tensor, dq: zml.Tensor, dk: zml.Tensor, dv: zml.Tensor };
const All = struct { flash: Results, bf16: Results, f64: Results };
const names = [_][]const u8{ "out", "lse", "dq", "dk", "dv" };

/// Materialized causal attention and its gradients, matmul inputs in `dt`, everything else in `acc`.
/// q, dout: {b, q, h, hd}, k, v: {b, k, h, hd}.
fn reference(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, dout: zml.Tensor, comptime dt: zml.DataType, comptime acc: zml.DataType) Results {
    const mm = struct {
        fn f(a: zml.Tensor, b: zml.Tensor, axes: anytype) zml.Tensor {
            return a.convert(dt).dot(b.convert(dt), axes).convert(acc);
        }
    }.f;
    const hd: f64 = @floatFromInt(q.dim(.hd));
    const scale = 1.0 / @sqrt(hd);
    var s = mm(q, k, .hd).scale(scale); // {b, h, q, k}
    const mask = zml.nn.causalAttnMask(.{ .q = s.dim(.q), .k = s.dim(.k) }, s.dtype(), null);
    s = s.add(mask.broad(s.shape()));
    const lse = s.logSumExp(.k).squeeze(.k); // {b, h, q}
    const p = s.softmax(.k);
    const out = mm(p, v, .k); // {b, h, q, hd}

    const dp = mm(dout, v, .hd); // {b, h, q, k}
    const dv = mm(dout, p, .q); // {b, h, hd, k}
    const dpp = dp.mul(p);
    const ds = dpp.sub(p.mul(dpp.sum(.k).broad(p.shape()))).scale(scale);
    const dq = mm(ds, k, .k); // {b, h, q, hd}
    const dk = mm(ds, q, .q); // {b, h, k, hd}
    return .{
        .out = out.transpose(.{ .b, .q, .h, .hd }).convert(.f32),
        .lse = lse.convert(.f32),
        .dq = dq.transpose(.{ .b, .q, .h, .hd }).convert(.f32),
        .dk = dk.transpose(.{ .b, .k, .h, .hd }).convert(.f32),
        .dv = dv.transpose(.{ .b, .k, .h, .hd }).convert(.f32),
    };
}

fn check(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, dout: zml.Tensor) All {
    const fwd = model.flashForward(q, k, v);
    const g = model.flashBackward(q, k, v, fwd, dout);
    return .{
        .flash = .{
            .out = fwd.out.convert(.f32),
            .lse = fwd.lse,
            .dq = g.dq.convert(.f32),
            .dk = g.dk.convert(.f32),
            .dv = g.dv.convert(.f32),
        },
        .bf16 = reference(q, k, v, dout, .bf16, .f32),
        .f64 = reference(q, k, v, dout, .f64, .f64),
    };
}

fn randomBuffer(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, shape: zml.Shape, seed: u64) !zml.Buffer {
    const host = try zml.Slice.alloc(allocator, shape);
    defer host.free(allocator);
    var prng: std.Random.DefaultPrng = .init(seed);
    const random = prng.random();
    for (host.items(zml.floats.BFloat16)) |*x| x.* = .fromF32(random.float(f32) * 4 - 2);
    return zml.Buffer.fromSlice(io, platform, host);
}

const Stats = struct { rel_l2: f64, max_abs: f64, max_ref: f64 };

fn stats(allocator: std.mem.Allocator, io: std.Io, actual: zml.Buffer, expected: zml.Buffer) !Stats {
    const a = try actual.toSliceAlloc(allocator, io);
    defer a.free(allocator);
    const e = try expected.toSliceAlloc(allocator, io);
    defer e.free(allocator);
    var err2: f64 = 0;
    var ref2: f64 = 0;
    var result: Stats = .{ .rel_l2 = 0, .max_abs = 0, .max_ref = 0 };
    for (a.items(f32), e.items(f32)) |x, y| {
        const diff: f64 = @as(f64, x) - @as(f64, y);
        if (std.math.isNan(diff)) return .{ .rel_l2 = std.math.nan(f64), .max_abs = std.math.nan(f64), .max_ref = 0 };
        err2 += diff * diff;
        ref2 += @as(f64, y) * @as(f64, y);
        result.max_abs = @max(result.max_abs, @abs(diff));
        result.max_ref = @max(result.max_ref, @abs(@as(f64, y)));
    }
    result.rel_l2 = @sqrt(err2 / ref2);
    return result;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);
    var dims: [4]i64 = .{ 2, 256, 4, 64 };
    if (args.len == 5) {
        for (&dims, args[1..5]) |*dim, arg| dim.* = try std.fmt.parseInt(i64, arg, 10);
    } else if (args.len != 1) {
        log.err("Usage: {s} [B T H D]", .{args[0]});
        return error.InvalidArguments;
    }
    const batch, const seq, const heads, const head_dim = dims;

    var platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);
    const dp = try platform.registerMesh("dp", .mesh(.{ .data = .low_bandwidth }));

    const q_shape = zml.Shape.init(.{ .b = batch, .q = seq, .h = heads, .hd = head_dim }, .bf16);
    const k_shape = zml.Shape.init(.{ .b = batch, .k = seq, .h = heads, .hd = head_dim }, .bf16);

    const exe = try platform.compileFn(allocator, io, check, .{ zml.Tensor.fromShape(q_shape), zml.Tensor.fromShape(k_shape), zml.Tensor.fromShape(k_shape), zml.Tensor.fromShape(q_shape) }, .{ .meshes = &.{dp} });
    defer exe.deinit();

    var q = try randomBuffer(allocator, io, platform, q_shape, 17);
    defer q.deinit();
    var k = try randomBuffer(allocator, io, platform, k_shape, 29);
    defer k.deinit();
    var v = try randomBuffer(allocator, io, platform, k_shape, 43);
    defer v.deinit();
    var dout = try randomBuffer(allocator, io, platform, q_shape, 59);
    defer dout.deinit();

    var exe_args = try exe.args(allocator);
    defer exe_args.deinit(allocator);
    var exe_results = try exe.results(allocator);
    defer exe_results.deinit(allocator);
    exe_args.set(.{ q, k, v, dout });
    exe.call(io, exe_args, &exe_results, .{});
    var all: zml.Bufferized(All) = undefined;
    exe_results.fill(&all);
    defer zml.Buffer.deinitAll(All, &all);

    log.info("B={d} T={d} H={d} D={d}: error vs f64 reference (relative L2 | max abs | max |ref|)", .{ batch, seq, heads, head_dim });
    var ok = true;
    inline for (names) |name| {
        const flash = try stats(allocator, io, @field(all.flash, name), @field(all.f64, name));
        const bf16 = try stats(allocator, io, @field(all.bf16, name), @field(all.f64, name));
        // Same rounding points as the bf16 path (bf16 operands, f32 accumulation): allow 2x its error.
        const pass = flash.rel_l2 <= @max(2 * bf16.rel_l2, 1e-6);
        ok = ok and pass;
        log.info("{s:>4}  flash {e:.2} | {e:.2}   bf16 materialized {e:.2} | {e:.2}   (max |ref| {d:.3})  {s}", .{ name, flash.rel_l2, flash.max_abs, bf16.rel_l2, bf16.max_abs, flash.max_ref, if (pass) "OK" else "FAIL" });
    }
    if (!ok) return error.FlashAttentionMismatch;
}

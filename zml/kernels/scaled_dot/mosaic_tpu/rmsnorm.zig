//! Fused single-pass Mosaic TPU RMSNorm and Residual-Add + RMSNorm kernels with
//! zero-copy layer indexing over stacked `f32[L_pad, D]` weights (`L_pad % 8 == 0`).
//!
//! Eliminates two-pass HBM RMSNorm fusions, `T(16,128) -> T(8,128)` layout re-tiling
//! copies after residual adds, and hundreds of per-layer PJRT norm parameter handles.
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const stdx = @import("stdx");
const zml = @import("zml/core");
const mtt_kernel = zml.kernel.mosaic_tpu;
const Tensor = zml.Tensor;

pub const Cfg = struct {
    rows_pad: i64,
    hidden_dim: i64,
    num_layers_pad: i64,
    eps_bits: u32,
};

fn validateCfg(cfg: Cfg) void {
    std.debug.assert(cfg.rows_pad >= 16 and @mod(cfg.rows_pad, 16) == 0);
    std.debug.assert(cfg.hidden_dim >= 128 and @mod(cfg.hidden_dim, 128) == 0);
    std.debug.assert(cfg.num_layers_pad >= 8 and @mod(cfg.num_layers_pad, 8) == 0);
}

fn runImpl(comptime has_delta: bool, b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    validateCfg(cfg);

    const Spec = mtt.ArgSpec.Kind;
    const Args = struct {
        layer_idx: mtt.Value,
        x: mtt.Value,
        delta: ?mtt.Value = null,
        gamma: mtt.Value,
        res_out: ?mtt.Value = null,
        norm_out: mtt.Value,
        g_buf: mtt.Value,
        g_sem: mtt.Value,
    };

    const a: Args = if (has_delta) blk: {
        const d = try b.declareArgsOpts(.{
            .layer_idx = Spec{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .x = Spec{ .ref = .{ .shape = &.{ cfg.rows_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
            .delta = Spec{ .ref = .{ .shape = &.{ cfg.rows_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
            .gamma = Spec{ .ref = .{ .shape = &.{ cfg.num_layers_pad, cfg.hidden_dim }, .dtype = .f32, .memory_space = .hbm } },
            .res_out = Spec{ .ref = .{ .shape = &.{ cfg.rows_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
            .norm_out = Spec{ .ref = .{ .shape = &.{ cfg.rows_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
            .g_buf = Spec{ .ref = .{ .shape = &.{ 8, cfg.hidden_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
            .g_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
        }, &.{}, .{
            .core_type = .tc,
            .dimension_semantics = &.{},
            .scalar_prefetch = 1,
            .scratch_operands = 2,
        });
        break :blk .{
            .layer_idx = d.layer_idx,
            .x = d.x,
            .delta = d.delta,
            .gamma = d.gamma,
            .res_out = d.res_out,
            .norm_out = d.norm_out,
            .g_buf = d.g_buf,
            .g_sem = d.g_sem,
        };
    } else blk: {
        const d = try b.declareArgsOpts(.{
            .layer_idx = Spec{ .ref = .{ .shape = &.{1}, .dtype = .i32, .memory_space = .smem, .role = .scalar_prefetch } },
            .x = Spec{ .ref = .{ .shape = &.{ cfg.rows_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem } },
            .gamma = Spec{ .ref = .{ .shape = &.{ cfg.num_layers_pad, cfg.hidden_dim }, .dtype = .f32, .memory_space = .hbm } },
            .norm_out = Spec{ .ref = .{ .shape = &.{ cfg.rows_pad, cfg.hidden_dim }, .dtype = .bf16, .memory_space = .vmem, .role = .output } },
            .g_buf = Spec{ .ref = .{ .shape = &.{ 8, cfg.hidden_dim }, .dtype = .f32, .memory_space = .vmem, .role = .scratch } },
            .g_sem = .{ .sem_array = .{ .shape = &.{1}, .kind = .dma } },
        }, &.{}, .{
            .core_type = .tc,
            .dimension_semantics = &.{},
            .scalar_prefetch = 1,
            .scratch_operands = 2,
        });
        break :blk .{
            .layer_idx = d.layer_idx,
            .x = d.x,
            .gamma = d.gamma,
            .norm_out = d.norm_out,
            .g_buf = d.g_buf,
            .g_sem = d.g_sem,
        };
    };

    const c0 = b.constant(.i32, 0);
    const c8 = b.constant(.i32, 8);
    const c0_idx = b.constIndex(0);
    const li = b.scalarLoad(a.layer_idx, &.{c0_idx});
    const row_base = b.assumeMultiple(b.muli(b.divsi(li, c8), c8), 8);
    const sub = b.remsi(li, c8);

    // Enqueue 8-row gamma slab DMA immediately so it overlaps with Pass 1 sum-of-squares.
    const g_src = b.memRefSlice(a.gamma, &.{ row_base, c0 }, &.{ 8, cfg.hidden_dim }, &.{});
    const g_sem0 = b.semAt(a.g_sem, &.{c0});
    b.enqueueDma(g_src, a.g_buf, g_sem0, .{});

    const cols_128: usize = @intCast(@divExact(cfg.hidden_dim, 128));
    const t_tiles: usize = @intCast(@divExact(cfg.rows_pad, 16));
    const eps: f32 = @bitCast(cfg.eps_bits);
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(cfg.hidden_dim));
    const inv_d_vec = b.splat(inv_d, &.{ 16, 128 }, .f32);
    const eps_vec = b.splat(eps, &.{ 16, 128 }, .f32);
    const sub_idx_8x128 = b.splat(sub, &.{ 8, 128 }, .i32);
    const src2 = if (has_delta) a.res_out.? else a.x;

    const emitTile = struct {
        fn run(
            bb: *mtt.Builder,
            args: Args,
            t0_idx: mtt.Value,
            cols: usize,
            inv_d_v: mtt.Value,
            eps_v: mtt.Value,
            sub_idx: mtt.Value,
            src2_ref: mtt.Value,
            c0_i: mtt.Value,
            wait_gamma: bool,
            g_sem_v: mtt.Value,
            g_src_v: mtt.Value,
        ) void {
            var sum_sq = bb.zeros(&.{ 16, 128 }, .f32);
            for (0..cols) |ci| {
                const c_idx = bb.constIndex(@as(i64, @intCast(ci)) * 128);
                var xv = bb.vectorLoadShape(args.x, &.{ t0_idx, c_idx }, &.{ 16, 128 }).to(.f32);
                if (has_delta) {
                    const dv = bb.vectorLoadShape(args.delta.?, &.{ t0_idx, c_idx }, &.{ 16, 128 }).to(.f32);
                    xv = bb.addf(xv, dv);
                    bb.vectorStoreAt(args.res_out.?, xv.to(.bf16), &.{ t0_idx, c_idx });
                }
                sum_sq = bb.addf(sum_sq, bb.mulf(xv, xv));
            }
            const sum_1d = bb.multiReduction(.add, sum_sq, bb.zeros(&.{16}, .f32), &.{1});
            const sum_128 = bb.broadcastTo(bb.shapeCast(sum_1d, &.{ 16, 1 }), &.{ 16, 128 });
            const inv_rms = bb.rsqrt(bb.addf(bb.mulf(sum_128, inv_d_v), eps_v));

            if (wait_gamma) {
                bb.waitDma2(g_sem_v, g_src_v, args.g_buf, .{});
            }

            for (0..cols) |ci| {
                const c_idx = bb.constIndex(@as(i64, @intCast(ci)) * 128);
                const xv = bb.vectorLoadShape(src2_ref, &.{ t0_idx, c_idx }, &.{ 16, 128 }).to(.f32);
                const g8 = bb.vectorLoadShape(args.g_buf, &.{ c0_i, c_idx }, &.{ 8, 128 });
                const g_row8 = bb.dynamicGather(g8, sub_idx, &.{0});
                const g_16 = bb.concatenate(&.{ g_row8, g_row8 }, 0);
                const normed = bb.mulf(bb.mulf(xv, inv_rms), g_16).to(.bf16);
                bb.vectorStoreAt(args.norm_out, normed, &.{ t0_idx, c_idx });
            }
        }
    }.run;

    if (t_tiles <= 4) {
        for (0..t_tiles) |tt| {
            const t0_idx = b.constIndex(@as(i64, @intCast(tt)) * 16);
            emitTile(b, a, t0_idx, cols_128, inv_d_vec, eps_vec, sub_idx_8x128, src2, c0_idx, tt == 0, g_sem0, g_src);
        }
    } else {
        // Tile 0 overlaps Pass 1 with the gamma DMA, then remaining tiles loop dynamically.
        emitTile(b, a, c0_idx, cols_128, inv_d_vec, eps_vec, sub_idx_8x128, src2, c0_idx, true, g_sem0, g_src);
        var t_lp = b.openFor(b.constant(.i32, 16), b.constant(.i32, cfg.rows_pad), b.constant(.i32, 16), .{});
        {
            emitTile(b, a, b.toIndex(t_lp.iv), cols_128, inv_d_vec, eps_vec, sub_idx_8x128, src2, c0_idx, false, g_sem0, g_src);
            t_lp.close();
        }
    }
}

fn runRmsNorm(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(false, b, cfg);
}

fn runAddRmsNorm(b: *mtt.Builder, cfg: Cfg) mtt.FinishError!void {
    return runImpl(true, b, cfg);
}

pub const RmsNormLayerKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "rmsnorm_layer",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "layer_idx", "x", "gamma" },
    .outputs = &.{"norm_out"},
    .run = runRmsNorm,
});

pub const AddRmsNormLayerKernel = mtt_kernel.Kernel(Cfg, .{
    .name = "add_rmsnorm_layer",
    .target_serde_version = mtt_kernel.serde_version,
    .inputs = &.{ "layer_idx", "x", "delta", "gamma" },
    .outputs = &.{ "res_out", "norm_out" },
    .run = runAddRmsNorm,
});

fn fallbackRmsNorm(x: Tensor, gamma_stacked: Tensor, layer_idx: usize, eps: f32) Tensor {
    const w = gamma_stacked.slice(0, .single(@intCast(layer_idx))).withTags(.{x.shape().tag(1)});
    const x_f32 = x.convert(.f32);
    const inv_rms = x_f32.powByConst(2).mean(1).addConstant(eps).rsqrt();
    return x_f32.mul(inv_rms.broad(x_f32.shape())).mul(w.convert(.f32).broad(x_f32.shape())).convert(x.dtype());
}

fn isSharded2d(sh: zml.Shape) bool {
    return sh.partition(0).isSharded() or sh.partition(1).isSharded();
}

fn canUseKernel(x: Tensor, gamma_stacked: Tensor) bool {
    const compiler = zml.Compiler.current();
    if (compiler.platform.target != .tpu) return false;
    if (x.rank() != 2 or gamma_stacked.rank() != 2) return false;
    if (x.dtype() != .bf16 or gamma_stacked.dtype() != .f32) return false;
    if (x.dim(0) < 1 or x.dim(0) > 256) return false;
    if (x.dim(1) < 128 or @mod(x.dim(1), 128) != 0) return false;
    if (gamma_stacked.dim(1) != x.dim(1)) return false;
    if (gamma_stacked.dim(0) < 8 or @mod(gamma_stacked.dim(0), 8) != 0) return false;
    if (isSharded2d(x.shape()) or isSharded2d(gamma_stacked.shape())) return false;
    return true;
}

/// Zero-copy layer-indexed RMSNorm on TPU (`bf16[T, D]`, `T <= 64`, `gamma: f32[L_pad, D]`),
/// with automatic fallback for prefill (`T > 64`) or non-TPU targets.
pub fn forwardLayer(x: Tensor, gamma_stacked: Tensor, layer_idx: usize, eps: f32) Tensor {
    if (!canUseKernel(x, gamma_stacked)) return fallbackRmsNorm(x, gamma_stacked, layer_idx, eps);

    const rows = x.dim(0);
    const hidden_dim = x.dim(1);
    const rows_pad = std.mem.alignForward(i64, rows, 16);
    const x_named = x.withTags(.{ .t, .d });
    const x_pad = if (rows_pad > rows)
        x_named.pad(0, .{ .t = Tensor.Pad{ .high = rows_pad - rows } })
    else
        x_named;
    const out_pad = RmsNormLayerKernel.call(.{
        .layer_idx = Tensor.scalar(@as(i32, @intCast(layer_idx)), .i32).reshape(.{1}),
        .x = x_pad,
        .gamma = gamma_stacked.withTags(.{ .layer, .d }),
    }, .{
        .norm_out = zml.Shape.init(.{ .t = rows_pad, .d = hidden_dim }, .bf16),
    }, .{
        .cfg = .{
            .rows_pad = rows_pad,
            .hidden_dim = hidden_dim,
            .num_layers_pad = gamma_stacked.dim(0),
            .eps_bits = @bitCast(eps),
        },
        .extras = .{
            .input_memory_spaces = &.{ null, null, .hbm },
            .output_memory_spaces = &.{},
            .disable_bounds_checks = true,
        },
    }).norm_out;
    const trimmed = if (rows_pad > rows) out_pad.slice(.t, .{ .end = rows }) else out_pad;
    return trimmed.withTags(x.shape().tags());
}

/// Fused zero-copy layer-indexed `res = residual + delta; norm = rmsNorm(res, gamma[layer_idx], eps)`.
pub fn forwardAddLayer(residual: Tensor, delta: Tensor, gamma_stacked: Tensor, layer_idx: usize, eps: f32) struct { Tensor, Tensor } {
    if (!canUseKernel(residual, gamma_stacked) or delta.dtype() != .bf16 or isSharded2d(delta.shape())) {
        const res = residual.add(delta);
        return .{ res, fallbackRmsNorm(res, gamma_stacked, layer_idx, eps) };
    }

    const rows = residual.dim(0);
    const hidden_dim = residual.dim(1);
    const rows_pad = std.mem.alignForward(i64, rows, 16);
    const res_named = residual.withTags(.{ .t, .d });
    const del_named = delta.withTags(.{ .t, .d });
    const res_pad = if (rows_pad > rows)
        res_named.pad(0, .{ .t = Tensor.Pad{ .high = rows_pad - rows } })
    else
        res_named;
    const del_pad = if (rows_pad > rows)
        del_named.pad(0, .{ .t = Tensor.Pad{ .high = rows_pad - rows } })
    else
        del_named;

    const out = AddRmsNormLayerKernel.call(.{
        .layer_idx = Tensor.scalar(@as(i32, @intCast(layer_idx)), .i32).reshape(.{1}),
        .x = res_pad,
        .delta = del_pad,
        .gamma = gamma_stacked.withTags(.{ .layer, .d }),
    }, .{
        .res_out = zml.Shape.init(.{ .t = rows_pad, .d = hidden_dim }, .bf16),
        .norm_out = zml.Shape.init(.{ .t = rows_pad, .d = hidden_dim }, .bf16),
    }, .{
        .cfg = .{
            .rows_pad = rows_pad,
            .hidden_dim = hidden_dim,
            .num_layers_pad = gamma_stacked.dim(0),
            .eps_bits = @bitCast(eps),
        },
        .extras = .{
            .input_memory_spaces = &.{ null, null, null, .hbm },
            .output_memory_spaces = &.{},
            .disable_bounds_checks = true,
        },
    });
    const res_trim = if (rows_pad > rows) out.res_out.slice(.t, .{ .end = rows }) else out.res_out;
    const norm_trim = if (rows_pad > rows) out.norm_out.slice(.t, .{ .end = rows }) else out.norm_out;
    return .{
        res_trim.withTags(residual.shape().tags()),
        norm_trim.withTags(residual.shape().tags()),
    };
}

test "TPU RmsNormLayerKernel and AddRmsNormLayerKernel match FP32 reference" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (platform.target != .tpu) return error.SkipZigTest;

    const L_pad: usize = 16;
    const D: usize = 512;
    const eps: f32 = 1e-5;

    var prng = std.Random.DefaultPrng.init(0x524d534e);
    const rand = prng.random();

    const g_host = try zml.Slice.alloc(allocator, .init(.{ .layer = L_pad, .d = D }, .f32));
    defer g_host.free(allocator);
    for (g_host.items(f32)) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
    var g_buf = try zml.Buffer.fromSlice(io, platform, g_host);
    defer g_buf.deinit();

    inline for (.{ 1, 16 }) |T| {
        const x_host = try zml.Slice.alloc(allocator, .init(.{ .b = T, .d = D }, .bf16));
        defer x_host.free(allocator);
        const d_host = try zml.Slice.alloc(allocator, .init(.{ .b = T, .d = D }, .bf16));
        defer d_host.free(allocator);
        for (x_host.items(zml.floats.BFloat16)) |*v| v.* = .fromF32((rand.float(f32) - 0.5) * 3.0);
        for (d_host.items(zml.floats.BFloat16)) |*v| v.* = .fromF32((rand.float(f32) - 0.5) * 3.0);

        var x_buf = try zml.Buffer.fromSlice(io, platform, x_host);
        defer x_buf.deinit();
        var d_buf = try zml.Buffer.fromSlice(io, platform, d_host);
        defer d_buf.deinit();

        const Out = struct { n0: Tensor, r1: Tensor, n1: Tensor };
        const Fn = struct {
            fn f(x: Tensor, delta: Tensor, gamma: Tensor) Out {
                const n0 = forwardLayer(x, gamma, 3, eps);
                const r1, const n1 = forwardAddLayer(x, delta, gamma, 11, eps);
                return .{ .n0 = n0, .r1 = r1, .n1 = n1 };
            }
        };
        var exe = try platform.compileFn(allocator, io, Fn.f, .{
            Tensor.fromShape(x_host.shape),
            Tensor.fromShape(d_host.shape),
            Tensor.fromShape(g_host.shape),
        }, .{});
        defer exe.deinit();
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var out_b: zml.Bufferized(Out) = undefined;
        runner.run(io, .{ x_buf, d_buf, g_buf }, .{&out_b}, .{ .wait = true });
        defer out_b.n0.deinit();
        defer out_b.r1.deinit();
        defer out_b.n1.deinit();

        const n0_h = try out_b.n0.toSliceAlloc(allocator, io);
        defer n0_h.free(allocator);
        const r1_h = try out_b.r1.toSliceAlloc(allocator, io);
        defer r1_h.free(allocator);
        const n1_h = try out_b.n1.toSliceAlloc(allocator, io);
        defer n1_h.free(allocator);

        const xv = x_host.items(zml.floats.BFloat16);
        const dv = d_host.items(zml.floats.BFloat16);
        const gv = g_host.items(f32);
        const n0v = n0_h.items(zml.floats.BFloat16);
        const r1v = r1_h.items(zml.floats.BFloat16);
        const n1v = n1_h.items(zml.floats.BFloat16);

        for (0..T) |t| {
            var ss0: f32 = 0;
            var ss1: f32 = 0;
            for (0..D) |c| {
                const a0 = xv[t * D + c].toF32();
                const a1 = a0 + dv[t * D + c].toF32();
                ss0 += a0 * a0;
                ss1 += a1 * a1;
            }
            const ir0 = 1.0 / @sqrt(ss0 / @as(f32, @floatFromInt(D)) + eps);
            const ir1 = 1.0 / @sqrt(ss1 / @as(f32, @floatFromInt(D)) + eps);
            for (0..D) |c| {
                const a0 = xv[t * D + c].toF32();
                const a1 = a0 + dv[t * D + c].toF32();
                const exp_n0 = a0 * ir0 * gv[3 * D + c];
                const exp_n1 = a1 * ir1 * gv[11 * D + c];
                try std.testing.expectApproxEqAbs(exp_n0, n0v[t * D + c].toF32(), 3e-2);
                try std.testing.expectApproxEqAbs(a1, r1v[t * D + c].toF32(), 3e-2);
                try std.testing.expectApproxEqAbs(exp_n1, n1v[t * D + c].toF32(), 3e-2);
            }
        }
    }
}

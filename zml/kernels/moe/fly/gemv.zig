//! Wave-parameterized FlyDSL decode GEMV, Hyper-Connection, and gated RMSNorm
//! kernels optimized for RDNA4 (`gfx1201`, wave32) while staying compatible
//! with CDNA (`wave64`).
//!
//! All kernels use 128-bit (`bf16x8`) or 64-bit (`bf16x4`) vectorized loads,
//! butterfly `shuffleXor` wave reductions, and explicit SSA accumulators so
//! there are no register allocas across control flow.
const std = @import("std");

const zml = @import("zml/core");
const fly = zml.kernel.fly;
const Builder = fly.Builder;
const Value = fly.Value;

fn loadVec(b: *Builder, ptr: Value, offset: Value, comptime dtype: fly.DType, comptime count: i64) Value {
    const atom = b.copyAtom(.{ .universal = @intCast(count * @as(i64, dtype.bitWidth())) }, dtype);
    return b.copyAtomLoad(atom, ptr.addOffset(offset).view(fly.L(count, 1)));
}

fn storeVec(b: *Builder, ptr: Value, offset: Value, vec: Value, comptime dtype: fly.DType, comptime count: i64) void {
    const atom = b.copyAtom(.{ .universal = @intCast(count * @as(i64, dtype.bitWidth())) }, dtype);
    b.copyAtomStore(atom, vec, ptr.addOffset(offset).view(fly.L(count, 1)));
}

fn waveReduceAdd(v: Value, wave_size: i32) Value {
    return switch (wave_size) {
        32 => v.waveReduce(.add, 32),
        64 => v.waveReduce(.add, 64),
        else => std.debug.panic("gemv: unsupported wave_size {d}", .{wave_size}),
    };
}

fn expNegScalar(b: *Builder, x: Value) Value {
    // Hardware `v_exp_f32` via exp2(-x * log2(e)); GPUToROCDL lowers scalar math.exp2 directly.
    const neg_log2e = b.constant(.f32, -1.4426950408889634);
    return b.exp2(x.mul(neg_log2e));
}

fn sigmoidF32(b: *Builder, x: Value) Value {
    const one = b.constant(.f32, 1.0);
    const n = x.vectorLen();
    if (n == 1) {
        return one.div(expNegScalar(b, x).add(one));
    }
    var out = b.constant(.f32, 0.0).splat(n);
    for (0..@intCast(n)) |i| {
        const s = x.extract(@intCast(i));
        const sig = one.div(expNegScalar(b, s).add(one));
        out = out.insert(@intCast(i), sig);
    }
    return out;
}

/// BF16 dot-product accumulation for `vector<V x bf16>` (`V` even), using
/// native `v_dot2_f32_bf16` when `use_fdot2` is true and portable F32 FMA otherwise.
fn dotBf16Vec(b: *Builder, x_bf16: Value, w_bf16: Value, acc0: Value, acc1: Value, comptime V: i64, use_fdot2: bool) [2]Value {
    comptime std.debug.assert(V == 4 or V == 8);
    var a0 = acc0;
    var a1 = acc1;
    inline for (0..@divExact(V, 2)) |pair| {
        const idx0: i64 = @intCast(pair * 2);
        const idx1: i64 = idx0 + 1;
        const xp = x_bf16.shuffleVector(x_bf16, &.{ idx0, idx1 });
        const wp = w_bf16.shuffleVector(w_bf16, &.{ idx0, idx1 });
        if ((pair & 1) == 0) {
            a0 = b.dot2Bf16Compat(wp, xp, a0, use_fdot2);
        } else {
            a1 = b.dot2Bf16Compat(wp, xp, a1, use_fdot2);
        }
    }
    return .{ a0, a1 };
}

/// Vectorized BF16 decode GEMV: `out[tok, n] = sum_k x[tok, k] * w[n, k]`.
///
/// Supports both multi-row-per-CTA (`waves_per_row == 1`, zero LDS) and
/// collaborative row streaming (`waves_per_row > 1`, where `waves_per_row`
/// wave32s collaborate on one contiguous 4 KB row burst with a tiny LDS merge).
pub const Bf16Gemv = struct {
    pub const Cfg = struct {
        n: i64,
        k: i64,
        out_dtype: fly.DType = .bf16,
        rows_per_wave: i64 = 1,
        waves_per_cta: i64 = 4,
        waves_per_row: i64 = 1,
        wave_size: i32 = 32,
        vec_elems: i64 = 8,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_bf16_gemv",
        .inputs = &.{ "x", "w" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        std.debug.assert(cfg.vec_elems == 8 or cfg.vec_elems == 4);
        b.setFastMath(true);
        const a = Kernel.args(b);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);
        const bid_x = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);

        const x_ptr = a.x.emitIter();
        const w_ptr = a.w.emitIter();
        const out_ptr = a.out.emitIter();
        const x_base = tok.mul(cfg.k);

        // Collaborative multi-wave-per-row path (1 row per CTA, full 4 KB contiguous burst).
        if (cfg.waves_per_row > 1) {
            std.debug.assert(cfg.waves_per_row == cfg.waves_per_cta and cfg.rows_per_wave == 1);
            const threads = cfg.waves_per_row * wave_sz;
            const elems_per_step = threads * cfg.vec_elems;
            std.debug.assert(cfg.k > 0 and @rem(cfg.k, elems_per_step) == 0);
            const k_steps = @divExact(cfg.k, elems_per_step);
            const w_base = bid_x.mul(cfg.k);

            switch (cfg.vec_elems) {
                inline 8, 4 => |V| {
                    var acc0 = b.constant(.f32, 0.0);
                    var acc1 = b.constant(.f32, 0.0);
                    if (k_steps <= 8) {
                        for (0..@intCast(k_steps)) |s| {
                            const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                            const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                            const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                            const d = dotBf16Vec(b, xv, wv, acc0, acc1, V, cfg.use_fdot2);
                            acc0 = d[0];
                            acc1 = d[1];
                        }
                    } else {
                        var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, k_steps), b.constant(.i64, 1), .{ acc0, acc1 });
                        {
                            const off = loop.iv.mul(elems_per_step).add(tid.mul(V));
                            const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                            const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                            const d = dotBf16Vec(b, xv, wv, loop.carried[0], loop.carried[1], V, cfg.use_fdot2);
                            loop.yield(.{ d[0], d[1] });
                        }
                        acc0 = loop.results[0];
                        acc1 = loop.results[1];
                    }

                    const wave_sum = waveReduceAdd(acc0.add(acc1), cfg.wave_size);
                    const scratch = b.sharedArray(.f32, cfg.waves_per_row, 16);
                    var wleader = b.openIf(lane.eq(0));
                    {
                        scratch.set(wave_id, wave_sum);
                        wleader.close();
                    }
                    b.barrier();
                    var is_tid0 = b.openIf(tid.eq(0));
                    {
                        var total = scratch.at(0);
                        for (1..@intCast(cfg.waves_per_row)) |w| {
                            total = total.add(scratch.at(@as(i64, @intCast(w))));
                        }
                        out_ptr.addOffset(tok.mul(cfg.n).add(bid_x)).ptrStore(total.to(cfg.out_dtype));
                        is_tid0.close();
                    }
                },
                else => unreachable,
            }
            return;
        }

        const elems_per_step = wave_sz * cfg.vec_elems;
        std.debug.assert(cfg.k > 0 and @rem(cfg.k, elems_per_step) == 0);
        std.debug.assert(cfg.rows_per_wave >= 1 and cfg.rows_per_wave <= 4);

        const row_base = bid_x.mul(cfg.waves_per_cta).add(wave_id).mul(cfg.rows_per_wave);
        const k_steps = @divExact(cfg.k, elems_per_step);

        switch (cfg.vec_elems) {
            inline 8, 4 => |V| {
                const lane_k = lane.mul(V);
                const fzero = b.constant(.f32, 0.0);

                switch (cfg.rows_per_wave) {
                    inline 1, 2, 4 => |R| {
                        var valid_base = b.openIf(row_base.lt(cfg.n));
                        {
                            var acc0: [R]Value = @splat(fzero);
                            var acc1: [R]Value = @splat(fzero);
                            var row_offs: [R]Value = undefined;
                            var row_valid: [R]Value = undefined;
                            inline for (0..R) |r| {
                                const row_r = row_base.add(@as(i64, @intCast(r)));
                                row_valid[r] = row_r.lt(cfg.n);
                                const safe_row = row_valid[r].select(row_r, b.constant(.i64, cfg.n - 1));
                                row_offs[r] = safe_row.mul(cfg.k);
                            }

                            if (k_steps <= 8) {
                                // Issue loads in 2-step batches to maximize GDDR6 MLP with low VGPR pressure.
                                for (0..@intCast(k_steps)) |step_u| {
                                    const k_off = lane_k.add(@as(i64, @intCast(step_u)) * elems_per_step);
                                    const x_v = loadVec(b, x_ptr, x_base.add(k_off), .bf16, V);
                                    inline for (0..R) |r| {
                                        const w_v = loadVec(b, w_ptr, row_offs[r].add(k_off), .bf16, V);
                                        const d = dotBf16Vec(b, x_v, w_v, acc0[r], acc1[r], V, cfg.use_fdot2);
                                        acc0[r] = d[0];
                                        acc1[r] = d[1];
                                    }
                                }
                            } else {
                                var inits: [2 * R]Value = undefined;
                                inline for (0..R) |r| {
                                    inits[2 * r] = acc0[r];
                                    inits[2 * r + 1] = acc1[r];
                                }
                                var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, k_steps), b.constant(.i64, 1), inits);
                                {
                                    const k_off = loop.iv.mul(elems_per_step).add(lane_k);
                                    const x_v = loadVec(b, x_ptr, x_base.add(k_off), .bf16, V);
                                    var next: [2 * R]Value = undefined;
                                    inline for (0..R) |r| {
                                        const w_v = loadVec(b, w_ptr, row_offs[r].add(k_off), .bf16, V);
                                        const d = dotBf16Vec(b, x_v, w_v, loop.carried[2 * r], loop.carried[2 * r + 1], V, cfg.use_fdot2);
                                        next[2 * r] = d[0];
                                        next[2 * r + 1] = d[1];
                                    }
                                    loop.yield(next);
                                }
                                inline for (0..R) |r| {
                                    acc0[r] = loop.results[2 * r];
                                    acc1[r] = loop.results[2 * r + 1];
                                }
                            }

                            var sums: [R]Value = undefined;
                            inline for (0..R) |r| {
                                sums[r] = waveReduceAdd(acc0[r].add(acc1[r]), cfg.wave_size);
                            }

                            var is_leader = b.openIf(lane.eq(0));
                            {
                                const out_base = tok.mul(cfg.n);
                                inline for (0..R) |r| {
                                    const row_r = row_base.add(@as(i64, @intCast(r)));
                                    if (r == 0) {
                                        out_ptr.addOffset(out_base.add(row_r)).ptrStore(sums[r].to(cfg.out_dtype));
                                    } else {
                                        var in_bounds = b.openIf(row_valid[r]);
                                        {
                                            out_ptr.addOffset(out_base.add(row_r)).ptrStore(sums[r].to(cfg.out_dtype));
                                            in_bounds.close();
                                        }
                                    }
                                }
                                is_leader.close();
                            }
                            valid_base.close();
                        }
                    },
                    else => unreachable,
                }
            },
            else => unreachable,
        }
    }
};

/// Dual BF16 decode GEMV sharing input `x`:
///   `out_a[tok, n_a] = sum_k x[tok, k] * w_a[n_a, k]`
///   `out_b[tok, n_b] = sum_k x[tok, k] * w_b[n_b, k]`
/// Merges two independent projections (e.g. QSA `qkv_proj` + `indexer.qk_proj`)
/// into a single collaborative row-streaming launch with zero weight repacking.
pub const Bf16GemvDual = struct {
    pub const Cfg = struct {
        n_a: i64,
        n_b: i64,
        k: i64,
        out_dtype: fly.DType = .bf16,
        waves_per_row: i64 = 4,
        wave_size: i32 = 32,
        vec_elems: i64 = 8,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_bf16_gemv_dual",
        .inputs = &.{ "x", "w_a", "w_b" },
        .outputs = &.{ "out_a", "out_b" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        const threads = cfg.waves_per_row * wave_sz;
        const elems_per_step = threads * cfg.vec_elems;
        std.debug.assert(cfg.k > 0 and @rem(cfg.k, elems_per_step) == 0);
        std.debug.assert(cfg.vec_elems == 8 or cfg.vec_elems == 4);
        const k_steps = @divExact(cfg.k, elems_per_step);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);
        const bid_x = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);

        const x_ptr = a.x.emitIter();
        const x_base = tok.mul(cfg.k);
        const scratch = b.sharedArray(.f32, cfg.waves_per_row, 16);

        switch (cfg.vec_elems) {
            inline 8, 4 => |V| {
                var is_a = b.openIfElse(bid_x.lt(cfg.n_a), .{});
                {
                    const w_ptr = a.w_a.emitIter();
                    const w_base = bid_x.mul(cfg.k);
                    var acc0 = b.constant(.f32, 0.0);
                    var acc1 = b.constant(.f32, 0.0);
                    for (0..@intCast(k_steps)) |s| {
                        const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                        const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                        const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                        const d = dotBf16Vec(b, xv, wv, acc0, acc1, V, cfg.use_fdot2);
                        acc0 = d[0];
                        acc1 = d[1];
                    }
                    const wave_sum = waveReduceAdd(acc0.add(acc1), cfg.wave_size);
                    var wl = b.openIf(lane.eq(0));
                    {
                        scratch.set(wave_id, wave_sum);
                        wl.close();
                    }
                    b.barrier();
                    var t0 = b.openIf(tid.eq(0));
                    {
                        var total = scratch.at(0);
                        for (1..@intCast(cfg.waves_per_row)) |w| total = total.add(scratch.at(@as(i64, @intCast(w))));
                        a.out_a.emitIter().addOffset(tok.mul(cfg.n_a).add(bid_x)).ptrStore(total.to(cfg.out_dtype));
                        t0.close();
                    }
                    is_a.elseBranch();
                }
                {
                    const row_b = bid_x.sub(cfg.n_a);
                    const w_ptr = a.w_b.emitIter();
                    const w_base = row_b.mul(cfg.k);
                    var acc0 = b.constant(.f32, 0.0);
                    var acc1 = b.constant(.f32, 0.0);
                    for (0..@intCast(k_steps)) |s| {
                        const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                        const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                        const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                        const d = dotBf16Vec(b, xv, wv, acc0, acc1, V, cfg.use_fdot2);
                        acc0 = d[0];
                        acc1 = d[1];
                    }
                    const wave_sum = waveReduceAdd(acc0.add(acc1), cfg.wave_size);
                    var wl = b.openIf(lane.eq(0));
                    {
                        scratch.set(wave_id, wave_sum);
                        wl.close();
                    }
                    b.barrier();
                    var t0 = b.openIf(tid.eq(0));
                    {
                        var total = scratch.at(0);
                        for (1..@intCast(cfg.waves_per_row)) |w| total = total.add(scratch.at(@as(i64, @intCast(w))));
                        a.out_b.emitIter().addOffset(tok.mul(cfg.n_b).add(row_b)).ptrStore(total.to(cfg.out_dtype));
                        t0.close();
                    }
                    is_a.close();
                }
            },
            else => unreachable,
        }
    }
};

/// Fused gated BF16 decode GEMV: `out = ((x * sigmoid(gate)).to(bf16)) @ W^T`.
///
/// Uses collaborative multi-wave row streaming (`waves_per_row = 4` for `k = 2048`)
/// so each thread computes only 16 `sigmoid` ops and streams a contiguous 4 KB row
/// burst with `dot2Bf16`.
pub const Bf16GemvGated = struct {
    pub const Cfg = struct {
        n: i64,
        k: i64,
        out_dtype: fly.DType = .bf16,
        waves_per_row: i64 = 4,
        wave_size: i32 = 32,
        vec_elems: i64 = 8,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_bf16_gemv_gated",
        .inputs = &.{ "x", "gate", "w" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        const threads = cfg.waves_per_row * wave_sz;
        const elems_per_step = threads * cfg.vec_elems;
        std.debug.assert(cfg.k > 0 and @rem(cfg.k, elems_per_step) == 0);
        std.debug.assert(cfg.vec_elems == 8 or cfg.vec_elems == 4);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);
        const row = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);

        const x_ptr = a.x.emitIter();
        const gate_ptr = a.gate.emitIter();
        const w_ptr = a.w.emitIter();
        const out_ptr = a.out.emitIter();
        const x_base = tok.mul(cfg.k);
        const w_base = row.mul(cfg.k);
        const k_steps = @divExact(cfg.k, elems_per_step);

        switch (cfg.vec_elems) {
            inline 8, 4 => |V| {
                var acc0 = b.constant(.f32, 0.0);
                var acc1 = b.constant(.f32, 0.0);
                if (k_steps <= 8) {
                    for (0..@intCast(k_steps)) |s| {
                        const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                        const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V).to(.f32);
                        const gv = loadVec(b, gate_ptr, x_base.add(off), .bf16, V).to(.f32);
                        const x_bf16 = xv.mul(sigmoidF32(b, gv)).to(.bf16);
                        const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                        const d = dotBf16Vec(b, x_bf16, wv, acc0, acc1, V, cfg.use_fdot2);
                        acc0 = d[0];
                        acc1 = d[1];
                    }
                } else {
                    var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, k_steps), b.constant(.i64, 1), .{ acc0, acc1 });
                    {
                        const off = loop.iv.mul(elems_per_step).add(tid.mul(V));
                        const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V).to(.f32);
                        const gv = loadVec(b, gate_ptr, x_base.add(off), .bf16, V).to(.f32);
                        const x_bf16 = xv.mul(sigmoidF32(b, gv)).to(.bf16);
                        const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                        const d = dotBf16Vec(b, x_bf16, wv, loop.carried[0], loop.carried[1], V, cfg.use_fdot2);
                        loop.yield(.{ d[0], d[1] });
                    }
                    acc0 = loop.results[0];
                    acc1 = loop.results[1];
                }

                const wave_sum = waveReduceAdd(acc0.add(acc1), cfg.wave_size);
                if (cfg.waves_per_row == 1) {
                    var is_leader = b.openIf(lane.eq(0));
                    {
                        out_ptr.addOffset(tok.mul(cfg.n).add(row)).ptrStore(wave_sum.to(cfg.out_dtype));
                        is_leader.close();
                    }
                } else {
                    const scratch = b.sharedArray(.f32, cfg.waves_per_row, 16);
                    var wleader = b.openIf(lane.eq(0));
                    {
                        scratch.set(wave_id, wave_sum);
                        wleader.close();
                    }
                    b.barrier();
                    var is_tid0 = b.openIf(tid.eq(0));
                    {
                        var total = scratch.at(0);
                        for (1..@intCast(cfg.waves_per_row)) |w| {
                            total = total.add(scratch.at(@as(i64, @intCast(w))));
                        }
                        out_ptr.addOffset(tok.mul(cfg.n).add(row)).ptrStore(total.to(cfg.out_dtype));
                        is_tid0.close();
                    }
                }
            },
            else => unreachable,
        }
    }
};

/// Fused Hyper-Connection combine + grouped RMSNorm (`weight + 1`).
/// Grid = `(num_tokens * hc_count, 1, 1)`.
///
/// For `d = 2048` and `256` threads (`8` wave32s), each thread owns exactly 8
/// contiguous BF16 elements (one 128-bit load/store per buffer, zero loops).
pub const HcCombineNorm = struct {
    pub const Cfg = struct {
        hc_count: i64,
        d: i64,
        eps: f32,
        has_combine: bool,
        waves_per_cta: i64 = 8,
        wave_size: i32 = 32,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_hc_combine_norm",
        .inputs = &.{ "residual", "value", "injection", "weight" },
        .outputs = &.{ "combined", "normalized" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const threads = cfg.waves_per_cta * @as(i64, cfg.wave_size);
        const V: i64 = 8;
        const elems_per_pass = threads * V;
        std.debug.assert(@rem(cfg.d, elems_per_pass) == 0);
        const passes = @divExact(cfg.d, elems_per_pass);
        std.debug.assert(passes <= 4);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const pid = b.blockId(.x).to(.i64);
        const tok = pid.divUnsigned(cfg.hc_count);
        const hc = pid.remUnsigned(cfg.hc_count);
        const tid = b.threadId(.x).to(.i64);
        const wave_sz: i64 = cfg.wave_size;
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);

        const res_ptr = a.residual.emitIter();
        const val_ptr = a.value.emitIter();
        const inj_ptr = a.injection.emitIter();
        const wt_ptr = a.weight.emitIter();
        const comb_ptr = a.combined.emitIter();
        const norm_ptr = a.normalized.emitIter();

        const stream_base = pid.mul(cfg.d);
        const val_base = tok.mul(cfg.d);
        const w_base = hc.mul(cfg.d);
        const inj = if (cfg.has_combine) inj_ptr.addOffset(pid).ptrLoad().to(.f32) else b.constant(.f32, 0.0);

        var sq_acc = b.constant(.f32, 0.0);
        var comb_regs: [4]Value = undefined;
        for (0..@intCast(passes)) |p| {
            const off = tid.mul(V).add(@as(i64, @intCast(p)) * elems_per_pass);
            const res_v = loadVec(b, res_ptr, stream_base.add(off), .bf16, V).to(.f32);
            const comb_v = if (cfg.has_combine) blk: {
                const val_v = loadVec(b, val_ptr, val_base.add(off), .bf16, V).to(.f32);
                const c = b.fma(val_v, inj.splat(V), res_v);
                storeVec(b, comb_ptr, stream_base.add(off), c.to(.bf16), .bf16, V);
                break :blk c;
            } else res_v;
            comb_regs[p] = comb_v;
            sq_acc = sq_acc.add(comb_v.mul(comb_v).reduce(.add));
        }

        const wave_sq = waveReduceAdd(sq_acc, cfg.wave_size);
        const total_sq = if (cfg.waves_per_cta == 1) wave_sq else blk: {
            const scratch = b.sharedArray(.f32, cfg.waves_per_cta, 16);
            var wleader = b.openIf(lane.eq(0));
            {
                scratch.set(wave_id, wave_sq);
                wleader.close();
            }
            b.barrier();
            var sum = scratch.at(0);
            for (1..@intCast(cfg.waves_per_cta)) |w| {
                sum = sum.add(scratch.at(@as(i64, @intCast(w))));
            }
            break :blk sum;
        };

        const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(cfg.d));
        const inv_rms = b.rsqrt(total_sq.mul(inv_d).add(cfg.eps));
        const one = b.constant(.f32, 1.0);

        for (0..@intCast(passes)) |p| {
            const off = tid.mul(V).add(@as(i64, @intCast(p)) * elems_per_pass);
            const w_v = loadVec(b, wt_ptr, w_base.add(off), .bf16, V).to(.f32).add(one);
            const out_v = comb_regs[p].mul(inv_rms).mul(w_v).to(.bf16);
            storeVec(b, norm_ptr, stream_base.add(off), out_v, .bf16, V);
        }
    }
};

/// Fused Hyper-Connection `down_inject` GEMV + activation:
///   rows `0..rank-1` -> `silu(y / hc_count)` to `lowrank`
///   rows `rank..rank+hc_count-1` -> `sigmoid(y / hc_count) * 2` to `injection`
///
/// Uses `waves_per_cta` waves collaborating on 1 output row (e.g., 8 wave32s =
/// 256 threads x 8 bf16 = 2048 elems/step -> 4 unrolled 128-bit steps for k=8192),
/// maximizing CU occupancy on `N = 260` rows.
pub const HcDownInjectAct = struct {
    pub const Cfg = struct {
        rank: i64,
        hc_count: i64,
        k: i64,
        has_inject: bool = true,
        waves_per_cta: i64 = 8,
        wave_size: i32 = 32,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_hc_down_inject_act",
        .inputs = &.{ "x", "w" },
        .outputs = &.{ "lowrank", "injection" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const V: i64 = 8;
        const threads = cfg.waves_per_cta * @as(i64, cfg.wave_size);
        const elems_per_step = threads * V;
        std.debug.assert(cfg.k > 0 and @rem(cfg.k, elems_per_step) == 0);
        const k_steps = @divExact(cfg.k, elems_per_step);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const row = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);
        const tid = b.threadId(.x).to(.i64);
        const wave_sz: i64 = cfg.wave_size;
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);

        const x_ptr = a.x.emitIter();
        const w_ptr = a.w.emitIter();
        const x_base = tok.mul(cfg.k);
        const w_base = row.mul(cfg.k);

        var acc0 = b.constant(.f32, 0.0);
        var acc1 = b.constant(.f32, 0.0);
        if (k_steps <= 8) {
            for (0..@intCast(k_steps)) |s| {
                const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                const d = dotBf16Vec(b, xv, wv, acc0, acc1, V, cfg.use_fdot2);
                acc0 = d[0];
                acc1 = d[1];
            }
        } else {
            var loop = b.openFor(b.constant(.i64, 0), b.constant(.i64, k_steps), b.constant(.i64, 1), .{ acc0, acc1 });
            {
                const off = loop.iv.mul(elems_per_step).add(tid.mul(V));
                const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                const d = dotBf16Vec(b, xv, wv, loop.carried[0], loop.carried[1], V, cfg.use_fdot2);
                loop.yield(.{ d[0], d[1] });
            }
            acc0 = loop.results[0];
            acc1 = loop.results[1];
        }

        const wave_sum = waveReduceAdd(acc0.add(acc1), cfg.wave_size);
        const scratch = b.sharedArray(.f32, cfg.waves_per_cta, 16);
        var wleader = b.openIf(lane.eq(0));
        {
            scratch.set(wave_id, wave_sum);
            wleader.close();
        }
        b.barrier();

        var is_tid0 = b.openIf(tid.eq(0));
        {
            var total = scratch.at(0);
            for (1..@intCast(cfg.waves_per_cta)) |w| {
                total = total.add(scratch.at(@as(i64, @intCast(w))));
            }
            const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(cfg.hc_count));
            const scaled = total.mul(inv_hc);
            const sig = sigmoidF32(b, scaled);

            if (cfg.has_inject) {
                var is_lr = b.openIfElse(row.lt(cfg.rank), .{});
                {
                    a.lowrank.emitIter().addOffset(tok.mul(cfg.rank).add(row)).ptrStore(scaled.mul(sig).to(.bf16));
                    is_lr.elseBranch();
                }
                {
                    a.injection.emitIter().addOffset(tok.mul(cfg.hc_count).add(row.sub(cfg.rank))).ptrStore(sig.mul(2.0).to(.bf16));
                    is_lr.close();
                }
            } else {
                a.lowrank.emitIter().addOffset(tok.mul(cfg.rank).add(row)).ptrStore(scaled.mul(sig).to(.bf16));
            }
            is_tid0.close();
        }
    }
};

/// Fused Hyper-Connection `up` GEMV (`[hc_count * d, rank]`) + `sigmoid(gate) * normalized` + `mean(.hc)`.
///
/// Splits each wave into `sub_width`-lane subgroups (e.g. two 16-lane half-waves
/// on wave32): each subgroup owns 1 output `d` index, holds `lowrank[rank]` once
/// in bf16 VGPRs, issues all `hc_count` weight rows with 128-bit coalesced loads +
/// `dot2Bf16`, reduces in `log2(sub_width)` shuffles (zero LDS, zero barriers),
/// and executes the `norm` + `sigmoid` epilogue in parallel across subgroup leaders.
pub const HcUpGateMix = struct {
    pub const Cfg = struct {
        hc_count: i64,
        d: i64,
        rank: i64,
        sub_width: i32 = 16,
        waves_per_cta: i64 = 1,
        wave_size: i32 = 32,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_hc_up_gate_mix",
        .inputs = &.{ "lowrank", "w_up", "normalized" },
        .outputs = &.{"mixed"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const V: i64 = 8;
        const sub_w: i64 = cfg.sub_width;
        const wave_sz: i64 = cfg.wave_size;
        const subs_per_wave = @divExact(wave_sz, sub_w);
        const subs_per_cta = cfg.waves_per_cta * subs_per_wave;
        const elems_per_step = sub_w * V;
        std.debug.assert(cfg.rank > 0 and @rem(cfg.rank, elems_per_step) == 0);
        const r_steps = @divExact(cfg.rank, elems_per_step);
        std.debug.assert(r_steps <= 4);
        std.debug.assert(cfg.sub_width == 16 or cfg.sub_width == 32 or cfg.sub_width == 8);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const tid = b.threadId(.x).to(.i64);
        const sub_id = tid.divUnsigned(sub_w);
        const sub_lane = tid.remUnsigned(sub_w);
        const bid_x = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);

        const di = bid_x.mul(subs_per_cta).add(sub_id);
        const lr_ptr = a.lowrank.emitIter();
        const w_ptr = a.w_up.emitIter();
        const norm_ptr = a.normalized.emitIter();
        const mixed_ptr = a.mixed.emitIter();

        // Keep the entire lowrank vector in bf16 VGPRs across all hc streams.
        const lr_base = tok.mul(cfg.rank);
        var lr_regs: [4]Value = undefined;
        for (0..@intCast(r_steps)) |s| {
            lr_regs[s] = loadVec(b, lr_ptr, lr_base.add(sub_lane.mul(V)).add(@as(i64, @intCast(s)) * elems_per_step), .bf16, V);
        }

        const norm_tok_base = tok.mul(cfg.hc_count * cfg.d);
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(cfg.hc_count));
        const fzero = b.constant(.f32, 0.0);

        var valid = b.openIf(di.lt(cfg.d));
        {
            var partials: [4]Value = undefined;
            for (0..@intCast(cfg.hc_count)) |hc_u| {
                const hc: i64 = @intCast(hc_u);
                const stream_d = di.add(hc * cfg.d);
                const w_row = stream_d.mul(cfg.rank);

                var a0 = fzero;
                var a1 = fzero;
                for (0..@intCast(r_steps)) |s| {
                    const k_off = sub_lane.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                    const wv = loadVec(b, w_ptr, w_row.add(k_off), .bf16, V);
                    const d = dotBf16Vec(b, lr_regs[s], wv, a0, a1, V, cfg.use_fdot2);
                    a0 = d[0];
                    a1 = d[1];
                }
                partials[hc_u] = a0.add(a1);
            }

            var gates: [4]Value = undefined;
            for (0..@intCast(cfg.hc_count)) |hc_u| {
                gates[hc_u] = switch (cfg.sub_width) {
                    8 => partials[hc_u].waveReduce(.add, 8),
                    16 => partials[hc_u].waveReduce(.add, 16),
                    32 => partials[hc_u].waveReduce(.add, 32),
                    else => unreachable,
                };
            }

            var is_leader = b.openIf(sub_lane.eq(0));
            {
                var acc_m = fzero;
                for (0..@intCast(cfg.hc_count)) |hc_u| {
                    const hc: i64 = @intCast(hc_u);
                    const stream_d = di.add(hc * cfg.d);
                    const sig = sigmoidF32(b, gates[hc_u]);
                    const norm_val = norm_ptr.addOffset(norm_tok_base.add(stream_d)).ptrLoad().to(.f32);
                    acc_m = b.fma(sig, norm_val, acc_m);
                }
                mixed_ptr.addOffset(tok.mul(cfg.d).add(di)).ptrStore(acc_m.mul(inv_hc).to(.bf16));
                is_leader.close();
            }
            valid.close();
        }
    }
};

/// Single-kernel RMSNorm + gated activation (SiLU or Sigmoid) over head_dim `d`.
///
/// Assigns 1 wavefront per row (zero LDS, zero barriers!) with `d / wave_size`
/// contiguous elements per lane (4 `bf16` = 64-bit load/store for `d=128, wave32`).
/// When `packed_group_stride > 0`, reads `gate` directly from packed grouped `qkvzab`.
pub const FusedRmsNormGated = struct {
    pub const Cfg = struct {
        rows: i64,
        d: i64,
        eps: f32,
        use_silu: bool,
        packed_group_stride: i64 = 0,
        packed_z_offset: i64 = 0,
        packed_heads_per_group: i64 = 1,
        packed_num_v_heads: i64 = 1,
        waves_per_cta: i64 = 4,
        wave_size: i32 = 32,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_fused_rms_norm_gated",
        .inputs = &.{ "x", "gate", "weight" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        std.debug.assert(cfg.d > 0 and @rem(cfg.d, wave_sz) == 0);
        const elems_per_lane = @divExact(cfg.d, wave_sz);
        std.debug.assert(elems_per_lane == 2 or elems_per_lane == 4 or elems_per_lane == 8);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);
        const row = b.blockId(.x).to(.i64).mul(cfg.waves_per_cta).add(wave_id);

        var active = b.openIf(row.lt(cfg.rows));
        {
            const x_ptr = a.x.emitIter();
            const g_ptr = a.gate.emitIter();
            const w_ptr = a.weight.emitIter();
            const out_ptr = a.out.emitIter();

            const base = row.mul(cfg.d);
            const gate_base = if (cfg.packed_group_stride > 0) blk: {
                const tok = row.divUnsigned(cfg.packed_num_v_heads);
                const hv = row.remUnsigned(cfg.packed_num_v_heads);
                const grp = hv.divUnsigned(cfg.packed_heads_per_group);
                const sub = hv.remUnsigned(cfg.packed_heads_per_group);
                const num_groups = @divExact(cfg.packed_num_v_heads, cfg.packed_heads_per_group);
                const tok_stride = num_groups * cfg.packed_group_stride;
                break :blk tok.mul(tok_stride).add(grp.mul(cfg.packed_group_stride)).add(cfg.packed_z_offset).add(sub.mul(cfg.d));
            } else base;

            switch (elems_per_lane) {
                inline 2, 4, 8 => |V| {
                    const lane_off = lane.mul(V);
                    const xv = loadVec(b, x_ptr, base.add(lane_off), .bf16, V).to(.f32);
                    const gv = loadVec(b, g_ptr, gate_base.add(lane_off), .bf16, V).to(.f32);
                    const wv = loadVec(b, w_ptr, lane_off, .bf16, V).to(.f32);

                    const sum_sq = waveReduceAdd(xv.mul(xv).reduce(.add), cfg.wave_size);
                    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(cfg.d));
                    const inv_rms = b.rsqrt(sum_sq.mul(inv_d).add(cfg.eps));
                    const sig = sigmoidF32(b, gv);
                    const g_act = if (cfg.use_silu) gv.mul(sig) else sig;
                    const out_v = xv.mul(inv_rms).mul(wv).mul(g_act).to(.bf16);
                    storeVec(b, out_ptr, base.add(lane_off), out_v, .bf16, V);
                },
                else => unreachable,
            }
            active.close();
        }
    }
};

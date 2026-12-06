//! Wave-parameterized FlyDSL decode MoE, shared-expert, and router kernels
//! optimized for RDNA4 (`gfx1201`, wave32) while staying compatible with CDNA (`wave64`).
//!
//! Covers:
//!   - `RouterTopKSoftmax`: single-wave32 zero-LDS top-K + softmax
//!   - `FusedRouterAndSharedGateUp`: collaborative 4-wave row streaming with `dot2Bf16`
//!   - `FusedSharedGateUpSwiglu`: shared-expert gate_up + SwiGLU + scalar gate
//!   - `FusedMoeGemvGateUpSwiglu`: FP8 block-128 routed gate_up + SwiGLU using 128-bit FP8 loads + `cvtPkF32Fp8`
//!   - `FusedMoeAndSharedDownCombine`: FP8 block-128 routed down + top-k combine + BF16 shared down
const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const zml = @import("zml/core");
const fly = zml.kernel.fly;
const Builder = fly.Builder;
const Value = fly.Value;

fn loadVec(b: *Builder, ptr: Value, offset: Value, comptime dtype: fly.DType, comptime count: i64) Value {
    const atom = b.copyAtom(.{ .universal = @intCast(count * @as(i64, dtype.bitWidth())) }, dtype);
    return b.copyAtomLoad(atom, ptr.addOffset(offset).view(fly.L(count, 1)));
}

fn loadFp8Words(b: *Builder, ptr_i8: Value, byte_offset: Value, comptime n_words: i64) Value {
    return loadVec(b, ptr_i8, byte_offset, .i8, n_words * 4).bitCast(.i32);
}

fn waveReduceAdd(v: Value, wave_size: i32) Value {
    return switch (wave_size) {
        32 => v.waveReduce(.add, 32),
        64 => v.waveReduce(.add, 64),
        else => std.debug.panic("decode_moe: unsupported wave_size {d}", .{wave_size}),
    };
}

fn expNegScalar(b: *Builder, x: Value) Value {
    const neg_log2e = b.constant(.f32, -1.4426950408889634);
    return b.exp2(x.mul(neg_log2e));
}

fn sigmoidScalar(b: *Builder, x: Value) Value {
    const one = b.constant(.f32, 1.0);
    return one.div(expNegScalar(b, x).add(one));
}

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

/// Decode 4 packed FP8 (`f8e4m3fn`) bytes in `word: i32` via hardware
/// `v_cvt_pk_f32_fp8` and accumulate `dot(fp8_4, x_f32_4)` into `(acc0, acc1)`.
fn dotFp8Word(b: *Builder, word_i32: Value, x0: Value, x1: Value, x2: Value, x3: Value, acc0: Value, acc1: Value) [2]Value {
    const lo = b.cvtPkF32Fp8(word_i32, false);
    const hi = b.cvtPkF32Fp8(word_i32, true);
    var a0 = b.fma(lo.extract(0), x0, acc0);
    var a1 = b.fma(lo.extract(1), x1, acc1);
    a0 = b.fma(hi.extract(0), x2, a0);
    a1 = b.fma(hi.extract(1), x3, a1);
    return .{ a0, a1 };
}

/// Single-wave zero-LDS MoE router top-K + softmax (`logits: f32[B, E] -> scores[B, K], ids[B, K]`).
///
/// Each wave owns one token: each lane holds `ceil(E / wave_size)` logits in registers
/// (e.g. 8 logits/lane for `E = 256, wave32`), performs `top_k` butterfly argmax passes
/// with lowest-index tie-breaking, then computes `exp2` softmax and stores outputs.
pub const RouterTopKSoftmax = struct {
    pub const Cfg = struct {
        num_experts: i64,
        top_k: i64,
        wave_size: i32 = 32,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_router_topk_softmax",
        .inputs = &.{"logits"},
        .outputs = &.{ "scores", "ids" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        b.setFastMath(true);
        const a = Kernel.args(b);
        const tok = b.blockId(.x).to(.i64);
        const lane = b.threadId(.x).to(.i64);
        emitRouterTopKSoftmaxWave(
            b,
            cfg.num_experts,
            cfg.top_k,
            cfg.wave_size,
            tok,
            lane,
            a.logits.emitIter(),
            a.scores.emitIter(),
            a.ids.emitIter(),
        );
    }
};

fn emitRouterTopKSoftmaxWave(
    b: *Builder,
    num_experts: i64,
    top_k: i64,
    wave_size: i32,
    tok: Value,
    lane: Value,
    logits_ptr: Value,
    scores_ptr: Value,
    ids_ptr: Value,
) void {
    const wave_sz: i64 = wave_size;
    const per_lane = std.math.divCeil(i64, num_experts, wave_sz) catch unreachable;
    std.debug.assert(top_k > 0 and top_k <= 16);
    std.debug.assert(per_lane >= 1 and per_lane <= 16);

    const neg_inf = b.constant(.f32, -std.math.inf(f32));
    const sent_idx = b.constant(.i32, num_experts);
    const base = tok.mul(num_experts);

    var vals: [16]Value = undefined;
    const per_lane_u: usize = @intCast(per_lane);
    const vec4_layout = @rem(num_experts, wave_sz * 4) == 0;
    if (vec4_layout) {
        const chunks: usize = @divExact(per_lane_u, 4);
        const lane4 = lane.mul(4);
        for (0..chunks) |c| {
            const chunk_base = @as(i64, @intCast(c)) * wave_sz * 4;
            const e_base = lane4.add(chunk_base);
            const v4 = loadVec(b, logits_ptr, base.add(e_base), .f32, 4);
            inline for (0..4) |j| {
                vals[c * 4 + j] = v4.extract(@intCast(j));
            }
        }
    } else {
        for (0..per_lane_u) |p| {
            const e = lane.add(@as(i64, @intCast(p)) * wave_sz);
            if (@rem(num_experts, wave_sz) == 0) {
                vals[p] = logits_ptr.addOffset(base.add(e)).ptrLoad();
            } else {
                var valid = b.openIfElse(e.lt(num_experts), .{neg_inf});
                {
                    valid.yieldThen(.{logits_ptr.addOffset(base.add(e)).ptrLoad()});
                }
                {
                    valid.yieldElse(.{neg_inf});
                }
                vals[p] = valid.results[0];
            }
        }
    }

    const top_k_u: usize = @intCast(top_k);
    var my_top_v = neg_inf;
    var my_top_i = sent_idx;
    var max_v = neg_inf;
    const lane_i32 = lane.to(.i32);
    const lane4_i32 = lane_i32.mul(4);

    for (0..top_k_u) |k| {
        // Pure hardware v_max_f32 local reduction (no index tracking).
        var local_max = vals[0];
        for (1..per_lane_u) |p| {
            local_max = local_max.maxNum(vals[p]);
        }

        // Single-value wave max (5 shuffles vs 10).
        const win_v = switch (wave_size) {
            32 => local_max.waveReduce(.maxf, 32),
            64 => local_max.waveReduce(.maxf, 64),
            else => unreachable,
        };
        if (k == 0) max_v = win_v;

        // Lowest local index achieving win_v (recomputed on the fly to save 8-16 VGPRs!).
        var my_id = sent_idx;
        var p = per_lane_u;
        while (p > 0) {
            p -= 1;
            const idx_p = if (vec4_layout)
                lane4_i32.add(@as(i64, @intCast((p / 4) * @as(usize, @intCast(wave_sz * 4)) + (p % 4))))
            else
                lane_i32.add(@as(i64, @intCast(p * @as(usize, @intCast(wave_sz)))));
            my_id = vals[p].eq(win_v).select(idx_p, my_id);
        }

        const win_i = switch (wave_size) {
            32 => my_id.waveReduce(.mini, 32),
            64 => my_id.waveReduce(.mini, 64),
            else => unreachable,
        };

        const is_k = lane_i32.eq(@as(i64, @intCast(k)));
        my_top_v = is_k.select(win_v, my_top_v);
        my_top_i = is_k.select(win_i, my_top_i);

        // Mask out the winning expert across all lanes.
        for (0..per_lane_u) |q| {
            const idx_q = if (vec4_layout)
                lane4_i32.add(@as(i64, @intCast((q / 4) * @as(usize, @intCast(wave_sz * 4)) + (q % 4))))
            else
                lane_i32.add(@as(i64, @intCast(q * @as(usize, @intCast(wave_sz)))));
            vals[q] = idx_q.eq(win_i).select(neg_inf, vals[q]);
        }
    }

    // Parallel exp2 softmax + coalesced store across lanes 0..top_k-1!
    const log2e = b.constant(.f32, 1.4426950408889634);
    const fzero = b.constant(.f32, 0.0);
    const in_topk = lane.lt(top_k);
    var exp_if = b.openIfElse(in_topk, .{fzero});
    {
        exp_if.yieldThen(.{b.exp2(my_top_v.sub(max_v).mul(log2e))});
    }
    {
        exp_if.yieldElse(.{fzero});
    }
    const my_exp = exp_if.results[0];
    // Since top_k <= 16, a 16-lane butterfly sum suffices (4 shuffles).
    const sum_exp = my_exp.waveReduce(.add, 16);

    var store_if = b.openIf(in_topk);
    {
        const out_off = tok.mul(top_k).add(lane);
        scores_ptr.addOffset(out_off).ptrStore(my_exp.div(sum_exp));
        const safe_id = my_top_i.lt(sent_idx).select(my_top_i, b.constant(.i32, 0));
        ids_ptr.addOffset(out_off).ptrStore(safe_id);
        store_if.close();
    }
}

/// Fused Router GEMV + wave32 Top-K Softmax + SharedExpert gate_up SwiGLU + SharedExpert scalar gate
/// in ONE launch (`grid.x = num_router_ctas + num_gu_ctas`, zero straggler CTAs, zero GEMV barriers!).
///
/// Router CTAs (`pid < num_router_ctas`) run first across all CUs, compute `router_rows_per_wave` rows
/// per wave with zero-LDS `waveReduceAdd`, store logits, and perform an acquire-release atomic counter
/// increment. The last router CTA self-resets the counter to 0 and runs wave32 Top-K Softmax in parallel
/// while the remaining CUs stream `w_gu` + folded `w_gate`, hiding Top-K latency completely.
pub const FusedRouterAndSharedGateUpTopK = struct {
    pub const Cfg = struct {
        num_experts: i64,
        top_k: i64,
        s_n_half: i64,
        k: i64,
        interleaved: bool = true,
        waves_per_cta: i64 = 4,
        router_rows_per_wave: i64 = 4,
        wave_size: i32 = 32,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_fused_router_shared_gu_topk",
        .inputs = &.{ "x", "w_router", "w_gu", "w_gate", "counter_in" },
        .outputs = &.{ "scores", "ids", "shared_mid", "shared_gate", "router_logits", "counter_out" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const V: i64 = 8;
        const wave_sz: i64 = cfg.wave_size;
        const wave_elems_per_step = wave_sz * V;
        const threads = cfg.waves_per_cta * wave_sz;
        const collab_elems_per_step = threads * V;
        std.debug.assert(cfg.k > 0 and @rem(cfg.k, collab_elems_per_step) == 0);
        std.debug.assert(cfg.router_rows_per_wave == 1 or cfg.router_rows_per_wave == 2 or cfg.router_rows_per_wave == 4);
        const wave_k_steps = @divExact(cfg.k, wave_elems_per_step);
        const collab_k_steps = @divExact(cfg.k, collab_elems_per_step);
        const router_rows_per_cta = cfg.waves_per_cta * cfg.router_rows_per_wave;
        const num_router_ctas = std.math.divCeil(i64, cfg.num_experts, router_rows_per_cta) catch unreachable;

        b.setFastMath(true);
        const a = Kernel.args(b);
        const pid = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);
        const lane_k = lane.mul(V);

        const x_ptr = a.x.emitIter();
        const x_base = tok.mul(cfg.k);
        const scratch = b.sharedArray(.f32, 3 * cfg.waves_per_cta, 16);
        const done_flag = b.sharedArray(.i32, 1, 4);
        const fzero = b.constant(.f32, 0.0);

        var is_router = b.openIfElse(pid.lt(num_router_ctas), .{});
        {
            // Only `num_router_ctas` (16 for E=256) CTAs execute the router GEMV and atomic signal,
            // minimizing L2 atomic contention while waves_per_cta=4 x router_rows_per_wave=4 reuses x 4x!
            const w_ptr = a.w_router.emitIter();
            const logits_ptr = a.router_logits.emitIter();
            const row_base = pid.mul(cfg.waves_per_cta).add(wave_id).mul(cfg.router_rows_per_wave);

            switch (cfg.router_rows_per_wave) {
                inline 1, 2, 4 => |R| {
                    var valid_base = b.openIf(row_base.lt(cfg.num_experts));
                    {
                        var acc0: [R]Value = @splat(fzero);
                        var acc1: [R]Value = @splat(fzero);
                        var row_offs: [R]Value = undefined;
                        var row_valid: [R]Value = undefined;
                        inline for (0..R) |r| {
                            const row_r = row_base.add(@as(i64, @intCast(r)));
                            row_valid[r] = row_r.lt(cfg.num_experts);
                            const safe_row = row_valid[r].select(row_r, b.constant(.i64, cfg.num_experts - 1));
                            row_offs[r] = safe_row.mul(cfg.k);
                        }

                        for (0..@intCast(wave_k_steps)) |s| {
                            const off = lane_k.add(@as(i64, @intCast(s)) * wave_elems_per_step);
                            const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                            inline for (0..R) |r| {
                                const wv = loadVec(b, w_ptr, row_offs[r].add(off), .bf16, V);
                                const d = dotBf16Vec(b, xv, wv, acc0[r], acc1[r], V, cfg.use_fdot2);
                                acc0[r] = d[0];
                                acc1[r] = d[1];
                            }
                        }

                        var sums: [R]Value = undefined;
                        inline for (0..R) |r| {
                            sums[r] = waveReduceAdd(acc0[r].add(acc1[r]), cfg.wave_size);
                        }

                        var is_leader = b.openIf(lane.eq(0));
                        {
                            const out_base = tok.mul(cfg.num_experts);
                            inline for (0..R) |r| {
                                const row_r = row_base.add(@as(i64, @intCast(r)));
                                if (r == 0) {
                                    logits_ptr.addOffset(out_base.add(row_r)).ptrStore(sums[r]);
                                } else {
                                    var in_b = b.openIf(row_valid[r]);
                                    {
                                        logits_ptr.addOffset(out_base.add(row_r)).ptrStore(sums[r]);
                                        in_b.close();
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

            b.barrier();
            var t0 = b.openIf(tid.eq(0));
            {
                const cnt_ptr = a.counter_out.emitIter().addOffset(tok);
                const old = b.ptrAtomicAddAcqRel(cnt_ptr, b.constant(.i32, 1));
                const is_last = old.eq(@as(i64, num_router_ctas - 1));
                var reset_if = b.openIf(is_last);
                {
                    _ = b.ptrAtomicRmwOrdered(cnt_ptr, b.constant(.i32, 0), .xchg, .release, .agent);
                    reset_if.close();
                }
                done_flag.set(0, is_last.select(b.constant(.i32, 1), b.constant(.i32, 0)));
                t0.close();
            }
            b.barrier();

            var run_topk = b.openIf(wave_id.eq(0).bitAnd(done_flag.at(0).ne(0)));
            {
                emitRouterTopKSoftmaxWave(
                    b,
                    cfg.num_experts,
                    cfg.top_k,
                    cfg.wave_size,
                    tok,
                    lane,
                    logits_ptr,
                    a.scores.emitIter(),
                    a.ids.emitIter(),
                );
                run_topk.close();
            }
            is_router.elseBranch();
        }
        {
            const idx = pid.sub(num_router_ctas);
            const w_ptr = a.w_gu.emitIter();
            const g_base = if (cfg.interleaved) idx.mul(2 * cfg.k) else idx.mul(cfg.k);
            const u_base = if (cfg.interleaved) idx.mul(2).add(1).mul(cfg.k) else idx.add(cfg.s_n_half).mul(cfg.k);

            var ga0 = fzero;
            var ga1 = fzero;
            var ua0 = fzero;
            var ua1 = fzero;
            for (0..@intCast(collab_k_steps)) |s| {
                const off = tid.mul(V).add(@as(i64, @intCast(s)) * collab_elems_per_step);
                const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                const wgv = loadVec(b, w_ptr, g_base.add(off), .bf16, V);
                const wuv = loadVec(b, w_ptr, u_base.add(off), .bf16, V);
                const dg = dotBf16Vec(b, xv, wgv, ga0, ga1, V, cfg.use_fdot2);
                const du = dotBf16Vec(b, xv, wuv, ua0, ua1, V, cfg.use_fdot2);
                ga0 = dg[0];
                ga1 = dg[1];
                ua0 = du[0];
                ua1 = du[1];
            }
            const gsum = waveReduceAdd(ga0.add(ga1), cfg.wave_size);
            const usum = waveReduceAdd(ua0.add(ua1), cfg.wave_size);
            var wl = b.openIf(lane.eq(0));
            {
                scratch.set(wave_id, gsum);
                scratch.set(wave_id.add(cfg.waves_per_cta), usum);
                wl.close();
            }
            b.barrier();
            var t0 = b.openIf(tid.eq(0));
            {
                var gtot = scratch.at(0);
                var utot = scratch.at(cfg.waves_per_cta);
                for (1..@intCast(cfg.waves_per_cta)) |w| {
                    const wi: i64 = @intCast(w);
                    gtot = gtot.add(scratch.at(wi));
                    utot = utot.add(scratch.at(wi + cfg.waves_per_cta));
                }
                const act = utot.mul(gtot.mul(sigmoidScalar(b, gtot)));
                a.shared_mid.emitIter().addOffset(tok.mul(cfg.s_n_half).add(idx)).ptrStore(act.to(.bf16));
                t0.close();
            }

            // Compute scalar shared_gate in CTA 0 of w_gu after w_gu finishes (keeps VGPRs minimal!).
            var do_gate = b.openIf(idx.eq(0));
            {
                const wg_ptr = a.w_gate.emitIter();
                var sa0 = fzero;
                var sa1 = fzero;
                for (0..@intCast(collab_k_steps)) |s| {
                    const off = tid.mul(V).add(@as(i64, @intCast(s)) * collab_elems_per_step);
                    const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                    const wsv = loadVec(b, wg_ptr, off, .bf16, V);
                    const ds = dotBf16Vec(b, xv, wsv, sa0, sa1, V, cfg.use_fdot2);
                    sa0 = ds[0];
                    sa1 = ds[1];
                }
                const ssum = waveReduceAdd(sa0.add(sa1), cfg.wave_size);
                b.barrier();
                var swl = b.openIf(lane.eq(0));
                {
                    scratch.set(wave_id, ssum);
                    swl.close();
                }
                b.barrier();
                var st0 = b.openIf(tid.eq(0));
                {
                    var stot = scratch.at(0);
                    for (1..@intCast(cfg.waves_per_cta)) |w| {
                        stot = stot.add(scratch.at(@as(i64, @intCast(w))));
                    }
                    const g_sum = stot.to(.bf16).to(.f32);
                    const g_sig = sigmoidScalar(b, g_sum).to(.bf16).to(.f32);
                    a.shared_gate.emitIter().addOffset(tok).ptrStore(g_sig);
                    st0.close();
                }
                do_gate.close();
            }
            is_router.close();
        }
    }
};

/// Fused Router GEMV + SharedExpert gate_up SwiGLU + SharedExpert scalar gate sigmoid
/// in one collaborative multi-wave-per-row launch (`grid.x = num_experts + s_n_half + 1`).
pub const FusedRouterAndSharedGateUp = struct {
    pub const Cfg = struct {
        num_experts: i64,
        s_n_half: i64,
        k: i64,
        interleaved: bool = true,
        waves_per_row: i64 = 4,
        wave_size: i32 = 32,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_fused_router_and_shared_gate_up",
        .inputs = &.{ "x", "w_router", "w_gu", "w_gate" },
        .outputs = &.{ "router_logits", "shared_mid", "shared_gate" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const V: i64 = 8;
        const wave_sz: i64 = cfg.wave_size;
        const threads = cfg.waves_per_row * wave_sz;
        const elems_per_step = threads * V;
        std.debug.assert(cfg.k > 0 and @rem(cfg.k, elems_per_step) == 0);
        const k_steps = @divExact(cfg.k, elems_per_step);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const pid = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);

        const x_ptr = a.x.emitIter();
        const x_base = tok.mul(cfg.k);
        const scratch = b.sharedArray(.f32, 2 * cfg.waves_per_row, 16);
        const fzero = b.constant(.f32, 0.0);

        const gu_end = cfg.num_experts + cfg.s_n_half;

        var is_router = b.openIfElse(pid.lt(cfg.num_experts), .{});
        {
            const w_ptr = a.w_router.emitIter();
            const w_base = pid.mul(cfg.k);
            var a0 = fzero;
            var a1 = fzero;
            for (0..@intCast(k_steps)) |s| {
                const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                const wv = loadVec(b, w_ptr, w_base.add(off), .bf16, V);
                const d = dotBf16Vec(b, xv, wv, a0, a1, V, cfg.use_fdot2);
                a0 = d[0];
                a1 = d[1];
            }
            const wsum = waveReduceAdd(a0.add(a1), cfg.wave_size);
            var wl = b.openIf(lane.eq(0));
            {
                scratch.set(wave_id, wsum);
                wl.close();
            }
            b.barrier();
            var t0 = b.openIf(tid.eq(0));
            {
                var total = scratch.at(0);
                for (1..@intCast(cfg.waves_per_row)) |w| total = total.add(scratch.at(@as(i64, @intCast(w))));
                a.router_logits.emitIter().addOffset(tok.mul(cfg.num_experts).add(pid)).ptrStore(total);
                t0.close();
            }
            is_router.elseBranch();
        }
        {
            var is_gu = b.openIfElse(pid.lt(gu_end), .{});
            {
                const idx = pid.sub(cfg.num_experts);
                const w_ptr = a.w_gu.emitIter();
                const g_base = if (cfg.interleaved) idx.mul(2 * cfg.k) else idx.mul(cfg.k);
                const u_base = if (cfg.interleaved) idx.mul(2).add(1).mul(cfg.k) else idx.add(cfg.s_n_half).mul(cfg.k);

                var ga0 = fzero;
                var ga1 = fzero;
                var ua0 = fzero;
                var ua1 = fzero;
                for (0..@intCast(k_steps)) |s| {
                    const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                    const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                    const wgv = loadVec(b, w_ptr, g_base.add(off), .bf16, V);
                    const wuv = loadVec(b, w_ptr, u_base.add(off), .bf16, V);
                    const dg = dotBf16Vec(b, xv, wgv, ga0, ga1, V, cfg.use_fdot2);
                    const du = dotBf16Vec(b, xv, wuv, ua0, ua1, V, cfg.use_fdot2);
                    ga0 = dg[0];
                    ga1 = dg[1];
                    ua0 = du[0];
                    ua1 = du[1];
                }
                const gsum = waveReduceAdd(ga0.add(ga1), cfg.wave_size);
                const usum = waveReduceAdd(ua0.add(ua1), cfg.wave_size);
                var wl = b.openIf(lane.eq(0));
                {
                    scratch.set(wave_id, gsum);
                    scratch.set(wave_id.add(cfg.waves_per_row), usum);
                    wl.close();
                }
                b.barrier();
                var t0 = b.openIf(tid.eq(0));
                {
                    var gtot = scratch.at(0);
                    var utot = scratch.at(cfg.waves_per_row);
                    for (1..@intCast(cfg.waves_per_row)) |w| {
                        const wi: i64 = @intCast(w);
                        gtot = gtot.add(scratch.at(wi));
                        utot = utot.add(scratch.at(wi + cfg.waves_per_row));
                    }
                    const act = utot.mul(gtot.mul(sigmoidScalar(b, gtot)));
                    a.shared_mid.emitIter().addOffset(tok.mul(cfg.s_n_half).add(idx)).ptrStore(act.to(.bf16));
                    t0.close();
                }
                is_gu.elseBranch();
            }
            {
                const w_ptr = a.w_gate.emitIter();
                var a0 = fzero;
                var a1 = fzero;
                for (0..@intCast(k_steps)) |s| {
                    const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                    const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                    const wv = loadVec(b, w_ptr, off, .bf16, V);
                    const d = dotBf16Vec(b, xv, wv, a0, a1, V, cfg.use_fdot2);
                    a0 = d[0];
                    a1 = d[1];
                }
                const wsum = waveReduceAdd(a0.add(a1), cfg.wave_size);
                var wl = b.openIf(lane.eq(0));
                {
                    scratch.set(wave_id, wsum);
                    wl.close();
                }
                b.barrier();
                var t0 = b.openIf(tid.eq(0));
                {
                    var total = scratch.at(0);
                    for (1..@intCast(cfg.waves_per_row)) |w| total = total.add(scratch.at(@as(i64, @intCast(w))));
                    const g_sum = total.to(.bf16).to(.f32);
                    const g_sig = sigmoidScalar(b, g_sum).to(.bf16).to(.f32);
                    a.shared_gate.emitIter().addOffset(tok).ptrStore(g_sig);
                    t0.close();
                }
                is_gu.close();
            }
            is_router.close();
        }
    }
};

/// Standalone SharedExpert gate_up SwiGLU + scalar gate sigmoid (used when synthetic routing is active).
pub const FusedSharedGateUpSwiglu = struct {
    pub const Cfg = struct {
        s_n_half: i64,
        k: i64,
        interleaved: bool = true,
        waves_per_row: i64 = 4,
        wave_size: i32 = 32,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_fused_shared_gate_up_swiglu",
        .inputs = &.{ "x", "w_gu", "w_gate" },
        .outputs = &.{ "mid", "gate_out" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const V: i64 = 8;
        const wave_sz: i64 = cfg.wave_size;
        const threads = cfg.waves_per_row * wave_sz;
        const elems_per_step = threads * V;
        std.debug.assert(cfg.k > 0 and @rem(cfg.k, elems_per_step) == 0);
        const k_steps = @divExact(cfg.k, elems_per_step);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const pid = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);

        const x_ptr = a.x.emitIter();
        const x_base = tok.mul(cfg.k);
        const scratch = b.sharedArray(.f32, 2 * cfg.waves_per_row, 16);
        const fzero = b.constant(.f32, 0.0);

        var is_gu = b.openIfElse(pid.lt(cfg.s_n_half), .{});
        {
            const w_ptr = a.w_gu.emitIter();
            const g_base = if (cfg.interleaved) pid.mul(2 * cfg.k) else pid.mul(cfg.k);
            const u_base = if (cfg.interleaved) pid.mul(2).add(1).mul(cfg.k) else pid.add(cfg.s_n_half).mul(cfg.k);
            var ga0 = fzero;
            var ga1 = fzero;
            var ua0 = fzero;
            var ua1 = fzero;
            for (0..@intCast(k_steps)) |s| {
                const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                const wgv = loadVec(b, w_ptr, g_base.add(off), .bf16, V);
                const wuv = loadVec(b, w_ptr, u_base.add(off), .bf16, V);
                const dg = dotBf16Vec(b, xv, wgv, ga0, ga1, V, cfg.use_fdot2);
                const du = dotBf16Vec(b, xv, wuv, ua0, ua1, V, cfg.use_fdot2);
                ga0 = dg[0];
                ga1 = dg[1];
                ua0 = du[0];
                ua1 = du[1];
            }
            const gsum = waveReduceAdd(ga0.add(ga1), cfg.wave_size);
            const usum = waveReduceAdd(ua0.add(ua1), cfg.wave_size);
            var wl = b.openIf(lane.eq(0));
            {
                scratch.set(wave_id, gsum);
                scratch.set(wave_id.add(cfg.waves_per_row), usum);
                wl.close();
            }
            b.barrier();
            var t0 = b.openIf(tid.eq(0));
            {
                var gtot = scratch.at(0);
                var utot = scratch.at(cfg.waves_per_row);
                for (1..@intCast(cfg.waves_per_row)) |w| {
                    const wi: i64 = @intCast(w);
                    gtot = gtot.add(scratch.at(wi));
                    utot = utot.add(scratch.at(wi + cfg.waves_per_row));
                }
                const act = utot.mul(gtot.mul(sigmoidScalar(b, gtot)));
                a.mid.emitIter().addOffset(tok.mul(cfg.s_n_half).add(pid)).ptrStore(act.to(.bf16));
                t0.close();
            }
            is_gu.elseBranch();
        }
        {
            const w_ptr = a.w_gate.emitIter();
            var a0 = fzero;
            var a1 = fzero;
            for (0..@intCast(k_steps)) |s| {
                const off = tid.mul(V).add(@as(i64, @intCast(s)) * elems_per_step);
                const xv = loadVec(b, x_ptr, x_base.add(off), .bf16, V);
                const wv = loadVec(b, w_ptr, off, .bf16, V);
                const d = dotBf16Vec(b, xv, wv, a0, a1, V, cfg.use_fdot2);
                a0 = d[0];
                a1 = d[1];
            }
            const wsum = waveReduceAdd(a0.add(a1), cfg.wave_size);
            var wl = b.openIf(lane.eq(0));
            {
                scratch.set(wave_id, wsum);
                wl.close();
            }
            b.barrier();
            var t0 = b.openIf(tid.eq(0));
            {
                var total = scratch.at(0);
                for (1..@intCast(cfg.waves_per_row)) |w| total = total.add(scratch.at(@as(i64, @intCast(w))));
                const g_sum = total.to(.bf16).to(.f32);
                const g_sig = sigmoidScalar(b, g_sum).to(.bf16).to(.f32);
                a.gate_out.emitIter().addOffset(tok).ptrStore(g_sig);
                t0.close();
            }
            is_gu.close();
        }
    }
};

/// Decode FP8 block-128 routed MoE `gate_up` + SwiGLU (`x: bf16[B, K]`,
/// `w: f8e4m3fn[E, 2*N_half, K]`, `ws: f32[E, 2*N_half/128, K/128]`, `topk_ids: i32[B, top_k]`).
///
/// On wave32: each lane loads 16 FP8 bytes (`vector<4xi32>` = 128-bit coalesced load!)
/// = 512 FP8 elements per wave step = 4 exact `block128` scale groups (`grp = lane / 8`),
/// decodes with hardware `v_cvt_pk_f32_fp8`, multiplies `x` once per scale group,
/// reduces with zero-LDS `waveReduce`, and writes fused SwiGLU output.
pub const FusedMoeGemvGateUpSwiglu = struct {
    pub const Cfg = struct {
        n_half: i64,
        k: i64,
        top_k: i64,
        rows_per_wave: i64 = 1,
        waves_per_cta: i64 = 1,
        wave_size: i32 = 32,
        activation: Activation = .{ .swiglu = .{} },
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_fused_moe_gemv_gate_up_swiglu",
        .inputs = &.{ "x", "w", "ws", "topk_ids" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        const fp8_per_lane: i64 = 16; // 4 x i32 = 128-bit load
        const elems_per_step = wave_sz * fp8_per_lane; // 512 on wave32, 1024 on wave64
        std.debug.assert(@rem(cfg.k, elems_per_step) == 0);
        std.debug.assert(@rem(cfg.n_half, 128) == 0);
        std.debug.assert(cfg.rows_per_wave == 1 or cfg.rows_per_wave == 2);
        const k_steps = @divExact(cfg.k, elems_per_step);
        const k_scale_blocks = @divExact(cfg.k, 128);
        const scales_per_step = @divExact(elems_per_step, 128); // 4 on wave32
        const lanes_per_scale = @divExact(@as(i64, 128), fp8_per_lane); // 8 lanes per block-128 group
        const n_scale_blocks = @divExact(cfg.n_half, 128);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);
        const n_base = b.blockId(.x).to(.i64).mul(cfg.waves_per_cta).add(wave_id).mul(cfg.rows_per_wave);
        const pid_tr = b.blockId(.y).to(.i64);
        const tok = pid_tr.divUnsigned(cfg.top_k);
        const expert_id = a.topk_ids.emitIter().addOffset(pid_tr).ptrLoad().to(.i64);

        switch (cfg.rows_per_wave) {
            inline 1, 2 => |R| {
                var live = b.openIf(expert_id.ge(0).bitAnd(n_base.lt(cfg.n_half)));
                {
                    const x_ptr = a.x.emitIter();
                    const w_i8_ptr = b.recast(a.w.emitIter(), .i8);
                    const ws_ptr = a.ws.emitIter();

                    // Since n_half % 128 == 0 and R divides 128, all R rows share the same block-128 scale!
                    const n_scale_g = n_base.divUnsigned(128);
                    const n_scale_u = n_scale_g.add(n_scale_blocks);

                    const w_expert_base = expert_id.mul(2 * cfg.n_half * cfg.k);
                    var w_gate_rows: [R]Value = undefined;
                    var w_up_rows: [R]Value = undefined;
                    inline for (0..R) |r| {
                        const nr = n_base.add(@as(i64, @intCast(r)));
                        w_gate_rows[r] = w_expert_base.add(nr.mul(cfg.k));
                        w_up_rows[r] = w_gate_rows[r].add(cfg.n_half * cfg.k);
                    }

                    const ws_expert_base = expert_id.mul(2 * n_scale_blocks * k_scale_blocks);
                    const ws_gate_row = ws_expert_base.add(n_scale_g.mul(k_scale_blocks));
                    const ws_up_row = ws_expert_base.add(n_scale_u.mul(k_scale_blocks));
                    const x_base = tok.mul(cfg.k);

                    const lane_grp = lane.divUnsigned(lanes_per_scale);
                    const lane_k = lane.mul(fp8_per_lane);

                    const fzero = b.constant(.f32, 0.0);
                    var ga0: [R]Value = @splat(fzero);
                    var ga1: [R]Value = @splat(fzero);
                    var ua0: [R]Value = @splat(fzero);
                    var ua1: [R]Value = @splat(fzero);

                    for (0..@intCast(k_steps)) |s| {
                        const step_i: i64 = @intCast(s);
                        const k_off = lane_k.add(step_i * elems_per_step);
                        const s_idx = lane_grp.add(step_i * scales_per_step);

                        const sg = ws_ptr.addOffset(ws_gate_row.add(s_idx)).ptrLoad().to(.f32);
                        const su = ws_ptr.addOffset(ws_up_row.add(s_idx)).ptrLoad().to(.f32);

                        var wg4: [R]Value = undefined;
                        var wu4: [R]Value = undefined;
                        inline for (0..R) |r| {
                            wg4[r] = loadFp8Words(b, w_i8_ptr, w_gate_rows[r].add(k_off), 4);
                            wu4[r] = loadFp8Words(b, w_i8_ptr, w_up_rows[r].add(k_off), 4);
                        }

                        var step_g0: [R]Value = @splat(fzero);
                        var step_g1: [R]Value = @splat(fzero);
                        var step_u0: [R]Value = @splat(fzero);
                        var step_u1: [R]Value = @splat(fzero);

                        // Process x_lo (8 elems) then x_hi (8 elems) to halve live f32 x VGPRs across R rows!
                        inline for (0..2) |half| {
                            const xvec = loadVec(b, x_ptr, x_base.add(k_off.add(@as(i64, @intCast(half * 8)))), .bf16, 8).to(.f32);
                            inline for (0..2) |sub_w| {
                                const wi: i64 = @intCast(half * 2 + sub_w);
                                const base_e: i64 = @intCast(sub_w * 4);
                                const x0 = xvec.extract(base_e + 0);
                                const x1 = xvec.extract(base_e + 1);
                                const x2 = xvec.extract(base_e + 2);
                                const x3 = xvec.extract(base_e + 3);
                                inline for (0..R) |r| {
                                    const dg = dotFp8Word(b, wg4[r].extract(wi), x0, x1, x2, x3, step_g0[r], step_g1[r]);
                                    const du = dotFp8Word(b, wu4[r].extract(wi), x0, x1, x2, x3, step_u0[r], step_u1[r]);
                                    step_g0[r] = dg[0];
                                    step_g1[r] = dg[1];
                                    step_u0[r] = du[0];
                                    step_u1[r] = du[1];
                                }
                            }
                        }

                        inline for (0..R) |r| {
                            ga0[r] = b.fma(step_g0[r], sg, ga0[r]);
                            ga1[r] = b.fma(step_g1[r], sg, ga1[r]);
                            ua0[r] = b.fma(step_u0[r], su, ua0[r]);
                            ua1[r] = b.fma(step_u1[r], su, ua1[r]);
                        }
                    }

                    var gates: [R]Value = undefined;
                    var ups: [R]Value = undefined;
                    inline for (0..R) |r| {
                        gates[r] = waveReduceAdd(ga0[r].add(ga1[r]), cfg.wave_size);
                        ups[r] = waveReduceAdd(ua0[r].add(ua1[r]), cfg.wave_size);
                    }

                    var is_leader = b.openIf(lane.eq(0));
                    {
                        const swiglu = cfg.activation.swiglu;
                        const out_ptr = a.out.emitIter();
                        const out_base = pid_tr.mul(cfg.n_half);
                        inline for (0..R) |r| {
                            var gate = gates[r];
                            var up = ups[r];
                            if (swiglu.limit) |limit| {
                                gate = gate.minNum(b.constant(.f32, limit));
                                up = up.minNum(b.constant(.f32, limit)).maxNum(b.constant(.f32, -limit));
                            }
                            if (swiglu.bias) |bias| {
                                up = up.add(b.constant(.f32, bias));
                            }
                            const activated = up.mul(gate.mul(sigmoidScalar(b, gate)));
                            out_ptr.addOffset(out_base.add(n_base.add(@as(i64, @intCast(r))))).ptrStore(activated.to(.bf16));
                        }
                        is_leader.close();
                    }
                    live.close();
                }
            },
            else => unreachable,
        }
    }
};

/// Fused FP8 block-128 routed MoE `down_proj` + top-k weighted combine + BF16
/// SharedExpert `down_proj * shared_gate` in one zero-LDS wave32 launch!
///
/// For Qwen4 (`k_in = 256, s_k_in = 256, wave32`): each lane owns exactly 8
/// elements (`32 * 8 = 256`); lanes `0..15` use scale block 0 and lanes `16..31`
/// use scale block 1 (`k_blk = lane / 16`). Loads `w_fp8` with 64-bit (`i32x2`)
/// coalesced loads, decodes via `cvtPkF32Fp8`, and uses `dot2Bf16` for the shared expert.
pub const FusedMoeAndSharedDownCombine = struct {
    pub const Cfg = struct {
        n_out: i64,
        k_in: i64,
        s_k_in: i64,
        top_k: i64,
        rows_per_wave: i64 = 1,
        waves_per_cta: i64 = 4,
        sub_width: i32 = 32,
        wave_size: i32 = 32,
        use_fdot2: bool = true,
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_fused_moe_and_shared_down_combine",
        .inputs = &.{ "mid", "w", "ws", "topk_ids", "rw", "s_mid", "s_w", "s_gate" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        const sub_w: i64 = cfg.sub_width;
        const subs_per_wave = @divExact(wave_sz, sub_w);
        const subs_per_cta = cfg.waves_per_cta * subs_per_wave;
        // 16-lane half-waves load 16 FP8 bytes/lane (128-bit i32x4!), 32-lane waves load 8 FP8 bytes/lane (64-bit i32x2).
        const elems_per_lane: i64 = if (cfg.sub_width == 16) 16 else 8;
        const elems_per_step = sub_w * elems_per_lane; // 256 on sub16 or wave32, 512 on wave64
        std.debug.assert(cfg.sub_width == 16 or cfg.sub_width == 32 or cfg.sub_width == 64);
        std.debug.assert(@rem(cfg.k_in, elems_per_step) == 0);
        std.debug.assert(@rem(cfg.s_k_in, elems_per_step) == 0);
        std.debug.assert(@rem(cfg.n_out, 128) == 0);
        std.debug.assert(cfg.rows_per_wave == 1 or cfg.rows_per_wave == 2);

        const k_steps = @divExact(cfg.k_in, elems_per_step);
        const s_k_steps = @divExact(cfg.s_k_in, elems_per_step);
        const k_scale_blocks = @divExact(cfg.k_in, 128);
        const scales_per_step = @divExact(elems_per_step, 128);
        const lanes_per_scale = @divExact(@as(i64, 128), elems_per_lane); // 8 on sub16, 16 on wave32
        const n_scale_blocks = @divExact(cfg.n_out, 128);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const tid = b.threadId(.x).to(.i64);
        const sub_id = tid.divUnsigned(sub_w);
        const lane = tid.remUnsigned(sub_w);
        const bid_x = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);

        const mid_ptr = a.mid.emitIter();
        const w_i8_ptr = b.recast(a.w.emitIter(), .i8);
        const ws_ptr = a.ws.emitIter();
        const ids_ptr = a.topk_ids.emitIter();
        const rw_ptr = a.rw.emitIter();
        const smid_ptr = a.s_mid.emitIter();
        const sw_ptr = a.s_w.emitIter();
        const sgate_ptr = a.s_gate.emitIter();
        const out_ptr = a.out.emitIter();

        const lane_grp = lane.divUnsigned(lanes_per_scale);
        const lane_k = lane.mul(elems_per_lane);
        const fzero = b.constant(.f32, 0.0);

        const row_base = bid_x.mul(subs_per_cta).add(sub_id).mul(cfg.rows_per_wave);

        switch (cfg.rows_per_wave) {
            inline 1, 2 => |R| {
                var valid_base = b.openIf(row_base.lt(cfg.n_out));
                {
                    var row_idxs: [R]Value = undefined;
                    var n_scales: [R]Value = undefined;
                    inline for (0..R) |r| {
                        const rn = row_base.add(@as(i64, @intCast(r)));
                        row_idxs[r] = rn.lt(cfg.n_out).select(rn, b.constant(.i64, cfg.n_out - 1));
                        n_scales[r] = row_idxs[r].divUnsigned(128);
                    }

                    // 1. Shared expert BF16 down_proj * shared_gate (dot2Bf16!)
                    const s_gate = sgate_ptr.addOffset(tok).ptrLoad().to(.f32);
                    const smid_base = tok.mul(cfg.s_k_in);
                    var acc0: [R]Value = @splat(fzero);
                    var acc1: [R]Value = @splat(fzero);
                    for (0..@intCast(s_k_steps)) |s| {
                        const base_off = lane_k.add(@as(i64, @intCast(s)) * elems_per_step);
                        const bf16_chunks: usize = if (elems_per_lane == 16) 2 else 1;
                        for (0..bf16_chunks) |ch| {
                            const off = base_off.add(@as(i64, @intCast(ch * 8)));
                            const sm = loadVec(b, smid_ptr, smid_base.add(off), .bf16, 8);
                            inline for (0..R) |r| {
                                const sw = loadVec(b, sw_ptr, row_idxs[r].mul(cfg.s_k_in).add(off), .bf16, 8);
                                const d = dotBf16Vec(b, sm, sw, acc0[r], acc1[r], 8, cfg.use_fdot2);
                                acc0[r] = d[0];
                                acc1[r] = d[1];
                            }
                        }
                    }
                    inline for (0..R) |r| {
                        acc0[r] = acc0[r].mul(s_gate);
                        acc1[r] = acc1[r].mul(s_gate);
                    }

                    // 2. Routed FP8 block-128 experts * routing_weights
                    const unroll_step: i64 = 1;
                    var inits: [2 * R]Value = undefined;
                    inline for (0..R) |r| {
                        inits[2 * r] = acc0[r];
                        inits[2 * r + 1] = acc1[r];
                    }
                    var outer = b.openFor(b.constant(.i64, 0), b.constant(.i64, cfg.top_k), b.constant(.i64, unroll_step), inits);
                    {
                        var cur0: [R]Value = undefined;
                        var cur1: [R]Value = undefined;
                        inline for (0..R) |r| {
                            cur0[r] = outer.carried[2 * r];
                            cur1[r] = outer.carried[2 * r + 1];
                        }

                        const u_cnt: usize = @intCast(unroll_step);
                        for (0..u_cnt) |u| {
                            const tr = tok.mul(cfg.top_k).add(outer.iv.add(@as(i64, @intCast(u))));
                            const expert_id = ids_ptr.addOffset(tr).ptrLoad().to(.i64);
                            const rw = rw_ptr.addOffset(tr).ptrLoad().to(.f32);
                            const valid_e = expert_id.ge(0);
                            const safe_e = valid_e.select(expert_id, b.constant(.i64, 0));
                            const eff_rw = valid_e.select(rw, fzero);

                            const w_expert_base = safe_e.mul(cfg.n_out * cfg.k_in);
                            const ws_expert_base = safe_e.mul(n_scale_blocks * k_scale_blocks);
                            const mid_base = tr.mul(cfg.k_in);

                            for (0..@intCast(k_steps)) |s| {
                                const step_i: i64 = @intCast(s);
                                const k_off = lane_k.add(step_i * elems_per_step);
                                const s_idx = lane_grp.add(step_i * scales_per_step);

                                if (elems_per_lane == 16) {
                                    // 128-bit FP8 load (`i32x4`) + 2 x 128-bit BF16 mid loads!
                                    var w4s: [R]Value = undefined;
                                    var scs: [R]Value = undefined;
                                    inline for (0..R) |r| {
                                        scs[r] = ws_ptr.addOffset(ws_expert_base.add(n_scales[r].mul(k_scale_blocks)).add(s_idx)).ptrLoad().to(.f32).mul(eff_rw);
                                        w4s[r] = loadFp8Words(b, w_i8_ptr, w_expert_base.add(row_idxs[r].mul(cfg.k_in)).add(k_off), 4);
                                    }
                                    var d0s: [R]Value = @splat(fzero);
                                    var d1s: [R]Value = @splat(fzero);
                                    inline for (0..2) |half| {
                                        const a8 = loadVec(b, mid_ptr, mid_base.add(k_off.add(@as(i64, @intCast(half * 8)))), .bf16, 8).to(.f32);
                                        const x0 = a8.extract(0);
                                        const x1 = a8.extract(1);
                                        const x2 = a8.extract(2);
                                        const x3 = a8.extract(3);
                                        const x4 = a8.extract(4);
                                        const x5 = a8.extract(5);
                                        const x6 = a8.extract(6);
                                        const x7 = a8.extract(7);
                                        inline for (0..R) |r| {
                                            const p0 = dotFp8Word(b, w4s[r].extract(@as(i64, @intCast(half * 2))), x0, x1, x2, x3, d0s[r], d1s[r]);
                                            const p1 = dotFp8Word(b, w4s[r].extract(@as(i64, @intCast(half * 2 + 1))), x4, x5, x6, x7, p0[0], p0[1]);
                                            d0s[r] = p1[0];
                                            d1s[r] = p1[1];
                                        }
                                    }
                                    inline for (0..R) |r| {
                                        cur0[r] = b.fma(d0s[r], scs[r], cur0[r]);
                                        cur1[r] = b.fma(d1s[r], scs[r], cur1[r]);
                                    }
                                } else {
                                    const a8 = loadVec(b, mid_ptr, mid_base.add(k_off), .bf16, 8).to(.f32);
                                    const x0 = a8.extract(0);
                                    const x1 = a8.extract(1);
                                    const x2 = a8.extract(2);
                                    const x3 = a8.extract(3);
                                    const x4 = a8.extract(4);
                                    const x5 = a8.extract(5);
                                    const x6 = a8.extract(6);
                                    const x7 = a8.extract(7);

                                    inline for (0..R) |r| {
                                        const sc = ws_ptr.addOffset(ws_expert_base.add(n_scales[r].mul(k_scale_blocks)).add(s_idx)).ptrLoad().to(.f32).mul(eff_rw);
                                        const w2 = loadFp8Words(b, w_i8_ptr, w_expert_base.add(row_idxs[r].mul(cfg.k_in)).add(k_off), 2);
                                        const d0 = dotFp8Word(b, w2.extract(0), x0, x1, x2, x3, fzero, fzero);
                                        const d1 = dotFp8Word(b, w2.extract(1), x4, x5, x6, x7, d0[0], d0[1]);
                                        cur0[r] = b.fma(d1[0], sc, cur0[r]);
                                        cur1[r] = b.fma(d1[1], sc, cur1[r]);
                                    }
                                }
                            }
                        }

                        var next: [2 * R]Value = undefined;
                        inline for (0..R) |r| {
                            next[2 * r] = cur0[r];
                            next[2 * r + 1] = cur1[r];
                        }
                        outer.yield(next);
                    }

                    var sums: [R]Value = undefined;
                    inline for (0..R) |r| {
                        const part = outer.results[2 * r].add(outer.results[2 * r + 1]);
                        sums[r] = switch (cfg.sub_width) {
                            16 => part.waveReduce(.add, 16),
                            32 => part.waveReduce(.add, 32),
                            64 => part.waveReduce(.add, 64),
                            else => unreachable,
                        };
                    }

                    var is_leader = b.openIf(lane.eq(0));
                    {
                        const out_base = tok.mul(cfg.n_out);
                        inline for (0..R) |r| {
                            const rn = row_base.add(@as(i64, @intCast(r)));
                            if (r == 0) {
                                out_ptr.addOffset(out_base.add(rn)).ptrStore(sums[r].to(.bf16));
                            } else {
                                var in_b = b.openIf(rn.lt(cfg.n_out));
                                {
                                    out_ptr.addOffset(out_base.add(rn)).ptrStore(sums[r].to(.bf16));
                                    in_b.close();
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
    }
};

/// Persistent 64-CTA pure-compute decode MoE megakernel (ZERO P2P / ZERO collectives!).
///
/// Fuses the entire local decode MoE pipeline into ONE GPU launch per layer (`-80` launches
/// across 40 layers, eliminating inter-kernel gaps while keeping `x`, `r_mid`, `s_mid`, and
/// `topk_ids`/`topk_scores` cache-resident and VGPR pressure low via runtime `openFor` loops):
///   - Stage 0: Router GEMV (`256` waves) + atomic arrive; last CTA runs wave32 Top-K Softmax
///     and releases `ctrl[1] = gen`.
///   - Stage 1: SharedExpert `gate_up` + SwiGLU + scalar `shared_gate` (100% overlapped with
///     Stage 0 Top-K on the other 63 CTAs!), then acquires `ctrl[1] >= gen` and caches `topk`
///     in LDS.
///   - Stage 2: Routed FP8 block-128 `gate_up` + SwiGLU (`r_mid`, 4 KB L2-resident) +
///     generation-counted cross-CTA barrier on `ctrl[2] >= gen * 64`.
///   - Stage 3: Routed FP8 block-128 `down_proj` + top-k combine + BF16 SharedExpert `down_proj`
///     using 16-lane sub-waves (128-bit coalesced FP8 loads, register-cached `s_mid`).
///
/// Produces the local partial `bf16[B, N_out]` and threads a single 16-byte `ctrl: i32[B, 4]`
/// generation buffer across all layers with zero memsets; the caller runs standard
/// `zml.ops.allReduceOnAxis` afterward so XLA handles all P2P and consumer fusion.
pub const FusedDecodeMoeMegakernel = struct {
    pub const Cfg = struct {
        num_experts: i64,
        top_k: i64,
        k: i64,
        r_n_half: i64,
        s_n_half: i64,
        n_out: i64,
        interleaved: bool = true,
        num_ctas: i64 = 64,
        waves_per_cta: i64 = 8,
        wave_size: i32 = 32,
        use_fdot2: bool = true,
        activation: Activation = .{ .swiglu = .{} },
    };

    pub const Kernel = fly.Kernel(Cfg, .{
        .name = "fly_fused_decode_moe_megakernel",
        .inputs = &.{
            "x",
            "w_router",
            "r_gu_w",
            "r_gu_s",
            "r_dn_w",
            "r_dn_s",
            "s_gu_w",
            "s_dn_w",
            "s_gate_w",
            "ctrl_in",
        },
        .outputs = &.{
            "out",
            "ctrl_out",
            "router_logits",
            "topk_scores",
            "topk_ids",
            "r_mid",
            "s_mid",
            "s_gate",
        },
        .run = run,
    });

    fn emitPollGeAgent(b: *Builder, ptr: Value, target: Value) void {
        var poll = b.openWhile(.{}, .{});
        {
            const obs = b.ptrLoadAtomic(ptr, .acquire, .agent);
            poll.yieldBefore(obs.lt(target), .{});
        }
        {
            b.sSleep(1);
            poll.yieldAfter(.{});
        }
    }

    fn run(b: *Builder, cfg: Cfg) fly.FinishError!void {
        const wave_sz: i64 = cfg.wave_size;
        const threads = cfg.waves_per_cta * wave_sz;
        const total_waves = cfg.num_ctas * cfg.waves_per_cta;
        const half_waves_cta = @divExact(cfg.waves_per_cta, 2); // 4
        const total_half_waves = cfg.num_ctas * half_waves_cta; // 256
        const bf16_v: i64 = 8;
        const bf16_wave_step = wave_sz * bf16_v; // 256 on wave32
        const fp8_per_lane: i64 = 16; // 128-bit (4 x i32)
        const fp8_wave_step = wave_sz * fp8_per_lane; // 512 on wave32

        std.debug.assert(cfg.wave_size == 32 or cfg.wave_size == 64);
        std.debug.assert(cfg.waves_per_cta >= 2 and @rem(cfg.waves_per_cta, 2) == 0);
        std.debug.assert(cfg.top_k > 0 and cfg.top_k <= 16);
        std.debug.assert(@rem(cfg.k, fp8_wave_step) == 0);
        std.debug.assert(@rem(cfg.r_n_half, 256) == 0);
        std.debug.assert(@rem(cfg.s_n_half, 256) == 0);
        std.debug.assert(@rem(cfg.n_out, 128) == 0);

        const bf16_k_steps = @divExact(cfg.k, bf16_wave_step);
        const fp8_k_steps = @divExact(cfg.k, fp8_wave_step);
        const scales_per_fp8_step = @divExact(fp8_wave_step, 128);
        const k_scale_blocks = @divExact(cfg.k, 128);
        const r_n_scale_blocks = @divExact(cfg.r_n_half, 128);
        const dn_k_scale_blocks = @divExact(cfg.r_n_half, 128);
        const dn_n_scale_blocks = @divExact(cfg.n_out, 128);

        b.setFastMath(true);
        const a = Kernel.args(b);
        const pid = b.blockId(.x).to(.i64);
        const tok = b.blockId(.y).to(.i64);
        const tid = b.threadId(.x).to(.i64);
        const wave_id = tid.divUnsigned(wave_sz);
        const lane = tid.remUnsigned(wave_sz);
        const global_wave = pid.mul(cfg.waves_per_cta).add(wave_id);
        const lane_k_bf16 = lane.mul(bf16_v);
        const lane_k_fp8 = lane.mul(fp8_per_lane);
        const lane_grp_fp8 = lane.divUnsigned(8); // 128 / 16 = 8 lanes per scale group
        const fzero = b.constant(.f32, 0.0);

        const x_ptr = a.x.emitIter();
        const x_base = tok.mul(cfg.k);
        const ctrl_ptr = a.ctrl_out.emitIter();
        const ctrl_base = tok.mul(4);
        const ctrl0_ptr = ctrl_ptr.addOffset(ctrl_base);
        const ctrl1_ptr = ctrl_ptr.addOffset(ctrl_base.add(1));
        const ctrl2_ptr = ctrl_ptr.addOffset(ctrl_base.add(2));

        const logits_ptr = a.router_logits.emitIter();
        const scores_ptr = a.topk_scores.emitIter();
        const ids_ptr = a.topk_ids.emitIter();
        const rmid_ptr = a.r_mid.emitIter();
        const smid_ptr = a.s_mid.emitIter();
        const sgate_ptr = a.s_gate.emitIter();

        // LDS: [0]=gen, [1]=is_last_router, [2]=bf16_k_steps, [3]=fp8_k_steps, [4]=total_gu_rows, [5]=top_k.
        // Storing small constant trip counts in LDS prevents LLVM LoopFullUnroll from
        // exploding all 4 megakernel stages into 256 VGPRs + 196B DRAM scratch spills!
        const lds_meta = b.sharedArray(.i32, 8, 16);
        const lds_ids = b.sharedArray(.i32, 16, 16);
        const lds_scores = b.sharedArray(.f32, 16, 16);

        // Read generation counter from ctrl[1] (guaranteed stable until all 64 CTAs arrive at ctrl[0]).
        var rd_gen = b.openIf(tid.eq(0));
        {
            const prev_gen = b.ptrLoadAtomic(ctrl1_ptr, .acquire, .agent);
            lds_meta.set(b.constant(.i64, 0), prev_gen.add(1));
            lds_meta.set(b.constant(.i64, 2), b.constant(.i32, bf16_k_steps));
            lds_meta.set(b.constant(.i64, 3), b.constant(.i32, fp8_k_steps));
            lds_meta.set(b.constant(.i64, 4), b.constant(.i32, cfg.top_k * cfg.r_n_half));
            lds_meta.set(b.constant(.i64, 5), b.constant(.i32, cfg.top_k));
            rd_gen.close();
        }
        b.barrier();
        const gen = lds_meta.at(b.constant(.i64, 0));
        const dyn_bf16_k_steps = lds_meta.at(b.constant(.i64, 2)).to(.i64);
        const dyn_fp8_k_steps = lds_meta.at(b.constant(.i64, 3)).to(.i64);
        const dyn_total_gu_rows = lds_meta.at(b.constant(.i64, 4)).to(.i64);
        const dyn_top_k = lds_meta.at(b.constant(.i64, 5)).to(.i64);

        // =====================================================================
        // Stage 0 + Stage 1 IN PARALLEL (all 8 waves/CTA = 512 waves busy, zero LDS!):
        //   - waves 0..3 (256 waves): Router GEMV (1 wave/row for E=256)
        //   - waves 4..7 (256 waves): SharedExpert gate_up + SwiGLU (1 wave/row for S=256)
        // =====================================================================
        const logits_base = tok.mul(cfg.num_experts);
        const smid_base = tok.mul(cfg.s_n_half);
        const half_w_idx = pid.mul(half_waves_cta).add(wave_id.remUnsigned(half_waves_cta));

        var stage01 = b.openIfElse(wave_id.lt(half_waves_cta), .{});
        {
            const w_router_ptr = a.w_router.emitIter();
            var r_row_loop = b.openFor(half_w_idx, b.constant(.i64, cfg.num_experts), b.constant(.i64, total_half_waves), .{});
            {
                const row = r_row_loop.iv;
                const w_row_base = row.mul(cfg.k);
                var rk = b.openFor(b.constant(.i64, 0), dyn_bf16_k_steps, b.constant(.i64, 1), .{ fzero, fzero });
                {
                    const k_off = rk.iv.mul(bf16_wave_step).add(lane_k_bf16);
                    const xv = loadVec(b, x_ptr, x_base.add(k_off), .bf16, bf16_v);
                    const wv = loadVec(b, w_router_ptr, w_row_base.add(k_off), .bf16, bf16_v);
                    const d = dotBf16Vec(b, xv, wv, rk.carried[0], rk.carried[1], bf16_v, cfg.use_fdot2);
                    rk.yield(.{ d[0], d[1] });
                }
                const wsum = waveReduceAdd(rk.results[0].add(rk.results[1]), cfg.wave_size);
                var is_l0 = b.openIf(lane.eq(0));
                {
                    logits_ptr.addOffset(logits_base.add(row)).ptrStore(wsum);
                    is_l0.close();
                }
                r_row_loop.close();
            }
            stage01.elseBranch();
        }
        {
            const s_gu_ptr = a.s_gu_w.emitIter();
            var s_row_loop = b.openFor(half_w_idx, b.constant(.i64, cfg.s_n_half), b.constant(.i64, total_half_waves), .{});
            {
                const row = s_row_loop.iv;
                const row_g = if (cfg.interleaved) row.mul(2) else row;
                const row_u = if (cfg.interleaved) row_g.add(1) else row.add(cfg.s_n_half);
                const wg_base = row_g.mul(cfg.k);
                const wu_base = row_u.mul(cfg.k);
                var sk = b.openFor(b.constant(.i64, 0), dyn_bf16_k_steps, b.constant(.i64, 1), .{ fzero, fzero, fzero, fzero });
                {
                    const k_off = sk.iv.mul(bf16_wave_step).add(lane_k_bf16);
                    const xv = loadVec(b, x_ptr, x_base.add(k_off), .bf16, bf16_v);
                    const wg = loadVec(b, s_gu_ptr, wg_base.add(k_off), .bf16, bf16_v);
                    const wu = loadVec(b, s_gu_ptr, wu_base.add(k_off), .bf16, bf16_v);
                    const dg = dotBf16Vec(b, xv, wg, sk.carried[0], sk.carried[1], bf16_v, cfg.use_fdot2);
                    const du = dotBf16Vec(b, xv, wu, sk.carried[2], sk.carried[3], bf16_v, cfg.use_fdot2);
                    sk.yield(.{ dg[0], dg[1], du[0], du[1] });
                }
                const g_sum = waveReduceAdd(sk.results[0].add(sk.results[1]), cfg.wave_size);
                const u_sum = waveReduceAdd(sk.results[2].add(sk.results[3]), cfg.wave_size);
                var is_l0 = b.openIf(lane.eq(0));
                {
                    const act = u_sum.mul(g_sum.mul(sigmoidScalar(b, g_sum)));
                    smid_ptr.addOffset(smid_base.add(row)).ptrStore(act.to(.bf16));
                    is_l0.close();
                }
                s_row_loop.close();
            }
            stage01.close();
        }

        b.barrier();
        var arrive_r = b.openIf(tid.eq(0));
        {
            const old = b.ptrAtomicAddAcqRel(ctrl0_ptr, b.constant(.i32, 1));
            const last_val = gen.mul(@as(i32, @intCast(cfg.num_ctas))).sub(1);
            lds_meta.set(b.constant(.i64, 1), old.eq(last_val).select(b.constant(.i32, 1), b.constant(.i32, 0)));
            arrive_r.close();
        }
        b.barrier();

        // CTA 0 wave 1 computes scalar shared_gate in parallel with last CTA's wave 0 Top-K!
        var is_sgate_wave = b.openIf(pid.eq(0).bitAnd(wave_id.eq(1)));
        {
            const s_gate_w_ptr = a.s_gate_w.emitIter();
            var gk = b.openFor(b.constant(.i64, 0), dyn_bf16_k_steps, b.constant(.i64, 1), .{ fzero, fzero });
            {
                const k_off = gk.iv.mul(bf16_wave_step).add(lane_k_bf16);
                const xv = loadVec(b, x_ptr, x_base.add(k_off), .bf16, bf16_v);
                const wv = loadVec(b, s_gate_w_ptr, k_off, .bf16, bf16_v);
                const d = dotBf16Vec(b, xv, wv, gk.carried[0], gk.carried[1], bf16_v, cfg.use_fdot2);
                gk.yield(.{ d[0], d[1] });
            }
            const g_sum = waveReduceAdd(gk.results[0].add(gk.results[1]), cfg.wave_size);
            var is_l0 = b.openIf(lane.eq(0));
            {
                sgate_ptr.addOffset(tok).ptrStore(sigmoidScalar(b, g_sum));
                is_l0.close();
            }
            is_sgate_wave.close();
        }

        var is_last_cta = b.openIf(lds_meta.at(b.constant(.i64, 1)).ne(0));
        {
            var is_w0 = b.openIf(wave_id.eq(0));
            {
                emitRouterTopKSoftmaxWave(b, cfg.num_experts, cfg.top_k, cfg.wave_size, tok, lane, logits_ptr, scores_ptr, ids_ptr);
                is_w0.close();
            }
            b.barrier();
            var rel_topk = b.openIf(tid.eq(0));
            {
                b.ptrStoreAtomic(ctrl1_ptr, gen, .release, .agent);
                rel_topk.close();
            }
            is_last_cta.close();
        }

        // Wait for Top-K scores/ids and cache in LDS.
        var wait_topk = b.openIf(tid.eq(0));
        {
            emitPollGeAgent(b, ctrl1_ptr, gen);
            wait_topk.close();
        }
        b.barrier();

        var cache_topk = b.openIf(tid.lt(cfg.top_k));
        {
            const off = tok.mul(cfg.top_k).add(tid);
            lds_ids.set(tid, ids_ptr.addOffset(off).ptrLoad());
            lds_scores.set(tid, scores_ptr.addOffset(off).ptrLoad());
            cache_topk.close();
        }
        b.barrier();

        // =====================================================================
        // Stage 2: Routed FP8 block-128 gate_up + SwiGLU across ALL 512 waves
        // (dynamic bounds keep VGPRs low and scratch spills at 0!).
        // =====================================================================
        const r_gu_i8_ptr = b.recast(a.r_gu_w.emitIter(), .i8);
        const r_gu_s_ptr = a.r_gu_s.emitIter();
        const swiglu = cfg.activation.swiglu;

        var gu_loop = b.openFor(global_wave, dyn_total_gu_rows, b.constant(.i64, total_waves), .{});
        {
            const flat_row = gu_loop.iv;
            const e_idx = flat_row.divUnsigned(cfg.r_n_half);
            const n_row = flat_row.remUnsigned(cfg.r_n_half);
            const expert_id = lds_ids.at(e_idx).to(.i64);
            var live_e = b.openIf(expert_id.ge(0));
            {
                const w_expert_base = expert_id.mul(2 * cfg.r_n_half * cfg.k);
                const ws_expert_base = expert_id.mul(2 * r_n_scale_blocks * k_scale_blocks);
                const out_e_base = tok.mul(cfg.top_k).add(e_idx).mul(cfg.r_n_half);
                const n_scale_g = n_row.divUnsigned(128);
                const n_scale_u = n_scale_g.add(r_n_scale_blocks);
                const w_gate_row = w_expert_base.add(n_row.mul(cfg.k));
                const w_up_row = w_gate_row.add(cfg.r_n_half * cfg.k);
                const ws_gate_row = ws_expert_base.add(n_scale_g.mul(k_scale_blocks));
                const ws_up_row = ws_expert_base.add(n_scale_u.mul(k_scale_blocks));

                var fk = b.openFor(b.constant(.i64, 0), dyn_fp8_k_steps, b.constant(.i64, 1), .{ fzero, fzero, fzero, fzero });
                {
                    const step = fk.iv;
                    const k_off = step.mul(fp8_wave_step).add(lane_k_fp8);
                    const s_idx = step.mul(scales_per_fp8_step).add(lane_grp_fp8);

                    const sg = r_gu_s_ptr.addOffset(ws_gate_row.add(s_idx)).ptrLoad().to(.f32);
                    const su = r_gu_s_ptr.addOffset(ws_up_row.add(s_idx)).ptrLoad().to(.f32);
                    const wg4 = loadFp8Words(b, r_gu_i8_ptr, w_gate_row.add(k_off), 4);
                    const wu4 = loadFp8Words(b, r_gu_i8_ptr, w_up_row.add(k_off), 4);

                    var step_g0 = fzero;
                    var step_g1 = fzero;
                    var step_u0 = fzero;
                    var step_u1 = fzero;
                    inline for (0..4) |wi_u| {
                        const wi: i64 = @intCast(wi_u);
                        const x4 = loadVec(b, x_ptr, x_base.add(k_off.add(wi * 4)), .bf16, 4).to(.f32);
                        const x0 = x4.extract(0);
                        const x1 = x4.extract(1);
                        const x2 = x4.extract(2);
                        const x3 = x4.extract(3);
                        const dg = dotFp8Word(b, wg4.extract(wi), x0, x1, x2, x3, step_g0, step_g1);
                        const du = dotFp8Word(b, wu4.extract(wi), x0, x1, x2, x3, step_u0, step_u1);
                        step_g0 = dg[0];
                        step_g1 = dg[1];
                        step_u0 = du[0];
                        step_u1 = du[1];
                    }

                    fk.yield(.{
                        b.fma(step_g0, sg, fk.carried[0]),
                        b.fma(step_g1, sg, fk.carried[1]),
                        b.fma(step_u0, su, fk.carried[2]),
                        b.fma(step_u1, su, fk.carried[3]),
                    });
                }

                const gate_raw = waveReduceAdd(fk.results[0].add(fk.results[1]), cfg.wave_size);
                const up_raw = waveReduceAdd(fk.results[2].add(fk.results[3]), cfg.wave_size);
                var is_l0 = b.openIf(lane.eq(0));
                {
                    var gate = gate_raw;
                    var up = up_raw;
                    if (swiglu.limit) |limit| {
                        gate = gate.minNum(b.constant(.f32, limit));
                        up = up.minNum(b.constant(.f32, limit)).maxNum(b.constant(.f32, -limit));
                    }
                    if (swiglu.bias) |bias| {
                        up = up.add(b.constant(.f32, bias));
                    }
                    const act = up.mul(gate.mul(sigmoidScalar(b, gate)));
                    rmid_ptr.addOffset(out_e_base.add(n_row)).ptrStore(act.to(.bf16));
                    is_l0.close();
                }
                live_e.close();
            }
            gu_loop.close();
        }

        // Cross-CTA device barrier: all r_mid, s_mid, and s_gate ready in L2.
        b.barrier();
        var sync_gu = b.openIf(tid.eq(0));
        {
            _ = b.ptrAtomicAddAcqRel(ctrl2_ptr, b.constant(.i32, 1));
            const gu_target = gen.mul(@as(i32, @intCast(cfg.num_ctas)));
            emitPollGeAgent(b, ctrl2_ptr, gu_target);
            sync_gu.close();
        }
        b.barrier();

        // =====================================================================
        // Stage 3: Routed FP8 block-128 down_proj + top-k combine + BF16
        // SharedExpert down_proj * shared_gate using 16-lane sub-waves (1,024
        // sub-waves total -> 2 rows/sub-wave for N_out = 2048).
        // =====================================================================
        const sub_w: i64 = 16;
        const subs_per_cta = @divExact(threads, sub_w); // 16
        const total_subs = cfg.num_ctas * subs_per_cta; // 1,024
        const sub_id = tid.divUnsigned(sub_w);
        const sub_lane = tid.remUnsigned(sub_w);
        const global_sub = pid.mul(subs_per_cta).add(sub_id);
        const sub_lane_k = sub_lane.mul(16); // 16 elems/lane -> 256 elems/step
        const sub_lane_grp = sub_lane.divUnsigned(8); // 8 lanes per block-128 group
        const r_dn_steps = @divExact(cfg.r_n_half, 256);
        const s_dn_steps = @divExact(cfg.s_n_half, 256);

        const r_dn_i8_ptr = b.recast(a.r_dn_w.emitIter(), .i8);
        const r_dn_s_ptr = a.r_dn_s.emitIter();
        const s_dn_ptr = a.s_dn_w.emitIter();
        const out_ptr = a.out.emitIter();
        const out_base = tok.mul(cfg.n_out);
        const s_gate_val = sgate_ptr.addOffset(tok).ptrLoad().to(.f32);

        // Fast 2-row fused path when n_out == 2 * total_subs and r_n_half == 256, s_n_half == 256:
        // dynamic top_k bound prevents LLVM LoopFullUnroll while keeping 2x FP8 MLP & zero spills!
        if (cfg.n_out == 2 * total_subs and r_dn_steps == 1 and s_dn_steps == 1) {
            const row0 = global_sub.mul(2);
            const row1 = row0.add(1);
            // Adjacent even/odd rows always share the same block-128 scale group!
            const n_scale = row0.divUnsigned(128);

            // 1. SharedExpert BF16 down_proj * shared_gate for both rows (low peak VGPRs)
            var init_r0_0 = fzero;
            var init_r0_1 = fzero;
            var init_r1_0 = fzero;
            var init_r1_1 = fzero;
            inline for (0..2) |half| {
                const off = sub_lane_k.add(@as(i64, @intCast(half * 8)));
                const sm = loadVec(b, smid_ptr, smid_base.add(off), .bf16, 8);
                const sw0 = loadVec(b, s_dn_ptr, row0.mul(cfg.s_n_half).add(off), .bf16, 8);
                const sw1 = loadVec(b, s_dn_ptr, row1.mul(cfg.s_n_half).add(off), .bf16, 8);
                const d0 = dotBf16Vec(b, sm, sw0, init_r0_0, init_r0_1, 8, cfg.use_fdot2);
                const d1 = dotBf16Vec(b, sm, sw1, init_r1_0, init_r1_1, 8, cfg.use_fdot2);
                init_r0_0 = d0[0];
                init_r0_1 = d0[1];
                init_r1_0 = d1[0];
                init_r1_1 = d1[1];
            }
            init_r0_0 = init_r0_0.mul(s_gate_val);
            init_r0_1 = init_r0_1.mul(s_gate_val);
            init_r1_0 = init_r1_0.mul(s_gate_val);
            init_r1_1 = init_r1_1.mul(s_gate_val);

            // 2. Routed FP8 block-128 down_proj for both rows (2x back-to-back 128-bit FP8 loads!)
            var d_eloop = b.openFor(b.constant(.i64, 0), dyn_top_k, b.constant(.i64, 1), .{ init_r0_0, init_r0_1, init_r1_0, init_r1_1 });
            {
                const e_idx = d_eloop.iv;
                const expert_id = lds_ids.at(e_idx).to(.i64);
                const rw = lds_scores.at(e_idx).to(.f32);
                const valid_e = expert_id.ge(0);
                const safe_e = valid_e.select(expert_id, b.constant(.i64, 0));
                const eff_rw = valid_e.select(rw, fzero);

                const w_e_base = safe_e.mul(cfg.n_out * cfg.r_n_half);
                const ws_e_base = safe_e.mul(dn_n_scale_blocks * dn_k_scale_blocks);
                const mid_base = tok.mul(cfg.top_k).add(e_idx).mul(cfg.r_n_half);

                const sc = r_dn_s_ptr.addOffset(ws_e_base.add(n_scale.mul(dn_k_scale_blocks)).add(sub_lane_grp)).ptrLoad().to(.f32).mul(eff_rw);
                const w4_0 = loadFp8Words(b, r_dn_i8_ptr, w_e_base.add(row0.mul(cfg.r_n_half)).add(sub_lane_k), 4);
                const w4_1 = loadFp8Words(b, r_dn_i8_ptr, w_e_base.add(row1.mul(cfg.r_n_half)).add(sub_lane_k), 4);

                var d0_0 = fzero;
                var d0_1 = fzero;
                var d1_0 = fzero;
                var d1_1 = fzero;
                inline for (0..4) |wi_u| {
                    const wi: i64 = @intCast(wi_u);
                    const a4 = loadVec(b, rmid_ptr, mid_base.add(sub_lane_k.add(wi * 4)), .bf16, 4).to(.f32);
                    const x0 = a4.extract(0);
                    const x1 = a4.extract(1);
                    const x2 = a4.extract(2);
                    const x3 = a4.extract(3);
                    const p0 = dotFp8Word(b, w4_0.extract(wi), x0, x1, x2, x3, d0_0, d0_1);
                    const p1 = dotFp8Word(b, w4_1.extract(wi), x0, x1, x2, x3, d1_0, d1_1);
                    d0_0 = p0[0];
                    d0_1 = p0[1];
                    d1_0 = p1[0];
                    d1_1 = p1[1];
                }
                d_eloop.yield(.{
                    b.fma(d0_0, sc, d_eloop.carried[0]),
                    b.fma(d0_1, sc, d_eloop.carried[1]),
                    b.fma(d1_0, sc, d_eloop.carried[2]),
                    b.fma(d1_1, sc, d_eloop.carried[3]),
                });
            }

            const total0 = d_eloop.results[0].add(d_eloop.results[1]).waveReduce(.add, 16);
            const total1 = d_eloop.results[2].add(d_eloop.results[3]).waveReduce(.add, 16);
            var is_sub0 = b.openIf(sub_lane.eq(0));
            {
                out_ptr.addOffset(out_base.add(row0)).ptrStore(total0.to(.bf16));
                out_ptr.addOffset(out_base.add(row1)).ptrStore(total1.to(.bf16));
                is_sub0.close();
            }
            return;
        }

        var out_row_loop = b.openFor(global_sub, b.constant(.i64, cfg.n_out), b.constant(.i64, total_subs), .{});
        {
            const row = out_row_loop.iv;
            const n_scale = row.divUnsigned(128);

            // 1. SharedExpert BF16 down_proj * shared_gate
            const sw_row = row.mul(cfg.s_n_half);
            var sloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, s_dn_steps), b.constant(.i64, 1), .{ fzero, fzero });
            {
                const k_off = sloop.iv.mul(256).add(sub_lane_k);
                const sm0 = loadVec(b, smid_ptr, smid_base.add(k_off), .bf16, 8);
                const sw0 = loadVec(b, s_dn_ptr, sw_row.add(k_off), .bf16, 8);
                const d0 = dotBf16Vec(b, sm0, sw0, sloop.carried[0], sloop.carried[1], 8, cfg.use_fdot2);
                const sm1 = loadVec(b, smid_ptr, smid_base.add(k_off.add(8)), .bf16, 8);
                const sw1 = loadVec(b, s_dn_ptr, sw_row.add(k_off.add(8)), .bf16, 8);
                const d1 = dotBf16Vec(b, sm1, sw1, d0[0], d0[1], 8, cfg.use_fdot2);
                sloop.yield(.{ d1[0], d1[1] });
            }
            const acc0 = sloop.results[0].mul(s_gate_val);
            const acc1 = sloop.results[1].mul(s_gate_val);

            // 2. Routed FP8 block-128 down_proj * routing_weights
            var d_eloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, cfg.top_k), b.constant(.i64, 1), .{ acc0, acc1 });
            {
                const e_idx = d_eloop.iv;
                const expert_id = lds_ids.at(e_idx).to(.i64);
                const rw = lds_scores.at(e_idx).to(.f32);
                const valid_e = expert_id.ge(0);
                const safe_e = valid_e.select(expert_id, b.constant(.i64, 0));
                const eff_rw = valid_e.select(rw, fzero);

                const w_row_base = safe_e.mul(cfg.n_out * cfg.r_n_half).add(row.mul(cfg.r_n_half));
                const ws_row_base = safe_e.mul(dn_n_scale_blocks * dn_k_scale_blocks).add(n_scale.mul(dn_k_scale_blocks));
                const mid_base = tok.mul(cfg.top_k).add(e_idx).mul(cfg.r_n_half);

                var dk = b.openFor(b.constant(.i64, 0), b.constant(.i64, r_dn_steps), b.constant(.i64, 1), .{ d_eloop.carried[0], d_eloop.carried[1] });
                {
                    const k_off = dk.iv.mul(256).add(sub_lane_k);
                    const s_idx = dk.iv.mul(2).add(sub_lane_grp);
                    const sc = r_dn_s_ptr.addOffset(ws_row_base.add(s_idx)).ptrLoad().to(.f32).mul(eff_rw);
                    const w4 = loadFp8Words(b, r_dn_i8_ptr, w_row_base.add(k_off), 4);
                    var d0 = fzero;
                    var d1 = fzero;
                    inline for (0..2) |half| {
                        const a8 = loadVec(b, rmid_ptr, mid_base.add(k_off.add(@as(i64, @intCast(half * 8)))), .bf16, 8).to(.f32);
                        const p0 = dotFp8Word(b, w4.extract(@as(i64, @intCast(half * 2))), a8.extract(0), a8.extract(1), a8.extract(2), a8.extract(3), d0, d1);
                        const p1 = dotFp8Word(b, w4.extract(@as(i64, @intCast(half * 2 + 1))), a8.extract(4), a8.extract(5), a8.extract(6), a8.extract(7), p0[0], p0[1]);
                        d0 = p1[0];
                        d1 = p1[1];
                    }
                    dk.yield(.{ b.fma(d0, sc, dk.carried[0]), b.fma(d1, sc, dk.carried[1]) });
                }
                d_eloop.yield(.{ dk.results[0], dk.results[1] });
            }

            const total = d_eloop.results[0].add(d_eloop.results[1]).waveReduce(.add, 16);
            var is_sub0 = b.openIf(sub_lane.eq(0));
            {
                out_ptr.addOffset(out_base.add(row)).ptrStore(total.to(.bf16));
                is_sub0.close();
            }
            out_row_loop.close();
        }
    }
};

//! XeGPU SIMD16 K-streaming decode GEMV kernel (`DecodeGemv`).
//!
//! Designed for skinny decode (`tokens <= 4` or `routes <= 16`) and arbitrary-K
//! fallback shapes (including `f32` activations and non-16-aligned K):
//! - Streams contiguous K across SIMD16 lanes (64B–128B coalesced cache lines)
//!   with 8 subgroups/WG (`128` threads) x 4 output rows/subgroup (`BN = 32`),
//!   achieving 4x activation reuse in registers and < 40 GRFs (zero spills).
//! - Directly indexes `local_ids[r]` without an argsort/gather pass; skips `-1`
//!   or out-of-range unrouted slots immediately without reading any weights.
//! - Supports all 8 quantization/dtype modes (`bf16`/`f16`/`f32`, `fp8_per_tensor`,
//!   `fp8_per_channel`, `fp8_block128`, `fp8_block32`, `mxfp8`, `mxfp4`, `nvfp4`),
//!   all scale dtypes (`f32`, `bf16`, `e8m0`, `e4m3`), optional biases, and optional
//!   global scales (scalar, `[E]`, or `[E, 2]`).

const std = @import("std");

const common = @import("common.zig");
const xe = common.xe;
const ActScaleMode = common.ActScaleMode;
const BiasMode = common.BiasMode;
const Builder = common.Builder;
const DType = common.DType;
const FinishError = common.FinishError;
const GlobalScaleMode = common.GlobalScaleMode;
const QuantMode = common.QuantMode;
const ScaleDType = common.ScaleDType;
const Value = common.Value;

pub const DecodeGemv = struct {
    pub const sgs_per_wg: i64 = 8;
    pub const rows_per_sg: i64 = 4;
    pub const tile_n: i64 = sgs_per_wg * rows_per_sg; // 32
    pub const wg_threads: i64 = sgs_per_wg * 16; // 128

    pub const Config = struct {
        num_routes: i64,
        topk: i64,
        num_experts: i64,
        n: i64,
        k: i64,
        act_dtype: DType,
        quant_mode: QuantMode,
        scale_dtype: ScaleDType,
        /// False when `fp8_per_tensor` has a single shared scale `[1, 1, 1]`.
        scale_per_expert: bool = true,
        global_scale_mode: GlobalScaleMode = .none,
        act_scale_mode: ActScaleMode = .none,
        bias_mode: BiasMode = .none,
        /// True for gate/up (reads `x[r / topk]`), false for down (reads `x[r]`).
        is_gate_up: bool = true,
        /// True when `w` is passed packed as `[E, N, K / weightsPerDword]` `i32`.
        packed_w_i32: bool = true,
    };

    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_moe_decode_gemv",
        .inputs = &.{ "x", "act_scales", "w", "scales", "global_scale", "bias", "local_ids" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Config) FinishError!void {
        if (cfg.act_scale_mode == .block128) std.debug.assert(cfg.quant_mode == .fp8_block128);
        const a = Kernel.args(b);

        const r = b.blockId(.y);
        const n_blk = b.blockId(.x);
        const tid = b.threadId(.x);
        const sg = tid.divUnsigned(16);
        const lane = tid.remUnsigned(16);

        const zero_i32 = b.constant(.i32, 0);
        const zero_f32 = b.constant(.f32, 0.0);
        const e_i32 = b.memrefLoad(a.local_ids, .{r});
        const is_valid_route = e_i32.ge(zero_i32).bitAnd(e_i32.lt(b.constant(.i32, cfg.num_experts)));

        var route_if = b.openIf(is_valid_route);
        {
            const e = e_i32.toIndex();
            const x_row = if (cfg.is_gate_up) r.divUnsigned(cfg.topk) else r;
            const n_sg = n_blk.mul(tile_n).add(sg.mul(rows_per_sg));
            const max_n_idx = b.index(cfg.n - 1);

            var n_safe: [rows_per_sg]Value = undefined;
            inline for (0..rows_per_sg) |ri| {
                const ni = if (ri == 0) n_sg else n_sg.add(@as(i64, @intCast(ri)));
                n_safe[ri] = ni.min(max_n_idx);
            }

            var init_acc: [rows_per_sg]Value = undefined;
            inline for (0..rows_per_sg) |ri| init_acc[ri] = zero_f32;

            const final_acc = switch (cfg.quant_mode) {
                .none => if (cfg.packed_w_i32 and (cfg.act_dtype == .bf16 or cfg.act_dtype == .f16))
                    emitLoopUnquantPacked(b, cfg, a, e, x_row, n_safe, lane, init_acc)
                else
                    emitLoopUnquantScalar(b, cfg, a, e, x_row, n_safe, lane, init_acc),
                .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => if (cfg.packed_w_i32)
                    emitLoopFp8Packed(b, cfg, a, e, x_row, n_safe, lane, init_acc)
                else
                    emitLoopFp8Scalar(b, cfg, a, e, x_row, n_safe, lane, init_acc),
                .mxfp4, .nvfp4 => emitLoopFp4Packed(b, cfg, a, e, x_row, n_safe, lane, init_acc),
            };

            // Subgroup reduction & epilogue (scale, global_scale, bias, store).
            const lane_is_0 = lane.eq(b.index(0));
            const n_lim = b.index(cfg.n);
            const half_n = b.index(@divFloor(cfg.n, 2));
            const scale_e = if (cfg.scale_per_expert) e else b.index(0);
            const act_row_scale: ?Value = if (cfg.act_scale_mode == .per_row)
                b.memrefLoad(a.act_scales, .{ x_row, b.index(0) })
            else
                null;

            inline for (0..rows_per_sg) |ri| {
                const ni = if (ri == 0) n_sg else n_sg.add(@as(i64, @intCast(ri)));
                const sum_raw = common.warpSum16(final_acc[ri]);
                var store_if = b.openIf(lane_is_0.bitAnd(ni.lt(n_lim)));
                {
                    var val = sum_raw;
                    switch (cfg.quant_mode) {
                        .fp8_per_tensor => {
                            const s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ scale_e, b.index(0), b.index(0) });
                            val = val.mul(s);
                        },
                        .fp8_per_channel => {
                            const s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, ni, b.index(0) });
                            val = val.mul(s);
                        },
                        else => {},
                    }
                    switch (cfg.global_scale_mode) {
                        .none => {},
                        .per_expert => {
                            const gs = b.memrefLoad(a.global_scale, .{ e, b.index(0) });
                            val = val.mul(gs);
                        },
                        .per_expert_pair => {
                            const half_idx = ni.ge(half_n).select(b.index(1), b.index(0));
                            const gs = b.memrefLoad(a.global_scale, .{ e, half_idx });
                            val = val.mul(gs);
                        },
                    }
                    if (act_row_scale) |as| val = val.mul(as);
                    switch (cfg.bias_mode) {
                        .none => {},
                        .per_expert => val = val.add(b.memrefLoad(a.bias, .{ e, ni })),
                        .shared => val = val.add(b.memrefLoad(a.bias, .{ b.index(0), ni })),
                    }
                    b.memrefStore(val.to(cfg.act_dtype), a.out, .{ r, ni });
                    store_if.close();
                }
            }

            route_if.close();
        }
    }

    fn emitLoopUnquantPacked(
        b: *Builder,
        cfg: Config,
        a: Kernel.Args,
        e: Value,
        x_row: Value,
        n_safe: [rows_per_sg]Value,
        lane: Value,
        init_acc: [rows_per_sg]Value,
    ) [rows_per_sg]Value {
        const k_dwords = @divExact(cfg.k, 2);
        const k_dwords_idx = b.index(k_dwords);
        var loop = b.openFor(b.index(0), k_dwords_idx, b.index(16), init_acc);
        {
            const dw = loop.iv.add(lane);
            var in_k = b.openIfElse(dw.lt(k_dwords_idx), .{ b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32) });
            {
                const k0 = dw.mul(2);
                const x0 = b.memrefLoad(a.x, .{ x_row, k0 }).to(.f32);
                const x1 = b.memrefLoad(a.x, .{ x_row, k0.add(1) }).to(.f32);

                var next: [rows_per_sg]Value = undefined;
                inline for (0..rows_per_sg) |ri| {
                    const w_dw = b.memrefLoad(a.w, .{ e, n_safe[ri], dw });
                    const w_pair = common.decode1HalfDwordTo2F32(b, w_dw, cfg.act_dtype);
                    const acc1 = x0.fma(w_pair[0], loop.carried[ri]);
                    next[ri] = x1.fma(w_pair[1], acc1);
                }
                in_k.yieldThen(next);
            }
            {
                in_k.yieldElse(loop.carried);
            }
            loop.yield(in_k.results);
        }
        return loop.results;
    }

    fn emitLoopUnquantScalar(
        b: *Builder,
        cfg: Config,
        a: Kernel.Args,
        e: Value,
        x_row: Value,
        n_safe: [rows_per_sg]Value,
        lane: Value,
        init_acc: [rows_per_sg]Value,
    ) [rows_per_sg]Value {
        const k_idx = b.index(cfg.k);
        var loop = b.openFor(b.index(0), k_idx, b.index(16), init_acc);
        {
            const col = loop.iv.add(lane);
            var in_k = b.openIfElse(col.lt(k_idx), .{ b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32) });
            {
                const xv = b.memrefLoad(a.x, .{ x_row, col }).to(.f32);
                var next: [rows_per_sg]Value = undefined;
                inline for (0..rows_per_sg) |ri| {
                    const wv = b.memrefLoad(a.w, .{ e, n_safe[ri], col }).to(.f32);
                    next[ri] = xv.fma(wv, loop.carried[ri]);
                }
                in_k.yieldThen(next);
            }
            {
                in_k.yieldElse(loop.carried);
            }
            loop.yield(in_k.results);
        }
        return loop.results;
    }

    fn emitLoopFp8Packed(
        b: *Builder,
        cfg: Config,
        a: Kernel.Args,
        e: Value,
        x_row: Value,
        n_safe: [rows_per_sg]Value,
        lane: Value,
        init_acc: [rows_per_sg]Value,
    ) [rows_per_sg]Value {
        const k_dwords = @divExact(cfg.k, 4);
        const k_dwords_idx = b.index(k_dwords);
        var loop = b.openFor(b.index(0), k_dwords_idx, b.index(16), init_acc);
        {
            const dw = loop.iv.add(lane);
            var in_k = b.openIfElse(dw.lt(k_dwords_idx), .{ b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32) });
            {
                const k_elem = dw.mul(4);
                var xv: [4]Value = undefined;
                inline for (0..4) |j| {
                    const kj = if (j == 0) k_elem else k_elem.add(@as(i64, @intCast(j)));
                    xv[j] = b.memrefLoad(a.x, .{ x_row, kj }).to(.f32);
                }

                const act_s: ?Value = if (cfg.act_scale_mode == .block128)
                    b.memrefLoad(a.act_scales, .{ x_row, k_elem.divUnsigned(128) })
                else
                    null;

                var next: [rows_per_sg]Value = undefined;
                inline for (0..rows_per_sg) |ri| {
                    const w_dw = b.memrefLoad(a.w, .{ e, n_safe[ri], dw });
                    const wv = common.decode1Fp8DwordTo4F32(b, w_dw);
                    var dot4 = xv[0].mul(wv[0]);
                    dot4 = xv[1].fma(wv[1], dot4);
                    dot4 = xv[2].fma(wv[2], dot4);
                    dot4 = xv[3].fma(wv[3], dot4);

                    next[ri] = switch (cfg.quant_mode) {
                        .fp8_block128 => blk: {
                            var s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, n_safe[ri].divUnsigned(128), k_elem.divUnsigned(128) });
                            if (act_s) |as| s = s.mul(as);
                            break :blk dot4.fma(s, loop.carried[ri]);
                        },
                        .fp8_block32 => blk: {
                            const s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, n_safe[ri].divUnsigned(32), k_elem.divUnsigned(32) });
                            break :blk dot4.fma(s, loop.carried[ri]);
                        },
                        .mxfp8 => blk: {
                            const s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, n_safe[ri], k_elem.divUnsigned(32) });
                            break :blk dot4.fma(s, loop.carried[ri]);
                        },
                        else => loop.carried[ri].add(dot4),
                    };
                }
                in_k.yieldThen(next);
            }
            {
                in_k.yieldElse(loop.carried);
            }
            loop.yield(in_k.results);
        }
        return loop.results;
    }

    fn emitLoopFp8Scalar(
        b: *Builder,
        cfg: Config,
        a: Kernel.Args,
        e: Value,
        x_row: Value,
        n_safe: [rows_per_sg]Value,
        lane: Value,
        init_acc: [rows_per_sg]Value,
    ) [rows_per_sg]Value {
        const k_idx = b.index(cfg.k);
        var loop = b.openFor(b.index(0), k_idx, b.index(16), init_acc);
        {
            const col = loop.iv.add(lane);
            var in_k = b.openIfElse(col.lt(k_idx), .{ b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32) });
            {
                const xv = b.memrefLoad(a.x, .{ x_row, col }).to(.f32);
                const act_s: ?Value = if (cfg.act_scale_mode == .block128)
                    b.memrefLoad(a.act_scales, .{ x_row, col.divUnsigned(128) })
                else
                    null;
                var next: [rows_per_sg]Value = undefined;
                inline for (0..rows_per_sg) |ri| {
                    const w_byte = b.memrefLoad(a.w, .{ e, n_safe[ri], col }).toUnsigned(.i32);
                    const wv = common.decodeE4M3U32ToF32(b, w_byte);
                    const prod = xv.mul(wv);
                    next[ri] = switch (cfg.quant_mode) {
                        .fp8_block128 => blk: {
                            var s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, n_safe[ri].divUnsigned(128), col.divUnsigned(128) });
                            if (act_s) |as| s = s.mul(as);
                            break :blk prod.fma(s, loop.carried[ri]);
                        },
                        .fp8_block32 => blk: {
                            const s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, n_safe[ri].divUnsigned(32), col.divUnsigned(32) });
                            break :blk prod.fma(s, loop.carried[ri]);
                        },
                        .mxfp8 => blk: {
                            const s = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, n_safe[ri], col.divUnsigned(32) });
                            break :blk prod.fma(s, loop.carried[ri]);
                        },
                        else => loop.carried[ri].add(prod),
                    };
                }
                in_k.yieldThen(next);
            }
            {
                in_k.yieldElse(loop.carried);
            }
            loop.yield(in_k.results);
        }
        return loop.results;
    }

    fn emitLoopFp4Packed(
        b: *Builder,
        cfg: Config,
        a: Kernel.Args,
        e: Value,
        x_row: Value,
        n_safe: [rows_per_sg]Value,
        lane: Value,
        init_acc: [rows_per_sg]Value,
    ) [rows_per_sg]Value {
        const k_dwords = @divExact(cfg.k, 8);
        const k_dwords_idx = b.index(k_dwords);
        const block_size: i64 = if (cfg.quant_mode == .nvfp4) 16 else 32;
        var loop = b.openFor(b.index(0), k_dwords_idx, b.index(16), init_acc);
        {
            const dw = loop.iv.add(lane);
            var in_k = b.openIfElse(dw.lt(k_dwords_idx), .{ b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32), b.scalarTy(.f32) });
            {
                const k_elem = dw.mul(8);
                var xv: [8]Value = undefined;
                inline for (0..8) |j| {
                    const kj = if (j == 0) k_elem else k_elem.add(@as(i64, @intCast(j)));
                    xv[j] = b.memrefLoad(a.x, .{ x_row, kj }).to(.f32);
                }
                const s_k = k_elem.divUnsigned(block_size);

                var next: [rows_per_sg]Value = undefined;
                inline for (0..rows_per_sg) |ri| {
                    const w_dw = b.memrefLoad(a.w, .{ e, n_safe[ri], dw });
                    const wv = common.decode1Fp4DwordTo8F32(b, w_dw);
                    var s0 = xv[0].mul(wv[0]);
                    var s1 = xv[1].mul(wv[1]);
                    s0 = xv[2].fma(wv[2], s0);
                    s1 = xv[3].fma(wv[3], s1);
                    s0 = xv[4].fma(wv[4], s0);
                    s1 = xv[5].fma(wv[5], s1);
                    s0 = xv[6].fma(wv[6], s0);
                    s1 = xv[7].fma(wv[7], s1);
                    const dot8 = s0.add(s1);
                    const sc = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ e, n_safe[ri], s_k });
                    next[ri] = dot8.fma(sc, loop.carried[ri]);
                }
                in_k.yieldThen(next);
            }
            {
                in_k.yieldElse(loop.carried);
            }
            loop.yield(in_k.results);
        }
        return loop.results;
    }
};

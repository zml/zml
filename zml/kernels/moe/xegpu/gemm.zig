//! Intel Xe2 (Battlemage, SIMD16) XMX DPAS grouped GEMM kernel (`GroupedGemmDpas`).
//!
//! Operates on expert-sorted activations `a_perm[R, K]` and the M-tile descriptor
//! `tile_table[max_tiles, 4]` emitted by `ArgsortTiles`:
//! - **Zero-SLM 2D block transpose weight loads**: views weights `[E, N, K]` as
//!   per-expert 2D `i32` (`[N, K / weightsPerDword]`) and issues `xegpu.load_nd`
//!   (`16x8xi32`, `transpose = [1, 0]`) directly into DPAS column-per-lane order
//!   (16 BF16/F16, 32 FP8, or 64 FP4 weights per lane per load!).
//! - **In-register branch-free dequantization**: unpacks FP8 (`f8e4m3fn`) and FP4
//!   (`f4e2m1fn`) directly to `bf16` or `f16` DPAS B fragments with zero SLM
//!   staging and full FP32 block-scale accumulation (`fp8_block128`, `fp8_block32`,
//!   `mxfp8`, `mxfp4`, `nvfp4`, `fp8_per_tensor`, `fp8_per_channel`).
//! - **3 GRF-safe tile geometries** (all 4 subgroups = 64 threads/WG, <= 88 GRFs,
//!   zero spills in 128-GRF mode):
//!   - `BM = 8,  BN = 64` (`sg_m=1, sg_n=4, m_tiles=1, n_tiles=1`): medium batches
//!   - `BM = 16, BN = 64` (`sg_m=2, sg_n=2, m_tiles=1, n_tiles=2`): standard prefill
//!   - `BM = 32, BN = 64` (`sg_m=2, sg_n=2, m_tiles=2, n_tiles=2`): large prefill
//! - **Safe non-aligned fallback**: when `K` or `N` doesn't meet Xe2 LSC 2D block
//!   surface pitch requirements (`row_bytes >= 64`, 16B pitch, 64B expert stride),
//!   transparently loads DPAS fragments via coalesced `memref.load` while keeping
//!   full XMX `xegpu.dpas` execution!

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

pub const GroupedGemmDpas = struct {
    pub const dpas_m: i64 = 8;
    pub const dpas_n: i64 = 16;
    pub const dpas_k: i64 = 16;
    pub const tile_n: i64 = 64;
    pub const wg_threads: i64 = 64; // 4 SIMD16 subgroups per workgroup

    pub const Config = struct {
        num_routes: i64,
        num_experts: i64,
        n: i64,
        k: i64,
        act_dtype: DType,
        quant_mode: QuantMode,
        scale_dtype: ScaleDType,
        scale_per_expert: bool = true,
        global_scale_mode: GlobalScaleMode = .none,
        act_scale_mode: ActScaleMode = .none,
        bias_mode: BiasMode = .none,
        /// M rows per tile: 8, 16, or 32.
        bm: i64 = 16,
    };

    pub const Kernel = xe.Kernel(Config, .{
        .name = "xegpu_moe_grouped_gemm_dpas",
        .inputs = &.{ "a_perm", "act_scales", "w", "scales", "global_scale", "bias", "tile_table" },
        .outputs = &.{"out"},
        .run = run,
    });

    const Tiling = struct {
        sg_m: i64,
        sg_n: i64,
        m_tiles: usize,
        n_tiles: usize,
    };

    fn run(b: *Builder, cfg: Config) FinishError!void {
        std.debug.assert(cfg.act_dtype == .bf16 or cfg.act_dtype == .f16);
        std.debug.assert(cfg.k >= 16 and @rem(cfg.k, 16) == 0);
        if (cfg.act_scale_mode == .block128) std.debug.assert(cfg.quant_mode == .fp8_block128);
        switch (cfg.bm) {
            8 => try runImpl(.{ .sg_m = 1, .sg_n = 4, .m_tiles = 1, .n_tiles = 1 }, b, cfg),
            16 => try runImpl(.{ .sg_m = 2, .sg_n = 2, .m_tiles = 1, .n_tiles = 2 }, b, cfg),
            32 => try runImpl(.{ .sg_m = 2, .sg_n = 2, .m_tiles = 2, .n_tiles = 2 }, b, cfg),
            else => std.debug.panic("xegpu_moe_grouped_gemm_dpas: unsupported bm={d}", .{cfg.bm}),
        }
    }

    fn useBlock2dA(cfg: Config) bool {
        const row_bytes = cfg.k * 2;
        return row_bytes >= 64 and @rem(row_bytes, 16) == 0 and cfg.num_routes < common.max_surface_rows;
    }

    fn useBlock2dOut(cfg: Config) bool {
        const row_bytes = cfg.n * 2;
        return row_bytes >= 64 and @rem(row_bytes, 16) == 0 and cfg.num_routes < common.max_surface_rows;
    }

    fn block2dKStep(mode: QuantMode) i64 {
        return switch (mode) {
            .none => 16,
            .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => 32,
            .mxfp4, .nvfp4 => 64,
        };
    }

    fn useBlock2dW(cfg: Config) bool {
        const w_cols_i32 = @divExact(cfg.k, cfg.quant_mode.weightsPerDword());
        const w_row_bytes = w_cols_i32 * 4;
        const expert_bytes = cfg.n * w_row_bytes;
        const k_step = block2dKStep(cfg.quant_mode);
        return w_row_bytes >= 64 and
            @rem(w_row_bytes, 16) == 0 and
            @rem(expert_bytes, 64) == 0 and
            cfg.n < common.max_surface_rows and
            @rem(cfg.k, k_step) == 0;
    }

    fn loadAFrag(
        b: *Builder,
        cfg: Config,
        use_2d_a: bool,
        a_perm: Value,
        td_a: ?Value,
        m_row: Value,
        k_off: Value,
        lane: Value,
    ) Value {
        if (use_2d_a) {
            return td_a.?.load(.{ m_row, k_off }, .{ .l1_hint = .cached, .l3_hint = .cached });
        }
        const max_r = b.index(cfg.num_routes - 1);
        const col = k_off.add(lane);
        var frag = b.splat(&.{dpas_m}, cfg.act_dtype, 0.0);
        inline for (0..dpas_m) |r| {
            const rr = if (r == 0) m_row else m_row.add(@as(i64, @intCast(r)));
            const elem = b.memrefLoad(a_perm, .{ rr.min(max_r), col });
            frag = frag.insert(&.{@as(i64, @intCast(r))}, elem);
        }
        return frag;
    }

    fn loadActScaleVec(
        b: *Builder,
        cfg: Config,
        act_scales: Value,
        m_row: Value,
        col: Value,
    ) Value {
        const max_r = b.index(cfg.num_routes - 1);
        var vec = b.splat(&.{dpas_m}, .f32, 1.0);
        inline for (0..dpas_m) |r| {
            const rr = if (r == 0) m_row else m_row.add(@as(i64, @intCast(r)));
            const elem = b.memrefLoad(act_scales, .{ rr.min(max_r), col });
            vec = vec.insert(&.{@as(i64, @intCast(r))}, elem);
        }
        return vec;
    }

    fn loadWScalarDwords(
        comptime num_dwords: usize,
        b: *Builder,
        w: Value,
        expert_idx: Value,
        n_lane_safe: Value,
        kd_base: Value,
    ) Value {
        var vec = b.splat(&.{@as(i64, @intCast(num_dwords))}, .i32, 0);
        inline for (0..num_dwords) |i| {
            const kd = if (i == 0) kd_base else kd_base.add(@as(i64, @intCast(i)));
            const word = b.memrefLoad(w, .{ expert_idx, n_lane_safe, kd });
            vec = vec.insert(&.{@as(i64, @intCast(i))}, word);
        }
        return vec;
    }

    fn runImpl(comptime tiling: Tiling, b: *Builder, cfg: Config) FinishError!void {
        const a = Kernel.args(b);

        const tile_idx = b.blockId(.y);
        const n_blk = b.blockId(.x);
        const tid = b.threadId(.x);
        const sg = tid.divUnsigned(16);
        const lane = tid.remUnsigned(16);

        const expert_i32 = b.memrefLoad(a.tile_table, .{ tile_idx, b.index(0) });
        const valid_tile = expert_i32.ge(b.constant(.i32, 0));

        var tile_if = b.openIf(valid_tile);
        {
            const expert_idx = expert_i32.toIndex();
            const row_base = b.memrefLoad(a.tile_table, .{ tile_idx, b.index(1) }).toIndex();
            const tile_rows = b.memrefLoad(a.tile_table, .{ tile_idx, b.index(2) }).toIndex();

            const sg_row = if (tiling.sg_m == 1) b.index(0) else sg.divUnsigned(tiling.sg_n);
            const sg_col = if (tiling.sg_n == 1) b.index(0) else sg.remUnsigned(tiling.sg_n);

            const sg_m_off = sg_row.mul(@as(i64, @intCast(tiling.m_tiles)) * dpas_m);
            const sg_n0 = n_blk.mul(tile_n).add(sg_col.mul(@as(i64, @intCast(tiling.n_tiles)) * dpas_n));

            // Skip work for M-subgroups beyond the expert's actual tile_rows.
            var sg_active = b.openIf(sg_m_off.lt(tile_rows).bitAnd(sg_n0.lt(b.index(cfg.n))));
            {
                const max_n_idx = b.index(cfg.n - 1);
                var m_bases: [tiling.m_tiles]Value = undefined;
                inline for (0..tiling.m_tiles) |mt| {
                    const off = sg_m_off.add(@as(i64, @intCast(mt)) * dpas_m);
                    m_bases[mt] = row_base.add(off);
                }
                var n_bases: [tiling.n_tiles]Value = undefined;
                var n_lane_safe: [tiling.n_tiles]Value = undefined;
                inline for (0..tiling.n_tiles) |nt| {
                    n_bases[nt] = if (nt == 0) sg_n0 else sg_n0.add(@as(i64, @intCast(nt)) * dpas_n);
                    n_lane_safe[nt] = n_bases[nt].add(lane).min(max_n_idx);
                }

                const use_2d_a = useBlock2dA(cfg);
                const use_2d_w = useBlock2dW(cfg);
                const use_2d_out = useBlock2dOut(cfg);

                const td_a: ?Value = if (use_2d_a)
                    a.a_perm.ndDesc(&.{ dpas_m, dpas_k }, .{ .boundary_check = true })
                else
                    null;

                const w_cols_i32 = @divExact(cfg.k, cfg.quant_mode.weightsPerDword());
                const w_row_bytes = w_cols_i32 * 4;
                const td_w: ?Value = if (use_2d_w) blk: {
                    const w_base_ptr = common.memrefPtrI64(b, a.w);
                    const expert_off = expert_idx.fromIndex(.i64).mul(cfg.n * w_row_bytes);
                    const w_exp_ptr = w_base_ptr.add(expert_off);
                    break :blk common.ptrNdDesc2D(b, w_exp_ptr, .{ 16, 8 }, .i32, cfg.n, w_cols_i32, w_cols_i32, 1);
                } else null;

                const num_acc = tiling.m_tiles * tiling.n_tiles;
                const zero_acc = b.splat(&.{dpas_m}, .f32, 0.0);
                var init_accs: [num_acc]Value = undefined;
                inline for (0..num_acc) |i| init_accs[i] = zero_acc;

                const k_step: i64 = if (use_2d_w)
                    block2dKStep(cfg.quant_mode)
                else
                    dpas_k;

                var k_loop = b.openFor(b.index(0), b.index(cfg.k), b.index(k_step), init_accs);
                {
                    const k0 = k_loop.iv;
                    var accs = k_loop.carried;

                    if (use_2d_w) {
                        const kd_base = k0.divUnsigned(cfg.quant_mode.weightsPerDword());
                        switch (cfg.quant_mode) {
                            .none => {
                                // k_step = 16: load 16x8xi32 transposed -> vector<16 x act_dtype>.
                                var va: [tiling.m_tiles]Value = undefined;
                                inline for (0..tiling.m_tiles) |mt| {
                                    va[mt] = loadAFrag(b, cfg, use_2d_a, a.a_perm, td_a, m_bases[mt], k0, lane);
                                }
                                inline for (0..tiling.n_tiles) |nt| {
                                    const w_vec = td_w.?.load(.{ n_bases[nt], kd_base }, .{
                                        .transpose = &.{ 1, 0 },
                                        .l1_hint = .cached,
                                        .l3_hint = .cached,
                                    });
                                    const vb = w_vec.bitCast(cfg.act_dtype);
                                    inline for (0..tiling.m_tiles) |mt| {
                                        const idx = mt * tiling.n_tiles + nt;
                                        accs[idx] = b.dpas(va[mt], vb, accs[idx], .{});
                                    }
                                }
                            },
                            .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => {
                                // k_step = 32: load 16x8xi32 transposed = 32 FP8 weights/lane (2 x 16K DPAS).
                                var va0: [tiling.m_tiles]Value = undefined;
                                var va1: [tiling.m_tiles]Value = undefined;
                                const k1 = k0.add(dpas_k);
                                inline for (0..tiling.m_tiles) |mt| {
                                    va0[mt] = loadAFrag(b, cfg, use_2d_a, a.a_perm, td_a, m_bases[mt], k0, lane);
                                    va1[mt] = loadAFrag(b, cfg, use_2d_a, a.a_perm, td_a, m_bases[mt], k1, lane);
                                }
                                var va_scale: [tiling.m_tiles]Value = undefined;
                                if (cfg.act_scale_mode == .block128) {
                                    const k_blk = k0.divUnsigned(128);
                                    inline for (0..tiling.m_tiles) |mt| {
                                        va_scale[mt] = loadActScaleVec(b, cfg, a.act_scales, m_bases[mt], k_blk);
                                    }
                                }
                                inline for (0..tiling.n_tiles) |nt| {
                                    const w_vec = td_w.?.load(.{ n_bases[nt], kd_base }, .{
                                        .transpose = &.{ 1, 0 },
                                        .l1_hint = .cached,
                                        .l3_hint = .cached,
                                    });
                                    const w4_lo = common.extractSlice1D(b, w_vec, 0, 4);
                                    const w4_hi = common.extractSlice1D(b, w_vec, 4, 4);
                                    const vb0 = common.unpack4Fp8DwordsToVec16(b, w4_lo, cfg.act_dtype);
                                    const vb1 = common.unpack4Fp8DwordsToVec16(b, w4_hi, cfg.act_dtype);

                                    if (cfg.quant_mode.isBlockScaled()) {
                                        const s_f32 = switch (cfg.quant_mode) {
                                            .fp8_block128 => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt].divUnsigned(128), k0.divUnsigned(128) }),
                                            .fp8_block32 => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt].divUnsigned(32), k0.divUnsigned(32) }),
                                            .mxfp8 => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt], k0.divUnsigned(32) }),
                                            else => unreachable,
                                        };
                                        const s_vec = s_f32.broadcast(&.{dpas_m});
                                        inline for (0..tiling.m_tiles) |mt| {
                                            const idx = mt * tiling.n_tiles + nt;
                                            const sub0 = b.dpas(va0[mt], vb0, zero_acc, .{});
                                            const sub1 = b.dpas(va1[mt], vb1, sub0, .{});
                                            const scale_vec = if (cfg.act_scale_mode == .block128) s_vec.mul(va_scale[mt]) else s_vec;
                                            accs[idx] = sub1.fma(scale_vec, accs[idx]);
                                        }
                                    } else {
                                        inline for (0..tiling.m_tiles) |mt| {
                                            const idx = mt * tiling.n_tiles + nt;
                                            accs[idx] = b.dpas(va0[mt], vb0, accs[idx], .{});
                                            accs[idx] = b.dpas(va1[mt], vb1, accs[idx], .{});
                                        }
                                    }
                                }
                            },
                            .mxfp4, .nvfp4 => {
                                // k_step = 64: load 16x8xi32 transposed = 64 FP4 weights/lane (4 x 16K DPAS).
                                inline for (0..tiling.n_tiles) |nt| {
                                    const w_vec = td_w.?.load(.{ n_bases[nt], kd_base }, .{
                                        .transpose = &.{ 1, 0 },
                                        .l1_hint = .cached,
                                        .l3_hint = .cached,
                                    });
                                    inline for (0..2) |half| {
                                        const k_half = if (half == 0) k0 else k0.add(32);
                                        const k_half1 = k_half.add(dpas_k);
                                        var va0: [tiling.m_tiles]Value = undefined;
                                        var va1: [tiling.m_tiles]Value = undefined;
                                        inline for (0..tiling.m_tiles) |mt| {
                                            va0[mt] = loadAFrag(b, cfg, use_2d_a, a.a_perm, td_a, m_bases[mt], k_half, lane);
                                            va1[mt] = loadAFrag(b, cfg, use_2d_a, a.a_perm, td_a, m_bases[mt], k_half1, lane);
                                        }
                                        const w2_a = common.extractSlice1D(b, w_vec, @as(i64, @intCast(4 * half)), 2);
                                        const w2_b = common.extractSlice1D(b, w_vec, @as(i64, @intCast(4 * half + 2)), 2);
                                        const vb0 = common.unpack2Fp4DwordsToVec16(b, w2_a, cfg.act_dtype);
                                        const vb1 = common.unpack2Fp4DwordsToVec16(b, w2_b, cfg.act_dtype);

                                        if (cfg.quant_mode == .mxfp4) {
                                            const s_f32 = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt], k_half.divUnsigned(32) });
                                            const s_vec = s_f32.broadcast(&.{dpas_m});
                                            inline for (0..tiling.m_tiles) |mt| {
                                                const idx = mt * tiling.n_tiles + nt;
                                                const sub0 = b.dpas(va0[mt], vb0, zero_acc, .{});
                                                const sub1 = b.dpas(va1[mt], vb1, sub0, .{});
                                                accs[idx] = sub1.fma(s_vec, accs[idx]);
                                            }
                                        } else {
                                            // nvfp4: one E4M3FN scale per 16 K elements (1 per DPAS).
                                            const s0_vec = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt], k_half.divUnsigned(16) }).broadcast(&.{dpas_m});
                                            const s1_vec = common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt], k_half1.divUnsigned(16) }).broadcast(&.{dpas_m});
                                            inline for (0..tiling.m_tiles) |mt| {
                                                const idx = mt * tiling.n_tiles + nt;
                                                const sub0 = b.dpas(va0[mt], vb0, zero_acc, .{});
                                                accs[idx] = sub0.fma(s0_vec, accs[idx]);
                                                const sub1 = b.dpas(va1[mt], vb1, zero_acc, .{});
                                                accs[idx] = sub1.fma(s1_vec, accs[idx]);
                                            }
                                        }
                                    }
                                }
                            },
                        }
                    } else {
                        // General coalesced memref.load DPAS path (k_step = 16, works for all K % 16 == 0).
                        const kd_base = k0.divUnsigned(cfg.quant_mode.weightsPerDword());
                        var va: [tiling.m_tiles]Value = undefined;
                        inline for (0..tiling.m_tiles) |mt| {
                            va[mt] = loadAFrag(b, cfg, use_2d_a, a.a_perm, td_a, m_bases[mt], k0, lane);
                        }
                        var va_scale: [tiling.m_tiles]Value = undefined;
                        if (cfg.act_scale_mode == .block128) {
                            const k_blk = k0.divUnsigned(128);
                            inline for (0..tiling.m_tiles) |mt| {
                                va_scale[mt] = loadActScaleVec(b, cfg, a.act_scales, m_bases[mt], k_blk);
                            }
                        }
                        inline for (0..tiling.n_tiles) |nt| {
                            const vb = switch (cfg.quant_mode) {
                                .none => loadWScalarDwords(8, b, a.w, expert_idx, n_lane_safe[nt], kd_base).bitCast(cfg.act_dtype),
                                .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => blk: {
                                    const w4 = loadWScalarDwords(4, b, a.w, expert_idx, n_lane_safe[nt], kd_base);
                                    break :blk common.unpack4Fp8DwordsToVec16(b, w4, cfg.act_dtype);
                                },
                                .mxfp4, .nvfp4 => blk: {
                                    const w2 = loadWScalarDwords(2, b, a.w, expert_idx, n_lane_safe[nt], kd_base);
                                    break :blk common.unpack2Fp4DwordsToVec16(b, w2, cfg.act_dtype);
                                },
                            };

                            if (cfg.quant_mode.isBlockScaled()) {
                                const s_f32 = switch (cfg.quant_mode) {
                                    .fp8_block128 => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt].divUnsigned(128), k0.divUnsigned(128) }),
                                    .fp8_block32 => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt].divUnsigned(32), k0.divUnsigned(32) }),
                                    .mxfp8, .mxfp4 => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt], k0.divUnsigned(32) }),
                                    .nvfp4 => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt], k0.divUnsigned(16) }),
                                    else => unreachable,
                                };
                                const s_vec = s_f32.broadcast(&.{dpas_m});
                                inline for (0..tiling.m_tiles) |mt| {
                                    const idx = mt * tiling.n_tiles + nt;
                                    const sub = b.dpas(va[mt], vb, zero_acc, .{});
                                    const scale_vec = if (cfg.act_scale_mode == .block128) s_vec.mul(va_scale[mt]) else s_vec;
                                    accs[idx] = sub.fma(scale_vec, accs[idx]);
                                }
                            } else {
                                inline for (0..tiling.m_tiles) |mt| {
                                    const idx = mt * tiling.n_tiles + nt;
                                    accs[idx] = b.dpas(va[mt], vb, accs[idx], .{});
                                }
                            }
                        }
                    }

                    k_loop.yield(accs);
                }

                // Epilogue: per-tensor / per-channel scale, global_scale, bias, and safe store.
                const final_accs = k_loop.results;
                const td_out: ?Value = if (use_2d_out)
                    a.out.ndDesc(&.{ dpas_m, dpas_n }, .{ .boundary_check = true })
                else
                    null;

                const n_lim = b.index(cfg.n);
                const half_n = b.index(@divFloor(cfg.n, 2));
                const scale_e = if (cfg.scale_per_expert) expert_idx else b.index(0);

                var va_row_scale: [tiling.m_tiles]Value = undefined;
                if (cfg.act_scale_mode == .per_row) {
                    inline for (0..tiling.m_tiles) |mt| {
                        va_row_scale[mt] = loadActScaleVec(b, cfg, a.act_scales, m_bases[mt], b.index(0));
                    }
                }

                inline for (0..tiling.n_tiles) |nt| {
                    const n_col = n_bases[nt].add(lane);
                    const n_full_tile = n_bases[nt].add(dpas_n).le(n_lim);
                    const n_col_valid = n_col.lt(n_lim);

                    // Precompute per-column epilogue multiplier & bias once per N tile.
                    const col_scale: ?Value = switch (cfg.quant_mode) {
                        .fp8_per_tensor => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ scale_e, b.index(0), b.index(0) }),
                        .fp8_per_channel => common.loadScaleF32(b, a.scales, cfg.scale_dtype, .{ expert_idx, n_lane_safe[nt], b.index(0) }),
                        else => null,
                    };
                    const col_gscale: ?Value = switch (cfg.global_scale_mode) {
                        .none => null,
                        .per_expert => b.memrefLoad(a.global_scale, .{ expert_idx, b.index(0) }),
                        .per_expert_pair => blk: {
                            const half_idx = n_lane_safe[nt].ge(half_n).select(b.index(1), b.index(0));
                            break :blk b.memrefLoad(a.global_scale, .{ expert_idx, half_idx });
                        },
                    };
                    const combined_scale: ?Value = if (col_scale != null and col_gscale != null)
                        col_scale.?.mul(col_gscale.?).broadcast(&.{dpas_m})
                    else if (col_scale) |cs|
                        cs.broadcast(&.{dpas_m})
                    else if (col_gscale) |gs|
                        gs.broadcast(&.{dpas_m})
                    else
                        null;

                    const col_bias: ?Value = switch (cfg.bias_mode) {
                        .none => null,
                        .per_expert => b.memrefLoad(a.bias, .{ expert_idx, n_lane_safe[nt] }).broadcast(&.{dpas_m}),
                        .shared => b.memrefLoad(a.bias, .{ b.index(0), n_lane_safe[nt] }).broadcast(&.{dpas_m}),
                    };

                    inline for (0..tiling.m_tiles) |mt| {
                        const m_off = sg_m_off.add(@as(i64, @intCast(mt)) * dpas_m);
                        var val = final_accs[mt * tiling.n_tiles + nt];
                        if (combined_scale) |sc| val = val.mul(sc);
                        if (cfg.act_scale_mode == .per_row) val = val.mul(va_row_scale[mt]);
                        if (col_bias) |bi| val = val.add(bi);
                        const out_vec = val.to(cfg.act_dtype);

                        if (use_2d_out) {
                            const m_full_tile = m_off.add(dpas_m).le(tile_rows);
                            var fast_store = b.openIfElse(m_full_tile.bitAnd(n_full_tile), .{});
                            {
                                td_out.?.store(out_vec, .{ m_bases[mt], n_bases[nt] }, .{
                                    .l1_hint = .write_back,
                                    .l3_hint = .write_back,
                                });
                                fast_store.elseBranch();
                            }
                            {
                                var col_if = b.openIf(n_col_valid);
                                {
                                    inline for (0..dpas_m) |r| {
                                        const row_in_tile = m_off.add(@as(i64, @intCast(r)));
                                        var row_if = b.openIf(row_in_tile.lt(tile_rows));
                                        {
                                            b.memrefStore(
                                                out_vec.extract(&.{@as(i64, @intCast(r))}),
                                                a.out,
                                                .{ m_bases[mt].add(@as(i64, @intCast(r))), n_col },
                                            );
                                            row_if.close();
                                        }
                                    }
                                    col_if.close();
                                }
                                fast_store.close();
                            }
                        } else {
                            var col_if = b.openIf(n_col_valid);
                            {
                                inline for (0..dpas_m) |r| {
                                    const row_in_tile = m_off.add(@as(i64, @intCast(r)));
                                    var row_if = b.openIf(row_in_tile.lt(tile_rows));
                                    {
                                        b.memrefStore(
                                            out_vec.extract(&.{@as(i64, @intCast(r))}),
                                            a.out,
                                            .{ m_bases[mt].add(@as(i64, @intCast(r))), n_col },
                                        );
                                        row_if.close();
                                    }
                                }
                                col_if.close();
                            }
                        }
                    }
                }

                sg_active.close();
            }

            tile_if.close();
        }
    }
};

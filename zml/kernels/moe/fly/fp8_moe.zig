//! RDNA4 (`gfx1201`) FP8 block-128 MoE GEMM kernel using native
//! `gfx120x.wmma<16x16x16, (bf16, bf16) -> f32>` and hardware `v_cvt_pk_f32_fp8`.
//!
//! Tile geometry: `BM = 32, BN = 64, BK = 128` with 4 wave32s (`128` threads)
//! arranged as a `2 x 2` warp grid (`16 x 32` output per wave = 2 WMMAs).
//!
//! Key design choices for `gfx1201`:
//!   - `BK = 128` and `BN = 64 | 128` align with FP8 block-128 scales so every
//!     `(pid_n, k_blk)` tile multiplies by ONE scalar weight scale after all 8
//!     `16x16x16` WMMA substeps.
//!   - `B` is staged in LDS as packed FP8 (`64 x 36` `i32` words = 9.2 KB with
//!     bank-conflict padding) via 128-bit coalesced global loads and unpacked
//!     into `vector<8xbf16>` in registers via `cvtPkF32Fp8`.
//!   - `A` is staged in LDS as `bf16` (`32 x 136` = 8.7 KB with padding) via
//!     128-bit coalesced global loads. Total LDS ~ 18 KB -> high occupancy.
const std = @import("std");

const zml = @import("zml/core");
const Tensor = zml.Tensor;
const Shape = zml.Shape;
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

fn storeVec(b: *Builder, ptr: Value, offset: Value, vec: Value, comptime dtype: fly.DType, comptime count: i64) void {
    const atom = b.copyAtom(.{ .universal = @intCast(count * @as(i64, dtype.bitWidth())) }, dtype);
    b.copyAtomStore(atom, vec, ptr.addOffset(offset).view(fly.L(count, 1)));
}

/// Unpack `vector<2xi32>` (8 packed `f8e4m3fn` bytes) into `vector<8xbf16>`
/// using four hardware `v_cvt_pk_f32_fp8` instructions.
fn unpackFp8x8ToBf16(b: *Builder, words2: Value) Value {
    const w0 = words2.extract(0);
    const w1 = words2.extract(1);
    const p0 = b.cvtPkF32Fp8(w0, false).to(.bf16);
    const p1 = b.cvtPkF32Fp8(w0, true).to(.bf16);
    const p2 = b.cvtPkF32Fp8(w1, false).to(.bf16);
    const p3 = b.cvtPkF32Fp8(w1, true).to(.bf16);
    const lo4 = p0.shuffleVector(p1, &.{ 0, 1, 2, 3 });
    const hi4 = p2.shuffleVector(p3, &.{ 0, 1, 2, 3 });
    return lo4.shuffleVector(hi4, &.{ 0, 1, 2, 3, 4, 5, 6, 7 });
}

pub const FusedMoeFp8Block128 = struct {
    pub const BM: i64 = 32;
    pub const BN: i64 = 64;
    pub const BK: i64 = 128;

    pub const Config = struct {
        n: i64,
        k: i64,
        num_valid_tokens: i64,
        top_k_div: i64,
        mul_routed_weight: bool,
        has_bias: bool,
        bm: i64 = BM,
        bn: i64 = BN,
    };

    pub const Kernel = fly.Kernel(Config, .{
        .name = "fly_fused_moe_fp8_block128_wmma",
        .inputs = &.{
            "a",
            "b",
            "b_scale",
            "b_bias",
            "routing_weights",
            "sorted_token_ids",
            "expert_ids",
            "num_tokens_post_padded",
        },
        .outputs = &.{"c"},
        .run = run,
    });

    pub fn supports(n: i64, k: i64, block_m: i64) bool {
        return (block_m == 32 or block_m == 64) and n > 0 and k > 0 and @rem(n, 128) == 0 and @rem(k, 128) == 0;
    }

    pub fn call(
        input: Tensor,
        weight: Tensor,
        weight_scale: Tensor,
        bias: ?Tensor,
        routing_weights: ?Tensor,
        sorted_token_ids: Tensor,
        expert_ids: Tensor,
        num_tokens_post_padded: Tensor,
        output_shape: Shape,
        top_k_div: i64,
        block_m: i64,
    ) Tensor {
        const n = weight.dim(1);
        const k = weight.dim(2);
        const bn: i64 = if (block_m == 32 and @rem(n, 128) == 0) 128 else 64;
        const num_m_blocks = expert_ids.dim(0);
        const num_n_blocks = @divExact(n, bn);
        const dummy_f32: Tensor = .scalar(0.0, .f32);
        const dummy_bf16: Tensor = .scalar(0.0, .bf16);
        const threads: i32 = @intCast(@divExact(block_m, 16) * @divExact(bn, 32) * 32);

        return Kernel.call(
            .{
                .a = input,
                .b = weight,
                .b_scale = weight_scale,
                .b_bias = bias orelse dummy_bf16,
                .routing_weights = routing_weights orelse dummy_f32,
                .sorted_token_ids = sorted_token_ids,
                .expert_ids = expert_ids,
                .num_tokens_post_padded = num_tokens_post_padded,
            },
            .{ .c = output_shape },
            .{
                .cfg = .{
                    .n = n,
                    .k = k,
                    .num_valid_tokens = output_shape.dim(0),
                    .top_k_div = top_k_div,
                    .mul_routed_weight = routing_weights != null,
                    .has_bias = bias != null,
                    .bm = block_m,
                    .bn = bn,
                },
                .grid = .{ @intCast(num_n_blocks), @intCast(num_m_blocks), 1 },
                .threads = threads,
            },
        ).c;
    }

    fn run(b: *Builder, cfg: Config) fly.FinishError!void {
        std.debug.assert(@rem(cfg.n, cfg.bn) == 0 and @rem(cfg.k, BK) == 0);
        std.debug.assert((cfg.bm == 32 and (cfg.bn == 64 or cfg.bn == 128)) or (cfg.bm == 64 and cfg.bn == 64));

        b.setFastMath(true);
        const args = Kernel.args(b);
        const pid_n = b.blockId(.x).to(.i64);
        const pid_m = b.blockId(.y).to(.i64);
        const tid = b.threadId(.x).to(.i64);

        const m_start = pid_m.mul(cfg.bm);
        const padded_total = args.num_tokens_post_padded.at(0).to(.i64);
        const expert_id = args.expert_ids.at(pid_m).to(.i64);

        var active = b.openIf(m_start.lt(padded_total).bitAnd(expert_id.ge(0)));
        {
            const wave_id = tid.divUnsigned(32);
            const lane = tid.remUnsigned(32);
            const rc = lane.remUnsigned(16);
            const half = lane.divUnsigned(16);

            const n_base = pid_n.mul(cfg.bn);
            const k_blocks = @divExact(cfg.k, BK);
            const n_scale_blocks = @divExact(cfg.n, 128);
            const n_scale_idx = n_base.divUnsigned(128);

            // Padded LDS strides avoid 32-bank conflicts on RDNA4.
            const a_stride: i64 = BK + 8; // 136 bf16 (272 B)
            const b_wstride: i64 = @divExact(BK, 4) + 4; // 36 i32 (144 B)

            const a_ptr = args.a.emitIter();
            const b_i8_ptr = b.recast(args.b.emitIter(), .i8);
            const bs_ptr = args.b_scale.emitIter();
            const c_ptr = args.c.emitIter();

            const b_expert_base = expert_id.mul(cfg.n * cfg.k).add(n_base.mul(cfg.k));
            const bs_row_base = expert_id.mul(n_scale_blocks * k_blocks).add(n_scale_idx.mul(k_blocks));

            const wmma = b.mmaAtomGfx120x(.bf16, .bf16, .f32);
            const zero8_f32 = b.constant(.f32, 0.0).splat(8);
            const zero8_bf16 = b.constant(.bf16, 0.0).splat(8);

            const tile_code: i64 = cfg.bm * 1000 + cfg.bn;
            switch (tile_code) {
                inline 32064, 32128, 64064 => |TC| {
                    const BM_C: i64 = @divTrunc(TC, 1000);
                    const BN_C: i64 = @rem(TC, 1000);
                    const m_warps: i64 = @divExact(BM_C, 16);
                    const n_warps: i64 = @divExact(BN_C, 32);
                    const threads_c: i64 = m_warps * n_warps * 32;
                    const warp_m = wave_id.divUnsigned(n_warps);
                    const warp_n = wave_id.remUnsigned(n_warps);

                    // Cache this block's BM sorted_token_ids in LDS.
                    const tok_lds = b.sharedArray(.i32, BM_C, 16);
                    var load_tok = b.openIf(tid.lt(BM_C));
                    {
                        tok_lds.set(tid, args.sorted_token_ids.at(m_start.add(tid)));
                        load_tok.close();
                    }

                    const a_lds = b.sharedArray(.bf16, BM_C * a_stride, 16);
                    const a_lds_ptr = a_lds.emitIter();
                    const b_lds = b.sharedArray(.i32, BN_C * b_wstride, 16);
                    const b_lds_ptr = b_lds.emitIter();

                    b.barrier(); // tok_lds ready

                    const a_rows_per_step = @divExact(threads_c, 16);
                    const a_row_iters = @divExact(BM_C, a_rows_per_step);
                    const a_tid_row = tid.divUnsigned(16);
                    const a_tid_col = tid.remUnsigned(16).mul(8); // 8 bf16 = 128-bit

                    const b_rows_per_step = @divExact(threads_c, 8);
                    const b_row_iters = @divExact(BN_C, b_rows_per_step);
                    const b_tid_row = tid.divUnsigned(8);
                    const b_tid_bcol = tid.remUnsigned(8).mul(16); // 16 fp8 bytes = 128-bit
                    const b_tid_wcol = tid.remUnsigned(8).mul(4); // 4 i32 = 128-bit in LDS

                    var kloop = b.openFor(b.constant(.i64, 0), b.constant(.i64, k_blocks), b.constant(.i64, 1), .{ zero8_f32, zero8_f32 });
                    {
                        const k_blk = kloop.iv;
                        const k_off = k_blk.mul(BK);

                        // 1. Cooperative 128-bit Global -> LDS load of A[32, 128] (bf16).
                        inline for (0..@intCast(a_row_iters)) |ri| {
                            const m_loc = a_tid_row.add(@as(i64, @intCast(ri)) * a_rows_per_step);
                            const tok_id = tok_lds.at(m_loc).to(.i64);
                            var loaded_a = b.openIfElse(tok_id.lt(cfg.num_valid_tokens), .{zero8_bf16});
                            {
                                const a_row = if (cfg.top_k_div == 1) tok_id else tok_id.divUnsigned(cfg.top_k_div);
                                const av = loadVec(b, a_ptr, a_row.mul(cfg.k).add(k_off).add(a_tid_col), .bf16, 8);
                                loaded_a.yieldThen(.{av});
                            }
                            {
                                loaded_a.yieldElse(.{zero8_bf16});
                            }
                            storeVec(b, a_lds_ptr, m_loc.mul(a_stride).add(a_tid_col), loaded_a.results[0], .bf16, 8);
                        }

                        // 2. Cooperative 128-bit Global -> LDS load of B[BN, 128] (packed fp8 as i32).
                        inline for (0..@intCast(b_row_iters)) |ri| {
                            const n_loc = b_tid_row.add(@as(i64, @intCast(ri)) * b_rows_per_step);
                            const bv = loadFp8Words(b, b_i8_ptr, b_expert_base.add(n_loc.mul(cfg.k)).add(k_off).add(b_tid_bcol), 4);
                            storeVec(b, b_lds_ptr, n_loc.mul(b_wstride).add(b_tid_wcol), bv, .i32, 4);
                        }

                        b.barrier();

                        // 3. 8 WMMA K-substeps covering the full BK = 128 block-scale tile.
                        var blk0 = zero8_f32;
                        var blk1 = zero8_f32;
                        const a_m_row = warp_m.mul(16).add(rc);
                        const b_n_row0 = warp_n.mul(32).add(rc);
                        const b_n_row1 = b_n_row0.add(16);
                        const a_row_off = a_m_row.mul(a_stride).add(half.mul(8));
                        const b_row_off0 = b_n_row0.mul(b_wstride).add(half.mul(2));
                        const b_row_off1 = b_n_row1.mul(b_wstride).add(half.mul(2));

                        inline for (0..8) |k16| {
                            const k16_i: i64 = @intCast(k16);
                            const a_frag = loadVec(b, a_lds_ptr, a_row_off.add(k16_i * 16), .bf16, 8);
                            const b_w0 = loadVec(b, b_lds_ptr, b_row_off0.add(k16_i * 4), .i32, 2);
                            const b_w1 = loadVec(b, b_lds_ptr, b_row_off1.add(k16_i * 4), .i32, 2);
                            const b_frag0 = unpackFp8x8ToBf16(b, b_w0);
                            const b_frag1 = unpackFp8x8ToBf16(b, b_w1);
                            blk0 = b.mmaAtomCall(wmma, a_frag, b_frag0, blk0);
                            blk1 = b.mmaAtomCall(wmma, a_frag, b_frag1, blk1);
                        }

                        // Apply scalar block-128 scale once per 128 K-elements.
                        const scale_v = bs_ptr.addOffset(bs_row_base.add(k_blk)).ptrLoad().to(.f32).splat(8);
                        const next0 = b.fma(blk0, scale_v, kloop.carried[0]);
                        const next1 = b.fma(blk1, scale_v, kloop.carried[1]);

                        b.barrier();
                        kloop.yield(.{ next0, next1 });
                    }

                    // 4. Epilogue: optional bias + routing weight multiply, direct global store.
                    const accs = [2]Value{ kloop.results[0], kloop.results[1] };
                    const col0 = n_base.add(warp_n.mul(32)).add(rc);
                    const col1 = col0.add(16);
                    const cols = [2]Value{ col0, col1 };

                    var biases: [2]Value = undefined;
                    if (cfg.has_bias) {
                        const bias_ptr = args.b_bias.emitIter();
                        const b_e_off = expert_id.mul(cfg.n);
                        biases[0] = bias_ptr.addOffset(b_e_off.add(col0)).ptrLoad().to(.f32);
                        biases[1] = bias_ptr.addOffset(b_e_off.add(col1)).ptrLoad().to(.f32);
                    }
                    const rw_ptr = if (cfg.mul_routed_weight) args.routing_weights.emitIter() else undefined;

                    inline for (0..8) |i| {
                        const m_loc = warp_m.mul(16).add(half.mul(8)).add(@as(i64, @intCast(i)));
                        const tok_id = tok_lds.at(m_loc).to(.i64);
                        var valid_tok = b.openIf(tok_id.lt(cfg.num_valid_tokens));
                        {
                            const c_row = tok_id.mul(cfg.n);
                            const rw = if (cfg.mul_routed_weight) rw_ptr.addOffset(tok_id).ptrLoad().to(.f32) else b.constant(.f32, 1.0);
                            inline for (0..2) |ni| {
                                var v = accs[ni].extract(@intCast(i));
                                if (cfg.has_bias) v = v.add(biases[ni]);
                                if (cfg.mul_routed_weight) v = v.mul(rw);
                                c_ptr.addOffset(c_row.add(cols[ni])).ptrStore(v.to(.bf16));
                            }
                            valid_tok.close();
                        }
                    }
                },
                else => unreachable,
            }
            active.close();
        }
    }
};

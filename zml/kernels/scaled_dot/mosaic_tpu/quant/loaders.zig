//! Shared Mosaic TPU quantized RHS tile loaders consumed by both `scaled_dot` and `moe/gmm_ep`.
const std = @import("std");

const mtt = @import("dsl/mosaic_tpu/builder");
const zml = @import("zml/core");
const scale = @import("scale.zig");
const spec = @import("spec.zig");
const vmem = @import("vmem.zig");

const Capability = zml.platform.tpu.ComputeCapability;
const Vmem2D = vmem.Vmem2D;
const WeightEncoding = spec.WeightEncoding;

/// K-major MXFP4 (packed `[K/2, N] i8`) and K-major MXFP8 (`[K, N] f8e4m3fn`) loader with
/// `block_k = 32, block_n = 1` E8M0 `.i8`/`.f8e8m0` scales cached into `[32, ...]` F32 VMEM scratch.
pub const Mx4 = struct {
    pub const Config = struct {
        size_k: i64,
        scale_k_rows: i64,
        packed_fp4: bool,
        scale_dtype: mtt.DType = .i8,
        capability: Capability = .v7x,
    };

    pub const Stream = struct {
        rhs: Vmem2D,
        scales: Vmem2D,
        rhs_n0: i64,
        scratch_n0: i64,
    };

    pub fn refreshScratch256(
        b: *mtt.Builder,
        cfg: Config,
        scales: Vmem2D,
        s_f32_scratch: mtt.Value,
        k_blk: i64,
        rhs_n0: i64,
        dst_n0: i64,
    ) void {
        const s_rows = @min(@as(i64, 32), cfg.scale_k_rows - k_blk);
        scale.refreshE8m0Scratch256(b, scales, s_f32_scratch, k_blk, s_rows, rhs_n0, dst_n0, cfg.scale_dtype, cfg.capability);
    }

    pub fn loadTile256x128(
        b: *mtt.Builder,
        cfg: Config,
        rhs: Vmem2D,
        s_f32_scratch: mtt.Value,
        k0: i64,
        rhs_n0: i64,
        scratch_n0: i64,
        s_off: i64,
    ) mtt.Value {
        const k_len = @min(@as(i64, 256), cfg.size_k - k0);
        var w_bf16 = if (cfg.packed_fp4) blk: {
            const w_i8 = rhs.load(b, @divExact(k0, 2), rhs_n0, @divExact(k_len, 2), 128);
            break :blk b.bitCastShape(w_i8, &.{ k_len, 128 }, .f4e2m1).to(.bf16);
        } else blk: {
            const w_f8 = rhs.load(b, k0, rhs_n0, k_len, 128);
            break :blk w_f8.to(.bf16);
        };
        // With block_k=32 and a 128-K tail, k_len/32 = 4 is below the 8-sublane f32 vector load min.
        // Zero-pad weights to 256 rows first and multiply against 8 scale rows (padded E8M0 zeros decode to finite 2^-127).
        const scale_k: i64 = if (k_len < 256) 256 else k_len;
        if (scale_k > k_len) {
            w_bf16 = b.concatenate(&.{ w_bf16, b.zeros(&.{ scale_k - k_len, 128 }, .bf16) }, 0);
        }
        const k_blocks = @divExact(scale_k, 32);
        const s_f32 = b.vectorLoadShape(s_f32_scratch, &.{ b.constIndex(s_off), b.constIndex(scratch_n0) }, &.{ k_blocks, 128 });
        const s_bf16 = b.shapeCast(b.broadcastTo(b.shapeCast(s_f32, &.{ k_blocks, 1, 128 }), &.{ k_blocks, 32, 128 }), &.{ scale_k, 128 }).to(.bf16);
        return b.mulf(w_bf16, s_bf16);
    }

    pub fn loadTile256x256(
        b: *mtt.Builder,
        cfg: Config,
        stream: Stream,
        s_f32_scratch: mtt.Value,
        k0: i64,
        s_off: i64,
    ) mtt.Value {
        const left = loadTile256x128(b, cfg, stream.rhs, s_f32_scratch, k0, stream.rhs_n0, stream.scratch_n0, s_off);
        const right = loadTile256x128(b, cfg, stream.rhs, s_f32_scratch, k0, stream.rhs_n0 + 128, stream.scratch_n0 + 128, s_off);
        return b.concatenate(&.{ left, right }, 1);
    }
};

/// K-major NVFP4 (packed `[K/2, N] i8`, `block_k = 16, block_n = 1`) loader supporting:
/// - Native `.f8e4m3fn` checkpoint scales (zero VMEM scratch, 25% less HBM, bit-exact BF16 product:
///   `f4e2m1` 2-bit significand * `f8e4m3fn` 4-bit significand = 6-bit <= 8-bit BF16 significand).
/// - Legacy `.f32` pre-folded scales (kept temporarily during migration before `.tpu_nvfp4_scale` removal).
pub const Nvfp4 = struct {
    pub const Config = struct {
        size_k: i64,
        scale_dtype: mtt.DType = .f8e4m3fn,
        capability: Capability = .v7x,
    };

    pub const Stream = struct {
        rhs: Vmem2D,
        scales: Vmem2D,
        rhs_n0: i64,
    };

    /// Caches the upper `[16, 128] bf16` scale half from a `[32, 128] f8e4m3fn` load for `k_step + 1`.
    pub const State = struct {
        hi_left: ?mtt.Value = null,
        hi_right: ?mtt.Value = null,
    };

    pub fn loadTile256x128(
        b: *mtt.Builder,
        cfg: Config,
        rhs: Vmem2D,
        scales: Vmem2D,
        k_step: usize,
        k0: i64,
        rhs_n0: i64,
        cached_hi: *?mtt.Value,
    ) mtt.Value {
        const k_len = @min(@as(i64, 256), cfg.size_k - k0);
        const w_i8 = rhs.load(b, @divExact(k0, 2), rhs_n0, @divExact(k_len, 2), 128);
        const w_bf16 = b.bitCastShape(w_i8, &.{ k_len, 128 }, .f4e2m1).to(.bf16);
        const k_blocks = @divExact(k_len, 16);

        const s_bf16: mtt.Value = if (cfg.scale_dtype == .f8e4m3fn) blk: {
            const s_16: mtt.Value = if (@mod(k_step, 2) == 0 or cached_hi.* == null) blk_load: {
                const s_32_f8 = scales.load(b, @divExact(k0, 16), rhs_n0, 32, 128);
                const s_32_bf16 = s_32_f8.to(.bf16);
                cached_hi.* = b.vectorExtractStridedSlice(s_32_bf16, &.{ 16, 0 }, &.{ 16, 128 }, &.{ 1, 1 });
                break :blk_load b.vectorExtractStridedSlice(s_32_bf16, &.{ 0, 0 }, &.{ 16, 128 }, &.{ 1, 1 });
            } else cached_hi.*.?;
            const s_blk = if (k_blocks < 16)
                b.vectorExtractStridedSlice(s_16, &.{ 0, 0 }, &.{ k_blocks, 128 }, &.{ 1, 1 })
            else
                s_16;
            break :blk b.shapeCast(b.broadcastTo(b.shapeCast(s_blk, &.{ k_blocks, 1, 128 }), &.{ k_blocks, 16, 128 }), &.{ k_len, 128 });
        } else blk: {
            const s_raw = scales.load(b, @divExact(k0, 16), rhs_n0, k_blocks, 128);
            const s_bc = b.shapeCast(b.broadcastTo(b.shapeCast(s_raw, &.{ k_blocks, 1, 128 }), &.{ k_blocks, 16, 128 }), &.{ k_len, 128 });
            break :blk if (cfg.scale_dtype == .bf16) s_bc else s_bc.to(.bf16);
        };

        const prod = b.mulf(w_bf16, s_bf16);
        if (k_len == 256) return prod;
        return b.concatenate(&.{ prod, b.zeros(&.{ 256 - k_len, 128 }, .bf16) }, 0);
    }

    pub fn loadTile256x256(
        b: *mtt.Builder,
        cfg: Config,
        stream: Stream,
        state: *State,
        k_step: usize,
        k0: i64,
    ) mtt.Value {
        const left = loadTile256x128(b, cfg, stream.rhs, stream.scales, k_step, k0, stream.rhs_n0, &state.hi_left);
        const right = loadTile256x128(b, cfg, stream.rhs, stream.scales, k_step, k0, stream.rhs_n0 + 128, &state.hi_right);
        return b.concatenate(&.{ left, right }, 1);
    }
};

/// Fast K-major `fp8_block128` loader (`block_k = 128, block_n = 128`, `.f32` or `.bf16` scales)
/// shared between dense `scaled_dot` and grouped `moe/gmm_ep`.
/// Caches `[8, 256] f32` scale groups across 4 consecutive `k_step`s (1024 K elements) and expands
/// scales via BF16 broadcasts (zero runtime transposes, zero 256x256 F32 gathers).
pub const Fp8Block128KMajor = struct {
    pub const Config = struct {
        size_k: i64,
        scale_n_cols: i64,
        scale_dtype: mtt.DType = .f32,
        n_in_tiles: i64 = 1,
        in_block_size: i64 = 0,
        capability: Capability = .v7x,
    };

    pub const Stream = struct {
        rhs: Vmem2D,
        scales: Vmem2D,
        rhs_n0: i64,
        n_blk_start: mtt.Value,
    };

    pub const State = struct {
        s_8x256: ?mtt.Value = null,
    };

    pub fn loadTile256x256(
        b: *mtt.Builder,
        cfg: Config,
        stream: Stream,
        state: *State,
        k_tile_idx: ?mtt.Value,
        k_step: usize,
        k0: i64,
    ) mtt.Value {
        if (@mod(k_step, 4) == 0 or state.s_8x256 == null) {
            const k_blk_local: i64 = @divExact(k0, 128);
            const k_blk_val: mtt.Value, const k_blk_static: ?i64 = if (cfg.n_in_tiles == 1)
                .{ b.constant(.i32, k_blk_local), k_blk_local }
            else blk: {
                const k_s_per_in_blk = @divExact(cfg.in_block_size, 128);
                const val = b.addi(b.muli(k_tile_idx.?, b.constant(.i32, k_s_per_in_blk)), b.constant(.i32, k_blk_local));
                break :blk .{ val, null };
            };
            state.s_8x256 = scale.loadFp8Block128ScaleGroup8x256(
                b,
                stream.scales,
                cfg.scale_dtype,
                cfg.capability,
                cfg.scale_n_cols,
                k_blk_val,
                k_blk_static,
                stream.n_blk_start,
            );
        }

        const k_len = @min(@as(i64, 256), cfg.size_k - k0);
        const r0 = @mod(@divExact(k0, 128), 8);
        const w_bf16 = stream.rhs.load(b, k0, stream.rhs_n0, k_len, 256).to(.bf16);
        const s_8x256 = state.s_8x256.?;
        const row0_128 = scale.broadcastScaleRow128Bf16(b, s_8x256, r0);
        if (k_len == 128) {
            const prod = b.mulf(w_bf16, row0_128);
            return b.concatenate(&.{ prod, b.zeros(&.{ 128, 256 }, .bf16) }, 0);
        }
        const row1_128 = scale.broadcastScaleRow128Bf16(b, s_8x256, r0 + 1);
        return b.mulf(w_bf16, b.concatenate(&.{ row0_128, row1_128 }, 0));
    }
};

/// Fast N-major `fp8_block128` loader (`block_k = 128, block_n = 128`, `.f32` or `.bf16` scales)
/// for checkpoint `[N, K]` weights and `[align8(N/128), align128(K/128)]` scales.
/// Caches `[8, 128] f32` scale rows for `(n_blk_start, n_blk_start + 1)` across 64 consecutive
/// `k_step`s (16,384 K elements), loading from VMEM once per pass and relying on hardware MXU
/// `.transpose = true` (zero load-time or runtime weight transpose).
pub const Fp8Block128NMajor = struct {
    pub const Config = struct {
        size_k: i64,
        scale_dtype: mtt.DType = .f32,
        capability: Capability = .v7x,
    };

    pub const Stream = struct {
        rhs: Vmem2D,
        scales: Vmem2D,
        rhs_n0: i64,
        n_blk_start: mtt.Value,
    };

    pub const State = struct {
        /// `[8, 128] f32` with row `n_blk_start` in even sublanes (0,2,4,6) and
        /// `n_blk_start + 1` in odd sublanes (1,3,5,7), covering 128 K-blocks (16,384 K).
        s_pair_8x128: ?mtt.Value = null,
    };

    pub fn loadTile256x256(
        b: *mtt.Builder,
        cfg: Config,
        stream: Stream,
        state: *State,
        k_step: usize,
        k0: i64,
    ) mtt.Value {
        const k_blk: i64 = @divExact(k0, 128);
        if (@mod(k_step, 64) == 0 or state.s_pair_8x128 == null) {
            const c8 = b.constant(.i32, 8);
            const row_base = b.assumeMultiple(b.muli(b.divui(stream.n_blk_start, c8), c8), 8);
            const sub_n = b.remui(stream.n_blk_start, c8);
            const col_base = b.constant(.i32, @divFloor(k_blk, 128) * 128);
            const raw = stream.scales.sliceLoadDyn(b, row_base, col_base, 8, 128);
            const s_8x128 = scale.decodeScaleVecToF32(b, raw, &.{ 8, 128 }, cfg.scale_dtype, cfg.capability);
            const parity = b.andi(b.iota(&.{ 8, 128 }, .i32, &.{0}), b.splat(@as(i32, 1), &.{ 8, 128 }, .i32));
            const row_idx = b.addi(b.splat(sub_n, &.{ 8, 128 }, .i32), parity);
            state.s_pair_8x128 = b.dynamicGather(s_8x128, row_idx, &.{0});
        }

        const k_len = @min(@as(i64, 256), cfg.size_k - k0);
        const col_off: i32 = @intCast(@mod(k_blk, 128));
        const w_bf16 = stream.rhs.load(b, stream.rhs_n0, k0, 256, k_len).to(.bf16);
        const s_pair = state.s_pair_8x128.?;
        const half0 = b.dynamicGather(s_pair, b.splat(col_off, &.{ 8, 128 }, .i32), &.{1});
        if (k_len == 128) {
            const r0_16 = b.broadcastTo(b.vectorExtractStridedSlice(half0, &.{ 0, 0 }, &.{ 1, 128 }, &.{ 1, 1 }), &.{ 16, 128 }).to(.bf16);
            const r0_32 = b.concatenate(&.{ r0_16, r0_16 }, 0);
            const r0_64 = b.concatenate(&.{ r0_32, r0_32 }, 0);
            const r0_128 = b.concatenate(&.{ r0_64, r0_64 }, 0);
            const r1_16 = b.broadcastTo(b.vectorExtractStridedSlice(half0, &.{ 1, 0 }, &.{ 1, 128 }, &.{ 1, 1 }), &.{ 16, 128 }).to(.bf16);
            const r1_32 = b.concatenate(&.{ r1_16, r1_16 }, 0);
            const r1_64 = b.concatenate(&.{ r1_32, r1_32 }, 0);
            const r1_128 = b.concatenate(&.{ r1_64, r1_64 }, 0);
            const prod = b.mulf(w_bf16, b.concatenate(&.{ r0_128, r1_128 }, 0));
            return b.concatenate(&.{ prod, b.zeros(&.{ 256, 128 }, .bf16) }, 1);
        }
        const half1 = b.dynamicGather(s_pair, b.splat(col_off + 1, &.{ 8, 128 }, .i32), &.{1});
        const s_pair_256 = b.concatenate(&.{ half0, half1 }, 1);
        const row0_128 = scale.broadcastScaleRow128Bf16(b, s_pair_256, 0);
        const row1_128 = scale.broadcastScaleRow128Bf16(b, s_pair_256, 1);
        return b.mulf(w_bf16, b.concatenate(&.{ row0_128, row1_128 }, 0));
    }
};

/// Cast-only loader for `PostScaledMxu` (per-channel / per-tensor FP8 & INT8 weights):
/// - `.f8e4m3fn` target MXU (native A8W8): 0 VPU ops, direct `[256, 256]` load.
/// - `.bf16` target MXU (A16W8): single `arith.extf` (FP8) or `extsi -> sitofp -> to(.bf16)` (INT8).
pub const CastOnly = struct {
    pub fn loadTile256x256(
        b: *mtt.Builder,
        rhs: Vmem2D,
        k0: i64,
        n0: i64,
        rhs_k_major: bool,
        rhs_dt: mtt.DType,
        target_mxu_dt: mtt.DType,
    ) mtt.Value {
        const raw = if (rhs_k_major)
            rhs.load(b, k0, n0, 256, 256)
        else
            rhs.load(b, n0, k0, 256, 256);
        if (rhs_dt == target_mxu_dt) return raw;
        if (target_mxu_dt == .bf16) {
            return switch (rhs_dt) {
                .f8e4m3fn, .f8e5m2 => b.arithExtf(raw, .bf16),
                .i8 => b.arithSitofp(b.extsi(raw, .i32), .f32).to(.bf16),
                else => @panic("quant.loaders.CastOnly: unsupported rhs dtype"),
            };
        }
        @panic("quant.loaders.CastOnly: unsupported target MXU dtype");
    }
};

/// K-major integer weight loader (`i8`, packed `i4`, packed `u4`) for `block_k in {32, 128}`,
/// `block_n = 1` with `.f32` or `.bf16` scales. Zero VMEM scratch — caches multi-step scale
/// vectors in VREGs across consecutive `k_step`s.
pub const IntQuant = struct {
    pub const Config = struct {
        size_k: i64,
        block_k: i64,
        encoding: WeightEncoding,
        scale_dtype: mtt.DType = .f32,
        capability: Capability = .v7x,
    };

    pub const Stream = struct {
        rhs: Vmem2D,
        scales: Vmem2D,
        rhs_n0: i64,
    };

    pub const State = struct {
        cached_left: ?mtt.Value = null,
        cached_right: ?mtt.Value = null,
    };

    fn loadWeight256x128Bf16(b: *mtt.Builder, cfg: Config, rhs: Vmem2D, k0: i64, k_len: i64, rhs_n0: i64) mtt.Value {
        return switch (cfg.encoding) {
            .i8 => blk: {
                const w_i8 = rhs.load(b, k0, rhs_n0, k_len, 128);
                break :blk b.arithSitofp(b.extsi(w_i8, .i32), .f32).to(.bf16);
            },
            .i4, .u4 => blk: {
                const w_i8 = rhs.load(b, @divExact(k0, 2), rhs_n0, @divExact(k_len, 2), 128);
                const w_i4 = b.bitCastShape(w_i8, &.{ k_len, 128 }, .i4);
                const w_i32 = if (cfg.encoding == .i4) b.extsi(w_i4, .i32) else b.extui(w_i4, .i32);
                break :blk b.arithSitofp(w_i32, .f32).to(.bf16);
            },
            else => @panic("quant.loaders.IntQuant: expected i8/i4/u4 encoding"),
        };
    }

    fn loadScale256x128Bf16(
        b: *mtt.Builder,
        cfg: Config,
        scales: Vmem2D,
        k_step: usize,
        k0: i64,
        k_len: i64,
        rhs_n0: i64,
        cached: *?mtt.Value,
    ) mtt.Value {
        const k_blocks = @divExact(k_len, cfg.block_k);
        const sub_tile: i64 = if (cfg.scale_dtype == .bf16) 16 else 8;
        const blocks_per_step: i64 = @divExact(256, cfg.block_k);
        const steps_per_load: usize = @intCast(@max(@as(i64, 1), @divExact(sub_tile, blocks_per_step)));

        const s_cached: mtt.Value = if (steps_per_load == 1) blk: {
            const raw = scales.load(b, @divExact(k0, cfg.block_k), rhs_n0, k_blocks, 128);
            break :blk if (cfg.scale_dtype == .bf16) raw else raw.to(.bf16);
        } else blk: {
            if (@mod(k_step, steps_per_load) == 0 or cached.* == null) {
                const k_blk_base = @divFloor(@divExact(k0, cfg.block_k), sub_tile) * sub_tile;
                const raw = scales.load(b, k_blk_base, rhs_n0, sub_tile, 128);
                cached.* = if (cfg.scale_dtype == .bf16) raw else raw.to(.bf16);
            }
            const off: i64 = @mod(@divExact(k0, cfg.block_k), sub_tile);
            break :blk b.vectorExtractStridedSlice(cached.*.?, &.{ off, 0 }, &.{ k_blocks, 128 }, &.{ 1, 1 });
        };

        return b.shapeCast(
            b.broadcastTo(b.shapeCast(s_cached, &.{ k_blocks, 1, 128 }), &.{ k_blocks, cfg.block_k, 128 }),
            &.{ k_len, 128 },
        );
    }

    pub fn loadTile256x128(
        b: *mtt.Builder,
        cfg: Config,
        rhs: Vmem2D,
        scales: Vmem2D,
        k_step: usize,
        k0: i64,
        rhs_n0: i64,
        cached: *?mtt.Value,
    ) mtt.Value {
        const k_len = @min(@as(i64, 256), cfg.size_k - k0);
        const w_bf16 = loadWeight256x128Bf16(b, cfg, rhs, k0, k_len, rhs_n0);
        const s_bf16 = loadScale256x128Bf16(b, cfg, scales, k_step, k0, k_len, rhs_n0, cached);
        const prod = b.mulf(w_bf16, s_bf16);
        if (k_len == 256) return prod;
        return b.concatenate(&.{ prod, b.zeros(&.{ 256 - k_len, 128 }, .bf16) }, 0);
    }

    pub fn loadTile256x256(
        b: *mtt.Builder,
        cfg: Config,
        stream: Stream,
        state: *State,
        k_step: usize,
        k0: i64,
    ) mtt.Value {
        const left = loadTile256x128(b, cfg, stream.rhs, stream.scales, k_step, k0, stream.rhs_n0, &state.cached_left);
        const right = loadTile256x128(b, cfg, stream.rhs, stream.scales, k_step, k0, stream.rhs_n0 + 128, &state.cached_right);
        return b.concatenate(&.{ left, right }, 1);
    }
};

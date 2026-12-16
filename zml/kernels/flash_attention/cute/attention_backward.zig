// ==================== Backward ====================
//
// FlashAttention-2 backward for causal training attention (Lq == Lk, positions 0), with the
// `mma.sync` / `ldmatrix` building blocks of the forward `Prefill`. With S = q.k / sqrt(D),
// P = softmax(S), O = P V and the forward's logsumexp L:
//
//   P  = exp(S - L)                  recomputed per tile, never stored
//   D  = rowsum(dO * O)              (= rowsum(dP * P), computed by the caller)
//   dP = dO V^T
//   dS = P * (dP - D)
//   dV = P^T dO,  dK = dS^T Q / sqrt(D),  dQ = dS K / sqrt(D)
//
// Two kernels, without atomics:
//   - `dkdv`: a block owns 64 keys (16 per warp) and walks the query tiles from the diagonal on.
//     The transposed scores S^T = K Q^T and dP^T = V dO^T are computed directly, so P^T and dS^T
//     sit in the accumulators with keys as rows, the A operand layout of dV += P^T dO and
//     dK += dS^T Q (as P is reused for O += P V in the forward).
//   - `dq`: a block owns 64 queries and walks the key tiles up to the diagonal.
// The tiles streamed by the loop (Q/dO, resp. K/V) are double buffered with cp.async.

const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const Value = cute.Value;

const fwd = @import("attention.zig");
const Config = fwd.Config;
const matrixLoad = fwd.matrixLoad;
const mma = fwd.mma;
const packAcc = fwd.packAcc;
const unpackAcc = fwd.unpackAcc;

/// Queries and keys of every tile, and rows of every block: 4 warps of 16 rows.
pub const tile = 64;
pub const block: [3]i32 = .{ 128, 1, 1 };

pub fn supported(cfg: Config) bool {
    const dtype_ok = cfg.dtype == .bf16 or cfg.dtype == .f16;
    const head_dim_ok = cfg.head_dim == 32 or cfg.head_dim == 64 or cfg.head_dim == 128;
    return cfg.causal and cfg.splits == 1 and dtype_ok and head_dim_ok and
        cfg.query_length == cfg.key_length and @rem(cfg.query_length, tile) == 0 and
        cfg.query_heads == cfg.kv_heads;
}

/// Inputs are laid out [b, l, h, d] (q, k, v, dout) and [b, h, l] f32 (lse, delta);
/// outputs [b, l, h, d].
pub const Backward = cute.Program(Config, .{
    .name = "flash_attention_cute_backward",
    .inputs = &.{ "q", "k", "v", "dout", "lse", "delta" },
    .outputs = &.{ "dq", "dk", "dv" },
    .run = program,
});

const dkdv_kernel_name = "flash_attention_cute_backward_dkdv_kernel";
const dq_kernel_name = "flash_attention_cute_backward_dq_kernel";

fn launchConfig(b: *B, cfg: Config, kernel_name: []const u8) fwd.LaunchConfig {
    return b.makeLaunchConfig(.{
        .grid = .{ b.constant(.i32, @divExact(cfg.query_length, tile)), b.constant(.i32, cfg.query_heads), b.constant(.i32, cfg.batch) },
        .block = .{ b.constant(.i32, block[0]), b.constant(.i32, block[1]), b.constant(.i32, block[2]) },
        .dynamic_smem = b.kernelSmemSize(kernel_name),
        .stream = b.cudaStream(),
    });
}

fn program(b: *B, cfg: Config) cute.FinishError!void {
    std.debug.assert(supported(cfg));
    switch (cfg.head_dim) {
        inline 32, 64, 128 => |d| switch (cfg.dtype) {
            inline .bf16, .f16 => |dt| {
                const T = Tile(d, dt);

                b.beginFunction(dkdv_kernel_name, .cuda_kernel);
                try T.dkdv(b, cfg);
                b.endFunction(block);

                b.beginFunction(dq_kernel_name, .cuda_kernel);
                try T.dq(b, cfg);
                b.endFunction(block);

                b.beginFunction(Backward.name, .host);
                const host = try b.declareArgs(.{
                    .q = .{ .ptr = dt },
                    .k = .{ .ptr = dt },
                    .v = .{ .ptr = dt },
                    .dout = .{ .ptr = dt },
                    .lse = .{ .ptr = cute.DType.f32 },
                    .delta = .{ .ptr = cute.DType.f32 },
                    .dq = .{ .ptr = dt },
                    .dk = .{ .ptr = dt },
                    .dv = .{ .ptr = dt },
                });
                const dkdv_status = b.cudaResultStatus(b.launchEx(dkdv_kernel_name, launchConfig(b, cfg, dkdv_kernel_name), .{ host.q, host.k, host.v, host.dout, host.lse, host.delta, host.dk, host.dv }));
                const dq_status = b.cudaResultStatus(b.launchEx(dq_kernel_name, launchConfig(b, cfg, dq_kernel_name), .{ host.q, host.k, host.v, host.dout, host.lse, host.delta, host.dq }));
                b.returnHostStatus(b.select(dkdv_status.ne(0), dkdv_status, dq_status));
                b.endFunction(null);
            },
            else => unreachable,
        },
        else => unreachable,
    }
}

fn Tile(comptime d: i64, comptime dt: cute.DType) type {
    return struct {
        const row_bytes = d * 2;
        const tile_bytes = tile * row_bytes;
        /// The XORed 16-byte vector index must stay in its row: rows of d=32 only have 4 vectors.
        const swizzle_rows = @min(8, d / 8);
        /// Rows covered by one 16-byte cp.async per thread of the block.
        const copy_rows = @divExact(128, d / 8);
        /// 8-wide column tiles of a 64-wide score tile, 8-wide feature tiles.
        const score_tiles = tile / 8;
        const feature_tiles = d / 8;
        /// exp(S - L) = exp2(raw * scale_log2 - L * log2(e)).
        const scale_log2: f32 = std.math.log2e / std.math.sqrt(@as(f32, @floatFromInt(d)));
        const softmax_scale: f32 = 1.0 / std.math.sqrt(@as(f32, @floatFromInt(d)));
        /// Keep the A fragments of the block's own rows in registers for the whole loop.
        const hoist = d <= 64;
        /// Smem: 2 tiles owned by the block, 2 x 2 streamed tiles.
        const smem_bytes = 6 * tile_bytes;

        comptime {
            std.debug.assert(std.math.isPowerOfTwo(copy_rows));
            std.debug.assert(std.math.isPowerOfTwo(swizzle_rows));
        }

        const Self = @This();

        b: *B,
        cfg: Config,
        tid: Value,
        lane: Value,
        warp: Value,
        /// Byte offset of (batch, head) in the [b, l, h, d] tensors, and of their l = 0 row in [b, h, l].
        base: Value,
        stat_base: Value,
        /// cp.async: rows `copy_row + i * copy_rows`, 16-byte vector `copy_col`.
        copy_row: Value,
        copy_col: Value,
        /// ldmatrix row byte offsets and XORed vector byte offsets of this lane:
        /// A operand (rows = M), B operand with rows = N, B operand with rows = K (transposed).
        a_row: Value,
        a_vec: Value,
        bn_row: Value,
        bn_vec: Value,
        bt_row: Value,
        bt_vec: Value,

        fn init(b: *B, cfg: Config) Self {
            const tid = b.threadIdx().x;
            const lane = tid.rem(32);
            const head = b.blockIdx().y;
            const batch = b.blockIdx().z;
            const lane_xor = lane.rem(swizzle_rows);
            const lane8 = lane.rem(8);
            return .{
                .b = b,
                .cfg = cfg,
                .tid = tid,
                .lane = lane,
                .warp = tid.div(32),
                .base = batch.to(.i64).mul(cfg.query_length * cfg.query_heads * d).add(head.to(.i64).mul(d)).mul(2),
                .stat_base = batch.to(.i64).mul(cfg.query_heads).add(head.to(.i64)).mul(cfg.query_length),
                .copy_row = tid.div(d / 8),
                .copy_col = tid.rem(d / 8),
                .a_row = lane.rem(16).mul(row_bytes),
                .a_vec = lane.div(16).bitXor(lane_xor).mul(16),
                .bn_row = lane8.add(lane.div(16).mul(8)).mul(row_bytes),
                .bn_vec = lane.div(8).rem(2).bitXor(lane_xor).mul(16),
                .bt_row = lane8.add(lane.div(8).rem(2).mul(8)).mul(row_bytes),
                .bt_vec = lane.div(16).bitXor(lane_xor).mul(16),
            };
        }

        fn setupSmem(b: *B) Value {
            b.setFunctionAttribute(.named(b.ctx, "cu_attrs", .dict(b.ctx, &.{.named(b.ctx, "max_dynamic_shared_size_bytes", b.devMaxSharedMemoryOptin())})));
            b.setFunctionAttribute(.named(b.ctx, "smem.partition_num", .int(b.ctx, .i32, 1)));
            return b.allocSmemStorageAddress(smem_bytes, 128);
        }

        /// Copy rows `first..first + tile` of (batch, head) of the [b, l, h, d] tensor at `ptr` into `dst`.
        fn copyTile(t: Self, ptr: Value, first: Value, dst: Value) void {
            const b = t.b;
            const stride = t.cfg.query_heads * d * 2;
            const src = ptr.add(t.base).add(first.add(t.copy_row).to(.i64).mul(stride)).add(t.copy_col.mul(16).to(.i64));
            const dst_row = dst.add(t.copy_row.mul(row_bytes));
            inline for (0..@divExact(tile, copy_rows)) |i| {
                const row = copy_rows * i;
                // copy_row % swizzle_rows only changes by multiples of copy_rows, which keep the XOR bits.
                const vector = t.copy_col.bitXor(t.copy_row.add(row).rem(swizzle_rows)).mul(16);
                b.cpAsync16(dst_row.add(row * row_bytes).add(vector), src.add(@as(i64, row) * stride), null);
            }
        }

        /// A operand (16 x 16): rows row0..row0+15 of `base`, features 16 ks..16 ks + 15.
        fn loadA(t: Self, base: Value, comptime row0: i64, comptime ks: i64, row_offset: Value) [4]Value {
            return matrixLoad(t.b, false, base.add(row_offset).add(t.a_row).add(row0 * row_bytes).add(t.a_vec.bitXor(ks * 32)));
        }

        /// B operands of the n-tiles row0 / 8 and row0 / 8 + 1 (8 rows each) of `base`, features 16 ks..16 ks + 15.
        fn loadBn(t: Self, base: Value, comptime row0: i64, comptime ks: i64) [4]Value {
            return matrixLoad(t.b, false, base.add(t.bn_row).add(row0 * row_bytes).add(t.bn_vec.bitXor(ks * 32)));
        }

        /// B operands with K = rows row0..row0+15 of `base`, of the feature tiles 2 dp and 2 dp + 1.
        fn loadBt(t: Self, base: Value, comptime row0: i64, comptime dp: i64) [4]Value {
            return matrixLoad(t.b, true, base.add(t.bt_row).add(row0 * row_bytes).add(t.bt_vec.bitXor(dp * 32)));
        }

        fn loadF32x2(t: Self, ptr: Value, index: Value) [2]Value {
            const words = t.b.loadWords(2, ptr.add(t.stat_base.add(index.to(.i64)).mul(4)), .global, .{ .invariant = true });
            return .{ words[0].bitCast(.f32), words[1].bitCast(.f32) };
        }

        fn loadF32(t: Self, ptr: Value, index: Value) Value {
            return t.b.loadWords(1, ptr.add(t.stat_base.add(index.to(.i64)).mul(4)), .global, .{ .invariant = true })[0].bitCast(.f32);
        }

        /// Scores of a 64 x 64 tile: acc[ni][j], row lane / 4 + 8 (j / 2) of the warp's 16, column 8 ni + 2 (lane % 4) + j % 2.
        const Scores = [score_tiles][4]Value;

        /// rows(A) . rows(B)^T over the head dimension, A from `a_frags` (hoisted) or `a_base`.
        fn scores(t: Self, a_frags: ?[d / 16][4]Value, a_base: Value, b_base: Value) Scores {
            const b = t.b;
            const zero = b.constant(.f32, 0);
            var s: Scores = @splat(@splat(zero));
            const warp_rows = t.warp.mul(16 * row_bytes);
            inline for (0..d / 16) |ks| {
                const a = if (a_frags) |f| f[ks] else t.loadA(a_base, 0, ks, warp_rows);
                inline for (0..score_tiles / 2) |np| {
                    const bf = t.loadBn(b_base, np * 16, ks);
                    s[2 * np] = mma(b, dt, a, .{ bf[0], bf[1] }, s[2 * np]);
                    s[2 * np + 1] = mma(b, dt, a, .{ bf[2], bf[3] }, s[2 * np + 1]);
                }
            }
            return s;
        }

        /// acc += A . rows(B), A = `p` (scores, as 16-bit A fragments), B = the 64 rows of `b_base`.
        fn accumulate(t: Self, p: Scores, b_base: Value, acc: *[feature_tiles][4]Value) void {
            const b = t.b;
            inline for (0..tile / 16) |ks| {
                const pa: [4]Value = .{
                    b.packHalf2(p[2 * ks][0], p[2 * ks][1], dt),
                    b.packHalf2(p[2 * ks][2], p[2 * ks][3], dt),
                    b.packHalf2(p[2 * ks + 1][0], p[2 * ks + 1][1], dt),
                    b.packHalf2(p[2 * ks + 1][2], p[2 * ks + 1][3], dt),
                };
                inline for (0..feature_tiles / 2) |dp| {
                    const bf = t.loadBt(b_base, ks * 16, dp);
                    acc[2 * dp] = mma(b, dt, pa, .{ bf[0], bf[1] }, acc[2 * dp]);
                    acc[2 * dp + 1] = mma(b, dt, pa, .{ bf[2], bf[3] }, acc[2 * dp + 1]);
                }
            }
        }

        fn hoistA(t: Self, base: Value) [d / 16][4]Value {
            var frags: [d / 16][4]Value = undefined;
            const warp_rows = t.warp.mul(16 * row_bytes);
            inline for (0..d / 16) |ks| frags[ks] = t.loadA(base, 0, ks, warp_rows);
            return frags;
        }

        /// Store the accumulators of the warp's 16 rows (`first` + warp * 16) times `scale` into [b, l, h, d].
        fn store(t: Self, ptr: Value, first: Value, acc: [feature_tiles][4]Value, scale: f32) void {
            const b = t.b;
            const stride = t.cfg.query_heads * d * 2;
            inline for (0..2) |h| {
                const row = first.add(t.warp.mul(16)).add(t.lane.div(4)).add(h * 8);
                const row_ptr = ptr.add(t.base).add(row.to(.i64).mul(stride)).add(t.lane.rem(4).mul(4).to(.i64));
                inline for (0..feature_tiles) |di| {
                    const word = b.packHalf2(acc[di][h * 2].mul(scale), acc[di][h * 2 + 1].mul(scale), dt);
                    b.storeWords(1, row_ptr.add(di * 16), .global, .{word});
                }
            }
        }

        fn packAll(b: *B, acc: [feature_tiles][4]Value) [feature_tiles]Value {
            var result: [feature_tiles]Value = undefined;
            inline for (0..feature_tiles) |i| result[i] = packAcc(b, acc[i]);
            return result;
        }

        fn unpackAll(b: *B, values: []const Value) [feature_tiles][4]Value {
            var result: [feature_tiles][4]Value = undefined;
            inline for (0..feature_tiles) |i| result[i] = unpackAcc(b, values[i]);
            return result;
        }

        // -------------------- dK, dV --------------------

        const DkDv = struct {
            t: Self,
            a: Args,
            k_smem: Value,
            v_smem: Value,
            streamed: Value,
            key_tile: Value,
            k_frags: ?[d / 16][4]Value,
            v_frags: ?[d / 16][4]Value,

            const Args = struct { q: Value, k: Value, v: Value, dout: Value, lse: Value, delta: Value, dk: Value, dv: Value };
            const carried = 2 * feature_tiles;

            /// Q and dO of query tile `query_tile`, in the buffer of parity `p`.
            fn qSmem(s: DkDv, p: Value) Value {
                return s.streamed.add(p.mul(2 * tile_bytes));
            }

            fn prefetch(s: DkDv, query_tile: Value, p: Value) void {
                const first = query_tile.mul(tile);
                s.t.copyTile(s.a.q, first, s.qSmem(p));
                s.t.copyTile(s.a.dout, first, s.qSmem(p).add(tile_bytes));
            }

            fn step(s: DkDv, comptime masked: bool, query_tile: Value, carried_in: [carried]Value) [carried]Value {
                const t = s.t;
                const b = t.b;
                const tiles = @divExact(t.cfg.query_length, tile);
                const p = query_tile.sub(s.key_tile).rem(2);
                b.cpAsyncWaitAll();
                b.syncThreads();
                var next_tile = b.openIf(query_tile.add(1).lt(tiles));
                {
                    s.prefetch(query_tile.add(1), b.constant(.i32, 1).sub(p));
                    next_tile.close();
                }
                const q_smem = s.qSmem(p);
                const do_smem = q_smem.add(tile_bytes);

                // Statistics of this thread's query columns 8 ni + 2 (lane % 4) + {0, 1}.
                const first_query = query_tile.mul(tile);
                var lse: [score_tiles][2]Value = undefined;
                var delta: [score_tiles][2]Value = undefined;
                inline for (0..score_tiles) |ni| {
                    const col = first_query.add(ni * 8).add(t.lane.rem(4).mul(2));
                    const l = t.loadF32x2(s.a.lse, col);
                    lse[ni] = .{ l[0].mul(std.math.log2e), l[1].mul(std.math.log2e) };
                    delta[ni] = t.loadF32x2(s.a.delta, col);
                }

                // S^T = K Q^T and dP^T = V dO^T: rows are the warp's keys, columns the tile's queries.
                var pt = t.scores(s.k_frags, s.k_smem, q_smem);
                const dpt = t.scores(s.v_frags, s.v_smem, do_smem);
                var dst: Scores = undefined;
                const first_key = s.key_tile.mul(tile).add(t.warp.mul(16)).add(t.lane.div(4));
                inline for (0..score_tiles) |ni| {
                    inline for (0..4) |j| {
                        var prob = b.exp2Approx(pt[ni][j].mul(scale_log2).sub(lse[ni][j % 2]));
                        if (masked) {
                            const key = first_key.add((j / 2) * 8);
                            const query = first_query.add(ni * 8).add(t.lane.rem(4).mul(2)).add(j % 2);
                            prob = b.select(key.le(query), prob, b.constant(.f32, 0));
                        }
                        pt[ni][j] = prob;
                        dst[ni][j] = prob.mul(dpt[ni][j].sub(delta[ni][j % 2]));
                    }
                }

                // dV += P^T dO, dK += dS^T Q.
                var dk = unpackAll(b, carried_in[0..feature_tiles]);
                var dv = unpackAll(b, carried_in[feature_tiles..]);
                t.accumulate(pt, do_smem, &dv);
                t.accumulate(dst, q_smem, &dk);
                return packAll(b, dk) ++ packAll(b, dv);
            }
        };

        fn dkdv(b: *B, cfg: Config) cute.FinishError!void {
            const args = try b.declareArgs(.{
                .q = .{ .ptr = dt },
                .k = .{ .ptr = dt },
                .v = .{ .ptr = dt },
                .dout = .{ .ptr = dt },
                .lse = .{ .ptr = cute.DType.f32 },
                .delta = .{ .ptr = cute.DType.f32 },
                .dk = .{ .ptr = dt },
                .dv = .{ .ptr = dt },
            });
            const smem = setupSmem(b);
            const t: Self = .init(b, cfg);
            const key_tile = b.blockIdx().x;
            var s: DkDv = .{
                .t = t,
                .a = .{
                    .q = b.ptrToInt(args.q, .i64),
                    .k = b.ptrToInt(args.k, .i64),
                    .v = b.ptrToInt(args.v, .i64),
                    .dout = b.ptrToInt(args.dout, .i64),
                    .lse = b.ptrToInt(args.lse, .i64),
                    .delta = b.ptrToInt(args.delta, .i64),
                    .dk = b.ptrToInt(args.dk, .i64),
                    .dv = b.ptrToInt(args.dv, .i64),
                },
                .k_smem = smem,
                .v_smem = smem.add(tile_bytes),
                .streamed = smem.add(2 * tile_bytes),
                .key_tile = key_tile,
                .k_frags = null,
                .v_frags = null,
            };
            const first_key = key_tile.mul(tile);
            t.copyTile(s.a.k, first_key, s.k_smem);
            t.copyTile(s.a.v, first_key, s.v_smem);
            // The diagonal tile is the first one with visible queries.
            s.prefetch(key_tile, b.constant(.i32, 0));
            if (hoist) {
                b.cpAsyncWaitAll();
                b.syncThreads();
                s.k_frags = t.hoistA(s.k_smem);
                s.v_frags = t.hoistA(s.v_smem);
            }

            const zero = b.constant(.f32, 0);
            var acc: [DkDv.carried]Value = undefined;
            for (&acc) |*v| v.* = packAcc(b, .{ zero, zero, zero, zero });
            acc = s.step(true, key_tile, acc);
            var loop = b.openFor(key_tile.add(1), b.constant(.i32, @divExact(cfg.query_length, tile)), 1, acc);
            {
                loop.yield(s.step(false, loop.iv, loop.carried[0..DkDv.carried].*));
            }
            const results = loop.results[0..DkDv.carried].*;
            t.store(s.a.dk, first_key, unpackAll(b, results[0..feature_tiles]), softmax_scale);
            t.store(s.a.dv, first_key, unpackAll(b, results[feature_tiles..]), 1.0);
        }

        // -------------------- dQ --------------------

        const Dq = struct {
            t: Self,
            a: Args,
            q_smem: Value,
            do_smem: Value,
            streamed: Value,
            query_tile: Value,
            q_frags: ?[d / 16][4]Value,
            do_frags: ?[d / 16][4]Value,
            /// Statistics of this thread's rows lane / 4 and lane / 4 + 8.
            lse: [2]Value,
            delta: [2]Value,

            const Args = struct { q: Value, k: Value, v: Value, dout: Value, lse: Value, delta: Value, dq: Value };
            const carried = feature_tiles;

            fn kSmem(s: Dq, p: Value) Value {
                return s.streamed.add(p.mul(2 * tile_bytes));
            }

            fn prefetch(s: Dq, key_tile: Value, p: Value) void {
                const first = key_tile.mul(tile);
                s.t.copyTile(s.a.k, first, s.kSmem(p));
                s.t.copyTile(s.a.v, first, s.kSmem(p).add(tile_bytes));
            }

            fn step(s: Dq, comptime masked: bool, key_tile: Value, carried_in: [carried]Value) [carried]Value {
                const t = s.t;
                const b = t.b;
                const p = key_tile.rem(2);
                b.cpAsyncWaitAll();
                b.syncThreads();
                var next_tile = b.openIf(key_tile.lt(s.query_tile));
                {
                    s.prefetch(key_tile.add(1), b.constant(.i32, 1).sub(p));
                    next_tile.close();
                }
                const k_smem = s.kSmem(p);
                const v_smem = k_smem.add(tile_bytes);

                // S = Q K^T and dP = dO V^T: rows are the warp's queries, columns the tile's keys.
                var ps = t.scores(s.q_frags, s.q_smem, k_smem);
                const dp = t.scores(s.do_frags, s.do_smem, v_smem);
                var ds: Scores = undefined;
                const first_query = s.query_tile.mul(tile).add(t.warp.mul(16)).add(t.lane.div(4));
                const first_key = key_tile.mul(tile).add(t.lane.rem(4).mul(2));
                inline for (0..score_tiles) |ni| {
                    inline for (0..4) |j| {
                        var prob = b.exp2Approx(ps[ni][j].mul(scale_log2).sub(s.lse[j / 2]));
                        if (masked) {
                            const key = first_key.add(ni * 8 + j % 2);
                            const query = first_query.add((j / 2) * 8);
                            prob = b.select(key.le(query), prob, b.constant(.f32, 0));
                        }
                        ps[ni][j] = prob;
                        ds[ni][j] = prob.mul(dp[ni][j].sub(s.delta[j / 2]));
                    }
                }

                // dQ += dS K.
                var dq_acc = unpackAll(b, carried_in[0..]);
                t.accumulate(ds, k_smem, &dq_acc);
                return packAll(b, dq_acc);
            }
        };

        fn dq(b: *B, cfg: Config) cute.FinishError!void {
            const args = try b.declareArgs(.{
                .q = .{ .ptr = dt },
                .k = .{ .ptr = dt },
                .v = .{ .ptr = dt },
                .dout = .{ .ptr = dt },
                .lse = .{ .ptr = cute.DType.f32 },
                .delta = .{ .ptr = cute.DType.f32 },
                .dq = .{ .ptr = dt },
            });
            const smem = setupSmem(b);
            const t: Self = .init(b, cfg);
            const query_tile = b.blockIdx().x;
            const first_query = query_tile.mul(tile);
            const row = first_query.add(t.warp.mul(16)).add(t.lane.div(4));
            const lse_ptr = b.ptrToInt(args.lse, .i64);
            const delta_ptr = b.ptrToInt(args.delta, .i64);
            var s: Dq = .{
                .t = t,
                .a = .{
                    .q = b.ptrToInt(args.q, .i64),
                    .k = b.ptrToInt(args.k, .i64),
                    .v = b.ptrToInt(args.v, .i64),
                    .dout = b.ptrToInt(args.dout, .i64),
                    .lse = lse_ptr,
                    .delta = delta_ptr,
                    .dq = b.ptrToInt(args.dq, .i64),
                },
                .q_smem = smem,
                .do_smem = smem.add(tile_bytes),
                .streamed = smem.add(2 * tile_bytes),
                .query_tile = query_tile,
                .q_frags = null,
                .do_frags = null,
                .lse = .{ t.loadF32(lse_ptr, row).mul(std.math.log2e), t.loadF32(lse_ptr, row.add(8)).mul(std.math.log2e) },
                .delta = .{ t.loadF32(delta_ptr, row), t.loadF32(delta_ptr, row.add(8)) },
            };
            t.copyTile(s.a.q, first_query, s.q_smem);
            t.copyTile(s.a.dout, first_query, s.do_smem);
            s.prefetch(b.constant(.i32, 0), b.constant(.i32, 0));
            if (hoist) {
                b.cpAsyncWaitAll();
                b.syncThreads();
                s.q_frags = t.hoistA(s.q_smem);
                s.do_frags = t.hoistA(s.do_smem);
            }

            const zero = b.constant(.f32, 0);
            var acc: [Dq.carried]Value = undefined;
            for (&acc) |*v| v.* = packAcc(b, .{ zero, zero, zero, zero });
            var loop = b.openFor(b.constant(.i32, 0), query_tile, 1, acc);
            {
                loop.yield(s.step(false, loop.iv, loop.carried[0..Dq.carried].*));
            }
            const results = s.step(true, query_tile, loop.results[0..Dq.carried].*);
            t.store(s.a.dq, first_query, unpackAll(b, &results), softmax_scale);
        }
    };
}

test "CuTe attention backward emits both kernels" {
    for ([_]i64{ 32, 64, 128 }) |head_dim| {
        const ir = try Backward.emit(std.testing.allocator, .{
            .batch = 2,
            .query_length = 256,
            .key_length = 256,
            .query_heads = 4,
            .kv_heads = 4,
            .head_dim = head_dim,
            .dtype = .bf16,
        });
        defer std.testing.allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, dkdv_kernel_name) != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, dq_kernel_name) != null);
    }
}

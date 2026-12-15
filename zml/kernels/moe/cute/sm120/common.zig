//! Machinery shared by the SM120 MXFP4 and NVFP4 grouped GEMMs: the warp
//! layout, `Config` and tile N, the static persistent tile schedule, the
//! pipeline barriers, the bulk copies and `ldmatrix` fragments, the
//! block-scaled warp MMAs of the column groups, the routing weights, the gated
//! activations and the BF16 row epilogue.
const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const V = cute.Value;
const Activation = @import("zml/kernels/moe/api").Activation;
const stdx = @import("stdx");

const isDirect = @import("../common/moe.zig").isDirect;

/// Warps 0-7 each own 16 weight rows of the 128-row tile; warp 8 is the producer.
pub const consumer_warps = 8;
pub const consumer_threads = consumer_warps * 32;
pub const threads = consumer_threads + 32;
/// Largest dynamic shared-memory allocation of an SM120 CTA.
pub const smem_capacity = 101376;
/// The stages follow the barriers, aligned for the 128-byte swizzle.
pub const stage_base = 1024;
/// The GEMM M must be a multiple of this many rows: whole M tiles.
pub const m_alignment = 128;

pub const tile_widths = [_]i64{ 8, 16, 32, 64, 128 };

pub const Config = struct {
    experts: i64,
    /// GEMM output rows (2 x intermediate for gate/up, hidden for down).
    m: i64,
    /// Tile N: rows in one routed expert group.
    n: i64,
    /// Reduction dimension, a multiple of the GEMM's `k_alignment`.
    k: i64,
    groups: i64,
    /// Resident CTAs: one per SM.
    persistent_ctas: i64,
    /// Token/top-k routes; sizes the route-ordered output.
    routes: i64,
    /// The activation `upQuantized` fuses: a SwiGLU, clamped by its limit (gate
    /// above, up on both sides), a capped SwiGLU, or a GeGLU with the tanh GELU.
    /// Null for `downRows`, which stores the rows as they are.
    activation: ?Activation,
    /// Multiply each output row by its entry in the `routing_weights` operand.
    scale_rows: bool,
    /// Ungrouped routing: group `g` is route `g` and holds one live row.
    direct: bool,

    /// Rows stored per group in the routed operands: one whole N tile.
    pub fn groupRows(self: Config) i64 {
        return self.n;
    }

    pub fn routedRows(self: Config) i64 {
        return self.groups * self.n;
    }
};

/// What a GEMM's M and K stand for, in the messages of `validate`.
pub const Dims = struct {
    projection: []const u8,
    m: []const u8 = "M",
    k: []const u8 = "K",
};

/// Checks the M and K of a GEMM of `format` ("MXFP4", "NVFP4"), whose K is a
/// multiple of `k_alignment`.
pub fn validate(comptime format: []const u8, comptime k_alignment: i64, cfg: Config, comptime dims: Dims) void {
    const prefix = "cute SM120 " ++ format ++ " " ++ dims.projection ++ " GEMM expects ";
    stdx.debug.assert(@rem(cfg.m, m_alignment) == 0, prefix ++ dims.m ++ " to be a multiple of {}, got {}", .{ m_alignment, cfg.m });
    stdx.debug.assert(@rem(cfg.k, k_alignment) == 0, prefix ++ dims.k ++ " to be a multiple of {}, got {}", .{ k_alignment, cfg.k });
}

/// GEMM tile N, which is also the routed expert-group size: the routes of an
/// average expert, rounded up to a power of two, so that each expert's weight
/// tiles are read once per group instead of once per few rows.
pub fn tileN(tokens: i64, experts: i64, topk: i64) i64 {
    if (isDirect(tokens)) return 8;
    const per_expert = std.math.divCeil(i64, tokens * topk, experts) catch unreachable;
    return @intCast(std.math.clamp(std.math.ceilPowerOfTwoAssert(u64, @intCast(per_expert)), 8, 128));
}

/// Raises the kernel's dynamic shared-memory limit to the device's opt-in maximum.
pub fn allowMaxSharedMemory(b: *B) void {
    b.setFunctionAttribute(.named(b.ctx, "cu_attrs", .dict(b.ctx, &.{.named(b.ctx, "max_dynamic_shared_size_bytes", b.devMaxSharedMemoryOptin())})));
}

/// Launches `grid` persistent CTAs of `kernel_name` with PDL from the host
/// function, which returns the launch status.
pub fn launchPersistent(b: *B, kernel_name: [:0]const u8, grid: i64, args: anytype) void {
    const one = b.constant(.i32, 1);
    const config = b.makeLaunchConfig(.{
        .grid = .{ b.constant(.i32, @as(i32, @intCast(grid))), one, one },
        .block = .{ b.constant(.i32, threads), one, one },
        .dynamic_smem = b.kernelSmemSize(kernel_name),
        .stream = b.cudaStream(),
        .cluster = .{ one, one, one },
        .use_pdl = true,
    });
    b.returnHostStatus(b.cudaResultStatus(b.launchEx(kernel_name, config, args)));
}

pub fn loadGlobal(b: *B, base: V, index: V) V {
    return b.loadWords(1, base.add(index.to(.i64).mul(4)), .global, .{})[0];
}

pub fn loadShared(b: *B, address: V) V {
    return b.loadWords(1, address, .shared, .{})[0];
}

/// Copies `bytes` (a multiple of 16) from global to shared memory, completing
/// as many bytes of `barrier`'s transaction. The `shared::cluster` form of the
/// NVVM intrinsic compiles to a CUDA syscall on SM120, for which the driver
/// reserves several GB of device memory at the first launch.
pub fn bulkCopy(b: *B, destination: V, source: V, bytes: V, barrier: V) void {
    b.inlinePtx("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];", &.{}, &.{ destination, source, bytes, barrier }, .{ .side_effects = true });
}

/// Spins until phase `phase` of `barrier` completes. A stage turns over in
/// well under a microsecond, less than the suspending wait of `mbarrierWait`
/// takes to resume.
pub fn wait(b: *B, barrier: V, phase: V) void {
    var pending = b.openWhile(.{}, .{});
    pending.yieldBefore(b.mbarrierTryWait(barrier, phase, .{}).eq(false), .{});
    pending.yieldAfter(.{});
}

/// The next stage of a ring of `stages` and the barrier phase it is at.
pub fn advance(b: *B, stages: i64, index: V, phase: V) [2]V {
    const next = index.add(1);
    const wraps = next.eq(stages);
    return .{ b.select(wraps, b.constant(.i32, 0), next), b.select(wraps, phase.bitXor(1), phase) };
}

/// One 128xN tile of the static persistent schedule.
pub const Tile = struct {
    group: V,
    /// 128-row tile of the expert's weight rows.
    m: V,
    expert: V,
    /// Live rows of the group; none skips the tile.
    size: V,

    /// Work item `work` of the schedule, `m_tiles` tiles per group.
    pub fn at(b: *B, cfg: Config, m_tiles: i64, schedule: V, work: V) Tile {
        const group = work.div(m_tiles);
        const expert = loadGlobal(b, schedule, group);
        return .{
            .group = group,
            .m = work.rem(m_tiles),
            .expert = expert,
            // Direct routes of other expert-parallel ranks carry expert -1.
            .size = if (cfg.direct) b.select(expert.ge(0), b.constant(.i32, 1), b.constant(.i32, 0)) else loadGlobal(b, schedule, group.add(cfg.groups)),
        };
    }
};

/// The XOR the swizzle of `row_bytes`-byte rows applies to the byte offset of
/// a 16-byte unit in row `g`: bits 7 and up of the row's offset, as many as
/// the swizzle has units. Rows `g`, `g + 8` and `g + 8 j` share it.
pub fn unitSwizzle(row_bytes: i64, g: V) V {
    return g.mul(row_bytes).shrLogical(7).bitAnd(@as(i32, @intCast(@divExact(row_bytes, 16) - 1))).mul(16);
}

/// The `ldmatrix` row a consumer lane addresses: lane `8 q + r` gives row `r`
/// of matrix `q`. Four A matrices are rows `g` and `g + 8` of two consecutive
/// 16-byte units; a pair of B column groups is four, the two units of rows
/// `8 j + g`, then of rows `8 j + 8 + g`.
pub const Lanes = struct {
    /// Offsets of the lane's A and B rows.
    a: V,
    b: V,
    /// The lane's unit, `0` or `16`, in A and in B.
    a_unit: V,
    b_unit: V,
    /// The swizzle of row `r`'s units, which rows `r + 8 i` share.
    a_swizzle: V,
    b_swizzle: V,
    /// Offset of the lane's A scales in a 128x4 atom.
    sfa: V,
    g: V,

    /// The lanes of `warp` over A rows of `a_row_bytes` and B rows of `b_row_bytes`.
    pub fn of(warp: V, lane: V, a_row_bytes: i64, b_row_bytes: i64) Lanes {
        const g = lane.div(4);
        const t = lane.rem(4);
        const matrix = lane.div(8);
        const matrix_row = lane.rem(8);
        // Lanes with an even `t` carry the scales of row `g`, the others of row `g + 8`.
        const scale_row = warp.mul(16).add(g).add(t.rem(2).mul(8));
        return .{
            .a = warp.mul(16).add(matrix.rem(2).mul(8)).add(matrix_row).mul(a_row_bytes),
            .b = matrix.div(2).mul(8).add(matrix_row).mul(b_row_bytes),
            .a_unit = matrix.div(2).mul(16),
            .b_unit = matrix.rem(2).mul(16),
            .a_swizzle = unitSwizzle(a_row_bytes, matrix_row),
            .b_swizzle = unitSwizzle(b_row_bytes, matrix_row),
            .sfa = scale_row.rem(32).mul(16).add(scale_row.div(32).mul(4)),
            .g = g,
        };
    }
};

/// `ldmatrix` of `n` 8x8 matrices of 16-bit values: lane `8 q + r` addresses
/// row `r` of matrix `q`, and lane `4 g + t` receives word `t` of row `g` of each.
pub fn ldmatrix(comptime n: usize, b: *B, address: V) [n]V {
    const ptx = switch (n) {
        2 => "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        4 => "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        else => unreachable,
    };
    return b.inlinePtx(ptx, &@as([n]cute.DType, @splat(.i32)), &.{address}, .{ .side_effects = true });
}

/// The scale words of the column groups of a 128x4 atom at `atom`: those of
/// columns `8 j + g`, j = m, m + 4, m + 8, m + 12, are one 16-byte slot.
pub fn ColumnScales(comptime ng: usize) type {
    return [@min(4, ng)][4]V;
}

pub fn loadColumnScales(b: *B, comptime ng: usize, atom: V, lanes: Lanes) ColumnScales(ng) {
    var sfb: ColumnScales(ng) = undefined;
    const slot = atom.add(lanes.g.mul(16));
    inline for (&sfb, 0..) |*words, m| words.* = b.loadWords(4, slot.add(m * 128), .shared, .{});
    return sfb;
}

/// A block-scaled `mma.sync` of one A fragment and one column group: `ptx`
/// takes A, B, the accumulator, the row and column scale words, then the
/// scale byte selector `$16` of both operands and the thread selector `$17`.
pub fn mma(b: *B, comptime ptx: []const u8, a: [4]V, bq: [2]V, acc: [4]V, sfa: V, sfb: V, selector: V) [4]V {
    return b.inlinePtx(ptx, &.{ .f32, .f32, .f32, .f32 }, &.{ a[0], a[1], a[2], a[3], bq[0], bq[1], acc[0], acc[1], acc[2], acc[3], sfa, sfb, selector, b.constant(.i16, 0) }, .{ .side_effects = false });
}

/// `acc += A x B` of one A fragment `wa` against every column group of 8, B
/// rows of `row_bytes` at `columns`. `live` is the number of column groups
/// holding routed rows, or null when all of them do.
pub fn columnGroupMmas(b: *B, comptime ptx: []const u8, comptime ng: usize, wa: [4]V, columns: V, row_bytes: i64, sfa: V, sfb: ColumnScales(ng), selector: V, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    var result = acc;
    inline for (0..(ng + 1) / 2) |pair| {
        const j = 2 * pair;
        // Accumulators of the pair: one column group when `ng` is odd and this is the last.
        const width: usize = 4 * @as(usize, @min(2, ng - j));
        const at = columns.add(@as(i64, @intCast(8 * j)) * row_bytes);
        // Partial tiles guard each pair: the guards keep the compiler from
        // issuing the shared-memory loads of the next MMAs ahead of the
        // current one, which full tiles want.
        var guard = if (live) |groups| b.openIfElse(groups.gt(j), @as([width]cute.DType, @splat(.f32))) else null;
        var out: [width]V = result[4 * j ..][0..width].*;
        if (width == 8) {
            const wb = ldmatrix(4, b, at);
            out[0..4].* = mma(b, ptx, wa, wb[0..2].*, out[0..4].*, sfa, sfb[j % 4][j / 4], selector);
            const next = mma(b, ptx, wa, wb[2..4].*, out[4..8].*, sfa, sfb[(j + 1) % 4][(j + 1) / 4], selector);
            // The second group of a partial tile's last pair may hold no rows.
            for (out[4..8], next) |*o, x| o.* = if (live) |groups| b.select(groups.gt(j + 1), x, o.*) else x;
        } else {
            out[0..4].* = mma(b, ptx, wa, ldmatrix(2, b, at), out[0..4].*, sfa, sfb[j % 4][j / 4], selector);
        }
        if (guard) |*gd| {
            gd.yieldThen(out);
            gd.yieldElse(result[4 * j ..][0..width].*);
            out = gd.results;
        }
        result[4 * j ..][0..width].* = out;
    }
    return result;
}

/// The global addresses (i64) of the routing operands of the epilogues.
pub const Routing = struct {
    /// `[groups * n]` route of each physical routed row.
    route_inverse: V,
    /// `[routes]` FP32 routing weights.
    routing_weights: V,

    /// The route of column `column` of `tile`.
    pub fn route(self: Routing, b: *B, cfg: Config, tile: Tile, column: V) V {
        return if (cfg.direct) tile.group else loadGlobal(b, self.route_inverse, tile.group.mul(cfg.n).add(column));
    }
};

/// The routing weights of the tile's columns: lane `c % 32` of each warp
/// holds that of column `c`, which `columnWeight` hands to the lanes of the
/// column.
pub fn RouteWeights(comptime n: usize) type {
    return [(n + 31) / 32]V;
}

pub fn routeWeights(b: *B, cfg: Config, comptime n: usize, routing: Routing, tile: Tile, lane: V) RouteWeights(n) {
    var weights: RouteWeights(n) = undefined;
    inline for (&weights, 0..) |*weight, r| {
        const column = lane.add(32 * r);
        var live = b.openIfElse(column.lt(tile.size), [1]cute.DType{.f32});
        live.yieldThen(.{loadGlobal(b, routing.routing_weights, routing.route(b, cfg, tile, column)).bitCast(.f32)});
        live.yieldElse(.{b.constant(.f32, 0)});
        weight.* = live.results[0];
    }
    return weights;
}

/// The routing weight of column `t * 2 + 8 * j + h`; all lanes of the warp take part.
pub fn columnWeight(b: *B, comptime n: usize, weights: RouteWeights(n), t: V, comptime j: usize, comptime h: usize) V {
    return b.shuffleIdx(weights[j / 4], t.mul(2).add((8 * j) % 32 + h));
}

/// `cap * tanh(x / cap)`: tanh(y) = 1 - 2 / (2^(2 y log2 e) + 1).
pub fn softcap(b: *B, x: V, cap: f32) V {
    return b.rcpApprox(b.exp2Approx(x.mul(2.0 * std.math.log2e / cap)).add(1.0)).mul(-2.0 * cap).add(cap);
}

/// The gated `activation` of a gate and an up projection: SwiGLU (with the
/// gate clamped above and the up projection on both sides by its limit),
/// capped SwiGLU, or GeGLU with the tanh GELU.
pub fn activate(b: *B, activation: Activation, gate_projection: V, up_projection: V) V {
    var gate = gate_projection;
    var up = up_projection;
    switch (activation) {
        .swiglu => |swiglu| if (swiglu.limit) |limit| {
            gate = gate.minimum(limit);
            up = up.maximum(-limit).minimum(limit);
        },
        else => {},
    }
    const argument = switch (activation) {
        // gelu_tanh(x) = x * sigmoid(2 * sqrt(2 / pi) * (x + 0.044715 x^3))
        .geglu_tanh => gate.add(gate.mul(gate).mul(gate).mul(0.044715)).mul(1.5957691216057308),
        else => gate,
    };
    const sigmoid = b.rcpApprox(b.exp2Approx(argument.mul(-std.math.log2e)).add(1.0));
    return switch (activation) {
        .capped_swiglu => |caps| softcap(b, gate, caps.gate_cap).mul(sigmoid).mul(softcap(b, up, caps.up_cap)),
        else => gate.mul(sigmoid).mul(up),
    };
}

/// Down epilogue: the tile, times `alpha` when given and the routing weights
/// when `cfg.scale_rows`, as BF16 `[n][128]` in shared memory at `epi`, then
/// stored in 16-byte runs to the BF16 `[routes, m]` rows of its routes at `out`.
/// Lane `4 g + t` of warp `w` holds rows `16 w + g` (`row`) and `row + 8`, and
/// columns `2 t`, `2 t + 1` of each group of 8.
pub fn storeRows(b: *B, cfg: Config, comptime n: usize, out: V, routing: Routing, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, alpha: ?V, row: V, t: V, tid: V) void {
    // The reference rounds the weighted rows to BF16.
    const weights: ?RouteWeights(n) = if (cfg.scale_rows) routeWeights(b, cfg, n, routing, tile, tid.rem(32)) else null;
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            const column = t.mul(2).add(8 * j + h);
            const weight = if (weights) |w| columnWeight(b, n, w, t, j, h) else null;
            const factor = if (weight) |w| (if (alpha) |s| w.mul(s) else w) else alpha;
            const address = epi.add(column.mul(128).add(row).mul(2));
            inline for (0..2) |half| {
                var value = acc[4 * j + 2 * half + h];
                if (factor) |f| value = value.mul(f);
                b.storeHalf(address.add(16 * half), .shared, b.f32ToBf16Bits(value));
            }
        }
        live.close();
    }
    b.barrierCtaSyncAligned(1, consumer_threads);
    inline for (0..(n * 16 + consumer_threads - 1) / consumer_threads) |pass| {
        const run = tid.add(pass * consumer_threads);
        const column = run.div(16);
        var live = b.openIf(column.lt(tile.size));
        const route = routing.route(b, cfg, tile, column);
        const address = out.add(route.to(.i64).mul(cfg.m).add(tile.m.mul(128)).mul(2)).add(run.rem(16).mul(16));
        b.storeWords(4, address, .global, b.loadWords(4, epi.add(run.mul(16)), .shared, .{}));
        live.close();
    }
    // The next tile overwrites the copy.
    b.barrierCtaSyncAligned(1, consumer_threads);
}

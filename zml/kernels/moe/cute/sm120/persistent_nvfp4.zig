//! SM120 NVFP4 x NVFP4 grouped GEMM, hand-scheduled.
//!
//! The warp-MMA counterpart of `sm10x/persistent_nvfp4.zig`, with the same
//! operands: SM120 has no tensor memory, so the product is
//! `mma.sync ... kind::mxf4nvf4 ... m16n8k64` with accumulators in registers.
//!
//! One persistent CTA computes 128xN output tiles: 128 weight rows of one
//! expert (the MMA's M operand) against the N routed rows of one expert
//! group. Warp 8 streams K through a ring of stages of 64-wide chunks: the
//! packed weights and activations through swizzled 2D tensor maps over their
//! row-major bytes (see `Plan`), the 128x4 scale atoms as plain bulk copies.
//! Warps 0-7 each own 16 weight rows and N / 8 column groups, then run one of
//! the two epilogues through a shared-memory copy of the tile. The machinery
//! shared with `persistent_mxfp4.zig` is in `common.zig`.
const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const V = cute.Value;
const stdx = @import("stdx");

const nvfp4 = @import("../common/nvfp4.zig");
const common = @import("common.zig");
const consumer_warps = common.consumer_warps;
const consumer_threads = common.consumer_threads;
const threads = common.threads;
const smem_capacity = common.smem_capacity;
const stage_base = common.stage_base;
const Lanes = common.Lanes;
const Tile = common.Tile;
const loadGlobal = common.loadGlobal;
const loadShared = common.loadShared;
const wait = common.wait;

pub const Config = common.Config;
pub const Dims = common.Dims;
pub const m_alignment = common.m_alignment;
pub const tile_widths = common.tile_widths;
pub const tileN = common.tileN;

/// Values along K of one MMA.
pub const k_chunk = 64;
/// The GEMM K must be a multiple of this many values: whole K chunks, as the
/// last stage of a tile may hold fewer chunks than the others.
pub const k_alignment = k_chunk;

/// Checks the M and K of a GEMM.
pub fn validate(cfg: Config, comptime dims: Dims) void {
    common.validate("NVFP4", k_alignment, cfg, dims);
}

const mma_ptx = "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 " ++
    "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, {$14}, {$16, $17}, {$15}, {$16, $17};";

/// What the consumer warps do with each finished 128xN accumulator tile;
/// `buildProgram` picks it from `Config.activation`.
const Epilogue = enum {
    /// Up projection: per-expert dequantization scale, BF16 rounding, the
    /// gated activation of the interleaved gate/up rows (optionally clamped or
    /// soft-capped), the routing weight when it precedes the down projection,
    /// BF16 rounding, then NVFP4 quantization (E4M3 scale per 16 activations,
    /// scaled by the per-expert activation global scale) into the down GEMM's
    /// packed input and 128x4 scale layouts.
    quantized,
    /// Down projection: per-expert dequantization scale and, when this
    /// projection applies it, the routing weight, then BF16 rows stored in
    /// route order `[routes, m]`, skipping padding rows.
    rows,
};

/// Shared-memory plan: the full and empty barriers of every stage, the ring
/// of stages (A `[128][s * 32]`, SFA `[s][512]`, B `[n][s * 32]`, SFB
/// `[s][512]`), then the epilogue's copy of the tile.
///
/// A and B are tensor-map boxes of whole rows of a stage, `s * 32` bytes. The
/// consumers read their MMA fragments with `ldmatrix`, eight rows of one
/// 16-byte unit of a chunk per matrix: the tensor maps swizzle the units by
/// the row (`common.unitSwizzle`), which puts those eight rows in distinct
/// banks.
const Plan = struct {
    m_tiles: i64,
    chunks: i64,
    /// Chunks per stage.
    s: i64,
    fills: i64,
    /// Chunks of the last stage of a tile.
    last: i64,
    stages: i64,
    stage_bytes: i64,
    sfa: i64,
    b: i64,
    sfb: i64,
    empty: i64,
    epi: i64,
    smem_bytes: i64,
    grid: i64,

    fn of(cfg: Config, epilogue: Epilogue) Plan {
        const chunks = @divExact(cfg.k, k_chunk);
        // Measured on an RTX 5090: 128 K per stage for the widest tile, 256
        // below. The A box of a stage is one row segment per weight row
        // whatever its width, and three stages already saturate the ring.
        // A power of two, for the swizzle.
        const s: i64 = @min(std.math.floorPowerOfTwo(i64, chunks), @as(i64, if (cfg.n <= 64) 4 else 2));
        const fills = @divTrunc(chunks + s - 1, s);
        const sfa = 128 * s * 32;
        const b = sfa + s * 512;
        const sfb = b + cfg.n * s * 32;
        // Each stage starts at a whole swizzle pattern.
        const stage_bytes = std.mem.alignForward(i64, sfb + s * 512, 1024);
        // BF16 `[n][64]` activations or BF16 `[n][128]` rows.
        const epi_bytes = cfg.n * @as(i64, if (epilogue == .quantized) 128 else 256);
        const stages = @min(@divTrunc(smem_capacity - stage_base - epi_bytes, stage_bytes), 8);
        std.debug.assert(stages >= 1);
        const epi = stage_base + stages * stage_bytes;
        const m_tiles = @divExact(cfg.m, 128);
        return .{
            .m_tiles = m_tiles,
            .chunks = chunks,
            .s = s,
            .fills = fills,
            .last = chunks - (fills - 1) * s,
            .stages = stages,
            .stage_bytes = stage_bytes,
            .sfa = sfa,
            .b = b,
            .sfb = sfb,
            .empty = 8 * stages,
            .epi = epi,
            .smem_bytes = epi + epi_bytes,
            .grid = @max(1, @min(cfg.groups * m_tiles, cfg.persistent_ctas)),
        };
    }

    /// Bytes of a stage's rows of A and of B.
    fn rowBytes(self: Plan) i64 {
        return self.s * 32;
    }
};

/// `schedule` is the routing schedule `[group experts | group sizes | active
/// group count]` (the route experts for direct routing); `alpha` the
/// per-expert FP32 dequantization scale of the GEMM output; `route_inverse`
/// maps each physical routed row to its token/top-k route; `routing_weights`
/// are the `[routes]` FP32 factors of the rows, read when `cfg.scale_rows`.
const inputs = [_][:0]const u8{ "weight", "schedule", "input_quant", "weight_scale", "input_scale", "alpha", "route_inverse", "routing_weights" };

/// `act_scale` is the per-expert global scale of the down GEMM's NVFP4 input.
const UpQuantized = cute.Program(Config, .{
    .name = "zml_nvfp4_sm120_up_act",
    .inputs = &(inputs ++ [_][:0]const u8{"act_scale"}),
    .outputs = &.{ "q", "s" },
    .run = buildProgram,
});

const DownRows = cute.Program(Config, .{
    .name = "zml_nvfp4_sm120_down_rows",
    .inputs = &inputs,
    .outputs = &.{"output"},
    .run = buildProgram,
});

pub const Inputs = struct {
    /// `[experts, m, k / 2]` packed FP4.
    weight: zml.Tensor,
    schedule: zml.Tensor,
    /// `[groups * n, k / 2]` packed FP4.
    input_quant: zml.Tensor,
    /// `[experts, m, k / 16]` E4M3 bytes in the 128x4 layout.
    weight_scale: zml.Tensor,
    /// `[groups, k / 16 * 128]` E4M3 bytes in the 128x4 layout.
    input_scale: zml.Tensor,
    /// `[experts]` FP32.
    alpha: zml.Tensor,
};

/// Up projection with the activation + NVFP4 epilogue: the routed packed FP4
/// rows `[groups * n, m / 4]` and their 128x4 E4M3 scales
/// `[groups, m / 32 * 128]`, ready for the down GEMM. `routing_weights` is
/// `[routes]` FP32 and `act_scale` `[experts]` FP32.
pub fn upQuantized(cfg: Config, a: Inputs, route_inverse: zml.Tensor, routing_weights: zml.Tensor, act_scale: zml.Tensor) struct { q: zml.Tensor, s: zml.Tensor } {
    stdx.debug.assert(cfg.activation != null, "cute SM120 NVFP4 up GEMM fuses an activation, got none", .{});
    validate(cfg, .{ .projection = "up" });
    const activations = @divExact(cfg.m, 2);
    const result = UpQuantized.call(.{
        .weight = a.weight,
        .schedule = a.schedule,
        .input_quant = a.input_quant,
        .weight_scale = a.weight_scale,
        .input_scale = a.input_scale,
        .alpha = a.alpha,
        .route_inverse = route_inverse,
        .routing_weights = routing_weights,
        .act_scale = act_scale,
    }, .{
        .q = .init(.{ cfg.routedRows(), @divExact(activations, 2) }, .u8),
        .s = .init(.{ cfg.groups, @divExact(activations, 16) * 128 }, .u8),
    }, .{ .cfg = cfg });
    return .{ .q = result.q, .s = result.s };
}

/// Down projection storing BF16 `[routes, m]` in token/top-k order, each row
/// scaled by its `[routes]` FP32 entry of `routing_weights` when `cfg.scale_rows`.
pub fn downRows(cfg: Config, a: Inputs, route_inverse: zml.Tensor, routing_weights: zml.Tensor) zml.Tensor {
    stdx.debug.assert(cfg.activation == null, "cute SM120 NVFP4 down GEMM stores rows without an activation, got {?}", .{cfg.activation});
    validate(cfg, .{ .projection = "down" });
    return DownRows.call(.{
        .weight = a.weight,
        .schedule = a.schedule,
        .input_quant = a.input_quant,
        .weight_scale = a.weight_scale,
        .input_scale = a.input_scale,
        .alpha = a.alpha,
        .route_inverse = route_inverse,
        .routing_weights = routing_weights,
    }, .{ .output = .init(.{ @max(cfg.routes, 1), cfg.m }, .bf16) }, .{ .cfg = cfg }).output;
}

fn deviceName(epilogue: Epilogue) [:0]const u8 {
    return switch (epilogue) {
        .quantized => "nvfp4_sm120_persistent_grouped_gemm_up_act",
        .rows => "nvfp4_sm120_persistent_grouped_gemm_down_rows",
    };
}

/// The epilogue follows from the activation: a GEMM that fuses one quantizes its
/// output for the down GEMM (`upQuantized`), the others store BF16 rows.
fn buildProgram(b: *B, cfg: Config) cute.FinishError!void {
    return switch (cfg.n) {
        inline 8, 16, 32, 64, 128 => |n| if (cfg.activation != null)
            buildTiledProgram(b, cfg, n, .quantized)
        else
            buildTiledProgram(b, cfg, n, .rows),
        else => std.debug.panic("unsupported NVFP4 tile N {d}", .{cfg.n}),
    };
}

fn buildTiledProgram(b: *B, cfg: Config, comptime n: usize, comptime epilogue: Epilogue) cute.FinishError!void {
    @setEvalBranchQuota(20_000);
    const plan: Plan = .of(cfg, epilogue);
    const kernel_name = deviceName(epilogue);
    const public_name = b.name;

    b.beginFunction(kernel_name, .cuda_kernel);
    const map_type = b.tensorMapType();
    const d = try b.declareArgs(.{
        .map_a = .{ .mlir_type = .{ .type_ = map_type, .cuda_grid_constant = true } },
        .map_b = .{ .mlir_type = .{ .type_ = map_type, .cuda_grid_constant = true } },
        .weight_scale = .{ .ptr = cute.DType.i8 },
        .input_scale = .{ .ptr = cute.DType.i8 },
        .schedule = .{ .ptr = cute.DType.i32 },
        .alpha = .{ .ptr = cute.DType.f32 },
        .route_inverse = .{ .ptr = cute.DType.i32 },
        .routing_weights = .{ .ptr = cute.DType.f32 },
        // Up projection only: the `[experts]` scales of the activations.
        .act_scale = .{ .ptr = cute.DType.f32 },
        // The packed rows or the BF16 route rows.
        .out = .{ .ptr = cute.DType.i8 },
        // Up projection only: the scales of `out`.
        .out_scale = .{ .ptr = cute.DType.i8 },
    });
    common.allowMaxSharedMemory(b);
    buildDevice(b, cfg, plan, n, epilogue, .{
        .map_a = b.tensorMapAddress(d.map_a),
        .map_b = b.tensorMapAddress(d.map_b),
        .weight_scale = b.ptrToInt(d.weight_scale, .i64),
        .input_scale = b.ptrToInt(d.input_scale, .i64),
        .schedule = b.ptrToInt(d.schedule, .i64),
        .alpha = b.ptrToInt(d.alpha, .i64),
        .route_inverse = b.ptrToInt(d.route_inverse, .i64),
        .routing_weights = b.ptrToInt(d.routing_weights, .i64),
        .act_scale = b.ptrToInt(d.act_scale, .i64),
        .out = b.ptrToInt(d.out, .i64),
        .out_scale = b.ptrToInt(d.out_scale, .i64),
    });
    b.endFunction(.{ threads, 1, 1 });

    b.beginFunction(public_name, .host);
    const byte: cute.DType = .i8;
    const host = switch (epilogue) {
        .quantized => try b.declareArgs(.{
            .weight = .{ .ptr = byte },
            .schedule = .{ .ptr = cute.DType.i32 },
            .input_quant = .{ .ptr = byte },
            .weight_scale = .{ .ptr = byte },
            .input_scale = .{ .ptr = byte },
            .alpha = .{ .ptr = cute.DType.f32 },
            .route_inverse = .{ .ptr = cute.DType.i32 },
            .routing_weights = .{ .ptr = cute.DType.f32 },
            .act_scale = .{ .ptr = cute.DType.f32 },
            .out = .{ .ptr = byte },
            .out_scale = .{ .ptr = byte },
        }),
        .rows => try b.declareArgs(.{
            .weight = .{ .ptr = byte },
            .schedule = .{ .ptr = cute.DType.i32 },
            .input_quant = .{ .ptr = byte },
            .weight_scale = .{ .ptr = byte },
            .input_scale = .{ .ptr = byte },
            .alpha = .{ .ptr = cute.DType.f32 },
            .route_inverse = .{ .ptr = cute.DType.i32 },
            .routing_weights = .{ .ptr = cute.DType.f32 },
            .out = .{ .ptr = cute.DType.bf16 },
        }),
    };
    // The weights and the routed activations as byte matrices `[rows][k / 2]`;
    // a box is the rows of one tile by one stage along K. Columns past K read
    // as zero.
    const row_bytes: u64 = @intCast(@divExact(cfg.k, 2));
    const box_bytes: u32 = @intCast(plan.rowBytes());
    const map_a = b.encodeTensorMap(.{
        .data_type = .uint8,
        .rank = 2,
        .global_dims = .{ row_bytes, @intCast(cfg.experts * cfg.m), 1, 1, 1 },
        .global_strides = .{ row_bytes, 0, 0, 0 },
        .box_dims = .{ box_bytes, 128, 1, 1, 1 },
        // Spans a row of the box.
        .swizzle = switch (plan.s) {
            1 => .@"32b",
            2 => .@"64b",
            4 => .@"128b",
            else => unreachable,
        },
    }, b.ptrToInt(host.weight, .i64));
    const map_b = b.encodeTensorMap(.{
        .data_type = .uint8,
        .rank = 2,
        .global_dims = .{ row_bytes, @intCast(cfg.routedRows()), 1, 1, 1 },
        .global_strides = .{ row_bytes, 0, 0, 0 },
        .box_dims = .{ box_bytes, @intCast(cfg.n), 1, 1, 1 },
        // Spans a row of the box.
        .swizzle = switch (plan.s) {
            1 => .@"32b",
            2 => .@"64b",
            4 => .@"128b",
            else => unreachable,
        },
    }, b.ptrToInt(host.input_quant, .i64));
    switch (epilogue) {
        .quantized => common.launchPersistent(b, kernel_name, plan.grid, .{
            map_a.map,            map_b.map,      host.weight_scale, host.input_scale, host.schedule, host.alpha, host.route_inverse,
            host.routing_weights, host.act_scale, host.out,          host.out_scale,
        }),
        // The down projection has no activation scales nor output scales.
        .rows => common.launchPersistent(b, kernel_name, plan.grid, .{
            map_a.map,            map_b.map,            host.weight_scale,                         host.input_scale, host.schedule, host.alpha, host.route_inverse,
            host.routing_weights, host.routing_weights, b.recastPointer(host.out, .i8, .gmem, 16), host.input_scale,
        }),
    }
    b.endFunction(null);
}

/// Global addresses (i64) of the kernel operands.
const Operands = struct {
    map_a: V,
    map_b: V,
    weight_scale: V,
    input_scale: V,
    schedule: V,
    alpha: V,
    route_inverse: V,
    routing_weights: V,
    act_scale: V,
    out: V,
    out_scale: V,

    fn routing(self: Operands) common.Routing {
        return .{ .route_inverse = self.route_inverse, .routing_weights = self.routing_weights };
    }
};

fn buildDevice(b: *B, cfg: Config, plan: Plan, comptime n: usize, comptime epilogue: Epilogue, a: Operands) void {
    const ng = n / 8;
    const tid = b.threadIdx().x;
    const warp = tid.div(32);
    const lane = tid.rem(32);
    const base = b.ptrToInt(b.allocSmem(.i8, plan.smem_bytes, 1024), .i32);
    const stage0 = base.add(stage_base);
    const zero = b.constant(.i32, 0);

    var init = b.openIf(tid.eq(0));
    for (0..@intCast(plan.stages)) |i| {
        b.mbarrierInit(base.add(8 * i), 1);
        b.mbarrierInit(base.add(plan.empty + 8 * @as(i64, @intCast(i))), consumer_warps);
    }
    b.fenceMbarrierInit();
    init.close();
    b.syncThreads();
    // The routing and the previous kernel write what this grid reads.
    b.waitForDependency();

    const total = if (cfg.direct) b.constant(.i32, cfg.groups * plan.m_tiles) else loadGlobal(b, a.schedule, b.constant(.i32, 2 * cfg.groups)).mul(plan.m_tiles);
    const first = b.blockIdx().x;

    // Producer: one thread streams the stages of every tile this CTA owns.
    var producer = b.openIf(tid.eq(consumer_threads));
    {
        var tiles = b.openWhile(.{ first, zero, b.constant(.i32, 1) }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan.m_tiles, a.schedule, work);
        var active = b.openIfElse(tile.size.gt(0), .{ .i32, .i32 });
        {
            const weight_row = tile.expert.mul(cfg.m).add(tile.m.mul(128));
            const scale_tile = tile.expert.mul(plan.m_tiles).add(tile.m).to(.i64).mul(plan.chunks);
            var fills = b.openFor(0, plan.fills, 1, .{ tiles.after_carried[1], tiles.after_carried[2] });
            {
                const index, const phase = fills.carried;
                const chunks = b.select(fills.iv.eq(plan.fills - 1), b.constant(.i32, plan.last), b.constant(.i32, plan.s));
                const chunk = fills.iv.mul(plan.s);
                const stage = stage0.add(index.mul(plan.stage_bytes));
                const full = base.add(index.mul(8));
                wait(b, base.add(plan.empty).add(index.mul(8)), phase);
                // The tensor-map boxes are whole stages.
                b.mbarrierArriveExpectTx(full, chunks.mul(1024).add(plan.s * (4096 + cfg.n * 32)));
                b.cpAsyncBulkTensorSharedCtaGlobal(.{ .dst = stage, .tma_descriptor = a.map_a, .coordinates = &.{ chunk.mul(32), weight_row }, .mbar = full });
                b.cpAsyncBulkTensorSharedCtaGlobal(.{ .dst = stage.add(plan.b), .tma_descriptor = a.map_b, .coordinates = &.{ chunk.mul(32), tile.group.mul(cfg.n) }, .mbar = full });
                common.bulkCopy(b, stage.add(plan.sfa), a.weight_scale.add(scale_tile.add(chunk).mul(512)), chunks.mul(512), full);
                common.bulkCopy(b, stage.add(plan.sfb), a.input_scale.add(tile.group.to(.i64).mul(plan.chunks).add(chunk).mul(512)), chunks.mul(512), full);
                fills.yield(common.advance(b, plan.stages, index, phase));
            }
            active.yieldThen(fills.results);
        }
        active.yieldElse(.{ tiles.after_carried[1], tiles.after_carried[2] });
        tiles.yieldAfter(.{ work.add(plan.grid), active.results[0], active.results[1] });
    }
    producer.close();

    // Consumers: lane `4 g + t` holds rows `g` and `g + 8` of its warp's 16
    // and columns `2 t`, `2 t + 1` of each group of 8.
    var consumer = b.openIf(warp.lt(consumer_warps));
    {
        const g = lane.div(4);
        const t = lane.rem(4);
        const row = warp.mul(16).add(g);
        const lanes: Lanes = .of(warp, lane, plan.rowBytes(), plan.rowBytes());

        var tiles = b.openWhile(.{ first, zero, zero }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan.m_tiles, a.schedule, work);
        var active = b.openIfElse(tile.size.gt(0), .{ .i32, .i32 });
        {
            const groups_of_8 = tile.size.add(7).div(8);
            var state: [2 + 4 * ng]V = @splat(b.constant(.f32, 0));
            state[0] = tiles.after_carried[1];
            state[1] = tiles.after_carried[2];
            var fills = b.openFor(0, plan.fills, 1, state);
            {
                const index = fills.carried[0];
                const phase = fills.carried[1];
                const chunks = b.select(fills.iv.eq(plan.fills - 1), b.constant(.i32, plan.last), b.constant(.i32, plan.s));
                const stage = stage0.add(index.mul(plan.stage_bytes));
                wait(b, base.add(index.mul(8)), phase);
                // Full tiles, all of them once the groups hold more rows than
                // the tile, run every MMA unguarded: the guards of partial
                // tiles keep the compiler from issuing the shared-memory loads
                // of the next MMAs ahead of the current one.
                var full = b.openIfElse(groups_of_8.eq(ng), @as([4 * ng]cute.DType, @splat(.f32)));
                full.yieldThen(stageMmas(b, plan, ng, stage, chunks, lanes, null, fills.carried[2..].*));
                full.yieldElse(stageMmas(b, plan, ng, stage, chunks, lanes, groups_of_8, fills.carried[2..].*));
                var releases = b.openIf(lane.eq(0));
                _ = b.mbarrierArrive(base.add(plan.empty).add(index.mul(8)), .{});
                releases.close();
                const next = common.advance(b, plan.stages, index, phase);
                var after: [2 + 4 * ng]V = undefined;
                after[0] = next[0];
                after[1] = next[1];
                after[2..].* = full.results;
                fills.yield(after);
            }
            const acc: [4 * ng]V = fills.results[2..].*;
            const alpha = loadGlobal(b, a.alpha, tile.expert).bitCast(.f32);
            const epi = base.add(plan.epi);
            switch (epilogue) {
                .rows => common.storeRows(b, cfg, n, a.out, a.routing(), tile, epi, groups_of_8, acc, alpha, row, t, tid),
                .quantized => storeActivations(b, cfg, plan, n, a, tile, epi, groups_of_8, acc, alpha, row, g, t, tid),
            }
            active.yieldThen(.{ fills.results[0], fills.results[1] });
        }
        active.yieldElse(.{ tiles.after_carried[1], tiles.after_carried[2] });
        tiles.yieldAfter(.{ work.add(plan.grid), active.results[0], active.results[1] });
    }
    consumer.close();
    // The rows this CTA owns are complete: release the next kernel.
    b.launchDependents();
}

/// The MMAs of the `chunks` chunks of one stage. `live` is the number of
/// column groups of 8 holding routed rows, or null when all of them do.
/// Stages that all hold `s` chunks are unrolled.
fn stageMmas(b: *B, plan: Plan, comptime ng: usize, stage: V, chunks: V, lanes: Lanes, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    if (plan.last == plan.s) {
        var result = acc;
        for (0..@intCast(plan.s)) |chunk| result = chunkMmas(b, plan, ng, stage, b.constant(.i32, @as(i32, @intCast(chunk))), lanes, live, result);
        return result;
    }
    var k = b.openFor(0, chunks, 1, acc);
    k.yield(chunkMmas(b, plan, ng, stage, k.iv, lanes, live, k.carried));
    return k.results;
}

/// `acc += A x B` over chunk `chunk` of a stage.
fn chunkMmas(b: *B, plan: Plan, comptime ng: usize, stage: V, chunk: V, lanes: Lanes, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    const wa = common.ldmatrix(4, b, stage.add(lanes.a).add(chunk.mul(32).add(lanes.a_unit).bitXor(lanes.a_swizzle)));
    const sfa = loadShared(b, stage.add(plan.sfa).add(chunk.mul(512)).add(lanes.sfa));
    const sfb = common.loadColumnScales(b, ng, stage.add(plan.sfb).add(chunk.mul(512)), lanes);
    const columns = stage.add(plan.b).add(lanes.b).add(chunk.mul(32).add(lanes.b_unit).bitXor(lanes.b_swizzle));
    return common.columnGroupMmas(b, mma_ptx, ng, wa, columns, plan.rowBytes(), sfa, sfb, b.constant(.i16, 0), live, acc);
}

/// Up epilogue: the activated tile as BF16 `[n][64]` in shared memory, then
/// one thread per 16-value block quantizes it into the down GEMM's operands.
fn storeActivations(b: *B, cfg: Config, plan: Plan, comptime n: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, alpha: V, row: V, g: V, t: V, tid: V) void {
    // Gate rows are even: their lanes take the up values from four lanes up.
    const gate_lane = g.rem(2).eq(0);
    const activation = row.div(2);
    const weights: ?common.RouteWeights(n) = if (cfg.scale_rows) common.routeWeights(b, cfg, n, a.routing(), tile, tid.rem(32)) else null;
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            const weight = if (weights) |w| common.columnWeight(b, n, w, t, j, h) else null;
            inline for (0..2) |half| {
                // The reference rounds the projection to BF16.
                const projection = acc[4 * j + 2 * half + h].mul(alpha).to(.bf16).to(.f32);
                var result = common.activate(b, cfg.activation.?, projection, b.shuffleXor(projection, 4));
                if (weight) |w| result = result.mul(w);
                // The NVFP4 quantizer reads BF16 activations.
                var stores = b.openIf(gate_lane);
                const column = t.mul(2).add(8 * j + h);
                b.storeHalf(epi.add(column.mul(64).add(activation).add(4 * half).mul(2)), .shared, b.f32ToBf16Bits(result));
                stores.close();
            }
        }
        live.close();
    }
    b.barrierCtaSyncAligned(1, consumer_threads);
    const global = loadGlobal(b, a.act_scale, tile.expert).bitCast(.f32);
    inline for (0..(n * 4 + consumer_threads - 1) / consumer_threads) |pass| {
        const slot = tid.add(pass * consumer_threads);
        const column = slot.div(4);
        const block = slot.rem(4);
        var live = b.openIf(column.lt(tile.size));
        const source = epi.add(column.mul(64).add(block.mul(16)).mul(2));
        var values: [16]V = undefined;
        inline for (0..2) |i| {
            const pairs = b.loadWords(4, source.add(16 * i), .shared, .{});
            inline for (0..4) |w| {
                values[8 * i + 2 * w] = pairs[w].shl(16).bitCast(.f32);
                values[8 * i + 2 * w + 1] = pairs[w].bitAnd(@as(i32, @bitCast(@as(u32, 0xffff0000)))).bitCast(.f32);
            }
        }
        var maximum = values[0].abs();
        for (values[1..]) |value| maximum = maximum.maximum(value.abs());
        const scale = nvfp4.blockScale(b, maximum, global);
        for (&values) |*value| value.* = value.*.mul(scale.multiplier);
        // Block `block` of chunk `tile.m` of the down GEMM's K, in the column's routed row.
        const address = a.out.add(tile.group.mul(cfg.n).add(column).to(.i64).mul(@divExact(cfg.m, 4))).add(tile.m.mul(32).add(block.mul(8)));
        b.storeWords(2, address, .global, .{ b.packFp4x8(values[0..8].*), b.packFp4x8(values[8..16].*) });
        const scale_address = a.out_scale
            .add(tile.group.mul(plan.m_tiles).add(tile.m).to(.i64).mul(512))
            .add(column.rem(32).mul(16).add(column.div(32).mul(4)).add(block));
        b.inlinePtx("st.global.u8 [$0], $1;", &.{}, &.{ scale_address, scale.bits }, .{ .side_effects = true });
        live.close();
    }
    // The next tile overwrites the copy.
    b.barrierCtaSyncAligned(1, consumer_threads);
}

test "SM120 NVFP4 GEMM programs emit for every tile width" {
    inline for (tile_widths) |n| {
        inline for (.{ .{ UpQuantized, Epilogue.quantized, 1408, 2816 }, .{ DownRows, Epilogue.rows, 2816, 704 } }) |program| {
            const cfg: Config = .{
                .experts = 128,
                .m = program[2],
                .n = n,
                .k = program[3],
                .groups = if (n == 8) 8 else 191,
                .persistent_ctas = 170,
                .routes = if (n == 8) 8 else 512,
                .direct = n == 8,
                .activation = if (program[1] == .quantized) .geglu_tanh else null,
                .scale_rows = true,
            };
            const ir = try program[0].emit(std.testing.allocator, cfg);
            defer std.testing.allocator.free(ir);
            try std.testing.expect(std.mem.indexOf(u8, ir, deviceName(program[1])) != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "cuda.launch_ex") != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "kind::mxf4nvf4") != null);
        }
    }
}

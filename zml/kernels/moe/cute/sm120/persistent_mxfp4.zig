//! SM120 MXFP8 x MXFP4 grouped GEMM, hand-scheduled.
//!
//! The warp-MMA counterpart of `sm10x/persistent_mxfp4.zig`, with the same
//! operands, and the layout of `persistent_nvfp4.zig`: SM120 has no tensor
//! memory, so the product is `mma.sync ... kind::mxf8f6f4 ... m16n8k32` with
//! accumulators in registers.
//!
//! One persistent CTA computes 128xN output tiles: 128 weight rows of one
//! expert (the MMA's M operand) against the N routed rows of one expert
//! group. Warp 8 streams K through a ring of 128-wide chunks, one 128x4 scale
//! atom each: the packed FP4 weights and the FP8 activations through swizzled
//! 2D tensor maps over their row-major bytes, the scale atoms as plain bulk
//! copies. Warps 0-7 each own 16 weight rows and N / 8 column groups, then
//! run one of the two epilogues through a shared-memory copy of the tile.
//!
//! The MMA takes FP4 values in 8-bit containers: the consumers widen each
//! weight fragment to E4M3, exactly, once per K step and use it for all their
//! column groups. One `ldmatrix` word holds eight consecutive FP4 values, which
//! the MMA's A fragment spreads over two registers; the activations are stored
//! with their K order permuted to match (`mxfp8.WordOrder.sm120_mma`), which
//! leaves the products unchanged as each K step shares one scale.
//! The machinery shared with `persistent_nvfp4.zig` is in `common.zig`.
const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const V = cute.Value;
const stdx = @import("stdx");

const mxfp8 = @import("../common/mxfp8.zig");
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

/// Values along K of one 128x4 scale atom, the unit of the ring.
pub const k_chunk = 128;
/// The GEMM K must be a multiple of this many values: whole scale atoms.
pub const k_alignment = k_chunk;
/// Bytes of a chunk of one weight row (FP4).
const a_chunk_bytes = k_chunk / 2;
/// Bytes of a chunk of one activation row (FP8).
const b_chunk_bytes = k_chunk;

/// Checks the M and K of a GEMM.
pub fn validate(cfg: Config, comptime dims: Dims) void {
    common.validate("MXFP4", k_alignment, cfg, dims);
}

const mma_ptx = "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 " ++
    "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, {$14}, {$16, $17}, {$15}, {$16, $17};";

/// What the consumer warps do with each finished 128xN accumulator tile;
/// `buildProgram` picks it from `Config.activation`.
const Epilogue = enum {
    /// Up projection: squared ReLU on plain rows or a gated activation on rows interleaved by
    /// 8 (optionally clamped or soft-capped), the routing weight when it
    /// precedes the down projection, then MXFP8 quantization (E8M0 scale per
    /// 32 activations) into the down GEMM's input and 128x4 scale layouts.
    /// Like the reference, it rounds the projections and the activations to BF16.
    quantized,
    /// Down projection: the routing weight when this projection applies it,
    /// then BF16 rows stored in route order `[routes, m]`, skipping padding rows.
    rows,
};

/// Shared-memory plan: the full and empty barriers of every stage, the ring
/// of stages of `per_stage` chunks (A `[128][64 per_stage]`, B
/// `[per_stage][n][128]`, SFA and SFB `[per_stage][512]`), then the
/// epilogue's copy of the tile.
///
/// A and B are tensor-map boxes of whole rows of a chunk. The consumers read
/// their MMA fragments with `ldmatrix`, eight rows of one 16-byte unit per
/// matrix: the tensor maps swizzle the units by the row (`common.unitSwizzle`),
/// which puts those eight rows in distinct banks.
const Plan = struct {
    m_tiles: i64,
    chunks: i64,
    /// Chunks per stage: two read the weight rows in 128-byte runs, which
    /// streams them faster, when at least two such stages fit.
    per_stage: i64,
    /// Bytes of a stage's weight row.
    a_row: i64,
    /// Offset in a stage of each chunk's `[n][128]` activations.
    b_chunk: i64,
    stages: i64,
    stage_bytes: i64,
    b: i64,
    sfa: i64,
    sfb: i64,
    empty: i64,
    epi: i64,
    smem_bytes: i64,
    grid: i64,

    fn of(cfg: Config, epilogue: Epilogue) Plan {
        const chunks = @divExact(cfg.k, k_chunk);
        // Gated activations combine two rows. ReLU² and down keep all 128.
        const epi_bytes = cfg.n * @as(i64, if (epilogue == .quantized) @divExact(256, cfg.activation.?.widthDivisor()) else 256);
        const per_stage: i64 = if (@rem(chunks, 2) == 0 and stagesOf(cfg.n, epi_bytes, 2) >= 2) 2 else 1;
        const a_row = per_stage * a_chunk_bytes;
        const b = 128 * a_row;
        const sfa = b + per_stage * cfg.n * b_chunk_bytes;
        const sfb = sfa + per_stage * 512;
        const stage_bytes = stageBytes(cfg.n, per_stage);
        const stages = stagesOf(cfg.n, epi_bytes, per_stage);
        std.debug.assert(stages >= 2);
        const epi = stage_base + stages * stage_bytes;
        const m_tiles = @divExact(cfg.m, 128);
        return .{
            .m_tiles = m_tiles,
            .chunks = chunks,
            .per_stage = per_stage,
            .a_row = a_row,
            .b_chunk = cfg.n * b_chunk_bytes,
            .stages = stages,
            .stage_bytes = stage_bytes,
            .b = b,
            .sfa = sfa,
            .sfb = sfb,
            .empty = 8 * stages,
            .epi = epi,
            .smem_bytes = epi + epi_bytes,
            .grid = @max(1, @min(cfg.groups * m_tiles, cfg.persistent_ctas)),
        };
    }

    /// Each stage starts at a whole swizzle pattern.
    fn stageBytes(n: i64, per_stage: i64) i64 {
        return std.mem.alignForward(i64, per_stage * (128 * a_chunk_bytes + n * b_chunk_bytes + 1024), 1024);
    }

    fn stagesOf(n: i64, epi_bytes: i64, per_stage: i64) i64 {
        return @min(@divTrunc(smem_capacity - stage_base - epi_bytes, stageBytes(n, per_stage)), 8);
    }
};

/// `schedule` is the routing schedule `[group experts | group sizes | active
/// group count]` (the route experts for direct routing); `route_inverse`
/// maps each physical routed row to its token/top-k route; `routing_weights`
/// are the `[routes]` FP32 factors of the rows, read when `cfg.scale_rows`.
const inputs = [_][:0]const u8{ "weight", "schedule", "input_quant", "weight_scale", "input_scale", "route_inverse", "routing_weights" };

const UpQuantized = cute.Program(Config, .{
    .name = "zml_mxfp4_sm120_up_act",
    .inputs = &inputs,
    .outputs = &.{ "q", "s" },
    .run = buildProgram,
});

const DownRows = cute.Program(Config, .{
    .name = "zml_mxfp4_sm120_down_rows",
    .inputs = &inputs,
    .outputs = &.{"output"},
    .run = buildProgram,
});

pub const Inputs = struct {
    /// `[experts, m, k / 2]` packed FP4.
    weight: zml.Tensor,
    schedule: zml.Tensor,
    /// `[groups * n, k]` E4M3, in the K order of `mxfp8.WordOrder.sm120_mma`.
    input_quant: zml.Tensor,
    /// `[experts, k / 128, m]` i32 words of four E8M0 scales: 128x4 atoms.
    weight_scale: zml.Tensor,
    /// `[groups, k / 32 * 128]` E8M0 bytes in the 128x4 layout.
    input_scale: zml.Tensor,
};

/// Up projection with the activation + MXFP8 epilogue: the routed E4M3 rows
/// and their 128x4 E8M0 scales, ready for the down GEMM. `routing_weights` is `[routes]` FP32.
pub fn upQuantized(cfg: Config, a: Inputs, route_inverse: zml.Tensor, routing_weights: zml.Tensor) struct { q: zml.Tensor, s: zml.Tensor } {
    stdx.debug.assert(cfg.activation != null, "cute SM120 MXFP4 up GEMM fuses an activation, got none", .{});
    validate(cfg, .{ .projection = "up" });
    const activations = @divExact(cfg.m, cfg.activation.?.widthDivisor());
    const result = UpQuantized.call(.{
        .weight = a.weight,
        .schedule = a.schedule,
        .input_quant = a.input_quant,
        .weight_scale = a.weight_scale,
        .input_scale = a.input_scale,
        .route_inverse = route_inverse,
        .routing_weights = routing_weights,
    }, .{
        .q = .init(.{ cfg.routedRows(), activations }, .f8e4m3fn),
        .s = .init(.{ cfg.groups, @divExact(activations, 32) * 128 }, .u8),
    }, .{ .cfg = cfg });
    return .{ .q = result.q, .s = result.s };
}

/// Down projection storing BF16 `[routes, m]` in token/top-k order, each row
/// scaled by its `[routes]` FP32 entry of `routing_weights` when `cfg.scale_rows`.
pub fn downRows(cfg: Config, a: Inputs, route_inverse: zml.Tensor, routing_weights: zml.Tensor) zml.Tensor {
    stdx.debug.assert(cfg.activation == null, "cute SM120 MXFP4 down GEMM stores rows without an activation, got {?}", .{cfg.activation});
    validate(cfg, .{ .projection = "down" });
    return DownRows.call(.{
        .weight = a.weight,
        .schedule = a.schedule,
        .input_quant = a.input_quant,
        .weight_scale = a.weight_scale,
        .input_scale = a.input_scale,
        .route_inverse = route_inverse,
        .routing_weights = routing_weights,
    }, .{ .output = .init(.{ @max(cfg.routes, 1), cfg.m }, .bf16) }, .{ .cfg = cfg }).output;
}

fn deviceName(epilogue: Epilogue) [:0]const u8 {
    return switch (epilogue) {
        .quantized => "mxfp4_sm120_persistent_grouped_gemm_up_act",
        .rows => "mxfp4_sm120_persistent_grouped_gemm_down_rows",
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
        else => std.debug.panic("unsupported MXFP4 tile N {d}", .{cfg.n}),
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
        .route_inverse = .{ .ptr = cute.DType.i32 },
        .routing_weights = .{ .ptr = cute.DType.f32 },
        // The quantized rows or the BF16 route rows.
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
        .route_inverse = b.ptrToInt(d.route_inverse, .i64),
        .routing_weights = b.ptrToInt(d.routing_weights, .i64),
        .out = b.ptrToInt(d.out, .i64),
        .out_scale = b.ptrToInt(d.out_scale, .i64),
    });
    b.endFunction(.{ threads, 1, 1 });

    b.beginFunction(public_name, .host);
    const byte: cute.DType = .i8;
    const activations: cute.DType = .f8e4m3fn;
    const host = switch (epilogue) {
        .quantized => try b.declareArgs(.{
            .weight = .{ .ptr = byte },
            .schedule = .{ .ptr = cute.DType.i32 },
            .input_quant = .{ .ptr = activations },
            .weight_scale = .{ .ptr = cute.DType.i32 },
            .input_scale = .{ .ptr = byte },
            .route_inverse = .{ .ptr = cute.DType.i32 },
            .routing_weights = .{ .ptr = cute.DType.f32 },
            .out = .{ .ptr = activations },
            .out_scale = .{ .ptr = byte },
        }),
        .rows => try b.declareArgs(.{
            .weight = .{ .ptr = byte },
            .schedule = .{ .ptr = cute.DType.i32 },
            .input_quant = .{ .ptr = activations },
            .weight_scale = .{ .ptr = cute.DType.i32 },
            .input_scale = .{ .ptr = byte },
            .route_inverse = .{ .ptr = cute.DType.i32 },
            .routing_weights = .{ .ptr = cute.DType.f32 },
            .out = .{ .ptr = cute.DType.bf16 },
        }),
    };
    // The weights `[rows][k / 2]` and the routed activations `[rows][k]` as
    // byte matrices; a box is the rows of one tile
    // by one chunk.
    const map_a = b.encodeTensorMap(.{
        .data_type = .uint8,
        .rank = 2,
        .global_dims = .{ @intCast(@divExact(cfg.k, 2)), @intCast(cfg.experts * cfg.m), 1, 1, 1 },
        .global_strides = .{ @intCast(@divExact(cfg.k, 2)), 0, 0, 0 },
        .box_dims = .{ @intCast(plan.a_row), 128, 1, 1, 1 },
        // Spans a row of the box.
        .swizzle = if (plan.a_row == 128) .@"128b" else .@"64b",
    }, b.ptrToInt(host.weight, .i64));
    const map_b = b.encodeTensorMap(.{
        .data_type = .uint8,
        .rank = 2,
        .global_dims = .{ @intCast(cfg.k), @intCast(cfg.routedRows()), 1, 1, 1 },
        .global_strides = .{ @intCast(cfg.k), 0, 0, 0 },
        .box_dims = .{ b_chunk_bytes, @intCast(cfg.n), 1, 1, 1 },
        .swizzle = .@"128b",
    }, b.ptrToInt(host.input_quant, .i64));
    const weight_scale = b.recastPointer(host.weight_scale, .i8, .gmem, 16);
    const out = b.recastPointer(host.out, .i8, .gmem, 16);
    // The down projection has no output scales.
    const out_scale = if (epilogue == .quantized) host.out_scale else host.input_scale;
    common.launchPersistent(b, kernel_name, plan.grid, .{
        map_a.map,          map_b.map,            weight_scale, host.input_scale, host.schedule,
        host.route_inverse, host.routing_weights, out,          out_scale,
    });
    b.endFunction(null);
}

/// Global addresses (i64) of the kernel operands.
const Operands = struct {
    map_a: V,
    map_b: V,
    weight_scale: V,
    input_scale: V,
    schedule: V,
    route_inverse: V,
    routing_weights: V,
    out: V,
    out_scale: V,

    fn routing(self: Operands) common.Routing {
        return .{ .route_inverse = self.route_inverse, .routing_weights = self.routing_weights };
    }
};

/// The eight FP4 values of a word, lowest nibble first, as E4M3: values 0-3
/// then 4-7, lowest byte first. FP4 is a subset of E4M3: `prmt` looks the
/// magnitudes up, then replicates each sign bit into its byte.
fn widenFp4x8(b: *B, word: V) [2]V {
    return b.inlinePtx(
        "{ .reg .b32 lut0, lut1, sel, mag, sgn, up;" ++
            " mov.b32 lut0, 0x3C383000; mov.b32 lut1, 0x4C484440; shl.b32 up, $2, 4;" ++
            " and.b32 sel, $2, 0x7777; prmt.b32 mag, lut0, lut1, sel;" ++
            " mov.b32 sel, 0x9D8C; prmt.b32 sgn, $2, up, sel; and.b32 sgn, sgn, 0x80808080; or.b32 $0, mag, sgn;" ++
            " shr.u32 sel, $2, 16; and.b32 sel, sel, 0x7777; prmt.b32 mag, lut0, lut1, sel;" ++
            " mov.b32 sel, 0xBFAE; prmt.b32 sgn, $2, up, sel; and.b32 sgn, sgn, 0x80808080; or.b32 $1, mag, sgn; }",
        &.{ .i32, .i32 },
        &.{word},
        .{ .side_effects = false },
    );
}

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

    // Producer: one thread streams the chunks of every tile this CTA owns.
    var producer = b.openIf(tid.eq(consumer_threads));
    {
        var tiles = b.openWhile(.{ first, zero, b.constant(.i32, 1) }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan.m_tiles, a.schedule, work);
        var active = b.openIfElse(tile.size.gt(0), .{ .i32, .i32 });
        {
            const weight_row = tile.expert.mul(cfg.m).add(tile.m.mul(128));
            var chunks = b.openFor(0, @divExact(plan.chunks, plan.per_stage), 1, .{ tiles.after_carried[1], tiles.after_carried[2] });
            {
                const index, const phase = chunks.carried;
                const first_chunk = chunks.iv.mul(plan.per_stage);
                const stage = stage0.add(index.mul(plan.stage_bytes));
                const full = base.add(index.mul(8));
                wait(b, base.add(plan.empty).add(index.mul(8)), phase);
                b.mbarrierArriveExpectTx(full, b.constant(.i32, @as(i32, @intCast(128 * plan.a_row + plan.per_stage * (cfg.n * b_chunk_bytes + 1024)))));
                b.cpAsyncBulkTensorSharedCtaGlobal(.{ .dst = stage, .tma_descriptor = a.map_a, .coordinates = &.{ first_chunk.mul(a_chunk_bytes), weight_row }, .mbar = full });
                for (0..@intCast(plan.per_stage)) |c| {
                    const chunk = first_chunk.add(@as(i32, @intCast(c)));
                    b.cpAsyncBulkTensorSharedCtaGlobal(.{ .dst = stage.add(plan.b + @as(i64, @intCast(c)) * plan.b_chunk), .tma_descriptor = a.map_b, .coordinates = &.{ chunk.mul(b_chunk_bytes), tile.group.mul(cfg.n) }, .mbar = full });
                    // Weight atoms are `[expert][chunk][m tile]`.
                    const weight_atom = tile.expert.mul(plan.chunks).add(chunk).mul(plan.m_tiles).add(tile.m);
                    common.bulkCopy(b, stage.add(plan.sfa + 512 * @as(i64, @intCast(c))), a.weight_scale.add(weight_atom.to(.i64).mul(512)), b.constant(.i32, 512), full);
                }
                // Activation atoms are `[group][chunk]`: the stage's are contiguous.
                common.bulkCopy(b, stage.add(plan.sfb), a.input_scale.add(tile.group.mul(plan.chunks).add(first_chunk).to(.i64).mul(512)), b.constant(.i32, @as(i32, @intCast(plan.per_stage * 512))), full);
                chunks.yield(common.advance(b, plan.stages, index, phase));
            }
            active.yieldThen(chunks.results);
        }
        active.yieldElse(.{ tiles.after_carried[1], tiles.after_carried[2] });
        tiles.yieldAfter(.{ work.add(plan.grid), active.results[0], active.results[1] });
    }
    producer.close();

    // Consumers: lane `4 g + t` holds rows `g` and `g + 8` of its warp's 16
    // and columns `2 t`, `2 t + 1` of each group of 8.
    var consumer = b.openIf(warp.lt(consumer_warps));
    {
        const t = lane.rem(4);
        const row = warp.mul(16).add(lane.div(4));
        const lanes: Lanes = .of(warp, lane, plan.a_row, b_chunk_bytes);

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
            var chunks = b.openFor(0, @divExact(plan.chunks, plan.per_stage), 1, state);
            {
                const index = chunks.carried[0];
                const phase = chunks.carried[1];
                const stage = stage0.add(index.mul(plan.stage_bytes));
                wait(b, base.add(index.mul(8)), phase);
                // Full tiles, all of them once the groups hold more rows than
                // the tile, run every MMA unguarded: the guards of partial
                // tiles keep the compiler from issuing the shared-memory loads
                // of the next MMAs ahead of the current one.
                var full = b.openIfElse(groups_of_8.eq(ng), @as([4 * ng]cute.DType, @splat(.f32)));
                full.yieldThen(stageMmas(b, plan, ng, stage, lanes, null, chunks.carried[2..].*));
                full.yieldElse(stageMmas(b, plan, ng, stage, lanes, groups_of_8, chunks.carried[2..].*));
                var releases = b.openIf(lane.eq(0));
                _ = b.mbarrierArrive(base.add(plan.empty).add(index.mul(8)), .{});
                releases.close();
                const next = common.advance(b, plan.stages, index, phase);
                var after: [2 + 4 * ng]V = undefined;
                after[0] = next[0];
                after[1] = next[1];
                after[2..].* = full.results;
                chunks.yield(after);
            }
            const acc: [4 * ng]V = chunks.results[2..].*;
            const epi = base.add(plan.epi);
            switch (epilogue) {
                .rows => common.storeRows(b, cfg, n, a.out, a.routing(), tile, epi, groups_of_8, acc, null, row, t, tid),
                .quantized => switch (cfg.activation.?.widthDivisor()) {
                    inline 1, 2 => |divisor| storeActivations(b, cfg, n, 128 / divisor, a, tile, epi, groups_of_8, acc, row, t, tid),
                    else => unreachable,
                },
            }
            active.yieldThen(.{ chunks.results[0], chunks.results[1] });
        }
        active.yieldElse(.{ tiles.after_carried[1], tiles.after_carried[2] });
        tiles.yieldAfter(.{ work.add(plan.grid), active.results[0], active.results[1] });
    }
    consumer.close();
    // The rows this CTA owns are complete: release the next kernel.
    b.launchDependents();
}

/// `acc += A x B` over the `per_stage` chunks of a stage. `live` is the number
/// of column groups of 8 holding routed rows, or null when all of them do.
fn stageMmas(b: *B, plan: Plan, comptime ng: usize, stage: V, lanes: Lanes, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    var result = acc;
    for (0..@intCast(plan.per_stage)) |c| result = chunkMmas(b, plan, ng, stage, @intCast(c), lanes, live, result);
    return result;
}

/// `acc += A x B` over chunk `c` of a stage: four K steps of 32, each with
/// byte `step` of the chunk's scale words.
fn chunkMmas(b: *B, plan: Plan, comptime ng: usize, stage: V, c: i64, lanes: Lanes, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    const sfa = loadShared(b, stage.add(plan.sfa + 512 * c).add(lanes.sfa));
    const sfb = common.loadColumnScales(b, ng, stage.add(plan.sfb + 512 * c), lanes);
    const activations = stage.add(plan.b + c * plan.b_chunk).add(lanes.b);
    var result = acc;
    inline for (0..2) |p| {
        // Rows `g` and `g + 8` of K steps `2 p` and `2 p + 1`: eight FP4 values each.
        const words = common.ldmatrix(4, b, stage.add(lanes.a).add(lanes.a_unit.add(a_chunk_bytes * c + 32 * p).bitXor(lanes.a_swizzle)));
        inline for (0..2) |half| {
            const step = 2 * p + half;
            const top = widenFp4x8(b, words[2 * half]);
            const bottom = widenFp4x8(b, words[2 * half + 1]);
            // The fragment's K slots `4 t + i` and `16 + 4 t + i` hold values `8 t + i` and `8 t + 4 + i`.
            const wa: [4]V = .{ top[0], bottom[0], top[1], bottom[1] };
            const columns = activations.add(lanes.b_unit.add(32 * step).bitXor(lanes.b_swizzle));
            result = common.columnGroupMmas(b, mma_ptx, ng, wa, columns, b_chunk_bytes, sfa, sfb, b.constant(.i16, @as(i16, @intCast(step))), live, result);
        }
    }
    return result;
}

/// Up epilogue: the activated tile as BF16 `[n][width]` in shared memory, then
/// eight threads per 32-value block quantize it into the down GEMM's operands.
/// Gate/up rows interleave by 8: a lane's rows `g` and `g + 8` are the gate and
/// the up projection of activation `8 warp + g`.
fn storeActivations(b: *B, cfg: Config, comptime n: usize, comptime width: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, row: V, t: V, tid: V) void {
    const weights: ?common.RouteWeights(n) = if (cfg.scale_rows) common.routeWeights(b, cfg, n, a.routing(), tile, tid.rem(32)) else null;
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            const column = t.mul(2).add(8 * j + h);
            // ReLU² keeps both eight-row halves independently. Gated
            // activations combine them into one half-width tile.
            inline for (0..width / 64) |half| {
                const x = acc[4 * j + 2 * half + h].to(.bf16).to(.f32);
                const activation = if (width == 128) row.add(8 * half) else row.div(16).mul(8).add(row.rem(8));
                var result = if (width == 128) relu2: {
                    const clamped = if (cfg.activation.?.relu2.clamp) |cap| common.softcap(b, x, cap) else x;
                    const positive = clamped.maximum(0.0);
                    break :relu2 positive.mul(positive);
                } else common.activate(b, cfg.activation.?, x, acc[4 * j + 2 + h].to(.bf16).to(.f32));
                if (weights) |w| result = result.mul(common.columnWeight(b, n, w, t, j, h));
                b.storeHalf(epi.add(column.mul(width).add(activation).mul(2)), .shared, b.f32ToBf16Bits(result));
            }
        }
        live.close();
    }
    b.barrierCtaSyncAligned(1, consumer_threads);
    // Down GEMM K chunks per routed row, and this tile's chunk and atom column.
    const outputs = @divExact(cfg.m, 128 / width);
    const down_chunks = @divExact(outputs, k_chunk);
    const chunk = if (width == 128) tile.m else tile.m.div(2);
    inline for (0..(n * (width / 8) + consumer_threads - 1) / consumer_threads) |pass| {
        // Thread `(width / 8) c + 4 k + q` holds values `8 q .. 8 q + 7` of block `k` of column `c`.
        const slot = tid.add(pass * consumer_threads);
        const column = slot.div(width / 8);
        const block = slot.div(4).rem(width / 32);
        const part = slot.rem(4);
        const source = epi.add(column.mul(width).add(block.mul(32)).add(part.mul(8)).mul(2));
        // Columns past the tile read the copy's start: they store nothing, but
        // take part in the block's shuffles.
        const pairs = b.loadWords(4, b.select(column.lt(n), source, epi), .shared, .{});
        var values: [8]V = undefined;
        inline for (0..4) |w| {
            values[2 * w] = pairs[w].shl(16).bitCast(.f32);
            values[2 * w + 1] = pairs[w].bitAnd(@as(i32, @bitCast(@as(u32, 0xffff0000)))).bitCast(.f32);
        }
        var maximum = values[0].abs();
        for (values[1..]) |value| maximum = maximum.maximum(value.abs());
        inline for (.{ 1, 2 }) |offset| maximum = maximum.maximum(b.shuffleXor(maximum, offset));
        const scale = mxfp8.blockScale(b, maximum);
        for (&values) |*value| value.* = value.*.mul(scale.inverse);
        var live = b.openIf(column.lt(tile.size));
        {
            // The 32 values of a block hold K words `2 part` and `2 part + 1`, stored at `part` and `4 + part`.
            const block_address = a.out.add(tile.group.mul(cfg.n).add(column).to(.i64).mul(outputs))
                .add(tile.m.mul(width).add(block.mul(32)).add(part.mul(4)));
            inline for (0..2) |w| {
                const q = values[4 * w ..][0..4];
                b.storeWords(1, block_address.add(16 * w), .global, .{b.packFp8x4(q[0], q[1], q[2], q[3])});
            }
            var leader = b.openIf(part.eq(0));
            const scale_address = a.out_scale
                .add(tile.group.mul(down_chunks).add(chunk).to(.i64).mul(512))
                .add(column.rem(32).mul(16).add(column.div(32).mul(4)).add(if (width == 128) block else tile.m.rem(2).mul(2).add(block)));
            b.inlinePtx("st.global.u8 [$0], $1;", &.{}, &.{ scale_address, scale.exponent }, .{ .side_effects = true });
            leader.close();
        }
        live.close();
    }
    // The next tile overwrites the copy.
    b.barrierCtaSyncAligned(1, consumer_threads);
}

test "SM120 MXFP4 GEMM programs emit for every tile width" {
    inline for (tile_widths) |n| {
        inline for (.{ .{ UpQuantized, Epilogue.quantized, 4608, 5120 }, .{ DownRows, Epilogue.rows, 5120, 2304 } }) |program| {
            const cfg: Config = .{
                .experts = 128,
                .m = program[2],
                .n = n,
                .k = program[3],
                .groups = if (n == 8) 8 else 191,
                .persistent_ctas = 188,
                .routes = if (n == 8) 8 else 512,
                .direct = n == 8,
                .activation = if (program[1] == .quantized) .{ .swiglu = .{ .limit = 7 } } else null,
                .scale_rows = true,
            };
            const ir = try program[0].emit(std.testing.allocator, cfg);
            defer std.testing.allocator.free(ir);
            try std.testing.expect(std.mem.indexOf(u8, ir, deviceName(program[1])) != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "cuda.launch_ex") != null);
            try std.testing.expect(std.mem.indexOf(u8, ir, "kind::mxf8f6f4") != null);
        }
    }
}

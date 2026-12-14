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
//! Warps
//! 0-7 each own 16 weight rows and N / 8 column groups, then run one of the
//! two epilogues through a shared-memory copy of the tile.
const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const V = cute.Value;
const Activation = @import("zml/kernels/moe/api").Activation;
const isDirect = @import("../common/moe.zig").isDirect;
const nvfp4 = @import("../common/nvfp4.zig");
const stdx = @import("stdx");

const consumer_warps = 8;
const consumer_threads = consumer_warps * 32;
const threads = consumer_threads + 32;
/// Largest dynamic shared-memory allocation of an SM120 CTA.
const smem_capacity = 101376;
/// Values along K of one MMA.
pub const k_chunk = 64;
/// The GEMM M must be a multiple of this many rows: whole M tiles.
pub const m_alignment = 128;
/// The GEMM K must be a multiple of this many values: whole K chunks, as the
/// last stage of a tile may hold fewer chunks than the others.
pub const k_alignment = k_chunk;
/// The stages follow the barriers, aligned for the 128-byte swizzle.
const stage_base = 1024;

/// What a GEMM's M and K stand for, in the messages of `validate`.
pub const Dims = struct {
    projection: []const u8,
    m: []const u8 = "M",
    k: []const u8 = "K",
};

/// Checks the M and K of a GEMM.
pub fn validate(cfg: Config, comptime dims: Dims) void {
    stdx.debug.assert(@rem(cfg.m, m_alignment) == 0, "cute SM120 NVFP4 " ++ dims.projection ++ " GEMM expects " ++ dims.m ++ " to be a multiple of {}, got {}", .{ m_alignment, cfg.m });
    stdx.debug.assert(@rem(cfg.k, k_alignment) == 0, "cute SM120 NVFP4 " ++ dims.projection ++ " GEMM expects " ++ dims.k ++ " to be a multiple of {}, got {}", .{ k_alignment, cfg.k });
}

/// GEMM tile N: the expected routes of one expert, so that each expert's
/// weight tiles are read once per group instead of once per few rows.
pub fn tileN(tokens: i64, experts: i64, topk: i64) i64 {
    if (isDirect(tokens)) return 8;
    const per_expert = std.math.divCeil(i64, tokens * topk, experts) catch unreachable;
    return @intCast(std.math.clamp(std.math.ceilPowerOfTwoAssert(u64, @intCast(per_expert)), 8, 128));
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

pub const Config = struct {
    experts: i64,
    /// GEMM output rows (2 x intermediate for gate/up, hidden for down).
    m: i64,
    /// Tile N: rows in one routed expert group.
    n: i64,
    /// Reduction dimension, a multiple of `k_chunk`.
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

/// Shared-memory plan: the full and empty barriers of every stage, the ring
/// of stages (A `[128][s * 32]`, SFA `[s][512]`, B `[n][s * 32]`, SFB
/// `[s][512]`), then the epilogue's copy of the tile.
///
/// A and B are tensor-map boxes of whole rows of a stage, `s * 32` bytes. The
/// consumers read their MMA fragments with `ldmatrix`, eight rows of one
/// 16-byte unit of a chunk per matrix: the tensor maps swizzle the units by
/// the row (`unitSwizzle`), which puts those eight rows in distinct banks.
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

    /// The XOR the swizzle applies to the byte offset of a 16-byte unit in
    /// row `r`: bits 7 and up of the row's offset, as many as the swizzle has
    /// units. Rows `g`, `g + 8` and `g + 8 j` share it.
    fn unitSwizzle(self: Plan, g: V) V {
        const row_bytes = self.s * 32;
        return g.mul(row_bytes).shrLogical(7).bitAnd(@as(i32, @intCast(@divExact(row_bytes, 16) - 1))).mul(16);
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

pub const tile_widths = [_]i64{ 8, 16, 32, 64, 128 };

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
    b.setFunctionAttribute(.named(b.ctx, "cu_attrs", .dict(b.ctx, &.{.named(b.ctx, "max_dynamic_shared_size_bytes", b.devMaxSharedMemoryOptin())})));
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
    const box_bytes: u32 = @intCast(plan.s * 32);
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
    const one = b.constant(.i32, 1);
    const config = b.makeLaunchConfig(.{
        .grid = .{ b.constant(.i32, @as(i32, @intCast(plan.grid))), one, one },
        .block = .{ b.constant(.i32, threads), one, one },
        .dynamic_smem = b.kernelSmemSize(kernel_name),
        .stream = b.cudaStream(),
        .cluster = .{ one, one, one },
        .use_pdl = true,
    });
    const launch = switch (epilogue) {
        .quantized => b.launchEx(kernel_name, config, .{
            map_a.map,            map_b.map,      host.weight_scale, host.input_scale, host.schedule, host.alpha, host.route_inverse,
            host.routing_weights, host.act_scale, host.out,          host.out_scale,
        }),
        // The down projection has no activation scales nor output scales.
        .rows => b.launchEx(kernel_name, config, .{
            map_a.map,            map_b.map,            host.weight_scale,                         host.input_scale, host.schedule, host.alpha, host.route_inverse,
            host.routing_weights, host.routing_weights, b.recastPointer(host.out, .i8, .gmem, 16), host.input_scale,
        }),
    };
    b.returnHostStatus(b.cudaResultStatus(launch));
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
};

fn loadGlobal(b: *B, base: V, index: V) V {
    return b.loadWords(1, base.add(index.to(.i64).mul(4)), .global, .{})[0];
}

fn loadShared(b: *B, address: V) V {
    return b.loadWords(1, address, .shared, .{})[0];
}

/// `acc += A (16x64, rows) x B (8x64, columns)` with one E4M3 scale per 16
/// values of each row and column.
fn mma(b: *B, a: [4]V, bq: [2]V, acc: [4]V, sfa: V, sfb: V) [4]V {
    const zero = b.constant(.i16, 0);
    return b.inlinePtx(mma_ptx, &.{ .f32, .f32, .f32, .f32 }, &.{ a[0], a[1], a[2], a[3], bq[0], bq[1], acc[0], acc[1], acc[2], acc[3], sfa, sfb, zero, zero }, .{ .side_effects = false });
}

/// Copies `bytes` (a multiple of 16) from global to shared memory, completing
/// as many bytes of `barrier`'s transaction. The `shared::cluster` form of the
/// NVVM intrinsic compiles to a CUDA syscall on SM120, for which the driver
/// reserves several GB of device memory at the first launch.
fn bulkCopy(b: *B, destination: V, source: V, bytes: V, barrier: V) void {
    b.inlinePtx("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];", &.{}, &.{ destination, source, bytes, barrier }, .{ .side_effects = true });
}

/// Spins until phase `phase` of `barrier` completes. A stage turns over in
/// well under a microsecond, less than the suspending wait of `mbarrierWait`
/// takes to resume.
fn wait(b: *B, barrier: V, phase: V) void {
    var pending = b.openWhile(.{}, .{});
    pending.yieldBefore(b.mbarrierTryWait(barrier, phase, .{}).eq(false), .{});
    pending.yieldAfter(.{});
}

/// One 128xN tile of the static persistent schedule.
const Tile = struct {
    group: V,
    /// 128-row tile of the expert's weight rows.
    m: V,
    expert: V,
    /// Live rows of the group; none skips the tile.
    size: V,

    fn at(b: *B, cfg: Config, plan: Plan, schedule: V, work: V) Tile {
        const group = work.div(plan.m_tiles);
        const expert = loadGlobal(b, schedule, group);
        return .{
            .group = group,
            .m = work.rem(plan.m_tiles),
            .expert = expert,
            // Direct routes of other expert-parallel ranks carry expert -1.
            .size = if (cfg.direct) b.select(expert.ge(0), b.constant(.i32, 1), b.constant(.i32, 0)) else loadGlobal(b, schedule, group.add(cfg.groups)),
        };
    }
};

/// The next stage of the ring and the barrier phase it is at.
fn advance(b: *B, plan: Plan, index: V, phase: V) [2]V {
    const next = index.add(1);
    const wraps = next.eq(plan.stages);
    return .{ b.select(wraps, b.constant(.i32, 0), next), b.select(wraps, phase.bitXor(1), phase) };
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

    // Producer: one thread streams the stages of every tile this CTA owns.
    var producer = b.openIf(tid.eq(consumer_threads));
    {
        var tiles = b.openWhile(.{ first, zero, b.constant(.i32, 1) }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan, a.schedule, work);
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
                bulkCopy(b, stage.add(plan.sfa), a.weight_scale.add(scale_tile.add(chunk).mul(512)), chunks.mul(512), full);
                bulkCopy(b, stage.add(plan.sfb), a.input_scale.add(tile.group.to(.i64).mul(plan.chunks).add(chunk).mul(512)), chunks.mul(512), full);
                fills.yield(advance(b, plan, index, phase));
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
        const row_bytes = plan.s * 32;
        const matrix = lane.div(8);
        const matrix_row = lane.rem(8);
        const lanes: Lanes = .{
            .a = warp.mul(16).add(matrix.rem(2).mul(8)).add(matrix_row).mul(row_bytes),
            .b = matrix.div(2).mul(8).add(matrix_row).mul(row_bytes),
            .a_unit = matrix.div(2).mul(16),
            .b_unit = matrix.rem(2).mul(16),
            .swizzle = plan.unitSwizzle(matrix_row),
            // Lanes with an even `t` carry the scales of row `g`, the others of row `g + 8`.
            .sfa = blk: {
                const scale_row = row.add(t.rem(2).mul(8));
                break :blk scale_row.rem(32).mul(16).add(scale_row.div(32).mul(4));
            },
            .g = g,
        };

        var tiles = b.openWhile(.{ first, zero, zero }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan, a.schedule, work);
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
                const next = advance(b, plan, index, phase);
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
                .rows => storeRows(b, cfg, n, a, tile, epi, groups_of_8, acc, alpha, row, t, tid),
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

/// The `ldmatrix` row a consumer lane addresses in each stage: lane `8 q + r`
/// gives row `r` of matrix `q`. The A fragment is four matrices, rows `g` and
/// `g + 8` of 16-byte units `2 chunk` and `2 chunk + 1`; a pair of B column
/// groups is four, the two units of rows `8 j + g`, then of rows `8 j + 8 + g`.
const Lanes = struct {
    /// Offsets of the lane's A and B rows.
    a: V,
    b: V,
    /// The lane's unit of a chunk, `0` or `16`, in A and in B.
    a_unit: V,
    b_unit: V,
    /// The swizzle of row `r`'s units, which rows `r + 8 i` share.
    swizzle: V,
    /// Offset of the lane's A scales in a 128x4 atom.
    sfa: V,
    g: V,
};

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
    const row_bytes = plan.s * 32;
    const wa = ldmatrix(4, b, stage.add(lanes.a).add(chunk.mul(32).add(lanes.a_unit).bitXor(lanes.swizzle)));
    const sfa = loadShared(b, stage.add(plan.sfa).add(chunk.mul(512)).add(lanes.sfa));
    const columns = stage.add(plan.b).add(lanes.b).add(chunk.mul(32).add(lanes.b_unit).bitXor(lanes.swizzle));
    // The scales of columns `8 j + g`, j = m, m + 4, m + 8, m + 12, are one 16-byte slot of the 128x4 atom.
    const column_scales = stage.add(plan.sfb).add(chunk.mul(512)).add(lanes.g.mul(16));
    var sfb: [@min(4, ng)][4]V = undefined;
    inline for (&sfb, 0..) |*slot, m| slot.* = b.loadWords(4, column_scales.add(m * 128), .shared, .{});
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
            out[0..4].* = mma(b, wa, wb[0..2].*, out[0..4].*, sfa, sfb[j % 4][j / 4]);
            const next = mma(b, wa, wb[2..4].*, out[4..8].*, sfa, sfb[(j + 1) % 4][(j + 1) / 4]);
            // The second group of a partial tile's last pair may hold no rows.
            for (out[4..8], next) |*o, n| o.* = if (live) |groups| b.select(groups.gt(j + 1), n, o.*) else n;
        } else {
            out[0..4].* = mma(b, wa, ldmatrix(2, b, at), out[0..4].*, sfa, sfb[j % 4][j / 4]);
        }
        if (guard) |*g| {
            g.yieldThen(out);
            g.yieldElse(result[4 * j ..][0..width].*);
            out = g.results;
        }
        result[4 * j ..][0..width].* = out;
    }
    return result;
}

/// `ldmatrix` of `n` 8x8 matrices of 16-bit values: lane `8 q + r` addresses
/// row `r` of matrix `q`, and lane `4 g + t` receives word `t` of row `g` of each.
fn ldmatrix(comptime n: usize, b: *B, address: V) [n]V {
    const ptx = switch (n) {
        2 => "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        4 => "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        else => unreachable,
    };
    return b.inlinePtx(ptx, &@as([n]cute.DType, @splat(.i32)), &.{address}, .{ .side_effects = true });
}

/// The routing weights of the tile's columns: lane `c % 32` of each warp
/// holds that of column `c`, which `columnWeight` hands to the lanes of the
/// column.
fn RouteWeights(comptime n: usize) type {
    return [(n + 31) / 32]V;
}

fn routeWeights(b: *B, cfg: Config, comptime n: usize, a: Operands, tile: Tile, lane: V) RouteWeights(n) {
    var weights: RouteWeights(n) = undefined;
    inline for (&weights, 0..) |*weight, r| {
        const column = lane.add(32 * r);
        var live = b.openIfElse(column.lt(tile.size), [1]cute.DType{.f32});
        const route = if (cfg.direct) tile.group else loadGlobal(b, a.route_inverse, tile.group.mul(cfg.n).add(column));
        live.yieldThen(.{loadGlobal(b, a.routing_weights, route).bitCast(.f32)});
        live.yieldElse(.{b.constant(.f32, 0)});
        weight.* = live.results[0];
    }
    return weights;
}

/// The routing weight of column `t * 2 + 8 * j + h`; all lanes of the warp take part.
fn columnWeight(b: *B, comptime n: usize, weights: RouteWeights(n), t: V, comptime j: usize, comptime h: usize) V {
    return b.shuffleIdx(weights[j / 4], t.mul(2).add((8 * j) % 32 + h));
}

/// Down epilogue: the tile as BF16 `[n][128]` in shared memory, then stored
/// in 16-byte runs to the rows of its routes.
fn storeRows(b: *B, cfg: Config, comptime n: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, alpha: V, row: V, t: V, tid: V) void {
    // The reference rounds the weighted rows to BF16.
    const weights: ?RouteWeights(n) = if (cfg.scale_rows) routeWeights(b, cfg, n, a, tile, tid.rem(32)) else null;
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            const column = t.mul(2).add(8 * j + h);
            const weight = if (weights) |w| columnWeight(b, n, w, t, j, h).mul(alpha) else alpha;
            const address = epi.add(column.mul(128).add(row).mul(2));
            b.storeHalf(address, .shared, b.f32ToBf16Bits(acc[4 * j + h].mul(weight)));
            b.storeHalf(address.add(16), .shared, b.f32ToBf16Bits(acc[4 * j + 2 + h].mul(weight)));
        }
        live.close();
    }
    b.barrierCtaSyncAligned(1, consumer_threads);
    inline for (0..(n * 16 + consumer_threads - 1) / consumer_threads) |pass| {
        const run = tid.add(pass * consumer_threads);
        const column = run.div(16);
        var live = b.openIf(column.lt(tile.size));
        const route = if (cfg.direct) tile.group else loadGlobal(b, a.route_inverse, tile.group.mul(cfg.n).add(column));
        const address = a.out.add(route.to(.i64).mul(cfg.m).add(tile.m.mul(128)).mul(2)).add(run.rem(16).mul(16));
        b.storeWords(4, address, .global, b.loadWords(4, epi.add(run.mul(16)), .shared, .{}));
        live.close();
    }
    // The next tile overwrites the copy.
    b.barrierCtaSyncAligned(1, consumer_threads);
}

/// `cap * tanh(x / cap)`: tanh(y) = 1 - 2 / (2^(2 y log2 e) + 1).
fn softcap(b: *B, x: V, cap: f32) V {
    return b.rcpApprox(b.exp2Approx(x.mul(2.0 * std.math.log2e / cap)).add(1.0)).mul(-2.0 * cap).add(cap);
}

/// Up epilogue: the activated tile as BF16 `[n][64]` in shared memory, then
/// one thread per 16-value block quantizes it into the down GEMM's operands.
fn storeActivations(b: *B, cfg: Config, plan: Plan, comptime n: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, alpha: V, row: V, g: V, t: V, tid: V) void {
    // Gate rows are even: their lanes take the up values from four lanes up.
    const gate_lane = g.rem(2).eq(0);
    const activation = row.div(2);
    const weights: ?RouteWeights(n) = if (cfg.scale_rows) routeWeights(b, cfg, n, a, tile, tid.rem(32)) else null;
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            const weight = if (weights) |w| columnWeight(b, n, w, t, j, h) else null;
            inline for (0..2) |half| {
                // The reference rounds the projection to BF16.
                const projection = acc[4 * j + 2 * half + h].mul(alpha).to(.bf16).to(.f32);
                var gate = projection;
                var up = b.shuffleXor(projection, 4);
                switch (cfg.activation.?) {
                    .swiglu => |swiglu| if (swiglu.limit) |limit| {
                        gate = gate.minimum(limit);
                        up = up.maximum(-limit).minimum(limit);
                    },
                    else => {},
                }
                const argument = switch (cfg.activation.?) {
                    // gelu_tanh(x) = x * sigmoid(2 * sqrt(2 / pi) * (x + 0.044715 x^3))
                    .geglu_tanh => gate.add(gate.mul(gate).mul(gate).mul(0.044715)).mul(1.5957691216057308),
                    else => gate,
                };
                const sigmoid = b.rcpApprox(b.exp2Approx(argument.mul(-std.math.log2e)).add(1.0));
                var result = switch (cfg.activation.?) {
                    .capped_swiglu => |caps| softcap(b, gate, caps.gate_cap).mul(sigmoid).mul(softcap(b, up, caps.up_cap)),
                    else => gate.mul(sigmoid).mul(up),
                };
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

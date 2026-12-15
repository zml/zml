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
const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const V = cute.Value;
const Activation = @import("zml/kernels/moe/api").Activation;
const stdx = @import("stdx");

const isDirect = @import("../common/moe.zig").isDirect;

const consumer_warps = 8;
const consumer_threads = consumer_warps * 32;
const threads = consumer_threads + 32;
/// Largest dynamic shared-memory allocation of an SM120 CTA.
const smem_capacity = 101376;
/// Values along K of one 128x4 scale atom, the unit of the ring.
pub const k_chunk = 128;
/// The GEMM M must be a multiple of this many rows: whole M tiles.
pub const m_alignment = 128;
/// The GEMM K must be a multiple of this many values: whole scale atoms.
pub const k_alignment = k_chunk;
/// The stages follow the barriers, aligned for the 128-byte swizzle.
const stage_base = 1024;
/// Bytes of a chunk of one weight row (FP4).
const a_chunk_bytes = k_chunk / 2;
/// Bytes of a chunk of one activation row (FP8).
const b_chunk_bytes = k_chunk;

/// What a GEMM's M and K stand for, in the messages of `validate`.
pub const Dims = struct {
    projection: []const u8,
    m: []const u8 = "M",
    k: []const u8 = "K",
};

/// Checks the M and K of a GEMM.
pub fn validate(cfg: Config, comptime dims: Dims) void {
    stdx.debug.assert(@rem(cfg.m, m_alignment) == 0, "cute SM120 MXFP4 " ++ dims.projection ++ " GEMM expects " ++ dims.m ++ " to be a multiple of {}, got {}", .{ m_alignment, cfg.m });
    stdx.debug.assert(@rem(cfg.k, k_alignment) == 0, "cute SM120 MXFP4 " ++ dims.projection ++ " GEMM expects " ++ dims.k ++ " to be a multiple of {}, got {}", .{ k_alignment, cfg.k });
}

/// GEMM tile N, which is also the routed expert-group size: the routes of an
/// average expert, rounded up to a power of two.
pub fn tileN(tokens: i64, experts: i64, topk: i64) i64 {
    if (isDirect(tokens)) return 8;
    const per_expert = std.math.divCeil(i64, tokens * topk, experts) catch unreachable;
    return @intCast(std.math.clamp(std.math.ceilPowerOfTwoAssert(u64, @intCast(per_expert)), 8, 128));
}

const mma_ptx = "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 " ++
    "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13}, {$14}, {$16, $17}, {$15}, {$16, $17};";

/// What the consumer warps do with each finished 128xN accumulator tile;
/// `buildProgram` picks it from `Config.activation`.
const Epilogue = enum {
    /// Up projection: BF16 rounding, the gated activation of the gate/up rows
    /// interleaved by 8 (optionally clamped or soft-capped), the routing
    /// weight when it precedes the down projection, BF16 rounding, then MXFP8
    /// quantization (E8M0 scale per 32 activations) into the down
    /// GEMM's input and 128x4 scale layouts.
    quantized,
    /// Down projection: the routing weight when this projection applies it,
    /// then BF16 rows stored in route order `[routes, m]`, skipping padding rows.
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
/// of stages of `per_stage` chunks (A `[128][64 per_stage]`, B
/// `[per_stage][n][128]`, SFA and SFB `[per_stage][512]`), then the
/// epilogue's copy of the tile.
///
/// A and B are tensor-map boxes of whole rows of a chunk. The consumers read
/// their MMA fragments with `ldmatrix`, eight rows of one 16-byte unit per
/// matrix: the tensor maps swizzle the units by the row (`unitSwizzle`),
/// which puts those eight rows in distinct banks.
const Plan = struct {
    m_tiles: i64,
    chunks: i64,
    /// Chunks per stage: two read the weight rows in 128-byte runs, which
    /// streams them faster, when the stages still fit.
    per_stage: i64,
    /// Bytes of a stage's weight row.
    a_row: i64,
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
        // BF16 `[n][64]` activations or BF16 `[n][128]` rows.
        const epi_bytes = cfg.n * @as(i64, if (epilogue == .quantized) 128 else 256);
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

/// The XOR the swizzle of `row_bytes`-byte rows applies to the byte offset of
/// a 16-byte unit in row `r`: bits 7 and up of the row's offset, as many as
/// the swizzle has units. Rows `g`, `g + 8` and `g + 8 j` share it.
fn unitSwizzle(comptime row_bytes: i64, g: V) V {
    return g.mul(row_bytes).shrLogical(7).bitAnd(@as(i32, @intCast(@divExact(row_bytes, 16) - 1))).mul(16);
}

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
/// `[groups * n, m / 2]` and their 128x4 E8M0 scales `[groups, m / 64 * 128]`, ready
/// for the down GEMM. `routing_weights` is `[routes]` FP32.
pub fn upQuantized(cfg: Config, a: Inputs, route_inverse: zml.Tensor, routing_weights: zml.Tensor) struct { q: zml.Tensor, s: zml.Tensor } {
    stdx.debug.assert(cfg.activation != null, "cute SM120 MXFP4 up GEMM fuses an activation, got none", .{});
    validate(cfg, .{ .projection = "up" });
    const activations = @divExact(cfg.m, 2);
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

pub const tile_widths = [_]i64{ 8, 16, 32, 64, 128 };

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
    b.setFunctionAttribute(.named(b.ctx, "cu_attrs", .dict(b.ctx, &.{.named(b.ctx, "max_dynamic_shared_size_bytes", b.devMaxSharedMemoryOptin())})));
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
    const one = b.constant(.i32, 1);
    const config = b.makeLaunchConfig(.{
        .grid = .{ b.constant(.i32, @as(i32, @intCast(plan.grid))), one, one },
        .block = .{ b.constant(.i32, threads), one, one },
        .dynamic_smem = b.kernelSmemSize(kernel_name),
        .stream = b.cudaStream(),
        .cluster = .{ one, one, one },
        .use_pdl = true,
    });
    const weight_scale = b.recastPointer(host.weight_scale, .i8, .gmem, 16);
    const launch = switch (epilogue) {
        .quantized => b.launchEx(kernel_name, config, .{
            map_a.map,          map_b.map,            weight_scale,                              host.input_scale, host.schedule,
            host.route_inverse, host.routing_weights, b.recastPointer(host.out, .i8, .gmem, 16), host.out_scale,
        }),
        // The down projection has no output scales.
        .rows => b.launchEx(kernel_name, config, .{
            map_a.map,          map_b.map,            weight_scale,                              host.input_scale, host.schedule,
            host.route_inverse, host.routing_weights, b.recastPointer(host.out, .i8, .gmem, 16), host.input_scale,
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
    route_inverse: V,
    routing_weights: V,
    out: V,
    out_scale: V,
};

fn loadGlobal(b: *B, base: V, index: V) V {
    return b.loadWords(1, base.add(index.to(.i64).mul(4)), .global, .{})[0];
}

fn loadShared(b: *B, address: V) V {
    return b.loadWords(1, address, .shared, .{})[0];
}

/// `acc += A (16x32, rows) x B (8x32, columns)` with one E8M0 scale per row
/// and per column: byte `step` of the lane's `sfa` and `sfb` words.
fn mma(b: *B, a: [4]V, bq: [2]V, acc: [4]V, sfa: V, sfb: V, step: V) [4]V {
    const zero = b.constant(.i16, 0);
    return b.inlinePtx(mma_ptx, &.{ .f32, .f32, .f32, .f32 }, &.{ a[0], a[1], a[2], a[3], bq[0], bq[1], acc[0], acc[1], acc[2], acc[3], sfa, sfb, step, zero }, .{ .side_effects = false });
}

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

/// Copies `bytes` (a multiple of 16) from global to shared memory, completing
/// as many bytes of `barrier`'s transaction. The `shared::cluster` form of the
/// NVVM intrinsic compiles to a CUDA syscall on SM120, for which the driver
/// reserves several GB of device memory at the first launch.
fn bulkCopy(b: *B, destination: V, source: V, bytes: i64, barrier: V) void {
    b.inlinePtx("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$0], [$1], $2, [$3];", &.{}, &.{ destination, source, b.constant(.i32, @as(i32, @intCast(bytes))), barrier }, .{ .side_effects = true });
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

    // Producer: one thread streams the chunks of every tile this CTA owns.
    var producer = b.openIf(tid.eq(consumer_threads));
    {
        var tiles = b.openWhile(.{ first, zero, b.constant(.i32, 1) }, .{ .i32, .i32, .i32 });
        tiles.yieldBefore(tiles.before_carried[0].lt(total), tiles.before_carried);
        const work = tiles.after_carried[0];
        const tile: Tile = .at(b, cfg, plan, a.schedule, work);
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
                    b.cpAsyncBulkTensorSharedCtaGlobal(.{ .dst = stage.add(plan.b + @as(i64, @intCast(c)) * cfg.n * b_chunk_bytes), .tma_descriptor = a.map_b, .coordinates = &.{ chunk.mul(b_chunk_bytes), tile.group.mul(cfg.n) }, .mbar = full });
                    // Weight atoms are `[expert][chunk][m tile]`.
                    const weight_atom = tile.expert.mul(plan.chunks).add(chunk).mul(plan.m_tiles).add(tile.m);
                    bulkCopy(b, stage.add(plan.sfa + 512 * @as(i64, @intCast(c))), a.weight_scale.add(weight_atom.to(.i64).mul(512)), 512, full);
                }
                // Activation atoms are `[group][chunk]`: the stage's are contiguous.
                bulkCopy(b, stage.add(plan.sfb), a.input_scale.add(tile.group.mul(plan.chunks).add(first_chunk).to(.i64).mul(512)), plan.per_stage * 512, full);
                chunks.yield(advance(b, plan, index, phase));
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
        const g = lane.div(4);
        const t = lane.rem(4);
        const row = warp.mul(16).add(g);
        const matrix = lane.div(8);
        const matrix_row = lane.rem(8);
        const lanes: Lanes = .{
            .a = warp.mul(16).add(matrix.rem(2).mul(8)).add(matrix_row).mul(plan.a_row),
            .b = matrix.div(2).mul(8).add(matrix_row).mul(b_chunk_bytes),
            .a_unit = matrix.div(2).mul(16),
            .b_unit = matrix.rem(2).mul(16),
            .a_swizzle = if (plan.a_row == 128) unitSwizzle(128, matrix_row) else unitSwizzle(64, matrix_row),
            .b_swizzle = unitSwizzle(128, matrix_row),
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
                full.yieldThen(chunkMmas(b, plan, ng, stage, lanes, null, chunks.carried[2..].*));
                full.yieldElse(chunkMmas(b, plan, ng, stage, lanes, groups_of_8, chunks.carried[2..].*));
                var releases = b.openIf(lane.eq(0));
                _ = b.mbarrierArrive(base.add(plan.empty).add(index.mul(8)), .{});
                releases.close();
                const next = advance(b, plan, index, phase);
                var after: [2 + 4 * ng]V = undefined;
                after[0] = next[0];
                after[1] = next[1];
                after[2..].* = full.results;
                chunks.yield(after);
            }
            const acc: [4 * ng]V = chunks.results[2..].*;
            const epi = base.add(plan.epi);
            switch (epilogue) {
                .rows => storeRows(b, cfg, n, a, tile, epi, groups_of_8, acc, row, t, tid),
                .quantized => storeActivations(b, cfg, n, a, tile, epi, groups_of_8, acc, row, t, tid),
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

/// The `ldmatrix` row a consumer lane addresses in each chunk: lane `8 q + r`
/// gives row `r` of matrix `q`. The A fragments of two K steps are four
/// matrices, rows `g` and `g + 8` of 16-byte units `2 p` and `2 p + 1`; a pair
/// of B column groups is four, the two units of a K step of rows `8 j + g`,
/// then of rows `8 j + 8 + g`.
const Lanes = struct {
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
};

/// `acc += A x B` over the chunks of a stage: four K steps of 32 each. `live` is the number of column groups of 8
/// holding routed rows, or null when all of them do.
fn chunkMmas(b: *B, plan: Plan, comptime ng: usize, stage: V, lanes: Lanes, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    var result = acc;
    for (0..@intCast(plan.per_stage)) |c| result = oneChunkMmas(b, plan, ng, stage, @intCast(c), lanes, live, result);
    return result;
}

fn oneChunkMmas(b: *B, plan: Plan, comptime ng: usize, stage: V, c: i64, lanes: Lanes, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    const sfa = loadShared(b, stage.add(plan.sfa + 512 * c).add(lanes.sfa));
    // The scales of columns `8 j + g`, j = m, m + 4, m + 8, m + 12, are one 16-byte slot of the 128x4 atom.
    const column_scales = stage.add(plan.sfb + 512 * c).add(lanes.g.mul(16));
    var sfb: [@min(4, ng)][4]V = undefined;
    inline for (&sfb, 0..) |*slot, m| slot.* = b.loadWords(4, column_scales.add(m * 128), .shared, .{});
    var result = acc;
    // The chunk's `[n][128]` activations.
    const b_chunk = plan.b + c * @divExact(plan.sfa - plan.b, plan.per_stage);
    inline for (0..2) |p| {
        // Rows `g` and `g + 8` of K steps `2 p` and `2 p + 1`: eight FP4 values each.
        const words = ldmatrix(4, b, stage.add(lanes.a).add(lanes.a_unit.add(a_chunk_bytes * c + 32 * p).bitXor(lanes.a_swizzle)));
        inline for (0..2) |half| {
            const step = 2 * p + half;
            const top = widenFp4x8(b, words[2 * half]);
            const bottom = widenFp4x8(b, words[2 * half + 1]);
            // The fragment's K slots `4 t + i` and `16 + 4 t + i` hold values `8 t + i` and `8 t + 4 + i`.
            const wa: [4]V = .{ top[0], bottom[0], top[1], bottom[1] };
            const columns = stage.add(b_chunk).add(lanes.b).add(lanes.b_unit.add(32 * step).bitXor(lanes.b_swizzle));
            result = stepMmas(b, ng, wa, columns, sfa, sfb, b.constant(.i16, @as(i16, @intCast(step))), live, result);
        }
    }
    return result;
}

/// The MMAs of one K step for every column group.
fn stepMmas(b: *B, comptime ng: usize, wa: [4]V, columns: V, sfa: V, sfb: [@min(4, ng)][4]V, step: V, live: ?V, acc: [4 * ng]V) [4 * ng]V {
    var result = acc;
    inline for (0..(ng + 1) / 2) |pair| {
        const j = 2 * pair;
        // Accumulators of the pair: one column group when `ng` is odd and this is the last.
        const width: usize = 4 * @as(usize, @min(2, ng - j));
        const at = columns.add(@as(i64, @intCast(8 * j)) * b_chunk_bytes);
        // Partial tiles guard each pair: the guards keep the compiler from
        // issuing the shared-memory loads of the next MMAs ahead of the
        // current one, which full tiles want.
        var guard = if (live) |groups| b.openIfElse(groups.gt(j), @as([width]cute.DType, @splat(.f32))) else null;
        var out: [width]V = result[4 * j ..][0..width].*;
        if (width == 8) {
            const wb = ldmatrix(4, b, at);
            out[0..4].* = mma(b, wa, wb[0..2].*, out[0..4].*, sfa, sfb[j % 4][j / 4], step);
            const next = mma(b, wa, wb[2..4].*, out[4..8].*, sfa, sfb[(j + 1) % 4][(j + 1) / 4], step);
            // The second group of a partial tile's last pair may hold no rows.
            for (out[4..8], next) |*o, x| o.* = if (live) |groups| b.select(groups.gt(j + 1), x, o.*) else x;
        } else {
            out[0..4].* = mma(b, wa, ldmatrix(2, b, at), out[0..4].*, sfa, sfb[j % 4][j / 4], step);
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
fn storeRows(b: *B, cfg: Config, comptime n: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, row: V, t: V, tid: V) void {
    // The reference rounds the weighted rows to BF16.
    const weights: ?RouteWeights(n) = if (cfg.scale_rows) routeWeights(b, cfg, n, a, tile, tid.rem(32)) else null;
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            const column = t.mul(2).add(8 * j + h);
            const weight = if (weights) |w| columnWeight(b, n, w, t, j, h) else null;
            const address = epi.add(column.mul(128).add(row).mul(2));
            inline for (0..2) |half| {
                var value = acc[4 * j + 2 * half + h];
                if (weight) |w| value = value.mul(w);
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

/// The E8M0 scale of an MX block whose largest magnitude is `maximum`, the
/// smallest power of two that maps it within 448, and its inverse.
fn mxScale(b: *B, maximum: V) struct { exponent: V, inverse: V } {
    const raw_bits = maximum.maximum(1e-4).mul(1.0 / 448.0).bitCast(.i32);
    const exponent = raw_bits.shrLogical(23).add(raw_bits.bitAnd(0x7fffff).ne(0).to(.i32));
    return .{ .exponent = exponent, .inverse = b.constant(.i32, 254).sub(exponent).shl(23).bitCast(.f32) };
}

/// Up epilogue: the activated tile as BF16 `[n][64]` in shared memory, then
/// eight threads per 32-value block quantize it into the down GEMM's operands.
/// Gate/up rows interleave by 8: a lane's rows `g` and `g + 8` are the gate and
/// the up projection of activation `8 warp + g`.
fn storeActivations(b: *B, cfg: Config, comptime n: usize, a: Operands, tile: Tile, epi: V, groups_of_8: V, acc: [n / 2]V, row: V, t: V, tid: V) void {
    const activation = row.div(16).mul(8).add(row.rem(8));
    const weights: ?RouteWeights(n) = if (cfg.scale_rows) routeWeights(b, cfg, n, a, tile, tid.rem(32)) else null;
    inline for (0..n / 8) |j| {
        var live = b.openIf(groups_of_8.gt(j));
        inline for (0..2) |h| {
            // The reference rounds the projections to BF16.
            var gate = acc[4 * j + h].to(.bf16).to(.f32);
            var up = acc[4 * j + 2 + h].to(.bf16).to(.f32);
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
            if (weights) |w| result = result.mul(columnWeight(b, n, w, t, j, h));
            // The MXFP8 quantizer reads BF16 activations.
            const column = t.mul(2).add(8 * j + h);
            b.storeHalf(epi.add(column.mul(64).add(activation).mul(2)), .shared, b.f32ToBf16Bits(result));
        }
        live.close();
    }
    b.barrierCtaSyncAligned(1, consumer_threads);
    // Down GEMM K chunks per routed row, and this tile's chunk and atom column.
    const down_chunks = @divExact(cfg.m, 2 * k_chunk);
    const chunk = tile.m.div(2);
    inline for (0..(n * 8 + consumer_threads - 1) / consumer_threads) |pass| {
        // Thread `8 c + 4 k + q` holds values `8 q .. 8 q + 7` of block `k` of column `c`.
        const slot = tid.add(pass * consumer_threads);
        const column = slot.div(8);
        const block = slot.div(4).rem(2);
        const part = slot.rem(4);
        const source = epi.add(column.mul(64).add(block.mul(32)).add(part.mul(8)).mul(2));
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
        const scale = mxScale(b, maximum);
        for (&values) |*value| value.* = value.*.mul(scale.inverse);
        var live = b.openIf(column.lt(tile.size));
        {
            // The 32 values of a block hold K words `2 part` and `2 part + 1`, stored at `part` and `4 + part`.
            const block_address = a.out.add(tile.group.mul(cfg.n).add(column).to(.i64).mul(@divExact(cfg.m, 2)))
                .add(tile.m.mul(64).add(block.mul(32)).add(part.mul(4)));
            inline for (0..2) |w| {
                const q = values[4 * w ..][0..4];
                b.storeWords(1, block_address.add(16 * w), .global, .{b.packFp8x4(q[0], q[1], q[2], q[3])});
            }
            var leader = b.openIf(part.eq(0));
            const scale_address = a.out_scale
                .add(tile.group.mul(down_chunks).add(chunk).to(.i64).mul(512))
                .add(column.rem(32).mul(16).add(column.div(32).mul(4)).add(tile.m.rem(2).mul(2)).add(block));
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

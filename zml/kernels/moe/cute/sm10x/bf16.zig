//! Blackwell BF16 grouped experts. A warp-specialized cp.async ring feeds
//! K-major tcgen05 MMA operands; gate/up activation and route weighting are
//! fused into the epilogues. A persistent CTA grid visits only active expert tiles.
const std = @import("std");

const zml = @import("zml/core");
const cute = zml.kernel.cute;
const B = cute.Builder;
const V = cute.Value;

pub const Config = struct {
    tokens: i64,
    topk: i64,
    experts: i64,
    groups: i64,
    ctas: i64 = 456,
    m: i64,
    k: i64,
    n: i64 = 8,
    up: bool,
    direct: bool = false,
    limit: ?f32 = null,
    weighted: bool = false,
};

const k_tile = 128;
// Two stages keep three 128x8 decode CTAs resident in Blackwell shared memory.
const stages = 2;
const a_bytes = 128 * k_tile * 2;
const header_bytes = 1024;

const Gemm = cute.Program(Config, .{
    .name = "moe_cute_bf16_grouped_gemm",
    .inputs = &.{ "x", "weight", "schedule", "inverse", "weights" },
    .outputs = &.{"y"},
    .run = program,
});

pub fn gemm(cfg: Config, x: zml.Tensor, weight: zml.Tensor, schedule: zml.Tensor, inverse: zml.Tensor, weights: zml.Tensor) zml.Tensor {
    std.debug.assert(@rem(cfg.m, 128) == 0 and @rem(cfg.k, k_tile) == 0);
    var config = cfg;
    const sms = zml.Compiler.current().platform.coreCountPerDevice() orelse 128;
    config.ctas = @min(cfg.groups * @divExact(cfg.m, 128), @as(i64, sms) * (if (cfg.n <= 16) @as(i64, 3) else 2));
    return Gemm.call(.{ .x = x, .weight = weight, .schedule = schedule, .inverse = inverse, .weights = weights }, .{
        .y = .init(.{ if (cfg.up) cfg.groups * cfg.n else cfg.tokens * cfg.topk, if (cfg.up) @divExact(cfg.m, 2) else cfg.m }, .bf16),
    }, .{ .cfg = config }).y;
}

fn program(b: *B, cfg: Config) cute.FinishError!void {
    switch (cfg.n) {
        inline 8, 16, 32, 64 => |n| try tiledProgram(b, cfg, n),
        else => unreachable,
    }
}

fn tiledProgram(b: *B, cfg: Config, comptime n: i64) cute.FinishError!void {
    const kernel_name: [:0]const u8 = if (cfg.up) "moe_cute_bf16_up_swiglu" else "moe_cute_bf16_down_rows";
    b.beginFunction(kernel_name, .cuda_kernel);
    try kernel(b, cfg, n);
    b.endFunction(.{ 256, 1, 1 });
    b.beginFunction(Gemm.name, .host);
    const a = try b.declareArgs(.{
        .x = .{ .ptr = cute.DType.bf16 },
        .weight = .{ .ptr = cute.DType.bf16 },
        .schedule = .{ .ptr = cute.DType.i32 },
        .inverse = .{ .ptr = cute.DType.i32 },
        .weights = .{ .ptr = cute.DType.f32 },
        .y = .{ .ptr = cute.DType.bf16 },
    });
    const one = b.constant(.i32, 1);
    const launch = b.makeLaunchConfig(.{
        .grid = .{ b.constant(.i32, cfg.ctas), one, one },
        .block = .{ b.constant(.i32, 256), one, one },
        .dynamic_smem = b.kernelSmemSize(kernel_name),
        .stream = b.cudaStream(),
        .cluster = .{ one, one, one },
        .use_pdl = true,
    });
    b.returnHostStatus(b.cudaResultStatus(b.launchEx(kernel_name, launch, .{ a.x, a.weight, a.schedule, a.inverse, a.weights, a.y })));
    b.endFunction(null);
}

// 128-byte swizzled K-major planes. Each plane covers 64 BF16 columns.
fn swizzle(row: V, col: V, rows: i64) V {
    return col.div(64).mul(rows * 128).add(row.mul(128))
        .add(col.rem(64).div(8).bitXor(row.rem(8)).mul(16)).add(col.rem(8).mul(2));
}

fn descriptor(b: *B, address: V) V {
    return cute.Tcgen05SmemDesc.build(b, address, .{
        .leading_byte_offset = 16,
        .stride_byte_offset = 1024,
        .layout = .swizzle_128b,
    });
}

const Tile = struct {
    b: *B,
    cfg: Config,
    shared: V,
    x: V,
    weight: V,
    inverse: V,
    y: V,
    weights: V,
    group: V,
    row_block: V,
    expert: V,
    count: V,
    tid: V,
    tmem: V,

    fn ready(t: Tile, id: V) V {
        return t.shared.add(id.rem(stages).mul(8));
    }
    fn released(t: Tile, id: V) V {
        return t.shared.add(stages * 8).add(id.rem(stages).mul(8));
    }
    fn phase(_: Tile, id: V) V {
        return id.div(stages).rem(2);
    }
    fn a(t: Tile, id: V) V {
        return t.shared.add(header_bytes).add(id.rem(stages).mul(a_bytes));
    }
    fn rhs(t: Tile, id: V, comptime n: i64) V {
        return t.shared.add(header_bytes + stages * a_bytes).add(id.rem(stages).mul(n * k_tile * 2));
    }
    fn route(t: Tile, row: V, comptime n: i64) V {
        if (t.cfg.direct) return t.group;
        return t.b.loadWords(1, t.inverse.add(t.group.mul(n).add(row).to(.i64).mul(4)), .global, .{})[0];
    }
};

fn kernel(b: *B, cfg: Config, comptime n: i64) cute.FinishError!void {
    const a = try b.declareArgs(.{
        .x = .{ .ptr = cute.DType.bf16 },
        .weight = .{ .ptr = cute.DType.bf16 },
        .schedule = .{ .ptr = cute.DType.i32 },
        .inverse = .{ .ptr = cute.DType.i32 },
        .weights = .{ .ptr = cute.DType.f32 },
        .y = .{ .ptr = cute.DType.bf16 },
    });
    b.waitForDependency();
    const schedule = b.ptrToInt(a.schedule, .i64);
    const active = if (cfg.direct) b.constant(.i32, cfg.groups) else b.loadWords(1, schedule.add(2 * cfg.groups * 4), .global, .{})[0];
    var live = b.openIf(b.blockIdx().x.lt(active.mul(@divExact(cfg.m, 128))));
    const tid = b.threadIdx().x;
    const shared = b.ptrToInt(b.allocSmem(.i8, header_bytes + stages * (a_bytes + n * k_tile * 2), 1024), .i32);
    var alloc = b.openIf(tid.lt(32));
    b.tmemAllocAt(shared.add(256), @intCast(@max(32, n)));
    b.relinquishTmemAllocPermit(.{});
    alloc.close();
    b.syncThreads();
    const tmem = b.loadWords(1, shared.add(256), .shared, .{})[0];
    var work = b.openFor(b.blockIdx().x, active.mul(@divExact(cfg.m, 128)), cfg.ctas, .{});
    const group = work.iv.div(@divExact(cfg.m, 128));
    const row_block = work.iv.rem(@divExact(cfg.m, 128));
    const expert = b.loadWords(1, schedule.add(group.to(.i64).mul(4)), .global, .{})[0];
    var local = b.openIf(expert.ge(0));
    const count = if (cfg.direct) b.constant(.i32, 1) else b.loadWords(1, schedule.add(cfg.groups * 4).add(group.to(.i64).mul(4)), .global, .{})[0];
    const t: Tile = .{
        .b = b,
        .cfg = cfg,
        .shared = shared,
        .x = b.ptrToInt(a.x, .i64),
        .weight = b.ptrToInt(a.weight, .i64),
        .inverse = b.ptrToInt(a.inverse, .i64),
        .weights = b.ptrToInt(a.weights, .i64),
        .y = b.ptrToInt(a.y, .i64),
        .group = group,
        .row_block = row_block,
        .expert = expert,
        .count = count,
        .tid = tid,
        .tmem = tmem,
    };
    var init_lane = b.openIf(tid.eq(0));
    for (0..stages) |s| {
        b.mbarrierInit(shared.add(s * 8), 128);
        b.mbarrierInit(shared.add(stages * 8 + s * 8), 1);
    }
    b.mbarrierInit(shared.add(128), 1);
    b.fenceMbarrierInit();
    init_lane.close();
    b.syncThreads();
    b.tcgen05Fence(.after);
    var producer = b.openIf(tid.ge(128));
    produce(t, n);
    producer.close();
    var consumer = b.openIf(tid.lt(128));
    // A group shares its weight tile, while sparse experts only execute
    // the narrowest MMA covering their live rows.
    inline for (.{ 8, 16, 32, 64 }) |width| {
        if (width <= n) {
            var width_group = b.openIf(t.count.le(width).bitAnd(if (width == 8) b.constant(.i1, true) else t.count.gt(width / 2)));
            consume(t, width, n);
            width_group.close();
        }
    }
    consumer.close();
    b.tcgen05Fence(.before);
    b.syncThreads();
    var invalidate = b.openIf(tid.eq(0));
    for (0..stages) |stage| {
        b.mbarrierInvalidate(shared.add(stage * 8));
        b.mbarrierInvalidate(shared.add(stages * 8 + stage * 8));
    }
    b.mbarrierInvalidate(shared.add(128));
    invalidate.close();
    b.syncThreads();
    local.close();
    work.close();
    var free = b.openIf(tid.lt(32));
    b.tmemDeallocAt(tmem, @intCast(@max(32, n)));
    free.close();
    live.close();
    b.launchDependents();
}

fn produce(t: Tile, comptime n: i64) void {
    const b = t.b;
    const cfg = t.cfg;
    const worker = t.tid.sub(128);
    const row0 = worker.div(16);
    const col = worker.rem(16).mul(8);
    const input_row = b.select(row0.lt(t.count), row0, b.constant(.i32, 0));
    const route = t.route(input_row, n);
    const x_row = if (cfg.up) route.div(cfg.topk) else t.group.mul(n).add(input_row);
    var tiles = b.openFor(0, b.opaqueI32(@intCast(@divExact(cfg.k, k_tile))), 1, .{});
    const id = tiles.iv;
    var reuse = b.openIf(id.ge(stages));
    b.mbarrierWait(t.released(id), t.phase(id).bitXor(1), .{ .scope = .cta });
    reuse.close();
    for (0..16) |r| {
        const row = row0.add(r * 8);
        const offset = t.expert.to(.i64).mul(cfg.m).add(t.row_block.mul(128).add(row).to(.i64)).mul(cfg.k).add(id.mul(k_tile).add(col).to(.i64));
        b.cpAsync16(t.a(id).add(swizzle(row, col, 128)), t.weight.add(offset.mul(2)), null);
    }
    for (0..@as(usize, @intCast(@divExact(n, 8)))) |r| {
        const row = row0.add(r * 8);
        const safe_row = b.select(row.lt(t.count), row, b.constant(.i32, 0));
        const source_row = if (r == 0) x_row else if (cfg.up) t.route(safe_row, n).div(cfg.topk) else t.group.mul(n).add(safe_row);
        const offset = source_row.to(.i64).mul(cfg.k).add(id.mul(k_tile).add(col).to(.i64));
        b.cpAsync16(t.rhs(id, n).add(swizzle(row, col, n)), t.x.add(offset.mul(2)), row.lt(t.count));
    }
    b.cpAsyncMbarrierArrive(t.ready(id), true);
    tiles.close();
}

fn consume(t: Tile, comptime n: i64, comptime group_rows: i64) void {
    const b = t.b;
    const cfg = t.cfg;
    var leader = b.openIf(t.tid.eq(0));
    var tiles = b.openFor(0, b.opaqueI32(@intCast(@divExact(cfg.k, k_tile))), 1, .{});
    const id = tiles.iv;
    b.mbarrierWait(t.ready(id), t.phase(id), .{ .scope = .cta });
    b.tcgen05Fence(.after);
    const adesc = descriptor(b, t.a(id));
    const bdesc = descriptor(b, t.rhs(id, group_rows));
    const instruction = cute.Tcgen05InstrDesc.build(.{ .a_dtype = .bf16, .b_dtype = .bf16, .m_dim = 128, .n_dim = n });
    for (0..8) |step| {
        const ao = @as(i64, @intCast(step / 4)) * 128 * 128 + @as(i64, @intCast(step % 4)) * 32;
        const bo = @as(i64, @intCast(step / 4)) * group_rows * 128 + @as(i64, @intCast(step % 4)) * 32;
        b.tcgen05MmaF16(t.tmem, adesc.add(@divExact(ao, 16)), bdesc.add(@divExact(bo, 16)), b.constant(.i32, instruction), id.gt(0).bitOr(b.constant(.i1, step > 0)));
    }
    b.tcgen05Commit(t.released(id), .{});
    tiles.close();
    b.tcgen05Commit(t.shared.add(128), .{});
    leader.close();
    b.mbarrierWait(t.shared.add(128), b.constant(.i32, 0), .{ .scope = .cta });
    b.tcgen05Fence(.after);
    const raw = b.tmemLoad32x32b(@intCast(n), t.tmem.add(t.tid.div(32).mul(32).shl(16)));
    b.fenceTmemLoad();
    for (raw, 0..) |word, r| {
        var row_live = b.openIf(t.count.gt(r));
        var value = word.bitCast(.f32);
        if (cfg.up) {
            // Match the BF16 projection boundary before FP32 SwiGLU.
            const rounded = value.to(.bf16).to(.f32);
            var gate = rounded;
            var up = b.shuffleXor(rounded, 1);
            if (cfg.limit) |limit| {
                gate = gate.minimum(limit);
                up = up.maximum(-limit).minimum(limit);
            }
            value = gate.mul(b.rcpApprox(b.exp2Approx(gate.mul(-std.math.log2e)).add(1))).mul(up);
        }
        if (cfg.weighted) {
            const route = t.route(b.constant(.i32, r), group_rows);
            const weight = b.loadWords(1, t.weights.add(route.to(.i64).mul(4)), .global, .{})[0].bitCast(.f32);
            value = value.mul(weight);
        }
        const row = if (cfg.up) t.group.mul(group_rows).add(r) else t.route(b.constant(.i32, r), group_rows);
        const column = t.row_block.mul(if (cfg.up) @as(i64, 64) else 128).add(if (cfg.up) t.tid.div(2) else t.tid);
        const offset = row.to(.i64).mul(if (cfg.up) @divExact(cfg.m, 2) else cfg.m).add(column.to(.i64));
        var writer: ?@TypeOf(b.openIf(t.tid)) = if (cfg.up) b.openIf(t.tid.rem(2).eq(0)) else null;
        b.storeHalf(t.y.add(offset.mul(2)), .global, b.f32ToBf16Bits(value));
        if (writer) |*w| w.close();
        row_live.close();
    }
}

test "BF16 grouped GEMM emits narrow decode and wide prefill tiles" {
    inline for (.{ 8, 16, 32, 64 }) |n| {
        const ir = try Gemm.emit(std.testing.allocator, .{ .tokens = 16, .topk = 16, .experts = 256, .groups = 287, .m = 3072, .k = 1536, .n = n, .up = true, .limit = 10 });
        defer std.testing.allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tcgen05.mma") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "cuda.launch_ex") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "nvvm.mbarrier.inval") != null);
    }
}

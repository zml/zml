//! Pure-Zig `dsl/metal` MoE routing, top-k reduction, and activation kernels:
//! - `ArgsortTiles` (`moe_argsort_tiles`): 1-TG 256-thread counting sort + expert-aligned tile table (`E <= 512`)
//! - `ArgsortPacked` (`moe_argsort_packed`): 1-TG 256-thread counting sort + `sorted_experts` (`E <= 512`)
//! - `ReduceTopK` (`moe_reduce_topk`): sums `down_out[num_tokens, topk, D]` -> `out[num_tokens, D]`
//! - `Activate` (`moe_activate`): pre-activates `gate_up` output `[R, 2*I or I]` -> `[R, I]`

const std = @import("std");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const common = @import("common.zig");
const ActCfg = common.ActCfg;

/// 1-TG (256 threads) atomic counting sort (`E <= 512`).
/// - `!packed_mode` (`moe_argsort_tiles`): builds expert-aligned `tile_table`
///   (`tile_bm == 0` -> 1 span/expert for Regime 2; `tile_bm > 0` -> `ceil(count/tile_bm)` tiles for Regime 3)
/// - `packed_mode` (`moe_argsort_packed`): emits `sorted_experts` for packed BM=16 QMM tiles
fn Argsort(comptime packed_mode: bool) type {
    return struct {
        pub const Cfg = struct {};

        /// `4 * 513 * sizeof(int)` (8208B) for tiles, `3 * 513 * sizeof(int)` aligned up to 16B (6160B) for packed.
        pub const threadgroup_memory: u64 = std.mem.alignForward(
            u64,
            (if (packed_mode) 3 else 4) * 513 * @sizeOf(i32),
            16,
        );

        pub const Kernel = metal.Kernel(Cfg, .{
            .name = if (packed_mode) "moe_argsort_packed" else "moe_argsort_tiles",
            .inputs = &.{"expert_ids"},
            .outputs = if (packed_mode) &.{ "order", "sorted_experts" } else &.{ "order", "tile_table" },
            .constants = &.{"dims"},
            .run = run,
        });

        fn run(b: *Builder, _: Cfg) metal.FinishError!void {
            const a = if (packed_mode) try b.declareArgs(.{
                .expert_ids = .{ .buffer = .{ .type = .int, .const_ = true } },
                .order = .{ .buffer = .{ .type = .int } },
                .sorted_experts = .{ .buffer = .{ .type = .int } },
                .dims = .{ .constant = .int4 },
                .shmem = .{ .threadgroup = .int },
                .tid = .{ .thread_index_in_threadgroup = .uint },
            }) else try b.declareArgs(.{
                .expert_ids = .{ .buffer = .{ .type = .int, .const_ = true } },
                .order = .{ .buffer = .{ .type = .int } },
                .tile_table = .{ .buffer = .{ .type = .int4 } },
                .dims = .{ .constant = .int4 },
                .shmem = .{ .threadgroup = .int },
                .tid = .{ .thread_index_in_threadgroup = .uint },
            });

            const r_dim = b.max(a.dims.x(), 0);
            const e_dim = a.dims.y();
            const tile_bm: Value = if (!packed_mode) a.dims.z() else undefined;
            const max_tiles: Value = if (!packed_mode) b.max(a.dims.w(), 0) else undefined;

            b.returnIf(e_dim.le(0).bitOr(e_dim.gt(512)));

            const tid = a.tid.to(.int);
            const count = a.shmem;
            const offset = a.shmem.add(513);
            const cursor = a.shmem.add(1026);
            const tile_off: Value = if (!packed_mode) a.shmem.add(1539) else undefined;

            // Clear counts (256 threads cover 0..E <= 512).
            var clear = b.openFor(tid, e_dim.add(1), 256);
            {
                b.atomicStore(count, clear.iv, 0);
                clear.close();
            }
            b.threadgroupBarrier(.mem_threadgroup);

            // Histogram over all R routes.
            var hist = b.openFor(tid, r_dim, 256);
            {
                const e = a.expert_ids.load(hist.iv);
                const valid = e.ge(0).bitAnd(e.lt(e_dim));
                const bucket = b.ternary(valid, e, e_dim);
                _ = b.atomicFetchAdd(count, bucket, 1);
                hist.close();
            }
            b.threadgroupBarrier(.mem_threadgroup);

            // Prefix sums for row offsets (and tile offsets when building tile_table).
            var is_t0 = b.openIf(tid.eq(0));
            {
                const row_acc = b.local(.int, 0);
                if (packed_mode) {
                    var scan = b.openFor(0, e_dim.add(1), 1);
                    {
                        const e = scan.iv;
                        offset.store(e, row_acc);
                        row_acc.assign(row_acc.add(b.atomicLoad(count, e)));
                        scan.close();
                    }
                } else {
                    const tile_acc = b.local(.int, 0);
                    var scan = b.openFor(0, e_dim, 1);
                    {
                        const e = scan.iv;
                        const c = b.atomicLoad(count, e);
                        offset.store(e, row_acc);
                        tile_off.store(e, tile_acc);
                        row_acc.assign(row_acc.add(c));
                        var pos = b.openIf(c.gt(0));
                        {
                            var is_tiled = b.openIfElse(tile_bm.gt(0), .{});
                            {
                                tile_acc.assign(tile_acc.add(c.add(tile_bm).sub(1).div(tile_bm)));
                                is_tiled.elseBranch();
                            }
                            {
                                tile_acc.assign(tile_acc.add(1));
                                is_tiled.close();
                            }
                            pos.close();
                        }
                        scan.close();
                    }
                    offset.store(e_dim, row_acc);
                    tile_off.store(e_dim, tile_acc);
                }
                is_t0.close();
            }
            b.threadgroupBarrier(.mem_threadgroup);

            var init_cur = b.openFor(tid, e_dim.add(1), 256);
            {
                b.atomicStore(cursor, init_cur.iv, offset.load(init_cur.iv));
                init_cur.close();
            }
            b.threadgroupBarrier(.mem_threadgroup);

            // Scatter original route indices (and valid expert ids in packed mode) into sorted positions.
            var scat = b.openFor(tid, r_dim, 256);
            {
                const r = scat.iv;
                const e = a.expert_ids.load(r);
                const valid = e.ge(0).bitAnd(e.lt(e_dim));
                const bucket = b.ternary(valid, e, e_dim);
                const pos = b.atomicFetchAdd(cursor, bucket, 1);
                a.order.store(pos, r);
                if (packed_mode) {
                    a.sorted_experts.store(pos, b.ternary(valid, e, -1));
                }
                scat.close();
            }

            if (!packed_mode) {
                // Build expert-aligned tile table in parallel across experts.
                var build_tt = b.openFor(tid, e_dim, 256);
                {
                    const e = build_tt.iv;
                    const c = b.atomicLoad(count, e);
                    var has_rows = b.openIf(c.gt(0));
                    {
                        const row_start = offset.load(e);
                        const t0 = tile_off.load(e);
                        var mode_if = b.openIfElse(tile_bm.le(0), .{});
                        {
                            var in_b = b.openIf(t0.lt(max_tiles));
                            {
                                a.tile_table.store(t0, b.vec(.int4, .{ e, row_start, c, 0 }));
                                in_b.close();
                            }
                            mode_if.elseBranch();
                        }
                        {
                            const nt = c.add(tile_bm).sub(1).div(tile_bm);
                            var t_loop = b.openFor(0, nt, 1);
                            {
                                const t = t_loop.iv;
                                const idx = t0.add(t);
                                var in_b = b.openIf(idx.lt(max_tiles));
                                {
                                    const t_off = t.mul(tile_bm);
                                    const rows = b.min(tile_bm, c.sub(t_off));
                                    a.tile_table.store(idx, b.vec(.int4, .{ e, row_start.add(t_off), rows, 0 }));
                                    in_b.close();
                                }
                                t_loop.close();
                            }
                            mode_if.close();
                        }
                        has_rows.close();
                    }
                    build_tt.close();
                }

                // Mark unused trailing tile slots with expert_id = -1.
                const total_tiles = tile_off.load(e_dim);
                var pad_tt = b.openFor(total_tiles.add(tid), max_tiles, 256);
                {
                    a.tile_table.store(pad_tt.iv, b.vec(.int4, .{ -1, 0, 0, 0 }));
                    pad_tt.close();
                }
            }
        }
    };
}

pub const ArgsortTiles = Argsort(false);
pub const ArgsortPacked = Argsort(true);

/// Sums `down_out[num_tokens, topk, D]` (`float`) -> `out[num_tokens, D]` (`out_scalar`),
/// skipping invalid routes where `expert_ids[t * topk + k] < 0 || >= E`.
pub const ReduceTopK = struct {
    pub const Cfg = struct {
        out_scalar: Scalar,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "moe_reduce_topk",
        .inputs = &.{ "down_out", "expert_ids" },
        .outputs = &.{"out"},
        .constants = &.{"dims"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        switch (cfg.out_scalar) {
            inline .bfloat, .half, .float => |sc| try runSpecialized(sc, b),
            else => std.debug.panic("moe_reduce_topk: unsupported out_scalar {t}", .{cfg.out_scalar}),
        }
    }

    fn runSpecialized(comptime out_scalar: Scalar, b: *Builder) metal.FinishError!void {
        const out_type: Type = .{ .scalar = out_scalar };
        const a = try b.declareArgs(.{
            .down_out = .{ .buffer = .{ .type = .float, .const_ = true } },
            .expert_ids = .{ .buffer = .{ .type = .int, .const_ = true } },
            .out = .{ .buffer = .{ .type = out_type } },
            .dims = .{ .constant = .int4 },
            .gid = .{ .thread_position_in_grid = .uint3 },
        });

        const num_tokens = a.dims.x();
        const topk = a.dims.y();
        const d_dim = a.dims.z();
        const e_dim = a.dims.w();
        const t = a.gid.y().to(.int);
        const d0 = a.gid.x().to(.int).mul(4);

        b.returnIf(t.ge(num_tokens).bitOr(d0.ge(d_dim)));

        const t_u64 = t.to(.ulong);
        const topk_u64 = topk.to(.ulong);
        const d_u64 = d_dim.to(.ulong);
        const row_ids = a.expert_ids.add(t_u64.mul(topk_u64));

        const vec_ok = d0.add(4).le(d_dim).bitAnd(d_dim.bitAnd(3).eq(0));
        var if_vec = b.openIfElse(vec_ok, .{});
        {
            const acc = b.local(.float4, b.constant(.float4, 0.0));
            var k_loop = b.openFor(0, topk, 1);
            {
                const k = k_loop.iv;
                const e = row_ids.load(k);
                var valid = b.openIf(e.ge(0).bitAnd(e.lt(e_dim)));
                {
                    const idx = t_u64.mul(topk_u64).add(k.to(.ulong)).mul(d_u64).add(d0.to(.ulong));
                    acc.assign(acc.add(a.down_out.add(idx).to(.float4).load(0)));
                    valid.close();
                }
                k_loop.close();
            }
            const dst_off = t_u64.mul(d_u64).add(d0.to(.ulong));
            common.storeFloat4AsVec4(out_scalar, a.out, dst_off, acc.rvalue());
            if_vec.elseBranch();
        }
        {
            const max_c = b.min(4, d_dim.sub(d0));
            var c_loop = b.openFor(0, max_c, 1);
            {
                const c = c_loop.iv;
                const acc = b.local(.float, 0.0);
                var k_loop = b.openFor(0, topk, 1);
                {
                    const k = k_loop.iv;
                    const e = row_ids.load(k);
                    var valid = b.openIf(e.ge(0).bitAnd(e.lt(e_dim)));
                    {
                        const idx = t_u64.mul(topk_u64).add(k.to(.ulong)).mul(d_u64).add(d0.add(c).to(.ulong));
                        acc.assign(acc.add(a.down_out.load(idx)));
                        valid.close();
                    }
                    k_loop.close();
                }
                const dst_idx = t_u64.mul(d_u64).add(d0.add(c).to(.ulong));
                a.out.store(dst_idx, if (out_scalar == .float) acc.rvalue() else acc.rvalue().to(out_type));
                c_loop.close();
            }
            if_vec.close();
        }
    }
};

/// Pre-activates `gate_up` output `[R, 2*I or I]` -> `[R, I]` once per layer.
pub const Activate = struct {
    pub const Cfg = struct {
        act_scalar: Scalar,
        act: ActCfg,
        use_order: bool,
    };

    pub const Kernel = metal.Kernel(Cfg, .{
        .name = "moe_activate",
        .inputs = &.{ "gu_out", "expert_ids", "order", "route_weights", "gu_gscale" },
        .outputs = &.{"out"},
        .constants = &.{"p"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
        switch (cfg.act_scalar) {
            inline .bfloat, .half, .float => |sc| try runSpecialized(sc, b, cfg),
            else => std.debug.panic("moe_activate: unsupported act_scalar {t}", .{cfg.act_scalar}),
        }
    }

    fn runSpecialized(comptime act_scalar: Scalar, b: *Builder, cfg: Cfg) metal.FinishError!void {
        const act_type: Type = .{ .scalar = act_scalar };
        const a = try b.declareArgs(.{
            .gu_out = .{ .buffer = .{ .type = act_type, .const_ = true } },
            .expert_ids = .{ .buffer = .{ .type = .int, .const_ = true } },
            .order = .{ .buffer = .{ .type = .int, .const_ = true } },
            .route_weights = .{ .buffer = .{ .type = .float, .const_ = true } },
            .gu_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
            .out = .{ .buffer = .{ .type = act_type } },
            .p = .{ .constant_struct = common.MoeActParamsStruct },
            .gid = .{ .thread_position_in_grid = .uint3 },
        });

        const r_dim = a.p.field("r");
        const i_dim = a.p.field("i");
        const e_dim = a.p.field("e");
        const p0 = a.p.field("act_param0");
        const p1 = a.p.field("act_param1");

        const s = a.gid.y().to(.int);
        const col0 = a.gid.x().to(.int).mul(4);
        b.returnIf(s.ge(r_dim).bitOr(col0.ge(i_dim)));

        const orow = if (cfg.use_order) a.order.load(s) else s;
        const e = a.expert_ids.load(orow);
        const s_u64 = s.to(.ulong);
        const i_u64 = i_dim.to(.ulong);
        const dst = a.out.add(s_u64.mul(i_u64).add(col0.to(.ulong)));

        const vec_ok = col0.add(4).le(i_dim).bitAnd(i_dim.bitAnd(3).eq(0));

        var invalid = b.openIf(e.lt(0).bitOr(e.ge(e_dim)));
        {
            var if_vec = b.openIfElse(vec_ok, .{});
            {
                common.storeFloat4AsVec4(act_scalar, dst, 0, b.constant(.float4, 0.0));
                if_vec.elseBranch();
            }
            {
                const max_c = b.min(4, i_dim.sub(col0));
                var c_loop = b.openFor(0, max_c, 1);
                {
                    dst.store(c_loop.iv, b.constant(act_type, 0));
                    c_loop.close();
                }
                if_vec.close();
            }
            b.return_();
            invalid.close();
        }

        const gs_g, const gs_u = common.getGateUpGScales(b, cfg.act, a.gu_gscale, e);
        const rw = if (cfg.act.rw_mode == .before_down) a.route_weights.load(orow) else b.constant(.float, 1.0);
        const in_stride = if (cfg.act.kind.isGated()) i_u64.mul(@as(u64, 2)) else i_u64;
        const src = a.gu_out.add(s_u64.mul(in_stride));

        var if_vec = b.openIfElse(vec_ok, .{});
        {
            const g = common.loadVec4AsFloat4(act_scalar, src, col0);
            const u = if (cfg.act.kind.isGated())
                common.loadVec4AsFloat4(act_scalar, src, i_u64.add(col0.to(.ulong)))
            else
                b.constant(.float4, 0.0);
            const y = common.applyAct4(b, cfg.act, g, u, gs_g, gs_u, rw, p0, p1);
            common.storeFloat4AsVec4(act_scalar, dst, 0, y);
            if_vec.elseBranch();
        }
        {
            common.applyAct4Tail(b, act_scalar, cfg.act, src, dst, col0, i_dim, gs_g, gs_u, rw, p0, p1, false);
            if_vec.close();
        }
    }
};

test "routing kernels emit verified AIR" {
    const allocator = std.testing.allocator;
    {
        const ir = try ArgsortTiles.Kernel.emit(allocator, .{});
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "air.atomic") != null);
    }
    {
        const ir = try ArgsortPacked.Kernel.emit(allocator, .{});
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "air.atomic") != null);
    }
    inline for (.{ Scalar.bfloat, Scalar.half, Scalar.float }) |sc| {
        allocator.free(try ReduceTopK.Kernel.emit(allocator, .{ .out_scalar = sc }));
    }
    inline for (.{
        common.ActKind.none,
        common.ActKind.swiglu,
        common.ActKind.swiglu_step,
        common.ActKind.geglu_tanh,
        common.ActKind.capped_swiglu,
        common.ActKind.silu,
        common.ActKind.gelu,
        common.ActKind.relu,
        common.ActKind.relu2,
    }) |kind| {
        allocator.free(try Activate.Kernel.emit(allocator, .{
            .act_scalar = .bfloat,
            .act = .{
                .kind = kind,
                .has_limit = kind == .swiglu or kind == .swiglu_step,
                .has_bias = kind == .swiglu,
                .gu_gscale_mode = if (kind.isGated()) .per_expert_pair else .per_expert,
                .rw_mode = .before_down,
            },
            .use_order = true,
        }));
    }
}

//! MoE GEMV kernels:
//! - `UnsortedGemv` (`moe_gemv_unsorted`): per-route GEMV, routes in their original order.
//! - `DownReduceGemv` (`moe_gemv_down_reduce`): down projection fused with the activation and the top-k sum.
//! - `GroupedGemv` (`moe_gemv_grouped`): routes grouped by expert, two at a time.

const std = @import("std");

const zml = @import("zml/core");
const metal = zml.kernel.metal;
const Builder = metal.Builder;
const Scalar = metal.Scalar;
const Type = metal.Type;
const Value = metal.Value;

const common = @import("common.zig");
const ActCfg = common.ActCfg;
const Projection = common.Projection;
const QuantMode = common.QuantMode;

const kCOLS: usize = 4;

fn asFloat4(comptime keep_packed: bool, v: Value) Value {
    return if (keep_packed) v.to(.float4) else v;
}

const GemvCtx = struct {
    b: *Builder,
    mode: QuantMode,
    act_cfg: ActCfg,
    x: Value,
    w: Value,
    scale: Value,
    n0: Value,
    k_dim: Value,
    n_dim: Value,
    lane: Value,
    gs_g: Value,
    gs_u: Value,

    fn loadXVecs(self: GemvCtx, comptime act_scalar: Scalar, comptime k_rows: usize, comptime n_vec4: usize, x_row_off: [k_rows]Value, k: Value, rw_before: [k_rows]Value) [k_rows][n_vec4]Value {
        return self.loadXVecsAligned(act_scalar, k_rows, n_vec4, x_row_off, k, rw_before, true);
    }

    fn loadXVecsAligned(self: GemvCtx, comptime act_scalar: Scalar, comptime k_rows: usize, comptime n_vec4: usize, x_row_off: [k_rows]Value, k: Value, rw_before: [k_rows]Value, comptime aligned: bool) [k_rows][n_vec4]Value {
        const b = self.b;
        const is_16bit = (act_scalar == .bfloat or act_scalar == .half);
        const keep_packed = (k_rows > 1 and is_16bit);
        const vec4: Type = .vec(act_scalar, 4);
        const vec_align: u64 = if (aligned) vec4.alignment() else act_scalar.size();

        var xr: [k_rows][n_vec4]Value = undefined;
        inline for (0..k_rows) |r| {
            const xrow = self.x.add(x_row_off[r]);
            if (aligned and !self.act_cfg.hasInputTransform() and is_16bit and n_vec4 >= 2) {
                inline for (0..n_vec4 / 2) |p| {
                    const kp = if (p == 0) k else k.add(@as(i32, p * 8));
                    const h0, const h1 = common.splitUint4ToHalf4Pair(act_scalar, xrow.add(kp).to(.uint4).load(0));
                    xr[r][p * 2] = if (keep_packed) h0 else h0.to(.float4);
                    xr[r][p * 2 + 1] = if (keep_packed) h1 else h1.to(.float4);
                }
            } else {
                inline for (0..n_vec4) |v| {
                    const kv = if (v == 0) k else k.add(@as(i32, v * 4));
                    const xf = if (!self.act_cfg.hasInputTransform())
                        common.loadVec4AsFloat4Aligned(act_scalar, xrow, kv, vec_align)
                    else
                        common.loadAct4AtAligned(b, act_scalar, self.act_cfg, xrow, kv, self.k_dim, self.gs_g, self.gs_u, rw_before[r], vec_align);
                    xr[r][v] = if (keep_packed) xf.to(vec4) else xf;
                }
            }
        }
        return xr;
    }

    fn emitFp4Loop(self: GemvCtx, comptime act_scalar: Scalar, comptime k_rows: usize, comptime n_words: usize, x_row_off: [k_rows]Value, wcol: [kCOLS]Value, scol: [kCOLS]Value, rw_before: [k_rows]Value, acc: *[k_rows][kCOLS]Value) void {
        const b = self.b;
        const keep_packed = (k_rows > 1 and (act_scalar == .bfloat or act_scalar == .half));
        const elems: i32 = n_words * 8;
        var k_loop = b.openFor(self.lane.mul(elems), self.k_dim, 32 * elems);
        {
            const k = k_loop.iv;
            const xr = self.loadXVecs(act_scalar, k_rows, n_words * 2, x_row_off, k, rw_before);
            inline for (0..kCOLS) |c| {
                const q = wcol[c].add(k.shr(1)).to(if (n_words == 1) .uint else .uint2).load(0);
                var s: [k_rows]Value = undefined;
                inline for (0..n_words) |wi| {
                    const word = if (n_words == 1) q else q.at(@as(i32, wi));
                    const w0, const w1 = common.dec8E2m1Over16384(b, word);
                    inline for (0..k_rows) |r| {
                        const d = b.dot(w0, asFloat4(keep_packed, xr[r][wi * 2])).add(b.dot(w1, asFloat4(keep_packed, xr[r][wi * 2 + 1])));
                        s[r] = if (wi == 0) d else s[r].add(d);
                    }
                }
                const sc = switch (self.mode) {
                    .nvfp4 => common.decE4m3ScaleX2p22(b, scol[c].load(k.shr(4))),
                    .mxfp4 => common.decE8m0Scale(b, scol[c].load(k.shr(5)), 16384.0),
                    else => unreachable,
                };
                inline for (0..k_rows) |r| acc[r][c].assign(b.fma(sc, s[r], acc[r][c]));
            }
            k_loop.close();
        }
    }

    /// Computes a `kCOLS`-column dot product for 1 expert & `k_rows` (`1` or `2`) routes.
    fn expertBlock(self: GemvCtx, comptime act_scalar: Scalar, comptime k_rows: usize, e: Value, x_row_off: [k_rows]Value, rw_before: [k_rows]Value) [k_rows][kCOLS]Value {
        const b = self.b;
        const act_type: Type = .{ .scalar = act_scalar };
        const is_16bit = (act_scalar == .bfloat or act_scalar == .half);
        const keep_packed = (k_rows > 1 and is_16bit);

        var acc: [k_rows][kCOLS]Value = undefined;
        inline for (0..k_rows) |r| {
            inline for (0..kCOLS) |c| acc[r][c] = b.local(.float, 0.0);
        }

        const e_u64 = e.to(.ulong);
        const n_u64 = self.n_dim.to(.ulong);
        const k_u64 = self.k_dim.to(.ulong);

        switch (self.mode) {
            .none => {
                const w_typed = self.w.to(act_type);
                var wcol: [kCOLS]Value = undefined;
                inline for (0..kCOLS) |c| {
                    const n = b.min(self.n0.add(@as(i32, c)), self.n_dim.sub(1));
                    wcol[c] = w_typed.add(e_u64.mul(n_u64).add(n.to(.ulong)).mul(k_u64));
                }

                const n_vec4: usize = if (is_16bit) 2 else 1;
                const step: i32 = n_vec4 * 4;
                const k_vec_end = self.k_dim.bitAnd(~(step - 1));
                const vec4: Type = .vec(act_scalar, 4);
                const elem_align: u64 = act_scalar.size();
                var if_aligned = b.openIfElse(self.k_dim.bitAnd(step - 1).eq(0), .{});
                {
                    var k_loop = b.openFor(self.lane.mul(step), self.k_dim, 32 * step);
                    {
                        const k = k_loop.iv;
                        const xr = self.loadXVecs(act_scalar, k_rows, n_vec4, x_row_off, k, rw_before);
                        inline for (0..kCOLS) |c| {
                            if (is_16bit) {
                                const wh0, const wh1 = common.splitUint4ToHalf4Pair(act_scalar, wcol[c].add(k).to(.uint4).load(0));
                                const w0 = wh0.to(.float4);
                                const w1 = wh1.to(.float4);
                                inline for (0..k_rows) |r| {
                                    const d = b.dot(w0, asFloat4(keep_packed, xr[r][0])).add(b.dot(w1, asFloat4(keep_packed, xr[r][1])));
                                    acc[r][c].assign(acc[r][c].add(d));
                                }
                            } else {
                                const w0 = wcol[c].add(k).to(.float4).load(0);
                                inline for (0..k_rows) |r| acc[r][c].assign(acc[r][c].add(b.dot(w0, xr[r][0])));
                            }
                        }
                        k_loop.close();
                    }
                    if_aligned.elseBranch();
                }
                {
                    var k_loop = b.openFor(self.lane.mul(step), k_vec_end, 32 * step);
                    {
                        const k = k_loop.iv;
                        const xr = self.loadXVecsAligned(act_scalar, k_rows, n_vec4, x_row_off, k, rw_before, false);
                        inline for (0..kCOLS) |c| {
                            if (is_16bit) {
                                const w0 = wcol[c].add(k).to(vec4).loadAligned(0, elem_align).to(.float4);
                                const w1 = wcol[c].add(k.add(4)).to(vec4).loadAligned(0, elem_align).to(.float4);
                                inline for (0..k_rows) |r| {
                                    const d = b.dot(w0, asFloat4(keep_packed, xr[r][0])).add(b.dot(w1, asFloat4(keep_packed, xr[r][1])));
                                    acc[r][c].assign(acc[r][c].add(d));
                                }
                            } else {
                                const w0 = wcol[c].add(k).to(.float4).loadAligned(0, elem_align);
                                inline for (0..k_rows) |r| acc[r][c].assign(acc[r][c].add(b.dot(w0, xr[r][0])));
                            }
                        }
                        k_loop.close();
                    }
                    var tail_loop = b.openFor(k_vec_end.add(self.lane), self.k_dim, 32);
                    {
                        const k = tail_loop.iv;
                        var xv: [k_rows]Value = undefined;
                        inline for (0..k_rows) |r| xv[r] = common.loadAct1At(b, act_scalar, self.act_cfg, self.x.add(x_row_off[r]), k, self.k_dim, self.gs_g, self.gs_u, rw_before[r]);
                        inline for (0..kCOLS) |c| {
                            const w_raw = wcol[c].load(k);
                            const wv = if (act_scalar == .float) w_raw else w_raw.to(.float);
                            inline for (0..k_rows) |r| acc[r][c].assign(b.fma(wv, xv[r], acc[r][c]));
                        }
                        tail_loop.close();
                    }
                    if_aligned.close();
                }
            },

            .fp8_block128, .fp8_per_tensor, .mxfp8 => {
                const nb_u64 = self.n_dim.add(127).div(128).to(.ulong);
                const kb_u64 = self.k_dim.add(127).div(128).to(.ulong);
                const kg_u64 = self.k_dim.div(32).to(.ulong);

                var wcol: [kCOLS]Value = undefined;
                var scol_off: [kCOLS]Value = undefined;
                inline for (0..kCOLS) |c| {
                    const n = b.min(self.n0.add(@as(i32, c)), self.n_dim.sub(1));
                    const en = e_u64.mul(n_u64).add(n.to(.ulong));
                    wcol[c] = self.w.add(en.mul(k_u64));
                    switch (self.mode) {
                        .fp8_block128 => scol_off[c] = e_u64.mul(nb_u64).add(n.shr(7).to(.ulong)).mul(kb_u64),
                        .mxfp8 => scol_off[c] = en.mul(kg_u64),
                        .fp8_per_tensor => {},
                        else => unreachable,
                    }
                }

                const k_vec_end = self.k_dim.bitAnd(~@as(i32, 15));
                var if_aligned = b.openIfElse(self.k_dim.bitAnd(15).eq(0), .{});
                inline for (.{ true, false }) |aligned| {
                    var k_loop = b.openFor(self.lane.mul(16), if (aligned) self.k_dim else k_vec_end, 32 * 16);
                    {
                        const k = k_loop.iv;
                        const xr = self.loadXVecsAligned(act_scalar, k_rows, 4, x_row_off, k, rw_before, aligned);
                        inline for (0..kCOLS) |c| {
                            const q = if (aligned)
                                wcol[c].add(k).to(.uint4).load(0)
                            else
                                wcol[c].add(k).to(.uint4).loadAligned(0, 1);
                            var s: [k_rows]Value = undefined;
                            inline for (0..4) |sub| {
                                const wv = common.dec4E4m3Over256(b, q.at(@as(i32, sub)));
                                inline for (0..k_rows) |r| {
                                    const d = b.dot(wv, asFloat4(keep_packed, xr[r][sub]));
                                    s[r] = if (sub == 0) d else s[r].add(d);
                                }
                            }
                            switch (self.mode) {
                                .fp8_block128 => {
                                    const sc = common.loadF8Scale(self.act_cfg, self.scale, scol_off[c].add(k.shr(7).to(.ulong)));
                                    inline for (0..k_rows) |r| acc[r][c].assign(b.fma(sc, s[r], acc[r][c]));
                                },
                                .fp8_per_tensor => {
                                    inline for (0..k_rows) |r| acc[r][c].assign(acc[r][c].add(s[r]));
                                },
                                .mxfp8 => {
                                    const sc = common.decE8m0Scale(b, self.scale.load(scol_off[c].add(k.shr(5).to(.ulong))), 1.0);
                                    inline for (0..k_rows) |r| acc[r][c].assign(b.fma(sc, s[r], acc[r][c]));
                                },
                                else => unreachable,
                            }
                        }
                        k_loop.close();
                    }
                    if (aligned) {
                        if_aligned.elseBranch();
                    } else {
                        var tail_loop = b.openFor(k_vec_end.add(self.lane), self.k_dim, 32);
                        {
                            const k = tail_loop.iv;
                            var xv: [k_rows]Value = undefined;
                            inline for (0..k_rows) |r| xv[r] = common.loadAct1At(b, act_scalar, self.act_cfg, self.x.add(x_row_off[r]), k, self.k_dim, self.gs_g, self.gs_u, rw_before[r]);
                            inline for (0..kCOLS) |c| {
                                var v = common.dec1E4m3Over256(wcol[c].load(k));
                                switch (self.mode) {
                                    .fp8_block128 => v = v.mul(common.loadF8Scale(self.act_cfg, self.scale, scol_off[c].add(k.shr(7).to(.ulong)))),
                                    .mxfp8 => v = v.mul(common.decE8m0Scale(b, self.scale.load(scol_off[c].add(k.shr(5).to(.ulong))), 1.0)),
                                    .fp8_per_tensor => {},
                                    else => unreachable,
                                }
                                inline for (0..k_rows) |r| acc[r][c].assign(b.fma(v, xv[r], acc[r][c]));
                            }
                            tail_loop.close();
                        }
                        if_aligned.close();
                    }
                }

                const factor = if (self.mode == .fp8_per_tensor)
                    common.loadF8Scale(self.act_cfg, self.scale, e_u64).mul(256.0)
                else
                    b.constant(.float, 256.0);
                inline for (0..kCOLS) |c| {
                    inline for (0..k_rows) |r| acc[r][c].assign(acc[r][c].mul(factor));
                }
            },

            .nvfp4, .mxfp4 => {
                const kw = k_u64.div(@as(u64, 2));
                const kg = k_u64.div(@as(u64, if (self.mode == .nvfp4) 16 else 32));
                var wcol: [kCOLS]Value = undefined;
                var scol: [kCOLS]Value = undefined;
                inline for (0..kCOLS) |c| {
                    const n = b.min(self.n0.add(@as(i32, c)), self.n_dim.sub(1));
                    const en = e_u64.mul(n_u64).add(n.to(.ulong));
                    wcol[c] = self.w.add(en.mul(kw));
                    scol[c] = self.scale.add(en.mul(kg));
                }

                var if_non512 = b.openIfElse(self.k_dim.bitAnd(511).ne(0), .{});
                {
                    self.emitFp4Loop(act_scalar, k_rows, 1, x_row_off, wcol, scol, rw_before, &acc);
                    if_non512.elseBranch();
                }
                {
                    self.emitFp4Loop(act_scalar, k_rows, 2, x_row_off, wcol, scol, rw_before, &acc);
                    if_non512.close();
                }
            },
        }

        return acc;
    }
};

fn emitSimdSumStore(b: *Builder, comptime act_scalar: Scalar, f32_out: bool, out: Value, dst_row: Value, n0: Value, n_dim: Value, lane: Value, acc_row: [kCOLS]Value, out_scale: ?Value) void {
    const n_u64 = n_dim.to(.ulong);
    inline for (0..kCOLS) |c| {
        const c_i32: i32 = c;
        const sum = b.simdSum(acc_row[c].rvalue());
        const val = if (out_scale) |sc| sum.mul(sc) else sum;
        var owner = b.openIf(lane.eq(c_i32).bitAnd(n0.add(c_i32).lt(n_dim)));
        {
            common.storeOutElem(act_scalar, f32_out, out, dst_row.mul(n_u64).add(n0.add(c_i32).to(.ulong)), val);
            owner.close();
        }
    }
}

fn makeCtx(b: *Builder, mode: QuantMode, act_cfg: ActCfg, a: anytype, e: Value, n0: Value, k_dim: Value, n_dim: Value, lane: Value) GemvCtx {
    const gs_g, const gs_u = common.getGateUpGScales(b, act_cfg, a.gu_gscale, e);
    return .{
        .b = b,
        .mode = mode,
        .act_cfg = act_cfg,
        .x = a.x,
        .w = a.w,
        .scale = a.scale,
        .n0 = n0,
        .k_dim = k_dim,
        .n_dim = n_dim,
        .lane = lane,
        .gs_g = gs_g,
        .gs_u = gs_u,
    };
}

const GemvKind = enum { unsorted, down_reduce, grouped };

fn GemvKernel(comptime kind: GemvKind) type {
    const kernel_name = switch (kind) {
        .unsorted => "moe_gemv_unsorted",
        .down_reduce => "moe_gemv_down_reduce",
        .grouped => "moe_gemv_grouped",
    };

    return struct {
        pub const Cfg = struct {
            mode: QuantMode,
            act_scalar: Scalar,
            act: ActCfg,
            /// `moe_gemv_down_reduce` is always `.down`.
            proj: Projection,
        };

        pub const Kernel = metal.Kernel(Cfg, .{
            .name = kernel_name,
            .inputs = if (kind == .grouped)
                &.{ "x", "w", "scale", "order", "tile_table", "route_weights", "gu_gscale", "dn_gscale" }
            else
                &.{ "x", "w", "scale", "expert_ids", "route_weights", "gu_gscale", "dn_gscale" },
            .outputs = &.{"out"},
            .constants = &.{"p"},
            .run = run,
        });

        fn run(b: *Builder, cfg: Cfg) metal.FinishError!void {
            switch (cfg.act_scalar) {
                inline .bfloat, .half, .float => |sc| try runSpecialized(sc, b, cfg),
                else => std.debug.panic("{s}: unsupported act_scalar {t}", .{ kernel_name, cfg.act_scalar }),
            }
        }

        fn emitGroupedRows(comptime act_scalar: Scalar, comptime k_rows: usize, ctx: GemvCtx, proj: Projection, a: anytype, e: Value, start: Value, base: Value, x_stride: Value, dn_gs: Value) void {
            const b = ctx.b;
            const topk = a.p.field("topk");

            var x_off: [k_rows]Value = undefined;
            var orig_r: [k_rows]Value = undefined;
            var rw_b: [k_rows]Value = undefined;
            var rw_a: [k_rows]Value = undefined;
            inline for (0..k_rows) |r| {
                const s = if (r == 0) start.add(base) else start.add(base).add(@as(i32, r));
                const orow = a.order.load(s);
                orig_r[r] = orow;
                x_off[r] = (if (proj == .gate_up) orow.div(topk) else s).to(.ulong).mul(x_stride);
                rw_b[r] = if (ctx.act_cfg.rw == .before_down) a.route_weights.load(orow) else b.constant(.float, 1.0);
                rw_a[r] = if (ctx.act_cfg.rw == .after_down) a.route_weights.load(orow) else b.constant(.float, 1.0);
            }

            const acc = ctx.expertBlock(act_scalar, k_rows, e, x_off, rw_b);
            inline for (0..k_rows) |r| {
                const s = if (r == 0) start.add(base) else start.add(base).add(@as(i32, r));
                const dst_row = (if (proj == .down) orig_r[r] else s).to(.ulong);
                const out_scale = if (ctx.act_cfg.rw == .after_down) dn_gs.mul(rw_a[r]) else dn_gs;
                emitSimdSumStore(b, act_scalar, proj == .down, a.out, dst_row, ctx.n0, ctx.n_dim, ctx.lane, acc[r], out_scale);
            }
        }

        fn runSpecialized(comptime act_scalar: Scalar, b: *Builder, cfg: Cfg) metal.FinishError!void {
            const act_type: Type = .{ .scalar = act_scalar };
            const f32_out = kind != .down_reduce and cfg.proj == .down;
            const out_type: Type = if (f32_out) .float else act_type;
            const a = if (kind == .grouped) try b.declareArgs(.{
                .x = .{ .buffer = .{ .type = act_type, .const_ = true } },
                .w = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .scale = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .order = .{ .buffer = .{ .type = .int, .const_ = true } },
                .tile_table = .{ .buffer = .{ .type = .int4, .const_ = true } },
                .route_weights = .{ .buffer = .{ .type = .float, .const_ = true } },
                .gu_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .dn_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .out = .{ .buffer = .{ .type = out_type } },
                .p = .{ .constant_struct = common.MoeKernelParamsStruct },
                .tgid = .{ .threadgroup_position_in_grid = .uint3 },
                .lane = .{ .thread_index_in_simdgroup = .uint },
                .sgid = .{ .simdgroup_index_in_threadgroup = .uint },
                .nsg = .{ .simdgroups_per_threadgroup = .uint },
            }) else try b.declareArgs(.{
                .x = .{ .buffer = .{ .type = act_type, .const_ = true } },
                .w = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .scale = .{ .buffer = .{ .type = .uchar, .const_ = true } },
                .expert_ids = .{ .buffer = .{ .type = .int, .const_ = true } },
                .route_weights = .{ .buffer = .{ .type = .float, .const_ = true } },
                .gu_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .dn_gscale = .{ .buffer = .{ .type = .float, .const_ = true } },
                .out = .{ .buffer = .{ .type = out_type } },
                .p = .{ .constant_struct = common.MoeKernelParamsStruct },
                .tgid = .{ .threadgroup_position_in_grid = .uint3 },
                .lane = .{ .thread_index_in_simdgroup = .uint },
                .sgid = .{ .simdgroup_index_in_threadgroup = .uint },
                .nsg = .{ .simdgroups_per_threadgroup = .uint },
            });

            const k_dim = a.p.field("k");
            const n_dim = a.p.field("n");
            const e_dim = a.p.field("e");
            const lane = a.lane.to(.int);
            const n0 = a.tgid.x().to(.int).mul(a.nsg.to(.int)).add(a.sgid.to(.int)).mul(@as(i32, kCOLS));
            const k_u64 = k_dim.to(.ulong);
            const x_stride = if (cfg.act.isGated()) k_u64.mul(@as(u64, 2)) else k_u64;

            switch (kind) {
                .unsorted => {
                    const ri = a.tgid.y().to(.int);
                    b.returnIf(ri.ge(a.p.field("r")).bitOr(n0.ge(n_dim)));
                    const e = a.expert_ids.load(ri);
                    var invalid = b.openIf(e.lt(0).bitOr(e.ge(e_dim)));
                    {
                        var in_b = b.openIf(lane.lt(@as(i32, kCOLS)).bitAnd(n0.add(lane).lt(n_dim)));
                        {
                            common.storeOutElem(act_scalar, f32_out, a.out, ri.to(.ulong).mul(n_dim.to(.ulong)).add(n0.add(lane).to(.ulong)), b.constant(.float, 0.0));
                            in_b.close();
                        }
                        b.return_();
                        invalid.close();
                    }
                    const x_row_idx = (if (cfg.proj == .gate_up) ri.div(a.p.field("topk")) else ri).to(.ulong);
                    const rw_b = if (cfg.act.rw == .before_down) a.route_weights.load(ri) else b.constant(.float, 1.0);
                    const acc = makeCtx(b, cfg.mode, cfg.act, a, e, n0, k_dim, n_dim, lane).expertBlock(act_scalar, 1, e, .{x_row_idx.mul(x_stride)}, .{rw_b});
                    var out_scale = common.getDownGScale(b, cfg.act, a.dn_gscale, e);
                    if (cfg.act.rw == .after_down) out_scale = out_scale.mul(a.route_weights.load(ri));
                    emitSimdSumStore(b, act_scalar, f32_out, a.out, ri.to(.ulong), n0, n_dim, lane, acc[0], out_scale);
                },
                .down_reduce => {
                    const t = a.tgid.y().to(.int);
                    const topk = a.p.field("topk");
                    b.returnIf(t.ge(a.p.field("num_tokens")).bitOr(n0.ge(n_dim)));
                    var total_acc: [kCOLS]Value = undefined;
                    inline for (0..kCOLS) |c| total_acc[c] = b.local(.float, 0.0);

                    const r_base = t.mul(topk);
                    var ti_loop = b.openFor(0, topk, 1);
                    {
                        const ri = r_base.add(ti_loop.iv);
                        const e = a.expert_ids.load(ri);
                        var valid = b.openIf(e.ge(0).bitAnd(e.lt(e_dim)));
                        {
                            const rw_b = if (cfg.act.rw == .before_down) a.route_weights.load(ri) else b.constant(.float, 1.0);
                            const acc = makeCtx(b, cfg.mode, cfg.act, a, e, n0, k_dim, n_dim, lane).expertBlock(act_scalar, 1, e, .{ri.to(.ulong).mul(x_stride)}, .{rw_b});
                            var out_scale = common.getDownGScale(b, cfg.act, a.dn_gscale, e);
                            if (cfg.act.rw == .after_down) out_scale = out_scale.mul(a.route_weights.load(ri));
                            inline for (0..kCOLS) |c| total_acc[c].assign(b.fma(acc[0][c], out_scale, total_acc[c]));
                            valid.close();
                        }
                        ti_loop.close();
                    }
                    emitSimdSumStore(b, act_scalar, false, a.out, t.to(.ulong), n0, n_dim, lane, total_acc, null);
                },
                .grouped => {
                    const span = a.tile_table.load(a.tgid.y());
                    const e = span.x();
                    const start = span.y();
                    const count = span.z();
                    b.returnIf(e.lt(0).bitOr(e.ge(e_dim)).bitOr(count.le(0)).bitOr(n0.ge(n_dim)));
                    const dn_gs = common.getDownGScale(b, cfg.act, a.dn_gscale, e);
                    const ctx = makeCtx(b, cfg.mode, cfg.act, a, e, n0, k_dim, n_dim, lane);

                    const base = b.local(.int, 0);
                    var pair_loop = b.openLoop(.{});
                    {
                        pair_loop.body(base.add(2).le(count));
                        emitGroupedRows(act_scalar, 2, ctx, cfg.proj, a, e, start, base, x_stride, dn_gs);
                        pair_loop.next();
                        base.assign(base.add(2));
                        pair_loop.close();
                    }
                    var tail = b.openIf(base.lt(count));
                    {
                        emitGroupedRows(act_scalar, 1, ctx, cfg.proj, a, e, start, base, x_stride, dn_gs);
                        tail.close();
                    }
                },
            }
        }
    };
}

pub const UnsortedGemv = GemvKernel(.unsorted);
pub const DownReduceGemv = GemvKernel(.down_reduce);
pub const GroupedGemv = GemvKernel(.grouped);

test "gemv kernels emit verified AIR across all formats" {
    const allocator = std.testing.allocator;
    inline for (.{
        .{ QuantMode.none, Scalar.bfloat },
        .{ QuantMode.none, Scalar.half },
        .{ QuantMode.none, Scalar.float },
        .{ QuantMode.fp8_block128, Scalar.bfloat },
        .{ QuantMode.fp8_per_tensor, Scalar.bfloat },
        .{ QuantMode.mxfp8, Scalar.bfloat },
        .{ QuantMode.mxfp4, Scalar.bfloat },
        .{ QuantMode.nvfp4, Scalar.bfloat },
    }) |entry| {
        const mode, const act_scalar = entry;
        allocator.free(try UnsortedGemv.Kernel.emit(allocator, .{ .mode = mode, .act_scalar = act_scalar, .act = .{ .activation = .{ .swiglu = .{ .limit = 7 } }, .rw = .after_down }, .proj = .down }));
        allocator.free(try DownReduceGemv.Kernel.emit(allocator, .{ .mode = mode, .act_scalar = act_scalar, .act = .{ .activation = .geglu_tanh, .rw = .before_down }, .proj = .down }));
        allocator.free(try GroupedGemv.Kernel.emit(allocator, .{ .mode = mode, .act_scalar = act_scalar, .act = .{ .rw = .after_down }, .proj = .down }));
    }
}

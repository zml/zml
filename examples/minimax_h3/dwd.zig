//! Replicated Pi-H3 DWD pixel head, independent of the original tiled VAE.
//! Based on LakonLab@2ee2b334374ec91b7cee371a85a524bf4ba644d3,
//! sol_h3/{model,sol_h3}.py and autoencoders/color_encoders.py (Apache-2.0),
//! Copyright (c) 2026 Hansheng Chen; upstream Sol-H3-VAE@6a8a33f.

const std = @import("std");
const zml = @import("zml");
const ops = @import("ops.zig");
const config = @import("config.zig");
const dwd_plan = @import("dwd_plan.zig");

const Tensor = zml.Tensor;
const Grid = dwd_plan.Grid;
const View = zml.io.TensorStore.View;
const width = 2048;
const feature_width = 5376;
const heads = 32;
const hd = 64;
const eps = 1e-5;
const patch = 16;
const layers = 8;

fn parameter(store: View, name: []const u8, tags: anytype, dims: []const i64) !Tensor {
    const shape = store.getShape(name) orelse return error.MissingDwdWeight;
    if (shape.dtype() != .f16 or !std.mem.eql(i64, shape.dims(), dims))
        return error.InvalidDwdWeight;
    return store.createTensor(name, tags, .replicated, .{});
}

fn expandGrid(x: Tensor, grid: Grid, dim: i64) Tensor {
    // The four projected subvectors are (dy,dx), not a contiguous raster
    // run of four: each input patch becomes a 2x2 tile in the expanded grid.
    return x.reshape(.{ .t = grid.t, .y = grid.h / 2, .x = grid.w / 2, .dy = 2, .dx = 2, .d = dim })
        .transpose(.{ .t, .y, .dy, .x, .dx, .d })
        .reshape(.{ .s = grid.videoRows(), .d = dim });
}

const Expand = struct {
    proj: zml.nn.Linear,
    registers: Tensor,

    const Input = struct { model: Expand, features: Tensor, grid: Grid };
    const Output = struct { hidden: Tensor };

    fn forward(input: Input) Output {
        const projected = ops.bf16Linear(input.model.proj, input.features).rename(.{ .dout = .d });
        const video = expandGrid(projected, input.grid, width);
        const regs = input.model.registers.convert(.bf16).reshape(.{ .r = 4, .d = width });
        const one_group = Tensor.concatenate(&.{ regs, Tensor.zeroes(.init(.{ .r = 1, .d = width }, .bf16)) }, .r);
        const globals = one_group.broad(.init(.{ .g = input.grid.groups(), .r = dwd_plan.globals, .d = width }, .bf16))
            .reshape(.{ .s = input.grid.groups() * dwd_plan.globals, .d = width });
        return .{ .hidden = Tensor.concatenate(&.{ video, globals }, .s) };
    }
};

fn rms(x: Tensor, weight: Tensor) Tensor {
    const normed = zml.nn.rmsNorm(x.convert(.f32), .d, eps);
    return normed.mul(weight.convert(.f32).broad(normed.shape())).convert(.bf16);
}

const Qkv = struct { q: Tensor, k: Tensor, v: Tensor };

fn splitQkv(projected: Tensor, h: i64, d: i64) Qkv {
    // The head is OUTSIDE the q/k/v triplet in the fused projection.
    const x = projected.splitAxis(.d, .{ .h = h, .part = 3, .hd = d });
    return .{ .q = x.slice(.part, .single(0)), .k = x.slice(.part, .single(1)), .v = x.slice(.part, .single(2)) };
}

const Rotary = struct { cos: Tensor, sin: Tensor };

fn localAngles(comptime axis: @EnumLiteral(), n: usize, cycle: i32, shift: i32, inv: Tensor) Tensor {
    const id = Tensor.arange(.{ .end = @intCast(n) }, .i32).withTags(.{axis}).addConstant(shift).remainderConst(cycle);
    const pos = id.convert(.f32).addConstant(0.5).divByConst(@as(f32, @floatFromInt(cycle))).scale(2).addConstant(-1);
    return pos.scale(2.0 * std.math.pi).outer(inv);
}

fn rotary(grid: Grid, shifted: bool) Rotary {
    const exponent = Tensor.arange(.{ .end = 8 }, .f32).withTags(.{.f}).scale(0.125);
    const inv = Tensor.scalar(1, .f32).div(Tensor.scalar(100, .f32).pow(exponent));
    const st: i32 = if (shifted) 2 else 0;
    const sp: i32 = if (shifted) 8 else 0;
    const shape: zml.Shape = .init(.{ .t = grid.t, .y = grid.h, .x = grid.w, .f = 8 }, .f32);
    const half = Tensor.concatenate(&.{
        localAngles(.t, grid.t, 5, st, inv).broad(shape),
        localAngles(.y, grid.h, 16, sp, inv).broad(shape),
        localAngles(.x, grid.w, 16, sp, inv).broad(shape),
    }, .f).reshape(.{ .s = grid.videoRows(), .f = 24 });
    // ops.applyRotary consumes duplicated sin/cos halves for a 48-of-64 prefix.
    const angle = Tensor.concatenate(&.{ half, half }, .f);
    return .{ .cos = angle.cos().convert(.bf16), .sin = angle.sin().convert(.bf16) };
}

fn rotateVideo(x: Tensor, pe: Rotary) Tensor {
    const n = pe.cos.dim(.s);
    const v = ops.applyRotary(x.slice(.s, .{ .end = n }), pe.cos, pe.sin);
    return Tensor.concatenate(&.{ v, x.slice(.s, .{ .start = n }) }, .s);
}

// Each DWD row is queried exactly once. Invert the bucket order to restore
// the video rows followed by the global rows without a scatter loop.
fn restoreQueryOrder(attended: Tensor, plans: [2][]const dwd_plan.Bucket) Tensor {
    const inverse = zml.Compiler.current().alloc(i32, @intCast(attended.dim(.row)));
    var offset: usize = 0;
    for (plans) |buckets| {
        for (buckets) |bucket| {
            for (bucket.q.items, offset..) |canonical, grouped| inverse[@intCast(canonical)] = @intCast(grouped);
            offset += bucket.q.items.len;
        }
    }
    std.debug.assert(offset == inverse.len);
    const order = Tensor.constantTensor(.init(.{ .s = inverse.len }, .i32), std.mem.sliceAsBytes(inverse));
    return attended.gather(.{ .row = order }, .{});
}

fn groupedAttention(qkv: Qkv, plans: [2][]const dwd_plan.Bucket, backend: zml.attention.Backend) Tensor {
    const compiler = zml.Compiler.current();
    var chunks: std.ArrayList(Tensor) = .empty;
    // CuTe can write each bucket directly. Large scatters lower to unsupported
    // partitioned while loops on Furiosa.
    var scattered: ?Tensor = if (compiler.platform.target == .furiosa) null else Tensor.zeroes(qkv.q.shape());
    const replicated: zml.attention.Partitioning = .{
        .in_specs = .{ .q = .replicated, .k = .replicated, .v = .replicated },
        .out_specs = .replicated,
    };
    for (plans) |buckets| {
        for (buckets) |b| {
            const count = b.q.items.len / b.nq;
            // Bound each gathered K or V to ~64 MiB in BF16 at the native width,
            // except when a single global-query sequence itself exceeds that bound.
            const limit = @max(1, 16384 / b.nk);
            var i: usize = 0;
            while (i < count) {
                const batch = @min(limit, count - i);
                const qs = b.q.items[i * b.nq ..][0 .. batch * b.nq];
                const ks = b.k.items[i * b.nk ..][0 .. batch * b.nk];
                const qi = Tensor.constantTensor(.init(.{ .b = batch, .q = b.nq }, .i32), std.mem.sliceAsBytes(qs));
                const ki = Tensor.constantTensor(.init(.{ .b = batch, .k = b.nk }, .i32), std.mem.sliceAsBytes(ks));
                const values = zml.attention.attentionOpts(
                    qkv.q.gather(.{ .s = qi }, .{}),
                    qkv.k.gather(.{ .s = ki }, .{}),
                    qkv.v.gather(.{ .s = ki }, .{}),
                    Tensor.scalar(0, .i32),
                    .init(.fromBackend(backend)),
                    .init(.fromBackend(backend)),
                    .{ .causal = false },
                    compiler.mesh(.model),
                    replicated,
                );
                if (scattered) |out| {
                    scattered = out.scatterSlices(.{ .s = qi }, values, .{
                        .indices_are_unique = true,
                        .update_fn = Tensor.ScatterOpts.override,
                    });
                } else {
                    // TCC needs the partial output tiles materialized separately before concatenation.
                    const chunk = values.optimizationBarrier().merge(.{ .row = .{ .b, .q } });
                    chunks.append(compiler.arena.allocator(), chunk) catch compiler.abortOOM();
                }
                i += batch;
            }
        }
    }
    return scattered orelse restoreQueryOrder(Tensor.concatenate(chunks.items, .row), plans);
}

fn swiglu(x: Tensor) Tensor {
    const gate, const up = x.chunkExact(.d, 2);
    // LakonLab's CUDA silu_mul_ uses FP32 intermediates and a single BF16 store.
    return gate.convert(.f32).silu().mul(up.convert(.f32)).convert(.bf16);
}

const Block = struct {
    norm1: Tensor,
    qkv: zml.nn.Linear,
    attn_out: zml.nn.Linear,
    scale1: Tensor,
    norm2: Tensor,
    w1: zml.nn.Linear,
    w2: zml.nn.Linear,
    scale2: Tensor,

    const Input = struct {
        model: Block,
        hidden: Tensor,
        grid: Grid,
        shifted: bool,
        windows: []const dwd_plan.Bucket,
        global: []const dwd_plan.Bucket,
        backend: zml.attention.Backend,
    };
    const Output = struct { hidden: Tensor };

    fn init(p: View) !Block {
        return .{
            .norm1 = try parameter(p, "norm1.weight", .{.d}, &.{width}),
            .qkv = ops.linear(p, "attn.to_qkv.weight", "attn.to_qkv.bias", .replicated, .{}),
            .attn_out = ops.linear(p, "attn.to_out.weight", "attn.to_out.bias", .replicated, .{}),
            .scale1 = try parameter(p, "scale1", .{.d}, &.{width}),
            .norm2 = try parameter(p, "norm2.weight", .{.d}, &.{width}),
            .w1 = ops.linear(p, "ff.w1.weight", "ff.w1.bias", .replicated, .{}),
            .w2 = ops.linear(p, "ff.w2.weight", "ff.w2.bias", .replicated, .{}),
            .scale2 = try parameter(p, "scale2", .{.d}, &.{width}),
        };
    }

    fn forward(in: Input) Output {
        const m = in.model;
        var p = splitQkv(ops.bf16Linear(m.qkv, rms(in.hidden, m.norm1)).rename(.{ .dout = .d }), heads, hd);
        const pe = rotary(in.grid, in.shifted);
        p.q = rotateVideo(zml.nn.rmsNorm(p.q, .hd, eps), pe);
        p.k = rotateVideo(zml.nn.rmsNorm(p.k, .hd, eps), pe);
        const all = groupedAttention(p, .{ in.global, in.windows }, in.backend).merge(.{ .d = .{ .h, .hd } });
        const attn = ops.bf16Linear(m.attn_out, all).rename(.{ .dout = .d });
        const x = in.hidden.add(attn.mul(m.scale1.convert(.bf16).broad(attn.shape())));
        const gated = feedForwardGate(m.w1, rms(x, m.norm2));
        const ff = ops.bf16Linear(m.w2, gated).rename(.{ .dout = .d });
        return .{ .hidden = x.add(ff.mul(m.scale2.convert(.bf16).broad(ff.shape()))).reuseBuffer(in.hidden) };
    }

    const gateTileRows = 6144;

    fn feedForwardGate(layer: zml.nn.Linear, x: Tensor) Tensor {
        const rows = x.dim(.s);
        const compiler = zml.Compiler.current();
        if (compiler.platform.target != .furiosa or rows <= gateTileRows) return gateRows(layer, x);

        // Sixteen 384-row projection batches limit the 16,384-wide FP32 result to 384 MiB per tile.
        const count = std.math.divCeil(i64, rows, gateTileRows) catch unreachable;
        const tiles = compiler.alloc(Tensor, @intCast(count));
        for (tiles, 0..) |*tile, i| {
            const start: i64 = @intCast(i * gateTileRows);
            const slice = x.slice(.s, .{ .start = start, .end = @min(start + gateTileRows, rows) });
            tile.* = gateRows(layer, slice).optimizationBarrier();
        }
        return Tensor.concatenate(tiles, .s);
    }

    fn gateRows(layer: zml.nn.Linear, x: Tensor) Tensor {
        return swiglu(ops.bf16Linear(layer, x).rename(.{ .dout = .d }));
    }
};

fn unpatch(projected: Tensor, temporal: i64, spatial: i64) Tensor {
    // Channel precedes temporal subframe in each checkpoint projection.
    return projected.splitAxis(.d, .{ .c = 3, .u = temporal, .dy = spatial, .dx = spatial })
        .transpose(.{ .c, .g, .l, .u, .y, .dy, .x, .dx })
        .merge(.{ .f = .{ .l, .u }, .h = .{ .y, .dy }, .w = .{ .x, .dx } });
}

fn rgb01(x: Tensor) Tensor {
    const y = ops.denorm(x.convert(.f32), &.{ -0.03, -0.088, -0.188 }, &.{ 0.458, 0.448, 0.45 });
    return y.clamp(Tensor.scalar(-1, .f32), Tensor.scalar(1, .f32)).addConstant(1).scale(0.5);
}

const Finish = struct {
    weight: Tensor,
    bias: Tensor,
    first: zml.nn.Linear,
    rest: zml.nn.Linear,

    const Input = struct { model: Finish, hidden: Tensor, grid: Grid };
    const Output = struct { rgb: Tensor };

    fn project(m: Finish, x: Tensor, grid: Grid, n: usize, t: usize) Tensor {
        const compiler = zml.Compiler.current();
        if (n == 1 or compiler.platform.target != .furiosa) return m.projectGroups(x, grid, n, t);

        // Each temporal group produces independent frames. Materialize its pixels
        // so TCC can schedule the tiled projections separately for each group.
        const frames = compiler.alloc(Tensor, n);
        for (frames, 0..) |*out, i| {
            const latents = x.slice(.t, .{ .start = @intCast(i * t), .end = @intCast((i + 1) * t) });
            out.* = m.projectGroups(latents, grid, 1, t).optimizationBarrier();
        }
        return Tensor.concatenate(frames, .f);
    }

    fn projectGroups(m: Finish, x: Tensor, grid: Grid, n: usize, t: usize) Tensor {
        const groups = x.reshape(.{ .g = n, .l = t, .y = grid.h, .x = grid.w, .d = width });
        // TCC needs the first-frame slice in DRAM before its BF16-to-FP32 conversion.
        const first_rows = groups.slice(.l, .{ .end = 1 });
        const first_input = if (n == 1 and zml.Compiler.current().platform.target == .furiosa) first_rows.optimizationBarrier() else first_rows;
        const first = unpatch(ops.bf16Linear(m.first, first_input).rename(.{ .dout = .d }), 1, patch);
        const frames = if (t == 1) first else Tensor.concatenate(&.{ first, unpatch(ops.bf16Linear(m.rest, groups.slice(.l, .{ .start = 1 })).rename(.{ .dout = .d }), 4, patch) }, .f);
        return frames.reshape(.{ .c = 3, .f = n * (4 * t - 3), .h = grid.h * patch, .w = grid.w * patch });
    }

    fn forward(in: Input) Output {
        const m = in.model;
        const grid = in.grid;
        const v = in.hidden.slice(.s, .{ .end = @intCast(grid.videoRows()) });
        const normed = zml.nn.normalizeVariance(v.convert(.f32), eps)
            .mul(m.weight.convert(.f32).broad(v.shape()))
            .add(m.bias.convert(.f32).broad(v.shape())).convert(.bf16);
        const x = normed.reshape(.{ .t = grid.t, .y = grid.h, .x = grid.w, .d = width });
        const n = grid.t / dwd_plan.period;
        const tail = grid.t % dwd_plan.period;
        const boundary: i64 = @intCast(n * dwd_plan.period);
        const full = if (n > 0) m.project(x.slice(.t, .{ .end = boundary }), grid, n, dwd_plan.period) else null;
        const pixels = if (tail > 0) blk: {
            const end = m.project(x.slice(.t, .{ .start = boundary }), grid, 1, tail);
            break :blk if (full) |a| Tensor.concatenate(&.{ a, end }, .f) else end;
        } else full.?;
        return .{ .rgb = rgb01(pixels) };
    }
};

const Compiled = struct {
    grid: Grid,
    expand: zml.FnExe(Expand.forward),
    blocks: [2]zml.FnExe(Block.forward),
    finish: zml.FnExe(Finish.forward),

    fn deinit(c: *Compiled) void {
        c.expand.deinit();
        for (&c.blocks) |*e| e.deinit();
        c.finish.deinit();
    }
};

pub const Dwd = struct {
    expand: Expand,
    blocks: [layers]Block,
    finish: Finish,
    compiled: ?Compiled = null,

    pub fn init(store: View) !Dwd {
        const p = store.withPrefix("dwd_pixel_refiner");
        var blocks: [layers]Block = undefined;
        for (&blocks, 0..) |*b, i| b.* = try Block.init(p.withPrefix("blocks").withLayer(i));
        return .{
            .expand = .{
                .proj = ops.linear(p, "feature_expand.weight", "feature_expand.bias", .replicated, .{}),
                .registers = try parameter(p, "register_tokens", .{ .b, .r, .d }, &.{ 1, 4, width }),
            },
            .blocks = blocks,
            .finish = .{
                .weight = try parameter(p, "norm_out.weight", .{.d}, &.{width}),
                .bias = try parameter(p, "norm_out.bias", .{.d}, &.{width}),
                .first = ops.linear(p, "first_frame_proj_out.weight", "first_frame_proj_out.bias", .replicated, .{}),
                .rest = ops.linear(p, "proj_out.weight", "proj_out.bias", .replicated, .{}),
            },
        };
    }

    pub fn deinit(self: *Dwd) void {
        if (self.compiled) |*c| c.deinit();
        self.compiled = null;
    }

    pub fn compile(self: *Dwd, run: *const ops.Run, geo: config.Geometry) !void {
        return self.compileBackend(run, geo, try ops.piAttentionBackend(run.platform));
    }

    fn compileBackend(self: *Dwd, run: *const ops.Run, geo: config.Geometry, backend: zml.attention.Backend) !void {
        const grid: Grid = .{ .t = geo.latent_t, .h = geo.latent_h, .w = geo.latent_w };
        if (grid.t == 0 or grid.h == 0 or grid.w == 0 or grid.h % 2 != 0 or grid.w % 2 != 0 or
            grid.h * patch != geo.pixel_h or grid.w * patch != geo.pixel_w or
            grid.frames() != geo.frames or grid.videoRows() / 4 != geo.video_tokens) return error.InvalidDwdGeometry;
        const a = run.allocator;
        const hidden: Tensor = .init(.{ .s = grid.rows(), .d = width }, .bf16);
        const expand = try zml.FnExe(Expand.forward).compile(a, run.io, run.platform, .{
            .meshes = &run.mesh,
            .program_name = "pi_h3_dwd_expand",
        }, .{.{ .model = self.expand, .features = .init(.{ .b = 1, .s = geo.video_tokens, .d = feature_width }, .bf16), .grid = grid }});
        errdefer expand.deinit();
        // Canonical row arrays are embedded as compile-time constants. Only two
        // block executables survive compilation, independent of the eight weight sets.
        var global = try dwd_plan.Plan.global(a, grid);
        defer global.deinit(a);
        var blocks: [2]zml.FnExe(Block.forward) = undefined;
        var done: usize = 0;
        errdefer for (blocks[0..done]) |*e| e.deinit();
        for (&blocks, 0..) |*exe, i| {
            const shifted = i != 0;
            var plan = try dwd_plan.Plan.windows(a, grid, shifted);
            defer plan.deinit(a);
            exe.* = try zml.FnExe(Block.forward).compile(a, run.io, run.platform, .{
                .meshes = &run.mesh,
                .program_name = if (shifted) "pi_h3_dwd_odd" else "pi_h3_dwd_even",
            }, .{.{
                .model = self.blocks[i],
                .hidden = hidden,
                .grid = grid,
                .shifted = shifted,
                .windows = plan.buckets.items,
                .global = global.buckets.items,
                .backend = backend,
            }});
            done += 1;
        }
        const finish = try zml.FnExe(Finish.forward).compile(a, run.io, run.platform, .{
            .meshes = &run.mesh,
            .program_name = "pi_h3_dwd_pixels",
        }, .{.{ .model = self.finish, .hidden = hidden, .grid = grid }});
        self.compiled = .{ .grid = grid, .expand = expand, .blocks = blocks, .finish = finish };
    }

    /// Borrow replicated [1,T*h*w,5376] final-evaluation video features.
    /// Return caller-owned, FP32 planar RGB (C,F,H,W), ready for writeOutputs.
    pub fn decode(self: *const Dwd, run: *const ops.Run, store: *zml.io.TensorStore, features: zml.Buffer) ![]f32 {
        const c = if (self.compiled) |*v| v else return error.NotCompiled;
        const a = run.allocator;
        if (features.shape().dtype() != .bf16 or
            !std.mem.eql(i64, features.shape().dims(), &.{ 1, @intCast(c.grid.videoRows() / 4), feature_width }))
            return error.InvalidDwdFeatures;

        var loader: zml.io.Loader = try .init(a, run.platform, ops.loader_opts);
        defer loader.deinit();
        var hidden: zml.Buffer = undefined;
        {
            var model = try ops.load(run, store, Expand, &self.expand, &loader);
            defer zml.Buffer.deinitAll(Expand, &model);
            var runner = try c.expand.runner(a);
            defer runner.deinit(a);
            runner.run(run.io, .{ .inputs = .{ .model = model, .features = features }, .outputs = .{ .hidden = &hidden } }, .{ .wait = true });
        }
        defer hidden.deinit();
        for (&self.blocks, 0..) |*block, i| {
            var model = try ops.load(run, store, Block, block, &loader);
            defer zml.Buffer.deinitAll(Block, &model);
            var runner = try c.blocks[i % 2].runner(a);
            defer runner.deinit(a);
            // Runner destroys the donated hidden handle and installs the new owner.
            runner.run(run.io, .{ .inputs = .{ .model = model, .hidden = hidden }, .outputs = .{ .hidden = &hidden } }, .{ .wait = true });
        }
        var model = try ops.load(run, store, Finish, &self.finish, &loader);
        defer zml.Buffer.deinitAll(Finish, &model);
        var runner = try c.finish.runner(a);
        defer runner.deinit(a);
        var rgb: zml.Buffer = undefined;
        runner.run(run.io, .{ .inputs = .{ .model = model, .hidden = hidden }, .outputs = .{ .rgb = &rgb } }, .{ .wait = true });
        defer rgb.deinit();
        const out = try a.alloc(f32, rgb.shape().count());
        errdefer a.free(out);
        try rgb.toSlice(run.io, .init(rgb.shape(), std.mem.sliceAsBytes(out)));
        return out;
    }
};

test "Pi-H3 Furiosa DWD restores every query row in both window plans" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    try std.testing.expectEqual(.furiosa, platform.target);
    const grid: Grid = .{ .t = 6, .h = 16, .w = 19 };
    const shape = zml.Shape.init(.{ .row = grid.rows(), .h = heads, .hd = hd }, .bf16);
    const canonical = try zml.Slice.alloc(a, shape);
    defer canonical.free(a);
    const source = try zml.Slice.alloc(a, shape);
    defer source.free(a);
    const BF16 = zml.floats.BFloat16;
    for (canonical.items(BF16), 0..) |*v, i| {
        const row = i / width;
        v.* = .fromF32(@floatFromInt(if (i % 2 == 0) row % 128 else row / 128));
    }
    var global = try dwd_plan.Plan.global(a, grid);
    defer global.deinit(a);
    for ([_]bool{ false, true }) |shifted| {
        var windows = try dwd_plan.Plan.windows(a, grid, shifted);
        defer windows.deinit(a);
        const plans: [2][]const dwd_plan.Bucket = .{ global.buckets.items, windows.buckets.items };
        var cursor: usize = 0;
        for (plans) |buckets| {
            for (buckets) |bucket| {
                for (bucket.q.items) |q| {
                    const row: usize = @intCast(q);
                    @memcpy(source.items(BF16)[cursor * width ..][0..width], canonical.items(BF16)[row * width ..][0..width]);
                    cursor += 1;
                }
            }
        }
        try std.testing.expectEqual(grid.rows(), cursor);
        const exe = try platform.compileFn(a, io, restoreQueryOrder, .{ Tensor.fromShape(shape), plans }, .{
            .program_name = "pi_h3_dwd_restore_rows",
            .meshes = platform.meshes.values(),
        });
        defer exe.deinit();
        try std.testing.expectEqual(platform.devices.len, exe.num_partitions);
        var input = try zml.Buffer.fromSlice(io, platform, source);
        defer input.deinit();
        var out = try exe.eval(a, io, .{input});
        defer out.deinit();
        const actual = try out.toSliceAlloc(a, io);
        defer actual.free(a);
        try std.testing.expect(std.mem.eql(u8, canonical.constData(), actual.constData()));
    }
}

fn testBlock() Block {
    const support = @import("test_support.zig");
    return .{
        .norm1 = .init(.{ .d = width }, .f16),
        .qkv = support.linear(3 * width, width, .f16, true, .{}),
        .attn_out = support.linear(width, width, .f16, true, .{}),
        .scale1 = .init(.{ .d = width }, .f16),
        .norm2 = .init(.{ .d = width }, .f16),
        .w1 = support.linear(8 * width, width, .f16, true, .{}),
        .w2 = support.linear(width, 4 * width, .f16, true, .{}),
        .scale2 = .init(.{ .d = width }, .f16),
    };
}

test "Pi-H3 Furiosa native-width DWD shifted and unshifted grouped blocks" {
    try std.testing.expectEqual(.furiosa, zml.testing.env().target);
    const support = @import("test_support.zig");
    const backend = try ops.piAttentionBackend(zml.testing.env());
    const grid: Grid = .{ .t = 7, .h = 10, .w = 10 };
    const model = testBlock();
    var global = try dwd_plan.Plan.global(std.testing.allocator, grid);
    defer global.deinit(std.testing.allocator);
    for ([_]bool{ false, true }) |shifted| {
        var windows = try dwd_plan.Plan.windows(std.testing.allocator, grid, shifted);
        defer windows.deinit(std.testing.allocator);
        const input: Block.Input = .{
            .model = model,
            .hidden = .init(.{ .s = grid.rows(), .d = width }, .bf16),
            .grid = grid,
            .shifted = shifted,
            .windows = windows.buckets.items,
            .global = global.buckets.items,
            .backend = backend,
        };
        try support.compare(Block.forward, input, "backend", if (shifted) "pi_h3_furiosa_dwd_odd" else "pi_h3_furiosa_dwd_even");
    }
}

test "Pi-H3 Furiosa full-resolution shifted DWD block and pixel output compile" {
    const a = std.testing.allocator;
    const platform = zml.testing.env();
    const backend = try ops.piAttentionBackend(platform);
    // 1344x768, 124 frames. The shifted plan includes batches of 25 windows with 650 keys each.
    const grid: Grid = .{ .t = 37, .h = 48, .w = 84 };
    var global = try dwd_plan.Plan.global(a, grid);
    defer global.deinit(a);
    var windows = try dwd_plan.Plan.windows(a, grid, true);
    defer windows.deinit(a);
    const input: Block.Input = .{
        .model = testBlock(),
        .hidden = .init(.{ .s = grid.rows(), .d = width }, .bf16),
        .grid = grid,
        .shifted = true,
        .windows = windows.buckets.items,
        .global = global.buckets.items,
        .backend = backend,
    };
    const exe = try platform.compileFn(a, std.testing.io, Block.forward, .{input}, .{
        .program_name = "pi_h3_dwd_odd",
        .meshes = platform.meshes.values(),
    });
    defer exe.deinit();
    try std.testing.expectEqual(platform.devices.len, exe.num_partitions);

    const finish: Finish.Input = .{ .model = testPixelHead(), .hidden = input.hidden, .grid = grid };
    const pixels = try platform.compileFn(a, std.testing.io, Finish.forward, .{finish}, .{
        .program_name = "pi_h3_dwd_pixels",
        .meshes = platform.meshes.values(),
    });
    defer pixels.deinit();
    try std.testing.expectEqual(platform.devices.len, pixels.num_partitions);
}

fn testPixelHead() Finish {
    const support = @import("test_support.zig");
    return .{
        .weight = .init(.{ .d = width }, .f16),
        .bias = .init(.{ .d = width }, .f16),
        .first = support.linear(3 * patch * patch, width, .f16, true, .{}),
        .rest = support.linear(4 * 3 * patch * patch, width, .f16, true, .{}),
    };
}

test "Pi-H3 Furiosa feed-forward gate preserves every BF16 row across a partial tile" {
    const Input = struct { layer: zml.nn.Linear, x: Tensor };
    const input: Input = .{
        .layer = @import("test_support.zig").linear(1024, 256, .f16, true, .{}),
        .x = .init(.{ .s = Block.gateTileRows + 7, .d = 256 }, .bf16),
    };
    const check = struct {
        fn forward(in: Input) Tensor {
            const tiled = Block.feedForwardGate(in.layer, in.x);
            const whole = Block.gateRows(in.layer, in.x);
            return Tensor.stack(&.{ tiled, whole }, 0, .plan);
        }
    };
    try expectEqualBf16Outputs(check.forward, input, "pi_h3_dwd_compare_feed_forward_gate");
}

test "Pi-H3 Furiosa groupwise pixel projection preserves every BF16 pixel" {
    const grid: Grid = .{ .t = 10, .h = 2, .w = 2 };
    const input: Finish.Input = .{
        .model = testPixelHead(),
        .hidden = .init(.{ .s = grid.videoRows(), .d = width }, .bf16),
        .grid = grid,
    };
    const check = struct {
        fn forward(in: Finish.Input) Tensor {
            const g = in.grid;
            const x = in.hidden.reshape(.{ .t = g.t, .y = g.h, .x = g.w, .d = width });
            const grouped = in.model.project(x, g, g.groups(), dwd_plan.period);
            const batched = in.model.projectGroups(x, g, g.groups(), dwd_plan.period);
            return Tensor.stack(&.{ grouped, batched }, 0, .plan);
        }
    };
    try expectEqualBf16Outputs(check.forward, input, "pi_h3_dwd_compare_pixel_groups");
}

fn expectEqualBf16Outputs(comptime forward_fn: anytype, input: anytype, name: [:0]const u8) !void {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    const exe = try platform.compileFn(a, io, forward_fn, .{input}, .{
        .meshes = platform.meshes.values(),
        .program_name = name,
    });
    defer exe.deinit();
    var buffers = try zml.mem.bufferize(a, @TypeOf(input), &input);
    defer zml.Buffer.deinitAll(@TypeOf(input), &buffers);
    try @import("test_support.zig").fillBuffers(&buffers);
    var out = try exe.eval(a, io, .{buffers});
    defer out.deinit();
    const result = try out.toSliceAlloc(a, io);
    defer result.free(a);
    try std.testing.expectEqual(.bf16, result.dtype());
    const data = result.constData();
    const size = @divExact(data.len, 2);
    try std.testing.expectEqualSlices(u8, data[0..size], data[size..]);
}

//! Intel XeGPU (Xe2 / Battlemage, SIMD16) MoE backend using `zml.kernel.xegpu`.
//!
//! Full coverage across all ZML MoE quantization schemes and activations:
//! - Unquantized `bf16`, `f16`, and `f32`
//! - FP8 (`fp8_per_tensor`, `fp8_per_channel`, `fp8_block128`, `fp8_block32` with
//!   F32, BF16, or E8M0 scales)
//! - Microscaling `mxfp8` (E8M0 block-32 scales) and `mxfp4` (E2M1 + E8M0 block-32)
//! - `nvfp4` (E2M1 + E4M3FN block-16 scales + optional global F32 scale)
//! - All 9 activations (`swiglu` w/ limit & bias, `swiglu_step`, `capped_swiglu`,
//!   `geglu`, `geglu_tanh`, `silu`, `gelu`, `relu`, `relu2` w/ optional `clamp`)
//! - Both `.before_down` and `.after_down` routing weight placements
//! - Optional biases (per-expert or shared), `-1` unrouted/nonlocal slots, expert
//!   parallelism via `LocalRouting`, and fused `per_route_after_down` RMSNorm.
//!
//! Dispatch strategy:
//! - Skinny decode (`tokens <= 4` or `routes <= 16`) and non-DPAS fallback shapes:
//!   direct K-streaming SIMD16 GEMV (`DecodeGemv`) without argsort/gather overhead.
//! - Batched / prefill (`routes > 16` with 16-aligned `bf16`/`f16` shapes):
//!   SLM counting sort (`ArgsortTiles`) -> coalesced gather (`GatherActivations`) ->
//!   Xe2 XMX DPAS grouped GEMM (`GroupedGemmDpas`, `BM = 8/16/32`) -> `Activate` ->
//!   `GroupedGemmDpas` -> `ReduceTopK` (chunked when `routes > 4096` to bound L2/HBM).

const std = @import("std");

const api = @import("zml/kernels/moe/api");
const GlobalOptions = api.Options;
const LocalRouting = api.LocalRouting;
const nn = @import("zml/nn");
const quantization = @import("zml/quantization");
const Quantization = quantization.Quantization;
const stdx = @import("stdx");
const zml = @import("zml/core");
const Shape = zml.Shape;
const Tensor = zml.Tensor;

pub const common = @import("common.zig");
pub const gemm = @import("gemm.zig");
pub const gemv = @import("gemv.zig");
pub const routing_k = @import("routing.zig");

const xe = common.xe;
const ActScaleMode = common.ActScaleMode;
const BiasMode = common.BiasMode;
const GlobalScaleMode = common.GlobalScaleMode;
const NormMode = common.NormMode;
const QuantMode = common.QuantMode;
const ScaleDType = common.ScaleDType;

/// Cap routes per prefill chunk to bound scratch buffers and keep intermediates L2-resident.
const max_chunk_routes: i64 = 4096;

fn ceilDiv(num: i64, den: i64) i64 {
    return @divTrunc(num + den - 1, den);
}

fn quantMode(scheme: ?Quantization.Scheme) QuantMode {
    const s = scheme orelse return .none;
    return switch (s) {
        .fp8_per_tensor => .fp8_per_tensor,
        .fp8_per_channel => .fp8_per_channel,
        .fp8_block128 => .fp8_block128,
        .fp8_block32 => .fp8_block32,
        .mxfp8 => .mxfp8,
        .mxfp4 => .mxfp4,
        .nvfp4 => .nvfp4,
    };
}

/// Returns whether the XeGPU backend supports the given dtype, scheme, and options.
pub fn isSupported(
    input_dtype: zml.DataType,
    gate_up: nn.Linear,
    down: nn.Linear,
    opts: GlobalOptions,
) bool {
    if (input_dtype != .bf16 and input_dtype != .f16 and input_dtype != .f32) return false;
    if (gate_up.weight.rank() != 3 or down.weight.rank() != 3) return false;
    if (opts.activation == .swiglu and opts.activation.swiglu.scale != null) return false;

    for ([_]nn.Linear{ gate_up, down }) |linear| {
        if (linear.quantization) |q| {
            if (q.swizzled_scales) return false;
            const wdt = linear.weight.dtype();
            switch (q.scheme) {
                .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => {
                    if (wdt != .f8e4m3fn and wdt != .u8 and wdt != .i8) return false;
                },
                .mxfp4, .nvfp4 => {
                    if (wdt != .f4e2m1 and wdt != .u8 and wdt != .i8) return false;
                },
            }
        } else {
            const wdt = linear.weight.dtype();
            if (wdt != .bf16 and wdt != .f16 and wdt != .f32) return false;
        }
    }
    return true;
}

const PreparedWeight = struct {
    tensor: Tensor,
    mode: QuantMode,
    packed_i32: bool,
    logical_k: i64,
};

fn prepareWeight(linear: nn.Linear, act_dtype: zml.DataType, require_packed_i32: bool) PreparedWeight {
    const mode = quantMode(linear.quantizationScheme());
    const w = linear.weight;
    const e = w.dim(0);
    const n = w.dim(1);

    switch (mode) {
        .none => {
            const k = w.dim(2);
            const wt = if (w.dtype() == act_dtype) w else w.convert(act_dtype);
            const can_pack = (act_dtype == .bf16 or act_dtype == .f16) and @rem(k, 2) == 0;
            if (can_pack) {
                return .{
                    .tensor = wt.reshape(.{ e, n, @divExact(k, 2), 2 }).bitCast(.i32),
                    .mode = mode,
                    .packed_i32 = true,
                    .logical_k = k,
                };
            }
            stdx.debug.assert(!require_packed_i32, "xegpu moe DPAS requires 16-aligned bf16/f16 weights, got {f}", .{w.shape()});
            return .{
                .tensor = wt.reshape(.{ e, n, k }),
                .mode = mode,
                .packed_i32 = false,
                .logical_k = k,
            };
        },
        .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => {
            const k = w.dim(2);
            stdx.debug.assert(w.dtype() == .f8e4m3fn or w.dtype() == .u8 or w.dtype() == .i8, "xegpu moe fp8 expected f8e4m3fn/u8/i8 weights, got {}", .{w.dtype()});
            const w_u8 = if (w.dtype() == .u8) w else w.bitCast(.u8);
            if (@rem(k, 4) == 0) {
                return .{
                    .tensor = w_u8.reshape(.{ e, n, @divExact(k, 4), 4 }).bitCast(.i32),
                    .mode = mode,
                    .packed_i32 = true,
                    .logical_k = k,
                };
            }
            stdx.debug.assert(!require_packed_i32, "xegpu moe FP8 DPAS requires K divisible by 16, got {}", .{k});
            return .{
                .tensor = w_u8.bitCast(.i8).reshape(.{ e, n, k }),
                .mode = mode,
                .packed_i32 = false,
                .logical_k = k,
            };
        },
        .mxfp4, .nvfp4 => {
            const is_packed = nn.isPackedFp4(linear.quantizationScheme(), w.dtype());
            const k = if (is_packed) w.dim(2) * 2 else w.dim(2);
            stdx.debug.assert(@rem(k, 8) == 0, "xegpu moe FP4 requires K divisible by 8, got {}", .{k});
            const w_u8 = if (w.dtype() == .u8)
                w
            else if (w.dtype() == .i8)
                w.bitCast(.u8)
            else blk: {
                stdx.debug.assert(w.dtype() == .f4e2m1, "xegpu moe fp4 expected f4e2m1/u8/i8 weights, got {}", .{w.dtype()});
                break :blk w.reshape(.{ e, n, @divExact(k, 2), 2 }).bitCast(.u8);
            };
            return .{
                .tensor = w_u8.reshape(.{ e, n, @divExact(k, 8), 4 }).bitCast(.i32),
                .mode = mode,
                .packed_i32 = true,
                .logical_k = k,
            };
        },
    }
}

const PreparedScales = struct {
    tensor: Tensor,
    dtype: ScaleDType,
    per_expert: bool,
};

fn prepareScales(linear: nn.Linear, mode: QuantMode, k: i64) PreparedScales {
    const dummy = Tensor.zeroes(Shape.init(.{ 1, 1, 1 }, .f32));
    const q = linear.quantization orelse return .{ .tensor = dummy, .dtype = .none, .per_expert = false };
    stdx.debug.assert(!q.swizzled_scales, "xegpu moe backend requires plain (unswizzled) scales", .{});

    const s = q.scales;
    const e = linear.weight.dim(0);
    const n = linear.weight.dim(1);

    return switch (mode) {
        .none => .{ .tensor = dummy, .dtype = .none, .per_expert = false },
        .fp8_per_tensor => blk: {
            const cnt: i64 = @intCast(s.count());
            stdx.debug.assert(cnt == 1 or cnt == e, "xegpu moe fp8_per_tensor expected 1 or {} scales, got {f}", .{ e, s.shape() });
            const per_expert = cnt == e and e > 1;
            break :blk .{
                .tensor = s.convert(.f32).reshape(.{ if (per_expert) e else 1, 1, 1 }),
                .dtype = .f32,
                .per_expert = per_expert,
            };
        },
        .fp8_per_channel => blk: {
            const cnt: i64 = @intCast(s.count());
            stdx.debug.assert(cnt == e * n, "xegpu moe fp8_per_channel expected {} scales, got {f}", .{ e * n, s.shape() });
            break :blk .{
                .tensor = s.convert(.f32).reshape(.{ e, n, 1 }),
                .dtype = .f32,
                .per_expert = true,
            };
        },
        .fp8_block128 => blk: {
            const sn = ceilDiv(n, 128);
            const sk = ceilDiv(k, 128);
            stdx.debug.assert(s.rank() == 3 and s.dim(0) == e and s.dim(1) == sn and s.dim(2) == sk, "xegpu moe fp8_block128 expected scales [{}, {}, {}], got {f}", .{ e, sn, sk, s.shape() });
            break :blk switch (s.dtype()) {
                .f32 => .{ .tensor = s.reshape(.{ e, sn, sk }), .dtype = .f32, .per_expert = true },
                .bf16 => .{ .tensor = s.reshape(.{ e, sn, sk }), .dtype = .bf16, .per_expert = true },
                .f8e8m0, .u8, .i8 => .{ .tensor = (if (s.dtype() == .i8) s else s.bitCast(.i8)).reshape(.{ e, sn, sk }), .dtype = .e8m0, .per_expert = true },
                else => .{ .tensor = s.convert(.f32).reshape(.{ e, sn, sk }), .dtype = .f32, .per_expert = true },
            };
        },
        .fp8_block32 => blk: {
            const sn = ceilDiv(n, 32);
            const sk = ceilDiv(k, 32);
            stdx.debug.assert(s.rank() == 3 and s.dim(0) == e and s.dim(1) == sn and s.dim(2) == sk, "xegpu moe fp8_block32 expected scales [{}, {}, {}], got {f}", .{ e, sn, sk, s.shape() });
            break :blk switch (s.dtype()) {
                .f32 => .{ .tensor = s.reshape(.{ e, sn, sk }), .dtype = .f32, .per_expert = true },
                .bf16 => .{ .tensor = s.reshape(.{ e, sn, sk }), .dtype = .bf16, .per_expert = true },
                .f8e8m0, .u8, .i8 => .{ .tensor = (if (s.dtype() == .i8) s else s.bitCast(.i8)).reshape(.{ e, sn, sk }), .dtype = .e8m0, .per_expert = true },
                else => .{ .tensor = s.convert(.f32).reshape(.{ e, sn, sk }), .dtype = .f32, .per_expert = true },
            };
        },
        .mxfp8, .mxfp4 => blk: {
            const sk = @divExact(k, 32);
            stdx.debug.assert(s.rank() == 3 and s.dim(0) == e and s.dim(1) == n and s.dim(2) == sk, "xegpu moe {s} expected scales [{}, {}, {}], got {f}", .{ @tagName(mode), e, n, sk, s.shape() });
            const raw = if (s.dtype() == .i8) s else s.bitCast(.i8);
            break :blk .{ .tensor = raw.reshape(.{ e, n, sk }), .dtype = .e8m0, .per_expert = true };
        },
        .nvfp4 => blk: {
            const sk = @divExact(k, 16);
            stdx.debug.assert(s.rank() == 3 and s.dim(0) == e and s.dim(1) == n and s.dim(2) == sk, "xegpu moe nvfp4 expected scales [{}, {}, {}], got {f}", .{ e, n, sk, s.shape() });
            const raw = if (s.dtype() == .i8) s else s.bitCast(.i8);
            break :blk .{ .tensor = raw.reshape(.{ e, n, sk }), .dtype = .e4m3, .per_expert = true };
        },
    };
}

const PreparedGlobalScale = struct {
    tensor: Tensor,
    mode: GlobalScaleMode,
};

fn prepareGlobalScale(linear: nn.Linear, num_experts: i64) PreparedGlobalScale {
    const dummy = Tensor.zeroes(Shape.init(.{ 1, 1 }, .f32));
    const q = linear.quantization orelse return .{ .tensor = dummy, .mode = .none };
    const gs = q.global_scale orelse return .{ .tensor = dummy, .mode = .none };
    const mult = gs.asMultiplier();
    if (mult.rank() == 0) {
        return .{
            .tensor = mult.broad(Shape.init(.{ num_experts, 1 }, .f32)),
            .mode = .per_expert,
        };
    }
    if (mult.rank() == 1) {
        stdx.debug.assert(mult.dim(0) == num_experts, "xegpu moe global_scale expected length {}, got {f}", .{ num_experts, mult.shape() });
        return .{
            .tensor = mult.reshape(.{ num_experts, 1 }),
            .mode = .per_expert,
        };
    }
    stdx.debug.assert(mult.rank() == 2 and mult.dim(0) == num_experts and mult.dim(1) == 2, "xegpu moe expected global_scale scalar, [E], or [E, 2], got {f}", .{mult.shape()});
    return .{
        .tensor = mult.reshape(.{ num_experts, 2 }),
        .mode = .per_expert_pair,
    };
}

const PreparedBias = struct {
    tensor: Tensor,
    mode: BiasMode,
};

fn prepareBias(linear: nn.Linear, num_experts: i64, n: i64) PreparedBias {
    const dummy = Tensor.zeroes(Shape.init(.{ 1, 1 }, .f32));
    const bias = linear.bias orelse return .{ .tensor = dummy, .mode = .none };
    if (bias.rank() == 1) {
        stdx.debug.assert(bias.dim(0) == n, "xegpu moe shared bias expected length {}, got {f}", .{ n, bias.shape() });
        return .{ .tensor = bias.convert(.f32).reshape(.{ 1, n }), .mode = .shared };
    }
    stdx.debug.assert(bias.rank() == 2 and bias.dim(0) == num_experts and bias.dim(1) == n, "xegpu moe bias expected [{}, {}], got {f}", .{ num_experts, n, bias.shape() });
    return .{ .tensor = bias.convert(.f32).reshape(.{ num_experts, n }), .mode = .per_expert };
}

const PreparedNorm = struct {
    mode: NormMode,
    eps: f32,
    scale: Tensor,
};

fn prepareNorm(opts: GlobalOptions, num_experts: i64, hidden_size: i64) PreparedNorm {
    const dummy = Tensor.zeroes(Shape.init(.{ 1, 1 }, .f32));
    const norm = opts.normalize.per_route_after_down orelse return .{ .mode = .none, .eps = 0.0, .scale = dummy };
    return switch (norm) {
        .rms => |rms| if (rms.scale) |scale| blk: {
            if (scale.shape().hasTag(.expert) != null) {
                break :blk .{
                    .mode = .rms_per_expert,
                    .eps = rms.eps,
                    .scale = scale.convert(.f32).reshape(.{ num_experts, hidden_size }),
                };
            }
            break :blk .{
                .mode = .rms_shared,
                .eps = rms.eps,
                .scale = scale.convert(.f32).reshape(.{ 1, hidden_size }),
            };
        } else .{
            .mode = .rms_unscaled,
            .eps = rms.eps,
            .scale = dummy,
        },
    };
}

const PreparedInput = struct {
    tensor: Tensor,
    scales: Tensor,
    mode: ActScaleMode,
};

fn usesFp8InputQuant(linear: nn.Linear, opts: GlobalOptions) bool {
    if (!opts.quantize_input) return false;
    const q = linear.quantization orelse return false;
    return switch (q.scheme) {
        .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32, .mxfp8 => true,
        .mxfp4, .nvfp4 => false,
    };
}

/// Quantizes activations in HLO when `opts.quantize_input == true`, matching
/// `stablehlo.roundedInput`. For FP8 schemes with non-power-of-two FP32 scales
/// (`fp8_block128`, `fp8_per_tensor`, `fp8_per_channel`), keeps the quantized
/// `f8e4m3fn` values exact in `act_dtype` and passes the FP32 scales separately
/// to the GEMM/GEMV kernels so `f8e4m3fn * scale` is never truncated to BF16/F16.
fn prepareQuantizedInput(x: Tensor, linear: nn.Linear, opts: GlobalOptions, act_dtype: zml.DataType) PreparedInput {
    const dummy = Tensor.zeroes(Shape.init(.{ 1, 1 }, .f32));
    if (!opts.quantize_input) return .{ .tensor = x, .scales = dummy, .mode = .none };
    const q = linear.quantization orelse return .{ .tensor = x, .scales = dummy, .mode = .none };
    if (q.scheme == .mxfp4) return .{ .tensor = x, .scales = dummy, .mode = .none };

    const tagged = x.reshape(.{ .row = x.dim(0), .in = x.dim(1) });
    if (q.scheme == .nvfp4) {
        const rows = (if (tagged.dtype() == .bf16) tagged else tagged.convert(.bf16).optimizationBarrier()).convert(.f32);
        const values = emulateNvfp4(rows, q.input_scale, opts.nvfp4_input_scale);
        return .{
            .tensor = values.convert(act_dtype).reshape(x.shape().withDtype(act_dtype)),
            .scales = dummy,
            .mode = .none,
        };
    }

    const rows = tagged.convert(.f32);
    const num_rows = tagged.dim(.row);
    const max_val: f32 = 448.0;
    if (q.scheme == .fp8_per_tensor) {
        if (q.input_scale) |input_scale| {
            const sc = input_scale.asMultiplier().asScalar();
            const q_act = rows.div(sc).clamp(.scalar(-max_val, .f32), .scalar(max_val, .f32))
                .convert(.f8e4m3fn).optimizationBarrier().convert(.f32)
                .reshape(x.shape().withDtype(.f32)).convert(act_dtype);
            return .{
                .tensor = q_act,
                .scales = sc.broad(Shape.init(.{ num_rows, 1 }, .f32)),
                .mode = .per_row,
            };
        }
    }

    const group: i64 = switch (q.scheme) {
        .mxfp8, .fp8_block32 => 32,
        .fp8_block128 => 128,
        .fp8_per_channel, .fp8_per_tensor => tagged.dim(.in),
        else => unreachable,
    };
    const groups = @divExact(tagged.dim(.in), group);
    const grouped = rows.splitAxis(.in, .{ .group = groups, .element = group });
    const eps: f32 = if (q.scheme == .fp8_block32) 1e-4 else 1e-10;
    var scale = grouped.abs().max(.element).maximum(.scalar(eps, .f32)).scale(1.0 / max_val);
    if (q.scheme == .mxfp8 or q.scheme == .fp8_block32) {
        // Power-of-two scales preserve exact `f8e4m3fn` mantissa bits in BF16/F16.
        scale = quantization.ceilPowerOfTwo(scale);
        const broad = scale.broad(grouped.shape());
        return .{
            .tensor = grouped.div(broad).clamp(.scalar(-max_val, .f32), .scalar(max_val, .f32))
                .convert(.f8e4m3fn).optimizationBarrier().convert(.f32).mul(broad)
                .reshape(x.shape().withDtype(.f32)).convert(act_dtype),
            .scales = dummy,
            .mode = .none,
        };
    }

    const broad = scale.broad(grouped.shape());
    const q_act = grouped.div(broad).clamp(.scalar(-max_val, .f32), .scalar(max_val, .f32))
        .convert(.f8e4m3fn).optimizationBarrier().convert(.f32)
        .reshape(x.shape().withDtype(.f32)).convert(act_dtype);
    return .{
        .tensor = q_act,
        .scales = scale.reshape(.{ num_rows, groups }),
        .mode = if (q.scheme == .fp8_block128) .block128 else .per_row,
    };
}

fn emulateNvfp4(rows: Tensor, input_scale: ?Quantization.GlobalScale, strategy: quantization.Nvfp4QuantizationStrategy) Tensor {
    if (strategy == .largest_maps_to_six) {
        const global = if (input_scale) |gs| gs.asMultiplier().asScalar() else Tensor.scalar(1.0, .f32);
        const blocks = rows.div(global).splitAxis(.in, .{ .sc = -1, .blk = quantization.nvfp4_block_size });
        const scale = blocks.abs().max(.blk).scale(1.0 / 6.0)
            .minimum(.scalar(448.0, .f32))
            .convert(.f8e4m3fn).optimizationBarrier().convert(.f32).broad(blocks.shape());
        const divisor = scale.cmp(.NE, .scalar(0.0, .f32)).select(scale, Tensor.scalar(1.0, .f32).broad(scale.shape()));
        return quantization.roundE2m1(blocks.div(divisor)).mul(scale).reshape(rows.shape()).mul(global);
    }
    const row_scale = quantization.nvfp4RowScale(rows, .in).broad(rows.shape());
    const blocks = rows.div(row_scale).splitAxis(.in, .{ .sc = -1, .blk = quantization.nvfp4_block_size });
    const six = nvfp4Candidate(blocks, 6.0);
    const four = nvfp4Candidate(blocks, 4.0);
    const values = four.err.cmp(.LT, six.err).broad(blocks.shape().withDtype(.bool)).select(four.values, six.values);
    return values.reshape(rows.shape()).mul(row_scale);
}

fn nvfp4Candidate(blocks: Tensor, value_max: f32) struct { values: Tensor, err: Tensor } {
    const amax = blocks.abs().max(.blk).scale(1.0 / value_max);
    const scale = quantization.roundE4m3Normal(amax.clamp(.scalar(0x1p-6, .f32), .scalar(448.0, .f32))).broad(blocks.shape());
    const values = quantization.roundE2m1(blocks.div(scale)).mul(scale);
    return .{ .values = values, .err = values.sub(blocks).abs().sum(.blk) };
}

const PreparedProjection = struct {
    w: PreparedWeight,
    scales: PreparedScales,
    gscale: PreparedGlobalScale,
    bias: PreparedBias,
    n: i64,
    k: i64,
};

fn prepareProjection(linear: nn.Linear, act_dtype: zml.DataType, require_packed_i32: bool) PreparedProjection {
    const e = linear.weight.dim(0);
    const n = linear.weight.dim(1);
    const w = prepareWeight(linear, act_dtype, require_packed_i32);
    return .{
        .w = w,
        .scales = prepareScales(linear, w.mode, w.logical_k),
        .gscale = prepareGlobalScale(linear, e),
        .bias = prepareBias(linear, e, n),
        .n = n,
        .k = w.logical_k,
    };
}

pub fn fusedExperts(
    input: Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    down: nn.Linear,
    opts: GlobalOptions,
) Tensor {
    const act_dtype = input.dtype();
    stdx.debug.assert(act_dtype == .bf16 or act_dtype == .f16 or act_dtype == .f32, "xegpu moe expected bf16/f16/f32 activations, got {}", .{act_dtype});
    stdx.debug.assert(routing.ids.dtype() == .i32, "xegpu moe expected i32 routing ids, got {}", .{routing.ids.dtype()});
    if (opts.activation == .swiglu) {
        stdx.debug.assert(opts.activation.swiglu.scale == null, "xegpu moe does not support swiglu scale", .{});
    }

    const num_tokens = input.dim(.t);
    const hidden_size = input.dim(.d);
    const topk = routing.ids.dim(.topk);
    const num_experts = gate_up.weight.dim(0);
    const gate_up_n = gate_up.weight.dim(1);
    const width_div = opts.activation.widthDivisor();
    stdx.debug.assert(@rem(gate_up_n, width_div) == 0, "xegpu moe gate_up width {} not divisible by {}", .{ gate_up_n, width_div });
    const intermediate = @divExact(gate_up_n, width_div);
    const out_d = down.weight.dim(1);
    stdx.debug.assert(down.weight.dim(0) == num_experts, "xegpu moe gate_up and down expert counts must match", .{});

    const local_ids_2d = routing.localIds().convert(.i32).reshape(.{ .t = num_tokens, .topk = topk });
    const weights_2d = routing.weights.convert(.f32).reshape(.{ .t = num_tokens, .topk = topk });

    const total_routes = num_tokens * topk;
    const can_dpas = (act_dtype == .bf16 or act_dtype == .f16) and
        hidden_size >= 16 and @rem(hidden_size, 16) == 0 and
        intermediate >= 16 and @rem(intermediate, 16) == 0;

    // Prepare weights/scales/biases once across all prefill chunks.
    const gu_proj = prepareProjection(gate_up, act_dtype, false);
    const dn_proj = prepareProjection(down, act_dtype, false);
    stdx.debug.assert(gu_proj.k == hidden_size and dn_proj.k == intermediate, "xegpu moe K mismatch: input={}, gu_k={}, intermediate={}, dn_k={}", .{ hidden_size, gu_proj.k, intermediate, dn_proj.k });
    const norm = prepareNorm(opts, num_experts, out_d);

    if (total_routes <= max_chunk_routes) {
        return fusedExpertsChunk(
            input.reshape(.{ num_tokens, hidden_size }),
            local_ids_2d.reshape(.{total_routes}),
            weights_2d.reshape(.{total_routes}),
            num_tokens,
            topk,
            num_experts,
            hidden_size,
            intermediate,
            out_d,
            act_dtype,
            can_dpas,
            gate_up,
            down,
            gu_proj,
            dn_proj,
            norm,
            opts,
        ).reshape(.{ .t = num_tokens, .d = out_d });
    }

    const chunk_tokens: i64 = @max(1, @divTrunc(max_chunk_routes, topk));
    const num_chunks: usize = @intCast(ceilDiv(num_tokens, chunk_tokens));
    const alloc = zml.Compiler.current().arena.allocator();
    const out_chunks = alloc.alloc(Tensor, num_chunks) catch @panic("OOM");

    var t0: i64 = 0;
    for (0..num_chunks) |ci| {
        const ct = @min(chunk_tokens, num_tokens - t0);
        const cr = ct * topk;
        const x_slice = input.slice(.t, .{ .start = t0, .end = t0 + ct }).reshape(.{ ct, hidden_size });
        const ids_slice = local_ids_2d.slice(.t, .{ .start = t0, .end = t0 + ct }).reshape(.{cr});
        const w_slice = weights_2d.slice(.t, .{ .start = t0, .end = t0 + ct }).reshape(.{cr});
        out_chunks[ci] = fusedExpertsChunk(
            x_slice,
            ids_slice,
            w_slice,
            ct,
            topk,
            num_experts,
            hidden_size,
            intermediate,
            out_d,
            act_dtype,
            can_dpas,
            gate_up,
            down,
            gu_proj,
            dn_proj,
            norm,
            opts,
        ).reshape(.{ .t = ct, .d = out_d });
        t0 += ct;
    }

    return Tensor.concatenate(out_chunks, .t);
}

fn fusedExpertsChunk(
    x_in: Tensor,
    local_ids: Tensor,
    routing_weights: Tensor,
    num_tokens: i64,
    topk: i64,
    num_experts: i64,
    hidden_size: i64,
    intermediate: i64,
    out_d: i64,
    act_dtype: zml.DataType,
    can_dpas: bool,
    gate_up: nn.Linear,
    down: nn.Linear,
    gu_proj: PreparedProjection,
    dn_proj: PreparedProjection,
    norm: PreparedNorm,
    opts: GlobalOptions,
) Tensor {
    const num_routes = num_tokens * topk;
    const xe_act_dtype = xe.from(act_dtype);
    const act_raw_dtype: zml.DataType = if (usesFp8InputQuant(down, opts)) .f32 else act_dtype;
    const x_gu = prepareQuantizedInput(x_in, gate_up, opts, act_dtype);

    const use_decode_gemv = !can_dpas or num_tokens <= 4 or num_routes <= 16;

    if (use_decode_gemv) {
        const gu_out = gemv.DecodeGemv.Kernel.call(
            .{
                .x = x_gu.tensor,
                .act_scales = x_gu.scales,
                .w = gu_proj.w.tensor,
                .scales = gu_proj.scales.tensor,
                .global_scale = gu_proj.gscale.tensor,
                .bias = gu_proj.bias.tensor,
                .local_ids = local_ids,
            },
            .{ .out = Shape.init(.{ num_routes, gu_proj.n }, act_dtype) },
            .{
                .cfg = .{
                    .num_routes = num_routes,
                    .topk = topk,
                    .num_experts = num_experts,
                    .n = gu_proj.n,
                    .k = hidden_size,
                    .act_dtype = xe_act_dtype,
                    .quant_mode = gu_proj.w.mode,
                    .scale_dtype = gu_proj.scales.dtype,
                    .scale_per_expert = gu_proj.scales.per_expert,
                    .global_scale_mode = gu_proj.gscale.mode,
                    .act_scale_mode = x_gu.mode,
                    .bias_mode = gu_proj.bias.mode,
                    .is_gate_up = true,
                    .packed_w_i32 = gu_proj.w.packed_i32,
                },
                .grid = .{
                    @intCast(ceilDiv(gu_proj.n, gemv.DecodeGemv.tile_n)),
                    @intCast(num_routes),
                    1,
                },
                .block = .{ @intCast(gemv.DecodeGemv.wg_threads), 1, 1 },
                .subgroup_size = 16,
            },
        ).out;

        const act_raw = routing_k.Activate.Kernel.call(
            .{
                .gu_out = gu_out,
                .weights = routing_weights,
                .guard_meta = local_ids,
            },
            .{ .act_out = Shape.init(.{ num_routes, intermediate }, act_raw_dtype) },
            .{
                .cfg = .{
                    .num_routes = num_routes,
                    .num_experts = num_experts,
                    .intermediate = intermediate,
                    .dtype = xe_act_dtype,
                    .out_dtype = xe.from(act_raw_dtype),
                    .activation = opts.activation,
                    .weight_before_down = opts.routing_weight_placement == .before_down,
                    .is_sorted = false,
                },
                .grid = .{
                    @intCast(ceilDiv(intermediate, routing_k.Activate.wg_threads)),
                    @intCast(num_routes),
                    1,
                },
                .block = .{ @intCast(routing_k.Activate.wg_threads), 1, 1 },
                .subgroup_size = 16,
            },
        ).act_out;

        const x_dn = prepareQuantizedInput(act_raw, down, opts, act_dtype);

        const down_out = gemv.DecodeGemv.Kernel.call(
            .{
                .x = x_dn.tensor,
                .act_scales = x_dn.scales,
                .w = dn_proj.w.tensor,
                .scales = dn_proj.scales.tensor,
                .global_scale = dn_proj.gscale.tensor,
                .bias = dn_proj.bias.tensor,
                .local_ids = local_ids,
            },
            .{ .out = Shape.init(.{ num_routes, out_d }, act_dtype) },
            .{
                .cfg = .{
                    .num_routes = num_routes,
                    .topk = topk,
                    .num_experts = num_experts,
                    .n = out_d,
                    .k = intermediate,
                    .act_dtype = xe_act_dtype,
                    .quant_mode = dn_proj.w.mode,
                    .scale_dtype = dn_proj.scales.dtype,
                    .scale_per_expert = dn_proj.scales.per_expert,
                    .global_scale_mode = dn_proj.gscale.mode,
                    .act_scale_mode = x_dn.mode,
                    .bias_mode = dn_proj.bias.mode,
                    .is_gate_up = false,
                    .packed_w_i32 = dn_proj.w.packed_i32,
                },
                .grid = .{
                    @intCast(ceilDiv(out_d, gemv.DecodeGemv.tile_n)),
                    @intCast(num_routes),
                    1,
                },
                .block = .{ @intCast(gemv.DecodeGemv.wg_threads), 1, 1 },
                .subgroup_size = 16,
            },
        ).out;

        return launchReduceTopK(
            down_out,
            local_ids,
            local_ids, // unused when is_sorted = false
            routing_weights,
            norm,
            num_tokens,
            topk,
            num_experts,
            out_d,
            act_dtype,
            opts.routing_weight_placement == .after_down,
            false,
        );
    }

    // Batched / prefill XMX DPAS path.
    const avg_m = @divTrunc(num_routes, num_experts);
    const bm: i64 = if (num_routes < 64 or avg_m < 4)
        8
    else if (avg_m < 24)
        16
    else
        32;
    const max_tiles = routing_k.ArgsortTiles.maxTiles(num_routes, num_experts, bm);

    const sorted = routing_k.ArgsortTiles.Kernel.call(
        .{
            .local_ids = local_ids,
            .routing_weights = routing_weights,
        },
        .{
            .order = Shape.init(.{num_routes}, .i32),
            .perm_pos = Shape.init(.{num_routes}, .i32),
            .w_perm = Shape.init(.{num_routes}, .f32),
            .tile_table = Shape.init(.{ max_tiles, 4 }, .i32),
            .meta = Shape.init(.{2}, .i32),
        },
        .{
            .cfg = .{
                .num_routes = num_routes,
                .num_experts = num_experts,
                .tile_m = bm,
                .max_tiles = max_tiles,
            },
            .grid = .{ 1, 1, 1 },
            .block = .{ @intCast(routing_k.ArgsortTiles.wg_threads), 1, 1 },
            .subgroup_size = 16,
        },
    );

    const a_perm = routing_k.GatherActivations.Kernel.call(
        .{
            .input = x_gu.tensor,
            .order = sorted.order,
            .meta = sorted.meta,
        },
        .{ .a_perm = Shape.init(.{ num_routes, hidden_size }, act_dtype) },
        .{
            .cfg = .{
                .num_routes = num_routes,
                .topk = topk,
                .hidden_size = hidden_size,
                .dtype = xe_act_dtype,
            },
            .grid = .{ @intCast(num_routes), 1, 1 },
            .block = .{ @intCast(routing_k.GatherActivations.wg_threads), 1, 1 },
            .subgroup_size = 16,
        },
    ).a_perm;

    const a_scales_perm = if (x_gu.mode != .none)
        routing_k.GatherActivations.Kernel.call(
            .{
                .input = x_gu.scales,
                .order = sorted.order,
                .meta = sorted.meta,
            },
            .{ .a_perm = Shape.init(.{ num_routes, x_gu.scales.dim(1) }, .f32) },
            .{
                .cfg = .{
                    .num_routes = num_routes,
                    .topk = topk,
                    .hidden_size = x_gu.scales.dim(1),
                    .dtype = .f32,
                },
                .grid = .{ @intCast(num_routes), 1, 1 },
                .block = .{ @intCast(routing_k.GatherActivations.wg_threads), 1, 1 },
                .subgroup_size = 16,
            },
        ).a_perm
    else
        x_gu.scales;

    const gu_out = gemm.GroupedGemmDpas.Kernel.call(
        .{
            .a_perm = a_perm,
            .act_scales = a_scales_perm,
            .w = gu_proj.w.tensor,
            .scales = gu_proj.scales.tensor,
            .global_scale = gu_proj.gscale.tensor,
            .bias = gu_proj.bias.tensor,
            .tile_table = sorted.tile_table,
        },
        .{ .out = Shape.init(.{ num_routes, gu_proj.n }, act_dtype) },
        .{
            .cfg = .{
                .num_routes = num_routes,
                .num_experts = num_experts,
                .n = gu_proj.n,
                .k = hidden_size,
                .act_dtype = xe_act_dtype,
                .quant_mode = gu_proj.w.mode,
                .scale_dtype = gu_proj.scales.dtype,
                .scale_per_expert = gu_proj.scales.per_expert,
                .global_scale_mode = gu_proj.gscale.mode,
                .act_scale_mode = x_gu.mode,
                .bias_mode = gu_proj.bias.mode,
                .bm = bm,
            },
            .grid = .{
                @intCast(ceilDiv(gu_proj.n, gemm.GroupedGemmDpas.tile_n)),
                @intCast(max_tiles),
                1,
            },
            .block = .{ @intCast(gemm.GroupedGemmDpas.wg_threads), 1, 1 },
            .subgroup_size = 16,
        },
    ).out;

    const act_raw = routing_k.Activate.Kernel.call(
        .{
            .gu_out = gu_out,
            .weights = sorted.w_perm,
            .guard_meta = sorted.meta,
        },
        .{ .act_out = Shape.init(.{ num_routes, intermediate }, act_raw_dtype) },
        .{
            .cfg = .{
                .num_routes = num_routes,
                .num_experts = num_experts,
                .intermediate = intermediate,
                .dtype = xe_act_dtype,
                .out_dtype = xe.from(act_raw_dtype),
                .activation = opts.activation,
                .weight_before_down = opts.routing_weight_placement == .before_down,
                .is_sorted = true,
            },
            .grid = .{
                @intCast(ceilDiv(intermediate, routing_k.Activate.wg_threads)),
                @intCast(num_routes),
                1,
            },
            .block = .{ @intCast(routing_k.Activate.wg_threads), 1, 1 },
            .subgroup_size = 16,
        },
    ).act_out;

    const act_dn = prepareQuantizedInput(act_raw, down, opts, act_dtype);

    const down_out = gemm.GroupedGemmDpas.Kernel.call(
        .{
            .a_perm = act_dn.tensor,
            .act_scales = act_dn.scales,
            .w = dn_proj.w.tensor,
            .scales = dn_proj.scales.tensor,
            .global_scale = dn_proj.gscale.tensor,
            .bias = dn_proj.bias.tensor,
            .tile_table = sorted.tile_table,
        },
        .{ .out = Shape.init(.{ num_routes, out_d }, act_dtype) },
        .{
            .cfg = .{
                .num_routes = num_routes,
                .num_experts = num_experts,
                .n = out_d,
                .k = intermediate,
                .act_dtype = xe_act_dtype,
                .quant_mode = dn_proj.w.mode,
                .scale_dtype = dn_proj.scales.dtype,
                .scale_per_expert = dn_proj.scales.per_expert,
                .global_scale_mode = dn_proj.gscale.mode,
                .act_scale_mode = act_dn.mode,
                .bias_mode = dn_proj.bias.mode,
                .bm = bm,
            },
            .grid = .{
                @intCast(ceilDiv(out_d, gemm.GroupedGemmDpas.tile_n)),
                @intCast(max_tiles),
                1,
            },
            .block = .{ @intCast(gemm.GroupedGemmDpas.wg_threads), 1, 1 },
            .subgroup_size = 16,
        },
    ).out;

    return launchReduceTopK(
        down_out,
        local_ids,
        sorted.perm_pos,
        routing_weights,
        norm,
        num_tokens,
        topk,
        num_experts,
        out_d,
        act_dtype,
        opts.routing_weight_placement == .after_down,
        true,
    );
}

fn launchReduceTopK(
    down_out: Tensor,
    local_ids: Tensor,
    perm_pos: Tensor,
    routing_weights: Tensor,
    norm: PreparedNorm,
    num_tokens: i64,
    topk: i64,
    num_experts: i64,
    hidden_size: i64,
    act_dtype: zml.DataType,
    weight_after_down: bool,
    is_sorted: bool,
) Tensor {
    const is_norm = norm.mode != .none;
    const grid: [3]i32 = if (is_norm)
        .{ @intCast(num_tokens), 1, 1 }
    else
        .{ @intCast(ceilDiv(hidden_size, routing_k.ReduceTopK.plain_wg_threads)), @intCast(num_tokens), 1 };
    const block: [3]i32 = if (is_norm)
        .{ @intCast(routing_k.ReduceTopK.norm_wg_threads), 1, 1 }
    else
        .{ @intCast(routing_k.ReduceTopK.plain_wg_threads), 1, 1 };

    return routing_k.ReduceTopK.Kernel.call(
        .{
            .down_out = down_out,
            .local_ids = local_ids,
            .perm_pos = perm_pos,
            .routing_weights = routing_weights,
            .norm_scale = norm.scale,
        },
        .{ .out = Shape.init(.{ num_tokens, hidden_size }, act_dtype) },
        .{
            .cfg = .{
                .num_tokens = num_tokens,
                .topk = topk,
                .num_experts = num_experts,
                .hidden_size = hidden_size,
                .dtype = xe.from(act_dtype),
                .weight_after_down = weight_after_down,
                .is_sorted = is_sorted,
                .norm_mode = norm.mode,
                .norm_eps = norm.eps,
            },
            .grid = grid,
            .block = block,
            .subgroup_size = 16,
        },
    ).out;
}

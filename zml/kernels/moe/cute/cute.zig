//! Blackwell MXFP4 and NVFP4 MoE backend with persistent CuTe GEMMs: tensor-memory
//! GEMMs on SM100, warp-MMA NVFP4 GEMMs on SM120.

const std = @import("std");

const LocalRouting = @import("zml/kernels/moe/api").LocalRouting;
const nn = @import("zml/nn");
const Options = @import("zml/kernels/moe/api").Options;
const Quantization = @import("zml/quantization").Quantization;
const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const stdx = @import("stdx");
const zml = @import("zml/core");

pub const common = @import("common/moe.zig");
pub const sm10x = @import("sm10x/moe.zig");
pub const sm120 = @import("sm120/moe.zig");

// `moe.zig`'s `refAllDecls` reaches this file but not its imports, so the
// kernel emit tests are only collected if the kernels are referenced here.
test {
    _ = common;
    _ = sm10x;
    _ = sm120;
}

/// The GPU generations with CuTe MoE kernels.
pub const Arch = enum {
    sm10x,
    sm120,
};

pub fn arch(platform: *const zml.Platform) ?Arch {
    if (platform.target != .cuda) return null;
    const cc = zml.platform.cuda.computeCapability(platform) orelse return null;
    return switch (cc.major * 10 + cc.minor) {
        100, 103 => .sm10x,
        120 => .sm120,
        else => null,
    };
}

pub fn isAvailable(platform: *const zml.Platform) bool {
    return arch(platform) != null;
}

pub fn isNvfp4Supported(platform: *const zml.Platform) bool {
    return switch (arch(platform) orelse return false) {
        .sm10x, .sm120 => true,
    };
}

pub fn isMxfp4Supported(platform: *const zml.Platform) bool {
    return switch (arch(platform) orelse return false) {
        .sm10x, .sm120 => true,
    };
}

pub fn isMxfp8Supported(platform: *const zml.Platform) bool {
    return switch (arch(platform) orelse return false) {
        .sm10x => true,
        .sm120 => false,
    };
}

pub fn supportsMxfp8Shapes(hidden: i64, intermediate: i64) bool {
    return sm10x.supportsMxShapes(hidden, intermediate);
}

fn currentArch() Arch {
    return arch(zml.Compiler.current().platform) orelse @panic("cute backend requires an SM100, SM103 or SM120 GPU");
}

pub fn validateOptions(opts: Options) void {
    switch (currentArch()) {
        .sm10x => sm10x.validateOptions(opts),
        .sm120 => sm120.validateOptions(opts),
    }
}

/// MXFP4 weights are `u8` (or `i8`) packed FP4 with E8M0 block scales. NVFP4
/// weights are packed `u8` with E4M3 block scales; their weight global scale
/// is the per-expert multiplier dequantizing each GEMM output (it folds in
/// the inverse of the input's global scale), and their input scale is the
/// multiplier applied to the GEMM's input before NVFP4 quantization. Both
/// expect block scales in the 128x4 tensor-core layout. MXFP4 gate/up rows
/// interleave by 8 and its scale atoms are MN-major packed i32 words.
pub fn fusedExperts(
    input: zml.Tensor,
    routing: LocalRouting,
    gate_up: nn.Linear,
    down: nn.Linear,
    options: Options,
) zml.Tensor {
    validateOptions(options);
    stdx.debug.assert(input.dtype() == .bf16, "cute backend only supports bf16 inputs, got {}", .{input.dtype()});
    stdx.debug.assert(gate_up.bias == null and down.bias == null, "cute backend expects gate_up bias and down bias to be null", .{});
    const gq = gate_up.quantization orelse @panic("cute backend requires gate_up quantization to be set");
    const dq = down.quantization orelse @panic("cute backend requires down quantization to be set");
    stdx.debug.assert(gq.scheme == dq.scheme, "cute expects gate_up and down quantization scheme to match, got {} and {}", .{ gq.scheme, dq.scheme });

    const intermediate = @divExact(gate_up.weight.dim(1), options.activation.widthDivisor());
    const format: Format = switch (gq.scheme) {
        .mxfp4 => blk: {
            // Weight storage for mxfp4 in HF is expressed as u8 or i8
            stdx.debug.assert(gate_up.weight.dtype() == .u8 or gate_up.weight.dtype() == .i8, "cute expects gate_up weight dtype to be u8 or i8, got {}", .{gate_up.weight.dtype()});
            stdx.debug.assert(down.weight.dtype() == .u8 or down.weight.dtype() == .i8, "cute expects down weight dtype to be u8 or i8, got {}", .{down.weight.dtype()});
            // Check the boundary quantizer and CuTe GEMM tile constraints.
            switch (currentArch()) {
                .sm10x => {
                    stdx.debug.assert(options.activation == .swiglu, "cute SM10x MXFP4 backend only accepts swiglu activation, got {}", .{options.activation});
                    sm10x.validateMxfp4Shapes(down.weight.dim(1), intermediate);
                    // The SwiGLU clamp is a kernel parameter, but the routing weight is
                    // multiplied in the up epilogue, before the down projection: applying it
                    // after would have to move into the down epilogue or the reduction.
                    stdx.debug.assert(options.routing_weight_placement == .before_down, "cute MXFP4 backend only supports routing_weight_placement = .before_down, got {}", .{options.routing_weight_placement});
                },
                .sm120 => sm120.validateMxfp4Shapes(down.weight.dim(1), intermediate),
            }
            break :blk .mxfp4;
        },
        .mxfp8 => blk: {
            stdx.debug.assert(currentArch() == .sm10x, "cute MXFP8 backend requires SM100/SM103", .{});
            stdx.debug.assert(gate_up.weight.dtype() == .f8e4m3fn and down.weight.dtype() == .f8e4m3fn, "cute MXFP8 backend expects f8e4m3fn weights, got {} and {}", .{ gate_up.weight.dtype(), down.weight.dtype() });
            stdx.debug.assert(options.activation == .swiglu, "cute SM10x MXFP8 backend only accepts swiglu activation, got {}", .{options.activation});
            stdx.debug.assert(options.normalize.per_route_after_down == null, "cute SM10x MXFP8 backend does not support per_route_after_down normalization", .{});
            const h = down.weight.dim(1);
            const e = gate_up.weight.dim(.expert);
            sm10x.validateMxShapes(h, intermediate);
            stdx.debug.assert(gate_up.weight.dim(2) == h and down.weight.dim(2) == intermediate, "cute MXFP8 expects unpacked weights [e, 2*inter, h] and [e, h, inter], got {f} and {f}", .{ gate_up.weight.shape(), down.weight.shape() });
            stdx.debug.assert(gq.scales.dtype() == .i32 and dq.scales.dtype() == .i32, "cute MXFP8 expects packed i32 MN-major E8M0 scale words, got {} and {}", .{ gq.scales.dtype(), dq.scales.dtype() });
            stdx.debug.assert(gq.scales.rank() == 3 and gq.scales.dim(0) == e and gq.scales.dim(1) == @divExact(h, 128) and gq.scales.dim(2) == 2 * intermediate, "cute MXFP8 gate_up scales must be [{}, {}, {}], got {f}", .{ e, @divExact(h, 128), 2 * intermediate, gq.scales.shape() });
            stdx.debug.assert(dq.scales.rank() == 3 and dq.scales.dim(0) == e and dq.scales.dim(1) == @divExact(intermediate, 128) and dq.scales.dim(2) == h, "cute MXFP8 down scales must be [{}, {}, {}], got {f}", .{ e, @divExact(intermediate, 128), h, dq.scales.shape() });
            stdx.debug.assert(gq.global_scale == null and dq.global_scale == null, "cute MXFP8 backend does not support global_scale", .{});
            break :blk .mxfp8;
        },
        .nvfp4 => blk: {
            stdx.debug.assert(options.activation != .relu2 and options.normalize.per_route_after_down == null, "cute NVFP4 does not support relu2 or per-route normalization", .{});
            stdx.debug.assert(gq.swizzled_scales and dq.swizzled_scales, "cute NVFP4 backend expects swizzled block scales", .{});
            stdx.debug.assert(gate_up.weight.dtype() == .u8 and down.weight.dtype() == .u8, "cute NVFP4 backend expects packed u8 weights, got {} and {}", .{ gate_up.weight.dtype(), down.weight.dtype() });
            const scale = struct {
                fn f(global: ?Quantization.GlobalScale) zml.Tensor {
                    return (global orelse @panic("cute NVFP4 backend requires global and input scales")).asMultiplier();
                }
            }.f;
            // Activations are quantized row by row when asked to; the global scales then only
            // dequantize the weights. Otherwise they take the calibrated input scales.
            if (options.quantize_input) {
                stdx.debug.assert(options.activation == .capped_swiglu, "cute NVFP4 backend quantizes activations row by row around a capped swiglu, got {}", .{options.activation});
                stdx.debug.assert(gq.input_scale == null and dq.input_scale == null, "cute NVFP4 backend quantizes activations row by row without calibrated input scales", .{});
                break :blk .{ .nvfp4 = .{ .alpha1 = scale(gq.global_scale), .alpha2 = scale(dq.global_scale), .act = null } };
            }
            break :blk .{ .nvfp4 = .{
                .alpha1 = scale(gq.global_scale),
                .alpha2 = scale(dq.global_scale),
                .act = .{ scale(gq.input_scale), scale(dq.input_scale) },
            } };
        },
        else => stdx.debug.panic("cute backend only supports mxfp4, mxfp8 and nvfp4 quantization, got {}", .{gq.scheme}),
    };

    const hidden = down.weight.dim(1);
    const topk = routing.ids.dim(.topk);
    const experts = gate_up.weight.dim(.expert);
    const ids = routing.localIds().convert(.i32).reshape(.{ .token = .auto, .topk = topk });
    const tokens = ids.dim(.token);
    const routing_weights = routing.weights.convert(.f32).reshape(.{ tokens, topk });

    return switch (format) {
        .mxfp4 => mxfp4: {
            const a: common.Mxfp4Inputs = .{
                .x = input.reshape(.{ tokens, hidden }),
                .routing_weights = routing_weights,
                .w1 = gate_up.weight,
                .s1 = gq.scales,
                .w2 = down.weight,
                .s2 = dq.scales,
                .ids = ids,
            };
            break :mxfp4 switch (currentArch()) {
                .sm10x => sm10x.forwardMxfp4(tokens, hidden, intermediate, experts, topk, options.activation.swiglu.limit, a, null),
                .sm120 => sm120.forwardMxfp4(tokens, hidden, intermediate, experts, topk, a, .{
                    .activation = options.activation,
                    .normalize = if (options.normalize.per_route_after_down) |norm| .{ .norm = norm, .routing = routing } else null,
                    .routing_weight_placement = options.routing_weight_placement,
                }),
            };
        },
        .mxfp8 => sm10x.forwardMxfp8(.{
            .tokens = tokens,
            .hidden = hidden,
            .intermediate = intermediate,
            .experts = experts,
            .global_experts = @intCast(routing.global_num_experts),
            .topk = topk,
            .swiglu_limit = options.activation.swiglu.limit,
            .routing_weight_placement = options.routing_weight_placement,
            .inputs = .{
                .x = input.reshape(.{ tokens, hidden }),
                .routing_weights = routing_weights,
                .w1 = gate_up.weight,
                .s1 = gq.scales,
                .w2 = down.weight,
                .s2 = dq.scales,
                .ids = ids,
            },
        }),
        .nvfp4 => |f| nvfp4: {
            const a: common.Nvfp4Inputs = .{
                .x = input.reshape(.{ tokens, hidden }),
                .routing_weights = routing_weights,
                .ids = ids,
                .w1 = gate_up.weight,
                .s1 = gq.scales,
                .w2 = down.weight,
                .s2 = dq.scales,
                // `alpha` is per expert; `act` is one scale shared by every
                // expert, which the kernels read per expert.
                .alpha1 = f.alpha1.reshape(.{experts}),
                .alpha2 = f.alpha2.reshape(.{experts}),
                .act1 = if (f.act) |act| act[0].reshape(.{}).broad(.init(.{experts}, .f32)) else f.alpha1.reshape(.{experts}),
                .act2 = if (f.act) |act| act[1].reshape(.{}).broad(.init(.{experts}, .f32)) else f.alpha2.reshape(.{experts}),
            };
            const opts: common.Nvfp4Options = .{
                .activation = options.activation,
                .routing_weight_placement = options.routing_weight_placement,
                // Without calibrated input scales, activations are quantized row by row.
                .row_scaled = if (f.act == null) .{ .strategy = options.nvfp4_input_scale } else null,
            };
            break :nvfp4 switch (currentArch()) {
                .sm10x => common.forwardNvfp4(sm10x.nvfp4_persistent, tokens, hidden, intermediate, experts, topk, a, opts),
                .sm120 => common.forwardNvfp4(sm120.nvfp4_persistent, tokens, hidden, intermediate, experts, topk, a, opts),
            };
        },
    }.reshape(input.shape().dims()).withTags(input.shape());
}

/// The format-specific tensors: NVFP4's per-expert global scales. They stay
/// as given until the sharded body, so they split across ranks like the
/// weights.
const Format = union(enum) {
    mxfp4,
    mxfp8,
    nvfp4: struct {
        alpha1: zml.Tensor,
        alpha2: zml.Tensor,
        /// The calibrated input scales of the two GEMMs; null quantizes activations row by row.
        act: ?[2]zml.Tensor,
    },
};

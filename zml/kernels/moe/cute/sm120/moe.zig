//! SM120 CuTe MoE, NVFP4 x NVFP4: the shared pipeline of `common/moe.zig`
//! with the warp-MMA GEMMs of `persistent_nvfp4.zig`.
const ApiOptions = @import("zml/kernels/moe/api").Options;
const stdx = @import("stdx");

pub const nvfp4_persistent = @import("persistent_nvfp4.zig");

pub fn validateOptions(opts: ApiOptions) void {
    switch (opts.activation) {
        .swiglu => |swiglu| {
            stdx.debug.assert(swiglu.bias == null, "cute backend requires swiglu bias to be null", .{});
            stdx.debug.assert(swiglu.scale == null, "cute backend requires swiglu scale to be null", .{});
            stdx.debug.assert(opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{});
        },
        .capped_swiglu => stdx.debug.assert(opts.quantize_input or opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{}),
        .geglu_tanh => stdx.debug.assert(!opts.quantize_input and opts.nvfp4_input_scale == .largest_maps_to_six, "cute backend scales calibrated NVFP4 activation blocks by amax/6", .{}),
        else => stdx.debug.panic("cute SM120 backend only accepts swiglu, capped swiglu and geglu_tanh activations, got {}", .{opts.activation}),
    }
}

test {
    _ = nvfp4_persistent;
}

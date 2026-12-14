//! Hardware decode and encode support from NVDEC and NVENC, on NVIDIA GPUs.

const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");

const Capabilities = @import("Capabilities.zig");

const DeviceContext = extern struct {
    cuda_context: *anyopaque,
};

/// CUVIDDECODECAPS from ffnvcodec's dynlink_cuviddec.h.
const DecoderCaps = extern struct {
    codec_type: c_int,
    chroma_format: c_int,
    bit_depth_minus_8: c_uint,
    reserved1: [3]c_uint,
    is_supported: u8,
    nvdec_count: u8,
    output_format_mask: u16,
    max_width: c_uint,
    max_height: c_uint,
    max_macroblock_count: c_uint,
    min_width: u16,
    min_height: u16,
    histogram_supported: u8,
    counter_bit_depth: u8,
    max_histogram_bins: u16,
    reserved3: [10]c_uint,
};

const chroma_format_420 = 1;

pub fn capabilities(hardware: *ffmpeg.BufferRef, context: *const ffmpeg.HWDeviceContext) Capabilities {
    const device_context: *const DeviceContext = @ptrCast(@alignCast(context.hwctx));

    // FFmpeg loads libcuda and libnvcuvid at runtime too, so these are already in the process.
    var libcuda = std.DynLib.open("libcuda.so.1") catch return .none;
    defer libcuda.close();
    var libnvcuvid = std.DynLib.open("libnvcuvid.so.1") catch return .none;
    defer libnvcuvid.close();

    const push_context = libcuda.lookup(*const fn (*anyopaque) callconv(.c) c_int, "cuCtxPushCurrent_v2") orelse return .none;
    const pop_context = libcuda.lookup(*const fn (*?*anyopaque) callconv(.c) c_int, "cuCtxPopCurrent_v2") orelse return .none;
    const get_decoder_caps = libnvcuvid.lookup(*const fn (*DecoderCaps) callconv(.c) c_int, "cuvidGetDecoderCaps") orelse return .none;

    if (push_context(device_context.cuda_context) != 0) {
        return .none;
    }
    defer {
        var maybe_popped: ?*anyopaque = null;
        _ = pop_context(&maybe_popped);
    }

    var result: Capabilities = .none;
    for (std.enums.values(Capabilities.Codec)) |codec| {
        var caps = std.mem.zeroes(DecoderCaps);
        caps.codec_type = codecType(codec);
        caps.chroma_format = chroma_format_420;
        if (get_decoder_caps(&caps) == 0 and caps.is_supported != 0) {
            result.decode.insert(codec);
        }

        // NVENC only reports a missing encoder when a session opens.
        if (openEncoder(codec, "nvenc", hardware)) {
            result.encode.insert(codec);
        }
    }

    return result;
}

/// cudaVideoCodec from ffnvcodec's dynlink_cuviddec.h.
fn codecType(codec: Capabilities.Codec) c_int {
    switch (codec) {
        .h264 => {
            return 4;
        },
        .hevc => {
            return 8;
        },
        .vp9 => {
            return 10;
        },
        .av1 => {
            return 11;
        },
    }
}

fn openEncoder(codec: Capabilities.Codec, comptime suffix: []const u8, hardware: *ffmpeg.BufferRef) bool {
    var name_buffer: [32]u8 = undefined;
    const name = std.fmt.bufPrintSentinel(&name_buffer, "{t}_" ++ suffix, .{codec}, 0) catch unreachable;
    const encoder = ffmpeg.Codec.find_encoder_by_name(name) catch return false;

    const context = ffmpeg.Codec.Context.alloc(encoder) catch return false;
    defer context.free();

    context.width = 256;
    context.height = 256;
    context.time_base = .{ .num = 1, .den = 30 };
    context.pix_fmt = .NV12;
    context.hw_device_ctx = ffmpeg.av_buffer_ref(hardware);

    context.open(encoder, null) catch return false;
    return true;
}

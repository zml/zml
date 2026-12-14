//! The codecs a device decodes and encodes in hardware, with this build of FFmpeg.

const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

const av = @import("av.zig");
const cuda = @import("cuda.zig");
const vaapi = @import("vaapi.zig");
const videotoolbox = @import("videotoolbox.zig");
const vulkan = @import("vulkan.zig");

const Capabilities = @This();

decode: std.EnumSet(Codec),
encode: std.EnumSet(Codec),

pub const none: Capabilities = .{ .decode = .empty, .encode = .empty };

pub const Codec = enum {
    h264,
    hevc,
    av1,
    vp9,

    fn id(codec: Codec) ffmpeg.Codec.ID {
        switch (codec) {
            .h264 => {
                return .H264;
            },
            .hevc => {
                return .HEVC;
            },
            .av1 => {
                return .AV1;
            },
            .vp9 => {
                return .VP9;
            },
        }
    }
};

/// What `device` decodes and encodes in hardware, through `av.hardwareDevice`.
pub fn query(io: std.Io, device: zml.platform.Device) !Capabilities {
    var maybe_hardware = try av.hardwareDevice(io, device);
    defer ffmpeg.av_buffer_unref(&maybe_hardware);

    const hardware = maybe_hardware orelse return .none;
    const context: *const ffmpeg.HWDeviceContext = @ptrCast(@alignCast(hardware.data));

    var result = gpuCapabilities(hardware, context);
    for (std.enums.values(Codec)) |codec| {
        if (!buildDecodes(codec, context.type)) {
            result.decode.remove(codec);
        }
    }

    return result;
}

fn gpuCapabilities(hardware: *ffmpeg.BufferRef, context: *const ffmpeg.HWDeviceContext) Capabilities {
    switch (context.type) {
        .VIDEOTOOLBOX => {
            return videotoolbox.capabilities();
        },
        .CUDA => {
            return cuda.capabilities(hardware, context);
        },
        .VAAPI => {
            return vaapi.capabilities(context);
        },
        .VULKAN => {
            return vulkan.capabilities(context);
        },
        else => {
            return .none;
        },
    }
}

fn buildDecodes(codec: Codec, device_type: ffmpeg.HWDeviceType) bool {
    const decoder = ffmpeg.Codec.find_decoder(codec.id()) catch return false;

    var index: usize = 0;
    while (decoder.hw_config(index)) |config| : (index += 1) {
        const uses_device = config.methods & ffmpeg.Codec.HWConfig.METHOD_HW_DEVICE_CTX != 0;
        if (config.device_type == device_type and uses_device) {
            return true;
        }
    }

    return false;
}

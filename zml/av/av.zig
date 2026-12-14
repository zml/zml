const std = @import("std");

pub const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

pub const Capabilities = @import("Capabilities.zig");
const vaapi = @import("vaapi.zig");

const av = @This();

/// AV_CUDA_USE_PRIMARY_CONTEXT: decode in the CUDA context PJRT already runs in,
/// rather than in a second one competing for the same GPU.
const cuda_use_primary_context = 1;

/// The hardware decoder on `device`, or null to decode on the CPU.
/// Assign it to `Codec.Context.hw_device_ctx` before opening the decoder.
pub fn hardwareDevice(io: std.Io, device: zml.platform.Device) !?*ffmpeg.BufferRef {
    switch (device.platform.target) {
        .cuda => {
            // PJRT's local hardware id is the CUDA ordinal, under the same CUDA_VISIBLE_DEVICES.
            var ordinal: [16:0]u8 = @splat(0);
            _ = std.fmt.bufPrint(&ordinal, "{d}", .{device.localHardwareId()}) catch unreachable;

            return try ffmpeg.HWDeviceType.CUDA.create_device(&ordinal, cuda_use_primary_context);
        },
        .metal => {
            return try ffmpeg.HWDeviceType.VIDEOTOOLBOX.create_device(null, 0);
        },
        .oneapi => {
            return try vaapi.openDevice(io, .intel, device);
        },
        .rocm => {
            return try vaapi.openDevice(io, .amd, device);
        },
        else => {
            // No Vulkan device, or no Vulkan in this build (macOS): decode on the CPU.
            return ffmpeg.HWDeviceType.VULKAN.create_device(null, 0) catch null;
        },
    }
}

pub const Media = union(enum) {
    audio: Audio,
    video: Video,
    image: Image,

    pub const Audio = struct {
        samples: zml.Tensor,
    };

    pub const Video = struct {
        frames: zml.Tensor,
    };

    pub const Image = struct {
        pixels: zml.Tensor,
    };
};

test "the CPU platform decodes on Vulkan or the CPU, and has no external-ready stream" {
    const platform = zml.testing.env();
    if (platform.target != .cpu) {
        return error.SkipZigTest;
    }

    var maybe_device = try av.hardwareDevice(std.testing.io, platform.devices[0]);
    ffmpeg.av_buffer_unref(&maybe_device);

    try std.testing.expectEqual(null, try platform.devices[0].pjrt_device.streamForExternalReadyEvents(platform.pjrt_api));
}

test "Apple GPUs decode and encode H.264 in hardware" {
    const platform = zml.testing.env();
    if (platform.target != .metal) {
        return error.SkipZigTest;
    }

    const device_capabilities: av.Capabilities = try .query(std.testing.io, platform.devices[0]);

    try std.testing.expect(device_capabilities.decode.contains(.h264));
    try std.testing.expect(device_capabilities.decode.contains(.hevc));
    try std.testing.expect(device_capabilities.encode.contains(.h264));
}

//! VideoToolbox decoding. Its frames hold a CVPixelBuffer rather than pixels, so they are
//! downloaded to a host frame and copied like software frames.
const std = @import("std");

const c = @import("zml/av/ffmpeg").c;
const pjrt = @import("pjrt");
const zml = @import("zml");

const cpu = @import("cpu.zig");

pub fn openDecoderDevice(_: *const zml.Platform, _: *const pjrt.Device) ?*c.AVBufferRef {
    var maybe_context: ?*c.AVBufferRef = null;
    if (c.av_hwdevice_ctx_create(&maybe_context, c.AV_HWDEVICE_TYPE_VIDEOTOOLBOX, null, null, 0) < 0) {
        return null;
    }

    return maybe_context;
}

pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer) ![]zml.Buffer {
    if (frame.hw_frames_ctx == null) {
        return cpu.frameToBuffers(platform, device_index, frame, buffers);
    }

    var maybe_host: ?*c.AVFrame = c.av_frame_alloc();
    defer c.av_frame_free(&maybe_host);
    const host = maybe_host orelse return error.OutOfMemory;
    if (c.av_hwframe_transfer_data(host, frame, 0) < 0) {
        return error.HardwareFrameTransferFailed;
    }

    return cpu.frameToBuffers(platform, device_index, host, buffers);
}

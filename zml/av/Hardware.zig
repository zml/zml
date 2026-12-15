//! The FFmpeg hardware context on a zml device, the codecs it runs, and the bridge between
//! FFmpeg frames and `zml.Buffer`s. Without a hardware context, codecs run on the CPU.
//!
//! A frame is one u8 tensor, [byte_count]: its planes back to back without padding, as
//! `av_image_copy_to_buffer` and `av_samples_copy` lay them out with an alignment of 1. The
//! frame's format, size and sample count say how to read it, which is the processor's job.

const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

const Capabilities = @import("Capabilities.zig");
const vaapi = @import("vaapi.zig");

const Hardware = @This();

const log = std.log.scoped(.@"zml/av");

/// AV_CUDA_USE_PRIMARY_CONTEXT: decode in the CUDA context PJRT already runs in,
/// so frames and Buffers share an address space.
const cuda_use_primary_context = 1;

device: zml.platform.Device,
maybe_context: ?*ffmpeg.BufferRef,
capabilities: Capabilities,

/// Opens the hardware context on `device`, or none when it has no usable one.
pub fn open(io: std.Io, device: zml.platform.Device) Hardware {
    const maybe_context = openContext(io, device) catch |err| context: {
        log.warn("no hardware context on {f}, decoding and encoding on the CPU: {t}", .{ device, err });
        break :context null;
    };

    return .{
        .device = device,
        .maybe_context = maybe_context,
        .capabilities = capabilitiesOf(maybe_context),
    };
}

pub fn close(self: *Hardware) void {
    ffmpeg.av_buffer_unref(&self.maybe_context);
}

/// Runs `codec_context` on the hardware context, before it opens; a no-op without one.
pub fn attach(self: Hardware, codec_context: *ffmpeg.Codec.Context) error{OutOfMemory}!void {
    const context = self.maybe_context orelse return;
    codec_context.hw_device_ctx = ffmpeg.av_buffer_ref(context) orelse return error.OutOfMemory;
}

/// The bytes `frame` takes as a tensor.
pub fn byteSize(frame: *const ffmpeg.Frame) !usize {
    if (frame.width == 0) {
        return @intCast(try ffmpeg.wrap(ffmpeg.av_samples_get_buffer_size(null, frame.ch_layout.nb_channels, frame.nb_samples, frame.format.sample, 1)));
    }

    return @intCast(try ffmpeg.wrap(ffmpeg.av_image_get_buffer_size(softwareFormat(frame), frame.width, frame.height, 1)));
}

/// `frame` as a Buffer. Hardware frames go through host memory.
pub fn toBuffer(self: Hardware, allocator: std.mem.Allocator, io: std.Io, frame: *const ffmpeg.Frame) !zml.Buffer {
    const shape: zml.Shape = .init(.{try byteSize(frame)}, .u8);
    if (frame.hw_frames_ctx == null) {
        return try upload(allocator, io, self.device.platform, shape, frame);
    }

    const host_frame = try ffmpeg.Frame.alloc();
    defer host_frame.free();
    host_frame.format = .{ .pixel = softwareFormat(frame) };
    _ = try ffmpeg.wrap(ffmpeg.av_hwframe_transfer_data(host_frame, frame, 0));
    return try upload(allocator, io, self.device.platform, shape, host_frame);
}

/// Fills `frame` from `buffer`, the tensor `toBuffer` makes for it. The caller sets the frame's
/// format, size and sample count, and allocates hardware frames from their pool beforehand.
pub fn toFrame(allocator: std.mem.Allocator, io: std.Io, buffer: zml.Buffer, frame: *ffmpeg.Frame) !void {
    std.debug.assert(buffer.shape().byteSize() == try byteSize(frame));

    if (frame.hw_frames_ctx == null) {
        if (frame.buf[0] == null) {
            try frame.get_buffer(0);
        }
        return try download(allocator, io, buffer, frame);
    }

    const host_frame = try ffmpeg.Frame.alloc();
    defer host_frame.free();
    host_frame.format = .{ .pixel = softwareFormat(frame) };
    host_frame.width = frame.width;
    host_frame.height = frame.height;
    try host_frame.get_buffer(0);
    try download(allocator, io, buffer, host_frame);
    _ = try ffmpeg.wrap(ffmpeg.av_hwframe_transfer_data(frame, host_frame, 0));
}

fn openContext(io: std.Io, device: zml.platform.Device) !?*ffmpeg.BufferRef {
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
            // No Vulkan device, or no Vulkan in this build (macOS): the CPU.
            return ffmpeg.HWDeviceType.VULKAN.create_device(null, 0) catch null;
        },
    }
}

fn capabilitiesOf(maybe_context: ?*ffmpeg.BufferRef) Capabilities {
    const context = maybe_context orelse return .none;
    return Capabilities.query(context);
}

/// The format of the pixels, which hardware frames keep in their frames context.
fn softwareFormat(frame: *const ffmpeg.Frame) ffmpeg.PixelFormat {
    const frames = frame.hw_frames_ctx orelse return frame.format.pixel;
    const frames_context: *const ffmpeg.HWFramesContext = @ptrCast(@alignCast(frames.data));
    return frames_context.sw_format;
}

fn upload(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, shape: zml.Shape, frame: *const ffmpeg.Frame) !zml.Buffer {
    const staging = try allocator.alloc(u8, shape.byteSize());
    defer allocator.free(staging);

    if (frame.width == 0) {
        try copySamples(allocator, frame, staging, .to_staging);
    } else {
        const planes: *const [4]?[*]const u8 = @ptrCast(&frame.data);
        const linesizes: *const [4]c_int = frame.linesize[0..4];
        _ = try ffmpeg.wrap(ffmpeg.av_image_copy_to_buffer(staging.ptr, @intCast(staging.len), planes, linesizes, frame.format.pixel, frame.width, frame.height, 1));
    }

    return try zml.Buffer.fromBytes(io, platform, shape, staging);
}

fn download(allocator: std.mem.Allocator, io: std.Io, buffer: zml.Buffer, frame: *ffmpeg.Frame) !void {
    const staging = try allocator.alloc(u8, buffer.shape().byteSize());
    defer allocator.free(staging);
    try buffer.toSlice(io, .init(buffer.shape(), staging));

    if (frame.width == 0) {
        return try copySamples(allocator, frame, staging, .to_frame);
    }

    var packed_planes: [4]?[*]u8 = undefined;
    var packed_linesizes: [4]c_int = undefined;
    _ = try ffmpeg.wrap(ffmpeg.av_image_fill_arrays(&packed_planes, &packed_linesizes, staging.ptr, frame.format.pixel, frame.width, frame.height, 1));
    ffmpeg.av_image_copy(@ptrCast(&frame.data), frame.linesize[0..4], @ptrCast(&packed_planes), &packed_linesizes, frame.format.pixel, frame.width, frame.height);
}

fn copySamples(allocator: std.mem.Allocator, frame: *const ffmpeg.Frame, staging: []u8, direction: enum { to_staging, to_frame }) !void {
    const channels: usize = @intCast(frame.ch_layout.nb_channels);
    const packed_planes = try allocator.alloc(?[*]u8, channels);
    defer allocator.free(packed_planes);
    _ = try ffmpeg.wrap(ffmpeg.av_samples_fill_arrays(packed_planes.ptr, null, staging.ptr, frame.ch_layout.nb_channels, frame.nb_samples, frame.format.sample, 1));

    const frame_planes: [*]const ?[*]u8 = @ptrCast(frame.extended_data);
    switch (direction) {
        .to_staging => {
            _ = try ffmpeg.wrap(ffmpeg.av_samples_copy(packed_planes.ptr, frame_planes, 0, 0, frame.nb_samples, frame.ch_layout.nb_channels, frame.format.sample));
        },
        .to_frame => {
            _ = try ffmpeg.wrap(ffmpeg.av_samples_copy(frame_planes, packed_planes.ptr, 0, 0, frame.nb_samples, frame.ch_layout.nb_channels, frame.format.sample));
        },
    }
}

const std = @import("std");

pub const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

pub const Capabilities = @import("Capabilities.zig");
pub const Decoder = @import("Decoder.zig");
pub const Encoder = @import("Encoder.zig");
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

/// RGB frames, [..., height, width, 3] f32 in [0, 255], from NV12 frames, [..., height * 3 / 2, width] u8,
/// with the BT.601 limited-range matrix that FFmpeg's swscale uses by default.
pub fn nv12ToRgb(frames: zml.Tensor) zml.Tensor {
    const rank: i8 = frames.rank();
    std.debug.assert(rank >= 2);

    const height = @divExact(frames.dim(rank - 2) * 2, 3);
    const width = frames.dim(rank - 1);

    const luma = frames.slice(rank - 2, .{ .end = height }).convert(.f32).addConstant(-16.0).scale(255.0 / 219.0);

    const chroma_shape = frames.shape().setDim(rank - 2, @divExact(height, 2)).setDim(rank - 1, @divExact(width, 2)).append(.{2}).withDtype(.f32);
    const chroma = frames.slice(rank - 2, .{ .start = height }).convert(.f32).addConstant(-128.0).scale(255.0 / 224.0).reshape(chroma_shape);
    const blue_difference = chroma.slice(rank, .single(0)).stutter1d(rank - 2, 2).stutter1d(rank - 1, 2);
    const red_difference = chroma.slice(rank, .single(1)).stutter1d(rank - 2, 2).stutter1d(rank - 1, 2);

    const red = luma.add(red_difference.scale(1.402));
    const green = luma.sub(blue_difference.scale(0.344136)).sub(red_difference.scale(0.714136));
    const blue = luma.add(blue_difference.scale(1.772));

    const rgb = zml.Tensor.stack(&.{ red, green, blue }, .last, .channel);
    return rgb.clamp(zml.Tensor.scalar(0.0, .f32), zml.Tensor.scalar(255.0, .f32));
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

/// The codec the test round-trips: the device's hardware h264 encoder on Metal, MJPEG on the CPU.
fn roundTripCodec(target: zml.Target) ffmpeg.Codec.ID {
    switch (target) {
        .metal => {
            return .H264;
        },
        else => {
            return .MJPEG;
        },
    }
}

test "NV12 frames round-trip through the encoder and decoder, and convert to RGB like swscale" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (platform.target != .metal and platform.target != .cpu) {
        return error.SkipZigTest;
    }

    const width = 128;
    const height = 96;
    const frame_count = 8;
    const frame_shape: zml.Shape = .init(.{ height * 3 / 2, width }, .u8);

    var source: [height * 3 / 2 * width]u8 = undefined;
    for (0..height * 3 / 2) |row| {
        for (0..width) |column| {
            source[row * width + column] = @intCast(64 + (row + column) % 128);
        }
    }

    var frame_storage: [frame_count + 1]zml.Buffer = undefined;
    var frames: std.Io.Queue(zml.Buffer) = .init(&frame_storage);
    for (0..frame_count) |_| {
        try frames.putOne(io, try zml.Buffer.fromBytes(io, platform, frame_shape, &source));
    }
    frames.close(io);

    var encoder: Encoder = try .init(allocator, io, platform.devices[0], roundTripCodec(platform.target), width, height, .{ .num = 30, .den = 1 });
    defer encoder.deinit();
    var packet_storage: [64]*ffmpeg.Packet = undefined;
    var packets: std.Io.Queue(*ffmpeg.Packet) = .init(&packet_storage);
    try encoder.run(io, &frames, &packets);

    const parameters = try ffmpeg.Codec.Parameters.alloc();
    defer parameters.free();
    try parameters.from_context(encoder.context);

    var decoder: Decoder = try .init(allocator, io, platform.devices[0], parameters);
    defer decoder.deinit();
    var decoded_storage: [frame_count + 1]zml.Buffer = undefined;
    var decoded: std.Io.Queue(zml.Buffer) = .init(&decoded_storage);
    try decoder.run(io, &packets, &decoded);

    var decoded_frames: [frame_count + 1]zml.Buffer = undefined;
    const decoded_count = try decoded.get(io, &decoded_frames, 0);
    defer for (decoded_frames[0..decoded_count]) |*frame| {
        frame.deinit();
    };
    try std.testing.expectEqual(frame_count, decoded_count);

    var decoded_bytes: [source.len]u8 = undefined;
    try decoded_frames[0].toSlice(io, .init(frame_shape, &decoded_bytes));
    var error_sum: u64 = 0;
    for (source, decoded_bytes) |expected, actual| {
        error_sum += @abs(@as(i32, expected) - @as(i32, actual));
    }
    // Lossy codecs: the round trip only has to stay close on average.
    const mean_error = @as(f64, @floatFromInt(error_sum)) / @as(f64, @floatFromInt(source.len));
    try std.testing.expect(mean_error <= 2.0);

    if (platform.target == .metal) {
        try std.testing.expect(decoder.context.hw_frames_ctx != null);
    }

    const exe = try platform.compileFn(allocator, io, nv12ToRgb, .{zml.Tensor.fromShape(frame_shape)}, .{});
    defer exe.deinit();
    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    var results = try exe.results(allocator);
    defer results.deinit(allocator);
    args.set(.{decoded_frames[0]});
    exe.call(io, args, &results, .{ .wait = true });
    var rgb_buffer = results.get(zml.Buffer);
    defer rgb_buffer.deinit();
    var rgb: [height * width * 3]f32 = undefined;
    try rgb_buffer.toSlice(io, .init(rgb_buffer.shape(), std.mem.sliceAsBytes(&rgb)));

    const expected_rgb = try swscaleRgb(&decoded_bytes, width, height);
    var max_difference: f32 = 0;
    for (expected_rgb, rgb) |expected, actual| {
        max_difference = @max(max_difference, @abs(@as(f32, @floatFromInt(expected)) - actual));
    }
    // swscale rounds through fixed point.
    try std.testing.expect(max_difference <= 2.0);
}

/// FFmpeg's own NV12 to RGB24 conversion, the reference for `nv12ToRgb`.
fn swscaleRgb(nv12: []const u8, comptime width: usize, comptime height: usize) ![height * width * 3]u8 {
    const scaler = try ffmpeg.sws.Context.get(width, height, .NV12, width, height, .RGB24, .{ .POINT = true }, null, null, null);
    defer scaler.free();

    var rgb: [height * width * 3]u8 = undefined;
    const source_planes = [_][*]const u8{ nv12.ptr, nv12[width * height ..].ptr };
    const source_strides = [_]c_int{ width, width };
    const destination_planes = [_][*]u8{&rgb};
    const destination_strides = [_]c_int{width * 3};
    _ = try ffmpeg.wrap(ffmpeg.sws_scale(scaler, &source_planes, &source_strides, 0, height, &destination_planes, &destination_strides));
    return rgb;
}

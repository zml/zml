const std = @import("std");

pub const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

pub const Capabilities = @import("Capabilities.zig");
pub const Hardware = @import("Hardware.zig");

const av = @This();

pub const MultiMediaQueue = std.Io.Queue(*[]Media);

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

test "the CPU platform has no external-ready stream" {
    const platform = zml.testing.env();
    if (platform.target != .cpu) {
        return error.SkipZigTest;
    }

    var hardware: Hardware = .open(std.testing.io, platform.devices[0]);
    defer hardware.close();

    try std.testing.expectEqual(null, try platform.devices[0].pjrt_device.streamForExternalReadyEvents(platform.pjrt_api));
}

test "Apple GPUs decode and encode H.264 in hardware" {
    const platform = zml.testing.env();
    if (platform.target != .metal) {
        return error.SkipZigTest;
    }

    var hardware: Hardware = .open(std.testing.io, platform.devices[0]);
    defer hardware.close();

    try std.testing.expect(hardware.maybe_context != null);
    try std.testing.expect(hardware.capabilities.decode.contains(.h264));
    try std.testing.expect(hardware.capabilities.decode.contains(.hevc));
    try std.testing.expect(hardware.capabilities.encode.contains(.h264));
}

test "a decoded PNG becomes its packed bytes and comes back unchanged" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    var hardware: Hardware = .open(io, platform.devices[0]);
    defer hardware.close();

    const width = 33;
    const height = 17;
    const row_bytes = width * 3;
    const source = try ffmpeg.Frame.alloc();
    defer source.free();
    try allocTestFrame(source, .RGB24, width, height);
    for (0..height) |row| {
        for (0..row_bytes) |column| {
            source.data[0][row * @as(usize, @intCast(source.linesize[0])) + column] = @intCast((row * 7 + column * 3) % 256);
        }
    }

    const decoded = try ffmpeg.Frame.alloc();
    defer decoded.free();
    try roundTrip(hardware, try ffmpeg.Codec.find_encoder(.PNG), source, decoded);

    var pixels = try hardware.toBuffer(allocator, io, decoded);
    defer pixels.deinit();
    try zml.testing.expectEqualShapes(.init(.{height * row_bytes}, .u8), pixels.shape());

    var bytes: [height * row_bytes]u8 = undefined;
    try pixels.toSlice(io, .init(pixels.shape(), &bytes));
    for (0..height) |row| {
        try std.testing.expectEqualSlices(u8, source.data[0][row * @as(usize, @intCast(source.linesize[0])) ..][0..row_bytes], bytes[row * row_bytes ..][0..row_bytes]);
    }

    const restored = try ffmpeg.Frame.alloc();
    defer restored.free();
    restored.width = width;
    restored.height = height;
    restored.format = .{ .pixel = .RGB24 };
    try Hardware.toFrame(allocator, io, pixels, restored);
    for (0..height) |row| {
        try std.testing.expectEqualSlices(u8, source.data[0][row * @as(usize, @intCast(source.linesize[0])) ..][0..row_bytes], restored.data[0][row * @as(usize, @intCast(restored.linesize[0])) ..][0..row_bytes]);
    }
}

test "a YUV420P frame keeps its three planes back to back" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    var hardware: Hardware = .open(io, platform.devices[0]);
    defer hardware.close();

    const width = 33;
    const height = 17;
    const chroma_width = 17;
    const chroma_height = 9;
    const plane_widths = [3]usize{ width, chroma_width, chroma_width };
    const plane_heights = [3]usize{ height, chroma_height, chroma_height };
    const plane_offsets = [3]usize{ 0, width * height, width * height + chroma_width * chroma_height };

    const source = try ffmpeg.Frame.alloc();
    defer source.free();
    try allocTestFrame(source, .YUV420P, width, height);
    for (0..3) |plane| {
        for (0..plane_heights[plane]) |row| {
            for (0..plane_widths[plane]) |column| {
                source.data[plane][row * @as(usize, @intCast(source.linesize[plane])) + column] = @intCast((plane * 50 + row * 3 + column) % 256);
            }
        }
    }

    var frame = try hardware.toBuffer(allocator, io, source);
    defer frame.deinit();
    try zml.testing.expectEqualShapes(.init(.{width * height + 2 * chroma_width * chroma_height}, .u8), frame.shape());

    var bytes: [width * height + 2 * chroma_width * chroma_height]u8 = undefined;
    try frame.toSlice(io, .init(frame.shape(), &bytes));
    for (0..3) |plane| {
        for (0..plane_heights[plane]) |row| {
            const source_row = source.data[plane][row * @as(usize, @intCast(source.linesize[plane])) ..][0..plane_widths[plane]];
            try std.testing.expectEqualSlices(u8, source_row, bytes[plane_offsets[plane] + row * plane_widths[plane] ..][0..plane_widths[plane]]);
        }
    }
}

test "planar and interleaved audio frames keep their samples" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    var hardware: Hardware = .open(io, platform.devices[0]);
    defer hardware.close();

    const sample_count = 64;
    const planar = try ffmpeg.Frame.alloc();
    defer planar.free();
    try allocTestAudio(planar, .FLTP, sample_count);
    for (0..2) |channel| {
        const channel_samples: [*]f32 = @ptrCast(@alignCast(planar.data[channel]));
        for (0..sample_count) |sample| {
            channel_samples[sample] = @floatFromInt(channel * 1000 + sample);
        }
    }

    var planar_samples = try hardware.toBuffer(allocator, io, planar);
    defer planar_samples.deinit();
    try zml.testing.expectEqualShapes(.init(.{2 * sample_count * 4}, .u8), planar_samples.shape());
    var planar_values: [2 * sample_count]f32 = undefined;
    try planar_samples.toSlice(io, .init(planar_samples.shape(), std.mem.sliceAsBytes(&planar_values)));
    for (0..2) |channel| {
        for (0..sample_count) |sample| {
            try std.testing.expectEqual(@as(f32, @floatFromInt(channel * 1000 + sample)), planar_values[channel * sample_count + sample]);
        }
    }

    const interleaved = try ffmpeg.Frame.alloc();
    defer interleaved.free();
    try allocTestAudio(interleaved, .S16, sample_count);
    const interleaved_samples: [*]i16 = @ptrCast(@alignCast(interleaved.data[0]));
    for (0..sample_count * 2) |index| {
        interleaved_samples[index] = @intCast(@as(i32, @intCast(index)) - 64);
    }

    var interleaved_buffer = try hardware.toBuffer(allocator, io, interleaved);
    defer interleaved_buffer.deinit();
    try zml.testing.expectEqualShapes(.init(.{sample_count * 2 * 2}, .u8), interleaved_buffer.shape());

    const restored = try ffmpeg.Frame.alloc();
    defer restored.free();
    restored.nb_samples = sample_count;
    restored.format = .{ .sample = .S16 };
    ffmpeg.av_channel_layout_default(&restored.ch_layout, 2);
    try Hardware.toFrame(allocator, io, interleaved_buffer, restored);
    const restored_samples: [*]i16 = @ptrCast(@alignCast(restored.data[0]));
    try std.testing.expectEqualSlices(i16, interleaved_samples[0 .. sample_count * 2], restored_samples[0 .. sample_count * 2]);
}

test "an Apple GPU frame goes to a Buffer and back" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = zml.testing.env();
    if (platform.target != .metal) {
        return error.SkipZigTest;
    }

    var hardware: Hardware = .open(io, platform.devices[0]);
    defer hardware.close();

    const width = 128;
    const height = 96;
    const plane_heights = [2]usize{ height, height / 2 };
    const source = try ffmpeg.Frame.alloc();
    defer source.free();
    try allocTestFrame(source, .NV12, width, height);
    for (0..2) |plane| {
        for (0..plane_heights[plane]) |row| {
            for (0..width) |column| {
                source.data[plane][row * @as(usize, @intCast(source.linesize[plane])) + column] = @intCast(64 + (row + column) % 128);
            }
        }
    }

    const decoded = try ffmpeg.Frame.alloc();
    defer decoded.free();
    try roundTrip(hardware, try ffmpeg.Codec.find_encoder_by_name("h264_videotoolbox"), source, decoded);
    try std.testing.expect(decoded.hw_frames_ctx != null);

    var frame = try hardware.toBuffer(allocator, io, decoded);
    defer frame.deinit();
    try zml.testing.expectEqualShapes(.init(.{width * height * 3 / 2}, .u8), frame.shape());

    var bytes: [width * height * 3 / 2]u8 = undefined;
    try frame.toSlice(io, .init(frame.shape(), &bytes));
    try expectNv12Bytes(decoded, &bytes);

    const restored = try ffmpeg.Frame.alloc();
    defer restored.free();
    _ = try ffmpeg.wrap(ffmpeg.av_hwframe_get_buffer(decoded.hw_frames_ctx.?, restored, 0));
    try Hardware.toFrame(allocator, io, frame, restored);
    try expectNv12Bytes(restored, &bytes);
}

/// Requires `bytes` to be the NV12 planes of the hardware frame `frame`, rows without padding.
fn expectNv12Bytes(frame: *const ffmpeg.Frame, bytes: []const u8) !void {
    const host = try ffmpeg.Frame.alloc();
    defer host.free();
    _ = try ffmpeg.wrap(ffmpeg.av_hwframe_transfer_data(host, frame, 0));

    const width: usize = @intCast(frame.width);
    const height: usize = @intCast(frame.height);
    for (0..height * 3 / 2) |row| {
        const plane: usize = @intFromBool(row >= height);
        const plane_row = row - plane * height;
        try std.testing.expectEqualSlices(u8, host.data[plane][plane_row * @as(usize, @intCast(host.linesize[plane])) ..][0..width], bytes[row * width ..][0..width]);
    }
}

fn allocTestFrame(frame: *ffmpeg.Frame, format: ffmpeg.PixelFormat, width: c_int, height: c_int) !void {
    frame.width = width;
    frame.height = height;
    frame.format = .{ .pixel = format };
    frame.pts = 0;
    try frame.get_buffer(0);
}

fn allocTestAudio(frame: *ffmpeg.Frame, format: ffmpeg.SampleFormat, sample_count: c_int) !void {
    frame.nb_samples = sample_count;
    frame.format = .{ .sample = format };
    ffmpeg.av_channel_layout_default(&frame.ch_layout, 2);
    try frame.get_buffer(0);
}

/// Encodes `source` alone with `encoder`, then decodes it into `decoded` on `hardware`.
fn roundTrip(hardware: Hardware, encoder: *const ffmpeg.Codec, source: *const ffmpeg.Frame, decoded: *ffmpeg.Frame) !void {
    const encoding = try ffmpeg.Codec.Context.alloc(encoder);
    defer encoding.free();
    encoding.width = source.width;
    encoding.height = source.height;
    encoding.pix_fmt = source.format.pixel;
    encoding.time_base = .{ .num = 1, .den = 30 };
    encoding.framerate = .{ .num = 30, .den = 1 };
    try encoding.open(encoder, null);

    const packet = try ffmpeg.Packet.alloc();
    defer packet.free();
    try encoding.send_frame(source);
    try encoding.send_frame(null);
    try encoding.receive_packet(packet);

    const parameters = try ffmpeg.Codec.Parameters.alloc();
    defer parameters.free();
    try parameters.from_context(encoding);

    const decoder = try ffmpeg.Codec.find_decoder(parameters.codec_id);
    const decoding = try ffmpeg.Codec.Context.alloc(decoder);
    defer decoding.free();
    try decoding.parameters_to_context(parameters);
    try hardware.attach(decoding);
    try decoding.open(decoder, null);
    try decoding.send_packet(packet);
    try decoding.send_packet(null);
    try decoding.receive_frame(decoded);
}

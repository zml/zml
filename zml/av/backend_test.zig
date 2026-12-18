const std = @import("std");

const c = @import("zml/av/ffmpeg").c;
const zml = @import("zml");

const backend = @import("backend.zig");
const HardwarePool = @import("HardwarePool.zig");

fn decodeOne(codec_id: c.enum_AVCodecID, packet_bytes: []const u8, maybe_hardware_device: ?*c.AVBufferRef, configure: *const fn (*c.AVCodecContext) void) !*c.AVFrame {
    const decoder = c.avcodec_find_decoder(codec_id) orelse return error.NoDecoder;
    var maybe_context: ?*c.AVCodecContext = c.avcodec_alloc_context3(decoder);
    defer c.avcodec_free_context(&maybe_context);
    const context = maybe_context orelse return error.OutOfMemory;

    configure(context);
    if (maybe_hardware_device) |hardware_device| {
        context.hw_device_ctx = c.av_buffer_ref(hardware_device);
    }

    if (c.avcodec_open2(context, decoder, null) < 0) {
        return error.OpenFailed;
    }

    var maybe_packet: ?*c.AVPacket = c.av_packet_alloc();
    defer c.av_packet_free(&maybe_packet);
    const packet = maybe_packet orelse return error.OutOfMemory;
    if (c.av_new_packet(packet, @intCast(packet_bytes.len)) < 0) {
        return error.OutOfMemory;
    }

    @memcpy(packet.data[0..packet_bytes.len], packet_bytes);

    if (c.avcodec_send_packet(context, packet) < 0 or c.avcodec_send_packet(context, null) < 0) {
        return error.DecodeFailed;
    }

    var maybe_frame: ?*c.AVFrame = c.av_frame_alloc();
    const frame = maybe_frame orelse return error.OutOfMemory;
    errdefer c.av_frame_free(&maybe_frame);
    if (c.avcodec_receive_frame(context, frame) < 0) {
        return error.DecodeFailed;
    }

    return frame;
}

fn defaultDecoder(_: *c.AVCodecContext) void {}

fn monoPcm(context: *c.AVCodecContext) void {
    context.sample_rate = 48000;
    c.av_channel_layout_default(&context.ch_layout, 1);
}

/// Where a plane sits in the buffers: which block, and at which byte.
const PlaneLocation = struct {
    block: usize,
    offset: usize,
    pitch: usize,
};

fn planeLocation(frame: *c.AVFrame, plane: c_int) PlaneLocation {
    const reference = c.av_frame_get_plane_buffer(frame, plane) orelse unreachable;
    const block = for (frame.buf, 0..) |maybe_block, index| {
        if (maybe_block == reference) {
            break index;
        }
    } else unreachable;

    const plane_index: usize = @intCast(plane);
    return .{
        .block = block,
        .offset = @intFromPtr(frame.data[plane_index]) - @intFromPtr(reference.*.data),
        .pitch = @intCast(frame.linesize[plane_index]),
    };
}

test "video blocks hold the decoded pixels, decoded in software or in hardware" {
    const platform = zml.testing.env();
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    const sample = @embedFile("testdata/sample.h264");

    var maybe_software: ?*c.AVFrame = try decodeOne(c.AV_CODEC_ID_H264, sample, null, &defaultDecoder);
    defer c.av_frame_free(&maybe_software);
    const software = maybe_software orelse unreachable;

    var software_storage: [c.AV_NUM_DATA_POINTERS]zml.Buffer = undefined;
    const software_buffers = try backend.frameToBuffers(platform, 0, software, &software_storage);
    defer for (software_buffers) |*buffer| {
        buffer.deinit();
    };

    const width: usize = @intCast(software.width);
    const height: usize = @intCast(software.height);
    const software_luma = planeLocation(software, 0);
    var expected_rows = try allocator.alloc(u8, height * width);
    defer allocator.free(expected_rows);
    for (0..height) |row| {
        @memcpy(expected_rows[row * width ..][0..width], software.data[0][row * software_luma.pitch ..][0..width]);
    }

    // The buffers alone must keep the frame's memory alive.
    c.av_frame_free(&maybe_software);
    try expectRows(io, platform, software_buffers, software_luma, expected_rows, width);

    var hardware_pool = try HardwarePool.init(allocator, platform);
    defer hardware_pool.deinit(allocator);
    const device = hardware_pool.acquire(0) orelse {
        // Only the CPU platform may lack a hardware decoder; on a GPU a missing context is a bug.
        try std.testing.expectEqual(.cpu, platform.target);
        return;
    };
    defer HardwarePool.release(device);
    try std.testing.expectEqual(&hardware_pool.devices[0], device);

    var maybe_hardware: ?*c.AVFrame = try decodeOne(c.AV_CODEC_ID_H264, sample, device.maybe_context, &defaultDecoder);
    defer c.av_frame_free(&maybe_hardware);
    const hardware = maybe_hardware orelse unreachable;
    try std.testing.expect(hardware.hw_frames_ctx != null);

    var hardware_storage: [c.AV_NUM_DATA_POINTERS]zml.Buffer = undefined;
    const hardware_buffers = try backend.frameToBuffers(platform, 0, hardware, &hardware_storage);
    defer for (hardware_buffers) |*buffer| {
        buffer.deinit();
    };

    var maybe_layout: ?*c.AVFrame = c.av_frame_alloc();
    defer c.av_frame_free(&maybe_layout);
    const hardware_luma = try lumaLocation(hardware, maybe_layout orelse unreachable);

    // H.264 decoding is bit-exact, so the hardware luma rows equal the software ones.
    c.av_frame_free(&maybe_hardware);
    try expectRows(io, platform, hardware_buffers, hardware_luma, expected_rows, width);
}

/// A frame without plane pointers (VideoToolbox) is downloaded to a host frame first, so its
/// planes sit where a download puts them.
fn lumaLocation(frame: *c.AVFrame, layout: *c.AVFrame) !PlaneLocation {
    if (frame.data[0] != null) {
        return planeLocation(frame, 0);
    }

    try std.testing.expect(c.av_hwframe_transfer_data(layout, frame, 0) >= 0);
    return planeLocation(layout, 0);
}

fn expectRows(io: std.Io, platform: *const zml.Platform, buffers: []const zml.Buffer, location: PlaneLocation, expected_rows: []const u8, width: usize) !void {
    const bytes = try slotBytes(io, platform, buffers[location.block], 0);
    defer std.testing.allocator.free(bytes);

    for (0..expected_rows.len / width) |row| {
        try std.testing.expectEqualSlices(
            u8,
            expected_rows[row * width ..][0..width],
            bytes[location.offset + row * location.pitch ..][0..width],
        );
    }
}

fn slotBytes(io: std.Io, platform: *const zml.Platform, buffer: zml.Buffer, device_index: usize) ![]u8 {
    const all_slots = try buffer.toSliceAlloc(std.testing.allocator, io);
    defer all_slots.free(std.testing.allocator);

    const slot_size: usize = @intCast(buffer.shape().dim(.byte));
    const start = backend.slot(platform, device_index) * slot_size;
    return std.testing.allocator.dupe(u8, all_slots.constItems(u8)[start..][0..slot_size]);
}

test "audio blocks hold the decoded samples" {
    const platform = zml.testing.env();
    const io = std.testing.io;

    var samples: [4096]u8 = undefined;
    for (&samples, 0..) |*byte, index| {
        byte.* = @truncate(index % 251);
    }

    var maybe_frame: ?*c.AVFrame = try decodeOne(c.AV_CODEC_ID_PCM_S16LE, &samples, null, &monoPcm);
    defer c.av_frame_free(&maybe_frame);
    const frame = maybe_frame orelse unreachable;

    var storage: [c.AV_NUM_DATA_POINTERS]zml.Buffer = undefined;
    // The last device, so a slot mix-up on multi-device platforms reads a placeholder and fails.
    const device_index = platform.devices.len - 1;
    const buffers = try backend.frameToBuffers(platform, device_index, frame, &storage);
    defer for (buffers) |*buffer| {
        buffer.deinit();
    };
    const location = planeLocation(frame, 0);
    c.av_frame_free(&maybe_frame);

    const bytes = try slotBytes(io, platform, buffers[location.block], device_index);
    defer std.testing.allocator.free(bytes);
    try std.testing.expectEqualSlices(u8, &samples, bytes[location.offset..][0..samples.len]);
}

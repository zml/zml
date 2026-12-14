//! Decodes packets into NV12 frames on a zml device: on its hardware decoder when it has one,
//! on the CPU otherwise. Each frame is a `zml.Buffer` of shape [height * 3 / 2, width], u8.

const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

const av = @import("av.zig");

const Decoder = @This();

const log = std.log.scoped(.@"zml/av");

allocator: std.mem.Allocator,
platform: *const zml.Platform,
context: *ffmpeg.Codec.Context,
decoded: *ffmpeg.Frame,
transferred: *ffmpeg.Frame,
converted: *ffmpeg.Frame,
scaler: *ffmpeg.sws.Context,
staging: std.ArrayList(u8),

pub fn init(allocator: std.mem.Allocator, io: std.Io, device: zml.platform.Device, parameters: *const ffmpeg.Codec.Parameters) !Decoder {
    const codec = try ffmpeg.Codec.find_decoder(parameters.codec_id);

    const context = try ffmpeg.Codec.Context.alloc(codec);
    errdefer context.free();
    try context.parameters_to_context(parameters);

    // FFmpeg decodes on the CPU when the device has no hardware decoder for this codec.
    context.hw_device_ctx = av.hardwareDevice(io, device) catch |err| hardware: {
        log.warn("no hardware decoder on {f}, decoding on the CPU: {t}", .{ device, err });
        break :hardware null;
    };
    try context.open(codec, null);

    const decoded = try ffmpeg.Frame.alloc();
    errdefer decoded.free();
    const transferred = try ffmpeg.Frame.alloc();
    errdefer transferred.free();
    const converted = try ffmpeg.Frame.alloc();
    errdefer converted.free();
    const scaler = try ffmpeg.sws.Context.alloc();

    return .{
        .allocator = allocator,
        .platform = device.platform,
        .context = context,
        .decoded = decoded,
        .transferred = transferred,
        .converted = converted,
        .scaler = scaler,
        .staging = .empty,
    };
}

pub fn deinit(self: *Decoder) void {
    self.staging.deinit(self.allocator);
    self.scaler.free();
    self.converted.free();
    self.transferred.free();
    self.decoded.free();
    self.context.free();
}

/// Decodes the packets of `packets` until it closes, then flushes and closes `frames`.
/// Takes ownership of each packet; the consumer owns each frame.
pub fn run(self: *Decoder, io: std.Io, packets: *std.Io.Queue(*ffmpeg.Packet), frames: *std.Io.Queue(zml.Buffer)) !void {
    defer frames.close(io);

    while (true) {
        const packet = packets.getOne(io) catch |err| switch (err) {
            error.Closed => {
                break;
            },
            else => |other| {
                return other;
            },
        };
        defer packet.free();

        try self.context.send_packet(packet);
        try self.drain(io, frames);
    }

    try self.context.send_packet(null);
    try self.drain(io, frames);
}

fn drain(self: *Decoder, io: std.Io, frames: *std.Io.Queue(zml.Buffer)) !void {
    while (true) {
        self.context.receive_frame(self.decoded) catch |err| switch (err) {
            error.WouldBlock, error.EndOfFile => {
                return;
            },
            else => |other| {
                return other;
            },
        };
        defer self.decoded.unref();

        var frame = try self.upload(io, try self.nv12());
        errdefer frame.deinit();
        try frames.putOne(io, frame);
    }
}

/// The decoded frame in host memory, as NV12.
fn nv12(self: *Decoder) !*const ffmpeg.Frame {
    var host_frame: *const ffmpeg.Frame = self.decoded;
    if (self.decoded.hw_frames_ctx != null) {
        self.transferred.unref();
        _ = try ffmpeg.wrap(ffmpeg.av_hwframe_transfer_data(self.transferred, self.decoded, 0));
        host_frame = self.transferred;
    }

    if (host_frame.format.pixel == .NV12) {
        return host_frame;
    }

    self.converted.unref();
    self.converted.width = host_frame.width;
    self.converted.height = host_frame.height;
    self.converted.format = .{ .pixel = .NV12 };
    _ = try ffmpeg.wrap(ffmpeg.sws_scale_frame(self.scaler, self.converted, host_frame));
    return self.converted;
}

fn upload(self: *Decoder, io: std.Io, frame: *const ffmpeg.Frame) !zml.Buffer {
    const width: usize = @intCast(frame.width);
    const height: usize = @intCast(frame.height);
    if (width % 2 != 0 or height % 2 != 0) {
        return error.OddFrameSize;
    }

    try self.staging.resize(self.allocator, width * height * 3 / 2);
    const planes = [_]struct { rows: usize, index: usize }{ .{ .rows = height, .index = 0 }, .{ .rows = height / 2, .index = 1 } };
    var offset: usize = 0;
    for (planes) |plane| {
        const stride: usize = @intCast(frame.linesize[plane.index]);
        for (0..plane.rows) |row| {
            @memcpy(self.staging.items[offset..][0..width], frame.data[plane.index][row * stride ..][0..width]);
            offset += width;
        }
    }
    std.debug.assert(offset == self.staging.items.len);

    // shortcut: copies through host memory and replicates on every device; zero-copy device views come next.
    return try zml.Buffer.fromBytes(io, self.platform, .init(.{ height * 3 / 2, width }, .u8), self.staging.items);
}

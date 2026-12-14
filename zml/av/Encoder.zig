//! Encodes NV12 frames, `zml.Buffer`s of shape [height * 3 / 2, width] u8, into packets on a
//! zml device: on its hardware encoder when it has one for the codec, on the CPU otherwise.

const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

const av = @import("av.zig");

const Encoder = @This();

const log = std.log.scoped(.@"zml/av");

allocator: std.mem.Allocator,
context: *ffmpeg.Codec.Context,
nv12: *ffmpeg.Frame,
converted: *ffmpeg.Frame,
scaler: *ffmpeg.sws.Context,
staging: []u8,
next_pts: i64,

pub fn init(allocator: std.mem.Allocator, io: std.Io, device: zml.platform.Device, codec_id: ffmpeg.Codec.ID, width: u32, height: u32, frame_rate: ffmpeg.Rational) !Encoder {
    std.debug.assert(width % 2 == 0 and height % 2 == 0);

    var maybe_hardware = av.hardwareDevice(io, device) catch |err| hardware: {
        log.warn("no hardware encoder on {f}, encoding on the CPU: {t}", .{ device, err });
        break :hardware null;
    };
    defer ffmpeg.av_buffer_unref(&maybe_hardware);

    const encoder = hardwareEncoder(codec_id, maybe_hardware) orelse try ffmpeg.Codec.find_encoder(codec_id);
    const context = try ffmpeg.Codec.Context.alloc(encoder);
    errdefer context.free();

    context.width = @intCast(width);
    context.height = @intCast(height);
    context.framerate = frame_rate;
    context.time_base = .{ .num = frame_rate.den, .den = frame_rate.num };
    context.pix_fmt = try pixelFormat(encoder);
    if (maybe_hardware) |hardware| {
        context.hw_device_ctx = ffmpeg.av_buffer_ref(hardware);
    }
    try context.open(encoder, null);

    const nv12 = try ffmpeg.Frame.alloc();
    errdefer nv12.free();
    const converted = try ffmpeg.Frame.alloc();
    errdefer converted.free();
    const scaler = try ffmpeg.sws.Context.alloc();
    errdefer scaler.free();

    nv12.width = @intCast(width);
    nv12.height = @intCast(height);
    nv12.format = .{ .pixel = .NV12 };
    try nv12.get_buffer(0);

    return .{
        .allocator = allocator,
        .context = context,
        .nv12 = nv12,
        .converted = converted,
        .scaler = scaler,
        .staging = try allocator.alloc(u8, width * height * 3 / 2),
        .next_pts = 0,
    };
}

pub fn deinit(self: *Encoder) void {
    self.allocator.free(self.staging);
    self.scaler.free();
    self.converted.free();
    self.nv12.free();
    self.context.free();
}

/// Encodes the frames of `frames` until it closes, then flushes and closes `packets`.
/// Takes ownership of each frame; the consumer owns each packet.
pub fn run(self: *Encoder, io: std.Io, frames: *std.Io.Queue(zml.Buffer), packets: *std.Io.Queue(*ffmpeg.Packet)) !void {
    defer packets.close(io);

    while (true) {
        var frame = frames.getOne(io) catch |err| switch (err) {
            error.Closed => {
                break;
            },
            else => |other| {
                return other;
            },
        };
        defer frame.deinit();

        try self.send(io, frame);
        try self.drain(io, packets);
    }

    try self.context.send_frame(null);
    try self.drain(io, packets);
}

fn send(self: *Encoder, io: std.Io, frame: zml.Buffer) !void {
    const width: usize = @intCast(self.context.width);
    const height: usize = @intCast(self.context.height);
    std.debug.assert(frame.shape().dim(0) == height * 3 / 2 and frame.shape().dim(1) == width);

    // shortcut: copies through host memory; zero-copy device frames come next.
    try frame.toSlice(io, .init(frame.shape(), self.staging));

    try self.nv12.make_writable();
    const planes = [_]struct { rows: usize, index: usize }{ .{ .rows = height, .index = 0 }, .{ .rows = height / 2, .index = 1 } };
    var offset: usize = 0;
    for (planes) |plane| {
        const stride: usize = @intCast(self.nv12.linesize[plane.index]);
        for (0..plane.rows) |row| {
            @memcpy(self.nv12.data[plane.index][row * stride ..][0..width], self.staging[offset..][0..width]);
            offset += width;
        }
    }

    self.nv12.pts = self.next_pts;
    self.next_pts += 1;

    if (self.context.pix_fmt == .NV12) {
        try self.context.send_frame(self.nv12);
        return;
    }

    self.converted.unref();
    self.converted.width = self.nv12.width;
    self.converted.height = self.nv12.height;
    self.converted.format = .{ .pixel = self.context.pix_fmt };
    _ = try ffmpeg.wrap(ffmpeg.sws_scale_frame(self.scaler, self.converted, self.nv12));
    self.converted.pts = self.nv12.pts;
    try self.context.send_frame(self.converted);
}

fn drain(self: *Encoder, io: std.Io, packets: *std.Io.Queue(*ffmpeg.Packet)) !void {
    while (true) {
        const packet = try ffmpeg.Packet.alloc();
        errdefer packet.free();

        self.context.receive_packet(packet) catch |err| switch (err) {
            error.WouldBlock, error.EndOfFile => {
                packet.free();
                return;
            },
            else => |other| {
                return other;
            },
        };
        try packets.putOne(io, packet);
    }
}

/// The device's own encoder for `codec_id`, such as h264_nvenc, when this build has it.
fn hardwareEncoder(codec_id: ffmpeg.Codec.ID, maybe_hardware: ?*ffmpeg.BufferRef) ?*const ffmpeg.Codec {
    const hardware = maybe_hardware orelse return null;
    const context: *const ffmpeg.HWDeviceContext = @ptrCast(@alignCast(hardware.data));
    const suffix = encoderSuffix(context.type) orelse return null;

    var name_buffer: [64]u8 = undefined;
    const name = std.fmt.bufPrintSentinel(&name_buffer, "{s}_{s}", .{ std.mem.span(ffmpeg.avcodec_get_name(codec_id)), suffix }, 0) catch return null;
    return ffmpeg.Codec.find_encoder_by_name(name) catch null;
}

fn encoderSuffix(device_type: ffmpeg.HWDeviceType) ?[]const u8 {
    switch (device_type) {
        .CUDA => {
            return "nvenc";
        },
        .VIDEOTOOLBOX => {
            return "videotoolbox";
        },
        .VAAPI => {
            return "vaapi";
        },
        .VULKAN => {
            return "vulkan";
        },
        else => {
            return null;
        },
    }
}

/// NV12 when the encoder takes it, so frames go in without conversion.
fn pixelFormat(encoder: *const ffmpeg.Codec) !ffmpeg.PixelFormat {
    const formats = try encoder.supported_config(ffmpeg.PixelFormat, .PIX_FORMAT);
    if (formats.len == 0 or std.mem.indexOfScalar(ffmpeg.PixelFormat, formats, .NV12) != null) {
        return .NV12;
    }

    return formats[0];
}

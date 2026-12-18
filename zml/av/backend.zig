//! Picks the backend of the PJRT platform. Every backend has the same two functions:
//!   openDecoderDevice: the FFmpeg hardware device context for one PJRT device, null for software.
//!   frameToBuffers: one zml.Buffer per memory block (AVBufferRef) of a decoded frame, on the
//!   device that holds it. The frame's own data and linesize say where each plane sits in those
//!   bytes, so the graph slices the planes itself, whatever the media.
//!
//! A zml.Buffer spans every device of the platform, so each buffer is u8 [device, byte], sharded on
//! device: the block fills the slot of its device and the other slots are placeholders, never read
//! as data. Programs consume one frame per device, and moving a frame to other devices is the
//! caller's choice.
const std = @import("std");

const c = @import("zml/av/ffmpeg").c;
const pjrt = @import("pjrt");
const zml = @import("zml");

pub const cpu = @import("backend/cpu.zig");
pub const cuda = @import("backend/cuda.zig");
pub const metal = @import("backend/metal.zig");

pub fn openDecoderDevice(platform: *const zml.Platform, pjrt_device: *const pjrt.Device) ?*c.AVBufferRef {
    switch (platform.target) {
        .cuda => {
            return cuda.openDecoderDevice(platform, pjrt_device);
        },
        .metal => {
            return metal.openDecoderDevice(platform, pjrt_device);
        },
        else => {
            // shortcut: ROCm and oneAPI decode in software until the ffmpeg module builds VA-API.
            return cpu.openDecoderDevice(platform, pjrt_device);
        },
    }
}

/// `device_index` indexes `platform.devices`; for a hardware frame it must be the device of the
/// decoder's context. Never waits; the buffers keep the frame's memory alive while PJRT reads it.
pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer) ![]zml.Buffer {
    switch (platform.target) {
        .cuda => {
            return cuda.frameToBuffers(platform, device_index, frame, buffers);
        },
        .metal => {
            return metal.frameToBuffers(platform, device_index, frame, buffers);
        },
        else => {
            return cpu.frameToBuffers(platform, device_index, frame, buffers);
        },
    }
}

/// The slot of `platform.devices[device_index]` along the device axis of the buffers.
pub fn slot(platform: *const zml.Platform, device_index: usize) usize {
    for (platform.replicated_mesh.devicesInCanonicalOrder(), 0..) |device, position| {
        if (device.id == device_index) {
            return position;
        }
    }

    unreachable;
}

/// Wraps `shard`, u8 [1, byte_count] on `platform.devices[device_index]`, into a buffer with one
/// slot per device; the other slots are uninitialized placeholders. Owns `shard` on success.
pub fn assemble(platform: *const zml.Platform, device_index: usize, byte_count: usize, shard: *pjrt.Buffer) !zml.Buffer {
    const mesh = platform.replicated_mesh;
    const devices = mesh.devicesInCanonicalOrder();
    const shape = zml.Shape.init(.{ .device = devices.len, .byte = byte_count }, .u8).withPartitioning(mesh, .{ .device = .all });
    const dims = [_]i64{ 1, @intCast(byte_count) };

    var shards: [zml.Buffer.MAX_NUM_SHARDS]*pjrt.Buffer = undefined;
    var filled: usize = 0;
    errdefer for (shards[0..filled]) |filled_shard| {
        if (filled_shard != shard) {
            filled_shard.deinit(platform.pjrt_api);
        }
    };

    // shortcut: placeholders are allocated per frame; keep one per device and size if profiles show it.
    for (devices, shards[0..devices.len]) |device, *device_shard| {
        if (device.id == device_index) {
            device_shard.* = shard;
        } else {
            device_shard.* = try platform.pjrt_client.createUninitializedBuffer(platform.pjrt_api, .{
                .dims = &dims,
                .element_type = .u8,
                .layout = platform.defaultMemoryLayout(&dims, .u8),
                .dst = .{ .device = platform.devices[device.id].pjrt_device },
            });
        }

        filled += 1;
    }

    return .fromPjrtBuffers(platform, shape, shards[0..devices.len]);
}

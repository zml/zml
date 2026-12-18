//! Software decoding: frames are in host memory, and each block is copied to its device.
const std = @import("std");

const c = @import("zml/av/ffmpeg").c;
const pjrt = @import("pjrt");
const zml = @import("zml");

const backend = @import("../backend.zig");

pub fn openDecoderDevice(_: *const zml.Platform, _: *const pjrt.Device) ?*c.AVBufferRef {
    return null;
}

pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer) ![]zml.Buffer {
    var count: usize = 0;
    errdefer for (buffers[0..count]) |*buffer| {
        buffer.deinit();
    };

    for (frame.buf) |maybe_reference| {
        const reference = maybe_reference orelse break;
        buffers[count] = try copyBlock(platform, device_index, reference);
        count += 1;
    }

    return buffers[0..count];
}

fn copyBlock(platform: *const zml.Platform, device_index: usize, reference: *c.AVBufferRef) !zml.Buffer {
    const dims = [_]i64{ 1, @intCast(reference.size) };
    const shard, const maybe_done = try platform.pjrt_client.bufferFromHostBuffer(platform.pjrt_api, .{
        .data = reference.data,
        .buffer_type = .u8,
        .dims = &dims,
        .byte_strides = null,
        .layout = platform.defaultMemoryLayout(&dims, .u8),
        .host_buffer_semantics = .ImmutableUntilTransferCompletes,
        .dst = .{ .device = platform.devices[device_index].pjrt_device },
    });
    errdefer shard.deinit(platform.pjrt_api);

    // PJRT reads the host bytes until `done` fires, so the block is held until then.
    if (maybe_done) |done| {
        defer done.deinit(platform.pjrt_api);

        const held = c.av_buffer_ref(reference) orelse return error.OutOfMemory;
        done.onReady(platform.pjrt_api, c.AVBufferRef, releaseBlock, held) catch |err| {
            var maybe_held: ?*c.AVBufferRef = held;
            c.av_buffer_unref(&maybe_held);
            return err;
        };
    }

    return backend.assemble(platform, device_index, reference.size, shard);
}

// shortcut: a failed transfer's PJRT error is leaked, the callback has no Api to free it with;
// pass the platform along if transfers ever fail in practice.
fn releaseBlock(_: ?*pjrt.Error, reference: *c.AVBufferRef) void {
    var maybe_reference: ?*c.AVBufferRef = reference;
    c.av_buffer_unref(&maybe_reference);
}

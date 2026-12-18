//! NVDEC decoding. Frames stay in device memory, allocated in the CUDA primary context XLA uses
//! and written on PJRT's stream, so XLA views each block in place, ordered after the decoder's copy.
const std = @import("std");

const c = @import("zml/av/ffmpeg").c;
const pjrt = @import("pjrt");
const zml = @import("zml");

const backend = @import("../backend.zig");
const cpu = @import("cpu.zig");

/// libavutil/hwcontext_cuda.h's AVCUDADeviceContext, declared here because that header needs
/// cuda.h to translate. Public and stable in FFmpeg's ABI.
const CudaDeviceContext = extern struct {
    cuda_context: ?*anyopaque,
    stream: ?*anyopaque,
    internal: ?*anyopaque,
};

/// AV_CUDA_USE_PRIMARY_CONTEXT, from the same header.
const use_primary_context: c_int = 1 << 0;

pub fn openDecoderDevice(platform: *const zml.Platform, pjrt_device: *const pjrt.Device) ?*c.AVBufferRef {
    // PJRT and FFmpeg share the process, so the CUDA ordinal means the same device to both under
    // CUDA_VISIBLE_DEVICES. Without libcuda this fails and the device decodes in software.
    var ordinal: [16]u8 = undefined;
    const ordinal_z = std.fmt.bufPrintSentinel(&ordinal, "{d}", .{pjrt_device.localHardwareId(platform.pjrt_api)}, 0) catch unreachable;

    var maybe_context: ?*c.AVBufferRef = null;
    if (c.av_hwdevice_ctx_create(&maybe_context, c.AV_HWDEVICE_TYPE_CUDA, ordinal_z.ptr, null, use_primary_context) < 0) {
        return null;
    }

    const maybe_stream = pjrt_device.streamForExternalReadyEvents(platform.pjrt_api) catch null;
    const context = maybe_context orelse unreachable;
    cudaContext(context).stream = @ptrCast(@constCast(maybe_stream));
    return context;
}

pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer) ![]zml.Buffer {
    if (frame.hw_frames_ctx == null) {
        return cpu.frameToBuffers(platform, device_index, frame, buffers);
    }

    const frames: *const c.AVHWFramesContext = @ptrCast(@alignCast(frame.hw_frames_ctx.*.data));
    const stream: ?*const pjrt.Stream = @ptrCast(cudaContext(frames.device_ref).stream);

    var count: usize = 0;
    errdefer for (buffers[0..count]) |*buffer| {
        buffer.deinit();
    };

    for (frame.buf) |maybe_reference| {
        const reference = maybe_reference orelse break;
        buffers[count] = try viewBlock(platform, device_index, frame, reference, stream);
        count += 1;
    }

    return buffers[0..count];
}

/// Each view holds the whole frame, not only its block: the block comes from the CUDA frame pool,
/// whose free callback reads the frames context the frame keeps alive.
fn viewBlock(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, reference: *c.AVBufferRef, maybe_stream: ?*const pjrt.Stream) !zml.Buffer {
    const held = c.av_frame_clone(frame) orelse return error.OutOfMemory;
    var maybe_held: ?*c.AVFrame = held;
    errdefer c.av_frame_free(&maybe_held);

    const dims = [_]i64{ 1, @intCast(reference.size) };
    const view = try platform.pjrt_client.createViewOfDeviceBuffer(platform.pjrt_api, .{
        .device_buffer_ptr = reference.data,
        .dims = &dims,
        .element_type = .u8,
        .layout = platform.defaultMemoryLayout(&dims, .u8),
        .device = platform.devices[device_index].pjrt_device,
        .on_delete_callback = &releaseBlock,
        .on_delete_callback_arg = held,
        .stream = maybe_stream,
    });
    // The view's delete callback frees the frame from here on.
    maybe_held = null;
    errdefer view.deinit(platform.pjrt_api);

    return backend.assemble(platform, device_index, reference.size, view);
}

fn releaseBlock(_: ?*anyopaque, user_arg: ?*anyopaque) callconv(.c) void {
    var maybe_frame: ?*c.AVFrame = @ptrCast(@alignCast(user_arg));
    c.av_frame_free(&maybe_frame);
}

fn cudaContext(device_reference: *c.AVBufferRef) *CudaDeviceContext {
    const hardware_device: *c.AVHWDeviceContext = @ptrCast(@alignCast(device_reference.data));
    return @ptrCast(@alignCast(hardware_device.hwctx));
}

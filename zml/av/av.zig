//! zml/av: FFmpeg decoding into zml buffers, in place on the device that decoded each frame.
//!
//! Each backend below (cpu, cuda, metal, oneapi, rocm) has the same two functions:
//!   openDecoderDevice: the FFmpeg hardware device context for one PJRT device, null for software.
//!   frameToBuffers: one zml.Buffer per memory block of a decoded frame, on the device that holds
//!   it, and where each plane sits in those bytes, so the graph slices the planes itself,
//!   whatever the media.
//!
//! A zml.Buffer spans every device of the platform, so each buffer is u8 [device, byte], sharded on
//! device: the block fills the slot of its device and the other slots are placeholders, never read
//! as data. Programs consume one frame per device, and moving a frame to other devices is the
//! caller's choice.
const std = @import("std");

const pjrt = @import("pjrt");
const zml = @import("zml");

pub const ffmpeg = @import("zml/av/ffmpeg");
const c = ffmpeg.c;

pub const FileAdapter = struct {
    io: std.Io,
    inner: std.Io.File,
    position: u64,
    context: *c.AVIOContext,
    maybe_error: ?anyerror,

    pub const io_buffer_size = 64 * 1024;

    pub const Mode = enum {
        read,
        write,
    };

    pub fn create(allocator: std.mem.Allocator, io: std.Io, file: std.Io.File, mode: FileAdapter.Mode) !*FileAdapter {
        const result = try allocator.create(FileAdapter);
        errdefer allocator.destroy(result);

        const ffmpeg_rw_buffer: [*]u8 = @ptrCast(c.av_malloc(io_buffer_size) orelse return error.OutOfMemory);
        errdefer c.av_free(ffmpeg_rw_buffer);

        const maybe_avio_context: ?*c.AVIOContext = c.avio_alloc_context(ffmpeg_rw_buffer, io_buffer_size, @intFromBool(mode == .write), result, &readPositionalAdapted, &writePositionalAdapted, &seek);

        result.* = .{
            .io = io,
            .inner = file,
            .position = 0,
            .context = maybe_avio_context orelse return error.OutOfMemory,
            .maybe_error = null,
        };

        return result;
    }

    pub fn destroy(file: *FileAdapter, allocator: std.mem.Allocator) void {
        if (file.context.write_flag != 0) {
            c.avio_flush(file.context);
        }

        c.av_freep(@ptrCast(&file.context.buffer));
        var maybe_context: ?*c.AVIOContext = file.context;
        c.avio_context_free(@ptrCast(&maybe_context));
        allocator.destroy(file);
    }

    fn readPositionalAdapted(opaque_file: ?*anyopaque, buffer: [*c]u8, size: c_int) callconv(.c) c_int {
        const file: *FileAdapter = @ptrCast(@alignCast(opaque_file));
        const read_size = file.inner.readPositional(file.io, &.{buffer[0..@intCast(size)]}, file.position) catch |err| {
            return file.fail(err);
        };

        if (read_size == 0) {
            return c.AVERROR_EOF;
        }

        file.position += read_size;
        return @intCast(read_size);
    }

    fn writePositionalAdapted(opaque_file: ?*anyopaque, buffer: [*c]const u8, size: c_int) callconv(.c) c_int {
        const file: *FileAdapter = @ptrCast(@alignCast(opaque_file));
        file.inner.writePositionalAll(file.io, buffer[0..@intCast(size)], file.position) catch |err| {
            return file.fail(err);
        };

        file.position += @intCast(size);

        return size;
    }

    fn seek(opaque_file: ?*anyopaque, offset: i64, whence: c_int) callconv(.c) i64 {
        const file: *FileAdapter = @ptrCast(@alignCast(opaque_file));

        // https://ffmpeg.org/doxygen/trunk/avio_8h.html
        // for reference AVSEEK_FORCE is a bitflag in avio, that basically instructs
        // to provide the seek functionnality by any means possible, regardless of if
        // this is stupid or slow, like reopening a file, or redownloading something etc.
        // but for now since everything will go through a file like interface, this is
        // safe to ignore at least i think so (famous last word).
        const whence_forced_mask = whence & ~@as(c_int, c.AVSEEK_FORCE);

        switch (whence_forced_mask) {
            c.SEEK_SET => {
                file.position = @intCast(offset);
            },
            c.SEEK_CUR => {
                file.position = @intCast(@as(i64, @intCast(file.position)) + offset);
            },
            c.SEEK_END => {
                const length = file.inner.length(file.io) catch |err| {
                    return file.fail(err);
                };

                file.position = @intCast(@as(i64, @intCast(length)) + offset);
            },
            c.AVSEEK_SIZE => {
                const length = file.inner.length(file.io) catch |err| {
                    return file.fail(err);
                };

                return @intCast(length);
            },
            else => {
                return c.AVERROR(c.EINVAL);
            },
        }

        return @intCast(file.position);
    }

    fn fail(file: *FileAdapter, err: anyerror) c_int {
        file.maybe_error = err;
        switch (err) {
            error.Canceled => {
                return c.AVERROR_EXIT;
            },
            else => {
                return c.AVERROR(c.EIO);
            },
        }
    }
};

/// One FFmpeg hardware device context per PJRT device, opened once at startup and shared by
/// every encoder and decoder that runs on that device.
pub const HardwarePool = struct {
    devices: []Device,

    pub const Device = struct {
        maybe_context: ?*c.AVBufferRef,
        open_codecs: std.atomic.Value(u32),
    };

    /// One entry per PJRT addressable device, in PJRT order, so devices masked from PJRT are
    /// masked here too.
    // TODO: memoize the topology (which devices open a context, and of which type) per host and
    // driver version, so a restart skips the contexts that are known to fail.
    pub fn init(allocator: std.mem.Allocator, platform: *const zml.Platform) !HardwarePool {
        const devices = try allocator.alloc(Device, platform.devices.len);
        for (devices, platform.devices) |*device, platform_device| {
            device.* = .{
                .maybe_context = openDecoderDevice(platform, platform_device.pjrt_device),
                .open_codecs = .init(0),
            };
        }

        return .{ .devices = devices };
    }

    pub fn deinit(pool: *HardwarePool, allocator: std.mem.Allocator) void {
        for (pool.devices) |*device| {
            std.debug.assert(device.open_codecs.load(.monotonic) == 0);
            c.av_buffer_unref(&device.maybe_context);
        }

        allocator.free(pool.devices);
    }

    /// `preferred` (the device of the model that consumes the media) when it has a context,
    /// else the device with the fewest open codecs. Null means no hardware at all.
    pub fn acquire(pool: *HardwarePool, preferred: usize) ?*Device {
        const preferred_device = &pool.devices[preferred];
        if (preferred_device.maybe_context != null) {
            _ = preferred_device.open_codecs.fetchAdd(1, .monotonic);
            return preferred_device;
        }

        var maybe_chosen: ?*Device = null;
        for (pool.devices) |*device| {
            if (device.maybe_context != null) {
                maybe_chosen = leastBusy(maybe_chosen, device);
            }
        }

        const chosen = maybe_chosen orelse return null;
        _ = chosen.open_codecs.fetchAdd(1, .monotonic);
        return chosen;
    }

    pub fn release(device: *Device) void {
        const previous = device.open_codecs.fetchSub(1, .monotonic);
        std.debug.assert(previous > 0);
    }

    fn leastBusy(maybe_current: ?*Device, candidate: *Device) *Device {
        const current = maybe_current orelse return candidate;
        if (candidate.open_codecs.load(.monotonic) < current.open_codecs.load(.monotonic)) {
            return candidate;
        }

        return current;
    }
};

/// DRM_FORMAT_MOD_LINEAR from drm_fourcc.h.
const linear_modifier: u64 = 0;

/// Where a plane sits in a frame's buffers: in which one, at which byte, with rows `pitch` bytes
/// apart, and in which order its bytes are stored.
pub const Plane = struct {
    buffer: usize,
    offset: usize,
    pitch: usize,
    tiling: Tiling,
};

/// Hardware decoders may write planes tiled; `planeRows` turns each tiling back into rows.
pub const Tiling = enum {
    linear,
    intel_tile4,
};

pub const Frame = struct {
    buffers: []zml.Buffer,
    planes: []Plane,
};

fn openDecoderDevice(platform: *const zml.Platform, pjrt_device: *const pjrt.Device) ?*c.AVBufferRef {
    switch (platform.target) {
        .cuda => {
            return cuda.openDecoderDevice(platform, pjrt_device);
        },
        .metal => {
            return metal.openDecoderDevice(platform, pjrt_device);
        },
        .oneapi => {
            return oneapi.openDecoderDevice(platform, pjrt_device);
        },
        .rocm => {
            return rocm.openDecoderDevice(platform, pjrt_device);
        },
        else => {
            return cpu.openDecoderDevice(platform, pjrt_device);
        },
    }
}

/// Makes `context` decode on `hardware_device` (from HardwarePool); call before avcodec_open2.
pub fn useDecoderDevice(platform: *const zml.Platform, context: *c.AVCodecContext, hardware_device: *c.AVBufferRef) !void {
    // The driver decodes an H.264 picture to zeros when its first slice has an escape byte (00 00 03)
    // in its first 64 bytes, as flat pictures do, and reports success.
    // shortcut: H.264 is decoded in software; remove this once the driver ROCm ships decodes them.
    if (platform.target == .rocm and context.codec_id == c.AV_CODEC_ID_H264) {
        context.thread_count = rocm.software_thread_count;
        return;
    }

    context.hw_device_ctx = c.av_buffer_ref(hardware_device) orelse return error.OutOfMemory;
    switch (platform.target) {
        .rocm => {
            context.get_format = &rocm.getFormat;
        },
        else => {},
    }
}

/// `device_index` indexes `platform.devices`; for a hardware frame it must be the device of the
/// decoder's context. The buffers keep the frame's memory alive while PJRT reads it.
/// `buffers` and `planes` hold AV_NUM_DATA_POINTERS entries.
pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer, planes: []Plane) !Frame {
    switch (platform.target) {
        .cuda => {
            return cuda.frameToBuffers(platform, device_index, frame, buffers, planes);
        },
        .metal => {
            return metal.frameToBuffers(platform, device_index, frame, buffers, planes);
        },
        .oneapi => {
            return oneapi.frameToBuffers(platform, device_index, frame, buffers, planes);
        },
        .rocm => {
            return rocm.frameToBuffers(platform, device_index, frame, buffers, planes);
        },
        else => {
            return cpu.frameToBuffers(platform, device_index, frame, buffers, planes);
        },
    }
}

/// The `rows` rows of a plane, `pitch` bytes each, from its buffer as u8 [device, byte]. A tiled
/// plane is reordered here, inside the graph, so XLA fuses it into whatever reads the rows.
pub fn planeRows(bytes: zml.Tensor, plane: Plane, rows: usize) zml.Tensor {
    switch (plane.tiling) {
        .linear => {
            const pitch: i64 = @intCast(plane.pitch);
            const row_count: i64 = @intCast(rows);
            const offset: i64 = @intCast(plane.offset);
            return bytes
                .slice(.byte, .{ .start = offset, .len = row_count * pitch })
                .splitAxis(.byte, .{ .row = row_count, .col = pitch });
        },
        .intel_tile4 => {
            return oneapi.tile4Rows(bytes, plane, rows);
        },
    }
}

/// The VA-API device of the GPU at `pci_bus_id`, through its render node.
fn openRenderNode(pci_bus_id: []const u8) ?*c.AVBufferRef {
    var path: [64]u8 = undefined;
    const path_z = std.fmt.bufPrintSentinel(&path, "/dev/dri/by-path/pci-{s}-render", .{pci_bus_id}, 0) catch return null;

    var maybe_context: ?*c.AVBufferRef = null;
    if (c.av_hwdevice_ctx_create(&maybe_context, c.AV_HWDEVICE_TYPE_VAAPI, path_z.ptr, null, 0) < 0) {
        return null;
    }

    return maybe_context;
}

/// The planes of a frame mapped to DRM PRIME; plane buffers are the descriptor's objects.
fn drmPlanes(descriptor: *const c.AVDRMFrameDescriptor, planes: []Plane) ![]Plane {
    var count: usize = 0;
    for (descriptor.layers[0..@intCast(descriptor.nb_layers)]) |layer| {
        for (layer.planes[0..@intCast(layer.nb_planes)]) |plane| {
            const object_index: usize = @intCast(plane.object_index);
            planes[count] = .{
                .buffer = object_index,
                .offset = @intCast(plane.offset),
                .pitch = @intCast(plane.pitch),
                .tiling = try modifierTiling(descriptor.objects[object_index].format_modifier),
            };
            count += 1;
        }
    }

    return planes[0..count];
}

fn modifierTiling(modifier: u64) !Tiling {
    switch (modifier) {
        linear_modifier => {
            return .linear;
        },
        oneapi.tile4_modifier => {
            return .intel_tile4;
        },
        else => {
            std.log.err("DRM PRIME frame has modifier 0x{x}; only linear and Intel Tile4 are read", .{modifier});
            return error.UnsupportedSurfaceModifier;
        },
    }
}

/// The planes of a frame whose `data` points into its own `buf` blocks, as decoded in software
/// or by NVDEC.
fn framePlanes(frame: *const c.AVFrame, planes: []Plane) []Plane {
    var count: usize = 0;
    for (frame.data, frame.linesize, 0..) |maybe_data, linesize, plane_index| {
        const data = maybe_data orelse break;
        const block = c.av_frame_get_plane_buffer(frame, @intCast(plane_index)) orelse unreachable;
        planes[count] = .{
            .buffer = blockIndex(frame, block),
            .offset = @intFromPtr(data) - @intFromPtr(block.*.data),
            .pitch = planePitch(frame, linesize),
            .tiling = .linear,
        };
        count += 1;
    }

    return planes[0..count];
}

/// Audio frames only set linesize[0], the size of every plane.
fn planePitch(frame: *const c.AVFrame, linesize: c_int) usize {
    if (frame.nb_samples != 0) {
        return @intCast(frame.linesize[0]);
    }

    return @intCast(linesize);
}

fn blockIndex(frame: *const c.AVFrame, block: *const c.AVBufferRef) usize {
    for (frame.buf, 0..) |maybe_block, index| {
        if (maybe_block == block) {
            return index;
        }
    }

    unreachable;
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
fn assemble(platform: *const zml.Platform, device_index: usize, byte_count: usize, shard: *pjrt.Buffer) !zml.Buffer {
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

/// Software decoding: frames are in host memory, and each block is copied to its device.
const cpu = struct {
    pub fn openDecoderDevice(_: *const zml.Platform, _: *const pjrt.Device) ?*c.AVBufferRef {
        return null;
    }

    pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer, planes: []Plane) !Frame {
        var count: usize = 0;
        errdefer for (buffers[0..count]) |*buffer| {
            buffer.deinit();
        };

        for (frame.buf) |maybe_reference| {
            const reference = maybe_reference orelse break;
            buffers[count] = try copyBlock(platform, device_index, reference);
            count += 1;
        }

        return .{ .buffers = buffers[0..count], .planes = framePlanes(frame, planes) };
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

        return assemble(platform, device_index, reference.size, shard);
    }

    // shortcut: a failed transfer's PJRT error is leaked, the callback has no Api to free it with;
    // pass the platform along if transfers ever fail in practice.
    fn releaseBlock(_: ?*pjrt.Error, reference: *c.AVBufferRef) void {
        var maybe_reference: ?*c.AVBufferRef = reference;
        c.av_buffer_unref(&maybe_reference);
    }
};

/// NVDEC decoding. Frames stay in device memory, allocated in the CUDA primary context XLA uses
/// and written on PJRT's stream, so XLA views each block in place, ordered after the decoder's copy.
const cuda = struct {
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

    pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer, planes: []Plane) !Frame {
        if (frame.hw_frames_ctx == null) {
            return cpu.frameToBuffers(platform, device_index, frame, buffers, planes);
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

        return .{ .buffers = buffers[0..count], .planes = framePlanes(frame, planes) };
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

        return assemble(platform, device_index, reference.size, view);
    }

    fn releaseBlock(_: ?*anyopaque, user_arg: ?*anyopaque) callconv(.c) void {
        var maybe_frame: ?*c.AVFrame = @ptrCast(@alignCast(user_arg));
        c.av_frame_free(&maybe_frame);
    }

    fn cudaContext(device_reference: *c.AVBufferRef) *CudaDeviceContext {
        const hardware_device: *c.AVHWDeviceContext = @ptrCast(@alignCast(device_reference.data));
        return @ptrCast(@alignCast(hardware_device.hwctx));
    }
};

/// VideoToolbox decoding. Its frames hold a CVPixelBuffer rather than pixels, so they are
/// downloaded to a host frame and copied like software frames.
const metal = struct {
    pub fn openDecoderDevice(_: *const zml.Platform, _: *const pjrt.Device) ?*c.AVBufferRef {
        var maybe_context: ?*c.AVBufferRef = null;
        if (c.av_hwdevice_ctx_create(&maybe_context, c.AV_HWDEVICE_TYPE_VIDEOTOOLBOX, null, null, 0) < 0) {
            return null;
        }

        return maybe_context;
    }

    pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer, planes: []Plane) !Frame {
        if (frame.hw_frames_ctx == null) {
            return cpu.frameToBuffers(platform, device_index, frame, buffers, planes);
        }

        var maybe_host: ?*c.AVFrame = c.av_frame_alloc();
        defer c.av_frame_free(&maybe_host);
        const host = maybe_host orelse return error.OutOfMemory;
        if (c.av_hwframe_transfer_data(host, frame, 0) < 0) {
            return error.HardwareFrameTransferFailed;
        }

        return cpu.frameToBuffers(platform, device_index, host, buffers, planes);
    }
};

/// VA-API decoding on Intel GPUs. Each frame's surface is exported as a dma-buf and imported
/// into PJRT's Level Zero context, so XLA reads the decoder's memory in place.
const oneapi = struct {
    /// I915_FORMAT_MOD_4_TILED from drm_fourcc.h, the only tiling Intel's decoder writes.
    pub const tile4_modifier: u64 = 0x100000000000009;

    /// A Tile4 tile: 4 KiB, 128 bytes wide and 32 rows high, tiles stored row after row.
    const tile_width_bytes = 128;
    const tile_height_rows = 32;

    const Coordinate = enum { x, y };
    const BitRun = struct { coordinate: Coordinate, bits: u6 };

    /// The tile's 12 address bits, most significant first: y4 y3 | x6 | y2 | x5 x4 | y1 y0 | x3..x0
    /// (checked on Intel B70 decoder output against software decoding).
    const tile_bit_runs = [_]BitRun{
        .{ .coordinate = .y, .bits = 2 },
        .{ .coordinate = .x, .bits = 1 },
        .{ .coordinate = .y, .bits = 1 },
        .{ .coordinate = .x, .bits = 2 },
        .{ .coordinate = .y, .bits = 2 },
        .{ .coordinate = .x, .bits = 4 },
    };

    comptime {
        var x_bits = 0;
        var y_bits = 0;
        for (tile_bit_runs) |run| {
            switch (run.coordinate) {
                .x => x_bits += run.bits,
                .y => y_bits += run.bits,
            }
        }

        std.debug.assert(1 << x_bits == tile_width_bytes);
        std.debug.assert(1 << y_bits == tile_height_rows);
    }

    fn runSize(run_index: usize) i64 {
        return @as(i64, 1) << tile_bit_runs[run_index].bits;
    }

    /// The `rows` rows of a Tile4 plane. Tensors have at most 8 axes, so the bits move in two
    /// transposes: swapping the two middle single-bit runs leaves y y x x y x, then the rows come out
    /// of the columns.
    pub fn tile4Rows(bytes: zml.Tensor, plane: Plane, rows: usize) zml.Tensor {
        std.debug.assert(plane.tiling == .intel_tile4);
        std.debug.assert(plane.pitch % tile_width_bytes == 0);

        const pitch: i64 = @intCast(plane.pitch);
        const stored_rows: i64 = @intCast(std.mem.alignForward(usize, rows, tile_height_rows));
        const offset: i64 = @intCast(plane.offset);
        const stored = bytes.slice(.byte, .{ .start = offset, .len = stored_rows * pitch });

        const swapped = stored
            .splitAxis(.byte, .{
                .tile_row = @divExact(stored_rows, tile_height_rows),
                .tile_col = @divExact(pitch, tile_width_bytes),
                .y_high = runSize(0),
                .x_middle = runSize(1),
                .y_middle = runSize(2),
                .low = runSize(3) * runSize(4) * runSize(5),
            })
            .transpose(.{ .device, .tile_row, .tile_col, .y_high, .y_middle, .x_middle, .low })
            .merge(.{ .within = .{ .y_high, .y_middle, .x_middle, .low } });

        return swapped
            .splitAxis(.within, .{
                .y_upper = runSize(0) * runSize(2),
                .x_upper = runSize(1) * runSize(3),
                .y_lower = runSize(4),
                .x_lower = runSize(5),
            })
            .transpose(.{ .device, .tile_row, .y_upper, .y_lower, .tile_col, .x_upper, .x_lower })
            .merge(.{ .row = .{ .tile_row, .y_upper, .y_lower }, .col = .{ .tile_col, .x_upper, .x_lower } })
            .slice(.row, .{ .len = @intCast(rows) });
    }

    /// ze_device_mem_alloc_desc_t and ze_external_memory_import_fd_t from level_zero/ze_api.h, the
    /// two structs a dma-buf import needs, declared here rather than translating the whole header.
    const DeviceMemAllocDesc = extern struct {
        stype: u32,
        next: ?*const anyopaque,
        flags: u32,
        ordinal: u32,
    };

    const ExternalMemoryImportFd = extern struct {
        stype: u32,
        next: ?*const anyopaque,
        flags: u32,
        fd: c_int,
    };

    const structure_type_device_mem_alloc_desc: u32 = 0x15;
    const structure_type_external_memory_import_fd: u32 = 0x19;
    const external_memory_type_dma_buf: u32 = 1 << 1;

    const LevelZero = struct {
        context: *anyopaque,
        device: *anyopaque,
        mem_alloc_device: *const fn (*anyopaque, *const DeviceMemAllocDesc, usize, usize, *anyopaque, *?*anyopaque) callconv(.c) c_int,
        mem_free: *const fn (*anyopaque, *anyopaque) callconv(.c) c_int,
    };

    /// What a view keeps alive: the imported memory, and the mapped frame that holds the surface.
    const Import = struct {
        level_zero: LevelZero,
        pointer: *anyopaque,
        maybe_mapped: ?*c.AVFrame,
    };

    pub fn openDecoderDevice(platform: *const zml.Platform, pjrt_device: *const pjrt.Device) ?*c.AVBufferRef {
        const attributes = pjrt_device.attributes(platform.pjrt_api) catch return null;
        defer attributes.deinit();

        // Without the plugin's PCI bus id the device can't be matched to its render node, so it
        // decodes in software.
        const pci_bus_id = stringAttribute(attributes, "pci_bus_id") orelse return null;
        return openRenderNode(pci_bus_id);
    }

    pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer, planes: []Plane) !Frame {
        if (frame.hw_frames_ctx == null) {
            return cpu.frameToBuffers(platform, device_index, frame, buffers, planes);
        }

        var maybe_mapped: ?*c.AVFrame = c.av_frame_alloc();
        defer c.av_frame_free(&maybe_mapped);
        const mapped = maybe_mapped orelse return error.OutOfMemory;
        mapped.format = c.AV_PIX_FMT_DRM_PRIME;
        // shortcut: a read mapping waits on the host (vaSyncSurface) for the decoder; wait on the
        // dma-buf's sync_file in the PJRT stream instead once decode latency shows up in profiles.
        if (c.av_hwframe_map(mapped, frame, c.AV_HWFRAME_MAP_READ) < 0) {
            return error.HardwareFrameMapFailed;
        }

        const descriptor: *const c.AVDRMFrameDescriptor = @ptrCast(@alignCast(mapped.data[0]));
        const level_zero = try loadLevelZero(platform, platform.devices[device_index].pjrt_device);

        var count: usize = 0;
        errdefer for (buffers[0..count]) |*buffer| {
            buffer.deinit();
        };

        for (descriptor.objects[0..@intCast(descriptor.nb_objects)]) |object| {
            buffers[count] = try importObject(platform, device_index, mapped, object, level_zero);
            count += 1;
        }

        return .{ .buffers = buffers[0..count], .planes = try drmPlanes(descriptor, planes) };
    }

    fn importObject(platform: *const zml.Platform, device_index: usize, mapped: *const c.AVFrame, object: c.AVDRMObjectDescriptor, level_zero: LevelZero) !zml.Buffer {
        // Level Zero takes ownership of the descriptor it imports, and the mapping owns this one.
        const fd = std.c.dup(object.fd);
        if (fd < 0) {
            return error.DmaBufDupFailed;
        }

        const import_fd: ExternalMemoryImportFd = .{
            .stype = structure_type_external_memory_import_fd,
            .next = null,
            .flags = external_memory_type_dma_buf,
            .fd = fd,
        };
        const alloc_desc: DeviceMemAllocDesc = .{
            .stype = structure_type_device_mem_alloc_desc,
            .next = &import_fd,
            .flags = 0,
            .ordinal = 0,
        };
        var maybe_pointer: ?*anyopaque = null;
        // shortcut: on failure the duplicate leaks, as whether Level Zero already closed it is unknown.
        if (level_zero.mem_alloc_device(level_zero.context, &alloc_desc, object.size, 0, level_zero.device, &maybe_pointer) != 0) {
            return error.LevelZeroDmaBufImportFailed;
        }

        const pointer = maybe_pointer orelse unreachable;

        const held = std.heap.c_allocator.create(Import) catch |err| {
            _ = level_zero.mem_free(level_zero.context, pointer);
            return err;
        };
        held.* = .{ .level_zero = level_zero, .pointer = pointer, .maybe_mapped = c.av_frame_clone(mapped) };
        if (held.maybe_mapped == null) {
            releaseImport(null, held);
            return error.OutOfMemory;
        }

        const dims = [_]i64{ 1, @intCast(object.size) };
        const view = platform.pjrt_client.createViewOfDeviceBuffer(platform.pjrt_api, .{
            .device_buffer_ptr = pointer,
            .dims = &dims,
            .element_type = .u8,
            .layout = platform.defaultMemoryLayout(&dims, .u8),
            .device = platform.devices[device_index].pjrt_device,
            .on_delete_callback = &releaseImport,
            .on_delete_callback_arg = held,
            .stream = null,
        }) catch |err| {
            releaseImport(null, held);
            return err;
        };
        errdefer view.deinit(platform.pjrt_api);

        return assemble(platform, device_index, object.size, view);
    }

    fn releaseImport(_: ?*anyopaque, user_arg: ?*anyopaque) callconv(.c) void {
        const held: *Import = @ptrCast(@alignCast(user_arg));
        _ = held.level_zero.mem_free(held.level_zero.context, held.pointer);
        c.av_frame_free(&held.maybe_mapped);
        std.heap.c_allocator.destroy(held);
    }

    /// PJRT's Level Zero context and device, and the import functions from the loader the plugin
    /// already loaded: handles from one loader are invalid in another.
    fn loadLevelZero(platform: *const zml.Platform, pjrt_device: *const pjrt.Device) !LevelZero {
        const attributes = try pjrt_device.attributes(platform.pjrt_api);
        defer attributes.deinit();

        const context = intAttribute(attributes, "level_zero_context") orelse return error.PluginLacksLevelZeroContext;
        const device = intAttribute(attributes, "level_zero_device") orelse return error.PluginLacksLevelZeroDevice;
        std.debug.assert(context != 0 and device != 0);

        const loader = std.c.dlopen("libze_loader.so.1", .{ .LAZY = true, .NOLOAD = true }) orelse return error.LevelZeroLoaderNotLoaded;
        // The plugin keeps the loader loaded, so its functions outlive this handle.
        defer _ = std.c.dlclose(loader);

        return .{
            .context = @ptrFromInt(@as(usize, @bitCast(context))),
            .device = @ptrFromInt(@as(usize, @bitCast(device))),
            .mem_alloc_device = @ptrCast(@alignCast(std.c.dlsym(loader, "zeMemAllocDevice") orelse return error.LevelZeroSymbolMissing)),
            .mem_free = @ptrCast(@alignCast(std.c.dlsym(loader, "zeMemFree") orelse return error.LevelZeroSymbolMissing)),
        };
    }

    fn stringAttribute(attributes: pjrt.Device.Attributes, name: []const u8) ?[]const u8 {
        const value = attributes.get(name) orelse return null;
        switch (value) {
            .string => |string| {
                return string;
            },
            else => {
                return null;
            },
        }
    }

    fn intAttribute(attributes: pjrt.Device.Attributes, name: []const u8) ?i64 {
        const value = attributes.get(name) orelse return null;
        switch (value) {
            .int64 => |int| {
                return int;
            },
            else => {
                return null;
            },
        }
    }
};

/// VA-API decoding on AMD GPUs. Each surface of a decoder's pool is imported into HIP once, and
/// every frame decoded into it is viewed in place, so XLA reads the decoder's memory directly.
const rocm = struct {
    /// FFmpeg decodes on one thread by default.
    const software_thread_count = 8;

    /// hipExternalMemoryHandleDesc and hipExternalMemoryBufferDesc from hip/hip_runtime_api.h,
    /// declared here rather than translating the whole header.
    const ExternalMemoryHandleDesc = extern struct {
        type: c_int,
        handle: extern union {
            fd: c_int,
            win32: extern struct { handle: ?*anyopaque, name: ?*const anyopaque },
            nv_sci_buf_object: ?*const anyopaque,
        },
        size: c_ulonglong,
        flags: c_uint,
        reserved: [16]c_uint,
    };

    const ExternalMemoryBufferDesc = extern struct {
        offset: c_ulonglong,
        size: c_ulonglong,
        flags: c_uint,
        reserved: [16]c_uint,
    };

    /// hipExternalMemoryHandleTypeOpaqueFd: on ROCm an opaque fd is a dma-buf.
    const external_memory_handle_type_opaque_fd: c_int = 1;

    const Hip = struct {
        device_get_pci_bus_id: *const fn ([*]u8, c_int, c_int) callconv(.c) c_int,
        set_device: *const fn (c_int) callconv(.c) c_int,
        import_external_memory: *const fn (*?*anyopaque, *const ExternalMemoryHandleDesc) callconv(.c) c_int,
        external_memory_get_mapped_buffer: *const fn (*?*anyopaque, *anyopaque, *const ExternalMemoryBufferDesc) callconv(.c) c_int,
        destroy_external_memory: *const fn (*anyopaque) callconv(.c) c_int,
        free: *const fn (*anyopaque) callconv(.c) c_int,
    };

    /// One pool surface's memory object, imported on first use.
    const Import = struct {
        surface: usize,
        object_index: usize,
        external_memory: *anyopaque,
        pointer: *anyopaque,
    };

    /// The imports of one decoder's surface pool, freed with the pool: hipFree waits for the whole
    /// GPU to go idle, so it runs once per decoder rather than once per frame.
    // shortcut: unlocked, as one decoder's frames reach the backend from one thread; add a lock if a
    // pool's frames are ever converted concurrently.
    const PoolImports = struct {
        hip: Hip,
        imports: std.ArrayList(Import),
    };

    pub fn openDecoderDevice(platform: *const zml.Platform, pjrt_device: *const pjrt.Device) ?*c.AVBufferRef {
        const hip = loadHip() catch return null;
        const ordinal: c_int = @intCast(pjrt_device.localHardwareId(platform.pjrt_api));

        var pci_bus_id: [32:0]u8 = @splat(0);
        if (hip.device_get_pci_bus_id(&pci_bus_id, pci_bus_id.len, ordinal) != 0) {
            return null;
        }

        return openRenderNode(std.mem.sliceTo(&pci_bus_id, 0));
    }

    /// AVCodecContext.get_format: builds the VA-API surface pool itself, to free its imports with it.
    pub fn getFormat(context: [*c]c.AVCodecContext, formats: [*c]const c.enum_AVPixelFormat) callconv(.c) c.enum_AVPixelFormat {
        if (!offersVaapi(formats)) {
            return c.avcodec_default_get_format(context, formats);
        }

        const hip = loadHip() catch return softwareFormat(formats);
        var maybe_frames_reference: ?*c.AVBufferRef = null;
        // A stream the hardware can't decode (a profile, a size) decodes in software.
        if (c.avcodec_get_hw_frames_parameters(context, context.*.hw_device_ctx, c.AV_PIX_FMT_VAAPI, &maybe_frames_reference) < 0) {
            return softwareFormat(formats);
        }

        const frames_reference = maybe_frames_reference orelse unreachable;
        const pool_imports = std.heap.c_allocator.create(PoolImports) catch {
            c.av_buffer_unref(&maybe_frames_reference);
            return c.AV_PIX_FMT_NONE;
        };
        pool_imports.* = .{ .hip = hip, .imports = .empty };

        const frames: *c.AVHWFramesContext = @ptrCast(@alignCast(frames_reference.data));
        frames.user_opaque = pool_imports;
        frames.free = &freePoolImports;
        if (c.av_hwframe_ctx_init(frames_reference) < 0) {
            c.av_buffer_unref(&maybe_frames_reference);
            return c.AV_PIX_FMT_NONE;
        }

        c.av_buffer_unref(&context.*.hw_frames_ctx);
        context.*.hw_frames_ctx = frames_reference;
        return c.AV_PIX_FMT_VAAPI;
    }

    fn softwareFormat(formats: [*c]const c.enum_AVPixelFormat) c.enum_AVPixelFormat {
        var index: usize = 0;
        while (formats[index] != c.AV_PIX_FMT_NONE) : (index += 1) {
            const descriptor = c.av_pix_fmt_desc_get(formats[index]) orelse continue;
            if (descriptor.*.flags & c.AV_PIX_FMT_FLAG_HWACCEL == 0) {
                return formats[index];
            }
        }

        return c.AV_PIX_FMT_NONE;
    }

    fn offersVaapi(formats: [*c]const c.enum_AVPixelFormat) bool {
        var index: usize = 0;
        while (formats[index] != c.AV_PIX_FMT_NONE) : (index += 1) {
            if (formats[index] == c.AV_PIX_FMT_VAAPI) {
                return true;
            }
        }

        return false;
    }

    fn freePoolImports(frames: [*c]c.AVHWFramesContext) callconv(.c) void {
        const pool_imports: *PoolImports = @ptrCast(@alignCast(frames.*.user_opaque));
        for (pool_imports.imports.items) |import| {
            _ = pool_imports.hip.free(import.pointer);
            _ = pool_imports.hip.destroy_external_memory(import.external_memory);
        }

        pool_imports.imports.deinit(std.heap.c_allocator);
        std.heap.c_allocator.destroy(pool_imports);
    }

    pub fn frameToBuffers(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, buffers: []zml.Buffer, planes: []Plane) !Frame {
        if (frame.hw_frames_ctx == null) {
            return cpu.frameToBuffers(platform, device_index, frame, buffers, planes);
        }

        const frames: *c.AVHWFramesContext = @ptrCast(@alignCast(frame.hw_frames_ctx.*.data));
        const pool_imports: *PoolImports = @ptrCast(@alignCast(frames.user_opaque orelse return error.DecoderNotSetUpWithUseDecoderDevice));

        var maybe_mapped: ?*c.AVFrame = c.av_frame_alloc();
        defer c.av_frame_free(&maybe_mapped);
        const mapped = maybe_mapped orelse return error.OutOfMemory;
        mapped.format = c.AV_PIX_FMT_DRM_PRIME;
        // shortcut: a read mapping waits on the host (vaSyncSurface) for the decoder; wait on the
        // dma-buf's sync_file in the PJRT stream instead once decode latency shows up in profiles.
        if (c.av_hwframe_map(mapped, frame, c.AV_HWFRAME_MAP_READ) < 0) {
            return error.HardwareFrameMapFailed;
        }

        const descriptor: *const c.AVDRMFrameDescriptor = @ptrCast(@alignCast(mapped.data[0]));
        const pjrt_device = platform.devices[device_index].pjrt_device;
        const ordinal: c_int = @intCast(pjrt_device.localHardwareId(platform.pjrt_api));
        const surface = @intFromPtr(frame.data[3]);

        var count: usize = 0;
        errdefer for (buffers[0..count]) |*buffer| {
            buffer.deinit();
        };

        for (descriptor.objects[0..@intCast(descriptor.nb_objects)], 0..) |object, object_index| {
            const pointer = try importedPointer(pool_imports, ordinal, surface, object_index, object);
            buffers[count] = try viewSurface(platform, device_index, frame, pointer, object.size);
            count += 1;
        }

        return .{ .buffers = buffers[0..count], .planes = try drmPlanes(descriptor, planes) };
    }

    fn importedPointer(pool_imports: *PoolImports, ordinal: c_int, surface: usize, object_index: usize, object: c.AVDRMObjectDescriptor) !*anyopaque {
        for (pool_imports.imports.items) |import| {
            if (import.surface == surface and import.object_index == object_index) {
                return import.pointer;
            }
        }

        const hip = pool_imports.hip;
        if (hip.set_device(ordinal) != 0) {
            return error.HipSetDeviceFailed;
        }

        const handle_desc: ExternalMemoryHandleDesc = .{
            .type = external_memory_handle_type_opaque_fd,
            // Not a duplicate: HIP does not close the descriptor it imports.
            .handle = .{ .fd = object.fd },
            .size = object.size,
            .flags = 0,
            .reserved = @splat(0),
        };
        var maybe_external_memory: ?*anyopaque = null;
        if (hip.import_external_memory(&maybe_external_memory, &handle_desc) != 0) {
            return error.HipDmaBufImportFailed;
        }

        const external_memory = maybe_external_memory orelse unreachable;
        errdefer _ = hip.destroy_external_memory(external_memory);

        const buffer_desc: ExternalMemoryBufferDesc = .{ .offset = 0, .size = object.size, .flags = 0, .reserved = @splat(0) };
        var maybe_pointer: ?*anyopaque = null;
        if (hip.external_memory_get_mapped_buffer(&maybe_pointer, external_memory, &buffer_desc) != 0) {
            return error.HipMapImportFailed;
        }

        const pointer = maybe_pointer orelse unreachable;
        errdefer _ = hip.free(pointer);

        try pool_imports.imports.append(std.heap.c_allocator, .{
            .surface = surface,
            .object_index = object_index,
            .external_memory = external_memory,
            .pointer = pointer,
        });
        return pointer;
    }

    /// A view of a pool surface, holding the decoded frame so the decoder can't reuse the surface
    /// while XLA reads it.
    fn viewSurface(platform: *const zml.Platform, device_index: usize, frame: *const c.AVFrame, pointer: *anyopaque, size: usize) !zml.Buffer {
        const held = c.av_frame_clone(frame) orelse return error.OutOfMemory;
        const dims = [_]i64{ 1, @intCast(size) };
        const view = platform.pjrt_client.createViewOfDeviceBuffer(platform.pjrt_api, .{
            .device_buffer_ptr = pointer,
            .dims = &dims,
            .element_type = .u8,
            .layout = platform.defaultMemoryLayout(&dims, .u8),
            .device = platform.devices[device_index].pjrt_device,
            .on_delete_callback = &releaseFrame,
            .on_delete_callback_arg = held,
            .stream = null,
        }) catch |err| {
            releaseFrame(null, held);
            return err;
        };
        errdefer view.deinit(platform.pjrt_api);

        return assemble(platform, device_index, size, view);
    }

    fn releaseFrame(_: ?*anyopaque, user_arg: ?*anyopaque) callconv(.c) void {
        var maybe_frame: ?*c.AVFrame = @ptrCast(@alignCast(user_arg));
        c.av_frame_free(&maybe_frame);
    }

    /// HIP from the runtime the PJRT plugin already loaded, so imports land in XLA's device contexts.
    fn loadHip() !Hip {
        const library = std.c.dlopen("libamdhip64.so.7", .{ .LAZY = true, .NOLOAD = true }) orelse return error.HipNotLoaded;
        // The plugin keeps HIP loaded, so its functions outlive this handle.
        defer _ = std.c.dlclose(library);

        return .{
            .device_get_pci_bus_id = try hipFunction(library, "hipDeviceGetPCIBusId", @FieldType(Hip, "device_get_pci_bus_id")),
            .set_device = try hipFunction(library, "hipSetDevice", @FieldType(Hip, "set_device")),
            .import_external_memory = try hipFunction(library, "hipImportExternalMemory", @FieldType(Hip, "import_external_memory")),
            .external_memory_get_mapped_buffer = try hipFunction(library, "hipExternalMemoryGetMappedBuffer", @FieldType(Hip, "external_memory_get_mapped_buffer")),
            .destroy_external_memory = try hipFunction(library, "hipDestroyExternalMemory", @FieldType(Hip, "destroy_external_memory")),
            .free = try hipFunction(library, "hipFree", @FieldType(Hip, "free")),
        };
    }

    fn hipFunction(library: *anyopaque, name: [:0]const u8, comptime Function: type) !Function {
        const symbol = std.c.dlsym(library, name) orelse return error.HipSymbolMissing;
        return @ptrCast(@alignCast(symbol));
    }
};

//! One FFmpeg hardware device context per PJRT device, opened once at startup and shared by
//! every encoder and decoder that runs on that device.
const std = @import("std");

const c = @import("zml/av/ffmpeg").c;
const zml = @import("zml");

const backend = @import("backend.zig");

const HardwarePool = @This();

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
            .maybe_context = backend.openDecoderDevice(platform, platform_device.pjrt_device),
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

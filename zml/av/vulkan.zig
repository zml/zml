//! Hardware decode support from Vulkan Video. Decode only: this build has no Vulkan encoders.

const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");

const Capabilities = @import("Capabilities.zig");

/// The leading fields of AVVulkanDeviceContext.
const DeviceContext = extern struct {
    allocator: ?*const anyopaque,
    get_instance_proc_addr: *const fn (*anyopaque, [*:0]const u8) callconv(.c) ?*const anyopaque,
    instance: *anyopaque,
    physical_device: *anyopaque,
};

const QueueFamilyProperties2 = extern struct {
    structure_type: u32,
    next: ?*anyopaque,
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [3]u32,
};

const QueueFamilyVideoProperties = extern struct {
    structure_type: u32,
    next: ?*anyopaque,
    video_codec_operations: u32,
};

const structure_type_queue_family_properties_2 = 1000059005;
const structure_type_queue_family_video_properties = 1000023012;

const GetQueueFamilyProperties = *const fn (*anyopaque, *u32, ?[*]QueueFamilyProperties2) callconv(.c) void;

pub fn capabilities(context: *const ffmpeg.HWDeviceContext) Capabilities {
    const device_context: *const DeviceContext = @ptrCast(@alignCast(context.hwctx));
    const get_queue_family_properties: GetQueueFamilyProperties = @ptrCast(@alignCast(device_context.get_instance_proc_addr(device_context.instance, "vkGetPhysicalDeviceQueueFamilyProperties2") orelse return .none));

    var families: [32]QueueFamilyProperties2 = undefined;
    var video_properties: [32]QueueFamilyVideoProperties = undefined;
    var family_count: u32 = 0;
    get_queue_family_properties(device_context.physical_device, &family_count, null);
    family_count = @min(family_count, families.len);

    for (families[0..family_count], video_properties[0..family_count]) |*family, *video| {
        video.* = .{ .structure_type = structure_type_queue_family_video_properties, .next = null, .video_codec_operations = 0 };
        family.* = std.mem.zeroes(QueueFamilyProperties2);
        family.structure_type = structure_type_queue_family_properties_2;
        family.next = video;
    }
    get_queue_family_properties(device_context.physical_device, &family_count, &families);

    var operations: u32 = 0;
    for (video_properties[0..family_count]) |video| {
        operations |= video.video_codec_operations;
    }

    var result: Capabilities = .none;
    for (std.enums.values(Capabilities.Codec)) |codec| {
        if (operations & decodeOperation(codec) != 0) {
            result.decode.insert(codec);
        }
    }

    return result;
}

/// VkVideoCodecOperationFlagBitsKHR from vulkan_core.h.
fn decodeOperation(codec: Capabilities.Codec) u32 {
    switch (codec) {
        .h264 => {
            return 0x1;
        },
        .hevc => {
            return 0x2;
        },
        .av1 => {
            return 0x4;
        },
        .vp9 => {
            return 0x8;
        },
    }
}

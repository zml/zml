//! Hardware decode and encode support from VideoToolbox, on Apple GPUs.

const builtin = @import("builtin");
const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");

const Capabilities = @import("Capabilities.zig");

const CFTypeRef = *const anyopaque;
const cf_number_sint32_type = 3;

extern fn VTIsHardwareDecodeSupported(codec_type: u32) u8;
extern fn VTCopyVideoEncoderList(options: ?CFTypeRef, list_out: *?CFTypeRef) i32;
extern fn CFArrayGetCount(array: CFTypeRef) isize;
extern fn CFArrayGetValueAtIndex(array: CFTypeRef, index: isize) CFTypeRef;
extern fn CFDictionaryGetValue(dictionary: CFTypeRef, key: CFTypeRef) ?CFTypeRef;
extern fn CFNumberGetValue(number: CFTypeRef, number_type: isize, value: *anyopaque) u8;
extern fn CFBooleanGetValue(boolean: CFTypeRef) u8;
extern fn CFRelease(object: CFTypeRef) void;
extern const kVTVideoEncoderList_CodecType: CFTypeRef;
extern const kVTVideoEncoderList_IsHardwareAccelerated: CFTypeRef;

pub fn capabilities() Capabilities {
    // The VideoToolbox symbols only link on macOS.
    if (builtin.os.tag != .macos) {
        return .none;
    }

    var result: Capabilities = .none;
    for (std.enums.values(Capabilities.Codec)) |codec| {
        if (VTIsHardwareDecodeSupported(codecType(codec)) != 0) {
            result.decode.insert(codec);
        }

        if (buildEncodes(codec) and hardwareEncodes(codecType(codec))) {
            result.encode.insert(codec);
        }
    }

    return result;
}

fn codecType(codec: Capabilities.Codec) u32 {
    switch (codec) {
        .h264 => {
            return std.mem.readInt(u32, "avc1", .big);
        },
        .hevc => {
            return std.mem.readInt(u32, "hvc1", .big);
        },
        .av1 => {
            return std.mem.readInt(u32, "av01", .big);
        },
        .vp9 => {
            return std.mem.readInt(u32, "vp09", .big);
        },
    }
}

fn buildEncodes(codec: Capabilities.Codec) bool {
    var name_buffer: [32]u8 = undefined;
    const name = std.fmt.bufPrintSentinel(&name_buffer, "{t}_videotoolbox", .{codec}, 0) catch unreachable;

    _ = ffmpeg.Codec.find_encoder_by_name(name) catch return false;
    return true;
}

fn hardwareEncodes(codec_type: u32) bool {
    var maybe_encoders: ?CFTypeRef = null;
    if (VTCopyVideoEncoderList(null, &maybe_encoders) != 0) {
        return false;
    }

    const encoders = maybe_encoders orelse return false;
    defer CFRelease(encoders);

    var index: isize = 0;
    while (index < CFArrayGetCount(encoders)) : (index += 1) {
        const encoder = CFArrayGetValueAtIndex(encoders, index);

        const maybe_hardware = CFDictionaryGetValue(encoder, kVTVideoEncoderList_IsHardwareAccelerated);
        const hardware = maybe_hardware orelse continue;
        if (CFBooleanGetValue(hardware) == 0) {
            continue;
        }

        const encoder_type = CFDictionaryGetValue(encoder, kVTVideoEncoderList_CodecType) orelse continue;
        var encoder_codec_type: u32 = 0;
        if (CFNumberGetValue(encoder_type, cf_number_sint32_type, &encoder_codec_type) != 0 and encoder_codec_type == codec_type) {
            return true;
        }
    }

    return false;
}

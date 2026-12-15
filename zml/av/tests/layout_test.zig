//! ffmpeg.zig declares FFmpeg structs by hand, so a header change shifts field
//! offsets without any compile error. Comparing against the translated
//! headers turns that silent ABI drift into a test failure.

const std = @import("std");

const av = @import("zml/av/ffmpeg");
const c = @import("c");

const Pair = struct { zig: type, c: type };

const checked_structs = [_]Pair{
    .{ .zig = av.FormatContext, .c = c.AVFormatContext },
    .{ .zig = av.Class, .c = c.AVClass },
    .{ .zig = av.InputFormat, .c = c.AVInputFormat },
    .{ .zig = av.OutputFormat, .c = c.AVOutputFormat },
    .{ .zig = av.IOContext, .c = c.AVIOContext },
    .{ .zig = av.Stream, .c = c.AVStream },
    .{ .zig = av.Program, .c = c.AVProgram },
    .{ .zig = av.Chapter, .c = c.AVChapter },
    .{ .zig = av.Dictionary.Entry, .c = c.AVDictionaryEntry },
    .{ .zig = av.IOInterruptCB, .c = c.AVIOInterruptCB },
    .{ .zig = av.ProbeData, .c = c.AVProbeData },
    .{ .zig = av.Packet, .c = c.AVPacket },
    .{ .zig = av.Rational, .c = c.AVRational },
    .{ .zig = av.PacketSideData, .c = c.AVPacketSideData },
    .{ .zig = av.Profile, .c = c.AVProfile },
    .{ .zig = av.ChannelLayout, .c = c.AVChannelLayout },
    .{ .zig = av.BufferRef, .c = c.AVBufferRef },
    .{ .zig = av.ChannelCustom, .c = c.AVChannelCustom },
    .{ .zig = av.Codec, .c = c.AVCodec },
    .{ .zig = av.Codec.Descriptor, .c = c.AVCodecDescriptor },
    .{ .zig = av.Codec.Parameters, .c = c.AVCodecParameters },
    .{ .zig = av.Codec.Context, .c = c.AVCodecContext },
    .{ .zig = av.Frame, .c = c.AVFrame },
    .{ .zig = av.FrameSideData, .c = c.AVFrameSideData },
    .{ .zig = av.StreamGroup.TileGrid, .c = c.AVStreamGroupTileGrid },
    .{ .zig = av.Codec.HWConfig, .c = c.AVCodecHWConfig },
    .{ .zig = av.HWDeviceContext, .c = c.AVHWDeviceContext },
    .{ .zig = av.HWFramesContext, .c = c.AVHWFramesContext },
    .{ .zig = av.StreamGroup.TileGrid.Offset, .c = @typeInfo(@FieldType(c.AVStreamGroupTileGrid, "offsets")).pointer.child },
    .{ .zig = av.PixFmtDescriptor, .c = c.AVPixFmtDescriptor },
    .{ .zig = av.ComponentDescriptor, .c = c.AVComponentDescriptor },
    .{ .zig = av.RcOverride, .c = c.RcOverride },
    .{ .zig = av.ComplexFloat, .c = c.AVComplexFloat },
    .{ .zig = av.StreamGroup, .c = c.AVStreamGroup },
    .{ .zig = av.BSFContext, .c = c.AVBSFContext },
    .{ .zig = av.CodecParserContext, .c = c.AVCodecParserContext },
};

const EnumPrefix = struct { zig: type, prefix: []const u8 };

const checked_enums = [_]EnumPrefix{
    .{ .zig = av.Codec.ID, .prefix = "AV_CODEC_ID_" },
    .{ .zig = av.PixelFormat, .prefix = "AV_PIX_FMT_" },
    .{ .zig = av.SampleFormat, .prefix = "AV_SAMPLE_FMT_" },
    .{ .zig = av.MediaType, .prefix = "AVMEDIA_TYPE_" },
    .{ .zig = av.LOG, .prefix = "AV_LOG_" },
    .{ .zig = av.DurationEstimationMethod, .prefix = "AVFMT_DURATION_FROM_" },
    .{ .zig = av.ClassCategory, .prefix = "AV_CLASS_CATEGORY_" },
    .{ .zig = av.IODataMarkerType, .prefix = "AVIO_DATA_MARKER_" },
    .{ .zig = av.Rounding, .prefix = "AV_ROUND_" },
    .{ .zig = av.Discard, .prefix = "AVDISCARD_" },
    .{ .zig = av.FieldOrder, .prefix = "AV_FIELD_" },
    .{ .zig = av.ColorRange, .prefix = "AVCOL_RANGE_" },
    .{ .zig = av.ColorPrimaries, .prefix = "AVCOL_PRI_" },
    .{ .zig = av.ColorTransferCharacteristic, .prefix = "AVCOL_TRC_" },
    .{ .zig = av.ColorSpace, .prefix = "AVCOL_SPC_" },
    .{ .zig = av.ChromaLocation, .prefix = "AVCHROMA_LOC_" },
    .{ .zig = av.PacketSideDataType, .prefix = "AV_PKT_DATA_" },
    .{ .zig = av.ChannelOrder, .prefix = "AV_CHANNEL_ORDER_" },
    .{ .zig = av.AlphaMode, .prefix = "AVALPHA_MODE_" },
    .{ .zig = av.Channel, .prefix = "AV_CHAN_" },
    .{ .zig = av.Codec.Config, .prefix = "AV_CODEC_CONFIG_" },
    .{ .zig = av.PictureType, .prefix = "AV_PICTURE_TYPE_" },
    .{ .zig = av.HWDeviceType, .prefix = "AV_HWDEVICE_TYPE_" },
    .{ .zig = av.FrameSideDataType, .prefix = "AV_FRAME_DATA_" },
    .{ .zig = av.AudioServiceType, .prefix = "AV_AUDIO_SERVICE_TYPE_" },
    .{ .zig = av.TXType, .prefix = "AV_TX_" },
    .{ .zig = av.StreamGroup.ParamsType, .prefix = "AV_STREAM_GROUP_PARAMS_" },
};

test "hand-written enums match the FFmpeg headers" {
    var mismatch_count: usize = 0;

    inline for (checked_enums) |checked| {
        mismatch_count += countEnumMismatches(checked.zig, checked.prefix);
    }

    try std.testing.expectEqual(0, mismatch_count);
}

fn countEnumMismatches(comptime Enum: type, comptime prefix: []const u8) usize {
    @setEvalBranchQuota(100_000);
    var mismatch_count: usize = 0;

    inline for (comptime std.meta.tags(Enum)) |tag| {
        const c_name = prefix ++ @tagName(tag);
        if (!@hasDecl(c, c_name)) {
            std.debug.print("{s}.{s}: not in the header\n", .{ @typeName(Enum), @tagName(tag) });
            mismatch_count += 1;
        } else if (@backingInt(tag) != @field(c, c_name)) {
            std.debug.print("{s}.{s}: value {d}, header says {d}\n", .{ @typeName(Enum), @tagName(tag), @backingInt(tag), @field(c, c_name) });
            mismatch_count += 1;
        }
    }

    return mismatch_count;
}

test "hand-written structs match the FFmpeg headers" {
    var mismatch_count: usize = 0;

    inline for (checked_structs) |pair| {
        mismatch_count += countMismatches(pair.zig, pair.c);
    }

    try std.testing.expectEqual(0, mismatch_count);
}

fn countMismatches(comptime Zig: type, comptime C: type) usize {
    var mismatch_count: usize = 0;

    if (@sizeOf(Zig) != @sizeOf(C)) {
        std.debug.print("{s}: size {d}, header says {d}\n", .{ @typeName(Zig), @sizeOf(Zig), @sizeOf(C) });
        mismatch_count += 1;
    }

    inline for (comptime std.meta.fieldNames(Zig)) |field_name| {
        if (!@hasField(C, field_name)) {
            std.debug.print("{s}.{s}: not in the header\n", .{ @typeName(Zig), field_name });
            mismatch_count += 1;
        } else if (@offsetOf(Zig, field_name) != @offsetOf(C, field_name)) {
            std.debug.print("{s}.{s}: offset {d}, header says {d}\n", .{ @typeName(Zig), field_name, @offsetOf(Zig, field_name), @offsetOf(C, field_name) });
            mismatch_count += 1;
        }
    }

    return mismatch_count;
}

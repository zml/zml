//! Pins the FFmpeg component set of //zml/av/ffmpeg:ffmpeg.bzl: zml/av reads only through
//! custom IO, so network protocols and playlist demuxers must stay out.

const std = @import("std");
const testing = std.testing;

const av = @import("zml/av/ffmpeg");
const c = @import("c");

test "the demuxers zml/av reads are compiled in" {
    _ = try av.InputFormat.find("mov");
    _ = try av.InputFormat.find("matroska");
    _ = try av.InputFormat.find("ogg");
}

test "demuxers that open other files are left out" {
    try testing.expectError(error.DemuxerNotFound, av.InputFormat.find("hls"));
    try testing.expectError(error.DemuxerNotFound, av.InputFormat.find("concat"));
    try testing.expectError(error.DemuxerNotFound, av.InputFormat.find("dash"));
}

test "no protocol is compiled in" {
    try testing.expectEqual(null, c.avio_find_protocol_name("file:sample.mp4"));
    try testing.expectEqual(null, c.avio_find_protocol_name("http://example.com/sample.mp4"));
}

test "av1 decodes with dav1d" {
    const decoder = try av.Codec.find_decoder(.AV1);
    try testing.expectEqualStrings("libdav1d", std.mem.span(decoder.name));
}

test "the speech encoders that need outside libraries are built" {
    const opus = try av.Codec.find_encoder(.OPUS);
    try testing.expectEqualStrings("libopus", std.mem.span(opus.name));

    const mp3 = try av.Codec.find_encoder(.MP3);
    try testing.expectEqualStrings("libmp3lame", std.mem.span(mp3.name));
}

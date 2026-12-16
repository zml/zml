const std = @import("std");

const c = @import("zml/av/ffmpeg").c;

test "no protocol is compiled in, so FFmpeg only reads and writes through custom IO" {
    try std.testing.expectEqual(null, c.avio_find_protocol_name("file:sample.mp4"));
    try std.testing.expectEqual(null, c.avio_find_protocol_name("http://example.com/sample.mp4"));
}

test "demuxers that open other files are left out" {
    try std.testing.expectEqual(null, c.av_find_input_format("hls"));
    try std.testing.expectEqual(null, c.av_find_input_format("concat"));
    try std.testing.expectEqual(null, c.av_find_input_format("dash"));
}

test "the encoders that need outside libraries are built" {
    try std.testing.expect(c.avcodec_find_encoder_by_name("libopus") != null);
    try std.testing.expect(c.avcodec_find_encoder_by_name("libmp3lame") != null);
}

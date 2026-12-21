pub const c = @import("c");

test "libtorrent C ABI" {
    const std = @import("std");
    try std.testing.expect(std.mem.startsWith(u8, std.mem.span(c.lt_version()), "2.1.3"));
}

test "libtorrent reads a verified local piece" {
    const std = @import("std");
    const io = std.testing.io;
    const data = "hello";
    const metainfo = "d4:infod6:lengthi5e4:name5:hello12:piece lengthi16384e6:pieces20:" ++
        "\xaa\xf4\xc6\x1d\xdc\xc5\xe8\xa2\xda\xbe\xde\x0f\x3b\x48\x2c\xd9\xae\xa9\x43\x4d" ++
        "7:privatei1eee";

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "hello", .data = data });
    var path: [std.Io.Dir.max_path_bytes + 1]u8 = undefined;
    const path_len = try tmp.dir.realPath(io, &path);
    path[path_len] = 0;

    var diagnostic: c.lt_error = undefined;
    var session: ?*c.lt_session = null;
    try std.testing.expect(c.lt_session_create("", &session, &diagnostic) == c.LT_OK);
    defer c.lt_session_destroy(session);

    var torrent: ?*c.lt_torrent = null;
    try std.testing.expect(c.lt_session_add_metainfo(session, metainfo, metainfo.len, path[0..path_len :0], true, &torrent, &diagnostic) == c.LT_OK);
    defer c.lt_torrent_destroy(torrent);

    var metadata: c.lt_metadata = undefined;
    try std.testing.expect(c.lt_torrent_metadata(torrent, &metadata, &diagnostic) == c.LT_OK);
    try std.testing.expectEqual(@as(i32, 1), metadata.file_count);
    try std.testing.expectEqual(@as(i32, 1), metadata.piece_count);

    var file: c.lt_file_info = undefined;
    var name: [16]u8 = undefined;
    var name_size: usize = undefined;
    try std.testing.expect(c.lt_torrent_file(torrent, 0, &file, &name, name.len, &name_size, &diagnostic) == c.LT_OK);
    try std.testing.expectEqual(@as(i64, data.len), file.size);
    try std.testing.expectEqualStrings("hello", name[0 .. name_size - 1]);

    var have_piece = false;
    for (0..1000) |_| {
        try std.testing.expect(c.lt_torrent_have_piece(torrent, 0, &have_piece, &diagnostic) == c.LT_OK);
        if (have_piece) break;
        try io.sleep(.fromMilliseconds(10), .awake);
    }
    try std.testing.expect(have_piece);

    const ReadState = struct {
        torrent_id: u32,
        done: bool = false,
        valid: bool = false,

        fn onPiece(context: ?*anyopaque, event: [*c]const c.lt_piece_event) callconv(.c) void {
            const state: *@This() = @ptrCast(@alignCast(context.?));
            if (event.*.torrent_id != state.torrent_id or event.*.piece != 0) return;
            state.done = true;
            if (event.*.@"error".message[0] != 0 or event.*.size != data.len) return;
            const bytes: [*]const u8 = @ptrCast(event.*.data orelse return);
            state.valid = std.mem.eql(u8, bytes[0..event.*.size], data);
        }
    };

    var state: ReadState = .{ .torrent_id = c.lt_torrent_id(torrent) };
    try std.testing.expect(c.lt_torrent_request_piece(torrent, 0, 0, &diagnostic) == c.LT_OK);
    for (0..1000) |_| {
        try std.testing.expect(c.lt_session_poll(session, ReadState.onPiece, &state, &diagnostic) == c.LT_OK);
        if (state.done) break;
        try io.sleep(.fromMilliseconds(10), .awake);
    }
    try std.testing.expect(state.valid);
    try std.testing.expect(c.lt_session_remove(session, torrent, false, &diagnostic) == c.LT_OK);
}

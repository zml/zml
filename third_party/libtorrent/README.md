# libtorrent-rasterbar

This package builds libtorrent-rasterbar 2.1.3 with Boost 1.89 headers and OpenSSL.
It enables BitTorrent v1/v2, DHT, magnet metadata retrieval, HTTPS trackers and
piece deadlines. WebTorrent (WebRTC) is disabled.

Zig libraries can depend on `//third_party/libtorrent` and access the C ABI with
`const lt = @import("libtorrent").c;`. The VFS target already has this dependency.
See `libtorrent.h` for the complete binding API. Native C++ code can depend on
`@libtorrent//:libtorrent` directly.

## Usage and ownership

- Create a session with `lt_session_create`. Pass `NULL` for default listen
  interfaces or an empty string to disable listening. Supply a writable
  directory for libtorrent's storage when adding a magnet or an in-memory
  `.torrent` file. With `download_all = false`, files start with download
  priority zero and can be requested on demand.
- `lt_torrent_metadata` and file/piece operations return `LT_NOT_READY` while
  magnet metadata is still being fetched. File offsets are relative to the
  entire torrent, including pad files. Use `lt_torrent_file` with a null path
  buffer to obtain the required path capacity (including the NUL terminator)
  before allocating it and calling again.
- File and piece priorities range from 0 (skip) to 7 (highest). File priority
  changes can reset piece priorities. Request a piece using
  `lt_torrent_request_piece` with a relative deadline in milliseconds. This
  prioritizes the piece and requests an alert containing its verified bytes.
  Coalesce concurrent requests for the same piece, since libtorrent maintains
  one deadline per piece.
- Call `lt_session_poll` regularly from one consumer per session. Match the
  piece events by `lt_torrent_id` and piece index. Event data is borrowed and
  must be copied before the callback returns. An event with a nonempty error
  message denotes failure. Callbacks must not recursively poll or destroy the
  session. Torrent IDs are only valid for the lifetime of the torrent.
- The optional `lt_error` argument contains a diagnostic on `LT_ERROR`. A
  torrent's asynchronous error is available through `lt_torrent_status`.
  Queries can block while waiting for libtorrent's internal thread.
- Remove torrents with `lt_session_remove` (the delete flag controls deletion
  of downloaded files), using their owning session, then free the corresponding
  C handle with `lt_torrent_destroy`. Destroying the handle alone leaves the
  torrent active.
  Release handles before destroying their session. Synchronize handle and
  session destruction with callers.

Run `bazel test //third_party/libtorrent:test` for the Zig ABI smoke test and
the offline verified-piece read test.

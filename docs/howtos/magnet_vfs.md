# Load files through BitTorrent

ZML's read-only magnet VFS uses libtorrent to fetch torrent metadata and download
verified pieces when files are read. Opening, listing, and statting a file or
directory only requires metadata. A piece can overlap more than one file, so a
read may also fetch the adjacent bytes needed to verify that piece.

## Paths

Standard `magnet:?` links and `magnet://?` VFS URIs both work. Keep the original
query, including trackers, and use `#/` to separate it from a path inside the
torrent. The root is the torrent's directory, including its top-level folder
when present. Realpath returns the canonical `magnet://` form.

Model discovery also accepts a bare magnet when the torrent has a single
top-level directory containing a supported Safetensors entrypoint. For torrents
with multiple model directories, select a directory explicitly using `#/path`.

```sh
bazel run //examples/io:playground -- ls --path='magnet://?xt=urn:btih:<hash>'
bazel run //examples/io:playground -- cp --source='magnet://?xt=urn:btih:<hash>#/model/config.json' --destination=config.json
bazel run //examples/llm -- --model='magnet://?xt=urn:btih:<hash>#/model'
```

The examples and safetensors tool use `ZML_MAGNET_CACHE_DIR` if set, otherwise
`$XDG_CACHE_HOME/zml/magnet` or `$HOME/.cache/zml/magnet`. If neither environment
variable is available, the cache is `.zml-magnet-cache` in the working directory.
Each torrent has its own storage directory. Closing files or the VFS leaves
downloaded data in the cache. Libtorrent checks stored data before serving it.

## Zig API

```zig
var magnet: zml.io.VFS.Magnet = try .init(allocator, inner_io, .{
    .cache_dir = cache_dir,
});
defer magnet.deinit();
try vfs.register("magnet", magnet.io());
```

One instance owns a shared, lazily initialized libtorrent session. It coalesces
overlapping piece requests from concurrent readers and supports both streaming
and positional reads. Metadata and piece waits are cancelable and default to
120 seconds each. `Options` also exposes the libtorrent listen interfaces.
Streaming batch operations on magnet handles support `awaitAsync`; concurrent
batch submissions return `ConcurrencyUnavailable`. Independent reads can run
concurrently using `std.Io.concurrent`.

To explicitly start downloading an entire file, call
`try magnet.setFilePriority(uri, 4)` with its magnet VFS URI. Priority zero skips
the file, and priority seven is highest. Coordinate priority changes with any
ongoing reads, because libtorrent recalculates piece priorities when file
priorities change. Canceling a read releases its in-memory request, but pieces
already requested may still finish downloading.

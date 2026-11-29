const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

const log = std.log.scoped(.vfs);

pub const std_options: std.Options = .{
    .log_level = .info,
};

const CliArgs = union(enum) {
    cat: struct { path: []const u8 },
    tree: struct { path: []const u8 },
    ls: struct { path: []const u8 },
    cp: struct {
        source: []const u8,
        destination: []const u8,
    },
    stat: struct { path: []const u8 },
    realpath: struct { path: []const u8 },
    safetensors: struct { path: []const u8 },
    load: struct {
        path: []const u8,
        mesh_type: enum { replicated, sharded } = .sharded,
    },

    pub const help =
        \\Usage: playground <command> [options]
        \\
        \\Commands:
        \\  cat         --path=<path>                                        Print file contents.
        \\  tree        --path=<path>                                        List directories recursively (up to 10 levels).
        \\  ls          --path=<path>                                        List directory entries.
        \\  cp          --source=<source> --destination=<path>               Copy a file.
        \\  stat        --path=<path>                                        Print file or directory size and kind.
        \\  realpath    --path=<path>                                        Resolve a directory's absolute path.
        \\  safetensors --path=<path>                                        Print the tensor tree of a safetensors registry.
        \\  load        --path=<path> --mesh-type=<replicated|sharded>       Load tensors; mode is replicated or sharded.
        \\
        \\Paths support local files and file://, https://, hf://, s3://, and gs:// URLs.
        \\All listed command options are required.
        \\
        \\Use -h or --help before the command to show this help.
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    const cli_args = stdx.flags.parseProcessArgs(init.minimal, CliArgs);

    var http_client: std.http.Client = .{ .allocator = allocator, .io = init.io };

    try http_client.initDefaultProxies(allocator, init.environ_map);
    defer http_client.deinit();

    var vfs_file: zml.io.VFS.File = .init(allocator, init.io, .{});
    defer vfs_file.deinit();

    var vfs_https: zml.io.VFS.HTTP = try .init(allocator, init.io, &http_client, .https);
    defer vfs_https.deinit();

    var hf_vfs: zml.io.VFS.HF = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer hf_vfs.deinit();

    var s3_vfs: zml.io.VFS.S3 = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer s3_vfs.deinit();

    var gcs_vfs: zml.io.VFS.GCS = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer gcs_vfs.deinit();

    var vfs: zml.io.VFS = try .init(allocator, init.io);
    defer vfs.deinit();

    try vfs.register("file", vfs_file.io());
    try vfs.register("https", vfs_https.io());
    try vfs.register("hf", hf_vfs.io());
    try vfs.register("s3", s3_vfs.io());
    try vfs.register("gs", gcs_vfs.io());

    const io = vfs.io();

    const buffer = try allocator.alignedAlloc(u8, .fromByteUnits(4 * zml.KiB), 16 * zml.MiB);
    defer allocator.free(buffer);

    var stdout_writer = std.Io.File.stdout().writer(io, buffer);
    defer stdout_writer.interface.flush() catch {};

    switch (cli_args) {
        .cat => |args| {
            var file = try std.Io.Dir.openFile(.cwd(), io, args.path, .{ .mode = .read_only });
            defer file.close(io);

            var reader: std.Io.File.Reader = .initStreaming(file, io, &.{});

            const read = try reader.interface.streamRemaining(&stdout_writer.interface);
            _ = try stdout_writer.interface.write("\n");

            try stdout_writer.interface.print("Wrote {B:.2} to stdout from {s}\n", .{ read, args.path });
        },
        .ls => |args| {
            var dir = try std.Io.Dir.openDir(.cwd(), io, args.path, .{ .iterate = true });
            defer dir.close(io);

            const dir_stat = try dir.stat(io);
            try stdout_writer.interface.print("{s} - {B:.2}\n", .{ args.path, dir_stat.size });

            var counts: TreeCounts = .{};
            try printTree(io, &stdout_writer.interface, dir, "", 1, &counts);
            try stdout_writer.interface.print("\n{d} directories, {d} files\n", .{ counts.dirs, counts.files });
        },
        .tree => |args| {
            var dir = try std.Io.Dir.openDir(.cwd(), io, args.path, .{ .iterate = true });
            defer dir.close(io);

            const dir_stat = try dir.stat(io);
            try stdout_writer.interface.print("{s} - {B:.2}\n", .{ args.path, dir_stat.size });

            var counts: TreeCounts = .{};
            try printTree(io, &stdout_writer.interface, dir, "", 10, &counts);
            try stdout_writer.interface.print("\n{d} directories, {d} files\n", .{ counts.dirs, counts.files });
        },
        .cp => |args| {
            const source = try std.Io.Dir.openFile(.cwd(), io, args.source, .{});
            defer source.close(io);

            const destination = try std.Io.Dir.createFile(.cwd(), io, args.destination, .{});
            defer destination.close(io);

            var reader: std.Io.File.Reader = .initStreaming(source, io, &.{});
            var writer = destination.writer(io, buffer);

            const read = try reader.interface.streamRemaining(&writer.interface);
            try writer.interface.flush();

            try stdout_writer.interface.print("Copied {B:.2} from {s} to {s}\n", .{ read, args.source, args.destination });
        },
        .stat => |args| {
            const stat = std.Io.Dir.statFile(.cwd(), io, args.path, .{}) catch |err| blk: {
                if (err == error.IsDir) {
                    var dir = try std.Io.Dir.openDir(.cwd(), io, args.path, .{});
                    defer dir.close(io);

                    break :blk try dir.stat(io);
                }
                return err;
            };

            try stdout_writer.interface.print("{s}: {B:.2} ({s})\n", .{ args.path, stat.size, @tagName(stat.kind) });
        },
        .realpath => |args| {
            var dir = try std.Io.Dir.openDir(.cwd(), io, args.path, .{});
            defer dir.close(io);

            var real_path_buf: [256]u8 = undefined;
            const len = try dir.realPath(io, &real_path_buf);

            try stdout_writer.interface.print("{s}\n", .{real_path_buf[0..len]});
        },
        .safetensors => |args| {
            var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.path);
            defer registry.deinit();

            const root = try TensorNode.init(init.arena.allocator(), "");

            for (registry.tensors.values()) |tensor| {
                var current = root;
                var parts = std.mem.tokenizeScalar(u8, tensor.name, '.');
                while (parts.next()) |part| {
                    const gop = try current.children.getOrPut(current.allocator, part);
                    if (!gop.found_existing) {
                        gop.value_ptr.* = try TensorNode.init(init.arena.allocator(), part);
                    }
                    current = gop.value_ptr.*;
                }

                current.tensor = tensor;
            }

            try stdout_writer.interface.print("{s}\n", .{args.path});
            try printTensorTree(&stdout_writer.interface, root, "", true, true);
            try stdout_writer.interface.flush();
        },
        .load => |args| {
            const platform: *zml.Platform = try .auto(allocator, io, .{});
            defer platform.deinit(allocator, io);

            var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.path);
            defer registry.deinit();

            const tensor_parallel: *const zml.Mesh = try platform.registerMesh(
                "tp",
                .mesh(.{ .model = .high_bandwidth }),
            );
            const tp_partitioning: zml.Sharding.Partitioning = .init(&.{.sharded(@intCast(tensor_parallel.resolveLogicalAxis("model").?))});

            var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &.{tensor_parallel});
            defer store.deinit();

            const AllTensorsModel = struct {
                tensors: []zml.Tensor,
            };

            const tensor_count = registry.tensors.count();

            const tensors = try allocator.alloc(zml.Tensor, tensor_count);
            defer allocator.free(tensors);

            var load_count: usize = 0;
            for (registry.tensors.keys(), registry.tensors.values()) |name, tensor| {
                tensors[load_count] = switch (args.mesh_type) {
                    .replicated => store.view().createReplicatedTensor(name, null),
                    .sharded => if (tensor.shape.rank() > 0)
                        store.view().createTensor(name, null, .tp, tp_partitioning)
                    else
                        store.view().createReplicatedTensor(name, null),
                };
                load_count += 1;
            }

            const model: AllTensorsModel = .{ .tensors = tensors };

            var progress = std.Progress.start(io, .{ .root_name = "zml.examples.load" });
            progress.increaseEstimatedTotalItems(load_count);
            defer progress.end();

            const now: std.Io.Timestamp = .now(io, .awake);

            var buffers = try zml.mem.bufferize(allocator, AllTensorsModel, &model);
            defer {
                for (buffers.tensors) |*b| b.deinit();
                allocator.free(buffers.tensors);
            }

            var loader: zml.io.Loader = try .init(allocator, platform, .{
                .parallelism = 8,
                .dma_chunks = 16,
                .dma_chunk_size = 256 * zml.MiB,
            });
            defer loader.deinit();

            try loader.load(io, AllTensorsModel, &model, &buffers, &store, .{ .progress = &progress });
            try loader.await(io);

            const took = now.untilNow(io, .awake);
            const total_bytes: u64 = loader.bytes_loaded.raw;
            const bytes_per_sec: u64 = @intFromFloat(@as(f64, @floatFromInt(total_bytes)) / (@as(f64, @floatFromInt(took.nanoseconds)) / std.time.ns_per_s));
            log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ total_bytes, took, bytes_per_sec });
        },
    }
}

const TreeCounts = struct {
    dirs: usize = 0,
    files: usize = 0,
};

fn printTree(io: std.Io, writer: *std.Io.Writer, dir: std.Io.Dir, prefix: []const u8, max_depth: usize, counts: *TreeCounts) !void {
    if (max_depth == 0) return;

    var entries: stdx.BoundedArray(std.Io.Dir.Entry, 1024) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        entries.appendAssumeCapacity(entry);
    }

    for (entries.constSlice(), 0..) |entry, idx| {
        const is_last = (idx == entries.len - 1);
        const connector = if (is_last) "└── " else "├── ";
        const extension = if (is_last) "    " else "│   ";

        const size: u64 = switch (entry.kind) {
            .file, .sym_link => blk: {
                const stat = try dir.statFile(io, entry.name, .{});
                break :blk stat.size;
            },
            .directory => blk: {
                var sub_dir = dir.openDir(io, entry.name, .{}) catch break :blk 0;
                defer sub_dir.close(io);

                const stat = try sub_dir.stat(io);
                break :blk stat.size;
            },
            else => 0,
        };

        try writer.print("{s}{s}{s} - {B:.2}\n", .{ prefix, connector, entry.name, size });

        if (entry.kind == .directory) {
            counts.dirs += 1;
            var sub_dir = dir.openDir(io, entry.name, .{ .iterate = true }) catch continue;
            defer sub_dir.close(io);

            var new_prefix_buf: [4096]u8 = undefined;
            const new_prefix = std.fmt.bufPrint(&new_prefix_buf, "{s}{s}", .{ prefix, extension }) catch continue;
            try printTree(io, writer, sub_dir, new_prefix, max_depth - 1, counts);
        } else {
            counts.files += 1;
        }
    }
}

const TensorNode = struct {
    name: []const u8,
    children: std.StringArrayHashMapUnmanaged(*TensorNode) = .empty,
    allocator: std.mem.Allocator,
    tensor: ?zml.safetensors.Tensor = null,

    fn init(allocator: std.mem.Allocator, name: []const u8) !*TensorNode {
        const node = try allocator.create(TensorNode);
        node.* = .{
            .name = name,
            .allocator = allocator,
        };
        return node;
    }
};

fn getSortedChildren(allocator: std.mem.Allocator, node: *TensorNode) ![]*TensorNode {
    const children_nodes = try allocator.alloc(*TensorNode, node.children.count());
    var it = node.children.iterator();
    var idx: usize = 0;
    while (it.next()) |entry| : (idx += 1) {
        children_nodes[idx] = entry.value_ptr.*;
    }

    std.mem.sort(*TensorNode, children_nodes, {}, struct {
        fn lessThan(_: void, a: *TensorNode, b: *TensorNode) bool {
            const a_num = std.fmt.parseInt(usize, a.name, 10) catch null;
            const b_num = std.fmt.parseInt(usize, b.name, 10) catch null;
            if (a_num != null and b_num != null) return a_num.? < b_num.?;
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lessThan);
    return children_nodes;
}

fn printTensorTree(
    writer: anytype,
    node: *TensorNode,
    prefix: []const u8,
    is_last: bool,
    is_root: bool,
) !void {
    const allocator = node.allocator;

    if (is_root) {
        const children_nodes = try getSortedChildren(allocator, node);
        for (children_nodes, 0..) |child, i| {
            try printTensorTree(writer, child, "", i == children_nodes.len - 1, false);
        }
        return;
    }

    var compacted_name = node.name;
    var walk = node;
    while (walk.children.count() == 1 and walk.tensor == null) {
        const next = walk.children.values()[0];
        compacted_name = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ compacted_name, next.name });
        walk = next;
    }

    const connector = if (is_last) "└── " else "├── ";
    try writer.print("{s}{s}{s}", .{ prefix, connector, compacted_name });

    if (walk.tensor) |t| {
        try writer.print(" [shape={f} size={B:.2}]", .{ t.shape, t.byteSize() });
    }
    try writer.print("\n", .{});

    const extension = if (is_last) "    " else "│   ";
    const child_prefix = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, extension });
    const children_nodes = try getSortedChildren(allocator, walk);

    const show_count = 2;
    const skip_threshold = 8;

    for (children_nodes, 0..) |child, i| {
        if (children_nodes.len > skip_threshold) {
            if (i >= show_count and i < children_nodes.len - show_count) {
                if (i == show_count) {
                    try writer.print("{s}├── ...\n", .{child_prefix});
                }
                continue;
            }
        }
        try printTensorTree(writer, child, child_prefix, i == children_nodes.len - 1, false);
    }
}

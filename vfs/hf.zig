const std = @import("std");

const stdx = @import("stdx");

const parallel_read = @import("parallel_read.zig");
const VFSBase = @import("base.zig").VFSBase;

const log = std.log.scoped(.@"zml/vfs/hf");

const ParallelRead = struct {
    const Pool = parallel_read.Pool(Job);

    const Batch = struct {
        state: parallel_read.BatchState,
        uri: std.Uri,
        url: []const u8,
        authorization: std.http.Client.Request.Headers.Value,
    };

    pub const Job = struct {
        data: []const []u8,
        file_offset: u64,
        chunk_offset: usize,
        chunk_len: usize,
        batch: *Batch,

        pub fn perform(job: Job, client: *std.http.Client) anyerror!parallel_read.Status {
            var range_buf: [64]u8 = undefined;
            const range_header = std.fmt.bufPrint(
                &range_buf,
                "bytes={d}-{d}",
                .{ job.file_offset, job.file_offset + @as(u64, @intCast(job.chunk_len - 1)) },
            ) catch unreachable;

            var req = client.request(.GET, job.batch.uri, .{
                .headers = .{
                    .accept_encoding = .{ .override = "identity" },
                    .authorization = job.batch.authorization,
                },
                .extra_headers = &.{.{ .name = "Range", .value = range_header }},
            }) catch |err| {
                switch (err) {
                    // transient connect failures
                    error.ConnectionRefused,
                    error.ConnectionResetByPeer,
                    error.HostUnreachable,
                    error.NetworkUnreachable,
                    error.NetworkDown,
                    error.Timeout,
                    error.NameServerFailure,
                    => {
                        log.warn("Failed to connect: {}", .{err});
                        return .retry();
                    },
                    else => {
                        log.err("Failed to connect: {}", .{err});
                        return err;
                    },
                }
            };
            defer req.deinit();

            req.sendBodiless() catch |err| switch (err) {
                error.WriteFailed => {
                    log.warn("Failed to send headers: {}", .{err});
                    return .retry();
                },
            };

            var redirect_buffer: [8 * 1024]u8 = undefined;
            var res = req.receiveHead(&redirect_buffer) catch |err| {
                switch (err) {
                    // stale keep-alive / peer closed while waiting for response head
                    error.HttpConnectionClosing,
                    error.HttpRequestTruncated,

                    // transport read/write failure; retry on a fresh connection
                    error.ReadFailed,
                    error.WriteFailed,

                    // transient connect failures
                    error.ConnectionRefused,
                    error.ConnectionResetByPeer,
                    error.HostUnreachable,
                    error.NetworkUnreachable,
                    error.NetworkDown,
                    error.Timeout,
                    error.NameServerFailure,
                    => {
                        log.warn("Failed to receive headers: {}", .{err});
                        return .retry();
                    },
                    else => {
                        log.err("Failed to receive headers: {}", .{err});
                        return err;
                    },
                }
            };

            if (res.head.status != .partial_content and res.head.status != .ok) {
                const status: parallel_read.Status = switch (res.head.status) {
                    .request_timeout => .retry(),
                    .too_many_requests => b: {
                        var it = res.head.iterateHeaders();
                        while (it.next()) |header| {
                            if (std.ascii.eqlIgnoreCase(header.name, "RateLimit")) {
                                var parts = std.mem.splitScalar(u8, header.value, ';');
                                while (parts.next()) |part| {
                                    const p = std.mem.trim(u8, part, " \t");
                                    if (std.mem.startsWith(u8, p, "t=")) {
                                        const seconds = std.fmt.parseInt(u32, p[2..], 10) catch continue;
                                        break :b .{ .retry_after = .fromSeconds(seconds) };
                                    }
                                }
                            }
                        }
                        break :b .retry();
                    },
                    else => if (res.head.status.class() == .server_error) .retry() else {
                        log.err("Failed to perform read for {s}\n{s}", .{ job.batch.url, res.head.bytes });
                        return error.RequestFailed;
                    },
                };
                log.warn("Failed to perform read for {s}\n{s}", .{ job.batch.url, res.head.bytes });
                return status;
            }

            const content_range = blk: {
                var it = res.head.iterateHeaders();
                while (it.next()) |header| {
                    if (std.ascii.eqlIgnoreCase(header.name, "Content-Range")) {
                        break :blk parallel_read.parseContentRange(header.value);
                    }
                }
                break :blk null;
            };

            const reader = res.reader(&.{});
            parallel_read.readChunk(reader, content_range, job.file_offset, job.data, job.chunk_offset, job.chunk_len) catch |err| {
                switch (err) {
                    error.EndOfStream,
                    error.ReadFailed,
                    => {
                        log.warn("Failed to read from response: {}", .{err});
                        return .retry();
                    },
                    else => {
                        log.err("Failed to read from response: {}", .{err});
                        return err;
                    },
                }
            };

            return .success;
        }
    };
};

pub const API = struct {
    const TREE_URL_TEMPLATE = "https://huggingface.co/api/models/{[repo]s}/{[model]s}/tree/{[rev]s}/?expand=false&recursive=true&limit=1000";
    const LFS_FILE_URL_TEMPLATE = "https://huggingface.co/{[repo]s}/{[model]s}/resolve/{[rev]s}/{[path]s}";

    pub const Tree = struct {
        oid: []const u8,
        path: []const u8,
        type: []const u8,
        size: u64,
    };
};

const ReadState = struct { children: []const TreeNode, index: usize };

pub const TreeNode = struct {
    name: []const u8,
    kind: std.Io.File.Kind,
    size: u64,
    children: ?std.ArrayList(TreeNode),

    fn deinit(self: *TreeNode, allocator: std.mem.Allocator) void {
        allocator.free(self.name);
        if (self.children) |*children| {
            for (children.items) |*child| child.deinit(allocator);
            children.deinit(allocator);
        }
    }
};

const RepoKey = struct {
    repo: []const u8,
    model: []const u8,
    rev: []const u8,

    fn format(self: RepoKey, buffer: []u8) ![]u8 {
        return std.fmt.bufPrint(buffer, "{s}/{s}@{s}", .{ self.repo, self.model, self.rev });
    }

    fn allocFormat(self: RepoKey, allocator: std.mem.Allocator) ![]u8 {
        return std.fmt.allocPrint(allocator, "{s}/{s}@{s}", .{ self.repo, self.model, self.rev });
    }

    fn treeUrl(self: RepoKey, buffer: []u8) ![]u8 {
        return std.fmt.bufPrint(buffer, API.TREE_URL_TEMPLATE, self);
    }
};

pub const HF = struct {
    pub const InitOpts = struct {
        read_pool: parallel_read.InitOpts = .{
            // Chunk size needs to be big enough to avoid hitting the rate limits of HF.
            .chunk_size = 32 << 20,
            .num_workers = 32,
            .queue_capacity = 128,
            .max_retries = 5,
            .retry_initial_delay = .fromMilliseconds(500),
            .retry_max_delay = .fromSeconds(30),
        },
    };

    pub const Repo = struct {
        repo: []const u8,
        model: []const u8,
        rev: []const u8,
        path: []const u8,

        pub fn parse(uri: []const u8) !Repo {
            var parts = std.mem.splitScalar(u8, uri, '/');
            var repo: Repo = .{
                .repo = parts.first(),
                .model = parts.next() orelse return error.InvalidURI,
                .rev = "main",
                .path = std.mem.trimEnd(u8, parts.rest(), "/"),
            };
            if (std.mem.findScalar(u8, repo.model, '@')) |at_index| {
                repo.rev = repo.model[at_index + 1 ..];
                repo.model = repo.model[0..at_index];
            }
            return repo;
        }

        fn toKey(self: Repo) RepoKey {
            return .{ .repo = self.repo, .model = self.model, .rev = self.rev };
        }
    };

    const Handle = struct {
        pub const Type = enum { file, directory };

        type: Type,
        uri: []const u8,
        pos: u64,
        size: u64,
        // Directory handles borrow the selected subtree from the immutable cached tree.
        children: []const TreeNode = &.{},

        pub fn init(allocator: std.mem.Allocator, handle_type: Type, uri: []const u8, size: u64) !Handle {
            return .{
                .type = handle_type,
                .uri = try allocator.dupe(u8, uri),
                .pos = 0,
                .size = size,
            };
        }

        pub fn deinit(self: *Handle, allocator: std.mem.Allocator) void {
            allocator.free(self.uri);
        }
    };

    allocator: std.mem.Allocator,
    mutex: std.Io.Mutex = .init,
    client: *std.http.Client,
    authorization: std.http.Client.Request.Headers.Value,
    read_pool: *ParallelRead.Pool,
    handles: stdx.SegmentedList(Handle, 0) = .{},
    closed_handles: std.ArrayList(u32) = .empty,
    base: VFSBase,
    trees: std.StringHashMapUnmanaged(std.ArrayList(TreeNode)) = .{},
    dir_read_states: std.AutoHashMapUnmanaged(*std.Io.Dir.Reader, ReadState) = .{},

    pub fn init(allocator: std.mem.Allocator, inner: std.Io, http_client: *std.http.Client, hf_token: ?[]const u8, opts: InitOpts) !HF {
        const read_pool = try allocator.create(ParallelRead.Pool);
        errdefer allocator.destroy(read_pool);

        try read_pool.init(allocator, inner, http_client, opts.read_pool);
        errdefer read_pool.deinit(allocator, inner);

        var self: HF = .{
            .allocator = allocator,
            .base = .init(inner),
            .client = http_client,
            .authorization = if (hf_token) |token| blk: {
                break :blk .{
                    .override = try std.fmt.allocPrint(allocator, "Bearer {s}", .{std.mem.trim(u8, token, " \t\n\r")}),
                };
            } else blk: {
                break :blk .default;
            },
            .read_pool = read_pool,
        };
        errdefer switch (self.authorization) {
            .default, .omit => {},
            .override => |t| self.allocator.free(t),
        };

        return self;
    }

    pub fn auto(allocator: std.mem.Allocator, inner: std.Io, http_client: *std.http.Client, environ_map: *std.process.Environ.Map) !HF {
        const hf_token = if (environ_map.get("HF_TOKEN")) |token| blk: {
            break :blk try allocator.dupe(u8, token);
        } else blk: {
            const home_path = environ_map.get("HOME") orelse break :blk null;

            var path_buf: [256]u8 = undefined;
            const token_path = std.fmt.bufPrint(&path_buf, "{s}/.cache/huggingface/token", .{home_path}) catch break :blk null;

            var file = std.Io.Dir.openFileAbsolute(inner, token_path, .{ .mode = .read_only }) catch break :blk null;
            defer file.close(inner);

            const size = file.stat(inner) catch break :blk null;
            var reader = file.reader(inner, &.{});
            const token = reader.interface.readAlloc(allocator, size.size) catch break :blk null;

            break :blk token;
        };
        defer if (hf_token) |tk| allocator.free(tk);

        if (hf_token == null) log.warn("No Hugging Face authentication token found in environment or home config; proceeding without authentication.", .{});

        return init(allocator, inner, http_client, hf_token, .{});
    }

    pub fn deinit(self: *HF) void {
        self.read_pool.deinit(self.allocator, self.base.inner);
        self.allocator.destroy(self.read_pool);

        var idx: usize = 0;
        while (idx < self.handles.len) : (idx += 1) {
            const is_closed = for (self.closed_handles.items) |closed_idx| {
                if (closed_idx == idx) break true;
            } else false;

            if (!is_closed) {
                self.handles.at(idx).deinit(self.allocator);
            }
        }
        self.handles.deinit(self.allocator);
        self.closed_handles.deinit(self.allocator);

        var it = self.trees.iterator();
        while (it.next()) |entry| {
            for (entry.value_ptr.items) |*node| {
                node.deinit(self.allocator);
            }
            entry.value_ptr.deinit(self.allocator);
            self.allocator.free(entry.key_ptr.*);
        }
        self.trees.deinit(self.allocator);
        self.dir_read_states.deinit(self.allocator);

        switch (self.authorization) {
            .default, .omit => {},
            .override => |t| self.allocator.free(t),
        }
    }

    pub fn io(self: *HF) std.Io {
        return .{
            .userdata = &self.base,
            .vtable = &comptime VFSBase.vtable(.{
                .operate = operate,
                .dirOpenDir = dirOpenDir,
                .dirStat = dirStat,
                .dirStatFile = dirStatFile,
                .dirAccess = dirAccess,
                .dirOpenFile = dirOpenFile,
                .dirClose = dirClose,
                .dirRead = dirRead,
                .dirRealPath = dirRealPath,
                .dirRealPathFile = dirRealPathFile,
                .fileStat = fileStat,
                .fileLength = fileLength,
                .fileClose = fileClose,
                .fileReadPositional = fileReadPositional,
                .fileSeekBy = fileSeekBy,
                .fileSeekTo = fileSeekTo,
                .fileRealPath = fileRealPath,
            }),
        };
    }

    fn openHandle(self: *HF) !struct { u32, *Handle } {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

        if (self.closed_handles.pop()) |idx| {
            return .{ idx, self.handles.at(idx) };
        }
        const len: u32 = @intCast(self.handles.len);
        return .{ len, try self.handles.addOne(self.allocator) };
    }

    fn closeHandle(self: *HF, idx: u32) !void {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

        self.handles.at(idx).deinit(self.allocator);
        try self.closed_handles.append(self.allocator, idx);
    }

    fn getFileHandle(self: *HF, file: std.Io.File) *Handle {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        return self.handles.at(@intCast(file.handle));
    }

    fn getDirHandle(self: *HF, dir: std.Io.Dir) *Handle {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        return self.handles.at(@intCast(dir.handle));
    }

    fn resolvePath(self: *HF, dir: std.Io.Dir, sub_path: []const u8, out_buffer: []u8) ![]u8 {
        if (std.meta.eql(dir, std.Io.Dir.cwd())) {
            return try std.fmt.bufPrint(out_buffer, "{s}", .{sub_path});
        }

        const handle = self.getDirHandle(dir);

        const trimmed_uri = std.mem.trimEnd(u8, handle.uri, "/");
        const trimmed_sub_path = std.mem.trimStart(u8, sub_path, "/");

        if (trimmed_uri.len == 0) return try std.fmt.bufPrint(out_buffer, "{s}", .{trimmed_sub_path});
        if (trimmed_sub_path.len == 0) return try std.fmt.bufPrint(out_buffer, "{s}", .{trimmed_uri});
        return try std.fmt.bufPrint(out_buffer, "{s}/{s}", .{ trimmed_uri, trimmed_sub_path });
    }

    fn getOrFetchTree(self: *HF, repo: Repo) !std.ArrayList(TreeNode) {
        const key = repo.toKey();

        var cache_key_buffer: [512]u8 = undefined;

        const cache_key_lookup = try key.format(&cache_key_buffer);

        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

        // The tree's backing storage is immutable; return a copy of the list
        // rather than a pointer into the hash map that can move on insertion.
        if (self.trees.get(cache_key_lookup)) |tree| return tree;

        const cache_key = try key.allocFormat(self.allocator);
        errdefer self.allocator.free(cache_key);
        var tree_root = try self.fetchTreeFromAPI(key);
        errdefer {
            for (tree_root.items) |*node| node.deinit(self.allocator);
            tree_root.deinit(self.allocator);
        }
        try self.trees.put(self.allocator, cache_key, tree_root);

        return tree_root;
    }

    fn fetchTreeFromAPI(self: *HF, key: RepoKey) !std.ArrayList(TreeNode) {
        var url_buffer: [8 * 1024]u8 = undefined;
        return self.fetchTree(try key.treeUrl(&url_buffer));
    }

    fn fetchTree(self: *HF, first_url: []const u8) !std.ArrayList(TreeNode) {
        const origin = try std.Uri.parse(first_url);
        var origin_host_buffer: [256]u8 = undefined;
        const origin_host = try (origin.host orelse return error.InvalidURI).toRaw(&origin_host_buffer);
        var next_url: ?[]u8 = try self.allocator.dupe(u8, first_url);
        defer if (next_url) |url| self.allocator.free(url);
        var tree_root: std.ArrayList(TreeNode) = .empty;
        errdefer {
            for (tree_root.items) |*node| node.deinit(self.allocator);
            tree_root.deinit(self.allocator);
        }

        while (next_url) |url| {
            next_url = null;
            defer self.allocator.free(url);
            const uri = try std.Uri.parse(url);
            var host_buffer: [256]u8 = undefined;
            const host = try (uri.host orelse return error.InvalidURI).toRaw(&host_buffer);
            // Pagination must not forward the HF authorization header to a different origin.
            if (!std.ascii.eqlIgnoreCase(origin.scheme, uri.scheme) or
                !std.ascii.eqlIgnoreCase(origin_host, host) or origin.port != uri.port)
                return error.InvalidPaginationUrl;
            log.info("Fetching from HF: {s}", .{url});

            var req = try self.client.request(.GET, uri, .{
                .headers = .{
                    .accept_encoding = .{ .override = "identity" },
                    .authorization = self.authorization,
                },
            });
            defer req.deinit();
            try req.sendBodiless();

            var redirect_buffer: [8 * 1024]u8 = undefined;
            var res = try req.receiveHead(&redirect_buffer);
            if (res.head.status != .ok) {
                log.err("Failed to fetch tree: status={}", .{res.head.status});
                return error.RequestFailed;
            }

            // The response header storage may be reused when reading the body.
            var headers = res.head.iterateHeaders();
            while (headers.next()) |header| {
                if (!std.ascii.eqlIgnoreCase(header.name, "link")) continue;
                if (nextPageUrl(header.value)) |next| {
                    next_url = try self.allocator.dupe(u8, next);
                    break;
                }
            }

            var transfer_buffer: [4096]u8 = undefined;
            const body = try res.reader(&transfer_buffer).allocRemaining(self.allocator, .unlimited);
            defer self.allocator.free(body);
            const parsed = try std.json.parseFromSlice(
                []API.Tree,
                self.allocator,
                body,
                .{ .ignore_unknown_fields = true },
            );
            defer parsed.deinit();
            for (parsed.value) |item| {
                try insertTreeNode(self.allocator, &tree_root, item);
            }
        }
        return tree_root;
    }

    fn nextPageUrl(link: []const u8) ?[]const u8 {
        var rest = link;
        while (std.mem.findScalar(u8, rest, '<')) |start| {
            rest = rest[start + 1 ..];
            const end = std.mem.findScalar(u8, rest, '>') orelse return null;
            const target = rest[0..end];
            rest = rest[end + 1 ..];
            const separator = std.mem.findScalar(u8, rest, ',') orelse rest.len;
            var params = std.mem.splitScalar(u8, rest[0..separator], ';');
            while (params.next()) |param| {
                const relation = std.mem.trim(u8, param, " \t");
                if (std.mem.eql(u8, relation, "rel=\"next\"") or std.mem.eql(u8, relation, "rel=next")) return target;
            }
            rest = rest[separator..];
        }
        return null;
    }

    test "HF pagination selects only the next link" {
        const next = "https://huggingface.co/api/models/org/model/tree/main?cursor=page2";
        try std.testing.expectEqualStrings(next, nextPageUrl("<previous>; rel=\"prev\", <" ++ next ++ ">; rel=\"next\"").?);
        try std.testing.expectEqualStrings(next, nextPageUrl("<" ++ next ++ ">; rel=next").?);
        try std.testing.expect(nextPageUrl("<previous>; rel=\"prev\"") == null);
        try std.testing.expect(nextPageUrl("") == null);
    }

    fn serveTestTreePages(inner: std.Io, server: *std.Io.net.Server, next_link: []const u8) !void {
        const pages = [_][]const u8{
            "[{\"oid\":\"a\",\"path\":\"config.json\",\"type\":\"file\",\"size\":10},{\"oid\":\"b\",\"path\":\"subdir\",\"type\":\"directory\",\"size\":0}]",
            "[{\"oid\":\"c\",\"path\":\"subdir/model.safetensors\",\"type\":\"file\",\"size\":42}]",
        };
        for (pages, 0..) |page, i| {
            const stream = try server.accept(inner);
            defer stream.close(inner);
            var read_buffer: [4096]u8 = undefined;
            var write_buffer: [4096]u8 = undefined;
            var reader = stream.reader(inner, &read_buffer);
            var writer = stream.writer(inner, &write_buffer);
            var http_server: std.http.Server = .init(&reader.interface, &writer.interface);
            var request = try http_server.receiveHead();
            try std.testing.expectEqualStrings(if (i == 0) "/tree" else "/tree?cursor=page2", request.head.target);
            try request.respond(page, .{
                .keep_alive = false,
                .extra_headers = if (i == 0) &.{.{ .name = "Link", .value = next_link }} else &.{},
            });
        }
    }

    test "HF fetches all metadata pages into the same tree" {
        const allocator = std.testing.allocator;
        const inner = std.testing.io;
        const address = try std.Io.net.IpAddress.parse("127.0.0.1", 0);
        var server = try address.listen(inner, .{});
        defer server.deinit(inner);
        const port = server.socket.address.getPort();
        var url_buffer: [128]u8 = undefined;
        const url = try std.fmt.bufPrint(&url_buffer, "http://127.0.0.1:{d}/tree", .{port});
        var link_buffer: [256]u8 = undefined;
        const link = try std.fmt.bufPrint(&link_buffer, "<{s}?cursor=page2>; rel=\"next\"", .{url});
        var task = try inner.concurrent(serveTestTreePages, .{ inner, &server, link });
        defer _ = task.cancel(inner) catch {};

        var client: std.http.Client = .{ .allocator = allocator, .io = inner };
        defer client.deinit();
        var backend = try HF.init(allocator, inner, &client, null, .{});
        defer backend.deinit();
        var tree = try backend.fetchTree(url);
        defer {
            for (tree.items) |*node| node.deinit(allocator);
            tree.deinit(allocator);
        }
        try task.await(inner);
        try std.testing.expectEqual(@as(u64, 10), getSizeFromTree(tree, "config.json").?);
        try std.testing.expectEqual(@as(u64, 42), getSizeFromTree(tree, "subdir/model.safetensors").?);
        try std.testing.expectEqual(@as(usize, 1), findDirChildren(tree.items, "subdir").?.len);
    }

    test "HF metadata is fetched from and cached by repository root" {
        const root = try Repo.parse("org/model@revision");
        const nested = try Repo.parse("org/model@revision/subdir/child");
        try std.testing.expectEqualDeep(root.toKey(), nested.toKey());
        var buffer: [512]u8 = undefined;
        try std.testing.expectEqualStrings("org/model@revision", try nested.toKey().format(&buffer));
        try std.testing.expectEqualStrings("https://huggingface.co/api/models/org/model/tree/revision/?expand=false&recursive=true&limit=1000", try nested.toKey().treeUrl(&buffer));
    }

    test "HF directory handles are scoped to the requested subtree" {
        const allocator = std.testing.allocator;
        const inner = std.testing.io;
        var client: std.http.Client = .{ .allocator = allocator, .io = inner };
        defer client.deinit();
        var backend = try HF.init(allocator, inner, &client, null, .{});
        defer backend.deinit();

        // Prepopulate the single repo-wide tree so this test needs no network.
        const key = (try Repo.parse("org/model@revision")).toKey();
        const cache_key = try key.allocFormat(allocator);
        const tree = backend.trees.getOrPut(allocator, cache_key) catch |err| {
            allocator.free(cache_key);
            return err;
        };
        tree.value_ptr.* = .empty;
        for ([_]API.Tree{
            .{ .oid = "a", .path = "root.json", .type = "file", .size = 10 },
            .{ .oid = "b", .path = "subdir/nested/model.safetensors", .type = "file", .size = 42 },
            .{ .oid = "c", .path = "subdir/config.json", .type = "file", .size = 20 },
            .{ .oid = "d", .path = "empty", .type = "directory", .size = 0 },
        }) |item| try insertTreeNode(allocator, tree.value_ptr, item);

        const VFS = @import("vfs.zig");
        var vfs = try VFS.init(allocator, inner);
        defer vfs.deinit();
        try vfs.register("hf", backend.io());
        const vfs_io = vfs.io();

        const subdir = try std.Io.Dir.cwd().openDir(vfs_io, "hf://org/model@revision/subdir/", .{ .iterate = true });
        defer subdir.close(vfs_io);
        var path_buffer: [256]u8 = undefined;
        const path_len = try subdir.realPath(vfs_io, &path_buffer);
        try std.testing.expectEqualStrings("hf://org/model@revision/subdir/", path_buffer[0..path_len]);

        var it = subdir.iterate();
        try std.testing.expectEqualStrings("nested", (try it.next(vfs_io)).?.name);
        try std.testing.expectEqualStrings("config.json", (try it.next(vfs_io)).?.name);
        try std.testing.expectEqual(null, try it.next(vfs_io));
        try std.testing.expectError(error.FileNotFound, subdir.openFile(vfs_io, "root.json", .{}));
        try std.testing.expectError(error.NotDir, subdir.openDir(vfs_io, "config.json", .{}));
        try std.testing.expectError(error.FileNotFound, subdir.openDir(vfs_io, "missing", .{}));

        const nested = try subdir.openDir(vfs_io, "nested", .{ .iterate = true });
        defer nested.close(vfs_io);
        var nested_it = nested.iterate();
        try std.testing.expectEqualStrings("model.safetensors", (try nested_it.next(vfs_io)).?.name);
        try std.testing.expectEqual(null, try nested_it.next(vfs_io));
        const file = try nested.openFile(vfs_io, "model.safetensors", .{});
        defer file.close(vfs_io);
        try std.testing.expectEqual(@as(u64, 42), try file.length(vfs_io));

        const root = try nested.openDir(vfs_io, "hf://org/model@revision", .{ .iterate = true });
        defer root.close(vfs_io);
        var root_it = root.iterate();
        try std.testing.expectEqualStrings("root.json", (try root_it.next(vfs_io)).?.name);
        try std.testing.expectEqualStrings("subdir", (try root_it.next(vfs_io)).?.name);
        try std.testing.expectEqualStrings("empty", (try root_it.next(vfs_io)).?.name);
        try std.testing.expectEqual(null, try root_it.next(vfs_io));

        const empty = try root.openDir(vfs_io, "empty", .{ .iterate = true });
        defer empty.close(vfs_io);
        var empty_it = empty.iterate();
        try std.testing.expectEqual(null, try empty_it.next(vfs_io));
        try std.testing.expectEqual(@as(usize, 1), backend.trees.count());
    }

    fn findDirChildren(tree_items: []const TreeNode, dir_path: []const u8) ?[]const TreeNode {
        if (dir_path.len == 0) {
            return tree_items;
        }

        var parts = std.mem.tokenizeScalar(u8, dir_path, '/');
        var current = tree_items;

        while (parts.next()) |part| {
            var found: ?*const TreeNode = null;
            for (current) |*node| {
                if (std.mem.eql(u8, node.name, part)) {
                    found = node;
                    break;
                }
            }

            if (found) |node| {
                if (node.children) |children| {
                    current = children.items;
                } else {
                    return null;
                }
            } else {
                return null;
            }
        }

        return current;
    }

    fn findNode(tree_items: []const TreeNode, path: []const u8) ?*const TreeNode {
        if (path.len == 0) return null;

        var parts = std.mem.tokenizeScalar(u8, path, '/');
        var current = tree_items;

        while (parts.next()) |part| {
            const is_last = parts.peek() == null;

            var found: ?*const TreeNode = null;
            for (current) |*node| {
                if (std.mem.eql(u8, node.name, part)) {
                    found = node;
                    break;
                }
            }

            if (found) |node| {
                if (is_last) return node;
                if (node.children) |children| {
                    current = children.items;
                } else {
                    return null;
                }
            } else {
                return null;
            }
        }

        return null;
    }

    fn getSizeFromTree(tree: std.ArrayList(TreeNode), path: []const u8) ?u64 {
        if (path.len == 0) {
            var total: u64 = 0;
            for (tree.items) |*node| {
                if (node.kind == .file) total += node.size;
            }
            return total;
        }

        const node = findNode(tree.items, path) orelse return null;
        return node.size;
    }

    fn insertTreeNode(allocator: std.mem.Allocator, root: *std.ArrayList(TreeNode), item: API.Tree) !void {
        var parts = std.mem.tokenizeScalar(u8, item.path, '/');
        var current_list = root;

        var parents: std.ArrayList(*TreeNode) = .empty;
        defer parents.deinit(allocator);

        while (true) {
            const part = parts.next() orelse break;
            const is_last = parts.peek() == null;

            var found: ?*TreeNode = null;
            for (current_list.items) |*node| {
                if (std.mem.eql(u8, node.name, part)) {
                    found = node;
                    break;
                }
            }

            if (found) |f| {
                if (!is_last) {
                    try parents.append(allocator, f);
                    if (f.children == null) {
                        f.children = .empty;
                    }
                    current_list = &f.children.?;
                } else if (std.mem.eql(u8, item.type, "file")) {
                    f.size = item.size;
                }
            } else {
                const is_file = is_last and std.mem.eql(u8, item.type, "file");
                const new_node: TreeNode = .{
                    .name = try allocator.dupe(u8, part),
                    .kind = if (is_file) .file else .directory,
                    .size = if (is_last) item.size else 0,
                    .children = if (is_file) null else .empty,
                };
                try current_list.append(allocator, new_node);

                if (!is_last) {
                    const new_node_ptr = &current_list.items[current_list.items.len - 1];
                    try parents.append(allocator, new_node_ptr);
                    current_list = &new_node_ptr.children.?;
                }
            }
        }

        for (parents.items) |parent| {
            parent.size += item.size;
        }
    }

    fn operate(userdata: ?*anyopaque, operation: std.Io.Operation) std.Io.Cancelable!std.Io.Operation.Result {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        switch (operation) {
            .file_read_streaming => |o| {
                const handle = self.getFileHandle(o.file);
                const total = self.performRead(handle, o.data, handle.pos) catch |err| {
                    log.err("Failed to perform read for file {s} at pos {d}: {any}", .{ handle.uri, handle.pos, err });
                    return .{ .file_read_streaming = error.EndOfStream };
                };

                if (total == 0) {
                    return .{ .file_read_streaming = error.EndOfStream };
                }

                handle.pos += @intCast(total);
                return .{ .file_read_streaming = total };
            },
            .file_write_streaming, .device_io_control, .net_receive, .net_read, .net_send, .net_write => {
                return self.base.inner.vtable.operate(self.base.inner.userdata, operation);
            },
        }
    }

    fn dirOpenDir(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.OpenOptions) std.Io.Dir.OpenError!std.Io.Dir {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));

        var path_buffer: [8 * 1024]u8 = undefined;
        const full_path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.Dir.OpenError.SystemResources;

        const repo = Repo.parse(full_path) catch return std.Io.Dir.OpenError.BadPathName;
        const tree = self.getOrFetchTree(repo) catch return std.Io.Dir.OpenError.Unexpected;
        const size = getSizeFromTree(tree, repo.path) orelse return std.Io.Dir.OpenError.FileNotFound;
        const children = findDirChildren(tree.items, repo.path) orelse return std.Io.Dir.OpenError.NotDir;

        const idx, const handle = self.openHandle() catch return std.Io.Dir.OpenError.Unexpected;
        handle.* = Handle.init(self.allocator, .directory, full_path, size) catch return std.Io.Dir.OpenError.Unexpected;
        handle.children = children;

        return .{ .handle = @intCast(idx) };
    }

    fn dirStat(userdata: ?*anyopaque, dir: std.Io.Dir) std.Io.Dir.StatError!std.Io.Dir.Stat {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getDirHandle(dir);

        return .{
            .inode = @intCast(dir.handle),
            .nlink = 0,
            .size = handle.size,
            .permissions = .fromMode(0o444),
            .kind = .directory,
            .atime = null,
            .mtime = std.Io.Timestamp.zero,
            .ctime = std.Io.Timestamp.zero,
            .block_size = 1,
        };
    }

    fn dirStatFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.StatFileOptions) std.Io.Dir.StatFileError!std.Io.File.Stat {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));

        var path_buffer: [8 * 1024]u8 = undefined;
        const full_path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.Dir.StatFileError.SystemResources;

        const repo = Repo.parse(full_path) catch return std.Io.Dir.StatFileError.Unexpected;
        const tree = self.getOrFetchTree(repo) catch return std.Io.Dir.StatFileError.Unexpected;
        const node = findNode(tree.items, repo.path) orelse return std.Io.Dir.StatFileError.IsDir;

        if (node.kind == .directory) return std.Io.Dir.StatFileError.IsDir;
        const size = getSizeFromTree(tree, repo.path) orelse return std.Io.Dir.StatFileError.FileNotFound;

        return .{
            .inode = @intCast(0),
            .nlink = 0,
            .size = size,
            .permissions = .fromMode(0o444),
            .kind = .file,
            .atime = null,
            .mtime = std.Io.Timestamp.zero,
            .ctime = std.Io.Timestamp.zero,
            .block_size = 1,
        };
    }

    fn dirAccess(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.AccessOptions) std.Io.Dir.AccessError!void {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));

        var path_buffer: [8 * 1024]u8 = undefined;
        const full_path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.Dir.AccessError.SystemResources;

        const repo = Repo.parse(full_path) catch return std.Io.Dir.AccessError.FileNotFound;
        const tree = self.getOrFetchTree(repo) catch return std.Io.Dir.AccessError.Unexpected;

        if (repo.path.len == 0) return;

        const node = findNode(tree.items, repo.path);
        if (node == null) return std.Io.Dir.AccessError.FileNotFound;
    }

    fn dirOpenFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));

        var path_buffer: [8 * 1024]u8 = undefined;
        const full_path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.File.OpenError.SystemResources;

        const repo = Repo.parse(full_path) catch return std.Io.File.OpenError.BadPathName;
        const tree = self.getOrFetchTree(repo) catch return std.Io.File.OpenError.Unexpected;
        const size = getSizeFromTree(tree, repo.path) orelse return std.Io.File.OpenError.FileNotFound;

        const idx, const handle = self.openHandle() catch return std.Io.File.OpenError.Unexpected;
        handle.* = Handle.init(self.allocator, .file, full_path, size) catch return std.Io.File.OpenError.Unexpected;

        return .{ .handle = @intCast(idx), .flags = .{ .nonblocking = false } };
    }

    fn dirClose(userdata: ?*anyopaque, dirs: []const std.Io.Dir) void {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        for (dirs) |d| {
            self.closeHandle(@intCast(d.handle)) catch {};
        }
    }

    fn dirRead(userdata: ?*anyopaque, reader: *std.Io.Dir.Reader, entries: []std.Io.Dir.Entry) std.Io.Dir.Reader.Error!usize {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));

        if (reader.state == .finished) return 0;

        if (reader.state == .reset) {
            _ = self.dir_read_states.remove(reader);

            const handle = self.getDirHandle(reader.dir);
            const children = handle.children;

            self.dir_read_states.put(self.allocator, reader, .{
                .children = children,
                .index = 0,
            }) catch return std.Io.Dir.Reader.Error.Unexpected;

            reader.state = if (children.len > 0) .reading else .finished;
            if (children.len == 0) return 0;
        }

        const state = self.dir_read_states.getPtr(reader) orelse return std.Io.Dir.Reader.Error.Unexpected;

        var count: usize = 0;
        while (count < entries.len and state.index < state.children.len) {
            const node = &state.children[state.index];
            entries[count] = .{
                .name = node.name,
                .kind = node.kind,
                .inode = state.index,
            };
            count += 1;
            state.index += 1;
        }

        if (state.index >= state.children.len) {
            reader.state = .finished;
            _ = self.dir_read_states.remove(reader);
        }

        return count;
    }

    fn dirRealPath(userdata: ?*anyopaque, dir: std.Io.Dir, out_buffer: []u8) std.Io.Dir.RealPathError!usize {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getDirHandle(dir);
        const path = std.fmt.bufPrint(out_buffer, "{s}", .{handle.uri}) catch return std.Io.Dir.RealPathError.SystemResources;
        return path.len;
    }

    fn dirRealPathFile(userdata: ?*anyopaque, dir: std.Io.Dir, path_name: []const u8, out_buffer: []u8) std.Io.Dir.RealPathFileError!usize {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const real_path = self.resolvePath(dir, path_name, out_buffer) catch return std.Io.Dir.RealPathFileError.NameTooLong;
        return real_path.len;
    }

    fn fileStat(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.StatError!std.Io.File.Stat {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);

        return .{
            .inode = @intCast(file.handle),
            .nlink = 0,
            .size = handle.size,
            .permissions = .fromMode(0o444),
            .kind = .file,
            .atime = null,
            .mtime = std.Io.Timestamp.zero,
            .ctime = std.Io.Timestamp.zero,
            .block_size = 1,
        };
    }

    fn fileLength(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.LengthError!u64 {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        return self.getFileHandle(file).size;
    }

    fn fileClose(userdata: ?*anyopaque, files: []const std.Io.File) void {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        for (files) |file| {
            self.closeHandle(@intCast(file.handle)) catch unreachable;
        }
    }

    fn fileReadPositional(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);
        return self.performRead(handle, data, offset) catch |err| {
            log.err("Failed to perform read for file {s} at pos {d}: {any}", .{ handle.uri, offset, err });
            return std.Io.File.ReadPositionalError.Unexpected;
        };
    }

    fn fileSeekBy(userdata: ?*anyopaque, file: std.Io.File, relative_offset: i64) std.Io.File.SeekError!void {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);

        handle.pos = if (relative_offset >= 0)
            handle.pos + @as(u64, @intCast(relative_offset))
        else
            handle.pos - @as(u64, @intCast(-relative_offset));
    }

    fn fileSeekTo(userdata: ?*anyopaque, file: std.Io.File, absolute_offset: u64) std.Io.File.SeekError!void {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);
        handle.pos = absolute_offset;
    }

    fn fileRealPath(userdata: ?*anyopaque, file: std.Io.File, out_buffer: []u8) std.Io.File.RealPathError!usize {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);
        const path = std.fmt.bufPrint(out_buffer, "{s}", .{handle.uri}) catch return std.Io.File.RealPathError.SystemResources;
        return path.len;
    }

    fn performRead(self: *HF, handle: *Handle, data: []const []u8, offset: u64) !usize {
        if (offset >= handle.size) return 0;

        var read_size: usize = 0;
        for (data) |buf| read_size += buf.len;
        read_size = @intCast(@min(handle.size - offset, read_size));
        if (read_size == 0) return 0;

        const job_count = std.math.divCeil(usize, read_size, self.read_pool.chunk_size) catch unreachable;

        const jobs = try self.allocator.alloc(ParallelRead.Job, job_count);
        defer self.allocator.free(jobs);
        const pending: u32 = @intCast(job_count);

        const repo: Repo = try .parse(handle.uri);
        var url_buffer: [8 * 1024]u8 = undefined;
        const url = try std.fmt.bufPrint(&url_buffer, API.LFS_FILE_URL_TEMPLATE, repo);
        const uri: std.Uri = try .parse(url);

        var batch: ParallelRead.Batch = .{
            .state = .{ .pending = .init(pending) },
            .uri = uri,
            .url = url,
            .authorization = self.authorization,
        };

        for (jobs, 0..) |*job, i| {
            const chunk_offset = i * self.read_pool.chunk_size;
            job.* = .{
                .data = data,
                .file_offset = offset + @as(u64, @intCast(chunk_offset)),
                .chunk_offset = chunk_offset,
                .chunk_len = @min(self.read_pool.chunk_size, read_size - chunk_offset),
                .batch = &batch,
            };
        }

        try self.read_pool.job_queue.putAll(self.base.inner, jobs);
        batch.state.waitUncancelable(self.base.inner);
        if (batch.state.anyError()) |err| return err;

        return read_size;
    }
};

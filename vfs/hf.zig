const std = @import("std");

const stdx = @import("stdx");

const range_read = @import("range_read.zig");
const request = @import("request.zig");
const Backend = @import("base.zig").Backend;
const VFSBase = @import("base.zig").VFSBase;

const log = std.log.scoped(.@"zml/vfs/hf");

/// The size of every buffer that holds a download URL: one of the
/// `HeadChain`'s, which bounds the URLs it resolves.
const max_url_len = 8 * 1024;
comptime {
    const chain_url = @typeInfo(@FieldType(request.HeadChain, "urls")).array.child;
    std.debug.assert(max_url_len == @sizeOf(chain_url));
}

pub const API = struct {
    const HUB_URL = "https://huggingface.co";
    const TREE_URL_TEMPLATE = "{[hub]s}/api/models/{[repo]s}/{[model]s}/tree/{[rev]s}/?expand=false&recursive=true&limit=1000";
    const LFS_FILE_URL_TEMPLATE = "{[hub]s}/{[repo]s}/{[model]s}/resolve/{[rev]s}/{[path]s}";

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

fn deinitTree(allocator: std.mem.Allocator, tree: *std.ArrayList(TreeNode)) void {
    for (tree.items) |*node| node.deinit(allocator);
    tree.deinit(allocator);
}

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

    fn treeUrl(self: RepoKey, hub_url: []const u8, buffer: []u8) ![]u8 {
        return std.fmt.bufPrint(buffer, API.TREE_URL_TEMPLATE, .{
            .hub = hub_url,
            .repo = self.repo,
            .model = self.model,
            .rev = self.rev,
        });
    }
};

pub const HF = struct {
    pub const Options = struct {
        /// Sent as a bearer token to the Hub itself, never to its CDN.
        token: ?[]const u8 = null,
        retry: request.Retry = .{},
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
        download_url: ?[]const u8,
        pos: u64,
        size: u64,

        pub fn init(allocator: std.mem.Allocator, opts: struct {
            handle_type: Type,
            uri: []const u8,
            download_url: ?[]const u8 = null,
            size: u64 = 0,
        }) !Handle {
            const owned_uri = try allocator.dupe(u8, opts.uri);
            errdefer allocator.free(owned_uri);
            const owned_download_url = if (opts.download_url) |url| try allocator.dupe(u8, url) else null;
            errdefer if (owned_download_url) |url| allocator.free(url);
            return .{
                .type = opts.handle_type,
                .uri = owned_uri,
                .download_url = owned_download_url,
                .pos = 0,
                .size = opts.size,
            };
        }

        pub fn deinit(self: *Handle, allocator: std.mem.Allocator) void {
            allocator.free(self.uri);
            if (self.download_url) |url| allocator.free(url);
        }
    };

    allocator: std.mem.Allocator,
    /// Guards the handle table, `dir_read_states`, and the handles' download URLs.
    mutex: std.Io.Mutex = .init,
    hub_url: []const u8 = API.HUB_URL,
    authorization: std.http.Client.Request.Headers.Value,
    governor: request.Governor,
    handles: stdx.SegmentedList(Handle, 0) = .{},
    closed_handles: std.ArrayList(u32) = .empty,
    base: VFSBase,
    /// Guards `trees`. A tree fetch is a governed request that may wait out
    /// a hold or retry for minutes, so it runs under this lock, not under
    /// `mutex`, which every read takes.
    trees_mutex: std.Io.Mutex = .init,
    trees: std.StringHashMapUnmanaged(std.ArrayList(TreeNode)) = .{},
    dir_read_states: std.AutoHashMapUnmanaged(*std.Io.Dir.Reader, ReadState) = .{},

    pub fn init(allocator: std.mem.Allocator, inner: std.Io, http_client: *std.http.Client, options: Options) !HF {
        var self: HF = .{
            .allocator = allocator,
            .base = .init(inner),
            .authorization = if (options.token) |token| blk: {
                break :blk .{
                    .override = try std.fmt.allocPrint(allocator, "Bearer {s}", .{std.mem.trim(u8, token, " \t\n\r")}),
                };
            } else blk: {
                break :blk .default;
            },
            .governor = .init(inner, http_client, .{ .name = "hf", .rate_limits_with_503 = false, .retry = options.retry }),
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

        return init(allocator, inner, http_client, .{ .token = hf_token });
    }

    pub fn deinit(self: *HF) void {
        self.governor.logTotals();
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
            deinitTree(self.allocator, entry.value_ptr);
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

    pub fn backend(self: *HF) Backend {
        return .{
            .io = self.io(),
            .read_hints = .{
                .read_chunk_size = 32 * 1024 * 1024,
                .high_latency = true,
            },
        };
    }

    fn openHandle(self: *HF) !struct { u32, *Handle } {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

        if (self.closed_handles.pop()) |idx| {
            return .{ idx, self.handles.at(idx) };
        }
        try self.closed_handles.ensureTotalCapacity(self.allocator, self.handles.len + 1);
        const len: u32 = @intCast(self.handles.len);
        return .{ len, try self.handles.addOne(self.allocator) };
    }

    fn closeHandle(self: *HF, idx: u32) void {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

        self.handles.at(idx).deinit(self.allocator);
        self.closed_handles.appendAssumeCapacity(idx);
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

    /// The repository's listing, fetched once. The lock is held across the
    /// fetch, so every open, stat or listing of this backend waits for it,
    /// cached or not. The map is read and written under `trees_mutex`, since
    /// an insert may move its entries; the nodes themselves never move once
    /// fetched, so the returned slice stays valid without the lock.
    fn getOrFetchTree(self: *HF, repo: Repo) ![]const TreeNode {
        const key = repo.toKey();

        var cache_key_buffer: [512]u8 = undefined;
        const cache_key_lookup = try key.format(&cache_key_buffer);

        try self.trees_mutex.lock(self.base.inner);
        defer self.trees_mutex.unlock(self.base.inner);

        if (self.trees.get(cache_key_lookup)) |tree| return tree.items;

        // Room first: once fetched, the listing cannot fail to be kept.
        try self.trees.ensureUnusedCapacity(self.allocator, 1);
        const cache_key = try key.allocFormat(self.allocator);
        errdefer self.allocator.free(cache_key);
        var tree = try self.fetchTreeFromAPI(key);
        errdefer deinitTree(self.allocator, &tree);
        self.trees.putAssumeCapacityNoClobber(cache_key, tree);
        return tree.items;
    }

    /// The repository listing, paginated via `Link: rel="next"` through the
    /// governed loop like every other request. It runs under `trees_mutex`
    /// from `getOrFetchTree`, never under `mutex`, so reads of open files go
    /// on while it waits.
    fn fetchTreeFromAPI(self: *HF, key: RepoKey) !std.ArrayList(TreeNode) {
        var url_buffer: [max_url_len]u8 = undefined;
        const first_url = try key.treeUrl(self.hub_url, &url_buffer);

        var next_url: ?[]u8 = try self.allocator.dupe(u8, first_url);
        defer if (next_url) |url| self.allocator.free(url);

        var tree_root: std.ArrayList(TreeNode) = .empty;
        errdefer deinitTree(self.allocator, &tree_root);

        while (next_url) |page_url| {
            next_url = null;
            defer self.allocator.free(page_url);

            next_url = try self.fetchTreePage(page_url, &tree_root);
        }
        return tree_root;
    }

    /// Fetches one page of a repository listing, walking redirects by hand so
    /// the Hub bearer token is never forwarded to another host. Appends the
    /// page's entries to `tree_root` and returns the resolved `Link: rel="next"`
    /// URL, if any.
    fn fetchTreePage(self: *HF, start_url: []const u8, tree_root: *std.ArrayList(TreeNode)) !?[]u8 {
        var urls: [3][max_url_len]u8 = undefined;
        var url = start_url;
        // `start_url` is in none of `urls`.
        var current: usize = urls.len - 1;
        var hops: usize = 0;

        while (true) {
            const uri: std.Uri = try .parse(url);
            log.debug("Fetching from HF: {s}", .{url});
            const scratch = (current + 1) % urls.len;
            var hop: TreePageHop = .{
                .hf = self,
                .url = url,
                .uri = uri,
                .location = &urls[scratch],
                .tree_root = tree_root,
            };
            const location_len = switch (try request.perform(
                TreePageHop.Result,
                &self.governor,
                .{ .target = url, .key = request.authorityOf(uri) },
                &hop,
                TreePageHop.attempt,
            )) {
                .page => |next_page| return next_page,
                .redirect => |len| len,
            };

            if (hops == request.max_redirects) return error.TooManyHttpRedirects;
            hops += 1;
            const output = (current + 2) % urls.len;
            var aux: []u8 = &urls[scratch];
            const resolved = uri.resolveInPlace(location_len, &aux) catch |err| switch (err) {
                error.NoSpaceLeft => return error.HttpRedirectLocationOversize,
                else => return error.HttpRedirectLocationInvalid,
            };
            url = std.fmt.bufPrint(&urls[output], "{f}", .{resolved}) catch return error.HttpRedirectLocationOversize;
            current = output;
        }
    }

    const TreePageHop = struct {
        hf: *HF,
        url: []const u8,
        uri: std.Uri,
        /// Where a redirect's `Location` is copied.
        location: []u8,
        tree_root: *std.ArrayList(TreeNode),

        const Result = union(enum) {
            page: ?[]u8,
            redirect: usize,
        };

        fn attempt(self: *TreePageHop, current: request.Attempt) anyerror!request.Outcome(Result) {
            return request.exchange(Result, current, self.uri, .{
                .authorization = self.hf.hubAuthorization(self.url),
                .open = true,
                .redirects = .surface,
            }, self, TreePageHop.consume);
        }

        fn consume(self: *TreePageHop, res: *std.http.Client.Response) anyerror!Result {
            if (res.head.status.class() == .redirect) {
                const location = res.head.location orelse return error.HttpRedirectLocationMissing;
                if (location.len > self.location.len) return error.HttpRedirectLocationOversize;
                @memcpy(self.location[0..location.len], location);
                return .{ .redirect = location.len };
            }

            const allocator = self.hf.allocator;
            // The response header storage may be reused when reading the body.
            var next_page: ?[]u8 = null;
            errdefer if (next_page) |url| allocator.free(url);

            var headers = res.head.iterateHeaders();
            while (headers.next()) |header| {
                if (!std.ascii.eqlIgnoreCase(header.name, "link")) continue;
                if (nextPageUrl(header.value)) |next| {
                    next_page = try resolveLinkUrl(allocator, self.uri, next);
                    break;
                }
            }

            var transfer_buffer: [4096]u8 = undefined;
            const body = try res.reader(&transfer_buffer).allocRemaining(allocator, .limited(8 * 1024 * 1024));
            defer allocator.free(body);

            const parsed = try std.json.parseFromSlice(
                []API.Tree,
                allocator,
                body,
                .{ .ignore_unknown_fields = true },
            );
            defer parsed.deinit();

            for (parsed.value) |item| {
                try insertTreeNode(allocator, self.tree_root, item);
            }
            return .{ .page = next_page };
        }
    };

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

    fn resolveLinkUrl(allocator: std.mem.Allocator, base: std.Uri, target: []const u8) ![]u8 {
        var scratch: [max_url_len]u8 = undefined;
        if (target.len > scratch.len) return error.HttpRedirectLocationOversize;
        @memcpy(scratch[0..target.len], target);
        var aux: []u8 = &scratch;
        const resolved = base.resolveInPlace(target.len, &aux) catch |err| switch (err) {
            error.NoSpaceLeft => return error.HttpRedirectLocationOversize,
            else => return error.HttpRedirectLocationInvalid,
        };
        return std.fmt.allocPrint(allocator, "{f}", .{resolved});
    }

    /// The URL the file's bytes are read from, copied into `out_buffer`:
    /// where the Hub's redirect chain ends, a signed CDN URL for an LFS file.
    fn resolveDownloadUrl(self: *HF, repo: Repo, out_buffer: []u8) ![]const u8 {
        var url_buffer: [max_url_len]u8 = undefined;
        const url = try std.fmt.bufPrint(&url_buffer, API.LFS_FILE_URL_TEMPLATE, .{
            .hub = self.hub_url,
            .repo = repo.repo,
            .model = repo.model,
            .rev = repo.rev,
            .path = repo.path,
        });
        // Logs name the file: past the first hop the URL is a signed one,
        // which is a credential.
        var target_buffer: [1024]u8 = undefined;
        const target = std.fmt.bufPrint(&target_buffer, "{s}/{s}@{s}/{s}", .{ repo.repo, repo.model, repo.rev, repo.path }) catch repo.path;
        var chain: request.HeadChain = .{};
        const end = try chain.resolve(&self.governor, .{ .target = target, .start_url = url, .max_hops = request.max_redirects }, self, hubAuthorization);
        return std.fmt.bufPrint(out_buffer, "{s}", .{end.url});
    }

    /// Credentials only travel to the Hub itself, never to its CDN.
    fn hubAuthorization(self: *HF, url: []const u8) std.http.Client.Request.Headers.Value {
        return if (url.len > self.hub_url.len and std.mem.startsWith(u8, url, self.hub_url) and url[self.hub_url.len] == '/')
            self.authorization
        else
            .omit;
    }

    fn findDirChildren(tree_items: []const TreeNode, dir_path: []const u8) ?[]const TreeNode {
        if (dir_path.len == 0) return tree_items;
        const node = findNode(tree_items, dir_path) orelse return null;
        const children = node.children orelse return null;
        return children.items;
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

    fn getSizeFromTree(tree: []const TreeNode, path: []const u8) ?u64 {
        if (path.len == 0) {
            var total: u64 = 0;
            for (tree) |*node| {
                if (node.kind == .file) total += node.size;
            }
            return total;
        }

        const node = findNode(tree, path) orelse return null;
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
                const name = try allocator.dupe(u8, part);
                errdefer allocator.free(name);
                const new_node: TreeNode = .{
                    .name = name,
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
                var requested: usize = 0;
                for (o.data) |buf| requested += buf.len;
                if (requested == 0) return .{ .file_read_streaming = 0 };

                const handle = self.getFileHandle(o.file);
                const total = self.performRead(handle, o.data, handle.pos) catch |err| switch (self.governor.readFailure(handle.uri, handle.pos, err)) {
                    error.Canceled => return error.Canceled,
                    error.Unexpected => return .{ .file_read_streaming = error.InputOutput },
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
        const tree = self.getOrFetchTree(repo) catch |err| return self.governor.openFailure(full_path, err);
        const size = getSizeFromTree(tree, repo.path) orelse return std.Io.Dir.OpenError.FileNotFound;
        if (findDirChildren(tree, repo.path) == null) return std.Io.Dir.OpenError.NotDir;

        var new_handle = Handle.init(self.allocator, .{
            .handle_type = .directory,
            .uri = full_path,
            .size = size,
        }) catch return std.Io.Dir.OpenError.Unexpected;
        errdefer new_handle.deinit(self.allocator);
        const idx, const handle = self.openHandle() catch return std.Io.Dir.OpenError.Unexpected;
        handle.* = new_handle;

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
        const tree = self.getOrFetchTree(repo) catch |err| return self.governor.openFailure(full_path, err);
        // The repository itself is a directory.
        if (repo.path.len == 0) return std.Io.Dir.StatFileError.IsDir;
        const node = findNode(tree, repo.path) orelse return std.Io.Dir.StatFileError.FileNotFound;
        if (node.kind == .directory) return std.Io.Dir.StatFileError.IsDir;

        return .{
            .inode = @intCast(0),
            .nlink = 0,
            .size = node.size,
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
        const tree = self.getOrFetchTree(repo) catch |err| return self.governor.openFailure(full_path, err);

        if (repo.path.len == 0) return;

        const node = findNode(tree, repo.path);
        if (node == null) return std.Io.Dir.AccessError.FileNotFound;
    }

    fn dirOpenFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));

        var path_buffer: [8 * 1024]u8 = undefined;
        const full_path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.File.OpenError.SystemResources;

        const repo = Repo.parse(full_path) catch return std.Io.File.OpenError.BadPathName;
        const tree = self.getOrFetchTree(repo) catch |err| return self.governor.openFailure(full_path, err);
        // A directory, the repository itself included, has no download URL.
        if (repo.path.len == 0) return std.Io.File.OpenError.IsDir;
        const node = findNode(tree, repo.path) orelse return std.Io.File.OpenError.FileNotFound;
        if (node.kind == .directory) return std.Io.File.OpenError.IsDir;

        var download_url_buffer: [max_url_len]u8 = undefined;
        // Logged by the file's path: its signed URL would be a credential.
        const download_url = self.resolveDownloadUrl(repo, &download_url_buffer) catch |err| return self.governor.openFailure(full_path, err);
        var new_handle = Handle.init(self.allocator, .{
            .handle_type = .file,
            .uri = full_path,
            .download_url = download_url,
            .size = node.size,
        }) catch return std.Io.File.OpenError.Unexpected;
        errdefer new_handle.deinit(self.allocator);
        const idx, const handle = self.openHandle() catch return std.Io.File.OpenError.Unexpected;
        handle.* = new_handle;

        return .{ .handle = @intCast(idx), .flags = .{ .nonblocking = false } };
    }

    fn dirClose(userdata: ?*anyopaque, dirs: []const std.Io.Dir) void {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        for (dirs) |d| {
            self.closeHandle(@intCast(d.handle));
        }
    }

    fn dirRead(userdata: ?*anyopaque, reader: *std.Io.Dir.Reader, entries: []std.Io.Dir.Entry) std.Io.Dir.Reader.Error!usize {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));

        if (reader.state == .finished) return 0;

        if (reader.state == .reset) {
            {
                self.mutex.lockUncancelable(self.base.inner);
                defer self.mutex.unlock(self.base.inner);

                _ = self.dir_read_states.remove(reader);
            }

            const handle = self.getDirHandle(reader.dir);
            const repo = Repo.parse(handle.uri) catch return std.Io.Dir.Reader.Error.Unexpected;
            const tree = self.getOrFetchTree(repo) catch |err| switch (err) {
                error.Canceled => return error.Canceled,
                else => return std.Io.Dir.Reader.Error.Unexpected,
            };
            const children = findDirChildren(tree, repo.path) orelse return std.Io.Dir.Reader.Error.Unexpected;

            if (children.len == 0) {
                reader.state = .finished;
                return 0;
            }

            {
                self.mutex.lockUncancelable(self.base.inner);
                defer self.mutex.unlock(self.base.inner);

                self.dir_read_states.put(self.allocator, reader, .{
                    .children = children,
                    .index = 0,
                }) catch return std.Io.Dir.Reader.Error.Unexpected;
            }

            reader.state = .reading;
        }

        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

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
            self.closeHandle(@intCast(file.handle));
        }
    }

    fn fileReadPositional(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);
        return self.performRead(handle, data, offset) catch |err| self.governor.readFailure(handle.uri, offset, err);
    }

    fn fileSeekBy(userdata: ?*anyopaque, file: std.Io.File, relative_offset: i64) std.Io.File.SeekError!void {
        const self: *HF = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);

        // Saturates at both ends; `@abs` takes `minInt(i64)` too.
        handle.pos = if (relative_offset >= 0)
            handle.pos +| @abs(relative_offset)
        else
            handle.pos -| @abs(relative_offset);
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

        // Another read of the file may replace the handle's URL
        // (`DataRequest.reresolve`): each read sends its own copy.
        var url_buffer: [max_url_len]u8 = undefined;
        const url = url: {
            self.mutex.lockUncancelable(self.base.inner);
            defer self.mutex.unlock(self.base.inner);
            // `dirOpenFile` gives every file handle one; a directory has none.
            const current = handle.download_url orelse std.debug.panic(
                "HF.performRead: file handle {s} has no download URL",
                .{handle.uri},
            );
            @memcpy(url_buffer[0..current.len], current);
            break :url url_buffer[0..current.len];
        };
        var download: DataRequest = .{ .hf = self, .handle = handle, .uri = try .parse(url), .url = url };
        defer if (download.re_resolved) |owned| self.allocator.free(owned);
        return range_read.performRangeRead(&self.governor, .{
            .request = .{
                // The file, not its signed URL: that is a credential, and
                // a re-resolve replaces it.
                .target = handle.uri,
                .key = request.authorityOf(download.uri),
                // A signed CDN URL can expire while the backend is held;
                // the CDN then answers 401 or 403, which is not retryable in
                // general but is here, once, after re-resolving it.
                .retry_statuses = &.{ .unauthorized, .forbidden },
            },
            .redirects = .forbid,
            .data = data,
            .offset = offset,
            .file_size = handle.size,
        }, &download, DataRequest.prepare);
    }

    const DataRequest = struct {
        hf: *HF,
        handle: *Handle,
        /// Parsed from `url`, whose bytes it slices.
        uri: std.Uri,
        /// The read's own copy of the URL it sends.
        url: []const u8,
        /// The URL `reresolve` gave this read, owned by the read; at most
        /// one per read.
        re_resolved: ?[]const u8 = null,

        fn prepare(self: *DataRequest, attempt: request.Attempt, _: std.http.Header) anyerror!range_read.PreparedRequest {
            if (attempt.previous_status) |status| switch (status) {
                .unauthorized, .forbidden => {
                    if (self.re_resolved != null) return error.PermissionDenied;
                    try self.reresolve();
                },
                else => {},
            };
            return .{
                .uri = self.uri,
                .authorization = self.hf.hubAuthorization(self.url),
            };
        }

        /// Resolves the download URL again through the governed HEAD chain
        /// and stores a copy on the handle, so later reads of the same file
        /// use the fresh one too. Reads copy the handle's URL under
        /// `hf.mutex`, so none still uses the one this replaces.
        fn reresolve(self: *DataRequest) !void {
            const allocator = self.hf.allocator;
            const repo = try Repo.parse(self.handle.uri);
            var url_buffer: [max_url_len]u8 = undefined;
            const resolved = try self.hf.resolveDownloadUrl(repo, &url_buffer);
            // Everything that can fail comes before anything is handed over.
            const owned = try allocator.dupe(u8, resolved);
            errdefer allocator.free(owned);
            const uri: std.Uri = try .parse(owned);
            const for_handle = try allocator.dupe(u8, resolved);
            errdefer allocator.free(for_handle);
            {
                self.hf.mutex.lockUncancelable(self.hf.base.inner);
                defer self.hf.mutex.unlock(self.hf.base.inner);
                if (self.handle.download_url) |previous| allocator.free(previous);
                self.handle.download_url = for_handle;
            }
            self.re_resolved = owned;
            self.url = owned;
            self.uri = uri;
            log.warn("hf: re-resolved the download URL of {s}", .{self.handle.uri});
        }
    };
};

test "HF pagination selects only the next link" {
    const next = "https://huggingface.co/api/models/org/model/tree/main?cursor=page2";
    try std.testing.expectEqualStrings(next, HF.nextPageUrl("<previous>; rel=\"prev\", <" ++ next ++ ">; rel=\"next\"").?);
    try std.testing.expectEqualStrings(next, HF.nextPageUrl("<" ++ next ++ ">; rel=next").?);
    try std.testing.expect(HF.nextPageUrl("<previous>; rel=\"prev\"") == null);
    try std.testing.expect(HF.nextPageUrl("") == null);
}

test "HF metadata is fetched from and cached by repository root" {
    const root = try HF.Repo.parse("org/model@revision");
    const nested = try HF.Repo.parse("org/model@revision/subdir/child");
    try std.testing.expectEqualDeep(root.toKey(), nested.toKey());
    var buffer: [512]u8 = undefined;
    try std.testing.expectEqualStrings("org/model@revision", try nested.toKey().format(&buffer));
    try std.testing.expectEqualStrings("https://huggingface.co/api/models/org/model/tree/revision/?expand=false&recursive=true&limit=1000", try nested.toKey().treeUrl(API.HUB_URL, &buffer));
}

test "HF directory handles are scoped to the requested subtree" {
    const io_inner = std.testing.io;
    const gpa = std.testing.allocator;
    const MockServer = @import("mock_server.zig").MockServer;

    const payload: [42]u8 = @splat('x');
    var server: MockServer = try .init(io_inner, "", .{
        .objects = &.{.{ .path = "/org/model/resolve/revision/subdir/nested/model.safetensors", .bytes = &payload }},
    });
    defer server.deinit(io_inner);
    try server.start(io_inner);

    var origin_buf: [64]u8 = undefined;
    const origin = try std.fmt.bufPrint(&origin_buf, "http://127.0.0.1:{d}", .{server.port()});

    var client: std.http.Client = .{ .allocator = gpa, .io = io_inner };
    defer client.deinit();
    var hf: HF = try .init(gpa, io_inner, &client, .{});
    defer hf.deinit();
    hf.hub_url = origin;

    // Prepopulate the single repo-wide tree so directory ops need no tree fetch.
    const key = (try HF.Repo.parse("org/model@revision")).toKey();
    const cache_key = try key.allocFormat(gpa);
    const tree = hf.trees.getOrPut(gpa, cache_key) catch |err| {
        gpa.free(cache_key);
        return err;
    };
    tree.value_ptr.* = .empty;
    for ([_]API.Tree{
        .{ .oid = "a", .path = "root.json", .type = "file", .size = 10 },
        .{ .oid = "b", .path = "subdir/nested/model.safetensors", .type = "file", .size = 42 },
        .{ .oid = "c", .path = "subdir/config.json", .type = "file", .size = 20 },
        .{ .oid = "d", .path = "empty", .type = "directory", .size = 0 },
    }) |item| try HF.insertTreeNode(gpa, tree.value_ptr, item);

    const VFS = @import("vfs.zig");
    var vfs = try VFS.init(gpa, io_inner);
    defer vfs.deinit();
    try vfs.registerBackend("hf", hf.backend());
    const vfs_io = vfs.io();

    const subdir = try std.Io.Dir.cwd().openDir(vfs_io, "hf://org/model@revision/subdir/", .{ .iterate = true });
    defer subdir.close(vfs_io);
    try std.testing.expectEqual(@as(u64, 20), (try subdir.statFile(vfs_io, "config.json", .{})).size);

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
    try std.testing.expectEqual(@as(usize, 1), hf.trees.count());
    try server.stop(io_inner);
}

test "HF reports a path absent from the repository listing as FileNotFound" {
    const allocator = std.testing.allocator;
    var client: std.http.Client = .{ .allocator = allocator, .io = std.testing.io };
    defer client.deinit();
    var hf: HF = try .init(allocator, std.testing.io, &client, .{});
    defer hf.deinit();

    // The listing `getOrFetchTree` would keep, so no request is sent.
    var tree: std.ArrayList(TreeNode) = .empty;
    try HF.insertTreeNode(allocator, &tree, .{ .oid = "", .path = "config.json", .type = "file", .size = 2 });
    try HF.insertTreeNode(allocator, &tree, .{ .oid = "", .path = "nested/model.safetensors", .type = "file", .size = 8 });
    try hf.trees.put(allocator, try allocator.dupe(u8, "owner/model@main"), tree);

    const io = hf.io();
    try std.testing.expectEqual(@as(u64, 2), (try std.Io.Dir.statFile(.cwd(), io, "owner/model/config.json", .{})).size);
    try std.Io.Dir.access(.cwd(), io, "owner/model/nested/model.safetensors", .{});
    try std.testing.expectError(error.IsDir, std.Io.Dir.statFile(.cwd(), io, "owner/model/nested", .{}));
    try std.testing.expectError(error.IsDir, std.Io.Dir.statFile(.cwd(), io, "owner/model", .{}));
    // Opening a directory as a file sends no request.
    try std.testing.expectError(error.IsDir, std.Io.Dir.openFile(.cwd(), io, "owner/model/nested", .{}));
    try std.testing.expectError(error.IsDir, std.Io.Dir.openFile(.cwd(), io, "owner/model", .{}));
    // Opening a file as a directory sends no request.
    try std.testing.expectError(error.NotDir, std.Io.Dir.openDir(.cwd(), io, "owner/model/config.json", .{}));

    try std.testing.expectError(error.FileNotFound, std.Io.Dir.statFile(.cwd(), io, "owner/model/missing.json", .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.access(.cwd(), io, "owner/model/missing.json", .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.openFile(.cwd(), io, "owner/model/missing.json", .{}));
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.openDir(.cwd(), io, "owner/model/missing", .{}));
}

test "HF sends its token to the Hub only" {
    const allocator = std.testing.allocator;
    var client: std.http.Client = .{ .allocator = allocator, .io = std.testing.io };
    defer client.deinit();
    var hf: HF = try .init(allocator, std.testing.io, &client, .{ .token = "hf_token" });
    defer hf.deinit();

    try std.testing.expectEqualStrings("Bearer hf_token", hf.hubAuthorization("https://huggingface.co/owner/model/resolve/main/model.safetensors").override);
    // Not the Hub: the CDNs its resolve URLs redirect to, a look-alike
    // host, plain http.
    for ([_][]const u8{
        "https://cas-bridge.xethub.hf.co/xet-bridge-us/0123?X-Amz-Signature=abc",
        "https://cdn-lfs.huggingface.co/repos/00/11/0123",
        "https://huggingface.co.evil.com/owner/model/resolve/main/model.safetensors",
        "https://huggingface.co:8443/owner/model/resolve/main/model.safetensors",
        "http://huggingface.co/owner/model/resolve/main/model.safetensors",
    }) |url| try std.testing.expect(hf.hubAuthorization(url) == .omit);
}

/// Minimal loopback HTTP server for HF pagination, redirect, and auth-stripping tests.
fn LoopbackServer(comptime Context: type, comptime handleRequest: fn (Context, *std.http.Server.Request) anyerror!void) type {
    return struct {
        const Self = @This();

        tcp: std.Io.net.Server,
        group: std.Io.Group = .init,
        context: Context,
        first_error: stdx.FirstError(anyerror) = .{},

        fn init(io: std.Io, context: Context) !Self {
            const address: std.Io.net.IpAddress = .{ .ip4 = .loopback(0) };
            return .{
                .tcp = try address.listen(io, .{ .reuse_address = true }),
                .context = context,
            };
        }

        fn start(self: *Self, io: std.Io) !void {
            try self.group.concurrent(io, run, .{ self, io });
        }

        fn stop(self: *Self, io: std.Io) !void {
            self.group.cancel(io);
            if (self.first_error.get()) |err| return err;
        }

        fn deinit(self: *Self, io: std.Io) void {
            self.group.cancel(io);
            self.tcp.deinit(io);
        }

        fn port(self: *const Self) u16 {
            return self.tcp.socket.address.getPort();
        }

        fn run(self: *Self, io: std.Io) std.Io.Cancelable!void {
            var connections: std.Io.Group = .init;
            defer connections.cancel(io);

            while (true) {
                const stream = self.tcp.accept(io) catch |err| switch (err) {
                    error.Canceled => return error.Canceled,
                    else => {
                        _ = self.first_error.set(err);
                        return;
                    },
                };
                connections.concurrent(io, onConnection, .{ self, stream, io }) catch |err| {
                    stream.close(io);
                    _ = self.first_error.set(err);
                    return;
                };
            }
        }

        fn onConnection(self: *Self, stream: std.Io.net.Stream, io: std.Io) std.Io.Cancelable!void {
            defer stream.close(io);
            self.handleConnection(stream, io) catch |err| switch (err) {
                error.Canceled => return error.Canceled,
                else => _ = self.first_error.set(err),
            };
        }

        fn handleConnection(self: *Self, stream: std.Io.net.Stream, io: std.Io) !void {
            var read_buffer: [8 * 1024]u8 = undefined;
            var reader = stream.reader(io, &read_buffer);
            var write_buffer: [8 * 1024]u8 = undefined;
            var writer = stream.writer(io, &write_buffer);
            var server: std.http.Server = .init(&reader.interface, &writer.interface);
            var req = server.receiveHead() catch |err| {
                if (reader.err) |stream_err| if (stream_err == error.Canceled) return error.Canceled;
                return err;
            };
            try handleRequest(self.context, &req);
        }
    };
}

fn requestHeader(req: *const std.http.Server.Request, name: []const u8) ?[]const u8 {
    var it = req.iterateHeaders();
    while (it.next()) |header| {
        if (std.ascii.eqlIgnoreCase(header.name, name)) return header.value;
    }
    return null;
}

test "HF tree fetch paginates Link headers with chunked responses" {
    const State = struct {
        page1_seen: std.atomic.Value(usize) = .init(0),
        page2_seen: std.atomic.Value(usize) = .init(0),
        auth_ok: std.atomic.Value(usize) = .init(0),

        fn handle(state: *@This(), req: *std.http.Server.Request) !void {
            if (requestHeader(req, "authorization")) |auth| {
                if (std.mem.eql(u8, auth, "Bearer hf_secret")) {
                    _ = state.auth_ok.fetchAdd(1, .acq_rel);
                }
            }
            var body_buf: [256]u8 = undefined;
            if (std.mem.eql(u8, req.head.target, "/api/models/org/model/tree/main/?expand=false&recursive=true&limit=1000")) {
                _ = state.page1_seen.fetchAdd(1, .acq_rel);
                var body = try req.respondStreaming(&body_buf, .{
                    .respond_options = .{
                        .keep_alive = false,
                        .extra_headers = &.{.{
                            .name = "Link",
                            .value = "</api/models/org/model/tree/main/?cursor=page2>; rel=\"next\"",
                        }},
                    },
                });
                try body.writer.writeAll("[{\"oid\":\"1\",\"path\":\"config.json\",\"type\":\"file\",\"size\":12}]");
                try body.end();
            } else if (std.mem.eql(u8, req.head.target, "/api/models/org/model/tree/main/?cursor=page2")) {
                _ = state.page2_seen.fetchAdd(1, .acq_rel);
                var body = try req.respondStreaming(&body_buf, .{
                    .respond_options = .{ .keep_alive = false },
                });
                try body.writer.writeAll("[{\"oid\":\"2\",\"path\":\"sub/weights.bin\",\"type\":\"file\",\"size\":34}]");
                try body.end();
            } else {
                try req.respond("not found", .{ .status = .not_found, .keep_alive = false });
                return error.UnexpectedTarget;
            }
        }
    };

    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var state: State = .{};
    const Server = LoopbackServer(*State, State.handle);
    var server: Server = try .init(io, &state);
    defer server.deinit(io);
    try server.start(io);

    var origin_buf: [64]u8 = undefined;
    const origin = try std.fmt.bufPrint(&origin_buf, "http://127.0.0.1:{d}", .{server.port()});

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    var hf: HF = try .init(allocator, io, &client, .{ .token = "hf_secret" });
    defer hf.deinit();
    hf.hub_url = origin;

    const hf_io = hf.io();
    try std.testing.expectEqual(@as(u64, 12), (try std.Io.Dir.statFile(.cwd(), hf_io, "org/model/config.json", .{})).size);
    try std.testing.expectEqual(@as(u64, 34), (try std.Io.Dir.statFile(.cwd(), hf_io, "org/model/sub/weights.bin", .{})).size);

    try server.stop(io);
    try std.testing.expectEqual(@as(usize, 1), state.page1_seen.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), state.page2_seen.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), state.auth_ok.load(.acquire));
}

test "HF strips Authorization on cross-host redirects and off-Hub pagination links" {
    const HubState = struct {
        cdn_origin: []const u8,
        hop0_auth_ok: std.atomic.Value(usize) = .init(0),
        hop1_auth_ok: std.atomic.Value(usize) = .init(0),

        fn handle(state: *@This(), req: *std.http.Server.Request) !void {
            const has_secret = if (requestHeader(req, "authorization")) |auth|
                std.mem.eql(u8, auth, "Bearer hf_secret")
            else
                false;

            if (std.mem.eql(u8, req.head.target, "/api/models/org/model/tree/main/?expand=false&recursive=true&limit=1000")) {
                if (has_secret) _ = state.hop0_auth_ok.fetchAdd(1, .acq_rel);
                try req.respond("", .{
                    .status = .found,
                    .keep_alive = false,
                    .extra_headers = &.{.{ .name = "Location", .value = "/api/models/org/model/tree/redirected" }},
                });
            } else if (std.mem.eql(u8, req.head.target, "/api/models/org/model/tree/redirected")) {
                if (has_secret) _ = state.hop1_auth_ok.fetchAdd(1, .acq_rel);
                var loc_buf: [128]u8 = undefined;
                const loc = try std.fmt.bufPrint(&loc_buf, "{s}/tree-page1", .{state.cdn_origin});
                try req.respond("", .{
                    .status = .found,
                    .keep_alive = false,
                    .extra_headers = &.{.{ .name = "Location", .value = loc }},
                });
            } else {
                try req.respond("not found", .{ .status = .not_found, .keep_alive = false });
                return error.UnexpectedTarget;
            }
        }
    };

    const CdnState = struct {
        cdn_origin: []const u8 = "",
        leaked_auth: std.atomic.Value(usize) = .init(0),
        pages_served: std.atomic.Value(usize) = .init(0),

        fn handle(state: *@This(), req: *std.http.Server.Request) !void {
            if (requestHeader(req, "authorization") != null) {
                _ = state.leaked_auth.fetchAdd(1, .acq_rel);
            }
            if (std.mem.eql(u8, req.head.target, "/tree-page1")) {
                _ = state.pages_served.fetchAdd(1, .acq_rel);
                var link_buf: [160]u8 = undefined;
                const link = try std.fmt.bufPrint(&link_buf, "<{s}/tree-page2>; rel=\"next\"", .{state.cdn_origin});
                try req.respond("[{\"oid\":\"1\",\"path\":\"a.bin\",\"type\":\"file\",\"size\":5}]", .{
                    .keep_alive = false,
                    .extra_headers = &.{.{ .name = "Link", .value = link }},
                });
            } else if (std.mem.eql(u8, req.head.target, "/tree-page2")) {
                _ = state.pages_served.fetchAdd(1, .acq_rel);
                try req.respond("[{\"oid\":\"2\",\"path\":\"b.bin\",\"type\":\"file\",\"size\":7}]", .{
                    .keep_alive = false,
                });
            } else {
                try req.respond("not found", .{ .status = .not_found, .keep_alive = false });
                return error.UnexpectedTarget;
            }
        }
    };

    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var cdn_state: CdnState = .{};
    const CdnServer = LoopbackServer(*CdnState, CdnState.handle);
    var cdn_server: CdnServer = try .init(io, &cdn_state);
    defer cdn_server.deinit(io);

    var cdn_origin_buf: [64]u8 = undefined;
    const cdn_origin = try std.fmt.bufPrint(&cdn_origin_buf, "http://127.0.0.1:{d}", .{cdn_server.port()});
    cdn_state.cdn_origin = cdn_origin;
    try cdn_server.start(io);

    var hub_state: HubState = .{ .cdn_origin = cdn_origin };
    const HubServer = LoopbackServer(*HubState, HubState.handle);
    var hub_server: HubServer = try .init(io, &hub_state);
    defer hub_server.deinit(io);
    try hub_server.start(io);

    var hub_origin_buf: [64]u8 = undefined;
    const hub_origin = try std.fmt.bufPrint(&hub_origin_buf, "http://127.0.0.1:{d}", .{hub_server.port()});

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    var hf: HF = try .init(allocator, io, &client, .{ .token = "hf_secret" });
    defer hf.deinit();
    hf.hub_url = hub_origin;

    const hf_io = hf.io();
    try std.testing.expectEqual(@as(u64, 5), (try std.Io.Dir.statFile(.cwd(), hf_io, "org/model/a.bin", .{})).size);
    try std.testing.expectEqual(@as(u64, 7), (try std.Io.Dir.statFile(.cwd(), hf_io, "org/model/b.bin", .{})).size);

    try hub_server.stop(io);
    try cdn_server.stop(io);
    try std.testing.expectEqual(@as(usize, 1), hub_state.hop0_auth_ok.load(.acquire));
    try std.testing.expectEqual(@as(usize, 1), hub_state.hop1_auth_ok.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), cdn_state.pages_served.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), cdn_state.leaked_auth.load(.acquire));
}

test "HF resolves download URL via HeadChain, strips token on CDN, and re-resolves on 401" {
    const HubState = struct {
        cdn_origin: []const u8,
        resolves: std.atomic.Value(usize) = .init(0),
        auth_ok: std.atomic.Value(usize) = .init(0),

        fn handle(state: *@This(), req: *std.http.Server.Request) !void {
            if (req.head.method != .HEAD or !std.mem.eql(u8, req.head.target, "/org/model/resolve/main/weights.bin")) {
                try req.respond("not found", .{ .status = .not_found, .keep_alive = false });
                return error.UnexpectedTarget;
            }
            if (requestHeader(req, "authorization")) |auth| {
                if (std.mem.eql(u8, auth, "Bearer hf_secret")) {
                    _ = state.auth_ok.fetchAdd(1, .acq_rel);
                }
            }
            const call = state.resolves.fetchAdd(1, .acq_rel);
            var loc_buf: [128]u8 = undefined;
            const loc = try std.fmt.bufPrint(&loc_buf, "{s}/signed-v{d}", .{ state.cdn_origin, call + 1 });
            try req.respond("", .{
                .status = .found,
                .keep_alive = false,
                .extra_headers = &.{.{ .name = "Location", .value = loc }},
            });
        }
    };

    const CdnState = struct {
        leaked_auth: std.atomic.Value(usize) = .init(0),
        gets: std.atomic.Value(usize) = .init(0),

        fn handle(state: *@This(), req: *std.http.Server.Request) !void {
            if (requestHeader(req, "authorization") != null) {
                _ = state.leaked_auth.fetchAdd(1, .acq_rel);
            }
            if (req.head.method == .HEAD and (std.mem.eql(u8, req.head.target, "/signed-v1") or std.mem.eql(u8, req.head.target, "/signed-v2"))) {
                try req.respond("01234567", .{ .keep_alive = false });
            } else if (req.head.method == .GET and std.mem.eql(u8, req.head.target, "/signed-v1")) {
                _ = state.gets.fetchAdd(1, .acq_rel);
                try req.respond("expired", .{ .status = .unauthorized, .keep_alive = false });
            } else if (req.head.method == .GET and std.mem.eql(u8, req.head.target, "/signed-v2")) {
                _ = state.gets.fetchAdd(1, .acq_rel);
                try req.respond("01234567", .{
                    .status = .partial_content,
                    .keep_alive = false,
                    .extra_headers = &.{.{ .name = "Content-Range", .value = "bytes 0-7/8" }},
                });
            } else {
                try req.respond("not found", .{ .status = .not_found, .keep_alive = false });
                return error.UnexpectedTarget;
            }
        }
    };

    const io = std.testing.io;
    const allocator = std.testing.allocator;

    var cdn_state: CdnState = .{};
    const CdnServer = LoopbackServer(*CdnState, CdnState.handle);
    var cdn_server: CdnServer = try .init(io, &cdn_state);
    defer cdn_server.deinit(io);
    try cdn_server.start(io);

    var cdn_origin_buf: [64]u8 = undefined;
    const cdn_origin = try std.fmt.bufPrint(&cdn_origin_buf, "http://127.0.0.1:{d}", .{cdn_server.port()});

    var hub_state: HubState = .{ .cdn_origin = cdn_origin };
    const HubServer = LoopbackServer(*HubState, HubState.handle);
    var hub_server: HubServer = try .init(io, &hub_state);
    defer hub_server.deinit(io);
    try hub_server.start(io);

    var hub_origin_buf: [64]u8 = undefined;
    const hub_origin = try std.fmt.bufPrint(&hub_origin_buf, "http://127.0.0.1:{d}", .{hub_server.port()});

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    var hf: HF = try .init(allocator, io, &client, .{
        .token = "hf_secret",
        .retry = .{ .initial_delay = .fromMilliseconds(1), .max_delay = .fromMilliseconds(5) },
    });
    defer hf.deinit();
    hf.hub_url = hub_origin;

    var tree: std.ArrayList(TreeNode) = .empty;
    try HF.insertTreeNode(allocator, &tree, .{ .oid = "", .path = "weights.bin", .type = "file", .size = 8 });
    try hf.trees.put(allocator, try allocator.dupe(u8, "org/model@main"), tree);

    const hf_io = hf.io();
    const file = try std.Io.Dir.openFile(.cwd(), hf_io, "org/model/weights.bin", .{});
    defer file.close(hf_io);

    // Zero-length streaming read succeeds without hitting the CDN.
    var empty: [0]u8 = .{};
    var reader = file.reader(hf_io, &.{});
    try std.testing.expectEqual(@as(usize, 0), try reader.interface.readSliceShort(&empty));
    try std.testing.expectEqual(@as(usize, 0), cdn_state.gets.load(.acquire));

    // Positional read hits expired signed-v1 (401), re-resolves to signed-v2, and reads bytes.
    var buf: [8]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 8), try file.readPositionalAll(hf_io, &buf, 0));
    try std.testing.expectEqualStrings("01234567", &buf);

    try hub_server.stop(io);
    try cdn_server.stop(io);
    try std.testing.expectEqual(@as(usize, 2), hub_state.resolves.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), hub_state.auth_ok.load(.acquire));
    try std.testing.expectEqual(@as(usize, 2), cdn_state.gets.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), cdn_state.leaked_auth.load(.acquire));
}

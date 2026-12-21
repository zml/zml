const std = @import("std");

const lt = @import("libtorrent").c;

const VFSBase = @import("base.zig").VFSBase;

const log = std.log.scoped(.@"zml/vfs/magnet");

pub const Magnet = struct {
    pub const Options = struct {
        cache_dir: []const u8 = ".zml-magnet-cache",
        listen_interfaces: ?[:0]const u8 = null,
        metadata_timeout: std.Io.Duration = .fromSeconds(120),
        piece_timeout: std.Io.Duration = .fromSeconds(120),
    };

    const piece_window = 8;
    const poll_interval: std.Io.Duration = .fromMilliseconds(20);

    const Uri = struct {
        query: []const u8,
        path: []const u8,

        fn parse(uri: []const u8) !Uri {
            const stripped = if (std.mem.startsWith(u8, uri, "magnet://"))
                uri["magnet://".len..]
            else if (std.mem.startsWith(u8, uri, "magnet:?"))
                uri["magnet:".len..]
            else
                uri;
            const separator = std.mem.indexOfScalar(u8, stripped, '#') orelse stripped.len;
            const query = stripped[0..separator];
            if (query.len < 2 or query[0] != '?' or std.mem.indexOfScalar(u8, query, 0) != null) return error.BadPathName;
            const path = if (separator == stripped.len) "" else stripped[separator + 1 ..];
            if (path.len != 0 and path[0] != '/') return error.BadPathName;
            return .{ .query = query, .path = path };
        }
    };

    const Node = struct {
        name: []const u8 = "",
        path: []const u8 = "",
        parent: usize = 0,
        children: std.ArrayList(usize) = .empty,
        file_index: ?i32 = null,
        size: u64 = 0,
        offset: u64 = 0,

        fn kind(self: Node) std.Io.File.Kind {
            return if (self.file_index != null) .file else .directory;
        }

        fn stat(self: Node, inode: usize) std.Io.File.Stat {
            return .{
                .inode = @intCast(inode),
                .nlink = 1,
                .size = self.size,
                .permissions = .fromMode(if (self.file_index != null) 0o444 else 0o555),
                .kind = self.kind(),
                .atime = null,
                .mtime = .zero,
                .ctime = .zero,
                .block_size = 1,
            };
        }
    };

    const Tree = struct {
        arena: std.heap.ArenaAllocator,
        nodes: std.ArrayList(Node) = .empty,
        piece_length: u64,
        piece_count: i32,

        fn deinit(self: *Tree) void {
            self.arena.deinit();
        }

        fn findChild(self: *const Tree, parent: usize, name: []const u8) ?usize {
            for (self.nodes.items[parent].children.items) |index| {
                if (std.mem.eql(u8, self.nodes.items[index].name, name)) return index;
            }
            return null;
        }

        fn resolve(self: *const Tree, base: usize, path: []const u8) !usize {
            var current = if (std.mem.startsWith(u8, path, "/")) 0 else base;
            var parts = std.mem.tokenizeScalar(u8, path, '/');
            while (parts.next()) |part| {
                if (self.nodes.items[current].file_index != null) return error.FileNotFound;
                if (std.mem.eql(u8, part, ".")) continue;
                if (std.mem.eql(u8, part, "..")) {
                    if (current == 0) return error.AccessDenied;
                    current = self.nodes.items[current].parent;
                } else {
                    current = self.findChild(current, part) orelse return error.FileNotFound;
                }
            }
            return current;
        }

        fn addFile(self: *Tree, path: []const u8, file_index: i32, info: lt.lt_file_info) !void {
            if (path.len == 0 or info.size < 0 or info.offset < 0) return error.InvalidMetadata;
            const allocator = self.arena.allocator();
            const size: u64 = @intCast(info.size);
            var parent: usize = 0;
            var parts = std.mem.splitScalar(u8, path, '/');
            while (parts.next()) |part| {
                if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..") or std.mem.indexOfScalar(u8, part, 0) != null)
                    return error.InvalidMetadata;
                const is_file = parts.peek() == null;
                if (self.nodes.items[parent].file_index != null) return error.InvalidMetadata;
                self.nodes.items[parent].size = try std.math.add(u64, self.nodes.items[parent].size, size);
                if (self.findChild(parent, part)) |index| {
                    if (is_file or self.nodes.items[index].file_index != null) return error.InvalidMetadata;
                    parent = index;
                    continue;
                }
                const index = self.nodes.items.len;
                const prefix_len = @intFromPtr(part.ptr) - @intFromPtr(path.ptr) + part.len;
                const prefix = path[0..prefix_len];
                try self.nodes.append(allocator, .{
                    .name = part,
                    .path = prefix,
                    .parent = parent,
                    .file_index = if (is_file) file_index else null,
                    .size = if (is_file) size else 0,
                    .offset = if (is_file) @intCast(info.offset) else 0,
                });
                try self.nodes.items[parent].children.append(allocator, index);
                parent = index;
            }
        }

        fn load(allocator: std.mem.Allocator, native: *lt.lt_torrent, metadata: lt.lt_metadata) !Tree {
            if (metadata.file_count < 0 or metadata.piece_count < 0 or metadata.piece_length <= 0) return error.InvalidMetadata;
            var tree: Tree = .{
                .arena = .init(allocator),
                .piece_length = @intCast(metadata.piece_length),
                .piece_count = metadata.piece_count,
            };
            errdefer tree.deinit();
            const arena = tree.arena.allocator();
            try tree.nodes.append(arena, .{});

            for (0..@intCast(metadata.file_count)) |index| {
                var info: lt.lt_file_info = undefined;
                var path_size: usize = undefined;
                var diagnostic: lt.lt_error = undefined;
                if (lt.lt_torrent_file(native, @intCast(index), &info, null, 0, &path_size, &diagnostic) != lt.LT_BUFFER_TOO_SMALL or path_size == 0)
                    return error.InvalidMetadata;
                if (info.pad_file) continue;
                const path = try arena.alloc(u8, path_size);
                try check(lt.lt_torrent_file(native, @intCast(index), &info, path.ptr, path.len, &path_size, &diagnostic), &diagnostic);
                if (path_size != path.len or path[path.len - 1] != 0) return error.InvalidMetadata;
                try tree.addFile(path[0 .. path.len - 1], @intCast(index), info);
            }
            return tree;
        }
    };

    const Torrent = struct {
        query: []const u8,
        hashes: lt.lt_info_hashes,
        native: *lt.lt_torrent,
        id: u32,
        metadata_mutex: std.Io.Mutex = .init,
        tree: ?Tree = null,
    };

    const Handle = struct {
        torrent: *Torrent,
        tree: *const Tree,
        index: usize,
        pos: u64 = 0,
        mutex: std.Io.Mutex = .init,
    };

    const Resolved = struct {
        torrent: *Torrent,
        tree: *const Tree,
        index: usize,
    };

    const PieceKey = struct {
        torrent_id: u32,
        index: i32,
    };

    const Pending = struct {
        references: usize = 1,
        state: union(enum) {
            waiting,
            failed,
            ready: []u8,
        } = .waiting,
    };

    base: VFSBase,
    allocator: std.mem.Allocator,
    options: Options,
    mutex: std.Io.Mutex = .init,
    session: ?*lt.lt_session = null,
    torrents: std.ArrayList(*Torrent) = .empty,
    handles: std.AutoHashMapUnmanaged(u32, *Handle) = .empty,
    next_handle: u32 = 1,
    pending: std.AutoHashMapUnmanaged(PieceKey, *Pending) = .empty,

    pub fn init(allocator: std.mem.Allocator, inner: std.Io, options: Options) !Magnet {
        const cache_dir = try allocator.dupe(u8, options.cache_dir);
        errdefer allocator.free(cache_dir);
        const listen_interfaces = if (options.listen_interfaces) |interfaces| try allocator.dupeSentinel(u8, interfaces, 0) else null;
        var owned = options;
        owned.cache_dir = cache_dir;
        owned.listen_interfaces = listen_interfaces;
        return .{
            .base = .{ .inner = inner, .file_fallback_allowed = denyFileFallback, .dir_fallback_allowed = denyDirFallback, .batch_operate = operate },
            .allocator = allocator,
            .options = owned,
        };
    }

    pub fn auto(allocator: std.mem.Allocator, inner: std.Io, environ: *std.process.Environ.Map) !Magnet {
        if (environ.get("ZML_MAGNET_CACHE_DIR")) |cache_dir| return init(allocator, inner, .{ .cache_dir = cache_dir });
        const cache_dir = if (environ.get("XDG_CACHE_HOME")) |cache|
            try std.Io.Dir.path.join(allocator, &.{ cache, "zml", "magnet" })
        else if (environ.get("HOME")) |home|
            try std.Io.Dir.path.join(allocator, &.{ home, ".cache", "zml", "magnet" })
        else
            return init(allocator, inner, .{});
        defer allocator.free(cache_dir);
        return init(allocator, inner, .{ .cache_dir = cache_dir });
    }

    pub fn deinit(self: *Magnet) void {
        var handles = self.handles.valueIterator();
        while (handles.next()) |handle| self.allocator.destroy(handle.*);
        self.handles.deinit(self.allocator);
        var pending = self.pending.valueIterator();
        while (pending.next()) |entry| self.destroyPending(entry.*);
        self.pending.deinit(self.allocator);

        for (self.torrents.items) |torrent| {
            _ = lt.lt_session_remove(self.session, torrent.native, false, null);
            lt.lt_torrent_destroy(torrent.native);
            if (torrent.tree) |*tree| tree.deinit();
            self.allocator.free(torrent.query);
            self.allocator.destroy(torrent);
        }
        self.torrents.deinit(self.allocator);
        if (self.session) |session| lt.lt_session_destroy(session);
        self.allocator.free(self.options.cache_dir);
        if (self.options.listen_interfaces) |interfaces| self.allocator.free(interfaces);
    }

    pub fn io(self: *Magnet) std.Io {
        return .{
            .userdata = &self.base,
            .vtable = &comptime VFSBase.vtable(.{
                .operate = operate,
                .dirOpenDir = dirOpenDir,
                .dirStat = dirStat,
                .dirStatFile = dirStatFile,
                .dirAccess = dirAccess,
                .dirCreateFile = dirCreateFile,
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
                .fileWritePositional = fileWritePositional,
                .fileWriteFileStreaming = fileWriteFileStreaming,
                .fileWriteFilePositional = fileWriteFilePositional,
            }),
        };
    }

    fn fromUserdata(userdata: ?*anyopaque) *Magnet {
        const self: *align(@alignOf(VFSBase)) Magnet = @fieldParentPtr("base", VFSBase.as(userdata));
        return @alignCast(self);
    }

    fn denyFileFallback(_: *VFSBase, _: std.Io.File) bool {
        return false;
    }

    fn denyDirFallback(_: *VFSBase, _: std.Io.Dir, _: ?[]const u8) bool {
        return false;
    }

    fn check(result: lt.lt_result, diagnostic: *const lt.lt_error) !void {
        if (result == lt.LT_OK) return;
        log.warn("libtorrent: {s} (result {d})", .{ std.mem.sliceTo(&diagnostic.message, 0), result });
        return error.TorrentFailed;
    }

    fn hasHash(hash: []const u8) bool {
        for (hash) |byte| if (byte != 0) return true;
        return false;
    }

    fn sameTorrent(lhs: lt.lt_info_hashes, rhs: lt.lt_info_hashes) bool {
        return (hasHash(&lhs.v1) and std.mem.eql(u8, &lhs.v1, &rhs.v1)) or
            (hasHash(&lhs.v2) and std.mem.eql(u8, &lhs.v2, &rhs.v2));
    }

    fn getTorrent(self: *Magnet, query: []const u8) !*Torrent {
        const magnet = try std.fmt.allocPrintSentinel(self.allocator, "magnet:{s}", .{query}, 0);
        defer self.allocator.free(magnet);
        var diagnostic: lt.lt_error = undefined;
        var hashes: lt.lt_info_hashes = undefined;
        try check(lt.lt_magnet_info_hashes(magnet, &hashes, &diagnostic), &diagnostic);
        try self.mutex.lock(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        for (self.torrents.items) |torrent| {
            if (sameTorrent(torrent.hashes, hashes)) return torrent;
        }

        if (self.session == null)
            try check(lt.lt_session_create(if (self.options.listen_interfaces) |interfaces| interfaces.ptr else null, &self.session, &diagnostic), &diagnostic);

        const v1_hex = std.fmt.bytesToHex(hashes.v1, .lower);
        const v2_hex = std.fmt.bytesToHex(hashes.v2, .lower);
        const hash: []const u8 = if (hasHash(&hashes.v1)) &v1_hex else &v2_hex;
        const storage = try std.Io.Dir.path.join(self.allocator, &.{ self.options.cache_dir, hash });
        defer self.allocator.free(storage);
        try std.Io.Dir.cwd().createDirPath(self.base.inner, storage);
        const storage_dir = try std.Io.Dir.cwd().openDir(self.base.inner, storage, .{});
        defer storage_dir.close(self.base.inner);
        var storage_path: [std.Io.Dir.max_path_bytes + 1]u8 = undefined;
        const storage_len = try storage_dir.realPath(self.base.inner, storage_path[0 .. storage_path.len - 1]);
        storage_path[storage_len] = 0;

        const torrent = try self.allocator.create(Torrent);
        errdefer self.allocator.destroy(torrent);
        const owned_query = try self.allocator.dupe(u8, query);
        errdefer self.allocator.free(owned_query);
        var native: ?*lt.lt_torrent = null;
        try check(lt.lt_session_add_magnet(self.session, magnet, storage_path[0..storage_len :0], false, &native, &diagnostic), &diagnostic);
        errdefer {
            _ = lt.lt_session_remove(self.session, native, false, null);
            lt.lt_torrent_destroy(native);
        }
        torrent.* = .{
            .query = owned_query,
            .hashes = hashes,
            .native = native.?,
            .id = lt.lt_torrent_id(native),
        };
        try self.torrents.append(self.allocator, torrent);
        return torrent;
    }

    fn checkStatus(torrent: *Torrent) !void {
        var diagnostic: lt.lt_error = undefined;
        var status: lt.lt_status = undefined;
        try check(lt.lt_torrent_status(torrent.native, &status, &diagnostic), &diagnostic);
        if (status.@"error".message[0] != 0) {
            log.warn("Torrent error: {s}", .{std.mem.sliceTo(&status.@"error".message, 0)});
            return error.TorrentFailed;
        }
    }

    fn pollLocked(self: *Magnet) !void {
        var diagnostic: lt.lt_error = undefined;
        try check(lt.lt_session_poll(self.session, onPiece, self, &diagnostic), &diagnostic);
    }

    fn poll(self: *Magnet) !void {
        try self.mutex.lock(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        try self.pollLocked();
    }

    fn ensureMetadata(self: *Magnet, torrent: *Torrent) !*const Tree {
        try torrent.metadata_mutex.lock(self.base.inner);
        defer torrent.metadata_mutex.unlock(self.base.inner);
        if (torrent.tree) |*tree| return tree;

        const start = std.Io.Clock.now(.awake, self.base.inner);
        var diagnostic: lt.lt_error = undefined;
        var metadata: lt.lt_metadata = undefined;
        while (true) {
            const result = lt.lt_torrent_metadata(torrent.native, &metadata, &diagnostic);
            if (result == lt.LT_OK) break;
            if (result != lt.LT_NOT_READY) try check(result, &diagnostic);
            try checkStatus(torrent);
            try self.poll();
            if (start.durationTo(std.Io.Clock.now(.awake, self.base.inner)).nanoseconds >= self.options.metadata_timeout.nanoseconds) {
                log.warn("Timed out waiting for magnet metadata", .{});
                return error.Timeout;
            }
            try self.base.inner.sleep(poll_interval, .awake);
        }

        var tree = try Tree.load(self.allocator, torrent.native, metadata);
        errdefer tree.deinit();
        var hashes: lt.lt_info_hashes = undefined;
        try check(lt.lt_torrent_info_hashes(torrent.native, &hashes, &diagnostic), &diagnostic);
        {
            self.mutex.lockUncancelable(self.base.inner);
            defer self.mutex.unlock(self.base.inner);
            torrent.hashes = hashes;
        }
        torrent.tree = tree;
        return &torrent.tree.?;
    }

    fn resolve(self: *Magnet, dir: std.Io.Dir, sub_path: []const u8) !Resolved {
        if (std.meta.eql(dir, std.Io.Dir.cwd())) {
            const uri = try Uri.parse(sub_path);
            const torrent = try self.getTorrent(uri.query);
            const tree = try self.ensureMetadata(torrent);
            return .{ .torrent = torrent, .tree = tree, .index = try tree.resolve(0, uri.path) };
        }
        const handle = self.getHandle(@intCast(dir.handle));
        return .{ .torrent = handle.torrent, .tree = handle.tree, .index = try handle.tree.resolve(handle.index, sub_path) };
    }

    pub fn setFilePriority(self: *Magnet, uri: []const u8, priority: u8) !void {
        if (priority > 7) return error.InvalidPriority;
        const resolved = try self.resolve(.cwd(), uri);
        const index = resolved.tree.nodes.items[resolved.index].file_index orelse return error.IsDir;
        try self.mutex.lock(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        var pending = self.pending.keyIterator();
        while (pending.next()) |key| if (key.torrent_id == resolved.torrent.id) return error.Busy;
        var diagnostic: lt.lt_error = undefined;
        try check(lt.lt_torrent_set_file_priority(resolved.torrent.native, index, priority, &diagnostic), &diagnostic);
    }

    fn openHandle(self: *Magnet, resolved: Resolved) !u32 {
        const handle = try self.allocator.create(Handle);
        errdefer self.allocator.destroy(handle);
        handle.* = .{ .torrent = resolved.torrent, .tree = resolved.tree, .index = resolved.index };
        try self.mutex.lock(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        const index = self.next_handle;
        self.next_handle = try std.math.add(u32, index, 1);
        if (index > std.math.maxInt(i32)) return error.OutOfMemory;
        try self.handles.put(self.allocator, index, handle);
        return index;
    }

    fn getHandle(self: *Magnet, index: u32) *Handle {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        return self.handles.get(index).?;
    }

    fn closeHandle(self: *Magnet, index: u32) void {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        if (self.handles.fetchRemove(index)) |entry| self.allocator.destroy(entry.value);
    }

    fn resolveError(err: anyerror) error{ Canceled, SystemResources, FileNotFound, AccessDenied, Unexpected } {
        return switch (err) {
            error.Canceled => error.Canceled,
            error.OutOfMemory, error.SystemResources => error.SystemResources,
            error.FileNotFound => error.FileNotFound,
            error.AccessDenied, error.BadPathName => error.AccessDenied,
            else => error.Unexpected,
        };
    }

    fn realPath(resolved: Resolved, out_buffer: []u8) !usize {
        const node = resolved.tree.nodes.items[resolved.index];
        const path = if (node.path.len == 0)
            std.fmt.bufPrint(out_buffer, "{s}#", .{resolved.torrent.query}) catch return error.NameTooLong
        else
            std.fmt.bufPrint(out_buffer, "{s}#/{s}", .{ resolved.torrent.query, node.path }) catch return error.NameTooLong;
        return path.len;
    }

    fn handlePath(handle: *Handle, out_buffer: []u8) !usize {
        return realPath(.{ .torrent = handle.torrent, .tree = handle.tree, .index = handle.index }, out_buffer);
    }

    fn operate(userdata: ?*anyopaque, operation: std.Io.Operation) std.Io.Cancelable!std.Io.Operation.Result {
        const self = fromUserdata(userdata);
        switch (operation) {
            .file_read_streaming => |read| {
                const handle = self.getHandle(@intCast(read.file.handle));
                try handle.mutex.lock(self.base.inner);
                defer handle.mutex.unlock(self.base.inner);
                const count = self.performRead(handle, read.data, handle.pos) catch |err| return switch (err) {
                    error.Canceled => error.Canceled,
                    error.OutOfMemory => .{ .file_read_streaming = error.SystemResources },
                    else => .{ .file_read_streaming = error.InputOutput },
                };
                handle.pos += count;
                return .{ .file_read_streaming = if (count == 0 and handle.pos >= handle.tree.nodes.items[handle.index].size) error.EndOfStream else count };
            },
            .file_write_streaming => return .{ .file_write_streaming = error.NotOpenForWriting },
            .device_io_control => return .{ .device_io_control = -@as(i32, @backingInt(std.posix.E.NOTTY)) },
            else => return self.base.inner.vtable.operate(self.base.inner.userdata, operation),
        }
    }

    fn dirOpenDir(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.OpenOptions) std.Io.Dir.OpenError!std.Io.Dir {
        const self = fromUserdata(userdata);
        const resolved = self.resolve(dir, sub_path) catch |err| return resolveError(err);
        if (resolved.tree.nodes.items[resolved.index].file_index != null) return error.NotDir;
        return .{ .handle = @intCast(self.openHandle(resolved) catch |err| return resolveError(err)) };
    }

    fn dirStat(userdata: ?*anyopaque, dir: std.Io.Dir) std.Io.Dir.StatError!std.Io.Dir.Stat {
        const handle = fromUserdata(userdata).getHandle(@intCast(dir.handle));
        return handle.tree.nodes.items[handle.index].stat(handle.index);
    }

    fn dirStatFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.StatFileOptions) std.Io.Dir.StatFileError!std.Io.File.Stat {
        const resolved = fromUserdata(userdata).resolve(dir, sub_path) catch |err| return resolveError(err);
        return resolved.tree.nodes.items[resolved.index].stat(resolved.index);
    }

    fn dirAccess(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, options: std.Io.Dir.AccessOptions) std.Io.Dir.AccessError!void {
        if (options.write) return error.ReadOnlyFileSystem;
        const resolved = fromUserdata(userdata).resolve(dir, sub_path) catch |err| return resolveError(err);
        if (options.execute and resolved.tree.nodes.items[resolved.index].file_index != null) return error.AccessDenied;
    }

    fn dirCreateFile(_: ?*anyopaque, _: std.Io.Dir, _: []const u8, _: std.Io.Dir.CreateFileOptions) std.Io.File.OpenError!std.Io.File {
        return error.AccessDenied;
    }

    fn dirOpenFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, flags: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
        if (flags.mode != .read_only or flags.lock != .none) return error.AccessDenied;
        const self = fromUserdata(userdata);
        const resolved = self.resolve(dir, sub_path) catch |err| return resolveError(err);
        if (resolved.tree.nodes.items[resolved.index].file_index == null) return error.IsDir;
        return .{
            .handle = @intCast(self.openHandle(resolved) catch |err| return resolveError(err)),
            .flags = .{ .nonblocking = false },
        };
    }

    fn dirClose(userdata: ?*anyopaque, dirs: []const std.Io.Dir) void {
        const self = fromUserdata(userdata);
        for (dirs) |dir| self.closeHandle(@intCast(dir.handle));
    }

    fn dirRead(userdata: ?*anyopaque, reader: *std.Io.Dir.Reader, entries: []std.Io.Dir.Entry) std.Io.Dir.Reader.Error!usize {
        const handle = fromUserdata(userdata).getHandle(@intCast(reader.dir.handle));
        const children = handle.tree.nodes.items[handle.index].children.items;
        if (reader.state == .finished) return 0;
        if (reader.state == .reset) {
            reader.index = 0;
            reader.state = .reading;
        }
        const count = @min(entries.len, children.len - reader.index);
        for (entries[0..count], children[reader.index..][0..count]) |*entry, index| {
            const node = handle.tree.nodes.items[index];
            entry.* = .{ .name = node.name, .kind = node.kind(), .inode = @intCast(index) };
        }
        reader.index += count;
        if (reader.index == children.len) reader.state = .finished;
        return count;
    }

    fn dirRealPath(userdata: ?*anyopaque, dir: std.Io.Dir, out_buffer: []u8) std.Io.Dir.RealPathError!usize {
        return handlePath(fromUserdata(userdata).getHandle(@intCast(dir.handle)), out_buffer);
    }

    fn dirRealPathFile(userdata: ?*anyopaque, dir: std.Io.Dir, path_name: []const u8, out_buffer: []u8) std.Io.Dir.RealPathFileError!usize {
        const resolved = fromUserdata(userdata).resolve(dir, path_name) catch |err| return resolveError(err);
        return realPath(resolved, out_buffer);
    }

    fn fileStat(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.StatError!std.Io.File.Stat {
        const handle = fromUserdata(userdata).getHandle(@intCast(file.handle));
        return handle.tree.nodes.items[handle.index].stat(handle.index);
    }

    fn fileLength(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.LengthError!u64 {
        const handle = fromUserdata(userdata).getHandle(@intCast(file.handle));
        return handle.tree.nodes.items[handle.index].size;
    }

    fn fileClose(userdata: ?*anyopaque, files: []const std.Io.File) void {
        const self = fromUserdata(userdata);
        for (files) |file| self.closeHandle(@intCast(file.handle));
    }

    fn fileReadPositional(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
        const self = fromUserdata(userdata);
        return self.performRead(self.getHandle(@intCast(file.handle)), data, offset) catch |err| return switch (err) {
            error.Canceled => error.Canceled,
            error.OutOfMemory => error.SystemResources,
            else => error.InputOutput,
        };
    }

    fn fileSeekBy(userdata: ?*anyopaque, file: std.Io.File, relative_offset: i64) std.Io.File.SeekError!void {
        const self = fromUserdata(userdata);
        const handle = self.getHandle(@intCast(file.handle));
        try handle.mutex.lock(self.base.inner);
        defer handle.mutex.unlock(self.base.inner);
        const pos = @as(i128, handle.pos) + relative_offset;
        if (pos < 0 or pos > std.math.maxInt(u64)) return error.Unseekable;
        handle.pos = @intCast(pos);
    }

    fn fileSeekTo(userdata: ?*anyopaque, file: std.Io.File, absolute_offset: u64) std.Io.File.SeekError!void {
        const self = fromUserdata(userdata);
        const handle = self.getHandle(@intCast(file.handle));
        try handle.mutex.lock(self.base.inner);
        defer handle.mutex.unlock(self.base.inner);
        handle.pos = absolute_offset;
    }

    fn fileRealPath(userdata: ?*anyopaque, file: std.Io.File, out_buffer: []u8) std.Io.File.RealPathError!usize {
        return handlePath(fromUserdata(userdata).getHandle(@intCast(file.handle)), out_buffer);
    }

    fn fileWritePositional(_: ?*anyopaque, _: std.Io.File, _: []const u8, _: []const []const u8, _: usize, _: u64) std.Io.File.WritePositionalError!usize {
        return error.NotOpenForWriting;
    }

    fn fileWriteFileStreaming(_: ?*anyopaque, _: std.Io.File, _: []const u8, _: *std.Io.File.Reader, _: std.Io.Limit) std.Io.File.Writer.WriteFileError!usize {
        return error.Unimplemented;
    }

    fn fileWriteFilePositional(_: ?*anyopaque, _: std.Io.File, _: []const u8, _: *std.Io.File.Reader, _: std.Io.Limit, _: u64) std.Io.File.WriteFilePositionalError!usize {
        return error.Unimplemented;
    }

    fn destroyPending(self: *Magnet, pending: *Pending) void {
        if (pending.state == .ready) self.allocator.free(pending.state.ready);
        self.allocator.destroy(pending);
    }

    fn onPiece(context: ?*anyopaque, event: [*c]const lt.lt_piece_event) callconv(.c) void {
        const self: *Magnet = @ptrCast(@alignCast(context.?));
        const key: PieceKey = .{ .torrent_id = event.*.torrent_id, .index = event.*.piece };
        const pending = self.pending.get(key) orelse return;
        if (pending.state != .waiting) return;
        if (event.*.@"error".message[0] != 0 or event.*.data == null) {
            log.warn("Failed reading torrent piece {d}: {s}", .{ event.*.piece, std.mem.sliceTo(&event.*.@"error".message, 0) });
            pending.state = .failed;
            return;
        }
        const data: [*]const u8 = @ptrCast(event.*.data.?);
        pending.state = .{ .ready = self.allocator.dupe(u8, data[0..event.*.size]) catch {
            pending.state = .failed;
            return;
        } };
    }

    fn acquirePiece(self: *Magnet, torrent: *Torrent, index: i32) !*Pending {
        const key: PieceKey = .{ .torrent_id = torrent.id, .index = index };
        const pending = blk: {
            try self.mutex.lock(self.base.inner);
            defer self.mutex.unlock(self.base.inner);
            if (self.pending.get(key)) |pending| {
                pending.references += 1;
                return pending;
            }
            const pending = try self.allocator.create(Pending);
            errdefer self.allocator.destroy(pending);
            pending.* = .{};
            try self.pending.put(self.allocator, key, pending);
            break :blk pending;
        };

        var diagnostic: lt.lt_error = undefined;
        check(lt.lt_torrent_request_piece(torrent.native, index, 0, &diagnostic), &diagnostic) catch {
            self.mutex.lockUncancelable(self.base.inner);
            defer self.mutex.unlock(self.base.inner);
            if (pending.state == .waiting) pending.state = .failed;
        };
        return pending;
    }

    fn releasePiece(self: *Magnet, torrent: *Torrent, index: i32, pending: *Pending) void {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        pending.references -= 1;
        if (pending.references == 0) {
            _ = self.pending.remove(.{ .torrent_id = torrent.id, .index = index });
            self.destroyPending(pending);
        }
    }

    fn awaitPiece(self: *Magnet, torrent: *Torrent, pending: *Pending) ![]const u8 {
        const start = std.Io.Clock.now(.awake, self.base.inner);
        while (true) {
            {
                try self.mutex.lock(self.base.inner);
                defer self.mutex.unlock(self.base.inner);
                try self.pollLocked();
                switch (pending.state) {
                    .ready => |data| return data,
                    .failed => return error.PieceFailed,
                    .waiting => {},
                }
            }
            try checkStatus(torrent);
            if (start.durationTo(std.Io.Clock.now(.awake, self.base.inner)).nanoseconds >= self.options.piece_timeout.nanoseconds) {
                log.warn("Timed out waiting for a torrent piece", .{});
                return error.Timeout;
            }
            try self.base.inner.sleep(poll_interval, .awake);
        }
    }

    fn performRead(self: *Magnet, handle: *Handle, buffers: []const []u8, offset: u64) !usize {
        const node = handle.tree.nodes.items[handle.index];
        if (offset >= node.size) return 0;
        var total: usize = 0;
        for (buffers) |buffer| total +|= buffer.len;
        total = @intCast(@min(total, node.size - offset));
        if (total == 0) return 0;

        const absolute = try std.math.add(u64, node.offset, offset);
        const end = try std.math.add(u64, absolute, total);
        const piece_length = handle.tree.piece_length;
        var current = absolute;
        var buffer_index: usize = 0;
        var buffer_offset: usize = 0;
        while (current < end) {
            const first = current / piece_length;
            const last = @min((end - 1) / piece_length, first + piece_window - 1);
            if (last >= handle.tree.piece_count) return error.InvalidMetadata;

            var requests: [piece_window]*Pending = undefined;
            var count: usize = 0;
            defer for (requests[0..count], 0..) |pending, index| {
                self.releasePiece(handle.torrent, @intCast(first + index), pending);
            };
            while (count <= last - first) : (count += 1) {
                requests[count] = try self.acquirePiece(handle.torrent, @intCast(first + count));
            }

            for (requests[0..count]) |pending| {
                const piece = try self.awaitPiece(handle.torrent, pending);
                const within: usize = @intCast(current % piece_length);
                const length: usize = @intCast(@min(end - current, piece_length - within));
                if (within > piece.len or length > piece.len - within) return error.InvalidPiece;
                var source = piece[within..][0..length];
                while (source.len != 0) {
                    if (buffer_offset == buffers[buffer_index].len) {
                        buffer_index += 1;
                        buffer_offset = 0;
                        continue;
                    }
                    const dest = buffers[buffer_index][buffer_offset..];
                    const copy_len = @min(dest.len, source.len);
                    @memcpy(dest[0..copy_len], source[0..copy_len]);
                    source = source[copy_len..];
                    buffer_offset += copy_len;
                }
                current += length;
            }
        }
        return total;
    }
};

test "magnet URI keeps trackers and separates the file path" {
    const uri = try Magnet.Uri.parse("magnet://?xt=urn:btih:hash&tr=https%3A%2F%2Ftracker&tr=udp://tracker#/dir/file");
    try std.testing.expectEqualStrings("?xt=urn:btih:hash&tr=https%3A%2F%2Ftracker&tr=udp://tracker", uri.query);
    try std.testing.expectEqualStrings("/dir/file", uri.path);
    try std.testing.expectEqualStrings("", (try Magnet.Uri.parse("?xt=urn:btih:hash")).path);
    try std.testing.expectError(error.BadPathName, Magnet.Uri.parse("missing-query"));
}

test "magnet metadata waits can be canceled and retried" {
    const VFS = @import("vfs.zig");
    const inner = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const len = try tmp.dir.realPath(inner, &path);
    var backend = try Magnet.init(std.testing.allocator, inner, .{
        .cache_dir = path[0..len],
        .listen_interfaces = "",
    });
    defer backend.deinit();
    var vfs: VFS = try .init(std.testing.allocator, inner);
    defer vfs.deinit();
    try vfs.register("magnet", backend.io());
    const uri = "magnet://?xt=urn:btih:0123456789abcdef0123456789abcdef01234567";
    var future = try inner.concurrent(std.Io.Dir.openDir, .{ .cwd(), vfs.io(), uri, .{} });
    defer _ = future.cancel(inner) catch std.Io.Dir.cwd();

    var started = false;
    for (0..1000) |_| {
        try backend.mutex.lock(inner);
        started = backend.torrents.items.len != 0;
        backend.mutex.unlock(inner);
        if (started) break;
        try inner.sleep(.fromMilliseconds(10), .awake);
    }
    try std.testing.expect(started);
    try std.testing.expectError(error.Canceled, future.cancel(inner));
    backend.options.metadata_timeout = .fromMilliseconds(40);
    try std.testing.expectError(error.Unexpected, std.Io.Dir.cwd().openDir(vfs.io(), uri, .{}));
    try std.testing.expectEqual(@as(usize, 1), backend.torrents.items.len);
    try std.testing.expectEqual(@as(usize, 0), backend.pending.count());
}

test "magnet fetches metadata and reads only selected pieces from a local peer" {
    const VFS = @import("vfs.zig");
    const allocator = std.testing.allocator;
    const inner = std.testing.io;
    const piece_length = 16384;
    var contents: [3 * piece_length]u8 = undefined;
    @memset(contents[0 .. piece_length - 4], 'a');
    @memcpy(contents[piece_length - 4 .. piece_length + 4], "abcdefgh");
    @memset(contents[piece_length + 4 ..], 'g');

    var hashes: [60]u8 = undefined;
    for (0..3) |piece| std.crypto.hash.Sha1.hash(contents[piece * piece_length ..][0..piece_length], hashes[piece * 20 ..][0..20], .{});
    const info = try std.fmt.allocPrint(allocator, "d5:filesld6:lengthi16380e4:pathl5:alphaeed6:lengthi8e4:pathl6:nested4:betaeed6:lengthi32764e4:pathl5:gammaeee4:name7:fixture12:piece lengthi16384e6:pieces60:{s}e", .{&hashes});
    defer allocator.free(info);
    const metainfo = try std.fmt.allocPrint(allocator, "d4:info{s}e", .{info});
    defer allocator.free(metainfo);
    var info_hash: [20]u8 = undefined;
    std.crypto.hash.Sha1.hash(info, &info_hash, .{});
    const hex = std.fmt.bytesToHex(info_hash, .lower);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(inner, "fixture/nested");
    try tmp.dir.writeFile(inner, .{ .sub_path = "fixture/alpha", .data = contents[0 .. piece_length - 4] });
    try tmp.dir.writeFile(inner, .{ .sub_path = "fixture/nested/beta", .data = "abcdefgh" });
    try tmp.dir.writeFile(inner, .{ .sub_path = "fixture/gamma", .data = contents[piece_length + 4 ..] });
    var path: [std.Io.Dir.max_path_bytes + 1]u8 = undefined;
    const path_len = try tmp.dir.realPath(inner, path[0 .. path.len - 1]);
    path[path_len] = 0;
    const cache_dir = try std.Io.Dir.path.join(allocator, &.{ path[0..path_len], "leecher" });
    defer allocator.free(cache_dir);

    var diagnostic: lt.lt_error = undefined;
    var seeder: ?*lt.lt_session = null;
    try Magnet.check(lt.lt_session_create("127.0.0.1:0l", &seeder, &diagnostic), &diagnostic);
    defer lt.lt_session_destroy(seeder);
    var seed: ?*lt.lt_torrent = null;
    try Magnet.check(lt.lt_session_add_metainfo(seeder, metainfo.ptr, metainfo.len, path[0..path_len :0], true, &seed, &diagnostic), &diagnostic);
    defer lt.lt_torrent_destroy(seed);
    var port: u16 = 0;
    var status: lt.lt_status = undefined;
    for (0..1000) |_| {
        try Magnet.check(lt.lt_session_listen_port(seeder, &port, &diagnostic), &diagnostic);
        try Magnet.check(lt.lt_torrent_status(seed, &status, &diagnostic), &diagnostic);
        if (port != 0 and status.is_seeding) break;
        try inner.sleep(.fromMilliseconds(10), .awake);
    }
    try std.testing.expect(port != 0 and status.is_seeding);

    const uri = try std.fmt.allocPrint(allocator, "magnet://?xt=urn:btih:{s}&x.pe=127.0.0.1:{d}&so=2", .{ hex, port });
    defer allocator.free(uri);
    var backend = try Magnet.init(allocator, inner, .{
        .cache_dir = cache_dir,
        .listen_interfaces = "127.0.0.1:0l",
        .metadata_timeout = .fromSeconds(30),
        .piece_timeout = .fromSeconds(30),
    });
    defer backend.deinit();
    var vfs: VFS = try .init(allocator, inner);
    defer vfs.deinit();
    try vfs.register("magnet", backend.io());
    const io = vfs.io();

    const root = try std.Io.Dir.cwd().openDir(io, uri, .{ .iterate = true });
    defer root.close(io);
    var root_entries = root.iterate();
    const first = (try root_entries.next(io)).?;
    try std.testing.expectEqualStrings("fixture", first.name);
    try std.testing.expectEqual(.directory, first.kind);
    try std.testing.expect((try root_entries.next(io)) == null);
    root_entries.reader.reset();
    try std.testing.expectEqualStrings("fixture", (try root_entries.next(io)).?.name);
    const nested = try root.openDir(io, "fixture/nested", .{ .iterate = true });
    defer nested.close(io);
    try std.testing.expectEqual(@as(u64, 8), (try nested.stat(io)).size);
    try std.testing.expectError(error.AccessDenied, root.openDir(io, "..", .{}));
    try std.testing.expectError(error.AccessDenied, nested.openFile(io, "beta", .{ .mode = .write_only }));
    try std.testing.expectError(error.AccessDenied, nested.createFile(io, "beta", .{}));
    try std.testing.expectError(error.Unexpected, nested.deleteFile(io, "beta"));
    var file = try nested.openFile(io, "beta", .{});
    defer file.close(io);
    try std.testing.expectEqual(@as(u64, 8), try file.length(io));
    try std.testing.expectError(error.Unexpected, file.setLength(io, 1));
    try std.testing.expect(!try file.isTty(io));
    var real_path: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const real_len = try file.realPath(io, &real_path);
    try std.testing.expect(std.mem.endsWith(u8, real_path[0..real_len], "#/fixture/nested/beta"));

    const torrent = backend.torrents.items[0].native;
    var have_piece = false;
    for (0..3) |index| {
        try Magnet.check(lt.lt_torrent_have_piece(torrent, @intCast(index), &have_piece, &diagnostic), &diagnostic);
        try std.testing.expect(!have_piece);
    }
    var left: [3]u8 = undefined;
    var right: [3]u8 = undefined;
    var overlap: [8]u8 = undefined;
    const scatter = [_][]u8{ &left, &right };
    const overlap_buffers = [_][]u8{&overlap};
    var first_read = try inner.concurrent(std.Io.File.readPositional, .{ file, io, &scatter, 2 });
    defer _ = first_read.cancel(inner) catch 0;
    var second_read = try inner.concurrent(std.Io.File.readPositional, .{ file, io, &overlap_buffers, 0 });
    defer _ = second_read.cancel(inner) catch 0;
    try std.testing.expectEqual(@as(usize, 6), try first_read.await(inner));
    try std.testing.expectEqual(@as(usize, 8), try second_read.await(inner));
    try std.testing.expectEqualStrings("abcdefgh", &overlap);
    try std.testing.expectEqualStrings("cde", &left);
    try std.testing.expectEqualStrings("fgh", &right);
    try std.testing.expectEqual(@as(usize, 0), try file.readPositional(io, &.{&left}, 8));
    try Magnet.check(lt.lt_torrent_have_piece(torrent, 2, &have_piece, &diagnostic), &diagnostic);
    try std.testing.expect(!have_piece);
    try std.testing.expectEqual(@as(usize, 0), backend.pending.count());

    try io.vtable.fileSeekTo(io.userdata, file, 2);
    try std.testing.expectError(error.Unseekable, io.vtable.fileSeekBy(io.userdata, file, -3));
    var batch_storage: [1]std.Io.Operation.Storage = undefined;
    var batch: std.Io.Batch = .init(&batch_storage);
    defer batch.cancel(io);
    var batch_data: [2]u8 = undefined;
    const batch_buffers = [_][]u8{&batch_data};
    _ = batch.add(.{ .file_read_streaming = .{ .file = file, .data = &batch_buffers } });
    try std.testing.expectError(error.ConcurrencyUnavailable, batch.awaitConcurrent(io, .none));
    try batch.awaitAsync(io);
    try std.testing.expectEqual(@as(usize, 2), try batch.next().?.result.file_read_streaming);
    try std.testing.expectEqualStrings("cd", &batch_data);
    _ = batch.add(.{ .file_write_streaming = .{ .file = file, .data = &.{"x"} } });
    try batch.awaitAsync(io);
    try std.testing.expectError(error.NotOpenForWriting, batch.next().?.result.file_write_streaming);

    const reopened = try std.Io.Dir.cwd().openFile(io, real_path[0..real_len], .{});
    defer reopened.close(io);
    var reader = reopened.readerStreaming(io, &.{});
    var read_buffer: [8]u8 = undefined;
    try reader.interface.readSliceAll(&read_buffer);
    try std.testing.expectEqualStrings("abcdefgh", &read_buffer);

    const alternate = try std.fmt.allocPrint(allocator, "magnet:?xt=urn:btih:{s}&dn=alias#/fixture/nested/beta", .{hex});
    defer allocator.free(alternate);
    const alias_file = try std.Io.Dir.cwd().openFile(io, alternate, .{});
    defer alias_file.close(io);
    try std.testing.expectEqual(@as(usize, 1), backend.torrents.items.len);

    const gamma = try std.fmt.allocPrint(allocator, "{s}#/fixture/gamma", .{uri});
    defer allocator.free(gamma);
    try backend.setFilePriority(gamma, 4);
    for (0..1000) |_| {
        try Magnet.check(lt.lt_torrent_have_piece(torrent, 2, &have_piece, &diagnostic), &diagnostic);
        if (have_piece) break;
        try inner.sleep(.fromMilliseconds(10), .awake);
    }
    try std.testing.expect(have_piece);
    try backend.setFilePriority(gamma, 0);
}

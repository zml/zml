const std = @import("std");

const stdx = @import("stdx");

const range_read = @import("range_read.zig");
const request = @import("request.zig");
const VFSBase = @import("base.zig").VFSBase;
const Backend = @import("base.zig").Backend;

const log = std.log.scoped(.@"zml/vfs/s3");

pub const AwsSigV4 = struct {
    access_key: ?[]const u8,
    secret_key: ?[]const u8,
    region: []const u8,
    service: []const u8,

    const ALGORITHM = "AWS4-HMAC-SHA256";
    pub const UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD";

    pub fn generateAuthHeader(
        self: AwsSigV4,
        output_buffer: []u8,
        method: std.http.Method,
        uri: std.Uri,
        timestamp: []const u8,
        extra_headers: []const std.http.Header,
    ) !?[]const u8 {
        const access_key = self.access_key orelse return null;
        _ = self.secret_key orelse return null;

        const date = timestamp[0..8];

        var header_buf: [32]std.http.Header = undefined;
        var header_count: usize = 0;

        const host = uri.host orelse return error.MissingHost;
        // Outlives the block: the header's value points into it until signed.
        var host_buf: [256]u8 = undefined;
        const host_header: std.http.Header = blk: {
            const host_ = switch (host) {
                .raw, .percent_encoded => |h| h,
            };
            if (uri.port) |port| {
                break :blk .{ .name = "host", .value = try std.fmt.bufPrint(&host_buf, "{s}:{d}", .{ host_, port }) };
            } else {
                break :blk .{ .name = "host", .value = host_ };
            }
        };

        header_buf[0] = host_header;
        header_buf[1] = .{ .name = "x-amz-content-sha256", .value = UNSIGNED_PAYLOAD };
        header_buf[2] = .{ .name = "x-amz-date", .value = timestamp };
        header_count = 3;

        for (extra_headers) |h| {
            if (header_count >= header_buf.len) return error.TooManyHeaders;
            header_buf[header_count] = h;
            header_count += 1;
        }

        const active_headers = header_buf[0..header_count];

        std.mem.sort(std.http.Header, active_headers, {}, struct {
            fn less(_: void, a: std.http.Header, b: std.http.Header) bool {
                return std.ascii.lessThanIgnoreCase(a.name, b.name);
            }
        }.less);

        var sha = std.crypto.hash.sha2.Sha256.init(.{});
        var sha_writer = stdx.crypto.hmacWriter(&sha);
        const sw = &sha_writer.interface;

        try sw.print("{s}\n", .{@tagName(method)});
        if (uri.path.isEmpty()) {
            try sw.writeAll("/\n");
        } else {
            try uri.path.formatPath(sw);
            try sw.writeByte('\n');
        }

        if (uri.query) |query| {
            try query.formatEscaped(sw);
            try sw.writeByte('\n');
        } else {
            try sw.writeAll("\n");
        }

        var signed_headers_buf: [512]u8 = undefined;
        var sh_writer = std.Io.Writer.fixed(&signed_headers_buf);
        for (active_headers, 0..) |h, i| {
            for (h.name) |char| try sw.writeByte(std.ascii.toLower(char));
            try sw.print(":{s}\n", .{h.value});
            if (i > 0) _ = try sh_writer.write(";");
            for (h.name) |char| try sh_writer.writeByte(std.ascii.toLower(char));
        }
        const signed_headers = sh_writer.buffered();

        try sw.print("\n{s}\n{s}", .{ signed_headers, UNSIGNED_PAYLOAD });

        var canonical_request_hash: [32]u8 = undefined;
        sha.final(&canonical_request_hash);

        var scope_buf: [128]u8 = undefined;
        const scope = try std.fmt.bufPrint(&scope_buf, "{s}/{s}/{s}/aws4_request", .{ date, self.region, self.service });

        const signing_key = try self.deriveSigningKey(date);

        var h_state = std.crypto.auth.hmac.sha2.HmacSha256.init(&signing_key);
        var h_writer = stdx.crypto.hmacWriter(&h_state);
        const hw = &h_writer.interface;

        try hw.print("{s}\n{s}\n{s}\n{x}", .{ ALGORITHM, timestamp, scope, &canonical_request_hash });

        var signature: [32]u8 = undefined;
        h_state.final(&signature);

        return try std.fmt.bufPrint(output_buffer, "{s} Credential={s}/{s}, SignedHeaders={s}, Signature={x}", .{
            ALGORITHM,
            access_key,
            scope,
            signed_headers,
            &signature,
        });
    }

    fn deriveSigningKey(self: AwsSigV4, date: []const u8) ![32]u8 {
        var key_buf: [128]u8 = undefined;
        const k_init = try std.fmt.bufPrint(&key_buf, "AWS4{s}", .{self.secret_key.?});

        const k_date = hmacStatic(k_init, date);
        const k_region = hmacStatic(&k_date, self.region);
        const k_service = hmacStatic(&k_region, self.service);
        return hmacStatic(&k_service, "aws4_request");
    }

    fn hmacStatic(key: []const u8, data: []const u8) [32]u8 {
        var out: [32]u8 = undefined;
        std.crypto.auth.hmac.sha2.HmacSha256.create(&out, data, key);
        return out;
    }
};

const ReadState = struct { index: usize, objects: [][]const u8 };

pub const S3 = struct {
    /// Without both keys, requests go unsigned.
    pub const Options = struct {
        access_key: ?[]const u8 = null,
        secret_key: ?[]const u8 = null,
        endpoint_url: []const u8,
        region: []const u8,
        retry: request.Retry = .{},
    };

    /// The strings of the `Options` given to `init`, owned.
    const Config = struct {
        access_key: ?[]const u8,
        secret_key: ?[]const u8,
        endpoint_url: []const u8,
        region: []const u8,
    };

    /// The SigV4 service every request is signed for.
    const auth_service = "s3";

    const Handle = struct {
        pub const Type = enum { file, directory };

        type: Type,
        uri: []const u8,
        pos: u64,
        size: u64,

        pub fn init(allocator: std.mem.Allocator, type_: Type, path: []const u8, size: u64) !Handle {
            return .{
                .type = type_,
                .uri = try allocator.dupe(u8, path),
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
    config: Config,
    governor: request.Governor,
    handles: stdx.SegmentedList(Handle, 0) = .{},
    closed_handles: std.ArrayList(u32) = .empty,
    dir_read_states: std.AutoHashMapUnmanaged(*std.Io.Dir.Reader, ReadState) = .{},
    base: VFSBase,

    pub fn init(allocator: std.mem.Allocator, inner: std.Io, http_client: *std.http.Client, options: Options) !S3 {
        const access_key: ?[]const u8 = if (options.access_key) |k| try allocator.dupe(u8, k) else null;
        errdefer if (access_key) |k| allocator.free(k);
        const secret_key: ?[]const u8 = if (options.secret_key) |k| try allocator.dupe(u8, k) else null;
        errdefer if (secret_key) |k| allocator.free(k);
        const endpoint_url = try allocator.dupe(u8, options.endpoint_url);
        errdefer allocator.free(endpoint_url);
        const region = try allocator.dupe(u8, options.region);
        errdefer allocator.free(region);
        return .{
            .allocator = allocator,
            .base = .init(inner),
            // S3 rate limiting is `503 SlowDown` as well as `429`.
            .governor = .init(inner, http_client, .{ .name = "s3", .rate_limits_with_503 = true, .retry = options.retry }),
            .config = .{
                .access_key = access_key,
                .secret_key = secret_key,
                .endpoint_url = endpoint_url,
                .region = region,
            },
        };
    }

    pub fn auto(allocator: std.mem.Allocator, inner: std.Io, http_client: *std.http.Client, environ_map: *std.process.Environ.Map) !S3 {
        const access_key = environ_map.get("AWS_ACCESS_KEY_ID");
        const secret_key = environ_map.get("AWS_SECRET_ACCESS_KEY");

        var endpoint_is_default = false;
        const endpoint = environ_map.get("AWS_ENDPOINT_URL") orelse environ_map.get("AWS_ENDPOINT_URL_S3") orelse blk: {
            endpoint_is_default = true;
            break :blk "https://s3.amazonaws.com";
        };

        var region_is_default = false;
        const region = environ_map.get("AWS_REGION") orelse environ_map.get("AWS_DEFAULT_REGION") orelse blk: {
            region_is_default = true;
            break :blk "us-east-1";
        };

        if (access_key == null or secret_key == null or endpoint_is_default or region_is_default) {
            var buf: [512]u8 = undefined;
            var writer = std.Io.Writer.fixed(&buf);

            if (access_key == null or secret_key == null) {
                try writer.writeAll("S3 initialized without full credentials (AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY). Access will be unauthenticated.");
            } else {
                try writer.writeAll("S3 initialized with credentials.");
            }

            if (endpoint_is_default) {
                try writer.print(" Using default endpoint: {s} (set AWS_ENDPOINT_URL or AWS_ENDPOINT_URL_S3).", .{endpoint});
            }

            if (region_is_default) {
                try writer.print(" Using default region: {s} (set AWS_REGION or AWS_DEFAULT_REGION).", .{region});
            }

            log.warn("{s}", .{writer.buffered()});
        }

        return init(allocator, inner, http_client, .{
            .access_key = access_key,
            .secret_key = secret_key,
            .endpoint_url = endpoint,
            .region = region,
        });
    }

    pub fn deinit(self: *S3) void {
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

        var it = self.dir_read_states.iterator();
        while (it.next()) |entry| {
            for (entry.value_ptr.objects) |obj| {
                self.allocator.free(obj);
            }
            self.allocator.free(entry.value_ptr.objects);
        }
        self.dir_read_states.deinit(self.allocator);

        if (self.config.access_key) |access_key| self.allocator.free(access_key);
        if (self.config.secret_key) |secret_key| self.allocator.free(secret_key);
        self.allocator.free(self.config.endpoint_url);
        self.allocator.free(self.config.region);
    }

    pub fn io(self: *S3) std.Io {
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

    pub fn backend(self: *S3) Backend {
        return .{
            .io = self.io(),
            .read_hints = .remote,
        };
    }

    fn openHandle(self: *S3) !struct { u32, *Handle } {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

        if (self.closed_handles.pop()) |idx| return .{ idx, self.handles.at(idx) };

        try self.closed_handles.ensureTotalCapacity(self.allocator, self.handles.len + 1);
        return .{ @intCast(self.handles.len), try self.handles.addOne(self.allocator) };
    }

    fn closeHandle(self: *S3, idx: u32) void {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        self.handles.at(idx).deinit(self.allocator);
        self.closed_handles.appendAssumeCapacity(idx);
    }

    fn getFileHandle(self: *S3, file: std.Io.File) *Handle {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        return self.handles.at(@intCast(file.handle));
    }

    fn getDirHandle(self: *S3, dir: std.Io.Dir) *Handle {
        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);
        return self.handles.at(@intCast(dir.handle));
    }

    fn resolvePath(self: *S3, dir: std.Io.Dir, sub_path: []const u8, out_buffer: []u8) ![]u8 {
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

    fn operate(userdata: ?*anyopaque, operation: std.Io.Operation) std.Io.Cancelable!std.Io.Operation.Result {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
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
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        var path_buffer: [8 * 1024]u8 = undefined;
        const path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.Dir.OpenError.SystemResources;

        var new_handle = Handle.init(self.allocator, .directory, path, 0) catch return std.Io.Dir.OpenError.Unexpected;
        errdefer new_handle.deinit(self.allocator);
        const idx, const handle = self.openHandle() catch return std.Io.Dir.OpenError.Unexpected;
        handle.* = new_handle;

        return .{ .handle = @intCast(idx) };
    }

    fn dirStat(userdata: ?*anyopaque, dir: std.Io.Dir) std.Io.Dir.StatError!std.Io.Dir.Stat {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getDirHandle(dir);

        return .{
            .inode = @intCast(@intFromPtr(handle)),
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
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        var path_buffer: [8 * 1024]u8 = undefined;
        const path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.Dir.StatFileError.SystemResources;
        const size = self.fetchSize(path) catch |err| return self.governor.openFailure(path, err);

        return .{
            .inode = 0,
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
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        var path_buffer: [8 * 1024]u8 = undefined;
        const path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.Dir.AccessError.SystemResources;
        _ = self.fetchSize(path) catch |err| return self.governor.openFailure(path, err);
    }

    fn dirOpenFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, _: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        var path_buffer: [8 * 1024]u8 = undefined;
        const path = self.resolvePath(dir, sub_path, &path_buffer) catch return std.Io.File.OpenError.SystemResources;
        const size = self.fetchSize(path) catch |err| return self.governor.openFailure(path, err);

        var new_handle = Handle.init(self.allocator, .file, path, size) catch return std.Io.File.OpenError.Unexpected;
        errdefer new_handle.deinit(self.allocator);
        const idx, const handle = self.openHandle() catch return std.Io.File.OpenError.Unexpected;
        handle.* = new_handle;

        return .{ .handle = @intCast(idx), .flags = .{ .nonblocking = false } };
    }

    fn dirClose(userdata: ?*anyopaque, dirs: []const std.Io.Dir) void {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        for (dirs) |dir| {
            self.closeHandle(@intCast(dir.handle));
        }
    }

    fn dirRead(userdata: ?*anyopaque, reader: *std.Io.Dir.Reader, entries: []std.Io.Dir.Entry) std.Io.Dir.Reader.Error!usize {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));

        if (reader.state == .finished) return 0;

        if (reader.state == .reset) {
            const prev = blk: {
                self.mutex.lockUncancelable(self.base.inner);
                defer self.mutex.unlock(self.base.inner);
                break :blk self.dir_read_states.fetchRemove(reader);
            };
            if (prev) |kv| {
                for (kv.value.objects) |obj| self.allocator.free(obj);
                self.allocator.free(kv.value.objects);
            }

            const handle = self.getDirHandle(reader.dir);
            const objects = self.listObjects(handle.uri) catch |err| switch (err) {
                error.Canceled => return error.Canceled,
                error.OutOfMemory => return error.SystemResources,
                // Logged by `exchange`.
                error.RequestFailed => return error.Unexpected,
                else => {
                    log.err("listing {s} failed: {t}", .{ handle.uri, err });
                    return error.Unexpected;
                },
            };
            errdefer {
                for (objects) |obj| self.allocator.free(obj);
                self.allocator.free(objects);
            }

            {
                self.mutex.lockUncancelable(self.base.inner);
                defer self.mutex.unlock(self.base.inner);
                self.dir_read_states.put(self.allocator, reader, .{
                    .index = 0,
                    .objects = objects,
                }) catch return std.Io.Dir.Reader.Error.Unexpected;
            }

            reader.state = if (objects.len > 0) .reading else .finished;

            if (objects.len == 0) return 0;
        }

        self.mutex.lockUncancelable(self.base.inner);
        defer self.mutex.unlock(self.base.inner);

        const state = self.dir_read_states.getPtr(reader) orelse return std.Io.Dir.Reader.Error.Unexpected;

        var count: usize = 0;
        while (count < entries.len and state.index < state.objects.len) {
            const obj_key = state.objects[state.index];
            const kind: std.Io.File.Kind = if (std.mem.endsWith(u8, obj_key, "/")) .directory else .file;

            const name = if (std.mem.lastIndexOfScalar(u8, std.mem.trimEnd(u8, obj_key, "/"), '/')) |idx|
                obj_key[idx + 1 ..]
            else
                obj_key;

            entries[count] = .{
                .name = std.mem.trimEnd(u8, name, "/"),
                .kind = kind,
                .inode = state.index,
            };
            count += 1;
            state.index += 1;
        }

        if (state.index >= state.objects.len) {
            reader.state = .finished;
        }

        return count;
    }

    fn dirRealPath(userdata: ?*anyopaque, dir: std.Io.Dir, out_buffer: []u8) std.Io.Dir.RealPathError!usize {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getDirHandle(dir);
        const path = std.fmt.bufPrint(out_buffer, "{s}", .{handle.uri}) catch return std.Io.Dir.RealPathError.SystemResources;
        return path.len;
    }

    fn dirRealPathFile(userdata: ?*anyopaque, dir: std.Io.Dir, path_name: []const u8, out_buffer: []u8) std.Io.Dir.RealPathFileError!usize {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        const real_path = self.resolvePath(dir, path_name, out_buffer) catch return std.Io.Dir.RealPathFileError.NameTooLong;
        return real_path.len;
    }

    fn fileStat(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.StatError!std.Io.File.Stat {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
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
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        return self.getFileHandle(file).size;
    }

    fn fileClose(userdata: ?*anyopaque, files: []const std.Io.File) void {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        for (files) |file| {
            self.closeHandle(@intCast(file.handle));
        }
    }

    fn fileReadPositional(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);
        return self.performRead(handle, data, offset) catch |err| self.governor.readFailure(handle.uri, offset, err);
    }

    fn fileSeekBy(userdata: ?*anyopaque, file: std.Io.File, relative_offset: i64) std.Io.File.SeekError!void {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);

        if (relative_offset >= 0) {
            handle.pos = handle.pos +| @as(u64, @intCast(relative_offset));
        } else {
            const abs_offset: u64 = @abs(relative_offset);
            if (abs_offset > handle.pos) {
                handle.pos = 0;
            } else {
                handle.pos -= abs_offset;
            }
        }
    }

    fn fileSeekTo(userdata: ?*anyopaque, file: std.Io.File, absolute_offset: u64) std.Io.File.SeekError!void {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);
        handle.pos = absolute_offset;
    }

    fn fileRealPath(userdata: ?*anyopaque, file: std.Io.File, out_buffer: []u8) std.Io.File.RealPathError!usize {
        const self: *S3 = @fieldParentPtr("base", VFSBase.as(userdata));
        const handle = self.getFileHandle(file);
        const path = std.fmt.bufPrint(out_buffer, "{s}", .{handle.uri}) catch return std.Io.File.RealPathError.SystemResources;
        return path.len;
    }

    fn getTimestamp(self: *S3, buf: []u8) ![]const u8 {
        const now_ts = std.Io.Clock.now(.real, self.base.inner);

        const now: u64 = @intCast(@divFloor(now_ts.nanoseconds, std.time.ns_per_s));
        const epoch_secs: std.time.epoch.EpochSeconds = .{ .secs = now };
        const year_day = epoch_secs.getEpochDay().calculateYearDay();
        const month_day = year_day.calculateMonthDay();
        const day_seconds = epoch_secs.getDaySeconds();

        return try std.fmt.bufPrint(buf, "{d:0>4}{d:0>2}{d:0>2}T{d:0>2}{d:0>2}{d:0>2}Z", .{
            year_day.year,
            @backingInt(month_day.month),
            month_day.day_index + 1,
            day_seconds.getHoursIntoDay(),
            day_seconds.getMinutesIntoHour(),
            day_seconds.getSecondsIntoMinute(),
        });
    }

    fn pathComponents(self: *S3, path_: []const u8) struct { []const u8, []const u8, []const u8 } {
        const endpoint = std.mem.trimEnd(u8, self.config.endpoint_url, "/");
        const path = std.mem.trim(u8, path_, "/");

        if (std.mem.findScalar(u8, path, '/')) |idx| {
            return .{ endpoint, path[0..idx], if (idx + 1 < path.len) path[idx + 1 ..] else "" };
        } else {
            return .{ endpoint, path, "" };
        }
    }

    fn s3Url(self: *S3, path: []const u8, buf: []u8) ![]const u8 {
        const endpoint, const bucket, const key = self.pathComponents(path);
        return try std.fmt.bufPrint(buf, "{s}/{s}/{s}", .{ endpoint, bucket, key });
    }

    fn listObjectsBody(self: *S3, endpoint: []const u8, bucket: []const u8, key_prefix: []const u8) ![]u8 {
        var query_buf: [4096]u8 = undefined;
        var query_writer = std.Io.Writer.fixed(&query_buf);

        try query_writer.writeAll("delimiter=");
        try std.Uri.Component.percentEncode(&query_writer, "/", s3EncodeIsValid);
        try query_writer.writeAll("&list-type=2&max-keys=1000");

        if (key_prefix.len > 0) {
            try query_writer.writeAll("&prefix=");
            try std.Uri.Component.percentEncode(&query_writer, key_prefix, s3EncodeIsValid);
            if (!std.mem.endsWith(u8, key_prefix, "/")) {
                try std.Uri.Component.percentEncode(&query_writer, "/", s3EncodeIsValid);
            }
        }

        const endpoint_uri = try std.Uri.parse(endpoint);

        var path_buf: [256]u8 = undefined;

        const uri: std.Uri = .{
            .scheme = endpoint_uri.scheme,
            .host = endpoint_uri.host,
            .port = endpoint_uri.port,
            .path = .{ .percent_encoded = try std.fmt.bufPrint(&path_buf, "/{s}", .{bucket}) },
            .query = .{ .percent_encoded = query_writer.buffered() },
            .fragment = null,
        };

        var listing: Listing = .{ .s3 = self, .uri = uri };
        var target_buffer: [256]u8 = undefined;
        return request.perform([]u8, &self.governor, .{
            .target = std.fmt.bufPrint(&target_buffer, "{s}/{s}", .{ bucket, key_prefix }) catch bucket,
            .key = request.authorityOf(uri),
        }, &listing, Listing.attempt);
    }

    /// The bucket listing, signed again on every attempt like every other
    /// S3 request (`Signature`).
    const Listing = struct {
        s3: *S3,
        uri: std.Uri,
        signature: Signature = .{},

        fn attempt(self: *Listing, current: request.Attempt) anyerror!request.Outcome([]u8) {
            return request.exchange([]u8, current, self.uri, .{
                .authorization = try self.signature.sign(self.s3, .GET, self.uri, &.{}),
                .extra_headers = &self.signature.headers,
            }, self, Listing.consume);
        }

        fn consume(self: *Listing, res: *std.http.Client.Response) anyerror![]u8 {
            const allocator = self.s3.allocator;
            return if (res.head.content_length) |content_len|
                try res.reader(&.{}).readAlloc(allocator, content_len)
            else
                // When we don't have a content length, put a reasonable limit
                try res.reader(&.{}).allocRemaining(allocator, .limited(1024 * 1024));
        }
    };

    fn listObjects(self: *S3, prefix: []const u8) ![][]const u8 {
        const endpoint, const bucket, const key_prefix = self.pathComponents(prefix);
        const body = try self.listObjectsBody(endpoint, bucket, key_prefix);
        defer self.allocator.free(body);

        return try self.parseListObjectsResponse(body, key_prefix);
    }

    fn s3EncodeIsValid(c: u8) bool {
        return switch (c) {
            'A'...'Z', 'a'...'z', '0'...'9', '-', '.', '_', '~' => true,
            else => false,
        };
    }

    fn parseListObjectsResponse(self: *S3, xml: []const u8, prefix: []const u8) ![][]const u8 {
        var results: std.ArrayListUnmanaged([]const u8) = .empty;
        errdefer {
            for (results.items) |item| self.allocator.free(item);
            results.deinit(self.allocator);
        }

        inline for (.{ "Key", "Prefix" }) |tag| {
            var pos: usize = 0;
            while (std.mem.indexOfPos(u8, xml, pos, "<" ++ tag ++ ">")) |start| {
                const v_start = start + tag.len + 2;
                const end = std.mem.indexOfPos(u8, xml, v_start, "</" ++ tag ++ ">") orelse break;
                const val = xml[v_start..end];

                // Filter out the directory itself (S3 often includes the prefix as a 0-byte key)
                const is_self = std.mem.eql(u8, std.mem.trimEnd(u8, val, "/"), std.mem.trimEnd(u8, prefix, "/"));
                if (val.len > 0 and !is_self) {
                    try results.append(self.allocator, try self.allocator.dupe(u8, val));
                }
                pos = end + tag.len + 3;
            }
        }

        return try results.toOwnedSlice(self.allocator);
    }

    fn fetchSize(self: *S3, path: []const u8) !u64 {
        var url_buf: [8 * 1024]u8 = undefined;
        const url = try self.s3Url(path, &url_buf);

        const uri = std.Uri.parse(url) catch return error.BadPathName;

        var head: SizeRequest = .{ .s3 = self, .uri = uri };
        return request.perform(u64, &self.governor, .{ .target = url, .key = request.authorityOf(uri) }, &head, SizeRequest.attempt);
    }

    /// The object's size: one signed HEAD (`ExchangeOptions.open`; S3's 403
    /// for a missing key: vfs.zig's header).
    const SizeRequest = struct {
        s3: *S3,
        uri: std.Uri,
        signature: Signature = .{},

        fn attempt(self: *SizeRequest, current: request.Attempt) anyerror!request.Outcome(u64) {
            return request.exchange(u64, current, self.uri, .{
                .method = .HEAD,
                .authorization = try self.signature.sign(self.s3, .HEAD, self.uri, &.{}),
                .extra_headers = &self.signature.headers,
                .open = true,
            }, self, SizeRequest.consume);
        }

        fn consume(_: *SizeRequest, res: *std.http.Client.Response) anyerror!u64 {
            return res.head.content_length orelse error.MissingContentLength;
        }
    };

    fn performRead(self: *S3, handle: *Handle, data: []const []u8, offset: u64) !usize {
        var url_buf: [8 * 1024]u8 = undefined;
        const url = try self.s3Url(handle.uri, &url_buf);
        var signed: SignedRequest = .{ .s3 = self, .uri = std.Uri.parse(url) catch return error.BadPathName };
        return range_read.performRangeRead(&self.governor, .{
            .request = .{ .target = url, .key = request.authorityOf(signed.uri) },
            .redirects = .forbid,
            .data = data,
            .offset = offset,
            .file_size = handle.size,
        }, &signed, SignedRequest.prepare);
    }

    /// One SigV4-signed GET. The signature covers `x-amz-date` and `Range`,
    /// so it is recomputed for every attempt.
    const SignedRequest = struct {
        s3: *S3,
        uri: std.Uri,
        signature: Signature = .{},

        fn prepare(self: *SignedRequest, _: request.Attempt, range: std.http.Header) anyerror!range_read.PreparedRequest {
            return .{
                .uri = self.uri,
                .authorization = try self.signature.sign(self.s3, .GET, self.uri, &.{range}),
                .extra_headers = &self.signature.headers,
            };
        }
    };

    /// One attempt's SigV4 headers. Every request signs each attempt anew,
    /// since the signature covers `x-amz-date`. The returned authorization
    /// and `headers` point into this storage.
    const Signature = struct {
        timestamp: [16]u8 = undefined,
        authorization: [512]u8 = undefined,
        headers: [2]std.http.Header = undefined,

        /// The authorization over `uri` and `signed_headers` beside the two
        /// headers it sets; omitted without credentials.
        fn sign(
            self: *Signature,
            s3: *S3,
            method: std.http.Method,
            uri: std.Uri,
            signed_headers: []const std.http.Header,
        ) !std.http.Client.Request.Headers.Value {
            const timestamp = try s3.getTimestamp(&self.timestamp);
            const signer: AwsSigV4 = .{
                .access_key = s3.config.access_key,
                .secret_key = s3.config.secret_key,
                .region = s3.config.region,
                .service = auth_service,
            };
            const authorization = try signer.generateAuthHeader(&self.authorization, method, uri, timestamp, signed_headers);
            self.headers = .{
                .{ .name = "x-amz-date", .value = timestamp },
                .{ .name = "x-amz-content-sha256", .value = AwsSigV4.UNSIGNED_PAYLOAD },
            };
            return if (authorization) |value| .{ .override = value } else .omit;
        }
    };
};

test "AwsSigV4 signs the HEAD, listing and Range GET that S3 sends" {
    // AWS's example keys and date. The expected signatures are botocore's
    // (S3SigV4Auth) for the same requests, with UNSIGNED-PAYLOAD as every
    // request here is sent.
    const signer: AwsSigV4 = .{
        .access_key = "AKIAIOSFODNN7EXAMPLE",
        .secret_key = "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        .region = "us-east-1",
        .service = "s3",
    };
    const timestamp = "20130524T000000Z";
    const credential = "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, ";
    var buffer: [512]u8 = undefined;

    const object = try std.Uri.parse("https://s3.amazonaws.com/examplebucket/test.txt");
    try std.testing.expectEqualStrings(
        credential ++ "SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature=d360d9545e619df15fd61e08c5b21c3e2219ee708af3b95ac439b0ee6fdf44b0",
        (try signer.generateAuthHeader(&buffer, .HEAD, object, timestamp, &.{})).?,
    );
    try std.testing.expectEqualStrings(
        credential ++ "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, Signature=f483aaef7a23c6af727aeed791410b7f43f0d696542829b6bf6edc1c7cb112c4",
        (try signer.generateAuthHeader(&buffer, .GET, object, timestamp, &.{.{ .name = "Range", .value = "bytes=0-9" }})).?,
    );
    const listing = try std.Uri.parse("https://s3.amazonaws.com/examplebucket?delimiter=%2F&list-type=2&max-keys=1000&prefix=dir%2F");
    try std.testing.expectEqualStrings(
        credential ++ "SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature=0a8491caa0b04a231c4ea74a87bde51ef60fbe69b496b206f4d07a4c9031188a",
        (try signer.generateAuthHeader(&buffer, .GET, listing, timestamp, &.{})).?,
    );
    // A custom endpoint signs its port as part of the host.
    const minio = try std.Uri.parse("http://127.0.0.1:9000/models/dir/obj.bin");
    try std.testing.expectEqualStrings(
        credential ++ "SignedHeaders=host;x-amz-content-sha256;x-amz-date, Signature=84ff2d687bd88454372c3277af863c28ca047204936b346b80bf93456d0870d4",
        (try signer.generateAuthHeader(&buffer, .HEAD, minio, timestamp, &.{})).?,
    );

    // Without both keys, requests go unsigned.
    const anonymous: AwsSigV4 = .{ .access_key = "AKIAIOSFODNN7EXAMPLE", .secret_key = null, .region = "us-east-1", .service = "s3" };
    try std.testing.expectEqual(null, try anonymous.generateAuthHeader(&buffer, .HEAD, object, timestamp, &.{}));
}

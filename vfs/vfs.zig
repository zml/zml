const std = @import("std");

const stdx = @import("stdx");

pub const File = @import("file.zig").File;
pub const GCS = @import("gcs.zig").GCS;
pub const HF = @import("hf.zig").HF;
pub const HTTP = @import("http.zig").HTTP;
pub const Magnet = @import("magnet.zig").Magnet;
pub const S3 = @import("s3.zig").S3;
pub const VFSBase = @import("base.zig").VFSBase;

const log = std.log.scoped(.@"zml/vfs");

const CWD_HANDLE: u32 = 3;

const VFS = @This();
const Handle = struct {
    handle: u32,
    backend: std.Io,
    scheme: ?[]const u8 = null,
    flags: std.Io.File.Flags = .{ .nonblocking = false },
};

allocator: std.mem.Allocator,
mutex: std.Io.Mutex = .init,

backends: std.StringHashMapUnmanaged(std.Io) = .empty,
schemes: std.ArrayList([]u8) = .empty,
handles: stdx.SegmentedList(Handle, 128) = .{},
closed_handles: std.ArrayList(u32) = .empty,

base: VFSBase,

pub fn init(allocator: std.mem.Allocator, base_io: std.Io) !VFS {
    const base: VFSBase = .{ .inner = base_io, .file_fallback_allowed = fileFallbackAllowed, .dir_fallback_allowed = dirFallbackAllowed, .batch_operate = operate };

    var handles: @FieldType(@This(), "handles") = .{};
    errdefer handles.deinit(allocator);

    try handles.append(allocator, .{ .handle = std.posix.STDIN_FILENO, .backend = base_io });
    try handles.append(allocator, .{ .handle = std.posix.STDOUT_FILENO, .backend = base_io });
    try handles.append(allocator, .{ .handle = std.posix.STDERR_FILENO, .backend = base_io });
    try handles.append(allocator, .{ .handle = CWD_HANDLE, .backend = base_io });

    return .{
        .allocator = allocator,
        .handles = handles,
        .base = base,
    };
}

pub fn deinit(self: *VFS) void {
    self.handles.deinit(self.allocator);
    self.closed_handles.deinit(self.allocator);
    self.backends.deinit(self.allocator);

    for (self.schemes.items) |scheme| self.allocator.free(scheme);
    self.schemes.deinit(self.allocator);
}

pub fn register(self: *VFS, scheme: []const u8, backend: std.Io) std.mem.Allocator.Error!void {
    self.mutex.lockUncancelable(self.base.inner);
    defer self.mutex.unlock(self.base.inner);

    const gop = try self.backends.getOrPut(self.allocator, scheme);
    if (!gop.found_existing) {
        errdefer _ = self.backends.remove(scheme);

        const s = try self.allocator.dupe(u8, scheme);
        errdefer self.allocator.free(s);

        try self.schemes.append(self.allocator, s);
        gop.key_ptr.* = s;
    }

    gop.value_ptr.* = backend;
}

pub fn unregister(self: *VFS, scheme: []const u8) bool {
    self.mutex.lockUncancelable(self.base.inner);
    defer self.mutex.unlock(self.base.inner);

    return self.backends.remove(scheme);
}

pub fn io(self: *VFS) std.Io {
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
            .fileWritePositional = fileWritePositional,
            .fileWriteFileStreaming = fileWriteFileStreaming,
            .fileWriteFilePositional = fileWriteFilePositional,
            .fileReadPositional = fileReadPositional,
            .fileSeekBy = fileSeekBy,
            .fileSeekTo = fileSeekTo,
            .fileRealPath = fileRealPath,
        }),
    };
}

fn openHandle(self: *VFS) !struct { u32, *Handle } {
    self.mutex.lockUncancelable(self.base.inner);
    defer self.mutex.unlock(self.base.inner);

    if (self.closed_handles.pop()) |idx| {
        return .{ idx, self.handles.at(idx) };
    }
    return .{ @intCast(self.handles.len), try self.handles.addOne(self.allocator) };
}

fn closeHandle(self: *VFS, idx: u32) !void {
    if (idx == CWD_HANDLE) return;

    self.mutex.lockUncancelable(self.base.inner);
    defer self.mutex.unlock(self.base.inner);

    try self.closed_handles.append(self.allocator, idx);
}

fn getFileHandle(self: *VFS, file: std.Io.File) Handle {
    self.mutex.lockUncancelable(self.base.inner);
    defer self.mutex.unlock(self.base.inner);

    return self.handles.at(@intCast(file.handle)).*;
}

fn getDirHandle(self: *VFS, dir: std.Io.Dir) Handle {
    self.mutex.lockUncancelable(self.base.inner);
    defer self.mutex.unlock(self.base.inner);

    if (std.meta.eql(dir, std.Io.Dir.cwd())) return self.handles.at(CWD_HANDLE).*;
    return self.handles.at(@intCast(dir.handle)).*;
}

fn isMagnetHandle(self: *VFS, index: usize) bool {
    self.mutex.lockUncancelable(self.base.inner);
    defer self.mutex.unlock(self.base.inner);
    if (index >= self.handles.len) return false;
    const scheme = self.handles.at(index).scheme orelse return false;
    return std.mem.eql(u8, scheme, "magnet");
}

fn fileFallbackAllowed(base: *VFSBase, file: std.Io.File) bool {
    const self: *VFS = @fieldParentPtr("base", base);
    const index = std.math.cast(usize, file.handle) orelse return true;
    return !self.isMagnetHandle(index);
}

fn dirFallbackAllowed(base: *VFSBase, dir: std.Io.Dir, path: ?[]const u8) bool {
    if (path) |value| {
        if (parseScheme(value)) |parsed| {
            if (std.mem.eql(u8, parsed.scheme, "magnet")) return false;
        }
    }
    const self: *VFS = @fieldParentPtr("base", base);
    if (std.meta.eql(dir, std.Io.Dir.cwd())) return true;
    const index = std.math.cast(usize, dir.handle) orelse return true;
    return !self.isMagnetHandle(index);
}

const LookupResult = struct {
    scheme: ?[]const u8,
    dir: std.Io.Dir,
    backend: std.Io,
};

fn parseScheme(path: []const u8) ?struct { scheme: []const u8, rest: []const u8 } {
    if (std.mem.startsWith(u8, path, "magnet:?")) return .{ .scheme = "magnet", .rest = path["magnet:".len..] };
    const sep = std.mem.indexOf(u8, path, "://") orelse return null;
    const scheme = path[0..sep];

    if (scheme.len == 0 or !std.ascii.isAlphabetic(scheme[0])) return null;

    for (scheme[1..]) |c| {
        // RFC 3986 §3.1: scheme = ALPHA *( ALPHA / DIGIT / "+" / "-" / "." )
        if (!std.ascii.isAlphanumeric(c) and c != '+' and c != '-' and c != '.') return null;
    }

    return .{ .scheme = scheme, .rest = path[sep + 3 ..] };
}

fn lookupDir(self: *VFS, dir: std.Io.Dir, sub_path: ?[]const u8) !LookupResult {
    // A scheme-qualified path (e.g. "hf://owner/model/file") is absolute: it
    // is resolved from the scheme's root regardless of `dir`. Without this,
    // opening such a path relative to an already-open dir of the same
    // backend double-prefixes the dir's path.
    if (sub_path) |sp| {
        if (parseScheme(sp)) |parsed| {
            self.mutex.lockUncancelable(self.base.inner);
            defer self.mutex.unlock(self.base.inner);

            const entry = self.backends.getEntry(parsed.scheme) orelse return error.VFSNotRegistered;

            return .{
                .scheme = entry.key_ptr.*,
                .dir = std.Io.Dir.cwd(),
                .backend = entry.value_ptr.*,
            };
        }
    }

    if (std.meta.eql(dir, std.Io.Dir.cwd())) {
        return .{ .scheme = null, .dir = dir, .backend = self.base.inner };
    } else {
        const handle = self.getDirHandle(dir);
        return .{
            .scheme = handle.scheme,
            .dir = .{ .handle = @intCast(handle.handle) },
            .backend = handle.backend,
        };
    }
}

fn stripScheme(path: []const u8) []const u8 {
    return if (parseScheme(path)) |parsed| parsed.rest else path;
}

fn operate(userdata: ?*anyopaque, operation: std.Io.Operation) std.Io.Cancelable!std.Io.Operation.Result {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    switch (operation) {
        .file_read_streaming => |o| {
            const handle = self.getFileHandle(o.file);
            return handle.backend.vtable.operate(handle.backend.userdata, .{ .file_read_streaming = .{
                .file = .{ .handle = @intCast(handle.handle), .flags = handle.flags },
                .data = o.data,
            } });
        },
        .file_write_streaming => |o| {
            const handle = self.getFileHandle(o.file);
            return handle.backend.vtable.operate(handle.backend.userdata, .{ .file_write_streaming = .{
                .file = .{ .handle = @intCast(handle.handle), .flags = handle.flags },
                .header = o.header,
                .data = o.data,
                .splat = o.splat,
            } });
        },
        .device_io_control => |op| {
            if (!fileFallbackAllowed(&self.base, op.file)) return .{ .device_io_control = -@as(i32, @backingInt(std.posix.E.NOTTY)) };
            return self.base.inner.vtable.operate(self.base.inner.userdata, operation);
        },
        .net_receive, .net_read, .net_send, .net_write => {
            return self.base.inner.vtable.operate(self.base.inner.userdata, operation);
        },
    }
}

fn dirOpenDir(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, options: std.Io.Dir.OpenOptions) std.Io.Dir.OpenError!std.Io.Dir {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, sub_path) catch |err| {
        log.err("Failed to lookup backend for opening dir '{s}' : {any}", .{ sub_path, err });
        return std.Io.Dir.OpenError.Unexpected;
    };
    const fs_dir = try resolved.backend.vtable.dirOpenDir(resolved.backend.userdata, resolved.dir, stripScheme(sub_path), options);
    errdefer fs_dir.close(resolved.backend);

    const idx, const handle = self.openHandle() catch return std.Io.Dir.OpenError.Unexpected;
    handle.* = .{
        .handle = @intCast(fs_dir.handle),
        .backend = resolved.backend,
        .scheme = resolved.scheme,
    };
    return .{ .handle = @intCast(idx) };
}

fn dirStat(userdata: ?*anyopaque, dir: std.Io.Dir) std.Io.Dir.StatError!std.Io.Dir.Stat {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, null) catch |err| {
        log.err("Failed to lookup backend for dir stat : {any}", .{err});
        return std.Io.Dir.StatError.Unexpected;
    };
    return resolved.backend.vtable.dirStat(resolved.backend.userdata, resolved.dir);
}

pub fn dirStatFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, options: std.Io.Dir.StatFileOptions) std.Io.Dir.StatFileError!std.Io.File.Stat {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, sub_path) catch |err| {
        log.err("Failed to lookup backend for dir stat file '{s}' : {any}", .{ sub_path, err });
        return std.Io.Dir.StatFileError.Unexpected;
    };
    return resolved.backend.vtable.dirStatFile(resolved.backend.userdata, resolved.dir, stripScheme(sub_path), options);
}

pub fn dirAccess(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, options: std.Io.Dir.AccessOptions) std.Io.Dir.AccessError!void {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, sub_path) catch |err| {
        log.err("Failed to lookup backend for dir access '{s}' : {any}", .{ sub_path, err });
        return std.Io.Dir.AccessError.Unexpected;
    };
    return resolved.backend.vtable.dirAccess(resolved.backend.userdata, resolved.dir, stripScheme(sub_path), options);
}

pub fn dirCreateFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, flags: std.Io.Dir.CreateFileOptions) std.Io.File.OpenError!std.Io.File {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, sub_path) catch |err| {
        log.err("Failed to lookup backend for dir create file '{s}' : {any}", .{ sub_path, err });
        return std.Io.File.OpenError.Unexpected;
    };

    const file = try resolved.backend.vtable.dirCreateFile(resolved.backend.userdata, resolved.dir, stripScheme(sub_path), flags);
    errdefer file.close(resolved.backend);
    const idx, const handle = self.openHandle() catch return std.Io.File.OpenError.Unexpected;
    handle.* = .{
        .handle = @intCast(file.handle),
        .backend = resolved.backend,
        .scheme = resolved.scheme,
        .flags = file.flags,
    };
    return .{ .handle = @intCast(idx), .flags = file.flags };
}

fn dirOpenFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, flags: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, sub_path) catch |err| {
        log.err("Failed to lookup backend for opening file '{s}' : {any}", .{ sub_path, err });
        return std.Io.File.OpenError.Unexpected;
    };
    const file = try resolved.backend.vtable.dirOpenFile(resolved.backend.userdata, resolved.dir, stripScheme(sub_path), flags);
    errdefer file.close(resolved.backend);
    const idx, const handle = self.openHandle() catch return std.Io.Dir.OpenError.Unexpected;
    handle.* = .{
        .handle = @intCast(file.handle),
        .backend = resolved.backend,
        .scheme = resolved.scheme,
        .flags = file.flags,
    };
    return .{ .handle = @intCast(idx), .flags = handle.flags };
}

fn dirClose(userdata: ?*anyopaque, dirs: []const std.Io.Dir) void {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    for (dirs) |dir| {
        const resolved = self.lookupDir(dir, null) catch |err| {
            log.err("Failed to lookup backend for closing dir : {any}", .{err});
            continue;
        };
        resolved.backend.vtable.dirClose(resolved.backend.userdata, &.{resolved.dir});
        self.closeHandle(@intCast(dir.handle)) catch unreachable;
    }
}

fn dirRead(userdata: ?*anyopaque, reader: *std.Io.Dir.Reader, entries: []std.Io.Dir.Entry) std.Io.Dir.Reader.Error!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(reader.dir, null) catch |err| {
        log.err("Failed to lookup backend for dir real path : {any}", .{err});
        return std.Io.Dir.Reader.Error.Unexpected;
    };

    const original_dir = reader.dir;
    reader.dir = resolved.dir;
    defer reader.dir = original_dir;

    return resolved.backend.vtable.dirRead(resolved.backend.userdata, reader, entries);
}

fn dirRealPath(userdata: ?*anyopaque, dir: std.Io.Dir, out_buffer: []u8) std.Io.Dir.RealPathError!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, null) catch |err| {
        log.err("Failed to lookup backend for dir real path : {any}", .{err});
        return std.Io.Dir.RealPathError.Unexpected;
    };

    if (resolved.scheme) |s| {
        const prefix = try std.fmt.bufPrint(out_buffer, "{s}://", .{s});
        const path_len = try resolved.backend.vtable.dirRealPath(resolved.backend.userdata, resolved.dir, out_buffer[prefix.len..]);
        return prefix.len + path_len;
    } else {
        return try resolved.backend.vtable.dirRealPath(resolved.backend.userdata, resolved.dir, out_buffer);
    }
}

fn dirRealPathFile(userdata: ?*anyopaque, dir: std.Io.Dir, path_name: []const u8, out_buffer: []u8) std.Io.Dir.RealPathFileError!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const resolved = self.lookupDir(dir, path_name) catch |err| {
        log.err("Failed to lookup backend for dir real path file '{s}' : {any}", .{ path_name, err });
        return std.Io.Dir.RealPathFileError.Unexpected;
    };
    const stripped = stripScheme(path_name);

    if (resolved.scheme) |s| {
        const prefix = std.fmt.bufPrint(out_buffer, "{s}://", .{s}) catch return std.Io.Dir.RealPathFileError.NameTooLong;
        const path_len = try resolved.backend.vtable.dirRealPathFile(resolved.backend.userdata, resolved.dir, stripped, out_buffer[prefix.len..]);
        return prefix.len + path_len;
    } else {
        return try resolved.backend.vtable.dirRealPathFile(resolved.backend.userdata, resolved.dir, stripped, out_buffer);
    }
}

fn fileStat(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.StatError!std.Io.File.Stat {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const handle = self.getFileHandle(file);
    return handle.backend.vtable.fileStat(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags });
}

fn fileLength(userdata: ?*anyopaque, file: std.Io.File) std.Io.File.LengthError!u64 {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const handle = self.getFileHandle(file);
    return handle.backend.vtable.fileLength(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags });
}

fn fileClose(userdata: ?*anyopaque, files: []const std.Io.File) void {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    for (files) |file| {
        const handle = self.getFileHandle(file);
        handle.backend.vtable.fileClose(handle.backend.userdata, &.{.{ .handle = @intCast(handle.handle), .flags = handle.flags }});
        self.closeHandle(@intCast(file.handle)) catch unreachable;
    }
}

fn fileWritePositional(userdata: ?*anyopaque, file: std.Io.File, header: []const u8, data: []const []const u8, splat: usize, offset: u64) std.Io.File.WritePositionalError!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const handle = self.getFileHandle(file);
    return handle.backend.vtable.fileWritePositional(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags }, header, data, splat, offset);
}

fn fileWriteFileStreaming(userdata: ?*anyopaque, file: std.Io.File, header: []const u8, reader: *std.Io.File.Reader, limit: std.Io.Limit) std.Io.File.Writer.WriteFileError!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const own_io = self.io();
    if (reader.io.userdata != own_io.userdata or reader.io.vtable != own_io.vtable) return error.Unimplemented;

    const dst_handle = self.getFileHandle(file);
    const src_handle = self.getFileHandle(reader.file);
    if (src_handle.backend.userdata != dst_handle.backend.userdata or src_handle.backend.vtable != dst_handle.backend.vtable) return error.Unimplemented;

    const original_src_io = reader.io;
    const original_src_handle = reader.file;
    reader.io = src_handle.backend;
    reader.file = .{ .handle = @intCast(src_handle.handle), .flags = src_handle.flags };
    defer {
        reader.io = original_src_io;
        reader.file = original_src_handle;
    }

    return dst_handle.backend.vtable.fileWriteFileStreaming(dst_handle.backend.userdata, .{ .handle = @intCast(dst_handle.handle), .flags = dst_handle.flags }, header, reader, limit);
}

fn fileWriteFilePositional(userdata: ?*anyopaque, file: std.Io.File, header: []const u8, reader: *std.Io.File.Reader, limit: std.Io.Limit, offset: u64) std.Io.File.WriteFilePositionalError!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const own_io = self.io();
    if (reader.io.userdata != own_io.userdata or reader.io.vtable != own_io.vtable) return error.Unimplemented;

    const dst_handle = self.getFileHandle(file);
    const src_handle = self.getFileHandle(reader.file);
    if (src_handle.backend.userdata != dst_handle.backend.userdata or src_handle.backend.vtable != dst_handle.backend.vtable) return error.Unimplemented;

    const original_src_io = reader.io;
    const original_src_handle = reader.file;
    reader.io = src_handle.backend;
    reader.file = .{ .handle = @intCast(src_handle.handle), .flags = src_handle.flags };
    defer {
        reader.io = original_src_io;
        reader.file = original_src_handle;
    }

    return dst_handle.backend.vtable.fileWriteFilePositional(dst_handle.backend.userdata, .{ .handle = @intCast(dst_handle.handle), .flags = dst_handle.flags }, header, reader, limit, offset);
}

fn fileReadPositional(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const handle = self.getFileHandle(file);
    return handle.backend.vtable.fileReadPositional(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags }, data, offset);
}

fn fileSeekBy(userdata: ?*anyopaque, file: std.Io.File, relative_offset: i64) std.Io.File.SeekError!void {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const handle = self.getFileHandle(file);
    return handle.backend.vtable.fileSeekBy(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags }, relative_offset);
}

fn fileSeekTo(userdata: ?*anyopaque, file: std.Io.File, absolute_offset: u64) std.Io.File.SeekError!void {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const handle = self.getFileHandle(file);
    return handle.backend.vtable.fileSeekTo(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags }, absolute_offset);
}

fn fileRealPath(userdata: ?*anyopaque, file: std.Io.File, out_buffer: []u8) std.Io.File.RealPathError!usize {
    const self: *VFS = @fieldParentPtr("base", VFSBase.as(userdata));
    const handle = self.getFileHandle(file);

    if (handle.scheme) |s| {
        const prefix = try std.fmt.bufPrint(out_buffer, "{s}://", .{s});
        const path_len = try handle.backend.vtable.fileRealPath(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags }, out_buffer[prefix.len..]);
        return prefix.len + path_len;
    } else {
        return try handle.backend.vtable.fileRealPath(handle.backend.userdata, .{ .handle = @intCast(handle.handle), .flags = handle.flags }, out_buffer);
    }
}

test "copy a local file through the VFS" {
    const allocator = std.testing.allocator;
    const process_io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const source_data: [8192]u8 = @splat('x');
    try tmp.dir.writeFile(process_io, .{
        .sub_path = "source",
        .data = &source_data,
    });

    var path_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path_len = try tmp.dir.realPath(process_io, &path_buffer);
    const source_uri = try std.fmt.allocPrint(allocator, "file://{s}/source", .{path_buffer[0..path_len]});
    defer allocator.free(source_uri);
    const destination_uri = try std.fmt.allocPrint(allocator, "file://{s}/destination", .{path_buffer[0..path_len]});
    defer allocator.free(destination_uri);

    var file_backend: File = .init(allocator, process_io, .{});
    defer file_backend.deinit();
    var vfs: VFS = try .init(allocator, process_io);
    defer vfs.deinit();
    try vfs.register("file", file_backend.io());

    const vfs_io = vfs.io();
    {
        var source = try std.Io.Dir.openFile(.cwd(), vfs_io, source_uri, .{});
        defer source.close(vfs_io);
        var destination = try std.Io.Dir.createFile(.cwd(), vfs_io, destination_uri, .{});
        defer destination.close(vfs_io);

        var reader: std.Io.File.Reader = .initStreaming(source, vfs_io, &.{});
        var copy_buffer: [4096]u8 align(4096) = undefined;
        var writer = destination.writer(vfs_io, &copy_buffer);
        try std.testing.expectEqual(source_data.len, try reader.interface.streamRemaining(&writer.interface));
        try writer.interface.flush();
    }

    const copied = try tmp.dir.readFileAlloc(process_io, "destination", allocator, .limited(source_data.len + 1));
    defer allocator.free(copied);
    try std.testing.expectEqualSlices(u8, &source_data, copied);
}

test stripScheme {
    try std.testing.expectEqualStrings("a:b", stripScheme("a:b"));
    try std.testing.expectEqualStrings("://foo", stripScheme("://foo"));
    try std.testing.expectEqualStrings("dir/sub://bar", stripScheme("dir/sub://bar"));
    try std.testing.expectEqualStrings("bucket/a:b", stripScheme("s3://bucket/a:b"));
}

test "dirRealPathFile strips scheme" {
    const allocator = std.testing.allocator;
    const process_io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(process_io, .{ .sub_path = "sample", .data = "" });

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(process_io, &path_buf);
    const file_uri = try std.fmt.allocPrint(allocator, "file://{s}/sample", .{path_buf[0..dir_len]});
    defer allocator.free(file_uri);

    var file_backend: File = .init(allocator, process_io, .{ .direct_io = false });
    defer file_backend.deinit();

    var vfs: VFS = try .init(allocator, process_io);
    defer vfs.deinit();
    try vfs.register("file", file_backend.io());

    var real_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const real_len = try std.Io.Dir.cwd().realPathFile(vfs.io(), file_uri, &real_buf);
    try std.testing.expectEqualStrings(file_uri, real_buf[0..real_len]);
}

test {
    _ = HF;
    _ = Magnet;
    _ = @import("gcs.zig");
    _ = @import("parallel_read.zig");
}

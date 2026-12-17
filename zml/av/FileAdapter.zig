const std = @import("std");
const mem = std.mem;
const heap = std.heap;
const Io = std.Io;

const c = @import("zml/av/ffmpeg").c;

const FileAdapter = @This();

io: std.Io,
inner: std.Io.File,
position: u64,
context: *c.AVIOContext,
maybe_error: ?anyerror,

pub const io_buffer_size = 64 * 1024;

pub const Mode = enum {
    read,
    write,
};

pub fn create(allocator: mem.Allocator, io: std.Io, file: Io.File, mode: FileAdapter.Mode) !*FileAdapter {
    const result = try allocator.create(FileAdapter);
    errdefer allocator.destroy(result);

    const ffmpeg_rw_buffer: [*]u8 = @ptrCast(c.av_malloc(io_buffer_size) orelse return error.OutOfMemory);
    errdefer c.av_free(ffmpeg_rw_buffer);

    const maybe_avio_context: ?*c.AVIOContext = c.avio_alloc_context(ffmpeg_rw_buffer, io_buffer_size, @intFromBool(mode == .write), result, &readPositionalAdapted, &writePositionalAdapted, &seek);

    result.* = .{
        .io = io,
        .inner = file,
        .position = 0,
        .context = maybe_avio_context orelse return error.OutOfMemory,
        .maybe_error = null,
    };

    return result;
}

pub fn destroy(file: *FileAdapter, allocator: mem.Allocator) void {
    if (file.context.write_flag != 0) {
        c.avio_flush(file.context);
    }

    c.av_freep(@ptrCast(&file.context.buffer));
    var maybe_context: ?*c.AVIOContext = file.context;
    c.avio_context_free(@ptrCast(&maybe_context));
    allocator.destroy(file);
}

fn readPositionalAdapted(opaque_file: ?*anyopaque, buffer: [*c]u8, size: c_int) callconv(.c) c_int {
    const file: *FileAdapter = @ptrCast(@alignCast(opaque_file));
    const read_size = file.inner.readPositional(file.io, &.{buffer[0..@intCast(size)]}, file.position) catch |err| {
        return file.fail(err);
    };

    if (read_size == 0) {
        return c.AVERROR_EOF;
    }

    file.position += read_size;
    return @intCast(read_size);
}

fn writePositionalAdapted(opaque_file: ?*anyopaque, buffer: [*c]const u8, size: c_int) callconv(.c) c_int {
    const file: *FileAdapter = @ptrCast(@alignCast(opaque_file));
    file.inner.writePositionalAll(file.io, buffer[0..@intCast(size)], file.position) catch |err| {
        return file.fail(err);
    };

    file.position += @intCast(size);

    return size;
}

fn seek(opaque_file: ?*anyopaque, offset: i64, whence: c_int) callconv(.c) i64 {
    const file: *FileAdapter = @ptrCast(@alignCast(opaque_file));

    // https://ffmpeg.org/doxygen/trunk/avio_8h.html
    // for reference AVSEEK_FORCE is a bitflag in avio, that basically instructs
    // to provide the seek functionnality by any means possible, regardless of if
    // this is stupid or slow, like reopening a file, or redownloading something etc.
    // but for now since everything will go through a file like interface, this is
    // safe to ignore at least i think so (famous last word).
    const whence_forced_mask = whence & ~@as(c_int, c.AVSEEK_FORCE);

    switch (whence_forced_mask) {
        c.SEEK_SET => {
            file.position = @intCast(offset);
        },
        c.SEEK_CUR => {
            file.position = @intCast(@as(i64, @intCast(file.position)) + offset);
        },
        c.SEEK_END => {
            const length = file.inner.length(file.io) catch |err| {
                return file.fail(err);
            };

            file.position = @intCast(@as(i64, @intCast(length)) + offset);
        },
        c.AVSEEK_SIZE => {
            const length = file.inner.length(file.io) catch |err| {
                return file.fail(err);
            };

            return @intCast(length);
        },
        else => {
            return c.AVERROR(c.EINVAL);
        },
    }

    return @intCast(file.position);
}

fn fail(file: *FileAdapter, err: anyerror) c_int {
    file.maybe_error = err;
    switch (err) {
        error.Canceled => {
            return c.AVERROR_EXIT;
        },
        else => {
            return c.AVERROR(c.EIO);
        },
    }
}

test {
    std.testing.refAllDecls(@This());
}

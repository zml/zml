const std = @import("std");

const stdx = @import("stdx");

const DataType = @import("dtype.zig").DataType;
const Shape = @import("shape.zig").Shape;
const testing = @import("testing.zig");

const log = std.log.scoped(.@"zml/safetensors");

const BYTES_HEADER = 8;

/// Maximum safetensors JSON header length in bytes (100 MB), matching the
/// official Hugging Face `safetensors` crate's `MAX_HEADER_SIZE`.
pub const max_header_size: u64 = 100_000_000;

// TODO: consider promoting this to the top level struct
// TODO: Feels like we are missing a mapping file -> tensors that would be helfpful for loading weights
/// Maps tensor names to their shape and positions in different sub files.
pub const TensorRegistry = struct {
    arena: std.heap.ArenaAllocator,

    tensors: std.StringArrayHashMapUnmanaged(Tensor),

    pub fn init(allocator: std.mem.Allocator) TensorRegistry {
        return .{
            .arena = std.heap.ArenaAllocator.init(allocator),
            .tensors = .{},
        };
    }

    pub fn deinit(self: *TensorRegistry) void {
        self.arena.deinit();
    }

    pub fn fromRepo(allocator: std.mem.Allocator, io: std.Io, repo: std.Io.Dir) !TensorRegistry {
        const file_type, const file = try resolveModelEntrypoint(io, repo);
        defer file.close(io);

        var registry: TensorRegistry = .init(allocator);
        errdefer registry.deinit();

        switch (file_type) {
            .safetensors => try registry.parseSafetensors(io, allocator, file),
            .index => try registry.parseIndexJson(io, allocator, repo, file),
            .full_index => try registry.parseFullIndexJson(io, allocator, repo, file),
            .unknown => return error.InvalidPath,
        }
        return registry;
    }

    pub fn fromPath(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !TensorRegistry {
        const file_type: FileType = .resolve(path);
        switch (file_type) {
            .safetensors => {
                // open directly
                var registry: TensorRegistry = .init(allocator);
                errdefer registry.deinit();

                const file = try std.Io.Dir.openFile(.cwd(), io, path, .{});
                defer file.close(io);

                try registry.parseSafetensors(io, allocator, file);
                return registry;
            },
            .full_index,
            .index,
            => {
                // resolve repo as parent folder then open
                const repo_path = std.fs.path.dirname(path) orelse return ModelPathResolutionError.InvalidPath;
                const repo = std.Io.Dir.openDir(.cwd(), io, repo_path, .{}) catch |e| {
                    return switch (e) {
                        error.FileNotFound => ModelPathResolutionError.FileNotFound,
                        else => ModelPathResolutionError.InvalidPath,
                    };
                };
                defer repo.close(io);

                const file = try std.Io.Dir.openFile(.cwd(), io, path, .{});
                defer file.close(io);

                var registry: TensorRegistry = .init(allocator);
                errdefer registry.deinit();

                try switch (file_type) {
                    .index => registry.parseIndexJson(io, allocator, repo, file),
                    .full_index => registry.parseFullIndexJson(io, allocator, repo, file),
                    .safetensors, .unknown => unreachable,
                };
                return registry;
            },
            .unknown => {
                // the path is possibly a folder, let's try that
                const repo = std.Io.Dir.openDir(.cwd(), io, path, .{}) catch |e| {
                    return switch (e) {
                        error.FileNotFound => ModelPathResolutionError.FileNotFound,
                        else => ModelPathResolutionError.InvalidPath,
                    };
                };
                defer repo.close(io);

                return try fromRepo(allocator, io, repo);
            },
        }
    }

    /// Registers `tensor`, its name and URI copied; a name already here is
    /// `DuplicateTensor`, logged.
    pub fn registerTensor(self: *TensorRegistry, tensor: Tensor) !void {
        const allocator = self.arena.allocator();

        const owned_name = try allocator.dupe(u8, tensor.name);
        errdefer allocator.free(owned_name);
        const owned_uri = try allocator.dupe(u8, tensor.file_uri);
        errdefer allocator.free(owned_uri);

        const owned_tensor: Tensor = .{
            .name = owned_name,
            .file_uri = owned_uri,
            .shape = tensor.shape,
            .offset = tensor.offset,
        };
        try self.tensors.ensureUnusedCapacity(allocator, 1);
        try self.putTensor(owned_tensor);
    }

    /// Adds `tensor`, whose name and URI the registry owns, in capacity
    /// reserved for it: the tensors of one file share its URI. A name
    /// already here is `DuplicateTensor`, logged.
    fn putTensor(self: *TensorRegistry, tensor: Tensor) error{DuplicateTensor}!void {
        const entry = self.tensors.getOrPutAssumeCapacity(tensor.name);
        if (entry.found_existing) {
            log.warn("Tensor {s} of {s} is already registered from {s}", .{ tensor.name, tensor.file_uri, entry.value_ptr.file_uri });
            return error.DuplicateTensor;
        }
        entry.value_ptr.* = tensor;
    }

    pub fn reader(
        self: *TensorRegistry,
        io: std.Io,
        tensor_name: []const u8,
        buffer: []u8,
    ) !TensorReader {
        const tensor = self.tensors.get(tensor_name) orelse {
            log.err("Tensor {s} not found in registry", .{tensor_name});
            return error.TensorNotFound;
        };

        return try .init(io, tensor, buffer, .{});
    }

    pub fn totalBytes(self: *TensorRegistry) u64 {
        var total: u64 = 0;

        var it = self.tensors.iterator();
        while (it.next()) |entry| {
            total += entry.value_ptr.byteSize();
        }

        return total;
    }

    /// Parse a given .safetensors file and create entries for each tensor.
    /// A header that is not an object of tensors, each with a `dtype`, a
    /// `shape` and `data_offsets` spanning exactly its bytes within the
    /// file, or whose header exceeds `max_header_size`, is
    /// `InvalidSafetensorsHeader`, and a name already registered
    /// `DuplicateTensor`, both logged.
    pub fn parseSafetensors(
        self: *TensorRegistry,
        io: std.Io,
        scratch_allocator: std.mem.Allocator,
        file: std.Io.File,
    ) !void {
        var tmp_state = std.heap.ArenaAllocator.init(scratch_allocator);
        defer tmp_state.deinit();
        const tmp_arena = tmp_state.allocator();

        var file_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
        const file_uri = file_uri_buf[0..try file.realPath(io, &file_uri_buf)];

        const header_buf = try tmp_arena.alloc(u8, 64 * 1024);
        var file_reader: std.Io.File.Reader = file.reader(io, header_buf);

        // `File.Reader` returns `ReadFailed` with its cause in `err`, which a
        // failed seek leaves unset.
        const json_header_length: u64 = file_reader.interface.takeInt(u64, .little) catch |err| switch (err) {
            error.EndOfStream => {
                log.warn("Invalid safetensors header in {s}: shorter than its {d}-byte header length", .{ file_uri, BYTES_HEADER });
                return error.InvalidSafetensorsHeader;
            },
            error.ReadFailed => return file_reader.err orelse err,
        };
        if (json_header_length > max_header_size) {
            log.warn("Invalid safetensors header in {s}: {d} bytes of header exceeds limit of {d}", .{ file_uri, json_header_length, max_header_size });
            return error.InvalidSafetensorsHeader;
        }
        // The header and every tensor's data must lie inside the file.
        const file_length = try file.length(io);
        if (json_header_length > file_length -| BYTES_HEADER) {
            log.warn("Invalid safetensors header in {s}: {d} bytes of header in a file of {d}", .{ file_uri, json_header_length, file_length });
            return error.InvalidSafetensorsHeader;
        }
        const data_start_offset = BYTES_HEADER + json_header_length;
        const json_data = try tmp_arena.alloc(u8, @intCast(json_header_length));

        file_reader.interface.readSliceAll(json_data) catch |err| switch (err) {
            error.ReadFailed => return file_reader.err orelse err,
            error.EndOfStream => {
                log.warn("Invalid safetensors header in {s}: the file ends in its {d}-byte header", .{ file_uri, json_header_length });
                return error.InvalidSafetensorsHeader;
            },
        };
        const headers = std.json.parseFromSliceLeaky(std.json.ArrayHashMap(std.json.Value), tmp_arena, json_data, .{
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => |e| return e,
            else => {
                log.warn("Invalid safetensors header in {s}: not a JSON object ({t})", .{ file_uri, err });
                return error.InvalidSafetensorsHeader;
            },
        };
        const data_len = file_length - data_start_offset;

        const self_arena = self.arena.allocator();
        const owned_file_name = try self_arena.dupe(u8, file_uri);

        try self.tensors.ensureUnusedCapacity(self_arena, headers.map.count());
        for (headers.map.keys(), headers.map.values()) |key, value| {
            // Free-form strings, which nothing reads.
            if (std.mem.eql(u8, key, "__metadata__")) continue;

            const entry = std.json.parseFromValueLeaky(HeaderEntry, tmp_arena, value, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
                error.OutOfMemory => |e| return e,
                else => {
                    log.warn("Invalid safetensors header in {s}: tensor {s} needs a string dtype, an integer shape and two unsigned data_offsets ({t})", .{ owned_file_name, key, err });
                    return error.InvalidSafetensorsHeader;
                },
            };
            const owned_name = try self_arena.dupe(u8, key);
            const tensor = try entry.tensor(.{
                .source = owned_file_name,
                .file_uri = owned_file_name,
                .name = owned_name,
                .data_start = data_start_offset,
                .data_bytes = data_len,
            });
            try self.putTensor(tensor);
        }
    }

    /// Parse a `.safetensors.index.json` and the safetensors files its
    /// `weight_map` names, each once. An index without a `weight_map` from
    /// tensor names to safe relative shard filenames is
    /// `InvalidSafetensorsHeader`, logged.
    pub fn parseIndexJson(
        self: *TensorRegistry,
        io: std.Io,
        gpa: std.mem.Allocator,
        repo: std.Io.Dir,
        index_json_file: std.Io.File,
    ) !void {
        var tmp_state: std.heap.ArenaAllocator = .init(gpa);
        defer tmp_state.deinit();
        const tmp = tmp_state.allocator();

        var index_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
        const index_uri = index_uri_buf[0..try index_json_file.realPath(io, &index_uri_buf)];

        const file_reader_buf = try tmp.alloc(u8, 64 * 1024);
        var file_reader: std.Io.File.Reader = index_json_file.reader(io, file_reader_buf);
        var json_reader: std.json.Reader = .init(tmp, &file_reader.interface);
        // `.alloc_always` copies every string out of `file_reader`'s buffer,
        // which the next refill overwrites.
        const Index = struct { weight_map: std.json.ArrayHashMap([]const u8) };
        const index = std.json.parseFromTokenSourceLeaky(Index, tmp, &json_reader, .{
            .ignore_unknown_fields = true,
            .allocate = .alloc_always,
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => |e| return e,
            error.ReadFailed => return file_reader.err orelse err,
            else => {
                log.warn("Invalid safetensors index {s}: needs a weight_map from tensor names to file names ({t})", .{ index_uri, err });
                return error.InvalidSafetensorsHeader;
            },
        };

        var safetensors_files: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (index.weight_map.map.values()) |file_name| {
            validateShardFilename(file_name) catch {
                log.warn("Invalid safetensors index {s}: unsafe shard filename {s}", .{ index_uri, file_name });
                return error.InvalidSafetensorsHeader;
            };
            try safetensors_files.put(tmp, file_name, {});
        }
        for (safetensors_files.keys()) |file_name| {
            const file = try repo.openFile(io, file_name, .{});
            defer file.close(io);
            try self.parseSafetensors(io, tmp, file);
        }
    }

    /// Parse a `.safetensors.full_index.json`, which `saveAsFullIndexJson`
    /// writes: each tensor's header entry and the file of `repo` holding it,
    /// so no safetensors header is read. An index that is not a `weight_map`
    /// of such entries with safe relative filenames, each spanning exactly its
    /// tensor's bytes, is `InvalidSafetensorsHeader`, and a name already
    /// registered `DuplicateTensor`, both logged; the files are not opened.
    pub fn parseFullIndexJson(
        self: *TensorRegistry,
        io: std.Io,
        gpa: std.mem.Allocator,
        repo: std.Io.Dir,
        index_json_file: std.Io.File,
    ) !void {
        var tmp_state: std.heap.ArenaAllocator = .init(gpa);
        defer tmp_state.deinit();
        const tmp = tmp_state.allocator();

        const self_arena = self.arena.allocator();

        var repo_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
        const repo_name = repo_uri_buf[0..try repo.realPath(io, &repo_uri_buf)];
        var index_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
        const index_uri = index_uri_buf[0..try index_json_file.realPath(io, &index_uri_buf)];

        const file_reader_buf = try tmp.alloc(u8, 64 * 1024);
        var file_reader = index_json_file.reader(io, file_reader_buf);
        var json_reader: std.json.Reader = .init(tmp, &file_reader.interface);
        // `.alloc_always` copies every string out of `file_reader`'s buffer
        // (`parseIndexJson`).
        const FullIndex = struct { weight_map: std.json.ArrayHashMap(FullIndexEntry) };
        const index = std.json.parseFromTokenSourceLeaky(FullIndex, tmp, &json_reader, .{
            .ignore_unknown_fields = true,
            .allocate = .alloc_always,
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => |e| return e,
            error.ReadFailed => return file_reader.err orelse err,
            else => {
                log.warn("Invalid safetensors full index {s}: needs a weight_map from tensor names to a filename, a dtype, a shape and two data_offsets ({t})", .{ index_uri, err });
                return error.InvalidSafetensorsHeader;
            },
        };

        var file_uris: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
        try self.tensors.ensureUnusedCapacity(self_arena, index.weight_map.map.count());
        for (index.weight_map.map.keys(), index.weight_map.map.values()) |key, entry| {
            validateShardFilename(entry.filename) catch {
                log.warn("Invalid safetensors full index {s}: unsafe shard filename {s}", .{ index_uri, entry.filename });
                return error.InvalidSafetensorsHeader;
            };
            const file_uri_entry = try file_uris.getOrPut(tmp, entry.filename);
            if (!file_uri_entry.found_existing) {
                file_uri_entry.value_ptr.* = try std.fs.path.join(self_arena, &.{ repo_name, entry.filename });
            }
            const tensor_name = try self_arena.dupe(u8, key);
            const header: HeaderEntry = .{ .dtype = entry.dtype, .shape = entry.shape, .data_offsets = entry.data_offsets };
            const tensor = try header.tensor(.{
                .source = index_uri,
                .file_uri = file_uri_entry.value_ptr.*,
                .name = tensor_name,
                .data_start = 0,
                .data_bytes = null,
            });
            try self.putTensor(tensor);
        }
    }

    pub fn saveAsFullIndexJson(
        self: *const TensorRegistry,
        io: std.Io,
        gpa: std.mem.Allocator,
        repo: std.Io.Dir,
        out: *std.Io.Writer,
    ) !void {
        var repo_uri_buf = try gpa.alloc(u8, std.fs.max_path_bytes);
        defer gpa.free(repo_uri_buf);
        const repo_name = repo_uri_buf[0..try repo.realPath(io, repo_uri_buf)];
        var total_size: u64 = 0;
        for (self.tensors.values()) |value| total_size += value.byteSize();

        try out.print(
            \\{{
            \\"metadata": {{"num_tensors":{d},"total_size":{d}}},
            \\"weight_map": {{
            \\
        , .{ self.tensors.count(), total_size });

        const n = self.tensors.count();
        for (0.., self.tensors.keys(), self.tensors.values()) |i, key, value| {
            std.debug.assert(std.mem.startsWith(u8, value.file_uri, repo_name));
            const local_name = value.file_uri[repo_name.len + 1 ..];
            const end_offset = value.offset + value.byteSize();
            const safetensors_dtype: []const u8 = dt: {
                for (safetensors_dtype_to_zml_dtype.keys(), safetensors_dtype_to_zml_dtype.values()) |st_dt, zml_dt| {
                    if (zml_dt == value.shape._dtype) break :dt st_dt;
                }
                // Note: we could bitcast to u8,
                // but reaching this panic implies the user didn't loaded this TensorRegistry
                // from a safetensors file, and manually created the dict.
                // In which case, they know what they are doing,
                // and can easily insert the bitcast themselves.
                std.debug.panic("Safetensors doesn't support data type {}", .{value.shape._dtype});
            };
            const comma = if (i + 1 == n) "" else ",";
            try out.print(
                \\  "{s}": {{"filename":"{s}","shape":{f},"data_offsets":[{d},{d}],"dtype":"{s}"}}{s}
                \\
            , .{ key, local_name, std.json.fmt(value.shape.dims(), .{ .whitespace = .minified }), value.offset, end_offset, safetensors_dtype, comma });
        }

        try out.writeAll(
            \\}
            \\}
            \\
        );
        try out.flush();
    }
};

pub const TensorReader = struct {
    tensor: Tensor,
    file: std.Io.File,
    file_reader: std.Io.File.Reader,
    alignment: ?std.mem.Alignment,
    remaining: u64,
    padding_remaining: u64,

    io: std.Io,
    interface: std.Io.Reader,

    pub const InitOpts = struct {
        alignment: ?std.mem.Alignment = null,
    };

    pub fn init(
        io: std.Io,
        tensor: Tensor,
        buffer: []u8,
        opts: InitOpts,
    ) !TensorReader {
        const file = try std.Io.Dir.openFile(.cwd(), io, tensor.file_uri, .{ .mode = .read_only });
        errdefer file.close(io);

        const offset, const padding_remaining = if (opts.alignment) |alignment| blk: {
            const aligned_offset = std.mem.alignBackward(u64, tensor.offset, alignment.toByteUnits());
            break :blk .{ aligned_offset, tensor.offset - aligned_offset };
        } else blk: {
            break :blk .{ tensor.offset, 0 };
        };

        var file_reader = file.reader(io, buffer);
        try file_reader.seekTo(offset);

        return .{
            .tensor = tensor,
            .file = file,
            .file_reader = file_reader,
            .alignment = opts.alignment,
            .remaining = tensor.byteSize(),
            .padding_remaining = padding_remaining,
            .io = io,
            .interface = .{
                .vtable = if (opts.alignment) |_| blk: {
                    break :blk &.{
                        .stream = streamAligned,
                        .discard = discardAligned,
                    };
                } else blk: {
                    break :blk &.{
                        .stream = stream,
                        .discard = discard,
                    };
                },
                .buffer = &.{},
                .seek = 0,
                .end = 0,
            },
        };
    }

    pub fn deinit(self: *TensorReader) void {
        self.file.close(self.io);
    }

    // Limit single reads to 1GB to avoid issues on macOS where pread returns
    // INT_MAX when the requested size is larger than 2GB
    const max_single_read_bytes: u64 = 1 << 30;

    fn stream(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self: *TensorReader = @fieldParentPtr("interface", r);
        if (self.remaining == 0) {
            return error.EndOfStream;
        }

        const combined_limit = limit.min(.limited64(self.remaining)).min(.limited64(max_single_read_bytes));
        const n = try self.file_reader.interface.stream(w, combined_limit);
        self.remaining -= n;
        return n;
    }

    fn discard(r: *std.Io.Reader, limit: std.Io.Limit) std.Io.Reader.Error!usize {
        const self: *TensorReader = @fieldParentPtr("interface", r);
        if (self.remaining == 0) {
            return error.EndOfStream;
        }

        const combined_limit = limit.min(.limited64(self.remaining));
        const n = try self.file_reader.interface.discard(combined_limit);
        self.remaining -= n;
        return n;
    }

    fn streamAligned(r: *std.Io.Reader, w: *std.Io.Writer, limit: std.Io.Limit) std.Io.Reader.StreamError!usize {
        const self: *TensorReader = @fieldParentPtr("interface", r);
        if (self.remaining == 0) {
            return error.EndOfStream;
        }

        const requested_bytes = @min(limit.minInt64(self.remaining), max_single_read_bytes);

        if (self.padding_remaining > 0) {
            _ = try self.file_reader.interface.discard(.limited64(self.padding_remaining));
            self.padding_remaining = 0;
        }

        const align_bytes = self.alignment.?.toByteUnits();
        const file_offset = self.file_reader.pos - std.mem.alignBackward(u64, self.file_reader.pos, align_bytes);
        const writer_addr = @intFromPtr(w.buffer.ptr) + w.end;
        const writer_offset = writer_addr - std.mem.alignBackward(usize, writer_addr, align_bytes);

        if (file_offset != writer_offset) {
            const skip = if (file_offset >= writer_offset) blk: {
                break :blk file_offset - writer_offset;
            } else blk: {
                break :blk align_bytes - writer_offset + file_offset;
            };

            w.advance(skip);
        }

        if (w.writableSliceGreedy(align_bytes)) |dest| {
            const phys_buf = dest.ptr - file_offset;
            const phys_pos = self.file_reader.pos - file_offset;
            const phys_size = std.mem.alignBackward(usize, @min(dest.len, requested_bytes) + file_offset, align_bytes);

            if (phys_size > file_offset) {
                const phys_read = self.file.readPositional(self.io, &.{phys_buf[0..phys_size]}, phys_pos) catch return error.ReadFailed;
                if (phys_read > file_offset) {
                    const bytes_read = phys_read - file_offset;
                    w.advance(bytes_read);
                    self.file_reader.pos += bytes_read;
                    self.remaining -= bytes_read;
                    return bytes_read;
                }
            }
        } else |_| {}

        const bytes_read = try self.file_reader.interface.stream(w, .limited64(requested_bytes));
        self.remaining -= bytes_read;

        return bytes_read;
    }

    fn discardAligned(r: *std.Io.Reader, limit: std.Io.Limit) std.Io.Reader.Error!usize {
        const self: *TensorReader = @fieldParentPtr("interface", r);
        if (self.remaining == 0) return 0;

        if (self.padding_remaining > 0) {
            _ = try self.file_reader.interface.discard(.limited64(self.padding_remaining));
            self.padding_remaining = 0;
        }

        const combined_limit = limit.min(.limited64(self.remaining));
        const n = try self.file_reader.interface.discard(combined_limit);
        self.remaining -= n;
        return n;
    }
};

pub const Tensor = struct {
    file_uri: []const u8,
    name: []const u8,
    shape: Shape,
    offset: u64,

    pub fn byteSize(self: Tensor) u64 {
        return self.shape.byteSize();
    }

    /// This tensor narrowed to `count` consecutive slices along its first axis, starting at
    /// `start`. The result reads the same checkpoint bytes: tensors are stored row-major, so
    /// a range of the first axis is contiguous.
    pub fn sliceFirstAxis(self: Tensor, start: i64, count: i64) Tensor {
        stdx.debug.assert(
            start >= 0 and count > 0 and start + count <= self.shape.dim(0),
            "slice {}..{} is outside the first axis of {s} {f}",
            .{ start, start + count, self.name, self.shape },
        );

        var sliced = self;
        sliced.offset += @intCast(start * self.shape.computeByteStrides().get(0));
        sliced.shape = self.shape.setDim(0, count);
        return sliced;
    }

    pub fn reader(self: Tensor, io: std.Io, buffer: []u8, opts: TensorReader.InitOpts) !TensorReader {
        return TensorReader.init(io, self, buffer, opts);
    }

    /// Reads the whole tensor into `buffer`, which must hold exactly its
    /// bytes. Opens `file_uri` through `io` for the call, failing as that
    /// io's open does; a file that ends inside the tensor is
    /// `UnexpectedEndOfFile`.
    pub fn read(self: Tensor, io: std.Io, buffer: []u8) !void {
        if (buffer.len != self.byteSize()) std.debug.panic(
            "Tensor.read: {s} holds {d} bytes, the buffer {d}",
            .{ self.name, self.byteSize(), buffer.len },
        );
        const file = try std.Io.Dir.openFile(.cwd(), io, self.file_uri, .{ .mode = .read_only });
        defer file.close(io);
        return self.readRange(io, file, buffer, 0);
    }

    pub const RangeError = std.Io.File.ReadPositionalError || error{UnexpectedEndOfFile};

    /// Reads `buffer.len` bytes of the tensor from `tensor_offset`, relative
    /// to its data, out of `file`, which the caller opened at `file_uri`. The
    /// range must lie within the tensor; a file that ends inside it is
    /// `UnexpectedEndOfFile`. The reads are positional, so concurrent calls
    /// may share one file.
    pub fn readRange(self: Tensor, io: std.Io, file: std.Io.File, buffer: []u8, tensor_offset: u64) RangeError!void {
        const tensor_size = self.byteSize();
        if (tensor_offset > tensor_size or buffer.len > tensor_size - tensor_offset) {
            std.debug.panic(
                "Tensor.readRange: {d} bytes at {d} leave {s}, {d} bytes",
                .{ buffer.len, tensor_offset, self.name, tensor_size },
            );
        }
        if (buffer.len == 0) return;
        // A parsed entry ends inside its file; a hand-built one may end past u64.
        _ = std.math.add(u64, self.offset, tensor_offset + buffer.len) catch std.debug.panic(
            "Tensor.readRange: {s} at file offset {d} (range {d}..{d}) ends past u64",
            .{ self.name, self.offset, tensor_offset, tensor_offset + buffer.len },
        );
        const file_offset = self.offset + tensor_offset;
        if (try file.readPositionalAll(io, buffer, file_offset) != buffer.len) return error.UnexpectedEndOfFile;
    }

    pub fn format(self: Tensor, writer: *std.Io.Writer) !void {
        try writer.print("Tensor(name={s} shape={f} size={d}, offset={d}, file_uri={s})", .{
            self.name,
            self.shape,
            self.byteSize(),
            self.offset,
            self.file_uri,
        });
    }
};

/// Refuses a shard filename from an index that is empty, contains NUL or `\`,
/// is absolute, escapes its directory with a `..` component, or carries a
/// `://` URI scheme (which a VFS would dispatch outside the checkpoint repo).
fn validateShardFilename(name: []const u8) error{InvalidSafetensorsHeader}!void {
    if (name.len == 0 or name[0] == '/' or
        std.mem.indexOfScalar(u8, name, 0) != null or
        std.mem.indexOfScalar(u8, name, '\\') != null or
        std.mem.indexOf(u8, name, "://") != null)
    {
        return error.InvalidSafetensorsHeader;
    }
    var components = std.mem.splitScalar(u8, name, '/');
    while (components.next()) |component| {
        if (std.mem.eql(u8, component, "..")) return error.InvalidSafetensorsHeader;
    }
}

/// A tensor's entry in a safetensors header: its `data_offsets` are
/// `[start, end)` from where its file's data starts.
const HeaderEntry = struct {
    dtype: []const u8,
    shape: []const i64,
    data_offsets: [2]u64,

    /// The tensor `at.name` this entry describes in `at.file_uri`. More dims
    /// than zml supports are `TooManyDimensions`, a dtype it does not support
    /// `UnsupportedDataType`, and `data_offsets` that do not span exactly the
    /// bytes of its shape within the data `InvalidSafetensorsHeader`, all
    /// logged.
    fn tensor(self: HeaderEntry, at: struct {
        /// The file or index a log names.
        source: []const u8,
        file_uri: []const u8,
        name: []const u8,
        /// What `data_offsets` count from: where the file's data starts, or
        /// 0 for a full index, whose offsets are from the start of the file.
        data_start: u64,
        /// The file's data bytes; null for a full index, whose files are not
        /// opened.
        data_bytes: ?u64,
    }) !Tensor {
        if (self.shape.len > Shape.MAX_RANK) {
            log.warn("Cannot load {s}: tensor {s} has {d} dims, more than {d}", .{
                at.source, at.name, self.shape.len, Shape.MAX_RANK,
            });
            return error.TooManyDimensions;
        }
        const dtype = stringToDtype(self.dtype) orelse {
            log.warn("Cannot load {s}: tensor {s} has dtype {s}, which zml does not support", .{
                at.source, at.name, self.dtype,
            });
            return error.UnsupportedDataType;
        };

        const start, const end = self.data_offsets;
        const byte_size = checkedByteSize(self.shape, dtype);
        const data_end = at.data_bytes orelse std.math.maxInt(u64);
        if (byte_size == null or start > end or end > data_end or end - start != byte_size.?) {
            const invalid = "Invalid safetensors header in {s}: tensor {s} has data_offsets " ++
                "[{d},{d}], which must span the bytes of its {s} shape {any}";
            if (at.data_bytes) |len| {
                log.warn(invalid ++ " within the file's {d} data bytes", .{
                    at.source, at.name, start, end, self.dtype, self.shape, len,
                });
            } else {
                log.warn(invalid, .{ at.source, at.name, start, end, self.dtype, self.shape });
            }
            return error.InvalidSafetensorsHeader;
        }
        return .{
            .file_uri = at.file_uri,
            .name = at.name,
            .shape = .init(self.shape, dtype),
            .offset = at.data_start + start,
        };
    }
};

/// A tensor's entry in a full index: its header entry, with `data_offsets`
/// from the start of the file `filename` names.
const FullIndexEntry = struct {
    filename: []const u8,
    dtype: []const u8,
    shape: []const i64,
    data_offsets: [2]u64,
};

/// The bytes of `dims` of `dtype`, as `Shape.byteSize` counts them, or null
/// on a negative dim or a bit count past u64.
fn checkedByteSize(dims: []const i64, dtype: DataType) ?u64 {
    var bits: u64 = dtype.bitSizeOf();
    for (dims) |d| bits = std.math.mul(u64, bits, std.math.cast(u64, d) orelse return null) catch return null;
    return std.math.divCeil(u64, bits, 8) catch unreachable;
}

test "Tensor.readRange reads tensor-relative ranges within the tensor and its file" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try tmp.dir.createFile(io, "tensor.bin", .{ .read = true });
    defer file.close(io);
    try file.writePositionalAll(io, "prefix0123456789", 0);

    var tensor: Tensor = .{
        .file_uri = "unused",
        .name = "tensor",
        .shape = .init(.{10}, .u8),
        .offset = "prefix".len,
    };
    var middle: [4]u8 = undefined;
    try tensor.readRange(io, file, &middle, 3);
    try std.testing.expectEqualStrings("3456", &middle);

    var empty: [0]u8 = .{};
    try tensor.readRange(io, file, &empty, 10);

    // A file that ends inside the tensor.
    tensor.shape = .init(.{12}, .u8);
    var tail: [3]u8 = undefined;
    try std.testing.expectError(error.UnexpectedEndOfFile, tensor.readRange(io, file, &tail, 9));
}

test "Tensor.read reads the whole tensor from its file" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const file = try tmp.dir.createFile(io, "tensor.bin", .{ .read = true });
    try file.writePositionalAll(io, "prefix0123456789", 0);

    var path_buffer: [1024]u8 = undefined;
    const path_len = try file.realPath(io, &path_buffer);
    file.close(io);

    const tensor: Tensor = .{
        .file_uri = path_buffer[0..path_len],
        .name = "tensor",
        .shape = .init(.{10}, .u8),
        .offset = "prefix".len,
    };
    var whole: [10]u8 = undefined;
    try tensor.read(io, &whole);
    try std.testing.expectEqualStrings("0123456789", &whole);
}

test "validateShardFilename rejects traversal, absolute paths, schemes, NUL, and backslashes" {
    const valid = [_][]const u8{
        "model.safetensors",
        "model-00001-of-00004.safetensors",
        "shards/layer_0.safetensors",
        "model..v2.safetensors",
    };
    for (valid) |name| try validateShardFilename(name);

    const invalid = [_][]const u8{
        "",
        "/etc/passwd",
        "\\etc\\passwd",
        "sub\\shard.safetensors",
        "..",
        "../secret.safetensors",
        "sub/../../secret.safetensors",
        "sub/..",
        "a\x00b.safetensors",
        "file:///etc/passwd",
        "https://example.com/model.safetensors",
        "://relative",
    };
    for (invalid) |name| try std.testing.expectError(error.InvalidSafetensorsHeader, validateShardFilename(name));
}

test "parseSafetensors rejects a malformed header, oversized header, bad offsets, or duplicate name" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const max = "18446744073709551615";
    // One U8 tensor over the file's 4 data bytes. `header` overrides the
    // whole header, `header_len` the header's length field.
    const cases = [_]struct { offsets: []const u8 = "[0,4]", shape: []const u8 = "[4]", header: ?[]const u8 = null, header_len: ?u64 = null, valid: bool = false }{
        .{ .valid = true },
        .{ .offsets = "[4,0]" },
        .{ .offsets = "[0,3]" },
        .{ .offsets = "[0,5]" },
        .{ .offsets = "[-4,4]" },
        .{ .offsets = "[0," ++ max ++ "]" },
        .{ .offsets = "[" ++ max ++ "," ++ max ++ "]" },
        .{ .offsets = "[0,18446744073709551616]" },
        .{ .offsets = "[0]" },
        .{ .shape = "[-4]" },
        .{ .shape = "[4294967296,4294967296]" },
        .{ .header = "{\"x\":{\"dtype\":\"U8\",\"shape\":[4]}}" },
        .{ .header = "{\"x\":{\"dtype\":\"U8\",\"shape\":4,\"data_offsets\":[0,4]}}" },
        .{ .header = "{\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},\"x\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]}}" },
        .{ .header = "[]" },
        .{ .header = "{\"x\":" },
        .{ .header_len = 1 << 20 },
        .{ .header_len = max_header_size + 1 },
        .{ .header_len = std.math.maxInt(u64) },
    };
    for (cases, 0..) |case, index| {
        var header_buffer: [128]u8 = undefined;
        const header = case.header orelse try std.fmt.bufPrint(&header_buffer, "{{\"x\":{{\"dtype\":\"U8\",\"shape\":{s},\"data_offsets\":{s}}}}}", .{ case.shape, case.offsets });
        var name_buffer: [32]u8 = undefined;
        const file = try tmp.dir.createFile(io, try std.fmt.bufPrint(&name_buffer, "{d}.safetensors", .{index}), .{ .read = true });
        defer file.close(io);
        var length: [BYTES_HEADER]u8 = undefined;
        std.mem.writeInt(u64, &length, case.header_len orelse header.len, .little);
        try file.writePositionalAll(io, &length, 0);
        try file.writePositionalAll(io, header, length.len);
        try file.writePositionalAll(io, &.{ 1, 2, 3, 4 }, length.len + header.len);

        var registry: TensorRegistry = .init(allocator);
        defer registry.deinit();
        const result = registry.parseSafetensors(io, allocator, file);
        if (case.valid) {
            try result;
            try std.testing.expectEqual(@as(u64, BYTES_HEADER + header.len), registry.tensors.get("x").?.offset);
            // A name already registered, as one repeated across a checkpoint's shards.
            try std.testing.expectError(error.DuplicateTensor, registry.parseSafetensors(io, allocator, file));
        } else {
            try std.testing.expectError(error.InvalidSafetensorsHeader, result);
        }
    }
}

test "parsing refuses a short file, malformed index, or unsafe shard filename" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const files = [_]struct { []const u8, []const u8 }{
        .{ "short.safetensors", &.{ 1, 2, 3 } },
        .{ "list.safetensors.index.json", "[]" },
        .{ "unmapped.safetensors.index.json", "{\"metadata\":{\"total_size\":4}}" },
        .{ "unnamed.safetensors.index.json", "{\"weight_map\":{\"w\":4}}" },
        .{ "traversal.safetensors.index.json", "{\"weight_map\":{\"w\":\"../escape.safetensors\"}}" },
        .{ "scheme.safetensors.index.json", "{\"weight_map\":{\"w\":\"file:///etc/passwd\"}}" },
        .{ "list.safetensors.full_index.json", "[]" },
        .{ "unmapped.safetensors.full_index.json", "{\"metadata\":{\"total_size\":4}}" },
        .{ "named.safetensors.full_index.json", "{\"weight_map\":{\"w\":\"a.safetensors\"}}" },
        .{ "unspanned.safetensors.full_index.json", "{\"weight_map\":{\"w\":{\"filename\":\"a.safetensors\",\"shape\":[4],\"data_offsets\":[8,11],\"dtype\":\"U8\"}}}" },
        .{ "traversal.safetensors.full_index.json", "{\"weight_map\":{\"w\":{\"filename\":\"../escape.safetensors\",\"shape\":[4],\"data_offsets\":[8,12],\"dtype\":\"U8\"}}}" },
        .{ "scheme.safetensors.full_index.json", "{\"weight_map\":{\"w\":{\"filename\":\"https://attacker/x.safetensors\",\"shape\":[4],\"data_offsets\":[8,12],\"dtype\":\"U8\"}}}" },
    };
    for (files) |file| {
        const name, const data = file;
        try tmp.dir.writeFile(io, .{ .sub_path = name, .data = data });
        const model = try tmp.dir.openFile(io, name, .{});
        defer model.close(io);
        var registry: TensorRegistry = .init(allocator);
        defer registry.deinit();
        const result = if (std.mem.endsWith(u8, name, ".full_index.json"))
            registry.parseFullIndexJson(io, allocator, tmp.dir, model)
        else if (std.mem.endsWith(u8, name, ".index.json"))
            registry.parseIndexJson(io, allocator, tmp.dir, model)
        else
            registry.parseSafetensors(io, allocator, model);
        try std.testing.expectError(error.InvalidSafetensorsHeader, result);
    }
}

test "fromRepo reads every file an index longer than its read buffer names" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    // About 90 KiB of weight map, read through a 64 KiB buffer: file names
    // straddle refills.
    const shards = 16;
    const tensors_per_shard = 64;
    var index: std.Io.Writer.Allocating = .init(scratch);
    try index.writer.writeAll("{\"metadata\":{\"total_size\":1024},\"weight_map\":{");
    for (0..shards) |shard| {
        const file_name = try std.fmt.allocPrint(scratch, "model-{d:0>5}-of-{d:0>5}.safetensors", .{ shard + 1, shards });
        var tensors: [tensors_per_shard]testing.TensorBytes = undefined;
        for (&tensors, 0..) |*tensor, expert| {
            const name = try std.fmt.allocPrint(scratch, "model.layers.{d}.mlp.experts.{d}.down_proj.weight", .{ shard, expert });
            tensor.* = .{ .name = name, .dtype = "U8", .dims = &.{1}, .bytes = &.{0} };
            try index.writer.print("{s}\"{s}\":\"{s}\"", .{ if (shard + expert == 0) "" else ",", name, file_name });
        }
        try testing.writeSafetensorsFile(allocator, io, tmp.dir, file_name, &tensors);
    }
    try index.writer.writeAll("}}");
    try std.testing.expect(index.written().len > 64 * 1024);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = index.written() });

    var registry: TensorRegistry = try .fromRepo(allocator, io, tmp.dir);
    defer registry.deinit();
    // Each file holds its own tensors: a misread file name would lose some.
    try std.testing.expectEqual(@as(usize, shards * tensors_per_shard), registry.tensors.count());
}

test "a full index reads back the tensors saveAsFullIndexJson writes" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "a.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 1, 2, 3, 4 } },
        .{ .name = "x", .dtype = "U16", .dims = &.{ 1, 2 }, .bytes = &.{ 5, 6, 7, 8 } },
    });
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "b.safetensors", &.{
        .{ .name = "y", .dtype = "BF16", .dims = &.{1}, .bytes = &.{ 9, 10 } },
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"a.safetensors\",\"x\":\"a.safetensors\",\"y\":\"b.safetensors\"}}" });

    var headers: TensorRegistry = try .fromRepo(allocator, io, tmp.dir);
    defer headers.deinit();
    var full_index: std.Io.Writer.Allocating = .init(allocator);
    defer full_index.deinit();
    try headers.saveAsFullIndexJson(io, allocator, tmp.dir, &full_index.writer);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.full_index.json", .data = full_index.written() });

    // The full index comes first.
    var indexed: TensorRegistry = try .fromRepo(allocator, io, tmp.dir);
    defer indexed.deinit();
    try std.testing.expectEqual(headers.tensors.count(), indexed.tensors.count());
    for (headers.tensors.values()) |expected| {
        const tensor = indexed.tensors.get(expected.name).?;
        try std.testing.expectEqualStrings(expected.name, tensor.name);
        try std.testing.expectEqualStrings(expected.file_uri, tensor.file_uri);
        try std.testing.expect(expected.shape.eql(tensor.shape) and expected.shape.dtype() == tensor.shape.dtype());
        try std.testing.expectEqual(expected.offset, tensor.offset);
    }
}

pub const FileType = enum {
    full_index,
    index,
    safetensors,
    unknown,

    pub fn resolve(path: []const u8) FileType {
        if (std.mem.endsWith(u8, path, ".safetensors.index.json")) {
            return .index;
        } else if (std.mem.endsWith(u8, path, ".safetensors.full_index.json")) {
            return .full_index;
        } else if (std.mem.endsWith(u8, path, ".safetensors")) {
            return .safetensors;
        } else {
            return .unknown;
        }
    }
};

pub const ModelPathResolutionError = error{
    FileNotFound,
    InvalidPath,
} || std.mem.Allocator.Error;

pub fn resolveModelRepo(io: std.Io, path: []const u8) ModelPathResolutionError!std.Io.Dir {
    switch (FileType.resolve(path)) {
        .full_index, .index, .safetensors => {
            // The path is a file, let's open it's folder
            const dir_path = std.fs.path.dirname(path) orelse return ModelPathResolutionError.InvalidPath;

            const dir = std.Io.Dir.openDir(.cwd(), io, dir_path, .{}) catch |e| {
                return switch (e) {
                    error.FileNotFound => ModelPathResolutionError.FileNotFound,
                    else => ModelPathResolutionError.InvalidPath,
                };
            };

            return dir;
        },
        .unknown => {
            // The path is probably a directory, let's try to open it as such
            const dir = std.Io.Dir.openDir(.cwd(), io, path, .{}) catch |e| {
                return switch (e) {
                    error.FileNotFound => ModelPathResolutionError.FileNotFound,
                    else => ModelPathResolutionError.InvalidPath,
                };
            };
            return dir;
        },
    }
}

pub fn resolveModelEntrypoint(io: std.Io, repo: std.Io.Dir) ModelPathResolutionError!struct { FileType, std.Io.File } {
    const default_entrypoints: []const struct { FileType, []const u8 } = &.{
        .{ .full_index, "model.safetensors.full_index.json" },
        .{ .full_index, "consolidated.safetensors.full_index.json" },
        .{ .index, "model.safetensors.index.json" },
        .{ .index, "consolidated.safetensors.index.json" },
        .{ .safetensors, "model.safetensors" },
        .{ .safetensors, "consolidated.safetensors" },
    };

    for (default_entrypoints) |entrypoint| {
        const file_type, const file_name = entrypoint;
        const file = repo.openFile(io, file_name, .{ .mode = .read_only }) catch continue;

        return .{ file_type, file };
    }

    return error.FileNotFound;
}

const safetensors_dtype_to_zml_dtype = std.StaticStringMap(DataType).initComptime(.{
    .{ "F64", .f64 },
    .{ "F32", .f32 },
    .{ "F16", .f16 },
    .{ "BF16", .bf16 },
    .{ "F8_E8M0", .f8e8m0 },
    .{ "F8_E4M3", .f8e4m3fn },
    .{ "F4_E2M1", .f4e2m1 },
    .{ "I64", .i64 },
    .{ "I32", .i32 },
    .{ "I16", .i16 },
    .{ "I8", .i8 },
    .{ "U64", .u64 },
    .{ "U32", .u32 },
    .{ "U16", .u16 },
    .{ "U8", .u8 },
    .{ "BOOL", .bool },
});

fn stringToDtype(safetensor_dtype: []const u8) ?DataType {
    return safetensors_dtype_to_zml_dtype.get(safetensor_dtype);
}

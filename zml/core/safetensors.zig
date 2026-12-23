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

/// A checkpoint tensor: its name, its shape, and where its bytes are, at
/// `offset` of the file `file_uri` names. The URI is what the io that read
/// the header resolved, a VFS URI under a VFS, so read the tensor through
/// an io that resolves it alike. A registry's entries own nothing; the
/// registry owns their strings.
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

/// The tensors of one or more checkpoints by name, read from their
/// safetensors headers or full index; no tensor data is read. It owns
/// every name and URI.
pub const TensorRegistry = struct {
    arena: std.heap.ArenaAllocator,

    tensors: std.StringArrayHashMapUnmanaged(Tensor),

    _consumed: bool = false,

    /// An empty registry.
    pub fn init(allocator: std.mem.Allocator) TensorRegistry {
        return .{
            .arena = std.heap.ArenaAllocator.init(allocator),
            .tensors = .{},
        };
    }

    /// The checkpoint in `repo`, read from its entrypoint
    /// (`resolveModelEntrypoint`): a full index, an index and the files it
    /// lists, or a safetensors file. `repo` stays the caller's to close.
    pub fn fromRepo(
        allocator: std.mem.Allocator,
        io: std.Io,
        repo: std.Io.Dir,
    ) !TensorRegistry {
        const entrypoint, const kind, _ = resolveModelEntrypoint(io, repo) catch |err|
            return entrypointFailure(io, repo, err);
        defer entrypoint.close(io);

        var registry: TensorRegistry = .init(allocator);
        errdefer registry.deinit();
        try addCheckpoint(io, &registry, repo, entrypoint, kind, "");
        return registry;
    }

    /// The checkpoint at `path`, read through `io`: a `.safetensors` file,
    /// a `.safetensors.index.json` and the files it lists, a
    /// `.safetensors.full_index.json`, or a directory, read as `fromRepo`
    /// reads it. A relative path is from the cwd; under a VFS, `path` may be
    /// a remote URI. A missing path or entrypoint is `FileNotFound`, a
    /// denied directory or entrypoint `PermissionDenied`; a file opened by
    /// name, the one given or one an index lists, fails as `io`'s open does
    /// (a denied local file is `AccessDenied`). Non-canceled open failures
    /// are logged at `warn`. A malformed header or unsafe shard filename is
    /// `InvalidSafetensorsHeader`, and a repeated tensor name
    /// `DuplicateTensor`, both logged.
    pub fn fromPath(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
    ) !TensorRegistry {
        const repo_path, const file_kind = locateCheckpoint(path);
        var repo = resolveModelRepo(io, repo_path) catch |err| {
            if (err == error.FileNotFound or err == error.PermissionDenied) {
                log.warn("Cannot open model directory {s}: {t}", .{ repo_path, err });
            }
            return err;
        };
        defer repo.close(io);
        const kind = file_kind orelse return fromRepo(allocator, io, repo);

        // `repo` is the file's directory: the file opens by its base name.
        const entrypoint = repo.openFile(io, std.fs.path.basename(path), .{ .mode = .read_only }) catch |err| {
            if (err != error.Canceled) {
                log.warn("Cannot open checkpoint file {s}: {t}", .{ path, err });
            }
            return err;
        };
        defer entrypoint.close(io);

        var registry: TensorRegistry = .init(allocator);
        errdefer registry.deinit();
        try addCheckpoint(io, &registry, repo, entrypoint, kind, "");
        return registry;
    }

    /// Adds every tensor of the checkpoint in `repo`, read as `fromRepo`
    /// reads it, under `name` and a dot: `View.withPrefix(name)` reaches
    /// them. `name` must be non-empty and must not end with `'.'`.
    ///
    /// Unlike `addFile`, `addRepo` enforces exclusive checkpoint ownership of
    /// its prefix: adding under a `name` that any tensor already here is
    /// named under fails with `error.DuplicateTensor`, logged, before
    /// anything is read. `repo` stays the caller's to close.
    pub fn addRepo(self: *TensorRegistry, io: std.Io, repo: std.Io.Dir, name: []const u8) !void {
        self.assertNotConsumed("addRepo");
        validatePrefixName(name) catch std.debug.panic(
            "TensorRegistry.addRepo prefix name must be non-empty and not end with '.', got \"{s}\"",
            .{name},
        );
        const prefix = try std.mem.concat(self.arena.child_allocator, u8, &.{ name, "." });
        defer self.arena.child_allocator.free(prefix);
        // A checkpoint added beside another owns its prefix: no tensor already
        // here may be named under it.
        for (self.tensors.keys()) |key| {
            if (std.mem.startsWith(u8, key, prefix)) {
                log.warn("Cannot add a checkpoint under {s}: tensor {s} is already named under it", .{ name, key });
                return error.DuplicateTensor;
            }
        }
        const entrypoint, const kind, _ = resolveModelEntrypoint(io, repo) catch |err|
            return entrypointFailure(io, repo, err);
        defer entrypoint.close(io);
        try addCheckpoint(io, self, repo, entrypoint, kind, prefix);
    }

    /// Adds the tensors of a single `.safetensors` `file` to the registry.
    /// When `name` is `null`, tensors are registered under their header keys;
    /// otherwise `name` must be non-empty (and must not end with `'.'`) and
    /// each tensor is registered under `name ++ "." ++ key`.
    ///
    /// Unlike `addRepo`, `addFile` permits registering multiple disjoint
    /// files under the same `name` prefix; duplicate tensor names are still
    /// rejected per tensor with `error.DuplicateTensor`. `file` stays the
    /// caller's to close.
    pub fn addFile(self: *TensorRegistry, io: std.Io, file: std.Io.File, name: ?[]const u8) !void {
        self.assertNotConsumed("addFile");
        if (name) |prefix_name| {
            validatePrefixName(prefix_name) catch std.debug.panic(
                "TensorRegistry.addFile prefix name must be non-empty and not end with '.', got \"{s}\"",
                .{prefix_name},
            );
            const prefix = try std.mem.concat(self.arena.child_allocator, u8, &.{ prefix_name, "." });
            defer self.arena.child_allocator.free(prefix);
            return parseSafetensors(io, self, file, prefix);
        }
        return parseSafetensors(io, self, file, "");
    }

    /// Whether ownership of this registry has been moved via `take`.
    pub fn isConsumed(self: *const TensorRegistry) bool {
        return self._consumed;
    }

    fn checkNotConsumed(self: *const TensorRegistry) error{AlreadyConsumed}!void {
        if (self._consumed) return error.AlreadyConsumed;
    }

    fn assertNotConsumed(self: *const TensorRegistry, comptime method: []const u8) void {
        self.checkNotConsumed() catch std.debug.panic(
            "TensorRegistry.{s} called after ownership was moved by take()",
            .{method},
        );
    }

    /// Moves ownership of this registry's arena and tensor map to the caller.
    /// The returned registry owns the allocations (`_consumed == false`), and
    /// `self` is left in a consumed empty state whose `deinit` is a safe
    /// no-op. Calling `take` again or using `self` afterwards panics in all
    /// build modes.
    pub fn take(self: *TensorRegistry) TensorRegistry {
        self.assertNotConsumed("take");
        const moved = self.*;
        self.* = .{
            .arena = .init(moved.arena.child_allocator),
            .tensors = .empty,
            ._consumed = true,
        };
        return moved;
    }

    /// Frees every entry, its name and URI. Safe to call as a no-op after
    /// ownership has been moved via `take`.
    pub fn deinit(self: *TensorRegistry) void {
        if (self._consumed) return;
        self.arena.deinit();
    }

    /// Registers `tensor`, its name and URI copied; a name already here is
    /// `DuplicateTensor`, logged.
    pub fn registerTensor(self: *TensorRegistry, tensor: Tensor) !void {
        self.assertNotConsumed("registerTensor");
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
        self.assertNotConsumed("reader");
        const tensor = self.tensors.get(tensor_name) orelse {
            log.err("Tensor {s} not found in registry", .{tensor_name});
            return error.TensorNotFound;
        };

        return try .init(io, tensor, buffer, .{});
    }

    pub fn totalBytes(self: *TensorRegistry) u64 {
        self.assertNotConsumed("totalBytes");
        var total: u64 = 0;

        var it = self.tensors.iterator();
        while (it.next()) |entry| {
            total += entry.value_ptr.byteSize();
        }

        return total;
    }

    pub fn saveAsFullIndexJson(
        self: *const TensorRegistry,
        io: std.Io,
        gpa: std.mem.Allocator,
        repo: std.Io.Dir,
        out: *std.Io.Writer,
    ) !void {
        self.assertNotConsumed("saveAsFullIndexJson");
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

/// What a checkpoint's entrypoint is: a full index of its tensors' header
/// entries, an index of the safetensors files holding its tensors, or the
/// one file holding them.
const EntrypointKind = enum { full_index, index, safetensors };

/// Where the checkpoint at `path` is (`TensorRegistry.fromPath`): its
/// directory, and the kind of the file `path` names there, or null when
/// `path` names the directory itself.
fn locateCheckpoint(path: []const u8) struct { []const u8, ?EntrypointKind } {
    const kind: ?EntrypointKind = if (std.mem.endsWith(u8, path, ".safetensors.full_index.json"))
        .full_index
    else if (std.mem.endsWith(u8, path, ".safetensors.index.json"))
        .index
    else if (std.mem.endsWith(u8, path, ".safetensors"))
        .safetensors
    else
        null;
    return .{ if (kind == null) path else std.fs.path.dirname(path) orelse ".", kind };
}

/// Adds the tensors of the checkpoint whose entrypoint is open in `repo` to
/// `registry` under `prefix`. An index's files are read from `repo`.
fn addCheckpoint(
    io: std.Io,
    registry: *TensorRegistry,
    repo: std.Io.Dir,
    entrypoint: std.Io.File,
    kind: EntrypointKind,
    prefix: []const u8,
) !void {
    switch (kind) {
        .safetensors => return parseSafetensors(io, registry, entrypoint, prefix),
        .full_index => return parseFullIndex(io, registry, repo, entrypoint, prefix),
        .index => {
            var arena = std.heap.ArenaAllocator.init(registry.arena.child_allocator);
            defer arena.deinit();
            const scratch = arena.allocator();

            var index_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
            const index_uri = index_uri_buf[0..try entrypoint.realPath(io, &index_uri_buf)];

            var index_reader = entrypoint.reader(io, try scratch.alloc(u8, 64 * 1024));
            const file_names = indexFiles(scratch, &index_reader.interface) catch |err| switch (err) {
                error.OutOfMemory => |e| return e,
                error.ReadFailed => return index_reader.err orelse err,
                error.InvalidShardFilename => {
                    log.warn("Invalid safetensors index {s}: contains an unsafe shard filename", .{index_uri});
                    return error.InvalidSafetensorsHeader;
                },
                else => {
                    log.warn("Invalid safetensors index {s}: needs a weight_map from tensor names to file names ({t})", .{ index_uri, err });
                    return error.InvalidSafetensorsHeader;
                },
            };
            for (file_names) |file_name| {
                const file = repo.openFile(io, file_name, .{}) catch |err| {
                    // Only the index knows the name; the VFS reports a missing
                    // object unlogged.
                    if (err != error.Canceled) log.warn("Cannot open {s}, listed by {s}: {t}", .{
                        file_name, index_uri, err,
                    });
                    return err;
                };
                defer file.close(io);
                try parseSafetensors(io, registry, file, prefix);
            }
        },
    }
}

/// The files a safetensors index maps tensors to, each once, in the order
/// its `weight_map` first names them, allocated in `arena`. Rejects unsafe
/// shard filenames with `error.InvalidShardFilename`; an index without a
/// `weight_map` from tensor names to file names fails with the JSON parser's
/// error, unlogged.
fn indexFiles(arena: std.mem.Allocator, index: *std.Io.Reader) ![]const []const u8 {
    var json_reader: std.json.Reader = .init(arena, index);
    const Index = struct { weight_map: std.json.ArrayHashMap([]const u8) };
    const parsed = try std.json.parseFromTokenSourceLeaky(Index, arena, &json_reader, .{
        .ignore_unknown_fields = true,
        // Copies every string out of `index`'s buffer, which the next refill
        // overwrites.
        .allocate = .alloc_always,
        // A tensor named twice is refused, as in a header.
        .duplicate_field_behavior = .@"error",
    });
    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (parsed.weight_map.map.values()) |file_name| {
        try validateShardFilename(file_name);
        try files.put(arena, file_name, {});
    }
    return files.keys();
}

/// The `weight_map` of a full index, from tensor names to their entries,
/// allocated in `arena`. Rejects unsafe shard filenames with
/// `error.InvalidShardFilename`; an index without one fails with the JSON
/// parser's error, unlogged.
fn fullIndexEntries(arena: std.mem.Allocator, index: *std.Io.Reader) !std.StringArrayHashMapUnmanaged(FullIndexEntry) {
    var json_reader: std.json.Reader = .init(arena, index);
    const FullIndex = struct { weight_map: std.json.ArrayHashMap(FullIndexEntry) };
    const parsed = try std.json.parseFromTokenSourceLeaky(FullIndex, arena, &json_reader, .{
        .ignore_unknown_fields = true,
        // Copies every string out of `index`'s buffer (`indexFiles`).
        .allocate = .alloc_always,
        // A tensor named twice is refused, as in a header.
        .duplicate_field_behavior = .@"error",
    });
    for (parsed.weight_map.map.values()) |entry| {
        try validateShardFilename(entry.filename);
    }
    return parsed.weight_map.map;
}

/// The files a full index maps tensors to, each once, in the order its
/// `weight_map` first names them (`indexFiles`). Every filename is validated
/// by `validateShardFilename` inside `fullIndexEntries`.
fn fullIndexFiles(arena: std.mem.Allocator, index: *std.Io.Reader) ![]const []const u8 {
    var files: std.StringArrayHashMapUnmanaged(void) = .empty;
    for ((try fullIndexEntries(arena, index)).values()) |entry| try files.put(arena, entry.filename, {});
    return files.keys();
}

/// The safetensors files `TensorRegistry.fromPath` reads for `path`, or
/// whose tensors a full index lists, named in their directory, which is
/// returned open for the caller to close: the file a `.safetensors` path
/// names, the files a `.safetensors.index.json` or a
/// `.safetensors.full_index.json` lists, else those of the directory's
/// entrypoint (`resolveModelEntrypoint`). Every returned filename is checked
/// with `validateShardFilename` and allocated in `arena`. No header is read
/// and nothing is logged: a failure here is one `fromPath` reports, with its
/// context.
pub fn checkpointFiles(arena: std.mem.Allocator, io: std.Io, path: []const u8) !struct { std.Io.Dir, []const []const u8 } {
    const repo_path, const file_kind = locateCheckpoint(path);
    const repo = try std.Io.Dir.openDir(.cwd(), io, repo_path, .{});
    errdefer repo.close(io);
    const entrypoint, const kind, const name = if (file_kind) |kind|
        .{ try repo.openFile(io, std.fs.path.basename(path), .{ .mode = .read_only }), kind, std.fs.path.basename(path) }
    else
        try resolveModelEntrypoint(io, repo);
    defer entrypoint.close(io);
    const names = switch (kind) {
        .safetensors => blk: {
            try validateShardFilename(name);
            break :blk try arena.dupe([]const u8, &.{name});
        },
        .index, .full_index => names: {
            var index_reader = entrypoint.reader(io, try arena.alloc(u8, 64 * 1024));
            const files = if (kind == .index) indexFiles(arena, &index_reader.interface) else fullIndexFiles(arena, &index_reader.interface);
            break :names files catch |err| switch (err) {
                error.ReadFailed => return index_reader.err orelse err,
                else => |e| return e,
            };
        },
    };
    return .{ repo, names };
}

/// Adds the tensors of the safetensors `file` to `registry`, each named
/// `prefix` followed by its key in the header. A header that is not an
/// object of tensors, each with a `dtype`, a `shape` and `data_offsets`
/// spanning exactly its bytes within the file, or whose header exceeds
/// `max_header_size`, is `InvalidSafetensorsHeader`, and a name already
/// registered `DuplicateTensor`, both logged.
fn parseSafetensors(
    io: std.Io,
    registry: *TensorRegistry,
    file: std.Io.File,
    prefix: []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(registry.arena.child_allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    var file_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
    const raw_file_uri = file_uri_buf[0..try file.realPath(io, &file_uri_buf)];

    var reader = file.reader(io, try scratch.alloc(u8, 64 * 1024));

    // `File.Reader` returns `ReadFailed` with its cause in `err`, which a
    // failed seek leaves unset.
    const json_header_length: u64 = reader.interface.takeInt(u64, .little) catch |err| switch (err) {
        error.EndOfStream => {
            log.warn("Invalid safetensors header in {s}: shorter than its {d}-byte header length", .{ raw_file_uri, BYTES_HEADER });
            return error.InvalidSafetensorsHeader;
        },
        error.ReadFailed => return reader.err orelse err,
    };
    if (json_header_length > max_header_size) {
        log.warn("Invalid safetensors header in {s}: {d} bytes of header exceeds limit of {d}", .{ raw_file_uri, json_header_length, max_header_size });
        return error.InvalidSafetensorsHeader;
    }
    // The header and every tensor's data must lie inside the file.
    const file_length = try file.length(io);
    if (json_header_length > file_length -| BYTES_HEADER) {
        log.warn("Invalid safetensors header in {s}: {d} bytes of header in a file of {d}", .{ raw_file_uri, json_header_length, file_length });
        return error.InvalidSafetensorsHeader;
    }
    const data_start_offset = BYTES_HEADER + json_header_length;
    const json_data = try scratch.alloc(u8, @intCast(json_header_length));

    reader.interface.readSliceAll(json_data) catch |err| switch (err) {
        error.ReadFailed => return reader.err orelse err,
        // The file shrank, or its length and its stream disagree.
        error.EndOfStream => {
            log.warn("Invalid safetensors header in {s}: the file ends in its {d}-byte header", .{
                raw_file_uri, json_header_length,
            });
            return error.InvalidSafetensorsHeader;
        },
    };

    const Header = std.json.ArrayHashMap(std.json.Value);
    const headers = std.json.parseFromSliceLeaky(Header, scratch, json_data, .{
        // A name twice in one header is refused, as across files.
        .duplicate_field_behavior = .@"error",
    }) catch |err| switch (err) {
        error.OutOfMemory => |e| return e,
        else => {
            log.warn("Invalid safetensors header in {s}: not a JSON object ({t})", .{ raw_file_uri, err });
            return error.InvalidSafetensorsHeader;
        },
    };
    const data_len = file_length - data_start_offset;

    const owned = registry.arena.allocator();
    // The tensors of the file share its URI.
    const file_uri = try owned.dupe(u8, raw_file_uri);

    try registry.tensors.ensureUnusedCapacity(owned, headers.map.count());
    for (headers.map.keys(), headers.map.values()) |key, value| {
        // Free-form strings, which nothing reads.
        if (std.mem.eql(u8, key, "__metadata__")) continue;

        const entry = std.json.parseFromValueLeaky(HeaderEntry, scratch, value, .{ .ignore_unknown_fields = true }) catch |err| switch (err) {
            error.OutOfMemory => |e| return e,
            else => {
                log.warn("Invalid safetensors header in {s}: tensor {s} needs a string dtype, an integer shape and two unsigned data_offsets ({t})", .{ file_uri, key, err });
                return error.InvalidSafetensorsHeader;
            },
        };
        const name = try std.mem.concat(owned, u8, &.{ prefix, key });
        try registry.putTensor(try entry.tensor(.{
            .source = file_uri,
            .file_uri = file_uri,
            .name = name,
            .data_start = data_start_offset,
            .data_bytes = data_len,
        }));
    }
}

/// Adds the tensors a full index lists (`.safetensors.full_index.json`,
/// which `TensorRegistry.saveAsFullIndexJson` writes) to `registry`, each
/// named `prefix` followed by its key and read from its file of `repo`, so
/// no safetensors header is read. An index that is not a `weight_map` of
/// header entries with safe relative `filename`s, each spanning exactly its
/// tensor's bytes, is `InvalidSafetensorsHeader`, and a name already
/// registered `DuplicateTensor`, both logged; the files are not opened.
fn parseFullIndex(
    io: std.Io,
    registry: *TensorRegistry,
    repo: std.Io.Dir,
    index: std.Io.File,
    prefix: []const u8,
) !void {
    var arena = std.heap.ArenaAllocator.init(registry.arena.child_allocator);
    defer arena.deinit();
    const scratch = arena.allocator();
    const owned = registry.arena.allocator();

    var repo_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
    const repo_uri = repo_uri_buf[0..try repo.realPath(io, &repo_uri_buf)];
    var index_uri_buf: [std.fs.max_path_bytes]u8 = undefined;
    const index_uri = index_uri_buf[0..try index.realPath(io, &index_uri_buf)];

    var index_reader = index.reader(io, try scratch.alloc(u8, 64 * 1024));
    const entries = fullIndexEntries(scratch, &index_reader.interface) catch |err| switch (err) {
        error.OutOfMemory => |e| return e,
        error.ReadFailed => return index_reader.err orelse err,
        error.InvalidShardFilename => {
            log.warn("Invalid safetensors full index {s}: contains an unsafe shard filename", .{index_uri});
            return error.InvalidSafetensorsHeader;
        },
        else => {
            log.warn("Invalid safetensors full index {s}: needs a weight_map from tensor names to a filename, a dtype, a shape and two data_offsets ({t})", .{ index_uri, err });
            return error.InvalidSafetensorsHeader;
        },
    };

    // The tensors of a file share its URI.
    var file_uris: std.StringArrayHashMapUnmanaged([]const u8) = .empty;
    try registry.tensors.ensureUnusedCapacity(owned, entries.count());
    for (entries.keys(), entries.values()) |key, entry| {
        const file_uri = try file_uris.getOrPut(scratch, entry.filename);
        if (!file_uri.found_existing) file_uri.value_ptr.* = try std.fs.path.join(owned, &.{ repo_uri, entry.filename });
        const name = try std.mem.concat(owned, u8, &.{ prefix, key });
        const header: HeaderEntry = .{ .dtype = entry.dtype, .shape = entry.shape, .data_offsets = entry.data_offsets };
        try registry.putTensor(try header.tensor(.{
            .source = index_uri,
            .file_uri = file_uri.value_ptr.*,
            .name = name,
            .data_start = 0,
            .data_bytes = null,
        }));
    }
}

/// Validates a prefix name passed to `addRepo` or `addFile`: must be
/// non-empty and must not end with `'.'`, preventing corrupted names such as
/// `".weight"` or `"drafter..weight"`.
fn validatePrefixName(name: []const u8) error{InvalidPrefixName}!void {
    if (name.len == 0 or name[name.len - 1] == '.') return error.InvalidPrefixName;
}

/// Refuses a shard filename from an index that is empty, contains NUL or `\`,
/// is absolute, escapes its directory with a `..` component, or carries a
/// `://` URI scheme (which a VFS would dispatch outside the checkpoint repo).
fn validateShardFilename(name: []const u8) error{InvalidShardFilename}!void {
    if (name.len == 0 or name[0] == '/' or
        std.mem.indexOfScalar(u8, name, 0) != null or
        std.mem.indexOfScalar(u8, name, '\\') != null or
        std.mem.indexOf(u8, name, "://") != null)
    {
        return error.InvalidShardFilename;
    }
    var components = std.mem.splitScalar(u8, name, '/');
    while (components.next()) |component| {
        if (std.mem.eql(u8, component, "..")) return error.InvalidShardFilename;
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
    for (invalid) |name| try std.testing.expectError(error.InvalidShardFilename, validateShardFilename(name));
}

test "validatePrefixName rejects empty and trailing-dot prefixes" {
    try validatePrefixName("drafter");
    try validatePrefixName("model.aux");
    try std.testing.expectError(error.InvalidPrefixName, validatePrefixName(""));
    try std.testing.expectError(error.InvalidPrefixName, validatePrefixName("."));
    try std.testing.expectError(error.InvalidPrefixName, validatePrefixName("drafter."));
}

test "addFile rejects a malformed header, oversized header, bad offsets, or duplicate name" {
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
        const result = registry.addFile(io, file, null);
        if (case.valid) {
            try result;
            try std.testing.expectEqual(@as(u64, BYTES_HEADER + header.len), registry.tensors.get("x").?.offset);
            // A name already registered, as one repeated across a checkpoint's shards.
            try std.testing.expectError(error.DuplicateTensor, registry.addFile(io, file, null));
        } else {
            try std.testing.expectError(error.InvalidSafetensorsHeader, result);
        }
    }
}

test "addFile registers root and prefixed shards and allows disjoint shards under one prefix" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "root.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 1, 2, 3, 4 } },
    });
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "aux_a.safetensors", &.{
        .{ .name = "a", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 5, 6, 7, 8 } },
    });
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "aux_b.safetensors", &.{
        .{ .name = "b", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 9, 10, 11, 12 } },
    });

    const f_root = try tmp.dir.openFile(io, "root.safetensors", .{});
    defer f_root.close(io);
    const f_a = try tmp.dir.openFile(io, "aux_a.safetensors", .{});
    defer f_a.close(io);
    const f_b = try tmp.dir.openFile(io, "aux_b.safetensors", .{});
    defer f_b.close(io);

    var registry: TensorRegistry = .init(allocator);
    defer registry.deinit();
    try registry.addFile(io, f_root, null);
    try registry.addFile(io, f_a, "aux");
    try registry.addFile(io, f_b, "aux");
    try std.testing.expectError(error.DuplicateTensor, registry.addFile(io, f_a, "aux"));

    try std.testing.expectEqual(@as(usize, 3), registry.tensors.count());
    const expected = [_]struct { name: []const u8, bytes: [4]u8 }{
        .{ .name = "w", .bytes = .{ 1, 2, 3, 4 } },
        .{ .name = "aux.a", .bytes = .{ 5, 6, 7, 8 } },
        .{ .name = "aux.b", .bytes = .{ 9, 10, 11, 12 } },
    };
    for (expected) |case| {
        const tensor = registry.tensors.get(case.name).?;
        var bytes: [4]u8 = undefined;
        try tensor.read(io, &bytes);
        try std.testing.expectEqualSlices(u8, &case.bytes, &bytes);
    }
}

test "TensorRegistry.take transfers ownership and marks source consumed" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "model.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 1, 2, 3, 4 } },
    });
    const file = try tmp.dir.openFile(io, "model.safetensors", .{});
    defer file.close(io);

    var registry: TensorRegistry = .init(allocator);
    defer registry.deinit();
    try registry.addFile(io, file, null);
    try std.testing.expect(!registry.isConsumed());
    try registry.checkNotConsumed();

    var taken = registry.take();
    defer taken.deinit();

    // Source registry is marked consumed and emptied; calling deinit is a safe no-op.
    try std.testing.expect(registry.isConsumed());
    try std.testing.expectEqual(@as(usize, 0), registry.tensors.count());
    try std.testing.expectError(error.AlreadyConsumed, registry.checkNotConsumed());
    registry.deinit();

    // Moved registry still owns the arena and tensor entries.
    try std.testing.expect(!taken.isConsumed());
    try taken.checkNotConsumed();
    try std.testing.expectEqual(@as(usize, 1), taken.tensors.count());
    var bytes: [4]u8 = undefined;
    try taken.tensors.get("w").?.read(io, &bytes);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, &bytes);
}

test "addRepo adds a second checkpoint under a prefix" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // The target is one file, the drafter an index over one shard; both name
    // their tensor `w`.
    const target = try tmp.dir.createDirPathOpen(io, "target", .{});
    defer target.close(io);
    try testing.writeSafetensorsFile(allocator, io, target, "model.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 1, 2, 3, 4 } },
    });
    const drafter = try tmp.dir.createDirPathOpen(io, "drafter", .{});
    defer drafter.close(io);
    try testing.writeSafetensorsFile(allocator, io, drafter, "shard.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 5, 6, 7, 8 } },
    });
    try drafter.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"shard.safetensors\"}}" });

    var registry: TensorRegistry = try .fromRepo(allocator, io, target);
    defer registry.deinit();
    try registry.addRepo(io, drafter, "drafter");
    try std.testing.expectError(error.DuplicateTensor, registry.addRepo(io, drafter, "drafter"));

    try std.testing.expectEqual(@as(usize, 2), registry.tensors.count());
    const cases = [_]struct { name: []const u8, bytes: [4]u8 }{
        .{ .name = "w", .bytes = .{ 1, 2, 3, 4 } },
        .{ .name = "drafter.w", .bytes = .{ 5, 6, 7, 8 } },
    };
    for (cases) |case| {
        const tensor = registry.tensors.get(case.name).?;
        try std.testing.expectEqualStrings(case.name, tensor.name);
        var bytes: [4]u8 = undefined;
        try tensor.read(io, &bytes);
        try std.testing.expectEqualSlices(u8, &case.bytes, &bytes);
    }
}

test "fromPath opens a file, an index or a directory by a path relative to the cwd" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "layer.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{4}, .bytes = &.{ 1, 2, 3, 4 } },
    });
    for ([_][]const u8{ "layer.safetensors.index.json", "model.safetensors.index.json" }) |index| {
        try tmp.dir.writeFile(io, .{ .sub_path = index, .data = "{\"weight_map\":{\"w\":\"layer.safetensors\"}}" });
    }

    for ([_][]const u8{ "layer.safetensors", "layer.safetensors.index.json", "." }) |name| {
        // `tmpDir` is `.zig-cache/tmp/<sub_path>` under the cwd.
        var path_buffer: [128]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name });
        var registry: TensorRegistry = try .fromPath(allocator, io, path);
        defer registry.deinit();
        var bytes: [4]u8 = undefined;
        try registry.tensors.get("w").?.read(io, &bytes);
        try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, &bytes);
    }

    var missing_buf: [128]u8 = undefined;
    const missing = try std.fmt.bufPrint(&missing_buf, ".zig-cache/tmp/{s}/missing.safetensors", .{&tmp.sub_path});
    try std.testing.expectError(error.FileNotFound, TensorRegistry.fromPath(allocator, io, missing));
}

test "checkpointFiles names the files fromPath reads and rejects unsafe shard filenames" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const scratch = arena.allocator();

    // The index names a twice and leaves out c, which sits beside its files
    // as a Mistral-format `consolidated.safetensors` does.
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "a.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{1}, .bytes = &.{1} },
        .{ .name = "x", .dtype = "U8", .dims = &.{1}, .bytes = &.{2} },
    });
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "b.safetensors", &.{
        .{ .name = "y", .dtype = "U8", .dims = &.{1}, .bytes = &.{3} },
    });
    try testing.writeSafetensorsFile(allocator, io, tmp.dir, "c.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{1}, .bytes = &.{4} },
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"a.safetensors\",\"y\":\"b.safetensors\",\"x\":\"a.safetensors\"}}" });
    const single = try tmp.dir.createDirPathOpen(io, "single", .{});
    defer single.close(io);
    try testing.writeSafetensorsFile(allocator, io, single, "model.safetensors", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{1}, .bytes = &.{5} },
    });

    // A full index lists its tensors' files as an index does: b, then a twice.
    const full = try tmp.dir.createDirPathOpen(io, "full", .{});
    defer full.close(io);
    for ([_][]const u8{ "a.safetensors", "b.safetensors" }) |file| try tmp.dir.copyFile(file, full, file, io, .{});
    try full.writeFile(io, .{ .sub_path = "model.safetensors.full_index.json", .data = "{\"weight_map\":{\"y\":{\"filename\":\"b.safetensors\",\"shape\":[1],\"data_offsets\":[0,1],\"dtype\":\"U8\"},\"w\":{\"filename\":\"a.safetensors\",\"shape\":[1],\"data_offsets\":[0,1],\"dtype\":\"U8\"},\"x\":{\"filename\":\"a.safetensors\",\"shape\":[1],\"data_offsets\":[1,2],\"dtype\":\"U8\"}}}" });

    const cases = [_]struct { []const u8, []const []const u8 }{
        .{ ".", &.{ "a.safetensors", "b.safetensors" } },
        .{ "full", &.{ "b.safetensors", "a.safetensors" } },
        .{ "model.safetensors.index.json", &.{ "a.safetensors", "b.safetensors" } },
        .{ "c.safetensors", &.{"c.safetensors"} },
        .{ "single", &.{"model.safetensors"} },
    };
    // `tmpDir` is `.zig-cache/tmp/<sub_path>` under the cwd.
    var path_buffer: [128]u8 = undefined;
    for (cases) |case| {
        const name, const expected = case;
        const path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name });
        const repo, const files = try checkpointFiles(scratch, io, path);
        defer repo.close(io);
        try std.testing.expectEqual(expected.len, files.len);
        for (expected, files) |expected_file, file| {
            try std.testing.expectEqualStrings(expected_file, file);
            (try repo.openFile(io, file, .{})).close(io);
        }
        // The registry reads these files and no other.
        var registry: TensorRegistry = try .fromPath(allocator, io, path);
        defer registry.deinit();
        var read: std.StringArrayHashMapUnmanaged(void) = .empty;
        for (registry.tensors.values()) |tensor| try read.put(scratch, std.fs.path.basename(tensor.file_uri), {});
        try std.testing.expectEqual(read.count(), files.len);
        for (files) |file| try std.testing.expect(read.contains(file));
    }
    const missing = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/missing", .{&tmp.sub_path});
    try std.testing.expectError(error.FileNotFound, checkpointFiles(scratch, io, missing));

    // Unsafe shard filenames in an index are rejected before opening.
    const unsafe = try tmp.dir.createDirPathOpen(io, "unsafe", .{});
    defer unsafe.close(io);
    try unsafe.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"w\":\"../a.safetensors\"}}" });
    const unsafe_path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/unsafe", .{&tmp.sub_path});
    try std.testing.expectError(error.InvalidShardFilename, checkpointFiles(scratch, io, unsafe_path));
}

test "fromPath refuses a short file, malformed index, or unsafe shard filename" {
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
        // `tmpDir` is `.zig-cache/tmp/<sub_path>` under the cwd.
        var path_buffer: [128]u8 = undefined;
        const path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, name });
        try std.testing.expectError(error.InvalidSafetensorsHeader, TensorRegistry.fromPath(allocator, io, path));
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

pub const ModelPathResolutionError = error{
    FileNotFound,
    PermissionDenied,
    InvalidPath,
    Canceled,
};

/// Opens the model directory at `path`, relative to the cwd. A path that is
/// not a directory, such as a file's, is `InvalidPath`, logged.
pub fn resolveModelRepo(
    io: std.Io,
    path: []const u8,
) ModelPathResolutionError!std.Io.Dir {
    return std.Io.Dir.openDir(.cwd(), io, path, .{}) catch |err| switch (err) {
        error.FileNotFound => error.FileNotFound,
        error.AccessDenied, error.PermissionDenied => error.PermissionDenied,
        error.Canceled => error.Canceled,
        else => {
            log.warn("{s} is not a model directory: {t}", .{ path, err });
            return error.InvalidPath;
        },
    };
}

test "resolveModelRepo refuses a file" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "" });

    // `tmpDir` is `.zig-cache/tmp/<sub_path>` under the cwd.
    var path_buffer: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, ".zig-cache/tmp/{s}/model.safetensors", .{&tmp.sub_path});
    try std.testing.expectError(error.InvalidPath, resolveModelRepo(io, path));
}

/// The entrypoint of the model directory `repo`, open, with its kind and
/// its name there: the first that opens of `model.safetensors.full_index.json`,
/// `consolidated.safetensors.full_index.json`, `model.safetensors.index.json`,
/// `consolidated.safetensors.index.json`, `model.safetensors` and
/// `consolidated.safetensors`. A missing or denied name moves on to the
/// next; any other failure of a probe is returned as it is, unlogged.
fn resolveModelEntrypoint(
    io: std.Io,
    repo: std.Io.Dir,
) std.Io.File.OpenError!struct { std.Io.File, EntrypointKind, []const u8 } {
    // When none opens, a denied probe is what is reported. On S3 it may
    // mean absent: a bucket that may not be listed answers 403 for a
    // missing key.
    var denied = false;
    const entrypoints = [_]struct { []const u8, EntrypointKind }{
        .{ "model.safetensors.full_index.json", .full_index },
        .{ "consolidated.safetensors.full_index.json", .full_index },
        .{ "model.safetensors.index.json", .index },
        .{ "consolidated.safetensors.index.json", .index },
        .{ "model.safetensors", .safetensors },
        .{ "consolidated.safetensors", .safetensors },
    };
    for (entrypoints) |entrypoint| {
        const name, const kind = entrypoint;
        if (repo.openFile(io, name, .{ .mode = .read_only })) |file| {
            return .{ file, kind, name };
        } else |err| switch (err) {
            error.FileNotFound => {},
            error.AccessDenied, error.PermissionDenied => denied = true,
            // A cancel, or a probe that failed (a remote request out of
            // retries): read as absent, it would pick another checkpoint
            // layout, such as Mistral's consolidated names.
            else => return err,
        }
    }
    return if (denied) error.PermissionDenied else error.FileNotFound;
}

/// Logs that no entrypoint of `repo` opened, except on cancel, and returns
/// `err`: `fromRepo` and `addRepo` know the directory, which a VFS does not
/// log for a missing object.
fn entrypointFailure(
    io: std.Io,
    repo: std.Io.Dir,
    err: std.Io.File.OpenError,
) std.Io.File.OpenError {
    if (err == error.Canceled) return err;
    var path_buffer: [std.fs.max_path_bytes]u8 = undefined;
    const path = if (repo.realPath(io, &path_buffer)) |len|
        path_buffer[0..len]
    else |path_err| path: {
        // The log must not consume a cancel.
        if (path_err == error.Canceled) io.recancel();
        break :path "a model directory";
    };
    log.warn("Cannot open a checkpoint entrypoint in {s}: {t}", .{ path, err });
    return err;
}

test "resolveModelEntrypoint falls back past a denied index and reports a denied probe" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const served = try tmp.dir.createDirPathOpen(io, "served", .{});
    defer served.close(io);
    try served.writeFile(io, .{ .sub_path = "model.safetensors", .data = "" });

    // The testing io, but a missing file is `PermissionDenied`: S3 answers
    // 403 for a missing key to a principal without `s3:ListBucket`.
    var vtable = io.vtable.*;
    vtable.dirOpenFile = struct {
        fn dirOpenFile(userdata: ?*anyopaque, dir: std.Io.Dir, sub_path: []const u8, options: std.Io.Dir.OpenFileOptions) std.Io.File.OpenError!std.Io.File {
            return std.testing.io.vtable.dirOpenFile(userdata, dir, sub_path, options) catch |err| switch (err) {
                error.FileNotFound => error.PermissionDenied,
                else => err,
            };
        }
    }.dirOpenFile;
    const unlisted: std.Io = .{ .userdata = io.userdata, .vtable = &vtable };

    const file, const kind, const name = try resolveModelEntrypoint(unlisted, served);
    defer file.close(io);
    try std.testing.expectEqual(.safetensors, kind);
    try std.testing.expectEqualStrings("model.safetensors", name);
    // `tmp.dir` holds no entrypoint.
    try std.testing.expectError(error.PermissionDenied, resolveModelEntrypoint(unlisted, tmp.dir));
    try std.testing.expectError(error.FileNotFound, resolveModelEntrypoint(io, tmp.dir));
}

test "resolveModelEntrypoint returns a failed probe rather than try the next name" {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors", .data = "" });

    // The testing io, but the index probe fails as a request out of retries would.
    var vtable = io.vtable.*;
    vtable.dirOpenFile = struct {
        fn dirOpenFile(
            userdata: ?*anyopaque,
            dir: std.Io.Dir,
            sub_path: []const u8,
            options: std.Io.Dir.OpenFileOptions,
        ) std.Io.File.OpenError!std.Io.File {
            const index = "model.safetensors.index.json";
            if (std.mem.eql(u8, sub_path, index)) return error.SystemResources;
            return std.testing.io.vtable.dirOpenFile(userdata, dir, sub_path, options);
        }
    }.dirOpenFile;
    const failing: std.Io = .{ .userdata = io.userdata, .vtable = &vtable };
    try std.testing.expectError(error.SystemResources, resolveModelEntrypoint(failing, tmp.dir));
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

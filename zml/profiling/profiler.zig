const std = @import("std");
const log = std.log;

const c = @import("c");
const pjrt = @import("pjrt");
const ProfileOptionsProto = @import("profiler_options_proto").tensorflow.ProfileOptions;
const xspace_to_perfetto = @import("tools/xspace_to_perfetto");
const zffi = @import("ffi");

pub fn profiler(api: *const pjrt.Api, allocator: std.mem.Allocator, io: std.Io, options: ProfilerOptions) !Profiler {
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    var profile_options: ProfileOptionsProto = .{};
    try options.writeProto(arena.allocator(), &profile_options);

    var serialized_options: std.Io.Writer.Allocating = .init(arena.allocator());
    try profile_options.encode(&serialized_options.writer, arena.allocator());
    const inner = try api.profiler(serialized_options.written());

    return try .init(allocator, io, inner, options);
}

pub const ProfilerOptions = struct {
    pub const default_version: u32 = 1;

    pub const DeviceType = enum(i32) {
        unspecified = @backingInt(ProfileOptionsProto.DeviceType.UNSPECIFIED),
        cpu = @backingInt(ProfileOptionsProto.DeviceType.CPU),
        gpu = @backingInt(ProfileOptionsProto.DeviceType.GPU),
        tpu = @backingInt(ProfileOptionsProto.DeviceType.TPU),
        pluggable_device = @backingInt(ProfileOptionsProto.DeviceType.PLUGGABLE_DEVICE),
    };

    pub const TraceOptions = struct {
        host_traceme_filter_mask: ?u64 = null,

        fn isEmpty(self: TraceOptions) bool {
            return self.host_traceme_filter_mask == null;
        }

        fn writeProto(self: TraceOptions, proto: *ProfileOptionsProto.TraceOptions) void {
            if (self.host_traceme_filter_mask) |value| {
                proto.host_traceme_filter_mask = value;
            }
        }
    };

    pub const AdvancedConfigValue = union(enum) {
        string: []const u8,
        boolean: bool,
        int64: i64,

        fn writeProto(self: AdvancedConfigValue, proto: *ProfileOptionsProto.AdvancedConfigValue) void {
            switch (self) {
                .string => |value| proto.value = .{ .string_value = value },
                .boolean => |value| proto.value = .{ .bool_value = value },
                .int64 => |value| proto.value = .{ .int64_value = value },
            }
        }
    };

    pub const AdvancedConfiguration = struct {
        key: []const u8,
        value: AdvancedConfigValue,
    };

    pub const defaults: ProfilerOptions = .{};

    version: u32 = default_version,
    repository_path: []const u8 = "/tmp/xprof",
    session_id: []const u8 = "profiling",
    device_type: ?DeviceType = .unspecified,
    include_dataset_ops: ?bool = true,
    host_tracer_level: ?u32 = 3,
    device_tracer_level: ?u32 = 3,
    python_tracer_level: ?u32 = 1,
    enable_hlo_proto: ?bool = true,
    start_timestamp_ns: ?u64 = null,
    duration_ms: ?u64 = null,
    trace_options: ?TraceOptions = null,
    advanced_configuration: []const AdvancedConfiguration = &.{},
    raise_error_on_start_failure: ?bool = null,
    override_hostname: ?[]const u8 = null,

    pub fn writeProto(self: ProfilerOptions, allocator: std.mem.Allocator, proto: *ProfileOptionsProto) !void {
        proto.version = self.version;
        proto.session_id = self.session_id;
        proto.repository_path = self.repository_path;

        if (self.device_type) |value| {
            proto.device_type = @fromBackingInt(@backingInt(value));
        }
        if (self.include_dataset_ops) |value| {
            proto.include_dataset_ops = value;
        }
        if (self.host_tracer_level) |value| {
            proto.host_tracer_level = value;
        }
        if (self.device_tracer_level) |value| {
            proto.device_tracer_level = value;
        }
        if (self.python_tracer_level) |value| {
            proto.python_tracer_level = value;
        }
        if (self.enable_hlo_proto) |value| {
            proto.enable_hlo_proto = value;
        }
        if (self.start_timestamp_ns) |value| {
            proto.start_timestamp_ns = value;
        }
        if (self.duration_ms) |value| {
            proto.duration_ms = value;
        }
        if (self.trace_options) |trace_options| {
            if (!trace_options.isEmpty()) {
                var trace_proto: ProfileOptionsProto.TraceOptions = .{};
                trace_options.writeProto(&trace_proto);
                proto.trace_options = trace_proto;
            }
        }
        for (self.advanced_configuration) |entry| {
            var value_proto: ProfileOptionsProto.AdvancedConfigValue = .{};
            entry.value.writeProto(&value_proto);
            try proto.advanced_configuration.append(allocator, .{ .key = entry.key, .value = value_proto });
        }
        if (self.raise_error_on_start_failure) |value| {
            proto.raise_error_on_start_failure = value;
        }
        if (self.override_hostname) |value| {
            proto.override_hostname = value;
        }
    }
};

pub const Profiler = struct {
    arena: std.heap.ArenaAllocator,
    allocator: std.mem.Allocator,
    io: std.Io,
    inner: ?pjrt.Profiler,
    start_timestamp_ns: ?u64,
    stop_timestamp_ns: ?u64,
    raise_error_on_start_failure: bool,
    local_host_tracer_level: ?u32,
    local_host_traceme_filter_mask: ?u64,
    session_dir: []const u8,
    profile: Profile,

    pub const Profile = struct {
        protobuf_path: []const u8,
        perfetto_path: []const u8,
    };

    pub fn init(allocator: std.mem.Allocator, io: std.Io, inner: ?pjrt.Profiler, options: ProfilerOptions) !Profiler {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();

        const session_dir = try std.Io.Dir.path.join(allocator, &.{ options.repository_path, "plugins", "profile", options.session_id });
        errdefer allocator.free(session_dir);

        try std.Io.Dir.cwd().createDirPath(io, session_dir);

        const protobuf_path = try std.Io.Dir.path.join(allocator, &.{ session_dir, "profiling.xplane.pb" });
        errdefer allocator.free(protobuf_path);

        const perfetto_path = try std.Io.Dir.path.join(allocator, &.{ session_dir, "profiling.trace.json" });
        errdefer allocator.free(perfetto_path);

        return .{
            .arena = arena,
            .allocator = allocator,
            .io = io,
            .inner = inner,
            .start_timestamp_ns = null,
            .stop_timestamp_ns = null,
            .raise_error_on_start_failure = options.raise_error_on_start_failure orelse false,
            .local_host_tracer_level = options.host_tracer_level,
            .local_host_traceme_filter_mask = if (options.trace_options) |trace_options| trace_options.host_traceme_filter_mask else null,
            .session_dir = session_dir,
            .profile = .{
                .protobuf_path = protobuf_path,
                .perfetto_path = perfetto_path,
            },
        };
    }

    pub fn deinit(self: *Profiler) void {
        self.allocator.free(self.profile.protobuf_path);
        self.allocator.free(self.profile.perfetto_path);
        self.allocator.free(self.session_dir);
        self.arena.deinit();
    }

    pub fn start(self: *Profiler) !void {
        self.start_timestamp_ns = @intCast(std.Io.Timestamp.now(self.io, .real).nanoseconds);
        self.stop_timestamp_ns = null;

        if (shouldSkipPjrtProfiler()) {
            log.warn("Detected SKIP_PJRT_PROFILER=true; disabling nested backend profiling and keeping local host tracing only.", .{});
            self.inner = null;
        } else if (self.inner) |*inner| {
            inner.start() catch |err| {
                if (self.raise_error_on_start_failure) {
                    return err;
                }
                log.warn("Profiler backend failed to start; continuing with local host tracing only: {}", .{err});
                self.inner = null;
            };
        }
        if (self.local_host_tracer_level) |level| {
            c.zml_traceme_session_start(
                @intCast(level),
                self.local_host_traceme_filter_mask orelse 0,
                self.local_host_traceme_filter_mask != null,
            );
        }
    }

    pub fn stop(self: *Profiler) !?Profile {
        self.stop_timestamp_ns = @intCast(std.Io.Timestamp.now(self.io, .real).nanoseconds);

        const protobuf = if (self.inner) |saved_inner| blk: {
            var inner = saved_inner;
            self.inner = null;
            try inner.stop();
            break :blk try inner.collectData(self.arena.allocator());
        } else &.{};
        const merged_protobuf = c.zml_traceme_session_merge(zffi.ZigSlice.from(protobuf));
        defer if (merged_protobuf.len != 0) {
            c.zml_traceme_str_free(merged_protobuf);
        };
        const final_protobuf = if (merged_protobuf.len != 0) zffi.ZigSlice.to(u8, merged_protobuf) else protobuf;
        if (final_protobuf.len == 0) {
            return null;
        }

        const normalized_protobuf = c.zml_traceme_session_postprocess(
            zffi.ZigSlice.from(final_protobuf),
            self.start_timestamp_ns orelse self.stop_timestamp_ns.?,
            self.stop_timestamp_ns.?,
        );
        defer if (normalized_protobuf.len != 0) {
            c.zml_traceme_str_free(normalized_protobuf);
        };
        if (normalized_protobuf.len == 0) {
            log.err("Failed to normalize profile protobuf", .{});
            return error.ProfileTraceNormalizationFailed;
        }

        const final_normalized_protobuf = zffi.ZigSlice.to(u8, normalized_protobuf);

        try self.writeFile(self.profile.protobuf_path, final_normalized_protobuf);

        xspace_to_perfetto.dumpXSpaceProtoToTraceJsonFile(
            self.allocator,
            self.io,
            final_normalized_protobuf,
            self.profile.perfetto_path,
        ) catch |err| {
            log.err("Failed to convert profile protobuf to Perfetto trace: {}", .{err});
            return error.ProfileTraceConversionFailed;
        };

        log.info("Profile dumped: {s} and {s}", .{
            self.profile.protobuf_path,
            self.profile.perfetto_path,
        });
        return self.profile;
    }

    fn writeFile(self: *const Profiler, path: []const u8, contents: []const u8) !void {
        const file = try std.Io.Dir.createFile(.cwd(), self.io, path, .{});
        defer file.close(self.io);

        try file.writePositionalAll(self.io, contents, 0);
    }
};

fn shouldSkipPjrtProfiler() bool {
    const value = std.c.getenv("SKIP_PJRT_PROFILER") orelse return false;
    return std.mem.eql(u8, std.mem.span(value), "true");
}

const std = @import("std");

const profiler_proto = @import("xplane_proto").tensorflow_profiler;

const XEvent = profiler_proto.XEvent;
const XEventMetadata = profiler_proto.XEventMetadata;
const XLine = profiler_proto.XLine;
const XPlane = profiler_proto.XPlane;
const XSpace = profiler_proto.XSpace;
const XStat = profiler_proto.XStat;
const XStatMetadata = profiler_proto.XStatMetadata;

extern "c" fn snprintf(buffer: [*]u8, size: usize, format: [*:0]const u8, ...) c_int;

pub const Args = struct {
    positional: struct {
        input: []const u8,
        output: ?[]const u8 = null,
    },

    pub const help =
        \\Usage: xspace_to_perfetto <input_xspace.pb> [output_trace.json]
        \\
        \\Converts an XSpace protobuf profile into trace-viewer JSON.
        \\
    ;
};

// XPlane schema source:
// ../../xla/third_party/tsl/tsl/profiler/protobuf/xplane.proto
const kHostThreadsPlaneName = "/host:CPU";
const kGpuPlanePrefix = "/device:GPU:";
const kTpuPlanePrefix = "/device:TPU:";
const kCustomPlanePrefix = "/device:CUSTOM:";
const kXlaAsyncOpLineName = "Async XLA Ops";
const kOpaqueBytesText = "<opaque bytes>";

const kPicosecondsPerNanosecond: u64 = 1_000;
const kPicosecondsPerMicrosecond: f64 = 1_000_000.0;
const kOutputBufferSizeBytes = 1024 * 1024;
const kHexDigits = "0123456789abcdef";

const kFirstDeviceId: u32 = 1;
const kLastDeviceId: u32 = 500;
const kFirstCustomPlaneDeviceId: u32 = kLastDeviceId + 1;
const kMaxCustomPlaneDevicesPerHost: u32 = 200;
const kLastCustomPlaneDeviceId: u32 = kFirstCustomPlaneDeviceId + kMaxCustomPlaneDevicesPerHost - 1;
const kHostThreadsDeviceId: u32 = kLastCustomPlaneDeviceId + 1;

const StringValue = union(enum) {
    text: []const u8,
    int64: i64,
    uint64: u64,
    double: f64,
    opaque_bytes,
};

const Arg = struct {
    name: []const u8,
    value: StringValue,
};

const StatBehavior = enum {
    emit,
    step_name,
    skip,
};

const JsonArrayWriter = struct {
    needs_comma: bool = false,

    fn nextItem(self: *JsonArrayWriter, writer: *std.Io.Writer) !void {
        if (self.needs_comma) {
            try writer.writeByte(',');
        }
        self.needs_comma = true;
    }
};

const EventScratch = struct {
    args: std.ArrayListUnmanaged(Arg) = .empty,

    fn reset(self: *EventScratch) void {
        self.args.clearRetainingCapacity();
    }

    fn deinit(self: *EventScratch, allocator: std.mem.Allocator) void {
        self.args.deinit(allocator);
    }
};

const PlaneContext = struct {
    plane: *const XPlane,
    device_id: u32,
    is_host: bool,
    event_metadata_by_id: std.AutoHashMapUnmanaged(i64, *const XEventMetadata) = .{},
    stat_metadata_by_id: std.AutoHashMapUnmanaged(i64, *const XStatMetadata) = .{},
    event_is_internal_by_id: std.AutoHashMapUnmanaged(i64, bool) = .{},
    stat_behavior_by_id: std.AutoHashMapUnmanaged(i64, StatBehavior) = .{},

    // Metadata caching mirrors the role of XPlaneVisitor lookups in:
    // ../../xla/xla/tsl/profiler/utils/xplane_visitor.h
    // ../../xla/xla/tsl/profiler/utils/xplane_visitor.cc
    fn init(allocator: std.mem.Allocator, plane: *const XPlane, device_id: u32, is_host: bool) !PlaneContext {
        var result: PlaneContext = .{
            .plane = plane,
            .device_id = device_id,
            .is_host = is_host,
        };
        errdefer result.deinit(allocator);

        // zig-protobuf decodes maps as entry lists, so index them once per plane.
        // A later entry overwrites an earlier one, as in a protobuf map.
        for (plane.event_metadata.items) |*entry| {
            if (entry.value) |*metadata| {
                try result.event_metadata_by_id.put(allocator, entry.key, metadata);
            }
        }
        for (plane.stat_metadata.items) |*entry| {
            if (entry.value) |*metadata| {
                try result.stat_metadata_by_id.put(allocator, entry.key, metadata);
            }
        }
        return result;
    }

    fn deinit(self: *PlaneContext, allocator: std.mem.Allocator) void {
        self.event_metadata_by_id.deinit(allocator);
        self.stat_metadata_by_id.deinit(allocator);
        self.event_is_internal_by_id.deinit(allocator);
        self.stat_behavior_by_id.deinit(allocator);
    }

    fn getEventMetadata(self: *const PlaneContext, metadata_id: i64) ?*const XEventMetadata {
        return self.event_metadata_by_id.get(metadata_id);
    }

    fn getStatMetadata(self: *const PlaneContext, metadata_id: i64) ?*const XStatMetadata {
        return self.stat_metadata_by_id.get(metadata_id);
    }

    fn isInternalEvent(
        self: *PlaneContext,
        allocator: std.mem.Allocator,
        metadata_id: i64,
    ) !bool {
        if (self.event_is_internal_by_id.get(metadata_id)) |is_internal| {
            return is_internal;
        }

        const is_internal = if (self.getEventMetadata(metadata_id)) |metadata|
            isInternalEventName(metadata.name)
        else
            false;
        try self.event_is_internal_by_id.put(allocator, metadata_id, is_internal);
        return is_internal;
    }

    fn statBehavior(
        self: *PlaneContext,
        allocator: std.mem.Allocator,
        metadata_id: i64,
    ) !StatBehavior {
        if (self.stat_behavior_by_id.get(metadata_id)) |behavior| {
            return behavior;
        }

        const behavior = if (self.getStatMetadata(metadata_id)) |metadata|
            classifyStatName(metadata.name)
        else
            .emit;
        try self.stat_behavior_by_id.put(allocator, metadata_id, behavior);
        return behavior;
    }
};

pub fn dumpXSpaceProtoToTraceJsonFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    xspace_proto: []const u8,
    output_path: []const u8,
) !void {
    // The decoded XSpace is freed at once: deinit of every message is slow.
    var xspace_arena = std.heap.ArenaAllocator.init(allocator);
    defer xspace_arena.deinit();

    var reader: std.Io.Reader = .fixed(xspace_proto);
    const xspace = XSpace.decode(&reader, xspace_arena.allocator()) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.MalformedXSpace,
    };
    try writeTraceJsonFile(allocator, io, &xspace, output_path);
}

fn writeTraceJsonFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    xspace: *const XSpace,
    output_path: []const u8,
) !void {
    var output_file = try std.Io.Dir.createFile(.cwd(), io, output_path, .{});
    defer output_file.close(io);

    const output_buffer = try allocator.alloc(u8, kOutputBufferSizeBytes);
    defer allocator.free(output_buffer);

    var file_writer = output_file.writer(io, output_buffer);
    defer file_writer.interface.flush() catch {};

    try streamXSpaceToTraceJson(allocator, xspace, &file_writer.interface);
    try file_writer.interface.flush();
}

fn streamXSpaceToTraceJson(
    allocator: std.mem.Allocator,
    xspace: *const XSpace,
    writer: *std.Io.Writer,
) !void {
    // Keep the same trace JSON envelope as the streaming C++ implementation in:
    // ../../xla/xla/tsl/profiler/convert/trace_events_to_json.cc
    var planes = try collectSelectedPlanes(allocator, xspace);
    defer {
        for (planes.items) |*plane| {
            plane.deinit(allocator);
        }
        planes.deinit(allocator);
    }

    try writer.writeAll("{\"displayTimeUnit\":\"ns\",\"metadata\":{\"highres-ticks\":true},\"traceEvents\":[");
    var array_writer: JsonArrayWriter = .{};

    for (planes.items) |*plane| {
        try streamPlaneMetadata(writer, &array_writer, plane);
    }
    for (planes.items) |*plane| {
        try streamPlaneEvents(allocator, writer, &array_writer, plane);
    }

    try writer.writeAll("]}");
}

fn collectSelectedPlanes(
    allocator: std.mem.Allocator,
    xspace: *const XSpace,
) !std.ArrayListUnmanaged(PlaneContext) {
    // Plane selection intentionally follows:
    // ../../xla/xla/tsl/profiler/convert/xplane_to_trace_events.cc
    var result: std.ArrayListUnmanaged(PlaneContext) = .empty;
    errdefer {
        for (result.items) |*plane| {
            plane.deinit(allocator);
        }
        result.deinit(allocator);
    }

    const plane_slice = xspace.planes.items;

    var maybe_host_plane: ?*const XPlane = null;
    for (plane_slice) |*plane| {
        if (std.mem.eql(u8, plane.name, kHostThreadsPlaneName)) {
            maybe_host_plane = plane;
            break;
        }
    }

    if (maybe_host_plane) |plane| {
        try appendPlaneContext(allocator, &result, plane, kHostThreadsDeviceId, true);
    }

    if (try appendPlanesWithPrefix(allocator, &result, plane_slice, kGpuPlanePrefix)) {
        return result;
    }
    if (try appendPlanesWithPrefix(allocator, &result, plane_slice, kTpuPlanePrefix)) {
        return result;
    }
    _ = try appendPlanesWithPrefix(allocator, &result, plane_slice, kCustomPlanePrefix);
    return result;
}

fn appendPlanesWithPrefix(
    allocator: std.mem.Allocator,
    result: *std.ArrayListUnmanaged(PlaneContext),
    planes: []const XPlane,
    prefix: []const u8,
) !bool {
    var found = false;
    for (planes) |*plane| {
        if (!std.mem.startsWith(u8, plane.name, prefix)) continue;
        found = true;
        const device_ordinal = wrapI64ToU32(plane.id);
        try appendPlaneContext(allocator, result, plane, kFirstDeviceId + device_ordinal, false);
    }
    return found;
}

fn appendPlaneContext(
    allocator: std.mem.Allocator,
    result: *std.ArrayListUnmanaged(PlaneContext),
    plane: *const XPlane,
    device_id: u32,
    is_host: bool,
) !void {
    var context = try PlaneContext.init(allocator, plane, device_id, is_host);
    errdefer context.deinit(allocator);

    try result.append(allocator, context);
}

fn streamPlaneMetadata(
    writer: *std.Io.Writer,
    array_writer: *JsonArrayWriter,
    plane: *const PlaneContext,
) !void {
    // Metadata event shape matches the resource/process metadata emitted in:
    // ../../xla/xla/tsl/profiler/convert/xplane_to_trace_events.cc
    const plane_name = plane.plane.name;
    if (plane_name.len != 0) {
        try array_writer.nextItem(writer);
        try writer.writeAll("{\"ph\":\"M\",\"pid\":");
        try writer.print("{d}", .{plane.device_id});
        try writer.writeAll(",\"name\":\"process_name\",\"args\":{\"name\":");
        try writeJsonString(writer, plane_name);
        try writer.writeAll("}}");
    }

    try array_writer.nextItem(writer);
    try writer.writeAll("{\"ph\":\"M\",\"pid\":");
    try writer.print("{d}", .{plane.device_id});
    try writer.writeAll(",\"name\":\"process_sort_index\",\"args\":{\"sort_index\":");
    try writer.print("{d}", .{plane.device_id});
    try writer.writeAll("}}");

    var ordinal: u32 = 0;
    for (plane.plane.lines.items) |*line| {
        const resource_id = try lineResourceId(line);
        const resource_name = lineDisplayName(line);
        const sort_index = if (plane.is_host) blk: {
            ordinal += 1;
            break :blk ordinal;
        } else resource_id;
        try streamResourceMetadata(writer, array_writer, plane.device_id, resource_id, resource_name, sort_index);
    }
}

fn streamResourceMetadata(
    writer: *std.Io.Writer,
    array_writer: *JsonArrayWriter,
    device_id: u32,
    resource_id: u32,
    resource_name: []const u8,
    sort_index: u32,
) !void {
    if (resource_name.len != 0) {
        try array_writer.nextItem(writer);
        try writer.writeAll("{\"ph\":\"M\",\"pid\":");
        try writer.print("{d}", .{device_id});
        try writer.writeAll(",\"tid\":");
        try writer.print("{d}", .{resource_id});
        try writer.writeAll(",\"name\":\"thread_name\",\"args\":{\"name\":");
        try writeJsonString(writer, resource_name);
        try writer.writeAll("}}");
    }

    try array_writer.nextItem(writer);
    try writer.writeAll("{\"ph\":\"M\",\"pid\":");
    try writer.print("{d}", .{device_id});
    try writer.writeAll(",\"tid\":");
    try writer.print("{d}", .{resource_id});
    try writer.writeAll(",\"name\":\"thread_sort_index\",\"args\":{\"sort_index\":");
    try writer.print("{d}", .{sort_index});
    try writer.writeAll("}}");
}

fn streamPlaneEvents(
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    array_writer: *JsonArrayWriter,
    plane: *PlaneContext,
) !void {
    var scratch: EventScratch = .{};
    defer scratch.deinit(allocator);

    for (plane.plane.lines.items) |*line| {
        if (std.mem.eql(u8, lineDisplayName(line), kXlaAsyncOpLineName)) continue;

        const resource_id = try lineResourceId(line);
        for (line.events.items) |*event| {
            try streamEvent(allocator, writer, array_writer, plane, line, event, resource_id, &scratch);
        }
    }
}

fn streamEvent(
    allocator: std.mem.Allocator,
    writer: *std.Io.Writer,
    array_writer: *JsonArrayWriter,
    plane: *PlaneContext,
    line: *const XLine,
    event: *const XEvent,
    resource_id: u32,
    scratch: *EventScratch,
) !void {
    const metadata_id = event.metadata_id;
    if (try plane.isInternalEvent(allocator, metadata_id)) return;

    // Display name, long_name, stat merge order, and step_name override mirror:
    // ../../xla/xla/tsl/profiler/convert/xplane_to_trace_events.cc
    const metadata = plane.getEventMetadata(metadata_id);
    const metadata_name = if (metadata) |value| value.name else "";
    const metadata_display_name = if (metadata) |value| value.display_name else "";

    var event_name: StringValue = .{
        .text = if (metadata_display_name.len != 0) metadata_display_name else metadata_name,
    };

    scratch.reset();
    const args = &scratch.args;

    if (metadata_display_name.len != 0) {
        try putArg(args, allocator, "long_name", .{ .text = metadata_name });
    }

    if (metadata) |value| {
        try appendStats(allocator, plane, args, &event_name, value.stats.items);
    }
    try appendStats(allocator, plane, args, &event_name, event.stats.items);

    std.mem.sort(Arg, args.items, {}, argLessThan);

    try array_writer.nextItem(writer);
    try writer.writeAll("{\"ph\":\"X\",\"pid\":");
    try writer.print("{d}", .{plane.device_id});
    try writer.writeAll(",\"tid\":");
    try writer.print("{d}", .{resource_id});
    try writer.writeAll(",\"ts\":");
    var number_buf: [64]u8 = undefined;
    try writer.writeAll(formatPicosToMicros(&number_buf, eventTimestampPs(line, event)));
    try writer.writeAll(",\"dur\":");
    try writer.writeAll(formatPicosToMicros(&number_buf, eventDurationPs(event)));
    try writer.writeAll(",\"name\":");
    try writeJsonStringValue(writer, event_name);

    if (args.items.len != 0) {
        try writer.writeAll(",\"args\":{");
        for (args.items, 0..) |arg, index| {
            if (index != 0) try writer.writeByte(',');
            try writeJsonString(writer, arg.name);
            try writer.writeByte(':');
            try writeJsonStringValue(writer, arg.value);
        }
        try writer.writeByte('}');
    }

    try writer.writeByte('}');
}

fn appendStats(
    allocator: std.mem.Allocator,
    plane: *PlaneContext,
    args: *std.ArrayListUnmanaged(Arg),
    event_name: *StringValue,
    stats: []const XStat,
) !void {
    // Stat filtering and name lookup correspond to:
    // ../../xla/xla/tsl/profiler/utils/xplane_schema.cc
    for (stats) |stat| {
        const value = stat.value orelse continue;

        const metadata_id = stat.metadata_id;
        const behavior = try plane.statBehavior(allocator, metadata_id);
        if (behavior == .skip) continue;

        const stat_value = try stringValueFromStat(plane, value);
        if (behavior == .step_name) {
            event_name.* = stat_value;
        }

        const stat_name = if (plane.getStatMetadata(metadata_id)) |metadata|
            metadata.name
        else
            "";
        try putArg(args, allocator, stat_name, stat_value);
    }
}

fn putArg(
    args: *std.ArrayListUnmanaged(Arg),
    allocator: std.mem.Allocator,
    name: []const u8,
    value: StringValue,
) !void {
    for (args.items) |*arg| {
        if (std.mem.eql(u8, arg.name, name)) {
            arg.value = value;
            return;
        }
    }
    try args.append(allocator, .{ .name = name, .value = value });
}

fn stringValueFromStat(plane: *const PlaneContext, value: XStat.value_union) !StringValue {
    // Stringification intentionally matches XStatVisitor::ToString():
    // ../../xla/xla/tsl/profiler/utils/xplane_visitor.cc
    return switch (value) {
        .int64_value => |number| .{ .int64 = number },
        .uint64_value => |number| .{ .uint64 = number },
        .double_value => |number| .{ .double = number },
        .str_value => |text| .{ .text = text },
        .bytes_value => .opaque_bytes,
        .ref_value => |ref_value| .{ .text = try refStatName(plane, ref_value) },
    };
}

fn refStatName(plane: *const PlaneContext, ref_value: u64) ![]const u8 {
    const ref_metadata_id = std.math.cast(i64, ref_value) orelse return error.InvalidStatMetadataId;
    const metadata = plane.getStatMetadata(ref_metadata_id) orelse return "";
    return metadata.name;
}

fn writeJsonStringValue(writer: *std.Io.Writer, value: StringValue) !void {
    switch (value) {
        .text => |text| try writeJsonString(writer, text),
        .opaque_bytes => try writeJsonString(writer, kOpaqueBytesText),
        .int64 => |number| {
            var buffer: [64]u8 = undefined;
            const text = try std.fmt.bufPrint(&buffer, "{d}", .{number});
            try writeJsonString(writer, text);
        },
        .uint64 => |number| {
            var buffer: [64]u8 = undefined;
            const text = try std.fmt.bufPrint(&buffer, "{d}", .{number});
            try writeJsonString(writer, text);
        },
        .double => |number| {
            var buffer: [64]u8 = undefined;
            try writeJsonString(writer, formatDouble(&buffer, "%g", number));
        },
    }
}

fn writeJsonString(writer: *std.Io.Writer, text: []const u8) !void {
    try writer.writeByte('"');

    var chunk_start: usize = 0;
    for (text, 0..) |byte, index| {
        const escape = switch (byte) {
            '"' => "\\\"",
            '\\' => "\\\\",
            '\n' => "\\n",
            '\r' => "\\r",
            '\t' => "\\t",
            0x08 => "\\b",
            0x0c => "\\f",
            else => null,
        };
        if (escape) |escaped| {
            if (chunk_start < index) {
                try writer.writeAll(text[chunk_start..index]);
            }
            try writer.writeAll(escaped);
            chunk_start = index + 1;
            continue;
        }
        if (byte < 0x20) {
            if (chunk_start < index) {
                try writer.writeAll(text[chunk_start..index]);
            }
            try writeAsciiControlEscape(writer, byte);
            chunk_start = index + 1;
        }
    }

    if (chunk_start < text.len) {
        try writer.writeAll(text[chunk_start..]);
    }

    try writer.writeByte('"');
}

fn lineResourceId(line: *const XLine) !u32 {
    const display_id = line.display_id;
    const effective_id = if (display_id != 0) display_id else line.id;
    return wrapI64ToU32(effective_id);
}

fn lineDisplayName(line: *const XLine) []const u8 {
    if (line.display_name.len != 0) return line.display_name;
    return line.name;
}

fn eventTimestampPs(line: *const XLine, event: *const XEvent) u64 {
    const line_timestamp_ns = reinterpretSignedAsUnsigned64(line.timestamp_ns);
    const event_offset_ps = reinterpretSignedAsUnsigned64(eventOffsetPs(event));
    return line_timestamp_ns *% kPicosecondsPerNanosecond +% event_offset_ps;
}

// Like the generated C accessor, an unset offset (or num_occurrences) reads as 0.
fn eventOffsetPs(event: *const XEvent) i64 {
    const data = event.data orelse return 0;
    switch (data) {
        .offset_ps => |offset_ps| {
            return offset_ps;
        },
        .num_occurrences => {
            return 0;
        },
    }
}

fn eventDurationPs(event: *const XEvent) u64 {
    const duration_ps = reinterpretSignedAsUnsigned64(event.duration_ps);
    return @max(duration_ps, 1);
}

fn formatPicosToMicros(buffer: *[64]u8, picoseconds: u64) []const u8 {
    // The conversion and "%.17g" formatting are kept identical to:
    // ../../xla/xla/tsl/profiler/utils/math_utils.h
    // ../../xla/xla/tsl/profiler/utils/format_utils.h
    const microseconds = @as(f64, @floatFromInt(picoseconds)) / kPicosecondsPerMicrosecond;
    return formatDouble(buffer, "%.17g", microseconds);
}

fn formatDouble(buffer: *[64]u8, comptime fmt: [*:0]const u8, value: f64) []const u8 {
    const written = snprintf(buffer.ptr, buffer.len, fmt, value);
    if (written <= 0 or written >= buffer.len) unreachable;
    return buffer[0..@intCast(written)];
}

fn reinterpretSignedAsUnsigned64(value: i64) u64 {
    const same_bits: u64 = @bitCast(value);
    return same_bits;
}

fn wrapI64ToU32(value: i64) u32 {
    const unsigned_value = reinterpretSignedAsUnsigned64(value);
    return @truncate(unsigned_value);
}

fn writeAsciiControlEscape(writer: *std.Io.Writer, byte: u8) !void {
    const high_nibble = @as(usize, byte / 16);
    const low_nibble = @as(usize, byte % 16);

    try writer.writeAll("\\u00");
    try writer.writeByte(kHexDigits[high_nibble]);
    try writer.writeByte(kHexDigits[low_nibble]);
}

fn argLessThan(_: void, lhs: Arg, rhs: Arg) bool {
    return std.mem.order(u8, lhs.name, rhs.name) == .lt;
}

fn isInternalEventName(name: []const u8) bool {
    // Internal host-event filtering is derived from:
    // ../../xla/xla/tsl/profiler/utils/xplane_schema.cc
    inline for ([_][]const u8{
        "MemoryAllocation",
        "MemoryDeallocation",
        "PrefetchProduce",
        "PrefetchConsume",
        "ParallelInterleaveProduce",
        "ParallelInterleaveConsume",
        "ParallelInterleaveInitializeInput",
        "ParallelMapProduce",
        "ParallelMapConsume",
        "MapAndBatchProduce",
        "MapAndBatchConsume",
        "ParseExampleProduce",
        "ParseExampleConsume",
    }) |candidate| {
        if (std.mem.eql(u8, name, candidate)) return true;
    }
    return false;
}

fn classifyStatName(name: []const u8) StatBehavior {
    // Internal stat filtering and step_name handling are derived from:
    // ../../xla/xla/tsl/profiler/utils/xplane_schema.cc
    if (std.mem.eql(u8, name, "step_name")) return .step_name;
    inline for ([_][]const u8{
        "_pt",
        "_ct",
        "_p",
        "_c",
        "_r",
        "flops",
        "program_id",
        "symbol_id",
    }) |candidate| {
        if (std.mem.eql(u8, name, candidate)) return .skip;
    }
    return .emit;
}

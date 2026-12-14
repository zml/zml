//! Prints the device topology a process sees: every PJRT device of the job with
//! its attributes (coords, core_on_chip, slice/partition index, ...), and the
//! physical mesh ZML builds from them. Nothing is compiled.
//!
//!   topology                                     # single process
//!   topology --coordinator=10.0.0.1:8476 --process-index=0 --process-count=2

const std = @import("std");

const zml = @import("zml");
const stdx = zml.stdx;

pub const std_options: std.Options = .{
    .log_level = .info,
};

const log = std.log.scoped(.topology);

const Args = struct {
    coordinator: ?[]const u8 = null,
    process_index: usize = 0,
    process_count: usize = 1,

    pub const help =
        \\ Use topology [options]
        \\
        \\ Prints the PJRT devices of the job and the physical mesh built from them.
        \\
        \\ Options:
        \\   --coordinator=<ip:port>   Coordination service address (required with --process-count > 1)
        \\   --process-index=<number>  Index of this process (default: 0)
        \\   --process-count=<number>  Number of processes in the job (default: 1)
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;
    const args = stdx.flags.parse(init.minimal.args, Args);

    const target: zml.Target = if (zml.Target.isEnabled(.tpu))
        .tpu
    else if (zml.Target.isEnabled(.cuda))
        .cuda
    else if (zml.Target.isEnabled(.rocm))
        .rocm
    else
        .cpu;

    const distributed: ?*zml.Distributed = if (args.process_count > 1) try .init(allocator, .{
        .coordinator_address = try .parseLiteral(args.coordinator orelse return error.MissingCoordinator),
        .process_index = args.process_index,
        .process_count = args.process_count,
    }) else null;
    defer if (distributed) |d| d.deinit();

    const platform: *zml.Platform = try .init(allocator, io, target, .{ .distributed = if (distributed) |d| d.platformOptions() else null });
    defer platform.deinit(allocator, io);

    log.info("\n{f}", .{platform.fmtVerbose()});
    log.info("\n{f}", .{std.fmt.Alt(*const zml.Platform, formatGlobalDevices){ .data = platform }});
    log.info("\n{f}", .{platform.physical_mesh});
}

/// Every device of the job, including remote devices, which
/// `Platform.fmtVerbose` lists without attributes.
fn formatGlobalDevices(platform: *const zml.Platform, writer: *std.Io.Writer) std.Io.Writer.Error!void {
    const api = platform.pjrt_api;
    const devices = platform.pjrt_client.devices(api);
    try writer.print("pjrt devices ({d}, process {d}):\n", .{ devices.len, platform.processIndex() });
    for (devices) |device| {
        const desc = device.getDescription(api);
        try writer.print("- id={d} process={d} kind=\"{s}\"", .{ desc.id(api), desc.processIndex(api), desc.kind(api) });
        // PJRT reports local_hardware_id -1 for remote devices.
        if (device.isAddressable(api)) {
            try writer.print(" addressable local_hardware_id={d}\n", .{device.localHardwareId(api)});
        } else {
            try writer.writeAll(" remote\n");
        }
        for (desc.attributes(api)) |attr| {
            try writer.print("    {s}: ", .{attr.name()});
            switch (attr.value()) {
                .string => |v| try writer.print("\"{s}\"\n", .{v}),
                .int64 => |v| try writer.print("{d}\n", .{v}),
                .int64list => |v| try writer.print("{any}\n", .{v}),
                .float => |v| try writer.print("{d}\n", .{v}),
                .bool => |v| try writer.print("{}\n", .{v}),
            }
        }
    }
}

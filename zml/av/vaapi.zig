//! Hardware decode support from VAAPI, on Intel and AMD GPUs. Decode only: this build has no VAAPI encoders.

const std = @import("std");

const ffmpeg = @import("zml/av/ffmpeg");
const zml = @import("zml/core");

const Capabilities = @import("Capabilities.zig");

pub const Vendor = enum(u16) {
    intel = 0x8086,
    amd = 0x1002,
};

/// Opens the VAAPI device on `device`, a GPU from `vendor`.
pub fn openDevice(io: std.Io, vendor: Vendor, device: zml.platform.Device) !*ffmpeg.BufferRef {
    var path: [32:0]u8 = @splat(0);
    try renderNodePath(io, vendor, @intCast(device.localHardwareId()), &path);

    return try ffmpeg.HWDeviceType.VAAPI.create_device(&path, 0);
}

/// Writes the render node of the `ordinal`-th GPU from `vendor`, counting in PCI address order.
// shortcut: assumes HIP and Level Zero number GPUs in PCI address order and ignores *_VISIBLE_DEVICES; check on mi300 and an Intel host.
fn renderNodePath(io: std.Io, vendor: Vendor, ordinal: usize, path: *[32:0]u8) !void {
    const RenderNode = struct {
        pci_address: [16]u8,
        name: [16]u8,

        fn lessThan(_: void, left: @This(), right: @This()) bool {
            return std.mem.lessThan(u8, &left.pci_address, &right.pci_address);
        }
    };

    var drm = try std.Io.Dir.openDirAbsolute(io, "/sys/class/drm", .{ .iterate = true });
    defer drm.close(io);

    var nodes: [64]RenderNode = undefined;
    var node_count: usize = 0;
    var iterator = drm.iterate();
    while (try iterator.next(io)) |entry| {
        if (!std.mem.startsWith(u8, entry.name, "renderD") or node_count == nodes.len) {
            continue;
        }

        var file_path: [64]u8 = undefined;
        var vendor_text: [16]u8 = undefined;
        const vendor_path = try std.fmt.bufPrint(&file_path, "{s}/device/vendor", .{entry.name});
        const node_vendor = std.mem.trim(u8, try drm.readFile(io, vendor_path, &vendor_text), " \n");
        if (try std.fmt.parseInt(u16, node_vendor, 0) != @intFromEnum(vendor)) {
            continue;
        }

        var link: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const device_path = try std.fmt.bufPrint(&file_path, "{s}/device", .{entry.name});
        const link_length = try drm.readLink(io, device_path, &link);

        var node: RenderNode = .{ .pci_address = @splat(0), .name = @splat(0) };
        const pci_address = std.fs.path.basename(link[0..link_length]);
        @memcpy(node.pci_address[0..@min(pci_address.len, node.pci_address.len)], pci_address[0..@min(pci_address.len, node.pci_address.len)]);
        @memcpy(node.name[0..@min(entry.name.len, node.name.len)], entry.name[0..@min(entry.name.len, node.name.len)]);
        nodes[node_count] = node;
        node_count += 1;
    }

    if (ordinal >= node_count) {
        return error.RenderNodeNotFound;
    }

    std.mem.sort(RenderNode, nodes[0..node_count], {}, RenderNode.lessThan);

    const name = std.mem.sliceTo(&nodes[ordinal].name, 0);
    _ = try std.fmt.bufPrint(path, "/dev/dri/{s}", .{name});
}

const DeviceContext = extern struct {
    display: *anyopaque,
};

const entrypoint_vld = 1;

pub fn capabilities(context: *const ffmpeg.HWDeviceContext) Capabilities {
    const device_context: *const DeviceContext = @ptrCast(@alignCast(context.hwctx));

    // FFmpeg links libva, so this finds the copy already loaded.
    var libva = std.DynLib.open("libva.so.2") catch return .none;
    defer libva.close();

    const max_entrypoints = libva.lookup(*const fn (*anyopaque) callconv(.c) c_int, "vaMaxNumEntrypoints") orelse return .none;
    const query_entrypoints = libva.lookup(*const fn (*anyopaque, c_int, [*]c_int, *c_int) callconv(.c) c_int, "vaQueryConfigEntrypoints") orelse return .none;

    var entrypoints: [64]c_int = undefined;
    if (max_entrypoints(device_context.display) > entrypoints.len) {
        return .none;
    }

    var result: Capabilities = .none;
    for (std.enums.values(Capabilities.Codec)) |codec| {
        var entrypoint_count: c_int = 0;
        // An unsupported profile fails the query.
        if (query_entrypoints(device_context.display, profile(codec), &entrypoints, &entrypoint_count) != 0) {
            continue;
        }

        if (std.mem.indexOfScalar(c_int, entrypoints[0..@intCast(entrypoint_count)], entrypoint_vld) != null) {
            result.decode.insert(codec);
        }
    }

    return result;
}

/// VAProfile from va/va.h.
fn profile(codec: Capabilities.Codec) c_int {
    switch (codec) {
        .h264 => {
            return 6;
        },
        .hevc => {
            return 17;
        },
        .vp9 => {
            return 19;
        },
        .av1 => {
            return 32;
        },
    }
}

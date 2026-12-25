const std = @import("std");
const builtin = @import("builtin");

const bazel = @import("bazel");
const bazel_builtin = @import("bazel_builtin");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");
const stdx = @import("stdx");

pub const Capabilities = @import("Capabilities.zig");
const discovery = @import("discovery.zig");

test {
    _ = Capabilities;
    _ = discovery;
    if (comptime isEnabled()) std.testing.refAllDecls(@This());
}

const log = std.log.scoped(.@"zml/platforms/tpu");

pub fn isEnabled() bool {
    return platforms_options.tpu_enabled;
}

pub fn queryCapabilities(
    io: std.Io,
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) error{ Unavailable, UnsupportedArchitecture }!Capabilities {
    if (comptime !isEnabled()) return error.Unavailable;
    return discovery.queryCapabilities(io, api, device, description);
}

/// Check if running on Google Compute Engine, because TPUs will poll the
/// metadata server, hanging the process. So only do it on GCP.
/// Do it using the official method at:
/// https://cloud.google.com/compute/docs/instances/detect-compute-engine?hl=en#use_operating_system_tools_to_detect_if_a_vm_is_running_in
fn isOnGCP(io: std.Io) !bool {
    const GoogleComputeEngine = "Google Compute Engine";
    var buffer: [GoogleComputeEngine.len]u8 = undefined;
    return std.mem.eql(
        u8,
        GoogleComputeEngine,
        try std.Io.Dir.readFile(
            .cwd(),
            io,
            "/sys/devices/virtual/dmi/id/product_name",
            &buffer,
        ),
    );
}

pub fn load(allocator: std.mem.Allocator, io: std.Io) !*const pjrt.Api {
    _ = allocator;
    if (comptime !isEnabled()) {
        return error.Unavailable;
    }
    if (comptime builtin.os.tag != .linux) {
        return error.Unavailable;
    }
    if (!(isOnGCP(io) catch false)) {
        return error.Unavailable;
    }

    const r = try bazel.runfiles(bazel_builtin.current_repository);

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox_path = try r.rlocation("libzml_tpu/sandbox", &path_buf) orelse {
        log.err("Failed to find sandbox path for TPU runtime", .{});
        return error.FileNotFound;
    };

    return blk: {
        var lib_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const path = try stdx.Io.Dir.path.bufJoinZ(&lib_path_buf, &.{ sandbox_path, "lib", "libzml_tpu.so" });
        break :blk .loadFrom(path);
    };
}

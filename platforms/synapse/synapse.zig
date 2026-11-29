const std = @import("std");
const builtin = @import("builtin");

const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const log = std.log.scoped(.@"zml/platforms/synapse");

comptime {
    // ZML's retained C startup constructor calls the Zig runfiles initializer,
    // including when this plugin is loaded by an explicit filesystem path.
    _ = @import("bazel");
}

extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

pub fn isEnabled() bool {
    return platforms_options.synapse_enabled;
}

pub fn load(_: std.mem.Allocator, io: std.Io) !*const pjrt.Api {
    if (comptime !isEnabled() or builtin.os.tag != .linux or builtin.cpu.arch != .x86_64) return error.Unavailable;
    std.Io.Dir.accessAbsolute(io, "/dev/accel", .{ .read = true }) catch return error.Unavailable;

    // Synapse's compiler needs the native TPC kernel library even for graphs
    // containing only built-in operations. Preserve an explicit SDK override.
    if (setenv("GC_KERNEL_PATH", "/usr/lib/habanalabs/libtpc_kernels.so", 0) != 0) return error.SetEnvFailed;

    const plugin = std.c.getenv("ZML_SYNAPSE_PLUGIN") orelse "libpjrt_c_api_gaudi_plugin.so";
    log.info("Loading native Synapse plugin: {s}", .{plugin});
    return .loadFrom(std.mem.span(plugin));
}

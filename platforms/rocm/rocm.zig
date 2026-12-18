const std = @import("std");
const builtin = @import("builtin");

const bazel = @import("bazel");
const bazel_builtin = @import("bazel_builtin");
const c = @import("c");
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

const log = std.log.scoped(.@"zml/platforms/rocm");

var hip_runtime_handle: std.atomic.Value(?*anyopaque) = .init(null);

pub fn queryCapabilities(
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) error{ Unavailable, UnsupportedArchitecture, InvalidDeviceProperties }!Capabilities {
    if (comptime !isEnabled()) return error.Unavailable;
    const handle = hip_runtime_handle.load(.acquire) orelse {
        if (!builtin.is_test) log.err("Cannot query ROCm capabilities because the bundled HIP runtime is not loaded", .{});
        return error.Unavailable;
    };
    return discovery.queryCapabilities(api, device, description, handle);
}

pub fn isEnabled() bool {
    return platforms_options.rocm_enabled;
}

fn hasRocmDevices(io: std.Io) bool {
    inline for (&.{ "/dev/kfd", "/dev/dri" }) |path| {
        std.Io.Dir.accessAbsolute(io, path, .{ .read = true }) catch return false;
    }
    return true;
}

fn setupRocmEnv(rocm_data_dir: []const u8) !void {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    _ = c.setenv("ROCM_PATH", try stdx.Io.Dir.path.bufJoinZ(&buf, &.{rocm_data_dir}), 1); // must be zero terminated

    // Use one HIP graph stream to reduce cross-stream synchronization overhead.
    _ = c.setenv("DEBUG_HIP_FORCE_GRAPH_QUEUES", "1", 0);
    // Share one hardware queue per device so auxiliary barriers stay on the kernel queue.
    _ = c.setenv("GPU_MAX_HW_QUEUES", "1", 0);
    // Disable rocprofiler queue interposition to avoid its dispatch overhead outside profiling.
    _ = c.setenv("ROCPROFILER_QUEUE_INTERPOSITION", "0", 0);

    if (c.getenv("ROCPROFILER_LOG_LEVEL") == null) {
        // rocprofiler defaults to the `warning` log level, which can produce unnecessary log output.
        // Set the log level to `fatal` to suppress all but fatal error messages.
        _ = c.setenv("ROCPROFILER_LOG_LEVEL", "error", 0);
    }
}

pub fn load(allocator: std.mem.Allocator, io: std.Io) !*const pjrt.Api {
    _ = allocator;
    if (comptime !isEnabled()) {
        return error.Unavailable;
    }
    if (comptime builtin.os.tag != .linux) {
        return error.Unavailable;
    }
    if (!hasRocmDevices(io)) {
        return error.Unavailable;
    }

    const r = try bazel.runfiles(bazel_builtin.current_repository);

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox_path = try r.rlocation("libzml_rocm/sandbox", &path_buf) orelse {
        log.err("Failed to find sandbox path for ROCm runtime", .{});
        return error.FileNotFound;
    };

    try setupRocmEnv(sandbox_path);

    // We must load the PJRT plugin from the main thread.
    //
    // This is because libamdhip64.so use thread local storage as part of the static destructors...
    //
    // This destructor accesses a thread-local variable. If the destructor is
    // executed in a different thread than the one that originally called dlopen()
    // on the library, the thread-local storage (TLS) offset may be resolved
    // relative to the TLS base of the main thread, rather than the thread actually
    // executing the destructor. Accessing this variable results in a segmentation fault...
    const api: *const pjrt.Api = blk: {
        var lib_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const lib_path = try stdx.Io.Dir.path.bufJoinZ(&lib_path_buf, &.{ sandbox_path, "lib", "libzml_rocm.so" });
        break :blk try .loadFrom(lib_path);
    };

    if (hip_runtime_handle.load(.acquire) == null) {
        var hip_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const hip_path = try stdx.Io.Dir.path.bufJoinZ(&hip_path_buf, &.{ sandbox_path, "lib", "libamdhip64.so.7" });
        // Open the exact sandbox copy (reusing the already-loaded instance) and
        // pin it with NODELETE so discovery symbols remain valid for process lifetime.
        if (std.c.dlopen(hip_path, .{ .LAZY = true, .NODELETE = true })) |h| {
            hip_runtime_handle.store(h, .release);
        } else {
            log.warn("Failed to open bundled HIP runtime from {s}: {s}", .{ hip_path, std.c.dlerror() orelse "unknown loader error" });
        }
    }

    return api;
}

test "ROCm architectures match the bundled kernel packs and compiler" {
    if (comptime !isEnabled()) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const r = try bazel.runfiles(bazel_builtin.current_repository);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox_path = try r.rlocation("libzml_rocm/sandbox", &path_buf) orelse return error.FileNotFound;
    var lib_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const lib_path = try stdx.Io.Dir.path.bufJoinZ(&lib_path_buf, &.{ sandbox_path, "lib", "libamd_comgr.so.3" });
    var comgr = std.DynLib.open(lib_path) catch |err| {
        std.testing.failPrint("Could not load bundled COMGR from {s}: {s}\n", .{ lib_path, std.c.dlerror() orelse "unknown loader error" });
        return err;
    };
    defer comgr.close();

    // AMD COMGR's C ABI exposes its code generation targets without initializing HIP.
    const getIsaCount = comgr.lookup(*const fn (*usize) callconv(.c) c_uint, "amd_comgr_get_isa_count") orelse return error.MissingComgrSymbol;
    const getIsaName = comgr.lookup(*const fn (usize, *?[*:0]const u8) callconv(.c) c_uint, "amd_comgr_get_isa_name") orelse return error.MissingComgrSymbol;
    var count: usize = 0;
    try std.testing.expectEqual(0, getIsaCount(&count));
    var compiler_targets = std.StringHashMap(void).init(allocator);
    defer compiler_targets.deinit();
    for (0..count) |index| {
        var name: ?[*:0]const u8 = null;
        try std.testing.expectEqual(0, getIsaName(index, &name));
        const isa = std.mem.span(name orelse return error.MissingComgrIsaName);
        const target = std.mem.cutPrefix(u8, isa, "amdgcn-amd-amdhsa--") orelse continue;
        try compiler_targets.put(std.mem.sliceTo(target, ':'), {});
    }

    var sandbox = try std.Io.Dir.openDirAbsolute(io, sandbox_path, .{});
    defer sandbox.close(io);
    var kpacks = try sandbox.openDir(io, ".kpack", .{ .iterate = true });
    defer kpacks.close(io);

    // COMGR targets include legacy and generic ISAs. Kernel packs describe the
    // architectures for which the bundle ships vendor GPU kernels, which must
    // be covered by Capabilities.Arch; every Capabilities.Arch must also be a
    // valid COMGR code generation target (kpack ⊆ Arch ⊆ comgr_targets).
    const Arch = Capabilities.Arch;
    var matches = true;
    var it = kpacks.iterate();
    while (try it.next(io)) |entry| {
        const stem = std.mem.cutSuffix(u8, entry.name, ".kpack") orelse continue;
        const index = std.mem.lastIndexOf(u8, stem, "_gfx") orelse continue;
        const target = stem[index + 1 ..];
        if (!compiler_targets.contains(target)) {
            std.testing.failPrint("Bundled COMGR does not list kernel-pack target {s}\n", .{target});
            matches = false;
        }
        var bitcode_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const bitcode_path = try std.fmt.bufPrint(&bitcode_path_buf, "amdgcn/bitcode/oclc_isa_version_{s}.bc", .{target[3..]});
        sandbox.access(io, bitcode_path, .{ .read = true }) catch |err| {
            std.testing.failPrint("Bundled device bitcode for {s} is unavailable: {s}\n", .{ target, @errorName(err) });
            matches = false;
        };
        if (std.meta.stringToEnum(Arch, target) == null) {
            std.testing.failPrint("Bundled kernel-pack target {s} has no capability table\n", .{target});
            matches = false;
        }
    }
    for (std.enums.values(Arch)) |arch| {
        if (!compiler_targets.contains(@tagName(arch))) {
            std.testing.failPrint("Bundled COMGR does not list capability target {t}\n", .{arch});
            matches = false;
        }
    }
    try std.testing.expect(matches);
}

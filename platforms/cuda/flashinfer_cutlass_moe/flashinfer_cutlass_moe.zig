const std = @import("std");

const bazel = @import("bazel");
const bazel_builtin = @import("bazel_builtin");
const builtin = @import("builtin");
pub const c = @import("c");

pub const Activation = c.zml_fi_cutlass_moe_activation;
pub const Context = c.zml_fi_cutlass_moe_context;
pub const DType = c.zml_fi_cutlass_moe_dtype;
pub const Io = c.zml_fi_cutlass_moe_io;
pub const Runner = c.zml_fi_cutlass_moe_runner;
pub const RunnerOptions = c.zml_fi_cutlass_moe_runner_options;
pub const Status = c.zml_fi_cutlass_moe_status;
pub const Workspace = c.zml_fi_cutlass_moe_workspace;
pub const WorkspaceRequirements = c.zml_fi_cutlass_moe_workspace_requirements;

pub const abiVersionExpected = c.ZML_FI_CUTLASS_MOE_ABI_VERSION;

const AbiVersionFn = func("zml_fi_cutlass_moe_abi_version", fn () callconv(.c) u32);
const CompiledSmFn = func("zml_fi_cutlass_moe_compiled_sm", fn () callconv(.c) i32);
const LastErrorFn = func("zml_fi_cutlass_moe_last_error", fn () callconv(.c) [*c]const u8);
const DeviceIsSupportedFn = func("zml_fi_cutlass_moe_device_is_supported", fn (i32, [*c]u8) callconv(.c) Status);
const RunnerCreateFn = func("zml_fi_cutlass_moe_runner_create", fn ([*c]const RunnerOptions, [*c]?*Runner) callconv(.c) Status);
const RunnerDestroyFn = func("zml_fi_cutlass_moe_runner_destroy", fn (?*Runner) callconv(.c) void);
const GetTacticCountsFn = func("zml_fi_cutlass_moe_get_tactic_counts", fn (?*const Runner, [*c]i32, [*c]i32) callconv(.c) Status);
const GetTacticOccupancyFn = func("zml_fi_cutlass_moe_get_tactic_occupancy", fn (?*Runner, i32, [*c]i32) callconv(.c) Status);
const GetWorkspaceRequirementsFn = func("zml_fi_cutlass_moe_get_workspace_requirements", fn (?*Runner, [*c]const Context, [*c]WorkspaceRequirements) callconv(.c) Status);
const RunFn = func("zml_fi_cutlass_moe_run", fn (?*Runner, [*c]const Context, [*c]const Io, [*c]const Workspace, ?*anyopaque, i32, i32) callconv(.c) Status);

pub const Api = struct {
    library: std.DynLib,
    abiVersion: AbiVersionFn,
    compiledSm: CompiledSmFn,
    lastError: LastErrorFn,
    deviceIsSupported: DeviceIsSupportedFn,
    runnerCreate: RunnerCreateFn,
    runnerDestroy: RunnerDestroyFn,
    getTacticCounts: GetTacticCountsFn,
    getTacticOccupancy: GetTacticOccupancyFn,
    getWorkspaceRequirements: GetWorkspaceRequirementsFn,
    run: RunFn,

    var global_instance: ?Api = null;
};

/// Load libflashinfer_cutlass_moe_smXXX.so for the given SM version.
/// May return the following error:
/// * UnsupportedArch: only x86 and aarch64 are supported
/// * NotFound: the .so wasn't not found
/// * InvalidImplementation: the .so was found but the required symbols weren't.
pub fn load(allocator: std.mem.Allocator, io: std.Io, sm: u16) error{ UnsupportedArch, NotFound, InvalidImplementation }!void {
    _ = allocator;
    if (Api.global_instance) |*api| {
        if (api.compiledSm() != sm) return error.NotFound;
        return;
    }

    const runfiles = try bazel.runfiles(bazel_builtin.current_repository);
    var runfile_name_buffer: [160]u8 = undefined;
    const runfile_name = try libraryRunfile(sm, &runfile_name_buffer);
    var runfile_path_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const runfile_path = (try runfiles.rlocation(runfile_name, &runfile_path_buffer)) orelse
        return error.NotFound;

    // Preserve the producer library's $ORIGIN-relative dependency lookup when
    // the development repository exposes it through Bazel symlinks.
    var canonical_buffer: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const canonical_length = if (std.fs.path.isAbsolute(runfile_path))
        std.Io.Dir.realPathFileAbsolute(io, runfile_path, &canonical_buffer) catch return error.NotFound
    else
        std.Io.Dir.cwd().realPathFile(io, runfile_path, &canonical_buffer) catch return error.NotFound;

    const library_path = canonical_buffer[0..canonical_length];
    var library = std.DynLib.open(library_path) catch |err| {
        std.log.err("Failed to open FlashInfer CUTLASS MoE library {s}: {any}", .{ library_path, err });
        return error.NotFound;
    };
    errdefer library.close();

    const api: Api = .{
        .library = library,
        .abiVersion = library.lookup(AbiVersionFn, "zml_fi_cutlass_moe_abi_version") orelse
            return error.InvalidImplementation,
        .compiledSm = library.lookup(CompiledSmFn, "zml_fi_cutlass_moe_compiled_sm") orelse
            return error.InvalidImplementation,
        .lastError = library.lookup(LastErrorFn, "zml_fi_cutlass_moe_last_error") orelse
            return error.InvalidImplementation,
        .deviceIsSupported = library.lookup(DeviceIsSupportedFn, "zml_fi_cutlass_moe_device_is_supported") orelse
            return error.InvalidImplementation,
        .runnerCreate = library.lookup(RunnerCreateFn, "zml_fi_cutlass_moe_runner_create") orelse
            return error.InvalidImplementation,
        .runnerDestroy = library.lookup(RunnerDestroyFn, "zml_fi_cutlass_moe_runner_destroy") orelse
            return error.InvalidImplementation,
        .getTacticCounts = library.lookup(GetTacticCountsFn, "zml_fi_cutlass_moe_get_tactic_counts") orelse
            return error.InvalidImplementation,
        .getTacticOccupancy = library.lookup(GetTacticOccupancyFn, "zml_fi_cutlass_moe_get_tactic_occupancy") orelse
            return error.InvalidImplementation,
        .getWorkspaceRequirements = library.lookup(
            GetWorkspaceRequirementsFn,
            "zml_fi_cutlass_moe_get_workspace_requirements",
        ) orelse return error.InvalidImplementation,
        .run = library.lookup(RunFn, "zml_fi_cutlass_moe_run") orelse
            return error.InvalidImplementation,
    };
    if (api.abiVersion() != abiVersionExpected) return error.InvalidImplementation;

    if (api.compiledSm() != sm) return error.NotFound;
    Api.global_instance = api;
}

fn libraryRunfile(sm: u16, buffer: *[160]u8) error{UnsupportedArch}![]const u8 {
    if (comptime builtin.os.tag != .linux) return error.UnsupportedArch;
    const cpu_arch = comptime switch (builtin.cpu.arch) {
        .aarch64 => "arm64",
        .x86_64 => "amd64",
        else => return error.UnsupportedArch,
    };
    return std.fmt.bufPrint(
        buffer,
        "flashinfer_cutlass_moe_linux_{s}/lib/libflashinfer_cutlass_moe_sm{d}.so",
        .{ cpu_arch, sm },
    ) catch |e| switch (e) {
        error.NoSpaceLeft => unreachable,
    };
}

/// Returns MoE API for the given device.
/// `load` must have been called before.
/// May return following errors:
/// * error.UnsupportedArch -> the given device architecture isn't supported by the loaded API
/// * error.DeviceProbeFailed -> the device wasn't available, the test is unconclusive
pub fn apiForDevice(device: i32) error{ DeviceProbeFailed, UnsupportedArch }!*Api {
    if (Api.global_instance == null) @panic("flashinfer_cutlass_moe API wasn't loaded call `load` before `apiForDevice`");
    const api = &Api.global_instance.?;
    var supported: u8 = 0;
    const status = api.deviceIsSupported(device, &supported);
    if (status != c.ZML_FI_CUTLASS_MOE_STATUS_SUCCESS) {
        if (api.lastError()) |message| {
            std.log.err("FlashInfer CUTLASS MoE device probe failed: {s}", .{std.mem.span(message)});
        }
        return error.DeviceProbeFailed;
    }
    if (supported != 0) return api;
    return error.UnsupportedArch;
}

// Avoid Zig 0.17's incemental backend emmiting a reference to those functions when we only need the type.
// But when building with LLVM backend we check that the Zig types still match the C header.
fn func(comptime name: []const u8, comptime Fn: type) type {
    if (builtin.zig_backend == .stage2_llvm) {
        if (*const Fn != @TypeOf(&@field(c, name))) {
            @compileError("FlashInfer function type does not match the C ABI: " ++ name);
        }
    }
    return *const Fn;
}

test "select host and GPU architecture-specific FlashInfer CUTLASS MoE library" {
    const test_case = &.{
        .{
            .compat_version = 120,
            .expected = switch (builtin.cpu.arch) {
                .aarch64 => "flashinfer_cutlass_moe_linux_arm64/lib/libflashinfer_cutlass_moe_sm120.so",
                .x86_64 => "flashinfer_cutlass_moe_linux_amd64/lib/libflashinfer_cutlass_moe_sm120.so",
            },
        },
        .{
            .compat_version = 103,
            .expected = switch (builtin.cpu.arch) {
                .aarch64 => "flashinfer_cutlass_moe_linux_arm64/lib/libflashinfer_cutlass_moe_sm103.so",
                .x86_64 => "flashinfer_cutlass_moe_linux_amd64/lib/libflashinfer_cutlass_moe_sm103.so",
            },
        },
    };

    inline for (test_case) |t| {
        var buffer: [160]u8 = undefined;
        const path = try libraryRunfile(t.compat_version, &buffer);
        try std.testing.expectEqualStrings(t.expected, path);

        try load(std.testing.allocator, std.testing.io, 120);
        const api = if (Api.global_instance) |*value| value else return error.NotLoaded;
        try std.testing.expectEqual(@as(i32, 120), api.compiledSm());
    }
}

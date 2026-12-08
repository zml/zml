const std = @import("std");
const builtin = @import("builtin");

const bazel = @import("bazel");
const bazel_builtin = @import("bazel_builtin");
const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");
const stdx = @import("stdx");

pub const Capabilities = @import("Capabilities.zig");
const compat_probe = @import("compat_probe.zig");
const discovery = @import("discovery.zig");

test {
    _ = Capabilities;
    _ = discovery;
    if (comptime isEnabled()) std.testing.refAllDecls(@This());
}

const nvidiaLibsPath = "/cuda/";

const log = std.log.scoped(.@"zml/platforms/cuda");

pub fn queryCapabilities(
    io: std.Io,
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) error{ Unavailable, UnsupportedArchitecture, InvalidDeviceProperties }!Capabilities {
    if (comptime !isEnabled()) return error.Unavailable;

    return discovery.queryCapabilities(io, api, device, description);
}

fn findCudaSandbox(
    r: anytype,
    buffer: *[std.Io.Dir.max_path_bytes]u8,
) !?[]const u8 {
    const candidate = switch (builtin.cpu.arch) {
        .aarch64 => "libzml_cuda_linux_arm64/sandbox",
        .x86_64 => "libzml_cuda_linux_amd64/sandbox",
        else => return null,
    };
    return try r.rlocation(candidate, buffer);
}

pub fn isEnabled() bool {
    return platforms_options.cuda_enabled;
}

pub fn needsCudaCompat(io: std.Io, sandbox_path: []const u8) !bool {
    var buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const nvidia_compat_path = try stdx.Io.Dir.path.bufJoinZ(&buf, &.{ sandbox_path, "bin", "compat_probe" });

    var child = try std.process.spawn(io, .{
        .argv = &[_][]const u8{nvidia_compat_path},
        .cwd = .{ .path = sandbox_path },
        .stdin = .ignore,
        .stdout = .inherit,
        .stderr = .inherit,
    });
    defer child.kill(io);

    const res = child.wait(io) catch |err| {
        log.err("Failed to run CUDA compatibility probe: {any}", .{err});
        return err;
    };

    if (res != .exited) {
        return error.UnexpectedError;
    }

    const result: compat_probe.ExitCode = @fromBackingInt(@intCast(res.exited));

    return switch (result) {
        .Success => true,
        .SystemDriverMismatch, .CompatNotSupportedOnDevice => false,
        .UnexpectedError => blk: {
            log.err("CUDA compatibility probe returned unexpected error code", .{});
            break :blk false;
        },
    };
}

fn hasNvidiaDevice(io: std.Io) bool {
    for (&[_][]const u8{ "/dev/nvidiactl", "/dev/dxg" }) |dev| {
        std.Io.Dir.accessAbsolute(io, dev, .{ .read = true }) catch continue;
        return true;
    }
    return false;
}

fn hasCudaPathInLDPath() bool {
    const ldLibraryPath = std.c.getenv("LD_LIBRARY_PATH") orelse return false;
    return std.ascii.findIgnoreCase(std.mem.span(ldLibraryPath), nvidiaLibsPath) != null;
}

fn setupXlaGpuCudaDirFlag(allocator: std.mem.Allocator, sandbox: []const u8) !void {
    const xla_flags = std.c.getenv("XLA_FLAGS") orelse "";
    const new_xla_flagsZ = try std.fmt.allocPrintSentinel(allocator, "{s} --xla_gpu_cuda_data_dir={s}", .{ xla_flags, sandbox }, 0);
    _ = c.setenv("XLA_FLAGS", new_xla_flagsZ, 1);
}

pub fn load(allocator: std.mem.Allocator, io: std.Io) !*const pjrt.Api {
    // Ensures the compiler does accept the arch/feature matrix expose in Capabilities.
    if (comptime !isEnabled()) {
        return error.Unavailable;
    }
    if (comptime builtin.os.tag != .linux) {
        return error.Unavailable;
    }
    if (!hasNvidiaDevice(io)) {
        return error.Unavailable;
    }
    if (hasCudaPathInLDPath()) {
        log.warn("Detected {s} in LD_LIBRARY_PATH. This can lead to undefined behaviors and crashes", .{nvidiaLibsPath});
    }

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const r = try bazel.runfiles(bazel_builtin.current_repository);

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox_path = try findCudaSandbox(r, &path_buf) orelse {
        log.err("Failed to find sandbox path for CUDA runtime", .{});
        return error.FileNotFound;
    };

    // CUDA path has to be set _before_ loading the PJRT plugin.
    // See https://github.com/openxla/xla/issues/21428
    try setupXlaGpuCudaDirFlag(arena.allocator(), sandbox_path);

    {
        const needs_cuda_compat = needsCudaCompat(io, sandbox_path) catch |err| blk: {
            log.err("CUDA compatibility probe failed, disabling CUDA Compat: {any}", .{err});
            break :blk false;
        };

        if (needs_cuda_compat) {
            log.info("Detected NVIDIA GPU that requires CUDA compatibility libraries.", .{});
            var lib_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
            const path = try stdx.Io.Dir.path.bufJoinZ(&lib_path_buf, &.{ sandbox_path, "lib", "compat", "libcuda.so.1" });
            if (std.c.dlopen(path, .{ .NOW = true })) |_| {
                log.info("Loaded CUDA compatibility libraries.", .{});
            } else {
                log.warn("Failed to load CUDA compatibility library from {s}: {s}", .{ path, std.c.dlerror() orelse "unknown loader error" });
            }
        }
    }

    var plugin_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const path = try stdx.Io.Dir.path.bufJoinZ(&plugin_path_buf, &.{ sandbox_path, "lib", "libzml_cuda.so" });
    return .loadFrom(path);
}

test "CUDA architectures match the bundled ptxas" {
    if (comptime !isEnabled()) return error.SkipZigTest;

    const r = try bazel.runfiles(bazel_builtin.current_repository);
    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox = try findCudaSandbox(r, &path_buf) orelse return error.FileNotFound;
    const result = try std.process.run(std.testing.allocator, std.testing.io, .{
        .cwd = .{ .path = sandbox },
        .argv = &.{ "./bin/ptxas", "--list-arch" },
    });
    defer std.testing.allocator.free(result.stdout);
    defer std.testing.allocator.free(result.stderr);
    if (!result.term.success()) {
        std.testing.failPrint("ptxas --list-arch {f}\n{s}", .{ result.term, result.stderr });
        return error.TestUnexpectedResult;
    }

    const Arch = Capabilities.Arch;
    var zml_only: std.EnumSet(Arch) = .full;
    var matches = true;
    var targets = std.mem.tokenizeAny(u8, result.stdout, " \t\r\n");
    while (targets.next()) |target| {
        const sm = try std.fmt.parseInt(u16, target, 10);
        if (std.enums.fromInt(Arch, sm)) |arch| {
            zml_only.remove(arch);
        } else {
            std.testing.failPrint("Only ptxas lists sm{d}\n", .{sm});
            matches = false;
        }
    }
    var it = zml_only.iterator();
    while (it.next()) |arch| {
        std.testing.failPrint("Only Capabilities.Arch lists {t}\n", .{arch});
        matches = false;
    }
    try std.testing.expect(matches);
}

// Ensures the compiler does accept the arch/feature matrix expose in Capabilities.
test "CUDA instruction feature table matches the bundled ptxas" {
    if (comptime !isEnabled()) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const r = try bazel.runfiles(bazel_builtin.current_repository);
    var sandbox_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox = try findCudaSandbox(r, &sandbox_buf) orelse return error.FileNotFound;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var tmp_dir_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const tmp_dir_len = try tmp.dir.realPath(io, &tmp_dir_buf);
    var ptx_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const ptx_path = try stdx.Io.Dir.path.bufJoin(&ptx_path_buf, &.{ tmp_dir_buf[0..tmp_dir_len], "probe.ptx" });

    const Probe = struct {
        fn run(alloc: std.mem.Allocator, probe_io: std.Io, args: struct {
            sandbox: []const u8,
            tmp_dir: std.Io.Dir,
            ptx_path: []const u8,
            ptx_version: []const u8,
            target: []const u8,
            body: []const u8,
        }) !struct { ok: bool, stderr: []u8 } {
            var ptx_buf: [4096]u8 = undefined;
            const ptx = try std.fmt.bufPrint(&ptx_buf,
                \\.version {s}
                \\.target {s}
                \\.address_size 64
                \\.visible .entry probe(.param .u64 out) {{
                \\{s}
                \\}}
                \\
            , .{ args.ptx_version, args.target, args.body });
            try args.tmp_dir.writeFile(probe_io, .{
                .sub_path = "probe.ptx",
                .data = ptx,
            });
            const result = try std.process.run(alloc, probe_io, .{
                .cwd = .{ .path = args.sandbox },
                .argv = &.{ "./bin/ptxas", "-arch", args.target, "-o", "/dev/null", args.ptx_path },
            });
            defer alloc.free(result.stdout);
            return .{ .ok = result.term.success(), .stderr = result.stderr };
        }
    };

    const ptx_version = for ([_][]const u8{
        "10.0", "9.9", "9.8", "9.7", "9.6", "9.5", "9.4", "9.3", "9.2", "9.1", "9.0", "8.9", "8.8", "8.7",
    }) |ver| {
        const res = try Probe.run(allocator, io, .{
            .sandbox = sandbox,
            .tmp_dir = tmp.dir,
            .ptx_path = ptx_path,
            .ptx_version = ver,
            .target = "sm_75",
            .body = "    ret;",
        });
        defer allocator.free(res.stderr);
        if (res.ok) break ver;
    } else {
        std.testing.failPrint("Could not determine bundled ptxas PTX ISA version\n", .{});
        return error.TestUnexpectedResult;
    };

    const tcgen05_load_reduce_body = comptime blk: {
        @setEvalBranchQuota(20_000);
        var regs: []const u8 = "";
        for (0..64) |i| {
            regs = regs ++ (if (i == 0) "" else ", ") ++ std.fmt.comptimePrint("%f{d}", .{i});
        }
        break :blk
        \\    .reg .b32 %r0;
        \\    .reg .f32 %f<65>;
        \\    .reg .u64 %p;
        \\    mov.b32 %r0, 0;
        \\    tcgen05.ld.red.sync.aligned.32x32b.x64.max.f32 {
        ++ regs ++
            \\}, %f64, [%r0];
            \\    ld.param.u64 %p, [out];
            \\    st.global.f32 [%p], %f64;
            \\    ret;
        ;
    };

    // m8n8k16 is the INT8 shape shared by SM75 and later targets.
    const warp_mma_int8_body =
        \\    .reg .b32 %r<4>;
        \\    .reg .u64 %p;
        \\    ld.param.u64 %p, [out];
        \\    ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%p];
        \\    mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%r2, %r3}, {%r0}, {%r1}, {%r2, %r3};
        \\    st.global.v2.b32 [%p], {%r2, %r3};
        \\    ret;
    ;

    const warp_block_scaled_mma_body =
        \\    .reg .f32 %f<4>;
        \\    .reg .b32 %r<8>;
        \\    .reg .b16 %h<2>;
        \\    .reg .u64 %p;
        \\    mov.f32 %f0, 0f00000000;
        \\    mov.f32 %f1, 0f00000000;
        \\    mov.f32 %f2, 0f00000000;
        \\    mov.f32 %f3, 0f00000000;
        \\    mov.b32 %r0, 0;
        \\    mov.b32 %r1, 0;
        \\    mov.b32 %r2, 0;
        \\    mov.b32 %r3, 0;
        \\    mov.b32 %r4, 0;
        \\    mov.b32 %r5, 0;
        \\    mov.b32 %r6, 0;
        \\    mov.b32 %r7, 0;
        \\    mov.b16 %h0, 0;
        \\    mov.b16 %h1, 0;
        \\    mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3}, {%r6}, {%h0, %h1}, {%r7}, {%h0, %h1};
        \\    ld.param.u64 %p, [out];
        \\    st.global.f32 [%p], %f0;
        \\    ret;
    ;

    const async_copy_body =
        \\    .shared .align 16 .b8 smem[16];
        \\    .reg .u64 %p;
        \\    .reg .u32 %s;
        \\    ld.param.u64 %p, [out];
        \\    mov.u32 %s, smem;
        \\    cp.async.ca.shared.global [%s], [%p], 4;
        \\    cp.async.commit_group;
        \\    cp.async.wait_all;
        \\    ret;
    ;

    const split_barrier_body =
        \\    .shared .align 8 .b64 bar;
        \\    .reg .u32 %s;
        \\    mov.u32 %s, bar;
        \\    mbarrier.init.shared.b64 [%s], 1;
        \\    ret;
    ;

    const warp_reduce_body =
        \\    .reg .u32 %r<2>;
        \\    .reg .u64 %p;
        \\    mov.u32 %r0, 1;
        \\    redux.sync.add.u32 %r1, %r0, 0xffffffff;
        \\    ld.param.u64 %p, [out];
        \\    st.global.u32 [%p], %r1;
        \\    ret;
    ;

    const clc_body =
        \\    .shared .align 16 .b8 res[16];
        \\    .shared .align 8 .b64 bar;
        \\    .reg .u32 %s0, %s1;
        \\    mov.u32 %s0, res;
        \\    mov.u32 %s1, bar;
        \\    clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes.b128 [%s0], [%s1];
        \\    ret;
    ;

    const wgmma_body =
        \\    .reg .f32 %f<32>;
        \\    .reg .u64 %d;
        \\    .reg .u64 %p;
        \\    mov.u64 %d, 0;
        \\    wgmma.fence.sync.aligned;
        \\    wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%f0,%f1,%f2,%f3,%f4,%f5,%f6,%f7,%f8,%f9,%f10,%f11,%f12,%f13,%f14,%f15,%f16,%f17,%f18,%f19,%f20,%f21,%f22,%f23,%f24,%f25,%f26,%f27,%f28,%f29,%f30,%f31}, %d, %d, 0, 1, 1, 0, 0;
        \\    wgmma.commit_group.sync.aligned;
        \\    wgmma.wait_group.sync.aligned 0;
        \\    ld.param.u64 %p, [out];
        \\    st.global.f32 [%p], %f0;
        \\    ret;
    ;

    const tcgen05_body =
        \\    .shared .align 4 .b32 dst;
        \\    .reg .u32 %s;
        \\    mov.u32 %s, dst;
        \\    tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%s], 32;
        \\    tcgen05.dealloc.cta_group::1.sync.aligned.b32 0, 32;
        \\    ret;
    ;

    const tcgen05_int8_body =
        \\    .reg .b32 %r;
        \\    .reg .b64 %desc;
        \\    .reg .pred %p;
        \\    mov.b32 %r, 0;
        \\    mov.b64 %desc, 0;
        \\    mov.pred %p, 0;
        \\    tcgen05.mma.cta_group::1.kind::i8 [%r], %desc, %desc, %r, %p;
        \\    ret;
    ;

    const pdl_body =
        \\    griddepcontrol.wait;
        \\    griddepcontrol.launch_dependents;
        \\    ret;
    ;

    // PTX acceptance checks instruction availability. It cannot establish
    // Tensor Core acceleration or whether ptxas fuses DPX operations.
    const FeatureProbe = struct { feature: Capabilities.Feature, body: []const u8 };
    const probes = [_]FeatureProbe{
        .{ .feature = .async_copy, .body = async_copy_body },
        .{ .feature = .split_barrier, .body = split_barrier_body },
        .{ .feature = .warp_reduce, .body = warp_reduce_body },
        .{ .feature = .cluster_launch_control, .body = clc_body },
        .{ .feature = .warp_mma_int8, .body = warp_mma_int8_body },
        .{ .feature = .wgmma, .body = wgmma_body },
        .{ .feature = .tcgen05, .body = tcgen05_body },
        .{ .feature = .tcgen05_int8, .body = tcgen05_int8_body },
        .{ .feature = .warp_block_scaled_mma, .body = warp_block_scaled_mma_body },
        .{ .feature = .tcgen05_load_reduce, .body = tcgen05_load_reduce_body },
        .{ .feature = .programmatic_dependent_launch, .body = pdl_body },
    };

    var matches = true;
    for (std.enums.values(Capabilities.Arch)) |arch| {
        var target_buf: [16]u8 = undefined;
        const target = try std.fmt.bufPrint(&target_buf, "sm_{d}{s}", .{
            @backingInt(arch),
            if (arch.major() >= 9) "a" else "",
        });
        const baseline = try Probe.run(allocator, io, .{
            .sandbox = sandbox,
            .tmp_dir = tmp.dir,
            .ptx_path = ptx_path,
            .ptx_version = ptx_version,
            .target = target,
            .body = "    ret;",
        });
        defer allocator.free(baseline.stderr);
        if (!baseline.ok) {
            std.testing.failPrint("Baseline PTX failed for {s} (ptx {s}):\n{s}\n", .{ target, ptx_version, baseline.stderr });
            return error.TestUnexpectedResult;
        }

        const caps: Capabilities = .{
            .arch = arch,
            .sm_count = 0,
            .l2_cache_bytes = 0,
            .max_threads_per_block = 0,
            .max_block_dimensions = .{ 0, 0, 0 },
            .max_grid_dimensions = .{ 0, 0, 0 },
            .max_threads_per_sm = 0,
            .max_blocks_per_sm = 0,
            .registers_per_sm = 0,
            .registers_per_block = 0,
            .max_static_shared_memory_per_block = 0,
            .max_shared_memory_per_block = 0,
            .reserved_shared_memory_per_block = 0,
            .shared_memory_per_sm = 0,
            .cooperative_launch = false,
            .cluster_launch = false,
            .tensor_map_access = false,
        };
        for (probes) |probe| {
            const expected = caps.supports(probe.feature);
            const res = try Probe.run(allocator, io, .{
                .sandbox = sandbox,
                .tmp_dir = tmp.dir,
                .ptx_path = ptx_path,
                .ptx_version = ptx_version,
                .target = target,
                .body = probe.body,
            });
            defer allocator.free(res.stderr);
            if (res.ok != expected) {
                std.testing.failPrint("Feature {t} mismatch on {s}: table={any}, ptxas={any}\n{s}\n", .{
                    probe.feature, target, expected, res.ok, res.stderr,
                });
                matches = false;
            }
        }
    }
    try std.testing.expect(matches);
}

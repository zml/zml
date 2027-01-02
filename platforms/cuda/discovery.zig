const std = @import("std");
const builtin = @import("builtin");

const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");

const Capabilities = @import("Capabilities.zig");
const Arch = Capabilities.Arch;

const KiB = 1024;
const log = std.log.scoped(.@"zml/platforms/cuda");

const QueryError = error{ Unavailable, UnsupportedArchitecture, InvalidDeviceProperties };

fn fail(err: anytype, comptime fmt: []const u8, args: anytype) @TypeOf(err) {
    // Zig's test runner counts log.err as a failure even in expectError cases.
    if (!builtin.is_test) log.err(fmt, args);
    return err;
}

/// Query the addressable PJRT device without creating or changing a CUDA context.
pub fn queryCapabilities(
    io: std.Io,
    api: *const pjrt.Api,
    device: *const pjrt.Device,
    description: *const pjrt.DeviceDescription,
) QueryError!Capabilities {
    // Our StreamExecutor plugin uses CUDA ordinals relative to CUDA_VISIBLE_DEVICES.
    // This assumes PJRT visible_devices filtering is not remapping ordinals independently
    // of CUDA_VISIBLE_DEVICES (if enabled in CreateOptions.XlaGpu, device matching would
    // need PCI bus ID or UUID lookup instead of cuDeviceGet(ordinal)).
    const ordinal = device.localHardwareId(api);
    const reported = try PjrtProperties.read(ordinal, description.attributes(api));
    const driver = try DriverApi.get(io);
    return resolve(driver, ordinal, reported);
}

// Each required query below is backed by XLA's CudaExecutor::CreateDeviceDescription
// (which already fails or unwraps `.value()` before queryCapabilities runs) and/or is
// needed for valid kernel selection, launch bounds, or occupancy.
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/stream_executor/cuda/cuda_executor.cc#L1959-L2179
fn resolve(driver: DriverApi, ordinal: i32, reported: PjrtProperties) QueryError!Capabilities {
    // XLA already fails CreateDeviceDescription if cuDeviceGet fails; required for all driver queries below.
    const device = try driver.deviceGet(ordinal);
    const arch = reported.arch;
    // Supported by every SM75+ driver and required by XLA (GetComputeCapability); verifies ordinal matches PJRT's arch.
    const major = try driver.required(device, .COMPUTE_CAPABILITY_MAJOR);
    const minor = try driver.required(device, .COMPUTE_CAPABILITY_MINOR);
    if (major != arch.major() or minor != arch.minor()) {
        return fail(
            error.InvalidDeviceProperties,
            "Device {d} compute capability differs between PJRT ({t}) and CUDA ({d}.{d})",
            .{ device, arch, major, minor },
        );
    }

    // Supported by every SM75+ driver, unwrapped by XLA and mirrored in PJRT core_count.
    // Both sources count visible SMs; neither zero nor a nominal SKU count is usable for sizing persistent grids.
    const sm_count = try driver.partitionLimit(device, .MULTIPROCESSOR_COUNT, reported.sm_count);
    // Supported by every SM75+ driver (positive on all SM75+ GPUs) and unwrapped by XLA.
    const l2_cache_bytes = try driver.capacity(device, .L2_CACHE_SIZE);
    // Supported since CUDA 10.0 (every SM75+ driver), unwrapped by XLA and mirrored in PJRT; critical to budget dynamic SMEM.
    // XLA raises CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES automatically on launch and rejects launches above this limit
    // (MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK is intentionally omitted until XLA wires oversized shared memory mode).
    const max_shared_per_block = try driver.partitionLimit(device, .MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, reported.max_shared_memory_per_block);
    // Supported since CUDA 11.0 and unwrapped by XLA; critical for exact SMEM occupancy (0 on SM75, >=1 KiB on SM80+).
    const reserved = try driver.required(device, .RESERVED_SHARED_MEMORY_PER_BLOCK);
    // Supported by every SM75+ driver and unwrapped by XLA; critical for multi-block SMEM residency and validating per-block limits.
    const per_sm = try driver.capacity(device, .MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
    // Supported by every SM75+ driver and unwrapped by XLA; bounds static `.shared` allocations (e.g. CuTe allocSmem),
    // which remain capped here even when XLA opts dynamic shared memory in.
    const max_static_shared_per_block = try driver.capacity(device, .MAX_SHARED_MEMORY_PER_BLOCK);

    // Supported by every SM75+ driver and unwrapped by XLA; critical to validate kernel block sizes.
    const threads_per_block = try driver.capacity(device, .MAX_THREADS_PER_BLOCK);
    // Supported by every SM75+ driver and unwrapped by XLA; critical for maxWarpsPerSm and thread-limited occupancy.
    const threads_per_sm = try driver.capacity(device, .MAX_THREADS_PER_MULTIPROCESSOR);
    if (threads_per_sm < threads_per_block or threads_per_sm % Capabilities.warp_size != 0) {
        return fail(
            error.InvalidDeviceProperties,
            "Device {d} has inconsistent thread limits ({d} per SM, {d} per block, {d} per warp)",
            .{ device, threads_per_sm, threads_per_block, Capabilities.warp_size },
        );
    }

    // Supported by every SM75+ driver and unwrapped by XLA; critical to compute register-limited occupancy.
    const registers_per_sm = try driver.capacity(device, .MAX_REGISTERS_PER_MULTIPROCESSOR);

    var caps: Capabilities = .{
        .arch = arch,
        .sm_count = sm_count,
        .l2_cache_bytes = l2_cache_bytes,
        .max_threads_per_block = threads_per_block,
        // Supported by every SM75+ driver and unwrapped by XLA; critical to validate per-axis block dimensions.
        .max_block_dimensions = .{
            try driver.capacity(device, .MAX_BLOCK_DIM_X),
            try driver.capacity(device, .MAX_BLOCK_DIM_Y),
            try driver.capacity(device, .MAX_BLOCK_DIM_Z),
        },
        // Supported by every SM75+ driver and required by XLA (FillBlockDimLimit); critical to validate and remap launch grids.
        .max_grid_dimensions = .{
            try driver.capacity(device, .MAX_GRID_DIM_X),
            try driver.capacity(device, .MAX_GRID_DIM_Y),
            try driver.capacity(device, .MAX_GRID_DIM_Z),
        },
        .max_threads_per_sm = threads_per_sm,
        // Supported since CUDA 11.0 and unwrapped by XLA; critical upper bound for resident blocks per SM.
        .max_blocks_per_sm = try driver.capacity(device, .MAX_BLOCKS_PER_MULTIPROCESSOR),
        .registers_per_sm = registers_per_sm,
        // Supported by every SM75+ driver and unwrapped by XLA; critical to bound per-block register usage.
        .registers_per_block = try driver.capacity(device, .MAX_REGISTERS_PER_BLOCK),
        .max_static_shared_memory_per_block = max_static_shared_per_block,
        .max_shared_memory_per_block = max_shared_per_block,
        .reserved_shared_memory_per_block = reserved,
        .shared_memory_per_sm = per_sm,
        .cooperative_launch = false,
        .cluster_launch = false,
        .tensor_map_access = false,
    };

    // maxResidentBlocksPerSm rounds (shared_memory_bytes + reserved) up to
    // sharedMemoryAllocationBytes(); floor usable_per_sm to that granularity
    // so any block <= max_shared_memory_per_block always fits at least 1 CTA/SM.
    const usable_per_sm = std.mem.alignBackward(u32, caps.shared_memory_per_sm, caps.sharedMemoryAllocationBytes());
    if (caps.reserved_shared_memory_per_block >= usable_per_sm) {
        return fail(
            error.InvalidDeviceProperties,
            "Device {d} reserves {d} bytes per block but only {d} bytes of shared memory are usable per SM",
            .{ device, caps.reserved_shared_memory_per_block, usable_per_sm },
        );
    }
    caps.max_shared_memory_per_block = clamp(device, .MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, caps.max_shared_memory_per_block, usable_per_sm - caps.reserved_shared_memory_per_block);
    caps.max_static_shared_memory_per_block = clamp(device, .MAX_SHARED_MEMORY_PER_BLOCK, caps.max_static_shared_memory_per_block, caps.max_shared_memory_per_block);
    caps.max_block_dimensions = .{
        clamp(device, .MAX_BLOCK_DIM_X, caps.max_block_dimensions[0], threads_per_block),
        clamp(device, .MAX_BLOCK_DIM_Y, caps.max_block_dimensions[1], threads_per_block),
        clamp(device, .MAX_BLOCK_DIM_Z, caps.max_block_dimensions[2], threads_per_block),
    };
    caps.registers_per_block = clamp(device, .MAX_REGISTERS_PER_BLOCK, caps.registers_per_block, registers_per_sm);

    // Driver support is independent of the toolkit we build against. The
    // CUDA driver can reject unknown attributes. Only advertise optional
    // launch modes on affirmative reports. Clusters and tensor maps start
    // with Hopper.
    // https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html
    const hopper_or_later = major >= 9;
    caps.cooperative_launch = driver.boolean(device, .COOPERATIVE_LAUNCH);
    caps.cluster_launch = hopper_or_later and driver.boolean(device, .CLUSTER_LAUNCH);
    caps.tensor_map_access = hopper_or_later and driver.boolean(device, .TENSOR_MAP_ACCESS_SUPPORTED);
    return caps;
}

fn clamp(device: c.CUdevice, comptime name: @EnumLiteral(), value: u32, limit: u32) u32 {
    if (value <= limit) return value;
    log.warn("Device {d} limiting {t} from {d} to {d}", .{ device, name, value, limit });
    return limit;
}

const DriverApi = struct {
    cu_device_get: @TypeOf(&c.cuDeviceGet),
    cu_device_get_attribute: @TypeOf(&c.cuDeviceGetAttribute),

    var mutex: std.Io.Mutex = .init;
    var cached: ?DriverApi = null;

    fn get(io: std.Io) error{Unavailable}!DriverApi {
        mutex.lockUncancelable(io);
        defer mutex.unlock(io);

        if (cached) |api| return api;
        const api = try open();
        cached = api;
        return api;
    }

    fn open() error{Unavailable}!DriverApi {
        // Resolve PJRT's libcuda.so.1 dependency after plugin initialization.
        // The compatibility library can differ from the driver PJRT selected.
        const handle = std.c.dlopen("libcuda.so.1", .{ .LAZY = true, .NOLOAD = true }) orelse
            return fail(error.Unavailable, "Could not open PJRT's libcuda.so.1 ({s})", .{std.c.dlerror() orelse "driver not loaded"});

        var driver: std.DynLib = .{ .inner = .{ .handle = handle } };
        // Keep the NOLOAD reference alive while the cached function pointers live.
        errdefer driver.close();

        // Core CUDA Driver API entry points (CUDA 2.0+, already used by XLA); required for all device queries.
        const cu_init = try lookup(&driver, "cuInit");
        const cu_device_get = try lookup(&driver, "cuDeviceGet");
        const cu_device_get_attribute = try lookup(&driver, "cuDeviceGetAttribute");
        const status = cu_init(0);
        if (status != c.CUDA_SUCCESS) return fail(error.Unavailable, "cuInit failed with CUDA error {d}", .{status});
        return .{
            .cu_device_get = cu_device_get,
            .cu_device_get_attribute = cu_device_get_attribute,
        };
    }

    fn lookup(driver: *std.DynLib, comptime name: [:0]const u8) error{Unavailable}!@TypeOf(&@field(c, name)) {
        return driver.lookup(@TypeOf(&@field(c, name)), name) orelse
            fail(error.Unavailable, "Missing required symbol {s} in libcuda.so.1", .{name});
    }

    fn deviceGet(self: DriverApi, ordinal: i32) error{InvalidDeviceProperties}!c.CUdevice {
        var device: c.CUdevice = undefined;
        const status = self.cu_device_get(&device, ordinal);
        if (status != c.CUDA_SUCCESS) return fail(
            error.InvalidDeviceProperties,
            "cuDeviceGet({d}) failed with CUDA error {d}",
            .{ ordinal, status },
        );
        return device;
    }

    const Attribute = struct {
        status: c.CUresult,
        value: c_int,

        fn positive(self: Attribute) ?u32 {
            return if (self.status == c.CUDA_SUCCESS and self.value > 0) @intCast(self.value) else null;
        }

        pub fn format(self: Attribute, writer: *std.Io.Writer) std.Io.Writer.Error!void {
            if (self.status != c.CUDA_SUCCESS) return writer.print("query failed with CUDA error {d}", .{self.status});
            try writer.print("returned {d}", .{self.value});
        }
    };

    fn attribute(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral()) Attribute {
        var value: c_int = 0;
        const status = self.cu_device_get_attribute(&value, @field(c, "CU_DEVICE_ATTRIBUTE_" ++ @tagName(name)), device);
        return .{ .status = status, .value = value };
    }

    fn required(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral()) !u32 {
        const attr = self.attribute(device, name);
        if (attr.status != c.CUDA_SUCCESS or attr.value < 0) {
            return fail(
                error.InvalidDeviceProperties,
                "Device {d} {t} {f}, expected a nonnegative value",
                .{ device, name, attr },
            );
        }
        return @intCast(attr.value);
    }

    fn capacity(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral()) !u32 {
        const attr = self.attribute(device, name);
        return attr.positive() orelse fail(
            error.InvalidDeviceProperties,
            "Device {d} {t} {f}, expected a positive capacity",
            .{ device, name, attr },
        );
    }

    fn partitionLimit(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral(), reported: ?u32) !u32 {
        const attr = self.attribute(device, name);
        const driver = attr.positive() orelse {
            const value = reported orelse return fail(
                error.InvalidDeviceProperties,
                "Device {d} {t} {f} and PJRT supplied no valid value",
                .{ device, name, attr },
            );
            log.warn("Device {d} {t} {f}, using PJRT value {d}", .{ device, name, attr, value });
            return value;
        };

        const other = reported orelse driver;
        const value = @min(driver, other);
        if (other != driver) {
            log.warn(
                "Device {d} {t} differs between CUDA ({d}) and PJRT ({d}), using {d}",
                .{ device, name, driver, other, value },
            );
        }
        return value;
    }

    fn boolean(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral()) bool {
        const attr = self.attribute(device, name);
        if (attr.status != c.CUDA_SUCCESS or attr.value < 0) {
            log.warn("Device {d} {t} {f}, assuming unsupported", .{ device, name, attr });
            return false;
        }
        return attr.value != 0;
    }
};

// StreamExecutorGpuTopologyDescription::SetupDeviceDescription mirrors the
// driver values for full devices. Preserve a smaller PJRT partition if present.
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/pjrt/gpu/se_gpu_topology_description.cc#L73-L95
const PjrtProperties = struct {
    arch: Arch,
    sm_count: ?u32 = null,
    max_shared_memory_per_block: ?u32 = null,

    fn read(ordinal: i32, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
        // StreamExecutor CUDA maps localHardwareId to the cuDeviceGet ordinal; required to identify the device.
        if (ordinal < 0) return fail(error.InvalidDeviceProperties, "PJRT returned invalid CUDA device ordinal {d}", .{ordinal});

        const Name = enum {
            compute_capability,
            core_count,
            shared_memory_per_block_optin,
        };
        var arch: ?Arch = null;
        var sm_count: ?u32 = null;
        var max_shared_memory_per_block: ?u32 = null;

        for (attributes) |attr| {
            switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
                .compute_capability => {
                    // Always populated by XLA's StreamExecutorGpuTopologyDescription; critical to select PTX targets and arch invariants.
                    // Wrong-typed compute_capability is malformed PJRT metadata, not an unknown GPU architecture.
                    const value = switch (attr.value()) {
                        .string => |s| s,
                        else => return fail(
                            error.InvalidDeviceProperties,
                            "Device {d} PJRT compute_capability must be a string, got {t}",
                            .{ ordinal, attr.kind() },
                        ),
                    };

                    const parsed = parseArch(value) orelse return fail(
                        error.UnsupportedArchitecture,
                        "Device {d} has unsupported PJRT compute_capability '{s}'",
                        .{ ordinal, value },
                    );

                    // Reject contradictory duplicate compute_capability attributes instead
                    // of silently letting the first or last value win.
                    if (arch) |existing| {
                        if (existing != parsed) return fail(
                            error.InvalidDeviceProperties,
                            "Device {d} PJRT reported conflicting compute capabilities {t} and {t}",
                            .{ ordinal, existing, parsed },
                        );
                    } else {
                        arch = parsed;
                    }
                },
                .core_count => sm_count = readLimit(ordinal, attr, sm_count),
                .shared_memory_per_block_optin => max_shared_memory_per_block = readLimit(ordinal, attr, max_shared_memory_per_block),
            }
        }

        return .{
            .arch = arch orelse return fail(error.UnsupportedArchitecture, "PJRT did not report compute_capability for device {d}", .{ordinal}),
            .sm_count = sm_count,
            .max_shared_memory_per_block = max_shared_memory_per_block,
        };
    }

    fn readLimit(ordinal: i32, attr: pjrt.NamedValue, previous: ?u32) ?u32 {
        const raw = switch (attr.value()) {
            .int64 => |v| v,
            else => {
                log.warn("Device {d} ignoring PJRT {s} of type {t}, expected int64", .{ ordinal, attr.name(), attr.kind() });
                return previous;
            },
        };

        const positive = (if (raw > 0) std.math.cast(u32, raw) else null) orelse {
            log.warn("Device {d} ignoring invalid PJRT {s} value {d}", .{ ordinal, attr.name(), raw });
            return previous;
        };

        const other = previous orelse return positive;

        const limit = @min(other, positive);
        if (other != positive) log.warn(
            "Device {d} PJRT reported conflicting {s} values {d} and {d}, using {d}",
            .{ ordinal, attr.name(), other, positive, limit },
        );
        return limit;
    }
};

fn parseArch(text: []const u8) ?Arch {
    if (std.mem.cutPrefix(u8, text, "sm_") orelse std.mem.cutPrefix(u8, text, "sm")) |digits| {
        return std.enums.fromInt(Arch, parseDecimal(digits) orelse return null);
    }
    var parts = std.mem.splitScalar(u8, text, '.');
    const major_part = parseDecimal(parts.first()) orelse return null;
    const minor_part = parseDecimal(parts.next() orelse "0") orelse return null;
    if (parts.next() != null or minor_part > 9) return null;
    const scaled = std.math.mul(u16, major_part, 10) catch return null;
    return std.enums.fromInt(Arch, std.math.add(u16, scaled, minor_part) catch return null);
}

fn parseDecimal(text: []const u8) ?u16 {
    if (text.len == 0 or (text.len > 1 and text[0] == '0')) return null;
    for (text) |char| if (!std.ascii.isDigit(char)) return null;
    return std.fmt.parseInt(u16, text, 10) catch null;
}

test "CUDA architecture parsing rejects missing and unrecognized architectures" {
    try std.testing.expectEqual(Arch.sm100, parseArch("10.0"));
    try std.testing.expectEqual(Arch.sm100, parseArch("10"));
    try std.testing.expectEqual(Arch.sm103, parseArch("sm_103"));
    try std.testing.expectEqual(Arch.sm120, parseArch("sm120"));
    for ([_][]const u8{ "", "unknown", "0", "sm0", "sm_0", "sm090", "sm_090", "09.0", "9.00", "10.0.1", "10.10", "10.", "-1", "+10", "10_0", "6553.9", "99999", "13.0", "sm_999" }) |text| {
        try std.testing.expectEqual(null, parseArch(text));
    }
}

test "CUDA PJRT discovery ignores unusable capacities and rejects unknown targets" {
    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "9.0"),
        .init(.int64, "core_count", 132),
        .init(.int64, "core_count", 14),
        .init(.int64, "core_count", 0),
        .init(.int64, "core_count", -1),
        .init(.string, "core_count", "132"),
        .init(.int64, "shared_memory_per_block_optin", 1 << 40),
    });
    try std.testing.expectEqualDeep(PjrtProperties{ .arch = .sm90, .sm_count = 14 }, reported);
    try std.testing.expectEqualDeep(
        PjrtProperties{ .arch = .sm90 },
        try PjrtProperties.read(0, &.{
            .init(.string, "compute_capability", "9.0"),
            .init(.string, "compute_capability", "sm_90"),
        }),
    );
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(-1, &.{.init(.string, "compute_capability", "9.0")}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{}));
    try std.testing.expectError(error.UnsupportedArchitecture, PjrtProperties.read(0, &.{.init(.string, "compute_capability", "9.0a")}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{.init(.int64, "compute_capability", 90)}));
    try std.testing.expectError(error.InvalidDeviceProperties, PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "9.0"),
        .init(.string, "compute_capability", "10.0"),
    }));
}

// Exercise the same attribute reads used at startup, without a GPU. An older
// driver returns CUDA_ERROR_INVALID_VALUE for attributes it doesn't know.
fn testDriver(comptime arch: Arch, comptime options: struct {
    optional: bool,
    sm_count: c_int,
    optin: c_int,
    shared_memory_per_sm: ?c_int = null,
    reserved_shared_memory: ?c_int = null,
}) DriverApi {
    const FakeDriver = struct {
        fn deviceGet(device: [*c]c.CUdevice, ordinal: c_int) callconv(.c) c.CUresult {
            device.* = ordinal;
            return c.CUDA_SUCCESS;
        }

        fn getAttribute(value: [*c]c_int, attr: c.CUdevice_attribute, _: c.CUdevice) callconv(.c) c.CUresult {
            value.* = switch (attr) {
                c.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => arch.major(),
                c.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => arch.minor(),
                c.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => options.sm_count,
                c.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE => 4 * 1024 * KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => options.optin,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => 48 * KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => options.shared_memory_per_sm orelse if (arch == .sm75) 64 * KiB else 228 * KiB,
                c.CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK => options.reserved_shared_memory orelse if (arch == .sm75) 0 else KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR => if (arch == .sm75) 1024 else 2048,
                c.CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR => if (arch == .sm75) 16 else 32,
                c.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, c.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK => 65536,
                c.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => 1024,
                c.CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, c.CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y => 1024,
                c.CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z => 64,
                c.CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X => 2147483647,
                c.CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, c.CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z => 65535,
                else => if (options.optional) 1 else return c.CUDA_ERROR_INVALID_VALUE,
            };
            return c.CUDA_SUCCESS;
        }
    };
    return .{
        .cu_device_get = FakeDriver.deviceGet,
        .cu_device_get_attribute = FakeDriver.getAttribute,
    };
}

test "CUDA discovery reconciles PJRT limits and gates Hopper features" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;

    // SM75 accepts reserved_shared_memory_per_block == 0, degrades missing optional flags to false,
    // and keeps Hopper-only cluster/TMA flags false even when the driver reports them supported.
    const sm75_minimal = try resolve(testDriver(.sm75, .{ .optional = false, .sm_count = 46, .optin = 64 * KiB }), 0, .{ .arch = .sm75 });
    try std.testing.expectEqual(0, sm75_minimal.reserved_shared_memory_per_block);
    try std.testing.expect(!sm75_minimal.cooperative_launch and !sm75_minimal.cluster_launch and !sm75_minimal.tensor_map_access);

    const sm75_full = try resolve(testDriver(.sm75, .{ .optional = true, .sm_count = 46, .optin = 64 * KiB }), 0, .{ .arch = .sm75 });
    try std.testing.expect(sm75_full.cooperative_launch);
    try std.testing.expect(!sm75_full.cluster_launch and !sm75_full.tensor_map_access);

    // Mismatched PJRT vs CUDA compute capability fails; missing driver limits fall back to PJRT or fail.
    const missing_count = testDriver(.sm90, .{ .optional = false, .sm_count = 0, .optin = 227 * KiB });
    const missing_optin = testDriver(.sm90, .{ .optional = false, .sm_count = 132, .optin = 0 });
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(missing_count, 0, .{ .arch = .sm90 }));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(missing_optin, 0, .{ .arch = .sm90 }));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(missing_optin, 0, .{ .arch = .sm100, .max_shared_memory_per_block = 64 * KiB }));

    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "9.0"),
        .init(.int64, "core_count", 14),
        .init(.int64, "shared_memory_per_block_optin", 64 * KiB),
    });
    for ([_]DriverApi{ missing_count, missing_optin }) |driver| {
        const cuda = try resolve(driver, 0, reported);
        try std.testing.expectEqual(14, cuda.sm_count);
        try std.testing.expectEqual(64 * KiB, cuda.max_shared_memory_per_block);
    }
    // Smaller driver value wins over larger PJRT value.
    const capped = try resolve(testDriver(.sm90, .{ .optional = true, .sm_count = 100, .optin = 227 * KiB }), 0, .{ .arch = .sm90, .sm_count = 132 });
    try std.testing.expectEqual(100, capped.sm_count);
}

test "CUDA discovery validates shared memory reservation and floors unaligned SM pools" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;

    // Driver reservation consuming the entire usable SM pool is rejected.
    const over_reserved = testDriver(.sm90, .{
        .optional = true,
        .sm_count = 132,
        .optin = 227 * KiB,
        .reserved_shared_memory = 228 * KiB,
    });
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(over_reserved, 0, .{ .arch = .sm90 }));

    // An unaligned shared_memory_per_sm must floor max_shared_memory_per_block so rounding
    // shared + reserved up to sharedMemoryAllocationBytes still fits 1 block/SM.
    const unaligned_sm = testDriver(.sm90, .{
        .optional = true,
        .sm_count = 132,
        .optin = 227 * KiB,
        .shared_memory_per_sm = 100 * KiB + 64,
        .reserved_shared_memory = KiB,
    });
    const floored = try resolve(unaligned_sm, 0, .{ .arch = .sm90 });
    try std.testing.expectEqual(99 * KiB, floored.max_shared_memory_per_block);
    try std.testing.expectEqual(@as(u32, 1), floored.maxResidentBlocksPerSm(.{
        .threads_per_block = 128,
        .dynamic_shared_memory_bytes = floored.max_shared_memory_per_block,
    }));

    // Narrowing max_shared_memory_per_block below 48 KiB also clamps max_static_shared_memory_per_block.
    const narrow = try resolve(unaligned_sm, 0, .{ .arch = .sm90, .max_shared_memory_per_block = 32 * KiB });
    try std.testing.expectEqual(32 * KiB, narrow.max_shared_memory_per_block);
    try std.testing.expectEqual(32 * KiB, narrow.max_static_shared_memory_per_block);
}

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
    const driver = try DriverApi.get();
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
    const smCount = try driver.partitionLimit(device, .MULTIPROCESSOR_COUNT, reported.smCount);
    // Supported by every SM75+ driver (positive on all SM75+ GPUs) and unwrapped by XLA.
    const l2CacheBytes = try driver.capacity(device, .L2_CACHE_SIZE);
    // Supported since CUDA 10.0 (every SM75+ driver), unwrapped by XLA and mirrored in PJRT; critical to budget dynamic SMEM.
    var optin = try driver.partitionLimit(device, .MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, reported.sharedMemoryPerBlockOptin);
    // Supported since CUDA 11.0 and unwrapped by XLA; critical for exact SMEM occupancy (0 on SM75, >=1 KiB on SM80+).
    const reserved = try driver.required(device, .RESERVED_SHARED_MEMORY_PER_BLOCK);
    // Supported by every SM75+ driver and unwrapped by XLA; critical for multi-block SMEM residency and validating per-block limits.
    const perSm = try driver.capacity(device, .MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
    // maxResidentBlocksPerSm rounds (sharedMemoryBytes + reserved) up to
    // sharedMemoryAllocationBytes(); floor usablePerSm to that granularity
    // so any block <= sharedMemoryPerBlockOptin always fits at least 1 CTA/SM.
    const usablePerSm = std.mem.alignBackward(u32, perSm, arch.sharedMemoryAllocationBytes());
    if (reserved >= usablePerSm) {
        return fail(
            error.InvalidDeviceProperties,
            "Device {d} reserves {d} bytes per block but only {d} bytes of shared memory are usable per SM",
            .{ device, reserved, usablePerSm },
        );
    }
    optin.value = clamp(device, .MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, optin.value, usablePerSm - reserved);
    // Supported by every SM75+ driver and unwrapped by XLA; critical to validate non-opt-in (.default) shared memory.
    const perBlock = try driver.boundedCapacity(device, .MAX_SHARED_MEMORY_PER_BLOCK, optin.value);

    // Supported by every SM75+ driver and unwrapped by XLA; critical to validate kernel block sizes.
    const threadsPerBlock = try driver.capacity(device, .MAX_THREADS_PER_BLOCK);
    // Supported by every SM75+ driver and unwrapped by XLA; critical for maxWarpsPerSm and thread-limited occupancy.
    const threadsPerSm = try driver.capacity(device, .MAX_THREADS_PER_MULTIPROCESSOR);
    if (threadsPerSm < threadsPerBlock or threadsPerSm % arch.warpSize() != 0) {
        return fail(
            error.InvalidDeviceProperties,
            "Device {d} has inconsistent thread limits ({d} per SM, {d} per block, {d} per warp)",
            .{ device, threadsPerSm, threadsPerBlock, arch.warpSize() },
        );
    }

    // Driver support is independent of the toolkit we build against. The
    // CUDA driver can reject unknown attributes. Only advertise optional
    // launch modes on affirmative reports. Clusters and tensor maps start
    // with Hopper.
    // https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html
    const hopperOrLater = major >= 9;
    const caps: Capabilities = .{
        .arch = arch,
        .limits = .{
            .smCount = smCount.value,
            .l2CacheBytes = l2CacheBytes,
            .maxThreadsPerBlock = threadsPerBlock,
            // Supported by every SM75+ driver and unwrapped by XLA; critical to validate per-axis block dimensions.
            .maxBlockDimensions = .{
                try driver.boundedCapacity(device, .MAX_BLOCK_DIM_X, threadsPerBlock),
                try driver.boundedCapacity(device, .MAX_BLOCK_DIM_Y, threadsPerBlock),
                try driver.boundedCapacity(device, .MAX_BLOCK_DIM_Z, threadsPerBlock),
            },
            // Supported by every SM75+ driver and required by XLA (FillBlockDimLimit); critical to validate and remap launch grids.
            .maxGridDimensions = .{
                try driver.capacity(device, .MAX_GRID_DIM_X),
                try driver.capacity(device, .MAX_GRID_DIM_Y),
                try driver.capacity(device, .MAX_GRID_DIM_Z),
            },
            .maxThreadsPerSm = threadsPerSm,
            // Supported since CUDA 11.0 and unwrapped by XLA; critical upper bound for resident blocks per SM.
            .maxBlocksPerSm = try driver.capacity(device, .MAX_BLOCKS_PER_MULTIPROCESSOR),
            // Supported by every SM75+ driver and unwrapped by XLA; critical to compute register-limited occupancy.
            .registersPerSm = try driver.capacity(device, .MAX_REGISTERS_PER_MULTIPROCESSOR),
            // Supported by every SM75+ driver and unwrapped by XLA; critical to bound per-block register usage.
            .registersPerBlock = try driver.capacity(device, .MAX_REGISTERS_PER_BLOCK),
            .sharedMemoryPerBlock = perBlock,
            .sharedMemoryPerBlockOptin = optin.value,
            // Optional (CUDA 13.4+ / SM107+); degrades to null rather than failing.
            .sharedMemoryPerBlockOversized = driver.oversizedSharedMemory(device, optin),
            .reservedSharedMemoryPerBlock = reserved,
            .sharedMemoryPerSm = perSm,
            // Optional launch/feature flags; degrade to false if unsupported or rejected by an older driver.
            .cooperativeLaunch = driver.boolean(device, .COOPERATIVE_LAUNCH),
            .clusterLaunch = hopperOrLater and driver.boolean(device, .CLUSTER_LAUNCH),
            .tensorMapAccess = hopperOrLater and driver.boolean(device, .TENSOR_MAP_ACCESS_SUPPORTED),
        },
    };
    if (caps.sharedMemoryPerSm(.oversized)) |bytes| {
        log.debug("Device {d} driver exposes only the per-block oversized shared memory limit, inferring {d} bytes per SM", .{ device, bytes });
    }
    return caps;
}

fn clamp(device: c.CUdevice, comptime name: @EnumLiteral(), value: u32, limit: u32) u32 {
    if (value <= limit) return value;
    log.warn("Device {d} limiting {t} from {d} to {d}", .{ device, name, value, limit });
    return limit;
}

const DriverApi = struct {
    cuDeviceGet: @TypeOf(&c.cuDeviceGet),
    cuDeviceGetAttribute: @TypeOf(&c.cuDeviceGetAttribute),
    driverVersion: ?u32,

    var mutex: std.Io.Mutex = .init;
    var cached: ?DriverApi = null;

    fn get() error{Unavailable}!DriverApi {
        std.Io.Threaded.mutexLockUncancelable(&mutex);
        defer std.Io.Threaded.mutexUnlock(&mutex);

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
        defer driver.close();

        // Core CUDA Driver API entry points (CUDA 2.0+, already used by XLA); required for all device queries.
        const cuInit = try lookup(&driver, "cuInit");
        const cuDeviceGet = try lookup(&driver, "cuDeviceGet");
        const cuDeviceGetAttribute = try lookup(&driver, "cuDeviceGetAttribute");
        const status = cuInit(0);
        if (status != c.CUDA_SUCCESS) return fail(error.Unavailable, "cuInit failed with CUDA error {d}", .{status});
        return .{
            .cuDeviceGet = cuDeviceGet,
            .cuDeviceGetAttribute = cuDeviceGetAttribute,
            .driverVersion = readVersion(&driver),
        };
    }

    fn lookup(driver: *std.DynLib, comptime name: [:0]const u8) error{Unavailable}!@TypeOf(&@field(c, name)) {
        return driver.lookup(@TypeOf(&@field(c, name)), name) orelse
            fail(error.Unavailable, "Missing required symbol {s} in libcuda.so.1", .{name});
    }

    fn readVersion(driver: *std.DynLib) ?u32 {
        const getVersion = driver.lookup(@TypeOf(&c.cuDriverGetVersion), "cuDriverGetVersion") orelse {
            // log.warn("libcuda.so.1 lacks cuDriverGetVersion, disabling oversized shared memory", .{});
            return null;
        };
        var version: c_int = 0;
        const status = getVersion(&version);
        if (status != c.CUDA_SUCCESS or version <= 0) {
            // log.warn("cuDriverGetVersion returned status {d} and version {d}, disabling oversized shared memory", .{ status, version });
            return null;
        }
        return @intCast(version);
    }

    fn deviceGet(self: DriverApi, ordinal: i32) error{InvalidDeviceProperties}!c.CUdevice {
        var device: c.CUdevice = undefined;
        const status = self.cuDeviceGet(&device, ordinal);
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

    const PartitionLimit = struct { value: u32, driver: ?u32 };

    fn attribute(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral()) Attribute {
        var value: c_int = 0;
        const status = self.cuDeviceGetAttribute(&value, @field(c, "CU_DEVICE_ATTRIBUTE_" ++ @tagName(name)), device);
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

    fn partitionLimit(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral(), reported: ?u32) !PartitionLimit {
        const attr = self.attribute(device, name);
        const driver = attr.positive() orelse {
            const value = reported orelse return fail(
                error.InvalidDeviceProperties,
                "Device {d} {t} {f} and PJRT supplied no valid value",
                .{ device, name, attr },
            );
            log.warn("Device {d} {t} {f}, using PJRT value {d}", .{ device, name, attr, value });
            return .{ .value = value, .driver = null };
        };

        const other = reported orelse driver;
        const value = @min(driver, other);
        if (other != driver) {
            log.warn(
                "Device {d} {t} differs between CUDA ({d}) and PJRT ({d}), using {d}",
                .{ device, name, driver, other, value },
            );
        }
        return .{ .value = value, .driver = driver };
    }

    fn boundedCapacity(self: DriverApi, device: c.CUdevice, comptime name: @EnumLiteral(), limit: u32) !u32 {
        return clamp(device, name, try self.capacity(device, name), limit);
    }

    fn oversizedSharedMemory(self: DriverApi, device: c.CUdevice, optin: PartitionLimit) ?u32 {
        const version = self.driverVersion orelse {
            log.warn(
                "Device {d} driver version is unknown, disabling oversized shared memory",
                .{device},
            );
            return null;
        };

        if (version < 13040) {
            log.debug(
                "Device {d} driver version {d} predates CUDA 13.4, disabling oversized shared memory",
                .{ device, version },
            );
            return null;
        }

        const driverOptin = optin.driver orelse {
            log.warn(
                "Device {d} cannot verify oversized shared memory without the driver's opt-in limit, disabling it",
                .{device},
            );
            return null;
        };

        // PJRT does not expose oversized mode separately for a narrowed partition.
        if (driverOptin != optin.value) {
            log.warn(
                "Device {d} disabling oversized shared memory because the opt-in limit was reduced from {d} to {d}",
                .{ device, driverOptin, optin.value },
            );
            return null;
        }

        const attr = self.attribute(device, .MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK);
        const bytes = attr.positive() orelse {
            log.warn(
                "Device {d} MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK {f}, disabling oversized shared memory",
                .{ device, attr },
            );
            return null;
        };

        // Devices without oversized mode (e.g. SM120) report the ordinary opt-in limit.
        if (bytes < optin.value) {
            log.warn(
                "Device {d} oversized shared memory limit {d} is below opt-in limit {d}, disabling oversized mode",
                .{ device, bytes, optin.value },
            );
        }

        return if (bytes > optin.value) bytes else null;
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
    smCount: ?u32 = null,
    sharedMemoryPerBlockOptin: ?u32 = null,

    fn read(ordinal: i32, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
        // StreamExecutor CUDA maps localHardwareId to the cuDeviceGet ordinal; required to identify the device.
        if (ordinal < 0) return fail(error.InvalidDeviceProperties, "PJRT returned invalid CUDA device ordinal {d}", .{ordinal});

        const Name = enum {
            compute_capability,
            core_count,
            shared_memory_per_block_optin,
        };
        var arch: ?Arch = null;
        var smCount: ?u32 = null;
        var sharedMemoryPerBlockOptin: ?u32 = null;

        for (attributes) |attr| {
            switch (std.meta.stringToEnum(Name, attr.name()) orelse continue) {
                .compute_capability => {
                    // Always populated by XLA's StreamExecutorGpuTopologyDescription; critical to select PTX targets and arch invariants.
                    // Wrong-typed compute_capability is malformed PJRT metadata, not an
                    // unknown GPU architecture (matches ROCm, oneAPI, and Metal discovery).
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
                .core_count => smCount = readLimit(ordinal, attr, smCount),
                .shared_memory_per_block_optin => sharedMemoryPerBlockOptin = readLimit(ordinal, attr, sharedMemoryPerBlockOptin),
            }
        }

        return .{
            .arch = arch orelse return fail(error.UnsupportedArchitecture, "PJRT did not report compute_capability for device {d}", .{ordinal}),
            .smCount = smCount,
            .sharedMemoryPerBlockOptin = sharedMemoryPerBlockOptin,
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
    const majorPart = parseDecimal(parts.first()) orelse return null;
    const minorPart = parseDecimal(parts.next() orelse "0") orelse return null;
    if (parts.next() != null or minorPart > 9) return null;
    const scaled = std.math.mul(u16, majorPart, 10) catch return null;
    return std.enums.fromInt(Arch, std.math.add(u16, scaled, minorPart) catch return null);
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
    try std.testing.expectEqualDeep(PjrtProperties{ .arch = .sm90, .smCount = 14 }, reported);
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
    smCount: c_int,
    optin: c_int,
    oversized: ?c_int = null,
    driverVersion: ??u32 = null,
    sharedMemoryPerSm: ?c_int = null,
    reservedSharedMemory: ?c_int = null,
}) DriverApi {
    const version: ?u32 = options.driverVersion orelse if (options.optional) 13050 else 13000;
    const FakeDriver = struct {
        fn deviceGet(device: [*c]c.CUdevice, ordinal: c_int) callconv(.c) c.CUresult {
            device.* = ordinal;
            return c.CUDA_SUCCESS;
        }

        fn getAttribute(value: [*c]c_int, attr: c.CUdevice_attribute, _: c.CUdevice) callconv(.c) c.CUresult {
            if (attr == c.CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK) {
                if ((version orelse 0) < 13040) @panic("queried oversized shared memory on driver < 13.4");
            }
            value.* = switch (attr) {
                c.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => arch.major(),
                c.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => arch.minor(),
                c.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => options.smCount,
                c.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE => 4 * 1024 * KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => options.optin,
                c.CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK => options.oversized orelse if (options.optional) options.optin else return c.CUDA_ERROR_INVALID_VALUE,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => 48 * KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => options.sharedMemoryPerSm orelse if (arch == .sm75) 64 * KiB else 228 * KiB,
                c.CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK => options.reservedSharedMemory orelse if (arch == .sm75) 0 else KiB,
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
        .cuDeviceGet = FakeDriver.deviceGet,
        .cuDeviceGetAttribute = FakeDriver.getAttribute,
        .driverVersion = version,
    };
}

test "CUDA discovery reconciles PJRT limits and gates Hopper features" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;

    // SM75 accepts reservedSharedMemoryPerBlock == 0, degrades missing optional flags to false,
    // and keeps Hopper-only cluster/TMA flags false even when the driver reports them supported.
    const sm75Minimal = try resolve(testDriver(.sm75, .{ .optional = false, .smCount = 46, .optin = 64 * KiB }), 0, .{ .arch = .sm75 });
    try std.testing.expectEqual(0, sm75Minimal.limits.reservedSharedMemoryPerBlock);
    try std.testing.expect(!sm75Minimal.limits.cooperativeLaunch and !sm75Minimal.limits.clusterLaunch and !sm75Minimal.limits.tensorMapAccess);

    const sm75Full = try resolve(testDriver(.sm75, .{ .optional = true, .smCount = 46, .optin = 64 * KiB }), 0, .{ .arch = .sm75 });
    try std.testing.expect(sm75Full.limits.cooperativeLaunch);
    try std.testing.expect(!sm75Full.limits.clusterLaunch and !sm75Full.limits.tensorMapAccess);

    // Mismatched PJRT vs CUDA compute capability fails; missing driver limits fall back to PJRT or fail.
    const missingCount = testDriver(.sm90, .{ .optional = false, .smCount = 0, .optin = 227 * KiB });
    const missingOptin = testDriver(.sm90, .{ .optional = false, .smCount = 132, .optin = 0 });
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(missingCount, 0, .{ .arch = .sm90 }));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(missingOptin, 0, .{ .arch = .sm90 }));
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(missingOptin, 0, .{ .arch = .sm100, .sharedMemoryPerBlockOptin = 64 * KiB }));

    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "9.0"),
        .init(.int64, "core_count", 14),
        .init(.int64, "shared_memory_per_block_optin", 64 * KiB),
    });
    for ([_]DriverApi{ missingCount, missingOptin }) |driver| {
        const cuda = try resolve(driver, 0, reported);
        try std.testing.expectEqual(14, cuda.limits.smCount);
        try std.testing.expectEqual(64 * KiB, cuda.limits.sharedMemoryPerBlockOptin);
    }
    // Smaller driver value wins over larger PJRT value.
    const capped = try resolve(testDriver(.sm90, .{ .optional = true, .smCount = 100, .optin = 227 * KiB }), 0, .{ .arch = .sm90, .smCount = 132 });
    try std.testing.expectEqual(100, capped.limits.smCount);
}

test "CUDA discovery resolves oversized shared memory and floors unaligned SM pools" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;

    // SM107 (Rubin) on CUDA 13.4+ exposes 327 KiB oversized SMEM > 227 KiB opt-in.
    const sm107 = testDriver(.sm107, .{
        .optional = true,
        .driverVersion = @as(?u32, 13040),
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, 327 * KiB), (try resolve(sm107, 0, .{ .arch = .sm107, .sharedMemoryPerBlockOptin = 227 * KiB })).limits.sharedMemoryPerBlockOversized);

    // Narrowed opt-in (via PJRT partition or per-SM clamp) hides oversized mode.
    try std.testing.expectEqual(@as(?u32, null), (try resolve(sm107, 0, .{ .arch = .sm107, .sharedMemoryPerBlockOptin = 64 * KiB })).limits.sharedMemoryPerBlockOversized);
    const sm107NarrowSm = testDriver(.sm107, .{
        .optional = true,
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 100 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try resolve(sm107NarrowSm, 0, .{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    // Drivers < 13.4 must not query attr 150 (enforced by FakeDriver @panic).
    const sm107OldDriver = testDriver(.sm107, .{
        .optional = true,
        .driverVersion = @as(?u32, 13030),
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try resolve(sm107OldDriver, 0, .{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    // SM120 reports oversized == opt-in (99 KiB): hardware does not support oversized mode.
    const sm120 = testDriver(.sm120, .{
        .optional = true,
        .smCount = 170,
        .optin = 99 * KiB,
        .oversized = 99 * KiB,
        .sharedMemoryPerSm = 100 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try resolve(sm120, 0, .{ .arch = .sm120 })).limits.sharedMemoryPerBlockOversized);

    // Driver reservation consuming the entire usable SM pool is rejected.
    const overReserved = testDriver(.sm90, .{
        .optional = true,
        .smCount = 132,
        .optin = 227 * KiB,
        .reservedSharedMemory = 228 * KiB,
    });
    try std.testing.expectError(error.InvalidDeviceProperties, resolve(overReserved, 0, .{ .arch = .sm90 }));

    // An unaligned sharedMemoryPerSm must floor perBlockOptin so rounding
    // shared + reserved up to sharedMemoryAllocationBytes still fits 1 block/SM.
    const unalignedSm = testDriver(.sm90, .{
        .optional = true,
        .smCount = 132,
        .optin = 227 * KiB,
        .sharedMemoryPerSm = 100 * KiB + 64,
        .reservedSharedMemory = KiB,
    });
    const floored = try resolve(unalignedSm, 0, .{ .arch = .sm90 });
    try std.testing.expectEqual(99 * KiB, floored.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqual(@as(?u32, null), floored.limits.sharedMemoryPerBlockOversized);
    try std.testing.expectEqual(@as(u32, 1), floored.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = floored.limits.sharedMemoryPerBlockOptin,
        .sharedMemoryMode = .optIn,
    }));
}

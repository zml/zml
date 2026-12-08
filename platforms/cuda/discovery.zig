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

const DriverApi = struct {
    cuDeviceGet: @TypeOf(&c.cuDeviceGet),
    cuDeviceGetAttribute: @TypeOf(&c.cuDeviceGetAttribute),
    driverVersion: ?u32,

    const State = enum(u8) { uninitialized, initializing, ready };
    var state: std.atomic.Value(State) = .init(.uninitialized);
    var cached: DriverApi = undefined;

    fn get() error{Unavailable}!DriverApi {
        while (true) {
            switch (state.load(.acquire)) {
                .ready => return cached,
                .initializing => std.atomic.spinLoopHint(),
                .uninitialized => {
                    if (state.cmpxchgWeak(.uninitialized, .initializing, .acq_rel, .acquire) != null) continue;
                    errdefer state.store(.uninitialized, .release);
                    cached = try open();
                    state.store(.ready, .release);
                    return cached;
                },
            }
        }
    }

    fn open() error{Unavailable}!DriverApi {
        // Resolve PJRT's libcuda.so.1 dependency after plugin initialization.
        // The compatibility library can differ from the driver PJRT selected.
        const handle = std.c.dlopen("libcuda.so.1", .{ .LAZY = true, .NOLOAD = true, .NODELETE = true }) orelse
            return fail(error.Unavailable, "Could not open PJRT's libcuda.so.1 ({s})", .{std.c.dlerror() orelse "driver not loaded"});

        var driver: std.DynLib = .{ .inner = .{ .handle = handle } };
        defer driver.close();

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
            log.warn("libcuda.so.1 lacks cuDriverGetVersion, disabling oversized shared memory", .{});
            return null;
        };
        var version: c_int = 0;
        const status = getVersion(&version);
        if (status != c.CUDA_SUCCESS or version <= 0) {
            log.warn("cuDriverGetVersion returned status {d} and version {d}, disabling oversized shared memory", .{ status, version });
            return null;
        }
        return @intCast(version);
    }
};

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
    var cudaDevice: c.CUdevice = undefined;
    const status = driver.cuDeviceGet(&cudaDevice, ordinal);
    if (status != c.CUDA_SUCCESS) return fail(error.InvalidDeviceProperties, "cuDeviceGet({d}) failed with CUDA error {d}", .{ ordinal, status });

    const query: DeviceQuery = .{
        .device = cudaDevice,
        .driverVersion = driver.driverVersion,
        .getAttribute = driver.cuDeviceGetAttribute,
    };
    return query.resolve(reported);
}

// StreamExecutorGpuTopologyDescription::SetupDeviceDescription mirrors the
// driver values for full devices. Preserve a smaller PJRT partition if present.
// https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/pjrt/gpu/se_gpu_topology_description.cc#L73-L95
const PjrtProperties = struct {
    arch: Arch,
    smCount: ?u32 = null,
    sharedMemoryPerBlockOptin: ?u32 = null,

    fn read(ordinal: i32, attributes: []const pjrt.NamedValue) QueryError!PjrtProperties {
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
                    // Wrong-typed compute_capability is malformed PJRT metadata, not an
                    // unknown GPU architecture (matches ROCm, oneAPI, and Metal discovery).
                    const value = switch (attr.value()) {
                        .string => |s| s,
                        else => return fail(error.InvalidDeviceProperties, "Device {d} PJRT compute_capability must be a string, got {t}", .{ ordinal, attr.kind() }),
                    };
                    const parsed = parseArch(value) orelse return fail(error.UnsupportedArchitecture, "Device {d} has unsupported PJRT compute_capability '{s}'", .{ ordinal, value });
                    // Reject contradictory duplicate compute_capability attributes instead
                    // of silently letting the first or last value win.
                    if (arch) |existing| {
                        if (existing != parsed) return fail(error.InvalidDeviceProperties, "Device {d} PJRT reported conflicting compute capabilities {t} and {t}", .{ ordinal, existing, parsed });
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
        const value = if (raw > 0) std.math.cast(u32, raw) else null;
        const positive = value orelse {
            log.warn("Device {d} ignoring invalid PJRT {s} value {d}", .{ ordinal, attr.name(), raw });
            return previous;
        };
        const other = previous orelse return positive;
        const limit = @min(other, positive);
        if (other != positive) log.warn("Device {d} PJRT reported conflicting {s} values {d} and {d}, using {d}", .{ ordinal, attr.name(), other, positive, limit });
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

const DeviceQuery = struct {
    device: c.CUdevice,
    driverVersion: ?u32,
    getAttribute: @TypeOf(&c.cuDeviceGetAttribute),

    // XLA's CudaExecutor::CreateDeviceDescription already requires the attributes
    // read with required()/capacity() below, including on SM75 and older drivers.
    // https://github.com/openxla/xla/blob/fc31477d352ed8edc223648524382f9b10a7699b/xla/stream_executor/cuda/cuda_executor.cc#L1959-L2179
    fn resolve(self: DeviceQuery, reported: PjrtProperties) QueryError!Capabilities {
        const arch = reported.arch;
        const major = try self.required(.COMPUTE_CAPABILITY_MAJOR);
        const minor = try self.required(.COMPUTE_CAPABILITY_MINOR);
        if (major != arch.major() or minor != arch.minor()) {
            return fail(error.InvalidDeviceProperties, "Device {d} compute capability differs between PJRT ({t}) and CUDA ({d}.{d})", .{ self.device, arch, major, minor });
        }

        // Both sources count visible SMs. Neither zero nor a nominal SKU count
        // is usable for sizing persistent grids.
        const smCount = try self.partitionLimit(.MULTIPROCESSOR_COUNT, reported.smCount);
        const l2CacheBytes = try self.capacity(.L2_CACHE_SIZE);
        var optin = try self.partitionLimit(.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, reported.sharedMemoryPerBlockOptin);
        const reserved = try self.required(.RESERVED_SHARED_MEMORY_PER_BLOCK);
        const perSm = try self.capacity(.MAX_SHARED_MEMORY_PER_MULTIPROCESSOR);
        // maxResidentBlocksPerSm rounds (sharedMemoryBytes + reserved) up to
        // sharedMemoryAllocationBytes(); floor usablePerSm to that granularity
        // so any block <= sharedMemoryPerBlockOptin always fits at least 1 CTA/SM.
        const usablePerSm = std.mem.alignBackward(u32, perSm, arch.sharedMemoryAllocationBytes());
        if (reserved >= usablePerSm) {
            return fail(error.InvalidDeviceProperties, "Device {d} reserves {d} bytes per block but only {d} bytes of shared memory are usable per SM", .{ self.device, reserved, usablePerSm });
        }
        optin.value = self.clamp(.MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, optin.value, usablePerSm - reserved);
        const perBlock = try self.boundedCapacity(.MAX_SHARED_MEMORY_PER_BLOCK, optin.value);

        const threadsPerBlock = try self.capacity(.MAX_THREADS_PER_BLOCK);
        const threadsPerSm = try self.capacity(.MAX_THREADS_PER_MULTIPROCESSOR);
        if (threadsPerSm < threadsPerBlock or threadsPerSm % arch.warpSize() != 0) {
            return fail(error.InvalidDeviceProperties, "Device {d} has inconsistent thread limits ({d} per SM, {d} per block, {d} per warp)", .{ self.device, threadsPerSm, threadsPerBlock, arch.warpSize() });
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
                .maxBlockDimensions = .{
                    try self.boundedCapacity(.MAX_BLOCK_DIM_X, threadsPerBlock),
                    try self.boundedCapacity(.MAX_BLOCK_DIM_Y, threadsPerBlock),
                    try self.boundedCapacity(.MAX_BLOCK_DIM_Z, threadsPerBlock),
                },
                .maxGridDimensions = .{
                    try self.capacity(.MAX_GRID_DIM_X),
                    try self.capacity(.MAX_GRID_DIM_Y),
                    try self.capacity(.MAX_GRID_DIM_Z),
                },
                .maxThreadsPerSm = threadsPerSm,
                .maxBlocksPerSm = try self.capacity(.MAX_BLOCKS_PER_MULTIPROCESSOR),
                .registersPerSm = try self.capacity(.MAX_REGISTERS_PER_MULTIPROCESSOR),
                .registersPerBlock = try self.capacity(.MAX_REGISTERS_PER_BLOCK),
                .sharedMemoryPerBlock = perBlock,
                .sharedMemoryPerBlockOptin = optin.value,
                .sharedMemoryPerBlockOversized = self.oversizedSharedMemory(optin),
                .reservedSharedMemoryPerBlock = reserved,
                .sharedMemoryPerSm = perSm,
                .cooperativeLaunch = self.boolean(.COOPERATIVE_LAUNCH),
                .clusterLaunch = hopperOrLater and self.boolean(.CLUSTER_LAUNCH),
                .tensorMapAccess = hopperOrLater and self.boolean(.TENSOR_MAP_ACCESS_SUPPORTED),
            },
        };
        if (caps.sharedMemoryPerSm(.oversized)) |bytes| {
            log.debug("Device {d} driver exposes only the per-block oversized shared memory limit, inferring {d} bytes per SM", .{ self.device, bytes });
        }
        return caps;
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

    fn attribute(self: DeviceQuery, comptime name: @EnumLiteral()) Attribute {
        var value: c_int = 0;
        const status = self.getAttribute(&value, @field(c, "CU_DEVICE_ATTRIBUTE_" ++ @tagName(name)), self.device);
        return .{ .status = status, .value = value };
    }

    fn required(self: DeviceQuery, comptime name: @EnumLiteral()) !u32 {
        const attr = self.attribute(name);
        if (attr.status != c.CUDA_SUCCESS or attr.value < 0) {
            return fail(error.InvalidDeviceProperties, "Device {d} {t} {f}, expected a nonnegative value", .{ self.device, name, attr });
        }
        return @intCast(attr.value);
    }

    fn capacity(self: DeviceQuery, comptime name: @EnumLiteral()) !u32 {
        const attr = self.attribute(name);
        return attr.positive() orelse fail(error.InvalidDeviceProperties, "Device {d} {t} {f}, expected a positive capacity", .{ self.device, name, attr });
    }

    const PartitionLimit = struct { value: u32, driver: ?u32 };

    fn partitionLimit(self: DeviceQuery, comptime name: @EnumLiteral(), reported: ?u32) !PartitionLimit {
        const attr = self.attribute(name);
        const driver = attr.positive() orelse {
            const value = reported orelse return fail(error.InvalidDeviceProperties, "Device {d} {t} {f} and PJRT supplied no valid value", .{ self.device, name, attr });
            log.warn("Device {d} {t} {f}, using PJRT value {d}", .{ self.device, name, attr, value });
            return .{ .value = value, .driver = null };
        };
        const limit = reported orelse driver;
        const value = @min(driver, limit);
        if (limit != driver) {
            log.warn("Device {d} {t} differs between CUDA ({d}) and PJRT ({d}), using {d}", .{ self.device, name, driver, limit, value });
        }
        return .{ .value = value, .driver = driver };
    }

    fn boundedCapacity(self: DeviceQuery, comptime name: @EnumLiteral(), limit: u32) !u32 {
        return self.clamp(name, try self.capacity(name), limit);
    }

    fn clamp(self: DeviceQuery, comptime name: @EnumLiteral(), value: u32, limit: u32) u32 {
        if (value <= limit) return value;
        log.warn("Device {d} limiting {t} from {d} to {d}", .{ self.device, name, value, limit });
        return limit;
    }

    fn oversizedSharedMemory(self: DeviceQuery, optin: PartitionLimit) ?u32 {
        const version = self.driverVersion orelse return null;
        if (version < 13040) {
            log.debug("Device {d} driver version {d} predates CUDA 13.4, disabling oversized shared memory", .{ self.device, version });
            return null;
        }
        const driverOptin = optin.driver orelse {
            log.warn("Device {d} cannot verify oversized shared memory without the driver's opt-in limit, disabling it", .{self.device});
            return null;
        };
        // PJRT does not expose oversized mode separately for a narrowed partition.
        if (driverOptin != optin.value) {
            log.warn("Device {d} disabling oversized shared memory because the opt-in limit was reduced from {d} to {d}", .{ self.device, driverOptin, optin.value });
            return null;
        }
        const attr = self.attribute(.MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK);
        const bytes = attr.positive() orelse {
            log.warn("Device {d} MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK {f}, disabling oversized shared memory", .{ self.device, attr });
            return null;
        };
        // Devices without oversized mode (e.g. SM120) report the ordinary opt-in limit.
        if (bytes < optin.value) {
            log.warn("Device {d} oversized shared memory limit {d} is below opt-in limit {d}, disabling oversized mode", .{ self.device, bytes, optin.value });
        }
        return if (bytes > optin.value) bytes else null;
    }

    fn boolean(self: DeviceQuery, comptime name: @EnumLiteral()) bool {
        const attr = self.attribute(name);
        if (attr.status != c.CUDA_SUCCESS or attr.value < 0) {
            log.warn("Device {d} {t} {f}, assuming unsupported", .{ self.device, name, attr });
            return false;
        }
        return attr.value != 0;
    }
};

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
fn testDevice(comptime arch: Arch, comptime options: struct {
    optional: bool,
    smCount: c_int,
    optin: c_int,
    oversized: ?c_int = null,
    driverVersion: ??u32 = null,
    l2CacheBytes: ?c_int = null,
    missing: ?c.CUdevice_attribute = null,
    sharedMemoryPerSm: ?c_int = null,
    reservedSharedMemory: ?c_int = null,
    maxThreadsPerBlock: ?c_int = null,
    maxThreadsPerSm: ?c_int = null,
}) DeviceQuery {
    const version: ?u32 = options.driverVersion orelse if (options.optional) 13050 else 13000;
    const FakeDriver = struct {
        fn get(value: [*c]c_int, attr: c.CUdevice_attribute, _: c.CUdevice) callconv(.c) c.CUresult {
            if (attr == options.missing) return c.CUDA_ERROR_INVALID_VALUE;
            if (attr == c.CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK) {
                if ((version orelse 0) < 13040) @panic("queried oversized shared memory on driver < 13.4");
            }
            value.* = switch (attr) {
                c.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR => arch.major(),
                c.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR => arch.minor(),
                c.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT => options.smCount,
                c.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE => options.l2CacheBytes orelse 4 * 1024 * KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN => options.optin,
                c.CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK => options.oversized orelse if (options.optional) options.optin else return c.CUDA_ERROR_INVALID_VALUE,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK => 48 * KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR => options.sharedMemoryPerSm orelse if (arch == .sm75) 64 * KiB else 228 * KiB,
                c.CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK => options.reservedSharedMemory orelse if (arch == .sm75) 0 else KiB,
                c.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR => options.maxThreadsPerSm orelse if (arch == .sm75) 1024 else 2048,
                c.CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR => if (arch == .sm75) 16 else 32,
                c.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR, c.CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_BLOCK => 65536,
                c.CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK => options.maxThreadsPerBlock orelse 1024,
                c.CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, c.CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y => 1024,
                c.CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z => 64,
                c.CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X => 2147483647,
                c.CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, c.CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z => 65535,
                else => if (options.optional) 1 else return c.CUDA_ERROR_INVALID_VALUE,
            };
            return c.CUDA_SUCCESS;
        }
    };
    return .{ .device = 0, .driverVersion = version, .getAttribute = FakeDriver.get };
}

test "SM75 accepts zero driver reservation and missing optional attributes" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;
    const driver = testDevice(.sm75, .{ .optional = false, .smCount = 46, .optin = 64 * KiB });
    const cuda = try driver.resolve(.{ .arch = .sm75 });
    try std.testing.expectEqual(46, cuda.limits.smCount);
    try std.testing.expectEqual(4 * 1024 * KiB, cuda.limits.l2CacheBytes);
    try std.testing.expectEqual(32, cuda.maxWarpsPerSm());
    try std.testing.expectEqual(0, cuda.limits.reservedSharedMemoryPerBlock);
    try std.testing.expectEqual(64 * KiB, cuda.limits.sharedMemoryPerSm);
    try std.testing.expectEqual(64 * KiB, cuda.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqual(1, cuda.maxResidentBlocksPerSm(.{ .threadsPerBlock = 128, .sharedMemoryBytes = 48 * KiB, .sharedMemoryMode = .default }));
    try std.testing.expectEqual(1, cuda.maxResidentBlocksPerSm(.{ .threadsPerBlock = 128, .sharedMemoryBytes = 64 * KiB, .sharedMemoryMode = .optIn }));
    try std.testing.expectEqual(0, cuda.maxResidentBlocksPerSm(.{ .threadsPerBlock = 128, .sharedMemoryBytes = 65 * KiB, .sharedMemoryMode = .optIn }));
    try std.testing.expect(!cuda.limits.cooperativeLaunch and !cuda.limits.clusterLaunch and !cuda.limits.tensorMapAccess);
}

test "SM75 distinguishes missing required attributes from unsupported features" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;
    const missing = testDevice(.sm75, .{
        .optional = false,
        .smCount = 46,
        .optin = 64 * KiB,
        .missing = c.CU_DEVICE_ATTRIBUTE_RESERVED_SHARED_MEMORY_PER_BLOCK,
    });
    try std.testing.expectError(error.InvalidDeviceProperties, missing.resolve(.{ .arch = .sm75 }));

    const missingL2 = testDevice(.sm75, .{
        .optional = false,
        .smCount = 46,
        .optin = 64 * KiB,
        .missing = c.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE,
    });
    try std.testing.expectError(error.InvalidDeviceProperties, missingL2.resolve(.{ .arch = .sm75 }));

    const driver = testDevice(.sm75, .{ .optional = true, .smCount = 46, .optin = 64 * KiB });
    const cuda = try driver.resolve(.{ .arch = .sm75 });
    try std.testing.expect(cuda.limits.cooperativeLaunch);
    try std.testing.expect(!cuda.limits.clusterLaunch and !cuda.limits.tensorMapAccess);
}

test "CUDA discovery requires positive launch capacities and matching architectures" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;
    const missingCount = testDevice(.sm90, .{ .optional = false, .smCount = 0, .optin = 227 * KiB });
    try std.testing.expectError(error.InvalidDeviceProperties, missingCount.resolve(.{ .arch = .sm90 }));
    const missingL2 = testDevice(.sm90, .{ .optional = false, .smCount = 132, .optin = 227 * KiB, .l2CacheBytes = 0 });
    try std.testing.expectError(error.InvalidDeviceProperties, missingL2.resolve(.{ .arch = .sm90 }));
    const missingOptin = testDevice(.sm90, .{ .optional = false, .smCount = 132, .optin = 0 });
    try std.testing.expectError(error.InvalidDeviceProperties, missingOptin.resolve(.{ .arch = .sm90 }));
    try std.testing.expectError(error.InvalidDeviceProperties, missingOptin.resolve(.{ .arch = .sm100, .sharedMemoryPerBlockOptin = 64 * KiB }));
    const reported = try PjrtProperties.read(0, &.{
        .init(.string, "compute_capability", "9.0"),
        .init(.int64, "core_count", 14),
        .init(.int64, "shared_memory_per_block_optin", 64 * KiB),
    });
    for ([_]DeviceQuery{ missingCount, missingOptin }) |driver| {
        const cuda = try driver.resolve(reported);
        try std.testing.expectEqual(14, cuda.limits.smCount);
        try std.testing.expectEqual(64 * KiB, cuda.limits.sharedMemoryPerBlockOptin);
        try std.testing.expect(!cuda.limits.clusterLaunch);
    }
}

test "CUDA discovery resolves oversized shared memory and validates thread limits" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;
    // SM107 (Rubin) on CUDA 13.4+ exposes 327 KiB oversized SMEM > 227 KiB opt-in.
    const sm107 = testDevice(.sm107, .{
        .optional = true,
        .driverVersion = @as(?u32, 13040),
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 228 * KiB,
    });
    const rubin = try sm107.resolve(.{ .arch = .sm107, .sharedMemoryPerBlockOptin = 227 * KiB });
    try std.testing.expectEqual(228 * KiB, rubin.limits.sharedMemoryPerSm);
    try std.testing.expectEqual(227 * KiB, rubin.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqual(@as(?u32, 327 * KiB), rubin.limits.sharedMemoryPerBlockOversized);
    try std.testing.expectEqual(@as(?u32, 328 * KiB), rubin.sharedMemoryPerSm(.oversized));
    try std.testing.expectEqual(@as(u32, 1), rubin.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = 327 * KiB,
        .sharedMemoryMode = .oversized,
    }));

    // Narrower PJRT opt-in hides oversized mode because PJRT does not expose it separately.
    const rubinNarrow = try sm107.resolve(.{ .arch = .sm107, .sharedMemoryPerBlockOptin = 64 * KiB });
    try std.testing.expectEqual(@as(?u32, null), rubinNarrow.limits.sharedMemoryPerBlockOversized);

    // Narrowed per-SM limit clamping perBlockOptin below driver opt-in also fails closed.
    const sm107NarrowSm = testDevice(.sm107, .{
        .optional = true,
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 100 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try sm107NarrowSm.resolve(.{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    // Drivers < 13.4 and unknown driver version must not query attr 150.
    const sm107OldDriver = testDevice(.sm107, .{
        .optional = true,
        .driverVersion = @as(?u32, 13030),
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try sm107OldDriver.resolve(.{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    const sm107UnknownVersion = testDevice(.sm107, .{
        .optional = true,
        .driverVersion = @as(?u32, null),
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try sm107UnknownVersion.resolve(.{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    // Unsupported/missing/zero/smaller attr 150 and missing driver opt-in degrade to null.
    const sm107MissingOversized = testDevice(.sm107, .{
        .optional = true,
        .smCount = 212,
        .optin = 227 * KiB,
        .missing = c.CU_DEVICE_ATTRIBUTE_MAX_OVERSIZED_SHARED_MEMORY_PER_BLOCK,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try sm107MissingOversized.resolve(.{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    const sm107ZeroOversized = testDevice(.sm107, .{
        .optional = true,
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 0,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try sm107ZeroOversized.resolve(.{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    const sm107SmallerOversized = testDevice(.sm107, .{
        .optional = true,
        .smCount = 212,
        .optin = 227 * KiB,
        .oversized = 128 * KiB,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try sm107SmallerOversized.resolve(.{ .arch = .sm107 })).limits.sharedMemoryPerBlockOversized);

    const sm107PjrtOnlyOptin = testDevice(.sm107, .{
        .optional = true,
        .smCount = 212,
        .optin = 0,
        .oversized = 327 * KiB,
        .sharedMemoryPerSm = 228 * KiB,
    });
    try std.testing.expectEqual(@as(?u32, null), (try sm107PjrtOnlyOptin.resolve(.{ .arch = .sm107, .sharedMemoryPerBlockOptin = 227 * KiB })).limits.sharedMemoryPerBlockOversized);

    // RTX 5090 (SM120) reports oversized == opt-in (99 KiB): hardware does not support oversized mode.
    const sm120 = testDevice(.sm120, .{
        .optional = true,
        .smCount = 170,
        .optin = 99 * KiB,
        .oversized = 99 * KiB,
        .sharedMemoryPerSm = 100 * KiB,
    });
    const rtx5090 = try sm120.resolve(.{ .arch = .sm120 });
    try std.testing.expectEqual(99 * KiB, rtx5090.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqual(@as(?u32, null), rtx5090.limits.sharedMemoryPerBlockOversized);

    const overReserved = testDevice(.sm90, .{
        .optional = true,
        .smCount = 132,
        .optin = 227 * KiB,
        .reservedSharedMemory = 228 * KiB,
    });
    try std.testing.expectError(error.InvalidDeviceProperties, overReserved.resolve(.{ .arch = .sm90 }));

    const badThreads = testDevice(.sm90, .{
        .optional = true,
        .smCount = 132,
        .optin = 227 * KiB,
        .maxThreadsPerBlock = 1024,
        .maxThreadsPerSm = 512,
    });
    try std.testing.expectError(error.InvalidDeviceProperties, badThreads.resolve(.{ .arch = .sm90 }));

    const narrowBlock = testDevice(.sm90, .{
        .optional = true,
        .smCount = 132,
        .optin = 227 * KiB,
        .maxThreadsPerBlock = 512,
    });
    const clamped = try narrowBlock.resolve(.{ .arch = .sm90 });
    try std.testing.expectEqual([3]u32{ 512, 512, 64 }, clamped.limits.maxBlockDimensions);

    // An unaligned sharedMemoryPerSm must floor perBlockOptin so rounding
    // shared + reserved up to sharedMemoryAllocationBytes still fits 1 block/SM.
    const unalignedSm = testDevice(.sm90, .{
        .optional = true,
        .smCount = 132,
        .optin = 227 * KiB,
        .sharedMemoryPerSm = 100 * KiB + 64,
        .reservedSharedMemory = KiB,
    });
    const floored = try unalignedSm.resolve(.{ .arch = .sm90 });
    try std.testing.expectEqual(99 * KiB, floored.limits.sharedMemoryPerBlockOptin);
    try std.testing.expectEqual(@as(?u32, null), floored.limits.sharedMemoryPerBlockOversized);
    try std.testing.expectEqual(@as(u32, 1), floored.maxResidentBlocksPerSm(.{
        .threadsPerBlock = 128,
        .sharedMemoryBytes = floored.limits.sharedMemoryPerBlockOptin,
        .sharedMemoryMode = .optIn,
    }));
}

test "CUDA resolves SM103 launch capacities and occupancy limits" {
    if (comptime !platforms_options.cuda_enabled) return error.SkipZigTest;
    const full = testDevice(.sm103, .{ .optional = true, .smCount = 152, .optin = 227 * KiB, .l2CacheBytes = 96 * 1024 * KiB });
    const first = try full.resolve(.{ .arch = .sm103, .smCount = 160 });
    try std.testing.expectEqual(152, first.limits.smCount);
    try std.testing.expectEqual(96 * 1024 * KiB, first.limits.l2CacheBytes);
    try std.testing.expectEqual(228 * KiB, first.limits.sharedMemoryPerSm);
    try std.testing.expectEqual(2, first.maxResidentBlocksPerSm(.{ .threadsPerBlock = 256, .sharedMemoryBytes = 100 * KiB, .sharedMemoryMode = .optIn }));
    try std.testing.expectEqual(0, first.maxResidentBlocksPerSm(.{ .threadsPerBlock = 256, .sharedMemoryBytes = 100 * KiB, .sharedMemoryMode = .default }));
    try std.testing.expectEqual(1, first.maxResidentBlocksPerSm(.{ .threadsPerBlock = 256, .sharedMemoryBytes = 227 * KiB, .sharedMemoryMode = .optIn }));
    try std.testing.expect(first.limits.clusterLaunch and first.limits.cooperativeLaunch and first.limits.tensorMapAccess);
}

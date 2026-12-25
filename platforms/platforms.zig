const std = @import("std");

const cpu = @import("platforms/cpu");
const cuda = @import("platforms/cuda");
const furiosa = @import("platforms/furiosa");
const metal = @import("platforms/metal");
const neuron = @import("platforms/neuron");
const oneapi = @import("platforms/oneapi");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");
const rocm = @import("platforms/rocm");
const tpu = @import("platforms/tpu");

const platforms = @This();

pub const Platform = enum {
    cpu,
    cuda,
    rocm,
    tpu,
    neuron,
    oneapi,
    metal,
    furiosa,

    pub fn selectFirstAcceleratorEnabled() error{Unavailable}!Platform {
        inline for (@typeInfo(Platform).@"enum".field_names) |field| {
            const target: Platform = @field(Platform, field);
            if (comptime (target != .cpu and target.isEnabled())) return target;
        }

        if (!comptime Platform.cpu.isEnabled()) @compileError("No platform was enabled, use --@zml//platforms:cuda=true to eg enable Cuda");
        return .cpu;
    }

    pub fn isEnabled(target: Platform) bool {
        return switch (target) {
            inline else => |tag| @field(platforms_options, @tagName(tag) ++ "_enabled"),
        };
    }

    pub fn load(target: Platform, allocator: std.mem.Allocator, io: std.Io) !*const pjrt.Api {
        return switch (target) {
            inline else => |tag| @field(platforms, @tagName(tag)).load(allocator, io),
        };
    }

    pub fn queryDeviceCapabilities(
        target: Platform,
        io: std.Io,
        api: *const pjrt.Api,
        device: *const pjrt.Device,
        description: *const pjrt.DeviceDescription,
    ) error{ Unavailable, UnsupportedArchitecture, InvalidDeviceProperties }!Capabilities {
        switch (target) {
            inline else => |backend| {
                const name = @tagName(backend);
                if (@FieldType(Capabilities, name) == void) return @unionInit(Capabilities, name, {});
                if (comptime !backend.isEnabled()) return error.Unavailable;
                const capabilities = try @field(platforms, name).queryCapabilities(io, api, device, description);
                return @unionInit(Capabilities, name, capabilities);
            },
        }
    }
};

/// Compute capability and hardware limits shared by homogeneous devices.
/// Key kernel caches and specializations on full `Capabilities` (`eql`) or the
/// exact fields used, not on `arch` alone: identical architectures can differ
/// across SKUs, MIG partitions, CU masks, or RDNA CU/WGP modes.
pub const Capabilities = union(Platform) {
    cpu: void,
    cuda: cuda.Capabilities,
    rocm: rocm.Capabilities,
    tpu: tpu.Capabilities,
    neuron: void,
    oneapi: oneapi.Capabilities,
    metal: metal.Capabilities,
    furiosa: void,

    pub const Cuda = cuda.Capabilities;
    pub const Rocm = rocm.Capabilities;
    pub const Tpu = tpu.Capabilities;
    pub const OneApi = oneapi.Capabilities;
    pub const Metal = metal.Capabilities;

    /// GPU capabilities across CUDA, ROCm, oneAPI and Metal.
    /// Reuses XLA's GPU terminology for properties common to all four backends.
    pub const Gpu = union(enum) {
        cuda: cuda.Capabilities,
        rocm: rocm.Capabilities,
        oneapi: oneapi.Capabilities,
        metal: metal.Capabilities,

        /// Per-device GPU parallelism for sizing launch grids. Counts SMs on CUDA,
        /// CUs or WGPs on ROCm, Xe-cores on oneAPI and GPU cores on Metal.
        pub fn coreCount(self: Gpu) u32 {
            return switch (self) {
                .cuda => |c| c.sm_count,
                .rocm => |r| r.multiprocessor_count,
                .oneapi => |o| o.xe_core_count,
                .metal => |m| m.gpu_core_count,
            };
        }

        /// Maximum shared memory usable by a single thread block / work-group in bytes.
        /// Maps to `max_shared_memory_per_block` on CUDA, `max_lds_per_workgroup` on ROCm,
        /// `max_slm_per_workgroup` on oneAPI, and `max_threadgroup_memory_bytes` on Metal.
        /// On CUDA this is the dynamic opt-in ceiling (XLA opts dynamic shared memory
        /// in automatically); static `.shared` stays capped by `cuda.Capabilities.max_static_shared_memory_per_block`.
        pub fn maxSharedMemoryPerBlock(self: Gpu) u32 {
            return switch (self) {
                .cuda => |c| c.max_shared_memory_per_block,
                .rocm => |r| r.max_lds_per_workgroup,
                .oneapi => |o| o.max_slm_per_workgroup,
                .metal => |m| m.max_threadgroup_memory_bytes,
            };
        }
    };

    /// Returns the GPU capabilities union for GPU platforms, or null for non-GPU platforms.
    pub fn gpu(self: Capabilities) ?Gpu {
        return switch (self) {
            inline .cuda, .rocm, .oneapi, .metal => |caps, tag| @unionInit(Gpu, @tagName(tag), caps),
            .cpu, .tpu, .neuron, .furiosa => null,
        };
    }

    pub fn eql(self: Capabilities, other: Capabilities) bool {
        if (std.meta.activeTag(self) != std.meta.activeTag(other)) return false;
        switch (self) {
            inline else => |caps, backend| {
                const T = @TypeOf(caps);
                if (T == void) return true;
                const rhs = @field(other, @tagName(backend));
                if (@hasDecl(T, "eql")) return caps.eql(rhs);
                return std.meta.eql(caps, rhs);
            },
        }
    }
};

pub const load = Platform.load;
pub const isEnabled = Platform.isEnabled;

test {
    std.testing.refAllDecls(Capabilities);
    std.testing.refAllDecls(Capabilities.Gpu);
}

test "Capabilities.Gpu projects coreCount and maxSharedMemoryPerBlock across GPU backends" {
    const cuda_caps: Capabilities = .{ .cuda = .{
        .arch = .sm90,
        .sm_count = 132,
        .l2_cache_bytes = 0,
        .max_threads_per_block = 0,
        .max_block_dimensions = .{ 0, 0, 0 },
        .max_grid_dimensions = .{ 0, 0, 0 },
        .max_threads_per_sm = 0,
        .max_blocks_per_sm = 0,
        .registers_per_sm = 0,
        .registers_per_block = 0,
        .max_static_shared_memory_per_block = 0,
        .max_shared_memory_per_block = 227 * 1024,
        .reserved_shared_memory_per_block = 0,
        .shared_memory_per_sm = 0,
        .cooperative_launch = false,
        .cluster_launch = false,
        .tensor_map_access = false,
    } };
    const rocm_caps: Capabilities = .{ .rocm = .{
        .arch = .gfx942,
        .multiprocessor_count = 304,
        .xcc_count = 0,
        .local_l2_cache_bytes = 0,
        .max_threads_per_workgroup = 0,
        .max_workgroup_dimensions = .{ 0, 0, 0 },
        .max_grid_dimensions = .{ 0, 0, 0 },
        .max_waves_per_multiprocessor = 0,
        .max_lds_per_workgroup = 64 * 1024,
        .lds_per_multiprocessor = 0,
    } };
    const oneapi_caps: Capabilities = .{ .oneapi = .{
        .arch = .bmg,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 128 * 1024,
    } };
    const metal_caps: Capabilities = .{ .metal = .{
        .arch = Capabilities.Metal.Arch.fromName("applegpu_g16s").?,
        .gpu_core_count = 40,
        .max_threadgroup_memory_bytes = 32 * 1024,
        .has_nax = false,
    } };

    try std.testing.expectEqual(@as(?Capabilities.Gpu, null), (Capabilities{ .cpu = {} }).gpu());
    try std.testing.expectEqual(@as(?Capabilities.Gpu, null), (Capabilities{ .tpu = .{ .arch = .v7x } }).gpu());

    for ([_]struct { caps: Capabilities, cores: u32, smem: u32 }{
        .{ .caps = cuda_caps, .cores = 132, .smem = 227 * 1024 },
        .{ .caps = rocm_caps, .cores = 304, .smem = 64 * 1024 },
        .{ .caps = oneapi_caps, .cores = 32, .smem = 128 * 1024 },
        .{ .caps = metal_caps, .cores = 40, .smem = 32 * 1024 },
    }) |case| {
        const gpu = case.caps.gpu().?;
        try std.testing.expectEqual(case.cores, gpu.coreCount());
        try std.testing.expectEqual(case.smem, gpu.maxSharedMemoryPerBlock());
    }

    // Capabilities.eql handles void payloads, mismatched tags, and custom eql (Metal case-insensitivity).
    try std.testing.expect((Capabilities{ .cpu = {} }).eql(.{ .cpu = {} }));
    try std.testing.expect(!(Capabilities{ .cpu = {} }).eql(cuda_caps));
    var metal_upper = metal_caps;
    metal_upper.metal.arch = Capabilities.Metal.Arch.fromName("APPLEGPU_G16S").?;
    try std.testing.expect(metal_caps.eql(metal_upper));
    metal_upper.metal.gpu_core_count = 32;
    try std.testing.expect(!metal_caps.eql(metal_upper));
}

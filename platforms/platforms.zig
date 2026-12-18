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
        api: *const pjrt.Api,
        device: *const pjrt.Device,
        description: *const pjrt.DeviceDescription,
    ) error{ Unavailable, UnsupportedArchitecture, InvalidDeviceProperties }!Capabilities {
        switch (target) {
            inline else => |backend| {
                const name = @tagName(backend);
                if (@FieldType(Capabilities, name) == void) return @unionInit(Capabilities, name, {});
                if (comptime !backend.isEnabled()) return error.Unavailable;
                const capabilities = try @field(platforms, name).queryCapabilities(api, device, description);
                return @unionInit(Capabilities, name, capabilities);
            },
        }
    }
};

/// Compute capability and hardware limits shared by homogeneous devices.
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
                .cuda => |c| c.limits.smCount,
                .rocm => |r| r.limits.multiprocessorCount,
                .oneapi => |o| o.limits.xeCoreCount,
                .metal => |m| m.limits.gpuCoreCount,
            };
        }

        /// Per-block opt-in shared memory limit in bytes. Maps to opt-in shared memory
        /// on CUDA, opt-in LDS on ROCm, SLM per work-group on oneAPI and threadgroup
        /// memory on Metal.
        pub fn sharedMemoryPerBlockOptin(self: Gpu) u32 {
            return switch (self) {
                .cuda => |c| c.limits.sharedMemoryPerBlockOptin,
                .rocm => |r| r.limits.ldsPerWorkgroupOptin,
                .oneapi => |o| o.limits.slmPerWorkgroup,
                .metal => |m| m.limits.maxThreadgroupMemoryBytes,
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

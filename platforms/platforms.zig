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
    pub const OneApi = oneapi.Capabilities;
    pub const Tpu = tpu.Capabilities;
    pub const Metal = metal.Capabilities;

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

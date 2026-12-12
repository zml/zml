//! Hardware identities and tuning capabilities, independent of kernel backends.
const std = @import("std");

const cuda = @import("platforms/cuda");
const oneapi = @import("platforms/oneapi");
const rocm = @import("platforms/rocm");

const Platform = @import("platforms.zig").Platform;

/// The common compute capability and conservative hardware properties of a device set.
pub const Capabilities = union(Platform) {
    cpu: void,
    cuda: cuda.Capabilities,
    rocm: rocm.Capabilities,
    tpu: void,
    neuron: void,
    oneapi: oneapi.Capabilities,
    metal: void,
    furiosa: void,

    pub const Cuda = cuda.Capabilities;
    pub const Rocm = rocm.Capabilities;
    pub const OneApi = oneapi.Capabilities;

    pub fn merge(self: Capabilities, other: Capabilities) error{HeterogeneousDevices}!Capabilities {
        if (std.meta.activeTag(self) != std.meta.activeTag(other)) return error.HeterogeneousDevices;
        return switch (self) {
            .cuda => |caps| .{ .cuda = caps.merge(other.cuda) orelse return error.HeterogeneousDevices },
            .rocm => |caps| .{ .rocm = caps.merge(other.rocm) orelse return error.HeterogeneousDevices },
            .oneapi => |caps| .{ .oneapi = caps.merge(other.oneapi) orelse return error.HeterogeneousDevices },
            .cpu, .tpu, .neuron, .metal, .furiosa => self,
        };
    }
};

test "capability merges require matching targets and compute architectures" {
    const known: Capabilities = .{ .cuda = .init(.sm100, .{}) };
    try std.testing.expectEqualDeep(known, try known.merge(known));
    for ([_]Capabilities{ .{ .cuda = .init(.sm103, .{}) }, .cpu }) |other| {
        try std.testing.expectError(error.HeterogeneousDevices, known.merge(other));
        try std.testing.expectError(error.HeterogeneousDevices, other.merge(known));
    }
}

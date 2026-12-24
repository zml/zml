const std = @import("std");

const stdx = @import("stdx");
const nn = @import("zml/nn");

pub const cute = @import("zml/kernels/flash_attention/cute");
pub const metal = @import("zml/kernels/flash_attention/metal");
pub const nki = @import("zml/kernels/flash_attention/nki");
pub const xegpu = @import("zml/kernels/flash_attention/xegpu");
const zml = @import("zml/core");
const Options = @import("zml/attention/options");

test {
    std.testing.refAllDecls(@This());
}

pub fn isAvailable(platform: *const zml.Platform) bool {
    return switch (platform.target) {
        .neuron => true,
        .metal => true,
        .cuda => if (cute.isAvailable(platform)) true else false,
        .oneapi => xegpu.isAvailable(platform),
        .cpu, .rocm, .tpu, .furiosa => false,
    };
}

pub const Backend = enum {
    cute,
    nki,
    metal,
    xegpu,

    pub fn auto(platform: *const zml.Platform) Backend {
        return switch (platform.target) {
            .neuron => .nki,
            .metal => .metal,
            .cuda => .cute,
            .oneapi => .xegpu,
            .cpu, .rocm, .tpu, .furiosa => stdx.debug.panic("Flash attention is not available on the {} platform", .{platform.target}),
        };
    }

    pub fn isAvailable(backend: Backend, platform: *const zml.Platform) bool {
        return switch (backend) {
            .cute => cute.isAvailable(platform),
            .nki => platform.target == .neuron,
            .metal => platform.target == .metal,
            .xegpu => xegpu.isAvailable(platform),
        };
    }
};

pub const Parameters = union(Backend) {
    cute: void,
    nki: nki.Parameters,
    metal: void,
    xegpu: void,

    pub const InitOptions = union(Backend) {
        cute: void,
        nki: nki.Parameters,
        metal: void,
        xegpu: void,

        pub fn fromBackend(backend: Backend) InitOptions {
            return switch (backend) {
                .cute => .{ .cute = {} },
                .nki => .{ .nki = .init() },
                .metal => .{ .metal = {} },
                .xegpu => .{ .xegpu = {} },
            };
        }
    };

    pub fn init(opts: InitOptions) Parameters {
        return switch (opts) {
            .cute => .{ .cute = {} },
            .nki => |v| .{ .nki = v },
            .metal => .{ .metal = {} },
            .xegpu => .{ .xegpu = {} },
        };
    }
};

pub const Metadata = union(Backend) {
    cute: void,
    nki: void,
    metal: metal.Metadata,
    xegpu: void,

    pub const InitOptions = union(Backend) {
        cute: void,
        nki: void,
        metal: void,
        xegpu: void,

        pub fn fromBackend(backend: Backend) InitOptions {
            return switch (backend) {
                .cute => .{ .cute = {} },
                .nki => .{ .nki = {} },
                .metal => .{ .metal = {} },
                .xegpu => .{ .xegpu = {} },
            };
        }
    };

    pub fn init(opts: InitOptions) Metadata {
        return switch (opts) {
            .cute => .{ .cute = {} },
            .nki => .{ .nki = {} },
            .metal => .{ .metal = .init() },
            .xegpu => .{ .xegpu = {} },
        };
    }

    pub fn initBuffer(self: Metadata, io: std.Io, platform: *const zml.Platform) !zml.Bufferized(Metadata) {
        return switch (self) {
            .cute => .{ .cute = {} },
            .nki => .{ .nki = {} },
            .xegpu => .{ .xegpu = {} },
            inline else => |v, tag| @unionInit(zml.Bufferized(Metadata), @tagName(tag), try v.initBuffer(io, platform)),
        };
    }

    pub fn deinitBuffer(self: *zml.Bufferized(Metadata)) void {
        switch (self.*) {
            .cute => {},
            .nki => {},
            .xegpu => {},
            .metal => |*v| metal.Metadata.deinitBuffer(v),
        }
    }
};

/// Causal attention as used in transformers.
///
/// **Shapes**:
///   - q, result: .{ .q, .h, .hd }
///   - k, v:      .{ .k, .h, .hd }
///
/// Where:
///   - .h is the number of head
///   - .q is the number of queries
///   - .k is the number of keys
///   - .hd is the head dimension
pub fn attention(q: zml.Tensor, k: zml.Tensor, v: zml.Tensor, token_index: zml.Tensor, metadata: Metadata, parameters: Parameters, opts: Options) zml.Tensor {
    stdx.debug.assert(zml.Compiler.current().manual_computation_depth > 0, "Attention kernels require an explicit manualComputation boundary", .{});
    return switch (parameters) {
        .cute => cute.attention(q, k, v, token_index, opts.causal),
        // The NKI kernel is causal only.
        .nki => if (opts.causal) nki.attention(q, k, v, token_index, parameters.nki) else nn.sdpa(q, k, v, .{}),
        .metal => metal.attention(q, k, v, token_index, metadata.metal, opts.causal),
        .xegpu => xegpu.attention(q, k, v, token_index, opts.causal),
    };
}

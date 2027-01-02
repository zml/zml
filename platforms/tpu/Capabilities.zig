//! TPU hardware capabilities.
//!
//! PJRT discovery identifies the chip architecture from `device_kind`, and
//! every TensorCore geometry, scratchpad capacity, and MXU property below is
//! fixed by the architecture. Architecture geometry, scratchpad capacities,
//! and nominal peak rates are per physical TensorCore (including in MegaCore
//! mode). A missing rate does not imply lack of operand support; see
//! `supportsMatmul`.
//! https://github.com/jax-ml/jax/blob/09f032dfcbdbe59e36bd4bbc02040545cb9c7d1e/jax/_src/tpu_info.py

const std = @import("std");

const KiB = 1024;
const MiB = 1024 * KiB;
const Capabilities = @This();

arch: Arch,

/// Vector register lanes (32-bit elements).
pub const num_lanes: u16 = 128;

/// XLA's Mosaic TPU compiler pass (`tpu_custom_call`) only supports TPU v4+;
/// v2 and v3 lack Mosaic lowering and must fall back to StableHLO.
pub fn supportsMosaic(self: Capabilities) bool {
    return switch (self.arch.generation()) {
        .v2, .v3 => false,
        .v4, .v5, .v6, .v7, .v8 => true,
    };
}

/// Physical TensorCore count, independent of how PJRT exposes the chip's devices.
pub fn tensorCoresPerChip(self: Capabilities) u8 {
    return switch (self.arch) {
        .v2, .v3, .v4, .v5p, .v7, .v7x, .v8i => 2,
        .v4i, .v5e, .v6e, .v8t => 1,
    };
}

/// Vector register sublanes (32-bit elements).
pub fn numSublanes(self: Capabilities) u16 {
    return if (self.arch == .v8t) 16 else 8;
}

/// Default number of rows in a VMEM tile. XLA flags can override this layout.
pub fn sublaneTiling(self: Capabilities, element_bits: u16) u16 {
    const packing: u16 = switch (element_bits) {
        2, 4, 8, 32 => @divExact(32, element_bits),
        16 => switch (self.arch.generation()) {
            .v2, .v3, .v4, .v5, .v6 => 1,
            .v7, .v8 => 2,
        },
        else => @panic("TPU sublane tiling requires 2-, 4-, 8-, 16- or 32-bit elements"),
    };
    return self.numSublanes() * packing;
}

/// Columns in each matrix multiply unit's systolic array.
pub fn mxuColumnSize(self: Capabilities) u16 {
    return switch (self.arch.generation()) {
        .v2, .v3, .v4, .v5 => 128,
        .v6, .v7, .v8 => 256,
    };
}

pub fn numMxus(self: Capabilities) u8 {
    return switch (self.arch.generation()) {
        .v2 => 1,
        .v3, .v6, .v7, .v8 => 2,
        .v4, .v5 => 4,
    };
}

/// 32-bit accumulator buffers per MXU, each `numSublanes()` by `mxuColumnSize()`.
pub fn numAccumulators(self: Capabilities) ?u16 {
    return switch (self.arch.generation()) {
        .v2, .v3, .v4, .v5, .v6 => null,
        .v7 => 128,
        .v8 => 256,
    };
}

/// Kernel buffers and register spills share VMEM.
pub fn vmemCapacityBytes(self: Capabilities) u64 {
    return switch (self.arch) {
        .v2, .v3, .v4i, .v4 => 16 * MiB,
        .v5p, .v7, .v7x => 64 * MiB,
        .v5e, .v6e, .v8t => 128 * MiB,
        .v8i => 192 * MiB,
    };
}

pub fn smemCapacityBytes(self: Capabilities) u64 {
    return switch (self.arch.generation()) {
        .v2, .v3 => 16 * KiB,
        .v4, .v5, .v6, .v7, .v8 => 1 * MiB,
    };
}

/// Hardware v4 CMEM is 128 MiB per chip (64 MiB/TC on v4, 128 MiB on v4i);
/// JAX's `tpu_info.py` rounds this to 134_000_000 decimal bytes, which
/// understates the exact power-of-two scratchpad capacity.
pub fn cmemCapacityBytes(self: Capabilities) ?u64 {
    return if (self.arch.generation() == .v4) @divExact(@as(u64, 128 * MiB), self.tensorCoresPerChip()) else null;
}

/// Nominal HBM bytes per TensorCore, before runtime reservations
/// (matches upstream JAX `tpu_info.py`'s 3-significant-figure figures).
pub fn nominalHbmCapacityBytes(self: Capabilities) u64 {
    const per_chip: u64 = switch (self.arch) {
        .v2 => 16_000_000_000,
        .v3, .v4, .v6e => 34_400_000_000,
        .v4i => 8_590_000_000,
        .v5e => 17_200_000_000,
        .v5p => 103_000_000_000,
        .v7, .v7x => 206_000_000_000,
        .v8i => 309_000_000_000,
        .v8t => 231_000_000_000,
    };
    return @divExact(per_chip, self.tensorCoresPerChip());
}

/// Theoretical HBM bandwidth in bytes/second per TensorCore.
pub fn peakHbmBandwidthBytesPerSecond(self: Capabilities) u64 {
    const per_chip: u64 = switch (self.arch) {
        .v2 => 716_000_000_000,
        .v3 => 825_000_000_000,
        .v4i => 614_000_000_000,
        .v4 => 1_230_000_000_000,
        .v5e => 820_000_000_000,
        .v5p => 2_460_000_000_000,
        .v6e => 1_640_000_000_000,
        .v7, .v7x => 7_400_000_000_000,
        .v8i => 8_600_000_000_000,
        .v8t => 6_400_000_000_000,
    };
    return @divExact(per_chip, self.tensorCoresPerChip());
}

/// Peak BF16 operations/second per TensorCore, counting a multiply-add as two operations.
pub fn peakBf16OpsPerSecond(self: Capabilities) u64 {
    const per_chip: u64 = switch (self.arch) {
        .v2 => 46_000_000_000_000,
        .v3 => 140_000_000_000_000,
        .v4i => 137_000_000_000_000,
        .v4 => 275_000_000_000_000,
        .v5e => 197_000_000_000_000,
        .v5p => 459_000_000_000_000,
        .v6e => 920_000_000_000_000,
        .v7, .v7x => 2_310_000_000_000_000,
        .v8i => 1_101_000_000_000_000,
        .v8t => 996_100_000_000_000,
    };
    return @divExact(per_chip, self.tensorCoresPerChip());
}

/// Peak FP8 operations/second per TensorCore, counting a multiply-add as two operations.
/// Use supportsMatmul to check native operand types independently of peak rates.
pub fn peakFp8OpsPerSecond(self: Capabilities) ?u64 {
    const per_chip: u64 = switch (self.arch) {
        .v2, .v3, .v4i, .v4, .v5e, .v5p => return null,
        .v6e => 920_000_000_000_000,
        .v7, .v7x => 4_600_000_000_000_000,
        .v8i => 8_808_000_000_000_000,
        .v8t => 5_976_900_000_000_000,
    };
    return @divExact(per_chip, self.tensorCoresPerChip());
}

/// Peak INT8 operations/second per TensorCore, counting a multiply-add as two operations.
pub fn peakInt8OpsPerSecond(self: Capabilities) ?u64 {
    const per_chip: u64 = switch (self.arch) {
        .v2, .v3, .v4i, .v4, .v7, .v7x, .v8i => return null,
        .v5e => 394_000_000_000_000,
        .v5p => 918_000_000_000_000,
        .v6e => 1_840_000_000_000_000,
        .v8t => 996_100_000_000_000,
    };
    return @divExact(per_chip, self.tensorCoresPerChip());
}

/// Peak INT4 operations/second per TensorCore, counting a multiply-add as two operations.
pub fn peakInt4OpsPerSecond(self: Capabilities) ?u64 {
    const per_chip: u64 = switch (self.arch) {
        .v2, .v3, .v4i, .v4, .v7, .v7x, .v8i => return null,
        .v5e => 788_000_000_000_000,
        .v5p => 1_840_000_000_000_000,
        .v6e => 3_680_000_000_000_000,
        .v8t => 11_953_800_000_000_000,
    };
    return @divExact(per_chip, self.tensorCoresPerChip());
}

/// Whether the MXU accepts this pair of operand types without inserting casts.
/// Mirrors upstream JAX `tpu_info.py`'s `is_matmul_supported` contract: on v2/v3
/// only f32 x f32 executes natively without casts, and v8t excludes u4 (b/543848756).
pub fn supportsMatmul(self: Capabilities, operands: struct { lhs: MatmulDType, rhs: MatmulDType }) bool {
    const lhs = operands.lhs;
    const rhs = operands.rhs;
    return switch (self.arch) {
        .v2, .v3 => lhs == .f32 and rhs == .f32,
        .v4i, .v4 => switch (lhs) {
            .f32, .bf16 => switch (rhs) {
                .f32, .bf16, .i8 => true,
                else => false,
            },
            else => false,
        },
        .v5e, .v5p, .v6e => switch (lhs) {
            .f32, .bf16, .f8e5m2, .f8e4m3b11fnuz => switch (rhs) {
                .f32, .bf16, .f8e5m2, .f8e4m3b11fnuz => true,
                else => false,
            },
            .i8, .u8 => switch (rhs) {
                .i8, .u8 => true,
                else => false,
            },
            .i4, .u4 => switch (rhs) {
                .i4, .u4 => true,
                else => false,
            },
            else => false,
        },
        .v7, .v7x, .v8i, .v8t => switch (lhs) {
            .f32, .bf16, .f8e5m2, .f8e4m3fn => switch (rhs) {
                .f32, .bf16 => lhs == .f32 or lhs == .bf16,
                .f8e5m2, .f8e4m3fn => true,
                .i4 => self.arch == .v8i or self.arch == .v8t,
                .u4 => self.arch == .v8i,
                else => false,
            },
            else => false,
        },
    };
}

pub const Generation = enum(u8) { v2 = 2, v3, v4, v5, v6, v7, v8 };

/// Native MXU matmul operand types.
pub const MatmulDType = enum {
    f32,
    bf16,
    f8e5m2,
    f8e4m3b11fnuz,
    f8e4m3fn,
    i8,
    u8,
    i4,
    u4,
};

pub const Arch = enum {
    v2,
    v3,
    v4i,
    v4,
    v5e,
    v5p,
    v6e,
    v7,
    v7x,
    v8i,
    v8t,

    /// Hardware generation shared by variants such as v5e and v5p.
    pub fn generation(self: Arch) Generation {
        return switch (self) {
            .v2 => .v2,
            .v3 => .v3,
            .v4i, .v4 => .v4,
            .v5e, .v5p => .v5,
            .v6e => .v6,
            .v7, .v7x => .v7,
            .v8i, .v8t => .v8,
        };
    }
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

test "TPU VMEM tiling and per-TensorCore geometry cover all architectures" {
    for (std.enums.values(Arch)) |arch| {
        const caps: Capabilities = .{ .arch = arch };
        try std.testing.expect(caps.numSublanes() > 0);
        try std.testing.expect(caps.vmemCapacityBytes() > 0);
        try std.testing.expect(caps.smemCapacityBytes() > 0);
        _ = caps.cmemCapacityBytes();
        try std.testing.expect(caps.nominalHbmCapacityBytes() > 0);
        try std.testing.expect(caps.peakHbmBandwidthBytesPerSecond() > 0);
        try std.testing.expect(caps.peakBf16OpsPerSecond() > 0);
        _ = caps.peakFp8OpsPerSecond();
        _ = caps.peakInt8OpsPerSecond();
        _ = caps.peakInt4OpsPerSecond();
    }
    try std.testing.expectEqual(8, (Capabilities{ .arch = .v5p }).sublaneTiling(16));
    try std.testing.expectEqual(32, (Capabilities{ .arch = .v5p }).sublaneTiling(8));
    try std.testing.expectEqual(16, (Capabilities{ .arch = .v7x }).sublaneTiling(16));
    try std.testing.expectEqual(32, (Capabilities{ .arch = .v8t }).sublaneTiling(16));
    try std.testing.expectEqual(128, (Capabilities{ .arch = .v8t }).sublaneTiling(4));
}

test "TPU native MXU operands depend on variant, format and operand order" {
    const v4: Capabilities = .{ .arch = .v4 };
    const v5p: Capabilities = .{ .arch = .v5p };
    const v7: Capabilities = .{ .arch = .v7 };
    const v8i: Capabilities = .{ .arch = .v8i };
    const v8t: Capabilities = .{ .arch = .v8t };
    try std.testing.expect(v4.supportsMatmul(.{ .lhs = .bf16, .rhs = .i8 }));
    try std.testing.expect(!v4.supportsMatmul(.{ .lhs = .i8, .rhs = .bf16 }));
    try std.testing.expect(v5p.supportsMatmul(.{ .lhs = .f8e4m3b11fnuz, .rhs = .f8e5m2 }));
    try std.testing.expect(!v7.supportsMatmul(.{ .lhs = .f8e4m3b11fnuz, .rhs = .f8e5m2 }));
    try std.testing.expect(v7.supportsMatmul(.{ .lhs = .f8e4m3fn, .rhs = .f8e5m2 }));
    try std.testing.expect(v8i.supportsMatmul(.{ .lhs = .bf16, .rhs = .u4 }));
    try std.testing.expect(!v8t.supportsMatmul(.{ .lhs = .bf16, .rhs = .u4 }));
    try std.testing.expect(v8t.supportsMatmul(.{ .lhs = .bf16, .rhs = .f8e5m2 }));
    try std.testing.expect(!v8t.supportsMatmul(.{ .lhs = .f8e5m2, .rhs = .bf16 }));
    try std.testing.expect(!v8t.supportsMatmul(.{ .lhs = .f8e4m3fn, .rhs = .f32 }));
}

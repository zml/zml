const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

compute: Compute,
hardware: Hardware,

pub fn init(compute: Compute, properties: Hardware.Properties) Capabilities {
    return .{
        .compute = compute,
        .hardware = .{
            .limits = properties.restrict(compute.limits()),
            .properties = properties,
        },
    };
}

pub fn merge(lhs: Capabilities, rhs: Capabilities) ?Capabilities {
    if (lhs.compute != rhs.compute) return null;
    return .init(lhs.compute, lhs.hardware.properties.merge(rhs.hardware.properties));
}

pub const Hardware = struct {
    limits: Limits,
    properties: Properties,

    /// Architectural limits, for HIP's native wave size in the default CU (CDNA) or
    /// WGP (RDNA) mode. PerCu means one physical CU. Zero means the resource is absent.
    pub const Limits = struct {
        waveSize: u32,
        maxThreadsPerBlock: u32,
        simdsPerCu: u32,
        /// Resident waves per SIMD, before kernel resource usage.
        maxWavesPerSimd: u32,
        /// CUs sharing one LDS: a WGP on RDNA.
        computeUnitsPerLdsDomain: u32,
        sharedMemoryPerLdsDomain: u32,
        /// LDS per workgroup, static and dynamic combined.
        sharedMemoryPerBlock: u32,
        /// LDS allocation granularity, per workgroup. Not always a power of two.
        sharedMemoryAllocationBytes: u32,
        sharedMemoryBanks: u32,
        sharedMemoryBankBytes: u32,
        /// VGPR file per SIMD. From CDNA2 on, AGPRs are allocated from it too.
        vgprFileBytesPerSimd: u32,
        /// CDNA1's separate AGPR (MFMA accumulator) file per SIMD.
        separateAccumulatorFileBytesPerSimd: u32,
        /// VGPR allocation granularity, in registers per lane.
        vgprAllocationPerThread: u32,
        /// L1 on CDNA, L0 on RDNA.
        vectorCacheBytesPerCu: u32,

        pub fn maxWavesPerCu(self: Limits) u32 {
            return self.simdsPerCu * self.maxWavesPerSimd;
        }

        pub fn maxThreadsPerCu(self: Limits) u32 {
            return self.waveSize * self.maxWavesPerCu();
        }
    };

    /// HIP-reported device properties, see hardware_query.zig.
    ///
    /// PJRT can expose a partition of the device: zml/core/platform.zig narrows
    /// multiprocessorCount, sharedMemoryPerBlockLimit and globalMemoryBytes to it.
    /// The other fields are not rescaled. ROCm has no shared memory opt-in: PJRT's
    /// shared_memory_per_block_optin is the plain per-block limit.
    pub const Properties = struct {
        /// May count WGPs rather than CUs on RDNA.
        multiprocessorCount: ?u32 = null,
        /// Device cap on Limits.maxThreadsPerBlock.
        maxThreadsPerBlockLimit: ?u32 = null,
        /// Device cap on Limits.sharedMemoryPerBlock.
        sharedMemoryPerBlockLimit: ?u32 = null,
        l2CacheBytes: ?u64 = null,
        globalMemoryBytes: ?u64 = null,
        memoryBusWidthBits: ?u32 = null,
        clockRateKHz: ?u32 = null,
        /// Bandwidth also depends on the memory's transfers per clock, which is not reported.
        memoryClockRateKHz: ?u32 = null,
        /// Host/device copy engines, unrelated to direct-to-LDS loads.
        asyncEngineCount: ?u32 = null,
        concurrentKernels: ?bool = null,
        cooperativeLaunch: ?bool = null,
        integrated: ?bool = null,
        eccEnabled: ?bool = null,
        /// Accelerator complex dies (XCDs) in the visible partition.
        xccCount: ?u32 = null,

        fn merge(self: Properties, other: Properties) Properties {
            var result: Properties = .{};
            inline for (comptime std.meta.tags(std.meta.FieldEnum(Properties))) |field| {
                const name = comptime @tagName(field);
                const lhs = @field(self, name);
                const rhs = @field(other, name);
                @field(result, name) = switch (field) {
                    .multiprocessorCount,
                    .l2CacheBytes,
                    .globalMemoryBytes,
                    .memoryBusWidthBits,
                    .clockRateKHz,
                    .memoryClockRateKHz,
                    .asyncEngineCount,
                    => if (lhs != null and rhs != null) @min(lhs.?, rhs.?) else null,
                    // Unknown means unrestricted, so a known restriction is kept.
                    .maxThreadsPerBlockLimit, .sharedMemoryPerBlockLimit => if (lhs != null and rhs != null) @min(lhs.?, rhs.?) else lhs orelse rhs,
                    .concurrentKernels, .cooperativeLaunch => if (lhs == false or rhs == false) false else if (lhs == true and rhs == true) true else null,
                    // Configuration and topology cannot be ordered as capacities.
                    .integrated, .eccEnabled, .xccCount => if (lhs == rhs) lhs else null,
                };
            }
            return result;
        }

        fn restrict(self: Properties, architectureLimits: Limits) Limits {
            var result = architectureLimits;
            if (self.maxThreadsPerBlockLimit) |threads| result.maxThreadsPerBlock = @min(result.maxThreadsPerBlock, threads);
            if (self.sharedMemoryPerBlockLimit) |bytes| result.sharedMemoryPerBlock = @min(result.sharedMemoryPerBlock, bytes);
            return result;
        }
    };
};

/// Native hardware features. tensor* flags list the operand types matrix
/// instructions accept.
pub const Feature = enum {
    /// Matrix fused multiply-add instructions (CDNA).
    mfma,
    /// Wave matrix multiply-accumulate instructions (RDNA3 and later).
    wmma,
    /// Packed FP16 VALU arithmetic.
    packedFp16,
    /// Packed FP32 VALU arithmetic.
    packedFp32,
    tensorFp16,
    tensorBf16,
    tensorFp32,
    tensorFp64,
    tensorInt8,
    tensorInt4,
    /// CDNA3's reduced-precision XF32 MFMA, dropped in CDNA4.
    tensorXf32,
    /// E4M3/E5M2 FNUZ encodings, incompatible with OCP FP8.
    tensorFp8Fnuz,
    /// OCP E4M3/E5M2 encodings.
    tensorFp8,
    tensorFp6,
    tensorFp4,
    /// Matrix arithmetic with block-scaled operands.
    blockScaledMma,
    /// Structured-sparse WMMA.
    sparseWmma,
    /// Buffer loads directly into LDS, bypassing VGPRs.
    bufferLoadToLds,
    /// Global loads directly into LDS.
    globalLoadToLds,
    /// 12 and 16-byte direct-to-LDS loads per lane, in addition to 1, 2 and 4 bytes.
    wideLoadToLds,
};

/// Targets of one architecture can differ in features and geometry.
/// https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
/// https://github.com/ROCm/TheRock/blob/main/RELEASES.md#gfx-target-lookup-table
/// https://llvm.org/docs/AMDGPUUsage.html#processors
pub const Compute = enum {
    /// CDNA1: MI100.
    gfx908,
    /// CDNA2: MI200 series.
    gfx90a,
    /// CDNA3: MI300 series.
    gfx942,
    /// CDNA4: MI350 series.
    gfx950,
    /// RDNA2: RX 6800/6900 series.
    gfx1030,
    /// RDNA2: RX 6700/6750 XT.
    gfx1031,
    /// RDNA2: RX 6600 series.
    gfx1032,
    /// RDNA2 APU: Van Gogh (Steam Deck).
    gfx1033,
    /// RDNA2: RX 6500 XT.
    gfx1034,
    /// RDNA2 APU: Radeon 680M.
    gfx1035,
    /// RDNA2 APU: Raphael.
    gfx1036,
    /// RDNA3 (Navi 31): RX 7900 series.
    gfx1100,
    /// RDNA3 (Navi 32): RX 7800 and RX 7700 series.
    gfx1101,
    /// RDNA3 (Navi 33): RX 7600 series.
    gfx1102,
    /// RDNA3 APU: Phoenix.
    gfx1103,
    /// RDNA3.5: Strix Point (Ryzen AI 9 HX 375).
    gfx1150,
    /// RDNA3.5: Strix Halo (Ryzen AI Max+ 395).
    gfx1151,
    /// RDNA3.5: Krackan Point (Ryzen AI 7 350).
    gfx1152,
    /// RDNA3.5: Radeon 820M.
    gfx1153,
    /// RDNA4 (Navi 44): RX 9060 family.
    gfx1200,
    /// RDNA4 (Navi 48): RX 9070 family.
    gfx1201,

    pub const Architecture = enum {
        cdna1,
        cdna2,
        cdna3,
        cdna4,
        rdna2,
        rdna3,
        rdna3_5,
        rdna4,
    };

    pub fn architecture(self: Compute) Architecture {
        return switch (self) {
            .gfx908 => .cdna1,
            .gfx90a => .cdna2,
            .gfx942 => .cdna3,
            .gfx950 => .cdna4,
            .gfx1030, .gfx1031, .gfx1032, .gfx1033, .gfx1034, .gfx1035, .gfx1036 => .rdna2,
            .gfx1100, .gfx1101, .gfx1102, .gfx1103 => .rdna3,
            .gfx1150, .gfx1151, .gfx1152, .gfx1153 => .rdna3_5,
            .gfx1200, .gfx1201 => .rdna4,
        };
    }

    /// From LLVM's AMDGPU target definitions, which are more precise than HIP's
    /// datatype support tables: those include emulated types.
    /// https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/AMDGPU.td
    /// https://rocm.docs.amd.com/en/latest/reference/precision-support.html
    /// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/cross-arch/direct-to-lds-builtins.html
    pub fn supports(self: Compute, feature: Feature) bool {
        const arch = self.architecture();
        return switch (feature) {
            .packedFp16 => true,
            .mfma, .tensorFp32 => switch (arch) {
                .cdna1, .cdna2, .cdna3, .cdna4 => true,
                .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .wmma, .tensorInt4 => switch (arch) {
                .rdna3, .rdna3_5, .rdna4 => true,
                .cdna1, .cdna2, .cdna3, .cdna4, .rdna2 => false,
            },
            .tensorFp16, .tensorBf16, .tensorInt8 => switch (arch) {
                .cdna1, .cdna2, .cdna3, .cdna4, .rdna3, .rdna3_5, .rdna4 => true,
                .rdna2 => false,
            },
            .packedFp32, .tensorFp64 => switch (arch) {
                .cdna2, .cdna3, .cdna4 => true,
                .cdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .tensorXf32, .tensorFp8Fnuz => self == .gfx942,
            .tensorFp8 => switch (arch) {
                .cdna4, .rdna4 => true,
                .cdna1, .cdna2, .cdna3, .rdna2, .rdna3, .rdna3_5 => false,
            },
            .tensorFp6, .tensorFp4, .blockScaledMma, .wideLoadToLds => self == .gfx950,
            .sparseWmma => switch (arch) {
                .rdna4 => true,
                .cdna1, .cdna2, .cdna3, .cdna4, .rdna2, .rdna3, .rdna3_5 => false,
            },
            .bufferLoadToLds => switch (arch) {
                .cdna1, .cdna2, .cdna3, .cdna4, .rdna2 => true,
                .rdna3, .rdna3_5, .rdna4 => false,
            },
            .globalLoadToLds => switch (arch) {
                .cdna3, .cdna4 => true,
                .cdna1, .cdna2, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
        };
    }

    /// Accepts PJRT's target name; feature suffixes such as ":sramecc+:xnack-" are ignored.
    pub fn parse(text: []const u8) ?Compute {
        return std.meta.stringToEnum(Compute, std.mem.sliceTo(text, ':'));
    }

    /// Sources: LLVM's AMDGPU IsaInfo for wave and VGPR limits and allocation
    /// granularity, AMD's references for cache, register file and LDS sizes.
    /// https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/Utils/AMDGPUBaseInfo.cpp
    /// https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor
    /// https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
    /// https://rocm.docs.amd.com/projects/HIP/en/latest/understand/hardware_implementation.html#local-data-share-lds
    fn limits(self: Compute) Hardware.Limits {
        return switch (self) {
            .gfx908 => .{
                .waveSize = 64,
                .maxThreadsPerBlock = 1024,
                .simdsPerCu = 4,
                .maxWavesPerSimd = 10,
                .computeUnitsPerLdsDomain = 1,
                .sharedMemoryPerLdsDomain = 64 * KiB,
                .sharedMemoryPerBlock = 64 * KiB,
                .sharedMemoryAllocationBytes = 512,
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .vgprFileBytesPerSimd = 64 * KiB,
                .separateAccumulatorFileBytesPerSimd = 64 * KiB,
                .vgprAllocationPerThread = 4,
                .vectorCacheBytesPerCu = 16 * KiB,
            },
            .gfx90a, .gfx942 => .{
                .waveSize = 64,
                .maxThreadsPerBlock = 1024,
                .simdsPerCu = 4,
                .maxWavesPerSimd = 8,
                .computeUnitsPerLdsDomain = 1,
                .sharedMemoryPerLdsDomain = 64 * KiB,
                .sharedMemoryPerBlock = 64 * KiB,
                .sharedMemoryAllocationBytes = 512,
                .sharedMemoryBanks = 32,
                .sharedMemoryBankBytes = 4,
                .vgprFileBytesPerSimd = 128 * KiB,
                .separateAccumulatorFileBytesPerSimd = 0,
                .vgprAllocationPerThread = 8,
                .vectorCacheBytesPerCu = if (self == .gfx90a) 16 * KiB else 32 * KiB,
            },
            .gfx950 => .{
                .waveSize = 64,
                .maxThreadsPerBlock = 1024,
                .simdsPerCu = 4,
                .maxWavesPerSimd = 8,
                .computeUnitsPerLdsDomain = 1,
                .sharedMemoryPerLdsDomain = 160 * KiB,
                .sharedMemoryPerBlock = 160 * KiB,
                .sharedMemoryAllocationBytes = 1280,
                .sharedMemoryBanks = 64,
                .sharedMemoryBankBytes = 4,
                .vgprFileBytesPerSimd = 128 * KiB,
                .separateAccumulatorFileBytesPerSimd = 0,
                .vgprAllocationPerThread = 8,
                .vectorCacheBytesPerCu = 32 * KiB,
            },
            .gfx1030, .gfx1031, .gfx1032, .gfx1033, .gfx1034, .gfx1035, .gfx1036 => .{
                .waveSize = 32,
                .maxThreadsPerBlock = 1024,
                .simdsPerCu = 2,
                .maxWavesPerSimd = 16,
                .computeUnitsPerLdsDomain = 2,
                .sharedMemoryPerLdsDomain = 128 * KiB,
                .sharedMemoryPerBlock = 64 * KiB,
                .sharedMemoryAllocationBytes = 512,
                .sharedMemoryBanks = 64,
                .sharedMemoryBankBytes = 4,
                .vgprFileBytesPerSimd = 128 * KiB,
                .separateAccumulatorFileBytesPerSimd = 0,
                .vgprAllocationPerThread = 16,
                .vectorCacheBytesPerCu = 16 * KiB,
            },
            .gfx1100, .gfx1101, .gfx1102, .gfx1103, .gfx1150, .gfx1151, .gfx1152, .gfx1153, .gfx1200, .gfx1201 => blk: {
                const largeVgprFile = switch (self) {
                    .gfx1100, .gfx1101, .gfx1151, .gfx1200, .gfx1201 => true,
                    .gfx1102, .gfx1103, .gfx1150, .gfx1152, .gfx1153 => false,
                    .gfx908, .gfx90a, .gfx942, .gfx950, .gfx1030, .gfx1031, .gfx1032, .gfx1033, .gfx1034, .gfx1035, .gfx1036 => unreachable,
                };
                break :blk .{
                    .waveSize = 32,
                    .maxThreadsPerBlock = 1024,
                    .simdsPerCu = 2,
                    .maxWavesPerSimd = 16,
                    .computeUnitsPerLdsDomain = 2,
                    .sharedMemoryPerLdsDomain = 128 * KiB,
                    .sharedMemoryPerBlock = 64 * KiB,
                    .sharedMemoryAllocationBytes = 512,
                    .sharedMemoryBanks = 64,
                    .sharedMemoryBankBytes = 4,
                    .vgprFileBytesPerSimd = if (largeVgprFile) 192 * KiB else 128 * KiB,
                    .separateAccumulatorFileBytesPerSimd = 0,
                    .vgprAllocationPerThread = if (largeVgprFile) 24 else 16,
                    .vectorCacheBytesPerCu = 32 * KiB,
                };
            },
        };
    }
};

test "ROCm architecture parsing rejects missing and unrecognized architectures" {
    try std.testing.expectEqual(Compute.gfx942, Compute.parse("gfx942:sramecc+:xnack-"));
    try std.testing.expectEqual(null, Compute.parse(""));
    try std.testing.expectEqual(null, Compute.parse("gfx999"));
    try std.testing.expectEqual(null, Compute.parse("gfx942junk"));
    try std.testing.expectEqual(null, Compute.parse("unknown"));
    try std.testing.expectEqual(Compute.Architecture.cdna4, Compute.gfx950.architecture());
}

test "ROCm merges retain restrictions and require shared device facts" {
    const larger: Capabilities = .init(.gfx950, .{
        .multiprocessorCount = 256,
        .globalMemoryBytes = 288 * 1024 * 1024 * KiB,
        .sharedMemoryPerBlockLimit = 160 * KiB,
        .cooperativeLaunch = true,
        .concurrentKernels = true,
        .eccEnabled = true,
        .xccCount = 8,
    });
    const smaller: Capabilities = .init(.gfx950, .{
        .multiprocessorCount = 32,
        .globalMemoryBytes = 36 * 1024 * 1024 * KiB,
        .sharedMemoryPerBlockLimit = 64 * KiB,
        .maxThreadsPerBlockLimit = 512,
        .cooperativeLaunch = false,
        .concurrentKernels = true,
        .eccEnabled = false,
        .xccCount = 1,
    });
    const common = Capabilities.merge(larger, smaller).?;
    try std.testing.expectEqual(32, common.hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(36 * 1024 * 1024 * KiB, common.hardware.properties.globalMemoryBytes);
    try std.testing.expectEqual(64 * KiB, common.hardware.limits.sharedMemoryPerBlock);
    try std.testing.expectEqual(512, common.hardware.limits.maxThreadsPerBlock);
    try std.testing.expectEqual(false, common.hardware.properties.cooperativeLaunch);
    try std.testing.expectEqual(true, common.hardware.properties.concurrentKernels);
    try std.testing.expectEqual(null, common.hardware.properties.eccEnabled);
    try std.testing.expectEqual(null, common.hardware.properties.xccCount);
    try std.testing.expectEqualDeep(common, Capabilities.merge(smaller, larger).?);
    try std.testing.expectEqualDeep(larger, Capabilities.merge(larger, larger).?);

    const unreported: Capabilities = .init(.gfx950, .{});
    const partial = Capabilities.merge(common, unreported).?;
    try std.testing.expectEqual(null, partial.hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(null, partial.hardware.properties.globalMemoryBytes);
    try std.testing.expectEqual(null, partial.hardware.properties.concurrentKernels);
    try std.testing.expectEqual(false, partial.hardware.properties.cooperativeLaunch);
    try std.testing.expectEqual(64 * KiB, partial.hardware.limits.sharedMemoryPerBlock);
    try std.testing.expectEqual(512, partial.hardware.limits.maxThreadsPerBlock);
    try std.testing.expectEqualDeep(partial, larger.merge(smaller.merge(unreported).?).?);
    try std.testing.expectEqualDeep(partial, unreported.merge(smaller.merge(larger).?).?);

    const zero = Capabilities.merge(larger, .init(.gfx950, .{ .multiprocessorCount = 0, .sharedMemoryPerBlockLimit = 0 })).?;
    try std.testing.expectEqual(0, zero.hardware.properties.multiprocessorCount);
    try std.testing.expectEqual(0, zero.hardware.limits.sharedMemoryPerBlock);
}

test "ROCm capability merges reject different compute capabilities" {
    const gfx942: Capabilities = .init(.gfx942, .{});
    const gfx950: Capabilities = .init(.gfx950, .{});
    try std.testing.expectEqual(null, gfx942.merge(gfx950));
    try std.testing.expectEqual(null, gfx950.merge(gfx942));
}

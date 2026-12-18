const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

arch: Arch,
/// AMDHSA target feature polarity (`:sramecc`/`xnack`). AMDHSA code objects
/// compiled for concrete polarities fail to load on agents with opposing polarity.
targetFeatures: TargetFeatures,
limits: Limits,

/// HIP also requires grid[i] * workgroup[i] < 2^32 on every axis. These are
/// device limits only. Registers and LDS can further constrain a kernel.
/// https://github.com/ROCm/HIP/blob/develop/include/hip/hip_runtime_api.h#L6653-L6655
pub fn supportsLaunchDimensions(self: Capabilities, dims: struct { grid: [3]i32, workgroup: [3]i32 }) bool {
    var threads: i64 = 1;
    for (dims.grid, dims.workgroup, 0..) |grid, workgroup, i| {
        if (grid <= 0 or grid > self.limits.maxGridDimensions[i] or
            workgroup <= 0 or workgroup > self.limits.maxWorkgroupDimensions[i] or
            @as(i64, grid) * workgroup > std.math.maxInt(u32)) return false;
        threads = std.math.mul(i64, threads, workgroup) catch return false;
        if (threads > self.limits.maxThreadsPerWorkgroup) return false;
    }
    return true;
}

pub const TargetFeatureState = enum { any, off, on };

/// AMDHSA target-ID feature polarity (`:sramecc±`, `:xnack±`).
pub const TargetFeatures = struct {
    sramecc: TargetFeatureState,
    xnack: TargetFeatureState,

    pub const any: TargetFeatures = .{ .sramecc = .any, .xnack = .any };
};

pub const LdsMode = enum { default, optIn };

/// Physical compute units represented by one HIP multiprocessor
/// (2 in RDNA WGP mode, 1 otherwise).
pub fn computeUnitsPerMultiprocessor(self: Capabilities) u32 {
    // HIP reports the full 128 KiB LDS domain in RDNA WGP mode and 64 KiB
    // in CU mode. A kernel's wave width does not change the scheduling unit.
    // https://github.com/ROCm/rocm-systems/commit/b9ec5a21d702ebdbb681304a0b054acf7f1ab711
    return if (self.limits.ldsPerMultiprocessor == self.arch.ldsPerLdsDomain())
        self.arch.computeUnitsPerLdsDomain()
    else
        1;
}

/// Upper bound on resident workgroups per HIP multiprocessor from wave-slot,
/// barrier-slot, LDS, and optional VGPR/AGPR limits. Pass separate register
/// counts per lane before padding, even on targets with a unified file.
pub fn maxResidentWorkgroupsPerMultiprocessor(
    self: Capabilities,
    args: struct {
        threadsPerWorkgroup: u32,
        ldsBytes: u32,
        ldsMode: LdsMode,
        waveSize: ?u32 = null,
        vgprsPerThread: ?u32 = null,
        agprsPerThread: ?u32 = null,
    },
) u32 {
    if (args.threadsPerWorkgroup == 0 or args.threadsPerWorkgroup > self.limits.maxThreadsPerWorkgroup) return 0;
    const perWorkgroupLimit = switch (args.ldsMode) {
        .default => self.limits.ldsPerWorkgroup,
        .optIn => self.limits.ldsPerWorkgroupOptin,
    };
    if (args.ldsBytes > perWorkgroupLimit) return 0;

    const waveSize = args.waveSize orelse self.arch.waveSize();
    if (!self.arch.supportsWaveSize(waveSize)) return 0;
    const wavesPerWorkgroup = (@as(u64, args.threadsPerWorkgroup) + waveSize - 1) / waveSize;
    const cusPerMp = self.computeUnitsPerMultiprocessor();
    const maxWavesPerMp = @min(
        self.limits.maxWavesPerMultiprocessor,
        self.arch.maxWavesPerSimd() * self.arch.simdsPerCu() * cusPerMp,
    );
    var workgroups: u32 = @intCast(maxWavesPerMp / wavesPerWorkgroup);

    if (wavesPerWorkgroup >= 2) {
        workgroups = @min(workgroups, 16 * cusPerMp);
    }

    if (args.ldsBytes > 0) {
        const allocatedBytes = self.arch.alignLdsBytes(args.ldsBytes) orelse return 0;
        workgroups = @min(workgroups, self.limits.ldsPerMultiprocessor / allocatedBytes);
    }

    if (args.vgprsPerThread != null or args.agprsPerThread != null) {
        var vgprs = args.vgprsPerThread orelse 0;
        const agprs = args.agprsPerThread orelse 0;
        if (@max(vgprs, agprs) > self.arch.maxVgprsPerThread()) return 0;
        const gran = self.arch.vgprAllocationPerThreadForWaveSize(waveSize) orelse return 0;
        var wavesPerSimd = self.arch.maxWavesPerSimd();
        if (agprs > 0) switch (self.arch.accumulatorRegisterFile()) {
            .none => return 0,
            .separateBytesPerSimd => |agprBytes| {
                const agprFilePerSimd = agprBytes / (waveSize * 4);
                const allocated = std.mem.alignForwardAnyAlign(u32, agprs, gran);
                wavesPerSimd = @min(wavesPerSimd, agprFilePerSimd / allocated);
            },
            .unifiedWithVgpr => {
                // LLVM's getTotalNumVGPRs pads the VGPR count to four before
                // adding AGPRs. Only the combined allocation rounds to eight.
                vgprs = std.mem.alignForward(u32, vgprs, 4) + agprs;
            },
        };
        if (vgprs > 0) {
            const vgprFilePerSimd = self.arch.vgprFileBytesPerSimd() / (waveSize * 4);
            const allocated = std.mem.alignForwardAnyAlign(u32, vgprs, gran);
            wavesPerSimd = @min(wavesPerSimd, vgprFilePerSimd / allocated);
        }
        const maxRegWavesPerMp = wavesPerSimd * self.arch.simdsPerCu() * cusPerMp;
        workgroups = @min(workgroups, @as(u32, @intCast(maxRegWavesPerMp / wavesPerWorkgroup)));
    }
    return workgroups;
}

/// HIP-visible device capacities and execution limits before taking a kernel's
/// resource use into account.
pub const Limits = struct {
    /// HIP multiprocessors for sizing grids, in the runtime's CU or WGP scheduling units.
    /// HIP reflects ROC_GLOBAL_CU_MASK here. Individual queue masks and
    /// HSA_CU_MASK need not change the reported device count.
    multiprocessorCount: u32,
    /// Accelerator Compute Complexes (XCCs) in the visible partition (`>= 1`).
    /// Single-XCC/monolithic targets report 1; multi-XCC CDNA3/4 targets use
    /// this for chiplet-aware program-ID swizzling.
    xccCount: u32,
    /// L2 cache size in bytes (per XCC on CDNA3/4, excluding L3/Infinity Cache).
    /// Discovery uses a conservative estimate for the architecture when HIP reports zero.
    l2CacheBytes: u32,
    maxThreadsPerWorkgroup: u32,
    /// Per-axis workgroup size limits (x, y, z), in threads.
    maxWorkgroupDimensions: [3]u32,
    /// Per-axis grid size limits (x, y, z), in workgroups.
    maxGridDimensions: [3]u32,
    /// Resident wave slots in one HIP multiprocessor (CU or WGP).
    maxWavesPerMultiprocessor: u32,
    /// Combined static and dynamic LDS available to one workgroup without opt-in, in bytes.
    ldsPerWorkgroup: u32,
    /// Combined static and dynamic LDS available to one workgroup with opt-in, in bytes.
    ldsPerWorkgroupOptin: u32,
    /// LDS per HIP multiprocessor in the runtime's default mode, in bytes.
    ldsPerMultiprocessor: u32,
    /// The cooperative grid must still fit concurrently.
    cooperativeLaunch: bool,
};

pub const Generation = enum {
    cdna1,
    cdna2,
    cdna3,
    cdna4,
    cdna5,
    rdna1,
    rdna2,
    rdna3,
    rdna3_5,
    rdna4,
};

/// Native hardware FP8 encoding accepted by matrix instructions.
pub const Fp8Encoding = enum { fnuz, ocp };

/// Architecture of the MFMA accumulator register file (AGPRs) per SIMD.
pub const AccumulatorRegisterFile = union(enum) {
    none,
    separateBytesPerSimd: u32,
    unifiedWithVgpr,
};

/// Native hardware features. tensor* flags list the operand types matrix
/// instructions accept.
pub const Feature = enum {
    /// Matrix fused multiply-add instructions (CDNA1–4).
    mfma,
    /// Wave matrix multiply-accumulate instructions (RDNA3 and later, CDNA5).
    wmma,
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
};

/// Targets of one generation can differ in features and geometry.
/// https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
/// https://github.com/ROCm/TheRock/blob/main/RELEASES.md#gfx-target-lookup-table
/// https://llvm.org/docs/AMDGPUUsage.html#processors
pub const Arch = enum {
    /// CDNA1: MI100.
    gfx908,
    /// CDNA2: MI200 series.
    gfx90a,
    /// CDNA3: MI300 series.
    gfx942,
    /// CDNA4: MI350 series.
    gfx950,
    /// RDNA1 (Navi 10): RX 5700 series.
    gfx1010,
    /// RDNA1 (Navi 12): Radeon Pro 5600M.
    gfx1011,
    /// RDNA1 (Navi 14): RX 5500 series.
    gfx1012,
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
    /// CDNA5: MI450 series.
    gfx1250,

    pub fn generation(self: Arch) Generation {
        return switch (self) {
            .gfx908 => .cdna1,
            .gfx90a => .cdna2,
            .gfx942 => .cdna3,
            .gfx950 => .cdna4,
            .gfx1250 => .cdna5,
            .gfx1010, .gfx1011, .gfx1012 => .rdna1,
            .gfx1030, .gfx1031, .gfx1032, .gfx1033, .gfx1034, .gfx1035, .gfx1036 => .rdna2,
            .gfx1100, .gfx1101, .gfx1102, .gfx1103 => .rdna3,
            .gfx1150, .gfx1151, .gfx1152, .gfx1153 => .rdna3_5,
            .gfx1200, .gfx1201 => .rdna4,
        };
    }

    /// From LLVM's AMDGPU target definitions, which are more precise than HIP's
    /// datatype support tables: those include emulated types.
    /// https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/GCNFeatures.td
    /// https://rocm.docs.amd.com/en/latest/reference/precision-support.html
    /// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/cross-arch/direct-to-lds-builtins.html
    pub fn supports(self: Arch, feature: Feature) bool {
        const gen = self.generation();
        return switch (feature) {
            .mfma => switch (gen) {
                .cdna1, .cdna2, .cdna3, .cdna4 => true,
                .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .wmma => switch (gen) {
                .cdna5, .rdna3, .rdna3_5, .rdna4 => true,
                .cdna1, .cdna2, .cdna3, .cdna4, .rdna1, .rdna2 => false,
            },
            .tensorFp16, .tensorBf16, .tensorInt8 => switch (gen) {
                .cdna1, .cdna2, .cdna3, .cdna4, .cdna5, .rdna3, .rdna3_5, .rdna4 => true,
                .rdna1, .rdna2 => false,
            },
            .tensorInt4 => switch (gen) {
                .rdna3, .rdna3_5, .rdna4 => true,
                // LLVM VOP3PInstructions.td defines no iu4 WMMA encodings for gfx1250 (CDNA5).
                .cdna1, .cdna2, .cdna3, .cdna4, .cdna5, .rdna1, .rdna2 => false,
            },
            .tensorFp32 => switch (gen) {
                .cdna1, .cdna2, .cdna3, .cdna4, .cdna5 => true,
                .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .packedFp32 => switch (gen) {
                .cdna2, .cdna3, .cdna4, .cdna5 => true,
                .cdna1, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .tensorFp64 => switch (gen) {
                // LLVM gates FP64 WMMA on HasGFX1251GEMMInsts, absent on gfx1250.
                .cdna2, .cdna3, .cdna4 => true,
                .cdna1, .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .tensorXf32 => switch (gen) {
                .cdna3 => true,
                .cdna1, .cdna2, .cdna4, .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .tensorFp6, .tensorFp4, .blockScaledMma => switch (gen) {
                .cdna4, .cdna5 => true,
                .cdna1, .cdna2, .cdna3, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .sparseWmma => switch (gen) {
                .cdna5, .rdna4 => true,
                .cdna1, .cdna2, .cdna3, .cdna4, .rdna1, .rdna2, .rdna3, .rdna3_5 => false,
            },
            .bufferLoadToLds => switch (gen) {
                .cdna1, .cdna2, .cdna3, .cdna4, .rdna1, .rdna2 => true,
                .cdna5, .rdna3, .rdna3_5, .rdna4 => false,
            },
            .globalLoadToLds => switch (gen) {
                .cdna3, .cdna4, .cdna5 => true,
                .cdna1, .cdna2, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
            },
        };
    }

    /// Native FP8 operand encoding for matrix instructions, or null when unsupported.
    pub fn fp8Encoding(self: Arch) ?Fp8Encoding {
        return switch (self.generation()) {
            .cdna3 => .fnuz,
            .cdna4, .cdna5, .rdna4 => .ocp,
            .cdna1, .cdna2, .rdna1, .rdna2, .rdna3, .rdna3_5 => null,
        };
    }

    /// Maximum direct-to-LDS transfer width per lane in bytes, or 0 when unsupported.
    /// CDNA1–3 and RDNA1–2 support up to 4-byte buffer/global loads to LDS;
    /// CDNA4 and CDNA5 support up to 16-byte direct-to-LDS loads; RDNA3–4 omit them.
    pub fn directToLdsMaxBytes(self: Arch) u32 {
        return switch (self.generation()) {
            .cdna1, .cdna2, .cdna3, .rdna1, .rdna2 => 4,
            .cdna4, .cdna5 => 16,
            .rdna3, .rdna3_5, .rdna4 => 0,
        };
    }

    // The following geometry describes the compiler target and native wave
    // mode. CU refers to one physical CU, independent of HIP's grid units.
    // https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor
    // https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/GCNFeatures.td
    // https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
    // https://rocm.blogs.amd.com/software-tools-optimization/mi450-lds-optimization/README.html
    /// The native width. A kernel can select a different supported width.
    pub fn waveSize(self: Arch) u32 {
        return switch (self.generation()) {
            .cdna1, .cdna2, .cdna3, .cdna4 => 64,
            .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => 32,
        };
    }

    /// RDNA1–4 support both Wave32 and Wave64 kernels; CDNA1–4 are Wave64-only
    /// and CDNA5 (gfx1250) is Wave32-only.
    pub fn supportsWaveSize(self: Arch, size: u32) bool {
        if (self.isRdna()) return size == 32 or size == 64;
        return size == self.waveSize();
    }

    pub fn simdsPerCu(self: Arch) u32 {
        return if (self.isRdna()) 2 else 4;
    }

    pub fn maxWavesPerSimd(self: Arch) u32 {
        return switch (self.generation()) {
            .cdna1 => 10,
            .cdna2, .cdna3, .cdna4 => 8,
            .rdna1 => 20,
            .cdna5, .rdna2, .rdna3, .rdna3_5, .rdna4 => 16,
        };
    }

    /// The number of CUs that share a physical LDS array.
    pub fn computeUnitsPerLdsDomain(self: Arch) u32 {
        return if (self.isRdna()) 2 else 1;
    }

    /// Physical LDS per CU on CDNA, per WGP on RDNA. Use the resolved
    /// per-workgroup limit when deciding whether a workgroup fits.
    pub fn ldsPerLdsDomain(self: Arch) u32 {
        return switch (self.generation()) {
            .cdna1, .cdna2, .cdna3 => 64 * KiB,
            .cdna4 => 160 * KiB,
            .cdna5 => 320 * KiB,
            .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => 128 * KiB,
        };
    }

    /// LDS allocation granularity per workgroup. This can differ from the
    /// kernel descriptor's unit and need not be a power of two (gfx950).
    pub fn ldsAllocationBytes(self: Arch) u32 {
        return switch (self.generation()) {
            .cdna1, .cdna2, .cdna3, .rdna1 => 512,
            .cdna4 => 1280,
            .cdna5 => 2048,
            .rdna2, .rdna3, .rdna3_5, .rdna4 => 1024,
        };
    }

    /// Round an LDS allocation size up to the target's allocation granularity,
    /// returning null if the aligned size overflows u32.
    pub fn alignLdsBytes(self: Arch, bytes: u32) ?u32 {
        if (bytes == 0) return 0;
        const grain = self.ldsAllocationBytes();
        const units = (bytes - 1) / grain + 1;
        return std.math.mul(u32, units, grain) catch null;
    }

    /// LDS banks seen by one wave. CDNA4–5 widen the LDS array to 64 banks;
    /// CDNA1–3 and RDNA1–4 present 32 banks per wave (on RDNA, the WGP's 64 physical
    /// banks are split into two 32-bank sets, one per CU/SIMD affiliation).
    /// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/docs-1.0.0/patterns/examples/reduction.html
    pub fn ldsBanks(self: Arch) u32 {
        return switch (self.generation()) {
            .cdna4, .cdna5 => 64,
            .cdna1, .cdna2, .cdna3, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => 32,
        };
    }

    pub fn ldsBankBytes(_: Arch) u32 {
        return 4;
    }

    /// CDNA2–4 allocate AGPRs from this file as well.
    pub fn vgprFileBytesPerSimd(self: Arch) u32 {
        if (self == .gfx908) return 64 * KiB;
        return if (self.hasLargeVgprFile()) 192 * KiB else 128 * KiB;
    }

    /// MFMA accumulator register file (AGPR) organization per SIMD.
    /// CDNA1 has a dedicated 64 KiB AGPR file; CDNA2–4 share the VGPR file;
    /// CDNA5 and RDNA have no AGPR file.
    pub fn accumulatorRegisterFile(self: Arch) AccumulatorRegisterFile {
        return switch (self.generation()) {
            .cdna1 => .{ .separateBytesPerSimd = 64 * KiB },
            .cdna2, .cdna3, .cdna4 => .unifiedWithVgpr,
            .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => .none,
        };
    }

    /// VGPR allocation granularity, in registers per lane at native wave size.
    pub fn vgprAllocationPerThread(self: Arch) u32 {
        return if (self.hasLargeVgprFile()) 24 else switch (self.generation()) {
            .cdna1 => 4,
            .cdna2, .cdna3, .cdna4, .rdna1 => 8,
            .cdna5, .rdna2, .rdna3, .rdna3_5, .rdna4 => 16,
        };
    }

    /// VGPR allocation granularity in registers per lane for a chosen wave width,
    /// or null when `size` is unsupported on this architecture.
    /// On dual-wave RDNA, compiling a kernel in Wave64 halves per-lane granularity
    /// (24 -> 12 on large-VGPR SKUs, 16 -> 8 on RDNA2–4, 8 -> 4 on RDNA1) because
    /// the physical allocation block in the SIMD file stays the same byte size.
    pub fn vgprAllocationPerThreadForWaveSize(self: Arch, size: u32) ?u32 {
        if (!self.supportsWaveSize(size)) return null;
        const native = self.vgprAllocationPerThread();
        if (self.isRdna() and size == 64) return native / 2;
        return native;
    }

    /// Maximum addressable VGPRs per lane. CDNA5 (gfx1250) widens VGPR MSBs to
    /// address all 1024 Wave32 registers per SIMD; older targets cap at 256.
    pub fn maxVgprsPerThread(self: Arch) u32 {
        return if (self.generation() == .cdna5) 1024 else 256;
    }

    /// L1 on CDNA1–4, L0 on CDNA5 and RDNA.
    pub fn vectorCacheBytesPerCu(self: Arch) u32 {
        return switch (self.generation()) {
            .cdna1, .cdna2, .rdna1, .rdna2 => 16 * KiB,
            .cdna3, .cdna4, .rdna3, .rdna3_5, .rdna4 => 32 * KiB,
            .cdna5 => 64 * KiB,
        };
    }

    pub fn isRdna(self: Arch) bool {
        return switch (self.generation()) {
            .cdna1, .cdna2, .cdna3, .cdna4, .cdna5 => false,
            .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => true,
        };
    }

    fn hasLargeVgprFile(self: Arch) bool {
        return switch (self) {
            .gfx1100, .gfx1101, .gfx1151, .gfx1200, .gfx1201 => true,
            .gfx908, .gfx90a, .gfx942, .gfx950, .gfx1010, .gfx1011, .gfx1012, .gfx1030, .gfx1031, .gfx1032, .gfx1033, .gfx1034, .gfx1035, .gfx1036, .gfx1102, .gfx1103, .gfx1150, .gfx1152, .gfx1153, .gfx1250 => false,
        };
    }
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

test "ROCm launch dimensions enforce per-axis, total thread and overflow bounds" {
    var caps: Capabilities = .{
        .arch = .gfx942,
        .targetFeatures = .any,
        .limits = std.mem.zeroes(Limits),
    };
    caps.limits.maxGridDimensions = .{ 2147483647, 65535, 65535 };
    caps.limits.maxWorkgroupDimensions = .{ 1024, 1024, 1024 };
    caps.limits.maxThreadsPerWorkgroup = 1024;
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ 16777215, 65535, 1 }, .workgroup = .{ 256, 4, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 16777216, 1, 1 }, .workgroup = .{ 256, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 65536, 1 }, .workgroup = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 256, 2, 3 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 0, 1, 1 }, .workgroup = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ -1, 1, 1 } }));

    // Multiplying three large workgroup axes must not overflow i64.
    caps.limits.maxWorkgroupDimensions = .{ std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32) };
    caps.limits.maxThreadsPerWorkgroup = std.math.maxInt(u32);
    try std.testing.expect(!caps.supportsLaunchDimensions(.{
        .grid = .{ 1, 1, 1 },
        .workgroup = .{ std.math.maxInt(i32), std.math.maxInt(i32), std.math.maxInt(i32) },
    }));
}

test "ROCm arch geometry, FP8 encodings, AGPRs and direct-to-LDS bounds" {
    try std.testing.expectEqual(Generation.cdna4, Arch.gfx950.generation());
    try std.testing.expect(Arch.gfx950.supports(.tensorFp64));
    try std.testing.expect(!Arch.gfx1250.supports(.tensorFp64));
    try std.testing.expect(!Arch.gfx1250.supports(.tensorInt4));

    try std.testing.expectEqual(@as(?Fp8Encoding, null), Arch.gfx90a.fp8Encoding());
    try std.testing.expectEqual(@as(?Fp8Encoding, .fnuz), Arch.gfx942.fp8Encoding());
    try std.testing.expectEqual(@as(?Fp8Encoding, .ocp), Arch.gfx950.fp8Encoding());
    try std.testing.expectEqual(@as(?Fp8Encoding, .ocp), Arch.gfx1200.fp8Encoding());
    try std.testing.expectEqual(@as(?Fp8Encoding, .ocp), Arch.gfx1250.fp8Encoding());
    try std.testing.expectEqual(@as(?Fp8Encoding, null), Arch.gfx1100.fp8Encoding());

    try std.testing.expectEqual(AccumulatorRegisterFile{ .separateBytesPerSimd = 64 * KiB }, Arch.gfx908.accumulatorRegisterFile());
    try std.testing.expectEqual(AccumulatorRegisterFile.unifiedWithVgpr, Arch.gfx90a.accumulatorRegisterFile());
    try std.testing.expectEqual(AccumulatorRegisterFile.unifiedWithVgpr, Arch.gfx942.accumulatorRegisterFile());
    try std.testing.expectEqual(AccumulatorRegisterFile.unifiedWithVgpr, Arch.gfx950.accumulatorRegisterFile());
    try std.testing.expectEqual(AccumulatorRegisterFile.none, Arch.gfx1250.accumulatorRegisterFile());
    try std.testing.expectEqual(AccumulatorRegisterFile.none, Arch.gfx1100.accumulatorRegisterFile());

    try std.testing.expectEqual(@as(u32, 4), Arch.gfx942.directToLdsMaxBytes());
    try std.testing.expectEqual(@as(u32, 4), Arch.gfx1030.directToLdsMaxBytes());
    try std.testing.expectEqual(@as(u32, 16), Arch.gfx950.directToLdsMaxBytes());
    try std.testing.expectEqual(@as(u32, 16), Arch.gfx1250.directToLdsMaxBytes());
    try std.testing.expectEqual(@as(u32, 0), Arch.gfx1100.directToLdsMaxBytes());
    try std.testing.expectEqual(@as(u32, 0), Arch.gfx1201.directToLdsMaxBytes());

    try std.testing.expectEqual(@as(u32, 32), Arch.gfx942.ldsBanks());
    try std.testing.expectEqual(@as(u32, 32), Arch.gfx1100.ldsBanks());
    try std.testing.expectEqual(@as(u32, 32), Arch.gfx1201.ldsBanks());
    try std.testing.expectEqual(@as(u32, 64), Arch.gfx950.ldsBanks());
    try std.testing.expectEqual(@as(u32, 64), Arch.gfx1250.ldsBanks());
    try std.testing.expectEqual(@as(u32, 4), Arch.gfx942.ldsBankBytes());

    try std.testing.expectEqual(@as(?u32, 8), Arch.gfx942.vgprAllocationPerThreadForWaveSize(64));
    try std.testing.expectEqual(@as(?u32, null), Arch.gfx942.vgprAllocationPerThreadForWaveSize(32));
    try std.testing.expectEqual(@as(?u32, 16), Arch.gfx1250.vgprAllocationPerThreadForWaveSize(32));
    try std.testing.expectEqual(@as(?u32, null), Arch.gfx1250.vgprAllocationPerThreadForWaveSize(64));
    try std.testing.expectEqual(@as(?u32, 24), Arch.gfx1100.vgprAllocationPerThreadForWaveSize(32));
    try std.testing.expectEqual(@as(?u32, 12), Arch.gfx1100.vgprAllocationPerThreadForWaveSize(64));
}

test "ROCm alignLdsBytes handles non-power-of-two granularity and overflow" {
    try std.testing.expectEqual(@as(?u32, 0), Arch.gfx950.alignLdsBytes(0));
    try std.testing.expectEqual(@as(?u32, 1280), Arch.gfx950.alignLdsBytes(1));
    try std.testing.expectEqual(@as(?u32, 1280), Arch.gfx950.alignLdsBytes(1280));
    try std.testing.expectEqual(@as(?u32, 2560), Arch.gfx950.alignLdsBytes(1281));
    try std.testing.expectEqual(@as(?u32, 160 * KiB), Arch.gfx950.alignLdsBytes(160 * KiB));
    const max_aligned = (std.math.maxInt(u32) / 1280) * 1280;
    try std.testing.expectEqual(@as(?u32, max_aligned), Arch.gfx950.alignLdsBytes(max_aligned));
    try std.testing.expectEqual(@as(?u32, null), Arch.gfx950.alignLdsBytes(max_aligned + 1));
    try std.testing.expectEqual(@as(?u32, null), Arch.gfx950.alignLdsBytes(std.math.maxInt(u32)));

    try std.testing.expectEqual(@as(?u32, 512), Arch.gfx942.alignLdsBytes(1));
    try std.testing.expectEqual(@as(?u32, 1024), Arch.gfx1100.alignLdsBytes(513));
    try std.testing.expectEqual(@as(?u32, 2048), Arch.gfx1250.alignLdsBytes(1025));
}

test "ROCm resident workgroup bounds respect waves, alignment and LDS modes" {
    const zeroed: Capabilities = .{
        .arch = .gfx942,
        .targetFeatures = .any,
        .limits = std.mem.zeroes(Limits),
    };
    try std.testing.expectEqual(@as(u32, 0), zeroed.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 0,
        .ldsMode = .default,
    }));

    var mi300x = zeroed;
    mi300x.limits.maxThreadsPerWorkgroup = 1024;
    mi300x.limits.maxWavesPerMultiprocessor = 32;
    mi300x.limits.ldsPerWorkgroup = 64 * KiB;
    mi300x.limits.ldsPerWorkgroupOptin = 64 * KiB;
    mi300x.limits.ldsPerMultiprocessor = 64 * KiB;

    // 256 threads = 4 waves on CDNA3 -> 32/4 = 8 workgroups with 0 LDS.
    try std.testing.expectEqual(@as(u32, 8), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 0,
        .ldsMode = .default,
    }));
    // Non-multiple-of-64 threads round up to whole waves: 65 threads = 2 waves -> 32/2 = 16.
    try std.testing.expectEqual(@as(u32, 16), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 65,
        .ldsBytes = 0,
        .ldsMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 0,
        .ldsBytes = 0,
        .ldsMode = .default,
    }));
    // 16 KiB + 1 byte rounds up to 16.5 KiB (512 B grain) -> 64 KiB / 16.5 KiB = 3 workgroups.
    try std.testing.expectEqual(@as(u32, 4), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 16 * KiB,
        .ldsMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 3), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 16 * KiB + 1,
        .ldsMode = .default,
    }));

    // CDNA4 (gfx950): 64 KiB default, 160 KiB opt-in, 1280 B allocation grain.
    var mi350 = mi300x;
    mi350.arch = .gfx950;
    mi350.limits.ldsPerWorkgroup = 64 * KiB;
    mi350.limits.ldsPerWorkgroupOptin = 160 * KiB;
    mi350.limits.ldsPerMultiprocessor = 160 * KiB;
    try std.testing.expectEqual(@as(u32, 0), mi350.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 96 * KiB,
        .ldsMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 1), mi350.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 96 * KiB,
        .ldsMode = .optIn,
    }));
    // 81920 B = 64 * 1280 fits 2 workgroups in 160 KiB; 81921 B aligns to 83200 B -> 1 workgroup.
    try std.testing.expectEqual(@as(u32, 2), mi350.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 80 * KiB,
        .ldsMode = .optIn,
    }));
    try std.testing.expectEqual(@as(u32, 1), mi350.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 80 * KiB + 1,
        .ldsMode = .optIn,
    }));

    // Multi-wave barrier slot cap: CDNA1 has 40 waves/CU, so 2-wave workgroups
    // would be 20 by waves alone but cap at 16 barrier slots per CU.
    var mi100 = mi300x;
    mi100.arch = .gfx908;
    mi100.limits.maxWavesPerMultiprocessor = 40;
    try std.testing.expectEqual(@as(u32, 16), mi100.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 128,
        .ldsBytes = 0,
        .ldsMode = .default,
    }));
    // CDNA1 separate AGPR file: 128 VGPRs + 128 AGPRs -> 2 waves/SIMD * 4 = 8 waves -> 2 WGs of 4 waves.
    try std.testing.expectEqual(@as(u32, 2), mi100.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 0,
        .ldsMode = .default,
        .vgprsPerThread = 128,
        .agprsPerThread = 128,
    }));
    // CDNA3 unified VGPR+AGPR file (512 total/SIMD): 128 VGPRs + 128 AGPRs = 256 -> 2 waves/SIMD -> 2 WGs.
    try std.testing.expectEqual(@as(u32, 2), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 256,
        .ldsBytes = 0,
        .ldsMode = .default,
        .vgprsPerThread = 128,
        .agprsPerThread = 128,
    }));
    // At 1024 threads, four waves must fit per SIMD (128 registers per lane).
    const cases = [_]struct { vgprs: ?u32, agprs: u32, workgroups: u32 }{
        .{ .vgprs = 92, .agprs = 36, .workgroups = 1 }, // 92 + 36 = 128
        .{ .vgprs = 89, .agprs = 39, .workgroups = 0 }, // 92 + 39 rounds to 136
        .{ .vgprs = null, .agprs = 128, .workgroups = 1 }, // No VGPRs to pad.
    };
    for (cases) |case| {
        try std.testing.expectEqual(case.workgroups, mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
            .threadsPerWorkgroup = 1024,
            .ldsBytes = 0,
            .ldsMode = .default,
            .vgprsPerThread = case.vgprs,
            .agprsPerThread = case.agprs,
        }));
    }

    // CDNA5 Wave32 (1024 addressable VGPRs, 64 waves/CU): 2-wave workgroups cap at 16 barriers;
    // 512 VGPRs/thread still fits 2 waves/SIMD = 8 waves -> 4 WGs of 2 waves.
    var mi450 = mi300x;
    mi450.arch = .gfx1250;
    mi450.limits.maxWavesPerMultiprocessor = 64;
    try std.testing.expectEqual(@as(u32, 16), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 64,
        .ldsBytes = 0,
        .ldsMode = .default,
    }));
    try std.testing.expectEqual(@as(u32, 4), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 64,
        .ldsBytes = 0,
        .ldsMode = .default,
        .vgprsPerThread = 512,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 64,
        .ldsBytes = 0,
        .ldsMode = .default,
        .agprsPerThread = 16,
    }));

    // Large-VGPR RDNA3 (gfx1100, 192 KiB/SIMD, 32 waves/CU) uses non-power-of-two VGPR
    // granularities: 24 in Wave32 (100 -> 120 -> 12 waves/SIMD -> 6 WGs of 4 waves)
    // and 12 in Wave64 (100 -> 108 -> 7 waves/SIMD -> 7 WGs of 2 waves).
    var navi31 = mi300x;
    navi31.arch = .gfx1100;
    navi31.limits.maxWavesPerMultiprocessor = 32;
    try std.testing.expectEqual(@as(u32, 6), navi31.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 128,
        .ldsBytes = 0,
        .ldsMode = .default,
        .waveSize = 32,
        .vgprsPerThread = 100,
    }));
    try std.testing.expectEqual(@as(u32, 7), navi31.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 128,
        .ldsBytes = 0,
        .ldsMode = .default,
        .waveSize = 64,
        .vgprsPerThread = 100,
    }));
    // Wave64 on a 32-wave CU still has 32 wave slots (16 WGs of 2 waves at 48 VGPRs/lane).
    try std.testing.expectEqual(@as(u32, 16), navi31.maxResidentWorkgroupsPerMultiprocessor(.{
        .threadsPerWorkgroup = 128,
        .ldsBytes = 0,
        .ldsMode = .default,
        .waveSize = 64,
        .vgprsPerThread = 48,
    }));
    // Synthetic wave limit exceeding physical wave slots (64 > 32 on 1 CU) still caps at 32 waves
    // consistently whether VGPRs are specified or omitted.
    var overWaves = navi31;
    overWaves.limits.maxWavesPerMultiprocessor = 64;
    for ([_]?u32{ null, 1 }) |vgprs| {
        try std.testing.expectEqual(@as(u32, 4), overWaves.maxResidentWorkgroupsPerMultiprocessor(.{
            .threadsPerWorkgroup = 256,
            .ldsBytes = 0,
            .ldsMode = .default,
            .waveSize = 32,
            .vgprsPerThread = vgprs,
        }));
    }
}

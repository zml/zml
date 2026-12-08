//! Hardware capabilities and launch limits for ROCm kernels running under
//! ZML's XLA plugin (`libzml_rocm.so`, Triton and Fly custom calls).
//!
//! Plugin semantics shaping this API:
//! - No LDS opt-in mode or separate static ceiling (`max_lds_per_workgroup`
//!   covers static + dynamic LDS; `lds_per_multiprocessor` is separate for
//!   RDNA 2-CU WGP mode).
//! - Native wave width only (`waveSize()`): XLA always compiles and launches
//!   at 64 on CDNA1-4 and 32 on RDNA and CDNA5.
//! - Omitted because XLA does not expose or require them: AMDHSA `:sramecc`/
//!   `:xnack` target features (stamped by XLA at link time) and cooperative launch.
//! - `Arch` covers all bundled `.kpack` targets; XLA currently initializes
//!   CDNA1-5, `gfx1030`, RDNA3/3.5, and RDNA4.

const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

arch: Arch,
/// Device-wide HIP multiprocessors across all XCCs, in the runtime's CU or
/// WGP scheduling units (multiply by `computeUnitsPerMultiprocessor()` for
/// physical CUs). Reflects `ROC_GLOBAL_CU_MASK`; queue masks / `HSA_CU_MASK`
/// need not change the reported count.
multiprocessor_count: u32,
/// Accelerator Compute Complexes (XCCs) in the visible partition (`>= 1`).
/// Single-XCC targets report 1; on multi-XCC CDNA3/4, hardware does not
/// guarantee cross-XCC locality on its own — kernels must swizzle program IDs.
xcc_count: u32,
/// Local L2 cache size in bytes: per XCC on multi-XCC CDNA3/4, per coherent
/// L2 domain on CDNA5, and device-wide on single-XCC/monolithic GPUs
/// (excludes L3/Infinity Cache). Discovery uses a conservative per-arch
/// estimate when HIP reports zero.
local_l2_cache_bytes: u32,
max_threads_per_workgroup: u32,
/// Per-axis workgroup size limits (x, y, z), in threads.
/// Triton and Fly custom calls currently launch 1D workgroups (`num_warps * waveSize`).
max_workgroup_dimensions: [3]u32,
/// Per-axis grid size limits (x, y, z), in workgroups.
max_grid_dimensions: [3]u32,
/// Resident wave slots in one HIP multiprocessor (CU or WGP).
max_waves_per_multiprocessor: u32,
/// Maximum combined (static + dynamic) LDS available to one workgroup, in bytes.
/// Bundled ROCm exposes the full per-CU LDS without an opt-in step and with
/// no separate static ceiling (`sharedMemPerBlock == sharedMemPerBlockOptin`).
max_lds_per_workgroup: u32,
/// LDS per HIP multiprocessor (CU on CDNA / RDNA CU mode, 2-CU WGP on RDNA
/// WGP mode), in bytes. Use `maxLdsPerWorkgroupForResidency` to size
/// per-workgroup LDS for a target workgroup residency.
lds_per_multiprocessor: u32,

pub const lds_bank_bytes: u32 = 4;

/// HIP also requires grid[i] * workgroup[i] < 2^32 on every axis. These are
/// device limits only. Registers and LDS can further constrain a kernel.
/// Accepts `[3]i32` to match kernel `CallOpts` and reject non-positive extents
/// cleanly (Triton and Fly custom calls currently launch 1D workgroups).
/// https://github.com/ROCm/HIP/blob/develop/include/hip/hip_runtime_api.h#L6653-L6655
pub fn supportsLaunchDimensions(self: Capabilities, dims: struct { grid: [3]i32, workgroup: [3]i32 }) bool {
    var threads: i64 = 1;
    for (dims.grid, dims.workgroup, 0..) |grid, workgroup, i| {
        if (grid <= 0 or grid > self.max_grid_dimensions[i] or
            workgroup <= 0 or workgroup > self.max_workgroup_dimensions[i] or
            @as(i64, grid) * workgroup > std.math.maxInt(u32)) return false;
        threads = std.math.mul(i64, threads, workgroup) catch return false;
        if (threads > self.max_threads_per_workgroup) return false;
    }
    return true;
}

/// From LLVM's AMDGPU target definitions, which are more precise than HIP's
/// datatype support tables: those include emulated types.
/// https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/GCNFeatures.td
/// https://rocm.docs.amd.com/en/latest/reference/precision-support.html
/// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/develop/compiler-builtins/cross-arch/direct-to-lds-builtins.html
pub fn supports(self: Capabilities, feature: Feature) bool {
    const gen = self.arch.generation();
    return switch (feature) {
        .mfma => switch (gen) {
            .cdna1, .cdna2, .cdna3, .cdna4 => true,
            .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
        },
        .wmma => switch (gen) {
            .cdna5, .rdna3, .rdna3_5, .rdna4 => true,
            .cdna1, .cdna2, .cdna3, .cdna4, .rdna1, .rdna2 => false,
        },
        .tensor_fp16, .tensor_bf16, .tensor_int8 => switch (gen) {
            .cdna1, .cdna2, .cdna3, .cdna4, .cdna5, .rdna3, .rdna3_5, .rdna4 => true,
            .rdna1, .rdna2 => false,
        },
        .tensor_int4 => switch (gen) {
            .rdna3, .rdna3_5, .rdna4 => true,
            // LLVM VOP3PInstructions.td defines no iu4 WMMA encodings for gfx1250 (CDNA5).
            .cdna1, .cdna2, .cdna3, .cdna4, .cdna5, .rdna1, .rdna2 => false,
        },
        .tensor_fp32 => switch (gen) {
            .cdna1, .cdna2, .cdna3, .cdna4, .cdna5 => true,
            .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
        },
        .packed_fp32 => switch (gen) {
            .cdna2, .cdna3, .cdna4, .cdna5 => true,
            .cdna1, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
        },
        .tensor_fp64 => switch (gen) {
            // LLVM gates FP64 WMMA on HasGFX1251GEMMInsts, absent on gfx1250.
            .cdna2, .cdna3, .cdna4 => true,
            .cdna1, .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
        },
        .tensor_xf32 => switch (gen) {
            .cdna3 => true,
            .cdna1, .cdna2, .cdna4, .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
        },
        .tensor_fp6, .tensor_fp4, .block_scaled_mma => switch (gen) {
            .cdna4, .cdna5 => true,
            .cdna1, .cdna2, .cdna3, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
        },
        .sparse_wmma => switch (gen) {
            .cdna5, .rdna4 => true,
            .cdna1, .cdna2, .cdna3, .cdna4, .rdna1, .rdna2, .rdna3, .rdna3_5 => false,
        },
        .tdm, .bf16_transcendentals => switch (gen) {
            .cdna5 => true,
            .cdna1, .cdna2, .cdna3, .cdna4, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => false,
        },
        .packed_fp16_atomics => switch (gen) {
            .cdna1, .cdna2, .cdna3, .cdna4, .cdna5, .rdna4 => true,
            .rdna1, .rdna2, .rdna3, .rdna3_5 => false,
        },
        .packed_bf16_atomics => switch (gen) {
            .cdna3, .cdna4, .cdna5, .rdna4 => true,
            .cdna1, .cdna2, .rdna1, .rdna2, .rdna3, .rdna3_5 => false,
        },
    };
}

/// Native FP8 operand encoding for matrix instructions, or null when unsupported.
pub fn fp8Encoding(self: Capabilities) ?Fp8Encoding {
    return switch (self.arch.generation()) {
        .cdna3 => .fnuz,
        .cdna4, .cdna5, .rdna4 => .ocp,
        .cdna1, .cdna2, .rdna1, .rdna2, .rdna3, .rdna3_5 => null,
    };
}

/// Maximum direct-to-LDS transfer width per lane in bytes for the given
/// addressing form, or 0 when unsupported.
pub fn directToLdsMaxBytes(self: Capabilities, kind: DirectToLdsKind) u32 {
    return switch (kind) {
        .buffer => switch (self.arch.generation()) {
            .cdna1, .cdna2, .cdna3, .rdna1, .rdna2 => 4,
            .cdna4 => 16,
            .cdna5, .rdna3, .rdna3_5, .rdna4 => 0,
        },
        .global => switch (self.arch.generation()) {
            .cdna3 => 4,
            .cdna4, .cdna5 => 16,
            .cdna1, .cdna2, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => 0,
        },
    };
}

// The following geometry describes the compiler target and native wave
// mode. CU refers to one physical CU, independent of HIP's grid units.
// https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor
// https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AMDGPU/GCNFeatures.td
// https://rocm.docs.amd.com/en/latest/reference/gpu-specs.html
// https://rocm.blogs.amd.com/software-tools-optimization/mi450-lds-optimization/README.html
/// Native wave width (64 on CDNA1-4, 32 on RDNA and CDNA5). XLA's ROCm
/// Triton, Fly, and AMDGPU LLVM pipelines always compile and launch at this
/// width.
pub fn waveSize(self: Capabilities) u32 {
    return switch (self.arch.generation()) {
        .cdna1, .cdna2, .cdna3, .cdna4 => 64,
        .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => 32,
    };
}

/// SIMDs per physical CU (multiply by `computeUnitsPerMultiprocessor()` for a HIP MP).
pub fn simdsPerCu(self: Capabilities) u32 {
    return if (self.arch.isRdna()) 2 else 4;
}

/// Hardware wave-slot ceiling per SIMD (EU), matching Fly's `waves_per_eu`
/// (`amdgpu-waves-per-eu`, a hard compiler register-budget clamp) — not per CU/MP.
pub fn maxWavesPerSimd(self: Capabilities) u32 {
    return switch (self.arch.generation()) {
        .cdna1 => 10,
        .cdna2, .cdna3, .cdna4 => 8,
        .rdna1 => 20,
        .cdna5, .rdna2, .rdna3, .rdna3_5, .rdna4 => 16,
    };
}

/// LDS allocation granularity per workgroup. This can differ from the
/// kernel descriptor's unit and need not be a power of two (gfx950).
pub fn ldsAllocationBytes(self: Capabilities) u32 {
    return switch (self.arch.generation()) {
        .cdna1, .cdna2, .cdna3, .rdna1 => 512,
        .cdna4 => 1280,
        .cdna5 => 2048,
        .rdna2, .rdna3, .rdna3_5, .rdna4 => 1024,
    };
}

/// Round an LDS allocation size up to the target's allocation granularity,
/// returning null if the aligned size overflows u32.
pub fn alignLdsBytes(self: Capabilities, bytes: u32) ?u32 {
    if (bytes == 0) return 0;
    const grain = self.ldsAllocationBytes();
    const units = (bytes - 1) / grain + 1;
    return std.math.mul(u32, units, grain) catch null;
}

/// LDS banks seen by one wave. CDNA4–5 widen the LDS array to 64 banks;
/// CDNA1–3 and RDNA1–4 present 32 banks per wave (on RDNA, the WGP's 64 physical
/// banks are split into two 32-bank sets, one per CU/SIMD affiliation).
/// https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/docs-1.0.0/patterns/examples/reduction.html
pub fn ldsBanks(self: Capabilities) u32 {
    return switch (self.arch.generation()) {
        .cdna4, .cdna5 => 64,
        .cdna1, .cdna2, .cdna3, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => 32,
    };
}

/// CDNA2–4 allocate AGPRs from this file as well.
pub fn vgprFileBytesPerSimd(self: Capabilities) u32 {
    if (self.arch == .gfx908) return 64 * KiB;
    return if (self.hasLargeVgprFile()) 192 * KiB else 128 * KiB;
}

/// MFMA accumulator register file (AGPR) organization per SIMD.
/// CDNA1 has a dedicated 64 KiB AGPR file; CDNA2–4 share the VGPR file;
/// CDNA5 and RDNA have no AGPR file.
pub fn accumulatorRegisterFile(self: Capabilities) AccumulatorRegisterFile {
    return switch (self.arch.generation()) {
        .cdna1 => .{ .separate_bytes_per_simd = 64 * KiB },
        .cdna2, .cdna3, .cdna4 => .unified_with_vgpr,
        .cdna5, .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => .none,
    };
}

/// VGPR allocation granularity, in registers per lane at native wave width.
pub fn vgprAllocationPerThread(self: Capabilities) u32 {
    return if (self.hasLargeVgprFile()) 24 else switch (self.arch.generation()) {
        .cdna1 => 4,
        .cdna2, .cdna3, .cdna4, .rdna1 => 8,
        .cdna5, .rdna2, .rdna3, .rdna3_5, .rdna4 => 16,
    };
}

/// Maximum addressable VGPRs per lane. CDNA5 (gfx1250) widens VGPR MSBs to
/// address all 1024 Wave32 registers per SIMD; older targets cap at 256.
pub fn maxVgprsPerThread(self: Capabilities) u32 {
    return if (self.arch.generation() == .cdna5) 1024 else 256;
}

/// Vector cache per physical CU (L1 on CDNA1–4, L0 on CDNA5 and RDNA).
pub fn vectorCacheBytesPerCu(self: Capabilities) u32 {
    return switch (self.arch.generation()) {
        .cdna1, .cdna2, .rdna1, .rdna2 => 16 * KiB,
        .cdna3, .cdna4, .rdna3, .rdna3_5, .rdna4 => 32 * KiB,
        .cdna5 => 64 * KiB,
    };
}

fn hasLargeVgprFile(self: Capabilities) bool {
    return switch (self.arch) {
        .gfx1100, .gfx1101, .gfx1151, .gfx1200, .gfx1201 => true,
        .gfx908, .gfx90a, .gfx942, .gfx950, .gfx1010, .gfx1011, .gfx1012, .gfx1030, .gfx1031, .gfx1032, .gfx1033, .gfx1034, .gfx1035, .gfx1036, .gfx1102, .gfx1103, .gfx1150, .gfx1152, .gfx1153, .gfx1250 => false,
    };
}

/// Physical compute units represented by one HIP multiprocessor (2 in RDNA WGP
/// mode, 1 otherwise). `multiprocessor_count` and
/// `maxResidentWorkgroupsPerMultiprocessor` are already in HIP MP units;
/// multiply by this only when converting to/from `*PerCu` physical CU geometry.
pub fn computeUnitsPerMultiprocessor(self: Capabilities) u32 {
    // HIP reports the full 128 KiB LDS domain in RDNA WGP mode (2 CUs) and
    // 64 KiB in CU mode (1 CU).
    // https://github.com/ROCm/rocm-systems/commit/b9ec5a21d702ebdbb681304a0b054acf7f1ab711
    return if (self.arch.isRdna() and self.lds_per_multiprocessor == 128 * KiB) 2 else 1;
}

/// Hardware wave-slot ceiling for one HIP multiprocessor (CU or WGP).
fn physicalMaxWavesPerMultiprocessor(self: Capabilities) u32 {
    return self.maxWavesPerSimd() * self.simdsPerCu() * self.computeUnitsPerMultiprocessor();
}

fn effectiveMaxWavesPerMultiprocessor(self: Capabilities) u32 {
    return @min(self.max_waves_per_multiprocessor, self.physicalMaxWavesPerMultiprocessor());
}

/// Largest per-workgroup LDS allocation (static + dynamic, in bytes) that still
/// allows `workgroups_per_mp` resident workgroups per HIP multiprocessor, accounting
/// for `ldsAllocationBytes()` (non-power-of-two 1280 B on CDNA4) and
/// `max_lds_per_workgroup` (64 KiB cap inside a 128 KiB WGP on RDNA).
/// Values above `16 * computeUnitsPerMultiprocessor()` are only reachable by
/// 1-wave workgroups because multi-wave workgroups are capped by barrier slots.
/// Returns 0 if `workgroups_per_mp` exceeds wave slots or cannot fit one LDS grain.
pub fn maxLdsPerWorkgroupForResidency(self: Capabilities, workgroups_per_mp: u32) u32 {
    if (workgroups_per_mp == 0 or workgroups_per_mp > self.effectiveMaxWavesPerMultiprocessor()) return 0;
    const grain = self.ldsAllocationBytes();
    const per_workgroup = (self.lds_per_multiprocessor / workgroups_per_mp / grain) * grain;
    return @min(self.max_lds_per_workgroup, per_workgroup);
}

/// Upper bound on resident workgroups per HIP multiprocessor from wave-slot,
/// barrier-slot, LDS, and optional VGPR/AGPR limits at the target's native wave
/// width (`waveSize()`). Pass separate register counts per lane before
/// padding, even on targets with a unified file.
///
/// SGPR limits, workgroup placement, and compiler spills are not modeled; do not
/// assume all `multiprocessor_count * result` workgroups can co-reside.
pub fn maxResidentWorkgroupsPerMultiprocessor(
    self: Capabilities,
    args: struct {
        threads_per_workgroup: u32,
        /// Total LDS per workgroup (static + dynamic), in bytes.
        lds_bytes: u32,
        vgprs_per_thread: ?u32 = null,
        agprs_per_thread: ?u32 = null,
    },
) u32 {
    if (args.threads_per_workgroup == 0 or args.threads_per_workgroup > self.max_threads_per_workgroup) return 0;
    if (args.lds_bytes > self.max_lds_per_workgroup) return 0;

    const wave_size = self.waveSize();
    const waves_per_workgroup = (@as(u64, args.threads_per_workgroup) + wave_size - 1) / wave_size;
    const cus_per_mp = self.computeUnitsPerMultiprocessor();
    var workgroups: u32 = @intCast(self.effectiveMaxWavesPerMultiprocessor() / waves_per_workgroup);

    if (waves_per_workgroup >= 2) {
        workgroups = @min(workgroups, 16 * cus_per_mp);
    }

    if (args.lds_bytes > 0) {
        const allocated_bytes = self.alignLdsBytes(args.lds_bytes) orelse return 0;
        workgroups = @min(workgroups, self.lds_per_multiprocessor / allocated_bytes);
    }

    if (args.vgprs_per_thread != null or args.agprs_per_thread != null) {
        var vgprs = args.vgprs_per_thread orelse 0;
        const agprs = args.agprs_per_thread orelse 0;
        if (@max(vgprs, agprs) > self.maxVgprsPerThread()) return 0;
        const gran = self.vgprAllocationPerThread();
        var waves_per_simd = self.maxWavesPerSimd();
        if (agprs > 0) switch (self.accumulatorRegisterFile()) {
            .none => return 0,
            .separate_bytes_per_simd => |agpr_bytes| {
                const agpr_file_per_simd = agpr_bytes / (wave_size * 4);
                const allocated = std.mem.alignForwardAnyAlign(u32, agprs, gran);
                waves_per_simd = @min(waves_per_simd, agpr_file_per_simd / allocated);
            },
            .unified_with_vgpr => {
                // LLVM's getTotalNumVGPRs pads the VGPR count to four before
                // adding AGPRs. Only the combined allocation rounds to eight.
                vgprs = std.mem.alignForward(u32, vgprs, 4) + agprs;
            },
        };
        if (vgprs > 0) {
            const vgpr_file_per_simd = self.vgprFileBytesPerSimd() / (wave_size * 4);
            const allocated = std.mem.alignForwardAnyAlign(u32, vgprs, gran);
            waves_per_simd = @min(waves_per_simd, vgpr_file_per_simd / allocated);
        }
        const max_reg_waves_per_mp = waves_per_simd * self.simdsPerCu() * cus_per_mp;
        workgroups = @min(workgroups, @as(u32, @intCast(max_reg_waves_per_mp / waves_per_workgroup)));
    }
    return workgroups;
}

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
/// `.fnuz` (`f8e4m3fnuz`/`f8e5m2fnuz`) and `.ocp` (`f8e4m3fn`/`f8e5m2`) have
/// distinct exponent biases and NaN encodings and are not bit-compatible.
pub const Fp8Encoding = enum { fnuz, ocp };

/// Addressing form for direct-to-LDS loads (bypassing VGPRs).
pub const DirectToLdsKind = enum { buffer, global };

/// Architecture of the MFMA accumulator register file (AGPRs) per SIMD.
pub const AccumulatorRegisterFile = union(enum) {
    none,
    separate_bytes_per_simd: u32,
    unified_with_vgpr,
};

/// Native hardware/ISA features (not Fly/Triton lowering legality). `tensor_*`
/// flags list the operand types matrix instructions accept; pair with `mfma`/`wmma`.
pub const Feature = enum {
    /// Matrix fused multiply-add instructions (CDNA1–4).
    mfma,
    /// Wave matrix multiply-accumulate instructions (RDNA3 and later, CDNA5).
    wmma,
    /// Packed FP32 VALU arithmetic.
    packed_fp32,
    tensor_fp16,
    tensor_bf16,
    tensor_fp32,
    tensor_fp64,
    tensor_int8,
    tensor_int4,
    /// CDNA3's reduced-precision XF32 MFMA, dropped in CDNA4.
    tensor_xf32,
    tensor_fp6,
    tensor_fp4,
    /// Matrix arithmetic with block-scaled operands.
    block_scaled_mma,
    /// Structured-sparse WMMA.
    sparse_wmma,
    /// Tensor Data Mover (CDNA5): hardware async tensor copies between global
    /// memory and LDS; enables Triton tensor descriptors under XLA.
    tdm,
    /// Native BF16 transcendental instructions (v_exp_bf16, v_sqrt_bf16,
    /// v_rsq_bf16, v_tanh_bf16, v_log_bf16; LLVM FeatureBF16TransInsts).
    bf16_transcendentals,
    /// Native global/buffer packed FP16 atomic add (no-return only on CDNA1).
    packed_fp16_atomics,
    /// Native global packed BF16 atomic add (buffer atomics on CDNA4, RDNA4, and CDNA5).
    packed_bf16_atomics,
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

    pub fn isRdna(self: Arch) bool {
        return switch (self.generation()) {
            .cdna1, .cdna2, .cdna3, .cdna4, .cdna5 => false,
            .rdna1, .rdna2, .rdna3, .rdna3_5, .rdna4 => true,
        };
    }
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

fn testCaps(arch: Arch) Capabilities {
    return .{
        .arch = arch,
        .multiprocessor_count = 0,
        .xcc_count = 0,
        .local_l2_cache_bytes = 0,
        .max_threads_per_workgroup = 0,
        .max_workgroup_dimensions = .{ 0, 0, 0 },
        .max_grid_dimensions = .{ 0, 0, 0 },
        .max_waves_per_multiprocessor = 0,
        .max_lds_per_workgroup = 0,
        .lds_per_multiprocessor = 0,
    };
}

test "ROCm launch dimensions enforce per-axis, total thread and overflow bounds" {
    var caps = testCaps(.gfx942);
    caps.max_grid_dimensions = .{ 2147483647, 65535, 65535 };
    caps.max_workgroup_dimensions = .{ 1024, 1024, 64 };
    caps.max_threads_per_workgroup = 1024;
    try std.testing.expect(caps.supportsLaunchDimensions(.{ .grid = .{ 16777215, 65535, 1 }, .workgroup = .{ 256, 4, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 16777216, 1, 1 }, .workgroup = .{ 256, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 65536, 1 }, .workgroup = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 1, 1, 65 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 256, 2, 3 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 0, 1, 1 }, .workgroup = .{ 1, 1, 1 } }));
    try std.testing.expect(!caps.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ -1, 1, 1 } }));

    // Multiplying three large workgroup axes must not overflow i64.
    caps.max_workgroup_dimensions = .{ std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32) };
    caps.max_threads_per_workgroup = std.math.maxInt(u32);
    try std.testing.expect(!caps.supportsLaunchDimensions(.{
        .grid = .{ 1, 1, 1 },
        .workgroup = .{ std.math.maxInt(i32), std.math.maxInt(i32), std.math.maxInt(i32) },
    }));
}

test "ROCm directToLdsMaxBytes distinguishes buffer and global addressing" {
    for ([_]struct { arch: Arch, buffer: u32, global: u32 }{
        .{ .arch = .gfx908, .buffer = 4, .global = 0 },
        .{ .arch = .gfx942, .buffer = 4, .global = 4 },
        .{ .arch = .gfx950, .buffer = 16, .global = 16 },
        .{ .arch = .gfx1250, .buffer = 0, .global = 16 },
        .{ .arch = .gfx1030, .buffer = 4, .global = 0 },
        .{ .arch = .gfx1100, .buffer = 0, .global = 0 },
    }) |case| {
        const caps = testCaps(case.arch);
        try std.testing.expectEqual(case.buffer, caps.directToLdsMaxBytes(.buffer));
        try std.testing.expectEqual(case.global, caps.directToLdsMaxBytes(.global));
    }
}

test "ROCm alignLdsBytes handles non-power-of-two granularity and overflow" {
    const gfx950 = testCaps(.gfx950);
    try std.testing.expectEqual(@as(?u32, 0), gfx950.alignLdsBytes(0));
    try std.testing.expectEqual(@as(?u32, 1280), gfx950.alignLdsBytes(1));
    try std.testing.expectEqual(@as(?u32, 1280), gfx950.alignLdsBytes(1280));
    try std.testing.expectEqual(@as(?u32, 2560), gfx950.alignLdsBytes(1281));
    const max_aligned = (std.math.maxInt(u32) / 1280) * 1280;
    try std.testing.expectEqual(@as(?u32, max_aligned), gfx950.alignLdsBytes(max_aligned));
    try std.testing.expectEqual(@as(?u32, null), gfx950.alignLdsBytes(max_aligned + 1));
}

test "ROCm resident workgroup bounds respect waves, barriers, LDS and register files" {
    var mi300x = testCaps(.gfx942);
    mi300x.max_threads_per_workgroup = 1024;
    mi300x.max_waves_per_multiprocessor = 32;
    mi300x.max_lds_per_workgroup = 64 * KiB;
    mi300x.lds_per_multiprocessor = 64 * KiB;

    // Non-multiple-of-64 threads round up to whole waves: 65 threads = 2 waves -> 32/2 = 16;
    // invalid thread counts return 0.
    try std.testing.expectEqual(@as(u32, 16), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 65,
        .lds_bytes = 0,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 0,
        .lds_bytes = 0,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 1025,
        .lds_bytes = 0,
    }));

    // CDNA4 (gfx950): 160 KiB LDS per CU/WG with non-power-of-two 1280 B allocation grain.
    // maxLdsPerWorkgroupForResidency gives the exact tight per-workgroup budget for each target residency.
    var mi350 = mi300x;
    mi350.arch = .gfx950;
    mi350.max_lds_per_workgroup = 160 * KiB;
    mi350.lds_per_multiprocessor = 160 * KiB;
    try std.testing.expectEqual(@as(u32, 0), mi350.maxLdsPerWorkgroupForResidency(0));
    try std.testing.expectEqual(@as(u32, 0), mi350.maxLdsPerWorkgroupForResidency(33));
    for ([_]struct { workgroups: u32, expected_lds: u32 }{
        .{ .workgroups = 1, .expected_lds = 160 * KiB },
        .{ .workgroups = 2, .expected_lds = 80 * KiB },
        .{ .workgroups = 3, .expected_lds = 42 * 1280 },
        .{ .workgroups = 5, .expected_lds = 25 * 1280 },
    }) |case| {
        const budget = mi350.maxLdsPerWorkgroupForResidency(case.workgroups);
        try std.testing.expectEqual(case.expected_lds, budget);
        try std.testing.expectEqual(case.workgroups, mi350.maxResidentWorkgroupsPerMultiprocessor(.{
            .threads_per_workgroup = 64,
            .lds_bytes = budget,
        }));
        if (budget < mi350.max_lds_per_workgroup) {
            try std.testing.expectEqual(case.workgroups - 1, mi350.maxResidentWorkgroupsPerMultiprocessor(.{
                .threads_per_workgroup = 64,
                .lds_bytes = budget + 1,
            }));
        }
    }
    try std.testing.expectEqual(@as(u32, 0), mi350.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 256,
        .lds_bytes = 160 * KiB + 1,
    }));
    var unaligned_mi350 = mi350;
    unaligned_mi350.lds_per_multiprocessor = 64 * KiB;
    unaligned_mi350.max_lds_per_workgroup = 64 * KiB;
    try std.testing.expectEqual(@as(u32, 51 * 1280), unaligned_mi350.maxLdsPerWorkgroupForResidency(1));

    // Barrier slot cap applies only to multi-wave workgroups: CDNA1 has 40 waves/CU,
    // so 1-wave WGs hit 40 while 2-wave WGs cap at 16 barrier slots (not 20).
    var mi100 = mi300x;
    mi100.arch = .gfx908;
    mi100.max_waves_per_multiprocessor = 40;
    try std.testing.expectEqual(@as(u32, 40), mi100.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
    }));
    try std.testing.expectEqual(@as(u32, 16), mi100.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 128,
        .lds_bytes = 0,
    }));
    // CDNA1 separate AGPR file: 128 AGPRs cap residency to 2 waves/SIMD = 2 WGs even when VGPRs (32) would allow 8.
    try std.testing.expectEqual(@as(u32, 2), mi100.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 256,
        .lds_bytes = 0,
        .vgprs_per_thread = 32,
        .agprs_per_thread = 128,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi100.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
        .vgprs_per_thread = 257,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi100.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
        .agprs_per_thread = 257,
    }));

    // CDNA3 unified VGPR+AGPR file (512 regs/SIMD): VGPRs pad to 4 before adding AGPRs,
    // then total rounds to 8. At 1024 threads, 4 waves must fit per SIMD (<= 128 regs/lane).
    for ([_]struct { vgprs: ?u32, agprs: u32, workgroups: u32 }{
        .{ .vgprs = 92, .agprs = 36, .workgroups = 1 }, // 92 + 36 = 128
        .{ .vgprs = 89, .agprs = 39, .workgroups = 0 }, // 92 + 39 = 131 -> rounds to 136
        .{ .vgprs = null, .agprs = 128, .workgroups = 1 }, // No VGPRs to pad.
    }) |case| {
        try std.testing.expectEqual(case.workgroups, mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
            .threads_per_workgroup = 1024,
            .lds_bytes = 0,
            .vgprs_per_thread = case.vgprs,
            .agprs_per_thread = case.agprs,
        }));
    }
    // Max unified register pair (256 VGPRs + 256 AGPRs = 512 regs/SIMD) still fits 1 wave/SIMD = 1 WG of 256 threads.
    try std.testing.expectEqual(@as(u32, 1), mi300x.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 256,
        .lds_bytes = 0,
        .vgprs_per_thread = 256,
        .agprs_per_thread = 256,
    }));

    // CDNA5 Wave32 (1024 addressable VGPRs, no AGPR file, 320 KiB / 2048 B LDS):
    // 512 VGPRs -> 2 waves/SIMD = 4 WGs of 2 waves; 1-wave WGs hit 64 while 2-wave WGs hit 16 barrier slots.
    var mi450 = mi300x;
    mi450.arch = .gfx1250;
    mi450.max_waves_per_multiprocessor = 64;
    mi450.max_lds_per_workgroup = 320 * KiB;
    mi450.lds_per_multiprocessor = 320 * KiB;
    try std.testing.expectEqual(@as(u32, 64), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 32,
        .lds_bytes = 0,
    }));
    try std.testing.expectEqual(@as(u32, 16), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
    }));
    try std.testing.expectEqual(@as(u32, 106 * KiB), mi450.maxLdsPerWorkgroupForResidency(3));
    // Sub-grain per-WG LDS share returns 0 (64 KiB / 33 < 2048 B grain).
    var small_lds_mi450 = mi450;
    small_lds_mi450.lds_per_multiprocessor = 64 * KiB;
    try std.testing.expectEqual(@as(u32, 2048), small_lds_mi450.maxLdsPerWorkgroupForResidency(32));
    try std.testing.expectEqual(@as(u32, 0), small_lds_mi450.maxLdsPerWorkgroupForResidency(33));
    try std.testing.expectEqual(@as(u32, 4), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
        .vgprs_per_thread = 512,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
        .vgprs_per_thread = 1025,
    }));
    try std.testing.expectEqual(@as(u32, 0), mi450.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
        .agprs_per_thread = 16,
    }));

    // Large-VGPR RDNA3 (gfx1100, 192 KiB/SIMD, native Wave32): non-power-of-two VGPR granularity 24
    // (100 -> 120 -> 12 waves/SIMD -> 6 WGs of 4 waves per CU).
    var navi_cu = mi300x;
    navi_cu.arch = .gfx1100;
    navi_cu.max_waves_per_multiprocessor = 32;
    try std.testing.expectEqual(@as(u32, 6), navi_cu.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 128,
        .lds_bytes = 0,
        .vgprs_per_thread = 100,
    }));
    // WGP mode (128 KiB LDS domain = 2 CUs) doubles register-limited residency (12 vs 6),
    // doubles the multi-wave barrier cap (32 vs 16; RDNA1 WGP has 80 waves -> 40 by waves alone),
    // and still clamps a single workgroup's LDS budget to max_lds_per_workgroup (64 KiB).
    var navi_wgp = navi_cu;
    navi_wgp.max_waves_per_multiprocessor = 64;
    navi_wgp.lds_per_multiprocessor = 128 * KiB;
    try std.testing.expectEqual(@as(u32, 64 * KiB), navi_wgp.maxLdsPerWorkgroupForResidency(1));
    try std.testing.expectEqual(@as(u32, 64 * KiB), navi_wgp.maxLdsPerWorkgroupForResidency(2));
    try std.testing.expectEqual(@as(u32, 42 * KiB), navi_wgp.maxLdsPerWorkgroupForResidency(3));
    try std.testing.expectEqual(@as(u32, 12), navi_wgp.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 128,
        .lds_bytes = 0,
        .vgprs_per_thread = 100,
    }));
    var rdna1_wgp = navi_wgp;
    rdna1_wgp.arch = .gfx1010;
    rdna1_wgp.max_waves_per_multiprocessor = 80;
    try std.testing.expectEqual(@as(u32, 32), rdna1_wgp.maxResidentWorkgroupsPerMultiprocessor(.{
        .threads_per_workgroup = 64,
        .lds_bytes = 0,
    }));
    // Synthetic wave limit exceeding physical wave slots (64 > 32 on 1 CU) still caps at 32 waves
    // consistently across maxLdsPerWorkgroupForResidency and maxResidentWorkgroupsPerMultiprocessor.
    var over_waves = navi_cu;
    over_waves.max_waves_per_multiprocessor = 64;
    try std.testing.expectEqual(@as(u32, 0), over_waves.maxLdsPerWorkgroupForResidency(33));
    for ([_]?u32{ null, 1 }) |vgprs| {
        try std.testing.expectEqual(@as(u32, 4), over_waves.maxResidentWorkgroupsPerMultiprocessor(.{
            .threads_per_workgroup = 256,
            .lds_bytes = 0,
            .vgprs_per_thread = vgprs,
        }));
    }
}

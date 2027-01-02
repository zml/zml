//! Hardware capabilities and launch limits for oneAPI kernels running under
//! ZML's XLA plugin (`libzml_oneapi.so`, Triton custom calls).
//!
//! Plugin semantics shaping this API:
//! - Single static per-work-group SLM limit (`max_slm_per_workgroup`), no opt-in.
//! - Subgroup widths `16` (default) and `32` (`ttg.threads-per-warp`); SIMD8 is
//!   never emitted.
//! - Automatic GRF sizing (`-ze-intel-enable-auto-large-GRF-mode`); explicit
//!   per-kernel GRF selection is not exposed, and stepping-specific pre-production
//!   NVL-P modes (320/448 GRFs) are omitted.
//! - Cooperative and cluster launches are omitted (unimplemented in XLA SYCL).

const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

arch: Arch,
/// Xe-core count (dual subslices on Xe LP) for grid sizing.
/// Computed from slices times subslices per slice. This can overestimate
/// active Xe-cores when fusing is asymmetric.
xe_core_count: u32,
/// Maximum shared local memory (SLM) per work-group in bytes, floored to
/// the largest hardware-encodable step (`floorSlmBytes`). Level Zero
/// exposes a single per-work-group SLM ceiling with no opt-in step.
max_slm_per_workgroup: u32,

/// Subgroup widths emitted by XLA's oneAPI Triton pipeline (`minSGSize = 16`).
/// Subgroup size 8 is never emitted even on Xe LP/HPG/LPG. Size 32
/// (`ttg.threads-per-warp = 32`) halves hardware threads per work-group
/// (keeping large work-groups legal under 256-GRF promotion) at the cost of
/// higher per-thread register pressure.
pub const subgroup_sizes: []const u32 = &.{ 16, 32 };

/// Default subgroup width used by XLA's oneAPI Triton custom-call pipeline
/// when a module does not set `ttg.threads-per-warp`.
pub const default_subgroup_size: u32 = 16;

pub fn supportsSubgroupSize(_: Capabilities, size: u32) bool {
    return std.mem.findScalar(u32, subgroup_sizes, size) != null;
}

/// Architectural launch bounds from `workgroupSizeCeiling()` and 32-bit
/// global work-item indices (`grid[i] * workgroup[i] <= maxInt(u32)`, matching
/// Level Zero 32-bit global IDs). Registers, GRF modes, and SLM can further
/// constrain a kernel. Accepts `[3]i32` to match kernel `CallOpts` and reject
/// non-positive extents cleanly (Triton custom calls currently launch 1D
/// work-groups).
pub fn supportsLaunchDimensions(self: Capabilities, dims: struct { grid: [3]i32, workgroup: [3]i32 }) bool {
    const ceiling = self.workgroupSizeCeiling();
    var workitems: i64 = 1;
    for (dims.grid, dims.workgroup) |grid, workgroup| {
        if (grid <= 0 or workgroup <= 0 or workgroup > ceiling or
            @as(i64, grid) * workgroup > std.math.maxInt(u32)) return false;
        workitems *= workgroup;
        if (workitems > ceiling) return false;
    }
    return true;
}

/// From compute-runtime's release capability tables. FP64 follows the product
/// hw_info tables: it is emulated on DG2.
/// https://github.com/intel/compute-runtime/tree/master/shared/source/release_helpers/caps
pub fn supports(self: Capabilities, feature: Feature) bool {
    return switch (feature) {
        .fp64 => switch (self.arch) {
            .gen12lp, .dg2 => false,
            .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
        },
        // IGC Platform.hpp::hasBF16Conversion excludes Xe LP and MTL.
        // PVC-VG advertises the OpenCL extension but ocloc rejects
        // intel_convert_bfloat16_as_ushort for 12.61.7.
        .bf16_conversion => switch (self.arch) {
            .gen12lp, .mtl, .pvc_vg => false,
            .dg2, .pvc, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
        },
        .dpas, .tensor_fp16, .tensor_bf16, .tensor_int8 => switch (self.arch) {
            .gen12lp, .mtl, .pvc_vg => false,
            .dg2, .pvc, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
        },
        // IGC VISA DPAS specification gates TF32 on {PVC+} (Xe HPC and Xe2+).
        .tensor_tf32 => switch (self.arch) {
            .gen12lp, .dg2, .mtl, .arl_h, .pvc_vg => false,
            .pvc, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
        },
        .tensor_fp8, .tensor_fp4, .block_scaled_mma => switch (self.arch) {
            .cri => true,
            .gen12lp, .dg2, .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p => false,
        },
        .block2d_load_store => switch (self.arch) {
            .gen12lp, .dg2, .mtl, .arl_h => false,
            .pvc, .pvc_vg, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
        },
    };
}

// Intel's architecture and occupancy tables describe the execution
// geometry of an Xe-core, or dual subslice on Xe LP. Private so callers do
// not confuse hardware EU SIMD width (8 on Xe LP/HPG/LPG) with XLA Triton's
// subgroup width (`default_subgroup_size` = 16, `subgroup_sizes` = {16, 32}).
// https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html
fn physicalSimdWidth(self: Capabilities) u32 {
    return switch (self.arch) {
        .gen12lp, .dg2, .mtl, .arl_h => 8,
        .pvc, .pvc_vg, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => 16,
    };
}

pub fn vectorEnginesPerXeCore(self: Capabilities) u32 {
    return if (self.physicalSimdWidth() == 8) 16 else 8;
}

/// Bytes in a general register. GRFs belong to a hardware thread, which
/// runs one subgroup in SPMD code.
pub fn grfBytes(self: Capabilities) u32 {
    return if (self.physicalSimdWidth() == 8) 32 else 64;
}

/// Hardware GRF allocation modes for this architecture, ordered ascending
/// by `grf_count`. Mode transitions do not always halve `max_threads_per_vector_engine`
/// (e.g. Xe3 steps 10/8/6/5/4; CRI keeps 8 through 256 GRFs). For `.nvl_p`,
/// lists the conservative set valid on all steppings (B0+ adds 320/448 GRFs).
pub fn registerModes(self: Capabilities) []const RegisterMode {
    const xe3_modes = [_]RegisterMode{
        .{ .grf_count = 32, .max_threads_per_vector_engine = 10 },
        .{ .grf_count = 64, .max_threads_per_vector_engine = 10 },
        .{ .grf_count = 96, .max_threads_per_vector_engine = 10 },
        .{ .grf_count = 128, .max_threads_per_vector_engine = 8 },
        .{ .grf_count = 160, .max_threads_per_vector_engine = 6 },
        .{ .grf_count = 192, .max_threads_per_vector_engine = 5 },
        .{ .grf_count = 256, .max_threads_per_vector_engine = 4 },
    };
    const grf512 = [_]RegisterMode{.{ .grf_count = 512, .max_threads_per_vector_engine = 2 }};
    return switch (self.arch) {
        .gen12lp => &.{.{ .grf_count = 128, .max_threads_per_vector_engine = 7 }},
        .dg2, .mtl, .arl_h, .pvc, .pvc_vg, .bmg, .lnl => &.{
            .{ .grf_count = 128, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 256, .max_threads_per_vector_engine = 4 },
        },
        .ptl, .wcl, .nvl_s, .nvl_u => &xe3_modes,
        .nvl_p => &(xe3_modes ++ grf512),
        .cri => &.{
            .{ .grf_count = 32, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 64, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 96, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 128, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 160, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 192, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 256, .max_threads_per_vector_engine = 8 },
            .{ .grf_count = 512, .max_threads_per_vector_engine = 4 },
        },
    };
}

/// Subgroup (hardware thread) capacity of one Xe-core in the requested GRF
/// mode, or null if `grf_count` is not in `registerModes()`.
pub fn maxSubgroupsPerXeCore(self: Capabilities, grf_count: u32) ?u32 {
    for (self.registerModes()) |mode| {
        if (mode.grf_count == grf_count) {
            return mode.max_threads_per_vector_engine * self.vectorEnginesPerXeCore();
        }
    }
    return null;
}

/// Maximum subgroups (hardware threads) resident on one Xe-core across all
/// GRF modes (achieved in the smallest GRF mode). Private so callers use
/// `maxSubgroupsPerXeCore(grf_count)` for an explicit GRF mode.
fn maxHardwareSubgroupsPerXeCore(self: Capabilities) u32 {
    return self.registerModes()[0].max_threads_per_vector_engine * self.vectorEnginesPerXeCore();
}

/// Architectural work-items per work-group ceiling. A driver or compiled
/// kernel can be more restrictive, including when using larger GRF modes.
pub fn workgroupSizeCeiling(self: Capabilities) u32 {
    return switch (self.arch) {
        .gen12lp => 512,
        .dg2, .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => 1024,
    };
}

/// Physical SLM bytes per Xe-core. DG2 products have either 96 or 128 KiB.
/// Use `max_slm_per_workgroup` for per-work-group launch sizing.
pub fn slmPerXeCore(self: Capabilities) ?u32 {
    // compute-runtime's release helpers document the physical SLM pool.
    return switch (self.arch) {
        .dg2 => null,
        .mtl => 96 * KiB,
        .gen12lp, .arl_h, .pvc, .pvc_vg, .lnl => 128 * KiB,
        .bmg => 160 * KiB,
        .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p => 192 * KiB,
        .cri => 384 * KiB,
    };
}

/// Work-group allocations in ascending order. Intel's Xe HPG encoder
/// specializes the generic Xe HP table for DG2, MTL and ARL-H.
/// https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html
/// https://github.com/intel/compute-runtime/tree/master/shared/source/release_helpers
fn slmStepsKiB(self: Capabilities) []const u32 {
    const xe3p = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64, 96, 128, 192 };
    return switch (self.arch.generation()) {
        .xe_lp, .xe_hpg, .xe_lpg, .xe_lpg_plus => &.{ 1, 2, 4, 8, 16, 32, 64 },
        .xe_hpc, .xe2_hpg, .xe2_lpg, .xe3_lpg => &.{ 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128 },
        .xe3p_lpg => &xe3p,
        .xe3p_xpc => &(xe3p ++ [_]u32{ 256, 320, 384 }),
    };
}

/// Round up to the hardware's work-group SLM encoding, or null above the maximum.
pub fn alignSlmBytes(self: Capabilities, bytes: u32) ?u32 {
    if (bytes == 0) return 0;
    for (self.slmStepsKiB()) |step| {
        if (bytes <= step * KiB) return step * KiB;
    }
    return null;
}

/// Largest encodable work-group allocation within the budget, or null below 1 KiB.
pub fn floorSlmBytes(self: Capabilities, bytes: u32) ?u32 {
    var result: ?u32 = null;
    for (self.slmStepsKiB()) |step| {
        if (step * KiB > bytes) break;
        result = step * KiB;
    }
    return result;
}

/// Largest hardware-encodable SLM allocation per work-group (in bytes) that
/// still allows `workgroups_per_xe_core` resident work-groups per Xe-core,
/// accounting for `slmPerXeCore()`, `floorSlmBytes()`, and
/// `max_slm_per_workgroup`. On DG2 (where physical SLM per Xe-core varies
/// across SKUs between 96 and 128 KiB), conservatively uses
/// `max_slm_per_workgroup` as the pool. Values above
/// `maxSubgroupsPerXeCore(128).?` on Xe3 / Xe3P LPG (`64`) are only reachable in
/// `<= 96`-GRF modes (`80` subgroups/Xe-core). Hardware barrier and scheduler
/// limits can further constrain multi-subgroup work-group residency. Returns 0
/// if `workgroups_per_xe_core` exceeds hardware subgroup slots or cannot fit the
/// smallest encodable SLM step (1 KiB).
pub fn maxSlmPerWorkgroupForResidency(self: Capabilities, workgroups_per_xe_core: u32) u32 {
    if (workgroups_per_xe_core == 0 or workgroups_per_xe_core > self.maxHardwareSubgroupsPerXeCore()) return 0;
    const slm_pool = self.slmPerXeCore() orelse self.max_slm_per_workgroup;
    return self.floorSlmBytes(@min(self.max_slm_per_workgroup, slm_pool / workgroups_per_xe_core)) orelse 0;
}

/// Upper bound on resident work-groups per Xe-core in the selected GRF mode
/// (default 128) from subgroup slots and SLM; `subgroup_size` defaults to `16`.
/// On DG2 (variable 96/128 KiB SLM pool), conservatively bounds SLM by
/// `max_slm_per_workgroup`.
///
/// Hardware barriers, scheduler limits, and IGC auto-large-GRF promotion can
/// lower actual residency (a 1024-thread SG16 work-group can become infeasible
/// if promoted to 256 GRFs on a 64-subgroup Xe-core; check with `.grf_count = 256`
/// or use `.subgroup_size = 32`). Do not assume `xe_core_count * result`
/// work-groups can co-reside.
pub fn maxResidentWorkgroupsPerXeCore(
    self: Capabilities,
    args: struct {
        threads_per_workgroup: u32,
        /// Total SLM per work-group, in bytes.
        slm_bytes: u32,
        /// Subgroup width (`16` or `32`); null selects `default_subgroup_size` (`16`).
        subgroup_size: ?u32 = null,
        /// GRFs per hardware thread (must be in `registerModes()`); null selects 128.
        grf_count: ?u32 = null,
    },
) u32 {
    if (args.threads_per_workgroup == 0 or args.threads_per_workgroup > self.workgroupSizeCeiling()) return 0;
    if (args.slm_bytes > self.max_slm_per_workgroup) return 0;

    const subgroup_size = args.subgroup_size orelse default_subgroup_size;
    if (!self.supportsSubgroupSize(subgroup_size)) return 0;

    const max_subgroups = self.maxSubgroupsPerXeCore(args.grf_count orelse 128) orelse return 0;
    const subgroups_per_workgroup = (@as(u64, args.threads_per_workgroup) + subgroup_size - 1) / subgroup_size;
    var workgroups: u32 = @intCast(max_subgroups / subgroups_per_workgroup);

    if (args.slm_bytes > 0) {
        const allocated_bytes = self.alignSlmBytes(args.slm_bytes) orelse return 0;
        if (allocated_bytes > self.max_slm_per_workgroup) return 0;
        const slm_pool = self.slmPerXeCore() orelse self.max_slm_per_workgroup;
        workgroups = @min(workgroups, slm_pool / allocated_bytes);
    }
    return workgroups;
}

/// Ordered chronologically by architecture release. Features are not monotonic
/// across generations; query `Capabilities.supports()` directly.
pub const Generation = enum {
    xe_lp,
    xe_hpg,
    xe_hpc,
    xe_lpg,
    xe_lpg_plus,
    xe2_hpg,
    xe2_lpg,
    xe3_lpg,
    xe3p_lpg,
    xe3p_xpc,
};

/// Hardware GRF allocation mode. Under XLA's oneAPI plugin, IGC selects the
/// mode automatically via `-ze-intel-enable-auto-large-GRF-mode`.
pub const RegisterMode = struct {
    /// GRFs per hardware thread.
    grf_count: u32,
    /// Hardware threads (subgroups) per vector engine in this mode.
    max_threads_per_vector_engine: u32,
};

/// Native hardware features (not XLA Triton lowering support). `tensor_*` flags
/// list the operand types XMX accepts.
pub const Feature = enum {
    fp64,
    /// Native BF16 conversions. XLA's oneAPI Triton pipeline currently emulates
    /// non-dot BF16 arithmetic in FP32.
    bf16_conversion,
    /// XMX matrix multiply-accumulate (DPAS). XLA's current Triton pipeline
    /// gates DPAS lowering on XeHPC and Xe2HPG (`pvc`, `bmg`).
    dpas,
    tensor_fp16,
    tensor_bf16,
    /// Native TF32 inputs with FP32 accumulation on XMX (PVC and Xe2+).
    tensor_tf32,
    tensor_fp8,
    tensor_fp4,
    tensor_int8,
    /// Matrix multiply-accumulate with block-scaled operands.
    block_scaled_mma,
    /// LSC two-dimensional block loads and stores, including load transforms.
    block2d_load_store,
};

/// Targets as named by XLA and Intel's compute-runtime, ordered chronologically
/// by IP release. Features are not monotonic in enum order: use `Capabilities.supports()`
/// rather than comparing targets.
/// https://github.com/openxla/xla/blob/main/xla/stream_executor/sycl/oneapi_compute_capability.h
/// https://github.com/intel/compute-runtime/blob/master/shared/source/dll/devices/devices_base.inl
/// https://github.com/intel/compute-runtime/blob/master/shared/source/dll/devices/product_config_base.inl
pub const Arch = enum {
    /// Xe LP: Tiger Lake, Rocket Lake, Alder/Raptor Lake and DG1.
    gen12lp,
    /// Xe HPG: Arc A-series, Arc Pro A-series, Data Center GPU Flex.
    dg2,
    /// Xe HPC: Data Center GPU Max.
    pvc,
    /// Xe HPC: Data Center GPU Max 1550VG; no XMX.
    pvc_vg,
    /// Xe LPG: Meteor Lake and Arrow Lake U/S; no XMX.
    mtl,
    /// Xe LPG+: Arrow Lake H Arc 130T/140T; has XMX.
    arl_h,
    /// Xe2 HPG: Arc B570/B580 and Arc Pro B-series.
    bmg,
    /// Xe2 LPG: Lunar Lake Arc 130V/140V.
    lnl,
    /// Xe3 LPG: Panther Lake Arc B370/B390.
    ptl,
    /// Xe3 LPG: Wildcat Lake Core Series 3 integrated graphics.
    wcl,
    /// Nova Lake S/HX/UL and U/H use Xe3, P uses Xe3P.
    nvl_s,
    nvl_u,
    nvl_p,
    /// Crescent Island.
    cri,

    pub fn generation(self: Arch) Generation {
        return switch (self) {
            .gen12lp => .xe_lp,
            .dg2 => .xe_hpg,
            .pvc, .pvc_vg => .xe_hpc,
            .mtl => .xe_lpg,
            .arl_h => .xe_lpg_plus,
            .bmg => .xe2_hpg,
            .lnl => .xe2_lpg,
            .ptl, .wcl, .nvl_s, .nvl_u => .xe3_lpg,
            .nvl_p => .xe3p_lpg,
            .cri => .xe3p_xpc,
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
        .xe_core_count = 0,
        .max_slm_per_workgroup = 0,
    };
}

test "oneAPI work-group SLM rounding follows the command encoder" {
    for (std.meta.tags(Arch)) |arch| {
        const caps = testCaps(arch);
        const steps = caps.slmStepsKiB();
        const limit = steps[steps.len - 1] * KiB;
        try std.testing.expectEqual(0, caps.alignSlmBytes(0));
        try std.testing.expectEqual(KiB, caps.alignSlmBytes(1));
        try std.testing.expectEqual(null, caps.floorSlmBytes(0));
        try std.testing.expectEqual(null, caps.floorSlmBytes(KiB - 1));
        try std.testing.expectEqual(KiB, caps.floorSlmBytes(KiB));
        try std.testing.expectEqual(limit, caps.alignSlmBytes(limit));
        try std.testing.expectEqual(null, caps.alignSlmBytes(limit + 1));
        try std.testing.expectEqual(null, caps.alignSlmBytes(std.math.maxInt(u32)));
        try std.testing.expectEqual(limit, caps.floorSlmBytes(std.math.maxInt(u32)));
        if (caps.slmPerXeCore()) |pool| try std.testing.expect(pool >= limit);
        // Every Arch must support 128-GRF mode and keep registerModes descending in subgroup slots.
        try std.testing.expect(caps.maxSubgroupsPerXeCore(128) != null);
        const modes = caps.registerModes();
        for (modes[0 .. modes.len - 1], modes[1..]) |a, b| {
            try std.testing.expect(a.grf_count < b.grf_count);
            try std.testing.expect(a.max_threads_per_vector_engine >= b.max_threads_per_vector_engine);
        }
    }
    // Power-of-two encoder (Xe LP / HPG / LPG / LPG+).
    const dg2 = testCaps(.dg2);
    try std.testing.expectEqual(32 * KiB, dg2.alignSlmBytes(16 * KiB + 1));
    try std.testing.expectEqual(16 * KiB, dg2.floorSlmBytes(24 * KiB));
    try std.testing.expectEqual(32 * KiB, dg2.floorSlmBytes(64 * KiB - 1));
    // Non-power-of-two 24/48/96 KiB steps (Xe HPC / Xe2 / Xe3).
    const bmg = testCaps(.bmg);
    try std.testing.expectEqual(24 * KiB, bmg.alignSlmBytes(16 * KiB + 1));
    try std.testing.expectEqual(16 * KiB, bmg.floorSlmBytes(24 * KiB - 1));
    try std.testing.expectEqual(48 * KiB, bmg.alignSlmBytes(32 * KiB + 1));
    try std.testing.expectEqual(48 * KiB, bmg.floorSlmBytes(48 * KiB));
    // Xe3P 1 KiB fine-grain steps (1..16 KiB) and 192/384 KiB ceilings.
    const nvl_p = testCaps(.nvl_p);
    try std.testing.expectEqual(6 * KiB, nvl_p.alignSlmBytes(5 * KiB + 1));
    try std.testing.expectEqual(15 * KiB, nvl_p.floorSlmBytes(15 * KiB + 512));
    try std.testing.expectEqual(24 * KiB, nvl_p.alignSlmBytes(16 * KiB + 1));
    const cri = testCaps(.cri);
    try std.testing.expectEqual(256 * KiB, cri.alignSlmBytes(192 * KiB + 1));
    try std.testing.expectEqual(256 * KiB, cri.floorSlmBytes(320 * KiB - 1));
}

test "oneAPI launch dimensions enforce work-group ceiling and 32-bit global ID bounds" {
    const gen12: Capabilities = .{
        .arch = .gen12lp,
        .xe_core_count = 6,
        .max_slm_per_workgroup = 64 * KiB,
    };
    try std.testing.expect(gen12.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 512, 1, 1 } }));
    try std.testing.expect(gen12.supportsLaunchDimensions(.{ .grid = .{ 1024, 16, 4 }, .workgroup = .{ 16, 16, 2 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 513, 1, 1 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 16, 16, 4 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 0, 1, 1 }, .workgroup = .{ 1, 1, 1 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 1, -1, 1 }, .workgroup = .{ 1, 1, 1 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 0, 1, 1 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 1, 1, -8 } }));
    // Exact 32-bit global work-item boundary: (2^24 - 1) * 256 <= maxInt(u32) < 2^24 * 256.
    try std.testing.expect(gen12.supportsLaunchDimensions(.{ .grid = .{ 16777215, 1, 1 }, .workgroup = .{ 256, 1, 1 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 16777216, 1, 1 }, .workgroup = .{ 256, 1, 1 } }));
    try std.testing.expect(gen12.supportsLaunchDimensions(.{ .grid = .{ 1, std.math.maxInt(i32), 1 }, .workgroup = .{ 1, 2, 1 } }));
    try std.testing.expect(!gen12.supportsLaunchDimensions(.{ .grid = .{ 1, std.math.maxInt(i32), 1 }, .workgroup = .{ 1, 3, 1 } }));

    const bmg: Capabilities = .{
        .arch = .bmg,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 128 * KiB,
    };
    try std.testing.expect(bmg.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 16, 16, 4 } }));
    try std.testing.expect(!bmg.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 1025, 1, 1 } }));
    try std.testing.expect(!bmg.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 32, 32, 2 } }));
}

test "oneAPI resident work-group bounds and SLM budgets respect threads, GRFs and SLM pools" {
    // BMG (160 KiB Xe-core pool, 128 KiB per-WG cap, 64 subgroups at 128 GRF, 32 at 256 GRF).
    const bmg: Capabilities = .{
        .arch = .bmg,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 128 * KiB,
    };
    const dg2: Capabilities = .{
        .arch = .dg2,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 64 * KiB,
    };
    try std.testing.expectEqual(@as(?u32, 128), dg2.maxSubgroupsPerXeCore(128));
    try std.testing.expectEqual(@as(?u32, 64), dg2.maxSubgroupsPerXeCore(256));
    try std.testing.expectEqual(@as(?u32, 64), bmg.maxSubgroupsPerXeCore(128));
    try std.testing.expectEqual(@as(?u32, 32), bmg.maxSubgroupsPerXeCore(256));
    try std.testing.expectEqual(@as(?u32, null), bmg.maxSubgroupsPerXeCore(0));
    try std.testing.expectEqual(@as(?u32, null), bmg.maxSubgroupsPerXeCore(512));

    // Invalid inputs (zero/oversized WG, SIMD8/0/64 rejected by XLA Triton, invalid GRF, excess SLM).
    try std.testing.expectEqual(@as(u32, 0), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 0, .slm_bytes = 0 }));
    try std.testing.expectEqual(@as(u32, 0), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 1025, .slm_bytes = 0 }));
    for ([_]u32{ 0, 8, 64 }) |bad_sg| {
        try std.testing.expectEqual(@as(u32, 0), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 0, .subgroup_size = bad_sg }));
    }
    try std.testing.expectEqual(@as(u32, 0), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 0, .grf_count = 512 }));
    try std.testing.expectEqual(@as(u32, 0), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 128 * KiB + 1 }));

    // Non-multiple-of-16 threads round up to whole subgroups (17 threads = 2 subgroups -> 64/2 = 32);
    // subgroup_size=32 halves subgroups per WG; 256 GRF halves available hardware subgroups
    // (1024 threads at 256 GRFs needs 64 subgroups at SG16 -> 0, vs 32 subgroups at SG32 -> 1).
    try std.testing.expectEqual(@as(u32, 32), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 17, .slm_bytes = 0 }));
    try std.testing.expectEqual(@as(u32, 8), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 128, .slm_bytes = 0 }));
    try std.testing.expectEqual(@as(u32, 16), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 128, .slm_bytes = 0, .subgroup_size = 32 }));
    try std.testing.expectEqual(@as(u32, 4), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 128, .slm_bytes = 0, .grf_count = 256 }));
    try std.testing.expectEqual(@as(u32, 0), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 1024, .slm_bytes = 0, .grf_count = 256 }));
    try std.testing.expectEqual(@as(u32, 1), bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 1024, .slm_bytes = 0, .subgroup_size = 32, .grf_count = 256 }));

    // Tight SLM budget for target residency on BMG (160 KiB pool, 128 KiB WG cap, 24/48/96 KiB steps).
    try std.testing.expectEqual(@as(u32, 0), bmg.maxSlmPerWorkgroupForResidency(0));
    try std.testing.expectEqual(@as(u32, 0), bmg.maxSlmPerWorkgroupForResidency(65));
    for ([_]struct { workgroups: u32, expected_slm: u32, expected_resident: u32 }{
        .{ .workgroups = 1, .expected_slm = 128 * KiB, .expected_resident = 1 },
        .{ .workgroups = 2, .expected_slm = 64 * KiB, .expected_resident = 2 },
        .{ .workgroups = 3, .expected_slm = 48 * KiB, .expected_resident = 3 },
        .{ .workgroups = 4, .expected_slm = 32 * KiB, .expected_resident = 5 },
        .{ .workgroups = 5, .expected_slm = 32 * KiB, .expected_resident = 5 },
    }) |case| {
        const budget = bmg.maxSlmPerWorkgroupForResidency(case.workgroups);
        try std.testing.expectEqual(case.expected_slm, budget);
        try std.testing.expectEqual(case.expected_resident, bmg.maxResidentWorkgroupsPerXeCore(.{
            .threads_per_workgroup = 16,
            .slm_bytes = budget,
        }));
        try std.testing.expect(bmg.maxResidentWorkgroupsPerXeCore(.{
            .threads_per_workgroup = 16,
            .slm_bytes = budget + 1,
        }) < case.workgroups);
    }

    // Synthetic/unfloored or narrowed max_slm_per_workgroup stays hardware-encodable and consistent.
    const unfloored_bmg: Capabilities = .{
        .arch = .bmg,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 50 * KiB,
    };
    try std.testing.expectEqual(@as(u32, 48 * KiB), unfloored_bmg.maxSlmPerWorkgroupForResidency(1));
    try std.testing.expectEqual(@as(u32, 3), unfloored_bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 48 * KiB }));
    try std.testing.expectEqual(@as(u32, 0), unfloored_bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 49 * KiB }));
    const sub_step_bmg: Capabilities = .{
        .arch = .bmg,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 512,
    };
    try std.testing.expectEqual(@as(u32, 0), sub_step_bmg.maxSlmPerWorkgroupForResidency(1));
    try std.testing.expectEqual(@as(u32, 0), sub_step_bmg.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 512 }));
    const narrowed_bmg: Capabilities = .{
        .arch = .bmg,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 32 * KiB,
    };
    try std.testing.expectEqual(@as(u32, 32 * KiB), narrowed_bmg.maxSlmPerWorkgroupForResidency(1));

    // Xe3 (PTL): 192 KiB Xe-core pool, 128 KiB per-WG cap, 64 subgroups at 128 GRFs vs 80 at <= 96 GRFs.
    const ptl: Capabilities = .{
        .arch = .ptl,
        .xe_core_count = 12,
        .max_slm_per_workgroup = 128 * KiB,
    };
    try std.testing.expectEqual(@as(u32, 96 * KiB), ptl.maxSlmPerWorkgroupForResidency(2));
    try std.testing.expectEqual(@as(u32, 2 * KiB), ptl.maxSlmPerWorkgroupForResidency(80));
    try std.testing.expectEqual(@as(u32, 0), ptl.maxSlmPerWorkgroupForResidency(81));
    try std.testing.expectEqual(@as(u32, 64), ptl.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 2 * KiB }));
    try std.testing.expectEqual(@as(u32, 80), ptl.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 2 * KiB, .grf_count = 96 }));

    // Xe3P (NVL-P / CRI) 512-GRF modes: 16 subgroups/Xe-core on NVL-P vs 32 on CRI.
    const nvlp: Capabilities = .{ .arch = .nvl_p, .xe_core_count = 16, .max_slm_per_workgroup = 192 * KiB };
    const cri: Capabilities = .{ .arch = .cri, .xe_core_count = 64, .max_slm_per_workgroup = 384 * KiB };
    try std.testing.expectEqual(@as(u32, 16), nvlp.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 0, .grf_count = 512 }));
    try std.testing.expectEqual(@as(u32, 32), cri.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 0, .grf_count = 512 }));

    // DG2: slmPerXeCore() is null, so residency conservatively falls back to max_slm_per_workgroup (64 KiB);
    // 1 byte rounds up to 1 KiB (64 WGs vs 128 at 0 SLM), and sub-1 KiB / zero limits return 0.
    try std.testing.expectEqual(@as(u32, 64 * KiB), dg2.maxSlmPerWorkgroupForResidency(1));
    try std.testing.expectEqual(@as(u32, 32 * KiB), dg2.maxSlmPerWorkgroupForResidency(2));
    try std.testing.expectEqual(@as(u32, KiB), dg2.maxSlmPerWorkgroupForResidency(64));
    try std.testing.expectEqual(@as(u32, 0), dg2.maxSlmPerWorkgroupForResidency(65));
    try std.testing.expectEqual(@as(u32, 128), dg2.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 0 }));
    try std.testing.expectEqual(@as(u32, 64), dg2.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 1 }));
    try std.testing.expectEqual(@as(u32, 2), dg2.maxResidentWorkgroupsPerXeCore(.{ .threads_per_workgroup = 16, .slm_bytes = 32 * KiB }));
    const zero_slm_dg2: Capabilities = .{
        .arch = .dg2,
        .xe_core_count = 32,
        .max_slm_per_workgroup = 0,
    };
    try std.testing.expectEqual(@as(u32, 0), zero_slm_dg2.maxSlmPerWorkgroupForResidency(1));
}

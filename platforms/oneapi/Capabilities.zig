const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

arch: Arch,
limits: Limits,
/// Stepping-dependent GRF modes on NVL-P.
hasGrf320And448: bool,

/// Architectural launch bounds from `arch.workgroupSizeCeiling()` and 32-bit
/// global work-item indices (`grid[i] * workgroup[i] <= maxInt(u32)`, matching
/// Level Zero 32-bit global IDs). Registers, GRF modes, and SLM can further
/// constrain a kernel.
pub fn supportsLaunchDimensions(self: Capabilities, dims: struct { grid: [3]i32, workgroup: [3]i32 }) bool {
    const ceiling = self.arch.workgroupSizeCeiling();
    var workitems: i64 = 1;
    for (dims.grid, dims.workgroup) |grid, workgroup| {
        if (grid <= 0 or workgroup <= 0 or workgroup > ceiling or
            @as(i64, grid) * workgroup > std.math.maxInt(u32)) return false;
        workitems *= workgroup;
        if (workitems > ceiling) return false;
    }
    return true;
}

/// Ordered chronologically by architecture release. Features are not monotonic
/// across generations; query `Arch.supports()` directly.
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

/// Effective device capacities.
pub const Limits = struct {
    /// Xe-core count (dual subslices on Xe LP) for grid sizing.
    /// Computed from slices times subslices per slice. This can overestimate
    /// active Xe-cores when fusing is asymmetric.
    xeCoreCount: u32,
    /// Maximum shared local memory (SLM) per work-group in bytes, floored to
    /// the largest hardware-encodable step (`Arch.floorSlmBytes`).
    slmPerWorkgroup: u32,
};

/// GRF allocation mode, selected when compiling a kernel.
pub const RegisterMode = struct {
    /// GRFs per hardware thread.
    grfCount: u16,
    /// Hardware threads per vector engine in this mode.
    maxThreadsPerVectorEngine: u16,
};

/// Hardware GRF allocation modes for this device.
pub fn registerModes(self: Capabilities) []const RegisterMode {
    const xe3_modes = [_]RegisterMode{
        .{ .grfCount = 32, .maxThreadsPerVectorEngine = 10 },
        .{ .grfCount = 64, .maxThreadsPerVectorEngine = 10 },
        .{ .grfCount = 96, .maxThreadsPerVectorEngine = 10 },
        .{ .grfCount = 128, .maxThreadsPerVectorEngine = 8 },
        .{ .grfCount = 160, .maxThreadsPerVectorEngine = 6 },
        .{ .grfCount = 192, .maxThreadsPerVectorEngine = 5 },
        .{ .grfCount = 256, .maxThreadsPerVectorEngine = 4 },
    };
    const extra_modes = [_]RegisterMode{
        .{ .grfCount = 320, .maxThreadsPerVectorEngine = 3 },
        .{ .grfCount = 448, .maxThreadsPerVectorEngine = 2 },
    };
    const grf512 = [_]RegisterMode{.{ .grfCount = 512, .maxThreadsPerVectorEngine = 2 }};
    return switch (self.arch) {
        .gen12lp => &.{.{ .grfCount = 128, .maxThreadsPerVectorEngine = 7 }},
        .dg2, .mtl, .arl_h, .pvc, .pvc_vg, .bmg, .lnl => &.{
            .{ .grfCount = 128, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 256, .maxThreadsPerVectorEngine = 4 },
        },
        .ptl, .wcl, .nvl_s, .nvl_u => &xe3_modes,
        .nvl_p => if (self.hasGrf320And448)
            &(xe3_modes ++ extra_modes ++ grf512)
        else
            &(xe3_modes ++ grf512),
        .cri => &.{
            .{ .grfCount = 32, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 64, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 96, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 128, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 160, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 192, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 256, .maxThreadsPerVectorEngine = 8 },
            .{ .grfCount = 512, .maxThreadsPerVectorEngine = 4 },
        },
    };
}

/// Hardware thread (subgroup) capacity of one Xe-core in the requested GRF mode,
/// or null if `grfCount` is not in `registerModes()`.
pub fn maxSubgroupsPerXeCore(self: Capabilities, grfCount: u16) ?u32 {
    for (self.registerModes()) |mode| {
        if (mode.grfCount == grfCount) {
            return @as(u32, mode.maxThreadsPerVectorEngine) * self.arch.vectorEnginesPerXeCore();
        }
    }
    return null;
}

/// Native hardware features. tensor* flags list the operand types XMX accepts.
pub const Feature = enum {
    fp64,
    /// Native BF16 conversions.
    bf16Conversion,
    /// XMX matrix multiply-accumulate (DPAS).
    dpas,
    /// Split DPAS, with operands shared between paired vector engines.
    dpasw,
    tensorFp16,
    tensorBf16,
    tensorFp8,
    tensorFp4,
    tensorInt8,
    /// Matrix multiply-accumulate with block-scaled operands.
    blockScaledMma,
    /// LSC two-dimensional block loads and stores, including load transforms.
    block2dLoadStore,
};

/// Targets as named by XLA and Intel's compute-runtime, ordered chronologically
/// by IP release. Features are not monotonic in enum order: use `supports()`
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

    /// From compute-runtime's release capability tables. FP64 follows the product
    /// hw_info tables: it is emulated on DG2.
    /// https://github.com/intel/compute-runtime/tree/master/shared/source/release_helpers/caps
    pub fn supports(self: Arch, feature: Feature) bool {
        return switch (feature) {
            .fp64 => switch (self) {
                .gen12lp, .dg2 => false,
                .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
            },
            // IGC Platform.hpp::hasBF16Conversion excludes Xe LP and MTL.
            // PVC-VG advertises the OpenCL extension but ocloc rejects
            // intel_convert_bfloat16_as_ushort for 12.61.7.
            .bf16Conversion => switch (self) {
                .gen12lp, .mtl, .pvc_vg => false,
                .dg2, .pvc, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
            },
            .dpas, .tensorFp16, .tensorBf16, .tensorInt8 => switch (self) {
                .gen12lp, .mtl, .pvc_vg => false,
                .dg2, .pvc, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
            },
            .dpasw => switch (self) {
                .dg2 => true,
                .gen12lp, .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => false,
            },
            .tensorFp8, .tensorFp4, .blockScaledMma => switch (self) {
                .cri => true,
                .gen12lp, .dg2, .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p => false,
            },
            .block2dLoadStore => switch (self) {
                .gen12lp, .dg2, .mtl, .arl_h => false,
                .pvc, .pvc_vg, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => true,
            },
        };
    }

    /// Native subgroup widths available in the architecture. A compiler or
    /// runtime can restrict the widths available to a particular kernel.
    pub fn subgroupSizes(self: Arch) []const u32 {
        return if (self.physicalSimdWidth() == 8) &.{ 8, 16, 32 } else &.{ 16, 32 };
    }

    /// Default subgroup width matching the architecture's physical SIMD width.
    pub fn defaultSubgroupSize(self: Arch) u32 {
        return self.physicalSimdWidth();
    }

    /// Maximum native subgroup width (32 across all Xe architectures).
    pub fn maxSubgroupSize(_: Arch) u32 {
        return 32;
    }

    pub fn supportsSubgroupSize(self: Arch, size: u32) bool {
        return std.mem.findScalar(u32, self.subgroupSizes(), size) != null;
    }

    // Intel's architecture and occupancy tables describe the execution
    // geometry of an Xe-core, or dual subslice on Xe LP.
    // https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html
    pub fn physicalSimdWidth(self: Arch) u32 {
        return switch (self) {
            .gen12lp, .dg2, .mtl, .arl_h => 8,
            .pvc, .pvc_vg, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => 16,
        };
    }

    pub fn vectorEnginesPerXeCore(self: Arch) u32 {
        return if (self.physicalSimdWidth() == 8) 16 else 8;
    }

    /// Bytes in a general register. GRFs belong to a hardware thread, which
    /// runs one subgroup in SPMD code.
    pub fn grfBytes(self: Arch) u32 {
        return if (self.physicalSimdWidth() == 8) 32 else 64;
    }

    /// Architectural work-items per work-group ceiling. A driver or compiled
    /// kernel can be more restrictive, including when using larger GRF modes.
    pub fn workgroupSizeCeiling(self: Arch) u32 {
        return switch (self) {
            .gen12lp => 512,
            .dg2, .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p, .cri => 1024,
        };
    }

    /// Physical SLM bytes per Xe-core. DG2 products have either 96 or 128 KiB.
    /// Use the resolved per-work-group limit for launch sizing.
    pub fn slmPerXeCore(self: Arch) ?u32 {
        // compute-runtime's release helpers document the physical SLM pool.
        return switch (self) {
            .dg2 => null,
            .mtl => 96 * KiB,
            .gen12lp, .arl_h, .pvc, .pvc_vg, .lnl => 128 * KiB,
            .bmg => 160 * KiB,
            .ptl, .wcl, .nvl_s, .nvl_u, .nvl_p => 192 * KiB,
            .cri => 384 * KiB,
        };
    }

    /// Architectural maximum SLM bytes usable by one work-group. One work-group
    /// cannot always use the whole Xe-core's SLM; use the resolved per-work-group
    /// limit on Limits for launch sizing.
    /// https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/intel-xe-gpu-architecture.html
    /// https://github.com/intel/compute-runtime/tree/master/shared/source/release_helpers
    pub fn maxSlmPerWorkgroup(self: Arch) u32 {
        const steps = self.slmStepsKiB();
        return steps[steps.len - 1] * KiB;
    }

    /// Work-group allocations in ascending order. Intel's Xe HPG encoder
    /// specializes the generic Xe HP table for DG2, MTL and ARL-H.
    fn slmStepsKiB(self: Arch) []const u32 {
        const xe3p = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 24, 32, 48, 64, 96, 128, 192 };
        return switch (self.generation()) {
            .xe_lp, .xe_hpg, .xe_lpg, .xe_lpg_plus => &.{ 1, 2, 4, 8, 16, 32, 64 },
            .xe_hpc, .xe2_hpg, .xe2_lpg, .xe3_lpg => &.{ 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128 },
            .xe3p_lpg => &xe3p,
            .xe3p_xpc => &(xe3p ++ [_]u32{ 256, 320, 384 }),
        };
    }

    /// Round up to the hardware's work-group SLM encoding, or null above the maximum.
    pub fn alignSlmBytes(self: Arch, bytes: u32) ?u32 {
        if (bytes == 0) return 0;
        for (self.slmStepsKiB()) |step| {
            if (bytes <= step * KiB) return step * KiB;
        }
        return null;
    }

    /// Largest encodable work-group allocation within the budget, or null below 1 KiB.
    pub fn floorSlmBytes(self: Arch, bytes: u32) ?u32 {
        var result: ?u32 = null;
        for (self.slmStepsKiB()) |step| {
            if (step * KiB > bytes) break;
            result = step * KiB;
        }
        return result;
    }
};

test {
    std.testing.refAllDecls(@This());
    std.testing.refAllDecls(Arch);
}

test "oneAPI work-group SLM rounding follows the command encoder" {
    for (std.meta.tags(Arch)) |arch| {
        const limit = arch.maxSlmPerWorkgroup();
        try std.testing.expectEqual(0, arch.alignSlmBytes(0));
        try std.testing.expectEqual(KiB, arch.alignSlmBytes(1));
        try std.testing.expectEqual(null, arch.floorSlmBytes(KiB - 1));
        try std.testing.expectEqual(KiB, arch.floorSlmBytes(KiB));
        try std.testing.expectEqual(limit, arch.alignSlmBytes(limit));
        try std.testing.expectEqual(null, arch.alignSlmBytes(limit + 1));
        try std.testing.expectEqual(limit, arch.floorSlmBytes(std.math.maxInt(u32)));
    }
    // Power-of-two encoder (Xe LP / HPG / LPG / LPG+).
    try std.testing.expectEqual(32 * KiB, Arch.dg2.alignSlmBytes(16 * KiB + 1));
    try std.testing.expectEqual(16 * KiB, Arch.dg2.floorSlmBytes(24 * KiB));
    try std.testing.expectEqual(32 * KiB, Arch.dg2.floorSlmBytes(64 * KiB - 1));
    // Non-power-of-two 24/48/96 KiB steps (Xe HPC / Xe2 / Xe3).
    try std.testing.expectEqual(24 * KiB, Arch.bmg.alignSlmBytes(16 * KiB + 1));
    try std.testing.expectEqual(16 * KiB, Arch.bmg.floorSlmBytes(24 * KiB - 1));
    try std.testing.expectEqual(48 * KiB, Arch.bmg.alignSlmBytes(32 * KiB + 1));
    try std.testing.expectEqual(48 * KiB, Arch.bmg.floorSlmBytes(48 * KiB));
    // Xe3P 1 KiB fine-grain steps (1..16 KiB) and 192/384 KiB ceilings.
    try std.testing.expectEqual(6 * KiB, Arch.nvl_p.alignSlmBytes(5 * KiB + 1));
    try std.testing.expectEqual(15 * KiB, Arch.nvl_p.floorSlmBytes(15 * KiB + 512));
    try std.testing.expectEqual(24 * KiB, Arch.nvl_p.alignSlmBytes(16 * KiB + 1));
    try std.testing.expectEqual(256 * KiB, Arch.cri.alignSlmBytes(192 * KiB + 1));
    try std.testing.expectEqual(256 * KiB, Arch.cri.floorSlmBytes(320 * KiB - 1));
}

test "oneAPI launch dimensions enforce work-group ceiling and 32-bit global ID bounds" {
    const gen12: Capabilities = .{
        .arch = .gen12lp,
        .hasGrf320And448 = false,
        .limits = .{ .xeCoreCount = 6, .slmPerWorkgroup = 64 * KiB },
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
        .hasGrf320And448 = false,
        .limits = .{ .xeCoreCount = 32, .slmPerWorkgroup = 128 * KiB },
    };
    try std.testing.expect(bmg.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 16, 16, 4 } }));
    try std.testing.expect(!bmg.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 1025, 1, 1 } }));
    try std.testing.expect(!bmg.supportsLaunchDimensions(.{ .grid = .{ 1, 1, 1 }, .workgroup = .{ 32, 32, 2 } }));
}

test "oneAPI maxSubgroupsPerXeCore scales by SIMD width and NVL-P stepping" {
    const dg2: Capabilities = .{
        .arch = .dg2,
        .hasGrf320And448 = false,
        .limits = .{ .xeCoreCount = 32, .slmPerWorkgroup = 64 * KiB },
    };
    const bmg: Capabilities = .{
        .arch = .bmg,
        .hasGrf320And448 = false,
        .limits = .{ .xeCoreCount = 32, .slmPerWorkgroup = 128 * KiB },
    };
    try std.testing.expectEqual(@as(?u32, 128), dg2.maxSubgroupsPerXeCore(128));
    try std.testing.expectEqual(@as(?u32, 64), dg2.maxSubgroupsPerXeCore(256));
    try std.testing.expectEqual(@as(?u32, null), dg2.maxSubgroupsPerXeCore(512));
    try std.testing.expectEqual(@as(?u32, 64), bmg.maxSubgroupsPerXeCore(128));
    try std.testing.expectEqual(@as(?u32, 32), bmg.maxSubgroupsPerXeCore(256));
    try std.testing.expectEqual(@as(?u32, null), bmg.maxSubgroupsPerXeCore(512));

    const nvl_a0: Capabilities = .{
        .arch = .nvl_p,
        .hasGrf320And448 = false,
        .limits = .{ .xeCoreCount = 16, .slmPerWorkgroup = 192 * KiB },
    };
    const nvl_b0: Capabilities = .{
        .arch = .nvl_p,
        .hasGrf320And448 = true,
        .limits = .{ .xeCoreCount = 16, .slmPerWorkgroup = 192 * KiB },
    };
    try std.testing.expectEqual(@as(?u32, null), nvl_a0.maxSubgroupsPerXeCore(320));
    try std.testing.expectEqual(@as(?u32, null), nvl_a0.maxSubgroupsPerXeCore(448));
    try std.testing.expectEqual(@as(?u32, 16), nvl_a0.maxSubgroupsPerXeCore(512));
    try std.testing.expectEqual(@as(?u32, 24), nvl_b0.maxSubgroupsPerXeCore(320));
    try std.testing.expectEqual(@as(?u32, 16), nvl_b0.maxSubgroupsPerXeCore(448));
    try std.testing.expectEqual(@as(?u32, 16), nvl_b0.maxSubgroupsPerXeCore(512));
}

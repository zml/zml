const std = @import("std");

const KiB = 1024;
const Capabilities = @This();

architecture: Architecture,
properties: DeviceProperties,
/// Architectural limits restricted by device and PJRT partition properties.
limits: Limits,

pub fn init(architecture: Architecture, properties: DeviceProperties) Capabilities {
    return .{
        .architecture = architecture,
        .properties = properties,
        .limits = properties.restrict(architecture.unrestrictedLimits()),
    };
}

pub fn merge(lhs: Capabilities, rhs: Capabilities) ?Capabilities {
    if (lhs.architecture != rhs.architecture) return null;
    return .init(lhs.architecture, lhs.properties.merge(rhs.properties));
}

pub const Generation = enum {
    xe_hpg,
    xe_hpc,
    xe2_hpg,
    xe_lpg,
    xe_lpg_plus,
    xe2_lpg,
    xe3_lpg,
};

/// Architectural limits. Memory is in bytes, sharedMemory* is SLM and a core is
/// an Xe-core.
pub const Limits = struct {
    subgroupSizes: []const u32,
    /// Vector engine (EU) width, in lanes.
    physicalSimdWidth: u32,
    /// Vector engines (EUs) per Xe-core.
    vectorEnginesPerCore: u32,
    /// The register mode and the compiler can lower it.
    maxWorkgroupSize: u32,
    /// Null when it varies across products of the target (DG2: 96 or 128 KiB).
    sharedMemoryPerCore: ?u32,
    sharedMemoryPerWorkgroup: u32,
    /// General register size. GRFs belong to a hardware thread, which runs a whole
    /// subgroup in SPMD code.
    grfBytes: u32,
    registerModes: []const RegisterMode,

    pub fn supportsSubgroupSize(self: Limits, size: u32) bool {
        return std.mem.indexOfScalar(u32, self.subgroupSizes, size) != null;
    }
};

/// GRF allocation mode, selected when compiling a kernel.
pub const RegisterMode = struct {
    /// GRFs per hardware thread.
    grfCount: u32,
    /// Hardware threads per vector engine in this mode.
    maxThreadsPerVectorEngine: u32,
};

/// Reported by PJRT only: there is no oneAPI driver query.
pub const DeviceProperties = struct {
    /// Xe-cores: XLA reports slices times subslices per slice.
    coreCount: ?u32 = null,
    /// Device cap on Limits.sharedMemoryPerWorkgroup.
    sharedMemoryPerWorkgroupLimit: ?u32 = null,
    globalMemoryBytes: ?u64 = null,

    fn merge(self: DeviceProperties, other: DeviceProperties) DeviceProperties {
        return .{
            .coreCount = if (self.coreCount != null and other.coreCount != null) @min(self.coreCount.?, other.coreCount.?) else null,
            .globalMemoryBytes = if (self.globalMemoryBytes != null and other.globalMemoryBytes != null) @min(self.globalMemoryBytes.?, other.globalMemoryBytes.?) else null,
            // Unknown means unrestricted, so a known restriction is kept.
            .sharedMemoryPerWorkgroupLimit = if (self.sharedMemoryPerWorkgroupLimit != null and other.sharedMemoryPerWorkgroupLimit != null)
                @min(self.sharedMemoryPerWorkgroupLimit.?, other.sharedMemoryPerWorkgroupLimit.?)
            else
                self.sharedMemoryPerWorkgroupLimit orelse other.sharedMemoryPerWorkgroupLimit,
        };
    }

    fn restrict(self: DeviceProperties, architectureLimits: Limits) Limits {
        var result = architectureLimits;
        if (self.sharedMemoryPerWorkgroupLimit) |bytes| result.sharedMemoryPerWorkgroup = @min(result.sharedMemoryPerWorkgroup, bytes);
        return result;
    }
};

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
    tensorInt8,
    /// LSC two-dimensional block loads and stores, including load transforms.
    block2dLoadStore,
};

/// Targets as named by XLA and Intel's compute-runtime.
/// https://github.com/openxla/xla/blob/main/xla/stream_executor/sycl/oneapi_compute_capability.h
/// https://github.com/intel/compute-runtime/blob/master/shared/source/dll/devices/devices_base.inl
/// https://github.com/intel/compute-runtime/blob/master/shared/source/dll/devices/product_config_base.inl
pub const Architecture = enum {
    /// Xe HPG: Arc A-series, Arc Pro A-series, Data Center GPU Flex.
    dg2,
    /// Xe HPC: Data Center GPU Max.
    pvc,
    /// Xe HPC: Data Center GPU Max 1550VG; no XMX.
    pvc_vg,
    /// Xe2 HPG: Arc B570/B580 and Arc Pro B-series.
    bmg,
    /// Xe LPG: Meteor Lake and Arrow Lake U/S; no XMX.
    mtl,
    /// Xe LPG+: Arrow Lake H Arc 130T/140T; has XMX.
    arl_h,
    /// Xe2 LPG: Lunar Lake Arc 130V/140V.
    lnl,
    /// Xe3 LPG: Panther Lake Arc B370/B390.
    ptl,
    /// Xe3 LPG: Wildcat Lake Core Series 3 integrated graphics.
    wcl,

    pub fn generation(self: Architecture) Generation {
        return switch (self) {
            .dg2 => .xe_hpg,
            .pvc, .pvc_vg => .xe_hpc,
            .bmg => .xe2_hpg,
            .mtl => .xe_lpg,
            .arl_h => .xe_lpg_plus,
            .lnl => .xe2_lpg,
            .ptl, .wcl => .xe3_lpg,
        };
    }

    /// From compute-runtime's release capability tables. FP64 follows the product
    /// hw_info tables: it is emulated on DG2.
    /// https://github.com/intel/compute-runtime/tree/master/shared/source/release_helpers/caps
    pub fn supports(self: Architecture, feature: Feature) bool {
        return switch (feature) {
            .fp64 => switch (self) {
                .dg2 => false,
                .pvc, .pvc_vg, .mtl, .arl_h, .bmg, .lnl, .ptl, .wcl => true,
            },
            .bf16Conversion => true,
            .dpas, .tensorFp16, .tensorBf16, .tensorInt8 => switch (self) {
                .mtl, .pvc_vg => false,
                .dg2, .pvc, .arl_h, .bmg, .lnl, .ptl, .wcl => true,
            },
            .dpasw => self == .dg2,
            .block2dLoadStore => switch (self) {
                .dg2, .mtl, .arl_h => false,
                .pvc, .pvc_vg, .bmg, .lnl, .ptl, .wcl => true,
            },
        };
    }

    /// A bare "ARL" is ambiguous: ARL-U/S have MTL graphics, ARL-H has XMX.
    pub fn parse(text: []const u8) ?Architecture {
        inline for (std.meta.tags(Architecture)) |arch| {
            if (std.ascii.eqlIgnoreCase(text, @tagName(arch))) return arch;
        }
        const aliases = .{
            .{ "PVC-VG", Architecture.pvc_vg },
            .{ "DG2-G10", Architecture.dg2 },
            .{ "DG2-G11", Architecture.dg2 },
            .{ "DG2-G12", Architecture.dg2 },
            .{ "BMG-G21", Architecture.bmg },
            .{ "BMG-G31", Architecture.bmg },
            .{ "MTL-H", Architecture.mtl },
            .{ "MTL-U", Architecture.mtl },
            .{ "ARL-U", Architecture.mtl },
            .{ "ARL-S", Architecture.mtl },
            .{ "ARL-H", Architecture.arl_h },
            .{ "LNL-M", Architecture.lnl },
            .{ "PTL-H", Architecture.ptl },
            .{ "PTL-U", Architecture.ptl },
        };
        inline for (aliases) |alias| {
            if (std.ascii.eqlIgnoreCase(text, alias[0])) return alias[1];
        }
        return null;
    }

    /// Level Zero IP version: architecture in bits 31:22, release in bits 21:14.
    /// https://github.com/intel/compute-runtime/blob/master/third_party/aot_config_headers/platforms.h
    pub fn fromIpVersion(ip: u32) ?Architecture {
        return switch (ip >> 14) {
            (12 << 8) | 55, (12 << 8) | 56, (12 << 8) | 57 => .dg2,
            (12 << 8) | 60 => .pvc,
            (12 << 8) | 61 => .pvc_vg,
            (12 << 8) | 70, (12 << 8) | 71 => .mtl,
            (12 << 8) | 74 => .arl_h,
            (20 << 8) | 1, (20 << 8) | 2 => .bmg,
            (20 << 8) | 4 => .lnl,
            (30 << 8) | 0, (30 << 8) | 1 => .ptl,
            (30 << 8) | 3 => .wcl,
            else => null,
        };
    }

    /// Intel PCI device IDs, from compute-runtime's device_ids_configs headers.
    pub fn fromDeviceId(id: u32) ?Architecture {
        return switch (id) {
            0x4F80, 0x4F81, 0x4F82, 0x4F83, 0x4F84, 0x5690, 0x5691, 0x5692, 0x56A0, 0x56A1, 0x56A2, 0x56C0, 0x56C2, 0x56BE, 0x56BF, 0x56AF, 0x4F87, 0x4F88, 0x5693, 0x5694, 0x5695, 0x56A5, 0x56A6, 0x56B0, 0x56B1, 0x56BA, 0x56BB, 0x56BC, 0x56BD, 0x56C1, 0x5696, 0x5697, 0x56A3, 0x56A4, 0x56B2, 0x56B3, 0x4F85, 0x4F86 => .dg2,
            0x0BD0, 0x0BD5, 0x0BD6, 0x0BD7, 0x0BD8, 0x0BD9, 0x0BDA, 0x0BDB, 0x0B69, 0x0B6E => .pvc,
            0x0BD4 => .pvc_vg,
            0xE202, 0xE209, 0xE20B, 0xE20C, 0xE20D, 0xE210, 0xE211, 0xE212, 0xE215, 0xE216, 0xE220, 0xE221, 0xE222, 0xE223 => .bmg,
            0x7D40, 0x7D45, 0x7D67, 0x7D41, 0x7D55, 0x7DD5 => .mtl,
            0x7D51, 0x7DD1 => .arl_h,
            0x6420, 0x64A0, 0x64B0 => .lnl,
            0xB080, 0xB081, 0xB082, 0xB083, 0xB084, 0xB085, 0xB086, 0xB087, 0xB08F, 0xB0A0, 0xB0B0, 0xB090 => .ptl,
            0xFD80, 0xFD81 => .wcl,
            else => null,
        };
    }

    /// Exact product names only: Arc B370/B390 are PTL, not BMG, and the generic
    /// "Intel(R) Arc(TM) Graphics" is shared by several generations.
    pub fn parseDeviceKind(text: []const u8) ?Architecture {
        const name = stripIntelBrand(text);
        const products = .{
            .{ "A770M", Architecture.dg2 },
            .{ "A730M", Architecture.dg2 },
            .{ "A550M", Architecture.dg2 },
            .{ "A370M", Architecture.dg2 },
            .{ "A350M", Architecture.dg2 },
            .{ "A570M", Architecture.dg2 },
            .{ "A530M", Architecture.dg2 },
            .{ "Pro A30M", Architecture.dg2 },
            .{ "Pro A40/A50", Architecture.dg2 },
            .{ "Pro A40", Architecture.dg2 },
            .{ "Pro A50", Architecture.dg2 },
            .{ "Pro A60M", Architecture.dg2 },
            .{ "Pro A60", Architecture.dg2 },
            .{ "A380E", Architecture.dg2 },
            .{ "A310E", Architecture.dg2 },
            .{ "A370E", Architecture.dg2 },
            .{ "A350E", Architecture.dg2 },
            .{ "A750E", Architecture.dg2 },
            .{ "A580E", Architecture.dg2 },
            .{ "A770", Architecture.dg2 },
            .{ "A750", Architecture.dg2 },
            .{ "A580", Architecture.dg2 },
            .{ "A380", Architecture.dg2 },
            .{ "A310 LP", Architecture.dg2 },
            .{ "A760A", Architecture.dg2 },
            .{ "Data Center GPU Flex 170", Architecture.dg2 },
            .{ "Data Center GPU Flex 140", Architecture.dg2 },
            .{ "Data Center GPU Flex 170V", Architecture.dg2 },
            .{ "Data Center GPU Max 1550", Architecture.pvc },
            .{ "Data Center GPU Max 1350", Architecture.pvc },
            .{ "Data Center GPU Max 1100", Architecture.pvc },
            .{ "Data Center GPU Max 1450", Architecture.pvc },
            .{ "Data Center GPU Max 1100C", Architecture.pvc },
            .{ "Data Center GPU Max 1550VG", Architecture.pvc_vg },
            .{ "B580", Architecture.bmg },
            .{ "B570", Architecture.bmg },
            .{ "Pro B60", Architecture.bmg },
            .{ "Pro B50", Architecture.bmg },
            .{ "Pro B65", Architecture.bmg },
            .{ "Pro B70", Architecture.bmg },
            .{ "B390", Architecture.ptl },
            .{ "B370", Architecture.ptl },
            .{ "130V", Architecture.lnl },
            .{ "140V", Architecture.lnl },
            .{ "130T", Architecture.arl_h },
            .{ "140T", Architecture.arl_h },
            .{ "Ponte Vecchio", Architecture.pvc },
            .{ "Battlemage", Architecture.bmg },
            .{ "BMG-G21", Architecture.bmg },
            .{ "BMG-G31", Architecture.bmg },
        };
        inline for (products) |product| {
            if (std.ascii.eqlIgnoreCase(name, product[0])) return product[1];
        }
        return null;
    }

    /// Sources: Intel's occupancy guide for subgroup and core geometry, compute-runtime
    /// for register modes and SLM sizes (shared/source/release_helpers/release_helper/
    /// and shared/source/helpers/gfx_core_helper_{base,xe3_and_later}.inl).
    /// https://www.intel.com/content/www/us/en/docs/oneapi/optimization-guide-gpu/2025-2/thread-mapping-and-gpu-occupancy.html
    fn unrestrictedLimits(self: Architecture) Limits {
        const simd8 = switch (self) {
            .dg2, .mtl, .arl_h => true,
            .pvc, .pvc_vg, .bmg, .lnl, .ptl, .wcl => false,
        };
        const registerModes: []const RegisterMode = switch (self) {
            .dg2, .mtl, .arl_h, .pvc, .pvc_vg, .bmg, .lnl => &.{
                .{ .grfCount = 128, .maxThreadsPerVectorEngine = 8 },
                .{ .grfCount = 256, .maxThreadsPerVectorEngine = 4 },
            },
            .ptl, .wcl => &.{
                .{ .grfCount = 32, .maxThreadsPerVectorEngine = 10 },
                .{ .grfCount = 64, .maxThreadsPerVectorEngine = 10 },
                .{ .grfCount = 96, .maxThreadsPerVectorEngine = 10 },
                .{ .grfCount = 128, .maxThreadsPerVectorEngine = 8 },
                .{ .grfCount = 160, .maxThreadsPerVectorEngine = 6 },
                .{ .grfCount = 192, .maxThreadsPerVectorEngine = 5 },
                .{ .grfCount = 256, .maxThreadsPerVectorEngine = 4 },
            },
        };
        return .{
            .subgroupSizes = if (simd8) &.{ 8, 16, 32 } else &.{ 16, 32 },
            .physicalSimdWidth = if (simd8) 8 else 16,
            .vectorEnginesPerCore = if (simd8) 16 else 8,
            .maxWorkgroupSize = switch (self) {
                .dg2, .mtl, .arl_h, .pvc, .pvc_vg, .bmg, .lnl, .ptl, .wcl => 1024,
            },
            .sharedMemoryPerCore = switch (self) {
                .dg2 => null,
                .mtl => 96 * KiB,
                .arl_h, .pvc, .pvc_vg, .lnl => 128 * KiB,
                .bmg => 160 * KiB,
                .ptl, .wcl => 192 * KiB,
            },
            .sharedMemoryPerWorkgroup = if (simd8) 64 * KiB else 128 * KiB,
            .grfBytes = if (simd8) 32 else 64,
            .registerModes = registerModes,
        };
    }
};

fn stripIntelBrand(text: []const u8) []const u8 {
    var name = text;
    for ([_][]const u8{ "Intel(R) ", "Intel " }) |prefix| {
        if (std.ascii.startsWithIgnoreCase(name, prefix)) {
            name = name[prefix.len..];
            break;
        }
    }
    for ([_][]const u8{ " Graphics", " GPU" }) |suffix| {
        if (std.ascii.endsWithIgnoreCase(name, suffix)) {
            name = name[0 .. name.len - suffix.len];
            break;
        }
    }
    if (std.ascii.startsWithIgnoreCase(name, "Arc(TM) ")) return name[8..];
    if (std.ascii.startsWithIgnoreCase(name, "Arc ")) return name[4..];
    return name;
}

test "Intel product discovery distinguishes discrete and integrated graphics" {
    const cases = .{
        .{ "Intel(R) Arc(TM) Pro A60 Graphics", Architecture.dg2 },
        .{ "Intel Arc Pro A40/A50", Architecture.dg2 },
        .{ "Intel(R) Arc(TM) B390 GPU", Architecture.ptl },
        .{ "Intel Arc B370", Architecture.ptl },
        .{ "Intel(R) Arc(TM) B580 Graphics", Architecture.bmg },
        .{ "Intel Arc Pro B70", Architecture.bmg },
        .{ "Intel Arc 140V", Architecture.lnl },
        .{ "Intel Arc 130T", Architecture.arl_h },
        .{ "Intel Data Center GPU Max 1550VG", Architecture.pvc_vg },
    };
    inline for (cases) |case| try std.testing.expectEqual(case[1], Architecture.parseDeviceKind(case[0]));
    for ([_][]const u8{ "Intel(R) Arc(TM) Graphics", "Intel(R) Graphics", "Intel Arc B999 GPU", "Intel Arc Pro A999", "Intel Arc A770junk", "Intel Arc B580 engineering sample" }) |name| {
        try std.testing.expectEqual(null, Architecture.parseDeviceKind(name));
    }
    try std.testing.expectEqual(null, Architecture.parse("unknown"));
    try std.testing.expectEqual(null, Architecture.parse("ARL"));
    try std.testing.expectEqual(Architecture.mtl, Architecture.parse("ARL-S"));
    try std.testing.expectEqual(Architecture.arl_h, Architecture.parse("ARL-H"));
    try std.testing.expectEqual(Architecture.pvc_vg, Architecture.parse("PVC-VG"));
}

test "Intel hardware identifiers preserve architecture and release boundaries" {
    const cases = .{
        .{ 0x56B3, 0x030dc008, Architecture.dg2 },
        .{ 0x0BD5, 0x030f0007, Architecture.pvc },
        .{ 0x0BD4, 0x030f4007, Architecture.pvc_vg },
        .{ 0xE223, 0x05008000, Architecture.bmg },
        .{ 0x7D55, 0x0311c004, Architecture.mtl },
        .{ 0x7D51, 0x03128004, Architecture.arl_h },
        .{ 0x64A0, 0x05010004, Architecture.lnl },
        .{ 0xB080, 0x07800004, Architecture.ptl },
        .{ 0xFD80, 0x0780c001, Architecture.wcl },
    };
    var covered: std.EnumSet(Architecture) = .empty;
    inline for (cases) |case| {
        covered.insert(case[2]);
        try std.testing.expectEqual(case[2], Architecture.fromDeviceId(case[0]));
        try std.testing.expectEqual(case[2], Architecture.fromIpVersion(case[1]));
    }
    for (std.meta.tags(Architecture)) |target| try std.testing.expect(covered.contains(target));
    try std.testing.expectEqual(Architecture.mtl, Architecture.fromDeviceId(0x7D67));
    try std.testing.expectEqual(null, Architecture.fromDeviceId(0xB088));
    try std.testing.expectEqual(null, Architecture.fromIpVersion(0x0500c000));
    try std.testing.expectEqual(null, Architecture.fromIpVersion(0xffffffff));
}

test "Intel property merges preserve restrictions and unknown capacities" {
    const a: Capabilities = .init(.pvc, .{
        .coreCount = 64,
        .sharedMemoryPerWorkgroupLimit = 96 * KiB,
        .globalMemoryBytes = 64 * 1024 * 1024 * 1024,
    });
    const b: Capabilities = .init(.pvc, .{
        .coreCount = 32,
        .sharedMemoryPerWorkgroupLimit = 64 * KiB,
        .globalMemoryBytes = 32 * 1024 * 1024 * 1024,
    });
    const unknown: Capabilities = .init(.pvc, .{});
    const common = merge(a, b).?;
    try std.testing.expectEqual(32, common.properties.coreCount);
    try std.testing.expectEqual(32 * 1024 * 1024 * 1024, common.properties.globalMemoryBytes);
    try std.testing.expectEqual(64 * KiB, common.limits.sharedMemoryPerWorkgroup);
    try std.testing.expectEqualDeep(common, merge(b, a).?);
    try std.testing.expectEqualDeep(a.merge(unknown).?.merge(b).?, a.merge(unknown.merge(b).?).?);
    const partial = merge(common, unknown).?;
    try std.testing.expectEqual(null, partial.properties.coreCount);
    try std.testing.expectEqual(null, partial.properties.globalMemoryBytes);
    try std.testing.expectEqual(64 * KiB, partial.limits.sharedMemoryPerWorkgroup);
    const excessive: Capabilities = .init(.pvc, .{ .sharedMemoryPerWorkgroupLimit = 256 * KiB });
    try std.testing.expectEqual(128 * KiB, excessive.limits.sharedMemoryPerWorkgroup);
    const zero: Capabilities = .init(.pvc, .{ .sharedMemoryPerWorkgroupLimit = 0 });
    try std.testing.expectEqual(0, zero.limits.sharedMemoryPerWorkgroup);
    try std.testing.expectEqual(null, merge(a, .init(.bmg, .{})));
    try std.testing.expectEqual(null, merge(a, .init(.pvc_vg, .{})));
}

const std = @import("std");
const builtin = @import("builtin");

const collector = @import("collector.zig");
pub const Collector = collector.Collector;
pub const Platform = collector.Platform;
pub const ProcessList = collector.ProcessList;

pub const Host = switch (builtin.os.tag) {
    .linux => @import("host/linux.zig").Host,
    .macos => @import("host/macos.zig").Host,
    else => @compileError("zml-smi runs on Linux and macOS"),
};

pub const sysfs = @import("sysfs.zig");
pub const hwmon = @import("hwmon.zig");
pub const pci = @import("pci.zig");
pub const fdinfo = @import("fdinfo.zig");
pub const procfs = @import("procfs.zig");
pub const dynlib = @import("dynlib.zig");
pub const sandbox = @import("sandbox.zig");
pub const DoubleBuffer = @import("double_buffer.zig").DoubleBuffer;

pub const csv = @import("csv.zig");
pub const json = @import("json.zig");
pub const prometheus = @import("prometheus.zig");
pub const http = @import("http.zig");

pub const Target = enum { cuda, rocm, oneapi, neuron, tpu, furiosa, metal, synapse };

pub const Device = struct {
    remote: bool = false,
    name: ?[]const u8 = null,
    info: Info,

    pub const Info = union(Target) {
        cuda: struct { driver_version: ?[]const u8 = null, cuda_version: ?[]const u8 = null },
        rocm: struct { driver_version: ?[]const u8 = null },
        oneapi: struct { driver_version: ?[]const u8 = null },
        neuron: struct { driver_version: ?[]const u8 = null },
        tpu: struct {},
        furiosa: struct { driver_version: ?[]const u8 = null, firmware_version: ?[]const u8 = null },
        metal: struct { driver_version: ?[]const u8 = null },
        synapse: struct { driver_version: ?[]const u8 = null, module_id: ?[]const u8 = null },
    };
};

pub const Sample = union(Target) {
    cuda: Gpu,
    rocm: Gpu,
    oneapi: Gpu,
    neuron: Neuron,
    tpu: Tpu,
    furiosa: Furiosa,
    metal: Metal,
    synapse: Synapse,

    pub fn init(target: Target) Sample {
        return switch (target) {
            inline else => |tag| @unionInit(Sample, @tagName(tag), .{}),
        };
    }

    /// Every GPU target. CSV columns and JSON keys follow the field order.
    pub const Gpu = struct {
        // Utilization
        util_percent: ?u64 = null,
        encoder_util_percent: ?u64 = null,
        decoder_util_percent: ?u64 = null,

        // Power & thermal
        power_mw: ?u64 = null,
        power_limit_mw: ?u64 = null,
        /// Degrees Celsius.
        temperature: ?u64 = null,
        fan_speed_percent: ?u64 = null,

        // Clocks
        clock_graphics_mhz: ?u64 = null,
        clock_sm_mhz: ?u64 = null,
        clock_soc_mhz: ?u64 = null,
        clock_mem_mhz: ?u64 = null,
        clock_graphics_max_mhz: ?u64 = null,
        clock_mem_max_mhz: ?u64 = null,

        // Memory
        mem_used_bytes: ?u64 = null,
        mem_total_bytes: ?u64 = null,
        /// Bits.
        mem_bus_width: ?u64 = null,

        // PCIe
        pcie_tx_kbps: ?u64 = null,
        pcie_rx_kbps: ?u64 = null,
        pcie_bandwidth_mbps: ?u64 = null,
        pcie_link_gen: ?u64 = null,
        pcie_link_width: ?u64 = null,
    };

    pub const Neuron = struct {
        util_percent: ?u64 = null,
        mem_used_bytes: ?u64 = null,
        mem_total_bytes: ?u64 = null,

        // Per-core HBM breakdown (bytes)
        nc_tensors: ?u64 = null,
        nc_constants: ?u64 = null,
        nc_model_code: ?u64 = null,
        nc_shared_scratchpad: ?u64 = null,
        nc_nonshared_scratchpad: ?u64 = null,
        nc_runtime: ?u64 = null,
        nc_driver: ?u64 = null,
        nc_dma_rings: ?u64 = null,
        nc_collectives: ?u64 = null,
        nc_notifications: ?u64 = null,
        nc_uncategorized: ?u64 = null,
    };

    pub const Tpu = struct {
        util_percent: ?u64 = null,
        mem_used_bytes: ?u64 = null,
        mem_total_bytes: ?u64 = null,
    };

    pub const Furiosa = struct {
        // Utilization & memory
        util_percent: ?u64 = null,
        mem_used_bytes: ?u64 = null,
        mem_total_bytes: ?u64 = null,

        // Power & thermal
        power_mw: ?u64 = null,
        power_limit_mw: ?u64 = null,
        temperature: ?u64 = null,
        ambient_temperature: ?u64 = null,

        // Clocks & PCIe
        clock_core_mhz: ?u64 = null,
        pcie_bandwidth_mbps: ?u64 = null,
        pcie_link_gen: ?u64 = null,
        pcie_link_width: ?u64 = null,

        // State
        /// Power and frequency scaling policy.
        governor: ?Governor = null,
        liveness: ?Liveness = null,
        /// A bitmask whose bits are `ThrottleReason`s.
        throttle_reasons: ?u64 = null,

        pub const Governor = enum(u64) { performance, powersave };
        pub const Liveness = enum(u64) { unknown, alive };
        pub const ThrottleReason = enum(u6) { idle, thermal_slowdown, app_power_cap, app_clock_cap, hw_clock_cap, hw_bus_limit, hw_power_cap, gov_clock_cap, other };
    };

    pub const Metal = struct {
        // Utilization & memory
        util_percent: ?u64 = null,
        mem_used_bytes: ?u64 = null,
        mem_total_bytes: ?u64 = null,

        // Power & thermal
        power_mw: ?u64 = null,
        ane_power_mw: ?u64 = null,
        cpu_power_mw: ?u64 = null,
        system_power_mw: ?u64 = null,
        /// Degrees Celsius, of the hottest GPU sensor.
        temperature: ?u64 = null,
        fan_speed_percent: ?u64 = null,

        // Clocks
        clock_graphics_mhz: ?u64 = null,
        clock_graphics_max_mhz: ?u64 = null,
    };

    pub const Synapse = struct {
        // Utilization & memory
        util_percent: ?u64 = null,
        mem_used_bytes: ?u64 = null,
        mem_total_bytes: ?u64 = null,

        // Power & thermal
        power_mw: ?u64 = null,
        power_limit_mw: ?u64 = null,
        /// Degrees Celsius.
        temperature: ?u64 = null,
        temperature_hbm: ?u64 = null,
        temperature_board: ?u64 = null,

        // Clocks
        clock_soc_mhz: ?u64 = null,
        clock_soc_max_mhz: ?u64 = null,
        clock_mme_mhz: ?u64 = null,
        clock_mme_max_mhz: ?u64 = null,
        clock_tpc_mhz: ?u64 = null,
        clock_tpc_max_mhz: ?u64 = null,
        clock_ic_mhz: ?u64 = null,
        clock_ic_max_mhz: ?u64 = null,

        // PCIe
        pcie_tx_kbps: ?u64 = null,
        pcie_rx_kbps: ?u64 = null,
        pcie_bandwidth_mbps: ?u64 = null,
        pcie_link_gen: ?u64 = null,
        pcie_link_width: ?u64 = null,
    };
};

// JSON and CSV flatten `Device`, `Device.Info`, and `Sample` into one namespace per target.
// so let's make sure no fields are duplicated
comptime {
    for (std.meta.tags(Target)) |target| {
        const Info = @FieldType(Device.Info, @tagName(target));
        const Metrics = @FieldType(Sample, @tagName(target));

        for (@typeInfo(Device).@"struct".field_names) |f| {
            if (@hasField(Info, f) or @hasField(Metrics, f))
                @compileError("duplicate device field: " ++ f);
        }

        for (@typeInfo(Info).@"struct".field_names) |f| {
            if (@hasField(Metrics, f))
                @compileError("duplicate info/sample field: " ++ f);
        }
    }
}

pub const HostData = struct {
    hostname: ?[]const u8 = null,
    kernel: ?[]const u8 = null,
    cpu_name: ?[]const u8 = null,
    cpu_cores: ?u64 = null,
    mem_total_kib: ?u64 = null,
    mem_available_kib: ?u64 = null,
    load_1: ?f32 = null,
    load_5: ?f32 = null,
    load_15: ?f32 = null,
    uptime_seconds: ?u64 = null,
};

pub const ProcessInfo = struct {
    pid: u32 = 0,
    /// The global index of the device, once the collector has the row. Null when the platform cannot
    /// tell which device the process uses.
    device_idx: ?u16 = null,
    dev_util_percent: ?u16 = null,
    dev_mem_kib: ?u64 = null,
    uid: u32 = 0,
    username: []const u8 = "",
    comm: []const u8 = "",
    /// Tenths of a percent of every CPU.
    cpu_percent: u16 = 0,
    rss_kib: u64 = 0,
    remote: bool = false,
};

test {
    _ = collector;
    _ = @import("double_buffer.zig");
    _ = csv;
    _ = fdinfo;
    _ = hwmon;
    _ = pci;
    _ = procfs;
    _ = prometheus;
    _ = sysfs;
    _ = Host;
}

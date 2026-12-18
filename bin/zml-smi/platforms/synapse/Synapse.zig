//! Intel Gaudi (Habana Synapse) accelerators, through HLML (`libhlml.so`) and sysfs.
const std = @import("std");
const smi = @import("zml-smi");
const hlml = @import("hlml.zig");

const Synapse = @This();

// HLML temperature (~60ms) and PCIe throughput (~25ms) queries serialize inside
// libhlml.so. Poll secondary sensors on tick 0 and every 4th tick thereafter so
// static/CSV/JSON modes always get full data while --top stays responsive.
const slow_every: u8 = 4;
const habana = 0x1da3;

platform: smi.Platform,
io: std.Io,
api: hlml.Api,
hpus: []Hpu,
tick: u8 = 0,
own_init: bool,

const vtable: smi.Platform.VTable = .{ .poll = poll, .processes = processes, .deinit = deinit };

pub fn detect(io: std.Io) bool {
    if (smi.sysfs.Dir.open(io, "/sys/class/accel")) |accel| {
        defer accel.close();

        var it = accel.iterate();
        while (it.next(io) catch null) |entry| {
            const minor = accelNode(entry.name) orelse continue;
            var path: [32]u8 = undefined;
            const dir = accel.openDir(std.fmt.bufPrint(&path, "accel{d}/device", .{minor}) catch continue) catch continue;
            defer dir.close();
            if ((dir.int(u16, "vendor") catch 0) == habana) return true;
        }
    } else |_| {}

    return smi.sysfs.exists(io, "/dev/hl0");
}

pub fn init(arena: std.mem.Allocator, _: std.mem.Allocator, io: std.Io) !Synapse {
    const api = try smi.dynlib.open(hlml.Api, &.{ "libhlml.so", "/usr/lib/habanalabs/libhlml.so" });
    const init_status = api.hlml_init();
    if (init_status != .error_already_initialized) try hlml.check(init_status);
    const own_init = init_status == .success;
    errdefer if (own_init) {
        if (api.hlml_shutdown) |shutdown| _ = shutdown();
    };

    const driver_version = readDriverVersion(arena, &api);

    var count: c_uint = 0;
    try hlml.check(api.hlml_device_get_count(&count));

    var hpus: std.ArrayList(Hpu) = try .initCapacity(arena, count);
    errdefer for (hpus.items) |hpu| {
        if (hpu.pci) |dir| dir.close();
    };
    var devices: std.ArrayList(smi.Device) = try .initCapacity(arena, count);

    for (0..count) |index| {
        var handle: hlml.Handle = undefined;
        if (!hlml.ok(api.hlml_device_get_handle_by_index(@intCast(index), &handle))) continue;

        const minor: ?u32 = if (api.hlml_device_get_minor_number) |get_minor| blk: {
            var value: c_uint = 0;
            break :blk if (hlml.ok(get_minor(handle, &value))) @intCast(value) else null;
        } else null;

        const pci = openPci(io, &api, handle, minor);
        errdefer if (pci) |dir| dir.close();

        const module_id: ?[]const u8 = if (api.hlml_device_get_module_id) |get_mod| blk: {
            var value: c_uint = 0;
            break :blk if (hlml.ok(get_mod(handle, &value))) try std.fmt.allocPrint(arena, "{d}", .{value}) else null;
        } else null;

        const name = try readName(arena, &api, handle, pci);

        hpus.appendAssumeCapacity(.{
            .handle = handle,
            .minor = minor,
            .pci = pci,
            .clock_soc_max_mhz = readMaxClock(&api, handle, .soc),
            .clock_mme_max_mhz = readMaxClock(&api, handle, .mme),
            .clock_tpc_max_mhz = readMaxClock(&api, handle, .tpc),
            .clock_ic_max_mhz = readMaxClock(&api, handle, .ic),
        });
        devices.appendAssumeCapacity(.{
            .name = name,
            .info = .{ .synapse = .{ .driver_version = driver_version, .module_id = module_id } },
        });
    }

    return .{
        .platform = .{ .devices = devices.items, .vtable = &vtable },
        .io = io,
        .api = api,
        .hpus = hpus.items,
        .own_init = own_init,
    };
}

fn poll(platform: *smi.Platform, _: std.mem.Allocator, samples: []smi.Sample) void {
    const self: *Synapse = @alignCast(@fieldParentPtr("platform", platform));
    const api = &self.api;
    const slow = self.tick % slow_every == 0;
    self.tick +%= 1;

    for (self.hpus, samples) |*hpu, *sample| {
        const fields = &sample.synapse;
        const handle = hpu.handle;

        var util: hlml.Utilization = undefined;
        if (hlml.ok(api.hlml_device_get_utilization_rates(handle, &util))) {
            fields.util_percent = @min(@as(u64, util.aip), 100);
        }

        var mem: hlml.Memory = undefined;
        if (hlml.ok(api.hlml_device_get_memory_info(handle, &mem))) {
            fields.mem_used_bytes = @intCast(mem.used);
            fields.mem_total_bytes = @intCast(mem.total);
        }

        var value: c_uint = 0;
        fields.power_mw = if (hlml.ok(api.hlml_device_get_power_usage(handle, &value))) value else null;
        fields.power_limit_mw = if (hlml.ok(api.hlml_device_get_power_management_limit(handle, &value))) value else null;
        fields.temperature = if (hlml.ok(api.hlml_device_get_temperature(handle, .on_aip, &value))) value else null;

        fields.clock_soc_mhz = readClock(api, handle, .soc);
        fields.clock_soc_max_mhz = hpu.clock_soc_max_mhz;
        fields.clock_mme_mhz = readClock(api, handle, .mme);
        fields.clock_mme_max_mhz = hpu.clock_mme_max_mhz;
        fields.clock_tpc_mhz = readClock(api, handle, .tpc);
        fields.clock_tpc_max_mhz = hpu.clock_tpc_max_mhz;
        fields.clock_ic_mhz = readClock(api, handle, .ic);
        fields.clock_ic_max_mhz = hpu.clock_ic_max_mhz;

        if (slow) {
            hpu.temperature_hbm = if (hlml.ok(api.hlml_device_get_temperature(handle, .hbm, &value))) value else null;
            hpu.temperature_board = if (hlml.ok(api.hlml_device_get_temperature(handle, .on_board, &value))) value else null;
            hpu.pcie_tx_kbps = if (api.hlml_device_get_pcie_throughput) |get_tp|
                if (hlml.ok(get_tp(handle, .tx_bytes, &value))) value else null
            else
                null;
            hpu.pcie_rx_kbps = if (api.hlml_device_get_pcie_throughput) |get_tp|
                if (hlml.ok(get_tp(handle, .rx_bytes, &value))) value else null
            else
                null;
            hpu.pcie_link = self.pcieLink(hpu);
        }

        fields.temperature_hbm = hpu.temperature_hbm;
        fields.temperature_board = hpu.temperature_board;
        fields.pcie_tx_kbps = hpu.pcie_tx_kbps;
        fields.pcie_rx_kbps = hpu.pcie_rx_kbps;
        fields.pcie_link_gen = hpu.pcie_link.gen;
        fields.pcie_link_width = hpu.pcie_link.width;
        fields.pcie_bandwidth_mbps = hpu.pcie_link.mbps();
    }
}

fn processes(platform: *smi.Platform, scratch: std.mem.Allocator, samples: []const smi.Sample, out: *smi.ProcessList) smi.ProcessList.Error!void {
    const self: *Synapse = @alignCast(@fieldParentPtr("platform", platform));
    if (self.hpus.len == 0) return;

    var seen: std.AutoHashMapUnmanaged(struct { u32, u16 }, void) = .empty;
    var holders: smi.procfs.FdHolders = .init(self.io, &.{ "/dev/accel/accel", "/dev/hl" });
    defer holders.deinit();

    while (holders.next()) |holder| {
        const minor = parseMinor(holder.rest) orelse continue;
        const device = self.deviceOf(minor) orelse continue;
        if ((try seen.getOrPut(scratch, .{ holder.pid, device })).found_existing) continue;

        const sample = samples[device].synapse;
        try out.append(.{
            .pid = holder.pid,
            .device_idx = device,
            .dev_util_percent = if (sample.util_percent) |util| @intCast(@min(util, 100)) else null,
            .dev_mem_kib = if (sample.mem_used_bytes) |bytes| bytes / 1024 else null,
        });
    }
}

fn deinit(platform: *smi.Platform) void {
    const self: *Synapse = @alignCast(@fieldParentPtr("platform", platform));

    for (self.hpus) |hpu| {
        if (hpu.pci) |dir| dir.close();
    }
    if (self.own_init) {
        if (self.api.hlml_shutdown) |shutdown| _ = shutdown();
    }
}

const Hpu = struct {
    handle: hlml.Handle,
    minor: ?u32,
    pci: ?smi.sysfs.Dir,
    clock_soc_max_mhz: ?u64,
    clock_mme_max_mhz: ?u64,
    clock_tpc_max_mhz: ?u64,
    clock_ic_max_mhz: ?u64,
    temperature_hbm: ?u64 = null,
    temperature_board: ?u64 = null,
    pcie_tx_kbps: ?u64 = null,
    pcie_rx_kbps: ?u64 = null,
    pcie_link: smi.pci.Link = .{},
};

fn readDriverVersion(arena: std.mem.Allocator, api: *const hlml.Api) ?[]const u8 {
    const get_ver = api.hlml_get_driver_version orelse return null;
    var buf: [hlml.version_buf_len]u8 = @splat(0);
    if (!hlml.ok(get_ver(&buf, buf.len - 1))) return null;
    const trimmed = std.mem.trim(u8, std.mem.sliceTo(&buf, 0), &std.ascii.whitespace);
    return if (trimmed.len > 0) arena.dupe(u8, trimmed) catch null else null;
}

fn readName(arena: std.mem.Allocator, api: *const hlml.Api, handle: hlml.Handle, pci: ?smi.sysfs.Dir) !?[]const u8 {
    var buf: [hlml.name_buf_len]u8 = @splat(0);
    if (hlml.ok(api.hlml_device_get_name(handle, &buf, buf.len - 1))) {
        const trimmed = std.mem.trim(u8, std.mem.sliceTo(&buf, 0), &std.ascii.whitespace);
        if (trimmed.len > 0) return try arena.dupe(u8, trimmed);
    }

    if (pci) |dir| {
        var sys_buf: [64]u8 = undefined;
        if (dir.read("device_type", &sys_buf)) |text| {
            if (text.len > 0) return try arena.dupe(u8, text);
        } else |_| {}
    }

    return null;
}

fn openPci(io: std.Io, api: *const hlml.Api, handle: hlml.Handle, minor: ?u32) ?smi.sysfs.Dir {
    if (api.hlml_device_get_pci_info) |get_pci| {
        var info = std.mem.zeroes(hlml.PciInfo);
        if (hlml.ok(get_pci(handle, &info))) {
            const bdf = std.mem.trim(u8, std.mem.sliceTo(&info.bus_id, 0), &std.ascii.whitespace);
            if (bdf.len > 0) {
                var path: [64]u8 = undefined;
                if (std.fmt.bufPrint(&path, "/sys/bus/pci/devices/{s}", .{bdf})) |p| {
                    if (smi.sysfs.Dir.open(io, p)) |dir| return dir else |_| {}
                } else |_| {}
            }
        }
    }

    if (minor) |m| {
        var path: [64]u8 = undefined;
        if (std.fmt.bufPrint(&path, "/sys/class/accel/accel{d}/device", .{m})) |p| {
            if (smi.sysfs.Dir.open(io, p)) |dir| return dir else |_| {}
        } else |_| {}
    }

    return null;
}

fn readClock(api: *const hlml.Api, handle: hlml.Handle, clock_type: hlml.ClockType) ?u64 {
    var mhz: c_uint = 0;
    return if (hlml.ok(api.hlml_device_get_clock_info(handle, clock_type, &mhz))) mhz else null;
}

fn readMaxClock(api: *const hlml.Api, handle: hlml.Handle, clock_type: hlml.ClockType) ?u64 {
    var mhz: c_uint = 0;
    return if (hlml.ok(api.hlml_device_get_max_clock_info(handle, clock_type, &mhz))) mhz else null;
}

fn pcieLink(self: *const Synapse, hpu: *const Hpu) smi.pci.Link {
    var gen: ?u64 = null;
    if (self.api.hlml_device_get_curr_pcie_link_generation) |get_gen| {
        var value: c_uint = 0;
        if (hlml.ok(get_gen(hpu.handle, &value)) and value > 0) gen = value;
    }

    var width: ?u64 = null;
    if (self.api.hlml_device_get_curr_pcie_link_width) |get_width| {
        var value: c_uint = 0;
        if (hlml.ok(get_width(hpu.handle, &value)) and value > 0) width = value;
    }

    if ((gen == null or width == null) and hpu.pci != null) {
        const sys = smi.pci.link(hpu.pci.?, .current);
        gen = gen orelse sys.gen;
        width = width orelse sys.width;
    }

    return .{ .gen = gen, .width = width };
}

fn deviceOf(self: *const Synapse, minor: u32) ?u16 {
    for (self.hpus, 0..) |hpu, i| {
        if (hpu.minor == minor) return @intCast(i);
    }
    return null;
}

fn accelNode(entry: []const u8) ?u32 {
    const suffix = std.mem.cutPrefix(u8, entry, "accel") orelse return null;
    return parseMinor(suffix);
}

/// Parses the trailing compute device minor number after `/dev/accel/accel` or `/dev/hl`.
/// Rejects control nodes (`_controlD0`) and non-numeric suffixes.
fn parseMinor(rest: []const u8) ?u32 {
    if (rest.len == 0 or !std.ascii.isDigit(rest[0])) return null;
    return std.fmt.parseInt(u32, rest, 10) catch null;
}

test "accelNode and parseMinor accept compute devices and reject control/other paths" {
    try std.testing.expectEqual(@as(?u32, 0), accelNode("accel0"));
    try std.testing.expectEqual(@as(?u32, 12), accelNode("accel12"));
    try std.testing.expectEqual(@as(?u32, null), accelNode("accel_controlD0"));
    try std.testing.expectEqual(@as(?u32, null), accelNode("accel"));
    try std.testing.expectEqual(@as(?u32, null), accelNode("renderD128"));

    try std.testing.expectEqual(@as(?u32, 0), parseMinor("0"));
    try std.testing.expectEqual(@as(?u32, 7), parseMinor("7"));
    try std.testing.expectEqual(@as(?u32, null), parseMinor("_controlD0"));
    try std.testing.expectEqual(@as(?u32, null), parseMinor("+0"));
    try std.testing.expectEqual(@as(?u32, null), parseMinor(""));
}

test {
    _ = hlml;
}

const std = @import("std");
const c = @import("c");
const smi = @import("zml-smi");

const Tpu = @This();

const max_devices: usize = c.TPUINFO_MAX_DEVICES;

platform: smi.Platform,
io: std.Io,
memory_ids_per_chip: u32,

const vtable: smi.Platform.VTable = .{ .poll = poll, .processes = processes };

pub fn detect(io: std.Io) bool {
    return smi.sysfs.exists(io, "/dev/accel0") or smi.sysfs.exists(io, "/dev/vfio/0");
}

pub fn init(arena: std.mem.Allocator, _: std.mem.Allocator, io: std.Io) !Tpu {
    const pci = try smi.sysfs.Dir.open(io, "/sys/bus/pci/devices");
    defer pci.close();

    var found: ?Chip = null;
    var count: usize = 0;
    var it = pci.iterate();

    while (try it.next(io)) |entry| {
        // TPU7x exposes each of a chip's two chiplets as a PCI function. Every chip has a function 0.
        if (!std.mem.endsWith(u8, entry.name, ".0")) continue;

        const dir = pci.openDir(entry.name) catch continue;
        defer dir.close();
        if ((dir.int(u16, "vendor") catch 0) != google) continue;
        const device = dir.int(u16, "device") catch continue;
        found = chipOf(device, dir.int(u16, "subsystem_device") catch null) orelse continue;
        count += 1;
    }
    const chip = found orelse return error.TpuUnavailable;

    // One device per chip: libtpu reports metrics per chip and cannot tell TPU7x's chiplets apart.
    const devices = try arena.alloc(smi.Device, count);
    @memset(devices, .{ .name = chip.name, .info = .{ .tpu = .{} } });

    return .{
        .platform = .{ .devices = devices, .vtable = &vtable },
        .io = io,
        .memory_ids_per_chip = chip.memory_ids_per_chip,
    };
}

fn poll(platform: *smi.Platform, _: std.mem.Allocator, samples: []smi.Sample) void {
    const self: *Tpu = @alignCast(@fieldParentPtr("platform", platform));

    const used = query(c_longlong, "tpu.runtime.hbm.memory.usage.bytes", self.memory_ids_per_chip);
    const total = query(c_longlong, "tpu.runtime.hbm.memory.total.bytes", self.memory_ids_per_chip);
    const duty = query(f64, "tpu.runtime.tensorcore.dutycycle.percent", 1);

    for (samples[0..@min(samples.len, max_devices)], 0..) |*sample, id| {
        sample.tpu = .{ .util_percent = duty[id], .mem_used_bytes = used[id], .mem_total_bytes = total[id] };
    }
}

/// Rows have no device: libtpu numbers chips by their place on the board, which neither PCI addresses
/// nor IOMMU groups tell.
fn processes(platform: *smi.Platform, _: std.mem.Allocator, _: []const smi.Sample, out: *smi.ProcessList) smi.ProcessList.Error!void {
    const self: *Tpu = @alignCast(@fieldParentPtr("platform", platform));

    var holders: smi.procfs.FdHolders = .init(self.io, &.{ "/dev/accel", "/dev/vfio/" });
    defer holders.deinit();

    while (holders.next()) |holder| {
        // Skips `/dev/vfio/vfio`, which is not a device.
        _ = std.fmt.parseInt(u32, holder.rest, 10) catch continue;

        for (out.rows.items) |row| {
            if (row.pid == holder.pid) break;
        } else try out.append(.{ .pid = holder.pid, .device_idx = null });
    }
}

const address = "localhost:8431";
const google = 0x1ae0;

const Chip = struct {
    device: u16,
    subsystem: ?u16 = null,
    name: []const u8,
    /// v2 and v3 report memory per core, under ids 2N and 2N+1 for chip N (tpu_info/metrics.py
    /// get_chip_usage). Every other metric id is a chip.
    memory_ids_per_chip: u32 = 1,
};

/// From tpu_info/device.py in cloud-accelerator-diagnostics (c94f463).
const chips = [_]Chip{
    .{ .device = 0x0027, .subsystem = 0x004e, .name = "TPU v2", .memory_ids_per_chip = 2 },
    .{ .device = 0x0027, .subsystem = 0x004f, .name = "TPU v3", .memory_ids_per_chip = 2 },
    .{ .device = 0x005e, .name = "TPU v4" },
    .{ .device = 0x0063, .name = "TPU v5e" },
    .{ .device = 0x0062, .name = "TPU v5p" },
    .{ .device = 0x006f, .name = "TPU v6e" },
    .{ .device = 0x0076, .name = "TPU7x" },
};

fn chipOf(device: u16, subsystem: ?u16) ?Chip {
    for (chips) |chip| {
        if (chip.device == device and (chip.subsystem == null or chip.subsystem == subsystem)) return chip;
    }
    return null;
}

fn query(comptime T: type, metric: [:0]const u8, ids_per_chip: u32) [max_devices]?u64 {
    var ids: [max_devices]c_longlong = undefined;
    var values: [max_devices]T = undefined;

    const count = switch (T) {
        c_longlong => c.tpu_query_int(address, metric, &ids, &values, max_devices),
        f64 => c.tpu_query_double(address, metric, &ids, &values, max_devices),
        else => @compileError("a metric is an int or a double"),
    };
    const n = std.math.cast(usize, count) orelse 0;

    return byChip(T, ids[0..n], values[0..n], ids_per_chip);
}

/// libtpu reports an id once per process using it: once for a whole chip, or once per chiplet when
/// each chiplet has its own process. Memory adds up across them and duty cycle averages.
fn byChip(comptime T: type, ids: []const c_longlong, values: []const T, ids_per_chip: u32) [max_devices]?u64 {
    var sums: [max_devices]T = @splat(0);
    var counts: [max_devices]u32 = @splat(0);

    for (ids, values) |id, value| {
        const chip = (std.math.cast(usize, id) orelse continue) / ids_per_chip;
        if (chip >= max_devices) continue;

        sums[chip] += value;
        counts[chip] += 1;
    }

    var out: [max_devices]?u64 = @splat(null);
    for (&out, sums, counts) |*chip, sum, count| {
        if (count == 0) continue;

        chip.* = switch (T) {
            c_longlong => std.math.cast(u64, sum),
            f64 => if (std.math.isFinite(sum)) std.math.lossyCast(u64, @round(sum / @as(f64, @floatFromInt(count)))) else null,
            else => @compileError("a metric is an int or a double"),
        };
    }

    return out;
}

test chipOf {
    try std.testing.expectEqualStrings("TPU v3", chipOf(0x0027, 0x004f).?.name);
    try std.testing.expectEqualStrings("TPU v5e", chipOf(0x0063, 0x0001).?.name);
    try std.testing.expect(chipOf(0x0027, null) == null);
    try std.testing.expect(chipOf(0x0001, null) == null);
}

test byChip {
    const used = byChip(c_longlong, &.{ 1, 0, -1, 64, 2, 2 }, &.{ 2048, -5, 7, 7, 100, 50 }, 1);
    try std.testing.expectEqual(2048, used[1]);
    try std.testing.expectEqual(null, used[0]);
    try std.testing.expectEqual(150, used[2]);
    const duty = byChip(f64, &.{ 0, 1, 2, 2 }, &.{ 12.5, std.math.nan(f64), 10, 20 }, 1);
    try std.testing.expectEqual(13, duty[0]);
    try std.testing.expectEqual(null, duty[1]);
    try std.testing.expectEqual(15, duty[2]);
}

test "byChip adds up the two cores of a v3 chip" {
    const used = byChip(c_longlong, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, &.{ 0, 1, 2, 3, 4, 5, 6, 7 }, 2);
    try std.testing.expectEqualSlices(?u64, &.{ 1, 5, 9, 13, null }, used[0..5]);
}

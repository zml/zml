const std = @import("std");

const c = @import("c");
const max_devices: usize = c.TPUINFO_MAX_DEVICES;
const smi = @import("zml-smi");

const Tpu = @This();

platform: smi.Platform,
io: std.Io,
/// The chip behind each `/dev/vfio/<group>`, one per PCI function.
vfio: std.AutoHashMapUnmanaged(u32, usize),

const vtable: smi.Platform.VTable = .{ .poll = poll, .processes = processes };

pub fn detect(io: std.Io) bool {
    return smi.sysfs.exists(io, "/dev/accel0") or smi.sysfs.exists(io, "/dev/vfio/0");
}

pub fn init(arena: std.mem.Allocator, _: std.mem.Allocator, io: std.Io) !Tpu {
    const pci = try smi.sysfs.Dir.open(io, "/sys/bus/pci/devices");
    defer pci.close();

    var found: ?Chip = null;
    var functions: std.ArrayList(Function) = .empty;
    var it = pci.iterate();

    while (try it.next(io)) |entry| {
        const dir = pci.openDir(entry.name) catch continue;
        defer dir.close();
        if ((dir.int(u16, "vendor") catch 0) != google) continue;
        const device = dir.int(u16, "device") catch continue;
        found = chipOf(device, dir.int(u16, "subsystem_device") catch null) orelse continue;

        // A chip is a PCI slot: TPU7x exposes each of its chiplets as a function of that slot.
        const slot = smi.pci.slot(entry.name) orelse continue;
        try functions.append(arena, .{ .slot = try arena.dupe(u8, slot), .group = smi.pci.iommuGroup(dir) });
    }
    const chip = found orelse return error.TpuUnavailable;

    const slots = try chipSlots(arena, functions.items, chip.slots);
    var vfio: std.AutoHashMapUnmanaged(u32, usize) = .empty;
    for (functions.items) |function| {
        try vfio.put(arena, function.group orelse continue, slots.getIndex(function.slot).?);
    }

    // One device per chip: libtpu reports metrics per chip and cannot tell TPU7x's chiplets apart.
    const devices = try arena.alloc(smi.Device, slots.count());
    @memset(devices, .{ .name = chip.name, .info = .{ .tpu = .{} } });

    return .{
        .platform = .{ .devices = devices, .vtable = &vtable },
        .io = io,
        .vfio = vfio,
    };
}

fn poll(_: *smi.Platform, _: std.mem.Allocator, samples: []smi.Sample) void {
    const used = query(c_longlong, "tpu.runtime.hbm.memory.usage.bytes");
    const total = query(c_longlong, "tpu.runtime.hbm.memory.total.bytes");
    const duty = query(f64, "tpu.runtime.tensorcore.dutycycle.percent");

    for (samples[0..@min(samples.len, max_devices)], 0..) |*sample, id| {
        sample.tpu = .{ .util_percent = duty[id], .mem_used_bytes = used[id], .mem_total_bytes = total[id] };
    }
}

fn processes(platform: *smi.Platform, _: std.mem.Allocator, samples: []const smi.Sample, out: *smi.ProcessList) smi.ProcessList.Error!void {
    const self: *Tpu = @alignCast(@fieldParentPtr("platform", platform));

    var holders: smi.procfs.FdHolders = .init(self.io, &.{"/dev/"});
    defer holders.deinit();

    while (holders.next()) |holder| {
        if (std.mem.cutPrefix(u8, holder.rest, "vfio/")) |node| {
            const group = std.fmt.parseInt(u32, node, 10) catch continue;
            if (self.vfio.get(group)) |chip| try addHolder(out, samples, holder.pid, chip);
        } else if (std.mem.cutPrefix(u8, holder.rest, "accel")) |node| {
            // `/dev/accel<N>` is chip N (tpu_info/device.py chip_path).
            try addHolder(out, samples, holder.pid, std.fmt.parseInt(usize, node, 10) catch continue);
        }
    }
}

/// A TPU PCI function and its IOMMU group, which names its `/dev/vfio/<group>`.
const Function = struct { slot: []const u8, group: ?u32 };

/// Returns the host's chip slots in libtpu's chip order. A host with exactly the chip's `known`
/// slots uses that order. Otherwise chips follow their IOMMU groups, i.e. `/dev/vfio/<N>` is chip N
/// (tpu_info/device.py chip_path).
fn chipSlots(arena: std.mem.Allocator, functions: []Function, known: []const []const u8) !std.StringArrayHashMapUnmanaged(void) {
    std.mem.sort(Function, functions, {}, struct {
        fn lessThan(_: void, a: Function, b: Function) bool {
            return (a.group orelse std.math.maxInt(u32)) < (b.group orelse std.math.maxInt(u32));
        }
    }.lessThan);

    var slots: std.StringArrayHashMapUnmanaged(void) = .empty;
    for (functions) |function| try slots.put(arena, function.slot, {});

    const matches = slots.count() == known.len and for (known) |slot| {
        if (!slots.contains(slot)) break false;
    } else true;
    if (!matches) return slots;

    slots.clearRetainingCapacity();
    for (known) |slot| try slots.put(arena, slot, {});
    return slots;
}

const address = "localhost:8431";
const google = 0x1ae0;

const Chip = struct {
    device: u16,
    subsystem: ?u16 = null,
    name: []const u8,
    devices_per_chip: u32,
    /// A full host's slots in libtpu's chip order, when it follows neither PCI addresses nor IOMMU
    /// groups.
    slots: []const []const u8 = &.{},
};

/// From tpu_info/device.py in cloud-accelerator-diagnostics (c94f463).
const chips = [_]Chip{
    .{ .device = 0x0027, .subsystem = 0x004e, .name = "TPU v2", .devices_per_chip = 2 },
    .{ .device = 0x0027, .subsystem = 0x004f, .name = "TPU v3", .devices_per_chip = 2 },
    .{ .device = 0x005e, .name = "TPU v4", .devices_per_chip = 1 },
    .{ .device = 0x0063, .name = "TPU v5e", .devices_per_chip = 1 },
    .{ .device = 0x0062, .name = "TPU v5p", .devices_per_chip = 1 },
    .{ .device = 0x006f, .name = "TPU v6e", .devices_per_chip = 1 },
    // libtpu numbers a tpu7x-8 host's chips by their position in its 2x2 topology, as its logs and
    // per-process metric ports show.
    .{ .device = 0x0076, .name = "TPU7x", .devices_per_chip = 2, .slots = &.{ "0000:00:03", "0000:c0:02", "0000:00:04", "0000:c0:00" } },
};

fn chipOf(device: u16, subsystem: ?u16) ?Chip {
    for (chips) |chip| {
        if (chip.device == device and (chip.subsystem == null or chip.subsystem == subsystem)) return chip;
    }
    return null;
}

fn query(comptime T: type, metric: [:0]const u8) [max_devices]?u64 {
    var ids: [max_devices]c_longlong = undefined;
    var values: [max_devices]T = undefined;

    const count = switch (T) {
        c_longlong => c.tpu_query_int(address, metric, &ids, &values, max_devices),
        f64 => c.tpu_query_double(address, metric, &ids, &values, max_devices),
        else => @compileError("a metric is an int or a double"),
    };
    const n = std.math.cast(usize, count) orelse 0;

    return byId(T, ids[0..n], values[0..n]);
}

/// libtpu reports an id once per process using it: once for a whole chip, or once per chiplet when
/// each chiplet has its own process. Memory adds up across them and duty cycle averages.
fn byId(comptime T: type, ids: []const c_longlong, values: []const T) [max_devices]?u64 {
    var sums: [max_devices]T = @splat(0);
    var counts: [max_devices]u32 = @splat(0);

    for (ids, values) |id, value| {
        const index = std.math.cast(usize, id) orelse continue;
        if (index >= max_devices) continue;

        sums[index] += value;
        counts[index] += 1;
    }

    var out: [max_devices]?u64 = @splat(null);
    for (&out, sums, counts) |*slot, sum, count| {
        if (count == 0) continue;

        slot.* = switch (T) {
            c_longlong => std.math.cast(u64, sum),
            f64 => if (std.math.isFinite(sum)) std.math.lossyCast(u64, @round(sum / @as(f64, @floatFromInt(count)))) else null,
            else => @compileError("a metric is an int or a double"),
        };
    }

    return out;
}

fn addHolder(out: *smi.ProcessList, samples: []const smi.Sample, pid: u32, device: usize) !void {
    if (device >= samples.len) return;

    for (out.rows.items) |row| {
        if (row.pid == pid and row.device_idx == device) return;
    }

    const tpu = samples[device].tpu;
    try out.append(.{
        .pid = pid,
        .device_idx = @intCast(device),
        .dev_util_percent = if (tpu.util_percent) |percent| std.math.cast(u16, percent) else null,
        .dev_mem_kib = if (tpu.mem_used_bytes) |bytes| bytes / 1024 else null,
    });
}

test chipOf {
    try std.testing.expectEqualStrings("TPU v3", chipOf(0x0027, 0x004f).?.name);
    try std.testing.expectEqualStrings("TPU v5e", chipOf(0x0063, 0x0001).?.name);
    try std.testing.expect(chipOf(0x0027, null) == null);
    try std.testing.expect(chipOf(0x0001, null) == null);
}

test byId {
    const used = byId(c_longlong, &.{ 1, 0, -1, 64, 2, 2 }, &.{ 2048, -5, 7, 7, 100, 50 });
    try std.testing.expectEqual(2048, used[1]);
    try std.testing.expectEqual(null, used[0]);
    try std.testing.expectEqual(150, used[2]);
    const duty = byId(f64, &.{ 0, 1, 2, 2 }, &.{ 12.5, std.math.nan(f64), 10, 20 });
    try std.testing.expectEqual(13, duty[0]);
    try std.testing.expectEqual(null, duty[1]);
    try std.testing.expectEqual(15, duty[2]);
}

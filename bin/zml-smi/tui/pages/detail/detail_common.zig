const std = @import("std");
const vaxis = @import("vaxis");
const vxfw = vaxis.vxfw;
const smi = @import("zml-smi");
const data = @import("../../data.zig");
const theme = @import("../../theme.zig");
const utils = @import("../../lib/utils.zig");
const ui = @import("../../lib/ui.zig");
const compose = @import("../../lib/compose.zig");
const Chart = @import("../../widgets/chart.zig");
const ColumnLayout = @import("../../widgets/column_layout.zig");

pub fn headerText(arena: std.mem.Allocator, id: u16, device: smi.Device) std.mem.Allocator.Error!vxfw.Text {
    const driver: ?[]const u8, const extra: ?[]const u8 = switch (device.info) {
        .cuda => |info| .{ info.driver_version, if (info.cuda_version) |v| try std.fmt.allocPrint(arena, "CUDA {s}", .{v}) else null },
        .furiosa => |info| .{ info.driver_version, if (info.firmware_version) |v| try std.fmt.allocPrint(arena, "Firmware {s}", .{v}) else null },
        .synapse => |info| .{ info.driver_version, if (info.module_id) |v| try std.fmt.allocPrint(arena, "Module {s}", .{v}) else null },
        .tpu => .{ null, null },
        inline else => |info| .{ info.driver_version, null },
    };
    const suffix = if (driver != null and extra != null)
        try std.fmt.allocPrint(arena, " ({s}, {s})", .{ driver.?, extra.? })
    else if (driver orelse extra) |v|
        try std.fmt.allocPrint(arena, " ({s})", .{v})
    else
        "";
    return .{
        .text = try std.fmt.allocPrint(arena, "Device {d}: {s}{s}", .{ id, device.name orelse "Unknown", suffix }),
        .style = theme.current.header_style,
        .softwrap = false,
        .overflow = .clip,
    };
}

/// Creates a Chart pre-filled with history data and standard defaults.
pub fn historyChart(
    ctx: vxfw.DrawContext,
    state: *const data.SystemState,
    id: u16,
    history: anytype,
    opts: struct {
        title: []const u8,
        value_label: []const u8,
        info_line: ?[]const u8 = null,
        y_min: u32 = 0,
        y_max: u32 = 100,
        y_unit: []const u8 = "%",
    },
) std.mem.Allocator.Error!Chart {
    return .{
        .title = opts.title,
        .data = try utils.normalizeRange(ctx.arena, &history[id], opts.y_min, opts.y_max),
        .value_label = opts.value_label,
        .info_line = opts.info_line,
        .y_min = opts.y_min,
        .y_max = opts.y_max,
        .y_unit = opts.y_unit,
        .chart_height = 8,
        .tui_refresh_rate = state.tui_refresh_rate,
    };
}

/// Draws a page-level layout with standard margin (top=1, left/right=2) inside a full-width surface.
pub fn pageFrame(ctx: vxfw.DrawContext, layout: ColumnLayout, w: u16, parent_widget: vxfw.Widget) std.mem.Allocator.Error!vxfw.Surface {
    const padded = try compose.pad(ctx.arena, ui.widget(&layout), .{ .top = 1, .left = 2, .right = 2 });
    var surf = try padded.draw(ui.fixedWidth(ctx, w));
    surf.widget = parent_widget;
    return surf;
}

pub fn formatClockPair(arena: std.mem.Allocator, current: ?u64, max: ?u64) std.mem.Allocator.Error![]const u8 {
    if (current == null and max == null) return " N/A";
    if (current != null and max != null) return std.fmt.allocPrint(arena, " {d} / {d} MHz", .{ current.?, max.? });
    if (current) |cur| return std.fmt.allocPrint(arena, " {d} MHz", .{cur});
    return std.fmt.allocPrint(arena, " max {d} MHz", .{max.?});
}

pub fn formatPcieLink(arena: std.mem.Allocator, gen: ?u64, width: ?u64) std.mem.Allocator.Error![]const u8 {
    if (gen == null and width == null) return " N/A";
    return std.fmt.allocPrint(arena, " Gen{d} x{d}", .{ gen orelse 0, width orelse 0 });
}

pub fn formatBandwidth(arena: std.mem.Allocator, kbps: u64) std.mem.Allocator.Error![]const u8 {
    if (kbps >= 1_000_000) {
        const gbps = @as(f64, @floatFromInt(kbps)) / 1_000_000.0;
        return std.fmt.allocPrint(arena, " {d:.1} GB/s", .{gbps});
    } else if (kbps >= 1_000) {
        const mbps = @as(f64, @floatFromInt(kbps)) / 1_000.0;
        return std.fmt.allocPrint(arena, " {d:.1} MB/s", .{mbps});
    } else {
        return std.fmt.allocPrint(arena, " {d} KB/s", .{kbps});
    }
}

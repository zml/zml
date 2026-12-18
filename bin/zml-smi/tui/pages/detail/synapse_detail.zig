const std = @import("std");
const vaxis = @import("vaxis");
const vxfw = vaxis.vxfw;
const smi = @import("zml-smi");
const data = @import("../../data.zig");
const utils = @import("../../lib/utils.zig");
const ui = @import("../../lib/ui.zig");
const Chart = @import("../../widgets/chart.zig");
const ColumnLayout = @import("../../widgets/column_layout.zig");
const MetricCard = @import("../../widgets/metric_card.zig");
const ProcessTable = @import("../../widgets/process_table.zig");
const common = @import("detail_common.zig");

pub fn draw(
    state: *const data.SystemState,
    process_table: *ProcessTable,
    ctx: vxfw.DrawContext,
    w: u16,
    id: u16,
    device: smi.Device,
    hpu: smi.Sample.Synapse,
    parent_widget: vxfw.Widget,
) std.mem.Allocator.Error!vxfw.Surface {
    const header = try common.headerText(ctx.arena, id, device);

    const util_chart = try common.historyChart(ctx, state, id, state.history.util, .{
        .title = "AIP Utilization",
        .value_label = try std.fmt.allocPrint(ctx.arena, "{d}%", .{hpu.util_percent orelse 0}),
    });

    const mem_chart = try common.historyChart(ctx, state, id, state.history.mem_util, .{
        .title = "Memory",
        .value_label = try std.fmt.allocPrint(ctx.arena, "{d}%", .{utils.percent(hpu.mem_used_bytes, hpu.mem_total_bytes)}),
        .info_line = try std.fmt.allocPrint(ctx.arena, "HBM {d} / {d} MB", .{
            utils.bytesToMb(hpu.mem_used_bytes), utils.bytesToMb(hpu.mem_total_bytes),
        }),
    });

    const temp_info: ?[]const u8 = if (hpu.temperature_hbm != null and hpu.temperature_board != null)
        try std.fmt.allocPrint(ctx.arena, "HBM {d}\u{00b0}C  Board {d}\u{00b0}C", .{
            hpu.temperature_hbm.?, hpu.temperature_board.?,
        })
    else if (hpu.temperature_hbm) |t_hbm|
        try std.fmt.allocPrint(ctx.arena, "HBM {d}\u{00b0}C", .{t_hbm})
    else if (hpu.temperature_board) |t_board|
        try std.fmt.allocPrint(ctx.arena, "Board {d}\u{00b0}C", .{t_board})
    else
        null;

    const temp_chart = try common.historyChart(ctx, state, id, state.history.temp, .{
        .title = "Temperature",
        .value_label = try std.fmt.allocPrint(ctx.arena, "{d}\u{00b0}C", .{hpu.temperature orelse 0}),
        .info_line = temp_info,
        .y_min = 20,
        .y_max = 100,
        .y_unit = "\u{00b0}C",
    });

    const power_mw = &state.history.power[id];
    const power_w = (hpu.power_mw orelse 0) / 1000;
    const power_limit_w = (hpu.power_limit_mw orelse 0) / 1000;
    var max_hist_w: u64 = power_w;
    for (0..power_mw.len) |i| max_hist_w = @max(max_hist_w, power_mw.at(i) / 1000);
    const y_max: u32 = std.math.lossyCast(u32, @max(@max(power_limit_w, max_hist_w), 1));
    const power_chart: Chart = .{
        .title = "Power",
        .data = try utils.normalizeRange(ctx.arena, power_mw, 0, @as(u64, y_max) * 1000),
        .value_label = try std.fmt.allocPrint(ctx.arena, "{d}W", .{power_w}),
        .info_line = if (power_limit_w > 0)
            try std.fmt.allocPrint(ctx.arena, "Limit {d}W", .{power_limit_w})
        else
            "N/A",
        .y_min = 0,
        .y_max = y_max,
        .y_unit = "W",
        .chart_height = 8,
        .tui_refresh_rate = state.tui_refresh_rate,
    };

    const charts_flow: ColumnLayout = .{
        .children = &.{ ui.widget(&util_chart), ui.widget(&mem_chart), ui.widget(&temp_chart), ui.widget(&power_chart) },
        .min_child_width = 60,
        .gap = 1,
    };

    var clock_lines: std.ArrayList(MetricCard.LineEntry) = .empty;
    try clock_lines.append(ctx.arena, .{ .label = "SOC      ", .value = try common.formatClockPair(ctx.arena, hpu.clock_soc_mhz, hpu.clock_soc_max_mhz) });
    if (hpu.clock_mme_mhz != null or hpu.clock_mme_max_mhz != null) {
        try clock_lines.append(ctx.arena, .{ .label = "MME      ", .value = try common.formatClockPair(ctx.arena, hpu.clock_mme_mhz, hpu.clock_mme_max_mhz) });
    }
    if (hpu.clock_tpc_mhz != null or hpu.clock_tpc_max_mhz != null) {
        try clock_lines.append(ctx.arena, .{ .label = "TPC      ", .value = try common.formatClockPair(ctx.arena, hpu.clock_tpc_mhz, hpu.clock_tpc_max_mhz) });
    }
    if (hpu.clock_ic_mhz != null or hpu.clock_ic_max_mhz != null) {
        try clock_lines.append(ctx.arena, .{ .label = "IC       ", .value = try common.formatClockPair(ctx.arena, hpu.clock_ic_mhz, hpu.clock_ic_max_mhz) });
    }
    const clocks_card: MetricCard = .{ .title = "Clocks", .lines = clock_lines.items };

    var pcie_lines: std.ArrayList(MetricCard.LineEntry) = .empty;
    try pcie_lines.append(ctx.arena, .{ .label = "Link     ", .value = try common.formatPcieLink(ctx.arena, hpu.pcie_link_gen, hpu.pcie_link_width) });
    if (hpu.pcie_tx_kbps != null or hpu.pcie_rx_kbps != null) {
        try pcie_lines.append(ctx.arena, .{ .label = "TX       ", .value = try common.formatBandwidth(ctx.arena, hpu.pcie_tx_kbps orelse 0) });
        try pcie_lines.append(ctx.arena, .{ .label = "RX       ", .value = try common.formatBandwidth(ctx.arena, hpu.pcie_rx_kbps orelse 0) });
    }
    if (hpu.pcie_bandwidth_mbps) |bw| {
        try pcie_lines.append(ctx.arena, .{ .label = "BW       ", .value = try std.fmt.allocPrint(ctx.arena, " {d} Mb/s", .{bw}) });
    }
    const pcie_card: MetricCard = .{ .title = "PCIe", .lines = pcie_lines.items };

    const cards_flow: ColumnLayout = .{
        .children = &.{ ui.widget(&clocks_card), ui.widget(&pcie_card) },
        .min_child_width = 30,
    };

    return common.pageFrame(ctx, .{
        .children = &.{
            header.widget(),
            ui.widget(&charts_flow),
            ui.widget(&cards_flow),
            ui.widget(process_table),
        },
        .gap = 1,
    }, w, parent_widget);
}

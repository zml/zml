const vaxis = @import("vaxis");

const Color = vaxis.Cell.Color;
const Style = vaxis.Cell.Style;

/// Returns a color on a green → yellow → red gradient based on percentage (0-100).
pub fn colorForPercent(pct: u8) Color {
    if (pct <= 50) {
        // Green (#00cc66) → Yellow (#ffcc00)
        const t: u16 = @as(u16, pct) * 255 / 50;
        return .{ .rgb = .{ @intCast(t), 204, @intCast(102 -| (t * 102 / 255)) } };
    } else if (pct <= 80) {
        // Yellow (#ffcc00) → Orange (#ff6600)
        const t: u16 = (@as(u16, pct) - 50) * 255 / 30;
        return .{ .rgb = .{ 255, @intCast(204 -| (t * 102 / 255)), 0 } };
    } else {
        // Orange (#ff6600) → Red (#ff2200)
        const t: u16 = (@as(u16, pct) - 80) * 255 / 20;
        return .{ .rgb = .{ 255, @intCast(102 -| (t * 68 / 255)), 0 } };
    }
}

/// Returns a color for temperature (20-100°C range).
pub fn colorForTemp(temp_c: u16) Color {
    if (temp_c <= 20) {
        return colorForPercent(0);
    }
    if (temp_c >= 100) {
        return colorForPercent(100);
    }
    const pct: u8 = @intCast((@as(u32, temp_c) - 20) * 100 / 80);
    return colorForPercent(pct);
}

// ── Style Constants ──────────────────────────────────────────────

pub var accent: Color = .{ .rgb = .{ 120, 180, 255 } };
pub var accent_secondary: Color = .{ .rgb = .{ 200, 160, 255 } };
pub var dim: Color = .{ .rgb = .{ 100, 100, 120 } };
pub var text_primary: Color = .{ .rgb = .{ 230, 230, 240 } };
pub var text_secondary: Color = .{ .rgb = .{ 160, 160, 175 } };
pub var surface_border: Color = .{ .rgb = .{ 70, 70, 90 } };
pub var gauge_empty: Color = .{ .rgb = .{ 50, 50, 65 } };
pub var status_bg: Color = .{ .rgb = .{ 30, 30, 45 } };

pub var header_style: Style = .{ .bold = true, .fg = .{ .rgb = .{ 120, 180, 255 } } };
pub var title_style: Style = .{ .bold = true, .fg = .{ .rgb = .{ 200, 160, 255 } } };
pub var label_style: Style = .{ .fg = .{ .rgb = .{ 160, 160, 175 } } };
pub var value_style: Style = .{ .bold = true, .fg = .{ .rgb = .{ 230, 230, 240 } } };
pub var border_style: Style = .{ .fg = .{ .rgb = .{ 70, 70, 90 } } };
pub var dim_style: Style = .{ .fg = .{ .rgb = .{ 100, 100, 120 } } };
pub var key_style: Style = .{ .bold = true, .fg = .{ .rgb = .{ 30, 30, 40 } }, .bg = .{ .rgb = .{ 120, 180, 255 } } };

pub fn applyBackground(rgb: [3]u8) bool {
    // Perceived luminance (0-255). Consider light if > 128.
    const lum = (@as(u32, rgb[0]) * 299 + @as(u32, rgb[1]) * 587 + @as(u32, rgb[2]) * 114) / 1000;
    if (lum <= 128) return false;
    useTerminalDefaults();
    return true;
}

// Light mode: fall back to the terminal's own palette.
pub fn useTerminalDefaults() void {
    inline for (.{ &accent, &accent_secondary, &dim, &text_primary, &text_secondary, &surface_border, &gauge_empty, &status_bg }) |c| c.* = .default;
    header_style = .{ .bold = true };
    title_style = .{ .bold = true };
    label_style = .{};
    value_style = .{ .bold = true };
    border_style = .{};
    dim_style = .{ .dim = true };
    key_style = .{ .bold = true, .reverse = true };
}

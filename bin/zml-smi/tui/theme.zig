const std = @import("std");
const vaxis = @import("vaxis");

const Color = vaxis.Color;
const Style = vaxis.Style;

pub const GradientStops = struct {
    low: [3]u8, // 0%
    mid: [3]u8, // 50%
    high: [3]u8, // 80%
    max: [3]u8, // 100%
};

fn lerpRgb(a: [3]u8, b: [3]u8, num: u8, comptime den: u8) Color {
    comptime std.debug.assert(den > 0);
    std.debug.assert(num <= den);
    var out: [3]u8 = undefined;
    for (&out, a, b) |*ch, ac, bc| {
        const av: i32 = ac;
        const bv: i32 = bc;
        ch.* = @intCast(av + @divTrunc((bv - av) * @as(i32, num), @as(i32, den)));
    }
    return .{ .rgb = out };
}

/// Returns a color on a green → yellow/amber → red gradient based on percentage (0-100).
pub fn colorForPercent(pct: u8) Color {
    const stops = current.gradient;
    const clamped = @min(pct, 100);
    if (clamped <= 50) {
        return lerpRgb(stops.low, stops.mid, clamped, 50);
    } else if (clamped <= 80) {
        return lerpRgb(stops.mid, stops.high, clamped - 50, 30);
    } else {
        return lerpRgb(stops.high, stops.max, clamped - 80, 20);
    }
}

// ── Palettes ─────────────────────────────────────────────────────

pub const Palette = struct {
    scheme: Color.Scheme,
    gradient: GradientStops,
    header_style: Style,
    title_style: Style,
    label_style: Style,
    value_style: Style,
    text_style: Style,
    border_style: Style,
    border_highlight_style: Style,
    dim_style: Style,
    gauge_empty_style: Style,
    key_style: Style,
    status_bg: Color,
    chart_bg: Color,
};

pub const dark: Palette = blk: {
    const accent: Color = .{ .rgb = .{ 120, 180, 255 } };
    const accent_secondary: Color = .{ .rgb = .{ 200, 160, 255 } };
    const dim: Color = .{ .rgb = .{ 100, 100, 120 } };
    const text_primary: Color = .{ .rgb = .{ 230, 230, 240 } };
    const text_secondary: Color = .{ .rgb = .{ 160, 160, 175 } };
    const surface_border: Color = .{ .rgb = .{ 70, 70, 90 } };
    const gauge_empty: Color = .{ .rgb = .{ 50, 50, 65 } };
    const dark_surface: Color = .{ .rgb = .{ 30, 30, 40 } };

    break :blk .{
        .scheme = .dark,
        .gradient = .{
            .low = .{ 0, 204, 102 }, // #00cc66
            .mid = .{ 255, 204, 0 }, // #ffcc00
            .high = .{ 255, 102, 0 }, // #ff6600
            .max = .{ 255, 34, 0 }, // #ff2200
        },
        .header_style = .{ .bold = true, .fg = accent },
        .title_style = .{ .bold = true, .fg = accent_secondary },
        .label_style = .{ .fg = text_secondary },
        .value_style = .{ .bold = true, .fg = text_primary },
        .text_style = .{ .fg = text_primary },
        .border_style = .{ .fg = surface_border },
        .border_highlight_style = .{ .bold = true, .fg = accent },
        .dim_style = .{ .fg = dim },
        .gauge_empty_style = .{ .fg = gauge_empty },
        .key_style = .{ .bold = true, .fg = dark_surface, .bg = accent },
        .status_bg = .{ .rgb = .{ 30, 30, 45 } },
        .chart_bg = dark_surface,
    };
};

// Light mode: fall back to the terminal's own palette.
pub const light: Palette = .{
    .scheme = .light,
    .gradient = .{
        .low = .{ 0, 138, 62 }, // #008a3e
        .mid = .{ 166, 106, 0 }, // #a66a00
        .high = .{ 204, 68, 0 }, // #cc4400
        .max = .{ 204, 20, 0 }, // #cc1400
    },
    .header_style = .{ .bold = true },
    .title_style = .{ .bold = true },
    .label_style = .{},
    .value_style = .{ .bold = true },
    .text_style = .{},
    .border_style = .{},
    .border_highlight_style = .{ .bold = true },
    .dim_style = .{ .dim = true },
    .gauge_empty_style = .{ .dim = true },
    .key_style = .{ .bold = true, .reverse = true },
    .status_bg = .default,
    .chart_bg = .{ .rgb = .{ 230, 230, 238 } },
};

pub var current: Palette = dark;

/// Switch the active palette to `next`. Returns true if the scheme changed.
pub fn setScheme(next: Color.Scheme) bool {
    if (current.scheme == next) return false;
    current = switch (next) {
        .dark => dark,
        .light => light,
    };
    return true;
}

/// Select the theme from the terminal background RGB. Returns true if the scheme changed.
pub fn applyBackground(rgb: [3]u8) bool {
    // Perceived luminance (0-255). Consider light if > 128.
    const lum = (@as(u32, rgb[0]) * 299 + @as(u32, rgb[1]) * 587 + @as(u32, rgb[2]) * 114) / 1000;
    return setScheme(if (lum > 128) .light else .dark);
}

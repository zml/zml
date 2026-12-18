const std = @import("std");
const vaxis = @import("vaxis");
const vxfw = vaxis.vxfw;
const data = @import("data.zig");
const image_cache = @import("image_cache.zig");
const ui = @import("lib/ui.zig");
const Overview = @import("pages/overview.zig");
const theme = @import("theme.zig");

fn silentResize(vx: *vaxis.Vaxis, allocator: std.mem.Allocator, winsize: vaxis.Winsize) !void {
    var screen = try vaxis.Screen.init(allocator, winsize);
    errdefer screen.deinit(allocator);
    screen.width_method = vx.caps.unicode;

    const screen_last = try vaxis.AllocatingScreen.init(allocator, winsize.cols, winsize.rows);

    vx.screen.deinit(allocator);
    vx.screen_last.deinit(allocator);
    vx.screen = screen;
    vx.screen_last = screen_last;
}

fn resetModes(vx: *vaxis.Vaxis, tty: *std.Io.Writer) !void {
    tty.writeAll(vaxis.ctlseqs.show_cursor) catch {};
    tty.writeAll(vaxis.ctlseqs.sgr_reset) catch {};
    if (vx.screen.cursor_shape != .default) {
        tty.print(vaxis.ctlseqs.cursor_shape, .{@backingInt(vaxis.Cell.CursorShape.default)}) catch {};
    }
    if (vx.state.kitty_keyboard) {
        try tty.writeAll(vaxis.ctlseqs.csi_u_pop);
        vx.state.kitty_keyboard = false;
    }
    if (vx.state.mouse) {
        try vx.setMouseMode(tty, false);
    }
    if (vx.state.bracketed_paste) {
        try vx.setBracketedPaste(tty, false);
    }
    if (vx.state.color_scheme_updates) {
        try tty.writeAll(vaxis.ctlseqs.color_scheme_reset);
        vx.state.color_scheme_updates = false;
    }
    if (vx.state.in_band_resize) {
        try tty.writeAll(vaxis.ctlseqs.in_band_resize_reset);
        vx.state.in_band_resize = false;
    }
    if (vx.state.changed_default_fg) {
        try tty.writeAll(vaxis.ctlseqs.osc10_reset);
        vx.state.changed_default_fg = false;
    }
    if (vx.state.changed_default_bg) {
        try tty.writeAll(vaxis.ctlseqs.osc11_reset);
        vx.state.changed_default_bg = false;
    }
    if (vx.state.changed_cursor_color) {
        try tty.writeAll(vaxis.ctlseqs.osc12_reset);
        vx.state.changed_cursor_color = false;
    }
    try tty.flush();
}

pub fn run(allocator: std.mem.Allocator, io: std.Io, env_map: *std.process.Environ.Map, state: *data.SystemState) !void {
    var tty_buffer: [4096]u8 = undefined;
    var tty = try vaxis.Tty.init(io, &tty_buffer);
    defer tty.deinit();

    var vx = try vaxis.init(io, allocator, env_map, .{});
    defer {
        // Reset terminal modes without clearing screen content.
        resetModes(&vx, tty.writer()) catch {};
        var buf: [256]u8 = undefined;
        var discarding: std.Io.Writer.Discarding = .init(&buf);
        vx.deinit(allocator, &discarding.writer);
    }

    const ws = try tty.getWinsize();
    try silentResize(&vx, allocator, ws);

    {
        const EventLoop = vaxis.Loop(vxfw.Event);
        var loop: EventLoop = .init(io, &tty, &vx);
        try loop.start();
        defer loop.stop();

        // queryTerminal sends cursor home (\x1b[H) for capability detection.
        // Save/restore cursor so we stay at the current position.
        const writer = tty.writer();
        try writer.writeAll("\x1b7"); // DECSC: save cursor
        try writer.writeAll(vaxis.ctlseqs.color_scheme_request);
        try vx.queryColor(writer, .bg);
        try vx.queryTerminal(writer, .fromSeconds(1));
        try writer.writeAll("\x1b8"); // DECRC: restore cursor
        try writer.flush();
        // Pick the theme from the replies collected during queryTerminal.
        // Prefer an explicit OSC 11 background report when both arrive.
        var saw_bg_report = false;
        while (loop.tryEvent() catch null) |event| switch (event) {
            .color_report => |r| if (r.kind == .bg) {
                saw_bg_report = true;
                _ = theme.applyBackground(r.value);
            },
            .color_scheme => |s| if (!saw_bg_report) {
                _ = theme.setScheme(s);
            },
            else => {},
        };
    }

    image_cache.global.loadAll(&vx, allocator, tty.writer());
    defer image_cache.global.deinit();

    vxfw.DrawContext.init(vx.screen.width_method);

    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();

    const max_content_w = Overview.host_line_width + 2;
    const content_w: u16 = if (vx.screen.width == 0)
        max_content_w
    else
        @min(@as(u16, @intCast(vx.screen.width)), max_content_w);

    var viewing_device: ?u16 = null;
    var overview = try Overview.init(allocator, state, null, &viewing_device);
    defer overview.deinit(allocator);

    const draw_ctx: vxfw.DrawContext = .{
        .arena = arena.allocator(),
        .min = .{ .width = content_w },
        .max = .{ .width = content_w, .height = null },
        .cell_size = .{
            .width = if (vx.screen.width > 0) vx.screen.width_pix / vx.screen.width else 0,
            .height = if (vx.screen.height > 0) vx.screen.height_pix / vx.screen.height else 0,
        },
    };

    const surface = try overview.draw(draw_ctx);

    try silentResize(&vx, allocator, .{
        .rows = surface.size.height,
        .cols = content_w,
        .x_pixel = ws.x_pixel,
        .y_pixel = ws.y_pixel,
    });

    const win = vx.window();
    const root_win = win.child(.{
        .width = surface.size.width,
        .height = surface.size.height,
    });
    surface.render(root_win, ui.widget(&overview));

    try vx.prettyPrint(tty.writer());
}

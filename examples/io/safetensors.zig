const std = @import("std");

const vaxis = @import("vaxis");
const vxfw = vaxis.vxfw;
const zml = @import("zml");

pub const Args = struct {
    path: []const u8,
};

pub fn run(allocator: std.mem.Allocator, io: std.Io, terminal_io: std.Io, args: Args, env: *std.process.Environ.Map) !void {
    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.path);
    defer registry.deinit();

    const root = try TensorNode.init(allocator, "");
    defer root.deinit();

    var total_bytes: u64 = 0;
    for (registry.tensors.values()) |tensor| {
        total_bytes += tensor.byteSize();
        var current = root;
        var parts = std.mem.tokenizeScalar(u8, tensor.name, '.');
        while (parts.next()) |part| {
            current = try current.getOrCreateChild(part);
        }

        current.tensor = tensor;
    }

    var buffer: [128]u8 = undefined;
    var app = try vxfw.App.init(terminal_io, allocator, env, &buffer);
    defer app.deinit();

    var w = TUI.init(root, &registry, total_bytes, args.path);
    defer w.deinit();
    try w.rebuild();

    try app.run(w.widget(), .{});
}

// Reference palette: indigo surfaces, cyan structure, pink data accents.
const palette = struct {
    const background: vaxis.Cell.Color = .{ .rgb = .{ 14, 6, 53 } };
    const cyan: vaxis.Cell.Color = .{ .rgb = .{ 31, 222, 235 } };
    const pink: vaxis.Cell.Color = .{ .rgb = .{ 217, 88, 176 } };
    const violet: vaxis.Cell.Color = .{ .rgb = .{ 183, 68, 212 } };
    const blue: vaxis.Cell.Color = .{ .rgb = .{ 63, 120, 230 } };
    const selection: vaxis.Cell.Color = .{ .rgb = .{ 41, 40, 156 } };
    const track: vaxis.Cell.Color = .{ .rgb = .{ 74, 29, 130 } };
    const white: vaxis.Cell.Color = .{ .rgb = .{ 252, 250, 255 } };
    const muted: vaxis.Cell.Color = .{ .rgb = .{ 172, 163, 199 } };
};

const title: vaxis.Style = .{ .fg = palette.pink, .bg = palette.background };
const secondary: vaxis.Style = .{ .fg = palette.pink, .bg = palette.background };
const highlight: vaxis.Style = .{ .fg = palette.cyan, .bg = palette.background };
const normal: vaxis.Style = .{ .fg = palette.white, .bg = palette.background };
const muted: vaxis.Style = .{ .fg = palette.muted, .bg = palette.background };
const repository: vaxis.Style = .{ .fg = palette.violet, .bg = palette.background };
const selected: vaxis.Style = .{ .bold = true, .fg = palette.cyan, .bg = palette.selection };
const border: vaxis.Style = .{ .fg = palette.cyan, .bg = palette.background };
const footerBorder: vaxis.Style = .{ .fg = palette.blue, .bg = palette.background };

fn rowStyle(style: vaxis.Style, active: bool) vaxis.Style {
    var result = style;
    if (active) result.bg = palette.selection;
    return result;
}

fn shareStyle(col: u16, width: u16) vaxis.Style {
    const start = palette.cyan.rgb;
    const end = palette.pink.rgb;
    const denominator: u32 = @max(width -| 1, 1);
    var rgb: [3]u8 = undefined;
    for (&rgb, start, end) |*channel, a, b| {
        channel.* = @intCast((@as(u32, a) * (denominator - col) + @as(u32, b) * col) / denominator);
    }
    return .{ .fg = .{ .rgb = rgb }, .bg = palette.background };
}

const ParameterCount = struct {
    value: u64,

    pub fn format(self: ParameterCount, writer: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.value >= 1_000_000_000) {
            try writer.print("{d:.2}B", .{@as(f64, @floatFromInt(self.value)) / 1_000_000_000});
        } else if (self.value >= 1_000_000) {
            try writer.print("{d:.2}M", .{@as(f64, @floatFromInt(self.value)) / 1_000_000});
        } else {
            try writer.print("{d}", .{self.value});
        }
    }
};

const TUI = struct {
    const Row = struct {
        node: *TensorNode,
        depth: usize,
        name: []const u8,
        parent: ?usize,
        last: bool,
    };

    node: *TensorNode,
    registry: *zml.safetensors.TensorRegistry,
    totalBytes: u64,
    uri: []const u8,
    rows: std.ArrayList(Row) = .empty,
    cursor: usize = 0,
    scroll: usize = 0,
    pageSize: usize = 1,
    filter: [256]u8 = undefined,
    filterLen: usize = 0,
    editing: bool = false,
    copied: bool = false,

    pub fn init(node: *TensorNode, registry: *zml.safetensors.TensorRegistry, total_bytes: u64, uri: []const u8) TUI {
        node.summarize();
        node.collapseRepeated();
        // self.rows.clearRetainingCapacity();
        // try self.collect(self.node, 0, null);
        // self.cursor = @min(self.cursor, self.rows.items.len -| 1);
        // self.copied = false;

        return .{
            .node = node,
            .registry = registry,
            .totalBytes = total_bytes,
            .uri = uri,
        };
    }

    fn deinit(self: *TUI) void {
        self.rows.deinit(self.node.allocator);
    }

    pub fn widget(self: *TUI) vxfw.Widget {
        return .{
            .userdata = self,
            .eventHandler = onEvent,
            .drawFn = draw,
        };
    }

    fn matches(self: *TUI, node: *TensorNode) bool {
        if (node.tensor) |tensor| {
            var tokens = std.mem.tokenizeAny(u8, self.filter[0..self.filterLen], " /");
            while (tokens.next()) |token| {
                var found = false;
                if (token.len <= tensor.name.len) {
                    for (0..tensor.name.len - token.len + 1) |i| {
                        if (std.ascii.eqlIgnoreCase(tensor.name[i..][0..token.len], token)) {
                            found = true;
                            break;
                        }
                    }
                }
                if (!found) return false;
            }
            return true;
        }
        return false;
    }

    fn contains(self: *TUI, node: *TensorNode) bool {
        if (self.matches(node)) return true;
        for (node.children.values()) |child| {
            if (self.contains(child)) return true;
        }
        return false;
    }

    fn collect(self: *TUI, node: *TensorNode, depth: usize, parent: ?usize) std.mem.Allocator.Error!void {
        const children = try getSortedChildren(self.node.allocator, node);
        defer self.node.allocator.free(children);
        var remaining: usize = 0;
        for (children) |child| {
            if (self.contains(child)) remaining += 1;
        }
        for (children) |child| {
            if (!self.contains(child)) continue;
            remaining -= 1;
            var compact = child;
            while (compact.expanded and compact.tensor == null and compact.children.count() == 1) {
                // Keep numbered groups selectable so they can be collapsed again.
                if ((std.fmt.parseInt(u64, compact.name, 10) catch null) != null) break;
                compact = compact.children.values()[0];
            }
            const name_start = child.fullName.len - child.name.len;
            const index = self.rows.items.len;
            try self.rows.append(self.node.allocator, .{
                .node = compact,
                .depth = depth,
                .name = compact.fullName[name_start..],
                .parent = parent,
                .last = remaining == 0,
            });
            if (compact.expanded or self.filterLen > 0) try self.collect(compact, depth + 1, index);
        }
    }

    fn treePrefix(self: *TUI, allocator: std.mem.Allocator, index: usize) ![]u8 {
        const row = self.rows.items[index];
        if (row.parent == null) return allocator.dupe(u8, "");
        const parts = try allocator.alloc([]const u8, row.depth);
        defer allocator.free(parts);
        parts[row.depth - 1] = if (row.last) "└── " else "├── ";
        var parent = row.parent;
        while (parent) |ancestor_index| {
            const ancestor = self.rows.items[ancestor_index];
            if (ancestor.parent != null) parts[ancestor.depth - 1] = if (ancestor.last) "    " else "│   ";
            parent = ancestor.parent;
        }
        return std.mem.concat(allocator, u8, parts);
    }

    fn rebuild(self: *TUI) !void {
        self.rows.clearRetainingCapacity();
        try self.collect(self.node, 0, null);
        self.cursor = @min(self.cursor, self.rows.items.len -| 1);
        self.copied = false;
    }

    fn onEvent(ptr: *anyopaque, ctx: *vxfw.EventContext, event: vxfw.Event) anyerror!void {
        const self: *TUI = @ptrCast(@alignCast(ptr));

        switch (event) {
            .init => try ctx.requestFocus(self.widget()),
            .key_press => |key| {
                ctx.consumeAndRedraw();

                if (key.matches('c', .{ .ctrl = true }) or key.matches('q', .{})) {
                    ctx.quit = true;
                    return;
                }

                if (self.editing) {
                    if (key.matches(vaxis.Key.escape, .{}) or key.matches(vaxis.Key.enter, .{})) {
                        self.editing = false;
                    } else if (key.matches(vaxis.Key.backspace, .{})) {
                        if (self.filterLen > 0) {
                            self.filterLen -= 1;
                            while (self.filterLen > 0 and self.filter[self.filterLen] & 0xc0 == 0x80) self.filterLen -= 1;
                        }
                    } else if (key.text) |input| {
                        if (input.len <= self.filter.len - self.filterLen) {
                            @memcpy(self.filter[self.filterLen..][0..input.len], input);
                            self.filterLen += input.len;
                        }
                    } else if (key.codepoint >= 32 and key.codepoint < 127) {
                        if (self.filterLen < self.filter.len) {
                            self.filter[self.filterLen] = @intCast(key.codepoint);
                            self.filterLen += 1;
                        }
                    }
                    self.cursor = 0;
                    self.scroll = 0;
                    try self.rebuild();
                    return;
                }

                if (key.matches('/', .{})) {
                    self.editing = true;
                    return;
                }

                if (key.matches(vaxis.Key.escape, .{})) {
                    self.filterLen = 0;
                    try self.rebuild();
                }

                if (self.rows.items.len == 0) return;

                const node = self.rows.items[self.cursor].node;

                if (key.matches('c', .{})) {
                    try ctx.copyToClipboard(node.fullName);
                    self.copied = true;
                }

                if (key.matches(vaxis.Key.down, .{}) or key.matches('j', .{})) self.cursor = @min(self.cursor + 1, self.rows.items.len - 1);
                if (key.matches(vaxis.Key.up, .{}) or key.matches('k', .{})) self.cursor -|= 1;
                if (key.matches(vaxis.Key.page_down, .{})) self.cursor = @min(self.cursor + self.pageSize, self.rows.items.len - 1);
                if (key.matches(vaxis.Key.page_up, .{})) self.cursor -|= self.pageSize;
                if (key.matches(vaxis.Key.home, .{})) self.cursor = 0;
                if (key.matches(vaxis.Key.end, .{})) self.cursor = self.rows.items.len - 1;
                if (key.matches(vaxis.Key.enter, .{}) or key.matches(' ', .{})) {
                    node.expanded = !node.expanded;
                    try self.rebuild();
                }

                if (key.matches(vaxis.Key.right, .{})) {
                    node.expanded = true;
                    try self.rebuild();
                }

                if (key.matches(vaxis.Key.left, .{})) {
                    if (node.children.count() > 0 and node.expanded) {
                        node.expanded = false;
                        try self.rebuild();
                    } else if (self.cursor > 0) {
                        const depth = self.rows.items[self.cursor].depth;
                        while (self.cursor > 0) {
                            self.cursor -= 1;
                            if (self.rows.items[self.cursor].depth < depth) break;
                        }
                    }
                }
            },
            else => {},
        }
    }

    fn draw(ptr: *anyopaque, ctx: vxfw.DrawContext) std.mem.Allocator.Error!vxfw.Surface {
        const self: *TUI = @ptrCast(@alignCast(ptr));

        const size = ctx.max.size();
        var surface = try vxfw.Surface.init(ctx.arena, self.widget(), size);
        @memset(surface.buffer, .{ .char = .{ .grapheme = " ", .width = 1 }, .style = normal });

        var children: std.ArrayList(vxfw.SubSurface) = .empty;
        if (size.width < 30 or size.height < 12) {
            try text(ctx, &children, 0, 0, size.width, size.height, "Resize terminal to at least 30 × 12", secondary);
            surface.children = try children.toOwnedSlice(ctx.arena);
            return surface;
        }

        var dtypes: std.StringArrayHashMapUnmanaged(usize) = .empty;
        var shards: std.StringHashMapUnmanaged(void) = .empty;
        for (self.registry.tensors.values()) |t| {
            const gop = try dtypes.getOrPut(ctx.arena, @tagName(t.shape.dtype()));
            if (!gop.found_existing) gop.value_ptr.* = 0;
            gop.value_ptr.* += 1;
            try shards.put(ctx.arena, t.file_uri, {});
        }

        var summary: std.ArrayList(vaxis.Segment) = .empty;
        try summary.append(ctx.arena, .{ .text = "Dtype: ", .style = normal });
        for (dtypes.keys(), dtypes.values()) |dt, count| {
            try summary.append(ctx.arena, .{ .text = dt, .style = highlight });
            try summary.append(ctx.arena, .{ .text = try std.fmt.allocPrint(ctx.arena, ": {d}  ", .{count}), .style = secondary });
        }

        frame(surface, 0, 0, size.width, 5, border);
        try text(ctx, &children, 0, 2, size.width - 4, 1, try std.fmt.allocPrint(ctx.arena, " {s} ", .{self.uri}), repository);
        try richText(ctx, &children, 1, 2, size.width - 4, 1, &.{
            .{ .text = "Tensors: ", .style = normal },
            .{ .text = try std.fmt.allocPrint(ctx.arena, "{d}", .{self.registry.tensors.count()}), .style = secondary },
            .{ .text = "  |  Shards: ", .style = normal },
            .{ .text = try std.fmt.allocPrint(ctx.arena, "{d}", .{shards.count()}), .style = secondary },
            .{ .text = "  |  Parameters: ", .style = normal },
            .{ .text = try std.fmt.allocPrint(ctx.arena, "{f}", .{ParameterCount{ .value = self.node.parameters }}), .style = secondary },
            .{ .text = "  |  Size: ", .style = normal },
            .{ .text = try std.fmt.allocPrint(ctx.arena, "{B:.2}", .{self.totalBytes}), .style = secondary },
        }, normal);
        try richText(ctx, &children, 2, 2, size.width - 4, 1, summary.items, normal);
        try richText(ctx, &children, 3, 2, size.width - 4, 1, &.{
            .{ .text = "Filter: ", .style = normal },
            .{ .text = try std.fmt.allocPrint(ctx.arena, "[{s}{s}]", .{ self.filter[0..self.filterLen], if (self.editing) "▏" else "" }), .style = highlight },
        }, normal);

        const top: u16 = 5;
        const body_height = size.height - 9;
        const split: u16 = if (size.width >= 90) size.width / 2 else size.width;
        frame(surface, top, 0, split, body_height, border);
        try text(ctx, &children, top, 2, split - 4, 1, try std.fmt.allocPrint(ctx.arena, " TENSOR TREE ({d} tensors · {B:.2}) ", .{ self.registry.tensors.count(), self.totalBytes }), title);
        const visible = body_height - 2;
        self.pageSize = visible;
        if (self.cursor < self.scroll) self.scroll = self.cursor;
        if (self.cursor >= self.scroll + visible) self.scroll = self.cursor + 1 - visible;
        if (self.rows.items.len == 0) try text(ctx, &children, top + 1, 2, split - 4, 1, "No tensors match. Esc clears filters.", muted);

        var y: u16 = 0;
        while (y < visible and self.scroll + y < self.rows.items.len) : (y += 1) {
            const index = self.scroll + y;
            const row = self.rows.items[index];
            const prefix = try self.treePrefix(ctx.arena, index);
            const active = index == self.cursor;
            const base = if (active) selected else normal;
            if (row.node.tensor) |tensor| {
                try richText(ctx, &children, top + 1 + y, 2, split - 4, 1, &.{
                    .{ .text = prefix, .style = highlight },
                    .{ .text = row.name, .style = base },
                    .{ .text = try std.fmt.allocPrint(ctx.arena, " {f} ", .{std.json.fmt(tensor.shape.dims(), .{})}), .style = rowStyle(highlight, active) },
                    .{ .text = @tagName(tensor.shape.dtype()), .style = rowStyle(secondary, active) },
                }, base);
            } else {
                try richText(ctx, &children, top + 1 + y, 2, split - 4, 1, &.{
                    .{ .text = prefix, .style = highlight },
                    .{ .text = try std.fmt.allocPrint(ctx.arena, "{s}/ ", .{row.name}), .style = base },
                    .{ .text = try std.fmt.allocPrint(ctx.arena, "({B:.2})", .{row.node.bytes}), .style = rowStyle(secondary, active) },
                }, base);
            }
        }

        if (split < size.width) {
            const x = split;
            const width = size.width - split;
            frame(surface, top, x, width, body_height, border);
            try text(ctx, &children, top, x + 2, width - 4, 1, " TENSOR INSPECTOR ", title);
            if (self.rows.items.len > 0) {
                const node = self.rows.items[self.cursor].node;
                const detail_height = @min(body_height - 2, 10);
                if (node.tensor) |t| {
                    try richText(ctx, &children, top + 1, x + 2, width - 4, detail_height, &.{
                        .{ .text = try std.fmt.allocPrint(ctx.arena, "Name: {s}\n\nShape: ", .{t.name}), .style = normal },
                        .{ .text = try std.fmt.allocPrint(ctx.arena, "{f}", .{std.json.fmt(t.shape.dims(), .{})}), .style = highlight },
                        .{ .text = "\nDtype: ", .style = normal },
                        .{ .text = @tagName(t.shape.dtype()), .style = secondary },
                        .{ .text = try std.fmt.allocPrint(ctx.arena, "\nParameters: {f}\nSize: {B:.2}\nShard: {s}\nOffset: 0x{x} .. 0x{x}", .{ ParameterCount{ .value = t.shape.count() }, t.byteSize(), std.fs.path.basename(t.file_uri), t.offset, t.offset + t.byteSize() }), .style = normal },
                    }, normal);
                } else {
                    const info = try std.fmt.allocPrint(ctx.arena, "Name: {s}/\n\nGroup: {d} tensors\nParameters: {f}\nSize: {B:.2}\n\nEnter / Space to expand or collapse.", .{ node.fullName, node.tensorCount, ParameterCount{ .value = node.parameters }, node.bytes });
                    try text(ctx, &children, top + 1, x + 2, width - 4, detail_height, info, normal);
                }
                if (body_height >= 15) {
                    const share = if (self.node.parameters == 0) 0 else @as(f64, @floatFromInt(node.parameters)) / @as(f64, @floatFromInt(self.node.parameters));
                    try text(ctx, &children, top + 11, x + 2, width - 4, 1, try std.fmt.allocPrint(ctx.arena, "Parameter share  {d:.2}% of total", .{share * 100}), highlight);
                    const bar_width = width - 4;
                    const filled: u16 = @intFromFloat(share * @as(f64, @floatFromInt(bar_width)));
                    for (0..bar_width) |col| surface.writeCell(@intCast(x + 2 + col), top + 12, .{ .char = .{ .grapheme = if (col < filled) "█" else "░", .width = 1 }, .style = if (col < filled) shareStyle(@intCast(col), filled) else .{ .fg = palette.track, .bg = palette.background } });
                }
            }
        }

        frame(surface, size.height - 4, 0, size.width, 4, footerBorder);
        try richText(ctx, &children, size.height - 3, 2, size.width - 4, 1, &.{
            .{ .text = "[↑/↓] ", .style = secondary },
            .{ .text = "Navigate  ", .style = normal },
            .{ .text = "[Enter/Space] ", .style = highlight },
            .{ .text = "Expand  ", .style = normal },
            .{ .text = "[/] ", .style = secondary },
            .{ .text = "Filter  ", .style = normal },
            .{ .text = "[c] ", .style = secondary },
            .{ .text = "Copy  ", .style = normal },
            .{ .text = "[q] ", .style = highlight },
            .{ .text = "Quit", .style = normal },
        }, normal);
        try text(ctx, &children, size.height - 2, 2, size.width - 4, 1, if (self.copied) "Copied name to clipboard (OSC 52)." else if (self.editing) "Editing filter · Enter keeps filter · Esc finishes · Esc again clears" else try std.fmt.allocPrint(ctx.arena, "{d}/{d} rows · PgUp/PgDn scroll · ←/→ collapse/expand · Esc clears filters{s}", .{ if (self.rows.items.len == 0) @as(usize, 0) else self.cursor + 1, self.rows.items.len, if (split == size.width) " · widen to 90 columns for inspector" else "" }), muted);

        surface.children = try children.toOwnedSlice(ctx.arena);
        return surface;
    }

    fn text(ctx: vxfw.DrawContext, children: *std.ArrayList(vxfw.SubSurface), row: u16, col: u16, width: u16, height: u16, value: []const u8, style: vaxis.Style) !void {
        const label = try ctx.arena.create(vxfw.Text);
        label.* = .{ .text = value, .style = style, .softwrap = height > 1 };
        const child = try label.draw(ctx.withConstraints(.{}, .{ .width = width, .height = height }));
        try children.append(ctx.arena, .{ .origin = .{ .row = row, .col = col }, .surface = child });
    }

    fn richText(ctx: vxfw.DrawContext, children: *std.ArrayList(vxfw.SubSurface), row: u16, col: u16, width: u16, height: u16, spans: []const vaxis.Segment, base: vaxis.Style) !void {
        const label = try ctx.arena.create(vxfw.RichText);
        label.* = .{
            .text = try ctx.arena.dupe(vaxis.Segment, spans),
            .base_style = base,
            .softwrap = height > 1,
            .width_basis = .parent,
        };
        const child = try label.draw(ctx.withConstraints(.{}, .{ .width = width, .height = height }));
        try children.append(ctx.arena, .{ .origin = .{ .row = row, .col = col }, .surface = child });
    }

    fn frame(surface: vxfw.Surface, row: u16, col: u16, width: u16, height: u16, style: vaxis.Style) void {
        if (width < 2 or height < 2) return;
        for (0..width) |i| {
            surface.writeCell(col + @as(u16, @intCast(i)), row, .{ .char = .{ .grapheme = if (i == 0) "╭" else if (i == width - 1) "╮" else "─", .width = 1 }, .style = style });
            surface.writeCell(col + @as(u16, @intCast(i)), row + height - 1, .{ .char = .{ .grapheme = if (i == 0) "╰" else if (i == width - 1) "╯" else "─", .width = 1 }, .style = style });
        }
        for (1..height - 1) |i| {
            surface.writeCell(col, row + @as(u16, @intCast(i)), .{ .char = .{ .grapheme = "│", .width = 1 }, .style = style });
            surface.writeCell(col + width - 1, row + @as(u16, @intCast(i)), .{ .char = .{ .grapheme = "│", .width = 1 }, .style = style });
        }
    }
};

const TensorNode = struct {
    name: []const u8,
    fullName: []const u8 = "",
    expanded: bool = true,
    bytes: u64 = 0,
    parameters: u64 = 0,
    tensorCount: usize = 0,
    children: std.StringArrayHashMapUnmanaged(*TensorNode) = .empty,
    allocator: std.mem.Allocator,
    tensor: ?zml.safetensors.Tensor = null,

    fn init(allocator: std.mem.Allocator, name: []const u8) !*TensorNode {
        const node = try allocator.create(TensorNode);
        node.* = .{
            .name = name,
            .allocator = allocator,
        };
        return node;
    }

    fn deinit(self: *TensorNode) void {
        for (self.children.values()) |child| child.deinit();
        self.children.deinit(self.allocator);
        if (self.fullName.len > 0) self.allocator.free(self.fullName);
        self.allocator.destroy(self);
    }

    fn summarize(self: *TensorNode) void {
        self.bytes = if (self.tensor) |t| t.byteSize() else 0;
        self.parameters = if (self.tensor) |t| t.shape.count() else 0;
        self.tensorCount = if (self.tensor != null) 1 else 0;
        for (self.children.values()) |child| {
            child.summarize();
            self.bytes += child.bytes;
            self.parameters += child.parameters;
            self.tensorCount += child.tensorCount;
        }
    }

    fn collapseRepeated(self: *TensorNode) void {
        var first: ?u64 = null;
        var count: usize = 0;
        for (self.children.values()) |child| {
            child.collapseRepeated();
            if (child.children.count() == 0) continue;
            const index = std.fmt.parseInt(u64, child.name, 10) catch continue;
            first = if (first) |current| @min(current, index) else index;
            count += 1;
        }
        if (count < 2) return;
        for (self.children.values()) |child| {
            if (child.children.count() == 0) continue;
            const index = std.fmt.parseInt(u64, child.name, 10) catch continue;
            child.expanded = index == first.?;
        }
    }

    fn getOrCreateChild(self: *TensorNode, name: []const u8) !*TensorNode {
        if (self.children.get(name)) |child| return child;

        const child = try TensorNode.init(self.allocator, name);
        errdefer child.deinit();
        child.fullName = try std.fmt.allocPrint(self.allocator, "{s}{s}{s}", .{ self.fullName, if (self.fullName.len > 0) "." else "", name });
        try self.children.put(self.allocator, name, child);
        return child;
    }
};

fn getSortedChildren(allocator: std.mem.Allocator, node: *TensorNode) ![]*TensorNode {
    const children_nodes = try allocator.alloc(*TensorNode, node.children.count());
    var it = node.children.iterator();
    var idx: usize = 0;
    while (it.next()) |entry| : (idx += 1) {
        children_nodes[idx] = entry.value_ptr.*;
    }

    std.mem.sort(*TensorNode, children_nodes, {}, struct {
        fn lessThan(_: void, a: *TensorNode, b: *TensorNode) bool {
            const a_num = std.fmt.parseInt(usize, a.name, 10) catch null;
            const b_num = std.fmt.parseInt(usize, b.name, 10) catch null;
            if (a_num != null and b_num != null) return a_num.? < b_num.?;
            return std.mem.lessThan(u8, a.name, b.name);
        }
    }.lessThan);
    return children_nodes;
}

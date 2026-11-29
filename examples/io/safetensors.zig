const std = @import("std");

const zml = @import("zml");

pub const Args = struct {
    path: []const u8,
};

pub fn call(allocator: std.mem.Allocator, io: std.Io, args: Args) !void {
    var registry: zml.safetensors.TensorRegistry = try .fromPath(allocator, io, args.path);
    defer registry.deinit();

    const root = try TensorNode.init(allocator, "");
    defer root.deinit();

    for (registry.tensors.values()) |tensor| {
        var current = root;
        var parts = std.mem.tokenizeScalar(u8, tensor.name, '.');
        while (parts.next()) |part| {
            current = try current.getOrCreateChild(part);
        }

        current.tensor = tensor;
    }

    const buffer = try allocator.alignedAlloc(u8, .fromByteUnits(4 * zml.KiB), 16 * zml.MiB);
    defer allocator.free(buffer);

    var stdout_writer = std.Io.File.stdout().writer(io, buffer);
    defer stdout_writer.interface.flush() catch {};

    try stdout_writer.interface.print("{s}\n", .{args.path});
    try printTensorTree(&stdout_writer.interface, root, "", true, true);
    try stdout_writer.interface.flush();
}

const TensorNode = struct {
    name: []const u8,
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
        self.allocator.destroy(self);
    }

    fn getOrCreateChild(self: *TensorNode, name: []const u8) !*TensorNode {
        if (self.children.get(name)) |child| return child;

        const child = try TensorNode.init(self.allocator, name);
        errdefer child.deinit();
        try self.children.put(self.allocator, name, child);
        return child;
    }
};

fn printTensorTree(
    writer: anytype,
    node: *TensorNode,
    prefix: []const u8,
    is_last: bool,
    is_root: bool,
) !void {
    const allocator = node.allocator;

    if (is_root) {
        const children_nodes = try getSortedChildren(allocator, node);
        defer allocator.free(children_nodes);
        for (children_nodes, 0..) |child, i| {
            try printTensorTree(writer, child, "", i == children_nodes.len - 1, false);
        }
        return;
    }

    var compacted_name = node.name;
    var owned_name: ?[]u8 = null;
    defer if (owned_name) |name| allocator.free(name);
    var walk = node;
    while (walk.children.count() == 1 and walk.tensor == null) {
        const next = walk.children.values()[0];
        const name = try std.fmt.allocPrint(allocator, "{s}.{s}", .{ compacted_name, next.name });
        if (owned_name) |previous| allocator.free(previous);
        owned_name = name;
        compacted_name = name;
        walk = next;
    }

    const connector = if (is_last) "└── " else "├── ";
    try writer.print("{s}{s}{s}", .{ prefix, connector, compacted_name });

    if (walk.tensor) |t| {
        try writer.print(" [shape={f} size={B:.2}]", .{ t.shape, t.byteSize() });
    }
    try writer.print("\n", .{});

    const extension = if (is_last) "    " else "│   ";
    const child_prefix = try std.fmt.allocPrint(allocator, "{s}{s}", .{ prefix, extension });
    defer allocator.free(child_prefix);
    const children_nodes = try getSortedChildren(allocator, walk);
    defer allocator.free(children_nodes);

    const show_count = 2;
    const skip_threshold = 8;

    for (children_nodes, 0..) |child, i| {
        if (children_nodes.len > skip_threshold) {
            if (i >= show_count and i < children_nodes.len - show_count) {
                if (i == show_count) {
                    try writer.print("{s}├── ...\n", .{child_prefix});
                }
                continue;
            }
        }
        try printTensorTree(writer, child, child_prefix, i == children_nodes.len - 1, false);
    }
}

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

fn exerciseTensorTree(allocator: std.mem.Allocator, fail_write: bool) !void {
    const root = try TensorNode.init(allocator, "");
    defer root.deinit();

    for ([_][]const u8{ "model.layers.10.weight", "model.layers.2.weight", "model.layers.2.bias" }) |name| {
        var node = root;
        var parts = std.mem.tokenizeScalar(u8, name, '.');
        while (parts.next()) |part| node = try node.getOrCreateChild(part);
    }

    var buffer: [4096]u8 = undefined;
    var writer: std.Io.Writer = .fixed(if (fail_write) buffer[0..32] else &buffer);
    if (fail_write) {
        printTensorTree(&writer, root, "", true, true) catch |err| switch (err) {
            error.WriteFailed => return,
            else => return err,
        };
        return error.ExpectedWriterFailure;
    } else {
        try printTensorTree(&writer, root, "", true, true);
        try std.testing.expect(std.mem.indexOf(u8, writer.buffered(), "model.layers") != null);
    }
}

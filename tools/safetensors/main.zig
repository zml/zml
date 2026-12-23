const std = @import("std");

const stdx = @import("stdx");
const VFS = @import("vfs");
const zml = @import("zml");

const log = std.log.scoped(.safetensors_convert);

const Args = struct {
    output: ?[]const u8 = null,
    positional: struct { model: []const u8 },

    pub const help =
        \\Usage: [--output=<file>] <model>
        \\
        \\Read safetensors headers and write model.safetensors.full_index.json in the working directory
        \\Example: bazel run //tools/safetensors -- --output="model.safetensors.full_index.json" hf://deepseek-ai/DeepSeek-V4.1-Flash
    ;
};

pub fn main(init: std.process.Init) !void {
    const args = stdx.flags.parse(init.minimal.args, Args);
    const allocator = init.gpa;

    const start = std.Io.Clock.now(.awake, init.io);

    const input = args.positional.model;

    var vfs: VFS = try .init(allocator, init.io);
    const io = vfs.io();
    defer vfs.deinit();
    var remotes: VFS.Remotes = undefined;
    try remotes.init(allocator, &vfs, init.environ_map);
    defer remotes.deinit();
    var http_vfs: VFS.HTTP = try .init(allocator, init.io, &remotes.client, .{ .protocol = .http });
    defer http_vfs.deinit();
    try vfs.registerBackend("http", http_vfs.backend());

    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();

    const repo = try zml.safetensors.resolveModelRepo(io, input);
    var registry: zml.safetensors.TensorRegistry = try .fromRepo(allocator, io, repo);
    defer registry.deinit();
    const loaded = std.Io.Clock.now(.awake, init.io);

    const index_json_file = if (args.output) |output|
        try std.Io.Dir.cwd().createFile(io, output, .{})
    else
        try repo.createFile(io, full_index_path, .{});
    const out_buffer = try allocator.alloc(u8, 4096);
    defer allocator.free(out_buffer);
    var out_writer = index_json_file.writer(io, out_buffer);
    try registry.saveAsFullIndexJson(io, allocator, repo, &out_writer.interface);
    const done = std.Io.Clock.now(.awake, init.io);

    log.info("Wrote {s}: {d} tensors; load {f}s, write {f}s, total {f}s", .{
        args.output orelse full_index_path,
        registry.tensors.count(),
        start.durationTo(loaded),
        loaded.durationTo(done),
        start.durationTo(done),
    });
}

const full_index_path = "model.safetensors.full_index.json";

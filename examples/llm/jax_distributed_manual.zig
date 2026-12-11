//! Variant of `jax_distributed.zig` for profiling the broadcast (e.g. with Nsight
//! Systems): the broadcast is a `manualComputation` whose body all-reduces its
//! local rows explicitly, and every turn also broadcasts a large metadata blob
//! (`--metadata-mib`, `--metadata-broadcasts` times) before prefill, standing in
//! for page tables or KV metadata. Followers check its checksum.
//!
//! Multi-process text generation where process 0 drives the chat and every
//! other process follows it, like a JAX program does with
//! `multihost_utils.broadcast_one_to_all`: process 0 reads the prompt, draws
//! the sampling seed and tokenizes every turn, then hands them to the other
//! processes with a collective instead of the coordination service.
//!
//!   llm_jax_distributed_manual --model=<path> --coordinator=10.0.0.1:8476 --process-index=0 --process-count=2 [--prompt=...]
//!   llm_jax_distributed_manual --model=<path> --coordinator=10.0.0.1:8476 --process-index=1 --process-count=2

const std = @import("std");

const c = @import("c");
const zml = @import("zml");
const stdx = zml.stdx;

const chat = @import("chat.zig");
const models = @import("models.zig");

pub const std_options: std.Options = .{
    .log_level = .info,
};

const log = std.log.scoped(.llm);

const Args = struct {
    model: []const u8,
    prompt: ?[]const u8 = null,
    seqlen: u32 = 2048,
    topk: u32 = 4,
    metadata_mib: u32 = 64,
    metadata_broadcasts: u32 = 4,
    broadcast: BroadcastMode = .sum,
    overlap_dot: u32 = 0,
    overlap_dot_count: u32 = 32,
    backend: ?enum { stablehlo, cute, nki, metal } = null,
    coordinator: []const u8,
    process_index: usize,
    process_count: usize,

    pub const help =
        \\ Use llm_jax_distributed_manual --model=<path> --coordinator=<ip:port> --process-index=<n> --process-count=<n> [options]
        \\
        \\ Run text generation over several processes. Process 0 reads the prompt and
        \\ broadcasts it to the other processes with a collective.
        \\
        \\ Options:
        \\   --model=<path>      Path to the model repository (required)
        \\   --prompt=<string>   Prompt to use for generation (default: none)
        \\   --seqlen=<number>   Sequence length (default: 2048)
        \\   --topk=<number>     Top-k sampling cutoff (default: 4)
        \\   --metadata-mib=<number>        Size of the metadata broadcast every turn (default: 64)
        \\   --metadata-broadcasts=<number> Metadata broadcasts every turn (default: 4)
        \\   --broadcast=<sum|collective>   Broadcast as a sum of rows (all-reduce) or a collective_broadcast (default: sum)
        \\   --overlap-dot=<number>         Also compute an NxN by NxN f32 dot product in the metadata program,
        \\                                  independent of the broadcast, to see if they overlap (default: 0, off)
        \\   --overlap-dot-count=<number>   Chained dot products in that program (default: 32)
        \\   --backend=<text>    Attention backend to use ([stablehlo, cute, nki, metal], default: auto-selection)
        \\   --coordinator=<ip:port>    Coordination service address (^equired)
        \\   --process-index=<number>   Index of this process (required)
        \\   --process-count=<number>   Number of processes in the job (required)
        \\
    ;
};

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;

    // `bazel run` executes binaries from Bazel's runfiles tree by default.
    // If available, switch back to the shell's original working directory.
    if (init.environ_map.get("BUILD_WORKING_DIRECTORY")) |build_working_directory| {
        var working_dir = try std.Io.Dir.openDirAbsolute(init.io, build_working_directory, .{});
        defer working_dir.close(init.io);
        try std.process.setCurrentDir(init.io, working_dir);
    }

    const args = stdx.flags.parse(init.minimal.args, Args);

    //
    // Virtual File Systems
    //
    var vfs_file: zml.io.VFS.File = .init(allocator, init.io, .{});
    defer vfs_file.deinit();

    var http_client: std.http.Client = .{ .allocator = allocator, .io = init.io };
    defer http_client.deinit();

    var hf_vfs: zml.io.VFS.HF = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer hf_vfs.deinit();

    var s3_vfs: zml.io.VFS.S3 = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer s3_vfs.deinit();

    var gcs_vfs: zml.io.VFS.GCS = try .auto(allocator, init.io, &http_client, init.environ_map);
    defer gcs_vfs.deinit();

    var vfs: zml.io.VFS = try .init(allocator, init.io);
    defer vfs.deinit();

    try vfs.register("file", vfs_file.io());
    try vfs.register("gs", gcs_vfs.io());
    try vfs.register("hf", hf_vfs.io());
    try vfs.register("s3", s3_vfs.io());

    const io = vfs.io();

    //
    // Platform and Backend Selection
    //
    const target: zml.Target = if (zml.Target.isEnabled(.tpu)) .tpu else if (zml.Target.isEnabled(.rocm)) .rocm else .cuda;
    const distributed: *zml.Distributed = try .init(allocator, .{
        .coordinator_address = try .parseLiteral(args.coordinator),
        .process_index = args.process_index,
        .process_count = args.process_count,
    });
    defer distributed.deinit();
    const platform: *zml.Platform = try .init(allocator, io, target, .{}, distributed);
    defer platform.deinit(allocator, io);

    log.info("\n{f}", .{platform.fmtVerbose()});

    const is_source = distributed.processIndex() == 0;

    const backend: zml.attention.Backend = if (args.backend) |selected| switch (selected) {
        .stablehlo => .{ .stablehlo = {} },
        .cute => .{ .flash_attention = .cute },
        .nki => .{ .flash_attention = .nki },
        .metal => .{ .flash_attention = .metal },
    } else zml.attention.Backend.auto(platform);
    log.info("Selected backend: {}", .{backend});

    //
    // Model initialization
    //
    log.info("Resolving model repository..", .{});
    const repo = try zml.safetensors.resolveModelRepo(io, args.model);
    defer repo.close(io);

    log.info("Initializing model..", .{});
    var registry: zml.safetensors.TensorRegistry = try .fromRepo(allocator, io, repo);
    defer registry.deinit();

    // Defines how the model's tensors are sharded across the available devices.
    const meshes: models.Meshes = try .init(platform);
    var store: zml.io.TensorStore = .fromRegistry(allocator, &registry, &meshes.all());
    defer store.deinit();

    const generation: models.GenerationOptions = .{
        .sampling_strategy = .{
            .topk = args.topk,
        },
    };

    var model = try models.LoadedModel.load(allocator, io, repo, store.view(), generation);
    defer model.deinit(allocator);

    //
    // Load the model and compile it
    //
    var progress = std.Progress.start(io, .{ .root_name = args.model });
    errdefer progress.end();

    var tokenizer = try loadTokenizer(allocator, io, repo, &progress);
    defer tokenizer.deinit();

    var compiled_model = try allocator.create(models.CompiledModel);
    defer allocator.destroy(compiled_model);
    compiled_model.* = try models.LoadedModel.compile(&model, allocator, io, platform, backend, meshes, args.seqlen, &progress);
    defer compiled_model.deinit();

    // The executables broadcasting process 0's seed and turns to every process.
    const devices_mesh = try devicesMesh(platform);
    const seed_broadcast = try compileBroadcastOneToAll(allocator, io, platform, devices_mesh, 4, args.broadcast, "broadcast_seed");
    defer seed_broadcast.deinit();
    const turn_broadcast = try compileBroadcastOneToAll(allocator, io, platform, devices_mesh, args.seqlen + 1, args.broadcast, "broadcast_turn");
    defer turn_broadcast.deinit();
    const metadata_words: u32 = args.metadata_mib * (1024 * 1024 / @sizeOf(u32));
    const metadata_broadcast = if (args.overlap_dot > 0)
        try compileBroadcastWithDot(allocator, io, platform, devices_mesh, metadata_words, args.broadcast, args.overlap_dot, args.overlap_dot_count)
    else
        try compileBroadcastOneToAll(allocator, io, platform, devices_mesh, metadata_words, args.broadcast, "broadcast_metadata");
    defer metadata_broadcast.deinit();
    var metadata_dot: ?Dot = if (args.overlap_dot > 0) try .init(allocator, io, platform, &metadata_broadcast) else null;
    defer if (metadata_dot) |*dot| dot.deinit();

    // Load buffers after the model compilation to be sure to give enough room to the autotune.
    var model_buffers = try models.LoadedModel.loadBuffers(&model, allocator, io, platform, &store, &progress);
    defer model.unloadBuffers(&model_buffers, allocator);

    progress.end();

    //
    // We're ready to go! Let's start a chat...
    //
    if (is_source) try printZmlLogo(io, init.environ_map);

    // Sampling must pick the same token on every process, so every process
    // samples with process 0's seed.
    const seed: u128 = b: {
        var seed_rows: Rows = try .init(allocator, io, platform, &seed_broadcast, is_source);
        defer seed_rows.deinit(allocator);
        if (is_source) seed_rows.values[0..4].* = @bitCast(@as(u128, @intCast(std.Io.Clock.now(.real, io).toNanoseconds())));
        try broadcastOneToAll(allocator, io, platform, &seed_broadcast, &seed_rows, null);
        break :b @bitCast(seed_rows.values[0..4].*);
    };
    log.info("Sampling seed from process 0: {x}", .{seed});

    var session = try compiled_model.newSession(allocator, io, platform, &model_buffers, tokenizer, seed);
    defer session.deinit();

    var follower_chat: FollowerChat = try .init(allocator, io, platform, &session, &turn_broadcast, is_source, args.prompt);
    defer follower_chat.deinit();
    var metadata_rows: Rows = try .init(allocator, io, platform, &metadata_broadcast, is_source);
    defer metadata_rows.deinit(allocator);
    follower_chat.metadata = .{ .exe = &metadata_broadcast, .rows = &metadata_rows, .dot = if (metadata_dot) |*dot| dot else null, .broadcasts = args.metadata_broadcasts };
    try follower_chat.run();
}

/// A mesh with a single `devices` axis spanning every device of the job, for
/// arrays with one row per device.
fn devicesMesh(platform: *zml.Platform) !*const zml.Mesh {
    var strategy: zml.Sharding.Strategy = .init;
    for (platform.physical_mesh.axisOrder().constSlice()) |tag| strategy.addBinding(.devices, tag);
    return platform.registerMeshWithStrategy("devices", .mesh(.{ .devices = .high_bandwidth }), strategy);
}

const BroadcastMode = enum { sum, collective };

/// Compiles the program behind `broadcastOneToAll` for `len` values: a
/// `{devices, len}` array sharded over `devices`, turned into a replicated
/// `{len}` holding the source row. It is a `manualComputation` where each device
/// works on its own row, so the program holds no global tensor:
/// - `.sum` all-reduces the rows, like JAX's `_psum` with `out_shardings=P()`;
///   the other rows must be zeros.
/// - `.collective` sends the row of the device at coordinate 0 on `devices`
///   (process 0's first device) to the others with a `collective_broadcast`.
fn compileBroadcastOneToAll(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mesh: *const zml.Mesh, len: u32, mode: BroadcastMode, comptime name: []const u8) !zml.Exe {
    const input: zml.Tensor = .withPartitioning(.init(.{ .devices = mesh.numDevices(), .n = len }, .u32), mesh, .{ .devices = .devices });
    return switch (mode) {
        inline else => |m| platform.compileFn(allocator, io, BroadcastProgram(m).run, .{input}, .{
            .program_name = name,
            .meshes = &.{mesh},
        }),
    };
}

fn BroadcastProgram(comptime mode: BroadcastMode) type {
    return struct {
        fn run(rows: zml.Tensor) zml.Tensor {
            const mesh_ = rows.shape()._sharding.mesh.?;
            return zml.ops.manualComputation(body, .{ .rows = rows, .mesh = mesh_ }, zml.Shape.init(.{ .n = rows.dim(.n) }, .u32), mesh_, .{
                .in_specs = .{ .rows = .parse(.{ .devices = .devices }) },
                .out_specs = .replicated,
            });
        }

        fn body(local: struct { rows: zml.Tensor, mesh: *const zml.Mesh }, output: zml.Shape) zml.Tensor {
            // `local.rows` is this device's `{devices = 1, n}` row.
            const row = switch (mode) {
                .sum => zml.ops.allReduceOnAxis(local.rows, zml.Tensor.add, local.mesh, .devices),
                .collective => zml.ops.collectiveBroadcastOnAxis(local.rows, local.mesh, .devices),
            };
            return row.reshape(output);
        }
    };
}

/// `compileBroadcastOneToAll`'s program plus `count` chained `{n, n}` by `{n, n}`
/// dot products that do not depend on the broadcast; the sum of the last one is
/// then added to the broadcast values. Nothing orders the dots against the
/// broadcast, so XLA may run them while the broadcast is in flight. Outputs the
/// broadcast values, then that sum.
fn compileBroadcastWithDot(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, mesh: *const zml.Mesh, len: u32, mode: BroadcastMode, n: u32, count: u32) !zml.Exe {
    const input: zml.Tensor = .withPartitioning(.init(.{ .devices = mesh.numDevices(), .n = len }, .u32), mesh, .{ .devices = .devices });
    const dots: Dots = .{
        .lhs = .withPartitioning(.init(.{ .m = n, .k = n }, .f32), mesh, .{}),
        .rhs = .withPartitioning(.init(.{ .k = n, .p = n }, .f32), mesh, .{}),
        .count = count,
    };
    return switch (mode) {
        inline else => |m| platform.compileFn(allocator, io, BroadcastWithDot(m).run, .{ input, dots }, .{
            .program_name = "broadcast_metadata_dot",
            .meshes = &.{mesh},
        }),
    };
}

fn BroadcastWithDot(comptime mode: BroadcastMode) type {
    return struct {
        fn run(rows: zml.Tensor, dots: Dots) struct { zml.Tensor, zml.Tensor } {
            const values = BroadcastProgram(mode).run(rows);
            var product = dots.lhs;
            for (0..dots.count) |_| product = product.dot(dots.rhs, .k).rename(.{ .p = .k });
            product = product.rename(.{ .k = .p });
            const total = product.sum(.m).sum(.p).reshape(zml.Shape.init(.{}, .f32));
            const values_f32 = values.convert(.f32);
            return .{ values, values_f32.add(total.broad(values_f32.shape())) };
        }
    };
}

const Dots = struct { lhs: zml.Tensor, rhs: zml.Tensor, count: u32 };

/// The replicated dot product operands of `compileBroadcastWithDot`'s program:
/// ones by `1 / n`, so the chained products stay ones.
const Dot = struct {
    lhs: zml.Buffer,
    rhs: zml.Buffer,

    fn init(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, exe: *const zml.Exe) !Dot {
        const shape = exe.input_shapes[1];
        const values = try allocator.alloc(f32, @intCast(shape.count()));
        defer allocator.free(values);
        @memset(values, 1);
        var lhs: zml.Buffer = try .from(io, platform, shape, std.mem.sliceAsBytes(values), .{});
        errdefer lhs.deinit();
        @memset(values, 1 / @as(f32, @floatFromInt(shape.dim(.k))));
        return .{ .lhs = lhs, .rhs = try .from(io, platform, exe.input_shapes[2], std.mem.sliceAsBytes(values), .{}) };
    }

    fn deinit(self: *Dot) void {
        self.lhs.deinit();
        self.rhs.deinit();
    }
};

/// Replaces `rows.values` by the `rows.values` of process 0, like JAX's
/// `multihost_utils.broadcast_one_to_all`: summing the rows of a `{devices, n}`
/// array where process 0 contributes its values in one row and zeros everywhere
/// else gives every process the values of process 0. `exe` comes from
/// `compileBroadcastOneToAll`. Every process must call it in the same order,
/// since it runs a collective.
///
/// JAX shards its rows over a `processes` axis, from a mesh grouping devices by
/// process, so that each process contributes one row. Here each device holds
/// one row, which needs no such mesh: process 0's first row carries the values.
/// `rows` comes from `Rows.init` for the same `exe`, and is reused across calls:
/// process 0 writes its values to `rows.values` before the call, and every
/// process finds process 0's values there after it. With `dot`, `exe` comes from
/// `compileBroadcastWithDot` instead.
fn broadcastOneToAll(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, exe: *const zml.Exe, rows: *const Rows, dot: ?*const Dot) !void {
    stdx.debug.assert(rows.shape.dim(.n) == exe.input_shapes[0].dim(.n), "broadcastOneToAll of {d} values got rows of {d}", .{ exe.input_shapes[0].dim(.n), rows.shape.dim(.n) });

    // NVTX ranges in Nsight Systems: one per phase, under `metadata_broadcasts`.
    var span = zml.tracer.span("broadcast.upload", {});
    const t1: std.Io.Timestamp = .now(io, .awake);
    var uploaded: ?zml.Buffer = if (rows.source) |source| try uploadRows(io, platform, rows.shape, source) else null;
    defer if (uploaded) |*buffer| buffer.deinit();
    const input = uploaded orelse rows.zeros.?;
    const t2: std.Io.Timestamp = .now(io, .awake);
    span.end();

    span = zml.tracer.span("broadcast.run", {});
    var output: zml.Buffer = undefined;
    var dot_output: ?zml.Buffer = null;
    if (dot) |d| {
        var runner = try exe.runner(allocator);
        defer runner.deinit(allocator);
        var mixed: zml.Buffer = undefined;
        runner.run(io, .{ input, d.lhs, d.rhs }, .{ &output, &mixed }, .{ .wait = true });
        dot_output = mixed;
    } else {
        output = try exe.eval(allocator, io, .{input});
    }
    defer output.deinit();
    defer if (dot_output) |*mixed| mixed.deinit();
    const t3: std.Io.Timestamp = .now(io, .awake);
    span.end();

    span = zml.tracer.span("broadcast.readback", {});
    try output.toSlice(io, .init(output.shape(), std.mem.sliceAsBytes(rows.values)));
    const t4: std.Io.Timestamp = .now(io, .awake);
    span.end();
    log.info("PHASES upload={f} run={f} readback={f}", .{ t1.durationTo(t2), t2.durationTo(t3), t3.durationTo(t4) });
}

/// Uploads `rows`, this process's rows of a `{devices, n}` array of `shape`: row
/// `i` is the shard of local device `i`, like JAX's
/// `make_array_from_single_device_arrays`.
fn uploadRows(io: std.Io, platform: *const zml.Platform, shape: zml.Shape, rows: []const u32) !zml.Buffer {
    const len: usize = @intCast(shape.dim(.n));
    var shards: stdx.BoundedArray([]const u8, zml.Platform.MAX_NUM_DEVICES) = .empty;
    for (0..platform.local_devices.len) |i| shards.appendAssumeCapacity(std.mem.sliceAsBytes(rows[i * len ..][0..len]));
    return .fromShards(io, platform, shape, shards.constSlice(), .{});
}

/// This process's rows for `broadcastOneToAll` of `exe`, one per local device,
/// like the arrays JAX passes to `make_array_from_single_device_arrays`. A sum needs
/// zeros outside the source row; a collective_broadcast reads only the source
/// row, but zeros keep every row defined.
///
/// Only the source's rows change, so only the source uploads them every call.
/// The other processes upload their zeros once and pass the same device buffer
/// every call, like torch_tpu's non-root ranks, which zero their tensor on device.
///
/// The source's `values` is its first row, so the source writes its values in
/// place instead of copying them into the rows. Reading back the broadcast
/// rewrites that row with the same values.
const Rows = struct {
    /// The `{devices, n}` input of `exe`.
    shape: zml.Shape,
    /// The source's host rows, uploaded every call.
    source: ?[]u32,
    /// The other processes' zero rows, kept on device.
    zeros: ?zml.Buffer,
    /// The broadcast values: the source's first row, or the other processes'
    /// own buffer.
    values: []u32,

    fn init(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, exe: *const zml.Exe, is_source: bool) !Rows {
        const shape = exe.input_shapes[0];
        const len: usize = @intCast(shape.dim(.n));
        const rows = try allocator.alloc(u32, platform.local_devices.len * len);
        @memset(rows, 0);
        if (is_source) return .{ .shape = shape, .source = rows, .zeros = null, .values = rows[0..len] };
        defer allocator.free(rows);
        var zeros = try uploadRows(io, platform, shape, rows);
        errdefer zeros.deinit();
        const values = try allocator.alloc(u32, len);
        @memset(values, 0);
        return .{ .shape = shape, .source = null, .zeros = zeros, .values = values };
    }

    fn deinit(self: *Rows, allocator: std.mem.Allocator) void {
        if (self.source) |source| allocator.free(source) else allocator.free(self.values);
        if (self.zeros) |*zeros| zeros.deinit();
    }
};

/// Runs the chat turns of process 0 on every process: process 0 reads and
/// tokenizes each turn, then every process receives it from `turns` and runs it.
const FollowerChat = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const zml.Platform,
    session: *models.Session,
    /// `compileBroadcastOneToAll` of a turn.
    turns: *const zml.Exe,
    is_source: bool,
    /// The prompt of a single-turn run, or null for an interactive chat.
    prompt: ?[]const u8,
    tokens: std.ArrayList(u32),
    /// The large blob broadcast every turn before prefill: word 0 is the
    /// wrapping sum of the others, which the receivers check.
    metadata: ?struct { exe: *const zml.Exe, rows: *const Rows, dot: ?*const Dot, broadcasts: u32 } = null,
    /// `Rows.init` of `turns`. Its `values` hold a turn as broadcast: its token
    /// count, or `end_of_chat`, then its tokens.
    turn_rows: Rows,

    const end_of_chat = std.math.maxInt(u32);

    fn init(allocator: std.mem.Allocator, io: std.Io, platform: *const zml.Platform, session: *models.Session, turns: *const zml.Exe, is_source: bool, prompt: ?[]const u8) !FollowerChat {
        var tokens: std.ArrayList(u32) = try .initCapacity(allocator, session.maxTokens());
        errdefer tokens.deinit(allocator);
        var turn_rows: Rows = try .init(allocator, io, platform, turns, is_source);
        errdefer turn_rows.deinit(allocator);
        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .session = session,
            .turns = turns,
            .is_source = is_source,
            .prompt = prompt,
            .tokens = tokens,
            .turn_rows = turn_rows,
        };
    }

    fn deinit(self: *FollowerChat) void {
        self.turn_rows.deinit(self.allocator);
        self.tokens.deinit(self.allocator);
    }

    fn run(self: *FollowerChat) !void {
        // Only process 0 talks to the user.
        var stdout = std.Io.File.stdout().writerStreaming(self.io, &.{});
        var discarding: std.Io.Writer.Discarding = .init(&.{});
        const out: *std.Io.Writer = if (self.is_source) &stdout.interface else &discarding.writer;

        if (self.is_source and self.prompt == null) chat.initHistory();

        var turn: usize = 0;
        while (true) : (turn += 1) {
            if (self.is_source) try self.readTurn(turn);
            try broadcastOneToAll(self.allocator, self.io, self.platform, self.turns, &self.turn_rows, null);
            const message = self.turn_rows.values;
            if (message[0] == end_of_chat) return;
            const turn_tokens = message[1..][0..message[0]];
            log.info("Turn {d} from process 0: {d} tokens, first {any}", .{ turn, turn_tokens.len, turn_tokens[0..@min(turn_tokens.len, 8)] });
            if (self.metadata) |metadata| try self.broadcastMetadata(metadata.exe, metadata.rows, metadata.dot, metadata.broadcasts, turn);

            try out.writeAll("\x1b[2mprefill...\x1b[0m");
            try out.flush();
            try self.tokens.appendSlice(self.allocator, turn_tokens);
            try self.session.runPrefill(self.tokens.items);
            try out.writeAll("\r          \r");
            try out.flush();

            const decode_start: std.Io.Timestamp = .now(self.io, .awake);
            const decode_pos_before = self.tokens.items.len;
            try self.session.runDecode(&self.tokens, out);
            const decode_duration = decode_start.untilNow(self.io, .awake);
            try out.print("\n\n\x1b[36mdecode\x1b[0m \x1b[2m{f} · {:.1}tok/s\x1b[0m\n\n\n", .{
                decode_duration,
                tokensPerSecond(decode_duration, self.tokens.items.len - decode_pos_before),
            });
            try out.flush();
        }
    }

    /// Broadcasts a large blob `broadcasts` times and checks it arrived intact.
    fn broadcastMetadata(self: *FollowerChat, exe: *const zml.Exe, rows: *const Rows, dot: ?*const Dot, broadcasts: u32, turn: usize) !void {
        const blob = rows.values;
        // The NVTX range to capture with `nsys profile -c nvtx -p metadata_broadcasts`.
        var span = zml.tracer.span("metadata_broadcasts", {});
        defer span.end();
        for (0..broadcasts) |i| {
            if (self.is_source) {
                var prng: std.Random.DefaultPrng = .init(@as(u64, turn) << 32 | i);
                prng.random().bytes(std.mem.sliceAsBytes(blob[1..]));
                blob[0] = checksum(blob[1..]);
            }
            const start: std.Io.Timestamp = .now(self.io, .awake);
            try broadcastOneToAll(self.allocator, self.io, self.platform, exe, rows, dot);
            const duration = start.untilNow(self.io, .awake);
            if (blob[0] != checksum(blob[1..])) return error.MetadataCorrupted;
            log.info("Metadata broadcast {d}/{d}: {d} MiB in {f}", .{ i + 1, broadcasts, blob.len * @sizeOf(u32) / (1024 * 1024), duration });
        }
    }

    fn checksum(words: []const u32) u32 {
        var sum: u32 = 0;
        for (words) |word| sum +%= word;
        return sum;
    }

    /// Process 0 only: writes the next turn, or `end_of_chat`, into `turn_rows.values`.
    fn readTurn(self: *FollowerChat, turn: usize) !void {
        self.turn_rows.values[0] = end_of_chat;

        const turn_tokens = if (self.prompt) |prompt| b: {
            if (turn > 0) return;
            break :b try self.session.tokenizePrompt(self.allocator, prompt);
        } else b: {
            const line = line: while (true) {
                const read = c.linenoise(chat.prompt_prefix.ptr) orelse return;
                if (read[0] != 0) break :line read;
                c.linenoiseFree(read);
            } else unreachable;
            defer c.linenoiseFree(line);
            chat.rememberPrompt(line);
            const input = std.mem.sliceTo(line, 0);
            break :b if (turn == 0)
                try self.session.tokenizePrompt(self.allocator, input)
            else
                try self.session.tokenizeTurn(self.allocator, input);
        };
        defer self.allocator.free(turn_tokens);

        const max_tokens = self.session.maxTokens();
        if (self.tokens.items.len + turn_tokens.len >= max_tokens) {
            log.warn("Not enough tokens remaining ({} available, {} needed). Consider using a higher seqlen, for example: `--seqlen={d}`.", .{
                max_tokens -| self.tokens.items.len,
                turn_tokens.len,
                std.math.ceilPowerOfTwo(u32, max_tokens + 1) catch std.math.maxInt(u32),
            });
            return;
        }
        self.turn_rows.values[0] = @intCast(turn_tokens.len);
        @memcpy(self.turn_rows.values[1..][0..turn_tokens.len], turn_tokens);
    }
};

fn tokensPerSecond(duration: std.Io.Duration, tokens: u64) f64 {
    if (tokens == 0) return 0;
    const seconds = @as(f64, @floatFromInt(duration.toNanoseconds())) / 1e9;
    if (seconds <= 0) return 0;
    return @as(f64, @floatFromInt(tokens)) / seconds;
}

fn loadTokenizer(allocator: std.mem.Allocator, io: std.Io, dir: std.Io.Dir, progress: *std.Progress.Node) !zml.tokenizer.Tokenizer {
    progress.increaseEstimatedTotalItems(1);
    var node = progress.start("Loading tokenizer...", 1);
    defer node.end();
    const now: std.Io.Timestamp = .now(io, .awake);
    defer log.info("Loaded tokenizer [{f}]", .{now.untilNow(io, .awake)});
    const bytes = b: {
        const file = try dir.openFile(io, "tokenizer.json", .{});
        defer file.close(io);
        var reader = file.reader(io, &.{});
        break :b try reader.interface.readAlloc(allocator, try file.length(io));
    };
    defer allocator.free(bytes);

    return try .fromBytes(allocator, bytes);
}

fn printZmlLogo(io: std.Io, environ_map: *const std.process.Environ.Map) !void {
    const stdout = std.Io.File.stdout();
    const logo_options: zml.logo.Options = .{
        .color_support = zml.logo.detectColorSupport(io, stdout, environ_map),
    };
    var writer = stdout.writerStreaming(io, &.{});
    try writer.interface.writeAll("\n\n");
    try zml.logo.writeZmlArt(&writer.interface, logo_options);
    try writer.interface.writeAll("\n\n\n");
    try writer.interface.flush();
}

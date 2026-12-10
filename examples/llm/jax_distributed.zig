//! Multi-process text generation where process 0 drives the chat and every
//! other process follows it, like a JAX program does with
//! `multihost_utils.broadcast_one_to_all`: process 0 reads the prompt, draws
//! the sampling seed and tokenizes every turn, then hands them to the other
//! processes with a collective instead of the coordination service.
//!
//!   llm_jax_distributed --model=<path> --coordinator=10.0.0.1:8476 --process-index=0 --process-count=2 [--prompt=...]
//!   llm_jax_distributed --model=<path> --coordinator=10.0.0.1:8476 --process-index=1 --process-count=2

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
    backend: ?enum { stablehlo, cute, nki, metal } = null,
    coordinator: []const u8,
    process_index: usize,
    process_count: usize,

    pub const help =
        \\ Use llm_jax_distributed --model=<path> --coordinator=<ip:port> --process-index=<n> --process-count=<n> [options]
        \\
        \\ Run text generation over several processes. Process 0 reads the prompt and
        \\ broadcasts it to the other processes with a collective.
        \\
        \\ Options:
        \\   --model=<path>      Path to the model repository (required)
        \\   --prompt=<string>   Prompt to use for generation (default: none)
        \\   --seqlen=<number>   Sequence length (default: 2048)
        \\   --topk=<number>     Top-k sampling cutoff (default: 4)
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
    var seed_broadcast: BroadcastOneToAll = try .init(allocator, io, platform, devices_mesh, is_source, 4);
    defer seed_broadcast.deinit();
    var turn_broadcast: BroadcastOneToAll = try .init(allocator, io, platform, devices_mesh, is_source, args.seqlen + 1);
    defer turn_broadcast.deinit();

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
    var seed: [4]u32 = @bitCast(@as(u128, if (is_source) @intCast(std.Io.Clock.now(.real, io).toNanoseconds()) else 0));
    try seed_broadcast.run(allocator, io, &seed);
    log.info("Sampling seed from process 0: {x}", .{@as(u128, @bitCast(seed))});

    var session = try compiled_model.newSession(allocator, io, platform, &model_buffers, tokenizer, @bitCast(seed));
    defer session.deinit();

    var follower_chat: FollowerChat = try .init(allocator, io, &session, &turn_broadcast, args.prompt);
    defer follower_chat.deinit();
    try follower_chat.run();
}

/// A mesh with a single `devices` axis spanning every device of the job, for
/// arrays with one row per device.
fn devicesMesh(platform: *zml.Platform) !*const zml.Mesh {
    var strategy: zml.Sharding.Strategy = .init;
    for (platform.physical_mesh.axisOrder().constSlice()) |tag| strategy.addBinding(.devices, tag);
    return platform.registerMeshWithStrategy("devices", .mesh(.{ .devices = .high_bandwidth }), strategy);
}

/// Copies host values of process 0 to every process with a collective, like
/// JAX's `multihost_utils.broadcast_one_to_all`: summing the rows of a
/// `{devices, n}` array where process 0 contributes its values in one row and
/// zeros everywhere else gives every process the values of process 0.
///
/// JAX shards its rows over a `processes` axis, from a mesh grouping devices by
/// process, so that each process contributes one row. Here each device holds
/// one row, which needs no such mesh: process 0's first row carries the values.
const BroadcastOneToAll = struct {
    platform: *const zml.Platform,
    exe: zml.Exe,
    /// The `{devices, n}` input of `exe`, sharded over `devices`.
    input_shape: zml.Shape,
    is_source: bool,

    fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const zml.Platform,
        mesh: *const zml.Mesh,
        is_source: bool,
        len: u32,
    ) !BroadcastOneToAll {
        const input: zml.Tensor = .withPartitioning(.init(.{ .devices = mesh.numDevices(), .n = len }, .u32), mesh, .{ .devices = .devices });
        return .{
            .platform = platform,
            .exe = try platform.compileFn(allocator, io, psum, .{input}, .{
                .program_name = "broadcast_one_to_all",
                .meshes = &.{mesh},
            }),
            .input_shape = input.shape(),
            .is_source = is_source,
        };
    }

    fn deinit(self: *BroadcastOneToAll) void {
        self.exe.deinit();
    }

    /// Like JAX's `_psum` with `out_shardings=P()`: a replicated sum of the rows.
    fn psum(x: zml.Tensor) zml.Tensor {
        return x.sum(.devices).squeeze(.devices).withPartitioning(x.shape()._sharding.mesh.?, .{ .n = .replicated });
    }

    /// Replaces `values` by the `values` of process 0. Every process must call it
    /// in the same order, since it runs a collective.
    fn run(self: *const BroadcastOneToAll, allocator: std.mem.Allocator, io: std.Io, values: []u32) !void {
        const len: usize = @intCast(self.input_shape.dim(.n));
        stdx.debug.assert(values.len == len, "BroadcastOneToAll of {d} values got {d}", .{ len, values.len });

        // This process's rows, one per local device, like JAX's
        // `host_local_array_to_global_array`.
        const local_rows = self.platform.devices.len;
        const rows = try allocator.alloc(u32, local_rows * len);
        defer allocator.free(rows);
        @memset(rows, 0);
        if (self.is_source) @memcpy(rows[0..len], values);
        const local_shape = self.input_shape.setDim(.devices, @intCast(local_rows));

        var input: zml.Buffer = try .fromProcessLocal(io, allocator, self.platform, .init(local_shape, std.mem.sliceAsBytes(rows)), .{});
        defer input.deinit();
        var output = try self.exe.eval(allocator, io, .{input});
        defer output.deinit();
        try output.toSlice(io, .init(output.shape(), std.mem.sliceAsBytes(values)));
    }
};

/// Runs the chat turns of process 0 on every process: process 0 reads and
/// tokenizes each turn, then every process receives it from `turns` and runs it.
const FollowerChat = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    session: *models.Session,
    turns: *const BroadcastOneToAll,
    /// The prompt of a single-turn run, or null for an interactive chat.
    prompt: ?[]const u8,
    tokens: std.ArrayList(u32),
    /// A turn as broadcast: its token count, or `end_of_chat`, then its tokens.
    message: []u32,

    const end_of_chat = std.math.maxInt(u32);

    fn init(allocator: std.mem.Allocator, io: std.Io, session: *models.Session, turns: *const BroadcastOneToAll, prompt: ?[]const u8) !FollowerChat {
        var tokens: std.ArrayList(u32) = try .initCapacity(allocator, session.maxTokens());
        errdefer tokens.deinit(allocator);
        const message = try allocator.alloc(u32, session.maxTokens() + 1);
        @memset(message, 0);
        return .{
            .allocator = allocator,
            .io = io,
            .session = session,
            .turns = turns,
            .prompt = prompt,
            .tokens = tokens,
            .message = message,
        };
    }

    fn deinit(self: *FollowerChat) void {
        self.allocator.free(self.message);
        self.tokens.deinit(self.allocator);
    }

    fn run(self: *FollowerChat) !void {
        // Only process 0 talks to the user.
        var stdout = std.Io.File.stdout().writerStreaming(self.io, &.{});
        var discarding: std.Io.Writer.Discarding = .init(&.{});
        const out: *std.Io.Writer = if (self.turns.is_source) &stdout.interface else &discarding.writer;

        if (self.turns.is_source and self.prompt == null) chat.initHistory();

        var turn: usize = 0;
        while (true) : (turn += 1) {
            if (self.turns.is_source) try self.readTurn(turn);
            try self.turns.run(self.allocator, self.io, self.message);
            if (self.message[0] == end_of_chat) return;
            const turn_tokens = self.message[1..][0..self.message[0]];
            log.info("Turn {d} from process 0: {d} tokens, first {any}", .{ turn, turn_tokens.len, turn_tokens[0..@min(turn_tokens.len, 8)] });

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

    /// Process 0 only: writes the next turn, or `end_of_chat`, into `message`.
    fn readTurn(self: *FollowerChat, turn: usize) !void {
        self.message[0] = end_of_chat;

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
        self.message[0] = @intCast(turn_tokens.len);
        @memcpy(self.message[1..][0..turn_tokens.len], turn_tokens);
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

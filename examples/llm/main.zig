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
    profile: bool = false,
    benchmark_runs: u32 = 0,
    benchmark_warmup: u32 = 1,
    decode_chunk_size: u32 = 1,

    pub const help =
        \\ Use llm --model=<path> [options]
        \\
        \\ Run text generation with a model selected from `model_type` in the `config.json`.
        \\
        \\ Options:
        \\   --model=<path>      Path to the model repository (required)
        \\   --prompt=<string>   Prompt to use for generation (default: none)
        \\   --seqlen=<number>   Sequence length (default: 2048)
        \\   --topk=<number>     Top-k sampling cutoff (default: 4)
        \\   --backend=<text>    Attention backend to use ([stablehlo, cute, nki, metal], default: auto-selection)
        \\   --profile           Capture a PJRT profile for non-interactive runs and write a Perfetto trace
        \\   --benchmark-runs=<n>   Measure n independent decode runs without terminal output
        \\   --benchmark-warmup=<n> Warmup runs before measurement (default: 1)
        \\   --decode-chunk-size=<n> Llama greedy token steps per graph (1–16, default: 1)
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
    if (args.decode_chunk_size < 1 or args.decode_chunk_size > 16) return error.InvalidDecodeChunkSize;
    if (args.decode_chunk_size > 1 and args.topk != 1) return error.DecodeChunksRequireGreedySampling;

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
    const platform: *zml.Platform = try .auto(allocator, io, .{});
    defer platform.deinit(allocator, io);

    log.info("\n{f}", .{platform.fmtVerbose()});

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
        .decode_chunk_size = args.decode_chunk_size,
        .sampling_strategy = .{
            .topk = args.topk,
        },
    };

    var model = try models.LoadedModel.load(allocator, io, repo, store.view(), generation);
    defer model.deinit(allocator);
    if (args.decode_chunk_size > 1 and std.meta.activeTag(model) != .llama) return error.DecodeChunksRequireLlama;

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

    // Load buffers after the model compilation to be sure to give enough room to the autotune.
    var model_buffers = try models.LoadedModel.loadBuffers(&model, allocator, io, platform, &store, &progress);
    defer model.unloadBuffers(&model_buffers, allocator);

    progress.end();

    //
    // We're ready to go! Let's start a chat...
    //
    try printZmlLogo(init.io, init.environ_map);

    const interactive = args.prompt == null;
    const prompt = if (args.prompt) |prompt_arg| b: {
        break :b try allocator.dupe(u8, prompt_arg);
    } else b: {
        chat.initHistory();
        const line = c.linenoise(chat.prompt_prefix) orelse return;
        defer c.linenoiseFree(line);
        chat.rememberPrompt(line);
        break :b try allocator.dupe(u8, std.mem.sliceTo(line, 0));
    };
    defer allocator.free(prompt);

    if (args.benchmark_runs != 0) {
        const total_runs = args.benchmark_warmup + args.benchmark_runs;
        var total_ns: u64 = 0;
        var total_steps: u64 = 0;
        var reference_hash: ?u64 = null;
        for (0..total_runs) |run| {
            var benchmark_chat = try chat.Chat.init(allocator, init.io, platform, tokenizer, compiled_model, &model_buffers);
            defer benchmark_chat.deinit();
            const result = try benchmark_chat.benchmarkOnce(prompt);
            if (reference_hash) |hash| {
                if (hash != result.token_hash) return error.NonDeterministicBenchmark;
            } else reference_hash = result.token_hash;
            const warmup = run < args.benchmark_warmup;
            log.info("benchmark run={} warmup={} decode_steps={} generated_tokens={} elapsed_ns={} ns_per_step={d:.0} token_hash={x} graph_calls={} computed_decode_steps={}", .{
                run,                                                                                       warmup,            result.decode_steps, result.generated_tokens,      result.elapsed_ns,
                @as(f64, @floatFromInt(result.elapsed_ns)) / @as(f64, @floatFromInt(result.decode_steps)), result.token_hash, result.graph_calls,  result.computed_decode_steps,
            });
            if (!warmup) {
                total_ns += result.elapsed_ns;
                total_steps += result.decode_steps;
            }
        }
        log.info("benchmark summary runs={} decode_steps={} elapsed_ns={} steps_per_second={d:.2}", .{
            args.benchmark_runs,                                                            total_steps, total_ns,
            1e9 * @as(f64, @floatFromInt(total_steps)) / @as(f64, @floatFromInt(total_ns)),
        });
        return;
    }

    var llm_chat = try chat.Chat.init(
        allocator,
        init.io,
        platform,
        tokenizer,
        compiled_model,
        &model_buffers,
    );
    defer llm_chat.deinit();

    if (interactive) {
        try llm_chat.runInteractive(prompt);
    } else {
        try llm_chat.runOnce(prompt, .{
            .profile = args.profile,
        });
    }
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

pub fn printZmlLogo(io: std.Io, environ_map: *const std.process.Environ.Map) !void {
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

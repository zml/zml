//! Checkpoint loading. `Loader.load` takes a whole model: it checks every
//! tensor and program input once, starts compiling the programs that compute
//! some of its tensors (`Source.bindProgram`), publishes every tensor the
//! loader fills itself, publishes the programs' inputs in groups, runs each
//! group's programs on the caller's task once its inputs landed, and retires
//! everything. Backends only read sources into buffers; lookup, compilation,
//! admission and execution stay in this shared front end. The contract is in
//! the pub doc comments below; docs/learn/loader.md is the user guide.
//!
//! Map; each rule is stated once, where it is implemented:
//! - `start` pairs the model's tensors with their bindings (`prepareModel`)
//!   and checks every tensor and program input once, before anything is
//!   published. `prepareSpec`, the one check of what the backends trust
//!   (`backend.LoadSpec`), lowers each bound source to byte parts
//!   (`Source.Placed.lower`), expanded into their runs when the spec allows
//!   it (`max_part_runs`). The tensors the loader fills go out as one
//!   submission.
//! - The tensors programs compute are queued in groups (`queueGroups`).
//!   `wait` publishes each group once its programs compiled and no other
//!   group is pending (`admit`), and `retireOldest` runs the group's
//!   programs once its inputs landed.
//! - Only `Source` makes bindings, and its pieces are disjoint by
//!   construction: nothing here checks that (Source's tests do).
const std = @import("std");
const builtin = @import("builtin");

const meta = @import("zml/meta");
const pjrt = @import("pjrt");
const VFS = @import("vfs");

const buffer_mod = @import("../buffer.zig");
const Buffer = buffer_mod.Buffer;
const Compiler = @import("../Compiler.zig");
const Exe = @import("../exe.zig").Exe;
const mem = @import("../mem.zig");
const Bufferized = mem.Bufferized;
const ops = @import("../ops.zig");
const platform_mod = @import("../platform.zig");
const Platform = platform_mod.Platform;
const safetensors = @import("../safetensors.zig");
const Shape = @import("../shape.zig").Shape;
const Sharding = @import("../Sharding.zig");
const Tensor = @import("../tensor.zig").Tensor;
const testing = @import("../testing.zig");
const backend = @import("backend.zig");
const Backend = backend.Backend;
const LoadPart = backend.LoadPart;
const LoadSpec = backend.LoadSpec;
const DeviceBytes = backend.DeviceBytes;
const load_log = @import("log.zig").load;
const ShardGrid = @import("ShardGrid.zig");
const TensorStore = @import("TensorStore.zig");
const Memory = TensorStore.Memory;

const PrepareError = std.mem.Allocator.Error || error{InvalidBinding};

/// Loads models from their checkpoint sources. A value: `init` returns at
/// once and warms the device allocators and backend asynchronously.
///
/// What it borrows. The platform outlives the loader and every buffer it
/// loads. `io`, and the VFS behind it, outlive the loader: its tasks run on
/// `io`, and the direct backend opens each source file through it and keeps
/// it open until `deinit`, under a copy of the file's path, so nothing of
/// the store is kept past `load`. `load` borrows the model, `buffers`,
/// `store`, and `progress` for the duration of the call. The loaded buffers
/// are the caller's and outlive the loader.
///
/// Call `load` serially on the owning task; source reads and transfers run
/// concurrently inside the backend, and program compiles run on tasks of
/// their own (or inline when `io` cannot run one concurrently). A single
/// `Loader` may be reused across sequential `load` calls against the same
/// or distinct `TensorStore`s.
///
/// What fails. Every error of `load` fails the loader: active backend work is
/// aborted and drained before returning, queued program groups are dropped
/// without running, and every later `load` returns the first error. Each
/// failure is logged once, at `err`, where it is detected, except plain
/// allocator `OutOfMemory` and `Canceled`, which log at `debug`.
/// A model whose bindings are wrong is `InvalidBinding`, logged with the
/// tensor's field path, the key its source reads (none for a source that
/// reads nothing or a run inside a byte), and the rule it breaks — or for a
/// program whose output differs, the program's name and the shape it
/// computes; buffers shaped unlike the model (`mem.pairBufferized`) too,
/// logged with the field path where they differ. Other errors a caller can
/// act on: a missing checkpoint file is `FileNotFound`; a denied one
/// `AccessDenied` locally and `PermissionDenied` remotely; a file that ends
/// inside a tensor `UnexpectedEndOfFile`; host memory the backend cannot
/// allocate, pin or fit under its mapped ceiling `OutOfMemory`; device
/// memory exhaustion PJRT's `ResourceExhausted`; an io that cannot run the
/// loader's tasks concurrently `ConcurrencyUnavailable`. The rest (PJRT,
/// the compiler, a remote that failed) passes through as its source names
/// it.
pub const Loader = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const Platform,
    /// `init`'s task, which warms the device allocators and creates the
    /// backend, until the first `load` awaits it.
    setup: ?std.Io.Future(anyerror!Backend),
    /// What `setup` created; null before the first `load`, and after a
    /// failed set-up.
    backend: ?Backend = null,
    /// `Options.program_group_bytes`.
    program_group_bytes: usize,
    /// The programs of the active load, each compiled once.
    programs: std.ArrayList(*CompiledProgram) = .empty,
    /// Program groups queued and not yet published, oldest first.
    queued: std.Deque(Group) = .empty,
    /// Submissions published and not yet retired, oldest first.
    pending: std.Deque(PendingSubmission) = .empty,
    /// The first error; every later call returns it.
    failure: ?anyerror = null,
    /// Whether admission measures the room (`admit`): the backend counts its
    /// allocations (`Backend.unallocatedBytes`) and every device reported an
    /// allocator limit at the first `load`.
    measured: bool,
    stats: Stats = .{},

    pub const Options = struct {
        /// The checkpoint's path or URI, read by `init` only, which copies a
        /// local one the VFS may read direct for the set-up task
        /// (`backend.Options.checkpoint`). When `io` is a VFS, the VFS
        /// backend serving it sizes the reads (`VFS.readHints`), and the
        /// direct backend decides at set-up how such a local one's files
        /// read, and places its pinned memory for that
        /// (`direct_loader.Loader.create`). Null, or a plain `io`: local
        /// sizing, pinned memory near the devices.
        checkpoint: ?[]const u8 = null,
        /// Concurrent source reads, 1 to `max_read_parallelism`, fixed for
        /// the load. Null: 16 for a local checkpoint, 32 for a high-latency
        /// one. The direct backend may lower it to fit its pinned memory
        /// (logged at debug).
        read_parallelism: ?usize = null,
        /// The direct backend's DMA block, at most 32 MiB, and a multiple of
        /// `VFS.direct_io_alignment` when `io` is a VFS and `direct_io` is
        /// not `off`. Null: calibration picks one of
        /// `dma_calibration.default_block_sizes`, which suits every measured
        /// host. A tuning knob, ignored by the buffered backend; `init`
        /// refuses a block the checkpoint's reads cannot use.
        dma_block_size: ?usize = null,
        /// Direct I/O for local source files, decided once per file per
        /// loader (`VFS.DirectIo` for the page-cache trade-off). Nothing
        /// changes when `io` is not a VFS.
        direct_io: VFS.DirectIo = .auto,
        /// Output bytes of the program tensors one group holds at most, one
        /// tensor at least. A group's inputs are read together and freed
        /// once its programs ran.
        program_group_bytes: usize = 8 << 30,

        /// The default read widths by latency class, from the recorded width
        /// sweeps. Local sources knee at 12 to 16 on every host measured: the
        /// B70 peaks at 12 to 16 and loses 11% at 24, one MI300X prefers 12,
        /// the RTX 5090 host 16 over 12, and the GB300 plateau from 12 to 48
        /// has 16 within 5% of its best rung, so 16 is the width with the
        /// smallest regret. Remote sources plateau from 24 to 32: hf:// reads
        /// 32 and 64 alike and AWS was flat from 24, while pinned memory grows
        /// with the width (32 x 32 MiB requests pin 1.5 GiB).
        const local_read_parallelism: usize = 16;
        const high_latency_read_parallelism: usize = 32;
    };

    /// Concurrent source reads at most (`Options.read_parallelism`).
    pub const max_read_parallelism: usize = 128;

    /// Checks `opts` and returns at once. Warming the device allocators and
    /// creating the backend (for the direct one: DMA calibration and the
    /// pinned pre-growth) run on a task of the loader's own, or here when
    /// `io` has no concurrency; the first `load` waits for that task and
    /// returns its error. A read width or a block size out of range, a
    /// block that is not a multiple of the direct-I/O alignment
    /// (`Options.dma_block_size`), a checkpoint whose scheme the VFS does
    /// not serve, a block calibration may select whose request (the read
    /// chunk rounded up to whole blocks) passes 32 MiB, or a request too
    /// short for a widened direct read is `InvalidOptions`, logged. A copy
    /// of the path of a local checkpoint the VFS may read direct
    /// (`Options.checkpoint`) that cannot be allocated is `OutOfMemory`,
    /// unlogged.
    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        opts: Options,
    ) error{ InvalidOptions, OutOfMemory }!Loader {
        var backend_opts = try backendOptions(io, opts);
        if (backend_opts.checkpoint) |path| backend_opts.checkpoint = try allocator.dupe(u8, path);
        errdefer if (backend_opts.checkpoint) |path| allocator.free(path);
        const setup_args = .{ allocator, io, platform, backend_opts };
        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .setup = io.concurrent(setUp, setup_args) catch io.async(setUp, setup_args),
            .program_group_bytes = opts.program_group_bytes,
            .measured = false,
        };
    }

    /// Test-only constructor pinned to the buffered backend so front-end tests
    /// can exercise both backends once the direct backend is added.
    fn initBuffered(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        opts: Options,
    ) error{InvalidOptions}!Loader {
        if (!builtin.is_test) @compileError("Loader.initBuffered is for tests");
        var backend_opts = try backendOptions(io, opts);
        backend_opts.checkpoint = null;
        const setup_args = .{ allocator, io, platform, backend_opts };
        return .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .setup = io.concurrent(setUpBuffered, setup_args) catch io.async(setUpBuffered, setup_args),
            .program_group_bytes = opts.program_group_bytes,
            .measured = false,
        };
    }

    /// `init`'s task: the device allocators warmed, then the backend. It
    /// owns `opts.checkpoint`, `init`'s copy, and runs to its end even when
    /// `deinit` cancels it.
    fn setUp(allocator: std.mem.Allocator, io: std.Io, platform: *const Platform, opts: backend.Options) anyerror!Backend {
        defer if (opts.checkpoint) |path| allocator.free(path);
        platform.warmupDeviceAllocators(io) catch |err| {
            load_log.failure(err, "warm the device allocators", .{});
            return err;
        };
        return Backend.init(allocator, io, platform, opts);
    }

    fn setUpBuffered(allocator: std.mem.Allocator, io: std.Io, platform: *const Platform, opts: backend.Options) anyerror!Backend {
        defer if (opts.checkpoint) |path| allocator.free(path);
        platform.warmupDeviceAllocators(io) catch |err| {
            load_log.failure(err, "warm the device allocators", .{});
            return err;
        };
        return .{ .buffered = try @import("buffered_loader.zig").Loader.create(allocator, io, platform, opts) };
    }

    /// Waits for `init`'s task the first time: its backend, then whether
    /// admission can measure the devices; or its error, for the caller to
    /// fail the loader with.
    fn awaitSetup(self: *Loader) !void {
        const setup = if (self.setup) |*task| task else return;
        const result = setup.await(self.io);
        self.setup = null;
        self.backend = try result;
        self.measured = self.probeMemory();
    }

    /// Cancels `init`'s task when no `load` awaited it, destroying what it
    /// built, and destroys the backend: its host memory, its workers and the
    /// files it keeps open, closed through `io`. The buffers it loaded stay
    /// the caller's.
    pub fn deinit(self: *Loader) void {
        if (self.loadsStarted()) std.debug.panic("Loader.deinit called with in-flight loads still active", .{});
        self.stats.logAdmission(self.measured);
        self.queued.deinit(self.allocator);
        self.pending.deinit(self.allocator);
        self.programs.deinit(self.allocator);
        if (self.setup) |*setup| {
            if (setup.cancel(self.io)) |backend_| backend_.destroy() else |_| {}
        }
        if (self.backend) |backend_| backend_.destroy();
        self.* = undefined;
    }

    /// Whether loads are started and neither waited for nor canceled.
    fn loadsStarted(self: *const Loader) bool {
        return self.queued.len != 0 or self.pending.len != 0 or self.programs.items.len != 0;
    }

    /// Whether the backend counts its allocations and every device reports
    /// an allocator limit (`measured`). Decided once: the CPU plugin logs an
    /// unimplemented warning on every stats call, so admission never asks a
    /// device that answered nothing.
    fn probeMemory(self: *const Loader) bool {
        if (self.backend.?.unallocatedBytes() == null) return false;
        for (self.platform.devices) |device| {
            if (device.memoryStats().bytes_limit == null) return false;
        }
        return true;
    }

    /// Loads every tensor of `model` into its buffer in `buffers`, as `store`
    /// binds it, and waits until all buffers are populated.
    ///
    /// Each tensor is placed by its shape's sharding (replicated without a
    /// mesh), into the memory its binding names, assembled from the pieces of
    /// its source (`Source.Placed.bind`) with every byte no piece covers set
    /// to zero. Every tensor is checked once before anything is published: an
    /// unbound tensor, an empty source, a run starting or ending inside a
    /// byte, strided parts into host memory, a slice along an inner axis, a
    /// broadcast or a transpose whose source range does not fit the direct
    /// backend's smallest read (the checkpoint's read chunk, 8 MiB locally,
    /// rounded up to whole blocks of the smallest it may pick, 8 MiB or a
    /// pinned `dma_block_size`), a sub-byte last dimension that does not pack
    /// into whole bytes, an incompatible mesh placement, or a host kind
    /// the platform cannot take fails with `error.InvalidBinding`.
    ///
    /// `buffers` must be `mem.bufferize` of `model`, with every buffer empty.
    /// A structural mismatch (`mem.pairBufferized`) fails with
    /// `error.InvalidBinding` before any buffer is written; a buffer that
    /// already holds shards panics. After any error every buffer is either
    /// empty or holds whole shards so `mem.deinitBufferized` frees the tree
    /// cleanly.
    ///
    /// Note on cancellation: retiring backend batches (`awaitBatch`) is
    /// uncancelable because backend workers borrow each batch's specs until
    /// they exit. A caller wrapping `load` in a concurrent task cannot abort
    /// an active backend read early via `future.cancel`; instead, call
    /// `Loader.init` before building/compiling the model so allocator warmup
    /// and backend setup overlap with compilation.
    ///
    /// The first `load` awaits `init`'s setup task and fails with its error.
    /// Once a `load` succeeds, freed device memory (program inputs and
    /// temporaries among it) is released back to the devices
    /// (`Platform.releaseFreedDeviceMemory`), and the same `Loader` can be
    /// reused for subsequent sequential `load` calls with the same or
    /// different `TensorStore`s, logging one summary info line per `load`.
    pub fn load(
        self: *Loader,
        model: anytype,
        buffers: *Bufferized(@TypeOf(model.*)),
        store: *const TensorStore,
        progress: std.Progress.Node,
    ) !void {
        try self.start(model, buffers, store, progress);
        try self.wait();
    }

    /// Gives up on everything started: aborts the backend (queued reads are
    /// dropped, reads in flight finish) and retires the pending submissions.
    /// Kept private for internal cleanup and white-box tests.
    fn cancel(self: *Loader) void {
        if (self.loadsStarted()) self.fail(error.Canceled);
    }

    /// Starts loading every tensor of `model` into `buffers` as one
    /// submission; paired internally with `wait` by `load`.
    fn start(
        self: *Loader,
        model: anytype,
        buffers: *Bufferized(@TypeOf(model.*)),
        store: *const TensorStore,
        progress: std.Progress.Node,
    ) !void {
        if (self.failure) |err| return err;
        self.startModel(model, buffers, store, progress) catch |err| {
            self.fail(err);
            return err;
        };
    }

    fn startModel(
        self: *Loader,
        model: anytype,
        buffers: *Bufferized(@TypeOf(model.*)),
        store: *const TensorStore,
        progress: std.Progress.Node,
    ) !void {
        try self.awaitSetup();
        // Give back what was freed before this load (compile scratch, the
        // set-up's calibration buffers), so that admission's room does not
        // count it and the load's peak does not include it.
        self.platform.releaseFreedDeviceMemory();
        // The load's time starts once the set-up is done and the freed
        // memory given back.
        self.stats.begin(self.io);
        var prepared = try prepareModel(self.allocator, self.platform, self.backend.?, store, model, buffers);
        errdefer prepared.arena.deinit();
        var items = prepared.specs.len;
        for (prepared.computed) |item| items += item.compute.inputs.len;
        progress.increaseEstimatedTotalItems(items);
        // Queued first: their programs compile while the rest is read.
        try self.queueGroups(prepared.computed, progress);
        if (prepared.specs.len == 0) {
            prepared.arena.deinit();
            return;
        }
        try self.submit(prepared.specs, prepared.arena, &.{}, @splat(0), progress);
    }

    /// Publishes queued program groups oldest first, retires every submission
    /// in publish order (running each group's programs once its inputs land),
    /// releases freed device memory back to the devices
    /// (`Platform.releaseFreedDeviceMemory`), and logs one summary line.
    fn wait(self: *Loader) !void {
        if (self.failure) |err| return err;
        const started = self.loadsStarted();
        self.drain() catch |err| {
            self.fail(err);
            return err;
        };
        self.releasePrograms();
        if (started) self.platform.releaseFreedDeviceMemory();
    }

    fn drain(self: *Loader) !void {
        var groups: usize = 0;
        var tensors: usize = 0;
        while (self.queued.popFront()) |group| {
            tensors += group.calls.len;
            try self.publish(group);
            groups += 1;
        }
        while (self.pending.len != 0) try self.retireOldest(.run);
        self.stats.end(self.io, .{ .tensors = tensors, .programs = self.programs.items.len, .groups = groups });
    }

    /// Records `err` unless the loader failed already, and gives up on
    /// everything started. The one writer of `failure`.
    fn fail(self: *Loader, err: anyerror) void {
        if (self.failure == null) self.failure = err;
        while (self.queued.popFront()) |group| group.deinit(self.allocator);
        // Nothing still pending can succeed.
        if (self.pending.len != 0) self.backend.?.abort();
        while (self.pending.len != 0) self.retireOldest(.discard) catch {};
        self.releasePrograms();
        // Nothing is left started, which `cancel` and `deinit` rest on.
        std.debug.assert(!self.loadsStarted());
    }

    /// Queues the tensors of `computed`, in model order, in groups of at
    /// most `program_group_bytes` of outputs, one tensor at least: the
    /// inputs of one layer's experts, adjacent in the checkpoint, are read
    /// together.
    fn queueGroups(self: *Loader, computed: []const Computed, progress: std.Progress.Node) !void {
        var first: usize = 0;
        while (first < computed.len) {
            var end = first + 1;
            var bytes = computed[first].shape.byteSize();
            while (end < computed.len and bytes + computed[end].shape.byteSize() <= self.program_group_bytes) : (end += 1) {
                bytes += computed[end].shape.byteSize();
            }
            try self.queued.ensureUnusedCapacity(self.allocator, 1);
            self.queued.pushBackAssumeCapacity(try self.prepareGroup(computed[first..end], progress));
            first = end;
        }
    }

    /// The group computing `computed`: each tensor's program, the input
    /// shells it runs over and the specs that fill them, one per input,
    /// checked as `start` checks every spec (`prepareSpec`) before the
    /// program's compile starts, which packs their shapes.
    fn prepareGroup(self: *Loader, computed: []const Computed, progress: std.Progress.Node) PrepareError!Group {
        var arena: std.heap.ArenaAllocator = .init(self.allocator);
        errdefer arena.deinit();
        const calls = try self.allocator.alloc(Call, computed.len);
        var prepared: usize = 0;
        errdefer {
            for (calls[0..prepared]) |*call| call.deinit(self.allocator);
            self.allocator.free(calls);
        }
        var specs: std.ArrayList(LoadSpec) = .empty;
        for (computed, calls) |item, *call| {
            const inputs = try self.allocator.alloc(Buffer, item.compute.inputs.len);
            errdefer self.allocator.free(inputs);
            for (item.compute.inputs, inputs, 0..) |source, *input, index| {
                input.* = .{ ._platform = self.platform, ._shape = source.shape, ._shards = .empty };
                const target: Target = .{ .path = item.path, .shape = item.shape, .input = .{ .index = index, .shape = source.shape } };
                const spec = try prepareSpec(arena.allocator(), self.platform, self.backend.?, target, source, .default, input);
                try specs.append(arena.allocator(), spec);
            }
            const compiled = try self.compiledProgram(item.compute, item.shape);
            call.* = .{ .path = try arena.allocator().dupe(u8, item.path), .program = compiled, .inputs = inputs, .output = item.output };
            prepared += 1;
        }
        return .{ .calls = calls, .specs = specs.items, .arena = arena, .progress = progress };
    }

    /// The compiled program computing a tensor of `output` from `compute`:
    /// one started already for an equal program over the same placed
    /// shapes, else a compile started now.
    fn compiledProgram(self: *Loader, compute: TensorStore.Binding.Compute, output: Shape) std.mem.Allocator.Error!*CompiledProgram {
        for (self.programs.items) |compiled| {
            if (compiled.compute.sameExecutable(compiled.output, .{ .compute = compute, .output = output })) return compiled;
        }
        try self.programs.ensureUnusedCapacity(self.allocator, 1);
        const compiled = try CompiledProgram.start(self.allocator, self.io, self.platform, compute, output);
        self.programs.appendAssumeCapacity(compiled);
        return compiled;
    }

    fn releasePrograms(self: *Loader) void {
        for (self.programs.items) |compiled| compiled.destroy(self.allocator, self.io);
        self.programs.clearRetainingCapacity();
    }

    /// Publishes `group` once its programs compiled and the devices have
    /// room for it: its calls and its specs' arena move to the pending
    /// submission, or are freed when this fails.
    fn publish(self: *Loader, group: Group) !void {
        errdefer group.deinit(self.allocator);
        const started: std.Io.Timestamp = .now(self.io, .awake);
        for (group.calls) |call| try call.program.await(self.io, self.platform);
        self.stats.compile_wait_ns +|= @intCast(started.untilNow(self.io, .awake).toNanoseconds());
        const execution = try self.admit(group.calls);
        try self.submit(group.specs, group.arena, group.calls, execution, group.progress);
    }

    /// Retires pending submissions, oldest first, until the group of
    /// `calls` fits the room every device reports (`admission.room`), or no
    /// program group is pending: a bulk load frees nothing, and goes out
    /// first so that every group is admitted with it counted. A group costs
    /// its inputs, its outputs and the largest of its programs' temporaries
    /// on each device, since they run one after the other. Once nothing can
    /// be retired for it, the room is read again after the freed device
    /// memory is given back (`Platform.releaseFreedDeviceMemory`: an
    /// allocator may count it in use until then), and the group goes
    /// whatever its size (`Stats.beyond_room`), since the room is an
    /// estimate and can read low. One that does not fit a device fails its
    /// allocation or its execution with the device's error; a smaller
    /// `Options.program_group_bytes` makes smaller groups. Without memory
    /// measurement (`measured`: a device reports no limit, as CPU's, or the
    /// backend does not count its allocations, as the buffered one) one
    /// program group is in flight at a time. Returns the group's output and
    /// temporary bytes per device, zero while unmeasured.
    fn admit(self: *Loader, calls: []const Call) !DeviceBytes {
        var inputs: DeviceBytes = @splat(0);
        var execution: DeviceBytes = @splat(0);
        var room: ?DeviceBytes = null;
        if (self.measured) {
            var temporaries: DeviceBytes = @splat(0);
            for (calls) |call| {
                const exe = &call.program.exe.?;
                for (exe.input_shapes) |shape| addPlacementBytes(&inputs, self.platform, shape);
                // The output's memory space is the program's to choose; it is
                // charged to the devices like the default space.
                addPlacementBytes(&execution, self.platform, exe.output_shapes[0]);
                // The group's programs run one after the other, so only the
                // largest temporaries are live at once.
                const temp = self.compiledTempBytes(exe);
                const output_mesh = self.platform.placedShape(exe.output_shapes[0])._sharding.mesh.?;
                for (output_mesh.devicesInCanonicalOrder()) |device| temporaries[device.id] = @max(temporaries[device.id], temp);
            }
            for (&execution, temporaries) |*bytes, temp| bytes.* +|= temp;
            room = self.readRoom();
        }
        var retired: usize = 0;
        while (room == null or !self.fits(&room.?, &inputs, &execution)) : (retired += 1) {
            if (!self.programGroupPending()) {
                // Nothing is left to retire, but the retired groups' inputs
                // may still count as in use: read the room again once the
                // devices have them back. The group then goes, beyond the
                // room if the room is still short.
                if (room != null) {
                    self.platform.releaseFreedDeviceMemory();
                    room = self.readRoom();
                }
                break;
            }
            try self.retireOldest(.run);
            if (self.measured) room = self.readRoom();
        }
        const beyond_room = room != null and !self.fits(&room.?, &inputs, &execution);
        self.stats.admission_retires += retired;
        if (beyond_room) self.stats.beyond_room += 1;
        if (retired != 0 or beyond_room) {
            // Unmeasured, the group's bytes are not computed: only the retires are logged.
            if (self.measured) {
                const n = self.platform.devices.len;
                // A device that stopped reporting its limit shows no room.
                const rooms: DeviceBytes = room orelse @splat(0);
                const pending = self.pendingExecution();
                // The device the fit is decided on: the short one when the
                // group goes beyond the room.
                const device = admission.tightest(.{
                    .rooms = rooms[0..n],
                    .pending = pending[0..n],
                    .inputs = inputs[0..n],
                    .execution = execution[0..n],
                });
                load_log.debug("execute admission: retired={d} before submission {d}: measured=true, beyond_room={}, device {d} room={Bi:.2} pending_execution={Bi:.2} inputs={Bi:.2} execution={Bi:.2}", .{
                    retired,
                    self.stats.submissions,
                    beyond_room,
                    device,
                    rooms[device],
                    pending[device],
                    inputs[device],
                    execution[device],
                });
            } else {
                load_log.debug("execute admission: retired={d} before submission {d}: measured=false", .{ retired, self.stats.submissions });
            }
        }
        return execution;
    }

    /// Whether a group of `inputs` and `execution` fits beside the pending
    /// program groups in `room`, on every device.
    fn fits(self: *const Loader, room: *const DeviceBytes, inputs: *const DeviceBytes, execution: *const DeviceBytes) bool {
        const n = self.platform.devices.len;
        const pending = self.pendingExecution();
        return admission.admits(.{
            .rooms = room[0..n],
            .pending = pending[0..n],
            .inputs = inputs[0..n],
            .execution = execution[0..n],
        });
    }

    /// Output and temporary bytes of the pending program groups, per
    /// device: what retiring them will take before it frees anything.
    fn pendingExecution(self: *const Loader) DeviceBytes {
        var sum: DeviceBytes = @splat(0);
        var it = self.pending.iterator();
        while (it.nextPtr()) |submission| {
            for (&sum, submission.execution) |*bytes, more| bytes.* +|= more;
        }
        return sum;
    }

    /// Whether a program group is pending: only retiring one frees room
    /// for the next (a bulk load's buffers stay).
    fn programGroupPending(self: *const Loader) bool {
        var it = self.pending.iterator();
        while (it.nextPtr()) |submission| {
            if (submission.calls.len != 0) return true;
        }
        return false;
    }

    /// The room each device reports now; null when one reports no memory
    /// limit.
    fn readRoom(self: *Loader) ?DeviceBytes {
        const n = self.platform.devices.len;
        const unallocated = self.backend.?.unallocatedBytes() orelse
            @panic("Loader.readRoom expects a backend that counts its allocations (probeMemory)");
        var room: DeviceBytes = undefined;
        for (room[0..n], self.platform.devices, unallocated[0..n]) |*out, device, device_unallocated| {
            const reported = device.memoryStats();
            out.* = admission.room(.{
                .limit = reported.bytes_limit,
                .in_use = reported.bytes_in_use,
                .unallocated = device_unallocated,
                .reserve = admission.reserve_bytes,
            }) orelse return null;
            self.stats.min_room_seen = @min(self.stats.min_room_seen orelse out.*, out.*);
        }
        return room;
    }

    /// Temporaries the executable takes on each of its devices, from its
    /// compiled memory stats (per partition, i.e. per device). Zero when
    /// the plugin cannot answer.
    fn compiledTempBytes(self: *Loader, exe: *const Exe) u64 {
        const api = self.platform.pjrt_api;
        const pjrt_executable = exe.exe.executable(api) catch |err| return self.tempUnavailable(err);
        defer pjrt_executable.deinit(api);
        const stats = pjrt_executable.getCompiledMemoryStats(api) catch |err| return self.tempUnavailable(err);
        return stats.temp_size_in_bytes;
    }

    fn tempUnavailable(self: *Loader, err: pjrt.ApiError) u64 {
        if (!self.stats.temp_unavailable_logged) {
            self.stats.temp_unavailable_logged = true;
            load_log.debug("executable memory stats unavailable ({s}): temporaries counted as zero", .{@errorName(err)});
        }
        return 0;
    }

    /// One submission over `specs`, which live in `arena`. Takes `arena` and
    /// `calls` once the submission is published; on failure the caller still
    /// owns them. `execution` is a program group's output and temporary
    /// bytes per device (`admit`), zero for a bulk load.
    fn submit(
        self: *Loader,
        specs: []const LoadSpec,
        arena: std.heap.ArenaAllocator,
        calls: []Call,
        execution: DeviceBytes,
        progress: std.Progress.Node,
    ) !void {
        // One spec per destination, however many parts fill it: its bytes
        // count once.
        var logical_bytes: usize = 0;
        for (specs) |spec| logical_bytes += spec.shape.byteSize();
        try self.pending.ensureUnusedCapacity(self.allocator, 1);
        const submission = try self.backend.?.submit(specs, progress);
        self.pending.pushBackAssumeCapacity(.{
            .submission = submission,
            .arena = arena,
            .calls = calls,
            .execution = execution,
            .logical_bytes = logical_bytes,
        });
        self.stats.submissions += 1;
    }

    /// Retires the oldest pending submission: waits for its reads and
    /// transfers, runs its programs or discards them, frees its inputs
    /// either way and counts its bytes once they ran.
    fn retireOldest(self: *Loader, programs: enum { run, discard }) !void {
        var oldest = self.pending.popFront().?;
        defer self.release(&oldest);
        try self.backend.?.await(oldest.submission);
        if (programs == .discard) return;
        for (oldest.calls) |*call| {
            call.execute(self.allocator, self.io) catch |err| {
                const target: Target = .{ .path = call.path, .shape = call.program.output };
                load_log.failure(err, "run program {s} computing {f}: inputs={d}", .{ call.program.name(), target, call.inputs.len });
                return err;
            };
        }
        self.stats.bytes_loaded += oldest.logical_bytes;
    }

    fn release(self: *Loader, oldest: *PendingSubmission) void {
        oldest.arena.deinit();
        for (oldest.calls) |*call| call.deinit(self.allocator);
        self.allocator.free(oldest.calls);
    }
};

/// The loader's counters: read only by logs and tests; nothing here
/// decides.
const Stats = struct {
    /// When the active load started; reset by `end`.
    started_at: ?std.Io.Timestamp = null,
    /// Logical bytes of the submissions retired with execution in the
    /// current/last load: each destination's shape once, so a composite tensor
    /// counts its padding and not its sources one by one, and a program group
    /// counts its inputs.
    bytes_loaded: usize = 0,
    /// How long publishing waited for compiles in the current/last load.
    compile_wait_ns: u64 = 0,
    /// Submissions published since `init`.
    submissions: usize = 0,
    /// Submissions retired to admit a program group, bulk loads included.
    admission_retires: usize = 0,
    /// The least room a device reported since `init`; null while nothing
    /// was measured.
    min_room_seen: ?u64 = null,
    /// Program groups admitted beyond the measured room since `init`:
    /// nothing was left to retire for them.
    beyond_room: usize = 0,
    /// Whether `tempUnavailable` logged that the plugin gives no compiled
    /// memory stats: once per loader.
    temp_unavailable_logged: bool = false,

    fn begin(self: *Stats, io: std.Io) void {
        if (self.started_at != null) return;
        self.started_at = .now(io, .awake);
        self.bytes_loaded = 0;
    }

    /// Logs the load's summary info line, unless nothing was started, and ends
    /// the load's timing: `programs` programs computed `tensors` tensors in
    /// `groups` groups.
    fn end(self: *Stats, io: std.Io, computed: struct { tensors: usize, programs: usize, groups: usize }) void {
        const started_at = self.started_at orelse return;
        const took = started_at.untilNow(io, .awake);
        const seconds = @as(f64, @floatFromInt(@max(took.nanoseconds, 1))) / std.time.ns_per_s;
        const rate: u64 = @intFromFloat(@as(f64, @floatFromInt(self.bytes_loaded)) / seconds);
        if (computed.groups == 0) {
            load_log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s]", .{ self.bytes_loaded, took, rate });
        } else {
            load_log.info("Loaded weights [{Bi:.2}, {f}, {Bi:.2}/s], computed {d} tensors with {d} programs in {d} groups, {d} ms waiting for compiles", .{
                self.bytes_loaded,
                took,
                rate,
                computed.tensors,
                computed.programs,
                computed.groups,
                self.compile_wait_ns / std.time.ns_per_ms,
            });
        }
        self.started_at = null;
        self.compile_wait_ns = 0;
    }

    /// `deinit`'s debug line. `measured`: whether admission measured the
    /// room (`Loader.measured`), printed as `memory_supported`.
    fn logAdmission(self: *const Stats, measured: bool) void {
        if (self.submissions == 0) return;
        load_log.debug("loader admission: submissions={d}, execute_admission_retires={d}, beyond_room={d}, memory_supported={}, min_room_seen={Bi:.2}, reserve={Bi:.2}", .{
            self.submissions,
            self.admission_retires,
            self.beyond_room,
            measured,
            self.min_room_seen orelse 0,
            admission.reserve_bytes,
        });
    }
};

/// One published submission: what to wait for, what to run afterwards and
/// what its accounting owes.
const PendingSubmission = struct {
    submission: backend.Submission,
    /// The specs, which the backend reads until the submission is awaited
    /// (`backend.LoadSpec`).
    arena: std.heap.ArenaAllocator,
    /// Run in order once the reads are done; freed with their inputs when
    /// the submission is retired. Empty for a bulk load.
    calls: []Call,
    /// Output and temporary bytes per device of a program group, while
    /// admission measures (`admit`); zero otherwise and for a bulk load.
    execution: DeviceBytes,
    logical_bytes: usize,
};

/// Program tensors whose inputs `wait` publishes as one submission.
const Group = struct {
    calls: []Call,
    /// One per program input, filling the calls' input shells; they and
    /// their parts live in `arena`.
    specs: []LoadSpec,
    arena: std.heap.ArenaAllocator,
    progress: std.Progress.Node,

    fn deinit(self: Group, allocator: std.mem.Allocator) void {
        for (self.calls) |*call| call.deinit(allocator);
        allocator.free(self.calls);
        self.arena.deinit();
    }
};

/// A program compiling, then compiled.
const CompiledProgram = struct {
    compute: TensorStore.Binding.Compute,
    output: Shape,
    future: std.Io.Future(Compiler.Error!Exe),
    /// Set by the first `await`.
    exe: ?Exe = null,

    fn start(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        compute: TensorStore.Binding.Compute,
        output: Shape,
    ) std.mem.Allocator.Error!*CompiledProgram {
        const self = try allocator.create(CompiledProgram);
        errdefer allocator.destroy(self);
        // Concurrent, as `io.async` may run the compile right here on a busy
        // threaded io, ahead of the reads `start` publishes after it.
        const args = .{ compute, allocator, io, platform, output };
        const compile = TensorStore.Binding.Compute.compile;
        self.* = .{
            .compute = compute,
            .output = output,
            .future = io.concurrent(compile, args) catch io.async(compile, args),
        };
        return self;
    }

    /// Waits for the compile the first time, then checks that the
    /// executable computes one tensor of `output`, placed alike
    /// (`checkOutput`).
    fn await(self: *CompiledProgram, io: std.Io, platform: *const Platform) !void {
        if (self.exe != null) return;
        self.exe = self.future.await(io) catch |err| {
            load_log.failure(err, "compile program {s} computing {f}", .{ self.name(), self.output });
            return err;
        };
        try checkOutput(platform, self.name(), self.output, &self.exe.?);
    }

    fn name(self: *const CompiledProgram) []const u8 {
        return self.compute.program.name();
    }

    fn destroy(self: *CompiledProgram, allocator: std.mem.Allocator, io: std.Io) void {
        if (self.exe) |*exe| {
            exe.deinit();
        } else if (self.future.cancel(io)) |exe| {
            exe.deinit();
        } else |_| {}
        allocator.destroy(self);
    }
};

/// One tensor of a program group, a pending `Exe.call`: its program, the
/// input shells the group's submission fills, and the model's buffer it
/// computes.
const Call = struct {
    /// The tensor's field path, in the group's arena: `prepareModel`'s
    /// arena may be freed before the call runs.
    path: []const u8,
    program: *CompiledProgram,
    inputs: []Buffer,
    output: *Buffer,

    /// Runs the program's executable, awaited when the group was
    /// published, over the loaded inputs on the calling task.
    /// `Exe.call` leaves every input handle to the caller, donated ones
    /// included (their contents are gone), so `deinit` frees them all,
    /// exactly once; a runner would destroy the donated handles itself.
    /// A failed execution, an input whose transfer failed included, is
    /// returned and leaves `output` unwritten.
    fn execute(self: *const Call, allocator: std.mem.Allocator, io: std.Io) !void {
        const exe = &self.program.exe.?;
        var args = try exe.args(allocator);
        defer args.deinit(allocator);
        var results = try exe.results(allocator);
        defer results.deinit(allocator);
        args.set(.{self.inputs});
        try exe.call(io, args, &results, .{ .wait = true });
        self.output.* = results.get(Buffer);
    }

    /// Frees the inputs, donated or not; a shell the loader never wrote owns
    /// no shards.
    fn deinit(self: *Call, allocator: std.mem.Allocator) void {
        for (self.inputs) |*input| input.deinit();
        allocator.free(self.inputs);
    }
};

/// The arithmetic behind program admission: what the devices have left,
/// and whether the next group fits beside the ones still pending.
/// Everything is per device (index = `platform.devices` index) in bytes;
/// nothing here touches a device, so the rules are tested without one.
const admission = struct {
    /// Allocator slack per device. BFC rounds every allocation up to 256 bytes;
    /// a 64-pack, 16-source, 8-device load is about 1e5 shards, under 32 MiB of
    /// rounding, and nothing else runs on the devices during a load.
    const reserve_bytes: u64 = 64 << 20;

    /// Bytes the loader may still take on one device: the limit (null when the
    /// plugin reports none, as CPU does) minus what is in use, minus its own
    /// bytes published but not allocated yet (`unallocated`), minus the
    /// reserve.
    fn room(args: struct { limit: ?u64, in_use: u64, unallocated: u64, reserve: u64 }) ?u64 {
        return (args.limit orelse return null) -| args.in_use -| args.unallocated -| args.reserve;
    }

    /// What `admits` and `tightest` compare, one entry per device: the
    /// `rooms` left, the `pending` executions, and one submission's `inputs`
    /// and `execution`. Passed by name: all four are byte counts of one type,
    /// so two passed in the wrong order would compile.
    const Fit = struct {
        rooms: []const u64,
        pending: []const u64,
        inputs: []const u64,
        execution: []const u64,
    };

    /// Whether one submission's `inputs` (placements, counted here until they
    /// are published) and `execution` (output placement plus the executable's
    /// temporaries) fit beside the pending executions on every device.
    fn admits(fit: Fit) bool {
        for (fit.rooms, fit.pending, fit.inputs, fit.execution) |r, p, i, e| {
            if (p +| i +| e > r) return false;
        }
        return true;
    }

    /// The device with the least room left once one submission's `inputs`
    /// and `execution` sit beside the pending executions: one that `admits`
    /// fails on when the submission does not fit. `fit.rooms` is not empty.
    fn tightest(fit: Fit) usize {
        var device: usize = 0;
        var least: i128 = std.math.maxInt(i128);
        for (fit.rooms, fit.pending, fit.inputs, fit.execution, 0..) |r, p, i, e, index| {
            const left = @as(i128, r) - (p +| i +| e);
            if (left < least) {
                least = left;
                device = index;
            }
        }
        return device;
    }
};

/// Adds the bytes `shape` occupies per device: its box on each device it
/// is placed on, as the direct backend's `countSealed` counts them; an
/// empty shape takes none. `shape` places on the platform's devices
/// (`checkPlacement`).
fn addPlacementBytes(out: *DeviceBytes, platform: *const Platform, shape: Shape) void {
    if (shape.byteSize() == 0) return;
    const grid: ShardGrid = .init(platform, shape);
    for (grid.devices) |device| out[device.id] += grid.box_bytes;
}

/// A tensor a program computes, at `path` in the model, the buffer it
/// computes into, and its program and inputs.
const Computed = struct {
    path: []const u8,
    shape: Shape,
    output: *Buffer,
    compute: TensorStore.Binding.Compute,
};

/// A model as `start` takes it: one spec per tensor the loader fills, and
/// the tensors programs compute, all in `arena` with the specs' parts and
/// the tensors' field paths.
const PreparedModel = struct {
    arena: std.heap.ArenaAllocator,
    specs: []const LoadSpec,
    computed: []const Computed,
};

/// Pairs each tensor of `model` with its buffer and binding: a tensor the
/// loader fills takes one spec (`prepareSpec`), a tensor a program computes
/// is placed like any other (`checkPlacement`) and computed.
fn prepareModel(
    allocator: std.mem.Allocator,
    platform: *const Platform,
    backend_: Backend,
    store: *const TensorStore,
    model: anytype,
    buffers: *Bufferized(@TypeOf(model.*)),
) PrepareError!PreparedModel {
    var arena: std.heap.ArenaAllocator = .init(allocator);
    errdefer arena.deinit();
    // Tensors and buffers pair by structure, before any buffer is written: a
    // buffer tree shaped otherwise is refused whole.
    var report_buffer: [256]u8 = undefined;
    var report: std.Io.Writer = .fixed(&report_buffer);
    const pairs = mem.pairBufferized(arena.allocator(), model, buffers, &report) catch |err| switch (err) {
        error.Mismatch => {
            load_log.err("buffers shaped unlike the model at model{s}; bufferize them from this model", .{report.buffered()});
            return error.InvalidBinding;
        },
        error.OutOfMemory => return error.OutOfMemory,
    };
    // Writing over a buffer that holds shards would leak them without an
    // error: a loaded tree is freed before it is loaded again.
    for (pairs) |pair| {
        const shards = pair.buffer._shards.len;
        if (shards != 0) std.debug.panic(
            "Loader.load: the buffer at model{s} holds {d} shards: free the tree " ++
                "(mem.deinitBufferized) and bufferize it again",
            .{ pair.path, shards },
        );
    }
    // Empty until a backend or a program writes it whole, so the caller can
    // free the tree whatever fails.
    for (pairs) |pair| pair.buffer.* = .{ ._platform = platform, ._shape = pair.tensor.shape(), ._shards = .empty };

    var specs: std.ArrayList(LoadSpec) = try .initCapacity(arena.allocator(), pairs.len);
    var computed: std.ArrayList(Computed) = try .initCapacity(arena.allocator(), pairs.len);
    for (pairs) |pair| {
        const tensor = pair.tensor;
        const target: Target = .{ .path = pair.path, .shape = tensor.shape() };
        const binding = store.bindingOf(tensor.id) orelse {
            load_log.err("{f} has no checkpoint binding", .{target});
            return error.InvalidBinding;
        };
        switch (binding) {
            .load => |load| specs.appendAssumeCapacity(try prepareSpec(arena.allocator(), platform, backend_, target, load.source, load.memory, pair.buffer)),
            .compute => |compute| {
                try checkPlacement(platform, target, compute.program.name());
                computed.appendAssumeCapacity(.{ .path = pair.path, .shape = tensor.shape(), .output = pair.buffer, .compute = compute });
            },
        }
    }
    return .{ .arena = arena, .specs = specs.items, .computed = computed.items };
}

/// A strided part with few runs, or with large ones, expands into one part
/// per run, each read and transferred on its own: at most `max_part_runs`
/// runs, or runs of at least `large_run_bytes`. A spec with any other
/// strided part goes to the backend whole, as strided parts
/// (`backend.Lattice`), which the direct backend reads by destination
/// ranges.
const max_part_runs = 64;
const large_run_bytes = 1 << 20;

fn expandable(lattice: backend.Lattice) bool {
    return lattice.dims.len == 0 or lattice.runs() <= max_part_runs or lattice.width >= large_run_bytes;
}

/// What a spec fills, as the logs name it: the model's tensor at `path`
/// (`mem.Pair.path`) of `shape`, or `input` of the program computing it.
const Target = struct {
    path: []const u8,
    shape: Shape,
    input: ?Input = null,

    const Input = struct { index: usize, shape: Shape };

    /// The shape the spec fills: the input's, else the tensor's.
    fn destination(self: Target) Shape {
        return if (self.input) |input| input.shape else self.shape;
    }

    pub fn format(self: Target, writer: *std.Io.Writer) !void {
        if (self.input) |input| try writer.print("program input {d} {f} of ", .{ input.index, input.shape });
        try writer.print("model{s} {f}", .{ self.path, self.shape });
    }
};

/// The spec filling `output`, the buffer of `target`, from `source` into
/// `memory`, its parts in `arena`: the source lowered to bytes
/// (`Source.Placed.lower`), expanded into its runs unless a part does not
/// expand, in destination order. The one check of what the backends trust
/// (`backend.LoadSpec`, `Backend.stridedRead`); a rule it breaks is
/// `InvalidBinding`, logged with the target, and with the key its source
/// reads once the source is lowered.
fn prepareSpec(
    arena: std.mem.Allocator,
    platform: *const Platform,
    backend_: Backend,
    target: Target,
    source: TensorStore.Source.Placed,
    memory: Memory,
    output: *Buffer,
) PrepareError!LoadSpec {
    const shape = target.destination();
    const lowered = source.lower(arena) catch |err| switch (err) {
        error.OutOfMemory => |e| return e,
        error.SubBytePosition => {
            load_log.err("{f}: its source {f} reads a run that starts or ends inside a byte, which the loader cannot place", .{ target, source.shape });
            return error.InvalidBinding;
        },
    };
    if (lowered.len == 0) {
        load_log.err("{f} reads no checkpoint bytes", .{target});
        return error.InvalidBinding;
    }
    const key = lowered[0].source.name;
    var expands = true;
    var runs: u64 = 0;
    for (lowered) |part| {
        expands = expands and expandable(part.lattice);
        runs += part.lattice.runs();
    }
    try checkPlacement(platform, target, key);
    if (!backend_.supportsMemory(memory)) {
        load_log.err("{f} from {s} is bound to {t} memory, which {t} cannot take", .{ target, key, memory, platform.target });
        return error.InvalidBinding;
    }
    if (!expands and memory.isHost()) {
        load_log.err("{f} from {s}: strided parts into {t} memory, which this loader does not assemble", .{ target, key, memory });
        return error.InvalidBinding;
    }
    const parts = if (!expands) lowered else expanded: {
        if (runs == lowered.len) break :expanded lowered;
        const expanded = try arena.alloc(LoadPart, @intCast(runs));
        var next: usize = 0;
        for (lowered) |part| {
            var cursor: backend.Lattice.Cursor = .init(part.lattice, .{ .first = 0, .end = part.lattice.runs() });
            while (cursor.next()) |run| : (next += 1) {
                expanded[next] = .{ .source = part.source, .lattice = .{ .src_offset = run.src, .dst_offset = run.dst, .width = part.lattice.width } };
            }
        }
        break :expanded expanded;
    };
    std.mem.sort(LoadPart, parts, {}, struct {
        fn lessThan(_: void, lhs: LoadPart, rhs: LoadPart) bool {
            return lhs.lattice.dst_offset < rhs.lattice.dst_offset;
        }
    }.lessThan);
    if (!backend.checkParts(parts, shape.byteSize())) {
        load_log.err("{f} from {s}: its parts leave their sources or its {d} bytes, pass the largest file offset, or come out of order", .{ target, key, shape.byteSize() });
        return error.InvalidBinding;
    }
    // After `checkParts`, which bounds the offsets `stridedRead` adds.
    for (parts) |part| {
        const strided = backend_.stridedRead(part);
        if (strided.read > strided.limit) {
            load_log.err("{f} from {s}: a strided part spans {d} source bytes, more than one read of {d}", .{ target, key, strided.read, strided.limit });
            return error.InvalidBinding;
        }
    }
    return .{ .shape = shape, .memory = memory, .output = output, .parts = parts };
}

/// Checks that `target`, from `from` (its source's key or its program),
/// places on `platform`'s devices, in any memory space: a sub-byte last
/// dimension packs into whole bytes (`Shape.packedShape`), its mesh
/// partitions divide its dimensions, and every device of its mesh is one of
/// the platform's.
fn checkPlacement(platform: *const Platform, target: Target, from: []const u8) error{InvalidBinding}!void {
    const shape = target.destination();
    const bits = shape.dtype().bitSizeOf();
    if (bits < 8 and (shape.rank() == 0 or @rem(shape.dim(-1), 8 / bits) != 0)) {
        load_log.err("{f} from {s}: its last dimension does not pack into whole bytes", .{ target, from });
        return error.InvalidBinding;
    }
    const placed = platform.placedShape(shape).packedShape();
    const placement = Sharding.Placement.init(&placed) catch {
        load_log.err("{f} from {s}: its dimensions are not divisible by its mesh partitions", .{ target, from });
        return error.InvalidBinding;
    };
    for (placement.mesh().?.devicesInCanonicalOrder()) |device| {
        if (device.id >= platform.devices.len) {
            load_log.err("{f} from {s} is placed on device {d}, but {t} has {d}", .{ target, from, device.id, platform.target, platform.devices.len });
            return error.InvalidBinding;
        }
    }
}

/// `opts` as the backends take them, the checkpoint resolved to the read
/// hints of the VFS backend serving it and the read width to its default,
/// and borrowed when it is local and may read direct
/// (`backend.Options.checkpoint`). Every option is checked here, once.
fn backendOptions(io: std.Io, opts: Loader.Options) error{InvalidOptions}!backend.Options {
    const hints: VFS.ReadHints = hints: {
        const path = opts.checkpoint orelse break :hints .local;
        const vfs = VFS.fromIo(io) orelse break :hints .local;
        break :hints vfs.readHints(path) catch |err| {
            load_log.err("invalid loader options: checkpoint={s}: {s}", .{ path, @errorName(err) });
            return error.InvalidOptions;
        };
    };
    if (opts.read_parallelism) |width| {
        if (width == 0 or width > Loader.max_read_parallelism) {
            load_log.err("invalid loader options: read_parallelism={d}, expected 1..{d}: InvalidOptions", .{ width, Loader.max_read_parallelism });
            return error.InvalidOptions;
        }
    }
    const max_request = backend.max_read_request_size;
    if (hints.read_chunk_size == 0 or hints.read_chunk_size > max_request) {
        load_log.err("invalid loader options: checkpoint={?s}, read_chunk_size={d}, expected 1..{d}: InvalidOptions", .{ opts.checkpoint, hints.read_chunk_size, max_request });
        return error.InvalidOptions;
    }
    var options: backend.Options = .{
        .read_parallelism = opts.read_parallelism orelse if (hints.high_latency)
            Loader.Options.high_latency_read_parallelism
        else
            Loader.Options.local_read_parallelism,
        .read_hints = hints,
        .dma_block_size = opts.dma_block_size,
        .direct_io = opts.direct_io,
    };
    // Checked for every block calibration may select.
    const alignment = backend.readAlignment(io, opts.direct_io);
    for (options.dmaBlockSizes()) |block_size| {
        if (backend.requestSize(.{ .read_chunk_size = hints.read_chunk_size, .block_size = block_size, .alignment = alignment }) == null) {
            load_log.err("invalid loader options: checkpoint={?s}, read_chunk_size={d}, dma_block_size={d}, alignment={d}, max_request={d}: no request size fits: InvalidOptions", .{ opts.checkpoint, hints.read_chunk_size, block_size, alignment, max_request });
            return error.InvalidOptions;
        }
    }
    // A nonzero alignment means a VFS that may read a local file direct.
    // `isLocal` opens nothing.
    const path = opts.checkpoint orelse return options;
    if (alignment != 0 and VFS.fromIo(io).?.isLocal(path)) options.checkpoint = path;
    return options;
}

/// A program must compute one tensor of `expected`, placed on the same
/// devices, each holding the same slice. The comparison is per device, not
/// by mesh pointer and partition, so a null mesh and the replicated mesh
/// agree when they place alike. `expected` places on the platform's devices
/// (`checkPlacement`).
fn checkOutput(platform: *const Platform, name: []const u8, expected: Shape, exe: *const Exe) error{InvalidBinding}!void {
    if (exe.output_shapes.len != 1 or !expected.eql(exe.output_shapes[0])) {
        load_log.err("program {s} computing {f} returns {d} outputs, the first {f}", .{ name, expected, exe.output_shapes.len, if (exe.output_shapes.len != 0) exe.output_shapes[0] else expected });
        return error.InvalidBinding;
    }
    const actual = exe.output_shapes[0];
    const want_shape = platform.placedShape(expected).packedShape();
    const want = Sharding.Placement.init(&want_shape) catch |err|
        std.debug.panic("loader: {f} does not place, though checked: {s}", .{ expected, @errorName(err) });
    const got_shape = platform.placedShape(actual).packedShape();
    const got = Sharding.Placement.init(&got_shape) catch |err| {
        load_log.err("program {s}: placement of its output {f}: {s}", .{ name, actual, @errorName(err) });
        return error.InvalidBinding;
    };
    const want_devices = want.mesh().?.devicesInCanonicalOrder();
    const got_devices = got.mesh().?.devicesInCanonicalOrder();
    if (want_devices.len != got_devices.len) {
        load_log.err("program {s} places its output {f} on {d} devices, the tensor {f} on {d}", .{ name, actual, got_devices.len, expected, want_devices.len });
        return error.InvalidBinding;
    }
    for (want_devices, got_devices, 0..) |w, g, device_index| {
        const want_slices = want.slices(device_index, want_shape);
        const got_slices = got.slices(device_index, got_shape);
        const same_slices = want_slices.len == got_slices.len and for (want_slices.constSlice(), got_slices.constSlice()) |a, b| {
            if (a.start != b.start or a.size != b.size) break false;
        } else true;
        if (w.id != g.id or !same_slices) {
            load_log.err("program {s} places its output {f} unlike the tensor {f} on device {d}", .{ name, actual, expected, w.id });
            return error.InvalidBinding;
        }
    }
}

/// Selects the backend under test so composite/gather/swizzle tests can run
/// against both the default platform backend and the buffered backend.
const TestBackend = enum {
    default,
    buffered,

    fn initLoader(
        self: TestBackend,
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        opts: Loader.Options,
    ) error{ InvalidOptions, OutOfMemory }!Loader {
        return switch (self) {
            .default => Loader.init(allocator, io, platform, opts),
            .buffered => Loader.initBuffered(allocator, io, platform, opts),
        };
    }
};

/// A four-byte tensor `value`, a four-byte `second`, a `missing` entry in a
/// file that does not exist, an `empty` tensor and `testing.env()`. Pinned
/// after `init`.
const LoaderTestFixture = struct {
    const contents = [_]u8{ 1, 2, 3, 4 };
    const second_contents = [_]u8{ 5, 6, 7, 8 };

    tmp: std.testing.TmpDir,
    store: TensorStore,
    platform: *const Platform,
    value: Tensor,
    second: Tensor,
    missing: Tensor,
    empty: Tensor,

    fn init(self: *LoaderTestFixture, allocator: std.mem.Allocator, io: std.Io) !void {
        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        const file = try self.tmp.dir.createFile(io, "weights.bin", .{ .read = true });
        defer file.close(io);
        try file.writePositionalAll(io, &(contents ++ second_contents), 0);
        var path_buffer: [1024]u8 = undefined;
        const path_len = try file.realPath(io, &path_buffer);
        const path = path_buffer[0..path_len];
        var missing_buffer: [1024]u8 = undefined;
        const missing_path = try std.fmt.bufPrint(&missing_buffer, "{s}.missing", .{path});

        var registry: safetensors.TensorRegistry = .init(allocator);
        defer registry.deinit();
        try registry.registerTensor(.{
            .file_uri = path,
            .name = "value",
            .shape = .init(.{contents.len}, .u8),
            .offset = 0,
        });
        try registry.registerTensor(.{
            .file_uri = path,
            .name = "second",
            .shape = .init(.{second_contents.len}, .u8),
            .offset = contents.len,
        });
        try registry.registerTensor(.{
            .file_uri = missing_path,
            .name = "missing",
            .shape = .init(.{contents.len}, .u8),
            .offset = 0,
        });
        try registry.registerTensor(.{
            .file_uri = path,
            .name = "empty",
            .shape = .init(.{0}, .u8),
            .offset = 0,
        });
        self.platform = testing.env();
        self.store = .init(allocator, &registry, .{ .meshes = &.{self.platform.replicated_mesh} });
        self.value = self.store.view().createReplicatedTensor("value", null);
        self.second = self.store.view().createReplicatedTensor("second", null);
        self.missing = self.store.view().createReplicatedTensor("missing", null);
        self.empty = self.store.view().createReplicatedTensor("empty", null);
    }

    fn deinit(self: *LoaderTestFixture) void {
        self.store.deinit();
        self.tmp.cleanup();
    }

    /// A tensor of `like`'s shape that `program` computes from the
    /// checkpoint tensor `name`.
    fn computed(self: *LoaderTestFixture, name: []const u8, like: Tensor, program: anytype) Tensor {
        const input = self.store.view().source(name, null).withPartitioning(.replicated, .{});
        return TensorStore.Source.bindProgram(&.{input}, like.shape(), program);
    }

    /// The program returning its one input.
    const Identity = struct {
        pub fn forward(_: Identity, _: Shape, inputs: []const Tensor) Tensor {
            return inputs[0];
        }
    };

    /// The program adding `value` to every byte of its one input.
    const Add = struct {
        value: u8,

        pub fn forward(self: Add, _: Shape, inputs: []const Tensor) Tensor {
            return inputs[0].add(Tensor.scalar(self.value, .u8));
        }
    };

    /// Whether `loader` failed with `expected` and holds nothing started.
    fn expectFailed(loader: *const Loader, expected: anyerror) !void {
        try std.testing.expectEqual(expected, loader.failure.?);
        try std.testing.expectEqual(0, loader.pending.len + loader.queued.len + loader.programs.items.len);
    }
};

test "room subtracts use, unallocated bytes and the reserve, saturating" {
    try std.testing.expectEqual(null, admission.room(.{ .limit = null, .in_use = 0, .unallocated = 0, .reserve = 0 }));
    try std.testing.expectEqual(55, admission.room(.{ .limit = 100, .in_use = 30, .unallocated = 10, .reserve = 5 }).?);
    // More in use than the limit admits: no room, no underflow.
    try std.testing.expectEqual(0, admission.room(.{ .limit = 100, .in_use = 130, .unallocated = 0, .reserve = 0 }).?);
    try std.testing.expectEqual(0, admission.room(.{ .limit = 100, .in_use = 90, .unallocated = 0, .reserve = 20 }).?);
}

test "admits needs room on every device" {
    try std.testing.expect(admission.admits(.{
        .rooms = &.{ 40, 40 },
        .pending = &.{ 20, 20 },
        .inputs = &.{ 10, 10 },
        .execution = &.{ 5, 5 },
    }));
    // The second device is one byte short.
    try std.testing.expect(!admission.admits(.{
        .rooms = &.{ 40, 34 },
        .pending = &.{ 20, 20 },
        .inputs = &.{ 10, 10 },
        .execution = &.{ 5, 5 },
    }));
    try std.testing.expect(admission.admits(.{
        .rooms = &.{},
        .pending = &.{},
        .inputs = &.{},
        .execution = &.{},
    }));
}

test "tightest names the device short of room, not the first" {
    // Device 0 has less room but holds the group; device 1 is one byte short.
    try std.testing.expectEqual(1, admission.tightest(.{
        .rooms = &.{ 30, 34 },
        .pending = &.{ 0, 20 },
        .inputs = &.{ 10, 10 },
        .execution = &.{ 5, 5 },
    }));
    // Both are short: the one short by more, though it has more room.
    try std.testing.expectEqual(1, admission.tightest(.{
        .rooms = &.{ 10, 12 },
        .pending = &.{ 0, 0 },
        .inputs = &.{ 10, 20 },
        .execution = &.{ 5, 10 },
    }));
    // A need that saturates at maxInt(u64) is short by the most.
    try std.testing.expectEqual(1, admission.tightest(.{
        .rooms = &.{ 10, 20 },
        .pending = &.{ 0, std.math.maxInt(u64) },
        .inputs = &.{ 20, 1 },
        .execution = &.{ 0, 0 },
    }));
    // Equally short: the first.
    try std.testing.expectEqual(0, admission.tightest(.{
        .rooms = &.{ 10, 10 },
        .pending = &.{ 0, 0 },
        .inputs = &.{ 12, 12 },
        .execution = &.{ 0, 0 },
    }));
}

test "load publishes bulk and runs program groups one at a time without memory measurement" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    // One program tensor per group.
    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2, .program_group_bytes = 1 });
    defer loader.deinit();
    // Exercise serial admission regardless of the platform's memory stats:
    // decided once the set-up is done.
    try loader.awaitSetup();
    loader.measured = false;

    const Model = struct { value: Tensor, first: Tensor, second: Tensor };
    const model: Model = .{
        .value = fixture.value,
        .first = fixture.computed("value", fixture.value, LoaderTestFixture.Identity{}),
        .second = fixture.computed("second", fixture.second, LoaderTestFixture.Identity{}),
    };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);

    try loader.start(&model, &buffers, &fixture.store, .none);
    errdefer loader.cancel();
    // The bulk is published; the groups wait for `wait`, their one program
    // (the same function and shapes) compiling meanwhile.
    try std.testing.expectEqual(1, loader.pending.len);
    try std.testing.expectEqual(2, loader.queued.len);
    try std.testing.expectEqual(1, loader.programs.items.len);
    try loader.wait();
    try std.testing.expectEqual(0, loader.pending.len + loader.queued.len + loader.programs.items.len);
    // Admission retired the bulk and the first group before it published
    // the second.
    try std.testing.expectEqual(2, loader.stats.admission_retires);
    try testing.expectShards(allocator, io, &buffers.value, &LoaderTestFixture.contents, .default);
    try testing.expectShards(allocator, io, &buffers.first, &LoaderTestFixture.contents, .default);
    try testing.expectShards(allocator, io, &buffers.second, &LoaderTestFixture.second_contents, .default);
    try std.testing.expectEqual(LoaderTestFixture.contents.len * 3, loader.stats.bytes_loaded);

    // The next load counts and times from its own start.
    try std.testing.expectEqual(null, loader.stats.started_at);
    var again = try mem.bufferize(allocator, &fixture.second);
    defer again.deinit();
    try loader.load(&fixture.second, &again, &fixture.store, .none);
    try testing.expectShards(allocator, io, &again, &LoaderTestFixture.second_contents, .default);
    try std.testing.expectEqual(LoaderTestFixture.second_contents.len, loader.stats.bytes_loaded);
    try std.testing.expectEqual(null, loader.stats.started_at);
}

test "tensors of one program and equal args share one compile, and one group runs them all" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();

    const Add = LoaderTestFixture.Add;
    const Model = struct { a: Tensor, b: Tensor, c: Tensor };
    const model: Model = .{
        .a = fixture.computed("value", fixture.value, Add{ .value = 1 }),
        .b = fixture.computed("second", fixture.second, Add{ .value = 1 }),
        .c = fixture.computed("value", fixture.value, Add{ .value = 2 }),
    };
    try std.testing.expect(fixture.store.bindingOf(model.a.id).? == .compute);
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);
    try loader.start(&model, &buffers, &fixture.store, .none);
    errdefer loader.cancel();
    // Nothing for the loader to fill itself, and one group.
    try std.testing.expectEqual(0, loader.pending.len);
    try std.testing.expectEqual(1, loader.queued.len);
    try std.testing.expectEqual(2, loader.programs.items.len);
    try loader.wait();
    try testing.expectShards(allocator, io, &buffers.a, &.{ 2, 3, 4, 5 }, .default);
    try testing.expectShards(allocator, io, &buffers.b, &.{ 6, 7, 8, 9 }, .default);
    try testing.expectShards(allocator, io, &buffers.c, &.{ 3, 4, 5, 6 }, .default);
    try std.testing.expectEqual(LoaderTestFixture.contents.len * 3, loader.stats.bytes_loaded);
}

test "loader delivers host bindings into pinned host memory without charging the devices" {
    for ([_]Memory{ .host_pinned, .host_mapped }) |kind| try expectHostDelivery(kind);
}

fn expectHostDelivery(kind: Memory) !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    const platform = fixture.platform;
    const pinned = fixture.store.view().createReplicatedTensor("second", null);
    fixture.store.view().setMemory(pinned, kind);
    try std.testing.expectEqual(kind, fixture.store.bindingOf(pinned.id).?.load.memory);

    var loader = try Loader.init(allocator, io, platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    const Model = struct { device: Tensor, host: Tensor };
    const model: Model = .{ .device = fixture.value, .host = pinned };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);

    try loader.awaitSetup();
    if (!loader.backend.?.supportsMemory(kind)) {
        // Refused before anything is submitted.
        try std.testing.expectError(error.InvalidBinding, loader.load(&model, &buffers, &fixture.store, .none));
        try LoaderTestFixture.expectFailed(&loader, error.InvalidBinding);
        return;
    }
    try loader.load(&model, &buffers, &fixture.store, .none);
    try testing.expectShards(allocator, io, &buffers.device, &LoaderTestFixture.contents, .default);
    // One shard per device, each in that device's pinned host memory space
    // or, `host_mapped`, a view of pinned memory in its default space.
    try testing.expectShards(allocator, io, &buffers.host, &LoaderTestFixture.second_contents, kind);

    // Only the tensor in device memory counts against the devices, on both
    // sides of the admission ledger.
    if (loader.backend.? == .direct) {
        const direct = loader.backend.?.direct;
        for (direct.sealed_bytes[0..platform.devices.len], direct.allocated_bytes[0..platform.devices.len]) |sealed, *allocated| {
            try std.testing.expectEqual(LoaderTestFixture.contents.len, sealed);
            try std.testing.expectEqual(sealed, allocated.load(.acquire));
        }
    }
}

test "a program frees its donated and non-donated inputs once" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = testing.env();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "inputs", .data = std.mem.asBytes(&[4]i32{ 1, 2, 10, 20 }) });
    const path = try tmp.dir.realPathFileAlloc(io, "inputs", allocator);
    defer allocator.free(path);

    const shape: Shape = .init(.{2}, .i32);
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try registry.registerTensor(.{ .name = "value", .file_uri = path, .shape = shape, .offset = 0 });
    try registry.registerTensor(.{ .name = "weight", .file_uri = path, .shape = shape, .offset = 2 * @sizeOf(i32) });
    var store: TensorStore = .init(allocator, &registry, .{ .meshes = &.{platform.replicated_mesh} });
    defer store.deinit();

    const Sum = struct {
        donate: bool,

        pub fn forward(self: @This(), _: Shape, inputs: []const Tensor) Tensor {
            const sum = inputs[0].add(inputs[1]);
            return if (self.donate) sum.reuseBuffer(inputs[0]) else sum;
        }
    };
    for ([_]bool{ false, true }) |donate| {
        var loader = try Loader.init(allocator, io, platform, .{ .read_parallelism = 2 });
        defer loader.deinit();
        const tensor = TensorStore.Source.bindProgram(&.{
            store.view().source("value", null).withPartitioning(.replicated, .{}),
            store.view().source("weight", null).withPartitioning(.replicated, .{}),
        }, shape, Sum{ .donate = donate });
        var output = try mem.bufferize(allocator, &tensor);
        defer output.deinit();
        try loader.start(&tensor, &output, &store, .none);
        errdefer loader.cancel();
        try loader.programs.items[0].await(io, platform);
        try std.testing.expectEqual(@as(usize, @intFromBool(donate)), loader.programs.items[0].exe.?.donated_input_indices.len);
        // Retiring runs the program, then frees every input handle once, the
        // donated one included.
        try loader.wait();
        try std.testing.expectEqual([2]i32{ 11, 22 }, try output.getValue([2]i32, io));
    }
}

test "one loader is reusable sequentially across two distinct TensorStores" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const platform = testing.env();
    var voice_bytes: [16]u8 = undefined;
    testing.pattern(&voice_bytes, 1);
    var model_bytes: [32]u8 = undefined;
    testing.pattern(&model_bytes, 2);

    var reg_a: safetensors.TensorRegistry = .init(allocator);
    defer reg_a.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "voices.safetensors", &reg_a, &.{
        .{ .name = "speaker", .dtype = "U8", .dims = &.{ 4, 4 }, .bytes = &voice_bytes },
    });
    var store_a: TensorStore = .init(allocator, &reg_a, .{ .meshes = &.{platform.replicated_mesh} });
    defer store_a.deinit();

    var reg_b: safetensors.TensorRegistry = .init(allocator);
    defer reg_b.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "model.safetensors", &reg_b, &.{
        .{ .name = "weight", .dtype = "U8", .dims = &.{ 4, 8 }, .bytes = &model_bytes },
    });
    var store_b: TensorStore = .init(allocator, &reg_b, .{ .meshes = &.{platform.replicated_mesh} });
    defer store_b.deinit();

    const voice = store_a.view().createReplicatedTensor("speaker", null);
    const weight = store_b.view().createReplicatedTensor("weight", null);

    var loader = try Loader.init(allocator, io, platform, .{ .read_parallelism = 2 });
    defer loader.deinit();

    var voice_buf = try mem.bufferize(allocator, &voice);
    defer voice_buf.deinit();
    try loader.load(&voice, &voice_buf, &store_a, .none);
    try testing.expectShards(allocator, io, &voice_buf, &voice_bytes, .default);
    try std.testing.expectEqual(voice_bytes.len, loader.stats.bytes_loaded);
    try std.testing.expectEqual(null, loader.stats.started_at);

    var weight_buf = try mem.bufferize(allocator, &weight);
    defer weight_buf.deinit();
    try loader.load(&weight, &weight_buf, &store_b, .none);
    try testing.expectShards(allocator, io, &weight_buf, &model_bytes, .default);
    try std.testing.expectEqual(model_bytes.len, loader.stats.bytes_loaded);
    try std.testing.expectEqual(null, loader.stats.started_at);
}

test "loader assembles contiguous composite sources on every backend" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var devices: testing.Devices = try .init(allocator, io, 2);
    defer devices.deinit();
    const tp = try devices.mesh("tp");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    var a: [64]u8 = undefined;
    testing.pattern(&a, 21);
    var b: [64]u8 = undefined;
    testing.pattern(&b, 22);
    try testing.writeSafetensors(allocator, io, tmp.dir, "composite.safetensors", &registry, &.{
        .{ .name = "a", .dtype = "U16", .dims = &.{ 4, 8 }, .bytes = &a },
        .{ .name = "b", .dtype = "U16", .dims = &.{ 4, 8 }, .bytes = &b },
    });
    var store: TensorStore = .init(allocator, &registry, .{ .meshes = &.{&tp} });
    defer store.deinit();

    const Source = TensorStore.Source;
    const view = store.view();
    // Concatenate sliced halves along axis 0 and append two zero-padded rows.
    const composed = Source.concatenate(&.{
        view.source("a", .{ .row, .col }).slice(.row, .{ .start = 1, .end = 3 }),
        view.source("b", .{ .row, .col }).slice(.row, .{ .start = 2, .end = 4 }),
    }, .row).pad(0, .{ .row = Source.Pad{ .high = 2 } });

    const Model = struct { weight: Tensor };
    const model: Model = .{ .weight = composed.withPartitioning(.tp, .{ .row = .model }).bind() };

    var expected: [96]u8 = @splat(0);
    @memcpy(expected[0..32], a[16..48]);
    @memcpy(expected[32..64], b[32..64]);

    for (std.enums.values(TestBackend)) |kind| {
        var buffers = try mem.bufferize(allocator, &model);
        defer mem.deinitBufferized(allocator, &buffers);
        var loader = try kind.initLoader(allocator, io, devices.platform, .{ .read_parallelism = 2 });
        defer loader.deinit();
        try loader.load(&model, &buffers, &store, .none);
        try testing.expectShards(allocator, io, &buffers.weight, &expected, .default);
    }
}

test "cancel gives up on everything started without running its programs" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();

    const Model = struct { value: Tensor, computed: Tensor };
    const model: Model = .{ .value = fixture.value, .computed = fixture.computed("value", fixture.value, LoaderTestFixture.Identity{}) };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);
    try loader.start(&model, &buffers, &fixture.store, .none);
    loader.cancel();
    try LoaderTestFixture.expectFailed(&loader, error.Canceled);
    try std.testing.expectEqual(@as(usize, 0), buffers.computed._shards.len);
    // The loader is failed for every later call.
    try std.testing.expectError(error.Canceled, loader.wait());
    try std.testing.expectError(error.Canceled, loader.load(&model, &buffers, &fixture.store, .none));
    try std.testing.expectEqual(@as(usize, 0), loader.stats.bytes_loaded);
}

test "cancel frees a published group's inputs without running its program" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();

    const Model = struct { computed: Tensor };
    const model: Model = .{ .computed = fixture.computed("value", fixture.value, LoaderTestFixture.Identity{}) };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);
    try loader.start(&model, &buffers, &fixture.store, .none);
    errdefer loader.cancel();
    // Publish the group as `wait` does, then give up before it retires.
    try loader.publish(loader.queued.popFront().?);
    try std.testing.expect(loader.programGroupPending());
    loader.cancel();
    try LoaderTestFixture.expectFailed(&loader, error.Canceled);
    try std.testing.expect(!loader.programGroupPending());
    try std.testing.expectEqual(0, buffers.computed._shards.len);
}

test "a read failure fails the loader for every later call" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    // The broken group first, retired when the next one is admitted.
    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2, .program_group_bytes = 1 });
    defer loader.deinit();
    try loader.awaitSetup();
    loader.measured = false;

    const Model = struct { broken: Tensor, value: Tensor };
    const model: Model = .{
        .broken = fixture.computed("missing", fixture.missing, LoaderTestFixture.Identity{}),
        .value = fixture.computed("value", fixture.value, LoaderTestFixture.Identity{}),
    };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);
    try std.testing.expectError(error.FileNotFound, loader.load(&model, &buffers, &fixture.store, .none));
    try LoaderTestFixture.expectFailed(&loader, error.FileNotFound);
    try std.testing.expectEqual(@as(usize, 0), buffers.value._shards.len);
    try std.testing.expectError(error.FileNotFound, loader.load(&model, &buffers, &fixture.store, .none));
    try std.testing.expectEqual(@as(usize, 0), loader.stats.bytes_loaded);
}

test "the direct backend allocates what it was submitted once everything landed" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    var placed: DeviceBytes = @splat(0);
    // An empty tensor takes no bytes.
    addPlacementBytes(&placed, fixture.platform, .init(.{ 0, 4 }, .f32));
    addPlacementBytes(&placed, fixture.platform, fixture.value.shape());
    for (placed[0..fixture.platform.devices.len]) |bytes| try std.testing.expectEqual(LoaderTestFixture.contents.len, bytes);

    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    const Model = struct { value: Tensor, computed: Tensor };
    const model: Model = .{ .value = fixture.value, .computed = fixture.computed("value", fixture.value, LoaderTestFixture.Identity{}) };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);
    try loader.load(&model, &buffers, &fixture.store, .none);
    if (loader.backend.? != .direct) return;
    const direct = loader.backend.?.direct;
    const n = fixture.platform.devices.len;
    const unallocated = direct.unallocatedBytes();
    // Replicated program inputs and bulk outputs occupy every device.
    for (direct.sealed_bytes[0..n], direct.allocated_bytes[0..n], unallocated[0..n]) |sealed, *allocated, bytes| {
        try std.testing.expectEqual(LoaderTestFixture.contents.len * 2, sealed);
        try std.testing.expectEqual(sealed, allocated.load(.acquire));
        try std.testing.expectEqual(0, bytes);
    }
}

test "after a failed load every buffer is empty or whole, and deinitBufferized frees the tree" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();

    // A tree with a slice and optionals, some of it in the file that loads,
    // a tensor in the file that does not exist, and a program over it.
    const Layer = struct { weight: Tensor, bias: ?Tensor };
    const Model = struct { layers: []Layer, broken: Tensor, computed: Tensor };
    var layers = [_]Layer{
        .{ .weight = fixture.value, .bias = fixture.second },
        .{ .weight = fixture.second, .bias = null },
    };
    const model: Model = .{
        .layers = &layers,
        .broken = fixture.missing,
        .computed = fixture.computed("missing", fixture.missing, LoaderTestFixture.Identity{}),
    };
    var buffers = try mem.bufferize(allocator, &model);
    // Frees whatever the failed load wrote, under the testing allocator.
    defer mem.deinitBufferized(allocator, &buffers);
    try std.testing.expectError(error.FileNotFound, loader.load(&model, &buffers, &fixture.store, .none));
    try LoaderTestFixture.expectFailed(&loader, error.FileNotFound);
    // Each buffer holds no shard or one per device.
    const devices = fixture.platform.placedShape(fixture.value.shape())._sharding.mesh.?.devicesInCanonicalOrder().len;
    var torn: usize = 0;
    meta.forEachVisit(&buffers, *Buffer, struct {
        fn call(_: usize, buffer: *Buffer, shards: usize, count: *usize) void {
            if (buffer._shards.len != 0 and buffer._shards.len != shards) count.* += 1;
        }
    }.call, .{ devices, &torn });
    try std.testing.expectEqual(0, torn);
    try std.testing.expectEqual(0, buffers.computed._shards.len);
}

test "init checks every option and returns InvalidOptions" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = testing.env();
    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    const Case = struct { io: std.Io, opts: Loader.Options };
    const cases = [_]Case{
        .{ .io = io, .opts = .{ .read_parallelism = 0 } },
        .{ .io = io, .opts = .{ .read_parallelism = Loader.max_read_parallelism + 1 } },
        .{ .io = io, .opts = .{ .dma_block_size = 0 } },
        .{ .io = io, .opts = .{ .dma_block_size = backend.max_read_request_size + 1 } },
        // No backend of the VFS serves the scheme.
        .{ .io = vfs.io(), .opts = .{ .checkpoint = "missing://bucket/model" } },
    };
    for (cases) |case| {
        if (Loader.init(allocator, case.io, platform, case.opts)) |value| {
            var loader = value;
            loader.deinit();
            return error.TestUnexpectedResult;
        } else |err| try std.testing.expectEqual(error.InvalidOptions, err);
    }
    // Under a VFS, a local file may be read directly: a block is a whole
    // number of alignment units, reads landing in blocks.
    if (VFS.direct_io_alignment != 0) {
        if (Loader.init(allocator, vfs.io(), platform, .{ .checkpoint = "/model.safetensors", .dma_block_size = (8 << 20) + VFS.direct_io_alignment / 2 })) |value| {
            var loader = value;
            loader.deinit();
            return error.TestUnexpectedResult;
        } else |err| try std.testing.expectEqual(error.InvalidOptions, err);
        // Whatever the checkpoint: a request of one alignment unit cannot
        // hold a direct read widened at each end.
        try vfs.registerBackend("tiny", .{ .io = io, .read_hints = .{ .read_chunk_size = VFS.direct_io_alignment, .high_latency = false } });
        if (Loader.init(allocator, vfs.io(), platform, .{ .checkpoint = "tiny://model", .dma_block_size = VFS.direct_io_alignment })) |value| {
            var loader = value;
            loader.deinit();
            return error.TestUnexpectedResult;
        } else |err| try std.testing.expectEqual(error.InvalidOptions, err);
    }
    // A plain io has no VFS to ask: local sizing. Nothing started, so
    // `deinit` cancels the set-up or destroys what it built.
    var loader = try Loader.init(allocator, io, platform, .{ .checkpoint = "missing://bucket/model" });
    loader.deinit();
}

test "init copies a local checkpoint's path for its set-up" {
    if (VFS.direct_io_alignment == 0) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = testing.env();
    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const unit: [VFS.direct_io_alignment]u8 = @splat(7);
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = &unit });
    var root_buffer: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buffer[0..try tmp.dir.realPath(io, &root_buffer)];
    var path_buffer: [std.fs.max_path_bytes + 32]u8 = undefined;
    const path = try std.fmt.bufPrint(&path_buffer, "{s}/model.safetensors", .{root});

    // The copy is the only allocation of `init`: nothing is left to free
    // when it fails.
    var failing: std.testing.FailingAllocator = .init(allocator, .{ .fail_index = 0 });
    if (Loader.init(failing.allocator(), vfs.io(), platform, .{ .checkpoint = path })) |value| {
        var loader = value;
        loader.deinit();
        return error.TestUnexpectedResult;
    } else |err| try std.testing.expectEqual(error.OutOfMemory, err);

    // The set-up frees `init`'s copy once, whether it ran to its end or
    // `deinit` canceled it before any `load`.
    var loader = try Loader.init(allocator, vfs.io(), platform, .{ .checkpoint = path });
    defer loader.deinit();
    try loader.awaitSetup();
    for ([_]VFS.DirectIo{ .on, .auto }) |policy| {
        var unstarted = try Loader.init(allocator, vfs.io(), platform, .{ .checkpoint = path, .direct_io = policy });
        unstarted.deinit();
    }
}

test "a failed set-up fails the first load, and deinit frees the rest" {
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(std.testing.allocator, io);
    defer fixture.deinit();
    // `init` allocates nothing; fail inside backend creation so it unwinds
    // what it built before it. Direct creates several structures; buffered
    // only allocates the loader itself.
    const fail_index: usize = if (backend.loadsDirect(fixture.platform)) 2 else 0;
    var failing: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = fail_index });
    var loader = try Loader.init(failing.allocator(), io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    var output = try mem.bufferize(std.testing.allocator, &fixture.value);
    defer output.deinit();
    try std.testing.expectError(error.OutOfMemory, loader.load(&fixture.value, &output, &fixture.store, .none));
    try LoaderTestFixture.expectFailed(&loader, error.OutOfMemory);
    try std.testing.expect(loader.backend == null);
    try std.testing.expectError(error.OutOfMemory, loader.load(&fixture.value, &output, &fixture.store, .none));
}

test "without concurrency init sets up in place" {
    const allocator = std.testing.allocator;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, std.testing.io);
    defer fixture.deinit();
    // The testing io, but `io.concurrent` refuses and `io.async` runs the
    // function in place.
    var vtable = std.testing.io.vtable.*;
    vtable.concurrent = struct {
        fn concurrent(_: ?*anyopaque, _: usize, _: std.mem.Alignment, _: []const u8, _: std.mem.Alignment, _: *const fn (*const anyopaque, *anyopaque) void) std.Io.ConcurrentError!*std.Io.AnyFuture {
            return error.ConcurrencyUnavailable;
        }
    }.concurrent;
    vtable.async = struct {
        fn async(_: ?*anyopaque, result: []u8, _: std.mem.Alignment, context: []const u8, _: std.mem.Alignment, start: *const fn (*const anyopaque, *anyopaque) void) ?*std.Io.AnyFuture {
            start(context.ptr, result.ptr);
            return null;
        }
    }.async;
    const io: std.Io = .{ .userdata = std.testing.io.userdata, .vtable = &vtable };

    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    try std.testing.expect(loader.setup.?.any_future == null);
    // Nothing started: neither has anything to do.
    loader.cancel();
    try loader.wait();
    try std.testing.expectEqual(null, loader.failure);

    var output = try mem.bufferize(allocator, &fixture.value);
    defer output.deinit();
    try loader.load(&fixture.value, &output, &fixture.store, .none);
    try testing.expectShards(allocator, io, &output, &LoaderTestFixture.contents, .default);
}

test "a rate-limited HTTP source loads through the VFS hold" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const tensor_bytes = 1024;
    const tensors = 4;

    // Four tensor ranges with a gap between them, so the planner keeps four
    // jobs and the load makes four concurrent GETs.
    var object: [(2 * tensors - 1) * tensor_bytes]u8 = undefined;
    for (&object, 0..) |*byte, index| byte.* = @truncate(index *% 31 +% 7);

    var server = try VFS.MockServer.init(io, &object, .{
        // Two GETs per 100 ms: the four readers are throttled repeatedly.
        .throttle = .{ .window = .{ .gets = 2, .per_ms = 100 } },
    });
    defer server.deinit(io);
    try server.start(io);

    var client: std.http.Client = .{ .allocator = allocator, .io = io };
    defer client.deinit();
    var http: VFS.HTTP = try .init(allocator, io, &client, .{ .protocol = .http, .retry = .{
        .max_retries = 5,
        .initial_delay = .fromMilliseconds(20),
        .max_delay = .fromMilliseconds(20),
        .max_hold = .fromSeconds(5),
        .throttle_budget = .fromSeconds(30),
    } });
    defer http.deinit();
    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    try vfs.registerBackend("http", http.backend());
    const stats = &http.governor.stats;

    var url_buffer: [128]u8 = undefined;
    const url = try std.fmt.bufPrint(&url_buffer, "http://127.0.0.1:{d}/object", .{server.port()});

    const platform = testing.env();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    const names = [tensors][]const u8{ "a", "b", "c", "d" };
    for (names, 0..) |name, index| {
        try registry.registerTensor(.{
            .file_uri = url,
            .name = name,
            .shape = .init(.{tensor_bytes}, .u8),
            .offset = 2 * index * tensor_bytes,
        });
    }
    var store: TensorStore = .init(allocator, &registry, .{ .meshes = &.{platform.replicated_mesh} });
    defer store.deinit();

    const Model = struct { a: Tensor, b: Tensor, c: Tensor, d: Tensor };
    const model: Model = .{
        .a = store.view().createReplicatedTensor("a", null),
        .b = store.view().createReplicatedTensor("b", null),
        .c = store.view().createReplicatedTensor("c", null),
        .d = store.view().createReplicatedTensor("d", null),
    };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);

    var loader = try Loader.init(allocator, vfs.io(), platform, .{
        .checkpoint = url,
        .read_parallelism = 4,
        .dma_block_size = 2 << 20,
    });
    // Holding costs time, not credits: the direct backend's `destroy`
    // asserts that every lifecycle credit came back with its pinned blocks.
    // It checks once its workers stopped, since until then one may hold a
    // credit for a claim that finds nothing.
    defer loader.deinit();
    try loader.load(&model, &buffers, &store, .none);

    inline for (comptime std.meta.fieldNames(Model), 0..) |field_name, index| {
        try testing.expectShards(allocator, io, &@field(buffers, field_name), object[2 * index * tensor_bytes ..][0..tensor_bytes], .default);
    }

    try server.stop(io);

    // The server rate limited the load, the backend held every reader, and
    // no reader burned its retry budget for it.
    try std.testing.expect(stats.throttles.load(.acquire) > 0);
    try std.testing.expect(stats.holds.load(.acquire) > 0);
    try std.testing.expect(stats.hold_wait_ns.load(.acquire) > 0);
    try std.testing.expectEqual(@as(u64, 0), stats.retries.load(.acquire));
    try std.testing.expectEqual(@as(u64, tensors * tensor_bytes), stats.physical_bytes.load(.acquire));

    // The checkpoint's VFS backend, not the local hints (8 MiB), sized the
    // reads: 16 MiB requests over 2 MiB blocks. Its file was read exact: a
    // remote file is never direct.
    if (loader.backend.? == .direct) {
        const direct = loader.backend.?.direct;
        try std.testing.expectEqual(@as(usize, 16 << 20), direct.plan_config.request_size);
        try std.testing.expectEqual(@as(usize, 0), direct.source_slots.slots.get(url).?.alignment orelse 0);
    }
}

test "a rejected binding or a program of the wrong output fails the loader" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    const platform = fixture.platform;
    // Two rows of two, not the four bytes the tensor holds.
    const Rows = struct {
        pub fn forward(_: @This(), _: Shape, inputs: []const Tensor) Tensor {
            return inputs[0].reshape(.{ 2, 2 });
        }
    };
    // A mesh of devices the platform does not have: the same tensors placed
    // on it, in device and host memory, and a program's output.
    var foreign_physical = platform.replicated_mesh.physical.*;
    const foreign_devices = try allocator.dupe(Sharding.Device, foreign_physical.devices_in_canonical_order);
    defer allocator.free(foreign_devices);
    for (foreign_devices) |*device| device.id += 100;
    foreign_physical.devices_in_canonical_order = foreign_devices;
    var foreign_mesh = platform.replicated_mesh.*;
    foreign_mesh.physical = &foreign_physical;
    const pinned = fixture.store.view().createReplicatedTensor("second", null);
    fixture.store.view().setMemory(pinned, .host_pinned);
    var foreign = [_]Tensor{ fixture.value, pinned, fixture.value };
    for (&foreign) |*tensor| tensor._shape._sharding.mesh = &foreign_mesh;
    // The program places its output replicated, the tensor expects its
    // bytes split over the devices: same dims, another placement. It needs
    // devices that split four bytes.
    var misplaced = fixture.value;
    misplaced._shape = Shape.init(.{ .x = 4 }, .u8).withPartitioning(platform.meshes.get("model").?, .{ .x = .model });
    const splits = platform.devices.len > 1 and 4 % platform.devices.len == 0;

    // No binding, an empty source or program input, a mesh of other
    // devices, and a program of the wrong shape or placement.
    const Case = struct { tensor: Tensor, skip: bool = false };
    const cases = [_]Case{
        .{ .tensor = Tensor.fromShape(fixture.value.shape()) },
        .{ .tensor = fixture.empty },
        .{ .tensor = fixture.computed("empty", fixture.empty, LoaderTestFixture.Identity{}) },
        .{ .tensor = foreign[0] },
        .{ .tensor = foreign[1] },
        .{ .tensor = fixture.computed("value", foreign[2], LoaderTestFixture.Identity{}) },
        .{ .tensor = fixture.computed("value", fixture.value, Rows{}) },
        .{ .tensor = fixture.computed("value", misplaced, LoaderTestFixture.Identity{}), .skip = !splits },
    };
    for (cases) |case| {
        if (case.skip) continue;
        var loader = try Loader.init(allocator, io, platform, .{ .read_parallelism = 2 });
        defer loader.deinit();
        var output = try mem.bufferize(allocator, &case.tensor);
        defer output.deinit();
        try std.testing.expectError(error.InvalidBinding, loader.load(&case.tensor, &output, &fixture.store, .none));
        try LoaderTestFixture.expectFailed(&loader, error.InvalidBinding);
        // The failed load leaves the buffer empty.
        try std.testing.expectEqual(0, output._shards.len);
        try std.testing.expectError(error.InvalidBinding, loader.load(&fixture.value, &output, &fixture.store, .none));
    }
}

test "buffers of another structure fail load before any buffer is written" {
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(std.testing.allocator, std.testing.io);
    defer fixture.deinit();
    const value = fixture.value;
    const second = fixture.second;

    // Each pair holds as many tensors on both sides, in another structure,
    // and a pair precedes each mismatch.
    const Optionals = struct { head: Tensor, a: ?Tensor, b: ?Tensor };
    try expectStructureMismatch(&fixture, Optionals, .{ .head = value, .a = value, .b = null }, .{ .head = value, .a = null, .b = value });
    const Arms = struct { head: Tensor, arm: union(enum) { a: Tensor, b: Tensor }, last: Tensor };
    try expectStructureMismatch(&fixture, Arms, .{ .head = value, .arm = .{ .a = value }, .last = second }, .{ .head = value, .arm = .{ .b = value }, .last = second });
    const Slices = struct { head: Tensor, first: []Tensor, second: []Tensor };
    var two = [_]Tensor{ value, second };
    var one = [_]Tensor{value};
    var other_one = [_]Tensor{second};
    var other_two = [_]Tensor{ second, value };
    try expectStructureMismatch(&fixture, Slices, .{ .head = value, .first = &two, .second = &one }, .{ .head = value, .first = &other_one, .second = &other_two });
}

/// Loads `model` into the buffers bufferized from `built`, which has as
/// many tensors in another structure: `InvalidBinding`, and every buffer as
/// it was.
fn expectStructureMismatch(fixture: *LoaderTestFixture, comptime Model: type, built: Model, model: Model) !void {
    const allocator = std.testing.allocator;
    var loader = try Loader.init(allocator, std.testing.io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    var buffers = try mem.bufferize(allocator, &built);
    defer mem.deinitBufferized(allocator, &buffers);
    // No tensor has this shape, which `load` would replace with its
    // tensor's when it writes a buffer.
    const untouched: Shape = .init(.{ 1, 2, 3 }, .u8);
    meta.forEachVisit(&buffers, *Buffer, struct {
        fn call(_: usize, buffer: *Buffer, shape: Shape) void {
            buffer._shape = shape;
        }
    }.call, .{untouched});
    try std.testing.expectError(error.InvalidBinding, loader.load(&model, &buffers, &fixture.store, .none));
    try LoaderTestFixture.expectFailed(&loader, error.InvalidBinding);
    var written: usize = 0;
    meta.forEachVisit(&buffers, *Buffer, struct {
        fn call(_: usize, buffer: *Buffer, shape: Shape, count: *usize) void {
            if (!buffer._shape.eql(shape) or buffer._shards.len != 0) count.* += 1;
        }
    }.call, .{ untouched, &written });
    try std.testing.expectEqual(0, written);
}

/// Two safetensors files for composite loads, every row 16 bytes (8 u16):
/// `first` holds `a` [3, 8] then `b` [2, 8], adjacent, then `spacer`, then
/// `q` [8, 8], `k` [4, 8] and `v` [4, 8]; `second` holds `plain` [4, 8],
/// then `c` [4, 8], the experts `e{0..3}.w1` and `e{0..3}.w3` [2, 8] and
/// `wide` [64, 8]. `empty` [0, 8] is registered without bytes. Pinned after
/// `init`. Each store takes a copy of `registry` (`testing.storeOf`).
const CompositeFixture = struct {
    tmp: std.testing.TmpDir,
    registry: safetensors.TensorRegistry,
    a: [48]u8,
    b: [32]u8,
    c: [64]u8,
    plain: [64]u8,
    q: [128]u8,
    k: [64]u8,
    v: [64]u8,
    w1: [4][32]u8,
    w3: [4][32]u8,
    wide: [1024]u8,

    const expert_names = [2][4][]const u8{
        .{ "e0.w1", "e1.w1", "e2.w1", "e3.w1" },
        .{ "e0.w3", "e1.w3", "e2.w3", "e3.w3" },
    };

    fn init(self: *CompositeFixture, allocator: std.mem.Allocator, io: std.Io) !void {
        self.tmp = std.testing.tmpDir(.{});
        errdefer self.tmp.cleanup();
        self.registry = .init(allocator);
        errdefer self.registry.deinit();
        testing.pattern(&self.a, 1);
        testing.pattern(&self.b, 2);
        testing.pattern(&self.c, 3);
        testing.pattern(&self.plain, 4);
        testing.pattern(&self.q, 9);
        testing.pattern(&self.k, 10);
        testing.pattern(&self.v, 11);
        for (&self.w1, &self.w3, 0..) |*w1, *w3, e| {
            testing.pattern(w1, @intCast(20 + e));
            testing.pattern(w3, @intCast(30 + e));
        }
        var spacer: [16]u8 = undefined;
        testing.pattern(&spacer, 5);
        testing.pattern(&self.wide, 6);
        try testing.writeSafetensors(allocator, io, self.tmp.dir, "first.safetensors", &self.registry, &.{
            .{ .name = "a", .dtype = "U16", .dims = &.{ 3, 8 }, .bytes = &self.a },
            .{ .name = "b", .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.b },
            .{ .name = "spacer", .dtype = "U16", .dims = &.{ 1, 8 }, .bytes = &spacer },
            .{ .name = "q", .dtype = "U16", .dims = &.{ 8, 8 }, .bytes = &self.q },
            .{ .name = "k", .dtype = "U16", .dims = &.{ 4, 8 }, .bytes = &self.k },
            .{ .name = "v", .dtype = "U16", .dims = &.{ 4, 8 }, .bytes = &self.v },
        });
        try testing.writeSafetensors(allocator, io, self.tmp.dir, "second.safetensors", &self.registry, &.{
            .{ .name = "plain", .dtype = "U16", .dims = &.{ 4, 8 }, .bytes = &self.plain },
            .{ .name = "c", .dtype = "U16", .dims = &.{ 4, 8 }, .bytes = &self.c },
            .{ .name = expert_names[0][0], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w1[0] },
            .{ .name = expert_names[1][0], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w3[0] },
            .{ .name = expert_names[0][1], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w1[1] },
            .{ .name = expert_names[1][1], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w3[1] },
            .{ .name = expert_names[0][2], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w1[2] },
            .{ .name = expert_names[1][2], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w3[2] },
            .{ .name = expert_names[0][3], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w1[3] },
            .{ .name = expert_names[1][3], .dtype = "U16", .dims = &.{ 2, 8 }, .bytes = &self.w3[3] },
            .{ .name = "wide", .dtype = "U16", .dims = &.{ 64, 8 }, .bytes = &self.wide },
        });
        try self.registry.registerTensor(.{
            .file_uri = self.registry.tensors.get("a").?.file_uri,
            .name = "empty",
            .shape = .init(.{ 0, 8 }, .u16),
            .offset = 0,
        });
    }

    fn deinit(self: *CompositeFixture) void {
        self.registry.deinit();
        self.tmp.cleanup();
    }

    fn rows(view: TensorStore.View, name: []const u8) TensorStore.Source {
        return view.source(name, .{ .row, .col });
    }
};

test "loader assembles concatenated and padded sources on every placement, backend, and memory kind" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: CompositeFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    // a, b and c end to end over 16 rows; c alone over 8 rows; b then a
    // over 6 rows. The rest is zero.
    var concatenated: [256]u8 = @splat(0);
    @memcpy(concatenated[0..48], &fixture.a);
    @memcpy(concatenated[48..80], &fixture.b);
    @memcpy(concatenated[80..144], &fixture.c);
    var padded: [128]u8 = @splat(0);
    @memcpy(padded[0..64], &fixture.c);
    var reversed: [96]u8 = @splat(0);
    @memcpy(reversed[0..32], &fixture.b);
    @memcpy(reversed[32..80], &fixture.a);

    const Source = TensorStore.Source;
    const rows = CompositeFixture.rows;
    const Model = struct { concatenated: Tensor, padded: Tensor, reversed: Tensor, plain: Tensor };
    for ([_]usize{ 2, 4 }) |device_count| {
        var devices: testing.Devices = try .init(allocator, io, device_count);
        defer devices.deinit();
        const platform = devices.platform;
        const tp = try devices.mesh("tp");
        var store = try testing.storeOf(allocator, &fixture.registry, .{ .meshes = &.{&tp} });
        defer store.deinit();
        // Rows over the devices (b and c straddle shards on four), every
        // row split over them, and every byte on each of them.
        inline for (.{ .{ .row = .model }, .{ .col = .model }, .{} }) |partitioning| {
            const shards: u64 = if (@typeInfo(@TypeOf(partitioning)).@"struct".field_names.len == 0) 1 else device_count;
            for (std.enums.values(TestBackend)) |kind| {
                for ([_]Memory{ .default, .host_pinned, .host_mapped }) |memory| {
                    var loader = try kind.initLoader(allocator, io, platform, .{ .read_parallelism = 2 });
                    defer loader.deinit();
                    try loader.awaitSetup();
                    if (!loader.backend.?.supportsMemory(memory)) continue;
                    const view = store.view();
                    const model: Model = .{
                        .concatenated = Source.concatenate(&.{ rows(view, "a"), rows(view, "b"), rows(view, "c") }, .row)
                            .pad(0, .{ .row = Source.Pad{ .high = 7 } })
                            .withPartitioning(.tp, partitioning).bind(),
                        // The padded engram-style table: one source.
                        .padded = rows(view, "c").pad(0, .{ .row = Source.Pad{ .high = 4 } }).withPartitioning(.tp, partitioning).bind(),
                        // Out of file order, on the platform's replicated mesh.
                        .reversed = Source.concatenate(&.{ rows(view, "b"), rows(view, "a") }, .row)
                            .pad(0, .{ .row = Source.Pad{ .high = 1 } })
                            .withPartitioning(.replicated, .{}).bind(),
                        .plain = rows(view, "plain").withPartitioning(.tp, partitioning).bind(),
                    };
                    inline for (comptime std.meta.fieldNames(Model)) |name| view.setMemory(@field(model, name), memory);
                    try std.testing.expect(store.bindingOf(model.plain.id).?.load.source.whole() != null);
                    var buffers = try mem.bufferize(allocator, &model);
                    defer mem.deinitBufferized(allocator, &buffers);
                    try loader.load(&model, &buffers, &store, .none);

                    try testing.expectShards(allocator, io, &buffers.concatenated, &concatenated, memory);
                    try testing.expectShards(allocator, io, &buffers.padded, &padded, memory);
                    try testing.expectShards(allocator, io, &buffers.reversed, &reversed, memory);
                    try testing.expectShards(allocator, io, &buffers.plain, &fixture.plain, memory);
                    // Each destination once, padding included.
                    try std.testing.expectEqual(@as(usize, 256 + 128 + 96 + 64), loader.stats.bytes_loaded);
                    // A destination is allocated once per device, whatever its
                    // parts; host memory counts on neither side.
                    if (loader.backend.? == .direct) {
                        const direct = loader.backend.?.direct;
                        const n = platform.devices.len;
                        for (direct.sealed_bytes[0..n], direct.allocated_bytes[0..n]) |sealed, *allocated| try std.testing.expectEqual(sealed, allocated.load(.acquire));
                        for (devices.physical.devices_in_canonical_order) |device| {
                            const expected: u64 = if (memory.isHost()) 0 else (256 + 128 + 64) / shards + 96;
                            try std.testing.expectEqual(expected, direct.sealed_bytes[device.id]);
                        }
                    }
                }
            }
        }
    }
}

test "loader assembles interleaved, stacked and split sources on every backend" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: CompositeFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    const Source = TensorStore.Source;
    const rows = CompositeFixture.rows;
    const row = 16;

    // Experts with their two projections concatenated, then row by row.
    var concatenated_experts: [256]u8 = undefined;
    var interleaved_experts: [256]u8 = undefined;
    for (0..4) |e| {
        @memcpy(concatenated_experts[e * 64 ..][0..32], &fixture.w1[e]);
        @memcpy(concatenated_experts[e * 64 + 32 ..][0..32], &fixture.w3[e]);
        for (0..2) |r| {
            @memcpy(interleaved_experts[e * 64 + r * 2 * row ..][0..row], fixture.w1[e][r * row ..][0..row]);
            @memcpy(interleaved_experts[e * 64 + (r * 2 + 1) * row ..][0..row], fixture.w3[e][r * row ..][0..row]);
        }
    }

    const Model = struct { qkv: Tensor, concatenated: Tensor, interleaved: Tensor, head: Tensor, tail: Tensor };
    for ([_]usize{ 2, 4 }) |device_count| {
        var devices: testing.Devices = try .init(allocator, io, device_count);
        defer devices.deinit();
        const platform = devices.platform;
        const tp = try devices.mesh("tp");
        var store = try testing.storeOf(allocator, &fixture.registry, .{ .meshes = &.{&tp} });
        defer store.deinit();
        const view = store.view();
        const groups: i64 = @intCast(device_count);

        // q, k and v cut in one group per device: each device holds its rows
        // of every member, contiguous. Every part has `groups` runs.
        var members: [3]Source = undefined;
        for (&members, [_][]const u8{ "q", "k", "v" }) |*member, name| {
            member.* = rows(view, name).splitAxis(.row, .{ .group = groups, .r = -1 });
        }
        var experts: [2]Source = undefined;
        for (&experts, CompositeFixture.expert_names) |*stacked, names| {
            var per_expert: [4]Source = undefined;
            for (&per_expert, names) |*expert, name| expert.* = rows(view, name);
            stacked.* = Source.stack(&per_expert, 0, .expert);
        }
        const fused = Source.concatenate(&.{ rows(view, "q"), rows(view, "k") }, .row);
        // A part of q, and the rest of q with all of k.
        const head = fused.slice(.row, .{ .end = 4 });
        const tail = fused.slice(.row, .{ .start = 4 });
        const model: Model = .{
            .qkv = Source.concatenate(&members, .r).merge(.{ .row = .{ .group, .r } }).withPartitioning(.tp, .{ .row = .model }).bind(),
            // Experts are whole rows of the merged axis, one or two per device.
            .concatenated = Source.concatenate(&experts, .row)
                .merge(.{ .rows = .{ .expert, .row } })
                .withPartitioning(.tp, .{ .rows = .model }).bind(),
            .interleaved = Source.stack(&experts, 2, .proj)
                .merge(.{ .rows = .{ .expert, .row, .proj } })
                .withPartitioning(.tp, .{ .rows = .model }).bind(),
            .head = head.withPartitioning(.replicated, .{}).bind(),
            .tail = tail.withPartitioning(.tp, .{ .row = .model }).bind(),
        };
        var lowering: std.heap.ArenaAllocator = .init(allocator);
        defer lowering.deinit();
        const qkv_parts = try store.bindingOf(model.qkv.id).?.load.source.lower(lowering.allocator());
        try std.testing.expectEqual(@as(usize, 3), qkv_parts.len);
        for (qkv_parts) |part| try std.testing.expectEqual(@as(u64, device_count), part.lattice.runs());

        var qkv: [256]u8 = undefined;
        var at: usize = 0;
        for (0..device_count) |g| {
            for ([_][]const u8{ &fixture.q, &fixture.k, &fixture.v }) |member| {
                const per_group = member.len / device_count;
                @memcpy(qkv[at..][0..per_group], member[g * per_group ..][0..per_group]);
                at += per_group;
            }
        }
        var tail_bytes: [128]u8 = undefined;
        @memcpy(tail_bytes[0..64], fixture.q[64..128]);
        @memcpy(tail_bytes[64..], &fixture.k);

        for (std.enums.values(TestBackend)) |kind| {
            var buffers = try mem.bufferize(allocator, &model);
            defer mem.deinitBufferized(allocator, &buffers);
            var loader = try kind.initLoader(allocator, io, platform, .{ .read_parallelism = 2 });
            defer loader.deinit();
            try loader.load(&model, &buffers, &store, .none);

            try testing.expectShards(allocator, io, &buffers.qkv, &qkv, .default);
            try testing.expectShards(allocator, io, &buffers.concatenated, &concatenated_experts, .default);
            try testing.expectShards(allocator, io, &buffers.interleaved, &interleaved_experts, .default);
            try testing.expectShards(allocator, io, &buffers.head, fixture.q[0..64], .default);
            try testing.expectShards(allocator, io, &buffers.tail, &tail_bytes, .default);
        }
    }
}

test "loader gathers strided sources: a row interleave across files, broadcasts and a transpose on every backend" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const Source = TensorStore.Source;
    // Rows of 16 bytes: g and u interleave row by row, 96 runs each; s0 and
    // s1 repeat 100 and 60 times; z [24, 4] is transposed, 96 runs of two
    // bytes, then padded with two zero rows. Every part has more runs than
    // expand, so the direct backend gathers them, its jobs reading g's rows
    // from one file and u's from the other.
    var g: [96 * 16]u8 = undefined;
    var u: [96 * 16]u8 = undefined;
    var z: [24 * 8]u8 = undefined;
    var s0: [4]u8 = undefined;
    var s1: [4]u8 = undefined;
    testing.pattern(&g, 1);
    testing.pattern(&u, 2);
    testing.pattern(&z, 3);
    testing.pattern(&s0, 4);
    testing.pattern(&s1, 5);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "first.safetensors", &registry, &.{
        .{ .name = "g", .dtype = "U16", .dims = &.{ 96, 8 }, .bytes = &g },
        .{ .name = "s0", .dtype = "F32", .dims = &.{}, .bytes = &s0 },
        .{ .name = "z", .dtype = "U16", .dims = &.{ 24, 4 }, .bytes = &z },
    });
    try testing.writeSafetensors(allocator, io, tmp.dir, "second.safetensors", &registry, &.{
        .{ .name = "s1", .dtype = "F32", .dims = &.{}, .bytes = &s1 },
        .{ .name = "u", .dtype = "U16", .dims = &.{ 96, 8 }, .bytes = &u },
    });

    var interleaved: [192 * 16]u8 = undefined;
    for (0..96) |r| {
        @memcpy(interleaved[2 * r * 16 ..][0..16], g[r * 16 ..][0..16]);
        @memcpy(interleaved[(2 * r + 1) * 16 ..][0..16], u[r * 16 ..][0..16]);
    }
    var scales: [160 * 4]u8 = undefined;
    for (0..160) |i| @memcpy(scales[i * 4 ..][0..4], if (i < 100) &s0 else &s1);
    var transposed: [6 * 48]u8 = @splat(0);
    for (0..4) |column| {
        for (0..24) |row| @memcpy(transposed[column * 48 + row * 2 ..][0..2], z[row * 8 + column * 2 ..][0..2]);
    }

    const Model = struct { by_rows: Tensor, by_columns: Tensor, scales_by_rows: Tensor, scales_by_columns: Tensor, transposed: Tensor, transposed_by_columns: Tensor };
    for ([_]usize{ 1, 2, 4 }) |device_count| {
        var devices: testing.Devices = try .init(allocator, io, device_count);
        defer devices.deinit();
        const tp = try devices.mesh("tp");
        var store = try testing.storeOf(allocator, &registry, .{ .meshes = &.{&tp} });
        defer store.deinit();
        const view = store.view();
        const rows = Source.stack(&.{ view.source("g", .{ .row, .col }), view.source("u", .{ .row, .col }) }, 1, .proj)
            .merge(.{ .row = .{ .row, .proj } });
        const repeated = Source.concatenate(&.{
            view.source("s0", .{}).broad(Shape.init(.{ .c = 100 }, .f32)),
            view.source("s1", .{}).broad(Shape.init(.{ .c = 60 }, .f32)),
        }, .c).splitAxis(.c, .{ .row = 40, .col = 4 });
        const flipped = view.source("z", .{ .row, .col }).transpose(.{ .col, .row }).withTags(.{ .row, .col })
            .pad(0, .{ .row = Tensor.Pad{ .high = 2 } });
        const model: Model = .{
            .by_rows = rows.withPartitioning(.tp, .{ .row = .model }).bind(),
            .by_columns = rows.withPartitioning(.tp, .{ .col = .model }).bind(),
            .scales_by_rows = repeated.withPartitioning(.tp, .{ .row = .model }).bind(),
            .scales_by_columns = repeated.withPartitioning(.tp, .{ .col = .model }).bind(),
            .transposed = flipped.withPartitioning(.replicated, .{}).bind(),
            .transposed_by_columns = flipped.withPartitioning(.tp, .{ .col = .model }).bind(),
        };
        for (std.enums.values(TestBackend)) |kind| {
            const alignments: []const usize = if (kind == .default) &.{ 0, 64 } else &.{0};
            for (alignments) |alignment| {
                var buffers = try mem.bufferize(allocator, &model);
                defer mem.deinitBufferized(allocator, &buffers);
                var loader = try kind.initLoader(allocator, io, devices.platform, .{ .read_parallelism = 2 });
                defer loader.deinit();
                // Jobs of 128 bytes: every destination takes several.
                try loader.awaitSetup();
                switch (loader.backend.?) {
                    .direct => |direct| {
                        direct.plan_config.request_size = 256;
                        direct.reads.alignment = alignment;
                    },
                    .buffered => {},
                }
                try loader.load(&model, &buffers, &store, .none);
                try testing.expectShards(allocator, io, &buffers.by_rows, &interleaved, .default);
                try testing.expectShards(allocator, io, &buffers.by_columns, &interleaved, .default);
                try testing.expectShards(allocator, io, &buffers.scales_by_rows, &scales, .default);
                try testing.expectShards(allocator, io, &buffers.scales_by_columns, &scales, .default);
                try testing.expectShards(allocator, io, &buffers.transposed, &transposed, .default);
                try testing.expectShards(allocator, io, &buffers.transposed_by_columns, &transposed, .default);
            }
        }
    }
}

test "loader gathers a block-scale swizzle, its padding zero, on every backend" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    // Scales [e=4, m=31, k=6] in the 128x4 layout at 8x4: m padded to 32
    // and tiled by 2x4, k padded to 8. Its parts repeat runs of four bytes
    // or two, more than expand, so the direct backend gathers them.
    var scales: [4 * 31 * 6]u8 = undefined;
    testing.pattern(&scales, 7);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "scales.safetensors", &registry, &.{
        .{ .name = "scales", .dtype = "U8", .dims = &.{ 4, 31, 6 }, .bytes = &scales },
    });
    var swizzled: [4 * 32 * 8]u8 = @splat(0);
    for (0..4) |e| for (0..4) |mo| for (0..2) |ko| for (0..4) |mi| for (0..2) |m4| for (0..4) |ki| {
        const m = mo * 8 + m4 * 4 + mi;
        const k = ko * 4 + ki;
        const flat = (((mo * 2 + ko) * 4 + mi) * 2 + m4) * 4 + ki;
        if (m < 31 and k < 6) swizzled[e * 256 + flat] = scales[(e * 31 + m) * 6 + k];
    };

    const Model = struct { replicated: Tensor, by_rows: Tensor };
    for ([_]usize{ 1, 2, 4 }) |device_count| {
        var devices: testing.Devices = try .init(allocator, io, device_count);
        defer devices.deinit();
        const tp = try devices.mesh("tp");
        var store = try testing.storeOf(allocator, &registry, .{ .meshes = &.{&tp} });
        defer store.deinit();
        const swizzle = store.view().source("scales", .{ .e, .m, .k })
            .pad(0, .{ .m = Tensor.Pad{ .high = 1 }, .k = Tensor.Pad{ .high = 2 } })
            .splitAxis(.m, .{ .mo = -1, .m4 = 2, .mi = 4 })
            .splitAxis(.k, .{ .ko = -1, .ki = 4 })
            .transpose(.{ .e, .mo, .ko, .mi, .m4, .ki })
            .merge(.{ .flat = .{ .mo, .ko, .mi, .m4, .ki } });
        const model: Model = .{
            .replicated = swizzle.withPartitioning(.replicated, .{}).bind(),
            .by_rows = swizzle.withPartitioning(.tp, .{ .e = .model }).bind(),
        };
        for (std.enums.values(TestBackend)) |kind| {
            const alignments: []const usize = if (kind == .default) &.{ 0, 64 } else &.{0};
            for (alignments) |alignment| {
                var buffers = try mem.bufferize(allocator, &model);
                defer mem.deinitBufferized(allocator, &buffers);
                var loader = try kind.initLoader(allocator, io, devices.platform, .{ .read_parallelism = 2 });
                defer loader.deinit();
                // Jobs of at most 1024 bytes, each reading the 744 source
                // bytes whole: the swizzle reorders its runs.
                try loader.awaitSetup();
                switch (loader.backend.?) {
                    .direct => |direct| {
                        direct.plan_config.request_size = 1024;
                        direct.reads.alignment = alignment;
                    },
                    .buffered => {},
                }
                try loader.load(&model, &buffers, &store, .none);
                try testing.expectShards(allocator, io, &buffers.replicated, &swizzled, .default);
                try testing.expectShards(allocator, io, &buffers.by_rows, &swizzled, .default);
            }
        }
    }
}

test "bindings the loader cannot fill fail it before submission" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: CompositeFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    // Three nibbles: whole bytes hold no element boundary past the first two.
    try fixture.registry.registerTensor(.{
        .file_uri = fixture.registry.tensors.get("a").?.file_uri,
        .name = "nibbles",
        .shape = .init(.{3}, .u4),
        .offset = 0,
    });
    try fixture.registry.registerTensor(.{
        .file_uri = fixture.registry.tensors.get("a").?.file_uri,
        .name = "nibble_rows",
        .shape = .init(.{ 2, 3 }, .f4e2m1),
        .offset = 0,
    });
    const platform = testing.env();
    var store = try testing.storeOf(allocator, &fixture.registry, .{ .meshes = &.{platform.replicated_mesh} });
    defer store.deinit();
    const Source = TensorStore.Source;
    const view = store.view();
    const rows = CompositeFixture.rows;

    const rejected = [_]Tensor{
        // Nothing to read: an empty tensor padded.
        rows(view, "empty").pad(0, .{ .row = Source.Pad{ .high = 8 } }).withPartitioning(.replicated, .{}).bind(),
        // Twelve bits: its one run ends inside a byte (no known checkpoint
        // has one).
        view.createReplicatedTensor("nibbles", null),
        // Strided parts into host memory.
        host: {
            const tensor = rows(view, "wide").transpose(.{}).withPartitioning(.replicated, .{}).bind();
            view.setMemory(tensor, .host_pinned);
            break :host tensor;
        },
        // Three whole bytes, in rows of three nibbles that do not pack, as a
        // tensor and as a program input.
        view.createReplicatedTensor("nibble_rows", null),
        Source.bindProgram(&.{view.source("nibble_rows", null).withPartitioning(.replicated, .{})}, .init(.{3}, .u8), LoaderTestFixture.Identity{}),
        // A program input whose transpose reads its 1024 source bytes in
        // every job, more than one read.
        Source.bindProgram(&.{rows(view, "wide").transpose(.{}).withPartitioning(.replicated, .{})}, .init(.{ 8, 64 }, .u16), LoaderTestFixture.Identity{}),
    };
    for (&rejected) |*tensor| {
        var loader = try Loader.init(allocator, io, platform, .{ .read_parallelism = 2 });
        defer loader.deinit();
        // One read holds half of `wide`; the buffered backend reads any part.
        try loader.awaitSetup();
        switch (loader.backend.?) {
            .direct => |direct| direct.plan_config.request_size = 512,
            .buffered => if (tensor == &rejected[rejected.len - 1]) continue,
        }
        var output = try mem.bufferize(allocator, tensor);
        defer output.deinit();
        try std.testing.expectError(error.InvalidBinding, loader.load(tensor, &output, &store, .none));
        try LoaderTestFixture.expectFailed(&loader, error.InvalidBinding);
    }
}

test "loader fills gaps, reordered and strided rows, and a transpose on every backend" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: CompositeFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    const platform = testing.env();
    var store = try testing.storeOf(allocator, &fixture.registry, .{ .meshes = &.{platform.replicated_mesh} });
    defer store.deinit();
    const Source = TensorStore.Source;
    const Pad = Source.Pad;
    const view = store.view();
    const rows = CompositeFixture.rows;
    const a = rows(view, "a");

    // b's second row past a gap, the rest zero; b then a, each padded; a's
    // last row before its first two, one source feeding two parts; a's
    // rows every other row, a strided part of few runs, expanded; and a
    // transpose, 512 runs of two bytes, gathered.
    const Model = struct { sparse: Tensor, padded: Tensor, swapped: Tensor, strided: Tensor, transposed: Tensor };
    const model: Model = .{
        .sparse = rows(view, "b").slice(.row, .{ .start = 1 }).pad(0, .{ .row = Pad{ .low = 4, .high = 3 } }).withPartitioning(.replicated, .{}).bind(),
        .padded = Source.concatenate(&.{
            rows(view, "b").pad(0, .{ .row = Pad{ .high = 2 } }),
            a.pad(0, .{ .row = Pad{ .high = 1 } }),
        }, .row).withPartitioning(.replicated, .{}).bind(),
        .swapped = Source.concatenate(&.{ a.slice(.row, .{ .start = 2 }), a.slice(.row, .{ .end = 2 }) }, .row)
            .pad(0, .{ .row = Pad{ .high = 5 } }).withPartitioning(.replicated, .{}).bind(),
        .strided = a.pad(0, .{ .row = Pad{ .interior = 1, .high = 3 } }).withPartitioning(.replicated, .{}).bind(),
        .transposed = rows(view, "wide").transpose(.{}).withPartitioning(.replicated, .{}).bind(),
    };
    var transposed_bytes: [1024]u8 = undefined;
    for (0..8) |column| {
        for (0..64) |row| @memcpy(transposed_bytes[column * 128 + row * 2 ..][0..2], fixture.wide[row * 16 + column * 2 ..][0..2]);
    }
    for (std.enums.values(TestBackend)) |kind| {
        var buffers = try mem.bufferize(allocator, &model);
        defer mem.deinitBufferized(allocator, &buffers);
        var loader = try kind.initLoader(allocator, io, platform, .{ .read_parallelism = 2 });
        defer loader.deinit();
        try loader.load(&model, &buffers, &store, .none);

        var expected: [128]u8 = @splat(0);
        @memcpy(expected[64..80], fixture.b[16..32]);
        try testing.expectShards(allocator, io, &buffers.sparse, &expected, .default);
        expected = @splat(0);
        @memcpy(expected[0..32], &fixture.b);
        @memcpy(expected[64..112], &fixture.a);
        try testing.expectShards(allocator, io, &buffers.padded, &expected, .default);
        expected = @splat(0);
        @memcpy(expected[0..16], fixture.a[32..48]);
        @memcpy(expected[16..48], fixture.a[0..32]);
        try testing.expectShards(allocator, io, &buffers.swapped, &expected, .default);
        expected = @splat(0);
        for (0..3) |i| @memcpy(expected[i * 32 ..][0..16], fixture.a[i * 16 ..][0..16]);
        try testing.expectShards(allocator, io, &buffers.strided, &expected, .default);
        try testing.expectShards(allocator, io, &buffers.transposed, &transposed_bytes, .default);
    }
}

test "a program takes its inputs from sources, in order" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    const Source = TensorStore.Source;
    const view = fixture.store.view();

    // value's first half then second's last half, assembled by the loader,
    // and second as it is: the program subtracts the second input from the
    // first, which tells them apart.
    const Sub = struct {
        pub fn forward(_: @This(), _: Shape, inputs: []const Tensor) Tensor {
            return inputs[0].sub(inputs[1]);
        }
    };
    const assembled = Source.concatenate(&.{
        view.source("value", .{.x}).slice(.x, .{ .end = 2 }),
        view.source("second", .{.x}).slice(.x, .{ .start = 2 }),
    }, .x);
    const second = view.source("second", .{.x});
    const inputs = [_]Source.Placed{ assembled.withPartitioning(.replicated, .{}), second.withPartitioning(.replicated, .{}) };
    const tensor = Source.bindProgram(&inputs, second.shape(), Sub{});
    const compute = fixture.store.bindingOf(tensor.id).?.compute;
    try std.testing.expectEqual(2, compute.inputs.len);
    try std.testing.expect(compute.program.as(Sub) != null and compute.program.as(LoaderTestFixture.Identity) == null);
    try std.testing.expect(compute.inputs[0].whole() == null);
    try std.testing.expect(compute.inputs[1].whole() != null);
    var loader = try Loader.init(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    var output = try mem.bufferize(allocator, &tensor);
    defer output.deinit();
    try loader.load(&tensor, &output, &fixture.store, .none);
    // { 1, 2, 7, 8 } - { 5, 6, 7, 8 }, wrapping.
    try testing.expectShards(allocator, io, &output, &.{ 252, 252, 0, 0 }, .default);
}

test "a program places its output as the tensor it computes, sharded or replicated" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    var rows: [64]u8 = undefined;
    testing.pattern(&rows, 4);
    try testing.writeSafetensors(allocator, io, tmp.dir, "rows.safetensors", &registry, &.{
        .{ .name = "rows", .dtype = "U16", .dims = &.{ 4, 8 }, .bytes = &rows },
    });
    var devices: testing.Devices = try .init(allocator, io, 2);
    defer devices.deinit();
    const tp = try devices.mesh("tp");
    var store: TensorStore = .init(allocator, &registry, .{ .meshes = &.{&tp} });
    defer store.deinit();

    // The program receives `platform.placedShape(output)`, so
    // `inputs[0].withPartitioningOf(output)` handles both sharding a
    // replicated input and replicating a sharded input.
    const Place = struct {
        pub fn forward(_: @This(), output: Shape, inputs: []const Tensor) Tensor {
            std.debug.assert(output._sharding.mesh != null);
            return inputs[0].withPartitioningOf(output);
        }
    };
    const source = store.view().source("rows", .{ .row, .col });
    const sharded_output = source.withPartitioning(.tp, .{ .row = .model }).shape;
    const sharded_tensor = TensorStore.Source.bindProgram(&.{source.withPartitioning(.replicated, .{})}, sharded_output, Place{});
    const replicated_output = source.shape();
    const replicated_tensor = TensorStore.Source.bindProgram(&.{source.withPartitioning(.tp, .{ .row = .model })}, replicated_output, Place{});

    const Model = struct { sharded: Tensor, replicated: Tensor };
    const model: Model = .{ .sharded = sharded_tensor, .replicated = replicated_tensor };
    var loader = try Loader.init(allocator, io, devices.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);
    try loader.load(&model, &buffers, &store, .none);
    try testing.expectShards(allocator, io, &buffers.sharded, &rows, .default);
    try testing.expectShards(allocator, io, &buffers.replicated, &rows, .default);
}

test "a padded host-mapped table stays in host memory and serves device gathers in place" {
    // The engram arrangement: one source of 264-byte rows, an odd row count
    // padded to a multiple of 8, rows sharded over every device, delivered
    // as device-kind views of pinned host memory. A program gathers rows
    // from each device's local shard.
    try expectHostTableGathers(.rows);
}

test "a replicated host-mapped table is one allocation that every device reads in place" {
    // The same table on every device: the direct loader makes it one
    // allocation (`direct_loader.DestinationState.initHost`), each device's
    // shard a view of it, and every device's kernels gather from it.
    try expectHostTableGathers(.replicated);
}

/// Loads a padded table as `host_mapped`, rows sharded over every device or
/// replicated on each, and gathers rows of each device's shard on that
/// device. The table is freed while the gather is queued behind matrix
/// products: its memory must outlive the read, and go once it is done.
fn expectHostTableGathers(placement: enum { rows, replicated }) !void {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const rows: usize = 100_003;
    const row_bytes: usize = 264;
    const gathered: usize = 256;

    // The accelerator under test, or four CPU devices.
    const shared = testing.env();
    const owned: ?*Platform = if (shared.target == .cpu)
        try Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 4 } })
    else
        null;
    defer if (owned) |platform| platform.deinit(allocator, io);
    const platform: *const Platform = if (owned) |p| p else shared;
    const api = platform.pjrt_api;
    const mesh: *const Sharding.Mesh = if (owned) |p|
        try p.registerMesh("model", .mesh(.{ .model = .high_bandwidth }))
    else
        shared.meshes.get("model").?;
    const devices = mesh.devicesInCanonicalOrder();
    const shard_count = devices.len;

    const padded_rows = std.mem.alignForward(usize, rows, @max(8, shard_count));
    const shard_rows = if (placement == .rows) padded_rows / shard_count else padded_rows;
    if (placement == .rows) try std.testing.expectEqual(padded_rows, shard_rows * shard_count);
    const padded = try allocator.alloc(u8, padded_rows * row_bytes);
    defer allocator.free(padded);
    @memset(padded, 0);
    for (0..rows) |row| {
        const bytes = padded[row * row_bytes ..][0..row_bytes];
        // The row's number first, so a misplaced row cannot pass for another.
        std.mem.writeInt(u32, bytes[0..4], @intCast(row + 1), .little);
        for (bytes[4..], 4..) |*byte, column| byte.* = @as(u8, @truncate(row *% 131 +% column *% 7)) | 1;
    }

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "table.safetensors", &registry, &.{
        .{ .name = "table", .dtype = "U8", .dims = &.{ @intCast(rows), @intCast(row_bytes) }, .bytes = padded[0 .. rows * row_bytes] },
    });
    var store: TensorStore = .init(allocator, &registry, .{ .meshes = &.{mesh} });
    defer store.deinit();
    const source = store.view().source("table", .{ .row, .channel })
        .pad(0, .{ .row = TensorStore.Source.Pad{ .high = @intCast(padded_rows - rows) } });
    const table = switch (placement) {
        .rows => source.withPartitioning(.model, .{ .row = .model }).bind(),
        .replicated => source.withPartitioning(.model, .{}).bind(),
    };
    store.view().setMemory(table, .host_mapped);
    try std.testing.expectEqual(@as(i64, @intCast(padded_rows)), table.dim(.row));

    const live_before = buffer_mod.liveHostAllocations();
    var loader = try Loader.init(allocator, io, platform, .{ .read_parallelism = 4 });
    defer loader.deinit();
    // The device allocators' counts, once the set-up's calibration has
    // allocated on the devices. Bytes in use would not do: CUDA's counts
    // what its pool holds, which freed memory leaves room in. CPU's plugin
    // counts nothing.
    try loader.awaitSetup();
    if (!loader.backend.?.supportsMemory(.host_mapped)) return error.SkipZigTest;
    var allocations: [Platform.MAX_NUM_DEVICES]?u64 = undefined;
    for (devices) |device| allocations[device.id] = platform.devices[device.id].memoryStats().num_allocs;
    var device_table = try mem.bufferize(allocator, &table);
    var freed = false;
    defer if (!freed) device_table.deinit();
    try loader.load(&table, &device_table, &store, .none);
    // The table took no device memory: nothing was allocated on a device.
    for (devices) |device| if (allocations[device.id]) |before| {
        try std.testing.expectEqual(before, platform.devices[device.id].memoryStats().num_allocs.?);
    };
    try std.testing.expectEqual(padded.len, loader.stats.bytes_loaded);
    try testing.expectShards(allocator, io, &device_table, padded, .host_mapped);
    // A row shard is one allocation per device, a replicated table one.
    try std.testing.expectEqual(live_before + if (placement == .rows) shard_count else 1, buffer_mod.liveHostAllocations());

    const first_pointer = try device_table._shards.get(0).opaqueDeviceMemoryDataPointer(api);
    for (devices, device_table._shards.constSlice()) |device, shard| {
        // Replicas share one allocation; row shards never do.
        const pointer = try shard.opaqueDeviceMemoryDataPointer(api);
        const shares = placement == .replicated and shard_count > 1;
        if (device.id != devices[0].id) try std.testing.expectEqual(shares, pointer == first_pointer);
    }

    // Each device gathers `gathered` rows of its own shard, the padding
    // rows of the last one included (of every replica, replicated), once
    // a chain of matrix products is done: the indices depend on them.
    const Gather = struct {
        fn forward(table_: Tensor, indices: Tensor, ballast: Tensor) Tensor {
            var product = ballast;
            for (0..8) |_| product = product.dot(product.withTags(.{ .k, .j }), .k, .{}).withTags(.{ .i, .k });
            // Zero, as every product keeps the ballast's positive entries.
            const offset: Tensor = .select(
                product.sum(.i).sum(.k).reshape(Shape.init(.{}, .f32)).cmp(.LT, .scalar(0, .f32)),
                .scalar(1, .u32),
                .scalar(0, .u32),
            );
            const output: Shape = Shape.init(.{ .shard = indices.dim(.shard), .bytes = indices.dim(.k) * table_.dim(.channel) }, .u8);
            // Each device's own shard of the table, as it was loaded.
            const table_spec: Sharding.Partitioning.Logical = if (table_.shape().partition(.row) == .replicated) .replicated else .init(.{ .row = .model });
            return ops.manualComputation((struct {
                fn body(inputs: struct { table: Tensor, indices: Tensor, offset: Tensor }, local: Shape) Tensor {
                    const shifted = inputs.indices.add(inputs.offset.broad(inputs.indices.shape()));
                    return inputs.table.gather(.{ .row = shifted }, .{}).reshape(local);
                }
            }).body, .{ .table = table_, .indices = indices, .offset = offset }, output, table_.shape()._sharding.mesh.?, .{
                .in_specs = .{ .table = table_spec, .indices = .init(.{ .shard = .model }), .offset = .replicated },
                .out_specs = .init(.{ .shard = .model }),
            });
        }
    };
    const indices_shape = Shape.init(.{ .shard = shard_count, .k = gathered }, .u32).withPartitioning(mesh, .{ .shard = .model });
    const indices = try allocator.alloc(u32, shard_count * gathered);
    defer allocator.free(indices);
    for (0..shard_count) |shard| {
        const local = indices[shard * gathered ..][0..gathered];
        for (local, 0..) |*index, k| index.* = @intCast((k * 7919 + shard * 104_729) % shard_rows);
        // The first and last rows of every shard; on the last device these
        // are padding.
        local[0] = 0;
        local[1] = @intCast(shard_rows - 1);
        local[2] = @intCast(shard_rows - 2);
    }
    var indices_buffer: Buffer = try .from(io, platform, indices_shape, std.mem.sliceAsBytes(indices), .{});
    defer indices_buffer.deinit();
    // Milliseconds of products on an accelerator; a token amount on CPU.
    const ballast_dim: usize = if (platform.target == .cpu) 32 else 4096;
    const ballast_shape = Shape.init(.{ .i = ballast_dim, .k = ballast_dim }, .f32).withPartitioning(mesh, .{});
    const ballast = try allocator.alloc(f32, ballast_dim * ballast_dim);
    defer allocator.free(ballast);
    @memset(ballast, 1.0 / @as(f32, @floatFromInt(ballast_dim)));
    var ballast_buffer: Buffer = try .from(io, platform, ballast_shape, std.mem.sliceAsBytes(ballast), .{});
    defer ballast_buffer.deinit();

    const exe = try platform.compileFn(allocator, io, Gather.forward, .{ Tensor.fromShape(table.shape()), Tensor.fromShape(indices_shape), Tensor.fromShape(ballast_shape) }, .{ .meshes = &.{mesh} });
    defer exe.deinit();
    var args = try exe.args(allocator);
    defer args.deinit(allocator);
    var results = try exe.results(allocator);
    defer results.deinit(allocator);
    args.set(.{ device_table, indices_buffer, ballast_buffer });
    try exe.call(io, args, &results, .{});
    var output = results.get(Buffer);
    defer output.deinit();

    // The table goes while the gather may still have to read it. Pinned
    // buffers of its size and another pattern would take its memory had it
    // gone early, and the gather would return their bytes.
    device_table.deinit();
    freed = true;
    const decoy_bytes = try allocator.alloc(u8, padded.len);
    defer allocator.free(decoy_bytes);
    @memset(decoy_bytes, 0xee);
    var decoy: Buffer = try .from(io, platform, table.shape(), decoy_bytes, .{ .memory = .host_pinned });
    defer decoy.deinit();

    const expected = try allocator.alloc(u8, shard_count * gathered * row_bytes);
    defer allocator.free(expected);
    for (0..shard_count) |shard| {
        for (0..gathered) |k| {
            const first_row = if (placement == .rows) shard * shard_rows else 0;
            const row = first_row + indices[shard * gathered + k];
            @memcpy(expected[(shard * gathered + k) * row_bytes ..][0..row_bytes], padded[row * row_bytes ..][0..row_bytes]);
        }
    }
    try testing.expectShards(allocator, io, &output, expected, .default);

    // The allocations go with their last views, once nothing reads them;
    // PJRT may drop the views on its own threads just after the output is
    // ready.
    var polls: usize = 0;
    while (buffer_mod.liveHostAllocations() != live_before) : (polls += 1) {
        if (polls == 5000) return error.TestUnexpectedResult;
        try io.sleep(.fromMilliseconds(1), .awake);
    }

    // The control: the same table in device memory is allocated on every
    // device, so the check after the load above can fail.
    const device_copy = switch (placement) {
        .rows => source.withPartitioning(.model, .{ .row = .model }).bind(),
        .replicated => source.withPartitioning(.model, .{}).bind(),
    };
    for (devices) |device| allocations[device.id] = platform.devices[device.id].memoryStats().num_allocs;
    var device_buffer = try mem.bufferize(allocator, &device_copy);
    defer device_buffer.deinit();
    try loader.load(&device_copy, &device_buffer, &store, .none);
    for (devices) |device| if (allocations[device.id]) |before| {
        try std.testing.expect(platform.devices[device.id].memoryStats().num_allocs.? > before);
    };
}

test "the front end loads through the buffered backend and fails with it" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    var loader = try Loader.initBuffered(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();

    // A tensor, one assembled from value's first half and second's last
    // half, one padded with zeros, and a program tensor, in a group of its
    // own.
    const Source = TensorStore.Source;
    const view = fixture.store.view();
    const Model = struct { value: Tensor, assembled: Tensor, padded: Tensor, computed: Tensor };
    const model: Model = .{
        .value = fixture.value,
        .assembled = Source.concatenate(&.{
            view.source("value", .{.x}).slice(.x, .{ .end = 2 }),
            view.source("second", .{.x}).slice(.x, .{ .start = 2 }),
        }, .x).withPartitioning(.replicated, .{}).bind(),
        .padded = view.source("second", .{.x}).pad(0, .{ .x = Source.Pad{ .high = 2 } }).withPartitioning(.replicated, .{}).bind(),
        .computed = fixture.computed("value", fixture.value, LoaderTestFixture.Add{ .value = 1 }),
    };
    var buffers = try mem.bufferize(allocator, &model);
    defer mem.deinitBufferized(allocator, &buffers);
    try loader.load(&model, &buffers, &fixture.store, .none);
    try testing.expectShards(allocator, io, &buffers.value, &LoaderTestFixture.contents, .default);
    try testing.expectShards(allocator, io, &buffers.assembled, &.{ 1, 2, 7, 8 }, .default);
    try testing.expectShards(allocator, io, &buffers.padded, &.{ 5, 6, 7, 8, 0, 0 }, .default);
    try testing.expectShards(allocator, io, &buffers.computed, &.{ 2, 3, 4, 5 }, .default);

    // A missing file fails the loader, and every later call with it.
    var broken = try mem.bufferize(allocator, &fixture.missing);
    defer broken.deinit();
    try std.testing.expectError(error.FileNotFound, loader.load(&fixture.missing, &broken, &fixture.store, .none));
    try LoaderTestFixture.expectFailed(&loader, error.FileNotFound);
    try std.testing.expectEqual(@as(usize, 0), broken._shards.len);
    try std.testing.expectError(error.FileNotFound, loader.load(&fixture.value, &broken, &fixture.store, .none));
}

test "the buffered backend refuses host memory, which CPU's devices have" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var fixture: LoaderTestFixture = undefined;
    try fixture.init(allocator, io);
    defer fixture.deinit();
    var loader = try Loader.initBuffered(allocator, io, fixture.platform, .{ .read_parallelism = 2 });
    defer loader.deinit();
    const pinned = fixture.store.view().createReplicatedTensor("second", null);
    fixture.store.view().setMemory(pinned, .host_pinned);
    var buffer = try mem.bufferize(allocator, &pinned);
    defer buffer.deinit();
    try std.testing.expectError(error.InvalidBinding, loader.load(&pinned, &buffer, &fixture.store, .none));
    try LoaderTestFixture.expectFailed(&loader, error.InvalidBinding);
    try std.testing.expectEqual(@as(usize, 0), buffer._shards.len);
}

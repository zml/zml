//! The direct backend. A submission's parts are planned one source file at
//! a time into jobs, coalesced reads of at most a request each, published
//! as each file is planned and claimed in FIFO order by `width + 1`
//! workers. A worker takes a lifecycle credit, reads its job into the
//! credit's pinned blocks and queues the job's planned transfers on one
//! pump per device, which copies them to the devices through PJRT
//! host-to-device transfer managers; a destination in host memory is
//! written in place by the worker instead. The pinned blocks are mapped
//! once, by `Loader.create`, before the first read. CUDA, ROCm, oneAPI,
//! Furiosa and CPU load this way (`backend.loadsDirect`).
//!
//! The file in reading order; each rule is stated on its declaration:
//! - `Loader`: sizing (`create`), `submit`, `awaitBatch`, `abort`,
//!   `destroy`, the workers (`workerMain`, `claimRequest`), the sticky
//!   first error (`recordError`) and the debug lines.
//! - `Batch`, `Destination`, `Part`: what a submission owns
//!   and how it completes.
//! - `Plan`: one file's jobs (`Plan.Job.Kind`), their transfers, and the
//!   extents and items of the jobs that land their reads.
//! - `Planner`: how each file reads and the prediction that places the
//!   arenas (`Reads`), the part order (`sortedPartOrder`: by file, then
//!   delivery class, then offset), and the cut of one file into jobs
//!   (`JobCut`): coalescing (`cutRuns`), staging (`placeDma`), gathers
//!   (`appendGatherJobs`) and zero fill (`appendFillJob`).
//! - `Scheduler`: the FIFO of published plans.
//! - `ReadRequest`, then the free functions after it: a claimed job's reads
//!   (`readSlot`) and landings (`landJob`, `walkItem`, `copyItem`).
//! - `Dma`: the per-device pumps (`DevicePump`), their byte budget, the
//!   all-or-nothing `enqueue`, completion (`finishPiece`) and retirement.
//! - `DestinationState`: the output buffers.
//! - `Credits`, `Metrics` and the time helpers.
//!
//! Locks. Where several pumps are held, they are taken in device order. A
//! pump's mutex may be held while a released request gives its credit back
//! (`Credits`), never the reverse, and no other lock is taken under the
//! scheduler's mutex. A DMA callback, on a plugin thread, holds one pump at
//! a time. Fired PJRT events are destroyed under a pump's mutex, by the next
//! pump or a batch's retirement (`DevicePump.destroyRetired`), never inside
//! their callback.

const std = @import("std");

const pjrt = @import("pjrt");
const stdx = @import("stdx");
const VFS = @import("vfs");
const zio = @import("zio");

const buffer_mod = @import("../buffer.zig");
const Buffer = buffer_mod.Buffer;
const SharedHostAllocation = buffer_mod.SharedHostAllocation;
const pjrtx = @import("../pjrtx.zig");
const Platform = @import("../platform.zig").Platform;
const safetensors = @import("../safetensors.zig");
const Shape = @import("../shape.zig").Shape;
const Sharding = @import("../Sharding.zig");
const backend = @import("backend.zig");
const BackendOptions = backend.Options;
const LazyOnce = backend.LazyOnce;
const LoadPart = backend.LoadPart;
const LoadSpec = backend.LoadSpec;
const SourceSlot = backend.SourceSlot;
const SourceSlots = backend.SourceSlots;
const ShardGrid = @import("ShardGrid.zig");
const dma_calibration = @import("dma_calibration.zig");
const Memory = @import("TensorStore.zig").Memory;
const host_memory = @import("host_memory.zig");
const load_log = @import("log.zig").load;
const testing = @import("../testing.zig");

/// Creating a tensor's device state: host memory or PJRT, since the front
/// end checked its placement and memory kind. `LazyOnce` replays it to every
/// later reader of the tensor.
const StateInitError = std.mem.Allocator.Error || pjrt.ApiError;

/// Bounds per-device event overhead for tiny tensors. Raising it to 512
/// changed nothing on two GB300 loading DeepSeek-V4.1-Flash: the serial
/// completion path, not the cap, bounds tiny pieces. 64 pieces smaller than
/// block_size / 8 cannot fill an eight-block byte budget.
const max_dma_pieces_per_device: usize = 64;

/// The direct DMA backend. Submissions and awaits come from one task at a
/// time; the workers and the pumps run concurrently with them.
pub const Loader = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    platform: *const Platform,
    /// The pinned arenas, grown once at creation and cut into `blocks`.
    workspace: host_memory.Workspace,
    /// The workspace's blocks (`carve`): the zero block first, then the
    /// credits' slots (`Credits`). The zero block is the source of every DMA
    /// fill transfer, in no credit's slot, never written again.
    blocks: []const host_memory.Block,
    scheduler: Scheduler,
    metrics: Metrics = .{},
    /// One permit per source read in flight (`readSlot`), `read_width` of
    /// them. The width never changes: a source that answers 429 (or 503 on
    /// the object stores) is held one layer down, where the VFS holds every
    /// request of that backend (`vfs/request.zig`), so the traffic falls
    /// while the memory bounds stay.
    read_permits: std.Io.Semaphore,
    read_width: usize,
    /// Lifecycle credits (`Credits`), beyond the workers' through the DMA
    /// reserve. One credit beyond the width fed the DMA engines one request
    /// at a time: on one GB300 loading DeepSeek-V4-Flash (pieces of 4 MiB
    /// and 256 KiB) at width 16, a worker waited 9.2 ms per request for a
    /// credit and read for 3.0 ms, and the load ran at 24.3 GiB/s at a DMA
    /// depth of 8 against 43.8 GiB/s at depth 64 with 16 more credits.
    credits: Credits,
    /// The sticky first error (`recordError`).
    first_error: stdx.FirstError(anyerror) = .{},
    /// One per device (`Dma.DevicePump`). Where several are locked at once
    /// (`Dma.enqueue`, `Dma.retireBatch`) they are taken in device
    /// order; a pump, a completion and `Dma.abortReady` hold one at a time.
    pumps: []Dma.DevicePump,
    /// Per-device in-flight budget: `dma_calibration.depth` blocks, in bytes.
    dma_budget_bytes: usize,
    worker_group: std.Io.Group = .init,
    /// One per source path. Its file opens at first use (during planning
    /// when a VFS decides direct IO for a local file, otherwise at the first
    /// read) and stays open until `destroy`. Keyed by the slot's own copy of
    /// the path: the registry that named it may go once the batch retired.
    source_slots: SourceSlots = .{},
    /// Device bytes of the outputs of the sealed batches, per
    /// `platform.devices` index, cumulative, as `DestinationState.init`
    /// allocates them; counted by the submitting task.
    sealed_bytes: backend.DeviceBytes = @splat(0),
    /// Device bytes allocated for outputs so far, per `platform.devices`
    /// index, cumulative. Freeing an output does not decrease them.
    allocated_bytes: [Platform.MAX_NUM_DEVICES]std.atomic.Value(u64) = @splat(.init(0)),
    /// What the debug lines time from (`logBatch`, `logSummary`).
    created_at: std.Io.Timestamp,
    /// Submissions so far; the next batch's sequence number.
    batch_count: usize = 0,
    /// The block size, the request size and the gather limit, for the whole
    /// load.
    plan_config: Planner.Config,
    /// How each file is read: exact, or aligned for direct I/O.
    reads: Planner.Reads,

    /// Sizes the backend once. Calibration picks the DMA block
    /// (dma_calibration.zig) and maps the ring it measures in; each device's
    /// DMA budget is `dma_calibration.depth` blocks. A source request is the
    /// checkpoint's minimum read (`VFS.readHints`) rounded up to whole
    /// blocks, one block at least (`backend.requestSize`). The source width
    /// is `read_parallelism`, clipped to what the mapped ceiling fits. The
    /// workspace then maps, once and before the first read, what the ring
    /// leaves of `width + 1` requests, the DMA reserve and the zero block,
    /// and cuts them into blocks (`Workspace.carve`): nothing maps during a
    /// load. `width + 1` workers share `width` read permits, so a full width
    /// of reads is in flight while one worker queues what it read. The
    /// lifecycle credits are the whole pinned set in requests, so transfers
    /// that still hold blocks keep the DMA stage fed, and every credit owns
    /// a fixed slot of blocks mapped before the first read.
    pub fn create(
        allocator: std.mem.Allocator,
        io: std.Io,
        platform: *const Platform,
        opts: BackendOptions,
    ) !*Loader {
        // A destination's shards and a transfer's writers (a u64 mask) are
        // per device; Platform refuses devices past its maximum.
        comptime std.debug.assert(Platform.MAX_NUM_DEVICES <= ShardGrid.max_boxes);
        const self = try allocator.create(Loader);
        errdefer allocator.destroy(self);

        var reads: Planner.Reads = .init(io, opts.direct_io);
        errdefer reads.deinit(allocator);
        // The arenas are placed for how the checkpoint reads before
        // calibration maps the first: registered pages never move.
        const probe_started: std.Io.Timestamp = .now(io, .awake);
        const predicted = switch (platform.io_impl) {
            .threaded => try reads.predict(allocator, opts.checkpoint),
            // zio hands a file operation its event loop does not run (a
            // real path; any, where it falls back to epoll) to a pool
            // worker, and the compiles hold theirs for their whole run
            // (`Compiler.compile`): the prediction takes a worker of its own
            // rather than queue behind them, so the set-up overlaps them.
            .zio => try zio.blockInPlaceReserved(Planner.Reads.predict, .{ &reads, allocator, opts.checkpoint }),
        };
        if (opts.checkpoint != null) {
            const probe_ns: u64 = @intCast(@max(probe_started.untilNow(io, .awake).nanoseconds, 0));
            load_log.debug("checkpoint reads predicted: files={d}, direct={Bi:.2} of {Bi:.2}, direct_reads={}, probe_ms={d:.3}", .{
                predicted.files,
                predicted.direct_bytes,
                predicted.bytes,
                predicted.direct(),
                @as(f64, @floatFromInt(probe_ns)) / std.time.ns_per_ms,
            });
        }
        var workspace: host_memory.Workspace = try .init(allocator, io, platform, if (predicted.direct()) .every_node else .device_nodes);
        errdefer workspace.deinit();
        // At debug when canceled (`zml.io.Loader.deinit` cancels a set-up
        // no `load` waited for) or out of memory (the workspace logs what
        // it fails to map or pin).
        const block_size = dma_calibration.calibrate(&workspace, platform, .{ .block_sizes = opts.dmaBlockSizes() }) catch |err| {
            load_log.failure(err, "calibrate DMA: target={t}", .{platform.target});
            return err;
        };
        const request_size = backend.requestSize(.{ .read_chunk_size = opts.read_hints.read_chunk_size, .block_size = block_size, .alignment = reads.alignment }) orelse
            @panic("loader: no request fits a candidate DMA block, which backendOptions refuses");
        const blocks_per_request = request_size / block_size;
        // The DMA stage of every device, kept mapped beside the source
        // working set; at least one maximal source request, so a single
        // request always fits beside it.
        const dma_reserve = @max(
            dma_calibration.depth * platform.devices.len,
            Planner.blockCount(backend.max_read_request_size, block_size),
        );
        // One more block for the zero fill, which no credit owns.
        const zero_blocks = 1;
        const available = workspace.capacity(block_size);
        // `width + 1` requests are carved, so the width is one less than the
        // requests that fit.
        const width = @min(
            opts.read_parallelism,
            (available -| dma_reserve -| zero_blocks) / blocks_per_request -| 1,
        );
        if (width == 0) {
            load_log.err("host memory ceiling {Bi:.2} fits no source request beside the DMA reserve: available_blocks={d}, reserve_blocks={d}, blocks_per_request={d}: OutOfMemory", .{ host_memory.Workspace.mapped_bytes_ceiling, available, dma_reserve, blocks_per_request });
            return error.OutOfMemory;
        }
        if (width < opts.read_parallelism) {
            load_log.debug("DMA source working set clipped by the mapped ceiling: width={d} of {d}", .{
                width,
                opts.read_parallelism,
            });
        }
        // Two arenas, the reserve first: ROCm maps each allocation on its
        // least-filled host node, so the reserve and the source working set
        // can land on different nodes, where one arena would put every byte
        // on one.
        const pregrowth_started: std.Io.Timestamp = .now(io, .awake);
        const retained_before = workspace.mappedBytes();
        // The workspace logs what it fails to map.
        const blocks = try workspace.carve(.{
            .block_size = block_size,
            .first_blocks = dma_reserve,
            .total_blocks = (width + 1) * blocks_per_request + dma_reserve + zero_blocks,
        });
        const pregrowth_ns: u64 = @intCast(@max(pregrowth_started.untilNow(io, .awake).nanoseconds, 0));
        load_log.debug("host workspace pregrown: retained={Bi:.2}, pregrown={Bi:.2}, pregrowth_ms={d:.3}", .{
            workspace.mappedBytes(),
            workspace.mappedBytes() - retained_before,
            @as(f64, @floatFromInt(pregrowth_ns)) / std.time.ns_per_ms,
        });
        std.debug.assert(blocks.len != 0);
        @memset(blocks[0], 0);
        var credits: Credits = try .init(allocator, blocks[1..], blocks_per_request);
        errdefer credits.deinit(allocator);
        const workers = width + 1;
        std.debug.assert(credits.count() >= workers);
        const pumps = try allocator.alloc(Dma.DevicePump, platform.devices.len);
        errdefer allocator.free(pumps);
        @memset(pumps, .{});

        self.* = .{
            .allocator = allocator,
            .io = io,
            .platform = platform,
            .workspace = workspace,
            .blocks = blocks,
            .scheduler = .init(allocator),
            .read_permits = .{ .permits = width },
            .read_width = width,
            .credits = credits,
            .pumps = pumps,
            .dma_budget_bytes = dma_calibration.depth * block_size,
            .created_at = .now(io, .awake),
            .plan_config = .{
                .block_size = block_size,
                .request_size = request_size,
                .gather_limit = backend.requestSize(.{ .read_chunk_size = opts.read_hints.read_chunk_size, .block_size = std.mem.min(usize, opts.dmaBlockSizes()), .alignment = reads.alignment }) orelse
                    @panic("loader: no request fits a candidate DMA block, which backendOptions refuses"),
            },
            .reads = reads,
        };
        std.debug.assert(self.dma_budget_bytes > 0);
        errdefer self.scheduler.deinit();

        errdefer self.stopWorkers();
        for (0..workers) |_| self.worker_group.concurrent(io, workerMain, .{self}) catch |err| {
            load_log.err("start {d} source workers: {s}", .{ workers, @errorName(err) });
            return err;
        };
        load_log.debug("live loader ready: target={s}, request_size={Bi:.2}, direct_io={t}, source_alignment={d}, dma_block_size={Bi:.2}, dma_budget_per_device={Bi:.2}, source_width={d}, lifecycle_credits={d}, workers={d}, retained={Bi:.2}", .{
            @tagName(platform.target),
            request_size,
            opts.direct_io,
            reads.alignment,
            block_size,
            self.dma_budget_bytes,
            width,
            self.credits.count(),
            workers,
            self.workspace.mappedBytes(),
        });
        return self;
    }

    /// Plans `specs` one source file at a time, publishes each file's plan
    /// as soon as it exists behind every earlier submission, then seals the
    /// batch: work on the first file starts while the rest is planned. The
    /// batch owns its destinations and parts until `awaitBatch` retires it.
    /// The specs keep the `LoadSpec` contract and `stridedRead`'s limit,
    /// which the front end checked. A planning failure fails the loader (a
    /// partial submission can never complete): the batch is awaited here
    /// and the caller sees only the first error. A failed loader refuses
    /// every submit with its first error. The batch's host-resident
    /// destinations are then created ahead of their reads
    /// (`startAllocations`).
    pub fn submit(self: *Loader, specs: []const LoadSpec, progress: std.Progress.Node) !*Batch {
        try self.checkOpen();
        const batch = batch: {
            const batch = try Batch.create(self.allocator, self.io, self.batch_count);
            errdefer batch.destroy();
            try self.createDestinations(batch, specs, progress);
            break :batch batch;
        };
        Planner.publishFiles(&self.scheduler, self.io, batch, batch.parts, self.plan_config, self.reads) catch |err| {
            // Fail the loader, seal and await what was published of this
            // batch, and return the loader's first error.
            self.recordError(err, "plan batch {d}, published_plans={d}", .{ batch.sequence, batch.plans.items.len });
            batch.sealed_at = .now(self.io, .awake);
            self.batch_count += 1;
            batch.releaseUnits(1);
            try self.awaitBatch(batch);
            @panic("loader: awaitBatch returned no error after a planning failure was recorded");
        };
        // Stamped before the sentinel goes, so before the batch can complete.
        batch.sealed_at = .now(self.io, .awake);
        self.batch_count += 1;
        self.countSealed(batch);
        self.startAllocations(batch);
        // Every plan is visible: drop the publish sentinel. A batch without
        // jobs completes right here.
        batch.releaseUnits(1);
        return batch;
    }

    /// The source bytes every job of `part` reads whole, against one read
    /// (`Planner.stridedRead`).
    pub fn stridedRead(self: *const Loader, part: LoadPart) backend.Backend.StridedRead {
        return Planner.stridedRead(self.plan_config, self.reads, part);
    }

    /// Creates the batch's host-resident destinations ahead of their reads,
    /// in claim order, on a task of its own. A first-time pinned allocation
    /// runs at about 14-15 GiB/s on four B70 (oneAPI), serialized whatever
    /// the number of callers (one to sixteen threads measured alike; the
    /// time is the xe driver's VM_BIND), so on the workers' read path it
    /// stalled them for 10-12 ms per tensor; ahead of them it overlaps the
    /// reads. A worker that still finds its destination missing creates it
    /// itself (`LazyOnce`). The task holds one completion unit, so the batch
    /// outlives it; without a task the workers create everything.
    fn startAllocations(self: *Loader, batch: *Batch) void {
        var host_destinations: usize = 0;
        for (batch.destinations) |*destination| host_destinations += @intFromBool(destination.memory.isHost());
        if (host_destinations == 0) return;
        _ = batch.remaining.fetchAdd(1, .acq_rel);
        self.worker_group.concurrent(self.io, allocateMain, .{ self, batch, host_destinations }) catch |err| {
            load_log.debug("batch {d}: no allocation task, workers create its {d} host destinations: {s}", .{ batch.sequence, host_destinations, @errorName(err) });
            batch.releaseUnits(1);
        };
    }

    /// Walks the host jobs in claim order (the plans in publish order, each
    /// plan's jobs in order) and their transfers as `run` does, skipping a
    /// destination already created. `ensured` also counts one a worker was
    /// still creating, which the task waited for.
    fn allocateMain(self: *Loader, batch: *Batch, host_destinations: usize) void {
        var ensured: usize = 0;
        var previous: ?*Destination = null;
        walk: for (batch.plans.items) |plan| for (plan.jobs) |job| {
            switch (job.kind) {
                .host_direct, .host_bounce, .host_fill => {},
                .dma_read, .dma_land, .dma_fill => continue,
            }
            for (plan.transfersOf(job)) |transfer| {
                const destination = transfer.destination;
                if (destination == previous or destination.state.readyValue() != null) continue;
                previous = destination;
                if (self.first_error.get() != null) break :walk;
                const started = awakeNs(self.io);
                _ = destination.ensureState(self) catch |err| {
                    self.recordError(err, "initialize tensor {s} from {s} ahead of its reads, shape={f}", .{ destination.name(), destination.parts[0].source.file_uri, destination.shape });
                    break :walk;
                };
                _ = self.metrics.ahead_init_ns.fetchAdd(awakeNs(self.io) -| started, .monotonic);
                ensured += 1;
            }
        };
        load_log.debug("batch allocations: batch={d}, host_destinations={d}, ensured={d}, done=+{d:.3}s", .{ batch.sequence, host_destinations, ensured, secondsBetween(self.created_at, .now(self.io, .awake)) });
        batch.releaseUnits(1);
    }

    /// Waits for the batch's last completion unit, retires it and returns
    /// the loader's sticky error if the loader failed. Destroying the batch
    /// destroys its transfer managers, and PJRT's manager destructor errors
    /// every buffer whose last transfer never went out, so a buffer the
    /// failure left open reports that error, never success. A transfer
    /// that fails asynchronously errors its buffer's definition event too
    /// (the done event carries no error). A program reading such a buffer
    /// fails its execution; a bulk buffer shows the error at its first use.
    /// Either way an output of a failed submission holds buffers whose
    /// contents are unspecified, or was never written. A batch that
    /// completed without an error submitted every byte of every target (the
    /// pump flagged the submission that completed its bytes); one that did
    /// not would leave a buffer PJRT then errors, a bookkeeping bug this
    /// panics on. A host-resident destination has no target: its workers
    /// write it in place, which only the debug check of its progress covers.
    pub fn awaitBatch(self: *Loader, batch: *Batch) !void {
        batch.done.waitUncancelable(self.io);
        const done_at: std.Io.Timestamp = .now(self.io, .awake);
        // Every request of this batch has completed: no worker or callback
        // touches its managers or contexts any more.
        const load_error = self.first_error.get();
        if (load_error == null) for (batch.destinations) |*destination| {
            const submitted = submitted: {
                const state = destination.state.readyValue() orelse break :submitted false;
                for (state.targets) |target| {
                    if (!target.fullySubmitted()) break :submitted false;
                }
                break :submitted true;
            };
            if (!submitted) std.debug.panic("loader: batch {d} completed without submitting every byte of tensor {s} {f}", .{ batch.sequence, destination.name(), destination.shape });
        };
        // Each destination completed its progress item.
        if (load_error == null) for (batch.destinations) |*destination| std.debug.assert(destination.unread_bytes.load(.acquire) == 0);
        // Every DMA submission the plans counted (`JobCut.finish`) went out.
        if (load_error == null) for (batch.plans.items) |plan| {
            std.debug.assert(plan.events_used.load(.acquire) == plan.events.len);
        };
        Dma.retireBatch(self, batch);
        self.logBatch(batch, done_at, load_error == null);
        self.destroyBatch(batch);
        if (load_error) |err| return err;
    }

    /// Fails the loader unless it already failed (`recordError`): unclaimed
    /// jobs retire, queued pieces drain, and requests in flight finish
    /// their read.
    pub fn abort(self: *Loader) void {
        self.recordError(error.Canceled, "loader aborted", .{});
    }

    /// The caller awaited every batch before this; nothing is queued or in
    /// flight, so stopping the workers is a plain shutdown.
    pub fn destroy(self: *Loader) void {
        self.stopWorkers();
        self.logSummary();
        self.source_slots.deinit(self.allocator, self.io);
        self.reads.deinit(self.allocator);
        std.debug.assert(self.credits.inUse(self.io) == 0);
        for (self.pumps) |*device_pump| {
            std.debug.assert(device_pump.active_pieces == 0);
            std.debug.assert(device_pump.queue.len == 0);
            std.debug.assert(device_pump.retired == null);
            device_pump.queue.deinit(self.allocator);
        }
        self.allocator.free(self.pumps);
        self.scheduler.deinit();
        self.credits.deinit(self.allocator);
        self.workspace.deinit();
        self.allocator.destroy(self);
    }

    /// Output bytes of the sealed batches not allocated yet, per
    /// `platform.devices` index. Workers allocate as they read, possibly
    /// before the batch is sealed, so the difference saturates.
    pub fn unallocatedBytes(self: *const Loader) backend.DeviceBytes {
        var unallocated = self.sealed_bytes;
        for (&unallocated, &self.allocated_bytes) |*bytes, *allocated| bytes.* -|= allocated.load(.acquire);
        return unallocated;
    }

    /// Counts the device bytes of the sealed `batch`: a box of each
    /// destination outside host memory on each of its devices, as
    /// `DestinationState.init` allocates them.
    fn countSealed(self: *Loader, batch: *const Batch) void {
        for (batch.destinations) |*destination| {
            if (destination.memory.isHost()) continue;
            for (destination.grid.devices) |device| self.sealed_bytes[device.id] += destination.grid.box_bytes;
        }
    }

    fn checkOpen(self: *Loader) !void {
        if (self.first_error.get()) |err| return err;
    }

    /// Creates the batch's destinations, one per spec, and their parts in
    /// its arena, their sources and dimensions staying the specs' until the
    /// batch is awaited (`backend.LoadSpec`). A destination's device state
    /// is created lazily by the first worker that reads or fills for it,
    /// or by the allocation task.
    fn createDestinations(
        self: *Loader,
        batch: *Batch,
        specs: []const LoadSpec,
        progress: std.Progress.Node,
    ) !void {
        const arena = batch.arena.allocator();
        var part_count: usize = 0;
        for (specs) |spec| part_count += spec.parts.len;
        const destinations = try arena.alloc(Destination, specs.len);
        const parts = try arena.alloc(Part, part_count);
        var next_part: usize = 0;
        for (specs, destinations) |spec, *destination| {
            const grid: ShardGrid = .init(self.platform, spec.shape);
            const destination_parts = parts[next_part..][0..spec.parts.len];
            next_part += spec.parts.len;
            var covered_bytes: u64 = 0;
            var gathered = false;
            for (spec.parts, destination_parts) |part, *slot| {
                slot.* = .{
                    .source = part.source,
                    .source_slot = try self.source_slots.getOrCreate(self.allocator, self.io, part.source.file_uri),
                    .destination = destination,
                    .lattice = part.lattice,
                };
                covered_bytes += part.lattice.width;
                gathered = gathered or part.lattice.dims.len != 0;
                const strided = self.stridedRead(part);
                std.debug.assert(strided.read <= strided.limit); // backend.Backend.stridedRead
            }
            std.debug.assert(!gathered or !spec.memory.isHost()); // backend.LoadSpec.memory
            destination.* = .{
                .shape = spec.shape,
                .grid = grid,
                .memory = spec.memory,
                .output = spec.output,
                .parts = destination_parts,
                .gathered = gathered,
                // A gathered destination's jobs land every byte, zeros too.
                .unread_bytes = .init(if (gathered) grid.total else covered_bytes),
                .progress = progress,
            };
        }
        batch.destinations = destinations;
        batch.parts = parts;
    }

    /// Releases the destinations' device state, then the batch's arena.
    fn destroyBatch(self: *Loader, batch: *Batch) void {
        for (batch.destinations) |*destination| destination.deinit(self.allocator, self.platform.pjrt_api);
        batch.destroy();
    }

    fn workerMain(self: *Loader) void {
        var scratch = ReadRequest.Scratch.init(self.allocator, self.credits.blocks_per_slot, self.plan_config.block_size) catch |err| {
            self.recordError(err, "allocate source worker scratch: blocks={d}", .{self.credits.blocks_per_slot});
            return;
        };
        defer scratch.deinit();
        while (self.scheduler.waitForWork(self.io)) {
            const request = self.claimRequest() orelse continue;
            // The scheduling sentinel keeps the batch, and with it the
            // request's plan, alive through `run` and error reporting.
            defer request.release();
            request.run(&scratch) catch |err| {
                self.recordError(err, "source request: file={s}, job={t}", .{ request.plan.source_slot.uri, request.plan.jobs[request.index].kind });
            };
        }
    }

    /// Takes a credit, then the next job (`Credits`): a claimed job never
    /// waits for its slot. Null, with the credit given back, when nothing
    /// was left to claim.
    fn claimRequest(self: *Loader) ?*ReadRequest {
        const credit_wait_started = awakeNs(self.io);
        const slot = self.credits.acquire(self.io);
        const credit_wait_ns = awakeNs(self.io) -| credit_wait_started;
        const claim = self.scheduler.claim(self.io) orelse {
            self.credits.release(self.io, slot);
            return null;
        };
        _ = self.metrics.credit_wait_ns.fetchAdd(credit_wait_ns, .monotonic);
        return ReadRequest.init(self, claim, slot);
    }

    /// Stops the workers: every batch was awaited, so nothing is queued and
    /// no request holds a credit or permit, and `Scheduler.fail` only wakes
    /// the workers waiting for work. A worker may still hold the credit it
    /// took for a claim that finds nothing (`claimRequest`); it gives it
    /// back before it sees `stopping`, so every credit is free once this
    /// returns. Awaiting a group that never spawned returns at once, so
    /// this also cleans up a failed `create`.
    fn stopWorkers(self: *Loader) void {
        std.debug.assert(self.scheduler.queue.len == 0);
        self.scheduler.fail(self.io);
        self.worker_group.await(self.io) catch {};
    }

    /// Keeps `err` as the sticky error unless one is kept already and logs
    /// it, then fails the load without waiting: unclaimed jobs retire
    /// (`Scheduler.fail`) and queued pieces are released
    /// (`Dma.abortReady`). Any thread may call it, a DMA callback included;
    /// requests in flight stop at their next read (`readSlot`) or enqueue
    /// and release their units.
    /// Failing other batches than the caller's is safe from any thread:
    /// `Scheduler.fail` and `Dma.abortReady` reach only live batches (their
    /// docs), and `destroy` waits for the worker group before it frees what
    /// the workers use.
    fn recordError(self: *Loader, err: anyerror, comptime fmt: []const u8, args: anytype) void {
        if (self.first_error.set(err)) {
            load_log.failure(err, fmt, args);
            self.scheduler.fail(self.io);
            Dma.abortReady(self);
        }
    }

    /// Counts the plans' jobs, transfers and events only when the lines
    /// would be logged.
    fn logBatch(self: *Loader, batch: *const Batch, done_at: std.Io.Timestamp, successful: bool) void {
        if (!std.log.logEnabled(.debug, .@"zml/io/load")) return;
        const sealed_at = batch.sealed_at orelse self.created_at;
        const published_at = batch.published_at orelse sealed_at;
        var logical_bytes: usize = 0;
        for (batch.destinations) |*destination| logical_bytes += destination.shape.byteSize();
        load_log.debug("batch completed: batch={d}, successful={}, logical_bytes={Bi:.2}, published=+{d:.3}s, sealed=+{d:.3}s, done=+{d:.3}s, elapsed={d:.3}s, source_width={d}, request_size={Bi:.2}", .{
            batch.sequence,
            successful,
            logical_bytes,
            secondsBetween(self.created_at, published_at),
            secondsBetween(self.created_at, sealed_at),
            secondsBetween(self.created_at, done_at),
            secondsBetween(published_at, done_at),
            self.read_width,
            self.plan_config.request_size,
        });

        var planning_ns: u64 = 0;
        var source_bytes: u64 = 0;
        var jobs: usize = 0;
        var transfers: usize = 0;
        var dma_submissions: usize = 0;
        var kinds: std.EnumArray(std.meta.Tag(Plan.Job.Kind), usize) = .initFill(0);
        var gather_jobs: usize = 0;
        for (batch.plans.items) |plan| {
            planning_ns += plan.planning_ns;
            source_bytes += plan.source_bytes;
            jobs += plan.jobs.len;
            transfers += plan.transfers.len;
            dma_submissions += plan.events.len;
            for (plan.jobs) |job| {
                kinds.getPtr(job.kind).* += 1;
                // A gathered destination's landing jobs land it alone.
                if (job.kind == .dma_land and plan.transfersOf(job)[0].destination.gathered) gather_jobs += 1;
            }
        }
        const fill_jobs = kinds.get(.dma_fill) + kinds.get(.host_fill);
        const host_jobs = kinds.get(.host_direct) + kinds.get(.host_bounce) + kinds.get(.host_fill);
        const source_jobs = jobs - fill_jobs;
        const average_read_size = if (source_jobs == 0) 0 else source_bytes / source_jobs;
        const coalescing_ratio = if (source_jobs == 0)
            0
        else
            @as(f64, @floatFromInt(batch.parts.len)) /
                @as(f64, @floatFromInt(source_jobs));
        load_log.debug("batch planning: batch={d}, plans={d}, planning_elapsed={d:.3}s, planned_source_bytes={Bi:.2}, planned_source_jobs={d}, fill_jobs={d}, host_jobs={d}, source_items={d}, planned_transfers={d}, planned_dma_submissions={d}, staged_jobs={d}, gather_jobs={d}, coalescing_ratio={d:.2}, average_read_size={Bi:.2}", .{
            batch.sequence,
            batch.plans.items.len,
            @as(f64, @floatFromInt(planning_ns)) / std.time.ns_per_s,
            source_bytes,
            source_jobs,
            fill_jobs,
            host_jobs,
            batch.parts.len,
            transfers,
            dma_submissions,
            kinds.get(.dma_land) - gather_jobs,
            gather_jobs,
            coalescing_ratio,
            average_read_size,
        });
    }

    fn logSummary(self: *Loader) void {
        const reads = self.metrics.read_operations.load(.acquire);
        load_log.debug("loader summary: batches={d}, successful={}, read_bytes={Bi:.2}, elapsed={d:.3}s, reads={d}, source_width={d}, request_size={Bi:.2}, credits_high_water={d} of {d}, pinned_mapped={Bi:.2}", .{
            self.batch_count,
            self.first_error.get() == null,
            self.metrics.read_bytes.load(.acquire),
            secondsBetween(self.created_at, .now(self.io, .awake)),
            reads,
            self.read_width,
            self.plan_config.request_size,
            self.credits.high_water,
            self.credits.count(),
            self.workspace.mappedBytes(),
        });
        load_log.debug("loader waits: credit_wait_ms_per_read={d:.3}, read_ms_per_read={d:.3}, dma_stage_ms_per_read={d:.3}, tensor_init_ms_per_read={d:.3}, ahead_init_ms={d:.3}", .{
            millisecondsPer(self.metrics.credit_wait_ns.load(.acquire), reads),
            millisecondsPer(self.metrics.read_ns.load(.acquire), reads),
            millisecondsPer(self.metrics.dma_stage_ns.load(.acquire), reads),
            millisecondsPer(self.metrics.tensor_init_ns.load(.acquire), reads),
            millisecondsPer(self.metrics.ahead_init_ns.load(.acquire), 1),
        });
        const submissions = self.metrics.dma_submissions.load(.acquire);
        load_log.debug("loader DMA: dma_submissions={d}, dma_submit_us_per_piece={d:.2}, dma_piece_latency_ms={d:.3}, pump_stops_empty={d}, pump_stops_full={d}", .{
            submissions,
            millisecondsPer(self.metrics.dma_submit_ns.load(.acquire), submissions) * 1000,
            millisecondsPer(self.metrics.dma_piece_ns.load(.acquire), submissions),
            self.metrics.pump_stops_empty.load(.acquire),
            self.metrics.pump_stops_full.load(.acquire),
        });
    }
};

/// One submission: its plans (one per source file, published as each file
/// is planned), the destinations it writes and their parts, and every
/// request and event context created while loading it, all in the batch's
/// arena until it retires. `remaining` counts completion units: one per
/// published job plus a publish sentinel held until the submission is
/// sealed, and one for the allocation task while it runs
/// (`Loader.startAllocations`), taken before the sentinel is dropped. A
/// job's unit is released exactly once, by whichever of these happens: its
/// request's last reference drops (final DMA callback, a host job's end, or
/// abandonment), or `Scheduler.fail` retires it unclaimed. The batch is
/// done when `remaining` reaches zero; the awaiting task then retires it,
/// so releasing a unit is the last permitted access to the batch.
pub const Batch = struct {
    /// Holds the plans with their contexts, the destinations and the parts
    /// until `destroy`; only the submitting task allocates in it.
    arena: std.heap.ArenaAllocator,
    io: std.Io,
    /// Published plans in file order: appended by the submitting task under
    /// the scheduler mutex.
    plans: std.ArrayList(*Plan) = .empty,
    /// Their device state is the loader's, released before `destroy`.
    destinations: []Destination = &.{},
    /// The destinations' parts, each destination's consecutive and in its
    /// destination order: what the planner sorts by file offset.
    parts: []Part = &.{},
    remaining: std.atomic.Value(usize),
    done: std.Io.Event = .unset,
    /// Submission number within the loader, for log correlation.
    sequence: usize,
    /// The first publish; null for a submission without plans.
    published_at: ?std.Io.Timestamp = null,
    /// Once every plan is published, before the publish sentinel goes.
    sealed_at: ?std.Io.Timestamp = null,

    /// An open batch holding its publish sentinel and nothing else. The
    /// sentinel keeps the batch from completing before its last plan is
    /// visible.
    fn create(allocator: std.mem.Allocator, io: std.Io, sequence: usize) !*Batch {
        const self = try allocator.create(Batch);
        errdefer allocator.destroy(self);
        self.* = .{
            .arena = .init(allocator),
            .io = io,
            .remaining = .init(1),
            .sequence = sequence,
        };
        return self;
    }

    /// Releases `count` completion units. MEMORY-ORDER RULE: this must be the
    /// caller's final access to the batch and to anything it owns (requests,
    /// events, destinations, parts, plans; a request's slot of blocks is the
    /// loader's and went back with its credit just before). The last unit
    /// sets `done`, and the awaiting task frees all of it as soon as it
    /// observes the event.
    fn releaseUnits(self: *Batch, count: usize) void {
        if (count == 0) return;
        const previous = self.remaining.fetchSub(count, .acq_rel);
        std.debug.assert(previous >= count);
        if (previous == count) self.done.set(self.io);
    }

    /// Frees the arena: the plans with their contexts, which
    /// `Dma.retireBatch` must already have retired, the destinations and
    /// the parts.
    fn destroy(self: *Batch) void {
        const allocator = self.arena.child_allocator;
        self.arena.deinit();
        allocator.destroy(self);
    }
};

/// One output buffer and what places it. Owned by the batch. Its parts may
/// come from several files, so several plans can write it: their pieces,
/// and the zero fill, all count toward the same targets (`Target.total` is
/// the placement's bytes, whichever plan submits them), and its device
/// state is created once, by the first worker that reads or fills for it
/// or, for a host-resident one, normally by the allocation task ahead of
/// them.
const Destination = struct {
    /// The caller's shape, which the output buffer keeps.
    shape: Shape,
    /// Where `shape`, packed and placed (`Platform.placedShape`), lands on
    /// its devices: what PJRT allocates and the planner cuts.
    grid: ShardGrid,
    /// Where its bytes go (`TensorStore.Memory`).
    memory: Memory,
    output: *Buffer,
    /// What fills it, in ascending, disjoint destination order
    /// (`backend.LoadSpec`): a slice of the batch's parts. Bytes no part
    /// covers are written from the loader's zero block, by the fill job of
    /// the plan holding `parts[0]`.
    parts: []Part,
    /// Fed by strided parts: planned whole, by logical ranges, with the
    /// plan holding `parts[0]` (`Planner.JobCut.appendGatherJobs`), whose
    /// jobs also write its zero fill.
    gathered: bool,
    /// Bytes not read yet: the parts' widths, or for a gathered destination
    /// its whole placed size (its gather jobs land the zeros too). The read
    /// that brings it to zero completes the destination's item on
    /// `progress`.
    unread_bytes: std.atomic.Value(u64),
    progress: std.Progress.Node,
    state: LazyOnce(DestinationState) = .{},

    /// How its parts are planned, a class at a time in this order
    /// (`Planner.sortedPartOrder`): DMA jobs, host jobs, or gathered whole.
    const Delivery = enum { dma, host, gathered };

    fn delivery(self: *const Destination) Delivery {
        if (self.gathered) return .gathered;
        return if (self.memory.isHost()) .host else .dma;
    }

    fn ensureState(self: *Destination, direct: *Loader) StateInitError!*DestinationState {
        return self.state.ensure(direct.io, DestinationState.init, .{ direct, self });
    }

    fn deinit(self: *Destination, allocator: std.mem.Allocator, api: *const pjrt.Api) void {
        if (self.state.readyValue()) |state| state.deinit(allocator, api);
    }

    /// The first source's name, for logs.
    fn name(self: *const Destination) []const u8 {
        return self.parts[0].source.name;
    }

    /// Counts `bytes` as read (`unread_bytes`); the last read completes the
    /// destination's one progress item.
    fn recordRead(self: *Destination, bytes: u64) void {
        if (self.unread_bytes.fetchSub(bytes, .acq_rel) == bytes) self.progress.completeOne();
    }
};

/// One source range of a destination: what the planner sorts by file offset
/// and cuts into jobs. A plain tensor is one part covering its whole
/// destination.
const Part = struct {
    source: *const safetensors.Tensor,
    source_slot: *SourceSlot,
    destination: *Destination,
    /// The spec part's; its dimensions are borrowed until the await
    /// (`backend.LoadSpec`).
    lattice: backend.Lattice,

    /// The part's bytes in its file, which `backend.checkParts` bounds.
    fn fileRange(self: *const Part) struct { start: u64, end: u64 } {
        const start = self.source.offset + self.lattice.src_offset;
        return .{ .start = start, .end = start + self.lattice.width };
    }
};

/// One file's jobs in claim order with their transfer records and every
/// context the jobs can need, allocated by the planner: one request per
/// job and one event per planned DMA submission, handed out in
/// submission order; a host job needs only its request. Contexts hold the
/// plan's address, which the batch's arena keeps until it retires.
const Plan = struct {
    /// A claimable job: its slice of the plan's transfers and what its
    /// worker does for them. Its request slot is its index.
    const Job = struct {
        /// Where the job reads first: its read's start, a landing job's
        /// first extent's; zero for a job that reads nothing.
        /// `Planner.preparePlan` sorts the other jobs by it and appends
        /// the fill jobs after them.
        file_offset: u64,
        transfer_start: usize,
        transfer_len: usize,
        kind: Kind,

        /// How the job's bytes reach their destinations. A destination
        /// in a host memory space (`Memory.isHost`) is written
        /// by the worker that reads it: going through pinned blocks and
        /// a host-to-host PJRT transfer copied every byte twice and held
        /// the DMA pumps, which on four B70 made Llama-3.1-8B take 2.0 s
        /// into pinned_host against 0.67 s into device memory.
        const Kind = union(enum) {
            /// Read into pinned blocks in file order, where its transfers
            /// address it, then copied to the devices by DMA.
            dma_read: Read,
            /// Reads its extents, whose items land their bytes in its
            /// blocks: a read of its plan's file grouped by destination
            /// box (`Planner.JobCut.stage`), or a gathered destination's
            /// range (`Planner.JobCut.appendGatherJobs`).
            dma_land: Land,
            /// Reads nothing: every transfer goes from the loader's zero
            /// block (`Planner.JobCut.appendFillTransfers`).
            dma_fill,
            /// Read straight into host-resident destinations: the read's
            /// iovecs are the destination ranges, so the read is the only
            /// copy. Needs a read without alignment padding whose
            /// transfers address each of its bytes once, in order
            /// (`Planner.JobCut.coversReadInOrder`).
            host_direct: Read,
            /// Read into the request's slot of blocks, then copied into
            /// host-resident destinations by the worker: reads widened
            /// for direct I/O, whose buffers must be aligned, and
            /// overlapping parts.
            host_bounce: Read,
            /// Writes zeros in place, reading nothing.
            host_fill,
        };

        /// `len` bytes from the job's `file_offset`, of which the first
        /// `minimum_len` hold tensor data and must exist. The rest is
        /// alignment padding the end of the file may cut.
        const Read = struct {
            len: usize,
            minimum_len: usize,
        };

        /// A landing job: `len` bytes in its blocks, landed by the
        /// `extent_len` extents of the plan's `extents` from
        /// `extent_start`, in order. A gathered range no part covers
        /// has none.
        const Land = struct {
            len: usize,
            extent_start: usize,
            extent_len: usize,
            /// Its blocks start zeroed: bytes no part covers.
            zeroed: bool,
        };

        /// The blocks of its credit's slot the job reads into or lands
        /// in; none for a direct host job or a fill job.
        fn blockLen(self: Job, block_size: usize) usize {
            return switch (self.kind) {
                .dma_read, .host_bounce => |read| Planner.blockCount(read.len, block_size),
                .dma_land => |land| Planner.blockCount(land.len, block_size),
                .dma_fill, .host_direct, .host_fill => 0,
            };
        }
    };

    /// Runs `first` to `end` (exclusive) of a lattice, clipped to the
    /// logical range `[clip_start, clip_end)`.
    const Window = struct {
        first: u64,
        end: u64,
        clip_start: u64,
        clip_end: u64,
    };

    /// Bytes an extent of a landing job places in its blocks: the runs
    /// of `lattice` in `window`, its source offsets in the file and its
    /// destination offsets logical. A byte at logical offset `l`,
    /// which `grid.locate(l)` puts at offset `o` of box `b` of the
    /// destination's grid, lands at `landings[landing_start + b] +% o`
    /// of the job's blocks taken end to end (`walkItem`).
    const Item = struct {
        destination: *Destination,
        lattice: backend.Lattice,
        window: Window,
        landing_start: usize,
    };

    /// One read of a landing job: `len` bytes from `file_offset` of
    /// `source_slot`'s file, of which the first `minimum_len` exist,
    /// landed by the `item_len` items of the plan's `items` from
    /// `item_start`.
    const Extent = struct {
        source_slot: *SourceSlot,
        file_offset: u64,
        len: usize,
        minimum_len: usize,
        /// Read straight into the job's blocks: an exact read whose
        /// items' runs tile it, in order. Otherwise read into the
        /// worker's bounce buffer and copied from there.
        scatter: bool,
        item_start: usize,
        item_len: usize,
    };

    /// `len` bytes at `landing` of the job's blocks taken end to end,
    /// for every device of `writer_mask` at `destination_offset` of its
    /// shard. Every transfer stays inside one block, which the worker or
    /// `Dma.enqueue` finds from `landing` (`blockPiece`); a direct host
    /// job reads at the same landings without blocks. A fill one lands
    /// at 0: a DMA one reads the zero block, a host one writes zeros.
    const Transfer = struct {
        destination: *Destination,
        landing: usize,
        writer_mask: u64,
        destination_offset: usize,
        len: usize,
    };

    /// The submission this plan belongs to; null until set when published,
    /// under the scheduler mutex, with its completion units.
    batch: ?*Batch,
    /// The file every job of the plan reads.
    source_slot: *SourceSlot,
    jobs: []Job,
    transfers: []Transfer,
    /// The landing jobs' extents, their items and the items' landing
    /// tables (one entry per box of the item's destination).
    extents: []Extent,
    items: []Item,
    /// An entry is, for one box, where the box's bytes start landing in the
    /// job's blocks less the box offset they start at, modulo 2^64 (that
    /// offset may exceed the landing): adding a byte's box offset back
    /// (`+%`) gives where it lands.
    landings: []u64,
    requests: []ReadRequest,
    events: []Dma.EventContext,
    /// Event slots handed out so far, one `fetchAdd` per submission from
    /// any device's pump.
    events_used: std.atomic.Value(usize) = .init(0),
    /// The tensor bytes the jobs read.
    source_bytes: u64,
    /// How long the plan took to cut.
    planning_ns: u64 = 0,
    /// Next job to claim; owned by the scheduler mutex.
    cursor: usize = 0,

    fn transfersOf(self: *const Plan, job: Job) []const Transfer {
        return self.transfers[job.transfer_start..][0..job.transfer_len];
    }
};

/// Builds immutable per-file source jobs and transfer records. Their claim
/// order (file order) is decided here once.
/// For DeepSeek-V4-Flash (148.65 GiB, 69,187 tensors), tensor-local reads made
/// about 69,445 source calls despite a 16 MiB request limit. Coalescing reduced
/// that to 9,524. A rigid grid still produced 78,665 DMA pieces; tensor-safe
/// cuts kept the same read count with 69,572 pieces. Per-tensor device buffers
/// remain intentional: reducing submissions below roughly tensors x destinations would require
/// packed device allocations or device-side scattering, not another read cut.
const Planner = struct {
    /// What every plan of a loader is cut by.
    const Config = struct {
        block_size: usize,
        /// The longest read, a whole number of blocks
        /// (`backend.requestSize`).
        request_size: usize,
        /// The one-read limit of a strided part (`stridedRead`, which caps
        /// it at `request_size`): the request of the smallest block
        /// calibration may pick, so a refusal does not follow its pick.
        gather_limit: usize = std.math.maxInt(usize),
        /// Submissions a DMA job must save to be staged (`JobCut.stage`):
        /// one device's in-flight pieces.
        minimum_staging_gain: usize = max_dma_pieces_per_device,
    };

    /// How each file is read: aligned when it is local and the VFS that
    /// opens it reads it directly under `policy`, or as `predict` answered
    /// for it, decided once per file and kept in its slot. A remote file is
    /// read exact without being opened here. Without a VFS (`io` is none, or
    /// no alignment) every file takes `alignment`. A gather job reads files
    /// other than its plan's, so it asks here for each. `predict` tells,
    /// before any file is planned, how the checkpoint's files will read.
    /// Widening buffered reads is not free: a widened read served from the
    /// page cache costs the DMA sources their block alignment for nothing,
    /// and warm replicated Llama on four GB300 lost 3-6% when its first
    /// tensor no longer landed at block offset zero. So a file asks the VFS
    /// actually owning its handle (`VFS.fromIo`, in `init`), both to avoid
    /// that cost and to avoid indexing another VFS's handle table; an `io`
    /// that is no VFS never reads directly.
    const Reads = struct {
        io: std.Io,
        vfs: ?*VFS,
        policy: VFS.DirectIo,
        /// Every read of a file read directly starts and ends at a multiple
        /// of this; 0 reads every file exact.
        alignment: usize,
        /// The files `predict` answered for, by real path as the registry
        /// names them (`safetensors.Tensor.file_uri`), each with the policy
        /// that decides it as answered: under `auto`, `on` for a file that
        /// reads direct and `off` for one that reads buffered. Under `on`,
        /// which samples nothing, every file keeps `on`, and a filesystem
        /// refusing the flag is logged when the file is planned. Owned until
        /// `deinit`.
        predicted: std.StringHashMapUnmanaged(VFS.DirectIo) = .empty,

        fn init(io: std.Io, policy: VFS.DirectIo) Reads {
            const alignment = backend.readAlignment(io, policy);
            return .{ .io = io, .vfs = if (alignment != 0) VFS.fromIo(io) else null, .policy = policy, .alignment = alignment };
        }

        fn deinit(self: *Reads, allocator: std.mem.Allocator) void {
            var paths = self.predicted.keyIterator();
            while (paths.next()) |path| allocator.free(path.*);
            self.predicted.deinit(allocator);
        }

        /// The file's alignment, decided the first time it is asked: a
        /// local file is opened here, and decided as `predict` answered for
        /// it, else under `policy`. One that fails to open is read exact:
        /// its reads fail with the same error (`LazyOnce`), which `readSlot`
        /// logs with the path.
        fn alignmentOf(self: Reads, slot: *SourceSlot) error{Canceled}!usize {
            const vfs = self.vfs orelse return self.alignment;
            if (slot.alignment) |known| return known;
            // A predicted file is decided as predicted, not sampled again:
            // the prediction's sample queued the read of each page it missed
            // and of the kernel's readahead, and a second sample of those
            // pages once the reads have landed finds the file cached
            // (`VFS.predictDirectIo`). Under `on`, a filesystem refusing the
            // flag still reads it buffered.
            const policy = self.predicted.get(slot.uri) orelse self.policy;
            const direct = vfs.isLocal(slot.uri) and vfs.useDirectIo(slot.ensure(self.io) catch |err| switch (err) {
                error.Canceled => return error.Canceled,
                else => return 0,
            }, policy);
            const alignment = if (direct) self.alignment else 0;
            slot.alignment = alignment;
            return alignment;
        }

        /// The widest alignment `alignmentOf` can give the file, without
        /// opening it: 0 for a remote file.
        fn boundOf(self: Reads, uri: []const u8) usize {
            const vfs = self.vfs orelse return self.alignment;
            return if (vfs.isLocal(uri)) self.alignment else 0;
        }

        /// How the checkpoint's local safetensors files will read, asked
        /// once, before any is planned, to place the arenas: each as
        /// `VFS.predictDirectIo` answers under `policy`, an answer kept in
        /// `predicted` for `alignmentOf` to decide the file by. The files
        /// are those `TensorRegistry.fromPath` reads for the checkpoint
        /// (`safetensors.checkpointFiles`, which reads its index). Nothing
        /// without a VFS, for a checkpoint that is not local, or for files
        /// that do not resolve or open: the registry reports those. Keeps
        /// no file open, and logs nothing. A wrong prediction (residency
        /// changing before the file is planned) costs speed, never bytes.
        fn predict(self: *Reads, allocator: std.mem.Allocator, checkpoint: ?[]const u8) error{ Canceled, OutOfMemory }!Prediction {
            std.debug.assert(self.predicted.count() == 0);
            const vfs = self.vfs orelse return .{};
            const path = checkpoint orelse return .{};
            if (!vfs.isLocal(path)) return .{};
            var arena: std.heap.ArenaAllocator = .init(allocator);
            defer arena.deinit();
            const dir, const names = safetensors.checkpointFiles(arena.allocator(), self.io, path) catch |err| switch (err) {
                error.Canceled => return error.Canceled,
                error.OutOfMemory => return error.OutOfMemory,
                else => return .{},
            };
            defer dir.close(self.io);
            var prediction: Prediction = .{};
            var real_path_buffer: [std.fs.max_path_bytes]u8 = undefined;
            for (names) |name| {
                const real_path_len = dir.realPathFile(self.io, name, &real_path_buffer) catch |err| switch (err) {
                    error.Canceled => return error.Canceled,
                    else => continue,
                };
                const real_path = real_path_buffer[0..real_path_len];
                // A symlink and the file it leads to are sampled once.
                if (self.predicted.contains(real_path)) continue;
                const file = try vfs.predictDirectIo(dir, name, self.policy) orelse continue;
                const owned = try allocator.dupe(u8, real_path);
                errdefer allocator.free(owned);
                try self.predicted.putNoClobber(allocator, owned, if (file.direct or self.policy == .on) .on else .off);
                prediction.add(file);
            }
            return prediction;
        }

        /// The bytes of a checkpoint's local safetensors files, and of those
        /// that will read direct (`predict`).
        const Prediction = struct {
            files: usize = 0,
            bytes: u64 = 0,
            direct_bytes: u64 = 0,

            fn add(self: *Prediction, file: VFS.DirectIoPrediction) void {
                self.files += 1;
                self.bytes += file.size;
                if (file.direct) self.direct_bytes += file.size;
            }

            /// Whether the arenas are placed for direct reads
            /// (`host_memory.Placement`): files holding at least four
            /// fifths of the bytes read direct. In measurements on two GB300
            /// of one Grace node loading Qwen3.8-27B-FP8 (28.75 GiB),
            /// spreading the arenas over both nodes saved direct reads about
            /// 4.2 ms per GiB forced direct and 4.0 cold under auto, and cost
            /// reads through the page cache 10 to 16 ms per GiB: it pays from
            /// about 0.71 to 0.80 of the bytes read direct, and four fifths,
            /// at the top of that range, leans to the devices' nodes, whose
            /// mistake costs less per GiB.
            fn direct(self: Prediction) bool {
                return self.bytes != 0 and self.direct_bytes * 5 >= self.bytes * 4;
            }
        };
    };

    /// Plans `parts` one file at a time and publishes each plan as soon as
    /// it exists, so workers claim the first file while the rest is planned,
    /// each plan in the batch's arena. Stops at the first error; the caller
    /// seals or fails the batch. `reads` says how each file is read
    /// (`Reads`).
    /// Whole-model planning delayed the first read by 0.32 s for DeepSeek's
    /// 46 files on one MI300X; publishing per file overlaps the rest with IO.
    fn publishFiles(
        scheduler: *Scheduler,
        io: std.Io,
        batch: *Batch,
        parts: []Part,
        config: Config,
        reads: Reads,
    ) !void {
        const order = try sortedPartOrder(scheduler.allocator, parts);
        defer scheduler.allocator.free(order);
        var file_start: usize = 0;
        while (file_start < order.len) {
            const file_end = fileGroupEnd(parts, order, file_start);
            const planning_started: std.Io.Timestamp = .now(io, .awake);
            const plan = try preparePlan(scheduler.allocator, &batch.arena, parts, order[file_start..file_end], config, reads);
            plan.planning_ns = @intCast(@max(planning_started.untilNow(io, .awake).nanoseconds, 0));
            try scheduler.publish(io, batch, plan);
            if (batch.published_at == null) batch.published_at = .now(io, .awake);
            file_start = file_end;
        }
    }

    /// Plans one file: `order` indexes its `parts` by delivery class, then
    /// offset and size (`sortedPartOrder`). `JobCut.cutRuns` cuts the DMA
    /// and the host parts at the file's alignment (`Reads.alignmentOf`),
    /// `JobCut.appendGatherJobs` each gathered destination with the file of
    /// its first part; the jobs merge in file order, then
    /// `JobCut.appendFillJob` appends each class's zero fill. The plan goes
    /// in `plan_arena` (`JobCut.finish`), the cut in `scratch`.
    fn preparePlan(
        scratch: std.mem.Allocator,
        plan_arena: *std.heap.ArenaAllocator,
        parts: []Part,
        order: []const usize,
        config: Config,
        reads: Reads,
    ) !*Plan {
        const source_slot = parts[order[0]].source_slot;
        for (order) |part_index| std.debug.assert(std.mem.eql(u8, parts[part_index].source.file_uri, parts[order[0]].source.file_uri));
        const dma_end = deliveryEnd(parts, order, 0, .dma);
        const host_end = deliveryEnd(parts, order, dma_end, .host);
        const alignment = try reads.alignmentOf(source_slot);
        var cut: JobCut = .{
            .allocator = scratch,
            .parts = parts,
            .source_slot = source_slot,
            .config = config,
            .reads = reads,
            .alignment = alignment,
            .maximum_job_len = maximumJobLen(config.request_size, alignment),
            // A gather job's extents may be in files read directly while
            // this one is not, so its ranges leave room for the widest
            // alignment.
            .gather_len = maximumJobLen(config.request_size, reads.alignment),
        };
        defer cut.deinit();
        try cut.cutRuns(order[0..dma_end], .dma);
        try cut.cutRuns(order[dma_end..host_end], .host);
        for (order[host_end..]) |part_index| {
            const part = &parts[part_index];
            std.debug.assert(part.destination.gathered);
            if (part == &part.destination.parts[0]) try cut.appendGatherJobs(part.destination);
        }
        // Jobs are claimed in planning order, which is file order (a
        // gather job by its first read). A byte-fair order across
        // destination devices was measured against it on the two hosts
        // where the DMA pump is not the ceiling and made no difference.
        // Each class is in file order already; the stable sort interleaves
        // them.
        std.mem.sort(Plan.Job, cut.jobs.items, {}, struct {
            fn lessThan(_: void, lhs: Plan.Job, rhs: Plan.Job) bool {
                return lhs.file_offset < rhs.file_offset;
            }
        }.lessThan);

        // The zero fill of each destination goes out once, with the plan
        // of its first part; it depends on no read, so one job after this
        // file's reads carries all of it, one per delivery class.
        try cut.appendFillJob(order[0..dma_end], .dma);
        try cut.appendFillJob(order[dma_end..host_end], .host);
        return cut.finish(plan_arena);
    }

    /// The end of the parts of `delivery` in `order` from `start` on.
    fn deliveryEnd(parts: []const Part, order: []const usize, start: usize, delivery: Destination.Delivery) usize {
        var end = start;
        while (end < order.len and parts[order[end]].destination.delivery() == delivery) : (end += 1) {}
        return end;
    }

    /// The jobs and transfers of one plan as `preparePlan` cuts them.
    const JobCut = struct {
        /// One part's bytes in a read job: the logical range `[start, end)`
        /// of its destination, from `file_offset` of the file on.
        const Segment = struct { destination: *Destination, start: u64, end: u64, file_offset: u64 };
        /// A segment's bytes on box `box` of its destination: `len` from
        /// `box_offset`, and where a staged job lands them.
        const Entry = struct { segment: u32, box: u32, group: u32, box_offset: u64, len: u64, landing: u64 };
        /// What a staged job lands together.
        const Group = struct { destination: *Destination, box: u32 };
        /// A DMA job's bytes: `data_len` of tensor data from file offset
        /// `data_start`, read as `read` from file offset `read_start`.
        const JobRange = struct { read: Plan.Job.Read, read_start: u64, data_start: u64, data_len: usize };

        allocator: std.mem.Allocator,
        parts: []Part,
        /// The file every job of the plan reads.
        source_slot: *SourceSlot,
        config: Config,
        reads: Reads,
        /// The alignment of the plan's file (`Reads.alignmentOf`).
        alignment: usize,
        maximum_job_len: usize,
        /// The longest logical range of a gather job.
        gather_len: usize,
        jobs: std.ArrayList(Plan.Job) = .empty,
        transfers: std.ArrayList(Plan.Transfer) = .empty,
        items: std.ArrayList(Plan.Item) = .empty,
        landings: std.ArrayList(u64) = .empty,
        extents: std.ArrayList(Plan.Extent) = .empty,
        safe_boundaries: std.ArrayList(u64) = .empty,
        /// A read job's segments before they are placed, and the staging
        /// scratch.
        segments: std.ArrayList(Segment) = .empty,
        entries: std.ArrayList(Entry) = .empty,
        groups: std.AutoHashMapUnmanaged(Group, u32) = .empty,
        source_bytes: u64 = 0,

        /// The plan of the jobs cut, copied into `plan_arena` with every
        /// context its jobs can need, allocated before publication makes it
        /// visible to workers: a request per job and an event per writer of
        /// a DMA job's transfer. What it allocated before an error stays in
        /// the arena until the batch goes.
        fn finish(self: *JobCut, plan_arena: *std.heap.ArenaAllocator) !*Plan {
            const arena = plan_arena.allocator();
            const jobs = self.jobs.items;
            const transfers = self.transfers.items;
            var dma_submissions: usize = 0;
            for (jobs) |job| switch (job.kind) {
                .dma_read, .dma_land, .dma_fill => dma_submissions += submissionCount(transfers[job.transfer_start..][0..job.transfer_len]),
                .host_direct, .host_bounce, .host_fill => {},
            };
            const requests = try arena.alloc(ReadRequest, jobs.len);
            @memset(requests, ReadRequest.idle);
            const plan = try arena.create(Plan);
            plan.* = .{
                .batch = null,
                .source_slot = self.source_slot,
                .jobs = try arena.dupe(Plan.Job, jobs),
                .transfers = try arena.dupe(Plan.Transfer, transfers),
                .extents = try arena.dupe(Plan.Extent, self.extents.items),
                .items = try arena.dupe(Plan.Item, self.items.items),
                .landings = try arena.dupe(u64, self.landings.items),
                .requests = requests,
                .events = try arena.alloc(Dma.EventContext, dma_submissions),
                .source_bytes = self.source_bytes,
            };
            return plan;
        }

        fn deinit(self: *JobCut) void {
            const allocator = self.allocator;
            self.groups.deinit(allocator);
            self.entries.deinit(allocator);
            self.segments.deinit(allocator);
            self.safe_boundaries.deinit(allocator);
            self.extents.deinit(allocator);
            self.landings.deinit(allocator);
            self.items.deinit(allocator);
            self.transfers.deinit(allocator);
            self.jobs.deinit(allocator);
        }

        /// Cuts the runs of `order` (indices of the parts of `delivery`, in
        /// file order) into jobs: each run of touching or overlapping
        /// ranges into the minimum number of jobs, cut at part-safe
        /// boundaries where that number allows. No job depends on another,
        /// since every DMA piece is submitted as soon as its block is read.
        /// With an alignment (`Reads.alignmentOf`), a job's read widens to
        /// aligned bounds around its range (`maximumJobLen` leaves room for
        /// it), and the transfers address the widened read. A DMA job's
        /// segments are placed in its blocks by `placeDma`. A host job is
        /// `host_direct` only when its read is exact and its transfers
        /// cover it in order (`coversReadInOrder`), otherwise `host_bounce`.
        fn cutRuns(self: *JobCut, order: []const usize, delivery: Destination.Delivery) !void {
            std.debug.assert(delivery != .gathered); // appendGatherJobs
            const host = delivery == .host;
            const allocator = self.allocator;
            const parts = self.parts;
            const alignment = self.alignment;
            const maximum_job_len = self.maximum_job_len;
            var run_cursor: usize = 0;
            while (run_cursor < order.len) {
                self.safe_boundaries.clearRetainingCapacity();
                const first_range = parts[order[run_cursor]].fileRange();
                std.debug.assert(first_range.end > first_range.start); // backend.LoadSpec: parts are non-empty
                const first_offset = first_range.start;
                var run_end = first_range.end;
                var run_part_end = run_cursor + 1;
                while (run_part_end < order.len) : (run_part_end += 1) {
                    const candidate = parts[order[run_part_end]].fileRange();
                    if (candidate.start > run_end) break;
                    // A touching range starts where every preceding range has
                    // ended. Unlike an arbitrary part end, this is safe even
                    // when the batch contains overlapping or duplicate ranges.
                    if (candidate.start == run_end and
                        (self.safe_boundaries.items.len == 0 or
                            self.safe_boundaries.items[self.safe_boundaries.items.len - 1] != candidate.start))
                    {
                        try self.safe_boundaries.append(allocator, candidate.start);
                    }
                    run_end = @max(run_end, candidate.end);
                }

                var job_start = first_offset;
                var candidate_start = run_cursor;
                var boundary_cursor: usize = 0;
                const run_len = run_end - first_offset;
                const maximum_job_len_u64: u64 = @intCast(maximum_job_len);
                var jobs_remaining: usize = @intCast(run_len / maximum_job_len_u64 +
                    @intFromBool(run_len % maximum_job_len_u64 != 0));
                while (jobs_remaining != 0) {
                    const safe_boundaries = self.safe_boundaries.items;
                    // Less than the run's length, which is a u64.
                    const remaining_capacity = @as(u64, @intCast(jobs_remaining - 1)) *
                        maximum_job_len_u64;
                    // The jobs left hold the rest of the run and one fewer
                    // could not: the window below is not empty, and every
                    // boundary it skips lies before the next job's
                    // `minimum_end`.
                    const rest = run_end - job_start;
                    std.debug.assert(rest > remaining_capacity);
                    std.debug.assert(rest - remaining_capacity <= maximum_job_len_u64);
                    const hard_end = @min(
                        run_end,
                        std.math.add(u64, job_start, maximum_job_len) catch run_end,
                    );
                    const job_end = if (jobs_remaining == 1)
                        run_end
                    else boundary: {
                        const minimum_end = @max(job_start + 1, run_end - remaining_capacity);
                        const maximum_end = @min(
                            hard_end,
                            run_end - @as(u64, @intCast(jobs_remaining - 1)),
                        );
                        while (boundary_cursor < safe_boundaries.len and
                            safe_boundaries[boundary_cursor] <= job_start)
                        {
                            boundary_cursor += 1;
                        }
                        var scan = boundary_cursor;
                        var selected: ?u64 = null;
                        while (scan < safe_boundaries.len and
                            safe_boundaries[scan] <= maximum_end) : (scan += 1)
                        {
                            if (safe_boundaries[scan] >= minimum_end)
                                selected = safe_boundaries[scan];
                        }
                        // Past `maximum_end`, so past the chosen end too: each
                        // skipped boundary is at most `job_start +
                        // maximum_job_len`, which the bounds above put below
                        // the next job's `minimum_end`.
                        boundary_cursor = scan;
                        break :boundary selected orelse maximum_end;
                    };
                    std.debug.assert(job_end > job_start);
                    const job_len: usize = @intCast(job_end - job_start);
                    const read_start = if (alignment == 0) job_start else std.mem.alignBackward(u64, job_start, alignment);
                    const read_end = if (alignment == 0) job_end else std.mem.alignForward(u64, job_end, alignment);
                    const read_len: usize = @intCast(read_end - read_start);
                    // Widened, it still fits a credit's slot (`maximumJobLen`).
                    std.debug.assert(read_len <= self.config.request_size);
                    const transfer_start = self.transfers.items.len;
                    // The job's segments first: where they land in its
                    // blocks depends on all of them.
                    self.segments.clearRetainingCapacity();
                    while (candidate_start < run_part_end) {
                        const candidate = parts[order[candidate_start]].fileRange();
                        if (candidate.end > job_start) break;
                        candidate_start += 1;
                    }
                    for (order[candidate_start..run_part_end]) |part_index| {
                        const part = &parts[part_index];
                        const range = part.fileRange();
                        if (range.start >= job_end) break;
                        const intersection_start = @max(job_start, range.start);
                        const intersection_end = @min(job_end, range.end);
                        if (intersection_start >= intersection_end) continue;
                        const logical_start = part.lattice.dst_offset + (intersection_start - range.start);
                        try self.segments.append(allocator, .{
                            .destination = part.destination,
                            .start = logical_start,
                            .end = logical_start + (intersection_end - intersection_start),
                            .file_offset = intersection_start,
                        });
                    }
                    std.debug.assert(self.segments.items.len != 0);
                    const read: Plan.Job.Read = .{ .len = read_len, .minimum_len = @intCast(job_end - read_start) };
                    const kind: Plan.Job.Kind = if (host) host: {
                        for (self.segments.items) |segment| try self.appendRunTransfers(transfer_start, segment, read_start);
                        break :host if (alignment == 0 and coversReadInOrder(self.transfers.items[transfer_start..], read_len))
                            .{ .host_direct = read }
                        else
                            .{ .host_bounce = read };
                    } else try self.placeDma(.{ .read = read, .read_start = read_start, .data_start = job_start, .data_len = job_len });
                    // A read job's transfers address only the bytes its read
                    // delivers: past `minimum_len` its slot holds an earlier
                    // request's (`readFilePositionalAllV`).
                    if (kind != .dma_land) {
                        for (self.transfers.items[transfer_start..]) |transfer| {
                            std.debug.assert(transfer.landing + transfer.len <= read.minimum_len);
                        }
                    }
                    try self.jobs.append(allocator, .{
                        .file_offset = read_start,
                        .transfer_start = transfer_start,
                        .transfer_len = self.transfers.items.len - transfer_start,
                        .kind = kind,
                    });
                    self.source_bytes +|= @intCast(job_len);
                    job_start = job_end;
                    jobs_remaining -= 1;
                }
                std.debug.assert(job_start == run_end);
                run_cursor = run_part_end;
            }
        }

        /// Places a DMA job's segments (`segments`, in file order) in its
        /// blocks. Blocks holding the read in file order give one transfer
        /// per run (`ShardGrid.run`): a tensor sharded along any axis but
        /// its first takes one per row and device, as a column-sharded
        /// `o_proj` or `down_proj` does. A staged job lands its read grouped
        /// by destination box instead (`stage`), so a box takes one piece
        /// per block. Llama-3.1-8B sharded like that on four B70, page
        /// cache warm, planned 1.05M submissions and loaded in 5.1 s (~1.2
        /// ms per piece, 64 in flight per device); staged, 5,468 and 0.71
        /// s, against 0.67 s sharded by rows. Staging costs a read
        /// scattered over the runs, or for a direct read a copy through the
        /// worker's bounce buffer (`landJob`), so a job is staged only where
        /// it saves `Config.minimum_staging_gain` submissions, and only when
        /// its segments tile its bytes once: overlapping parts send a source
        /// byte to two segments, and one read cannot land it twice.
        fn placeDma(self: *JobCut, range: JobRange) !Plan.Job.Kind {
            const block_size = self.config.block_size;
            const transfer_start = self.transfers.items.len;
            // File order takes a submission per writer of every run, cut by
            // blocks, less where runs of adjacent segments continue each other
            // or a run ends where a block does: at most `slack` fewer.
            var in_file_order: usize = 0;
            var slack: usize = 0;
            var total_runs: u64 = 0;
            var tiles = true;
            var next = range.data_start;
            for (self.segments.items) |segment| {
                if (segment.file_offset != next) tiles = false;
                next = segment.file_offset + (segment.end - segment.start);
                const grid = &segment.destination.grid;
                const landing = segment.file_offset - range.read_start;
                const crossings = (landing + segment.end - segment.start - 1) / block_size - landing / block_size;
                const runs = grid.runCount(.{ .start = segment.start, .end = segment.end });
                total_runs += runs;
                in_file_order += (runs + crossings) * grid.replicas();
                slack += (1 + crossings) * grid.replicas();
            }
            if (tiles and next == range.data_start + range.data_len and in_file_order > self.config.minimum_staging_gain) {
                if (try self.stage(range, .{ .in_file_order = in_file_order, .slack = slack, .total_runs = total_runs })) |land| return .{ .dma_land = land };
            }
            for (self.segments.items) |segment| try self.appendRunTransfers(transfer_start, segment, range.read_start);
            return .{ .dma_read = range.read };
        }

        /// Lands the job's segments box by box: their bytes on each box of a
        /// destination, grouped by (destination, box) in order of first
        /// appearance, each group in box order. The job's read is its one
        /// extent, and one `Item` per segment tells the worker where its bytes
        /// go (`landJob`). Null, with nothing appended, when that saves
        /// fewer than `Config.minimum_staging_gain` submissions against file
        /// order, estimated at `in_file_order` and at most `slack` fewer:
        /// counted exactly, by listing the runs, only when that decides.
        fn stage(self: *JobCut, range: JobRange, estimate: struct { in_file_order: usize, slack: usize, total_runs: u64 }) !?Plan.Job.Land {
            const allocator = self.allocator;
            const segments = self.segments.items;
            self.entries.clearRetainingCapacity();
            self.groups.clearRetainingCapacity();
            for (segments, 0..) |segment, index| {
                const grid = &segment.destination.grid;
                for (0..grid.box_count) |box| {
                    const low = grid.rankIn(box, segment.start);
                    const high = grid.rankIn(box, segment.end);
                    if (high == low) continue;
                    const group = try self.groups.getOrPut(allocator, .{ .destination = segment.destination, .box = @intCast(box) });
                    if (!group.found_existing) group.value_ptr.* = @intCast(self.groups.count() - 1);
                    try self.entries.append(allocator, .{
                        .segment = @intCast(index),
                        .box = @intCast(box),
                        .group = group.value_ptr.*,
                        .box_offset = low,
                        .len = high - low,
                        .landing = 0,
                    });
                }
            }
            const entries = self.entries.items;
            std.mem.sort(Entry, entries, {}, struct {
                fn lessThan(_: void, lhs: Entry, rhs: Entry) bool {
                    if (lhs.group != rhs.group) return lhs.group < rhs.group;
                    if (lhs.box_offset != rhs.box_offset) return lhs.box_offset < rhs.box_offset;
                    return lhs.segment < rhs.segment;
                }
            }.lessThan);
            // The read's own order when every box of a segment is one run and
            // the groups come in the order of the runs.
            if (estimate.total_runs == entries.len) {
                const in_order = for (entries[1..], entries[0 .. entries.len - 1]) |entry, previous| {
                    if (entry.segment < previous.segment or (entry.segment == previous.segment and entry.box < previous.box)) break false;
                } else true;
                if (in_order) return null;
            }
            const staged_start = self.transfers.items.len;
            var landing: u64 = 0;
            for (entries) |*entry| {
                const destination = segments[entry.segment].destination;
                entry.landing = landing;
                try self.appendBlocked(staged_start, .{
                    .destination = destination,
                    .landing = @intCast(landing),
                    .writer_mask = destination.grid.writers[entry.box],
                    .destination_offset = @intCast(entry.box_offset),
                    .len = @intCast(entry.len),
                });
                landing += entry.len;
            }
            std.debug.assert(landing == range.data_len);
            const needed = submissionCount(self.transfers.items[staged_start..]) +| self.config.minimum_staging_gain;
            var file_order_wins = needed > estimate.in_file_order;
            if (!file_order_wins and needed +| estimate.slack > estimate.in_file_order) {
                const exact_start = self.transfers.items.len;
                for (segments) |segment| try self.appendRunTransfers(exact_start, segment, range.read_start);
                file_order_wins = needed > submissionCount(self.transfers.items[exact_start..]);
                self.transfers.shrinkRetainingCapacity(exact_start);
            }
            if (file_order_wins) {
                self.transfers.shrinkRetainingCapacity(staged_start);
                return null;
            }

            // A landing table per segment, one entry per box of its
            // destination.
            const item_start = self.items.items.len;
            for (segments) |segment| {
                const landing_start = self.landings.items.len;
                try self.landings.appendNTimes(allocator, 0, segment.destination.grid.box_count);
                try self.items.append(allocator, .{
                    .destination = segment.destination,
                    .lattice = .{ .src_offset = segment.file_offset, .dst_offset = segment.start, .width = segment.end - segment.start },
                    // The one run of that contiguous lattice.
                    .window = .{ .first = 0, .end = 1, .clip_start = segment.start, .clip_end = segment.end },
                    .landing_start = landing_start,
                });
            }
            for (entries) |entry| {
                const item = self.items.items[item_start + entry.segment];
                self.landings.items[item.landing_start + entry.box] = entry.landing -% entry.box_offset;
            }
            // Only a direct read has padding around its tensor bytes, which
            // goes through the worker's bounce buffer.
            const extent_start = self.extents.items.len;
            try self.extents.append(allocator, .{
                .source_slot = self.source_slot,
                .file_offset = range.read_start,
                .len = range.read.len,
                .minimum_len = range.read.minimum_len,
                .scatter = self.alignment == 0,
                .item_start = item_start,
                .item_len = segments.len,
            });
            return .{
                .len = range.data_len,
                .extent_start = extent_start,
                .extent_len = 1,
                // Its segments tile the job's bytes (`placeDma`).
                .zeroed = false,
            };
        }

        /// Appends `segment`'s transfers with its bytes where the read holds
        /// them, one per run (`ShardGrid.run`) and block, merged with the
        /// previous transfer from `transfer_start` on where block, writers
        /// and both offsets continue it: parts adjacent in the file and in
        /// the destination go out as one transfer.
        fn appendRunTransfers(self: *JobCut, transfer_start: usize, segment: Segment, read_start: u64) !void {
            const destination = segment.destination;
            const grid = &destination.grid;
            var at = segment.start;
            while (at < segment.end) {
                const stop = grid.runEnd(.{ .offset = at, .limit = segment.end });
                const box, const box_offset = grid.locate(at);
                try self.appendBlocked(transfer_start, .{
                    .destination = destination,
                    .landing = @intCast(segment.file_offset + (at - segment.start) - read_start),
                    .writer_mask = grid.writers[box],
                    .destination_offset = @intCast(box_offset),
                    .len = @intCast(stop - at),
                });
                at = stop;
            }
        }

        /// Plans a gathered destination (`Destination.gathered`) whole: its
        /// logical bytes cut into ranges of at most `gather_len`, each one
        /// job. For every part with runs in the range the job reads the
        /// source range those runs come from (an `Extent`, from whichever
        /// file holds it), and it lands the range in its blocks box by box,
        /// one transfer per box and block, its bytes no part covers zero.
        /// A part whose source runs are out of order (a broadcast repeats
        /// them, a transpose permutes them) reads its whole source range
        /// in every job (`stridedRead`). An interleave of members reads
        /// each member's rows of the range, so the range lands in one piece
        /// per box and block whatever the interleave's granularity.
        /// A read that does not scatter (`Plan.Extent.scatter`) has its
        /// runs copied out of the worker's bounce buffer by
        /// `Lattice.copyRuns` (`copyItem`). Block-scale swizzles gather this
        /// way, as runs of four bytes. Runs under 4 KiB cost host copies,
        /// where a program costs a compile and staging memory: on
        /// DeepSeek-V4.1 over two GB300, laying the MXFP4 experts out here
        /// (gate and up rows interleaved, scales swizzled) copied 77 to 189
        /// GiB through bounce buffers, 17 to 36 s of worker time; as programs
        /// it copied 1 to 3 GiB and loaded 0.1 to 1.1 s faster, for 4 to 6
        /// GiB more device memory at the peak.
        fn appendGatherJobs(self: *JobCut, destination: *Destination) !void {
            const allocator = self.allocator;
            const grid = &destination.grid;
            const parts = destination.parts;
            // reach[i]: the furthest destination byte parts[0..=i] reach, so
            // a range's first candidate is found by bisection.
            const reach = try allocator.alloc(u64, parts.len);
            defer allocator.free(reach);
            var furthest: u64 = 0;
            for (parts, reach) |*part, *at| {
                const spans = part.lattice.spans().?;
                furthest = @max(furthest, part.lattice.dst_offset + spans.dst);
                at.* = furthest;
            }
            var start: u64 = 0;
            while (start < grid.total) {
                const end = @min(grid.total, start + self.gather_len);
                const transfer_start = self.transfers.items.len;
                const extent_start = self.extents.items.len;
                const landing_start = self.landings.items.len;
                try self.landings.appendNTimes(allocator, 0, grid.box_count);
                var landing: u64 = 0;
                for (0..grid.box_count) |box| {
                    const low = grid.rankIn(box, start);
                    const high = grid.rankIn(box, end);
                    if (high == low) continue;
                    self.landings.items[landing_start + box] = landing -% low;
                    try self.appendBlocked(transfer_start, .{
                        .destination = destination,
                        .landing = @intCast(landing),
                        .writer_mask = grid.writers[box],
                        .destination_offset = @intCast(low),
                        .len = @intCast(high - low),
                    });
                    landing += high - low;
                }
                std.debug.assert(landing == end - start);

                var covered: u64 = 0;
                var index = std.sort.partitionPoint(u64, reach, start, struct {
                    fn below(limit: u64, at: u64) bool {
                        return at <= limit;
                    }
                }.below);
                while (index < parts.len and parts[index].lattice.dst_offset < end) : (index += 1) {
                    const part = &parts[index];
                    const window: Plan.Window = .{
                        .first = part.lattice.firstEndingAfter(start),
                        .end = part.lattice.firstStartingFrom(end),
                        .clip_start = start,
                        .clip_end = end,
                    };
                    if (window.first >= window.end) continue;
                    covered += part.lattice.coveredInWindow(.{
                        .first = window.first,
                        .end = window.end,
                        .clip_start = start,
                        .clip_end = end,
                    });
                    try self.appendExtent(part, window, landing_start);
                }
                // Each byte counts once only because interleaving strided parts
                // are disjoint, which `Source` ensures and `backend.checkParts`
                // does not check: overlapping ones would count shared bytes
                // twice and hide a gap, whose stale slot bytes `zeroed` would
                // then leave in place.
                std.debug.assert(covered <= end - start);
                const job_len: usize = @intCast(end - start);
                const extent_len = self.extents.items.len - extent_start;
                try self.jobs.append(allocator, .{
                    .file_offset = if (extent_len != 0) self.extents.items[extent_start].file_offset else 0,
                    .transfer_start = transfer_start,
                    .transfer_len = self.transfers.items.len - transfer_start,
                    .kind = .{ .dma_land = .{
                        .len = job_len,
                        .extent_start = extent_start,
                        .extent_len = extent_len,
                        .zeroed = covered < end - start,
                    } },
                });
                start = end;
            }
        }

        /// The extent reading `part`'s runs in `window`, with the one item
        /// that places them: from the first run's first byte in the clip
        /// range to the last run's last one when the part's source runs
        /// are in order, else the part's whole source range.
        fn appendExtent(self: *JobCut, part: *const Part, window: Plan.Window, landing_start: usize) !void {
            const lattice = part.lattice;
            const width = lattice.width;
            var source_start = lattice.src_offset;
            var source_end = lattice.src_offset + lattice.spans().?.src;
            const ordered = lattice.srcOrdered();
            if (ordered) {
                const head = lattice.at(window.first);
                const tail = lattice.at(window.end - 1);
                source_start = head.src + (window.clip_start -| head.dst);
                source_end = tail.src + width - ((tail.dst + width) -| window.clip_end);
            }
            const file_start = part.source.offset + source_start;
            const file_end = part.source.offset + source_end;
            const alignment = try self.reads.alignmentOf(part.source_slot);
            const read_start = if (alignment == 0) file_start else std.mem.alignBackward(u64, file_start, alignment);
            const read_end = if (alignment == 0) file_end else std.mem.alignForward(u64, file_end, alignment);
            // The range of a part whose runs are back to back is the job's;
            // any other part's whole range fits (`stridedRead`).
            std.debug.assert(read_end - read_start <= self.config.request_size);
            try self.extents.append(self.allocator, .{
                .source_slot = part.source_slot,
                .file_offset = read_start,
                .len = @intCast(read_end - read_start),
                .minimum_len = @intCast(file_end - read_start),
                .scatter = alignment == 0 and ordered and lattice.srcTiled(),
                .item_start = self.items.items.len,
                .item_len = 1,
            });
            try self.items.append(self.allocator, .{
                .destination = part.destination,
                .lattice = .{ .src_offset = part.source.offset + lattice.src_offset, .dst_offset = lattice.dst_offset, .width = width, .dims = lattice.dims },
                .window = window,
                .landing_start = landing_start,
            });
            self.source_bytes +|= file_end - file_start;
        }

        /// Appends `transfer`, cut at block boundaries, merged with the
        /// previous transfer from `transfer_start` on where block, writers
        /// and both offsets continue it.
        fn appendBlocked(self: *JobCut, transfer_start: usize, transfer: Plan.Transfer) !void {
            const block_size = self.config.block_size;
            var cursor: usize = 0;
            while (cursor < transfer.len) {
                const at = transfer.landing + cursor;
                const in_block = at % block_size;
                const take = @min(transfer.len - cursor, block_size - in_block);
                const destination_offset = transfer.destination_offset + cursor;
                // Inside the box: a host shard is written through a pointer
                // without a length (`hostLanding`), which checks nothing.
                std.debug.assert(destination_offset + take <= transfer.destination.grid.box_bytes);
                cursor += take;
                // A transfer that ends where this one starts is in its
                // block unless a block starts here.
                if (self.transfers.items.len > transfer_start and in_block != 0) {
                    const previous = &self.transfers.items[self.transfers.items.len - 1];
                    if (previous.destination == transfer.destination and
                        previous.writer_mask == transfer.writer_mask and
                        previous.landing + previous.len == at and
                        previous.destination_offset + previous.len == destination_offset)
                    {
                        previous.len += take;
                        continue;
                    }
                }
                try self.transfers.append(self.allocator, .{
                    .destination = transfer.destination,
                    .landing = at,
                    .writer_mask = transfer.writer_mask,
                    .destination_offset = destination_offset,
                    .len = take,
                });
            }
        }

        fn submissionCount(transfers: []const Plan.Transfer) usize {
            var count: usize = 0;
            for (transfers) |transfer| count += @popCount(transfer.writer_mask);
            return count;
        }

        /// The zero fill of the destinations whose first part is among
        /// `order`, the file's parts of `delivery`, as one job. A DMA
        /// fill job reads one block, the zero block; a host one writes zeros
        /// in place. A gathered destination's jobs write its zeros
        /// themselves.
        fn appendFillJob(self: *JobCut, order: []const usize, delivery: Destination.Delivery) !void {
            std.debug.assert(delivery != .gathered); // appendGatherJobs
            const fill_start = self.transfers.items.len;
            for (order) |part_index| {
                const part = &self.parts[part_index];
                const destination = part.destination;
                if (part != &destination.parts[0]) continue;
                try self.appendFillTransfers(fill_start, destination);
            }
            const fill_transfers = self.transfers.items[fill_start..];
            if (fill_transfers.len == 0) return;
            try self.jobs.append(self.allocator, .{
                .file_offset = 0,
                .transfer_start = fill_start,
                .transfer_len = fill_transfers.len,
                .kind = if (delivery == .host) .host_fill else .dma_fill,
            });
        }

        /// Appends the zero-fill transfers of `destination`: every logical
        /// range no part covers (the gaps between its parts and the tail),
        /// placed by its grid like read bytes, each piece at most one block
        /// at landing 0, where a DMA job reads the zero block. Pieces count
        /// toward their targets' totals, so the fill completes each
        /// device's placement bytes alongside the parts.
        fn appendFillTransfers(self: *JobCut, transfer_start: usize, destination: *Destination) !void {
            var covered_end: u64 = 0;
            for (destination.parts) |part| {
                const lattice = part.lattice;
                if (lattice.dst_offset > covered_end) try self.appendFillRange(transfer_start, destination, .{ .start = covered_end, .end = lattice.dst_offset });
                covered_end = lattice.dst_offset + lattice.width;
            }
            if (covered_end < destination.grid.total) try self.appendFillRange(transfer_start, destination, .{ .start = covered_end, .end = destination.grid.total });
        }

        /// The fill of the logical range `[range.start, range.end)`: one range
        /// of each box it touches, cut by blocks, merged where one writer set's
        /// pieces are contiguous.
        fn appendFillRange(self: *JobCut, transfer_start: usize, destination: *Destination, range: struct { start: u64, end: u64 }) !void {
            const block_size = self.config.block_size;
            const grid = &destination.grid;
            for (0..grid.box_count) |box| {
                var destination_offset: usize = @intCast(grid.rankIn(box, range.start));
                var remaining: usize = @intCast(grid.rankIn(box, range.end) - destination_offset);
                // Inside the box: every transfer offset stays within its shard.
                std.debug.assert(destination_offset + remaining <= grid.box_bytes);
                const writer_mask = grid.writers[box];
                while (remaining != 0) {
                    if (self.transfers.items.len > transfer_start) merge: {
                        const previous = &self.transfers.items[self.transfers.items.len - 1];
                        if (previous.destination != destination or previous.writer_mask != writer_mask or
                            previous.destination_offset + previous.len != destination_offset or
                            previous.len == block_size)
                            break :merge;
                        const grown = @min(remaining, block_size - previous.len);
                        previous.len += grown;
                        destination_offset += grown;
                        remaining -= grown;
                        continue;
                    }
                    const take = @min(remaining, block_size);
                    try self.transfers.append(self.allocator, .{
                        .destination = destination,
                        .landing = 0,
                        .writer_mask = writer_mask,
                        .destination_offset = destination_offset,
                        .len = take,
                    });
                    destination_offset += take;
                    remaining -= take;
                }
            }
        }

        /// Whether a host job's transfers address its read from byte zero
        /// to `read_len` in order, each source byte once: then the read
        /// can scatter straight into the destinations. Overlapping or
        /// duplicate parts address some source bytes twice and go through
        /// blocks instead.
        fn coversReadInOrder(transfers: []const Plan.Transfer, read_len: usize) bool {
            var next: usize = 0;
            for (transfers) |transfer| {
                if (transfer.landing != next) return false;
                next += transfer.len;
            }
            return next == read_len;
        }
    };
    fn blockCount(len: usize, block_size: usize) usize {
        return len / block_size + @intFromBool(len % block_size != 0);
    }

    /// The source bytes every job of `part` reads whole, against one read
    /// (`Config.gather_limit`, at most a request). A part whose source runs
    /// are back to back reads only its job's range: 0. Any other counts its
    /// whole source range, widened to the widest alignment its file may be
    /// read at (`Reads.boundOf`): out of order (a broadcast repeats its
    /// runs, a transpose permutes them), every job reads that range
    /// (`JobCut.appendExtent`); in order with gaps (a slice along an inner
    /// axis), a job reads from its first run to its last, which the gaps
    /// stretch past any job's length.
    fn stridedRead(config: Config, reads: Reads, part: LoadPart) backend.Backend.StridedRead {
        const lattice = part.lattice;
        const limit = @min(config.request_size, config.gather_limit);
        if (lattice.srcTiled()) return .{ .read = 0, .limit = limit };
        const alignment = @max(reads.boundOf(part.source.file_uri), 1);
        const start = part.source.offset + lattice.src_offset;
        const end = start + lattice.spans().?.src;
        return .{
            .read = std.mem.alignForward(u64, end, alignment) - std.mem.alignBackward(u64, start, alignment),
            .limit = limit,
        };
    }

    /// The longest tensor range one job may cover: the request size, less
    /// the two alignment units its widened read can add, so a widened job
    /// still fits a request (a credit's slot). `backend.requestSize` refuses
    /// a request that cannot hold them.
    fn maximumJobLen(request_size: usize, alignment: usize) usize {
        std.debug.assert(request_size != 0);
        if (alignment == 0) return request_size;
        std.debug.assert(std.math.isPowerOfTwo(alignment) and 2 * alignment < request_size);
        return request_size - 2 * alignment;
    }

    /// Part indices sorted by file URI, delivery class
    /// (`Destination.Delivery`), offset, size and index: the planner's
    /// input, taken one file group at a time (`fileGroupEnd`), each class
    /// in file order.
    fn sortedPartOrder(allocator: std.mem.Allocator, parts: []const Part) ![]usize {
        const order = try allocator.alloc(usize, parts.len);
        for (order, 0..) |*index, i| index.* = i;
        const SortContext = struct {
            parts: []const Part,

            fn lessThan(ctx: @This(), lhs: usize, rhs: usize) bool {
                const left = ctx.parts[lhs];
                const right = ctx.parts[rhs];
                const uri_order = std.mem.order(u8, left.source.file_uri, right.source.file_uri);
                if (uri_order != .eq) return uri_order == .lt;
                const left_delivery = left.destination.delivery();
                const right_delivery = right.destination.delivery();
                if (left_delivery != right_delivery) return @backingInt(left_delivery) < @backingInt(right_delivery);
                const left_offset = left.fileRange().start;
                const right_offset = right.fileRange().start;
                if (left_offset != right_offset) return left_offset < right_offset;
                if (left.lattice.width != right.lattice.width) return left.lattice.width < right.lattice.width;
                return lhs < rhs;
            }
        };
        std.mem.sort(usize, order, SortContext{ .parts = parts }, SortContext.lessThan);
        return order;
    }

    /// The end of the file group that begins at `order[start]`.
    fn fileGroupEnd(parts: []const Part, order: []const usize, start: usize) usize {
        const uri = parts[order[start]].source.file_uri;
        var end = start + 1;
        while (end < order.len and std.mem.eql(u8, uri, parts[order[end]].source.file_uri)) : (end += 1) {}
        return end;
    }
};

/// A strict FIFO of published plans. A submission holds one plan per source
/// file, published as soon as that file is planned, so a plan reaches the
/// queue behind every earlier plan of its own submission and of every
/// earlier one (submissions publish and seal on one task). Within a plan,
/// jobs are handed out in the planned order (file order); a plan leaves the
/// queue with its last claim or through `fail`.
/// A plan is queued only with jobs left and its completion units are added
/// in the same critical section, so a queued plan's batch still holds at
/// least one unit and can never be freed under the scheduler.
const Scheduler = struct {
    /// A claimed job: its position in the plan that owns it. The claim holds
    /// one of the batch's completion units until the request releases it.
    const Claim = struct {
        plan: *Plan,
        index: usize,
    };

    allocator: std.mem.Allocator,
    /// Plans with unclaimed jobs in publish order.
    queue: std.Deque(*Plan) = .empty,
    /// Set by `fail`: `publish` refuses plans (`Canceled`) and `waitForWork`
    /// returns false.
    stopping: bool = false,
    mutex: std.Io.Mutex = .init,
    condition: std.Io.Condition = .init,

    fn init(allocator: std.mem.Allocator) Scheduler {
        return .{ .allocator = allocator };
    }

    fn deinit(self: *Scheduler) void {
        // Every batch was awaited (and so claimed out or retired) first.
        std.debug.assert(self.queue.len == 0);
        self.queue.deinit(self.allocator);
        self.* = undefined;
    }

    /// Publishes one plan of an open submission behind every earlier plan.
    /// A plan without jobs never joins the queue. `Canceled` once the
    /// scheduler failed (`fail`).
    fn publish(self: *Scheduler, io: std.Io, batch: *Batch, plan: *Plan) !void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        if (self.stopping) return error.Canceled;
        const job_count = plan.jobs.len;
        try batch.plans.ensureUnusedCapacity(batch.arena.allocator(), 1);
        if (job_count != 0) try self.queue.ensureUnusedCapacity(self.allocator, 1);
        // Nothing below fails: the plan, its units and the queue entry
        // appear together.
        plan.batch = batch;
        batch.plans.appendAssumeCapacity(plan);
        _ = batch.remaining.fetchAdd(job_count, .acq_rel);
        if (job_count != 0) {
            self.queue.pushBackAssumeCapacity(plan);
            self.condition.broadcast(io);
        }
    }

    /// Stops claims and publishes, wakes every worker waiting for work, and
    /// retires the unclaimed units of every queued plan so its batch still
    /// reaches `done` through its claimed requests (an open one through its
    /// seal and sentinel as well). Claims and this pass both move cursors
    /// under the mutex, so they partition the jobs exactly: every claimed
    /// job keeps its unit with its worker. Each queued plan still holds an
    /// unclaimed unit of its batch, so only the retire of a batch's last
    /// queued plan can complete it, and nothing touches the batch after that.
    fn fail(self: *Scheduler, io: std.Io) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        self.stopping = true;
        self.condition.broadcast(io);
        while (self.queue.popFront()) |plan| {
            const unclaimed = plan.jobs.len - plan.cursor;
            plan.cursor = plan.jobs.len;
            plan.batch.?.releaseUnits(unclaimed);
        }
    }

    /// Hands out the head plan's next job; the plan leaves the queue with
    /// its last one. Null only when nothing is queued: a queued plan always
    /// has a job left.
    fn claim(self: *Scheduler, io: std.Io) ?Claim {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        const plan = self.queue.front() orelse return null;
        const index = plan.cursor;
        std.debug.assert(index < plan.jobs.len);
        plan.cursor += 1;
        if (plan.cursor == plan.jobs.len) _ = self.queue.popFront();
        return .{ .plan = plan, .index = index };
    }

    fn waitForWork(self: *Scheduler, io: std.Io) bool {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        while (!self.stopping and self.queue.len == 0) {
            self.condition.waitUncancelable(io, &self.mutex);
        }
        return !self.stopping;
    }
};

/// A claimed source job and its completion state. The plan owns its storage.
const ReadRequest = struct {
    const Scratch = struct {
        allocator: std.mem.Allocator,
        /// A read's ranges: one per block of a job (`readBlocks`), or a
        /// scattered read's, at most one vectored read's worth (`Scatter`).
        iovecs: [][]u8,
        /// A landing job's reads that do not scatter (`landJob`), allocated
        /// on first use: as large as a job's blocks, page aligned for
        /// O_DIRECT.
        bounce: []align(std.heap.page_size_min) u8 = &.{},
        bounce_capacity: usize,

        fn init(allocator: std.mem.Allocator, maximum_blocks: usize, block_size: usize) !Scratch {
            return .{
                .allocator = allocator,
                .iovecs = try allocator.alloc([]u8, @max(maximum_blocks, max_positional_iovecs)),
                .bounce_capacity = maximum_blocks * block_size,
            };
        }

        /// The ranges a `Scatter` gathers before it reads.
        fn scatterIovecs(self: *const Scratch) [][]u8 {
            return self.iovecs[0..max_positional_iovecs];
        }

        fn bounceBuffer(self: *Scratch, len: usize) ![]u8 {
            std.debug.assert(len <= self.bounce_capacity);
            if (self.bounce.len == 0) self.bounce = try self.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), self.bounce_capacity);
            return self.bounce[0..len];
        }

        fn deinit(self: *Scratch) void {
            self.allocator.free(self.bounce);
            self.allocator.free(self.iovecs);
            self.* = undefined;
        }
    };

    loader: *Loader,
    plan: *Plan,
    /// The job's index in its plan, which holds this request at the same
    /// index.
    index: usize,
    /// The request's lifecycle credit: its slot of blocks (`Credits`), which
    /// only this request reads into and transfers from until it ends.
    slot: u32,
    /// The scheduling sentinel and one reference per DMA piece queued; the
    /// last release gives the credit back and finishes the job.
    pending: std.atomic.Value(usize) = .init(1),
    /// Awake-clock nanoseconds of the enqueue; 0 until then.
    enqueued_ns: u64 = 0,

    /// The slot of a job that was never claimed: nothing pending, so the
    /// retirement checks hold.
    const idle: ReadRequest = .{
        .loader = undefined,
        .plan = undefined,
        .index = undefined,
        .slot = undefined,
        .pending = .init(0),
    };

    /// Takes the claimed job's request context with the worker's credit.
    /// The claim holds the batch's completion unit; the request's final
    /// reference drop releases it.
    fn init(loader: *Loader, claim: Scheduler.Claim, slot: u32) *ReadRequest {
        const self = &claim.plan.requests[claim.index];
        self.* = .{
            .loader = loader,
            .plan = claim.plan,
            .index = claim.index,
            .slot = slot,
        };
        return self;
    }

    fn run(self: *ReadRequest, scratch: *Scratch) !void {
        const loader = self.loader;
        const io = loader.io;
        const block_size = loader.plan_config.block_size;
        const job = self.plan.jobs[self.index];
        const transfers = self.plan.transfersOf(job);
        // The first worker to touch a destination creates its state; a
        // host-resident one's is normally created ahead by the allocation
        // task.
        var previous: ?*Destination = null;
        for (transfers) |transfer| {
            const destination = transfer.destination;
            if (destination == previous) continue;
            previous = destination;
            if (destination.state.readyValue() != null) continue;
            const init_started = awakeNs(io);
            _ = destination.ensureState(loader) catch |err| {
                loader.recordError(err, "initialize tensor {s} from {s}, shape={f}", .{ destination.name(), destination.parts[0].source.file_uri, destination.shape });
                return err;
            };
            _ = loader.metrics.tensor_init_ns.fetchAdd(awakeNs(io) -| init_started, .monotonic);
        }
        const blocks = loader.credits.slotBlocks(self.slot)[0..job.blockLen(block_size)];
        switch (job.kind) {
            .dma_read => |read| try self.readBlocks(scratch, blocks, read),
            .dma_land => |land| try landJob(loader, self.plan, land, blocks, scratch),
            // Reads nothing: its transfers read the zero block.
            .dma_fill => return Dma.enqueue(self, loader.blocks[0..1]),
            // A host job's worker writes its destinations itself, so the job
            // ends with the worker's scheduling reference; its slot's blocks,
            // if it reads through them, are done when this returns.
            .host_direct => |read| {
                var scatter: Scatter = .{
                    .loader = loader,
                    .slot = self.plan.source_slot,
                    .iovecs = scratch.scatterIovecs(),
                    .file_offset = job.file_offset,
                };
                for (transfers) |transfer| {
                    const tensor = transfer.destination.state.readyValue().?;
                    // The planner checked that the transfers cover the read
                    // in order, each source byte once.
                    try scatter.add(tensor.hostLanding(transfer));
                }
                try scatter.flush();
                std.debug.assert(scatter.file_offset == job.file_offset + read.len);
            },
            .host_bounce => |read| {
                try self.readBlocks(scratch, blocks, read);
                for (transfers) |transfer| {
                    const tensor = transfer.destination.state.readyValue().?;
                    // Past `minimum_len` the read may have stopped, and the
                    // slot holds an earlier request's bytes there, which no
                    // bounds check would stop a copy from taking.
                    std.debug.assert(transfer.landing + transfer.len <= read.minimum_len);
                    const piece = blockPiece(blocks, .{ .block_size = block_size, .at = transfer.landing, .len = transfer.len });
                    std.debug.assert(piece.len == transfer.len);
                    @memcpy(tensor.hostLanding(transfer), piece);
                }
            },
            .host_fill => {
                for (transfers) |transfer| {
                    const tensor = transfer.destination.state.readyValue().?;
                    @memset(tensor.hostLanding(transfer), 0);
                }
                return;
            },
        }
        for (transfers) |transfer| transfer.destination.recordRead(transfer.len);
        if (job.kind == .dma_read or job.kind == .dma_land) try Dma.enqueue(self, blocks);
    }

    /// Reads the job's `read` into `blocks`, its slot's, in file order.
    fn readBlocks(self: *ReadRequest, scratch: *Scratch, blocks: []const host_memory.Block, read: Plan.Job.Read) !void {
        const loader = self.loader;
        const block_size = loader.plan_config.block_size;
        const iovecs = scratch.iovecs[0..blocks.len];
        for (iovecs, blocks, 0..) |*iovec, block, block_index| {
            iovec.* = block[0..@min(block_size, read.len - block_index * block_size)];
        }
        try readSlot(loader, self.plan.source_slot, .{
            .iovecs = iovecs,
            .file_offset = self.plan.jobs[self.index].file_offset,
            .minimum_len = read.minimum_len,
        });
    }

    /// Releases a DMA piece or the scheduling reference. The final release
    /// gives the credit back and may let the awaiting task free this request
    /// and everything its batch owns.
    fn release(self: *ReadRequest) void {
        const previous = self.pending.fetchSub(1, .acq_rel);
        std.debug.assert(previous > 0);
        if (previous != 1) return;

        // Locals first: releasing the batch unit may complete the batch
        // that owns this request, so nothing is touched after it.
        const loader = self.loader;
        const batch = self.plan.batch.?;
        if (self.enqueued_ns != 0) {
            _ = loader.metrics.dma_stage_ns.fetchAdd(awakeNs(loader.io) -| self.enqueued_ns, .monotonic);
        }
        loader.credits.release(loader.io, self.slot);
        batch.releaseUnits(1);
    }
};

/// Reads `[args.file_offset, args.file_offset + args.minimum)`, and possibly
/// more, into `args.buffers` in order, consuming them as it reads; bytes past
/// `args.minimum` may stay unread. The io takes as many buffers per call as
/// it can (VFS's direct read `IOV_MAX`, std's and zio's 8, a remote read
/// all); a short read resumes where it stopped. Reading stops once
/// `args.minimum` bytes are in, so the file may end only past `args.minimum`:
/// the bytes after it are padding a caller added to align the read, and the
/// read that would fetch them can start unaligned, which a file read directly
/// refuses. Returns the bytes read.
fn readFilePositionalAllV(
    io: std.Io,
    file: std.Io.File,
    args: struct {
        buffers: [][]u8,
        file_offset: u64,
        minimum: u64,
    },
) !u64 {
    var index: usize = 0;
    var completed: u64 = 0;
    while (completed < args.minimum) {
        std.debug.assert(index < args.buffers.len);
        const bytes_read = try file.readPositional(io, args.buffers[index..], args.file_offset + completed);
        if (bytes_read == 0) return error.UnexpectedEndOfFile;
        completed += bytes_read;
        var rest = bytes_read;
        while (index < args.buffers.len and rest >= args.buffers[index].len) : (index += 1) rest -= args.buffers[index].len;
        if (rest != 0) args.buffers[index] = args.buffers[index][rest..];
    }
    return completed;
}

/// Every worker read goes through here, under a read permit: a failure is
/// recorded with the file, since a landing job's extents can come from files
/// other than its plan's. Once the loader failed, returns its first error.
/// Consumes `args.iovecs` (`readFilePositionalAllV`).
fn readSlot(
    loader: *Loader,
    slot: *SourceSlot,
    args: struct {
        iovecs: [][]u8,
        file_offset: u64,
        minimum_len: usize,
    },
) !void {
    const io = loader.io;
    const file = slot.ensure(io) catch |err| {
        loader.recordError(err, "open {s}", .{slot.uri});
        return err;
    };
    loader.read_permits.waitUncancelable(io);
    defer loader.read_permits.post(io);
    if (loader.first_error.get()) |err| return err;
    const read_started = awakeNs(io);
    const read_result = readFilePositionalAllV(io, file, .{
        .buffers = args.iovecs,
        .file_offset = args.file_offset,
        .minimum = args.minimum_len,
    });
    _ = loader.metrics.read_ns.fetchAdd(awakeNs(io) -| read_started, .monotonic);
    const bytes_read = read_result catch |err| {
        loader.recordError(err, "read {s} at {d}, {d} bytes at least", .{ slot.uri, args.file_offset, args.minimum_len });
        return err;
    };
    _ = loader.metrics.read_operations.fetchAdd(1, .monotonic);
    _ = loader.metrics.read_bytes.fetchAdd(@intCast(bytes_read), .monotonic);
}

/// Reads a landing job's extents and lands their items' runs in its blocks
/// (`Plan.Item`, `walkItem`). An extent marked for it scatters
/// straight into the blocks, `max_positional_iovecs` ranges per call; any
/// other lands in the worker's bounce buffer and is copied from there: a
/// direct read, whose ranges must be aligned, and a gather read whose
/// source runs are out of order or repeat (a transpose, a broadcast).
fn landJob(
    loader: *Loader,
    plan: *const Plan,
    land: Plan.Job.Land,
    blocks: []const host_memory.Block,
    scratch: *ReadRequest.Scratch,
) !void {
    if (land.zeroed) {
        for (blocks) |block| @memset(block[0..loader.plan_config.block_size], 0);
    }
    for (plan.extents[land.extent_start..][0..land.extent_len]) |extent| {
        try landExtent(loader, extent, plan.items[extent.item_start..][0..extent.item_len], plan.landings, blocks, scratch);
    }
}

fn landExtent(
    loader: *Loader,
    extent: Plan.Extent,
    items: []const Plan.Item,
    landings: []const u64,
    blocks: []const host_memory.Block,
    scratch: *ReadRequest.Scratch,
) !void {
    const block_size = loader.plan_config.block_size;
    if (extent.scatter) {
        std.debug.assert(extent.len == extent.minimum_len);
        var scatter: Scatter = .{
            .loader = loader,
            .slot = extent.source_slot,
            .iovecs = scratch.scatterIovecs(),
            .file_offset = extent.file_offset,
            .blocks = blocks,
        };
        for (items) |item| try walkItem(item, landings, &scatter);
        try scatter.flush();
        std.debug.assert(scatter.file_offset == extent.file_offset + extent.len);
        return;
    }
    const bounce = try scratch.bounceBuffer(extent.len);
    var buffers = [_][]u8{bounce};
    try readSlot(loader, extent.source_slot, .{
        .iovecs = &buffers,
        .file_offset = extent.file_offset,
        .minimum_len = extent.minimum_len,
    });
    // Only the bytes the read delivers: past `minimum_len` the bounce
    // buffer holds an earlier extent's, which `place` must not take.
    var sink: CopySink = .{
        .bounce = bounce[0..extent.minimum_len],
        .file_offset = extent.file_offset,
        .blocks = blocks,
        .block_size = block_size,
    };
    for (items) |item| try copyItem(item, landings, &sink);
}

/// Hands `sink` every run of `item` as `place(.{ .source, .landing, .len })`,
/// in run order, cut where the destination's box changes
/// (`ShardGrid.runEnd`).
fn walkItem(item: Plan.Item, landings: []const u64, sink: anytype) !void {
    const table = landings[item.landing_start..][0..item.destination.grid.box_count];
    try walkRuns(item.lattice, item.window, &item.destination.grid, table, sink);
}

/// `walkItem` for the runs of `lattice` in `window`.
fn walkRuns(lattice: backend.Lattice, window: Plan.Window, grid: *const ShardGrid, table: []const u64, sink: anytype) !void {
    if (window.first >= window.end) return;
    var runs: backend.Lattice.Cursor = .init(lattice, .{ .first = window.first, .end = window.end });
    while (runs.next()) |run| {
        var at = @max(run.dst, window.clip_start);
        const stop = @min(run.dst + lattice.width, window.clip_end);
        var source = run.src + (at - run.dst);
        while (at < stop) {
            const piece_end = grid.runEnd(.{ .offset = at, .limit = stop });
            const box, const box_offset = grid.locate(at);
            try sink.place(.{
                .source = source,
                .landing = table[box] +% box_offset,
                .len = piece_end - at,
            });
            source += piece_end - at;
            at = piece_end;
        }
    }
}

/// `walkItem` from the bounce buffer, a stretch at a time where that pays:
/// a stretch of the destination landing in one piece, inside one run of
/// the grid and one block, has its whole runs copied by
/// `Lattice.copyRuns`, and only the runs its ends cut go one at a time. A
/// stretch costs a few bisections, so items with few runs per stretch (a
/// part of a few wide runs, a grid that cuts every row) are walked.
fn copyItem(item: Plan.Item, landings: []const u64, sink: *CopySink) !void {
    const lattice = item.lattice;
    const window = item.window;
    const grid = &item.destination.grid;
    if (lattice.dims.len == 0 or window.first >= window.end) return walkItem(item, landings, sink);
    const start = @max(window.clip_start, lattice.at(window.first).dst);
    const stop = @min(window.clip_end, lattice.at(window.end - 1).dst + lattice.width);
    if (start >= stop) return;
    const stretches = grid.runCount(.{ .start = start, .end = stop }) + (stop - start) / sink.block_size + 1;
    if (window.end - window.first < 16 * stretches) return walkItem(item, landings, sink);
    const table = landings[item.landing_start..][0..grid.box_count];
    const source = @intFromPtr(sink.bounce.ptr) -% @as(usize, @intCast(sink.file_offset));
    var at = start;
    while (at < stop) {
        const box, const box_offset = grid.locate(at);
        const landing: usize = @intCast(table[box] +% box_offset);
        const in_block = landing % sink.block_size;
        const stretch_end = @min(
            grid.runEnd(.{ .offset = at, .limit = stop }),
            at + (sink.block_size - in_block),
        );
        // The address logical offset zero would have, were the whole
        // destination laid out like this stretch.
        const destination = @intFromPtr(sink.blocks[landing / sink.block_size].ptr) + in_block -% @as(usize, @intCast(at));
        const touched = @max(window.first, lattice.firstEndingAfter(at));
        const whole = @max(window.first, lattice.firstStartingFrom(at));
        const whole_end = @min(window.end, lattice.firstEndingAfter(stretch_end));
        const touched_end = @min(window.end, lattice.firstStartingFrom(stretch_end));
        if (whole < whole_end) {
            try walkRuns(lattice, .{ .first = touched, .end = whole, .clip_start = at, .clip_end = stretch_end }, grid, table, sink);
            lattice.copyRuns(.{
                .first = whole,
                .end = whole_end,
                .source_base = source,
                .target_base = destination,
            });
            try walkRuns(lattice, .{ .first = whole_end, .end = touched_end, .clip_start = at, .clip_end = stretch_end }, grid, table, sink);
        } else {
            try walkRuns(lattice, .{ .first = touched, .end = touched_end, .clip_start = at, .clip_end = stretch_end }, grid, table, sink);
        }
        at = stretch_end;
    }
}

/// The ranges a `Scatter` gathers before it reads, as many as one direct
/// read takes.
const max_positional_iovecs: usize = if (@TypeOf(std.posix.IOV_MAX) == void) 64 else std.posix.IOV_MAX;

/// One landed run passed to a sink's `place` method.
const PlacedRun = struct {
    source: u64,
    landing: u64,
    len: u64,
};

/// A read scattered over memory ranges as they come, in file order and
/// back to back from `file_offset` of `slot`'s file: a range that continues
/// the previous one in memory merges with it, and one call reads at most
/// `iovecs.len` ranges. Fed destination ranges directly (`add`), or the runs
/// of a walk landing in `blocks` (`place`). Every byte read must exist: a
/// scattered read has no alignment padding.
const Scatter = struct {
    loader: *Loader,
    slot: *SourceSlot,
    iovecs: [][]u8,
    count: usize = 0,
    /// Bytes the pending ranges cover.
    pending: usize = 0,
    /// The file offset of the first byte not read yet.
    file_offset: u64,
    blocks: []const host_memory.Block = &.{},

    fn add(self: *Scatter, range: []u8) !void {
        if (self.count != 0) {
            const last = &self.iovecs[self.count - 1];
            if (last.ptr + last.len == range.ptr) {
                last.len += range.len;
                self.pending += range.len;
                return;
            }
        }
        if (self.count == self.iovecs.len) try self.flush();
        self.iovecs[self.count] = range;
        self.count += 1;
        self.pending += range.len;
    }

    /// A run's landing in the blocks, split at block boundaries.
    fn place(self: *Scatter, run: PlacedRun) !void {
        std.debug.assert(run.source == self.file_offset + self.pending);
        var at: usize = @intCast(run.landing);
        var rest: usize = @intCast(run.len);
        while (rest != 0) {
            const piece = blockPiece(self.blocks, .{ .block_size = self.loader.plan_config.block_size, .at = at, .len = rest });
            try self.add(piece);
            at += piece.len;
            rest -= piece.len;
        }
    }

    fn flush(self: *Scatter) !void {
        if (self.count == 0) return;
        try readSlot(self.loader, self.slot, .{
            .iovecs = self.iovecs[0..self.count],
            .file_offset = self.file_offset,
            .minimum_len = self.pending,
        });
        self.file_offset += self.pending;
        self.count = 0;
        self.pending = 0;
    }
};

/// Runs copied from a read in the bounce buffer, which starts at
/// `file_offset`.
const CopySink = struct {
    bounce: []const u8,
    file_offset: u64,
    blocks: []const host_memory.Block,
    block_size: usize,

    fn place(self: *CopySink, run: PlacedRun) !void {
        var at: usize = @intCast(run.landing);
        var rest = self.bounce[@intCast(run.source - self.file_offset)..][0..@intCast(run.len)];
        while (rest.len != 0) {
            const piece = blockPiece(self.blocks, .{ .block_size = self.block_size, .at = at, .len = rest.len });
            @memcpy(piece, rest[0..piece.len]);
            rest = rest[piece.len..];
            at += piece.len;
        }
    }
};

/// The bytes from offset `args.at` of `blocks` taken end to end,
/// `args.block_size` bytes each, up to `args.len` of them or the end of that
/// block.
fn blockPiece(blocks: []const host_memory.Block, args: struct {
    block_size: usize,
    at: usize,
    len: usize,
}) []u8 {
    const in_block = args.at % args.block_size;
    return blocks[args.at / args.block_size][in_block..][0..@min(args.len, args.block_size - in_block)];
}

/// The DMA stage, over the loader's pumps (`Loader.pumps`): workers queue a
/// request's transfers per device, a pump submits them under the device's
/// in-flight budget, and their callbacks release the request.
const Dma = struct {
    /// One DMA piece: `data`, in its request's slot, for `target` at
    /// `destination_offset`. The piece holds one of its request's
    /// references until its callback. Replicas share their source bytes:
    /// copying them to another CPU socket first was rejected on MI300X,
    /// where raw local and remote H2D both reached ~49-50 GiB/s per GPU
    /// while one CPU thread copied across sockets at 5-10 GiB/s.
    const Piece = struct {
        target: *DestinationState.Target,
        request: *ReadRequest,
        data: []const u8,
        destination_offset: usize,
    };

    /// Pieces ready for one device, submitted in arrival order so the
    /// oldest requests and submissions complete first. Owned by the
    /// device's `DevicePump.mutex`.
    const ReadyQueue = std.Deque(Piece);

    /// One device's submission state. Its pump runs on whichever thread
    /// finds work -- a worker after enqueueing, a ready callback after a
    /// completion -- one at a time per device (`pumping`), and shares
    /// nothing with the other devices' pumps. Per-device pumps load
    /// replicated DeepSeek on four GB300 in 4.68 s, against 5.41 s with one
    /// pump for every device, at unchanged pinned high-water. A dedicated
    /// task per device took 5.0-5.4 s with a wake per completion (a futex
    /// round trip per piece), or 4.4-5.1 s with half-budget wake hysteresis.
    const DevicePump = struct {
        mutex: std.Io.Mutex = .init,
        queue: ReadyQueue = .empty,
        /// In-flight DMA bytes and submissions; owned by `mutex`.
        active_bytes: usize = 0,
        active_pieces: usize = 0,
        /// True while one thread runs this device's pump; owned by `mutex`.
        /// One submitter per device is a correctness requirement:
        /// `Target.nextIsLast` flags a tensor's last piece in submission
        /// order.
        pumping: bool = false,
        /// Contexts whose callback fired, for the next pump or a batch's
        /// retirement to destroy, never the event's own callback: an
        /// intrusive stack through `EventContext.next_retired`, owned by
        /// `mutex`. Destroying an event from the next pump instead of at its
        /// batch's retirement bounds live PJRT events by the DMA width plus
        /// one pump batch rather than by a submission's transfer count;
        /// every shipped plugin accepted destruction outside the event's own
        /// callback (16,384 fired events on two B70, CUDA and ROCm alike).
        retired: ?*EventContext = null,

        /// Whether the next queued piece may go. The budget is in bytes,
        /// not submissions: `dma_calibration.depth` blocks, and a piece is
        /// one tensor's slice of a block, so a model of small tensors needs
        /// many more pieces in flight to keep the same bytes moving: eight
        /// average DeepSeek pieces occupy only ~18 MiB against the 128 MiB
        /// budget of 16 MiB blocks. The piece that crosses the budget is
        /// admitted: a device with room always has a piece in flight.
        fn hasRoom(self: *const DevicePump, budget_bytes: usize) bool {
            return self.active_bytes < budget_bytes and self.active_pieces < max_dma_pieces_per_device;
        }

        /// `mutex`. Destroys every retired event.
        fn destroyRetired(self: *DevicePump) void {
            while (self.retired) |ctx| {
                self.retired = ctx.next_retired;
                ctx.next_retired = null;
                ctx.destroyEvent();
            }
        }
    };

    const EventContext = struct {
        request: *ReadRequest,
        /// Null once destroyed: by a pump or a batch's retirement after its
        /// callback ran, or at once by a failed `onReady`.
        pjrt_event: ?*pjrt.Event,
        device_index: usize,
        /// Bytes this submission holds against the device's in-flight budget.
        len: usize,
        /// Awake-clock nanoseconds of the submission.
        submitted_ns: u64 = 0,
        /// Link of the device pump's `retired`; owned by that pump's mutex.
        next_retired: ?*EventContext = null,

        /// Pump mutex, unless no callback was registered. Destroys the
        /// event, once. The platform is reached through the request, and
        /// only when there is something to destroy: a context whose event
        /// is null never touches it.
        fn destroyEvent(self: *EventContext) void {
            if (self.pjrt_event) |event| event.deinit(self.request.loader.platform.pjrt_api);
            self.pjrt_event = null;
        }
    };

    fn lockAllPumps(loader: *Loader) void {
        for (loader.pumps) |*device_pump| device_pump.mutex.lockUncancelable(loader.io);
    }

    fn unlockAllPumps(loader: *Loader) void {
        var index = loader.pumps.len;
        while (index > 0) {
            index -= 1;
            loader.pumps[index].mutex.unlock(loader.io);
        }
    }

    /// Retires the contexts of a done batch from the awaiting task, after
    /// their callbacks fired, exactly as `pjrt.Event.await` does: drains
    /// every pump's `retired`, whichever batch its contexts belong to, and
    /// checks that every request completed. Runs with every pump locked so
    /// an `abortReady` still iterating queued entries or a pump draining its
    /// `retired` cannot race the free that follows.
    fn retireBatch(loader: *Loader, batch: *Batch) void {
        std.debug.assert(batch.done.isSet());
        lockAllPumps(loader);
        defer unlockAllPumps(loader);
        for (loader.pumps) |*device_pump| device_pump.destroyRetired();
        for (batch.plans.items) |plan| {
            for (plan.requests) |*request| std.debug.assert(request.pending.load(.acquire) == 0);
        }
    }

    /// Hands a context whose callback fired to its device's next pump. Under
    /// that pump's mutex, so the batch's retirement sees it before the batch
    /// is freed.
    fn retireEvent(loader: *Loader, ctx: *EventContext) void {
        const device_pump = &loader.pumps[ctx.device_index];
        device_pump.mutex.lockUncancelable(loader.io);
        ctx.next_retired = device_pump.retired;
        device_pump.retired = ctx;
        device_pump.mutex.unlock(loader.io);
    }

    /// Queues every piece of the request's job before pumping: queuing piece
    /// by piece costs roughly 69k-79k mutex and pump trips per DeepSeek load,
    /// which coalesced reads alone do not remove. A transfer reads `len`
    /// bytes from its `landing` of `blocks` taken end to end, inside one
    /// block, once for each of its writers: the devices the planner planned
    /// for (both come from the sharding's canonical device order).
    fn enqueue(request: *ReadRequest, blocks: []const host_memory.Block) !void {
        const loader = request.loader;
        const block_size = loader.plan_config.block_size;
        const transfers = request.plan.transfersOf(request.plan.jobs[request.index]);
        var counts: [Platform.MAX_NUM_DEVICES]usize = @splat(0);
        var pieces: usize = 0;
        for (transfers) |transfer| {
            const tensor = transfer.destination.state.readyValue().?;
            pieces += @popCount(transfer.writer_mask);
            var mask = transfer.writer_mask;
            while (mask != 0) {
                const writer_index: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                counts[tensor.targets[writer_index].device_index] += 1;
            }
        }
        const enqueued_ns = awakeNs(loader.io);
        // Every pump is held while the request's pieces land, and every
        // queue is reserved before any changes, so the request is either
        // fully queued or not queued at all.
        lockAllPumps(loader);
        {
            errdefer unlockAllPumps(loader);
            // A failure recorded before these locks may have drained the
            // queues already (`abortReady`), and nothing would complete what
            // this queued; one recorded after them drains it.
            if (loader.first_error.get()) |err| return err;
            for (loader.pumps, counts[0..loader.pumps.len]) |*device_pump, count| {
                try device_pump.queue.ensureUnusedCapacity(loader.allocator, count);
            }
        }
        // Every piece holds the request, and with it the slot, until its
        // callback.
        _ = request.pending.fetchAdd(pieces, .acq_rel);
        request.enqueued_ns = enqueued_ns;
        for (transfers) |transfer| {
            // The planner cut the transfers to the job's blocks.
            const data = blockPiece(blocks, .{ .block_size = block_size, .at = transfer.landing, .len = transfer.len });
            std.debug.assert(data.len == transfer.len);
            const tensor = transfer.destination.state.readyValue().?;
            var mask = transfer.writer_mask;
            while (mask != 0) {
                const writer_index: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                const target = &tensor.targets[writer_index];
                loader.pumps[target.device_index].queue.pushBackAssumeCapacity(.{
                    .target = target,
                    .request = request,
                    .data = data,
                    .destination_offset = transfer.destination_offset,
                });
            }
        }
        unlockAllPumps(loader);
        // Rotate the starting device across requests and slots so multi-device
        // replicated jobs do not systematically pump device 0 first.
        const pump_count = loader.pumps.len;
        const start = (request.index +% request.slot) % pump_count;
        for (0..pump_count) |offset| {
            const device_index = (start + offset) % pump_count;
            if (counts[device_index] != 0) requestPump(loader, device_index);
        }
    }

    /// Runs the device's pump on this thread unless one is already running.
    fn requestPump(loader: *Loader, device_index: usize) void {
        const device_pump = &loader.pumps[device_index];
        device_pump.mutex.lockUncancelable(loader.io);
        if (device_pump.pumping or loader.first_error.get() != null) {
            device_pump.mutex.unlock(loader.io);
            return;
        }
        device_pump.pumping = true;
        device_pump.mutex.unlock(loader.io);
        pump(loader, device_index);
    }

    /// Submits from the device's queue, in arrival order, until the device
    /// has no room or nothing is queued. Any queued piece can go: nothing
    /// waits for another piece. Exactly one pump runs per device at a time,
    /// see `DevicePump.pumping`.
    fn pump(loader: *Loader, device_index: usize) void {
        const device_pump = &loader.pumps[device_index];
        while (true) {
            var selected: ?Piece = null;
            device_pump.mutex.lockUncancelable(loader.io);
            device_pump.destroyRetired();
            if (loader.first_error.get() == null) {
                if (!device_pump.hasRoom(loader.dma_budget_bytes)) {
                    _ = loader.metrics.pump_stops_full.fetchAdd(1, .monotonic);
                } else if (device_pump.queue.popFront()) |piece| {
                    device_pump.active_bytes += piece.data.len;
                    device_pump.active_pieces += 1;
                    selected = piece;
                } else {
                    _ = loader.metrics.pump_stops_empty.fetchAdd(1, .monotonic);
                }
            }
            if (selected == null) device_pump.pumping = false;
            device_pump.mutex.unlock(loader.io);
            if (selected) |piece| submitOne(loader, piece) else return;
        }
    }

    fn submitOne(loader: *Loader, piece: Piece) void {
        const device_index = piece.target.device_index;
        const len = piece.data.len;
        submitTransfer(loader, piece) catch |err| {
            loader.recordError(err, "submit DMA transfer: device={d}, destination_offset={d}, bytes={d}", .{ device_index, piece.destination_offset, len });
            finishPiece(loader, device_index, len, null, piece.request);
        };
    }

    fn submitTransfer(loader: *Loader, piece: Piece) !void {
        const api = loader.platform.pjrt_api;
        const target = piece.target;
        const is_last = target.nextIsLast(piece.data.len);
        const submit_started = awakeNs(loader.io);
        const event = try target.manager.transferData(
            api,
            0,
            piece.data,
            @intCast(piece.destination_offset),
            is_last,
        );
        target.noteSubmitted(piece.data.len);

        // The plan holds one event slot per planned submission; the batch
        // owns it.
        const plan = piece.request.plan;
        const event_index = plan.events_used.fetchAdd(1, .monotonic);
        std.debug.assert(event_index < plan.events.len);
        const ctx = &plan.events[event_index];
        ctx.* = .{
            .request = piece.request,
            .pjrt_event = event,
            .device_index = target.device_index,
            .len = piece.data.len,
            .submitted_ns = submit_started,
        };

        _ = loader.metrics.dma_submissions.fetchAdd(1, .monotonic);
        event.onReady(api, EventContext, struct {
            fn call(err: ?*pjrt.Error, ctx_: *EventContext) void {
                const request = ctx_.request;
                const loader_ = request.loader;
                const api_ = loader_.platform.pjrt_api;
                const device_index = ctx_.device_index;
                const len = ctx_.len;
                _ = loader_.metrics.dma_piece_ns.fetchAdd(awakeNs(loader_.io) -| ctx_.submitted_ns, .monotonic);
                // The shipped plugins resolve this event without an error
                // whatever happened to the copy (the C API wrapper sets the
                // promise with an OK status); kept for a plugin that reports.
                // The callback owns the error.
                if (err) |pjrt_error| {
                    loader_.recordError(pjrt_error.getCode(api_).toApiError(), "complete DMA transfer: device={d}, bytes={d}, message={s}", .{ device_index, len, pjrt_error.getMessage(api_) });
                    pjrt_error.deinit(api_);
                }
                finishPiece(loader_, device_index, len, ctx_, request);
            }
        }.call, ctx) catch |err| {
            event.awaitRaw(api) catch {};
            ctx.destroyEvent();
            return err;
        };
        _ = loader.metrics.dma_submit_ns.fetchAdd(awakeNs(loader.io) -| submit_started, .monotonic);
    }

    /// Ends a submitted piece: frees its room, which may pump on this thread;
    /// then retires a fired context, after that pump, so its event is never
    /// destroyed inside its own callback; then releases the request last,
    /// since that release may complete and free the batch.
    fn finishPiece(loader: *Loader, device_index: usize, len: usize, fired: ?*EventContext, request: *ReadRequest) void {
        eventCompleted(loader, device_index, len);
        if (fired) |ctx| retireEvent(loader, ctx);
        request.release();
    }

    fn eventCompleted(loader: *Loader, device_index: usize, len: usize) void {
        const device_pump = &loader.pumps[device_index];
        device_pump.mutex.lockUncancelable(loader.io);
        std.debug.assert(device_pump.active_bytes >= len);
        std.debug.assert(device_pump.active_pieces > 0);
        device_pump.active_bytes -= len;
        device_pump.active_pieces -= 1;
        device_pump.mutex.unlock(loader.io);
        // A ready callback can be the first place an asynchronous PJRT error
        // becomes visible. Once outside the pump lock, retire every queued
        // piece so request lifecycles cannot wait forever on entries that
        // the failed pumps will no longer submit.
        if (loader.first_error.get() != null)
            abortReady(loader)
        else
            requestPump(loader, device_index);
    }

    /// Force-completes every queued piece, one device at a time. A
    /// completion here may finish its batch, but a batch still has an entry
    /// queued until its last one is popped, and it is retired with every
    /// pump locked, so no queued entry is touched after its request ends.
    fn abortReady(loader: *Loader) void {
        for (loader.pumps) |*device_pump| {
            device_pump.mutex.lockUncancelable(loader.io);
            while (device_pump.queue.popFront()) |piece| {
                piece.request.release();
            }
            device_pump.mutex.unlock(loader.io);
        }
    }
};

const DestinationState = struct {
    /// One destination buffer of a tensor. PJRT makes the buffer ready once
    /// every transfer submitted to it has completed and one of them carried
    /// the last-transfer flag, whatever their completion order: the flag
    /// only closes the buffer to further calls. The pump, the only
    /// submitter, therefore flags the submission that completes the
    /// placement's bytes, and no piece ever waits for another one.
    /// Flagging the highest-offset piece instead makes a tail wait for its
    /// prefixes, which can deadlock a sharded multi-device load: tails can
    /// hold every lifecycle credit while their prefixes stay unclaimed,
    /// whatever the pinned memory. This follows XLA's
    /// CommonAsyncHostToDeviceTransferManager: readiness requires zero
    /// in-flight transfers and a last-call flag, not destination-offset order.
    const Target = struct {
        manager: *pjrt.AsyncHostToDeviceTransferManager,
        device_index: usize,
        /// Bytes of the placement on this device. The pieces partition them:
        /// those of every part, from whichever file and plan, and of the
        /// zero fill.
        total: usize,
        /// Owned by the pump; read by the awaiting task once the batch is
        /// done and nothing submits any more.
        submitted_bytes: usize = 0,

        /// Whether a submission of `len` bytes closes the buffer.
        fn nextIsLast(self: *const Target, len: usize) bool {
            std.debug.assert(len != 0 and self.submitted_bytes + len <= self.total);
            return self.submitted_bytes + len == self.total;
        }

        fn noteSubmitted(self: *Target, len: usize) void {
            std.debug.assert(self.submitted_bytes + len <= self.total);
            self.submitted_bytes += len;
        }

        /// Every byte went out, so the last-transfer flag did too.
        fn fullySubmitted(self: *const Target) bool {
            return self.submitted_bytes == self.total;
        }
    };

    /// A DMA destination's transfer targets, one per device in canonical
    /// order; empty for a host-resident one.
    targets: []Target = &.{},
    /// A host-resident destination's shards in host memory, which workers
    /// write in place, one per device in canonical order; empty for a DMA
    /// one. The devices of one box share theirs (`initHost`).
    host: [][*]u8 = &.{},

    /// Creates the destination's buffers and writes the output shell: for a
    /// DMA destination, the device buffers and transfer managers, one per
    /// device of its grid in canonical order; for a host-resident one, the
    /// buffers workers write (`initHost`). Runs once per destination
    /// (`LazyOnce`), however many parts feed it, on the allocation task or
    /// the worker that first reads or fills for it, which also counts the
    /// allocation once. A host destination (`Memory.isHost`) is created in
    /// each device's pinned host memory space and takes no device memory,
    /// so it is not counted in `allocated_bytes`.
    fn init(direct: *Loader, destination: *const Destination) StateInitError!DestinationState {
        if (destination.memory.isHost()) return initHost(direct, destination);
        const allocator = direct.allocator;
        const platform = direct.platform;
        const grid = &destination.grid;
        const targets = try allocator.alloc(Target, grid.devices.len);
        errdefer allocator.free(targets);

        var pjrt_buffers: Buffer.Shards = .empty;
        var initialized: usize = 0;
        errdefer {
            for (targets[0..initialized]) |target| target.manager.deinit(platform.pjrt_api);
            for (pjrt_buffers.constSlice()) |buffer| buffer.deinit(platform.pjrt_api);
        }

        const shape_spec: pjrt.ShapeSpec = .init(
            grid.local.dims(),
            pjrtx.bufferTypeFromDtype(grid.local.dtype()),
        );
        for (grid.devices, 0..) |device, i| {
            const memory = platform.devices[device.id].memory(.default).?;
            const manager = try platform.pjrt_client.createBuffersForAsyncHostToDevice(platform.pjrt_api, .{
                .shape_specs = &.{shape_spec},
                .memory = memory.pjrt_memory,
            });
            errdefer manager.deinit(platform.pjrt_api);
            const pjrt_buffer = try manager.retrieveBuffer(platform.pjrt_api, 0);
            targets[i] = .{
                .manager = manager,
                .device_index = device.id,
                .total = grid.local.byteSize(),
            };
            initialized += 1;
            pjrt_buffers.appendAssumeCapacity(pjrt_buffer);
        }
        for (targets) |target| {
            _ = direct.allocated_bytes[target.device_index].fetchAdd(target.total, .monotonic);
        }

        destination.output.* = .fromPjrtBuffers(platform, destination.shape, pjrt_buffers.constSlice());
        return .{ .targets = targets };
    }

    /// Creates a host-resident destination's buffers, one per device of its
    /// grid in canonical order, each in that device's pinned host memory
    /// space, and reads their host pointers for the workers. The devices
    /// holding one box (`ShardGrid.writers`) share one allocation: every
    /// device's shard is a view of it, and the allocation lives until the
    /// last view is gone (`buffer.SharedHostAllocation`). A transfer is then
    /// written once, through its first writer's shard (`hostLanding`). A
    /// `host_mapped` shard is always such a view, on the device's default
    /// memory space, so kernels read the allocation in place. Every direct
    /// target lets a host allocation of one device back a view on another,
    /// for transfers and kernels alike: CPU, CUDA and ROCm allocate portable
    /// pinned memory (`Buffer.HostAccessible.init`), and on oneAPI four B70
    /// gather from an allocation made in the first one's host memory space,
    /// and read it back. A target that could not would need a copy per
    /// device.
    /// The buffers are complete before any worker writes them, so they
    /// report ready from the start; the front end hands them out only once
    /// the batch is done.
    fn initHost(direct: *Loader, destination: *const Destination) StateInitError!DestinationState {
        const allocator = direct.allocator;
        const platform = direct.platform;
        const api = platform.pjrt_api;
        const grid = &destination.grid;
        const shard_count = grid.devices.len;
        std.debug.assert(shard_count <= Platform.MAX_NUM_DEVICES);
        const shards = try allocator.alloc([*]u8, shard_count);
        errdefer allocator.free(shards);
        const dims = grid.local.dims();
        const element_type = pjrtx.bufferTypeFromDtype(grid.local.dtype());
        const layout = platform.defaultMemoryLayout(dims, grid.local.dtype());

        // The writers of each device's box; the first of them creates the
        // allocation the others view.
        var box_writers: [Platform.MAX_NUM_DEVICES]u64 = undefined;
        for (grid.writers[0..grid.box_count]) |writers| {
            var mask = writers;
            while (mask != 0) : (mask &= mask - 1) box_writers[@ctz(mask)] = writers;
        }

        // Creation holds a reference to every shared allocation and its
        // views one each. Declared before the buffers' cleanup, so a failure
        // destroys the views first and this frees the owners.
        var shared: [Platform.MAX_NUM_DEVICES]?*SharedHostAllocation = @splat(null);
        defer for (shared[0..shard_count]) |allocation| if (allocation) |a| a.release();
        var pjrt_buffers: Buffer.Shards = .empty;
        errdefer for (pjrt_buffers.constSlice()) |buffer| buffer.deinit(api);
        for (grid.devices, shards, 0..) |device, *shard, index| {
            // The front end only submits host kinds when every device has
            // a pinned host space (`Backend.supportsMemory`).
            const host = platform.devices[device.id].memory(.host_pinned).?.pjrt_memory;
            if (grid.replicas() > 1 or destination.memory == .host_mapped) {
                const first: usize = @ctz(box_writers[index]);
                if (first == index) shared[index] = try .create(direct.io, platform, .{
                    .dims = dims,
                    .element_type = element_type,
                    .layout = layout,
                    .memory = host,
                });
                const allocation = shared[first].?;
                const space = platform.devices[device.id].memory(destination.memory.space()).?.pjrt_memory;
                pjrt_buffers.appendAssumeCapacity(try allocation.view(platform, .{
                    .dims = dims,
                    .element_type = element_type,
                    .layout = layout,
                    .memory = space,
                }));
                shard.* = allocation.data;
            } else {
                const buffer = try buffer_mod.createHostBuffer(direct.io, platform, .{
                    .dims = dims,
                    .element_type = element_type,
                    .layout = layout,
                    .memory = host,
                });
                pjrt_buffers.appendAssumeCapacity(buffer);
                shard.* = @ptrCast(try buffer.opaqueDeviceMemoryDataPointer(api));
            }
        }

        destination.output.* = .fromPjrtBuffers(platform, destination.shape, pjrt_buffers.constSlice());
        return .{ .host = shards };
    }

    fn deinit(self: *DestinationState, allocator: std.mem.Allocator, api: *const pjrt.Api) void {
        for (self.targets) |target| target.manager.deinit(api);
        allocator.free(self.targets);
        allocator.free(self.host);
    }

    /// Where a host transfer's bytes go: the allocation its writers, the
    /// devices of one box, share. Writing it once writes every one of them.
    fn hostLanding(self: *const DestinationState, transfer: Plan.Transfer) []u8 {
        const first: usize = @ctz(transfer.writer_mask);
        std.debug.assert(first < self.host.len);
        return self.host[first][transfer.destination_offset..][0..transfer.len];
    }
};

/// The lifecycle credits: one per request the pre-grown pinned set holds,
/// each a fixed slot of `blocks_per_slot` blocks. A worker takes a credit
/// before claiming a job, and the request gives it back with its last
/// reference: after its last DMA callback, or at the end of a host job. Only
/// the holder reads into, lands in and transfers from its slot's blocks, so
/// the credits are the one bound on pinned memory in use. A block whose
/// pieces are done stays with its request until the request ends; nobody
/// else could use it anyway, since every credit owns a whole slot.
const Credits = struct {
    /// Every slot's blocks, slot `s` at `blocks[s * blocks_per_slot ..]`;
    /// a tail shorter than a slot is left unused.
    blocks: []const host_memory.Block,
    blocks_per_slot: usize,
    /// Free slots, a stack of indices; owned by `mutex`.
    free: []u32,
    free_len: usize,
    /// The most slots held at once.
    high_water: usize = 0,
    mutex: std.Io.Mutex = .init,
    /// Waiters for a slot; one release wakes one of them.
    condition: std.Io.Condition = .init,

    fn init(allocator: std.mem.Allocator, blocks: []const host_memory.Block, blocks_per_slot: usize) std.mem.Allocator.Error!Credits {
        std.debug.assert(blocks_per_slot != 0);
        const free = try allocator.alloc(u32, blocks.len / blocks_per_slot);
        errdefer allocator.free(free);
        // Slot 0 first.
        for (free, 0..) |*slot, index| slot.* = @intCast(free.len - 1 - index);
        return .{ .blocks = blocks, .blocks_per_slot = blocks_per_slot, .free = free, .free_len = free.len };
    }

    fn deinit(self: *Credits, allocator: std.mem.Allocator) void {
        std.debug.assert(self.free_len == self.free.len);
        allocator.free(self.free);
    }

    fn count(self: *const Credits) usize {
        return self.free.len;
    }

    /// Waits for a free slot. Requests in flight give theirs back even after
    /// a failure, so a waiter always gets one.
    fn acquire(self: *Credits, io: std.Io) u32 {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        while (self.free_len == 0) {
            self.condition.waitUncancelable(io, &self.mutex);
        }
        self.free_len -= 1;
        self.high_water = @max(self.high_water, self.free.len - self.free_len);
        return self.free[self.free_len];
    }

    fn release(self: *Credits, io: std.Io, slot: u32) void {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        std.debug.assert(self.free_len < self.free.len);
        self.free[self.free_len] = slot;
        self.free_len += 1;
        // One release frees one slot: waking every waiter here would be a
        // thundering herd.
        self.condition.signal(io);
    }

    fn slotBlocks(self: *const Credits, slot: u32) []const host_memory.Block {
        return self.blocks[slot * self.blocks_per_slot ..][0..self.blocks_per_slot];
    }

    fn inUse(self: *Credits, io: std.Io) usize {
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        return self.free.len - self.free_len;
    }
};

/// The debug summary's counters (`Loader.logSummary`): read only by logs;
/// nothing here decides.
const Metrics = struct {
    read_operations: std.atomic.Value(u64) = .init(0),
    read_bytes: std.atomic.Value(u64) = .init(0),
    dma_submissions: std.atomic.Value(u64) = .init(0),
    /// Time workers spend waiting for a lifecycle credit and inside the
    /// source read, summed over requests: waits above the read time mean the
    /// load is DMA-completion bound.
    credit_wait_ns: std.atomic.Value(u64) = .init(0),
    read_ns: std.atomic.Value(u64) = .init(0),
    /// From a request's enqueue to its last DMA callback: how long the DMA
    /// stage holds a lifecycle credit and pinned blocks per request.
    dma_stage_ns: std.atomic.Value(u64) = .init(0),
    /// Inside `submitTransfer` (the PJRT call and the callback registration)
    /// and from a submission to its ready callback, summed over submissions.
    dma_submit_ns: std.atomic.Value(u64) = .init(0),
    dma_piece_ns: std.atomic.Value(u64) = .init(0),
    /// Why a device pump stopped: nothing queued, or no room under the
    /// device's budget. A pump that mostly stops empty is starved by the
    /// reads; one that mostly stops full is waiting on the engine.
    pump_stops_empty: std.atomic.Value(u64) = .init(0),
    pump_stops_full: std.atomic.Value(u64) = .init(0),
    /// Inside `ensureState` for a claimed job's destinations: the first
    /// worker to touch a tensor creates its PJRT buffers and transfer
    /// managers there, and the other workers of the same tensor wait for it;
    /// a host job waits there for the allocation task.
    tensor_init_ns: std.atomic.Value(u64) = .init(0),
    /// The allocation task's time creating host-resident destinations ahead
    /// of their reads, summed over batches.
    ahead_init_ns: std.atomic.Value(u64) = .init(0),
};

fn secondsBetween(from: std.Io.Timestamp, to: std.Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(from.durationTo(to).nanoseconds)) / std.time.ns_per_s;
}

/// Mean milliseconds per unit of a summed duration (zero units: the total).
fn millisecondsPer(total_ns: u64, units: u64) f64 {
    return @as(f64, @floatFromInt(total_ns)) / std.time.ns_per_ms / @as(f64, @floatFromInt(@max(units, 1)));
}

fn awakeNs(io: std.Io) u64 {
    const now: std.Io.Timestamp = .now(io, .awake);
    return @intCast(@max(now.nanoseconds, 1));
}

/// Polls `predicate(context)` up to `timeout_ms` before failing the test.
fn expectParked(
    io: std.Io,
    context: anytype,
    comptime predicate: fn (@TypeOf(context)) bool,
    timeout_ms: i64,
) !void {
    const deadline = std.Io.Timestamp.now(io, .awake).addDuration(.fromMilliseconds(timeout_ms));
    while (!predicate(context)) {
        if (std.Io.Timestamp.now(io, .awake).nanoseconds >= deadline.nanoseconds) {
            return error.TestUnexpectedResult;
        }
        try io.sleep(.fromMilliseconds(1), .awake);
    }
}

/// Writes `contents` to a new file `name` in `dir` and returns its real
/// path, in `path_buffer`.
fn writeTestFile(dir: std.Io.Dir, io: std.Io, name: []const u8, contents: []const u8, path_buffer: []u8) ![]const u8 {
    const file = try dir.createFile(io, name, .{ .read = true });
    defer file.close(io);
    try file.writePositionalAll(io, contents, 0);
    return path_buffer[0..try file.realPath(io, path_buffer)];
}

// Planner tests.

/// Every file read at `alignment`, none opened to ask.
fn fixedReads(alignment: usize) Planner.Reads {
    return .{ .io = undefined, .vfs = null, .policy = .off, .alignment = alignment };
}

/// What a loader's `Planner.Reads` predicts for `checkpoint` under `policy`.
fn testPrediction(io: std.Io, policy: VFS.DirectIo, checkpoint: ?[]const u8) !Planner.Reads.Prediction {
    var reads: Planner.Reads = .init(io, policy);
    defer reads.deinit(std.testing.allocator);
    return reads.predict(std.testing.allocator, checkpoint);
}

/// `Planner.preparePlan` with every file read at `alignment`, kept in
/// `plan_arena`; the testing allocator checks the cut for leaks.
fn prepareTestPlan(plan_arena: *std.heap.ArenaAllocator, parts: []Part, order: []const usize, config: Planner.Config, alignment: usize) !*Plan {
    return Planner.preparePlan(std.testing.allocator, plan_arena, parts, order, config, fixedReads(alignment));
}

/// One plain destination per source, as `createDestinations` builds them
/// for whole-tensor specs, without device state: for planner tests.
fn initPlainParts(
    platform: *const Platform,
    sources: []safetensors.Tensor,
    slots: []const *SourceSlot,
    outputs: []Buffer,
    destinations: []Destination,
    parts: []Part,
) void {
    for (sources, slots, outputs, destinations, parts) |*source, slot, *output, *destination, *part| {
        part.* = .{
            .source = source,
            .source_slot = slot,
            .destination = destination,
            .lattice = .{ .width = source.byteSize() },
        };
        destination.* = .{
            .shape = source.shape,
            .grid = .init(platform, source.shape),
            .memory = .default,
            .output = output,
            .parts = @as(*[1]Part, part),
            .gathered = false,
            .unread_bytes = .init(source.byteSize()),
            .progress = .none,
        };
    }
}

/// Claims out and frees an open batch that a test only inspected; it must
/// be the only queued batch.
fn discardTestBatch(scheduler: *Scheduler, batch: *Batch) void {
    const io = std.testing.io;
    var claimed: usize = 0;
    while (scheduler.claim(io)) |claim| {
        std.debug.assert(claim.plan.batch == batch);
        claimed += 1;
    }
    batch.releaseUnits(1 + claimed);
    std.debug.assert(batch.done.isSet());
    batch.destroy();
}

test "the planner opens only local files to ask about direct I/O" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const contents: [2 * 4096]u8 = @splat(7);
    var path_buffer: [1024]u8 = undefined;
    const path = try writeTestFile(tmp.dir, io, "drafter.bin", &contents, &path_buffer);
    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    // A scheme whose files the plain io cannot open: asking would fail.
    try vfs.registerBackend("remote", .{ .io = io, .read_hints = .remote });
    const vfs_io = vfs.io();
    const reads: Planner.Reads = .{ .io = vfs_io, .vfs = &vfs, .policy = .on, .alignment = 4096 };
    try std.testing.expectEqual(@as(usize, 0), reads.boundOf("remote://bucket/model.safetensors"));
    try std.testing.expectEqual(@as(usize, 4096), reads.boundOf(path));

    // A remote file is read exact, without an open on the planner.
    var remote: SourceSlot = .{ .uri = "remote://bucket/model.safetensors" };
    defer remote.deinit(vfs_io);
    try std.testing.expectEqual(@as(usize, 0), try reads.alignmentOf(&remote));
    try std.testing.expect(remote.file.readyValue() == null);

    // A local file beside it is opened and asked, whatever the checkpoint:
    // direct where the filesystem allows it.
    var local: SourceSlot = .{ .uri = path };
    defer local.deinit(vfs_io);
    const alignment = try reads.alignmentOf(&local);
    const file = local.file.readyValue().?.*;
    try std.testing.expectEqual(@as(usize, if (vfs.useDirectIo(file, .on)) 4096 else 0), alignment);
}

test "the checkpoint's reads are predicted as the VFS will decide the files its registry reads" {
    if (VFS.direct_io_alignment == 0) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const long: [2 * VFS.direct_io_alignment + 100]u8 = @splat(7);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.safetensors", .data = &long });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.safetensors", .data = &long });
    try tmp.dir.writeFile(io, .{ .sub_path = "c.safetensors", .data = long[0..100] });
    // The index lists a, b, c and a symlink to a; the registry does not
    // read the consolidated file beside them (Mistral's format). The files
    // hold no header: none is read.
    try tmp.dir.symLink(io, "a.safetensors", "alias.safetensors", .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"x\":\"a.safetensors\",\"y\":\"b.safetensors\",\"z\":\"c.safetensors\",\"w\":\"alias.safetensors\"}}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "consolidated.safetensors", .data = &long });
    // A snapshot whose file links into blobs, as a Hugging Face cache's do.
    const blob: [8 * 1024]u8 = @splat(9);
    try tmp.dir.createDir(io, "blobs", .default_dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "blobs/x", .data = &blob });
    try tmp.dir.createDir(io, "snapshot", .default_dir);
    try tmp.dir.symLink(io, "../blobs/x", "snapshot/model.safetensors", .{});
    var root_buffer: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buffer[0..try tmp.dir.realPath(io, &root_buffer)];
    var path_buffer: [std.fs.max_path_bytes + 64]u8 = undefined;

    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    // A remote scheme: nothing is predicted for a checkpoint there.
    try vfs.registerBackend("remote", .{ .io = io, .read_hints = .remote });
    const vfs_io = vfs.io();

    // The listed files as fresh handles decide them under `on`: c, shorter
    // than a unit, never direct.
    var expected: Planner.Reads.Prediction = .{};
    const dir = try std.Io.Dir.openDir(.cwd(), vfs_io, root, .{});
    defer dir.close(vfs_io);
    for ([_][]const u8{ "a.safetensors", "b.safetensors", "c.safetensors" }) |name| {
        const file = try dir.openFile(vfs_io, name, .{});
        defer file.close(vfs_io);
        const size = (try file.stat(vfs_io)).size;
        expected.files += 1;
        expected.bytes += size;
        if (vfs.useDirectIo(file, .on)) expected.direct_bytes += size;
    }
    try std.testing.expectEqual(@as(u64, 2 * long.len + 100), expected.bytes);

    var on_reads: Planner.Reads = .init(vfs_io, .on);
    defer on_reads.deinit(allocator);
    // The symlink is predicted once, with a.
    try std.testing.expectEqual(expected, try on_reads.predict(allocator, root));
    // Each answer is kept by the file's real path, none for the
    // consolidated file. Under `on` each keeps `on`, c too: planning
    // decides it, and it reads buffered.
    try std.testing.expectEqual(@as(usize, 3), on_reads.predicted.count());
    try std.testing.expectEqual(VFS.DirectIo.on, on_reads.predicted.get(try std.fmt.bufPrint(&path_buffer, "{s}/c.safetensors", .{root})).?);
    try std.testing.expectEqual(expected, try testPrediction(vfs_io, .on, try std.fmt.bufPrint(&path_buffer, "{s}/model.safetensors.index.json", .{root})));
    const one = try testPrediction(vfs_io, .on, try std.fmt.bufPrint(&path_buffer, "{s}/a.safetensors", .{root}));
    try std.testing.expectEqual(@as(usize, 1), one.files);
    try std.testing.expectEqual(@as(u64, long.len), one.bytes);
    const snapshot = try testPrediction(vfs_io, .on, try std.fmt.bufPrint(&path_buffer, "{s}/snapshot", .{root}));
    try std.testing.expectEqual(@as(usize, 1), snapshot.files);
    try std.testing.expectEqual(@as(u64, blob.len), snapshot.bytes);

    // Just written, so cached: none reads direct under `auto`, and each is
    // kept as buffered.
    var auto_reads: Planner.Reads = .init(vfs_io, .auto);
    defer auto_reads.deinit(allocator);
    const cached = try auto_reads.predict(allocator, root);
    try std.testing.expectEqual(@as(usize, 3), cached.files);
    try std.testing.expectEqual(@as(u64, 0), cached.direct_bytes);
    var answers = auto_reads.predicted.valueIterator();
    while (answers.next()) |answer| try std.testing.expectEqual(VFS.DirectIo.off, answer.*);

    // Nothing to predict: no direct I/O, no VFS, a remote or no checkpoint,
    // or none there.
    const nothing = [_]Planner.Reads.Prediction{
        try testPrediction(vfs_io, .off, root),
        try testPrediction(io, .on, root),
        try testPrediction(vfs_io, .on, "remote://bucket/model"),
        try testPrediction(vfs_io, .on, null),
        try testPrediction(vfs_io, .on, try std.fmt.bufPrint(&path_buffer, "{s}/missing", .{root})),
        try testPrediction(vfs_io, .on, try std.fmt.bufPrint(&path_buffer, "{s}/blobs", .{root})),
    };
    for (nothing) |prediction| try std.testing.expectEqual(@as(usize, 0), prediction.files);
}

test "a file predicted to read direct is planned direct, though the prediction's sample cached it" {
    if (comptime VFS.direct_io_alignment == 0) return error.SkipZigTest;
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // A snapshot whose file links into blobs, as a Hugging Face cache's
    // does. 64 KiB: every page of it is sampled, on 4 KiB pages too.
    const data: [64 * 1024]u8 = @splat(7);
    const blobs = try tmp.dir.createDirPathOpen(io, "blobs", .{});
    defer blobs.close(io);
    try testing.writeSafetensorsFile(allocator, io, blobs, "x", &.{
        .{ .name = "w", .dtype = "U8", .dims = &.{data.len}, .bytes = &data },
    });
    try tmp.dir.createDir(io, "snapshot", .default_dir);
    try tmp.dir.symLink(io, "../blobs/x", "snapshot/model.safetensors", .{});
    var root_buffer: [std.fs.max_path_bytes]u8 = undefined;
    const root = root_buffer[0..try tmp.dir.realPath(io, &root_buffer)];
    var path_buffer: [std.fs.max_path_bytes + 16]u8 = undefined;
    const checkpoint = try std.fmt.bufPrint(&path_buffer, "{s}/snapshot", .{root});

    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    const vfs_io = vfs.io();
    // The planner's slot takes the registry's name for the file: the blob.
    var registry: safetensors.TensorRegistry = try .fromPath(allocator, vfs_io, checkpoint);
    defer registry.deinit();
    const uri = registry.tensors.get("w").?.file_uri;
    {
        const file = try blobs.openFile(io, "x", .{});
        defer file.close(io);
        try file.sync(io);
        _ = std.os.linux.fadvise(file.handle, 0, 0, std.os.linux.POSIX_FADV.DONTNEED);
    }

    var reads: Planner.Reads = .init(vfs_io, .auto);
    defer reads.deinit(allocator);
    const predicted = try reads.predict(allocator, checkpoint);
    // A filesystem that kept the file cached (tmpfs) or refuses direct
    // reads says nothing here.
    if (predicted.direct_bytes == 0) return error.SkipZigTest;
    // Once the sample's reads landed, a probe of its own finds the file
    // cached (a kernel that queues no read for a missed sample shows
    // nothing).
    try io.sleep(.fromMilliseconds(250), .awake);
    {
        const file = try std.Io.Dir.openFile(.cwd(), vfs_io, uri, .{ .mode = .read_only });
        defer file.close(vfs_io);
        if (vfs.useDirectIo(file, .auto)) return error.SkipZigTest;
    }

    // Planning reads it as predicted: direct, the handle decided so.
    var slot: SourceSlot = .{ .uri = uri };
    defer slot.deinit(vfs_io);
    try std.testing.expectEqual(reads.alignment, try reads.alignmentOf(&slot));
    try std.testing.expect(vfs.useDirectIo(slot.file.readyValue().?.*, .auto));
}

test "arenas are placed for direct reads from four fifths of the checkpoint's bytes" {
    const Case = struct { direct_bytes: u64, bytes: u64, direct: bool };
    const cases = [_]Case{
        .{ .direct_bytes = 0, .bytes = 0, .direct = false },
        .{ .direct_bytes = 4, .bytes = 5, .direct = true },
        .{ .direct_bytes = 79, .bytes = 100, .direct = false },
        .{ .direct_bytes = 80, .bytes = 100, .direct = true },
        .{ .direct_bytes = 0, .bytes = 100, .direct = false },
    };
    for (cases) |case| {
        const prediction: Planner.Reads.Prediction = .{ .bytes = case.bytes, .direct_bytes = case.direct_bytes };
        try std.testing.expectEqual(case.direct, prediction.direct());
    }
}

test "a strided part whose source runs are not back to back counts its whole source range" {
    // [32, 16] u8 at a file offset off a 64-byte alignment.
    const source: safetensors.Tensor = .{ .file_uri = "wide.bin", .name = "wide", .shape = .init(.{ 32, 16 }, .u8), .offset = 100 };
    const config: Planner.Config = .{ .block_size = 256, .request_size = 512 };
    // Transposed, 512 runs of one byte: every job reads all 512 bytes,
    // 576 widened to the alignment.
    const transposed: LoadPart = .{ .source = &source, .lattice = .{ .width = 1, .dims = &.{
        .{ .count = 16, .src_stride = 1, .dst_stride = 32 },
        .{ .count = 32, .src_stride = 16, .dst_stride = 1 },
    } } };
    try std.testing.expectEqual(@as(backend.Backend.StridedRead, .{ .read = 512, .limit = 512 }), Planner.stridedRead(config, fixedReads(0), transposed));
    try std.testing.expectEqual(576, Planner.stridedRead(config, fixedReads(64), transposed).read);
    // A bigger block calibration picked does not raise the limit past the
    // smallest one's request.
    const bigger_block: Planner.Config = .{ .block_size = 1024, .request_size = 1024, .gather_limit = 512 };
    try std.testing.expectEqual(512, Planner.stridedRead(bigger_block, fixedReads(0), transposed).limit);
    // Every other row, in order: the gaps stretch a job's range, so the
    // whole range counts, from the first row to the last.
    const every_other_row: LoadPart = .{ .source = &source, .lattice = .{ .width = 16, .dims = &.{.{ .count = 16, .src_stride = 32, .dst_stride = 16 }} } };
    try std.testing.expectEqual(15 * 32 + 16, Planner.stridedRead(config, fixedReads(0), every_other_row).read);
    // Rows back to back read within their job's range.
    const rows: LoadPart = .{ .source = &source, .lattice = .{ .width = 16, .dims = &.{.{ .count = 32, .src_stride = 16, .dst_stride = 16 }} } };
    try std.testing.expectEqual(0, Planner.stridedRead(config, fixedReads(64), rows).read);
}

test "source planner coalesces exact adjacent and overlapping tensor ranges per file" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var platform = Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, io);

    var sources = [_]safetensors.Tensor{
        .{ .file_uri = "a", .name = "a0", .shape = .init(.{4}, .u8), .offset = 10 },
        .{ .file_uri = "a", .name = "a1", .shape = .init(.{4}, .u8), .offset = 14 },
        .{ .file_uri = "a", .name = "a0-copy", .shape = .init(.{4}, .u8), .offset = 10 },
        .{ .file_uri = "a", .name = "a-gap", .shape = .init(.{4}, .u8), .offset = 20 },
        .{ .file_uri = "b", .name = "b0", .shape = .init(.{12}, .u8), .offset = 3 },
    };
    var slots = [_]SourceSlot{
        .{ .uri = "a" },
        .{ .uri = "b" },
    };
    var outputs: [sources.len]Buffer = undefined;
    var destinations: [sources.len]Destination = undefined;
    var parts: [sources.len]Part = undefined;
    initPlainParts(platform, &sources, &.{ &slots[0], &slots[0], &slots[0], &slots[0], &slots[1] }, &outputs, &destinations, &parts);

    var scheduler: Scheduler = .init(allocator);
    defer scheduler.deinit();
    const batch = try Batch.create(allocator, io, 0);
    try Planner.publishFiles(&scheduler, io, batch, &parts, .{
        .block_size = 4,
        .request_size = 8,
    }, fixedReads(0));

    // One plan per file. a:[10,18) merges adjacency and the duplicate,
    // a:[20,24) remains exact, and b:[3,15) is split at the request-size
    // boundary.
    const plans = batch.plans.items;
    try std.testing.expectEqual(@as(usize, 2), plans.len);
    try std.testing.expect(plans[0].source_slot == &slots[0]);
    try std.testing.expect(plans[1].source_slot == &slots[1]);
    try std.testing.expectEqual(@as(usize, 2), plans[0].jobs.len);
    try std.testing.expectEqual(@as(usize, 4), plans[0].transfers.len);
    try std.testing.expectEqual(@as(u64, 10), plans[0].jobs[0].file_offset);
    try std.testing.expectEqual(@as(usize, 8), plans[0].jobs[0].kind.dma_read.len);
    try std.testing.expectEqual(@as(usize, 3), plans[0].jobs[0].transfer_len);
    try std.testing.expectEqual(@as(u64, 20), plans[0].jobs[1].file_offset);
    try std.testing.expectEqual(@as(usize, 2), plans[1].jobs.len);
    try std.testing.expectEqual(@as(usize, 3), plans[1].transfers.len);
    try std.testing.expectEqual(@as(u64, 3), plans[1].jobs[0].file_offset);
    try std.testing.expectEqual(@as(usize, 8), plans[1].jobs[0].kind.dma_read.len);
    try std.testing.expectEqual(@as(usize, 4), plans[1].jobs[1].kind.dma_read.len);
    try std.testing.expectEqual(@as(u64, 12), plans[0].source_bytes);
    try std.testing.expectEqual(@as(u64, 12), plans[1].source_bytes);
    // One writer per transfer on one device: one event per transfer. Jobs
    // span their 4-byte blocks.
    try std.testing.expectEqual(@as(usize, 4), plans[0].events.len);
    try std.testing.expectEqual(@as(usize, 3), plans[1].events.len);
    try std.testing.expectEqual(@as(usize, 2), plans[0].requests.len);
    try std.testing.expectEqual(@as(usize, 2), plans[0].jobs[0].blockLen(4));
    try std.testing.expectEqual(@as(usize, 1), plans[0].jobs[1].blockLen(4));
    try std.testing.expectEqual(@as(usize, 2), plans[1].jobs[0].blockLen(4));
    try std.testing.expectEqual(@as(usize, 1), plans[1].jobs[1].blockLen(4));
    for (plans) |plan| {
        for (plan.requests) |*request| try std.testing.expectEqual(@as(usize, 0), request.pending.load(.acquire));
    }
    discardTestBatch(&scheduler, batch);

    var aligned_sources = [_]safetensors.Tensor{
        .{ .file_uri = "aligned", .name = "aligned0", .shape = .init(.{7}, .u8), .offset = 0 },
        .{ .file_uri = "aligned", .name = "aligned1", .shape = .init(.{8}, .u8), .offset = 7 },
        .{ .file_uri = "aligned", .name = "aligned2", .shape = .init(.{5}, .u8), .offset = 15 },
    };
    var aligned_slot: SourceSlot = .{ .uri = "aligned" };
    var aligned_outputs: [aligned_sources.len]Buffer = undefined;
    var aligned_destinations: [aligned_sources.len]Destination = undefined;
    var aligned_items: [aligned_sources.len]Part = undefined;
    initPlainParts(platform, &aligned_sources, &.{ &aligned_slot, &aligned_slot, &aligned_slot }, &aligned_outputs, &aligned_destinations, &aligned_items);
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const aligned_plan = try prepareTestPlan(&arena, &aligned_items, &.{ 0, 1, 2 }, .{
        .block_size = 4,
        .request_size = 8,
    }, 0);
    try std.testing.expectEqual(@as(usize, 3), aligned_plan.jobs.len);
    try std.testing.expectEqual(@as(usize, 6), aligned_plan.transfers.len);
    try std.testing.expectEqual(@as(usize, 7), aligned_plan.jobs[0].kind.dma_read.len);
    try std.testing.expectEqual(@as(usize, 8), aligned_plan.jobs[1].kind.dma_read.len);
    try std.testing.expectEqual(@as(usize, 5), aligned_plan.jobs[2].kind.dma_read.len);

    // Widened for direct I/O: the same three jobs (16 - 2 * 4 = 8 still cuts
    // at the tensor-safe boundaries 7 and 15), each read at 4-byte bounds,
    // its transfers relative to the widened start; the last read runs past
    // the tensor data, of which every byte is required.
    const widened_plan = try prepareTestPlan(&arena, &aligned_items, &.{ 0, 1, 2 }, .{
        .block_size = 4,
        .request_size = 16,
    }, 4);
    try std.testing.expectEqual(@as(usize, 3), widened_plan.jobs.len);
    try std.testing.expectEqual(@as(u64, 0), widened_plan.jobs[0].file_offset);
    try std.testing.expectEqual(@as(usize, 8), widened_plan.jobs[0].kind.dma_read.len);
    try std.testing.expectEqual(@as(usize, 7), widened_plan.jobs[0].kind.dma_read.minimum_len);
    try std.testing.expectEqual(@as(u64, 4), widened_plan.jobs[1].file_offset);
    try std.testing.expectEqual(@as(usize, 12), widened_plan.jobs[1].kind.dma_read.len);
    try std.testing.expectEqual(@as(usize, 11), widened_plan.jobs[1].kind.dma_read.minimum_len);
    try std.testing.expectEqual(@as(usize, 3), widened_plan.jobs[1].blockLen(4));
    try std.testing.expectEqual(@as(usize, 3), widened_plan.transfers[widened_plan.jobs[1].transfer_start].landing);
    try std.testing.expectEqual(@as(u64, 12), widened_plan.jobs[2].file_offset);
    try std.testing.expectEqual(@as(usize, 8), widened_plan.jobs[2].kind.dma_read.len);
    try std.testing.expectEqual(@as(usize, 8), widened_plan.jobs[2].kind.dma_read.minimum_len);
    try std.testing.expectEqual(@as(usize, 3), widened_plan.transfers[widened_plan.jobs[2].transfer_start].landing);
    try std.testing.expectEqual(@as(u64, 20), widened_plan.source_bytes);
}

test "host-resident and DMA parts never share a job, and overlapping host parts read through blocks" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 2 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, io);
    // x, y and z end to end in one file. x lands in two host destinations,
    // y in device memory between them, z in a third host destination.
    const shape = Shape.init(.{ 8, 8 }, .u8);
    var sources = [_]safetensors.Tensor{
        .{ .file_uri = "file", .name = "x", .shape = shape, .offset = 0 },
        .{ .file_uri = "file", .name = "y", .shape = shape, .offset = 64 },
        .{ .file_uri = "file", .name = "z", .shape = shape, .offset = 128 },
    };
    var slot: SourceSlot = .{ .uri = "file" };
    var outputs: [4]Buffer = undefined;
    var destinations: [4]Destination = undefined;
    var parts = [_]Part{
        .{ .source = &sources[0], .source_slot = &slot, .destination = &destinations[0], .lattice = .{ .width = 64 } },
        .{ .source = &sources[1], .source_slot = &slot, .destination = &destinations[1], .lattice = .{ .width = 64 } },
        .{ .source = &sources[0], .source_slot = &slot, .destination = &destinations[2], .lattice = .{ .width = 64 } },
        .{ .source = &sources[2], .source_slot = &slot, .destination = &destinations[3], .lattice = .{ .width = 64 } },
    };
    const memories = [_]Memory{ .host_pinned, .default, .host_pinned, .host_pinned };
    for (&destinations, &outputs, &parts, memories) |*destination, *output, *part, memory| {
        destination.* = .{ .shape = shape, .grid = .init(platform, shape), .memory = memory, .output = output, .parts = @as(*[1]Part, part), .gathered = false, .unread_bytes = .init(64), .progress = .none };
    }

    const order = try Planner.sortedPartOrder(allocator, &parts);
    defer allocator.free(order);
    var arena: std.heap.ArenaAllocator = .init(allocator);
    defer arena.deinit();
    const plan = try prepareTestPlan(&arena, &parts, order, .{
        .block_size = 64,
        .request_size = 1024,
    }, 0);
    // x's run reads its bytes once for two destinations, so through
    // blocks; y goes out by DMA; z is read in place. File order.
    const expected = [_]struct { offset: u64, kind: std.meta.Tag(Plan.Job.Kind) }{
        .{ .offset = 0, .kind = .host_bounce },
        .{ .offset = 64, .kind = .dma_read },
        .{ .offset = 128, .kind = .host_direct },
    };
    try std.testing.expectEqual(expected.len, plan.jobs.len);
    var dma_writers: usize = 0;
    for (plan.jobs, expected) |job, want| {
        try std.testing.expectEqual(want.offset, job.file_offset);
        try std.testing.expectEqual(want.kind, std.meta.activeTag(job.kind));
        for (plan.transfers[job.transfer_start..][0..job.transfer_len]) |transfer| {
            try std.testing.expectEqual(job.kind != .dma_read, transfer.destination.memory.isHost());
            if (job.kind == .dma_read) dma_writers += @popCount(transfer.writer_mask);
        }
    }
    try std.testing.expectEqual(@as(usize, 2), plan.jobs[0].transfer_len);
    try std.testing.expectEqual(@as(usize, 1), plan.jobs[0].blockLen(64));
    try std.testing.expectEqual(dma_writers, plan.events.len);
}

/// Plans a composite destination fed by three parts from two files, with a
/// gap and a tail of zero fill, beside a plain one, then replays the plans on
/// host memory: every device's placement bytes are written exactly once,
/// from the right source bytes or from zeros.
const CompositeTest = struct {
    const Options = struct {
        block_size: usize,
        request_size: usize,
        memory: Memory = .default,
        alignment: usize = 0,
        /// By default nothing is staged.
        staging_gain: usize = std.math.maxInt(usize),
        /// Whether some piece holds a's last byte and b's first one.
        cross_part_piece: bool,
    };

    /// With a host memory kind the destinations take host jobs: direct
    /// without `alignment`, through its slot's blocks with it. A DMA job is
    /// staged where it saves `staging_gain` submissions; the replay reads
    /// its blocks from the two files as its worker would (`jobBlocks`).
    fn run(platform: *const Platform, shape: Shape, options: Options) !void {
        const allocator = std.testing.allocator;
        const io = std.testing.io;
        const block_size = options.block_size;
        var first_bytes: [96]u8 = undefined;
        for (&first_bytes, 0..) |*byte, i| byte.* = @as(u8, @truncate(i *% 31 +% 7)) | 1;
        var second_bytes: [128]u8 = undefined;
        for (&second_bytes, 0..) |*byte, i| byte.* = @as(u8, @truncate(i *% 17 +% 3)) | 0x80;
        // Rows of 16 bytes. a and b are adjacent in "first" and in the
        // destination; c leaves a five-row gap before it and a two-row tail.
        var sources = [_]safetensors.Tensor{
            .{ .file_uri = "first", .name = "a", .shape = .init(.{ 3, 8 }, .u16), .offset = 4 },
            .{ .file_uri = "first", .name = "b", .shape = .init(.{ 2, 8 }, .u16), .offset = 52 },
            .{ .file_uri = "second", .name = "c", .shape = .init(.{ 4, 8 }, .u16), .offset = 0 },
            .{ .file_uri = "second", .name = "plain", .shape = .init(.{ 4, 8 }, .u16), .offset = 64 },
        };
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var paths: [2][std.Io.Dir.max_path_bytes]u8 = undefined;
        var slots: [2]SourceSlot = undefined;
        var opened: usize = 0;
        defer for (slots[0..opened]) |*slot| slot.deinit(io);
        for (&slots, &paths, [_][]const u8{ "first", "second" }, [_][]const u8{ &first_bytes, &second_bytes }) |*slot, *path, name, bytes| {
            slot.* = .{ .uri = try writeTestFile(tmp.dir, io, name, bytes, path) };
            opened += 1;
        }
        var fixture: TestLoader = undefined;
        try fixture.init(1);
        defer fixture.deinit();
        const loader = &fixture.loader;
        loader.plan_config = .{ .block_size = block_size, .request_size = options.request_size };
        var outputs: [2]Buffer = undefined;
        var destinations: [2]Destination = undefined;
        var parts = [_]Part{
            .{ .source = &sources[0], .source_slot = &slots[0], .destination = &destinations[0], .lattice = .{ .dst_offset = 0, .width = 48 } },
            .{ .source = &sources[1], .source_slot = &slots[0], .destination = &destinations[0], .lattice = .{ .dst_offset = 48, .width = 32 } },
            .{ .source = &sources[2], .source_slot = &slots[1], .destination = &destinations[0], .lattice = .{ .dst_offset = 160, .width = 64 } },
            .{ .source = &sources[3], .source_slot = &slots[1], .destination = &destinations[1], .lattice = .{ .width = 64 } },
        };
        const plain_shape = shape.setDim(0, 4);
        destinations = .{
            .{ .shape = shape, .grid = .init(platform, shape), .memory = options.memory, .output = &outputs[0], .parts = parts[0..3], .gathered = false, .unread_bytes = .init(144), .progress = .none },
            .{ .shape = plain_shape, .grid = .init(platform, plain_shape), .memory = options.memory, .output = &outputs[1], .parts = parts[3..4], .gathered = false, .unread_bytes = .init(64), .progress = .none },
        };
        const host = destinations[0].memory.isHost();

        const order = try Planner.sortedPartOrder(allocator, &parts);
        defer allocator.free(order);
        var arena: std.heap.ArenaAllocator = .init(allocator);
        defer arena.deinit();
        var plans: [2]*Plan = undefined;
        var plan_count: usize = 0;
        var start: usize = 0;
        while (start < order.len) : (plan_count += 1) {
            const end = Planner.fileGroupEnd(&parts, order, start);
            plans[plan_count] = try prepareTestPlan(&arena, &parts, order[start..end], .{
                .block_size = block_size,
                .request_size = options.request_size,
                .minimum_staging_gain = options.staging_gain,
            }, options.alignment);
            start = end;
        }
        try std.testing.expectEqual(@as(usize, 2), plan_count);
        // The fill goes out once, with the plan of the destination's first
        // part, as its last job.
        const fill_kind: std.meta.Tag(Plan.Job.Kind) = if (host) .host_fill else .dma_fill;
        try std.testing.expectEqual(fill_kind, std.meta.activeTag(plans[0].jobs[plans[0].jobs.len - 1].kind));
        // Host jobs take no DMA event; DMA jobs one event per writer.
        for (plans[0..plan_count], [_]usize{ 1, 0 }) |plan, fill_jobs| {
            var writers: usize = 0;
            var fills: usize = 0;
            for (plan.jobs) |job| {
                const kind = std.meta.activeTag(job.kind);
                if (kind == fill_kind) fills += 1;
                if (host) {
                    const read_kind: std.meta.Tag(Plan.Job.Kind) = if (options.alignment == 0) .host_direct else .host_bounce;
                    try std.testing.expect(kind == .host_fill or kind == read_kind);
                } else {
                    try std.testing.expect(kind == .dma_read or kind == .dma_land or kind == .dma_fill);
                }
                for (plan.transfers[job.transfer_start..][0..job.transfer_len]) |transfer| writers += @popCount(transfer.writer_mask);
            }
            try std.testing.expectEqual(fill_jobs, fills);
            try std.testing.expectEqual(if (host) 0 else writers, plan.events.len);
        }

        const zeros = try allocator.alloc(u8, 256);
        defer allocator.free(zeros);
        @memset(zeros, 0);
        var replays: [2]Replay = undefined;
        var initialized: usize = 0;
        defer for (replays[0..initialized]) |*replay| replay.deinit(allocator);
        for (&replays, &destinations) |*replay, *destination| {
            replay.* = try .init(allocator, platform.placedShape(destination.shape).packedShape());
            initialized += 1;
        }
        var cross_part_piece = false;
        for (plans[0..plan_count]) |plan| {
            const file_bytes: []const u8 = if (plan.source_slot == &slots[0]) &first_bytes else &second_bytes;
            for (plan.jobs) |job| {
                const fill = job.kind == .dma_fill or job.kind == .host_fill;
                const blocks = if (host or fill) &.{} else try jobBlocks(allocator, loader, plan, job);
                defer allocator.free(blocks);
                for (plan.transfers[job.transfer_start..][0..job.transfer_len]) |transfer| {
                    // Every transfer stays inside one block (`Plan.Transfer`).
                    try std.testing.expect(transfer.landing % block_size + transfer.len <= block_size);
                    switch (job.kind) {
                        .host_direct, .host_bounce => |read| try std.testing.expect(transfer.landing + transfer.len <= read.len),
                        else => try std.testing.expect(transfer.landing < (if (fill) 1 else job.blockLen(block_size)) * block_size),
                    }
                    const bytes = if (fill) fill: {
                        try std.testing.expectEqual(@as(usize, 0), transfer.landing);
                        break :fill zeros[0..transfer.len];
                    } else if (host) read: {
                        // A host job's landings address its read, which
                        // starts at the job's file offset.
                        const file_offset = job.file_offset + transfer.landing;
                        if (plan.source_slot == &slots[0] and file_offset <= 51 and file_offset + transfer.len > 52) cross_part_piece = true;
                        break :read file_bytes[file_offset..][0..transfer.len];
                    } else read: {
                        // a's last byte and b's first one in the same piece,
                        // where a read's blocks hold the file in order.
                        const file_offset = job.file_offset + transfer.landing;
                        if (job.kind == .dma_read and plan.source_slot == &slots[0] and file_offset <= 51 and file_offset + transfer.len > 52) cross_part_piece = true;
                        break :read blocks[transfer.landing..][0..transfer.len];
                    };
                    const index: usize = if (transfer.destination == &destinations[0]) 0 else 1;
                    try replays[index].write(transfer.writer_mask, transfer.destination_offset, bytes);
                }
            }
        }
        try std.testing.expectEqual(options.cross_part_piece, cross_part_piece);

        var global: [256]u8 = @splat(0);
        @memcpy(global[0..80], first_bytes[4..84]);
        @memcpy(global[160..224], second_bytes[0..64]);
        try replays[0].expect(allocator, &global);
        try replays[1].expect(allocator, second_bytes[64..128]);
    }

    /// A DMA job's blocks taken end to end once its worker has read it:
    /// the read in file order, or as its worker lands a landing job
    /// (`landJob`).
    fn jobBlocks(allocator: std.mem.Allocator, loader: *Loader, plan: *const Plan, job: Plan.Job) ![]u8 {
        const block_size = loader.plan_config.block_size;
        const bytes = try allocator.alloc(u8, job.blockLen(block_size) * block_size);
        errdefer allocator.free(bytes);
        @memset(bytes, 0xaa);
        const land = switch (job.kind) {
            .dma_read => |read| {
                // The end of the file cuts a widened read's padding.
                var buffers = [_][]u8{bytes[0..read.len]};
                try readSlot(loader, plan.source_slot, .{
                    .iovecs = &buffers,
                    .file_offset = job.file_offset,
                    .minimum_len = read.minimum_len,
                });
                return bytes;
            },
            .dma_land => |land| land,
            .dma_fill, .host_direct, .host_bounce, .host_fill => @panic("jobBlocks called for a job without DMA blocks"),
        };
        // A bounce buffer as large as any of the job's reads.
        var longest: usize = land.len;
        for (plan.extents[land.extent_start..][0..land.extent_len]) |extent| longest = @max(longest, extent.len);
        const blocks = try allocator.alloc(host_memory.Block, job.blockLen(block_size));
        defer allocator.free(blocks);
        for (blocks, 0..) |*block, index| block.* = bytes[index * block_size ..][0..block_size];
        var scratch: ReadRequest.Scratch = try .init(allocator, Planner.blockCount(longest, block_size), block_size);
        defer scratch.deinit();
        try landJob(loader, plan, land, blocks, &scratch);
        return bytes;
    }

    /// One destination's device buffers, written by replayed transfers.
    const Replay = struct {
        shape: Shape,
        placement: Sharding.Placement,
        writer_size: usize,
        bytes: []u8,
        written: []bool,

        fn init(allocator: std.mem.Allocator, placed_shape: Shape) !Replay {
            const placement: Sharding.Placement = try .init(&placed_shape);
            const writers = placement.mesh().?.devicesInCanonicalOrder().len;
            const writer_size = placement.localShape(placed_shape).byteSize();
            const bytes = try allocator.alloc(u8, writers * writer_size);
            errdefer allocator.free(bytes);
            @memset(bytes, 0xaa);
            const written = try allocator.alloc(bool, bytes.len);
            @memset(written, false);
            return .{ .shape = placed_shape, .placement = placement, .writer_size = writer_size, .bytes = bytes, .written = written };
        }

        fn deinit(self: *Replay, allocator: std.mem.Allocator) void {
            allocator.free(self.written);
            allocator.free(self.bytes);
        }

        /// Each byte of each device at most once.
        fn write(self: *Replay, writer_mask: u64, destination_offset: usize, source: []const u8) !void {
            var mask = writer_mask;
            while (mask != 0) {
                const writer: usize = @intCast(@ctz(mask));
                mask &= mask - 1;
                try std.testing.expect(destination_offset + source.len <= self.writer_size);
                const at = writer * self.writer_size + destination_offset;
                for (self.written[at..][0..source.len]) |*flag| {
                    try std.testing.expect(!flag.*);
                    flag.* = true;
                }
                @memcpy(self.bytes[at..][0..source.len], source);
            }
        }

        /// Every device holds its slice of the rank-2 `global`, entirely.
        fn expect(self: *const Replay, allocator: std.mem.Allocator, global: []const u8) !void {
            for (self.written) |flag| try std.testing.expect(flag);
            const shape = self.shape;
            const element_bytes = shape.dtype().sizeOf();
            const row_bytes: usize = @intCast(shape.dim(1) * element_bytes);
            const expected = try allocator.alloc(u8, self.writer_size);
            defer allocator.free(expected);
            for (0..self.placement.mesh().?.devicesInCanonicalOrder().len) |writer| {
                const slices = self.placement.slices(writer, shape);
                const rows = slices.get(0);
                const columns = slices.get(1);
                const len: usize = @intCast(columns.size * element_bytes);
                var cursor: usize = 0;
                for (@intCast(rows.start)..@intCast(rows.start + rows.size)) |row| {
                    @memcpy(expected[cursor..][0..len], global[row * row_bytes + @as(usize, @intCast(columns.start * element_bytes)) ..][0..len]);
                    cursor += len;
                }
                try std.testing.expectEqualSlices(u8, expected, self.bytes[writer * self.writer_size ..][0..self.writer_size]);
            }
        }
    };
};

test "composite destinations place each part and zero-fill the rest of every device" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const shape = Shape.init(.{ .row = 16, .col = 8 }, .u16);
    // Two by two devices, then two by four.
    for ([_]u32{ 4, 8 }) |device_count| {
        var platform = Platform.init(allocator, io, .cpu, .{
            .physical_mesh = .{ .custom = Sharding.PhysicalMesh.torus2d },
            .cpu = .{ .device_count = device_count },
        }) catch |err| switch (err) {
            error.Unavailable, error.FileNotFound => return error.SkipZigTest,
            else => return err,
        };
        defer platform.deinit(allocator, io);
        const physical = &platform.physical_mesh;
        const logical: Sharding.LogicalMesh = .mesh(.{ .model = .high_bandwidth });
        const halves: Sharding.Mesh = try .init("halves", physical, logical, .parseBindings(.{ .model = .link_x }));
        const quarters: Sharding.Mesh = if (device_count == 4)
            try .init("quarters", physical, logical, .parseBindings(.{ .model = .{ .link_x, .link_y } }))
        else
            try .init("quarters", physical, logical, .parseBindings(.{ .model = .link_y }));
        const all: Sharding.Mesh = try .init("all", physical, logical, .parseBindings(.{ .model = .{ .link_x, .link_y } }));
        const scenarios = .{
            // Two row shards, each on half the devices: b and c straddle no
            // boundary, the gap does.
            .{ &halves, .{ .row = .model }, true },
            // Four row shards: b, c and the gap straddle shards.
            .{ &quarters, .{ .row = .model }, true },
            // Every row of every source split across two devices, then
            // across every device.
            .{ &halves, .{ .col = .model }, false },
            .{ &all, .{ .col = .model }, false },
            // Every byte on every device: one span, so a and b merge.
            .{ &all, .{}, true },
        };
        inline for (scenarios) |scenario| {
            const placed = shape.withPartitioning(scenario[0], scenario[1]);
            // 64-byte blocks hold a's tail and b's head together; 16-byte ones
            // cut every row apart and every fill piece to one block.
            try CompositeTest.run(platform, placed, .{ .block_size = 64, .request_size = 128, .cross_part_piece = scenario[2] });
            try CompositeTest.run(platform, placed, .{ .block_size = 16, .request_size = 32, .cross_part_piece = false });
            // Staged wherever it saves a submission: the column-sharded jobs
            // land grouped by device, in reads exact or widened.
            for ([_]usize{ 0, 8 }) |alignment| {
                try CompositeTest.run(platform, placed, .{ .block_size = 64, .request_size = 128, .alignment = alignment, .staging_gain = 1, .cross_part_piece = scenario[2] });
                try CompositeTest.run(platform, placed, .{ .block_size = 16, .request_size = 48, .alignment = alignment, .staging_gain = 1, .cross_part_piece = false });
            }
            // Host jobs, read in place or through blocks when the reads are
            // widened, are cut by blocks the same way.
            for ([_]usize{ 0, 8 }) |alignment| {
                try CompositeTest.run(platform, placed, .{ .block_size = 64, .request_size = 128, .memory = .host_pinned, .alignment = alignment, .cross_part_piece = scenario[2] });
                try CompositeTest.run(platform, placed, .{ .block_size = 16, .request_size = 32, .memory = .host_pinned, .alignment = alignment, .cross_part_piece = false });
            }
        }
    }
}

// Scheduler tests.

/// A plan of `job_count` unit jobs (`file_offset` = index), each with one
/// block and one event slot, and no transfers, in `arena`.
fn testPlan(arena: std.mem.Allocator, job_count: usize) !*Plan {
    const jobs = try arena.alloc(Plan.Job, job_count);
    const requests = try arena.alloc(ReadRequest, job_count);
    @memset(requests, ReadRequest.idle);
    const events = try arena.alloc(Dma.EventContext, job_count);
    for (jobs, 0..) |*job, index| job.* = .{
        .file_offset = index,
        .transfer_start = 0,
        .transfer_len = 0,
        .kind = .{ .dma_read = .{ .len = 1, .minimum_len = 1 } },
    };
    const plan = try arena.create(Plan);
    plan.* = .{
        .batch = null,
        .source_slot = undefined,
        .jobs = jobs,
        .transfers = &.{},
        .extents = &.{},
        .items = &.{},
        .landings = &.{},
        .requests = requests,
        .events = events,
        .source_bytes = job_count,
    };
    return plan;
}

/// Publishes a plan of `job_count` unit jobs into an open batch.
fn publishTestPlan(scheduler: *Scheduler, batch: *Batch, job_count: usize) !void {
    try scheduler.publish(std.testing.io, batch, try testPlan(batch.arena.allocator(), job_count));
}

/// A one-file submission's sequence: publish, then drop the sentinel.
fn publishTestBatch(scheduler: *Scheduler, job_count: usize) !*Batch {
    const batch = try Batch.create(std.testing.allocator, std.testing.io, 0);
    errdefer batch.destroy();
    try publishTestPlan(scheduler, batch, job_count);
    batch.releaseUnits(1);
    return batch;
}

/// The jobs of the queued plans no worker claimed yet.
fn unclaimedJobs(scheduler: *const Scheduler) usize {
    var jobs: usize = 0;
    for (0..scheduler.queue.len) |index| {
        const plan = scheduler.queue.at(index);
        jobs += plan.jobs.len - plan.cursor;
    }
    return jobs;
}

test "scheduler publishes a submission one file at a time and claims the files in order" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var platform = Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, io);

    // Submitted out of file order: the sort groups "a" before "b".
    var sources = [_]safetensors.Tensor{
        .{ .file_uri = "b", .name = "b0", .shape = .init(.{4}, .u8), .offset = 0 },
        .{ .file_uri = "a", .name = "a1", .shape = .init(.{4}, .u8), .offset = 4 },
        .{ .file_uri = "a", .name = "a0", .shape = .init(.{4}, .u8), .offset = 0 },
    };
    var slots = [_]SourceSlot{
        .{ .uri = "a" },
        .{ .uri = "b" },
    };
    var outputs: [sources.len]Buffer = undefined;
    var destinations: [sources.len]Destination = undefined;
    var parts: [sources.len]Part = undefined;
    initPlainParts(platform, &sources, &.{ &slots[1], &slots[0], &slots[0] }, &outputs, &destinations, &parts);

    var scheduler: Scheduler = .init(allocator);
    defer scheduler.deinit();
    const batch = try Batch.create(allocator, io, 0);
    try Planner.publishFiles(&scheduler, io, batch, &parts, .{
        .block_size = 4,
        .request_size = 4,
    }, fixedReads(0));
    try std.testing.expectEqual(@as(usize, 2), batch.plans.items.len);
    try std.testing.expectEqual(@as(usize, 2), batch.plans.items[0].jobs.len);
    try std.testing.expectEqual(@as(usize, 1), batch.plans.items[1].jobs.len);
    try std.testing.expectEqual(@as(usize, 3), unclaimedJobs(&scheduler));
    try std.testing.expect(batch.published_at != null);

    // File a's jobs in offset order, then file b's.
    var claim = scheduler.claim(io).?;
    try std.testing.expect(claim.plan.source_slot == &slots[0]);
    try std.testing.expectEqual(@as(u64, 0), claim.plan.jobs[claim.index].file_offset);
    claim = scheduler.claim(io).?;
    try std.testing.expect(claim.plan.source_slot == &slots[0]);
    try std.testing.expectEqual(@as(u64, 4), claim.plan.jobs[claim.index].file_offset);
    claim = scheduler.claim(io).?;
    try std.testing.expect(claim.plan.source_slot == &slots[1]);
    try std.testing.expectEqual(@as(u64, 0), claim.plan.jobs[claim.index].file_offset);
    // Both plans left the queue with their last claim; the submission is
    // still open until its sentinel goes.
    try std.testing.expect(scheduler.claim(io) == null);
    try std.testing.expectEqual(@as(usize, 0), scheduler.queue.len);
    batch.releaseUnits(1);
    try std.testing.expect(!batch.done.isSet());
    batch.releaseUnits(3);
    try std.testing.expect(batch.done.isSet());
    batch.destroy();
}

test "fifo scheduler claims plan by plan in publish order, and a done batch leaves while a later plan is queued" {
    const io = std.testing.io;
    var scheduler: Scheduler = .init(std.testing.allocator);
    defer scheduler.deinit();
    // An open submission's first plan, a sealed batch, then the open
    // submission's second plan: an open submission holds no place of its
    // own.
    const open = try Batch.create(std.testing.allocator, io, 0);
    try publishTestPlan(&scheduler, open, 1);
    const sealed = try publishTestBatch(&scheduler, 2);
    try publishTestPlan(&scheduler, open, 1);
    try std.testing.expectEqual(@as(usize, 4), unclaimedJobs(&scheduler));

    var claim = scheduler.claim(io).?;
    try std.testing.expect(claim.plan == open.plans.items[0] and claim.index == 0);
    for (0..2) |index| {
        claim = scheduler.claim(io).?;
        try std.testing.expect(claim.plan == sealed.plans.items[0] and claim.index == index);
    }
    // The sealed batch left the queue with its last claim, so it completes
    // and goes away while the open one's second plan is still queued.
    sealed.releaseUnits(2);
    try std.testing.expect(sealed.done.isSet());
    sealed.destroy();
    try std.testing.expectEqual(@as(usize, 1), scheduler.queue.len);

    claim = scheduler.claim(io).?;
    try std.testing.expect(claim.plan == open.plans.items[1] and claim.index == 0);
    try std.testing.expect(scheduler.claim(io) == null);
    try std.testing.expectEqual(@as(usize, 0), scheduler.queue.len);
    // Claimed out, the open submission completes only once its sentinel
    // goes.
    open.releaseUnits(2);
    try std.testing.expect(!open.done.isSet());
    open.releaseUnits(1);
    try std.testing.expect(open.done.isSet());
    open.destroy();
}

test "fifo scheduler failure retires the unclaimed jobs of every queued plan and refuses later publishes" {
    const io = std.testing.io;
    var scheduler: Scheduler = .init(std.testing.allocator);
    defer scheduler.deinit();
    // A batch without jobs is never queued and completes at publish.
    const empty = try publishTestBatch(&scheduler, 0);
    try std.testing.expect(empty.done.isSet());
    empty.destroy();
    // An open submission of two plans, then a sealed batch.
    const open = try Batch.create(std.testing.allocator, io, 0);
    try publishTestPlan(&scheduler, open, 2);
    try publishTestPlan(&scheduler, open, 3);
    const sealed = try publishTestBatch(&scheduler, 3);
    try std.testing.expectEqual(@as(usize, 8), unclaimedJobs(&scheduler));
    try std.testing.expectEqual(@as(usize, 6), open.remaining.load(.acquire));

    // The claim keeps its unit and the open submission its sentinel; every
    // other job is retired.
    try std.testing.expect(scheduler.claim(io).?.plan.batch == open);
    scheduler.fail(io);
    try std.testing.expectEqual(@as(usize, 0), scheduler.queue.len);
    try std.testing.expectEqual(@as(usize, 2), open.remaining.load(.acquire));
    try std.testing.expect(sealed.done.isSet());
    sealed.destroy();
    try std.testing.expect(scheduler.claim(io) == null);
    try std.testing.expect(!scheduler.waitForWork(io));
    // The submission goes on: its next plan is refused, and the sentinel
    // drop leaves only the claim to complete it.
    try std.testing.expectError(error.Canceled, publishTestPlan(&scheduler, open, 1));
    open.releaseUnits(1);
    try std.testing.expect(!open.done.isSet());
    open.releaseUnits(1);
    try std.testing.expect(open.done.isSet());
    open.destroy();
}

test "fifo scheduler wakes waiting workers on publish and releases them on failure" {
    const WaitResult = enum(u8) { waiting, work, stopped };
    const io = std.testing.io;
    var scheduler: Scheduler = .init(std.testing.allocator);
    defer scheduler.deinit();

    var woke: std.atomic.Value(WaitResult) = .init(.waiting);
    var group: std.Io.Group = .init;
    const Waiter = struct {
        fn run(scheduler_: *Scheduler, io_: std.Io, woke_: *std.atomic.Value(WaitResult)) void {
            woke_.store(if (scheduler_.waitForWork(io_)) .work else .stopped, .release);
        }
    };
    try group.concurrent(io, Waiter.run, .{ &scheduler, io, &woke });
    try expectParked(io, &scheduler, struct {
        fn check(s: *Scheduler) bool {
            return s.condition.state.load(.monotonic).waiters == 1;
        }
    }.check, 5000);
    try std.testing.expectEqual(WaitResult.waiting, woke.load(.acquire));
    const batch = try publishTestBatch(&scheduler, 1);
    try group.await(io);
    try std.testing.expectEqual(WaitResult.work, woke.load(.acquire));
    _ = scheduler.claim(io).?;
    batch.releaseUnits(1);
    batch.destroy();

    woke.store(.waiting, .release);
    try group.concurrent(io, Waiter.run, .{ &scheduler, io, &woke });
    try expectParked(io, &scheduler, struct {
        fn check(s: *Scheduler) bool {
            return s.condition.state.load(.monotonic).waiters == 1;
        }
    }.check, 5000);
    try std.testing.expectEqual(WaitResult.waiting, woke.load(.acquire));
    scheduler.fail(io);
    try group.await(io);
    try std.testing.expectEqual(WaitResult.stopped, woke.load(.acquire));
}

test "fifo scheduler concurrent claims across two batches return each job once" {
    const io = std.testing.io;
    var scheduler: Scheduler = .init(std.testing.allocator);
    defer scheduler.deinit();
    const batches = [_]*Batch{
        try publishTestBatch(&scheduler, 16),
        try publishTestBatch(&scheduler, 16),
    };
    var seen: std.atomic.Value(u64) = .init(0);
    var claim_count: std.atomic.Value(usize) = .init(0);
    var duplicate: std.atomic.Value(bool) = .init(false);
    var group: std.Io.Group = .init;
    for (0..8) |_| try group.concurrent(io, struct {
        fn run(
            scheduler_: *Scheduler,
            batches_: []const *Batch,
            seen_: *std.atomic.Value(u64),
            claim_count_: *std.atomic.Value(usize),
            duplicate_: *std.atomic.Value(bool),
        ) void {
            while (scheduler_.claim(std.testing.io)) |claim| {
                const base: u64 = if (claim.plan.batch == batches_[0]) 0 else 16;
                const mask = @as(u64, 1) << @intCast(base + claim.plan.jobs[claim.index].file_offset);
                if (seen_.fetchOr(mask, .acq_rel) & mask != 0) duplicate_.store(true, .release);
                _ = claim_count_.fetchAdd(1, .monotonic);
            }
        }
    }.run, .{ &scheduler, &batches, &seen, &claim_count, &duplicate });
    try group.await(io);
    try std.testing.expectEqual(std.math.maxInt(u32), @as(u32, @truncate(seen.load(.acquire))));
    try std.testing.expectEqual(@as(usize, 32), claim_count.load(.acquire));
    try std.testing.expect(!duplicate.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), unclaimedJobs(&scheduler));
    for (batches) |batch| {
        batch.releaseUnits(16);
        try std.testing.expect(batch.done.isSet());
        batch.destroy();
    }
}

// DMA pump and transfer target tests.

test "device pump admits by bytes and by pieces" {
    var pump: Dma.DevicePump = .{};
    try std.testing.expect(pump.hasRoom(8));
    // The piece that crosses the budget was admitted; the next is not.
    pump.active_bytes = 8;
    try std.testing.expect(!pump.hasRoom(8));
    pump.active_bytes = 7;
    try std.testing.expect(pump.hasRoom(8));
    pump.active_pieces = max_dma_pieces_per_device;
    try std.testing.expect(!pump.hasRoom(8));
}

test "the submission that completes a target's bytes carries the last flag" {
    var target: DestinationState.Target = .{ .manager = undefined, .device_index = 0, .total = 100 };
    try std.testing.expect(!target.fullySubmitted());
    // Pieces arrive in any order; only the byte total matters.
    try std.testing.expect(!target.nextIsLast(20));
    target.noteSubmitted(20);
    try std.testing.expect(!target.nextIsLast(30));
    target.noteSubmitted(30);
    try std.testing.expect(!target.nextIsLast(10));
    try std.testing.expect(target.nextIsLast(50));
    try std.testing.expect(!target.fullySubmitted());
    target.noteSubmitted(50);
    try std.testing.expect(target.fullySubmitted());
}

// Request, credit and batch lifecycle tests.

/// A single-device loader without PJRT, workers or pinned arenas: enough
/// for request, credit and batch lifecycle tests, with 64-byte blocks cut
/// as `create` cuts them, the zero block then `slots` credits of one block.
/// `platform` and `workspace` are its only undefined fields: what these
/// tests run reaches the platform only through a non-null PJRT event
/// (`Dma.EventContext.destroyEvent`). Must not move after `init`.
const TestLoader = struct {
    memory: []u8,
    pumps: [1]Dma.DevicePump = .{.{}},
    loader: Loader,

    fn init(self: *TestLoader, slots: usize) !void {
        const allocator = std.testing.allocator;
        const memory = try allocator.alloc(u8, (slots + 1) * 64);
        errdefer allocator.free(memory);
        const blocks = try allocator.alloc(host_memory.Block, slots + 1);
        errdefer allocator.free(blocks);
        for (blocks, 0..) |*block, index| block.* = memory[index * 64 ..][0..64];
        @memset(blocks[0], 0);
        self.* = .{ .memory = memory, .loader = undefined };
        self.loader = .{
            .allocator = allocator,
            .io = std.testing.io,
            .platform = undefined,
            .workspace = undefined,
            .blocks = blocks,
            .scheduler = .init(allocator),
            .read_permits = .{ .permits = 1 },
            .read_width = 1,
            .credits = try .init(allocator, blocks[1..], 1),
            .pumps = &self.pumps,
            .dma_budget_bytes = 64,
            .created_at = .now(std.testing.io, .awake),
            .plan_config = .{ .block_size = 64, .request_size = 64 },
            .reads = fixedReads(0),
        };
    }

    fn deinit(self: *TestLoader) void {
        const allocator = std.testing.allocator;
        self.loader.scheduler.deinit();
        self.pumps[0].queue.deinit(allocator);
        self.loader.credits.deinit(allocator);
        allocator.free(self.loader.blocks);
        allocator.free(self.memory);
    }
};

test "a callback failing while a piece is queued drains it and completes the batch" {
    const io = std.testing.io;
    const allocator = std.testing.allocator;
    var fixture: TestLoader = undefined;
    try fixture.init(1);
    defer fixture.deinit();
    const loader = &fixture.loader;

    // One request whose only piece is queued behind a DMA slot that a failed
    // callback is about to free.
    const batch = try publishTestBatch(&loader.scheduler, 1);
    const request = loader.claimRequest().?;
    var target: DestinationState.Target = .{ .manager = undefined, .device_index = 0, .total = 64 };
    _ = request.pending.fetchAdd(1, .acq_rel);
    try fixture.pumps[0].queue.pushBack(allocator, .{
        .target = &target,
        .request = request,
        .data = loader.credits.slotBlocks(request.slot)[0],
        .destination_offset = 0,
    });
    fixture.pumps[0].active_bytes = 64;
    fixture.pumps[0].active_pieces = 1;
    request.release();
    try std.testing.expect(!batch.done.isSet());
    try std.testing.expectEqual(@as(usize, 1), loader.credits.inUse(io));
    _ = loader.first_error.set(error.Unknown);

    Dma.eventCompleted(loader, 0, 64);
    try std.testing.expectEqual(@as(usize, 0), fixture.pumps[0].active_pieces);
    try std.testing.expectEqual(@as(usize, 0), request.pending.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
    try std.testing.expect(batch.done.isSet());

    Dma.retireBatch(loader, batch);
    batch.destroy();
}

test "batch completes when every claimed request completes" {
    const io = std.testing.io;
    var fixture: TestLoader = undefined;
    try fixture.init(3);
    defer fixture.deinit();
    const loader = &fixture.loader;

    const batch = try publishTestBatch(&loader.scheduler, 3);
    try std.testing.expectEqual(@as(usize, 3), batch.remaining.load(.acquire));
    var requests: [3]*ReadRequest = undefined;
    for (&requests) |*request| request.* = loader.claimRequest().?;
    try std.testing.expect(loader.scheduler.claim(io) == null);
    try std.testing.expectEqual(@as(usize, 3), loader.credits.inUse(io));

    for (requests, 0..) |request, index| {
        try std.testing.expect(!batch.done.isSet());
        try std.testing.expectEqual(requests.len - index, batch.remaining.load(.acquire));
        request.release();
    }
    try std.testing.expect(batch.done.isSet());
    try std.testing.expectEqual(@as(usize, 0), batch.remaining.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
    // Each claim took its job's slot of the plan's request array.
    for (requests, batch.plans.items[0].requests) |request, *slot| {
        try std.testing.expect(request == slot);
    }

    Dma.retireBatch(loader, batch);
    batch.destroy();
}

test "a worker waiting for a credit when the loader fails gets one back and stops" {
    const io = std.testing.io;
    var fixture: TestLoader = undefined;
    try fixture.init(1);
    defer fixture.deinit();
    const loader = &fixture.loader;

    // A request in flight holds the only credit; a worker that saw the
    // second job waits on the credits.
    const batch = try publishTestBatch(&loader.scheduler, 2);
    const request = loader.claimRequest().?;
    try loader.worker_group.concurrent(io, Loader.workerMain, .{loader});
    try expectParked(io, &loader.credits, struct {
        fn check(c: *Credits) bool {
            return c.condition.state.load(.monotonic).waiters >= 1;
        }
    }.check, 5000);

    // The failure retires the second job and closes nothing: the request
    // gives its credit back as it ends, the worker claims nothing with it,
    // and `destroy`'s shutdown stops it.
    loader.recordError(error.InputOutput, "injected source failure", .{});
    try std.testing.expect(!batch.done.isSet());
    request.release();
    loader.stopWorkers();
    try std.testing.expect(batch.done.isSet());
    try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
    try std.testing.expectEqual(@as(usize, 0), batch.plans.items[0].requests[1].pending.load(.acquire));
    Dma.retireBatch(loader, batch);
    batch.destroy();
}

test "retired events are destroyed by the next pump or by a batch's retirement" {
    // Without PJRT, contexts with a null event stand in for destroyed ones;
    // the list mechanics are the subject.
    const io = std.testing.io;
    var fixture: TestLoader = undefined;
    try fixture.init(2);
    defer fixture.deinit();
    const loader = &fixture.loader;

    const batch = try publishTestBatch(&loader.scheduler, 2);
    const requests = [_]*ReadRequest{
        loader.claimRequest().?,
        loader.claimRequest().?,
    };
    const plan = batch.plans.items[0];
    plan.events_used.store(2, .release);
    for (plan.events, requests) |*ctx, request| ctx.* = .{
        .request = request,
        .pjrt_event = null,
        .device_index = 0,
        .len = 64,
    };
    // Two callbacks fired: the next pump destroys both, newest first.
    Dma.retireEvent(loader, &plan.events[0]);
    Dma.retireEvent(loader, &plan.events[1]);
    const device_pump = &fixture.pumps[0];
    try std.testing.expect(device_pump.retired == &plan.events[1]);
    try std.testing.expect(plan.events[1].next_retired == &plan.events[0]);
    device_pump.mutex.lockUncancelable(io);
    device_pump.destroyRetired();
    device_pump.mutex.unlock(io);
    try std.testing.expect(device_pump.retired == null);
    try std.testing.expect(plan.events[0].next_retired == null);
    try std.testing.expect(plan.events[1].next_retired == null);

    // A callback that fires after the last pump leaves its context linked;
    // the batch's retirement destroys it before the batch is freed, with
    // the retired contexts of a batch still in flight.
    var other: Dma.EventContext = .{ .request = undefined, .pjrt_event = null, .device_index = 0, .len = 64 };
    Dma.retireEvent(loader, &other);
    Dma.retireEvent(loader, &plan.events[0]);
    for (requests) |request| request.release();
    try std.testing.expect(batch.done.isSet());
    Dma.retireBatch(loader, batch);
    try std.testing.expect(device_pump.retired == null);
    try std.testing.expect(plan.events[0].next_retired == null);
    try std.testing.expect(other.next_retired == null);
    batch.destroy();
}

test "overlapping batches complete under concurrent claims and retirement" {
    const io = std.testing.io;
    const worker_count = 4;
    var fixture: TestLoader = undefined;
    try fixture.init(worker_count);
    defer fixture.deinit();
    const loader = &fixture.loader;

    const Worker = struct {
        fn run(loader_: *Loader) void {
            while (loader_.scheduler.waitForWork(loader_.io)) if (loader_.claimRequest()) |request| request.release();
        }
    };
    var group: std.Io.Group = .init;
    defer {
        loader.scheduler.fail(io);
        group.await(io) catch {};
    }
    for (0..worker_count) |_| try group.concurrent(io, Worker.run, .{loader});

    // Three batches in flight at a time, awaited newest first: a batch is
    // retired while later ones are still being claimed.
    for (0..70) |round| {
        var batches: [3]*Batch = undefined;
        var job_counts: [3]usize = undefined;
        for (&batches, &job_counts, 0..) |*batch, *job_count, offset| {
            job_count.* = (round * 3 + offset) % 7;
            batch.* = try publishTestBatch(&loader.scheduler, job_count.*);
        }
        var index = batches.len;
        while (index > 0) {
            index -= 1;
            const batch = batches[index];
            batch.done.waitUncancelable(io);
            Dma.retireBatch(loader, batch);
            batch.destroy();
        }
        try std.testing.expectEqual(@as(usize, 0), unclaimedJobs(&loader.scheduler));
    }
    // Every request released its credit before its batch completed; the
    // workers only hold one while a claim is in progress.
    loader.scheduler.fail(io);
    try group.await(io);
    try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
}

// Source read tests.

test "readFilePositionalAllV resumes short reads and stops at minimum" {
    const OneByteIo = struct {
        const file_end = 11;

        /// Reads one byte per call, the low byte of its offset, from a file
        /// that ends at `file_end`, and counts the calls in `userdata`.
        fn fileReadPositional(userdata: ?*anyopaque, _: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
            const calls: *usize = @ptrCast(@alignCast(userdata.?));
            calls.* += 1;
            if (offset >= file_end) return 0;
            for (data) |buffer| {
                if (buffer.len == 0) continue;
                buffer[0] = @truncate(offset);
                return 1;
            }
            return 0;
        }
    };
    var vtable = std.testing.io.vtable.*;
    vtable.fileReadPositional = OneByteIo.fileReadPositional;
    var calls: usize = 0;
    const io: std.Io = .{ .userdata = &calls, .vtable = &vtable };
    const file: std.Io.File = .{ .handle = 0, .flags = .{ .nonblocking = false } };

    var output: [5]u8 = @splat(0xaa);
    var buffers = [_][]u8{ output[0..1], output[1..1], output[1..3], output[3..5] };
    try std.testing.expectEqual(@as(u64, 4), try readFilePositionalAllV(io, file, .{
        .buffers = &buffers,
        .file_offset = 7,
        .minimum = 4,
    }));
    try std.testing.expectEqual(@as(usize, 4), calls);
    try std.testing.expectEqualSlices(u8, &.{ 7, 8, 9, 10, 0xaa }, &output);

    var past_end = [_][]u8{&output};
    try std.testing.expectError(error.UnexpectedEndOfFile, readFilePositionalAllV(io, file, .{
        .buffers = &past_end,
        .file_offset = 7,
        .minimum = output.len,
    }));
}

// Whole-loader tests.

/// Submits `specs`, which must fail with `expected`; a batch that went out
/// anyway is awaited before the test fails.
fn expectSubmitError(loader: *Loader, specs: []const LoadSpec, expected: anyerror) !void {
    const batch = loader.submit(specs, .none) catch |err| return std.testing.expectEqual(expected, err);
    loader.awaitBatch(batch) catch {};
    return error.TestUnexpectedResult;
}

test "loader releases the pinned set when its workers cannot start" {
    const allocator = std.testing.allocator;
    const platform = Platform.init(allocator, std.testing.io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, std.testing.io);
    // The testing io, but no worker starts: `create` fails after the carve,
    // the credits and the pumps, and unwinds every one.
    var vtable = std.testing.io.vtable.*;
    vtable.groupConcurrent = std.Io.failingGroupConcurrent;
    const io: std.Io = .{ .userdata = std.testing.io.userdata, .vtable = &vtable };
    const result: anyerror!void = if (Loader.create(allocator, io, platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off })) |loader| unexpected: {
        loader.destroy();
        break :unexpected {};
    } else |err| err;
    try std.testing.expectError(error.ConcurrencyUnavailable, result);
}

test "loader failures clean up before publication, after publication and during reading" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, io);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const contents = [_]u8{ 1, 2, 3, 4 };
    var path_buffer: [1024]u8 = undefined;
    const path = try writeTestFile(tmp.dir, io, "weights.bin", &contents, &path_buffer);
    var later_buffer: [1024]u8 = undefined;
    const later_path = try writeTestFile(tmp.dir, io, "weights.bin.later", &contents, &later_buffer);
    const sources = [_]safetensors.Tensor{
        .{ .file_uri = path, .name = "first", .shape = .init(.{4}, .u8), .offset = 0 },
        .{ .file_uri = later_path, .name = "later", .shape = .init(.{5}, .u8), .offset = 0 },
    };
    const parts = [_]LoadPart{ .whole(&sources[0]), .whole(&sources[1]) };

    // Device memory goes through blocks and DMA; host memory is written in
    // place by the workers, into views of it for `host_mapped`. All clean
    // up the same way.
    for ([_]Memory{ .default, .host_pinned, .host_mapped }) |memory| {
        // Planning allocates from the scheduler's allocator, whose
        // allocations fail in turn: the first file's planning fails before
        // any plan is published, then the later file's after the first
        // file's plan was. Past the last, planning succeeds and the read
        // fails: the later source ends after four of five bytes.
        var fail_index: usize = 0;
        while (true) : (fail_index += 1) {
            var outputs: [2]Buffer = @splat(.{
                ._platform = platform,
                ._shape = sources[0].shape,
                ._shards = .empty,
            });
            defer for (&outputs) |*output| output.deinit();
            var failing: std.testing.FailingAllocator = .init(allocator, .{ .fail_index = fail_index });
            const loader = try Loader.create(allocator, io, platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off });
            defer loader.destroy();
            loader.scheduler.allocator = failing.allocator();
            const specs = [_]LoadSpec{
                .{ .shape = sources[0].shape, .memory = memory, .output = &outputs[0], .parts = parts[0..1] },
                .{ .shape = sources[1].shape, .memory = memory, .output = &outputs[1], .parts = parts[1..2] },
            };

            if (loader.submit(&specs, .none)) |batch| {
                try std.testing.expectError(error.UnexpectedEndOfFile, loader.awaitBatch(batch));
            } else |err| try std.testing.expectEqual(error.OutOfMemory, err);
            try std.testing.expectEqual(@as(usize, 0), loader.scheduler.queue.len);
            // A worker the batch woke may still hold the credit it took for
            // a claim that finds nothing: every credit is free once the
            // workers stopped (`stopWorkers`).
            loader.stopWorkers();
            try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
            try std.testing.expectEqual(loader.read_width, loader.read_permits.permits);

            // Each failure fails the loader: a later submission gets it.
            try std.testing.expectEqual(@as(usize, 1), loader.batch_count);
            const expected: anyerror = if (failing.has_induced_failure) error.OutOfMemory else error.UnexpectedEndOfFile;
            try std.testing.expectError(expected, loader.checkOpen());
            try expectSubmitError(loader, specs[0..1], expected);
            if (!failing.has_induced_failure) break;
        }
    }
}

test "exactly the width of reads are in flight, and a read failing mid-load leaves nothing held" {
    const allocator = std.testing.allocator;
    const platform = Platform.init(allocator, std.testing.io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, std.testing.io);
    // Every source read holds for a moment and is counted; the one numbered
    // `fail_at` fails.
    const Reads = struct {
        var in_flight: std.atomic.Value(usize) = .init(0);
        var peak: std.atomic.Value(usize) = .init(0);
        var started: std.atomic.Value(usize) = .init(0);
        var fail_at: usize = std.math.maxInt(usize);

        fn readPositional(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
            _ = peak.fetchMax(in_flight.fetchAdd(1, .acq_rel) + 1, .acq_rel);
            defer _ = in_flight.fetchSub(1, .acq_rel);
            std.testing.io.sleep(.fromMilliseconds(5), .awake) catch {};
            if (started.fetchAdd(1, .acq_rel) == fail_at) return error.InputOutput;
            return std.testing.io.vtable.fileReadPositional(userdata, file, data, offset);
        }
    };
    var vtable = std.testing.io.vtable.*;
    vtable.fileReadPositional = Reads.readPositional;
    const io: std.Io = .{ .userdata = std.testing.io.userdata, .vtable = &vtable };

    // Sixteen tensors with gaps between them: a read, and a job, each.
    const tensors = 16;
    var contents: [tensors * 8]u8 = undefined;
    for (&contents, 0..) |*byte, index| byte.* = @truncate(index);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buffer: [1024]u8 = undefined;
    const path = try writeTestFile(tmp.dir, std.testing.io, "weights.bin", &contents, &path_buffer);
    var sources: [tensors]safetensors.Tensor = undefined;
    var parts: [tensors]LoadPart = undefined;
    var specs: [tensors]LoadSpec = undefined;
    var outputs: [tensors]Buffer = undefined;
    for (&sources, &parts, &specs, &outputs, 0..) |*source, *part, *spec, *output, index| {
        source.* = .{ .file_uri = path, .name = "t", .shape = .init(.{4}, .u8), .offset = index * 8 };
        part.* = .whole(source);
        spec.* = .{ .shape = source.shape, .memory = .default, .output = output, .parts = part[0..1] };
    }

    for ([_]?usize{ null, 5 }) |fail_at| {
        for (&outputs) |*output| output.* = .{ ._platform = platform, ._shape = sources[0].shape, ._shards = .empty };
        defer for (&outputs) |*output| output.deinit();
        // `destroy` returns: no worker waits for a credit or a permit.
        const loader = try Loader.create(allocator, io, platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off });
        defer loader.destroy();
        try std.testing.expectEqual(@as(usize, 2), loader.read_width);
        Reads.in_flight = .init(0);
        Reads.peak = .init(0);
        Reads.started = .init(0);
        Reads.fail_at = fail_at orelse std.math.maxInt(usize);
        const batch = try loader.submit(&specs, .none);
        if (fail_at == null) {
            try loader.awaitBatch(batch);
            // Three workers, two permits.
            try std.testing.expectEqual(@as(usize, tensors), Reads.started.load(.acquire));
            try std.testing.expectEqual(loader.read_width, Reads.peak.load(.acquire));
            try testing.expectShards(allocator, std.testing.io, &outputs[tensors - 1], contents[(tensors - 1) * 8 ..][0..4], .default);
        } else {
            try std.testing.expectError(error.InputOutput, loader.awaitBatch(batch));
            // The reads stopped at the failure.
            try std.testing.expect(Reads.started.load(.acquire) < tensors);
        }
        try std.testing.expectEqual(@as(usize, 0), loader.scheduler.queue.len);
        // A worker the batch woke may still hold the credit it took for a
        // claim that finds nothing: every credit is free once the workers
        // stopped (`stopWorkers`).
        loader.stopWorkers();
        try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
        try std.testing.expectEqual(loader.read_width, loader.read_permits.permits);
    }
}

test "a default-memory output a failed load left unfinished reports an error on every device" {
    const allocator = std.testing.allocator;
    // On the accelerator when it has two devices: each plugin's transfer
    // manager errors the buffers it leaves unfinished.
    var devices: testing.Devices = try .init(allocator, std.testing.io, 2);
    defer devices.deinit();
    if (!backend.loadsDirect(devices.platform)) return error.SkipZigTest;
    const platform = devices.platform;
    // The read reaching the last request fails.
    const Reads = struct {
        var fail_from: u64 = std.math.maxInt(u64);

        fn readPositional(userdata: ?*anyopaque, file: std.Io.File, data: []const []u8, offset: u64) std.Io.File.ReadPositionalError!usize {
            if (offset >= fail_from) return error.InputOutput;
            return std.testing.io.vtable.fileReadPositional(userdata, file, data, offset);
        }
    };
    var vtable = std.testing.io.vtable.*;
    vtable.fileReadPositional = Reads.readPositional;
    const io: std.Io = .{ .userdata = std.testing.io.userdata, .vtable = &vtable };
    const loader = try Loader.create(allocator, io, platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off });
    defer loader.destroy();

    // A replicated tensor of three requests, a job each: no device's last
    // piece goes out.
    const request_size = loader.plan_config.request_size;
    const contents = try allocator.alloc(u8, 3 * request_size);
    defer allocator.free(contents);
    testing.pattern(contents, 1);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buffer: [1024]u8 = undefined;
    const path = try writeTestFile(tmp.dir, std.testing.io, "weights.bin", contents, &path_buffer);
    var source: safetensors.Tensor = .{ .file_uri = path, .name = "t", .shape = .init(.{contents.len}, .u8), .offset = 0 };
    var part: LoadPart = .whole(&source);
    var output: Buffer = .{ ._platform = platform, ._shape = source.shape, ._shards = .empty };
    defer output.deinit();
    const spec: LoadSpec = .{ .shape = source.shape, .memory = .default, .output = &output, .parts = (&part)[0..1] };

    Reads.fail_from = 2 * request_size;
    defer Reads.fail_from = std.math.maxInt(u64);
    const batch = try loader.submit((&spec)[0..1], .none);
    try std.testing.expectError(error.InputOutput, loader.awaitBatch(batch));
    // The failing job created the buffers before its read. Each one is
    // ready, with an error, once the batch is retired: a success would
    // hand out a buffer missing its last request, a pending one would hang
    // its first user.
    const placed = platform.placedShape(source.shape);
    try std.testing.expectEqual(placed._sharding.mesh.?.devicesInCanonicalOrder().len, output._shards.len);
    for (output._shards.constSlice()) |shard| {
        const event = shard.readyEvent(platform.pjrt_api);
        defer event.deinit(platform.pjrt_api);
        try std.testing.expect(event.isReady(platform.pjrt_api));
        const err = event.getEventError(platform.pjrt_api) orelse return error.TestUnexpectedResult;
        err.deinit(platform.pjrt_api);
    }
}

test "whole tensors load on four devices, sharded by rows or columns, replicated, or joined from two files" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var devices: testing.Devices = try .init(allocator, io, 4);
    defer devices.deinit();
    if (!backend.loadsDirect(devices.platform)) return error.SkipZigTest;
    const mesh = try devices.mesh("tp");

    // Rows of 32 bytes, 16 per device; rows cut into four pieces of 8
    // bytes, one per device; a table on every device; and a tensor whose
    // rows continue in a second file.
    var rows: [64 * 32]u8 = undefined;
    var cols: [1024 * 32]u8 = undefined;
    var table: [3000 * 4]u8 = undefined;
    var tail: [64 * 32]u8 = undefined;
    testing.pattern(&rows, 1);
    testing.pattern(&cols, 2);
    testing.pattern(&table, 3);
    testing.pattern(&tail, 4);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "first.safetensors", &registry, &.{
        .{ .name = "rows", .dtype = "U16", .dims = &.{ 64, 16 }, .bytes = &rows },
        .{ .name = "cols", .dtype = "U16", .dims = &.{ 1024, 16 }, .bytes = &cols },
        .{ .name = "table", .dtype = "U8", .dims = &.{ 3000, 4 }, .bytes = &table },
    });
    try testing.writeSafetensors(allocator, io, tmp.dir, "second.safetensors", &registry, &.{
        .{ .name = "tail", .dtype = "U16", .dims = &.{ 64, 16 }, .bytes = &tail },
    });
    var joined: [rows.len + tail.len]u8 = undefined;
    @memcpy(joined[0..rows.len], &rows);
    @memcpy(joined[rows.len..], &tail);
    const parts = [_]LoadPart{
        .whole(registry.tensors.getPtr("rows").?),
        .whole(registry.tensors.getPtr("cols").?),
        .whole(registry.tensors.getPtr("table").?),
        // rows again, then tail after it: the first file's run overlaps.
        .whole(registry.tensors.getPtr("rows").?),
        .{ .source = registry.tensors.getPtr("tail").?, .lattice = .{ .dst_offset = rows.len, .width = tail.len } },
    };
    var outputs: [4]Buffer = undefined;
    const specs = [_]LoadSpec{
        .{ .shape = Shape.init(.{ .row = 64, .col = 16 }, .u16).withPartitioning(&mesh, .{ .row = .model }), .memory = .default, .output = &outputs[0], .parts = parts[0..1] },
        .{ .shape = Shape.init(.{ .row = 1024, .col = 16 }, .u16).withPartitioning(&mesh, .{ .col = .model }), .memory = .default, .output = &outputs[1], .parts = parts[1..2] },
        .{ .shape = Shape.init(.{ .row = 3000, .col = 4 }, .u8).withPartitioning(&mesh, .{}), .memory = .default, .output = &outputs[2], .parts = parts[2..3] },
        .{ .shape = Shape.init(.{ .row = 128, .col = 16 }, .u16).withPartitioning(&mesh, .{ .row = .model }), .memory = .default, .output = &outputs[3], .parts = parts[3..5] },
    };
    const globals = [_][]const u8{ &rows, &cols, &table, &joined };

    // Blocks of 4 KiB and requests of two: the first file's run is cut into
    // jobs, and the jobs' transfers at block ends.
    const loader = try Loader.create(allocator, io, devices.platform, .{
        .read_parallelism = 2,
        .read_hints = .{ .read_chunk_size = 8192, .high_latency = false },
        .dma_block_size = 4096,
        .direct_io = .off,
    });
    defer loader.destroy();
    const batch = try loader.submit(&specs, .none);
    var jobs: usize = 0;
    for (batch.plans.items) |plan| jobs += plan.jobs.len;
    try loader.awaitBatch(batch);
    defer for (&outputs) |*output| output.deinit();
    for (&outputs, globals) |*output, global| try testing.expectShards(allocator, io, output, global, .default);
    // 46,816 bytes in the first file, 2,048 in the second.
    try std.testing.expectEqual(@as(usize, 6 + 1), jobs);
    // Every credit is free once the workers stopped (`stopWorkers`).
    loader.stopWorkers();
    try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
}

test "a submit the loader fails between its open check and its first publish returns that failure" {
    const io = std.testing.io;
    const platform = Platform.init(std.testing.allocator, io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(std.testing.allocator, io);
    // Fails the loader in the submitting task's next allocation: after
    // `submit`'s open check and before its first publish, where a worker of
    // an older batch can fail it and the scheduler then answers `Canceled`.
    const FailNextAllocation = struct {
        parent: std.mem.Allocator,
        loader: *Loader = undefined,
        thread: std.Thread.Id = undefined,
        armed: std.atomic.Value(bool) = .init(false),

        fn arm(self: *@This(), loader: *Loader) void {
            self.loader = loader;
            self.thread = std.Thread.getCurrentId();
            self.armed.store(true, .release);
        }

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
        }

        fn alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            // The workers allocate on threads of their own.
            if (self.armed.load(.acquire) and self.thread == std.Thread.getCurrentId()) {
                self.armed.store(false, .monotonic);
                self.loader.recordError(error.UnexpectedEndOfFile, "an older batch's read", .{});
            }
            return self.parent.rawAlloc(len, alignment, ret_addr);
        }

        fn resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.parent.rawResize(memory, alignment, new_len, ret_addr);
        }

        fn remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            return self.parent.rawRemap(memory, alignment, new_len, ret_addr);
        }

        fn free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.parent.rawFree(memory, alignment, ret_addr);
        }
    };
    var failing: FailNextAllocation = .{ .parent = std.testing.allocator };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buffer: [1024]u8 = undefined;
    const path = try writeTestFile(tmp.dir, io, "weights.bin", &.{ 1, 2, 3, 4 }, &path_buffer);
    var source: safetensors.Tensor = .{ .file_uri = path, .name = "x", .shape = .init(.{4}, .u8), .offset = 0 };
    var output: Buffer = .{ ._platform = platform, ._shape = source.shape, ._shards = .empty };
    defer output.deinit();
    const loader = try Loader.create(failing.allocator(), io, platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off });
    defer loader.destroy();
    const parts = [_]LoadPart{.whole(&source)};
    failing.arm(loader);
    try expectSubmitError(loader, &.{.{ .shape = source.shape, .memory = .default, .output = &output, .parts = &parts }}, error.UnexpectedEndOfFile);
}

test "source slots keep their own copy of each path" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, io);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const contents = [_]u8{ 1, 2, 3, 4 };
    var path_buffer: [1024]u8 = undefined;
    const path = try writeTestFile(tmp.dir, io, "weights.bin", &contents, &path_buffer);
    const loader = try Loader.create(allocator, io, platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off });
    defer loader.destroy();
    // Each submission names the file through a string of its own, freed
    // right after the submit: workers open the file through its slot.
    for (0..2) |_| {
        const uri = try allocator.dupe(u8, path);
        var source: safetensors.Tensor = .{ .file_uri = uri, .name = "x", .shape = .init(.{4}, .u8), .offset = 0 };
        var output: Buffer = .{ ._platform = platform, ._shape = source.shape, ._shards = .empty };
        defer output.deinit();
        const parts = [_]LoadPart{.whole(&source)};
        const submitted = loader.submit(&.{.{ .shape = source.shape, .memory = .default, .output = &output, .parts = &parts }}, .none);
        allocator.free(uri);
        try loader.awaitBatch(try submitted);
        try testing.expectShards(allocator, io, &output, &contents, .default);
    }
    // The testing allocator overwrites freed bytes: a slot keyed by the
    // first string would miss the second lookup.
    try std.testing.expectEqual(@as(usize, 1), loader.source_slots.slots.count());
}

test "direct I/O loads unaligned and EOF-cut dma_read and host_bounce tensors through VFS without demoting" {
    const alignment = VFS.direct_io_alignment;
    if (alignment == 0) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var devices: testing.Devices = try .init(allocator, io, 2);
    defer devices.deinit();
    if (!backend.loadsDirect(devices.platform)) return error.SkipZigTest;
    const mesh = try devices.mesh("tp");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Three tensors at unaligned offsets, ending mid-block at EOF so the
    // widened O_DIRECT reads extend past EOF (read.len > read.minimum_len),
    // exercising both `dma_read` and `host_bounce`.
    const first_offset = 137;
    const first_len = 2 * alignment + 512;
    const second_offset = first_offset + first_len + 99;
    const second_len = 2 * alignment + 333;
    const third_offset = second_offset + second_len + 77;
    const third_len = alignment + 211;
    const file_len = third_offset + third_len;
    const contents = try allocator.alloc(u8, file_len);
    defer allocator.free(contents);
    testing.pattern(contents, 91);

    var path_buffer: [std.fs.max_path_bytes]u8 = undefined;
    const path = try writeTestFile(tmp.dir, io, "direct_eof.bin", contents, &path_buffer);

    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    const vfs_io = vfs.io();

    // Skip cleanly only if the test filesystem itself refuses O_DIRECT.
    {
        const probe = try std.Io.Dir.cwd().openFile(vfs_io, path, .{ .mode = .read_only });
        defer probe.close(vfs_io);
        if (!vfs.useDirectIo(probe, .on)) return error.SkipZigTest;
    }

    const block_size = 2 * alignment;
    const request_size = 4 * alignment;
    const loader = try Loader.create(allocator, vfs_io, devices.platform, .{
        .read_parallelism = 2,
        .read_hints = .{ .read_chunk_size = request_size, .high_latency = false },
        .dma_block_size = block_size,
        .direct_io = .on,
    });
    defer loader.destroy();

    const first_source: safetensors.Tensor = .{
        .file_uri = path,
        .name = "first",
        .shape = .init(.{ .row = 2, .col = first_len / 2 }, .u8),
        .offset = first_offset,
    };
    const second_source: safetensors.Tensor = .{
        .file_uri = path,
        .name = "second",
        .shape = .init(.{second_len}, .u8),
        .offset = second_offset,
    };
    const third_source: safetensors.Tensor = .{
        .file_uri = path,
        .name = "third",
        .shape = .init(.{third_len}, .u8),
        .offset = third_offset,
    };
    const parts = [_]LoadPart{ .whole(&first_source), .whole(&second_source), .whole(&third_source) };
    var outputs: [3]Buffer = undefined;
    const specs = [_]LoadSpec{
        .{
            .shape = first_source.shape.withPartitioning(&mesh, .{ .row = .model }),
            .memory = .default,
            .output = &outputs[0],
            .parts = parts[0..1],
        },
        .{
            .shape = second_source.shape,
            .memory = .default,
            .output = &outputs[1],
            .parts = parts[1..2],
        },
        .{
            .shape = third_source.shape,
            .memory = .host_pinned,
            .output = &outputs[2],
            .parts = parts[2..3],
        },
    };
    const batch = try loader.submit(&specs, .none);
    const plan = batch.plans.items[0];
    var saw_dma_read_eof = false;
    var saw_host_bounce_eof = false;
    for (plan.jobs) |job| switch (job.kind) {
        .dma_read => |read| if (read.len > read.minimum_len) {
            saw_dma_read_eof = true;
        },
        .host_bounce => |read| if (read.len > read.minimum_len) {
            saw_host_bounce_eof = true;
        },
        else => {},
    };
    try std.testing.expect(saw_dma_read_eof);
    try std.testing.expect(saw_host_bounce_eof);
    try loader.awaitBatch(batch);
    defer for (&outputs) |*output| output.deinit();

    try testing.expectShards(allocator, io, &outputs[0], contents[first_offset..][0..first_len], .default);
    try testing.expectShards(allocator, io, &outputs[1], contents[second_offset..][0..second_len], .default);
    try testing.expectShards(allocator, io, &outputs[2], contents[third_offset..][0..third_len], .host_pinned);

    const slot = loader.source_slots.slots.get(path).?;
    try std.testing.expectEqual(@as(?usize, alignment), slot.alignment);
    // Verify the O_DIRECT handle never demoted to buffered during the EOF-cut reads.
    try std.testing.expect(vfs.useDirectIo(slot.file.readyValue().?.*, .on));
}

test "column-sharded tensors load as one DMA piece per device and block, read exact or widened" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var devices: testing.Devices = try .init(allocator, io, 4);
    defer devices.deinit();
    if (!backend.loadsDirect(devices.platform)) return error.SkipZigTest;
    const mesh = try devices.mesh("tp");

    // Rows of 32 bytes, 8 per device; then 12,000 one-byte pieces, more
    // than one vectored read takes.
    var rows: [64 * 32]u8 = undefined;
    var cols: [1024 * 32]u8 = undefined;
    var narrow: [3000 * 4]u8 = undefined;
    testing.pattern(&rows, 1);
    testing.pattern(&cols, 2);
    testing.pattern(&narrow, 3);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "staged.safetensors", &registry, &.{
        .{ .name = "rows", .dtype = "U16", .dims = &.{ 64, 16 }, .bytes = &rows },
        .{ .name = "cols", .dtype = "U16", .dims = &.{ 1024, 16 }, .bytes = &cols },
        .{ .name = "narrow", .dtype = "U8", .dims = &.{ 3000, 4 }, .bytes = &narrow },
    });
    const names = [_][]const u8{ "rows", "cols", "narrow" };
    const shapes = [_]Shape{
        Shape.init(.{ .row = 64, .col = 16 }, .u16).withPartitioning(&mesh, .{ .row = .model }),
        Shape.init(.{ .row = 1024, .col = 16 }, .u16).withPartitioning(&mesh, .{ .col = .model }),
        Shape.init(.{ .row = 3000, .col = 4 }, .u8).withPartitioning(&mesh, .{ .col = .model }),
    };
    const globals = [_][]const u8{ &rows, &cols, &narrow };
    const row_pieces = 1024 * 4 + 3000 * 4;

    for ([_]usize{ 0, 64 }) |alignment| {
        var parts: [names.len]LoadPart = undefined;
        var specs: [names.len]LoadSpec = undefined;
        var outputs: [names.len]Buffer = undefined;
        for (&parts, &specs, &outputs, names, shapes) |*part, *spec, *output, name, shape| {
            part.* = .whole(registry.tensors.getPtr(name).?);
            spec.* = .{ .shape = shape, .memory = .default, .output = output, .parts = part[0..1] };
        }
        const loader = try Loader.create(allocator, io, devices.platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off });
        defer loader.destroy();
        loader.reads.alignment = alignment;
        const batch = try loader.submit(&specs, .none);
        // Every plan is published once `submit` returns.
        var staged_jobs: usize = 0;
        var submissions: usize = 0;
        for (batch.plans.items) |plan| {
            for (plan.jobs) |job| staged_jobs += @intFromBool(job.kind == .dma_land);
            submissions += plan.events.len;
        }
        try loader.awaitBatch(batch);
        defer for (&outputs) |*output| output.deinit();
        for (&outputs, globals) |*output, global| try testing.expectShards(allocator, io, output, global, .default);
        try std.testing.expect(staged_jobs >= 1);
        try std.testing.expect(submissions < row_pieces / 100);
        // Every credit is free once the workers stopped (`stopWorkers`).
        loader.stopWorkers();
        try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));
    }
}

test "a strided part of a remote file is checked against its exact source range" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, io);
    var bytes: [128 * 128]u8 = undefined;
    testing.pattern(&bytes, 1);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var registry: safetensors.TensorRegistry = .init(allocator);
    defer registry.deinit();
    try testing.writeSafetensors(allocator, io, tmp.dir, "square.safetensors", &registry, &.{
        .{ .name = "square", .dtype = "U8", .dims = &.{ 128, 128 }, .bytes = &bytes },
    });
    var vfs: VFS = try .init(allocator, io);
    defer vfs.deinit();
    // The same file through a registered scheme: a remote file, read exact.
    try vfs.registerBackend("remote", .{ .io = io, .read_hints = .remote });
    const local = registry.tensors.get("square").?;
    var remote = local;
    var uri_buffer: [1100]u8 = undefined;
    remote.file_uri = try std.fmt.bufPrint(&uri_buffer, "remote://{s}", .{local.file_uri});
    std.debug.assert(local.offset % 4096 != 0);

    var transposed: [128 * 128]u8 = undefined;
    for (0..128) |column| {
        for (0..128) |row| transposed[column * 128 + row] = bytes[row * 128 + column];
    }
    // Transposed: its source read whole by every job, a request exactly,
    // at an offset off the direct I/O alignment.
    const dims = [_]backend.Lattice.Dim{
        .{ .count = 128, .src_stride = 1, .dst_stride = 128 },
        .{ .count = 128, .src_stride = 128, .dst_stride = 1 },
    };
    const loader = try Loader.create(allocator, vfs.io(), platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .auto });
    defer loader.destroy();
    try std.testing.expectEqual(VFS.direct_io_alignment, loader.reads.alignment);
    loader.plan_config.request_size = bytes.len;

    var output: Buffer = undefined;
    const part: LoadPart = .{ .source = &remote, .lattice = .{ .width = 1, .dims = &dims } };
    const fit = loader.stridedRead(part);
    try std.testing.expectEqual(fit.limit, fit.read);
    const spec: LoadSpec = .{ .shape = .init(.{ 128, 128 }, .u8), .memory = .default, .output = &output, .parts = (&part)[0..1] };
    try loader.awaitBatch(try loader.submit(&.{spec}, .none));
    defer output.deinit();
    try testing.expectShards(allocator, io, &output, &transposed, .default);

    // A local file may be read directly: its range widened to the alignment
    // no longer fits.
    if (VFS.direct_io_alignment != 0) {
        const local_part: LoadPart = .{ .source = &local, .lattice = .{ .width = 1, .dims = &dims } };
        const widened = loader.stridedRead(local_part);
        try std.testing.expect(widened.read > widened.limit);
    }
}

test "randomized planner property test matches a byte-by-byte oracle" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var prng: std.Random.DefaultPrng = .init(0x5a4d4c_2612);
    const rng = prng.random();

    const file_count = 3;
    const file_size = 512;
    var file_bytes: [file_count][file_size]u8 = undefined;
    for (&file_bytes, 0..) |*buf, f| testing.pattern(buf, @intCast(11 + f * 7));

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var paths: [file_count][std.Io.Dir.max_path_bytes]u8 = undefined;
    var slots: [file_count]SourceSlot = undefined;
    var opened: usize = 0;
    defer for (slots[0..opened]) |*slot| slot.deinit(io);
    const file_names = [_][]const u8{ "f0.bin", "f1.bin", "f2.bin" };
    for (&slots, &paths, file_names, &file_bytes) |*slot, *path, name, *bytes| {
        slot.* = .{ .uri = try writeTestFile(tmp.dir, io, name, bytes, path) };
        opened += 1;
    }

    var fixture: TestLoader = undefined;
    try fixture.init(1);
    defer fixture.deinit();
    const loader = &fixture.loader;

    const device_counts = [_]usize{ 1, 2, 4 };
    const alignments = [_]usize{ 0, 16, 32 };
    const block_sizes = [_]usize{ 32, 64 };
    const request_sizes = [_]usize{ 128, 256 };

    for (device_counts) |device_count| {
        var devices: testing.Devices = try .init(allocator, io, device_count);
        defer devices.deinit();
        const mesh = try devices.mesh("tp");

        for (0..12) |trial| {
            const alignment = alignments[rng.uintLessThan(usize, alignments.len)];
            const block_size = block_sizes[rng.uintLessThan(usize, block_sizes.len)];
            const request_size = request_sizes[rng.uintLessThan(usize, request_sizes.len)];
            const staging_gain: usize = if (trial % 2 == 0) 1 else std.math.maxInt(usize);
            loader.plan_config = .{
                .block_size = block_size,
                .request_size = request_size,
                .minimum_staging_gain = staging_gain,
            };

            var arena: std.heap.ArenaAllocator = .init(allocator);
            defer arena.deinit();
            const aa = arena.allocator();

            // Each trial mixes 4 destinations:
            // 0: composite contiguous parts with random gaps/tail (plain/staged DMA)
            // 1: column-sharded single/multi-part DMA (exercises staging + cuts)
            // 2: gathered row interleave across multiple files with zero gaps
            // 3: gathered strided transpose or broadcast with zero tail
            const dest_count = 4;
            const destinations = try aa.alloc(Destination, dest_count);
            const outputs = try aa.alloc(Buffer, dest_count);
            const expected = try aa.alloc([]u8, dest_count);
            var parts_list: std.ArrayList(Part) = .empty;

            // Destination 0: composite contiguous [rows, 16] u8
            const d0_rows: i64 = 12;
            const d0_raw = Shape.init(.{ .row = d0_rows, .col = 16 }, .u8);
            const d0_shape = if (device_count == 1)
                d0_raw.withPartitioning(devices.platform.replicated_mesh, .{})
            else if (trial % 3 == 0)
                d0_raw.withPartitioning(&mesh, .{ .row = .model })
            else if (trial % 3 == 1)
                d0_raw.withPartitioning(&mesh, .{ .col = .model })
            else
                d0_raw.withPartitioning(devices.platform.replicated_mesh, .{});
            const d0_total: usize = @intCast(d0_shape.byteSize());
            expected[0] = try aa.alloc(u8, d0_total);
            @memset(expected[0], 0);
            const d0_part_start = parts_list.items.len;
            var cursor: u64 = 0;
            while (cursor < d0_total) {
                const gap = rng.uintLessThan(u64, 24);
                cursor += gap;
                if (cursor >= d0_total) break;
                const width = @min(d0_total - cursor, 1 + rng.uintLessThan(u64, 48));
                const f = rng.uintLessThan(usize, file_count);
                const file_off = rng.uintLessThan(u64, file_size - width);
                const src = try aa.create(safetensors.Tensor);
                src.* = .{ .file_uri = slots[f].uri, .name = "d0", .shape = .init(.{width}, .u8), .offset = file_off };
                try parts_list.append(aa, .{
                    .source = src,
                    .source_slot = &slots[f],
                    .destination = &destinations[0],
                    .lattice = .{ .dst_offset = cursor, .width = width },
                });
                @memcpy(expected[0][@intCast(cursor)..][0..@intCast(width)], file_bytes[f][@intCast(file_off)..][0..@intCast(width)]);
                cursor += width;
            }
            if (parts_list.items.len == d0_part_start) {
                const src = try aa.create(safetensors.Tensor);
                src.* = .{ .file_uri = slots[0].uri, .name = "d0_fb", .shape = .init(.{16}, .u8), .offset = 7 };
                try parts_list.append(aa, .{
                    .source = src,
                    .source_slot = &slots[0],
                    .destination = &destinations[0],
                    .lattice = .{ .dst_offset = 0, .width = 16 },
                });
                @memcpy(expected[0][0..16], file_bytes[0][7..23]);
            }
            const d0_part_end = parts_list.items.len;

            // Destination 1: column-sharded [16, 16] u8 from 2 adjacent/disjoint segments
            const d1_raw = Shape.init(.{ .row = 16, .col = 16 }, .u8);
            const d1_shape = if (device_count == 1)
                d1_raw.withPartitioning(devices.platform.replicated_mesh, .{})
            else
                d1_raw.withPartitioning(&mesh, .{ .col = .model });
            expected[1] = try aa.alloc(u8, @intCast(d1_shape.byteSize()));
            @memset(expected[1], 0);
            const d1_part_start = parts_list.items.len;
            const d1_split = 64 + rng.uintLessThan(u64, 128);
            const d1_f0 = rng.uintLessThan(usize, file_count);
            const d1_off0 = rng.uintLessThan(u64, file_size - d1_split);
            const d1_src0 = try aa.create(safetensors.Tensor);
            d1_src0.* = .{ .file_uri = slots[d1_f0].uri, .name = "d1a", .shape = .init(.{d1_split}, .u8), .offset = d1_off0 };
            try parts_list.append(aa, .{
                .source = d1_src0,
                .source_slot = &slots[d1_f0],
                .destination = &destinations[1],
                .lattice = .{ .dst_offset = 0, .width = d1_split },
            });
            @memcpy(expected[1][0..@intCast(d1_split)], file_bytes[d1_f0][@intCast(d1_off0)..][0..@intCast(d1_split)]);
            const d1_rest = 256 - d1_split;
            const d1_f1 = if (trial % 2 == 0) d1_f0 else rng.uintLessThan(usize, file_count);
            const d1_off1 = if (trial % 2 == 0 and d1_off0 + 256 <= file_size) d1_off0 + d1_split else rng.uintLessThan(u64, file_size - d1_rest);
            const d1_src1 = try aa.create(safetensors.Tensor);
            d1_src1.* = .{ .file_uri = slots[d1_f1].uri, .name = "d1b", .shape = .init(.{d1_rest}, .u8), .offset = d1_off1 };
            try parts_list.append(aa, .{
                .source = d1_src1,
                .source_slot = &slots[d1_f1],
                .destination = &destinations[1],
                .lattice = .{ .dst_offset = d1_split, .width = d1_rest },
            });
            @memcpy(expected[1][@intCast(d1_split)..][0..@intCast(d1_rest)], file_bytes[d1_f1][@intCast(d1_off1)..][0..@intCast(d1_rest)]);
            const d1_part_end = parts_list.items.len;

            // Destination 2: gathered 2-file row interleave with optional gap row: [24, 8] u8 (192 bytes)
            const d2_raw = Shape.init(.{ .row = 24, .col = 8 }, .u8);
            const d2_shape = if (device_count == 1)
                d2_raw.withPartitioning(devices.platform.replicated_mesh, .{})
            else if (trial % 2 == 0)
                d2_raw.withPartitioning(&mesh, .{ .row = .model })
            else
                d2_raw.withPartitioning(&mesh, .{ .col = .model });
            expected[2] = try aa.alloc(u8, @intCast(d2_shape.byteSize()));
            @memset(expected[2], 0);
            const d2_part_start = parts_list.items.len;
            const d2_stride: u64 = if (trial % 2 == 0) 24 else 16; // 24 leaves every 3rd row zero
            const d2_count: u64 = if (d2_stride == 24) 8 else 12;
            const d2_dims = try aa.dupe(backend.Lattice.Dim, &.{.{ .count = d2_count, .src_stride = 8, .dst_stride = d2_stride }});
            for (0..2) |member| {
                const f = (trial + member) % file_count;
                const off = rng.uintLessThan(u64, file_size - d2_count * 8);
                const src = try aa.create(safetensors.Tensor);
                src.* = .{ .file_uri = slots[f].uri, .name = "d2", .shape = .init(.{ d2_count, 8 }, .u8), .offset = off };
                const lattice: backend.Lattice = .{ .dst_offset = @as(u64, member) * 8, .width = 8, .dims = d2_dims };
                try parts_list.append(aa, .{
                    .source = src,
                    .source_slot = &slots[f],
                    .destination = &destinations[2],
                    .lattice = lattice,
                });
                var cur: backend.Lattice.Cursor = .init(lattice, .{ .first = 0, .end = lattice.runs() });
                while (cur.next()) |run| {
                    @memcpy(expected[2][@intCast(run.dst)..][0..@intCast(lattice.width)], file_bytes[f][@intCast(off + run.src)..][0..@intCast(lattice.width)]);
                }
            }
            const d2_part_end = parts_list.items.len;

            // Destination 3: gathered transpose or broadcast fitting in a single aligned read
            const d3_raw = Shape.init(.{ .row = 8, .col = 8 }, .u8);
            const d3_shape = if (device_count == 1)
                d3_raw.withPartitioning(devices.platform.replicated_mesh, .{})
            else
                d3_raw.withPartitioning(&mesh, .{ .col = .model });
            expected[3] = try aa.alloc(u8, @intCast(d3_shape.byteSize()));
            @memset(expected[3], 0);
            const d3_part_start = parts_list.items.len;
            const d3_f = rng.uintLessThan(usize, file_count);
            if (trial % 2 == 0) {
                // Transpose [4, 8] u8 -> [8, 4] placed in top half of [8, 8] (rows 0..4, 8 bytes/row -> wait: [6, 8] from [8, 6] transpose = 48 bytes, fits in 128-2*32=64)
                const off = rng.uintLessThan(u64, file_size - 48);
                const src = try aa.create(safetensors.Tensor);
                src.* = .{ .file_uri = slots[d3_f].uri, .name = "d3_t", .shape = .init(.{ 8, 6 }, .u8), .offset = off };
                const dims = try aa.dupe(backend.Lattice.Dim, &.{
                    .{ .count = 6, .src_stride = 1, .dst_stride = 8 },
                    .{ .count = 8, .src_stride = 6, .dst_stride = 1 },
                });
                const lattice: backend.Lattice = .{ .dst_offset = 8, .width = 1, .dims = dims };
                try parts_list.append(aa, .{
                    .source = src,
                    .source_slot = &slots[d3_f],
                    .destination = &destinations[3],
                    .lattice = lattice,
                });
                var cur: backend.Lattice.Cursor = .init(lattice, .{ .first = 0, .end = lattice.runs() });
                while (cur.next()) |run| {
                    expected[3][@intCast(run.dst)] = file_bytes[d3_f][@intCast(off + run.src)];
                }
            } else {
                // Broadcast 4-byte pattern 16 times across destination 3
                const off = rng.uintLessThan(u64, file_size - 4);
                const src = try aa.create(safetensors.Tensor);
                src.* = .{ .file_uri = slots[d3_f].uri, .name = "d3_b", .shape = .init(.{4}, .u8), .offset = off };
                const dims = try aa.dupe(backend.Lattice.Dim, &.{.{ .count = 16, .src_stride = 0, .dst_stride = 4 }});
                const lattice: backend.Lattice = .{ .dst_offset = 0, .width = 4, .dims = dims };
                try parts_list.append(aa, .{
                    .source = src,
                    .source_slot = &slots[d3_f],
                    .destination = &destinations[3],
                    .lattice = lattice,
                });
                var cur: backend.Lattice.Cursor = .init(lattice, .{ .first = 0, .end = lattice.runs() });
                while (cur.next()) |run| {
                    @memcpy(expected[3][@intCast(run.dst)..][0..4], file_bytes[d3_f][@intCast(off + run.src)..][0..4]);
                }
            }
            const d3_part_end = parts_list.items.len;

            const parts = parts_list.items;
            const shapes = [_]Shape{ d0_shape, d1_shape, d2_shape, d3_shape };
            const ranges = [_][2]usize{
                .{ d0_part_start, d0_part_end },
                .{ d1_part_start, d1_part_end },
                .{ d2_part_start, d2_part_end },
                .{ d3_part_start, d3_part_end },
            };
            const gathered = [_]bool{ false, false, true, true };
            for (destinations, outputs, shapes, ranges, gathered) |*dest, *out, shape, r, is_gathered| {
                dest.* = .{
                    .shape = shape,
                    .grid = .init(devices.platform, shape),
                    .memory = .default,
                    .output = out,
                    .parts = parts[r[0]..r[1]],
                    .gathered = is_gathered,
                    .unread_bytes = .init(shape.byteSize()),
                    .progress = .none,
                };
            }

            const order = try Planner.sortedPartOrder(allocator, parts);
            defer allocator.free(order);
            var plans: std.ArrayList(*Plan) = .empty;
            var file_start: usize = 0;
            while (file_start < order.len) {
                const file_end = Planner.fileGroupEnd(parts, order, file_start);
                const plan = try prepareTestPlan(&arena, parts, order[file_start..file_end], loader.plan_config, alignment);
                try plans.append(aa, plan);
                file_start = file_end;
            }

            const zeros = try aa.alloc(u8, block_size);
            @memset(zeros, 0);
            var replays: [dest_count]CompositeTest.Replay = undefined;
            var initialized: usize = 0;
            defer for (replays[0..initialized]) |*replay| replay.deinit(allocator);
            for (&replays, destinations) |*replay, *dest| {
                replay.* = try .init(allocator, devices.platform.placedShape(dest.shape).packedShape());
                initialized += 1;
            }

            for (plans.items) |plan| {
                for (plan.jobs) |job| {
                    const fill = job.kind == .dma_fill;
                    const blocks = if (fill) &.{} else try CompositeTest.jobBlocks(allocator, loader, plan, job);
                    defer allocator.free(blocks);
                    for (plan.transfers[job.transfer_start..][0..job.transfer_len]) |transfer| {
                        try std.testing.expect(transfer.landing % block_size + transfer.len <= block_size);
                        const bytes = if (fill) zeros[0..transfer.len] else blocks[transfer.landing..][0..transfer.len];
                        const dest_index = (@intFromPtr(transfer.destination) - @intFromPtr(destinations.ptr)) / @sizeOf(Destination);
                        try replays[dest_index].write(transfer.writer_mask, transfer.destination_offset, bytes);
                    }
                }
            }
            for (&replays, expected) |*replay, exp| try replay.expect(allocator, exp);
        }
    }
}

/// A host-resident load on four devices: rows sharded; columns sharded, two
/// bytes per device per row, so one job has 8,192 transfers and scatters in
/// several reads; replicated; one source twice, replicated and row-sharded,
/// which overlaps; and a device-memory tensor in the same file.
const HostResidentTest = struct {
    /// Each run writes its own file from `seed`: a buffer that lands on
    /// memory an earlier run freed must not find the expected bytes there.
    fn run(devices: *const testing.Devices, seed: u8, alignment: usize) !void {
        const allocator = std.testing.allocator;
        const io = std.testing.io;
        const platform = devices.platform;
        const mesh = try devices.mesh("tp");

        var rows: [64 * 16]u8 = undefined;
        var dev: [16 * 16]u8 = undefined;
        var cols: [2048 * 8]u8 = undefined;
        var rep: [96 * 4]u8 = undefined;
        var twice: [32 * 4]u8 = undefined;
        testing.pattern(&rows, seed);
        testing.pattern(&dev, seed +% 1);
        testing.pattern(&cols, seed +% 2);
        testing.pattern(&rep, seed +% 3);
        testing.pattern(&twice, seed +% 4);
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var registry: safetensors.TensorRegistry = .init(allocator);
        defer registry.deinit();
        // The device tensor separates the host runs: an overlap sends its
        // whole job through blocks, so the twice-bound source must not share
        // a job with the others.
        try testing.writeSafetensors(allocator, io, tmp.dir, "host.safetensors", &registry, &.{
            .{ .name = "rows", .dtype = "U16", .dims = &.{ 64, 8 }, .bytes = &rows },
            .{ .name = "cols", .dtype = "U8", .dims = &.{ 2048, 8 }, .bytes = &cols },
            .{ .name = "rep", .dtype = "U8", .dims = &.{ 96, 4 }, .bytes = &rep },
            .{ .name = "dev", .dtype = "U16", .dims = &.{ 16, 8 }, .bytes = &dev },
            .{ .name = "twice", .dtype = "U8", .dims = &.{ 32, 4 }, .bytes = &twice },
        });

        const names = [_][]const u8{ "rows", "dev", "cols", "rep", "twice", "twice" };
        const shapes = [_]Shape{
            Shape.init(.{ .row = 64, .col = 8 }, .u16).withPartitioning(&mesh, .{ .row = .model }),
            Shape.init(.{ .row = 16, .col = 8 }, .u16).withPartitioning(&mesh, .{ .row = .model }),
            Shape.init(.{ .row = 2048, .col = 8 }, .u8).withPartitioning(&mesh, .{ .col = .model }),
            Shape.init(.{ .row = 96, .col = 4 }, .u8).withPartitioning(&mesh, .{}),
            Shape.init(.{ .row = 32, .col = 4 }, .u8).withPartitioning(&mesh, .{}),
            Shape.init(.{ .row = 32, .col = 4 }, .u8).withPartitioning(&mesh, .{ .row = .model }),
        };
        // `rows` as views of pinned memory in the devices' default space.
        const memories = [_]Memory{ .host_mapped, .default, .host_pinned, .host_pinned, .host_pinned, .host_pinned };
        const globals = [_][]const u8{ &rows, &dev, &cols, &rep, &twice, &twice };
        var parts: [names.len]LoadPart = undefined;
        var specs: [names.len]LoadSpec = undefined;
        var outputs: [names.len]Buffer = undefined;
        for (&parts, &specs, &outputs, names, shapes, memories) |*part, *spec, *output, name, shape, memory| {
            part.* = .whole(registry.tensors.getPtr(name).?);
            spec.* = .{ .shape = shape, .memory = memory, .output = output, .parts = part[0..1] };
        }

        const loader = try Loader.create(allocator, io, platform, .{ .read_parallelism = 2, .read_hints = .local, .direct_io = .off });
        defer loader.destroy();
        loader.reads.alignment = alignment;
        const live_before = buffer_mod.liveHostAllocations();
        {
            const batch = try loader.submit(&specs, .none);
            try loader.awaitBatch(batch);
            defer for (&outputs) |*output| output.deinit();
            // Host shards in each device's host memory, or its default
            // memory for views.
            for (&outputs, globals, memories) |*output, global, memory| try testing.expectShards(allocator, io, output, global, memory);
            // Every credit, with its blocks, came back once the workers
            // stopped (`stopWorkers`).
            loader.stopWorkers();
            try std.testing.expectEqual(@as(usize, 0), loader.credits.inUse(io));

            // The replicated host ones are one allocation.
            for (outputs[3..5]) |output| {
                const shards = output._shards.constSlice();
                const first = try shards[0].opaqueDeviceMemoryDataPointer(platform.pjrt_api);
                for (shards[1..]) |shard| {
                    const pointer = try shard.opaqueDeviceMemoryDataPointer(platform.pjrt_api);
                    try std.testing.expect(pointer == first);
                }
            }
            // The two replicated outputs, and one per device of `rows`.
            try std.testing.expectEqual(live_before + 2 + outputs[0]._shards.len, buffer_mod.liveHostAllocations());
            // Shards may be freed in any order: free one replicated output's
            // last first; its allocation goes with its last view.
            std.mem.reverse(*pjrt.Buffer, outputs[3]._shards.slice());
        }
        // PJRT may run the views' deletion callbacks on its own threads,
        // just after the shards are freed.
        var polls: usize = 0;
        while (buffer_mod.liveHostAllocations() != live_before) : (polls += 1) {
            if (polls == 5000) return error.TestUnexpectedResult;
            try io.sleep(.fromMilliseconds(1), .awake);
        }
    }
};

test "host-resident destinations are written in place, through blocks when reads are widened or overlap, and replicas share one allocation" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var devices: testing.Devices = try .init(allocator, io, 4);
    defer devices.deinit();
    if (!backend.loadsDirect(devices.platform)) return error.SkipZigTest;
    for (devices.platform.devices) |*device| {
        if (device.memory(.host_pinned) == null) return error.SkipZigTest;
    }
    // In place, then through blocks for every host job.
    for ([_]usize{ 0, 64 }, [_]u8{ 1, 5 }) |alignment, seed| {
        try HostResidentTest.run(&devices, seed, alignment);
    }
}

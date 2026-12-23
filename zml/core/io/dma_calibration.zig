//! DMA sizing for the direct backend: the block size, decided once when the
//! backend is created. It screens `default_block_sizes` (8 and 16 MiB), or
//! the one block `zml.io.Loader.Options.dma_block_size` gives, on one
//! representative device, at `depth` pipelined transfers per device over
//! alternating paired rounds, and keeps the smallest block whose median
//! per-round ratio to the round peak stays within 3.5% of the best. The ring
//! it measures in stays mapped as the load's first pinned capacity.
//! CPU returns the smallest candidate without measuring: its plugin's
//! transfer is a memcpy, and a load takes the same time at every block
//! size. The buffered backend has nothing to size.
//!
//! `measure` runs the same warm-up and screen without a loader, with every
//! knob, for load_check's `dma-bench` (examples/io/load_check.zig).
const std = @import("std");

const pjrt = @import("pjrt");

const Platform = @import("../platform.zig").Platform;
const testing = @import("../testing.zig");
const backend = @import("backend.zig");
const host_memory = @import("host_memory.zig");
const log = @import("log.zig").io;

/// Blocks in flight per device: the screen runs `depth` transfers (the
/// default `Options.block_parallelism`), and the direct backend's DMA
/// budget is `depth` blocks per device, in bytes.
/// Eight repeatedly won or tied on MI300X; wider stages
/// mostly increased callback latency and pinned memory, and an adaptive DMA
/// width added state with little load benefit. At 32, four GB300 loaded
/// DeepSeek 9% faster for 2.5x the pinned memory.
pub const depth: usize = 8;

/// Screened, not fixed: PCIe 4/5 GPUs (Arc Pro B70, Radeon Pro W7800,
/// RTX 5090) saturate by 8 MiB (within 1.3% of 16 MiB) and load fastest at
/// 8 MiB (matching local 8 MiB requests and avoiding small-block pump
/// overhead), while high-bandwidth datacenter links (GB300 NVLink-C2C,
/// MI300X) still lose 5-8% at 8 MiB and load 25-30% faster at 16 MiB.
/// Neither 2/4 MiB nor 32 MiB beats {8, 16} MiB on real loads, and keeping
/// the default ring at 16 MiB halves upfront calibration pinning (128 vs
/// 256 MiB). Callers can still pin any block up to 32 MiB via
/// `zml.io.Loader.Options.dma_block_size`.
pub const default_block_sizes = [_]usize{
    8 * 1024 * 1024,
    16 * 1024 * 1024,
};

/// The screen's knobs. The loader sets only `block_sizes` and keeps the
/// other defaults; `measure` takes them all.
pub const Options = struct {
    block_sizes: []const usize = &default_block_sizes,
    /// Transfers in flight per device in the screen, at most
    /// `max_block_parallelism`. The loader keeps `depth`.
    block_parallelism: usize = depth,
    /// A screen window runs for at least this long and, unless the target is
    /// zero, until the representative device submits the transfer target.
    /// Fifteen milliseconds and 16 transfers (two full rings at `depth`) give
    /// steady-state rates in ~130-185 ms on PCIe GPUs (and ~280-415 ms on
    /// GB300 including upfront `DmaMap`).
    minimum_duration: std.Io.Duration = .fromMilliseconds(15),
    minimum_transfers: u64 = 16,
    /// Prefer the smallest block whose median per-round ratio to the round
    /// peak is within this tolerance of the best candidate's. 3.5% (96.5%
    /// floor) splits PCIe GPUs (W7800 98.9%, B70 99.2%, RTX 5090 ~99.5%)
    /// from NVLink-C2C / Infinity Fabric GPUs (GB300 94.7%, MI300X ~92-93%)
    /// with ~2% margin on both sides.
    block_selection_tolerance: f64 = 0.035,
};

/// The widest screen `measure` takes.
pub const max_block_parallelism: usize = 32;

/// Measures as the direct loader's creation does, without a loader and with
/// every knob of `opts`, and returns the block it selects: warms the device
/// allocators, then screens the blocks in a workspace of its own, placed
/// near the devices as for reads through the page cache (it reads no file),
/// released before it returns. CPU returns the smallest block without
/// measuring; a platform that loads through the buffered backend
/// (`backend.loadsDirect`) returns `UnsupportedPlatform`, and a knob out of
/// range `InvalidOptions`. Every failure is logged. For load_check's
/// `dma-bench`.
pub fn measure(allocator: std.mem.Allocator, io: std.Io, platform: *const Platform, opts: Options) !usize {
    try validate(opts);
    if (!backend.loadsDirect(platform)) {
        log.err("DMA calibration: {t} loads through the buffered backend, which has no DMA to measure: UnsupportedPlatform", .{platform.target});
        return error.UnsupportedPlatform;
    }
    platform.warmupDeviceAllocators(io) catch |err| {
        log.failure(err, "DMA calibration: warm the device allocators: target={t}", .{platform.target});
        return err;
    };
    var workspace = try host_memory.Workspace.init(allocator, io, platform, .device_nodes);
    defer workspace.deinit();
    return calibrate(&workspace, platform, opts) catch |err| {
        log.failure(err, "DMA calibration: target={t}", .{platform.target});
        return err;
    };
}

/// A block is at most the largest source request, the bound
/// `zml.io.Loader.init` puts on its own block sizes, so every
/// candidate's ring of `block_parallelism` blocks fits the workspace's
/// mapped ceiling.
fn validate(opts: Options) error{InvalidOptions}!void {
    comptime std.debug.assert(backend.max_read_request_size * max_block_parallelism <= host_memory.Workspace.mapped_bytes_ceiling);
    if (opts.block_parallelism == 0 or opts.block_parallelism > max_block_parallelism) {
        log.err("invalid DMA calibration options: block_parallelism={d}, expected 1..{d}: InvalidOptions", .{ opts.block_parallelism, max_block_parallelism });
        return error.InvalidOptions;
    }
    if (opts.block_sizes.len == 0) {
        log.err("invalid DMA calibration options: block_sizes is empty: InvalidOptions", .{});
        return error.InvalidOptions;
    }
    for (opts.block_sizes) |block_size| {
        if (block_size == 0 or block_size > backend.max_read_request_size) {
            log.err("invalid DMA calibration options: block size {d}, expected 1..{d}: InvalidOptions", .{ block_size, backend.max_read_request_size });
            return error.InvalidOptions;
        }
    }
    if (opts.minimum_duration.nanoseconds <= 0) {
        log.err("invalid DMA calibration options: minimum_duration={f}, expected more than zero: InvalidOptions", .{opts.minimum_duration});
        return error.InvalidOptions;
    }
    // Written so that NaN fails too.
    if (!(opts.block_selection_tolerance >= 0 and opts.block_selection_tolerance < 1)) {
        log.err("invalid DMA calibration options: block_selection_tolerance={d}, expected [0, 1): InvalidOptions", .{opts.block_selection_tolerance});
        return error.InvalidOptions;
    }
}

/// Measures one representative device into the direct loader's workspace
/// and returns the block it selects; CPU returns the smallest without
/// measuring. On a platform mixing device kinds, device 0's block serves
/// every device: it is a tuning choice, valid for all of them. `opts` were
/// checked (`validate`, or `zml.io.Loader.init` for the loader's block
/// sizes). The rate the `dma_bench` line logs is that one device's
/// synthetic H2D rate, not the platform's nor a prediction of a
/// checkpoint's load speed.
pub fn calibrate(
    workspace: *host_memory.Workspace,
    platform: *const Platform,
    opts: Options,
) !usize {
    std.debug.assert(backend.loadsDirect(platform));
    std.debug.assert(opts.block_sizes.len > 0);
    std.debug.assert(opts.block_parallelism > 0 and opts.block_parallelism <= max_block_parallelism);
    std.debug.assert(opts.minimum_duration.nanoseconds > 0);
    std.debug.assert(opts.block_selection_tolerance >= 0 and opts.block_selection_tolerance < 1);

    // Every candidate loads alike on CPU: four PJRT CPU devices loaded warm
    // sharded Llama in 1.55-1.60 s at 2, 8 and 16 MiB, so the smallest,
    // which maps the least, is taken unmeasured and the loader grows its
    // own arenas.
    if (platform.target == .cpu) return std.mem.min(usize, opts.block_sizes);

    const allocator = workspace.allocator;
    const io = workspace.io;
    const start: std.Io.Timestamp = .now(io, .awake);

    var max_total_bytes: usize = 0;
    for (opts.block_sizes) |block_size| {
        std.debug.assert(block_size > 0 and block_size <= host_memory.Workspace.mapped_bytes_ceiling / opts.block_parallelism);
        max_total_bytes = @max(max_total_bytes, block_size * opts.block_parallelism);
    }
    // Map one ring for the largest candidate at the fixed transfer width;
    // every candidate reuses it, and the load keeps it.
    const calibration_source = try workspace.allocate(max_total_bytes);

    var session = try Session.init(allocator, platform, opts.block_sizes, opts.block_parallelism);
    defer session.deinit();

    const candidates = try allocator.alloc(Candidate, opts.block_sizes.len);
    defer allocator.free(candidates);
    for (candidates, opts.block_sizes, 0..) |*candidate, block_size, index| {
        candidate.* = .{ .block_size = block_size, .buffer_offset = index * opts.block_parallelism };
    }
    try measureAllCandidates(io, .{
        .session = &session,
        .opts = opts,
        .candidates = candidates,
        .source = calibration_source,
    });
    const round_peaks = roundPeakRates(candidates);
    comptime std.debug.assert(sample_count == 3);
    for (candidates) |candidate| {
        log.debug("dma_bench_candidate block_bytes={d} median_gib_s={d:.3} ratio={d:.4} rounds_gib_s=({d:.3},{d:.3},{d:.3})", .{
            candidate.block_size,
            candidate.median().bytesPerSecond() / (1024 * 1024 * 1024),
            candidate.medianRatio(round_peaks),
            candidate.metrics[0].bytesPerSecond() / (1024 * 1024 * 1024),
            candidate.metrics[1].bytesPerSecond() / (1024 * 1024 * 1024),
            candidate.metrics[2].bytesPerSecond() / (1024 * 1024 * 1024),
        });
    }
    const winner = candidates[selectCandidate(candidates, opts.block_selection_tolerance)];

    log.debug("dma_bench platform={s} devices={d} kind=\"{s}\" block_bytes={d} parallelism={d} measured_gib_s={d:.3} duration={f} retained_mapped_bytes={d}", .{
        @tagName(platform.target),
        platform.devices.len,
        platform.devices[0].kind(),
        winner.block_size,
        opts.block_parallelism,
        winner.median().bytesPerSecond() / (1024 * 1024 * 1024),
        start.durationTo(.now(io, .awake)),
        workspace.mappedBytes(),
    });
    return winner.block_size;
}

const sample_count = 3;
const warmup_duration: std.Io.Duration = .fromMilliseconds(10);

/// Warms every candidate's buffers and GPU copy-engine clocks, then measures
/// every candidate over `sample_count` rounds, alternating order on odd rounds
/// so linear clock or thermal drift cancels in per-round ratios.
fn measureAllCandidates(
    io: std.Io,
    args: struct {
        session: *const Session,
        opts: Options,
        candidates: []Candidate,
        source: []const u8,
    },
) !void {
    for (args.candidates) |*candidate| {
        _ = try runWindow(io, .{
            .session = args.session,
            .candidate = candidate,
            .source = args.source,
            .minimum_duration = warmup_duration,
            .minimum_transfers = args.session.parallelism,
        });
    }
    for (0..sample_count) |round| {
        for (0..args.candidates.len) |step| {
            const index = if (round % 2 == 0) step else args.candidates.len - 1 - step;
            const candidate = &args.candidates[index];
            candidate.metrics[round] = try runWindow(io, .{
                .session = args.session,
                .candidate = candidate,
                .source = args.source,
                .minimum_duration = args.opts.minimum_duration,
                .minimum_transfers = args.opts.minimum_transfers,
            });
        }
    }
}

fn roundPeakRates(candidates: []const Candidate) [sample_count]f64 {
    var peaks: [sample_count]f64 = @splat(0);
    for (candidates) |candidate| {
        for (&peaks, candidate.metrics) |*peak, metric| {
            peak.* = @max(peak.*, metric.bytesPerSecond());
        }
    }
    return peaks;
}

/// Returns the index of the smallest block whose median per-round ratio to the
/// round peak is within `tolerance` of the best candidate's median ratio.
fn selectCandidate(candidates: []const Candidate, tolerance: f64) usize {
    std.debug.assert(candidates.len > 0);
    std.debug.assert(tolerance >= 0 and tolerance < 1);
    const peaks = roundPeakRates(candidates);
    var best_index: usize = 0;
    var best_ratio = candidates[0].medianRatio(peaks);
    for (candidates[1..], 1..) |candidate, index| {
        const ratio = candidate.medianRatio(peaks);
        if (ratio > best_ratio) {
            best_ratio = ratio;
            best_index = index;
        }
    }
    const floor = best_ratio * (1.0 - tolerance);
    var selected_index = best_index;
    for (candidates, 0..) |candidate, index| {
        if (candidate.medianRatio(peaks) >= floor and candidate.block_size < candidates[selected_index].block_size) {
            selected_index = index;
        }
    }
    return selected_index;
}

/// Waits for `slot`'s PJRT event and destroys it, falling back to a blocking
/// raw await if `onReady` fails so the transfer finishes before its source
/// buffer can be reused or unmapped.
fn awaitSlot(io: std.Io, api: *const pjrt.Api, slot: *?*pjrt.Event) pjrt.ApiError!void {
    const event = slot.*.?;
    slot.* = null;
    defer event.deinit(api);
    event.await(api, io) catch |err| {
        if (!event.isReady(api)) event.awaitRaw(api) catch {};
        return err;
    };
}

/// Runs one window of `args.candidate`'s transfers on a single-threaded ring of
/// `session.parallelism` in-flight PJRT transfers, starting and ending with an
/// empty queue so every counted transfer begins after `start_at` and finishes
/// before `elapsed` is read.
fn runWindow(
    io: std.Io,
    args: struct {
        session: *const Session,
        candidate: *const Candidate,
        source: []const u8,
        minimum_duration: std.Io.Duration,
        minimum_transfers: u64,
    },
) !Measurement {
    try io.checkCancel();
    const api = args.session.platform.pjrt_api;
    const parallelism = args.session.parallelism;
    var pending: [max_block_parallelism]?*pjrt.Event = @splat(null);
    defer {
        for (pending[0..parallelism]) |*slot| {
            if (slot.* != null) awaitSlot(io, api, slot) catch {};
        }
    }

    const start_at: std.Io.Timestamp = .now(io, .awake);
    var submitted: u64 = 0;
    var completed: u64 = 0;
    for (0..parallelism) |slot| {
        pending[slot] = try args.session.manager.transferData(
            api,
            args.candidate.buffer_offset + slot,
            args.candidate.block(args.source, slot),
            0,
            false,
        );
        submitted += 1;
    }

    var head: usize = 0;
    while (true) {
        try io.checkCancel();
        try awaitSlot(io, api, &pending[head]);
        completed += 1;
        const elapsed = start_at.durationTo(.now(io, .awake));
        if (elapsed.nanoseconds >= args.minimum_duration.nanoseconds and submitted >= args.minimum_transfers) break;
        try io.checkCancel();
        pending[head] = try args.session.manager.transferData(
            api,
            args.candidate.buffer_offset + head,
            args.candidate.block(args.source, head),
            0,
            false,
        );
        submitted += 1;
        head = (head + 1) % parallelism;
    }

    while (completed < submitted) {
        head = (head + 1) % parallelism;
        try io.checkCancel();
        try awaitSlot(io, api, &pending[head]);
        completed += 1;
    }

    const elapsed = start_at.durationTo(.now(io, .awake));
    return .{ .bytes = completed * args.candidate.block_size, .elapsed = elapsed };
}

/// One block size and its screen measurements. Its slots are the session's
/// buffers from `buffer_offset` on, one per transfer in flight.
const Candidate = struct {
    block_size: usize,
    buffer_offset: usize,

    /// One window per screen round (`measureAllCandidates`).
    metrics: [sample_count]Measurement = undefined,

    fn median(self: Candidate) Measurement {
        var sorted = self.metrics;
        std.mem.sort(Measurement, &sorted, {}, struct {
            fn lessThan(_: void, lhs: Measurement, rhs: Measurement) bool {
                return lhs.bytesPerSecond() < rhs.bytesPerSecond();
            }
        }.lessThan);
        return sorted[sorted.len / 2];
    }

    fn medianRatio(self: Candidate, round_peaks: [sample_count]f64) f64 {
        var ratios: [sample_count]f64 = undefined;
        for (&ratios, self.metrics, round_peaks) |*ratio, metric, peak| {
            ratio.* = if (peak == 0) 0 else metric.bytesPerSecond() / peak;
        }
        std.mem.sort(f64, &ratios, {}, std.sort.asc(f64));
        return ratios[ratios.len / 2];
    }

    /// The ring's bytes that `slot` transfers.
    fn block(self: Candidate, source: []const u8, slot: usize) []const u8 {
        return source[slot * self.block_size ..][0..self.block_size];
    }
};

/// One transfer manager for the whole screen, sliced per candidate.
const Session = struct {
    allocator: std.mem.Allocator,
    platform: *const Platform,
    manager: *pjrt.AsyncHostToDeviceTransferManager,
    buffers: []*pjrt.Buffer,
    /// Each candidate's slots, and the transfers a window keeps in flight.
    parallelism: usize,

    fn init(
        allocator: std.mem.Allocator,
        platform: *const Platform,
        block_sizes: []const usize,
        parallelism: usize,
    ) !Session {
        std.debug.assert(parallelism > 0 and parallelism <= max_block_parallelism);
        const buffer_count = std.math.mul(usize, block_sizes.len, parallelism) catch return error.OutOfMemory;
        const dims = try allocator.alloc([1]i64, block_sizes.len);
        defer allocator.free(dims);
        const specs = try allocator.alloc(pjrt.ShapeSpec, buffer_count);
        defer allocator.free(specs);
        for (block_sizes, dims, 0..) |block_size, *dim, index| {
            dim.* = .{@intCast(block_size)};
            @memset(specs[index * parallelism ..][0..parallelism], pjrt.ShapeSpec.init(dim, .u8));
        }
        const buffers = try allocator.alloc(*pjrt.Buffer, buffer_count);
        errdefer allocator.free(buffers);
        const manager = try platform.pjrt_client.createBuffersForAsyncHostToDevice(platform.pjrt_api, .{
            .shape_specs = specs,
            .memory = platform.devices[0].memory(.default).?.pjrt_memory,
        });
        var retrieved: usize = 0;
        errdefer {
            manager.deinit(platform.pjrt_api);
            for (buffers[0..retrieved]) |buffer| buffer.deinit(platform.pjrt_api);
        }
        for (buffers, 0..) |*buffer, index| {
            buffer.* = try manager.retrieveBuffer(platform.pjrt_api, index);
            retrieved += 1;
        }
        return .{
            .allocator = allocator,
            .platform = platform,
            .manager = manager,
            .buffers = buffers,
            .parallelism = parallelism,
        };
    }

    fn deinit(self: *Session) void {
        // The transfer manager's destructor waits for outstanding transfers
        // and errors the buffers they left unfinished. These buffers are
        // discarded, so no last transfer (`is_last_transfer`) is needed.
        self.manager.deinit(self.platform.pjrt_api);
        for (self.buffers) |buffer| buffer.deinit(self.platform.pjrt_api);
        self.allocator.free(self.buffers);
        self.* = undefined;
    }
};

const Measurement = struct {
    bytes: u64,
    elapsed: std.Io.Duration,

    fn bytesPerSecond(self: Measurement) f64 {
        if (self.elapsed.nanoseconds <= 0) return 0;
        return @as(f64, @floatFromInt(self.bytes)) * std.time.ns_per_s /
            @as(f64, @floatFromInt(self.elapsed.nanoseconds));
    }
};

test "DMA benchmark selection uses median per-round ratios and prefers the smallest near-peak value" {
    var candidates = [_]Candidate{
        .{ .block_size = 4, .buffer_offset = undefined },
        .{ .block_size = 8, .buffer_offset = undefined },
        .{ .block_size = 16, .buffer_offset = undefined },
    };
    const rates = [_][sample_count]u64{
        .{ 60, 10, 62 },
        .{ 98, 99, 97 },
        .{ 100, 101, 99 },
    };
    for (&candidates, rates) |*candidate, candidate_rates| {
        for (&candidate.metrics, candidate_rates) |*metric, rate| {
            metric.* = .{ .bytes = rate, .elapsed = .fromSeconds(1) };
        }
    }
    const winner = candidates[selectCandidate(&candidates, 0.035)];
    try std.testing.expectEqual(@as(usize, 8), winner.block_size);
    try std.testing.expectEqual(@as(f64, 98), winner.median().bytesPerSecond());

    // Per-round ratio normalization cancels uniform drift across rounds:
    // rounds 0..2 drop by 20%, yet 8 stays at 98% of 16 in every round.
    var drifting = [_]Candidate{
        .{ .block_size = 8, .buffer_offset = undefined },
        .{ .block_size = 16, .buffer_offset = undefined },
    };
    const drift_rates = [_][sample_count]u64{
        .{ 98, 88, 78 },
        .{ 100, 90, 80 },
    };
    for (&drifting, drift_rates) |*candidate, candidate_rates| {
        for (&candidate.metrics, candidate_rates) |*metric, rate| {
            metric.* = .{ .bytes = rate, .elapsed = .fromSeconds(1) };
        }
    }
    try std.testing.expectEqual(@as(usize, 8), drifting[selectCandidate(&drifting, 0.035)].block_size);
    try std.testing.expectEqual(@as(usize, 16), drifting[selectCandidate(&drifting, 0.01)].block_size);

    // Tolerance boundary: 96.6% qualifies under 3.5% tolerance, 96.4% does not.
    var boundary = [_]Candidate{
        .{ .block_size = 8, .buffer_offset = undefined },
        .{ .block_size = 16, .buffer_offset = undefined },
    };
    boundary[0].metrics = @splat(.{ .bytes = 966, .elapsed = .fromSeconds(1) });
    boundary[1].metrics = @splat(.{ .bytes = 1000, .elapsed = .fromSeconds(1) });
    try std.testing.expectEqual(@as(usize, 8), boundary[selectCandidate(&boundary, 0.035)].block_size);
    boundary[0].metrics = @splat(.{ .bytes = 964, .elapsed = .fromSeconds(1) });
    try std.testing.expectEqual(@as(usize, 16), boundary[selectCandidate(&boundary, 0.035)].block_size);

    // Single-round outlier is ignored by the median; single candidate and
    // zero rates return cleanly without NaN or divide-by-zero.
    var outlier = [_]Candidate{
        .{ .block_size = 8, .buffer_offset = undefined },
        .{ .block_size = 16, .buffer_offset = undefined },
    };
    outlier[0].metrics = .{
        .{ .bytes = 10, .elapsed = .fromSeconds(1) },
        .{ .bytes = 99, .elapsed = .fromSeconds(1) },
        .{ .bytes = 99, .elapsed = .fromSeconds(1) },
    };
    outlier[1].metrics = @splat(.{ .bytes = 100, .elapsed = .fromSeconds(1) });
    try std.testing.expectEqual(@as(usize, 8), outlier[selectCandidate(&outlier, 0.035)].block_size);

    var single = [_]Candidate{.{ .block_size = 16, .buffer_offset = undefined }};
    single[0].metrics = @splat(.{ .bytes = 50, .elapsed = .fromSeconds(1) });
    try std.testing.expectEqual(@as(usize, 0), selectCandidate(&single, 0.035));

    // When each candidate wins a different round, the best median ratio is
    // below 1.0 and tolerance applies relative to `best_ratio`.
    var cyclic = [_]Candidate{
        .{ .block_size = 4, .buffer_offset = undefined },
        .{ .block_size = 8, .buffer_offset = undefined },
        .{ .block_size = 16, .buffer_offset = undefined },
    };
    const cyclic_rates = [_][sample_count]u64{
        .{ 100, 96, 96 },
        .{ 98, 100, 98 },
        .{ 98, 98, 100 },
    };
    for (&cyclic, cyclic_rates) |*candidate, candidate_rates| {
        for (&candidate.metrics, candidate_rates) |*metric, rate| {
            metric.* = .{ .bytes = rate, .elapsed = .fromSeconds(1) };
        }
    }
    // Medians: 0.96, 0.98, 0.98 (`best_ratio = 0.98`, floor at 0.03 = 0.9506).
    try std.testing.expectEqual(@as(usize, 4), cyclic[selectCandidate(&cyclic, 0.03)].block_size);
    try std.testing.expectEqual(@as(usize, 8), cyclic[selectCandidate(&cyclic, 0.01)].block_size);

    var zeros = [_]Candidate{
        .{ .block_size = 16, .buffer_offset = undefined },
        .{ .block_size = 8, .buffer_offset = undefined },
    };
    zeros[0].metrics = @splat(.{ .bytes = 0, .elapsed = .zero });
    zeros[1].metrics = @splat(.{ .bytes = 0, .elapsed = .zero });
    try std.testing.expectEqual(@as(usize, 8), zeros[selectCandidate(&zeros, 0.035)].block_size);
}

test "measure refuses a knob out of range before it touches the platform" {
    const cases = [_]Options{
        .{ .block_sizes = &.{} },
        .{ .block_sizes = &.{0} },
        .{ .block_sizes = &.{backend.max_read_request_size + 1} },
        .{ .block_parallelism = 0 },
        .{ .block_parallelism = max_block_parallelism + 1 },
        .{ .minimum_duration = .zero },
        .{ .minimum_duration = .fromMilliseconds(-1) },
        .{ .block_selection_tolerance = 1 },
        .{ .block_selection_tolerance = -0.01 },
        .{ .block_selection_tolerance = std.math.nan(f64) },
    };
    for (cases) |opts| {
        try std.testing.expectError(error.InvalidOptions, measure(std.testing.allocator, std.testing.io, undefined, opts));
    }
}

test "measure needs no loader and selects the smallest block on CPU" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = Platform.init(allocator, io, .cpu, .{ .cpu = .{ .device_count = 1 } }) catch |err| switch (err) {
        error.Unavailable, error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    defer platform.deinit(allocator, io);
    try std.testing.expectEqual(4 << 20, try measure(allocator, io, platform, .{ .block_sizes = &.{ 8 << 20, 4 << 20 } }));
}

test "DMA benchmark shares one manager across candidate sizes and slots" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = testing.env();
    if (!backend.loadsDirect(platform)) return error.SkipZigTest;

    var session = try Session.init(allocator, platform, &.{ 8, 16 }, 2);
    defer session.deinit();
    const source: [32]u8 = @splat(0);
    for ([_]usize{ 8, 16 }, 0..) |block_size, index| {
        const candidate: Candidate = .{ .block_size = block_size, .buffer_offset = index * 2 };
        const measurement = try runWindow(io, .{
            .session = &session,
            .candidate = &candidate,
            .source = &source,
            .minimum_duration = .fromNanoseconds(1),
            .minimum_transfers = 2,
        });
        try std.testing.expect(measurement.bytes >= 2 * block_size);
    }
}

test "DMA benchmark cancellation drains in-flight transfers" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    const platform = testing.env();
    if (!backend.loadsDirect(platform)) return error.SkipZigTest;

    const source: [32]u8 = @splat(0);
    var session = try Session.init(allocator, platform, &.{16}, 2);
    defer session.deinit();
    const candidate: Candidate = .{ .block_size = 16, .buffer_offset = 0 };

    // Cancel after pre-filling the ring so `defer` must drain pending PJRT events.
    const State = struct {
        var calls: usize = 0;
        fn checkCancel(_: ?*anyopaque) std.Io.Cancelable!void {
            calls += 1;
            if (calls >= 2) return error.Canceled;
        }
    };
    State.calls = 0;
    var vtable = io.vtable.*;
    vtable.checkCancel = State.checkCancel;
    const canceled_io: std.Io = .{ .userdata = io.userdata, .vtable = &vtable };

    try std.testing.expectError(error.Canceled, runWindow(canceled_io, .{
        .session = &session,
        .candidate = &candidate,
        .source = &source,
        .minimum_duration = .max,
        .minimum_transfers = 0,
    }));
    try std.testing.expectEqual(@as(usize, 2), State.calls);
}

//! Shared dual-MXU accumulator staging engine for `scaled_dot` and `moe/gmm_ep`.
//!
//! Keeps FP32 MXU accumulators live across the full `K` dimension (`matmulPushRhs` +
//! `matmulAccLhs` + single `matmulPop`), double-buffering MXU staging registers `0` and `1`.
const mtt = @import("dsl/mosaic_tpu/builder");

/// Runs one single- or dual-MXU K-reduction pass inside a `tpu.region`, invoking
/// `epilogue.apply(b, res0, res1)` right after `matmulPop` while still inside the region.
///
/// Required comptime duck-typed callbacks:
/// - `lhs_loader.load(b: *mtt.Builder, k_step: usize) mtt.Value`
/// - `rhs_loader.load(b: *mtt.Builder, lane: usize, k_step: usize) mtt.Value`
/// - `epilogue.apply(b: *mtt.Builder, res0: mtt.Value, res1: ?mtt.Value) void`
pub fn stagedDualMxuPass(
    b: *mtt.Builder,
    steps_k: usize,
    rows: i64,
    mult: i64,
    transpose_rhs: bool,
    lhs_loader: anytype,
    rhs_loader: anytype,
    epilogue: anytype,
) void {
    const region = b.openRegion();
    {
        const acc0 = b.allocAcc(.{ rows, 256 }, .f32, 0);
        const acc1 = if (mult == 2) b.allocAcc(.{ rows, 256 }, .f32, 1) else undefined;

        const rhs0_first = rhs_loader.load(b, 0, 0);
        b.matmulPushRhs(rhs0_first, 0, .{ .staging_register = 0, .transpose = transpose_rhs });
        if (mult == 2) {
            const rhs1_first = rhs_loader.load(b, 1, 0);
            b.matmulPushRhs(rhs1_first, 1, .{ .staging_register = 0, .transpose = transpose_rhs });
        }

        for (0..steps_k) |k_step| {
            const reg_cur: i32 = @intCast(k_step % 2);
            const lhs_k = lhs_loader.load(b, k_step);

            if (k_step + 1 < steps_k) {
                const reg_next: i32 = @intCast((k_step + 1) % 2);
                const rhs0_next = rhs_loader.load(b, 0, k_step + 1);
                b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = transpose_rhs });
                if (mult == 2) {
                    const rhs1_next = rhs_loader.load(b, 1, k_step + 1);
                    b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = transpose_rhs });
                }
            }

            b.matmulAccLhs(acc0, lhs_k, .{ .load_staged_rhs = reg_cur });
            if (mult == 2) {
                b.matmulAccLhs(acc1, lhs_k, .{ .load_staged_rhs = reg_cur });
            }
        }

        const res0 = b.matmulPop(acc0);
        const res1: ?mtt.Value = if (mult == 2) b.matmulPop(acc1) else null;
        epilogue.apply(b, res0, res1);
    }
    b.closeRegion(region);
}

/// Fuses all N-steps (+ optional 256-col tail) inside ONE `tpu.region`, pipelining `k_step = 0`
/// of step `j + 1` across the final `matmulAccLhs` of step `j` and invoking `epilogue.store(...)`
/// directly on each popped `[rows, 256] f32` accumulator (zero `out_vmem` round-trip).
///
/// Required comptime duck-typed callbacks:
/// - `lhs_loader.load(b: *mtt.Builder, k_step: usize) mtt.Value`
/// - `rhs_loader.resetForNStep(j: usize) void`
/// - `rhs_loader.load(b: *mtt.Builder, n_off: i64, lane: usize, k_step: usize) mtt.Value`
/// - `epilogue.store(b: *mtt.Builder, n_off: i64, mult: i64, res0: mtt.Value, res1: ?mtt.Value) void`
pub fn stagedDirectAllN(
    b: *mtt.Builder,
    steps_k: usize,
    steps_n: usize,
    has_tail: bool,
    n_lane_mult: i64,
    rows: i64,
    transpose_rhs: bool,
    lhs_loader: anytype,
    rhs_loader: anytype,
    epilogue: anytype,
) void {
    const total_steps = steps_n + @intFromBool(has_tail);
    const compute_tile_n = 256 * n_lane_mult;

    const region = b.openRegion();
    {
        const acc_cap = b.target.num_accumulators.?;
        const entries: i32 = @intCast(@divExact(rows, b.target.num_sublanes));
        const acc_slots: usize = if (total_steps > 1 and entries * 2 <= acc_cap) 2 else 1;
        var acc0_ring: [2]mtt.AccRef = undefined;
        var acc1_ring: [2]mtt.AccRef = undefined;
        for (0..acc_slots) |s| {
            acc0_ring[s] = b.allocAcc(.{ rows, 256 }, .f32, 0);
            if (steps_n > 0 and n_lane_mult == 2) {
                acc1_ring[s] = b.allocAcc(.{ rows, 256 }, .f32, 1);
            }
        }
        var reg_toggle: usize = 0;

        // Pre-stage j = 0, k_step = 0 into staging register 0.
        const first_mult: i64 = if (steps_n > 0) n_lane_mult else 1;
        rhs_loader.resetForNStep(0);
        const rhs0_init = rhs_loader.load(b, 0, 0, 0);
        b.matmulPushRhs(rhs0_init, 0, .{ .staging_register = 0, .transpose = transpose_rhs });
        if (first_mult == 2) {
            const rhs1_init = rhs_loader.load(b, 256, 1, 0);
            b.matmulPushRhs(rhs1_init, 1, .{ .staging_register = 0, .transpose = transpose_rhs });
        }

        for (0..total_steps) |j| {
            const is_tail = has_tail and j == steps_n;
            const n_off: i64 = @as(i64, @intCast(j)) * compute_tile_n;
            const cur_mult: i64 = if (is_tail) 1 else n_lane_mult;
            const acc0 = acc0_ring[j % acc_slots];
            const acc1 = if (cur_mult == 2) acc1_ring[j % acc_slots] else undefined;

            for (0..steps_k) |k_step| {
                const reg_cur: i32 = @intCast(reg_toggle % 2);
                const reg_next: i32 = @intCast((reg_toggle + 1) % 2);
                const lhs_k = lhs_loader.load(b, k_step);

                if (k_step + 1 < steps_k) {
                    const rhs0_next = rhs_loader.load(b, n_off, 0, k_step + 1);
                    b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = transpose_rhs });
                    if (cur_mult == 2) {
                        const rhs1_next = rhs_loader.load(b, n_off + 256, 1, k_step + 1);
                        b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = transpose_rhs });
                    }
                } else if (j + 1 < total_steps) {
                    const next_is_tail = has_tail and (j + 1) == steps_n;
                    const next_n_off: i64 = @as(i64, @intCast(j + 1)) * compute_tile_n;
                    const next_mult: i64 = if (next_is_tail) 1 else n_lane_mult;
                    rhs_loader.resetForNStep(j + 1);
                    const rhs0_next = rhs_loader.load(b, next_n_off, 0, 0);
                    b.matmulPushRhs(rhs0_next, 0, .{ .staging_register = reg_next, .transpose = transpose_rhs });
                    if (next_mult == 2) {
                        const rhs1_next = rhs_loader.load(b, next_n_off + 256, 1, 0);
                        b.matmulPushRhs(rhs1_next, 1, .{ .staging_register = reg_next, .transpose = transpose_rhs });
                    }
                }

                b.matmulAccLhs(acc0, lhs_k, .{ .load_staged_rhs = reg_cur });
                if (cur_mult == 2) {
                    b.matmulAccLhs(acc1, lhs_k, .{ .load_staged_rhs = reg_cur });
                }
                reg_toggle += 1;
            }

            const res0 = b.matmulPop(acc0);
            const res1: ?mtt.Value = if (cur_mult == 2) b.matmulPop(acc1) else null;
            epilogue.store(b, n_off, cur_mult, res0, res1);
        }
    }
    b.closeRegion(region);
}

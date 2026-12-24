const std = @import("std");

const nn = @import("zml/nn");
const zml = @import("zml/core");
const Tensor = zml.Tensor;

const bench = @import("bench.zig");

// Copy of nn.GatedDeltaNet as of the branch base (input validation dropped), so old and new
// compile side by side.
const GatedDeltaNetOld = struct {
    queries: Tensor,
    keys: Tensor,
    values: Tensor,
    alphas: Tensor,
    betas: Tensor,
    active_length: Tensor,

    pub const State = struct {
        s: Tensor,
        outputs: Tensor,
        step: Tensor,
    };

    pub fn cond(gdn: GatedDeltaNetOld, state: State) Tensor {
        const active_length = gdn.active_length
            .convert(.i32)
            .maximum(.scalar(0, .i32))
            .minimum(.scalar(gdn.queries.dim(.s), .i32));
        return state.step.cmp(.LT, active_length);
    }

    pub fn body(gdn: GatedDeltaNetOld, state: State) State {
        const q = sliceStep(gdn.queries, state.step);
        const k = sliceStep(gdn.keys, state.step);
        const v = sliceStep(gdn.values, state.step);
        const alpha = sliceStep(gdn.alphas, state.step);
        const beta = sliceStep(gdn.betas, state.step);

        const hvk = state.s.shape();
        const hv = hvk.drop(.k);

        const v_hat = state.s.dot(k, .k, .{}).mul(alpha.broad(hv));
        const delta = v.sub(v_hat).mul(beta.broad(hv));
        const delta_k = delta.broad(hvk).mul(k.broad(hvk));
        const s_new = state.s.mul(alpha.broad(hvk)).add(delta_k);
        const y = s_new.dot(q, .k, .{});

        return .{
            .s = s_new,
            .outputs = state.outputs.dynamicUpdateSlice(.{ .s = state.step }, y),
            .step = state.step.addConstant(1),
        };
    }

    fn sliceStep(input: Tensor, step_: Tensor) Tensor {
        return input.slice(.s, .dynSingle(step_));
    }

    fn forward(
        queries: Tensor,
        keys: Tensor,
        values: Tensor,
        alphas: Tensor,
        betas: Tensor,
        initial_state: nn.GatedDeltaNet.Input,
        active_length: Tensor,
    ) nn.GatedDeltaNet.Output {
        const gdn: GatedDeltaNetOld = .{
            .queries = queries,
            .keys = keys,
            .values = values,
            .alphas = alphas,
            .betas = betas,
            .active_length = active_length,
        };
        const state: State = .{
            .step = .scalar(0, .i32),
            .s = initial_state.s,
            .outputs = .zeroes(values.shape()),
        };

        const final_state = if (queries.dim(.s) == 1) blk: {
            const next = gdn.body(state);
            const run = gdn.cond(state);
            break :blk State{
                .s = run.broad(state.s.shape()).select(next.s, state.s),
                .outputs = run.broad(state.outputs.shape()).select(next.outputs, state.outputs),
                .step = run.select(next.step, state.step),
            };
        } else zml.ops.@"while"(GatedDeltaNetOld, gdn, state);

        return .{
            .outputs = final_state.outputs,
            .state = .{ .s = final_state.s },
        };
    }
};

const Forward = @TypeOf(nn.GatedDeltaNet.forward);

/// Mirrors the Qwen3.5 caller (examples/llm/models/qwen3_5/model.zig, recurrentGatedDeltaRule):
/// bf16 activations, L2-normalized q/k, q scaled by 1/sqrt(k), f32 into the recurrence. The
/// normalization runs in f32 here: in bf16, XLA may round it differently in the two programs.
/// alpha = sigmoid(4a + 3) spans (0.27, 0.999) like exp(g) does in the model.
fn callForward(comptime forward: Forward, active_length: Tensor, q: Tensor, k: Tensor, v: Tensor, a: Tensor, b: Tensor, s0: Tensor) nn.GatedDeltaNet.Output {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(q.dim(.k))));
    return forward(
        nn.normalizeL2(q.convert(.f32), 1e-6).scale(scale),
        nn.normalizeL2(k.convert(.f32), 1e-6),
        v.convert(.f32),
        a.convert(.f32).scale(4).addConstant(3).sigmoid(),
        b.convert(.f32).sigmoid(),
        .{ .s = s0 },
        active_length,
    );
}

fn old(active_length: Tensor, q: Tensor, k: Tensor, v: Tensor, a: Tensor, b: Tensor, s0: Tensor) nn.GatedDeltaNet.Output {
    return callForward(GatedDeltaNetOld.forward, active_length, q, k, v, a, b, s0);
}

fn new(active_length: Tensor, q: Tensor, k: Tensor, v: Tensor, a: Tensor, b: Tensor, s0: Tensor) nn.GatedDeltaNet.Output {
    return callForward(nn.GatedDeltaNet.forward, active_length, q, k, v, a, b, s0);
}

// Qwen3.5 / Qwen3-Next linear attention after the q/k head repetition: 32 value heads,
// head dims 128.
fn case(name: []const u8, batch: i64, seq: i64, active: u32) !void {
    const allocator = std.testing.allocator;
    const h = 32;
    const d = 128;
    var active_host = [1]u32{active};
    const args = .{
        Tensor.init(.{}, .u32),
        Tensor.init(.{ .b = batch, .s = seq, .h = h, .k = d }, .bf16),
        Tensor.init(.{ .b = batch, .s = seq, .h = h, .k = d }, .bf16),
        Tensor.init(.{ .b = batch, .s = seq, .h = h, .v = d }, .bf16),
        Tensor.init(.{ .b = batch, .s = seq, .h = h }, .bf16),
        Tensor.init(.{ .b = batch, .s = seq, .h = h }, .bf16),
        Tensor.init(.{ .b = batch, .h = h, .v = d, .k = d }, .f32),
    };
    const opts: bench.Options = .{
        .inputs = &.{zml.Slice.init(.init(.{}, .u32), std.mem.sliceAsBytes(&active_host))},
        .iters = 10,
    };

    var name_buf: [2][128]u8 = undefined;
    var a = try bench.measure(allocator, try std.fmt.bufPrint(&name_buf[0], "{s}_old", .{name}), old, args, opts);
    defer a.deinit(allocator);
    var b = try bench.measure(allocator, try std.fmt.bufPrint(&name_buf[1], "{s}_new", .{name}), new, args, opts);
    defer b.deinit(allocator);
    bench.printRows(name, &.{ a, b });
    // The chunked form sums in another order: report how far it lands from the step-by-step loop.
    // Metal runs f32 matmuls at reduced precision, hence the default (bf16) tolerance below.
    for (a.outputs, b.outputs, [_][]const u8{ "state", "outputs" }) |x, y, what| {
        var max_err: f32 = 0;
        var max_ref: f32 = 0;
        for (x.items(f32), y.items(f32)) |xv, yv| {
            max_err = @max(max_err, @abs(xv - yv));
            max_ref = @max(max_ref, @abs(xv));
        }
        std.debug.print("{s}: max abs error {e:.2} (max abs value {d:.3})\n", .{ what, max_err, max_ref });
    }
    try bench.expectSameOutputs(a, b, .{});
}

test "gated delta net" {
    try case("gdn_prefill_s2048_bf16", 1, 2048, 2048);
    try case("gdn_prefill_s1024_active1000_bf16", 1, 1024, 1000);
    try case("gdn_spec_s4_bf16", 1, 4, 4);
    try case("gdn_decode_b1_bf16", 1, 1, 1);
    try case("gdn_decode_b32_bf16", 32, 1, 1);
}

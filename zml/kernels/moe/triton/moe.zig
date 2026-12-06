//! Triton MoE kernel declarations — direct ports of the `@triton.jit`
//! functions in `triton_kernels/moe.py`. Each kernel here is a
//! `tri.Kernel(...)` declaration with its own inline config struct (no
//! defaults — every field is required at call time). Production callers
//! invoke these via `K.call(inputs, outputs, opts)`; offline tooling reaches the TTIR
//! string via `K.emit(allocator, ctx, cfg)`.

const std = @import("std");

const Activation = @import("zml/kernels/moe/api").Activation;
const quantization = @import("zml/quantization");
const Nvfp4QuantizationStrategy = quantization.Nvfp4QuantizationStrategy;
const Quantization = quantization.Quantization;
const RoutingWeightPlacement = @import("zml/kernels/moe/api").RoutingWeightPlacement;
const zml = @import("zml/core");
const tri = zml.kernel.triton;
const Builder = tri.Builder;
const Value = tri.Value;
const DType = tri.DType;

const log = std.log.scoped(.@"zml/moe/triton_kernels");

/// Floor to a multiple of 16 — matches the Python `(v // 16) * 16` guards
/// that keep dynamic strides aligned for tt.load/store.
fn blockFloor16(v: Value) Value {
    return v.div(16).mul(16);
}

/// Round a finite, clamped FP32 value to FP8. An I8 destination holds the E4M3FN bits.
fn toFp8(b: *Builder, x: Value, storage_dtype: DType) Value {
    if (storage_dtype != .i8) return x.to(storage_dtype);

    // HACK: Assumed to be f8e4m3fn on platform that don't support FP8 such as Intel B70
    const magnitude = x.abs();
    const bits = magnitude.bitCast(.i32);
    const mantissa_lsb = bits.div(0x100000).bitAnd(1);
    const normal = bits.add(0x7ffff).add(mantissa_lsb).div(0x100000).sub((127 - 7) * 8);

    const units = magnitude.mul(512.0);
    const truncated = units.to(.i32);
    const fraction = units.sub(truncated.to(.f32));
    const round_up = fraction.gt(0.5).bitOr(fraction.eq(0.5).bitAnd(truncated.bitAnd(1).ne(0)));
    const subnormal = truncated.add(round_up.to(.i32));

    const sign = x.bitCast(.i32).lt(0).to(.i32).mul(128);
    return b.select(magnitude.lt(0x1p-6), subnormal, normal).bitOr(sign).to(.i8);
}

// =============================================================================
// per_token_group_quant_fp8
// =============================================================================

/// Direct port of Python `per_token_group_quant_fp8` — per-token-group
/// float8 quantization.
pub const PerTokenGroupQuantFp8 = struct {
    pub const Cfg = struct {
        input_dtype: DType,
        /// I8 stores E4M3FN bytes for MXFP8.
        output_dtype: DType,
        scale_dtype: DType,
        block: usize,
        quant_scheme: Quantization.Scheme,
    };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "per_token_group_quant_fp8",
        .inputs = &.{ "y_ptr", "group_size_ptr", "y_num_columns_ptr", "y_row_stride_ptr", "eps_ptr" },
        .outputs = &.{ "y_q", "y_s" },
        .run = run,
    });
    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        const out_dt = cfg.output_dtype;
        const scale_dt = cfg.scale_dtype;
        const fp8_max: f32 = switch (out_dt) {
            .f8e4m3fn => 448.0,
            .f8e4m3fnuz => 224.0,
            // HACK: Assumed to be f8e4m3fn on platform that don't support FP8 such as Intel B70
            .i8 => if (cfg.quant_scheme == .mxfp8) 448.0 else return error.InvalidMlir,
            else => return error.InvalidMlir,
        };
        if (cfg.quant_scheme == .mxfp8 and scale_dt != .i8) return error.InvalidMlir;

        const a = try b.declareArgs(.{
            .y_ptr = .{ .ptr = cfg.input_dtype },
            .group_size_ptr = .{ .ptr = .i64 },
            .y_num_columns_ptr = .{ .ptr = .i64 },
            .y_row_stride_ptr = .{ .ptr = .i64 },
            .eps_ptr = .{ .ptr = .f32 },
            .y_q_ptr = .{ .ptr = out_dt },
            .y_s_ptr = .{ .ptr = scale_dt },
        });

        const block: i64 = @intCast(cfg.block);

        const group_size = b.load(a.group_size_ptr);
        const y_num_columns = b.load(a.y_num_columns_ptr);
        const y_row_stride = b.load(a.y_row_stride_ptr);
        const eps = b.load(a.eps_ptr);

        const groups_per_row = y_num_columns.div(group_size);
        // g_id is i32 from `tl.program_id`; the i64 promotion only happens
        // inside the `(row|row_g_id).to(tl.int64)` casts in the Python source.
        // y_s_ptr_shifted reuses the raw i32 `g_id` directly (no extsi).
        const pid_i32 = b.programId(.x);
        const g_id = pid_i32.to(.i64);

        // y_ptr += (g_id // groups_per_row) * y_row_stride + (g_id % groups_per_row) * group_size
        // Python emit order: divsi, remsi, muli (row * stride), muli (row_g_id * group_size), addi.
        const row = g_id.div(groups_per_row);
        const row_g_id = g_id.rem(groups_per_row);
        const row_off = row.mul(y_row_stride);
        const grp_off = row_g_id.mul(group_size);
        const y_ptr_shifted = a.y_ptr.addPtr(row_off.add(grp_off));
        const y_q_ptr_shifted = a.y_q_ptr.addPtr(g_id.mul(group_size));
        // y_s_ptr += g_id (raw i32, no cast — matches `y_s_ptr += g_id` in Python).
        const y_s_ptr_shifted = a.y_s_ptr.addPtr(pid_i32);

        // cols = arange(0, BLOCK) — i64 for both pointer offsets and mask
        // comparison against the i64 `group_size` (matches Python's
        // `cols < group_size` after Triton's auto-promotion).
        const cols_i32 = b.arange(0, block, .i32);
        const cols_i64 = cols_i32.to(.i64);
        const mask = cols_i64.lt(group_size);

        // Python: `tl.load(y_ptr + cols, mask=mask, other=0.0)` — explicit
        // 3-operand form. Use `.other` to materialize the const-zero tensor
        // (without it, `tt.load` is 2-operand and Python's emit doesn't match).
        const y_load_ptrs = y_ptr_shifted.addPtr(cols_i64);
        const y_other = b.zeros(&.{block}, cfg.input_dtype);
        const y = b.loadOpts(y_load_ptrs, .{ .mask = mask, .other = y_other }).to(.f32);

        // _absmax = max(tl.max(tl.abs(y)), eps) — `b.max(...).maximum(eps)`
        // resolves to `arith.maxnumf` (matches Python's `tl.maximum`).
        const absmax = b.max(b.absf(y)).maximum(eps);

        // scale_raw = _absmax * (1.0 / fp8_max)
        const scale_raw = absmax.mul(1.0 / fp8_max);
        const y_s: Value, const stored_scale: Value = switch (cfg.quant_scheme) {
            .fp8_per_channel, .fp8_per_tensor, .fp8_block128 => .{ scale_raw, scale_raw.to(scale_dt) },
            .mxfp8, .fp8_block32 => blk: {
                // Epsilon keeps scale_raw normal. Round up from its FP32 bits
                // so values just above a power of two do not round down.
                const bits = scale_raw.bitCast(.i32);
                const exponent = bits.add(0x7fffff).div(0x800000);
                const scale = exponent.mul(0x800000).bitCast(.f32);
                // MXFP8 stores the biased exponent as an E8M0 byte.
                break :blk .{ scale, if (cfg.quant_scheme == .mxfp8) exponent.to(.i8) else scale.to(scale_dt) };
            },
            .mxfp4, .nvfp4 => unreachable,
        };

        // y_q = clamp(y / y_s, fp8_min, fp8_max).to(output_dtype)
        const y_div = y.div(y_s);
        const clamped = b.clampf(
            y_div,
            b.splat(-fp8_max, &.{block}),
            b.splat(fp8_max, &.{block}),
        );
        const y_q = toFp8(b, clamped, out_dt);

        const y_q_ptrs = y_q_ptr_shifted.addPtr(cols_i64);
        b.storeOpts(y_q_ptrs, y_q, .{ .mask = mask });
        b.store(y_s_ptr_shifted, stored_scale);
    }
};

// =============================================================================
// write_zeros_to_output — helper called by FusedMoe
// =============================================================================

/// Direct port of Python `write_zeros_to_output`. Stores a masked zero-tile
/// for blocks whose expert is `-1` (no expert assigned). `stride_cn` is
/// hardcoded to 1 (contiguous last dim), so the N-axis offset is just
/// `offs_cn` itself.
fn writeZerosToOutput(
    b: *Builder,
    c_ptr: Value,
    stride_cm: Value,
    pid_n: Value,
    n: Value,
    offs_token: Value,
    token_mask: Value,
    block_size_m: i64,
    block_size_n: i64,
    compute_type: DType,
) void {
    const accumulator = b.zeros(&.{ block_size_m, block_size_n }, compute_type);
    const offs_cn = pid_n.mul(block_size_n).add(b.arange(0, block_size_n, .i64));

    // c_ptrs in two addptrs to match Python's `c_ptr + cm[:, None] + cn[None, :]`
    // left-to-right evaluation. `stride_cm * offs_token[:, None]` puts the
    // splatted stride on the LHS of arith.muli (Python source order).
    const offs_token_col = b.expandDims(offs_token, 1);
    const cm_col = stride_cm.mul(offs_token_col);
    const c_ptrs_col = b.splat(c_ptr, &.{ block_size_m, 1 }).addPtr(cm_col);
    const offs_cn_row = b.expandDims(offs_cn, 0);
    const c_ptrs_2d = b.broadcastTo(c_ptrs_col, &.{ block_size_m, block_size_n });
    const cn_off_2d = b.broadcastTo(offs_cn_row, &.{ block_size_m, block_size_n });
    const c_ptrs = c_ptrs_2d.addPtr(cn_off_2d);

    // c_mask: Python emit order — expand_dims, splat, cmpi, broadcast, broadcast, andi.
    const token_mask_col = b.expandDims(token_mask, 1);
    const n_splat = b.splat(n, &.{ 1, block_size_n });
    const offs_cn_lt_2d = offs_cn_row.lt(n_splat);
    const token_mask_full = b.broadcastTo(token_mask_col, &.{ block_size_m, block_size_n });
    const offs_cn_lt_full = b.broadcastTo(offs_cn_lt_2d, &.{ block_size_m, block_size_n });
    b.storeOpts(c_ptrs, accumulator, .{ .mask = token_mask_full.bitAnd(offs_cn_lt_full) });
}

// =============================================================================
// fused_moe_kernel
// =============================================================================

fn decodeE4m3(b: *Builder, bytes: Value) Value {
    const code = bytes.to(.i32);
    const magnitude = code.bitAnd(0x7f);
    const exponent = magnitude.div(8);
    const mantissa = magnitude.bitAnd(7);
    const normal = exponent.add(127 - 7).mul(0x800000).bitOr(mantissa.mul(0x100000));
    const subnormal = mantissa.to(.f32).mul(0x1p-9).bitCast(.i32);
    const decoded = b.select(exponent.eq(0), subnormal, normal);
    const nan = b.full(code.shape().constSlice(), 0x7fc00000, .i32);
    const sign = code.bitAnd(0x80).mul(0x1000000);
    return b.select(magnitude.eq(0x7f), nan, decoded).bitOr(sign).bitCast(.f32);
}

fn decodeE8m0(b: *Builder, bytes: Value) Value {
    const exponent = bytes.to(.i32).bitAnd(0xff);
    const shape = exponent.shape().constSlice();
    const bits = b.select(exponent.eq(0), b.full(shape, 0x400000, .i32), exponent.mul(0x800000));
    return b.select(exponent.eq(255), b.full(shape, 0x7fc00000, .i32), bits).bitCast(.f32);
}

fn decodePackedE2m1(b: *Builder, encoded: Value) Value {
    const bytes = encoded.to(.i32).bitAnd(0xff);
    // The low nibble holds the lower K index.
    const codes = b.join(bytes.bitAnd(15), bytes.div(16));
    const magnitude = codes.bitAnd(7);
    const normal = magnitude.div(2).add(126).mul(0x800000).bitOr(magnitude.bitAnd(1).mul(0x400000));
    const subnormal = magnitude.mul(0x3f000000);
    const sign = codes.bitAnd(8).mul(0x10000000);
    return b.select(magnitude.lt(2), subnormal, normal).bitOr(sign).bitCast(.f32);
}

/// Values in [row, K] order, with one scale per block along K.
const ScaledTile = struct { values: Value, scales: Value };

fn applyBlockScalesAsBf16(b: *Builder, tile: ScaledTile, group_size: i64) Value {
    const rows = tile.scales.shape().get(0);
    const groups = tile.scales.shape().get(1);
    const shape = [_]i64{ rows, groups, group_size };
    const scaled = b.reshape(tile.values, &shape).mul(b.broadcastTo(tile.scales.expandDims(2), &shape));
    return b.reshape(scaled.to(.bf16), &.{ rows, groups * group_size });
}

fn nvfp4TileAsBf16(b: *Builder, tile: ScaledTile) Value {
    return applyBlockScalesAsBf16(b, .{
        .values = decodePackedE2m1(b, tile.values),
        .scales = decodeE4m3(b, tile.scales),
    }, quantization.nvfp4_block_size);
}

/// The row and expert scales are applied in the epilogue.
fn nvfp4DotAsBf16(b: *Builder, input: ScaledTile, weight: ScaledTile, acc: Value) Value {
    const lhs = nvfp4TileAsBf16(b, input);
    const rhs = nvfp4TileAsBf16(b, weight);
    return b.dot(lhs, b.trans(rhs, &.{ 1, 0 }), acc);
}

fn mxfp4DotAsBf16(b: *Builder, input: Value, weight: ScaledTile, acc: Value) Value {
    const rhs = applyBlockScalesAsBf16(b, .{
        .values = decodePackedE2m1(b, weight.values),
        .scales = decodeE8m0(b, weight.scales),
    }, quantization.mx_block_size);
    return b.dot(input, b.trans(rhs, &.{ 1, 0 }), acc);
}

fn mxfp8TileAsBf16(b: *Builder, tile: ScaledTile) Value {
    return applyBlockScalesAsBf16(b, .{
        .values = decodeE4m3(b, tile.values),
        .scales = decodeE8m0(b, tile.scales),
    }, quantization.mx_block_size);
}

fn mxfp8DotAsBf16(b: *Builder, input: Value, input_scales: ?Value, weight: ScaledTile, acc: Value) Value {
    const lhs = if (input_scales) |scales| mxfp8TileAsBf16(b, .{ .values = input, .scales = scales }) else input;
    const rhs = mxfp8TileAsBf16(b, weight);
    return b.dot(lhs, b.trans(rhs, &.{ 1, 0 }), acc);
}

/// Routed GEMM supporting BF16, MXFP4, MXFP8, NVFP4, and per-tensor, per-channel, or
/// 128x128 block-scaled FP8 weights.
pub const FusedMoe = struct {
    pub const Cfg = struct {
        a_dtype: DType,
        b_dtype: DType,
        b_ptr_divisibility: u32,
        c_dtype: DType,
        a_scale_dtype: ?DType,
        b_scale_dtype: ?DType,
        b_bias_dtype: ?DType,
        routing_weights_dtype: ?DType,
        block_size_m: usize,
        block_size_n: usize,
        block_size_k: usize,
        group_size_m: usize,
        top_k: usize,
        naive_block_assignment: bool,
        compute_type: DType,
        quant_scheme: ?Quantization.Scheme,
        dequantize_to_bf16: bool,
        /// The values behind the dimension and stride pointers, when the graph knows them:
        /// the kernel then folds them instead of loading them in every program.
        dims: ?Dims = null,
    };

    pub const Dims = struct {
        n: i64,
        k: i64,
        em: i64,
        num_valid_tokens: i64,
        stride_am: i64,
        stride_be: i64,
        stride_bn: i64,
        stride_cm: i64,
        stride_asm: i64,
        stride_ask: i64,
        stride_bse: i64,
        stride_bsk: i64,
        stride_bsn: i64,
        stride_bbe: i64,
        stride_bbn: i64,

        fn value(b: *Builder, dims: ?Dims, comptime field: []const u8, ptr: Value) Value {
            return if (dims) |known| b.constant(.i64, @field(known, field)) else b.load(ptr);
        }
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_moe_kernel",
        .inputs = &.{
            "a_ptr",               "b_ptr",                "b_bias_ptr",           "a_scale_ptr",                "b_scale_ptr",
            "routing_weights_ptr", "sorted_token_ids_ptr", "expert_ids_ptr",       "num_tokens_post_padded_ptr", "N_ptr",
            "K_ptr",               "EM_ptr",               "num_valid_tokens_ptr", "stride_am_ptr",              "stride_be_ptr",
            "stride_bn_ptr",       "stride_cm_ptr",        "stride_asm_ptr",       "stride_ask_ptr",             "stride_bse_ptr",
            "stride_bsk_ptr",      "stride_bsn_ptr",       "stride_bbe_ptr",       "stride_bbn_ptr",
        },
        .outputs = &.{"c"},
        .run = run,
    });
    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        const fp8_block_size: usize = if (cfg.quant_scheme == .fp8_block32) 32 else 128;
        if ((cfg.quant_scheme == .fp8_block128 or cfg.quant_scheme == .fp8_block32) and cfg.block_size_k != fp8_block_size) {
            log.err("fused_moe_kernel: block-scaled FP8 requires BLOCK_SIZE_K={}", .{fp8_block_size});
            return error.InvalidMlir;
        }

        if ((cfg.quant_scheme == .mxfp4 or cfg.quant_scheme == .mxfp8) and cfg.block_size_k % 32 != 0) {
            log.err("fused_moe_kernel: MXFP4/MXFP8 require BLOCK_SIZE_K divisible by 32", .{});
            return error.InvalidMlir;
        }

        if (cfg.quant_scheme == .nvfp4 and (cfg.block_size_k % 32 != 0 or cfg.a_scale_dtype == null or cfg.b_scale_dtype == null)) {
            log.err("fused_moe_kernel: NVFP4 requires BLOCK_SIZE_K divisible by 32 and block scales for both operands", .{});
            return error.InvalidMlir;
        }

        if (cfg.dequantize_to_bf16) {
            const scheme = cfg.quant_scheme orelse return error.InvalidMlir;
            const byte_input = cfg.a_dtype == .i8 and cfg.a_scale_dtype == .i8;
            const bf16_input = cfg.a_dtype == .bf16 and cfg.a_scale_dtype == null;
            const valid_input = switch (scheme) {
                .nvfp4 => byte_input,
                .mxfp4 => bf16_input,
                .mxfp8 => byte_input or bf16_input,
                else => false,
            };
            if (!valid_input or cfg.b_dtype != .i8 or cfg.b_scale_dtype != .i8) {
                log.err("fused_moe_kernel: invalid operands for {s} BF16 dot: input {any}, input scales {any}, weights {any}, weight scales {any}", .{ @tagName(scheme), cfg.a_dtype, cfg.a_scale_dtype, cfg.b_dtype, cfg.b_scale_dtype });
                return error.InvalidMlir;
            }
        }

        const a = try b.declareArgs(.{
            .a_ptr = .{ .ptr = cfg.a_dtype },
            .b_ptr = .{ .ptr_opts = .{ .dtype = cfg.b_dtype, .divisibility = cfg.b_ptr_divisibility } },
            // The fixed signature requires concrete pointer types even for absent,
            // unused inputs. FP32 matches the caller's placeholder tensors.
            .b_bias_ptr = .{ .ptr = cfg.b_bias_dtype orelse .f32 },
            .a_scale_ptr = .{ .ptr = cfg.a_scale_dtype orelse .f32 },
            .b_scale_ptr = .{ .ptr = cfg.b_scale_dtype orelse .f32 },
            .routing_weights_ptr = .{ .ptr = cfg.routing_weights_dtype orelse .f32 },
            .sorted_token_ids_ptr = .{ .ptr = .i32 },
            .expert_ids_ptr = .{ .ptr = .i32 },
            .num_tokens_post_padded_ptr = .{ .ptr = .i32 },
            .N_ptr = .{ .ptr = .i64 },
            .K_ptr = .{ .ptr = .i64 },
            .EM_ptr = .{ .ptr = .i64 },
            .num_valid_tokens_ptr = .{ .ptr = .i64 },
            .stride_am_ptr = .{ .ptr = .i64 },
            .stride_be_ptr = .{ .ptr = .i64 },
            .stride_bn_ptr = .{ .ptr = .i64 },
            .stride_cm_ptr = .{ .ptr = .i64 },
            .stride_asm_ptr = .{ .ptr = .i64 },
            .stride_ask_ptr = .{ .ptr = .i64 },
            .stride_bse_ptr = .{ .ptr = .i64 },
            .stride_bsk_ptr = .{ .ptr = .i64 },
            .stride_bsn_ptr = .{ .ptr = .i64 },
            .stride_bbe_ptr = .{ .ptr = .i64 },
            .stride_bbn_ptr = .{ .ptr = .i64 },
            .c_ptr = .{ .ptr = cfg.c_dtype },
        });

        const block_size_m: i64 = @intCast(cfg.block_size_m);
        const block_size_n: i64 = @intCast(cfg.block_size_n);
        const block_size_k: i64 = @intCast(cfg.block_size_k);
        // K values per byte of each operand: FP4 packs two, and NVFP4 activations are FP4 like the weights.
        const weight_packing: i64, const input_packing: i64 = if (cfg.quant_scheme) |scheme| switch (scheme) {
            .nvfp4 => .{ 2, 2 },
            .mxfp4 => .{ 2, 1 },
            .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 => .{ 1, 1 },
        } else .{ 1, 1 };
        const block_size_bk = @divExact(block_size_k, weight_packing);
        const block_size_ak = @divExact(block_size_k, input_packing);
        const group_size_m: i64 = @intCast(cfg.group_size_m);
        const top_k: i64 = @intCast(cfg.top_k);
        const compute_type = cfg.compute_type;

        // Matrix dimensions, strides, and padded routing capacity are checked
        // for 16-element alignment by the caller.
        const n_raw = Dims.value(b, cfg.dims, "n", a.N_ptr);
        const k_raw = Dims.value(b, cfg.dims, "k", a.K_ptr);
        const em_raw = Dims.value(b, cfg.dims, "em", a.EM_ptr);
        const num_valid_tokens = Dims.value(b, cfg.dims, "num_valid_tokens", a.num_valid_tokens_ptr);
        const stride_am_raw = Dims.value(b, cfg.dims, "stride_am", a.stride_am_ptr);
        const stride_be_raw = Dims.value(b, cfg.dims, "stride_be", a.stride_be_ptr);
        const stride_bn_raw = Dims.value(b, cfg.dims, "stride_bn", a.stride_bn_ptr);
        const stride_cm_raw = Dims.value(b, cfg.dims, "stride_cm", a.stride_cm_ptr);
        const n_block = blockFloor16(n_raw);
        const k_block = blockFloor16(k_raw);
        const em_block = blockFloor16(em_raw);
        const stride_am_block = blockFloor16(stride_am_raw);
        const stride_be_block = blockFloor16(stride_be_raw);
        const stride_bn_block = blockFloor16(stride_bn_raw);
        const stride_cm_block = blockFloor16(stride_cm_raw);
        // stride_ak / stride_bk / stride_cn are all 1 in this port — the A/B/C
        // inner dimension is contiguous, so those mul-by-1 terms are elided.

        // pid grouping. Python keeps `pid` as i32 and lets the divsi auto-
        // promote at the use site — emit the cdivs first, then extsi at the
        // first i64 use. Manual order keeps `extsi pid` after the cdivs in TTIR.
        const pid_i32 = b.programId(.x);
        const num_pid_m = em_block.cdiv(block_size_m);
        const num_pid_n = n_block.cdiv(block_size_n);
        const num_pid_in_group = num_pid_n.mul(group_size_m);
        const pid = pid_i32.to(.i64);
        const group_id = pid.div(num_pid_in_group);
        const first_pid_m = group_id.mul(group_size_m);
        const gsm_actual = num_pid_m.sub(first_pid_m).minimum(group_size_m);
        const pid_mod_in_group = pid.rem(num_pid_in_group);
        const pid_m = first_pid_m.add(pid_mod_in_group.rem(gsm_actual));
        const pid_n = pid_mod_in_group.div(gsm_actual);

        // Python source order: arange first, then load + early-return.
        // Match emit order so the make_range op lands before the cf.cond_br.
        const offs = b.arange(0, block_size_m, .i64);
        // Order: load (i32), muli, extsi (Python emits the muli before the
        // i32→i64 extsi at the cmpi).
        const num_tokens_post_padded_i32 = b.load(a.num_tokens_post_padded_ptr);
        const pid_m_block = pid_m.mul(block_size_m);
        const num_tokens_post_padded = num_tokens_post_padded_i32.to(.i64);
        const out_of_range = pid_m_block.ge(num_tokens_post_padded);

        b.returnIfOpts(out_of_range, .{ .inline_return = true });

        const offs_token = if (cfg.naive_block_assignment)
            b.select(
                offs.eq(0),
                pid_m.splatTo(&.{block_size_m}),
                num_valid_tokens.splatTo(&.{block_size_m}),
            )
        else off: {
            const ids_ptrs = a.sorted_token_ids_ptr
                .addPtr(pid_m.mul(block_size_m).add(offs));
            break :off b.load(ids_ptrs).to(.i64);
        };
        const token_mask = offs_token.lt(num_valid_tokens);

        // off_experts = expert_ids[pid_m].to(i64). pid_m is i64; Python's
        // `expert_ids_ptr + pid_m` keeps the offset as i64.
        const off_experts = b.load(a.expert_ids_ptr.addPtr(pid_m)).to(.i64);
        const is_dead = off_experts.eq(-1);

        // Python: if off_experts == -1: write_zeros_to_output(...); return
        var dead_ret = b.openReturnIfOpts(is_dead, .{ .inline_return = true });
        {
            writeZerosToOutput(
                b,
                a.c_ptr,
                stride_cm_block,
                pid_n,
                n_block,
                offs_token,
                token_mask,
                block_size_m,
                block_size_n,
                compute_type,
            );
            dead_ret.close();
        }

        // CSE `pid_n * BLOCK_SIZE_N` so it reuses across offs_bn / offs_cn.
        const pid_n_block_n = pid_n.mul(block_size_n);
        // Whole tiles need neither the wrap-around nor the masks of partial ones.
        const whole_n = if (cfg.dims) |dims| @mod(dims.n, block_size_n) == 0 else false;
        const whole_k = if (cfg.dims) |dims| @mod(dims.k, block_size_k) == 0 else false;
        const offs_bn = if (whole_n)
            pid_n_block_n.add(b.arange(0, block_size_n, .i64))
        else
            pid_n_block_n.add(b.arange(0, block_size_n, .i64)).rem(n_block);

        // offs_k stays i32 through expand_dims; extsi to i64 happens on the 2D form.
        const offs_k_i32 = b.arange(0, block_size_ak, .i32);

        // a_ptrs: `offs_token[:, None] // top_k * stride_am + offs_k[None, :]`.
        // (stride_ak == 1 here, so `* stride_ak` folds away.) Build with explicit
        // broadcastTo to match Python's emit shape.
        const offs_token_col = b.expandDims(offs_token, 1);
        const am_col = offs_token_col.div(top_k).mul(stride_am_block);
        const offs_k_row = b.expandDims(offs_k_i32, 0).to(.i64);
        const am_term = b.broadcastTo(am_col, &.{ block_size_m, block_size_ak });
        const ak_term = b.broadcastTo(offs_k_row, &.{ block_size_m, block_size_ak });
        const a_ptrs_init = a.a_ptr.addPtr(am_term.add(ak_term));

        // b_ptrs: `b_ptr + off_experts * stride_be` (scalar addptr) THEN
        // `+ (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)` (2D
        // addptr) — matches Python's left-to-right evaluation. Defer extsi
        // for offs_k to after offs_bn's expand_dims/mul (Python emit order).
        const b_ptr_shifted = a.b_ptr.addPtr(off_experts.mul(stride_be_block));
        // MXFP4 and NVFP4 weights pack two K values per byte.
        const offs_bk_i32 = b.arange(0, block_size_bk, .i32);
        const offs_k_col_i32 = b.expandDims(offs_bk_i32, 1);
        const offs_bn_row = b.expandDims(offs_bn, 0);
        const bn_row = offs_bn_row.mul(stride_bn_block);
        const offs_k_col = offs_k_col_i32.to(.i64);
        const bk_term = b.broadcastTo(offs_k_col, &.{ block_size_bk, block_size_n });
        const bn_term = b.broadcastTo(bn_row, &.{ block_size_bk, block_size_n });
        const b_ptrs_init = b_ptr_shifted.addPtr(bk_term.add(bn_term));

        const acc_init = b.zeros(&.{ block_size_m, block_size_n }, .f32);

        // Loop bounds stay i64 because `k_block` is i64. iter_args order
        // matches Python's TTIR for the matrix and accumulator state.
        const num_k_iters = k_block.cdiv(block_size_k);
        var loop = b.openFor(0, num_k_iters, 1, .{ a_ptrs_init, b_ptrs_init, acc_init });
        {
            const k_iter = loop.iv;
            const a_ptrs = loop.carried[0];
            const b_ptrs = loop.carried[1];
            const acc = loop.carried[2];

            const k_remaining = k_block.sub(k_iter.mul(block_size_k));

            // mask_a = token_mask[:, None] & (offs_k[None, :] < k_remaining).
            const token_mask_col_a = b.expandDims(token_mask, 1);
            const offs_k_row_a = b.expandDims(offs_k_i32, 0).to(.i64);
            const k_remaining_a = if (input_packing == 1) k_remaining else k_remaining.cdiv(input_packing);
            const offs_k_lt_a = offs_k_row_a.lt(b.splat(k_remaining_a, &.{ 1, block_size_ak }));
            const token_mask_full_a = b.broadcastTo(token_mask_col_a, &.{ block_size_m, block_size_ak });
            const offs_k_lt_a_full = b.broadcastTo(offs_k_lt_a, &.{ block_size_m, block_size_ak });
            const mask_a = if (whole_k) token_mask_full_a else token_mask_full_a.bitAnd(offs_k_lt_a_full);

            const a_val = b.loadOpts(a_ptrs, .{
                .mask = mask_a,
                .other = b.zeros(&.{ block_size_m, block_size_ak }, cfg.a_dtype),
            });

            const offs_k_col_b = b.expandDims(offs_bk_i32, 1).to(.i64);
            const offs_k_lt_b = offs_k_col_b.lt(b.splat(k_remaining.cdiv(weight_packing), &.{ block_size_bk, 1 }));
            const mask_b = b.broadcastTo(offs_k_lt_b, &.{ block_size_bk, block_size_n });

            const b_val = if (whole_k) b.load(b_ptrs) else b.loadOpts(b_ptrs, .{
                .mask = mask_b,
                .other = b.zeros(&.{ block_size_bk, block_size_n }, cfg.b_dtype),
            });

            const new_acc = if (cfg.quant_scheme) |scheme| switch (scheme) {
                .mxfp4, .mxfp8, .nvfp4 => scaled: {
                    // NVFP4 has one E4M3 scale per 16 values, MX formats one E8M0 scale per 32.
                    const nvfp4 = scheme == .nvfp4;
                    const group: i64 = if (nvfp4) quantization.nvfp4_block_size else quantization.mx_block_size;
                    const scale_k = @divExact(block_size_k, group);
                    const groups = k_iter.mul(scale_k).add(b.arange(0, scale_k, .i64));
                    const stride_bse = Dims.value(b, cfg.dims, "stride_bse", a.stride_bse_ptr);
                    const stride_bsk = Dims.value(b, cfg.dims, "stride_bsk", a.stride_bsk_ptr);
                    const stride_bsn = Dims.value(b, cfg.dims, "stride_bsn", a.stride_bsn_ptr);
                    // dot_scaled expects RHS scales in [N, K/32] order.
                    const rows = off_experts.mul(stride_bse).add(offs_bn.mul(stride_bsn)).expandDims(1);
                    const cols = groups.mul(stride_bsk).expandDims(0);
                    const offsets = b.broadcastTo(rows, &.{ block_size_n, scale_k })
                        .add(b.broadcastTo(cols, &.{ block_size_n, scale_k }));
                    const n_mask = b.broadcastTo(offs_bn.lt(n_block).expandDims(1), &.{ block_size_n, scale_k });
                    const k_mask = b.broadcastTo(groups.lt(k_block.cdiv(group)).expandDims(0), &.{ block_size_n, scale_k });
                    const scales = if (whole_n and whole_k) b.load(a.b_scale_ptr.addPtr(offsets)) else b.loadOpts(a.b_scale_ptr.addPtr(offsets), .{
                        .mask = n_mask.bitAnd(k_mask),
                        .other = if (nvfp4) b.zeros(&.{ block_size_n, scale_k }, cfg.b_scale_dtype.?) else b.full(&.{ block_size_n, scale_k }, 127, .i8),
                    });
                    const a_scales: ?Value = if (cfg.a_scale_dtype != null) input_scales: {
                        const a_rows = offs_token.div(top_k).mul(Dims.value(b, cfg.dims, "stride_asm", a.stride_asm_ptr)).expandDims(1);
                        const a_cols = groups.mul(Dims.value(b, cfg.dims, "stride_ask", a.stride_ask_ptr)).expandDims(0);
                        const a_offsets = b.broadcastTo(a_rows, &.{ block_size_m, scale_k })
                            .add(b.broadcastTo(a_cols, &.{ block_size_m, scale_k }));
                        const a_mask = b.broadcastTo(token_mask.expandDims(1), &.{ block_size_m, scale_k })
                            .bitAnd(b.broadcastTo(groups.lt(k_block.cdiv(group)).expandDims(0), &.{ block_size_m, scale_k }));
                        break :input_scales b.loadOpts(a.a_scale_ptr.addPtr(a_offsets), .{
                            .mask = a_mask,
                            .other = if (nvfp4) b.zeros(&.{ block_size_m, scale_k }, cfg.a_scale_dtype.?) else b.full(&.{ block_size_m, scale_k }, 127, .i8),
                        });
                    } else null;
                    if (cfg.dequantize_to_bf16) {
                        const weight: ScaledTile = .{ .values = b.trans(b_val, &.{ 1, 0 }), .scales = scales };
                        break :scaled switch (scheme) {
                            .nvfp4 => nvfp4DotAsBf16(b, .{ .values = a_val, .scales = a_scales orelse return error.InvalidMlir }, weight, acc),
                            .mxfp4 => mxfp4DotAsBf16(b, a_val, weight, acc),
                            .mxfp8 => mxfp8DotAsBf16(b, a_val, a_scales, weight, acc),
                            else => unreachable,
                        };
                    }
                    break :scaled b.dotScaledOpts(
                        a_val,
                        b_val,
                        acc,
                        a_scales,
                        scales,
                        // NVFP4 activations are FP4 like the weights; MX activations are BF16, or E4M3 once quantized.
                        if (nvfp4) .e2m1 else if (a_scales != null) .e4m3 else .bf16,
                        switch (scheme) {
                            .mxfp4, .nvfp4 => .e2m1,
                            .mxfp8 => .e4m3,
                            else => unreachable,
                        },
                        .{},
                    );
                },
                .fp8_per_channel, .fp8_per_tensor => b.dotOpts(a_val, if (cfg.a_scale_dtype != null) b_val else b_val.to(.bf16), acc, .{
                    .input_precision = .tf32,
                    .max_num_imprecise_acc = 0,
                }),
                .fp8_block32, .fp8_block128 => scaled: {
                    // Activation scales are [token, K/block] and weight scales are
                    // [expert, N/block, K/block]. Compute their addresses from the
                    // loop index; activation scales are optional.
                    const stride_bse = Dims.value(b, cfg.dims, "stride_bse", a.stride_bse_ptr);
                    const stride_bsk = Dims.value(b, cfg.dims, "stride_bsk", a.stride_bsk_ptr);
                    const stride_bsn = Dims.value(b, cfg.dims, "stride_bsn", a.stride_bsn_ptr);
                    const b_scale_ptrs = a.b_scale_ptr.addPtr(
                        off_experts.mul(stride_bse)
                            .add(offs_bn.div(fp8_block_size).mul(stride_bsn))
                            .add(k_iter.mul(stride_bsk)),
                    );
                    const dot = b.dotOpts(a_val, if (cfg.a_scale_dtype != null) b_val else b_val.to(.bf16), b.zeros(&.{ block_size_m, block_size_n }, .f32), .{
                        .input_precision = .tf32,
                        .max_num_imprecise_acc = 0,
                    });
                    const b_s = b.loadOpts(b_scale_ptrs, .{
                        .mask = offs_bn.lt(n_block),
                        .other = b.zeros(&.{block_size_n}, cfg.b_scale_dtype orelse .f32),
                    }).to(.f32);
                    var scaled_dot = dot.mul(b_s.expandDims(0));
                    if (cfg.a_scale_dtype) |dtype| {
                        const a_scale_ptrs = a.a_scale_ptr.addPtr(
                            offs_token.div(top_k).mul(Dims.value(b, cfg.dims, "stride_asm", a.stride_asm_ptr))
                                .add(k_iter.mul(Dims.value(b, cfg.dims, "stride_ask", a.stride_ask_ptr))),
                        );
                        const a_s = b.loadOpts(a_scale_ptrs, .{
                            .mask = token_mask,
                            .other = b.zeros(&.{block_size_m}, dtype),
                        }).to(.f32);
                        scaled_dot = scaled_dot.mul(a_s.expandDims(1));
                    }
                    break :scaled acc.add(scaled_dot);
                },
            } else b.dotOpts(a_val, b_val, acc, .{
                .input_precision = .tf32,
                .max_num_imprecise_acc = 0,
            });

            // BLOCK_SIZE_K is `tl.constexpr` → i32 dense splat (stride_ak == 1).
            const bsk_i32: i32 = @intCast(block_size_ak);
            const new_a_ptrs = a_ptrs.addPtr(b.splat(bsk_i32, &.{ block_size_m, block_size_ak }));
            const new_b_ptrs = b_ptrs.addPtr(b.splat(@as(i32, @intCast(block_size_bk)), &.{ block_size_bk, block_size_n }));

            loop.yield(.{
                new_a_ptrs,
                new_b_ptrs,
                new_acc,
            });
        }
        var accumulator = loop.results[2];

        if (cfg.quant_scheme == .fp8_per_channel or cfg.quant_scheme == .fp8_per_tensor) {
            // These scales are constant along K, so apply them after accumulation.
            const expert_offset = off_experts.mul(Dims.value(b, cfg.dims, "stride_bse", a.stride_bse_ptr));
            const offsets = if (cfg.quant_scheme == .fp8_per_channel)
                expert_offset.add(offs_bn.mul(Dims.value(b, cfg.dims, "stride_bsn", a.stride_bsn_ptr)))
            else
                b.splat(expert_offset, &.{block_size_n});
            const scales = b.loadOpts(a.b_scale_ptr.addPtr(offsets), .{
                .mask = offs_bn.lt(n_block),
                .other = b.zeros(&.{block_size_n}, cfg.b_scale_dtype.?),
            }).to(.f32);
            accumulator = accumulator.mul(scales.expandDims(0));
            if (cfg.a_scale_dtype) |dtype| {
                const offsets_a = offs_token.div(top_k).mul(Dims.value(b, cfg.dims, "stride_asm", a.stride_asm_ptr));
                const scales_a = b.loadOpts(a.a_scale_ptr.addPtr(offsets_a), .{
                    .mask = token_mask,
                    .other = b.zeros(&.{block_size_m}, dtype),
                }).to(.f32);
                accumulator = accumulator.mul(scales_a.expandDims(1));
            }
        }

        if (cfg.b_bias_dtype) |dtype| {
            const offsets = off_experts.mul(Dims.value(b, cfg.dims, "stride_bbe", a.stride_bbe_ptr))
                .add(offs_bn.mul(Dims.value(b, cfg.dims, "stride_bbn", a.stride_bbn_ptr)));
            const bias = b.loadOpts(a.b_bias_ptr.addPtr(offsets), .{
                .mask = offs_bn.lt(n_block),
                .other = b.zeros(&.{block_size_n}, dtype),
            }).to(.f32);
            // Bias is in output units and must receive the routing weight too.
            accumulator = accumulator.add(bias.expandDims(0));
        }

        if (cfg.routing_weights_dtype) |dtype| {
            const other = b.zeros(&.{block_size_m}, dtype);
            const routing_weights = b.loadOpts(a.routing_weights_ptr.addPtr(offs_token), .{ .mask = token_mask, .other = other });
            accumulator = accumulator.mul(routing_weights.to(.f32).expandDims(1));
        }

        accumulator = accumulator.to(compute_type);

        // c_ptrs: two addptrs to match Python's `c_ptr + cm[:, None] + cn[None, :]`
        // left-to-right eval. `stride_cm * offs_token[:, None]` puts the splatted
        // stride on the LHS of arith.muli (Python source order).
        const offs_cn = pid_n_block_n.add(b.arange(0, block_size_n, .i64));
        const offs_token_col_c = b.expandDims(offs_token, 1);
        const cm_col = stride_cm_block.mul(offs_token_col_c);
        const c_ptrs_col = b.splat(a.c_ptr, &.{ block_size_m, 1 }).addPtr(cm_col);
        const offs_cn_row = b.expandDims(offs_cn, 0);
        const c_ptrs_2d = b.broadcastTo(c_ptrs_col, &.{ block_size_m, block_size_n });
        const c_ptrs = c_ptrs_2d.addPtr(b.broadcastTo(offs_cn_row, &.{ block_size_m, block_size_n }));

        // c_mask = token_mask[:, None] & (offs_cn[None, :] < n_block).
        const token_mask_col_c = b.expandDims(token_mask, 1);
        const offs_cn_lt_2d = offs_cn_row.lt(b.splat(n_block, &.{ 1, block_size_n }));
        const token_mask_full_c = b.broadcastTo(token_mask_col_c, &.{ block_size_m, block_size_n });
        const offs_cn_lt_full = b.broadcastTo(offs_cn_lt_2d, &.{ block_size_m, block_size_n });
        b.storeOpts(c_ptrs, accumulator, .{ .mask = token_mask_full_c.bitAnd(offs_cn_lt_full) });
    }
};

test "FP8 activation quantization emits native FP8 and MXFP8 byte storage" {
    const allocator = std.testing.allocator;
    for ([_]Quantization.Scheme{ .mxfp8, .fp8_per_channel, .fp8_per_tensor, .fp8_block128, .fp8_block32 }) |scheme| {
        for ([_]DType{ .bf16, .f32 }) |input_dtype| {
            for ([_]DType{ .f8e4m3fn, .f8e4m3fnuz, .i8 }) |output_dtype| {
                if (output_dtype == .i8 and scheme != .mxfp8) continue;
                const ir = try PerTokenGroupQuantFp8.Kernel.emit(allocator, .{
                    .input_dtype = input_dtype,
                    .output_dtype = output_dtype,
                    .scale_dtype = if (scheme == .mxfp8) .i8 else .f32,
                    .block = switch (scheme) {
                        .mxfp8, .fp8_block32 => 32,
                        .fp8_block128 => 128,
                        else => 256,
                    },
                    .quant_scheme = scheme,
                });
                defer allocator.free(ir);
                const pointer_type = switch (output_dtype) {
                    .f8e4m3fn => "!tt.ptr<f8E4M3FN>",
                    .f8e4m3fnuz => "!tt.ptr<f8E4M3FNUZ>",
                    .i8 => "!tt.ptr<i8>",
                    else => unreachable,
                };
                try std.testing.expect(std.mem.indexOf(u8, ir, pointer_type) != null);
                if (output_dtype == .i8) try std.testing.expect(std.mem.indexOf(u8, ir, "f8E4M3") == null);
                if (scheme == .mxfp8) {
                    try std.testing.expect(std.mem.indexOf(u8, ir, "!tt.ptr<i8>") != null);
                    try std.testing.expect(std.mem.indexOf(u8, ir, "arith.trunci") != null);
                }
            }
        }
    }
}

test "FusedMoe emits each FP8 and MXFP4 scaling path" {
    const allocator = std.testing.allocator;
    const schemes = [_]?Quantization.Scheme{ null, .mxfp4, .mxfp8, .fp8_per_tensor, .fp8_per_channel, .fp8_block128, .fp8_block32 };
    for (schemes) |scheme| {
        for ([_]DType{ .f8e4m3fn, .f8e4m3fnuz }) |fp8_dtype| {
            if ((scheme == .mxfp4 or scheme == .mxfp8) and fp8_dtype == .f8e4m3fnuz) continue;
            for ([_]bool{ false, true }) |quantize_input| {
                if ((scheme == null or scheme == .mxfp4) and quantize_input) continue;
                for ([_]?DType{ null, .bf16, .f32 }) |bias_dtype| {
                    const ir = try FusedMoe.Kernel.emit(allocator, .{
                        .a_dtype = if (quantize_input) fp8_dtype else .bf16,
                        .b_dtype = if (scheme == .mxfp4) .i8 else if (scheme != null) fp8_dtype else .bf16,
                        .b_ptr_divisibility = 16,
                        .c_dtype = .bf16,
                        .a_scale_dtype = if (quantize_input) (if (scheme == .mxfp8) .i8 else .f32) else null,
                        .b_scale_dtype = if (scheme == .mxfp4 or scheme == .mxfp8) .i8 else if (scheme != null) .f32 else null,
                        .b_bias_dtype = bias_dtype,
                        .routing_weights_dtype = .bf16,
                        .block_size_m = 16,
                        .block_size_n = 32,
                        .block_size_k = if (scheme == .fp8_block32) 32 else 128,
                        .group_size_m = 1,
                        .top_k = 2,
                        .naive_block_assignment = false,
                        .compute_type = .bf16,
                        .quant_scheme = scheme,
                        .dequantize_to_bf16 = false,
                    });
                    defer allocator.free(ir);
                    if (scheme == .mxfp4 or scheme == .mxfp8) {
                        try std.testing.expect(std.mem.indexOf(u8, ir, "tt.dot_scaled") != null);
                    } else {
                        try std.testing.expect(std.mem.indexOf(u8, ir, "tt.dot_scaled") == null);
                        try std.testing.expect(std.mem.indexOf(u8, ir, "tt.dot") != null);
                        if (scheme != null and !quantize_input) {
                            try std.testing.expect(std.mem.indexOf(u8, ir, "tt.fp_to_fp") != null);
                        }
                    }
                }
            }
        }
    }
}

test "FusedMoe emits BF16 dot for NVFP4, MXFP4 and MXFP8 operands" {
    const allocator = std.testing.allocator;
    const cases: []const struct { scheme: Quantization.Scheme, input_dtype: DType } = &.{
        .{ .scheme = .nvfp4, .input_dtype = .i8 },
        .{ .scheme = .mxfp4, .input_dtype = .bf16 },
        .{ .scheme = .mxfp8, .input_dtype = .bf16 },
        .{ .scheme = .mxfp8, .input_dtype = .i8 },
    };
    for (cases) |case| {
        const ir = try FusedMoe.Kernel.emit(allocator, .{
            .a_dtype = case.input_dtype,
            .b_dtype = .i8,
            .b_ptr_divisibility = if (case.scheme == .mxfp8) 1 else 16,
            .c_dtype = .bf16,
            .a_scale_dtype = if (case.input_dtype == .i8) .i8 else null,
            .b_scale_dtype = .i8,
            .b_bias_dtype = null,
            .routing_weights_dtype = .f32,
            .block_size_m = 16,
            .block_size_n = 32,
            .block_size_k = 64,
            .group_size_m = 1,
            .top_k = 2,
            .naive_block_assignment = false,
            .compute_type = .bf16,
            .quant_scheme = case.scheme,
            .dequantize_to_bf16 = true,
        });
        defer allocator.free(ir);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tt.dot") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "tt.dot_scaled") == null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "f8") == null);
    }
}

// =============================================================================
// moe_align_block_size_kernel
// =============================================================================

/// Direct port of Python `moe_align_block_size_kernel`. pid==0 runs the
/// histogram + cumsum + block-to-expert assignment pass; pid==1 fills
/// sorted_token_ids with NUMEL.
///
/// Block assignment are set up to `num_tokens_post_padded` and the remaining blocks of
/// `expert_ids` are not set to a sentinel value.
pub const MoeAlignBlockSize = struct {
    pub const Cfg = struct {
        numel: usize,
        num_experts: usize,
        padded_num_experts: usize,
        max_num_tokens_padded: usize,
        max_num_m_blocks: usize,
        block_size_m: usize,
        hist_block: usize,
    };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "moe_align_block_size_kernel",
        .inputs = &.{ "topk_ids_ptr", "sorted_token_ids_ptr", "expert_ids_ptr", "num_tokens_post_pad_ptr", "cumsum_ptr" },
        .outputs = &.{ "sorted_token_ids", "expert_ids", "num_tokens_post_pad", "cumsum" },
        .run = run,
    });
    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .topk_ids_ptr = .{ .ptr = .i32 },
            .sorted_token_ids_ptr = .{ .ptr = .i32 },
            .expert_ids_ptr = .{ .ptr = .i32 },
            .num_tokens_post_pad_ptr = .{ .ptr = .i32 },
            .cumsum_ptr = .{ .ptr = .i32 },
            .out0_ptr = .{ .ptr = .i32 },
            .out1_ptr = .{ .ptr = .i32 },
            .out2_ptr = .{ .ptr = .i32 },
            .out3_ptr = .{ .ptr = .i32 },
        });

        const block_size_m: i32 = @intCast(cfg.block_size_m);
        const numel: i32 = @intCast(cfg.numel);
        const num_experts: i32 = @intCast(cfg.num_experts);
        const padded_num_experts: i64 = @intCast(cfg.padded_num_experts);
        const max_num_tokens_padded: i32 = @intCast(cfg.max_num_tokens_padded);
        const hist_block: i64 = @intCast(cfg.hist_block);

        const pid = b.programId(.x);
        const fill_offs = b.arange(0, hist_block, .i32);

        // if pid == 1: fill sorted_token_ids with NUMEL; return
        var fill_branch = b.openReturnIfOpts(pid.eq(1), .{ .inline_return = true });
        {
            var fill_loop = b.openFor(0, max_num_tokens_padded, hist_block, .{});
            {
                const offs = fill_loop.iv.add(fill_offs);
                const mask = offs.lt(max_num_tokens_padded);
                b.storeOpts(
                    a.sorted_token_ids_ptr.addPtr(offs),
                    b.splat(numel, &.{hist_block}),
                    .{ .mask = mask },
                );
                fill_loop.close();
            }
            fill_branch.close();
        }

        // pid != 1: histogram + cumsum + block assignment.
        const expert_offs = b.arange(0, padded_num_experts, .i32);
        const token_offs = b.arange(0, hist_block, .i32);
        const expert_mask = expert_offs.lt(num_experts);
        const counts_init = b.zeros(&.{padded_num_experts}, .i32);

        var hist_loop = b.openFor(0, numel, hist_block, .{counts_init});
        {
            const offs = hist_loop.iv.add(token_offs);
            const mask = offs.lt(numel);
            const expert_vals = b.loadOpts(a.topk_ids_ptr.addPtr(offs), .{
                .mask = mask,
                .other = b.splat(num_experts, &.{hist_block}),
            });
            // Negative IDs select no expert.
            const valid = mask.bitAnd(expert_vals.ge(0)).bitAnd(expert_vals.lt(num_experts));
            const h = b.histogramOpts(expert_vals, padded_num_experts, .{ .mask = valid });
            hist_loop.yield(.{hist_loop.carried[0].add(h)});
        }
        const counts = hist_loop.results[0];

        // padded_counts = where(expert_mask, cdiv(counts, BLOCK_SIZE_M) * BLOCK_SIZE_M, 0)
        const padded_counts = b.select(
            expert_mask,
            counts.cdiv(block_size_m).mul(block_size_m),
            b.zeros(&.{padded_num_experts}, .i32),
        );
        const padded_cumsum = b.cumsumOpts(padded_counts, .{ .axis = 0 });
        const starts = padded_cumsum.sub(padded_counts);
        const total_tokens_post_pad = b.sumOpts(padded_counts, .{ .axis = 0 });

        b.storeOpts(a.cumsum_ptr.addPtr(expert_offs), starts, .{ .mask = expert_mask });
        b.store(a.cumsum_ptr.addPtr(num_experts), total_tokens_post_pad);
        b.store(a.num_tokens_post_pad_ptr, total_tokens_post_pad);

        // Each expert owns a disjoint padded range, including empty ranges.
        // Scatter from register-resident prefixes; no cross-lane global reads.
        const block_counts = padded_counts.div(block_size_m);
        const max_blocks = b.maxOpts(block_counts, .{ .axis = 0 });
        var scatter = b.openFor(0, max_blocks, 1, .{});
        {
            const block_ids = starts.div(block_size_m).add(scatter.iv);
            const mask = expert_mask.bitAnd(block_counts.gt(scatter.iv));
            b.storeOpts(a.expert_ids_ptr.addPtr(block_ids), expert_offs, .{ .mask = mask });
            scatter.close();
        }
    }
};

// =============================================================================
// count_and_sort_expert_tokens_kernel
// =============================================================================

/// Direct port of Python `count_and_sort_expert_tokens_kernel`. Each program
/// atomically bumps `cumsum[expert]`, writing its block's token offsets into
/// `sorted_token_ids` at the returned rank.
pub const CountAndSortExpertTokens = struct {
    pub const Cfg = struct {
        numel: usize,
        num_experts: usize,
        sort_block_size: usize,
    };
    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "count_and_sort_expert_tokens_kernel",
        .inputs = &.{ "topk_ids_ptr", "sorted_token_ids_ptr", "cumsum_ptr" },
        .outputs = &.{ "sorted_token_ids", "cumsum" },
        .run = run,
    });
    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{
            // Keep adjacent expert IDs in adjacent lanes so the scatter can reuse the validity mask.
            .topk_ids_ptr = .{ .ptr_opts = .{ .dtype = .i32, .divisibility = @alignOf(i32) } },
            .sorted_token_ids_ptr = .{ .ptr = .i32 },
            .cumsum_ptr = .{ .ptr = .i32 },
            .out0_ptr = .{ .ptr = .i32 },
            .out1_ptr = .{ .ptr = .i32 },
        });

        const block: i64 = @intCast(cfg.sort_block_size);
        const numel: i32 = @intCast(cfg.numel);
        const num_experts: i32 = @intCast(cfg.num_experts);
        const block_i32: i32 = @intCast(block);

        const pid = b.programId(.x);
        const num_progs = b.numPrograms(.x);
        const token_offs = b.makeRange(0, block);

        const token_start_init = pid.mul(block_i32);

        // while token_start < NUMEL:
        var w = b.openWhile(.{token_start_init}, .{.i32});
        {
            const ts = w.before_carried[0];
            w.yieldBefore(ts.lt(numel), .{ts});
        }
        {
            const ts = w.after_carried[0];

            // offs = ts + token_offs; mask = offs < NUMEL
            const offs = ts.add(token_offs);
            const mask = offs.lt(numel);

            // expert_vals = load(topk_ids + offs, mask=mask, other=NUM_EXPERTS)
            const topk_ptrs = a.topk_ids_ptr.addPtr(offs);
            const expert_vals = b.loadOpts(topk_ptrs, .{
                .mask = mask,
                .other = b.splat(num_experts, &.{block}),
            });
            // Negative IDs select no expert.
            const valid = mask.bitAnd(expert_vals.ge(0)).bitAnd(expert_vals.lt(num_experts));

            // rank = atomic_add(cumsum + expert_vals, 1, mask=valid, sem="relaxed")
            const cumsum_ptrs = a.cumsum_ptr.addPtr(expert_vals);
            const rank = b.atomicRmwOpts(.add, cumsum_ptrs, b.ones(&.{block}, .i32), .{
                .mask = valid,
                .sem = .relaxed,
                .scope = .gpu,
            });

            // store(sorted_token_ids + rank, offs, mask=valid)
            const sorted_ptrs = a.sorted_token_ids_ptr.addPtr(rank);
            b.storeOpts(sorted_ptrs, offs, .{ .mask = valid });

            // token_start += num_programs * BLOCK_SIZE
            // Compute step INSIDE the loop body (Python's source position).
            // It's loop-invariant, so XLA's LICM hoists it out — the hoisted
            // op-order then matches Python's IR (splats before step).
            const step = num_progs.mul(block_i32);
            w.yieldAfter(.{ts.add(step)});
        }
    }
};

/// Returns the next power of two.
fn pow2(x: i64) i64 {
    return @intCast(std.math.ceilPowerOfTwo(u64, @intCast(x)) catch unreachable);
}

pub fn quantRows(tokens: i64) i64 {
    return if (tokens >= 16) 16 else 1;
}

fn ar(b: *Builder, n: i64) Value {
    return b.arange(0, n, .i32);
}

fn ld(b: *Builder, p: Value, mask: Value, dt: tri.DType, other: i64) Value {
    return b.loadOpts(p, .{ .mask = mask, .other = if (p.isTensor()) b.full(p.shape().constSlice(), other, dt) else b.constant(dt, other) });
}

fn ci(b: *Builder, n: i64) Value {
    return b.constant(.i32, n);
}

fn quant32(b: *Builder, x: Value) struct { q: Value, s: Value } {
    const rows = x.shape().constSlice()[0];
    const cols = x.shape().constSlice()[1];
    const groups = @divExact(cols, 32);
    const blocks = b.reshape(x, &.{ rows * groups, 32 });
    const sf = b.exp2(b.ceil(b.log2(b.maxOpts(b.absf(blocks), .{ .axis = 1 }).maximum(1e-4).mul(1.0 / 448.0))));
    const scaled = blocks.div(sf.expandDims(1)).maximum(-448.0).minimum(448.0);
    // TODO(Corentin): We should gate that behind a platform check so that we don't do useless stuff on non-SM89 platforms.
    // Find a way to add that to the builder, maybe a `b.platform()` or something like that.
    const q = b: {
        // SM89 lowers FP32 -> FP8 through FP16 with truncation. Round to odd at
        // FP16 precision first so that this intermediate cannot turn a value just
        // above an FP8 midpoint into an exact tie. Direct FP8 conversion is unchanged.
        const scaled_bits = scaled.bitCast(.i32);
        const sticky = b.select(scaled_bits.bitAnd(0x1fff).ne(0), b.full(scaled.shape().constSlice(), 0x2000, .i32), b.zeros(scaled.shape().constSlice(), .i32));
        const prepared = scaled_bits.bitAnd(-0x2000).bitOr(sticky).bitCast(.f32);
        break :b prepared.to(.f8e4m3fn);
    };
    const bits = b.shrui(sf.bitCast(.i32), b.full(sf.shape().constSlice(), 23, .i32)).bitAnd(255).to(.i8);
    return .{ .q = b.reshape(q, &.{ rows, cols }), .s = b.reshape(bits, &.{ rows, groups }) };
}

pub fn combineBlock(tokens: i64, hidden: i64) i64 {
    // Keep at least 512 CTAs before increasing per-CTA reduction work.
    const elements = tokens * hidden;
    if (tokens > 1 and elements >= 512 * 2048) return 2048;
    if (tokens > 1 and elements >= 512 * 1024) return 1024;
    return 256;
}

/// Computes an upper bound on the number of expert tiles needed.
/// When there is only one token, reserve a single tile per selected expert.
pub fn tiles(tokens: i64, topk: i64, experts: i64, bn: i64) i64 {
    if (tokens == 1) return topk;
    return @min(tokens * topk, @divTrunc(tokens * topk + experts * (bn - 1) + bn - 1, bn));
}

// =============================================================================
// nvfp4_quantize_rows
// =============================================================================

/// NVFP4 quantization of activation rows, as `quantization.quantizeNvfp4Rows`, in one
/// program per row: the row's power-of-two scale, then the E4M3 scale and the E2M1 values
/// of every block of 16. Rows of gate and up projections are activated first, and rows
/// can take a weight, so a projection's GEMM reads what the previous one wrote.
pub const QuantizeNvfp4Rows = struct {
    pub const Cfg = struct {
        /// Values per quantized row.
        width: i64,
        input_dtype: DType,
        /// E4M3FN block scales, optionally stored as I8 bytes.
        scale_dtype: DType,
        strategy: Nvfp4QuantizationStrategy,
        /// Applied to input rows holding the gate values then the up values.
        activation: ?Activation,
        /// The dtype of each row's weight, applied after the activation.
        weight_dtype: ?DType,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "nvfp4_quantize_rows",
        .inputs = &.{ "x", "weights" },
        .outputs = &.{ "values", "scales", "row_scale" },
        .run = run,
    });

    pub fn supports(activation: ?Activation) bool {
        return if (activation) |kind| kind == .capped_swiglu else true;
    }

    const scale_min_normal = 0x1p-6;
    const scale_max = 448.0;

    const Candidate = struct { even: Value, odd: Value, scales: Value, err: Value };

    fn run(b: *Builder, c: Cfg) tri.FinishError!void {
        if (c.scale_dtype != .f8e4m3fn and c.scale_dtype != .i8) return error.InvalidMlir;
        if (!supports(c.activation)) return error.InvalidMlir;
        const a = try b.declareArgs(.{
            .x = .{ .ptr = c.input_dtype },
            .weights = .{ .ptr = c.weight_dtype orelse .f32 },
            .values = .{ .ptr = .i8 },
            .scales = .{ .ptr = c.scale_dtype },
            .row_scale = .{ .ptr = .f32 },
        });
        const pairs = @divExact(c.width, 2);
        const blocks = @divExact(c.width, 16);
        // Even and odd values share a byte, so the row is held as two padded halves.
        const half: i64 = @intCast(std.math.ceilPowerOfTwoAssert(u64, @intCast(pairs)));
        const row = b.programId(.x);
        const pair = ar(b, half);
        const in_row = pair.lt(pairs);

        const weight: ?Value = if (c.weight_dtype != null) b.load(a.weights.addPtr(row)).to(.f32) else null;
        var parts: [2]Value = undefined;
        for (&parts, 0..) |*part, parity| {
            const column = pair.mul(2).add(@as(i64, @intCast(parity)));
            var value = if (c.activation) |activation| blk: {
                const offsets = row.mul(2 * c.width).add(column);
                const gate = ld(b, a.x.addPtr(offsets), in_row, c.input_dtype, 0).to(.f32);
                const up = ld(b, a.x.addPtr(offsets.add(c.width)), in_row, c.input_dtype, 0).to(.f32);
                break :blk activate(b, activation, .{ .gate_up = .{ .gate = gate, .up = up } });
            } else ld(b, a.x.addPtr(row.mul(c.width).add(column)), in_row, c.input_dtype, 0).to(.f32);
            if (weight) |w| value = value.mul(w);
            // Rows are rounded to BF16 like the inputs of BF16 GEMMs.
            part.* = value.to(.bf16).to(.f32);
        }

        // A power of two keeps the block scales of the divided row in E4M3's normal range.
        const amax = parts[0].abs().max().maximum(parts[1].abs().max());
        const raw = amax.mul(1.0 / 1536.0).maximum(std.math.floatMin(f32));
        const row_scale = raw.bitCast(.i32).add(0x7fffff).bitAnd(@as(i32, @bitCast(@as(u32, 0xff800000)))).bitCast(.f32);
        b.store(a.row_scale.addPtr(row), row_scale);

        const even = b.reshape(parts[0].div(row_scale), &.{ @divExact(half, 8), 8 });
        const odd = b.reshape(parts[1].div(row_scale), &.{ @divExact(half, 8), 8 });
        const six = candidate(b, even, odd, 6);
        const chosen: Candidate = switch (c.strategy) {
            .largest_maps_to_six => six,
            .best_of_four_or_six => blk: {
                // The finer steps of amax/4 give up the largest value; ties keep amax/6.
                const four = candidate(b, even, odd, 4);
                const use_four = four.err.lt(six.err);
                const use_four_values = use_four.expandDims(1);
                break :blk .{
                    .even = b.select(b.broadcastTo(use_four_values, six.even.shape().constSlice()), four.even, six.even),
                    .odd = b.select(b.broadcastTo(use_four_values, six.odd.shape().constSlice()), four.odd, six.odd),
                    .scales = b.select(use_four, four.scales, six.scales),
                    .err = six.err,
                };
            },
        };

        const packed_values = b.reshape(chosen.even.add(chosen.odd.mul(16)), &.{half}).to(.i8);
        b.storeOpts(a.values.addPtr(row.mul(pairs).add(pair)), packed_values, .{ .mask = in_row });
        const block = ar(b, @divExact(half, 8));
        const scales = toFp8(b, chosen.scales, c.scale_dtype);
        b.storeOpts(a.scales.addPtr(row.mul(blocks).add(block)), scales, .{ .mask = block.lt(blocks) });
    }

    /// The codes of the blocks whose largest magnitude maps to `value_max`, with their
    /// E4M3 scales and absolute reconstruction errors.
    fn candidate(b: *Builder, even: Value, odd: Value, value_max: f32) Candidate {
        const amax = blockMax(even, value_max).maximum(blockMax(odd, value_max));
        // E4M3 round-to-nearest, ties-to-even, of a normal value: three mantissa bits.
        const bits = amax.bitCast(.i32);
        const tie = b.shrui(bits, b.full(bits.shape().constSlice(), 20, .i32)).bitAnd(1);
        const scales = bits.add(tie).add(0x7ffff).bitAnd(@as(i32, @bitCast(@as(u32, 0xfff00000)))).bitCast(.f32);
        const divisor = scales.expandDims(1);
        const even_codes = e2m1(b, even.div(divisor));
        const odd_codes = e2m1(b, odd.div(divisor));
        const even_error = even_codes.value.mul(divisor).sub(even).abs().sumOpts(.{ .axis = 1 });
        const odd_error = odd_codes.value.mul(divisor).sub(odd).abs().sumOpts(.{ .axis = 1 });
        return .{ .even = even_codes.code, .odd = odd_codes.code, .scales = scales, .err = even_error.add(odd_error) };
    }

    fn blockMax(x: Value, value_max: f32) Value {
        return x.abs().mul(1.0 / value_max).maximum(scale_min_normal).minimum(scale_max).maxOpts(.{ .axis = 1 });
    }

    /// E2M1 round-to-nearest, ties-to-even, with saturation: the 4-bit code, sign in
    /// bit 3, and the value it encodes.
    fn e2m1(b: *Builder, x: Value) struct { code: Value, value: Value } {
        const shape = x.shape().constSlice();
        const magnitude = x.abs();
        var code = b.full(shape, 7, .i32);
        var value = b.full(shape, 6.0, .f32);
        const thresholds = [_]f32{ 5, 3.5, 2.5, 1.75, 1.25, 0.75, 0.25 };
        const values = [_]f32{ 4, 3, 2, 1.5, 1, 0.5, 0 };
        for (thresholds, values, 0..) |threshold, rounded, i| {
            // Even codes win midpoint ties.
            const below = if (i % 2 == 0) magnitude.le(threshold) else magnitude.lt(threshold);
            code = b.select(below, b.full(shape, @as(i64, @intCast(6 - i)), .i32), code);
            value = b.select(below, b.full(shape, rounded, .f32), value);
        }
        const negative = x.lt(0.0);
        return .{
            .code = b.select(negative, code.add(8), code),
            .value = b.select(negative, b.constant(.f32, 0.0).sub(value), value),
        };
    }
};

test "NVFP4 row quantization emits native E4M3FN or byte scales" {
    const allocator = std.testing.allocator;
    for ([_]DType{ .f8e4m3fn, .i8 }) |scale_dtype| {
        const ir = try QuantizeNvfp4Rows.Kernel.emit(allocator, .{
            .width = 80,
            .input_dtype = .bf16,
            .scale_dtype = scale_dtype,
            .strategy = .best_of_four_or_six,
            .activation = null,
            .weight_dtype = null,
        });
        defer allocator.free(ir);
        try std.testing.expectEqual(scale_dtype == .f8e4m3fn, std.mem.indexOf(u8, ir, "f8E4M3FN") != null);
        try std.testing.expect(std.mem.indexOf(u8, ir, "!tt.ptr<i8>") != null);
    }
}

// =============================================================================
// mxfp4_triton_quant
// =============================================================================

pub const Quant = struct {
    pub const Cfg = struct {
        tokens: i64,
        hidden: i64,
    };

    pub const Kernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_quant", .inputs = &.{"x"}, .outputs = &.{ "q", "s" }, .run = run });

    fn run(b: *Builder, c: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{ .x = .{ .ptr = .bf16 }, .q = .{ .ptr = .f8e4m3fn }, .s = .{ .ptr = .i8 } });
        const rows = b.programId(.x).mul(quantRows(c.tokens)).add(ar(b, quantRows(c.tokens)));
        const block = b.programId(.y);
        const cols = block.mul(128).add(ar(b, 128));
        const offsets = rows.expandDims(1).mul(c.hidden).add(cols.expandDims(0));
        const mask = rows.lt(c.tokens).expandDims(1);
        const x = ld(b, a.x.addPtr(offsets), mask, .bf16, 0).to(.f32);
        const q = quant32(b, x);
        b.storeOpts(a.q.addPtr(offsets), q.q, .{ .mask = mask });
        const scale_offsets = rows.expandDims(1).mul(@divTrunc(c.hidden, 32)).add(block.mul(4).add(ar(b, 4)).expandDims(0));
        b.storeOpts(a.s.addPtr(scale_offsets), q.s, .{ .mask = mask });
    }
};

// =============================================================================
// mxfp4_triton_route
// =============================================================================

pub const Route = struct {
    pub const Cfg = struct {
        tokens: i64,
        topk: i64,
        expert_offset: i64,
    };

    pub const Kernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_route", .inputs = &.{"ids"}, .outputs = &.{ "counts", "pos" }, .run = run });

    fn run(b: *Builder, c: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{ .ids = .{ .ptr = .i32 }, .counts = .{ .ptr = .i32 }, .pos = .{ .ptr = .i32 } });
        const e = b.programId(.x);
        const p = ar(b, pow2(c.tokens * c.topk));
        const ids = ld(b, a.ids.addPtr(p), p.lt(c.tokens * c.topk), .i32, -1);
        const valid = p.lt(c.tokens * c.topk).bitAnd(ids.eq(e.add(c.expert_offset)));
        b.storeOpts(a.pos.addPtr(p), valid.to(.i32).cumsum().sub(1), .{ .mask = valid });
        b.store(a.counts.addPtr(e), valid.to(.i32).sum());
    }
};

// =============================================================================
// mxfp4_triton_route_atomic
// =============================================================================

pub const RouteAtomic = struct {
    pub const route_block = 1024;

    pub const Cfg = struct {
        tokens: i64,
        topk: i64,
        expert_offset: i64,
        experts: i64,
    };

    pub const Kernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_route_atomic", .inputs = &.{ "ids", "zeros" }, .outputs = &.{ "counts", "pos" }, .run = run });

    /// Routing for large batches, used by `scheduleForCute`.
    /// Each route takes the next free slot of its expert with an atomic
    /// increment of `counts` (zero-initialized through `zeros`). Slots within an
    /// expert are therefore unordered, which the grouped GEMMs do not care
    /// about: every routed row is computed independently.
    fn run(b: *Builder, c: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{ .ids = .{ .ptr = .i32 }, .zeros = .{ .ptr = .i32 }, .counts = .{ .ptr = .i32 }, .pos = .{ .ptr = .i32 } });
        const p = b.programId(.x).mul(route_block).add(ar(b, route_block));
        const in_range = p.lt(c.tokens * c.topk);
        const e = ld(b, a.ids.addPtr(p), in_range, .i32, -1).sub(ci(b, c.expert_offset));
        const valid = in_range.bitAnd(e.ge(0)).bitAnd(e.lt(c.experts));
        const slot = b.atomicRmwOpts(.add, a.counts.addPtr(e.maximum(0)), b.full(&.{route_block}, 1, .i32), .{ .mask = valid, .sem = .relaxed });
        b.storeOpts(a.pos.addPtr(p), slot, .{ .mask = valid });
    }
};

// =============================================================================
// mxfp4_triton_schedule
// =============================================================================

pub const Schedule = struct {
    pub const Cfg = struct {
        tokens: i64,
        topk: i64,
        expert_offset: i64,
        experts: i64,
        /// Expert groups the schedule may fill.
        capacity: i64,
        /// Routed rows per expert group, i.e. the consuming GEMM's tile N.
        group: i64,
    };

    pub const Kernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_schedule", .inputs = &.{ "ids", "counts", "pos" }, .outputs = &.{ "map", "perm", "sched" }, .run = run });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        const nt = cfg.capacity;
        // Route positions are i32 tensors; keep the group size in that type.
        const group: i32 = @intCast(cfg.group);
        const a = try b.declareArgs(.{ .ids = .{ .ptr = .i32 }, .counts = .{ .ptr = .i32 }, .pos = .{ .ptr = .i32 }, .map = .{ .ptr = .i32 }, .perm = .{ .ptr = .i32 }, .sched = .{ .ptr = .i32 } });
        const p = b.programId(.x).mul(128).add(ar(b, 128));
        const e = ld(b, a.ids.addPtr(p), p.lt(cfg.tokens * cfg.topk), .i32, -1).sub(ci(b, cfg.expert_offset));
        const es = ar(b, pow2(cfg.experts));
        const counts = ld(b, a.counts.addPtr(es), es.lt(cfg.experts), .i32, 0);
        const ts = counts.cdiv(group);
        const starts = ts.cumsum().sub(ts);
        var first = b.openIf(b.programId(.x).eq(0));
        {
            b.store(a.sched.addPtr(2 * nt), ts.sum());
            first.close();
        }
        const live = p.lt(cfg.tokens * cfg.topk).bitAnd(e.ge(0)).bitAnd(e.lt(cfg.experts));
        const safe = e.maximum(0).minimum(pow2(cfg.experts) - 1);
        const pos = ld(b, a.pos.addPtr(p), live, .i32, 0);
        const start = starts.gather(safe, 0);
        const tile = start.add(pos.div(group));
        const row = pos.rem(group);
        b.storeOpts(a.perm.addPtr(p), b.select(live, tile.mul(group).add(row), b.full(&.{128}, -1, .i32)), .{ .mask = p.lt(cfg.tokens * cfg.topk) });
        b.storeOpts(a.map.addPtr(tile.mul(group).add(row)), p, .{ .mask = live });
        b.storeOpts(a.sched.addPtr(tile), e, .{ .mask = live.bitAnd(row.eq(0)) });
        b.storeOpts(a.sched.addPtr(nt).addPtr(tile), counts.gather(safe, 0).sub(pos).minimum(group), .{ .mask = live.bitAnd(row.eq(0)) });
    }
};

// =============================================================================
// mxfp4_triton_combine
// =============================================================================

pub const Combine = struct {
    pub const Cfg = struct {
        tokens: i64,
        hidden: i64,
        topk: i64,
        expert_offset: i64,
        experts: i64,
        routing_weight_placement: RoutingWeightPlacement = .before_down,
        bn: i64,
        /// Normalizes each route's row before its after_down routing weight.
        norm: ?Norm = null,
    };

    /// y = x * rsqrt(sum(x²) / hidden + eps) * scale in FP32, rounded to BF16.
    pub const Norm = struct {
        eps: f32,
        /// FP32 `scale` input: null for none, {hidden} when shared, {experts, hidden} per local expert.
        scale: ?enum { shared, per_expert },
    };

    /// Combine without a norm scale.
    pub const Kernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_combine", .inputs = &.{ "d", "ids", "perm", "rw" }, .outputs = &.{"y"}, .run = run });
    /// Combine with a norm scale.
    pub const ScaledKernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_combine_scaled", .inputs = &.{ "d", "ids", "perm", "rw", "scale" }, .outputs = &.{"y"}, .run = runScaled });

    /// Columns per program: a norm needs whole rows.
    pub fn block(c: Cfg) i64 {
        if (c.norm == null) return combineBlock(c.tokens, c.hidden);
        // Beyond 16384 columns, the row no longer fits the registers of 8 warps.
        if (c.hidden > 16384) std.debug.panic("mxfp4_triton_combine: a norm supports at most 16384 hidden columns, got {}", .{c.hidden});
        return pow2(c.hidden);
    }

    pub fn grid(c: Cfg) [3]i32 {
        return .{ @intCast(c.tokens), @intCast(@divTrunc(c.hidden + block(c) - 1, block(c))), 1 };
    }

    pub fn numWarps(c: Cfg) i32 {
        return if (c.norm != null and block(c) >= 4096) 8 else 4;
    }

    fn run(b: *Builder, c: Cfg) tri.FinishError!void {
        if (c.norm) |norm| if (norm.scale != null) @panic("mxfp4_triton_combine: a norm scale requires Combine.ScaledKernel");
        return combineWithBn(b, c, false);
    }

    fn runScaled(b: *Builder, c: Cfg) tri.FinishError!void {
        if (c.norm == null or c.norm.?.scale == null) @panic("mxfp4_triton_combine_scaled: requires a norm scale");
        return combineWithBn(b, c, true);
    }

    fn combineWithBn(b: *Builder, c: Cfg, comptime scaled: bool) tri.FinishError!void {
        if (c.norm != null and c.routing_weight_placement != .after_down) @panic("mxfp4_triton_combine: a norm requires routing weights after the down projection");
        const a = if (scaled)
            try b.declareArgs(.{ .d = .{ .ptr = .bf16 }, .ids = .{ .ptr = .i32 }, .perm = .{ .ptr = .i32 }, .rw = .{ .ptr = .f32 }, .scale = .{ .ptr = .f32 }, .y = .{ .ptr = .bf16 } })
        else
            try b.declareArgs(.{ .d = .{ .ptr = .bf16 }, .ids = .{ .ptr = .i32 }, .perm = .{ .ptr = .i32 }, .rw = .{ .ptr = .f32 }, .y = .{ .ptr = .bf16 } });
        const t = b.programId(.x);
        const columns = block(c);
        const h = b.programId(.y).mul(columns).add(ar(b, columns));
        const shared_scale = if (scaled and c.norm.?.scale.? == .shared) ld(b, a.scale.addPtr(h), h.lt(c.hidden), .f32, 0) else null;
        var acc = b.zeros(&.{columns}, .f32);
        for (0..@intCast(c.topk)) |s| {
            const pair = t.mul(c.topk).add(@as(i64, @intCast(s)));
            const row = if (c.tokens == 1) pair.mul(c.bn) else b.load(a.perm.addPtr(pair));
            const valid = if (c.tokens == 1) v: {
                const e = b.load(a.ids.addPtr(pair)).sub(ci(b, c.expert_offset));
                break :v e.ge(0).bitAnd(e.lt(c.experts));
            } else row.ge(0);
            var value = ld(b, a.d.addPtr(row.mul(c.hidden).add(h)), valid.bitAnd(h.lt(c.hidden)), .bf16, 0).to(.f32);
            if (c.norm) |norm| {
                // Masked columns and routes without a local expert load zeros: they add nothing to the sum.
                value = value.mul(b.rsqrt(value.mul(value).sum().div(@as(f32, @floatFromInt(c.hidden))).add(norm.eps)));
                if (scaled) value = value.mul(shared_scale orelse per_expert: {
                    const e = b.load(a.ids.addPtr(pair)).sub(ci(b, c.expert_offset));
                    break :per_expert ld(b, a.scale.addPtr(e.mul(c.hidden).add(h)), valid.bitAnd(h.lt(c.hidden)), .f32, 0);
                });
                // Select dropped routes out: their zero rows normalize to NaN when eps is 0.
                value = b.select(valid.splatTo(&.{columns}), value.to(.bf16).to(.f32), b.zeros(&.{columns}, .f32));
            }
            if (c.routing_weight_placement == .after_down) {
                value = value.mul(ld(b, a.rw.addPtr(pair), valid, .f32, 0));
            }
            acc = acc.add(value);
        }
        b.storeOpts(a.y.addPtr(t.mul(c.hidden).add(h)), acc.to(.bf16), .{ .mask = h.lt(c.hidden) });
    }
};

// =============================================================================
// mxfp4 gemm
// =============================================================================

pub const GateUp = struct {
    pub const Cfg = GemmConfig;

    pub const Kernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_gate_up", .inputs = &.{ "q", "s", "w", "ws", "ids", "rw", "map", "sched" }, .outputs = &.{ "mid", "ms" }, .run = run });

    fn run(b: *Builder, c: Cfg) tri.FinishError!void {
        return gemm(b, c, .gate_up);
    }
};

pub const Down = struct {
    pub const Cfg = GemmConfig;

    pub const Kernel = tri.Kernel(Cfg, .{ .name = "mxfp4_triton_down", .inputs = &.{ "mid", "ms", "w", "ws", "ids", "sched" }, .outputs = &.{"d"}, .run = run });

    fn run(b: *Builder, c: Cfg) tri.FinishError!void {
        return gemm(b, c, .down);
    }
};

/// Activations produced by one gate/up program, from `widthDivisor()` times as many weight rows.
/// The narrow gated tile produces two complete scale groups.
pub fn upColumns(activation: Activation, tokens: i64) i64 {
    return if (activation.widthDivisor() == 2 and tokens <= 8) 64 else 128;
}

/// What an activation reads per output: gated activations take a gate and an up value.
pub const Projected = union(enum) {
    up: Value,
    gate_up: struct { gate: Value, up: Value },
};

/// `activation` in FP32, as `Activation.applyActivation` computes it.
pub fn activate(b: *Builder, activation: Activation, x: Projected) Value {
    switch (x) {
        .up => |up| return switch (activation) {
            .gelu => gelu(b, up),
            .relu => up.maximum(0.0),
            .relu2 => relu2: {
                const r = up.maximum(0.0);
                break :relu2 r.mul(r);
            },
            .silu => silu(b, up),
            .swiglu, .swiglu_step, .geglu, .geglu_tanh, .capped_swiglu => std.debug.panic("activation {s} reads a gate and an up value", .{@tagName(activation)}),
        },
        .gate_up => |projected| {
            var gate = projected.gate;
            var up = projected.up;
            return switch (activation) {
                .swiglu => |swiglu| {
                    if (swiglu.scale != null) @panic("Triton MoE kernels do not support swiglu scale");
                    if (swiglu.limit) |limit| {
                        gate = gate.minimum(limit);
                        up = up.minimum(limit).maximum(-limit);
                    }
                    if (swiglu.bias) |bias| up = up.add(bias);
                    return up.mul(silu(b, gate));
                },
                .swiglu_step => |step| {
                    gate = silu(b, gate);
                    if (step.limit) |limit| {
                        gate = gate.minimum(limit);
                        up = up.minimum(limit).maximum(-limit);
                    }
                    return gate.mul(up);
                },
                .capped_swiglu => |caps| {
                    const sigmoid = b.constant(.f32, 1.0).div(b.exp(b.constant(.f32, 0.0).sub(gate)).add(1.0));
                    return softcap(b, gate, caps.gate_cap).mul(sigmoid).mul(softcap(b, up, caps.up_cap));
                },
                .geglu, .geglu_tanh => gelu(b, gate).mul(up),
                .gelu, .relu, .relu2, .silu => std.debug.panic("activation {s} reads a single projection", .{@tagName(activation)}),
            };
        },
    }
}

/// `x * sigmoid(x)` as `x / (1 + exp(-x))`.
fn silu(b: *Builder, x: Value) Value {
    const ex = b.externElementwise(&.{x.mul(-1.0)}, x.shape().constSlice(), .f32, "libdevice", "", "__nv_expf");
    return b.divRn(x, ex.add(1.0));
}

/// The tanh approximation, as `Tensor.gelu`.
fn gelu(b: *Builder, x: Value) Value {
    const inner = x.add(x.mul(x).mul(x).mul(0.044715)).mul(std.math.sqrt(2.0 / std.math.pi));
    return tanh(b, inner, 2.0).add(1.0).mul(x).mul(0.5);
}

/// `cap * tanh(x / cap)`.
fn softcap(b: *Builder, x: Value, cap: f32) Value {
    return tanh(b, x, 2.0 / cap).mul(cap);
}

/// `tanh(x * twice / 2)` over the exponential Triton lowers.
fn tanh(b: *Builder, x: Value, twice: f32) Value {
    return b.constant(.f32, 1.0).sub(b.constant(.f32, 2.0).div(b.exp(x.mul(twice)).add(1.0)));
}

const GemmConfig = struct {
    tokens: i64,
    hidden: i64,
    intermediate: i64,
    experts: i64,
    topk: i64,
    expert_offset: i64 = 0,
    activation: Activation,
    scale_stride: i64,
    routing_weight_placement: RoutingWeightPlacement = .before_down,
    bn: i64,
    bk: i64,
};

const Projection = enum { gate_up, down };

fn gemm(b: *Builder, c: GemmConfig, comptime projection: Projection) tri.FinishError!void {
    const is_up = projection == .gate_up;
    const a = if (is_up) try b.declareArgs(.{ .q = .{ .ptr = .f8e4m3fn }, .s = .{ .ptr = .i8 }, .w = .{ .ptr = .i8 }, .ws = .{ .ptr = .i8 }, .ids = .{ .ptr = .i32 }, .rw = .{ .ptr = .f32 }, .map = .{ .ptr = .i32 }, .sched = .{ .ptr = .i32 }, .mid = .{ .ptr = .f8e4m3fn }, .ms = .{ .ptr = .i8 } }) else try b.declareArgs(.{ .q = .{ .ptr = .f8e4m3fn }, .s = .{ .ptr = .i8 }, .w = .{ .ptr = .i8 }, .ws = .{ .ptr = .i8 }, .ids = .{ .ptr = .i32 }, .sched = .{ .ptr = .i32 }, .d = .{ .ptr = .bf16 } });
    const block = b.programId(.x);
    const tile = b.programId(.y);
    const n = ar(b, c.bn);
    const nt = tiles(c.tokens, c.topk, c.experts, c.bn);
    const expert = if (c.tokens == 1) b.load(a.ids.addPtr(tile)).sub(ci(b, c.expert_offset)) else ld(b, a.sched.addPtr(tile), tile.lt(b.load(a.sched.addPtr(2 * nt))), .i32, 0);
    const valid = if (c.tokens == 1) expert.ge(0).bitAnd(expert.lt(c.experts)) else tile.lt(b.load(a.sched.addPtr(2 * nt)));
    var live = b.openIf(valid);
    {
        const count = if (c.tokens == 1) ci(b, 1) else b.load(a.sched.addPtr(nt).addPtr(tile));
        const pair = if (c.tokens == 1) b.full(&.{c.bn}, 0, .i32).add(tile) else if (is_up) ld(b, a.map.addPtr(tile.mul(c.bn).add(n)), n.lt(count), .i32, 0) else n;
        const width: i64 = if (is_up) c.activation.widthDivisor() * upColumns(c.activation, c.tokens) else 128;
        const ksize = if (is_up) c.hidden else c.intermediate;
        const rows = if (is_up) c.activation.widthDivisor() * c.intermediate else c.hidden;
        const m = block.mul(width).add(ar(b, width));
        const k = ar(b, c.bk);
        const ks = ar(b, @divExact(c.bk, 32));
        const row = if (is_up) pair.div(c.topk) else tile.mul(c.bn).add(n);
        const wd = b.makeTensorDescriptor(a.w.addPtr(expert.to(.i64).mul(@divTrunc(rows * ksize, 2))), &.{ ci(b, rows), ci(b, @divTrunc(ksize, 2)) }, &.{ b.constant(.i64, @divTrunc(ksize, 2)), b.constant(.i64, 1) }, .pad_zero, &.{ width, @divExact(c.bk, 2) }, .i8);
        var loop = b.openFor(0, @divTrunc(ksize + c.bk - 1, c.bk), 1, .{b.zeros(&.{ width, c.bn }, .f32)});
        {
            const sk = loop.iv.mul(@divExact(c.bk, 32)).add(ks);
            const kk = loop.iv.mul(c.bk).add(k);
            const w = b.descriptorLoad(wd, &.{ block.mul(ci(b, width)), loop.iv.mul(ci(b, @divExact(c.bk, 2))) }, &.{ width, @divExact(c.bk, 2) }, .i8);
            const scale_offset = m.expandDims(1).mul(c.scale_stride).add(sk.expandDims(0));
            const ws = ld(b, a.ws.addPtr(expert.to(.i64).mul(rows * c.scale_stride)).addPtr(scale_offset), sk.expandDims(0).lt(@divTrunc(ksize, 32)), .i8, 127);
            var mask = kk.expandDims(0).lt(ksize);
            var smask = sk.expandDims(0).lt(@divTrunc(ksize, 32));
            // The small-batch epilogue leaves padded rows unwritten.
            if (is_up or c.tokens <= 8) {
                mask = mask.bitAnd(n.lt(count).expandDims(1));
                smask = smask.bitAnd(n.lt(count).expandDims(1));
            }
            const x = ld(b, a.q.addPtr(row.expandDims(1).mul(ksize).add(kk.expandDims(0))), mask, .f8e4m3fn, 0);
            const xs = ld(b, a.s.addPtr(row.expandDims(1).mul(@divTrunc(ksize, 32)).add(sk.expandDims(0))), smask, .i8, 127);
            loop.yield(.{b.dotScaled(w, b.permute(x, &.{ 1, 0 }), loop.carried[0], ws, xs, .e2m1, .e4m3)});
        }
        const epilogue_n: i64 = if (c.tokens == 1) 1 else c.bn;
        const out_n = ar(b, epilogue_n);
        const acc = if (c.tokens == 1) live_row: {
            // The remaining MMA columns are padding during single-token decode.
            // Extract column zero before activation/reduction and output stores.
            var v = loop.results[0];
            var cols: i64 = c.bn;
            while (cols > 1) : (cols = @divTrunc(cols, 2)) {
                v = b.split(b.reshape(v, &.{ width, @divTrunc(cols, 2), 2 }))[0];
            }
            break :live_row b.reshape(v, &.{ 1, width }).to(.bf16);
        } else b.permute(loop.results[0], &.{ 1, 0 }).to(.bf16);
        if (is_up) {
            const columns = upColumns(c.activation, c.tokens);
            var mid = activate(b, c.activation, if (c.activation.widthDivisor() == 2) gated: {
                // Gate and up rows are interleaved pairwise.
                const halves = b.split(b.reshape(acc.to(.f32), &.{ epilogue_n, columns, 2 }));
                break :gated .{ .gate_up = .{ .gate = halves[0], .up = halves[1] } };
            } else .{ .up = acc.to(.f32) });
            if (c.routing_weight_placement == .before_down) {
                const rw = if (c.tokens == 1) b.load(a.rw.addPtr(tile)) else ld(b, a.rw.addPtr(pair), n.lt(count), .f32, 0).expandDims(1);
                mid = mid.mul(rw);
            }
            // Compute scales and quantize directly from the FP32 activation.
            const q = quant32(b, mid);
            const col = block.mul(columns).add(ar(b, columns));
            b.store(a.mid.addPtr(tile.mul(c.bn).add(out_n).expandDims(1).mul(c.intermediate).add(col.expandDims(0))), q.q);
            const scale_cols = block.mul(@divExact(columns, 32)).add(ar(b, @divExact(columns, 32)));
            b.store(a.ms.addPtr(tile.mul(c.bn).add(out_n).expandDims(1).mul(@divTrunc(c.intermediate, 32)).add(scale_cols.expandDims(0))), q.s);
        } else b.store(a.d.addPtr(tile.mul(c.bn).add(out_n).expandDims(1).mul(c.hidden).add(m.expandDims(0))), acc);
        live.close();
    }
}

// =============================================================================
// Decode FP8 block-128 MoE GEMV kernels (M <= 4, no block_m=16 WMMA padding)
// =============================================================================

/// Wave32-friendly decode GEMV for MoE gate_up + fused SwiGLU (fp8_block128).
/// Accumulates [block_n, 128] in registers across the entire K-loop and reduces
/// once at the end, avoiding inner-loop LDS barriers.
pub const FusedMoeGemvGateUpSwiglu = struct {
    pub const Cfg = struct {
        n_half: i64,
        k: i64,
        top_k: i64,
        block_n: i64 = 1,
        block_k: i64 = 512,
        weight_dtype: DType = .f8e4m3fn,
        scale_dtype: DType = .f32,
        activation: Activation = .{ .swiglu = .{} },
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_moe_gemv_gate_up_swiglu",
        .inputs = &.{ "x_ptr", "w_ptr", "ws_ptr", "topk_ids_ptr" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.block_k, 128) == 0);
        std.debug.assert(@rem(cfg.k, cfg.block_k) == 0);
        std.debug.assert(@rem(cfg.n_half, 128) == 0);
        std.debug.assert(@rem(128, cfg.block_n) == 0);

        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .bf16 },
            .w_ptr = .{ .ptr = cfg.weight_dtype },
            .ws_ptr = .{ .ptr = cfg.scale_dtype },
            .topk_ids_ptr = .{ .ptr = .i32 },
            .out_ptr = .{ .ptr = .bf16 },
        });

        const pid_n = b.programId(.x).to(.i64);
        const pid_tr = b.programId(.y).to(.i64);
        const tok = pid_tr.div(cfg.top_k);
        const expert_id = b.load(a.topk_ids_ptr.addPtr(pid_tr)).to(.i64);

        const n_base = pid_n.mul(cfg.block_n);
        const offs_n = n_base.add(b.arange(0, cfg.block_n, .i64));
        const offs_k = b.arange(0, cfg.block_k, .i64);
        const out_ptrs = a.out_ptr.addPtr(pid_tr.mul(cfg.n_half).add(offs_n));

        var live = b.openIf(expert_id.ge(0));
        {
            const k_scale_blocks = @divExact(cfg.k, 128);
            const scales_per_iter = @divExact(cfg.block_k, 128);
            const k_iters = @divExact(cfg.k, cfg.block_k);
            const n_scale_blocks = @divExact(cfg.n_half, 128);
            const n_scale_g = n_base.div(128);
            const n_scale_u = n_scale_g.add(n_scale_blocks);

            const w_gate_base = expert_id.mul(2 * cfg.n_half * cfg.k);
            const w_up_base = w_gate_base.add(cfg.n_half * cfg.k);
            const ws_expert_base = expert_id.mul(2 * n_scale_blocks * k_scale_blocks);
            const ws_gate_row = ws_expert_base.add(n_scale_g.mul(k_scale_blocks));
            const ws_up_row = ws_expert_base.add(n_scale_u.mul(k_scale_blocks));
            const x_base = tok.mul(cfg.k);

            if (cfg.block_n == 1 and scales_per_iter > 1) {
                // Wide 1D coalesced FP8 loads (e.g. block_k=512 = 16 bytes/lane = global_load_b128 on wave32).
                const row_off = n_base.mul(cfg.k);
                const offs_s = b.arange(0, scales_per_iter, .i64);
                var loop = b.openFor(@as(i64, 0), k_iters, @as(i64, 1), .{
                    b.zeros(&.{ scales_per_iter, 128 }, .f32),
                    b.zeros(&.{ scales_per_iter, 128 }, .f32),
                });
                {
                    const k_it = loop.iv;
                    const k_off = k_it.mul(cfg.block_k);
                    const s_off = k_it.mul(scales_per_iter);
                    const x_k = b.reshape(b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32), &.{ scales_per_iter, 128 });
                    const s_g = b.broadcastTo(b.load(a.ws_ptr.addPtr(ws_gate_row.add(s_off).add(offs_s))).to(.f32).expandDims(1), &.{ scales_per_iter, 128 });
                    const s_u = b.broadcastTo(b.load(a.ws_ptr.addPtr(ws_up_row.add(s_off).add(offs_s))).to(.f32).expandDims(1), &.{ scales_per_iter, 128 });
                    const tile_off = row_off.add(k_off).add(offs_k);
                    const w_g = b.reshape(b.load(a.w_ptr.addPtr(w_gate_base).addPtr(tile_off)).to(.f32), &.{ scales_per_iter, 128 });
                    const w_u = b.reshape(b.load(a.w_ptr.addPtr(w_up_base).addPtr(tile_off)).to(.f32), &.{ scales_per_iter, 128 });
                    loop.yield(.{
                        loop.carried[0].add(w_g.mul(x_k.mul(s_g))),
                        loop.carried[1].add(w_u.mul(x_k.mul(s_u))),
                    });
                }
                var gate = b.sum(b.reshape(loop.results[0], &.{cfg.block_k}));
                var up = b.sum(b.reshape(loop.results[1], &.{cfg.block_k}));
                const swiglu = cfg.activation.swiglu;
                if (swiglu.limit) |limit| {
                    gate = gate.minimum(limit);
                    up = up.minimum(limit).maximum(-limit);
                }
                if (swiglu.bias) |bias| up = up.add(bias);
                const activated = up.mul(gate.div(b.exp(gate.mul(-1.0)).add(1.0)));
                b.store(a.out_ptr.addPtr(pid_tr.mul(cfg.n_half).add(n_base)), activated.to(.bf16));
            } else if (cfg.block_n == 1) {
                const row_off = n_base.mul(cfg.k);
                var loop = b.openFor(@as(i64, 0), k_scale_blocks, @as(i64, 1), .{
                    b.zeros(&.{128}, .f32),
                    b.zeros(&.{128}, .f32),
                });
                {
                    const k_blk = loop.iv;
                    const k_off = k_blk.mul(128);
                    const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                    const s_g = b.load(a.ws_ptr.addPtr(ws_gate_row.add(k_blk))).to(.f32);
                    const s_u = b.load(a.ws_ptr.addPtr(ws_up_row.add(k_blk))).to(.f32);
                    const tile_off = row_off.add(k_off).add(offs_k);
                    const w_g = b.load(a.w_ptr.addPtr(w_gate_base).addPtr(tile_off)).to(.f32);
                    const w_u = b.load(a.w_ptr.addPtr(w_up_base).addPtr(tile_off)).to(.f32);
                    loop.yield(.{
                        loop.carried[0].add(w_g.mul(x_k.mul(s_g))),
                        loop.carried[1].add(w_u.mul(x_k.mul(s_u))),
                    });
                }
                var gate = b.sum(loop.results[0]);
                var up = b.sum(loop.results[1]);
                const swiglu = cfg.activation.swiglu;
                if (swiglu.limit) |limit| {
                    gate = gate.minimum(limit);
                    up = up.minimum(limit).maximum(-limit);
                }
                if (swiglu.bias) |bias| up = up.add(bias);
                const activated = up.mul(gate.div(b.exp(gate.mul(-1.0)).add(1.0)));
                b.store(a.out_ptr.addPtr(pid_tr.mul(cfg.n_half).add(n_base)), activated.to(.bf16));
            } else {
                const row_off_2d = b.broadcastTo(offs_n.mul(cfg.k).expandDims(1), &.{ cfg.block_n, 128 });

                var loop = b.openFor(@as(i64, 0), k_scale_blocks, @as(i64, 1), .{
                    b.zeros(&.{ cfg.block_n, 128 }, .f32),
                    b.zeros(&.{ cfg.block_n, 128 }, .f32),
                });
                {
                    const k_blk = loop.iv;
                    const k_off = k_blk.mul(128);
                    const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);

                    const s_g = b.load(a.ws_ptr.addPtr(ws_gate_row.add(k_blk))).to(.f32);
                    const s_u = b.load(a.ws_ptr.addPtr(ws_up_row.add(k_blk))).to(.f32);
                    const xg_2d = b.broadcastTo(x_k.mul(s_g).expandDims(0), &.{ cfg.block_n, 128 });
                    const xu_2d = b.broadcastTo(x_k.mul(s_u).expandDims(0), &.{ cfg.block_n, 128 });

                    const col_off_2d = b.broadcastTo(k_off.add(offs_k).expandDims(0), &.{ cfg.block_n, 128 });
                    const tile_off = row_off_2d.add(col_off_2d);

                    const w_g = b.load(a.w_ptr.addPtr(w_gate_base).addPtr(tile_off)).to(.f32);
                    const w_u = b.load(a.w_ptr.addPtr(w_up_base).addPtr(tile_off)).to(.f32);

                    loop.yield(.{
                        loop.carried[0].add(w_g.mul(xg_2d)),
                        loop.carried[1].add(w_u.mul(xu_2d)),
                    });
                }

                var gate = b.sumOpts(loop.results[0], .{ .axis = 1 });
                var up = b.sumOpts(loop.results[1], .{ .axis = 1 });
                const swiglu = cfg.activation.swiglu;
                if (swiglu.limit) |limit| {
                    gate = gate.minimum(limit);
                    up = up.minimum(limit).maximum(-limit);
                }
                if (swiglu.bias) |bias| up = up.add(bias);
                const activated = up.mul(gate.div(b.exp(gate.mul(-1.0)).add(1.0)));
                b.store(out_ptrs, activated.to(.bf16));
            }
        }
        live.close();
    }
};

/// Wave32-friendly decode GEMV for MoE down_proj + fused routing-weight multiply & top-k combine.
/// Accumulates [block_n, 128] in registers across all top-k routes and K-blocks,
/// performing a single reduction after both loops.
pub const FusedMoeGemvDownCombine = struct {
    pub const Cfg = struct {
        n_out: i64,
        k_in: i64,
        top_k: i64,
        block_n: i64 = 4,
        block_k: i64 = 128,
        weight_dtype: DType = .f8e4m3fn,
        scale_dtype: DType = .f32,
        routing_weight_dtype: DType = .f32,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_moe_gemv_down_combine",
        .inputs = &.{ "mid_ptr", "w_ptr", "ws_ptr", "topk_ids_ptr", "rw_ptr" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(cfg.block_k == 128);
        std.debug.assert(@rem(cfg.k_in, 128) == 0);
        std.debug.assert(@rem(cfg.n_out, 128) == 0);
        std.debug.assert(@rem(128, cfg.block_n) == 0);

        const a = try b.declareArgs(.{
            .mid_ptr = .{ .ptr = .bf16 },
            .w_ptr = .{ .ptr = cfg.weight_dtype },
            .ws_ptr = .{ .ptr = cfg.scale_dtype },
            .topk_ids_ptr = .{ .ptr = .i32 },
            .rw_ptr = .{ .ptr = cfg.routing_weight_dtype },
            .out_ptr = .{ .ptr = .bf16 },
        });

        const pid_n = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);

        const n_base = pid_n.mul(cfg.block_n);
        const offs_n = n_base.add(b.arange(0, cfg.block_n, .i64));
        const offs_k = b.arange(0, cfg.block_k, .i64);

        const k_blocks = @divExact(cfg.k_in, 128);
        const n_scale_blocks = @divExact(cfg.n_out, 128);
        const n_scale = n_base.div(128);
        const row_off_2d = b.broadcastTo(offs_n.mul(cfg.k_in).expandDims(1), &.{ cfg.block_n, cfg.block_k });

        var outer = b.openFor(@as(i64, 0), cfg.top_k, @as(i64, 1), .{b.zeros(&.{ cfg.block_n, cfg.block_k }, .f32)});
        {
            const tr = tok.mul(cfg.top_k).add(outer.iv);
            const expert_id = b.load(a.topk_ids_ptr.addPtr(tr)).to(.i64);
            const rw = b.load(a.rw_ptr.addPtr(tr)).to(.f32);
            const valid_e = expert_id.ge(0);
            const safe_e = b.select(valid_e, expert_id, b.constant(.i64, 0));
            const eff_rw = b.select(valid_e, rw, b.constant(.f32, 0.0));

            const w_expert_base = safe_e.mul(cfg.n_out * cfg.k_in);
            const ws_row = safe_e.mul(n_scale_blocks * k_blocks).add(n_scale.mul(k_blocks));
            const mid_base = tr.mul(cfg.k_in);

            var acc = outer.carried[0];
            const k_blocks_u: usize = @intCast(k_blocks);
            for (0..k_blocks_u) |kb_u| {
                const k_blk: i64 = @intCast(kb_u);
                const k_off: i64 = k_blk * 128;
                const a_k = b.load(a.mid_ptr.addPtr(mid_base.add(k_off).add(offs_k))).to(.f32);
                const s = b.load(a.ws_ptr.addPtr(ws_row.add(k_blk))).to(.f32);
                const a_2d = b.broadcastTo(a_k.mul(s.mul(eff_rw)).expandDims(0), &.{ cfg.block_n, cfg.block_k });
                const col_off_2d = b.broadcastTo(offs_k.add(k_off).expandDims(0), &.{ cfg.block_n, cfg.block_k });
                const w = b.load(a.w_ptr.addPtr(w_expert_base).addPtr(row_off_2d.add(col_off_2d))).to(.f32);
                acc = acc.add(w.mul(a_2d));
            }
            outer.yield(.{acc});
        }

        const out = b.sumOpts(outer.results[0], .{ .axis = 1 });
        b.store(a.out_ptr.addPtr(tok.mul(cfg.n_out).add(offs_n)), out.to(.bf16));
    }
};

/// Single-kernel MoE router top-K + softmax for small expert counts (<= 512, top_k <= 16).
/// Replaces sort + gather + softmax (3-4 kernels/layer) with 1 warp-level register kernel.
pub const RouterTopKSoftmax = struct {
    pub const Cfg = struct {
        num_experts: i64,
        block_e: i64,
        top_k: i64,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "router_topk_softmax",
        .inputs = &.{"logits_ptr"},
        .outputs = &.{ "scores", "ids" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(cfg.top_k > 0 and cfg.top_k <= 16);
        std.debug.assert(cfg.block_e >= cfg.num_experts);

        const a = try b.declareArgs(.{
            .logits_ptr = .{ .ptr = .f32 },
            .scores_ptr = .{ .ptr = .f32 },
            .ids_ptr = .{ .ptr = .i32 },
        });

        const tok = b.programId(.x).to(.i64);
        const offs = b.arange(0, cfg.block_e, .i32);
        const valid = offs.lt(@as(i32, @intCast(cfg.num_experts)));
        const neg_inf = b.constant(.f32, -std.math.inf(f32));
        const neg_inf_vec = b.splat(neg_inf, &.{cfg.block_e});
        const sentinel_idx = b.splat(b.constant(.i32, @as(i32, @intCast(cfg.block_e))), &.{cfg.block_e});

        var vals = b.loadOpts(a.logits_ptr.addPtr(tok.mul(cfg.num_experts).add(offs.to(.i64))), .{
            .mask = valid,
            .other = neg_inf_vec,
        });

        const top_k: usize = @intCast(cfg.top_k);
        var top_vals: [16]Value = undefined;
        var top_ids: [16]Value = undefined;
        for (0..top_k) |k| {
            const v = vals.max();
            const is_max = vals.eq(b.splat(v, &.{cfg.block_e}));
            const idx = b.select(is_max, offs, sentinel_idx).min();
            top_vals[k] = v;
            top_ids[k] = idx;
            vals = b.select(offs.eq(b.splat(idx, &.{cfg.block_e})), neg_inf_vec, vals);
        }

        const max_v = top_vals[0];
        var exps: [16]Value = undefined;
        var sum_exp = b.constant(.f32, 0.0);
        for (0..top_k) |k| {
            exps[k] = b.exp(top_vals[k].sub(max_v));
            sum_exp = sum_exp.add(exps[k]);
        }
        const inv_sum = b.constant(.f32, 1.0).div(sum_exp);
        const out_base = tok.mul(cfg.top_k);
        for (0..top_k) |k| {
            b.store(a.scores_ptr.addPtr(out_base.add(@as(i64, @intCast(k)))), exps[k].mul(inv_sum));
            b.store(a.ids_ptr.addPtr(out_base.add(@as(i64, @intCast(k)))), top_ids[k]);
        }
    }
};

test "decode FP8 block-128 MoE GEMV and RouterTopKSoftmax emit valid TTIR" {
    const allocator = std.testing.allocator;
    const ir_up = try FusedMoeGemvGateUpSwiglu.Kernel.emit(allocator, .{
        .n_half = 256,
        .k = 2048,
        .top_k = 8,
    });
    defer allocator.free(ir_up);
    try std.testing.expect(std.mem.indexOf(u8, ir_up, "@fused_moe_gemv_gate_up_swiglu") != null);

    const ir_down = try FusedMoeGemvDownCombine.Kernel.emit(allocator, .{
        .n_out = 2048,
        .k_in = 256,
        .top_k = 8,
    });
    defer allocator.free(ir_down);
    try std.testing.expect(std.mem.indexOf(u8, ir_down, "@fused_moe_gemv_down_combine") != null);

    const ir_router = try RouterTopKSoftmax.Kernel.emit(allocator, .{
        .num_experts = 256,
        .block_e = 256,
        .top_k = 8,
    });
    defer allocator.free(ir_router);
    try std.testing.expect(std.mem.indexOf(u8, ir_router, "@router_topk_softmax") != null);

    const ir_gemv = try Bf16Gemv.Kernel.emit(allocator, .{
        .n = 6176,
        .k = 2048,
    });
    defer allocator.free(ir_gemv);
    try std.testing.expect(std.mem.indexOf(u8, ir_gemv, "@bf16_gemv") != null);

    const ir_norm = try FusedRmsNormGated.Kernel.emit(allocator, .{
        .d = 128,
        .eps = 1e-6,
        .use_silu = true,
    });
    defer allocator.free(ir_norm);
    try std.testing.expect(std.mem.indexOf(u8, ir_norm, "@fused_rms_norm_gated") != null);

    const ir_sh_up = try FusedSharedGateUpSwiglu.Kernel.emit(allocator, .{
        .n_half = 256,
        .k = 2048,
    });
    defer allocator.free(ir_sh_up);
    try std.testing.expect(std.mem.indexOf(u8, ir_sh_up, "@fused_shared_gate_up_swiglu") != null);

    const ir_sh_dn = try FusedSharedDownGatedAdd.Kernel.emit(allocator, .{
        .n_out = 2048,
        .k_in = 256,
    });
    defer allocator.free(ir_sh_dn);
    try std.testing.expect(std.mem.indexOf(u8, ir_sh_dn, "@fused_shared_down_gated_add") != null);

    const ir_hc_norm = try HcCombineNorm.Kernel.emit(allocator, .{
        .hc_count = 4,
        .d = 2048,
        .eps = 1e-6,
        .has_combine = true,
    });
    defer allocator.free(ir_hc_norm);
    try std.testing.expect(std.mem.indexOf(u8, ir_hc_norm, "@hc_combine_norm") != null);

    const ir_hc_dn = try HcDownInjectAct.Kernel.emit(allocator, .{
        .rank = 256,
        .hc_count = 4,
        .k = 8192,
        .has_inject = true,
    });
    defer allocator.free(ir_hc_dn);
    try std.testing.expect(std.mem.indexOf(u8, ir_hc_dn, "@hc_down_inject_act") != null);

    const ir_hc_up = try HcUpGateMix.Kernel.emit(allocator, .{
        .hc_count = 4,
        .d = 2048,
        .rank = 256,
    });
    defer allocator.free(ir_hc_up);
    try std.testing.expect(std.mem.indexOf(u8, ir_hc_up, "@hc_up_gate_mix") != null);
}

// =============================================================================
// Wave32 BF16 decode GEMV, SharedExpert, FusedRmsNormGated, HyperConnections
// =============================================================================

/// Wave32-friendly BF16 GEMV for small-batch decode (M <= 4) with K % block_k == 0.
/// Accumulates [block_n, block_k] in registers and reduces once after the K-loop.
pub const Bf16Gemv = struct {
    pub const Cfg = struct {
        n: i64,
        k: i64,
        block_n: i64 = 4,
        block_k: i64 = 256,
        out_dtype: DType = .bf16,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "bf16_gemv",
        .inputs = &.{ "x_ptr", "w_ptr" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.k, cfg.block_k) == 0);

        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .bf16 },
            .w_ptr = .{ .ptr = .bf16 },
            .out_ptr = .{ .ptr = cfg.out_dtype },
        });

        const pid_n = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);

        const n_base = pid_n.mul(cfg.block_n);
        const offs_k = b.arange(0, cfg.block_k, .i64);
        const k_blocks = @divExact(cfg.k, cfg.block_k);
        const x_base = tok.mul(cfg.k);

        if (cfg.block_n == 1) {
            const w_base = n_base.mul(cfg.k);
            var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{cfg.block_k}, .f32)});
            {
                const k_off = loop.iv.mul(cfg.block_k);
                const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                const w_k = b.load(a.w_ptr.addPtr(w_base.add(k_off).add(offs_k))).to(.f32);
                loop.yield(.{loop.carried[0].add(w_k.mul(x_k))});
            }
            const out = b.sum(loop.results[0]);
            b.store(a.out_ptr.addPtr(tok.mul(cfg.n).add(n_base)), out.to(cfg.out_dtype));
            return;
        }

        const offs_n = n_base.add(b.arange(0, cfg.block_n, .i64));
        const mask_n = offs_n.lt(cfg.n);
        const mask_2d = b.broadcastTo(mask_n.expandDims(1), &.{ cfg.block_n, cfg.block_k });
        const row_off_2d = b.broadcastTo(offs_n.mul(cfg.k).expandDims(1), &.{ cfg.block_n, cfg.block_k });
        const zero_2d = b.zeros(&.{ cfg.block_n, cfg.block_k }, .bf16);

        var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{ cfg.block_n, cfg.block_k }, .f32)});
        {
            const k_off = loop.iv.mul(cfg.block_k);
            const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
            const x_2d = b.broadcastTo(x_k.expandDims(0), &.{ cfg.block_n, cfg.block_k });
            const col_off_2d = b.broadcastTo(k_off.add(offs_k).expandDims(0), &.{ cfg.block_n, cfg.block_k });
            const w = if (@rem(cfg.n, cfg.block_n) == 0)
                b.load(a.w_ptr.addPtr(row_off_2d.add(col_off_2d))).to(.f32)
            else
                b.loadOpts(a.w_ptr.addPtr(row_off_2d.add(col_off_2d)), .{
                    .mask = mask_2d,
                    .other = zero_2d,
                }).to(.f32);
            loop.yield(.{loop.carried[0].add(w.mul(x_2d))});
        }

        const out = b.sumOpts(loop.results[0], .{ .axis = 1 });
        const out_ptrs = a.out_ptr.addPtr(tok.mul(cfg.n).add(offs_n));
        if (@rem(cfg.n, cfg.block_n) == 0) {
            b.store(out_ptrs, out.to(cfg.out_dtype));
        } else {
            b.storeOpts(out_ptrs, out.to(cfg.out_dtype), .{ .mask = mask_n });
        }
    }
};

/// 1D BF16 GEMV with fused input sigmoid gate (`(x * sigmoid(gate)) @ W^T`).
/// Eliminates the standalone `attn_output * sigmoid(gate)` kernel before `o_proj`.
pub const Bf16GemvGated = struct {
    pub const Cfg = struct {
        n: i64,
        k: i64,
        block_k: i64 = 256,
        out_dtype: DType = .bf16,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "bf16_gemv_gated",
        .inputs = &.{ "x_ptr", "gate_ptr", "w_ptr" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.k, cfg.block_k) == 0);

        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .bf16 },
            .gate_ptr = .{ .ptr = .bf16 },
            .w_ptr = .{ .ptr = .bf16 },
            .out_ptr = .{ .ptr = cfg.out_dtype },
        });

        const n_idx = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);
        const offs_k = b.arange(0, cfg.block_k, .i64);
        const k_blocks = @divExact(cfg.k, cfg.block_k);
        const x_base = tok.mul(cfg.k);
        const w_base = n_idx.mul(cfg.k);

        var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{cfg.block_k}, .f32)});
        {
            const k_off = loop.iv.mul(cfg.block_k);
            const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
            const g_k = b.load(a.gate_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
            const sig_g = b.constant(.f32, 1.0).div(b.exp(g_k.mul(-1.0)).add(1.0));
            const xg_k = x_k.mul(sig_g).to(.bf16).to(.f32);
            const w_k = b.load(a.w_ptr.addPtr(w_base.add(k_off).add(offs_k))).to(.f32);
            loop.yield(.{loop.carried[0].add(w_k.mul(xg_k))});
        }
        const out = b.sum(loop.results[0]);
        b.store(a.out_ptr.addPtr(tok.mul(cfg.n).add(n_idx)), out.to(cfg.out_dtype));
    }
};

/// Fused SharedExpert gate_up GEMV + SwiGLU + scalar shared_expert_gate sigmoid.
/// Grid.x = (n_half / block_n) + 1; the extra WG computes sigmoid(dot(x, w_gate)).
pub const FusedSharedGateUpSwiglu = struct {
    pub const Cfg = struct {
        n_half: i64,
        k: i64,
        block_n: i64 = 4,
        block_k: i64 = 256,
        /// True when weight rows are interleaved `[g0, u0, g1, u1, ...]` (`FusionSpec.groups == null` on BF16);
        /// false when concatenated `[g0..g_{n-1}, u0..u_{n-1}]`.
        interleaved: bool = true,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_shared_gate_up_swiglu",
        .inputs = &.{ "x_ptr", "w_gu_ptr", "w_gate_ptr" },
        .outputs = &.{ "mid", "gate_out" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.n_half, cfg.block_n) == 0);
        std.debug.assert(@rem(cfg.k, cfg.block_k) == 0);

        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .bf16 },
            .w_gu_ptr = .{ .ptr = .bf16 },
            .w_gate_ptr = .{ .ptr = .bf16 },
            .mid_ptr = .{ .ptr = .bf16 },
            .gate_out_ptr = .{ .ptr = .f32 },
        });

        const pid_n = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);
        const n_blocks = @divExact(cfg.n_half, cfg.block_n);
        const k_blocks = @divExact(cfg.k, cfg.block_k);
        const offs_k = b.arange(0, cfg.block_k, .i64);
        const x_base = tok.mul(cfg.k);

        var is_gate = b.openIf(pid_n.eq(n_blocks));
        {
            var gloop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{cfg.block_k}, .f32)});
            {
                const k_off = gloop.iv.mul(cfg.block_k);
                const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                const w_k = b.load(a.w_gate_ptr.addPtr(k_off.add(offs_k))).to(.f32);
                gloop.yield(.{gloop.carried[0].add(x_k.mul(w_k))});
            }
            const g_sum = b.sum(gloop.results[0]).to(.bf16).to(.f32);
            const g_sig = b.constant(.f32, 1.0).div(b.exp(g_sum.mul(-1.0)).add(1.0)).to(.bf16).to(.f32);
            b.store(a.gate_out_ptr.addPtr(tok), g_sig);
        }
        is_gate.close();

        var is_gu = b.openIf(pid_n.lt(n_blocks));
        {
            const n_base = pid_n.mul(cfg.block_n);
            const offs_n = n_base.add(b.arange(0, cfg.block_n, .i64));
            const gate_row_off_2d = if (cfg.interleaved)
                b.broadcastTo(offs_n.mul(2 * cfg.k).expandDims(1), &.{ cfg.block_n, cfg.block_k })
            else
                b.broadcastTo(offs_n.mul(cfg.k).expandDims(1), &.{ cfg.block_n, cfg.block_k });
            const up_row_off_2d = if (cfg.interleaved)
                b.broadcastTo(offs_n.mul(2).add(1).mul(cfg.k).expandDims(1), &.{ cfg.block_n, cfg.block_k })
            else
                b.broadcastTo(offs_n.add(cfg.n_half).mul(cfg.k).expandDims(1), &.{ cfg.block_n, cfg.block_k });

            var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{
                b.zeros(&.{ cfg.block_n, cfg.block_k }, .f32),
                b.zeros(&.{ cfg.block_n, cfg.block_k }, .f32),
            });
            {
                const k_off = loop.iv.mul(cfg.block_k);
                const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                const x_2d = b.broadcastTo(x_k.expandDims(0), &.{ cfg.block_n, cfg.block_k });
                const col_off_2d = b.broadcastTo(k_off.add(offs_k).expandDims(0), &.{ cfg.block_n, cfg.block_k });
                const w_g = b.load(a.w_gu_ptr.addPtr(gate_row_off_2d.add(col_off_2d))).to(.f32);
                const w_u = b.load(a.w_gu_ptr.addPtr(up_row_off_2d.add(col_off_2d))).to(.f32);
                loop.yield(.{
                    loop.carried[0].add(w_g.mul(x_2d)),
                    loop.carried[1].add(w_u.mul(x_2d)),
                });
            }
            const gate = b.sumOpts(loop.results[0], .{ .axis = 1 });
            const up = b.sumOpts(loop.results[1], .{ .axis = 1 });
            const activated = up.mul(gate.div(b.exp(gate.mul(-1.0)).add(1.0)));
            b.store(a.mid_ptr.addPtr(tok.mul(cfg.n_half).add(offs_n)), activated.to(.bf16));
        }
        is_gu.close();
    }
};

/// Fused SharedExpert down_proj GEMV * shared_gate + addend (local MoE partial).
pub const FusedSharedDownGatedAdd = struct {
    pub const Cfg = struct {
        n_out: i64,
        k_in: i64,
        block_n: i64 = 4,
        block_k: i64 = 128,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_shared_down_gated_add",
        .inputs = &.{ "mid_ptr", "w_ptr", "gate_ptr", "addend_ptr" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.n_out, cfg.block_n) == 0);
        std.debug.assert(@rem(cfg.k_in, cfg.block_k) == 0);

        const a = try b.declareArgs(.{
            .mid_ptr = .{ .ptr = .bf16 },
            .w_ptr = .{ .ptr = .bf16 },
            .gate_ptr = .{ .ptr = .f32 },
            .addend_ptr = .{ .ptr = .bf16 },
            .out_ptr = .{ .ptr = .bf16 },
        });

        const pid_n = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);

        const offs_n = pid_n.mul(cfg.block_n).add(b.arange(0, cfg.block_n, .i64));
        const offs_k = b.arange(0, cfg.block_k, .i64);
        const k_blocks = @divExact(cfg.k_in, cfg.block_k);
        const mid_base = tok.mul(cfg.k_in);
        const row_off_2d = b.broadcastTo(offs_n.mul(cfg.k_in).expandDims(1), &.{ cfg.block_n, cfg.block_k });

        var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{ cfg.block_n, cfg.block_k }, .f32)});
        {
            const k_off = loop.iv.mul(cfg.block_k);
            const m_k = b.load(a.mid_ptr.addPtr(mid_base.add(k_off).add(offs_k))).to(.f32);
            const m_2d = b.broadcastTo(m_k.expandDims(0), &.{ cfg.block_n, cfg.block_k });
            const col_off_2d = b.broadcastTo(k_off.add(offs_k).expandDims(0), &.{ cfg.block_n, cfg.block_k });
            const w = b.load(a.w_ptr.addPtr(row_off_2d.add(col_off_2d))).to(.f32);
            loop.yield(.{loop.carried[0].add(w.mul(m_2d))});
        }

        const gate = b.load(a.gate_ptr.addPtr(tok));
        const out_offs = tok.mul(cfg.n_out).add(offs_n);
        const addend = b.load(a.addend_ptr.addPtr(out_offs)).to(.f32);
        const shared = b.sumOpts(loop.results[0], .{ .axis = 1 }).mul(gate);
        b.store(a.out_ptr.addPtr(out_offs), shared.add(addend).to(.bf16));
    }
};

/// Fused Router GEMV + SharedExpert gate_up SwiGLU + SharedExpert scalar gate sigmoid in ONE launch.
/// Grid.x = num_experts + s_n_half + 1 (1D full-row per WG, zero inner-loop LDS, saturates all CUs!).
pub const FusedRouterAndSharedGateUp = struct {
    pub const Cfg = struct {
        num_experts: i64,
        s_n_half: i64,
        k: i64,
        block_k: i64 = 1024,
        interleaved: bool = true,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_router_and_shared_gate_up",
        .inputs = &.{ "x_ptr", "w_router_ptr", "w_gu_ptr", "w_gate_ptr" },
        .outputs = &.{ "router_logits", "shared_mid", "shared_gate" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.k, cfg.block_k) == 0);
        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .bf16 },
            .w_router_ptr = .{ .ptr = .bf16 },
            .w_gu_ptr = .{ .ptr = .bf16 },
            .w_gate_ptr = .{ .ptr = .bf16 },
            .router_logits_ptr = .{ .ptr = .f32 },
            .shared_mid_ptr = .{ .ptr = .bf16 },
            .shared_gate_ptr = .{ .ptr = .f32 },
        });

        const pid = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);
        const k_blocks = @divExact(cfg.k, cfg.block_k);
        const offs_k = b.arange(0, cfg.block_k, .i64);
        const x_base = tok.mul(cfg.k);

        var is_router = b.openIf(pid.lt(cfg.num_experts));
        {
            const w_base = pid.mul(cfg.k);
            var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{cfg.block_k}, .f32)});
            {
                const k_off = loop.iv.mul(cfg.block_k);
                const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                const w_k = b.load(a.w_router_ptr.addPtr(w_base.add(k_off).add(offs_k))).to(.f32);
                loop.yield(.{loop.carried[0].add(w_k.mul(x_k))});
            }
            b.store(a.router_logits_ptr.addPtr(tok.mul(cfg.num_experts).add(pid)), b.sum(loop.results[0]));
        }
        is_router.close();

        const gu_end = cfg.num_experts + cfg.s_n_half;
        var is_gu = b.openIf(pid.ge(cfg.num_experts).bitAnd(pid.lt(gu_end)));
        {
            const idx = pid.sub(cfg.num_experts);
            const g_base = if (cfg.interleaved) idx.mul(2 * cfg.k) else idx.mul(cfg.k);
            const u_base = if (cfg.interleaved) idx.mul(2).add(1).mul(cfg.k) else idx.add(cfg.s_n_half).mul(cfg.k);
            var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{
                b.zeros(&.{cfg.block_k}, .f32),
                b.zeros(&.{cfg.block_k}, .f32),
            });
            {
                const k_off = loop.iv.mul(cfg.block_k);
                const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                const wg_k = b.load(a.w_gu_ptr.addPtr(g_base.add(k_off).add(offs_k))).to(.f32);
                const wu_k = b.load(a.w_gu_ptr.addPtr(u_base.add(k_off).add(offs_k))).to(.f32);
                loop.yield(.{
                    loop.carried[0].add(wg_k.mul(x_k)),
                    loop.carried[1].add(wu_k.mul(x_k)),
                });
            }
            const gate = b.sum(loop.results[0]);
            const up = b.sum(loop.results[1]);
            const act = up.mul(gate.div(b.exp(gate.mul(-1.0)).add(1.0)));
            b.store(a.shared_mid_ptr.addPtr(tok.mul(cfg.s_n_half).add(idx)), act.to(.bf16));
        }
        is_gu.close();

        var is_sg = b.openIf(pid.eq(gu_end));
        {
            var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{cfg.block_k}, .f32)});
            {
                const k_off = loop.iv.mul(cfg.block_k);
                const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                const w_k = b.load(a.w_gate_ptr.addPtr(k_off.add(offs_k))).to(.f32);
                loop.yield(.{loop.carried[0].add(w_k.mul(x_k))});
            }
            const g_sum = b.sum(loop.results[0]).to(.bf16).to(.f32);
            const g_sig = b.constant(.f32, 1.0).div(b.exp(g_sum.mul(-1.0)).add(1.0)).to(.bf16).to(.f32);
            b.store(a.shared_gate_ptr.addPtr(tok), g_sig);
        }
        is_sg.close();
    }
};

/// Fused FP8 block-128 MoE down_proj + top-k combine + BF16 SharedExpert down_proj * shared_gate!
/// Eliminates the separate `fused_shared_down_gated_add` kernel and intermediate `r_partial` DRAM traffic.
pub const FusedMoeAndSharedDownCombine = struct {
    pub const Cfg = struct {
        n_out: i64,
        k_in: i64,
        s_k_in: i64,
        top_k: i64,
        block_n: i64 = 8,
        weight_dtype: DType = .f8e4m3fn,
        scale_dtype: DType = .f32,
        routing_weight_dtype: DType = .f32,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_moe_and_shared_down_combine",
        .inputs = &.{ "mid_ptr", "w_ptr", "ws_ptr", "topk_ids_ptr", "rw_ptr", "s_mid_ptr", "s_w_ptr", "s_gate_ptr" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.k_in, 128) == 0);
        std.debug.assert(@rem(cfg.s_k_in, 128) == 0);
        std.debug.assert(@rem(cfg.n_out, 128) == 0);
        std.debug.assert(@rem(128, cfg.block_n) == 0);

        const a = try b.declareArgs(.{
            .mid_ptr = .{ .ptr = .bf16 },
            .w_ptr = .{ .ptr = cfg.weight_dtype },
            .ws_ptr = .{ .ptr = cfg.scale_dtype },
            .topk_ids_ptr = .{ .ptr = .i32 },
            .rw_ptr = .{ .ptr = cfg.routing_weight_dtype },
            .s_mid_ptr = .{ .ptr = .bf16 },
            .s_w_ptr = .{ .ptr = .bf16 },
            .s_gate_ptr = .{ .ptr = .f32 },
            .out_ptr = .{ .ptr = .bf16 },
        });

        const pid_n = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);

        const n_base = pid_n.mul(cfg.block_n);
        const k_blocks = @divExact(cfg.k_in, 128);
        const n_scale_blocks = @divExact(cfg.n_out, 128);
        const n_scale = n_base.div(128);

        if (cfg.block_n == 1 and cfg.k_in == 256 and cfg.s_k_in == 256) {
            // Pure 1D full-row fast path: 256B coalesced FP8 loads + 512B BF16 loads, 1 warp/WG, 2048 WGs!
            const offs_k256 = b.arange(0, 256, .i64);
            const is_lo = offs_k256.lt(128);
            const row_off = n_base.mul(256);

            var outer = b.openFor(@as(i64, 0), cfg.top_k, @as(i64, 1), .{b.zeros(&.{256}, .f32)});
            {
                const tr = tok.mul(cfg.top_k).add(outer.iv);
                const expert_id = b.load(a.topk_ids_ptr.addPtr(tr)).to(.i64);
                const rw = b.load(a.rw_ptr.addPtr(tr)).to(.f32);
                const valid_e = expert_id.ge(0);
                const safe_e = b.select(valid_e, expert_id, b.constant(.i64, 0));
                const eff_rw = b.select(valid_e, rw, b.constant(.f32, 0.0));

                const w_base = safe_e.mul(cfg.n_out * 256).add(row_off);
                const ws_row = safe_e.mul(n_scale_blocks * 2).add(n_scale.mul(2));
                const s0 = b.load(a.ws_ptr.addPtr(ws_row)).to(.f32);
                const s1 = b.load(a.ws_ptr.addPtr(ws_row.add(1))).to(.f32);
                const scale_v = b.select(is_lo, b.splat(s0, &.{256}), b.splat(s1, &.{256})).mul(eff_rw);

                const a_k = b.load(a.mid_ptr.addPtr(tr.mul(256).add(offs_k256))).to(.f32);
                const w_k = b.load(a.w_ptr.addPtr(w_base.add(offs_k256))).to(.f32);
                outer.yield(.{outer.carried[0].add(w_k.mul(a_k.mul(scale_v)))});
            }

            const s_gate = b.load(a.s_gate_ptr.addPtr(tok));
            const sm_k = b.load(a.s_mid_ptr.addPtr(tok.mul(256).add(offs_k256))).to(.f32);
            const sw_k = b.load(a.s_w_ptr.addPtr(row_off.add(offs_k256))).to(.f32);
            const total_acc = outer.results[0].add(sw_k.mul(sm_k.mul(s_gate)));
            b.store(a.out_ptr.addPtr(tok.mul(cfg.n_out).add(n_base)), b.sum(total_acc).to(.bf16));
            return;
        }

        const offs_n = n_base.add(b.arange(0, cfg.block_n, .i64));
        const offs_k = b.arange(0, 128, .i64);
        const row_off_2d = b.broadcastTo(offs_n.mul(cfg.k_in).expandDims(1), &.{ cfg.block_n, 128 });

        var outer = b.openFor(@as(i64, 0), cfg.top_k, @as(i64, 1), .{b.zeros(&.{ cfg.block_n, 128 }, .f32)});
        {
            const tr = tok.mul(cfg.top_k).add(outer.iv);
            const expert_id = b.load(a.topk_ids_ptr.addPtr(tr)).to(.i64);
            const rw = b.load(a.rw_ptr.addPtr(tr)).to(.f32);
            const valid_e = expert_id.ge(0);
            const safe_e = b.select(valid_e, expert_id, b.constant(.i64, 0));
            const eff_rw = b.select(valid_e, rw, b.constant(.f32, 0.0));

            const w_expert_base = safe_e.mul(cfg.n_out * cfg.k_in);
            const ws_row = safe_e.mul(n_scale_blocks * k_blocks).add(n_scale.mul(k_blocks));
            const mid_base = tr.mul(cfg.k_in);

            var acc = outer.carried[0];
            const k_blocks_u: usize = @intCast(k_blocks);
            for (0..k_blocks_u) |kb_u| {
                const k_blk: i64 = @intCast(kb_u);
                const k_off: i64 = k_blk * 128;
                const a_k = b.load(a.mid_ptr.addPtr(mid_base.add(k_off).add(offs_k))).to(.f32);
                const s = b.load(a.ws_ptr.addPtr(ws_row.add(k_blk))).to(.f32);
                const a_2d = b.broadcastTo(a_k.mul(s.mul(eff_rw)).expandDims(0), &.{ cfg.block_n, 128 });
                const col_off_2d = b.broadcastTo(offs_k.add(k_off).expandDims(0), &.{ cfg.block_n, 128 });
                const w = b.load(a.w_ptr.addPtr(w_expert_base).addPtr(row_off_2d.add(col_off_2d))).to(.f32);
                acc = acc.add(w.mul(a_2d));
            }
            outer.yield(.{acc});
        }

        // Fuse SharedExpert down_proj * shared_gate directly into the same accumulator!
        var acc = outer.results[0];
        const s_gate = b.load(a.s_gate_ptr.addPtr(tok));
        const s_mid_base = tok.mul(cfg.s_k_in);
        const s_row_off_2d = b.broadcastTo(offs_n.mul(cfg.s_k_in).expandDims(1), &.{ cfg.block_n, 128 });
        const s_k_blocks: usize = @intCast(@divExact(cfg.s_k_in, 128));
        for (0..s_k_blocks) |kb_u| {
            const k_off: i64 = @as(i64, @intCast(kb_u)) * 128;
            const sm_k = b.load(a.s_mid_ptr.addPtr(s_mid_base.add(k_off).add(offs_k))).to(.f32);
            const sm_2d = b.broadcastTo(sm_k.mul(s_gate).expandDims(0), &.{ cfg.block_n, 128 });
            const col_off_2d = b.broadcastTo(offs_k.add(k_off).expandDims(0), &.{ cfg.block_n, 128 });
            const sw = b.load(a.s_w_ptr.addPtr(s_row_off_2d.add(col_off_2d))).to(.f32);
            acc = acc.add(sw.mul(sm_2d));
        }

        const out = b.sumOpts(acc, .{ .axis = 1 });
        b.store(a.out_ptr.addPtr(tok.mul(cfg.n_out).add(offs_n)), out.to(.bf16));
    }
};

/// Single-kernel RMSNorm + gated activation (SiLU or Sigmoid) over power-of-2 head_dim (e.g. 128).
/// When `packed_group_stride > 0`, reads `gate` directly from packed grouped `qkvzab` without slicing.
pub const FusedRmsNormGated = struct {
    pub const Cfg = struct {
        d: i64,
        eps: f32,
        use_silu: bool,
        packed_group_stride: i64 = 0,
        packed_z_offset: i64 = 0,
        packed_heads_per_group: i64 = 1,
        packed_num_v_heads: i64 = 1,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "fused_rms_norm_gated",
        .inputs = &.{ "x_ptr", "gate_ptr", "weight_ptr" },
        .outputs = &.{"out"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .bf16 },
            .gate_ptr = .{ .ptr = .bf16 },
            .weight_ptr = .{ .ptr = .bf16 },
            .out_ptr = .{ .ptr = .bf16 },
        });

        const row = b.programId(.x).to(.i64);
        const offs = b.arange(0, cfg.d, .i64);
        const base = row.mul(cfg.d);

        const x = b.load(a.x_ptr.addPtr(base.add(offs))).to(.f32);
        const gate_base = if (cfg.packed_group_stride > 0) blk: {
            const tok = row.div(cfg.packed_num_v_heads);
            const hv = row.rem(cfg.packed_num_v_heads);
            const g = hv.div(cfg.packed_heads_per_group);
            const sub = hv.rem(cfg.packed_heads_per_group);
            const num_groups = @divExact(cfg.packed_num_v_heads, cfg.packed_heads_per_group);
            const tok_stride = num_groups * cfg.packed_group_stride;
            break :blk tok.mul(tok_stride).add(g.mul(cfg.packed_group_stride)).add(cfg.packed_z_offset).add(sub.mul(cfg.d));
        } else base;
        const g = b.load(a.gate_ptr.addPtr(gate_base.add(offs))).to(.f32);
        const w = b.load(a.weight_ptr.addPtr(offs)).to(.f32);

        const mean_sq = b.sum(x.mul(x)).mul(1.0 / @as(f32, @floatFromInt(cfg.d)));
        const inv_rms = b.rsqrt(mean_sq.add(cfg.eps));
        const sig = b.constant(.f32, 1.0).div(b.exp(g.mul(-1.0)).add(1.0));
        const g_act = if (cfg.use_silu) g.mul(sig) else sig;
        const out = x.mul(inv_rms).mul(w).mul(g_act);

        b.store(a.out_ptr.addPtr(base.add(offs)), out.to(.bf16));
    }
};

/// Fused HyperConnection combine (optional: `residual + value * injection`) + grouped RMSNorm (`weight + 1`).
/// Grid = `(num_tokens * hc_count, 1, 1)`.
pub const HcCombineNorm = struct {
    pub const Cfg = struct {
        hc_count: i64,
        d: i64,
        eps: f32,
        has_combine: bool,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "hc_combine_norm",
        .inputs = &.{ "residual_ptr", "value_ptr", "injection_ptr", "weight_ptr" },
        .outputs = &.{ "combined", "normalized" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        const a = try b.declareArgs(.{
            .residual_ptr = .{ .ptr = .bf16 },
            .value_ptr = .{ .ptr = .bf16 },
            .injection_ptr = .{ .ptr = .bf16 },
            .weight_ptr = .{ .ptr = .bf16 },
            .combined_ptr = .{ .ptr = .bf16 },
            .normalized_ptr = .{ .ptr = .bf16 },
        });

        const pid = b.programId(.x).to(.i64);
        const tok = pid.div(cfg.hc_count);
        const hc = pid.rem(cfg.hc_count);
        const offs = b.arange(0, cfg.d, .i64);
        const stream_off = pid.mul(cfg.d).add(offs);
        const w_off = hc.mul(cfg.d).add(offs);

        const res = b.load(a.residual_ptr.addPtr(stream_off)).to(.f32);
        const combined = if (cfg.has_combine) blk: {
            const val = b.load(a.value_ptr.addPtr(tok.mul(cfg.d).add(offs))).to(.f32);
            const inj = b.load(a.injection_ptr.addPtr(pid)).to(.f32);
            const c = res.add(val.mul(inj));
            b.store(a.combined_ptr.addPtr(stream_off), c.to(.bf16));
            break :blk c;
        } else res;

        const mean_sq = b.sum(combined.mul(combined)).mul(1.0 / @as(f32, @floatFromInt(cfg.d)));
        const inv_rms = b.rsqrt(mean_sq.add(cfg.eps));
        const w = b.load(a.weight_ptr.addPtr(w_off)).to(.f32).add(1.0);
        b.store(a.normalized_ptr.addPtr(stream_off), combined.mul(inv_rms).mul(w).to(.bf16));
    }
};

/// Fused HyperConnection down_inject GEMV (`[rank + hc_count, hc_count * d]`) + activation:
/// rows `0..rank-1` -> `silu(y / hc_count)` to `lowrank`;
/// rows `rank..rank+hc_count-1` -> `sigmoid(y / hc_count) * 2` to `injection`.
pub const HcDownInjectAct = struct {
    pub const Cfg = struct {
        rank: i64,
        hc_count: i64,
        k: i64,
        block_n: i64 = 4,
        block_k: i64 = 256,
        has_inject: bool = true,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "hc_down_inject_act",
        .inputs = &.{ "x_ptr", "w_ptr" },
        .outputs = &.{ "lowrank", "injection" },
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.rank, cfg.block_n) == 0);
        std.debug.assert(!cfg.has_inject or @rem(cfg.hc_count, cfg.block_n) == 0);
        std.debug.assert(@rem(cfg.k, cfg.block_k) == 0);

        const a = try b.declareArgs(.{
            .x_ptr = .{ .ptr = .bf16 },
            .w_ptr = .{ .ptr = .bf16 },
            .lowrank_ptr = .{ .ptr = .bf16 },
            .injection_ptr = .{ .ptr = .bf16 },
        });

        const pid_n = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);

        const n_base = pid_n.mul(cfg.block_n);
        const offs_n = n_base.add(b.arange(0, cfg.block_n, .i64));
        const offs_k = b.arange(0, cfg.block_k, .i64);
        const k_blocks = @divExact(cfg.k, cfg.block_k);
        const x_base = tok.mul(cfg.k);

        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(cfg.hc_count));
        const rank_blocks = @divExact(cfg.rank, cfg.block_n);

        if (cfg.block_n == 1) {
            const w_base = n_base.mul(cfg.k);
            var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{cfg.block_k}, .f32)});
            {
                const k_off = loop.iv.mul(cfg.block_k);
                const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
                const w_k = b.load(a.w_ptr.addPtr(w_base.add(k_off).add(offs_k))).to(.f32);
                loop.yield(.{loop.carried[0].add(w_k.mul(x_k))});
            }
            const scaled = b.sum(loop.results[0]).mul(inv_hc);
            const sig = b.constant(.f32, 1.0).div(b.exp(scaled.mul(-1.0)).add(1.0));
            if (cfg.has_inject) {
                var is_lr = b.openIf(pid_n.lt(rank_blocks));
                b.store(a.lowrank_ptr.addPtr(tok.mul(cfg.rank).add(n_base)), scaled.mul(sig).to(.bf16));
                is_lr.close();

                var is_inj = b.openIf(pid_n.ge(rank_blocks));
                b.store(a.injection_ptr.addPtr(tok.mul(cfg.hc_count).add(n_base.sub(cfg.rank))), sig.mul(2.0).to(.bf16));
                is_inj.close();
            } else {
                b.store(a.lowrank_ptr.addPtr(tok.mul(cfg.rank).add(n_base)), scaled.mul(sig).to(.bf16));
            }
            return;
        }

        const row_off_2d = b.broadcastTo(offs_n.mul(cfg.k).expandDims(1), &.{ cfg.block_n, cfg.block_k });
        var loop = b.openFor(@as(i64, 0), k_blocks, @as(i64, 1), .{b.zeros(&.{ cfg.block_n, cfg.block_k }, .f32)});
        {
            const k_off = loop.iv.mul(cfg.block_k);
            const x_k = b.load(a.x_ptr.addPtr(x_base.add(k_off).add(offs_k))).to(.f32);
            const x_2d = b.broadcastTo(x_k.expandDims(0), &.{ cfg.block_n, cfg.block_k });
            const col_off_2d = b.broadcastTo(k_off.add(offs_k).expandDims(0), &.{ cfg.block_n, cfg.block_k });
            const w = b.load(a.w_ptr.addPtr(row_off_2d.add(col_off_2d))).to(.f32);
            loop.yield(.{loop.carried[0].add(w.mul(x_2d))});
        }

        const scaled = b.sumOpts(loop.results[0], .{ .axis = 1 }).mul(inv_hc);
        const sig = b.constant(.f32, 1.0).div(b.exp(scaled.mul(-1.0)).add(1.0));

        if (cfg.has_inject) {
            var is_lr = b.openIf(pid_n.lt(rank_blocks));
            b.store(a.lowrank_ptr.addPtr(tok.mul(cfg.rank).add(offs_n)), scaled.mul(sig).to(.bf16));
            is_lr.close();

            var is_inj = b.openIf(pid_n.ge(rank_blocks));
            const inj_offs = offs_n.sub(cfg.rank);
            b.store(a.injection_ptr.addPtr(tok.mul(cfg.hc_count).add(inj_offs)), sig.mul(2.0).to(.bf16));
            is_inj.close();
        } else {
            b.store(a.lowrank_ptr.addPtr(tok.mul(cfg.rank).add(offs_n)), scaled.mul(sig).to(.bf16));
        }
    }
};

/// Fused HyperConnection `up` GEMV (`[hc_count * d, rank]`) + `sigmoid(gate) * normalized` + `mean(.hc)`.
/// Grid = `(d / block_d, num_tokens, 1)`.
pub const HcUpGateMix = struct {
    pub const Cfg = struct {
        hc_count: i64,
        d: i64,
        rank: i64,
        block_d: i64 = 4,
    };

    pub const Kernel = tri.Kernel(Cfg, .{
        .name = "hc_up_gate_mix",
        .inputs = &.{ "lowrank_ptr", "w_up_ptr", "normalized_ptr" },
        .outputs = &.{"mixed"},
        .run = run,
    });

    fn run(b: *Builder, cfg: Cfg) tri.FinishError!void {
        std.debug.assert(@rem(cfg.d, cfg.block_d) == 0);
        std.debug.assert(std.math.isPowerOfTwo(@as(usize, @intCast(cfg.rank))));

        const a = try b.declareArgs(.{
            .lowrank_ptr = .{ .ptr = .bf16 },
            .w_up_ptr = .{ .ptr = .bf16 },
            .normalized_ptr = .{ .ptr = .bf16 },
            .mixed_ptr = .{ .ptr = .bf16 },
        });

        const pid_d = b.programId(.x).to(.i64);
        const tok = b.programId(.y).to(.i64);

        const offs_r = b.arange(0, cfg.rank, .i64);
        const lr = b.load(a.lowrank_ptr.addPtr(tok.mul(cfg.rank).add(offs_r))).to(.f32);
        const hc_count_usize: usize = @intCast(cfg.hc_count);
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(cfg.hc_count));

        if (cfg.block_d == 1) {
            var mixed_acc = b.constant(.f32, 0.0);
            for (0..hc_count_usize) |hc_u| {
                const hc: i64 = @intCast(hc_u);
                const stream_d = pid_d.add(hc * cfg.d);
                const w = b.load(a.w_up_ptr.addPtr(stream_d.mul(cfg.rank).add(offs_r))).to(.f32);
                const gate = b.sum(w.mul(lr));
                const sig = b.constant(.f32, 1.0).div(b.exp(gate.mul(-1.0)).add(1.0));
                const norm = b.load(a.normalized_ptr.addPtr(tok.mul(cfg.hc_count * cfg.d).add(stream_d))).to(.f32);
                mixed_acc = mixed_acc.add(sig.mul(norm));
            }
            b.store(a.mixed_ptr.addPtr(tok.mul(cfg.d).add(pid_d)), mixed_acc.mul(inv_hc).to(.bf16));
            return;
        }

        const offs_d = pid_d.mul(cfg.block_d).add(b.arange(0, cfg.block_d, .i64));
        const lr_2d = b.broadcastTo(lr.expandDims(0), &.{ cfg.block_d, cfg.rank });
        const col_off_2d = b.broadcastTo(offs_r.expandDims(0), &.{ cfg.block_d, cfg.rank });

        var mixed_acc = b.zeros(&.{cfg.block_d}, .f32);
        for (0..hc_count_usize) |hc_u| {
            const hc: i64 = @intCast(hc_u);
            const stream_d = offs_d.add(hc * cfg.d);
            const row_off_2d = b.broadcastTo(stream_d.mul(cfg.rank).expandDims(1), &.{ cfg.block_d, cfg.rank });
            const w = b.load(a.w_up_ptr.addPtr(row_off_2d.add(col_off_2d))).to(.f32);
            const gate = b.sumOpts(w.mul(lr_2d), .{ .axis = 1 });
            const sig = b.constant(.f32, 1.0).div(b.exp(gate.mul(-1.0)).add(1.0));
            const norm = b.load(a.normalized_ptr.addPtr(tok.mul(cfg.hc_count * cfg.d).add(stream_d))).to(.f32);
            mixed_acc = mixed_acc.add(sig.mul(norm));
        }

        b.store(a.mixed_ptr.addPtr(tok.mul(cfg.d).add(offs_d)), mixed_acc.mul(inv_hc).to(.bf16));
    }
};

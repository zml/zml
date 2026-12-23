# XeGPU paged attention

This backend targets Intel Xe2 (Battlemage / Arc Pro B70, SIMD16) GPUs through
oneAPI/Level Zero via `zml.kernel.xegpu`. See the [parent README](../README.md)
for the attention equation, packed sequence metadata, and page addressing
contract.

[The wrapper](xegpu.zig) requires split KV caches. It merges query head groups,
transposes queries and caches into `[tokens, heads, head_dim]` and
`[pages, page_size, kv_heads, head_dim]`, normalizes optional sinks and relative
biases to FP32, dispatches an XeGPU kernel, and restores the query's tagged
layout for the output.

Supported query dtypes are `bf16`, `f16`, and `f32` (`head_dim` a positive
multiple of 16). Split KV caches may match the query dtype or store FP8
(`f8e4m3fn` or `f8e5m2`), which is dequantized on load in registers across all
standard and sparse kernels.

## Kernel dispatch (`.mask = .standard`)

- **`PagedDecodeDirect` / `PagedDecodeSplitK` + `PagedDecodeReduce`**
  ([paged_decode.zig](paged_decode.zig), `!is_prefill`, `bf16`/`f16` queries,
  `page_size % 16 == 0`, `head_dim <= 128` or multiple of 128 up to 1024):
  Zero-SLM mainloop using hardware 2D block loads (`xegpu.load_nd` `16x8xi32`
  with `transpose = [1, 0]` for `K^T` and `16x16` VNNI loads for `bf16`/`f16`
  `V`, falling back to coalesced `memref` loads with in-register FP8 unpack for
  `f8e4m3fn`/`f8e5m2` caches where 8-bit 2D block intrinsics are unavailable)
  feeding Xe2 XMX `xegpu.dpas` (`8x16 x 16x16 -> 8x16`). Combines two-level
  Split-K scaled dynamically to the device's `coreCountPerDevice()`, `hkv`-fastest
  grid scheduling, `BN = 32` paired zero-masking interior loops, and D-split
  multi-subgroup cooperation for wide heads (`head_dim = 256, 512`).
- **`PagedPrefillDpas`** ([paged_prefill.zig](paged_prefill.zig), `is_prefill`,
  `bf16`/`f16` queries, `page_size % 16 == 0`, `head_dim <= 256` or multiple of
  128 up to 1024):
  Multi-query GQA tiled prefill (`BM = 64` or `128` rows across 8–16 subgroups
  sharing K/V in the Xe2 core's L1 cache) with zero-SLM 2D block transpose/VNNI
  loads, reverse Q-block causal load balancing, and 3-stage loop splitting
  (`BN = 32` unmasked interior pair loop + exact per-row boundary/diagonal
  masking).
- **`PagedAttnDpas` / `PagedAttnSg16`** ([paged_attn.zig](paged_attn.zig)):
  General fallbacks covering `f32`, non-multiple-of-16 `page_size`, tiny
  surfaces (`hkv * head_dim * elem_bytes < 64`), and surfaces exceeding the
  24-bit LSC 2D block-load height limit.

## Kernel dispatch (`.mask = .indices`)

- **`PagedSparseDpasDirect` / `PagedSparseDpasSplitK` + `PagedDecodeReduce`**
  ([paged_sparse.zig](paged_sparse.zig), `bf16`/`f16` queries, `head_dim <= 128`
  or multiple of 128 up to 1024):
  Sparse token-index gather from paged KV caches (native or FP8) using Xe2 XMX
  DPAS across up to 8 GQA query heads, early empty-tile skipping, coalesced K
  SLM staging and zero-SLM coalesced V gathers, dynamic Split-K scaled to
  `coreCountPerDevice()`, and wide-head D-split cooperation.
- **`PagedSparseSg16`** ([paged_sparse.zig](paged_sparse.zig)):
  General SIMD16 fallback supporting `f32` queries and arbitrary `head_dim`
  multiples of 16.

All kernels support mixed prefill + decode batches, empty sequences, padding
query rows (zeroed safely with no NaNs), causal/non-causal/sliding-window and
sparse index masks (including negative/out-of-bounds/duplicate indices), custom
scale, rank-1 `{.h}` and rank-2 `{.b, .h}` sinks (including `-inf` disabled
sinks), and `{.b, .h, .distance}` relative biases.

Fused KV caches (`KvCache.dense`) are rejected.

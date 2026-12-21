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

Supported query/cache dtypes are `bf16`, `f16`, and `f32`, with matching dtypes
and `head_dim` a positive multiple of 16.

## Kernel dispatch (`.mask = .standard`)

- **`PagedDecodeDirect` / `PagedDecodeSplitK` + `PagedDecodeReduce`**
  ([paged_decode.zig](paged_decode.zig), `!is_prefill`, `bf16`/`f16`,
  `page_size % 16 == 0`, `head_dim <= 128` or multiple of 128 up to 1024):
  Zero-SLM mainloop using hardware 2D block loads (`xegpu.load_nd` `16x8xi32`
  with `transpose = [1, 0]` + `bitCast` for `K^T`, and `16x16` `packed = true`
  for `V`) feeding Xe2 XMX `xegpu.dpas` (`8x16 x 16x16 -> 8x16`). Combines
  two-level Split-K (strided page-cooperative intra-WG `ReduceK` in SLM +
  inter-WG 3D Split-K + SIMD16 segment reduce), `hkv`-fastest grid scheduling
  for L2/DRAM row-buffer locality, `BN = 32` paired zero-masking interior loops,
  and D-split multi-subgroup cooperation for wide heads (`head_dim = 256, 512`).
- **`PagedPrefillDpas`** ([paged_prefill.zig](paged_prefill.zig), `is_prefill`,
  `bf16`/`f16`, `page_size % 16 == 0`, `head_dim <= 256` or multiple of 128 up
  to 1024):
  Multi-query GQA tiled prefill (`BM = 64` or `128` rows across 8–16 subgroups
  sharing K/V in the Xe2 core's L1 cache) with zero-SLM 2D block transpose/VNNI
  loads, reverse Q-block causal load balancing, and 3-stage loop splitting
  (`BN = 32` unmasked interior pair loop + exact per-row boundary/diagonal
  masking).
- **`PagedAttnDpas` / `PagedAttnSg16`** ([paged_attn.zig](paged_attn.zig)):
  General fallbacks covering `f32`, non-multiple-of-16 `page_size`, tiny
  surfaces (`hkv * head_dim * 2 < 64`), surfaces exceeding the 24-bit LSC 2D
  block-load height limit, and explicit `.sg16` / `.dpas` selection.

All kernels support mixed prefill + decode batches, empty sequences, padding
query rows (zeroed safely with no NaNs), causal and non-causal masks, left
sliding windows, custom scale, rank-1 `{.h}` and rank-2 `{.b, .h}` sinks
(including `-inf` disabled sinks), and `{.b, .h, .distance}` relative biases.

Sparse index masks (`.mask = .indices`) and fused KV caches (`KvCache.dense`)
are rejected.

# Metal paged attention

This backend is automatically selected for Metal. See the
[parent README](../README.md) for the attention equation, packed sequence
metadata, and page addressing contract.

[The wrapper](metal.zig) requires split KV caches. It merges query head groups,
transposes queries and caches into the kernels' layouts, launches the
[dense](paged_attn.zig) or [sparse](sparse_attn.zig) Metal DSL kernels, and
restores the query's tagged layout for the output.

Queries and caches are `bf16` or `f16`; other dtypes panic.

## Standard masks (`.mask = .standard`)

Causal decode of one token per sequence with head dimension 32, 64, 128, 256 or
512 runs `paged_decode_gqa`, which stages each K/V chunk in threadgroup memory
once for up to eight query heads of a KV head, or `fa_vec_paged` for `bf16` with
one query head per KV head. Both split the KV positions over threadgroups as the
GPU core count and the number of rows allow, and a reduce kernel merges the
splits. Everything else runs a tiled kernel (head dimension 32, 64, 96, 128, 256
or 512): `pa_nax` on M5 and later GPUs, `paged_attention_tiled` on earlier ones.
The tiled kernels zero the output rows past the last real token.

Causal and non-causal standard masks, left sliding windows, custom scale,
`opts.sink` (`{.h}` or `{.b, .h}`), and `opts.rel_bias` are supported.

## Sparse index masks (`.mask = .indices`)

Explicit key selection (`i32` tensor tagged `{.b, .topk}` with `.topk > 0`) runs
[sparse_attn.zig](sparse_attn.zig) in both `bf16` and `f16`:

- `sparse_vec_paged` (and `sparse_vec_paged_reduce` when split) handles head
  dimensions 32, 64, 128, 256, and 512. Each simdgroup shares K/V loads across
  up to 4 query heads of a KV head (2 for `head_dim == 512`), packing at most
  256 threads per threadgroup, and skips all-invalid 32-slot chunks.
- `sparse_general_paged` handles any other `head_dim >= 1`.

Rank-1 `{.h}` and rank-2 `{.b, .h}` sinks (including `-inf` disabled sinks),
duplicate indices, custom scales, empty selections, empty sequences, and
inactive padding query rows are supported. `opts.rel_bias` is rejected with
`.mask = .indices`.

Fused caches are rejected by Metal paged attention. When sharding heads, keep
complete GQA groups together with matching query and cache head ownership. Each
local computation needs the full required key range, features, and matching
sequence metadata.

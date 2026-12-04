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

Causal `bf16` decode with head dimension 32, 64, 128, 256 or 512 runs
`fa_vec_paged`, which is `bf16` only: a threadgroup holds up to four query heads
of a KV head, times splits of the KV positions, at most 256 threads. Rows split
over the positions are merged by `fa_vec_paged_reduce`; the split count follows
the GPU core count and the number of rows. Everything else, `f16` decode
included, runs `paged_attention_tiled` (head dimension 32, 64, 96, 128, 256 or
512, pages of 8, 16, 32 or 64 positions), then `zero_padding_rows`.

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

# Review: `Attention` (timestral example)

## Source files

- `examples/timestral/layer.zig`: `Attention`, `SinCosRope`, `loadLinear`
- `examples/timestral/model.zig`: `Transformer.forward` (caller, tags of patches/masks/positions)
- `examples/timestral/masking.zig`: mask construction (bool, tags `{row, token_q, token_k}` / `{token, row_q, row_k}`)
- `zml/nn/nn.zig`: `zml.nn.sdpa` (expects q `{.h, .q, .hd}`, k/v `{.h, .k, .hd}`, additive mask), `Linear.forward`
- `zml/core/tensor.zig`: `splitAxis`, `mergeTranspose`, `chunkExact`, `concatenate`
- Reference: `../../mistralai/timestral/src/timestral/layers.py` (`Attention`, `_apply_rotary`, `_sdpa`, `TwoStreamMask`)

## Status

The bool mask is now turned into an additive 0 / -inf mask before `zml.nn.sdpa`. That part is correct.

## Issues in `Attention`

### Pick one feature-axis tag

Patches arrive as `{row, token, h}` and `loadLinear` contracts over `.d`, so the convention seems to be: the model dim is `.h`, renamed to `.d` just before each linear. Three places break it:

1. **`forwardQKV`:** `wQKV.forward(x, ...)` doesn't rename, so `x` has no `.d` to contract. It should use `x.renameTag(.h, .d)`, like the gate does.
2. **`sdpa`:** it merges the heads into `.d`. Then `h.mul(g)` (where `g` is tagged `.h`) and `h.renameTag(.h, .d)` before `wO` both fail. Merge into `.h` instead, but rename zml's `.h`/`.hd` back to `.head`/`.head_dim` first so the names don't clash.

### RoPE

3. **`forward`:** `applyRotary(qkv, sin_cos, .h)` rotates on `.h`, but q and k no longer have that axis. It should be `.head_dim`, and the caller must build `cos`/`sin` with `.head_dim` as well.

### sdpa sequence axes

4. The sequence axis is never renamed to `.q`/`.k`, so `zml.nn.sdpa`'s tag check fails.
   - time attention: q `.token`→`.q`, k/v `.token`→`.k`, mask `.token_q/.token_k`→`.q/.k`
   - variate attention: the same with `.row` and `.row_q/.row_k`
   - rename `.q` back to the sequence tag afterwards. `options.is_time` can choose the tag.

   Tensors have no layout, so the Python `permute` for variate attention is not needed. The remaining tag (`.row` for time, `.token` for variate) is the batch axis.

### Minor

5. `options.gate` is still unused, because `init` decides with `hasKey("_gate")`. Python uses the config value, and using it would also catch missing weights.
6. After fixing item 2, the `sdpa` doc comment (which still says the heads are merged into `.d`) must change too.
7. The TwoStreamMask TODO is only a speed optimization. The full mask already blocks the context→horizon quadrant, so results are the same without it.

## Outside Attention, in `Transformer.forward` (`model.zig`)

8. It asserts `positions` is tagged `{.row}`, but it should be `{.row, .token}` (that is what `masking.Position.forward` returns).
9. `self.rope(patches, positions)` should be `self.rope.forward(positions, .head_dim)`.

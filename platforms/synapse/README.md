# SynapseAI / Gaudi 2

Enable the native SynapseAI PJRT platform with:

```sh
bazel build --config=release \
  --@zml//platforms:synapse=true --@zml//platforms:cpu=false \
  //examples/llm //platforms/synapse:smoke
```

The platform dynamically loads the Gaudi StreamExecutor PJRT plugin. Set
`ZML_SYNAPSE_PLUGIN` to its shared-library path, or put
`libpjrt_c_api_gaudi_plugin.so` on the dynamic loader's search path. The plugin is
built separately in the XLA checkout; neither its SDK headers nor SynapseAI
libraries are needed to build ZML. No Python or framework bridge is used.

On the Gaudi machine, install the matching native SynapseAI runtime and driver.
Copy the locally built executable and its Bazel runtime files, the PJRT plugin,
and its C++ runtime dependencies. Do not build or check out source there.

```sh
export ZML_SYNAPSE_PLUGIN=/home/shadeform/gaudi-native/libpjrt_c_api_gaudi_plugin.so
export LD_LIBRARY_PATH=/home/shadeform/gaudi-native:/usr/lib/habanalabs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export GAUDI_MODULE_ID=0
export RUNFILES_DIR="$PWD/llm.runfiles"
./llm --model=/path/to/Llama-3.1-8B-Instruct \
  --backend=stablehlo --seqlen=128 --topk=1 --prompt=Hello
```

The loader defaults `GC_KERNEL_PATH` to
`/usr/lib/habanalabs/libtpc_kernels.so`, preserving an existing override. Set it
explicitly for another SDK installation. `GAUDI_MODULE_ID` selects the card's
native hardware module ID. The current plugin exposes one card per process.

ZML uses dense row-major layouts and buffered host/device transfers. It does not
advertise pinned host memory, GPU memory mapping, or GPU kernel backends for this
platform. With the packaged kernels installed, single-query attention with head
width 128 and 16 or 128 keys selects `gaudi.sdpa_decode_tpc` from `nn.sdpa`.
Other supported attention shapes select the native `gaudi.sdpa` graph operation.
Set `ZML_SYNAPSE_TPC_DECODE_SDPA=0` to use SDK attention for decode, or
`ZML_SYNAPSE_SDPA=0` to use the StableHLO path throughout. The generated decode
path requires the current plugin and its version-7 kernel bundle. Without a
configured kernel bundle, attention defaults to the SDK path.
The supported path uses matching F32/BF16 Q/K/V, the standard head tags, no
softmax bias, and an optional same-dtype mask tagged `.k` or `.q, .k`.
Other cases retain the StableHLO path.

`ops.synapseGraph` serializes generic graph IR with the native MLIR bytecode
writer, wraps it in the versioned `gaudi.graph` envelope, and emits a pure
StableHLO custom call. The current plugin accepts one result. Attention keeps
the existing K pre-scaling and requests F32 softmax for BF16, then restores
the original query layout. Synapse expands the payload into the surrounding
recipe; there is no host callback or Python component.

The XLA plugin is a bring-up prototype with limited HLO/type coverage. The
validated Llama path uses BF16 weights, a single device, static sequence length,
and greedy sampling (`--topk=1`). Stochastic sampling and multi-device execution
are not implemented.
The `smoke` target validates ZML platform initialization, StableHLO compilation,
buffer transfers, and numerical device execution of `(a+b)*b`.

## Validation

Both targets were built locally with the flags above and copied to
`/home/shadeform/zml-synapse` on the Gaudi 2 host. The arithmetic smoke test
passed on module ID 0 using the native plugin. Integration required adding
single-device Shardy cleanup, call inlining, and tuple simplification to the XLA
plugin's HLO pipeline.

Llama 3.1 8B Instruct was then tested using the checkpoint from
`/var/models/meta-llama/Llama-3.1-8B-Instruct`. All 291 tensors are BF16. Its four
shards were copied to `models/Llama-3.1-8B-Instruct` in the deployment directory
and verified against the source with SHA-256.

With the command above on module 0, prefill and decode compiled in 3.374 s and
2.774 s, and 14.96 GiB of weights loaded in 5.029 s. Prompt `Hello` generated:

```text
Hello! How can I assist you today?
```

The example reported 129.226 ms / 69.6 tokens/s for this short decode. This is a
single bring-up run, not a performance benchmark. The log is `llama31.log` in
the deployment directory, with a local copy under
`/tmp/zml-synapse-validation/`. The executable was built with CPU support
disabled. The complete model runs through the native Synapse plugin; neither
Python nor a framework bridge is involved.

A second run with prompt `What is 2 + 2? Answer with one number.` generated
`4` and exited successfully (`llama31-math.log`). The deployed artifacts match
the local builds:

```text
llm:    19f67cda4d5c32332a9766e71c82884d4f83deb2724d642173447bd442398c99
plugin: 407a14a92da97125d472dade6ac997fbf6b46141c020fe3195ee751fd7c3a984
```

Compiler bring-up added alias/donation handling, dense layout assignment,
batched dot, reductions, casts, RoPE arithmetic, gathers, and dynamic KV updates.
The example uses the process I/O instance for terminal output and generation;
model resolution/loading continues to use the virtual filesystem I/O instance.

## Repeated decode benchmark

The example can repeat a fixed prompt with fresh session state while sharing the
loaded weights. Prefill is excluded from the measured interval. It discards text
output and verifies that all warmup and measured runs have the same token hash.
The reported rate counts useful decode token steps; the first generated token comes
from prefill and is excluded when generation stops at the sequence limit.

```sh
RUNFILES_DIR="$PWD/bench/llm.runfiles" \
ZML_SYNAPSE_PLUGIN=/home/shadeform/gaudi-native/plugin-cse.so \
./bench/llm --model=models/Llama-3.1-8B-Instruct \
  --backend=stablehlo --seqlen=128 --topk=1 \
  --benchmark-runs=5 --benchmark-warmup=1 \
  --prompt='Count from 1 to 100, writing every number in order.'
```

Measurements on module 0:

| Change | Decode steps/s |
| --- | ---: |
| Original native implementation | 71.93 |
| Reuse native streams, workspace, and small pinned staging | 76.00 |
| Direct donated input/output aliases | 82.91 |
| XLA algebraic simplification and constant folding | 84–86 |
| PJRT flat execution hook, avoiding transient tuple tables | 90.99 |
| XLA fixed-point simplification with common-subexpression elimination | 93.40 |

All runs use BF16 weights, batch 1, greedy sampling, and 102 decode invocations
per run. Every run generated 103 tokens with hash `5ebc850e3844650e`. Earlier
ladder measurements used optional native profiling; the final 93.40 result has
profiling disabled. Small differences should be rechecked under identical
profiling settings. Logs are in `/home/shadeform/zml-synapse/perf/`; the final
measurement is `cse.log` and native validation is `cse-smoke.log`.

The original `llm` and baseline plugin remain preserved. The benchmark executable
and plugin variants were built locally and copied to the server. A direct PJRT
event-await experiment showed no meaningful benefit and was reverted. Enabling
Synapse's optional inference graph attribute failed compilation and was also
reverted. XLA's common PJRT client, buffer/event handling, HLO pass infrastructure,
and StreamExecutor remain in the execution path.

`--decode-chunk-size=N` optionally traces N dependent greedy Llama steps into
one ordinary StableHLO graph, sharing parameters and KV/RNG donation. Values
1–16 are supported, with 1 the default. A single-step graph handles a short
remainder at the sequence limit. Host EOS detection discards any generated
suffix after the first EOS; extra computed steps are counted separately.
The log reports `graph_calls` and `computed_decode_steps` so this extra work
is visible. The option currently requires Llama and `--topk=1`.

The long counting prompt produced identical hashes for chunk sizes 1, 4, 8,
and 16. The observed end-to-end rates were about 91, 108, 110, and 112 useful
steps/s respectively. An early-EOS math prompt also matched exactly, including
discarding the suffix of a four-step chunk. These loop rates include work
between forwards. For the requested forward-only metric, the native hardware
trace measured approximately 8.63 ms per token step (116 forwards/s), including
device scheduling gaps and excluding host inter-token work. See the XLA
plugin README for the trace-based breakdown.

The newer plugin enables a targeted XLA RMSNorm rewrite by default. It replaces
65 normalization cores per prefill/decode graph with native SDK RMSNorm nodes
while preserving the BF16 rounding boundary before learned scale multiplication.
A fresh baseline trace measured 8.59 ms per device forward; the RMSNorm versions
measured 8.15–8.17 ms (about 122–123 forwards/s). The standard SDK variant is used;
its fast variant showed no clear device-time advantage. Llama retained hash
`5ebc850e3844650e` in every measured run. Set both `GAUDI_RMS_NORM=0` and
`GAUDI_SOFTMAX=0` to disable the newer normalization rewrites.

The validated RMSNorm build is `/home/shadeform/gaudi-native/plugin-rms-default.so`.
The original plugin file is preserved as
`libpjrt_c_api_gaudi_plugin.before-rms.so`.
Logs are `perf/rms-default-llama.log` and `perf/rms-default-smoke.log`. The
native suite checks F32/BF16 RMSNorm at widths 4, 128 and 4096, one and three rows,
both SDK variants, and ordinary StableHLO normalization through the rewrite.

A head-major KV-cache experiment preserved the counting hash but increased DMA
transpose nodes from 64 to 128 and measured 8.19 ms per device forward. That
layout change was reverted. Its locally built binary and runfiles remain in
`bench-headmajor` on the execution host for reproducibility.

The XLA plugin also has an experimental activation-only TPC fusion policy. It
replaces the 32 gated-SiLU regions with locally compiled native kernels while
retaining the RMSNorm rewrite. Three alternating comparisons with the same
plugin build averaged 8.159 ms for baseline and 8.146 ms for generated activation
kernels, with the same counting hash. This approximately 0.16% improvement
remains opt-in. These measurements precede the default softmax rewrite below.
See the XLA Gaudi plugin README for export, local compilation and kernel-library
configuration. No TPC compiler is invoked on the Gaudi host.

The plugin also enables a targeted native softmax rewrite by default.
It replaces the stable F32 softmax cores while retaining outer mask guards
and BF16 conversions. Six matcher tests and native F32/BF16 tests cover widths
4/128, partial/full masks, NaNs and infinities. Three alternating comparisons
averaged 8.150 ms for the RMSNorm baseline and 8.094 ms with native softmax,
approximately 0.69% faster. Adding generated SiLU averaged 8.091 ms and remains
optional. All runs kept the counting hash.

The validated native-softmax build is
`/home/shadeform/gaudi-native/plugin-softmax-default.so`, SHA-256
`b5377c6d4423a6031578e3c5b9921f5d42be777ff42544980556dc707022896b`.
The former RMSNorm default is preserved through
`libpjrt_c_api_gaudi_plugin.before-softmax.so`. Set `GAUDI_SOFTMAX=0` for a
comparison with only the RMSNorm rewrite enabled.

The final default build passed the native suite and repeated counting benchmark.
Eight-step chunks also retained the counting hash, with 18 graph calls and
102 computed decode steps per run. Its three-run end-to-end rate was 115.82
useful steps/s; this includes inter-token work and is separate from device
forward time. Four-step chunks on the early-EOS math prompt retained hash
`a144eabf3c1cbbf4`, returning one useful token while discarding the unused suffix.
Logs use `perf/softmax-default-` on the execution host.

The generated-rotary build is `plugin-rotary-package.so`, SHA-256
`539c4215e250fdd36fe9858fbba0a3a76eccb28d8f52ea7816e1724db434b596`. It
automatically discovers the adjacent `gaudi-kernels/` directory, containing
the native custom library and four locally compiled rotary kernels. No extra
rotary flags or compiler are needed on the execution host. Explicit configuration
takes precedence; `GAUDI_TPC_ROTARY=0` disables automatic package discovery
and the rotary rewrite. The previous default is preserved through
`libpjrt_c_api_gaudi_plugin.before-rotary.so`.

The generated path replaces 64 rotary regions in both prefill and decode while
keeping the SDK fuser enabled. XLA emits the arithmetic, with native vector
indexing and group moves. BF16 preserves every intermediate rounding boundary
and matches the independent native-test reference exactly. Three alternating
comparisons averaged 8.093 ms for the native-softmax baseline and 7.903 ms for
generated rotary, about 2.35% faster and 126.5 device forwards/s. DMA copies
fall from 257 to 3. All measured runs preserve the counting hash.

All 30 local unit tests and the native suite pass. Package validation covers
automatic discovery, missing-bundle fallback, incomplete-bundle rejection and
compatibility with the older arithmetic bundle. Eight-step counting and
four-step early-EOS tests retain their original hashes. The former averages
119.46 useful end-to-end steps/s over three measured runs; this includes
inter-token work. Logs use `perf/rotary-package-` on the execution host.

The native SDPA path was then tested with a new locally built binary
in `bench-sdpa-final/` and `plugin-sdpa-gqa-fp32.so` (SHA-256
`a52d5a8aa2d8b25293ec11e9e08a12ba8463fab0455670d849bc2905b46dc7d4`). Three
alternating fresh-process comparisons with `ZML_SYNAPSE_SDPA=0` and `1` averaged
7.904 ms and 7.600 ms per device forward, respectively. This is 3.83% less
forward time, approximately 131.6 device forwards/s. All runs retain the
counting hash. The native attention graph eliminates all 64 DMA transpose
nodes; dense GEMM activity remains approximately 6.65 ms. The SDK still emits
batch-GEMM and softmax kernels for this decode shape.

These figures measure first-to-last hardware kernels, including internal gaps
and excluding inter-token host work. The native masked/non-square GQA fixtures
pass for F32/BF16, including fully masked rows and NaN masks. Logs and traces use
`perf/sdpa-{baseline,generated}-` and `perf/trace-sdpa-{baseline,generated}-` on the
execution host.
Four-step early-EOS execution also retains hash `a144eabf3c1cbbf4`, returning
one useful token from four computed steps; its log is `perf/sdpa-final-eos.log`.

At the native SDPA milestone, the public plugin linked to this validated build. The former
rotary plugin is preserved through `libpjrt_c_api_gaudi_plugin.before-sdpa.so`.
The default-enabled binary is in `bench-sdpa-default/`; through the public plugin
path and without an SDPA override it measures 7.602 ms, retaining the counting
hash. Its SHA-256 is
`eeeb946b99e6261699651c4e68198d0786c2e9c990eb30d0014ff50df46c3c83`.
Eight-step counting retains the same hash over three measured runs, with 18
graph calls and 102 computed decode steps per run. At sequence length 512,
native and StableHLO attention both generate 213 tokens with hash
`9404576dc13939ce`. Public validation logs use `perf/sdpa-public-`.

Packing Q/K/V and MLP gate/up weights once at load time was tested separately.
It used native `Loader.loadExecute` concatenation and output slices, avoiding
per-forward weight packing and duplicate checkpoint reads. The experiment
reduces dense MME nodes from 225 to 129 and retains the counting hash, but three
alternating comparisons average 7.598 ms for separate projections and 7.620 ms
for packed projections. Its source was reverted because device forward is
0.29% slower. The experimental binary remains in `bench-packed-projections-v2/`
with `ZML_SYNAPSE_PACK_PROJECTIONS=0`, `qkv`, `mlp` or `all`. The public binary
does not expose this option. Logs and traces use `perf/packed-match-` and
`perf/trace-packed-match-`.

## Generated decode attention

The locally built `bench-decode-final/llm` enables the packaged native TPC
attention kernel for one query, head width 128 and 16/128 keys. It reads the
sequence-major KV cache directly and combines QK, additive masking, F32 softmax
and weighted V. BF16 rounding boundaries are preserved. Large projections and
prefill retain the MME/SDK path. No Python or on-machine source compilation is
used.

Three alternating SDK/generated comparisons averaged 7.6055 ms and 7.4549 ms
per device forward, respectively: 1.98% less time, approximately 134.1 device
forwards/s. Every counting run retained hash `5ebc850e3844650e`. The trace
replaces 64 tiny attention matrix operations and separate softmax/casts with
32 TPC kernels, while retaining 225 dense GEMMs and zero DMA transposes.

Set `ZML_SYNAPSE_TPC_DECODE_SDPA=0` to compare against SDK attention. Other
sequence lengths retain SDK attention. The complete version-6 kernel package
is `/home/shadeform/gaudi-native/decode-final-package/`; native F32/BF16 tests
cover 16/128 keys, 17 query groups, nonzero masks, fully masked rows and NaNs.

At the version-6 milestone, the public plugin symlink resolved to this package; the prior native SDPA
build is preserved as `libpjrt_c_api_gaudi_plugin.before-decode-tpc.so`.
A run through the public path, without kernel or attention overrides, measured
7.4436 ms and retained the counting hash. Eight-step counting retains the same
hash, 18 graph calls and 102 computed steps. Four-step early EOS retains hash
`a144eabf3c1cbbf4`, with one useful token and four computed steps. Sequence
length 512 retains 213 tokens and hash `9404576dc13939ce`. Disabling bundle
discovery with `GAUDI_TPC_ROTARY=0` also preserves the counting hash and uses
SDK attention by default. Validation logs use `perf/decode-package-*.log`,
`perf/decode-public.log` and `perf/decode-no-bundle.log`.

## BF16 MAC and shared K/V loads

The version-7 plugin uses native BF16 multiply-accumulate with F32 accumulation
and packs softmax weights once. For an even GQA group count with at least 32 total query heads, it computes two
query heads together, sharing K/V loads. F32, odd group counts and smaller head counts retain the
single-head kernel. `GAUDI_TPC_DECODE_PAIR_HEADS=0` disables pairing for
comparison; `ZML_SYNAPSE_TPC_DECODE_SDPA=0` selects SDK attention instead.

Matched comparisons measured 7.4522 to 7.4376 ms for packed weights/native MAC,
and 7.4388 to 7.3852 ms for pairing. Attention activity falls to approximately
135 us across 32 layers; large projections remain on MME. Counting hashes
remain unchanged, and native F32/BF16 tests cover 16/128 keys, 4/17 groups,
nonzero masks, fully masked rows and NaNs. The package is
`/home/shadeform/gaudi-native/decode-paired-default-package/`, using the existing
`bench-decode-final/llm`. All source and TPC compilation happens locally.

A direct three-pair comparison against the prior installed version-6 plugin
measured 7.4465/7.4532/7.4575 ms versus 7.3893/7.3915/7.3806 ms for version 7.
The means are 7.4524 and 7.3871 ms: 0.88% less device-forward time, about
135.4 device forwards/s. These logs/traces use
`perf/decode-pair-public-match-{0,1}-{1,2,3}.log` and corresponding trace
directories. All six processes completed with the expected counting hashes.

At the paired-head milestone, the public plugin resolved to this version-7
package. Its preceding version-6
plugin is retained through `libpjrt_c_api_gaudi_plugin.before-paired.so`.
The final public-path check measured 7.3838 ms without kernel or attention
overrides. The 24 native generated-attention fixtures pass with automatic
selection; the earlier forced-pair check also passes all 24. Default decoding
and eight-step chunks retain counting hash `5ebc850e3844650e`. Four-step
early EOS retains `a144eabf3c1cbbf4`; sequence length 512 retains 213 tokens
and `9404576dc13939ce`. Validation logs use `perf/paired-package-*.log`,
`perf/paired-default-native-smoke.log` and `perf/paired-default-public.log`.

The saved optimized HLO in `perf/hlo-paired-package/` shows 32 attention calls
whose K operand is a single-user BF16 multiply by a broadcast scalar
`bf16[] constant(0.08838)`. Absorbing that multiply into attention could remove
a separate full-cache pass while preserving the cache format and BF16 product
round. This fusion has not yet been implemented or measured.

## XLA key-scale fusion

The XLA plugin now absorbs each single-user BF16 default key-scaling multiply
into the native TPC attention kernel. It preserves the BF16 scale/product
round before QK and leaves the cache representation intact. No ZML executable
change is needed; the existing `bench-decode-final/llm` selects the new path
with the complete fourteen-kernel version-7 package installed.

Three alternating comparisons averaged 7.3849 ms with separate scaling and
7.2961 ms with fusion: 1.20% less device-forward time, approximately 137.1
device forwards/s. Counting hashes match in all runs. The optimized HLO has
zero standalone key multiplies, down from 32. Set
`GAUDI_TPC_FUSE_K_SCALE=0` to disable this fusion.

The package is `/home/shadeform/gaudi-native/decode-key-scale-package/`, plugin
SHA-256 `7003e7d84596e8d0d65f30cfce3000dc0e416f2e4fedae5881679323d2831a29`.
All 45 unit tests pass, as do the 36 generated-attention fixtures with fusion
disabled and enabled. Builds and TPC compilation happen locally; no Python is
used in the runtime or test orchestration.

At the key-scale milestone, the public plugin symlink selected this package.
Its fresh device-forward check
measures 7.2983 ms without kernel or attention overrides. Default decoding,
eight-step chunks, four-step early EOS and sequence length 512 retain their
reference token hashes. The previous package remains available through
`libpjrt_c_api_gaudi_plugin.before-key-scale.so`.

## Generated index-only argmax

The XLA plugin recognizes index-only F32/BF16 argmax and emits two native TPC
kernels: a block scan and a final index reduction. Ordered integer keys preserve
first-NaN propagation, lowest-index ties, infinities and signed-zero equality.
Value users and unavailable kernel widths retain SDK lowering. Selection is
automatic with the complete version-8 bundle; set `GAUDI_TPC_ARGMAX=0` to
disable it. Older fourteen-kernel bundles continue to work.

Three alternating comparisons with the same private `plugin-argmax-v6.so`
and bundle measured 7.3019 ms with SDK sampling and 7.2775 ms with generated
sampling: 0.33% less device-forward time, approximately 137.4 device forwards/s.
All measurements use BF16 Llama 3.1 8B at sequence length 128 on one Gaudi 2
(module ID 0). They include internal device gaps and exclude host inter-token
work. Every counting run retains hash `5ebc850e3844650e`.

The final package is
`/home/shadeform/gaudi-native/decode-argmax-f32-package/`, plugin SHA-256
`6b16909e6346a40c87a5ca5563c69416009ffa19c7a998f9fe76b9231768d8ef`.
Its 28-kernel library has SHA-256
`b01401446db90d4f6a0fca1d46cb245317b4ccfa0d748d2a3d68a08aacf5d89b`.
The ZML executable remains `bench-decode-final/llm`. All source and TPC ELF
compilation happens locally, and execution uses native interfaces throughout.

All 47 unit tests pass. Native checks include 28 large F32/BF16 argmax cases,
two value-output fallback cases and 36 generated-attention fixtures. The
expanded fixtures exposed an SDK BF16 argmax bug for all-negative-infinity
rows; SDK fallback now widens exactly to F32 for the reductions and casts the
maximum back. Both explicit disabling and automatic fallback with the older
bundle pass. Default decoding and eight-step chunks retain the counting hash.
Four-step early EOS retains `a144eabf3c1cbbf4`; sequence length 512 retains
213 tokens and `9404576dc13939ce`. Package validation logs use
`perf/argmax-f32-package-*.log`; matched comparisons use
`perf/argmax-match-{0,1}-{1,2,3}.log` and corresponding trace/HLO directories.

At the argmax milestone, the public plugin symlink selected this package.
A fresh run through that path measured 7.2753 ms per device forward (137.45 forwards/s), retaining all
counting hashes. The previous package remains available through
`libpjrt_c_api_gaudi_plugin.before-argmax.so`. Public logs and trace use
`perf/argmax-f32-public.log` and `perf/trace-argmax-f32-public/gaudi-trace.tsv`.

## Rotary cache-write fusion

The XLA plugin now combines single-position K rotary embedding with its
dynamic cache write. The generated TPC kernel preserves BF16 rounding and
writes only the selected row. Binding reuse preserves the other cache rows;
the graph compiler copies storage when an old value remains live. There are
no additional DMA-copy nodes in the Llama trace.

Three alternating off/on pairs average 7.2701 and 7.2328 ms per device forward:
0.51% less time, approximately 138.3 forwards/s. These measurements use BF16
Llama 3.1 8B at sequence length 128 on one Gaudi 2 (module ID 0), include
internal device gaps and exclude host inter-token work. All counting hashes
match. The HLO has 32 fused cache calls, with separate rotary and SDK scatter
calls each reduced from 64 to 32; dense GEMMs remain 225.

Selection is automatic with the complete version-9, thirty-kernel bundle.
Set `GAUDI_TPC_ROTARY_CACHE=0` to disable it; older bundles retain ordinary
lowering. The package is
`/home/shadeform/gaudi-native/decode-rotary-cache-package/`, plugin SHA-256
`966e980d8c5a655debb63de4019a88905286a8a90827f6979a9c0baa28318fd1`.
Its native library has SHA-256
`5e25163c69d5c3cda544fc7b021f5760792099e79bbead4869778e628337a010`.
The executable remains `bench-decode-final/llm`.

All 51 unit tests pass. The 24 new native cache fixtures cover F32/BF16,
clamping, untouched rows, live old values and donation. The expanded argmax
and attention suites also pass. Normal decoding, eight-step chunks, four-step
early EOS and sequence length 512 retain their reference hashes. All source
and TPC ELF compilation happens locally, with native execution on the card.
Logs use `perf/rotary-cache-package-*.log` and
`perf/rotary-cache-match-{0,1}-{1,2,3}.log`, with corresponding trace/HLO
directories.

At the rotary/cache milestone, the public plugin symlink selected this
package. A fresh public-path trace measured 7.2289 ms per device forward (138.33 forwards/s), retaining the
counting hash. The previous argmax package is preserved through
`libpjrt_c_api_gaudi_plugin.before-rotary-cache.so`. The final plugin also
passes the expanded native suite using the preceding 28-kernel bundle.
Public evidence uses `perf/rotary-cache-public.log` and
`perf/trace-rotary-cache-public/gaudi-trace.tsv`.

## Attention with a fused V-cache write

The XLA plugin combines the remaining V-cache write with generated decode
attention. The kernel reads the new row directly for the selected position,
reads other positions from the old cache and stores the new row once per KV
head. Native tests verify untouched rows, old-cache users and non-donation.
BF16 rounding and the exact key scale are preserved.

Three alternating pairs average 7.2247 ms with separate writes and 7.1556 ms
with the combined kernel: 0.96% less device-forward time, approximately 139.75
forwards/s. Measurements use BF16 Llama 3.1 8B, sequence length 128, on one
Gaudi 2 (module ID 0). They include internal device gaps and exclude host
inter-token work. All counting hashes remain `5ebc850e3844650e`.

The HLO has 32 combined attention/update calls and zero remaining dynamic
cache updates. The device trace has zero SDK scatter kernels, with 225 dense
GEMMs and three DMA-copy nodes unchanged. K rotary/cache writes remain
separate. The complete version-10 bundle contains forty kernels. Selection
is automatic; `GAUDI_TPC_DECODE_UPDATE_V=0` disables this rewrite. Older
bundles retain their existing path.

All 58 unit tests pass. The 36 new native cases cover F32/BF16, 16/128 keys,
even/odd GQA groups, key scaling, clamping, cache preservation and special
masks/NaNs. They pass with forced BF16 pairing and automatic selection. The
existing native suites, default decoding, eight-step chunks, early EOS and
sequence length 512 retain their reference results. The final plugin also
passes the expanded native suite with the preceding 30-kernel bundle.

The package is `/home/shadeform/gaudi-native/decode-update-v-package/`,
plugin SHA-256
`4eef130e88da9e230e52f8abd25c085f78afc8b9f52208a622b4ddfa98776860`,
native-library SHA-256
`cf8c668fd8d1751eaf4583ecc2308e557b1eee8caec8f7cf8d4f7271cfd2dbd1`.
The executable remains `bench-decode-final/llm`. All source and TPC ELF
compilation happens locally, with native execution on the card. Validation
logs use `perf/decode-update-v-package-*.log`; matched logs use
`perf/decode-update-v-match-{0,1}-{1,2,3}.log` and corresponding trace/HLO
directories.

The public plugin symlink selects this package. A fresh public-path trace
measures 7.1560 ms per device forward (139.74 forwards/s), with the counting
hash unchanged and zero SDK scatters. The prior package remains available
through `libpjrt_c_api_gaudi_plugin.before-decode-update-v.so`. Public evidence
uses `perf/decode-update-v-public.log` and
`perf/trace-decode-update-v-public/gaudi-trace.tsv`.

## Matrix-engine profile and K/V packing experiment

An optional compiler diagnostic, `GAUDI_NODE_MAP_DIR`, writes
`<module>.nodes.tsv` into an existing directory. It maps native graph node
names and GUIDs to HLO instructions, result/operand shapes and dot contracting
dimensions. It does not change graph node names or emit tensor values. Pair it
with `GAUDI_TRACE_DIR` and `GAUDI_HLO_DUMP_DIR` to attribute hardware events.

A fresh profile maps all 225 decode GEMMs. Their weight operands total
15,009,316,864 bytes; their merged active time is 6.6035 ms within a 7.1530 ms
device forward. Estimated effective weight traffic is 2.273 TB/s. These are
estimates assuming each weight matrix is streamed once, not hardware memory
counter measurements. [Intel's architecture documentation](https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html)
lists 2.45 TB/s HBM bandwidth for Gaudi 2, giving a 6.1263 ms **weight-only**
floor. Activation/cache traffic and scheduling remain additional costs; the
floor is not a demonstrated full-forward latency.

| Phase | Weight bytes | Merged MME time (ms) |
| --- | ---: | ---: |
| Q/K/V projections | 1,610,612,736 | 0.7484 |
| Attention output projection | 1,073,741,824 | 0.5108 |
| MLP gate/up projections | 7,516,192,768 | 3.2296 |
| MLP down projection | 3,758,096,384 | 1.6662 |
| Vocabulary projection | 1,050,673,152 | 0.4484 |

The Q/K/V and gate/up nodes overlap. Summing individual node durations would
overstate their contribution to forward latency.

A locally built ZML experiment packs only K/V weights once during model load.
The initial off/on pair retains the counting hash but regresses device forward
from 7.1582 to 7.3369 ms despite reducing GEMMs from 225 to 193. Q/K/V phase time
increases from 0.7488 to 0.7544 ms, total MME activity grows by 83.7 us, and
engine idle time grows by 48.9 us. Packing couples K/V completion and may lose
useful overlap with the K rotary/cache write. The source change was reverted.
Both the LLM and activation-fixture executable built locally; activation
fixtures were not run. The native model runs and hardware traces establish the
performance loss.

The diagnostic-only private plugin is `plugin-mme-hlo-map.so`, SHA-256
`44b74ed4827dcbc8f13bab053dcbe0bc24e433302a7aa8886887d2918771a4b3`.
The public version-10 package and `bench-decode-final/llm` remain unchanged.
Evidence is retained in `/tmp/gaudi-perf/mme-profile-results.json`,
`mme-hlo-map.tar.gz`, `packed-kv-initial.tar.gz` and
`packed-kv-implementation.patch` on the build host. Remote logs use
`perf/mme-hlo-map.log` and `perf/packed-kv-initial-{0,1}.log`, with matching
trace/HLO directories. All measurements use one Gaudi 2, BF16 Llama 3.1 8B,
sequence length 128, and exclude host inter-token work.

## Query rotary/attention fusion experiment

A native BF16 prototype combined query rotary embedding with attention and the
V-cache write, preserving the individual BF16 arithmetic boundaries through
XLA's elemental emitter. It removed all 32 standalone query-rotary kernels.
The two modified unit targets and all seven Gaudi unit targets passed. Native
fixtures passed for 16/128 keys, even/odd GQA groups, key scaling, special masks
and preservation of live old caches; 24 cases exercised the combined path.

Three pairs in alternating order measured 7.1627 ms with separate rotary and
7.1556 ms with the combined kernel, a 0.10% mean difference. One pair regressed,
and engine idle time increased from 337.2 to 341.1 us. This does not establish a
reliable improvement. The prototype was not promoted and its source was
reverted. The public version-10 package remains the baseline.

Evidence is retained in `/tmp/gaudi-perf/query-rotary-matched-results.json`,
`query-rotary-initial.tar.gz`, `query-rotary-matched.tar.gz` and
`query-rotary-implementation.patch`. The locally built private plugin
`plugin-query-rotary-v1.so` has SHA-256
`355f2d4e01a424a4af127fde8289d24409b1be1b21a2a21cb7410d1eadbba5ae`.
The unchanged LLM executable and all six runs retain hash
`5ebc850e3844650e`. Measurements use one Gaudi 2 and BF16 Llama 3.1 8B at
sequence length 128, including internal device gaps and excluding host work.

## Physical weight-layout experiment

A native loader prototype transposes BF16 projection weights once, using ZML's
`Loader.loadExecute` and the existing Synapse transpose lowering. Decode then
contracts the first weight axis rather than the second. No transpose is added
to the timed forward; dense GEMMs remain 225 and DMA-copy nodes remain three.
The executable and native plugin are built locally and copied to the card.

Transposing all projections preserves the counting hash but initially regresses
forward from 7.1535 to 7.1715 ms. MLP down projections improve from 1.6687 to
1.6365 ms, while gate/up projections regress from 3.2327 to 3.2894 ms.

A second binary tests only the down projections. Three alternating pairs give:

| Metric | Original layout | Down-only transpose |
| --- | ---: | ---: |
| Device forward | 7.1562 ms | 7.2217 ms |
| Merged MME activity | 6.6063 ms | 6.6656 ms |
| MLP down projections | 1.6668 ms | 1.6392 ms |
| Engine idle time | 336.9 us | 339.2 us |

Each pair regresses, for a mean 0.92% slowdown. Improving the down kernels in
isolation does not improve the whole graph: other MME phases grow by more than
the 27.6 us saved. This establishes the measured tradeoff; it does not identify
the hardware or graph-planning cause. All measured and warmup runs retain hash
`5ebc850e3844650e`. Measurements use one Gaudi 2, BF16 Llama 3.1 8B and sequence
length 128, including internal device gaps and excluding host inter-token work.

The source prototype was reverted and no deployment changed. The locally built
private binaries remain as `bench-weight-layout-v1/llm` (all-layout trial,
SHA-256 `8c36b0361650f8700e7dc435a68724fadba4b6ab02a25ce4d595b344142e92aa`)
and `bench-weight-layout-v2/llm` (down-only trial,
SHA-256 `c1e9999f7c3c8083727b9d00f79a6963419a58bc4311744edb48b5826ff2a3bf`).
Both use `plugin-mme-hlo-map.so` and the unchanged forty-kernel bundle.
Evidence is retained on the build host in
`/tmp/gaudi-perf/weight-layout-initial-results.json`,
`weight-layout-down-matched-results.json`, `weight-layout-implementation.patch`
and matching `weight-layout-{initial,down-initial,down-matched}.tar.gz` archives.
Remote log/trace/HLO paths start with `perf/weight-layout-`,
`perf/trace-weight-layout-` and `perf/hlo-weight-layout-`.

## Native compiler controls and inference-mode checks

Native `synConfigurationGet` probes confirmed the effective values of each
setting before a hardware run. The pipeline/ROI/concurrency sweep measured:

| Setting | Device forward (ms) |
| --- | ---: |
| Default control for this sweep | 7.1701 |
| `DEFAULT_PIPELINE_DEPTH=1` | 7.1517 |
| `DEFAULT_PIPELINE_DEPTH=8` | 7.1514 |
| `MME_MIN_ROI_SYNC_GAP=1` | 7.1538 |
| `ENABLE_MME_CD_CONCURRENCY=0` | 7.1615 |

A second sweep measured 7.1593 ms for its default control, 7.1541 ms with
`ENABLE_MME_BRAIN=1`, 7.1545 ms with `ENABLE_LAYERED_PIPELINE_BRAIN=1`,
7.1569 ms with both, and 7.1605 ms with both plus
`ENABLE_LAYERED_BRAIN_MULTI_MME_SEEDS=1` and
`ENABLE_LB_BUNDLE_ALL_COMPUTE_MME=1`. All values were queried successfully;
all warmup/measured counting hashes matched. These initial sweeps do not
establish an improvement over the existing baseline. No setting was adopted.
Each point uses one native hardware trace during four model runs (one warmup,
three measured); it is not a mean of multiple independent trace captures.

A separate native C API probe confirmed graph defaults `inference=0` and
`quantization=0`. Setting `GRAPH_ATTRIBUTE_INFERENCE=1` leaves quantization
zero, but is incompatible with the current lowering: a clamped dynamic-update
fixture returns old value 5 instead of update 10, and Llama prefill compilation
fails with Synapse status 26. Mode zero passes all 216 native checks. Mode one
passes the 24 generated K-cache checks, which is insufficient to establish
general correctness.

A guarded prototype selects inference zero for modules containing
`dynamic-update-slice`. It still fails a guarded StableHLO softmax test,
returning -0.627917 where zero is expected. This rejects inference mode for
the current backend; it does not identify whether the cause is in the SDK
or this lowering. Both private prototypes were built locally, tested on the
card, and reverted. The public plugin and LLM executable remain unchanged.

Evidence is retained in `/tmp/gaudi-perf/mme-tune-initial-results.json`,
`mme-brain-initial-results.json`, `graph-inference-results.json`,
`mme-config-defaults-v1.log` and the matching trace archives. The attribute
prototype is saved as `graph-inference-implementation.patch`. Measurements
use one Gaudi 2, BF16 Llama 3.1 8B and sequence length 128; device spans include
internal gaps and exclude host inter-token work.

## Combined rotary and cache fusion experiment

A private BF16 prototype combined Q/K rotary, both single-position cache
writes and decode attention into one TPC kernel. Its custom call
`gaudi.decode_rotary_kv_tpc` took ten inputs and returned attention, V cache
and K cache. It removed 32 standalone Q-rotary and 32 K-rotary/cache nodes,
replacing 96 related nodes with 32 combined calls. The private forty-eight
kernel bundle retained all forty existing kernel GUIDs and added eight variants.

The prototype was rejected because native compilation inserted four extra
full-cache copies. The first device comparison measured 7.1532 ms off and
7.1961 ms on. A second build bound the final cache outputs directly to their
declared aliased persistent sections; it still measured 7.1557 ms off and
7.1910 ms on, with seven DMA nodes versus three in the control. Overlapping
DMA activity was 68.344 us. Engine times cannot be added to obtain latency.

Two further attempts retained the copies: disabling
`ENABLE_INPUT_REUSE_AS_LOGICAL_NODE` measured 7.1897 ms, and explicitly
marking declared aliased inputs reusable through the native
`synTensorSetMemoryReuse` API measured 7.1896 ms. Synapse debug logs place
the copies in its input-reuse binding pass; the precise constraint preventing
reuse has not been isolated. These experiments do not establish a general
limitation on combining kernels or multiple reusable outputs.

All 56 automatically selected fusion fixtures passed for each attempt; the
second build also passed all 56 forced-paired fixtures. Fixtures checked an
independent attention reference, masks, clamped indices, exact cache outputs,
donated and non-donated aliases, and live old values. The second and third
builds passed the 216-case native regression suite. All model runs retained
counting hash `5ebc850e3844650e`. The initial implementation passed 66 local
unit cases. The prototype and reusable-input flag were removed from active
source after measurement. The smoke helper's bitwise checks of every
non-donated input, including BF16 wire values and NaNs, were retained.

The source experiment is preserved in
`/tmp/gaudi-perf/decode-rotary-kv-implementation.patch`; results and artifact
hashes are recorded in `decode-rotary-kv-results.json`. Trace archives are
`decode-rotary-kv-initial.tar.gz`,
`decode-rotary-kv-direct-initial.tar.gz`,
`decode-rotary-kv-resume-validation.tar.gz` and
`decode-rotary-kv-reusable-initial-v3.tar.gz`.
The direct-output plugin SHA-256 is
`696e6301d5be2e04d35f0443c768ef2b5c7933a262a9085bd40a0f6adb56daaa`;
the reusable-input plugin SHA-256 is
`6d0425cc7575d61fc5970203c5d256fd08ec5a279887538eff63b74cc44517df`.
All builds and TPC ELF compilation happened locally; hardware execution used
one Gaudi 2, module ID zero. The deployed version-10 path remains the faster
validated implementation at approximately 7.156 ms per device forward.

## Native bandwidth-counter profiling

The trace exporter now preserves counter samples separately in
`gaudi-counters.tsv` and inventories every native event type/category in
`gaudi-event-types.tsv`. A private diagnostic build collected 656 BMON
bandwidth samples from the MME SBTE0 ports while retaining counting hash
`5ebc850e3844650e`. Only two of four reported ports had nonzero samples;
this capture does not represent the complete weight stream or HBM bandwidth.
The ordinary control measured 7.1648 ms and the BMON capture 7.1594 ms; these
individual captures establish working diagnostics, not a performance gain.

Native HBM and MME-control SPMU configuration at 65,536 and 32,768 cycles
produced no SPMU counter records through `synProfilerGetTrace`. The second
configuration simultaneously returned 634 BMON samples, so the lack of SPMU
records is not a failure to load the custom configuration. No separately identified
SPMU category appeared in the event inventory. The cause
has not been isolated; no stall percentages or direct HBM saturation claim
can be derived from these runs.

Both profiler configuration generation and trace capture use native SDK
interfaces. Load a generated configuration with `HABANA_PROFILE=1` and
`HABANA_PROF_CONFIG=/absolute/path/config.json`. The diagnostic plugins remain
private; the deployed forty-kernel package is unchanged. Evidence is archived
as `/tmp/gaudi-perf/native-counters-mme-bw-v2.tar.gz` and
`native-counters-hbm-spmu-evidence-v3.tar.gz`; status and hashes are recorded
in `native-counters-results.json`.

## Projection packing with the current attention path

A follow-up isolated Q/K/V packing and gate/up packing while retaining the
version-10 decode attention/cache path. All variants were compiled locally
and copied to the same single Gaudi 2. Weights were concatenated once during
loading through native ZML `Loader.loadExecute`; decoding did not concatenate
weights. The private builds exposed explicit group and loading-order flags.

| Packed groups | Dense GEMMs | Packed groups loaded first | Layer-by-layer loading |
| --- | ---: | ---: | ---: |
| None | 225 | 7.1657 ms | 7.1632 ms |
| Q/K/V | 161 | 7.4010 ms | 7.3837 ms |
| Gate/up | 193 | 7.2514 ms | 7.2668 ms |
| Both | 129 | 7.3670 ms | 7.3823 ms |

These are individual first-to-last hardware spans, including internal gaps,
at BF16, sequence length 128. A fresh second-build control with ordinary
loading measured 7.1599 ms. Every warmup and measured token stream retained
hash `5ebc850e3844650e`. All cases retained three DMA nodes and the generated
cache/attention kernels. Q/K/V packing increased device gaps from about
337 us to 435-440 us despite reducing the number of GEMMs. Gate/up packing
increased matrix-engine activity. The regressions remain with layer-by-layer
loading, so loading order alone does not explain or remove them. Fewer
parameters improve the host token loop in some variants; that does not meet
the forward-only optimization goal.

The older packing binary was screened first but used SDK decode attention,
so its 7.5180/7.5479/7.5871 ms separate/QKV/gate-up spans were not used to judge
the current path. The current binaries have SHA-256
`d38a5befef7fc5f55f070a037443620e532a7de3a3bd800d6bb76b87668de82b`
and `875b88dd3cd8fc15ea8d3d74611c5fdf94e74249aaa08f384751ce0b94d265dc`.
Both the LLM and activation-fixture target built locally; no activation
fixture dataset was available, so the latter was not executed. Full model
counting runs were executed for all variants.

Packing and loading-order code were removed after these comparisons. The
source patches, measurements, archives and baseline restoration are recorded
in `/tmp/gaudi-perf/projection-packing-current-results.json`. Source snapshots
are `projection-packing-current-implementation.patch` and
`projection-packing-layer-load-implementation.patch`; traces are archived as
`projection-packing-current-initial-v1.tar.gz` and
`projection-layer-load-initial-v2.tar.gz`. The deployed package is unchanged.

# Parakeet TDT

Experimental native ZML inference for standard factor-8 FastConformer Parakeet
TDT checkpoints. The encoder, prediction LSTM, and joint network execute through
ZML/XLA. Python is used for checkpoint preparation, audio features, and token
decoding, not for neural-network inference. Model equations and weight names
follow the Apache-2.0 Transformers Parakeet implementation.

Start with the public `nvidia/parakeet-tdt-0.6b-v3` Transformers checkpoint:

```sh
pip install 'transformers>=5.19.0' torch safetensors numpy soundfile pytest
python examples/parakeet_tdt/transcribe.py export --output /tmp/parakeet-zml
./bazel.sh build //examples/parakeet_tdt --@zml//platforms:cuda=true --@zml//platforms:cpu=false
python examples/parakeet_tdt/transcribe.py transcribe \
  --model-dir /tmp/parakeet-zml \
  --binary bazel-bin/examples/parakeet_tdt/parakeet_tdt audio.wav
```

Use the model's sampling rate (16 kHz for v3), mono audio, and FP32 weights.
Keep the Bazel runfiles alongside the executable. Model weights retain their
own license; the v3 checkpoint is CC-BY-4.0.

For CPU validation, build with `--@zml//platforms:cpu=true` instead of the CUDA
flags. Then run the same numerical integration checks with either executable:

```sh
ZML_TDT_BINARY="$PWD/bazel-bin/examples/parakeet_tdt/parakeet_tdt" \
  pytest -q examples/parakeet_tdt/test_parakeet_tdt.py
```

These tests compare encoder outputs and complete greedy decoding against small
deterministic Transformers models at three different feature lengths.

## Current limitations

- The transcription CLI remains batch size one, FP32, offline greedy decoding.
  RNNT, CTC, cache-aware streaming, and language-model fusion are not supported.
- A new encoder executable is compiled for each feature length; this example
  does not yet bucket shapes, persist compilation artifacts, or batch requests.
- The decode loop runs on the host, with a device call per step. This is a
  correctness implementation, not an optimized serving/throughput benchmark.
- There is no automatic long-audio chunking; memory use grows quadratically
  with the encoder attention length. Start with short clips.
- No-progress decoding fails explicitly rather than silently truncating output.
- The native CLI writes `<prefix>.encoded.f32` and `<prefix>.tokens.i32` for
  inspection. It consumes little-endian contiguous FP32 features `[1,T,mel]`.

GPU support must be validated with the CUDA executable; CPU parity does not
establish NVIDIA GPU correctness or performance.

Validated on an RTX PRO 5000 Blackwell with the CUDA-only executable: 12
small-model numerical cases passed, and three LibriSpeech clips produced exactly
the same transcripts as Transformers with the full public TDT v3 checkpoint.
This is a small correctness check, not a WER qualification or throughput claim.

## Native batched benchmark

An additional `//examples/parakeet_tdt:benchmark` target keeps the complete
batched greedy decode loop on the device and reuses the compiled model across
warmup and measured iterations:

```text
benchmark WEIGHTS CONFIG FEATURES TOKENS BATCH AUDIO_SECONDS REPEATS WARMUPS
```

Features are contiguous little-endian FP32 `[B,T,mel]`. `AUDIO_SECONDS` is the
sum of real audio durations across the batch, not the padded feature duration.
All rows must have exactly the same valid feature length: this target does not
mask padding or provide a general dynamic-batching server. Its token output is
an int32 `[capacity,B]` matrix; remove blank IDs independently for each row.

Reported RTFx includes the encoder, complete greedy decoding and token download.
It excludes compilation, model loading, audio features, text decoding and network
requests. Do not present this as HTTP/gRPC end-to-end throughput. Repeated copies
of a clip are useful for throughput sweeps, not additional accuracy samples.

The benchmark supports prepared BF16 encoder weights, experimental block-scaled
FP8 weights, and explicitly selected native FP8/NVFP4 FFN kernels. Native FP8
requires SM89 or newer; the native NVFP4 path currently requires SM120. These
are example-specific prepared weight formats, not automatic support for arbitrary
quantized Hub checkpoints. FP8 static activation calibration must use separate
clips from accuracy validation. Quantization is not assumed to improve throughput
or preserve accuracy: compare against BF16 on the same workload.

An optional `subsampling_batch_size` in the native JSON config limits the batch
used by the convolutional stem while retaining the full batch for Conformer
blocks. For a batch larger than this value, it must divide the batch exactly.

Prepare a benchmark from the FP32 export above and one real WAV file:

```sh
python examples/parakeet_tdt/prepare_benchmark.py \
  --source /tmp/parakeet-zml --output /tmp/parakeet-bench \
  --audio audio.wav --batch 128 --precision nvfp4
./bazel.sh build //examples/parakeet_tdt:benchmark \
  --@zml//platforms:cuda=true --@zml//platforms:cpu=false
bazel-bin/examples/parakeet_tdt/benchmark \
  /tmp/parakeet-bench/model.safetensors /tmp/parakeet-bench/config.json \
  /tmp/parakeet-bench/features.f32 /tmp/parakeet-bench/tokens.i32 \
  128 TOTAL_AUDIO_SECONDS 20 10
```

Replace `TOTAL_AUDIO_SECONDS` with the value printed by the preparation script.
Use `--precision bf16` for the baseline or `--precision fp8` for native FP8.
The decoder stays FP32. FP8 uses dynamic activation ranges unless a separate
`--fp8-calibration` JSON is supplied with `fp8_input_scales`, ordered by encoder
layer, FFN 1/2, and linear 1/2. Use strictly positive scales calibrated on separate
audio; the benchmark does not qualify their accuracy automatically.

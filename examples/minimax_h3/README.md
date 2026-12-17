# MiniMax-H3

`//examples/minimax_h3` runs text-to-video generation from a MiniMax-H3 model repository.

Prompt in, `video.rgb` + `audio.wav` out. Default 1344×768, 5 s, 24 fps, 30 Euler steps.

## Run

From a local directory:

```bash
# CUDA
bazel run //examples/minimax_h3 --@zml//platforms:cuda=true -- --model=/var/models/MiniMaxAI/MiniMax-H3
# ROCm
bazel run //examples/minimax_h3 --@zml//platforms:rocm=true -- --model=/var/models/MiniMaxAI/MiniMax-H3
```

For a custom prompt:

```bash
bazel run //examples/minimax_h3 --@zml//platforms:cuda=true -- --model=/var/models/MiniMaxAI/MiniMax-H3 --prompt="A cinematic wide shot of waves at dusk."
```

Mux the raw outputs with ffmpeg:

```bash
ffmpeg -y -f rawvideo -pix_fmt rgb24 -s 1344x768 -r 24 -i out/video.rgb \
  -i out/audio.wav -pix_fmt yuv420p -c:v libx264 -c:a aac out/out.mp4
```

## Options

- `--model=<path>`: Required. Local MiniMax-H3 repository to load (`text_encoder/`, `transformer/`, `vae/`, `audio_vae/`).
- `--prompt=<string>`: Optional. Generation prompt. Defaults to a dusk waves shot.
- `--out=<dir>`: Optional. Output directory. Defaults to `out`.
- `--seed=<number>`: Optional. Noise seed. Defaults to `0`.
- `--steps=<number>`: Optional. Sigma points including terminal 0. Defaults to `30`. Must be at least `2`.
- `--width=<pixels>`: Optional. Canvas width, multiple of 32. Defaults to `1344`.
- `--height=<pixels>`: Optional. Canvas height, multiple of 32. Defaults to `768`. Area must be at most `768×1344`.
- `--duration=<seconds>`: Optional. Clip length 5–15. Defaults to `5`. Frame count is snapped to a VAE-legal `17n+5`.

## Run Pi-H3

Pi-H3 uses native attention on CUDA (CuTe) or Furiosa (TCL), a pruned MiniMax-H3 transformer, and a matching DWD adapter.
For 4-step generation:

```bash
bazel run //examples/minimax_h3 --@zml//platforms:cuda=true -- \
  --model=/var/models/MiniMax-H3 \
  --variant=pi4 \
  --transformer=/var/models/MiniMax-H3-Pruned/transformer \
  --adapter=/var/models/pi-H3/pi_h3_4step_dwd_adapter \
  --prompt="A cinematic wide shot of waves at dusk."
```

On Furiosa, the matching `xla-private` branch supplies the native runtime. Build
`//zml/furiosa:sandbox` there and place its `bin/`, `include/`, and `lib/` alongside
a copy of `platforms/furiosa/libzml_furiosa.BUILD.bazel` named `BUILD.bazel`
and an empty `WORKSPACE`. Set `FURIOSA_RUNTIME` to that directory. This command uses two RNGDs.

```bash
FURIOSA_VISIBLE_DEVICES=0,1 bazel run //examples/minimax_h3 \
  --override_repository=+furiosa_packages+libzml_furiosa="$FURIOSA_RUNTIME" \
  --@zml//platforms:furiosa=true --@zml//platforms:cpu=false --config=release -- \
  --model=/var/models/MiniMax-H3 --variant=pi4 \
  --transformer=/var/models/MiniMax-H3-Pruned/transformer \
  --adapter=/var/models/pi-H3/pi_h3_4step_dwd_adapter --out=out/pi4
```

The `//examples/minimax_h3:furiosa_test` suite uses synthetic weights to check
the early and late DiT blocks, both DWD window layouts, and row and projection
precision. Use the same build flags and pass the device list through
`--test_env=FURIOSA_VISIBLE_DEVICES=0,1`. The hardware tests can reuse a local
compiler cache with `--strategy=TestRunner=local` and
`--test_env=FURIOSA_COMPILER_CACHE=/absolute/path/to/cache`.

For 2-step generation, use `--variant=pi2` and
`--adapter=/var/models/pi-H3/pi_h3_2step_dwd_adapter`.

The variant fixes the step count; `--steps` is H3-only. Other options, output
files, and the ffmpeg command above are unchanged. Pi-H3 reuses the base model
components, including `vae/config.json`, but does not need video VAE weights.

"""Prepare experimental FFN weights and an exact-length batch for benchmark.zig."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoProcessor


def prepare_weights(source, output, precision):
    tensors = load_file(str(source / "model.safetensors"))
    for name, tensor in list(tensors.items()):
        if not name.startswith("encoder.") or not tensor.is_floating_point():
            continue
        tensors[name] = tensor.to(torch.bfloat16)
        if precision == "bf16" or not re.fullmatch(
            r"encoder.layers.\d+.feed_forward[12].linear[12].weight", name
        ):
            continue
        prefix = name.removesuffix("weight")
        if precision == "fp8":
            scale = (tensor.abs().amax(-1, keepdim=True) / 448).clamp_min(1e-8)
            tensors[name] = (tensor / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            tensors[prefix + "weight_scale"] = scale
            tensors[prefix + "weight_native_fp8"] = torch.ones(1, dtype=torch.int32)
        else:
            rows, width = tensor.shape
            global_scale = tensor.abs().max().clamp_min(1e-8) / (448 * 6)
            blocks = (tensor / global_scale).reshape(rows, width // 16, 16)
            scales = (
                (blocks.abs().amax(-1) / 6).clamp(2**-6, 448).to(torch.float8_e4m3fn)
            )
            values = (
                (blocks / scales.float().unsqueeze(-1))
                .clamp(-6, 6)
                .reshape(rows, width)
            )
            levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
            distances = (values.abs().unsqueeze(-1) - levels).abs()
            # Prefer the even E2M1 code on exactly equidistant values.
            indices = torch.arange(8)
            costs = (
                (distances != distances.amin(-1, keepdim=True)).long() * 100
                + (indices % 2).long() * 10
                + indices
            )
            codes = costs.argmin(-1).to(torch.uint8) | (
                (values < 0).to(torch.uint8) << 3
            )
            tensors[name] = codes[:, 0::2] | (codes[:, 1::2] << 4)
            tensors[prefix + "weight_scale"] = scales
            tensors[prefix + "weight_global_scale"] = global_scale.reshape(1)
            tensors[prefix + "weight_native_nvfp4"] = torch.ones(1, dtype=torch.int32)
    save_file(
        {name: value.contiguous() for name, value in tensors.items()},
        str(output / "model.safetensors"),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="FP32 transcribe.py export directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=["bf16", "fp8", "nvfp4"], default="bf16")
    parser.add_argument(
        "--audio",
        required=True,
        help="One real mono WAV; repeated independently per row",
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--subsampling-batch-size", type=int, default=16)
    parser.add_argument(
        "--fp8-calibration",
        type=Path,
        help="JSON with fp8_input_scales from separate calibration audio",
    )
    args = parser.parse_args()
    if args.batch <= 0 or args.subsampling_batch_size <= 0:
        parser.error("Batch sizes must be positive")
    if (
        args.batch > args.subsampling_batch_size
        and args.batch % args.subsampling_batch_size
    ):
        parser.error("Subsampling batch size must divide the full batch")
    if args.source.resolve() == args.output.resolve():
        parser.error(
            "Output must differ from source; preserve the FP32 reference weights"
        )
    processor = AutoProcessor.from_pretrained(args.source)
    audio, rate = sf.read(args.audio, dtype="float32")
    if (
        audio.ndim != 1
        or not len(audio)
        or rate != processor.feature_extractor.sampling_rate
    ):
        parser.error("Expected nonempty mono audio at the processor's sampling rate")
    features = processor(audio, sampling_rate=rate, return_tensors="np")
    length = int(features.attention_mask[0].sum())
    args.output.mkdir(parents=True, exist_ok=True)
    np.repeat(features.input_features[:, :length], args.batch, axis=0).astype(
        "<f4"
    ).tofile(args.output / "features.f32")
    config = json.loads((args.source / "zml_config.json").read_text())
    config["subsampling_batch_size"] = args.subsampling_batch_size
    config["nvfp4_options"] = {
        "block_m": 64,
        "block_n": 128,
        "block_k": 128,
        "warps": 4,
        "stages": 3,
        "fp8_cublas": args.precision == "fp8",
    }
    if args.fp8_calibration:
        scales = json.loads(args.fp8_calibration.read_text())["fp8_input_scales"]
        if args.precision != "fp8" or len(scales) != config["num_hidden_layers"] * 4:
            parser.error(
                "Calibration requires FP8 and four positive scales per encoder layer"
            )
        if not all(np.isfinite(scale) and scale > 0 for scale in scales):
            parser.error("FP8 input scales must be finite and positive")
        config["fp8_input_scales"] = scales
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    torch.set_num_threads(8)
    prepare_weights(args.source, args.output, args.precision)
    print(
        json.dumps(
            {
                "batch": args.batch,
                "audio_seconds": args.batch * len(audio) / rate,
                "frames": length,
                "precision": args.precision,
            }
        )
    )


if __name__ == "__main__":
    main()

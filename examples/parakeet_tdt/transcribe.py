"""Prepare public Transformers TDT weights/features and invoke native ZML."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np


def export(model_id, directory):
    import torch
    from safetensors.torch import save_file
    from transformers import AutoModelForTDT, AutoProcessor

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model = AutoModelForTDT.from_pretrained(
        model_id, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    config = model.config
    encoder = config.encoder_config
    if (
        config.model_type != "parakeet_tdt"
        or encoder.subsampling_factor != 8
        or encoder.subsampling_conv_kernel_size != 3
        or encoder.subsampling_conv_stride != 2
        or encoder.hidden_act != "silu"
        or config.hidden_act != "relu"
        or not 1 <= config.num_decoder_layers <= 8
    ):
        raise ValueError("Expected standard Parakeet TDT with factor-8 FastConformer")
    native_config = {
        name: getattr(config, name)
        for name in (
            "decoder_hidden_size",
            "num_decoder_layers",
            "blank_token_id",
            "vocab_size",
            "durations",
            "max_symbols_per_step",
        )
    }
    native_config.update(
        {
            name: getattr(encoder, name)
            for name in (
                "hidden_size",
                "num_attention_heads",
                "num_hidden_layers",
                "scale_input",
                "num_mel_bins",
            )
        }
    )
    (directory / "zml_config.json").write_text(
        json.dumps(native_config, indent=2) + "\n"
    )
    save_file(
        {name: tensor.contiguous() for name, tensor in model.state_dict().items()},
        directory / "model.safetensors",
    )
    AutoProcessor.from_pretrained(model_id).save_pretrained(directory)


def transcribe(model_dir, binary, path):
    import soundfile as sf
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_dir)
    audio, sample_rate = sf.read(path, dtype="float32")
    if (
        sample_rate != processor.feature_extractor.sampling_rate
        or audio.ndim != 1
        or not len(audio)
    ):
        raise ValueError("Expected nonempty mono audio at the model's sampling rate")
    features = processor(audio, sampling_rate=sample_rate, return_tensors="np")
    length = int(features.attention_mask[0].sum())
    with tempfile.TemporaryDirectory(prefix="zml-tdt-") as temporary:
        feature_path = Path(temporary) / "features.f32"
        feature_path.write_bytes(
            features.input_features[:, :length].astype("<f4").tobytes()
        )
        output = Path(temporary) / "output"
        subprocess.run(
            [
                str(Path(binary).resolve()),
                str(Path(model_dir) / "model.safetensors"),
                str(Path(model_dir) / "zml_config.json"),
                str(feature_path),
                str(output),
            ],
            check=True,
        )
        tokens = np.fromfile(str(output) + ".tokens.i32", dtype="<i4")
    return processor.tokenizer.decode(tokens.tolist(), skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("export")
    prepare.add_argument("--model", default="nvidia/parakeet-tdt-0.6b-v3")
    prepare.add_argument("--output", required=True)
    run = subparsers.add_parser("transcribe")
    run.add_argument("--model-dir", required=True)
    run.add_argument("--binary", required=True)
    run.add_argument("audio", nargs="+")
    args = parser.parse_args()
    if args.command == "export":
        export(args.model, args.output)
    else:
        for path in args.audio:
            print(
                json.dumps(
                    {
                        "file": path,
                        "text": transcribe(args.model_dir, args.binary, path),
                    },
                    ensure_ascii=False,
                )
            )


if __name__ == "__main__":
    main()

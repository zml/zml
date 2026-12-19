"""Numerical integration checks; set ZML_TDT_BINARY to the built executable."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import ParakeetEncoderConfig, ParakeetForTDT, ParakeetTDTConfig


@pytest.mark.parametrize("precision", ["bf16", "fp8", "nvfp4"])
def test_prepare_benchmark_weights(tmp_path, precision):
    from prepare_benchmark import prepare_weights

    torch.manual_seed(7)
    source, output = tmp_path / "source", tmp_path / "output"
    source.mkdir()
    output.mkdir()
    name = "encoder.layers.0.feed_forward1.linear1.weight"
    weight = torch.randn(128, 128)
    decoder = torch.randn(8, 8)
    save_file({name: weight, "decoder.weight": decoder}, source / "model.safetensors")
    prepare_weights(source, output, precision)
    actual = load_file(output / "model.safetensors")
    torch.testing.assert_close(actual["decoder.weight"], decoder, rtol=0, atol=0)
    prefix = name.removesuffix("weight")
    if precision == "bf16":
        restored = actual[name].float()
        tolerance = 0.01
    elif precision == "fp8":
        assert actual[prefix + "weight_native_fp8"].item() == 1
        restored = actual[name].float() * actual[prefix + "weight_scale"]
        tolerance = 0.15
    else:
        assert actual[prefix + "weight_native_nvfp4"].item() == 1
        packed = actual[name]
        codes = torch.stack([packed & 15, packed >> 4], dim=-1).reshape(weight.shape)
        levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        restored = levels[(codes & 7).long()] * torch.where(codes < 8, 1, -1)
        restored = restored.reshape(128, 8, 16) * actual[
            prefix + "weight_scale"
        ].float().unsqueeze(-1)
        restored = (
            restored.reshape(weight.shape) * actual[prefix + "weight_global_scale"]
        )
        tolerance = 0.7
    torch.testing.assert_close(restored, weight, rtol=0, atol=tolerance)


@pytest.mark.parametrize("frames", [31, 40, 57])
@pytest.mark.parametrize("encode_only", [True, False])
@pytest.mark.parametrize("bias", [True, False])
def test_encoder_and_decoding_match_transformers(tmp_path, frames, encode_only, bias):
    binary = os.environ.get("ZML_TDT_BINARY")
    if not binary:
        pytest.skip("Set ZML_TDT_BINARY to the native CPU or CUDA executable")
    torch.manual_seed(31)
    encoder = ParakeetEncoderConfig(
        hidden_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=32,
        subsampling_conv_channels=4,
        num_mel_bins=16,
        conv_kernel_size=5,
        dropout=0,
        attention_dropout=0,
        activation_dropout=0,
        convolution_bias=bias,
        attention_bias=bias,
    )
    config = ParakeetTDTConfig(
        encoder_config=encoder,
        vocab_size=9,
        blank_token_id=8,
        decoder_hidden_size=12,
        num_decoder_layers=2,
        decoder_start_token_id=8,
    )
    config._attn_implementation = "eager"
    model = ParakeetForTDT(config).eval()
    model.generation_config.suppress_tokens = list(
        range(config.vocab_size, config.vocab_size + len(config.durations))
    )
    # Deterministic positive duration guarantees the randomly initialized
    # model terminates without relying on the no-progress guard.
    with torch.no_grad():
        model.joint.head.bias[config.vocab_size + 1] = 2
    features = torch.randn(1, frames, 16)
    weights = tmp_path / "model.safetensors"
    save_file(model.state_dict(), weights)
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
    (tmp_path / "config.json").write_text(json.dumps(native_config))
    (tmp_path / "features.f32").write_bytes(features.numpy().astype("<f4").tobytes())
    prefix = tmp_path / "result"
    command = [
        str(Path(binary).resolve()),
        str(weights),
        str(tmp_path / "config.json"),
        str(tmp_path / "features.f32"),
        str(prefix),
    ]
    if encode_only:
        command.append("encode-only")
    subprocess.run(command, check=True, timeout=300)
    with torch.inference_mode():
        expected = model.encoder_projector(model.encoder(features).last_hidden_state)[
            0
        ].numpy()
    actual = np.fromfile(str(prefix) + ".encoded.f32", dtype="<f4").reshape(
        expected.shape
    )
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
    if encode_only:
        return
    with torch.inference_mode():
        generated = model.generate(input_features=features, max_new_tokens=100)
    tokens = np.fromfile(str(prefix) + ".tokens.i32", dtype="<i4").tolist()
    sequences = generated.sequences if hasattr(generated, "sequences") else generated
    expected_tokens = [
        token for token in sequences[0].tolist() if token != config.blank_token_id
    ]
    assert tokens == expected_tokens

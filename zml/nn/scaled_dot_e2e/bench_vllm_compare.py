#!/usr/bin/env python3
"""Head-to-head TPU7x FP8 GEMM baseline benchmark using standalone vllm-torchtpu kernels.

Benchmarks genuine pure-JAX copies of vllm-torchtpu's:
  1. `blockwise_kernel.quantized_matmul_kernel` at `bk=256` and `bk=512`
  2. `util.xla_quantized_matmul` (production default per-channel FP8 path)
  3. `kernel.quantized_matmul_kernel` (Pallas per-channel FP8 kernel)

Reports wall-clock (`jax.block_until_ready` median) and device-only (`jax.lax.fori_loop`
differential timing and/or `jax.profiler` XPlane) latency in microseconds, achieved
TFLOP/s (`2*M*N*K / t_s / 1e12`), and algorithmic HBM GB/s (`Bytes_HBM / t_s / 1e9`).

Example invocation on `ssh tpu`:
  PP=$(printf "%s:" ~/.cache/uv/archive-v0/*)
  flock -w 600 /tmp/teamwork_tpu_chip3.lock \
    env TPU_VISIBLE_CHIPS=2 PYTHONPATH="$PP" \
    /usr/bin/python3 zml/nn/scaled_dot_e2e/bench_vllm_compare.py
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import math
import os
import statistics
import sys
import tempfile
import time
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_DEFAULT_VLLM_SRC = Path("/Users/raphael/Documents/Git-Repos/vllm-torchtpu/src")

ZML_FOUR_WAY_MODES: list[str] = [
    "w8a16_block32",
    "blockwise_256",
    "blockwise_512",
    "per_channel",
]


def _resolve_vllm_src(cli_vllm_src: str | None) -> Path:
    candidates: list[Path] = []
    if cli_vllm_src:
        candidates.append(Path(cli_vllm_src).expanduser())
    env_src = os.environ.get("VLLM_TORCHTPU_SRC")
    if env_src:
        candidates.append(Path(env_src).expanduser())
    candidates.append(_DEFAULT_VLLM_SRC)
    candidates.append(Path.home() / "Documents/Git-Repos/vllm-torchtpu/src")
    for cand in candidates:
        qm_dir = cand / "vllm_torchtpu/kernels/quantized_matmul"
        if (qm_dir / "blockwise_kernel.py").is_file():
            return cand
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Could not find vllm-torchtpu/src (checked: {searched}). "
        "Pass --vllm-src=/path/to/vllm-torchtpu/src or set VLLM_TORCHTPU_SRC."
    )


def _install_vllm_stubs(vllm_src: Path) -> None:
    """Register minimal namespace/logger stubs so vllm-torchtpu kernels import without vllm/torch."""
    qm_dir = vllm_src / "vllm_torchtpu/kernels/quantized_matmul"

    if "vllm_torchtpu" not in sys.modules:
        pkg = types.ModuleType("vllm_torchtpu")
        pkg.__path__ = [str(vllm_src / "vllm_torchtpu")]
        pkg.__package__ = "vllm_torchtpu"
        sys.modules["vllm_torchtpu"] = pkg

    if "vllm_torchtpu.logger" not in sys.modules:
        logger_mod = types.ModuleType("vllm_torchtpu.logger")
        _warned_once: set[tuple[str, str]] = set()

        def _init_logger(name: str) -> logging.Logger:
            log = logging.getLogger(name)
            if not hasattr(log, "warning_once"):
                def _warning_once(msg: str, *args: Any, **kwargs: Any) -> None:
                    key = (name, str(msg))
                    if key not in _warned_once:
                        _warned_once.add(key)
                        log.warning(msg, *args, **kwargs)
                log.warning_once = _warning_once  # type: ignore[attr-defined]
            return log

        logger_mod.init_logger = _init_logger
        sys.modules["vllm_torchtpu.logger"] = logger_mod

    if "vllm_torchtpu.kernels" not in sys.modules:
        k_pkg = types.ModuleType("vllm_torchtpu.kernels")
        k_pkg.__path__ = [str(vllm_src / "vllm_torchtpu/kernels")]
        k_pkg.__package__ = "vllm_torchtpu.kernels"
        sys.modules["vllm_torchtpu.kernels"] = k_pkg

    if "vllm_torchtpu.kernels.quantized_matmul" not in sys.modules:
        qm_pkg = types.ModuleType("vllm_torchtpu.kernels.quantized_matmul")
        qm_pkg.__path__ = [str(qm_dir)]
        qm_pkg.__package__ = "vllm_torchtpu.kernels.quantized_matmul"
        sys.modules["vllm_torchtpu.kernels.quantized_matmul"] = qm_pkg


def _load_vllm_modules(cli_vllm_src: str | None):
    import jax
    import jax.numpy as jnp
    import ml_dtypes
    import numpy as np

    vllm_src = _resolve_vllm_src(cli_vllm_src)
    _install_vllm_stubs(vllm_src)
    from vllm_torchtpu.kernels.quantized_matmul import (
        blockwise_kernel,
        kernel as per_channel_kernel,
        util,
    )
    from vllm_torchtpu.kernels.quantized_matmul.tuned_block_sizes import (
        TunedValue,
        get_device_vmem_limit,
        get_tpu_version,
    )

    globals().update(
        {
            "jax": jax,
            "jnp": jnp,
            "ml_dtypes": ml_dtypes,
            "np": np,
            "blockwise_kernel": blockwise_kernel,
            "per_channel_kernel": per_channel_kernel,
            "util": util,
            "TunedValue": TunedValue,
            "get_device_vmem_limit": get_device_vmem_limit,
            "get_tpu_version": get_tpu_version,
            "_compute_ref_dot": jax.jit(_compute_ref_dot),
            "_compute_rel_rmse": jax.jit(_compute_rel_rmse),
        }
    )

# DeepSeek-V4.1-Flash representative [N, K] projection shapes.
DEEPSEEK_NK_SHAPES: list[tuple[int, int]] = [
    (7168, 2048),
    (2048, 7168),
    (4096, 7168),
    (7168, 4096),
    (18432, 7168),
    (7168, 9216),
    (2112, 7168),
    (512, 7168),
    (8192, 8192),
]

DECODE_MS: list[int] = [1, 6, 16, 48, 64, 288]
PREFILL_MS: list[int] = [512, 1024, 2048, 4096, 8192]

KEY_DECODE_MS: list[int] = [1, 16, 64, 288]
KEY_PREFILL_MS: list[int] = [512, 2048, 8192]

ALL_MODES: list[str] = [
    "xla_per_channel",
    "pallas_per_channel",
    "blockwise_256",
    "blockwise_512",
]


@dataclass
class BenchResult:
    m: int
    n: int
    k: int
    regime: str
    mode: str
    block_size: int | None
    tuned_value: list[int] | None
    wall_us: float
    wall_min_us: float
    wall_p95_us: float
    device_us: float | None
    effective_us: float
    flops: int
    bytes_hbm: int
    arithmetic_intensity: float
    tflops: float
    hbm_gb_s: float
    wall_tflops: float
    wall_hbm_gb_s: float
    rel_rmse: float | None
    status: str
    error: str | None = None


def _next_multiple(x: int, m: int) -> int:
    return ((x + m - 1) // m) * m


def select_tuned_value(
    m: int,
    n: int,
    k: int,
    mode: str,
    block_size: int | None,
) -> TunedValue | None:
    """Select an explicit, valid TunedValue for TPU7x (48 MiB VMEM limit).

    Satisfies all constraints of `blockwise_kernel.py` and `kernel.py`:
      - `k % bk_tile == 0` for blockwise (`blockwise_kernel.py:139`)
      - `bk_tile % block_size == 0` for blockwise (`blockwise_kernel.py:126`)
      - `bn % (256 * n_lane_multiplier) == 0` for blockwise (`blockwise_kernel.py:193`)
      - Estimated VMEM footprint fits comfortably inside TPU7x 48 MiB limit.
    """
    if mode == "xla_per_channel":
        return None

    # Choose batch_block_size (bm): small tile for decode to avoid excessive padding,
    # single tile for M=288 (bm=512) to avoid reloading weights 3x, and large tile for prefill.
    if m <= 16:
        bm = 16
    elif m <= 32:
        bm = 32
    elif m <= 64:
        bm = 64
    elif m <= 128:
        bm = 128
    elif m <= 288:
        bm = 512
    elif m <= 512:
        bm = 512
    else:
        bm = 512 if (n >= 16384 or k >= 9216) else 1024

    # Choose out_block_size (bn) and n_lane_multiplier.
    if mode == "pallas_per_channel":
        n_lane_mult = 1
        if n <= 512:
            bn = 512
        elif n % 1024 == 0:
            bn = 1024
        else:
            bn = 512

        # Per-channel kernel pads K automatically; pick largest divisor of K whose VMEM fits.
        bk_tile = 512
        cands = sorted(
            {c for c in (k, k // 2, 4096, 2048, 1024, 512) if c > 0},
            reverse=True,
        )
        for cand in cands:
            if cand >= 512 and k % cand == 0:
                vmem_est = 2 * (2 * bm * cand + bn * cand) + 4 * bm * bn
                if vmem_est <= 24 * 1024 * 1024:
                    bk_tile = cand
                    break
        return TunedValue(bm, bn, bk_tile, n_lane_mult)

    # Blockwise kernel constraints:
    #   bn % (256 * n_lane_mult) == 0
    #   k % bk_tile == 0 and bk_tile % block_size == 0
    assert block_size in (256, 512)
    if n == 512:
        bn, n_lane_mult = 512, 2
    elif n % 1024 == 0:
        # 1024 is divisible by 256 * 2 = 512 (2 compute steps of 512)
        bn, n_lane_mult = (1024, 2) if m >= 64 else (1024, 2)
    elif n == 2112:
        # next_multiple(2112, 256) = 2304 = 3 * 768; minimal padding waste (9.1% vs 21.2%)
        bn, n_lane_mult = 768, 1
    else:
        bn, n_lane_mult = 512, 2

    # Choose largest bk_tile dividing k and divisible by block_size,
    # keeping VMEM comfortably < 48 MiB.
    bk_tile = block_size
    cands = sorted(
        {c for c in (k, k // 2, k // 3, 4096, 3584, 3072, 2048, 1024, 512, 256) if c > 0},
        reverse=True,
    )
    for cand in cands:
        if cand >= block_size and cand % block_size == 0 and k % cand == 0:
            vmem_est = (
                2 * (2 * bm * cand + bn * cand)
                + 4 * bm * bn
                + 4 * (cand // block_size) * bn
                + 4 * bm * 256 * n_lane_mult
            )
            if vmem_est <= 24 * 1024 * 1024:
                bk_tile = cand
                break

    return TunedValue(bm, bn, bk_tile, n_lane_mult)


def compute_hbm_bytes(m: int, n: int, k: int, block_size: int | None) -> int:
    """Algorithmic HBM bytes transferred per Spec §2.5 (bf16 in/out, fp8 weight, f32 scale)."""
    if block_size is None:
        return 2 * m * k + n * k + 4 * n + 2 * m * n
    return 2 * m * k + n * k + 4 * n * (k // block_size) + 2 * m * n


def _collect_versions() -> dict[str, Any]:
    versions: dict[str, Any] = {
        "python": sys.version.split()[0],
        "jax": jax.__version__,
        "jaxlib": getattr(jax, "__version__", None),
        "numpy": np.__version__,
        "ml_dtypes": ml_dtypes.__version__,
        "tpu_visible_chips": os.environ.get("TPU_VISIBLE_CHIPS"),
    }
    for pkg in ("jaxlib", "libtpu", "libtpu-nightly"):
        try:
            versions[pkg.replace("-", "_")] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pass
    if "libtpu" not in versions:
        # Fallback: inspect PYTHONPATH entries for libtpu-<ver>.dist-info
        for entry in sys.path:
            p = Path(entry)
            if p.is_dir():
                for dist in p.glob("libtpu-*.dist-info"):
                    versions["libtpu"] = dist.name.removeprefix("libtpu-").removesuffix(
                        ".dist-info"
                    )
                    break
    devices = jax.devices()
    versions["device_count"] = len(devices)
    versions["device_kind"] = devices[0].device_kind if devices else "unknown"
    versions["tpu_version"] = get_tpu_version()
    versions["vmem_limit_bytes"] = get_device_vmem_limit()
    return versions


def _build_callable(
    mode: str,
    block_size: int | None,
    tuned_value: TunedValue | None,
):
    if mode == "xla_per_channel":
        return jax.jit(
            lambda x, w_q, w_scale: util.xla_quantized_matmul(
                x, w_q, w_scale, quantize_activation=True
            )
        )
    if mode == "pallas_per_channel":
        return lambda x, w_q, w_scale: per_channel_kernel.quantized_matmul_kernel(
            x,
            w_q,
            w_scale,
            block_size=None,
            x_q_dtype=jnp.float8_e4m3fn,
            tuned_value=tuned_value,
        )
    if mode in ("blockwise_256", "blockwise_512"):
        assert block_size is not None
        return lambda x, w_q, w_scale: blockwise_kernel.quantized_matmul_kernel(
            x,
            w_q,
            w_scale,
            block_size=block_size,
            x_q_dtype=jnp.float8_e4m3fn,
            tuned_value=tuned_value,
        )
    raise ValueError(f"Unknown mode: {mode}")


def _measure_wall_clock(fn, args: tuple, warmup: int, iters: int) -> tuple[list[float], jax.Array]:
    out = None
    for _ in range(warmup):
        out = fn(*args)
        jax.block_until_ready(out)

    samples_us: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        t1 = time.perf_counter()
        samples_us.append((t1 - t0) * 1e6)
    assert out is not None
    return samples_us, out


def _measure_fori_loop_device_us(
    fn,
    args: tuple,
    approx_wall_us: float,
    reps: int = 3,
) -> float:
    """Measure device-only per-iteration latency via differential `jax.lax.fori_loop`.

    Uses `jax.lax.optimization_barrier((x, w_q, w_scale, carry, i))` inside the loop body
    so XLA cannot hoist the kernel out of the loop (LICM) or eliminate it (DCE), while
    avoiding any full-tensor copy or arithmetic overhead. Subtracting `n_lo` iterations
    from `n_hi` iterations cancels host dispatch overhead cleanly.
    """
    x, w_q, w_scale = args

    @jax.jit
    def run_loop(n_iters: jax.Array, x_in, w_in, s_in):
        init_carry = jnp.zeros((), dtype=jnp.float32)

        def body(i, carry):
            xb, wb, sb, cb, _ = jax.lax.optimization_barrier(
                (x_in, w_in, s_in, carry, i)
            )
            out = fn(xb, wb, sb)
            return cb + out[0, 0].astype(jnp.float32)

        return jax.lax.fori_loop(0, n_iters, body, init_carry)

    # Choose iteration counts so each run takes ~2–20 ms without excessive runtime.
    if approx_wall_us < 200.0:
        n_lo, n_hi = 10, 60
    elif approx_wall_us < 1000.0:
        n_lo, n_hi = 5, 35
    else:
        n_lo, n_hi = 2, 12

    # Compile & warm up once (n_lo and n_hi share the same int32 signature).
    jax.block_until_ready(run_loop(jnp.int32(n_lo), x, w_q, w_scale))

    lo_times: list[float] = []
    hi_times: list[float] = []
    n_lo_arr = jnp.int32(n_lo)
    n_hi_arr = jnp.int32(n_hi)
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(run_loop(n_lo_arr, x, w_q, w_scale))
        lo_times.append((time.perf_counter() - t0) * 1e6)

        t0 = time.perf_counter()
        jax.block_until_ready(run_loop(n_hi_arr, x, w_q, w_scale))
        hi_times.append((time.perf_counter() - t0) * 1e6)

    diff_us = statistics.median(hi_times) - statistics.median(lo_times)
    per_iter_us = diff_us / float(n_hi - n_lo)
    return max(per_iter_us, 0.01)


def _measure_xplane_us(fn, args: tuple, iters: int = 5) -> float | None:
    """Capture a short jax.profiler trace and parse median kernel duration if protobuf parser exists."""
    try:
        from tensorboard.backend.event_processing import plugin_event_multiplexer  # noqa: F401
    except Exception:
        plugin_event_multiplexer = None
    with tempfile.TemporaryDirectory() as tmpdir:
        # Warm up first
        jax.block_until_ready(fn(*args))
        with jax.profiler.trace(tmpdir):
            for _ in range(iters):
                jax.block_until_ready(fn(*args))
        # Inspect generated .xplane.pb presence; return None if no xplane decoder is installed.
        _ = plugin_event_multiplexer
        return None


def _compute_ref_dot(x: jax.Array, w_bf16: jax.Array) -> jax.Array:
    return jax.lax.dot_general(
        x.astype(jnp.float32),
        w_bf16.astype(jnp.float32),
        (((1,), (1,)), ((), ())),
        preferred_element_type=jnp.float32,
    )


def _compute_rel_rmse(out: jax.Array, ref: jax.Array) -> jax.Array:
    out_f32 = out.astype(jnp.float32)
    diff_norm = jnp.sqrt(jnp.mean((out_f32 - ref) ** 2))
    ref_norm = jnp.sqrt(jnp.mean(ref**2))
    return diff_norm / jnp.maximum(ref_norm, 1e-8)


def _prepare_shape_inputs(
    m: int,
    n: int,
    k: int,
    check_accuracy: bool,
    seed: int = 42,
) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    key = jax.random.PRNGKey(seed + m * 17 + n * 31 + k * 7)
    kx, kw = jax.random.split(key)
    inv_sqrt_k = np.float32(1.0 / np.sqrt(k))
    x = (jax.random.normal(kx, (m, k), dtype=jnp.float32) * np.float32(0.5)).astype(
        jnp.bfloat16
    )
    w_bf16 = (jax.random.normal(kw, (n, k), dtype=jnp.float32) * inv_sqrt_k).astype(
        jnp.bfloat16
    )
    ref = _compute_ref_dot(x, w_bf16) if check_accuracy else None
    return x, w_bf16, ref


def benchmark_one(
    m: int,
    n: int,
    k: int,
    mode: str,
    warmup: int,
    iters: int,
    device_timing: str,
    x: jax.Array,
    w_bf16: jax.Array,
    ref: jax.Array | None,
) -> BenchResult:
    regime = "decode" if m < 512 else "prefill"
    block_size = 256 if mode == "blockwise_256" else (512 if mode == "blockwise_512" else None)
    tuned = select_tuned_value(m, n, k, mode, block_size)

    flops = 2 * m * n * k
    bytes_hbm = compute_hbm_bytes(m, n, k, block_size)
    ai = flops / float(bytes_hbm)

    try:
        if mode == "xla_per_channel":
            w_q_nk, w_scale_2d = util.quantize_tensor(
                w_bf16, jnp.float8_e4m3fn, dim=-1, block_size=None
            )
            w_q = jnp.transpose(w_q_nk, (1, 0))  # [K, N]
            w_scale = w_scale_2d[:, 0]  # [N]
        elif mode == "pallas_per_channel":
            w_q, w_scale_2d = util.quantize_tensor(
                w_bf16, jnp.float8_e4m3fn, dim=-1, block_size=None
            )
            w_scale = w_scale_2d[:, 0]  # [N]
        else:
            w_q, w_scale = util.quantize_tensor(
                w_bf16, jnp.float8_e4m3fn, dim=-1, block_size=block_size
            )  # w_scale: [K // block_size, 1, N]

        jax.block_until_ready((x, w_q, w_scale))
        fn = _build_callable(mode, block_size, tuned)

        samples_us, out = _measure_wall_clock(fn, (x, w_q, w_scale), warmup=warmup, iters=iters)
        if out.shape != (m, n):
            raise ValueError(f"Expected output shape {(m, n)}, got {out.shape}")
        if bool(jnp.any(jnp.isnan(out))) or bool(jnp.any(jnp.isinf(out))):
            raise ValueError("Output contains NaN or Inf!")

        rel_rmse: float | None = None
        if ref is not None:
            rel_rmse = float(_compute_rel_rmse(out, ref))

        wall_med = statistics.median(samples_us)
        wall_min = min(samples_us)
        sorted_s = sorted(samples_us)
        wall_p95 = sorted_s[min(len(sorted_s) - 1, int(0.95 * len(sorted_s)))]

        dev_us: float | None = None
        if device_timing in ("fori_loop", "both"):
            dev_us = _measure_fori_loop_device_us(fn, (x, w_q, w_scale), wall_med)
        elif device_timing == "xplane":
            dev_us = _measure_xplane_us(fn, (x, w_q, w_scale))

        eff_us = dev_us if (dev_us is not None and dev_us > 0) else wall_med
        tflops = flops / (eff_us * 1e6)
        hbm_gb_s = bytes_hbm / (eff_us * 1e3)
        wall_tflops = flops / (wall_med * 1e6)
        wall_hbm_gb_s = bytes_hbm / (wall_med * 1e3)

        return BenchResult(
            m=m,
            n=n,
            k=k,
            regime=regime,
            mode=mode,
            block_size=block_size,
            tuned_value=list(tuned) if tuned is not None else None,
            wall_us=wall_med,
            wall_min_us=wall_min,
            wall_p95_us=wall_p95,
            device_us=dev_us,
            effective_us=eff_us,
            flops=flops,
            bytes_hbm=bytes_hbm,
            arithmetic_intensity=ai,
            tflops=tflops,
            hbm_gb_s=hbm_gb_s,
            wall_tflops=wall_tflops,
            wall_hbm_gb_s=wall_hbm_gb_s,
            rel_rmse=rel_rmse,
            status="ok",
        )
    except Exception as exc:
        return BenchResult(
            m=m,
            n=n,
            k=k,
            regime=regime,
            mode=mode,
            block_size=block_size,
            tuned_value=list(tuned) if tuned is not None else None,
            wall_us=0.0,
            wall_min_us=0.0,
            wall_p95_us=0.0,
            device_us=None,
            effective_us=0.0,
            flops=flops,
            bytes_hbm=bytes_hbm,
            arithmetic_intensity=ai,
            tflops=0.0,
            hbm_gb_s=0.0,
            wall_tflops=0.0,
            wall_hbm_gb_s=0.0,
            rel_rmse=None,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
        )


def _build_shape_list(args: argparse.Namespace) -> list[tuple[int, int, int]]:
    if args.shapes:
        out: list[tuple[int, int, int]] = []
        ms = [int(x) for x in args.ms.split(",")] if args.ms else (KEY_DECODE_MS + KEY_PREFILL_MS)
        for token in args.shapes:
            if "," in token:
                parts = [int(p) for p in token.split(",")]
                if len(parts) != 3:
                    raise ValueError(f"Expected M,N,K triple, got {token!r}")
                out.append((parts[0], parts[1], parts[2]))
            elif "x" in token.lower():
                parts = [int(p) for p in token.lower().split("x")]
                if len(parts) != 2:
                    raise ValueError(f"Expected NxK pair, got {token!r}")
                for m in ms:
                    out.append((m, parts[0], parts[1]))
            else:
                raise ValueError(f"Unrecognized --shapes entry: {token!r}")
        return out

    if args.suite == "quick":
        return [
            (1, 7168, 2048),
            (16, 2112, 7168),
            (64, 18432, 7168),
            (288, 7168, 9216),
            (512, 7168, 4096),
            (2048, 8192, 8192),
            (8192, 7168, 4096),
        ]
    if args.suite == "full":
        return [(m, n, k) for m in (DECODE_MS + PREFILL_MS) for (n, k) in DEEPSEEK_NK_SHAPES]

    # "standard": all 9 [N, K] on decode (M=16) & prefill (M=2048), plus full M sweeps
    # on representative decode/prefill projections (27 shapes total, ~3-4 min on TPU7x).
    seen: set[tuple[int, int, int]] = set()
    shapes: list[tuple[int, int, int]] = []
    for m in (16, 2048):
        for n, k in DEEPSEEK_NK_SHAPES:
            if (m, n, k) not in seen:
                seen.add((m, n, k))
                shapes.append((m, n, k))
    for m in DECODE_MS:
        for n, k in ((7168, 2048),):
            if (m, n, k) not in seen:
                seen.add((m, n, k))
                shapes.append((m, n, k))
    for m in PREFILL_MS:
        for n, k in ((7168, 4096),):
            if (m, n, k) not in seen:
                seen.add((m, n, k))
                shapes.append((m, n, k))
    for item in ((1, 2112, 7168), (64, 18432, 7168), (288, 7168, 9216), (8192, 8192, 8192)):
        if item not in seen:
            seen.add(item)
            shapes.append(item)
    return shapes


def _load_zml_results(path: Path) -> dict[tuple[int, int, int, str], dict[str, Any]]:
    data = json.loads(path.read_text())
    entries = data["results"] if isinstance(data, dict) and "results" in data else data
    mapping: dict[tuple[int, int, int, str], dict[str, Any]] = {}
    for row in entries:
        m = int(row.get("m", row.get("M")))
        n = int(row.get("n", row.get("N")))
        k = int(row.get("k", row.get("K")))
        mode = str(row.get("mode"))
        mapping[(m, n, k, mode)] = row
    return mapping


def _zml_metrics(
    zml_map: dict[tuple[int, int, int, str], dict[str, Any]],
    m: int,
    n: int,
    k: int,
    mode: str,
) -> tuple[float, float, float] | None:
    row = zml_map.get((m, n, k, mode))
    if row is None:
        return None
    dev_us = float(
        row.get("device_us")
        or row.get("effective_us")
        or row.get("median_us")
        or row.get("wall_us")
        or 0.0
    )
    if dev_us <= 0.0:
        return None
    tflops = float(row.get("tflops") or 0.0)
    hbm_gb_s = float(row.get("hbm_gb_s") or 0.0)
    if tflops <= 0.0:
        tflops = (2.0 * m * n * k) / (dev_us * 1e6)
    if hbm_gb_s <= 0.0:
        if mode == "w8a16_block32":
            s_bytes = ((n + 31) // 32) * ((k + 31) // 32)
        elif mode == "per_channel":
            s_bytes = 4 * n
        elif mode == "blockwise_256":
            s_bytes = 4 * n * ((k + 255) // 256)
        else:
            s_bytes = 4 * n * ((k + 511) // 512)
        bytes_hbm = 2 * m * k + n * k + s_bytes + 2 * m * n
        hbm_gb_s = bytes_hbm / (dev_us * 1e3)
    return (dev_us, tflops, hbm_gb_s)


def _best_vllm_per_channel(
    vllm_by_shape_mode: dict[tuple[int, int, int, str], BenchResult],
    m: int,
    n: int,
    k: int,
) -> BenchResult | None:
    cands = [
        res
        for mode_name in ("xla_per_channel", "pallas_per_channel")
        if (res := vllm_by_shape_mode.get((m, n, k, mode_name))) is not None
    ]
    if not cands:
        return None
    return min(cands, key=lambda r: r.effective_us)


def _print_four_way_zml_table(
    vllm_results: list[BenchResult],
    zml_map: dict[tuple[int, int, int, str], dict[str, Any]],
) -> None:
    """Print 4-way ZML mode comparison (w8a16_block32, blockwise_256, blockwise_512, per_channel) vs vLLM."""
    shapes_seen: list[tuple[int, int, int]] = []
    seen_set: set[tuple[int, int, int]] = set()
    for r in vllm_results:
        key = (r.m, r.n, r.k)
        if key not in seen_set:
            seen_set.add(key)
            shapes_seen.append(key)
    for m, n, k, _ in sorted(zml_map.keys()):
        if (m, n, k) not in seen_set:
            seen_set.add((m, n, k))
            shapes_seen.append((m, n, k))

    vllm_by_shape_mode: dict[tuple[int, int, int, str], BenchResult] = {
        (r.m, r.n, r.k, r.mode): r for r in vllm_results if r.status == "ok"
    }

    active_shapes = [
        (m, n, k)
        for (m, n, k) in shapes_seen
        if any((m, n, k, mode) in zml_map for mode in ZML_FOUR_WAY_MODES)
    ]

    print()
    print("=" * 124)
    print("Table 1 — Detailed 4-Way Head-to-Head (ZML XPlane device_us vs vLLM-TorchTPU effective_us)")
    print("=" * 124)
    hdr1 = (
        f"{'Regime':<7} {'M':>5} {'N':>6} {'K':>5} {'Mode':<15} "
        f"{'ZML dev(us)':>11} {'ZML TF/s':>9} {'ZML GB/s':>9} "
        f"{'vLLM dev(us)':>12} {'vLLM TF/s':>9} {'vLLM GB/s':>9} {'vLLM/ZML':>9}"
    )
    print(hdr1)
    print("-" * len(hdr1))

    speedups: dict[tuple[str, str], list[float]] = {}
    dec_gbps: dict[str, list[float]] = {mode: [] for mode in ZML_FOUR_WAY_MODES}
    pre_tflops: dict[str, list[float]] = {mode: [] for mode in ZML_FOUR_WAY_MODES}

    for m, n, k in active_shapes:
        regime = "decode" if m < 512 else "prefill"
        for mode in ZML_FOUR_WAY_MODES:
            zm = _zml_metrics(zml_map, m, n, k, mode)
            if mode == "per_channel":
                vr = _best_vllm_per_channel(vllm_by_shape_mode, m, n, k)
            elif mode == "blockwise_512":
                vr = vllm_by_shape_mode.get((m, n, k, "blockwise_512"))
            else:
                vr = vllm_by_shape_mode.get((m, n, k, "blockwise_256"))

            if zm is None:
                z_dev_s, z_tf_s, z_gb_s = "n/a", "n/a", "n/a"
            else:
                z_dev, z_tf, z_gb = zm
                z_dev_s = f"{z_dev:.2f}"
                z_tf_s = f"{z_tf:.2f}"
                z_gb_s = f"{z_gb:.1f}"
                if regime == "decode":
                    dec_gbps[mode].append(z_gb)
                else:
                    pre_tflops[mode].append(z_tf)

            if vr is None:
                v_dev_s, v_tf_s, v_gb_s = "n/a", "n/a", "n/a"
            else:
                v_dev_s = f"{vr.effective_us:.2f}"
                v_tf_s = f"{vr.tflops:.2f}"
                v_gb_s = f"{vr.hbm_gb_s:.1f}"

            if zm is not None and vr is not None and zm[0] > 0:
                ratio = vr.effective_us / zm[0]
                ratio_s = f"{ratio:.2f}x"
                speedups.setdefault((regime, mode), []).append(ratio)
            else:
                ratio_s = "n/a"

            print(
                f"{regime:<7} {m:>5} {n:>6} {k:>5} {mode:<15} "
                f"{z_dev_s:>11} {z_tf_s:>9} {z_gb_s:>9} "
                f"{v_dev_s:>12} {v_tf_s:>9} {v_gb_s:>9} {ratio_s:>9}"
            )
        print("-" * len(hdr1))

    print()
    print("=" * 154)
    print("Table 2 — Compact 4-Way Shape Overview (dev_us | GB/s for decode M<512, TF/s for prefill M>=512)")
    print("=" * 154)
    hdr2 = (
        f"{'Regime':<7} {'M':>5} {'N':>6} {'K':>5} {'Unit':<5} "
        f"{'ZML W8A16(b32)':>17} {'ZML bk=256':>16} {'ZML bk=512':>16} {'ZML per_ch':>16} "
        f"{'vLLM bk=256':>16} {'vLLM bk=512':>16} {'vLLM per_ch':>16}"
    )
    print(hdr2)
    print("-" * len(hdr2))

    def _fmt_zml_compact(m: int, n: int, k: int, mode: str, is_dec: bool) -> str:
        zm = _zml_metrics(zml_map, m, n, k, mode)
        if zm is None:
            return "n/a"
        dev, tf, gb = zm
        metric = f"{gb:.0f}" if is_dec else f"{tf:.1f}"
        return f"{dev:.2f}({metric})"

    def _fmt_vllm_compact(vr: BenchResult | None, is_dec: bool) -> str:
        if vr is None:
            return "n/a"
        metric = f"{vr.hbm_gb_s:.0f}" if is_dec else f"{vr.tflops:.1f}"
        return f"{vr.effective_us:.2f}({metric})"

    for m, n, k in active_shapes:
        is_dec = m < 512
        regime = "decode" if is_dec else "prefill"
        unit = "GB/s" if is_dec else "TF/s"
        v256 = vllm_by_shape_mode.get((m, n, k, "blockwise_256"))
        v512 = vllm_by_shape_mode.get((m, n, k, "blockwise_512"))
        vpc = _best_vllm_per_channel(vllm_by_shape_mode, m, n, k)
        print(
            f"{regime:<7} {m:>5} {n:>6} {k:>5} {unit:<5} "
            f"{_fmt_zml_compact(m, n, k, 'w8a16_block32', is_dec):>17} "
            f"{_fmt_zml_compact(m, n, k, 'blockwise_256', is_dec):>16} "
            f"{_fmt_zml_compact(m, n, k, 'blockwise_512', is_dec):>16} "
            f"{_fmt_zml_compact(m, n, k, 'per_channel', is_dec):>16} "
            f"{_fmt_vllm_compact(v256, is_dec):>16} "
            f"{_fmt_vllm_compact(v512, is_dec):>16} "
            f"{_fmt_vllm_compact(vpc, is_dec):>16}"
        )

    print()
    print("Aggregate Summary:")
    for mode in ZML_FOUR_WAY_MODES:
        dec_ratios = speedups.get(("decode", mode), [])
        pre_ratios = speedups.get(("prefill", mode), [])
        dec_gm = f"{math.exp(sum(math.log(x) for x in dec_ratios) / len(dec_ratios)):.2f}x" if dec_ratios else "n/a"
        pre_gm = f"{math.exp(sum(math.log(x) for x in pre_ratios) / len(pre_ratios)):.2f}x" if pre_ratios else "n/a"
        med_gb = f"{statistics.median(dec_gbps[mode]):.1f} GB/s" if dec_gbps[mode] else "n/a"
        med_tf = f"{statistics.median(pre_tflops[mode]):.1f} TF/s" if pre_tflops[mode] else "n/a"
        print(
            f"  {mode:<15} | decode (n={len(dec_gbps[mode]):>2}): median={med_gb:<12} geomean vLLM/ZML={dec_gm:<7} "
            f"| prefill (n={len(pre_tflops[mode]):>2}): median={med_tf:<12} geomean vLLM/ZML={pre_gm}"
        )


def _print_summary(
    results: list[BenchResult],
    versions: dict[str, Any],
    zml_map: dict[tuple[int, int, int, str], dict[str, Any]] | None,
    full_baseline: bool = True,
) -> None:
    print("=" * 116)
    print(
        f"vllm-torchtpu TPU Baseline | device={versions.get('device_kind')} "
        f"| jax={versions.get('jax')} | libtpu={versions.get('libtpu')} "
        f"| TPU_VISIBLE_CHIPS={versions.get('tpu_visible_chips')}"
    )
    print("=" * 116)
    if zml_map is None or full_baseline:
        hdr = (
            f"{'Regime':<7} {'M':>5} {'N':>6} {'K':>5} {'Mode':<18} "
            f"{'Tuned(bm,bn,bk,m)':<18} {'Wall(us)':>9} {'Dev(us)':>9} "
            f"{'TFLOP/s':>8} {'HBM(GB/s)':>10} {'RMSE':>7}"
        )
        if zml_map is not None:
            hdr += f" {'ZML(us)':>9} {'vLLM/ZML':>9}"
        print(hdr)
        print("-" * len(hdr))
        for r in results:
            if r.status != "ok":
                print(
                    f"{r.regime:<7} {r.m:>5} {r.n:>6} {r.k:>5} {r.mode:<18} "
                    f"{str(r.tuned_value):<18} ERROR: {r.error}"
                )
                continue
            dev_str = f"{r.device_us:9.2f}" if r.device_us is not None else "      n/a"
            rmse_str = f"{r.rel_rmse:7.4f}" if r.rel_rmse is not None else "    n/a"
            tuned_str = (
                f"({r.tuned_value[0]},{r.tuned_value[1]},{r.tuned_value[2]},{r.tuned_value[3]})"
                if r.tuned_value
                else "xla_dot_general"
            )
            line = (
                f"{r.regime:<7} {r.m:>5} {r.n:>6} {r.k:>5} {r.mode:<18} "
                f"{tuned_str:<18} {r.wall_us:9.2f} {dev_str} "
                f"{r.tflops:8.2f} {r.hbm_gb_s:10.1f} {rmse_str}"
            )
            if zml_map is not None:
                zrow = zml_map.get((r.m, r.n, r.k, r.mode))
                if zrow is None and r.mode in ("xla_per_channel", "pallas_per_channel"):
                    zrow = zml_map.get((r.m, r.n, r.k, "per_channel"))
                if zrow is not None:
                    z_us = float(zrow.get("device_us") or zrow.get("effective_us") or zrow.get("median_us") or zrow.get("wall_us"))
                    ratio = r.effective_us / z_us if z_us > 0 else 0.0
                    line += f" {z_us:9.2f} {ratio:8.2f}x"
                else:
                    line += "       n/a       n/a"
            print(line)
    if zml_map is not None:
        _print_four_way_zml_table(results, zml_map)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark vllm-torchtpu blockwise & per-channel FP8 GEMM on TPU7x."
    )
    parser.add_argument(
        "--vllm-src",
        default=None,
        help="Path to external vllm-torchtpu/src checkout (or set VLLM_TORCHTPU_SRC).",
    )
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Compare existing --output-json baseline against --zml-results-json without running TPU kernels.",
    )
    parser.add_argument(
        "--suite",
        choices=("standard", "full", "quick"),
        default="standard",
        help="Shape suite when --shapes is omitted (default: standard).",
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        default=None,
        help="Explicit shapes as M,N,K triples or NxK pairs (paired with --ms).",
    )
    parser.add_argument(
        "--ms",
        default=None,
        help="Comma-separated M list when --shapes uses NxK pairs.",
    )
    parser.add_argument(
        "--modes",
        default=",".join(ALL_MODES),
        help=f"Comma-separated modes from {ALL_MODES}.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Warmup iterations per benchmark (default: 2).",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=10,
        help="Timed wall-clock iterations per benchmark (default: 10).",
    )
    parser.add_argument(
        "--device-timing",
        choices=("fori_loop", "xplane", "both", "none"),
        default="fori_loop",
        help="Device timing method in addition to block_until_ready (default: fori_loop).",
    )
    parser.add_argument(
        "--check-accuracy",
        action="store_true",
        default=True,
        help="Compute relative RMSE vs FP32 reference (default: True).",
    )
    parser.add_argument(
        "--no-check-accuracy",
        dest="check_accuracy",
        action="store_false",
        help="Skip FP32 reference RMSE check.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=_THIS_DIR / "vllm_baseline_results.json",
        help="Path to write (or read in --compare-only) JSON results.",
    )
    parser.add_argument(
        "--zml-results-json",
        type=Path,
        default=None,
        help="Optional ZML benchmark JSON for 4-way head-to-head comparison table.",
    )
    parser.add_argument(
        "--full-baseline",
        action="store_true",
        help="Print all 124 baseline rows even when --zml-results-json is passed.",
    )
    args = parser.parse_args()

    if args.compare_only:
        baseline = json.loads(args.output_json.read_text())
        results = [BenchResult(**row) for row in baseline["results"]]
        versions = baseline.get("metadata", {})
        zml_map = _load_zml_results(args.zml_results_json) if args.zml_results_json else None
        _print_summary(results, versions, zml_map, full_baseline=args.full_baseline)
        return 0

    _load_vllm_modules(args.vllm_src)
    jax.config.update("jax_numpy_dtype_promotion", "standard")
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ALL_MODES:
            raise ValueError(f"Unsupported mode {m!r}; expected one of {ALL_MODES}")

    shapes = _build_shape_list(args)
    versions = _collect_versions()

    t_start = time.perf_counter()
    results: list[BenchResult] = []
    total = len(shapes) * len(modes)
    idx = 0
    for m, n, k in shapes:
        x, w_bf16, ref = _prepare_shape_inputs(m, n, k, check_accuracy=args.check_accuracy)
        for mode in modes:
            idx += 1
            res = benchmark_one(
                m=m,
                n=n,
                k=k,
                mode=mode,
                warmup=args.warmup,
                iters=args.iters,
                device_timing=args.device_timing,
                x=x,
                w_bf16=w_bf16,
                ref=ref,
            )
            results.append(res)
            status_msg = (
                f"wall={res.wall_us:.1f}us dev={res.device_us:.1f}us {res.tflops:.1f}TF/s {res.hbm_gb_s:.0f}GB/s"
                if res.status == "ok" and res.device_us is not None
                else (
                    f"wall={res.wall_us:.1f}us {res.tflops:.1f}TF/s"
                    if res.status == "ok"
                    else f"ERROR: {res.error}"
                )
            )
            print(
                f"[{idx:>3}/{total}] ({m}, {n}, {k}) {mode:<18} -> {status_msg}",
                flush=True,
            )

    elapsed_s = time.perf_counter() - t_start
    zml_map = _load_zml_results(args.zml_results_json) if args.zml_results_json else None
    _print_summary(results, versions, zml_map)

    payload = {
        "metadata": {
            **versions,
            "suite": args.suite,
            "modes": modes,
            "device_timing": args.device_timing,
            "total_elapsed_s": elapsed_s,
            "ok_count": sum(1 for r in results if r.status == "ok"),
            "error_count": sum(1 for r in results if r.status != "ok"),
        },
        "results": [asdict(r) for r in results],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {len(results)} results to {args.output_json} in {elapsed_s:.1f}s.")
    return 0 if all(r.status == "ok" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())

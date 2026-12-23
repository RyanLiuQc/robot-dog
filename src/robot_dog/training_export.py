"""Framework-agnostic Brax/Flax PPO weight extraction and ONNX export CLI.

IMPORTANT: This module MUST NOT import ``mujoco`` or ``jax``.
"""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from robot_dog.config import ACTION_DIM, MAX_OBS_HISTORY_LEN, OBS_DIM
from robot_dog.policy import OnnxPolicy, export_mlp_to_onnx
from robot_dog.training_spec import TrainingSpec, validate_onnx_metadata

_LAYER_INDEX_RE = re.compile(r"(\d+)$")


def _layer_sort_key(name: str) -> tuple[int, str]:
    match = _LAYER_INDEX_RE.search(name)
    return (int(match.group(1)) if match else 10**9, name)


def _extract_normalizer_stats(
    normalizer_state: Any,
    *,
    expected_obs_dim: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(normalizer_state, Mapping):
        raw_mean = normalizer_state["mean"]
        raw_std = normalizer_state["std"]
    else:
        raw_mean = normalizer_state.mean
        raw_std = normalizer_state.std

    mean = np.asarray(raw_mean, dtype=np.float32)
    std = np.asarray(raw_std, dtype=np.float32)
    if mean.ndim != 1 or std.ndim != 1 or mean.shape != std.shape:
        raise ValueError(
            f"Normalizer mean/std must be matching 1D arrays, got {mean.shape} / {std.shape}"
        )
    obs_dim = int(mean.shape[0])
    if (
        obs_dim < OBS_DIM
        or obs_dim % OBS_DIM != 0
        or not (1 <= obs_dim // OBS_DIM <= MAX_OBS_HISTORY_LEN)
    ):
        raise ValueError(
            f"Normalizer obs_dim ({obs_dim}) must be k*{OBS_DIM} with k in "
            f"[1, {MAX_OBS_HISTORY_LEN}]"
        )
    if expected_obs_dim is not None and obs_dim != expected_obs_dim:
        raise ValueError(
            f"Normalizer obs_dim ({obs_dim}) != expected_obs_dim ({expected_obs_dim})"
        )
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(std))):
        raise ValueError("Normalizer mean/std must be finite")
    if np.any(std < 0.0):
        raise ValueError("Normalizer std must be >= 0")
    # Match Brax running_statistics.normalize: replace exact zeros with 1.0.
    safe_std = np.where(std == 0.0, 1.0, np.maximum(std, 1e-6)).astype(np.float32)
    return mean, safe_std


def extract_brax_ppo_weights(
    normalizer_state: Any,
    policy_params: Mapping[str, Any],
    *,
    obs_dim: int | None = None,
    action_dim: int = ACTION_DIM,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    """Extract ``(obs_mean, obs_std, [(W, b), ...])`` from Brax PPO params.

    Supports both ``{"params": {"hidden_0": ...}}`` and unwrapped
    ``{"hidden_0": ...}`` dicts, and automatically slices Brax's
    ``(loc, scale)`` distribution head (``2 * action_dim``) down to the
    deterministic ``loc`` slice (``action_dim``).
    """
    obs_mean, obs_std = _extract_normalizer_stats(
        normalizer_state, expected_obs_dim=obs_dim
    )
    inner = policy_params.get("params", policy_params)
    if not isinstance(inner, Mapping) or not inner:
        raise ValueError("policy_params must be a non-empty mapping of layer dicts")

    layer_names = sorted(inner.keys(), key=_layer_sort_key)
    layers: list[tuple[np.ndarray, np.ndarray]] = []
    for name in layer_names:
        layer = inner[name]
        if not isinstance(layer, Mapping) or "kernel" not in layer or "bias" not in layer:
            raise ValueError(f"Layer {name!r} must contain 'kernel' and 'bias' arrays")
        kernel = np.asarray(layer["kernel"], dtype=np.float32)
        bias = np.asarray(layer["bias"], dtype=np.float32)
        if kernel.ndim != 2 or bias.ndim != 1 or kernel.shape[1] != bias.shape[0]:
            raise ValueError(
                f"Layer {name!r} invalid shapes: kernel={kernel.shape}, bias={bias.shape}"
            )
        if not (np.all(np.isfinite(kernel)) and np.all(np.isfinite(bias))):
            raise ValueError(f"Layer {name!r} contains non-finite weights")
        layers.append((kernel, bias))

    if layers[0][0].shape[0] != obs_mean.shape[0]:
        raise ValueError(
            f"First layer input dim ({layers[0][0].shape[0]}) != "
            f"normalizer obs_dim ({obs_mean.shape[0]})"
        )

    last_w, last_b = layers[-1]
    if last_w.shape[1] == 2 * action_dim:
        layers[-1] = (
            last_w[:, :action_dim].copy(),
            last_b[:action_dim].copy(),
        )
    elif last_w.shape[1] != action_dim:
        raise ValueError(
            f"Final layer output dim must be {action_dim} or {2 * action_dim}, "
            f"got {last_w.shape[1]}"
        )

    return obs_mean, obs_std, layers


def export_brax_ppo_to_onnx(
    path: Path | str,
    normalizer_state: Any,
    policy_params: Mapping[str, Any],
    *,
    spec: TrainingSpec | None = None,
    extra_metadata: Mapping[str, str] | None = None,
) -> Path:
    """Extract Brax PPO weights, export ``policy.onnx`` with metadata, and verify load."""
    cfg = spec if spec is not None else TrainingSpec()
    obs_mean, obs_std, layers = extract_brax_ppo_weights(
        normalizer_state, policy_params, obs_dim=cfg.obs_dim, action_dim=cfg.action_dim
    )
    meta = cfg.to_onnx_metadata()
    if extra_metadata:
        for k, v in extra_metadata.items():
            meta[str(k)] = str(v)

    out_path = export_mlp_to_onnx(
        path,
        layers,
        obs_mean=obs_mean,
        obs_std=obs_std,
        activation="tanh",
        output_activation="tanh" if cfg.output_tanh else "none",
        output_scale=cfg.action_clip if cfg.output_tanh else 1.0,
        metadata=meta,
    )
    # Fail fast if exported ONNX doesn't pass runtime contract validation.
    loaded = OnnxPolicy(out_path)
    validate_onnx_metadata(loaded.metadata, expected_obs_dim=loaded.obs_dim)
    return out_path


def save_mlp_checkpoint_npz(
    path: Path | str,
    obs_mean: np.ndarray,
    obs_std: np.ndarray,
    layers: Sequence[tuple[np.ndarray, np.ndarray]],
    *,
    spec: TrainingSpec | None = None,
) -> Path:
    """Save extracted MLP weights and normalization stats as a portable ``.npz`` backup."""
    cfg = spec if spec is not None else TrainingSpec()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {
        "obs_mean": np.asarray(obs_mean, dtype=np.float32),
        "obs_std": np.asarray(obs_std, dtype=np.float32),
        "num_layers": np.asarray(len(layers), dtype=np.int32),
        "metadata_json": np.asarray(json.dumps(cfg.to_onnx_metadata())),
    }
    for idx, (w, b) in enumerate(layers):
        arrays[f"W{idx}"] = np.asarray(w, dtype=np.float32)
        arrays[f"b{idx}"] = np.asarray(b, dtype=np.float32)
    np.savez(out_path, **arrays)
    return out_path


def export_npz_to_onnx(
    npz_path: Path | str,
    onnx_path: Path | str,
    *,
    spec: TrainingSpec | None = None,
) -> Path:
    """Convert a portable ``.npz`` MLP checkpoint into a verified ``policy.onnx``."""
    cfg = spec if spec is not None else TrainingSpec()
    with np.load(Path(npz_path), allow_pickle=False) as data:
        obs_mean = data["obs_mean"]
        raw_std = data["obs_std"]
        obs_std = np.where(raw_std == 0.0, 1.0, np.maximum(raw_std, 1e-6)).astype(np.float32)
        num_layers = int(data["num_layers"])
        layers = [(data[f"W{i}"], data[f"b{i}"]) for i in range(num_layers)]
        meta = (
            json.loads(str(data["metadata_json"].item()))
            if "metadata_json" in data.files
            else cfg.to_onnx_metadata()
        )

    output_tanh = meta.get("output_tanh", "1" if cfg.output_tanh else "0") == "1"
    output_scale = float(meta.get("action_clip", cfg.action_clip)) if output_tanh else 1.0
    out_path = export_mlp_to_onnx(
        onnx_path,
        layers,
        obs_mean=obs_mean,
        obs_std=obs_std,
        activation="tanh",
        output_activation="tanh" if output_tanh else "none",
        output_scale=output_scale,
        metadata=meta,
    )
    loaded = OnnxPolicy(out_path)
    validate_onnx_metadata(loaded.metadata, expected_obs_dim=loaded.obs_dim)
    return out_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert saved Go2 MLP .npz checkpoint to ONNX")
    parser.add_argument("--npz", type=Path, required=True, help="Input .npz checkpoint path")
    parser.add_argument("--out", type=Path, required=True, help="Output policy.onnx path")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    out = export_npz_to_onnx(args.npz, args.out)
    print(f"Exported and verified ONNX policy: {out}")


if __name__ == "__main__":
    main()

"""Tests for Brax PPO weight extraction, ONNX export, npz round-trip, and controller guards."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from robot_dog.config import ACTION_DIM, OBS_DIM, ZmqEndpoints
from robot_dog.controller import ControllerConfig, OnboardController
from robot_dog.policy import OnnxPolicy, export_mlp_to_onnx
from robot_dog.training_export import (
    export_brax_ppo_to_onnx,
    export_npz_to_onnx,
    extract_brax_ppo_weights,
    save_mlp_checkpoint_npz,
)
from robot_dog.training_spec import TrainingSpec


def _make_fake_brax_params(seed: int = 11, *, double_head: bool = True):
    rng = np.random.default_rng(seed)
    out_dim = 2 * ACTION_DIM if double_head else ACTION_DIM
    params = {
        "params": {
            "hidden_0": {
                "kernel": rng.normal(0.0, 0.2, size=(OBS_DIM, 64)).astype(np.float32),
                "bias": rng.normal(0.0, 0.05, size=(64,)).astype(np.float32),
            },
            "hidden_1": {
                "kernel": rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32),
                "bias": rng.normal(0.0, 0.05, size=(64,)).astype(np.float32),
            },
            "hidden_2": {
                "kernel": rng.normal(0.0, 0.2, size=(64, out_dim)).astype(np.float32),
                "bias": rng.normal(0.0, 0.05, size=(out_dim,)).astype(np.float32),
            },
        }
    }
    mean = rng.normal(0.0, 0.3, size=(OBS_DIM,)).astype(np.float32)
    std = rng.uniform(0.4, 1.8, size=(OBS_DIM,)).astype(np.float32)
    norm_state = SimpleNamespace(mean=mean, std=std)
    return norm_state, params


def test_brax_double_head_export_matches_numpy_tanh_loc(tmp_path: Path) -> None:
    spec = TrainingSpec(hidden_dims=(64, 64), output_tanh=True)
    norm_state, params = _make_fake_brax_params(double_head=True)

    out_path = export_brax_ppo_to_onnx(
        tmp_path / "brax_policy.onnx",
        norm_state,
        params,
        spec=spec,
        extra_metadata={"run_id": "test_run"},
    )
    policy = OnnxPolicy(out_path)
    assert policy.metadata["run_id"] == "test_run"
    assert policy.metadata["output_tanh"] == "1"

    obs = np.random.default_rng(3).normal(size=(OBS_DIM,)).astype(np.float32)
    inner = params["params"]
    x = (obs - norm_state.mean) / norm_state.std
    h0 = np.tanh(x @ inner["hidden_0"]["kernel"] + inner["hidden_0"]["bias"])
    h1 = np.tanh(h0 @ inner["hidden_1"]["kernel"] + inner["hidden_1"]["bias"])
    loc = h1 @ inner["hidden_2"]["kernel"][:, :ACTION_DIM] + inner["hidden_2"]["bias"][:ACTION_DIM]
    expected = spec.action_clip * np.tanh(loc)

    actual = policy.infer(obs)
    assert np.allclose(actual, expected, atol=1e-5)


def test_normalizer_zero_std_clamping_and_unwrapped_params() -> None:
    norm_state, wrapped = _make_fake_brax_params(double_head=False)
    norm_dict = {"mean": norm_state.mean, "std": np.zeros(OBS_DIM, dtype=np.float32)}
    _, std, layers = extract_brax_ppo_weights(norm_dict, wrapped["params"])
    # Exact zero std matches Brax running_statistics.normalize (replaced with 1.0).
    assert np.all(std == 1.0)
    assert np.all(np.isfinite(std))
    assert len(layers) == 3

    with pytest.raises(ValueError, match="std must be >= 0"):
        extract_brax_ppo_weights(
            {"mean": norm_state.mean, "std": np.full(OBS_DIM, -1.0, dtype=np.float32)},
            wrapped,
        )


def test_npz_checkpoint_to_onnx_roundtrip(tmp_path: Path) -> None:
    spec = TrainingSpec(hidden_dims=(64, 64), output_tanh=True)
    norm_state, params = _make_fake_brax_params(seed=99, double_head=True)
    mean, std, layers = extract_brax_ppo_weights(norm_state, params)

    npz_path = save_mlp_checkpoint_npz(tmp_path / "ckpt.npz", mean, std, layers, spec=spec)
    onnx_from_npz = export_npz_to_onnx(npz_path, tmp_path / "from_npz.onnx", spec=spec)
    onnx_direct = export_brax_ppo_to_onnx(
        tmp_path / "direct.onnx", norm_state, params, spec=spec
    )

    obs = np.random.default_rng(5).normal(size=(OBS_DIM,)).astype(np.float32)
    assert np.allclose(
        OnnxPolicy(onnx_from_npz).infer(obs),
        OnnxPolicy(onnx_direct).infer(obs),
        atol=1e-6,
    )


def test_controller_rejects_mismatched_onnx_metadata(tmp_path: Path) -> None:
    spec = TrainingSpec()
    bad_meta = dict(spec.to_onnx_metadata(), action_scale="0.75")
    w = np.zeros((OBS_DIM, ACTION_DIM), dtype=np.float32)
    b = np.zeros((ACTION_DIM,), dtype=np.float32)
    bad_path = export_mlp_to_onnx(tmp_path / "bad_meta.onnx", [(w, b)], metadata=bad_meta)
    ep = ZmqEndpoints.from_ports(0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="action_scale"):
        OnboardController(ControllerConfig(policy_path=bad_path, endpoints=ep))


def test_training_export_does_not_import_mujoco_or_jax() -> None:
    code = (
        "import sys; import robot_dog.training_export; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked'; "
        "assert 'jax' not in sys.modules, 'jax leaked'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

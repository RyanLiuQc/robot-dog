"""Tests for ONNX MLP export, OnnxPolicy CPU inference, clipping, and lazy imports."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from robot_dog.config import ACTION_CLIP, ACTION_DIM, DEFAULT_JOINT_ANGLES, OBS_DIM
from robot_dog.policy import (
    OnnxPolicy,
    action_to_target_pos,
    export_mlp_to_onnx,
    export_standing_onnx,
)


def test_exported_mlp_matches_numpy_reference(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w1 = rng.normal(0.0, 0.2, size=(OBS_DIM, 64)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(64,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.2, size=(64, 64)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(64,)).astype(np.float32)
    w3 = rng.normal(0.0, 0.2, size=(64, ACTION_DIM)).astype(np.float32)
    b3 = rng.normal(0.0, 0.05, size=(ACTION_DIM,)).astype(np.float32)
    mean = rng.normal(0.0, 0.5, size=(OBS_DIM,)).astype(np.float32)
    std = rng.uniform(0.5, 2.0, size=(OBS_DIM,)).astype(np.float32)

    out_path = export_mlp_to_onnx(
        tmp_path / "mlp.onnx",
        [(w1, b1), (w2, b2), (w3, b3)],
        obs_mean=mean,
        obs_std=std,
        activation="tanh",
    )
    policy = OnnxPolicy(out_path)

    obs = rng.normal(size=(OBS_DIM,)).astype(np.float32)
    x = (obs - mean) / std
    h1 = np.tanh(x @ w1 + b1)
    h2 = np.tanh(h1 @ w2 + b2)
    expected = np.clip(h2 @ w3 + b3, -ACTION_CLIP, ACTION_CLIP)

    actual = policy.infer(obs)
    assert actual.shape == (ACTION_DIM,)
    assert actual.dtype == np.float32
    assert np.allclose(actual, expected, atol=1e-5)

    metrics = policy.build_metrics()
    assert metrics.inferences == 1
    assert metrics.mean_ms > 0.0


def test_standing_onnx_outputs_exact_zeros(tmp_path: Path) -> None:
    out_path = export_standing_onnx(tmp_path / "stand.onnx")
    policy = OnnxPolicy(out_path)
    obs = np.linspace(-1.0, 1.0, OBS_DIM, dtype=np.float32)
    act = policy.infer(obs)
    assert np.array_equal(act, np.zeros(ACTION_DIM, dtype=np.float32))
    assert action_to_target_pos(act) == DEFAULT_JOINT_ANGLES


def test_policy_clips_large_actions_and_rejects_bad_inputs(tmp_path: Path) -> None:
    w = np.zeros((OBS_DIM, ACTION_DIM), dtype=np.float32)
    b = np.full((ACTION_DIM,), 10.0, dtype=np.float32)
    out_path = export_mlp_to_onnx(tmp_path / "saturate.onnx", [(w, b)])
    policy = OnnxPolicy(out_path)

    act = policy.infer(np.zeros(OBS_DIM, dtype=np.float32))
    assert np.allclose(act, ACTION_CLIP)

    with pytest.raises(ValueError, match="shape"):
        policy.infer(np.zeros(OBS_DIM - 1, dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        bad = np.zeros(OBS_DIM, dtype=np.float32)
        bad[0] = float("nan")
        policy.infer(bad)


def test_policy_rejects_wrong_dim_onnx(tmp_path: Path) -> None:
    bad_path = tmp_path / "bad.onnx"
    graph = helper.make_graph(
        nodes=[helper.make_node("Identity", ["obs"], ["action"])],
        name="bad_dims",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, 10])],
        outputs=[helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, 10])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.save(model, str(bad_path))

    with pytest.raises(ValueError, match="input shape"):
        OnnxPolicy(bad_path)

    # Reject static batch != 1.
    bad_batch = tmp_path / "bad_batch.onnx"
    g_batch = helper.make_graph(
        nodes=[helper.make_node("Identity", ["obs"], ["action"])],
        name="bad_batch",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.FLOAT, [4, OBS_DIM])],
        outputs=[helper.make_tensor_value_info("action", TensorProto.FLOAT, [4, OBS_DIM])],
    )
    m_batch = helper.make_model(g_batch, opset_imports=[helper.make_opsetid("", 17)])
    m_batch.ir_version = 9
    onnx.save(m_batch, str(bad_batch))
    with pytest.raises(ValueError, match="input shape"):
        OnnxPolicy(bad_batch)

    # Reject non-float32 tensor type.
    bad_dtype = tmp_path / "bad_dtype.onnx"
    g_dtype = helper.make_graph(
        nodes=[helper.make_node("Identity", ["obs"], ["action"])],
        name="bad_dtype",
        inputs=[helper.make_tensor_value_info("obs", TensorProto.DOUBLE, [1, OBS_DIM])],
        outputs=[helper.make_tensor_value_info("action", TensorProto.DOUBLE, [1, OBS_DIM])],
    )
    m_dtype = helper.make_model(g_dtype, opset_imports=[helper.make_opsetid("", 17)])
    m_dtype.ir_version = 9
    onnx.save(m_dtype, str(bad_dtype))
    with pytest.raises(ValueError, match="float32"):
        OnnxPolicy(bad_dtype)


def test_policy_does_not_import_mujoco_or_onnx_at_runtime() -> None:
    code = (
        "import sys; import robot_dog.policy; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked'; "
        "assert 'onnx' not in sys.modules, 'onnx eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

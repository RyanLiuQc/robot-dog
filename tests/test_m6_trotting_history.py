"""Milestone 6 tests: observation history stack, multi-frame ONNX, and trotting preset."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robot_dog.benchmark import ScenarioSpec, evaluate_policy_robustness
from robot_dog.config import (
    ACTION_DIM,
    DEFAULT_TROT_HISTORY_LEN,
    MAX_OBS_HISTORY_LEN,
    NUM_JOINTS,
    OBS_DIM,
    POLICY_DECIMATION,
    ZmqEndpoints,
)
from robot_dog.controller import ControllerConfig, OnboardController
from robot_dog.estimator import ObsHistoryBuffer
from robot_dog.policy import OnnxPolicy, export_mlp_to_onnx, export_standing_onnx
from robot_dog.protocol import SensorState
from robot_dog.training_export import (
    export_brax_ppo_to_onnx,
    export_npz_to_onnx,
    extract_brax_ppo_weights,
    save_mlp_checkpoint_npz,
)
from robot_dog.training_spec import TrainingSpec, validate_onnx_metadata


def _make_sensor(
    seq: int,
    q_val: float = 0.0,
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> SensorState:
    t = float(seq) * 0.002
    return SensorState(
        seq=seq,
        sim_time=t,
        wall_time=t,
        imu_quat=quat,
        imu_gyro=(0.0, 0.0, 0.0),
        imu_accel=(0.0, 0.0, 9.81),
        joint_pos=(q_val,) * NUM_JOINTS,
        joint_vel=(0.0,) * NUM_JOINTS,
    )


def test_obs_history_buffer_tiling_fifo_reset_and_validation() -> None:
    buf = ObsHistoryBuffer(history_len=3, frame_dim=4)
    assert buf.history_len == 3
    assert buf.frame_dim == 4
    assert buf.total_dim == 12
    assert buf.current() is None

    f0 = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    out0 = buf.push(f0)
    assert np.array_equal(out0, np.tile(f0, 3))

    f1 = np.array([5.0, 6.0, 7.0, 8.0], dtype=np.float32)
    out1 = buf.push(f1)
    assert np.array_equal(out1, np.concatenate([f1, f0, f0]))

    # Returned arrays must be defensive copies.
    out1[:] = -999.0
    assert buf.current() is not None
    assert np.array_equal(buf.current(), np.concatenate([f1, f0, f0]))

    # Exact parity with MJX newest-first shift: jp.concatenate([frame, prev[:-frame_dim]]).
    f2 = np.array([9.0, 10.0, 11.0, 12.0], dtype=np.float32)
    mjx_prev = np.concatenate([f1, f0, f0])
    mjx_next = np.concatenate([f2, mjx_prev[:-4]])
    assert np.array_equal(buf.push(f2), mjx_next)

    buf.reset()
    assert buf.current() is None
    assert np.array_equal(buf.push(f2), np.tile(f2, 3))

    with pytest.raises(ValueError, match="history_len"):
        ObsHistoryBuffer(history_len=0)
    with pytest.raises(ValueError, match="history_len"):
        ObsHistoryBuffer(history_len=MAX_OBS_HISTORY_LEN + 1)
    with pytest.raises(ValueError, match="history_len"):
        ObsHistoryBuffer(history_len=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="frame_dim"):
        ObsHistoryBuffer(history_len=2, frame_dim=0)
    with pytest.raises(ValueError, match="shape"):
        buf.push(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        buf.push(np.array([np.nan, 0.0, 0.0, 0.0], dtype=np.float32))


def test_training_spec_trotting_metadata_and_strict_validation() -> None:
    v1 = TrainingSpec()
    assert v1.obs_history_len == 1
    assert v1.obs_dim == OBS_DIM

    trot = TrainingSpec.trotting(enable_domain_randomization=True)
    assert trot.obs_history_len == DEFAULT_TROT_HISTORY_LEN
    assert trot.obs_dim == OBS_DIM * DEFAULT_TROT_HISTORY_LEN
    assert trot.hidden_dims == (256, 128)

    meta = trot.to_onnx_metadata()
    assert meta["obs_history_len"] == str(DEFAULT_TROT_HISTORY_LEN)
    assert meta["obs_dim"] == str(trot.obs_dim)
    gains = validate_onnx_metadata(meta, expected_obs_dim=trot.obs_dim)
    assert gains["kp"] == pytest.approx(trot.kp)
    assert gains["kd"] == pytest.approx(trot.kd)

    # Legacy metadata without obs_history_len defaults to H=1.
    v1_legacy_meta = v1.to_onnx_metadata()
    v1_legacy_meta.pop("obs_history_len")
    assert validate_onnx_metadata(v1_legacy_meta, expected_obs_dim=OBS_DIM)["kp"] == pytest.approx(
        v1.kp
    )

    with pytest.raises(ValueError, match="model input obs_dim"):
        validate_onnx_metadata(meta, expected_obs_dim=OBS_DIM)
    with pytest.raises(ValueError, match="positive integer"):
        validate_onnx_metadata(dict(meta, obs_history_len="5.0"))
    with pytest.raises(ValueError, match="positive integer"):
        validate_onnx_metadata(dict(meta, obs_history_len="0"))
    with pytest.raises(ValueError, match="positive integer"):
        validate_onnx_metadata(dict(meta, obs_history_len="٥"))
    with pytest.raises(ValueError, match="positive integer"):
        validate_onnx_metadata(dict(meta, obs_history_len="²"))
    with pytest.raises(ValueError, match="positive integer"):
        validate_onnx_metadata(dict(meta, action_dim="0"))
    with pytest.raises(ValueError, match="out of range"):
        validate_onnx_metadata(dict(meta, obs_history_len=str(MAX_OBS_HISTORY_LEN + 1)))
    with pytest.raises(ValueError, match="config.OBS_DIM"):
        validate_onnx_metadata(dict(meta, obs_dim=str(OBS_DIM)))


def test_multiframe_brax_onnx_and_npz_export_roundtrip(tmp_path: Path) -> None:
    spec = TrainingSpec.trotting()
    rng = np.random.default_rng(17)
    in_dim = spec.obs_dim

    w0 = rng.normal(0.0, 0.1, size=(in_dim, 256)).astype(np.float32)
    b0 = rng.normal(0.0, 0.05, size=(256,)).astype(np.float32)
    w1 = rng.normal(0.0, 0.1, size=(256, 128)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(128,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.1, size=(128, 2 * ACTION_DIM)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(2 * ACTION_DIM,)).astype(np.float32)

    policy_params = {
        "params": {
            "hidden_0": {"kernel": w0, "bias": b0},
            "hidden_1": {"kernel": w1, "bias": b1},
            "hidden_2": {"kernel": w2, "bias": b2},
        }
    }
    mean = rng.normal(0.0, 0.2, size=(in_dim,)).astype(np.float32)
    std = rng.uniform(0.5, 1.5, size=(in_dim,)).astype(np.float32)
    norm_state = {"mean": mean, "std": std}

    onnx_path = export_brax_ppo_to_onnx(
        tmp_path / "trot.onnx", norm_state, policy_params, spec=spec
    )
    loaded = OnnxPolicy(onnx_path)
    assert loaded.obs_dim == in_dim
    assert loaded.obs_history_len == spec.obs_history_len

    obs = rng.normal(size=(in_dim,)).astype(np.float32)
    x = (obs - mean) / std
    x = np.tanh(x @ w0 + b0)
    x = np.tanh(x @ w1 + b1)
    expected = np.tanh(x @ w2[:, :ACTION_DIM] + b2[:ACTION_DIM]) * spec.action_clip
    assert np.allclose(loaded.infer(obs), expected.astype(np.float32), atol=1e-5)

    # NPZ round-trip must preserve exact inference and metadata.
    ex_mean, ex_std, layers = extract_brax_ppo_weights(
        norm_state, policy_params, obs_dim=spec.obs_dim
    )
    npz_path = save_mlp_checkpoint_npz(tmp_path / "trot.npz", ex_mean, ex_std, layers, spec=spec)
    onnx_from_npz = export_npz_to_onnx(npz_path, tmp_path / "trot_npz.onnx", spec=spec)
    loaded_npz = OnnxPolicy(onnx_from_npz)
    assert loaded_npz.obs_dim == in_dim
    assert np.allclose(loaded_npz.infer(obs), expected.astype(np.float32), atol=1e-5)

    # Dimension mismatch between normalizer and expected obs_dim must fail fast.
    with pytest.raises(ValueError, match="expected_obs_dim"):
        extract_brax_ppo_weights(norm_state, policy_params, obs_dim=OBS_DIM)

    # Standing fallback helper also supports stacked history.
    stand_path = export_standing_onnx(
        tmp_path / "stand_h5.onnx", obs_history_len=DEFAULT_TROT_HISTORY_LEN
    )
    stand_pol = OnnxPolicy(stand_path)
    assert stand_pol.obs_dim == in_dim
    assert np.allclose(stand_pol.infer(obs), np.zeros(ACTION_DIM, dtype=np.float32))

    # Reject wrong input shape at runtime.
    with pytest.raises(ValueError, match="shape"):
        loaded.infer(np.zeros(OBS_DIM, dtype=np.float32))


def test_controller_pushes_history_at_50hz_and_resets_on_recovery(tmp_path: Path) -> None:
    # Build a 5-frame linear probe policy that outputs slot 0 of frame t (newest)
    # minus slot 0 of frame t-1 (previous 50 Hz frame) into action[0].
    # Use joint_pos[0] (obs index 9 in each 45-dim frame) for crystal-clear tracking.
    hist_len = 5
    in_dim = OBS_DIM * hist_len
    w = np.zeros((in_dim, ACTION_DIM), dtype=np.float32)
    b = np.zeros((ACTION_DIM,), dtype=np.float32)
    w[9, 0] = 1.0  # newest frame FL_hip_joint - DEFAULT
    w[OBS_DIM + 9, 1] = 1.0  # 1-step-old frame FL_hip_joint - DEFAULT
    spec = TrainingSpec(obs_history_len=hist_len, output_tanh=False)
    policy_path = export_mlp_to_onnx(
        tmp_path / "probe_h5.onnx",
        [(w, b)],
        activation="tanh",
        output_activation="none",
        metadata=spec.to_onnx_metadata(),
    )

    ep = ZmqEndpoints.from_ports(16555, 16556, 16557, 16558, 16559)
    cfg = ControllerConfig(policy_path=policy_path, endpoints=ep)
    with OnboardController(cfg) as ctrl:
        # Tick 0: policy runs with tiled [0.1, 0.1, 0.1, 0.1, 0.1].
        ctrl.process_sensor(_make_sensor(0, q_val=0.1), now=0.0)
        assert ctrl.policy_ticks == 1
        assert ctrl._last_action[0] == pytest.approx(0.1, abs=1e-5)
        assert ctrl._last_action[1] == pytest.approx(0.1, abs=1e-5)

        # Ticks 1..9 (500 Hz intermediate ticks): policy does NOT push history!
        for t in range(1, POLICY_DECIMATION):
            ctrl.process_sensor(_make_sensor(t, q_val=0.9), now=t * 0.002)
        assert ctrl.policy_ticks == 1

        # Tick 10 (next 50 Hz tick): pushes 0.4; slot t-1 MUST still be 0.1 (NOT 0.9!).
        ctrl.process_sensor(_make_sensor(POLICY_DECIMATION, q_val=0.4), now=0.02)
        assert ctrl.policy_ticks == 2
        assert ctrl._last_action[0] == pytest.approx(0.4, abs=1e-5)
        assert ctrl._last_action[1] == pytest.approx(0.1, abs=1e-5)

        # Emergency stop clear must reset history buffer cleanly.
        ctrl._emergency_stop = True
        ctrl.clear_emergency_stop()
        ctrl.process_sensor(_make_sensor(POLICY_DECIMATION + 1, q_val=-0.2), now=0.024)
        assert ctrl._last_action[0] == pytest.approx(-0.2, abs=1e-5)
        assert ctrl._last_action[1] == pytest.approx(-0.2, abs=1e-5)


def test_controller_in_tick_recovery_clears_stale_last_action_history(tmp_path: Path) -> None:
    # Probe outputs newest & previous last_action[0] (obs index 33) plus a bias so
    # pre-fault action is unmistakably non-zero.
    hist_len = 3
    in_dim = OBS_DIM * hist_len
    w = np.zeros((in_dim, ACTION_DIM), dtype=np.float32)
    b = np.zeros((ACTION_DIM,), dtype=np.float32)
    w[33, 0] = 1.0  # newest frame last_action[0]
    w[OBS_DIM + 33, 1] = 1.0  # t-1 frame last_action[0]
    b[0] = 0.25
    spec = TrainingSpec(obs_history_len=hist_len, output_tanh=False)
    policy_path = export_mlp_to_onnx(
        tmp_path / "recover_probe.onnx",
        [(w, b)],
        activation="tanh",
        output_activation="none",
        metadata=spec.to_onnx_metadata(),
    )

    ep = ZmqEndpoints.from_ports(16565, 16566, 16567, 16568, 16569)
    cfg = ControllerConfig(policy_path=policy_path, endpoints=ep)
    with OnboardController(cfg) as ctrl:
        # Normal tick -> _last_action[0] becomes 0.25.
        ctrl.process_sensor(_make_sensor(0), now=0.0)
        assert ctrl._last_action[0] == pytest.approx(0.25, abs=1e-5)

        # Trigger tilt fault (90 deg roll).
        tilted = (0.70710678, 0.70710678, 0.0, 0.0)
        fault_cmd = ctrl.process_sensor(_make_sensor(1, quat=tilted), now=0.002)
        assert fault_cmd.enable is False

        # Recover upright for 10 hold ticks (default recovery_hold_ticks=10).
        # The in-tick recovering branch must reset last_action & history BEFORE pushing,
        # so the policy sees last_action[0] == 0.0 in BOTH frame t and frame t-1.
        for i in range(10):
            rec_cmd = ctrl.process_sensor(_make_sensor(2 + i), now=0.004 + i * 0.002)
        assert rec_cmd.enable is True
        assert ctrl._last_action[0] == pytest.approx(0.25, abs=1e-5)
        assert ctrl._last_action[1] == pytest.approx(0.0, abs=1e-5)


def test_benchmark_supports_multiframe_policy(tmp_path: Path) -> None:
    stand_h5 = export_standing_onnx(
        tmp_path / "stand_h5.onnx", obs_history_len=DEFAULT_TROT_HISTORY_LEN
    )
    report = evaluate_policy_robustness(
        stand_h5,
        seeds=1,
        episode_s=0.4,
        kp=40.0,
        kd=1.0,
        scenarios=(ScenarioSpec(name="mini", terrain="flat", friction_scale=1.0, cmd_vx=0.0),),
    )
    assert report.obs_history_len == DEFAULT_TROT_HISTORY_LEN
    assert report.scenarios[0].survival_rate == 1.0


def test_controller_and_estimator_still_have_zero_mujoco_imports() -> None:
    code = (
        "import sys; "
        "import robot_dog.config, robot_dog.estimator, robot_dog.policy, "
        "robot_dog.training_spec, robot_dog.training_export, robot_dog.controller; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked'; "
        "assert 'jax' not in sys.modules, 'jax leaked'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

"""Tests for StateEstimator quaternion math, observation packing, and isolation."""

from __future__ import annotations

import math
import subprocess
import sys

import mujoco
import numpy as np
import pytest

from robot_dog.config import ACTION_DIM, DEFAULT_JOINT_ANGLES, MAX_TILT_RAD, NUM_JOINTS, OBS_DIM
from robot_dog.estimator import (
    StateEstimator,
    quat_to_projected_gravity,
    tilt_from_projected_gravity,
)
from robot_dog.protocol import SensorState


def _sensor(
    *,
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    gyro: tuple[float, float, float] = (0.1, -0.2, 0.3),
    joint_pos: tuple[float, ...] = DEFAULT_JOINT_ANGLES,
    joint_vel: tuple[float, ...] = (0.5,) * NUM_JOINTS,
) -> SensorState:
    return SensorState(
        seq=1,
        sim_time=0.002,
        wall_time=1.0,
        imu_quat=quat,
        imu_gyro=gyro,
        imu_accel=(0.0, 0.0, 9.81),
        joint_pos=joint_pos,
        joint_vel=joint_vel,
    )


def test_projected_gravity_matches_mujoco_across_orientations() -> None:
    world_g = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    mat = np.zeros(9, dtype=np.float64)

    # Canonical angles: identity, 90° yaw, +90° pitch, +90° roll, upside down.
    s = math.sqrt(0.5)
    quats = [
        (1.0, 0.0, 0.0, 0.0),
        (s, 0.0, 0.0, s),
        (s, 0.0, s, 0.0),
        (s, s, 0.0, 0.0),
        (0.0, 1.0, 0.0, 0.0),
    ]
    rng = np.random.default_rng(7)
    for _ in range(20):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        quats.append(tuple(float(v) for v in q))  # type: ignore[arg-type]

    for q in quats:
        mujoco.mju_quat2Mat(mat, np.asarray(q, dtype=np.float64))
        expected = mat.reshape(3, 3).T @ world_g
        actual = quat_to_projected_gravity(q)
        assert np.allclose(actual, expected, atol=1e-12), f"Mismatch for quat={q}"

    # Spot-check upright, +90° pitch, and +90° roll signs.
    assert np.allclose(quat_to_projected_gravity((1.0, 0.0, 0.0, 0.0)), (0.0, 0.0, -1.0))
    assert np.allclose(quat_to_projected_gravity((s, 0.0, s, 0.0)), (1.0, 0.0, 0.0), atol=1e-12)
    assert np.allclose(quat_to_projected_gravity((s, s, 0.0, 0.0)), (0.0, -1.0, 0.0), atol=1e-12)


def test_observation_packing_order_dtype_and_tilt() -> None:
    est = StateEstimator(ema_alpha=1.0, max_tilt_rad=MAX_TILT_RAD)
    q_meas = tuple(DEFAULT_JOINT_ANGLES[i] + 0.1 * (i + 1) for i in range(NUM_JOINTS))
    dq_meas = tuple(-0.2 * (i + 1) for i in range(NUM_JOINTS))
    last_action = np.linspace(-0.5, 0.5, ACTION_DIM)
    cmd = (0.4, -0.1, 0.25)

    out = est.update(_sensor(joint_pos=q_meas, joint_vel=dq_meas), cmd, last_action)

    assert out.obs.shape == (OBS_DIM,)
    assert out.obs.dtype == np.float32
    assert np.allclose(out.obs[0:3], (0.1, -0.2, 0.3), atol=1e-6)
    assert np.allclose(out.obs[3:6], (0.0, 0.0, -1.0), atol=1e-6)
    assert np.allclose(out.obs[6:9], cmd, atol=1e-6)
    assert np.allclose(out.obs[9:21], np.asarray(q_meas) - np.asarray(DEFAULT_JOINT_ANGLES))
    assert np.allclose(out.obs[21:33], dq_meas, atol=1e-6)
    assert np.allclose(out.obs[33:45], last_action, atol=1e-6)
    assert out.tilt_rad == pytest.approx(0.0, abs=1e-9)
    assert out.is_fallen is False

    # 90° roll exceeds 1.05 rad (~60°) and triggers hysteresis latch.
    s = math.sqrt(0.5)
    fallen = est.update(_sensor(quat=(s, s, 0.0, 0.0)), cmd, last_action)
    assert fallen.tilt_rad == pytest.approx(math.pi / 2.0, abs=1e-9)
    assert fallen.is_fallen is True

    # Invalid velocity_cmd must not poison EMA or hysteresis state.
    with pytest.raises(ValueError, match="velocity_cmd"):
        est.update(_sensor(), (float("nan"), 0.0, 0.0), last_action)
    assert est.update(_sensor(quat=(1.0, 0.0, 0.0, 0.0)), cmd, last_action).is_fallen is True


def test_ema_smoothing_and_reset() -> None:
    est = StateEstimator(ema_alpha=0.5)
    zeros = np.zeros(ACTION_DIM)
    s1 = est.update(_sensor(gyro=(1.0, 0.0, 0.0), joint_vel=(2.0,) * NUM_JOINTS), (0, 0, 0), zeros)
    assert np.allclose(s1.gyro, (1.0, 0.0, 0.0))
    assert np.allclose(s1.joint_vel, 2.0)

    s2 = est.update(_sensor(gyro=(3.0, 0.0, 0.0), joint_vel=(6.0,) * NUM_JOINTS), (0, 0, 0), zeros)
    assert np.allclose(s2.gyro, (2.0, 0.0, 0.0))
    assert np.allclose(s2.joint_vel, 4.0)

    est.reset()
    s3 = est.update(_sensor(gyro=(3.0, 0.0, 0.0), joint_vel=(6.0,) * NUM_JOINTS), (0, 0, 0), zeros)
    assert np.allclose(s3.gyro, (3.0, 0.0, 0.0))
    assert np.allclose(s3.joint_vel, 6.0)


def test_estimator_validation() -> None:
    with pytest.raises(ValueError, match="ema_alpha"):
        StateEstimator(ema_alpha=0.0)
    with pytest.raises(ValueError, match="ema_alpha"):
        StateEstimator(ema_alpha=1.1)
    with pytest.raises(ValueError, match="max_tilt_rad"):
        StateEstimator(max_tilt_rad=0.0)
    with pytest.raises(ValueError, match="non-zero"):
        quat_to_projected_gravity((0.0, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="non-zero"):
        tilt_from_projected_gravity(np.zeros(3))

    est = StateEstimator()
    with pytest.raises(ValueError, match="last_action"):
        est.update(_sensor(), (0.0, 0.0, 0.0), np.zeros(11))
    with pytest.raises(ValueError, match="velocity_cmd"):
        est.update(_sensor(), (float("nan"), 0.0, 0.0), np.zeros(ACTION_DIM))


def test_estimator_does_not_import_mujoco() -> None:
    code = (
        "import sys; import robot_dog.estimator; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked into estimator'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

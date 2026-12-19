"""Tests for ProprioceptiveSensorSuite noise/frames and LatencyBuffer."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from robot_dog.assets import load_go2_model
from robot_dog.config import DEFAULT_JOINT_ANGLES, DEFAULT_KD, DEFAULT_KP, NUM_JOINTS
from robot_dog.sensors import LatencyBuffer, NoiseConfig, ProprioceptiveSensorSuite


def test_stationary_upright_go2_clean_sensor_reading() -> None:
    model, data = load_go2_model(scene=True)
    # Settle Go2 briefly with PD hold so it is stationary on the floor.
    qpos_adr = np.array(
        [int(model.jnt_qposadr[int(model.actuator_trnid[i, 0])]) for i in range(NUM_JOINTS)]
    )
    dof_adr = np.array(
        [int(model.jnt_dofadr[int(model.actuator_trnid[i, 0])]) for i in range(NUM_JOINTS)]
    )
    q_ref = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64)
    limits = np.array([float(model.actuator_ctrlrange[i, 1]) for i in range(NUM_JOINTS)])
    for _ in range(1500):
        tau = DEFAULT_KP * (q_ref - data.qpos[qpos_adr]) - DEFAULT_KD * data.qvel[dof_adr]
        data.ctrl[:] = np.clip(tau, -limits, limits)
        mujoco.mj_step(model, data)

    suite = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=False))
    reading = suite.read(data, seq=10, wall_time=1.5)

    assert reading.seq == 10
    assert reading.imu_quat[0] == pytest.approx(1.0, abs=0.02)
    assert np.allclose(reading.imu_gyro, (0.0, 0.0, 0.0), atol=0.05)

    # At rest on flat ground, proper accel in IMU local frame must equal -R^T * g (norm ~9.81).
    imu_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    rot = data.site_xmat[imu_id].reshape(3, 3)
    expected_accel = -(rot.T @ model.opt.gravity)
    assert np.allclose(reading.imu_accel, expected_accel, atol=0.05)
    assert np.linalg.norm(reading.imu_accel) == pytest.approx(9.81, abs=0.05)
    assert np.allclose(reading.joint_pos, data.qpos[qpos_adr], atol=1e-9)
    assert np.allclose(reading.joint_vel, data.qvel[dof_adr], atol=1e-9)


def test_freefall_accelerometer_reads_near_zero() -> None:
    model, data = load_go2_model(scene=True)
    data.qpos[2] = 1.5  # Suspended well above floor -> pure freefall.
    mujoco.mj_forward(model, data)
    suite = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=False))
    reading = suite.read(data, seq=0, wall_time=0.0)
    assert np.linalg.norm(reading.imu_accel) < 0.2


def test_noisy_sensors_are_deterministic_finite_and_unit_quat() -> None:
    model, data = load_go2_model(scene=True)
    s1 = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=True), seed=123)
    s2 = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=True), seed=123)

    r1 = s1.read(data, seq=0, wall_time=0.0)
    r2 = s2.read(data, seq=0, wall_time=0.0)
    assert r1 == r2

    # Collect multiple samples and verify non-zero spread and unit quaternion.
    gyros = []
    for i in range(1, 40):
        r = s1.read(data, seq=i, wall_time=float(i) * 0.002)
        qnorm = math.sqrt(sum(c * c for c in r.imu_quat))
        assert math.isclose(qnorm, 1.0, abs_tol=1e-6)
        gyros.append(r.imu_gyro)
    assert np.std(gyros, axis=0).min() > 0.005


def test_noise_config_validation() -> None:
    with pytest.raises(ValueError, match="gyro_std"):
        NoiseConfig(gyro_std=-0.1)
    with pytest.raises(ValueError, match="accel_std"):
        NoiseConfig(accel_std=float("inf"))
    with pytest.raises(ValueError, match="enabled"):
        NoiseConfig(enabled=1)  # type: ignore[arg-type]


def test_latency_buffer_delay_semantics() -> None:
    b0: LatencyBuffer[int] = LatencyBuffer(delay_steps=0)
    assert [b0.push_and_pop(x) for x in (10, 20, 30)] == [10, 20, 30]

    b1: LatencyBuffer[int] = LatencyBuffer(delay_steps=1)
    # Bootstrap emits oldest item (10), then exact 1-step lag thereafter.
    assert [b1.push_and_pop(x) for x in (10, 20, 30, 40)] == [10, 10, 20, 30]
    b1.reset()
    assert [b1.push_and_pop(x) for x in (99, 100)] == [99, 99]

    with pytest.raises(ValueError, match="delay_steps"):
        LatencyBuffer(delay_steps=-1)
    with pytest.raises(ValueError, match="delay_steps"):
        LatencyBuffer(delay_steps=True)  # type: ignore[arg-type]

"""Milestone 4 parity tests: MJX actuator torques, observation layout, and ONNX metadata."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

from robot_dog.actuators import ActuatorBank
from robot_dog.assets import load_go2_model
from robot_dog.config import ACTION_DIM, DEFAULT_JOINT_ANGLES, GO2_MJX_SCENE_XML, NUM_JOINTS
from robot_dog.estimator import StateEstimator
from robot_dog.mjx_align import build_obs_from_mjdata, configure_mjx_model
from robot_dog.policy import OnnxPolicy, export_mlp_to_onnx
from robot_dog.protocol import MotorCommand
from robot_dog.sensors import NoiseConfig, ProprioceptiveSensorSuite
from robot_dog.training_spec import TrainingSpec, validate_onnx_metadata


def test_mjx_pd_torques_match_actuator_bank_across_random_states() -> None:
    spec = TrainingSpec()
    model_mjx = mujoco.MjModel.from_xml_path(str(GO2_MJX_SCENE_XML))
    idx_map = configure_mjx_model(model_mjx, spec)
    data_mjx = mujoco.MjData(model_mjx)
    bank = ActuatorBank()

    rng = np.random.default_rng(123)
    q0 = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64)
    for step in range(20):
        q = q0 + rng.uniform(-0.8, 0.8, size=NUM_JOINTS)
        dq = rng.uniform(-6.0, 6.0, size=NUM_JOINTS)
        # Include large targets to exercise exact ±23.7 / ±45.43 Nm torque saturation.
        target = q0 + rng.uniform(-2.0, 2.0, size=NUM_JOINTS)

        data_mjx.qpos[2] = 0.3
        data_mjx.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        data_mjx.qpos[idx_map.qpos_adrs] = q
        data_mjx.qvel[idx_map.dof_adrs] = dq
        data_mjx.ctrl[idx_map.actuator_ids] = target
        mujoco.mj_forward(model_mjx, data_mjx)

        cmd = MotorCommand(
            seq=step,
            timestamp=float(step) * 0.02,
            target_pos=tuple(float(v) for v in target),
            kp=(spec.kp,) * NUM_JOINTS,
            kd=(spec.kd,) * NUM_JOINTS,
            torque_ff=(0.0,) * NUM_JOINTS,
            enable=True,
        )
        expected = bank.compute_torques(q, dq, cmd, watchdog_ok=True)
        actual = data_mjx.actuator_force[idx_map.actuator_ids]
        assert np.allclose(actual, expected, atol=1e-4), (
            f"Torque mismatch on sample {step}: max diff={np.max(np.abs(actual - expected)):.6f}"
        )


def test_build_obs_matches_state_estimator_across_random_poses() -> None:
    model, data = load_go2_model(scene=True)
    idx_map = configure_mjx_model(
        mujoco.MjModel.from_xml_path(str(GO2_MJX_SCENE_XML)), TrainingSpec()
    )
    # Build an index map directly on go2.xml so both paths inspect identical state.
    qpos_adrs = np.array(
        [int(model.jnt_qposadr[int(model.actuator_trnid[i, 0])]) for i in range(NUM_JOINTS)]
    )
    dof_adrs = np.array(
        [int(model.jnt_dofadr[int(model.actuator_trnid[i, 0])]) for i in range(NUM_JOINTS)]
    )
    imu_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    go2_map = type(idx_map)(
        base_body_id=idx_map.base_body_id,
        imu_site_id=imu_id,
        floor_geom_id=idx_map.floor_geom_id,
        foot_geom_ids=idx_map.foot_geom_ids,
        qpos_adrs=qpos_adrs,
        dof_adrs=dof_adrs,
        actuator_ids=np.arange(NUM_JOINTS, dtype=np.intp),
    )
    suite = ProprioceptiveSensorSuite(model, noise=NoiseConfig(enabled=False))
    estimator = StateEstimator(ema_alpha=1.0)

    rng = np.random.default_rng(7)
    q0 = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64)
    for step in range(20):
        quat = rng.normal(size=4)
        quat /= np.linalg.norm(quat)
        data.qpos[0:3] = (0.0, 0.0, 0.35)
        data.qpos[3:7] = quat
        data.qpos[qpos_adrs] = q0 + rng.uniform(-0.4, 0.4, size=NUM_JOINTS)
        data.qvel[0:6] = rng.uniform(-1.0, 1.0, size=6)
        data.qvel[dof_adrs] = rng.uniform(-3.0, 3.0, size=NUM_JOINTS)
        mujoco.mj_forward(model, data)

        cmd = tuple(float(v) for v in rng.uniform(-0.8, 0.8, size=3))
        last_action = rng.uniform(-1.0, 1.0, size=ACTION_DIM).astype(np.float32)

        obs_ref = build_obs_from_mjdata(model, data, go2_map, cmd, last_action)  # type: ignore[arg-type]
        sensor = suite.read(data, seq=step, wall_time=float(step) * 0.002)
        obs_sitl = estimator.update(sensor, cmd, last_action).obs  # type: ignore[arg-type]
        assert np.allclose(obs_ref, obs_sitl, atol=1e-5)


def test_onnx_metadata_roundtrip_and_mismatch_rejection(tmp_path: Path) -> None:
    spec = TrainingSpec()
    w = np.zeros((spec.obs_dim, spec.action_dim), dtype=np.float32)
    b = np.zeros((spec.action_dim,), dtype=np.float32)
    out = export_mlp_to_onnx(
        tmp_path / "meta.onnx",
        [(w, b)],
        metadata=spec.to_onnx_metadata(),
    )
    policy = OnnxPolicy(out)
    gains = validate_onnx_metadata(policy.metadata)
    assert gains["kp"] == pytest.approx(spec.kp)
    assert gains["kd"] == pytest.approx(spec.kd)

    bad_scale = dict(policy.metadata, action_scale="0.99")
    with pytest.raises(ValueError, match="action_scale"):
        validate_onnx_metadata(bad_scale)

    bad_joints = dict(policy.metadata, joint_names="bad,list")
    with pytest.raises(ValueError, match="joint_names"):
        validate_onnx_metadata(bad_joints)

    assert validate_onnx_metadata({}) == {}


def test_training_spec_does_not_import_mujoco_or_jax() -> None:
    code = (
        "import sys; import robot_dog.training_spec; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked'; "
        "assert 'jax' not in sys.modules, 'jax leaked'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

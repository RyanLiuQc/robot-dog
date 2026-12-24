"""Milestone 7 tests: SkillSupervisor FSM, TargetSmoother, recovery contract, and dual policy."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robot_dog.benchmark import RecoveryScenarioSpec, evaluate_recovery_benchmark
from robot_dog.config import (
    ACTION_DIM,
    DEFAULT_JOINT_ANGLES,
    NUM_JOINTS,
    OBS_DIM,
    RECOVERY_ACTION_SCALE,
    ZmqEndpoints,
)
from robot_dog.controller import ControllerConfig, OnboardController
from robot_dog.policy import OnnxPolicy, action_to_target_pos, export_mlp_to_onnx
from robot_dog.protocol import SensorState
from robot_dog.supervisor import SkillState, SkillSupervisor, SupervisorConfig, TargetSmoother
from robot_dog.training_spec import TrainingSpec, validate_onnx_metadata

REPO_ROOT = Path(__file__).resolve().parents[1]
RECOVERY_ENV_PATH = REPO_ROOT / "training" / "go2_recovery_env.py"


def _make_sensor(
    seq: int,
    *,
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    gyro: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> SensorState:
    t = float(seq) * 0.002
    return SensorState(
        seq=seq,
        sim_time=t,
        wall_time=t,
        imu_quat=quat,
        imu_gyro=gyro,
        imu_accel=(0.0, 0.0, 9.81),
        joint_pos=DEFAULT_JOINT_ANGLES,
        joint_vel=(0.0,) * NUM_JOINTS,
    )


def _export_const_policy(path: Path, spec: TrainingSpec, value: float) -> Path:
    in_dim = spec.obs_dim
    w = np.zeros((in_dim, ACTION_DIM), dtype=np.float32)
    b = np.full((ACTION_DIM,), value, dtype=np.float32)
    return export_mlp_to_onnx(
        path,
        [(w, b)],
        activation="tanh",
        output_activation="none",
        metadata=spec.to_onnx_metadata(),
    )


def test_skill_supervisor_fsm_transitions_hysteresis_timeout_and_estop() -> None:
    cfg = SupervisorConfig(
        has_recovery_policy=True,
        fall_tilt_rad=1.05,
        upright_tilt_rad=0.40,
        max_settle_gyro=1.5,
        recover_hold_ticks=3,
        max_recovery_s=2.0,
    )
    fsm = SkillSupervisor(cfg)
    assert fsm.state == SkillState.IDLE

    # Active command -> TROT
    s, sw = fsm.update(
        now=0.1, tilt_rad=0.1, gyro_norm=0.1, is_fallen=False,
        cmd_vel=(0.5, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.TROT, False)

    # Fall -> RECOVER (policy switched)
    s, sw = fsm.update(
        now=0.2, tilt_rad=1.4, gyro_norm=0.5, is_fallen=True,
        cmd_vel=(0.5, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.RECOVER, True)
    assert fsm.recovery_attempts == 1

    # Upright but spinning too fast -> stay in RECOVER
    s, sw = fsm.update(
        now=0.3, tilt_rad=0.1, gyro_norm=2.0, is_fallen=False,
        cmd_vel=(0.5, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.RECOVER, False)

    # Hold upright + settled for 3 ticks -> TROT
    for i in range(2):
        s, sw = fsm.update(
            now=0.4 + i * 0.01, tilt_rad=0.1, gyro_norm=0.2, is_fallen=False,
            cmd_vel=(0.5, 0.0, 0.0), emergency_stop=False,
        )
        assert (s, sw) == (SkillState.RECOVER, False)
    s, sw = fsm.update(
        now=0.42, tilt_rad=0.1, gyro_norm=0.2, is_fallen=False,
        cmd_vel=(0.5, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.TROT, True)
    assert fsm.recovery_successes == 1

    # Fall again and exceed max_recovery_s -> latched ESTOP
    fsm.update(
        now=1.0, tilt_rad=1.5, gyro_norm=0.1, is_fallen=True,
        cmd_vel=(0.0, 0.0, 0.0), emergency_stop=False,
    )
    assert fsm.state == SkillState.RECOVER
    s, sw = fsm.update(
        now=3.5, tilt_rad=1.5, gyro_norm=0.1, is_fallen=True,
        cmd_vel=(0.0, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.ESTOP, False)
    assert fsm.estop_latched is True

    fsm.clear_estop(now=3.6)
    assert fsm.state == SkillState.IDLE
    assert fsm.estop_latched is False

    # E-stop supremacy during RECOVER
    fsm.update(
        now=4.0, tilt_rad=1.5, gyro_norm=0.1, is_fallen=True,
        cmd_vel=(0.0, 0.0, 0.0), emergency_stop=False,
    )
    s, sw = fsm.update(
        now=4.1, tilt_rad=1.5, gyro_norm=0.1, is_fallen=True,
        cmd_vel=(0.0, 0.0, 0.0), emergency_stop=True,
    )
    assert (s, sw) == (SkillState.ESTOP, False)
    assert fsm.estop_latched is True


def test_skill_supervisor_v1_non_recovery_mode_compatibility() -> None:
    fsm = SkillSupervisor(SupervisorConfig(has_recovery_policy=False))
    s, sw = fsm.update(
        now=0.1, tilt_rad=1.5, gyro_norm=0.1, is_fallen=True,
        cmd_vel=(0.0, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.ESTOP, False)
    assert fsm.estop_latched is False

    # Non-latched tilt fault stays in ESTOP if tilt_rad is still above fall_tilt_rad.
    s, sw = fsm.update(
        now=0.15, tilt_rad=1.2, gyro_norm=0.0, is_fallen=False,
        cmd_vel=(0.0, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.ESTOP, False)

    # Non-latched tilt fault re-arms automatically once upright.
    s, sw = fsm.update(
        now=0.2, tilt_rad=0.1, gyro_norm=0.0, is_fallen=False,
        cmd_vel=(0.0, 0.0, 0.0), emergency_stop=False,
    )
    assert (s, sw) == (SkillState.IDLE, True)

    # reset(now=...) records a transition entry when leaving non-IDLE state.
    fsm.update(
        now=0.3, tilt_rad=0.1, gyro_norm=0.0, is_fallen=False,
        cmd_vel=(0.4, 0.0, 0.0), emergency_stop=False,
    )
    assert fsm.state == SkillState.TROT
    fsm.reset(now=0.4, reason="sensor_timeout")
    assert fsm.state == SkillState.IDLE
    assert fsm.transitions[-1].reason == "sensor_timeout"


def test_target_smoother_linear_blend_and_zero_ticks() -> None:
    smoother = TargetSmoother(handoff_ticks=4)
    start = (0.0,) * NUM_JOINTS
    end = (1.0,) * NUM_JOINTS
    smoother.start_blend(start, 20.0, 0.5)
    assert smoother.active is True

    outputs = [smoother.apply(end, 40.0, 1.5) for _ in range(4)]
    assert [round(o[0][0], 4) for o in outputs] == [0.25, 0.5, 0.75, 1.0]
    assert [round(o[1], 4) for o in outputs] == [25.0, 30.0, 35.0, 40.0]
    assert [round(o[2], 4) for o in outputs] == [0.75, 1.0, 1.25, 1.5]
    assert smoother.active is False

    instant = TargetSmoother(handoff_ticks=0)
    instant.start_blend(start, 20.0, 0.5)
    assert instant.active is False
    assert instant.apply(end, 40.0, 1.5) == (end, 40.0, 1.5)


def test_recovery_training_spec_and_policy_metadata_isolation(tmp_path: Path) -> None:
    rec_spec = TrainingSpec.recovery()
    assert rec_spec.skill == "recover"
    assert rec_spec.action_scale == pytest.approx(RECOVERY_ACTION_SCALE)

    trot_path = _export_const_policy(tmp_path / "trot.onnx", TrainingSpec.trotting(), 0.2)
    rec_path = _export_const_policy(tmp_path / "rec.onnx", rec_spec, 0.5)

    trot_pol = OnnxPolicy(trot_path)
    rec_pol = OnnxPolicy(rec_path)
    assert trot_pol.skill == "locomotion"
    assert rec_pol.skill == "recover"
    assert rec_pol.action_scale == pytest.approx(RECOVERY_ACTION_SCALE)

    # Mismatched skill rejection (including partial metadata with only 'skill')
    with pytest.raises(ValueError, match="expected_skill"):
        validate_onnx_metadata(trot_pol.metadata, expected_skill="recover")
    with pytest.raises(ValueError, match="expected_skill"):
        validate_onnx_metadata(rec_pol.metadata, expected_skill="locomotion")
    with pytest.raises(ValueError, match="expected_skill"):
        validate_onnx_metadata({"skill": "recover"}, expected_skill="locomotion")
    with pytest.raises(ValueError, match="ONNX skill"):
        validate_onnx_metadata({"skill": "bogus"}, expected_skill="locomotion")

    # action_to_target_pos applies recovery scale properly
    ones = np.ones(ACTION_DIM, dtype=np.float32)
    assert action_to_target_pos(ones, action_scale=rec_pol.action_scale)[0] == pytest.approx(
        DEFAULT_JOINT_ANGLES[0] + RECOVERY_ACTION_SCALE
    )

    # Controller refuses locomotion policy passed as recover_policy_path
    ep = ZmqEndpoints.from_ports(17555, 17556, 17557, 17558, 17559)
    with pytest.raises(ValueError, match="expected_skill"):
        OnboardController(
            ControllerConfig(policy_path=trot_path, recover_policy_path=trot_path, endpoints=ep)
        )


def test_controller_dual_policy_handoff_and_estop_supremacy(tmp_path: Path) -> None:
    trot_path = _export_const_policy(tmp_path / "trot.onnx", TrainingSpec.trotting(), 0.0)
    rec_path = _export_const_policy(tmp_path / "rec.onnx", TrainingSpec.recovery(), 1.0)
    ep = ZmqEndpoints.from_ports(17565, 17566, 17567, 17568, 17569)
    cfg = ControllerConfig(
        policy_path=trot_path,
        recover_policy_path=rec_path,
        endpoints=ep,
        recover_hold_ticks=3,
        handoff_duration_s=0.02,  # 10 ticks at 500 Hz
    )
    with OnboardController(cfg) as ctrl:
        # Upright start -> IDLE, target = DEFAULT_JOINT_ANGLES
        c0 = ctrl.process_sensor(_make_sensor(0), now=0.0)
        assert c0.enable is True
        assert ctrl.skill_state == SkillState.IDLE

        # Roll 90 deg -> RECOVER with motors ENABLED and blended target (no jump!)
        tilted = (0.70710678, 0.70710678, 0.0, 0.0)
        c1 = ctrl.process_sensor(_make_sensor(1, quat=tilted), now=0.002)
        assert c1.enable is True
        assert ctrl.skill_state == SkillState.RECOVER
        # First blend tick moves 1/10th toward recovery target (0.0 + RECOVERY_ACTION_SCALE*1.0).
        assert c1.target_pos[0] == pytest.approx(
            DEFAULT_JOINT_ANGLES[0] + 0.1 * RECOVERY_ACTION_SCALE, abs=1e-4
        )

        # Recover upright for hold ticks -> transitions back to IDLE
        for i in range(15):
            c_rec = ctrl.process_sensor(_make_sensor(2 + i), now=0.004 + i * 0.002)
        assert c_rec.enable is True
        assert ctrl.skill_state == SkillState.IDLE
        assert ctrl.build_metrics().recovery_successes == 1

        # Trigger fall again then assert manual e-stop overrides RECOVER immediately
        ctrl.process_sensor(_make_sensor(20, quat=tilted), now=0.04)
        assert ctrl.skill_state == SkillState.RECOVER
        ctrl._emergency_stop = True
        c_estop = ctrl.process_sensor(_make_sensor(21, quat=tilted), now=0.042)
        assert c_estop.enable is False
        assert ctrl.skill_state == SkillState.ESTOP


def test_controller_mid_blend_reswitch_uses_last_published_target(tmp_path: Path) -> None:
    trot_path = _export_const_policy(tmp_path / "trot.onnx", TrainingSpec.trotting(), 0.0)
    rec_path = _export_const_policy(tmp_path / "rec.onnx", TrainingSpec.recovery(), 1.0)
    ep = ZmqEndpoints.from_ports(17575, 17576, 17577, 17578, 17579)
    cfg = ControllerConfig(
        policy_path=trot_path,
        recover_policy_path=rec_path,
        endpoints=ep,
        recover_hold_ticks=2,
        handoff_duration_s=0.02,  # 10 ticks at 500 Hz
    )
    tilted = (0.70710678, 0.70710678, 0.0, 0.0)
    with OnboardController(cfg) as ctrl:
        ctrl.process_sensor(_make_sensor(0), now=0.0)
        # Enter RECOVER (10-tick blend from default toward default+0.85)
        c1 = ctrl.process_sensor(_make_sensor(1, quat=tilted), now=0.002)
        # Recover after 2 upright ticks -> enters IDLE mid-blend toward default
        ctrl.process_sensor(_make_sensor(2), now=0.004)
        c_back = ctrl.process_sensor(_make_sensor(3), now=0.006)
        assert ctrl.skill_state == SkillState.IDLE
        # Re-fall immediately on next tick (still mid-blend!); must blend smoothly from c_back.
        c_refall = ctrl.process_sensor(_make_sensor(4, quat=tilted), now=0.008)
        assert ctrl.skill_state == SkillState.RECOVER
        assert abs(c_refall.target_pos[0] - c_back.target_pos[0]) < 0.12
        assert c1.enable is True


def test_recovery_env_contracts_and_benchmark_smoke(tmp_path: Path) -> None:
    source = RECOVERY_ENV_PATH.read_text(encoding="utf-8")
    ast.parse(source, filename=str(RECOVERY_ENV_PATH))
    assert "TrainingSpec.recovery" in source
    assert "configure_mjx_model" in source
    assert "jax.lax.scan(_substep, state.pipeline_state, ctrl_seq)" in source
    assert "**state.info" in source
    assert "**state.metrics" in source
    assert "has_nan" in source

    trot_path = _export_const_policy(tmp_path / "trot.onnx", TrainingSpec.trotting(), 0.0)
    rec_path = _export_const_policy(tmp_path / "rec.onnx", TrainingSpec.recovery(), 0.0)
    report = evaluate_recovery_benchmark(
        trot_path,
        rec_path,
        seeds=1,
        scenarios=(RecoveryScenarioSpec(name="mini", roll_deg=95.0, episode_s=0.3),),
    )
    assert len(report.scenarios) == 1
    assert report.scenarios[0].trials == 1
    assert 0.0 <= report.scenarios[0].recovery_rate <= 1.0


def test_supervisor_and_controller_have_zero_mujoco_imports() -> None:
    code = (
        "import sys; "
        "import robot_dog.supervisor, robot_dog.controller, robot_dog.policy, "
        "robot_dog.training_spec; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked'; "
        "assert 'jax' not in sys.modules, 'jax leaked'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert OBS_DIM == 45

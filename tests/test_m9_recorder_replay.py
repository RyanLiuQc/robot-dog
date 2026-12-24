"""Milestone 9 tests: Flight Recorder, deterministic offline replay, and HTML/SVG scorecard."""

from __future__ import annotations

import gzip
import json
import math
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from robot_dog.config import ACTION_DIM, CONTROL_DT, DEFAULT_JOINT_ANGLES, NUM_JOINTS, ZmqEndpoints
from robot_dog.controller import ControllerConfig, OnboardController
from robot_dog.navigator import AutonomousNavigator, NavigatorConfig
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.policy import export_mlp_to_onnx
from robot_dog.protocol import (
    PerceptionFrame,
    SensorState,
    TelemetryFrame,
    VelocityCommand,
    ZmqPublisher,
)
from robot_dog.recorder import (
    BAG_VERSION,
    RecorderConfig,
    ZmqFlightRecorder,
    iter_bag_records,
    read_bag_header,
)
from robot_dog.replay import (
    replay_controller,
    replay_navigator,
    verify_controller_determinism,
    verify_navigator_determinism,
)
from robot_dog.scorecard import generate_mission_scorecard
from robot_dog.sensors import NoiseConfig
from robot_dog.training_spec import TrainingSpec


def _export_const_policy(path: Path, spec: TrainingSpec, value: float) -> Path:
    w = np.zeros((spec.obs_dim, ACTION_DIM), dtype=np.float32)
    b = np.full((ACTION_DIM,), value, dtype=np.float32)
    return export_mlp_to_onnx(
        path,
        [(w, b)],
        activation="tanh",
        output_activation="none",
        metadata=spec.to_onnx_metadata(),
    )


def _write_synthetic_bag(
    bag_path: Path,
    messages: list[tuple[str, float, bytes]],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    bag_path.parent.mkdir(parents=True, exist_ok=True)
    header = {
        "record_type": "header",
        "bag_version": BAG_VERSION,
        "created_wall_time": 100.0,
        "topics": sorted({t for t, _m, _b in messages}),
        "metadata": metadata or {},
    }
    with gzip.open(bag_path, "wt", encoding="utf-8") as fh:
        fh.write(json.dumps(header) + "\n")
        for topic, mono, raw in messages:
            fh.write(
                json.dumps(
                    {
                        "record_type": "msg",
                        "topic": topic,
                        "recv_mono": mono,
                        "recv_wall": 100.0 + mono,
                        "envelope": raw.decode("utf-8"),
                    }
                )
                + "\n"
            )
    return bag_path


def _make_sensor(
    seq: int,
    *,
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> SensorState:
    t = float(seq) * CONTROL_DT
    return SensorState(
        seq=seq,
        sim_time=t,
        wall_time=t,
        imu_quat=quat,
        imu_gyro=(0.0, 0.0, 0.0),
        imu_accel=(0.0, 0.0, 9.81),
        joint_pos=DEFAULT_JOINT_ANGLES,
        joint_vel=(0.0,) * NUM_JOINTS,
    )


def test_recorder_roundtrip_and_non_utf8_resilience(tmp_path: Path) -> None:
    bag = tmp_path / "unit.jsonl.gz"
    ep = ZmqEndpoints.from_ports(19555, 19556, 19557, 19558, 19559)
    cfg = RecorderConfig(
        output_path=bag,
        endpoints=ep,
        topics=("telemetry", "operator"),
        metadata={"tag": "unit-test"},
    )
    telem = TelemetryFrame(
        seq=0,
        sim_time=0.05,
        wall_time=10.0,
        base_height=0.25,
        base_linvel=(0.3, 0.0, 0.0),
        cmd_vx=0.4,
        cmd_vy=0.0,
        cmd_yaw_rate=0.0,
        joint_torques=(1.5,) * NUM_JOINTS,
        watchdog_tripped=False,
        active_friction=0.8,
    )
    op = VelocityCommand(seq=1, timestamp=0.1, vx=0.5, vy=0.0, yaw_rate=0.0)
    raw_bad = b"\xff\xfe\x00bad"

    with (
        ZmqPublisher(ep.telemetry_addr, bind=True) as t_pub,
        ZmqPublisher(ep.operator_addr, bind=True) as o_pub,
        ZmqFlightRecorder(cfg) as rec,
    ):
        time.sleep(0.08)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and rec.build_metrics().total_records < 2:
            t_pub.send(telem)
            o_pub.send(op)
            rec.poll_once(timeout_ms=20)
        # Also test non-UTF-8 raw bytes round-trip.
        rec._enqueue("operator", raw_bad)

    metrics = rec.build_metrics()
    assert metrics.dropped_records == 0
    assert metrics.malformed_utf8_records == 1
    assert read_bag_header(bag)["metadata"]["tag"] == "unit-test"
    records = list(iter_bag_records(bag))
    assert any(r.topic == "telemetry" and r.raw_bytes == telem.to_bytes() for r in records)
    assert any(r.topic == "operator" and r.raw_bytes == op.to_bytes() for r in records)
    assert any(r.topic == "operator" and r.raw_bytes == raw_bad for r in records)


def test_replay_controller_determinism_recovery_and_estop(tmp_path: Path) -> None:
    trot_path = _export_const_policy(tmp_path / "trot.onnx", TrainingSpec.trotting(), 0.0)
    rec_path = _export_const_policy(tmp_path / "rec.onnx", TrainingSpec.recovery(), 0.8)
    tilted = (0.70710678, 0.70710678, 0.0, 0.0)

    msgs: list[tuple[str, float, bytes]] = []
    # Navigator steers, then fall triggers RECOVER, upright returns to TROT, Operator e-stops.
    msgs.append(
        (
            "nav_cmd",
            0.0,
            VelocityCommand(seq=0, timestamp=0.0, vx=0.4, vy=0.0, yaw_rate=0.0).to_bytes(),
        )
    )
    msgs.append(("sensor", 0.002, _make_sensor(0).to_bytes()))
    msgs.append(("sensor", 0.004, _make_sensor(1, quat=tilted).to_bytes()))
    for i in range(12):
        msgs.append(("sensor", 0.006 + i * 0.002, _make_sensor(2 + i).to_bytes()))
    msgs.append(
        (
            "operator",
            0.030,
            VelocityCommand(
                seq=1, timestamp=0.03, vx=0.0, vy=0.0, yaw_rate=0.0, emergency_stop=True
            ).to_bytes(),
        )
    )
    msgs.append(("sensor", 0.032, _make_sensor(20).to_bytes()))
    bag = _write_synthetic_bag(tmp_path / "ctrl.jsonl.gz", msgs)

    r1 = replay_controller(
        bag, trot_path, recover_policy_path=rec_path, recover_hold_ticks=3, handoff_duration_s=0.02
    )
    r2 = replay_controller(
        bag, trot_path, recover_policy_path=rec_path, recover_hold_ticks=3, handoff_duration_s=0.02
    )
    assert verify_controller_determinism(r1, r2) == 0.0
    assert r1.recovery_attempts == 1
    assert r1.recovery_successes == 1
    assert r1.final_skill_state == "ESTOP"
    assert r1.replayed_motor_commands[-1].enable is False


def test_replay_navigator_determinism_and_scorecard_xss_safety(tmp_path: Path) -> None:
    inc = (2.0 * math.pi) / 36
    ranges = [8.0] * 36
    ranges[18] = 2.0  # Pillar straight ahead at x=2.0
    msgs: list[tuple[str, float, bytes]] = []
    for i in range(6):
        pf = PerceptionFrame(
            seq=i,
            sim_time=i * 0.066,
            wall_time=10.0 + i * 0.066,
            pose_xy=(0.2 * i, 0.0),
            pose_yaw=0.0,
            vel_xy=(0.2, 0.0),
            lidar_angle_min=-math.pi,
            lidar_angle_increment=inc,
            lidar_max_range=8.0,
            lidar_ranges=tuple(ranges),
        )
        msgs.append(("perception", i * 0.066, pf.to_bytes()))
        tf = TelemetryFrame(
            seq=i,
            sim_time=i * 0.066,
            wall_time=10.0 + i * 0.066,
            base_height=0.25,
            base_linvel=(0.3, 0.0, 0.0),
            cmd_vx=0.4,
            cmd_vy=0.0,
            cmd_yaw_rate=0.0,
            joint_torques=(5.0,) * NUM_JOINTS,
            watchdog_tripped=False,
            active_friction=0.8,
        )
        msgs.append(("telemetry", i * 0.066, tf.to_bytes()))

    bag = _write_synthetic_bag(
        tmp_path / "nav.jsonl.gz",
        msgs,
        metadata={"note": "<script>alert(1)</script>"},
    )
    n1 = replay_navigator(bag, waypoints=((5.0, 0.0),))
    n2 = replay_navigator(bag, waypoints=((5.0, 0.0),))
    assert verify_navigator_determinism(n1, n2) == 0.0
    assert len(n1.obstacle_points_xy) > 0

    html_out = tmp_path / "scorecard.html"
    summary = generate_mission_scorecard(
        bag,
        html_out,
        nav_replay=n1,
        nav_deterministic=True,
        goal_xy=(5.0, 0.0),
    )
    content = html_out.read_text(encoding="utf-8")
    assert "<svg" in content
    assert "<script>alert(1)</script>" not in content
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in content
    assert summary.peak_torque_nm == pytest.approx(5.0)
    assert summary.distance_traveled_m > 0.5


def _ctrl_worker(
    policy_path: str,
    ep: ZmqEndpoints,
    stop_ev: multiprocessing.synchronize.Event,  # type: ignore[name-defined]
) -> None:
    with OnboardController(ControllerConfig(policy_path=Path(policy_path), endpoints=ep)) as ctrl:
        ctrl.run(stop_event=stop_ev)


def _nav_worker(
    ep: ZmqEndpoints,
    stop_ev: multiprocessing.synchronize.Event,  # type: ignore[name-defined]
) -> None:
    with AutonomousNavigator(NavigatorConfig(endpoints=ep, waypoints=((5.0, 0.0),))) as nav:
        nav.run(stop_event=stop_ev)


def _rec_worker(
    bag_path: str,
    ep: ZmqEndpoints,
    stop_ev: multiprocessing.synchronize.Event,  # type: ignore[name-defined]
) -> None:
    with ZmqFlightRecorder(RecorderConfig(output_path=Path(bag_path), endpoints=ep)) as rec:
        rec.run(stop_event=stop_ev)


def test_five_process_sitl_record_and_deterministic_replay(tmp_path: Path) -> None:
    policy_path = _export_const_policy(tmp_path / "trot.onnx", TrainingSpec.trotting(), 0.0)
    bag_path = tmp_path / "e2e.jsonl.gz"
    ep = ZmqEndpoints.from_ports(19655, 19656, 19657, 19658, 19659)
    stop_ev = multiprocessing.Event()
    rec_proc = multiprocessing.Process(
        target=_rec_worker, args=(str(bag_path), ep, stop_ev), daemon=True
    )
    ctrl_proc = multiprocessing.Process(
        target=_ctrl_worker, args=(str(policy_path), ep, stop_ev), daemon=True
    )
    nav_proc = multiprocessing.Process(target=_nav_worker, args=(ep, stop_ev), daemon=True)
    plant_cfg = PlantConfig(
        endpoints=ep,
        terrain="obstacles",
        noise=NoiseConfig(enabled=False),
        realtime=False,
        headless=True,
    )
    try:
        rec_proc.start()
        time.sleep(0.08)
        ctrl_proc.start()
        nav_proc.start()
        with PlantServer(plant_cfg) as plant:
            for i in range(100):
                plant.step_once(now=i * CONTROL_DT)
                time.sleep(0.002)
    finally:
        stop_ev.set()
        for p in (nav_proc, ctrl_proc, rec_proc):
            p.join(timeout=3.0)
            if p.is_alive():
                p.terminate()

    assert bag_path.is_file()
    r1 = replay_controller(bag_path, policy_path)
    r2 = replay_controller(bag_path, policy_path)
    assert r1.sensor_frames > 10
    assert verify_controller_determinism(r1, r2) == 0.0

    html_out = tmp_path / "e2e_scorecard.html"
    generate_mission_scorecard(bag_path, html_out, ctrl_replay=r1, ctrl_deterministic=True)
    assert html_out.is_file()


def test_determinism_rejects_nan_and_gain_mismatch_and_null_metadata(tmp_path: Path) -> None:
    from dataclasses import replace

    from robot_dog.protocol import MotorCommand
    from robot_dog.replay import ControllerReplayResult, NavigatorReplayResult
    from robot_dog.scorecard import _svg_fsm_timeline
    from robot_dog.supervisor import SkillState, SkillTransition

    nan_cmd = MotorCommand(
        seq=0,
        timestamp=0.0,
        target_pos=DEFAULT_JOINT_ANGLES,
        kp=(35.0,) * NUM_JOINTS,
        kd=(0.5,) * NUM_JOINTS,
        torque_ff=(0.0,) * NUM_JOINTS,
        enable=True,
    )
    # Bypass __post_init__ to inject NaN like a corrupted replay object.
    object.__setattr__(nan_cmd, "target_pos", (float("nan"),) * NUM_JOINTS)
    ok_cmd = MotorCommand(
        seq=0,
        timestamp=0.0,
        target_pos=DEFAULT_JOINT_ANGLES,
        kp=(35.0,) * NUM_JOINTS,
        kd=(0.5,) * NUM_JOINTS,
        torque_ff=(0.0,) * NUM_JOINTS,
        enable=True,
    )
    kp_diff_cmd = replace(ok_cmd, kp=(40.0,) * NUM_JOINTS)

    def _c_res(cmd: MotorCommand) -> ControllerReplayResult:
        return ControllerReplayResult(
            bag_path="b",
            policy_path="p",
            sensor_frames=1,
            replayed_motor_commands=(cmd,),
            recorded_motor_frames=0,
            aligned_comparisons=0,
            max_target_diff_rad=None,
            enable_mismatch_count=0,
            skill_transitions=(
                SkillTransition(
                    timestamp=15.0,
                    from_state=SkillState.TROT,
                    to_state=SkillState.ESTOP,
                    reason="test",
                ),
            ),
            final_skill_state="ESTOP",
            recovery_attempts=0,
            recovery_successes=0,
        )

    with pytest.raises(ValueError, match="Non-finite"):
        verify_controller_determinism(_c_res(nan_cmd), _c_res(ok_cmd))
    assert verify_controller_determinism(_c_res(ok_cmd), _c_res(kp_diff_cmd)) == pytest.approx(5.0)

    # FSM timeline anchored at t_origin=10.0 keeps initial TROT segment (10.0 -> 15.0s).
    svg = _svg_fsm_timeline(_c_res(ok_cmd), duration_s=10.0, t_origin=10.0)
    assert "TROT (0.00s–5.00s)" in svg

    # Navigator determinism rejects NaN velocity.
    bad_vel = VelocityCommand(seq=0, timestamp=0.0, vx=0.0, vy=0.0, yaw_rate=0.0)
    object.__setattr__(bad_vel, "vx", float("nan"))
    good_vel = VelocityCommand(seq=0, timestamp=0.0, vx=0.0, vy=0.0, yaw_rate=0.0)
    nr_bad = NavigatorReplayResult("b", 1, (bad_vel,), 0, 0, None, False, 0, (), (), 0.0, 0.0)
    nr_ok = NavigatorReplayResult("b", 1, (good_vel,), 0, 0, None, False, 0, (), (), 0.0, 0.0)
    with pytest.raises(ValueError, match="Non-finite"):
        verify_navigator_determinism(nr_bad, nr_ok)

    # Header with "metadata": null must not crash generate_mission_scorecard.
    bag = tmp_path / "null_meta.jsonl.gz"
    with gzip.open(bag, "wt", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "record_type": "header",
                    "bag_version": BAG_VERSION,
                    "created_wall_time": 1.0,
                    "topics": [],
                    "metadata": None,
                }
            )
            + "\n"
        )
    generate_mission_scorecard(bag, tmp_path / "null_meta.html")


def test_recorder_replay_scorecard_have_zero_mujoco_imports() -> None:
    code = (
        "import sys; "
        "import robot_dog.recorder, robot_dog.replay, robot_dog.scorecard; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked'; "
        "assert 'jax' not in sys.modules, 'jax leaked'; "
        "assert 'matplotlib' not in sys.modules, 'matplotlib leaked'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

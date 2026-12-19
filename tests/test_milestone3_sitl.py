"""Milestone 3 tests: OnboardController safety, isolation, and real 2-process SITL."""

from __future__ import annotations

import math
import multiprocessing
import socket
import subprocess
import sys
import time
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path

import zmq

from robot_dog.config import CONTROL_DT, DEFAULT_JOINT_ANGLES, NUM_JOINTS, ZmqEndpoints
from robot_dog.controller import ControllerConfig, ControllerMetrics, OnboardController
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.policy import export_standing_onnx
from robot_dog.protocol import (
    SensorState,
    TelemetryFrame,
    VelocityCommand,
    ZmqPublisher,
    ZmqSubscriber,
)
from robot_dog.sensors import NoiseConfig


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _ephemeral_endpoints() -> ZmqEndpoints:
    return ZmqEndpoints.from_ports(
        _free_port(), _free_port(), _free_port(), _free_port(), _free_port()
    )


def _sensor(
    seq: int,
    *,
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> SensorState:
    return SensorState(
        seq=seq,
        sim_time=seq * CONTROL_DT,
        wall_time=10.0 + seq * CONTROL_DT,
        imu_quat=quat,
        imu_gyro=(0.0, 0.0, 0.0),
        imu_accel=(0.0, 0.0, 9.81),
        joint_pos=DEFAULT_JOINT_ANGLES,
        joint_vel=(0.0,) * NUM_JOINTS,
    )


def _controller_worker(
    policy_path: str,
    endpoints: ZmqEndpoints,
    stop_event: MpEvent,
    out_queue: multiprocessing.Queue[ControllerMetrics],
) -> None:
    cfg = ControllerConfig(policy_path=Path(policy_path), endpoints=endpoints, kp=40.0, kd=1.0)
    with OnboardController(cfg) as ctrl:
        metrics = ctrl.run(stop_event=stop_event)
    out_queue.put(metrics)


def test_controller_stack_never_imports_mujoco() -> None:
    code = (
        "import sys; "
        "import robot_dog.estimator, robot_dog.policy, robot_dog.controller; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked into controller stack'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_controller_decimation_tilt_estop_and_stale_operator(tmp_path: Path) -> None:
    policy_path = export_standing_onnx(tmp_path / "stand.onnx", hidden_dims=(32, 32))
    ep = _ephemeral_endpoints()
    cfg = ControllerConfig(policy_path=policy_path, endpoints=ep, policy_decimation=10)

    with (
        ZmqPublisher(ep.operator_addr, bind=True) as vel_pub,
        OnboardController(cfg) as ctrl,
    ):
        time.sleep(0.05)

        # 30 control ticks at decimation=10 -> exactly 3 ONNX inferences (ticks 0, 10, 20).
        t = 0.0
        for seq in range(30):
            cmd = ctrl.process_sensor(_sensor(seq), now=t)
            assert cmd.enable is True
            t += CONTROL_DT
        assert ctrl.control_ticks == 30
        assert ctrl.policy_ticks == 3
        assert ctrl.safety_cutoffs == 0

        # Excessive tilt (90° roll) immediately disables motors.
        s = math.sqrt(0.5)
        fallen_cmd = ctrl.process_sensor(_sensor(30, quat=(s, s, 0.0, 0.0)), now=t)
        assert fallen_cmd.enable is False
        assert ctrl.safety_cutoffs == 1
        t += CONTROL_DT

        # Upright hysteresis: must hold upright for recovery_hold_ticks (10) before re-arming.
        for i in range(9):
            still_fallen = ctrl.process_sensor(_sensor(31 + i), now=t)
            assert still_fallen.enable is False
            t += CONTROL_DT
        recovered = ctrl.process_sensor(_sensor(40), now=t)
        assert recovered.enable is True
        # Recovery forces an immediate policy inference even if tick % decimation != 0.
        assert ctrl.policy_ticks == 4
        t += CONTROL_DT

        # Momentary emergency_stop=True latches even if a normal packet follows in the queue.
        vel_pub.send(
            VelocityCommand(seq=1, timestamp=t, vx=0.5, vy=0.0, yaw_rate=0.0, emergency_stop=True)
        )
        vel_pub.send(
            VelocityCommand(seq=2, timestamp=t, vx=0.5, vy=0.0, yaw_rate=0.0, emergency_stop=False)
        )
        time.sleep(0.03)
        estop_cmd = ctrl.process_sensor(_sensor(41), now=t)
        assert estop_cmd.enable is False
        assert ctrl.emergency_stop_latched is True
        assert ctrl.safety_cutoffs == 2

        # Advancing past operator_timeout_s zeros velocity while keeping e-stop latched.
        t += 1.0
        still_stopped = ctrl.process_sensor(_sensor(42), now=t)
        assert still_stopped.enable is False

        # Replayed/restarted emergency_stop=False cannot clear latched e-stop.
        vel_pub.send(
            VelocityCommand(seq=0, timestamp=t, vx=0.0, vy=0.0, yaw_rate=0.0, emergency_stop=False)
        )
        time.sleep(0.03)
        assert ctrl.process_sensor(_sensor(43), now=t).enable is False

        # Explicit clear_emergency_stop() re-arms and forces fresh policy tick.
        ctrl.clear_emergency_stop()
        rearmed = ctrl.process_sensor(_sensor(44), now=t)
        assert rearmed.enable is True
        assert ctrl.policy_ticks == 5


def test_controller_survives_malformed_packets(tmp_path: Path) -> None:
    policy_path = export_standing_onnx(tmp_path / "stand.onnx", hidden_dims=(32, 32))
    ep = _ephemeral_endpoints()
    ctx = zmq.Context()
    sensor_pub = ctx.socket(zmq.PUB)
    vel_pub = ctx.socket(zmq.PUB)
    sensor_pub.setsockopt(zmq.LINGER, 0)
    vel_pub.setsockopt(zmq.LINGER, 0)
    sensor_pub.bind(ep.sensor_addr)
    vel_pub.bind(ep.operator_addr)
    try:
        cfg = ControllerConfig(policy_path=policy_path, endpoints=ep)
        with OnboardController(cfg) as ctrl:
            time.sleep(0.05)
            vel_pub.send(b"{bad velocity json")
            sensor_pub.send(b"{bad sensor json")
            time.sleep(0.03)

            ctrl.step_once(timeout_ms=20, now=0.0)
            ctrl.process_sensor(_sensor(0), now=0.01)

            assert ctrl.dropped_sensor_packets >= 1
            assert ctrl.dropped_velocity_packets >= 1

            # Malformed flood past sensor_timeout_s must still trip sensor timeout limp-mode.
            sensor_pub.send(b"{still corrupt")
            time.sleep(0.03)
            timeout_cmd = ctrl.step_once(timeout_ms=20, now=1.0)
            assert timeout_cmd is not None
            assert timeout_cmd.enable is False
    finally:
        sensor_pub.close(linger=0)
        vel_pub.close(linger=0)
        ctx.term()


def test_two_process_sitl_stand_kill_watchdog_and_restart(tmp_path: Path) -> None:
    policy_path = export_standing_onnx(tmp_path / "stand.onnx", hidden_dims=(64, 64))
    ep = _ephemeral_endpoints()

    stop1 = multiprocessing.Event()
    q1: multiprocessing.Queue[ControllerMetrics] = multiprocessing.Queue()
    p1 = multiprocessing.Process(
        target=_controller_worker, args=(str(policy_path), ep, stop1, q1), daemon=True
    )
    p1.start()

    config = PlantConfig(
        endpoints=ep,
        noise=NoiseConfig(enabled=False),
        realtime=False,
        headless=True,
    )
    stop2 = multiprocessing.Event()
    q2: multiprocessing.Queue[ControllerMetrics] = multiprocessing.Queue()
    p2: multiprocessing.Process | None = None
    try:
        with (
            PlantServer(config) as plant,
            ZmqSubscriber(ep.telemetry_addr, bind=False, conflate=True) as telem_sub,
        ):
            # Phase 1: Wait past ZMQ slow-joiner, then stand via real ONNX Controller process.
            t = 0.0
            for _ in range(100):
                plant.step_once(now=t)
                t += CONTROL_DT
                if plant.watchdog.check(t):
                    break
                time.sleep(0.005)
            assert plant.watchdog.check(t) is True

            last_stand: TelemetryFrame | None = None
            for _ in range(250):
                _, telem = plant.step_once(now=t)
                t += CONTROL_DT
                if telem is not None:
                    last_stand = telem
                time.sleep(0.002)

            assert last_stand is not None
            assert last_stand.base_height > 0.21
            assert last_stand.watchdog_tripped is False
            assert telem_sub.recv_bytes(timeout_ms=100) is not None

            # Phase 2: Terminate Controller OS process -> watchdog trips and Go2 collapses.
            stop1.set()
            p1.terminate()
            p1.join(timeout=2.0)

            last_limp: TelemetryFrame | None = None
            for _ in range(200):
                _, telem = plant.step_once(now=t)
                t += CONTROL_DT
                if telem is not None:
                    last_limp = telem

            assert plant.watchdog.trip_count >= 1
            assert last_limp is not None
            assert last_limp.watchdog_tripped is True
            assert all(tau == 0.0 for tau in last_limp.joint_torques)
            assert last_limp.base_height < 0.16

            # Phase 3: Restart a brand-new Controller process (seq=0); Plant accepts it.
            p2 = multiprocessing.Process(
                target=_controller_worker, args=(str(policy_path), ep, stop2, q2), daemon=True
            )
            p2.start()
            recovered = False
            for _ in range(150):
                plant.step_once(now=t)
                t += CONTROL_DT
                if plant.watchdog.check(t):
                    recovered = True
                    break
                time.sleep(0.005)
            assert recovered is True
    finally:
        stop1.set()
        stop2.set()
        if p2 is not None:
            p2.join(timeout=2.0)
        for proc in (p1, p2):
            if proc is not None and proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)

    assert p1.exitcode is not None
    m2 = q2.get(timeout=2.0)
    assert m2.control_ticks >= 1
    assert m2.policy_ticks >= 1

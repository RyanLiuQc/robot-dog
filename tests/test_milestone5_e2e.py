"""Real 3-process end-to-end SITL integration test (Plant + Controller + Operator)."""

from __future__ import annotations

import multiprocessing
import queue
import socket
import time
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path

import pytest

from robot_dog.config import CONTROL_DT, ZmqEndpoints
from robot_dog.controller import ControllerConfig, OnboardController
from robot_dog.operator import OperatorConfig, OperatorConsole
from robot_dog.policy import export_standing_onnx
from robot_dog.protocol import TelemetryFrame
from robot_dog.sensors import NoiseConfig


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _controller_worker(
    policy_path: str,
    endpoints: ZmqEndpoints,
    stop_event: MpEvent,
) -> None:
    cfg = ControllerConfig(policy_path=Path(policy_path), endpoints=endpoints, kp=40.0, kd=1.0)
    with OnboardController(cfg) as ctrl:
        ctrl.run(stop_event=stop_event)


def _operator_worker(
    endpoints: ZmqEndpoints,
    stop_event: MpEvent,
    phase_queue: multiprocessing.Queue[str],
    out_queue: multiprocessing.Queue[dict[str, float | bool | None]],
) -> None:
    summary: dict[str, float | bool | None] = {
        "saw_ice": False,
        "max_abs_vy": 0.0,
        "watchdog_ok_active": False,
        "estop_zero_torques": False,
        "estop_height": None,
    }
    with OperatorConsole(OperatorConfig(endpoints=endpoints)) as ops:
        while not stop_event.is_set():
            try:
                cmd = phase_queue.get_nowait()
            except queue.Empty:
                cmd = ""
            if cmd == "steer_ice_shove":
                ops.set_velocity(0.4, 0.0, 0.0)
                ops.set_friction_scale(0.20)
                ops.trigger_shove((0.0, 100.0, 0.0))
            elif cmd == "estop":
                ops.handle_key(" ")

            _, telem = ops.step_once()
            if isinstance(telem, TelemetryFrame):
                if abs(telem.active_friction - 0.16) < 1e-3:
                    summary["saw_ice"] = True
                if not telem.watchdog_tripped:
                    summary["watchdog_ok_active"] = True
                vy = abs(telem.base_linvel[1])
                if vy > float(summary["max_abs_vy"] or 0.0):
                    summary["max_abs_vy"] = vy
                if ops.state.emergency_stop:
                    if all(t == 0.0 for t in telem.joint_torques) and not telem.watchdog_tripped:
                        summary["estop_zero_torques"] = True
                    summary["estop_height"] = telem.base_height
            time.sleep(0.02)
    out_queue.put(summary)


def test_three_process_sitl_steering_ice_shove_and_estop(tmp_path: Path) -> None:
    # Keep PlantServer import local so spawned Controller/Operator children never import mujoco.
    from robot_dog.plant import PlantConfig, PlantServer

    policy_path = export_standing_onnx(tmp_path / "stand.onnx", hidden_dims=(32, 32))
    ep = ZmqEndpoints.from_ports(
        _free_port(), _free_port(), _free_port(), _free_port(), _free_port()
    )

    stop_event = multiprocessing.Event()
    phase_queue: multiprocessing.Queue[str] = multiprocessing.Queue()
    out_queue: multiprocessing.Queue[dict[str, float | bool | None]] = multiprocessing.Queue()

    ctrl_proc = multiprocessing.Process(
        target=_controller_worker, args=(str(policy_path), ep, stop_event), daemon=True
    )
    ops_proc = multiprocessing.Process(
        target=_operator_worker, args=(ep, stop_event, phase_queue, out_queue), daemon=True
    )

    plant_cfg = PlantConfig(
        endpoints=ep,
        noise=NoiseConfig(enabled=False),
        realtime=False,
        headless=True,
    )
    try:
        ctrl_proc.start()
        ops_proc.start()
        with PlantServer(plant_cfg) as plant:
            t = 0.0
            # Wait up to 5s wall time for spawned workers to connect and energize Plant.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                plant.step_once(now=t)
                t += CONTROL_DT
                if plant.watchdog.check(t):
                    break
                time.sleep(0.005)
            assert plant.watchdog.check(t) is True

            for _ in range(100):
                plant.step_once(now=t)
                t += CONTROL_DT
                time.sleep(0.002)

            phase_queue.put("steer_ice_shove")
            for _ in range(150):
                plant.step_once(now=t)
                t += CONTROL_DT
                time.sleep(0.002)

            assert plant.friction.active_friction == pytest.approx(0.8 * 0.20)
            assert ctrl_proc.is_alive()

            # Trigger e-stop from Operator -> Controller disables motors (NOT watchdog trip).
            phase_queue.put("estop")
            for _ in range(250):
                plant.step_once(now=t)
                t += CONTROL_DT
                time.sleep(0.002)

            assert ctrl_proc.is_alive()
            assert ops_proc.is_alive()
    finally:
        stop_event.set()
        ops_proc.join(timeout=2.0)
        ctrl_proc.join(timeout=2.0)
        for proc in (ops_proc, ctrl_proc):
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=1.0)

    assert ops_proc.exitcode == 0
    assert ctrl_proc.exitcode == 0
    summary = out_queue.get(timeout=2.0)
    assert summary["watchdog_ok_active"] is True
    assert summary["saw_ice"] is True
    assert float(summary["max_abs_vy"] or 0.0) > 0.1
    assert summary["estop_zero_torques"] is True
    assert summary["estop_height"] is not None
    assert float(summary["estop_height"]) < 0.16

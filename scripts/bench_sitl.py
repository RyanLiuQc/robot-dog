"""Real 2-process SITL benchmark: MuJoCo Plant + ONNX OnboardController over ZeroMQ."""

from __future__ import annotations

import multiprocessing
import queue
import socket
import tempfile
import time
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path

from robot_dog.config import CONTROL_DT, ZmqEndpoints
from robot_dog.controller import ControllerConfig, ControllerMetrics, OnboardController
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.policy import export_standing_onnx


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _controller_worker(
    policy_path: str,
    endpoints: ZmqEndpoints,
    stop_event: MpEvent,
    out_queue: multiprocessing.Queue[ControllerMetrics],
) -> None:
    cfg = ControllerConfig(
        policy_path=Path(policy_path),
        endpoints=endpoints,
        kp=40.0,
        kd=1.0,
    )
    with OnboardController(cfg) as ctrl:
        metrics = ctrl.run(stop_event=stop_event)
    out_queue.put(metrics)


def main() -> None:
    endpoints = ZmqEndpoints.from_ports(
        _free_port(), _free_port(), _free_port(), _free_port(), _free_port()
    )
    active_ticks = 500  # 1.0 s @ 500 Hz -> 50 ONNX inferences @ 50 Hz
    stall_ticks = 60  # 0.12 s after controller killed -> watchdog cutoff check

    with tempfile.TemporaryDirectory() as tmp_dir:
        policy_path = export_standing_onnx(Path(tmp_dir) / "bench_policy.onnx")
        stop_event = multiprocessing.Event()
        ctrl_queue: multiprocessing.Queue[ControllerMetrics] = multiprocessing.Queue()

        ctrl_proc = multiprocessing.Process(
            target=_controller_worker,
            args=(str(policy_path), endpoints, stop_event, ctrl_queue),
            daemon=True,
        )
        ctrl_proc.start()

        config = PlantConfig(
            endpoints=endpoints,
            terrain="flat",
            realtime=False,
            headless=True,
        )
        try:
            with PlantServer(config) as plant:
                # Wait until spawned ONNX controller completes startup and connects.
                deadline = time.monotonic() + 10.0
                synced = False
                while time.monotonic() < deadline:
                    plant.step_once()
                    if plant.watchdog.check(time.monotonic()):
                        synced = True
                        break
                    time.sleep(0.005)
                if not synced:
                    raise SystemExit("Benchmark FAILED: controller did not connect within 10s")
                trips_before_active = plant.watchdog.trip_count

                next_deadline = time.monotonic()
                for _ in range(active_ticks):
                    plant.step_once()
                    next_deadline += CONTROL_DT
                    remaining = next_deadline - time.monotonic()
                    if remaining > 0.0:
                        time.sleep(remaining)
                    elif remaining < -0.05:
                        next_deadline = time.monotonic()

                trips_during_active = plant.watchdog.trip_count - trips_before_active

                # Request clean metrics snapshot before simulating crash via stall.
                stop_event.set()
                ctrl_proc.join(timeout=2.0)
                if ctrl_proc.is_alive():
                    ctrl_proc.terminate()
                    ctrl_proc.join(timeout=1.0)

                # Continue stepping Plant with dead controller to measure real watchdog cutoff.
                for _ in range(stall_ticks):
                    plant.step_once()
                    next_deadline += CONTROL_DT
                    remaining = next_deadline - time.monotonic()
                    if remaining > 0.0:
                        time.sleep(remaining)
                    elif remaining < -0.05:
                        next_deadline = time.monotonic()

                p_metrics = plant.build_metrics()
        finally:
            stop_event.set()
            if ctrl_proc.is_alive():
                ctrl_proc.terminate()
                ctrl_proc.join(timeout=1.0)

    try:
        c_metrics: ControllerMetrics | None = ctrl_queue.get(timeout=2.0)
    except queue.Empty:
        c_metrics = None
    cutoff_str = (
        "n/a"
        if p_metrics.last_watchdog_cutoff_ms is None
        else f"{p_metrics.last_watchdog_cutoff_ms:.2f} ms"
    )
    print("=== Milestone 3 2-Process SITL + ONNX Benchmark (500 Hz / 50 Hz) ===")
    print(f"Plant ticks / sim time    : {p_metrics.ticks} ({p_metrics.sim_time_s:.2f} s)")
    print(f"Plant compute mean/P95/P99: {p_metrics.mean_tick_ms:.3f} / "
          f"{p_metrics.p95_tick_ms:.3f} / {p_metrics.p99_tick_ms:.3f} ms")
    print(f"Plant missed deadline     : {p_metrics.missed_deadline_rate * 100:.2f}%")
    if c_metrics is not None:
        print(f"Ctrl ticks / Policy ticks : {c_metrics.control_ticks} / {c_metrics.policy_ticks}")
        print(f"Ctrl compute mean / P99   : {c_metrics.control_tick_mean_ms:.3f} / "
              f"{c_metrics.control_tick_p99_ms:.3f} ms")
        print(f"ONNX 45->128->128->12 CPU : mean={c_metrics.onnx_mean_ms:.3f} ms | "
              f"P95={c_metrics.onnx_p95_ms:.3f} ms | P99={c_metrics.onnx_p99_ms:.3f} ms")
        print(f"Safety cutoffs / drops    : {c_metrics.safety_cutoffs} / "
              f"({c_metrics.dropped_sensor_packets}, {c_metrics.dropped_velocity_packets})")
    else:
        print("Controller metrics        : n/a")
    print(f"Torque saturation         : {p_metrics.torque_saturation_rate * 100:.2f}%")
    print(f"Watchdog trips (act/tot)  : {trips_during_active} / {p_metrics.watchdog_trips}")
    print(f"Watchdog cutoff           : {cutoff_str}")

    if ctrl_proc.exitcode != 0:
        raise SystemExit(f"Benchmark FAILED: controller exitcode={ctrl_proc.exitcode}")
    if trips_during_active != 0:
        raise SystemExit(
            f"Benchmark FAILED: {trips_during_active} spurious watchdog trips while active"
        )
    if p_metrics.watchdog_trips <= trips_before_active:
        raise SystemExit("Benchmark FAILED: watchdog did not trip after controller stopped")
    if c_metrics is None or c_metrics.policy_ticks < 10:
        raise SystemExit("Benchmark FAILED: insufficient ONNX policy ticks executed")


if __name__ == "__main__":
    main()

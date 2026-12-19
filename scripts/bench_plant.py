"""Headless 500 Hz SITL latency & watchdog benchmark for PlantServer over ZeroMQ."""

from __future__ import annotations

import socket
import threading
import time

import numpy as np

from robot_dog.config import DEFAULT_JOINT_ANGLES, NUM_JOINTS, ZmqEndpoints
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.protocol import MotorCommand, SensorState, ZmqPublisher, ZmqSubscriber


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def main() -> None:
    endpoints = ZmqEndpoints.from_ports(
        _free_port(),
        _free_port(),
        _free_port(),
        _free_port(),
        _free_port(),
    )
    active_ticks = 500  # 1.0 s active 500 Hz control
    stall_ticks = 60  # 0.12 s controller stall -> watchdog cutoff check

    stop_event = threading.Event()
    stall_event = threading.Event()
    rtt_ms: list[float] = []
    sent_times: dict[int, float] = {}

    def mock_controller() -> None:
        kp = (40.0,) * NUM_JOINTS
        kd = (1.0,) * NUM_JOINTS
        ff = (0.0,) * NUM_JOINTS
        seq = 0
        with (
            ZmqPublisher(endpoints.motor_addr, bind=True) as motor_pub,
            ZmqSubscriber(endpoints.sensor_addr, bind=False, conflate=True) as sensor_sub,
        ):
            while not stop_event.is_set():
                sensor = sensor_sub.recv(SensorState, timeout_ms=20)
                if sensor is None or stall_event.is_set():
                    continue
                recv_t = time.perf_counter()
                sent_t = sent_times.pop(sensor.seq, None)
                if sent_t is not None:
                    rtt_ms.append((recv_t - sent_t) * 1000.0)
                motor_pub.send(
                    MotorCommand(
                        seq=seq,
                        timestamp=time.monotonic(),
                        target_pos=DEFAULT_JOINT_ANGLES,
                        kp=kp,
                        kd=kd,
                        torque_ff=ff,
                        enable=True,
                    )
                )
                seq += 1

    ctrl_thread = threading.Thread(target=mock_controller, daemon=True)
    ctrl_thread.start()

    config = PlantConfig(
        endpoints=endpoints,
        terrain="flat",
        realtime=True,
        headless=True,
    )
    try:
        with PlantServer(config) as plant:
            # Give ZeroMQ subscriber a brief moment to connect.
            time.sleep(0.05)

            for tick in range(active_ticks):
                t0 = time.monotonic()
                sent_times[tick] = time.perf_counter()
                plant.step_once()
                remaining = 0.002 - (time.monotonic() - t0)
                if remaining > 0.0:
                    time.sleep(remaining)

            stall_event.set()
            for _ in range(stall_ticks):
                t0 = time.monotonic()
                plant.step_once()
                remaining = 0.002 - (time.monotonic() - t0)
                if remaining > 0.0:
                    time.sleep(remaining)

            metrics = plant.build_metrics()
    finally:
        stop_event.set()
        ctrl_thread.join(timeout=2.0)

    rtt_arr = np.asarray(rtt_ms, dtype=np.float64) if rtt_ms else np.array([0.0])
    cutoff_str = (
        "n/a"
        if metrics.last_watchdog_cutoff_ms is None
        else f"{metrics.last_watchdog_cutoff_ms:.2f} ms"
    )
    print("=== Milestone 2 Plant SITL Benchmark (500 Hz, 1000 Hz physics) ===")
    print(f"Ticks run            : {metrics.ticks} ({metrics.sim_time_s:.2f} s sim)")
    print(f"Tick compute mean    : {metrics.mean_tick_ms:.3f} ms")
    print(f"Tick compute P95     : {metrics.p95_tick_ms:.3f} ms")
    print(f"Tick compute P99     : {metrics.p99_tick_ms:.3f} ms")
    print(f"Missed deadline (>2ms): {metrics.missed_deadline_rate * 100:.2f}%")
    print(f"ZMQ one-way P50/P95/P99: {np.percentile(rtt_arr, 50):.3f} / "
          f"{np.percentile(rtt_arr, 95):.3f} / {np.percentile(rtt_arr, 99):.3f} ms "
          f"(n={len(rtt_ms)})")
    print(f"Torque saturation    : {metrics.torque_saturation_rate * 100:.2f}%")
    print(f"Watchdog trips       : {metrics.watchdog_trips}")
    print(f"Watchdog cutoff      : {cutoff_str}")


if __name__ == "__main__":
    main()

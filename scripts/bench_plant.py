"""Headless 500 Hz multi-process SITL latency & watchdog benchmark for PlantServer."""

from __future__ import annotations

import multiprocessing
import socket
import time
from multiprocessing.synchronize import Event as MpEvent

import numpy as np

from robot_dog.config import CONTROL_DT, DEFAULT_JOINT_ANGLES, NUM_JOINTS, ZmqEndpoints
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.protocol import MotorCommand, SensorState, ZmqPublisher, ZmqSubscriber


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _mock_controller_process(
    endpoints: ZmqEndpoints,
    stop_event: MpEvent,
    stall_event: MpEvent,
    result_queue: multiprocessing.Queue[list[float]],
) -> None:
    kp = (40.0,) * NUM_JOINTS
    kd = (1.0,) * NUM_JOINTS
    ff = (0.0,) * NUM_JOINTS
    seq = 0
    pub_to_sub_ms: list[float] = []
    with (
        ZmqPublisher(endpoints.motor_addr, bind=True) as motor_pub,
        ZmqSubscriber(endpoints.sensor_addr, bind=False, conflate=True) as sensor_sub,
    ):
        while not stop_event.is_set():
            sensor = sensor_sub.recv(SensorState, timeout_ms=20)
            if sensor is None or stall_event.is_set():
                continue
            recv_mono = time.monotonic()
            # PlantServer sets sensor.wall_time = time.monotonic() right before sampling/send.
            pub_to_sub_ms.append((recv_mono - sensor.wall_time) * 1000.0)
            motor_pub.send(
                MotorCommand(
                    seq=seq,
                    timestamp=recv_mono,
                    target_pos=DEFAULT_JOINT_ANGLES,
                    kp=kp,
                    kd=kd,
                    torque_ff=ff,
                    enable=True,
                )
            )
            seq += 1
    result_queue.put(pub_to_sub_ms)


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

    stop_event = multiprocessing.Event()
    stall_event = multiprocessing.Event()
    result_queue: multiprocessing.Queue[list[float]] = multiprocessing.Queue()

    ctrl_proc = multiprocessing.Process(
        target=_mock_controller_process,
        args=(endpoints, stop_event, stall_event, result_queue),
        daemon=True,
    )
    ctrl_proc.start()

    # Use sensor_delay_steps=0 here strictly to measure raw Plant-to-Controller IPC latency
    # without the 2.0 ms intentional 1-tick latency buffer inflating transport timings.
    config = PlantConfig(
        endpoints=endpoints,
        terrain="flat",
        sensor_delay_steps=0,
        realtime=True,
        headless=True,
    )
    try:
        with PlantServer(config) as plant:
            time.sleep(0.1)  # Settle ZeroMQ slow-joiner across spawned process.

            next_deadline = time.monotonic()
            for _ in range(active_ticks):
                plant.step_once()
                next_deadline += CONTROL_DT
                remaining = next_deadline - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)
                elif remaining < -0.05:
                    next_deadline = time.monotonic()

            stall_event.set()
            for _ in range(stall_ticks):
                plant.step_once()
                next_deadline += CONTROL_DT
                remaining = next_deadline - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)
                elif remaining < -0.05:
                    next_deadline = time.monotonic()

            metrics = plant.build_metrics()
    finally:
        stop_event.set()
        ctrl_proc.join(timeout=2.0)
        if ctrl_proc.is_alive():
            ctrl_proc.terminate()
            ctrl_proc.join(timeout=1.0)

    pub_to_sub_ms = result_queue.get(timeout=2.0) if not result_queue.empty() else []
    cutoff_str = (
        "n/a"
        if metrics.last_watchdog_cutoff_ms is None
        else f"{metrics.last_watchdog_cutoff_ms:.2f} ms"
    )
    print("=== Milestone 2 Multi-Process SITL Benchmark (500 Hz, 1000 Hz physics) ===")
    print(f"Ticks run                 : {metrics.ticks} ({metrics.sim_time_s:.2f} s sim)")
    print(f"Tick compute mean         : {metrics.mean_tick_ms:.3f} ms")
    print(f"Tick compute P95          : {metrics.p95_tick_ms:.3f} ms")
    print(f"Tick compute P99          : {metrics.p99_tick_ms:.3f} ms")
    print(f"Missed deadline (>2ms)    : {metrics.missed_deadline_rate * 100:.2f}%")
    if pub_to_sub_ms:
        arr = np.asarray(pub_to_sub_ms, dtype=np.float64)
        print(
            f"Sensor sample->sub P50/P95/P99: {np.percentile(arr, 50):.3f} / "
            f"{np.percentile(arr, 95):.3f} / {np.percentile(arr, 99):.3f} ms "
            f"(n={len(pub_to_sub_ms)}, delay_steps=0)"
        )
    else:
        print("Sensor sample->sub P50/P95/P99: n/a (n=0)")
    print(f"Torque saturation         : {metrics.torque_saturation_rate * 100:.2f}%")
    print(f"Watchdog trips            : {metrics.watchdog_trips}")
    print(f"Watchdog cutoff           : {cutoff_str}")
    print(f"Dropped motor/dist pkts   : {metrics.dropped_motor_packets} / "
          f"{metrics.dropped_disturbance_packets}")

    if metrics.watchdog_trips < 1:
        raise SystemExit("Benchmark FAILED: watchdog did not trip during stall phase")


if __name__ == "__main__":
    main()

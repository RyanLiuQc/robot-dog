"""Live 3D demo: Unitree Go2 standing via a separate ZeroMQ PD responder process.

Run on macOS with:
    .venv/bin/mjpython scripts/demo_stand.py
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from multiprocessing.synchronize import Event as MpEvent

from robot_dog.config import DEFAULT_JOINT_ANGLES, NUM_JOINTS, ZmqEndpoints
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.protocol import MotorCommand, SensorState, ZmqPublisher, ZmqSubscriber


def _standing_responder(endpoints: ZmqEndpoints, stop_event: MpEvent) -> None:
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
            if sensor is None:
                continue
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Go2 live 3D standing demo over ZeroMQ")
    parser.add_argument("--terrain", choices=("flat", "rough"), default="flat")
    args = parser.parse_args()

    endpoints = ZmqEndpoints()
    stop_event = multiprocessing.Event()
    responder = multiprocessing.Process(
        target=_standing_responder, args=(endpoints, stop_event), daemon=True
    )
    responder.start()
    try:
        config = PlantConfig(
            endpoints=endpoints,
            terrain=args.terrain,
            realtime=True,
            headless=False,
        )
        with PlantServer(config) as plant:
            metrics = plant.run()
        print(
            f"Demo exited after {metrics.ticks} ticks | "
            f"p99={metrics.p99_tick_ms:.3f} ms | "
            f"missed={metrics.missed_deadline_rate * 100:.2f}%"
        )
    finally:
        stop_event.set()
        responder.join(timeout=2.0)
        if responder.is_alive():
            responder.terminate()
            responder.join(timeout=1.0)


if __name__ == "__main__":
    main()

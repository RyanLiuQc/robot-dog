"""End-to-end Milestone 2 tests for PlantServer over real localhost ZeroMQ."""

from __future__ import annotations

import socket
import threading
import time

import numpy as np
import pytest
import zmq

from robot_dog.config import CONTROL_DT, DEFAULT_JOINT_ANGLES, NUM_JOINTS, ZmqEndpoints
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.protocol import (
    DisturbanceCommand,
    MotorCommand,
    SensorState,
    TelemetryFrame,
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


def _stand_cmd(seq: int, timestamp: float) -> MotorCommand:
    return MotorCommand(
        seq=seq,
        timestamp=timestamp,
        target_pos=DEFAULT_JOINT_ANGLES,
        kp=(40.0,) * NUM_JOINTS,
        kd=(1.0,) * NUM_JOINTS,
        torque_ff=(0.0,) * NUM_JOINTS,
        enable=True,
    )


def test_plant_standing_then_watchdog_limp_collapse() -> None:
    ep = _ephemeral_endpoints()
    stop = threading.Event()
    stall = threading.Event()

    def responder() -> None:
        seq = 0
        with (
            ZmqPublisher(ep.motor_addr, bind=True) as pub,
            ZmqSubscriber(ep.sensor_addr, bind=False, conflate=True) as sub,
        ):
            while not stop.is_set():
                sensor = sub.recv(SensorState, timeout_ms=20)
                if sensor is None or stall.is_set():
                    continue
                pub.send(_stand_cmd(seq, time.monotonic()))
                seq += 1

    thread = threading.Thread(target=responder, daemon=True)
    thread.start()
    try:
        config = PlantConfig(
            endpoints=ep,
            noise=NoiseConfig(enabled=False),
            realtime=False,
            headless=True,
        )
        with (
            PlantServer(config) as plant,
            ZmqSubscriber(ep.telemetry_addr, bind=False, conflate=True) as telem_sub,
        ):
            # Sync past ZMQ slow-joiner for motor & sensor sockets.
            t = 0.0
            for _ in range(50):
                plant.step_once(now=t)
                t += CONTROL_DT
                if plant.watchdog.check(t):
                    break
                time.sleep(0.005)
            assert plant.watchdog.check(t) is True

            # Hold standing for 250 ticks (0.5 s sim).
            last_stand_telem: TelemetryFrame | None = None
            for _ in range(250):
                _, telem = plant.step_once(now=t)
                t += CONTROL_DT
                if telem is not None:
                    last_stand_telem = telem
                time.sleep(0.002)

            assert last_stand_telem is not None
            assert last_stand_telem.base_height > 0.21
            assert last_stand_telem.watchdog_tripped is False

            # Stall the responder and advance virtual clock past 50 ms watchdog timeout.
            stall.set()
            last_limp_telem: TelemetryFrame | None = None
            for _ in range(200):
                _, telem = plant.step_once(now=t)
                t += CONTROL_DT
                if telem is not None:
                    last_limp_telem = telem

            metrics = plant.build_metrics()
            assert metrics.watchdog_trips >= 1
            assert metrics.last_watchdog_cutoff_ms is not None
            assert 50.0 < metrics.last_watchdog_cutoff_ms <= 55.0
            assert last_limp_telem is not None
            assert last_limp_telem.watchdog_tripped is True
            assert all(torque == 0.0 for torque in last_limp_telem.joint_torques)
            assert last_limp_telem.base_height < 0.16
            assert telem_sub.recv_bytes(timeout_ms=100) is not None
    finally:
        stop.set()
        thread.join(timeout=2.0)


def test_plant_publishes_one_step_delayed_sensors() -> None:
    ep = _ephemeral_endpoints()
    config = PlantConfig(
        endpoints=ep,
        noise=NoiseConfig(enabled=False),
        sensor_delay_steps=1,
        realtime=False,
        headless=True,
    )
    with PlantServer(config) as plant:
        s0, _ = plant.step_once(now=0.0)
        s1, _ = plant.step_once(now=CONTROL_DT)
        s2, _ = plant.step_once(now=2 * CONTROL_DT)
        s3, _ = plant.step_once(now=3 * CONTROL_DT)

        # Bootstrap emits tick 0 twice, then lags by exactly 1 tick.
        assert s0.seq == 0
        assert s1.seq == 0
        assert s2.seq == 1
        assert s3.seq == 2


def test_plant_disturbance_friction_and_shove_pulse() -> None:
    ep = _ephemeral_endpoints()
    config = PlantConfig(
        endpoints=ep,
        noise=NoiseConfig(enabled=False),
        shove_duration_s=0.05,  # 25 ticks at 500 Hz
        realtime=False,
        headless=True,
    )
    with (
        ZmqPublisher(ep.disturbance_addr, bind=True) as dist_pub,
        ZmqPublisher(ep.motor_addr, bind=True) as motor_pub,
        PlantServer(config) as plant,
    ):
        # Allow ZMQ SUB to connect.
        time.sleep(0.05)

        t = 0.0
        for seq in range(50):
            motor_pub.send(_stand_cmd(seq, t))
            plant.step_once(now=t)
            t += CONTROL_DT

        # Send sequential friction + shove command.
        dist_pub.send(
            DisturbanceCommand(
                seq=1,
                timestamp=t,
                shove_force=(0.0, 120.0, 0.0),
                friction_scale=0.15,
            )
        )
        time.sleep(0.05)

        # Step through shove duration + a couple extra ticks so force clears.
        telem_after: TelemetryFrame | None = None
        for seq in range(50, 100):
            motor_pub.send(_stand_cmd(seq, t))
            _, telem = plant.step_once(now=t)
            if telem is not None:
                telem_after = telem
            t += CONTROL_DT

        assert telem_after is not None
        assert telem_after.active_friction == pytest.approx(0.8 * 0.15)
        assert abs(telem_after.base_linvel[1]) > 0.15

        base_id = plant._base_body_id
        assert np.allclose(plant.data.xfrc_applied[base_id], 0.0)


def test_plant_survives_malformed_packets() -> None:
    ep = _ephemeral_endpoints()
    ctx = zmq.Context()
    motor_pub = ctx.socket(zmq.PUB)
    dist_pub = ctx.socket(zmq.PUB)
    motor_pub.setsockopt(zmq.LINGER, 0)
    dist_pub.setsockopt(zmq.LINGER, 0)
    motor_pub.bind(ep.motor_addr)
    dist_pub.bind(ep.disturbance_addr)
    try:
        config = PlantConfig(endpoints=ep, realtime=False, headless=True)
        with PlantServer(config) as plant:
            time.sleep(0.05)
            motor_pub.send(b"{corrupt motor json")
            dist_pub.send(b"not json at all")
            time.sleep(0.05)

            for i in range(10):
                plant.step_once(now=i * CONTROL_DT)

            assert plant.dropped_motor_packets >= 1
            assert plant.dropped_disturbance_packets >= 1
            assert plant.watchdog.check(10 * CONTROL_DT) is False
    finally:
        motor_pub.close(linger=0)
        dist_pub.close(linger=0)
        ctx.term()


def test_plant_rejects_replayed_motor_seq_while_active_but_allows_restart() -> None:
    ep = _ephemeral_endpoints()
    config = PlantConfig(endpoints=ep, realtime=False, headless=True)
    with (
        ZmqPublisher(ep.motor_addr, bind=True) as motor_pub,
        PlantServer(config) as plant,
    ):
        time.sleep(0.05)

        motor_pub.send(_stand_cmd(10, 0.0))
        time.sleep(0.02)
        plant.step_once(now=0.0)
        assert plant.watchdog.check(0.0) is True

        # Replay of seq=10 must be dropped and must NOT refresh the watchdog.
        motor_pub.send(_stand_cmd(10, 0.04))
        time.sleep(0.02)
        plant.step_once(now=0.04)
        assert plant.dropped_motor_packets >= 1

        # Advancing past 0.05 s since seq=10 trips the watchdog despite the replay.
        plant.step_once(now=0.06)
        assert plant.watchdog.tripped is True

        # After watchdog trip, a restarted controller starting at seq=0 is accepted.
        motor_pub.send(_stand_cmd(0, 0.08))
        time.sleep(0.02)
        plant.step_once(now=0.08)
        assert plant.watchdog.tripped is False
        assert plant.watchdog.check(0.08) is True

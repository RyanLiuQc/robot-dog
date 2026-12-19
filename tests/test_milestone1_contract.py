"""Milestone 1 verification: Go2 model contract, proprioceptive boundary, and ZMQ IPC."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from dataclasses import fields

import mujoco
import numpy as np
import pytest
import zmq

from robot_dog.assets import load_go2_model
from robot_dog.config import (
    ACTUATOR_NAMES,
    DEFAULT_JOINT_ANGLES,
    DEFAULT_KD,
    DEFAULT_KP,
    JOINT_NAMES,
    NUM_JOINTS,
    SIM_DT,
    TORQUE_LIMITS,
    ZmqEndpoints,
)
from robot_dog.protocol import (
    SCHEMA_VERSION,
    DisturbanceCommand,
    MotorCommand,
    SensorState,
    TelemetryFrame,
    VelocityCommand,
    ZmqPublisher,
    ZmqSubscriber,
)


def _sample_sensor(seq: int = 1) -> SensorState:
    return SensorState(
        seq=seq,
        sim_time=seq * 0.002,
        wall_time=100.0 + seq * 0.002,
        imu_quat=(1.0, 0.0, 0.0, 0.0),
        imu_gyro=(0.01, -0.02, 0.03),
        imu_accel=(0.0, 0.0, 9.81),
        joint_pos=DEFAULT_JOINT_ANGLES,
        joint_vel=(0.0,) * NUM_JOINTS,
    )


def _sample_motor(seq: int = 1) -> MotorCommand:
    return MotorCommand(
        seq=seq,
        timestamp=100.0 + seq * 0.002,
        target_pos=DEFAULT_JOINT_ANGLES,
        kp=(DEFAULT_KP,) * NUM_JOINTS,
        kd=(DEFAULT_KD,) * NUM_JOINTS,
        torque_ff=(0.0,) * NUM_JOINTS,
        enable=True,
    )


def _sample_velocity(seq: int = 1) -> VelocityCommand:
    return VelocityCommand(
        seq=seq,
        timestamp=100.0 + seq * 0.05,
        vx=0.5,
        vy=-0.1,
        yaw_rate=0.2,
        emergency_stop=False,
    )


def _sample_disturbance(seq: int = 1) -> DisturbanceCommand:
    return DisturbanceCommand(
        seq=seq,
        timestamp=100.0 + seq * 0.05,
        shove_force=(10.0, 0.0, 0.0),
        friction_scale=0.3,
    )


def _sample_telemetry(seq: int = 1) -> TelemetryFrame:
    return TelemetryFrame(
        seq=seq,
        sim_time=seq * 0.05,
        wall_time=100.0 + seq * 0.05,
        base_height=0.29,
        base_linvel=(0.45, -0.05, 0.01),
        cmd_vx=0.5,
        cmd_vy=-0.1,
        cmd_yaw_rate=0.2,
        joint_torques=(1.5,) * NUM_JOINTS,
        watchdog_tripped=False,
        active_friction=0.8,
    )


def test_go2_scene_loads_and_steps_stably() -> None:
    model, data = load_go2_model(scene=True)
    assert model.nu == NUM_JOINTS
    assert model.opt.timestep == pytest.approx(SIM_DT)
    assert np.allclose(data.ctrl, 0.0)
    assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu") >= 0

    for i in range(NUM_JOINTS):
        assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i) == ACTUATOR_NAMES[i]
        jid = int(model.actuator_trnid[i, 0])
        assert mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, jid) == JOINT_NAMES[i]
        qadr = int(model.jnt_qposadr[jid])
        assert data.qpos[qadr] == pytest.approx(DEFAULT_JOINT_ANGLES[i])
        assert model.actuator_ctrlrange[i, 0] == pytest.approx(-TORQUE_LIMITS[i])
        assert model.actuator_ctrlrange[i, 1] == pytest.approx(TORQUE_LIMITS[i])

    for _ in range(1000):
        mujoco.mj_step(model, data)

    assert np.all(np.isfinite(data.qpos))
    assert np.all(np.isfinite(data.qvel))


def test_go2_robot_only_xml_loads() -> None:
    model, data = load_go2_model(scene=False)
    assert model.nu == NUM_JOINTS
    assert np.allclose(data.ctrl, 0.0)


def test_load_go2_model_rejects_invalid_timestep() -> None:
    with pytest.raises(ValueError, match="timestep"):
        load_go2_model(timestep=0.0)
    with pytest.raises(ValueError, match="timestep"):
        load_go2_model(timestep=float("nan"))
    with pytest.raises(ValueError, match="timestep"):
        load_go2_model(timestep=True)  # type: ignore[arg-type]


def test_sensor_state_and_velocity_cmd_have_no_ground_truth_or_disturbance_fields() -> None:
    forbidden = (
        "world",
        "xyz",
        "base_pos",
        "linvel",
        "true_vel",
        "friction",
        "shove",
        "qpos",
        "qvel",
    )
    for cls, sample in (
        (SensorState, _sample_sensor()),
        (VelocityCommand, _sample_velocity()),
    ):
        field_names = [f.name.lower() for f in fields(cls)]
        encoded = json.loads(sample.to_bytes().decode("utf-8"))
        json_keys = [k.lower() for k in encoded["data"].keys()]
        assert field_names == json_keys
        for name in field_names:
            for bad in forbidden:
                assert bad not in name, f"Forbidden field leak in {cls.__name__}: {name}"


def test_config_and_protocol_do_not_import_mujoco() -> None:
    code = (
        "import sys; "
        "import robot_dog.config, robot_dog.protocol; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked into controller-side modules'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.parametrize(
    "msg",
    [
        _sample_sensor(),
        _sample_motor(),
        _sample_velocity(),
        _sample_disturbance(),
        _sample_telemetry(),
    ],
)
def test_message_roundtrip(msg: object) -> None:
    raw = msg.to_bytes()  # type: ignore[attr-defined]
    decoded = type(msg).from_bytes(raw)  # type: ignore[attr-defined]
    assert decoded == msg


def test_validation_rejects_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="length 12"):
        SensorState(
            seq=0,
            sim_time=0.0,
            wall_time=0.0,
            imu_quat=(1.0, 0.0, 0.0, 0.0),
            imu_gyro=(0.0, 0.0, 0.0),
            imu_accel=(0.0, 0.0, 9.81),
            joint_pos=(0.0,) * 11,
            joint_vel=(0.0,) * 12,
        )

    with pytest.raises(ValueError, match="unit-length"):
        SensorState(
            seq=0,
            sim_time=0.0,
            wall_time=0.0,
            imu_quat=(0.0, 0.0, 0.0, 0.0),
            imu_gyro=(0.0, 0.0, 0.0),
            imu_accel=(0.0, 0.0, 9.81),
            joint_pos=(0.0,) * 12,
            joint_vel=(0.0,) * 12,
        )

    with pytest.raises(ValueError, match="unit-length"):
        SensorState(
            seq=0,
            sim_time=0.0,
            wall_time=0.0,
            imu_quat=(2.0, 0.0, 0.0, 0.0),
            imu_gyro=(0.0, 0.0, 0.0),
            imu_accel=(0.0, 0.0, 9.81),
            joint_pos=(0.0,) * 12,
            joint_vel=(0.0,) * 12,
        )

    with pytest.raises(ValueError, match="finite"):
        SensorState(
            seq=0,
            sim_time=float("nan"),
            wall_time=0.0,
            imu_quat=(1.0, 0.0, 0.0, 0.0),
            imu_gyro=(0.0, 0.0, 0.0),
            imu_accel=(0.0, 0.0, 9.81),
            joint_pos=(0.0,) * 12,
            joint_vel=(0.0,) * 12,
        )

    with pytest.raises(ValueError, match="kp"):
        MotorCommand(
            seq=0,
            timestamp=0.0,
            target_pos=(0.0,) * 12,
            kp=(-1.0,) + (20.0,) * 11,
            kd=(0.5,) * 12,
            torque_ff=(0.0,) * 12,
            enable=True,
        )

    with pytest.raises(ValueError, match="kd"):
        MotorCommand(
            seq=0,
            timestamp=0.0,
            target_pos=(0.0,) * 12,
            kp=(20.0,) * 12,
            kd=(0.5,) * 11 + (-0.1,),
            torque_ff=(0.0,) * 12,
            enable=True,
        )

    with pytest.raises(ValueError, match="friction_scale"):
        DisturbanceCommand(seq=0, timestamp=0.0, friction_scale=0.0)

    with pytest.raises(ValueError, match="active_friction"):
        TelemetryFrame(
            seq=0,
            sim_time=0.0,
            wall_time=0.0,
            base_height=0.3,
            base_linvel=(0.0, 0.0, 0.0),
            cmd_vx=0.0,
            cmd_vy=0.0,
            cmd_yaw_rate=0.0,
            joint_torques=(0.0,) * 12,
            watchdog_tripped=False,
            active_friction=-0.5,
        )

    with pytest.raises(ValueError, match="bool"):
        MotorCommand(
            seq=0,
            timestamp=0.0,
            target_pos=(0.0,) * 12,
            kp=(20.0,) * 12,
            kd=(0.5,) * 12,
            torque_ff=(0.0,) * 12,
            enable=1,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="seq"):
        VelocityCommand(seq=-1, timestamp=0.0, vx=0.0, vy=0.0, yaw_rate=0.0)


def test_wire_decoding_rejects_bad_schema_type_overflow_dupes_and_json() -> None:
    good = json.loads(_sample_sensor().to_bytes().decode("utf-8"))

    bad_version = dict(good, schema_version=SCHEMA_VERSION + 1)
    with pytest.raises(ValueError, match="schema_version"):
        SensorState.from_bytes(json.dumps(bad_version).encode("utf-8"))

    float_version = dict(good, schema_version=1.0)
    with pytest.raises(ValueError, match="schema_version"):
        SensorState.from_bytes(json.dumps(float_version).encode("utf-8"))

    with pytest.raises(ValueError, match="msg_type"):
        MotorCommand.from_bytes(_sample_sensor().to_bytes())

    extra_field = json.loads(_sample_sensor().to_bytes().decode("utf-8"))
    extra_field["data"]["world_pos"] = [0.0, 0.0, 0.3]
    with pytest.raises(ValueError, match="field mismatch"):
        SensorState.from_bytes(json.dumps(extra_field).encode("utf-8"))

    huge_int_raw = (
        _sample_velocity()
        .to_bytes()
        .replace(b'"vx":0.5', f'"vx":{10**400}'.encode("ascii"))
    )
    with pytest.raises(ValueError, match="overflows float"):
        VelocityCommand.from_bytes(huge_int_raw)

    dup_key_raw = (
        b'{"schema_version":1,"msg_type":"velocity_command",'
        b'"data":{"seq":1,"seq":2,"timestamp":0.0,"vx":0.0,"vy":0.0,'
        b'"yaw_rate":0.0,"emergency_stop":false}}'
    )
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        VelocityCommand.from_bytes(dup_key_raw)

    nan_raw = (
        b'{"schema_version":1,"msg_type":"velocity_command",'
        b'"data":{"seq":1,"timestamp":0.0,"vx":NaN,"vy":0.0,'
        b'"yaw_rate":0.0,"emergency_stop":false}}'
    )
    with pytest.raises(ValueError, match="Invalid JSON constant"):
        VelocityCommand.from_bytes(nan_raw)

    with pytest.raises(ValueError, match="Invalid JSON"):
        SensorState.from_bytes(b"{not valid json")


def _wait_for_sample(pub: ZmqPublisher, sub: ZmqSubscriber, msg_cls: type, make_msg: object):
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        pub.send(make_msg(1))  # type: ignore[operator]
        got = sub.recv(msg_cls, timeout_ms=50)
        if got is not None:
            return got
    raise AssertionError(f"Timed out waiting for {msg_cls.__name__} over ZMQ")


@pytest.mark.parametrize(
    ("msg_cls", "make_msg"),
    [
        (SensorState, _sample_sensor),
        (MotorCommand, _sample_motor),
        (VelocityCommand, _sample_velocity),
        (DisturbanceCommand, _sample_disturbance),
        (TelemetryFrame, _sample_telemetry),
    ],
)
def test_zmq_pubsub_roundtrip(msg_cls: type, make_msg: object) -> None:
    with ZmqPublisher("tcp://127.0.0.1:0", bind=True) as pub:
        with ZmqSubscriber(pub.last_endpoint, bind=False, conflate=True) as sub:
            received = _wait_for_sample(pub, sub, msg_cls, make_msg)
            assert received == make_msg(1)  # type: ignore[operator]


def test_zmq_conflate_delivers_latest_message() -> None:
    with ZmqPublisher("tcp://127.0.0.1:0", bind=True) as pub:
        with ZmqSubscriber(pub.last_endpoint, bind=False, conflate=True) as sub:
            # Synchronize past ZeroMQ slow-joiner phase first.
            _wait_for_sample(pub, sub, SensorState, _sample_sensor)

            for seq in range(2, 25):
                pub.send(_sample_sensor(seq))

            # Allow ZMQ I/O thread to deliver all frames into the single CONFLATE slot.
            time.sleep(0.05)

            msg = sub.recv(SensorState, timeout_ms=200)
            assert msg is not None
            assert msg.seq == 24
            assert sub.recv_bytes(timeout_ms=0) is None


def test_zmq_recv_latest_non_conflated_respects_max_drain() -> None:
    with ZmqPublisher("tcp://127.0.0.1:0", bind=True) as pub:
        with ZmqSubscriber(pub.last_endpoint, bind=False, conflate=False) as sub:
            _wait_for_sample(pub, sub, SensorState, _sample_sensor)

            for seq in range(2, 7):
                pub.send(_sample_sensor(seq))
            time.sleep(0.05)

            drained = sub.recv_latest(SensorState, max_drain=3)
            assert drained is not None
            assert drained.seq == 4

            rest = sub.recv_latest(SensorState, max_drain=10)
            assert rest is not None
            assert rest.seq == 6


def test_zmq_subscriber_rejects_bad_timeout_and_cleans_up_on_init_error() -> None:
    with ZmqPublisher("tcp://127.0.0.1:0", bind=True) as pub:
        with ZmqSubscriber(pub.last_endpoint, bind=False, conflate=True) as sub:
            with pytest.raises(ValueError, match="timeout_ms"):
                sub.recv_bytes(timeout_ms=-1)
            with pytest.raises(ValueError, match="timeout_ms"):
                sub.recv_bytes(timeout_ms=True)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="max_drain"):
                sub.recv_latest(SensorState, max_drain=0)

    with pytest.raises(zmq.ZMQError):
        ZmqPublisher("invalid://endpoint", bind=True)


def test_zmq_endpoints_from_ports() -> None:
    ep = ZmqEndpoints.from_ports(6001, 6002, 6003, 6004, 6005)
    assert ep.sensor_addr == "tcp://127.0.0.1:6001"
    assert ep.motor_addr == "tcp://127.0.0.1:6002"
    assert ep.operator_addr == "tcp://127.0.0.1:6003"
    assert ep.telemetry_addr == "tcp://127.0.0.1:6004"
    assert ep.disturbance_addr == "tcp://127.0.0.1:6005"

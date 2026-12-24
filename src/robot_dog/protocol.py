"""Typed ZeroMQ message contracts and lightweight pub/sub wrappers.

IMPORTANT: This module MUST NOT import ``mujoco`` so the onboard controller
process stays strictly decoupled from the simulator.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields
from typing import Any, ClassVar, TypeVar

import zmq

from robot_dog.config import NUM_JOINTS

SCHEMA_VERSION: int = 1

_T = TypeVar("_T", bound="_JsonMessage")


def _require_bool(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_nonneg_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _require_finite_float(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float: {value!r}") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _require_float_tuple(name: str, value: Any, length: int) -> tuple[float, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (tuple, list)):
        raise ValueError(f"{name} must be a sequence of length {length}")
    if len(value) != length:
        raise ValueError(f"{name} must have length {length}, got {len(value)}")
    return tuple(_require_finite_float(f"{name}[{i}]", v) for i, v in enumerate(value))


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, val in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = val
    return obj


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Invalid JSON constant: {token!r}")


def _decode_payload(raw: bytes, expected_type: str) -> dict[str, Any]:
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError(f"Expected bytes payload, got {type(raw).__name__}")
    try:
        payload = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON payload: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("JSON payload must be an object")
    version = payload.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version: {version!r} (expected {SCHEMA_VERSION})"
        )
    msg_type = payload.get("msg_type")
    if msg_type != expected_type:
        raise ValueError(f"Unexpected msg_type: {msg_type!r} (expected {expected_type!r})")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise ValueError("JSON payload 'data' field must be an object")
    return data


def _extract_exact_fields(cls: type[_JsonMessage], data: dict[str, Any]) -> dict[str, Any]:
    expected = {f.name for f in fields(cls)}
    actual = set(data.keys())
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"{cls.__name__} field mismatch (missing={missing}, extra={extra})"
        )
    return data


class _JsonMessage:
    MSG_TYPE: ClassVar[str]

    def _to_data_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}  # type: ignore[arg-type]

    def to_bytes(self) -> bytes:
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "msg_type": self.MSG_TYPE,
            "data": self._to_data_dict(),
        }
        return json.dumps(
            envelope,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")

    @classmethod
    def from_bytes(cls: type[_T], raw: bytes) -> _T:
        data = _extract_exact_fields(cls, _decode_payload(raw, cls.MSG_TYPE))
        return cls._from_data_dict(data)

    @classmethod
    def _from_data_dict(cls: type[_T], data: dict[str, Any]) -> _T:
        raise NotImplementedError


@dataclass(frozen=True)
class SensorState(_JsonMessage):
    """Strictly proprioceptive packet published by Plant -> Controller (500 Hz).

    Contains NO ground-truth world pose, linear velocity, or friction data.
    """

    MSG_TYPE: ClassVar[str] = "sensor_state"

    seq: int
    sim_time: float
    wall_time: float
    imu_quat: tuple[float, float, float, float]
    imu_gyro: tuple[float, float, float]
    imu_accel: tuple[float, float, float]
    joint_pos: tuple[float, ...]
    joint_vel: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq", _require_nonneg_int("seq", self.seq))
        object.__setattr__(self, "sim_time", _require_finite_float("sim_time", self.sim_time))
        object.__setattr__(self, "wall_time", _require_finite_float("wall_time", self.wall_time))
        quat = _require_float_tuple("imu_quat", self.imu_quat, 4)
        qnorm = math.sqrt(sum(c * c for c in quat))
        if not math.isclose(qnorm, 1.0, abs_tol=1e-2):
            raise ValueError(f"imu_quat must be unit-length (got norm={qnorm:.6f})")
        object.__setattr__(self, "imu_quat", quat)
        object.__setattr__(self, "imu_gyro", _require_float_tuple("imu_gyro", self.imu_gyro, 3))
        object.__setattr__(self, "imu_accel", _require_float_tuple("imu_accel", self.imu_accel, 3))
        object.__setattr__(
            self, "joint_pos", _require_float_tuple("joint_pos", self.joint_pos, NUM_JOINTS)
        )
        object.__setattr__(
            self, "joint_vel", _require_float_tuple("joint_vel", self.joint_vel, NUM_JOINTS)
        )

    @classmethod
    def _from_data_dict(cls, data: dict[str, Any]) -> SensorState:
        return cls(**data)


@dataclass(frozen=True)
class MotorCommand(_JsonMessage):
    """Low-level joint command published by Controller -> Plant (500 Hz)."""

    MSG_TYPE: ClassVar[str] = "motor_command"

    seq: int
    timestamp: float
    target_pos: tuple[float, ...]
    kp: tuple[float, ...]
    kd: tuple[float, ...]
    torque_ff: tuple[float, ...]
    enable: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq", _require_nonneg_int("seq", self.seq))
        object.__setattr__(self, "timestamp", _require_finite_float("timestamp", self.timestamp))
        object.__setattr__(
            self, "target_pos", _require_float_tuple("target_pos", self.target_pos, NUM_JOINTS)
        )
        kp = _require_float_tuple("kp", self.kp, NUM_JOINTS)
        if any(v < 0.0 for v in kp):
            raise ValueError("kp entries must be >= 0")
        object.__setattr__(self, "kp", kp)
        kd = _require_float_tuple("kd", self.kd, NUM_JOINTS)
        if any(v < 0.0 for v in kd):
            raise ValueError("kd entries must be >= 0")
        object.__setattr__(self, "kd", kd)
        object.__setattr__(
            self, "torque_ff", _require_float_tuple("torque_ff", self.torque_ff, NUM_JOINTS)
        )
        object.__setattr__(self, "enable", _require_bool("enable", self.enable))

    @classmethod
    def _from_data_dict(cls, data: dict[str, Any]) -> MotorCommand:
        return cls(**data)


@dataclass(frozen=True)
class VelocityCommand(_JsonMessage):
    """Operator steering command published by Operator -> Controller (20 Hz).

    Strictly separated from ``DisturbanceCommand`` so friction/shove events
    never cross into the onboard Controller process.
    """

    MSG_TYPE: ClassVar[str] = "velocity_command"

    seq: int
    timestamp: float
    vx: float
    vy: float
    yaw_rate: float
    emergency_stop: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq", _require_nonneg_int("seq", self.seq))
        object.__setattr__(self, "timestamp", _require_finite_float("timestamp", self.timestamp))
        object.__setattr__(self, "vx", _require_finite_float("vx", self.vx))
        object.__setattr__(self, "vy", _require_finite_float("vy", self.vy))
        object.__setattr__(self, "yaw_rate", _require_finite_float("yaw_rate", self.yaw_rate))
        object.__setattr__(
            self, "emergency_stop", _require_bool("emergency_stop", self.emergency_stop)
        )

    @classmethod
    def _from_data_dict(cls, data: dict[str, Any]) -> VelocityCommand:
        return cls(**data)


@dataclass(frozen=True)
class DisturbanceCommand(_JsonMessage):
    """Stress-test disturbance event published by Operator -> Plant ONLY."""

    MSG_TYPE: ClassVar[str] = "disturbance_command"

    seq: int
    timestamp: float
    shove_force: tuple[float, float, float] = (0.0, 0.0, 0.0)
    friction_scale: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq", _require_nonneg_int("seq", self.seq))
        object.__setattr__(self, "timestamp", _require_finite_float("timestamp", self.timestamp))
        object.__setattr__(
            self, "shove_force", _require_float_tuple("shove_force", self.shove_force, 3)
        )
        if self.friction_scale is not None:
            fscale = _require_finite_float("friction_scale", self.friction_scale)
            if fscale <= 0.0:
                raise ValueError(f"friction_scale must be > 0, got {fscale}")
            object.__setattr__(self, "friction_scale", fscale)

    @classmethod
    def _from_data_dict(cls, data: dict[str, Any]) -> DisturbanceCommand:
        return cls(**data)


@dataclass(frozen=True)
class TelemetryFrame(_JsonMessage):
    """Observability packet published by Plant -> Operator UI (20 Hz)."""

    MSG_TYPE: ClassVar[str] = "telemetry_frame"

    seq: int
    sim_time: float
    wall_time: float
    base_height: float
    base_linvel: tuple[float, float, float]
    cmd_vx: float
    cmd_vy: float
    cmd_yaw_rate: float
    joint_torques: tuple[float, ...]
    watchdog_tripped: bool
    active_friction: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq", _require_nonneg_int("seq", self.seq))
        object.__setattr__(self, "sim_time", _require_finite_float("sim_time", self.sim_time))
        object.__setattr__(self, "wall_time", _require_finite_float("wall_time", self.wall_time))
        object.__setattr__(
            self, "base_height", _require_finite_float("base_height", self.base_height)
        )
        object.__setattr__(
            self, "base_linvel", _require_float_tuple("base_linvel", self.base_linvel, 3)
        )
        object.__setattr__(self, "cmd_vx", _require_finite_float("cmd_vx", self.cmd_vx))
        object.__setattr__(self, "cmd_vy", _require_finite_float("cmd_vy", self.cmd_vy))
        object.__setattr__(
            self, "cmd_yaw_rate", _require_finite_float("cmd_yaw_rate", self.cmd_yaw_rate)
        )
        object.__setattr__(
            self,
            "joint_torques",
            _require_float_tuple("joint_torques", self.joint_torques, NUM_JOINTS),
        )
        object.__setattr__(
            self,
            "watchdog_tripped",
            _require_bool("watchdog_tripped", self.watchdog_tripped),
        )
        active_friction = _require_finite_float("active_friction", self.active_friction)
        if active_friction <= 0.0:
            raise ValueError(f"active_friction must be > 0, got {active_friction}")
        object.__setattr__(self, "active_friction", active_friction)

    @classmethod
    def _from_data_dict(cls, data: dict[str, Any]) -> TelemetryFrame:
        return cls(**data)


@dataclass(frozen=True)
class PerceptionFrame(_JsonMessage):
    """2D LiDAR range scan + noisy VIO/SLAM pose proxy (Plant -> Navigator ONLY)."""

    MSG_TYPE: ClassVar[str] = "perception_frame"

    seq: int
    sim_time: float
    wall_time: float
    pose_xy: tuple[float, float]
    pose_yaw: float
    vel_xy: tuple[float, float]
    lidar_angle_min: float
    lidar_angle_increment: float
    lidar_max_range: float
    lidar_ranges: tuple[float, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "seq", _require_nonneg_int("seq", self.seq))
        object.__setattr__(self, "sim_time", _require_finite_float("sim_time", self.sim_time))
        object.__setattr__(self, "wall_time", _require_finite_float("wall_time", self.wall_time))
        object.__setattr__(self, "pose_xy", _require_float_tuple("pose_xy", self.pose_xy, 2))
        object.__setattr__(self, "pose_yaw", _require_finite_float("pose_yaw", self.pose_yaw))
        object.__setattr__(self, "vel_xy", _require_float_tuple("vel_xy", self.vel_xy, 2))
        object.__setattr__(
            self,
            "lidar_angle_min",
            _require_finite_float("lidar_angle_min", self.lidar_angle_min),
        )
        inc = _require_finite_float("lidar_angle_increment", self.lidar_angle_increment)
        if inc <= 0.0:
            raise ValueError(f"lidar_angle_increment must be > 0, got {inc}")
        object.__setattr__(self, "lidar_angle_increment", inc)
        max_r = _require_finite_float("lidar_max_range", self.lidar_max_range)
        if max_r <= 0.0:
            raise ValueError(f"lidar_max_range must be > 0, got {max_r}")
        object.__setattr__(self, "lidar_max_range", max_r)
        if (
            isinstance(self.lidar_ranges, (str, bytes))
            or not isinstance(self.lidar_ranges, (tuple, list))
            or not (4 <= len(self.lidar_ranges) <= 360)
        ):
            raise ValueError("lidar_ranges must be a sequence with length in [4, 360]")
        ranges = _require_float_tuple("lidar_ranges", self.lidar_ranges, len(self.lidar_ranges))
        if any(r < 0.0 or r > max_r for r in ranges):
            raise ValueError(f"lidar_ranges entries must lie in [0.0, {max_r}]")
        object.__setattr__(self, "lidar_ranges", ranges)

    @classmethod
    def _from_data_dict(cls, data: dict[str, Any]) -> PerceptionFrame:
        return cls(**data)


class ZmqPublisher:
    """Thin context-managed ZeroMQ PUB socket with single-frame payloads."""

    def __init__(
        self,
        address: str,
        *,
        bind: bool = True,
        hwm: int = 1000,
        context: zmq.Context | None = None,
    ) -> None:
        self._owns_context = context is None
        self._ctx = context if context is not None else zmq.Context()
        self._sock: zmq.Socket | None = None
        try:
            self._sock = self._ctx.socket(zmq.PUB)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.setsockopt(zmq.SNDHWM, hwm)
            if bind:
                self._sock.bind(address)
            else:
                self._sock.connect(address)
        except Exception:
            self.close()
            raise

    @property
    def last_endpoint(self) -> str:
        if self._sock is None:
            raise RuntimeError("Publisher socket is closed")
        return self._sock.getsockopt_string(zmq.LAST_ENDPOINT)

    def send(self, msg: _JsonMessage) -> None:
        if self._sock is None:
            raise RuntimeError("Publisher socket is closed")
        self._sock.send(msg.to_bytes())

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None
        if self._owns_context:
            self._ctx.term()

    def __enter__(self) -> ZmqPublisher:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class ZmqSubscriber:
    """Thin context-managed ZeroMQ SUB socket supporting single-frame CONFLATE.

    Uses single-frame messages exclusively so ``CONFLATE=1`` behaves properly.
    """

    def __init__(
        self,
        address: str,
        *,
        bind: bool = False,
        conflate: bool = True,
        hwm: int = 1000,
        context: zmq.Context | None = None,
    ) -> None:
        self._owns_context = context is None
        self._ctx = context if context is not None else zmq.Context()
        self._sock: zmq.Socket | None = None
        try:
            self._sock = self._ctx.socket(zmq.SUB)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.setsockopt(zmq.RCVHWM, hwm)
            if conflate:
                # Must be set before connect/bind for ZeroMQ to retain only latest frame.
                self._sock.setsockopt(zmq.CONFLATE, 1)
            self._sock.setsockopt(zmq.SUBSCRIBE, b"")
            if bind:
                self._sock.bind(address)
            else:
                self._sock.connect(address)
        except Exception:
            self.close()
            raise

    @property
    def last_endpoint(self) -> str:
        if self._sock is None:
            raise RuntimeError("Subscriber socket is closed")
        return self._sock.getsockopt_string(zmq.LAST_ENDPOINT)

    def recv_bytes(self, timeout_ms: int | None = None) -> bytes | None:
        """Receive one frame, waiting up to ``timeout_ms`` (``None`` = block)."""
        if self._sock is None:
            raise RuntimeError("Subscriber socket is closed")
        if timeout_ms is None:
            return self._sock.recv()
        if isinstance(timeout_ms, bool) or not isinstance(timeout_ms, int) or timeout_ms < 0:
            raise ValueError(f"timeout_ms must be a non-negative int or None, got {timeout_ms!r}")
        if timeout_ms == 0:
            try:
                return self._sock.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                return None
        if self._sock.poll(timeout_ms, zmq.POLLIN) == 0:
            return None
        try:
            return self._sock.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return None

    def recv(self, msg_cls: type[_T], timeout_ms: int | None = None) -> _T | None:
        raw = self.recv_bytes(timeout_ms=timeout_ms)
        if raw is None:
            return None
        return msg_cls.from_bytes(raw)

    def recv_latest(self, msg_cls: type[_T], *, max_drain: int = 1024) -> _T | None:
        """Drain up to ``max_drain`` queued frames non-blockingly and return the newest."""
        if max_drain < 1:
            raise ValueError(f"max_drain must be >= 1, got {max_drain}")
        latest_raw: bytes | None = None
        for _ in range(max_drain):
            raw = self.recv_bytes(timeout_ms=0)
            if raw is None:
                break
            latest_raw = raw
        if latest_raw is None:
            return None
        return msg_cls.from_bytes(latest_raw)

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close(linger=0)
            self._sock = None
        if self._owns_context:
            self._ctx.term()

    def __enter__(self) -> ZmqSubscriber:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

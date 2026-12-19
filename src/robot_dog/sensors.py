"""Noisy proprioceptive sensor modeling and fixed-step latency buffering."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Generic, TypeVar

import mujoco
import numpy as np

from robot_dog.config import JOINT_NAMES
from robot_dog.protocol import SensorState

_T = TypeVar("_T")


def _validate_nonneg_finite(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return fval


@dataclass(frozen=True)
class NoiseConfig:
    """Gaussian sensor noise standard deviations (SI units)."""

    enabled: bool = True
    quat_angle_std: float = 0.005  # rad
    gyro_std: float = 0.02  # rad/s
    accel_std: float = 0.05  # m/s^2
    joint_pos_std: float = 0.005  # rad
    joint_vel_std: float = 0.05  # rad/s

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError(f"enabled must be a bool, got {type(self.enabled).__name__}")
        for name in ("quat_angle_std", "gyro_std", "accel_std", "joint_pos_std", "joint_vel_std"):
            object.__setattr__(self, name, _validate_nonneg_finite(name, getattr(self, name)))


class LatencyBuffer(Generic[_T]):
    """Fixed-step FIFO delay queue for simulating sensor/link latency.

    When ``delay_steps == 0``, samples pass through immediately. For
    ``delay_steps > 0``, during bootstrap (before the buffer fills) the oldest
    pushed sample is returned so streaming callers never receive ``None``.
    """

    def __init__(self, delay_steps: int = 1) -> None:
        if isinstance(delay_steps, bool) or not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError(f"delay_steps must be an int >= 0, got {delay_steps!r}")
        self._delay_steps = delay_steps
        self._buf: deque[_T] = deque()

    @property
    def delay_steps(self) -> int:
        return self._delay_steps

    def push_and_pop(self, item: _T) -> _T:
        if self._delay_steps == 0:
            return item
        self._buf.append(item)
        if len(self._buf) > self._delay_steps:
            return self._buf.popleft()
        return self._buf[0]

    def reset(self) -> None:
        self._buf.clear()


class ProprioceptiveSensorSuite:
    """Reads IMU + joint encoder readings strictly matching ``SensorState``.

    Never reads world position, world linear velocity, or surface friction.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        noise: NoiseConfig | None = None,
        seed: int = 0,
    ) -> None:
        self._model = model
        self._noise = noise if noise is not None else NoiseConfig()
        self._rng = np.random.default_rng(seed)

        imu_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
        if imu_id < 0:
            raise ValueError("Model must define an 'imu' site")
        self._imu_id = imu_id

        qpos_adrs: list[int] = []
        dof_adrs: list[int] = []
        for jname in JOINT_NAMES:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Model missing expected joint {jname!r}")
            qpos_adrs.append(int(model.jnt_qposadr[jid]))
            dof_adrs.append(int(model.jnt_dofadr[jid]))
        self._qpos_adrs = np.asarray(qpos_adrs, dtype=np.intp)
        self._dof_adrs = np.asarray(dof_adrs, dtype=np.intp)

        self._quat_buf = np.zeros(4, dtype=np.float64)
        self._vel6_buf = np.zeros(6, dtype=np.float64)
        self._acc6_buf = np.zeros(6, dtype=np.float64)

    def read(self, data: mujoco.MjData, *, seq: int, wall_time: float) -> SensorState:
        """Sample noisy proprioceptive readings from MuJoCo state."""
        model = self._model
        # Bring kinematics, velocities, and accelerations to exact consistency at data.time
        # (mj_step leaves site_xmat/cvel/qacc at t while qpos/qvel/time advance to t + dt).
        mujoco.mj_forward(model, data)
        mujoco.mj_rnePostConstraint(model, data)

        mujoco.mju_mat2Quat(self._quat_buf, data.site_xmat[self._imu_id])
        quat = self._quat_buf.copy()
        if self._noise.enabled and self._noise.quat_angle_std > 0.0:
            rot_vec = self._rng.normal(0.0, self._noise.quat_angle_std, size=3)
            dq = np.zeros(4, dtype=np.float64)
            mujoco.mju_axisAngle2Quat(dq, rot_vec, float(np.linalg.norm(rot_vec)))
            perturbed = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(perturbed, quat, dq)
            quat = perturbed
        qnorm = float(np.linalg.norm(quat))
        if qnorm > 0.0:
            quat /= qnorm
        else:
            quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        mujoco.mj_objectVelocity(
            model, data, mujoco.mjtObj.mjOBJ_SITE, self._imu_id, self._vel6_buf, 1
        )
        gyro = self._vel6_buf[:3].copy()

        mujoco.mj_objectAcceleration(
            model, data, mujoco.mjtObj.mjOBJ_SITE, self._imu_id, self._acc6_buf, 1
        )
        # MuJoCo's mj_objectAcceleration (after mj_rnePostConstraint) returns proper
        # acceleration in the local site frame, already including -gravity:
        #   at rest upright -> (0, 0, +9.81); in free fall -> (0, 0, 0).
        accel = self._acc6_buf[3:6].copy()

        joint_pos = data.qpos[self._qpos_adrs].copy()
        joint_vel = data.qvel[self._dof_adrs].copy()

        if self._noise.enabled:
            if self._noise.gyro_std > 0.0:
                gyro += self._rng.normal(0.0, self._noise.gyro_std, size=3)
            if self._noise.accel_std > 0.0:
                accel += self._rng.normal(0.0, self._noise.accel_std, size=3)
            if self._noise.joint_pos_std > 0.0:
                joint_pos += self._rng.normal(0.0, self._noise.joint_pos_std, size=joint_pos.shape)
            if self._noise.joint_vel_std > 0.0:
                joint_vel += self._rng.normal(0.0, self._noise.joint_vel_std, size=joint_vel.shape)

        return SensorState(
            seq=seq,
            sim_time=float(data.time),
            wall_time=wall_time,
            imu_quat=tuple(float(v) for v in quat),  # type: ignore[arg-type]
            imu_gyro=tuple(float(v) for v in gyro),  # type: ignore[arg-type]
            imu_accel=tuple(float(v) for v in accel),  # type: ignore[arg-type]
            joint_pos=tuple(float(v) for v in joint_pos),
            joint_vel=tuple(float(v) for v in joint_vel),
        )

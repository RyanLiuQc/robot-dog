"""Proprioceptive state estimator and 45-dim RL observation builder.

IMPORTANT: This module MUST NOT import ``mujoco`` so the onboard controller
process stays strictly decoupled from the simulator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from robot_dog.config import (
    ACTION_DIM,
    DEFAULT_JOINT_ANGLES,
    MAX_OBS_HISTORY_LEN,
    MAX_TILT_RAD,
    NUM_JOINTS,
    OBS_DIM,
)
from robot_dog.protocol import SensorState

_DEFAULT_Q = np.asarray(DEFAULT_JOINT_ANGLES, dtype=np.float64)


def quat_to_projected_gravity(quat: tuple[float, float, float, float]) -> np.ndarray:
    """Rotate world gravity ``(0, 0, -1)`` into the body/IMU frame using ``(w, x, y, z)``.

    Returns a unit vector ``(3,)`` equal to ``R(q).T @ [0, 0, -1]``.
    """
    q = np.asarray(quat, dtype=np.float64)
    if q.shape != (4,) or not np.all(np.isfinite(q)):
        raise ValueError(f"quat must be 4 finite floats, got {quat!r}")
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("quat must have finite non-zero norm")
    w, x, y, z = q / norm
    gx = 2.0 * (w * y - x * z)
    gy = -2.0 * (y * z + w * x)
    gz = 2.0 * (x * x + y * y) - 1.0
    return np.array([gx, gy, gz], dtype=np.float64)


def tilt_from_projected_gravity(proj_g: np.ndarray) -> float:
    """Compute tilt angle (radians) from upright given projected gravity vector."""
    arr = np.asarray(proj_g, dtype=np.float64)
    if arr.shape != (3,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"proj_g must be shape (3,) finite, got {proj_g!r}")
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError("proj_g must have finite non-zero norm")
    cos_theta = float(np.clip(-arr[2] / norm, -1.0, 1.0))
    return float(math.acos(cos_theta))


@dataclass(frozen=True)
class StateEstimate:
    """Filtered proprioceptive estimate and packed 45-dim float32 policy observation."""

    projected_gravity: np.ndarray
    gyro: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    tilt_rad: float
    is_fallen: bool
    obs: np.ndarray


class ObsHistoryBuffer:
    """Fixed-length newest-first observation history stack ``[t, t-1, ..., t-(H-1)]``."""

    def __init__(self, history_len: int = 1, frame_dim: int = OBS_DIM) -> None:
        if (
            isinstance(history_len, bool)
            or not isinstance(history_len, int)
            or not (1 <= history_len <= MAX_OBS_HISTORY_LEN)
        ):
            raise ValueError(
                f"history_len must be an int in [1, {MAX_OBS_HISTORY_LEN}], got {history_len!r}"
            )
        if isinstance(frame_dim, bool) or not isinstance(frame_dim, int) or frame_dim < 1:
            raise ValueError(f"frame_dim must be an int >= 1, got {frame_dim!r}")
        self._history_len = history_len
        self._frame_dim = frame_dim
        self._buffer: np.ndarray | None = None

    @property
    def history_len(self) -> int:
        return self._history_len

    @property
    def frame_dim(self) -> int:
        return self._frame_dim

    @property
    def total_dim(self) -> int:
        return self._history_len * self._frame_dim

    def reset(self) -> None:
        self._buffer = None

    def push(self, frame: np.ndarray) -> np.ndarray:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.shape != (self._frame_dim,) or not np.all(np.isfinite(arr)):
            raise ValueError(
                f"frame must have shape ({self._frame_dim},) with finite values, "
                f"got shape={arr.shape}"
            )
        if self._buffer is None:
            self._buffer = np.tile(arr, self._history_len).astype(np.float32, copy=False)
        elif self._history_len > 1:
            self._buffer[self._frame_dim :] = self._buffer[: -self._frame_dim]
            self._buffer[: self._frame_dim] = arr
        else:
            self._buffer = arr.copy()
        return self._buffer.copy()

    def current(self) -> np.ndarray | None:
        if self._buffer is None:
            return None
        return self._buffer.copy()


class StateEstimator:
    """Builds strictly proprioceptive state estimates and RL observations (500 Hz).

    Observation layout (``OBS_DIM = 45``, float32):
      - ``[0:3]``   gyro (rad/s, optional EMA)
      - ``[3:6]``   projected gravity (unit body-frame vector)
      - ``[6:9]``   commanded velocity ``(vx, vy, yaw_rate)``
      - ``[9:21]``  ``joint_pos - DEFAULT_JOINT_ANGLES`` (rad)
      - ``[21:33]`` ``joint_vel`` (rad/s, optional EMA)
      - ``[33:45]`` ``last_action``
    """

    def __init__(
        self,
        *,
        ema_alpha: float = 1.0,
        max_tilt_rad: float = MAX_TILT_RAD,
        recovery_tilt_ratio: float = 0.8,
        recovery_hold_ticks: int = 10,
    ) -> None:
        if (
            isinstance(ema_alpha, bool)
            or not isinstance(ema_alpha, (int, float))
            or not math.isfinite(ema_alpha)
            or not (0.0 < float(ema_alpha) <= 1.0)
        ):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha!r}")
        if (
            isinstance(max_tilt_rad, bool)
            or not isinstance(max_tilt_rad, (int, float))
            or not math.isfinite(max_tilt_rad)
            or not (0.0 < float(max_tilt_rad) <= math.pi)
        ):
            raise ValueError(f"max_tilt_rad must be in (0, pi], got {max_tilt_rad!r}")
        if (
            isinstance(recovery_tilt_ratio, bool)
            or not isinstance(recovery_tilt_ratio, (int, float))
            or not math.isfinite(recovery_tilt_ratio)
            or not (0.0 < float(recovery_tilt_ratio) < 1.0)
        ):
            raise ValueError(
                f"recovery_tilt_ratio must be in (0, 1), got {recovery_tilt_ratio!r}"
            )
        if (
            isinstance(recovery_hold_ticks, bool)
            or not isinstance(recovery_hold_ticks, int)
            or recovery_hold_ticks < 1
        ):
            raise ValueError(
                f"recovery_hold_ticks must be an int >= 1, got {recovery_hold_ticks!r}"
            )

        self._ema_alpha = float(ema_alpha)
        self._max_tilt_rad = float(max_tilt_rad)
        self._recovery_tilt_rad = self._max_tilt_rad * float(recovery_tilt_ratio)
        self._recovery_hold_ticks = recovery_hold_ticks
        self._is_fallen = False
        self._upright_streak = 0
        self._filtered_gyro: np.ndarray | None = None
        self._filtered_joint_vel: np.ndarray | None = None

    @property
    def ema_alpha(self) -> float:
        return self._ema_alpha

    @property
    def max_tilt_rad(self) -> float:
        return self._max_tilt_rad

    def reset(self) -> None:
        self._filtered_gyro = None
        self._filtered_joint_vel = None
        self._is_fallen = False
        self._upright_streak = 0

    def update(
        self,
        sensor: SensorState,
        velocity_cmd: tuple[float, float, float],
        last_action: np.ndarray,
    ) -> StateEstimate:
        cmd = np.asarray(velocity_cmd, dtype=np.float64)
        if cmd.shape != (3,) or not np.all(np.isfinite(cmd)):
            raise ValueError(f"velocity_cmd must be 3 finite floats, got {velocity_cmd!r}")

        act = np.asarray(last_action, dtype=np.float64)
        if act.shape != (ACTION_DIM,) or not np.all(np.isfinite(act)):
            raise ValueError(f"last_action must be shape ({ACTION_DIM},) finite")

        proj_g = quat_to_projected_gravity(sensor.imu_quat)
        tilt_rad = tilt_from_projected_gravity(proj_g)

        raw_gyro = np.asarray(sensor.imu_gyro, dtype=np.float64)
        raw_q = np.asarray(sensor.joint_pos, dtype=np.float64)
        raw_dq = np.asarray(sensor.joint_vel, dtype=np.float64)
        if not (
            raw_gyro.shape == (3,)
            and raw_q.shape == (NUM_JOINTS,)
            and raw_dq.shape == (NUM_JOINTS,)
            and np.all(np.isfinite(raw_gyro))
            and np.all(np.isfinite(raw_q))
            and np.all(np.isfinite(raw_dq))
        ):
            raise ValueError("Sensor arrays must have expected shapes and finite values")

        if self._filtered_gyro is None or self._ema_alpha == 1.0:
            gyro = raw_gyro.copy()
            joint_vel = raw_dq.copy()
        else:
            a = self._ema_alpha
            gyro = a * raw_gyro + (1.0 - a) * self._filtered_gyro
            joint_vel = a * raw_dq + (1.0 - a) * self._filtered_joint_vel

        q_rel = raw_q - _DEFAULT_Q
        obs = np.empty(OBS_DIM, dtype=np.float32)
        obs[0:3] = gyro
        obs[3:6] = proj_g
        obs[6:9] = cmd
        obs[9 : 9 + NUM_JOINTS] = q_rel
        obs[9 + NUM_JOINTS : 9 + 2 * NUM_JOINTS] = joint_vel
        obs[9 + 2 * NUM_JOINTS : OBS_DIM] = act
        if not np.all(np.isfinite(obs)):
            raise ValueError("Constructed observation contains non-finite values")

        # Commit filter and fall-hysteresis state only after all validation succeeds.
        self._filtered_gyro = gyro.copy()
        self._filtered_joint_vel = joint_vel.copy()
        if not self._is_fallen:
            if tilt_rad > self._max_tilt_rad:
                self._is_fallen = True
                self._upright_streak = 0
        else:
            if tilt_rad < self._recovery_tilt_rad:
                self._upright_streak += 1
                if self._upright_streak >= self._recovery_hold_ticks:
                    self._is_fallen = False
                    self._upright_streak = 0
            else:
                self._upright_streak = 0

        return StateEstimate(
            projected_gravity=proj_g,
            gyro=gyro,
            joint_pos=raw_q.copy(),
            joint_vel=joint_vel,
            tilt_rad=tilt_rad,
            is_fallen=self._is_fallen,
            obs=obs,
        )

"""Low-level PD actuator torque clamping and controller-heartbeat safety watchdog."""

from __future__ import annotations

import math

import numpy as np

from robot_dog.config import NUM_JOINTS, TORQUE_LIMITS, WATCHDOG_TIMEOUT_S
from robot_dog.protocol import MotorCommand


class Watchdog:
    """Fails safe to limp motors if valid ``MotorCommand`` packets stop arriving."""

    def __init__(self, timeout_s: float = WATCHDOG_TIMEOUT_S) -> None:
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be a positive finite float, got {timeout_s!r}")
        self._timeout_s = float(timeout_s)
        self._last_cmd_time: float | None = None
        self._tripped = False
        self._trip_count = 0
        self._last_cutoff_latency_s: float | None = None

    @property
    def timeout_s(self) -> float:
        return self._timeout_s

    @property
    def tripped(self) -> bool:
        return self._tripped

    @property
    def trip_count(self) -> int:
        return self._trip_count

    @property
    def last_cutoff_latency_s(self) -> float | None:
        return self._last_cutoff_latency_s

    def feed(self, now: float) -> None:
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError(f"now must be a finite float, got {now!r}")
        now_f = float(now)
        if self._last_cmd_time is not None and now_f < self._last_cmd_time:
            raise ValueError(
                f"now ({now_f}) must not move backward past last command time "
                f"({self._last_cmd_time})"
            )
        self._last_cmd_time = now_f
        self._tripped = False

    def check(self, now: float) -> bool:
        """Return ``True`` when commands are fresh, ``False`` when limp mode applies."""
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError(f"now must be a finite float, got {now!r}")
        if self._last_cmd_time is None:
            return False
        age = float(now) - self._last_cmd_time
        if age < 0.0:
            # Fail closed on backward/non-monotonic timestamps.
            if not self._tripped:
                self._tripped = True
                self._trip_count += 1
            return False
        if age > self._timeout_s:
            if not self._tripped:
                self._tripped = True
                self._trip_count += 1
                self._last_cutoff_latency_s = age
            return False
        return True

    def reset(self) -> None:
        self._last_cmd_time = None
        self._tripped = False
        self._trip_count = 0
        self._last_cutoff_latency_s = None


class ActuatorBank:
    """Computes Go2 joint torques with strict hardware limit clamping and metrics."""

    def __init__(self, torque_limits: tuple[float, ...] = TORQUE_LIMITS) -> None:
        if len(torque_limits) != NUM_JOINTS:
            raise ValueError(
                f"torque_limits must have length {NUM_JOINTS}, got {len(torque_limits)}"
            )
        arr = np.asarray(torque_limits, dtype=np.float64)
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError("torque_limits entries must be finite and > 0")
        self._torque_limits = arr
        self._total_joint_steps = 0
        self._saturated_joint_steps = 0

    @property
    def torque_limits(self) -> np.ndarray:
        return self._torque_limits.copy()

    @property
    def total_joint_steps(self) -> int:
        return self._total_joint_steps

    @property
    def saturated_joint_steps(self) -> int:
        return self._saturated_joint_steps

    @property
    def saturation_rate(self) -> float:
        if self._total_joint_steps == 0:
            return 0.0
        return self._saturated_joint_steps / self._total_joint_steps

    def reset_metrics(self) -> None:
        self._total_joint_steps = 0
        self._saturated_joint_steps = 0

    def compute_torques(
        self,
        q: np.ndarray,
        dq: np.ndarray,
        cmd: MotorCommand | None,
        *,
        watchdog_ok: bool,
    ) -> np.ndarray:
        """Compute clamped motor torques (Nm), returning zeros when limp."""
        if cmd is None or not watchdog_ok or not cmd.enable:
            return np.zeros(NUM_JOINTS, dtype=np.float64)

        q_arr = np.asarray(q, dtype=np.float64)
        dq_arr = np.asarray(dq, dtype=np.float64)
        if q_arr.shape != (NUM_JOINTS,) or dq_arr.shape != (NUM_JOINTS,):
            raise ValueError(
                f"q and dq must have shape ({NUM_JOINTS},), got {q_arr.shape} and {dq_arr.shape}"
            )

        target = np.asarray(cmd.target_pos, dtype=np.float64)
        kp = np.asarray(cmd.kp, dtype=np.float64)
        kd = np.asarray(cmd.kd, dtype=np.float64)
        ff = np.asarray(cmd.torque_ff, dtype=np.float64)

        tau_raw = kp * (target - q_arr) - kd * dq_arr + ff
        if not np.all(np.isfinite(tau_raw)):
            return np.zeros(NUM_JOINTS, dtype=np.float64)
        self._total_joint_steps += NUM_JOINTS
        self._saturated_joint_steps += int(np.count_nonzero(np.abs(tau_raw) > self._torque_limits))
        return np.clip(tau_raw, -self._torque_limits, self._torque_limits)

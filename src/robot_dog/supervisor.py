"""Hierarchical Skill Supervisor FSM and smooth policy-handoff blender.

IMPORTANT: This module MUST NOT import ``mujoco`` or ``jax`` so the onboard
controller stays strictly decoupled from the simulator and training stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from robot_dog.config import (
    CONTROL_DT,
    MAX_TILT_RAD,
    NUM_JOINTS,
    RECOVERY_HOLD_TICKS,
    RECOVERY_MAX_DURATION_S,
    RECOVERY_MAX_GYRO_RAD_S,
    RECOVERY_UPRIGHT_TILT_RAD,
    SKILL_HANDOFF_DURATION_S,
)


class SkillState(str, Enum):
    """High-level onboard skill state."""

    IDLE = "IDLE"
    TROT = "TROT"
    RECOVER = "RECOVER"
    ESTOP = "ESTOP"


@dataclass(frozen=True)
class SkillTransition:
    """Audit record of a single skill state transition."""

    timestamp: float
    from_state: SkillState
    to_state: SkillState
    reason: str


@dataclass(frozen=True)
class SupervisorConfig:
    """Thresholds, hysteresis, and handoff settings for ``SkillSupervisor``."""

    has_recovery_policy: bool = False
    fall_tilt_rad: float = MAX_TILT_RAD
    upright_tilt_rad: float = RECOVERY_UPRIGHT_TILT_RAD
    max_settle_gyro: float = RECOVERY_MAX_GYRO_RAD_S
    recover_hold_ticks: int = RECOVERY_HOLD_TICKS
    max_recovery_s: float = RECOVERY_MAX_DURATION_S
    cmd_deadband: float = 0.02
    handoff_ticks: int = round(SKILL_HANDOFF_DURATION_S / CONTROL_DT)

    def __post_init__(self) -> None:
        if not isinstance(self.has_recovery_policy, bool):
            raise ValueError("has_recovery_policy must be a bool")
        for name in (
            "fall_tilt_rad",
            "upright_tilt_rad",
            "max_settle_gyro",
            "max_recovery_s",
            "cmd_deadband",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite float, got {val!r}")
        if not (0.0 < self.upright_tilt_rad < self.fall_tilt_rad <= math.pi):
            raise ValueError(
                f"Expected 0 < upright_tilt_rad ({self.upright_tilt_rad}) "
                f"< fall_tilt_rad ({self.fall_tilt_rad}) <= pi"
            )
        if self.max_settle_gyro <= 0.0:
            raise ValueError(f"max_settle_gyro must be > 0, got {self.max_settle_gyro!r}")
        if self.max_recovery_s <= 0.0:
            raise ValueError(f"max_recovery_s must be > 0, got {self.max_recovery_s!r}")
        if self.cmd_deadband < 0.0:
            raise ValueError(f"cmd_deadband must be >= 0, got {self.cmd_deadband!r}")
        if (
            isinstance(self.recover_hold_ticks, bool)
            or not isinstance(self.recover_hold_ticks, int)
            or self.recover_hold_ticks < 1
        ):
            raise ValueError(
                f"recover_hold_ticks must be an int >= 1, got {self.recover_hold_ticks!r}"
            )
        if (
            isinstance(self.handoff_ticks, bool)
            or not isinstance(self.handoff_ticks, int)
            or self.handoff_ticks < 0
        ):
            raise ValueError(f"handoff_ticks must be an int >= 0, got {self.handoff_ticks!r}")


class SkillSupervisor:
    """Deterministic FSM coordinating ``IDLE <-> TROT <-> RECOVER <-> ESTOP``."""

    def __init__(self, config: SupervisorConfig | None = None) -> None:
        self.config = config if config is not None else SupervisorConfig()
        self._state = SkillState.IDLE
        self._estop_latched = False
        self._recover_start_time: float | None = None
        self._upright_streak = 0
        self._recovery_attempts = 0
        self._recovery_successes = 0
        self._transitions: list[SkillTransition] = []

    @property
    def state(self) -> SkillState:
        return self._state

    @property
    def estop_latched(self) -> bool:
        return self._estop_latched

    @property
    def recovery_attempts(self) -> int:
        return self._recovery_attempts

    @property
    def recovery_successes(self) -> int:
        return self._recovery_successes

    @property
    def transitions(self) -> tuple[SkillTransition, ...]:
        return tuple(self._transitions)

    def _transition(self, now: float, to_state: SkillState, reason: str) -> None:
        if to_state == self._state:
            return
        self._transitions.append(
            SkillTransition(
                timestamp=float(now),
                from_state=self._state,
                to_state=to_state,
                reason=reason,
            )
        )
        self._state = to_state

    def reset(self, now: float | None = None, reason: str = "reset") -> None:
        """Reset transient timers/streaks without clearing a latched emergency stop."""
        self._recover_start_time = None
        self._upright_streak = 0
        if not self._estop_latched:
            if now is not None and self._state != SkillState.IDLE:
                self._transition(now, SkillState.IDLE, reason)
            else:
                self._state = SkillState.IDLE

    def clear_estop(self, now: float = 0.0) -> None:
        """Explicitly clear latched e-stop and transition ``ESTOP -> IDLE``."""
        self._estop_latched = False
        self._recover_start_time = None
        self._upright_streak = 0
        if self._state == SkillState.ESTOP:
            self._transition(now, SkillState.IDLE, "estop_cleared")

    def _desired_loco_state(self, cmd_vel: tuple[float, float, float]) -> SkillState:
        vx, vy, yaw = cmd_vel
        if max(abs(vx), abs(vy), abs(yaw)) > self.config.cmd_deadband:
            return SkillState.TROT
        return SkillState.IDLE

    def update(
        self,
        *,
        now: float,
        tilt_rad: float,
        gyro_norm: float,
        is_fallen: bool,
        cmd_vel: tuple[float, float, float],
        emergency_stop: bool,
    ) -> tuple[SkillState, bool]:
        """Advance FSM one tick and return ``(state, policy_switched)``."""
        if not (math.isfinite(now) and math.isfinite(tilt_rad) and math.isfinite(gyro_norm)):
            raise ValueError("Supervisor inputs now, tilt_rad, and gyro_norm must be finite")

        prev_state = self._state

        # E-stop supremacy: immediately override any skill including RECOVER.
        if emergency_stop:
            self._estop_latched = True
            self._recover_start_time = None
            self._upright_streak = 0
            self._transition(now, SkillState.ESTOP, "emergency_stop")
            return self._state, False

        if self._state == SkillState.ESTOP:
            if self._estop_latched:
                return self._state, False
            # Non-latched tilt fault (no recovery policy mode): symmetric exit check.
            if (not is_fallen) and (tilt_rad <= self.config.fall_tilt_rad):
                target = self._desired_loco_state(cmd_vel)
                self._transition(now, target, "tilt_recovered")
                return self._state, True
            return self._state, False

        if self._state == SkillState.RECOVER:
            if self._recover_start_time is None:
                self._recover_start_time = now
            if (now - self._recover_start_time) > self.config.max_recovery_s:
                self._estop_latched = True
                self._recover_start_time = None
                self._upright_streak = 0
                self._transition(now, SkillState.ESTOP, "recovery_timeout")
                return self._state, False

            if tilt_rad < self.config.upright_tilt_rad and gyro_norm < self.config.max_settle_gyro:
                self._upright_streak += 1
                if self._upright_streak >= self.config.recover_hold_ticks:
                    self._recovery_successes += 1
                    self._recover_start_time = None
                    self._upright_streak = 0
                    target = self._desired_loco_state(cmd_vel)
                    self._transition(now, target, "recovered_upright")
                    return self._state, True
            else:
                self._upright_streak = 0
            return self._state, False

        # IDLE or TROT: when a recovery policy is active, SkillSupervisor owns the
        # full fall/upright hysteresis so estimator.is_fallen cannot cause re-entry flicker.
        fall_trigger = (
            tilt_rad > self.config.fall_tilt_rad
            if self.config.has_recovery_policy
            else (is_fallen or tilt_rad > self.config.fall_tilt_rad)
        )
        if fall_trigger:
            if self.config.has_recovery_policy:
                self._recovery_attempts += 1
                self._recover_start_time = now
                self._upright_streak = 0
                self._transition(now, SkillState.RECOVER, "fall_detected")
                return self._state, True
            self._transition(now, SkillState.ESTOP, "tilt_fault")
            return self._state, False

        target = self._desired_loco_state(cmd_vel)
        if target != prev_state:
            reason = "cmd_active" if target == SkillState.TROT else "cmd_zero"
            self._transition(now, target, reason)
        return self._state, False


class TargetSmoother:
    """Linear target/gain blender to prevent torque discontinuities on policy handoff."""

    def __init__(self, handoff_ticks: int = 0) -> None:
        if (
            isinstance(handoff_ticks, bool)
            or not isinstance(handoff_ticks, int)
            or handoff_ticks < 0
        ):
            raise ValueError(f"handoff_ticks must be an int >= 0, got {handoff_ticks!r}")
        self._handoff_ticks = handoff_ticks
        self._remaining = 0
        self._from_target: tuple[float, ...] | None = None
        self._from_kp: float = 0.0
        self._from_kd: float = 0.0

    @property
    def active(self) -> bool:
        return self._remaining > 0

    def reset(self) -> None:
        self._remaining = 0
        self._from_target = None

    def start_blend(
        self,
        from_target: tuple[float, ...],
        from_kp: float,
        from_kd: float,
    ) -> None:
        if len(from_target) != NUM_JOINTS:
            raise ValueError(f"from_target must have length {NUM_JOINTS}")
        if self._handoff_ticks == 0:
            self.reset()
            return
        self._from_target = tuple(float(v) for v in from_target)
        self._from_kp = float(from_kp)
        self._from_kd = float(from_kd)
        self._remaining = self._handoff_ticks

    def apply(
        self,
        target_pos: tuple[float, ...],
        kp: float,
        kd: float,
    ) -> tuple[tuple[float, ...], float, float]:
        if self._remaining <= 0 or self._from_target is None:
            return target_pos, float(kp), float(kd)
        step = self._handoff_ticks - self._remaining + 1
        alpha = step / self._handoff_ticks
        inv = 1.0 - alpha
        blended_target = tuple(
            inv * a + alpha * b for a, b in zip(self._from_target, target_pos, strict=True)
        )
        blended_kp = inv * self._from_kp + alpha * float(kp)
        blended_kd = inv * self._from_kd + alpha * float(kd)
        self._remaining -= 1
        if self._remaining == 0:
            self._from_target = None
        return blended_target, blended_kp, blended_kd

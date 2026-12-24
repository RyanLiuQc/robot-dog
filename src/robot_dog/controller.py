"""Decoupled onboard controller process: 500 Hz estimator, 50 Hz ONNX policy, safety checks.

IMPORTANT: This module MUST NOT import ``mujoco`` and MUST NOT subscribe to
``disturbance_addr`` or ``telemetry_addr``. It receives only noisy
proprioceptive ``SensorState`` packets and operator ``VelocityCommand`` packets.
"""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import zmq

from robot_dog.config import (
    ACTION_DIM,
    CONTROL_DT,
    DEFAULT_JOINT_ANGLES,
    DEFAULT_KD,
    DEFAULT_KP,
    MAX_TILT_RAD,
    NUM_JOINTS,
    OPERATOR_TIMEOUT_S,
    POLICY_DECIMATION,
    RECOVERY_HOLD_TICKS,
    RECOVERY_MAX_DURATION_S,
    SKILL_HANDOFF_DURATION_S,
    WATCHDOG_TIMEOUT_S,
    ZmqEndpoints,
)
from robot_dog.estimator import ObsHistoryBuffer, StateEstimator
from robot_dog.policy import OnnxPolicy, action_to_target_pos
from robot_dog.protocol import (
    MotorCommand,
    SensorState,
    VelocityCommand,
    ZmqPublisher,
    ZmqSubscriber,
)
from robot_dog.supervisor import (
    SkillState,
    SkillSupervisor,
    SkillTransition,
    SupervisorConfig,
    TargetSmoother,
)
from robot_dog.training_spec import validate_onnx_metadata


@dataclass(frozen=True)
class ControllerConfig:
    """Configuration bundle for ``OnboardController``."""

    policy_path: Path
    endpoints: ZmqEndpoints = field(default_factory=ZmqEndpoints)
    kp: float = DEFAULT_KP
    kd: float = DEFAULT_KD
    recover_policy_path: Path | None = None
    recover_kp: float | None = None
    recover_kd: float | None = None
    handoff_duration_s: float = SKILL_HANDOFF_DURATION_S
    max_recovery_s: float = RECOVERY_MAX_DURATION_S
    recover_hold_ticks: int = RECOVERY_HOLD_TICKS
    policy_decimation: int = POLICY_DECIMATION
    sensor_timeout_s: float = WATCHDOG_TIMEOUT_S
    operator_timeout_s: float = OPERATOR_TIMEOUT_S
    max_tilt_rad: float = MAX_TILT_RAD
    ema_alpha: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "policy_path", Path(self.policy_path))
        if self.recover_policy_path is not None:
            object.__setattr__(self, "recover_policy_path", Path(self.recover_policy_path))
        for name, allow_zero in (
            ("kp", True),
            ("kd", True),
            ("handoff_duration_s", True),
            ("max_recovery_s", False),
            ("sensor_timeout_s", False),
            ("operator_timeout_s", False),
            ("max_tilt_rad", False),
            ("ema_alpha", False),
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite float, got {val!r}")
            if allow_zero and val < 0.0:
                raise ValueError(f"{name} must be >= 0, got {val!r}")
            if not allow_zero and val <= 0.0:
                raise ValueError(f"{name} must be > 0, got {val!r}")
        for opt_gain in ("recover_kp", "recover_kd"):
            val = getattr(self, opt_gain)
            if val is not None and (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or val < 0.0
            ):
                raise ValueError(f"{opt_gain} must be finite >= 0 or None, got {val!r}")
        if (
            isinstance(self.recover_hold_ticks, bool)
            or not isinstance(self.recover_hold_ticks, int)
            or self.recover_hold_ticks < 1
        ):
            raise ValueError(
                f"recover_hold_ticks must be an int >= 1, got {self.recover_hold_ticks!r}"
            )
        if self.max_tilt_rad > math.pi:
            raise ValueError(f"max_tilt_rad must be in (0, pi], got {self.max_tilt_rad!r}")
        if self.ema_alpha > 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {self.ema_alpha!r}")
        if (
            isinstance(self.policy_decimation, bool)
            or not isinstance(self.policy_decimation, int)
            or self.policy_decimation < 1
        ):
            raise ValueError(
                f"policy_decimation must be an int >= 1, got {self.policy_decimation!r}"
            )


@dataclass(frozen=True)
class ControllerMetrics:
    """Timing and safety metrics collected by ``OnboardController``."""

    control_ticks: int
    policy_ticks: int
    control_tick_mean_ms: float
    control_tick_p99_ms: float
    onnx_mean_ms: float
    onnx_p95_ms: float
    onnx_p99_ms: float
    safety_cutoffs: int
    dropped_sensor_packets: int
    dropped_velocity_packets: int
    skill_state: str
    recovery_attempts: int
    recovery_successes: int


class OnboardController:
    """Multi-rate onboard controller decoupled from MuJoCo via ZeroMQ.

    Socket ownership (publishers bind, subscribers connect):
    - ``motor_addr``: PUB (500 Hz ``MotorCommand``)
    - ``sensor_addr``: SUB, ``conflate=True`` (500 Hz ``SensorState``)
    - ``operator_addr``: SUB, ``conflate=True`` (20 Hz ``VelocityCommand``)
    """

    def __init__(self, config: ControllerConfig) -> None:
        self.config = config
        self.estimator = StateEstimator(
            ema_alpha=config.ema_alpha,
            max_tilt_rad=config.max_tilt_rad,
        )
        self.policy = OnnxPolicy(config.policy_path)
        self.policy_meta_gains = validate_onnx_metadata(
            self.policy.metadata,
            expected_obs_dim=self.policy.obs_dim,
            expected_skill="locomotion",
        )
        self._obs_history = ObsHistoryBuffer(history_len=self.policy.obs_history_len)

        self.recover_policy: OnnxPolicy | None = None
        self._recover_obs_history: ObsHistoryBuffer | None = None
        self._recover_kp = float(config.kp)
        self._recover_kd = float(config.kd)
        if config.recover_policy_path is not None:
            rec_pol = OnnxPolicy(config.recover_policy_path)
            rec_gains = validate_onnx_metadata(
                rec_pol.metadata,
                expected_obs_dim=rec_pol.obs_dim,
                expected_skill="recover",
            )
            self.recover_policy = rec_pol
            self._recover_obs_history = ObsHistoryBuffer(history_len=rec_pol.obs_history_len)
            self._recover_kp = (
                rec_gains.get("kp", float(config.kp))
                if config.recover_kp is None
                else float(config.recover_kp)
            )
            self._recover_kd = (
                rec_gains.get("kd", float(config.kd))
                if config.recover_kd is None
                else float(config.recover_kd)
            )

        handoff_ticks = max(0, round(config.handoff_duration_s / CONTROL_DT))
        self.supervisor = SkillSupervisor(
            SupervisorConfig(
                has_recovery_policy=self.recover_policy is not None,
                fall_tilt_rad=config.max_tilt_rad,
                recover_hold_ticks=config.recover_hold_ticks,
                max_recovery_s=config.max_recovery_s,
                handoff_ticks=handoff_ticks,
            )
        )
        self._smoother = TargetSmoother(handoff_ticks=handoff_ticks)

        self._active_kp = float(config.kp)
        self._active_kd = float(config.kd)
        self._zero_ff = (0.0,) * NUM_JOINTS

        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._target_pos: tuple[float, ...] = DEFAULT_JOINT_ANGLES
        self._last_out_target: tuple[float, ...] = DEFAULT_JOINT_ANGLES
        self._last_out_kp: float = float(config.kp)
        self._last_out_kd: float = float(config.kd)

        self._cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._op_cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._nav_cmd_vel: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._control_source: str = "none"
        self._emergency_stop = False
        self._last_vel_seq: int | None = None
        self._last_vel_time: float | None = None
        self._last_nav_seq: int | None = None
        self._last_nav_time: float | None = None
        self._last_nav_timestamp: float | None = None

        self._last_sensor_seq: int | None = None
        self._last_sensor_time: float | None = None
        self._sensor_timed_out = False
        self._force_policy_tick = True

        self._motor_seq = 0
        self._control_ticks = 0
        self._policy_ticks = 0
        self._was_safe = True
        self._safety_cutoffs = 0
        self._dropped_sensor_packets = 0
        self._dropped_velocity_packets = 0
        self._tick_durations_ms: deque[float] = deque(maxlen=60_000)

        self._ctx: zmq.Context | None = zmq.Context()
        self._motor_pub: ZmqPublisher | None = None
        self._sensor_sub: ZmqSubscriber | None = None
        self._vel_sub: ZmqSubscriber | None = None
        self._nav_sub: ZmqSubscriber | None = None
        try:
            ep = config.endpoints
            self._motor_pub = ZmqPublisher(ep.motor_addr, bind=True, context=self._ctx)
            self._sensor_sub = ZmqSubscriber(
                ep.sensor_addr, bind=False, conflate=True, context=self._ctx
            )
            # conflate=False so a momentary emergency_stop=True cannot be overwritten.
            self._vel_sub = ZmqSubscriber(
                ep.operator_addr, bind=False, conflate=False, context=self._ctx
            )
            self._nav_sub = ZmqSubscriber(
                ep.nav_cmd_addr, bind=False, conflate=True, context=self._ctx
            )
        except Exception:
            self.close()
            raise

    @property
    def control_ticks(self) -> int:
        return self._control_ticks

    @property
    def policy_ticks(self) -> int:
        return self._policy_ticks

    @property
    def safety_cutoffs(self) -> int:
        return self._safety_cutoffs

    @property
    def dropped_sensor_packets(self) -> int:
        return self._dropped_sensor_packets

    @property
    def dropped_velocity_packets(self) -> int:
        return self._dropped_velocity_packets

    @property
    def emergency_stop_latched(self) -> bool:
        return self._emergency_stop or self.supervisor.estop_latched

    @property
    def control_source(self) -> str:
        return self._control_source

    @property
    def skill_state(self) -> SkillState:
        return self.supervisor.state

    @property
    def skill_transitions(self) -> tuple[SkillTransition, ...]:
        return self.supervisor.transitions

    def clear_emergency_stop(self, now: float = 0.0) -> None:
        """Explicitly clear a latched emergency stop and force fresh policy state."""
        self._emergency_stop = False
        self.supervisor.clear_estop(now=now)
        self._reset_policy_state()

    def _reset_policy_state(self) -> None:
        self.estimator.reset()
        self._obs_history.reset()
        if self._recover_obs_history is not None:
            self._recover_obs_history.reset()
        self._smoother.reset()
        self._active_kp = float(self.config.kp)
        self._active_kd = float(self.config.kd)
        self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
        self._target_pos = DEFAULT_JOINT_ANGLES
        self._last_out_target = DEFAULT_JOINT_ANGLES
        self._last_out_kp = float(self.config.kp)
        self._last_out_kd = float(self.config.kd)
        self._force_policy_tick = True

    def _validate_clock(self, now: float | None) -> float:
        if now is None:
            return time.monotonic()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError(f"now must be a finite float or None, got {now!r}")
        return float(now)

    def _check_sensor_timeout(self, clock: float) -> MotorCommand | None:
        if (
            self._last_sensor_time is not None
            and not self._sensor_timed_out
            and (clock - self._last_sensor_time) > self.config.sensor_timeout_s
        ):
            self._sensor_timed_out = True
            self.supervisor.reset(now=clock, reason="sensor_timeout")
            self._reset_policy_state()
            self._record_safety_state(False)
            return self._publish_motor_command(now=clock, enable=False)
        return None

    def _poll_velocity_command(self, now: float, *, max_drain: int = 64) -> None:
        if self._vel_sub is None or self._nav_sub is None:
            raise RuntimeError("OnboardController is closed")
        for _ in range(max_drain):
            raw = self._vel_sub.recv_bytes(timeout_ms=0)
            if raw is None:
                break
            try:
                cmd = VelocityCommand.from_bytes(raw)
            except ValueError:
                self._dropped_velocity_packets += 1
                continue

            vel_stale = (
                self._last_vel_time is None
                or (now - self._last_vel_time) > self.config.operator_timeout_s
            )
            if (
                self._last_vel_seq is not None
                and not vel_stale
                and cmd.seq <= self._last_vel_seq
            ):
                self._dropped_velocity_packets += 1
                continue

            # Latch emergency_stop from Operator ONLY: clear_emergency_stop() re-arms.
            if cmd.emergency_stop:
                self._emergency_stop = True
            self._op_cmd_vel = (cmd.vx, cmd.vy, cmd.yaw_rate)
            self._last_vel_seq = cmd.seq
            self._last_vel_time = now

        # Poll autonomous Navigator commands (lower priority than live Operator input).
        nav_raw = self._nav_sub.recv_bytes(timeout_ms=0)
        if nav_raw is not None:
            try:
                nav_cmd = VelocityCommand.from_bytes(nav_raw)
                nav_stale = (
                    self._last_nav_time is None
                    or (now - self._last_nav_time) > self.config.operator_timeout_s
                )
                is_newer_seq = self._last_nav_seq is None or nav_cmd.seq > self._last_nav_seq
                is_newer_ts = (
                    self._last_nav_timestamp is None
                    or nav_cmd.timestamp > self._last_nav_timestamp
                )
                if is_newer_seq or (nav_stale and is_newer_ts):
                    self._nav_cmd_vel = (nav_cmd.vx, nav_cmd.vy, nav_cmd.yaw_rate)
                    self._last_nav_seq = nav_cmd.seq
                    self._last_nav_time = now
                    self._last_nav_timestamp = nav_cmd.timestamp
                else:
                    self._dropped_velocity_packets += 1
            except ValueError:
                self._dropped_velocity_packets += 1

        op_active = (
            self._last_vel_time is not None
            and (now - self._last_vel_time) <= self.config.operator_timeout_s
        )
        nav_active = (
            self._last_nav_time is not None
            and (now - self._last_nav_time) <= self.config.operator_timeout_s
        )
        if op_active:
            self._cmd_vel = self._op_cmd_vel
            self._control_source = "operator"
        elif nav_active:
            self._cmd_vel = self._nav_cmd_vel
            self._control_source = "navigator"
        else:
            # Decay stale velocity commands to zero; keep emergency_stop latched.
            self._cmd_vel = (0.0, 0.0, 0.0)
            self._control_source = "none"

    def _record_safety_state(self, safe: bool) -> None:
        if self._was_safe and not safe:
            self._safety_cutoffs += 1
        self._was_safe = safe

    def _publish_motor_command(
        self,
        *,
        now: float,
        enable: bool,
        target_pos: tuple[float, ...] | None = None,
        kp: float | None = None,
        kd: float | None = None,
    ) -> MotorCommand:
        if self._motor_pub is None:
            raise RuntimeError("OnboardController is closed")
        eff_target = self._target_pos if target_pos is None else target_pos
        eff_kp = self._active_kp if kp is None else float(kp)
        eff_kd = self._active_kd if kd is None else float(kd)
        cmd = MotorCommand(
            seq=self._motor_seq,
            timestamp=now,
            target_pos=eff_target,
            kp=(eff_kp,) * NUM_JOINTS,
            kd=(eff_kd,) * NUM_JOINTS,
            torque_ff=self._zero_ff,
            enable=enable,
        )
        self._motor_pub.send(cmd)
        self._motor_seq += 1
        return cmd

    def process_sensor(self, sensor: SensorState, now: float | None = None) -> MotorCommand:
        """Process one ``SensorState`` sample: 500 Hz estimator, 50 Hz skill FSM & ONNX policy."""
        t0 = time.perf_counter()
        clock = self._validate_clock(now)

        self._poll_velocity_command(clock)
        prev_skill = self.supervisor.state
        obs_cmd = (0.0, 0.0, 0.0) if prev_skill == SkillState.RECOVER else self._cmd_vel
        estimate = self.estimator.update(sensor, obs_cmd, self._last_action)
        gyro_norm = float(np.linalg.norm(estimate.gyro))

        new_skill, policy_switched = self.supervisor.update(
            now=clock,
            tilt_rad=estimate.tilt_rad,
            gyro_norm=gyro_norm,
            is_fallen=estimate.is_fallen,
            cmd_vel=self._cmd_vel,
            emergency_stop=self._emergency_stop,
        )
        safe = new_skill != SkillState.ESTOP
        self._record_safety_state(safe)

        if policy_switched:
            if new_skill == SkillState.RECOVER:
                self._smoother.start_blend(
                    self._last_out_target, self._last_out_kp, self._last_out_kd
                )
                if self._recover_obs_history is not None:
                    self._recover_obs_history.reset()
                self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
                self._active_kp = self._recover_kp
                self._active_kd = self._recover_kd
                self._force_policy_tick = True
                # Rebuild obs in-place without re-stepping the EMA filter on the same sample.
                rebuilt_obs = estimate.obs.copy()
                rebuilt_obs[6:9] = (0.0, 0.0, 0.0)
                rebuilt_obs[9 + 2 * NUM_JOINTS :] = 0.0
                active_obs = rebuilt_obs
            elif prev_skill == SkillState.RECOVER:
                self._smoother.start_blend(
                    self._last_out_target, self._last_out_kp, self._last_out_kd
                )
                self._obs_history.reset()
                self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
                self._active_kp = float(self.config.kp)
                self._active_kd = float(self.config.kd)
                self._force_policy_tick = True
                rebuilt_obs = estimate.obs.copy()
                rebuilt_obs[6:9] = self._cmd_vel
                rebuilt_obs[9 + 2 * NUM_JOINTS :] = 0.0
                active_obs = rebuilt_obs
            else:
                # Re-arming from non-latched tilt ESTOP: clear stale estimator/action/history.
                self.estimator.reset()
                self._obs_history.reset()
                self._smoother.reset()
                self._last_action = np.zeros(ACTION_DIM, dtype=np.float32)
                self._target_pos = DEFAULT_JOINT_ANGLES
                self._active_kp = float(self.config.kp)
                self._active_kd = float(self.config.kd)
                self._force_policy_tick = True
                estimate = self.estimator.update(sensor, self._cmd_vel, self._last_action)
                active_obs = estimate.obs
        else:
            active_obs = estimate.obs

        run_policy = safe and (
            self._force_policy_tick
            or (self._control_ticks % self.config.policy_decimation == 0)
        )
        if run_policy:
            if new_skill == SkillState.RECOVER and self.recover_policy is not None:
                assert self._recover_obs_history is not None
                active_policy = self.recover_policy
                active_history = self._recover_obs_history
            else:
                active_policy = self.policy
                active_history = self._obs_history
            stacked_obs = active_history.push(active_obs)
            action = active_policy.infer(stacked_obs)
            self._last_action = action
            self._target_pos = action_to_target_pos(
                action,
                action_scale=active_policy.action_scale,
                action_clip=active_policy.action_clip,
            )
            self._policy_ticks += 1
            self._force_policy_tick = False

        if safe:
            out_target, out_kp, out_kd = self._smoother.apply(
                self._target_pos, self._active_kp, self._active_kd
            )
        else:
            out_target, out_kp, out_kd = self._target_pos, self._active_kp, self._active_kd

        self._last_out_target = out_target
        self._last_out_kp = out_kp
        self._last_out_kd = out_kd

        cmd = self._publish_motor_command(
            now=clock,
            enable=safe,
            target_pos=out_target,
            kp=out_kp,
            kd=out_kd,
        )
        self._last_sensor_seq = sensor.seq
        self._last_sensor_time = clock
        self._sensor_timed_out = False
        self._control_ticks += 1

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._tick_durations_ms.append(elapsed_ms)
        return cmd

    def step_once(self, timeout_ms: int = 10, now: float | None = None) -> MotorCommand | None:
        """Wait for one ``SensorState`` frame and emit a ``MotorCommand`` (or limp on timeout)."""
        if self._sensor_sub is None:
            raise RuntimeError("OnboardController is closed")

        raw = self._sensor_sub.recv_bytes(timeout_ms=timeout_ms)
        clock = self._validate_clock(now)

        if raw is None:
            return self._check_sensor_timeout(clock)

        try:
            sensor = SensorState.from_bytes(raw)
        except ValueError:
            self._dropped_sensor_packets += 1
            return self._check_sensor_timeout(clock)

        if (
            self._last_sensor_seq is not None
            and not self._sensor_timed_out
            and sensor.seq <= self._last_sensor_seq
        ):
            self._dropped_sensor_packets += 1
            return self._check_sensor_timeout(clock)

        return self.process_sensor(sensor, now=clock)

    def build_metrics(self) -> ControllerMetrics:
        pol = self.policy.build_metrics()
        if not self._tick_durations_ms:
            tick_mean = 0.0
            tick_p99 = 0.0
        else:
            arr = np.asarray(self._tick_durations_ms, dtype=np.float64)
            tick_mean = float(np.mean(arr))
            tick_p99 = float(np.percentile(arr, 99))
        return ControllerMetrics(
            control_ticks=self._control_ticks,
            policy_ticks=self._policy_ticks,
            control_tick_mean_ms=tick_mean,
            control_tick_p99_ms=tick_p99,
            onnx_mean_ms=pol.mean_ms,
            onnx_p95_ms=pol.p95_ms,
            onnx_p99_ms=pol.p99_ms,
            safety_cutoffs=self._safety_cutoffs,
            dropped_sensor_packets=self._dropped_sensor_packets,
            dropped_velocity_packets=self._dropped_velocity_packets,
            skill_state=self.supervisor.state.value,
            recovery_attempts=self.supervisor.recovery_attempts,
            recovery_successes=self.supervisor.recovery_successes,
        )

    def run(
        self,
        *,
        max_ticks: int | None = None,
        stop_event: Any | None = None,
    ) -> ControllerMetrics:
        if max_ticks is not None and (
            isinstance(max_ticks, bool) or not isinstance(max_ticks, int) or max_ticks < 0
        ):
            raise ValueError(f"max_ticks must be an int >= 0 or None, got {max_ticks!r}")
        try:
            while max_ticks is None or self._control_ticks < max_ticks:
                if stop_event is not None and stop_event.is_set():
                    break
                self.step_once(timeout_ms=10)
        except KeyboardInterrupt:
            pass
        return self.build_metrics()

    def close(self) -> None:
        try:
            for sock in (self._motor_pub, self._sensor_sub, self._vel_sub, self._nav_sub):
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
        finally:
            self._motor_pub = None
            self._sensor_sub = None
            self._vel_sub = None
            self._nav_sub = None
            if self._ctx is not None:
                self._ctx.term()
                self._ctx = None

    def __enter__(self) -> OnboardController:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unitree Go2 Onboard Controller (500/50 Hz ONNX)")
    parser.add_argument("--policy", type=Path, required=True, help="Path to exported policy.onnx")
    parser.add_argument(
        "--recover-policy",
        type=Path,
        default=None,
        help="Optional path to fall-recovery ONNX policy",
    )
    parser.add_argument("--kp", type=float, default=None, help="Override PD kp (else metadata)")
    parser.add_argument("--kd", type=float, default=None, help="Override PD kd (else metadata)")
    parser.add_argument("--ema-alpha", type=float, default=1.0)
    parser.add_argument("--max-tilt-rad", type=float, default=MAX_TILT_RAD)
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--sensor-port", type=int, default=5555)
    parser.add_argument("--motor-port", type=int, default=5556)
    parser.add_argument("--operator-port", type=int, default=5557)
    parser.add_argument("--telemetry-port", type=int, default=5558)
    parser.add_argument("--disturbance-port", type=int, default=5559)
    parser.add_argument("--perception-port", type=int, default=5560)
    parser.add_argument("--nav-cmd-port", type=int, default=5561)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    pol = OnnxPolicy(args.policy)
    meta_gains = validate_onnx_metadata(pol.metadata, expected_obs_dim=pol.obs_dim)
    kp = meta_gains.get("kp", DEFAULT_KP) if args.kp is None else args.kp
    kd = meta_gains.get("kd", DEFAULT_KD) if args.kd is None else args.kd
    endpoints = ZmqEndpoints.from_ports(
        args.sensor_port,
        args.motor_port,
        args.operator_port,
        args.telemetry_port,
        args.disturbance_port,
        perception_port=args.perception_port,
        nav_cmd_port=args.nav_cmd_port,
    )
    config = ControllerConfig(
        policy_path=args.policy,
        endpoints=endpoints,
        kp=kp,
        kd=kd,
        recover_policy_path=args.recover_policy,
        ema_alpha=args.ema_alpha,
        max_tilt_rad=args.max_tilt_rad,
    )
    with OnboardController(config) as ctrl:
        metrics = ctrl.run(max_ticks=args.max_ticks)
    print(
        f"Controller exited after {metrics.control_ticks} control ticks / "
        f"{metrics.policy_ticks} policy ticks | "
        f"onnx mean={metrics.onnx_mean_ms:.3f} ms p99={metrics.onnx_p99_ms:.3f} ms | "
        f"safety_cutoffs={metrics.safety_cutoffs}"
    )


if __name__ == "__main__":
    main()

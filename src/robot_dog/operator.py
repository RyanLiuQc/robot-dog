"""Decoupled Operator Console process: 20 Hz steering, disturbance triggers, and telemetry HUD.

IMPORTANT: This module MUST NOT import ``mujoco`` so the operator UI stays
strictly separated from the physics plant over ZeroMQ.
"""

from __future__ import annotations

import argparse
import csv
import math
import select
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, TextIO

import zmq

from robot_dog.config import NUM_JOINTS, TORQUE_LIMITS, ZmqEndpoints
from robot_dog.protocol import (
    DisturbanceCommand,
    TelemetryFrame,
    VelocityCommand,
    ZmqPublisher,
    ZmqSubscriber,
)

VX_MIN: float = -0.6
VX_MAX: float = 1.0
VY_MAX: float = 0.5
YAW_MAX: float = 1.0
LINEAR_STEP: float = 0.15
YAW_STEP: float = 0.20
ICE_FRICTION_SCALE: float = 0.20  # 0.80 * 0.20 = 0.16 sliding friction


@dataclass(frozen=True)
class OperatorState:
    """Immutable command state maintained by ``OperatorConsole``."""

    vx: float = 0.0
    vy: float = 0.0
    yaw_rate: float = 0.0
    emergency_stop: bool = False
    ice_enabled: bool = False
    shove_sign: int = 1
    shove_magnitude_n: float = 80.0

    def __post_init__(self) -> None:
        for name in ("vx", "vy", "yaw_rate"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite float, got {val!r}")
        for name in ("emergency_stop", "ice_enabled"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a bool")
        if self.shove_sign not in (-1, 1):
            raise ValueError(f"shove_sign must be -1 or 1, got {self.shove_sign!r}")
        if (
            isinstance(self.shove_magnitude_n, bool)
            or not isinstance(self.shove_magnitude_n, (int, float))
            or not math.isfinite(self.shove_magnitude_n)
            or self.shove_magnitude_n <= 0.0
        ):
            raise ValueError(
                f"shove_magnitude_n must be finite and > 0, got {self.shove_magnitude_n!r}"
            )


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def apply_key(
    state: OperatorState,
    key: str,
) -> tuple[OperatorState, tuple[float, float, float] | None, float | None]:
    """Map a single operator hotkey to updated state and optional disturbance event.

    Returns ``(new_state, shove_force_or_none, friction_scale_or_none)``.
    """
    if not key:
        return state, None, None
    ch = key.lower()

    if key in (" ", "!"):
        return replace(state, vx=0.0, vy=0.0, yaw_rate=0.0, emergency_stop=True), None, None
    if ch == "p":
        force = (0.0, float(state.shove_sign * state.shove_magnitude_n), 0.0)
        return replace(state, shove_sign=-state.shove_sign), force, None
    if ch == "i":
        new_ice = not state.ice_enabled
        scale = ICE_FRICTION_SCALE if new_ice else 1.0
        return replace(state, ice_enabled=new_ice), None, scale
    if state.emergency_stop:
        return state, None, None
    if ch == "w":
        new_vx = round(_clamp(state.vx + LINEAR_STEP, VX_MIN, VX_MAX), 3)
        return replace(state, vx=new_vx), None, None
    if ch == "s":
        new_vx = round(_clamp(state.vx - LINEAR_STEP, VX_MIN, VX_MAX), 3)
        return replace(state, vx=new_vx), None, None
    if ch == "a":
        new_vy = round(_clamp(state.vy + LINEAR_STEP, -VY_MAX, VY_MAX), 3)
        return replace(state, vy=new_vy), None, None
    if ch == "d":
        new_vy = round(_clamp(state.vy - LINEAR_STEP, -VY_MAX, VY_MAX), 3)
        return replace(state, vy=new_vy), None, None
    if ch == "q":
        new_yaw = round(_clamp(state.yaw_rate + YAW_STEP, -YAW_MAX, YAW_MAX), 3)
        return replace(state, yaw_rate=new_yaw), None, None
    if ch == "e":
        new_yaw = round(_clamp(state.yaw_rate - YAW_STEP, -YAW_MAX, YAW_MAX), 3)
        return replace(state, yaw_rate=new_yaw), None, None
    if ch in ("x", "0"):
        return replace(state, vx=0.0, vy=0.0, yaw_rate=0.0), None, None
    return state, None, None


@dataclass(frozen=True)
class OperatorConfig:
    """Configuration bundle for ``OperatorConsole``."""

    endpoints: ZmqEndpoints = field(default_factory=ZmqEndpoints)
    rate_hz: float = 20.0
    log_csv: Path | None = None
    shove_magnitude_n: float = 80.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.rate_hz, bool)
            or not isinstance(self.rate_hz, (int, float))
            or not math.isfinite(self.rate_hz)
            or self.rate_hz <= 0.0
        ):
            raise ValueError(f"rate_hz must be finite and > 0, got {self.rate_hz!r}")
        if (
            isinstance(self.shove_magnitude_n, bool)
            or not isinstance(self.shove_magnitude_n, (int, float))
            or not math.isfinite(self.shove_magnitude_n)
            or self.shove_magnitude_n <= 0.0
        ):
            raise ValueError(
                f"shove_magnitude_n must be finite and > 0, got {self.shove_magnitude_n!r}"
            )
        if self.log_csv is not None:
            object.__setattr__(self, "log_csv", Path(self.log_csv))


_CSV_HEADER = (
    "seq",
    "sim_time",
    "wall_time",
    "cmd_vx",
    "cmd_vy",
    "cmd_yaw_rate",
    "base_height",
    "linvel_x",
    "linvel_y",
    "linvel_z",
    "peak_torque_pct",
    "active_friction",
    "watchdog_tripped",
)


def _peak_torque_pct(joint_torques: tuple[float, ...]) -> float:
    if len(joint_torques) != NUM_JOINTS:
        return 0.0
    return max(abs(t) / lim for t, lim in zip(joint_torques, TORQUE_LIMITS, strict=True)) * 100.0


class OperatorConsole:
    """Operator steering, disturbance injection, and telemetry monitoring over ZeroMQ.

    Socket ownership (publishers bind, subscribers connect):
    - ``operator_addr``: PUB (20 Hz ``VelocityCommand`` -> Controller)
    - ``disturbance_addr``: PUB (event ``DisturbanceCommand`` -> Plant ONLY)
    - ``telemetry_addr``: SUB, ``conflate=True`` (20 Hz ``TelemetryFrame`` <- Plant)
    """

    def __init__(self, config: OperatorConfig | None = None) -> None:
        self.config = config if config is not None else OperatorConfig()
        self.state = OperatorState(shove_magnitude_n=self.config.shove_magnitude_n)

        self._vel_seq = 0
        self._dist_seq = 0
        self._last_telemetry: TelemetryFrame | None = None
        self._telemetry_history: deque[TelemetryFrame] = deque(maxlen=2000)
        self._dropped_telemetry_packets = 0
        self._ticks = 0

        self._csv_file: TextIO | None = None
        self._csv_writer: Any | None = None

        self._ctx: zmq.Context | None = zmq.Context()
        self._vel_pub: ZmqPublisher | None = None
        self._dist_pub: ZmqPublisher | None = None
        self._telem_sub: ZmqSubscriber | None = None
        try:
            ep = self.config.endpoints
            self._vel_pub = ZmqPublisher(ep.operator_addr, bind=True, context=self._ctx)
            self._dist_pub = ZmqPublisher(ep.disturbance_addr, bind=True, context=self._ctx)
            self._telem_sub = ZmqSubscriber(
                ep.telemetry_addr, bind=False, conflate=True, context=self._ctx
            )
            if self.config.log_csv is not None:
                self.config.log_csv.parent.mkdir(parents=True, exist_ok=True)
                self._csv_file = self.config.log_csv.open("w", newline="", encoding="utf-8")
                self._csv_writer = csv.writer(self._csv_file)
                self._csv_writer.writerow(_CSV_HEADER)
                self._csv_file.flush()
        except Exception:
            self.close()
            raise

    @property
    def ticks(self) -> int:
        return self._ticks

    @property
    def last_telemetry(self) -> TelemetryFrame | None:
        return self._last_telemetry

    @property
    def telemetry_history(self) -> list[TelemetryFrame]:
        return list(self._telemetry_history)

    @property
    def dropped_telemetry_packets(self) -> int:
        return self._dropped_telemetry_packets

    def _validate_clock(self, now: float | None) -> float:
        if now is None:
            return time.monotonic()
        if isinstance(now, bool) or not isinstance(now, (int, float)) or not math.isfinite(now):
            raise ValueError(f"now must be a finite float or None, got {now!r}")
        return float(now)

    def _send_disturbance(
        self,
        *,
        shove_force: tuple[float, float, float] = (0.0, 0.0, 0.0),
        friction_scale: float | None = None,
        now: float | None = None,
    ) -> DisturbanceCommand:
        if self._dist_pub is None:
            raise RuntimeError("OperatorConsole is closed")
        cmd = DisturbanceCommand(
            seq=self._dist_seq,
            timestamp=self._validate_clock(now),
            shove_force=shove_force,
            friction_scale=friction_scale,
        )
        self._dist_pub.send(cmd)
        self._dist_seq += 1
        return cmd

    def trigger_shove(
        self, force: tuple[float, float, float], now: float | None = None
    ) -> DisturbanceCommand:
        """Immediately publish a shove impulse command to the Plant."""
        return self._send_disturbance(shove_force=force, now=now)

    def set_friction_scale(self, scale: float, now: float | None = None) -> DisturbanceCommand:
        """Immediately publish a ground/foot sliding friction multiplier to the Plant."""
        cmd = self._send_disturbance(friction_scale=scale, now=now)
        self.state = replace(self.state, ice_enabled=scale < 0.5)
        return cmd

    def set_velocity(
        self,
        vx: float,
        vy: float = 0.0,
        yaw_rate: float = 0.0,
        *,
        emergency_stop: bool | None = None,
    ) -> OperatorState:
        """Update commanded body-frame velocity (clamped to safe operator limits)."""
        estop = self.state.emergency_stop if emergency_stop is None else emergency_stop
        if not isinstance(estop, bool):
            raise ValueError(f"emergency_stop must be a bool, got {type(estop).__name__}")
        for name, val in (("vx", vx), ("vy", vy), ("yaw_rate", yaw_rate)):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                raise ValueError(f"{name} must be a finite float, got {val!r}")
        if estop:
            self.state = replace(self.state, vx=0.0, vy=0.0, yaw_rate=0.0, emergency_stop=True)
        else:
            self.state = replace(
                self.state,
                vx=_clamp(float(vx), VX_MIN, VX_MAX),
                vy=_clamp(float(vy), -VY_MAX, VY_MAX),
                yaw_rate=_clamp(float(yaw_rate), -YAW_MAX, YAW_MAX),
                emergency_stop=False,
            )
        return self.state

    def handle_key(
        self, key: str, now: float | None = None
    ) -> tuple[OperatorState, DisturbanceCommand | None]:
        """Apply a hotkey and immediately publish any triggered disturbance event."""
        new_state, shove, friction_scale = apply_key(self.state, key)
        self.state = new_state
        dist_cmd: DisturbanceCommand | None = None
        if shove is not None or friction_scale is not None:
            dist_cmd = self._send_disturbance(
                shove_force=shove if shove is not None else (0.0, 0.0, 0.0),
                friction_scale=friction_scale,
                now=now,
            )
        if key in (" ", "!") and self._vel_pub is not None:
            # Push latched e-stop immediately without waiting for the next 20 Hz tick.
            self._vel_pub.send(
                VelocityCommand(
                    seq=self._vel_seq,
                    timestamp=self._validate_clock(now),
                    vx=0.0,
                    vy=0.0,
                    yaw_rate=0.0,
                    emergency_stop=True,
                )
            )
            self._vel_seq += 1
        return self.state, dist_cmd

    def _poll_telemetry(self) -> TelemetryFrame | None:
        if self._telem_sub is None:
            raise RuntimeError("OperatorConsole is closed")
        raw = self._telem_sub.recv_bytes(timeout_ms=0)
        if raw is None:
            return None
        try:
            frame = TelemetryFrame.from_bytes(raw)
        except ValueError:
            self._dropped_telemetry_packets += 1
            return None

        self._last_telemetry = frame
        self._telemetry_history.append(frame)
        if self._csv_writer is not None and self._csv_file is not None:
            peak_pct = _peak_torque_pct(frame.joint_torques)
            self._csv_writer.writerow(
                [
                    frame.seq,
                    f"{frame.sim_time:.4f}",
                    f"{frame.wall_time:.4f}",
                    f"{self.state.vx:.3f}",
                    f"{self.state.vy:.3f}",
                    f"{self.state.yaw_rate:.3f}",
                    f"{frame.base_height:.4f}",
                    f"{frame.base_linvel[0]:.4f}",
                    f"{frame.base_linvel[1]:.4f}",
                    f"{frame.base_linvel[2]:.4f}",
                    f"{peak_pct:.2f}",
                    f"{frame.active_friction:.4f}",
                    int(frame.watchdog_tripped),
                ]
            )
            self._csv_file.flush()
        return frame

    def step_once(self, now: float | None = None) -> tuple[VelocityCommand, TelemetryFrame | None]:
        """Publish one ``VelocityCommand`` tick and poll latest ``TelemetryFrame``."""
        if self._vel_pub is None:
            raise RuntimeError("OperatorConsole is closed")
        clock = self._validate_clock(now)
        vel_cmd = VelocityCommand(
            seq=self._vel_seq,
            timestamp=clock,
            vx=self.state.vx,
            vy=self.state.vy,
            yaw_rate=self.state.yaw_rate,
            emergency_stop=self.state.emergency_stop,
        )
        self._vel_pub.send(vel_cmd)
        self._vel_seq += 1
        self._ticks += 1

        telem = self._poll_telemetry()
        return vel_cmd, telem

    def format_hud(self, telem: TelemetryFrame | None = None) -> str:
        """Render a compact status block for terminal display."""
        t = self._last_telemetry if telem is None else telem
        estop = "LATCHED" if self.state.emergency_stop else "ARMED"
        surface = "ICE" if self.state.ice_enabled else "NORMAL"
        cmd_line = (
            f"CMD  vx={self.state.vx:+.2f} vy={self.state.vy:+.2f} "
            f"yaw={self.state.yaw_rate:+.2f} | STATE={estop} | SURFACE={surface}"
        )
        if t is None:
            telem_line = "TELEM waiting for Plant telemetry..."
        else:
            peak_pct = _peak_torque_pct(t.joint_torques)
            wd = "TRIPPED" if t.watchdog_tripped else "OK"
            telem_line = (
                f"TELEM z={t.base_height:.3f}m "
                f"vel=({t.base_linvel[0]:+.2f},{t.base_linvel[1]:+.2f},{t.base_linvel[2]:+.2f}) | "
                f"mu={t.active_friction:.2f} | tau_pk={peak_pct:5.1f}% | WD={wd} | "
                f"t={t.sim_time:.2f}s"
            )
        help_line = (
            "KEYS [w/s] vx [a/d] vy [q/e] yaw [x] stop [p] shove [i] ice "
            "[space] e-stop [ctrl+c] quit"
        )
        return f"{cmd_line}\n{telem_line}\n{help_line}"

    def run_headless(
        self,
        *,
        max_ticks: int | None = None,
        stop_event: Any | None = None,
    ) -> int:
        if max_ticks is not None and (
            isinstance(max_ticks, bool) or not isinstance(max_ticks, int) or max_ticks < 0
        ):
            raise ValueError(f"max_ticks must be an int >= 0 or None, got {max_ticks!r}")
        dt = 1.0 / self.config.rate_hz
        next_deadline = time.monotonic()
        try:
            while max_ticks is None or self._ticks < max_ticks:
                if stop_event is not None and stop_event.is_set():
                    break
                self.step_once()
                next_deadline += dt
                remaining = next_deadline - time.monotonic()
                if remaining > 0.0:
                    time.sleep(remaining)
                elif remaining < -0.25:
                    next_deadline = time.monotonic()
        except KeyboardInterrupt:
            pass
        return self._ticks

    def run_interactive(self, *, stop_event: Any | None = None) -> int:
        """Run interactive cbreak keyboard console; falls back to headless if not a TTY."""
        if not sys.stdin.isatty():
            return self.run_headless(stop_event=stop_event)

        import termios
        import tty

        fd = sys.stdin.fileno()
        old_attrs = termios.tcgetattr(fd)
        dt = 1.0 / self.config.rate_hz
        next_deadline = time.monotonic()
        last_print = 0.0
        sig_stop = False
        prev_sigterm = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(_signum: int, _frame: Any) -> None:
            nonlocal sig_stop
            sig_stop = True

        signal.signal(signal.SIGTERM, _on_sigterm)
        try:
            tty.setcbreak(fd)
            while not sig_stop and (stop_event is None or not stop_event.is_set()):
                now = time.monotonic()
                wait_s = max(0.0, next_deadline - now)
                ready, _, _ = select.select([sys.stdin], [], [], wait_s)
                if ready:
                    ch = sys.stdin.read(1)
                    if not ch or ch == "\x03":  # EOF/hangup or Ctrl+C
                        break
                    if ch == "\x1b":
                        # Drain ANSI escape sequences (e.g. arrow keys) so they don't map to a/d.
                        while select.select([sys.stdin], [], [], 0.005)[0]:
                            esc_ch = sys.stdin.read(1)
                            if not esc_ch or esc_ch.isalpha() or esc_ch == "~":
                                break
                    else:
                        self.handle_key(ch)
                        last_print = 0.0  # Immediate HUD refresh on keypress.

                now = time.monotonic()
                if now >= next_deadline:
                    self.step_once()
                    next_deadline += dt
                    if now - next_deadline > 0.25:
                        next_deadline = now

                if time.monotonic() - last_print >= 0.2:
                    sys.stdout.write("\x1b[2J\x1b[H" + self.format_hud() + "\n")
                    sys.stdout.flush()
                    last_print = time.monotonic()
        except KeyboardInterrupt:
            pass
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
            signal.signal(signal.SIGTERM, prev_sigterm)
        return self._ticks

    def close(self) -> None:
        try:
            for sock in (self._vel_pub, self._dist_pub, self._telem_sub):
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
            if self._csv_file is not None:
                try:
                    self._csv_file.close()
                except Exception:
                    pass
        finally:
            self._vel_pub = None
            self._dist_pub = None
            self._telem_sub = None
            self._csv_file = None
            self._csv_writer = None
            if self._ctx is not None:
                self._ctx.term()
                self._ctx = None

    def __enter__(self) -> OperatorConsole:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unitree Go2 Operator Console (20 Hz ZMQ)")
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--shove-n", type=float, default=80.0)
    parser.add_argument("--log-csv", type=Path, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--max-ticks", type=int, default=None)
    parser.add_argument("--sensor-port", type=int, default=5555)
    parser.add_argument("--motor-port", type=int, default=5556)
    parser.add_argument("--operator-port", type=int, default=5557)
    parser.add_argument("--telemetry-port", type=int, default=5558)
    parser.add_argument("--disturbance-port", type=int, default=5559)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    endpoints = ZmqEndpoints.from_ports(
        args.sensor_port,
        args.motor_port,
        args.operator_port,
        args.telemetry_port,
        args.disturbance_port,
    )
    config = OperatorConfig(
        endpoints=endpoints,
        rate_hz=args.rate_hz,
        log_csv=args.log_csv,
        shove_magnitude_n=args.shove_n,
    )
    with OperatorConsole(config) as ops:
        if args.headless:
            ticks = ops.run_headless(max_ticks=args.max_ticks)
        else:
            ticks = ops.run_interactive()
    print(f"OperatorConsole exited after {ticks} ticks")


if __name__ == "__main__":
    main()

"""Decoupled MuJoCo Plant server: 1000 Hz physics, 500 Hz ZeroMQ sensors/actuators."""

from __future__ import annotations

import argparse
import math
import time
from collections import deque
from dataclasses import dataclass, field

import mujoco
import numpy as np
import zmq

from robot_dog.actuators import ActuatorBank, Watchdog
from robot_dog.config import (
    CONTROL_DT,
    JOINT_NAMES,
    NUM_JOINTS,
    OPERATOR_DT,
    PERCEPTION_DECIMATION,
    PHYSICS_SUBSTEPS,
    SIM_DT,
    WATCHDOG_TIMEOUT_S,
    ZmqEndpoints,
)
from robot_dog.lidar import LidarConfig, LidarSensorSuite
from robot_dog.protocol import (
    DisturbanceCommand,
    MotorCommand,
    PerceptionFrame,
    SensorState,
    TelemetryFrame,
    ZmqPublisher,
    ZmqSubscriber,
)
from robot_dog.sensors import LatencyBuffer, NoiseConfig, ProprioceptiveSensorSuite
from robot_dog.terrain import FrictionController, TerrainKind, load_terrain_scene

TELEMETRY_DECIMATION: int = round(OPERATOR_DT / CONTROL_DT)  # 25 ticks -> 20 Hz
VIEWER_SYNC_DECIMATION: int = 8  # 500 Hz / 8 ~= 62.5 Hz


@dataclass(frozen=True)
class PlantConfig:
    """Configuration bundle for ``PlantServer``."""

    endpoints: ZmqEndpoints = field(default_factory=ZmqEndpoints)
    terrain: TerrainKind = "flat"
    terrain_seed: int = 0
    terrain_max_height: float = 0.06
    enable_perception: bool = False
    goal_xy: tuple[float, float] = (5.0, 0.0)
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    sensor_delay_steps: int = 1
    watchdog_timeout_s: float = WATCHDOG_TIMEOUT_S
    shove_duration_s: float = 0.1
    realtime: bool = True
    headless: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.shove_duration_s, bool)
            or not math.isfinite(self.shove_duration_s)
            or self.shove_duration_s < CONTROL_DT
        ):
            raise ValueError(
                f"shove_duration_s must be finite and >= {CONTROL_DT}, "
                f"got {self.shove_duration_s!r}"
            )


@dataclass(frozen=True)
class PlantMetrics:
    """Summary timing, actuator, and watchdog metrics collected during a Plant run."""

    ticks: int
    sim_time_s: float
    mean_tick_ms: float
    p95_tick_ms: float
    p99_tick_ms: float
    missed_deadline_rate: float
    torque_saturation_rate: float
    watchdog_trips: int
    last_watchdog_cutoff_ms: float | None
    dropped_motor_packets: int
    dropped_disturbance_packets: int


class PlantServer:
    """MuJoCo physics plant isolated from the onboard controller via ZeroMQ.

    Socket ownership (publishers bind, subscribers connect):
    - ``sensor_addr``: PUB (500 Hz ``SensorState``)
    - ``telemetry_addr``: PUB (20 Hz ``TelemetryFrame``)
    - ``motor_addr``: SUB, ``conflate=True`` (500 Hz ``MotorCommand``)
    - ``disturbance_addr``: SUB, ``conflate=False`` (``DisturbanceCommand``)
    """

    def __init__(self, config: PlantConfig | None = None) -> None:
        self.config = config if config is not None else PlantConfig()
        self.model, self.data = load_terrain_scene(
            self.config.terrain,
            seed=self.config.terrain_seed,
            max_height=self.config.terrain_max_height,
            goal_xy=self.config.goal_xy,
            timestep=SIM_DT,
        )
        self.friction = FrictionController(self.model)
        self.sensors = ProprioceptiveSensorSuite(
            self.model,
            noise=self.config.noise,
            seed=self.config.seed,
        )
        self.sensor_delay: LatencyBuffer[SensorState] = LatencyBuffer(
            delay_steps=self.config.sensor_delay_steps
        )
        self.watchdog = Watchdog(timeout_s=self.config.watchdog_timeout_s)
        self.actuators = ActuatorBank()

        base_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if base_id < 0:
            raise ValueError("Model must define a body named 'base'")
        self._base_body_id = base_id

        qpos_adrs = []
        dof_adrs = []
        for jname in JOINT_NAMES:
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jname)
            if jid < 0:
                raise ValueError(f"Model missing expected joint {jname!r}")
            qpos_adrs.append(int(self.model.jnt_qposadr[jid]))
            dof_adrs.append(int(self.model.jnt_dofadr[jid]))
        self._qpos_adrs = np.asarray(qpos_adrs, dtype=np.intp)
        self._dof_adrs = np.asarray(dof_adrs, dtype=np.intp)

        self._last_motor_cmd: MotorCommand | None = None
        self._last_motor_seq: int | None = None
        self._last_torques = np.zeros(NUM_JOINTS, dtype=np.float64)
        self._shove_force = np.zeros(3, dtype=np.float64)
        self._shove_ticks_remaining = 0
        self._shove_active = False
        self._shove_ticks_duration = max(1, round(self.config.shove_duration_s / CONTROL_DT))

        self._tick_idx = 0
        self._telemetry_seq = 0
        self._perception_seq = 0
        self._perception_enabled = (
            self.config.enable_perception or self.config.terrain == "obstacles"
        )
        self.lidar: LidarSensorSuite | None = (
            LidarSensorSuite(
                self.model,
                config=LidarConfig(noise_enabled=self.config.noise.enabled),
                seed=self.config.seed,
            )
            if self._perception_enabled
            else None
        )
        self._tick_durations_ms: deque[float] = deque(maxlen=60_000)
        self._dropped_motor_packets = 0
        self._dropped_disturbance_packets = 0

        self._ctx: zmq.Context | None = zmq.Context()
        self._sensor_pub: ZmqPublisher | None = None
        self._telemetry_pub: ZmqPublisher | None = None
        self._perception_pub: ZmqPublisher | None = None
        self._motor_sub: ZmqSubscriber | None = None
        self._disturbance_sub: ZmqSubscriber | None = None
        try:
            ep = self.config.endpoints
            self._sensor_pub = ZmqPublisher(ep.sensor_addr, bind=True, context=self._ctx)
            self._telemetry_pub = ZmqPublisher(ep.telemetry_addr, bind=True, context=self._ctx)
            if self._perception_enabled:
                self._perception_pub = ZmqPublisher(
                    ep.perception_addr, bind=True, context=self._ctx
                )
            self._motor_sub = ZmqSubscriber(
                ep.motor_addr, bind=False, conflate=True, context=self._ctx
            )
            self._disturbance_sub = ZmqSubscriber(
                ep.disturbance_addr, bind=False, conflate=False, context=self._ctx
            )
        except Exception:
            self.close()
            raise

    @property
    def sensor_endpoint(self) -> str:
        if self._sensor_pub is None:
            raise RuntimeError("PlantServer is closed")
        return self._sensor_pub.last_endpoint

    @property
    def telemetry_endpoint(self) -> str:
        if self._telemetry_pub is None:
            raise RuntimeError("PlantServer is closed")
        return self._telemetry_pub.last_endpoint

    @property
    def dropped_motor_packets(self) -> int:
        return self._dropped_motor_packets

    @property
    def dropped_disturbance_packets(self) -> int:
        return self._dropped_disturbance_packets

    def _drain_disturbances(self, *, max_drain: int = 64) -> None:
        if self._disturbance_sub is None:
            raise RuntimeError("PlantServer is closed")
        for _ in range(max_drain):
            raw = self._disturbance_sub.recv_bytes(timeout_ms=0)
            if raw is None:
                break
            try:
                cmd = DisturbanceCommand.from_bytes(raw)
                if cmd.friction_scale is not None:
                    self.friction.set_scale(cmd.friction_scale)
            except ValueError:
                self._dropped_disturbance_packets += 1
                continue
            fx, fy, fz = cmd.shove_force
            if fx != 0.0 or fy != 0.0 or fz != 0.0:
                self._shove_force[:] = (fx, fy, fz)
                self._shove_ticks_remaining = self._shove_ticks_duration
                self._shove_active = True

    def _poll_motor_command(self, now: float) -> None:
        if self._motor_sub is None:
            raise RuntimeError("PlantServer is closed")
        raw = self._motor_sub.recv_bytes(timeout_ms=0)
        if raw is None:
            return
        try:
            cmd = MotorCommand.from_bytes(raw)
        except ValueError:
            self._dropped_motor_packets += 1
            return
        # Reject duplicate/replayed commands while active, while still allowing
        # a restarted controller (after watchdog trip) to begin from seq=0.
        if (
            self._last_motor_seq is not None
            and not self.watchdog.tripped
            and cmd.seq <= self._last_motor_seq
        ):
            self._dropped_motor_packets += 1
            return
        self._last_motor_cmd = cmd
        self._last_motor_seq = cmd.seq
        self.watchdog.feed(now)

    def step_once(self, now: float | None = None) -> tuple[SensorState, TelemetryFrame | None]:
        """Execute one 500 Hz Plant control tick (2x 1000 Hz physics substeps)."""
        if self._sensor_pub is None or self._telemetry_pub is None:
            raise RuntimeError("PlantServer is closed")

        t_start = time.perf_counter()
        clock = time.monotonic() if now is None else float(now)

        self._drain_disturbances()
        self._poll_motor_command(clock)
        watchdog_ok = self.watchdog.check(clock)

        shove_expired = False
        if self._shove_active:
            self.data.xfrc_applied[self._base_body_id, :3] = self._shove_force
            self._shove_ticks_remaining -= 1
            if self._shove_ticks_remaining <= 0:
                shove_expired = True

        for _ in range(PHYSICS_SUBSTEPS):
            q = self.data.qpos[self._qpos_adrs]
            dq = self.data.qvel[self._dof_adrs]
            torques = self.actuators.compute_torques(
                q, dq, self._last_motor_cmd, watchdog_ok=watchdog_ok
            )
            self.data.ctrl[:] = torques
            self._last_torques = torques
            mujoco.mj_step(self.model, self.data)

        # Sample sensors BEFORE clearing an expired shove so cfrc reflects the final tick.
        pub_time = time.monotonic()
        raw_sensor = self.sensors.read(self.data, seq=self._tick_idx, wall_time=pub_time)
        if shove_expired:
            self.data.xfrc_applied[self._base_body_id, :3] = 0.0
            self._shove_active = False

        delayed_sensor = self.sensor_delay.push_and_pop(raw_sensor)
        self._sensor_pub.send(delayed_sensor)

        telemetry: TelemetryFrame | None = None
        if self._tick_idx % TELEMETRY_DECIMATION == 0:
            telemetry = TelemetryFrame(
                seq=self._telemetry_seq,
                sim_time=float(self.data.time),
                wall_time=time.time(),
                base_height=float(self.data.qpos[2]),
                base_linvel=(
                    float(self.data.qvel[0]),
                    float(self.data.qvel[1]),
                    float(self.data.qvel[2]),
                ),
                cmd_vx=0.0,
                cmd_vy=0.0,
                cmd_yaw_rate=0.0,
                joint_torques=tuple(float(v) for v in self._last_torques),
                watchdog_tripped=not watchdog_ok,
                active_friction=self.friction.active_friction,
            )
            self._telemetry_pub.send(telemetry)
            self._telemetry_seq += 1

        if (
            self._perception_pub is not None
            and self.lidar is not None
            and self._tick_idx % PERCEPTION_DECIMATION == 0
        ):
            scan: PerceptionFrame = self.lidar.read(
                self.data, seq=self._perception_seq, wall_time=pub_time
            )
            self._perception_pub.send(scan)
            self._perception_seq += 1

        self._tick_idx += 1
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self._tick_durations_ms.append(elapsed_ms)
        return delayed_sensor, telemetry

    def build_metrics(self) -> PlantMetrics:
        """Compute summary timing, actuator, and watchdog metrics so far."""
        ticks = self._tick_idx
        if not self._tick_durations_ms:
            return PlantMetrics(
                ticks=ticks,
                sim_time_s=float(self.data.time),
                mean_tick_ms=0.0,
                p95_tick_ms=0.0,
                p99_tick_ms=0.0,
                missed_deadline_rate=0.0,
                torque_saturation_rate=self.actuators.saturation_rate,
                watchdog_trips=self.watchdog.trip_count,
                last_watchdog_cutoff_ms=None,
                dropped_motor_packets=self._dropped_motor_packets,
                dropped_disturbance_packets=self._dropped_disturbance_packets,
            )

        arr = np.asarray(self._tick_durations_ms, dtype=np.float64)
        deadline_ms = CONTROL_DT * 1000.0
        cutoff_ms = (
            None
            if self.watchdog.last_cutoff_latency_s is None
            else self.watchdog.last_cutoff_latency_s * 1000.0
        )
        return PlantMetrics(
            ticks=ticks,
            sim_time_s=float(self.data.time),
            mean_tick_ms=float(np.mean(arr)),
            p95_tick_ms=float(np.percentile(arr, 95)),
            p99_tick_ms=float(np.percentile(arr, 99)),
            missed_deadline_rate=float(np.mean(arr > deadline_ms)),
            torque_saturation_rate=self.actuators.saturation_rate,
            watchdog_trips=self.watchdog.trip_count,
            last_watchdog_cutoff_ms=cutoff_ms,
            dropped_motor_packets=self._dropped_motor_packets,
            dropped_disturbance_packets=self._dropped_disturbance_packets,
        )

    def _run_loop(self, max_ticks: int | None, viewer: object | None) -> PlantMetrics:
        next_deadline = time.monotonic()
        try:
            while max_ticks is None or self._tick_idx < max_ticks:
                if viewer is not None and not viewer.is_running():  # type: ignore[attr-defined]
                    break
                if viewer is not None:
                    with viewer.lock():  # type: ignore[attr-defined]
                        self.step_once()
                    if self._tick_idx % VIEWER_SYNC_DECIMATION == 0 and viewer.is_running():  # type: ignore[attr-defined]
                        viewer.sync()  # type: ignore[attr-defined]
                else:
                    self.step_once()
                if self.config.realtime:
                    next_deadline += CONTROL_DT
                    remaining = next_deadline - time.monotonic()
                    if remaining > 0.0:
                        time.sleep(remaining)
                    elif remaining < -0.05:
                        # Reset pacing after a large stall to avoid catch-up bursts.
                        next_deadline = time.monotonic()
        except KeyboardInterrupt:
            pass
        return self.build_metrics()

    def run(self, max_ticks: int | None = None) -> PlantMetrics:
        """Run the 500 Hz Plant loop (optionally with MuJoCo's passive 3D viewer)."""
        if max_ticks is not None and (
            isinstance(max_ticks, bool) or not isinstance(max_ticks, int) or max_ticks < 0
        ):
            raise ValueError(f"max_ticks must be an int >= 0 or None, got {max_ticks!r}")

        if self.config.headless:
            return self._run_loop(max_ticks=max_ticks, viewer=None)

        import mujoco.viewer

        with mujoco.viewer.launch_passive(self.model, self.data) as viewer:
            return self._run_loop(max_ticks=max_ticks, viewer=viewer)

    def close(self) -> None:
        for sock in (
            self._sensor_pub,
            self._telemetry_pub,
            self._perception_pub,
            self._motor_sub,
            self._disturbance_sub,
        ):
            if sock is not None:
                sock.close()
        self._sensor_pub = None
        self._telemetry_pub = None
        self._perception_pub = None
        self._motor_sub = None
        self._disturbance_sub = None
        if self._ctx is not None:
            self._ctx.term()
            self._ctx = None

    def __enter__(self) -> PlantServer:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unitree Go2 MuJoCo Plant Server (500 Hz ZMQ)")
    parser.add_argument("--terrain", choices=("flat", "rough", "obstacles"), default="flat")
    parser.add_argument("--terrain-seed", type=int, default=0)
    parser.add_argument("--enable-perception", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--no-noise", action="store_true")
    parser.add_argument("--no-realtime", action="store_true")
    parser.add_argument("--delay-steps", type=int, default=1)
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
    endpoints = ZmqEndpoints.from_ports(
        args.sensor_port,
        args.motor_port,
        args.operator_port,
        args.telemetry_port,
        args.disturbance_port,
        perception_port=args.perception_port,
        nav_cmd_port=args.nav_cmd_port,
    )
    config = PlantConfig(
        endpoints=endpoints,
        terrain=args.terrain,
        terrain_seed=args.terrain_seed,
        enable_perception=args.enable_perception,
        noise=NoiseConfig(enabled=not args.no_noise),
        sensor_delay_steps=args.delay_steps,
        realtime=not args.no_realtime,
        headless=args.headless,
    )
    with PlantServer(config) as server:
        metrics = server.run(max_ticks=args.max_ticks)
    print(
        f"Plant exited after {metrics.ticks} ticks ({metrics.sim_time_s:.2f} s sim) | "
        f"mean={metrics.mean_tick_ms:.3f} ms p99={metrics.p99_tick_ms:.3f} ms "
        f"missed={metrics.missed_deadline_rate * 100:.2f}% "
        f"sat={metrics.torque_saturation_rate * 100:.2f}% "
        f"wd_trips={metrics.watchdog_trips}"
    )


if __name__ == "__main__":
    main()

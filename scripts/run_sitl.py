"""Unified 3-process Unitree Go2 SITL launcher (Plant + Controller + optional Operator).

Run live 3D viewer on macOS with:
    .venv/bin/mjpython scripts/run_sitl.py

Then open a second terminal for interactive keyboard control:
    .venv/bin/python -m robot_dog.operator

Or run an automated scripted showcase:
    .venv/bin/mjpython scripts/run_sitl.py --scripted --terrain rough
"""

from __future__ import annotations

import argparse
import math
import multiprocessing
import tempfile
import time
from multiprocessing.synchronize import Event as MpEvent
from pathlib import Path

from robot_dog.config import (
    CONTROL_DT,
    DEFAULT_KD,
    DEFAULT_KP,
    MODELS_DIR,
    ZmqEndpoints,
)
from robot_dog.controller import ControllerConfig, OnboardController
from robot_dog.operator import ICE_FRICTION_SCALE, OperatorConfig, OperatorConsole
from robot_dog.policy import OnnxPolicy, export_standing_onnx
from robot_dog.training_spec import validate_onnx_metadata


def _controller_process(
    policy_path: str,
    recover_policy_path: str | None,
    endpoints: ZmqEndpoints,
    kp: float,
    kd: float,
    stop_event: MpEvent,
) -> None:
    cfg = ControllerConfig(
        policy_path=Path(policy_path),
        recover_policy_path=Path(recover_policy_path) if recover_policy_path else None,
        endpoints=endpoints,
        kp=kp,
        kd=kd,
    )
    with OnboardController(cfg) as ctrl:
        ctrl.run(stop_event=stop_event)


def _navigator_process(
    endpoints: ZmqEndpoints,
    goal_xy: tuple[float, float],
    stop_event: MpEvent,
) -> None:
    from robot_dog.navigator import AutonomousNavigator, NavigatorConfig

    cfg = NavigatorConfig(endpoints=endpoints, waypoints=(goal_xy,))
    with AutonomousNavigator(cfg) as nav:
        nav.run(stop_event=stop_event)


def _recorder_process(
    endpoints: ZmqEndpoints,
    record_path: str,
    metadata: dict[str, str],
    stop_event: MpEvent,
) -> None:
    from robot_dog.recorder import RecorderConfig, ZmqFlightRecorder

    cfg = RecorderConfig(output_path=Path(record_path), endpoints=endpoints, metadata=metadata)
    with ZmqFlightRecorder(cfg) as rec:
        metrics = rec.run(stop_event=stop_event)
    print(
        f"[run_sitl] Recorded {metrics.total_records:,} frames to {metrics.output_path} "
        f"(dropped={metrics.dropped_records})"
    )


def _scripted_operator_process(
    endpoints: ZmqEndpoints,
    stop_event: MpEvent,
) -> None:
    """Cycle through stand -> forward -> shove -> ice -> normal -> stop."""
    dt = 0.05  # 20 Hz
    with OperatorConsole(OperatorConfig(endpoints=endpoints)) as ops:
        tick = 0
        next_deadline = time.monotonic()
        while not stop_event.is_set():
            phase = tick % 240  # 12 s repeating demo cycle
            if phase == 20:
                ops.set_velocity(0.4, 0.0, 0.0)
            elif phase == 80:
                ops.trigger_shove((0.0, 80.0, 0.0))
            elif phase == 120:
                ops.set_friction_scale(ICE_FRICTION_SCALE)
            elif phase == 160:
                ops.trigger_shove((0.0, -70.0, 0.0))
            elif phase == 200:
                ops.set_friction_scale(1.0)
                ops.set_velocity(0.0, 0.0, 0.0)

            ops.step_once()
            tick += 1
            next_deadline += dt
            remaining = next_deadline - time.monotonic()
            if remaining > 0.0:
                stop_event.wait(remaining)
            elif remaining < -0.25:
                next_deadline = time.monotonic()


def _resolve_policy(
    policy_arg: Path | None,
    force_standing: bool,
    tmp_dir: Path,
) -> tuple[Path, bool]:
    default_trot = MODELS_DIR / "go2_policy_trot.onnx"
    default_trained = MODELS_DIR / "go2_policy_dr.onnx"
    if force_standing:
        return export_standing_onnx(tmp_dir / "standing_fallback.onnx"), True
    if policy_arg is not None:
        return policy_arg, False
    if default_trot.is_file():
        return default_trot, False
    if default_trained.is_file():
        return default_trained, False
    print(
        f"[run_sitl] No trained policy at {default_trot} or {default_trained}; "
        "using generated standing-pose fallback ONNX."
    )
    return export_standing_onnx(tmp_dir / "standing_fallback.onnx"), True


def _resolve_recover_policy(
    recover_arg: Path | None,
    no_recover: bool,
    *,
    is_fallback: bool,
) -> Path | None:
    if no_recover:
        return None
    if recover_arg is not None:
        return recover_arg
    if is_fallback:
        return None
    default_rec = MODELS_DIR / "go2_policy_recover.onnx"
    return default_rec if default_rec.is_file() else None


def _stop_child(proc: multiprocessing.Process | None) -> None:
    if proc is None:
        return
    proc.join(timeout=2.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Unitree Go2 multi-process SITL stack")
    parser.add_argument("--policy", type=Path, default=None, help="Path to policy.onnx")
    parser.add_argument(
        "--recover-policy",
        type=Path,
        default=None,
        help="Path to fall-recovery ONNX policy (auto-loads models/go2_policy_recover.onnx)",
    )
    parser.add_argument("--no-recover", action="store_true", help="Disable fall-recovery policy")
    parser.add_argument("--standing", action="store_true", help="Force standing fallback policy")
    parser.add_argument("--terrain", choices=("flat", "rough", "obstacles"), default="flat")
    parser.add_argument(
        "--navigate",
        action="store_true",
        help="Launch autonomous LiDAR Navigator 4th ZMQ process",
    )
    parser.add_argument("--goal", type=float, nargs=2, default=(5.0, 0.0), metavar=("X", "Y"))
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--scripted", action="store_true", help="Run scripted Operator demo process"
    )
    parser.add_argument(
        "--record",
        type=Path,
        default=None,
        help="Optional .jsonl.gz flight bag path for passive ZMQ recording",
    )
    parser.add_argument("--duration-s", type=float, default=None, help="Optional max runtime (s)")
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--kd", type=float, default=None)
    parser.add_argument("--sensor-port", type=int, default=5555)
    parser.add_argument("--motor-port", type=int, default=5556)
    parser.add_argument("--operator-port", type=int, default=5557)
    parser.add_argument("--telemetry-port", type=int, default=5558)
    parser.add_argument("--disturbance-port", type=int, default=5559)
    parser.add_argument("--perception-port", type=int, default=5560)
    parser.add_argument("--nav-cmd-port", type=int, default=5561)
    args = parser.parse_args()

    if args.duration_s is not None and (
        not math.isfinite(args.duration_s) or args.duration_s <= 0
    ):
        raise SystemExit("--duration-s must be a positive finite number")

    # Import PlantServer inside main() so spawned Controller/Operator/Navigator skip mujoco.
    from robot_dog.plant import PlantConfig, PlantServer

    endpoints = ZmqEndpoints.from_ports(
        args.sensor_port,
        args.motor_port,
        args.operator_port,
        args.telemetry_port,
        args.disturbance_port,
        perception_port=args.perception_port,
        nav_cmd_port=args.nav_cmd_port,
    )
    goal_xy = (float(args.goal[0]), float(args.goal[1]))
    with tempfile.TemporaryDirectory() as tmp_dir:
        policy_path, is_fallback = _resolve_policy(args.policy, args.standing, Path(tmp_dir))
        recover_path = _resolve_recover_policy(
            args.recover_policy, args.no_recover, is_fallback=is_fallback
        )
        pol = OnnxPolicy(policy_path)
        meta_gains = validate_onnx_metadata(
            pol.metadata, expected_obs_dim=pol.obs_dim, expected_skill="locomotion"
        )
        if recover_path is not None:
            rec_pol = OnnxPolicy(recover_path)
            validate_onnx_metadata(
                rec_pol.metadata, expected_obs_dim=rec_pol.obs_dim, expected_skill="recover"
            )
        default_kp = 40.0 if is_fallback else meta_gains.get("kp", DEFAULT_KP)
        default_kd = 1.0 if is_fallback else meta_gains.get("kd", DEFAULT_KD)
        kp = default_kp if args.kp is None else args.kp
        kd = default_kd if args.kd is None else args.kd

        print(f"[run_sitl] Policy: {policy_path} (kp={kp}, kd={kd})")
        if recover_path is not None:
            print(f"[run_sitl] Recovery Policy: {recover_path}")
        print(f"[run_sitl] Terrain: {args.terrain} | Headless: {args.headless}")
        if not args.scripted:
            print(
                "[run_sitl] Interactive Operator command (open another terminal):\n"
                f"  .venv/bin/python -m robot_dog.operator "
                f"--operator-port {args.operator_port} "
                f"--telemetry-port {args.telemetry_port} "
                f"--disturbance-port {args.disturbance_port}"
            )

        stop_event = multiprocessing.Event()
        ctrl_proc = multiprocessing.Process(
            target=_controller_process,
            args=(
                str(policy_path),
                str(recover_path) if recover_path is not None else None,
                endpoints,
                kp,
                kd,
                stop_event,
            ),
            daemon=True,
        )
        nav_proc: multiprocessing.Process | None = None
        if args.navigate:
            print(f"[run_sitl] Navigator enabled -> goal={goal_xy}")
            nav_proc = multiprocessing.Process(
                target=_navigator_process,
                args=(endpoints, goal_xy, stop_event),
                daemon=True,
            )
        ops_proc: multiprocessing.Process | None = None
        if args.scripted:
            ops_proc = multiprocessing.Process(
                target=_scripted_operator_process,
                args=(endpoints, stop_event),
                daemon=True,
            )
        rec_proc: multiprocessing.Process | None = None
        if args.record is not None:
            rec_meta = {
                "terrain": args.terrain,
                "policy_path": str(policy_path),
                "recover_policy_path": "" if recover_path is None else str(recover_path),
                "navigate": "1" if args.navigate else "0",
                "goal_xy": f"{goal_xy[0]},{goal_xy[1]}",
            }
            print(f"[run_sitl] Flight Recorder -> {args.record}")
            rec_proc = multiprocessing.Process(
                target=_recorder_process,
                args=(endpoints, str(args.record), rec_meta, stop_event),
                daemon=True,
            )

        max_ticks = None if args.duration_s is None else max(1, round(args.duration_s / CONTROL_DT))
        plant_cfg = PlantConfig(
            endpoints=endpoints,
            terrain=args.terrain,
            enable_perception=args.navigate,
            goal_xy=goal_xy,
            realtime=True,
            headless=args.headless,
        )
        try:
            if rec_proc is not None:
                rec_proc.start()
                time.sleep(0.08)
            ctrl_proc.start()
            if nav_proc is not None:
                nav_proc.start()
            if ops_proc is not None:
                ops_proc.start()
            with PlantServer(plant_cfg) as plant:
                metrics = plant.run(max_ticks=max_ticks)
            print(
                f"[run_sitl] Finished {metrics.ticks} ticks ({metrics.sim_time_s:.2f} s sim) | "
                f"mean={metrics.mean_tick_ms:.3f} ms p99={metrics.p99_tick_ms:.3f} ms | "
                f"missed={metrics.missed_deadline_rate * 100:.2f}% | "
                f"wd_trips={metrics.watchdog_trips}"
            )
        finally:
            stop_event.set()
            _stop_child(ops_proc)
            _stop_child(nav_proc)
            _stop_child(ctrl_proc)
            _stop_child(rec_proc)


if __name__ == "__main__":
    main()

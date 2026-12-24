"""Milestone 8 tests: 2D LiDAR, obstacle scene, A*/DWA Navigator, and 4-process SITL."""

from __future__ import annotations

import math
import multiprocessing
import subprocess
import sys
import time
from pathlib import Path

import mujoco
import pytest

from robot_dog.config import (
    CONTROL_DT,
    NUM_JOINTS,
    ZmqEndpoints,
)
from robot_dog.controller import ControllerConfig, OnboardController
from robot_dog.lidar import LidarConfig, LidarSensorSuite
from robot_dog.navigator import (
    AutonomousNavigator,
    LocalOccupancyGrid,
    NavigatorConfig,
    astar_plan,
    dwa_select_velocity,
)
from robot_dog.plant import PlantConfig, PlantServer
from robot_dog.policy import export_standing_onnx
from robot_dog.protocol import (
    PerceptionFrame,
    SensorState,
    VelocityCommand,
    ZmqPublisher,
    ZmqSubscriber,
)
from robot_dog.sensors import NoiseConfig
from robot_dog.terrain import load_terrain_scene, populate_obstacle_course
from robot_dog.training_spec import TrainingSpec


def _make_sensor(seq: int) -> SensorState:
    t = float(seq) * CONTROL_DT
    return SensorState(
        seq=seq,
        sim_time=t,
        wall_time=t,
        imu_quat=(1.0, 0.0, 0.0, 0.0),
        imu_gyro=(0.0, 0.0, 0.0),
        imu_accel=(0.0, 0.0, 9.81),
        joint_pos=(0.0,) * NUM_JOINTS,
        joint_vel=(0.0,) * NUM_JOINTS,
    )


def _sample_perception(seq: int = 0) -> PerceptionFrame:
    return PerceptionFrame(
        seq=seq,
        sim_time=0.1,
        wall_time=1.0,
        pose_xy=(0.0, 0.0),
        pose_yaw=0.0,
        vel_xy=(0.0, 0.0),
        lidar_angle_min=-math.pi,
        lidar_angle_increment=(2.0 * math.pi) / 36,
        lidar_max_range=8.0,
        lidar_ranges=(8.0,) * 36,
    )


def test_perception_frame_validation_and_zmq_roundtrip() -> None:
    frame = _sample_perception(seq=7)
    raw = frame.to_bytes()
    decoded = PerceptionFrame.from_bytes(raw)
    assert decoded == frame

    with pytest.raises(ValueError, match="lidar_ranges"):
        PerceptionFrame(**{**frame.__dict__, "lidar_ranges": (9.5,) * 36})
    with pytest.raises(ValueError, match="lidar_ranges"):
        PerceptionFrame(**{**frame.__dict__, "lidar_ranges": (1.0, 2.0)})
    with pytest.raises(ValueError, match="lidar_max_range"):
        PerceptionFrame(**{**frame.__dict__, "lidar_max_range": 0.0})

    with ZmqPublisher("tcp://127.0.0.1:0", bind=True) as pub:
        with ZmqSubscriber(pub.last_endpoint, bind=False, conflate=True) as sub:
            deadline = time.monotonic() + 2.0
            got = None
            while time.monotonic() < deadline:
                pub.send(frame)
                got = sub.recv(PerceptionFrame, timeout_ms=50)
                if got is not None:
                    break
            assert got == frame


def test_obstacle_course_clearance_and_determinism() -> None:
    m1, _ = load_terrain_scene("obstacles", seed=3, goal_xy=(5.0, 0.0))
    m2, _ = load_terrain_scene("obstacles", seed=3, goal_xy=(5.0, 0.0))
    p1 = populate_obstacle_course(m1, seed=3, goal_xy=(5.0, 0.0))
    p2 = populate_obstacle_course(m2, seed=3, goal_xy=(5.0, 0.0))
    assert p1 == p2
    assert len(p1) >= 4
    for x, y, r in p1:
        assert math.hypot(x, y) >= 1.3 + r - 1e-6
        assert math.hypot(x - 5.0, y) >= 0.9 + r - 1e-6


def test_lidar_hits_static_obstacle_and_ignores_self() -> None:
    model, data = load_terrain_scene("obstacles", seed=0, goal_xy=(5.0, 0.0))
    # Place obs_00 directly ahead at (2.0, 0.0) with radius 0.25 -> surface at ~1.75 m.
    obs_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "obs_00")
    model.geom_size[obs_id, 0] = 0.25
    model.geom_pos[obs_id, :] = (2.0, 0.0, 0.45)
    mujoco.mj_forward(model, data)

    suite = LidarSensorSuite(model, LidarConfig(num_rays=72, noise_enabled=False))
    scan = suite.read(data, seq=0, wall_time=0.0)
    # Index 36 corresponds to angle 0.0 rad (straight ahead).
    assert scan.lidar_ranges[36] == pytest.approx(1.75, abs=0.08)
    # Directly behind should not self-hit the robot legs.
    assert scan.lidar_ranges[0] > 0.5

    # Rolled on its side (fallen/recovery pose): Go2 limbs MUST still never self-occlude.
    data.qpos[3:7] = (0.70710678, 0.70710678, 0.0, 0.0)
    data.qpos[2] = 0.20
    mujoco.mj_forward(model, data)
    fallen_scan = suite.read(data, seq=1, wall_time=0.01)
    assert all(r > 1.0 for r in fallen_scan.lidar_ranges)


def test_costmap_no_silent_clip_config_validation_and_dup_seq(tmp_path: Path) -> None:
    grid = LocalOccupancyGrid()
    scan = _sample_perception(seq=5)
    # Place a hit at (2.0, 0.0) (range=2.0 along ray angle 0 -> idx 18 for 36 rays).
    ranges = list(scan.lidar_ranges)
    ranges[18] = 2.0
    hit_scan = PerceptionFrame(**{**scan.__dict__, "lidar_ranges": tuple(ranges)})
    grid.update_scan(hit_scan)

    # inflation_radius_m > default soft_radius_m (0.70) must NOT silently clip at 0.70.
    cm = grid.build_costmap(inflation_radius_m=0.90)
    cx, cy = grid.world_to_grid(2.0 + 0.75, 0.0)
    assert cm[cy, cx] >= 1.0

    with pytest.raises(ValueError, match="finite"):
        NavigatorConfig(waypoints=((float("nan"), 0.0),))
    with pytest.raises(ValueError, match="inflation_radius_m"):
        NavigatorConfig(inflation_radius_m=0.0)

    # Duplicate PerceptionFrame.seq increments dropped_perception without re-updating grid.
    ep = ZmqEndpoints.from_ports(18755, 18756, 18757, 18758, 18759)
    with AutonomousNavigator(NavigatorConfig(endpoints=ep)) as nav:
        nav.process_perception(hit_scan, now=0.1)
        log_before = nav.grid._log_odds.copy()
        nav.process_perception(hit_scan, now=0.15)
        assert nav.build_metrics().dropped_perception_packets == 1
        assert (nav.grid._log_odds == log_before).all()


def test_occupancy_grid_astar_and_dwa_detour_around_barrier() -> None:
    # Build a synthetic scan with a barrier straight ahead at x=1.5, y in [-0.6, 0.6].
    num_rays = 72
    inc = (2.0 * math.pi) / num_rays
    ranges = []
    for i in range(num_rays):
        ang = -math.pi + i * inc
        ca, sa = math.cos(ang), math.sin(ang)
        if ca > 0.1:
            tx = 1.5 / ca
            ty = tx * sa
            if abs(ty) <= 0.65 and tx < 8.0:
                ranges.append(tx)
                continue
        ranges.append(8.0)

    scan = PerceptionFrame(
        seq=0,
        sim_time=0.0,
        wall_time=0.0,
        pose_xy=(0.0, 0.0),
        pose_yaw=0.0,
        vel_xy=(0.0, 0.0),
        lidar_angle_min=-math.pi,
        lidar_angle_increment=inc,
        lidar_max_range=8.0,
        lidar_ranges=tuple(ranges),
    )
    grid = LocalOccupancyGrid()
    hits = grid.update_scan(scan)
    assert hits.shape[0] > 0
    costmap = grid.build_costmap()
    path = astar_plan(grid, costmap, (0.0, 0.0), (4.0, 0.0))
    assert len(path) > 2
    assert path[-1] == (4.0, 0.0)
    # Path must steer laterally around the barrier (max |y| > 0.6).
    assert max(abs(y) for _x, y in path) > 0.6

    # DWA selects a safe non-zero command avoiding the hits.
    vx, vy, wz = dwa_select_velocity(
        (0.0, 0.0), 0.0, (0.0, 0.0, 0.0), path[min(5, len(path) - 1)], (4.0, 0.0), hits
    )
    assert max(abs(vx), abs(vy), abs(wz)) > 0.0


def test_controller_operator_overrides_navigator_priority_mux(tmp_path: Path) -> None:
    policy_path = export_standing_onnx(
        tmp_path / "stand.onnx", obs_history_len=TrainingSpec().obs_history_len
    )
    ep = ZmqEndpoints.from_ports(18555, 18556, 18557, 18558, 18559)
    # Bind PUB sockets BEFORE connecting SUB sockets in OnboardController.
    with (
        ZmqPublisher(ep.operator_addr, bind=True) as op_pub,
        ZmqPublisher(ep.nav_cmd_addr, bind=True) as nav_pub,
        OnboardController(ControllerConfig(policy_path=policy_path, endpoints=ep)) as ctrl,
    ):
        time.sleep(0.10)
        # Navigator drives initially.
        nav_seq = 1
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and ctrl.control_source != "navigator":
            nav_pub.send(VelocityCommand(seq=nav_seq, timestamp=0.1, vx=0.5, vy=0.0, yaw_rate=0.0))
            nav_seq += 1
            time.sleep(0.02)
            ctrl.process_sensor(_make_sensor(nav_seq), now=0.1)
        assert ctrl.control_source == "navigator"
        assert ctrl._cmd_vel == (0.5, 0.0, 0.0)

        # Operator takes priority immediately.
        op_pub.send(VelocityCommand(seq=1, timestamp=0.2, vx=-0.3, vy=0.1, yaw_rate=0.2))
        time.sleep(0.05)
        ctrl.process_sensor(_make_sensor(nav_seq + 1), now=0.2)
        assert ctrl.control_source == "operator"
        assert ctrl._cmd_vel == (-0.3, 0.1, 0.2)

        # Navigator emergency_stop flag MUST be ignored (Operator owns e-stop).
        nav_pub.send(
            VelocityCommand(
                seq=nav_seq + 1,
                timestamp=0.25,
                vx=0.2,
                vy=0.0,
                yaw_rate=0.0,
                emergency_stop=True,
            )
        )
        time.sleep(0.05)
        ctrl.process_sensor(_make_sensor(nav_seq + 2), now=0.25)
        assert ctrl.emergency_stop_latched is False

        # Once Operator goes stale (>0.5s), fresh Navigator command takes back over.
        nav_pub.send(VelocityCommand(seq=nav_seq + 2, timestamp=0.9, vx=0.4, vy=0.0, yaw_rate=0.0))
        time.sleep(0.05)
        ctrl.process_sensor(_make_sensor(nav_seq + 3), now=0.9)
        assert ctrl.control_source == "navigator"
        assert ctrl._cmd_vel == (0.4, 0.0, 0.0)


def _nav_worker(ep: ZmqEndpoints, stop_ev: multiprocessing.synchronize.Event) -> None:  # type: ignore[name-defined]
    with AutonomousNavigator(NavigatorConfig(endpoints=ep, waypoints=((5.0, 0.0),))) as nav:
        nav.run(stop_event=stop_ev)


def _ctrl_worker(
    policy_path: str,
    ep: ZmqEndpoints,
    stop_ev: multiprocessing.synchronize.Event,  # type: ignore[name-defined]
) -> None:
    with OnboardController(ControllerConfig(policy_path=Path(policy_path), endpoints=ep)) as ctrl:
        ctrl.run(stop_event=stop_ev)


def test_four_process_sitl_perception_to_navigator_to_controller(tmp_path: Path) -> None:
    policy_path = export_standing_onnx(tmp_path / "stand.onnx")
    ep = ZmqEndpoints.from_ports(18655, 18656, 18657, 18658, 18659)
    stop_ev = multiprocessing.Event()
    ctrl_proc = multiprocessing.Process(
        target=_ctrl_worker, args=(str(policy_path), ep, stop_ev), daemon=True
    )
    nav_proc = multiprocessing.Process(target=_nav_worker, args=(ep, stop_ev), daemon=True)
    plant_cfg = PlantConfig(
        endpoints=ep,
        terrain="obstacles",
        noise=NoiseConfig(enabled=False),
        realtime=False,
        headless=True,
    )
    try:
        ctrl_proc.start()
        nav_proc.start()
        with PlantServer(plant_cfg) as plant:
            for i in range(120):
                plant.step_once(now=i * CONTROL_DT)
                time.sleep(0.002)
            assert plant.build_metrics().ticks == 120
            assert plant.lidar is not None
    finally:
        stop_ev.set()
        nav_proc.join(timeout=2.0)
        ctrl_proc.join(timeout=2.0)
        if nav_proc.is_alive():
            nav_proc.terminate()
        if ctrl_proc.is_alive():
            ctrl_proc.terminate()


def test_navigator_and_controller_have_zero_mujoco_imports() -> None:
    code = (
        "import sys; "
        "import robot_dog.config, robot_dog.protocol, robot_dog.navigator, "
        "robot_dog.supervisor, robot_dog.controller; "
        "assert 'mujoco' not in sys.modules, 'mujoco leaked'; "
        "assert 'jax' not in sys.modules, 'jax leaked'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout

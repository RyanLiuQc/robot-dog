"""Decoupled autonomous navigation process: 2D occupancy grid, A* + DWA planner.

IMPORTANT: This module MUST NOT import ``mujoco`` or ``jax``. It receives only
noisy ``PerceptionFrame`` packets (2D LiDAR + VIO/SLAM pose proxy) over ZeroMQ
and publishes ``VelocityCommand`` packets on ``nav_cmd_addr``.
"""

from __future__ import annotations

import argparse
import heapq
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import zmq

from robot_dog.config import ZmqEndpoints
from robot_dog.protocol import PerceptionFrame, VelocityCommand, ZmqPublisher, ZmqSubscriber


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class LocalOccupancyGrid:
    """Bounded 2D log-odds occupancy grid updated from planar LiDAR scans."""

    def __init__(
        self,
        *,
        x_min: float = -2.0,
        x_max: float = 10.0,
        y_min: float = -6.0,
        y_max: float = 6.0,
        resolution: float = 0.15,
        occ_threshold: float = 0.4,
    ) -> None:
        if not (resolution > 0.0 and x_max > x_min and y_max > y_min):
            raise ValueError("Invalid occupancy grid bounds or resolution")
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.resolution = float(resolution)
        self.occ_threshold = float(occ_threshold)
        self.nx = max(1, round((self.x_max - self.x_min) / self.resolution))
        self.ny = max(1, round((self.y_max - self.y_min) / self.resolution))
        self._log_odds = np.zeros((self.ny, self.nx), dtype=np.float32)

    def reset(self) -> None:
        self._log_odds.fill(0.0)

    def world_to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = int(math.floor((x - self.x_min) / self.resolution))
        gy = int(math.floor((y - self.y_min) / self.resolution))
        return gx, gy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        x = self.x_min + (gx + 0.5) * self.resolution
        y = self.y_min + (gy + 0.5) * self.resolution
        return x, y

    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.nx and 0 <= gy < self.ny

    def _raytrace_free(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Bresenham raytrace marking cells strictly before endpoint as free."""
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        sx = 1 if x1 >= x0 else -1
        sy = 1 if y1 >= y0 else -1
        err = dx - dy
        x, y = x0, y0
        steps = 0
        max_steps = self.nx + self.ny + 2
        while (x != x1 or y != y1) and steps < max_steps:
            if self.in_bounds(x, y):
                self._log_odds[y, x] = max(-4.0, self._log_odds[y, x] - 0.35)
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x += sx
            if e2 < dx:
                err += dx
                y += sy
            steps += 1

    def update_scan(self, frame: PerceptionFrame) -> np.ndarray:
        """Integrate one LiDAR scan and return ``(K, 2)`` world hit points."""
        rx, ry = frame.pose_xy
        ryaw = frame.pose_yaw
        sx, sy = self.world_to_grid(rx, ry)

        hits: list[tuple[float, float]] = []
        hit_margin = 0.05
        for idx, dist in enumerate(frame.lidar_ranges):
            angle = ryaw + frame.lidar_angle_min + idx * frame.lidar_angle_increment
            is_hit = dist < (frame.lidar_max_range - hit_margin)
            trace_r = dist if is_hit else min(dist, frame.lidar_max_range)
            ex = rx + trace_r * math.cos(angle)
            ey = ry + trace_r * math.sin(angle)
            gx, gy = self.world_to_grid(ex, ey)
            self._raytrace_free(sx, sy, gx, gy)
            if is_hit:
                hits.append((ex, ey))
                if self.in_bounds(gx, gy):
                    self._log_odds[gy, gx] = min(6.0, self._log_odds[gy, gx] + 0.95)

        if not hits:
            return np.zeros((0, 2), dtype=np.float64)
        return np.asarray(hits, dtype=np.float64)

    def occupied_mask(self) -> np.ndarray:
        return self._log_odds >= self.occ_threshold

    def occupied_world_points(
        self,
        *,
        near_xy: tuple[float, float] | None = None,
        radius_m: float = 3.0,
    ) -> np.ndarray:
        """Return ``(K, 2)`` world XY centers of persistent occupied cells."""
        oy, ox = np.nonzero(self.occupied_mask())
        if oy.size == 0:
            return np.zeros((0, 2), dtype=np.float64)
        xs = self.x_min + (ox + 0.5) * self.resolution
        ys = self.y_min + (oy + 0.5) * self.resolution
        pts = np.column_stack((xs, ys)).astype(np.float64, copy=False)
        if near_xy is not None:
            dists = np.hypot(pts[:, 0] - near_xy[0], pts[:, 1] - near_xy[1])
            pts = pts[dists <= radius_m]
        return pts

    def build_costmap(
        self,
        *,
        inflation_radius_m: float = 0.36,
        soft_radius_m: float = 0.70,
    ) -> np.ndarray:
        """Return float32 costmap: ``>= 1.0`` hard lethal, ``(0, 1)`` soft clearance cost."""
        effective_soft = max(float(soft_radius_m), float(inflation_radius_m))
        occ = self.occupied_mask()
        costmap = np.zeros((self.ny, self.nx), dtype=np.float32)
        if not np.any(occ):
            return costmap

        oy, ox = np.nonzero(occ)
        hard_cells = max(1, int(math.ceil(inflation_radius_m / self.resolution)))
        soft_cells = max(hard_cells, int(math.ceil(effective_soft / self.resolution)))
        inv_soft_span = 1.0 / max(1e-6, effective_soft - inflation_radius_m)

        # Precompute relative disk kernel once per call (small: ~9x9 for 0.7m/0.15m).
        offs = np.arange(-soft_cells, soft_cells + 1)
        dy_g, dx_g = np.meshgrid(offs, offs, indexing="ij")
        dist_m = np.hypot(dx_g, dy_g) * self.resolution
        mask = dist_m <= effective_soft
        k_dy = dy_g[mask]
        k_dx = dx_g[mask]
        k_cost = np.where(
            dist_m[mask] <= inflation_radius_m,
            1.0,
            np.clip(1.0 - (dist_m[mask] - inflation_radius_m) * inv_soft_span, 0.0, 0.95),
        ).astype(np.float32)

        for y, x in zip(oy.tolist(), ox.tolist(), strict=True):
            ny_idx = y + k_dy
            nx_idx = x + k_dx
            valid = (ny_idx >= 0) & (ny_idx < self.ny) & (nx_idx >= 0) & (nx_idx < self.nx)
            vy = ny_idx[valid]
            vx = nx_idx[valid]
            np.maximum.at(costmap, (vy, vx), k_cost[valid])
        return costmap


_NEIGHBORS_8: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0),
    (-1, 0, 1.0),
    (0, 1, 1.0),
    (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)),
    (-1, 1, math.sqrt(2.0)),
    (-1, -1, math.sqrt(2.0)),
)


def astar_plan(
    grid: LocalOccupancyGrid,
    costmap: np.ndarray,
    start_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    soft_weight: float = 3.0,
    max_expansions: int = 8000,
) -> list[tuple[float, float]]:
    """Plan an 8-connected minimum-cost path in world XY coordinates via A*."""
    sx, sy = grid.world_to_grid(start_xy[0], start_xy[1])
    gx, gy = grid.world_to_grid(goal_xy[0], goal_xy[1])
    sx = min(max(sx, 0), grid.nx - 1)
    sy = min(max(sy, 0), grid.ny - 1)
    gx = min(max(gx, 0), grid.nx - 1)
    gy = min(max(gy, 0), grid.ny - 1)

    if (sx, sy) == (gx, gy):
        return [goal_xy]

    # Allow escaping if noisy pose briefly sits inside the inflated border of an obstacle.
    g_score: dict[tuple[int, int], float] = {(sx, sy): 0.0}
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, int, int]] = [(math.hypot(gx - sx, gy - sy), sx, sy)]
    closed: set[tuple[int, int]] = set()
    start_in_lethal = bool(costmap[sy, sx] >= 1.0)

    expansions = 0
    while heap and expansions < max_expansions:
        _f, cx, cy = heapq.heappop(heap)
        if (cx, cy) in closed:
            continue
        if (cx, cy) == (gx, gy):
            path: list[tuple[float, float]] = []
            node = (cx, cy)
            while node in came_from:
                path.append(grid.grid_to_world(node[0], node[1]))
                node = came_from[node]
            path.reverse()
            if path:
                path[-1] = goal_xy
            else:
                path.append(goal_xy)
            return path
        closed.add((cx, cy))
        expansions += 1
        cur_g = g_score[(cx, cy)]

        for dx, dy, step_cost in _NEIGHBORS_8:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < grid.nx and 0 <= ny < grid.ny) or (nx, ny) in closed:
                continue
            c = float(costmap[ny, nx])
            if c >= 1.0 and (nx, ny) != (gx, gy):
                if start_in_lethal and math.hypot(nx - sx, ny - sy) <= 2.5:
                    c = 0.9
                else:
                    continue
            tentative = cur_g + step_cost * (1.0 + soft_weight * c)
            if tentative < g_score.get((nx, ny), float("inf")):
                g_score[(nx, ny)] = tentative
                came_from[(nx, ny)] = (cx, cy)
                h = math.hypot(gx - nx, gy - ny)
                heapq.heappush(heap, (tentative + h, nx, ny))

    return []


# Precomputed compact DWA velocity grid: (vx, vy, yaw_rate)
_VX_GRID = np.array([0.0, 0.25, 0.45, 0.60], dtype=np.float64)
_VY_GRID = np.array([-0.15, 0.0, 0.15], dtype=np.float64)
_YAW_GRID = np.array([-0.80, -0.45, -0.15, 0.0, 0.15, 0.45, 0.80], dtype=np.float64)
_CANDIDATES = np.array(
    [
        (vx, vy, yaw)
        for vx in _VX_GRID
        for vy in _VY_GRID
        for yaw in _YAW_GRID
        if not (vx == 0.0 and vy == 0.0 and yaw == 0.0)
    ],
    dtype=np.float64,
)
_ROLLOUT_STEPS = np.array([0.2, 0.4, 0.6, 0.8], dtype=np.float64)


def dwa_select_velocity(
    pose_xy: tuple[float, float],
    pose_yaw: float,
    prev_cmd: tuple[float, float, float],
    lookahead_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    obstacle_pts: np.ndarray,
    *,
    hard_clearance_m: float = 0.34,
    goal_tolerance_m: float = 0.45,
) -> tuple[float, float, float]:
    """Select an obstacle-free ``(vx, vy, yaw_rate)`` command via vectorized DWA."""
    px, py = pose_xy
    gx, gy = goal_xy
    if math.hypot(gx - px, gy - py) <= goal_tolerance_m:
        return (0.0, 0.0, 0.0)

    lx, ly = lookahead_xy
    target_angle = math.atan2(ly - py, lx - px)
    heading_err = _wrap_angle(target_angle - pose_yaw)

    # Rotate smoothly in place first when sharply misaligned to avoid wide arcing.
    if abs(heading_err) > 1.05:
        yaw_cmd = max(-0.75, min(0.75, 1.4 * heading_err))
        return (0.0, 0.0, float(yaw_cmd))

    cands = _CANDIDATES
    vx = cands[:, 0:1]  # (N, 1)
    vy = cands[:, 1:2]
    wz = cands[:, 2:3]
    ts = _ROLLOUT_STEPS[None, :]  # (1, T)

    # Roll out constant body-frame (vx, vy, wz) over 0.8 s horizon.
    yaw_mid = pose_yaw + 0.5 * wz * ts
    cos_m = np.cos(yaw_mid)
    sin_m = np.sin(yaw_mid)
    traj_x = px + (vx * cos_m - vy * sin_m) * ts  # (N, T)
    traj_y = py + (vx * sin_m + vy * cos_m) * ts

    end_x = traj_x[:, -1]
    end_y = traj_y[:, -1]
    end_yaw = pose_yaw + wz[:, 0] * _ROLLOUT_STEPS[-1]

    if obstacle_pts.shape[0] > 0:
        # Subsample distant obstacles to keep planning firmly sub-millisecond.
        dists_robot = np.hypot(obstacle_pts[:, 0] - px, obstacle_pts[:, 1] - py)
        near = obstacle_pts[dists_robot <= 2.6]
        if near.shape[0] > 0:
            dx = traj_x[:, :, None] - near[None, None, :, 0]
            dy = traj_y[:, :, None] - near[None, None, :, 1]
            min_clear = np.min(np.hypot(dx, dy), axis=(1, 2))  # (N,)
        else:
            min_clear = np.full(cands.shape[0], 2.6, dtype=np.float64)
    else:
        min_clear = np.full(cands.shape[0], 2.6, dtype=np.float64)

    valid = min_clear > hard_clearance_m
    if not np.any(valid):
        # Turn toward the clearer side, with hysteresis from prev_cmd[2] to avoid flip-flop.
        left_clear = 2.0
        right_clear = 2.0
        if obstacle_pts.shape[0] > 0:
            rel_ang = np.arctan2(obstacle_pts[:, 1] - py, obstacle_pts[:, 0] - px) - pose_yaw
            rel_ang = np.arctan2(np.sin(rel_ang), np.cos(rel_ang))
            d_obs = np.hypot(obstacle_pts[:, 0] - px, obstacle_pts[:, 1] - py)
            left_mask = (rel_ang > 0.0) & (rel_ang < 1.8)
            right_mask = (rel_ang < 0.0) & (rel_ang > -1.8)
            if np.any(left_mask):
                left_clear = float(np.min(d_obs[left_mask]))
            if np.any(right_mask):
                right_clear = float(np.min(d_obs[right_mask]))
        if abs(left_clear - right_clear) < 0.15 and abs(prev_cmd[2]) > 0.2:
            turn_sign = 1.0 if prev_cmd[2] > 0.0 else -1.0
        else:
            turn_sign = 1.0 if left_clear >= right_clear else -1.0
        return (0.0, 0.0, 0.65 * turn_sign)

    start_dist = math.hypot(lx - px, ly - py)
    progress = start_dist - np.hypot(lx - end_x, ly - end_y)
    end_heading_err = np.abs(
        np.arctan2(np.sin(target_angle - end_yaw), np.cos(target_angle - end_yaw))
    )
    heading_score = math.pi - end_heading_err
    clear_score = np.minimum(min_clear, 1.2)
    speed_score = cands[:, 0]
    smooth_pen = (
        np.square(cands[:, 0] - prev_cmd[0])
        + np.square(cands[:, 1] - prev_cmd[1])
        + 0.3 * np.square(cands[:, 2] - prev_cmd[2])
    )
    score = (
        3.2 * progress
        + 1.0 * heading_score
        + 1.1 * clear_score
        + 0.55 * speed_score
        - 0.35 * smooth_pen
    )
    score = np.where(valid, score, -1e9)
    best = int(np.argmax(score))
    return (float(cands[best, 0]), float(cands[best, 1]), float(cands[best, 2]))


def select_lookahead(
    path: list[tuple[float, float]],
    pose_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    lookahead_m: float = 0.85,
) -> tuple[float, float]:
    if not path:
        return goal_xy
    px, py = pose_xy
    for wx, wy in path:
        if math.hypot(wx - px, wy - py) >= lookahead_m:
            return (wx, wy)
    return path[-1]


@dataclass(frozen=True)
class NavigatorConfig:
    """Configuration for the autonomous ZeroMQ Navigator process."""

    endpoints: ZmqEndpoints = field(default_factory=ZmqEndpoints)
    waypoints: tuple[tuple[float, float], ...] = ((5.0, 0.0),)
    goal_tolerance_m: float = 0.45
    inflation_radius_m: float = 0.36
    soft_radius_m: float = 0.70
    hard_clearance_m: float = 0.34
    lookahead_m: float = 0.85

    def __post_init__(self) -> None:
        if not self.waypoints:
            raise ValueError("waypoints must be non-empty")
        for wx, wy in self.waypoints:
            if not (math.isfinite(wx) and math.isfinite(wy)):
                raise ValueError(f"waypoint coordinates must be finite, got {(wx, wy)!r}")
        for name in (
            "goal_tolerance_m",
            "inflation_radius_m",
            "soft_radius_m",
            "hard_clearance_m",
            "lookahead_m",
        ):
            val = getattr(self, name)
            if isinstance(val, bool) or not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")


@dataclass(frozen=True)
class NavigatorMetrics:
    """Planning performance and mission progress summary."""

    plans: int
    waypoints_completed: int
    total_waypoints: int
    goal_reached: bool
    mean_plan_ms: float
    p99_plan_ms: float
    dropped_perception_packets: int


class AutonomousNavigator:
    """Standalone 4th ZMQ process: occupancy grid + A* + DWA waypoint planner.

    Socket ownership (publishers bind, subscribers connect):
    - ``nav_cmd_addr``: PUB (``VelocityCommand``)
    - ``perception_addr``: SUB, ``conflate=True`` (``PerceptionFrame``)
    """

    def __init__(self, config: NavigatorConfig | None = None) -> None:
        self.config = config if config is not None else NavigatorConfig()
        self.grid = LocalOccupancyGrid()
        self._wp_idx = 0
        self._goal_reached = False
        self._prev_cmd: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_path: list[tuple[float, float]] = []
        self._cmd_seq = 0
        self._last_perc_seq: int | None = None
        self._plans = 0
        self._dropped_perception = 0
        self._plan_durations_ms: deque[float] = deque(maxlen=10_000)

        self._ctx: zmq.Context | None = zmq.Context()
        self._nav_pub: ZmqPublisher | None = None
        self._perc_sub: ZmqSubscriber | None = None
        try:
            ep = self.config.endpoints
            self._nav_pub = ZmqPublisher(ep.nav_cmd_addr, bind=True, context=self._ctx)
            self._perc_sub = ZmqSubscriber(
                ep.perception_addr, bind=False, conflate=True, context=self._ctx
            )
        except Exception:
            self.close()
            raise

    @property
    def active_waypoint(self) -> tuple[float, float]:
        idx = min(self._wp_idx, len(self.config.waypoints) - 1)
        return self.config.waypoints[idx]

    @property
    def goal_reached(self) -> bool:
        return self._goal_reached

    @property
    def last_path(self) -> list[tuple[float, float]]:
        return list(self._last_path)

    def process_perception(
        self, frame: PerceptionFrame, now: float | None = None
    ) -> VelocityCommand:
        if self._nav_pub is None:
            raise RuntimeError("AutonomousNavigator is closed")
        t0 = time.perf_counter()
        clock = time.monotonic() if now is None else float(now)

        if self._last_perc_seq is not None and frame.seq <= self._last_perc_seq:
            self._dropped_perception += 1
            return VelocityCommand(
                seq=self._cmd_seq,
                timestamp=clock,
                vx=self._prev_cmd[0],
                vy=self._prev_cmd[1],
                yaw_rate=self._prev_cmd[2],
                emergency_stop=False,
            )
        self._last_perc_seq = frame.seq

        if self._goal_reached:
            self._last_path = []
            vel = (0.0, 0.0, 0.0)
        else:
            hit_pts = self.grid.update_scan(frame)
            occ_pts = self.grid.occupied_world_points(near_xy=frame.pose_xy, radius_m=2.6)
            obs_pts = (
                np.vstack((hit_pts, occ_pts))
                if (hit_pts.shape[0] > 0 and occ_pts.shape[0] > 0)
                else (hit_pts if hit_pts.shape[0] > 0 else occ_pts)
            )
            costmap = self.grid.build_costmap(
                inflation_radius_m=self.config.inflation_radius_m,
                soft_radius_m=self.config.soft_radius_m,
            )

            goal = self.active_waypoint
            dist_goal = math.hypot(goal[0] - frame.pose_xy[0], goal[1] - frame.pose_xy[1])
            if dist_goal <= self.config.goal_tolerance_m:
                if self._wp_idx + 1 < len(self.config.waypoints):
                    self._wp_idx += 1
                    goal = self.active_waypoint
                else:
                    self._goal_reached = True

            if self._goal_reached:
                self._last_path = []
                vel = (0.0, 0.0, 0.0)
            else:
                path = astar_plan(self.grid, costmap, frame.pose_xy, goal)
                self._last_path = path
                if not path:
                    vel = (0.0, 0.0, 0.0)
                else:
                    lookahead = select_lookahead(path, frame.pose_xy, goal, self.config.lookahead_m)
                    vel = dwa_select_velocity(
                        frame.pose_xy,
                        frame.pose_yaw,
                        self._prev_cmd,
                        lookahead,
                        goal,
                        obs_pts,
                        hard_clearance_m=self.config.hard_clearance_m,
                        goal_tolerance_m=self.config.goal_tolerance_m,
                    )

        self._prev_cmd = vel
        cmd = VelocityCommand(
            seq=self._cmd_seq,
            timestamp=clock,
            vx=vel[0],
            vy=vel[1],
            yaw_rate=vel[2],
            emergency_stop=False,
        )
        self._nav_pub.send(cmd)
        self._cmd_seq += 1
        self._plans += 1
        self._plan_durations_ms.append((time.perf_counter() - t0) * 1000.0)
        return cmd

    def step_once(self, timeout_ms: int = 20) -> VelocityCommand | None:
        if self._perc_sub is None:
            raise RuntimeError("AutonomousNavigator is closed")
        raw = self._perc_sub.recv_bytes(timeout_ms=timeout_ms)
        if raw is None:
            return None
        try:
            frame = PerceptionFrame.from_bytes(raw)
        except ValueError:
            self._dropped_perception += 1
            return None
        return self.process_perception(frame)

    def build_metrics(self) -> NavigatorMetrics:
        if not self._plan_durations_ms:
            mean_ms = 0.0
            p99_ms = 0.0
        else:
            arr = np.asarray(self._plan_durations_ms, dtype=np.float64)
            mean_ms = float(np.mean(arr))
            p99_ms = float(np.percentile(arr, 99))
        completed = len(self.config.waypoints) if self._goal_reached else self._wp_idx
        return NavigatorMetrics(
            plans=self._plans,
            waypoints_completed=completed,
            total_waypoints=len(self.config.waypoints),
            goal_reached=self._goal_reached,
            mean_plan_ms=mean_ms,
            p99_plan_ms=p99_ms,
            dropped_perception_packets=self._dropped_perception,
        )

    def run(
        self,
        *,
        max_plans: int | None = None,
        stop_event: Any | None = None,
    ) -> NavigatorMetrics:
        try:
            while max_plans is None or self._plans < max_plans:
                if stop_event is not None and stop_event.is_set():
                    break
                self.step_once(timeout_ms=20)
        except KeyboardInterrupt:
            pass
        return self.build_metrics()

    def close(self) -> None:
        try:
            for sock in (self._nav_pub, self._perc_sub):
                if sock is not None:
                    try:
                        sock.close()
                    except Exception:
                        pass
        finally:
            self._nav_pub = None
            self._perc_sub = None
            if self._ctx is not None:
                self._ctx.term()
                self._ctx = None

    def __enter__(self) -> AutonomousNavigator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unitree Go2 Autonomous LiDAR Navigator")
    parser.add_argument("--goal", type=float, nargs=2, default=(5.0, 0.0), metavar=("X", "Y"))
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
    goal_pt = (float(args.goal[0]), float(args.goal[1]))
    cfg = NavigatorConfig(endpoints=endpoints, waypoints=(goal_pt,))
    with AutonomousNavigator(cfg) as nav:
        metrics = nav.run()
    print(
        f"Navigator exited after {metrics.plans} plans | "
        f"goal_reached={metrics.goal_reached} | "
        f"mean={metrics.mean_plan_ms:.3f} ms p99={metrics.p99_plan_ms:.3f} ms"
    )


if __name__ == "__main__":
    main()
